# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of the right sidebar's Schedule, Apps and Spend data.

* :func:`kiss.server.sidebar_panels.cron_jobs_report` reads the real
  cron store under the session ``$KISS_HOME``.
* :func:`kiss.server.sidebar_panels.spend_report` sums the task
  history's ``cost`` / ``tokens`` columns per local day and model from
  a real SQLite ``task_history`` (in a temporary ``.kiss`` dir).
* :mod:`kiss.agents.third_party_agents.auth_status` probes the real
  channel agents: a Brave Search key written to the store turns that
  app "connected", every other app stays "not connected".
* :func:`kiss.server.sidebar_panels.apps_reply` runs the probe
  subprocess and caches its answer (refreshes that overlap share one
  probe, a failed one too); each app carries its task channel, the
  gateway jobs of the cron store, read on every call, and the replies
  are numbered in the order they were read in.
* :func:`kiss.server.sidebar_panels.app_action` applies the popup of a
  connected tile: it stops an app's task channel, and disconnects the
  app by running its real ``clear_*_auth`` tool in a subprocess.
* ``getCronJobs`` / ``getAppsStatus`` / ``appAction`` /
  ``getSpendReport`` / ``getRecommendations`` are answered over the
  local connection of a real :class:`RemoteAccessServer`.

Not covered in-process: of the ways the subprocess of
``auth_status.probe_statuses`` and ``auth_status.disconnect`` fails
(crashing, timing out, printing no JSON), the crash alone is forced,
by a ``PYTHONHOME`` no interpreter starts from: the other two end in
the same ``except`` and need the interpreter or the probe module
replaced;
``sidebar_panels._apply_app_action`` passes on the refusal of a
removal, which takes a gateway job that goes between its listing and
its removal;
``auth_status.main`` only runs as the probe subprocess (it ends in
``os._exit``) and is exercised through ``apps_status`` and
``app_action``; the
Muse-auth-on branch of ``vault_services`` needs the credential daemon,
which the suite switches off (``KISS_MUSE_AUTH=0`` in conftest); and
the ``except Exception`` of ``ServerApi._reply_from_thread``, the
background task behind the Skills panel's commands, has nothing to
catch: each reply function of ``skill_install`` and
``package_install`` answers a failure with a reply of its own (a work
folder no path can hold, a registry that is down and a folder that
cannot be removed have their tests there) and ``_reply_direct`` logs a
failed send itself, so only a fault of the interpreter, such as the
thread pool shut down under the task, reaches it.
"""

from __future__ import annotations

import asyncio
import contextlib
import datetime
import functools
import json
import math
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from collections.abc import Coroutine, Iterator
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.sorcar import cron_agent, exec_bridge, skill_install
from kiss.agents.sorcar import persistence as th
from kiss.agents.sorcar.agent_dispatch import available_channels
from kiss.agents.third_party_agents import auth_status
from kiss.core.config import kiss_home
from kiss.server import sidebar_panels
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.agents.sorcar.skill_registry_server import (
    JUDGE,
    json_reply,
    register_judge,
    serve_registry,
    skill_md,
    tarball,
)
from kiss.tests.agents.sorcar.test_history_date_range import _set_timestamp
from kiss.tests.local_ws import open_local_connection
from kiss.tests.server.conftest import (
    _stop_loop_thread,
    _stop_threaded_daemon,
    redirect_persistence,
    restore_persistence,
)
from kiss.tests.server.pause import Pause, Pauses, any_call, noted_on, on_thread


def _brave_config() -> Path:
    return kiss_home() / "third_party_agents" / "brave_search" / "config.json"


def _expire_apps_cache() -> None:
    """Forget the apps-status probe cache so the next call probes again.

    Any earlier test in the process that opened a webapp sidebar may have
    probed within the TTL, and its answer would be served.
    """
    sidebar_panels._apps_attempted_at = sidebar_panels._apps_started_at = -math.inf
    sidebar_panels._apps_cache = []


@contextlib.contextmanager
def _takes_no_new_file(folder: Path) -> Iterator[None]:
    """Keep *folder* from taking a new file for the block; the files in it stay writable.

    POSIX takes the write permission of the folder away.  A folder's mode
    refuses nothing on Windows: there a rule of the folder denies every
    account a new file or folder in it.
    """
    everyone = "*S-1-1-0"
    if sys.platform == "win32":
        subprocess.run(
            ["icacls", str(folder), "/deny", f"{everyone}:(WD,AD)"],
            check=True, capture_output=True, timeout=60,
        )
    else:
        folder.chmod(0o555)
    try:
        yield
    finally:
        if sys.platform == "win32":
            subprocess.run(
                ["icacls", str(folder), "/remove:d", everyone],
                check=True, capture_output=True, timeout=60,
            )
        else:
            folder.chmod(0o755)


def _apply_into(replies: list[dict[str, Any]], *action: str) -> None:
    """Apply the button *action* of an app as another page does; add its reply to *replies*."""
    replies.append(sidebar_panels.app_action(*action))


def _restore_when_removed(path: Path, text: str, _frame_locals: dict[str, Any]) -> bool:
    """Write *text* back to *path* if it is gone; never pause (a *matching* of :class:`Pause`)."""
    if not path.exists():
        path.write_text(text)
    return False


def _held_for(
    wanted: dict[str, object], threads: list[threading.Thread], frame_locals: dict[str, Any],
) -> bool:
    """Hold the call whose arguments include *wanted*; note its thread in *threads*."""
    if any(frame_locals.get(key) != value for key, value in wanted.items()):
        return False
    threads.append(threading.current_thread())
    return True


def _counted(
    callers: list[threading.Thread], entered: threading.Semaphore, _frame_locals: dict[str, Any],
) -> bool:
    """Count an entry made by one of *callers* in *entered*; never pause."""
    if threading.current_thread() in callers:
        entered.release()
    return False


def _refresh_apps(
    replies: list[tuple[float, dict[str, Any]]], errors: list[BaseException],
    refresh: bool = True,
) -> None:
    """Ask for a reply (re-probed with *refresh*); note it and when it came, or what it raised."""
    try:
        reply = sidebar_panels.apps_reply(refresh=refresh)
    except BaseException as error:  # handed to the test thread, which raises it
        errors.append(error)
        return
    replies.append((time.monotonic(), reply))


def _unlink_and_refresh(
    path: Path, replies: list[tuple[float, dict[str, Any]]], errors: list[BaseException],
) -> None:
    """Remove *path* (a sign-in), then ask for a re-probed reply as :func:`_refresh_apps`."""
    path.unlink()
    _refresh_apps(replies, errors)


def _after(
    event: threading.Event, caller: threading.Thread, _frame_locals: dict[str, Any],
) -> bool:
    """Let *caller* in only once *event* is set, 30 seconds at most; never pause."""
    if threading.current_thread() is caller:
        event.wait(30)
    return False


def _pool_threads(
    caller: threading.Thread, threads: list[threading.Thread], frame_locals: dict[str, Any],
) -> bool:
    """Note in *threads* those of the pool *caller* shuts down; never pause."""
    if threading.current_thread() is caller:
        threads.extend(frame_locals["self"]._threads)
    return False


def _join_all(threads: list[threading.Thread], seconds: float) -> None:
    """Join *threads* against one deadline *seconds* away; fail if one is still running."""
    deadline = time.monotonic() + seconds
    for thread in threads:
        thread.join(max(0.0, deadline - time.monotonic()))
    alive = [thread.name for thread in threads if thread.is_alive()]
    if alive:
        raise AssertionError(f"still running after {seconds} s: {alive}")


def _queued_refreshes(count: int) -> list[tuple[float, dict[str, Any]]]:
    """Ask *count* threads for a re-probed reply, all asking while a reading holds the apps.

    The apps lock is let go only once every caller has timestamped its
    request and reached the lock.  Returns each reply and when it came.
    """
    replies: list[tuple[float, dict[str, Any]]] = []
    errors: list[BaseException] = []
    entered = threading.Semaphore(0)
    callers = [
        threading.Thread(target=_refresh_apps, args=(replies, errors), daemon=True)
        for _ in range(count)
    ]
    queued = functools.partial(_counted, callers, entered)
    started: list[threading.Thread] = []
    try:
        with Pause(sidebar_panels._apps_lock_of.__code__, queued), sidebar_panels._apps_lock:
            for caller in callers:
                caller.start()
                started.append(caller)
            for _ in callers:
                if not entered.acquire(timeout=30):
                    raise AssertionError("a caller did not reach the apps lock within 30 s")
    finally:
        # Outside the lock, which the callers wait for, and on a failed start too.
        _join_all(started, 120)
    if errors:
        raise errors[0]
    return replies


def _after_a_stale_poll(competitor: threading.Thread) -> None:
    """Run *competitor* while a poll's probe, done reading the sign-ins, still holds the apps.

    The poll is held once its probe ended (at its read of the gateway
    jobs, under the apps lock); *competitor* starts then and the poll
    is let go once *competitor* has reached the apps lock.
    """
    _expire_apps_cache()
    poll = threading.Thread(target=sidebar_panels.apps_status, daemon=True)
    reached = threading.Event()
    holding = Pause(sidebar_panels._channel_jobs.__code__, functools.partial(on_thread, poll))
    asking = Pause(
        sidebar_panels._apps_lock_of.__code__,
        functools.partial(noted_on, competitor, reached),
    )
    with Pauses(holding, asking):
        poll.start()
        if not holding.paused.wait(30):
            raise AssertionError("the poll did not finish its probe within 30 s")
        competitor.start()
        if not reached.wait(30):
            raise AssertionError("the competing call did not reach the apps lock within 30 s")
    _join_all([poll, competitor], 120)


def _step_wall_clock_back(seconds: float) -> None:
    """Stage a backward step of the wall clock, which a test cannot move.

    Every wall-clock time the panels recorded then lies *seconds* ahead
    of the clock, as after an NTP correction or the resume of a VM whose
    clock ran ahead.  Found by value (an epoch time near now), so a time
    kept on the monotonic clock stays where it is.
    """
    now = time.time()
    for name, value in list(vars(sidebar_panels).items()):
        if name.endswith("_at") and isinstance(value, float) and abs(value - now) < 86400.0:
            setattr(sidebar_panels, name, value + seconds)


class _StoreTestCase(unittest.TestCase):
    """Back up and restore the cron store and the Brave Search config."""

    def setUp(self) -> None:
        self.saved_jobs = cron_agent.load_jobs()
        brave = _brave_config()
        self.saved_brave = brave.read_text() if brave.exists() else None
        _expire_apps_cache()

    def tearDown(self) -> None:
        cron_agent.save_jobs(self.saved_jobs)
        brave = _brave_config()
        if self.saved_brave is None:
            brave.unlink(missing_ok=True)
        else:
            brave.write_text(self.saved_brave)
        _expire_apps_cache()

    def write_brave_key(self) -> None:
        brave = _brave_config()
        brave.parent.mkdir(parents=True, exist_ok=True)
        brave.write_text(json.dumps({"api_key": "test-key"}))

    def connect_telegram(self, *accounts: str) -> None:
        """Sign Telegram's *accounts* in with a bot token file each, gone again after the test."""
        telegram = kiss_home() / "third_party_agents" / "telegram"
        self.addCleanup(shutil.rmtree, telegram, True)
        for account in accounts:
            folder = telegram if account == "default" else telegram / "accounts" / account
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "config.json").write_text(json.dumps({"bot_token": f"7000:AA{account}"}))


class TestCronJobsReport(_StoreTestCase):
    def test_rows_are_ordered_and_complete(self) -> None:
        now = time.time()
        cron_agent.save_jobs([
            {"id": "late", "name": "Late digest", "schedule": "0 9 * * *",
             "prompt": "summarize email", "enabled": True,
             "next_run_at": now + 7200, "last_run_at": now - 600,
             "last_status": "ok", "work_dir": "/tmp/w"},
            {"id": "paused", "schedule": "every 1h", "command": "echo hi",
             "enabled": False, "next_run_at": now + 60},
            {"id": "soon", "name": "Soon", "schedule": "every 5m",
             "command": "date", "next_run_at": now + 300},
            {"id": "never", "name": "Never", "schedule": "0 0 30 2 *",
             "prompt": "impossible"},
        ])
        rows = sidebar_panels.cron_jobs_report()
        self.assertEqual([r["id"] for r in rows], ["soon", "late", "never", "paused"])
        soon, late, never, paused = rows
        self.assertEqual(soon["kind"], "command")
        self.assertEqual(soon["what"], "date")
        self.assertTrue(soon["enabled"])
        self.assertFalse(soon["running"])
        self.assertEqual(late["kind"], "prompt")
        self.assertEqual(late["what"], "summarize email")
        self.assertEqual(late["lastStatus"], "ok")
        self.assertEqual(late["workDir"], "/tmp/w")
        # Epoch milliseconds: no time-zone ambiguity for the browser.
        self.assertEqual(late["nextRunAt"], int((now + 7200) * 1000))
        self.assertEqual(late["lastRunAt"], int((now - 600) * 1000))
        self.assertEqual(never["nextRunAt"], 0)
        self.assertEqual(never["lastRunAt"], 0)
        # A job without a name is listed under its id.
        self.assertEqual(paused["name"], "paused")
        self.assertFalse(paused["enabled"])
        self.assertNotIn("_next", paused)

    def test_a_job_whose_stored_time_cannot_be_read_is_still_listed(self) -> None:
        # The scheduler disables a job whose next run it cannot read and
        # keeps it in the store, time and all, with the reason in its
        # summary: the panel goes on listing it, and the other jobs.
        now = time.time()
        cron_agent.save_jobs([
            {"id": "broken", "schedule": "every 5m", "command": "date", "enabled": False,
             "next_run_at": "tomorrow", "last_run_at": [now], "last_status": "error"},
            {"id": "endless", "schedule": "every 5m", "command": "date",
             "next_run_at": float("inf"), "last_run_at": float("nan")},
            {"id": "fine", "schedule": "every 5m", "command": "date", "next_run_at": now + 300},
        ])
        rows = sidebar_panels.cron_jobs_report()
        self.assertEqual([r["id"] for r in rows], ["fine", "endless", "broken"])
        self.assertEqual([(r["nextRunAt"], r["lastRunAt"]) for r in rows[1:]], [(0, 0), (0, 0)])
        self.assertEqual(rows[2]["lastStatus"], "error")

    def test_a_row_says_when_its_last_run_ended_and_names_that_runs_chat(self) -> None:
        """The Schedule row's "last run" line and its link to the run's chat.

        ``lastEndedAt`` is when the outcome was recorded; an outcome
        from before the store kept that time falls back on the start of
        the last scheduled run, and a job without an outcome has none.
        ``lastTaskId`` / ``lastChatId`` name the daemon task of the run
        and its chat, as the history holds them: a command job has no
        task, and a task deleted since leaves both empty.
        """
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        # The restore closes what this process holds open in the folder: its database, and
        # the marker of the tasks it owns, which Windows would not let the cleanup delete.
        self.addCleanup(restore_persistence, redirect_persistence(tmp.name))
        task_id, chat_id = th._add_task("summarize email", chat_id="chat-of-the-digest")
        now = time.time()
        job = {"schedule": "every 1h", "prompt": "summarize email", "next_run_at": now + 60}
        cron_agent.save_jobs([
            {**job, "id": "a-ran", "last_status": "ok", "last_run_at": now - 600,
             "last_finished_at": now - 540, "last_task_id": task_id},
            {**job, "id": "b-old", "last_status": "error", "last_run_at": now - 900},
            {**job, "id": "c-gone", "last_status": "silent", "last_run_at": now - 300,
             "last_finished_at": now - 200, "last_task_id": "no-such-task"},
            {**job, "id": "d-new", "last_run_at": now - 5, "last_finished_at": now - 1},
        ])
        rows = {row["id"]: row for row in sidebar_panels.cron_jobs_report()}
        self.assertEqual(
            {name: (row["lastEndedAt"], row["lastTaskId"], row["lastChatId"])
             for name, row in rows.items()},
            {
                "a-ran": (int((now - 540) * 1000), task_id, chat_id),
                "b-old": (int((now - 900) * 1000), "", ""),
                "c-gone": (int((now - 200) * 1000), "", ""),
                "d-new": (0, "", ""),
            },
        )
        self.assertEqual(chat_id, "chat-of-the-digest")

    def test_empty_store(self) -> None:
        cron_agent.save_jobs([])
        self.assertEqual(sidebar_panels.cron_jobs_report(), [])


class TestImportOrder(unittest.TestCase):
    def test_the_server_modules_import_whichever_comes_first(self) -> None:
        """``commands`` imports this module (through ``pr_flow``), so
        this module importing ``commands`` back was a cycle: the daemon,
        which imports ``kiss.server.server`` first, did not start, while
        a process that imported ``sidebar_panels`` first did.  Each
        order runs in an interpreter of its own, where nothing is
        imported yet."""
        for first in ("kiss.server.server", "kiss.server.sidebar_panels"):
            with self.subTest(first=first):
                done = subprocess.run(
                    [sys.executable, "-c", f"import {first}, kiss.server.server"],
                    capture_output=True, text=True, timeout=300, check=False,
                )
                self.assertEqual(done.returncode, 0, done.stderr[-2000:])


class TestResolveIp(unittest.TestCase):
    """The machine row's host lookup runs on a helper thread shared by the lookups of
    the name, and is waited for at most ``DNS_TIMEOUT_SECONDS``.

    A resolver that drops packets (the case the bound exists for) needs
    a black-holed name server, which only a network namespace provides;
    the lookups here answer at once, so the bound itself is not timed.
    Both outcomes of the lookup thread are covered: an answer, and none
    (an unresolvable name), which leaves the host name in place.
    """

    def test_literal_and_resolvable_hosts(self) -> None:
        self.assertEqual(sidebar_panels._resolve_ip("127.0.0.1"), "127.0.0.1")
        self.assertEqual(sidebar_panels._resolve_ip("localhost"), "127.0.0.1")

    def test_a_lookup_that_overruns_is_joined_not_repeated(self) -> None:
        # A resolver that does not answer: the lookup is held past the bound.
        # Only the lookup of this host is held and counted: one of another
        # name, from elsewhere in the process, is neither.
        lookups = exec_bridge._look_up.__code__
        threads: list[threading.Thread] = []
        held = functools.partial(_held_for, {"host": "localhost", "port": 0}, threads)
        entries = []
        with pytest.MonkeyPatch.context() as patch, Pause(lookups, held) as hanging:
            patch.setattr(sidebar_panels, "DNS_TIMEOUT_SECONDS", 0.2)
            for _round in range(3):
                self.assertEqual(sidebar_panels._resolve_ip("localhost"), "localhost")
                with exec_bridge._LOOKUPS_LOCK:
                    entries.append(exec_bridge._LOOKUPS.get(("localhost", 0)))
            self.assertTrue(hanging.paused.is_set())
        self.assertIsNotNone(entries[0])
        self.assertEqual(entries, [entries[0]] * 3)
        self.assertEqual(len(threads), 1)
        _join_all(threads, 30)
        self.assertEqual(sidebar_panels._resolve_ip("localhost"), "127.0.0.1")

    def test_unresolvable_host_is_returned_as_is(self) -> None:
        name = "no-such-host.invalid"
        started = time.monotonic()
        self.assertEqual(sidebar_panels._resolve_ip(name), name)
        self.assertLess(
            time.monotonic() - started, sidebar_panels.DNS_TIMEOUT_SECONDS + 1.0,
        )


def _noon(days_ago: int) -> tuple[str, float]:
    """The local calendar day *days_ago* days back: its key and its noon."""
    day = datetime.date.today() - datetime.timedelta(days=days_ago)
    noon = datetime.datetime.combine(day, datetime.time(12)).timestamp()
    return day.isoformat(), noon


def _spent(
    model: str, cost: float, tokens: int, ts: float, parent: str = "", user: str = ""
) -> str:
    """Add a finished task row with *model*, *cost* and *tokens* at *ts*, started by *user*."""
    extra: dict[str, object] = {"model": model, "cost": cost, "tokens": tokens, "user": user}
    if parent:
        extra["parent_task_id"] = parent
    task_id, _ = th._add_task(f"task {model} {cost}", "", extra)
    _set_timestamp(task_id, ts)
    return task_id


class _SpendDbTestCase(unittest.TestCase):
    """Point the persistence DB at an empty temporary ``.kiss`` dir."""

    def setUp(self) -> None:
        db_dir = self.enterContext(tempfile.TemporaryDirectory(ignore_cleanup_errors=True))
        self.addCleanup(restore_persistence, redirect_persistence(db_dir))


class TestSpendReport(_SpendDbTestCase):
    """``spend_report`` sums the history per day and model."""

    def test_empty_history(self) -> None:
        self.assertEqual(th._spend_by_day_and_model(), [])
        self.assertEqual(sidebar_panels.spend_report(), {
            "total": {"cost": 0.0, "tokens": 0, "tasks": 0},
            "days": [],
            "totalByModel": [],
            "daysByModel": {},
        })

    def test_sums_per_local_day_and_model_splitting_subagent_spend(self) -> None:
        old_key, old_noon = _noon(40)
        new_key, new_noon = _noon(1)
        parent = _spent("claude-fable-5-1", 1.5, 1000, old_noon)
        _spent("gpt-6-astra", 0.5, 200, old_noon + 3600)
        _spent("claude-fable-5-1", 2.0, 3000, new_noon)
        # An empty model is reported as "unknown".  A sub-agent's usage
        # is already in its parent's totals: it is not counted again,
        # but is filed under the sub-agent's own model, on the day of
        # the top-level task.
        _spent("", 0.25, 10, new_noon + 60)
        _spent("gpt-6-astra", 0.5, 400, new_noon + 120, parent=parent)

        self.assertEqual(th._spend_by_day_and_model(), [
            {"date": old_key, "model": "claude-fable-5-1", "cost": 1.0, "tokens": 600, "tasks": 1},
            {"date": old_key, "model": "gpt-6-astra", "cost": 1.0, "tokens": 600, "tasks": 1},
            {"date": new_key, "model": "claude-fable-5-1", "cost": 2.0, "tokens": 3000, "tasks": 1},
            {"date": new_key, "model": "unknown", "cost": 0.25, "tokens": 10, "tasks": 1},
        ])
        report = sidebar_panels.spend_report()
        self.assertEqual(report["total"], {"cost": 4.25, "tokens": 4210, "tasks": 4})
        self.assertEqual(report["days"], [
            {"date": old_key, "cost": 2.0, "tokens": 1200, "tasks": 2},
            {"date": new_key, "cost": 2.25, "tokens": 3010, "tasks": 2},
        ])
        self.assertEqual(report["totalByModel"], [
            {"model": "claude-fable-5-1", "cost": 3.0, "tokens": 3600, "tasks": 2},
            {"model": "gpt-6-astra", "cost": 1.0, "tokens": 600, "tasks": 1},
            {"model": "unknown", "cost": 0.25, "tokens": 10, "tasks": 1},
        ])
        self.assertEqual(report["daysByModel"], {
            old_key: [
                {"model": "claude-fable-5-1", "cost": 1.0, "tokens": 600, "tasks": 1},
                {"model": "gpt-6-astra", "cost": 1.0, "tokens": 600, "tasks": 1},
            ],
            new_key: [
                {"model": "claude-fable-5-1", "cost": 2.0, "tokens": 3000, "tasks": 1},
                {"model": "unknown", "cost": 0.25, "tokens": 10, "tasks": 1},
            ],
        })
        # The reply is JSON-serialisable as the daemon sends it.
        json.dumps(report)

    def test_nested_and_unfolded_subagents_keep_the_top_level_total(self) -> None:
        """Grandchildren are split recursively; unfolded children are scaled.

        A task whose sub-agents add up to more than itself (their spend
        was never folded in) keeps its listed total: the sub-agents'
        shares are scaled down to fit and the task's own share is 0.
        """
        key, noon = _noon(2)
        root = _spent("claude-opus-5-5", 10.0, 1000, noon)
        child = _spent("gpt-6-astra", 4.0, 400, noon + 1, parent=root)
        _spent("claude-fable-5-1", 1.0, 100, noon + 2, parent=child)
        unfolded = _spent("claude-opus-5-5", 1.0, 100, noon + 3)
        _spent("gpt-6-astra", 3.0, 300, noon + 4, parent=unfolded)
        _spent("claude-fable-5-1", 1.0, 100, noon + 5, parent=unfolded)
        self.assertEqual(th._spend_by_day_and_model(), [
            {"date": key, "model": "claude-opus-5-5", "cost": 6.0, "tokens": 600, "tasks": 2},
            {"date": key, "model": "gpt-6-astra", "cost": 3.75, "tokens": 375, "tasks": 0},
            {"date": key, "model": "claude-fable-5-1", "cost": 1.25, "tokens": 125, "tasks": 0},
        ])
        self.assertEqual(
            sidebar_panels.spend_report()["total"],
            {"cost": 11.0, "tokens": 1100, "tasks": 2},
        )

    def test_the_spend_of_one_user_leaves_the_others_out(self) -> None:
        """``own`` (``access.own_rows_sql``) keeps the asker's tasks, each with its sub-agents."""
        key, noon = _noon(1)
        anns = _spent("claude-fable-5-1", 2.0, 200, noon, user="ann@example.org")
        _spent("gpt-6-astra", 0.5, 50, noon + 1, parent=anns)
        _spent("claude-fable-5-1", 1.0, 100, noon + 2)
        ann = ("AND user = ? ", ["ann@example.org"])
        self.assertEqual(th._spend_by_day_and_model(ann), [
            {"date": key, "model": "claude-fable-5-1", "cost": 1.5, "tokens": 150, "tasks": 1},
            {"date": key, "model": "gpt-6-astra", "cost": 0.5, "tokens": 50, "tasks": 0},
        ])
        # A task that is no guest's is the machine owner's.
        owner = ("AND COALESCE(user, '') NOT IN (?) ", ["ann@example.org"])
        self.assertEqual(th._spend_by_day_and_model(owner), [
            {"date": key, "model": "claude-fable-5-1", "cost": 1.0, "tokens": 100, "tasks": 1},
        ])
        self.assertEqual(th._spend_by_day_and_model(("AND 0 ", ())), [])
        self.assertEqual(sidebar_panels.spend_report()["total"]["cost"], 3.0)

    def test_a_day_boundary_is_the_local_one(self) -> None:
        """A task at 23:30 and one at 00:30 the next day are two days."""
        key, noon = _noon(3)
        next_key = (datetime.date.fromisoformat(key) + datetime.timedelta(days=1)).isoformat()
        _spent("m", 1.0, 1, noon + 11.5 * 3600)
        _spent("m", 1.0, 1, noon + 12.5 * 3600)
        self.assertEqual(
            [d["date"] for d in sidebar_panels.spend_report()["days"]], [key, next_key]
        )


class TestAuthStatusProbe(_StoreTestCase):
    def test_every_channel_is_reported_with_its_state(self) -> None:
        self.write_brave_key()
        statuses = auth_status.all_channel_statuses()
        by_name = {s["name"]: s for s in statuses}
        self.assertEqual(sorted(by_name), sorted(available_channels()))
        self.assertIs(by_name["brave"]["authenticated"], True)
        self.assertEqual(by_name["brave"]["label"], "Brave Search")
        self.assertEqual(by_name["github"]["label"], "GitHub")
        self.assertEqual(by_name["homeassistant"]["label"], "Home Assistant")
        for status in statuses:
            self.assertEqual(
                set(status), {"name", "label", "authenticated", "error", "gateway", "accounts"}
            )
        # The connected accounts of each: Brave Search has its default one.
        self.assertEqual(by_name["brave"]["accounts"], ["default"])
        self.assertEqual(by_name["slack"]["accounts"], [])
        # A channel with a poll backend can take tasks from one of its chats.
        self.assertIs(by_name["slack"]["gateway"], True)
        self.assertIs(by_name["brave"]["gateway"], False)

    def test_a_broken_channel_reports_unknown(self) -> None:
        status = auth_status.channel_status("no_such_channel")
        self.assertIsNone(status["authenticated"])
        self.assertIn("ModuleNotFoundError", status["error"])
        self.assertEqual(status["label"], "No_such_channel")
        self.assertIs(status["gateway"], False)

    def test_a_module_without_an_agent_class_reports_unknown(self) -> None:
        # The module lives in an extra directory of the package's import
        # path, so channel discovery (a scan of the package directory)
        # never lists it for concurrently running tests.
        import kiss.agents.third_party_agents as pkg

        with tempfile.TemporaryDirectory() as extra:
            Path(extra, "zz_empty_probe").mkdir()
            Path(extra, "zz_empty_probe", "__init__.py").write_text("")
            Path(extra, "zz_empty_probe", "zz_empty_probe_sea.py").write_text(
                '"""A channel module that defines no agent."""\n'
            )
            pkg.__path__.append(extra)
            try:
                status = auth_status.channel_status("zz_empty_probe")
            finally:
                pkg.__path__.remove(extra)
        self.assertIsNone(status["authenticated"])
        self.assertIn("defines no channel agent", status["error"])

    def test_a_vault_enrollment_counts_as_connected(self) -> None:
        # No credential files: only the vault knows these services.
        self.assertIs(auth_status.channel_status("slack")["authenticated"], False)
        self.assertIs(auth_status.channel_status("slack", {"slack"})["authenticated"], True)
        # Brave Search enrolls under its own service name.
        self.assertIs(auth_status.channel_status("brave", {"brave"})["authenticated"], False)
        self.assertIs(
            auth_status.channel_status("brave", {"brave_search"})["authenticated"], True
        )
        # A Google Workspace channel counts as connected only with the sign-in
        # record its agent wrote: a stale vault enrollment left by an older
        # version does not count.
        self.assertIs(
            auth_status.channel_status("gcal", {"google_calendar"})["authenticated"], False
        )
        by_name = {
            s["name"]: s for s in auth_status.all_channel_statuses(enrolled={"discord"})
        }
        self.assertIs(by_name["discord"]["authenticated"], True)

    def test_vault_services_is_none_with_muse_auth_off(self) -> None:
        # The test suite runs with KISS_MUSE_AUTH=0 (conftest).
        self.assertEqual(os.environ.get("KISS_MUSE_AUTH"), "0")
        self.assertIsNone(auth_status.vault_services())

    def test_probes_past_the_deadline_are_reported_as_timed_out(self) -> None:
        # Brave Search's probe is held, so it is still running at the deadline:
        # the zero-time wait starts only once it is held.  Every thread of the
        # probes' pool is joined before the store goes, also one that took a
        # probe and has not entered it yet.
        me = threading.current_thread()
        threads: list[threading.Thread] = []
        workers: list[threading.Thread] = []
        held = Pause(
            auth_status.channel_status.__code__,
            functools.partial(_held_for, {"name": "brave"}, threads),
        )
        gate = Pause(wait.__code__, functools.partial(_after, held.paused, me))
        pool = Pause(
            ThreadPoolExecutor.shutdown.__code__, functools.partial(_pool_threads, me, workers)
        )
        try:
            with Pauses(held, gate, pool):
                statuses = auth_status.all_channel_statuses(timeout=0)
        finally:
            _join_all(workers, 60)
        self.assertEqual(len(threads), 1)
        self.assertIn(threads[0], workers)
        self.assertEqual(len(statuses), len(available_channels()))
        brave = {s["name"]: s for s in statuses}["brave"]
        self.assertEqual(brave["error"], "status check timed out")
        self.assertIsNone(brave["authenticated"])
        self.assertIs(brave["gateway"], False)

    def test_disconnect_channel_forgets_the_stored_sign_in(self) -> None:
        self.write_brave_key()
        self.assertEqual(auth_status.disconnect_channel("brave"), "")
        self.assertFalse(_brave_config().exists())
        self.assertIs(auth_status.channel_status("brave")["authenticated"], False)
        self.assertEqual(
            auth_status.disconnect_channel("no_such_channel"),
            "unknown connector 'no_such_channel'",
        )
        # A credential the tool cannot remove is its answer, not a crash.
        _brave_config().mkdir()
        try:
            error = auth_status.disconnect_channel("brave")
        finally:
            _brave_config().rmdir()
        self.assertRegex(error, r"^\w+Error: .*config\.json")

    def test_class_derived_labels(self) -> None:
        class ExampleThingAgent:
            pass

        class Plain:
            pass

        self.assertEqual(auth_status.channel_label("x", ExampleThingAgent), "Example Thing")
        self.assertEqual(auth_status.channel_label("x", Plain), "Plain")
        self.assertEqual(auth_status.channel_label("whatsapp"), "WhatsApp")


class TestAppsStatus(_StoreTestCase):
    def test_probe_subprocess_and_cache(self) -> None:
        self.write_brave_key()
        apps = sidebar_panels.apps_status()
        by_name = {a["name"]: a for a in apps}
        self.assertIs(by_name["brave"]["authenticated"], True)
        self.assertIs(by_name["slack"]["authenticated"], False)
        first = sidebar_panels._apps_attempted_at

        # Within the TTL the cached answer is served, even though the
        # store changed.
        _brave_config().unlink()
        apps = sidebar_panels.apps_status()
        self.assertEqual(sidebar_panels._apps_attempted_at, first)
        self.assertIs({a["name"]: a for a in apps}["brave"]["authenticated"], True)

        # A refresh probes again and sees the removed key.
        apps = sidebar_panels.apps_status(refresh=True)
        self.assertGreater(sidebar_panels._apps_attempted_at, first)
        self.assertIs({a["name"]: a for a in apps}["brave"]["authenticated"], False)

        # So does one after the wall clock stepped back, which leaves
        # any wall-clock time kept for that probe an hour in the future:
        # the key that came back shows.
        self.write_brave_key()
        _step_wall_clock_back(3600.0)
        apps = sidebar_panels.apps_status(refresh=True)
        self.assertIs({a["name"]: a for a in apps}["brave"]["authenticated"], True)

    def test_each_app_carries_its_task_channel(self) -> None:
        cron_agent.save_jobs([
            {"id": "gw1", "name": "gw", "schedule": "every 1m",
             "command": cron_agent.gateway_command("slack", "#eng", allow_users="U1")},
            {"id": "gw2", "name": "gw paused", "schedule": "every 1m", "enabled": False,
             "command": "kiss-slack --channel=C2 --quiet"},
            {"id": "tg", "name": "tg", "schedule": "every 1m", "enabled": False,
             "command": "kiss-telegram --channel=-1 --quiet"},
            {"id": "p1", "name": "Nightly", "schedule": "0 2 * * *", "prompt": "p"},
        ])
        by_name = {a["name"]: a for a in sidebar_panels.apps_status()}
        # The chats of the scheduled gateways; a paused one is no channel.
        self.assertEqual(by_name["slack"]["channel"], {"chats": ["#eng"], "error": ""})
        self.assertIsNone(by_name["telegram"]["channel"])
        self.assertIsNone(by_name["brave"]["channel"])
        probed = sidebar_panels._apps_attempted_at

        # The cron store is read on every call, with no new probe: a tick
        # that failed shows with what it said, or with a default.
        jobs = cron_agent.load_jobs()
        jobs[0].update(last_status="error", last_summary="not_in_channel")
        jobs[1].update(enabled=True, last_status="error", last_summary="")
        cron_agent.save_jobs(jobs)
        channel = {a["name"]: a for a in sidebar_panels.apps_status()}["slack"]["channel"]
        self.assertEqual(sidebar_panels._apps_attempted_at, probed)
        self.assertEqual(channel, {"chats": ["#eng", "C2"], "error": "not_in_channel"})
        jobs[0].update(last_status="ok")
        cron_agent.save_jobs(jobs)
        channel = {a["name"]: a for a in sidebar_panels.apps_status()}["slack"]["channel"]
        self.assertEqual(channel, {"chats": ["#eng", "C2"], "error": "the last check failed"})

    def test_each_account_carries_its_task_channel(self) -> None:
        self.write_brave_key()
        self.connect_telegram("default", "work")
        cron_agent.save_jobs([
            {"id": "gw1", "name": "gw", "schedule": "every 1m",
             "command": cron_agent.gateway_command("telegram", "-1")},
            {"id": "gw2", "name": "gw work", "schedule": "every 1m",
             "command": cron_agent.gateway_command("telegram", "-2", workspace="work")},
            # The launcher looked up, the account a word of its own: the CLI takes the last one.
            {"id": "gw3", "name": "gw work too", "schedule": "every 1m",
             "command": '"$(command -v kiss-telegram)" --workspace gone --channel=-3'
                        " --workspace work"},
            {"id": "gw4", "name": "gw gone", "schedule": "every 1m",
             "command": "kiss-telegram --channel=-4 --workspace=gone --quiet;"
                        " echo --workspace=work"},
            # The shell passes the launcher the words after a redirection too.
            {"id": "gw5", "name": "gw work, logged", "schedule": "every 1m",
             "command": "kiss-telegram --channel=-5 2>/dev/null --workspace=work --quiet"},
            {"id": "gw6", "name": "gw work, appended", "schedule": "every 1m",
             "command": 'kiss-telegram --channel=-6 >>"$HOME/gw.log" 2>&1 --workspace work'},
            {"id": "gw7", "name": "gw default, named", "schedule": "every 1m",
             "command": '"$HOME/bin/kiss-telegram" --channel=-7 --workspace default --quiet'
                        " # the bot"},
            # ... and after one that comes first: the chat too, and the launcher itself.
            {"id": "gw13", "name": "gw work, quiet", "schedule": "every 1m",
             "command": "kiss-telegram 2>/dev/null --channel=-13 --workspace=work --quiet"},
            {"id": "gw14", "name": "gw default, quiet", "schedule": "every 1m",
             "command": '2>>"$HOME/gw.log" "$(command -v kiss-telegram)" </dev/null'
                        " --channel -14"},
            # The CLI polls the last of two chats; with an admin option it polls none.
            {"id": "gw15", "name": "gw work, chat changed", "schedule": "every 1m",
             "command": "kiss-telegram --channel=-15 --workspace=work --channel -16"},
            {"id": "gw17", "name": "pending requests", "schedule": "every 1m",
             "command": "kiss-telegram --channel=-17 --list-pending"},
            # No account can be read off these: what follows the tick is not
            # understood, or a word of it only under bash (``sh`` runs it apart),
            # or the shell may put other words in a word's place.
            {"id": "gw8", "name": "gw of a dated log", "schedule": "every 1m",
             "command": 'kiss-telegram --channel=-8 --quiet > "$(date +%F).log"'},
            {"id": "gw9", "name": "gw of bash", "schedule": "every 1m",
             "command": "kiss-telegram --channel=-9 &>/dev/null --workspace=work"},
            {"id": "gw10", "name": "gw without a name", "schedule": "every 1m",
             "command": "kiss-telegram --channel=-10 --workspace"},
            {"id": "gw11", "name": "gw of a variable", "schedule": "every 1m",
             "command": "kiss-telegram --channel=-11 --quiet $EXTRA"},
            {"id": "gw12", "name": "gw of braces", "schedule": "every 1m",
             "command": "kiss-telegram --channel=-12 {--workspace=work,--quiet}"},
        ])
        by_name = {a["name"]: a for a in sidebar_panels.apps_status()}
        # The connected accounts, default first, each with the gateways of its own.
        self.assertEqual(by_name["telegram"]["accounts"], [
            {"name": "default", "channel": {"chats": ["-1", "-7", "-14"], "error": ""}},
            {"name": "work", "channel": {
                "chats": ["-2", "-3", "-5", "-6", "-13", "-16"], "error": "",
            }},
        ])
        self.assertEqual(by_name["brave"]["accounts"], [{"name": "default", "channel": None}])
        self.assertEqual(by_name["slack"]["accounts"], [])
        # The app's own channel, which a page from before accounts reads, is
        # the one its buttons act on: the default account's.
        self.assertEqual(
            by_name["telegram"]["channel"], {"chats": ["-1", "-7", "-14"], "error": ""},
        )
        # A connector that holds one account on a machine says why; one that
        # cannot be loaded, like every other, gives no reason.
        self.assertEqual(by_name["telegram"]["oneAccount"], "")
        self.assertIn("one account on this machine", by_name["imessage"]["oneAccount"])
        self.assertIn("one account on this machine", by_name["whatsapp"]["oneAccount"])
        self.assertEqual(sidebar_panels.one_account("no_such_channel"), "")

    def test_an_app_action_is_on_one_account(self) -> None:
        self.connect_telegram("default", "work")
        gateways = [
            {"id": "gw1", "name": "gw", "schedule": "every 1m",
             "command": "kiss-telegram --channel=-1 --quiet"},
            {"id": "gw2", "name": "gw work", "schedule": "every 1m",
             "command": "kiss-telegram --channel=-2 --workspace=work --quiet"},
            {"id": "gw2r", "name": "gw work, quiet", "schedule": "every 1m",
             "command": "kiss-telegram 2>/dev/null --channel=-22 --workspace=work --quiet"},
        ]
        cron_agent.save_jobs(gateways)
        default = {"name": "default", "channel": {"chats": ["-1"], "error": ""}}
        # Stop: the gateways of that account go, the one behind a redirection
        # too; the other account's stays.
        reply = sidebar_panels.app_action("stopChannel", "telegram", "work")
        self.assertEqual(
            (reply["action"], reply["app"], reply["account"], reply["error"]),
            ("stopChannel", "telegram", "work", ""),
        )
        telegram = {a["name"]: a for a in reply["apps"]}["telegram"]
        self.assertEqual(telegram["accounts"], [default, {"name": "work", "channel": None}])
        self.assertEqual([job["id"] for job in cron_agent.load_jobs()], ["gw1"])
        # Disconnect: the account's sign-in goes with its gateway, and no other's.
        cron_agent.save_jobs(gateways)
        reply = sidebar_panels.app_action("disconnect", "telegram", "work")
        self.assertEqual((reply["account"], reply["error"]), ("work", ""))
        telegram = {a["name"]: a for a in reply["apps"]}["telegram"]
        self.assertEqual(telegram["accounts"], [default])
        self.assertEqual([job["id"] for job in cron_agent.load_jobs()], ["gw1"])
        # What is no account name is refused before the schedule is touched,
        # the name that is none ("") too: the gateways stay, also the one
        # whose command names such an account.
        cron_agent.save_jobs([
            *gateways,
            {"id": "gw3", "name": "gw of no account", "schedule": "every 1m",
             "command": "kiss-telegram --channel=-3 --workspace='My Team' --quiet"},
            # The default account's stop leaves a gateway of another account
            # alone, wherever its command names the account, and one whose
            # account cannot be read.
            {"id": "gw4", "name": "gw work, logged", "schedule": "every 1m",
             "command": "kiss-telegram --channel=-4 2>/dev/null --workspace=work --quiet"},
            {"id": "gw5", "name": "gw of a dated log", "schedule": "every 1m",
             "command": 'kiss-telegram --channel=-5 --quiet > "$(date +%F).log"'},
            # An admin command of the CLI is no gateway: no stop removes it.
            {"id": "gw6", "name": "approve a pairing", "schedule": "every 1m",
             "command": "kiss-telegram --channel=-6 --approve=ABC123"},
        ])
        for action, account in (
            ("disconnect", "My Team"), ("stopChannel", "My Team"), ("stopChannel", ""),
        ):
            refused = sidebar_panels.app_action(action, "telegram", account)
            self.assertEqual(
                (refused["account"], refused["error"]),
                (account, f'{account!r} is not an account name: use lowercase letters, digits'
                          ' and "_", at most 32 characters'),
            )
        self.assertEqual(
            [job["id"] for job in cron_agent.load_jobs()],
            ["gw1", "gw2", "gw2r", "gw3", "gw4", "gw5", "gw6"],
        )
        telegram = {a["name"]: a for a in refused["apps"]}["telegram"]
        self.assertEqual([account["name"] for account in telegram["accounts"]], ["default"])
        # An action that names no account is on ``default``.
        reply = sidebar_panels.app_action("disconnect", "telegram")
        self.assertEqual((reply["account"], reply["error"]), ("default", ""))
        telegram = {a["name"]: a for a in reply["apps"]}["telegram"]
        self.assertEqual((telegram["authenticated"], telegram["accounts"]), (False, []))
        self.assertEqual(
            [job["id"] for job in cron_agent.load_jobs()],
            ["gw2", "gw2r", "gw3", "gw4", "gw5", "gw6"],
        )

    def test_an_app_action_takes_a_listed_account_whatever_its_name(self) -> None:
        # A Slack workspace from before account names had a rule: its name is
        # the folder's, and the probe lists it.  Windows takes no double quote
        # in a folder's name: the name there breaks the rule without one.
        name = "Team North" if sys.platform == "win32" else 'Team "North"'
        workspace = kiss_home() / "third_party_agents" / "slack" / name
        self.addCleanup(shutil.rmtree, workspace.parent, True)
        workspace.mkdir(parents=True)
        (workspace / "token.json").write_text(json.dumps({"access_token": "xoxp-test"}))
        cron_agent.save_jobs([
            {"id": "gw1", "name": "gw north", "schedule": "every 1m",
             "command": f"kiss-slack --channel=C1 --workspace={shlex.quote(name)} --quiet"},
        ])
        north = {"name": name, "channel": {"chats": ["C1"], "error": ""}}
        slack = {a["name"]: a for a in sidebar_panels.apps_status()}["slack"]
        self.assertEqual((slack["accounts"], slack["channel"]), ([north], None))
        reply = sidebar_panels.app_action("disconnect", "slack", name)
        self.assertEqual((reply["account"], reply["error"]), (name, ""))
        self.assertEqual({a["name"]: a for a in reply["apps"]}["slack"]["accounts"], [])
        self.assertEqual(cron_agent.load_jobs(), [])
        self.assertFalse(workspace.exists())

    def test_app_action_stops_the_channel_and_disconnects(self) -> None:
        self.write_brave_key()
        cron_agent.save_jobs([
            {"id": "gw1", "name": "gw", "schedule": "every 1m",
             "command": "kiss-slack --channel=C1 --quiet"},
            {"id": "gw1", "name": "gw copy", "schedule": "every 1m", "enabled": False,
             "command": "kiss-slack --channel=C2 --quiet"},
            {"id": "tg", "name": "tg", "schedule": "every 1m",
             "command": "kiss-telegram --channel=-1 --quiet"},
            {"id": "p1", "name": "Nightly", "schedule": "0 2 * * *", "prompt": "p"},
        ])
        # Stop: the app's gateways go, a paused one and one that shares an
        # id (a store edited by hand) too; nothing else does.
        reply = sidebar_panels.app_action("stopChannel", "slack")
        self.assertEqual(
            (reply["type"], reply["action"], reply["app"], reply["error"]),
            ("appsStatus", "stopChannel", "slack", ""),
        )
        by_name = {a["name"]: a for a in reply["apps"]}
        self.assertIsNone(by_name["slack"]["channel"])
        self.assertEqual(by_name["telegram"]["channel"], {"chats": ["-1"], "error": ""})
        self.assertIs(by_name["brave"]["authenticated"], True)
        self.assertEqual([job["id"] for job in cron_agent.load_jobs()], ["tg", "p1"])
        # An app without a channel has nothing to stop; an unknown button is refused.
        self.assertEqual(sidebar_panels.app_action("stopChannel", "brave")["error"], "")
        self.assertEqual(
            sidebar_panels.app_action("explode", "telegram")["error"], "unknown action 'explode'"
        )
        self.assertEqual([job["id"] for job in cron_agent.load_jobs()], ["tg", "p1"])

        # Disconnect: the stored sign-in goes and the apps are probed again;
        # the app's channel stops with it.
        probed = sidebar_panels._apps_attempted_at
        reply = sidebar_panels.app_action("disconnect", "brave")
        self.assertEqual(
            (reply["action"], reply["app"], reply["error"]), ("disconnect", "brave", "")
        )
        self.assertGreater(sidebar_panels._apps_attempted_at, probed)
        self.assertIs({a["name"]: a for a in reply["apps"]}["brave"]["authenticated"], False)
        self.assertFalse(_brave_config().exists())
        reply = sidebar_panels.app_action("disconnect", "telegram")
        self.assertEqual(reply["error"], "")
        self.assertIsNone({a["name"]: a for a in reply["apps"]}["telegram"]["channel"])
        self.assertEqual([job["id"] for job in cron_agent.load_jobs()], ["p1"])
        # What the disconnect answers is the error.
        self.assertEqual(
            sidebar_panels.app_action("disconnect", "no_such_app")["error"],
            "unknown connector 'no_such_app'",
        )

    def test_a_stop_takes_the_gateways_that_are_the_accounts_when_it_runs(self) -> None:
        work = {"id": "g", "name": "gw work", "schedule": "every 1m",
                "command": "kiss-telegram --channel=-1 --workspace=work --quiet"}
        personal = {**work, "command": work["command"].replace("=work", "=personal")}
        # Jobs saved under the id of the account's gateway (a store edited
        # by hand; the store gives each an id of its own) stay.
        cron_agent.save_jobs([
            work, {"id": "g", "name": "Nightly", "schedule": "0 2 * * *", "prompt": "p"}, personal,
        ])
        self.assertEqual([job["id"] for job in cron_agent.load_jobs()], ["g", "g-2", "g-3"])
        reply = sidebar_panels.app_action("stopChannel", "telegram", "work")
        self.assertEqual(reply["error"], "")
        self.assertEqual(
            [job.get("command", "") for job in cron_agent.load_jobs()], ["", personal["command"]]
        )
        # The Schedule subpanel saves an edit of the job as a stop comes to
        # the store: the gateway is another account's by the time the stop
        # reads it, and stays; one that is still the account's goes.
        other = {**work, "id": "h", "command": work["command"].replace("=-1", "=-2")}
        cron_agent.save_jobs([work, other])
        replies: list[dict[str, Any]] = []
        stop = threading.Thread(
            target=_apply_into, args=(replies, "stopChannel", "telegram", "work"), daemon=True,
        )
        at_the_store = Pause(
            cron_agent._jobs_lock.__wrapped__.__code__,  # type: ignore[attr-defined]
            functools.partial(on_thread, stop),
        )
        with at_the_store:
            stop.start()
            self.assertTrue(at_the_store.paused.wait(30))
            with cron_agent._jobs_lock(blocking=True):
                cron_agent.save_jobs([personal, other])
            at_the_store.release()
            stop.join(30)
        self.assertFalse(stop.is_alive() or at_the_store.expired)
        self.assertEqual([reply["error"] for reply in replies], [""])
        self.assertEqual([job["command"] for job in cron_agent.load_jobs()], [personal["command"]])
        # A store held elsewhere for longer than the action waits: the action
        # gives up with an error (it holds every Connectors reply meanwhile).
        cron_agent.save_jobs([work])
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(sidebar_panels, "STORE_LOCK_TIMEOUT_SECONDS", 0.3)
            with cron_agent._jobs_lock(blocking=True):
                busy = sidebar_panels.app_action("stopChannel", "telegram", "work")
        self.assertEqual(busy["error"], sidebar_panels.STORE_BUSY)
        self.assertEqual([job["command"] for job in cron_agent.load_jobs()], [work["command"]])

    def test_no_channel_is_stopped_while_the_schedule_cannot_be_read(self) -> None:
        self.connect_telegram("work")
        cron_agent.save_jobs([
            {"id": "gw", "name": "gw work", "schedule": "every 1m",
             "command": "kiss-telegram --channel=-1 --workspace=work --quiet"},
        ])
        # The job file an earlier release left is damaged: what the store
        # holds is not known, so the gateway may still be there.
        legacy = cron_agent._legacy_jobs_path()
        legacy.parent.mkdir(parents=True, exist_ok=True)
        legacy.write_text("{}")
        self.addCleanup(legacy.unlink, True)
        for action in ("stopChannel", "disconnect"):
            reply = sidebar_panels.app_action(action, "telegram", "work")
            self.assertIn("the cron job store cannot be read", reply["error"])
            # The sign-in is kept with the gateway that could not be stopped.
            telegram = {a["name"]: a for a in reply["apps"]}["telegram"]
            self.assertEqual([account["name"] for account in telegram["accounts"]], ["work"])
        legacy.unlink()
        self.assertEqual([job["id"] for job in cron_agent.load_jobs(strict=True)], ["gw"])

    def test_a_disconnect_reports_an_app_still_found_connected(self) -> None:
        # Another program keeps the sign-in (here one that writes the key
        # back as soon as it is gone, before the probe that follows the
        # disconnect): that probe finds the app connected again.
        self.write_brave_key()
        writes_back = functools.partial(
            _restore_when_removed, _brave_config(), _brave_config().read_text(),
        )
        with Pause(auth_status.probe_statuses.__code__, writes_back):
            reply = sidebar_panels.app_action("disconnect", "brave")
        self.assertEqual(
            reply["error"],
            'The account "default" of Brave Search still shows as connected after the disconnect.',
        )
        self.assertIs({a["name"]: a for a in reply["apps"]}["brave"]["authenticated"], True)

    def test_a_disconnect_is_not_answered_by_a_probe_that_began_before_it(self) -> None:
        # A poll's probe under way when the sign-in goes may have read it
        # already: the disconnect waits for that probe, then probes
        # itself.  Here the poll's probe has read the sign-in and still
        # holds the apps when the disconnect asks for them.
        self.write_brave_key()
        replies: list[dict[str, Any]] = []
        _after_a_stale_poll(threading.Thread(
            target=_apply_into, args=(replies, "disconnect", "brave"), daemon=True,
        ))
        (reply,) = replies
        self.assertEqual(reply["error"], "")
        self.assertIs({a["name"]: a for a in reply["apps"]}["brave"]["authenticated"], False)

    def test_replies_are_numbered_in_the_order_they_were_read(self) -> None:
        # Replies may reach a page in another order than they were made
        # in (a remote machine's poll and its action travel on different
        # lanes): each names the daemon's run and its number in it, so
        # that the page keeps to the newest.
        cron_agent.save_jobs([
            {"id": "gw1", "name": "gw", "schedule": "every 1m",
             "command": "kiss-slack --channel=C1 --quiet"},
        ])
        poll = sidebar_panels.apps_reply()
        stopped = sidebar_panels.app_action("stopChannel", "slack")
        later = sidebar_panels.apps_reply(refresh=True)
        self.assertEqual(poll["type"], "appsStatus")
        self.assertEqual(
            {a["name"]: a for a in poll["apps"]}["slack"]["channel"],
            {"chats": ["C1"], "error": ""},
        )
        self.assertIsNone({a["name"]: a for a in later["apps"]}["slack"]["channel"])
        self.assertTrue(poll["run"])
        self.assertEqual((stopped["run"], later["run"]), (poll["run"], poll["run"]))
        self.assertLess(poll["serial"], stopped["serial"])
        self.assertLess(stopped["serial"], later["serial"])

    def test_simultaneous_refreshes_share_one_probe(self) -> None:
        # Refreshes that overlap (the refresh buttons of several pages)
        # are all answered by the one probe that starts after they
        # asked: none probes again behind it, so a popup's action waits
        # for one probe, not for one each.  They all ask while a reading
        # holds the apps.
        self.write_brave_key()
        before = sidebar_panels.apps_reply()
        _brave_config().unlink()
        replies = _queued_refreshes(4)
        cron_agent.save_jobs([
            {"id": "gw1", "name": "gw", "schedule": "every 1m",
             "command": "kiss-slack --channel=C1 --quiet"},
        ])
        after = sidebar_panels.apps_reply()
        # One probe: it had finished when the first caller returned, and
        # every caller is told what it found (the key gone).
        self.assertLessEqual(sidebar_panels._apps_attempted_at, min(at for at, _ in replies))
        for _, reply in replies:
            by_name = {a["name"]: a for a in reply["apps"]}
            self.assertIs(by_name["brave"]["authenticated"], False)
            self.assertIsNone(by_name["slack"]["channel"])
        # The replies are still numbered in the order they were read in:
        # each has its own number, between those of the reading before
        # them and of the one after, which alone shows the new channel.
        serials = sorted(reply["serial"] for _, reply in replies)
        self.assertEqual(len(set(serials)), 4)
        self.assertLess(before["serial"], serials[0])
        self.assertLess(serials[-1], after["serial"])
        self.assertEqual(
            {a["name"]: a for a in after["apps"]}["slack"]["channel"],
            {"chats": ["C1"], "error": ""},
        )

    def test_a_poll_queued_behind_a_probe_slower_than_the_ttl_shares_it(self) -> None:
        # The cache is aged from when the probe ended: a poll that waited
        # longer than the TTL for a probe is answered by it, and probes no
        # more (each page queued behind it would wait for one more probe).
        # The second poll is let go only once it waits for the apps lock.
        _expire_apps_cache()
        replies: list[tuple[float, dict[str, Any]]] = []
        errors: list[BaseException] = []
        polls = [
            threading.Thread(target=_refresh_apps, args=(replies, errors, False), daemon=True)
            for _ in range(2)
        ]
        probing = Pause(auth_status.probe_statuses.__code__, any_call)
        queued = threading.Event()
        asking = Pause(
            sidebar_panels._apps_lock_of.__code__, functools.partial(noted_on, polls[1], queued),
        )
        started: list[threading.Thread] = []
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(sidebar_panels, "APPS_STATUS_TTL_SECONDS", 1.0)
            try:
                with Pauses(probing, asking):
                    polls[0].start()
                    started.append(polls[0])
                    self.assertTrue(probing.paused.wait(30))
                    time.sleep(1.1)
                    asked_at = time.monotonic()
                    polls[1].start()
                    started.append(polls[1])
                    self.assertTrue(queued.wait(30))
            finally:
                _join_all(started, 120)
        self.assertFalse(probing.expired)
        self.assertEqual(errors, [])
        self.assertEqual(len(replies), 2)
        self.assertEqual(replies[0][1]["apps"], replies[1][1]["apps"])
        self.assertLess(sidebar_panels._apps_started_at, asked_at)

    def test_a_refresh_is_not_answered_by_a_probe_that_started_before_it(self) -> None:
        # A poll's probe is under way when a sign-in changes (a sync of
        # KISS Connect wrote or removed it) and the page asks again: the
        # probe read the sign-ins before the change, so the refresh
        # probes again and shows it.
        # Here the poll's probe has read the sign-in and still holds the
        # apps when the sign-in goes and the refresh asks.
        self.write_brave_key()
        replies: list[tuple[float, dict[str, Any]]] = []
        errors: list[BaseException] = []
        _after_a_stale_poll(threading.Thread(
            target=_unlink_and_refresh, args=(_brave_config(), replies, errors), daemon=True,
        ))
        self.assertEqual(errors, [])
        ((_at, reply),) = replies
        self.assertIs({a["name"]: a for a in reply["apps"]}["brave"]["authenticated"], False)

    def test_a_probe_that_fails_keeps_the_apps_and_is_shared_too(self) -> None:
        # No interpreter starts from this PYTHONHOME, so the subprocess
        # of the probe (and of a disconnect) dies before it prints
        # anything.  The apps stay those of the last probe that
        # answered (the key, removed since, still shows), and the
        # failed probe answers every refresh that waited for it.
        self.write_brave_key()
        shown = sidebar_panels.apps_reply()["apps"]
        _brave_config().unlink()
        with pytest.MonkeyPatch.context() as patch:
            patch.setenv("PYTHONHOME", os.devnull)
            started = time.monotonic()
            replies = _queued_refreshes(4)
            probed_at = sidebar_panels._apps_attempted_at
            failed = sidebar_panels.app_action("disconnect", "brave")
        self.assertLess(started, probed_at)
        self.assertLessEqual(probed_at, min(at for at, _ in replies))
        self.assertEqual([reply["apps"] for _, reply in replies], [shown] * 4)
        # The disconnect says that it did not run, with the apps as they were.
        self.assertEqual(failed["error"], "the disconnect did not finish")
        self.assertEqual(failed["apps"], shown)
        # With an interpreter again, the next probe finds the key gone.
        by_name = {a["name"]: a for a in sidebar_panels.apps_reply(refresh=True)["apps"]}
        self.assertIs(by_name["brave"]["authenticated"], False)

    def test_an_action_that_raises_is_answered_with_its_error(self) -> None:
        # The cron store cannot be written, so removing the channel's job
        # raises: the history database refuses writes on the connection
        # the action saves through (SQLite's ``query_only``).  The page
        # shows the action as under way until its reply: one is returned
        # all the same, with what was raised and without apps, as none
        # were read.
        cron_agent.save_jobs([
            {"id": "gw1", "name": "gw", "schedule": "every 1m",
             "command": "kiss-slack --channel=C1 --quiet"},
        ])
        db = th._get_db()
        db.execute("PRAGMA query_only = ON")
        try:
            reply = sidebar_panels.app_action("stopChannel", "slack")
        finally:
            db.execute("PRAGMA query_only = OFF")
        error = reply.pop("error")
        self.assertEqual(
            reply,
            {"type": "appsStatus", "action": "stopChannel", "app": "slack", "account": "default"},
        )
        self.assertEqual(error, "OperationalError: attempt to write a readonly database")
        self.assertEqual([job["id"] for job in cron_agent.load_jobs()], ["gw1"])


class TestSidebarPanelCommandsOverLocal(_StoreTestCase):
    """``getCronJobs`` / ``getAppsStatus`` get direct replies over a local connection.

    Same-machine clients (the ``sorcar`` CLI, ``run_agent`` sub-agents)
    reach the daemon through its local connection.
    """

    def setUp(self) -> None:
        # Each cleanup is registered as its resource is taken, so a failed
        # step undoes the earlier ones in reverse: the daemon stops, then
        # its loop, then the directory goes and the store comes back.
        super().setUp()
        self.addCleanup(super().tearDown)
        tmp = self.enterContext(tempfile.TemporaryDirectory(ignore_cleanup_errors=True))
        self.loop = asyncio.new_event_loop()
        loop_thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        loop_thread.start()
        self.addCleanup(_stop_loop_thread, self.loop, loop_thread)
        self.server = RemoteAccessServer(
            local_endpoint_file=os.path.join(tmp, "sorcar-local.json"),
            url_file=os.path.join(tmp, "remote-url.json"),
        )
        self.addCleanup(_stop_threaded_daemon, self.server, self.loop)
        asyncio.run_coroutine_threadsafe(
            self.server.start_private_async(), self.loop,
        ).result(timeout=30)

    def tearDown(self) -> None:
        """Nothing here: setUp registered every cleanup, the store's restore included."""

    def _run(
        self, talk: Coroutine[Any, Any, list[dict[str, Any]]], seconds: float,
    ) -> list[dict[str, Any]]:
        """Run *talk* on the daemon's loop for at most *seconds*; cancel it if it is not done."""
        future = asyncio.run_coroutine_threadsafe(talk, self.loop)
        try:
            return future.result(timeout=seconds)
        finally:
            # A talk that timed out closes its connection (its finally runs).
            future.cancel()

    def _ask(self, *commands: dict[str, Any], replies: int = 0) -> list[dict[str, Any]]:
        """Send *commands* on one connection; return one reply per command, or *replies* of them."""

        async def _talk() -> list[dict[str, Any]]:
            reader, writer = await open_local_connection(self.server)
            try:
                for command in commands:
                    writer.write(json.dumps(command).encode() + b"\n")
                await writer.drain()
                events = []
                for _ in range(replies or len(commands)):
                    line = await asyncio.wait_for(reader.readline(), timeout=60)
                    events.append(json.loads(line))
                return events
            finally:
                writer.close()
                await writer.wait_closed()

        return self._run(_talk(), 90)

    def _list_while_installing(
        self, install: dict[str, Any], listing: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """Send *install*, held as it begins, then *listing*, held once it has read the skills.

        The install then ends; its reply is returned first, and, once the
        listing is let go, the two lists that come after it, in the order
        they came.  The install's own list may not come before the older one.
        """
        installing = Pause(skill_install._install.__code__, any_call)
        reading = Pause(skill_install._skill_name.__code__, any_call)

        async def _talk() -> list[dict[str, Any]]:
            reader, writer = await open_local_connection(self.server)
            loop = asyncio.get_running_loop()
            try:
                with Pauses(installing, reading):
                    for cmd, held in ((install, installing), (listing, reading)):
                        writer.write(json.dumps(cmd).encode() + b"\n")
                        await writer.drain()
                        self.assertTrue(await loop.run_in_executor(None, held.paused.wait, 30))
                    installing.release()
                    events = [json.loads(await asyncio.wait_for(reader.readline(), timeout=60))]
                    with self.assertRaises(TimeoutError, msg="the fresh list overtook the older"):
                        await asyncio.wait_for(reader.readline(), timeout=1.0)
                    reading.release()
                    for _ in range(2):
                        line = await asyncio.wait_for(reader.readline(), timeout=60)
                        events.append(json.loads(line))
                return events
            finally:
                writer.close()
                await writer.wait_closed()

        return self._run(_talk(), 150)

    def test_get_cron_jobs(self) -> None:
        cron_agent.save_jobs([
            {"id": "j1", "name": "Nightly", "schedule": "0 2 * * *", "prompt": "p"},
        ])
        (event,) = self._ask({"type": "getCronJobs"})
        self.assertEqual(event["type"], "cronJobs")
        self.assertEqual([j["name"] for j in event["jobs"]], ["Nightly"])

    def test_get_apps_status(self) -> None:
        self.write_brave_key()
        (event,) = self._ask({"type": "getAppsStatus", "refresh": True})
        self.assertEqual(event["type"], "appsStatus")
        by_name = {a["name"]: a for a in event["apps"]}
        self.assertIs(by_name["brave"]["authenticated"], True)
        # The reply repeats whether it answers a refresh (P258-3).
        self.assertEqual(set(event), {"type", "apps", "run", "serial", "refresh"})
        self.assertIs(event["refresh"], True)
        (polled,) = self._ask({"type": "getAppsStatus"})
        self.assertIs(polled["refresh"], False)

    def test_app_action(self) -> None:
        cron_agent.save_jobs([
            {"id": "gw1", "name": "gw", "schedule": "every 1m",
             "command": "kiss-slack --channel=C1 --workspace=work --quiet"},
        ])
        (listed,) = self._ask({"type": "getAppsStatus"})
        slack = {a["name"]: a for a in listed["apps"]}["slack"]
        self.assertIsNone(slack["channel"])
        self.assertIs(slack["gateway"], True)
        # A stop that names no account is on ``default``, which has no gateway.
        (kept,) = self._ask({"type": "appAction", "action": "stopChannel", "app": "slack"})
        self.assertEqual((kept["account"], kept["error"]), ("default", ""))
        self.assertEqual([job["id"] for job in cron_agent.load_jobs()], ["gw1"])
        # An account that is no string names none, the default one neither:
        # nothing is stopped and no sign-in forgotten.
        self.write_brave_key()
        for account in (42, None, ["work"]):
            (refused,) = self._ask(
                {"type": "appAction", "action": "disconnect", "app": "brave", "account": account},
            )
            self.assertEqual(
                (refused["type"], refused["action"], refused["app"], refused["account"]),
                ("appsStatus", "disconnect", "brave", ""),
            )
            self.assertIn("'' is not an account name", refused["error"])
        self.assertTrue(_brave_config().exists())
        # The stop is answered from a background task, the command without
        # its app at once: the two replies come in either order.
        replies = {event["type"]: event for event in self._ask(
            {"type": "appAction", "action": "stopChannel", "app": "slack", "account": "work"},
            {"type": "appAction", "action": "stopChannel"},
        )}
        stopped = replies["appsStatus"]
        self.assertEqual(
            (stopped["action"], stopped["app"], stopped["account"], stopped["error"]),
            ("stopChannel", "slack", "work", ""),
        )
        self.assertIsNone({a["name"]: a for a in stopped["apps"]}["slack"]["channel"])
        self.assertEqual(cron_agent.load_jobs(), [])
        self.assertEqual(replies["error"]["text"], "Invalid appAction command: missing app")
        # The action's reply is the newer of the two for the page.
        self.assertEqual(stopped["run"], listed["run"])
        self.assertGreater(stopped["serial"], listed["serial"])

    def test_skills_are_searched_checked_installed_listed_and_deleted(self) -> None:
        """The four Skills commands against a local registry, archive host and judge."""
        with (
            tempfile.TemporaryDirectory() as tmp,
            pytest.MonkeyPatch.context() as patch,
            serve_registry() as registry,
        ):
            # A home without skills, and the two hosts and the judge served locally.
            patch.setenv("HOME", tmp)
            patch.setenv("USERPROFILE", tmp)  # what Path.home() reads on Windows
            patch.setenv("KISS_HOME", os.path.join(tmp, "kiss-home"))
            patch.setenv("KISS_SKILLS_REGISTRY_URL", registry.url)
            patch.setenv("KISS_SKILLS_ARCHIVE_URL", registry.url)
            patch.setenv("KISS_SKILL_JUDGE_MODEL", JUDGE)
            registry.searches["hello"] = [
                {"source": "acme/tools", "skillId": "hello", "name": "hello", "installs": 7},
            ]
            registry.archives["acme/tools"] = tarball(
                {"skills/hello/SKILL.md": skill_md("hello", "Greet the user by name.\n")},
            )
            project = Path(tmp, "project")
            notes = project / ".claude" / "skills" / "local-notes"
            notes.mkdir(parents=True)
            (notes / "SKILL.md").write_bytes(skill_md("local-notes", description="Keeps notes."))
            here = {"workDir": str(project)}
            with register_judge(registry):
                (found,) = self._ask(
                    {"type": "searchSkills", "query": "hello", "generation": 7, **here},
                )
                # An install answers with its outcome, then with the folder's fresh list,
                # which lands after a list read while the install ran and delivered after it.
                done, stale, listed = self._list_while_installing(
                    {"type": "installSkill", "id": "acme/tools/hello", **here},
                    {"type": "getSkills", **here},
                )
                self.assertEqual(
                    [skill["name"] for skill in stale["skills"]], ["local-notes"],
                )
                (again,) = self._ask({"type": "searchSkills", "query": "hello", **here})
                (taken,) = self._ask({"type": "installSkill", "id": "acme/tools/hello", **here})
                (elsewhere,) = self._ask({"type": "getSkills", "workDir": tmp})
                (invalid,) = self._ask({"type": "installSkill"})
                # Text no URL carries (half a surrogate pair) is answered all the same.
                (odd,) = self._ask(
                    {"type": "searchSkills", "query": "\ud800hello", "generation": 9, **here},
                )
                # A delete answers with its outcome alone: the page asks for the list.
                (other,) = self._ask(
                    {"type": "deleteSkill", "name": "hello", "source": "project", **here},
                )
                (deleted,) = self._ask(
                    {"type": "deleteSkill", "name": "hello", "source": "user", **here},
                )
                (left,) = self._ask({"type": "getSkills", **here})
                (unplaced,) = self._ask({"type": "deleteSkill", "name": "hello", "source": "user"})
                (unsourced,) = self._ask({"type": "deleteSkill", "name": "hello", **here})
                # A check that asks for a review names it, and "Add anyway" answers that one:
                # a page that shows another review of the skill does not add what it never saw.
                registry.audits["acme/tools/hello"] = [{"provider": "Snyk", "status": "fail"}]
                add = {"type": "installSkill", "id": "acme/tools/hello", **here}
                (asked,) = self._ask(add)
                (unanswered,) = self._ask({**add, "force": True, "review": "0" * 64})
                added, _ = self._ask({**add, "force": True, "review": asked["review"]}, replies=2)
        row = {
            "id": "acme/tools/hello", "name": "hello", "source": "acme/tools", "installs": 7,
            "url": registry.url + "/acme/tools/hello", "installed": False,
        }
        # The reply names the search it answers: the page shows the newest one's only.
        self.assertEqual(
            found,
            {"type": "skillSearch", "query": "hello", "results": [row], "error": "",
             "generation": 7},
        )
        self.assertEqual(
            (done["type"], done["id"], done["status"], done["name"]),
            ("skillInstall", "acme/tools/hello", "installed", "hello"),
        )
        # Each row says whether its skill can be deleted and where it is (the home is the test's).
        hello = {
            "name": "hello", "description": "Says hello to the user.", "source": "user",
            "deletable": True, "location": str(Path("~", "kiss-home", "skills", "hello")),
        }
        notes_row = {
            "name": "local-notes", "description": "Keeps notes.", "source": "claude-project",
            "deletable": True,
            "location": str(Path("~", "project", ".claude", "skills", "local-notes")),
        }
        # The list names the folder its command did: the page drops another folder's.
        self.assertEqual(
            listed,
            {"type": "skills", "error": "", "skills": [hello, notes_row], "workDir": str(project),
             "listGeneration": 0},
        )
        self.assertIs(again["results"][0]["installed"], True)
        self.assertEqual(again["generation"], 0, "an unstamped search is answered with 0")
        self.assertEqual(
            (taken["status"], taken["message"]),
            ("error", "A skill named hello is already installed."),
        )
        self.assertEqual(
            (asked["status"], unanswered["status"], unanswered["review"], added["status"]),
            ("review", "review", asked["review"], "installed"),
        )
        # The list is the named folder's: another one has the user's skill only.
        self.assertEqual((elsewhere["skills"], elsewhere["workDir"]), ([hello], tmp))
        # A command without the skill's id is refused before anything is fetched.
        self.assertEqual(invalid["type"], "error")
        self.assertIn("id", invalid["text"])
        self.assertEqual(
            odd,
            {"type": "skillSearch", "query": "\ud800hello", "results": [], "error": "",
             "generation": 9},
        )
        # The skill of that name the agent uses is the user's, and only that one is deleted.
        # Refused or done, the reply names the folder its command did: the page drops the
        # answer for a folder it has left.
        self.assertEqual(
            other,
            {"type": "skillDelete", "name": "hello", "source": "project", "ok": False,
             "message": "There is no skill named hello to delete.", "workDir": str(project)},
        )
        self.assertEqual(
            deleted,
            {"type": "skillDelete", "name": "hello", "source": "user", "ok": True,
             "message": "Deleted the skill hello.", "workDir": str(project)},
        )
        self.assertEqual(left["skills"], [notes_row])
        # A command that names no folder is answered without one.
        self.assertEqual(
            unplaced,
            {"type": "skillDelete", "name": "hello", "source": "user", "ok": False,
             "message": "There is no skill named hello to delete."},
        )
        self.assertEqual(unsourced["type"], "error")
        self.assertIn("source", unsourced["text"])

    def test_packages_are_searched_checked_installed_listed_and_deleted(self) -> None:
        """The four commands of the Extensions and Plugins tabs against local hosts and a judge."""
        with (
            tempfile.TemporaryDirectory() as tmp,
            pytest.MonkeyPatch.context() as patch,
            serve_registry() as registry,
        ):
            # A home with nothing installed; a marketplace, GitHub and the judge served locally.
            patch.setenv("HOME", tmp)
            patch.setenv("USERPROFILE", tmp)  # what Path.home() reads on Windows
            patch.setenv("KISS_HOME", os.path.join(tmp, "kiss-home"))
            patch.setenv("KISS_EXTENSIONS_CATALOG_URL", registry.url + "/extensions.json")
            patch.setenv("KISS_GITHUB_RAW_URL", registry.url + "/raw")
            patch.setenv("KISS_GITHUB_API_URL", registry.url + "/api")
            patch.setenv("KISS_SKILLS_ARCHIVE_URL", registry.url)
            patch.setenv("KISS_PLUGIN_MARKETPLACES", "acme/market")
            patch.setenv("KISS_SKILL_JUDGE_MODEL", JUDGE)
            registry.replies["/raw/acme/market/HEAD/.claude-plugin/marketplace.json"] = json_reply({
                "plugins": [{
                    "name": "greeter", "source": "./plugins/greeter", "description": "Greets.",
                }],
            })
            registry.archives["acme/market"] = tarball({
                "plugins/greeter/.claude-plugin/plugin.json": json.dumps({
                    "name": "greeter", "version": "1.2.0", "description": "Greets the user.",
                }).encode(),
                "plugins/greeter/skills/hello/SKILL.md": skill_md(
                    "hello", "Greet the user by name.\n",
                ),
            })
            plugin = {"kind": "plugin"}
            search = {"type": "searchPackages", "query": "greeter", **plugin}
            with register_judge(registry):
                (found,) = self._ask({**search, "generation": 5})
                # What the row says is what an install sends back.
                place = {
                    key: found["results"][0][key] for key in ("id", "repo", "ref", "path", "name")
                }
                install = {"type": "installPackage", **place, **plugin}
                (done,) = self._ask(install)
                (listed,) = self._ask({"type": "getPackages", **plugin})
                (skills,) = self._ask({"type": "getSkills", "workDir": tmp, "listGeneration": 2})
                (again,) = self._ask(search)
                (taken,) = self._ask({**install, "force": True})
                (none,) = self._ask({"type": "getPackages", "kind": "extension"})
                (unknown,) = self._ask({"type": "getPackages", "kind": "theme"})
                (unkinded,) = self._ask({"type": "searchPackages", "query": "greeter"})
                (unplaced,) = self._ask(
                    {"type": "installPackage", "id": place["id"], "repo": "acme/market",
                     "name": "greeter", **plugin},
                )
                # A delete answers with its outcome alone: the page asks for the lists.
                (deleted,) = self._ask({"type": "deletePackage", "name": "greeter", **plugin})
                (gone,) = self._ask({"type": "deletePackage", "name": "greeter", **plugin})
                (after,) = self._ask({"type": "getPackages", "listGeneration": 3, **plugin})
                # A plugin whose check asks for a review is added by the answer to that review.
                registry.archives["acme/kit"] = tarball({
                    ".claude-plugin/plugin.json": json.dumps({
                        "name": "kit",
                        "mcpServers": {"docs": {"type": "http", "url": "https://example.com/mcp"}},
                    }).encode(),
                })
                kit = {
                    "type": "installPackage", "id": "kit", "repo": "acme/kit", "ref": "",
                    "path": "", "name": "kit", **plugin,
                }
                (asked,) = self._ask(kit)
                (unanswered,) = self._ask({**kit, "force": True, "review": "0" * 64})
                (added,) = self._ask({**kit, "force": True, "review": asked["review"]})
        row = {
            "id": "plugin:acme/market::plugins/greeter:greeter", "name": "greeter",
            "description": "Greets.", "source": "acme/market/plugins/greeter",
            "url": "https://github.com/acme/market/tree/HEAD/plugins/greeter", "stars": None,
            "repo": "acme/market", "ref": "", "path": "plugins/greeter", "installed": False,
        }
        # The reply names the tab and the search it answers.
        self.assertEqual(
            found,
            {"type": "packageSearch", "kind": "plugin", "query": "greeter", "results": [row],
             "error": "", "generation": 5},
        )
        self.assertEqual(
            done,
            {"type": "packageInstall", "kind": "plugin", "id": row["id"], "status": "installed",
             "name": "greeter", "message": "Installed greeter: the security check passed.",
             "findings": []},
        )
        self.assertEqual(
            listed,
            {"type": "packages", "kind": "plugin", "error": "", "listGeneration": 0, "packages": [{
                "name": "greeter", "description": "Greets the user.", "version": "1.2.0",
                "source": row["source"], "url": row["url"], "summary": "1 skill", "notes": [],
            }]},
        )
        # The plugin's skill is the agent's, and goes with the plugin only.
        self.assertEqual(
            [(skill["name"], skill["source"], skill["deletable"]) for skill in skills["skills"]],
            [("greeter:hello", "plugin", False)],
        )
        # A refresh's list repeats its generation, an unstamped one 0
        # (``listed`` above): P258-4.
        self.assertEqual((skills["listGeneration"], after["listGeneration"]), (2, 3))
        self.assertEqual(
            (asked["status"], unanswered["status"], unanswered["review"], added["status"]),
            ("review", "review", asked["review"], "installed"),
        )
        self.assertIs(again["results"][0]["installed"], True)
        self.assertEqual(again["generation"], 0, "an unstamped search is answered with 0")
        self.assertEqual(
            (taken["status"], taken["message"]),
            ("error", "The plugin greeter is already installed."),
        )
        self.assertEqual(
            none,
            {"type": "packages", "kind": "extension", "packages": [], "error": "",
             "listGeneration": 0},
        )
        self.assertEqual(
            unknown,
            {"type": "packages", "kind": "theme", "packages": [],
             "error": "Not a kind of package: an extension or a plugin.", "listGeneration": 0},
        )
        # A command without its kind, or without the place to install from, is refused.
        self.assertEqual(
            (unkinded["type"], unkinded["text"]),
            ("error", "Invalid searchPackages command: missing kind"),
        )
        self.assertEqual(
            (unplaced["type"], unplaced["text"]),
            ("error", "Invalid installPackage command: missing ref, path"),
        )
        self.assertEqual(
            deleted,
            {"type": "packageDelete", "kind": "plugin", "name": "greeter", "ok": True,
             "message": "Deleted the plugin greeter."},
        )
        self.assertEqual(
            gone,
            {"type": "packageDelete", "kind": "plugin", "name": "greeter", "ok": False,
             "message": "There is no plugin named greeter to delete."},
        )
        self.assertEqual(after["packages"], [])

    def test_get_spend_report(self) -> None:
        db_dir = self.enterContext(tempfile.TemporaryDirectory(ignore_cleanup_errors=True))
        self.addCleanup(restore_persistence, redirect_persistence(db_dir))
        key, noon = _noon(2)
        _spent("claude-fable-5-1", 0.75, 500, noon)
        (event,) = self._ask({"type": "getSpendReport"})
        self.assertEqual(event, {
            "type": "spendReport",
            "total": {"cost": 0.75, "tokens": 500, "tasks": 1},
            "days": [{"date": key, "cost": 0.75, "tokens": 500, "tasks": 1}],
            "totalByModel": [
                {"model": "claude-fable-5-1", "cost": 0.75, "tokens": 500, "tasks": 1}
            ],
            "daysByModel": {
                key: [{"model": "claude-fable-5-1", "cost": 0.75, "tokens": 500, "tasks": 1}]
            },
        })


    def test_get_recommendations(self) -> None:
        """The reply is the stored list without what the user ran since; a click is recorded.

        Empty before the first run.  ``recommendationClicked`` has no
        reply: the click shows in the record the next run reads.  The
        row the user opened and sent is deleted from the stored list:
        the reply lacks it while its task runs and once it completed.
        ``recommendationSeen`` has no reply either: the row the card
        has shown is deleted from the stored list.
        """
        from kiss.agents.seas.recommendations import feedback, recommendations_sea

        files = (recommendations_sea.recommendations_file(), feedback.feedback_file())
        saved = [path.read_text() if path.exists() else None for path in files]
        db_dir = self.enterContext(tempfile.TemporaryDirectory(ignore_cleanup_errors=True))
        self.addCleanup(restore_persistence, redirect_persistence(db_dir))
        try:
            for path in files:
                path.unlink(missing_ok=True)
            (empty,) = self._ask({"type": "getRecommendations"})
            fifty = [f"Tidy the notes of meeting {i}." for i in range(50)]
            assert recommendations_sea.save_recommendations(fifty) == (
                "Saved 50 recommendations."
            )
            generated = json.loads(files[0].read_text())["generatedAt"]
            (event,) = self._ask({"type": "getRecommendations"})
            click = {"type": "recommendationClicked", "task": fifty[2]}
            (refused,) = self._ask(click, click | {"position": 3, "shown": 50}, replies=1)
            deadline = time.monotonic() + 30
            while not feedback.load_feedback()["clicks"] and time.monotonic() < deadline:
                time.sleep(0.05)
            clicks = feedback.load_feedback()["clicks"]
            task_id, _ = th._add_task(fifty[2], "", {})
            (running,) = self._ask({"type": "getRecommendations"})
            kept = json.loads(files[0].read_text())["tasks"]
            th._save_task_result("done", task_id=task_id, success=True)
            (done,) = self._ask({"type": "getRecommendations"})
            seen = {"type": "recommendationSeen"}
            (unnamed,) = self._ask(seen)
            (shown,) = self._ask(
                seen | {"task": fifty[4]}, {"type": "getRecommendations"}, replies=1,
            )
            deadline = time.monotonic() + 30
            while fifty[4] in shown["tasks"] and time.monotonic() < deadline:
                time.sleep(0.05)
                (shown,) = self._ask({"type": "getRecommendations"})
            # A store the daemon cannot write keeps the sentence, and the
            # command is answered by nothing, not by an error.
            with _takes_no_new_file(files[0].parent):
                (unwritable,) = self._ask(
                    seen | {"task": fifty[5]}, {"type": "getRecommendations"}, replies=1,
                )
        finally:
            for path, text in zip(files, saved):
                if text is None:
                    path.unlink(missing_ok=True)
                else:
                    path.write_text(text)
        self.assertEqual(empty, {"type": "recommendations", "generatedAt": 0, "tasks": []})
        stored = {"type": "recommendations", "generatedAt": int(generated * 1000)}
        self.assertEqual(event, stored | {"tasks": fifty})
        self.assertEqual(
            (refused["type"], refused["text"]),
            ("error", "Invalid recommendationClicked command: missing position, shown"),
        )
        self.assertEqual(
            [(c["task"], c["position"], c["shown"]) for c in clicks], [(fifty[2], 3, 50)],
        )
        self.assertEqual(running, stored | {"tasks": fifty[:2] + fifty[3:]})
        self.assertEqual(kept, fifty[:2] + fifty[3:])
        self.assertEqual(done, running)
        self.assertEqual(
            (unnamed["type"], unnamed["text"]),
            ("error", "Invalid recommendationSeen command: missing task"),
        )
        self.assertEqual(shown, stored | {"tasks": fifty[:2] + fifty[3:4] + fifty[5:]})
        self.assertEqual(unwritable, shown)

    def test_an_apps_probe_does_not_hold_up_later_commands(self) -> None:
        """The probe runs in the background: a command sent right after
        getAppsStatus on the same connection is answered while the probe
        is still held, and the apps come once it is let go."""
        probing = Pause(auth_status.probe_statuses.__code__, any_call)

        async def _talk() -> list[dict[str, Any]]:
            reader, writer = await open_local_connection(self.server)
            loop = asyncio.get_running_loop()
            try:
                with probing:
                    refresh = {"type": "getAppsStatus", "refresh": True}
                    writer.write(json.dumps(refresh).encode() + b"\n")
                    await writer.drain()
                    self.assertTrue(await loop.run_in_executor(None, probing.paused.wait, 30))
                    writer.write(json.dumps({"type": "getCronJobs"}).encode() + b"\n")
                    await writer.drain()
                    events = [json.loads(await asyncio.wait_for(reader.readline(), timeout=60))]
                events.append(json.loads(await asyncio.wait_for(reader.readline(), timeout=60)))
                return events
            finally:
                writer.close()
                await writer.wait_closed()

        events = self._run(_talk(), 150)
        self.assertFalse(probing.expired)
        self.assertEqual([e["type"] for e in events], ["cronJobs", "appsStatus"])


if __name__ == "__main__":
    unittest.main()
