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
import concurrent.futures
import datetime
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.sorcar import cron_agent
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
from kiss.tests.agents.sorcar.test_history_date_range import (
    _redirect,
    _restore,
    _set_timestamp,
)
from kiss.tests.local_ws import open_local_connection


def _brave_config() -> Path:
    return kiss_home() / "third_party_agents" / "brave_search" / "config.json"


def _expire_apps_cache() -> None:
    """Forget the apps-status probe cache so the next call probes again.

    Any earlier test in the process that opened a webapp sidebar may have
    probed within the TTL, and its answer would be served.
    """
    sidebar_panels._apps_attempted_at = -math.inf
    sidebar_panels._apps_cache = []


def _restore_when_removed(path: Path, text: str, stop: threading.Event) -> None:
    """Write *text* back to *path* whenever it is gone, until *stop* is set."""
    while not stop.wait(0.005):
        if not path.exists():
            path.write_text(text)


def _refresh_apps_together(
    gate: threading.Barrier, replies: list[tuple[float, dict[str, Any]]],
) -> None:
    """Ask for a re-probed reply together with *gate*'s other callers; note it and when."""
    gate.wait()
    reply = sidebar_panels.apps_reply(refresh=True)
    replies.append((time.monotonic(), reply))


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
    """The machine row's host lookup runs on its own thread and is waited for at most
    ``DNS_TIMEOUT_SECONDS``.

    A resolver that drops packets (the case the bound exists for) needs
    a black-holed name server, which only a network namespace provides;
    the lookups here answer at once, so the bound itself is not timed.
    Both outcomes of the lookup thread are covered: an answer, and none
    (an unresolvable name), which leaves the host name in place.
    """

    def test_literal_and_resolvable_hosts(self) -> None:
        self.assertEqual(sidebar_panels._resolve_ip("127.0.0.1"), "127.0.0.1")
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
        self.db_dir = tempfile.mkdtemp()
        self.saved_db = _redirect(self.db_dir)

    def tearDown(self) -> None:
        th._close_thread_db()
        _restore(self.saved_db)
        shutil.rmtree(self.db_dir, ignore_errors=True)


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
                set(status), {"name", "label", "authenticated", "error", "gateway"}
            )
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
        statuses = auth_status.all_channel_statuses(timeout=0)
        self.assertEqual(len(statuses), len(available_channels()))
        timed_out = [s for s in statuses if s["error"] == "status check timed out"]
        self.assertTrue(timed_out)
        for status in timed_out:
            self.assertIsNone(status["authenticated"])
            self.assertIs(status["gateway"], False)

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

    def test_a_disconnect_reports_an_app_still_found_connected(self) -> None:
        # Another program keeps the sign-in (here one that writes the key
        # back as soon as it is gone): the probe after the disconnect
        # finds the app connected again.
        self.write_brave_key()
        stop = threading.Event()
        writer = threading.Thread(
            target=_restore_when_removed,
            args=(_brave_config(), _brave_config().read_text(), stop),
        )
        writer.start()
        try:
            reply = sidebar_panels.app_action("disconnect", "brave")
        finally:
            stop.set()
            writer.join()
        self.assertEqual(
            reply["error"], "Brave Search still shows as connected after the disconnect."
        )
        self.assertIs({a["name"]: a for a in reply["apps"]}["brave"]["authenticated"], True)

    def test_a_disconnect_is_not_answered_by_a_probe_that_began_before_it(self) -> None:
        # A poll's probe under way when the sign-in goes may have read it
        # already: the disconnect waits for that probe, then probes
        # itself.  Whenever the disconnect begins during the probe.
        for delay in (0.1, 0.2, 0.3, 0.4):
            self.write_brave_key()
            _expire_apps_cache()
            poll = threading.Thread(target=sidebar_panels.apps_status)
            poll.start()
            time.sleep(delay)
            reply = sidebar_panels.app_action("disconnect", "brave")
            poll.join()
            self.assertEqual(reply["error"], "", delay)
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
        # are all answered by the one probe that finishes after they
        # asked: none probes again behind it, so a popup's action waits
        # for one probe, not for one each.
        self.write_brave_key()
        before = sidebar_panels.apps_reply()
        _brave_config().unlink()
        gate = threading.Barrier(4)
        replies: list[tuple[float, dict[str, Any]]] = []
        callers = [
            threading.Thread(target=_refresh_apps_together, args=(gate, replies))
            for _ in range(4)
        ]
        for caller in callers:
            caller.start()
        for caller in callers:
            caller.join()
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

    def test_a_probe_that_fails_keeps_the_apps_and_is_shared_too(self) -> None:
        # No interpreter starts from this PYTHONHOME, so the subprocess
        # of the probe (and of a disconnect) dies before it prints
        # anything.  The apps stay those of the last probe that
        # answered (the key, removed since, still shows), and the
        # failed probe answers every refresh that waited for it.
        self.write_brave_key()
        shown = sidebar_panels.apps_reply()["apps"]
        _brave_config().unlink()
        gate = threading.Barrier(4)
        replies: list[tuple[float, dict[str, Any]]] = []
        callers = [
            threading.Thread(target=_refresh_apps_together, args=(gate, replies))
            for _ in range(4)
        ]
        with pytest.MonkeyPatch.context() as patch:
            patch.setenv("PYTHONHOME", os.devnull)
            started = time.monotonic()
            for caller in callers:
                caller.start()
            for caller in callers:
                caller.join()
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
        # raises: its folder is read-only, where POSIX creates nothing,
        # and so is the file, which Windows does not replace (a folder's
        # read-only bit means nothing there; the write gives up after
        # ``SHARING_RETRY_SECONDS``).  The page shows the action
        # as under way until its reply: one is returned all the same,
        # with what was raised and without apps, as none were read.
        cron_agent.save_jobs([
            {"id": "gw1", "name": "gw", "schedule": "every 1m",
             "command": "kiss-slack --channel=C1 --quiet"},
        ])
        store = cron_agent._jobs_path()
        store.chmod(0o400)
        store.parent.chmod(0o500)
        try:
            reply = sidebar_panels.app_action("stopChannel", "slack")
        finally:
            store.parent.chmod(0o700)
            store.chmod(0o600)
        error = reply.pop("error")
        self.assertEqual(reply, {"type": "appsStatus", "action": "stopChannel", "app": "slack"})
        self.assertTrue(error.startswith("PermissionError: "), error)
        self.assertEqual([job["id"] for job in cron_agent.load_jobs()], ["gw1"])


class TestSidebarPanelCommandsOverLocal(_StoreTestCase):
    """``getCronJobs`` / ``getAppsStatus`` get direct replies over a local connection.

    Same-machine clients (the ``sorcar`` CLI, ``run_agent`` sub-agents)
    reach the daemon through its local connection.
    """

    def setUp(self) -> None:
        super().setUp()
        self.tmp = tempfile.TemporaryDirectory()
        self.loop = asyncio.new_event_loop()
        self.loop_thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.loop_thread.start()
        self.server = RemoteAccessServer(
            local_endpoint_file=os.path.join(self.tmp.name, "sorcar-local.json"),
            url_file=os.path.join(self.tmp.name, "remote-url.json"),
        )
        asyncio.run_coroutine_threadsafe(
            self.server.start_private_async(), self.loop,
        ).result(timeout=30)

    def tearDown(self) -> None:
        concurrent.futures.wait(
            [asyncio.run_coroutine_threadsafe(self.server.stop_async(), self.loop)],
            timeout=30,
        )
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.loop_thread.join(timeout=5)
        self.loop.close()
        self.tmp.cleanup()
        super().tearDown()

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

        return asyncio.run_coroutine_threadsafe(_talk(), self.loop).result(timeout=90)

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
        self.assertEqual(set(event), {"type", "apps", "run", "serial"})

    def test_app_action(self) -> None:
        cron_agent.save_jobs([
            {"id": "gw1", "name": "gw", "schedule": "every 1m",
             "command": "kiss-slack --channel=C1 --quiet"},
        ])
        (listed,) = self._ask({"type": "getAppsStatus"})
        slack = {a["name"]: a for a in listed["apps"]}["slack"]
        self.assertEqual(slack["channel"], {"chats": ["C1"], "error": ""})
        self.assertIs(slack["gateway"], True)
        # The stop is answered from a background task, the command without
        # its app at once: the two replies come in either order.
        replies = {event["type"]: event for event in self._ask(
            {"type": "appAction", "action": "stopChannel", "app": "slack"},
            {"type": "appAction", "action": "stopChannel"},
        )}
        stopped = replies["appsStatus"]
        self.assertEqual(
            (stopped["action"], stopped["app"], stopped["error"]), ("stopChannel", "slack", "")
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
                # An install answers with its outcome, then with the folder's fresh list.
                done, listed = self._ask(
                    {"type": "installSkill", "id": "acme/tools/hello", **here}, replies=2,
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
            {"type": "skills", "error": "", "skills": [hello, notes_row], "workDir": str(project)},
        )
        self.assertIs(again["results"][0]["installed"], True)
        self.assertEqual(again["generation"], 0, "an unstamped search is answered with 0")
        self.assertEqual(
            (taken["status"], taken["message"]),
            ("error", "A skill named hello is already installed."),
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
                (skills,) = self._ask({"type": "getSkills", "workDir": tmp})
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
                (after,) = self._ask({"type": "getPackages", **plugin})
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
            {"type": "packages", "kind": "plugin", "error": "", "packages": [{
                "name": "greeter", "description": "Greets the user.", "version": "1.2.0",
                "source": row["source"], "url": row["url"], "summary": "1 skill", "notes": [],
            }]},
        )
        # The plugin's skill is the agent's, and goes with the plugin only.
        self.assertEqual(
            [(skill["name"], skill["source"], skill["deletable"]) for skill in skills["skills"]],
            [("greeter:hello", "plugin", False)],
        )
        self.assertIs(again["results"][0]["installed"], True)
        self.assertEqual(again["generation"], 0, "an unstamped search is answered with 0")
        self.assertEqual(
            (taken["status"], taken["message"]),
            ("error", "The plugin greeter is already installed."),
        )
        self.assertEqual(
            none, {"type": "packages", "kind": "extension", "packages": [], "error": ""},
        )
        self.assertEqual(
            unknown,
            {"type": "packages", "kind": "theme", "packages": [],
             "error": "Not a kind of package: an extension or a plugin."},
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
        db_dir = tempfile.mkdtemp()
        saved_db = _redirect(db_dir)
        try:
            key, noon = _noon(2)
            _spent("claude-fable-5-1", 0.75, 500, noon)
            (event,) = self._ask({"type": "getSpendReport"})
        finally:
            th._close_thread_db()
            _restore(saved_db)
            shutil.rmtree(db_dir, ignore_errors=True)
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
        """The reply is the stored file's content (empty before the first run)."""
        from kiss.agents.seas.recommendations import recommendations_sea

        path = recommendations_sea.recommendations_file()
        saved = path.read_text() if path.exists() else None
        try:
            path.unlink(missing_ok=True)
            (empty,) = self._ask({"type": "getRecommendations"})
            twenty = [f"Task {i}" for i in range(20)]
            assert recommendations_sea.save_recommendations(twenty) == (
                "Saved 20 recommendations."
            )
            generated = json.loads(path.read_text())["generatedAt"]
            (event,) = self._ask({"type": "getRecommendations"})
        finally:
            if saved is None:
                path.unlink(missing_ok=True)
            else:
                path.write_text(saved)
        self.assertEqual(empty, {"type": "recommendations", "generatedAt": 0, "tasks": []})
        self.assertEqual(event, {
            "type": "recommendations",
            "generatedAt": int(generated * 1000),
            "tasks": twenty,
        })

    def test_an_apps_probe_does_not_hold_up_later_commands(self) -> None:
        """The probe runs in the background: a command sent right after
        getAppsStatus on the same connection is answered first."""
        events = self._ask(
            {"type": "getAppsStatus", "refresh": True}, {"type": "getCronJobs"},
        )
        self.assertEqual([e["type"] for e in events], ["cronJobs", "appsStatus"])


if __name__ == "__main__":
    unittest.main()
