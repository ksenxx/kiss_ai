# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of the Task Info line's task update
(:mod:`kiss.server.task_update` and the ``getTaskUpdate`` command).

* :class:`TaskUpdateRunner` is driven through ``poll`` with a scripted
  agent runner whose completion the test controls, so the first update
  that a task's first poll runs, the half-hour schedule, the
  refresh path, the single-run-in-flight rule, the instant each run
  is asked at, the failure path and pruning are all observed from the
  outside.
* :func:`run_task_update_sea` runs a real :class:`ChatSorcarAgent`
  child against the scripted local chat-completions server, proving
  the child is the ``/eta`` agent (its system prompt, prompt and
  ``task_context`` tool), lands in the parent's chat as its sub-agent
  and has its spend charged to the parent.
* The time-left estimate is followed through that real child, from the
  answer it passes to ``finish`` to the panel's payload: the sentence
  cut out of the answer however it is written, the three finish times
  (the ones the SEA made of the child's numbers, as the history
  records them, counted from the instant the run was asked at) and
  the shared deadline for the next automatic update.
* ``getTaskUpdate`` is exercised over a live WSS connection and over
  the local channel of a real :class:`RemoteAccessServer`: from the
  start of a task, before its history row is allocated, and never for
  a side channel.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import queue
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from collections.abc import Callable, Iterator
from functools import partial
from pathlib import Path
from typing import Any
from unittest import IsolatedAsyncioTestCase

import pytest
from websockets.asyncio.client import connect

from kiss.agents.seas.task_update import task_update_sea
from kiss.agents.sorcar import eta_aging, eta_observations
from kiss.agents.sorcar.agent_dispatch import model_snapshot
from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.eta_observations import instant, target_text
from kiss.agents.sorcar.persistence import (
    _add_task,
    _get_db,
    _rw_lock,
    _save_task_extra,
)
from kiss.agents.sorcar.sea_commands import load_sea
from kiss.agents.sorcar.sorcar_agent import SorcarAgent, _agent_usage
from kiss.core.base import SYSTEM_PROMPT, SYSTEM_PROMPT_LITE
from kiss.server import agent_state, task_update
from kiss.server.task_runner import _save_subtask_extra
from kiss.server.task_update import (
    TaskUpdateRunner,
    mark_legacy_updates_as_side_channels,
    run_task_update_sea,
)
from kiss.tests.agents.sorcar.local_model_server import (
    MODEL,
    finish_body,
    serve,
    tool_call_body,
)
from kiss.tests.conftest import posix_only, wait_for
from kiss.tests.local_ws import open_local_connection
from kiss.tests.server.conftest import (
    no_verify_ssl,
    recv_until,
    run_workers,
    start_tls_daemon,
)
from kiss.tests.server.parallel_agent_harness import (
    STANDIN_MODEL,
    CapturePrinter,
    StandInModelServer,
    finish_response,
    serve_local_daemon,
    tool_call_response,
    tool_names,
)
from kiss.tests.server.test_task_update_stop import join_update_threads

_CLOSED = RuntimeError("the test ended before this update was answered")


class _ScriptedSea:
    """A stand-in for :func:`run_task_update_sea` the test releases by hand.

    Each call records the instant it is asked at, whether somebody
    waits for its answer and ``(parent_agent, task_id)``, takes the
    next outcome :meth:`release` queued (waiting at most 10 s), then
    returns it or raises it.  Each release answers exactly one call,
    however the releases and the calls interleave.
    """

    def __init__(self) -> None:
        self.calls: list[tuple[Any, str]] = []
        self.asked: list[float] = []
        self.awaited: list[bool] = []
        self._outcomes: queue.Queue[tuple[str, float] | BaseException] = queue.Queue()

    def __call__(
        self, parent_agent: Any, task_id: str, asked_at: float, stop_event: threading.Event,
        awaited: bool,
    ) -> tuple[str, float]:
        self.asked.append(asked_at)  # first: a test waits for the call, then reads its instant
        self.awaited.append(awaited)
        self.calls.append((parent_agent, task_id))
        outcome = self._outcomes.get(timeout=10)
        if outcome is _CLOSED:
            self._outcomes.put(_CLOSED)  # it answers every call still waiting, and later ones
            raise RuntimeError(str(_CLOSED))
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    def release(self, outcome: tuple[str, float] | BaseException) -> None:
        """Queue *outcome* as the answer of the next call that takes one."""
        self._outcomes.put(outcome)

    def close(self) -> None:
        """Fail every call still waiting, then wait (10 s in all) for the update threads to end.

        A test's cleanup, so a failed assertion leaves no update thread
        waiting or publishing into the next test.
        """
        self._outcomes.put(_CLOSED)
        join_update_threads(10)


def _wait_until(predicate: Callable[[], bool], timeout: float = 10.0) -> None:
    """Block until *predicate* holds (:func:`wait_for`), or fail after *timeout* seconds."""
    if not wait_for(predicate, timeout):
        raise AssertionError(f"condition not met within {timeout:g} s")


def _age_report(runner: TaskUpdateRunner, task_id: str, seconds: float) -> None:
    """Make the last report of *task_id* *seconds* older than it is."""
    with runner._lock:
        runner._updates[task_id].finished_at -= seconds


class TestTaskUpdateRunner(unittest.TestCase):
    """The lazy schedule behind the panel's poll.

    Not covered: ``poll`` marks an update ``running`` only after its
    worker thread has started, so a ``Thread.start()`` that raises
    (``RuntimeError: can't start new thread`` under thread exhaustion)
    cannot pin the update on "running" for good.  That branch needs the
    interpreter to fail creating a thread, which no end-to-end test can
    provoke without a test double.
    """

    def _running(self, *task_ids: str) -> None:
        """Register each of *task_ids* as a running task: a poll starts runs for no other."""
        for task_id in task_ids:
            state = agent_state.AgentState(task_id, is_task_active=True)
            agent_state.register(state)
            self.addCleanup(agent_state.unregister, task_id, state)

    def test_first_poll_runs_the_first_update_and_fresh_reports_wait(self) -> None:
        """A task is asked about from its start: its first poll runs its first update."""
        sea = _ScriptedSea()
        self.addCleanup(sea.close)
        runner = TaskUpdateRunner(run_sea=sea)
        parent = object()
        task_a = "task-that-just-started"
        # Not while the task is not running: nothing is asked about it.
        self.assertFalse(runner.poll(task_a, parent, force=True).running)
        self._running(task_a)

        before = time.time()
        first = runner.poll(task_a, parent)
        self.assertTrue(first.running)
        self.assertEqual(first.text, "")
        self.assertEqual(first.finished_at, 0.0)
        self.assertEqual(first.sig, "0.000:1")
        self.assertEqual(
            first.payload(),
            {
                "exists": True, "content": "", "error": "", "running": True,
                "cost": 0.0, "updatedAt": 0,
                # Nothing holds the first run back.
                "dueAt": 0,
                # No answer yet, so no estimate of the time left.
                "etaAt": 0, "etaLowAt": 0, "etaHighAt": 0, "etaAskedAt": 0,
                "sig": "0.000:1",
            },
        )
        _wait_until(lambda: len(sea.calls) == 1)
        self.assertEqual(sea.calls[0], (parent, task_a))
        # The run is asked at an instant of its own: the first whole
        # millisecond that is not before its start.
        (asked_at,) = sea.asked
        self.assertEqual(asked_at, instant(asked_at))
        self.assertLessEqual(instant(before), asked_at)
        self.assertLessEqual(asked_at, instant(time.time()))

        # A poll while the run is in flight — even a forced one — never
        # doubles the run.
        again = runner.poll(task_a, parent, force=True)
        self.assertTrue(again.running)
        self.assertEqual(len(sea.calls), 1)

        sea.release(("<h4>Report</h4>", 0.25))
        _wait_until(lambda: not runner.poll(task_a, parent).running)
        done = runner.poll(task_a, parent)
        self.assertEqual(done.text, "<h4>Report</h4>")
        self.assertEqual(done.cost, 0.25)
        self.assertEqual(done.error, "")
        self.assertGreater(done.finished_at, 0.0)
        self.assertEqual(done.sig, f"{done.finished_at:.3f}:0")
        self.assertEqual(done.payload()["updatedAt"], int(done.finished_at * 1000))
        # A fresh report is served from the cache: no new run before
        # thirty minutes have passed since this one ended, the longest
        # wait, which a task whose start is unknown (it has no history
        # row) gets.
        self.assertEqual(len(sea.calls), 1)
        self.assertEqual(done.due_at, done.finished_at + 1800.0)
        self.assertEqual(done.payload()["dueAt"], int(done.due_at * 1000))
        # Somebody waits for a task's first update.
        self.assertEqual(sea.awaited, [True])

    def test_refresh_reruns_and_a_failure_keeps_the_previous_report(self) -> None:
        sea = _ScriptedSea()
        self.addCleanup(sea.close)
        runner = TaskUpdateRunner(run_sea=sea)
        parent = object()
        task_b = "task-b"
        self._running(task_b)
        runner.poll(task_b, parent)
        sea.release(("first report", 0.1))
        _wait_until(lambda: not runner.poll(task_b, parent).running)

        forced = runner.poll(task_b, parent, force=True)
        self.assertTrue(forced.running)
        self.assertEqual(forced.text, "first report")
        _wait_until(lambda: len(sea.calls) == 2)
        sea.release(RuntimeError("model down"))
        _wait_until(lambda: not runner.poll(task_b, parent).running)
        failed = runner.poll(task_b, parent)
        self.assertEqual(failed.text, "first report")
        self.assertEqual(failed.error, "RuntimeError: model down")
        self.assertEqual(failed.cost, 0.0)
        self.assertFalse(failed.payload()["running"])
        self.assertTrue(failed.payload()["exists"])

        # A ``BaseException`` that is not the stop's interrupt (a
        # cancelled asyncio call) is a failure too, not an empty success.
        runner.poll(task_b, parent, force=True)
        _wait_until(lambda: len(sea.calls) == 3)
        sea.release(asyncio.CancelledError("cancelled"))
        _wait_until(lambda: not runner.poll(task_b, parent).running)
        cancelled = runner.poll(task_b, parent)
        self.assertEqual(cancelled.text, "first report")
        self.assertEqual(cancelled.error, "CancelledError: cancelled")
        # Somebody waited for each of them: the first one and the two refreshes.
        self.assertEqual(sea.awaited, [True, True, True])

    def test_interval_elapsed_reruns_and_idle_reports_are_pruned(self) -> None:
        sea = _ScriptedSea()
        self.addCleanup(sea.close)
        runner = TaskUpdateRunner(run_sea=sea)
        parent = object()
        task_c = "task-c"
        task_other = "task-other"
        self._running(task_c, task_other)
        runner.poll(task_c, parent)
        sea.release(("r1", 0.0))
        _wait_until(lambda: not runner.poll(task_c, parent).running)
        # Half an hour on the report is no longer fresh: the next poll runs
        # the update again, and nobody waits for that run.
        with runner._lock:
            runner._updates[task_c].finished_at -= eta_aging.LONGEST_FRESH_S
        due = runner.poll(task_c, parent)
        self.assertTrue(due.running)
        _wait_until(lambda: len(sea.calls) == 2)
        self.assertEqual(sea.awaited, [True, False])
        sea.release(("r2", 0.0))
        _wait_until(lambda: runner.poll(task_c, parent).text == "r2")

        # A report nobody polled for an hour is dropped on the next poll
        # of any task; a later poll of the pruned task starts afresh.
        with runner._lock:
            runner._updates[task_c].polled_at -= task_update._PRUNE_AFTER_S
        runner.poll(task_other, parent)
        with runner._lock:
            self.assertNotIn(task_c, runner._updates)
            self.assertIn(task_other, runner._updates)
        # One update in flight at a time: the outcomes queue does not say
        # whose call takes a release, so two waiting calls could swap them.
        _wait_until(lambda: len(sea.calls) == 3)
        self.assertEqual(sea.calls[2], (parent, task_other))
        sea.release(("other", 0.0))
        _wait_until(lambda: not runner.poll(task_other, parent).running)
        self.assertEqual(runner.poll(task_other, parent).text, "other")
        fresh = runner.poll(task_c, parent)
        self.assertEqual(fresh.text, "")
        self.assertTrue(fresh.running)
        _wait_until(lambda: len(sea.calls) == 4)
        self.assertEqual(sea.calls[3], (parent, task_c))
        sea.release(("c-again", 0.0))
        _wait_until(lambda: not runner.poll(task_c, parent).running)
        self.assertEqual(runner.poll(task_c, parent).text, "c-again")

        # An update whose OWN poll is the one that prunes it (the panel
        # comes back to the tab after an hour) is made anew: that poll
        # runs it as a first update.
        with runner._lock:
            runner._updates[task_c].polled_at -= task_update._PRUNE_AFTER_S
        back = runner.poll(task_c, parent)
        self.assertEqual(back.text, "")
        self.assertTrue(back.running)
        sea.release(("c-back", 0.0))
        _wait_until(lambda: runner.poll(task_c, parent).text == "c-back")

    def test_report_on_a_screen_is_due_after_five_minutes_and_unseen_after_thirty(self) -> None:
        """A page's word that it shows the task's chat shortens the interval while it holds."""
        sea = _ScriptedSea()
        self.addCleanup(sea.close)
        runner = TaskUpdateRunner(run_sea=sea)
        parent = object()
        task_id = "task-on-a-screen"
        self._running(task_id)
        runner.poll(task_id, parent)
        sea.release(("r1", 0.0))
        _wait_until(lambda: not runner.poll(task_id, parent).running)

        # Six minutes old and on nobody's screen: the report waits half an hour.
        _age_report(runner, task_id, 6 * 60)
        unseen = runner.poll(task_id, parent)
        self.assertFalse(unseen.running)
        self.assertEqual(unseen.due_at, unseen.finished_at + 1800.0)
        # A page puts the chat on its screen: that report is due at once.
        runner.seen(task_id, "a", True)
        shown = runner.poll(task_id, parent)
        self.assertTrue(shown.running)
        self.assertEqual(shown.due_at, shown.finished_at + 300.0)
        self.assertEqual(shown.payload()["dueAt"], int(shown.due_at * 1000))
        _wait_until(lambda: len(sea.calls) == 2)
        sea.release(("r2", 0.0))
        _wait_until(lambda: runner.poll(task_id, parent).text == "r2")

        # While the page goes on showing the chat the report stays for
        # five minutes, and no longer.
        _age_report(runner, task_id, 4 * 60)
        self.assertFalse(runner.poll(task_id, parent).running)
        _age_report(runner, task_id, 60)
        self.assertTrue(runner.poll(task_id, parent).running)
        _wait_until(lambda: len(sea.calls) == 3)
        sea.release(("r3", 0.0))
        _wait_until(lambda: runner.poll(task_id, parent).text == "r3")

        # A page that went away without a word: its last one runs out,
        # and a six-minute-old report waits again.
        _age_report(runner, task_id, 6 * 60)
        with runner._lock:
            runner._seen[task_id]["a"] -= task_update.VISIBLE_LEASE_S
        gone = runner.poll(task_id, parent)
        self.assertFalse(gone.running)
        self.assertEqual(gone.due_at, gone.finished_at + 1800.0)
        with runner._lock:
            self.assertNotIn(task_id, runner._seen)
        # A page that says the chat left its screen ends its own word at
        # once, and no other page's: the chat is unseen when the last left.
        runner.seen(task_id, "a", True)
        runner.seen(task_id, "b", True)
        runner.seen(task_id, "b", False)
        self.assertTrue(runner.poll(task_id, parent).running)
        _wait_until(lambda: len(sea.calls) == 4)
        sea.release(("r4", 0.0))
        _wait_until(lambda: runner.poll(task_id, parent).text == "r4")
        _age_report(runner, task_id, 6 * 60)
        runner.seen(task_id, "a", False)
        runner.seen(task_id, "a", False)
        unseen = runner.poll(task_id, parent)
        self.assertFalse(unseen.running)
        self.assertEqual(unseen.due_at, unseen.finished_at + 1800.0)
        # Nothing more is run for a task that is over: what it keeps
        # is fresh for the half hour, whoever last looked.
        runner.seen(task_id, "a", True)
        kept = runner.kept(task_id)
        assert kept is not None
        self.assertEqual(kept.due_at, kept.finished_at + 1800.0)
        runner.seen(task_id, "a", False)
        # Half an hour old, the report is due whoever looks.
        _age_report(runner, task_id, 24 * 60)
        self.assertTrue(runner.poll(task_id, parent).running)
        _wait_until(lambda: len(sea.calls) == 5)
        sea.release(("r5", 0.0))
        _wait_until(lambda: runner.poll(task_id, parent).text == "r5")
        self.assertEqual(len(sea.calls), 5)

    def test_concurrent_first_polls_create_one_update_and_one_run(self) -> None:
        """Simultaneous first polls (several surfaces showing one tab) share one update."""
        sea = _ScriptedSea()
        self.addCleanup(sea.close)
        runner = TaskUpdateRunner(run_sea=sea)
        parent = object()
        task_id = "task-of-many-surfaces"
        self._running(task_id)
        results: list[task_update.TaskUpdate] = []
        go = threading.Barrier(8)

        def poll_once() -> None:
            go.wait(5)
            results.append(runner.poll(task_id, parent))

        self.assertEqual(run_workers([poll_once] * 8, timeout=10), [])
        self.assertEqual(len(results), 8)
        self.assertTrue(all(r.running for r in results))
        with runner._lock:
            self.assertEqual(list(runner._updates), [task_id])
        _wait_until(lambda: len(sea.calls) == 1)
        sea.release(("one", 0.0))
        _wait_until(lambda: runner.poll(task_id, parent).text == "one")
        self.assertEqual(len(sea.calls), 1)

    def test_finish_times_are_the_asked_instant_plus_the_stated_time(self) -> None:
        """Whatever instant a run is asked at, its estimate reaches the wire to the millisecond.

        Forty runs, each asked at an instant of its own, state 0.01 min (0.6 s) left.
        """
        sea = _ScriptedSea()
        self.addCleanup(sea.close)
        runner = TaskUpdateRunner(run_sea=sea)
        parent = object()
        task_id = "task-asked-forty-times"
        self._running(task_id)
        for run in range(40):
            runner.poll(task_id, parent, force=True)
            sea.release(("<p>A. Time left: 0.01-0.01 min, most likely 0.01 min.</p>", 0.0))
            _wait_until(lambda: not runner.poll(task_id, parent).running)
            payload = runner.poll(task_id, parent).payload()
            asked_ms = round(sea.asked[run] * 1000)
            # Finding (tests2_sea.jsonl): ``payload`` cuts each float off, and the float of
            # an instant plus 0.6 s lies just under its millisecond for 4 instants in 10.
            self.assertEqual(
                [payload[key] - asked_ms for key in ("etaLowAt", "etaAt", "etaHighAt")],
                [600, 600, 600],
            )


def _chat_rows(chat_id: str) -> list[dict[str, Any]]:
    """Return ``(id, task, parent_task_id, cost, is_side_channel)`` of every row in *chat_id*."""
    with _rw_lock.read_lock():
        rows = _get_db().execute(
            "SELECT id, task, parent_task_id, cost, is_side_channel "
            "FROM task_history "
            "WHERE chat_id = ? ORDER BY timestamp ASC, rowid ASC",
            (chat_id,),
        ).fetchall()
    return [dict(r) for r in rows]


def _linked_package(package: Path, copy: Path, own: tuple[str, ...]) -> None:
    """Make *copy* a folder of links to the entries of *package*, the one at *own* its own copy."""
    copy.mkdir(parents=True)
    for entry in package.iterdir():
        if entry.name != own[0]:
            (copy / entry.name).symlink_to(entry)
        elif len(own) == 1:
            shutil.copytree(entry, copy / entry.name)
        else:
            _linked_package(entry, copy / entry.name, own[1:])


_DAEMON_AND_A_LATER_INSTALL = """
import sys
import threading
from pathlib import Path

from kiss.agents.sorcar.sea_commands import load_bundled_sea, load_sea
from kiss.agents.sorcar.sea_settings import SeaError
from kiss.server.task_update import TaskUpdateRunner


def update(together):
    together.wait()
    load_bundled_sea("eta")


script = Path(sys.argv[1])
its_build = script.read_text() + "\\nprint('ran')\\n"  # every execution of the script says so
next_build = its_build + "\\nimport kiss.a_module_of_the_next_build\\n"
script.write_text(next_build if sys.argv[2] == "broken" else its_build)
TaskUpdateRunner()  # the daemon starts
if sys.argv[2] == "broken":
    try:
        load_bundled_sea("eta")
    except SeaError as exc:
        print("update:", exc)
    script.write_text(its_build)
    together = threading.Barrier(2)  # the updates of two tasks, at the same moment
    updates = [threading.Thread(target=update, args=(together,)) for _ in range(2)]
    for thread in updates:
        thread.start()
    for thread in updates:
        thread.join()
script.write_text(next_build)  # an install, while a task keeps the daemon busy
first, second = load_bundled_sea("eta"), load_bundled_sea("eta")
assert type(first).__name__ == "EtaSea" and type(second) is type(first) and second is not first
try:
    load_sea(script)
except SeaError as exc:
    print("named:", exc)
"""


@posix_only("a package of symbolic links")
@pytest.mark.parametrize("started", ["whole", "broken"])
def test_every_update_runs_the_script_the_daemon_loaded_first(tmp_path: Path, started: str) -> None:
    """An install that replaces ``eta_sea.py`` under a running daemon changes no update.

    A daemon with a task in flight is not restarted by an install: it
    keeps the modules it imported, and the script of the next build
    needs the next build's.  A second Python process stands for that
    daemon, on a copy of the package whose ``eta`` folder is its own:
    its runner loads the script when it is made, the script on disk is
    then replaced by one that imports a module only the next build has,
    and the daemon's own load still returns the first script's class, a
    new instance for every run, while the same file named by a caller
    is read as it is now and fails.  A daemon that starts on a script
    that does not load starts all the same: its update fails with what
    is wrong, and the first script that loads is the one it keeps, run
    once even when the updates of two tasks are the first to load it at
    the same moment.  The script says ``ran`` each time it is executed.
    """
    package = Path(task_update.__file__).parents[1]
    _linked_package(package, tmp_path / "src" / "kiss", ("agents", "seas", "eta"))
    script = tmp_path / "src" / "kiss" / "agents" / "seas" / "eta" / "eta_sea.py"
    paths = [str(tmp_path / "src"), *filter(None, [os.environ.get("PYTHONPATH")])]
    daemon = subprocess.run(
        [sys.executable, "-c", _DAEMON_AND_A_LATER_INSTALL, str(script), started],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(paths), "KISS_HOME": str(tmp_path)},
        capture_output=True, text=True, timeout=300, check=False,
    )
    assert daemon.returncode == 0, daemon.stderr
    failed = f"SEA {str(script)!r} failed to import: ModuleNotFoundError: No module named "
    said = daemon.stdout.splitlines()
    assert [line.split(failed)[0] for line in said] == (
        ["ran", "ran", "update: ", "ran", "ran", "named: "] if started == "broken"
        else ["ran", "ran", "named: "]
    ), daemon.stdout


def test_run_task_update_sea_runs_as_a_subagent_in_the_parents_chat(tmp_path: Path) -> None:
    """The child is the /eta agent asked about the parent; it nests under it and bills it.

    The parent is built the way the task runner leaves it mid-run: a
    persisted task row in a chat, exposed through ``last_task_id``, and
    configured for the scripted local model (which the child inherits).
    """
    parent = ChatSorcarAgent("task-update-parent")
    parent.work_dir = str(tmp_path)
    task_id, chat_id = _add_task(
        "Parent task prompt", chat_id="",
        extra={"model": MODEL, "work_dir": str(tmp_path)},
    )
    parent.resume_chat_by_id(chat_id)
    with parent._task_id_lock:
        parent._last_task_id = task_id
    budget_before = _agent_usage(parent)[0]

    report = "<p>Read parser.py; no results yet.</p>"
    script = [
        tool_call_body("task_context", {"task_id": task_id}, prompt_tokens=500),
        finish_body(report, prompt_tokens=800),
    ]
    with serve(script) as (url, requests):
        parent.model_name = MODEL
        parent.model_config = {"base_url": url, "api_key": "local"}
        before = time.time()
        text, cost = run_task_update_sea(parent, task_id)
        after = time.time()

    assert text == report
    assert cost > 0.0
    assert _agent_usage(parent)[0] == pytest.approx(budget_before + cost)

    rows = _chat_rows(chat_id)
    assert len(rows) == 2 and rows[0]["task"] == "Parent task prompt"
    # The child's row holds the prompt the update run actually used: what
    # the SEA's ``prompt(task)`` makes of the parent task and the instant
    # the question is asked at.
    sea = load_sea(eta_observations.PREDICTOR_SCRIPT)
    prompt = str(rows[1]["task"])
    target = eta_observations.TARGET.search(prompt)
    assert target is not None and target[1] == task_id
    # Asked without an instant: the first whole millisecond of the call.
    asked_at = float(target[2])
    assert instant(before) <= asked_at <= instant(after)
    assert target[0] == target_text(task_id, asked_at)
    assert prompt == sea.prompt(target[0])
    assert "{task_id}" not in prompt
    assert rows[1]["parent_task_id"] == task_id
    assert rows[1]["cost"] == pytest.approx(cost)
    # A side channel: the daemon replays the finished child as
    # ``subagentDone`` rather than re-opening its tab on every reload.
    assert rows[1]["is_side_channel"] == 1
    assert rows[0]["is_side_channel"] == 0
    # The parent is still running: its row keeps the totals its own
    # final save will write (from the live counters charged above).
    assert rows[0]["cost"] == 0.0

    agentic = [r for r in requests if r.get("tools")]
    assert len(agentic) == 2, [list(r) for r in requests]
    names = {t["function"]["name"] for t in agentic[0]["tools"]}
    # No built-in tool but ``finish``: only the SEA's own are added to it.
    assert names == {"finish"} | {tool.__name__ for tool in sea.tools([])}
    assert "task_context" in names
    system = next(m for m in agentic[0]["messages"] if m["role"] == "system")
    # The SEA's ``system_prompt`` replaces the assembled prompt: the
    # default base prompt the run would otherwise start from is gone.
    assert str(system["content"]).startswith(sea.system_prompt("ASSEMBLED"))
    assert SYSTEM_PROMPT not in str(system["content"])
    assert SYSTEM_PROMPT_LITE not in str(system["content"])
    user = next(m for m in agentic[0]["messages"] if m["role"] == "user")
    assert prompt in str(user["content"])
    tool_results = [m for m in agentic[1]["messages"] if m["role"] == "tool"]
    assert len(tool_results) == 1
    digest = str(tool_results[0]["content"])
    assert f"Task id: {task_id}" in digest
    assert "Task prompt: Parent task prompt" in digest


def _update_parent(tmp_path: Path) -> tuple[ChatSorcarAgent, str]:
    """Return an agent as the task runner leaves it mid-run, and its task's id.

    The task has a persisted row in a chat of its own, which the agent
    exposes through ``last_task_id``; the agent's model is the scripted
    local one, which the child of an update inherits.
    """
    parent = ChatSorcarAgent("task-update-eta-parent")
    parent.work_dir = str(tmp_path)
    task_id, chat_id = _add_task(
        "Parent task prompt", chat_id="",
        extra={"model": MODEL, "work_dir": str(tmp_path)},
    )
    parent.resume_chat_by_id(chat_id)
    with parent._task_id_lock:
        parent._last_task_id = task_id
    parent.model_name = MODEL
    return parent, task_id


def _child_replies(task_id: str, answers: list[str]) -> list[bytes]:
    """Return the model's replies to the ``/eta`` children of one update run per answer.

    Each child reads the task (``task_context``), then passes its answer
    to ``finish``: two replies a run.
    """
    script: list[bytes] = []
    for answer in answers:
        script.append(tool_call_body("task_context", {"task_id": task_id}, prompt_tokens=500))
        script.append(finish_body(answer, prompt_tokens=800))
    return script


def _run_update(
    runner: TaskUpdateRunner, task_id: str, parent: ChatSorcarAgent,
    stop_event: threading.Event | None = None,
) -> tuple[float, float, task_update.TaskUpdate]:
    """Force one update run of *task_id* through the real child and wait for its end.

    The task is registered as running for the run, under *stop_event*.

    Returns:
        ``(before, after, update)``: the run asked its question between
        the ``time.time()`` values ``before`` and ``after``; ``update``
        is the task's update once the run has ended.
    """
    state = agent_state.AgentState(
        task_id, agent=parent, tab_id="tab-update-eta", server_owned=True,
        stop_event=stop_event, is_task_active=True,
    )
    agent_state.register(state)
    try:
        before = time.time()
        runner.poll(task_id, parent, force=True)
        _wait_until(lambda: not runner.poll(task_id, parent).running, timeout=60.0)
        return before, time.time(), runner.poll(task_id, parent)
    finally:
        agent_state.unregister(task_id, state)


_SAID = "Time left: 5-10 min, most likely 7 min."
_QUOTED = "<p>Updated the fallback to <code>Time left: unknown.</code> in task_update.py.</p>"
_COMMENT = "<!-- Don't show > <a title=\" Time left: unknown. -->"
# ``(answer, content, minutes)``: what the child passes to ``finish``, what
# the panel must show, and the ``(low, best, high)`` minutes the answer's last
# sentence states (``None``: no estimate, three zeros).
_ESTIMATE_CASES: list[tuple[str, str, tuple[float, float, float] | None]] = [
    # The sentence as it is asked for; a dash as an entity or a character
    # (the em dash, the non-breaking hyphen).
    (
        "<p>Read parser.py; no results yet. Time left: 6&ndash;15 min, most likely 9 min.</p>",
        "<p>Read parser.py; no results yet.</p>", (6, 9, 15),
    ),
    ("<p>A. Time left: 5\u201410 minutes, most likely 7 minutes.</p>", "<p>A.</p>", (5, 7, 10)),
    ("<p>A. Time left: 5\u201110 min, most likely 7 min.</p>", "<p>A.</p>", (5, 7, 10)),
    # Decimals; a unit of its own on <low>; "to"; seconds, minutes, hours and
    # days in each of their spellings.
    ("<p>A. Time left: 0.5-3 min, most likely 1 min.</p>", "<p>A.</p>", (0.5, 1, 3)),
    ("<p>A. Time left: 45 min-2 h, most likely 1 h.</p>", "<p>A.</p>", (45, 60, 120)),
    ("<p>A. Time left: 30-90 s, most likely 45 secs.</p>", "<p>A.</p>", (0.5, 0.75, 1.5)),
    (
        "<p>A. Time left: 30 sec-90 seconds, most likely 1 minute.</p>",
        "<p>A.</p>", (0.5, 1, 1.5),
    ),
    ("<p>A. Time left: 6 second to 2 mins, most likely 1 m.</p>", "<p>A.</p>", (0.1, 1, 2)),
    ("<p>A. Time left: 1 hr-2 hrs, most likely 1.5 h.</p>", "<p>A.</p>", (60, 90, 120)),
    (
        "<p>A. Time left: 12 hours to 2 d, most likely 1 day.</p>",
        "<p>A.</p>", (720, 1440, 2880),
    ),
    (
        "<p>A. Time left: 1 hour to 2 days, most likely 1.5 days.</p>",
        "<p>A.</p>", (60, 2160, 2880),
    ),
    # One time in two units is in order with itself: 0.55 h are 33 min, and
    # 0.57 min are 34.2 s (as binary fractions times 3600 and 60 they are not).
    ("<p>A. Time left: 0.55-1 h, most likely 33 min.</p>", "<p>A.</p>", (33, 33, 60)),
    ("<p>A. Time left: 0.3-0.57 min, most likely 34.2 s.</p>", "<p>A.</p>", (0.3, 0.57, 0.57)),
    # Finishing right now is an estimate too: positive times, the SEA's own
    # range of "now".
    ("<p>A. Time left: 0-0 min, most likely 0 min.</p>", "<p>A.</p>", (0, 0, 0)),
    # Plain text (``finish`` renders it as a paragraph), another case, neither
    # comma nor full stop; the long s, which Python reads as an "s" when it
    # ignores case.
    ("A. TIME LEFT: 5-10 MIN MOST LIKELY 7 MIN", "<p>A.</p>", (5, 7, 10)),
    (
        "<p>A. Time left: 30-90 \u017f, most likely 45 \u017fecs.</p>",
        "<p>A.</p>", (0.5, 0.75, 1.5),
    ),
    # The sentence is read as it is displayed: white space, inline tags and
    # character references between its words, with their semicolon or not,
    # a stop written as a reference.
    (
        "<p>Done. Time&nbsp;left: 5-10&#160;min, most&#xa0;likely 7\u00a0min.</p>",
        "<p>Done.</p>", (5, 7, 10),
    ),
    (
        "<p>Done. Time <b>left:</b> 5-10 min, most likely <b>7</b> min.</p>",
        "<p>Done.</p>", (5, 7, 10),
    ),
    (
        "<p>Done. <font size=2>Time left: <time>5-10 min</time>, most likely 7 min.</font></p>",
        "<p>Done.</p>", (5, 7, 10),
    ),
    ("<p>R&amp;D. Time&nbspleft&colon; unknown&excl;</p>", "<p>R&amp;D.</p>", None),
    (
        "<p>Done&period; Time left: 5-10 min, most likely 7 min&#46;</p>",
        "<p>Done&period;</p>", (5, 7, 10),
    ),
    # What the agent adds to its sentence belongs to it, inline tags and a
    # stop inside a number or a name included (a letter, a digit or an
    # underscore right after it).
    (
        "<p>A. Time left: 900-2400 min, most likely 1500 min, counted from when you answer, "
        "since a trial took about 1.6 h.</p>",
        "<p>A.</p>", (900, 1500, 2400),
    ),
    (
        "<p>E. Time left: unknown, <code>repair_chrome.sh</code> and run.<b>sh</b> wait...</p>",
        "<p>E.</p>", None,
    ),
    ("<p>E. Time left: unknown, <code>self._lock</code> is held.</p>", "<p>E.</p>", None),
    ("<p>E. Time left: unknown\u2014the user has to answer first.</p>", "<p>E.</p>", None),
    (
        "<ul><li>F. G.</li><li>E. Time left: unknown</li></ul>",
        "<ul><li>F. G.</li><li>E.</li></ul>", None,
    ),
    # Unknown: nothing in that sentence is an estimate, numbers included.
    ("<p>E. Time left: unknown.</p>", "<p>E.</p>", None),
    (
        "<p>E. Time left: unknown (previously 5-10 min, most likely 7 min).</p>",
        "<p>E.</p>", None,
    ),
    # Numbers that are not low <= best <= high, or beyond a year, however
    # long they are: the sentence goes, no estimate.
    ("<p>A. Time left: 8-10 min, most likely 7 min.</p>", "<p>A.</p>", None),
    ("<p>A. Time left: 5-10 min, most likely 12 min.</p>", "<p>A.</p>", None),
    ("<p>D. Time left: 5-10 min, most likely 123456789 min.</p>", "<p>D.</p>", None),
    ("<p>D. Time left: 1-366 d, most likely 2 d.</p>", "<p>D.</p>", None),
    ("<p>D. Time left: 1-365 d, most likely 2 d.</p>", "<p>D.</p>", (1440, 2880, 525600)),
    (f"<p>D. Time left: 5-{'9' * 400} min, most likely 7 min.</p>", "<p>D.</p>", None),
    (f"<p>D. Time left: 5-{'9' * 5000} min, most likely 7 min.</p>", "<p>D.</p>", None),
    # Only the answer's last sentence is read: the sentences before it stay
    # as they are, time-left sentences too (review round 1), a quoted one
    # (round 2) and one in a comment (round 2: a comment is one unit,
    # whatever it holds).
    (
        f"<p>Time left: unknown.</p><p>B.</p><p>Time left: 1-2 min, most likely 1 min. {_SAID}</p>",
        "<p>Time left: unknown.</p><p>B.</p><p>Time left: 1-2 min, most likely 1 min.</p>",
        (5, 7, 10),
    ),
    (f"<p>{_SAID}</p><p>C. Time left: unknown.</p>", f"<p>{_SAID}</p><p>C.</p>", None),
    (f"{_QUOTED}<p>{_SAID}</p>", _QUOTED, (5, 7, 10)),
    (f"<p>Done.</p>{_COMMENT}<p>{_SAID}</p>", f"<p>Done.</p>{_COMMENT}", (5, 7, 10)),
    (
        f'<p>The log printed "Time left: 3 min". B. {_SAID}</p>',
        '<p>The log printed "Time left: 3 min". B.</p>', (5, 7, 10),
    ),
    # The sentence before it may end with closing quotes, brackets and
    # inline tags.
    (
        f'<p>The review ended with "No demonstrated issues found." {_SAID}</p>',
        '<p>The review ended with "No demonstrated issues found."</p>', (5, 7, 10),
    ),
    (
        "<p>It said <i>\u201cstop.</i>\u201d) Time left: unknown.</p>",
        "<p>It said <i>\u201cstop.</i>\u201d)</p>", None,
    ),
    # Markup is read as a browser reads it: an attribute value may hold ">",
    # a quote outside a value is no quote, names are in any case, "<?...>"
    # is a comment, the last tag need not be closed; a reference to no
    # character and one with thousands of digits are read, a control
    # character is text.
    (f"<p>A.</p><p title=\"a > b\" class=it's>{_SAID}</p>", "<p>A.</p>", (5, 7, 10)),
    ("<p>Done. Time left: unknown <a title=it's>x</a>.</p>", "<p>Done.</p>", None),
    (
        "<!DOCTYPE html><P>A.</P><DIV><B>Time left:</B> 5-10 min, most likely 7 min.</div>",
        "<!DOCTYPE html><P>A.</P>", (5, 7, 10),
    ),
    (
        "<p>Done.</p><?xml version='1.0'?>Time left: unknown.",
        "<p>Done.</p><?xml version='1.0'?>", None,
    ),
    (f"<p>A. {_SAID}</p", "<p>A.</p", (5, 7, 10)),
    (f"<p>A. Time left: unknown &#1;&#{'0' * 5000}46;</p>", "<p>A.</p>", None),
    ("<p>A. Time left: unknown \x01.</p>", "<p>A.</p>", None),
    # Only the sentence's text goes: the markup around it stays balanced, and
    # the elements this leaves empty go with the white space before them
    # (what a browser collapses, not a non-breaking space).
    (f"<p>A.</p>\u00a0<p>{_SAID}</p>", "<p>A.</p>\u00a0", (5, 7, 10)),
    (f"<p><em>Done. {_SAID}</em></p>", "<p><em>Done.</em></p>", (5, 7, 10)),
    (f"<p>A.</p>\n<div><p><strong><em>{_SAID}</em></strong></p></div>", "<p>A.</p>", (5, 7, 10)),
    (f"<ul><li>A.</li><li> {_SAID} </li></ul>", "<ul><li>A.</li></ul>", (5, 7, 10)),
    (f"<div>\n<p>A.</p>\n<p>{_SAID}</p>\n</div>", "<div>\n<p>A.</p>\n</div>", (5, 7, 10)),
    (f"<p>A.</p> <b><p>{_SAID}</p></b>", "<p>A.</p>", (5, 7, 10)),
    (f"<p>{_SAID}</p>", "", (5, 7, 10)),
    ("Time <b>left</b>: unknown.", "", None),
    ("<p><b>Done. Time</b> left: <i>unknown</i>.</p>", "<p><b>Done.</b></p>", None),
    ("<p>Done.<b> Time <i>left: unknown.</i></b></p>", "<p>Done.</p>", None),
    # An element that was empty before stays, and so does markup that was
    # not balanced.
    (f"<div><p></p><p>{_SAID}</p></div>", "<div><p></p></div>", (5, 7, 10)),
    ("<p><b>Time left: unknown.</i></i></p>", "<p><b></i></i></p>", None),
    (f"<div><p>{_SAID}</div>", "<div><p></div>", (5, 7, 10)),
    (f"<p>{_SAID}</p></div>", "</div>", (5, 7, 10)),
]
# Answers that do not end with the sentence: shown as they are, no estimate.
_PROSE_CASES = [
    "<p>A. There is little time left before the deadline.</p>",
    # Text, an opening tag or a comment after the sentence (review round 1:
    # nothing after it is deleted, no half of it is left; round 2: a comment
    # after an estimate does not replace it).
    f"<p>Done. {_SAID} Tests are still running.</p>",
    "<p>E. Time left: unknown! The user has to answer first.</p>",
    "<p>Done. Time left:<br>5-10 min, most likely 7 min.</p>",
    f"<p>{_SAID}</p><p>C.</p>",
    "<ul><li>E. Time left: unknown</li><li>F</li></ul>",
    f"<p>Done. {_SAID}<br></p>",
    f"<p>Done. {_SAID}<b></b></p>",
    f"<p>Done. {_SAID}</p>{_COMMENT}",
    "<p>(Done. Time left: unknown.)</p>",
    # Review round 2: a comment does not end at an apostrophe, a tag or ">"
    # inside it (one that is not closed runs to the end), and a stop written
    # as a reference ends a sentence.
    "<p>Done.</p><!-- Don't show: Time left: unknown --><p>Tests are still running.</p>",
    "<p>Done.</p><!-- a > b. Time left: unknown.",
    "<p>Done. Time left: 5-10 min, most likely 7 min&#46; Tests are still running.</p>",
    "<p>Done. Time left: 5-10 min, most likely 7 min&period; Tests are still running.</p>",
    # A sentence the answer quotes last, in the middle of a sentence of its own.
    "<p>Updated the fallback to <code>Time left: unknown.</code></p>",
    "<p>The log printed <tt>Time left: unknown.</tt></p>",
    '<p>The log printed "Time left: unknown."</p>',
    "<p>See run.<b>Time left: unknown.</b></p>",
    # Another form after the label (review round 1: a sign, another unit).
    # A word is the one the answer displays: a tag, a character reference or
    # a character that displays nothing does not end it (owner round 1), and
    # neither joins two words or the digits of a number.
    "<p>D. Time left: unknowns.</p>",
    "<p>D. Time left: unknow&#110;s.</p>",
    "<p>D. Time left: 5-10 min, most likely 7 &#109;onths.</p>",
    "<p>D. Time left: 5-10 min, most likely 7 m<b>onths</b>.</p>",
    "<p>D. Time left: 5-10 min, most likely 7 m\u200bonths.</p>",
    "<p>D. Time left: 1<b>5</b>-20 min, most likely 17 min.</p>",
    "<p>D. Time<b></b>left: unknown.</p>",
    "<p>D. Time left: 5-10 min, most<b></b>likely 7 min.</p>",
    "<p>D. Time left: 5-10 min, most likely -7 min.</p>",
    "<p>D. Time left: 5-10 min, most likely 7 weeks.</p>",
    "<p>D. Time left: 5-10 min, most likely 7 months.</p>",
    "<p>D. Time left: 1-2 days, most likely 1.5.</p>",
    "<p>D. Time left: about 5-10 min, most likely 7 min.</p>",
    "<p>D. Time left: 5 or 10 min, most likely 7 min.</p>",
    # Inside a tag (review round 1), and after an element whose content is
    # not the answer's text, nothing is read.
    '<p title="Time left: unknown.">Done.</p>',
    f'<p title="a < b. {_SAID}">Done. More.</p>',
    f'<p>A.</p><script>var p = "</p>";</script><p>{_SAID}</p>',
    f"<p>A. {_SAID}</p><template>Time left: unknown.</template>",
    # A control character and a reference to none are text, not white space.
    "<p>A.</p><p>B \x05 Time left: unknown.</p>",
    "<p>A.</p><p>&#1;Time left: unknown.</p>",
    "<p>D. Time\x1cleft: unknown.</p>",
]
# What the prefix of a generated answer is made of: whole and broken tags,
# comments, character references with and without their semicolon, stops,
# and time-left sentences in running text, quoted, in an attribute and in a
# comment.
_PREFIX_PIECES = [
    "<p>", "</p>", "<b>", "</b>", "<div>", "</div>", "<ul><li>", "</li></ul>", "<br>", "<hr/>",
    "<a href='x>y' title=it's>", "</a>", '<p title="Time left: unknown.">', "<i ", '<a x="',
    "<p class='", "<", ">", "</", "<!", "<?", "<!--", "-->", "<!-->", '"', "'", "=", "/", "&",
    "&amp;", "&lt;b&gt;", "&#46;", "&period;", "&nbsp;", "&ndash;", "&#x2e", "&bogus;", "&#0;",
    " ", "\n", ". ", "! ", "? ", "A", "R&D", "1.6 h", "Tests pass", "\x01", "\u00a0",
    _QUOTED, _COMMENT, f"<p>{_SAID}</p>", "Time left: 1-2 min, most likely 1 min. ",
    "Time left: unknown", "<code>Time left: unknown.</code>", "<pre>Time left: unknown.\n</pre>",
]
# Ends whatever a prefix left open: a comment, a tag, a quoted attribute value.
_PREFIX_END = "-->\">'>"
_FINAL_SENTENCES: list[tuple[str, tuple[float, float, float] | None]] = [
    (_SAID, (5, 7, 10)),
    ("Time left: unknown.", None),
    ("<b>Time left:</b> 20&ndash;40&nbsp;min, most likely <b>30</b> min&period;", (20, 30, 40)),
]


def _generated_answers(
    count: int, seed: int,
) -> list[tuple[str, str, tuple[float, float, float] | None]]:
    """Return *count* ``(answer, content, minutes)`` with a random prefix each.

    The prefix comes back unchanged in every one of them: with all that
    follows it when the answer does not end with the sentence (no
    sentence, text after it, a comment after it), else without the
    sentence and the elements that held nothing else.
    """
    rng = random.Random(seed)
    cases = []
    for _ in range(count):
        pieces = rng.choices(_PREFIX_PIECES, k=rng.randint(0, 12))
        prefix = "<p>Partial results.</p>" + "".join(pieces) + _PREFIX_END
        sentence, minutes = rng.choice(_FINAL_SENTENCES)
        ending = rng.randrange(6)
        if ending == 0:
            answer, content, minutes = f"{prefix}<p>Done.</p>", f"{prefix}<p>Done.</p>", None
        elif ending == 1:
            answer, content = f"{prefix}<p>{sentence}</p>", prefix
        elif ending == 2:
            answer, content = f"{prefix}<p>Done. {sentence}</p>\n", f"{prefix}<p>Done.</p>\n"
        elif ending == 3:
            answer, content = f"{prefix}\n<div><p><em>{sentence}</em></p>\n</div>\n", prefix
        elif ending == 4:
            answer = content = f"{prefix}<p>{sentence} Tests are still running.</p>"
            minutes = None
        else:
            answer = content = f"{prefix}<p>{sentence}</p><!-- end -->"
            minutes = None
        cases.append((answer, content, minutes))
    return cases


def _assert_published(
    tmp_path: Path, subtests: pytest.Subtests,
    cases: list[tuple[str, str, tuple[float, float, float] | None]],
) -> list[dict[str, Any]]:
    """Run one update per case through the real ``/eta`` child and check what it publishes.

    The question asks for the time left, the child answers through
    ``finish``, and the panel's payload carries the case's content and
    three finish times: they count from the moment the question was
    asked, and they are the estimate the SEA made of the child's
    numbers, which the history records next to those numbers.

    Returns:
        The requests the model server received.
    """
    parent, task_id = _update_parent(tmp_path)
    answers = [answer for answer, _content, _minutes in cases]
    with serve(_child_replies(task_id, answers)) as (url, requests):
        parent.model_config = {"base_url": url, "api_key": "local"}
        for answer, content, minutes in cases:
            # A runner of its own: no text and no estimate of the case before.
            before, after, upd = _run_update(TaskUpdateRunner(), task_id, parent)
            with subtests.test(answer=answer):
                payload = upd.payload()
                assert payload["error"] == ""
                assert payload["content"] == content
                times = (payload["etaLowAt"], payload["etaAt"], payload["etaHighAt"])
                if minutes is None:
                    assert times == (0, 0, 0)
                    continue
                # What the run left in the history: the child's own numbers,
                # and the estimate that was made of them and published.
                made = eta_observations.predictions()[-1]
                assert made["task_id"] == task_id
                assert (made["low_s"], made["best_s"], made["high_s"]) == pytest.approx(
                    tuple(60.0 * m for m in minutes)
                )
                # One clock: the run asked at a whole millisecond, the instant the
                # child's prompt named and the history dates the estimate by, and
                # the published times count from it.
                asked_at = made["asked_at"]
                assert instant(before) <= asked_at <= instant(after)
                shown = [made[key] for key in ("shown_low_s", "shown_best_s", "shown_high_s")]
                assert (upd.eta_low_at, upd.eta_at, upd.eta_high_at) == tuple(
                    asked_at + seconds for seconds in shown
                )
                # On the wire: that instant plus the shown seconds in whole
                # milliseconds, positive and in order.  (Finding tests2_sea.jsonl:
                # 0.01 and 0.56 min are a millisecond early for 4 instants in 10.)
                asked_ms = round(asked_at * 1000)
                assert times == tuple(asked_ms + round(seconds * 1000) for seconds in shown)
                assert 0 < times[0] <= times[1] <= times[2]
                # The answer came after the question: no more is left than it states.
                assert times[1] - payload["updatedAt"] <= round(shown[1] * 1000)
    assert len(requests) == 2 * len(cases)
    return requests


def test_runner_publishes_the_estimate_of_the_real_child(
    tmp_path: Path, subtests: pytest.Subtests,
) -> None:
    """The whole chain, however the child writes its estimate and whatever else it writes."""
    cases = _ESTIMATE_CASES + [(answer, answer, None) for answer in _PROSE_CASES]
    requests = _assert_published(tmp_path, subtests, cases)
    # The model was asked for the sentence, in the two forms the parser reads.
    asked = "\n".join(str(m["content"]) for m in requests[0]["messages"])
    assert '"Time left: <low>-<high> min, most likely <best> min."' in asked
    assert '"Time left: unknown."' in asked


def test_estimate_is_the_last_sentence_of_the_answer_or_nothing(
    tmp_path: Path, subtests: pytest.Subtests,
) -> None:
    """Whatever stands before an answer's last sentence comes back unchanged.

    Generated answers: a prefix of random markup, then no sentence, the
    sentence (in a paragraph of its own, sharing one, wrapped) or the
    sentence with something after it.  The parser returns the answer as
    it is, or without exactly its last sentence.
    """
    cases = _generated_answers(150, seed=20261120)
    # Every ending is in the sample, and half of the answers keep their sentence.
    assert 60 < sum(answer == content for answer, content, _minutes in cases) < 90
    _assert_published(tmp_path, subtests, cases)


def test_a_child_that_returns_a_failure_is_a_failed_update(tmp_path: Path) -> None:
    """What a failed child returns is the update's error, never the task's report.

    A run reports its own failure as a ``success: false`` result instead of
    raising: the child that passes ``success=False`` to ``finish``, and
    ``SorcarAgent.run`` for an error of its own (here a work dir it cannot make).
    """
    parent, task_id = _update_parent(tmp_path)
    runner = TaskUpdateRunner()
    script = _child_replies(task_id, [f"<p>Read parser.py. {_SAID}</p>"])
    script.append(finish_body("<p>Can&#39;t tell: <b>no</b> context</p>", success=False))
    with serve(script) as (url, _requests):
        parent.model_config = {"base_url": url, "api_key": "local"}
        _, _, reported = _run_update(runner, task_id, parent)
        _, _, gave_up = _run_update(runner, task_id, parent)
        (tmp_path / "file").write_text("")
        parent.work_dir = str(tmp_path / "file" / "dir")
        _, _, broken = _run_update(runner, task_id, parent)
    assert (reported.text, reported.error) == ("<p>Read parser.py.</p>", "")
    assert reported.eta_at > 0
    for failed in (gave_up, broken):
        # The last report and its estimate stay.
        assert failed.text == reported.text
        assert (failed.eta_low_at, failed.eta_at, failed.eta_high_at) == (
            reported.eta_low_at, reported.eta_at, reported.eta_high_at,
        )
    # The panel shows an error as text, and what the failed run spent.
    assert gave_up.error == "RuntimeError: Can't tell: no context"
    assert gave_up.cost > 0
    assert broken.error.startswith("RuntimeError: Task failed with error: ")
    assert "<" not in broken.error


def _due_in(upd: task_update.TaskUpdate) -> float:
    """Return the seconds from the end of *upd*'s last run to its next unforced run."""
    return upd.due_at - upd.finished_at


def _started_ago(task_id: str, seconds: float) -> float:
    """Make *task_id* a task that started *seconds* ago and return that start (epoch seconds)."""
    start_ms = int((time.time() - seconds) * 1000)
    _save_task_extra({"startTs": start_ms}, task_id=task_id)
    return start_ms / 1000.0


def _old_task(runner: TaskUpdateRunner, task_id: str) -> None:
    """Make *task_id* a task that started half an hour ago, for the report it has as well.

    A later report reads the start; the one on hand, whoever had it
    made (a poll, or the daemon's own look before it), is given the
    freshness of a report asked for that far into the task.  Call it
    while no report of the task is being made.
    """
    _started_ago(task_id, eta_aging.LONGEST_FRESH_S)
    with runner._lock:
        runner._updates[task_id].fresh_s = eta_aging.LONGEST_FRESH_S


def _assert_due_after_the_tasks_age(
    upd: task_update.TaskUpdate, before: float, after: float, start: float,
) -> None:
    """*upd*'s answer, asked for between *before* and *after*, is fresh for its task's age then.

    The task started at *start*; the run is asked at the first whole
    millisecond that is not before its own start.
    """
    assert before - start - 0.001 <= _due_in(upd) <= after - start + 0.002


@pytest.mark.usefixtures("empty_history")
def test_an_answer_stays_fresh_for_as_long_as_its_task_had_run(tmp_path: Path) -> None:
    """The next automatic run is due when the task is twice as old, whatever the estimate says.

    Two minutes later at least and half an hour at most: even an
    imminent finish must not trigger an extra automatic call, and only
    an explicit refresh can start another run before the deadline.
    Use an empty history so earlier scored estimates do not change the
    child's short and long forecasts.
    """
    parent, task_id = _update_parent(tmp_path)
    runner = TaskUpdateRunner()
    interval = pytest.approx(eta_aging.LONGEST_FRESH_S, abs=0.001)
    assert (eta_aging.SHORTEST_FRESH_S, eta_aging.LONGEST_FRESH_S) == (120.0, 1800.0)
    script = _child_replies(task_id, [
        "<p>A.</p>",
        "<p>A. Time left: 60-120 min, most likely 90 min.</p>",
        "<p>B. Time left: 4-12 min, most likely 8 min.</p>",
        "<p>C. Time left: 0-0 min, most likely 0 min.</p>",
        "<p>Time left: 20-40 min, most likely 30 min.</p>",
        "",
    ])
    with serve(script) as (url, requests):
        parent.model_config = {"base_url": url, "api_key": "local"}
        # A task that has just started is asked about again two minutes
        # later, estimate or not.
        plain = _run_update(runner, task_id, parent)[2]
        assert (plain.text, plain.error, plain.eta_at) == ("<p>A.</p>", "", 0.0)
        assert _due_in(plain) == pytest.approx(eta_aging.SHORTEST_FRESH_S, abs=0.001)
        # So it is while a page has the task's chat on its screen: the
        # five minutes of a chat somebody looks at are the longest wait.
        runner.seen(task_id, "page", True)
        shown = runner.poll(task_id, parent)
        assert _due_in(shown) == pytest.approx(eta_aging.SHORTEST_FRESH_S, abs=0.001)
        runner.seen(task_id, "page", False)
        # Ten minutes into the task the answer stays fresh for ten
        # minutes, however far away the finish it states.
        start = _started_ago(task_id, 600.0)
        before, after, far = _run_update(runner, task_id, parent)
        assert far.eta_at > far.finished_at + 2 * eta_aging.LONGEST_FRESH_S
        _assert_due_after_the_tasks_age(far, before, after, start)
        assert 600.0 <= _due_in(far) < 660.0
        # The age is the task's when the run was asked for, not when it was answered.
        assert _due_in(far) == pytest.approx(far.eta_asked_at - start, abs=0.0005)
        # ... and for five minutes with the chat on a screen.
        runner.seen(task_id, "page", True)
        shown = runner.poll(task_id, parent)
        assert _due_in(shown) == task_update.VISIBLE_UPDATE_INTERVAL_S == 300.0
        runner.seen(task_id, "page", False)

        # Even a short estimate is not a reason to ask again early.
        start = _started_ago(task_id, 1500.0)
        before, after, near = _run_update(runner, task_id, parent)
        assert near.finished_at < near.eta_at < near.due_at
        _assert_due_after_the_tasks_age(near, before, after, start)
        assert near.payload()["dueAt"] == int(near.due_at * 1000)
        # The fingerprint changed with the estimate.
        assert near.eta_at != far.eta_at
        assert near.sig != far.sig

        # A failed run (the task was stopped under it, so its child asked
        # the model nothing) keeps the answer and its estimate, but is not
        # retried before the longest interval, whatever the task's age.  It
        # ends microseconds after its start, and the fingerprint tells two
        # ends apart by the millisecond: it starts 2 ms after the end of the
        # run before it.
        stop_event = threading.Event()
        stop_event.set()
        _wait_until(lambda: time.time() >= near.finished_at + 0.002)
        failed = _run_update(runner, task_id, parent, stop_event)[2]
        assert failed.error == "The task was stopped before this update finished."
        assert failed.text == "<p>B.</p>"
        assert (failed.eta_low_at, failed.eta_at, failed.eta_high_at) == (
            near.eta_low_at, near.eta_at, near.eta_high_at,
        )
        assert _due_in(failed) == interval
        assert failed.sig != near.sig

        # About to finish (the SEA's range of "now" ends 0.01 min later, the
        # least its sentence states): the same rule still applies, and three
        # hours into a task it is the longest interval.
        _started_ago(task_id, 3 * 3600.0)
        ending = _run_update(runner, task_id, parent)[2]
        assert (ending.text, ending.error) == ("<p>C.</p>", "")
        assert 0.0 < ending.eta_low_at == ending.eta_at
        assert ending.eta_high_at - ending.eta_at == pytest.approx(0.6, abs=1e-6)
        assert _due_in(ending) == interval
        # An answer that is nothing but the sentence keeps the text and
        # brings its estimate ...
        bare = _run_update(runner, task_id, parent)[2]
        assert bare.text == "<p>C.</p>"
        assert bare.eta_at > ending.eta_at + 10 * 60
        assert _due_in(bare) == interval
        # ... and an empty answer keeps the text too, but drops the
        # estimate: it is always the last answer's.
        empty = _run_update(runner, task_id, parent)[2]
        assert (empty.text, empty.error) == ("<p>C.</p>", "")
        assert (empty.eta_low_at, empty.eta_at, empty.eta_high_at) == (0.0, 0.0, 0.0)
        assert _due_in(empty) == interval
    assert len(requests) == 12


def test_update_of_a_subagent_hangs_off_the_subagents_client_tab(
    tmp_path: Path,
) -> None:
    """A task update requested on a running SUB-agent announces itself
    under the tab every client shows that sub-agent in.

    The sub-agent's own ``_tab_id`` is the fan-out's synthetic
    ``task-…__sub_N`` id, which no client has: a ``new_tab`` carrying
    it is dropped by every client (``main.js`` ``case 'new_tab'``) and
    the update's tab never opens anywhere.  The clients show the
    sub-agent as ``{parent_tab_id}__sub_{task_id}``, and that is what
    the update's ``new_tab`` must carry — before any client has
    subscribed to the sub-agent's stream.
    """
    printer = CapturePrinter()
    grandparent_id, chat_id = _add_task(
        "Grandparent prompt", chat_id="",
        extra={"model": MODEL, "work_dir": str(tmp_path)},
    )
    subagent = ChatSorcarAgent("Parallel-child")
    subagent.work_dir = str(tmp_path)
    subagent.printer = printer
    subagent._tab_id = f"task-{grandparent_id}__sub_0"
    subagent._subagent_info = {
        "parent_task_id": grandparent_id,
        "parent_tab_id": "root-tab",
        "reviewer": False,
    }
    sub_task_id, _ = _add_task(
        "Sub-agent prompt", chat_id=chat_id,
        extra={
            "model": MODEL, "work_dir": str(tmp_path),
            "subagent": subagent._subagent_info,
        },
    )
    subagent.resume_chat_by_id(chat_id)
    with subagent._task_id_lock:
        subagent._last_task_id = sub_task_id

    # The child streams (its parent has a printer), so it needs the
    # streaming-capable stand-in endpoint rather than the scripted one.
    def respond(request: dict[str, Any]) -> dict[str, Any]:
        if any(m.get("role") == "tool" for m in request.get("messages", [])):
            return finish_response("<h4>Working</h4>")
        return tool_call_response("task_context", {"task_id": sub_task_id})

    standin = StandInModelServer(respond)
    try:
        subagent.model_name = STANDIN_MODEL
        subagent.model_config = standin.model_config
        text, _cost = run_task_update_sea(subagent, sub_task_id)
    finally:
        standin.stop()

    assert text == "<h4>Working</h4>"
    (new_tab,) = printer.events_of_type("new_tab")
    assert new_tab["parent_tab_id"] == f"root-tab__sub_{sub_task_id}"
    update_row = next(
        r for r in _chat_rows(chat_id) if r["parent_task_id"] == sub_task_id
    )
    assert update_row["is_side_channel"] == 1
    # Completion names the tab every surface opened on the ``new_tab``
    # (``{parent_tab_id}__sub_{task_id}``) and the update's synthetic tab.
    derived_tab, synthetic_tab = (
        e["tab_id"] for e in printer.events_of_type("subagentDone")
    )
    assert derived_tab == f"{new_tab['parent_tab_id']}__sub_{new_tab['task_id']}"
    assert synthetic_tab.startswith(f"task-{sub_task_id}__update-")


def test_mark_legacy_updates_as_side_channels_stamps_only_update_children() -> None:
    """Pre-flag task-update rows get stamped; other children and stamped rows are untouched."""
    parent_id, chat_id = _add_task("Parent task prompt", chat_id="")
    child: dict[str, Any] = {"subagent": {"parent_task_id": parent_id}}
    legacy_update, _ = _add_task(
        task_update_sea.PROMPT_TEMPLATE.format(task_id=parent_id), chat_id=chat_id, extra=child,
    )
    other_child, _ = _add_task("Review the diff", chat_id=chat_id, extra=child)
    already_stamped, _ = _add_task(
        task_update_sea.PROMPT_TEMPLATE.format(task_id=parent_id), chat_id=chat_id,
        extra={"subagent": {"parent_task_id": parent_id, "side_channel": True}},
    )
    # An update prompt naming ANOTHER task is not this parent's update.
    foreign_update, _ = _add_task(
        task_update_sea.PROMPT_TEMPLATE.format(task_id="0" * 32), chat_id=chat_id, extra=child,
    )

    assert mark_legacy_updates_as_side_channels() == 1
    flags = {r["id"]: r["is_side_channel"] for r in _chat_rows(chat_id)}
    assert flags == {
        parent_id: 0,
        legacy_update: 1,
        other_child: 0,
        already_stamped: 1,
        foreign_update: 0,
    }
    # Idempotent: a second daemon start stamps nothing.
    assert mark_legacy_updates_as_side_channels() == 0


def test_run_task_update_sea_adds_its_spend_to_a_finished_parents_row(
    tmp_path: Path,
) -> None:
    """A parent that finished while the update ran gets the spend on its row.

    The parent's final save has already written its totals (``endTs``
    set), so banking on the live agent alone would lose the update's
    cost; it is added to the ``task_history`` row instead.
    """
    parent = ChatSorcarAgent("task-update-finished-parent")
    parent.work_dir = str(tmp_path)
    task_id, chat_id = _add_task(
        "Finished parent", chat_id="",
        extra={
            "model": MODEL, "work_dir": str(tmp_path), "cost": 0.5,
            "tokens": 1000, "steps": 3, "endTs": int(time.time() * 1000),
        },
    )
    parent.resume_chat_by_id(chat_id)
    with parent._task_id_lock:
        parent._last_task_id = task_id
    budget_before = _agent_usage(parent)[0]
    script = [
        tool_call_body("task_context", {"task_id": task_id}, prompt_tokens=500),
        finish_body("<p>finished</p>", prompt_tokens=800),
    ]
    with serve(script) as (url, _requests):
        parent.model_name = MODEL
        parent.model_config = {"base_url": url, "api_key": "local"}
        text, cost = run_task_update_sea(parent, task_id)
    assert text == "<p>finished</p>"
    assert cost > 0.0
    rows = _chat_rows(chat_id)
    assert rows[0]["id"] == task_id
    assert rows[0]["cost"] == pytest.approx(0.5 + cost)
    assert rows[1]["parent_task_id"] == task_id
    # Not ALSO banked on the live counters: the row is the single account.
    assert _agent_usage(parent)[0] == pytest.approx(budget_before)


def _finish_at_once(requests: list[dict[str, Any]], request: dict[str, Any]) -> dict[str, Any]:
    """Record *request* and end the run that sent it at its first step."""
    requests.append(request)
    return finish_response("<p>Reading parser.py.</p>")


@contextlib.contextmanager
def _model_endpoints(
    asked: dict[str, list[dict[str, Any]]],
) -> Iterator[dict[str, StandInModelServer]]:
    """Serve each model of *asked* on an endpoint of its own that records into its list.

    Each endpoint's stop is registered as it starts, so a failing start
    or stop leaves none of the others serving.
    """
    with contextlib.ExitStack() as stack:
        servers: dict[str, StandInModelServer] = {}
        for model, requests in asked.items():
            servers[model] = StandInModelServer(partial(_finish_at_once, requests))
            stack.callback(servers[model].stop)
        yield servers


def _update_at_allocation(
    runner: TaskUpdateRunner, agent: ChatSorcarAgent, task_id: str, _chat_id: str,
) -> None:
    """Poll *task_id* and wait for the update that poll starts.

    As a run's ``_on_task_id_allocated`` this is the first poll after the
    allocation of the task's row: the earliest a page's ``getTaskUpdate``
    or the daemon's sweep starts the task's first update, while the run
    has still to set itself up.
    """
    runner.poll(task_id, agent)
    _wait_until(lambda: not runner.poll(task_id, agent).running, timeout=60.0)


class _SnapshotAfterReset(ChatSorcarAgent):
    """Records what a side channel takes from the agent once ``_reset`` has run."""

    def _reset(self, *args: Any, **kwargs: Any) -> None:
        super()._reset(*args, **kwargs)
        self.after_reset = model_snapshot(self)


def test_update_started_at_the_row_allocation_asks_the_tasks_model(tmp_path: Path) -> None:
    """The first poll after a task's row is allocated runs the update on that task's model.

    One agent runs two tasks, as a tab's does, each on a model and an
    endpoint of its own.  The run stored its model on the agent only in
    ``RelentlessAgent._reset``, after its set-up: the first task's update
    asked the daemon's default model at the default provider (the agent
    named no model yet), the second task's asked the first task's model
    at the first task's endpoint.  ``_reset`` then took the endpoint
    away again until the run stored it a few statements later.
    """
    runner = TaskUpdateRunner()
    agent = _SnapshotAfterReset("task-update-at-allocation")
    printer = CapturePrinter()
    asked: dict[str, list[dict[str, Any]]] = {STANDIN_MODEL: [], MODEL: []}
    with _model_endpoints(asked) as servers:
        for model, server in servers.items():
            agent.run(
                prompt_template=f"Parse the log with {model}",
                model_name=model,
                model_config=server.model_config,
                work_dir=str(tmp_path),
                printer=printer,
                web_tools=False,
                is_parallel=False,
                append_basic_tools=False,
                _on_task_id_allocated=partial(_update_at_allocation, runner, agent),
            )
            # The task's endpoint was asked by the task's update (the ``/eta``
            # child: the run with the ``task_context`` tool), for the task's model.
            update_calls = [r["model"] for r in asked[model] if "task_context" in tool_names(r)]
            assert update_calls == [model]
            update = runner.kept(agent.last_task_id)
            assert update is not None
            assert (update.text, update.error) == ("<p>Reading parser.py.</p>", "")
            assert agent.after_reset[:2] == (model, server.model_config)


class _PlainSnapshotAfterReset(SorcarAgent):
    """A non-chat agent that records what a side channel takes from it once ``_reset`` has run."""

    def _reset(self, *args: Any, **kwargs: Any) -> None:
        super()._reset(*args, **kwargs)
        self.after_reset = model_snapshot(self)


def test_a_reused_agent_names_the_new_runs_endpoint_from_its_reset_on(tmp_path: Path) -> None:
    """``_reset`` stores a run's model and its endpoint together.

    A side channel, or a Stop between ``_reset`` and the rest of the set-up,
    must never see the new run's model with the previous run's endpoint.
    """
    agent = _PlainSnapshotAfterReset("reset-stores-the-endpoint")
    with _model_endpoints({STANDIN_MODEL: [], MODEL: []}) as servers:
        for model, server in servers.items():
            agent.run(
                prompt_template=f"Parse the log with {model}",
                model_name=model,
                model_config=server.model_config,
                work_dir=str(tmp_path),
                printer=CapturePrinter(),
                web_tools=False,
                is_parallel=False,
                append_basic_tools=False,
            )
            assert agent.after_reset[:2] == (model, server.model_config)


class TestGetTaskUpdateOverWss(IsolatedAsyncioTestCase):
    """``getTaskUpdate`` over a live WSS connection."""

    async def asyncSetUp(self) -> None:
        self.server, _root = await start_tls_daemon(self, "kiss-task-update-wss-")
        self.sea = _ScriptedSea()
        # Registered after the daemon's stop, so it runs first: no update
        # thread is left waiting or publishing to a stopped daemon.
        self.addAsyncCleanup(asyncio.to_thread, self.sea.close)
        self._agents: dict[str, Any] = {}
        agent_server = self.server._agent_server
        agent_server.task_updates = TaskUpdateRunner(
            run_sea=self.sea, on_update=agent_server._notify_history_changed,
        )

    def _register_task(
        self, tab_id: str, *, active: bool = True, state_key: str = "",
    ) -> str:
        """Register a running agent state for *tab_id*; return its task id.

        *state_key* is the registry key (the persisted task id once the
        run allocated its row; ``""`` uses the task id).  The task's row
        is written now: the task has just started.
        """
        agent = ChatSorcarAgent(f"task-update-wss {tab_id}")
        task_id, chat_id = _add_task(f"prompt for {tab_id}")
        agent.resume_chat_by_id(chat_id)
        with agent._task_id_lock:
            agent._last_task_id = task_id
        state = agent_state.AgentState(
            state_key or task_id, agent=agent, tab_id=tab_id, server_owned=True,
            is_task_active=active,
        )
        agent_state.register(state)
        self.addCleanup(agent_state.unregister, state_key or task_id, state)
        self._agents[task_id] = agent
        return task_id

    async def _poll(self, ws: Any, fields: dict[str, Any]) -> dict[str, Any]:
        """Send one ``getTaskUpdate`` and return its ``taskUpdate`` reply."""
        await ws.send(json.dumps({"type": "getTaskUpdate", **fields}))
        reply = await recv_until(ws.recv, "taskUpdate", 5)
        self.assertEqual(reply["token"], fields.get("token", ""))
        return reply

    async def _connect(self) -> Any:
        ws = await connect(f"wss://127.0.0.1:{self.server.port}/ws", ssl=no_verify_ssl())
        await ws.send(json.dumps({"type": "auth", "password": ""}))
        await recv_until(ws.recv, "auth_ok", 5)
        return ws

    async def test_tab_without_a_running_task_replies_nothing(self) -> None:
        idle_task = self._register_task("t-idle", active=False)
        # A run that ended before it had a row (its set-up failed, or a Stop
        # came first): it is over, its follow-up queue closed, while its worker
        # still holds the tab, with the active flag still up and then lowered.
        self._register_task("t-ended", state_key="ended-without-a-row")
        ended_state = agent_state.find_by_tab("t-ended")
        assert ended_state is not None
        ended_state.task_thread = threading.Thread()
        ended_state.followup_queue_closed = True
        # A run that is over and whose task was never asked for an update:
        # none is run for it any more.
        self._register_task("t-over")
        over_state = agent_state.find_by_tab("t-over")
        assert over_state is not None
        over_state.followup_queue_closed = True
        ws = await self._connect()
        try:
            unknown = await self._poll(ws, {"tabId": "t-unknown", "token": "1"})
            idle = await self._poll(ws, {"tabId": "t-idle", "token": "2"})
            no_tab = await self._poll(ws, {"token": "3"})
            ended = await self._poll(ws, {"tabId": "t-ended", "token": "4"})
            ended_state.is_task_active = False
            winding_down = await self._poll(ws, {"tabId": "t-ended", "token": "5"})
            over = await self._poll(ws, {"tabId": "t-over", "token": "6", "refresh": True})
        finally:
            ended_state.task_thread = None
            await ws.close()
            self.sea.release(("<p>Unasked.</p>", 0.0))
        self.assertEqual(self.sea.calls, [])
        for reply in (unknown, idle, no_tab, ended, winding_down, over):
            self.assertIs(reply["exists"], False)
            self.assertEqual(reply["content"], "")
            self.assertEqual(reply["sig"], "")
            self.assertEqual(reply["taskId"], "")
            self.assertNotIn("unchanged", reply)
            # No estimate for a task that is not running.
            for key in ("etaAt", "etaLowAt", "etaHighAt", "etaAskedAt"):
                self.assertEqual(reply[key], 0)
        self.assertEqual(unknown["tabId"], "t-unknown")
        self.assertEqual(unknown["token"], "1")
        self.assertEqual(idle["token"], "2")
        self.assertEqual(no_tab["tabId"], "")
        self.assertEqual(self.sea.calls, [])
        self.assertIsNotNone(idle_task)

    async def test_task_without_its_row_yet_is_told_its_first_update_is_prepared(self) -> None:
        """The panel shows a task's progress from the start, before the task has an id.

        A run's worker is installed at its submit and marks the state
        active once it has set the run up, before the run allocates
        its history row (which re-keys the state to the new id); a
        reused tab's agent still names the PREVIOUS task then.  A poll
        before the row is told what it is told while the first update
        runs, and starts no agent, not even on a refresh.  The first
        poll after the allocation runs the first update, under the same
        fingerprint: the panel has nothing to repaint.  A poll between
        two ``<task>`` blocks of one prompt is in the same window: the
        first block's row is finished, the next block has none yet.
        """
        previous = self._register_task("t-reused", active=False, state_key="pre-allocation-key")
        agent = self._agents[previous]
        state = agent_state.find_by_tab("t-reused")
        assert state is not None
        state.task_thread = threading.Thread()
        ws = await self._connect()
        try:
            early = await self._poll(ws, {"tabId": "t-reused", "token": "4", "refresh": True})
            self.assertEqual(
                {key: early[key] for key in (
                    "exists", "running", "taskId", "content", "updatedAt", "dueAt", "sig",
                    "token",
                )},
                {"exists": True, "running": True, "taskId": "", "content": "",
                 "updatedAt": 0, "dueAt": 0, "sig": "0.000:1", "token": "4"},
            )
            # The worker has set the run up: the task runner marks the state active.
            state.is_task_active = True
            same = await self._poll(
                ws, {"tabId": "t-reused", "knownSig": early["sig"], "token": "4"},
            )
            self.assertIs(same["unchanged"], True)
            self.assertEqual(self.sea.calls, [])

            # The run allocates its row: the agent names the new task and
            # the state is re-keyed to it (the registry call of the
            # printer's ``agent_task_allocated``, which run on this thread
            # would also make it the task's, for a Stop to interrupt).
            task_id, _chat_id = _add_task("the next task of t-reused")
            with agent._task_id_lock:
                agent._last_task_id = task_id
            agent_state.rekey(state, task_id)
            self.addCleanup(agent_state.unregister, task_id, state)
            first = await self._poll(
                ws, {"tabId": "t-reused", "knownSig": early["sig"], "token": "4"},
            )
            self.assertIs(first["unchanged"], True)
            self.assertEqual((first["taskId"], first["running"]), (task_id, True))
            await asyncio.to_thread(_wait_until, lambda: len(self.sea.calls) == 1)
            self.assertIs(self.sea.calls[0][0], agent)
            self.assertEqual(self.sea.calls[0][1], task_id)

            # The task was the first ``<task>`` block of its prompt and
            # ends: the task runner finishes its row, which the state and
            # the agent go on naming until the next block has allocated
            # its own.  A poll in between is told what `early` was told:
            # it is neither shown the finished block's update nor does
            # its refresh run one.
            self.sea.release(("<p>Started.</p>", 0.0))
            await asyncio.to_thread(
                _wait_until,
                lambda: not self.server._agent_server.task_updates.poll(task_id, agent).running,
            )
            now_ms = int(time.time() * 1000)
            _save_subtask_extra(state, task_id, MODEL, "", now_ms - 1000, now_ms)
            between = await self._poll(ws, {"tabId": "t-reused", "token": "4", "refresh": True})
            self.assertEqual(between, early)
            self.assertEqual(len(self.sea.calls), 1)
            # Had it been the prompt's last block (the task runner closes
            # the follow-up queue after that one), the panel would be told
            # the update the task has; a refresh runs nothing more for a
            # run that is over.
            state.followup_queue_closed = True
            last = await self._poll(ws, {"tabId": "t-reused", "token": "4", "refresh": True})
            self.assertEqual(
                (last["taskId"], last["content"], last["running"]),
                (task_id, "<p>Started.</p>", False),
            )
            self.assertEqual(len(self.sea.calls), 1)
        finally:
            state.task_thread = None
            await ws.close()
            self.sea.release(("<p>Started.</p>", 0.0))

    async def test_side_channel_has_no_update_of_its_own(self) -> None:
        """Looking at a task update's own nested tab runs no update of that update.

        A first update waits for nothing, so the poll of a side
        channel's tab (an update's run, an ``/ask`` answerer) would have
        the update agent report on it at once.  A worker sub-agent is a
        task like any other: its tab's poll runs its first update.
        """
        side_id = self._register_task("t-side")
        worker_id = self._register_task("t-worker")
        for task_id, side_channel in ((side_id, True), (worker_id, False)):
            self._agents[task_id]._subagent_info = {
                "parent_task_id": "the-parent-task", "parent_tab_id": "t-parent",
                "reviewer": False, "side_channel": side_channel,
            }
        # Unlike an explicit panel request, a sweep ignores children,
        # other servers' tasks, and a worker whose row already ended.
        self._register_task("t-elsewhere")
        ended = self._register_task("t-ended")
        _save_task_extra({"endTs": int(time.time() * 1000)}, task_id=ended)
        self._register_task("t-idle", active=False)
        self._register_task("t-starting", state_key="not-yet-allocated")
        for tab in ("t-side", "t-worker", "t-ended", "t-idle", "t-starting"):
            state = agent_state.find_by_tab(tab)
            assert state is not None
            state.admitted_by = self.server._agent_server._admission
            if tab == "t-worker":
                state.parent_task_id = "the-parent-task"
        await asyncio.to_thread(self.server._sweep_task_estimates)
        self.assertIsNone(self.server._agent_server.task_updates.kept(worker_id))
        self.assertEqual(self.sea.calls, [])
        ws = await self._connect()
        try:
            polled = await self._poll(ws, {"tabId": "t-side", "token": "5"})
            forced = await self._poll(ws, {"tabId": "t-side", "token": "6", "refresh": True})
            worker = await self._poll(ws, {"tabId": "t-worker", "token": "7"})
        finally:
            await ws.close()
            self.sea.release(("<p>Working.</p>", 0.0))
        for reply in (polled, forced):
            self.assertIs(reply["exists"], False)
            self.assertEqual((reply["taskId"], reply["sig"], reply["content"]), ("", "", ""))
        self.assertEqual((worker["exists"], worker["running"]), (True, True))
        self.assertEqual(worker["taskId"], worker_id)
        await asyncio.to_thread(_wait_until, lambda: len(self.sea.calls) == 1)
        self.assertEqual(self.sea.calls[0][1], worker_id)
        runner = self.server._agent_server.task_updates
        await asyncio.to_thread(
            _wait_until,
            lambda: (kept := runner.kept(worker_id)) is not None and not kept.running,
        )
        kept = runner.kept(worker_id)
        assert kept is not None
        self.assertEqual((kept.text, kept.error), ("<p>Working.</p>", ""))

    async def test_running_task_is_reported_polled_and_refreshed(self) -> None:
        """An unwatched task gets one update shared by Chats and Task Progress.

        The sweep is the one the daemon runs on its timer. A failure of
        the notification transport or the worker pool cannot be induced
        through this connection without replacing those services.
        """
        task_id = self._register_task("t-run")
        state = agent_state.find_by_tab("t-run")
        assert state is not None
        state.admitted_by = self.server._agent_server._admission
        state.task_thread = threading.current_thread()
        ws = await self._connect()
        try:
            self.assertNotIn("etaAt", await self._history_row(ws, task_id))
            # Nobody has opened Task Progress. The first sweep starts it.
            await asyncio.to_thread(self.server._sweep_task_estimates)
            await asyncio.to_thread(_wait_until, lambda: len(self.sea.calls) == 1)
            # Opening the panel during the run must not start a second one.
            first = await self._poll(ws, {"tabId": "t-run", "token": "7"})
            self.assertIs(first["exists"], True)
            self.assertIs(first["running"], True)
            self.assertEqual((first["updatedAt"], first["dueAt"]), (0, 0))
            self.assertEqual(first["taskId"], task_id)
            self.assertEqual(first["content"], "")
            self.assertEqual(first["token"], "7")
            self.assertEqual(first["tabId"], "t-run")
            self.assertEqual(first["sig"], "0.000:1")
            self.assertEqual((first["etaLowAt"], first["etaAt"], first["etaHighAt"]), (0, 0, 0))
            self.assertEqual(self.sea.calls[0][1], task_id)
            self.assertIs(self.sea.calls[0][0], self._agents[task_id])

            same = await self._poll(
                ws, {"tabId": "t-run", "knownSig": first["sig"], "token": "7"},
            )
            self.assertIs(same["unchanged"], True)
            self.assertNotIn("content", same)
            self.assertEqual(same["sig"], first["sig"])

            self.sea.release((
                "<h4>Progress</h4><p>read 3 files</p>"
                "<p>Time left: 4-12 min, most likely 8 min.</p>", 0.07,
            ))
            # The history nudge is sent only after the new estimate is available.
            await recv_until(ws.recv, "tasks_updated", 5)
            row = await self._history_row(ws, task_id)
            await asyncio.to_thread(self.server._sweep_task_estimates)
            done = await self._poll(
                ws, {"tabId": "t-run", "knownSig": first["sig"], "token": "7"},
            )
            self.assertNotIn("unchanged", done)
            self.assertIs(done["running"], False)
            self.assertEqual(done["content"], "<h4>Progress</h4><p>read 3 files</p>")
            self.assertEqual(done["error"], "")
            self.assertEqual(done["cost"], 0.07)
            self.assertGreater(done["updatedAt"], 0)
            self.assertNotEqual(done["sig"], first["sig"])
            # The answer's time-left sentence arrives as three finish times:
            # the instant the run was asked at plus its 4, 8 and 12 minutes,
            # to the millisecond. The next automatic update is due two
            # minutes later (whole milliseconds): the task has just started.
            asked_ms = round(self.sea.asked[0] * 1000)
            self.assertEqual(
                (done["etaLowAt"], done["etaAt"], done["etaHighAt"]),
                (asked_ms + 4 * 60_000, asked_ms + 8 * 60_000, asked_ms + 12 * 60_000),
            )
            # They count from that instant: the panel and the Chats row, which
            # gets the same four times, age the estimate from it.
            self.assertEqual(done["etaAskedAt"], asked_ms)
            times = ("etaAt", "etaLowAt", "etaHighAt", "etaAskedAt")
            self.assertEqual([row[key] for key in times], [done[key] for key in times])
            left_ms = done["etaAt"] - done["updatedAt"]
            self.assertGreater(left_ms, 7 * 60_000)
            self.assertLessEqual(left_ms, 8 * 60_000)
            self.assertLessEqual(abs(done["dueAt"] - done["updatedAt"] - 2 * 60_000), 1)
            # Still fresh: no new run.
            await asyncio.to_thread(self.server._sweep_task_estimates)
            self.assertEqual(len(self.sea.calls), 1)

            refreshed = await self._poll(
                ws, {"tabId": "t-run", "knownSig": done["sig"], "token": "7",
                     "refresh": True},
            )
            self.assertIs(refreshed["running"], True)
            self.assertEqual(refreshed["content"], done["content"])
            self.assertNotEqual(refreshed["sig"], done["sig"])
            await asyncio.to_thread(_wait_until, lambda: len(self.sea.calls) == 2)
            self.sea.release(("<h4>Progress</h4><p>read 5 files</p>", 0.02))
            await asyncio.to_thread(
                _wait_until,
                lambda: self.server._agent_server.task_updates.poll(
                    task_id, self._agents[task_id],
                ).text.endswith("5 files</p>"),
            )
            # The newer answer has no estimate: the times are zero again
            # and the fingerprint changed with them.
            last = await self._poll(
                ws, {"tabId": "t-run", "knownSig": done["sig"], "token": "7"},
            )
            self.assertNotIn("unchanged", last)
            self.assertEqual((last["etaLowAt"], last["etaAt"], last["etaHighAt"]), (0, 0, 0))
            self.assertEqual(last["etaAskedAt"], 0)
            row = await self._history_row(ws, task_id)
            self.assertEqual((row["etaAt"], row["etaAskedAt"]), (0, 0))
            # ... and the next run is due two minutes later again.
            self.assertLessEqual(abs(last["dueAt"] - last["updatedAt"] - 2 * 60_000), 1)
            # Somebody waited for both runs: the task's first and the refresh.
            # Nobody waits for the one the sweep starts once the answer is no
            # longer fresh.
            updates = self.server._agent_server.task_updates
            with updates._lock:
                updates._updates[task_id].finished_at -= eta_aging.SHORTEST_FRESH_S
            await asyncio.to_thread(self.server._sweep_task_estimates)
            await asyncio.to_thread(_wait_until, lambda: len(self.sea.calls) == 3)
            self.assertEqual(self.sea.awaited, [True, True, False])
            self.sea.release(("<h4>Progress</h4><p>read 9 files</p>", 0.01))
            await asyncio.to_thread(
                _wait_until,
                lambda: updates.poll(task_id, self._agents[task_id]).text.endswith("9 files</p>"),
            )
        finally:
            state.task_thread = None
            await ws.close()

    async def _finish_run(self, task_id: str, run: int, answer: str) -> None:
        """Let the *run*-th run of the update agent, once started, end with *answer*."""
        await asyncio.to_thread(_wait_until, lambda: len(self.sea.calls) == run)
        self.sea.release((answer, 0.0))
        runner = self.server._agent_server.task_updates
        await asyncio.to_thread(
            _wait_until, lambda: runner.poll(task_id, self._agents[task_id]).text == answer,
        )

    async def test_page_says_what_is_on_its_screen_and_a_switch_runs_once(self) -> None:
        """``visible`` sets the interval, a switch runs one update, a chat that left runs none."""
        task_id = self._register_task("t-seen")
        # An hour into the task a report is fresh for as long as the
        # screens allow; one of a younger task is not, whatever they say
        # (test_an_answer_stays_fresh_for_as_long_as_its_task_had_run).
        _started_ago(task_id, 3600.0)
        state = agent_state.find_by_tab("t-seen")
        assert state is not None
        state.admitted_by = self.server._agent_server._admission
        state.task_thread = threading.current_thread()
        runner = self.server._agent_server.task_updates
        poll = {"tabId": "t-seen", "token": "1"}
        ws = await self._connect()
        try:
            self.assertIs((await self._poll(ws, poll))["running"], True)
            await self._finish_run(task_id, 1, "<p>one</p>")
            # Six minutes old and on nobody's screen: neither a page's
            # poll nor the daemon's sweep has the report written anew.
            _age_report(runner, task_id, 6 * 60)
            unseen = await self._poll(ws, poll)
            await asyncio.to_thread(self.server._sweep_task_estimates)
            self.assertIs(unseen["running"], False)
            self.assertAlmostEqual(unseen["dueAt"] - unseen["updatedAt"], 30 * 60_000, delta=1)
            self.assertEqual(len(self.sea.calls), 1)
            # The page says that the chat is on its screen: the report
            # is due at once, and five minutes after each run from then on.
            shown = await self._poll(ws, {**poll, "visible": True})
            self.assertIs(shown["running"], True)
            self.assertAlmostEqual(shown["dueAt"] - shown["updatedAt"], 5 * 60_000, delta=1)
            await asyncio.to_thread(_wait_until, lambda: len(self.sea.calls) == 2)
            # The user puts the chat on screen in the place of another
            # while that run is in flight: the switch joins it.
            joined = await self._poll(ws, {**poll, "visible": True, "refresh": True})
            self.assertIs(joined["running"], True)
            await self._finish_run(task_id, 2, "<p>two</p>")
            self.assertEqual(len(self.sea.calls), 2)
            # A switch to a fresh report has it written anew, once.
            switched = await self._poll(ws, {**poll, "visible": True, "refresh": True})
            self.assertIs(switched["running"], True)
            self.assertEqual(switched["content"], "<p>two</p>")
            await self._finish_run(task_id, 3, "<p>three</p>")
            self.assertEqual(len(self.sea.calls), 3)
            # On a screen, the daemon's own sweep has it written anew
            # after five minutes.
            _age_report(runner, task_id, 5 * 60)
            await asyncio.to_thread(self.server._sweep_task_estimates)
            await self._finish_run(task_id, 4, "<p>four</p>")
            # A second page shows the chat as well, and leaves it: the
            # first page's word holds, and the sweep goes on by it.
            other = await self._connect()
            try:
                await self._poll(other, {**poll, "visible": True})
                parted = await self._poll(other, {**poll, "visible": False})
            finally:
                await other.close()
            self.assertAlmostEqual(parted["dueAt"] - parted["updatedAt"], 5 * 60_000, delta=1)
            _age_report(runner, task_id, 5 * 60)
            await asyncio.to_thread(self.server._sweep_task_estimates)
            await self._finish_run(task_id, 5, "<p>five</p>")
            # The chat leaves the last screen: that word runs nothing,
            # not even with a refresh, and its answer already says that
            # the report waits half an hour again.
            left = await self._poll(ws, {**poll, "visible": False, "refresh": True})
            self.assertIs(left["running"], False)
            self.assertEqual(left["content"], "<p>five</p>")
            self.assertAlmostEqual(left["dueAt"] - left["updatedAt"], 30 * 60_000, delta=1)
            _age_report(runner, task_id, 6 * 60)
            after = await self._poll(ws, poll)
            self.assertIs(after["running"], False)
            self.assertAlmostEqual(after["dueAt"] - after["updatedAt"], 30 * 60_000, delta=1)
            # Nor does that word start a report that is due: the next
            # poll does, a page's or the sweep's.
            _age_report(runner, task_id, 25 * 60)
            parting = await self._poll(ws, {**poll, "visible": False})
            self.assertIs(parting["running"], False)
            self.assertEqual(len(self.sea.calls), 5)
            # The run is over while a page shows its chat: what the
            # task keeps is told as it is, fresh for the half hour.
            back = await self._poll(ws, {**poll, "visible": True})
            self.assertIs(back["running"], True)
            await self._finish_run(task_id, 6, "<p>six</p>")
            state.followup_queue_closed = True
            over = await self._poll(ws, {**poll, "visible": True})
            self.assertIs(over["running"], False)
            self.assertEqual(over["content"], "<p>six</p>")
            self.assertAlmostEqual(over["dueAt"] - over["updatedAt"], 30 * 60_000, delta=1)
            self.assertEqual(len(self.sea.calls), 6)
        finally:
            state.task_thread = None
            await ws.close()

    async def _history_row(self, ws: Any, task_id: str) -> dict[str, Any]:
        """Send one ``getHistory`` and return *task_id*'s row of its reply."""
        await ws.send(json.dumps({"type": "getHistory"}))
        ev = await recv_until(ws.recv, "history", 5)
        rows: dict[str, dict[str, Any]] = {s["task_id"]: s for s in ev["sessions"]}
        return rows[task_id]


class TestGetTaskUpdateOverLocalChannel(unittest.TestCase):
    """A local-channel ``getTaskUpdate`` gets a direct ``taskUpdate`` reply.

    Chat pages on the local WSS connection poll ``getTaskUpdate`` to
    fill the Task Info view, so the command is served to local and remote clients alike and
    the reply must come back on the requesting connection.
    """

    def setUp(self) -> None:
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.server = self.enterContext(
            serve_local_daemon(os.path.join(tmp, "sorcar-local.json"), tmp),
        )

    def test_local_get_task_update_gets_direct_reply(self) -> None:
        """A chat editor panel's poll under an idle tab id is answered on its connection."""

        async def _talk() -> dict[str, Any]:
            reader, writer = await open_local_connection(self.server)
            try:
                writer.write(
                    json.dumps({
                        "type": "getTaskUpdate", "tabId": "editor-panel-tab",
                        "knownSig": "", "token": "9", "refresh": False,
                    }).encode() + b"\n"
                )
                await writer.drain()
                line = await asyncio.wait_for(reader.readline(), timeout=10)
                event: dict[str, Any] = json.loads(line)
                return event
            finally:
                writer.close()
                await writer.wait_closed()

        event = asyncio.run(asyncio.wait_for(_talk(), timeout=15))
        self.assertEqual(event.get("type"), "taskUpdate")
        self.assertIs(event.get("exists"), False)
        self.assertEqual(event.get("content"), "")
        self.assertEqual(event.get("tabId"), "editor-panel-tab")
        self.assertEqual(event.get("token"), "9")


if __name__ == "__main__":
    unittest.main()
