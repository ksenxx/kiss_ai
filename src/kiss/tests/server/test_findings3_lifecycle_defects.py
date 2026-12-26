# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end reproductions for round-3 task-lifecycle audit findings.

Each test reproduces a confirmed defect from the deep audit of
``src/kiss/server/{server,task_runner,commands}.py`` and passes only
because the defect is fixed (behavior preserved by the task-keyed
``kiss.server.agent_state`` registry):

S3-05  A second ``run`` (or an ``appendUserMessage``) submitted during
       the task startup window — worker thread installed and alive but
       ``is_task_active`` not yet raised — must be queued on the
       state's ``pending_user_messages``, not silently dropped.

S3-07  Mandatory end-of-task cleanup (clearing ``is_task_active`` /
       ``is_running_non_wt`` and the printer's per-task recording)
       must run in its own ``finally`` so a persistence crash cannot
       leave the task permanently flagged active.

S3-08  The follow-up suggestion (the agent's own
       ``finish(suggested_next_task=...)``) must persist exactly once:
       while the run's agent is still resolvable through the registry
       (live ``_last_task_id``) a plain broadcast double-persists, so
       ``_run_task`` emits it with ``broadcast_transient`` (never
       auto-persisted) plus one explicit append, and every watching
       tab still receives a stamped copy.

S3-09  ``_subagent_is_done`` must agree with
       ``_attach_viewer_to_running_chat``: both consult the same live-state
       predicate on the task-keyed registry, so replay can never
       reattach a task as running while telling its tab that the
       sub-agent is over (``subagentDone``).

S3-14  (verification) ``JsonPrinter.cleanup_task`` prunes the task's
       subscriber set after a linger period instead of retaining it
       for the tab's whole lifetime.

The tests use real threads, a real ``AgentServer``, a real
``JsonPrinter``, and a real temporary SQLite database.  The only
harness device is a local stand-in model endpoint: the FULL production
task lifecycle in ``_run_task``/``_run_task_inner`` executes, the
agent's run loop included, without a live LLM call.
"""

from __future__ import annotations

import shutil
import tempfile
import threading
import time
import unittest
from functools import partial
from pathlib import Path
from typing import Any, cast

import kiss.agents.sorcar.persistence as th
from kiss.agents.sorcar import db_files
from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.server import agent_state
from kiss.server.server import AgentServer, _subagent_is_done
from kiss.tests.persistence_helpers import close_db
from kiss.tests.server.conftest import (
    clear_agent_states,
    init_repo,
    join_run_workers,
    redirect_persistence,
    restore_persistence,
)
from kiss.tests.server.parallel_agent_harness import (
    STANDIN_MODEL,
    StandInModelServer,
    finish_response,
    tool_names,
)
from kiss.tests.server.pause import Pause


def _private_persistence(case: unittest.TestCase) -> str:
    """Give *case* a private temp dir and history DB, both undone by its cleanups."""
    tmpdir = tempfile.mkdtemp()
    case.addCleanup(shutil.rmtree, tmpdir, True)
    case.addCleanup(restore_persistence, redirect_persistence(tmpdir))
    case.addCleanup(clear_agent_states)
    return tmpdir


def _start_held_worker(case: unittest.TestCase, release: threading.Event) -> threading.Thread:
    """Start a worker that waits for *release* (60 s at most); the cleanups free and join it."""
    worker = threading.Thread(target=release.wait, args=(60,), daemon=True)
    worker.start()
    case.addCleanup(worker.join, 10)
    case.addCleanup(release.set)  # runs first: cleanups run last-in, first-out
    return worker


def _count_followup_rows(task_id: str) -> int:
    """Count persisted ``followup_suggestion`` event rows for *task_id*."""
    th._flush_chat_events()
    conn = db_files.connect(th._DB_PATH)
    try:
        row = conn.execute(
            "SELECT COUNT(*) FROM events WHERE task_id = ? "
            "AND event_json LIKE '%followup_suggestion%'",
            (task_id,),
        ).fetchone()
        return int(row[0])
    finally:
        conn.close()


class TestStartupWindowInput(unittest.TestCase):
    """S3-05: input typed during the task startup window must be queued.

    ``_cmd_run`` installs and starts ``state.task_thread`` and only
    later (inside the worker) raises ``is_task_active``.  The tests
    recreate exactly that window with a real alive worker thread whose
    ``is_task_active`` flag is still False.
    """

    def setUp(self) -> None:
        _private_persistence(self)
        self.server = AgentServer()
        self.tab_id = "s305-tab"
        worker = _start_held_worker(self, threading.Event())
        with self.server._state_lock:
            state = agent_state.AgentState(
                "s305-run-key",
                tab_id=self.tab_id,
                server_owned=True,
                is_task_active=False,  # startup window: thread alive, flag down
            )
            state.task_thread = worker
            agent_state.register(state)
        self.state = state

    def test_second_run_during_startup_window_is_queued(self) -> None:
        self.server._handle_command({
            "type": "run",
            "prompt": "follow-up typed during startup window",
            "tabId": self.tab_id,
        })
        self.assertIn(
            "follow-up typed during startup window",
            self.state.pending_user_messages,
            "a second `run` submitted while the worker thread was alive "
            "but is_task_active was still False must queue the prompt, "
            "not silently drop it",
        )
        self.assertIn(
            "follow-up typed during startup window",
            self.state.unattributed_prompt_echoes,
            "the queued prompt has no owning task id yet, so it must be "
            "recorded for late attribution",
        )

    def test_append_user_message_during_startup_window_is_queued(self) -> None:
        self.server._handle_command({
            "type": "appendUserMessage",
            "prompt": "typed while the task was starting",
            "tabId": self.tab_id,
        })
        self.assertIn(
            "typed while the task was starting",
            self.state.pending_user_messages,
            "appendUserMessage during the startup window must queue the "
            "prompt on the tab's own live task",
        )

    def test_truly_idle_tab_still_drops_append(self) -> None:
        idle_id = "s305-idle-tab"
        with self.server._state_lock:
            idle = agent_state.AgentState(
                "s305-idle-key",
                tab_id=idle_id,
                server_owned=True,
            )
            agent_state.register(idle)
        try:
            self.server._handle_command({
                "type": "appendUserMessage",
                "prompt": "message to an idle tab",
                "tabId": idle_id,
            })
            self.assertEqual(
                idle.pending_user_messages,
                [],
                "a tab with no thread and no active task must still "
                "reject queued input (nothing would ever drain it)",
            )
        finally:
            agent_state.unregister("s305-idle-key", idle)


class TestSubagentDoneConsistency(unittest.TestCase):
    """S3-09: ``_subagent_is_done`` must agree with reattachment."""

    def setUp(self) -> None:
        _private_persistence(self)
        self.server = AgentServer()
        self.task_id = "s309-task-row-id"

    def _install_state(self, *, active: bool, thread_alive: bool) -> None:
        with self.server._state_lock:
            state = agent_state.AgentState(
                self.task_id,
                chat_id="s309-chat",
                tab_id="s309-sub-tab",
                parent_task_id="s309-parent-id",
                is_task_active=active,
            )
            if thread_alive:
                state.task_thread = _start_held_worker(self, threading.Event())
            agent_state.register(state)

    def test_active_state_is_not_done(self) -> None:
        """Startup gap: registry entry active, no thread installed yet."""
        self._install_state(active=True, thread_alive=False)
        self.assertFalse(
            _subagent_is_done(self.task_id),
            "a live registered state owning the task id means the "
            "sub-agent is still running",
        )

    def test_alive_thread_without_active_flag_is_not_done(self) -> None:
        self._install_state(active=False, thread_alive=True)
        self.assertFalse(
            _subagent_is_done(self.task_id),
            "an alive worker thread owning the task id means the "
            "sub-agent is still running",
        )

    def test_reattach_and_done_never_contradict(self) -> None:
        """The exact audit contradiction: reattached AND reported done."""
        self._install_state(active=True, thread_alive=False)
        reattached = self.server._attach_viewer_to_running_chat(
            "s309-chat",
            "s309-viewer-tab",
            task_id=self.task_id,
            is_subagent=True,
        )[0] is not None
        self.assertTrue(reattached)
        self.assertFalse(
            _subagent_is_done(self.task_id),
            "replay must not reattach a task as running while "
            "simultaneously telling its tab that the sub-agent is over",
        )

    def test_unknown_task_is_done(self) -> None:
        self.assertTrue(_subagent_is_done("s309-no-such-task"))
        self.assertTrue(_subagent_is_done(""))
        self.assertTrue(_subagent_is_done(None))


class TestFollowupSinglePersistence(unittest.TestCase):
    """S3-08: the follow-up suggestion must persist exactly once.

    The suggestion now comes from the agent's own
    ``finish(suggested_next_task=...)`` and ``_run_task`` emits it
    synchronously — BEFORE ``cleanup_task`` — while the run's agent is
    still resolvable through the registry with a live
    ``_last_task_id`` (the very condition under which a plain
    ``broadcast`` auto-persists).  This control shows, against a real
    ``JsonPrinter``, a real ``ChatSorcarAgent`` in the task-keyed
    registry and a real SQLite DB, that a plain ``broadcast`` plus the
    runner's explicit append double-persists (the defect mechanism).
    The runner's own completion path (one persisted row, one
    ``tabId``-stamped copy per watching tab) is driven end to end by
    ``test_suggested_next_task_e2e.py``.
    """

    def setUp(self) -> None:
        _private_persistence(self)
        self.server = AgentServer()
        self.printer = self.server.printer
        task_id, _chat_id = th._add_task("s308 follow-up persistence task")
        self.task_id = str(task_id)
        self.agent = ChatSorcarAgent("s308-agent")
        with self.agent._task_id_lock:
            self.agent._last_task_id = task_id
        state = agent_state.AgentState(
            self.task_id,
            agent=cast(Any, self.agent),
            is_task_active=True,
        )
        agent_state.register(state)
        self.printer.subscribe_tab(self.task_id, "s308-launch-tab")
        self.addCleanup(self.printer.cleanup_task, self.task_id, subscriber_linger_seconds=0)

    def _event(self, text: str) -> dict[str, object]:
        return {"type": "followup_suggestion", "text": text}

    def test_plain_broadcast_double_persists(self) -> None:
        self.printer._thread_local.task_id = self.task_id
        try:
            event = self._event("plain broadcast follow-up")
            self.printer.broadcast(dict(event))
            th._append_chat_event(dict(event), task_id=self.task_id)
        finally:
            self.printer._thread_local.task_id = ""
        self.assertEqual(
            _count_followup_rows(self.task_id),
            2,
            "with the agent registered and its _last_task_id live, a "
            "plain broadcast + explicit append double-persists — the "
            "defect mechanism the transient broadcast avoids",
        )


class _HeldModel:
    """A stand-in model's responder: note a run's request, wait for :attr:`release`, end the run.

    The run's real loop waits in its model call meanwhile, inside the
    FULL production ``_run_task``/``_run_task_inner`` lifecycle;
    ``expired`` is set when the wait ended after 60 s without a release.
    """

    def __init__(self) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()
        self.expired = False

    def __call__(self, request: dict[str, Any]) -> dict[str, Any]:
        """Answer *request* with ``finish``: a run's own once released."""
        if "finish" in tool_names(request):
            self.entered.set()
            self.expired = not self.release.wait(60)
        return finish_response()


def _db_opened_at(
    thread: threading.Thread, path: Path, seen: threading.Event, _frame_locals: dict[str, Any],
) -> bool:
    """Pause matcher at ``_get_db``: note *thread* opening the DB while it is *path*; never hold."""
    if threading.current_thread() is thread and th._DB_PATH == path:
        seen.set()
    return False


class TestCleanupExceptionSafety(unittest.TestCase):
    """S3-07: mandatory cleanup must survive a persistence crash.

    Drives a real task through ``_run_task``, then makes the
    persistence layer genuinely unusable (the DB path becomes a
    directory, so ``_get_db`` raises a real ``sqlite3.OperationalError``)
    before the end-of-task cleanup runs.  The state must still shed its
    activity flags and the printer its per-task recording.
    """

    def setUp(self) -> None:
        self.tmpdir = _private_persistence(self)
        init_repo(self.tmpdir)
        self.server = AgentServer()
        self.blocker = _HeldModel()
        self.standin = StandInModelServer(self.blocker)
        self.addCleanup(self.standin.stop)
        self.addCleanup(self.blocker.release.set)
        self.tab_id = "s307-tab"

    def test_state_sheds_activity_when_persistence_crashes(self) -> None:
        # Registered before the run starts, so they run before the set-up's
        # cleanups stop the model and restore the DB: release the run, then
        # join its worker (bounded, asserted) even when it never got admitted.
        self.addCleanup(join_run_workers, set(threading.enumerate()))
        self.addCleanup(self.blocker.release.set)
        self.server._handle_command({
            "type": "run",
            "prompt": "task whose cleanup persistence crashes",
            "model": STANDIN_MODEL,
            "modelConfig": self.standin.model_config,
            "classifyTasks": False,
            "workDir": self.tmpdir,
            "tabId": self.tab_id,
        })
        self.assertTrue(
            self.blocker.entered.wait(timeout=30),
            "the agent run never started",
        )
        with self.server._state_lock:
            state = agent_state.find_by_tab(self.tab_id)
        assert state is not None
        worker = state.task_thread
        assert worker is not None

        rows = th._load_history(limit=1)
        self.assertTrue(rows, "the task row must exist while running")
        history_task_id = str(rows[0]["id"])

        # Sabotage the DB while the agent is still "running": stop the
        # event writer and close the connection (see ``restore_persistence`` for
        # why the writer must be stopped first), then turn the DB path
        # into a directory so every subsequent persistence call raises
        # for real.
        close_db()
        bad = Path(self.tmpdir) / "db-as-directory"
        bad.mkdir()
        th._DB_PATH = bad

        crashed = threading.Event()
        with Pause(th._get_db.__code__, partial(_db_opened_at, worker, bad, crashed)):
            self.blocker.release.set()
            worker.join(timeout=30)
        self.assertFalse(worker.is_alive(), "the task thread never finished")
        self.assertFalse(self.blocker.expired, "the run was released by its fail-safe")
        self.assertTrue(
            crashed.is_set(),
            "the task's cleanup never reached the database at the broken path",
        )

        self.assertFalse(
            state.is_task_active,
            "the state must not stay flagged active after cleanup crashed",
        )
        with self.server.printer._lock:
            self.assertNotIn(
                history_task_id,
                self.server.printer._recordings,
                "no per-task recording may outlive the crashed cleanup",
            )


class TestSubscriberLingerPrune(unittest.TestCase):
    """S3-14 (verification): finished tasks must not leak subscribers."""

    def test_subscribers_are_pruned_after_linger(self) -> None:
        server = AgentServer()
        printer = server.printer
        printer.subscribe_tab("s314-task", "s314-tab")
        with printer._lock:
            self.assertIn("s314-task", printer._subscribers)
        printer.cleanup_task("s314-task", subscriber_linger_seconds=0.05)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            # Pruning may be lazy (swept on the next subscriber-map
            # operation), so keep exercising the map like a long-lived
            # tab running follow-on tasks would.
            printer.subscribe_tab("s314-other-task", "s314-tab")
            printer.cleanup_task(
                "s314-other-task", subscriber_linger_seconds=0,
            )
            with printer._lock:
                if "s314-task" not in printer._subscribers:
                    return
            time.sleep(0.02)
        self.fail(
            "the finished task's subscriber set was never pruned — "
            "long-lived tabs would leak one entry per completed task",
        )


if __name__ == "__main__":
    unittest.main()
