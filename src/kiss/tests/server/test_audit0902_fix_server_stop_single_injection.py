# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E: the Stop watchdog never re-interrupts an already-acknowledged stop.

``_force_stop_thread`` injects ``KeyboardInterrupt`` into the worker
one second after Stop and, when the thread is still alive five
seconds later, injects AGAIN.  "Still alive" does not mean "the first
interrupt was swallowed": the worker may be executing the legitimate
cancellation cleanup of the first one — persisting the stopped row
(SQLite ``busy_timeout`` allows a 30 s wait for a write lock),
presenting the worktree, broadcasting the end event.  The second
interrupt then lands inside that cleanup, the runner logs "Cleanup
interrupted" and the row's metrics, the end event and the
post-task refresh are skipped.

The fix records the acknowledgement on the :class:`AgentState`
(``stop_acknowledged``) at the moment the first interrupt is turned
into the stopped result; the watchdog's ownership predicate treats an
acknowledged stop as "nothing left to interrupt".

The test drives the REAL ``_run_task`` worker, the REAL stop watchdog,
the REAL SQLite persistence and a REAL second SQLite connection that
holds the write lock (``BEGIN IMMEDIATE``) from before the first
injection until the watchdog has returned, i.e. past its retry's
ownership check.  The only substitution is the agent's LLM loop
(``agent.run``), which is external to the code under test and must
block like an agent wedged in a model call until interrupted (or until
the test's own abort event ends it on a failed test).
"""

from __future__ import annotations

import functools
import os
import queue
import shutil
import sqlite3
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, cast
from unittest import TestCase

from kiss.agents.sorcar import persistence as _persistence
from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.server import agent_state
from kiss.server.agent_state import AgentState
from kiss.server.task_runner import _state_owns_thread
from kiss.tests.conftest import wait_for
from kiss.tests.server.conftest import StopWatchdogProbe, stop_task


def _make_remote_server(tmp: Path) -> Any:
    os.environ.setdefault("KISS_WORKDIR", "/tmp")
    from kiss.server.web_server import RemoteAccessServer

    return RemoteAccessServer(
        use_tunnel=False,
        url_file=str(tmp / "url.json"),
        local_endpoint_file=str(tmp / "sorcar-local.json"),
    )


def _acknowledged(state: AgentState) -> bool:
    with agent_state.STATE_LOCK:
        return state.stop_acknowledged


def _persisted(task_id: str) -> tuple[dict[str, Any], list[str]]:
    _persistence._flush_chat_events()
    db = _persistence._get_db()
    row = db.execute(
        "SELECT result, tokens, steps FROM task_history WHERE id = ?",
        (task_id,),
    ).fetchone()
    assert row is not None
    loaded = _persistence._load_chat_events_by_task_id(task_id)
    events = cast(list[dict[str, Any]], loaded["events"]) if loaded else []
    return dict(row), [str(e.get("type")) for e in events]


class TestStopInjectsOnce(TestCase):
    """One acknowledged interrupt; cleanup blocked past 5 s completes intact."""

    def setUp(self) -> None:
        agent_state.agent_states.clear()
        self.addCleanup(agent_state.agent_states.clear)
        self.tmp = Path(tempfile.mkdtemp(prefix="kiss-stop-once-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.work_dir = str(self.tmp / "wd")
        os.mkdir(self.work_dir)
        # Ends the workers' blocking loops when a test fails before the
        # watchdog stopped them; independent of the production stop_event.
        self.abort = threading.Event()

    def _end_worker(self, worker: threading.Thread) -> None:
        self.abort.set()
        worker.join(timeout=30)
        if worker.is_alive():
            raise AssertionError(f"worker {worker.name} still alive after 30s")

    def _start_worker(
        self, agent_server: Any, agent: ChatSorcarAgent, tab_id: str,
    ) -> tuple[threading.Thread, AgentState]:
        """Start a real ``_run_task`` worker for *agent*; the cleanup ends and joins it."""
        state = AgentState(
            f"pre-{tab_id}",
            agent=agent,
            tab_id=tab_id,
            server_owned=True,
            stop_event=threading.Event(),
        )
        state.user_answer_queue = queue.Queue()
        agent_state.register(state)
        worker = threading.Thread(
            target=agent_server._run_task,
            args=({
                "type": "run",
                "prompt": tab_id,
                "tabId": tab_id,
                "workDir": self.work_dir,
                "isParallel": False,
                "useWorktree": False,
                "autoCommit": False,
                "_state_key": state.task_id,
            },),
            daemon=True,
        )
        state.task_thread = worker
        worker.start()
        self.addCleanup(self._end_worker, worker)
        return worker, state

    def _start_blocked_worker(
        self, agent_server: Any, tab_id: str,
    ) -> tuple[threading.Thread, AgentState, str]:
        """Start a real ``_run_task`` worker blocked inside ``agent.run``."""
        agent = ChatSorcarAgent("Sorcar")
        captured: dict[str, str] = {}
        entered = threading.Event()
        abort = self.abort

        def blocked_run(**kwargs: Any) -> None:
            agent.total_tokens_used = 123
            agent.budget_used = 0.01
            agent.step_count = 3
            agent._chat_id = agent._chat_id or f"stop-once-chat-{tab_id}"
            task_id, _ = _persistence._add_task(
                kwargs.get("prompt_template", ""),
                chat_id=agent._chat_id,
                extra={
                    "model": kwargs.get("model_name", ""),
                    "work_dir": kwargs.get("work_dir", ""),
                    "version": "test",
                    "is_parallel": False,
                    "is_worktree": False,
                },
            )
            agent._last_task_id = task_id
            captured["id"] = task_id
            entered.set()
            deadline = time.monotonic() + 60.0
            # Non-cooperative: ignores stop_event, ends on an interrupt.
            while not abort.wait(0.05) and time.monotonic() < deadline:
                pass

        agent.run = blocked_run  # type: ignore[method-assign, assignment]
        worker, state = self._start_worker(agent_server, agent, tab_id)
        assert entered.wait(timeout=10), "worker never entered agent.run"
        assert wait_for(lambda: state.is_task_active, timeout=10)
        return worker, state, captured["id"]

    def test_slow_cleanup_is_not_reinterrupted(self) -> None:
        remote = _make_remote_server(self.tmp)
        agent_server = remote._agent_server
        worker, state, task_id = self._start_blocked_worker(agent_server, "stop-once-1")
        # Make sure the runner's connection exists before the lock is
        # taken, so the row update below waits on the busy handler
        # instead of failing to open the database.
        _persistence._get_db()

        locker = sqlite3.connect(str(_persistence._DB_PATH), timeout=30)
        locker.execute("BEGIN IMMEDIATE")
        try:
            with (
                self.assertLogs("kiss.server.task_runner", level="DEBUG") as logs,
                StopWatchdogProbe(worker) as watchdog,
            ):
                stop_task(agent_server, "stop-once-1")
                # The first interrupt is handled and the stop acknowledged
                # while the worker's cleanup waits on the held lock.
                self.assertTrue(
                    wait_for(functools.partial(_acknowledged, state), timeout=15),
                    "the runner must record that the stop was acknowledged",
                )
                self.assertTrue(worker.is_alive(), "cleanup finished too early")
                with agent_state.STATE_LOCK:
                    watchdog_would_inject = _state_owns_thread(state, worker)
                # Hold the cleanup until the watchdog has made its retry's
                # ownership check and returned.
                self.assertTrue(watchdog.join(30), "the watchdog never returned")
                self.assertTrue(worker.is_alive(), "cleanup finished with the lock held")
                locker.execute("ROLLBACK")
                worker.join(timeout=30)
                self.assertFalse(worker.is_alive(), "worker never finished")
        finally:
            locker.close()

        messages = "\n".join(logs.output)
        self.assertNotIn(
            "Cleanup interrupted", messages,
            "BUG: the watchdog re-injected KeyboardInterrupt into the "
            "cleanup of an already-acknowledged stop",
        )
        self.assertIn("Task lifecycle complete", messages)
        row, types = _persisted(task_id)
        self.assertEqual(row["result"], "Task stopped by user")
        self.assertEqual((row["tokens"], row["steps"]), (123, 3))
        self.assertIn("task_stopped", types)
        self.assertFalse(
            watchdog_would_inject,
            "an acknowledged stop leaves nothing to interrupt",
        )
        self.assertFalse(state.stop_acknowledged, "flag is per run and reset")

    def test_unacknowledged_stop_is_retried(self) -> None:
        """An interrupt that never reaches the runner IS retried.

        A worker that swallows the first ``KeyboardInterrupt`` (here:
        a bare ``except BaseException`` inside the model loop) has
        not acknowledged anything, so the watchdog's second injection
        must still happen and the run must end as stopped.
        """
        remote = _make_remote_server(self.tmp)
        agent_server = remote._agent_server
        agent = ChatSorcarAgent("Sorcar")
        entered = threading.Event()
        swallowed = threading.Event()
        observed: dict[str, bool] = {}
        abort = self.abort

        def swallowing_run(**kwargs: Any) -> None:
            agent._chat_id = agent._chat_id or "stop-swallow-chat"
            task_id, _ = _persistence._add_task(
                kwargs.get("prompt_template", ""), chat_id=agent._chat_id,
                extra={"model": "", "work_dir": self.work_dir, "version": "test",
                       "is_parallel": False, "is_worktree": False},
            )
            agent._last_task_id = task_id
            entered.set()
            try:
                while not abort.wait(0.05):
                    pass
            except BaseException:
                # Sampled before signalling: the retry may land any time after.
                with agent_state.STATE_LOCK:
                    observed["acknowledged"] = state.stop_acknowledged
                    observed["owns"] = _state_owns_thread(state, threading.current_thread())
                swallowed.set()
            deadline = time.monotonic() + 60.0
            while not abort.wait(0.05) and time.monotonic() < deadline:
                pass

        agent.run = swallowing_run  # type: ignore[method-assign, assignment]
        worker, state = self._start_worker(agent_server, agent, "stop-swallow")
        self.assertTrue(entered.wait(timeout=10))
        stop_task(agent_server, "stop-swallow")
        self.assertTrue(swallowed.wait(timeout=10), "first injection not delivered")
        self.assertEqual(observed, {"acknowledged": False, "owns": True})
        worker.join(timeout=30)
        self.assertFalse(worker.is_alive(), "second injection never came")
        self.assertIsNotNone(agent._last_task_id)
        row, types = _persisted(str(agent._last_task_id))
        self.assertEqual(row["result"], "Task stopped by user")
        self.assertIn("task_stopped", types)
