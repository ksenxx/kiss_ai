# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A Stop landing BETWEEN subtasks is acknowledged and labelled stopped.

Concurrency audit 2026 (C1): ``_run_task_inner``'s outer
``except BaseException`` gated its cancellation handling on
``result_summary == "Agent Failed Abruptly"``.  When a stop-injected
``KeyboardInterrupt`` landed AFTER a subtask's ``agent.run`` returned
(in the between-subtask bookkeeping — draining follow-ups, persisting
the intermediate row, where SQLite's busy timeout alone allows a 30 s
wait) the summary already carried the finished subtask's SUCCESS text,
so the handler took the else branch: ``_cancel_outcome`` was never
called, therefore

* ``stop_acknowledged`` stayed False and the Stop watchdog re-injected
  a second ``KeyboardInterrupt`` into the end-of-run cleanup
  ("Cleanup interrupted") — the exact failure mode the flag exists to
  prevent;
* the stopped run was persisted with the success summary and a
  ``task_done`` end event, so ``task_failed`` stayed False and
  ``effective_auto_commit`` stayed True: a run the user stopped was
  auto-merged as a completed success.

The test drives the REAL ``_run_task`` worker, the REAL stop watchdog
and the REAL SQLite persistence.  A two-``<task>`` prompt puts the run
into the between-subtask window; a second SQLite connection holds the
write lock (``BEGIN IMMEDIATE``) so the intermediate
``_persist_subtask_row`` genuinely blocks there while the stop is
requested and the watchdog's first interrupt is injected (it fires the
moment the blocked write returns).  The only substitution is the
agent's LLM loop (``agent.run``), which is external to the code under
test (the technique of
``test_audit0902_fix_server_stop_single_injection.py``).
"""

from __future__ import annotations

import os
import queue
import sqlite3
import sys
import tempfile
import threading
import time
from typing import Any, cast
from unittest import TestCase

from kiss.agents.sorcar import persistence as _persistence
from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.sorcar_agent import _notify_subagent_done
from kiss.core import tool_interrupt
from kiss.server import agent_state
from kiss.server.agent_state import AgentState
from kiss.server.task_runner import _TaskRunnerMixin

_LOCK_RELEASED_AT = 2.5  # after the watchdog's 1 s injection, before its 5 s retry


def _make_remote_server() -> Any:
    os.environ.setdefault("KISS_WORKDIR", "/tmp")
    from kiss.server.web_server import RemoteAccessServer

    tmp = tempfile.mkdtemp(prefix="kiss-conc2026-between-")
    return RemoteAccessServer(
        use_tunnel=False,
        url_file=os.path.join(tmp, "url.json"),
        local_endpoint_file=os.path.join(tmp, "sorcar-local.json"),
    )


def _persisted(task_id: str) -> tuple[dict[str, Any], list[str]]:
    _persistence._flush_chat_events()
    db = _persistence._get_db()
    row = db.execute(
        "SELECT result, tokens, cost, steps FROM task_history WHERE id = ?",
        (task_id,),
    ).fetchone()
    assert row is not None
    loaded = _persistence._load_chat_events_by_task_id(task_id)
    events = cast(list[dict[str, Any]], loaded["events"]) if loaded else []
    return dict(row), [str(e.get("type")) for e in events]


def _stop_held(worker: threading.Thread) -> bool:
    """Whether the watchdog's Stop waits for the step *worker* is in (a call without injection)."""
    held = tool_interrupt._HELD.get(cast(int, worker.ident))
    return held is not None and held[0] is not None


class _Park:
    """A profile hook that parks the worker at *event* of *code* until released.

    It replaces no code, and its wait polls, so the Stop watchdog's
    asynchronous interrupt is raised right there.
    """

    def __init__(self, code: Any, event: str) -> None:
        self.code = code
        self.event = event
        self.parked = threading.Event()
        self.release = threading.Event()

    def __call__(self, frame: Any, event: str, arg: Any) -> None:
        if event == self.event and frame.f_code is self.code:
            sys.setprofile(None)
            self.parked.set()
            deadline = time.monotonic() + 30
            while not self.release.wait(0.05) and time.monotonic() < deadline:
                pass


class _Run:
    """A ``_run_task`` worker whose LLM loop only allocates each block's row.

    The first block ends when the test says so and then installs
    *park* on the worker.
    """

    def __init__(self, tab_id: str, prompt: str, park: _Park, work_dir: str, **cmd: Any) -> None:
        self.daemon = _make_remote_server()._agent_server
        self.agent = ChatSorcarAgent("Sorcar")
        self.state = AgentState(
            f"pre-{tab_id}",
            agent=self.agent,
            tab_id=tab_id,
            server_owned=True,
            stop_event=threading.Event(),
        )
        self.state.user_answer_queue = queue.Queue()
        agent_state.register(self.state)
        self.park = park
        self.rows: list[str] = []
        self.events: list[dict[str, Any]] = []
        self.first_block_running = threading.Event()
        self.finish_first_block = threading.Event()
        self.broadcast = self.daemon.printer.broadcast
        self.daemon.printer.broadcast = self._capture  # type: ignore[method-assign]
        self.agent.run = self._block  # type: ignore[method-assign, assignment]
        self.worker = threading.Thread(
            target=self.daemon._run_task,
            args=(
                {
                    "type": "run",
                    "prompt": prompt,
                    "tabId": tab_id,
                    "workDir": work_dir,
                    "isParallel": False,
                    "useWorktree": False,
                    "autoCommit": False,
                    "_state_key": self.state.task_id,
                    **cmd,
                },
            ),
            daemon=True,
        )
        self.state.task_thread = self.worker
        self.worker.start()

    def _capture(self, event: dict[str, Any]) -> None:
        self.events.append(dict(event))
        self.broadcast(event)

    def _block(self, **kwargs: Any) -> str:
        agent = self.agent
        agent.total_tokens_used = 7
        agent.budget_used = 0.001
        agent.step_count = 1
        agent._chat_id = agent._chat_id or f"between-chat-{self.state.tab_id}"
        row, _ = _persistence._add_task(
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
        agent._last_task_id = row
        self.rows.append(row)
        if len(self.rows) == 1:
            self.first_block_running.set()
            assert self.finish_first_block.wait(30), "test never released block one"
            sys.setprofile(self.park)
        return f"summary: block {len(self.rows)} done\nsuccess: true"

    def terminal_events(self) -> list[tuple[Any, ...]]:
        """The results and end events broadcast so far, as the launcher tab got them."""
        return [
            (e["type"], e.get("tabId"), e.get("taskId"), e.get("text"))
            for e in list(self.events)
            if e["type"] in ("result", "task_stopped", "task_done")
        ]


_BLOCK_ONE_DONE = (
    {"result": "block 1 done", "tokens": 7, "cost": 0.001, "steps": 1},
    ["task_done"],
)


class TestStopBetweenSubtasks(TestCase):
    """The between-subtask window acknowledges the stop like any other."""

    def setUp(self) -> None:
        agent_state.agent_states.clear()
        self.work_dir = tempfile.mkdtemp(prefix="kiss-conc2026-between-wd-")

    def tearDown(self) -> None:
        agent_state.agent_states.clear()

    def test_stop_in_between_subtask_bookkeeping_is_acknowledged(self) -> None:
        remote = _make_remote_server()
        daemon = remote._agent_server
        tab_id = "between-subtasks-1"
        agent = ChatSorcarAgent("Sorcar")
        state = AgentState(
            f"pre-{tab_id}",
            agent=agent,
            tab_id=tab_id,
            server_owned=True,
            stop_event=threading.Event(),
        )
        state.user_answer_queue = queue.Queue()
        agent_state.register(state)
        captured: dict[str, str] = {}
        added = threading.Event()
        proceed = threading.Event()
        run_calls: list[str] = []

        def fake_run(**kwargs: Any) -> str:
            run_calls.append(kwargs.get("prompt_template", ""))
            if len(run_calls) > 1:
                # The second subtask must never start on a stopped run.
                return "summary: subtask two done\nsuccess: true"
            agent.total_tokens_used = 7
            agent.budget_used = 0.001
            agent.step_count = 1
            agent._chat_id = agent._chat_id or f"between-chat-{tab_id}"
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
            added.set()
            # Return only once the test holds the SQLite write lock, so
            # the between-subtask ``_persist_subtask_row`` blocks on it.
            assert proceed.wait(timeout=30), "test never released subtask one"
            return "summary: subtask one done\nsuccess: true"

        agent.run = fake_run  # type: ignore[method-assign, assignment]
        worker = threading.Thread(
            target=daemon._run_task,
            args=(
                {
                    "type": "run",
                    "prompt": "<task>first part</task><task>second part</task>",
                    "tabId": tab_id,
                    "workDir": self.work_dir,
                    "isParallel": False,
                    "useWorktree": False,
                    "autoCommit": False,
                    "_state_key": state.task_id,
                },
            ),
            daemon=True,
        )
        state.task_thread = worker
        worker.start()
        self.assertTrue(added.wait(timeout=15), "subtask one never started")
        # Make sure the runner's own connection exists before the lock
        # is taken, so its writes wait on the busy handler instead of
        # failing to open the database.
        _persistence._get_db()
        locker = sqlite3.connect(str(_persistence._DB_PATH), timeout=30)
        locker.execute("BEGIN IMMEDIATE")
        try:
            with self.assertLogs("kiss.server.task_runner", level="DEBUG") as logs:
                proceed.set()
                # Give the worker time to finish subtask one and block
                # inside the intermediate persist on the held lock.
                time.sleep(0.4)
                t0 = time.monotonic()
                daemon._stop_task(tab_id)
                # Watchdog injects the first KeyboardInterrupt at
                # t0 + 1 s; it pends inside the blocked C-level SQLite
                # wait and fires between the subtasks once the lock is
                # released below.
                time.sleep(max(0.0, _LOCK_RELEASED_AT - (time.monotonic() - t0)))
                locker.execute("ROLLBACK")
                worker.join(timeout=30)
                self.assertFalse(worker.is_alive(), "worker never finished")
        finally:
            locker.close()

        messages = "\n".join(logs.output)
        self.assertNotIn(
            "Cleanup interrupted",
            messages,
            "BUG: the unacknowledged stop let the watchdog re-inject into the end-of-run cleanup",
        )
        self.assertIn("Task lifecycle complete", messages)
        self.assertEqual(
            len(run_calls),
            1,
            "the second subtask of a stopped run must never start",
        )
        row, types = _persisted(captured["id"])
        self.assertEqual(
            row["result"],
            "Task stopped by user",
            "BUG: a run stopped between subtasks was persisted with the "
            "finished subtask's success summary",
        )
        self.assertIn(
            "task_stopped",
            types,
            "BUG: the stopped run kept its task_done end event, so "
            "task_failed/auto-commit treated it as a success",
        )
        self.assertFalse(state.stop_acknowledged, "flag is per run and reset")
        self.assertIsNone(state.task_thread)

    def test_stop_after_intermediate_row_persisted_leaves_it_complete(self) -> None:
        """A Stop before the next subtask allocates its row keeps the finished one.

        Audit V6 (F1): after the intermediate ``_persist_subtask_row``
        the loop kept ``task_history_id`` on the finished row, so a
        stop landing in the next subtask's pre-``agent.run`` bookkeeping
        (its ``_zero_usage_counters``, before the per-subtask ``try``
        whose ``finally`` would have re-resolved the id) made the outer
        handler re-persist that completed row as ``Task stopped by
        user`` with the zeroed tokens, cost and steps.  The worker is
        parked in the agent's second ``reset_usage`` (polling, so the
        watchdog's asynchronous interrupt fires right there) while the
        real Stop is requested.
        """
        remote = _make_remote_server()
        daemon = remote._agent_server
        tab_id = "between-subtasks-2"
        agent = ChatSorcarAgent("Sorcar")
        state = AgentState(
            f"pre-{tab_id}",
            agent=agent,
            tab_id=tab_id,
            server_owned=True,
            stop_event=threading.Event(),
        )
        state.user_answer_queue = queue.Queue()
        agent_state.register(state)
        events: list[dict[str, Any]] = []
        events_lock = threading.Lock()
        orig_broadcast = daemon.printer.broadcast

        def capture(event: dict[str, Any]) -> None:
            with events_lock:
                events.append(dict(event))
            orig_broadcast(event)

        daemon.printer.broadcast = capture  # type: ignore[method-assign]
        captured: dict[str, str] = {}
        parked = threading.Event()
        release = threading.Event()
        run_calls: list[str] = []
        real_reset_usage = agent.reset_usage

        def fake_run(**kwargs: Any) -> str:
            run_calls.append(kwargs.get("prompt_template", ""))
            if len(run_calls) > 1:
                return "summary: subtask two done\nsuccess: true"
            agent.total_tokens_used = 7
            agent.budget_used = 0.001
            agent.step_count = 1
            agent._chat_id = agent._chat_id or f"between-chat-{tab_id}"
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
            return "summary: subtask one done\nsuccess: true"

        def parking_reset_usage() -> None:
            real_reset_usage()
            if captured and not parked.is_set():
                # The next subtask's reset, after subtask one's row was
                # persisted: hold the worker here until the stop lands.
                parked.set()
                deadline = time.monotonic() + 30
                while not release.is_set() and time.monotonic() < deadline:
                    release.wait(0.05)

        agent.run = fake_run  # type: ignore[method-assign, assignment]
        agent.reset_usage = parking_reset_usage  # type: ignore[method-assign]
        worker = threading.Thread(
            target=daemon._run_task,
            args=(
                {
                    "type": "run",
                    "prompt": "<task>first part</task><task>second part</task>",
                    "tabId": tab_id,
                    "workDir": self.work_dir,
                    "isParallel": False,
                    "useWorktree": False,
                    "autoCommit": False,
                    "_state_key": state.task_id,
                },
            ),
            daemon=True,
        )
        state.task_thread = worker
        with self.assertLogs("kiss.server.task_runner", level="DEBUG") as logs:
            worker.start()
            self.assertTrue(parked.wait(timeout=15), "second subtask's reset never ran")
            before = _persisted(captured["id"])
            try:
                daemon._stop_task(tab_id)
                worker.join(timeout=30)
            finally:
                release.set()
            self.assertFalse(worker.is_alive(), "worker never finished")

        messages = "\n".join(logs.output)
        self.assertNotIn("Cleanup interrupted", messages)
        self.assertIn("Task lifecycle complete", messages)
        self.assertEqual(len(run_calls), 1, "the second subtask of a stopped run never starts")
        self.assertEqual(
            before,
            (
                {"result": "subtask one done", "tokens": 7, "cost": 0.001, "steps": 1},
                [
                    "task_done",
                ],
            ),
        )
        self.assertEqual(
            _persisted(captured["id"]),
            before,
            "BUG: the stop rewrote the completed, already persisted row",
        )
        with events_lock:
            terminal = [
                (e["type"], e.get("tabId"), e.get("taskId"), e.get("text"))
                for e in events
                if e["type"] in ("result", "task_stopped", "task_done")
            ]
        self.assertEqual(
            terminal,
            [
                ("result", tab_id, None, "Task stopped by user"),
                ("task_stopped", tab_id, None, None),
            ],
            "the launcher tab gets the stopped result and end event, unaddressed by row",
        )
        self.assertFalse(state.stop_acknowledged, "flag is per run and reset")
        self.assertIsNone(state.task_thread)

    def test_cooperative_stop_between_blocks_starts_no_next_block(self) -> None:
        """A Stop the run sees once a block's row is saved ends the run there.

        Audit V8-7: the worker is parked as ``_persist_subtask_row``
        returns for the first block and released as soon as the real
        ``stop`` command is accepted, long before the watchdog's first
        injection.  The loop had no stop check at its boundary, so the
        next block started: it allocated its row and announced itself
        before its first model call noticed the stop.  The next block
        is one of the prompt's, then a ``<task>`` follow-up queued
        while the first one ran.
        """
        for queued in (False, True):
            with self.subTest(queued=queued):
                tab_id = f"between-subtasks-coop-{int(queued)}"
                park = _Park(_TaskRunnerMixin._persist_subtask_row.__code__, "return")
                second = "<task>second part</task>"
                run = _Run(
                    tab_id, "<task>first part</task>" + ("" if queued else second), park,
                    self.work_dir,
                )
                self.assertTrue(run.first_block_running.wait(15), "block one never started")
                if queued:
                    run.daemon._cmd_append_user_message({"tabId": tab_id, "prompt": second})
                    self.assertEqual(run.state.queued_followup_tasks, ["second part"])
                run.finish_first_block.set()
                self.assertTrue(park.parked.wait(15), "block one's row was never saved")
                before = _persisted(run.rows[0])
                run.daemon._cmd_stop({"type": "stop", "tabId": tab_id})
                park.release.set()
                run.worker.join(timeout=30)
                self.assertFalse(run.worker.is_alive(), "worker never finished")

                self.assertEqual(len(run.rows), 1, "the next block of a stopped run started")
                self.assertEqual(before, _BLOCK_ONE_DONE)
                self.assertEqual(_persisted(run.rows[0]), before)
                self.assertEqual(
                    run.terminal_events(),
                    [
                        ("result", tab_id, None, "Task stopped by user"),
                        ("task_stopped", tab_id, None, None),
                    ],
                )
                self.assertEqual(run.state.queued_followup_tasks, [])

    def test_stop_in_a_subagents_intermediate_done_signal_keeps_its_row(self) -> None:
        """A Stop injected into a sub-agent's intermediate ``subagentDone`` keeps that row.

        Audit V8-6: the worker is parked in ``_notify_subagent_done``
        for the first block's row, which is saved and re-keyed off by
        then, and the real watchdog injects the Stop of the dispatch's
        own tab there.  The loop kept the row in ``task_history_id``
        until the signal had returned, so the run's stop was persisted
        onto the finished row.  Parked as the signal returns it is out
        already, and the end of the run sent it a second time.  The
        signal and the note that it went out are one step the Stop
        waits for, wherever in it the worker is: the row's tab under
        the parent is told once, as for a block of a run nobody stops.
        """
        for gate in ("call", "return"):
            with self.subTest(gate=gate):
                parent_row, _ = _persistence._add_task("parent task")
                tab_id = f"api-between-subtasks-sub-{gate}"
                park = _Park(_notify_subagent_done.__code__, gate)
                run = _Run(
                    tab_id, "<task>first part</task><task>second part</task>", park,
                    self.work_dir, parentTaskId=parent_row, parentTabId="parent-tab",
                )
                run.finish_first_block.set()
                self.assertTrue(park.parked.wait(15), "block one's subagentDone was never sent")
                before = _persisted(run.rows[0])
                try:
                    run.daemon._cmd_stop({"type": "stop", "tabId": tab_id})
                    deadline = time.monotonic() + 30
                    while (
                        run.worker.is_alive()
                        and not _stop_held(run.worker)
                        and time.monotonic() < deadline
                    ):
                        time.sleep(0.02)
                finally:
                    park.release.set()
                run.worker.join(timeout=30)
                self.assertFalse(run.worker.is_alive(), "worker never finished")

                self.assertEqual(len(run.rows), 1, "the next block of a stopped run started")
                self.assertEqual(before, _BLOCK_ONE_DONE)
                self.assertEqual(
                    _persisted(run.rows[0]), before, "the stop rewrote the finished row",
                )
                self.assertEqual(
                    [
                        (e["tab_id"], e["task_id"])
                        for e in run.events
                        if e["type"] == "subagentDone"
                    ],
                    [(f"parent-tab__sub_{run.rows[0]}", run.rows[0])],
                )
                self.assertEqual(
                    run.terminal_events(),
                    [
                        ("result", tab_id, None, "Task stopped by user"),
                        ("task_stopped", tab_id, None, None),
                    ],
                )


if __name__ == "__main__":
    import unittest

    unittest.main()
