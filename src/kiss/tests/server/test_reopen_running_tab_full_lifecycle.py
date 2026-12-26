# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Full-lifecycle integration test reproducing the close+reopen bug.

The bug under repair: when a Sorcar tab that STARTED a task is closed
while the task is running and then re-opened while the task is still
running, user input typed into the chat textbox is ignored — during
the task AND after it finishes (so the user cannot start a follow-up
task in the same tab).  A tab where a task started must behave
identically to a tab that loads the task: typed input must always
reach the daemon and trigger an injection (during running) or a new
``run`` (after finish).

Approach: drive the REAL :class:`AgentServer` with a stubbed
``_run_task_inner`` that blocks on a release event so the test holds
the lifecycle in each phase deterministically.  No mocks of routing /
state machinery.  Then verify EVERY layer the bug touches:

* ``resumeSession`` for the re-opened tab broadcasts
  ``status running:true`` and routes through ``_attach_viewer_to_running_chat``.
* ``appendUserMessage`` during the task injects into
  ``pending_user_messages`` (does NOT drop with "no live task").
* A second ``run`` while busy is injected (matches existing fix).
* After ``_run_task`` finishes its ``finally`` block, the tab is
  re-runnable: a fresh ``run`` starts a new thread, clears state, and
  broadcasts a new ``clear`` + ``status running:true``.
* A second ``appendUserMessage`` during the second task is injected
  too — guards against state pollution across the close+reopen.
"""

from __future__ import annotations

import threading
import unittest

from kiss.server import access, agent_state
from kiss.server.json_printer import _take_pending_messages
from kiss.server.server import AgentServer
from kiss.tests.server.conftest import clear_agent_states, join_run_workers


class TestReopenRunningTabFullLifecycle(unittest.TestCase):
    """End-to-end lifecycle: start → close+reopen → input → end → run again."""

    def setUp(self) -> None:
        self.earlier = set(threading.enumerate())
        self.server = AgentServer()
        self.events: list[dict] = []
        self._evt_lock = threading.Lock()

        def capture(ev: dict) -> None:
            with self._evt_lock:
                self.events.append(ev)

        self.server.printer.broadcast = capture  # type: ignore[assignment]

        self.started = threading.Event()
        self.release = threading.Event()
        self.expired = threading.Event()  # a run let go by its own bound, not the test
        self.runs: list[dict] = []

        def fake_inner(cmd: dict) -> None:
            state = agent_state.get(cmd.get("_state_key", ""))
            assert state is not None
            state.is_task_active = True
            self.runs.append(cmd)
            self.started.set()
            if not self.release.wait(timeout=60):
                self.expired.set()
            # A real agent consumes the queued follow-ups during the run
            # (``JsonPrinter.drain_pending_user_messages``); prompts still
            # queued when the run ends are re-submitted by ``_run_task``
            # as a hidden next run, which would race the follow-up ``run``
            # the test sends after this one finishes.
            owner = access.viewer_of({})
            with agent_state.STATE_LOCK:
                _take_pending_messages(state, "", owner)

        self.server._run_task_inner = fake_inner  # type: ignore[assignment]

    def tearDown(self) -> None:
        self.release.set()
        try:
            join_run_workers(self.earlier)
        finally:
            clear_agent_states()

    def _events_of(self, ev_type: str, tab_id: str | None = None) -> list[dict]:
        with self._evt_lock:
            out = [e for e in self.events if e.get("type") == ev_type]
        if tab_id is None:
            return out
        return [e for e in out if e.get("tabId") == tab_id]

    def test_reopen_during_run_then_run_again_after_finish(self) -> None:
        tab_id = "tab-XYZ"

        self.server._handle_command({
            "type": "run",
            "prompt": "do a long task",
            "model": "test-model",
            "tabId": tab_id,
        })
        assert self.started.wait(timeout=3), "task did not start"
        tab = agent_state.find_by_tab(tab_id)
        assert tab is not None
        chat_id = tab.chat_id
        assert chat_id, "chat_id must be allocated"

        assert self._events_of("clear", tab_id)
        worker = tab.task_thread
        assert worker is not None

        # The user closes the tab while its task runs: the busy state
        # stays, marked closed, and the tab leaves the registry.
        assert tab_id in [e["tabId"] for e in self.server.tab_registry.snapshot()]
        self.server._handle_command({"type": "closeTab", "tabId": tab_id})
        assert tab.frontend_closed, "a busy tab's close marks its state closed"
        assert agent_state.find_by_tab(tab_id) is tab, "the running task's state stays"
        assert tab_id not in [e["tabId"] for e in self.server.tab_registry.snapshot()]

        with self._evt_lock:
            self.events.clear()
        self.server._handle_command({
            "type": "resumeSession",
            "chatId": chat_id,
            "tabId": tab_id,
        })

        running_events = [
            e
            for e in self._events_of("status", tab_id)
            if e.get("running") is True
        ]
        assert running_events, (
            "BUG: resume of the started tab's OWN running chat must "
            "broadcast status running:true so the re-opened chat page "
            f"re-learns the task state.  Got events: "
            f"{[e.get('type') for e in self.events]}"
        )
        assert agent_state.find_by_tab(tab_id) is tab
        assert not tab.frontend_closed, "the reopened tab's state is open again"

        with self._evt_lock:
            self.events.clear()
        self.server._handle_command({
            "type": "appendUserMessage",
            "prompt": "also update the docs",
            "tabId": tab_id,
        })
        assert tab.pending_user_messages == ["also update the docs"], (
            "BUG: appendUserMessage during the task must be queued, "
            f"got pending={tab.pending_user_messages}"
        )
        prompt_echoes = [
            e
            for e in self._events_of("prompt", tab_id)
            if e.get("text") == "also update the docs"
        ]
        assert prompt_echoes, "queued prompt must be echoed to the chat page"

        with self._evt_lock:
            self.events.clear()
        self.server._handle_command({
            "type": "run",
            "prompt": "and add tests",
            "model": "test-model",
            "tabId": tab_id,
        })
        assert tab.pending_user_messages == ["also update the docs", "and add tests"], (
            "BUG: run-while-busy must inject the prompt rather than drop it"
        )

        assert not self.expired.is_set(), "the run ended before the test released it"
        self.release.set()
        # The worker broadcasts the run's end before it exits.
        worker.join(timeout=30)
        assert not worker.is_alive(), "the first run's worker never ended"
        assert tab.task_thread is None, (
            "BUG: task_thread must be cleared by _run_task's finally"
        )
        status_off = [
            e for e in self._events_of("status", tab_id) if e.get("running") is False
        ]
        assert status_off, "task finish must broadcast status running:false"

        self.started.clear()
        self.release.clear()
        prev_runs = len(self.runs)

        with self._evt_lock:
            self.events.clear()
        self.server._handle_command({
            "type": "run",
            "prompt": "now do a follow-up task",
            "model": "test-model",
            "tabId": tab_id,
        })
        assert self.started.wait(timeout=30), (
            "BUG: 'I cannot run any other task when the task ends' — a "
            "fresh run after the prior task finished must start a new "
            "task thread in the same (re-opened) tab.  No new task "
            "was started."
        )
        assert len(self.runs) == prev_runs + 1
        assert self._events_of("clear", tab_id), (
            "new task must broadcast a fresh ``clear`` event"
        )
        assert [
            e for e in self._events_of("status", tab_id) if e.get("running") is True
        ], "the follow-up run must broadcast status running:true"

        # The fresh run registers a NEW state for the tab (the idle
        # previous state is unregistered), so re-fetch it.
        tab2 = agent_state.find_by_tab(tab_id)
        assert tab2 is not None

        self.server._handle_command({
            "type": "appendUserMessage",
            "prompt": "tweak the result",
            "tabId": tab_id,
        })
        assert "tweak the result" in tab2.pending_user_messages, (
            "BUG: appendUserMessage during the second task must be queued; "
            f"got pending={tab2.pending_user_messages}"
        )
        assert not self.expired.is_set(), "the second run ended before the test released it"
