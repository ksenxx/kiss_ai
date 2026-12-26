# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration tests for bugs, redundancies, and inconsistencies in
``kiss.server`` — updated to verify the fixes.

Bugs
----
B1: ``_cmd_run`` queues a duplicate ``run`` while a task is already
    starting and echoes the accepted follow-up without spawning a thread.
B2: ``_close_tab`` refuses to remove the state of a tab whose task
    thread is installed or alive (``AgentState.busy()``).
"""

from __future__ import annotations

import threading
import unittest

from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.server import agent_state
from kiss.tests.server.conftest import make_capturing_server


def _register_tab_state(
    task_id: str,
    tab_id: str,
    *,
    agent: ChatSorcarAgent | None = None,
) -> agent_state.AgentState:
    """Register a server-owned AgentState for *tab_id* and return it."""
    state = agent_state.AgentState(
        task_id,
        agent=agent,
        tab_id=tab_id,
        server_owned=True,
    )
    agent_state.register(state)
    return state


class TestTabStateWhileTaskIsLive(unittest.TestCase):
    """B1/B2: a tab whose task thread is installed or alive stays busy.

    A second ``run`` is queued on the live task and echoed as accepted
    input without spawning a replacement thread (B1), and ``_close_tab``
    keeps the state registered (B2).
    """

    def setUp(self) -> None:
        self.server, self.events = make_capturing_server()
        self.addCleanup(agent_state.agent_states.clear)

    def _live_thread(self) -> threading.Thread:
        """Start a thread blocked until cleanup releases and joins it."""
        blocker = threading.Event()
        thread = threading.Thread(target=blocker.wait, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 5)
        self.addCleanup(blocker.set)
        return thread

    def test_duplicate_run_is_queued_and_echoed_while_task_is_alive(self) -> None:
        state = _register_tab_state(
            "audit-b1", "t1", agent=ChatSorcarAgent("Sorcar"),
        )
        thread = self._live_thread()
        state.task_thread = thread

        events_before = len(self.events)
        self.server._handle_command({"type": "run", "tabId": "t1", "prompt": "x"})

        new_events = self.events[events_before:]
        assert thread.is_alive()
        assert state.task_thread is thread
        assert state.pending_user_messages == ["x"]
        assert state.unattributed_prompt_echoes == ["x"]
        # ``_cmd_run`` unconditionally mirrors the task-panel text to
        # every client (the ``setTaskText`` submit acknowledgment)
        # before echoing the queued prompt — also for a queued
        # follow-up, so all run origins behave identically.  The exact
        # list also rules out any ``error`` or ``status`` broadcast.
        assert new_events == [
            {"type": "setTaskText", "text": "x", "tabId": "t1"},
            {"type": "prompt", "text": "x", "tabId": "t1", "steer": True},
        ]

    def test_close_tab_refuses_when_task_thread_installed_before_start(
        self,
    ) -> None:
        """An installed worker is busy even before ``Thread.start()``."""
        state = _register_tab_state("audit-b2a", "t1")
        state.task_thread = threading.Thread(daemon=True)  # never started
        state.is_task_active = False

        self.server._close_tab("t1")

        assert agent_state.get("audit-b2a") is state
        assert state.frontend_closed

    def test_close_tab_refuses_when_task_thread_alive(self) -> None:
        state = _register_tab_state(
            "audit-b2b", "t1", agent=ChatSorcarAgent("Sorcar"),
        )
        state.task_thread = self._live_thread()
        state.is_task_active = False

        self.server._close_tab("t1")

        assert agent_state.get("audit-b2b") is state, (
            "B2 fix: state should NOT be removed while task_thread is alive"
        )


if __name__ == "__main__":
    unittest.main()
