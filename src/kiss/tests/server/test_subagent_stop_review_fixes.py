# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the review-round fixes to the "interact with a
RUNNING sub-agent" feature:

``AgentServer._open_persisted_subagent_tabs`` must SUBSCRIBE the
reopened deterministic frontend tab (``{parent_tab_id}__sub_{id}``)
to a STILL-RUNNING sub-agent's live stream — otherwise the input
textbox shown on that tab is a dead surface (Stop / prompt injection
cannot resolve the sub-agent, live events never arrive).  A sub-agent
is a daemon sub-task with its own ``stop_event``, so Stop on its tab
leaves the parent's event untouched.

All tests drive the real production code (``AgentServer._signal_stop``
/ ``_open_persisted_subagent_tabs``, the real registry and printer) —
no mocks of the code under test.
"""

from __future__ import annotations

import shutil
import tempfile
import threading
from typing import Any

import kiss.agents.sorcar.persistence as th
from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.server import agent_state
from kiss.server.json_printer import JsonPrinter
from kiss.server.server import AgentServer
from kiss.tests.persistence_helpers import retire_when_drained
from kiss.tests.server.conftest import (
    clear_agent_states,
    redirect_persistence,
    restore_persistence,
    stop_task,
)


class _RecordingPrinter(JsonPrinter):
    """``JsonPrinter`` that records broadcasts and subscriptions."""

    def __init__(self) -> None:
        super().__init__()
        self.events: list[dict[str, Any]] = []
        self.subscribe_calls: list[tuple[Any, str]] = []
        self._ev_lock = threading.Lock()

    def broadcast(self, event: dict[str, Any]) -> None:
        with self._ev_lock:
            self.events.append(event)

    def subscribe_tab(
        self, task_id: Any, tab_id: str, headless: bool = False,
    ) -> list[dict[str, Any]] | None:
        self.subscribe_calls.append((task_id, tab_id))
        return super().subscribe_tab(task_id, tab_id, headless)


class _DbRedirectBase:
    """Per-test ``history.db`` redirection + registry cleanup."""

    def setup_method(self) -> None:
        self.tmpdir = tempfile.mkdtemp()
        self.saved = redirect_persistence(self.tmpdir)
        clear_agent_states()

    def teardown_method(self) -> None:
        # A worker a test left running may hold the registry's lock: the
        # cleanup then waits for it (drain_leftover_workers bounds that).
        retire_when_drained(self._retire)

    def _retire(self) -> None:
        clear_agent_states()
        restore_persistence(self.saved)
        shutil.rmtree(self.tmpdir)


class TestPersistedReopenSubscribesRunningSubagent(_DbRedirectBase):
    """Reopening a persisted parent whose sub-agent is STILL RUNNING
    must wire the deterministic sub tab into the live stream so the
    running-input surface (Stop / inject) actually works."""

    def _setup_rows_and_server(
        self,
    ) -> tuple[AgentServer, _RecordingPrinter, str, str, str]:
        chat_id = "chat-persisted-reopen"
        parent_id, _ = th._add_task("parent task", chat_id=chat_id)
        sub_id, _ = th._add_task(
            "sub task body",
            chat_id=chat_id,
            extra={"subagent": {"parent_task_id": parent_id}},
        )
        printer = _RecordingPrinter()
        server = AgentServer(printer=printer)
        return server, printer, chat_id, parent_id, sub_id

    def _register_live_sub(
        self, chat_id: str, parent_id: str, sub_id: str,
    ) -> tuple[agent_state.AgentState, agent_state.AgentState]:
        """Register the live parent and the live sub-agent exactly as
        the printer bridge (``agent_task_allocated``) does mid-flight.
        Returns ``(parent, sub)``."""
        parent = agent_state.AgentState(
            parent_id,
            agent=ChatSorcarAgent("parent"),
            chat_id=chat_id,
            tab_id="tab-parent",
            stop_event=threading.Event(),
            is_task_active=True,
        )
        agent_state.register(parent)
        agent = ChatSorcarAgent("sub")
        agent._last_task_id = sub_id
        backend_tab_id = f"task-{parent_id}__sub_0"
        state = agent_state.AgentState(
            sub_id,
            agent=agent,
            chat_id=chat_id,
            tab_id=backend_tab_id,
            parent_task_id=parent_id,
            stop_event=threading.Event(),
            is_task_active=True,
        )
        agent_state.register(state)
        return parent, state

    def test_running_sub_reopen_subscribes_and_routes_stop_inject(
        self,
    ) -> None:
        server, printer, chat_id, parent_id, sub_id = (
            self._setup_rows_and_server()
        )
        parent, state = self._register_live_sub(chat_id, parent_id, sub_id)
        frontend_sub_tab = f"tab-parent__sub_{sub_id}"

        server._open_persisted_subagent_tabs(
            parent_task_id=parent_id, parent_tab_id="tab-parent",
        )

        assert (sub_id, frontend_sub_tab) in printer.subscribe_calls, (
            f"reopened running sub tab was not subscribed; got "
            f"{printer.subscribe_calls!r}"
        )
        assert frontend_sub_tab in printer._fanout_targets(sub_id)

        opens = [
            e for e in printer.events if e.get("type") == "openSubagentTab"
        ]
        assert len(opens) == 1
        assert opens[0]["tab_id"] == frontend_sub_tab

        stop_task(server, frontend_sub_tab)
        assert state.stop_event is not None and state.stop_event.is_set(), (
            "Stop on the reopened running sub tab must set the "
            "sub-agent's own stop event"
        )
        assert parent.stop_event is not None and not parent.stop_event.is_set(), (
            "stopping the sub-agent must not stop the parent task"
        )

        server._cmd_append_user_message(
            {"tabId": frontend_sub_tab, "prompt": "steer the sub"},
        )
        assert state.pending_user_messages == ["steer the sub"]
        assert parent.pending_user_messages == []

    def test_done_sub_reopen_is_not_subscribed(self) -> None:
        """A FINISHED sub-agent row opens no tab: no live-stream
        subscription and no announcement, only its ``subagentDone``
        (the tab and the task), which closes the tab on a page that
        missed the finish."""
        server, printer, _chat_id, parent_id, sub_id = (
            self._setup_rows_and_server()
        )

        server._open_persisted_subagent_tabs(
            parent_task_id=parent_id, parent_tab_id="tab-parent",
        )

        frontend_sub_tab = f"tab-parent__sub_{sub_id}"
        assert (sub_id, frontend_sub_tab) not in printer.subscribe_calls
        told = [
            (e["type"], e["tab_id"], e["task_id"])
            for e in printer.events
            if e.get("type") in ("openSubagentTab", "subagentDone")
        ]
        assert told == [("subagentDone", frontend_sub_tab, sub_id)]
