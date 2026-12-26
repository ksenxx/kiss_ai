# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration tests for multi-view of running sub-agents.

Spec
----
A running sub-agent is registered in the task-keyed registry
:data:`kiss.server.agent_state.agent_states` just like a regular
task, keyed by the sub-agent's own ``task_history`` row id, with
``parent_task_id`` set (which makes ``is_subagent`` True) and
``chat_id`` mirroring the parent's chat (sub-agents share the
parent's session).  This makes the sub-agent discoverable to
:meth:`AgentServer._attach_viewer_to_running_chat` via the ``task_id``
disambiguator, so clicking the sub-agent row in the history sidebar
subscribes the freshly-opened tab to the live event stream without
stealing the parent's tab.

The frontend handles the rest: the ``openSubagentTab`` broadcast
emitted before ``task_events`` flips the new tab into sub-agent
styling and suppresses adjacent-task loading.
"""

from __future__ import annotations

from typing import Any

import pytest

import kiss.agents.sorcar.persistence as th
from kiss.server.server import AgentServer
from kiss.tests.server.conftest import make_capturing_server
from kiss.tests.server.test_subagent_history_click import register_running, seed_subagent_row


def _register_parent_and_sub(chat_id: str) -> None:
    """Register a live parent ``100`` and its live sub-agent ``200`` in *chat_id*."""
    register_running("100", chat_id=chat_id, tab_id="tab-parent")
    sub_state = register_running(
        "200", chat_id=chat_id, tab_id="tab-parent__sub_0", parent_task_id="100",
    )
    assert sub_state.is_subagent is True


def _attached(server: AgentServer, chat_id: str, tab_id: str, **kwargs: Any) -> bool:
    """Attach *tab_id* as a viewer of *chat_id*'s running task; whether one was found."""
    return server._attach_viewer_to_running_chat(chat_id, tab_id, **kwargs)[0] is not None


@pytest.mark.usefixtures("clean_registry")
class TestReattachRunningChatTaskIdDisambiguation:
    """``_attach_viewer_to_running_chat`` with ``task_id`` must match the
    sub-agent's state — not the parent's — even though they share
    ``chat_id``."""

    def test_task_id_disambiguates_sub_from_parent(self) -> None:
        server = AgentServer()
        _register_parent_and_sub("shared-chat")

        assert _attached(server, "shared-chat", "tab-history-click", task_id="200")
        assert server.printer.tasks_for_tab("tab-history-click") == ["200"]

        assert _attached(server, "shared-chat", "tab-fresh-viewer")
        assert server.printer.tasks_for_tab("tab-fresh-viewer") == ["100"]

    def test_subagent_row_does_not_fall_back_to_parent(self) -> None:
        """A sub-agent row whose own run has already ended (no
        registry entry for its task id) MUST NOT fall back to the
        parent's live stream — that would land sub-agent-styled tab
        events into the parent's chat.
        """
        server = AgentServer()
        register_running("100", chat_id="chat-A", tab_id="tab-parent")

        assert not _attached(
            server, "chat-A", "tab-history-click", task_id="999", is_subagent=True,
        )
        assert server.printer.tasks_for_tab("tab-history-click") == []

    def test_regular_row_falls_back_to_chat_id(self) -> None:
        """A regular task row whose run has already finished (no
        registry entry for its task id) DOES fall back to a live
        state in the same chat — preserving the existing multi-view
        behavior for chat resumes.
        """
        server = AgentServer()
        register_running("100", chat_id="chat-A", tab_id="tab-parent")

        assert _attached(server, "chat-A", "tab-history-click", task_id="999")
        assert server.printer.tasks_for_tab("tab-history-click") == ["100"]


@pytest.mark.usefixtures("history_db", "clean_registry")
class TestReplaySessionSubscribesRunningSubagent:
    """End-to-end: clicking a still-running sub-agent in the history
    sidebar (``_replay_session(chat_id, tab_id, task_id=sub_id)``)
    subscribes the new tab to the sub-agent's live event stream."""

    def test_history_click_subscribes_subagent_stream(self) -> None:
        chat_id = "chat-multi-view"
        parent_id, _ = th._add_task("parent", chat_id=chat_id)
        sub_id = seed_subagent_row(
            parent_task_id=parent_id, chat_id=chat_id, description="sub-task body",
        )

        server, events = make_capturing_server()

        register_running(str(parent_id), chat_id=chat_id, tab_id="tab-parent")
        register_running(
            str(sub_id), chat_id=chat_id, tab_id="tab-parent__sub_0",
            parent_task_id=str(parent_id),
        )

        new_tab_id = "tab-history-click"
        server._replay_session(
            chat_id=chat_id, tab_id=new_tab_id, task_id=sub_id,
        )

        viewed = server.printer.tasks_for_tab(new_tab_id)
        assert str(sub_id) in viewed
        assert str(parent_id) not in viewed

        types = [e.get("type") for e in events]
        assert "openSubagentTab" in types
        assert "task_events" in types
        assert types.index("openSubagentTab") < types.index("task_events")

        opens = [e for e in events if e.get("type") == "openSubagentTab"]
        assert len(opens) == 1
