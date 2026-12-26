# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration tests for branches of the JSON printer and the agent server.

No mocks, patches, fakes, or test doubles. All tests use real objects
and real function calls.  Cleanup of a task's bash state and timer is
tested in ``test_concurrent_task_stop.py``, the ask-user lifecycle in
``test_ask_user_broadcast.py`` and attachment delivery in
``test_attachment_shape_sweep1030.py``.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.sorcar.persistence import _load_file_usage
from kiss.server import agent_state
from kiss.server.json_printer import (
    JsonPrinter,
    _coalesce_events,
)
from kiss.server.server import AgentServer
from kiss.tests.conftest import wait_for
from kiss.tests.server.conftest import (
    file_names,
    make_capturing_server,
    redirect_persistence,
    restore_persistence,
)


class TestJsonPrinterBranches:
    """Cover uncovered branches in JsonPrinter."""

    def test_check_stop_thread_local(self):
        """_check_stop uses thread_local stop_event."""
        p = JsonPrinter()
        p._thread_local.stop_event = threading.Event()
        p._check_stop()
        p._thread_local.stop_event.set()
        with pytest.raises(KeyboardInterrupt):
            p._check_stop()

    def test_print_text_blank_no_broadcast(self):
        """Text that is only whitespace is not broadcast; the text beside it is."""
        p = JsonPrinter()
        p._thread_local.task_id = "blank-text-task"
        p.start_recording()
        p.print("   ", type="text")
        p.print("control", type="text")
        events = p.stop_recording()
        assert [e.get("text", "").strip() for e in events] == ["control"]

    def test_token_callback_stop(self):
        p = JsonPrinter()
        p._thread_local.stop_event = threading.Event()
        p._thread_local.stop_event.set()
        with pytest.raises(KeyboardInterrupt):
            p.token_callback("x")


class TestCoalesceEventsBranches:

    def test_no_merge_non_delta_type(self):
        events = [
            {"type": "tool_call", "name": "Read"},
            {"type": "tool_call", "name": "Write"},
        ]
        result = _coalesce_events(events)
        assert len(result) == 2


def _never_started() -> None:
    """Body of a worker thread that is never started (it only marks a tab busy)."""
    raise AssertionError("the busy marker thread ran")


@pytest.fixture
def server_events(tmp_path: Path) -> Iterator[tuple[AgentServer, list[dict[str, Any]]]]:
    """A capturing server on a private history database, its file index stopped after."""
    saved = redirect_persistence(tmp_path)
    server, events = make_capturing_server()
    try:
        yield server, events
    finally:
        server._file_index.stop()
        restore_persistence(saved)


class TestAgentServerBranches:
    """Cover uncovered branches in AgentServer."""

    def test_handle_command_run_already_running(self, server_events):
        """A run command while a task is alive queues the prompt (steering).

        A created but unstarted worker counts as alive
        (``agent_state.thread_alive``), so nothing runs or has to be
        joined.
        """
        server, events = server_events
        st = agent_state.AgentState(
            "w2-run-busy", tab_id="0", server_owned=True,
            task_thread=threading.Thread(target=_never_started, daemon=True),
        )
        agent_state.register(st)
        try:
            server._handle_command(
                {"type": "run", "prompt": "test", "tabId": "0"}
            )
            assert not any(e.get("type") == "error" for e in events)
            assert st.pending_user_messages == ["test"]
            assert st.task_thread is not None and st.task_thread.ident is None
        finally:
            agent_state.unregister(st.task_id, st)

    def test_handle_command_stop_on_idle_tab(self, server_events):
        server, events = server_events
        assert agent_state.find_by_tab("idle-tab") is None
        server._handle_command({"type": "stop", "tabId": "idle-tab"})
        assert [e for e in events if e["type"] == "error"] == []
        acks = [e for e in events if e["type"] == "stop_ack"]
        assert len(acks) == 1
        assert acks[0]["accepted"] is False and acks[0]["tabId"] == "idle-tab"

    def test_handle_command_get_history_with_query(self, server_events):
        server, events = server_events
        server._handle_command({"type": "getHistory", "query": "test"})
        hist_events = [e for e in events if e["type"] == "history"]
        assert len(hist_events) == 1

    def test_handle_command_record_file_usage_empty(self, server_events):
        server, events = server_events
        server._handle_command({"type": "recordFileUsage", "path": "./kept.py"})
        before = _load_file_usage()
        assert "./kept.py" in before
        server._handle_command({"type": "recordFileUsage", "path": ""})
        assert _load_file_usage() == before
        assert events == []

    def test_handle_command_resume_session_empty_chat(self, server_events):
        server, events = server_events
        server._handle_command({"type": "resumeSession", "chatId": "", "tabId": "resume-tab"})
        # No replay, no error and no tab bound or created for an empty chat id.
        assert events == []
        assert agent_state.find_by_tab("resume-tab") is None
        assert "resume-tab" not in server._tab_chat_views

    def test_handle_command_get_files(self, server_events, tmp_path):
        server, events = server_events
        folder = tmp_path / "picker"
        folder.mkdir()
        (folder / "known_file.txt").write_text("x")
        server._handle_command(
            {"type": "getFiles", "prefix": "known", "workDir": str(folder)}
        )

        def populated() -> list[dict[str, Any]]:
            return [e for e in events if e["type"] == "files" and not e.get("loading")]

        assert wait_for(lambda: bool(populated()), timeout=30)
        replies = [e for e in events if e["type"] == "files"]
        assert all(e.get("loading") for e in replies[:-1])
        assert len(populated()) == 1
        assert "./known_file.txt" in file_names(populated()[0])

    def test_emit_pending_worktree_not_a_repo(self, server_events, tmp_path):
        """_emit_pending_worktree does nothing when not in a git repo."""
        server, events = server_events
        server.work_dir = str(tmp_path)
        server._emit_pending_worktree()
        wt_events = [e for e in events if e.get("type") == "worktree_done"]
        assert len(wt_events) == 0
