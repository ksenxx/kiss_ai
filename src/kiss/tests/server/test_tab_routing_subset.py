# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Regression tests for a subset of tab-routing fixes in the daemon.

Targets only the five bug sites fixed in this change:
  1. ``_handle_command`` unknown-command error — carries ``tabId`` from cmd.
  2. ``run()`` generic-exception error — carries ``tabId`` from parsed cmd.
  3. ``_handle_worktree_action`` — ``worktree_progress`` carries tab.
  4. ``_get_adjacent_task`` — ``adjacent_task_events`` carries tab.

No mocks: uses a real ``AgentServer`` with its ``printer.broadcast``
replaced by a capture-list helper.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.server import agent_state
from kiss.tests.server.conftest import init_repo
from kiss.tests.server.conftest import make_capturing_server as _make_server


class TestUnknownCommandErrorRouted(unittest.TestCase):
    def test_unknown_command_error_carries_tab_id(self) -> None:
        server, events = _make_server()
        server._handle_command({"type": "bogusCmd", "tabId": "t-7"})
        err = [e for e in events if e.get("type") == "error"]
        assert len(err) == 1
        assert err[0].get("tabId") == "t-7"
        assert "Unknown command" in err[0]["text"]

    def test_unknown_command_without_tab_id_omits_field(self) -> None:
        server, events = _make_server()
        server._handle_command({"type": "bogusCmd"})
        err = [e for e in events if e.get("type") == "error"]
        assert len(err) == 1
        assert "tabId" not in err[0]


class TestWorktreeProgressRouted(unittest.TestCase):
    def test_worktree_progress_carries_tab_id(self) -> None:
        server, events = _make_server()
        agent = ChatSorcarAgent("Sorcar")
        state = agent_state.AgentState(
            "routing-t13", agent=agent, tab_id="t-13", server_owned=True,
        )
        agent_state.register(state)
        try:
            with tempfile.TemporaryDirectory() as td:
                repo = Path(td)
                init_repo(repo)
                agent.work_dir = td
                assert "Created worktree" in agent.create_worktree()
                wt_work_dir = agent._wt_work_dir
                assert wt_work_dir is not None
                (wt_work_dir / "f.txt").write_text("work\n")

                result = server._handle_worktree_action(
                    "merge", tab_id="t-13",
                )
                assert result["success"] is True
                assert (repo / "f.txt").read_text() == "work\n"
        finally:
            agent_state.agent_states.clear()

        wp = [e for e in events if e.get("type") == "worktree_progress"]
        assert len(wp) == 1
        assert wp[0].get("tabId") == "t-13"


class TestAdjacentTaskRouted(unittest.TestCase):
    def test_adjacent_task_events_carries_tab_id(self) -> None:
        server, events = _make_server()
        server._get_adjacent_task(
            chat_id="does-not-exist",
            task_id=None,
            direction="prev",
            tab_id="t-17",
        )
        ate = [e for e in events if e.get("type") == "adjacent_task_events"]
        assert len(ate) == 1
        assert ate[0].get("tabId") == "t-17"

    def test_cmd_handler_propagates_tab_id(self) -> None:
        """`_cmd_get_adjacent_task` forwards cmd.tabId into the event."""
        server, events = _make_server()
        server._cmd_get_adjacent_task({
            "type": "getAdjacentTask",
            "tabId": "t-19",
            "taskId": None,
            "direction": "prev",
        })
        ate = [e for e in events if e.get("type") == "adjacent_task_events"]
        assert len(ate) == 1
        assert ate[0].get("tabId") == "t-19"

    def test_no_tab_id_still_tags_event(self) -> None:
        """Empty tab_id still carries a (empty) tabId field (B4 fix).

        Previously, an empty tab_id caused the event to be emitted
        untagged, which reached every tab's frontend handler and
        overwrote whichever tab was active.  With the fix the event
        always carries a tabId so no tab mis-interprets it.
        """
        server, events = _make_server()
        server._get_adjacent_task(
            chat_id="does-not-exist",
            task_id=None,
            direction="prev",
            tab_id="",
        )
        ate = [e for e in events if e.get("type") == "adjacent_task_events"]
        assert len(ate) == 1
        assert "tabId" in ate[0]
        assert ate[0]["tabId"] == ""


if __name__ == "__main__":
    unittest.main()
