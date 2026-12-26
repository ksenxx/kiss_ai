# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Tests for the :class:`AgentServer` endpoints webapp frontend features call.

The pure-backend server tests live in ``kiss.tests.server.test_agent_server``.
A search typed before the history drawer opens is sent with the drawer's
first request (``webapp/test/historyCachedPageOne.test.js``) and filters
the rows the server lists (``kiss.tests.server.test_history_date_range``);
the page's persisted tab state is covered by ``webapp/test/tabsMirror.test.js``.
No mocks — uses real functions from the server module.
"""

import unittest

import pytest

from kiss.server import agent_state
from kiss.server.server import AgentServer


@pytest.fixture(autouse=True)
def _clean_registry():
    """Keep the process-global agent-state registry clean per test."""
    agent_state.agent_states.clear()
    yield
    agent_state.agent_states.clear()


class TestAgentToggle(unittest.TestCase):
    """Tests for worktree toggle switching between agents."""

    def test_worktree_action_rejected_without_a_pending_worktree(self) -> None:
        """Worktree action fails gracefully when no task left a worktree."""
        server = AgentServer()
        result = server._handle_worktree_action("merge")
        assert result["success"] is False
        assert "No pending worktree" in result["message"]


if __name__ == "__main__":
    unittest.main()
