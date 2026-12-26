# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Audit 16: Integration tests for bugs/inconsistencies found in audit 16.

BUG-68: post-task pending-worktree cleanup silently left a pending
    empty-change worktree when another tab's task was running (the
    since-removed ``_any_non_wt_running()`` main-tree claim) — the user
    saw no buttons and had no indication that a worktree existed.
    (Historically observed through the since-removed ``_finish_merge``;
    the shared logic now lives in ``_present_pending_worktree``.)

    Resolved by removing the cause rather than reporting it: an
    empty worktree is now discarded even while another tab's task runs,
    since that discard touches neither the main working tree's files
    nor its HEAD.  There is no orphaned branch left to tell the user
    about, and no meaningless merge/discard prompt.  See
    ``test_worktree_leak_when_main_tree_busy.py``.
"""

from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest

from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.git_worktree import GitWorktreeOps
from kiss.server import agent_state
from kiss.server.agent_state import AgentState
from kiss.tests.agents.sorcar.conftest import make_repo
from kiss.tests.server.conftest import make_capturing_server
from kiss.tests.server.worktree_helpers import seed_pending_worktree

pytestmark = pytest.mark.usefixtures("clean_registry")


def _register_wt_tab(task_id: str, tab_id: str) -> ChatSorcarAgent:
    """Register a server-owned worktree-mode state with a real agent; return the agent."""
    state = AgentState(
        task_id,
        agent=ChatSorcarAgent("Sorcar"),
        tab_id=tab_id,
        server_owned=True,
    )
    agent_state.register(state)
    return cast(ChatSorcarAgent, state.agent)


class TestBug68PresentPendingNoBroadcastOnEmptyNonWtBusy:
    """``_present_pending_worktree`` with no worktree changes and a
    concurrent task on another tab must discard the empty worktree
    WITHOUT broadcasting the meaningless ``worktree_done`` prompt.

    The frontend renders ``worktree_done`` as "Auto-commit and merge
    or Discard?", which makes no sense when there are zero changed
    files.  Leaving the branch behind instead is not an option
    either: nothing ever retried the cleanup, so the worktree leaked
    permanently.  Discarding an empty worktree is safe while the main
    repo is busy — it touches neither its files nor its HEAD.
    """

    def test_present_pending_empty_wt_other_tab_busy(
        self, tmp_path: Path,
    ) -> None:
        repo = make_repo(tmp_path / "repo", {"init.txt": "init\n"})

        server, events = make_capturing_server()
        server.work_dir = str(repo)

        tab_id = "tab-bug68a"
        agent = _register_wt_tab("task-bug68a", tab_id)
        branch = "kiss/wt-bug68a-1"
        wt = seed_pending_worktree(repo, branch, agent)

        other = AgentState("task-other-68a", tab_id="other-bug68a")
        other.is_task_active = True
        agent_state.register(other)

        server._present_pending_worktree(tab_id)

        wt_done = [e for e in events if e.get("type") == "worktree_done"]
        assert not wt_done, (
            "worktree_done must NOT be broadcast for an empty worktree — "
            "the resulting merge/discard prompt is meaningless when "
            f"there are no changes.  Events: {events}"
        )
        assert agent._wt is None, (
            "BUG-68: another tab's running task blocked the discard of an empty "
            "worktree, leaking the branch and directory forever."
        )
        assert not GitWorktreeOps.branch_exists(repo, branch), (
            "branch survived the auto-discard."
        )
        assert not wt.wt_dir.exists(), (
            "worktree directory survived the auto-discard."
        )

    def test_present_pending_empty_wt_idle_discards(
        self, tmp_path: Path,
    ) -> None:
        """Regression: when no other task is running, the empty
        worktree must still be auto-discarded (BUG-42 behavior)."""
        repo = make_repo(tmp_path / "repo", {"init.txt": "init\n"})
        server, _events = make_capturing_server()
        server.work_dir = str(repo)

        tab_id = "tab-bug68b"
        agent = _register_wt_tab("task-bug68b", tab_id)
        seed_pending_worktree(repo, "kiss/wt-bug68b-1", agent)

        server._present_pending_worktree(tab_id)

        assert agent._wt is None, (
            "Regression: empty worktree was not auto-discarded when "
            "no other task was running."
        )
