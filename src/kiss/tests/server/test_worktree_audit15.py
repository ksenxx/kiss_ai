# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Audit 15: Integration tests for bugs found in audit round 15.

BUG-66: ``_emit_pending_worktree`` broadcasts ``worktree_done`` for
    pending worktrees with **no changed files** instead of
    auto-discarding them.  ``_run_task_inner``'s finally block
    auto-discards empty-change worktrees, but
    ``_emit_pending_worktree`` (called on session resume via
    ``_replay_session``) does not.  This means after a server
    restart, a stale zero-change worktree persists and the user is
    shown merge/discard buttons for a worktree that has nothing to
    merge.

    The auto-discard runs unconditionally.

BUG-67 (obsolete): covered ``_start_merge_session``, which was removed
    together with the interactive diff/merge review workflow.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.git_worktree import GitWorktreeOps
from kiss.server import agent_state
from kiss.tests.agents.sorcar.conftest import make_repo
from kiss.tests.server.conftest import make_capturing_server
from kiss.tests.server.worktree_helpers import seed_pending_worktree

pytestmark = pytest.mark.usefixtures("clean_registry")


def _register_state(task_id: str, tab_id: str, agent: ChatSorcarAgent) -> None:
    """Register a server-owned AgentState of *agent* for *tab_id*."""
    agent_state.register(
        agent_state.AgentState(task_id, agent=agent, tab_id=tab_id, server_owned=True),
    )


class TestBug66EmitPendingNoAutoDiscard:
    """``_emit_pending_worktree`` must auto-discard pending worktrees
    with no changed files, consistent with ``_run_task_inner``'s
    post-task cleanup.
    """

    def test_emit_pending_worktree_auto_discards_empty(
        self, tmp_path: Path,
    ) -> None:
        """A pending worktree with zero changed files should be
        auto-discarded on session resume — not shown to the user
        with merge/discard buttons for nothing."""
        repo = make_repo(tmp_path / "repo", {"init.txt": "init\n"})

        server, events = make_capturing_server()
        server.work_dir = str(repo)
        tab_id = "tab-bug66"
        agent = ChatSorcarAgent("Sorcar")
        _register_state("task-bug66", tab_id, agent)
        branch = "kiss/wt-bug66-1"
        seed_pending_worktree(repo, branch, agent)

        server._emit_pending_worktree(tab_id)

        assert agent._wt is None, (
            "BUG-66: _emit_pending_worktree did not auto-discard the "
            "empty-change worktree.  The branch should have been cleaned up."
        )
        assert not GitWorktreeOps.branch_exists(repo, branch), (
            "BUG-66: branch still exists after auto-discard."
        )
        wt_done = [e for e in events if e.get("type") == "worktree_done"]
        assert not wt_done, (
            "BUG-66: worktree_done was broadcast for an empty worktree "
            f"instead of auto-discarding.  Events: {wt_done}"
        )

    def test_emit_pending_worktree_keeps_changed(
        self, tmp_path: Path,
    ) -> None:
        """Regression: a pending worktree WITH changes must NOT be
        auto-discarded.  ``worktree_done`` is broadcast so the user
        gets the Merge / Discard buttons — but never auto-discard.

        The user is asked what to do with the branch; it is never
        merged behind their back.
        """
        repo = make_repo(tmp_path / "repo", {"init.txt": "init\n"})

        server, events = make_capturing_server()
        server.work_dir = str(repo)
        tab_id = "tab-bug66-changed"
        agent = ChatSorcarAgent("Sorcar")
        _register_state("task-bug66-changed", tab_id, agent)
        branch = "kiss/wt-bug66-2"
        wt = seed_pending_worktree(repo, branch, agent)
        (wt.wt_dir / "new_file.txt").write_text("agent work\n")

        server._emit_pending_worktree(tab_id)

        assert agent._wt is wt, (
            "Regression: pending worktree WITH changes was auto-discarded."
        )
        assert GitWorktreeOps.branch_exists(repo, branch)
        assert [e.get("tabId") for e in events if e.get("type") == "worktree_done"] == [
            tab_id,
        ], f"Regression: worktree_done not broadcast for changed worktree.  Events: {events}"
