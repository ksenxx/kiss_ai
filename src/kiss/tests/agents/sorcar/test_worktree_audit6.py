# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Tests confirming bugs found in worktree audit round 6.

Each test CONFIRMS the bug exists (assertions pass when buggy behaviour
is present).

BUG-25: merge() with an unknown original_branch (crash during setup)
        must not orphan the branch silently: the branch is kept and the
        user is told the target branch is unknown.

BUG-26: merge() calls delete_branch and sets self._wt = None OUTSIDE
        repo_lock.  Creates a window for concurrent operations on the
        same repo.

BUG-28 (obsolete): covered _start_merge_session, removed together
        with the interactive diff/merge review workflow.

BUG-29: merge() keeps the user's dirty state stashed after a merge
        conflict; the instructions must tell the user to run
        `git stash pop` after resolving, since `git merge --squash`
        refuses a dirty working tree.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.git_worktree import GitWorktree, GitWorktreeOps
from kiss.tests.conftest import seed_worktree
from kiss.tests.server.conftest import init_repo, run_git_checked


@pytest.fixture
def repo(tmp_path: Path, temp_db: Path) -> Path:
    """A real repository on ``main`` with one committed ``seed.txt``; history in *tmp_path*."""
    path = tmp_path / "repo"
    init_repo(path)
    return path


class TestBug25MergeBranchKeptOnNoneOriginal:
    """BUG-25: When original_branch is None, merge() must keep the
    branch and tell the user the target branch is unknown instead of
    silently orphaning it.
    """

    def test_branch_kept_and_user_told(self, repo: Path) -> None:
        """BUG-25: Branch is kept and the message names it."""
        agent = ChatSorcarAgent("test")
        agent._chat_id = "test25"

        wt_work = agent._try_setup_worktree(repo, str(repo))
        assert wt_work is not None

        wt = agent._wt
        assert wt is not None
        branch_name = wt.branch

        (wt.wt_dir / "work.txt").write_text("agent work\n")
        assert GitWorktreeOps.commit_all(wt.wt_dir, "agent changes")

        seed_worktree(agent, GitWorktree(
            repo_root=wt.repo_root,
            branch=wt.branch,
            original_branch=None,
            wt_dir=wt.wt_dir,
            baseline_commit=wt.baseline_commit,
        ))

        result = agent.merge()

        assert GitWorktreeOps.branch_exists(repo, branch_name), (
            "Branch must be preserved for manual resolution"
        )
        assert branch_name in result
        assert "original branch is unknown" in result
        assert "git merge --squash" in result
        assert agent._merge_conflict_warning is None
        assert agent._wt is not None, "the branch stays pending"


class TestBug29ConflictInstructionsIgnoreDirtyState:
    """BUG-29: When merge() encounters a merge conflict AND the user
    had dirty state that was stashed, the instructions must account
    for the stash: `git merge --squash` requires a clean working
    tree, so the user's files stay stashed and the steps end with
    `git stash pop`.
    """

    def test_conflict_instructions_fail_with_dirty_tree(self, repo: Path) -> None:
        """BUG-29: Demonstrate that the conflict instructions fail."""
        agent = ChatSorcarAgent("test")
        agent._chat_id = "test29"

        (repo / "user_file.txt").write_text("user dirty state\n")

        wt_work = agent._try_setup_worktree(repo, str(repo))
        assert wt_work is not None

        wt = agent._wt
        assert wt is not None

        (wt.wt_dir / "seed.txt").write_text("agent\n")
        assert GitWorktreeOps.commit_all(wt.wt_dir, "agent change")

        (repo / "seed.txt").write_text("user conflict\n")
        run_git_checked(repo, "commit", "-qam", "user conflict")

        (repo / "user_file.txt").write_text("user dirty state again\n")

        warning = agent.merge()
        assert "Merge conflict detected" in warning
        assert "git stash pop" in warning, (
            "the user's dirty state is stashed; the steps must restore it"
        )
        assert not (repo / "user_file.txt").exists(), (
            "dirty state must stay stashed so the squash merge can run"
        )

        if wt.baseline_commit:
            assert "cherry-pick" in warning, (
                "Warning should contain cherry-pick instructions when "
                "baseline exists"
            )
        else:
            assert "merge --squash" in warning, (
                "Warning should contain merge --squash instructions "
                "when no baseline"
            )
