# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Tests confirming bugs found in worktree audit round 2.

BUG-7: squash merges must check the commit's exit status.  (The BUG-5
test was removed with the per-tab registry; the BUG-6 test, a
pre-commit hook refusing the finalize auto-commit, is
``test_work_dir_restored_after_teardown.py::TestWorkDirUntouchedWhenWorktreeKept``.)
"""

from __future__ import annotations

from pathlib import Path

import pytest

from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.git_worktree import GitWorktreeOps, MergeResult
from kiss.tests.agents.sorcar.conftest import make_repo
from kiss.tests.server.conftest import run_git_checked


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A real repository on ``main`` with one committed ``seed.txt``, running only its own hooks."""
    return make_repo(tmp_path / "repo", {"seed.txt": "seed\n"})


def _install_rejecting_hook(repo: Path) -> None:
    hook = repo / ".git" / "hooks" / "pre-commit"
    hook.write_text("#!/bin/sh\nexit 1\n")
    hook.chmod(0o755)


class TestBug7SquashMergeDoesntCheckCommit:
    """BUG-7 FIX: squash_merge_branch() now returns MERGE_FAILED when
    git commit fails, preventing the source branch from being deleted.
    """

    def test_squash_merge_returns_merge_failed_when_commit_fails(self, repo: Path) -> None:
        """BUG-7 FIX: squash_merge_branch returns MERGE_FAILED when
        the git commit is rejected by a pre-commit hook.
        """
        run_git_checked(repo, "checkout", "-q", "-b", "feature")
        (repo / "feature.txt").write_text("feature work\n")
        assert GitWorktreeOps.commit_all(repo, "feature commit")
        run_git_checked(repo, "checkout", "-q", "main")
        _install_rejecting_hook(repo)

        assert GitWorktreeOps.squash_merge_branch(repo, "feature") == MergeResult.MERGE_FAILED

    def test_full_merge_flow_keeps_branch_when_commit_fails(
        self, repo: Path, temp_db: Path,
    ) -> None:
        """BUG-7 FIX: Full merge flow does NOT delete source branch
        when squash commit fails — agent work is preserved.
        """
        agent = ChatSorcarAgent("test")
        agent.work_dir = str(repo)
        agent.create_worktree()
        wt_dir = agent._wt_dir
        branch = agent._wt_branch
        assert wt_dir is not None and branch is not None
        (wt_dir / "feature.txt").write_text("agent work\n")
        assert GitWorktreeOps.commit_all(wt_dir, "agent work")
        _install_rejecting_hook(repo)

        assert "Successfully merged" not in agent.merge()
        assert GitWorktreeOps.branch_exists(repo, branch)
