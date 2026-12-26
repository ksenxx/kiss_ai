# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Tests verifying fixes for worktree mode bugs found during audit.

Each test targets a specific bug fix and verifies the correct behavior.
Tests are labeled BUG-N or FIX-N for traceability.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.git_worktree import GitWorktreeOps
from kiss.tests.server.conftest import init_repo, run_git_checked


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A real repository on ``main`` with one committed ``seed.txt``."""
    path = tmp_path / "repo"
    init_repo(path)
    return path


def _agent_with_conflict(repo: Path) -> tuple[ChatSorcarAgent, Path]:
    """An agent whose worktree branch and *repo*'s ``main`` both rewrote ``seed.txt``."""
    agent = ChatSorcarAgent("test")
    agent.work_dir = str(repo)
    agent.create_worktree()
    wt_dir = agent._wt_dir
    assert wt_dir is not None
    (wt_dir / "seed.txt").write_text("worktree change\n")
    assert GitWorktreeOps.commit_all(wt_dir, "wt conflict")
    (repo / "seed.txt").write_text("main change\n")
    run_git_checked(repo, "commit", "-qam", "main conflict")
    return agent, wt_dir


class TestFix1CommitAllChecksReturnCode:
    """commit_all returns False when 'git commit' fails."""

    def test_commit_all_returns_false_when_commit_fails(self, repo: Path) -> None:
        """FIX-1: commit_all returns False when a pre-commit hook rejects the commit."""
        hook = repo / ".git" / "hooks" / "pre-commit"
        hook.parent.mkdir(exist_ok=True)
        hook.write_text("#!/bin/sh\nexit 1\n")
        hook.chmod(0o755)
        (repo / "new_file.txt").write_text("content")

        assert GitWorktreeOps.commit_all(repo, "test commit") is False
        assert len(run_git_checked(repo, "log", "--oneline").splitlines()) == 1

    def test_commit_all_returns_true_on_success(self, repo: Path) -> None:
        """commit_all returns True when git commit succeeds."""
        (repo / "new_file.txt").write_text("content")
        assert GitWorktreeOps.commit_all(repo, "test commit") is True

    def test_commit_all_returns_false_when_nothing_to_commit(self, repo: Path) -> None:
        """commit_all returns False when there are no changes."""
        assert GitWorktreeOps.commit_all(repo, "test commit") is False


@pytest.mark.usefixtures("temp_db")
class TestFix3And4ConflictedMergeRetry:
    """FIX-3: conflict instructions say ``git merge --squash``.

    FIX-4: after merge() returns a conflict, calling merge() again skips
    _finalize_worktree (the worktree dir is already gone) and goes
    straight to the squash merge retry.
    """

    def test_merge_retry_after_conflict_is_safe(self, repo: Path) -> None:
        """A retry while the conflict persists reports it again."""
        agent, wt_dir = _agent_with_conflict(repo)

        msg1 = agent.merge()
        assert "Merge conflict" in msg1
        assert f"git merge --squash {agent._wt_branch}" in msg1
        assert agent._wt_pending
        assert not wt_dir.exists()

        assert "Merge conflict" in agent.merge()
        agent.discard()

    def test_merge_retry_succeeds_after_conflict_resolved(self, repo: Path) -> None:
        """FIX-4: merge() succeeds on retry after the user resolves the conflict."""
        agent, _wt_dir = _agent_with_conflict(repo)
        assert "Merge conflict" in agent.merge()

        run_git_checked(repo, "reset", "-q", "--hard", "HEAD~1")

        assert "Successfully merged" in agent.merge()
        assert not agent._wt_pending
