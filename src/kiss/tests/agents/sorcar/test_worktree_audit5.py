# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Tests confirming bugs found in worktree audit round 5 are FIXED.

BUG-19: discard() now acquires repo_lock — covered by
        test_audit1019_f4_interruptible_locks.py (the ``_discard_one`` taker).
BUG-20: merge() reports a checkout failure instead of silently failing.
BUG-21: checkout_error() removed — checkout() returns (bool, stderr).
BUG-22: _conflict_of misses staged files — KNOWN LIMITATION.
BUG-23: _try_setup_worktree now checks commit_staged return value and
        uses --no-verify for the baseline commit.
BUG-24: _get_worktree_changed_files returns [] on git diff failure —
        KNOWN LIMITATION (conservative: no false-positive changes).

Every repository comes from the bounded, hermetic ``make_repo`` of the
suite's conftest, the test's own git queries go through its bounded
``git``, and a git call that is expected to fail goes through the
product's bounded ``_git``, which returns the failure instead of raising.
"""

from __future__ import annotations

from pathlib import Path

from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.git_worktree import (
    GitWorktree,
    GitWorktreeOps,
    _git,
)
from kiss.tests.agents.sorcar.conftest import git, make_repo
from kiss.tests.conftest import seed_worktree


class TestBug20MergeCheckoutWarning:
    """BUG-20 FIX: a checkout failure during merge() is reported to the
    user and the task branch is kept.
    """

    def test_checkout_failure_is_reported(self, tmp_path: Path, kiss_home: Path) -> None:
        """merge() names the branch it could not check out."""
        repo = make_repo(tmp_path / "repo")

        agent = ChatSorcarAgent("test")
        agent._chat_id = "test20"

        wt_work = agent._try_setup_worktree(repo, str(repo))
        assert wt_work is not None

        wt = agent._wt
        assert wt is not None

        (wt.wt_dir / "file.txt").write_text("work\n")
        GitWorktreeOps.commit_all(wt.wt_dir, "agent work")

        (repo / "README.md").write_text("dirty local change\n")

        seed_worktree(
            agent,
            GitWorktree(
                repo_root=wt.repo_root,
                branch=wt.branch,
                original_branch="no-such-branch",
                wt_dir=wt.wt_dir,
                baseline_commit=wt.baseline_commit,
            ),
        )

        result = agent.merge()
        assert "Cannot checkout 'no-such-branch'" in result
        assert agent._wt is not None, "branch must stay pending"
        assert GitWorktreeOps.branch_exists(repo, wt.branch)
        assert (repo / "README.md").read_text() == "dirty local change\n", (
            "the user's stashed edit must be restored"
        )


class TestBug21CheckoutReturnsTuple:
    """BUG-21 FIX: checkout_error() removed. checkout() returns
    (success, stderr) so callers get the error without re-running
    the command.
    """

    def test_checkout_returns_tuple(self, tmp_path: Path) -> None:
        """checkout() returns a (bool, str) tuple."""
        repo = make_repo(tmp_path / "repo")
        current = git(repo, "rev-parse", "--abbrev-ref", "HEAD").strip()
        assert current == "main"
        result = GitWorktreeOps.checkout(repo, current)
        assert isinstance(result, tuple)
        assert len(result) == 2
        ok, err = result
        assert ok is True
        assert err == ""

        ok2, err2 = GitWorktreeOps.checkout(repo, "nonexistent")
        assert ok2 is False
        assert err2 != ""


class TestBug23BaselineCommitFixed:
    """BUG-23 FIX: commit_staged uses --no-verify for baseline and
    _try_setup_worktree checks the return value.
    """

    def test_baseline_not_set_when_commit_fails(self, tmp_path: Path, kiss_home: Path) -> None:
        """The baseline commit succeeds although the repository's pre-commit hook refuses commits.

        ``make_repo`` pins ``core.hooksPath`` to the repository's own
        hooks folder, so the installed hook is the one git runs: an
        ordinary commit is shown to be refused before the worktree's
        baseline commit, which passes ``--no-verify``, is checked.
        """
        repo = make_repo(tmp_path / "repo")
        (repo / "dirty.txt").write_text("user dirty state\n")

        hook = repo / ".git" / "hooks" / "pre-commit"
        hook.write_text("#!/bin/sh\nexit 1\n")
        hook.chmod(0o755)
        refused = _git("commit", "--allow-empty", "-m", "probe", cwd=repo)
        assert refused.returncode != 0, "the pre-commit hook must refuse an ordinary commit"
        original_head = git(repo, "rev-parse", "HEAD").strip()

        agent = ChatSorcarAgent("test")
        agent._chat_id = "test23"

        wt_work = agent._try_setup_worktree(repo, str(repo))
        assert wt_work is not None

        wt = agent._wt
        assert wt is not None
        assert (wt.wt_dir / "dirty.txt").exists()

        assert wt.baseline_commit is not None, (
            "baseline_commit should be set (--no-verify bypasses hooks)"
        )
        assert wt.baseline_commit != original_head, (
            "baseline should be a NEW commit (not the original HEAD)"
        )
