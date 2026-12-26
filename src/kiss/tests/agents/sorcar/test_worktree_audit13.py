# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Audit 13: Integration tests for further bugs and redundancies.

BUG-63: ``discard()`` lies about success when the main repo cannot
    checkout the original branch.  The code returns
    ``"Discarded branch '<X>'"`` with a checkout warning, but also
    unconditionally calls ``delete_branch(repo, wt.branch)`` which
    silently fails because git refuses to delete the currently
    checked-out branch.  The branch persists in git but the user
    believes it was discarded.

RED-7 (done): the dead ``GitWorktreeOps`` methods
    ``apply_branch_to_working_tree``, ``would_merge_conflict``,
    ``branch_diff_files`` and ``merge_branch`` have been removed.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.git_worktree import (
    GitWorktree,
    GitWorktreeOps,
)
from kiss.tests.conftest import seed_worktree


def _make_repo(tmp_path: Path, name: str = "repo") -> Path:
    """Create a minimal git repo with one commit."""
    repo = tmp_path / name
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, capture_output=True, check=True)
    subprocess.run(
        ["git", "config", "user.email", "t@t.com"],
        cwd=repo,
        capture_output=True,
        check=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "T"],
        cwd=repo,
        capture_output=True,
        check=True,
    )
    (repo / "init.txt").write_text("init\n")
    subprocess.run(["git", "add", "."], cwd=repo, capture_output=True, check=True)
    subprocess.run(
        ["git", "commit", "-m", "init"],
        cwd=repo,
        capture_output=True,
        check=True,
    )
    return repo


class TestBug63DiscardLiesOnDeleteFailure:
    """BUG-63: ``discard()`` tells the user the branch was discarded
    even when ``delete_branch`` silently fails because the main repo
    is currently on that branch.

    This happens when:
        1. ``wt.original_branch`` is None (checkout skipped), OR
        2. ``checkout(wt.original_branch)`` fails (dirty tree,
           missing branch, etc.)

    In both cases, the main repo remains on ``wt.branch``.  git
    refuses ``branch -d`` / ``-D`` on the currently-checked-out
    branch, so the branch persists.  The user sees
    ``"Discarded branch 'X'"`` (possibly with a checkout warning)
    but believes the branch is gone.

    FIX: ``delete_branch`` returns ``bool``; ``discard()`` checks the
    return value and surfaces a clear failure message when the
    branch could not be removed.
    """

    def test_discard_with_none_original_branch_lies(
        self,
        tmp_path: Path,
    ) -> None:
        """When original_branch is None, no checkout is attempted.
        The main repo remains on the kiss/wt-* branch, so
        delete_branch fails — but the message still says 'Discarded'.
        """
        repo = _make_repo(tmp_path)

        branch = "kiss/wt-bug63a-1"
        subprocess.run(
            ["git", "checkout", "-b", branch],
            cwd=repo,
            capture_output=True,
        )

        agent = ChatSorcarAgent("test")
        seed_worktree(agent, GitWorktree(
            repo_root=repo,
            branch=branch,
            original_branch=None,
            wt_dir=repo / ".kiss-worktrees" / "nonexistent",
            baseline_commit=None,
        ))

        msg = agent.discard()

        branch_still_exists = GitWorktreeOps.branch_exists(repo, branch)

        assert branch_still_exists, (
            "Setup sanity check: branch should still exist because "
            "git cannot delete the currently checked-out branch"
        )
        lower = msg.lower()
        assert ("could not" in lower) or ("failed" in lower) or ("still exists" in lower), (
            "BUG-63: discard() claimed success but branch still "
            "exists.  Message must surface the failure.  Got:\n"
            f"{msg}"
        )

    def test_discard_with_failed_checkout_warns_about_branch(
        self,
        tmp_path: Path,
    ) -> None:
        """When checkout fails AND delete_branch also fails, the
        user must be warned about the branch persisting, not just
        the checkout issue.
        """
        repo = _make_repo(tmp_path)
        branch = "kiss/wt-bug63b-1"
        subprocess.run(
            ["git", "checkout", "-q", "-b", branch],
            cwd=repo,
            capture_output=True,
            check=True,
        )
        agent = ChatSorcarAgent("test")
        seed_worktree(agent, GitWorktree(
            repo_root=repo,
            branch=branch,
            original_branch="nonexistent-branch",
            wt_dir=repo / ".kiss-worktrees" / "nonexistent",
            baseline_commit=None,
        ))

        msg = agent.discard()

        assert GitWorktreeOps.branch_exists(repo, branch)
        assert msg.startswith(f"Partially discarded branch '{branch}'"), msg
        assert "Could not checkout 'nonexistent-branch'" in msg, msg
        assert f"Branch '{branch}' could not be deleted and still exists" in msg, msg

    def test_discard_normal_case_still_works(
        self,
        tmp_path: Path,
    ) -> None:
        """Regression: a clean discard must still succeed cleanly."""
        repo = _make_repo(tmp_path)
        original = subprocess.run(
            ["git", "branch", "--show-current"],
            cwd=repo,
            capture_output=True,
            text=True,
        ).stdout.strip()
        branch = "kiss/wt-bug63c-1"
        wt_dir = repo / ".kiss-worktrees" / branch.replace("/", "_")
        assert GitWorktreeOps.create(repo, branch, wt_dir)
        GitWorktreeOps.save_original_branch(repo, branch, original)

        agent = ChatSorcarAgent("test")
        seed_worktree(agent, GitWorktree(
            repo_root=repo,
            branch=branch,
            original_branch=original,
            wt_dir=wt_dir,
            baseline_commit=None,
        ))

        msg = agent.discard()
        assert "Discarded branch" in msg
        lower = msg.lower()
        assert "could not" not in lower, (
            f"Regression: clean discard message contains failure warning.  Got:\n{msg}"
        )
        assert not GitWorktreeOps.branch_exists(repo, branch)
