# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Audit 12: Integration tests for bugs in worktree and non-worktree workflows.

BUG-59: ``squash_merge_from_baseline`` doesn't check ``rev-list --count``
    return code.  When the baseline SHA is invalid (garbage-collected,
    corrupt git config), ``rev-list`` fails (rc != 0) but its stdout is
    read and compared to ``"0"``.  The empty string is not ``"0"``, so
    the function proceeds to ``cherry-pick`` with an invalid range.
    Cherry-pick fails and returns ``MergeResult.CONFLICT`` — misleading
    the user into thinking there's a content conflict when the real
    issue is an invalid baseline.

BUG-60: ``_do_merge`` passes ``wt.original_branch`` (type ``str | None``)
    to ``checkout()`` (expects ``str``) without an internal type guard.
    Both callers check for None beforehand, but the method itself is
    type-unsafe.  If a future caller omits the guard, git would attempt
    to checkout a branch called "None".

BUG-61 (obsolete): the non-worktree merge-view preparation it covered
    was removed together with the interactive diff/merge review
    workflow; post-task changes are now committed directly.

BUG-62 (removed in audit14/RED-8): the previously-tested
    ``manual_merge_branch`` helper was dead code — no production
    caller.  It has been removed along with ``ManualMergeResult``.
"""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path

import pytest

from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.git_worktree import (
    GitWorktree,
    GitWorktreeOps,
    MergeResult,
)
from kiss.tests.conftest import seed_worktree


def _make_repo(tmp_path: Path, name: str = "repo") -> Path:
    """Create a bare-minimum git repo with one commit."""
    repo = tmp_path / name
    repo.mkdir()
    subprocess.run(
        ["git", "init", "-b", "main"], cwd=repo, capture_output=True, check=True,
    )
    subprocess.run(
        ["git", "config", "user.email", "test@test.com"],
        cwd=repo, capture_output=True, check=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Test"],
        cwd=repo, capture_output=True, check=True,
    )
    (repo / "init.txt").write_text("init\n")
    subprocess.run(["git", "add", "."], cwd=repo, capture_output=True, check=True)
    subprocess.run(
        ["git", "commit", "-m", "init"],
        cwd=repo, capture_output=True, check=True,
    )
    return repo


def _create_worktree_branch(repo: Path, branch: str) -> tuple[Path, str]:
    """Create a worktree branch whose baseline commit holds a copied ``dirty.txt``."""
    wt_dir = repo / ".kiss-worktrees" / branch.replace("/", "_")
    assert GitWorktreeOps.create(repo, branch, wt_dir)
    GitWorktreeOps.save_original_branch(repo, branch, "main")
    start = GitWorktreeOps.head_sha(wt_dir)
    (wt_dir / "dirty.txt").write_text("dirty content\n")
    GitWorktreeOps.stage_all(wt_dir)
    assert GitWorktreeOps.commit_staged(wt_dir, "kiss: baseline", no_verify=True)
    baseline = GitWorktreeOps.head_sha(wt_dir)
    assert baseline is not None and baseline != start
    GitWorktreeOps.save_baseline_commit(repo, branch, baseline)
    return wt_dir, baseline


def _add_agent_commit(wt_dir: Path, fname: str, content: str) -> None:
    """Add a commit in the worktree simulating agent work."""
    (wt_dir / fname).write_text(content)
    assert GitWorktreeOps.commit_all(wt_dir, f"agent: edit {fname}")


def _git_out(repo: Path, *args: str) -> str:
    """The stdout of ``git *args`` in *repo*, which must succeed."""
    return subprocess.run(
        ["git", *args], cwd=repo, capture_output=True, text=True, check=True,
    ).stdout


class TestBug59RevListReturnCode:
    """BUG-59: ``squash_merge_from_baseline`` doesn't check the return
    code of ``git rev-list --count baseline..branch``.  When the
    baseline SHA is invalid, rev-list fails but the empty stdout is
    compared to ``"0"`` — it's not ``"0"``, so the code proceeds to
    cherry-pick with an invalid baseline range.

    FIX: Check ``log_result.returncode``.  If non-zero (invalid
    baseline), return ``MergeResult.CONFLICT`` immediately with a
    log warning, so the caller can fall back to ``squash_merge_branch``.
    """

    def test_invalid_baseline_returns_conflict_not_crash(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Invalid baseline must fail gracefully, not produce misleading error."""
        repo = _make_repo(tmp_path)
        branch = "kiss/wt-bug59a-1"
        wt_dir = repo / ".kiss-worktrees" / branch.replace("/", "_")
        assert GitWorktreeOps.create(repo, branch, wt_dir)

        _add_agent_commit(wt_dir, "agent.txt", "agent work\n")

        GitWorktreeOps.remove(repo, wt_dir)
        GitWorktreeOps.prune(repo)

        before = _git_out(repo, "rev-parse", "HEAD", "main")
        bogus = "deadbeefdeadbeefdeadbeefdeadbeefdeadbeef"
        with caplog.at_level(logging.WARNING):
            result = GitWorktreeOps.squash_merge_from_baseline(
                repo, branch, bogus,
            )
        assert result == MergeResult.CONFLICT, (
            "BUG-59: squash_merge_from_baseline should return CONFLICT "
            "for invalid baseline, not proceed to cherry-pick"
        )
        assert f"rev-list failed for baseline {bogus}..{branch}" in caplog.text, (
            "the rev-list failure must be what rejected the merge"
        )
        assert _git_out(repo, "rev-parse", "HEAD", "main") == before
        assert _git_out(repo, "status", "--porcelain") == "", (
            "Repo should be clean after failed merge with invalid baseline"
        )

        if GitWorktreeOps.branch_exists(repo, branch):
            GitWorktreeOps.delete_branch(repo, branch)

    def test_valid_baseline_still_merges(self, tmp_path: Path) -> None:
        """Regression: valid baseline must still produce SUCCESS."""
        repo = _make_repo(tmp_path)
        branch = "kiss/wt-bug59b-1"
        wt_dir, baseline = _create_worktree_branch(repo, branch)

        _add_agent_commit(wt_dir, "agent.txt", "agent work\n")

        GitWorktreeOps.remove(repo, wt_dir)
        GitWorktreeOps.prune(repo)

        result = GitWorktreeOps.squash_merge_from_baseline(
            repo, branch, baseline,
        )
        assert result == MergeResult.SUCCESS, (
            "Regression: valid baseline should merge successfully"
        )

        assert (repo / "agent.txt").read_text() == "agent work\n"

        if GitWorktreeOps.branch_exists(repo, branch):
            GitWorktreeOps.delete_branch(repo, branch)

    def test_valid_baseline_no_changes_returns_success(
        self, tmp_path: Path,
    ) -> None:
        """Baseline with no subsequent commits returns SUCCESS."""
        repo = _make_repo(tmp_path)
        branch = "kiss/wt-bug59c-1"
        wt_dir, baseline = _create_worktree_branch(repo, branch)

        GitWorktreeOps.remove(repo, wt_dir)
        GitWorktreeOps.prune(repo)

        result = GitWorktreeOps.squash_merge_from_baseline(
            repo, branch, baseline,
        )
        assert result == MergeResult.SUCCESS

        if GitWorktreeOps.branch_exists(repo, branch):
            GitWorktreeOps.delete_branch(repo, branch)


class TestBug60DoMergeTypeGuard:
    """BUG-60: ``_do_merge`` passes ``wt.original_branch`` to
    ``checkout()`` without checking for None.  The type is
    ``str | None`` but ``checkout()`` expects ``str``.

    Both callers guard (``merge()`` and ``_release_worktree()``), but
    ``_do_merge`` itself should be safe regardless.

    FIX: Add an assertion/guard inside ``_do_merge`` that returns
    ``(MergeResult.CHECKOUT_FAILED, "")`` when ``original_branch``
    is None.
    """

    def test_do_merge_with_none_original_branch(
        self, tmp_path: Path,
    ) -> None:
        """_do_merge must handle None original_branch gracefully."""
        repo = _make_repo(tmp_path)
        branch = "kiss/wt-bug60a-1"
        wt_dir = repo / ".kiss-worktrees" / branch.replace("/", "_")
        assert GitWorktreeOps.create(repo, branch, wt_dir)

        _add_agent_commit(wt_dir, "agent.txt", "agent work\n")
        GitWorktreeOps.remove(repo, wt_dir)
        GitWorktreeOps.prune(repo)
        _git_out(repo, "branch", "None")
        before = _git_out(repo, "rev-parse", "HEAD")

        agent = ChatSorcarAgent("test")
        seed_worktree(agent, GitWorktree(
            repo_root=repo,
            branch=branch,
            original_branch=None,
            wt_dir=wt_dir,
            baseline_commit=None,
        ))

        wt = agent._wt
        assert wt is not None
        result, _resolved, warning, _cleanup = agent._do_merge(wt)

        assert result == MergeResult.CHECKOUT_FAILED, (
            "BUG-60: _do_merge should return CHECKOUT_FAILED when "
            "original_branch is None, not attempt checkout"
        )
        assert GitWorktreeOps.current_branch(repo) == "main", (
            "BUG-60: git should not have checked out the branch called 'None'"
        )
        assert _git_out(repo, "rev-parse", "HEAD") == before
        assert _git_out(repo, "status", "--porcelain") == ""

        if GitWorktreeOps.branch_exists(repo, branch):
            GitWorktreeOps.delete_branch(repo, branch)

    def test_do_merge_with_valid_branch_still_works(
        self, tmp_path: Path,
    ) -> None:
        """Regression: _do_merge with valid original_branch succeeds."""
        repo = _make_repo(tmp_path)
        branch = "kiss/wt-bug60b-1"
        wt_dir = repo / ".kiss-worktrees" / branch.replace("/", "_")
        assert GitWorktreeOps.create(repo, branch, wt_dir)
        GitWorktreeOps.save_original_branch(repo, branch, "main")

        _add_agent_commit(wt_dir, "agent.txt", "agent work\n")
        GitWorktreeOps.remove(repo, wt_dir)
        GitWorktreeOps.prune(repo)

        agent = ChatSorcarAgent("test")
        seed_worktree(agent, GitWorktree(
            repo_root=repo,
            branch=branch,
            original_branch="main",
            wt_dir=wt_dir,
            baseline_commit=None,
        ))

        wt = agent._wt
        assert wt is not None
        result, _resolved, warning, _cleanup = agent._do_merge(wt)
        assert result == MergeResult.SUCCESS, (
            "Regression: valid original_branch should merge successfully"
        )
        assert (repo / "agent.txt").read_text() == "agent work\n"


