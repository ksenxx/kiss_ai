# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Audit 9: Tests verifying fixes for bugs, inconsistencies, and
redundancies in both non-worktree and worktree workflows.

BUG-39: `is_running_non_wt` flag is now cleared at the very start of
    the finally block's try (before any risky calls) AND in the outer
    except handler, so it can never get permanently stuck.

BUG-40 / INC-4: `_do_merge` now returns `(MergeResult.CHECKOUT_FAILED, "")`
    instead of `(None, checkout_error_str)`.  `merge` checks
    `result == MergeResult.CHECKOUT_FAILED` instead of `result is None`,
    so the checkout error is never misattributed to the pending warning.

BUG-41 / RED-6 (obsolete): covered `_start_merge_session`, removed
    together with the interactive diff/merge review workflow.

BUG-42 / INC-5: Auto-discard of an empty pending worktree is safe and
    runs even while a non-worktree task is active (it touches neither
    the main tree's files nor its HEAD).

BUG-43: Manual merge instructions now use `git cherry-pick --no-commit
    baseline..branch` when a baseline commit exists, matching what the
    auto-merge actually does.

BUG-44 (obsolete): covered the `_new_chat` guard's dependence on the
    since-removed per-tab `use_worktree` flag.

INC-6: `_conflict_of` now checks both unstaged AND staged
    files for dirty-file overlap (historically via the since-removed
    `unstaged_files()`/`staged_files()` helpers).

RED-5 (obsolete): covered the duplicated `if not tab.use_worktree:`
    blocks in `_run_task_inner`; the flag no longer exists.
"""

from __future__ import annotations

from pathlib import Path

from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.git_worktree import (
    GitWorktree,
    GitWorktreeOps,
    _manual_merge_cmd,
)
from kiss.core.processes import find_bash, run_process_group
from kiss.tests.agents.sorcar.conftest import git, make_repo
from kiss.tests.conftest import seed_worktree


class TestBug40Inc4Fix:
    """BUG-40/INC-4 FIX: _do_merge returns MergeResult.CHECKOUT_FAILED
    instead of (None, err), and merge() never misattributes checkout
    errors to the pending warning."""




    def test_checkout_error_not_stored_as_stash_warning(self, tmp_path):
        """Checkout failure does NOT set the pending warning."""
        repo = make_repo(tmp_path / "repo")
        agent = ChatSorcarAgent("test")
        agent._chat_id = "bug40"

        branch = "kiss/wt-bug40-test"
        wt_dir = repo / ".kiss-worktrees" / "wt-bug40"
        GitWorktreeOps.create(repo, branch, wt_dir)
        GitWorktreeOps.save_original_branch(repo, branch, "main")

        (wt_dir / "file.txt").write_text("agent work")
        GitWorktreeOps.commit_all(wt_dir, "agent work")

        seed_worktree(agent, GitWorktree(
            repo_root=repo,
            branch=branch,
            original_branch="nonexistent-branch",
            wt_dir=wt_dir,
        ))

        message = agent.merge()

        assert agent._merge_conflict_warning is None, (
            "Checkout error must NOT be stored in the pending warning"
        )
        assert "checkout" in message.lower()
        assert agent._wt is not None, "the branch must be kept after CHECKOUT_FAILED"

        GitWorktreeOps.remove(repo, wt_dir)
        GitWorktreeOps.prune(repo)
        if GitWorktreeOps.branch_exists(repo, branch):
            GitWorktreeOps.delete_branch(repo, branch)


class TestBug43Fix:
    """BUG-43 FIX: Instructions use cherry-pick when baseline exists."""

    def test_manual_merge_cmd_with_baseline(self):
        """_manual_merge_cmd returns cherry-pick when baseline exists."""
        wt = GitWorktree(
            repo_root=Path("/repo"),
            branch="kiss/wt-test",
            original_branch="main",
            wt_dir=Path("/repo/.kiss-worktrees/wt"),
            baseline_commit="abc123",
        )
        cmd = _manual_merge_cmd(wt)
        assert "cherry-pick" in cmd
        assert "-p abc123" in cmd
        assert "kiss/wt-test^{tree}" in cmd
        assert "merge --squash" not in cmd

    def test_manual_merge_cmd_without_baseline(self):
        """_manual_merge_cmd returns merge --squash when no baseline."""
        wt = GitWorktree(
            repo_root=Path("/repo"),
            branch="kiss/wt-test",
            original_branch="main",
            wt_dir=Path("/repo/.kiss-worktrees/wt"),
        )
        cmd = _manual_merge_cmd(wt)
        assert "merge --squash" in cmd
        assert "cherry-pick" not in cmd




    def test_functional_instructions_match_auto_merge(self, tmp_path):
        """Instructions produce the same result as auto-merge when baseline exists.

        The branch history also holds a merge commit (the task merged
        main's progress): the advertised command must apply the net
        change like the auto-merge does instead of replaying the
        range commit by commit, which git refuses for a merge commit
        (``is a merge but no -m option was given``).
        """
        repo = make_repo(tmp_path / "repo")

        branch = "kiss/wt-bug43-test"
        wt_dir = repo / ".kiss-worktrees" / "wt-bug43"
        GitWorktreeOps.create(repo, branch, wt_dir)

        (wt_dir / "dirty.txt").write_text("user dirty content")
        git(wt_dir, "add", "-A")
        git(wt_dir, "commit", "-q", "-m", "baseline")
        baseline = git(wt_dir, "rev-parse", "HEAD").strip()

        (wt_dir / "agent.txt").write_text("agent work")
        git(wt_dir, "add", "-A")
        git(wt_dir, "commit", "-q", "-m", "agent work")
        (repo / "main.txt").write_text("main progress")
        git(repo, "add", "-A")
        git(repo, "commit", "-q", "-m", "main progress")
        git(wt_dir, "merge", "-q", "--no-ff", "-m", "merge main", "main")

        wt = GitWorktree(
            repo_root=repo,
            branch=branch,
            original_branch="main",
            wt_dir=wt_dir,
            baseline_commit=baseline,
        )
        cmd = _manual_merge_cmd(wt)

        assert "cherry-pick" in cmd

        # A POSIX shell command, run by bash as the agent's Bash tool runs it
        # (``shell=True`` would hand it to cmd.exe on Windows).
        bash = find_bash()
        assert bash is not None
        result = run_process_group([bash, "-c", cmd], 60, cwd=str(repo))
        assert result.returncode == 0, result.stderr
        files = set(git(repo, "diff", "--cached", "--name-only").strip().splitlines())
        assert files == {"agent.txt"}, (
            "the net change only: no baseline dirty state, no main commit"
        )

        git(repo, "reset", "-q", "--hard", "HEAD")
        GitWorktreeOps.remove(repo, wt_dir)
        GitWorktreeOps.prune(repo)
        if GitWorktreeOps.branch_exists(repo, branch):
            GitWorktreeOps.delete_branch(repo, branch)
