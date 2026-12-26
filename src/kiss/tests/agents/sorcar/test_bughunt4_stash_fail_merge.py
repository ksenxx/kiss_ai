# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""BUGHUNT-4: a failed ``git stash push`` must abort the merge.

``GitWorktreeOps.stash_if_dirty`` used to return ``False`` both when
the main tree is clean AND when ``git stash push`` itself fails (e.g.
an untracked file the process cannot read makes git error out with
``Cannot save the untracked files``); it now returns ``None`` for the
failure.  ``_do_merge`` treated the two cases identically and
proceeded to ``git merge --squash`` on a still dirty main tree, which:

1. silently committed the USER's staged changes into the agent's
   squash-merge commit (``git commit`` commits the whole index), and
2. on merge failure ran ``git reset --hard HEAD``, permanently
   DESTROYING the user's staged and unstaged changes.

These integration tests use real on-disk git repos (no mocks).
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.git_worktree import GitWorktreeOps, _git
from kiss.tests.agents.sorcar.conftest import git, make_repo
from kiss.tests.conftest import is_root, posix_only


def _make_repo(path: Path) -> Path:
    """Create a git repo on branch ``main`` with two committed files."""
    return make_repo(path, {"f.txt": "f0\n", "g.txt": "g0\n"})


def _setup_pending_worktree(
    repo: Path, agent: ChatSorcarAgent, agent_file: str
) -> None:
    """Create a worktree for *agent* and commit one agent change in it."""
    wt_work = agent._try_setup_worktree(repo, str(repo))
    assert wt_work is not None
    assert agent._wt is not None
    (agent._wt.wt_dir / agent_file).write_text("agent change\n")
    _git("add", "-A", cwd=agent._wt.wt_dir)
    result = _git("commit", "-m", "agent work", cwd=agent._wt.wt_dir)
    assert result.returncode == 0, result.stderr


def _dirty_main_with_unstashable_state(repo: Path) -> Path:
    """Stage a user edit to f.txt and add an unreadable untracked file.

    The mode-000 untracked file makes ``git stash push
    --include-untracked`` fail, while the staged edit to ``f.txt`` is
    the user state that must survive the merge attempt.
    """
    (repo / "f.txt").write_text("f0\nuser staged work\n")
    _git("add", "f.txt", cwd=repo)
    unreadable = repo / "unreadable.txt"
    unreadable.write_text("secret\n")
    unreadable.chmod(0o000)
    return unreadable


class TestConflictedMergeKeepsStashedUserWork:
    """A conflicting squash merge after a successful stash loses no user work."""

    def test_conflict_resets_main_tree_and_keeps_user_work_in_stash(self) -> None:
        """Agent and main branch both edited f.txt while the user staged an
        edit too: the failed squash merge's ``reset --hard`` leaves a clean
        main tree, and the user's staged edit survives in ``git stash``."""
        with tempfile.TemporaryDirectory() as tmp:
            repo = _make_repo(Path(tmp) / "repo")
            agent = ChatSorcarAgent("bh4-stash-ok-conflict")
            _setup_pending_worktree(repo, agent, "f.txt")
            branch = agent._wt.branch  # type: ignore[union-attr]
            (repo / "f.txt").write_text("main change\n")
            git(repo, "commit", "-q", "-am", "main edits f.txt")
            head_before = GitWorktreeOps.head_sha(repo)
            (repo / "f.txt").write_text("main change\nuser staged work\n")
            git(repo, "add", "f.txt")

            msg = agent.merge()

            assert "git stash pop" in msg, msg
            assert GitWorktreeOps.head_sha(repo) == head_before
            assert git(repo, "status", "--porcelain") == ""
            assert (repo / "f.txt").read_text() == "main change\n"
            assert "user staged work" in git(repo, "show", "stash@{0}:f.txt")
            assert GitWorktreeOps.branch_exists(repo, branch)
            assert agent._wt is not None


@posix_only("chmod 000 permission denial")
@pytest.mark.skipif(is_root(), reason="root can read mode-000 files")
class TestStashFailureAbortsMerge:
    """A dirty main tree that cannot be stashed must abort the merge."""

    def test_merge_aborts_and_preserves_user_staged_changes(self) -> None:
        """merge() must not commit or destroy the user's staged work."""
        with tempfile.TemporaryDirectory() as tmp:
            repo = _make_repo(Path(tmp) / "repo")
            agent = ChatSorcarAgent("bh4-stash-fail")
            _setup_pending_worktree(repo, agent, "g.txt")
            branch = agent._wt.branch  # type: ignore[union-attr]
            head_before = GitWorktreeOps.head_sha(repo)

            unreadable = _dirty_main_with_unstashable_state(repo)
            try:
                assert GitWorktreeOps.stash_if_dirty(repo) is None
                msg = agent.merge()

                assert GitWorktreeOps.head_sha(repo) == head_before, (
                    "merge committed on a dirty main tree after the "
                    f"stash failed; merge() said: {msg}"
                )
                cached = _git("diff", "--name-only", "--cached", cwd=repo)
                assert "f.txt" in cached.stdout.splitlines(), (
                    "user's staged change to f.txt was lost; "
                    f"merge() said: {msg}"
                )
                show = _git("show", ":f.txt", cwd=repo)
                assert "user staged work" in show.stdout
                assert GitWorktreeOps.branch_exists(repo, branch)
                assert agent._wt is not None, (
                    "worktree state cleared even though the merge "
                    "was not performed"
                )
                assert "stash" in msg.lower()
            finally:
                unreadable.chmod(0o644)
