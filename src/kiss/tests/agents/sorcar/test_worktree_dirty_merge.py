# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Test: merge fails when main working tree has dirty/staged changes.

Reproduces the bug where ``squash_merge_branch`` fails with a misleading
"Merge conflict" error when the real issue is uncommitted changes in the
main repo's working tree or index that overlap with the branch being
merged.

The fix: ``merge()`` should stash local changes before the squash merge,
then restore them afterward, so user edits in the main repo don't block
the merge.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Any, cast

import pytest

import kiss.agents.sorcar.persistence as th
from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.git_worktree import (
    GitWorktreeOps,
    MergeResult,
    _git,
)
from kiss.agents.sorcar.sorcar_agent import SorcarAgent
from kiss.tests.agents.sorcar.conftest import make_repo


def _redirect_db(tmpdir: str) -> tuple:
    old = (th._DB_PATH, th._KISS_DIR)
    kiss_dir = Path(tmpdir) / ".kiss"
    kiss_dir.mkdir(parents=True, exist_ok=True)
    th._KISS_DIR = kiss_dir
    th._DB_PATH = kiss_dir / "history.db"
    return old


def _restore_db(saved: tuple) -> None:
    th._close_thread_db()
    (th._DB_PATH, th._KISS_DIR) = saved


def _make_repo(path: Path) -> Path:
    """Create a git repo on ``main`` with ``fileA.txt`` and ``fileB.txt`` committed."""
    return make_repo(path, {"fileA.txt": "original A\n", "fileB.txt": "original B\n"})


def _patch_super_run() -> Any:
    """Replace the LLM-driven parent ``run`` with a stub that isolates
    the task in a worktree (as the real agent's ``create_worktree`` tool
    call would) and finishes without ``commit_and_merge``."""
    parent_class = cast(Any, SorcarAgent.__mro__[1])
    original = parent_class.run

    def fake_run(self_agent: object, **kwargs: object) -> str:
        agent = cast(ChatSorcarAgent, self_agent)
        agent._enter_work_dir(str(kwargs.get("work_dir") or ""))
        message = agent.create_worktree()
        assert agent._wt_pending, message
        return "success: true\nsummary: test done\n"

    parent_class.run = fake_run
    return original


def _unpatch_super_run(original: Any) -> None:
    parent_class = cast(Any, SorcarAgent.__mro__[1])
    parent_class.run = original


class TestDirtyWorkingTreeMerge:
    """Merge must handle dirty main working tree gracefully."""

    def setup_method(self) -> None:
        self.tmpdir = tempfile.mkdtemp()
        # The repo first: a setup that fails gets no teardown, so nothing
        # global (history database, parent ``run``) is redirected before it.
        self.repo = _make_repo(Path(self.tmpdir) / "repo")
        self.db_saved = _redirect_db(self.tmpdir)
        self.original_run = _patch_super_run()

    def teardown_method(self) -> None:
        _unpatch_super_run(self.original_run)
        _restore_db(self.db_saved)
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _agent(self) -> ChatSorcarAgent:
        return ChatSorcarAgent("test")

    @pytest.mark.slow
    def test_squash_merge_fails_with_dirty_overlap(self) -> None:
        """BUG REPRODUCTION: squash_merge_branch fails when the main working
        tree has uncommitted changes that overlap with the merge.

        This simulates what happened when the user's editor had modified
        a file in the main repo while the agent was working in a worktree.
        """
        self._merge_over_a_user_edit("fileB.txt", staged=False)

    def test_squash_merge_fails_with_staged_overlap(self) -> None:
        """squash_merge_branch fails when main index has staged changes
        that overlap with the merge (e.g., after a previous commit failure).
        """
        self._merge_over_a_user_edit("fileA.txt", staged=True)

    def _merge_over_a_user_edit(self, name: str, *, staged: bool) -> None:
        """Merge a task's edit of *name* over the user's own: neither is lost.

        The task's version is committed; the user's waits in the stash the
        merge result names, to be popped by hand.
        """
        agent = self._agent()
        agent.run(prompt_template="task1", work_dir=str(self.repo))
        wt_dir = agent._wt_dir
        assert wt_dir is not None
        (wt_dir / name).write_text("the task's version\n")
        (self.repo / name).write_text("the user's edit\n")
        if staged:
            _git("add", name, cwd=self.repo)

        msg = agent.merge()
        assert "Successfully merged" in msg, msg
        assert "git stash pop" in msg, msg
        assert _git("show", f"HEAD:{name}", cwd=self.repo).stdout == "the task's version\n"
        stashed = _git("show", f"stash@{{0}}:{name}", cwd=self.repo).stdout
        assert stashed == "the user's edit\n"

    @pytest.mark.slow
    def test_squash_merge_succeeds_with_non_overlapping_dirty(self) -> None:
        """Dirty files that don't overlap with merge should not block it."""
        agent = self._agent()
        agent.run(prompt_template="task1", work_dir=str(self.repo))
        wt_dir = agent._wt_dir
        assert wt_dir is not None

        (wt_dir / "fileA.txt").write_text("modified A by agent\n")

        (self.repo / "fileB.txt").write_text("user edit to B\n")

        msg = agent.merge()
        assert "Successfully merged" in msg

        assert (self.repo / "fileB.txt").read_text() == "user edit to B\n"

    def test_squash_merge_branch_dirty_index_returns_conflict(self) -> None:
        """Verify the raw squash_merge_branch fails with dirty index."""
        _git("checkout", "-b", "feature", cwd=self.repo)
        (self.repo / "fileA.txt").write_text("feature change\n")
        _git("add", "-A", cwd=self.repo)
        _git("commit", "-m", "feature work", cwd=self.repo)
        _git("checkout", "main", cwd=self.repo)

        (self.repo / "fileA.txt").write_text("dirty staged\n")
        _git("add", "fileA.txt", cwd=self.repo)

        result = GitWorktreeOps.squash_merge_branch(self.repo, "feature")
        assert result == MergeResult.CONFLICT
        # git refused before touching anything, so nothing is undone: the
        # edit the caller's clean check did not see is still there, staged.
        assert (self.repo / "fileA.txt").read_text() == "dirty staged\n"
        assert _git("diff", "--cached", "--name-only", cwd=self.repo).stdout == "fileA.txt\n"

        _git("reset", "--hard", "HEAD", cwd=self.repo)
        _git("branch", "-D", "feature", cwd=self.repo)
