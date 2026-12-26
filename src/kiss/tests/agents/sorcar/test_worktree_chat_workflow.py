# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration tests for the ChatSorcarAgent ↔ chat page worktree workflow.

Validates the full commit-and-merge / discard workflow as exercised by
the chat page: task execution (the agent calls its ``create_worktree``
tool) → user action (merge or discard) → git state cleanup.

Every test uses real git repos; only the agent loop is replaced by a
canned run that calls ``create_worktree`` the way the model would (the
conftest's ``task_creates_worktree`` fixture).
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

import kiss.agents.sorcar.persistence as th
from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.git_worktree import GitWorktreeOps, _git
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


def _current_branch(repo: Path) -> str:
    r = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "--abbrev-ref", "HEAD"],
        capture_output=True, text=True,
    )
    return r.stdout.strip()


def _branch_exists(repo: Path, branch: str) -> bool:
    r = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "--verify",
         f"refs/heads/{branch}"],
        capture_output=True, text=True,
    )
    return r.returncode == 0


def _file_in_repo(repo: Path, filename: str) -> bool:
    return (repo / filename).exists()


@pytest.mark.usefixtures("task_creates_worktree")
class TestWorktreeWorkflow:
    """Agent-level tests for commit-and-merge / discard workflow."""

    def setup_method(self) -> None:
        self.tmpdir = tempfile.mkdtemp()
        # The repo first: a setup that fails gets no teardown, so the
        # history database is not redirected before it.
        self.repo = make_repo(Path(self.tmpdir) / "repo")
        self.db_saved = _redirect_db(self.tmpdir)

    def teardown_method(self) -> None:
        _restore_db(self.db_saved)
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _agent(self) -> ChatSorcarAgent:
        return ChatSorcarAgent("test")


    def test_merge_propagates_file_changes_to_original_branch(self) -> None:
        """After merge, files created in the worktree appear on original."""
        agent = self._agent()
        agent.run(prompt_template="task1", work_dir=str(self.repo))

        wt_dir = agent._wt_dir
        assert wt_dir is not None and wt_dir.exists()
        (wt_dir / "new_file.txt").write_text("hello from worktree")
        GitWorktreeOps.stage_all(wt_dir)
        GitWorktreeOps.commit_all(wt_dir, "add new_file")

        agent.merge()
        assert _file_in_repo(self.repo, "new_file.txt")
        assert (self.repo / "new_file.txt").read_text() == "hello from worktree"

    @pytest.mark.slow
    def test_merge_commits_changes(self) -> None:
        """After merge, changes are committed on the original branch."""
        agent = self._agent()
        agent.run(prompt_template="task1", work_dir=str(self.repo))

        wt_dir = agent._wt_dir
        assert wt_dir is not None and wt_dir.exists()
        (wt_dir / "new_file.txt").write_text("hello from worktree")
        (wt_dir / "README.md").write_text("modified\n")

        agent.merge()

        assert _file_in_repo(self.repo, "new_file.txt")
        assert (self.repo / "README.md").read_text() == "modified\n"

        status = subprocess.run(
            ["git", "-C", str(self.repo), "status", "--porcelain"],
            capture_output=True, text=True,
        )
        porcelain = status.stdout.strip()
        assert not porcelain, "Working tree should be clean after merge"

        merge_head = self.repo / ".git" / "MERGE_HEAD"
        assert not merge_head.exists()

    def test_merge_restores_original_branch_as_head(self) -> None:
        """After merge, HEAD is the original branch."""
        agent = self._agent()
        agent.run(prompt_template="task1", work_dir=str(self.repo))
        original = agent.worktrees[0].original_branch
        assert original is not None

        agent.merge()
        assert _current_branch(self.repo) == original

    def test_merge_deletes_task_branch(self) -> None:
        """After merge, the task branch no longer exists."""
        agent = self._agent()
        agent.run(prompt_template="task1", work_dir=str(self.repo))
        branch = agent._wt_branch
        assert branch is not None

        agent.merge()
        assert not _branch_exists(self.repo, branch)

    def test_merge_removes_worktree_dir(self) -> None:
        """After merge, the worktree directory is removed."""
        agent = self._agent()
        agent.run(prompt_template="task1", work_dir=str(self.repo))
        wt_dir = agent._wt_dir
        assert wt_dir is not None

        agent.merge()
        assert not wt_dir.exists()

    def test_merge_cleans_git_config(self) -> None:
        """After merge, branch.<name>.kiss-original config is removed."""
        agent = self._agent()
        agent.run(prompt_template="task1", work_dir=str(self.repo))
        branch = agent._wt_branch
        assert branch is not None

        agent.merge()
        r = _git("config", f"branch.{branch}.kiss-original", cwd=self.repo)
        assert r.returncode != 0


    def test_discard_does_not_propagate_file_changes(self) -> None:
        """After discard, files from the worktree do not appear on original."""
        agent = self._agent()
        agent.run(prompt_template="task1", work_dir=str(self.repo))

        wt_dir = agent._wt_dir
        assert wt_dir is not None
        (wt_dir / "new_file.txt").write_text("should not appear")
        GitWorktreeOps.stage_all(wt_dir)
        GitWorktreeOps.commit_all(wt_dir, "add new_file")

        agent.discard()
        assert not _file_in_repo(self.repo, "new_file.txt")

    def test_discard_restores_original_branch_as_head(self) -> None:
        """After discard, HEAD is back on original branch."""
        agent = self._agent()
        agent.run(prompt_template="task1", work_dir=str(self.repo))
        original = agent.worktrees[0].original_branch
        assert original is not None

        agent.discard()
        assert _current_branch(self.repo) == original

    def test_discard_deletes_task_branch(self) -> None:
        """After discard, the task branch no longer exists."""
        agent = self._agent()
        agent.run(prompt_template="task1", work_dir=str(self.repo))
        branch = agent._wt_branch
        assert branch is not None

        agent.discard()
        assert not _branch_exists(self.repo, branch)

    def test_discard_removes_worktree_dir(self) -> None:
        """After discard, the worktree directory is removed."""
        agent = self._agent()
        agent.run(prompt_template="task1", work_dir=str(self.repo))
        wt_dir = agent._wt_dir
        assert wt_dir is not None

        agent.discard()
        assert not wt_dir.exists()


    def test_do_nothing_method_does_not_exist(self) -> None:
        """ChatSorcarAgent no longer has a do_nothing() method."""
        agent = self._agent()
        assert not hasattr(agent, "do_nothing")


    def test_merge_auto_commits_uncommitted_worktree_changes(self) -> None:
        """Uncommitted changes in the worktree are auto-committed on merge."""
        agent = self._agent()
        agent.run(prompt_template="task1", work_dir=str(self.repo))

        wt_dir = agent._wt_dir
        assert wt_dir is not None
        (wt_dir / "uncommitted.txt").write_text("not staged or committed")

        agent.merge()
        assert _file_in_repo(self.repo, "uncommitted.txt")


    def test_merge_conflict_preserves_pending_state(self) -> None:
        """On merge conflict, agent stays pending so discard still works."""
        agent = self._agent()
        agent.run(prompt_template="task1", work_dir=str(self.repo))

        wt_dir = agent._wt_dir
        assert wt_dir is not None
        (wt_dir / "README.md").write_text("worktree change\n")
        GitWorktreeOps.stage_all(wt_dir)
        GitWorktreeOps.commit_all(wt_dir, "wt conflict")

        (self.repo / "README.md").write_text("main change\n")
        _git("add", "-A", cwd=self.repo)
        _git("commit", "-m", "main conflict", cwd=self.repo)

        msg = agent.merge()
        assert "Merge conflict" in msg
        assert agent._wt_pending
        assert agent._wt_branch is not None

        status = subprocess.run(
            ["git", "-C", str(self.repo), "status", "--porcelain"],
            capture_output=True, text=True,
        )
        assert not status.stdout.strip(), "Working tree should be clean after conflict"

        agent.discard()
        assert not agent._wt_pending


    def test_run_result_is_plain_task_output(self) -> None:
        """run() returns only the task result — no merge-instructions suffix."""
        agent = self._agent()
        result = agent.run(prompt_template="task1", work_dir=str(self.repo))
        assert "agent.merge()" not in result
        assert "agent.discard()" not in result
        assert "do_nothing" not in result
        assert agent._wt_pending
        agent.discard()
