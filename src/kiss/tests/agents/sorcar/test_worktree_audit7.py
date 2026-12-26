# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Tests verifying fixes for bugs found in worktree audit round 7.

BUG-30 FIX: _try_setup_worktree reads current_branch(repo) inside
        repo_lock, preventing races with concurrent tab checkouts.

BUG-31 FIX: Both merge() and the commit_and_merge tool distinguish
        MERGE_FAILED from CONFLICT, giving correct diagnostic messages
        for commit failures (e.g. pre-commit hook rejection).

BUG-32 (obsolete): covered the per-tab merge review data directories
        (``_merge_data_dir``/``_finish_merge``), removed together with
        the interactive diff/merge review workflow.

BUG-33 FIX: copy_dirty_state reads ``git status --porcelain -z``, whose
        names git never quotes, correctly handling files with
        non-ASCII characters, control chars, or special characters.
"""

from __future__ import annotations

import functools
import shutil
import tempfile
import threading
from pathlib import Path

import pytest

from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.git_worktree import (
    GitWorktreeOps,
    _git,
    repo_lock,
)
from kiss.core.locked import locked_call
from kiss.tests.agents.sorcar.conftest import make_repo
from kiss.tests.agents.sorcar.test_audit1019_f4_interruptible_locks import _taking, waits_in
from kiss.tests.conftest import wait_for


def _setup_into(agent: ChatSorcarAgent, repo: Path, outcome: list[object]) -> None:
    """Append what ``agent._try_setup_worktree(repo, ...)`` returned or raised to *outcome*."""
    try:
        outcome.append(agent._try_setup_worktree(repo, str(repo)))
    except BaseException as exc:  # noqa: BLE001 - re-raised on the test thread
        outcome.append(exc)


@pytest.mark.usefixtures("temp_db")
class TestBug30Fix:
    """BUG-30 FIX: current_branch is read inside repo_lock, preventing
    races with concurrent checkouts.
    """

    def setup_method(self) -> None:
        self._tmpdir = tempfile.mkdtemp()

    def teardown_method(self) -> None:
        shutil.rmtree(self._tmpdir, ignore_errors=True)


    def test_branch_switched_while_lock_held_is_recorded(self) -> None:
        """BUG-30 FIX: a checkout made by the repo_lock holder (another tab)
        before setup gets the lock is the branch setup records."""
        repo = make_repo(Path(self._tmpdir) / "repo")
        _git("branch", "other", cwd=repo)
        agent = ChatSorcarAgent("agent_a")
        agent._chat_id = "tab_a"
        lock = repo_lock(repo)
        outcome: list[object] = []
        worker = threading.Thread(target=_setup_into, args=(agent, repo, outcome), daemon=True)
        lock.acquire()
        try:
            worker.start()
            waiting = functools.partial(
                waits_in, worker, locked_call.__code__, functools.partial(_taking, lock),
            )
            assert wait_for(waiting, 30), "setup never waited for repo_lock"
            assert GitWorktreeOps.checkout(repo, "other") == (True, "")
        finally:
            lock.release()
            if worker.ident is not None:
                worker.join(timeout=30)
        assert not worker.is_alive()
        if isinstance(outcome[0], BaseException):
            raise outcome[0]

        wt = agent._wt
        assert wt is not None
        assert outcome == [wt.wt_dir]
        assert wt.original_branch == "other"

        GitWorktreeOps.remove(repo, wt.wt_dir)
        GitWorktreeOps.prune(repo)
        GitWorktreeOps.delete_branch(repo, wt.branch)

    def test_retire_previous_worktree_is_a_no_op_without_a_prior(self) -> None:
        """BUG-30 FIX: _retire_previous_worktree does nothing without a worktree."""
        agent = ChatSorcarAgent("test")
        agent._chat_id = "no_prior"
        agent._retire_previous_worktree()
        assert agent._wt is None
        assert agent._merge_conflict_warning is None


@pytest.mark.usefixtures("temp_db")
class TestBug31Fix:
    """BUG-31 FIX: MERGE_FAILED is now handled distinctly from CONFLICT
    in both merge() and the commit_and_merge tool, with correct messages.
    """

    def setup_method(self) -> None:
        self._tmpdir = tempfile.mkdtemp()

    def teardown_method(self) -> None:
        shutil.rmtree(self._tmpdir, ignore_errors=True)



    def test_merge_commit_failure_not_reported_as_conflict(self) -> None:
        """BUG-31 FIX: A commit failure is NOT called a 'conflict'."""
        repo = make_repo(Path(self._tmpdir) / "repo")

        agent = ChatSorcarAgent("test")
        agent._chat_id = "test31"

        wt_work = agent._try_setup_worktree(repo, str(repo))
        assert wt_work is not None

        wt = agent._wt
        assert wt is not None

        (wt.wt_dir / "agent_file.txt").write_text("agent work\n")
        GitWorktreeOps.commit_all(wt.wt_dir, "agent changes")

        hooks_dir = repo / ".git" / "hooks"
        hooks_dir.mkdir(parents=True, exist_ok=True)
        hook = hooks_dir / "pre-commit"
        hook.write_text("#!/bin/sh\nexit 1\n")
        hook.chmod(0o755)

        result = agent.merge()

        assert "conflict" not in result.lower(), (
            f"BUG-31 NOT fixed: merge result says 'conflict': {result}"
        )
        assert "commit failed" in result.lower(), (
            f"BUG-31 NOT fixed: merge result doesn't mention commit failure: {result}"
        )
        assert "--no-verify" in result, (
            f"BUG-31 NOT fixed: no --no-verify suggestion: {result}"
        )

        hook.unlink()
        GitWorktreeOps.remove(repo, wt.wt_dir)
        GitWorktreeOps.prune(repo)
        if GitWorktreeOps.branch_exists(repo, wt.branch):
            GitWorktreeOps.delete_branch(repo, wt.branch)

    def test_commit_and_merge_commit_failure_not_conflict_message(self) -> None:
        """BUG-31 FIX: commit_and_merge gives correct message for MERGE_FAILED."""
        repo = make_repo(Path(self._tmpdir) / "repo")

        agent = ChatSorcarAgent("test")
        agent._chat_id = "test31r"
        agent.work_dir = str(repo)

        wt_work = agent._try_setup_worktree(repo, str(repo))
        assert wt_work is not None

        wt = agent._wt
        assert wt is not None

        (wt.wt_dir / "agent_file.txt").write_text("agent work\n")
        GitWorktreeOps.commit_all(wt.wt_dir, "agent changes")

        hooks_dir = repo / ".git" / "hooks"
        hooks_dir.mkdir(parents=True, exist_ok=True)
        hook = hooks_dir / "pre-commit"
        hook.write_text("#!/bin/sh\nexit 1\n")
        hook.chmod(0o755)

        warning = agent.commit_and_merge()
        assert agent._wt is not None, "the branch must be kept after MERGE_FAILED"
        assert GitWorktreeOps.branch_exists(repo, wt.branch)

        assert "conflict" not in warning.lower(), (
            f"BUG-31 NOT fixed: message reports a conflict: {warning}"
        )
        assert "commit failed" in warning.lower(), (
            f"BUG-31 NOT fixed: message doesn't mention commit failure: {warning}"
        )
        assert "--no-verify" in warning, (
            f"BUG-31 NOT fixed: no --no-verify suggestion: {warning}"
        )

        hook.unlink()
        if GitWorktreeOps.branch_exists(repo, wt.branch):
            GitWorktreeOps.delete_branch(repo, wt.branch)


@pytest.mark.usefixtures("temp_db")
class TestBug33Fix:
    """BUG-33 FIX: copy_dirty_state mirrors a file whose name git would
    C-quote in plain ``git status --porcelain`` output.
    """

    def setup_method(self) -> None:
        self._tmpdir = tempfile.mkdtemp()

    def teardown_method(self) -> None:
        shutil.rmtree(self._tmpdir, ignore_errors=True)

    def test_non_ascii_filename_copied(self) -> None:
        """BUG-33 FIX: File with non-ASCII name IS copied to worktree."""
        repo = make_repo(Path(self._tmpdir) / "repo")

        _git("config", "core.quotePath", "true", cwd=repo)

        non_ascii_name = "café.txt"
        non_ascii_file = repo / non_ascii_name
        non_ascii_file.write_text("content of café\n")

        status = _git("status", "--porcelain", "-uall", cwd=repo)
        assert status.stdout.strip(), "sanity: git status shows the new file"

        wt_dir = Path(self._tmpdir) / "wt"
        wt_dir.mkdir()
        _git("worktree", "add", "-b", "test-wt", str(wt_dir), cwd=repo)

        result = GitWorktreeOps.copy_dirty_state(repo, wt_dir)
        assert result is True, "Should return True (dirty state was copied)"

        wt_file = wt_dir / non_ascii_name
        assert wt_file.exists(), (
            "BUG-33 NOT fixed: non-ASCII file was NOT copied to worktree"
        )
        assert wt_file.read_text() == "content of café\n"

        _git("worktree", "remove", str(wt_dir), "--force", cwd=repo)
        _git("worktree", "prune", cwd=repo)
        _git("branch", "-D", "test-wt", cwd=repo)
