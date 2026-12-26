# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Audit 2026-10-30, slice S3: ``git_worktree.py`` / ``merge_conflict_resolver.py`` fixes.

F1  A Stop (``KeyboardInterrupt``) landing inside
    ``begin_conflicted_merge`` after git applied the conflicting change
    left the user's checkout conflicted: ``resolve_merge_conflict``
    called it before entering the ``try`` whose handler restores the
    tree.
F2  ``git status --porcelain`` honours ``status.showUntrackedFiles=no``,
    so the user's untracked files were invisible to every clean/dirty
    decision: ``stash_if_dirty`` skipped the stash, and a merge
    resolution that was stopped ran ``git clean -fd`` over them.
F3  ``git commit -F -`` honours ``commit.cleanup=strip``: message lines
    starting with ``#`` were dropped, a message made only of such lines
    aborted the commit, and a squash merge stamped the task's prompt and
    result a second time because the branch HEAD's copy had lost its
    ``###`` heading.
F4  ``sweep_orphaned_state`` deleted a pending task branch whose
    worktree directory was already removed but whose merge had not run
    yet: one of a live agent of this process (``exclude_branches``) or
    one owned by another live process (its owner stamp).

The Stop is landed with a :class:`Pause` matcher that raises
``KeyboardInterrupt`` at the entry of a function of the real code path,
which is where the runner's asynchronously injected Stop can land;
nothing is replaced.  Real git repositories, real git config and
a real second process otherwise.
"""

from __future__ import annotations

import functools
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from types import CodeType
from typing import Any

import pytest

from kiss.agents.sorcar import git_worktree, merge_conflict_resolver
from kiss.agents.sorcar.commit_message import fallback_commit_message
from kiss.agents.sorcar.git_worktree import (
    _WORKTREE_SUBDIR,
    GitWorktree,
    GitWorktreeOps,
    MergeResult,
)
from kiss.agents.sorcar.merge_conflict_resolver import (
    MergeAgentRunner,
    resolve_merge_conflict,
    run_merge_sea,
)
from kiss.core import tool_interrupt
from kiss.core.processes import kill_process_tree, popen_process_group, run_process_group
from kiss.tests.agents.sorcar.conftest import HERMETIC_GIT, make_repo
from kiss.tests.agents.sorcar.conftest import git as _git
from kiss.tests.conftest import source_pinned_env
from kiss.tests.server.pause import Pause


def _make_repo(path: Path) -> Path:
    make_repo(path, {"f.txt": "a\nb\nc\n"})
    GitWorktreeOps.prepare_repo(path)
    return path


@pytest.fixture
def repo() -> Iterator[Path]:
    tmp = tempfile.mkdtemp(prefix="audit1030-s3-")
    try:
        yield _make_repo(Path(tmp) / "repo")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _new_worktree(repo: Path) -> tuple[str, Path]:
    """Create a task worktree the way a task does; return its branch and directory."""
    branch = GitWorktreeOps.new_task_branch(repo)
    wt_dir = repo / _WORKTREE_SUBDIR / branch.replace("/", "_")
    assert GitWorktreeOps.create(repo, branch, wt_dir)
    return branch, wt_dir


def _conflicting_worktree(repo: Path) -> GitWorktree:
    """A task worktree that edited line b of ``f.txt`` while the user edited it on main."""
    baseline = _git(repo, "rev-parse", "HEAD").strip()
    branch, wt_dir = _new_worktree(repo)
    (wt_dir / "f.txt").write_text("a\nB-agent\nc\n")
    assert GitWorktreeOps.commit_all(wt_dir, "agent work")
    (repo / "f.txt").write_text("a\nB-user\nc\n")
    _git(repo, "commit", "-qam", "user work")
    return GitWorktree(
        repo_root=repo,
        branch=branch,
        original_branch="main",
        wt_dir=wt_dir,
        baseline_commit=baseline,
    )


class _StopOnce:
    """A :class:`Pause` matcher raising the runner's Stop the first time the caller enters.

    Only the thread that built it is stopped.  With *injected* the Stop is
    delivered the way the stop watchdog delivers it (``inject_async_exception``).
    """

    def __init__(self, injected: bool) -> None:
        self._injected = injected
        self._thread = threading.current_thread()
        self.fired = False

    def __call__(self, frame_locals: dict[str, Any]) -> bool:
        if self.fired or threading.current_thread() is not self._thread:
            return False
        self.fired = True
        if not self._injected:
            raise KeyboardInterrupt("Stop")
        tool_interrupt.inject_async_exception(threading.get_ident(), KeyboardInterrupt)
        return False


def _no_merge_agent(parent_agent: Any, prompt: str, repo: Path) -> None:
    """The merge agent of a test whose Stop lands before the agent is started."""
    pytest.fail("the Stop landed too late: the merge agent was started")


def _idle_merge_agent(parent_agent: Any, prompt: str, repo: Path) -> None:
    """A merge agent that leaves the conflict as it found it."""


def _stopped_merge_agent(parent_agent: Any, prompt: str, repo: Path) -> None:
    """A merge agent the runner's Stop lands in."""
    raise KeyboardInterrupt("Stop")


def _resolve_with_stop_at(
    code: CodeType,
    wt: GitWorktree,
    run_agent: MergeAgentRunner = run_merge_sea,
    injected: bool = False,
) -> None:
    """Run ``resolve_merge_conflict`` with a Stop landing at the entry of *code*."""
    stop = _StopOnce(injected)
    with Pause(code, stop), pytest.raises(KeyboardInterrupt):
        resolve_merge_conflict(None, wt, "change line b", "changed line b", run_agent)
    assert stop.fired, "the Stop never landed"


def _stop_as_the_index_hook_runs(frame_locals: dict[str, Any]) -> bool:
    """A :class:`Pause` matcher on ``_git``: the runner's Stop lands as the index hook is run."""
    if "post-index-change" in frame_locals.get("args", ()):
        raise KeyboardInterrupt("Stop")
    return False


# --- F1 -----------------------------------------------------------------


def test_stop_inside_begin_conflicted_merge_restores_the_checkout(repo: Path) -> None:
    """A Stop after git applied the conflicting change leaves a clean checkout."""
    wt = _conflicting_worktree(repo)
    head = GitWorktreeOps.head_sha(repo)

    # Git is told to run the ``post-index-change`` hook inside
    # ``begin_conflicted_merge``, right after the merge wrote the conflict
    # into the tree and the index.
    with Pause(git_worktree._git.__code__, _stop_as_the_index_hook_runs):
        with pytest.raises(KeyboardInterrupt):
            resolve_merge_conflict(None, wt, "change line b", "changed line b", _no_merge_agent)

    assert GitWorktreeOps.status_porcelain(repo) == ""
    assert (repo / "f.txt").read_text() == "a\nB-user\nc\n"
    assert GitWorktreeOps.head_sha(repo) == head
    assert GitWorktreeOps.branch_exists(repo, wt.branch), "the task's work must survive"


@pytest.mark.parametrize("run_agent", [_idle_merge_agent, _stopped_merge_agent])
@pytest.mark.parametrize(
    ("target", "injected"),
    [
        # Raised as the rollback is entered: nothing is taken back yet.
        (GitWorktreeOps.abort_conflicted_merge, False),
        # Injected once the rollback has taken the merge's record and put
        # the files back, the index still to go: a second rollback would
        # find nothing to take back.
        (GitWorktreeOps._index_taken_back, True),
    ],
)
def test_stop_in_the_rollback_of_an_unresolved_merge_restores_the_checkout(
    repo: Path, run_agent: MergeAgentRunner, target: Any, injected: bool,
) -> None:
    """The merge is taken back whole before the Stop goes on, whichever exit rolls it back.

    Sweep 2026-12-13, S7-1: the rollback of a merge the agent left
    unresolved ran outside the guarded region, and one cut after it
    had taken the merge's record left the conflict in the checkout.
    """
    wt = _conflicting_worktree(repo)
    head = GitWorktreeOps.head_sha(repo)

    _resolve_with_stop_at(target.__code__, wt, run_agent, injected)

    assert GitWorktreeOps.status_porcelain(repo) == ""
    assert (repo / "f.txt").read_text() == "a\nB-user\nc\n"
    assert GitWorktreeOps.head_sha(repo) == head
    assert repo not in git_worktree._conflicted_merges
    assert GitWorktreeOps.branch_exists(repo, wt.branch), "the task's work must survive"


def _user_picks_elsewhere(branch: str, parent_agent: Any, prompt: str, repo: Path) -> None:
    """A merge agent during whose run the user leaves the branch for a conflicting cherry-pick."""
    _git(repo, "checkout", "-qf", "-b", "user-side")
    run_process_group(  # conflicts, so it exits nonzero
        ["git", "-C", str(repo), "cherry-pick", branch], 60, env={**os.environ, **HERMETIC_GIT},
    )


@pytest.mark.parametrize("stopped", [False, True])
def test_a_rollback_that_refused_is_not_run_again_by_a_stop(repo: Path, stopped: bool) -> None:
    """A checkout that left the merge's branch keeps the user's cherry-pick, Stop or not.

    Sweep 2026-12-13, S7-R2: the Stop held back while the rollback
    refused (another branch is checked out) started the rollback again,
    which no longer knew of the merge, or of its branch, and ended the
    user's cherry-pick.
    """
    wt = _conflicting_worktree(repo)
    run_agent = functools.partial(_user_picks_elsewhere, wt.branch)

    if stopped:
        _resolve_with_stop_at(
            GitWorktreeOps.abort_conflicted_merge.__code__, wt, run_agent, injected=True,
        )
    else:
        result = resolve_merge_conflict(None, wt, "change line b", "changed line b", run_agent)
        assert result == MergeResult.CONFLICT

    assert GitWorktreeOps.current_branch(repo) == "user-side"
    assert (repo / ".git" / "CHERRY_PICK_HEAD").is_file()
    assert GitWorktreeOps.status_porcelain(repo) == "UU f.txt"


# --- F2 -----------------------------------------------------------------


def test_untracked_files_count_as_dirty_with_show_untracked_files_no(repo: Path) -> None:
    """``status.showUntrackedFiles=no`` does not hide the user's new files from the stash."""
    _git(repo, "config", "status.showUntrackedFiles", "no")
    (repo / "notes.txt").write_text("mine\n")

    assert GitWorktreeOps.status_porcelain(repo) == "?? notes.txt"
    assert GitWorktreeOps.has_uncommitted_changes(repo)
    assert GitWorktreeOps.stash_if_dirty(repo) is True
    assert not (repo / "notes.txt").exists()
    assert GitWorktreeOps.stash_pop(repo)
    assert (repo / "notes.txt").read_text() == "mine\n"


def test_stopped_merge_resolution_keeps_untracked_files_with_show_untracked_files_no(
    repo: Path,
) -> None:
    """The restore after a stopped merge agent does not ``git clean`` the user's files."""
    _git(repo, "config", "status.showUntrackedFiles", "no")
    wt = _conflicting_worktree(repo)
    (repo / "notes.txt").write_text("mine\n")

    _resolve_with_stop_at(merge_conflict_resolver.run_merge_sea.__code__, wt)

    assert (repo / "notes.txt").read_text() == "mine\n"
    assert (repo / "f.txt").read_text() == "a\nB-user\nc\n"
    assert GitWorktreeOps.status_porcelain(repo) == "?? notes.txt"


# --- F3 -----------------------------------------------------------------


def test_commit_keeps_hash_lines_with_commit_cleanup_strip(repo: Path) -> None:
    """``commit.cleanup=strip`` does not drop message lines starting with ``#``."""
    _git(repo, "config", "commit.cleanup", "strip")
    (repo / "f.txt").write_text("changed\n")
    GitWorktreeOps.stage_all(repo)
    message = "#42 fix the parser\n\n# Summary\nkept line\n"

    assert GitWorktreeOps.commit_staged(repo, message)

    assert _git(repo, "log", "-1", "--format=%B").rstrip("\n") == message.rstrip("\n")


def test_commit_of_hash_only_message_succeeds_with_commit_cleanup_strip(repo: Path) -> None:
    """A message made only of ``#`` lines is committed, not rejected as empty."""
    _git(repo, "config", "commit.cleanup", "strip")
    (repo / "f.txt").write_text("changed\n")
    GitWorktreeOps.stage_all(repo)

    assert GitWorktreeOps.commit_staged(repo, "# Release notes")

    assert _git(repo, "log", "-1", "--format=%B").strip() == "# Release notes"
    assert GitWorktreeOps.status_porcelain(repo) == ""


def test_squash_merge_stamps_task_metadata_once_with_commit_cleanup_strip(
    repo: Path,
) -> None:
    """The merge commit carries the prompt and the Markdown result once, heading kept.

    The squash merge re-stamps the branch HEAD's message only when it does
    not already end with the task's blocks; a stored copy that lost its
    ``### Summary`` line no longer matched and was stamped a second time.
    """
    _git(repo, "config", "commit.cleanup", "strip")
    baseline = _git(repo, "rev-parse", "HEAD").strip()
    branch, wt_dir = _new_worktree(repo)
    prompt, result = "fix the bug", "<h3>Summary</h3><p>Did it.</p>"
    (wt_dir / "f.txt").write_text("fixed\n")
    assert GitWorktreeOps.commit_all(wt_dir, fallback_commit_message(prompt, result))

    merged = GitWorktreeOps.squash_merge_from_baseline(
        repo, branch, baseline, user_prompt=prompt, task_result=result,
    )

    assert merged == MergeResult.SUCCESS
    message = _git(repo, "log", "-1", "--format=%B")
    assert message.count("User prompt:") == 1, message
    assert "### Summary" in message, message
    assert (repo / "f.txt").read_text() == "fixed\n"


# --- F4 -----------------------------------------------------------------


def test_sweep_keeps_an_excluded_branch_whose_worktree_was_removed(repo: Path) -> None:
    """A live agent's branch between worktree removal and merge is not debris."""
    branch, wt_dir = _new_worktree(repo)
    GitWorktreeOps.remove(repo, wt_dir)  # what ``_finalize_worktree`` does before the merge

    assert GitWorktreeOps.sweep_orphaned_state(repo, exclude_branches={branch}) == 0
    assert GitWorktreeOps.branch_exists(repo, branch)
    # Once no live agent claims it, the same branch is debris again.
    assert GitWorktreeOps.sweep_orphaned_state(repo) == 1
    assert not GitWorktreeOps.branch_exists(repo, branch)


_PEER = textwrap.dedent("""
    import os, sys
    from pathlib import Path
    from kiss.agents.sorcar.git_worktree import _WORKTREE_SUBDIR, GitWorktreeOps
    repo, ready = Path(sys.argv[1]), Path(sys.argv[2])
    branch = GitWorktreeOps.new_task_branch(repo)
    wt_dir = repo / _WORKTREE_SUBDIR / branch.replace("/", "_")
    if not GitWorktreeOps.create(repo, branch, wt_dir):
        sys.exit("the worktree was not created")
    GitWorktreeOps.remove(repo, wt_dir)
    ready.with_suffix(".tmp").write_text(branch)
    os.replace(ready.with_suffix(".tmp"), ready)
    sys.stdin.readline()  # ends at the parent's line or at EOF
""")


def _wait_for_ready(peer: subprocess.Popen[str], ready: Path) -> str:
    """The branch *peer* published in *ready*, waited for at most 60 s while it lives."""
    deadline = time.monotonic() + 60
    while not ready.exists():
        assert peer.poll() is None, f"the peer exited with {peer.returncode}"
        assert time.monotonic() < deadline, "the peer never published its branch"
        time.sleep(0.05)
    return ready.read_text()


def test_sweep_keeps_a_live_peer_process_branch_whose_worktree_was_removed(
    repo: Path,
) -> None:
    """Another live process's branch between worktree removal and merge is not debris."""
    ready = repo.parent / "peer-ready"
    peer = popen_process_group(
        [sys.executable, "-c", _PEER, str(repo), str(ready)],
        stdin=subprocess.PIPE, text=True, env=source_pinned_env(),
    )
    assert peer.stdin is not None
    try:
        branch = _wait_for_ready(peer, ready)
        assert branch.startswith("kiss/wt-"), branch

        assert GitWorktreeOps.sweep_orphaned_state(repo) == 0
        assert GitWorktreeOps.branch_exists(repo, branch)

        peer.stdin.write("done\n")
        peer.stdin.close()
        assert peer.wait(timeout=60) == 0
    finally:
        peer.stdin.close()
        if peer.poll() is None:
            kill_process_tree(peer)
            peer.wait(timeout=30)
    # Its owner is gone: the branch is plumbing debris now.
    assert GitWorktreeOps.sweep_orphaned_state(repo) == 1
    assert not GitWorktreeOps.branch_exists(repo, branch)
