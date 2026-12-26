# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Audit 2026-10-19 (F4): every ``repo_lock`` taker is stoppable and every flock wait is bounded.

* S2-1 — ``_do_merge``, ``_discard_one`` and the ``GitWorktreeOps`` task-thread
  paths used to park in the untimed C-level ``RLock.acquire()`` while
  another tab's merge held ``repo_lock`` for minutes, so the daemon's
  Stop (an injected ``KeyboardInterrupt``) reached them only when the
  holder released.  They now acquire through ``locked_call``, which
  acquires in short slices; the shape of each test
  is ``test_conc1018_f_repo_lock_stop.py``: a holder thread keeps the
  lock until the test releases it, the blocked thread is stopped once
  its stack shows it waiting for that lock and must end while the
  holder still holds it.
* S4-1 — ``_reclaim_process_lock`` and ``_file_lock`` waited without
  limit in the kernel's ``flock``; a wedged other process hung the
  waiter and nothing could stop it.  The wait is now polled (so a Stop
  lands) and bounded by ``PROCESS_LOCK_TIMEOUT_SECONDS`` with a clear
  ``KISSError``.  A real child process holds the flock here.
* S4-3 — ``_git_stdout_head`` read git's stdout with a plain ``read``,
  which a descendant that left git's process group (``setsid``) kept
  open past the watchdog kill; and a git that could not start raised
  out of it.  A git alias starting such a descendant (it ends once the
  test creates its release file) shows the read giving up
  ``PIPE_GIVE_UP_SECONDS`` after the kill, and an empty
  ``PATH`` shows the "no output" return.
* D2-1 — a re-entrant sliced ``locked_call`` (the thread already
  owns the ``RLock``) used to enter its ``try`` before acquiring, so a
  Stop landing between the two made the ``finally`` release the OUTER
  hold (no ``RuntimeError``: the recursion count just dropped to 0).
  It now runs the critical section directly when the thread owns the
  lock.  A ``sys.setprofile`` hook raises the interrupt as the lock's
  ``acquire`` is called and a second thread checks the outer hold
  survived.
"""

from __future__ import annotations

import contextlib
import functools
import os
import select
import shlex
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from types import CodeType, FrameType
from typing import Any

import pytest

from kiss.agents.sorcar import git_worktree
from kiss.agents.sorcar.git_worktree import (
    GitWorktree,
    GitWorktreeOps,
    _git_common_dir,
    _git_stdout_head,
    _reclaim_process_lock,
    repo_lock,
)
from kiss.agents.sorcar.sorcar_agent import SorcarAgent
from kiss.core.file_lock import lock_exclusive
from kiss.core.kiss_error import KISSError
from kiss.core.locked import locked_call
from kiss.core.processes import PIPE_GIVE_UP_SECONDS
from kiss.server.task_runner import inject_keyboard_interrupt
from kiss.tests.agents.sorcar.conftest import make_repo
from kiss.tests.conftest import posix_only, seed_worktree, wait_for

# A safety bound only: every holder is released by the test.
_HOLD_SECONDS = 60.0


def waits_in(
    thread: threading.Thread, code: CodeType, matching: Callable[[dict[str, Any]], bool],
) -> bool:
    """Whether *thread*'s stack has a frame running *code* whose locals are *matching*."""
    assert thread.ident is not None
    frame = sys._current_frames().get(thread.ident)
    while frame is not None:
        if frame.f_code is code and matching(dict(frame.f_locals)):
            return True
        frame = frame.f_back
    return False


def probing(lock_path: Path, frame_locals: dict[str, Any]) -> bool:
    """A *matching* of :func:`waits_in` on ``lock_exclusive``: it polls *lock_path*."""
    name = getattr(frame_locals.get("target"), "name", None)
    return isinstance(name, str) and os.path.realpath(name) == os.path.realpath(lock_path)


def _taking(lock: object, frame_locals: dict[str, Any]) -> bool:
    """A *matching* of :func:`waits_in` on ``locked_call``: it takes *lock*."""
    return frame_locals.get("lock") is lock


@pytest.fixture
def repo() -> Iterator[Path]:
    with tempfile.TemporaryDirectory() as tmp:
        yield make_repo(Path(tmp) / "repo", branch="master").resolve()


def _hold_lock(repo: Path, held: threading.Event, release: threading.Event) -> None:
    """Tab A: the merge's conflict resolver, running under ``repo_lock``."""
    lock = repo_lock(repo)
    lock.acquire()
    try:
        held.set()
        release.wait(_HOLD_SECONDS)
    finally:
        lock.release()


def _run_until_stopped(taker: Callable[[], object], outcome: dict[str, object]) -> None:
    """Tab B: a ``repo_lock`` taker on the same repository."""
    try:
        outcome["result"] = taker()
    except KeyboardInterrupt:
        outcome["stopped_at"] = time.monotonic()


def _assert_stop_lands(
    repo: Path,
    taker: Callable[[], object],
    release: Callable[[], None],
    code: CodeType,
    matching: Callable[[dict[str, Any]], bool],
) -> None:
    """Run *taker* on a thread; stop it once it waits in *code* (:func:`waits_in`).

    The holder keeps the lock until *release*, which runs on every exit.
    """
    outcome: dict[str, object] = {}
    blocked = threading.Thread(target=_run_until_stopped, args=(taker, outcome), daemon=True)
    blocked.start()
    try:
        waiting = functools.partial(waits_in, blocked, code, matching)
        assert wait_for(waiting, 30), f"the taker never waited for the lock: {outcome}"
        t_inject = time.monotonic()
        assert blocked.ident is not None
        assert inject_keyboard_interrupt(blocked.ident) == 1
        blocked.join(timeout=10)
        assert not blocked.is_alive(), "the Stop did not land while the lock was held"
    finally:
        release()
        blocked.join(timeout=10)
    assert "result" not in outcome, outcome
    stopped_at = outcome["stopped_at"]
    assert isinstance(stopped_at, float)
    assert stopped_at - t_inject < 2.0, f"Stop took {stopped_at - t_inject:.1f}s"
    # The interrupted taker left the lock free (no leaked hold).
    lock = repo_lock(repo)
    assert lock.acquire(blocking=False)
    lock.release()


def _pending_worktree(repo: Path) -> tuple[SorcarAgent, GitWorktree]:
    """An agent with one real worktree pending on *repo*."""
    wt_dir = repo.parent / "wt"
    assert GitWorktreeOps.create(repo, "kiss/wt-f4", wt_dir)
    agent = SorcarAgent("audit1019-f4-tab-b")
    agent.work_dir = str(repo)
    wt = GitWorktree(repo_root=repo, branch="kiss/wt-f4", original_branch="master", wt_dir=wt_dir)
    seed_worktree(agent, wt)
    return agent, wt


def _takers(repo: Path) -> dict[str, Callable[[], object]]:
    """Every ``repo_lock`` taker a task thread reaches, keyed by name."""
    agent, wt = _pending_worktree(repo)
    return {
        "_do_merge": functools.partial(agent._do_merge, wt),
        "_discard_one": functools.partial(agent._discard_one, wt),
        "create": functools.partial(
            GitWorktreeOps.create, repo, "kiss/wt-f4b", repo.parent / "wt2",
        ),
        "reattach": functools.partial(GitWorktreeOps.reattach, repo, wt.branch, wt.wt_dir),
        "remove": functools.partial(GitWorktreeOps.remove, repo, wt.wt_dir),
        "prune": functools.partial(GitWorktreeOps.prune, repo),
        "_append_info_line": functools.partial(
            GitWorktreeOps._append_info_line, repo, "exclude", "/f4-probe",
        ),
        "sweep_orphaned_state": functools.partial(GitWorktreeOps.sweep_orphaned_state, repo),
        "reclaim_orphaned_worktrees": functools.partial(
            GitWorktreeOps.reclaim_orphaned_worktrees, repo,
        ),
    }


@pytest.mark.parametrize(
    "name",
    [
        "_do_merge", "_discard_one", "create", "reattach", "remove", "prune",
        "_append_info_line", "sweep_orphaned_state", "reclaim_orphaned_worktrees",
    ],
)
def test_stop_lands_while_blocked_on_another_tabs_repo_lock(repo: Path, name: str) -> None:
    taker = _takers(repo)[name]
    held, release = threading.Event(), threading.Event()
    holder = threading.Thread(target=_hold_lock, args=(repo, held, release), daemon=True)
    holder.start()
    assert held.wait(5)

    def release_holder() -> None:
        release.set()
        holder.join(timeout=5)

    _assert_stop_lands(
        repo, taker, release_holder, locked_call.__code__,
        functools.partial(_taking, repo_lock(repo)),
    )


# --- S4-1: the cross-process flock wait is bounded and interruptible ---

_FLOCK_HOLDER = """
import fcntl, select, sys
handle = open(sys.argv[1], "a+")
fcntl.flock(handle, fcntl.LOCK_EX)
print("held", flush=True)
select.select([sys.stdin], [], [], float(sys.argv[2]))
"""


@contextlib.contextmanager
def flock_held_by_child(lock_path: Path) -> Iterator[Callable[[], None]]:
    """Hold *lock_path* in another process (another Sorcar) until released.

    Yields the release: it closes the child's stdin, on which the child
    waits at most ``_HOLD_SECONDS``, and reaps the child (killing it after
    10 s).  Every exit of the block releases; the child's readiness is
    awaited for 30 s at most.
    """
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        [sys.executable, "-c", _FLOCK_HOLDER, str(lock_path), str(_HOLD_SECONDS)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    )
    release = functools.partial(_end_child, proc)
    try:
        assert proc.stdout is not None
        assert select.select([proc.stdout], [], [], 30)[0], "the child never took the lock"
        assert proc.stdout.readline().strip() == "held"
        yield release
    finally:
        release()


def _end_child(proc: subprocess.Popen[str]) -> None:
    """Let the child of :func:`flock_held_by_child` end; reap it and close its pipes."""
    assert proc.stdin is not None and proc.stdout is not None
    proc.stdin.close()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=10)
    proc.stdout.close()


@posix_only("fcntl.flock held by a child process")
def test_reclaim_lock_held_by_another_process_raises_after_the_bound(
    repo: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    git_common = _git_common_dir(repo)
    assert git_common is not None
    lock_path = git_common / "kiss-reclaim.lock"
    monkeypatch.setattr(git_worktree, "PROCESS_LOCK_TIMEOUT_SECONDS", 1.0)
    with flock_held_by_child(lock_path):
        t0 = time.monotonic()
        with pytest.raises(KISSError, match="kiss-reclaim.lock.*another Sorcar process"):
            with _reclaim_process_lock(repo):
                pass
        assert 1.0 <= time.monotonic() - t0 < 5.0
    # Released by the child: the lock is taken at once and the normal path runs.
    t0 = time.monotonic()
    with _reclaim_process_lock(repo):
        pass
    assert time.monotonic() - t0 < 1.0


@posix_only("fcntl.flock held by a child process")
def test_stop_lands_while_waiting_for_another_processes_flock(repo: Path) -> None:
    """``GitWorktreeOps.create`` on a task thread, blocked by another process's flock."""
    git_common = _git_common_dir(repo)
    assert git_common is not None
    lock_path = git_common / "kiss-reclaim.lock"
    taker = functools.partial(GitWorktreeOps.create, repo, "kiss/wt-f4c", repo.parent / "wt3")
    with flock_held_by_child(lock_path) as release:
        _assert_stop_lands(
            repo, taker, release, lock_exclusive.__code__,
            functools.partial(probing, lock_path),
        )


# --- S4-3: ``_git_stdout_head`` cannot be held open by a stray descendant ---

_SESSION_LEADER = """
import os, sys, time
os.setsid()
sys.stdout.write("hello\\n")
sys.stdout.flush()
deadline = time.monotonic() + float(sys.argv[2])
while not os.path.exists(sys.argv[1]) and time.monotonic() < deadline:
    time.sleep(0.05)
"""


@posix_only("setsid and SIGKILL")
def test_stdout_head_gives_up_on_a_pipe_held_by_a_descendant_in_its_own_session(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = tmp_path / "leader.py"
    script.write_text(_SESSION_LEADER)
    # The leader ends once this file exists: no signal goes to a pid it may no longer own.
    release = tmp_path / "leader.release"
    alias = "!" + " ".join(
        shlex.quote(a) for a in (sys.executable, str(script), str(release), "60")
    )
    monkeypatch.setattr(git_worktree, "_GIT_TIMEOUT_SECONDS", 1.0)
    t0 = time.monotonic()
    try:
        text, truncated = _git_stdout_head(
            "-c", f"alias.hang={alias}", "hang", cwd=repo, max_bytes=1000,
        )
    finally:
        release.touch()
    elapsed = time.monotonic() - t0
    assert (text, truncated) == ("hello", True)
    assert 1.0 <= elapsed < 1.0 + PIPE_GIVE_UP_SECONDS + 4.0, f"read held for {elapsed:.1f}s"


def test_stdout_head_without_git_on_the_path_reports_no_output(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    empty = tmp_path / "empty-bin"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    assert _git_stdout_head("status", cwd=repo, max_bytes=100) == ("", False)
    assert GitWorktreeOps.staged_diff(repo) == ""


# --- D2-1: a Stop before a re-entrant acquire must not release the outer hold ---

def _interrupt_at_acquire(lock: threading.RLock, frame: FrameType, event: str, arg: Any) -> None:
    """Profile hook: ``KeyboardInterrupt`` as *lock*'s ``acquire`` is called, before it runs."""
    if event == "c_call" and getattr(arg, "__self__", None) is lock:
        if arg.__name__ == "acquire":
            raise KeyboardInterrupt


def _inner() -> str:
    return "ran"


def _try_take(lock: threading.RLock, outcome: dict[str, bool]) -> None:
    outcome["taken"] = lock.acquire(blocking=False)
    if outcome["taken"]:
        lock.release()


def _other_thread_can_take(lock: threading.RLock) -> bool:
    outcome: dict[str, bool] = {}
    probe = threading.Thread(target=_try_take, args=(lock, outcome), daemon=True)
    probe.start()
    probe.join(timeout=5)
    return outcome["taken"]


def _outer(lock: threading.RLock, outcome: dict[str, object]) -> None:
    """The outer critical section: a nested take, with a Stop landing before its acquire."""
    previous = sys.getprofile()
    sys.setprofile(functools.partial(_interrupt_at_acquire, lock))
    try:
        outcome["inner"] = locked_call(lock, _inner)
    except KeyboardInterrupt:
        outcome["stopped"] = True
    finally:
        sys.setprofile(previous)
    # Still inside the outer hold: no other thread may take the lock.
    outcome["leaked"] = _other_thread_can_take(lock)


def test_stop_before_a_reentrant_acquire_keeps_the_outer_hold(repo: Path) -> None:
    lock = repo_lock(repo)
    outcome: dict[str, object] = {}
    locked_call(lock, _outer, lock, outcome)
    assert outcome["leaked"] is False, outcome
    assert outcome.get("inner") == "ran", outcome
    assert _other_thread_can_take(lock)
