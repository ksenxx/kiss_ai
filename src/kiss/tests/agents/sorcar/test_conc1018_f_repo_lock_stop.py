# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A Stop reaches a task blocked on another tab's ``repo_lock`` in ``create_worktree``.

Tab A merges a worktree whose conflict resolver runs for minutes under
``repo_lock(repo)``; tab B calls ``create_worktree`` on the same
repository and parks in the lock's ``acquire``.  The daemon stops B by
injecting ``KeyboardInterrupt`` (``inject_keyboard_interrupt``), which
CPython delivers only at a bytecode check point: a thread inside the
untimed C-level ``RLock.acquire()`` reaches none until A releases.
``_try_setup_worktree`` now acquires in short slices, so the injected
Stop lands within one slice.

The test is the same shape with real threads: the holder thread keeps
the repository's lock until the test releases it; the blocked thread runs
``SorcarAgent._try_setup_worktree``; the interrupt is injected once that
thread was seen asking ``locked_call`` for the lock a second time (its
first slice ended with the lock still held) and it must end while the
holder still holds the lock.  Before the fix there is no second ask, and
the thread ends only after the release.
"""

from __future__ import annotations

import tempfile
import threading
from functools import partial
from pathlib import Path

from kiss.agents.sorcar.git_worktree import repo_lock
from kiss.agents.sorcar.sorcar_agent import SorcarAgent
from kiss.core.locked import locked_call
from kiss.server.task_runner import inject_keyboard_interrupt
from kiss.tests.agents.sorcar.conftest import make_repo
from kiss.tests.agents.sorcar.stop_target import StopTarget
from kiss.tests.server.pause import CallSeen


def _make_repo(path: Path) -> Path:
    return make_repo(path, {"README.md": "x\n"})


def _hold_lock(
    lock: threading.RLock, held: threading.Event, release: threading.Event,
    expired: threading.Event,
) -> None:
    """Tab A: the merge's conflict resolver, running under ``repo_lock``.

    *expired* is set when the hold ended on its 60 s cap instead of the test's release.
    """
    if not lock.acquire(timeout=5):
        return  # the test then fails on ``held.wait``
    try:
        held.set()
        if not release.wait(60):
            expired.set()
    finally:
        lock.release()


def test_stop_lands_while_blocked_on_another_tabs_repo_lock() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        repo = _make_repo(Path(tmp) / "repo").resolve()
        agent = SorcarAgent("conc1018-f-tab-b")
        agent.work_dir = str(repo)
        lock = repo_lock(repo)
        held, release, expired = threading.Event(), threading.Event(), threading.Event()
        holder = threading.Thread(
            target=_hold_lock, args=(lock, held, release, expired), daemon=True
        )
        # Tab B: ``create_worktree`` on the same repository.
        blocked = StopTarget(partial(agent._try_setup_worktree, repo, str(repo)))
        holder.start()
        try:
            assert held.wait(5)
            # Only B takes this repository's lock through ``locked_call``.
            with CallSeen(locked_call.__code__, type(lock).acquire, lock) as asks:
                blocked.start()
                assert asks.seen.wait(30)
                asks.seen.clear()
                # A second ask: a whole slice went by with the lock A's, B is in the wait.
                assert asks.seen.wait(30)
            assert blocked.deliver(inject_keyboard_interrupt) == 1
            blocked.join(timeout=10)
            assert not blocked.is_alive()
        finally:
            release.set()
            holder.join(timeout=5)
            if blocked.ident is not None:
                blocked.join(timeout=5)
        # B had ended before A was released: the Stop landed in the wait.
        assert not holder.is_alive()
        assert not expired.is_set(), "the holder let go on its 60 s cap, not on release"
        assert isinstance(blocked.raised, KeyboardInterrupt), (blocked.result, blocked.raised)
        assert not agent._wts
        # The interrupted taker left the lock free (no leaked hold).
        assert lock.acquire(blocking=False)
        lock.release()
