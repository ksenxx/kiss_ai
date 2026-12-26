# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The Stop-injection hammer only interrupts a worker that is inside *call*.

``threading._bootstrap_inner`` and ``Thread._delete`` take
``threading._active_limbo_lock`` with a plain ``with``, the same
gh-74174 check point every hammered lock has.  ``Thread.start``
returns as soon as the new thread set ``_started``, before that
``with``, so an interrupt fired right after ``start()`` could land on
the return from the limbo lock's ``__enter__``: the worker dies owning
the lock and every later ``Thread.start()``, including the hammer's
own restart of the worker, blocks for good (seen as a 180 s child
timeout of the ``sweep`` git-worktree hammer in the 2026-10-15 full run,
reproduced deterministically here by holding the limbo lock while the
worker starts).  :class:`~kiss.tests.lock_injection.Hammered` now
reports ``in_call`` only while *call* runs and
:func:`~kiss.tests.lock_injection.hammer` injects nothing otherwise.

The check runs in a child process: a leaked limbo lock would wedge the
pytest process itself.
"""

from __future__ import annotations

import subprocess
import sys
import threading
import time
from functools import partial
from types import FrameType

import pytest

from kiss.tests.lock_injection import Hammered, hammer, run_in_child


def _noop() -> None:
    """The hammered path: returns at once, so the worker is outside *call* most of the time.

    That is the worst case for the hammer: most slices find the worker
    between two calls and inject nothing, and the thread dies and
    restarts as often as it can.
    """


class _Parked:
    """A *call* that stays in progress until ``release`` is set, so ``in_call`` can be read."""

    def __init__(self) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()

    def __call__(self) -> None:
        self.entered.set()
        self.release.wait(10)


def run_child() -> None:
    """Child-process body: a starting worker is not ``in_call``; the hammer then runs clean."""
    parked = _Parked()
    worker = Hammered(parked)
    # Holding the limbo lock parks the worker on its bootstrap ``with``
    # after ``start()`` returned: exactly where an injection leaks it.
    limbo_lock: threading.RLock = getattr(threading, "_active_limbo_lock")
    try:
        with limbo_lock:
            worker.start()
            assert not worker.in_call, "a worker still in its bootstrap claims to be in call"
        assert parked.entered.wait(5.0), "the worker never reached call"
        assert worker.in_call, "a worker inside call does not claim to be in call"
    finally:
        worker.stop.set()
        parked.release.set()
        worker.join(5.0)
    assert not worker.is_alive()
    hammer(_noop, {})
    # Starting one more thread proves the limbo lock is still free.
    tail = threading.Thread(target=_noop, daemon=True)
    tail.start()
    tail.join(5.0)
    assert not tail.is_alive()


def test_hammer_injects_only_inside_call() -> None:
    """The hammer leaves ``threading._active_limbo_lock`` free: threads still start after it."""
    run_in_child(__name__, "run_child()", 120)


class _MomentaryHolder(threading.Thread):
    """A thread the hammer does not stop: it holds *lock* until a moment after the check began.

    The MCP manager's loop was such a thread in the Linux full run of 2026-11-22 (load
    average 85): it was still running the ``_forget_orphan`` callbacks the hammered
    ``_reap_straggler`` had queued, each under ``MCPManager._lock``, when the hammer read
    that lock once and reported it leaked, though the hammered path never takes it.
    """

    def __init__(self, lock: threading.RLock) -> None:
        super().__init__(daemon=True)
        self.lock = lock
        self.held = threading.Event()
        self.checking = threading.Event()

    def run(self) -> None:
        with self.lock:
            self.held.set()
            # No deadline: an expiry would let the leak check pass on a free
            # lock.  The caller's finally sets the event, and the parent
            # bounds this child process.
            self.checking.wait()
            time.sleep(0.2)


def _call() -> None:
    """The hammered path: the sleep keeps the worker inside *call* for most slices.

    So the hammer is over in about as many slices as it has interrupts to deliver.
    """
    time.sleep(0.001)


def _note_the_check(holder: _MomentaryHolder, frame: FrameType, event: str, arg: object) -> None:
    """Profile hook: tell *holder* that the hammer's leak check is taking its lock."""
    if event == "c_call" and getattr(arg, "__self__", None) is holder.lock:
        holder.checking.set()


def run_momentary_holder() -> None:
    """Child-process body: a lock another thread holds for a moment at the check is no leak.

    The holder takes the lock before the hammer starts and lets it go only a moment after
    the hammer's leak check of it began, so the check passes only by waiting for it.
    """
    lock = threading.RLock()
    holder = _MomentaryHolder(lock)
    holder.start()
    try:
        assert holder.held.wait(5.0), "the holder never took the lock"
        sys.setprofile(partial(_note_the_check, holder))
        try:
            hammer(_call, {"held for a moment": lock})
        finally:
            sys.setprofile(None)
        assert holder.checking.is_set(), "the hammer never checked the held lock"
    finally:
        holder.checking.set()
        holder.join(5.0)
    assert not holder.is_alive()


def test_a_lock_another_thread_holds_for_a_moment_is_not_leaked() -> None:
    """The hammer waits for a lock that a thread it does not stop still holds for a moment."""
    run_in_child(__name__, "run_momentary_holder()", 120)


class _FailsOnce:
    """A hammered path that turns its tenth interrupt into a ``RuntimeError``."""

    def __init__(self) -> None:
        self.calls = 0

    def call(self) -> None:
        """Sleep, so the interrupts land here; the tenth one surfaces as another error."""
        self.calls += 1
        try:
            time.sleep(0.001)
        except KeyboardInterrupt:
            if self.calls >= 10:
                raise RuntimeError("the hammered path failed") from None
            raise


def test_an_error_of_the_hammered_path_fails_the_hammer() -> None:
    """An exception other than the injected interrupt is re-raised, not only printed."""
    with pytest.raises(RuntimeError, match="the hammered path failed"):
        hammer(_FailsOnce().call, {})


def test_run_in_child_fails_on_a_failed_child_and_bounds_a_hung_one() -> None:
    """A child that exits non-zero fails the test with its stderr; a hung one ends at its deadline.

    The child gets the variables the caller names: the first one fails with
    ``KeyError`` without its own.
    """
    run_in_child("os", "environ['RUN_IN_CHILD_PROBE']", 60, RUN_IN_CHILD_PROBE="1")
    with pytest.raises(AssertionError, match="ZeroDivisionError"):
        run_in_child("operator", "truediv(1, 0)", 60)
    with pytest.raises(subprocess.TimeoutExpired):
        run_in_child("time", "sleep(600)", 1)
