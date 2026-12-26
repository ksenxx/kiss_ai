# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A Stop reaches a thread waiting in :func:`kiss.core.locked.locked_call` on a held lock.

A thread parked in the untimed C-level ``RLock.acquire()`` reaches no
bytecode check point, so an injected ``KeyboardInterrupt`` (the daemon's
Stop) used to land only once the holder released, which for a merge's
conflict resolver under ``repo_lock`` can be minutes.  ``locked_call``
now acquires in ``ACQUIRE_SLICE_SECONDS`` slices: a holder keeps the lock
until the test lets go, the waiting thread is stopped once one of its
slices came back empty-handed and must end while the holder still holds
the lock, without running the critical section or leaking the lock.
"""

from __future__ import annotations

import sys
import threading
from types import FrameType
from typing import Any, cast

import pytest

from kiss.core.locked import locked_call
from kiss.core.tool_interrupt import inject_async_exception

#: Safety bound of every wait: far above one slice, so only a hang reaches it.
_BOUND = 30.0


def _hold(lock: threading.RLock | threading.Condition, held: threading.Event,
          release: threading.Event) -> None:
    """Keep *lock* until *release* is set (at most ``_BOUND`` seconds)."""
    lock.acquire()
    try:
        held.set()
        release.wait(_BOUND)
    finally:
        lock.release()


class SliceWatch:
    """A profile hook proving ``locked_call`` is in its slice loop on a held lock.

    Installed with ``sys.setprofile`` on the waiting thread, it sets
    :attr:`failed_slice` when the first ``acquire`` of the lock returns;
    while another thread holds the lock that return is a failed slice,
    so the next take is the retry.  It then removes itself.

    Attributes:
        failed_slice: Set once one timed ``acquire`` of the lock returned.
    """

    def __init__(self, lock: threading.RLock | threading.Condition) -> None:
        # A Condition's ``acquire`` is its underlying RLock's bound method.
        self._target = cast(Any, lock.acquire).__self__
        self.failed_slice = threading.Event()

    def __call__(self, frame: FrameType, event: str, arg: Any) -> None:
        """The profile callback: watch for the return of an ``acquire`` of the lock."""
        if (event == "c_return" and getattr(arg, "__self__", None) is self._target
                and arg.__name__ == "acquire"):
            sys.setprofile(None)
            self.failed_slice.set()


def _take(lock: threading.RLock | threading.Condition, watch: SliceWatch,
          ran: list[bool], stopped: list[bool]) -> None:
    """Wait for *lock* through ``locked_call``; record that a Stop ended the wait."""
    sys.setprofile(watch)
    try:
        locked_call(lock, ran.append, True)
    except KeyboardInterrupt:
        stopped.append(True)
    finally:
        sys.setprofile(None)


@pytest.mark.parametrize("make_lock", [threading.RLock, threading.Condition])
def test_stop_lands_while_another_thread_holds_the_lock(make_lock: type) -> None:
    """The injected Stop ends the wait at a slice; the holder's lock is untouched."""
    lock = make_lock()
    held, release = threading.Event(), threading.Event()
    holder = threading.Thread(target=_hold, args=(lock, held, release), daemon=True)
    watch = SliceWatch(lock)
    ran: list[bool] = []
    stopped: list[bool] = []
    taker = threading.Thread(target=_take, args=(lock, watch, ran, stopped), daemon=True)
    holder.start()
    try:
        assert held.wait(_BOUND)
        taker.start()
        assert watch.failed_slice.wait(_BOUND), "the waiter never tried the held lock"
        assert taker.ident is not None
        assert inject_async_exception(taker.ident, KeyboardInterrupt) == 1
        taker.join(_BOUND)
        assert not taker.is_alive()
        assert holder.is_alive(), "the Stop landed only once the holder released"
        assert stopped == [True] and ran == []
    finally:
        release.set()
        holder.join(_BOUND)
        if taker.ident is not None:
            taker.join(_BOUND)
    assert not holder.is_alive() and not taker.is_alive()
    assert lock.acquire(blocking=False), "the stopped waiter leaked the lock"
    lock.release()
