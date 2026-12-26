# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Exclusive inter-process file locks that work on POSIX and Windows.

``fcntl`` does not exist on Windows, so a module that imports it at the
top level cannot even be imported there — and because ``kiss.core.base``
imports ``model_info``, one such import made the whole package unusable
on Windows.  Every ``flock`` user goes through this module instead:
``fcntl.flock`` on POSIX, ``msvcrt.locking`` on Windows.  Both are
advisory, per-open-file locks released automatically when the file is
closed or the process dies, so callers keep their existing
open-lock-work-unlock-close shape.

The lock is not reentrant across separate opens on either platform.
"""

from __future__ import annotations

import errno
import functools
import os
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import IO

try:
    import fcntl
except ImportError:  # pragma: no cover — Windows has no fcntl
    fcntl = None  # type: ignore[assignment]
try:
    import msvcrt  # type: ignore[import-not-found]
except ImportError:  # POSIX has no msvcrt
    msvcrt = None  # type: ignore[assignment]

# Windows locks a byte range rather than the whole file; the first byte
# is the range every locker agrees on (it may lie beyond the end of an
# empty lock file, which Windows allows).
_WINDOWS_LOCK_BYTES = 1
# ``msvcrt.locking`` errnos that mean "another holder has it": EACCES
# for the ``LK_NBLCK`` probe, EDEADLK (Windows' EDEADLOCK, the same
# value 36) for ``LK_LOCK``'s own timeout.  ``errno.EDEADLOCK`` is only
# defined where the C library has that alias — Linux and Windows, not
# macOS — so naming it here made ``import kiss`` fail on a Mac.
# Any other errno (EBADF for a closed descriptor, EINVAL) is a caller
# bug and propagates, as it does on POSIX.
_WINDOWS_CONTENDED_ERRNOS = (errno.EACCES, errno.EDEADLK)
# How often a polled wait re-probes the lock.
_POLL_INTERVAL = 0.05
# ``open()``'s opener for a lock file: created private to the user.  A C
# callable, so no bytecode (no check point for a task's Stop) runs between
# the descriptor's creation and the file object that owns and closes it.
_open_private = functools.partial(os.open, mode=0o600)


def _fileno(target: int | IO[str] | IO[bytes]) -> int:
    return target if isinstance(target, int) else target.fileno()


def _try_lock(fd: int) -> bool:
    """Probe the lock once without waiting; ``True`` when it is now held."""
    if fcntl is not None:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        return True
    if msvcrt is not None:  # pragma: no cover — Windows-only branch
        os.lseek(fd, 0, os.SEEK_SET)
        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, _WINDOWS_LOCK_BYTES)  # pyright: ignore[reportAttributeAccessIssue]
        except OSError as e:
            if e.errno in _WINDOWS_CONTENDED_ERRNOS:
                return False
            raise
        return True
    return True  # pragma: no cover — platform without either primitive


def lock_exclusive(
    target: int | IO[str] | IO[bytes],
    blocking: bool = True,
    timeout: float | None = None,
    between_probes: Callable[[], None] | None = None,
) -> bool:
    """Take an exclusive advisory lock on the open file *target*.

    Args:
        target: A file descriptor or an open file object.  The lock
            belongs to that open file and is released by :func:`unlock`,
            by closing it, or by the process ending.
        blocking: Whether to wait for another holder to release the
            lock.  ``False`` gives up immediately instead.
        timeout: With *blocking*, the most seconds to wait; ``None``
            waits without limit.  Every wait polls the non-blocking
            lock every ``_POLL_INTERVAL`` instead of blocking in the
            kernel, the last time when *timeout* runs out (the sleep
            before that probe is cut to what is left of it): a holder
            that wedged costs the waiter at most
            *timeout*, and a task Stop (a ``KeyboardInterrupt`` injected
            into the waiting thread, which a blocking ``flock`` would
            hold off until the lock is granted) lands between two
            probes.  Windows always polls this way: ``LK_LOCK`` sleeps
            a full second between each of its ten internal attempts, so
            a holder that kept the lock for a millisecond still cost
            every waiter one second (two cron jobs finishing together
            took over 2 s to record their results).
        between_probes: Called after each probe of a wait that found
            the lock held, or ``None``; what it raises ends the wait,
            for a waiter whose Stop is an event it has to look at.

    Returns:
        ``True`` when the lock is held.  ``False`` only when *blocking*
        is ``False`` and another process holds the lock.  On a platform
        with neither ``fcntl`` nor ``msvcrt`` the lock is a no-op and
        ``True`` is returned.

    Raises:
        TimeoutError: When the last probe, made once *timeout* has
            elapsed, still finds the lock held by another process.  A
            waiter kept from running past its deadline (a stopped
            process, a signal handler in its thread) makes that probe
            when it wakes and takes a lock that is free by then, as
            ``threading.Lock.acquire(timeout=...)`` does after a slow
            handler: it never reports a lock it did not look at as
            still locked.
    """
    fd = _fileno(target)
    deadline = None if timeout is None else time.monotonic() + timeout
    while True:
        # Whether a probe is the last one is settled before it is made: a
        # waiter kept past the deadline after a probe (by *between_probes*,
        # the scheduler, a signal handler) looks at the lock once more.
        last = deadline is not None and time.monotonic() >= deadline
        if _try_lock(fd):
            return True
        if not blocking:
            return False
        if between_probes is not None:
            between_probes()
        if last:
            raise TimeoutError(f"still locked by another process after {timeout:g}s")
        wait = _POLL_INTERVAL
        if deadline is not None:
            wait = max(0.0, min(wait, deadline - time.monotonic()))
        time.sleep(wait)


def unlock(target: int | IO[str] | IO[bytes]) -> None:
    """Release the lock :func:`lock_exclusive` took on *target*.

    Args:
        target: The file descriptor or open file object that was locked.
    """
    fd = _fileno(target)
    if fcntl is not None:
        fcntl.flock(fd, fcntl.LOCK_UN)
    elif msvcrt is not None:  # pragma: no cover — Windows-only branch
        os.lseek(fd, 0, os.SEEK_SET)
        try:
            msvcrt.locking(fd, msvcrt.LK_UNLCK, _WINDOWS_LOCK_BYTES)  # pyright: ignore[reportAttributeAccessIssue]
        except OSError:
            pass


@contextmanager
def exclusive_file_lock(
    lock_path: Path, blocking: bool = True, timeout: float | None = None, parents: bool = True
) -> Iterator[bool]:
    """Hold an exclusive lock on the file at *lock_path* for the block.

    Serializes check-then-use sequences on resources shared by every
    kiss process on the machine (config files, MCP and OAuth token
    stores, the cron job store, the Chromium profile directory) across
    daemons, CLI runs, channel-agent processes and event loops; a
    ``threading`` lock cannot, since the resources live on disk.
    Creates the file (mode ``0600``, with its parent directories) when
    missing, locks it, and releases and closes it afterwards.  The lock
    file is never deleted: unlinking it would let a later opener lock a
    different inode and defeat the exclusion.

    Args:
        lock_path: The lock file to hold.
        blocking: Whether to wait for the lock.  ``False`` gives up
            immediately when another process holds it (the cron
            scheduler's overlapping-tick skip) instead of waiting.
        timeout: With *blocking*, the most seconds to wait.  The wait
            polls the non-blocking lock instead of blocking in the
            kernel, so a holder that wedged (or a lock taken from an
            executor thread the event loop can no longer cancel) costs
            the waiter at most *timeout* instead of forever.  ``None``
            waits without limit.  The wait ends with one more look at
            the lock (:func:`lock_exclusive`): a waiter that was kept
            from running past *timeout* takes a lock that is free when
            it wakes.
        parents: Whether to make the missing folders above the lock
            file's own too.  ``False`` makes that one folder at most,
            in a step that fails when the folder it is in is gone: for
            a lock under a folder that must not be brought back (a
            guest's closed store).

    Yields:
        ``True`` while the lock is held; ``False`` only when *blocking*
        is ``False`` and another process holds the lock.

    Raises:
        TimeoutError: When the last look, made once *timeout* has
            elapsed, finds the lock still held by another process.
        FileNotFoundError: Without *parents*, when the folder above the
            lock file's own is missing.
    """
    lock_path.parent.mkdir(parents=parents, exist_ok=True)
    # An append mode: the only kind that creates the file without truncating it.
    with open(lock_path, "a+b", opener=_open_private) as lock_file:
        locked = False
        try:
            try:
                locked = lock_exclusive(lock_file, blocking, timeout)
            except TimeoutError as e:
                raise TimeoutError(f"{lock_path} {e}") from None
            yield locked
        finally:
            if locked:
                unlock(lock_file)
