# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Read the live occupancy of a ``persistence._RWLock`` for assertions.

The lock keeps weak references to the generator frames of its live
acquisitions; these helpers count the ones still alive, which is what
a test means by "no reader left behind" after an injected stop.
"""

from __future__ import annotations

import threading

from kiss.agents.sorcar.persistence import _RWLock


def _take_write(lock: _RWLock, results: list[bool]) -> None:
    with lock.write_lock():
        results.append(True)


def _take_read(lock: _RWLock, results: list[bool]) -> None:
    with lock.read_lock():
        results.append(True)


def usable(lock: _RWLock, timeout: float = 5.0) -> bool:
    """Return True when a fresh writer and then a fresh reader each get *lock*.

    Each probe runs in its own daemon thread given *timeout* seconds; a
    stranded reader, writer or pending writer makes one of them miss it.
    """
    results: list[bool] = []
    for take in (_take_write, _take_read):
        thread = threading.Thread(target=take, args=(lock, results), daemon=True)
        thread.start()
        thread.join(timeout=timeout)
        if thread.is_alive():
            return False
    return len(results) == 2


def readers(lock: _RWLock) -> int:
    """Return the number of live acquisitions holding read access."""
    with lock._cond:
        return sum(1 for ref in lock._reader_refs if lock._token_active(ref))


def pending_writers(lock: _RWLock) -> int:
    """Return the number of live writers waiting for the lock."""
    with lock._cond:
        return sum(1 for ref in lock._pending_refs if lock._token_active(ref))


def writer(lock: _RWLock) -> bool:
    """Return whether a live writer holds exclusive access."""
    with lock._cond:
        return lock._writer_alive()
