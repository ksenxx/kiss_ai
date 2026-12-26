# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Audit 2026-09-24 (core): ``file_lock.exclusive_file_lock`` is the one
cross-process lock helper.

``user_config`` used to inline the open / ``lock_exclusive`` / ``try:
... finally: unlock`` dance three times (``save_config``,
``_api_keys_store_flock`` and the RC-file lock in ``save_api_key``)
while the identical helper ``exclusive_file_lock`` sat unused in
``file_lock.py``.  The three sites now use the helper, so its contract
is pinned here with real processes and real files:

* two processes doing a read-modify-write under the lock never lose an
  update (the exclusion is cross-process, not just cross-thread);
* the lock is released when the block exits, normally or by exception,
  so a later holder is not blocked forever;
* a missing parent directory of the lock file is created.
"""

from __future__ import annotations

import contextlib
import os
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from kiss.core.file_lock import exclusive_file_lock
from kiss.tests.conftest import source_pinned_env
from kiss.tests.core.test_audit1005_core_scope_a import _reap
from kiss.tests.core.test_audit1013_core_file_lock import (
    _assert_waiter_blocks_until_released,
    _take_context_manager,
)

_WORKER = r"""
import os, sys, time
from pathlib import Path
from kiss.core.file_lock import exclusive_file_lock
lock_path, counter, go = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
with exclusive_file_lock(lock_path, blocking=False) as locked:
    if locked:
        sys.exit("the lock the parent holds was free in another process")
go.with_name(f"ready-{os.getpid()}").touch()
deadline = time.monotonic() + 60
while not go.exists():
    if time.monotonic() > deadline:
        sys.exit("the start barrier timed out")
    time.sleep(0.001)
for _ in range(int(sys.argv[4])):
    with exclusive_file_lock(lock_path, timeout=60):
        value = int(counter.read_text() or "0")
        time.sleep(0.0005)  # widen the read-modify-write window
        counter.write_text(str(value + 1))
"""


def _run_workers(tmp: Path, n: int, workers: int) -> int:
    """Run *workers* processes that each increment a counter *n* times under the lock.

    The parent holds the lock until every worker has found it held from
    its own process, then lets them all go at once, so they contend from
    their first increment.
    """
    lock_path = tmp / "locks" / "counter.lock"
    counter = tmp / "counter.txt"
    counter.write_text("0")
    go = tmp / "go"
    procs: list[subprocess.Popen[str]] = []
    try:
        with exclusive_file_lock(lock_path, timeout=5):
            for _ in range(workers):
                procs.append(subprocess.Popen(
                    [sys.executable, "-c", _WORKER, str(lock_path), str(counter), str(go), str(n)],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                    env=source_pinned_env(),
                ))
            deadline = time.monotonic() + 60
            while len(list(tmp.glob("ready-*"))) < workers:
                for proc in procs:
                    assert proc.poll() is None, f"a worker exited: {proc.communicate()[1]}"
                assert time.monotonic() < deadline, "the workers did not start"
                time.sleep(0.01)
            go.touch()
        for proc in procs:
            _, err = proc.communicate(timeout=120)
            assert proc.returncode == 0, err
    finally:
        _reap(procs)
    return int(counter.read_text())


def test_two_processes_never_lose_an_increment(tmp_path: Path) -> None:
    """Cross-process read-modify-write under the lock is serialized."""
    assert _run_workers(tmp_path, n=150, workers=2) == 300


def test_lock_released_after_block_and_after_exception(tmp_path: Path) -> None:
    """A later holder is not blocked once the block exits, even by an exception."""
    lock_path = tmp_path / "x.lock"
    with exclusive_file_lock(lock_path, timeout=5):
        pass
    with pytest.raises(RuntimeError), exclusive_file_lock(lock_path, timeout=5):
        raise RuntimeError("boom")

    # The lock excludes a second holder while held and admits it afterwards,
    # promptly on every platform: Windows used to wait in
    # ``msvcrt.locking(LK_LOCK)``, which sleeps a whole second between its
    # attempts, so every contended acquisition cost ~1 s.  The quickest of
    # three handovers counts: a busy machine may wake the waiter late.
    handovers = [
        _assert_waiter_blocks_until_released(lock_path, _take_context_manager, timeout=None)
        for _ in range(3)
    ]
    assert min(handovers) < 0.5, f"the waiter took {min(handovers):.2f}s to take the free lock"
    assert lock_path.exists(), "the lock file must never be deleted"


def _stop_once_created(lock_path: Path) -> Callable:
    """Build a trace function that stops ``exclusive_file_lock`` as *lock_path* appears."""
    code = exclusive_file_lock.__wrapped__.__code__  # type: ignore[attr-defined]

    def tracer(frame: Any, event: str, arg: Any) -> Callable | None:
        if frame.f_code is not code:
            return None
        frame.f_trace_opcodes = True
        if event == "opcode" and lock_path.exists():
            # Before the first instruction after the opening call: where that
            # call's check point delivers a task's Stop.  Raising unsets the hook.
            raise KeyboardInterrupt
        return tracer

    return tracer


def _descriptors_of(path: Path) -> list[int]:
    """This process's open descriptors of the file at *path*."""
    wanted, found = os.stat(path), []
    for name in os.listdir("/dev/fd"):
        with contextlib.suppress(OSError):  # the listing's own descriptor is closed by now
            if os.path.samestat(os.fstat(int(name)), wanted):
                found.append(int(name))
    return found


@pytest.mark.skipif(not os.path.isdir("/dev/fd"), reason="lists descriptors through /dev/fd")
@pytest.mark.filterwarnings("ignore:unclosed file:ResourceWarning")  # closed by its owner
def test_stop_as_the_lock_file_is_opened_closes_its_descriptor(tmp_path: Path) -> None:
    """A Stop between the lock file's ``os.open`` and the ``try`` that closed it leaked it."""
    lock_path = tmp_path / "x.lock"
    previous = sys.gettrace()
    sys.settrace(_stop_once_created(lock_path))
    try:
        with pytest.raises(KeyboardInterrupt), exclusive_file_lock(lock_path):
            pass
    finally:
        sys.settrace(previous)
    assert _descriptors_of(lock_path) == []
    assert lock_path.stat().st_mode & 0o077 == 0, "a lock file is private to the user"
    with exclusive_file_lock(lock_path, blocking=False) as locked:
        assert locked and len(_descriptors_of(lock_path)) == 1
    assert _descriptors_of(lock_path) == []
