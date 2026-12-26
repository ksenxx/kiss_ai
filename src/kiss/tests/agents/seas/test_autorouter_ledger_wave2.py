"""Concurrent first writers of the autorouter routing ledger.

``log_decision`` creates ``$KISS_HOME/MODEL_DECISIONS.md`` with its table
header the first time a row is logged.  Two first writers that both saw the
ledger missing used to both write the header, and the second ``write_text``
truncated the row the first had already appended.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.seas import tier_routing
from kiss.core.file_lock import lock_exclusive
from kiss.scripts.sync_kiss_notes import LOCK_SECONDS

WRITERS = 8
ROUNDS = 40


def _log_after_barrier(barrier: threading.Barrier, index: int, results: list[str]) -> None:
    """Wait for every writer, then log one decision whose unit names *index*."""
    barrier.wait(timeout=30)
    results[index] = tier_routing.log_decision(f"unit-{index}", "small", "m", "r")


def _race_first_writers(home: Path) -> list[str]:
    """Run :data:`WRITERS` concurrent first ``log_decision`` calls on a fresh *home*.

    Returns:
        The ledger's lines after every writer finished.
    """
    os.environ["KISS_HOME"] = str(home)
    barrier = threading.Barrier(WRITERS)
    results = [""] * WRITERS
    threads = [
        threading.Thread(target=_log_after_barrier, args=(barrier, i, results))
        for i in range(WRITERS)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
        assert not thread.is_alive()
    assert results == [f"logged to {home / tier_routing.LEDGER_NAME}"] * WRITERS, results
    names = sorted(p.name for p in home.iterdir())
    assert names == [tier_routing.LEDGER_NAME], names
    return (home / tier_routing.LEDGER_NAME).read_text(encoding="utf-8").splitlines()


def _race_every_round(root: str) -> None:
    """Race the first writers :data:`ROUNDS` times, each round on a fresh home under *root*.

    The body of :func:`_racing_child`'s process, which sets ``KISS_HOME`` for good and where
    pytest rewrites no assertion: a failed one names what it read.
    """
    header = tier_routing.LEDGER_HEADER.splitlines()
    for round_index in range(ROUNDS):
        lines = _race_first_writers(Path(root) / f"home-{round_index}")
        assert lines[: len(header)] == header, lines
        assert lines.count(header[0]) == 1, lines
        rows = lines[len(header) :]
        units = sorted(row.split(" | ")[2] for row in rows)
        assert units == sorted(f"unit-{i}" for i in range(WRITERS)), lines


def _note_a_retried_lock(ledger: tuple[int, int], marker: Path, tries: dict[int, int],
                         event: str, args: tuple[Any, ...]) -> None:
    """An audit hook: create *marker* once a thread tries the lock of *ledger* a second time.

    *ledger* is the file's ``(st_dev, st_ino)``, its lock ``flock`` or, on Windows,
    ``msvcrt.locking``.  A writer tries the lock again only after a try failed, so the
    marker means a writer is polling a held lock.
    """
    if event not in ("fcntl.flock", "msvcrt.locking"):
        return
    status = os.fstat(args[0])
    if (status.st_dev, status.st_ino) == ledger:
        thread = threading.get_ident()
        tries[thread] = tries.get(thread, 0) + 1
        if tries[thread] == 2:
            marker.touch()


def _race_noting_the_round_1_lock(root: str) -> None:
    """Run :func:`_race_every_round` on *root*, creating ``root/lock-tried`` at a round-1 retry.

    The marker is made when a writer of the second round tries its ledger's
    lock for the second time (:func:`_note_a_retried_lock`), as it does when the
    first try found the lock held: the writer polls that lock from then on.
    """
    status = (Path(root) / "home-1" / tier_routing.LEDGER_NAME).stat()
    marker, ledger = Path(root) / "lock-tried", (status.st_dev, status.st_ino)
    sys.addaudithook(partial(_note_a_retried_lock, ledger, marker, {}))
    _race_every_round(root)


@contextmanager
def _racing_child(root: Path, body: str = "_race_every_round") -> Iterator[subprocess.Popen[bytes]]:
    """Run *body* (a function of this module) on *root* in a child interpreter for the block.

    A writer that never gets the ledger lock is a thread nothing can stop: in the
    pytest process it outlived its failed test and kept the interpreter from exiting.
    The child owns the writers instead: it is killed (when it still runs) and reaped as
    the block ends, however it ends.  It exits with 0 when every assertion of every
    round held; a failed one is on its stderr, which is pytest's.
    """
    code = f"import sys; from {__name__} import {body}; {body}(sys.argv[1])"
    child = subprocess.Popen([sys.executable, "-c", code, str(root)])
    try:
        yield child
    finally:
        child.kill()
        child.wait(timeout=30)


def test_concurrent_first_writers_keep_one_header_and_every_row(tmp_path: Path) -> None:
    """Racing first writers leave the header once, first, followed by all their rows."""
    with _racing_child(tmp_path) as child:
        assert child.wait(timeout=300) == 0


def test_writers_stuck_on_the_ledger_lock_die_with_their_child(tmp_path: Path) -> None:
    """Writers that wait for the ledger lock end with the block that owns their child.

    The second round's ledger is locked here before the child starts: past its first
    round, the child's writers poll that lock until the child is killed.  The child
    is killed once one of them has tried that lock twice (``lock-tried``) and it still
    runs (a writer polls for ``LOCK_SECONDS`` before it gives up).
    """
    stuck = (tmp_path / "home-1" / tier_routing.LEDGER_NAME).resolve()
    stuck.parent.mkdir()
    stuck.write_text(tier_routing.LEDGER_HEADER, encoding="utf-8")
    with stuck.open("a", encoding="utf-8") as held:
        assert lock_exclusive(held, blocking=False)
        with _racing_child(tmp_path, "_race_noting_the_round_1_lock") as child:
            deadline = time.monotonic() + 120
            while not (tmp_path / "lock-tried").exists():
                assert child.poll() is None, "the child ended before it reached the held lock"
                assert time.monotonic() < deadline, "no writer of the child reached the lock"
                time.sleep(0.02)
            assert child.poll() is None
    assert child.returncode not in (None, 0)  # killed, then reaped: none of its writers is left
    assert stuck.read_text(encoding="utf-8") == tier_routing.LEDGER_HEADER


def test_a_writer_gives_up_a_ledger_that_stays_locked_at_the_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A writer polls a ledger that stays locked for ``LOCK_SECONDS``, then says so.

    On Windows too, where the wait was that of ``msvcrt.locking(LK_LOCK)``: ten tries
    a second apart, then its ``Resource deadlock avoided``.
    """
    monkeypatch.setenv("KISS_HOME", str(tmp_path))
    ledger = tmp_path / tier_routing.LEDGER_NAME
    ledger.write_text(tier_routing.LEDGER_HEADER, encoding="utf-8")
    with ledger.open("a", encoding="utf-8") as held:
        assert lock_exclusive(held, blocking=False)
        started = time.monotonic()
        result = tier_routing.log_decision("unit", "small", "m", "r")
        waited = time.monotonic() - started
    locked = f"still locked by another process after {LOCK_SECONDS} s"
    assert result == f"Error: cannot append to {ledger}: {locked}" and waited >= LOCK_SECONDS
    assert ledger.read_text(encoding="utf-8") == tier_routing.LEDGER_HEADER
