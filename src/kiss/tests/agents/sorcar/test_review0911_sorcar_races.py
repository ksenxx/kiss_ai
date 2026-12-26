# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Regression tests for the 2026-09-11 sorcar concurrency review.

Five findings from a read-only audit of ``src/kiss/agents/sorcar``
(finding 3 concerned the in-process fan-out engine, which no longer
exists: ``run_parallel`` is N daemon sub-tasks, each with its own
persisted usage, so there is no abandoned-child usage to reclaim):

1. Normal worktree merges ran the multi-command stash → checkout →
   squash → commit → pop transaction on the shared main worktree under
   only the process-local ``repo_lock``; a second PROCESS (whose
   failure paths run ``git reset --hard HEAD``) could wipe the staged
   merge.  The cross-process ``kiss-reclaim.lock`` flock must cover
   normal merges too.
2. ``persistence._RWLock`` stranded ``_readers`` / ``_pending_writers``
   / ``_writer`` when a ``KeyboardInterrupt`` (the server injects one
   at arbitrary bytecode boundaries to stop a task) landed after the
   state was published but before the cleanup ``try/finally`` was
   entered, permanently wedging all persistence operations.
3. (removed with the fan-out engine)
4. Journal replay was not exactly-once: a crash after the event batch
   committed but before the claimed snapshot file was unlinked made
   the next replayer insert the same events again under fresh seqs.
5. Multiple claimed journal snapshots were replayed in
   ``.consumed-<pid>-<uuid>`` filename order, not chronological order,
   inverting event order in the transcript.

Everything here is real: real threads with real injected exceptions,
real git repos and OS processes holding a real ``flock``, a real
SQLite database and real journal snapshot files.  Nothing is mocked
or patched.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import FrameType
from typing import Any

import pytest

import kiss.agents.sorcar.persistence as persistence
from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.git_worktree import _git
from kiss.core.file_lock import lock_exclusive
from kiss.tests.agents.sorcar import rwlock_probe
from kiss.tests.agents.sorcar.conftest import (
    event_texts,
    flock_held_by_peer,
    make_repo,
    reclaim_lock_path,
    wait_for_frame,
)

# ---------------------------------------------------------------------------
# Finding 2: _RWLock vs. asynchronously injected KeyboardInterrupt
# ---------------------------------------------------------------------------

_ACQUIRE_TIMEOUT_S = 5.0


def _waiting_on_condition(frame: FrameType) -> bool:
    """Whether *frame* is a ``threading.Condition.wait`` (a blocked pending writer)."""
    return frame.f_code is threading.Condition.wait.__code__


def _run_victim_with_injection(
    acquire: Any, nth_line_event: int, release_when_waiting: threading.Event | None = None,
) -> bool:
    """Acquire *lock* in a real thread, raising KeyboardInterrupt at the
    *nth* traced line event of the ACQUISITION phase in persistence.py.

    This delivers a real exception at an exact Python line boundary —
    the same arbitrary-boundary delivery the server's
    ``PyThreadState_SetAsyncExc`` stop performs, made deterministic.
    Counting stops once the lock body has been entered, so only the
    acquisition windows (the ones the audit demonstrated) are swept.

    Args:
        acquire: ``lock.read_lock`` or ``lock.write_lock``.
        nth_line_event: 1-based acquisition line event to interrupt at.
        release_when_waiting: Set once the victim has ended or blocks
            in the condition wait as a real pending writer, or ``None``.

    Returns:
        Whether the counter was reached (False: the acquisition ran to
        completion first, i.e. every window has been swept).
    """
    module_file = persistence.__file__
    counter = {"n": 0}
    entered = {"done": False}

    def tracer(frame: Any, event: str, arg: Any) -> Any:
        if entered["done"]:
            return None
        if event == "line" and frame.f_code.co_filename == module_file:
            counter["n"] += 1
            if counter["n"] == nth_line_event:
                raise KeyboardInterrupt("injected stop")
        return tracer

    def run() -> None:
        sys.settrace(tracer)
        try:
            with acquire():
                entered["done"] = True
        except KeyboardInterrupt:
            pass
        finally:
            sys.settrace(None)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    if release_when_waiting is not None:
        try:
            wait_for_frame(thread, _waiting_on_condition)
        finally:
            release_when_waiting.set()
    thread.join(timeout=_ACQUIRE_TIMEOUT_S * 4)
    assert not thread.is_alive(), (
        f"victim wedged with injection at line event {nth_line_event}"
    )
    return counter["n"] >= nth_line_event


def _sweep_injection_points(acquire_name: str) -> None:
    """Inject KeyboardInterrupt at EVERY acquisition line boundary.

    For each injection point a fresh ``_RWLock`` acquisition runs in a
    real thread; afterwards the lock must still be fully usable by new
    readers and writers.  The sweep stops at the first injection point
    the acquisition no longer reaches (it completed uninterrupted).
    """
    for nth in range(1, 200):
        lock = persistence._RWLock()
        injected = _run_victim_with_injection(getattr(lock, acquire_name), nth)
        # The message must not read the occupancy: that takes the very
        # condition a wedged victim may still hold.
        assert rwlock_probe.usable(lock, _ACQUIRE_TIMEOUT_S), (
            f"_RWLock permanently wedged by a KeyboardInterrupt "
            f"delivered at line event {nth} of {acquire_name}"
        )
        if not injected:
            return
    pytest.fail("sweep never reached an uninterrupted acquisition")


@pytest.mark.filterwarnings("error::pytest.PytestUnraisableExceptionWarning")
class TestRWLockAsyncInterrupt:
    """Finding 2: no interrupt boundary may strand _RWLock state.

    The ``filterwarnings`` marker also fails the test when a token's
    weakref callback (``_drop_reader_ref`` / ``_drop_writer_ref``) raises
    after an injected stop: a stop landing before the ``set.add`` left
    the weakref's hash uncached, so ``set.discard`` on the dead ref
    raised ``TypeError: weak object has gone away`` as an unraisable
    exception.
    """

    def test_read_lock_survives_interrupt_at_every_boundary(self) -> None:
        """A reader stopped at any line boundary leaks no reader count."""
        _sweep_injection_points("read_lock")

    def test_write_lock_survives_interrupt_at_every_boundary(self) -> None:
        """A writer stopped at any line boundary leaks no writer state."""
        _sweep_injection_points("write_lock")

    def test_contended_write_lock_survives_interrupt(self) -> None:
        """A writer interrupted while WAITING behind a live reader leaks
        no ``_pending_writers`` count (covers the wait-loop windows)."""
        for nth in range(1, 200):
            lock = persistence._RWLock()
            release_reader = threading.Event()
            reader_in = threading.Event()

            def hold_read() -> None:
                with lock.read_lock():
                    reader_in.set()
                    release_reader.wait(timeout=_ACQUIRE_TIMEOUT_S * 4)

            holder = threading.Thread(target=hold_read, daemon=True)
            holder.start()
            assert reader_in.wait(timeout=_ACQUIRE_TIMEOUT_S)

            try:
                injected = _run_victim_with_injection(lock.write_lock, nth, release_reader)
            finally:
                release_reader.set()
                holder.join(timeout=_ACQUIRE_TIMEOUT_S)
            assert not holder.is_alive(), f"the reader never left at line event {nth}"
            assert rwlock_probe.usable(lock, _ACQUIRE_TIMEOUT_S), (
                f"contended write_lock wedged at line event {nth}"
            )
            if not injected:
                return
        pytest.fail("sweep never reached an uninterrupted acquisition")

    def test_token_refs_compare_by_identity_for_ne_too(self) -> None:
        """``!=`` on the lock's token refs agrees with ``==`` (identity).

        ``_TokenRef`` overrides ``__hash__``/``__eq__`` with identity
        semantics but used to inherit ``weakref.ref.__ne__``, which
        compares REFERENTS: two distinct refs to one live token were
        neither ``==`` nor ``!=``.  The refs come from two real nested
        readers so the lock's own registration path is exercised.
        """
        lock = persistence._RWLock()
        with lock.read_lock(), lock.read_lock():
            first, second = lock._reader_refs
            assert first != second and not (first == second)
            assert first == first and not (first != first)
            token = first()
            assert token is not None
            twin = persistence._TokenRef(token)
            assert twin() is token
            assert twin != first and not (twin == first)
            assert twin not in lock._reader_refs


# ---------------------------------------------------------------------------
# Findings 4 & 5: journal replay exactly-once + chronological ordering
# ---------------------------------------------------------------------------


def _journal_row(task_id: str, text: str, timestamp: float) -> str:
    """Return one serialized journal line for *task_id*."""
    return json.dumps({
        "task_id": task_id,
        "event_json": json.dumps({"type": "text", "text": text}),
        "timestamp": timestamp,
        "origin_db_path": str(persistence._DB_PATH),
    }) + "\n"


_CRASHED_EXIT_STATUS = 77
"""The crashed replayer's deliberate status, unlike a traceback's 1."""

_CRASHED_REPLAYER_SCRIPT = """
import json
import os
import sys

from kiss.agents.sorcar import persistence

snapshot = sys.argv[1]
batch = []
with open(snapshot, encoding="utf-8") as stream:
    for line in stream.read().splitlines():
        record = json.loads(line)
        batch.append((
            str(record["task_id"]),
            str(record["event_json"]),
            float(record["timestamp"]),
            str(record["origin_db_path"]),
        ))
# The first half of _replay_journal_snapshot: commit the batch with
# its exactly-once marker, then die before the os.unlink — the exact
# crash window under test.
persistence._write_event_batch(batch, replay_marker=os.path.basename(snapshot))
os._exit(int(sys.argv[2]))
"""


class TestJournalReplayExactlyOnce:
    """Finding 4: a committed-then-unremoved snapshot must not replay."""

    def test_snapshot_surviving_its_commit_is_not_replayed_again(
        self, redirected_kiss_dir: Path,
    ) -> None:
        """A real second process replays the claimed snapshot up to and
        including the database commit, then dies (``os._exit``) before
        the snapshot unlink — the exact crash window.  The next replay
        in this process must remove the file WITHOUT inserting the
        events again."""
        task_id, _chat = persistence._add_task("exactly-once task")
        sidecar = Path(
            persistence._failed_events_path(str(persistence._DB_PATH)),
        )
        snapshot = sidecar.with_name(sidecar.name + ".consumed-4242-cafe")
        snapshot.write_text(_journal_row(task_id, "only once", 10.0), "utf-8")

        crashed = subprocess.run(
            [
                sys.executable, "-c", _CRASHED_REPLAYER_SCRIPT,
                str(snapshot), str(_CRASHED_EXIT_STATUS),
            ],
            env={**os.environ, "KISS_HOME": str(redirected_kiss_dir)},
            capture_output=True, text=True, timeout=120,
        )
        assert crashed.returncode == _CRASHED_EXIT_STATUS, crashed.stderr
        assert snapshot.exists(), "the crashed replayer must leave the file"
        assert event_texts(task_id) == ["only once"]

        persistence._replay_failed_events()

        assert event_texts(task_id) == ["only once"], (
            "a snapshot that had already committed was replayed again: "
            "journal replay is not exactly-once across a crash between "
            "the database commit and the snapshot unlink"
        )
        assert not snapshot.exists(), "the recovered snapshot must be removed"

    def test_marker_is_pruned_and_replay_still_works_later(
        self, redirected_kiss_dir: Path,
    ) -> None:
        """After a fully successful replay the marker row is pruned, and
        a NEW snapshot that reuses the same claimed name (PID + random
        UUID collision across daemon generations) still replays."""
        task_id, _chat = persistence._add_task("marker prune task")
        sidecar = Path(
            persistence._failed_events_path(str(persistence._DB_PATH)),
        )
        snapshot = sidecar.with_name(sidecar.name + ".consumed-7-beef")
        snapshot.write_text(_journal_row(task_id, "first", 1.0), "utf-8")
        persistence._replay_failed_events()

        db = persistence._get_db()
        left = db.execute("SELECT COUNT(*) FROM replayed_journals").fetchone()
        assert left[0] == 0, "replay marker not pruned after the unlink"

        snapshot.write_text(_journal_row(task_id, "second", 2.0), "utf-8")
        persistence._replay_failed_events()
        assert event_texts(task_id) == ["first", "second"]


class TestJournalSnapshotOrdering:
    """Finding 5: snapshots must replay oldest-first by age, not name."""

    def test_snapshots_replay_in_chronological_order(
        self, redirected_kiss_dir: Path,
    ) -> None:
        """An older snapshot whose ``<pid>-<uuid>`` name sorts AFTER a
        newer one must still replay first, so its events get the lower
        seqs.  The names below lexicographically invert the real ages
        (``1000-a…`` < ``9000-f…``), exactly the inversion a dead
        high-PID replayer plus a later low-PID replayer produces."""
        task_id, _chat = persistence._add_task("ordering task")
        sidecar = Path(
            persistence._failed_events_path(str(persistence._DB_PATH)),
        )
        older = sidecar.with_name(
            sidecar.name + ".consumed-9000-ffffffffffff",
        )
        newer = sidecar.with_name(
            sidecar.name + ".consumed-1000-aaaaaaaaaaaa",
        )
        older.write_text(_journal_row(task_id, "older event", 100.0), "utf-8")
        newer.write_text(_journal_row(task_id, "newer event", 200.0), "utf-8")
        # Ages set outright, seconds apart: coarse filesystems can give
        # two quick writes one mtime.
        now = time.time()
        os.utime(older, (now - 20, now - 20))
        os.utime(newer, (now - 10, now - 10))
        assert older.stat().st_mtime < newer.stat().st_mtime

        persistence._replay_failed_events()

        assert event_texts(task_id) == ["older event", "newer event"], (
            "journal snapshots were replayed in filename order, not "
            "chronological order: newer events received lower seqs"
        )


# ---------------------------------------------------------------------------
# Finding 1: normal merges must hold the cross-process repository flock
# ---------------------------------------------------------------------------


def _waiting_on_flock(frame: FrameType) -> bool:
    """Whether *frame* is ``lock_exclusive`` between two probes of a held flock."""
    return frame.f_code is lock_exclusive.__code__


def _merge(agent: ChatSorcarAgent, outcome: list[object]) -> None:
    """Run the real merge; append its message or the exception it raised."""
    try:
        outcome.append(agent.merge())
    except BaseException as exc:  # reported by the asserting test
        outcome.append(exc)


class TestMergeHoldsCrossProcessLock:
    """Finding 1: ``_do_merge`` must serialize against other processes."""

    def test_merge_blocks_while_another_process_holds_the_repo_flock(
        self,
    ) -> None:
        """A second OS process holding ``kiss-reclaim.lock`` — as a
        reclaimer or another Sorcar merge does for its whole staged
        transaction — must block this process's merge until released.
        Without the flock the merge runs concurrently and the peer's
        failure-path ``git reset --hard`` can wipe its staged work."""
        with tempfile.TemporaryDirectory() as tmp:
            repo = make_repo(Path(tmp) / "repo", {"f.txt": "f0\n"})
            agent = ChatSorcarAgent("review0911-merge-lock")
            agent.work_dir = str(repo)
            assert agent.create_worktree().startswith("Created worktree ")
            assert agent._wt is not None
            (agent._wt.wt_dir / "agent.txt").write_text("agent change\n")
            _git("add", "-A", cwd=agent._wt.wt_dir)
            result = _git("commit", "-m", "agent work", cwd=agent._wt.wt_dir)
            assert result.returncode == 0, result.stderr

            outcome: list[object] = []
            merger = threading.Thread(target=_merge, args=(agent, outcome), daemon=True)
            with flock_held_by_peer(reclaim_lock_path(repo)):
                merger.start()
                assert wait_for_frame(merger, _waiting_on_flock, timeout=60), (
                    f"merge ended without waiting for the held flock: {outcome!r}"
                )
                assert not outcome, (
                    "merge() completed while another process held the "
                    "cross-process repository lock: normal merges do "
                    "not take the flock that serializes multi-command "
                    "main-worktree transactions between processes"
                )
            merger.join(timeout=60)
            assert not merger.is_alive(), "merge never finished after the release"
            assert len(outcome) == 1 and isinstance(outcome[0], str), outcome
            assert (repo / "agent.txt").exists(), outcome
