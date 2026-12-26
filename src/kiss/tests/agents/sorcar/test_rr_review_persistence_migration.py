# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Review fix — the seq-dedupe migration is atomic across processes.

``_init_tables_lock`` is process-LOCAL, and the connections run in
autocommit.  The old repair path (``_apply_index_ddl`` catching one
``IntegrityError``, running ``_dedupe_event_seqs`` as bare autocommit
UPDATEs, then retrying ``CREATE UNIQUE INDEX`` exactly once) therefore
had a cross-process hole: another process inserting one more duplicate
``(task_id, seq)`` row between the repair and the retry left the
database with duplicate rows AND without ``idx_ev_task_seq`` — the
migration raised and every later open kept failing the same way.

The fix (``_repair_and_create_index``) runs dedupe + index creation
inside ONE ``BEGIN IMMEDIATE`` transaction — SQLite's cross-process
write lock, which a peer's autocommit INSERT cannot interleave — and
retries the combined step a bounded number of times.

Tests use REAL child processes with their own SQLite connections
racing a REAL migration on a shared database file.  No mocks.

Branch-coverage notes for ``_repair_and_create_index``:

* the retry iterations (``attempt > 0``) and the final ``raise`` need
  the ``CREATE UNIQUE INDEX`` to fail INSIDE ``BEGIN IMMEDIATE`` right
  after ``_dedupe_event_seqs`` repaired every duplicate — the held
  write lock excludes the only actor (a concurrent writer) that could
  cause that, so those branches are unreachable without instrumenting
  the code under test; they are a bounded safety valve replacing the
  old unbounded failure mode, per policy documented here instead of
  mocked.
"""

from __future__ import annotations

import functools
import multiprocessing
import shutil
import sqlite3
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any

import kiss.agents.sorcar.persistence as th
from kiss.agents.sorcar import db_files
from kiss.tests.agents.sorcar.test_rr_area_e_persistence import _reap
from kiss.tests.conftest import wait_for
from kiss.tests.persistence_helpers import close_db, redirect_db, restore_db

_CHILD_DEADLINE_SECONDS = 120.0
"""How long a child writer runs at most when the parent never stops it."""


def _calls_from(frame: Any, function_name: str) -> bool:
    """Return whether *function_name* is on the stack of *frame*."""
    while frame is not None:
        if frame.f_code.co_name == function_name:
            return True
        frame = frame.f_back
    return False


def _busy_tracer(busy: threading.Event, frame: Any, event: str, arg: Any) -> Any:
    """Trace function: set *busy* once an index statement found the database busy.

    A statement SQLite gave up on after one busy slice raises
    ``OperationalError`` in ``_LockedCursor._wait_out_busy``, which then
    repeats it: seen under ``_apply_index_ddl``, it is the migration's
    index creation waiting for the peer's write lock.
    """
    if frame.f_code.co_name != "_wait_out_busy":
        return None
    if (
        event == "exception"
        and issubclass(arg[0], sqlite3.OperationalError)
        and _calls_from(frame, "_apply_index_ddl")
    ):
        busy.set()
    return functools.partial(_busy_tracer, busy)


def _traced_migration(busy: threading.Event, outcome: list[BaseException | None]) -> None:
    """Thread body: run the migration under :func:`_busy_tracer`; record how it ended."""
    sys.settrace(functools.partial(_busy_tracer, busy))
    try:
        th._get_db()
        outcome.append(None)
    except BaseException as exc:
        outcome.append(exc)
    finally:
        sys.settrace(None)
        th._close_thread_db()


def _plant_legacy_duplicates(db_path: Path, task_id: str, dups: int) -> None:
    """Drop the unique index and insert *dups* duplicate-seq rows.

    Reproduces the state a pre-index database is in: rows whose
    ``(task_id, seq)`` collide, and no ``idx_ev_task_seq``.
    """
    raw = db_files.connect(db_path)
    try:
        raw.execute("DROP INDEX idx_ev_task_seq")
        for i in range(dups):
            raw.execute(
                "INSERT INTO events (task_id, seq, event_json, timestamp) "
                "VALUES (?, 0, ?, ?)",
                (task_id, f'{{"type": "legacy-dup", "i": {i}}}', 2.0 + i),
            )
        raw.commit()
    finally:
        raw.close()


def _duplicate_hammer(
    db_path: str, task_id: str, stop_file: str, report_file: str, refused_file: str,
) -> None:
    """Child process: insert duplicate ``(task_id, seq)`` rows in a loop.

    A real concurrent old-version writer: its own connection, own
    autocommit INSERTs, no knowledge of the migration.  Runs until the
    parent creates *stop_file*, or for :data:`_CHILD_DEADLINE_SECONDS`
    when the parent never does.  Once ``idx_ev_task_seq`` exists the
    inserts start failing with ``IntegrityError`` — counted, expected,
    and proof the index actually blocks duplicates cross-process; the
    first one creates *refused_file*, which the parent waits for.
    """
    conn = db_files.connect(db_path, timeout=30, isolation_level=None)
    conn.execute("PRAGMA busy_timeout=30000")
    inserted = 0
    refused = 0
    deadline = time.monotonic() + _CHILD_DEADLINE_SECONDS
    try:
        while not Path(stop_file).exists() and time.monotonic() < deadline:
            try:
                conn.execute(
                    "INSERT INTO events "
                    "(task_id, seq, event_json, timestamp) "
                    "VALUES (?, 0, ?, ?)",
                    (task_id, '{"type": "hammer"}', time.time()),
                )
                inserted += 1
            except sqlite3.IntegrityError:
                refused += 1
                Path(refused_file).touch()
                if Path(stop_file).exists():  # pragma: no cover — timing
                    break
                time.sleep(0.001)
            except sqlite3.OperationalError:  # pragma: no cover — busy
                time.sleep(0.001)
    finally:
        conn.close()
        Path(report_file).write_text(f"{inserted} {refused}")


def _txn_holding_writer(
    db_path: str, task_id: str, holding_file: str, release_file: str,
) -> None:
    """Child process: hold ``BEGIN IMMEDIATE`` with an uncommitted dup.

    Signals via *holding_file* once the write lock is held, commits
    when *release_file* appears.  The parent's migration must WAIT for
    this commit and then still repair the row it just committed.  A
    parent that never releases it makes the child roll back and fail.
    """
    conn = db_files.connect(db_path, timeout=30, isolation_level=None)
    conn.execute("PRAGMA busy_timeout=30000")
    try:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(
            "INSERT INTO events (task_id, seq, event_json, timestamp) "
            "VALUES (?, 0, '{\"type\": \"late-dup\"}', 9.0)",
            (task_id,),
        )
        Path(holding_file).write_text("holding")
        deadline = time.monotonic() + _CHILD_DEADLINE_SECONDS
        while not Path(release_file).exists():
            if time.monotonic() >= deadline:  # pragma: no cover — hang guard
                conn.execute("ROLLBACK")
                raise SystemExit("never released")
            time.sleep(0.01)
        conn.execute("COMMIT")
    finally:
        conn.close()


class _MigrationRaceBase(unittest.TestCase):
    """Private database + a legacy duplicate-seq state per test."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="kiss_rr_review_mig_"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.addCleanup(restore_db, redirect_db(self.tmp / ".kiss"))
        self.task_id, _chat = th._add_task("legacy race task")
        for i in range(4):
            th._queue_chat_event({"type": "ev", "i": i}, self.task_id)
        th._flush_chat_events(self.task_id)
        close_db()
        _plant_legacy_duplicates(th._DB_PATH, self.task_id, dups=3)

    def _start(self, target: Any, *args: str) -> Any:
        """Start child *target* with *args*; it is reaped (killed if need be) before cleanup."""
        proc = multiprocessing.get_context().Process(target=target, args=args)
        proc.start()
        self.addCleanup(_reap, proc)
        return proc

    def _event_json(self) -> list[str]:
        """Return the task's ``event_json`` values in ``(seq, id)`` order."""
        db = db_files.connect(th._DB_PATH)
        try:
            rows = db.execute(
                "SELECT event_json FROM events WHERE task_id = ? ORDER BY seq, id",
                (self.task_id,),
            ).fetchall()
        finally:
            db.close()
        return [row[0] for row in rows]

    def _assert_repaired(self) -> None:
        """Index exists and every task's seqs are duplicate-free."""
        db = db_files.connect(th._DB_PATH)
        try:
            index_sql = db.execute(
                f"SELECT sql FROM {db_files.events_schema(db)}.sqlite_master "
                "WHERE type='index' AND name='idx_ev_task_seq'"
            ).fetchone()
            dup_pairs = db.execute(
                "SELECT task_id, seq, COUNT(*) FROM events "
                "GROUP BY task_id, seq HAVING COUNT(*) > 1"
            ).fetchall()
        finally:
            db.close()
        assert index_sql is not None, "idx_ev_task_seq was not created"
        self.assertIn("UNIQUE", index_sql[0].upper())
        self.assertEqual(dup_pairs, [])


class TestMigrationVsConcurrentDuplicateWriter(_MigrationRaceBase):
    """Reviewer's repro: a peer keeps inserting dups mid-migration."""

    def test_index_and_uniqueness_survive_racing_inserts(self) -> None:
        stop_file = self.tmp / "stop"
        report_file = self.tmp / "report"
        refused_file = self.tmp / "refused"
        proc = self._start(
            _duplicate_hammer, str(th._DB_PATH), self.task_id,
            str(stop_file), str(report_file), str(refused_file),
        )
        try:
            # Wait until the hammer has demonstrably landed at least one
            # pre-migration duplicate so the migration really races live
            # inserts.  (A fixed 0.3s sleep flaked under parallel-suite
            # load: the child process had not scheduled its first INSERT
            # yet and the test's `inserted > 0` assertion failed.)
            raw = db_files.connect(th._DB_PATH, timeout=30)
            try:
                deadline = time.monotonic() + 30
                while True:
                    (landed,) = raw.execute(
                        "SELECT COUNT(*) FROM events "
                        "WHERE task_id = ? AND event_json = ?",
                        (self.task_id, '{"type": "hammer"}'),
                    ).fetchone()
                    if landed > 0:
                        break
                    self.assertLess(
                        time.monotonic(), deadline,
                        "hammer never landed a pre-migration insert",
                    )
                    time.sleep(0.01)
            finally:
                raw.close()
            th._get_db()  # runs _init_tables → repair + index, atomically
            # The hammer is stopped only once the index has refused one
            # of its inserts.  (Stopped right after the migration, a
            # hammer the scheduler had kept between two inserts for the
            # length of it saw the stop file first and never tried
            # again: ``refused`` was 0 under parallel-suite load.)
            deadline = time.monotonic() + 30
            while not refused_file.exists():
                self.assertLess(
                    time.monotonic(), deadline,
                    "the index refused no insert of the hammer",
                )
                time.sleep(0.01)
        finally:
            stop_file.write_text("stop")
            proc.join(timeout=60)
        self.assertEqual(proc.exitcode, 0)
        self._assert_repaired()
        inserted, refused = map(
            int, report_file.read_text().split(),
        )
        # The writer really ran concurrently and really got refused by
        # the index afterwards (it keeps trying until told to stop).
        self.assertGreater(inserted, 0)
        self.assertGreater(refused, 0)
        # Every row the hammer landed BEFORE the index went up was
        # preserved by the resequencing repair (dedupe deletes
        # nothing): original 4 + 3 planted dups + inserted.
        self.assertEqual(len(self._event_json()), 7 + inserted)

    def test_repaired_database_replays_and_accepts_new_events(self) -> None:
        # End-to-end: after the racy repair the persistence layer is
        # fully usable — replay sees every preserved event in order
        # and new writes get fresh unique seqs.
        th._get_db()
        self._assert_repaired()
        th._queue_chat_event({"type": "after"}, self.task_id)
        th._flush_chat_events(self.task_id)
        session = th._load_chat_events_by_task_id(self.task_id)
        assert session is not None
        events = session["events"]
        assert isinstance(events, list)
        # (seq, insertion id) order: the legacy duplicates of seq 0 follow
        # the original seq 0 row in the order they were inserted.
        self.assertEqual(
            [(e["type"], e.get("i")) for e in events],
            [("ev", 0), ("legacy-dup", 0), ("legacy-dup", 1), ("legacy-dup", 2),
             ("ev", 1), ("ev", 2), ("ev", 3), ("after", None)],
        )


class TestMigrationWaitsForPeerWriteTransaction(_MigrationRaceBase):
    """Deterministic lock hand-off: dup committed just before repair."""

    def test_migration_repairs_duplicate_committed_under_peer_lock(
        self,
    ) -> None:
        before = self._event_json()
        holding_file = self.tmp / "holding"
        release_file = self.tmp / "release"
        proc = self._start(
            _txn_holding_writer, str(th._DB_PATH), self.task_id,
            str(holding_file), str(release_file),
        )
        busy = threading.Event()
        outcome: list[BaseException | None] = []
        migration = threading.Thread(
            target=_traced_migration, args=(busy, outcome), daemon=True,
        )
        try:
            self.assertTrue(wait_for(holding_file.exists, 60), "writer never took the lock")
            # The peer holds BEGIN IMMEDIATE with an uncommitted
            # duplicate.  The migration's index creation found the
            # database busy at least once; only then is the peer
            # released, so its commit lands a fresh duplicate the
            # migration must both wait for and repair.
            migration.start()
            self.assertTrue(
                busy.wait(60), "the index creation never waited for the peer's lock",
            )
        finally:
            release_file.write_text("go")
            if migration.ident is not None:
                migration.join(timeout=60)
        self.assertFalse(migration.is_alive())
        self.assertEqual(len(outcome), 1)
        if outcome[0] is not None:
            raise outcome[0]
        proc.join(timeout=60)
        self.assertEqual(proc.exitcode, 0)
        self._assert_repaired()
        # The seven rows before, and the peer's late row, each kept once.
        self.assertEqual(
            sorted(self._event_json()), sorted([*before, '{"type": "late-dup"}']),
        )


class TestRepairJoinsCallersTransaction(_MigrationRaceBase):
    """``conn.in_transaction`` branch: the legacy-migration path."""

    def test_repair_inside_existing_begin_immediate(self) -> None:
        # _migrate_old_schema_if_needed calls _apply_index_ddl inside
        # its own BEGIN IMMEDIATE; the repair must join that
        # transaction instead of nesting a second BEGIN (which sqlite
        # would refuse).
        conn = db_files.connect(
            th._DB_PATH, timeout=30, isolation_level=None,
        )
        try:
            conn.execute("PRAGMA busy_timeout=30000")
            conn.execute("BEGIN IMMEDIATE")
            th._apply_index_ddl(conn)
            self.assertTrue(conn.in_transaction)
            conn.execute("COMMIT")
        finally:
            conn.close()
        self._assert_repaired()


if __name__ == "__main__":
    unittest.main()
