# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end regression tests for persistence.py concurrency findings.

Covers Fixer-1 findings:

- A1: ``_RWLock.write_lock`` leaked ``_pending_writers`` when an
  exception (e.g. an injected ``KeyboardInterrupt``) was delivered while
  blocked in ``Condition.wait()`` — starving every future reader.
- A2: invariant guard — repeated ``_stop_event_writer`` cycles under a
  concurrent producer must never run two writer threads at once and must
  preserve per-task FIFO event ordering with no event loss.
- A3: ``_maybe_reset_caches`` cleared ``_next_seq_cache`` under
  ``_caches_lock`` while ``_write_event_batch`` mutated it under
  ``_rw_lock`` only — a mid-batch clear silently dropped events whose
  batch had already passed the origin-path filter.
- A6: event-writer batch failures were logged at DEBUG, silently
  discarding events; they must surface at WARNING or higher.
- A9: ``_add_task`` stored ``str(bytes)`` reprs (``"b'...'"``) for
  model/work_dir/version instead of routing through ``_safe_str``.

All tests use real SQLite databases under a temp dir and real threads —
no mocks, patches, or fakes.
"""

from __future__ import annotations

import contextlib
import functools
import json
import logging
import threading
import time
from pathlib import Path

import pytest

import kiss.agents.sorcar.persistence as th
from kiss.agents.sorcar import db_files
from kiss.agents.sorcar.persistence import (
    _add_task,
    _flush_chat_events,
    _queue_chat_event,
)
from kiss.core.tool_interrupt import inject_async_exception
from kiss.tests.agents.sorcar import rwlock_probe
from kiss.tests.agents.sorcar.conftest import TempDbTestBase
from kiss.tests.conftest import wait_for


def _writer_pending(lock: th._RWLock) -> bool:
    """Return whether a writer waits for *lock*."""
    return rwlock_probe.pending_writers(lock) >= 1


def _batches_written() -> bool:
    """Return whether no writer waits for or holds the persistence write lock."""
    return rwlock_probe.pending_writers(th._rw_lock) == 0 and not rwlock_probe.writer(
        th._rw_lock
    )


class TestA1WriteLockInterruptLeak:
    """A1: interrupted write_lock waiter must not starve readers forever."""

    def test_interrupted_writer_does_not_starve_readers(self) -> None:
        for attempt in range(4):
            lock = th._RWLock()
            release_reader = threading.Event()
            reader_in = threading.Event()

            def hold_read(
                lk: th._RWLock = lock,
                rin: threading.Event = reader_in,
                rel: threading.Event = release_reader,
            ) -> None:
                with lk.read_lock():
                    rin.set()
                    # No timeout: only the test's finally releases the reader,
                    # so the writer cannot retire (and its ident be reused)
                    # before the injection. The reader is a daemon.
                    rel.wait()

            interrupted: list[bool] = []

            def try_write(
                lk: th._RWLock = lock, out: list[bool] = interrupted
            ) -> None:
                try:
                    with lk.write_lock():
                        pass
                except KeyboardInterrupt:
                    out.append(True)

            tr = threading.Thread(target=hold_read, daemon=True)
            tw = threading.Thread(target=try_write, daemon=True)
            tr.start()
            try:
                assert reader_in.wait(5)
                tw.start()
                assert wait_for(functools.partial(_writer_pending, lock), 10)
                assert tw.ident is not None
                assert inject_async_exception(tw.ident, KeyboardInterrupt) == 1
                tw.join(15)
                assert not tw.is_alive()
                assert interrupted == [True], "the waiting writer was not interrupted"
            finally:
                release_reader.set()
                tr.join(15)
                if tw.ident is not None:
                    tw.join(15)
            assert not tr.is_alive()

            acquired = threading.Event()

            def probe(
                lk: th._RWLock = lock, acq: threading.Event = acquired
            ) -> None:
                with lk.read_lock():
                    acq.set()

            tp = threading.Thread(target=probe, daemon=True)
            tp.start()
            assert acquired.wait(5), (
                f"attempt {attempt}: read_lock starved after interrupted "
                "write_lock — _pending_writers leaked"
            )


class TestA2SingleWriterInvariant(TempDbTestBase):
    """A2 guard: stop/start churn keeps one writer, FIFO order, no loss."""

    def test_stop_start_cycles_keep_single_writer_and_fifo_order(self) -> None:
        tid, _ = _add_task("a2 task")
        produced = 300
        peak_writers = [0]
        writer_seen = threading.Event()
        stop_sampler = threading.Event()

        def sampler() -> None:
            while not stop_sampler.is_set():
                n = sum(
                    1
                    for t in threading.enumerate()
                    if t.name == "kiss-event-writer" and t.is_alive()
                )
                peak_writers[0] = max(peak_writers[0], n)
                if n:
                    writer_seen.set()
                time.sleep(0.001)

        def producer() -> None:
            for i in range(produced):
                _queue_chat_event({"type": "e", "i": i}, tid)
                time.sleep(0.0005)

        ts = threading.Thread(target=sampler, daemon=True)
        tp = threading.Thread(target=producer, daemon=True)
        ts.start()
        try:
            tp.start()
            for _ in range(15):
                th._stop_event_writer()
                time.sleep(0.005)
            tp.join(60)
            assert not tp.is_alive()
            _flush_chat_events()
        finally:
            stop_sampler.set()
            ts.join(5)
            if tp.ident is not None:
                tp.join(60)
        assert not ts.is_alive()

        assert writer_seen.is_set(), "the sampler never saw a live event writer"
        assert peak_writers[0] <= 1, (
            "two concurrent kiss-event-writer threads observed"
        )
        db = th._get_db()
        rows = db.execute(
            "SELECT seq, event_json FROM events WHERE task_id = ? "
            "ORDER BY seq",
            (tid,),
        ).fetchall()
        idxs = [json.loads(r["event_json"])["i"] for r in rows]
        assert idxs == list(range(produced)), (
            "event loss or FIFO order violation across writer restarts"
        )


class TestA3SeqCacheClearRace(TempDbTestBase):
    """A3: DB-path flip mid-batch must not drop origin-matched events."""

    def test_db_path_flip_does_not_drop_committed_origin_events(self) -> None:
        n_tasks = 200
        tids = [_add_task(f"a3 task {i}")[0] for i in range(n_tasks)]
        _flush_chat_events()
        db1 = str(th._DB_PATH)
        db2 = str(Path(self.tmpdir) / ".kiss2" / "history.db")
        expected = 0

        for rnd in range(12):
            release = threading.Event()
            reader_in = threading.Event()

            def hold_read(
                rin: threading.Event = reader_in,
                rel: threading.Event = release,
            ) -> None:
                with th._rw_lock.read_lock():
                    rin.set()
                    rel.wait(30)

            stop_flip = threading.Event()
            flipped = threading.Event()

            def flipper(
                stop: threading.Event = stop_flip,
                done: threading.Event = flipped,
            ) -> None:
                while not stop.is_set():
                    th._maybe_reset_caches(db2)
                    th._maybe_reset_caches(db1)
                    done.set()

            tr = threading.Thread(target=hold_read, daemon=True)
            tf = threading.Thread(target=flipper, daemon=True)
            tr.start()
            try:
                assert reader_in.wait(5)
                for i, tid in enumerate(tids):
                    _queue_chat_event({"type": "e", "r": rnd, "i": i}, tid)
                expected += n_tasks
                # The writer's batch passed the origin filter and waits
                # for the write lock the reader holds.
                batch_pending = functools.partial(_writer_pending, th._rw_lock)
                assert wait_for(batch_pending, 10), "no batch reached the write lock"
                tf.start()
                assert flipped.wait(10), "the flipper never completed a flip"
                release.set()
                # Flip until the pending batches have been written.
                assert wait_for(_batches_written, 10), "the batch never got written"
            finally:
                release.set()
                stop_flip.set()
                if tf.ident is not None:
                    tf.join(10)
                tr.join(10)
            assert not tf.is_alive() and not tr.is_alive()
            th._maybe_reset_caches(db1)
            _flush_chat_events()

        raw = db_files.connect(db1)
        try:
            placeholders = ",".join("?" * len(tids))
            count = raw.execute(
                f"SELECT COUNT(*) FROM events WHERE task_id IN ({placeholders})",
                tids,
            ).fetchone()[0]
        finally:
            raw.close()
        assert count == expected, (
            f"{expected - count} origin-matched events silently dropped by "
            "seq-cache clear racing the event-writer batch"
        )


class TestA6BatchFailureLoggedAtWarning(TempDbTestBase):
    """A6: batch write failures must be logged at WARNING, not DEBUG."""

    def test_event_batch_failure_logged_at_warning(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        tid, _ = _add_task("a6 task")
        _queue_chat_event({"type": "x", "i": 0}, tid)
        _flush_chat_events()
        with contextlib.closing(db_files.connect(str(th._DB_PATH))) as raw:
            raw.execute("ALTER TABLE events RENAME TO events_broken")
            raw.commit()
            try:
                with caplog.at_level(
                    logging.DEBUG, logger="kiss.agents.sorcar.persistence"
                ):
                    _queue_chat_event({"type": "x", "i": 1}, tid)
                    _flush_chat_events()
            finally:
                raw.execute("ALTER TABLE events_broken RENAME TO events")
                raw.commit()
        failures = [
            r
            for r in caplog.records
            if "event writer batch failed" in r.getMessage()
        ]
        assert failures, "expected a batch-failure log record"
        assert all(r.levelno >= logging.WARNING for r in failures), (
            "batch failure logged below WARNING — silent event loss"
        )


class TestA9AddTaskSafeStr(TempDbTestBase):
    """A9: bytes payload fields must decode via _safe_str, not repr."""

    def test_bytes_payload_fields_are_decoded_not_reprd(self) -> None:
        model = b"gpt-4\xff"
        work_dir = b"/tmp/w\xff"
        version = b"1.2\xff"
        tid, _ = _add_task(
            "a9 task",
            extra={"model": model, "work_dir": work_dir, "version": version},
        )
        db = th._get_db()
        row = db.execute(
            "SELECT model, work_dir, version FROM task_history WHERE id = ?",
            (tid,),
        ).fetchone()
        assert row["model"] == model.decode("utf-8", errors="replace")
        assert row["work_dir"] == work_dir.decode("utf-8", errors="replace")
        assert row["version"] == version.decode("utf-8", errors="replace")
        assert not str(row["model"]).startswith("b'")
