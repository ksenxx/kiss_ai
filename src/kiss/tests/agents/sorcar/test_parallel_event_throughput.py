# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Concurrency tests for the background event-writer queue.

These tests verify that ``_queue_chat_event`` + ``_flush_chat_events``
correctly persist every event from N parallel writer threads with dense
``seq`` numbering, and that the producer-side per-call latency is sub-
millisecond (i.e. the writer thread takes the SQL hit, not the agent
threads).
"""

from __future__ import annotations

import json
import shutil
import tempfile
import threading
import time
from pathlib import Path

import kiss.agents.sorcar.persistence as th
from kiss.tests.persistence_helpers import redirect_db, restore_db


class TestParallelEventThroughput:
    def setup_method(self) -> None:
        self.tmpdir = tempfile.mkdtemp()
        self.saved = redirect_db(Path(self.tmpdir) / ".kiss")

    def teardown_method(self) -> None:
        restore_db(self.saved)
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_parallel_writers_persist_all_events_with_dense_seq(self) -> None:
        """Eight threads × 500 events → 4000 rows with seq [0..3999]."""
        task_id, _ = th._add_task("bench-task", "")
        n_threads = 8
        n_events = 500

        def worker(w: int) -> None:
            for i in range(n_events):
                th._queue_chat_event(
                    {"type": "text_delta", "tabId": "t1", "content": f"w{w}-x{i}"},
                    task_id=task_id,
                )

        threads = [
            threading.Thread(target=worker, args=(w,), daemon=True) for w in range(n_threads)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=60)
        assert not any(t.is_alive() for t in threads), "a producer is stuck in the queue"
        th._flush_chat_events()

        db = th._get_db()
        rows = db.execute(
            "SELECT seq, event_json FROM events WHERE task_id = ? ORDER BY seq",
            (task_id,),
        ).fetchall()
        assert [r["seq"] for r in rows] == list(range(n_threads * n_events))
        contents = [json.loads(r["event_json"])["content"] for r in rows]
        for w in range(n_threads):  # every producer's events, once each, in its order
            mine = [c for c in contents if c.startswith(f"w{w}-")]
            assert mine == [f"w{w}-x{i}" for i in range(n_events)]

        has_events = db.execute(
            "SELECT has_events FROM task_history WHERE id = ?",
            (task_id,),
        ).fetchone()["has_events"]
        assert has_events == 1

    def test_queue_call_is_sub_millisecond(self) -> None:
        """``_queue_chat_event`` must not block on the SQL write."""
        task_id, _ = th._add_task("latency-task", "")
        th._queue_chat_event(
            {"type": "text_delta", "tabId": "t1", "content": "warmup"},
            task_id=task_id,
        )
        th._flush_chat_events()

        samples_ns: list[int] = []
        for i in range(500):
            t0 = time.perf_counter_ns()
            th._queue_chat_event(
                {"type": "text_delta", "tabId": "t1", "content": f"x{i}"},
                task_id=task_id,
            )
            samples_ns.append(time.perf_counter_ns() - t0)

        samples_ns.sort()
        median_us = samples_ns[len(samples_ns) // 2] / 1000.0
        p99_us = samples_ns[int(len(samples_ns) * 0.99)] / 1000.0
        assert median_us < 1000.0, f"median {median_us}µs >= 1ms"
        assert p99_us < 5000.0, f"p99 {p99_us}µs >= 5ms"

        th._flush_chat_events()

    def test_flush_is_idempotent_when_queue_empty(self) -> None:
        """``_flush_chat_events`` must be a no-op when nothing is queued."""
        th._flush_chat_events()
        th._flush_chat_events()
        task_id, _ = th._add_task("idempotent-task", "")
        th._queue_chat_event(
            {"type": "text_delta", "tabId": "t1", "content": "x"},
            task_id=task_id,
        )
        th._flush_chat_events()
        th._flush_chat_events()
        db = th._get_db()
        assert (
            db.execute(
                "SELECT COUNT(*) FROM events WHERE task_id = ?", (task_id,),
            ).fetchone()[0]
            == 1
        )

    def test_append_chat_event_flushes_pending_queued_events(self) -> None:
        """Synchronous append must land AFTER prior queued events."""
        task_id, _ = th._add_task("order-task", "")
        db = th._get_db()
        # Holding the queue's condition keeps the writer away until the append's flush waits
        # on it: only that flush can write the 20 queued events and the appended one.
        with th._pending_cond:
            for i in range(20):
                th._queue_chat_event(
                    {"type": "text_delta", "tabId": "t1", "content": f"q{i}"},
                    task_id=task_id,
                )
            assert th._pending_count() == 20
            th._append_chat_event(
                {"type": "task_done", "tabId": "t1", "content": "final"},
                task_id=task_id,
            )
            assert th._pending_count() == 0
            rows = db.execute(
                "SELECT seq, event_json FROM events WHERE task_id = ? ORDER BY seq",
                (task_id,),
            ).fetchall()
        assert len(rows) == 21
        assert rows[-1]["seq"] == 20
        assert '"task_done"' in rows[-1]["event_json"]

    def test_save_task_result_drains_queue_first(self) -> None:
        """``_save_task_result`` must see every queued event in history."""
        task_id, _ = th._add_task("result-task", "")
        db = th._get_db()
        # A TEMP trigger: one stored in the history file cannot read the events file.
        db.execute(  # the result is written only after the 50 events are
            "CREATE TEMP TRIGGER result_after_events BEFORE UPDATE OF result ON task_history"
            " WHEN (SELECT COUNT(*) FROM events WHERE task_id = NEW.id) < 50"
            " BEGIN SELECT RAISE(ABORT, 'the result came before the events'); END",
        )
        # Holding the queue's condition keeps the writer from taking a batch until the save's
        # flush waits on it: all 50 events are still queued when the save starts.
        with th._pending_cond:
            for i in range(50):
                th._queue_chat_event(
                    {"type": "text_delta", "tabId": "t1", "content": f"q{i}"},
                    task_id=task_id,
                )
            assert th._pending_count() == 50
            th._save_task_result("done", task_id=task_id)
        count = db.execute(
            "SELECT COUNT(*) FROM events WHERE task_id = ?", (task_id,),
        ).fetchone()[0]
        assert count == 50
        result = db.execute(
            "SELECT result, has_events FROM task_history WHERE id = ?",
            (task_id,),
        ).fetchone()
        assert result["result"] == "done"
        assert result["has_events"] == 1
