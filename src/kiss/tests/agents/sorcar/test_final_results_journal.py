# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Final-results sidecar journal: lost DB results must be restorable.

Incident 2026-09-12: task ``f1649eb1…`` finished successfully and
``_save_task_result`` committed the summary at 16:25:24, but the
database had entered a ``disk I/O error`` state around 16:20:44 and
every WAL frame committed after that point was silently discarded when
the next server process opened the file.  The startup orphan sweep
(:func:`persistence._recover_orphaned_tasks`) then found the creation
sentinel ``"Agent Failed Abruptly"`` where the result used to be and
mislabeled the finished task as
``"Task terminated unexpectedly (process killed)"``.

The fix journals every saved final result to a plain JSON-lines
sidecar (``<db>.final_results.jsonl``) that does not share SQLite's
failure modes, and the sweep restores a journalled result instead of
writing the kill message.  These tests exercise the journal append,
load, restore, prune, and failure-tolerance paths end-to-end against
real files and a real temporary database — no mocks.

Branch-coverage notes: the ``OSError`` fallbacks in
``_journal_final_result``, ``_load_final_results``, and
``_prune_final_results_journal`` are reached without test doubles by
making the sidecar path a *directory* (``open()`` then raises
``IsADirectoryError``, an ``OSError`` subclass), or a file of mode
000.  A read that fails midway through a file (an I/O error after the
first lines) takes the same ``OSError`` path as one that fails at the
``open``; no real file fails there without a test double.  The
``fcntl is None`` fallbacks inside ``_journal_file_lock`` and
``_prune_final_results_journal`` are platform-specific (Windows) and
unreachable on this platform, as already documented in
``persistence.py``.
"""

from __future__ import annotations

import json
import os
import threading
import time
from functools import partial
from pathlib import Path
from typing import Any

import pytest

import kiss.agents.sorcar.persistence as th
from kiss.tests.agents.sorcar.conftest import TempDbTestBase
from kiss.tests.conftest import is_root, made_unreadable
from kiss.tests.persistence_helpers import task_result
from kiss.tests.server.pause import Pause

_SENTINEL = "Agent Failed Abruptly"
_KILLED = "Task terminated unexpectedly (process killed)"


def _reads_on(thread: threading.Thread, path: str, frame_locals: dict[str, Any]) -> bool:
    """Match *thread* reading the journal file *path*: a *matching* of :class:`Pause`."""
    return threading.current_thread() is thread and frame_locals.get("path") == path


def _sweep(swept: list[int], errors: list[BaseException]) -> None:
    """Run the orphan sweep into *swept*; an exception goes to *errors*."""
    try:
        swept.append(th._recover_orphaned_tasks(set()))
    except BaseException as exc:  # noqa: BLE001 — relayed to the test thread
        errors.append(exc)
    finally:
        th._close_thread_db()


class TestFinalResultsJournal(TempDbTestBase):
    """End-to-end coverage of the final-results sidecar journal."""

    def _sidecar(self) -> str:
        return th._final_results_path(str(th._DB_PATH))

    def _add_sentinel_task(self, task: str) -> str:
        task_id, _ = th._add_task(
            task,
            chat_id="journal-test-chat",
            extra={"model": "m", "work_dir": "/tmp", "version": "t",
                   "is_parallel": False, "is_worktree": False},
        )
        return task_id

    def _simulate_wal_loss(self, task_id: str) -> None:
        """Reset the row to its creation state, as if the committed
        result UPDATE had been discarded with the WAL, and clear the
        owner token, as the kernel does when the owning process dies."""
        th._get_db().execute(
            "UPDATE task_history SET result = ?, success = NULL, owner = '' "
            "WHERE id = ?",
            (_SENTINEL, task_id),
        )

    def test_save_task_result_journals_to_sidecar(self) -> None:
        """A saved result lands in both the DB row and the sidecar."""
        task_id = self._add_sentinel_task("journalled task")
        th._save_task_result("<p>done</p>", task_id=task_id)
        assert task_result(task_id) == "<p>done</p>"
        assert th._load_final_results(self._sidecar()) == {
            task_id: {"result": "<p>done</p>", "success": None},
        }

    def test_save_for_a_missing_row_does_not_journal(self) -> None:
        """A save that resolves to no row is dropped before the journal."""
        self._add_sentinel_task("some task")
        th._save_task_result(
            "<p>lost</p>", task_id="0123456789abcdef0123456789abcdef",
        )
        assert not os.path.exists(self._sidecar())

    def test_sweep_restores_journalled_result_after_wal_loss(self) -> None:
        """The exact incident: finished task, lost UPDATE, dead owner.

        The sweep must restore the journalled result instead of
        writing the "process killed" message, while a genuinely killed
        row swept in the same pass still gets the kill message.
        """
        finished_id = self._add_sentinel_task("finished, then WAL lost")
        verdict_id = self._add_sentinel_task("finish(success=False), then WAL lost")
        killed_id = self._add_sentinel_task("killed mid-task")
        th._save_task_result("<h3>real summary</h3>", task_id=finished_id)
        th._save_task_result("<p>could not</p>", task_id=verdict_id, success=False)
        self._simulate_wal_loss(finished_id)
        self._simulate_wal_loss(verdict_id)
        self._simulate_wal_loss(killed_id)  # never had a saved result

        n = th._recover_orphaned_tasks(set())

        assert n == 3
        assert task_result(finished_id) == "<h3>real summary</h3>"
        assert task_result(killed_id) == _KILLED
        # The agent's verdict is restored with the text, so the history
        # still shows the run as failed (``success`` column, not text).
        assert task_result(verdict_id) == "<p>could not</p>"
        row = th._get_db().execute(
            "SELECT success FROM task_history WHERE id IN (?, ?) ORDER BY id = ?",
            (finished_id, verdict_id, verdict_id),
        ).fetchall()
        assert [r["success"] for r in row] == [None, 0]
        # The journal survives the sweep (entries are fresh).
        assert finished_id in th._load_final_results(self._sidecar())

    def test_sweep_keeps_a_result_a_peers_prune_folds_into_the_sidecar_mid_read(self) -> None:
        """A spill a peer's prune folds into the sidecar while the sweep reads is not lost.

        The sweep reads the journal without the journal lock.  A peer's
        prune (under it) merges the spill files into a new sidecar and
        deletes them; a sweep that had listed a spill and read the old
        sidecar then found the spill gone, skipped it (a missing journal
        file reads as empty) and labelled the task "process killed" for
        good.  A :class:`Pause` holds only the sweep's thread, at the
        spill's read, while the prune runs.
        """
        task_id = self._add_sentinel_task("result in a spill")
        sidecar = self._sidecar()
        record = {"task_id": task_id, "result": "<p>spilled</p>", "success": 1, "ts": time.time()}
        spill = th._spill_journal_lines(sidecar, [json.dumps(record) + "\n"])
        self._simulate_wal_loss(task_id)
        swept: list[int] = []
        errors: list[BaseException] = []
        thread = threading.Thread(target=_sweep, args=(swept, errors), daemon=True)
        hold = Pause(th._journal_lines.__code__, partial(_reads_on, thread, spill))
        with hold:
            thread.start()
            try:
                assert hold.paused.wait(timeout=15), f"the sweep never reached the spill: {errors}"
                th._prune_final_results_journal(sidecar)  # the peer's prune
                assert not os.path.exists(spill)
            finally:
                hold.release()
                thread.join(30)
        assert not thread.is_alive(), "the sweep did not finish"
        assert not hold.expired and errors == []
        assert swept == [1]
        assert task_result(task_id) == "<p>spilled</p>"

    @pytest.mark.skipif(is_root(), reason="root reads a file of any mode")
    def test_sweep_waits_for_a_journal_file_it_cannot_read(self) -> None:
        """A journal file that is there and cannot be read is not an empty one.

        The sweep read it as empty: the finished task whose result it
        held was labelled "process killed" for good, and the prune
        after the sweep rewrote the sidecar without its records and
        deleted the spill unread.  While a file cannot be read, no task
        without a result is decided (the readable file is no better: it
        may hold an older record of the task) and nothing is pruned; a
        dead task that has a result is finalized as ever.
        """
        in_sidecar = self._add_sentinel_task("finished, result in the sidecar")
        in_spill = self._add_sentinel_task("finished, result in a spill")
        killed = self._add_sentinel_task("killed mid-task")
        stopped = self._add_sentinel_task("stopped at shutdown")
        sidecar = self._sidecar()
        th._save_task_result("<p>in the sidecar</p>", task_id=in_sidecar, success=True)
        record = {"task_id": in_spill, "result": "<p>spilled</p>", "success": 0, "ts": time.time()}
        spill = th._spill_journal_lines(sidecar, [json.dumps(record) + "\n"])
        stale = {"task_id": "old", "result": "x", "ts": 1.0}  # something for a prune to drop
        with open(sidecar, "a", encoding="utf-8") as stream:
            stream.write(json.dumps(stale) + "\n")
        for task_id in (in_sidecar, in_spill, killed, stopped):
            self._simulate_wal_loss(task_id)
        th._get_db().execute(
            "UPDATE task_history SET result = 'Task interrupted' WHERE id = ?", (stopped,),
        )
        files = {path: Path(path).read_bytes() for path in (sidecar, spill)}

        for swept, unreadable in ((1, spill), (0, sidecar)):
            with made_unreadable(Path(unreadable)):
                assert th._recover_orphaned_tasks(set()) == swept  # the stopped task, once
                th._prune_final_results_journal(sidecar)
            assert {path: Path(path).read_bytes() for path in files} == files
            for task_id in (in_sidecar, in_spill, killed):
                assert task_result(task_id) == _SENTINEL

        assert th._recover_orphaned_tasks(set()) == 3
        rows = th._get_db().execute(
            "SELECT id, result, success FROM task_history WHERE id IN (?, ?, ?)",
            (in_sidecar, in_spill, killed),
        ).fetchall()
        assert {row["id"]: (row["result"], row["success"]) for row in rows} == {
            in_sidecar: ("<p>in the sidecar</p>", 1),
            in_spill: ("<p>spilled</p>", 0),
            killed: (_KILLED, None),
        }
        # Read whole, the journal is pruned: the stale record and the spill go.
        assert not os.path.exists(spill)
        assert set(th._load_final_results(sidecar)) == {in_sidecar, in_spill}

    @pytest.mark.skipif(is_root(), reason="root lists a directory of any mode")
    def test_sweep_waits_for_spills_it_cannot_list(self) -> None:
        """A journal directory that cannot be listed may hold spills: the same wait."""
        task_id = self._add_sentinel_task("finished, result in a spill")
        sidecar = self._sidecar()
        record = {"task_id": task_id, "result": "<p>spilled</p>", "success": 1, "ts": time.time()}
        th._spill_journal_lines(sidecar, [json.dumps(record) + "\n"])
        self._simulate_wal_loss(task_id)
        # Files open by name; the names cannot be read.
        with made_unreadable(Path(sidecar).parent):
            assert th._recover_orphaned_tasks(set()) == 0
        assert task_result(task_id) == _SENTINEL
        assert th._recover_orphaned_tasks(set()) == 1
        assert task_result(task_id) == "<p>spilled</p>"

    def test_last_journal_entry_wins(self) -> None:
        """A re-saved result supersedes the earlier journal entry."""
        task_id = self._add_sentinel_task("saved twice")
        th._save_task_result("<p>first</p>", task_id=task_id)
        th._save_task_result("<p>second</p>", task_id=task_id)
        self._simulate_wal_loss(task_id)
        th._recover_orphaned_tasks(set())
        assert task_result(task_id) == "<p>second</p>"
        # Two saves in one clock tick share a ts: the last line still wins
        # after a prune rewrites the journal, whatever the lines' text order.
        sidecar = self._sidecar()
        now = time.time()
        with open(sidecar, "w", encoding="utf-8") as stream:
            for result, ts in (("z-first", now), ("a-second", now), ("stale", 1.0)):
                stream.write(json.dumps({"task_id": "tie", "result": result, "ts": ts}) + "\n")
        th._prune_final_results_journal(sidecar)
        assert th._load_final_results(sidecar)["tie"]["result"] == "a-second"

    def test_load_skips_corrupt_and_mistyped_lines(self) -> None:
        """Torn writes, mistyped entries, bytes that are not UTF-8 and a line
        nested deeper than the JSON parser recurses never break the load."""
        sidecar = self._sidecar()
        with open(sidecar, "wb") as stream:
            stream.write(b"\xff a damaged block\n")
        with open(sidecar, "a", encoding="utf-8") as stream:
            stream.write("{torn json\n")
            stream.write("[" * 100_000 + "\n")
            stream.write(json.dumps(["not", "a", "dict"]) + "\n")
            stream.write(json.dumps({"task_id": 7, "result": "x"}) + "\n")
            stream.write(json.dumps({"task_id": "a"}) + "\n")
            stream.write(
                json.dumps({"task_id": "ok", "result": "<p>ok</p>"}) + "\n"
            )
        assert th._load_final_results(sidecar) == {
            "ok": {"result": "<p>ok</p>", "success": None},
        }

    def test_load_missing_file_returns_empty(self) -> None:
        assert th._load_final_results(self._sidecar()) == {}

    def test_append_after_torn_tail_preserves_new_record(self) -> None:
        """A torn last record (no trailing newline, from a process
        killed mid-append) must not swallow the NEXT record: the
        append terminates the torn fragment first, so only the torn
        record is discarded."""
        sidecar = self._sidecar()
        with open(sidecar, "w", encoding="utf-8") as stream:
            stream.write('{"task_id":"torn')  # no trailing newline
        task_id = self._add_sentinel_task("after torn tail")
        th._save_task_result("<p>intact</p>", task_id=task_id)
        assert th._load_final_results(sidecar) == {
            task_id: {"result": "<p>intact</p>", "success": None},
        }

    def test_journal_append_failure_is_swallowed(self) -> None:
        """An unwritable sidecar must not break result persistence."""
        os.makedirs(self._sidecar())  # open(sidecar, "a") -> OSError
        task_id = self._add_sentinel_task("unwritable sidecar")
        th._save_task_result("<p>still saved</p>", task_id=task_id)
        assert task_result(task_id) == "<p>still saved</p>"

    def test_sweep_prunes_stale_journal_entries(self) -> None:
        """Entries older than the cap (and corrupt lines: not JSON, nested
        too deep to parse, a time no float holds) are pruned; fresh
        entries are kept."""
        sidecar = self._sidecar()
        stale_ts = time.time() - th._FINAL_RESULTS_MAX_AGE_S - 60
        with open(sidecar, "wb") as stream:
            stream.write(b"\xff a damaged block\n")
        with open(sidecar, "a", encoding="utf-8") as stream:
            stream.write(json.dumps(
                {"task_id": "old", "result": "x", "ts": stale_ts}) + "\n")
            stream.write("{torn json\n")
            stream.write("[" * 100_000 + "\n")
            stream.write(json.dumps(
                {"task_id": "huge", "result": "z", "ts": 10 ** 400}) + "\n")
            stream.write(json.dumps(
                {"task_id": "new", "result": "y", "ts": time.time()}) + "\n")
        th._recover_orphaned_tasks(set())
        assert th._load_final_results(sidecar) == {
            "new": {"result": "y", "success": None},
        }

    def test_prune_without_journal_or_changes_is_a_no_op(self) -> None:
        """No sidecar, then an all-fresh sidecar: both leave the file
        system untouched (early-return branches)."""
        sidecar = self._sidecar()
        th._prune_final_results_journal(sidecar)
        assert not os.path.exists(sidecar)
        task_id = self._add_sentinel_task("fresh entry")
        th._save_task_result("<p>fresh</p>", task_id=task_id)
        before = os.stat(sidecar).st_mtime_ns
        th._prune_final_results_journal(sidecar)
        assert os.stat(sidecar).st_mtime_ns == before

    def test_prune_failure_is_swallowed(self) -> None:
        """A sidecar that cannot be read (a directory) is left alone."""
        os.makedirs(self._sidecar())
        th._prune_final_results_journal(self._sidecar())  # must not raise

    def test_sweep_with_no_dead_rows_touches_nothing(self) -> None:
        """A live-owner sentinel row is neither restored nor killed."""
        task_id = self._add_sentinel_task("still running")
        assert th._recover_orphaned_tasks(set()) == 0
        assert task_result(task_id) == _SENTINEL
