# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for ``kiss.scripts.backfill_subtask_costs`` on a real task database.

``history.db`` with its ``events.db``, as the daemon's own writer makes them, and in one
test the archive beside them.
"""

from __future__ import annotations

import contextlib
import gc
import io
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
import warnings
from pathlib import Path

from kiss.agents.sorcar import db_files, history_archive
from kiss.agents.sorcar import persistence as th
from kiss.scripts import backfill_subtask_costs as script
from kiss.tests.agents.sorcar.test_history_date_range import (
    _redirect,
    _restore,
    _set_timestamp,
)
from kiss.tests.conftest import posix_only


def _task(
    task: str, cost: float, tokens: int, parent: str = "", finished: bool = True,
    model: str = "claude-fable-5-1",
) -> str:
    """Persist a task row through the daemon's own writer and return its id."""
    extra: dict[str, object] = {
        "model": model, "cost": cost, "tokens": tokens, "endTs": 1_790_000_000_000,
    }
    if parent:
        extra["parent_task_id"] = parent
    if not finished:
        del extra["endTs"]
    task_id, _ = th._add_task(task, "", extra)
    return task_id


def _llm_call(task_id: str, cost: float, tokens: int) -> None:
    """Record one ``llm_call`` event of *cost* and *tokens* under *task_id*."""
    th._append_chat_event(
        {
            "type": "llm_call", "model": "claude-fable-5-1", "cost": cost,
            "input_tokens": tokens - 30, "output_tokens": 10, "cache_read": 20,
            "cache_write": 0,
        },
        task_id,
    )


def _row(task_id: str) -> tuple[float, int]:
    """Return the persisted ``(cost, tokens)`` of *task_id*."""
    row = th._get_db().execute(
        "SELECT cost, tokens FROM task_history WHERE id = ?", (task_id,),
    ).fetchone()
    return (round(float(row["cost"]), 6), int(row["tokens"]))


class TestBackfillSubtaskCosts(unittest.TestCase):
    """The script restores unfolded sub-task spend and nothing else."""

    def setUp(self) -> None:
        self.db_dir = tempfile.mkdtemp()
        self.saved = _redirect(self.db_dir)
        self.db_path = str(th._DB_PATH)

    def tearDown(self) -> None:
        th._close_thread_db()
        _restore(self.saved)
        shutil.rmtree(self.db_dir, ignore_errors=True)

    def _run(self, *args: str) -> tuple[int, list[str]]:
        """Run the script's ``main`` on the test database, capturing stdout."""
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = script.main(["--db", self.db_path, *args])
        return code, out.getvalue().splitlines()

    def test_repairs_bottom_up_and_is_idempotent(self) -> None:
        # bc92cb57's shape: the parent has its own LLM call, a side
        # channel that was charged, a classifier's spend with no event,
        # and a $56 run_agent sub-task that was never folded in.
        parent = _task("/revise_and_review_paper Writing", 0.519, 55_971)
        _llm_call(parent, 0.2217, 16_648)
        _task("What has the task done so far", 0.2787, 21_945, parent=parent)
        big = _task("Writing: write the paper", 56.4846, 67_276_728, parent=parent)
        # The sub-task's own tree: two reviewer rows, one persisted with
        # cost 0 although its leaves spent $3.
        _llm_call(big, 2.3208, 3_000_000)
        rev = _task("Review the paper", 0.0, 0, parent=big)
        _task("Check section 3", 1.0, 100_000, parent=rev)
        _task("Check section 4", 2.0, 200_000, parent=rev)
        _task("Fix the citations", 51.1637, 63_976_728, parent=big)
        # A healthy tree (children already folded, classifier on top).
        ok = _task("Fix the bug", 10.02, 150_000)
        _llm_call(ok, 4.0, 60_000)
        _task("Review the fix", 6.0, 89_000, parent=ok)
        # A task without sub-tasks is never touched, whatever its events say.
        lone = _task("Say hello", 0.0, 0)
        _llm_call(lone, 0.08, 6_000)

        code, lines = self._run()
        self.assertEqual(code, 0)
        self.assertEqual(lines[-1], "dry run: re-run with --apply to write these totals")
        self.assertEqual(lines[-2], "2 tasks short by $59.4660 in total")
        self.assertTrue(lines[0].startswith(rev[:8]), lines)
        self.assertTrue(lines[1].startswith(parent[:8]), lines)
        self.assertIn("$0.5190 -> $56.9850  (+$56.4660, 2 sub-tasks)", lines[1])
        # A dry run writes nothing.
        self.assertEqual(_row(parent), (0.519, 55_971))
        self.assertEqual(_row(rev), (0.0, 0))

        code, lines = self._run("--apply")
        self.assertEqual(code, 0)
        self.assertEqual(lines[-1], "updated 2 rows (+$59.4660)")
        # rev: 0 -> its leaves.  big: rev's repaired $3 still fits in the
        # $56.4846 big already holds (own $2.3208 + $3 + $51.1637), so
        # big is unchanged.  parent: own + side channel + big.
        self.assertEqual(_row(rev), (3.0, 300_000))
        self.assertEqual(_row(big), (56.4846, 67_276_728))
        self.assertEqual(_row(parent), (56.985, 67_315_321))
        self.assertEqual(_row(ok), (10.02, 150_000))
        self.assertEqual(_row(lone), (0.0, 0))
        # The Spend panel now reports the top-level tasks' full spend.
        total = sum(script._num(r["cost"]) for r in th._spend_by_day_and_model())
        self.assertAlmostEqual(total, 56.985 + 10.02, places=6)

        code, lines = self._run("--apply")
        self.assertEqual(code, 0)
        self.assertEqual(lines, ["0 tasks short by $0.0000 in total", "updated 0 rows (+$0.0000)"])

    def test_skips_unsettled_tasks_small_shortfalls_and_cycles(self) -> None:
        running = _task("Still going", 1.0, 10, finished=False)
        _task("Sub-task of a live task", 5.0, 50, parent=running)
        # An unended row that started two days ago is dead, not running.
        dead = _task("Died without saving", 0.0, 0, finished=False)
        _set_timestamp(dead, time.time() - 2 * 86_400)
        _task("Sub-task of the dead task", 4.0, 40, parent=dead)
        recent = _task("Just finished", 1.0, 10)
        fresh_child = _task("Sub-task charged in a moment", 5.0, 50, parent=recent)
        th._save_task_extra({"endTs": int(time.time() * 1000) - 60_000}, fresh_child)
        tiny = _task("Nearly right", 1.0, 10)
        _task("Sub-task", 1.00005, 10, parent=tiny)
        # Two tasks that list each other as parent: each has its own $1
        # call and a $1 row, so folding would add $1 to both on every run.
        a = _task("Cycle a", 1.0, 10)
        b = _task("Cycle b", 1.0, 10, parent=a)
        th._save_task_extra({"parent_task_id": b}, a)
        _llm_call(a, 1.0, 40)
        _llm_call(b, 1.0, 40)
        # Malformed, non-object and non-numeric events contribute nothing, and neither
        # does a number no total can hold (NaN, an infinity, an integer beyond a float).
        th._append_chat_event({"type": "llm_call", "cost": "n/a"}, tiny)
        th._get_db().executemany(
            "INSERT INTO events (task_id, seq, event_json, timestamp) VALUES (?, ?, ?, 0)",
            [
                (tiny, 98, '{"type": "llm_call", "cost": 1'),
                (tiny, 99, '["llm_call", 1]'),
                (tiny, 100, '{"type": "llm_call", "cost": NaN, "input_tokens": Infinity}'),
                (tiny, 101, '{"type": "llm_call", "cost": "-inf", "output_tokens": 1e999}'),
                (tiny, 102, '{"type": "llm_call", "cache_read": 1' + "0" * 400 + "}"),
            ],
        )
        th._get_db().commit()

        code, lines = self._run("--apply")
        self.assertEqual(code, 0)
        self.assertTrue(lines[0].startswith(dead[:8]), lines)
        self.assertEqual(
            lines[1:],
            [
                "1 task short by $4.0000 in total; 2 skipped as running or ended in the "
                "last 10 minutes; 2 skipped as sitting on a parent_task_id cycle",
                "updated 1 row (+$4.0000)",
            ],
        )
        self.assertEqual(_row(dead), (4.0, 40))
        for task_id in (running, recent, tiny, a, b):
            self.assertEqual(_row(task_id), (1.0, 10))

        code, lines = self._run("--min-shortfall", "0.00001")
        self.assertEqual(code, 0)
        self.assertTrue(lines[0].startswith(tiny[:8]), lines)
        self.assertTrue(lines[1].startswith("1 task short by $0.0001 in total; 2 skipped"), lines)
        # Once the fresh sub-task has settled, its parent is repaired.
        conn = db_files.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        repairs, unsettled, cyclic = script.plan_repairs(
            conn, 0.0001, now_ms=time.time() * 1000 + script.SETTLE_MS,
        )
        conn.close()
        self.assertEqual((unsettled, cyclic), (1, 2))
        # No llm_call events for ``recent``: its own spend is unknown,
        # so it is raised to its sub-task's total only.
        self.assertEqual([(r.task_id, r.new_cost) for r in repairs], [(recent, 5.0)])

        for bad in ("0", "-1", "nan"):
            with self.assertRaises(SystemExit):
                self._run("--min-shortfall", bad)

    def test_a_running_grandchild_does_not_hold_its_grandparent_back(self) -> None:
        """Only a task's direct sub-tasks must have settled: a later fold counts once.

        What the grandchild folds into its finished parent when it ends is added to
        every finished ancestor in the same transaction, the repaired root included.
        """
        root = _task("Stopped before its sub-task was charged", 0.0, 0)
        child = _task("Finished long ago", 4.0, 40, parent=root)
        grand = _task("Still running", 5.0, 50, parent=child, finished=False)
        code, lines = self._run("--apply")
        self.assertEqual(code, 0)
        self.assertEqual(
            lines[1:],
            [
                "1 task short by $4.0000 in total; "
                "1 skipped as running or ended in the last 10 minutes",
                "updated 1 row (+$4.0000)",
            ],
        )
        self.assertEqual((_row(root), _row(child)), ((4.0, 40), (4.0, 40)))
        th._save_task_extra({"cost": 6.0, "tokens": 60, "endTs": 1_790_000_000_000}, grand)
        th._add_late_task_usage(child, 60, 6.0, 1)  # the daemon's fold into a finished row
        self.assertEqual((_row(root), _row(child)), ((10.0, 100), (10.0, 100)))
        self.assertEqual(self._run("--apply")[1][0], "0 tasks short by $0.0000 in total")

    def test_rows_changed_after_planning_are_skipped(self) -> None:
        parent = _task("Parent", 0.0, 0)
        _task("Child", 2.0, 20, parent=parent)
        other = _task("Other parent", 0.0, 0)
        _task("Other child", 3.0, 30, parent=other)
        conn = db_files.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        repairs, unsettled, cyclic = script.plan_repairs(conn, 0.0001)
        self.assertEqual((unsettled, cyclic), (0, 0))
        self.assertEqual({r.task_id for r in repairs}, {parent, other})
        # The daemon finishes ``other`` meanwhile: its row is left alone.
        th._save_task_extra({"cost": 7.5, "tokens": 70}, other)
        skipped = script.apply_repairs(conn, repairs)
        conn.close()
        self.assertEqual([r.task_id for r in skipped], [other])
        self.assertEqual(_row(parent), (2.0, 20))
        self.assertEqual(_row(other), (7.5, 70))

    def test_reports_rows_it_could_not_update(self) -> None:
        parent = _task("Parent", 0.0, 0)
        _task("Child", 2.0, 20, parent=parent)
        # Stand in for a concurrent writer: the row refuses this update.
        th._get_db().execute(
            "CREATE TRIGGER refuse BEFORE UPDATE ON task_history "
            f"WHEN NEW.id = '{parent}' BEGIN SELECT RAISE(IGNORE); END"
        )
        th._get_db().commit()
        code, lines = self._run("--apply")
        self.assertEqual(code, 0)
        self.assertEqual(lines[-2], "updated 0 rows (+$0.0000)")
        self.assertEqual(
            lines[-1],
            f"skipped 1 row that changed meanwhile; run again to repair them: {parent[:8]}",
        )
        self.assertEqual(_row(parent), (0.0, 0))

    def test_failed_write_rolls_back_everything(self) -> None:
        first = _task("First parent", 0.0, 0)
        _task("Child", 2.0, 20, parent=first)
        second = _task("Second parent", 0.0, 0)
        _task("Child", 3.0, 30, parent=second)
        th._get_db().execute(
            "CREATE TRIGGER refuse BEFORE UPDATE ON task_history "
            f"WHEN NEW.id = '{second}' BEGIN SELECT RAISE(ABORT, 'disk full'); END"
        )
        th._get_db().commit()
        with self.assertRaises(sqlite3.IntegrityError):
            self._run("--apply")
        self.assertEqual(_row(first), (0.0, 0))
        self.assertEqual(_row(second), (0.0, 0))

    @posix_only("limits the file size with bash's ulimit")
    def test_a_write_the_disk_refuses_fails_with_the_cause(self) -> None:
        """An I/O error in the transaction is what the run dies of, every row as it was.

        SQLite has rolled the transaction back by itself by then, so the script's own
        ``ROLLBACK`` failed in turn (``cannot rollback - no transaction is active``) and
        took the place of the cause.  The write-ahead log may grow to 64 KiB here, less
        than the repaired pages need.
        """
        parents = []
        for number in range(300):
            parents.append(_task(f"Parent {number}", 0.0, 0))
            _task("Child", 2.0, 20, parent=parents[-1])
        th._close_thread_db()
        done = subprocess.run(
            ["bash", "-c", 'ulimit -f 64; exec "$@"', "bash", sys.executable, "-m",
             "kiss.scripts.backfill_subtask_costs", "--db", self.db_path, "--apply"],
            capture_output=True, text=True, check=False, timeout=120,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        )
        self.assertEqual(done.returncode, 1)
        self.assertEqual(done.stderr.splitlines()[-1], "sqlite3.OperationalError: disk I/O error")
        self.assertEqual({_row(parent) for parent in parents}, {(0.0, 0)})

    def test_rows_of_an_archived_chat_are_repaired_where_they_are(self) -> None:
        """The archive is planned from its own events and written in place: nothing comes back."""
        old = _task("Archived parent", 0.0, 0)
        _llm_call(old, 1.0, 40)
        old_child = _task("Archived child", 3.0, 30, parent=old)
        for task_id in (old, old_child):
            _set_timestamp(task_id, time.time() - 45 * 86_400)
        live = _task("Live parent", 0.0, 0)
        _task("Live child", 2.0, 20, parent=live)
        th._flush_chat_events()
        self.assertEqual(history_archive.run().tasks, 2)
        archive = db_files.archive_db_path(self.db_path)

        code, lines = self._run()
        self.assertEqual(code, 0)
        dry_run = "dry run: re-run with --apply to write these totals"
        self.assertTrue(lines[0].startswith(live[:8]) and lines[4].startswith(old[:8]), lines)
        self.assertEqual(
            lines[1:4], ["1 task short by $2.0000 in total", dry_run, f"archive {archive}:"],
        )
        self.assertEqual(lines[5:], ["1 task short by $4.0000 in total", dry_run])

        code, lines = self._run("--apply")
        self.assertEqual(code, 0)
        self.assertEqual(
            (lines[2], lines[-1]), ("updated 1 row (+$2.0000)", "updated 1 row (+$4.0000)"),
        )
        self.assertEqual(_row(live), (2.0, 20))
        by_id = "SELECT cost, tokens FROM task_history WHERE id = ?"
        self.assertIsNone(th._get_db().execute(by_id, (old,)).fetchone())
        with contextlib.closing(sqlite3.connect(archive)) as conn:
            self.assertEqual(conn.execute(by_id, (old,)).fetchone(), (4.0, 70))

    def test_the_archive_beside_a_history_that_stays_one_file_is_left_alone(self) -> None:
        """A one-file history (``vault_meta``) has no archive: one beside it is another's."""
        old = _task("Archived parent", 0.0, 0)
        for task_id in (old, _task("Archived child", 2.0, 20, parent=old)):
            _set_timestamp(task_id, time.time() - 45 * 86_400)
        self.assertEqual(history_archive.run().tasks, 2)
        theirs = db_files.archive_db_path(self.db_path)
        th._close_thread_db()
        _redirect(os.path.join(self.db_dir, "vault"))
        self.db_path = str(th._DB_PATH)
        th._get_db().execute("CREATE TABLE vault_meta (name TEXT PRIMARY KEY, value TEXT NOT NULL)")
        archive = db_files.archive_db_path(self.db_path)
        for file in (theirs, db_files.events_db_path(theirs)):
            shutil.copy(file, Path(archive).parent)

        code, lines = self._run("--apply")

        self.assertEqual(
            (code, lines), (0, ["0 tasks short by $0.0000 in total", "updated 0 rows (+$0.0000)"]),
        )
        with contextlib.closing(sqlite3.connect(archive)) as conn:
            by_id = "SELECT cost FROM task_history WHERE id = ?"
            self.assertEqual(conn.execute(by_id, (old,)).fetchone(), (0.0,))

    def test_a_parent_whose_sub_task_is_in_the_other_database_is_named(self) -> None:
        """A sub-task a sync wrote beside its archived parent is not added in silence.

        Neither database's plan sees the sub-task under its parent, so the run names the
        parent; once the daemon's pass has joined the two, the next run repairs it.
        """
        parent = _task("Archived parent", 1.0, 40)
        _llm_call(parent, 1.0, 40)
        _set_timestamp(parent, time.time() - 45 * 86_400)
        th._flush_chat_events()
        self.assertEqual(history_archive.run().tasks, 1)
        _task("Sub-task that arrived with a sync", 3.0, 30, parent=parent)

        code, lines = self._run("--apply")

        self.assertEqual(code, 0)
        self.assertEqual(
            lines[-1],
            "sub-tasks in the other of the two databases were not added to: "
            f"{parent[:8]}; run again after the daemon's next archive pass has joined them",
        )
        history_archive.run()  # the parent is live again; the archive's file stays, empty
        code, lines = self._run("--apply")
        self.assertEqual(
            (code, lines[2], lines[-1]),
            (0, "updated 1 row (+$3.0000)", "updated 0 rows (+$0.0000)"),
        )
        self.assertEqual(_row(parent), (4.0, 70))

    def test_dry_run_with_nothing_to_repair(self) -> None:
        parent = _task("Parent", 5.0, 50)
        _task("Child", 2.0, 20, parent=parent)
        code, lines = self._run()
        self.assertEqual(code, 0)
        self.assertEqual(lines, ["0 tasks short by $0.0000 in total"])

    def test_missing_database_fails(self) -> None:
        code = script.main(["--db", str(Path(self.db_dir) / "missing.db")])
        self.assertEqual(code, 1)
        code = script.main(["--db", str(Path(self.db_dir) / "missing.db"), "--apply"])
        self.assertEqual(code, 1)
        # A file that is no database opens and then fails: its connection is closed too.
        garbage = Path(self.db_dir) / "garbage.db"
        garbage.write_bytes(b"not a database " * 100)
        gc.collect()  # a connection an earlier test of the process left unclosed warns here
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.assertEqual(script.main(["--db", str(garbage)]), 1)
            gc.collect()  # an unclosed connection warns when it is collected
        # The collection also finds what earlier tests of the process left (a socket):
        # only a database connection is this script's.
        unclosed = [str(w.message) for w in caught if "sqlite3.Connection" in str(w.message)]
        self.assertEqual(unclosed, [])
        if hasattr(os, "mkfifo"):  # Audit P185-3: SQLite waited on a named pipe for good
            fifo = Path(self.db_dir) / "fifo.db"
            os.mkfifo(fifo)
            for apply in ([], ["--apply"]):
                done = subprocess.run(
                    [sys.executable, "-m", "kiss.scripts.backfill_subtask_costs",
                     "--db", str(fifo), *apply],
                    capture_output=True, text=True, check=False, timeout=60,
                )
                self.assertEqual(
                    (done.returncode, done.stderr), (1, f"cannot open {fifo}: not a regular file\n")
                )
        # An archive that is no database fails the run too, after the report of the live rows.
        _task("Lone", 1.0, 10)
        Path(db_files.archive_db_path(self.db_path)).write_bytes(b"not a database " * 100)
        self.assertEqual(self._run()[0], 1)

    def test_a_path_that_reads_as_uri_syntax_names_the_database(self) -> None:
        """URI punctuation in a legal host path never changes which database is opened."""
        name = "kiss#home %41" if os.name == "nt" else "kiss#home ?mode=ro %41"
        home = Path(self.db_dir) / name
        _redirect(str(home))
        self.db_path = str(th._DB_PATH)
        parent = _task("Parent", 0.0, 0)
        _task("Child", 2.0, 20, parent=parent)
        self.assertEqual(self._run("--apply")[0], 0)
        self.assertEqual(_row(parent), (2.0, 20))
        self.assertEqual(sorted(p.name for p in Path(self.db_dir).iterdir()), [".kiss", home.name])


if __name__ == "__main__":
    unittest.main()
