# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for ``kiss.scripts.sync_db``.

Every test drives the real command-line entry point against real SQLite
database files that carry the production ``history.db`` schema, then reads
the resulting files back with plain SQL.  Nothing is mocked.
"""

from __future__ import annotations

import functools
import io
import json
import os
import shlex
import shutil
import socket
import sqlite3
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

import pytest

from kiss.agents.sorcar import db_files, history_archive, history_columns, persistence
from kiss.core.processes import run_process_group
from kiss.scripts import sync_db
from kiss.tests.conftest import is_root, posix_only, source_pinned_env
from kiss.tests.persistence_helpers import close_db
from kiss.tests.scripts.ssh_stand_in import REAL_SSH, log_in_to
from kiss.tests.ssh_server import SSHD, start_sshd

# A live ssh host for test_remote_round_trip, given only on purpose (``user@host``).
REMOTE_HOST = os.environ.get("KISS_SYNC_TEST_HOST", "")

TASK_DDL = """
CREATE TABLE task_history (
    id TEXT PRIMARY KEY,
    timestamp REAL NOT NULL,
    task TEXT NOT NULL,
    has_events INTEGER DEFAULT 0,
    result TEXT DEFAULT '',
    chat_id CHAR(32) DEFAULT '',
    model TEXT DEFAULT '',
    work_dir TEXT DEFAULT '',
    version TEXT DEFAULT '',
    tokens INTEGER DEFAULT 0,
    cost REAL DEFAULT 0.0,
    steps INTEGER DEFAULT 0,
    is_parallel INTEGER DEFAULT 0,
    is_worktree INTEGER DEFAULT 0,
    auto_commit_mode INTEGER DEFAULT 0,
    start_ts INTEGER DEFAULT 0,
    end_ts INTEGER DEFAULT 0,
    is_favorite INTEGER DEFAULT 0,
    parent_task_id TEXT DEFAULT ''
);
CREATE TABLE events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id TEXT NOT NULL REFERENCES task_history(id),
    seq INTEGER NOT NULL,
    event_json TEXT NOT NULL,
    timestamp REAL NOT NULL
);
CREATE TABLE model_usage (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model TEXT NOT NULL UNIQUE,
    count INTEGER DEFAULT 0,
    is_last INTEGER DEFAULT 0
);
CREATE TABLE frequent_tasks (
    task TEXT PRIMARY KEY,
    count INTEGER NOT NULL DEFAULT 0,
    timestamp REAL NOT NULL DEFAULT 0
);
CREATE INDEX idx_ev_task_id ON events(task_id);
"""

UNIQUE_EVENT_INDEX = "CREATE UNIQUE INDEX idx_ev_task_seq ON events(task_id, seq)"

REMOTE_SCHEMA_SCRIPT = (
    "import sqlite3,sys\n"
    "c=sqlite3.connect(sys.argv[1])\n"
    "c.executescript(sys.stdin.read())\n"
    "c.commit()\n"
)


def make_db(path: Path, unique_event_index: bool = True) -> sqlite3.Connection:
    """Create a database with the production sorcar schema.

    Args:
        path: File to create.
        unique_event_index: Also create the unique ``(task_id, seq)``
            index that some deployed databases have.

    Returns:
        An open autocommit connection to the new database.
    """
    conn = sqlite3.connect(path, isolation_level=None)
    conn.executescript(TASK_DDL)
    if unique_event_index:
        conn.execute(UNIQUE_EVENT_INDEX)
    return conn


def add_task(
    conn: sqlite3.Connection,
    task_id: str | None,
    steps: int = 1,
    events: int = 0,
    result: str = "ok",
    end_ts: int = 0,
    chat_id: str = "",
    parent_task_id: str = "",
    task: str | None = None,
    timestamp: float = 1000.0,
    start_ts: int = 0,
) -> None:
    """Insert one task row plus a run of events for it.

    Args:
        conn: Open connection.
        task_id: Value for ``task_history.id`` (``None`` is allowed and
            exercises the NULL-primary-key edge case).
        steps: Value for ``task_history.steps``.
        events: Number of event rows to add, numbered from ``seq`` 1.
        result: Value for ``task_history.result``.
        end_ts: Value for ``task_history.end_ts``.
        chat_id: The chat the task belongs to.
        parent_task_id: Set for a sub-agent task.
        task: The task text (defaults to ``task <id>``).
        timestamp: Insertion time, epoch seconds.
        start_ts: Launch time, epoch milliseconds (0 when unknown).
    """
    values = {
        "id": task_id,
        "timestamp": timestamp,
        "task": f"task {task_id}" if task is None else task,
        "steps": steps,
        "result": result,
        "end_ts": end_ts,
        "chat_id": chat_id,
        "parent_task_id": parent_task_id,
        "start_ts": start_ts,
    }
    # Some tests build a sparse task table: write only the columns it has.
    present = {row[1] for row in conn.execute("PRAGMA table_info(task_history)")}
    columns = [name for name in values if name in present]
    conn.execute(
        f"INSERT INTO task_history ({', '.join(columns)})"
        f" VALUES ({', '.join('?' for _ in columns)})",
        [values[name] for name in columns],
    )
    append_events(conn, task_id, 1, events)


def append_events(
    conn: sqlite3.Connection, task_id: str | None, first_seq: int, count: int
) -> None:
    """Append a contiguous run of event rows for one task.

    Args:
        conn: Open connection.
        task_id: Task the events belong to.
        first_seq: ``seq`` of the first event.
        count: Number of events to append.
    """
    conn.executemany(
        "INSERT INTO events (task_id, seq, event_json, timestamp) VALUES (?, ?, ?, ?)",
        [
            (task_id, seq, f'{{"n": {seq}}}', 2000.0 + seq)
            for seq in range(first_seq, first_seq + count)
        ],
    )


def sync(
    *args: str, env: dict[str, str] | None = None, timeout: float = 120
) -> subprocess.CompletedProcess[str]:
    """Run the sync_db command line of this checkout.

    Args:
        *args: Command-line arguments after the module name.
        env: Environment of the process; :func:`source_pinned_env` when ``None``.
        timeout: Seconds after which the run counts as hung (``TimeoutExpired``).

    Returns:
        The completed process, with text stdout and stderr.
    """
    # On a timeout the whole group (its ssh and --edit-delta children) is killed, and
    # pipes a detached descendant still holds are closed rather than drained.
    return run_process_group(
        [sys.executable, "-m", "kiss.scripts.sync_db", *args],
        timeout,
        env=source_pinned_env() if env is None else env,
    )


def rows(path: Path, sql: str) -> list[tuple]:
    """Run a query against a database file.

    Args:
        path: Database file.
        sql: Query to run.

    Returns:
        All result rows.
    """
    conn = sqlite3.connect(path)
    try:
        return conn.execute(sql).fetchall()
    finally:
        conn.close()


def task_ids(path: Path) -> list[str]:
    """List the task ids of a database in order.

    Args:
        path: Database file.

    Returns:
        Sorted ``task_history.id`` values.
    """
    return [r[0] for r in rows(path, "SELECT id FROM task_history ORDER BY id")]


def event_keys(path: Path) -> list[tuple]:
    """List the natural keys of every event row.

    Args:
        path: Database file.

    Returns:
        Sorted ``(task_id, seq)`` pairs.
    """
    return rows(path, "SELECT task_id, seq FROM events ORDER BY task_id, seq")


def test_sync_copies_tasks_and_events_only(tmp_path: Path) -> None:
    """Task and event rows are copied; other tables are left alone."""
    source, target = tmp_path / "src.db", tmp_path / "dst.db"
    src = make_db(source)
    add_task(src, "a", steps=3, events=2)
    add_task(src, "b", steps=1, events=1)
    src.execute("INSERT INTO model_usage (model, count) VALUES ('src-model', 7)")
    src.close()
    dst = make_db(target)
    dst.execute("INSERT INTO model_usage (model, count) VALUES ('dst-model', 1)")
    dst.close()

    done = sync(str(source), str(target))

    assert done.returncode == 0, done.stderr
    assert task_ids(target) == ["a", "b"]
    assert event_keys(target) == [("a", 1), ("a", 2), ("b", 1)]
    assert rows(target, "SELECT model FROM model_usage") == [("dst-model",)]
    assert "2 task row(s) added" in done.stdout
    assert "3 event row(s) added" in done.stdout


def test_source_is_never_modified(tmp_path: Path) -> None:
    """The source database is untouched, including its event rowids."""
    source, target = tmp_path / "src.db", tmp_path / "dst.db"
    src = make_db(source)
    add_task(src, "a", events=2)
    src.close()
    make_db(target).close()
    before = rows(source, "SELECT * FROM events ORDER BY id")

    assert sync(str(source), str(target)).returncode == 0

    assert rows(source, "SELECT * FROM events ORDER BY id") == before
    assert task_ids(source) == ["a"]


def test_repeated_sync_is_a_no_op(tmp_path: Path) -> None:
    """A second sync of unchanged databases copies nothing."""
    source, target = tmp_path / "src.db", tmp_path / "dst.db"
    src = make_db(source)
    add_task(src, "a", events=3)
    src.close()
    make_db(target).close()

    assert sync(str(source), str(target)).returncode == 0
    second = sync(str(source), str(target))

    assert second.returncode == 0
    assert "0 task row(s) added, 0 event row(s) added" in second.stdout
    assert event_keys(target) == [("a", 1), ("a", 2), ("a", 3)]


def test_repeated_sync_without_unique_index_does_not_duplicate(tmp_path: Path) -> None:
    """De-duplication does not depend on a unique (task_id, seq) index."""
    source, target = tmp_path / "src.db", tmp_path / "dst.db"
    src = make_db(source, unique_event_index=False)
    add_task(src, "a", events=2)
    src.close()
    make_db(target, unique_event_index=False).close()

    assert sync(str(source), str(target), "--full").returncode == 0
    assert sync(str(source), str(target), "--full").returncode == 0

    assert event_keys(target) == [("a", 1), ("a", 2)]


def test_incremental_sync_ships_only_new_rows(tmp_path: Path) -> None:
    """After the first sync only new tasks and later events travel."""
    source, target = tmp_path / "src.db", tmp_path / "dst.db"
    src = make_db(source)
    add_task(src, "a", steps=2, events=2)
    add_task(src, "b", steps=5, events=4)
    src.close()
    make_db(target).close()
    assert sync(str(source), str(target)).returncode == 0

    src = sqlite3.connect(source, isolation_level=None)
    append_events(src, "a", 3, 2)
    add_task(src, "c", steps=1, events=1)
    src.close()
    second = sync(str(source), str(target))

    assert second.returncode == 0
    assert "1 task row(s) added, 3 event row(s) added" in second.stdout
    assert task_ids(target) == ["a", "b", "c"]
    assert event_keys(target) == [
        ("a", 1),
        ("a", 2),
        ("a", 3),
        ("a", 4),
        ("b", 1),
        ("b", 2),
        ("b", 3),
        ("b", 4),
        ("c", 1),
    ]


def test_an_existing_task_row_is_never_modified(tmp_path: Path) -> None:
    """A task id the target already has leaves the target's row intact.

    Task ids are unique and a task row is immutable once created, so two
    copies of one id are the same row; whatever the target recorded stays.
    """
    source, target = tmp_path / "src.db", tmp_path / "dst.db"
    src = make_db(source)
    add_task(src, "a", steps=80, result="differs")
    add_task(src, "b", steps=1)
    src.close()
    dst = make_db(target)
    add_task(dst, "a", steps=2, result="kept", end_ts=99)
    dst.close()

    done = sync(str(source), str(target))

    assert done.returncode == 0
    assert rows(
        target, "SELECT id, steps, result FROM task_history ORDER BY id"
    ) == [("a", 2, "kept"), ("b", 1, "ok")]
    assert "1 task row(s) added, 0 event row(s) added" in done.stdout


def test_a_differing_copy_never_travels_again(tmp_path: Path) -> None:
    """Row contents are never compared: a known id ships nothing.

    Even ``--full``, which ships every source row, cannot overwrite a row
    the target already has.
    """
    source, target = tmp_path / "src.db", tmp_path / "dst.db"
    src = make_db(source)
    add_task(src, "a", steps=80, result="differs")
    src.close()
    dst = make_db(target)
    add_task(dst, "a", steps=2, result="kept")
    dst.close()

    plain = sync(str(source), str(target))
    full = sync(str(source), str(target), "--full")

    assert plain.returncode == 0 and full.returncode == 0
    assert "0 task row(s) added" in plain.stdout
    assert "0 task row(s) added" in full.stdout
    assert rows(target, "SELECT steps, result FROM task_history") == [(2, "kept")]


def test_removed_mode_flags_are_rejected(tmp_path: Path) -> None:
    """The retired ``--force`` and ``--insert-only`` flags are errors."""
    source, target = tmp_path / "src.db", tmp_path / "dst.db"
    make_db(source).close()
    make_db(target).close()

    for flag in ("--force", "--insert-only"):
        done = sync(str(source), str(target), flag)
        assert done.returncode == 2, done.stderr
        assert "unrecognized arguments" in done.stderr


def test_event_rowids_never_collide(tmp_path: Path) -> None:
    """Overlapping ``events.id`` values on both sides are not a conflict."""
    source, target = tmp_path / "src.db", tmp_path / "dst.db"
    src = make_db(source)
    add_task(src, "a", events=3)
    src.close()
    dst = make_db(target)
    add_task(dst, "z", events=3)
    dst.close()
    assert rows(source, "SELECT id FROM events") == rows(target, "SELECT id FROM events")

    done = sync(str(source), str(target))

    assert done.returncode == 0
    assert event_keys(target) == [
        ("a", 1),
        ("a", 2),
        ("a", 3),
        ("z", 1),
        ("z", 2),
        ("z", 3),
    ]
    ids = [r[0] for r in rows(target, "SELECT id FROM events")]
    assert len(set(ids)) == 6


def test_null_task_ids_are_skipped(tmp_path: Path) -> None:
    """Rows with a NULL primary key are never copied or duplicated."""
    source, target = tmp_path / "src.db", tmp_path / "dst.db"
    src = make_db(source)
    add_task(src, None)
    add_task(src, "a", events=1)
    src.close()
    make_db(target).close()

    assert sync(str(source), str(target)).returncode == 0
    assert sync(str(source), str(target)).returncode == 0

    assert task_ids(target) == ["a"]
    assert event_keys(target) == [("a", 1)]


def test_dry_run_writes_nothing(tmp_path: Path) -> None:
    """``--dry-run`` reports the changes and leaves the target unchanged."""
    source, target = tmp_path / "src.db", tmp_path / "dst.db"
    src = make_db(source)
    add_task(src, "a", events=2)
    src.close()
    make_db(target).close()

    done = sync(str(source), str(target), "--dry-run")

    assert done.returncode == 0
    assert "would add 1 task row(s) and 2 event row(s)" in done.stdout
    assert task_ids(target) == []
    assert event_keys(target) == []


def test_events_of_partially_synced_task_catch_up(tmp_path: Path) -> None:
    """Events added to an already-synced task are picked up later."""
    source, target = tmp_path / "src.db", tmp_path / "dst.db"
    src = make_db(source)
    add_task(src, "a", steps=1, events=1)
    src.close()
    make_db(target).close()
    assert sync(str(source), str(target)).returncode == 0

    src = sqlite3.connect(source, isolation_level=None)
    append_events(src, "a", 2, 2)
    src.close()
    done = sync(str(source), str(target))

    assert done.returncode == 0
    assert event_keys(target) == [("a", 1), ("a", 2), ("a", 3)]


def test_missing_databases_are_reported(tmp_path: Path) -> None:
    """A missing source or target is an error, not a fresh empty file."""
    source, target = tmp_path / "src.db", tmp_path / "dst.db"
    make_db(source).close()

    missing_target = sync(str(source), str(target))
    missing_source = sync(str(tmp_path / "nope.db"), str(source))

    assert missing_target.returncode == 1
    assert "database not found" in missing_target.stderr
    assert not target.exists()
    assert missing_source.returncode == 1
    assert "database not found" in missing_source.stderr


# The sync_db command line; the database named first is moved away when SQLite is first asked
# to open one, after the sync found the file in place.  The audit hook is the interpreter's
# own notice of that open: no part of the sync is replaced.
VANISH_AT_OPEN = """
import os, sys
from kiss.scripts import sync_db

def vanish(event, args):
    if event == "sqlite3.connect" and os.path.exists(sys.argv[1]):
        os.rename(sys.argv[1], sys.argv[1] + ".moved")

sys.addaudithook(vanish)
sys.exit(sync_db.main(sys.argv[2:]))
"""


@pytest.mark.parametrize(("victim", "flags"), [("dst.db", ()), ("src.db", ("--full",))])
def test_a_database_moved_away_before_it_is_opened_is_not_recreated(
    tmp_path: Path, victim: str, flags: tuple[str, ...]
) -> None:
    """Finding the file and opening it are two steps: the open must not create what is gone.

    It left an empty database where one was being moved, even the source it only reads.
    """
    source, target = tmp_path / "src.db", tmp_path / "dst.db"
    src = make_db(source)
    add_task(src, "a", events=1)
    src.close()
    make_db(target).close()
    moved = tmp_path / victim
    command = [sys.executable, "-c", VANISH_AT_OPEN, str(moved), str(source), str(target), *flags]

    done = subprocess.run(
        command, capture_output=True, text=True, check=False, env=source_pinned_env(),
        timeout=120,
    )

    assert done.returncode == 1, done.stderr
    assert "unable to open database" in done.stderr
    assert not moved.exists()
    assert task_ids(tmp_path / f"{victim}.moved") == (["a"] if victim == "src.db" else [])


@posix_only("a question mark cannot appear in a Windows file name")
def test_uri_syntax_in_a_database_path_is_part_of_its_name(tmp_path: Path) -> None:
    """``?``, ``#`` and ``%41`` name the file, also of a WAL-mode source another connection has."""
    source, target = tmp_path / "s?r#c%41.db", tmp_path / "d?s#t%41.db"
    src = make_db(source)
    src.execute("PRAGMA journal_mode=WAL")
    add_task(src, "a", events=1)
    make_db(target).close()

    done = sync(str(source), str(target), timeout=120)

    src.close()
    assert done.returncode == 0, done.stderr
    assert event_keys(target) == [("a", 1)]
    assert sorted(path.name for path in tmp_path.iterdir()) == ["d?s#t%41.db", "s?r#c%41.db"]


def test_same_database_is_rejected(tmp_path: Path) -> None:
    """Syncing a database onto itself is refused."""
    source = tmp_path / "src.db"
    make_db(source).close()

    done = sync(str(source), str(source))

    assert done.returncode == 1
    assert "same database" in done.stderr


def test_target_without_the_schema_is_reported(tmp_path: Path) -> None:
    """A target that lacks the expected tables produces a clear error."""
    source, target = tmp_path / "src.db", tmp_path / "dst.db"
    make_db(source).close()
    other = sqlite3.connect(target)
    try:
        other.execute("CREATE TABLE other (x INTEGER)")
    finally:
        other.close()

    done = sync(str(source), str(target))

    assert done.returncode == 1
    assert "task_history" in done.stderr


def test_only_events_above_the_targets_highest_seq_travel(tmp_path: Path) -> None:
    """Events are append-only, so a routine sync never looks below the highest seq.

    A hole the writer never produces is not searched for -- that is what
    keeps the sync from reading the events table -- so it stays until a
    ``--full`` sync ships everything and the merge's de-duplication fills
    it.
    """
    source, target = tmp_path / "src.db", tmp_path / "dst.db"
    src = make_db(source)
    add_task(src, "a", events=4)
    src.close()
    dst = make_db(target)
    add_task(dst, "a", events=0)
    append_events(dst, "a", 1, 1)
    append_events(dst, "a", 3, 1)
    dst.close()

    done = sync(str(source), str(target))

    assert done.returncode == 0, done.stderr
    assert event_keys(target) == [("a", 1), ("a", 3), ("a", 4)]
    assert "1 event row(s) added" in done.stdout

    done = sync("--full", str(source), str(target))

    assert done.returncode == 0, done.stderr
    assert event_keys(target) == [("a", 1), ("a", 2), ("a", 3), ("a", 4)]
    assert "1 event row(s) added" in done.stdout


def test_a_task_the_target_has_without_events_gets_them_all(tmp_path: Path) -> None:
    """A task row that arrived ahead of its events reports no highest seq."""
    source, target = tmp_path / "src.db", tmp_path / "dst.db"
    src = make_db(source)
    add_task(src, "a", events=3)
    add_task(src, "b", events=2)
    src.close()
    dst = make_db(target)
    add_task(dst, "a", events=0)
    add_task(dst, "b", events=2)
    dst.close()

    done = sync(str(source), str(target))

    assert done.returncode == 0, done.stderr
    assert event_keys(target) == [("a", 1), ("a", 2), ("a", 3), ("b", 1), ("b", 2)]
    assert "3 event row(s) added" in done.stdout


def test_events_of_a_task_without_a_task_row_do_not_travel(tmp_path: Path) -> None:
    """``events.task_id`` references ``task_history``; orphans are never looked at.

    Neither for a target without the task nor, above the events it has,
    for a target that holds a task of that id.
    """
    source, empty, holding = (tmp_path / name for name in ("src.db", "empty.db", "holding.db"))
    src = make_db(source)
    add_task(src, "a", events=1)
    append_events(src, "orphan", 1, 2)
    src.close()
    make_db(empty).close()
    dst = make_db(holding)
    add_task(dst, "orphan", events=1)
    dst.close()

    for target, expected in ((empty, [("a", 1)]), (holding, [("a", 1), ("orphan", 1)])):
        done = sync(str(source), str(target))

        assert done.returncode == 0, done.stderr
        assert event_keys(target) == expected


CRON_MARKER = "You are running as an unattended scheduled automation (cron job)."
"""First sentence of the cron preamble (``history_columns.CRON_TASK_MARKER``)."""


def column_info(path: Path, table: str) -> dict[str, tuple[str, int, str | None]]:
    """Map each column of a table to its ``(type, notnull, default)`` declaration."""
    return {
        row[1]: (row[2], row[3], row[4])
        for row in rows(path, f"PRAGMA table_info({table})")
    }


def upgrade(conn: sqlite3.Connection) -> None:
    """Give a task table the columns a later release added (as the daemon does)."""
    conn.execute("ALTER TABLE task_history ADD COLUMN success INTEGER")
    conn.execute("ALTER TABLE task_history ADD COLUMN is_cron INTEGER DEFAULT 0")
    conn.execute("ALTER TABLE task_history ADD COLUMN machine TEXT DEFAULT ''")


def test_a_target_from_an_older_release_gains_the_source_columns(tmp_path: Path) -> None:
    """The deploy syncs before it upgrades the remote, so the target's table
    is one release behind the source's: it gets the source's columns, with
    the source's declarations, and the incoming rows keep their values."""
    source, target = tmp_path / "src.db", tmp_path / "dst.db"
    src = make_db(source)
    upgrade(src)
    add_task(src, "a", events=1)
    src.execute("UPDATE task_history SET success = 1, is_cron = 1 WHERE id = 'a'")
    add_task(src, "b", task="plain new task")
    src.execute("UPDATE task_history SET success = 0 WHERE id = 'b'")
    src.close()
    dst = make_db(target)
    # Rows the target wrote before the column existed: a cron run and a
    # sub-task of it, recognisable only by their traces.
    add_task(dst, "old-cron", task=CRON_MARKER + " Check the mail.")
    add_task(dst, "old-child", task="look at the inbox", parent_task_id="old-cron")
    add_task(dst, "old-plain", task="an ordinary old task")
    dst.close()

    done = sync(str(source), str(target))

    assert done.returncode == 0, done.stderr
    assert "column(s) success, is_cron, machine added to task_history" in done.stdout
    assert "is_cron worked out for the rows written without" in done.stdout
    info = column_info(target, "task_history")
    assert info["success"] == ("INTEGER", 0, None)
    assert info["is_cron"] == ("INTEGER", 0, "0")
    assert column_info(target, "task_history") == column_info(source, "task_history")
    assert rows(
        target, "SELECT id, success, is_cron FROM task_history ORDER BY id"
    ) == [
        ("a", 1, 1),
        ("b", 0, 0),
        ("old-child", None, 1),
        ("old-cron", None, 1),
        ("old-plain", None, 0),
    ]
    assert event_keys(target) == [("a", 1)]
    # The databases now share a schema: the next sync has nothing to do.
    again = sync(str(source), str(target))
    assert again.returncode == 0, again.stderr
    assert "0 task row(s) added" in again.stdout and "column(s)" not in again.stdout


def test_rows_from_an_older_release_get_the_columns_worked_out(tmp_path: Path) -> None:
    """Pulling from a remote still on the older release: its rows lack the
    target's newer columns, which take their defaults -- except that the
    daemon's backfill decides ``is_cron`` for them, as it would have when
    adding the column, so a cron run from the remote is not filed as a
    plain task for good (task rows are never updated once present)."""
    source, target = tmp_path / "src.db", tmp_path / "dst.db"
    src = make_db(source)
    add_task(src, "remote-cron", task=CRON_MARKER + " Check the mail.", events=2)
    add_task(src, "remote-child", task="a sub-task", parent_task_id="remote-cron")
    add_task(src, "remote-rundir", task="/good_morning")
    src.execute(
        "UPDATE task_history SET work_dir = '/home/u/.kiss/cron/runs/good-abc'"
        " WHERE id = 'remote-rundir'"
    )
    add_task(src, "remote-plain", task="an ordinary task")
    src.close()
    dst = make_db(target)
    upgrade(dst)
    add_task(dst, "local", task=CRON_MARKER + " Already stamped?")
    dst.execute("UPDATE task_history SET success = 1 WHERE id = 'local'")
    dst.close()

    done = sync(str(source), str(target))

    assert done.returncode == 0, done.stderr
    assert "4 task row(s) added" in done.stdout
    assert "column(s)" not in done.stdout
    assert "is_cron worked out for the rows written without" in done.stdout
    assert rows(
        target, "SELECT id, success, is_cron FROM task_history ORDER BY id"
    ) == [
        ("local", 1, 1),
        ("remote-child", None, 1),
        ("remote-cron", None, 1),
        ("remote-plain", None, 0),
        ("remote-rundir", None, 1),
    ]
    assert event_keys(target) == [("remote-cron", 1), ("remote-cron", 2)]
    assert column_info(target, "task_history") != column_info(source, "task_history")


def test_each_side_may_have_a_column_the_other_lacks(tmp_path: Path) -> None:
    """Two machines on two different newer releases: the target gains the
    source's column, the source's rows take the default of the target's."""
    source, target = tmp_path / "src.db", tmp_path / "dst.db"
    src = make_db(source)
    src.execute("ALTER TABLE task_history ADD COLUMN only_source TEXT DEFAULT 's'")
    add_task(src, "a")
    src.close()
    dst = make_db(target)
    dst.execute("ALTER TABLE task_history ADD COLUMN only_target TEXT DEFAULT 't'")
    add_task(dst, "b")
    dst.close()

    done = sync(str(source), str(target))

    assert done.returncode == 0, done.stderr
    assert rows(
        target, "SELECT id, only_source, only_target FROM task_history ORDER BY id"
    ) == [("a", "s", "t"), ("b", "s", "t")]


def test_a_synced_row_keeps_the_machine_it_ran_on(tmp_path: Path) -> None:
    """A row that ran on a third machine keeps its name; this machine's own rows read ''.

    The extract stamps the source's own rows with the source's host
    name and the merge clears the stamp of rows that ran on the
    target's host; source and target share a host here, so the stamp
    is cleared -- ``test_remote_round_trip`` sees it survive.
    """
    source, target = tmp_path / "src.db", tmp_path / "dst.db"
    src = make_db(source)
    src.execute("ALTER TABLE task_history ADD COLUMN machine TEXT DEFAULT ''")
    add_task(src, "here")
    add_task(src, "lab-task")
    lab = f"not-{sync_db.host_name()}"  # never this machine's name
    src.execute("UPDATE task_history SET machine = ? WHERE id = 'lab-task'", (lab,))
    src.close()
    make_db(target).close()

    done = sync(str(source), str(target))

    assert done.returncode == 0, done.stderr
    assert rows(target, "SELECT id, machine FROM task_history ORDER BY id") == [
        ("here", ""), ("lab-task", lab),
    ]
    assert rows(source, "SELECT id, machine FROM task_history ORDER BY id") == [
        ("here", ""), ("lab-task", lab),
    ]


def test_the_event_table_gains_the_source_columns_too(tmp_path: Path) -> None:
    """A column added to ``events`` travels the same way, rowid alias aside."""
    source, target = tmp_path / "src.db", tmp_path / "dst.db"
    src = make_db(source)
    src.execute("ALTER TABLE events ADD COLUMN origin TEXT NOT NULL DEFAULT 'local'")
    add_task(src, "a", events=2)
    src.execute("UPDATE events SET origin = 'replayed' WHERE seq = 2")
    src.close()
    make_db(target).close()

    done = sync(str(source), str(target))

    assert done.returncode == 0, done.stderr
    assert "column(s) origin added to events" in done.stdout
    assert column_info(target, "events")["origin"] == ("TEXT", 1, "'local'")
    assert rows(target, "SELECT seq, origin FROM events ORDER BY seq") == [
        (1, "local"),
        (2, "replayed"),
    ]


def test_a_dry_run_rolls_the_added_columns_back(tmp_path: Path) -> None:
    """A dry run reports the columns it would add and leaves the schema alone."""
    source, target = tmp_path / "src.db", tmp_path / "dst.db"
    src = make_db(source)
    upgrade(src)
    add_task(src, "a")
    src.close()
    dst = make_db(target)
    add_task(dst, "old-cron", task=CRON_MARKER + " Check the mail.")
    dst.close()
    before = column_info(target, "task_history")

    done = sync(str(source), str(target), "--dry-run")

    assert done.returncode == 0, done.stderr
    assert "column(s) success, is_cron, machine would be added to task_history" in done.stdout
    assert "is_cron would be worked out" in done.stdout
    assert column_info(target, "task_history") == before
    assert task_ids(target) == ["old-cron"]


def test_a_column_add_column_cannot_express_is_refused(tmp_path: Path) -> None:
    """A ``NOT NULL`` column without a default cannot be added to a table
    that has rows -- the daemon could not have added it either -- so the
    sync stops before touching anything rather than guess a value."""
    source, target = tmp_path / "src.db", tmp_path / "dst.db"
    src = make_db(source)
    src.executescript(
        """
        DROP TABLE task_history;
        CREATE TABLE task_history (
            id TEXT PRIMARY KEY,
            timestamp REAL NOT NULL,
            task TEXT NOT NULL,
            strict TEXT NOT NULL,
            parent_task_id TEXT DEFAULT ''
        );
        """
    )
    src.execute(
        "INSERT INTO task_history (id, timestamp, task, strict) VALUES ('a', 1, 't', 'x')"
    )
    src.close()
    dst = make_db(target)
    add_task(dst, "b")
    dst.close()

    done = sync(str(source), str(target))

    assert done.returncode == 1
    assert "NOT NULL column 'strict' without a default" in done.stderr
    assert task_ids(target) == ["b"]
    assert "strict" not in column_info(target, "task_history")


class MigrateAfterTheSchemaCopy:
    """A ``sys.setprofile`` hook that renames a task column of a source database once.

    The rename is committed from another connection the moment the extract's
    ``_create_delta_tables`` returns, between its copy of the schema and of the rows.
    """

    def __init__(self, source: Path) -> None:
        """Watch for the schema copy of an extract from *source*, a WAL-mode database."""
        self.source = source
        self.migrated = False

    def __call__(self, frame: Any, event: str, arg: object) -> None:
        """Commit the rename on the first return from ``_create_delta_tables``."""
        del arg
        schema_copy = sync_db._create_delta_tables.__code__
        if event == "return" and frame.f_code is schema_copy and not self.migrated:
            self.migrated = True
            conn = sqlite3.connect(self.source, isolation_level=None, timeout=60.0)
            try:
                conn.execute("ALTER TABLE task_history RENAME COLUMN m0 TO m1")
            finally:
                conn.close()


def test_a_source_migrated_during_the_extract_is_read_at_one_instant(tmp_path: Path) -> None:
    """The extract takes the schema and the rows of a live source from one snapshot.

    Another connection renames a column of the WAL-mode source between the extract's
    copy of the schema and its copy of the rows: read apart, the rows named a column
    the delta's table did not have and the sync died.
    """
    source, target = tmp_path / "src.db", tmp_path / "dst.db"
    src = make_db(source)
    src.execute("PRAGMA journal_mode=WAL")
    src.execute("ALTER TABLE task_history ADD COLUMN m0 TEXT DEFAULT ''")
    add_task(src, "a", events=1)
    src.close()
    make_db(target).close()
    runner = sync_db.Runner("python3", None, [])
    ends = sync_db.Location(str(source)), sync_db.Location(str(target))
    gate, profiler = MigrateAfterTheSchemaCopy(source), sys.getprofile()
    sys.setprofile(gate)
    try:
        sync_db.synchronize(*ends, runner)
    finally:
        sys.setprofile(profiler)
    assert gate.migrated
    assert "m1" in column_info(source, "task_history")  # the rename was committed
    assert task_ids(target) == ["a"] and event_keys(target) == [("a", 1)]
    assert "m0" in column_info(target, "task_history")


def test_dry_run_reports_what_a_real_run_would_do(tmp_path: Path) -> None:
    """A dry run applies the merge rules instead of counting the delta."""
    source, target = tmp_path / "src.db", tmp_path / "dst.db"
    src = make_db(source)
    add_task(src, "a", steps=2, result="early")
    add_task(src, "b", steps=1, events=2)
    src.close()
    dst = make_db(target)
    add_task(dst, "a", steps=40, result="late", end_ts=99)
    dst.close()

    done = sync(str(source), str(target), "--dry-run")

    assert done.returncode == 0, done.stderr
    assert "would add 1 task row(s) and 2 event row(s)" in done.stdout
    assert task_ids(target) == ["a"]
    assert rows(target, "SELECT steps FROM task_history") == [(40,)]
    assert event_keys(target) == []


@posix_only("a colon cannot appear in a Windows file name (it denotes a stream)")
def test_relative_path_with_a_colon_stays_local(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``./a:b.db`` is a file name, not a host name."""
    monkeypatch.chdir(tmp_path)
    src = make_db(tmp_path / "s:1.db")
    add_task(src, "a", events=1)
    src.close()
    make_db(tmp_path / "t:2.db").close()

    done = sync("./s:1.db", "./t:2.db")

    assert done.returncode == 0, done.stderr
    assert task_ids(tmp_path / "t:2.db") == ["a"]


def test_duplicate_natural_keys_are_reported(tmp_path: Path) -> None:
    """Two source events sharing (task_id, seq) produce a warning."""
    source, target = tmp_path / "src.db", tmp_path / "dst.db"
    src = make_db(source, unique_event_index=False)
    add_task(src, "a", events=1)
    append_events(src, "a", 1, 1)
    src.close()
    make_db(target, unique_event_index=False).close()

    done = sync(str(source), str(target))

    assert done.returncode == 0, done.stderr
    assert "shared by more than one event row" in done.stderr


def test_unexpected_constraint_failure_aborts_the_merge(tmp_path: Path) -> None:
    """A row the target rejects fails the sync instead of vanishing."""
    source, target = tmp_path / "src.db", tmp_path / "dst.db"
    src = make_db(source)
    add_task(src, "a", events=1)
    src.close()
    dst = make_db(target)
    dst.execute(
        "CREATE TRIGGER no_events BEFORE INSERT ON events"
        " BEGIN SELECT RAISE(ABORT, 'events are frozen'); END"
    )
    dst.close()

    done = sync(str(source), str(target))

    assert done.returncode == 1
    assert "events are frozen" in done.stderr
    # ``synchronize``, which the peer sync calls, reports SQLite's failure as its own error.
    ends = sync_db.Location(str(source)), sync_db.Location(str(target))
    with pytest.raises(sync_db.SyncError, match="events are frozen"):
        sync_db.synchronize(*ends, sync_db.Runner("python3", None, []))
    assert task_ids(target) == []
    assert event_keys(target) == []


def test_a_hole_in_a_target_without_the_unique_index_is_filled_by_full(
    tmp_path: Path,
) -> None:
    """``--full`` fills a hole through the anti-join path too, without duplicating."""
    source, target = tmp_path / "src.db", tmp_path / "dst.db"
    src = make_db(source, unique_event_index=False)
    add_task(src, "a", events=3)
    src.close()
    dst = make_db(target, unique_event_index=False)
    add_task(dst, "a")
    append_events(dst, "a", 1, 1)
    append_events(dst, "a", 1, 1)
    append_events(dst, "a", 3, 1)
    dst.close()

    done = sync("--full", str(source), str(target))

    assert done.returncode == 0, done.stderr
    assert event_keys(target) == [("a", 1), ("a", 1), ("a", 2), ("a", 3)]


def test_partial_unique_index_on_the_target(tmp_path: Path) -> None:
    """A partial unique index cannot be an ON CONFLICT target."""
    source, target = tmp_path / "src.db", tmp_path / "dst.db"
    src = make_db(source, unique_event_index=False)
    add_task(src, "a", events=2)
    src.close()
    dst = make_db(target, unique_event_index=False)
    dst.execute(
        "CREATE UNIQUE INDEX idx_part ON events(task_id, seq) WHERE seq >= 0"
    )
    dst.close()

    assert sync(str(source), str(target)).returncode == 0
    assert sync(str(source), str(target), "--full").returncode == 0

    assert event_keys(target) == [("a", 1), ("a", 2)]


def test_reversed_unique_index_on_the_target(tmp_path: Path) -> None:
    """A unique index declared (seq, task_id) is still the natural key."""
    source, target = tmp_path / "src.db", tmp_path / "dst.db"
    src = make_db(source, unique_event_index=False)
    add_task(src, "a", events=1)
    append_events(src, "a", 1, 1)
    src.close()
    dst = make_db(target, unique_event_index=False)
    dst.execute("CREATE UNIQUE INDEX idx_rev ON events(seq, task_id)")
    dst.close()

    done = sync(str(source), str(target))

    assert done.returncode == 0, done.stderr
    assert event_keys(target) == [("a", 1)]


def test_a_minimal_schema_still_syncs(tmp_path: Path) -> None:
    """A schema with only the required columns syncs insert-only too."""
    source, target = tmp_path / "src.db", tmp_path / "dst.db"
    ddl = (
        "CREATE TABLE task_history (id TEXT PRIMARY KEY, task TEXT NOT NULL,"
        " result TEXT DEFAULT '');"
        " CREATE TABLE events (task_id TEXT NOT NULL, seq INTEGER NOT NULL,"
        " event_json TEXT NOT NULL, timestamp REAL NOT NULL);"
    )
    for path, note in ((source, "from the source"), (target, "from the target")):
        conn = sqlite3.connect(path, isolation_level=None)
        conn.executescript(ddl)
        conn.execute(
            "INSERT INTO task_history (id, task, result) VALUES ('a', 't', ?)", (note,)
        )
        conn.execute(
            "INSERT INTO task_history (id, task, result) VALUES (?, 't', '')",
            (f"only {note}",),
        )
        conn.close()

    done = sync(str(source), str(target))

    assert done.returncode == 0, done.stderr
    assert "1 task row(s) added" in done.stdout
    assert rows(target, "SELECT result FROM task_history WHERE id = 'a'") == [
        ("from the target",)
    ]
    assert sorted(task_ids(target)) == [
        "a",
        "only from the source",
        "only from the target",
    ]


def test_without_rowid_event_table(tmp_path: Path) -> None:
    """Tables that have no rowid are copied through the direct path."""
    source, target = tmp_path / "src.db", tmp_path / "dst.db"
    ddl = (
        "CREATE TABLE task_history (id TEXT PRIMARY KEY, timestamp REAL NOT NULL,"
        " task TEXT NOT NULL, steps INTEGER DEFAULT 0, result TEXT DEFAULT '',"
        " end_ts INTEGER DEFAULT 0);"
        " CREATE TABLE events (task_id TEXT NOT NULL, seq INTEGER NOT NULL,"
        " event_json TEXT NOT NULL, timestamp REAL NOT NULL,"
        " PRIMARY KEY (task_id, seq)) WITHOUT ROWID;"
    )
    for path in (source, target):
        conn = sqlite3.connect(path, isolation_level=None)
        conn.executescript(ddl)
        conn.close()
    src = sqlite3.connect(source, isolation_level=None)
    add_task(src, "a", events=2)
    src.close()

    done = sync(str(source), str(target))

    assert done.returncode == 0, done.stderr
    assert event_keys(target) == [("a", 1), ("a", 2)]
    assert rows(target, "SELECT event_json FROM events ORDER BY seq") == [
        ('{"n": 1}',),
        ('{"n": 2}',),
    ]


def test_column_named_rowid_is_not_confused(tmp_path: Path) -> None:
    """A real column called ``rowid``, which shadows SQLite's own, does not break the fast path.

    ALTER TABLE cannot add a column of that name, so the tables are created with it.
    """
    source, target = tmp_path / "src.db", tmp_path / "dst.db"
    ddl = TASK_DDL
    for last_column in ("parent_task_id TEXT DEFAULT ''", "timestamp REAL NOT NULL"):
        ddl = ddl.replace(f"    {last_column}\n);", f"    {last_column},\n    rowid TEXT\n);")
    for path in (source, target):
        conn = sqlite3.connect(path, isolation_level=None)
        conn.executescript(ddl + UNIQUE_EVENT_INDEX + ";")
        conn.close()
    src = sqlite3.connect(source, isolation_level=None)
    add_task(src, "a", events=2)
    src.execute("UPDATE events SET rowid = 'event-' || seq")
    src.execute("UPDATE task_history SET rowid = 'task-a'")
    src.close()

    done = sync(str(source), str(target))

    assert done.returncode == 0, done.stderr
    assert rows(target, "SELECT rowid FROM task_history") == [("task-a",)]
    assert rows(target, "SELECT seq, rowid FROM events ORDER BY seq") == [
        (1, "event-1"), (2, "event-2"),
    ]
    assert rows(target, "SELECT count(DISTINCT id), typeof(id) FROM events") == [(2, "integer")]


@pytest.mark.skipif(is_root(), reason="root writes to a file whatever its mode")
def test_dry_run_needs_a_writable_target(tmp_path: Path) -> None:
    """A read-only target is reported instead of failing obscurely."""
    source, target = tmp_path / "src.db", tmp_path / "dst.db"
    src = make_db(source)
    add_task(src, "a", events=1)
    src.close()
    make_db(target).close()
    target.chmod(0o444)
    try:
        done = sync(str(source), str(target), "--dry-run")
    finally:
        target.chmod(0o644)

    assert done.returncode == 1
    assert "cannot write to" in done.stderr
    assert "dry run needs" in done.stderr


@posix_only("limits the file size with bash's ulimit")
def test_a_target_that_cannot_grow_fails_with_the_cause(tmp_path: Path) -> None:
    """A merge the disk refuses reports the I/O error, and the target stays as it was.

    SQLite rolls the whole transaction back by itself after an I/O error, so the
    ``ROLLBACK`` issued next failed in turn (``cannot rollback - no transaction is
    active``) and that was the only thing reported.
    """
    source, target = tmp_path / "src.db", tmp_path / "dst.db"
    src = make_db(source)
    for number in range(12):
        add_task(src, f"s{number}", events=10, task="x" * 2000)
    src.close()
    dst = make_db(target)
    for number in range(40):
        add_task(dst, f"d{number}", events=30, task="y" * 2000)
    dst.close()
    kibibytes = target.stat().st_size // 1024 + 8  # room for 8 KiB more; the merge needs 72
    done = subprocess.run(
        ["bash", "-c", f'ulimit -f {kibibytes}; exec "$@"', "bash",
         sys.executable, "-m", "kiss.scripts.sync_db", str(source), str(target)],
        capture_output=True, text=True, check=False, env=source_pinned_env(), timeout=120,
    )
    assert done.returncode == 1
    assert done.stderr.rstrip().endswith("sync_db: disk I/O error"), done.stderr
    assert task_ids(target) == sorted(f"d{number}" for number in range(40))


# An ssh stand-in that runs the remote command here.  A sync that works goes through a real
# login (:func:`real_ssh`); this one is rewritten into the faults no ``sshd`` of a test can be
# made to produce: a remote shell that prints when it starts, a stream cut short, a remote
# file-size limit.
FAKE_SSH = """#!/bin/bash
while [ "$1" = -o ] || [ "$1" = -p ]; do shift 2; done
shift                       # drop the host argument
exec bash -c "$1"
"""

# An ssh stand-in that writes its arguments, one a line, to ``<itself>.argv`` and fails.
RECORDING_SSH = '#!/bin/bash\nprintf "%s\\n" "$@" > "$0.argv"\nexit 255\n'


def ssh_stand_in(tmp_path: Path, body: str = FAKE_SSH) -> tuple[Path, dict[str, str]]:
    """Install a bash script as the ``ssh`` the sync command line finds first on its PATH.

    Args:
        tmp_path: Directory the script's ``bin`` folder is made in.
        body: The script; a test may rewrite the returned file, which keeps its mode.

    Returns:
        The script's path and the environment that puts it on the PATH.
    """
    ssh = tmp_path / "bin" / "ssh"
    ssh.parent.mkdir()
    ssh.write_text(body)
    ssh.chmod(0o755)
    return ssh, source_pinned_env(PATH=f"{ssh.parent}{os.pathsep}{os.environ['PATH']}")


@pytest.fixture
def real_ssh(tmp_path: Path) -> Iterator[tuple[str, dict[str, str]]]:
    """A remote machine behind an ``sshd`` of the test's own, reached by the real ``ssh``.

    The remote phases so run as in a real sync: in a login of their own, under the
    system's ``python3``.  The test is skipped where there is no ``sshd`` or no
    ``ssh``; the server is stopped at the end.

    Returns:
        The login to name as the host of a database, and the environment that puts
        the client on the PATH.
    """
    if not (SSHD and REAL_SSH):
        pytest.skip("no sshd or ssh here")
    workdir = tmp_path / "sshd"
    bindir, home = workdir / "bin", workdir / "home"
    for directory in (bindir, home):
        directory.mkdir(parents=True)
    server = start_sshd(workdir, None, home=home)
    try:
        login = log_in_to(bindir, server, home)
        yield login, source_pinned_env(PATH=f"{bindir}{os.pathsep}{os.environ['PATH']}")
    finally:
        server.stop()


@posix_only("drives the script with a bash ssh stand-in and the OpenSSH client")
@pytest.mark.skipif(shutil.which("ssh") is None, reason="needs the OpenSSH client")
def test_a_host_that_never_answers_the_ssh_handshake_fails_the_sync(tmp_path: Path) -> None:
    """The real ``ssh`` gives up on a host that takes the connection and then says nothing.

    Nothing accepts on the listener, so ssh connects, sends its banner and waits for the
    host's: for ever before it had a connect deadline.  The command line puts the caller's
    own ``-o`` ahead of that default of ten seconds, and ssh takes the first value it is
    given, so the caller's one second wins.  The real ssh reads no configuration file
    (``-F /dev/null``), whose options could lead it past the listener or silence its
    diagnostic.  (The deadline for a connection that dies later, ServerAliveInterval,
    needs a real sshd to test.)
    """
    source = tmp_path / "src.db"
    make_db(source).close()
    recorder, env = ssh_stand_in(tmp_path, RECORDING_SSH)

    recorded = sync(str(source), "127.0.0.1:/x.db", "-o", "ConnectTimeout=1", env=env)

    assert "_manifest failed on 127.0.0.1 (exit 255)" in recorded.stderr
    argv = Path(f"{recorder}.argv").read_text().splitlines()
    assert argv.index("ConnectTimeout=1") < argv.index("ConnectTimeout=10")
    real = shlex.quote(shutil.which("ssh") or "")
    recorder.write_text(f'#!/bin/bash\nexec {real} -F /dev/null "$@"\n')
    with socket.create_server(("127.0.0.1", 0)) as silent:
        port = str(silent.getsockname()[1])
        done = sync(
            str(source), "127.0.0.1:/x.db", "--port", port, "-o", "ConnectTimeout=1", env=env
        )
    assert done.returncode == 1 and "timed out" in done.stderr, done.stderr
    assert "_manifest failed on 127.0.0.1 (exit 255)" in done.stderr


def ssh_available() -> bool:
    """Report whether the test's remote host answers a batch-mode ssh.

    Returns:
        True when ssh can run ``python3`` on the remote host.
    """
    try:
        done = subprocess.run(
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=10",
                REMOTE_HOST,
                "python3 -c 'print(1)'",
            ],
            capture_output=True,
            text=True,
            timeout=40,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return done.returncode == 0 and done.stdout.strip() == "1"


def remote_run(script: str, argument: str, stdin: str = "") -> str:
    """Run a small python snippet on the remote test host.

    Args:
        script: Python source executed with ``python3 -c``.
        argument: Single argument passed to the snippet as ``sys.argv[1]``.
        stdin: Text piped to the snippet.

    Returns:
        The snippet's stdout.
    """
    command = f"python3 -c {shlex.quote(script)} {shlex.quote(argument)}"
    done = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", REMOTE_HOST, command],
        input=stdin,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    return done.stdout


def test_remote_round_trip(tmp_path: Path) -> None:
    """Push rows to a remote database, then pull them back down."""
    if not REMOTE_HOST:
        pytest.skip("KISS_SYNC_TEST_HOST names no live ssh host")
    if not ssh_available():
        pytest.skip(f"no ssh access to {REMOTE_HOST}")
    make_dir = "import sys,tempfile\nprint(tempfile.mkdtemp(prefix=sys.argv[1]))\n"
    remote_dir = remote_run(make_dir, "kiss-sync-test-").strip()
    remote_db = f"{remote_dir}/history.db"
    local = tmp_path / "local.db"
    back = tmp_path / "back.db"
    src = make_db(local)
    add_task(src, "r1", steps=4, events=3)
    add_task(src, "r2", steps=1, events=1)
    src.close()
    make_db(back).close()
    try:
        remote_run(REMOTE_SCHEMA_SCRIPT, remote_db, TASK_DDL + UNIQUE_EVENT_INDEX + ";")
        push = sync(str(local), f"{REMOTE_HOST}:{remote_db}")
        assert push.returncode == 0, push.stderr
        assert "2 task row(s) added, 4 event row(s) added" in push.stdout

        again = sync(str(local), f"{REMOTE_HOST}:{remote_db}")
        assert again.returncode == 0, again.stderr
        assert "0 task row(s) added, 0 event row(s) added" in again.stdout

        # The remote copy names this machine as the one the tasks ran on.
        stamped = remote_run(
            "import socket,sqlite3,sys\n"
            "c=sqlite3.connect(sys.argv[1])\n"
            "print(sorted({r[0] for r in c.execute('SELECT machine FROM task_history')}))\n"
            "c.execute(\"INSERT INTO task_history (id, timestamp, task) VALUES ('r3', 1, 'r3')\")\n"
            "c.commit()\n"
            "print(socket.gethostname().strip().split('.')[0] or 'localhost')\n",
            remote_db,
        ).split()

        pull = sync(f"{REMOTE_HOST}:{remote_db}", str(back))
        assert pull.returncode == 0, pull.stderr
    finally:
        remote_run("import shutil,sys\nshutil.rmtree(sys.argv[1])\n", remote_dir)

    # A merge clears the stamp of rows that ran on its own machine; a host that shares
    # this machine's short name (the loopback host) clears both sides' stamps.
    here, there = sync_db.host_name(), stamped[1]
    assert stamped[0] == repr(["" if there == here else here])
    # Back home r1 and r2 are this machine's own rows again; r3 ran there.
    assert rows(back, "SELECT id, machine FROM task_history ORDER BY id") == [
        ("r1", ""), ("r2", ""), ("r3", "" if there == here else there),
    ]
    assert event_keys(back) == [("r1", 1), ("r1", 2), ("r1", 3), ("r2", 1)]


@posix_only("drives the script against a POSIX login")
def test_a_script_too_long_for_one_raw_argument_still_runs_on_the_remote(
    tmp_path: Path, real_ssh: tuple[str, dict[str, str]]
) -> None:
    """A remote phase travels in one command-line argument, which Linux caps at 128 KiB.

    The checkout here is the real one with the script grown by some 10 KB of comments:
    base64 of the plain sources was 7 KB short of the cap and no longer fitted (``OSError:
    Argument list too long: 'ssh'``), so the sources travel compressed.  Both directions
    run, and the merge on the remote uses the chat-summary module shipped with the script.
    """
    package = tmp_path / "kiss"
    script = package / "scripts" / "sync_db.py"
    script.parent.mkdir(parents=True)
    (package / "agents" / "sorcar").mkdir(parents=True)
    real = Path(sync_db.__file__).resolve()
    for module in sync_db.SHIPPED_MODULES.values():
        shutil.copy(real.parent.parent / module, package / module)
    columns_source = (package / sync_db.SHIPPED_MODULES["history_columns"]).read_text()
    script.write_text(
        real.read_text() + "".join(f"# {line}\n" for line in columns_source.splitlines())
    )
    login, env = real_ssh
    local, remote, back = (tmp_path / name for name in ("local.db", "remote.db", "back.db"))
    src = make_db(local)
    add_task(src, "r1", events=2, chat_id="c1", task="Plot the results")
    src.close()
    dst = make_db(remote)
    add_chats(dst)
    dst.close()
    make_db(back).close()
    for source, target in (
        (str(local), f"{login}:{remote}"),
        (f"{login}:{remote}", str(back)),
    ):
        done = subprocess.run(
            [sys.executable, str(script), source, target],
            capture_output=True, text=True, check=False, env=env, timeout=120,
        )
        assert done.returncode == 0, done.stderr
        assert "1 task row(s) added, 2 event row(s) added" in done.stdout
    assert chats(remote) == [("c1", "Plot the results", 1000000)]
    assert event_keys(back) == [("r1", 1), ("r1", 2)]


def test_a_machine_without_an_ssh_client_fails_like_any_other_sync_error(tmp_path: Path) -> None:
    """An ssh that cannot be started is reported in one line with exit status 1, not a traceback."""
    local = tmp_path / "local.db"
    make_db(local).close()
    done = sync(str(local), "me@fakehost:/remote.db", env=source_pinned_env(PATH=str(tmp_path)))
    assert done.returncode == 1
    assert done.stderr.splitlines()[-1].startswith("sync_db: cannot run ssh: "), done.stderr
    assert "Traceback" not in done.stderr


@posix_only("drives the script with a bash ssh stand-in")
def test_a_remote_shell_that_prints_fails_like_any_other_sync_error(tmp_path: Path) -> None:
    """What is not the gzip stream a phase writes is reported in one line, not a traceback.

    A remote start-up file that prints puts its text in front of the
    manifest (a push) or of the delta (a pull), and a connection that
    drops cuts them short; neither database changes.  A remote disk
    that refuses the delta is not such a stream's fault and keeps its
    own words.
    """
    ssh, env = ssh_stand_in(tmp_path)
    local, remote = tmp_path / "local.db", tmp_path / "remote.db"
    for path in (local, remote):
        conn = make_db(path)
        add_task(conn, path.stem, events=1)
        conn.close()
    ways = ((str(local), f"me@fakehost:{remote}"), (f"me@fakehost:{remote}", str(local)))

    for stand_in, complaint in (
        (FAKE_SSH.replace("exec ", "echo Welcome\nexec "), "Not a gzipped file (b'We')"),
        (FAKE_SSH.replace('exec bash -c "$1"', 'bash -c "$1" | head -c 12'), "ended before"),
    ):
        ssh.write_text(stand_in)
        for source, target in ways:
            done = sync(source, target, env=env)
            assert done.returncode == 1
            assert done.stderr.splitlines()[-1].startswith("sync_db: a phase's output is not")
            assert complaint in done.stderr
            assert "Traceback" not in done.stderr
    ssh.write_text(FAKE_SSH.replace("exec ", "ulimit -f 4\nexec "))
    done = sync(*ways[0], env=env)
    assert done.returncode == 1
    assert "File too large" in done.stderr and "is not the gzip stream" not in done.stderr
    assert task_ids(local) == ["local"]
    assert task_ids(remote) == ["remote"]


CHAT_DDL = """
CREATE TABLE chat_summaries (
    chat_id TEXT PRIMARY KEY,
    summary TEXT DEFAULT '',
    last_launched INTEGER DEFAULT 0
);
"""


def add_chats(conn: sqlite3.Connection, *chats: tuple[str | None, str, object]) -> None:
    """Create the ``chat_summaries`` table and insert ``(chat_id, summary, last_launched)`` rows."""
    conn.executescript(CHAT_DDL)
    conn.executemany("INSERT INTO chat_summaries VALUES (?, ?, ?)", chats)


def chats(path: Path) -> list[tuple]:
    """List every chat summary row of a database, ordered by chat id."""
    return rows(path, "SELECT chat_id, summary, last_launched FROM chat_summaries ORDER BY chat_id")


def test_chat_summaries_are_recomputed_from_the_merged_tasks(tmp_path: Path) -> None:
    """The target's row of every chat that received a task is rebuilt from its merged tasks.

    Neither side's existing row is copied or compared: the target's stale
    row and the source's (deliberately wrong) row are both ignored, the
    rebuilt summary covers the target's own older task as well as the
    arriving ones, ``last_launched`` is the newest task's launch instant,
    a chat the target never saw gets a row, chats that received nothing
    keep theirs, and sub-agent rows and tasks without a chat count for
    nothing.  A repeated sync recomputes nothing; a dry run reports and
    writes nothing.
    """
    source, target = tmp_path / "src.db", tmp_path / "dst.db"
    src = make_db(source)
    add_task(src, "a2", chat_id="c1", task="Then write the related work section.", timestamp=1200.0)
    add_task(src, "a3", chat_id="c1", task="run the tests", timestamp=1300.0, start_ts=1300500)
    add_task(src, "b1", chat_id="c2", task="Please plot the benchmark results as a bar chart")
    add_task(src, "s1", chat_id="c3", parent_task_id="b1", task="Sub-agent: gather numbers")
    add_task(src, "n1", chat_id="", task="No chat at all")
    add_chats(src, ("c1", "wrong on the source", 99999999), ("c2", "also wrong", 99999999))
    src.close()
    dst = make_db(target)
    add_task(dst, "a1", chat_id="c1", task="Write the introduction of the paper", timestamp=1100.0)
    add_chats(dst, ("c1", "stale", 1), ("c9", "kept", 9))
    dst.close()

    preview = sync(str(source), str(target), "--dry-run")
    assert preview.returncode == 0, preview.stderr
    assert "would add 5 task row(s) and 0 event row(s) and refresh 2 chat summary row(s)" in (
        preview.stdout
    )
    assert chats(target) == [("c1", "stale", 1), ("c9", "kept", 9)]

    done = sync(str(source), str(target))
    assert done.returncode == 0, done.stderr
    assert "5 task row(s) added, 0 event row(s) added, 2 chat summary row(s) refreshed" in (
        done.stdout
    )
    assert chats(target) == [
        ("c1", "Write the introduction of the paper", 1300500),
        ("c2", "plot the benchmark results as a bar chart", 1000000),
        ("c9", "kept", 9),
    ]
    assert chats(source) == [
        ("c1", "wrong on the source", 99999999),
        ("c2", "also wrong", 99999999),
    ]

    again = sync(str(source), str(target))
    assert again.returncode == 0, again.stderr
    assert "0 task row(s) added, 0 event row(s) added, 0 chat summary row(s) refreshed" in (
        again.stdout
    )

    # A full sync names every chat again and rebuilds the same rows.
    full = sync(str(source), str(target), "--full")
    assert full.returncode == 0 and "2 chat summary row(s) refreshed" in full.stdout
    assert chats(target)[:2] == [
        ("c1", "Write the introduction of the paper", 1300500),
        ("c2", "plot the benchmark results as a bar chart", 1000000),
    ]


def test_chat_summaries_need_the_table_on_the_target_only(tmp_path: Path) -> None:
    """A target from before the table existed syncs its tasks and gets no chat rows.

    Whether the source has the table is irrelevant: the target's rows are
    rebuilt from the arriving tasks.
    """
    source, target = tmp_path / "src.db", tmp_path / "dst.db"
    src = make_db(source)
    add_task(src, "a", events=1, chat_id="c1")
    add_chats(src, ("c1", "src one", 100))
    src.close()
    make_db(target).close()
    for extra in ((), ("--full",)):
        done = sync(str(source), str(target), *extra)
        assert done.returncode == 0, done.stderr
        assert "0 chat summary row(s) refreshed" in done.stdout
    assert rows(target, "SELECT name FROM sqlite_master WHERE name = 'chat_summaries'") == []
    assert task_ids(target) == ["a"]

    # The other way round: the target's rows are rebuilt from the arriving
    # tasks whether or not the source ever had the table -- or the column
    # that tells a sub-agent's row from a chat's own, which the target fills in.
    older, newer = tmp_path / "older.db", tmp_path / "newer.db"
    src = make_db(older)
    src.execute("ALTER TABLE task_history DROP COLUMN parent_task_id")
    add_task(src, "b", events=1, chat_id="c2", task="Fix the login bug on the settings page")
    src.close()
    dst = make_db(newer)
    add_chats(dst, ("c9", "kept", 9))
    dst.close()
    done = sync(str(older), str(newer))
    assert done.returncode == 0, done.stderr
    assert "1 task row(s) added" in done.stdout and "1 chat summary row(s)" in done.stdout
    assert chats(newer) == [
        ("c2", "Fix the login bug on the settings page", 1000000),
        ("c9", "kept", 9),
    ]


def test_chat_summaries_without_the_expected_columns_are_refused(tmp_path: Path) -> None:
    """A target chat table the summary code cannot write stops the sync before any row lands."""
    source, target = tmp_path / "src.db", tmp_path / "dst.db"
    src = make_db(source)
    add_task(src, "a", events=1, chat_id="c1")
    src.close()
    dst = make_db(target)
    dst.executescript(
        "CREATE TABLE chat_summaries (chat_id TEXT PRIMARY KEY, last_launched INTEGER)"
    )
    dst.close()
    done = sync(str(source), str(target))
    assert done.returncode == 1
    assert "chat_summaries in the target database lacks required column(s): summary" in done.stderr
    assert task_ids(target) == []


def test_chat_summaries_need_the_summary_code_next_to_the_script(tmp_path: Path) -> None:
    """A copy of the script without the checkout's shipped modules stops rather than guesses.

    Every phase reads the module that names the files of a database
    first; the merge then reads the carry-over script (what a deletion
    takes with it); the chat-summary phase then reads the column module
    (the target's ``chat_summaries`` columns) before the summary module.
    """
    source, target = tmp_path / "src.db", tmp_path / "dst.db"
    src = make_db(source)
    add_task(src, "a", chat_id="c1")
    src.close()
    dst = make_db(target)
    add_chats(dst)
    dst.close()
    stray = tmp_path / "scripts" / "sync_db.py"
    stray.parent.mkdir()
    shutil.copy(sync_db.__file__, stray)
    checkout = Path(sync_db.__file__).parent.parent
    for missing in ("db_files", "carry_over_tables", "history_columns"):
        module = Path(sync_db.SHIPPED_MODULES[missing])
        done = subprocess.run(
            [sys.executable, str(stray), str(source), str(target)],
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )
        assert done.returncode == 1
        assert "cannot read" in done.stderr and module.name in done.stderr
        assert task_ids(target) == []
        (tmp_path / module).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(checkout / module, tmp_path / module)


EDIT_SCRIPT = (
    "import sqlite3,sys\n"
    "c=sqlite3.connect(sys.argv[1])\n"
    "count='SELECT count(*) FROM task_history'\n"
    "before=c.execute(count).fetchone()[0]\n"
    "c.execute(sys.argv[2])\n"
    "c.commit()\n"
    "print('tasks', before, '->', c.execute(count).fetchone()[0])\n"
)


def edit_command(tmp_path: Path, sql: str) -> str:
    """Build an ``--edit-delta`` command that runs one SQL statement on the delta.

    Args:
        tmp_path: Directory the helper script is written to.
        sql: Statement to run against the delta.

    Returns:
        A shell command naming the delta as ``{}``.
    """
    script = tmp_path / "edit.py"
    script.write_text(EDIT_SCRIPT)
    quote = sync_db.local_shell_quote
    return f"{quote(sys.executable)} {quote(str(script))} {{}} {quote(sql)}"


def test_edit_delta_rewrites_and_drops_rows_before_the_merge(tmp_path: Path) -> None:
    """The commands run in order, see only the rows about to travel, and shape what arrives."""
    source, target = tmp_path / "src.db", tmp_path / "dst.db"
    src = make_db(source)
    add_task(src, "a", events=1, result="/laptop/kiss")
    add_task(src, "b", events=2, result="/laptop/kiss")
    add_task(src, "live", events=5)
    src.close()
    dst = make_db(target)
    add_task(dst, "a", events=1, result="kept")
    dst.close()
    drop_live = edit_command(tmp_path, "DELETE FROM task_history WHERE id = 'live'")
    drop_live_events = edit_command(tmp_path, "DELETE FROM events WHERE task_id = 'live'")
    relocate = edit_command(
        tmp_path, "UPDATE task_history SET result = replace(result, '/laptop/', '/server/')"
    )

    done = sync(
        str(source),
        str(target),
        "--edit-delta",
        drop_live,
        "--edit-delta",
        drop_live_events,
        "--edit-delta",
        relocate,
    )

    assert done.returncode == 0, done.stderr
    assert "1 task row(s) added, 2 event row(s) added" in done.stdout
    # The first command saw the two task rows the target lacked, the later ones one.
    assert done.stdout.startswith("tasks 2 -> 1\ntasks 1 -> 1\ntasks 1 -> 1\n")
    assert rows(target, "SELECT id, result FROM task_history ORDER BY id") == [
        ("a", "kept"),
        ("b", "/server/kiss"),
    ]
    assert event_keys(target) == [("a", 1), ("b", 1), ("b", 2)]


def test_a_failing_edit_delta_stops_the_sync_before_the_merge(tmp_path: Path) -> None:
    """Nothing is merged when a command exits non-zero, and the sync says which."""
    source, target = tmp_path / "src.db", tmp_path / "dst.db"
    src = make_db(source)
    add_task(src, "a", events=2)
    src.close()
    make_db(target).close()

    done = sync(str(source), str(target), "--edit-delta", "exit 3")

    assert done.returncode == 1
    assert "delta edit exited with 3: exit 3" in done.stderr
    assert task_ids(target) == []
    assert event_keys(target) == []


def test_edit_delta_sees_the_source_columns_and_a_quoted_path(tmp_path: Path) -> None:
    """The delta carries the source's tables, at a path quoted for the shell."""
    source, target = tmp_path / "with space", tmp_path / "dst.db"
    source.mkdir()
    source = source / "src.db"
    src = make_db(source)
    add_task(src, "a", events=1)
    src.close()
    make_db(target).close()
    probe = tmp_path / "probe.py"
    probe.write_text(
        "import sqlite3,sys\n"
        "print(sys.argv[1])\n"
        "c=sqlite3.connect(sys.argv[1])\n"
        "print(sorted(r[0] for r in c.execute("
        "\"SELECT name FROM sqlite_master WHERE type='table'\")))\n"
    )
    # The delta is a temporary file: put the temp dir where its name needs
    # quoting in every shell (a space, and `&`, a command separator for
    # cmd.exe even in a word without spaces).
    temp = tmp_path / "a&b c"
    temp.mkdir()
    env = source_pinned_env(TMPDIR=str(temp), TEMP=str(temp), TMP=str(temp))

    done = sync(
        str(source),
        str(target),
        "--edit-delta",
        f"{sync_db.local_shell_quote(sys.executable)} {sync_db.local_shell_quote(str(probe))} {{}}",
        env=env,
    )

    assert done.returncode == 0, done.stderr
    assert done.stdout.count(str(temp)) == 1, done.stdout
    tables = "'deleted_chats', 'deleted_tasks', 'event_tasks', 'events', 'sqlite_sequence'"
    assert f"[{tables}, 'task_history', 'task_totals']" in done.stdout
    assert event_keys(target) == [("a", 1)]


def _tombstone(conn: sqlite3.Connection, table: str, key: str, deleted_ts: float) -> None:
    """Record one deletion as the web app does, creating the table if needed.

    Args:
        conn: Open connection.
        table: ``deleted_tasks`` or ``deleted_chats``.
        key: The task id or chat id deleted.
        deleted_ts: When, as an epoch timestamp.
    """
    column = "id" if table == "deleted_tasks" else "chat_id"
    conn.execute(
        f"CREATE TABLE IF NOT EXISTS {table} ({column} TEXT PRIMARY KEY,"
        " deleted_ts REAL NOT NULL)"
    )
    conn.execute(f"INSERT OR REPLACE INTO {table} VALUES (?, ?)", (key, deleted_ts))


def test_a_deletion_travels_and_the_deleted_task_never_comes_back(tmp_path: Path) -> None:
    """The target's deletion keeps the task out; the source's deletion is carried out."""
    source, target = tmp_path / "src.db", tmp_path / "dst.db"
    src = make_db(source)
    add_task(src, "kept", events=1)
    add_task(src, "gone-there", events=2)  # the target deleted it
    add_task(src, "gone-here-too", events=1)  # the source deleted it
    _tombstone(src, "deleted_tasks", "gone-here-too", 2000.0)
    src.execute("DELETE FROM task_history WHERE id = 'gone-here-too'")
    src.execute("DELETE FROM events WHERE task_id = 'gone-here-too'")
    src.close()
    dst = make_db(target)
    add_task(dst, "gone-here-too", events=1)
    _tombstone(dst, "deleted_tasks", "gone-there", 2000.0)
    dst.close()

    done = sync(str(source), str(target))

    assert done.returncode == 0, done.stderr
    assert "1 task row(s) deleted" in done.stdout
    assert task_ids(target) == ["kept"]
    assert event_keys(target) == [("kept", 1)]
    assert rows(target, "SELECT id FROM deleted_tasks ORDER BY id") == [
        ("gone-here-too",), ("gone-there",)
    ]
    # A second run has nothing left to do.
    again = sync(str(source), str(target))
    assert "0 task row(s) added, 0 event row(s) added, 0 chat" in again.stdout
    assert task_ids(target) == ["kept"]


def test_a_full_sync_does_not_resurrect_a_deleted_task(tmp_path: Path) -> None:
    """``--full`` ships every row; the target's deletions still keep them out."""
    source, target = tmp_path / "src.db", tmp_path / "dst.db"
    src = make_db(source)
    add_task(src, "stale", events=2, result="Agent Failed Abruptly", timestamp=1.0)
    add_task(src, "fine", events=1)
    src.close()
    dst = make_db(target)
    _tombstone(dst, "deleted_tasks", "stale", 2.0)
    dst.close()

    done = sync(str(source), str(target), "--full")

    assert done.returncode == 0, done.stderr
    assert task_ids(target) == ["fine"]
    assert event_keys(target) == [("fine", 1)]


def test_a_deletion_spares_a_task_still_running_on_the_target(tmp_path: Path) -> None:
    """A row the web app will rewrite is not deleted from under the agent.

    Both a row still carrying the placeholder result and a row without
    it whose task wrote an event moments ago are running tasks; the
    deletion is recorded and waits for a sync after they end.  A row
    younger than its deletion is a new task with a reused id.
    """
    source, target = tmp_path / "src.db", tmp_path / "dst.db"
    src = make_db(source)
    for task_id in ("started", "busy", "reused", "old"):
        _tombstone(src, "deleted_tasks", task_id, 5000.0)
    src.close()
    dst = make_db(target)
    add_task(dst, "started", result="Agent Failed Abruptly", events=1)
    add_task(dst, "busy", result="", end_ts=0, events=1)
    dst.execute("UPDATE events SET timestamp = ? WHERE task_id = 'busy'", (time.time(),))
    add_task(dst, "reused", timestamp=6000.0, events=1)
    add_task(dst, "old", end_ts=1500, events=1)
    dst.close()

    done = sync(str(source), str(target))

    assert done.returncode == 0, done.stderr
    assert task_ids(target) == ["busy", "reused", "started"]
    assert ("old", 1) not in event_keys(target)
    assert len(rows(target, "SELECT id FROM deleted_tasks")) == 4

    # Once they have ended, the recorded deletions are carried out.
    dst = sqlite3.connect(target, isolation_level=None)
    dst.execute("UPDATE task_history SET result = 'done', end_ts = 7000")
    dst.execute("UPDATE events SET timestamp = 1.0")
    dst.close()
    assert sync(str(source), str(target)).returncode == 0
    assert task_ids(target) == ["reused"]

    # Deleted again on the source after its new life began: the newer
    # tombstone travels, although the target knows the id, and the reused
    # task goes with it.
    src = sqlite3.connect(source, isolation_level=None)
    _tombstone(src, "deleted_tasks", "reused", 9000.0)
    src.close()
    assert sync(str(source), str(target)).returncode == 0
    assert task_ids(target) == []
    assert rows(target, "SELECT deleted_ts FROM deleted_tasks WHERE id = 'reused'") == [(9000.0,)]


def test_a_task_recreated_after_its_deletion_travels(tmp_path: Path) -> None:
    """A tombstone older than the task is another task's: the row and its events travel.

    The extract must leave the recreated task in, as the merge would
    keep it, so that a plain sync and a ``--full`` one agree; a task the
    tombstone does date stays out of both.  Each one's sub-task shares
    its fate.
    """
    source, target = tmp_path / "src.db", tmp_path / "dst.db"
    src = make_db(source)
    add_task(src, "reused", timestamp=6000.0, events=2)
    add_task(src, "reused-sub", parent_task_id="reused", timestamp=6001.0, events=1)
    add_task(src, "older", timestamp=4000.0, events=1)
    add_task(src, "older-sub", parent_task_id="older", timestamp=4001.0, events=1)
    src.close()
    dst = make_db(target)
    _tombstone(dst, "deleted_tasks", "reused", 5000.0)
    _tombstone(dst, "deleted_tasks", "older", 5000.0)
    dst.close()
    full = tmp_path / "dst-full.db"
    shutil.copy(target, full)

    for flags, path in (((), target), (("--full",), full)):
        done = sync(str(source), str(path), *flags)
        assert done.returncode == 0, done.stderr
        assert task_ids(path) == ["reused", "reused-sub"], flags
        assert event_keys(path) == [("reused", 1), ("reused", 2), ("reused-sub", 1)], flags


@pytest.mark.parametrize("unique_event_index", [True, False])
@pytest.mark.parametrize("target_events", [1, 0])
@pytest.mark.parametrize(
    ("source_started", "target_started", "deleted", "appended"),
    [
        (1000.0, 6000.0, 5000.0, False),  # the source still holds the deleted task
        (6000.0, 1000.0, 5000.0, False),  # the target still runs the deleted task
        (1000.0, 6000.0, 8000.0, False),  # both deleted, the second while the target runs it
        (1000.0, 1000.0, 5000.0, True),  # one task, deleted while the target still runs it
        (6000.0, 6000.0, 5000.0, True),  # one task, begun after the deletion
        # A source whose task rows are not dated: its row is as old as can be, so only a
        # target row younger than the deletion is another task.
        (None, 1000.0, 5000.0, True),
        (None, 6000.0, 5000.0, False),
    ],
)
def test_events_reach_only_the_task_they_are_of_under_a_reused_id(
    tmp_path: Path,
    source_started: float | None,
    target_started: float,
    deleted: float,
    appended: bool,
    target_events: int,
    unique_event_index: bool,
) -> None:
    """Two rows of one id that began at different moments are two tasks, each with its own events.

    The events above the target's highest ``seq`` travelled whichever task the
    source held under the id, and the merge gave them to whichever the target held;
    the last deletion on record does not tell apart two tasks that are both older
    than it.  The first events of one task the target still runs stayed behind,
    except in a ``--full`` sync.
    """
    source, target = tmp_path / "src.db", tmp_path / "dst.db"
    src = make_db(source)
    if source_started is None:
        src.execute("ALTER TABLE task_history DROP COLUMN timestamp")
    add_task(src, "r", timestamp=source_started or 0.0, events=3)
    src.close()
    dst = make_db(target, unique_event_index)
    _tombstone(dst, "deleted_tasks", "r", deleted)
    running = sync_db.UNFINISHED_RESULT
    add_task(dst, "r", timestamp=target_started, events=target_events, result=running)
    dst.close()
    full = tmp_path / "dst-full.db"
    shutil.copy(target, full)
    events = 3 if appended else target_events

    for flags, path in (((), target), (("--full",), full)):
        done = sync(str(source), str(path), *flags, timeout=120)
        assert done.returncode == 0, done.stderr
        held = rows(path, "SELECT timestamp, has_events FROM task_history")
        assert held == [(target_started, int(events > 0))], flags
        assert event_keys(path) == [("r", seq) for seq in range(1, events + 1)], flags


def _replace_task(target: Path, _delta_path: str) -> None:
    """Delete the target's task ``r`` as the web app does and begin another under its id."""
    dst = sqlite3.connect(target, isolation_level=None)
    dst.execute("DELETE FROM events")
    dst.execute("DELETE FROM task_history")
    _tombstone(dst, "deleted_tasks", "r", 5000.0)
    add_task(dst, "r", timestamp=6000.0, events=1)
    dst.close()


def test_a_task_replaced_during_the_sync_does_not_take_the_old_ones_events(tmp_path: Path) -> None:
    """The merge has the last word: the extract saw the target hold the very task it read."""
    source, target = tmp_path / "src.db", tmp_path / "dst.db"
    src = make_db(source)
    add_task(src, "r", events=2)
    src.close()
    dst = make_db(target)
    add_task(dst, "r", events=1)
    dst.close()
    ends = sync_db.Location(str(source)), sync_db.Location(str(target))
    replace = functools.partial(_replace_task, target)

    stats = sync_db.synchronize(*ends, sync_db.Runner("python3", None, []), delta_edits=[replace])

    assert stats["events_inserted"] == 0
    assert rows(target, "SELECT timestamp FROM task_history") == [(6000.0,)]
    assert event_keys(target) == [("r", 1)]


def test_a_task_whose_events_arrive_is_marked_as_having_them(tmp_path: Path) -> None:
    """``has_events`` is what the web app offers a task's replay by; the merge left it at 0.

    So it did for a task the target held before its first event (a row the
    target holds is never rewritten) and for every task of a source from
    before the column (the target's default).  Nothing else of the row changes,
    and a ``--full`` sync marks the rows earlier merges left unmarked.
    """
    source, target = tmp_path / "src.db", tmp_path / "dst.db"
    src = make_db(source)
    src.execute("ALTER TABLE task_history DROP COLUMN has_events")
    add_task(src, "held")
    add_task(src, "quiet")
    make_db(target).close()
    assert sync(str(source), str(target), timeout=120).returncode == 0
    dst = sqlite3.connect(target, isolation_level=None)
    dst.execute("UPDATE task_history SET is_favorite = 1, result = 'kept' WHERE id = 'held'")
    dst.close()
    append_events(src, "held", 1, 2)
    add_task(src, "new", events=1)
    src.close()
    marks = (
        "SELECT id, has_events, is_favorite, result,"
        " (SELECT COUNT(*) FROM events e WHERE e.task_id = t.id) FROM task_history t ORDER BY id"
    )
    marked = [("held", 1, 1, "kept", 2), ("new", 1, 0, "ok", 1), ("quiet", 0, 0, "ok", 0)]

    assert sync(str(source), str(target), "--dry-run", timeout=120).returncode == 0
    assert rows(target, marks) == [("held", 0, 1, "kept", 0), ("quiet", 0, 0, "ok", 0)]
    assert sync(str(source), str(target), timeout=120).returncode == 0
    assert rows(target, marks) == marked
    dst = sqlite3.connect(target, isolation_level=None)
    dst.execute("UPDATE task_history SET has_events = 0")
    dst.close()
    assert sync(str(source), str(target), "--full", timeout=120).returncode == 0
    assert rows(target, marks) == marked


def test_a_deleted_chat_takes_the_tasks_its_deleting_machine_never_saw(tmp_path: Path) -> None:
    """A chat deleted on one machine does not come back with a task only the other one had.

    The deleting machine recorded the chat and the tasks it held.  A task
    of the chat it had never seen, and that task's sub-task, are older
    than the deletion and go with the chat on both machines; a task
    started after the deletion is the chat's new life.
    """
    here, there = tmp_path / "here.db", tmp_path / "there.db"
    dst = make_db(here)
    _tombstone(dst, "deleted_tasks", "known", 2000.0)
    _tombstone(dst, "deleted_chats", "shared", 2000.0)
    dst.close()
    src = make_db(there)
    add_task(src, "known", chat_id="shared", events=1)
    add_task(src, "unseen", chat_id="shared", events=2)
    add_task(src, "sub", chat_id="sub-chat", parent_task_id="unseen", events=1)
    add_task(src, "later", chat_id="shared", timestamp=3000.0, events=1)
    src.close()
    full, pristine = tmp_path / "here-full.db", tmp_path / "here-pristine.db"
    shutil.copy(here, full)
    shutil.copy(here, pristine)
    gone = [("known", 2000.0), ("sub", 2000.0), ("unseen", 2000.0)]

    for flags, path in (((), here), (("--full",), full)):
        done = sync(str(there), str(path), *flags)
        assert done.returncode == 0, done.stderr
        assert task_ids(path) == ["later"], flags
        assert event_keys(path) == [("later", 1)], flags
        assert rows(path, "SELECT id, deleted_ts FROM deleted_tasks ORDER BY id") == gone, flags

    # The other way, the machine that holds them carries the deletion out.
    done = sync(str(pristine), str(there))
    assert done.returncode == 0, done.stderr
    assert "3 task row(s) deleted" in done.stdout
    assert task_ids(there) == ["later"]
    assert event_keys(there) == [("later", 1)]
    assert rows(there, "SELECT id, deleted_ts FROM deleted_tasks ORDER BY id") == gone


def test_a_deleted_task_takes_its_sub_tasks_wherever_they_are(tmp_path: Path) -> None:
    """A task deleted on a machine that held none of its sub-tasks still takes them all.

    The sub-tasks the target holds go with the parent's row, whatever
    their age -- a running one once it has ended -- and one that arrives
    later from a third machine stays out, with its events and its own
    sub-task.  One that began after the parent's deletion is recorded as
    deleted a millisecond after it began, whatever the clocks say (one
    machine's runs an hour ahead): a task of its id that began later
    than that, on another machine, is another task and lives.
    """
    source, target, third = (tmp_path / name for name in ("src.db", "dst.db", "third.db"))
    ahead = time.time() + 3600
    src = make_db(source)
    _tombstone(src, "deleted_tasks", "parent", 2000.0)
    src.close()
    dst = make_db(target)
    add_task(dst, "parent", events=1)
    add_task(dst, "child", parent_task_id="parent", events=2)
    add_task(dst, "grandchild", parent_task_id="child", events=1)
    add_task(dst, "late", parent_task_id="parent", timestamp=3000.0, events=1)
    add_task(dst, "ahead", parent_task_id="parent", timestamp=ahead, events=1)
    add_task(dst, "ahead-sub", parent_task_id="ahead", timestamp=ahead + 1, events=1)
    add_task(dst, "busy", parent_task_id="child", result="Agent Failed Abruptly", events=1)
    add_task(dst, "kept", events=1)
    dst.close()
    other = make_db(third)
    add_task(other, "straggler", parent_task_id="grandchild", events=1)
    add_task(other, "straggler-sub", parent_task_id="straggler", events=1)
    add_task(other, "late", timestamp=4000.0, events=1)
    other.close()

    done = sync(str(source), str(target))

    assert done.returncode == 0, done.stderr
    assert "6 task row(s) deleted" in done.stdout
    assert task_ids(target) == ["busy", "kept"]
    assert event_keys(target) == [("busy", 1), ("kept", 1)]
    assert dict(rows(target, "SELECT id, deleted_ts FROM deleted_tasks")) == {
        "parent": 2000.0, "child": 2000.0, "grandchild": 2000.0, "busy": 2000.0,
        "late": 3000.0 + 0.001, "ahead": ahead + 0.001, "ahead-sub": ahead + 1 + 0.001,
    }  # fmt: skip

    dst = sqlite3.connect(target, isolation_level=None)
    dst.execute("UPDATE task_history SET result = 'done' WHERE id = 'busy'")
    dst.close()
    # The third machine's own "late" began after the deletion recorded for that id.
    for origin, destination in ((third, target), (target, third)):
        done = sync(str(origin), str(destination))

        assert done.returncode == 0, done.stderr
        assert task_ids(destination) == ["kept", "late"]
        assert event_keys(destination) == [("kept", 1), ("late", 1)]


def test_a_deleted_chat_loses_its_summary_row_but_a_deleted_task_does_not(
    tmp_path: Path,
) -> None:
    """Only a chat deletion drops the chat's row: a task deletion keeps its title, star and pin.

    A chat deleted long ago and started again is a deleted chat once
    more when its last task goes: its row is dropped by the merge that
    removes the task, not by the next one.  Losing a sub-agent's row
    changes nothing a chat's row says, so such a chat keeps all of it.
    """
    source, target = tmp_path / "src.db", tmp_path / "dst.db"
    src = make_db(source)
    for task_id in ("t1", "c1", "a1", "s1"):
        _tombstone(src, "deleted_tasks", task_id, 5000.0)
    _tombstone(src, "deleted_chats", "chat-gone", 5000.0)
    for chat_id in ("chat-again", "chat-sub"):
        _tombstone(src, "deleted_chats", chat_id, 1.0)
    src.close()
    dst = make_db(target)
    add_task(dst, "t1", chat_id="chat-kept", events=1)
    add_task(dst, "c1", chat_id="chat-gone", events=1)
    add_task(dst, "a1", chat_id="chat-again", events=1)
    add_task(dst, "s1", chat_id="chat-sub", parent_task_id="elsewhere", events=1)
    dst.execute(
        "CREATE TABLE chat_summaries (chat_id TEXT PRIMARY KEY, summary TEXT,"
        " last_launched INTEGER, last_finished INTEGER, user_summary TEXT DEFAULT '',"
        " is_favorite INTEGER DEFAULT 0, is_pinned INTEGER DEFAULT 0)"
    )
    dst.execute("INSERT INTO chat_summaries VALUES ('chat-kept', 's', 1, 1, 'My title', 1, 1)")
    dst.execute("INSERT INTO chat_summaries VALUES ('chat-gone', 's', 1, 1, '', 1, 1)")
    dst.execute("INSERT INTO chat_summaries VALUES ('chat-again', 's', 2000, 1, 'Again', 0, 0)")
    dst.execute("INSERT INTO chat_summaries VALUES ('chat-sub', 's', 2000, 1, 'Sub', 0, 0)")
    dst.close()

    done = sync(str(source), str(target))

    assert done.returncode == 0, done.stderr
    assert task_ids(target) == []
    # What was worked out from the deleted task goes with it, as in the web app.
    # The last column is ``project_id``, which this target's table lacked:
    # the sync adds it empty (a chat's project never travels).
    assert rows(target, "SELECT * FROM chat_summaries ORDER BY chat_id") == [
        ("chat-kept", "", 0, 0, "My title", 1, 1, ""),
        ("chat-sub", "s", 2000, 1, "Sub", 0, 0, ""),
    ]
    assert "3 chat summary row(s) refreshed" in done.stdout
    assert "0 chat summary row(s) refreshed" in sync(str(source), str(target)).stdout


def test_a_chat_started_again_after_its_deletion_keeps_its_row(tmp_path: Path) -> None:
    """An old chat tombstone does not reach a chat that lives again under the same id."""
    source, target = tmp_path / "src.db", tmp_path / "dst.db"
    src = make_db(source)
    _tombstone(src, "deleted_chats", "again", 1000.0)
    _tombstone(src, "deleted_chats", "stale", 1000.0)
    src.close()
    dst = make_db(target)
    dst.execute(
        "CREATE TABLE chat_summaries (chat_id TEXT PRIMARY KEY, summary TEXT,"
        " last_launched INTEGER, last_finished INTEGER, user_summary TEXT DEFAULT '')"
    )
    # Launched after the deletion (milliseconds), its tasks since deleted one by one.
    dst.execute("INSERT INTO chat_summaries VALUES ('again', 's', 5000000, 0, 'New life')")
    dst.execute("INSERT INTO chat_summaries VALUES ('stale', 's', 500000, 0, '')")
    dst.close()

    done = sync(str(source), str(target))

    assert done.returncode == 0, done.stderr
    assert rows(target, "SELECT chat_id, user_summary FROM chat_summaries") == [
        ("again", "New life")
    ]

    # Deleted again on the source, after its new life began: the newer
    # deletion reaches the target, with or without --full, and the chat goes.
    src = sqlite3.connect(source, isolation_level=None)
    _tombstone(src, "deleted_chats", "again", 9000.0)
    src.close()
    full = tmp_path / "dst-full.db"
    shutil.copy(target, full)
    for flags, path in (((), target), (("--full",), full)):
        done = sync(str(source), str(path), *flags)
        assert done.returncode == 0, done.stderr
        assert rows(path, "SELECT deleted_ts FROM deleted_chats WHERE chat_id = 'again'") == [
            (9000.0,)
        ], flags
        assert rows(path, "SELECT chat_id FROM chat_summaries") == [], flags
    # Synced the other way, the older deletion cannot lower the newer one.
    stale = tmp_path / "stale.db"
    old = make_db(stale)
    _tombstone(old, "deleted_chats", "again", 1000.0)
    old.close()
    for flags, path in (((), target), (("--full",), full)):
        assert sync(str(stale), str(path), *flags).returncode == 0
        assert rows(path, "SELECT deleted_ts FROM deleted_chats WHERE chat_id = 'again'") == [
            (9000.0,)
        ], flags


def _daemon_db(path: Path) -> sqlite3.Connection:
    """Create a database as the daemon does, with every table of the current release."""
    conn = sqlite3.connect(path, isolation_level=None)
    persistence._init_tables(conn)
    return conn


def _sharing(path: Path) -> tuple[list[tuple], list[tuple]]:
    """Return a database's ``chat_owners`` rows and the ``(kind, object_id)`` of its shares."""
    return (
        rows(path, "SELECT chat_id, user FROM chat_owners ORDER BY chat_id"),
        rows(path, "SELECT kind, object_id FROM shares ORDER BY kind, object_id"),
    )


def test_a_chat_that_arrives_gets_its_owner_and_what_is_deleted_takes_its_shares(
    tmp_path: Path,
) -> None:
    """``chat_owners`` and ``shares`` do not travel; a merge keeps the target's in step.

    A chat whose tasks arrive gets the row the daemon would have written
    with its first task: the user of its oldest task that is no
    sub-agent's.  A chat that has a row keeps it, whatever arrives, and
    a chat of sub-agent rows alone gets none.  A deleted task takes its
    shares; a deleted chat that has no task left takes its shares, its
    owner row and the messages that waited in it to be allowed; the
    rest stays shared.  A dry run changes neither table, and a target
    from before the tables is not given them.
    """
    waits = "SELECT chat_id FROM write_requests ORDER BY chat_id"
    source, target, plain = (tmp_path / name for name in ("src.db", "dst.db", "plain.db"))
    src = make_db(source)
    src.execute("ALTER TABLE task_history ADD COLUMN user TEXT DEFAULT ''")
    add_task(src, "new-2", chat_id="chat-new", timestamp=2000.0)
    add_task(src, "new-1", chat_id="chat-new", timestamp=1000.0)
    add_task(src, "new-sub", chat_id="chat-new", parent_task_id="new-1", timestamp=500.0)
    add_task(src, "known-2", chat_id="chat-known", timestamp=500.0)
    add_task(src, "sub-only", chat_id="chat-sub", parent_task_id="elsewhere")
    src.execute(
        "UPDATE task_history SET user = 'ann@example.org'"
        " WHERE id IN ('new-1', 'new-sub', 'known-2')"
    )
    src.execute("UPDATE task_history SET user = 'bob@example.org' WHERE id = 'new-2'")
    _tombstone(src, "deleted_tasks", "gone-task", 5000.0)
    _tombstone(src, "deleted_chats", "chat-gone", 5000.0)
    src.close()
    dst = _daemon_db(target)
    add_task(dst, "known-1", chat_id="chat-known", timestamp=900.0)
    add_task(dst, "gone-task", chat_id="chat-known", timestamp=950.0)
    add_task(dst, "gone-1", chat_id="chat-gone", timestamp=100.0)
    dst.executemany(
        "INSERT INTO chat_owners VALUES (?, 'cy@example.org')", [("chat-known",), ("chat-gone",)]
    )
    dst.executemany(
        "INSERT INTO shares VALUES (?, ?, 'bob@example.org', 'read', 'cy@example.org', 1.0)",
        [("task", "known-1"), ("task", "gone-task"), ("task", "gone-1"),
         ("chat", "chat-known"), ("chat", "chat-gone"), ("project", "chat-gone")],
    )
    dst.executemany(
        "INSERT INTO write_requests VALUES (?, 'bob@example.org', 0, 0, ?, '{}', 1.0)",
        [("chat-known", "waits-on"), ("chat-gone", "went-with-its-chat")],
    )
    dst.close()
    before = _sharing(target)

    assert sync(str(source), str(target), "--dry-run").returncode == 0
    assert _sharing(target) == before
    assert rows(target, waits) == [("chat-gone",), ("chat-known",)]
    done = sync(str(source), str(target))

    assert done.returncode == 0, done.stderr
    assert task_ids(target) == ["known-1", "known-2", "new-1", "new-2", "new-sub", "sub-only"]
    after = (
        [("chat-known", "cy@example.org"), ("chat-new", "ann@example.org")],
        [("chat", "chat-known"), ("project", "chat-gone"), ("task", "known-1")],
    )
    assert _sharing(target) == after
    assert rows(target, waits) == [("chat-known",)]
    assert sync(str(source), str(target)).returncode == 0
    assert _sharing(target) == after

    # A target from before the tables gets its tasks and neither table.
    make_db(plain).close()
    assert sync(str(source), str(plain)).returncode == 0
    assert "chat-new" in {row[0] for row in rows(plain, "SELECT chat_id FROM task_history")}
    assert rows(
        plain, "SELECT name FROM sqlite_master WHERE name IN ('chat_owners', 'shares')"
    ) == []


SHARES = "SELECT kind, object_id, grantee, mode FROM shares ORDER BY kind, object_id, grantee"
"""Who each task and chat of a database is shared with and how, in a fixed order."""

SHARES_LEFT = [
    ("chat", "bobs", "bob@example.org", "full"), ("task", "bobread", "bob@example.org", "read"),
    ("task", "bobs", "ann@example.org", "full"),
    ("task", "cys", "*", "ask"), ("task", "cys", "bob@example.org", "full"),
    ("task", "dans", "dan@example.org", "full"),
    ("task", "elsewhere", "*", "ask"), ("task", "elsewhere", "bob@example.org", "full"),
]
"""The :data:`SHARES` of :func:`a_shared_task_deleted_elsewhere`'s target once the task went."""


def a_shared_task_deleted_elsewhere(tmp_path: Path) -> tuple[Path, Path]:
    """Make the databases of a task that is shared here and was deleted on another machine.

    The source records that the task ``shared`` was deleted.  The
    target is a daemon's: seven tasks of five users in two chats, with
    the shares that
    :func:`test_a_deleted_task_ends_what_its_share_in_full_mode_allowed`
    tells of.

    Returns:
        The source and the target.
    """
    source, target = tmp_path / "src.db", tmp_path / "dst.db"
    src = make_db(source)
    _tombstone(src, "deleted_tasks", "shared", 5000.0)
    src.close()
    dst = _daemon_db(target)
    users = {
        "shared": "cy", "cys": "cy", "bobs": "bob", "bobread": "bob", "elsewhere": "bob",
        "dans": "dan", "eves": "eve",
    }
    for task_id, user in users.items():
        add_task(dst, task_id, chat_id="bobs" if task_id == "elsewhere" else "chat")
        dst.execute(
            "UPDATE task_history SET user = ? WHERE id = ?", (f"{user}@example.org", task_id)
        )
    dst.executemany(
        "INSERT INTO shares VALUES (?, ?, ?, ?, 'cy@example.org', 1.0)",
        [(kind, shared_id, f"{grantee}@example.org", mode) for kind, shared_id, grantee, mode in (
            ("task", "shared", "bob", "full"), ("task", "bobs", "bob", "full"),
            ("task", "cys", "bob", "full"), ("task", "elsewhere", "bob", "full"),
            ("task", "bobs", "ann", "full"), ("task", "shared", "dan", "read"),
            ("task", "dans", "dan", "full"), ("task", "bobread", "bob", "read"),
            ("chat", "bobs", "bob", "full"),
        )],
    )
    with_ask = [
        ("shared", "eve@example.org"), ("eves", "eve@example.org"),
        ("shared", "*"), ("bobs", "*"), ("cys", "*"), ("elsewhere", "*"),
        ("shared", "group:7"), ("dans", "group:7"),
    ]
    dst.executemany(
        "INSERT INTO shares VALUES ('task', ?, ?, 'ask', 'cy@example.org', 1.0)", with_ask,
    )
    dst.close()
    return source, target


def test_a_deleted_task_ends_what_its_share_in_full_mode_allowed(tmp_path: Path) -> None:
    """A task deleted on another machine ends here what its share in full mode allowed.

    Whoever was shared a task in full mode got a share in full mode of
    each task they added to its chat after it; a daemon that serves
    several users ends those with the share, and so does
    a merge that deletes the task.  Bob loses the one of the task he
    added to the chat.  What stays: his share of a task of that chat
    that is not his, the one of his task in another chat, Ann's share
    of his task, and Dan's of his own, as Dan had the deleted task to
    read only; and what is no share in full mode of a task: Bob's
    share to read only of another task he added, and his share of a
    chat that has the id of his task.

    A share to write with ask allows the same and ends the same: Eve's
    of the task she added.  One with everybody or with a group ends on
    the tasks that somebody else than its sharer added to the chat
    (Bob's and Dan's), not on the sharer's own (Cy's) nor in another
    chat.
    """
    source, target = a_shared_task_deleted_elsewhere(tmp_path)

    done = sync(str(source), str(target))

    assert done.returncode == 0, done.stderr
    assert task_ids(target) == ["bobread", "bobs", "cys", "dans", "elsewhere", "eves"]
    assert rows(target, SHARES) == SHARES_LEFT
    # No sync writes a share, so nothing brings one back: a second one changes none.
    assert sync(str(source), str(target)).returncode == 0
    assert rows(target, SHARES) == SHARES_LEFT


def test_owners_are_not_worked_out_from_tasks_that_record_no_user(tmp_path: Path) -> None:
    """A target with ``chat_owners`` whose tasks have no ``user`` column is left as it is.

    No daemon makes such a database (it adds the column before it
    creates the table); the merge must not trip over one all the same.
    """
    source, target = tmp_path / "src.db", tmp_path / "dst.db"
    src = make_db(source)
    add_task(src, "t1", chat_id="chat")
    src.close()
    dst = make_db(target)
    dst.execute(history_columns.OWNER_DDL)
    dst.close()

    done = sync(str(source), str(target))

    assert done.returncode == 0, done.stderr
    assert task_ids(target) == ["t1"]
    assert rows(target, "SELECT * FROM chat_owners") == []


def two_histories(root: Path) -> tuple[Path, Path]:
    """Make a source with the tasks ``a`` and ``b`` and a target with ``c``, each in a home.

    Returns:
        The two databases, each a ``history.db`` in a directory of its own.
    """
    source, target = root / "source" / "history.db", root / "target" / "history.db"
    for database, tasks in ((source, {"a": 2, "b": 1}), (target, {"c": 1})):
        database.parent.mkdir(parents=True)
        conn = make_db(database)
        for task_id, events in tasks.items():
            add_task(conn, task_id, events=events)
        conn.close()
    return source, target


def test_a_history_of_one_user_is_synced_as_ever_whether_or_not_a_file_says_so(
    tmp_path: Path,
) -> None:
    """Beside a history that is its owner's alone lies no ``own-rows.json``, or one that says so.

    Every row travels either way, with the report of ever, and the
    target is told to give up nothing.
    """
    outcomes = []
    for name, rule in (("no-file", None), ("says-so", '{"own": "", "params": []}')):
        source, target = two_histories(tmp_path / name)
        if rule is not None:
            for database in (source, target):
                (database.parent / sync_db.OWN_ROWS_FILE).write_text(rule)

        done = sync(str(source), str(target))

        assert done.returncode == 0, done.stderr
        outcomes.append((
            done.stdout.replace(str(tmp_path / name), "").split(" [delta")[0],
            rows(target, "SELECT * FROM task_history ORDER BY id"),
            event_keys(target),
            rows(target, "SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name"),
        ))
    assert outcomes[0] == outcomes[1]
    report, _, events, tables = outcomes[0]
    assert "2 task row(s) added, 3 event row(s) added, 0 chat summary row(s) refreshed" in report
    assert "taken back" not in report
    assert events == [("a", 1), ("a", 2), ("b", 1), ("c", 1)]
    assert ("taken_back",) not in tables


@pytest.mark.parametrize(
    "rule",
    [
        None,
        "",
        "not json",
        "[]",
        '{"own": "AND 1 "}',
        '{"own": 1, "params": []}',
        '{"own": "AND nonsense( ", "params": []}',
        "-> nowhere",
    ],
)
def test_a_file_that_does_not_say_whose_the_rows_are_stops_the_sync(
    tmp_path: Path, rule: str | None
) -> None:
    """Nothing is read from or merged into a history whose ``own-rows.json`` cannot be gone by.

    The file is a directory (*rule* is ``None``), is empty, is no
    JSON, holds no condition with its parameters, or one SQLite does
    not take, or is a link that leads nowhere (the last *rule*).
    Without the file the same two histories sync.

    The reader refuses any name that is there after nothing opened
    under it, so also a file that a daemon puts in such a link's place
    between the two looks.  That instant lies between two statements
    of the reader and cannot be staged without a stand-in for one of
    them, so the link alone is tested here.
    """
    for side in (0, 1):
        histories = two_histories(tmp_path / f"damaged-{side}")
        said = histories[side].parent / sync_db.OWN_ROWS_FILE
        if rule is None:
            said.mkdir()
        elif rule == "-> nowhere":
            try:
                said.symlink_to("no-such-file")
            except OSError as exc:  # Windows without the privilege to make links
                if getattr(exc, "winerror", None) != 1314:
                    raise
                pytest.skip("this user may not create symbolic links")
        else:
            said.write_text(rule)

        done = sync(*map(str, histories))

        assert done.returncode != 0
        assert f"cannot tell whose the rows of {histories[side]} are" in done.stderr
        assert task_ids(histories[1]) == ["c"]
        if rule is None:
            said.rmdir()
        else:
            said.unlink()
        assert sync(*map(str, histories)).returncode == 0
        assert task_ids(histories[1]) == ["a", "b", "c"]


SEVERAL = '{"own": "AND user NOT IN (?) ", "params": ["guest@example.org"]}'
"""An ``own-rows.json`` of a machine that somebody else than its owner uses."""
THEIRS = b"PRIVATE-GUEST"
"""What every row says that is the guest's, or about what the guest ran."""


def a_history_of_two_users(home: Path) -> tuple[Path, Path]:
    """Make a history in *home* that its rule calls the owner's in part, and a whole copy of it.

    The owner ran ``mine`` in the chat ``both``; the guest ran
    ``theirs`` in that chat and ``alone`` in one of the guest's own.  A
    task without an id and an event of no task lie there too.  Around
    them: the usage tallies, a deletion record, and what a delta never
    held: a table and a view of this machine's own, the planner's
    statistics, and a trigger with the name of a table, which writes
    what is deleted into the deletion records.

    Returns:
        The history and the copy, a snapshot as ``VACUUM INTO`` makes it.
    """
    home.mkdir(parents=True)
    database, copy = home / "history.db", home / "history.db.outgoing"
    (home / sync_db.OWN_ROWS_FILE).write_text(SEVERAL)
    conn = make_db(database)
    conn.execute("ALTER TABLE task_history ADD COLUMN user TEXT DEFAULT ''")
    add_chats(conn, ("both", "PRIVATE-GUEST said last", 9), ("guests", "PRIVATE-GUEST notes", 9))
    add_task(conn, "mine", events=2, chat_id="both", task="Plot the results")
    add_task(conn, "theirs", events=1, chat_id="both", task="PRIVATE-GUEST errand")
    add_task(conn, "alone", events=1, chat_id="guests", task="PRIVATE-GUEST notes")
    add_task(conn, None, task="PRIVATE-GUEST without an id")
    conn.execute(
        "UPDATE task_history SET user = 'guest@example.org' WHERE id IN ('theirs', 'alone')"
    )
    _tombstone(conn, "deleted_tasks", "deleted-once", 5.0)
    conn.executescript("""
        INSERT INTO events (task_id, seq, event_json, timestamp)
            VALUES ('gone', 1, 'PRIVATE-GUEST event of no task', 1);
        INSERT INTO model_usage (model, count) VALUES ('PRIVATE-GUEST model', 3);
        INSERT INTO frequent_tasks (task, count) VALUES ('PRIVATE-GUEST errand', 2);
        CREATE TABLE vault_items (id TEXT PRIMARY KEY);
        INSERT INTO vault_items VALUES ('PRIVATE-GUEST item');
        CREATE VIEW guests_tasks AS SELECT * FROM task_history WHERE user != '';
        CREATE TRIGGER events AFTER DELETE ON task_history BEGIN
            INSERT INTO deleted_tasks VALUES ('PRIVATE-GUEST ' || old.task, 1);
        END;
        ANALYZE;
    """)
    conn.execute("VACUUM INTO ?", (str(copy),))
    conn.close()
    return database, copy


def test_own_rows_only_cuts_a_copy_down_to_what_a_delta_carries_of_the_history(
    tmp_path: Path,
) -> None:
    """The owner's tasks and their events stay in the copy, and the history is not written to.

    The chat rows are worked out again from the tasks that stay, the
    tables a replacement fills again are empty and so is the note of
    the highest row number each table gave out, every other table,
    view and trigger is gone, and the file says nothing of the guest
    in a page that no row uses.
    """
    database, copy = a_history_of_two_users(tmp_path / "home")
    before = database.read_bytes()

    done = sync("--own-rows-only", str(database), str(copy))

    assert (done.returncode, done.stdout, done.stderr) == (0, "several 1 3\n", "")
    assert rows(copy, "SELECT type, name FROM sqlite_master WHERE type != 'index' ORDER BY 2") == [
        ("table", name)
        for name in (
            "chat_summaries", "deleted_tasks", "events", "frequent_tasks",
            "model_usage", "sqlite_sequence", "task_history",
        )
    ]
    assert task_ids(copy) == ["mine"]
    assert event_keys(copy) == [("mine", 1), ("mine", 2)]
    assert chats(copy) == [("both", "Plot the results", 1000000)]
    tallies = "SELECT (SELECT COUNT(*) FROM model_usage), (SELECT COUNT(*) FROM frequent_tasks)"
    assert rows(copy, tallies) == [(0, 0)] and rows(database, tallies) == [(1, 1)]
    ever = "SELECT name, seq FROM sqlite_sequence ORDER BY name"
    assert rows(copy, ever) == [] and rows(database, ever) == [("events", 5), ("model_usage", 1)]
    assert rows(copy, "SELECT id FROM deleted_tasks") == [("deleted-once",)]
    assert THEIRS not in copy.read_bytes()
    assert database.read_bytes() == before and THEIRS in before


def test_own_rows_only_cuts_down_a_copy_that_can_hold_no_row_of_a_chat(tmp_path: Path) -> None:
    """A copy without the chat table, or from before tasks named their parent, gets no chat rows.

    The guest's task goes from it all the same, and what the chat
    table said of the chat the guest wrote in last.
    """
    home = tmp_path / "home"
    home.mkdir()
    (home / sync_db.OWN_ROWS_FILE).write_text(SEVERAL)
    for name, has_chat_table in (("no-chat-table.db", False), ("no-parents.db", True)):
        copy = home / name
        conn = make_db(copy)
        conn.execute("ALTER TABLE task_history ADD COLUMN user TEXT DEFAULT ''")
        if has_chat_table:
            conn.execute("ALTER TABLE task_history DROP COLUMN parent_task_id")
            add_chats(conn, ("both", "PRIVATE-GUEST said last", 9))
        add_task(conn, "mine", events=1, chat_id="both")
        add_task(conn, "theirs", events=1, chat_id="both", task="PRIVATE-GUEST errand")
        conn.execute("UPDATE task_history SET user = 'guest@example.org' WHERE id = 'theirs'")
        conn.close()

        done = sync("--own-rows-only", str(home / "history.db"), str(copy))

        assert (done.returncode, done.stdout, done.stderr) == (0, "several 1 1\n", "")
        assert task_ids(copy) == ["mine"] and event_keys(copy) == [("mine", 1)]
        assert rows(copy, "SELECT name FROM sqlite_master WHERE name = 'chat_summaries'") == (
            [("chat_summaries",)] if has_chat_table else []
        )
        assert not has_chat_table or chats(copy) == []
        assert THEIRS not in copy.read_bytes()


def test_own_rows_only_says_whose_the_rows_are_and_opens_no_database_to_say_it(
    tmp_path: Path,
) -> None:
    """``one`` without a rule and under one that names nobody; ``several`` under one that does.

    The history need not be there: the rule lies beside where it
    would be, and a copy is cut down by it all the same.
    """
    _, copy = a_history_of_two_users(tmp_path / "elsewhere")
    home = tmp_path / "home"
    home.mkdir()
    database, rule = home / "history.db", home / sync_db.OWN_ROWS_FILE
    nobody = '{"own": "", "params": []}'
    for said, answer in ((None, "one"), (SEVERAL, "several"), (nobody, "one")):
        if said is not None:
            rule.write_text(said)
        done = sync("--own-rows-only", str(database))
        assert (done.returncode, done.stdout, done.stderr) == (0, f"{answer}\n", "")
    done = sync("--own-rows-only", str(database), str(home / "no-such-copy.db"))
    assert (done.returncode, done.stdout, done.stderr) == (0, "one\n", "")
    assert sorted(path.name for path in home.iterdir()) == [sync_db.OWN_ROWS_FILE]

    rule.write_text(SEVERAL)
    done = sync("--own-rows-only", str(database), str(copy))

    assert (done.returncode, done.stdout, done.stderr) == (0, "several 1 3\n", "")
    assert task_ids(copy) == ["mine"]


def test_own_rows_only_refuses_what_it_cannot_cut_down_and_leaves_the_history_alone(
    tmp_path: Path,
) -> None:
    """Each refusal is one line and exit status 1; a command line that asks for more is usage."""
    database, copy = a_history_of_two_users(tmp_path / "home")
    linked, rule = database.with_name("linked.db"), database.with_name(sync_db.OWN_ROWS_FILE)
    os.link(database, linked)
    torn = tmp_path / "torn.db"
    torn.write_text("not a database at all\n" * 200)
    before, whole = database.read_bytes(), [None, "alone", "mine", "theirs"]
    for copies, said, complaint in (
        ((str(database),), SEVERAL, "is the history itself, not a copy of it"),
        ((str(linked),), SEVERAL, "is the history itself, not a copy of it"),
        ((str(tmp_path / "no-such-copy.db"),), SEVERAL, "database not found"),
        ((str(torn),), SEVERAL, "file is not a database"),
        (("me@elsewhere:/copy.db",), SEVERAL, "is not on the machine of"),
        ((), "not json", "cannot tell whose the rows of"),
        ((str(copy),), '{"own": "AND nonsense( ", "params": []}', "cannot tell whose the rows of"),
    ):
        rule.write_text(said)

        done = sync("--own-rows-only", str(database), *copies)

        assert (done.returncode, done.stdout) == (1, "")
        assert done.stderr.startswith("sync_db: ") and complaint in done.stderr
        assert done.stderr.count("\n") == 1
        assert database.read_bytes() == before
    assert task_ids(copy) == whole
    for more in (["--full"], ["--dry-run"], ["--edit-delta", "true"]):
        done = sync("--own-rows-only", str(database), str(copy), *more)
        assert done.returncode == 2
        assert "--own-rows-only goes with none of --full, --dry-run and --edit-delta" in done.stderr
    done = sync(str(database))
    assert done.returncode == 2 and "the following arguments are required: target" in done.stderr
    assert task_ids(copy) == whole


@posix_only("drives the script against a POSIX login and with a bash ssh stand-in")
def test_own_rows_only_cuts_the_copy_down_on_the_machine_that_holds_it(
    tmp_path: Path, real_ssh: tuple[str, dict[str, str]]
) -> None:
    """Over ssh the phase runs where the history and its copy are, with the modules it is sent.

    The remote shell that prints when it starts is the stand-in's (see ``FAKE_SSH``).
    """
    database, copy = a_history_of_two_users(tmp_path / "remote")
    login, env = real_ssh

    done = sync("--own-rows-only", f"{login}:{database}", f"{login}:{copy}", env=env)

    assert (done.returncode, done.stdout) == (0, "several 1 3\n"), done.stderr
    assert task_ids(copy) == ["mine"] and THEIRS not in copy.read_bytes()
    assert chats(copy) == [("both", "Plot the results", 1000000)]

    _, env = ssh_stand_in(tmp_path, FAKE_SSH.replace("exec ", "echo Welcome\nexec "))
    done = sync("--own-rows-only", f"me@fakehost:{database}", env=env)

    assert done.returncode == 1
    assert "does the remote shell print when it starts?" in done.stderr


# --------------------------------------------------------------------------
# the office's daily spend rows of two machines
# --------------------------------------------------------------------------

HOST_NAME = """import socket


def gethostname() -> str:
    return "{host}"


socket.gethostname = gethostname
"""
"""The ``sitecustomize`` of a machine of the tests: its programs run here under its host name."""
BOOK = """
import sys

from kiss.agents.sorcar import persistence
from kiss.server import office_ai

office_ai._account("owner@example.com", "one-model", int(sys.argv[1]), float(sys.argv[2]))
print(persistence._current_db_path())
"""
"""What a machine's daemon does for a chat of the office: it books the call's spend."""


def machine(root: Path, host: str) -> dict[str, str]:
    """Return the environment of the programs of machine *host*, its KISS home under *root*.

    They import the machine's ``sitecustomize`` and then this checkout's ``kiss``
    (:func:`source_pinned_env`).
    """
    site = root / host / "site"
    site.mkdir(parents=True)
    (site / "sitecustomize.py").write_text(HOST_NAME.format(host=host))
    env = source_pinned_env(KISS_HOME=str(root / host / ".kiss"))
    env["PYTHONPATH"] = f"{site}{os.pathsep}{env['PYTHONPATH']}"
    return env


def book(env: dict[str, str], tokens: int, cost: float) -> Path:
    """Book one call of the office on the machine of *env*; return the path of its history."""
    done = subprocess.run(
        [sys.executable, "-c", BOOK, str(tokens), str(cost)],
        capture_output=True, text=True, check=False, env=env, timeout=120,
    )
    assert done.returncode == 0, done.stderr
    return Path(done.stdout.splitlines()[-1])


def phase(env: dict[str, str], name: str, database: Path, *args: str, data: bytes = b"") -> bytes:
    """Run one phase of a sync as a program of the machine that holds *database*."""
    done = subprocess.run(
        [sys.executable, "-m", "kiss.scripts.sync_db", name, str(database), *args],
        input=data, capture_output=True, check=False, env=env, timeout=120,
    )
    assert done.returncode == 0, done.stderr.decode()
    return done.stdout


def sync_machines(
    source: tuple[dict[str, str], Path],
    target: tuple[dict[str, str], Path],
    commit: str = "commit",
    full: bool = False,
) -> dict:
    """Sync *source* into *target* as two machines do: each phase runs where its database is.

    Args:
        source: The environment of the source's machine and its history.
        target: The same of the target.
        commit: ``rollback`` for a dry run.
        full: Ship every row of the source, as ``--full`` does.

    Returns:
        The statistics of the merge.
    """
    if full:
        empty = io.BytesIO()
        sync_db.write_json_gz({}, empty)
        manifest = empty.getvalue()
    else:
        manifest = phase(target[0], sync_db.PHASE_MANIFEST, target[1])
    delta = phase(source[0], sync_db.PHASE_EXTRACT, source[1], data=manifest)
    stats: dict = json.loads(phase(target[0], sync_db.PHASE_MERGE, target[1], commit, data=delta))
    return stats


def test_two_machines_keep_both_office_spend_rows_of_a_day(tmp_path: Path) -> None:
    """What two machines spent on one model on one day is on both after a sync either way.

    The same owner asks the same model on the same day on two machines.  Each
    machine books its calls to a row of its own (its host name is in the row's
    id), so a sync either way gives each machine the other's row.  Until
    2026-12-22 both rows had one id: the sync took the other machine's row for
    one it already had, and each machine showed only its own spend.
    """
    alpha_env, beta_env = machine(tmp_path, "alpha"), machine(tmp_path, "beta")
    alpha = (alpha_env, book(alpha_env, 100, 1.25))
    beta = (beta_env, book(beta_env, 200, 2.5))
    spend = "SELECT machine, cost, tokens, steps FROM task_history ORDER BY machine"

    assert sync_machines(alpha, beta)["tasks_inserted"] == 1
    assert sync_machines(beta, alpha)["tasks_inserted"] == 1

    assert rows(alpha[1], spend) == [("", 1.25, 100, 1), ("beta", 2.5, 200, 1)]
    assert rows(beta[1], spend) == [("", 2.5, 200, 1), ("alpha", 1.25, 100, 1)]

    # A call made after the rows travelled is booked where it was made, not
    # onto the copy of the other machine's row.
    book(alpha_env, 60, 0.75)
    assert rows(alpha[1], spend) == [("", 2.0, 160, 2), ("beta", 2.5, 200, 1)]


def say_split(history: Path, ran_on: str, said: str, more: str = "") -> None:
    """Write what the row that ran on *ran_on* says of its cost by model, and *more* columns."""
    conn = sqlite3.connect(history)
    conn.execute(
        f"UPDATE task_history SET model_costs = ?{more} WHERE machine = ?", (said, ran_on)
    )
    conn.commit()
    conn.close()


def test_a_charge_made_after_a_row_travelled_reaches_its_copy(tmp_path: Path) -> None:
    """What a machine charges a finished row after a sync is on the other machine after the next.

    The office's row of a day grows with every call, and a side call that
    ends after its task is charged to the task's finished row.  Until
    2026-12-28 a sync left a row it had copied once as it was, so the other
    machine showed the sum of the first sync for good.  Only a copy is
    raised, and never lowered: what another machine says of a row that ran
    here changes nothing.
    """
    alpha_env, beta_env = machine(tmp_path, "alpha"), machine(tmp_path, "beta")
    alpha = (alpha_env, book(alpha_env, 100, 1.25))
    beta = (beta_env, book(beta_env, 200, 2.5))
    spend = "SELECT machine, cost, tokens, steps, model_costs FROM task_history ORDER BY machine"
    say_split(alpha[1], "", "of 1.25")
    sync_machines(alpha, beta)
    sync_machines(beta, alpha)
    first = rows(beta[1], spend)[1]
    book(alpha_env, 60, 0.75)
    say_split(alpha[1], "", "of 2")
    own = rows(alpha[1], spend)[0]
    assert first == ("alpha", 1.25, 100, 1, "of 1.25") and own == ("", 2.0, 160, 2, "of 2")

    # A dry run counts the copy and leaves it.
    assert sync_machines(alpha, beta, commit="rollback")["copies_raised"] == 1
    assert rows(beta[1], spend)[1] == first

    done = sync_machines(alpha, beta)

    assert (done["tasks_inserted"], done["copies_raised"]) == (0, 1)
    assert rows(beta[1], spend)[0][:4] == ("", 2.5, 200, 1)
    assert rows(beta[1], spend)[1] == ("alpha", *own[1:])
    assert sync_machines(alpha, beta)["copies_raised"] == 0

    # beta's copy says more of the cost and less of the tokens than alpha's
    # row: the tokens are raised, the cost and the split of that cost stay.
    say_split(beta[1], "alpha", "of 9", ", cost = 9, tokens = 7")
    assert sync_machines(alpha, beta)["copies_raised"] == 1
    assert rows(beta[1], spend)[1] == ("alpha", 9.0, 160, 2, "of 9")
    # Every row of beta travels to alpha, the copy of alpha's row too: alpha's row is alpha's.
    assert sync_machines(beta, alpha, full=True)["copies_raised"] == 0
    assert rows(alpha[1], spend)[0] == own


def test_a_copy_is_raised_by_the_row_of_the_same_task_only(tmp_path: Path) -> None:
    """A copy takes what the source's row of the same task and machine says, and no other row's.

    Both databases hold copies of rows that ran on a third machine.  Under
    one id they are one task where they began at the same moment on the
    same machine; a row that ran on this machine is not a copy, whether
    it names no machine or, in a database that was copied whole, this
    one.  Nor is a copy raised that the target's daemon charges itself:
    it holds the record of a sub-agent of "charged" on another machine,
    whose growth it adds to that row and to the one above it, and would
    add again.
    """
    source, target = tmp_path / "src.db", tmp_path / "dst.db"
    for path, spent in ((source, 5), (target, 4)):
        conn = make_db(path)
        conn.execute("ALTER TABLE task_history ADD COLUMN machine TEXT DEFAULT ''")
        for task_id in ("same", "elsewhere", "reused", "own", "named", "above"):
            add_task(conn, task_id, steps=spent)
        add_task(conn, "charged", steps=spent, parent_task_id="above")
        conn.execute(
            "UPDATE task_history SET machine = 'gamma', cost = steps, tokens = steps * 100"
        )
        conn.execute(
            "UPDATE task_history SET machine = ? WHERE id = 'named'", (sync_db.host_name(),)
        )
        conn.close()
    conn = sqlite3.connect(target, isolation_level=None)
    conn.execute("UPDATE task_history SET machine = 'delta' WHERE id = 'elsewhere'")
    conn.execute("UPDATE task_history SET timestamp = 2000 WHERE id = 'reused'")
    conn.execute("UPDATE task_history SET machine = '' WHERE id = 'own'")
    conn.execute("CREATE TABLE remote_subtasks (task_id TEXT PRIMARY KEY, parent_task_id TEXT)")
    conn.execute("INSERT INTO remote_subtasks VALUES ('sub-agent', 'charged')")
    conn.close()
    costs = "SELECT id, cost, tokens, steps FROM task_history ORDER BY id"
    before = rows(target, costs)

    dry = sync(str(source), str(target), "--dry-run")

    assert "raise 1 task row(s) to what the task cost since" in dry.stdout, dry.stderr
    assert rows(target, costs) == before
    done = sync(str(source), str(target))
    assert "1 task row(s) raised to what the task cost since" in done.stdout, done.stderr
    assert rows(target, costs) == [*before[:6], ("same", 5.0, 500, 5)]
    again = sync(str(source), str(target), "--full")
    assert again.returncode == 0 and "row(s) raised" not in again.stdout, again.stderr
    assert rows(target, costs)[:6] == before[:6]


# --------------------------------------------------------------------------
# a database of this release: its events in a file of their own, and an archive
# --------------------------------------------------------------------------

DAY = 86400.0
"""Seconds.  The daemon archives a chat nobody used for ``history_archive.LIVE_DAYS`` days."""
NOTHING = "0 task row(s) added, 0 event row(s) added"
"""What a sync says of the tasks and the events when it brought none."""
NO_TABLE = "SELECT type FROM sqlite_master WHERE name = 'events'"
"""What a history file holds under the name ``events``: an index, where its events lie apart."""


class Machines:
    """The machines of one test: a KISS home each, written by the web app's own code.

    That code works on one database at a time, so a test moves it from
    home to home (:meth:`use`) and closes the database before the
    script runs (:meth:`stop`), as on a machine whose daemon is stopped.
    """

    def __init__(self, root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Keep where the homes go and what puts the web app's settings back after the test."""
        self.root = root
        self.monkeypatch = monkeypatch

    def use(self, name: str) -> Path:
        """Make the web app's code work in the home of machine *name*; return its history file.

        The first call for a name makes the database as a daemon does
        when it starts: a history file and an events file beside it.
        """
        close_db()
        home = self.root / name
        home.mkdir(exist_ok=True)
        self.monkeypatch.setattr(persistence, "_KISS_DIR", home)
        self.monkeypatch.setattr(persistence, "_DB_PATH", home / "history.db")
        self.monkeypatch.setattr(persistence, "_owner_state", None)
        persistence._get_db()
        return home / "history.db"

    def stop(self) -> None:
        """Close the database the web app's code has open."""
        close_db()


@pytest.fixture
def machines(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Machines]:
    """Give the test machines whose databases the web app's code makes and fills."""
    yield Machines(tmp_path, monkeypatch)
    close_db()


def write_events(task_id: str, prompt: str, numbers: range) -> None:
    """Write the events *numbers* of a task on the machine in use: each says ``<prompt> <n>``."""
    for number in numbers:
        persistence._append_chat_event(
            {"type": "text", "text": f"{prompt} {number}"}, task_id=task_id
        )


def run_task(prompt: str, events: int, chat_id: str = "") -> str:
    """Run a task to its end on the machine in use, in a chat of its own or in *chat_id*."""
    task_id, _ = persistence._add_task(prompt, chat_id=chat_id)
    write_events(task_id, prompt, range(events))
    persistence._save_task_result(f"done {prompt}", task_id, success=True)
    persistence._save_task_extra({"endTs": int(time.time() * 1000)}, task_id=task_id)
    persistence._flush_chat_events()
    return task_id


def texts(task_id: str) -> list[str]:
    """What the web app shows of a task on the machine in use: its events' texts, in order."""
    session = persistence._load_chat_events_by_task_id(task_id)
    assert session is not None
    return [event["text"] for event in cast("list[dict[str, str]]", session["events"])]


def archive_all() -> int:
    """Run the daemon's pass over the machine in use as in 45 days; return the tasks it moved."""
    return history_archive.run(now=time.time() + 45 * DAY).tasks


def files_of(history: Path) -> tuple[Path, Path, Path, Path]:
    """The history file and the events file of a database, then the two files of its archive."""
    old = db_files.archive_db_path(str(history))
    return (
        history,
        Path(db_files.events_db_path(str(history))),
        Path(old),
        Path(db_files.events_db_path(old)),
    )


def folder(history: Path) -> dict[str, bytes]:
    """Every file beside a history file, itself included, with what it holds."""
    return {path.name: path.read_bytes() for path in history.parent.iterdir() if path.is_file()}


def test_two_databases_of_this_release_sync_as_the_two_files_each_is(machines: Machines) -> None:
    """Events are read from the source's events file and written into the target's.

    The source is only read: no file beside it changes and none appears.
    The target's history file gets no ``events`` table, which would hide
    its events file from the web app.  A second sync finds nothing to
    bring, and the other direction works the same way.
    """
    source = machines.use("source")
    apple = run_task("apple", 3)
    target = machines.use("target")
    banana = run_task("banana", 2)
    machines.stop()
    before = folder(source)

    done = sync(str(source), str(target))

    assert done.returncode == 0, done.stderr
    assert "1 task row(s) added, 3 event row(s) added" in done.stdout
    assert folder(source) == before
    history, events, old, _ = files_of(target)
    assert task_ids(history) == sorted([apple, banana]) and not old.exists()
    assert event_keys(events) == sorted(
        [(apple, 0), (apple, 1), (apple, 2), (banana, 0), (banana, 1)]
    )
    assert rows(history, NO_TABLE) == [("index",)]
    assert NOTHING in sync(str(source), str(target)).stdout
    assert "1 task row(s) added, 2 event row(s) added" in sync(str(target), str(source)).stdout
    machines.use("source")
    assert texts(banana) == ["banana 0", "banana 1"] and texts(apple)[2] == "apple 2"


def test_a_database_of_an_earlier_release_syncs_with_one_of_this_release(
    machines: Machines, tmp_path: Path
) -> None:
    """One side keeps its events in the history file, the other in a file of their own.

    Either way the rows arrive where the receiving side keeps them,
    neither side's files are rearranged, and a second sync finds
    nothing to bring.
    """
    earlier = tmp_path / "earlier.db"
    conn = make_db(earlier)
    add_task(conn, "old-a", events=2)
    conn.close()
    current = machines.use("current")
    new = run_task("new", 1)
    machines.stop()

    forth, back = sync(str(earlier), str(current)), sync(str(current), str(earlier))

    assert (forth.returncode, back.returncode) == (0, 0), forth.stderr + back.stderr
    history, events, _, _ = files_of(current)
    assert task_ids(history) == task_ids(earlier) == sorted(["old-a", new])
    assert event_keys(events) == event_keys(earlier) == sorted(
        [("old-a", 1), ("old-a", 2), (new, 0)]
    )
    assert rows(history, NO_TABLE) == [("index",)]
    assert not files_of(earlier)[1].exists()
    assert NOTHING in sync(str(earlier), str(current)).stdout
    assert NOTHING in sync(str(current), str(earlier)).stdout
    machines.use("current")
    assert texts(new) == ["new 0"]


def test_what_the_target_archived_is_not_sent_again(machines: Machines) -> None:
    """A task in the target's archive is one the target holds: a sync brings nothing of it.

    Nothing is written beside the archive, where the daemon would take
    it for rows to merge back, and the archive itself is not written.
    ``--full``, which asks the target for no list of what it holds,
    changes none of that.
    """
    source = machines.use("source")
    task = run_task("apple", 3)
    target = machines.use("target")
    machines.stop()
    assert "1 task row(s) added, 3 event row(s) added" in sync(str(source), str(target)).stdout
    machines.use("target")
    assert archive_all() == 1
    machines.stop()
    history, events, old, old_events = files_of(target)
    archive = old.read_bytes(), old_events.read_bytes()
    assert (task_ids(history), task_ids(old)) == ([], [task])

    for flags in ((), ("--full",)):
        done = sync(str(source), str(target), *flags)

        assert done.returncode == 0, done.stderr
        assert NOTHING in done.stdout, flags
        assert (task_ids(history), event_keys(events)) == ([], [])
        assert (old.read_bytes(), old_events.read_bytes()) == archive


def test_what_the_source_archived_travels_with_the_rest(machines: Machines) -> None:
    """A sync reads the source's archive as well, and leaves every file of the source as it is."""
    source = machines.use("source")
    old_task = run_task("cherry", 2)
    assert archive_all() == 1
    new_task = run_task("date", 1)
    target = machines.use("target")
    machines.stop()
    before = folder(source)
    assert task_ids(source) == [new_task]

    done = sync(str(source), str(target))

    assert done.returncode == 0, done.stderr
    assert "2 task row(s) added, 3 event row(s) added" in done.stdout
    assert folder(source) == before
    history, events, old, _ = files_of(target)
    assert task_ids(history) == sorted([old_task, new_task]) and not old.exists()
    assert event_keys(events) == sorted([(old_task, 0), (old_task, 1), (new_task, 0)])
    assert NOTHING in sync(str(source), str(target)).stdout
    machines.use("target")
    assert texts(old_task) == ["cherry 0", "cherry 1"]


def mover_of(history: Path) -> sqlite3.Connection:
    """Open the four files of a database on one connection, as its daemon does to move a chat."""
    conn = sqlite3.connect(history, isolation_level=None, check_same_thread=False)
    for schema, file in zip(("evdb", "old", "oldev"), files_of(history)[1:]):
        conn.execute(f"ATTACH DATABASE ? AS {schema}", (str(file),))
    return conn


def sent(source: Path, target: Path) -> tuple[int, int]:
    """Sync *source* into *target* in this process; return the task and event rows added."""
    ends = sync_db.Location(str(source)), sync_db.Location(str(target))
    stats = sync_db.synchronize(*ends, sync_db.Runner("python3", None, []))
    return stats["tasks_inserted"], stats["events_inserted"]


@pytest.mark.parametrize("phase", [sync_db.PHASE_MANIFEST, sync_db.PHASE_EXTRACT])
def test_a_chat_between_two_commits_of_its_move_is_read_where_it_arrives(
    machines: Machines, phase: str
) -> None:
    """A database is read at a moment at which no writer is between two of its commits.

    Here a writer has the chat out of the archive and not yet in the
    live files, as files read a statement apart show it when a daemon
    brings it back in between: it was in neither place, a manifest
    did not list it and an extract left it behind.  Both wait until
    the writer has ended.
    """
    home = machines.use("home")
    task = run_task("apple", 3)
    assert archive_all() == 1
    peer = machines.use("peer")
    machines.stop()
    mover = mover_of(home)
    mover.execute("BEGIN")
    mover.execute("INSERT INTO main.task_history SELECT * FROM old.task_history")
    mover.execute("INSERT INTO evdb.events SELECT * FROM oldev.events")
    archive = db_files.connect(str(files_of(home)[2]), isolation_level=None)
    archive.execute("DELETE FROM task_history")
    archive.execute("DELETE FROM events")
    archive.close()
    ends = threading.Timer(0.3, mover.execute, ["COMMIT"])
    ends.start()
    try:
        if phase == sync_db.PHASE_MANIFEST:
            manifest = io.BytesIO()
            sync_db.phase_manifest(str(home), [], io.BytesIO(), manifest)
            manifest.seek(0)
            assert sync_db.read_json_gz(manifest)["tasks"] == {task: 2}
        else:
            assert sent(home, peer) == (1, 3)
    finally:
        ends.join()
        mover.close()


def test_an_archive_made_while_a_read_waits_for_its_maker_is_read_too(
    machines: Machines, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Which files a database is made of is decided at the moment its read begins.

    The first chat of a machine to grow old goes into an archive made
    for it.  Here that is one transaction, under way when the files of
    the database are looked for: there is no archive then, and the
    chat is in it once the writer has ended.  A writer that has not
    ended when the wait is over is "could not read", not a view of
    the files, also where it ends before the next try would be made.
    (That SQLite refuses a lock for another reason than a writer, or
    than a file that may only be read, is not reachable from a test.)
    """
    home = machines.use("home")
    run_task("apple", 3)
    peer = machines.use("peer")
    machines.stop()
    mover = mover_of(home)
    mover.execute("BEGIN IMMEDIATE")
    mover.execute("CREATE TABLE old.task_history AS SELECT * FROM main.task_history")
    mover.execute("CREATE TABLE oldev.events AS SELECT * FROM evdb.events")
    mover.execute("DELETE FROM main.task_history")
    mover.execute("DELETE FROM evdb.events")
    ends = threading.Timer(0.3, mover.execute, ["COMMIT"])
    ends.start()
    try:
        assert sent(home, peer) == (1, 3)
        ends.join()

        mover.execute("BEGIN IMMEDIATE")
        ends = threading.Timer(3.5, mover.execute, ["ROLLBACK"])
        ends.start()
        monkeypatch.setattr(sync_db, "LOCK_WAIT_SECONDS", 0.2)
        monkeypatch.setattr(sync_db, "LOCK_PAUSE_SECONDS", 5.0)
        with pytest.raises(sync_db.SyncError, match="locked"):
            sent(home, peer)
        ends.cancel()
    finally:
        ends.join()
        mover.close()


@posix_only("a file is made read-only with chmod")
def test_a_source_that_may_only_be_read_is_read_as_any_reader_sees_it(machines: Machines) -> None:
    """No write lock can be had on its files, which are read without one.

    Also once the files may be written again while the ones SQLite left
    beside them for the reader that could not write may not.
    """
    source = machines.use("source")
    run_task("cherry", 2)
    assert archive_all() == 1
    run_task("date", 1)
    targets = machines.use("first"), machines.use("second")
    machines.stop()
    for mode, target in zip((0o444, 0o600), targets):
        for file in files_of(source):
            file.chmod(mode)

        done = sync(str(source), str(target))

        assert done.returncode == 0, done.stderr
        assert "2 task row(s) added, 3 event row(s) added" in done.stdout


def test_events_of_a_task_the_target_archived_wait_in_its_live_events_for_the_daemon(
    machines: Machines,
) -> None:
    """New events of an archived task go into the target's live events file, and only they.

    The archive is not written and the task's row is not copied out of
    it.  Until the daemon's next pass the task's events lie in two
    files: a sync from that database gives a third machine the task
    with each event once.  The pass then brings the chat back whole.
    A deletion the target records of the id from before the task began
    keeps them out no more than it kept the row out: they were dropped
    at every sync once the row was in the archive.
    """
    source = machines.use("source")
    task = run_task("apple", 3)
    target, third = machines.use("target"), machines.use("third")
    machines.stop()
    assert sync(str(source), str(target)).returncode == 0
    machines.use("target")
    assert archive_all() == 1
    machines.use("source")
    write_events(task, "apple", range(3, 5))
    persistence._flush_chat_events()
    machines.stop()
    history, events, old, old_events = files_of(target)
    archive = old.read_bytes(), old_events.read_bytes()
    conn = sqlite3.connect(history, isolation_level=None)
    conn.execute("INSERT INTO deleted_tasks (id, deleted_ts) VALUES (?, 1.0)", (task,))
    conn.close()

    done = sync(str(source), str(target))

    assert done.returncode == 0, done.stderr
    assert "0 task row(s) added, 2 event row(s) added" in done.stdout
    assert (task_ids(history), event_keys(events)) == ([], [(task, 3), (task, 4)])
    assert (old.read_bytes(), old_events.read_bytes()) == archive
    assert NOTHING in sync(str(source), str(target)).stdout
    assert "1 task row(s) added, 5 event row(s) added" in sync(str(target), str(third)).stdout
    assert event_keys(files_of(third)[1]) == [(task, seq) for seq in range(5)]

    machines.use("target")
    history_archive.run()
    assert texts(task) == [f"apple {number}" for number in range(5)]
    machines.stop()
    assert (task_ids(history), task_ids(old)) == ([task], [])


def test_a_deletion_reaches_a_task_the_target_archived(machines: Machines) -> None:
    """The record of a deletion goes into the target's live history file; its daemon acts on it.

    The archive is not the sync's to write: the task stays there until
    the daemon's next pass, which deletes what a recorded deletion
    applies to.  Until then the task does not travel back to the
    machine it was deleted on.
    """
    source = machines.use("source")
    gone, kept = run_task("apple", 3), run_task("banana", 1)
    target = machines.use("target")
    machines.stop()
    assert sync(str(source), str(target)).returncode == 0
    machines.use("target")
    assert archive_all() == 2
    machines.use("source")
    assert persistence._delete_task(gone) == 1
    machines.stop()
    history, _, old, old_events = files_of(target)

    done = sync(str(source), str(target))

    assert done.returncode == 0, done.stderr
    assert rows(history, "SELECT id FROM deleted_tasks") == [(gone,)]
    assert task_ids(old) == sorted([gone, kept])
    assert NOTHING in sync(str(target), str(source)).stdout
    assert task_ids(source) == [kept]

    machines.use("target")
    history_archive.run()
    machines.stop()
    assert (task_ids(history), task_ids(old)) == ([], [kept])
    assert {key[0] for key in event_keys(old_events)} == {kept}


def test_what_lies_beside_a_history_is_its_database_as_far_as_it_holds_the_tables(
    machines: Machines,
) -> None:
    """An archive without its events file still gives its tasks; an empty file is no archive.

    The tasks of such an archive travel without events, and as a
    target it is sent the events it lacks, into its live events file.
    Nothing that is missing is created, and the empty file stays empty.
    """
    source = machines.use("source")
    old_task = run_task("cherry", 2)
    assert archive_all() == 1
    new_task = run_task("date", 1)
    whole, bare, last = (machines.use(name) for name in ("whole", "bare", "last"))
    machines.stop()
    assert "2 task row(s) added, 3 event row(s) added" in sync(str(source), str(whole)).stdout
    _, events, old, old_events = files_of(source)

    old_events.unlink()

    assert "2 task row(s) added, 1 event row(s) added" in sync(str(source), str(bare)).stdout
    assert task_ids(bare) == sorted([old_task, new_task])
    assert "0 task row(s) added, 2 event row(s) added" in sync(str(whole), str(source)).stdout
    assert event_keys(events) == sorted([(old_task, 0), (old_task, 1), (new_task, 0)])
    assert not old_events.exists()

    old.write_bytes(b"")

    assert "1 task row(s) added, 1 event row(s) added" in sync(str(source), str(last)).stdout
    assert task_ids(last) == [new_task] and old.read_bytes() == b""


def test_a_database_whose_events_are_nowhere_is_refused_from_either_side(
    machines: Machines,
) -> None:
    """A history file of this release without its events is no database a sync can use.

    The script says so and creates no events file in place of the one
    that is gone; an empty file under its name holds no events either.
    """
    broken = machines.use("broken")
    run_task("apple", 1)
    sound = machines.use("sound")
    machines.stop()
    events = files_of(broken)[1]
    for left in (b"", None):
        events.unlink()
        if left is not None:
            events.write_bytes(left)
        for pair in ((broken, sound), (sound, broken)):
            done = sync(*map(str, pair))

            assert (done.returncode, done.stdout) == (1, "")
            assert "table 'events' is missing from the" in done.stderr
        assert events.read_bytes() == left if events.exists() else left is None
    assert task_ids(sound) == []


def test_a_history_that_stays_one_file_has_no_archive_whatever_lies_beside_it(
    machines: Machines, tmp_path: Path
) -> None:
    """Nothing of such a history is archived, so files with an archive's names are not its own."""
    other = machines.use("other")
    run_task("stray", 1)
    assert archive_all() == 1
    target = machines.use("target")
    machines.stop()
    history = tmp_path / "vault" / "history.db"
    history.parent.mkdir()
    conn = make_db(history)
    conn.execute("CREATE TABLE vault_meta (name TEXT PRIMARY KEY, value TEXT NOT NULL)")
    add_task(conn, "kept", events=1)
    conn.close()
    for theirs, beside in zip(files_of(other)[2:], files_of(history)[2:]):
        shutil.copy(theirs, beside)

    done = sync(str(history), str(target))

    assert done.returncode == 0, done.stderr
    assert "1 task row(s) added, 1 event row(s) added" in done.stdout
    assert task_ids(target) == ["kept"]


def test_a_new_task_of_a_chat_the_target_archived_joins_it_on_the_daemons_next_pass(
    machines: Machines,
) -> None:
    """A task that arrives for an archived chat gets its row in the live files, and only there.

    The chat then has a row in either place, the live one worked out
    from the new task alone.  The daemon's next pass makes one chat of
    the two, with every task and the title its user gave it.
    """
    home = machines.use("home")
    first = run_task("first", 2)
    chat = rows(home, "SELECT chat_id FROM task_history")[0][0]
    assert persistence._set_chat_summary(chat, "My title")
    peer = machines.use("peer")
    machines.stop()
    assert sync(str(home), str(peer)).returncode == 0
    machines.use("home")
    assert archive_all() == 1
    machines.use("peer")
    second = run_task("second", 1, chat_id=chat)
    machines.stop()
    history, _, old, _ = files_of(home)

    done = sync(str(peer), str(home))

    assert "1 task row(s) added, 1 event row(s) added" in done.stdout, done.stderr
    assert (task_ids(history), task_ids(old)) == ([second], [first])
    machines.use("home")
    history_archive.run()
    machines.stop()
    assert (task_ids(history), task_ids(old)) == (sorted([first, second]), [])
    assert rows(history, "SELECT user_summary FROM chat_summaries") == [("My title",)]


def test_what_is_shared_of_a_chat_the_target_archived_stays_until_the_chat_goes(
    machines: Machines,
) -> None:
    """A merge takes a deleted chat's shares only once neither place holds a task of it.

    The chat was deleted once, started again and archived since: the
    target records the old deletion, and its live history file, where
    the chat's share, its owner row and the message that waits in it
    stay, holds no task of it.  Deleted again, the chat keeps them
    until the daemon's pass takes its task out of the archive.
    """
    chat = "c" * 32
    access = " UNION ALL ".join(
        f"SELECT '{table}' FROM {table} WHERE {column} = '{chat}'"
        for table, column in (
            ("shares", "object_id"), ("chat_owners", "chat_id"), ("write_requests", "chat_id")
        )
    )
    source = machines.use("source")
    first = run_task("apple", 1, chat)
    target = machines.use("target")
    machines.stop()
    assert sync(str(source), str(target)).returncode == 0
    machines.use("source")
    assert persistence._delete_task(first) == 1
    again = run_task("apricot", 1, chat)
    machines.stop()
    assert sync(str(source), str(target)).returncode == 0
    history, _, old, _ = files_of(target)
    assert rows(history, "SELECT chat_id FROM deleted_chats") == [(chat,)]
    conn = sqlite3.connect(history, isolation_level=None)
    conn.execute(
        "INSERT INTO shares VALUES ('chat', ?, 'bob@example.org', 'ask', '', 1.0)", (chat,)
    )
    conn.execute(
        "INSERT INTO write_requests VALUES (?, 'bob@example.org', 0, 0, 'waits', '{}', 1.0)",
        (chat,),
    )
    conn.close()
    machines.use("target")
    assert archive_all() == 1
    machines.use("source")
    run_task("banana", 1)
    machines.stop()

    done = sync(str(source), str(target))

    assert "1 task row(s) added" in done.stdout, done.stderr
    assert task_ids(old) == [again]
    assert rows(history, access) == [("shares",), ("chat_owners",), ("write_requests",)]
    machines.use("source")
    assert persistence._delete_task(again) == 1
    machines.stop()
    assert sync(str(source), str(target)).returncode == 0
    assert task_ids(old) == [again]
    assert rows(history, access) == [("shares",), ("chat_owners",), ("write_requests",)]
    machines.use("target")
    history_archive.run()
    machines.stop()
    assert task_ids(old) == [] and again not in task_ids(history)
    assert rows(history, access) == []


def test_a_share_of_an_archived_task_stays_where_the_archive_knows_no_chats(
    machines: Machines,
) -> None:
    """A task the archive holds keeps its share also when the archive's rows name no chat."""
    source = machines.use("source")
    run_task("apple", 1)
    target = machines.use("target")
    conn = persistence._get_db()
    conn.execute("INSERT INTO deleted_tasks VALUES ('held', 1.0)")
    conn.execute("INSERT INTO shares VALUES ('task', 'held', 'bob@example.org', 'read', '', 1.0)")
    machines.stop()
    history, _, old, _ = files_of(target)
    conn = sqlite3.connect(old, isolation_level=None)
    conn.execute(
        "CREATE TABLE task_history (id TEXT PRIMARY KEY, timestamp REAL, task TEXT, machine TEXT)"
    )
    conn.execute("INSERT INTO task_history VALUES ('held', 2.0, 'started again since', '')")
    conn.close()

    done = sync(str(source), str(target))

    assert "1 task row(s) added" in done.stdout, done.stderr
    assert rows(history, "SELECT object_id FROM shares") == [("held",)]


def test_own_rows_only_refuses_a_copy_of_the_history_file_alone(machines: Machines) -> None:
    """A copy of the history file of a database of this release holds none of its events.

    Cut down, it would travel as a history whose tasks never said a
    word.  The script says what the copy lacks, and leaves it and the
    database as they are.
    """
    database = machines.use("home")
    run_task("mine", 2)
    machines.stop()
    copy = database.with_name("history.db.outgoing")
    conn = sqlite3.connect(database, isolation_level=None)
    conn.execute("VACUUM INTO ?", (str(copy),))
    conn.close()
    database.with_name(sync_db.OWN_ROWS_FILE).write_text(SEVERAL)
    before = folder(database)

    done = sync("--own-rows-only", str(database), str(copy))

    assert (done.returncode, done.stdout) == (1, "")
    assert f"{copy} holds no 'events' table" in done.stderr and done.stderr.count("\n") == 1
    assert folder(database) == before
