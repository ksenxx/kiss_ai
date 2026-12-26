# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The tests' reset of the history database's connections, and their view of its event queue.

No product code closes the database for the whole process, so this
reset lives with the tests that need it: they redirect
``persistence._DB_PATH`` to a private database and must not keep a
connection, the event writer or a cache of the previous one.  None
counts one task's queued events either (:func:`queued_events`).  A test
that gives itself a KISS home takes the database with it
(:func:`use_home`).
"""

from __future__ import annotations

import sqlite3
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.sorcar import persistence
from kiss.core.locked import locked_call


def use_home(monkeypatch: pytest.MonkeyPatch, home: Path) -> None:
    """Make *home* the KISS home of the running test, its history database included.

    ``KISS_HOME`` alone moves what is looked up under the home on every
    call (the cron directory, the config).  The history database is
    opened at ``persistence._DB_PATH``, which was fixed when the module
    was imported, so a test of something that keeps rows in it (the cron
    jobs, in the ``cron`` table) points that at the home's ``history.db``
    as well: each thread's next ``_get_db()`` reconnects.  A daemon or a
    ``kiss-cron`` the test starts with that ``KISS_HOME`` opens the same
    file.  Both are undone with the test.

    Args:
        monkeypatch: The test's ``monkeypatch`` fixture.
        home: The directory to use as ``$KISS_HOME``; created when missing
            (the database is opened in it).
    """
    home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("KISS_HOME", str(home))
    monkeypatch.setattr(persistence, "_DB_PATH", home / "history.db")


def close_db() -> None:
    """Close the calling thread's connection and invalidate cached handles.

    The event writer is drained and stopped first.  The current thread's
    connection, and those of threads that have already exited, are
    closed eagerly.  Bumping the generation counter invalidates every
    live thread's cached connection *lazily*: each is detected as stale
    on that thread's next ``_get_db()`` call and replaced (and closed)
    there.  A dead thread never makes that call, and its handle would
    otherwise keep the database file open (and, on Windows, undeletable)
    until some thread opens a new connection.
    """
    persistence._stop_event_writer()
    persistence._close_thread_db()
    locked_call(persistence._init_tables_lock, _retire_other_threads_conns)


# Workers a test left running past their bounded join, each with the check
# that its run still holds it registered but unstarted, and the retirements
# (a home's restore and removal) deferred until they have ended: the history
# database path is process-wide, so it is not redirected, closed or removed
# under one of them.
_leftover_workers: list[tuple[threading.Thread, Callable[[], bool] | None]] = []
_deferred_retirements: list[Callable[[], None]] = []


def _still_running(thread: threading.Thread, pending_start: Callable[[], bool] | None) -> bool:
    # The pending start is read first: a start that completes between the
    # two reads is then seen by ``is_alive``.
    return (pending_start is not None and pending_start()) or thread.is_alive()


def keep_leftover_worker(
    thread: threading.Thread, pending_start: Callable[[], bool] | None = None,
) -> None:
    """Remember *thread*, which outlived its join, until it has ended.

    Args:
        thread: The worker.
        pending_start: For a worker its run registered but has not started:
            ``True`` while the run still holds it unstarted (it may start
            yet), ``False`` once the start happened or the run dropped it.
    """
    _leftover_workers.append((thread, pending_start))


def retire_when_drained(retire: Callable[[], None]) -> None:
    """Run *retire* now, or once every leftover worker has ended.

    The deferred call is made by :func:`drain_leftover_workers`.
    """
    if any(_still_running(*entry) for entry in _leftover_workers):
        _deferred_retirements.append(retire)
    else:
        retire()


def drain_leftover_workers(timeout: float) -> None:
    """Wait up to *timeout* seconds for the leftover workers, then run the deferred retirements.

    Each retirement runs once, the latest first.

    Raises:
        AssertionError: A leftover worker is still running; nothing is retired.
    """
    deadline = time.monotonic() + timeout
    while running := [t for t, pending in _leftover_workers if _still_running(t, pending)]:
        if time.monotonic() >= deadline:
            raise AssertionError(
                f"{len(running)} task thread(s) of an earlier test are still alive; "
                "this process's history.db cannot be isolated"
            )
        time.sleep(0.02)
    _leftover_workers.clear()
    while _deferred_retirements:
        _deferred_retirements.pop()()


@pytest.fixture(autouse=True)
def _reset_persistence_connection_cache() -> None:
    """Reset the persistence layer's cached sqlite connections before each test.

    The conftests of the suites that exercise the real database import
    this fixture, which makes it autouse in their directories.  A test
    that runs after another suite swapped or deleted the file at
    ``persistence._DB_PATH`` would otherwise read through a stale cached
    connection (or a still-running event writer of the old file) and
    fail by test order, e.g. ``no such table: task_history``.
    :func:`close_db` makes the next ``_get_db()`` reconnect against the
    current ``persistence._DB_PATH`` and re-create the schema.  A worker an
    earlier test left running is waited for first (and its home retired):
    one that does not end stops the session, as no later test of this
    process could have a database of its own.
    """
    try:
        drain_leftover_workers(30.0)
    except AssertionError as exc:
        pytest.exit(str(exc), returncode=1)
    close_db()


def redirect_db(kiss_dir: Path) -> tuple[Any, ...]:
    """Point persistence at a private ``history.db`` in *kiss_dir*; undo with :func:`restore_db`.

    The process's task-owner liveness marker is set aside too: the first
    ``_add_task`` in the private home mints its own marker there, and
    without this it would close and delete the previous home's marker,
    which that home's rows still name as alive.

    Args:
        kiss_dir: The private KISS directory; created when missing.

    Returns:
        The saved state to pass to :func:`restore_db`.

    Raises:
        AssertionError: A worker an earlier test left running has not
            ended (:func:`drain_leftover_workers`).
    """
    drain_leftover_workers(30.0)
    saved = (persistence._DB_PATH, persistence._KISS_DIR, persistence._owner_state)
    kiss_dir.mkdir(parents=True, exist_ok=True)
    close_db()
    persistence._KISS_DIR = kiss_dir
    persistence._DB_PATH = kiss_dir / "history.db"
    persistence._owner_state = None
    return saved


def restore_db(saved: tuple[Any, ...]) -> None:
    """Undo :func:`redirect_db`: close the private marker and connections, restore the rest.

    Args:
        saved: What :func:`redirect_db` returned.
    """
    try:
        persistence._release_owner_marker()
        close_db()
    finally:
        (persistence._DB_PATH, persistence._KISS_DIR, persistence._owner_state) = saved


_LEGACY_SCHEMA = """
CREATE TABLE task_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp REAL NOT NULL,
    task TEXT NOT NULL,
    has_events INTEGER DEFAULT 0,
    result TEXT DEFAULT '',
    chat_id CHAR(32) DEFAULT '',
    extra TEXT DEFAULT ''
);
CREATE TABLE events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id INTEGER NOT NULL,
    seq INTEGER NOT NULL,
    event_json TEXT NOT NULL,
    timestamp REAL NOT NULL
);
"""


@contextmanager
def legacy_db(path: Path) -> Iterator[sqlite3.Connection]:
    """Create a pre-UUID history database at *path* and yield an autocommit connection to it.

    The old schema has an INTEGER ``task_history.id`` and the per-row
    metadata in a JSON ``extra`` column; the connection is closed on exit.

    Args:
        path: Where to create the database file.
    """
    with closing(sqlite3.connect(str(path), isolation_level=None)) as conn:
        conn.executescript(_LEGACY_SCHEMA)
        yield conn


def task_result(task_id: str) -> str:
    """Return the ``result`` column of the ``task_history`` row *task_id*.

    Args:
        task_id: The row's id; the row must exist.
    """
    row = persistence._get_db().execute(
        "SELECT result FROM task_history WHERE id = ?", (task_id,),
    ).fetchone()
    assert row is not None
    return str(row["result"])


def event_count(task_id: str) -> int:
    """Return how many events of *task_id* are persisted in the ``events`` table.

    Args:
        task_id: The ``task_history`` row id the events belong to.
    """
    row = persistence._get_db().execute(
        "SELECT COUNT(*) AS n FROM events WHERE task_id = ?", (task_id,),
    ).fetchone()
    return int(row["n"])


def queued_events(task_id: str) -> int:
    """Return how many events of *task_id* the event writer has not taken off its queue yet.

    Args:
        task_id: The ``task_history`` row id the events were queued for.
    """
    # A snapshot in one C call: the writer pops while this counts.
    return sum(1 for item in list(persistence._event_deque) if item[0] == task_id)


def _retire_other_threads_conns() -> None:
    """Bump the generation and close dead threads' connections (``_init_tables_lock`` held)."""
    persistence._bump_db_generation()
    persistence._prune_dead_thread_conns()
