#!/usr/bin/env python3
# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Summarise the synced content of a ``history.db`` in one line.

A deploy that has to replace a machine's task database wholesale must
know that the rows it brought back from that machine are still all it
has.  Counting tasks is not enough: a task that ran there can gain
events, gain steps and finish without the number of tasks changing at
all, and the replacement would then put an older copy of it in place.

So both sides are compared on everything that a sync moves: the number
of tasks, the work they have done, the number of their events and the
newest one -- and then, because a task can also be marked a favourite, cost
more or simply finish without any of those counts moving, a digest of the
task rows themselves.  It is printed as a single line so that a shell can
compare two of them with ``=``:

    <tasks> <steps> <tokens> <events> <newest_rowid> <newest_timestamp> <digest>

The events are covered by their count and their newest row alone: an
event is written once and never edited, so a change to that table always
shows up in one of the two.  The newest row is the one with the highest
rowid (``events.id`` is an ``AUTOINCREMENT`` key, so a new row always
gets a higher one), which SQLite reads off the index on ``task_id`` with
the count; a maximum over ``seq`` or ``timestamp`` would scan every event,
and on a database with millions of them that took longer than the sync
itself.

Only the events of the tasks the database has a row for are counted, which
are the ones a sync moves and a snapshot holds
(``scripts/sync-task-db.sh``).  The others are there on any day: what a
task wrote after the daily pass moved it to the archive, and what a
deleted task leaves until its events are purged.  Counted, they gave a
database and its own snapshot two different lines.

The events are read from where the database keeps them: the file itself
(a database of an earlier release, a snapshot), or the events file beside
it (``events.db`` beside ``history.db``) once the web app has split the
database in two.  The same rows give the same line either way, so a
snapshot compares with the database it was taken from.  Only that pair is
summarised, not the archive beside it (``history.old.db``): a chat the web
app has moved there or brought back since changes the line, and reads as
the change it is.

The line describes one moment of a database in use.  For one of two files
that takes the write lock of both for the instant the read begins (see
:func:`writers_held_off`); a database the caller may only read cannot be
locked, and is summarised as any reader sees it.

Usage:
    python3 db_fingerprint.py DATABASE

Nothing is printed and the exit status is 1 when the database cannot be
read or lacks a table or column read here (a history file whose events
file is missing has no ``events``), so that a caller cannot mistake "I
could not look" for "nothing changed".  It is stdlib-only and
self-contained so that it can be piped straight into a remote ``python3``
over ssh.
"""

from __future__ import annotations

import hashlib
import itertools
import os
import sqlite3
import stat
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

# The column names are bare on purpose: SQLite reads a double-quoted name
# that matches no column as a string, and a missing column would then be
# summarised instead of refused.
TASK_QUERY = "SELECT count(*), COALESCE(SUM(steps), 0), COALESCE(SUM(tokens), 0) FROM task_history"
# The events of the tasks that have a row, counted with their newest rowid in
# one pass over the index on task_id (a seek per task); the timestamp is then
# read from that one row.  No such event leaves the rowid NULL, which matches
# no row: a zero there would name the event that has that rowid.
EVENT_QUERY = (
    "WITH kept(number, newest) AS ("
    "SELECT count(*), MAX(rowid) FROM events"
    " WHERE task_id IN (SELECT id FROM task_history))"
    " SELECT number, COALESCE(newest, 0),"
    " COALESCE((SELECT timestamp FROM events WHERE rowid = newest), 0) FROM kept"
)
# Ordered by the primary key, so that the digest describes what the rows say
# and not the order sqlite happens to return them in.
DIGEST_QUERY = "SELECT * FROM task_history ORDER BY id"
DIGEST_LENGTH = 16
# The write locks of a database of two files: how long they are waited for, in
# seconds; how many tries are made in a row, because a writer that begins its
# next transaction as soon as it has ended one leaves them free for a few
# microseconds; and the pause after such a run, the first one and the longest
# (each is twice the one before).
LOCK_WAIT_S = 60.0
LOCK_TRIES = 100
LOCK_PAUSE_S = 0.001
LOCK_PAUSE_MAX_S = 0.05


def _opened(uri: str, **options: Any) -> sqlite3.Connection:
    """Connect by the ``file:`` URI *uri* and read the database, which opens its files."""
    connection: sqlite3.Connection = sqlite3.connect(uri, uri=True, **options)
    try:
        connection.execute("PRAGMA schema_version").fetchone()
    except sqlite3.Error:
        connection.close()
        raise
    return connection


def _lacks_its_wal(path: str) -> bool:
    """Tell whether *path* is a WAL database with no ``-wal`` file and no journal to roll back."""
    path = os.path.realpath(path)  # SQLite keeps both beside the file a link leads to
    try:
        with open(path, "rb") as file:
            header = file.read(20)
    except OSError:
        return False
    return header[18:] == b"\x02\x02" and not (
        os.path.lexists(path + "-wal") or os.path.lexists(path + "-journal")
    )


def _connect_read_only(path: str, **options: Any) -> sqlite3.Connection:
    """Open the database file *path* read-only and read it, which opens its WAL.

    SQLite reads a WAL database through its ``-wal`` file, and a read-only
    connection creates an empty one where there is none: the last program
    to close the database deleted it.  The SQLite of the ``python3`` a Mac
    comes with does not, and cannot open such a database ("unable to open
    database file"), which says nothing about the database.  There a
    connection that may write reads once, which has SQLite create the file,
    and is closed once the read-only one is open beside it.  It runs
    nothing else and is not the last to close, so it folds no ``-wal`` in
    and deletes none; and it is opened only where there is no ``-wal``
    whose rows it could move and no journal it could roll back.  Same
    helper as in ``legacy_task_db.py``, ``running_tasks.py`` and
    ``scripts/sync-task-db.sh``: each is piped alone into a remote
    ``python3 -`` and can import none of the others.

    Args:
        path: The database file.
        **options: For :func:`sqlite3.connect`.

    Raises:
        sqlite3.DatabaseError: The file is no database, or a damaged one.
        sqlite3.OperationalError: It cannot be opened or read now (it is
            locked, say).
    """
    uri = Path(path).absolute().as_uri()
    try:
        return _opened(uri + "?mode=ro", **options)
    except sqlite3.OperationalError:
        if not _lacks_its_wal(path):
            raise
    # Only with a SQLite whose read-only connection creates no ``-wal`` (a Mac's own
    # python3); test_db_helper_scripts.py runs this file under it.
    creator = _opened(uri + "?mode=rw", **options)  # pragma: no cover
    try:  # pragma: no cover
        return _opened(uri + "?mode=ro", **options)
    finally:  # pragma: no cover
        creator.close()


def _attach_read_only(con: sqlite3.Connection, path: str, schema: str) -> None:
    """Attach the database file *path* to *con* as *schema*, read-only.

    An ``ATTACH`` opens and reads the file it names, so it fails where a
    read-only connection does (:func:`_connect_read_only`) and is helped
    the same way: the file is attached beside a connection that may write
    and has read once, which is closed once the file is attached.

    Args:
        con: The connection to attach the file to.
        path: The database file.
        schema: The name *con* is to know it by.

    Raises:
        sqlite3.DatabaseError: The file is no database, or a damaged one.
        sqlite3.OperationalError: It cannot be opened or read now.
    """
    uri = Path(path).absolute().as_uri()
    attach = f"ATTACH DATABASE ? AS {schema}"
    try:
        con.execute(attach, (uri + "?mode=ro",))
        return
    except sqlite3.OperationalError:
        if not _lacks_its_wal(path):
            raise
    creator = _opened(uri + "?mode=rw")  # pragma: no cover — as in _connect_read_only
    try:  # pragma: no cover
        con.execute(attach, (uri + "?mode=ro",))
    finally:  # pragma: no cover
        creator.close()


def _is_file(path: str) -> bool:
    """Tell whether *path* is a regular file; a name that nothing has is none.

    Raises:
        sqlite3.OperationalError: Something has the name and it cannot be
            looked at (a link that leads nowhere, a directory that may not
            be entered), so that what it holds is not known.
    """
    try:
        return stat.S_ISREG(os.stat(path).st_mode)
    except OSError as error:
        if isinstance(error, (FileNotFoundError, NotADirectoryError)) and not os.path.islink(path):
            return False
        raise sqlite3.OperationalError(f"cannot read {path}: {error.strerror}") from error


def events_file(history: str) -> str:
    """Return the events file of the history file *history*, which need not exist.

    Named as the web app names it (``kiss.agents.sorcar.db_files.events_db_path``):
    ``events`` in place of a leading ``history`` (``history.db`` has
    ``events.db``), ``.events`` after any other name (``sorcar.db.events``),
    in the directory of the file itself when *history* is a symbolic link.
    """
    path = Path(os.path.realpath(history)) if os.path.islink(history) else Path(history)
    if path.name.startswith("history"):
        return str(path.with_name("events" + path.name[len("history") :]))
    return str(path.with_name(path.name + ".events"))


def attach_events(con: sqlite3.Connection, history: str) -> Path | None:
    """Attach the events file of a database split in two, so that ``events`` names its table.

    Nothing is attached to a database in one file, which holds the table
    itself (an events file beside it belongs to another database), and
    nothing where there is no events file: ``events`` then names no table.

    Args:
        con: Read-only connection to the history file, opened by URI and
            not in a transaction; the events file is attached read-only.
        history: Path of the history file.

    Returns:
        The absolute path of the events file attached, ``None`` when none was.

    Raises:
        sqlite3.Error: The events file is there and cannot be looked at,
            opened or read; the message names it.
    """
    if con.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'events'"
    ).fetchone():
        return None
    beside = Path(events_file(history)).absolute()
    # Only a regular file: SQLite would wait on a named pipe, as on one given as the database.
    if not _is_file(str(beside)):
        return None
    try:
        _attach_read_only(con, str(beside), "evdb")
    except sqlite3.Error as error:
        raise type(error)(f"{beside}: {error}") from error
    return beside


@contextmanager
def writers_held_off(history: Path, events: Path | None) -> Iterator[None]:
    """Hold the write lock of both files of a database while the block runs.

    A writer commits a transaction that spans the two files to one file
    after the other, and a reader whose snapshots are taken in between sees
    the task rows as they are after the transaction beside the events as
    they were before it.  The writer holds the write lock of both files
    until both commits are made, so while this process holds the two locks
    no writer is at that point: the snapshots a reader takes inside the
    block are of one moment.

    The locks are taken together or not at all (``BEGIN IMMEDIATE`` on a
    connection to each file, without a busy timeout, tried again until both
    succeed), so that no writer is kept waiting for one file by a process
    that itself waits for the other, and they are held for the block only.
    Nothing is locked for a database in one file, whose single snapshot is
    of one moment anyway, nor for files this user may only read: SQLite
    begins a read transaction on those.  A file that may be written while
    the index of its write-ahead log (``-shm``) may only be read, as one
    left by a reader that could not write the file, is read without its
    lock held: SQLite refuses that lock.

    Args:
        history: Absolute path of the history file.
        events: Absolute path of its events file, ``None`` for a database
            in one file.

    Raises:
        sqlite3.OperationalError: If a writer held one of the locks for the
            whole of ``LOCK_WAIT_S``, or the files cannot be opened.
    """
    if events is None:
        yield
        return
    locks: list[sqlite3.Connection] = []
    try:
        for file in (history, events):
            uri = f"{file.as_uri()}?mode=rw"
            locks.append(sqlite3.connect(uri, uri=True, timeout=0, isolation_level=None))
        deadline = time.monotonic() + LOCK_WAIT_S
        pause = LOCK_PAUSE_S
        for tries in itertools.count(1):
            try:
                for lock in locks:
                    try:
                        lock.execute("BEGIN IMMEDIATE")
                    except sqlite3.OperationalError as exc:
                        # The index of the file's log (-shm) may only be read: no lock to have.
                        if "readonly" not in str(exc):
                            raise
                break
            except sqlite3.OperationalError as exc:
                for lock in locks:
                    lock.rollback()
                if "locked" not in str(exc):
                    raise
                if tries % LOCK_TRIES:
                    time.sleep(0)  # a writer on another thread of this process gets to run
                else:
                    time.sleep(min(pause, max(deadline - time.monotonic(), 0.0)))
                    pause = min(2 * pause, LOCK_PAUSE_MAX_S)
                if time.monotonic() >= deadline:
                    raise
        yield
    finally:
        for lock in locks:
            lock.close()


def task_digest(con: sqlite3.Connection) -> str:
    """Return a digest of every task row, whatever the columns are.

    Args:
        con: Open connection to the database to read.

    Returns:
        A short hexadecimal digest that changes when any task row does.
    """
    digest = hashlib.sha256()
    for row in con.execute(DIGEST_QUERY):
        digest.update(repr(row).encode("utf-8", "surrogatepass"))
        digest.update(b"\n")
    return digest.hexdigest()[:DIGEST_LENGTH]


def fingerprint(database: str) -> str:
    """Return the one-line summary of a database's synced content.

    Args:
        database: Path of the ``history.db`` to summarise.

    Returns:
        The seven fields separated by spaces.

    Raises:
        sqlite3.Error: If the database cannot be read, is no regular
            file, or lacks a table or column read here.
    """
    path = Path(os.path.expanduser(database)).absolute()
    # SQLite opens a named pipe like a file, and waits for a writer that never comes.
    if not _is_file(str(path)) and os.path.lexists(path):
        raise sqlite3.OperationalError("not a regular file")
    con = _connect_read_only(str(path), timeout=60.0)
    try:
        beside = attach_events(con, str(path))
        # One read transaction, so that the three answers are of one moment: the
        # app commits between two statements that each take a snapshot of their own.
        con.execute("BEGIN")
        # A statement takes its snapshot of every file it names before it reads
        # any: without this one the events file would be read as it is once the
        # tasks have been summed, not as it is now.
        with writers_held_off(path, beside):
            con.execute("SELECT 1 FROM task_history, events LIMIT 0").fetchall()
        tasks = con.execute(TASK_QUERY).fetchone()
        events = con.execute(EVENT_QUERY).fetchone()
        digest = task_digest(con)
    finally:
        con.close()
    return " ".join(str(value) for value in (*tasks, *events, digest))


def main(argv: list[str] | None = None) -> int:
    """Print a database's fingerprint from the command line.

    Args:
        argv: Arguments ``[database]``; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit status: 0 on success, 1 when the database cannot be
        read, 2 on a usage error.
    """
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1:
        print("usage: db_fingerprint.py DATABASE", file=sys.stderr)
        return 2
    try:
        print(fingerprint(args[0]))
    except sqlite3.Error as exc:
        print(f"db_fingerprint: {args[0]}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
