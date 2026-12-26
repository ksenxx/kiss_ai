#!/usr/bin/env python3
# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Report the tasks of a ``history.db`` that are still running.

A deploy rebuilds the Python environment under the web app and restarts
it, and replacing the task database wholesale stops it outright.  Either
one kills a task that is running at that moment: the agent stops
mid-step and the steps it had left are gone.  This script is what lets a
deploy see that coming and refuse.

A task counts as running when it has no end time *and* its newest event
is younger than the window -- a heartbeat.  The end time alone says
nothing: a database accumulates thousands of rows with no end time,
left by tasks that were interrupted or crashed months ago, and refusing
to deploy because of those would mean never deploying again.

The events are read from where the database keeps them: the file itself
(a database of an earlier release, a snapshot, a delta), or the events
file beside it (``events.db`` beside ``history.db``) once the web app has
split the database in two.  The archive beside those (``history.old.db``)
is not read: a chat is moved there when nobody has used it for weeks, and
never with a task that is running.

Usage:
    python3 running_tasks.py DATABASE [WINDOW_SECONDS] [--unfinished]

The number of running tasks is printed on the first line, followed by
one ``<task_id> <seconds_since_last_event>`` line each.

``--unfinished`` answers a different question, the one the task-database
sync asks: which rows are not final yet?  A task's row is written when
the task starts, with ``"Agent Failed Abruptly"`` for a result, and
rewritten when the task ends -- or, for a task whose process died, by
the next start of the web app.  The sync only ever adds rows to the
receiving database, so a row copied before that rewrite would stay
unfinished there for good.  An unfinished task is one that still
carries that placeholder, or that is running by the heartbeat above
(a row written by a version without the placeholder); the age printed
after its id is that of its newest event, or of the row itself when it
has none.

A machine with no database, or whose ``history.db`` is not an SQLite file
at all, has no running task and prints ``0`` -- a first deploy has
nothing to lose.  A database that exists but cannot be *read* is a
different answer: it prints ``unknown`` and exits 1, because it might be
holding a running task and this script cannot tell.  Reading the answer
as "nothing is running" is how a deploy kills a task it was told to look
for.

One thing this does not see: a task waiting for an answer from the user
writes no events while it waits, so after WINDOW_SECONDS of waiting it
looks idle.  Raise the window when that matters.

It is stdlib-only and self-contained so that it can be piped straight
into a remote ``python3`` over ssh.
"""

from __future__ import annotations

import os
import queue
import sqlite3
import stat
import sys
import threading
import time
from pathlib import Path
from typing import Any

DEFAULT_WINDOW = 300.0
TASK_TABLE = "task_history"
EVENT_TABLE = "events"
# The schema name the events file of a database split in two is attached under.
EVENTS_SCHEMA = "evdb"
SQLITE_MAGIC = b"SQLite format 3\x00"
# The result the web app writes into a task's row when the task starts
# (``persistence._add_task``) and replaces when it ends.
UNFINISHED_RESULT = "Agent Failed Abruptly"
OPEN_TIMEOUT = 30.0
"""Seconds the opening of the database may take, as long as the connection waits for a lock."""


def _open_without_waiting(path: str, flags: int) -> int:
    """Opener for ``open``: a named pipe nobody writes to opens at once instead of never."""
    return os.open(path, flags | getattr(os, "O_NONBLOCK", 0))


def is_sqlite_file(path: str) -> bool | None:
    """Report whether a file starts with SQLite's format marker.

    Args:
        path: File to look at.

    Returns:
        True when the file could be a database; False when there is no
        such file, it is not a regular file (a directory, or a named pipe
        that an open for reading would wait on) or its header is not
        SQLite's -- none of those can be holding a running task, whatever
        else is wrong with it; None when the file is there but cannot be
        read, which says nothing about what it holds: why it cannot is
        said on stderr.
    """
    try:
        if not stat.S_ISREG(os.stat(path).st_mode):
            return False
        # What was opened is what is read: a pipe put at the path since the look
        # above opens at once, and is no more a database than one found there.
        with open(path, "rb", opener=_open_without_waiting) as handle:
            if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                return False
            return handle.read(len(SQLITE_MAGIC)) == SQLITE_MAGIC
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError as error:
        print(f"running_tasks: {path}: {error.strerror}", file=sys.stderr)
        return None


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
    helper as in ``legacy_task_db.py``, ``db_fingerprint.py`` and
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


def _connect_into(
    path: str,
    heartbeat: bool,
    opened: queue.Queue[tuple[sqlite3.Connection, str] | None],
    history_open: threading.Event,
) -> None:
    """Open the database at *path* read-only and put ``(connection, events table)`` on *opened*.

    The events table is looked for (:func:`_events_table`) only with
    *heartbeat*, and is ``""`` without it.  None is put when a file of the
    database cannot be opened or read, and SQLite's reason is said on stderr.
    *history_open* is set once the history file is open: what is still
    being opened after that is its events file.
    """
    try:
        con = _connect_read_only(path, timeout=OPEN_TIMEOUT, check_same_thread=False)
    except sqlite3.Error as error:
        print(f"running_tasks: {path}: {error}", file=sys.stderr)
        opened.put(None)
        return
    history_open.set()
    try:
        opened.put((con, _events_table(con, path) if heartbeat else ""))
    except sqlite3.Error as error:
        con.close()
        print(f"running_tasks: {path}: {error}", file=sys.stderr)
        opened.put(None)


def _connect_in_time(path: str, heartbeat: bool) -> tuple[sqlite3.Connection, str] | None:
    """Open the database at *path* read-only; None when it cannot be opened.

    SQLite opens a file by its name again, after :func:`is_sqlite_file`
    looked at it, and the open of a named pipe put there meanwhile waits
    for a writer that never comes.  So the files are opened on a thread of
    their own, the history file and with *heartbeat* the events file
    beside it, and that thread is given up on once one of them is no
    longer a database, or after :data:`OPEN_TIMEOUT` seconds: the answer
    is then that nobody can tell, said on stderr, and a thread waiting on
    a pipe ends with the process.

    Returns:
        The connection and the name of the events table, as
        :func:`_connect_into` puts them.
    """
    files = [path]
    beside = events_file(path)
    if heartbeat and is_sqlite_file(beside):
        files.append(beside)
    opened: queue.Queue[tuple[sqlite3.Connection, str] | None] = queue.Queue()
    history_open = threading.Event()
    threading.Thread(
        target=_connect_into, args=(path, heartbeat, opened, history_open), daemon=True
    ).start()
    deadline = time.monotonic() + OPEN_TIMEOUT
    while time.monotonic() < deadline:
        try:
            return opened.get(timeout=0.05)
        except queue.Empty:
            gone = [file for file in files if not is_sqlite_file(file)]
            if gone:
                print(f"running_tasks: {gone[0]}: no longer a database", file=sys.stderr)
                return None
    waited_on = beside if history_open.is_set() else path
    print(f"running_tasks: {waited_on}: not opened in {OPEN_TIMEOUT:g} seconds", file=sys.stderr)
    return None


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


def _events_table(con: sqlite3.Connection, path: str) -> str:
    """Return the name *con* knows the ``events`` table of the database at *path* by.

    A database in one file holds the table itself; an events file found
    beside such a file belongs to another database and is not looked at.
    A database split in two has the table in its events file, which is
    attached here, read-only like *con*.

    Args:
        con: Read-only connection to the history file, opened by URI.
        path: Path of the history file.

    Returns:
        The table's name with its schema; empty when there are no events to
        go by: no events file, a file that is no database by its header
        (:func:`is_sqlite_file`), or a database without the table.

    Raises:
        sqlite3.Error: If the events file may be a database but cannot be
            read: it may hold the heartbeat of a running task.
    """
    holds = "SELECT 1 FROM {}.sqlite_master WHERE type = 'table' AND name = ?"
    if con.execute(holds.format("main"), (EVENT_TABLE,)).fetchone():
        return f"main.{EVENT_TABLE}"
    beside = events_file(path)
    if is_sqlite_file(beside) is False:
        return ""
    try:
        _attach_read_only(con, beside, EVENTS_SCHEMA)
    except sqlite3.Error as error:
        raise type(error)(f"{beside}: {error}") from error
    held = con.execute(holds.format(EVENTS_SCHEMA), (EVENT_TABLE,)).fetchone()
    return f"{EVENTS_SCHEMA}.{EVENT_TABLE}" if held else ""


def running_tasks(
    database: str, window: float = DEFAULT_WINDOW, now: float | None = None
) -> list[tuple[str, float]] | None:
    """List the tasks of a database that look like they are running.

    Args:
        database: Path of the ``history.db`` to inspect.
        window: How recent a task's newest event has to be, in seconds,
            for the task to count as running.
        now: Present time as an epoch timestamp; defaults to
            :func:`time.time`.

    Returns:
        One ``(task_id, seconds_since_its_newest_event)`` pair per
        running task, the freshest first; empty when nothing is running,
        which includes there being no database and there being a file
        that is not one.  None when the question could not be answered --
        a database that exists but cannot be read may well be holding a
        running task.
    """
    return _query(database, window, now, unfinished=False)


def unfinished_tasks(
    database: str, window: float = DEFAULT_WINDOW, now: float | None = None
) -> list[tuple[str, float]] | None:
    """List the tasks of a database whose rows are not final yet.

    A task's row still carrying the result the web app writes at its
    start (:data:`UNFINISHED_RESULT`) will be rewritten -- when the task
    ends, or by the next start of the web app for a task whose process
    died -- and so must not be copied anywhere before that; a task that
    is running by the heartbeat of :func:`running_tasks` counts too.

    Args:
        database: Path of the ``history.db`` to inspect.
        window: How recent a task's newest event has to be, in seconds,
            for a task without the placeholder to count as running.
        now: Present time as an epoch timestamp; defaults to
            :func:`time.time`.

    Returns:
        One ``(task_id, age_in_seconds)`` pair per unfinished task, the
        freshest first -- the age of its newest event, or of the row
        itself when it has none; empty when every row is final, which
        includes there being no database.  None when the database exists
        but cannot be read.
    """
    return _query(database, window, now, unfinished=True)


def _query(
    database: str, window: float, now: float | None, unfinished: bool
) -> list[tuple[str, float]] | None:
    """Run the running-task query, widened to placeholder rows when asked.

    The query is built from what the database has: a database without
    the ``events`` table (:func:`_events_table`), or without the
    ``end_ts``, ``result`` or ``timestamp`` columns, cannot hold a task
    that is running or unfinished in a way anyone could tell, so the
    answer is that none is -- only a database that cannot be read
    answers None.
    """
    path = os.path.expanduser(database)
    header = is_sqlite_file(path)
    if header is None:
        return None
    if not header:
        return []
    moment = time.time() if now is None else now
    opened = _connect_in_time(path, heartbeat=window > 0)
    if opened is None:
        return None
    con, events = opened
    try:
        tables = {
            str(row[0])
            for row in con.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        }
        if TASK_TABLE not in tables:
            return []
        columns = {str(row[1]) for row in con.execute(f'PRAGMA table_info("{TASK_TABLE}")')}
        if "id" not in columns:
            return []
        started = 't."timestamp"' if "timestamp" in columns else "NULL"
        ended = 'COALESCE(t."end_ts", 0) <= 0' if "end_ts" in columns else "1"
        # Only these rows can be reported, so only their events are joined:
        # joined with every event, the query read the trajectory of every
        # task ever run and was not done after five minutes on a 15 GB
        # history.
        candidates = [ended]
        tests: list[str] = []
        params: dict[str, object] = {}
        if unfinished and "result" in columns:
            candidates.append('t."result" = :placeholder')
            tests.append('t."result" = :placeholder')
            params["placeholder"] = UNFINISHED_RESULT
        if events:
            # The maximum, not the last event stored: a journal replayed
            # late stores older events behind fresher ones.
            tests.append(f'({ended} AND MAX(e."timestamp") > :cutoff)')
            params["cutoff"] = moment - window
            newest = f'COALESCE(MAX(e."timestamp"), {started})'
            source = f'{TASK_TABLE} t LEFT JOIN {events} e ON e."task_id" = t."id"'
        else:
            newest = started
            source = f"{TASK_TABLE} t"
        if not tests:
            return []
        rows = con.execute(
            f'SELECT t."id", {newest} FROM {source} WHERE {" OR ".join(candidates)}'
            f' GROUP BY t."id" HAVING {" OR ".join(tests)}',
            params,
        ).fetchall()
    except sqlite3.Error:
        return None
    finally:
        con.close()
    return sorted(
        ((str(task_id), moment - float(last or 0.0)) for task_id, last in rows),
        key=lambda pair: pair[1],
    )


def main(argv: list[str] | None = None) -> int:
    """Print the running (or, with ``--unfinished``, the unfinished) tasks.

    Args:
        argv: Arguments ``[database, window_seconds, --unfinished]``, the
            last two optional; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit status: 0 on success, 1 when the database could not
        be read, 2 on a usage error.
    """
    args = list(sys.argv[1:] if argv is None else argv)
    unfinished = "--unfinished" in args
    args = [arg for arg in args if arg != "--unfinished"]
    if not args or len(args) > 2:
        print(
            "usage: running_tasks.py DATABASE [WINDOW_SECONDS] [--unfinished]",
            file=sys.stderr,
        )
        return 2
    try:
        window = float(args[1]) if len(args) > 1 else DEFAULT_WINDOW
    except ValueError:
        print(f"running_tasks: not a number of seconds: {args[1]}", file=sys.stderr)
        return 2
    query = unfinished_tasks if unfinished else running_tasks
    tasks = query(args[0], window)
    if tasks is None:
        print("unknown")
        print(f"running_tasks: cannot read {args[0]}", file=sys.stderr)
        return 1
    print(len(tasks))
    for task_id, age in tasks:
        print(f"{task_id} {age:.0f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
