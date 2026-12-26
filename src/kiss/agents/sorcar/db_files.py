# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The files a task database is made of, and how a connection joins them.

A task database is two SQLite files that are always opened together:

* the *history* file (``history.db``): the ``task_history`` rows and
  every other table, except
* the *events* file (``events.db``): the tables of :data:`EVENT_TABLES`,
  the transcript of each task and what is recorded with its rows in one
  transaction.

A connection opens the history file and attaches the events file under
the schema name :data:`EVENTS_SCHEMA` (:func:`attach_events_db`).  The
history file holds no table of :data:`EVENT_TABLES`, so SQL that names
``events`` without a schema finds the attached one: a statement written
for the single file of earlier releases runs unchanged.  Only DDL must
name the schema (:func:`events_schema`): ``CREATE TABLE`` and ``CREATE
INDEX`` without one work on the history file.

A history file that holds an ``events`` table of its own keeps the
events (:func:`keeps_events`): no events file is attached to it, its
table is the one every statement finds, and :func:`events_schema`
says ``main``.  That is a database of an earlier release until its
events are moved out (:mod:`kiss.agents.sorcar.events_split`), and for
good a history that holds :data:`SINGLE_FILE_MARKER_TABLE`
(:func:`stays_single_file`), whose events are moved back in.

A history file whose events are in the events file carries an index
named ``events`` (:data:`TRIPWIRE_DDL`).  An earlier release, which
knows one file only, creates its ``events`` table when it opens a
database; in a history file that would hide the events file from
every statement, of that release and of this one.  SQLite refuses to
create a table under the name of an index, so such a release fails to
open the database instead, and an index hides no table.

Each pair has an *archive* pair beside it (:func:`archive_db_path`,
``history.old.db`` and ``events.old.db``) with the same tables: the
chats nobody used for a while (:mod:`kiss.agents.sorcar.history_archive`).
"""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Any

EVENTS_SCHEMA = "evdb"
"""The schema name the events file is attached under."""

EVENT_TABLES: tuple[str, ...] = ("events", "replayed_journals", "stub_transcripts")
"""The tables of the events file.

``events`` and the two tables written in the transaction of its rows:
the marker of a replayed journal snapshot and the seqs of a stub
transcript.  A commit over two files is atomic in each file but not
across them, so what must land with the events lives with them.
"""

SINGLE_FILE_MARKER_TABLE = "vault_meta"
"""A history file that holds this table stays one file and has no archive.

The table is made by the history vault of the private package
(``singularity.multiuser.history_vault``), which seals the rows of a
user away and then zeroes what the deleted rows left in the pages and
the write-ahead log of ``history.db``.  It knows that one file: rows
in an events file or an archive would stay readable there.
"""

TRIPWIRE_DDL = "CREATE INDEX IF NOT EXISTS {schema}.events ON task_history(id) WHERE id IS NULL"
"""The index that keeps an earlier release from creating ``events`` in a history file.

It indexes no row (no ``id`` is NULL).  See the module docstring.
"""

_HISTORY_STEM = "history"
_EVENTS_STEM = "events"


def _history_file(history_path: str | os.PathLike[str]) -> Path:
    """Return the file *history_path* leads to: itself, or the target of a symbolic link.

    The other files of a database are beside the history file itself,
    so that every name the history file is opened by finds the same
    ones, as SQLite finds the same write-ahead log.
    """
    path = Path(history_path)
    return Path(os.path.realpath(path)) if path.is_symlink() else path


def events_name(history_name: str) -> str:
    """Return the name of the events file of a history file named *history_name*.

    By the name alone, whatever lies under it (:func:`events_db_path`
    reads a symbolic link first).
    """
    if history_name.startswith(_HISTORY_STEM):
        return _EVENTS_STEM + history_name[len(_HISTORY_STEM):]
    return history_name + ".events"


def events_db_path(history_path: str | os.PathLike[str]) -> str:
    """Return the events file that belongs to the history file *history_path*.

    ``history.db`` has ``events.db`` beside it, and a name that starts
    with ``history`` keeps what follows (``history.old.db`` has
    ``events.old.db``, ``history.db.incoming`` has
    ``events.db.incoming``).  Any other name gets ``.events`` appended.

    Args:
        history_path: Path of a history file; it need not exist.  A
            symbolic link stands for the file it leads to.

    Returns:
        The path of its events file, in the same directory.
    """
    path = _history_file(history_path)
    return str(path.with_name(events_name(path.name)))


def archive_db_path(history_path: str | os.PathLike[str]) -> str:
    """Return the history file of the archive of the database at *history_path*.

    ``history.db`` is archived into ``history.old.db``; a name without
    the ``.db`` suffix gets ``.old`` appended.  The archive's events
    file is :func:`events_db_path` of the result (``events.old.db``).

    Args:
        history_path: Path of a live history file; it need not exist.  A
            symbolic link stands for the file it leads to.

    Returns:
        The path of the archive's history file, in the same directory.
    """
    path = _history_file(history_path)
    if path.suffix == ".db":
        return str(path.with_suffix(".old.db"))
    return str(path.with_name(path.name + ".old"))


def main_db_path(conn: sqlite3.Connection) -> str:
    """Return the file *conn* has open as ``main`` (``""`` for a database in memory)."""
    for _seq, name, file in conn.execute("PRAGMA database_list").fetchall():
        if name == "main":
            return str(file or "")
    return ""  # pragma: no cover — every connection has a main database


def is_attached(conn: sqlite3.Connection, schema: str = EVENTS_SCHEMA) -> bool:
    """Whether *conn* has a database attached as *schema*."""
    return any(row[1] == schema for row in conn.execute("PRAGMA database_list").fetchall())


def attach_events_db(
    conn: sqlite3.Connection,
    history_path: str | os.PathLike[str] = "",
    *,
    read_only: bool = False,
) -> bool:
    """Attach the events file of *history_path* to *conn* as :data:`EVENTS_SCHEMA`.

    Does nothing when *conn* already has it, and nothing to a history
    file that keeps the events (:func:`keeps_events`).  The file is
    created when it does not exist, unless *read_only*.

    Args:
        conn: A connection whose ``main`` database is the history file.
        history_path: The history file; ``""`` takes the file *conn*
            has open as ``main``.  A database in memory gets an events
            database in memory.
        read_only: Attach the file read-only, and not at all when it
            does not exist (a database of an earlier release has
            none).  *conn* must have been opened with ``uri=True``.

    Returns:
        Whether *conn* now has the events file attached.
    """
    if is_attached(conn):
        return True
    if keeps_events(conn):
        return False
    history_path = str(history_path) or main_db_path(conn)
    if not history_path:
        conn.execute(f"ATTACH DATABASE ':memory:' AS {EVENTS_SCHEMA}")
        return True
    path = events_db_path(history_path)
    if not read_only:
        conn.execute(f"ATTACH DATABASE ? AS {EVENTS_SCHEMA}", (path,))
        return True
    if not os.path.exists(path):
        return False
    uri = Path(path).absolute().as_uri() + "?mode=ro"
    conn.execute(f"ATTACH DATABASE ? AS {EVENTS_SCHEMA}", (uri,))
    return True


def has_schema_table(conn: sqlite3.Connection, schema: str, table: str) -> bool:
    """Whether the database *conn* knows as *schema* holds a table named *table*."""
    row = conn.execute(
        f"SELECT 1 FROM {schema}.sqlite_master WHERE type = 'table' AND name = ?", (table,)
    ).fetchone()
    return row is not None


def keeps_events(conn: sqlite3.Connection, schema: str = "main") -> bool:
    """Whether the history file *conn* knows as *schema* holds the ``events`` table itself.

    A database of an earlier release whose events were not moved out
    yet, or a history that stays one file
    (:func:`stays_single_file`) and has its events back.
    """
    return has_schema_table(conn, schema, "events")


def stays_single_file(conn: sqlite3.Connection, schema: str = "main") -> bool:
    """Whether the history file *conn* knows as *schema* holds :data:`SINGLE_FILE_MARKER_TABLE`.

    Its events are not moved out and nothing of it is archived; what
    was, before the table was made, is brought back
    (``persistence._make_single_file``).
    """
    return has_schema_table(conn, schema, SINGLE_FILE_MARKER_TABLE)


def events_schema(conn: sqlite3.Connection) -> str:
    """Return the schema of *conn* that holds the tables of :data:`EVENT_TABLES`.

    :data:`EVENTS_SCHEMA` when the events file is attached and the
    history file holds no ``events`` table; ``main`` otherwise.  DDL
    for those tables and their indexes names this schema; every other
    statement names none.
    """
    if has_schema_table(conn, "main", "events") or not is_attached(conn):
        return "main"
    return EVENTS_SCHEMA


def connect(database: str | os.PathLike[str], **kwargs: Any) -> sqlite3.Connection:
    """``sqlite3.connect`` for a task database: the connection has the events file attached.

    For whatever opens a task database without ``persistence``: a
    script, a report, a test.  SQL that names ``events`` finds the
    table wherever the database keeps it.

    Args:
        database: The history file, or with ``uri=True`` a ``file:``
            URI of it.  A URI that says ``mode=ro`` gets the events
            file attached read-only, and none when there is none (a
            database of an earlier release); otherwise a missing
            events file is created.
        **kwargs: What ``sqlite3.connect`` takes besides the database.

    Returns:
        The connection; the caller closes it.

    Raises:
        sqlite3.OperationalError: When a file cannot be opened.
    """
    if not kwargs.get("uri") and os.path.islink(database):
        # By the file a link leads to: Windows' SQLite names the write-ahead
        # log after the name it is given, not the file (:func:`_history_file`).
        database = _history_file(database)
    conn: sqlite3.Connection = sqlite3.connect(database, **kwargs)
    try:
        read_only = bool(kwargs.get("uri")) and "mode=ro" in str(database)
        attach_events_db(conn, read_only=read_only)
    except BaseException:
        conn.close()
        raise
    return conn


def connect_read_only(
    history_path: str | os.PathLike[str], timeout: float = 30.0
) -> sqlite3.Connection:
    """Open the database at *history_path* read-only, with its events file attached.

    Args:
        history_path: The history file, which must exist.
        timeout: Seconds a statement waits for a lock.

    Returns:
        The connection; the caller closes it.

    Raises:
        sqlite3.OperationalError: When the history file cannot be opened.
    """
    uri = _history_file(history_path).absolute().as_uri() + "?mode=ro"
    return connect(uri, uri=True, timeout=timeout)
