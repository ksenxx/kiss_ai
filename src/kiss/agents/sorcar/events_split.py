# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Move the events of a single-file task database into its events file.

Before the events had a file of their own (:mod:`kiss.agents.sorcar.db_files`)
``history.db`` held every table.  :func:`split_events` makes such a
database two files, once, before the process opens its first
connection to it.

Two ways, by size:

* A history file with few events (:data:`COPY_MAX_EVENT_ID`) has the
  rows copied over in one transaction (:func:`_absorb_event_tables`).
  Other processes may have the database open meanwhile.
* A large one is split without copying an event
  (:func:`_zero_copy_split`): the file itself becomes the events file
  under a second name (a hard link), and a new history file, built
  from every table but those of the events, replaces it atomically.
  That is only safe while no other process has the database open,
  which SQLite itself is asked to prove (leaving WAL mode needs the
  file exclusively); otherwise the database stays one file for this
  run and the next process to start tries again.

A crash leaves one of four states, each finished by the next call: a
``.split-new`` file beside the database (removed), an events file that
is the history file under a second name (the link is dropped and the
split starts over), an events file that still holds the tables of
the history (:func:`_keep_event_tables_only`), or a copy whose two
files did not both commit, so that the events are in both
(:func:`_is_copy`; the history file's are dropped).

Any other events file beside a history file that holds its events
belongs to another database: ``history.db`` was put there whole, from
a backup or by a deploy, over one that was split.  It is set aside
(:func:`set_aside`), never read: its events are not those of the new
file's tasks.

The other direction is :func:`join_events`: a history that must stay
one file (``db_files.SINGLE_FILE_MARKER_TABLE``) takes the tables of
its events file back.
"""

from __future__ import annotations

import logging
import os
import re
import sqlite3
import time
import uuid
from collections.abc import Callable
from contextlib import closing

from kiss.agents.sorcar.db_files import (
    EVENT_TABLES,
    EVENTS_SCHEMA,
    SINGLE_FILE_MARKER_TABLE,
    TRIPWIRE_DDL,
    events_db_path,
    has_schema_table,
)

logger = logging.getLogger(__name__)

COPY_MAX_EVENT_ID = 1_000_000
"""The largest ``events.id`` of a history file whose events are copied.

Copying holds the write lock of both files for its duration (a few
seconds at this size); a larger table is moved without a copy.
"""

SPLIT_GRACE_S = 35.0
"""How long :func:`_zero_copy_split` keeps the old file locked once the new one is in place.

A process of an earlier release that opened ``history.db`` just before
it was replaced holds the old file, now the events file, and waits for
that lock for 30 seconds at most.  Let through, it would use the
events file with the write-ahead log named after ``history.db``, the
one of the new history file: two databases on one log.  Kept waiting
longer than it waits, it fails instead, and opens the new file on its
next attempt.  Windows needs none of it: it replaces no file that is
open, so a process that has the old file open by then keeps the
database one file.
"""

_NEW_SUFFIX = ".split-new"
_BUSY_TIMEOUT_S = 60.0
_SIDECARS = ("", "-wal", "-shm", "-journal")
_FOREIGN_KEY_RE = re.compile(r"\s+REFERENCES\s+\"?task_history\"?\s*\(\s*\"?id\"?\s*\)", re.I)
_EVENT_TABLE_MARKS = ",".join("?" * len(EVENT_TABLES))


def _open(path: str, wait_s: float = _BUSY_TIMEOUT_S) -> closing[sqlite3.Connection]:
    """An autocommit connection to the file *path*, closed when its ``with`` block ends."""
    return closing(sqlite3.connect(path, isolation_level=None, timeout=wait_s))


def events_split_needed(history_path: str) -> bool:
    """Whether :func:`split_events` has work to do on the database at *history_path*.

    A look at the two files that takes no lock file and writes
    nothing: every process makes it before its first connection.

    Args:
        history_path: The history file, which exists.

    Returns:
        True when the history file holds an ``events`` table, when the
        events file still holds the tables of the history, or when the
        look itself was refused: a database that is locked whole is
        being split by another process, which the caller then waits for.
        False for a history that stays one file.
    """
    events_path = events_db_path(history_path)
    try:
        with _open(history_path, 0) as conn:
            if has_schema_table(conn, "main", SINGLE_FILE_MARKER_TABLE):
                return False
            if has_schema_table(conn, "main", "events"):
                return True
        if not os.path.exists(events_path):
            return False
        with _open(events_path, 0) as conn:
            return has_schema_table(conn, "main", "task_history")
    except sqlite3.Error:
        return True


def split_events(
    history_path: str,
    migrate: Callable[[sqlite3.Connection], object],
    grace_s: float = SPLIT_GRACE_S,
) -> None:
    """Give the events of the database at *history_path* their own file, when they have none.

    The caller holds the database's split lock, so one process at a
    time works on the files, and has no connection to the database
    open in this process.

    Args:
        history_path: The history file, which exists.
        migrate: Brings a history file of a schema older than the
            current one up to date; called on a connection to the
            whole single file before it is taken apart.
        grace_s: See :data:`SPLIT_GRACE_S`.
    """
    events_path = events_db_path(history_path)
    remove_db_files(history_path + _NEW_SUFFIX)
    if _same_file(history_path, events_path):
        os.unlink(events_path)  # a split that ended between its link and its replace
    with _open(history_path) as conn:
        single_file = has_schema_table(conn, "main", "events")
        last_id = 0
        if single_file:
            last_id = conn.execute("SELECT MAX(id) FROM main.events").fetchone()[0]
    if not single_file:
        _keep_event_tables_only(events_path)
        return
    if _holds_events(events_path) and not _is_copy(history_path, events_path):
        logger.warning(
            "%s holds its events, so %s is not its events file; kept as %s",
            history_path, events_path, set_aside(events_path),
        )
    if _holds_events(events_path) or (last_id or 0) <= COPY_MAX_EVENT_ID:
        _absorb_event_tables(history_path, events_path, migrate)
    elif not _zero_copy_split(history_path, events_path, migrate, grace_s):
        logger.warning(
            "%s keeps its events for now: another process has it open, or the folder "
            "takes no hard link; the next start tries again", history_path,
        )


def _same_file(path: str, other: str) -> bool:
    """Whether both paths exist and name one file."""
    try:
        return os.path.samefile(path, other)
    except OSError:
        return False


def remove_db_files(path: str) -> None:
    """Delete the database file *path* and its sidecars, whichever exist.

    Only for a file that nobody opens by its name again: a connection
    that still has it open keeps the deleted files to itself.

    Args:
        path: The database file.
    """
    for suffix in _SIDECARS:
        try:
            os.unlink(path + suffix)
        except FileNotFoundError:
            pass


def set_aside(path: str) -> str:
    """Rename the database file *path* and its sidecars out of the way.

    For a file that belongs to another database than the one its name
    says.  It is kept, never deleted, as
    ``<path>.stale-<UTC time>-<random>``; the sidecars go first, so
    that no write-ahead log is ever left beside a file it was not
    written for.

    Args:
        path: The database file.

    Returns:
        The name it has now.
    """
    stamp = f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{uuid.uuid4().hex[:8]}"
    stale = f"{path}.stale-{stamp}"
    for suffix in ("-wal", "-shm", ""):
        try:
            os.replace(path + suffix, stale + suffix)
        except FileNotFoundError:
            pass
    return stale


def _holds_events(events_path: str) -> bool:
    """Whether the events file exists and has an ``events`` table."""
    if not os.path.exists(events_path):
        return False
    with _open(events_path) as conn:
        return has_schema_table(conn, "main", "events")


def _is_copy(history_path: str, events_path: str) -> bool:
    """Whether the events file holds the very events the history file holds.

    That is what :func:`_absorb_event_tables` leaves when the events
    file committed and the history file did not: an event keeps its
    id in the copy, and ids are given once.  Both files then end with
    the same event and hold as many, under the same ids.
    """
    last = "SELECT id, task_id, seq, timestamp FROM {}.events ORDER BY id DESC LIMIT 1"
    spread = "SELECT COUNT(*), SUM(id) FROM {}.events"
    with _open(events_path) as conn:
        conn.execute("ATTACH DATABASE ? AS hist", (history_path,))
        for sql in (last, spread):  # the first is one seek: files of two databases differ there
            if conn.execute(sql.format("main")).fetchall() != conn.execute(
                sql.format("hist")
            ).fetchall():
                return False
    return True


def _quoted(name: str) -> str:
    """*name* as an SQL identifier."""
    return '"' + name.replace('"', '""') + '"'


def _strip_foreign_key(sql: str) -> str:
    """The ``CREATE TABLE`` text *sql* without its reference to ``task_history``.

    The tasks an event belongs to are in the other file, and a foreign
    key cannot cross files: enforced, it would look for the table in
    the events file and refuse every insert.
    """
    return _FOREIGN_KEY_RE.sub("", sql)


def _absorb_event_tables(
    history_path: str, events_path: str, migrate: Callable[[sqlite3.Connection], object],
) -> None:
    """Copy the event tables of the history file into the events file and drop them there.

    One transaction on a connection whose main database is the events
    file: it commits first, so a crash between the two commits leaves
    the rows in both files, never in neither.  The next call then
    finds every event copied already, under its id, and only drops
    the history file's tables.  The pages the drop frees are zeroed
    (``secure_delete``): a task that is deleted later with its rows
    overwritten (``kiss.scripts.sync_db._take_back``) is then in no
    page of the history file.
    """
    with _open(history_path) as conn:
        migrate(conn)
    with _open(events_path) as conn:
        conn.execute("ATTACH DATABASE ? AS hist", (history_path,))
        conn.execute("PRAGMA hist.secure_delete=ON")
        conn.execute("BEGIN IMMEDIATE")
        try:
            present = [table for table in EVENT_TABLES if has_schema_table(conn, "hist", table)]
            for table in present:
                if not has_schema_table(conn, "main", table):
                    sql = conn.execute(
                        "SELECT sql FROM hist.sqlite_master WHERE type = 'table' AND name = ?",
                        (table,),
                    ).fetchone()[0]
                    conn.execute(_strip_foreign_key(sql))
            conn.execute(
                "INSERT OR IGNORE INTO main.events (id, task_id, seq, event_json, timestamp) "
                "SELECT id, task_id, seq, event_json, timestamp FROM hist.events"
            )
            if "stub_transcripts" in present:
                conn.execute(
                    "INSERT OR REPLACE INTO main.stub_transcripts "
                    "SELECT * FROM hist.stub_transcripts"
                )
            if "replayed_journals" in present:
                conn.execute(
                    "INSERT OR IGNORE INTO main.replayed_journals "
                    "SELECT * FROM hist.replayed_journals"
                )
            for table in present:
                conn.execute(f"DROP TABLE hist.{table}")
            conn.execute(TRIPWIRE_DDL.format(schema="hist"))
            conn.execute("COMMIT")
        except BaseException:
            conn.execute("ROLLBACK")
            raise


def _zero_copy_split(
    history_path: str,
    events_path: str,
    migrate: Callable[[sqlite3.Connection], object],
    grace_s: float,
) -> bool:
    """Make the history file the events file and put a new history file in its place.

    The connection takes the file exclusively by leaving WAL mode,
    which SQLite refuses while any other connection has the database
    open, and keeps it until it is closed: nobody reads or writes the
    file while the new history file is built from it, and nobody can
    while it gets its second name and loses its first.  Nothing is
    written through this connection once the new file is in place:
    its journal is named after ``history.db``.

    Windows replaces no file that is open, this connection's own
    included: there the connection is closed before the new history
    file takes the name, and a process that opened the old file in the
    meantime makes the swap fail, which gives the split up.

    Returns:
        False when the split was not made: the database is open
        elsewhere, or the folder takes no hard link.  The database is
        then as it was.
    """
    new_path = history_path + _NEW_SUFFIX
    conn = sqlite3.connect(history_path, isolation_level=None, timeout=0)
    try:
        try:
            conn.execute("PRAGMA main.locking_mode=EXCLUSIVE")
            if conn.execute("PRAGMA journal_mode=DELETE").fetchone()[0] != "delete":
                return False
        except sqlite3.OperationalError:
            return False
        migrate(conn)
        _build_history_file(conn, new_path)
        remove_db_files(events_path)  # an empty one, attached while the database was one file
        try:
            os.link(history_path, events_path)
            if os.name == "nt":
                conn.close()  # the file it has open is the one whose name is replaced
            os.replace(new_path, history_path)
        except OSError:
            if _same_file(history_path, events_path):
                os.unlink(events_path)
            remove_db_files(new_path)
            return False
        _sync_directory(os.path.dirname(history_path) or ".")
        if os.name != "nt":
            time.sleep(grace_s)
    finally:
        conn.close()
    _keep_event_tables_only(events_path)
    return True


def _sync_directory(directory: str) -> None:
    """Make the renames in *directory* durable, where the system can."""
    try:
        fd = os.open(directory, os.O_RDONLY)
    except OSError:  # pragma: no cover — Windows opens no directory
        return
    try:
        os.fsync(fd)
    except OSError:  # pragma: no cover — a filesystem that syncs no directory
        pass
    finally:
        os.close(fd)


def _copied_columns(conn: sqlite3.Connection, table: str) -> str:
    """The column list that copies every row of *table* as it is, its rowid included.

    ``SELECT *`` leaves out the rowid of a table that has no ``INTEGER
    PRIMARY KEY`` column, and the rows of ``task_history`` are listed
    in rowid order.
    """
    info = conn.execute(f"PRAGMA main.table_xinfo({_quoted(table)})").fetchall()
    columns = [_quoted(row[1]) for row in info if row[6] == 0]
    keys = [row for row in info if row[5]]
    aliased = len(keys) == 1 and str(keys[0][2]).upper() == "INTEGER"
    without_rowid = conn.execute(
        "SELECT wr FROM pragma_table_list WHERE schema = 'main' AND name = ?", (table,)
    ).fetchone()[0]
    if not aliased and not without_rowid:
        columns.insert(0, "rowid")
    return ", ".join(columns)


def _build_history_file(conn: sqlite3.Connection, new_path: str) -> None:
    """Write to *new_path* a database of every table of *conn* but those of the events.

    The tables are created from the text SQLite keeps of them, filled
    through an ``ATTACH`` in one transaction, and indexed afterwards.
    The file is left in WAL mode: whoever opens it under its final
    name switches no journal mode, so uses no rollback journal, whose
    name the exclusive connection's own still has.
    """
    tables = conn.execute(
        "SELECT name, sql FROM main.sqlite_master WHERE type = 'table' "
        f"AND name NOT LIKE 'sqlite_%' AND name NOT IN ({_EVENT_TABLE_MARKS})",
        EVENT_TABLES,
    ).fetchall()
    others = conn.execute(
        "SELECT sql FROM main.sqlite_master WHERE type IN ('index', 'trigger', 'view') "
        f"AND sql IS NOT NULL AND tbl_name NOT IN ({_EVENT_TABLE_MARKS})",
        EVENT_TABLES,
    ).fetchall()
    page_size = conn.execute("PRAGMA main.page_size").fetchone()[0]
    with closing(sqlite3.connect(new_path, isolation_level=None)) as new:
        new.execute(f"PRAGMA page_size={int(page_size)}")
        for _name, sql in tables:
            new.execute(sql)
    conn.execute("ATTACH DATABASE ? AS split_new", (new_path,))
    try:
        conn.execute("BEGIN")
        try:
            for name, _sql in tables:
                columns = _copied_columns(conn, name)
                conn.execute(
                    f"INSERT INTO split_new.{_quoted(name)} ({columns}) "
                    f"SELECT {columns} FROM main.{_quoted(name)}"
                )
            if has_schema_table(conn, "split_new", "sqlite_sequence"):
                conn.execute("DELETE FROM split_new.sqlite_sequence")
                conn.execute(
                    "INSERT INTO split_new.sqlite_sequence (name, seq) "
                    "SELECT name, seq FROM main.sqlite_sequence "
                    f"WHERE name NOT IN ({_EVENT_TABLE_MARKS})",
                    EVENT_TABLES,
                )
            conn.execute("COMMIT")
        except BaseException:
            conn.execute("ROLLBACK")
            raise
    finally:
        conn.execute("DETACH DATABASE split_new")
    with closing(sqlite3.connect(new_path, isolation_level=None)) as new:
        for (sql,) in others:
            new.execute(sql)
        new.execute(TRIPWIRE_DDL.format(schema="main"))
        for pragma in ("user_version", "application_id"):
            value = conn.execute(f"PRAGMA main.{pragma}").fetchone()[0]
            new.execute(f"PRAGMA {pragma}={int(value)}")
        new.execute("PRAGMA journal_mode=WAL")


def _keep_event_tables_only(events_path: str) -> None:
    """Drop from the events file what a zero-copy split left there of the history.

    The file was the whole database: every table but those of the
    events goes, and the ``events`` table loses its foreign key
    (:func:`_strip_foreign_key`) by an edit of the schema text, which
    changes nothing of what is stored.  Does nothing to an events file
    that holds no ``task_history``.
    """
    if not os.path.exists(events_path):
        return
    with _open(events_path) as conn:
        if not has_schema_table(conn, "main", "task_history"):
            return
        # The prompts and results are in the new history file: no page of this one keeps them.
        conn.execute("PRAGMA main.secure_delete=ON")
        conn.execute("BEGIN IMMEDIATE")
        try:
            for kind in ("view", "table"):
                names = conn.execute(
                    "SELECT name FROM main.sqlite_master WHERE type = ? "
                    f"AND name NOT LIKE 'sqlite_%' AND name NOT IN ({_EVENT_TABLE_MARKS})",
                    (kind, *EVENT_TABLES),
                ).fetchall()
                for (name,) in names:
                    conn.execute(f"DROP {kind.upper()} {_quoted(name)}")
            sql = conn.execute(
                "SELECT sql FROM main.sqlite_master WHERE type = 'table' AND name = 'events'"
            ).fetchone()[0]
            version = conn.execute("PRAGMA main.schema_version").fetchone()[0]
            conn.execute("PRAGMA writable_schema=ON")
            conn.execute(
                "UPDATE main.sqlite_master SET sql = ? WHERE type = 'table' AND name = 'events'",
                (_strip_foreign_key(sql),),
            )
            conn.execute("PRAGMA writable_schema=OFF")
            conn.execute(f"PRAGMA main.schema_version={int(version) + 1}")
            conn.execute("COMMIT")
        except BaseException:
            conn.execute("ROLLBACK")
            raise


def events_join_needed(history_path: str) -> bool:
    """Whether a history that stays one file has an events file beside it.

    That is a database whose events were moved out before it got
    ``db_files.SINGLE_FILE_MARKER_TABLE``, when the join that follows
    the making of that table (:func:`join_events`) did not finish:
    the events are still in that file, or they are back and the file
    was not deleted yet.  No connection attaches such a file, so it
    would lie there for good, with the text of every event in its
    pages.

    Args:
        history_path: The history file, which exists.

    Returns:
        True when :func:`join_events_file` has work to do; False also
        when the look was refused (the files are in use: the next
        process to start looks again).
    """
    events_path = events_db_path(history_path)
    if not os.path.exists(events_path):
        return False
    try:
        with _open(history_path, 0) as conn:
            return has_schema_table(conn, "main", SINGLE_FILE_MARKER_TABLE)
    except sqlite3.Error:
        return False


def join_events(conn: sqlite3.Connection) -> None:
    """Move the tables of the events file attached to *conn* into its history file.

    One transaction: the tables are created in the history file as
    the events file has them, with their indexes, filled with every
    row (ids and all), and dropped from the events file.  The history
    file commits first, so a crash between the two commits leaves the
    rows in both; the next call then finds nothing to copy and drops
    the copy.  The index that kept ``events`` out of the history file
    goes (``db_files.TRIPWIRE_DDL``).  Statements other connections
    have prepared find the tables in the history file from their next
    use.

    Args:
        conn: A connection in autocommit mode, in no transaction, with
            the history file as ``main`` and the events file attached
            as ``db_files.EVENTS_SCHEMA``.
    """
    # The events file is deleted next (remove_db_files): zeroing every
    # page it frees first would write the whole file once more.
    conn.execute(f"PRAGMA {EVENTS_SCHEMA}.secure_delete=OFF")
    conn.execute("BEGIN IMMEDIATE")
    try:
        conn.execute("DROP INDEX IF EXISTS main.events")
        tables = [t for t in EVENT_TABLES if has_schema_table(conn, EVENTS_SCHEMA, t)]
        for table in tables:
            if not has_schema_table(conn, "main", table):
                conn.execute(
                    conn.execute(
                        f"SELECT sql FROM {EVENTS_SCHEMA}.sqlite_master "
                        "WHERE type = 'table' AND name = ?",
                        (table,),
                    ).fetchone()[0]
                )
            conn.execute(
                f"INSERT OR IGNORE INTO main.{table} SELECT * FROM {EVENTS_SCHEMA}.{table}"
            )
        indexes = conn.execute(
            f"SELECT name, sql FROM {EVENTS_SCHEMA}.sqlite_master WHERE type = 'index' "
            f"AND sql IS NOT NULL AND tbl_name IN ({_EVENT_TABLE_MARKS})",
            EVENT_TABLES,
        ).fetchall()
        for name, sql in indexes:
            present = conn.execute(
                "SELECT 1 FROM main.sqlite_master WHERE type = 'index' AND name = ?", (name,)
            ).fetchone()
            if present is None:
                conn.execute(sql)
        for table in tables:
            conn.execute(f"DROP TABLE {EVENTS_SCHEMA}.{table}")
        conn.execute("COMMIT")
    except BaseException:
        conn.execute("ROLLBACK")
        raise


def join_events_file(history_path: str) -> None:
    """Bring the events file of the database at *history_path* back into it, and discard it.

    For a database no connection of this process has open yet
    (:func:`events_join_needed`).  The caller holds the database's
    split lock.  An events file that is not this database's is kept
    under another name (:func:`set_aside`): the history holds events
    of its own and the file holds others.

    Args:
        history_path: The history file, which exists.
    """
    events_path = events_db_path(history_path)
    if _same_file(history_path, events_path):
        os.unlink(events_path)  # a split that ended between its link and its replace
        return
    with _open(history_path) as conn:
        holds_events = has_schema_table(conn, "main", "events")
    if holds_events and _holds_events(events_path) and not _is_copy(history_path, events_path):
        logger.warning(
            "%s holds its events, so %s is not its events file; kept as %s",
            history_path, events_path, set_aside(events_path),
        )
        return
    with _open(history_path) as conn:
        conn.execute(f"ATTACH DATABASE ? AS {EVENTS_SCHEMA}", (events_path,))
        join_events(conn)
    remove_db_files(events_path)
