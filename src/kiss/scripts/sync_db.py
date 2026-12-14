#!/usr/bin/env python3
# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""One-way synchronization of ``history.db``-shaped SQLite databases.

Copies rows of the task table (``task_history``) and the ``events``
table from SOURCE into TARGET, carries SOURCE's record of deleted tasks
(``deleted_tasks``) over and applies it, then recomputes TARGET's
per-chat summaries (``chat_summaries``) for the chats that received or
lost tasks, and keeps what TARGET records of whose each chat is
(``chat_owners``) and of what is shared (``shares``) in step with them.
Nothing is ever written to SOURCE and no other table of TARGET is
touched.

Both SOURCE and TARGET are unix-style paths to a SQLite database file,
optionally prefixed with ``user@host:`` when the database lives on a
machine reachable over ssh::

    uv run python -m kiss.scripts.sync_db ~/.kiss/history.db /tmp/backup.db
    uv run python -m kiss.scripts.sync_db ksen@1.2.3.4:~/.kiss/history.db \\
        ~/.kiss/history.db

How it works (three phases, each run on the machine that owns the
database, so a database file is never copied across machines):

1. ``_manifest`` runs on TARGET and emits a small gzipped JSON summary
   of what TARGET already has: every ``task_history.id`` it holds, each
   with the highest ``events.seq`` TARGET has for that task, and the
   ids of the tasks deleted there.
2. ``_extract`` runs on SOURCE, reads that summary, and builds a
   throw-away *delta* database holding only the rows TARGET is missing
   -- none of a task TARGET deleted -- and the deletions TARGET has not
   heard of.  The delta is streamed back gzipped.
3. ``_merge`` runs on TARGET, ``ATTACH``-es the delta, inserts the new
   rows, records the deletions and carries them out, in a single
   transaction.

Only the delta crosses the network, which keeps a repeated sync of a
multi-gigabyte ``history.db`` down to seconds.  Rows are matched by their
stable natural keys -- ``task_history.id`` for tasks and
``(task_id, seq)`` for events -- and ``events.id`` (an ``AUTOINCREMENT``
rowid that means different things in different databases) is never
copied, so syncing the same pair of databases twice is a no-op.

The history grows by appending, and the sync leans on that: a finished
task's row is never modified, and a task's events are only ever
appended, each with the next ``seq``, so the highest ``seq``
TARGET holds says exactly which of SOURCE's events it lacks -- the ones
above it, and nothing below.  Neither phase therefore reads the events
table itself: the manifest finds each task's highest ``seq`` with one
index seek per task, and the extract seeks straight to the events above
it, so a routine sync costs the same whether the databases hold a
thousand events or ten million.  A hole below a task's highest ``seq``
(which the writer never produces) is not looked for; ``--full`` ships
everything and fills one.  Every event belongs to a task row -- the
``events.task_id`` column references ``task_history`` -- so an event of
a task SOURCE has no row for never travels.

The two databases need not be on the same release.  A release adds a
column to a history table with ``ALTER TABLE ... ADD COLUMN`` when the
daemon first opens an older database, and the two machines of a sync
are routinely one release apart (the deploy that syncs them is what
upgrades the remote one), so the merge reconciles the columns the way
the daemon would: a column SOURCE has and TARGET lacks is added to
TARGET with SOURCE's own declaration before the rows are inserted, and a
column TARGET has and SOURCE lacks keeps its declared default for the
incoming rows.  Where that default is only a guess for an older row --
``is_cron`` is ``0`` by default, yet a row from before the column
existed may well be a cron run -- the daemon's own backfill
(``kiss/agents/sorcar/history_columns.py``) then works the value out
from the traces the row carries, for the target's old rows when the
column was just added and for the incoming rows when SOURCE did not
carry it.  Only a column ``ADD COLUMN`` cannot express (a primary key,
or ``NOT NULL`` without a default) is refused.

Task ids are unique and a finished task's row is never modified, so the
sync never has to compare row contents: a task travels exactly when
TARGET does not have its id, and a ``task_history`` row that exists on
both sides is always left as TARGET recorded it (only ``has_events``,
the web app's mark of a task with events, is set on a row whose events
arrive).  A task that is still running is the one row that will change
-- the web app writes it when the task starts and rewrites it when the
task ends -- and the caller holds such rows back with ``--edit-delta``
(``scripts/sync-task-db.sh`` does, both ways) until they are final.

A copied task row also says where it ran: the extract stamps the
source's own rows (an empty ``machine``) with the source's short host
name, a row that came to the source from a third machine keeps that
machine's name, and the merge clears the stamp of a row that ran on the
target's own host.  So ``machine`` is '' exactly for the rows a database's
own machine ran, and the web app's CHATS panel lists every other row as
the registered machine it ran on instead of as one of its own.

The one thing the history loses is a task the user deleted (a task, or
a whole chat, from the web app's panels).  Such a row is gone from the
database, and a sync that only adds rows would bring it back from the
other machine on the next run.  So the web app records every deletion
in ``deleted_tasks`` (the task's id and the moment; a deleted chat in
``deleted_chats`` as well), and the sync treats those tables as part
of the history: TARGET's deletions are in the manifest, so a task
TARGET deleted never travels there again (and a ``--full`` sync, which
ships every row, is filtered against them on arrival); SOURCE's
deletions TARGET lacks travel in the delta, are recorded in TARGET's
own tables and carried out there -- the task's row and events are
deleted, as the web app would have, and a deleted chat's summary row
goes once none of its tasks is left.  The web app deletes a chat with
its tasks and a task with its sub-tasks, but records only the ones the
machine held, so the merge records the others where it meets them: a
task older than the deletion of its chat, and a sub-task of a deleted
task (see ``_spread_deletions``).  A deletion only ever removes a
row older than itself, never a task still running, and a database
from a release before the tables existed simply has no deletions to
report and gains the tables when deletions reach it.

``chat_summaries`` is not history and is not synced as rows.  It is a
cache with one row per chat -- a few-word summary of the chat's tasks and
``last_launched``, the launch instant of its newest task -- that is
neither append-only nor maintained incrementally: the web app rewrites a
chat's row from scratch when one of its tasks finishes, a metadata
backfill may drop and rebuild the whole table, and a row can change
without any stamp on it moving.  No column of such a row can say which
of two copies is right, so none is compared: once the task rows are
merged, the merge recomputes the row of every chat that received a task
from TARGET's own, now complete, ``task_history`` -- the same code
(``kiss/agents/sorcar/chat_summary.py``) the web app runs when a task
finishes.  TARGET's rows for chats that received nothing are left as
they are; a TARGET from before the table existed gets no chat rows.

``chat_owners`` and ``shares`` are not synced as rows either.  Whose a
chat is follows from its tasks (the user of the first one), so a chat
that received tasks gets its ``chat_owners`` row on TARGET by the
daemon's own rule (``history_columns.record_chat_owners``).  What the
users of a machine share with each other is that machine's own, like
its projects, and never travels; only a deletion reaches it: a task or
a chat the merge deletes takes its shares, and the chat its owner row,
with it, as in the web app.

The remote side runs this very file through ``ssh <host> python3 -c
...``: the script and the three files it ships along with itself (the
web app's chat-summary and task-column code, and the carry-over script)
are stdlib-only and self-contained, so nothing has to be installed on
the remote machine beyond ``python3``.

Usage:
    uv run python -m kiss.scripts.sync_db SOURCE TARGET [OPTIONS]

Options:
    --full          Ignore TARGET's manifest and ship every source row
                    (slow but assumes nothing about how rows were added)
    --dry-run       Perform the merge and roll it back, reporting exactly
                    what a real run would change (TARGET must be writable)
    --edit-delta COMMAND
                    Run a shell command on this machine against the
                    uncompressed delta before it is merged, ``{}``
                    standing for the delta's path (repeatable, in
                    order).  The delta holds the tables ``task_history``
                    and ``events`` with SOURCE's columns and only the
                    rows about to travel (and ``deleted_tasks``, the
                    deletions about to travel, and ``event_tasks``,
                    when each task whose events travel began), so a
                    command can rewrite or drop rows cheaply -- re-point
                    recorded work directories, hold back a task that is
                    still running -- without a copy of either database.
                    A command that exits non-zero stops the sync before
                    anything is merged.
    --python PATH   Remote python interpreter (default: python3)
    --port PORT     ssh port
    -o OPT          Extra ``ssh -o`` option (repeatable); overrides the same
                    option among the defaults (``SSH_DEADLINES``)
    --quiet         Only print the final one-line summary
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import gzip
import io
import json
import os
import re
import shlex
import shutil
import socket
import sqlite3
import subprocess
import sys
import tempfile
import time
import types
import zlib
from collections.abc import Callable, Collection, Iterator
from pathlib import Path
from typing import Any, BinaryIO

TASK_TABLE = "task_history"
EVENT_TABLE = "events"
CHAT_TABLE = "chat_summaries"
# The web app's record of the tasks and chats the user deleted
# (``persistence._init_tables`` declares them the same way); created here on
# a target from before they existed.
DELETED_TABLE = "deleted_tasks"
DELETED_CHATS_TABLE = "deleted_chats"
DELETED_DDL = {
    DELETED_TABLE: (
        f'CREATE TABLE IF NOT EXISTS {{schema}}."{DELETED_TABLE}"'
        ' ("id" TEXT PRIMARY KEY, "deleted_ts" REAL NOT NULL)'
    ),
    DELETED_CHATS_TABLE: (
        f'CREATE TABLE IF NOT EXISTS {{schema}}."{DELETED_CHATS_TABLE}"'
        ' ("chat_id" TEXT PRIMARY KEY, "deleted_ts" REAL NOT NULL)'
    ),
}
DELETED_KEY = {DELETED_TABLE: "id", DELETED_CHATS_TABLE: "chat_id"}
# In the delta only: the ``id`` and ``timestamp`` of every SOURCE task whose
# events travel.  The task's row stays behind when TARGET holds the id, and
# under a reused id that may be another task (see ``_merge_events``).
EVENT_TASKS_TABLE = "event_tasks"
# The result the web app writes into a task's row when the task starts and
# replaces when it ends (``persistence._add_task``): a row still carrying it
# belongs to a task that is running, which no deletion may remove -- nor may
# it remove a row without it whose task wrote an event this recently (the
# heartbeat ``running_tasks.py`` goes by, for a row from before the
# placeholder).
UNFINISHED_RESULT = "Agent Failed Abruptly"
RUNNING_WINDOW = 300.0
# The task column naming the machine a task ran on: '' on that machine's
# own database, its short host name on every database a sync copied the
# row into (see ``_stamp_origin``), so the CHATS panel there can say
# where the task ran.
ORIGIN_COLUMN = "machine"
# The code of other files this script runs on the target: the web app's
# chat-summary module and task-column module, and the carry-over script,
# whose rule for what a deletion takes with it a merge applies too.  All
# are stdlib-only; they are shipped to a remote host with this script (see
# ``_remote_shell_command``) and read from the checkout here.
SHIPPED_MODULES = {
    "chat_summary": os.path.join("agents", "sorcar", "chat_summary.py"),
    "history_columns": os.path.join("agents", "sorcar", "history_columns.py"),
    "carry_over_tables": os.path.join("scripts", "carry_over_tables.py"),
}
COPY_BUFFER = 1 << 20
# Given to every ssh after the caller's own ``-o`` options (ssh keeps the
# first value of an option): a host that does not answer fails the phase
# within ConnectTimeout seconds, connection and handshake together, and a
# connection that goes silent later is dropped after ServerAliveCountMax
# probes ServerAliveInterval seconds apart.  A phase that only takes long is
# not cut short: sshd answers the probes while the phase runs.
SSH_DEADLINES = ["ConnectTimeout=10", "ServerAliveInterval=30", "ServerAliveCountMax=3"]

PHASE_MANIFEST = "_manifest"
PHASE_EXTRACT = "_extract"
PHASE_MERGE = "_merge"

# ``user@host`` or ``host``: everything ssh accepts before the colon.
_HOST_PATTERN = re.compile(r"^[A-Za-z0-9._-]+(@[A-Za-z0-9._-]+)?$")


class SyncError(Exception):
    """A synchronization step failed; the message is user-facing."""


# --------------------------------------------------------------------------
# locations: "[user@host:]/path/to/db"
# --------------------------------------------------------------------------


class Location:
    """A database file, either local or on an ssh-reachable machine."""

    def __init__(self, spec: str) -> None:
        """Parse a ``[user@host:]path`` database location.

        Args:
            spec: Unix-style path to a SQLite database, optionally
                prefixed with ``user@host:`` (or ``host:``).  A local
                relative path that itself contains a colon must be
                written with a ``./`` prefix.

        Raises:
            SyncError: If the specification is empty or has an empty
                host or path component.
        """
        if not spec or not spec.strip():
            raise SyncError("empty database location")
        if any(ch in spec for ch in "\r\n\0"):
            raise SyncError(f"illegal character in location {spec!r}")
        self.spec = spec
        head, sep, tail = spec.partition(":")
        if sep and not tail:
            raise SyncError(f"missing database path in {spec!r}")
        if sep and _is_remote_prefix(head, tail):
            self.host: str | None = head
            self.path = tail
        else:
            if sep and not head:
                raise SyncError(f"missing host in {spec!r}")
            self.host = None
            self.path = os.path.abspath(os.path.expanduser(spec))

    @property
    def is_remote(self) -> bool:
        """True when the database is reached over ssh."""
        return self.host is not None

    def __str__(self) -> str:
        """Render the location the way the user wrote it."""
        return f"{self.host}:{self.path}" if self.host else self.path


def _is_remote_prefix(head: str, tail: str) -> bool:
    """Decide whether the part before a colon names an ssh host.

    A bare relative file name that happens to contain a colon, such as
    ``a:b.db``, stays local; ``host:/path``, ``host:~/path`` and any
    ``user@host:path`` are remote.

    Args:
        head: Text before the first colon.
        tail: Text after the first colon.

    Returns:
        True when the location is on another machine.
    """
    if not head or not _HOST_PATTERN.match(head):
        return False
    return "@" in head or tail.startswith("/") or tail.startswith("~")


# --------------------------------------------------------------------------
# small sqlite / stream helpers
# --------------------------------------------------------------------------


def quote_name(name: str) -> str:
    """Quote an SQLite identifier for safe interpolation into SQL.

    Args:
        name: Table or column name.

    Returns:
        The name wrapped in double quotes with inner quotes doubled.
    """
    return '"' + name.replace('"', '""') + '"'


def existing_db_uri(path: str) -> str:
    """Return the SQLite URI that opens the database file at *path* and never creates it.

    A plain file name is opened create-if-missing: a database moved away
    after the sync found it in place came back as an empty file, the
    source it only reads included.

    Args:
        path: Absolute filesystem path of the database.
    """
    return f"{Path(path).as_uri()}?mode=rw"


def open_db(path: str) -> sqlite3.Connection:
    """Open a SQLite database in autocommit mode.

    Args:
        path: Filesystem path of the database (``~`` is expanded).

    Returns:
        An open connection with a generous busy timeout.

    Raises:
        SyncError: If the file does not exist.
    """
    path = os.path.abspath(os.path.expanduser(path))
    if not os.path.isfile(path):
        raise SyncError(f"database not found: {path}")
    return sqlite3.connect(existing_db_uri(path), uri=True, isolation_level=None, timeout=60.0)


def table_columns(conn: sqlite3.Connection, schema: str, table: str) -> list[str]:
    """List the column names of a table in declaration order.

    Args:
        conn: Open connection.
        schema: Database name, e.g. ``main`` or an attached alias.
        table: Table name.

    Returns:
        Column names in declaration order.

    Raises:
        SyncError: If the table does not exist.
    """
    rows = conn.execute(
        f"PRAGMA {quote_name(schema)}.table_info({quote_name(table)})"
    ).fetchall()
    if not rows:
        raise SyncError(f"table {table!r} is missing from the {schema} database")
    return [r[1] for r in rows]


def rowid_alias_column(conn: sqlite3.Connection, schema: str, table: str) -> str | None:
    """Return the ``INTEGER PRIMARY KEY`` column of a table, if any.

    Such a column is an alias for the table's rowid: its values are local
    to one database file, so they must never be copied between databases,
    and it is the cheapest handle for looking a row up again.  A
    ``WITHOUT ROWID`` table has no such alias -- there the primary key is
    ordinary data that has to be copied like any other column.

    Args:
        conn: Open connection.
        schema: Database name, e.g. ``main`` or an attached alias.
        table: Table name.

    Returns:
        The column name, or None when the table has no rowid alias.
    """
    listing = conn.execute(
        f"PRAGMA {quote_name(schema)}.table_list({quote_name(table)})"
    ).fetchall()
    if listing and listing[0][4]:
        return None
    rows = conn.execute(
        f"PRAGMA {quote_name(schema)}.table_info({quote_name(table)})"
    ).fetchall()
    keys = [r for r in rows if r[5]]
    if len(keys) != 1:
        return None
    name, decl_type = keys[0][1], (keys[0][2] or "").strip().upper()
    return name if decl_type == "INTEGER" else None


def add_missing_columns(conn: sqlite3.Connection, table: str) -> list[str]:
    """Give the target table every column the delta's copy has and it lacks.

    The two databases need not share a schema: a release adds a column
    to a history table with ``ALTER TABLE ... ADD COLUMN`` when the
    daemon first opens a database from before it, and the two machines
    of a sync are routinely one release apart -- the deploy that syncs
    them is what upgrades the remote one.  So the target is brought up
    to the delta's columns here, with the very declaration (type,
    ``NOT NULL``, default) the source carries, which is what the newer
    daemon would do when it opens the database; a column the target has
    and the delta lacks is simply not written, and keeps its declared
    default for the incoming rows.  Only a column that ``ADD COLUMN``
    cannot express -- a primary key, or ``NOT NULL`` without a default --
    is refused, as the daemon could not have added it either.

    Args:
        conn: Target connection with the delta attached as ``delta``,
            inside the merge transaction (a dry run rolls the columns
            back with the rows).
        table: Table name.

    Returns:
        The names of the columns added, in the delta's declaration order.

    Raises:
        SyncError: If a column the delta has cannot be added to the target.
    """
    present = set(table_columns(conn, "main", table))
    added: list[str] = []
    for _cid, name, decl_type, notnull, default, pk in conn.execute(
        f"PRAGMA delta.table_info({quote_name(table)})"
    ).fetchall():
        if name in present:
            continue
        if pk:
            raise SyncError(
                f"the source's {table!r} table has a primary-key column {name!r}"
                " the target lacks; both databases must share the table's keys"
            )
        if notnull and default is None:
            raise SyncError(
                f"the source's {table!r} table has a NOT NULL column {name!r}"
                " without a default that the target lacks; it cannot be added"
            )
        declaration = f"{quote_name(name)} {decl_type}".rstrip()
        if notnull:
            declaration += " NOT NULL"
        if default is not None:
            declaration += f" DEFAULT {default}"
        try:
            conn.execute(f"ALTER TABLE main.{quote_name(table)} ADD COLUMN {declaration}")
        except sqlite3.OperationalError as exc:
            if "readonly" in str(exc):
                raise  # _apply_delta says what a read-only target means
            raise SyncError(
                f"cannot add the source's column {name!r} ({declaration.strip()})"
                f" to the target's {table!r} table: {exc}"
            ) from exc
        added.append(name)
    return added


def shared_columns(conn: sqlite3.Connection, table: str) -> list[str]:
    """List the columns a merge statement names: those both the delta and the target have.

    Args:
        conn: Target connection with the delta attached as ``delta``.
        table: Table name.

    Returns:
        Column names in the target's declaration order.
    """
    in_delta = set(table_columns(conn, "delta", table))
    return [c for c in table_columns(conn, "main", table) if c in in_delta]


def require_columns(columns: list[str], needed: tuple[str, ...], where: str) -> None:
    """Fail unless every required column is present.

    Args:
        columns: Columns that exist.
        needed: Columns the sync depends on.
        where: Human-readable description used in the error message.

    Raises:
        SyncError: If any required column is missing.
    """
    absent = [c for c in needed if c not in columns]
    if absent:
        raise SyncError(f"{where} lacks required column(s): {', '.join(absent)}")


def temp_path(suffix: str) -> str:
    """Create an empty temporary file and return its path.

    Args:
        suffix: File name suffix, e.g. ``".db"``.

    Returns:
        Path of a fresh, empty, user-only readable file.
    """
    fd, path = tempfile.mkstemp(prefix="kiss-sync-", suffix=suffix)
    os.close(fd)
    return path


def write_json_gz(payload: dict[str, Any], out: BinaryIO) -> None:
    """Write a JSON payload gzipped to a binary stream.

    Args:
        payload: JSON-serializable object.
        out: Destination binary stream.
    """
    with gzip.GzipFile(fileobj=out, mode="wb", compresslevel=6, mtime=0) as gz:
        gz.write(json.dumps(payload).encode("utf-8"))
    out.flush()


@contextlib.contextmanager
def _gunzip(inp: BinaryIO) -> Iterator[gzip.GzipFile]:
    """Open the gzipped stream a phase wrote, for reading.

    Args:
        inp: Source binary stream.

    Raises:
        SyncError: If the block reads what is not such a stream, whole:
            one cut short, or one with other output in front of it (a
            remote shell whose start-up file prints).
    """
    try:
        with gzip.GzipFile(fileobj=inp, mode="rb") as gz:
            yield gz
    except (OSError, EOFError, zlib.error) as exc:
        # gzip's own complaints are OSErrors without an errno (BadGzipFile,
        # a name only Python 3.8 and later have); one with an errno is the
        # file system's, raised by what the block does with the data.
        if isinstance(exc, OSError) and exc.errno is not None:
            raise
        raise SyncError(
            f"a phase's output is not the gzip stream expected ({exc});"
            " does the remote shell print when it starts?"
        ) from exc


def read_json_gz(inp: BinaryIO) -> dict[str, Any]:
    """Read a gzipped JSON payload from a binary stream.

    Args:
        inp: Source binary stream.

    Returns:
        The decoded object, or an empty dict when the stream is empty.

    Raises:
        SyncError: If the stream is not gzip, or is cut short.
    """
    with _gunzip(inp) as gz:
        raw = gz.read()
    return json.loads(raw.decode("utf-8")) if raw else {}


def write_file_gz(path: str, out: BinaryIO) -> None:
    """Stream a file gzipped to a binary stream.

    Args:
        path: File to send.
        out: Destination binary stream.
    """
    with open(path, "rb") as src:
        with gzip.GzipFile(fileobj=out, mode="wb", compresslevel=6, mtime=0) as gz:
            shutil.copyfileobj(src, gz, COPY_BUFFER)
    out.flush()


def read_file_gz(inp: BinaryIO, path: str) -> None:
    """Read a gzipped stream into a file.

    Args:
        inp: Source binary stream.
        path: File to (over)write.

    Raises:
        SyncError: If the stream is not gzip, or is cut short.
    """
    with _gunzip(inp) as gz:
        with open(path, "wb") as dst:
            shutil.copyfileobj(gz, dst, COPY_BUFFER)


# --------------------------------------------------------------------------
# phase 1: manifest of what the target already has
# --------------------------------------------------------------------------


def phase_manifest(path: str, args: list[str], inp: BinaryIO, out: BinaryIO) -> None:
    """Emit the target's sync manifest as gzipped JSON.

    The manifest maps every task id the target holds to the highest
    ``events.seq`` it has for that task (``null`` when it has none), and
    lists the ids of the tasks deleted on the target.  That is all the
    source needs: a finished task's row is never modified, so an id the
    target holds never has to travel again; a task's events are only
    ever appended with increasing ``seq``, so the source's events above
    that number are exactly the ones the target lacks; and a task the
    target deleted must not come back.  Each highest ``seq`` is one seek
    in the ``(task_id, seq)`` index, so the events table is never
    scanned however many rows it holds.

    Args:
        path: Target database path.
        args: Unused; present for a uniform phase signature.
        inp: Unused; present for a uniform phase signature.
        out: Destination binary stream for the gzipped JSON.
    """
    del args, inp
    conn = open_db(path)
    try:
        task_cols = table_columns(conn, "main", TASK_TABLE)
        event_cols = table_columns(conn, "main", EVENT_TABLE)
        require_columns(task_cols, ("id",), f"{TASK_TABLE} in the target database")
        require_columns(
            event_cols, ("task_id", "seq"), f"{EVENT_TABLE} in the target database"
        )
        tasks = {
            str(task_id): high
            for task_id, high in conn.execute(
                f'SELECT t."id", (SELECT MAX(e."seq") FROM main.{quote_name(EVENT_TABLE)} e'
                ' WHERE e."task_id" = t."id")'
                f' FROM main.{quote_name(TASK_TABLE)} t WHERE t."id" IS NOT NULL'
            )
        }
        deleted = _deletions(conn, "main", DELETED_TABLE)
        deleted_chats = _deletions(conn, "main", DELETED_CHATS_TABLE)
    finally:
        conn.close()
    write_json_gz({"tasks": tasks, "deleted": deleted, "deleted_chats": deleted_chats}, out)


def _deletions(conn: sqlite3.Connection, schema: str, table: str) -> dict[str, float]:
    """Return ``{key: deleted_ts}`` for every deletion one tombstone table records.

    Args:
        conn: Connection with the database attached as *schema*.
        schema: ``main``, ``src`` or ``delta``.
        table: :data:`DELETED_TABLE` (keyed by task id) or
            :data:`DELETED_CHATS_TABLE` (keyed by chat id).

    Returns:
        The deletions, empty for a database from before the table existed.
    """
    if not has_table(conn, schema, table):
        return {}
    key = quote_name(DELETED_KEY[table])
    return {
        str(deleted_id): float(deleted_ts or 0.0)
        for deleted_id, deleted_ts in conn.execute(
            f'SELECT {key}, "deleted_ts" FROM {quote_name(schema)}.{quote_name(table)}'
            f" WHERE {key} IS NOT NULL"
        )
    }


def has_table(conn: sqlite3.Connection, schema: str, table: str) -> bool:
    """Report whether *table* exists in the *schema* database of *conn*."""
    row = conn.execute(
        f"SELECT 1 FROM {quote_name(schema)}.sqlite_master WHERE type='table' AND name=?",
        (table,),
    ).fetchone()
    return row is not None


# --------------------------------------------------------------------------
# phase 2: delta database built on the source
# --------------------------------------------------------------------------


def phase_extract(path: str, args: list[str], inp: BinaryIO, out: BinaryIO) -> None:
    """Build a delta database of rows the target lacks and stream it out.

    The whole extract is one transaction: one read transaction on the
    source, so a live database is seen at a single instant, and one write
    transaction on the delta.  The delta is a throw-away file that is
    rebuilt from scratch on any failure, so it is written without a
    journal and without fsync -- row by row in autocommit mode, every
    insert used to wait for the disk, and loading the manifest alone took
    tens of seconds for a few tens of thousands of tasks.

    Args:
        path: Source database path.
        args: Unused; present for a uniform phase signature.
        inp: Gzipped JSON manifest produced by :func:`phase_manifest`.
        out: Destination binary stream for the gzipped delta database.
    """
    del args
    manifest = read_json_gz(inp)
    source = os.path.abspath(os.path.expanduser(path))
    if not os.path.isfile(source):
        raise SyncError(f"database not found: {source}")
    delta_path = temp_path(".db")
    try:
        conn = sqlite3.connect(delta_path, uri=True, isolation_level=None, timeout=60.0)
        try:
            conn.execute("PRAGMA main.journal_mode=OFF")
            conn.execute("PRAGMA main.synchronous=OFF")
            conn.execute("ATTACH DATABASE ? AS src", (existing_db_uri(source),))
            conn.execute("BEGIN")  # first: schema and rows are copied from one snapshot
            _create_delta_tables(conn)
            _load_target_tasks(conn, manifest.get("tasks") or {})
            _load_target_deletions(conn, manifest.get("deleted") or {})
            _extract_tasks(conn)
            _stamp_origin(conn)
            _extract_events(conn)
            _extract_deletions(conn, DELETED_TABLE, manifest.get("deleted") or {})
            _extract_deletions(conn, DELETED_CHATS_TABLE, manifest.get("deleted_chats") or {})
            conn.execute("COMMIT")
            conn.execute("DETACH DATABASE src")
        finally:
            conn.close()
        write_file_gz(delta_path, out)
    finally:
        _unlink(delta_path)


def _create_delta_tables(conn: sqlite3.Connection) -> None:
    """Recreate the source's task and event tables in the delta database.

    Args:
        conn: Connection to the delta database with the source attached
            as ``src``.

    Raises:
        SyncError: If the source lacks the task or the event table.
    """
    for table in (TASK_TABLE, EVENT_TABLE):
        row = conn.execute(
            "SELECT sql FROM src.sqlite_master WHERE type='table' AND name=?",
            (table,),
        ).fetchone()
        if not row or not row[0]:
            raise SyncError(f"table {table!r} is missing from the source database")
        conn.execute(row[0])
    for ddl in DELETED_DDL.values():
        conn.execute(ddl.format(schema="main"))
    conn.execute(f'CREATE TABLE main.{quote_name(EVENT_TASKS_TABLE)} ("id" TEXT, "timestamp" REAL)')


def _load_target_deletions(conn: sqlite3.Connection, deleted: dict[str, Any]) -> None:
    """Load the tasks deleted on the target, and when, into a temporary table.

    Args:
        conn: Connection to the delta database, inside its transaction.
        deleted: Manifest entries ``{task_id: deleted_ts}``; empty for a
            ``--full`` sync or a target from before deletions were recorded.
    """
    conn.execute('CREATE TEMP TABLE "_sync_deleted" (task_id TEXT PRIMARY KEY, deleted_ts REAL)')
    conn.executemany(
        'INSERT OR REPLACE INTO temp."_sync_deleted" VALUES (?, ?)',
        [(task_id, float(deleted_ts or 0.0)) for task_id, deleted_ts in deleted.items()],
    )


def _target_deletion_join(alias: str, columns: list[str]) -> str:
    """Return the join of a source task row with the target deletion that dooms it.

    A deletion dooms the row unless the row is younger than it (a reused
    id is a new task), the same test :func:`_deleted_task_filter` applies
    at the merge; a row without a ``timestamp`` is as old as can be.

    Args:
        alias: Alias of the ``task_history`` row in the surrounding statement.
        columns: The columns that row has.

    Returns:
        A ``LEFT JOIN`` clause whose alias ``x`` is NULL for a row no
        deletion of the target's applies to.
    """
    return (
        f' LEFT JOIN temp."_sync_deleted" x ON x.task_id = {alias}."id"'
        f" AND x.deleted_ts > {_started(alias, columns)}"
    )


def _extract_deletions(conn: sqlite3.Connection, table: str, known: dict[str, Any]) -> None:
    """Copy the deletions of one tombstone table the target has not heard of.

    Args:
        conn: Connection to the delta database with the source attached.
        table: :data:`DELETED_TABLE` or :data:`DELETED_CHATS_TABLE`.
        known: The target's deletions from that table, ``{key: deleted_ts}``.
            A source from before deletions were recorded contributes none.
    """
    if not has_table(conn, "src", table):
        return
    key = quote_name(DELETED_KEY[table])
    quoted = quote_name(table)
    conn.execute('CREATE TEMP TABLE "_sync_known" (deleted_id TEXT PRIMARY KEY, deleted_ts REAL)')
    conn.executemany(
        'INSERT OR REPLACE INTO temp."_sync_known" VALUES (?, ?)',
        [(deleted_id, float(deleted_ts or 0.0)) for deleted_id, deleted_ts in known.items()],
    )
    # A deletion the target knows of travels again when the source's is
    # newer: the key was deleted once more after living again.
    conn.execute(
        f'INSERT INTO main.{quoted} ({key}, "deleted_ts")'
        f' SELECT s.{key}, s."deleted_ts" FROM src.{quoted} s'
        f' LEFT JOIN temp."_sync_known" x ON x.deleted_id = s.{key}'
        f' AND x.deleted_ts >= COALESCE(s."deleted_ts", 0)'
        f" WHERE s.{key} IS NOT NULL AND x.deleted_id IS NULL"
    )
    conn.execute('DROP TABLE temp."_sync_known"')


def _load_target_tasks(conn: sqlite3.Connection, tasks: dict[str, Any]) -> None:
    """Load the manifest's tasks into a temporary table the extract joins against.

    Args:
        conn: Connection to the delta database, inside its transaction.
        tasks: Manifest entries ``{task_id: highest seq or None}``; empty
            for a ``--full`` sync.
    """
    conn.execute(
        'CREATE TEMP TABLE "_sync_have" (task_id TEXT PRIMARY KEY, high_seq INTEGER)'
    )
    conn.executemany(
        'INSERT OR REPLACE INTO temp."_sync_have" VALUES (?, ?)', list(tasks.items())
    )


def _extract_tasks(conn: sqlite3.Connection) -> None:
    """Copy the task rows whose id the target does not have into the delta.

    Task ids are unique and a finished task's row is never modified, so
    an id the target already holds identifies a row that is already
    there in full and never has to travel; an id the target deleted
    must not travel either, unless the row is younger than the deletion
    (a reused id is a new task).  A row with a NULL id cannot be matched
    across databases and would be duplicated on every run, so such rows
    are skipped.

    Args:
        conn: Connection to the delta database with the source attached
            and the target's tasks and deletions loaded by
            :func:`_load_target_tasks` and :func:`_load_target_deletions`.
    """
    columns = table_columns(conn, "src", TASK_TABLE)
    require_columns(columns, ("id",), f"{TASK_TABLE} in the source database")
    table = quote_name(TASK_TABLE)
    names = ", ".join(quote_name(c) for c in columns)
    conn.execute(
        f"INSERT INTO main.{table} ({names})"
        f" SELECT {', '.join('s.' + quote_name(c) for c in columns)} FROM src.{table} s"
        ' LEFT JOIN temp."_sync_have" w ON w.task_id = s."id"'
        + _target_deletion_join("s", columns)
        + ' WHERE s."id" IS NOT NULL AND w.task_id IS NULL AND x.task_id IS NULL'
    )


def host_name() -> str:
    """Return this host's short name, as ``history_columns.host_name`` spells it."""
    return socket.gethostname().strip().split(".")[0] or "localhost"


def _stamp_origin(conn: sqlite3.Connection) -> None:
    """Stamp the delta's task rows that ran on the source machine with its host name.

    A row whose ``machine`` is empty ran on the machine whose database
    it comes from, this one; a row already stamped came here from a
    third machine and keeps that machine's name.  A source from before
    the column existed gets it in the delta, so the target learns where
    its rows ran whatever release the source runs.

    Args:
        conn: Connection to the delta database, its task rows extracted.
    """
    table = quote_name(TASK_TABLE)
    if ORIGIN_COLUMN not in table_columns(conn, "main", TASK_TABLE):
        conn.execute(f"ALTER TABLE main.{table} ADD COLUMN {ORIGIN_COLUMN} TEXT DEFAULT ''")
    conn.execute(
        f"UPDATE main.{table} SET {ORIGIN_COLUMN} = ? WHERE COALESCE({ORIGIN_COLUMN}, '') = ''",
        (host_name(),),
    )


def _extract_events(conn: sqlite3.Connection) -> None:
    """Copy the events the target is missing into the delta database.

    Events are append-only with increasing ``seq``, so the target lacks
    exactly the events above the highest ``seq`` it reported for a task,
    and every event of a task it reported no events for -- unless it
    deleted the task and holds it no more: those events must not come
    back (whether a task it still holds is the one the events are of is
    the merge's question, :func:`_merge_events`).  Both are found
    by seeking the source's ``(task_id, seq)`` index once per task; no
    event the target already has is ever read, nor is the events table
    scanned.  Events whose ``task_id`` has no ``task_history`` row are
    never looked at: the column references that table.  When each task
    whose events were copied began goes into :data:`EVENT_TASKS_TABLE`.

    Args:
        conn: Connection to the delta database with the source attached
            and the target's tasks loaded by :func:`_load_target_tasks`.
    """
    columns = table_columns(conn, "src", EVENT_TABLE)
    require_columns(columns, ("task_id", "seq"), f"{EVENT_TABLE} in the source database")
    rowid_alias = rowid_alias_column(conn, "src", EVENT_TABLE)
    copied = [c for c in columns if c != rowid_alias]
    table = quote_name(EVENT_TABLE)
    tasks = quote_name(TASK_TABLE)
    task_columns = table_columns(conn, "src", TASK_TABLE)
    insert = (
        f"INSERT INTO main.{table} ({', '.join(quote_name(c) for c in copied)})"
        f" SELECT {', '.join('s.' + quote_name(c) for c in copied)}"
    )
    # CROSS JOIN pins the loop order: tasks on the outside, one index seek
    # into the events on the inside.
    conn.execute(
        f"{insert} FROM src.{tasks} t"
        ' LEFT JOIN temp."_sync_have" w ON w.task_id = t."id"'
        + _target_deletion_join("t", task_columns)
        + f' CROSS JOIN src.{table} s ON s."task_id" = t."id"'
        " WHERE w.high_seq IS NULL AND (w.task_id IS NOT NULL OR x.task_id IS NULL)"
        ' AND s."seq" IS NOT NULL'
    )
    conn.execute(
        f'{insert} FROM temp."_sync_have" w'
        f' CROSS JOIN src.{table} s ON s."task_id" = w.task_id AND s."seq" > w.high_seq'
        " WHERE w.high_seq IS NOT NULL AND EXISTS"
        f' (SELECT 1 FROM src.{tasks} t WHERE t."id" = w.task_id)'
    )
    conn.execute(
        f'INSERT INTO main.{quote_name(EVENT_TASKS_TABLE)} ("id", "timestamp")'
        f' SELECT t."id", {_started("t", task_columns)} FROM src.{tasks} t'
        f' WHERE t."id" IN (SELECT "task_id" FROM main.{table})'
    )
    _warn_on_duplicate_event_keys(conn)


def _warn_on_duplicate_event_keys(conn: sqlite3.Connection) -> None:
    """Warn when the extracted events repeat a ``(task_id, seq)`` key.

    Such rows cannot be told apart by a sync, so the target keeps
    whichever of them its own constraints allow.

    Args:
        conn: Connection to the delta database.
    """
    duplicates = conn.execute(
        f"SELECT COUNT(*) FROM (SELECT 1 FROM main.{quote_name(EVENT_TABLE)}"
        ' GROUP BY "task_id", "seq" HAVING COUNT(*) > 1)'
    ).fetchone()[0]
    if duplicates:
        print(
            f"warning: the source has {duplicates} (task_id, seq) pair(s) shared by"
            " more than one event row",
            file=sys.stderr,
        )


# --------------------------------------------------------------------------
# phase 3: merge the delta into the target
# --------------------------------------------------------------------------


def phase_merge(path: str, args: list[str], inp: BinaryIO, out: BinaryIO) -> None:
    """Merge a gzipped delta database into the target and report counts.

    Args:
        path: Target database path.
        args: ``commit`` or ``rollback``; committing is the default.
        inp: Gzipped delta database from :func:`phase_extract`.
        out: Destination binary stream for the JSON statistics.
    """
    commit = not args or args[0] == "commit"
    delta_path = temp_path(".db")
    try:
        read_file_gz(inp, delta_path)
        stats = _apply_delta(path, delta_path, commit)
    finally:
        _unlink(delta_path)
    out.write(json.dumps(stats).encode("utf-8"))
    out.flush()


def _apply_delta(target_path: str, delta_path: str, commit: bool) -> dict[str, Any]:
    """Insert every row of a delta database into the target database.

    Args:
        target_path: Target database path.
        delta_path: Path of the plain (unzipped) delta database.
        commit: When False the merge is rolled back after counting the
            rows it would have changed, which is how ``--dry-run``
            reports exactly what a real run would do.

    Returns:
        Counts of the task rows and event rows inserted and of the chat
        summary rows recomputed, the columns added to each table
        (``columns_added``, ``{table: [name, ...]}``) and the task
        columns whose older rows were completed (``columns_completed``).
    """
    conn = open_db(target_path)
    try:
        conn.execute("ATTACH DATABASE ? AS delta", (delta_path,))
        for table in (TASK_TABLE, EVENT_TABLE):
            table_columns(conn, "delta", table)  # both tables must exist
        conn.execute("BEGIN IMMEDIATE")
        try:
            columns_added = {
                table: add_missing_columns(conn, table) for table in (TASK_TABLE, EVENT_TABLE)
            }
            deletions_recorded = _record_deletions(conn)
            _spread_deletions(conn)
            tasks_inserted = _merge_tasks(conn)
            events_inserted = _merge_events(conn)
            columns_completed = _complete_tasks(
                conn, columns_added[TASK_TABLE], tasks_inserted
            )
            tasks_deleted, emptied_chats = _apply_deletions(conn)
            chats_refreshed = _merge_chats(conn, emptied_chats)
            _merge_owners(conn)
            conn.execute("COMMIT" if commit else "ROLLBACK")
        except BaseException as exc:
            if conn.in_transaction:  # not after an I/O error: SQLite has rolled back by itself
                conn.execute("ROLLBACK")
            if isinstance(exc, sqlite3.OperationalError) and "readonly" in str(exc):
                raise SyncError(
                    f"cannot write to {target_path}: {exc}. Even a dry run needs"
                    " write access: it performs the merge and rolls it back"
                ) from exc
            raise
        conn.execute("DETACH DATABASE delta")
    finally:
        conn.close()
    return {
        "tasks_inserted": tasks_inserted,
        "events_inserted": events_inserted,
        "deletions_recorded": deletions_recorded,
        "tasks_deleted": tasks_deleted,
        "chats_refreshed": chats_refreshed,
        "columns_added": columns_added,
        "columns_completed": columns_completed,
    }


def _record_deletions(conn: sqlite3.Connection) -> int:
    """Record the delta's deletions in the target's own tombstone tables.

    The tables are created on a target from before they existed.  They
    are recorded before any row is merged, so that the rows merged next
    can be checked against every deletion the target knows of --
    including a ``--full`` sync's, whose extract could not leave the
    deleted rows out.

    Args:
        conn: Target connection with the delta attached as ``delta``.

    Returns:
        The number of deletions recorded (tasks and chats together).
    """
    recorded = 0
    for table, ddl in DELETED_DDL.items():
        conn.execute(ddl.format(schema="main"))
        if not has_table(conn, "delta", table):
            continue
        key = quote_name(DELETED_KEY[table])
        quoted = quote_name(table)
        # A key deleted again after living again carries a newer moment,
        # which the comparisons downstream need; an older one is never
        # let lower what the target recorded.
        recorded += conn.execute(
            f'INSERT INTO main.{quoted} ({key}, "deleted_ts")'
            f' SELECT {key}, "deleted_ts" FROM delta.{quoted} WHERE {key} IS NOT NULL'
            f' ON CONFLICT({key}) DO UPDATE SET "deleted_ts" = excluded."deleted_ts"'
            ' WHERE excluded."deleted_ts" > "deleted_ts"'
        ).rowcount
    return recorded


def _spread_deletions(conn: sqlite3.Connection) -> None:
    """Record as deleted every task that a recorded deletion takes with it.

    The rule is ``carry_over_tables.spread_deletions``, which a database
    replaced wholesale goes by as well: a task row of the delta or of
    the target older than the deletion of its chat, and the sub-tasks of
    a deleted task, have no record of their own when the deleting
    machine had never seen them, and get one here.  The merge then keeps
    such a row out and :func:`_apply_deletions` removes it, like any
    other deleted task.

    Args:
        conn: Target connection with the delta attached as ``delta``,
            the delta's deletions recorded.
    """
    columns = {
        schema: set(table_columns(conn, schema, TASK_TABLE)) for schema in ("delta", "main")
    }
    if "parent_task_id" in columns["delta"]:
        # The delta's table came without the source's indexes; without this
        # one every level would read all its rows to find a few sub-tasks.
        conn.execute(
            'CREATE INDEX IF NOT EXISTS delta."_sync_sub_tasks"'
            f' ON {quote_name(TASK_TABLE)} ("parent_task_id")'
        )
    _shipped_module("carry_over_tables").spread_deletions(conn, columns)


def _started(alias: str, columns: Collection[str]) -> str:
    """Return the SQL for when a task row began: 0 in a table without a ``timestamp``.

    Args:
        alias: Alias of the task row in the surrounding statement.
        columns: The columns that row has.
    """
    return f'COALESCE({alias}."timestamp", 0)' if "timestamp" in columns else "0"


def _deleted_task_filter(alias: str, columns: set[str]) -> str:
    """Return the SQL condition that a task row is one a deletion applies to.

    A row is doomed by a tombstone with its id unless the row is younger
    than the deletion (a reused id is a new task).

    Args:
        alias: Alias of the task row in the surrounding statement.
        columns: The columns that row has; its ``timestamp``, where
            there is one, dates it.

    Returns:
        A condition in terms of *alias* and ``main.deleted_tasks``.
    """
    return (
        f"EXISTS (SELECT 1 FROM main.{quote_name(DELETED_TABLE)} d"
        f' WHERE d."id" = {alias}."id" AND d."deleted_ts" > {_started(alias, columns)})'
    )


def _apply_deletions(conn: sqlite3.Connection) -> tuple[int, list[str]]:
    """Carry out every deletion the target records on the rows it holds.

    Every task whose id is in ``deleted_tasks`` -- whichever machine
    deleted it, whenever the deletion arrived -- is deleted as the web
    app would have deleted it: its events first, then its row.  Spared
    are a row younger than its deletion (a reused id is a new task) and
    the row of a task that is still running here -- one still carrying
    the placeholder the web app writes at a task's start, or one without
    it whose task wrote an event in the last :data:`RUNNING_WINDOW`
    seconds (the heartbeat ``running_tasks.py`` goes by).  The web app
    rewrites such a row when the task ends, and deleting it from under
    the running agent would lose what it writes next; the deletion waits
    for the next sync.  A share of a deleted task in full mode ends
    what it allowed its grantee, as in the web app
    (``carry_over_tables.end_follow_up_shares``), before the task's row
    goes: its chat is read from that row.

    Args:
        conn: Target connection, its rows and deletions already merged.

    Returns:
        The number of task rows deleted and the ids of the chats that
        lost a listable task (a sub-agent's row is no part of what its
        chat's summary row says, here as in the web app).
    """
    columns = set(table_columns(conn, "main", TASK_TABLE))
    spared = []
    if "result" in columns:
        spared.append(f"COALESCE(t.\"result\", '') = '{UNFINISHED_RESULT}'")
    if "timestamp" in set(table_columns(conn, "main", EVENT_TABLE)):
        ended = 'COALESCE(t."end_ts", 0) <= 0' if "end_ts" in columns else "1"
        spared.append(
            f"({ended} AND EXISTS (SELECT 1 FROM main.{quote_name(EVENT_TABLE)} e"
            f' WHERE e."task_id" = t."id" AND e."timestamp" > {time.time() - RUNNING_WINDOW!r}))'
        )
    listable = (
        "(t.\"parent_task_id\" IS NULL OR t.\"parent_task_id\" = '')"
        if "parent_task_id" in columns
        else "1"
    )
    chat = f'CASE WHEN {listable} THEN t."chat_id" END' if "chat_id" in columns else "NULL"
    tasks = quote_name(TASK_TABLE)
    # Driven by the tombstones, not by the task table: the planner would
    # otherwise test "still running here" -- a walk over the task's
    # events -- for every task in the target (tens of seconds on a
    # database of millions of events) before looking at the handful of
    # deletions, which is the selective side of the question.
    conn.execute(
        f'CREATE TEMP TABLE "_sync_doomed" AS SELECT t."id" AS id, {chat} AS chat_id'
        f" FROM main.{quote_name(DELETED_TABLE)} d"
        f' JOIN main.{tasks} t ON t."id" = d."id" WHERE d."deleted_ts" > {_started("t", columns)}'
        + ("".join(f" AND NOT {condition}" for condition in spared))
    )
    chats = [
        str(row[0])
        for row in conn.execute(
            'SELECT DISTINCT chat_id FROM temp."_sync_doomed"'
            " WHERE chat_id IS NOT NULL AND chat_id != ''"
        )
    ]
    _shipped_module("carry_over_tables").end_follow_up_shares(
        conn, "main", 's."object_id" IN (SELECT id FROM temp."_sync_doomed")'
    )
    conn.execute(
        f'DELETE FROM main.{quote_name(EVENT_TABLE)} WHERE "task_id" IN'
        ' (SELECT id FROM temp."_sync_doomed")'
    )
    removed = conn.execute(
        f'DELETE FROM main.{tasks} WHERE "id" IN (SELECT id FROM temp."_sync_doomed")'
    ).rowcount
    conn.execute('DROP TABLE temp."_sync_doomed"')
    return removed, chats


def _merge_tasks(conn: sqlite3.Connection) -> int:
    """Insert the delta's task rows the target does not already have.

    Task ids are unique and a task row is immutable once created, so an
    id that is already in the target denotes the very same row and the
    incoming copy is simply skipped; the target's rows are never updated.
    Only the columns the delta carries are written: a column the target
    gained in a later release than the source runs keeps its declared
    default for the incoming rows (see :func:`_complete_tasks`).

    Args:
        conn: Target connection with the delta attached as ``delta``.

    Returns:
        The number of task rows inserted.
    """
    columns = shared_columns(conn, TASK_TABLE)
    require_columns(columns, ("id",), f"{TASK_TABLE} in the target database")
    table = quote_name(TASK_TABLE)
    names = ", ".join(quote_name(c) for c in columns)
    # A task the target deleted stays deleted: the extract leaves such rows
    # out when it knows of the deletion, and a ``--full`` sync does not.
    doomed = _deleted_task_filter("s", set(columns))
    sql = (
        f"INSERT INTO main.{table} ({names})"
        f' SELECT {names} FROM delta.{table} s WHERE "id" IS NOT NULL AND NOT {doomed}'
        ' ON CONFLICT("id") DO NOTHING'
    )
    inserted = conn.execute(sql).rowcount
    if ORIGIN_COLUMN in columns:
        # A row that ran on this very machine (it went out and came back
        # through a third database) is one of this database's own again.
        conn.execute(
            f"UPDATE main.{table} SET {ORIGIN_COLUMN} = '' WHERE {ORIGIN_COLUMN} = ?"
            f" AND id IN (SELECT id FROM delta.{table})",
            (host_name(),),
        )
    return inserted


def _merge_events(conn: sqlite3.Connection) -> int:
    """Insert delta events the target does not already have.

    Rows are matched on ``(task_id, seq)`` rather than on ``events.id``,
    which is a per-database rowid.  When the target has a unique index on
    that pair, the duplicates are skipped by an ``ON CONFLICT`` clause
    naming it, which is a single pass over the delta; otherwise an
    anti-join filters them out.  Either way a repeated merge is a no-op
    and a genuine constraint violation still aborts the transaction
    instead of quietly dropping rows.

    A task that takes events is marked ``has_events``, as the web app
    marks it with its first event and offers its replay by: the row may
    have been here before its events, or come from a source without the
    column.

    Args:
        conn: Target connection with the delta attached as ``delta``.

    Returns:
        The number of event rows inserted.
    """
    columns = shared_columns(conn, EVENT_TABLE)
    require_columns(
        columns, ("task_id", "seq"), f"{EVENT_TABLE} in the target database"
    )
    rowid_alias = rowid_alias_column(conn, "main", EVENT_TABLE)
    copied = [c for c in columns if c != rowid_alias]
    table = quote_name(EVENT_TABLE)
    tasks = quote_name(TASK_TABLE)
    task_columns = set(table_columns(conn, "main", TASK_TABLE))
    event_tasks = f"delta.{quote_name(EVENT_TASKS_TABLE)}"
    # Under a reused id the target may hold another task than the one the
    # events are of.  Two rows that began at different moments are two
    # tasks (a row keeps its ``timestamp`` wherever it is copied); where one
    # of them cannot say when it began, a deletion that applies to one row
    # only tells them apart.  The last recorded deletion alone does not: an
    # id deleted twice has two tasks older than it.
    theirs, ours = 's."timestamp"', _started("t", task_columns)
    theirs_deleted = _deleted_task_filter("s", {"timestamp"})
    ours_deleted = _deleted_task_filter("t", task_columns)
    another_task = (
        f'SELECT s."id" FROM {event_tasks} s JOIN main.{tasks} t ON t."id" = s."id"'
        f" WHERE CASE WHEN {theirs} > 0 AND {ours} > 0 THEN {theirs} != {ours}"
        f" ELSE {theirs_deleted} != {ours_deleted} END"
    )
    # The events of a task the target deleted and does not hold stay out
    # (their row was left out by _merge_tasks); a task the target still
    # holds takes its new events, whatever becomes of it next.
    sql = (
        f"INSERT INTO main.{table}"
        f" ({', '.join(quote_name(c) for c in copied)})"
        f" SELECT {', '.join('d.' + quote_name(c) for c in copied)}"
        f" FROM delta.{table} d"
        f' WHERE (EXISTS (SELECT 1 FROM main.{tasks} t WHERE t."id" = d."task_id")'
        f' OR NOT EXISTS (SELECT 1 FROM main.{quote_name(DELETED_TABLE)} x'
        f' WHERE x."id" = d."task_id")) AND d."task_id" NOT IN ({another_task})'
    )
    if _has_unique_event_key(conn):
        sql += ' ON CONFLICT("task_id", "seq") DO NOTHING'
    else:
        sql += (
            f" AND NOT EXISTS (SELECT 1 FROM main.{table} t"
            ' WHERE t."task_id" = d."task_id" AND t."seq" = d."seq")'
        )
    inserted = conn.execute(sql).rowcount
    if "has_events" in task_columns:
        conn.execute(
            f'UPDATE main.{tasks} SET "has_events" = 1 WHERE COALESCE("has_events", 0) = 0'
            f' AND "id" IN (SELECT "id" FROM {event_tasks}) AND EXISTS'
            f' (SELECT 1 FROM main.{table} e WHERE e."task_id" = main.{tasks}."id")'
        )
    return inserted


def _merge_chats(conn: sqlite3.Connection, emptied_chats: list[str]) -> int:
    """Recompute the target's summary row of every chat whose tasks just changed.

    The delta's task rows name the chats whose ``task_history`` just
    gained rows on the target (the few rows the target already had,
    skipped by :func:`_merge_tasks`, cost one harmless recomputation),
    and *emptied_chats* the chats that just lost a listable task to a
    deletion.  Each such chat's ``chat_summaries`` row is rebuilt from
    the target's merged tasks by the web app's own code, so it is exactly
    what the app would have written had those tasks finished here; chats whose
    tasks did not change keep their rows.  A chat the user deleted (in
    ``deleted_chats``) loses its row, as it did on the machine that
    deleted it, once none of its tasks is left -- a chat that merely
    lost a task keeps its row and, with it, the title the user gave it
    (what the row said of the tasks it lost goes with them, as in the
    web app), and so does a chat started again after its deletion.
    Sub-agent rows do not count: the summary is computed from the chat's
    listable tasks only.  A target without the table (or from before
    tasks carried a chat) gets no rows.

    Args:
        conn: Target connection with the delta attached as ``delta``.
        emptied_chats: Ids of the chats :func:`_apply_deletions` removed
            listable tasks from.

    Returns:
        The number of chat summary rows recomputed or dropped.
    """
    if not has_table(conn, "main", CHAT_TABLE):
        return 0
    require_columns(
        table_columns(conn, "main", CHAT_TABLE),
        ("chat_id", "summary", "last_launched"),
        f"{CHAT_TABLE} in the target database",
    )
    if not {"chat_id", "parent_task_id", "start_ts", "end_ts"} <= set(
        table_columns(conn, "main", TASK_TABLE)
    ):
        return 0
    chat_ids = _merged_chats(conn)
    chat_ids += [chat_id for chat_id in emptied_chats if chat_id not in chat_ids]
    # A target from before the columns existed gets them here, as the
    # daemon adds them when it opens the database.
    columns = _shipped_module("history_columns")
    columns.add_missing_columns(conn, CHAT_TABLE, columns.ADDED_SUMMARY_COLUMNS)
    chats = quote_name(CHAT_TABLE)
    # The recomputation leaves a chat with no listable task alone: what its
    # row says of the tasks it lost is cleared first, as the web app does.
    conn.executemany(
        f"UPDATE main.{chats} SET summary = '', last_launched = 0, last_finished = 0"
        " WHERE chat_id = ?",
        [(chat_id,) for chat_id in emptied_chats],
    )
    summaries = _shipped_module("chat_summary")
    for chat_id in chat_ids:
        summaries.upsert_chat_summary(conn, chat_id)
    # A chat started again after its deletion (the newest launch its row
    # records, in milliseconds, is younger than the deletion) is a new chat
    # with the old id, and keeps its row.
    deleted = (
        f"EXISTS (SELECT 1 FROM main.{quote_name(DELETED_CHATS_TABLE)} d"
        f' WHERE d."chat_id" = {chats}."chat_id"'
        f' AND d."deleted_ts" * 1000 > COALESCE({chats}."last_launched", 0))'
        f" AND NOT EXISTS (SELECT 1 FROM main.{quote_name(TASK_TABLE)} t"
        f' WHERE t."chat_id" = {chats}."chat_id")'
    )
    dropped = {
        row[0] for row in conn.execute(f'SELECT "chat_id" FROM main.{chats} WHERE {deleted}')
    }
    conn.execute(f"DELETE FROM main.{chats} WHERE {deleted}")
    return len(dropped.union(chat_ids))


def _merged_chats(conn: sqlite3.Connection) -> list[str]:
    """Return the ids of the chats that hold a listable task the delta brought.

    The target's merged rows are asked, not the delta's: a source from
    before ``parent_task_id`` lacks the column.

    Args:
        conn: Target connection with the delta attached as ``delta``,
            the delta's task rows merged; the target's ``task_history``
            has ``chat_id`` and ``parent_task_id``.
    """
    # CROSS JOIN pins the loop order: one seek per delta row.
    return [
        row[0]
        for row in conn.execute(
            f'SELECT DISTINCT t."chat_id" FROM delta.{quote_name(TASK_TABLE)} d'
            f' CROSS JOIN main.{quote_name(TASK_TABLE)} t ON t."id" = d."id"'
            ' WHERE t."chat_id" IS NOT NULL AND t."chat_id" != \'\''
            ' AND (t."parent_task_id" IS NULL OR t."parent_task_id" = \'\')'
        )
    ]


def _merge_owners(conn: sqlite3.Connection) -> None:
    """Keep what the target records of its chats' owners and shares in step with its tasks.

    ``chat_owners`` says whose each chat is -- the user of its first
    task -- and the daemon takes the table to hold a row for every
    chat.  A chat that just received a task gets its row here by the
    daemon's own rule (``history_columns.record_chat_owners``: the user
    of the oldest listable task the target holds of it; a chat that has
    a row keeps it).  A target without the table gets none: the daemon
    that creates the table works out the row of every chat.  A task or
    a chat the merge deleted takes its shares, and the chat its owner
    row, with it (``carry_over_tables.forget_deleted``).

    Args:
        conn: Target connection with the delta attached as ``delta``,
            its rows merged and its deletions carried out.
    """
    columns = _shipped_module("history_columns")
    if has_table(conn, "main", columns.OWNER_TABLE) and {
        "chat_id", "parent_task_id", "timestamp", "user"
    } <= set(table_columns(conn, "main", TASK_TABLE)):
        columns.record_chat_owners(conn, _merged_chats(conn))
    _shipped_module("carry_over_tables").forget_deleted(conn)


def _complete_tasks(
    conn: sqlite3.Connection, columns_added: list[str], tasks_inserted: int
) -> list[str]:
    """Work out the task columns that some rows of the target were written without.

    Two kinds of row just landed in the target without a value of their
    own for a column: every row the target already held, for a column
    :func:`add_missing_columns` just gave it; and every row the delta
    brought, for a column the target has and the source's release did
    not.  Both got the column's declared default, which for a column
    like ``is_cron`` is a guess the daemon corrects when it adds the
    column itself -- so the daemon's own backfills
    (``kiss/agents/sorcar/history_columns.py``) run here for exactly
    those columns, and the target comes out as if the newer daemon had
    migrated it and recorded the rows.  Nothing runs when every row
    carried every column.

    Args:
        conn: Target connection with the delta attached as ``delta``,
            its task rows already merged.
        columns_added: Task columns the merge added to the target.
        tasks_inserted: Task rows the merge inserted.

    Returns:
        The names of the columns that were backfilled.
    """
    stale = set(columns_added)
    if tasks_inserted:
        stale |= set(table_columns(conn, "main", TASK_TABLE)) - set(
            table_columns(conn, "delta", TASK_TABLE)
        )
    if not stale:
        return []
    return list(_shipped_module("history_columns").complete_rows(conn, stale))


def _shipped_module(name: str) -> Any:
    """Load one of the files whose code this script runs (see ``SHIPPED_MODULES``).

    On a remote host the source arrives with this script, bound to the
    ``SHIPPED_SOURCES`` global by the ssh bootstrap; here it is read from
    the checkout this script is part of.  Either way the module is built
    from the text rather than imported, so it needs neither the package
    on ``sys.path`` nor anything installed.

    Args:
        name: Key of ``SHIPPED_MODULES``.

    Returns:
        The module.
    """
    shipped: dict[str, bytes] = globals().get("SHIPPED_SOURCES") or {}
    source = shipped.get(name) or _read_source(_shipped_module_path(name))
    module = types.ModuleType(name)
    exec(compile(source, os.path.basename(SHIPPED_MODULES[name]), "exec"), module.__dict__)
    return module


def _has_unique_event_key(conn: sqlite3.Connection) -> bool:
    """Report whether the target enforces unique ``(task_id, seq)`` pairs.

    Args:
        conn: Target connection.

    Returns:
        True when a unique index covers exactly ``(task_id, seq)``.
    """
    table = quote_name(EVENT_TABLE)
    for index in conn.execute(f"PRAGMA main.index_list({table})").fetchall():
        is_unique, is_partial = index[2], index[4] if len(index) > 4 else 0
        if not is_unique or is_partial:
            continue
        indexed = sorted(
            str(row[2])
            for row in conn.execute(
                f"PRAGMA main.index_info({quote_name(index[1])})"
            ).fetchall()
        )
        if indexed == ["seq", "task_id"]:
            return True
    return False


def _unlink(path: str) -> None:
    """Delete a file, ignoring a missing file.

    Args:
        path: File to remove.
    """
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass


PHASES = {
    PHASE_MANIFEST: phase_manifest,
    PHASE_EXTRACT: phase_extract,
    PHASE_MERGE: phase_merge,
}


# --------------------------------------------------------------------------
# driving the phases locally or over ssh
# --------------------------------------------------------------------------


class Runner:
    """Runs sync phases on the machine that owns each database."""

    def __init__(self, python: str, port: str | None, ssh_options: list[str]) -> None:
        """Configure how remote phases are launched.

        Args:
            python: Remote python interpreter command.
            port: ssh port, or None for the default.
            ssh_options: Extra ``-o`` options passed to ssh.
        """
        self.python = python
        self.port = port
        self.ssh_options = ssh_options

    def run(
        self, location: Location, phase: str, args: list[str], inp: str | None, out: str
    ) -> None:
        """Run one phase against a database, writing its output to a file.

        Args:
            location: Database the phase operates on.
            phase: One of the ``PHASE_*`` names.
            args: Extra string arguments for the phase.
            inp: Path of the phase's input stream, or None for no input.
            out: Path the phase's output stream is written to.

        Raises:
            SyncError: If a remote phase exits non-zero.
        """
        if location.is_remote:
            self._run_remote(location, phase, args, inp, out)
            return
        with open(out, "wb") as out_file:
            if inp is None:
                PHASES[phase](location.path, args, io.BytesIO(), out_file)
            else:
                with open(inp, "rb") as in_file:
                    PHASES[phase](location.path, args, in_file, out_file)

    def _run_remote(
        self, location: Location, phase: str, args: list[str], inp: str | None, out: str
    ) -> None:
        """Run one phase on a remote host through ssh.

        Args:
            location: Remote database the phase operates on.
            phase: One of the ``PHASE_*`` names.
            args: Extra string arguments for the phase.
            inp: Path of the phase's input stream, or None for no input.
            out: Path the phase's output stream is written to.

        Raises:
            SyncError: If ssh or the remote phase fails.
        """
        command = ["ssh", "-o", "BatchMode=yes"]
        for option in [*self.ssh_options, *SSH_DEADLINES]:
            command += ["-o", option]
        if self.port:
            command += ["-p", self.port]
        command += [str(location.host), self._remote_shell_command(location, phase, args)]
        with contextlib.ExitStack() as streams:
            out_file = streams.enter_context(open(out, "wb"))
            in_file: Any = subprocess.DEVNULL
            if inp:
                in_file = streams.enter_context(open(inp, "rb"))
            try:
                returncode, errors = self.run_ssh(command, in_file, out_file)
            except OSError as exc:
                raise SyncError(f"cannot run ssh: {exc}") from exc
        stderr = errors.decode("utf-8", "replace").strip()
        if returncode != 0:
            raise SyncError(
                f"{phase} failed on {location.host} (exit {returncode})"
                + (f": {stderr}" if stderr else "")
            )
        if stderr:
            print(f"[{location.host}] {stderr}", file=sys.stderr)

    def run_ssh(self, command: list[str], in_file: Any, out_file: Any) -> tuple[int, bytes]:
        """Run the ssh *command* of a remote phase to its end.

        The wait has no deadline but ssh's own (``SSH_DEADLINES``), which
        end a connection that cannot be made or has died, not a phase that
        hangs on a live one.  From a terminal, Ctrl-C ends ssh along with
        this script.  A caller without one overrides this method with a
        wait it can end (the sync agent does, ``ssh_peer.PeerRunner``).

        Args:
            command: The ssh command line.
            in_file: What ssh reads, as ``subprocess.run`` takes ``stdin``.
            out_file: The open file ssh writes the phase's output to.

        Returns:
            ssh's exit status and what it wrote to stderr.

        Raises:
            OSError: If ssh cannot be started.
        """
        done = subprocess.run(
            command, stdin=in_file, stdout=out_file, stderr=subprocess.PIPE, check=False
        )
        return done.returncode, done.stderr

    def _remote_shell_command(
        self, location: Location, phase: str, args: list[str]
    ) -> str:
        """Build the shell command that runs this script on a remote host.

        The script's own source and the modules of ``SHIPPED_MODULES``
        are shipped inline (:func:`_shipped_source`), so the remote machine
        needs nothing but a python interpreter.

        Args:
            location: Remote database the phase operates on.
            phase: One of the ``PHASE_*`` names.
            args: Extra string arguments for the phase.

        Returns:
            A single shell command string for ``ssh``.
        """
        shipped = ",".join(
            f"{name!r}:{_shipped_source(_shipped_module_path(name))}" for name in SHIPPED_MODULES
        )
        bootstrap = (
            f"import base64,zlib;SHIPPED_SOURCES={{{shipped}}};"
            f"exec({_shipped_source(_script_path())})"
        )
        parts = [self.python, "-c", bootstrap, phase, location.path, *args]
        return " ".join(shlex.quote(p) for p in parts)


def _script_path() -> str:
    """Return the path of this script's source file.

    Raises:
        SyncError: When running from exec'd text with no file behind it.
    """
    path = globals().get("__file__")
    if not path:
        raise SyncError("cannot locate this script's source for remote execution")
    return str(path)


def _shipped_module_path(name: str) -> str:
    """Return the path of a ``SHIPPED_MODULES`` module in the checkout this script is part of.

    Args:
        name: Key of ``SHIPPED_MODULES``.
    """
    return os.path.join(
        os.path.dirname(os.path.abspath(_script_path())), os.pardir, SHIPPED_MODULES[name]
    )


def _shipped_source(path: str) -> str:
    """Return the python expression that rebuilds a source file of this checkout on a host.

    The ssh bootstrap is one command-line argument, which Linux caps at
    128 KiB (``MAX_ARG_STRLEN``): base64 of the plain sources had come
    within 7 KB of the cap, so they travel compressed, a third of the size.

    Args:
        path: The file to read.
    """
    packed = base64.b64encode(zlib.compress(_read_source(path), 9)).decode("ascii")
    return f"zlib.decompress(base64.b64decode('{packed}'))"


def _read_source(path: str) -> bytes:
    """Read a source file of this checkout, for shipping to or running on a host.

    Args:
        path: The file to read.

    Returns:
        The bytes of the file.

    Raises:
        SyncError: If the file cannot be read.
    """
    try:
        with open(path, "rb") as handle:
            return handle.read()
    except OSError as exc:
        raise SyncError(f"cannot read {path}: {exc}") from exc


# --------------------------------------------------------------------------
# orchestration
# --------------------------------------------------------------------------


def synchronize(
    source: Location,
    target: Location,
    runner: Runner,
    full: bool = False,
    dry_run: bool = False,
    delta_edits: list[str | Callable[[str], None]] | None = None,
    target_manifest: str | None = None,
) -> dict[str, Any]:
    """Copy task and event rows from a source database into a target and refresh its chat summaries.

    Args:
        source: Database rows are read from; never modified.
        target: Database rows are written to.
        runner: Launches each phase locally or over ssh.
        full: Ship every source row instead of only the target's gaps.
        dry_run: Roll the merge back instead of committing it, so the
            target is left untouched but the reported counts are the ones
            a real run would apply.
        delta_edits: Edits run on this machine, in order, against the
            uncompressed delta before it is merged: shell commands with
            ``{}`` standing for the delta's path, or Python callables
            given the path (see :func:`edit_delta`).
        target_manifest: Path of a manifest of *target* taken earlier
            (the output of its manifest phase), used in place of taking
            one now (ignored with *full*).  A stale manifest only makes
            the delta carry rows the target has since gained, which the
            merge skips.

    Returns:
        Statistics with the compressed delta size, the rows inserted and
        the elapsed wall-clock seconds.

    Raises:
        SyncError: If source and target are the same database, or if any
            phase or delta edit fails.
    """
    if (source.host, source.path) == (target.host, target.path):
        raise SyncError("source and target are the same database")
    started = time.monotonic()
    temporary: list[str] = []
    try:
        delta_path = _track(temporary, ".db.gz")
        stats_path = _track(temporary, ".json")
        if target_manifest and not full:
            manifest_path = target_manifest
        else:
            manifest_path = _track(temporary, ".json.gz")
            if full:
                with open(manifest_path, "wb") as handle:
                    write_json_gz({}, handle)
            else:
                runner.run(target, PHASE_MANIFEST, [], None, manifest_path)
        runner.run(source, PHASE_EXTRACT, [], manifest_path, delta_path)
        if delta_edits:
            edit_delta(delta_path, delta_edits)
        commit = "rollback" if dry_run else "commit"
        runner.run(target, PHASE_MERGE, [commit], delta_path, stats_path)
        with open(stats_path, "rb") as handle:
            raw = handle.read()
        if not raw:
            raise SyncError("the merge phase produced no result")
        stats: dict[str, Any] = {"delta_bytes": os.path.getsize(delta_path)}
        stats.update(json.loads(raw.decode("utf-8")))
    except sqlite3.Error as exc:
        raise SyncError(str(exc)) from exc
    finally:
        for path in temporary:
            _unlink(path)
    stats["seconds"] = round(time.monotonic() - started, 2)
    stats["dry_run"] = dry_run
    return stats


def local_shell_quote(arg: str) -> str:
    """Quote *arg* for the shell ``subprocess.run(..., shell=True)`` uses on this machine.

    That is ``/bin/sh`` everywhere but Windows, where it is ``cmd.exe``:
    it knows nothing of POSIX single quotes, and ``&``, ``|``, ``<``,
    ``>`` and ``^`` are literal only inside double quotes.  A file name
    cannot contain a double quote on Windows, so a word that does (not a
    path) gets the C runtime's quoting instead.

    Args:
        arg: The word to quote.

    Returns:
        *arg* quoted as one shell word.
    """
    if os.name != "nt":
        return shlex.quote(arg)
    if '"' in arg:
        return subprocess.list2cmdline([arg])
    return f'"{arg}"'


def edit_delta(delta_gz: str, commands: list[str | Callable[[str], None]]) -> None:
    """Run edits against the delta between the extract and the merge.

    The delta is unpacked to a temporary file, every edit is run in
    order -- a shell command with ``{}`` replaced by that file's
    (shell-quoted) path, or a Python callable given the path -- and the
    result is packed again in place of the original.  The commands
    inherit this process's standard streams.  A command that exits
    non-zero stops the sync before anything is merged.

    Args:
        delta_gz: Path of the gzipped delta database; rewritten.
        commands: Shell commands naming the delta as ``{}``, or callables.

    Raises:
        SyncError: If a command exits non-zero.
    """
    plain = temp_path(".db")
    try:
        with open(delta_gz, "rb") as inp:
            read_file_gz(inp, plain)
        for command in commands:
            if callable(command):
                command(plain)
                continue
            shell_command = command.replace("{}", local_shell_quote(plain))
            done = subprocess.run(shell_command, shell=True, check=False)
            if done.returncode != 0:
                raise SyncError(f"delta edit exited with {done.returncode}: {command}")
        with open(delta_gz, "wb") as out:
            write_file_gz(plain, out)
    finally:
        _unlink(plain)


def _track(paths: list[str], suffix: str) -> str:
    """Create a temporary file and remember it for later cleanup.

    Args:
        paths: List every created path is appended to.
        suffix: File name suffix.

    Returns:
        Path of the new empty file.
    """
    path = temp_path(suffix)
    paths.append(path)
    return path


def format_stats(source: Location, target: Location, stats: dict[str, Any]) -> str:
    """Render sync statistics as one human-readable line.

    Args:
        source: Source location.
        target: Target location.
        stats: Result of :func:`synchronize`.

    Returns:
        A single summary line.
    """
    chats = stats.get("chats_refreshed", 0)
    deleted = stats.get("tasks_deleted", 0)
    if stats["dry_run"]:
        applied = (
            f"would add {stats['tasks_inserted']} task row(s)"
            f" and {stats['events_inserted']} event row(s)"
            + (f", delete {deleted} task row(s)" if deleted else "")
            + f" and refresh {chats} chat summary row(s)"
        )
    else:
        applied = (
            f"{stats['tasks_inserted']} task row(s) added,"
            f" {stats['events_inserted']} event row(s) added,"
            + (f" {deleted} task row(s) deleted," if deleted else "")
            + f" {chats} chat summary row(s) refreshed"
        )
    schema = [
        f"column(s) {', '.join(names)} {'would be ' if stats['dry_run'] else ''}added to {table}"
        for table, names in (stats.get("columns_added") or {}).items()
        if names
    ]
    completed = stats.get("columns_completed") or []
    if completed:
        schema.append(
            f"{', '.join(completed)} {'would be ' if stats['dry_run'] else ''}worked out"
            " for the rows written without"
        )
    if schema:
        applied += "; " + "; ".join(schema)
    return (
        f"{source} -> {target}: {applied}"
        f" [delta {stats['delta_bytes'] / 1024:.1f} KiB,"
        f" {stats['seconds']}s]"
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser.

    Returns:
        The configured argument parser.
    """
    parser = argparse.ArgumentParser(
        prog="sync_db",
        description=(
            "One-way sync of the task_history and events tables of history.db-shaped "
            "SQLite databases, recomputing the target's chat_summaries rows of the "
            "chats that received tasks. SOURCE and TARGET are "
            "unix paths, optionally prefixed with user@host: for a "
            "database reachable over ssh."
        ),
    )
    parser.add_argument("source", help="[user@host:]/path/to/source.db (read only)")
    parser.add_argument("target", help="[user@host:]/path/to/target.db (updated)")
    parser.add_argument(
        "--full",
        action="store_true",
        help="ship every source row instead of only the target's gaps",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "report exactly what a real run would change and roll it back"
            " (the target must still be writable)"
        ),
    )
    parser.add_argument(
        "--edit-delta",
        dest="delta_edits",
        action="append",
        default=[],
        metavar="COMMAND",
        help=(
            "shell command run here against the uncompressed delta before it is"
            " merged, {} standing for the delta's path (repeatable, run in order;"
            " a non-zero exit stops the sync)"
        ),
    )
    parser.add_argument(
        "--python", default="python3", help="remote python interpreter (default: python3)"
    )
    parser.add_argument("--port", help="ssh port")
    parser.add_argument(
        "-o",
        dest="ssh_options",
        action="append",
        default=[],
        metavar="OPTION",
        help="extra ssh -o option (repeatable)",
    )
    parser.add_argument(
        "--quiet", action="store_true", help="only print the final summary line"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the synchronization or an internal remote phase.

    Args:
        argv: Command-line arguments; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit status: 0 on success, 1 on a synchronization error.
    """
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] in PHASES:
        return _run_phase_from_argv(args)
    options = build_parser().parse_args(args)
    try:
        source = Location(options.source)
        target = Location(options.target)
        if not options.quiet:
            print(f"syncing {source} -> {target} ...", file=sys.stderr)
        stats = synchronize(
            source,
            target,
            Runner(options.python, options.port, options.ssh_options),
            full=options.full,
            dry_run=options.dry_run,
            delta_edits=options.delta_edits,
        )
    except SyncError as exc:
        print(f"sync_db: {exc}", file=sys.stderr)
        return 1
    print(format_stats(source, target, stats))
    return 0


def _run_phase_from_argv(args: list[str]) -> int:
    """Execute one phase named on the command line, on stdin/stdout.

    This entry point is what the remote side of an ssh sync runs.

    Args:
        args: ``[phase, db_path, *phase_args]``.

    Returns:
        Process exit status: 0 on success, 1 on a synchronization error.
    """
    if len(args) < 2:
        print(f"sync_db: {args[0]} needs a database path", file=sys.stderr)
        return 1
    try:
        PHASES[args[0]](args[1], args[2:], sys.stdin.buffer, sys.stdout.buffer)
    except (SyncError, sqlite3.Error) as exc:
        print(f"sync_db: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
