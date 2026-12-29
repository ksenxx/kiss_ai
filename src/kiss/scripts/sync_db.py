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

A database is more than the file named on the command line.  Its
daemon keeps the events in a file of their own beside the history file
(``events.db`` beside ``history.db``; a database of an earlier release
holds them in the history file, and so does a delta), and moves the
chats nobody used for a month into an archive made of the same two
files (``history.old.db`` and ``events.old.db``).  The web app's
``db_files`` names the files, and every phase attaches the ones that
are there (``database_places``) and creates none.  The manifest lists
what TARGET holds in either place, so a task TARGET archived does not
travel again; the extract reads SOURCE's archive like its live files,
a row that is in both once; the merge writes TARGET's live files only.
The daemon copies a chat to its new place before it deletes it from the
old one, so the manifest and the extract read the four files as of one
moment (``_begin``): a chat on its way is then in one place or in both.
Only a user who may write the files can hold the daemon off for that
moment: one who may only read them can miss a chat on its way, until
the next run.
Of a task TARGET holds in its archive the merge inserts no row and
only the events above the archived ones, and a deletion is carried out
on the live rows: TARGET's daemon puts such a chat together again, or
deletes it from the archive, on its next pass over it
(``history_archive``).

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

What a finished task cost is the exception: its machine goes on
charging its row for what ends after it (a side call that outlives
its task, each further call of a day's row of the office's spend),
and a copy made before would say the earlier sum for good.  So the
manifest also says what each copy TARGET holds in its live files
cost, the delta names the rows of SOURCE that say more
(``task_totals``), and the merge raises those copies: ``tokens``,
``cost`` and ``steps`` each to the larger value, the split by model
(``model_costs``) with them.  Only a copy is raised, by the row of the
same machine: the row of a task that ran on TARGET's own machine is
that machine's record and no other database changes it, and nothing
is ever lowered.  A copy TARGET's own daemon charges on (a task it
holds the record of a remote sub-agent of, ``remote_subtasks``, and
the tasks above it) is left to that daemon, which would add the same
charge again.  What a machine recorded of its sub-agents on other
machines (``remote_subtasks``, ``remote_charges``) does not travel:
each is one daemon's account of what it has charged.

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

A machine that several people use keeps what each of them ran apart,
and so does a sync.  Its daemon leaves beside the history, in
``own-rows.json``, which of the task rows are its owner's: the
condition over the ``user`` column that its own readers filter by, and
the condition's parameters (``{"own": "AND ... ", "params": [...]}``).
Each phase reads the file beside the database it works on, so the rule
is that machine's own wherever the phase runs.  The rows it does not
name are somebody else's.  None of them is copied out, and none is
taken in: a row the merge is offered for somebody else is dropped from
the delta.  One that ran on that machine (its ``machine`` is empty) is
not listed in the manifest either, and no deletion that arrives
removes it: the deletion of such a task, or of a chat that is somebody
else's (``chat_owners``), is not recorded, and one that spreads to it
from a chat or a parent task is taken back.

A copy that an earlier release made of such a row is taken back.  The
extract names the ids of TARGET's manifest that somebody else than
SOURCE's owner ran on SOURCE (the table ``taken_back`` of the delta),
and the merge records them in a table of that name in TARGET and
removes each task there whose row says it ran elsewhere, as the web
app deletes a task, but without a record of a deletion, which would
travel back and remove the task where it ran.  A task that is out of
SOURCE's history because the key of its user is locked (the ids stay
in ``vault_items``) is named too, with SOURCE's host name: TARGET
gives up the copy that says it ran on that machine and passes the
name over otherwise, because what SOURCE holds locked may itself be a
copy of a task that ran on a third machine.  What a machine has
given up it does not take again, and it names it in turn to the
machines it syncs with, so the word reaches a copy on a machine that
never syncs with the one the task ran on.  A database with no
``own-rows.json`` beside it, or one whose condition is empty, is its
owner's alone and is synced as it always was.

A history that travels as a whole file is held to the same rule.
``scripts/sync-task-db.sh`` moves a snapshot where there is no database
to merge a delta into, and has ``--own-rows-only DATABASE COPY`` cut
the snapshot down first, on the machine that made it, to what a delta
carries of that history (``phase_own_rows``).  DATABASE is only read.
A snapshot is one file with the events inside, as a delta is and as an
earlier release wrote a database: a copy of the history file alone, of
a database that keeps its events apart, holds no event and is refused.

The remote side runs this very file through ``ssh <host> python3 -c
...``: the script and the four files it ships along with itself (the
web app's chat-summary, task-column and database-files code, and the
carry-over script) are stdlib-only and self-contained, so nothing has
to be installed on the remote machine beyond ``python3``.

Usage:
    uv run python -m kiss.scripts.sync_db SOURCE TARGET [OPTIONS]
    uv run python -m kiss.scripts.sync_db --own-rows-only DATABASE [COPY]

Options:
    --own-rows-only Say whose the rows of the history at DATABASE are, by
                    the rule beside it: ``one`` when all are its owner's,
                    else ``several``.  With COPY, a copy of that history
                    on the same machine, the copy is cut down to its
                    owner's tasks and what a delta carries with them,
                    and ``several`` is followed by the number of tasks
                    kept and the number taken out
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
                    deletions about to travel, ``event_tasks``, when
                    each task whose events travel began, and
                    ``taken_back``, the copies TARGET gives up), so a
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
import itertools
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
from typing import Any, BinaryIO, NamedTuple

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
# The keys of each tombstone table that a deletion arriving from another
# machine does not take: what somebody else than the target's owner ran or
# started on the target (``_note_others`` and ``_refuse`` fill the tables).
NOT_DELETED_FROM_ELSEWHERE = {
    DELETED_TABLE: 'SELECT id FROM temp."_sync_others" WHERE ran_here',
    DELETED_CHATS_TABLE: 'SELECT chat_id FROM temp."_sync_other_chats"',
}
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
# In the delta only: what the tasks of SOURCE cost where a copy TARGET holds
# says less (``_extract_totals``): ``id``, the machine the task ran on, the
# moment it began and the row's spend columns
# (``carry_over_tables.SPEND_COLUMNS``).
TOTALS_TABLE = "task_totals"
# The task column naming the machine a task ran on: '' on that machine's
# own database, its short host name on every database a sync copied the
# row into (see ``_stamp_origin``), so the CHATS panel there can say
# where the task ran.
ORIGIN_COLUMN = "machine"
# The file the daemon of a machine that several people use keeps beside its
# history: ``{"own": "AND ... ", "params": [...]}``, the condition over the
# ``user`` column that names the task rows of the machine's owner, as the
# daemon's own readers filter by it, and the condition's parameters.  What
# else the daemon keeps in the file is its own and is not read here.
OWN_ROWS_FILE = "own-rows.json"
# The ids of the tasks a history is to hold no copy of: in the delta, the
# ones SOURCE names to TARGET (``_extract_taken_back``); in a history, the
# ones it was named (``_take_back``), which it refuses and names in turn.
TAKEN_BACK_TABLE = "taken_back"
# What a history keeps of the things that are out of its tables while the
# key of their user is locked: one row each with its ``kind`` (``task`` for a
# task), its ``id`` and its ``user``.  The daemon of a machine that several
# people use writes it; ``_extract_taken_back`` reads the tasks in it.
HELD_TABLE = "vault_items"
# Where that daemon notes what its next sweep of the history file is to do,
# one row a note with its ``name`` and its ``value``: such a machine zeroes
# what the pages keep of rows that are gone, and the note ``whole`` has the
# sweep take every page.  ``_owe_sweep`` leaves it for a take-back.
SWEPT_TABLE = "vault_meta"
# How a merge that took copies back empties the log of the target's writes
# (``_empty_log``): so many tries of so many milliseconds each, with a pause
# between two.  A try waits for the programs that read the history just then
# and holds up the ones that write to it meanwhile, so it is short (the web
# app gives a write of its own half a minute), and the pause lets them write.
LOG_TRIES = 5
LOG_TRY_MS = 2000
LOG_PAUSE_SECONDS = 0.5
# The write locks of a database of several files, taken for the instant in
# which a read of it begins (``_begin``): how long they are waited for, in
# seconds; how many tries are made in a row, because a writer that begins
# its next transaction as soon as it has ended one leaves them free for a
# few microseconds; and the pause after such a run, the first one and the
# longest (each is twice the one before, and none outlasts the wait).
LOCK_WAIT_SECONDS = 60.0
LOCK_TRIES = 100
LOCK_PAUSE_SECONDS = 0.001
LOCK_PAUSE_MAX_SECONDS = 0.05
# The code of other files this script runs: the web app's chat-summary
# module and task-column module, the carry-over script, whose rule for what
# a deletion takes with it a merge applies too, and the module that names
# the files a database is made of (``database_places``).  All are
# stdlib-only; they are shipped to a remote host with this script (see
# ``_remote_shell_command``) and read from the checkout here.
SHIPPED_MODULES = {
    "chat_summary": os.path.join("agents", "sorcar", "chat_summary.py"),
    "history_columns": os.path.join("agents", "sorcar", "history_columns.py"),
    "carry_over_tables": os.path.join("scripts", "carry_over_tables.py"),
    "db_files": os.path.join("agents", "sorcar", "db_files.py"),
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
PHASE_OWN_ROWS = "_own_rows"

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


class Place(NamedTuple):
    """One pair of files of a database, by the names a connection knows them under.

    Attributes:
        history: Schema of the pair's history file, which holds ``task_history``.
        events: Schema that holds the pair's ``events`` table: *history*
            for a history file that keeps its events, else the pair's
            events file.  ``""`` for an archive that has no such table.
    """

    history: str
    events: str


def database_places(conn: sqlite3.Connection, schema: str, path: str) -> list[Place]:
    """Attach the other files of the database *conn* knows as *schema* and say where its rows are.

    A database is a history file, an events file beside it unless the
    history file keeps the events itself, and an archive of the same
    make where its daemon moved old chats out (see the module
    docstring; ``db_files`` names the files).  Each file is opened as
    :func:`existing_db_uri` opens one, so none is created: a file that
    is not there is no part of the database.

    Args:
        conn: Connection opened with ``uri=True``, outside a transaction.
        schema: Name of the history file on *conn*: ``main`` or an
            attached alias.  Its events file is attached as
            ``<schema>_events``, the archive's two files as
            ``<schema>_old`` and ``<schema>_old_events``.
        path: Path of the history file.

    Returns:
        The live pair, then the archive pair of a database that has
        one.  A live pair without an ``events`` table anywhere names
        *schema* as its holder, so that the first look at the table
        says which database lacks it.
    """
    files = _shipped_module("db_files")
    path = os.path.abspath(os.path.expanduser(path))
    live = Place(schema, _events_schema(conn, files, schema, path) or schema)
    return [live, *_archive_place(conn, files, schema, path)]


def _archive_place(conn: sqlite3.Connection, files: Any, schema: str, path: str) -> list[Place]:
    """Attach the archive of the history file *conn* knows as *schema*, if it has one.

    Args:
        conn: Connection opened with ``uri=True``, outside a transaction.
        files: The ``db_files`` module.
        schema: Name of the history file on *conn*.
        path: Absolute path of the history file.

    Returns:
        The archive pair, in a list.  The list is empty for a history
        that stays one file, and where there is no archive: its
        history file is not there, or holds no task table yet (the
        daemon makes the tables before it moves the first chat there).
    """
    archive = _archive_history(conn, schema, path)
    if archive and has_table(conn, archive, TASK_TABLE):
        return [Place(archive, _events_schema(conn, files, archive, files.archive_db_path(path)))]
    if archive:
        conn.execute(f"DETACH DATABASE {archive}")
    return []


def _archive_history(conn: sqlite3.Connection, schema: str, path: str) -> str:
    """Attach the history file of the archive of the history file *conn* knows as *schema*.

    Args:
        conn: Connection opened with ``uri=True``.
        schema: Name of the history file on *conn*.
        path: Path of the history file.

    Returns:
        The name the file is attached under, ``<schema>_old``.  ``""``,
        with nothing attached, for a history that stays one file and
        where no such file is there.
    """
    files = _shipped_module("db_files")
    archive_path = files.archive_db_path(os.path.abspath(os.path.expanduser(path)))
    if not os.path.isfile(archive_path) or files.stays_single_file(conn, schema):
        return ""
    archive = f"{schema}_old"
    conn.execute(f"ATTACH DATABASE ? AS {archive}", (existing_db_uri(archive_path),))
    return archive


def _schemas(places: list[Place]) -> list[str]:
    """List the name of each file of *places* on its connection, once."""
    return list(dict.fromkeys(schema for place in places for schema in place if schema))


@contextlib.contextmanager
def _writers_held_off(conn: sqlite3.Connection, schemas: Collection[str]) -> Iterator[None]:
    """Hold the write lock of the files *conn* knows as *schemas* while the block runs.

    A writer commits a transaction that spans several files to one
    file after the other, and holds the write lock of each until all
    the commits are made.  So while this process holds those locks no
    writer is at that point, and the views a reader takes of the files
    inside the block are of one moment.

    The locks are taken together or not at all (``BEGIN IMMEDIATE`` on
    a second connection to each file, without a busy timeout; when one
    is refused the others are let go and all are tried again), so that
    no writer is kept waiting for one file by a process that itself
    waits for another, and they are held for the block only.  Nothing
    is locked for a single file, whose one view is of one moment
    anyway.  A file whose lock this user cannot have is left out
    (:func:`_take_write_lock`).  A writer is held off as long as one
    of the files it writes is locked; the files of one that is not are
    read as any reader sees them, a statement apart, and so is every
    file of a database this user may only read.

    Args:
        conn: Connection with the files attached.
        schemas: Their names on it.

    Raises:
        sqlite3.OperationalError: If the locks were not had within
            :data:`LOCK_WAIT_SECONDS`; nothing is tried after that.
    """
    files = [
        file
        for _, name, file in conn.execute("PRAGMA database_list").fetchall()
        if name in schemas
    ]
    if len(files) < 2:
        yield
        return
    locks: list[sqlite3.Connection] = []
    try:
        for file in files:
            uri = existing_db_uri(file)
            locks.append(sqlite3.connect(uri, uri=True, isolation_level=None, timeout=0))
        deadline = time.monotonic() + LOCK_WAIT_SECONDS
        pause = LOCK_PAUSE_SECONDS
        for tries in itertools.count(1):
            try:
                for lock in locks:
                    _take_write_lock(lock)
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
                    pause = min(2 * pause, LOCK_PAUSE_MAX_SECONDS)
                if time.monotonic() >= deadline:
                    raise
        yield
    finally:
        for lock in locks:
            lock.close()


def _take_write_lock(lock: sqlite3.Connection) -> None:
    """Begin a write transaction on the file *lock* is open on, where this user can have one.

    On a file that may only be read SQLite begins a read transaction
    instead.  It refuses the lock of a file that may be written while
    the index of its write-ahead log (``-shm``) may only be read, as
    one left by a reader that could not write the file: that file is
    read without its write lock held.

    Args:
        lock: Connection without a busy timeout, outside a transaction.

    Raises:
        sqlite3.OperationalError: If a writer holds the lock.
    """
    try:
        lock.execute("BEGIN IMMEDIATE")
    except sqlite3.OperationalError as exc:
        if "readonly" not in str(exc):
            raise


def _begin(conn: sqlite3.Connection, places: list[Place], path: str) -> list[Place]:
    """Begin a transaction on *conn* that reads every file of a database as of one moment.

    A daemon copies a chat to the archive, or back to the live files,
    before it deletes it where it was, and makes the archive when
    the first chat of its machine has grown old.  Read a statement
    apart, the files can show the chat in neither place, and an
    archive made since the files were looked for is not read at all:
    a manifest then lacks tasks its database holds, and an extract
    leaves them behind.  So the first read of each file is made while
    no writer this user can hold off can commit to one of them
    (:func:`_writers_held_off`), and an archive that is not whole is
    looked for again at that moment: one that has appeared is
    attached, and the read begins anew with its files held too.  The
    transaction then reads with none of those locks held.

    Args:
        conn: Connection opened with ``uri=True``, outside a transaction.
        places: Where the database's rows were found (:func:`database_places`).
        path: Path of its history file.

    Returns:
        Where its rows are in the transaction begun.

    Raises:
        sqlite3.OperationalError: If a writer keeps the files locked
            for the whole of :data:`LOCK_WAIT_SECONDS`.
    """
    files = _shipped_module("db_files")
    live = places[0]
    path = os.path.abspath(os.path.expanduser(path))
    while True:
        schemas = {schema for place in places for schema in place if schema}
        with _writers_held_off(conn, schemas):
            if len(places) == 1 or not places[1].events:
                for place in places[1:]:
                    conn.execute(f"DETACH DATABASE {place.history}")
                archive = _archive_place(conn, files, live.history, path)
                if archive != places[1:]:
                    places = [live, *archive]
                    continue
            conn.execute("BEGIN")
            for schema in schemas:
                conn.execute(f"SELECT 1 FROM {quote_name(schema)}.sqlite_master").fetchone()
            return places


def _events_schema(conn: sqlite3.Connection, files: Any, schema: str, path: str) -> str:
    """Return the schema that holds the events of the history file *conn* knows as *schema*.

    A history file that holds an ``events`` table keeps its events,
    whatever lies beside it (an events file there is another
    database's, which the daemon sets aside); otherwise they are in
    its events file, which is attached here.

    Args:
        conn: Connection opened with ``uri=True``, outside a transaction.
        files: The ``db_files`` module.
        schema: Name of the history file on *conn*.
        path: Absolute path of the history file.

    Returns:
        The schema, ``""`` when neither file holds the table.
    """
    if has_table(conn, schema, EVENT_TABLE):
        return schema
    events_path = files.events_db_path(path)
    if not os.path.isfile(events_path):
        return ""
    events = f"{schema}_events"
    conn.execute(f"ATTACH DATABASE ? AS {events}", (existing_db_uri(events_path),))
    if has_table(conn, events, EVENT_TABLE):
        return events
    conn.execute(f"DETACH DATABASE {events}")
    return ""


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


def add_missing_columns(conn: sqlite3.Connection, table: str, schema: str = "main") -> list[str]:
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
        schema: The schema of *conn* that holds the target's table.

    Returns:
        The names of the columns added, in the delta's declaration order.

    Raises:
        SyncError: If a column the delta has cannot be added to the target.
    """
    present = set(table_columns(conn, schema, table))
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
            conn.execute(f"ALTER TABLE {schema}.{quote_name(table)} ADD COLUMN {declaration}")
        except sqlite3.OperationalError as exc:
            if "readonly" in str(exc):
                raise  # _apply_delta says what a read-only target means
            raise SyncError(
                f"cannot add the source's column {name!r} ({declaration.strip()})"
                f" to the target's {table!r} table: {exc}"
            ) from exc
        added.append(name)
    return added


def shared_columns(conn: sqlite3.Connection, table: str, schema: str = "main") -> list[str]:
    """List the columns a merge statement names: those both the delta and the target have.

    Args:
        conn: Target connection with the delta attached as ``delta``.
        table: Table name.
        schema: The schema of *conn* that holds the target's table.

    Returns:
        Column names in the target's declaration order.
    """
    in_delta = set(table_columns(conn, "delta", table))
    return [c for c in table_columns(conn, schema, table) if c in in_delta]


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
# the rows of a database that are not its owner's
# --------------------------------------------------------------------------


def own_rows(path: str) -> tuple[str, list[Any]]:
    """Return the condition that names the owner's task rows of the database at *path*.

    Read from :data:`OWN_ROWS_FILE` beside the database, where the
    daemon of a machine that several people use keeps it.

    Args:
        path: Path of a history database.

    Returns:
        An ``"AND ... "`` fragment over a ``user`` column and its
        parameters; an empty fragment where there is no file: every
        row is the owner's.

    Raises:
        SyncError: If the file is there and does not say (it cannot be
            read, is a link that leads nowhere, or holds no condition
            with a list of parameters):
            nothing of a history is synced while nobody can tell whose
            its rows are.  The daemon writes the file again when it
            starts and when its users change, once it can tell who
            they are.  A name that is there while nothing opened under
            it is such a link, or a file the daemon wrote since the
            look (its first, or one in a link's place): either way it
            does not count as no file.
    """
    rule_path = os.path.join(
        os.path.dirname(os.path.abspath(os.path.expanduser(path))), OWN_ROWS_FILE
    )
    unknown = f"cannot tell whose the rows of {path} are: {rule_path}"
    rewritten = (
        "(the daemon of that machine writes the file again when it starts, once it can tell "
        "who its users are)"
    )
    try:
        with open(rule_path, encoding="utf-8") as rule_file:
            rule = json.load(rule_file)
    except FileNotFoundError as exc:
        if os.path.lexists(rule_path):
            raise SyncError(
                f"{unknown} is there and nothing opened under it: a link that leads nowhere, "
                f"or a file written this moment {rewritten}"
            ) from exc
        return "", []
    except (OSError, ValueError, RecursionError) as exc:
        raise SyncError(f"{unknown}: {exc} {rewritten}") from exc
    own, params = (rule.get("own"), rule.get("params")) if isinstance(rule, dict) else (None, None)
    if not isinstance(own, str) or not isinstance(params, list):
        raise SyncError(f"{unknown} holds no condition {rewritten}")
    return own, params


def _others(conn: sqlite3.Connection, schema: str, own: str) -> str:
    """Return the SQL that selects the task rows of *schema* which *own* does not name.

    Each with its ``id`` and its ``origin``: the machine it ran on,
    empty for the machine whose database this is.  A row the condition
    cannot judge (it yields NULL) is not the owner's.

    Args:
        conn: Connection with the database as *schema*.
        schema: ``main``, ``src`` or ``delta``.
        own: The condition of :func:`own_rows`; its parameters are the
            statement's.
    """
    columns = table_columns(conn, schema, TASK_TABLE)
    user = '"user"' if "user" in columns else "''"
    origin = f"COALESCE({ORIGIN_COLUMN}, '')" if ORIGIN_COLUMN in columns else "''"
    return (
        f'SELECT "id", origin FROM (SELECT "id", {user} AS user, {origin} AS origin'
        f" FROM {quote_name(schema)}.{quote_name(TASK_TABLE)})"
        f' WHERE "id" IS NOT NULL AND (1 {own}) IS NOT 1'
    )


def _note_others(
    conn: sqlite3.Connection, places: list[Place], path: str
) -> tuple[str, list[Any]]:
    """List the task rows of a database that are not its owner's in ``temp._sync_others``.

    Each with ``ran_here``: whether it ran on the machine whose
    database this is (its :data:`ORIGIN_COLUMN` is empty), which makes
    it a row a sync neither lists nor removes; one that ran elsewhere
    is a copy.  The table is empty for a database that is its owner's
    alone (:func:`own_rows`).

    The rows are fixed before the condition is read: a daemon says who
    its users are before one of them records a task, so the condition
    names whoever ran a row this transaction sees.  One read before
    would not know the user of a task recorded meanwhile.  Every file
    of the database is fixed here, one right after the other, so the
    transaction sees them all as they were at about one instant; a
    manifest and an extract have fixed theirs at one moment before
    (:func:`_begin`).

    Args:
        conn: Connection with the database at *path* attached, in a
            transaction.
        places: Where its rows are (:func:`database_places`), or the
            ones of them to note: a merge notes the archive's rows
            before its transaction and the live ones in it.
        path: Path of that database.

    Returns:
        The condition of the database and its parameters (:func:`own_rows`).

    Raises:
        SyncError: If the condition cannot be read (:func:`own_rows`)
            or is not one SQLite takes.
    """
    for schema in _schemas(places):
        conn.execute(f"SELECT 1 FROM {quote_name(schema)}.sqlite_master").fetchone()
    own, params = own_rows(path)
    conn.execute(
        'CREATE TEMP TABLE IF NOT EXISTS "_sync_others" (id TEXT PRIMARY KEY, ran_here INTEGER)'
    )
    if own:
        try:
            for place in places:
                conn.execute(
                    'INSERT OR IGNORE INTO temp."_sync_others"'
                    f" SELECT \"id\", origin = '' FROM ({_others(conn, place.history, own)})",
                    params,
                )
        except sqlite3.Error as exc:
            raise SyncError(f"cannot tell whose the rows of {path} are: {exc}") from exc
    return own, params


def _owners(task_id: str) -> str:
    """Return the SQL condition that the task *task_id* names is its database's owner's.

    Args:
        task_id: SQL for the id of a task of the database :func:`_note_others` looked at.
    """
    return f' AND {task_id} NOT IN (SELECT id FROM temp."_sync_others")'


# --------------------------------------------------------------------------
# phase 1: manifest of what the target already has
# --------------------------------------------------------------------------


def phase_manifest(path: str, args: list[str], inp: BinaryIO, out: BinaryIO) -> None:
    """Emit the target's sync manifest as gzipped JSON.

    The manifest maps every task id the target holds to the highest
    ``events.seq`` it has for that task (``null`` when it has none), and
    lists the ids of the tasks deleted on the target.  A task in the
    target's archive is held like any other, and its highest ``seq`` is
    the highest of the archive and the live files.  Left out are the
    tasks somebody else than the target's owner ran on the target
    (:func:`_note_others`): they are not the sync's to name.  The whole
    manifest is read in one transaction that sees every file as of one
    moment (:func:`_begin`), so a row that moves while it is taken is
    seen before the move or after it.  That is all the
    source needs: a finished task's row is never modified, so an id the
    target holds never has to travel again; a task's events are only
    ever appended with increasing ``seq``, so the source's events above
    that number are exactly the ones the target lacks; and a task the
    target deleted must not come back.  Each highest ``seq`` is one seek
    in the ``(task_id, seq)`` index, so the events table is never
    scanned however many rows it holds.

    What a task cost does change after it has finished, on the machine
    it ran on, so the manifest says under ``totals`` what each copy in
    the target's live files says of that (:func:`_copy_totals`), for
    the source to name the rows that say more (:func:`_extract_totals`).

    Args:
        path: Target database path.
        args: Unused; present for a uniform phase signature.
        inp: Unused; present for a uniform phase signature.
        out: Destination binary stream for the gzipped JSON.
    """
    del args, inp
    conn = open_db(path)
    try:
        places = database_places(conn, "main", path)
        task_cols = table_columns(conn, "main", TASK_TABLE)
        event_cols = table_columns(conn, places[0].events, EVENT_TABLE)
        require_columns(task_cols, ("id",), f"{TASK_TABLE} in the target database")
        require_columns(
            event_cols, ("task_id", "seq"), f"{EVENT_TABLE} in the target database"
        )
        places = _begin(conn, places, path)
        _note_others(conn, places, path)
        # A task's events may lie apart from its row (a sync writes the live
        # files only), so each row is asked for in every file of events.
        high = " UNION ALL ".join(
            f'SELECT MAX(e."seq") AS seq FROM {place.events}.{quote_name(EVENT_TABLE)} e'
            ' WHERE e."task_id" = t."id"'
            for place in places
            if place.events
        )
        tasks: dict[str, Any] = {}
        for place in places:
            tasks.update(
                (str(task_id), seq)
                for task_id, seq in conn.execute(
                    f'SELECT t."id", (SELECT MAX(seq) FROM ({high}))'
                    f' FROM {place.history}.{quote_name(TASK_TABLE)} t WHERE t."id" IS NOT NULL'
                    ' AND t."id" NOT IN (SELECT id FROM temp."_sync_others" WHERE ran_here)'
                )
            )
        totals = _copy_totals(conn, task_cols)
        deleted = _deletions(conn, "main", DELETED_TABLE)
        deleted_chats = _deletions(conn, "main", DELETED_CHATS_TABLE)
    finally:
        conn.close()
    write_json_gz(
        {"tasks": tasks, "totals": totals, "deleted": deleted, "deleted_chats": deleted_chats},
        out,
    )


def _not_self_charged(conn: sqlite3.Connection) -> str:
    """List the task rows the target's own daemon charges on in ``temp._self_charged``.

    A daemon charges the growth of its records of remote sub-agents to
    the row of each record's parent and to the rows above it
    (``carry_over_tables.note_self_charged``) -- whichever machine the
    parent ran on: a database that was copied whole holds the sender's
    records.  A copy raised to what its machine says would be charged
    that growth a second time when the daemon here asks, so those rows
    are left to it.  So is a row that names the target's own machine:
    it ran here, and a database that was copied whole keeps the name
    the sender knew it by (a merge clears it, :func:`_merge_tasks`).

    Args:
        conn: Connection to the target, in a transaction; its task
            table has the :data:`ORIGIN_COLUMN`.

    Returns:
        The SQL, led by ``AND``, that the task row ``t`` is none of them.
    """
    carried = _shipped_module("carry_over_tables")
    carried.note_self_charged(conn)
    conn.execute(
        f'INSERT OR IGNORE INTO temp."_self_charged" SELECT "id" FROM main.{quote_name(TASK_TABLE)}'
        f' WHERE "id" IS NOT NULL AND {ORIGIN_COLUMN} = ? COLLATE NOCASE',
        (host_name(),),
    )
    return f' AND t."id" NOT IN ({carried.SELF_CHARGED})'


def _copy_totals(conn: sqlite3.Connection, columns: list[str]) -> dict[str, list[float]]:
    """Return what each copy among the target's live task rows says its task cost.

    A copy is a row whose task ran on another machine (its
    :data:`ORIGIN_COLUMN` names it).  The rows of the target's own
    machine are left out: no sync changes them.  So are the copies in
    its archive, which a merge does not write, the rows that are not
    its owner's and the rows its own daemon charges on
    (:func:`_not_self_charged`).

    Args:
        conn: Connection to the target, in the manifest's transaction,
            its other rows noted by :func:`_note_others`.
        columns: The columns of its live task table.

    Returns:
        ``{task_id: [tokens, cost, steps]}``; empty for a target from
        before one of the columns.
    """
    carried = _shipped_module("carry_over_tables")
    if not {ORIGIN_COLUMN, *carried.SPEND_COLUMNS} <= set(columns):
        return {}
    return {
        str(task_id): spent
        for task_id, *spent in conn.execute(
            f'SELECT t."id", {", ".join(carried.spend("t."))}'
            f" FROM main.{quote_name(TASK_TABLE)} t"
            f" WHERE t.\"id\" IS NOT NULL AND t.{ORIGIN_COLUMN} != ''"
            + _owners('t."id"')
            + _not_self_charged(conn)
        )
    }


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
    source, so a live database is seen at a single instant, every file
    of it (:func:`_begin`), and one write transaction on the delta.
    The source's archive is read like its
    live files (:func:`database_places`): a task travels from wherever
    the source holds it, once.  The delta is a throw-away file that is
    rebuilt from scratch on any failure, so it is written without a
    journal and without fsync -- row by row in autocommit mode, every
    insert used to wait for the disk, and loading the manifest alone took
    tens of seconds for a few tens of thousands of tasks.

    Of a source that several people use, the rows of its owner are the
    only ones copied (:func:`_note_others`), and the target is told
    which of the tasks it listed are not its to hold
    (:func:`_extract_taken_back`).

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
            places = database_places(conn, "src", source)
            # First: schema and rows are copied from one snapshot.
            places = _begin(conn, places, source)
            own, params = _note_others(conn, places, source)
            _create_delta_tables(conn, places[0])
            _load_target_tasks(conn, manifest.get("tasks") or {})
            _load_target_deletions(conn, manifest.get("deleted") or {})
            _extract_tasks(conn, places)
            _stamp_origin(conn)
            _extract_totals(conn, places, manifest.get("totals"))
            _extract_events(conn, places)
            _extract_taken_back(conn, own, params)
            _extract_deletions(conn, DELETED_TABLE, manifest.get("deleted") or {})
            _extract_deletions(conn, DELETED_CHATS_TABLE, manifest.get("deleted_chats") or {})
            conn.execute("COMMIT")
            conn.execute("DETACH DATABASE src")
        finally:
            conn.close()
        write_file_gz(delta_path, out)
    finally:
        _unlink(delta_path)


def _create_delta_tables(conn: sqlite3.Connection, live: Place) -> None:
    """Recreate the source's task and event tables in the delta database.

    Both in the one file a delta is, wherever the source keeps them.

    Args:
        conn: Connection to the delta database with the source attached.
        live: The source's live files.

    Raises:
        SyncError: If the source lacks the task or the event table.
    """
    for schema, table in ((live.history, TASK_TABLE), (live.events, EVENT_TABLE)):
        row = conn.execute(
            f"SELECT sql FROM {schema}.sqlite_master WHERE type='table' AND name=?",
            (table,),
        ).fetchone()
        if not row or not row[0]:
            raise SyncError(f"table {table!r} is missing from the source database")
        conn.execute(row[0])
    for ddl in DELETED_DDL.values():
        conn.execute(ddl.format(schema="main"))
    conn.execute(f'CREATE TABLE main.{quote_name(EVENT_TASKS_TABLE)} ("id" TEXT, "timestamp" REAL)')
    conn.execute(
        f'CREATE TABLE main.{quote_name(TOTALS_TABLE)} ("id" TEXT PRIMARY KEY,'
        f' {ORIGIN_COLUMN} TEXT, "timestamp" REAL, "tokens" INTEGER, "cost" REAL,'
        ' "steps" INTEGER, "model_costs" TEXT)'
    )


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


def _found_first(schemas: list[str], table: str, keys: tuple[str, ...], alias: str) -> str:
    """Return the SQL condition that the row *alias* names is in no *table* of *schemas*.

    The files of a database may hold a row twice (a chat its daemon
    was moving when it stopped, events a sync left beside an archived
    task): a row counts where it is found first, the live files
    before the archive, and travels once.

    Args:
        schemas: The schemas read before the one *alias* is a row of.
        table: The table, in each of them.
        keys: The columns that say two rows are the same one.
        alias: Alias of the row in the surrounding statement.
    """
    return "".join(
        f" AND NOT EXISTS (SELECT 1 FROM {schema}.{quote_name(table)} p WHERE "
        + " AND ".join(f"p.{quote_name(key)} = {alias}.{quote_name(key)}" for key in keys)
        + ")"
        for schema in schemas
    )


def _extract_tasks(conn: sqlite3.Connection, places: list[Place]) -> None:
    """Copy the task rows whose id the target does not have into the delta.

    Task ids are unique and a finished task's row is never modified, so
    an id the target already holds identifies a row that is already
    there in full and never has to travel; an id the target deleted
    must not travel either, unless the row is younger than the deletion
    (a reused id is a new task).  A row with a NULL id cannot be matched
    across databases and would be duplicated on every run, so such rows
    are skipped.  So is a row that is not the source's owner's.

    Args:
        conn: Connection to the delta database with the source attached,
            the target's tasks and deletions loaded by
            :func:`_load_target_tasks` and :func:`_load_target_deletions`
            and the source's other rows noted by :func:`_note_others`.
        places: Where the source's rows are (:func:`database_places`).
    """
    table = quote_name(TASK_TABLE)
    in_delta = set(table_columns(conn, "main", TASK_TABLE))
    read: list[str] = []
    for place in places:
        columns = [c for c in table_columns(conn, place.history, TASK_TABLE) if c in in_delta]
        require_columns(columns, ("id",), f"{TASK_TABLE} in the source database")
        names = ", ".join(quote_name(c) for c in columns)
        conn.execute(
            f"INSERT INTO main.{table} ({names})"
            f" SELECT {', '.join('s.' + quote_name(c) for c in columns)}"
            f" FROM {place.history}.{table} s"
            ' LEFT JOIN temp."_sync_have" w ON w.task_id = s."id"'
            + _target_deletion_join("s", columns)
            + ' WHERE s."id" IS NOT NULL AND w.task_id IS NULL AND x.task_id IS NULL'
            + _owners('s."id"')
            + _found_first(read, TASK_TABLE, ("id",), "s")
        )
        read.append(place.history)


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


def _extract_totals(
    conn: sqlite3.Connection, places: list[Place], totals: dict[str, Any] | None
) -> None:
    """Copy what the source's tasks cost into the delta where a copy the target holds says less.

    A finished task's row is charged on after it has travelled: a side
    call that ends after its task, and each further call of a day's row
    of the office's spend, raise its ``tokens``, ``cost`` and ``steps``
    and change its split by model (``model_costs``) on the machine it
    ran on (``persistence._add_late_usage``).  Each row of the source's
    owner that is ahead of the target's copy in one of the three goes
    into :data:`TOTALS_TABLE`, with the machine it ran on as
    :func:`_stamp_origin` names it and the moment it began, for the
    merge to raise the copy (:func:`_raise_copies`).  A row is read
    where it is found first, the live files before the archive.  Whether
    its task has ended is not asked: a row that is still charged raises
    its copy to what it says now, and the next sync raises it again.

    Args:
        conn: Connection to the delta database with the source attached
            and the source's other rows noted by :func:`_note_others`.
        places: Where the source's rows are (:func:`database_places`).
        totals: The manifest's ``{task_id: [tokens, cost, steps]}`` of
            the target's copies; None for a ``--full`` sync, which
            carries what every row of the source says.
    """
    if totals == {}:
        return
    table = quote_name(TASK_TABLE)
    carried = _shipped_module("carry_over_tables")
    spent = carried.spend("s.")
    behind = ""
    if totals:
        conn.execute(
            'CREATE TEMP TABLE "_sync_totals"'
            " (task_id TEXT PRIMARY KEY, tokens INTEGER, cost REAL, steps INTEGER)"
        )
        conn.executemany(
            'INSERT OR REPLACE INTO temp."_sync_totals" VALUES (?, ?, ?, ?)',
            [(task_id, *held) for task_id, held in totals.items()],
        )
        ahead = " OR ".join(
            f"{sql} > w.{name}" for sql, name in zip(spent, carried.SPEND_COLUMNS)
        )
        behind = f' JOIN temp."_sync_totals" w ON w.task_id = s."id" AND ({ahead})'
    read: list[str] = []
    for place in places:
        columns = set(table_columns(conn, place.history, TASK_TABLE))
        if {"id", "timestamp", *carried.SPEND_COLUMNS} <= columns:
            ran_on = f"NULLIF(s.{ORIGIN_COLUMN}, '')" if ORIGIN_COLUMN in columns else "NULL"
            split = 's."model_costs"' if "model_costs" in columns else "''"
            conn.execute(
                f"INSERT INTO main.{quote_name(TOTALS_TABLE)}"
                f' SELECT s."id", COALESCE({ran_on}, ?), s."timestamp", {", ".join(spent)},'
                f" {split} FROM {place.history}.{table} s" + behind
                + ' WHERE s."id" IS NOT NULL'
                + _owners('s."id"')
                + _found_first(read, TASK_TABLE, ("id",), "s"),
                (host_name(),),
            )
        read.append(place.history)
    conn.execute('DROP TABLE IF EXISTS temp."_sync_totals"')


def _extract_events(conn: sqlite3.Connection, places: list[Place]) -> None:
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
    never looked at: an event belongs to a task row.  Nor are the
    events of a task that is not the source's owner's.  When each task
    whose events were copied began goes into :data:`EVENT_TASKS_TABLE`.

    A task's row and its events need not be in the same pair of the
    source's files, so every file of events is read for the rows of
    every history file.

    Args:
        conn: Connection to the delta database with the source attached,
            the target's tasks loaded by :func:`_load_target_tasks` and
            the source's other rows noted by :func:`_note_others`.
        places: Where the source's rows are (:func:`database_places`).
    """
    table = quote_name(EVENT_TABLE)
    tasks = quote_name(TASK_TABLE)
    in_delta = set(table_columns(conn, "main", EVENT_TABLE))
    histories = [place.history for place in places]
    task_columns = {history: table_columns(conn, history, TASK_TABLE) for history in histories}
    held = " OR ".join(
        f'EXISTS (SELECT 1 FROM {history}.{tasks} t WHERE t."id" = w.task_id)'
        for history in histories
    )
    read: list[str] = []
    for events in (place.events for place in places if place.events):
        columns = table_columns(conn, events, EVENT_TABLE)
        require_columns(columns, ("task_id", "seq"), f"{EVENT_TABLE} in the source database")
        rowid_alias = rowid_alias_column(conn, events, EVENT_TABLE)
        copied = [c for c in columns if c != rowid_alias and c in in_delta]
        insert = (
            f"INSERT INTO main.{table} ({', '.join(quote_name(c) for c in copied)})"
            f" SELECT {', '.join('s.' + quote_name(c) for c in copied)}"
        )
        unread = _found_first(read, EVENT_TABLE, ("task_id", "seq"), "s")
        for index, history in enumerate(histories):
            # CROSS JOIN pins the loop order: tasks on the outside, one index seek
            # into the events on the inside.
            conn.execute(
                f"{insert} FROM {history}.{tasks} t"
                ' LEFT JOIN temp."_sync_have" w ON w.task_id = t."id"'
                + _target_deletion_join("t", task_columns[history])
                + f' CROSS JOIN {events}.{table} s ON s."task_id" = t."id"'
                " WHERE w.high_seq IS NULL AND (w.task_id IS NOT NULL OR x.task_id IS NULL)"
                ' AND s."seq" IS NOT NULL' + _owners('t."id"')
                + _found_first(histories[:index], TASK_TABLE, ("id",), "t") + unread
            )
        conn.execute(
            f'{insert} FROM temp."_sync_have" w'
            f' CROSS JOIN {events}.{table} s ON s."task_id" = w.task_id AND s."seq" > w.high_seq'
            f" WHERE w.high_seq IS NOT NULL AND ({held})" + _owners("w.task_id") + unread
        )
        read.append(events)
    for index, history in enumerate(histories):
        conn.execute(
            f'INSERT INTO main.{quote_name(EVENT_TASKS_TABLE)} ("id", "timestamp")'
            f' SELECT t."id", {_started("t", task_columns[history])} FROM {history}.{tasks} t'
            f' WHERE t."id" IN (SELECT "task_id" FROM main.{table})'
            + _found_first(histories[:index], TASK_TABLE, ("id",), "t")
        )
    _warn_on_duplicate_event_keys(conn)


def _extract_taken_back(conn: sqlite3.Connection, own: str, params: list[Any]) -> None:
    """Name the tasks the target listed that it is to hold no copy of.

    Three kinds.  A task somebody else than the source's owner ran on
    the source, which a sync from before the owners were told apart
    copied to the target.  A task the source itself was told to give
    up (its own :data:`TAKEN_BACK_TABLE`), which is how the word
    reaches a machine that never syncs with the one the task ran on.
    And a task that is out of the source's history because the key of
    its user, who is not the owner, is locked (:data:`HELD_TABLE`).
    Where that one ran cannot be read while it is locked, and what
    the source holds of a task that ran on a third machine is a copy
    itself, which names nothing.  So a task of the third kind is named
    with the source's host name as its ``origin``, and the target gives
    up a copy only where the copy says it ran there (:func:`_take_back`).

    Only ids the target listed are named, so it learns of no task it
    does not hold; a ``--full`` sync, which asks for no list, names
    none.  The delta gets its :data:`TAKEN_BACK_TABLE` with the first id.

    Args:
        conn: Connection to the delta database with the source attached,
            the target's tasks loaded by :func:`_load_target_tasks` and
            the source's other rows noted by :func:`_note_others`.
        own: The source's condition (:func:`own_rows`).
        params: Its parameters.
    """
    table = quote_name(TAKEN_BACK_TABLE)
    named = 'SELECT id, NULL AS origin FROM temp."_sync_others" WHERE ran_here'
    held: list[Any] = []
    if has_table(conn, "src", TAKEN_BACK_TABLE):
        named += f' UNION SELECT "id", NULL FROM src.{table}'
    if (
        own
        and has_table(conn, "src", HELD_TABLE)
        and {"kind", "id", "user"} <= set(table_columns(conn, "src", HELD_TABLE))
    ):
        # Named through the table: SQLite reads a bare quoted name that is no
        # column as a string, and would find nothing instead of failing.
        named += (
            ' UNION SELECT id, ? FROM (SELECT v."id" AS id, v."user" AS user'
            f" FROM src.{quote_name(HELD_TABLE)} v WHERE v.\"kind\" = 'task')"
            f" WHERE (1 {own}) IS NOT 1"
        )
        held = [host_name(), *params]
    rows = conn.execute(
        f"SELECT id, origin FROM ({named})"
        ' WHERE id IN (SELECT task_id FROM temp."_sync_have")',
        held,
    ).fetchall()
    if rows:
        conn.execute(f'CREATE TABLE main.{table} ("id" TEXT, "origin" TEXT)')
        conn.executemany(f"INSERT INTO main.{table} VALUES (?, ?)", rows)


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
        Counts of the task rows and event rows inserted, of the copies
        whose spend was raised (``copies_raised``, :func:`_raise_copies`)
        and of the chat
        summary rows recomputed, the columns added to each table
        (``columns_added``, ``{table: [name, ...]}``), the task
        columns whose older rows were completed (``columns_completed``)
        and the number of copies given up (``tasks_taken_back``,
        :func:`_take_back`).
    """
    conn = open_db(target_path)
    try:
        # The target's events are attached before the delta: where a statement
        # names ``events`` and no schema, SQLite takes the one attached first.
        live, *archive = database_places(conn, "main", target_path)
        conn.execute("ATTACH DATABASE ? AS delta", (delta_path,))
        for table in (TASK_TABLE, EVENT_TABLE):
            table_columns(conn, "delta", table)  # both tables must exist
        _note_archived(conn, archive, target_path)
        conn.execute("BEGIN IMMEDIATE")
        try:
            # Attached now, the archive's history file is read and not locked, and it is
            # read as it stays: its daemon moves no chat without the lock just taken.
            old_history = _archive_history(conn, "main", target_path)
            columns_added = {
                TASK_TABLE: add_missing_columns(conn, TASK_TABLE),
                EVENT_TABLE: add_missing_columns(conn, EVENT_TABLE, live.events),
            }
            _refuse(conn, *_note_others(conn, [live], target_path))
            deletions_recorded = _record_deletions(conn)
            _spread_deletions(conn)
            _spare_others(conn)
            tasks_inserted = _merge_tasks(conn)
            copies_raised = _raise_copies(conn)
            events_inserted = _merge_events(conn, live.events)
            columns_completed = _complete_tasks(
                conn, columns_added[TASK_TABLE], tasks_inserted
            )
            tasks_deleted, emptied_chats = _apply_deletions(conn, live.events)
            tasks_taken_back, left_chats = _take_back(conn, live.events, old_history)
            chats_refreshed = _merge_chats(
                conn, list(dict.fromkeys(emptied_chats + left_chats))
            )
            _merge_owners(conn, old_history)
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
        for schema in filter(None, ("delta", old_history)):
            conn.execute(f"DETACH DATABASE {schema}")
        if commit and tasks_taken_back:
            _empty_log(conn, live)
    finally:
        conn.close()
    return {
        "tasks_inserted": tasks_inserted,
        "copies_raised": copies_raised,
        "events_inserted": events_inserted,
        "deletions_recorded": deletions_recorded,
        "tasks_deleted": tasks_deleted,
        "tasks_taken_back": tasks_taken_back,
        "chats_refreshed": chats_refreshed,
        "columns_added": columns_added,
        "columns_completed": columns_completed,
    }


def _note_archived(conn: sqlite3.Connection, archive: list[Place], path: str) -> None:
    """Note what the target's archive holds of the delta's tasks, and let the archive go.

    A merge writes the target's live files only, so what the archive
    holds must not be written beside it: ``temp._sync_archived`` gets
    each task the delta carries or names that the archive holds, with
    the moment it began (``timestamp``), the highest ``seq`` of its
    archived events (``high_seq``, NULL when it has none) and the
    machine it ran on (``origin``).  The task rows of the archive that
    are not the target's owner's are noted too (:func:`_note_others`),
    so that no deletion that arrives is recorded for one.  What is
    left apart that way (events above the archived ones, the record
    of a deletion or of a copy to give up) the target's daemon puts
    together on its next pass over the archive.

    The archive is read before the merge's transaction and detached:
    held through it, the archive would be locked against the daemon
    for as long as the merge takes.  A chat the daemon moves between
    the two places meanwhile comes to no harm: one it brings back
    takes the rows the live files lack, and one it archives is left
    with a row or events in both places, which is what the daemon's
    pass puts together anyway.

    Args:
        conn: Target connection with the delta attached as ``delta``,
            outside a transaction.
        archive: The target's archive (:func:`database_places`), if it has one.
        path: Path of the target database.
    """
    conn.execute("BEGIN")
    conn.execute(
        'CREATE TEMP TABLE "_sync_archived"'
        " (id TEXT PRIMARY KEY, timestamp REAL, high_seq INTEGER, origin TEXT)"
    )
    _note_others(conn, archive, path)
    tasks, events = quote_name(TASK_TABLE), quote_name(EVENT_TABLE)
    named = f'SELECT "id" FROM delta.{tasks} UNION SELECT "task_id" FROM delta.{events}'
    if has_table(conn, "delta", TAKEN_BACK_TABLE):
        named += f' UNION SELECT "id" FROM delta.{quote_name(TAKEN_BACK_TABLE)}'
    for place in archive:
        high = (
            f'(SELECT MAX(e."seq") FROM {place.events}.{events} e WHERE e."task_id" = a."id")'
            if place.events
            else "NULL"
        )
        started = _started("a", table_columns(conn, place.history, TASK_TABLE))
        conn.execute(
            'INSERT INTO temp."_sync_archived"'
            f' SELECT a."id", {started}, {high}, a.{ORIGIN_COLUMN}'
            f' FROM {place.history}.{tasks} a WHERE a."id" IN ({named})'
        )
    conn.execute("COMMIT")
    for schema in _schemas(archive):
        conn.execute(f"DETACH DATABASE {schema}")


def _empty_log(conn: sqlite3.Connection, live: Place) -> None:
    """Cut the log of the target's writes to no bytes, if those who read the target let it.

    A history that another program has open keeps the log of its
    writes beside it, and in the log the copies given up can still be
    read.  The log is copied into the file and cut once nobody reads
    an earlier state of the history from it.  A try waits for such a
    reader and holds the history against writers meanwhile, so there
    are :data:`LOG_TRIES` short ones with a pause between two in which
    the writers write.  A reader that stays for all of them keeps the
    log, and so does a program that writes for as long.  The merge is
    committed and stands whatever becomes of this: an error of SQLite
    here is none of the merge's.

    Args:
        conn: Target connection, the merge's transaction committed.
        live: The target's live files, each with a log of its own.
    """
    with contextlib.suppress(sqlite3.Error):
        conn.execute(f"PRAGMA busy_timeout = {LOG_TRY_MS}")
        for schema in dict.fromkeys(live):
            for attempt in range(LOG_TRIES):
                time.sleep(LOG_PAUSE_SECONDS if attempt else 0)
                if not conn.execute(f"PRAGMA {schema}.wal_checkpoint(TRUNCATE)").fetchone()[0]:
                    break


def _refuse(conn: sqlite3.Connection, own: str, params: list[Any]) -> None:
    """Drop from the delta the tasks that are not the target's owner's to take.

    With their events: a task the target holds for somebody else than
    its owner (:func:`_note_others`); a row the target's condition does
    not name -- a copy that an earlier sync made of what somebody else
    ran here comes home that way, also while the task itself is out of
    the history because its user's key is locked; and a copy the target
    was told to give up (:data:`TAKEN_BACK_TABLE`), which a machine
    that was not told yet goes on offering.  A row of the second kind
    that ran on this machine is recorded as given up (:func:`_give_up`):
    the next extract here tells whoever lists it.

    The chats that are somebody else's go into ``temp._sync_other_chats``,
    by the target's record of whose each chat is (``chat_owners``, which
    keeps a chat's row while its tasks are out of the history):
    :func:`_record_deletions` takes no deletion of one.

    Args:
        conn: Target connection with the delta attached as ``delta``,
            the target's other rows noted by :func:`_note_others`.
        own: The target's condition (:func:`own_rows`).
        params: Its parameters.
    """
    conn.execute('CREATE TEMP TABLE "_sync_refused" (id TEXT PRIMARY KEY)')
    conn.execute('CREATE TEMP TABLE "_sync_other_chats" (chat_id TEXT PRIMARY KEY)')
    if own:
        conn.execute('INSERT INTO temp."_sync_refused" SELECT id FROM temp."_sync_others"')
        brought = conn.execute(_others(conn, "delta", own), params).fetchall()
        conn.executemany(
            'INSERT OR IGNORE INTO temp."_sync_refused" VALUES (?)',
            [(task_id,) for task_id, _ in brought],
        )
        _give_up(conn, [(task_id,) for task_id, origin in brought if origin == host_name()])
        owners = _shipped_module("history_columns").OWNER_TABLE
        if has_table(conn, "main", owners):
            conn.execute(
                'INSERT OR IGNORE INTO temp."_sync_other_chats"'
                f' SELECT "chat_id" FROM main.{quote_name(owners)}'
                f' WHERE "chat_id" IS NOT NULL AND (1 {own}) IS NOT 1',
                params,
            )
    if has_table(conn, "main", TAKEN_BACK_TABLE):
        conn.execute(
            'INSERT OR IGNORE INTO temp."_sync_refused"'
            f' SELECT "id" FROM main.{quote_name(TAKEN_BACK_TABLE)}'
        )
    if conn.execute('SELECT 1 FROM temp."_sync_refused" LIMIT 1').fetchone():
        for table, key in (
            (TASK_TABLE, "id"), (EVENT_TABLE, "task_id"), (EVENT_TASKS_TABLE, "id"),
            (TOTALS_TABLE, "id"),
        ):
            conn.execute(
                f"DELETE FROM delta.{quote_name(table)} WHERE {quote_name(key)} IN"
                ' (SELECT id FROM temp."_sync_refused")'
            )


def _give_up(conn: sqlite3.Connection, ids: list[tuple[Any]]) -> None:
    """Record tasks the target is to hold no copy of in its :data:`TAKEN_BACK_TABLE`.

    The table comes with the first id: a history that was never told
    to give up a copy has none.

    Args:
        conn: Target connection, inside the merge's transaction.
        ids: One row per task id.
    """
    if not ids:
        return
    table = quote_name(TAKEN_BACK_TABLE)
    conn.execute(f'CREATE TABLE IF NOT EXISTS main.{table} ("id" TEXT PRIMARY KEY)')
    conn.executemany(f'INSERT OR IGNORE INTO main.{table} ("id") VALUES (?)', ids)


def _spare_others(conn: sqlite3.Connection) -> None:
    """Take back the record that a task somebody else ran on the target is deleted.

    Such a record is no deletion of that user's: it spread from the
    deletion of a chat the task lies in or of the task that dispatched
    it (:func:`_spread_deletions`), or it arrived while the task was
    out of the history (its user's key was locked) and the task is
    back.  The row stays, and nothing travels of it.

    Args:
        conn: Target connection, its deletions recorded and spread and
            its other rows noted by :func:`_note_others`.
    """
    conn.execute(
        f'DELETE FROM main.{quote_name(DELETED_TABLE)} WHERE "id" IN'
        f" ({NOT_DELETED_FROM_ELSEWHERE[DELETED_TABLE]})"
    )


def _record_deletions(conn: sqlite3.Connection) -> int:
    """Record the delta's deletions in the target's own tombstone tables.

    The tables are created on a target from before they existed.  They
    are recorded before any row is merged, so that the rows merged next
    can be checked against every deletion the target knows of --
    including a ``--full`` sync's, whose extract could not leave the
    deleted rows out.

    Not recorded is the deletion of a task somebody else than the
    target's owner ran on the target, nor that of a chat that is
    somebody else's (:data:`NOT_DELETED_FROM_ELSEWHERE`): neither is the
    other machine's to delete, and a machine that holds one task of a
    chat records the chat as deleted when that task goes.

    Args:
        conn: Target connection with the delta attached as ``delta``,
            what is somebody else's on the target noted by
            :func:`_note_others` and :func:`_refuse`.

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
            f" AND {key} NOT IN ({NOT_DELETED_FROM_ELSEWHERE[table]})"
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


def _apply_deletions(conn: sqlite3.Connection, events: str) -> tuple[int, list[str]]:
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
    goes: its chat is read from that row.  The rows are the ones in
    the target's live files; a deleted task in its archive goes with
    the daemon's next pass over the archive.

    Args:
        conn: Target connection, its rows and deletions already merged.
        events: The schema that holds the target's events.

    Returns:
        The number of task rows deleted and the ids of the chats that
        lost a listable task (a sub-agent's row is no part of what its
        chat's summary row says, here as in the web app).
    """
    columns = set(table_columns(conn, "main", TASK_TABLE))
    spared = []
    if "result" in columns:
        spared.append(f"COALESCE(t.\"result\", '') = '{UNFINISHED_RESULT}'")
    if "timestamp" in set(table_columns(conn, events, EVENT_TABLE)):
        ended = 'COALESCE(t."end_ts", 0) <= 0' if "end_ts" in columns else "1"
        spared.append(
            f"({ended} AND EXISTS (SELECT 1 FROM {events}.{quote_name(EVENT_TABLE)} e"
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
    removed, chats = _remove_doomed(conn, events)
    conn.execute('DROP TABLE temp."_sync_doomed"')
    return removed, chats


def _remove_doomed(conn: sqlite3.Connection, events: str) -> tuple[int, list[str]]:
    """Delete the tasks listed in ``temp._sync_doomed`` as the web app would.

    A share of one of them in full mode ends what it allowed its
    grantee first (``carry_over_tables.end_follow_up_shares``): the
    chat is read from the task's row.  Then the events go, then the rows.

    Args:
        conn: Target connection; ``temp._sync_doomed`` has the ``id`` of
            each task and its ``chat_id``, or NULL for a task that does
            not count in its chat.
        events: The schema that holds the target's events.

    Returns:
        The number of task rows deleted and the ids of the chats named.
    """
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
        f'DELETE FROM {events}.{quote_name(EVENT_TABLE)} WHERE "task_id" IN'
        ' (SELECT id FROM temp."_sync_doomed")'
    )
    removed = conn.execute(
        f'DELETE FROM main.{quote_name(TASK_TABLE)} WHERE "id" IN'
        ' (SELECT id FROM temp."_sync_doomed")'
    ).rowcount
    return removed, chats


def _take_back(conn: sqlite3.Connection, events: str, old_history: str) -> tuple[int, list[str]]:
    """Give up the copies the target holds of tasks that are not its to hold.

    The delta names them (:func:`_extract_taken_back`) and the target
    records each (:func:`_give_up`); one that is named with the
    machine it ran on (the source holds it under a locked key) is
    recorded where the target's row says it ran on that machine, in
    its live files or its archive, and passed over otherwise.  Every
    recorded task whose row says it ran on another machine is then
    removed as the web app
    deletes a task: its events, its row, its shares, and with the last
    task of a chat what the target keeps of the chat.  Each row that
    goes is overwritten where it lies, not only unlinked
    (``secure_delete``), and the merge that commits it empties the log
    of the history's writes (:func:`_empty_log`).  A copy that SQLite
    left of a row in the unused space of a page, when it moved rows
    between pages, is not found here: a machine that has locked a
    history under a user key is asked to take every page in its next
    sweep (:func:`_owe_sweep`), on any other it stays.  A row that
    ran here stays, whoever names it.  No deletion is recorded: it
    would travel, and delete the task on the machine it ran on.  A
    copy in the target's archive is recorded and not removed here: a
    merge writes the live files only.

    Args:
        conn: Target connection with the delta attached as ``delta``,
            its rows merged.
        events: The schema that holds the target's events.
        old_history: The schema of the history file of the target's
            archive (:func:`_archive_history`), ``""`` without one: a
            chat that still has a task there keeps what is shared of it.

    Returns:
        The number of task rows removed and the ids of the chats that
        lost one.
    """
    taken = quote_name(TAKEN_BACK_TABLE)
    tasks = quote_name(TASK_TABLE)
    if has_table(conn, "delta", TAKEN_BACK_TABLE):
        _give_up(
            conn,
            conn.execute(
                f'SELECT b."id" FROM delta.{taken} b WHERE b."id" IS NOT NULL'
                f' AND (b."origin" IS NULL OR EXISTS (SELECT 1 FROM main.{tasks} t'
                f' WHERE t."id" = b."id" AND t.{ORIGIN_COLUMN} = b."origin" COLLATE NOCASE)'
                ' OR EXISTS (SELECT 1 FROM temp."_sync_archived" a'
                ' WHERE a.id = b."id" AND a.origin = b."origin" COLLATE NOCASE))'
            ).fetchall(),
        )
    if not has_table(conn, "main", TAKEN_BACK_TABLE):
        return 0, []
    chat = 't."chat_id"' if "chat_id" in table_columns(conn, "main", TASK_TABLE) else "NULL"
    conn.execute(
        f'CREATE TEMP TABLE "_sync_doomed" AS SELECT t."id" AS id, {chat} AS chat_id'
        f' FROM main.{taken} b JOIN main.{tasks} t ON t."id" = b."id"'
        f" WHERE COALESCE(t.{ORIGIN_COLUMN}, '') != ''"
    )
    for schema in dict.fromkeys(("main", events)):
        conn.execute(f"PRAGMA {schema}.secure_delete = ON")
    removed, chats = _remove_doomed(conn, events)
    if removed:
        _owe_sweep(conn)
    gone = 'SELECT chat_id FROM temp."_sync_doomed"'
    _shipped_module("carry_over_tables").forget_deleted(
        conn, 'SELECT id FROM temp."_sync_doomed"', gone, old_history
    )
    if chats and has_table(conn, "main", CHAT_TABLE):
        summaries = quote_name(CHAT_TABLE)
        conn.execute(
            f'DELETE FROM main.{summaries} WHERE "chat_id" IN ({gone}) AND NOT EXISTS'
            f' (SELECT 1 FROM main.{tasks} t WHERE t."chat_id" = {summaries}."chat_id")'
        )
    conn.execute('DROP TABLE temp."_sync_doomed"')
    return removed, chats


def _owe_sweep(conn: sqlite3.Connection) -> None:
    """Have the daemon of the target, if it sweeps the history file, take every page next.

    The daemon of a machine with user keys zeroes what the pages of
    its history keep of rows that are gone, and finds the pages to
    take in the log of the history's writes.  The merge that takes
    copies back empties that log, so it leaves the note that the
    daemon leaves itself when the log cannot tell (``whole`` in
    :data:`SWEPT_TABLE`): the sweep takes every page of the file,
    among them the ones that keep a piece of a row that went, and
    takes the note away at its end.  The note's value is new each
    time, so that a sweep which looks can tell a note that was left
    after it began from the one it saw.  A history without the table
    gets no note: no history was locked under a user key there yet.
    A table of that name that is not laid out as the daemon's is
    another program's: nothing is written to it.  One that is laid
    out so cannot be told from the daemon's and is written to; if a
    constraint of it refuses the note, the merge goes on without it,
    and if it undoes the merge or fails otherwise, the merge ends
    with an error and nothing written.

    Args:
        conn: Target connection, inside the merge's transaction.
    """
    notes = quote_name(SWEPT_TABLE)
    layout = conn.execute(f"PRAGMA main.table_info({notes})").fetchall()
    if [(column[1], column[5]) for column in layout] == [("name", 1), ("value", 0)]:
        with contextlib.suppress(sqlite3.IntegrityError):
            conn.execute(
                f'INSERT OR REPLACE INTO main.{notes} ("name", "value")'
                " VALUES ('whole', lower(hex(randomblob(16))))"
            )


def _merge_tasks(conn: sqlite3.Connection) -> int:
    """Insert the delta's task rows the target does not already have.

    Task ids are unique and a task row is immutable once created, so an
    id that is already in the target denotes the very same row and the
    incoming copy is simply skipped; the target's rows are never updated
    (what a copy says its task cost is raised by :func:`_raise_copies`).
    Only the columns the delta carries are written: a column the target
    gained in a later release than the source runs keeps its declared
    default for the incoming rows (see :func:`_complete_tasks`).  A row
    the target holds in its archive is as much there as one in its
    live files, and is not written beside it.

    Args:
        conn: Target connection with the delta attached as ``delta``,
            what its archive holds noted by :func:`_note_archived`.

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
        ' AND "id" NOT IN (SELECT id FROM temp."_sync_archived")'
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


def _raise_copies(conn: sqlite3.Connection) -> int:
    """Raise what the target's copies say their tasks cost to what the delta says of them.

    The delta's :data:`TOTALS_TABLE` holds the rows of the source that
    are ahead of a copy the target listed (:func:`_extract_totals`).  A
    copy is a live row whose task ran on another machine, and it is
    raised by the row of that same machine only: the row of a task that
    ran on the target's own machine is that machine's record of it, and
    what another database says of it changes nothing here.  Nor is a
    row raised that the target's own daemon charges on
    (:func:`_not_self_charged`).  The rule of the raise itself is
    ``carry_over_tables.raise_spend``, which a database replaced whole
    follows too: the two rows are of one task where they began at the
    same moment, each of ``tokens``, ``cost`` and ``steps`` is raised to
    the larger value and none is lowered, and the split by model comes
    with them where the delta's row is behind in none of the three.  A
    target from before one of the columns has no copy to raise.

    Args:
        conn: Target connection with the delta attached as ``delta``,
            inside the merge transaction.

    Returns:
        The number of task rows raised.
    """
    if ORIGIN_COLUMN not in table_columns(conn, "main", TASK_TABLE):
        return 0
    raised: int = _shipped_module("carry_over_tables").raise_spend(
        conn,
        "delta",
        TOTALS_TABLE,
        f" AND t.{ORIGIN_COLUMN} != '' AND t.{ORIGIN_COLUMN} = d.{ORIGIN_COLUMN} COLLATE NOCASE"
        + _not_self_charged(conn),
    )
    return raised


def _merge_events(conn: sqlite3.Connection, events: str) -> int:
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

    Of a task in the target's archive the events above its archived
    ones are inserted, into the live file like every other: the
    target's daemon joins them to the task on its next pass.

    Args:
        conn: Target connection with the delta attached as ``delta``,
            what its archive holds noted by :func:`_note_archived`.
        events: The schema that holds the target's events.

    Returns:
        The number of event rows inserted.
    """
    columns = shared_columns(conn, EVENT_TABLE, events)
    require_columns(
        columns, ("task_id", "seq"), f"{EVENT_TABLE} in the target database"
    )
    rowid_alias = rowid_alias_column(conn, events, EVENT_TABLE)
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
    # id deleted twice has two tasks older than it.  The same goes for a
    # task in the target's archive, which says when it began.
    theirs = 's."timestamp"'
    theirs_deleted = _deleted_task_filter("s", {"timestamp"})
    another_task = " UNION ALL ".join(
        f'SELECT s."id" FROM {event_tasks} s JOIN {held} t ON t."id" = s."id"'
        f" WHERE CASE WHEN {theirs} > 0 AND {_started('t', held_columns)} > 0"
        f" THEN {theirs} != {_started('t', held_columns)}"
        f" ELSE {theirs_deleted} != {_deleted_task_filter('t', held_columns)} END"
        for held, held_columns in (
            (f"main.{tasks}", task_columns),
            ('temp."_sync_archived"', {"timestamp"}),
        )
    )
    # The events of a task the target deleted and does not hold stay out
    # (their row was left out by _merge_tasks); a task the target still
    # holds takes its new events, whatever becomes of it next.  One in its
    # archive is held by the rule its row was let in by: no deletion
    # applies to it, however many older ones the target records of its id.
    archived = (
        'EXISTS (SELECT 1 FROM temp."_sync_archived" a WHERE a.id = d."task_id"'
        f" AND NOT {_deleted_task_filter('a', {'timestamp'})})"
    )
    sql = (
        f"INSERT INTO {events}.{table}"
        f" ({', '.join(quote_name(c) for c in copied)})"
        f" SELECT {', '.join('d.' + quote_name(c) for c in copied)}"
        f" FROM delta.{table} d"
        f' WHERE (EXISTS (SELECT 1 FROM main.{tasks} t WHERE t."id" = d."task_id")'
        f" OR {archived}"
        f' OR NOT EXISTS (SELECT 1 FROM main.{quote_name(DELETED_TABLE)} x'
        f' WHERE x."id" = d."task_id")) AND d."task_id" NOT IN ({another_task})'
        ' AND NOT EXISTS (SELECT 1 FROM temp."_sync_archived" a'
        ' WHERE a.id = d."task_id" AND a.high_seq >= d."seq")'
    )
    if _has_unique_event_key(conn, events):
        sql += ' ON CONFLICT("task_id", "seq") DO NOTHING'
    else:
        sql += (
            f" AND NOT EXISTS (SELECT 1 FROM {events}.{table} t"
            ' WHERE t."task_id" = d."task_id" AND t."seq" = d."seq")'
        )
    inserted = conn.execute(sql).rowcount
    if "has_events" in task_columns:
        conn.execute(
            f'UPDATE main.{tasks} SET "has_events" = 1 WHERE COALESCE("has_events", 0) = 0'
            f' AND "id" IN (SELECT "id" FROM {event_tasks}) AND EXISTS'
            f' (SELECT 1 FROM {events}.{table} e WHERE e."task_id" = main.{tasks}."id")'
        )
    return inserted


def _chat_rows_can_be_written(conn: sqlite3.Connection, where: str) -> bool:
    """Make ``main.chat_summaries`` ready for the web app's code to work a chat's row out.

    A table from before the columns existed gets them here, as the
    daemon adds them when it opens the database.

    Args:
        conn: Connection to the database that gets the rows.
        where: What that database is, for the error.

    Returns:
        False for a database without the table, or from before tasks
        carried a chat: it gets no chat rows.

    Raises:
        SyncError: If the table lacks a column every chat row has.
    """
    if not has_table(conn, "main", CHAT_TABLE):
        return False
    require_columns(
        table_columns(conn, "main", CHAT_TABLE),
        ("chat_id", "summary", "last_launched"),
        f"{CHAT_TABLE} in {where}",
    )
    if not {"chat_id", "parent_task_id", "start_ts", "end_ts"} <= set(
        table_columns(conn, "main", TASK_TABLE)
    ):
        return False
    columns = _shipped_module("history_columns")
    columns.add_missing_columns(conn, CHAT_TABLE, columns.ADDED_SUMMARY_COLUMNS)
    return True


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
    if not _chat_rows_can_be_written(conn, "the target database"):
        return 0
    chat_ids = _merged_chats(conn)
    chat_ids += [chat_id for chat_id in emptied_chats if chat_id not in chat_ids]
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


def _merge_owners(conn: sqlite3.Connection, old_history: str) -> None:
    """Keep what the target records of its chats' owners and shares in step with its tasks.

    ``chat_owners`` says whose each chat is -- the user of its first
    task -- and the daemon takes the table to hold a row for every
    chat.  A chat that just received a task gets its row here by the
    daemon's own rule (``history_columns.record_chat_owners``: the user
    of the oldest listable task the target holds of it; a chat that has
    a row keeps it).  A target without the table gets none: the daemon
    that creates the table works out the row of every chat.  A task or
    a chat the merge deleted takes its shares, and the chat its owner
    row, with it (``carry_over_tables.forget_deleted``), once the
    target's archive holds no task of it either: until its daemon has
    carried the deletion out there, the chat is whose it was.

    Args:
        conn: Target connection with the delta attached as ``delta``,
            its rows merged and its deletions carried out.
        old_history: The schema of the history file of the target's
            archive (:func:`_archive_history`), ``""`` without one.
    """
    columns = _shipped_module("history_columns")
    if has_table(conn, "main", columns.OWNER_TABLE) and {
        "chat_id", "parent_task_id", "timestamp", "user"
    } <= set(table_columns(conn, "main", TASK_TABLE)):
        columns.record_chat_owners(conn, _merged_chats(conn))
    _shipped_module("carry_over_tables").forget_deleted(conn, archive=old_history)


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


def _has_unique_event_key(conn: sqlite3.Connection, events: str) -> bool:
    """Report whether the target enforces unique ``(task_id, seq)`` pairs.

    Args:
        conn: Target connection.
        events: The schema that holds the target's events.

    Returns:
        True when a unique index covers exactly ``(task_id, seq)``.
    """
    table = quote_name(EVENT_TABLE)
    for index in conn.execute(f"PRAGMA {events}.index_list({table})").fetchall():
        is_unique, is_partial = index[2], index[4] if len(index) > 4 else 0
        if not is_unique or is_partial:
            continue
        indexed = sorted(
            str(row[2])
            for row in conn.execute(
                f"PRAGMA {events}.index_info({quote_name(index[1])})"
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


# --------------------------------------------------------------------------
# a whole copy of a history, cut down to what a delta carries of it
# --------------------------------------------------------------------------


def phase_own_rows(path: str, args: list[str], inp: BinaryIO, out: BinaryIO) -> None:
    """Say whose the rows of a history are, and cut a copy of it down to its owner's.

    One line is written: ``one`` when every row is the owner's
    (:func:`own_rows` names no condition), and no database is opened
    then; else ``several``, followed, when a copy is named, by the
    number of task rows the copy keeps and the number taken out of it.
    The history itself is never written to.

    Args:
        path: Path of the history whose rule is read.
        args: Empty, or the path of the copy to cut down, on this machine.
        inp: Unused; present for a uniform phase signature.
        out: Destination binary stream for the line.

    Raises:
        SyncError: If the rule cannot be read (:func:`own_rows`), or the
            copy is missing or is the history itself.
    """
    del inp
    own, _ = own_rows(path)
    if not own:
        answer = "one"
    elif not args:
        answer = "several"
    else:
        answer = "several {} {}".format(*_cut_down(args[0], path))
    out.write(f"{answer}\n".encode("ascii"))
    out.flush()


def _cut_down(copy: str, path: str) -> tuple[int, int]:
    """Leave in the database at *copy* the owner's part of the history at *path*.

    The copy is a snapshot taken before the rule is read, so the rule
    names whoever ran a row of it (see :func:`_note_others`).  It is a
    throw-away file, not to be used when this fails, so it is written
    without a journal and without fsync, as a delta is.  The file is
    rebuilt at the end (``VACUUM``): a page that was freed, and what an
    emptied part of a page still says, would otherwise travel with it.

    The copy is one file with the events inside, as a delta is.  One
    without the ``events`` table is a copy of the history file alone,
    of a database that keeps its events in a file of their own: it
    holds no event to travel, and is refused.

    Args:
        copy: Path of the copy.
        path: Path of the history it is a copy of, whose rule is read.

    Returns:
        The number of task rows kept and the number taken out.

    Raises:
        SyncError: If the copy is missing, is the history itself, or
            holds no ``events`` table.
    """
    copy, database = (os.path.abspath(os.path.expanduser(name)) for name in (copy, path))
    conn = open_db(copy)
    try:
        if os.path.exists(database) and os.path.samefile(copy, database):
            raise SyncError(f"{copy} is the history itself, not a copy of it")
        if not has_table(conn, "main", EVENT_TABLE):
            raise SyncError(
                f"{copy} holds no {EVENT_TABLE!r} table: it is a copy of a history file"
                " alone, whose events are in a file of their own, not of the database"
            )
        conn.execute("PRAGMA main.journal_mode=OFF")
        conn.execute("PRAGMA main.synchronous=OFF")
        conn.execute("BEGIN IMMEDIATE")
        _note_others(conn, [Place("main", "main")], path)
        taken_out = _keep_own(conn)
        conn.execute("COMMIT")
        conn.execute("VACUUM")
        kept = conn.execute(f"SELECT COUNT(*) FROM main.{quote_name(TASK_TABLE)}").fetchone()[0]
    finally:
        conn.close()
    return kept, taken_out


def _keep_own(conn: sqlite3.Connection) -> int:
    """Leave in a copy of a history what a delta carries of it, and nothing else.

    The owner's task rows and their events stay, and the deletion
    records.  The chat rows are worked out again from the tasks that
    stay, by the web app's own code, as a merge works them out on its
    target: what a user set on a chat travels in no delta, and a row
    that stayed could be of somebody else's chat whose other tasks are
    out of the history (their user's key is locked).  A table that a
    replacement fills again from the file it replaced
    (``carry_over_tables.CARRIED_TABLES``: the usage tallies among
    them) keeps its declaration and loses its rows, so that the
    receiving machine's own come back into it.  SQLite's note of the
    highest row number each table ever gave out (``sqlite_sequence``)
    is emptied too: everybody's rows count in it.  Every other table,
    view and trigger is dropped, whatever a later release keeps there;
    the web app creates what it lacks.  The views and the triggers go
    before any row does, so that none of them fires on a deletion.  A
    copy without the chat table, or from before tasks carried a chat,
    gets no chat rows, as the target of a merge gets none.

    Args:
        conn: Connection to the copy, in a transaction, its rows that
            are not the owner's noted by :func:`_note_others`.

    Returns:
        The number of task rows taken out.
    """
    kept = {TASK_TABLE, EVENT_TABLE, DELETED_TABLE, DELETED_CHATS_TABLE}
    carried = _shipped_module("carry_over_tables").CARRIED_TABLES
    emptied = {CHAT_TABLE, "sqlite_sequence", *carried}
    # Views and triggers go first, so that none fires on what is deleted below;
    # one that went with its view or its table is not there to drop any more.
    for kind, name in conn.execute(
        "SELECT type, name FROM main.sqlite_master WHERE type IN ('table', 'view', 'trigger')"
        " ORDER BY type DESC"
    ).fetchall():
        if kind != "table" or name not in kept | emptied:
            conn.execute(f"DROP {kind} IF EXISTS main.{quote_name(name)}")
        elif name not in kept:
            conn.execute(f"DELETE FROM main.{quote_name(name)}")
    tasks, events = quote_name(TASK_TABLE), quote_name(EVENT_TABLE)
    taken_out: int = conn.execute(
        f'DELETE FROM main.{tasks} WHERE "id" IS NULL'
        ' OR "id" IN (SELECT id FROM temp."_sync_others")'
    ).rowcount
    conn.execute(
        f"DELETE FROM main.{events} WHERE NOT EXISTS"
        f' (SELECT 1 FROM main.{tasks} t WHERE t."id" = {events}."task_id")'
    )
    if _chat_rows_can_be_written(conn, "the copy"):
        summaries = _shipped_module("chat_summary")
        for (chat_id,) in conn.execute(
            f'SELECT DISTINCT "chat_id" FROM main.{tasks}'
            " WHERE \"chat_id\" IS NOT NULL AND \"chat_id\" != ''"
        ).fetchall():
            summaries.upsert_chat_summary(conn, chat_id)
    return taken_out


PHASES = {
    PHASE_MANIFEST: phase_manifest,
    PHASE_EXTRACT: phase_extract,
    PHASE_MERGE: phase_merge,
    PHASE_OWN_ROWS: phase_own_rows,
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


def own_rows_only(database: Location, copy: Location | None, runner: Runner) -> str:
    """Ask whose the rows of a history are, and cut a copy of it down to its owner's.

    Args:
        database: The history whose rule is read; never written to.
        copy: A copy of it on the same machine (a snapshot about to
            travel) to cut down, or None to only ask.
        runner: Launches the phase locally or over ssh.

    Returns:
        ``one``, ``several`` or ``several <tasks kept> <tasks taken
        out>`` (:func:`phase_own_rows`).

    Raises:
        SyncError: If the copy is on another machine than the history,
            or the phase fails or answers anything else.  The copy is
            not to be used then.
    """
    if copy is not None and copy.host != database.host:
        raise SyncError(f"{copy} is not on the machine of {database}, whose copy it is to be")
    answer_path = temp_path(".txt")
    try:
        runner.run(database, PHASE_OWN_ROWS, [copy.path] if copy else [], None, answer_path)
        with open(answer_path, encoding="utf-8", errors="replace") as handle:
            answer = handle.read().strip()
    except sqlite3.Error as exc:
        raise SyncError(str(exc)) from exc
    finally:
        _unlink(answer_path)
    if not re.fullmatch(r"one|several \d+ \d+" if copy else r"one|several", answer):
        raise SyncError(
            f"{PHASE_OWN_ROWS} answered {answer[:200]!r} for {database};"
            " does the remote shell print when it starts?"
        )
    return answer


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
    taken_back = stats.get("tasks_taken_back", 0)
    raised = stats.get("copies_raised", 0)
    if stats["dry_run"]:
        applied = (
            f"would add {stats['tasks_inserted']} task row(s)"
            f" and {stats['events_inserted']} event row(s)"
            + (f", raise {raised} task row(s) to what the task cost since" if raised else "")
            + (f", delete {deleted} task row(s)" if deleted else "")
            + (f", take back {taken_back} task row(s) of other users" if taken_back else "")
            + f" and refresh {chats} chat summary row(s)"
        )
    else:
        applied = (
            f"{stats['tasks_inserted']} task row(s) added,"
            f" {stats['events_inserted']} event row(s) added,"
            + (f" {raised} task row(s) raised to what the task cost since," if raised else "")
            + (f" {deleted} task row(s) deleted," if deleted else "")
            + (f" {taken_back} task row(s) of other users taken back," if taken_back else "")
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
    parser.add_argument(
        "target",
        nargs="?",
        help=(
            "[user@host:]/path/to/target.db (updated); with --own-rows-only, the copy"
            " of SOURCE to cut down, on SOURCE's machine (optional)"
        ),
    )
    parser.add_argument(
        "--own-rows-only",
        action="store_true",
        help=(
            "sync nothing: print 'one' when every row of SOURCE is its owner's by the"
            " rule beside it, else 'several'; with TARGET, cut that copy of SOURCE down"
            " to its owner's tasks and print the number kept and taken out as well"
        ),
    )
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
    """Run the synchronization, the ``--own-rows-only`` question or an internal remote phase.

    With ``--own-rows-only`` nothing is synced: the answer of
    :func:`own_rows_only` is printed, for the history named first and
    the copy of it named second, if one is.

    Args:
        argv: Command-line arguments; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit status: 0 on success, 1 on a synchronization error.
        A command line that names no target without ``--own-rows-only``,
        or that flag with ``--full``, ``--dry-run`` or ``--edit-delta``,
        ends the process with status 2 as any usage error does.
    """
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] in PHASES:
        return _run_phase_from_argv(args)
    parser = build_parser()
    options = parser.parse_args(args)
    if options.own_rows_only:
        if options.full or options.dry_run or options.delta_edits:
            parser.error("--own-rows-only goes with none of --full, --dry-run and --edit-delta")
    elif options.target is None:
        parser.error("the following arguments are required: target")
    runner = Runner(options.python, options.port, options.ssh_options)
    try:
        source = Location(options.source)
        if options.own_rows_only:
            copy = None if options.target is None else Location(options.target)
            print(own_rows_only(source, copy, runner))
            return 0
        target = Location(options.target)
        if not options.quiet:
            print(f"syncing {source} -> {target} ...", file=sys.stderr)
        stats = synchronize(
            source,
            target,
            runner,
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
