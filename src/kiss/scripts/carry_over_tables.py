#!/usr/bin/env python3
# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Carry the counters of a replaced ``history.db`` into its replacement.

``sync_db.py`` synchronizes the two tables that hold a machine's history
-- ``task_history`` and ``events``.  A ``history.db`` holds four more
tables that no sync moves, each a tally the web app keeps so that its
menus offer what you actually use:

* ``model_usage``    -- how often each model was chosen;
* ``file_usage``     -- how often each file was opened, and when last;
* ``frequent_tasks`` -- how often each task text was run, and when last
  (earlier releases wrote it; the rows they left are still carried);
* ``steer_inputs``   -- each message typed into a running task, and when
  last (autocomplete history).

and two more that record what the user deleted (``deleted_tasks`` and
``deleted_chats``, see ``sync_db.py``), which a sync moves but a
replacement that skipped the sync -- the old database could not be
merged from -- would lose.  The projects of the Projects page
(``projects``: name, description, settings, pin, creator) are the
machine's own too and are carried the same way, and so is what the
machine's users share with each other (``shares``), whose each chat
is (``chat_owners``), the messages that wait in a shared chat for its
owner's answer (``write_requests``, each the only copy of what its
sender wrote) and the machine's scheduled jobs (``cron``, one
row per job).  A database that travels holds no job and no waiting
message -- ``scripts/sync-task-db.sh`` takes them out of every snapshot,
because a job copied to another machine would fire on both -- so the
ones carried over here are the only ones the replacement has.

When a deploy has to replace a database wholesale instead of merging
into it, those tables would be replaced along with it -- the
deployment's own tallies and deletions gone, in a step that is supposed
to lose nothing.  This script puts them back from the file the
replacement kept: rows only the old database had are inserted, and
where both have the same row every numeric column is raised to the
larger of the two values.  The titles the user typed over chats there,
the stars given to them, their pins and the projects they are in
(``chat_summaries.user_summary``, ``is_favorite``, ``is_pinned`` and
``project_id``, which no sync moves either) go back
over the same chats, in place of what came with the replacement.  The
deletions carried over are then carried out on the new database, as a sync
would: a task the old database had deleted does not come back in the
new one, nor does what the web app deletes with it -- the tasks of a
deleted chat, the sub-tasks of a deleted task, the shares of either,
what a share of a deleted task that let its grantee write allowed them
and the record of whose a deleted chat was.  A share that so ends as soon
as it has been carried over is recorded in the new database
(``ended_shares``), because the old one, which is only read, goes on
holding it: a repeat of the run does not carry it again.  Nothing else
is ever lowered or deleted, so running it twice changes nothing the
second time.

What a task cost is not lost either.  The new database's row of a task
of the old one is a copy, and a copy says what its task cost when it
was made: the machine a task ran on goes on charging its row for what
ends after the task.  So the ``tokens``, ``cost`` and ``steps`` of a
task both databases hold are raised to the larger of the two values,
the split by model (``model_costs``) with them (:func:`raise_spend`).
The rows the new database's own daemon charges on are left to it
(:func:`note_self_charged`), and the old machine's account of the
sub-agents its tasks ran on other machines comes back only whole
(:func:`note_whole_accounts`): what each parent was charged for one
(``remote_subtasks``), beside the totals that charge is in.  The late
charges a row holds (``remote_charges``) come back for a row the new
database holds none of.

Every table carried over is in the history file, so either database may
be one file or the two the web app splits it into (``history.db`` with
its events in ``events.db``).  Only the deletions touch events: they are
deleted where the new database keeps them (:func:`attach_events`).  The
archive beside a database (``history.old.db``) is never opened: the web
app carries out a deletion there when it next tidies its archive.

Usage:
    python3 carry_over_tables.py OLD_DATABASE NEW_DATABASE

The number of rows inserted and raised is printed.  An old database that
is no database, or a damaged one, is not an error -- that is exactly why
it was replaced -- and leaves the new one untouched; one that cannot be
opened or looked at is an error, for its counters are still in it.  It is stdlib-only and
self-contained so that it can be piped straight into a remote
``python3`` over ssh.  ``sync_db.py`` runs :func:`spread_deletions`,
:func:`end_follow_up_shares` and :func:`forget_deleted` of this file
too, so that a merge and a replacement take the same tasks, shares and
owners with a deletion, and ships the file with itself for that.
"""

from __future__ import annotations

import contextlib
import os
import sqlite3
import stat
import sys
from pathlib import Path

# The tables no sync moves, each with the columns that identify a row.
# (``shares``, ``chat_owners`` and ``write_requests`` are carried too, once
# the deletions are carried out: :func:`carry_over_shares`,
# :func:`carry_over_chat_owners`, :func:`carry_over_write_requests`.)
CARRIED_TABLES = {
    "model_usage": ("model",),
    "file_usage": ("path",),
    "frequent_tasks": ("task",),
    "steer_inputs": ("text",),
    "deleted_tasks": ("id",),
    "deleted_chats": ("chat_id",),
    "projects": ("id",),
    "cron": ("id",),
}
# The text columns that say whose a row's time is, by table, each with the
# numeric column it goes with and the SQL literal a row from before the
# column stands for: where the time is raised to the old row's, the column
# takes the old row's value with it.  ``steer_inputs.user`` is who typed a
# message last, the one whose composer offers it again.
TIMED_COLUMNS = {"steer_inputs": {"user": ("timestamp", "''")}}
# The columns of ``chat_summaries`` that hold what the user set on a chat
# (its title, its favourite star, its pin, its project), each with the SQL
# literal of "not set".
CARRIED_CHAT_COLUMNS = {
    "user_summary": "''",
    "is_favorite": "0",
    "is_pinned": "0",
    "project_id": "''",
}
# The schema name the events file of a database split in two is attached under.
EVENTS_SCHEMA = "evdb"
# The deletion records, created in a new database from before they existed
# (``persistence._init_tables`` declares them the same way).
DELETED_DDL = (
    'CREATE TABLE IF NOT EXISTS main."deleted_tasks"'
    ' ("id" TEXT PRIMARY KEY, "deleted_ts" REAL NOT NULL)',
    'CREATE TABLE IF NOT EXISTS main."deleted_chats"'
    ' ("chat_id" TEXT PRIMARY KEY, "deleted_ts" REAL NOT NULL)',
)
# The projects, created in a new database from before they existed
# (``persistence._init_tables`` declares the table the same way).
PROJECTS_DDL = (
    'CREATE TABLE IF NOT EXISTS main."projects"'
    ' ("id" TEXT PRIMARY KEY, "name" TEXT NOT NULL DEFAULT \'\','
    ' "description" TEXT NOT NULL DEFAULT \'\','
    ' "settings" TEXT NOT NULL DEFAULT \'{}\','
    ' "is_pinned" INTEGER NOT NULL DEFAULT 0,'
    ' "created_at" REAL NOT NULL DEFAULT 0,'
    ' "updated_at" REAL NOT NULL DEFAULT 0,'
    ' "user" TEXT DEFAULT \'\')'
)
# Who created a project, added to a new database from before projects
# recorded it (``history_columns.ADDED_PROJECT_COLUMNS`` adds it the same way).
PROJECT_USER_DDL = 'ALTER TABLE main."projects" ADD COLUMN "user" TEXT DEFAULT \'\''
# What the machine's users share with each other, created in a new database
# from before it existed (``persistence._init_tables`` declares it the same way).
SHARES_DDL = (
    'CREATE TABLE IF NOT EXISTS main."shares"'
    ' ("kind" TEXT NOT NULL, "object_id" TEXT NOT NULL, "grantee" TEXT NOT NULL,'
    ' "mode" TEXT NOT NULL, "granted_by" TEXT NOT NULL, "created_at" REAL NOT NULL,'
    ' PRIMARY KEY ("kind", "object_id", "grantee"))',
    'CREATE INDEX IF NOT EXISTS main."idx_shares_grantee" ON "shares" ("grantee", "kind")',
)
# The scheduled jobs, created in a new database from before they were kept
# in one (``persistence._init_tables`` declares the table the same way).
CRON_DDL = 'CREATE TABLE IF NOT EXISTS main."cron" ("id" TEXT NOT NULL, "job" TEXT NOT NULL)'
# Whose each chat is (``history_columns.OWNER_DDL`` declares it the same way).
OWNERS_DDL = (
    'CREATE TABLE IF NOT EXISTS main."chat_owners"'
    ' ("chat_id" TEXT PRIMARY KEY, "user" TEXT NOT NULL DEFAULT \'\')'
)
# The messages that wait in a chat for its owner's answer, created in a new
# database from before they were kept (``persistence._init_tables`` declares
# the table the same way).
WRITE_REQUESTS_DDL = (
    'CREATE TABLE IF NOT EXISTS main."write_requests"'
    ' ("chat_id" TEXT NOT NULL, "user" TEXT NOT NULL, "by_owner" INTEGER NOT NULL,'
    ' "peer" INTEGER NOT NULL, "id" TEXT NOT NULL, "command" TEXT NOT NULL,'
    ' "created_at" REAL NOT NULL, PRIMARY KEY ("chat_id", "user", "by_owner"))'
)
# The row ``o`` of the old database's ``shares`` names a task, a chat or a
# project the new database holds; the same of a row of its ``chat_owners``.
SHARED_THING_IS_THERE = (
    ' AND CASE o."kind"'
    " WHEN 'task' THEN EXISTS"
    ' (SELECT 1 FROM main."task_history" t WHERE t."id" = o."object_id")'
    " WHEN 'chat' THEN EXISTS"
    ' (SELECT 1 FROM main."task_history" t WHERE t."chat_id" = o."object_id")'
    " WHEN 'project' THEN EXISTS"
    ' (SELECT 1 FROM main."projects" p WHERE p."id" = o."object_id")'
    " ELSE 0 END"
)
OWNED_CHAT_IS_THERE = (
    ' AND EXISTS (SELECT 1 FROM main."task_history" t WHERE t."chat_id" = o."chat_id")'
)
# What ends with a share of a task that let its grantee write (in full mode or
# with ask): the shares that let that grantee (the first two parameters) write
# to the tasks added through it to the task's chat (the third).  For a user,
# the tasks that user added; for everybody (``*``) and for a group
# (``group:<id>``), which have no ``@``, the tasks somebody else than their
# sharer added.  The rule of a web app that serves several users, for a share
# that is lowered or removed and for one that goes with its task.
END_FOLLOW_UP_SHARES = (
    'DELETE FROM main."shares" WHERE "kind" = \'task\' AND "mode" IN (\'full\', \'ask\')'
    ' AND "grantee" = ?1 AND "object_id" IN'
    ' (SELECT "id" FROM main."task_history" WHERE "chat_id" = ?3 AND'
    ' CASE WHEN instr(?2, \'@\') THEN "user" = ?2'
    ' ELSE COALESCE("user", \'\') NOT IN (\'\', main."shares"."granted_by") END)'
)
# The same in a new database from before tasks recorded their user: the old
# one says whose each task is, the new one still says which chat it is in.
# The old row speaks for its own task only: under a reused id
# (``temp."_reused_ids"``, :func:`_note_reused_ids`) the new database holds
# another task, and whose that one is nobody says.
END_FOLLOW_UP_SHARES_OLD_SAYS_WHOSE = (
    'DELETE FROM main."shares" WHERE "kind" = \'task\' AND "mode" IN (\'full\', \'ask\')'
    ' AND "grantee" = ?1 AND "object_id" IN'
    ' (SELECT t."id" FROM main."task_history" t JOIN old."task_history" o ON o."id" = t."id"'
    ' WHERE t."chat_id" = ?3 AND'
    ' CASE WHEN instr(?2, \'@\') THEN o."user" = ?2'
    ' ELSE COALESCE(o."user", \'\') NOT IN (\'\', main."shares"."granted_by") END'
    ' AND t."id" NOT IN (SELECT "id" FROM temp."_reused_ids"))'
)
# The reused ids: a recorded deletion dates the old database's row ``o`` and
# not the new one's ``t`` (``{old_started}``, ``{new_started}``:
# :func:`_started`), so the two are different tasks.
REUSED_IDS = (
    'SELECT t."id" FROM main."task_history" t JOIN old."task_history" o ON o."id" = t."id"'
    ' JOIN main."deleted_tasks" x ON x."id" = t."id"'
    ' WHERE x."deleted_ts" > {old_started} AND x."deleted_ts" <= {new_started}'
)
# The old database at hand, as SQLite names its file: the same name however
# the command line named the file, another name for a copy of it.
OLD_DATABASE = '(SELECT "file" FROM pragma_database_list WHERE "name" = \'old\')'
# The shares of an old database that let their grantees write (in full mode or
# with ask) and ended as soon as they were
# carried over (:func:`carry_over_shares`), each told by the file it was read
# from and the moment it was made.  That file, which is only read, goes on
# holding them: the table keeps a repeat of the run from bringing them back.
# It bars nothing else: a share of the same task with the same user in
# another mode, made at another moment or held by another old database is
# another share, and what the new database or a later replacement shares
# itself stays shared.  The table is created with its first row, and only
# this script reads it.
ENDED_DDL = (
    'CREATE TABLE IF NOT EXISTS main."ended_shares"'
    ' ("old_database" TEXT NOT NULL, "kind" TEXT NOT NULL, "object_id" TEXT NOT NULL,'
    ' "grantee" TEXT NOT NULL, "created_at" REAL NOT NULL,'
    ' PRIMARY KEY ("old_database", "kind", "object_id", "grantee", "created_at"))'
)
# The row ``o`` of the old database's ``shares`` is none of them.
NOT_ENDED_BEFORE = (
    ' AND (o."mode" NOT IN (\'full\', \'ask\')'
    ' OR NOT EXISTS (SELECT 1 FROM main."ended_shares" e'
    f' WHERE e."old_database" = {OLD_DATABASE} AND e."kind" = o."kind"'
    ' AND e."object_id" = o."object_id" AND e."grantee" = o."grantee"'
    ' AND e."created_at" = o."created_at"))'
)
# Records them, once the shares are carried and what was to end has ended: the
# shares in full mode or with ask that the old database holds of tasks that are
# there, and the new one does not hold.
RECORD_ENDED = (
    'INSERT OR IGNORE INTO main."ended_shares"'
    f' SELECT {OLD_DATABASE}, o."kind", o."object_id", o."grantee", o."created_at"'
    ' FROM old."shares" o'
    " WHERE o.\"kind\" = 'task' AND o.\"mode\" IN ('full', 'ask')"
    + SHARED_THING_IS_THERE
    + ' AND NOT EXISTS (SELECT 1 FROM main."shares" m WHERE m."kind" = o."kind"'
    ' AND m."object_id" = o."object_id" AND m."grantee" = o."grantee")'
)
NUMERIC_TYPES = ("INT", "REAL", "FLOA", "DOUB", "NUM", "DEC")
# The columns of a task row that say what the task cost.
SPEND_COLUMNS = ("tokens", "cost", "steps")
# The row ``o`` of the old database's ``remote_subtasks`` or ``remote_charges``
# is of a task the new database holds too: under one id, begun at the same
# moment (a reused id is another task, as for ``raise_spend``).
PARENT_IS_THERE = (
    ' AND EXISTS (SELECT 1 FROM main."task_history" t JOIN old."task_history" p'
    ' ON p."id" = t."id" AND p."timestamp" = t."timestamp"'
    ' WHERE t."id" = o."parent_task_id")'
)
# The ids of the task rows the daemon of ``main`` charges on (``note_self_charged``).
SELF_CHARGED = 'SELECT id FROM temp."_self_charged"'
# How long after it began a sub-task younger than its parent's deletion is
# recorded as deleted (``spread_deletions``): late enough to be after its
# start in a REAL of epoch seconds, early enough that a task of the same id
# begun later is another task.
SPREAD_MARGIN = 0.001


def quote(name: str) -> str:
    """Quote an identifier for use in a statement.

    Args:
        name: Table or column name.

    Returns:
        The name in double quotes, with inner quotes doubled.
    """
    return '"' + name.replace('"', '""') + '"'


def _columns(
    con: sqlite3.Connection, schema: str, table: str
) -> list[tuple[str, str, bool]]:
    """Describe a table's columns.

    Args:
        con: Open connection.
        schema: Attached database name, ``main`` or ``old``.
        table: Table name.

    Returns:
        One ``(name, declared_type, is_integer_primary_key)`` triple per
        column, in declaration order; empty when the table is absent.
        The integer primary key is the rowid, which no row is carried
        with; an integer column of a key of several columns is not one.
    """
    rows = con.execute(f"PRAGMA {quote(schema)}.table_info({quote(table)})").fetchall()
    sole_key = sum(bool(row[5]) for row in rows) == 1
    described = []
    for row in rows:
        name, declared, primary_key = str(row[1]), str(row[2] or "").upper(), bool(row[5])
        described.append((name, declared, sole_key and primary_key and "INT" in declared))
    return described


def _is_numeric(declared_type: str) -> bool:
    """Report whether a declared column type holds numbers.

    Args:
        declared_type: Type as declared in the schema, upper-cased.

    Returns:
        True when the column is a counter or a timestamp rather than text.
    """
    return any(marker in declared_type for marker in NUMERIC_TYPES)


def carry_over_table(
    con: sqlite3.Connection,
    table: str,
    key: tuple[str, ...],
    only: str = "",
    raise_numbers: bool = True,
) -> tuple[int, int]:
    """Insert the rows one table lacks and raise its numeric columns.

    A column only the new table has -- one a later release added, like
    the creator of a project -- holds its default in the rows inserted.
    A table the old database has a column of that the new one cannot
    hold is left alone.  A column that says whose a row's time is
    (:data:`TIMED_COLUMNS`) is the old row's wherever the time is.

    Args:
        con: Connection to the new database with the old one attached as
            ``old``.
        table: Table to carry over.
        key: The columns that together identify a row in it.
        only: SQL led by ``AND`` that a row ``o`` of the old table must
            meet to be inserted or raised from; empty for every row.
        raise_numbers: Whether a row both databases have gets its numeric
            columns raised.  Not where a row is no tally: the numbers of
            one message do not belong in another.

    Returns:
        The number of rows inserted and the number of rows raised.
    """
    new_columns = _columns(con, "main", table)
    new_names = {name for name, _, _ in new_columns}
    old_names = {name for name, _, _ in _columns(con, "old", table)}
    if not old_names or not old_names <= new_names:
        return 0, 0
    names = [name for name, _, is_rowid in new_columns if not is_rowid and name in old_names]
    if not set(key) <= set(names):
        return 0, 0
    selection = ", ".join(quote(name) for name in names)
    # A row whose key is NULL cannot be matched against anything -- SQL equality
    # never holds for NULL -- so it would be inserted again on every run, and
    # would be refused outright by a schema that has since made the column NOT
    # NULL.  It is a tally of nothing in particular; it stays where it is.
    keyed = " AND ".join(f"o.{quote(column)} IS NOT NULL" for column in key)
    same_row = " AND ".join(f"o.{quote(column)} = m.{quote(column)}" for column in key)
    inserted = con.execute(
        f"INSERT INTO main.{quote(table)} ({selection})"
        f" SELECT {', '.join('o.' + quote(name) for name in names)}"
        f" FROM old.{quote(table)} o WHERE {keyed}{only}"
        f" AND NOT EXISTS (SELECT 1 FROM main.{quote(table)} m WHERE {same_row})"
    ).rowcount
    raisable = [
        name
        for name, declared, _ in new_columns
        if raise_numbers and name not in key and name in names and _is_numeric(declared)
    ]
    if not raisable:
        return max(inserted, 0), 0
    assignments = []
    # By column, the SQL of "the old row's value is the larger".
    larger_in_old = {}
    this_row = " AND ".join(
        f"o.{quote(column)} = main.{quote(table)}.{quote(column)}" for column in key
    )
    for name in raisable:
        incoming = f"(SELECT o.{quote(name)} FROM old.{quote(table)} o WHERE {this_row}{only})"
        larger = f"COALESCE({incoming}, 0) > COALESCE({quote(name)}, 0)"
        assignments.append(
            f"{quote(name)} = CASE WHEN {larger} THEN {incoming} ELSE {quote(name)} END"
        )
        larger_in_old[name] = larger
    # An UPDATE reads the row as it was: the time below is the one before it is raised.
    for name, (clock, unset) in TIMED_COLUMNS.get(table, {}).items():
        if clock not in larger_in_old or name not in new_names:
            continue
        incoming = unset
        if name in old_names:
            incoming = f"(SELECT o.{quote(name)} FROM old.{quote(table)} o WHERE {this_row}{only})"
        assignments.append(
            f"{quote(name)} = CASE WHEN {larger_in_old[clock]} THEN {incoming}"
            f" ELSE {quote(name)} END"
        )
    raised = con.execute(
        f"UPDATE main.{quote(table)} SET {', '.join(assignments)}"
        f" WHERE {' OR '.join(larger_in_old.values())}"
    ).rowcount
    return max(inserted, 0), max(raised, 0)


def spend(alias: str) -> list[str]:
    """Return the SQL of each of the :data:`SPEND_COLUMNS` of the task row *alias* names, a number.

    SQLite stores what it is given: NULL counts as 0 here, and text a
    foreign tool wrote into the column as the number it begins with (0
    where it begins with none).  A number is read as it is stored: a
    count that is no whole number would, cut to one, pass for equal to
    a smaller count.

    Args:
        alias: Alias of the row, with its dot (``t.``), or empty for the
            row of the statement.
    """
    return [f"CAST(COALESCE({alias}{quote(column)}, 0) AS NUMERIC)" for column in SPEND_COLUMNS]


def note_self_charged(con: sqlite3.Connection) -> None:
    """List the task rows the daemon of ``main`` charges on, in ``temp._self_charged``.

    A daemon asks the machines its tasks ran sub-agents on what those
    cost by now, and charges the growth over its record of each
    (``remote_subtasks``) to the row of the record's parent and to the
    rows above it (``persistence._charge_remote_subtask``).  What such a
    row says is that daemon's account, the record its baseline: raised
    to what another database says of the task, the row would be charged
    the same growth a second time when the daemon asks.  The ids are
    read with :data:`SELF_CHARGED`.

    Args:
        con: Connection to the database, in a transaction.
    """
    con.execute('CREATE TEMP TABLE IF NOT EXISTS "_self_charged" (id TEXT PRIMARY KEY)')
    if all(
        "parent_task_id" in {name for name, _, _ in _columns(con, "main", table)}
        for table in ("remote_subtasks", "task_history")
    ):
        con.execute(
            'INSERT OR IGNORE INTO temp."_self_charged" WITH RECURSIVE held(id) AS ('
            'SELECT "parent_task_id" FROM main."remote_subtasks"'
            ' WHERE "parent_task_id" IS NOT NULL'
            ' UNION SELECT t."parent_task_id" FROM main."task_history" t'
            ' JOIN held h ON t."id" = h.id WHERE COALESCE(t."parent_task_id", \'\') != \'\')'
            " SELECT id FROM held"
        )


def note_whole_accounts(con: sqlite3.Connection) -> str:
    """List the tasks whose records of sub-agents elsewhere come back, in ``temp._whole_accounts``.

    What a daemon recorded of a remote sub-agent (``remote_subtasks``)
    is the baseline it charges growth over, to the record's parent and
    to the rows above it: it is true only beside the totals of those
    rows as that daemon left them.  So the old database's records of a
    parent come back as a whole account or not at all: for a parent
    whose chain in the new database (itself and every row its parent
    links name above it) is all there and in the old one too, begun at
    the same moments, with no row the new database's daemon charges on
    (:func:`note_self_charged`) and none the new database says more of
    in ``tokens``, ``cost`` or ``steps``.  Those rows are the old one's
    once :func:`raise_spend` has run, and the records beside them are
    the old daemon's account as it stood.  A row the new database says
    more of was charged by somebody else since, and a row it lacks may
    come by a later sync with that charge in it: a baseline from before
    would charge the growth again, so such a chain stays as it is,
    without a record.

    Args:
        con: Connection to the new database with the old one attached
            as ``old``, :func:`note_self_charged` called.

    Returns:
        The SQL, led by ``AND``, that the parent of the row ``o`` of the
        old database's ``remote_subtasks`` is one of them.
    """
    con.execute('CREATE TEMP TABLE IF NOT EXISTS "_whole_accounts" (id TEXT PRIMARY KEY)')
    old_tasks = {name for name, _, _ in _columns(con, "old", "task_history")}
    new_tasks = {name for name, _, _ in _columns(con, "main", "task_history")}
    if {"id", "timestamp", *SPEND_COLUMNS} <= old_tasks & new_tasks and (
        "parent_task_id" in new_tasks
        and "parent_task_id" in {name for name, _, _ in _columns(con, "old", "remote_subtasks")}
    ):
        not_behind = " AND ".join(
            f"{said} >= {held}" for said, held in zip(spend("p."), spend("m."))
        )
        con.execute(
            'INSERT OR IGNORE INTO temp."_whole_accounts" WITH RECURSIVE above(root, id) AS ('
            'SELECT "parent_task_id", "parent_task_id" FROM old."remote_subtasks"'
            ' WHERE "parent_task_id" IS NOT NULL'
            ' UNION SELECT a.root, m."parent_task_id" FROM above a'
            ' JOIN main."task_history" m ON m."id" = a.id'
            ' WHERE COALESCE(m."parent_task_id", \'\') != \'\')'
            ' SELECT t."id" FROM main."task_history" t'
            ' WHERE t."id" IN (SELECT root FROM above) AND t."id" NOT IN ('
            'SELECT a.root FROM above a LEFT JOIN main."task_history" m ON m."id" = a.id'
            f" WHERE a.id IN ({SELF_CHARGED}) OR NOT EXISTS ("
            'SELECT 1 FROM old."task_history" p WHERE p."id" = m."id"'
            f' AND p."timestamp" = m."timestamp" AND {not_behind}))'
        )
    return ' AND o."parent_task_id" IN (SELECT id FROM temp."_whole_accounts")'


def raise_spend(con: sqlite3.Connection, schema: str, table: str, only: str = "") -> int:
    """Raise what the task rows of ``main`` say their tasks cost to what another table says.

    A finished task's row is charged on by the machine it ran on (a side
    call that ends after its task, each further call of a day's row of
    the office's spend), so of two rows of one task the one that says
    more was read later.  Each of ``tokens``, ``cost`` and ``steps`` is
    raised to the larger value and none is lowered: a value that is not
    behind stays as it is stored.  The split by model
    (``model_costs``) comes with them from a row that is behind in none
    of the three, as the web app takes a machine's split of a remote
    sub-agent's spend (``persistence._charge_remote_subtask``).  Two rows
    are of one task where they began at the same moment (a row keeps its
    ``timestamp`` wherever it is copied): under a reused id they are two
    tasks.  A database from before one of the columns has nothing to
    raise, or to raise from.

    Args:
        con: Connection to the database, the other table attached.
        schema: The schema of the other table.
        table: The other table: a row per task with its ``id``, its
            ``timestamp`` and the three columns, and ``model_costs``
            where it says the split.
        only: SQL led by ``AND`` that the row ``t`` of ``main`` and the
            row ``d`` of the other table must meet; empty for every task.

    Returns:
        The number of task rows raised.
    """
    mine = {name for name, _, _ in _columns(con, "main", "task_history")}
    theirs = {name for name, _, _ in _columns(con, schema, table)}
    if not {"id", "timestamp", *SPEND_COLUMNS} <= mine & theirs:
        return 0
    ahead = " OR ".join(f"{said} > {held}" for said, held in zip(spend("d."), spend("t.")))
    split = 'd."model_costs"' if "model_costs" in theirs else "''"
    # CROSS JOIN pins the loop order: one seek per row of the other table.
    said_more = con.execute(
        f"SELECT {', '.join(spend('d.'))}, {split}, t.rowid"
        f' FROM {quote(schema)}.{quote(table)} d CROSS JOIN main."task_history" t'
        f' ON t."id" = d."id" WHERE t."timestamp" = d."timestamp" AND ({ahead}){only}'
    ).fetchall()
    # The parameters are a row of *said_more*; every expression reads the row as it was.
    held = spend("")
    assignments = [
        f"{quote(column)} = CASE WHEN ?{n + 1} > {held[n]} THEN ?{n + 1} ELSE {quote(column)} END"
        for n, column in enumerate(SPEND_COLUMNS)
    ]
    if "model_costs" in mine:
        behind_in_none = " AND ".join(f"?{n + 1} >= {held[n]}" for n in range(len(held)))
        assignments.append(
            f'"model_costs" = CASE WHEN ?4 != \'\' AND {behind_in_none}'
            ' THEN ?4 ELSE "model_costs" END'
        )
    con.executemany(
        f'UPDATE main."task_history" SET {", ".join(assignments)} WHERE rowid = ?5', said_more
    )
    return len(said_more)


def carry_over_chat_column(con: sqlite3.Connection, column: str, unset: str) -> int:
    """Put what the user set on the old database's chats back: a title, a star, a pin, a project.

    ``chat_summaries.user_summary`` (the title typed over a chat),
    ``is_favorite`` (the star given to it), ``is_pinned`` (its pin) and
    ``project_id`` (the project it is in)
    are the columns of that table nothing can recompute.  A value the old
    database holds replaces the one in the new database's row for the
    chat, whose other columns stay as they are; a chat the new database
    has a task of but no row for yet (a row is written when a task
    finishes) gets a row holding the value alone, as setting it there
    would have made.  A chat the new database has neither a row nor a
    task of gets nothing, so a deleted chat does not come back.  A new
    database from a release before the column gets the column first, as
    the web app adds it when it opens such a database.

    Args:
        con: Connection to the new database with the old one attached as
            ``old``.
        column: The column to carry, a key of :data:`CARRIED_CHAT_COLUMNS`.
        unset: The SQL literal the column holds while the user set nothing.

    Returns:
        The number of rows that got the value.
    """
    # A database from before the column has no values to give, or no
    # chats to put them on.
    old_types = {c[0]: c[1] for c in _columns(con, "old", "chat_summaries")}
    new_columns = {c[0] for c in _columns(con, "main", "chat_summaries")}
    if not (
        {"chat_id", column} <= old_types.keys()
        and "chat_id" in new_columns
        and "chat_id" in {c[0] for c in _columns(con, "main", "task_history")}
    ):
        return 0
    name = quote(column)
    if column not in new_columns:
        con.execute(
            f'ALTER TABLE main."chat_summaries" ADD COLUMN {name} {old_types[column]}'
            f" DEFAULT {unset}"
        )
    value = (
        f'(SELECT o.{name} FROM old."chat_summaries" o'
        f' WHERE o."chat_id" = main."chat_summaries"."chat_id" AND o.{name} != {unset})'
    )
    replaced = con.execute(
        f'UPDATE main."chat_summaries" SET {name} = {value}'
        f" WHERE {value} != COALESCE({name}, {unset})"
    ).rowcount
    added = con.execute(
        f'INSERT INTO main."chat_summaries" ("chat_id", {name})'
        f' SELECT o."chat_id", o.{name} FROM old."chat_summaries" o'
        f" WHERE o.{name} != {unset}"
        ' AND NOT EXISTS (SELECT 1 FROM main."chat_summaries" m'
        ' WHERE m."chat_id" = o."chat_id")'
        ' AND EXISTS (SELECT 1 FROM main."task_history" t WHERE t."chat_id" = o."chat_id")'
    ).rowcount
    return replaced + added


def carry_over_shares(con: sqlite3.Connection) -> tuple[int, int]:
    """Put back what the machine's users shared with each other.

    Only a share of a task, a chat or a project the new database holds
    is carried, and the deletions are carried out before this: what a
    deletion took, and what the replacement never had, stays unshared
    rather than waiting for something of the same id to appear.  A
    share of a task that let its grantee write (in full mode or with
    ask) and stays behind so takes with it what it allowed them
    (:func:`end_follow_up_shares`): that
    ends in the new database before the carry-over, and again after
    it for what was just carried, together with what the share of a
    deleted task had allowed.  What ends after it is not counted, and
    is recorded (:data:`ENDED_DDL`) so that a repeat of the run does
    not carry it again.

    Args:
        con: Connection to the new database with the old one attached as
            ``old``, its projects carried over and its deletions
            carried out.

    Returns:
        The number of shares that came back and the number of rows raised.
    """
    if not {"id", "chat_id"} <= {name for name, _, _ in _columns(con, "main", "task_history")}:
        return 0, 0
    gone = 'NOT EXISTS (SELECT 1 FROM main."task_history" m WHERE m."id" = s."object_id")'
    end_follow_up_shares(con, "old", gone)
    kept = NOT_ENDED_BEFORE if _columns(con, "main", "ended_shares") else ""
    inserted, raised = carry_over_table(
        con, "shares", ("kind", "object_id", "grantee"), SHARED_THING_IS_THERE + kept
    )
    ended = end_follow_up_shares(con, "old", gone)
    if ended:
        con.execute(ENDED_DDL)
        con.execute(RECORD_ENDED)
    return inserted - ended, raised


def carry_over_chat_owners(con: sqlite3.Connection) -> None:
    """Carry whose each chat is, and work it out for the chats no row says it of.

    ``chat_owners`` names the user each chat belongs to: the user of
    its first task.  The web app takes a table it finds in place to be
    complete, so the new database gets the table only together with a
    row for every chat it holds: the old database's rows first -- they
    remember who began a chat even when that task is gone -- then, for
    each chat still without one, the user of its oldest task that is
    no sub-agent's, as the web app works it out
    (``history_columns.record_chat_owners``).  The rows are an index of
    the tasks, not something the user made, so they are not counted as
    restored, and none is carried for a chat the new database has no
    task of.  A new database from before tasks recorded their user is
    left without the table: the web app adds the column and the table,
    with its rows, when it opens such a database.

    Args:
        con: Connection to the new database with the old one attached as
            ``old``, its deletions carried out.
    """
    present = {name for name, _, _ in _columns(con, "main", "task_history")}
    if not {"chat_id", "user", "parent_task_id", "timestamp"} <= present:
        return
    con.execute(OWNERS_DDL)
    carry_over_table(con, "chat_owners", ("chat_id",), OWNED_CHAT_IS_THERE)
    chats = con.execute(
        'SELECT DISTINCT "chat_id" FROM main."task_history"'
        " WHERE \"chat_id\" IS NOT NULL AND \"chat_id\" != ''"
        ' AND "chat_id" NOT IN (SELECT "chat_id" FROM main."chat_owners")'
    ).fetchall()
    con.executemany(
        'INSERT OR IGNORE INTO main."chat_owners" ("chat_id", "user")'
        ' SELECT "chat_id", COALESCE("user", \'\') FROM main."task_history"'
        " WHERE \"chat_id\" = ? AND (\"parent_task_id\" IS NULL OR \"parent_task_id\" = '')"
        ' ORDER BY "timestamp" ASC, rowid ASC LIMIT 1',
        chats,
    )


def carry_over_write_requests(con: sqlite3.Connection) -> int:
    """Put back the messages that waited in the old database's chats for an owner's answer.

    A message written with ask into a shared chat starts no task: its row
    of ``write_requests`` is its only copy, and one of the machine's own,
    which no sync moves and no snapshot holds.  A row is carried whole,
    for a chat the new database holds and a sender with no message waiting
    in it there: the web app keeps one per chat and sender, and what a
    repeat of the run finds in place stays as it is.  A message whose
    sender may write with ask no longer (the share did not come back) is
    carried too: the web app lists none such, and drops it.  A new
    database from before the table gets it for the old one's rows.

    Args:
        con: Connection to the new database with the old one attached as
            ``old``, its deletions carried out.

    Returns:
        The number of messages that came back.
    """
    chats = "chat_id" in {name for name, _, _ in _columns(con, "main", "task_history")}
    if not chats or not _columns(con, "old", "write_requests"):
        return 0
    con.execute(WRITE_REQUESTS_DDL)
    return carry_over_table(
        con, "write_requests", ("chat_id", "user", "by_owner"), OWNED_CHAT_IS_THERE,
        raise_numbers=False,
    )[0]


def _started(alias: str, columns: set[str]) -> str:
    """Return the SQL for when a task row began: 0 in a table without a ``timestamp``.

    Args:
        alias: Alias of the task row in the surrounding statement.
        columns: The columns of ``task_history``.
    """
    return f'COALESCE({alias}."timestamp", 0)' if "timestamp" in columns else "0"


def _unrecorded(columns: set[str]) -> str:
    """Return the SQL condition, led by ``AND``, that no deletion is recorded for task row ``t``.

    A record older than the row does not count: a reused id is a new task.

    Args:
        columns: The columns of the ``task_history`` that ``t`` is a row of.
    """
    return (
        ' AND NOT EXISTS (SELECT 1 FROM main."deleted_tasks" x'
        f' WHERE x."id" = t."id" AND x."deleted_ts" > {_started("t", columns)})'
    )


def spread_deletions(con: sqlite3.Connection, columns: dict[str, set[str]]) -> None:
    """Record as deleted every task that a recorded deletion takes with it.

    The web app deletes a chat with all its tasks and a task with all its
    sub-tasks, and records each of them -- each of those the machine
    holds.  A task of the chat, or a sub-task, that the deleting machine
    had never seen has no record of its own and would come back from, or
    stay behind on, the machine that holds it.  So a task row is recorded
    as deleted too when it is older than the deletion of its chat, or
    when its parent task is deleted (no row of the parent's id younger
    than that deletion is in any of the schemas: a reused id is a new
    task), sub-tasks of sub-tasks included.  It is recorded at the
    moment of the deletion that takes it; a sub-task that began after
    that moment, :data:`SPREAD_MARGIN` seconds after it began -- the
    same record on every machine, whatever their clocks say, and one
    that leaves a later task of its id alone.

    Args:
        con: Connection whose ``main`` database holds the deletion
            records.
        columns: By schema, the columns of the ``task_history`` whose
            rows the deletions are spread over: ``main`` alone here, a
            sync's attached ``delta`` as well in ``sync_db.py``.
    """
    insert = 'INSERT INTO main."deleted_tasks" ("id", "deleted_ts") '
    newer_wins = (
        ' ON CONFLICT("id") DO UPDATE SET "deleted_ts" = excluded."deleted_ts"'
        ' WHERE excluded."deleted_ts" > "deleted_ts"'
    )
    chats = 'main."deleted_chats" d'
    for schema, present in columns.items():
        if "chat_id" not in present:
            continue
        rows = f'{schema}."task_history" t'
        # CROSS JOIN pins the loop order.  The rows of ``main`` are found by
        # one index seek per deletion; the rows of another schema, which has
        # no index on the chat, each seek their deletion.
        first, second = (chats, rows) if schema == "main" else (rows, chats)
        con.execute(
            f'{insert}SELECT t."id", d."deleted_ts" FROM {first} CROSS JOIN {second}'
            ' ON d."chat_id" = t."chat_id"'
            " WHERE t.\"id\" IS NOT NULL AND t.\"chat_id\" != ''"
            f' AND d."deleted_ts" > {_started("t", present)}{_unrecorded(present)}{newer_wins}'
        )
    # A row of the parent's id that its deletion does not date is a new
    # task (a reused id) and keeps its sub-tasks.
    orphaned = "".join(
        f' AND NOT EXISTS (SELECT 1 FROM {schema}."task_history" p WHERE p."id" = d."id"'
        f' AND {_started("p", present)} >= d."deleted_ts")'
        for schema, present in columns.items()
    )
    sub_tasks = [
        f'SELECT t."id", MAX(d."deleted_ts", {_started("t", present)} + {SPREAD_MARGIN})'
        ' FROM temp."_spread_frontier" f CROSS JOIN main."deleted_tasks" d ON d."id" = f."id"'
        f' CROSS JOIN {schema}."task_history" t ON t."parent_task_id" = d."id"'
        " WHERE t.\"id\" IS NOT NULL AND t.\"parent_task_id\" != ''"
        f"{orphaned}{_unrecorded(present)}"
        for schema, present in columns.items()
        if "parent_task_id" in present
    ]
    # Level by level.  The frontier holds the deletions whose sub-tasks are
    # still to be looked for: all of them at first, then the ones the level
    # before recorded.  It ends: a row its record covers is not taken again,
    # and one no record can cover (a start that is no number) is never a
    # deleted parent.
    con.execute('CREATE TEMP TABLE "_spread_frontier" AS SELECT "id" FROM main."deleted_tasks"')
    while True:
        taken = [row for select in sub_tasks for row in con.execute(select)]
        if not taken:
            break
        con.executemany(f"{insert}VALUES (?, ?){newer_wins}", taken)
        con.execute('DELETE FROM temp."_spread_frontier"')
        con.executemany(
            'INSERT INTO temp."_spread_frontier" VALUES (?)', {(task_id,) for task_id, _ in taken}
        )
    con.execute('DROP TABLE temp."_spread_frontier"')


def _note_reused_ids(con: sqlite3.Connection, present: set[str], theirs: set[str]) -> None:
    """Note the ids under which the new database holds another task than the old one.

    A recorded deletion that dates the old database's row and not the
    new one's tells two tasks of one id apart: a reused id is a new
    task.  A row is dated by the deletion of its task, of its chat or
    of its parent task, so the deletions are spread over the old
    database's rows as they were over the new one's
    (:func:`spread_deletions`) -- and taken back once the ids are
    read: those rows are not the new database's, and a record of them
    is not its to keep.  The ids are left in ``temp."_reused_ids"``
    for :data:`END_FOLLOW_UP_SHARES_OLD_SAYS_WHOSE`.

    Args:
        con: Connection to the new database with the old one attached as
            ``old``, its deletion records spread over its own rows.
        present: The columns of the new database's ``task_history``.
        theirs: The columns of the old database's ``task_history``.
    """
    con.execute("SAVEPOINT reused_ids")
    spread_deletions(con, {"old": theirs})
    reused = con.execute(
        REUSED_IDS.format(old_started=_started("o", theirs), new_started=_started("t", present))
    ).fetchall()
    con.execute("ROLLBACK TO reused_ids")
    con.execute("RELEASE reused_ids")
    con.execute('CREATE TEMP TABLE IF NOT EXISTS "_reused_ids" ("id")')
    con.execute('DELETE FROM temp."_reused_ids"')
    con.executemany('INSERT INTO temp."_reused_ids" VALUES (?)', reused)


def _ends_follow_ups(con: sqlite3.Connection) -> str:
    """Return the statement that ends follow-up shares in the new database.

    The new database says which tasks are in a chat, and whose each is
    (:data:`END_FOLLOW_UP_SHARES`).  One from before tasks recorded
    their user cannot say whose a task is, and the database it
    replaced can, of the tasks that are its own
    (:func:`_note_reused_ids`), when it is attached and its tasks
    record it (:data:`END_FOLLOW_UP_SHARES_OLD_SAYS_WHOSE`).

    Args:
        con: Connection to the new database, the old one attached as
            ``old`` or not.

    Returns:
        The statement, or the empty string when the new database
        cannot say the chat of a task or neither can say whose it is.
    """
    present = {name for name, _, _ in _columns(con, "main", "task_history")}
    if not {"id", "chat_id"} <= present:
        return ""
    if "user" in present:
        return END_FOLLOW_UP_SHARES
    if "old" not in {str(row[1]) for row in con.execute("PRAGMA database_list")}:
        return ""
    theirs = {name for name, _, _ in _columns(con, "old", "task_history")}
    if not {"id", "user"} <= theirs:
        return ""
    _note_reused_ids(con, present, theirs)
    return END_FOLLOW_UP_SHARES_OLD_SAYS_WHOSE


def end_follow_up_shares(con: sqlite3.Connection, schema: str, gone: str) -> int:
    """End what the shares of tasks that are going allowed their grantees to write.

    Whoever was shared a task in full mode or with ask, and not its
    chat, got the same share of each task they added to the chat after
    it.  A web app that serves several users makes those shares, and
    ends them with the share, so that they cannot write on; what they
    added stays theirs to read.  The same is done here
    (:data:`END_FOLLOW_UP_SHARES`) for each share that goes with its
    task.  The chat is read from the task's row: this comes before a
    deletion removes it.

    Whose shares ended, and in which chat, is remembered for as long
    as the connection is open, and every call ends them all again: a
    share carried in after the one that allowed it went
    (:func:`carry_over_shares`) ends as well.

    Each database is asked only for what is read from it.  The one
    that holds the going shares says the chat of each task; without
    shares, or from before tasks recorded their chat, it has none
    going.  Which tasks are in that chat the new database says, and
    whose each is -- or the old one says whose, when the new one is
    from before tasks recorded their user (:func:`_ends_follow_ups`);
    when neither can, nothing ends.

    Args:
        con: Connection whose ``main`` database holds the shares to end.
        schema: The database that holds the shares that are going and
            the rows of their tasks: ``main``, or the attached ``old``.
        gone: SQL condition that a share ``s`` of *schema* is going.

    Returns:
        The number of shares ended.
    """
    con.execute('CREATE TEMP TABLE IF NOT EXISTS "_follow_ups_ended" ("grantee", "chat_id")')
    if _columns(con, schema, "shares") and {"id", "chat_id"} <= {
        name for name, _, _ in _columns(con, schema, "task_history")
    }:
        con.execute(
            'INSERT INTO temp."_follow_ups_ended" SELECT DISTINCT s."grantee", b."chat_id"'
            f' FROM {schema}."shares" s JOIN {schema}."task_history" b ON b."id" = s."object_id"'
            f" WHERE s.\"kind\" = 'task' AND s.\"mode\" IN ('full', 'ask') AND {gone}"
        )
    statement = _ends_follow_ups(con)
    if not statement or not _columns(con, "main", "shares"):
        return 0
    return con.executemany(
        statement,
        con.execute(
            'SELECT DISTINCT "grantee", "grantee", "chat_id" FROM temp."_follow_ups_ended"'
        ).fetchall(),
    ).rowcount


def _held_nowhere(con: sqlite3.Connection, archive: str, column: str, value: str) -> str:
    """Return the SQL condition that no history file has a task whose *column* is *value*.

    Args:
        con: Connection to the database, its history file as ``main``.
        archive: The name on *con* of the history file of its archive,
            ``""`` for none.  One whose task table lacks *column* (or
            is not there yet) is not looked in.
        column: ``id`` or ``chat_id``.
        value: SQL of the task id or chat id looked for.

    Returns:
        The condition, to follow others: it begins with `` AND``.
    """
    histories = ["main"]
    if archive and column in {name for name, _, _ in _columns(con, archive, "task_history")}:
        histories.append(archive)
    return "".join(
        f' AND NOT EXISTS (SELECT 1 FROM {schema}."task_history" t'
        f" WHERE t.{quote(column)} = {value})"
        for schema in histories
    )


def forget_deleted(
    con: sqlite3.Connection,
    tasks: str = 'SELECT "id" FROM main."deleted_tasks"',
    chats: str = 'SELECT "chat_id" FROM main."deleted_chats"',
    archive: str = "",
) -> None:
    """Drop the shares and the owner record of every task and chat a deletion removed.

    The web app deletes the shares of a task with the task, and the
    shares of a chat and the record of whose it is with the chat
    (``persistence._delete_task_rows``).  The same is done here for a
    task in ``deleted_tasks`` and a chat in ``deleted_chats`` once no
    row of it is left: a task the deletion spared (a reused id, a task
    still running) keeps its shares, and so does a chat that merely
    lost a task or was started again after its deletion.  A row in the
    database's archive is a row that is left: what is shared of a chat
    its daemon moved there stays in the live history file, with the
    record of whose the chat is.  A database from before the tables
    has nothing to drop.

    Args:
        con: Connection whose ``main`` database holds the deletion
            records, the deletions already carried out.
        tasks: SQL that selects the ids of the tasks that went; the
            recorded deletions unless a sync names others (the copies
            it gave up, ``sync_db._take_back``).
        chats: SQL that selects the ids of the chats that went.
        archive: The name on *con* of the history file of the
            database's archive, where a sync attached it; ``""``
            otherwise.
    """
    tables = {
        str(row[0])
        for row in con.execute("SELECT name FROM main.sqlite_master WHERE type = 'table'")
    }
    if "shares" in tables:
        con.execute(
            'DELETE FROM main."shares" WHERE "kind" = \'task\''
            f' AND "object_id" IN ({tasks})'
            + _held_nowhere(con, archive, "id", '"shares"."object_id"')
        )
    if "chat_id" not in {name for name, _, _ in _columns(con, "main", "task_history")}:
        return
    for table, column, of_a_chat in (
        ("shares", "object_id", ' AND "kind" = \'chat\''),
        ("chat_owners", "chat_id", ""),
        # The messages that waited in the chat for its owner went with it.
        ("write_requests", "chat_id", ""),
    ):
        if table in tables:
            con.execute(
                f'DELETE FROM main.{quote(table)} WHERE {quote(column)} IN ({chats}){of_a_chat}'
                + _held_nowhere(con, archive, "chat_id", f"{quote(table)}.{quote(column)}")
            )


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


def attach_events(con: sqlite3.Connection, database: str) -> None:
    """Attach the events file of the database *con* updates, when its events are in one.

    Nothing is attached to a database in one file, which holds the
    ``events`` table itself (an events file beside it belongs to another
    database), and nothing where there is no events file: none is
    created, and such a database has no events to delete.

    Args:
        con: Connection :func:`_open` made to the database, not in a
            transaction.
        database: Path of the database; ``~`` is expanded.

    Raises:
        sqlite3.Error: If the events file is there and is no database, or
            cannot be looked at or opened; the message names it.
    """
    if _events_schema(con):
        return
    beside = events_file(os.path.expanduser(database))
    if _is_file(beside):
        uri = f"{Path(beside).absolute().as_uri()}?mode=rw"
        try:
            con.execute(f"ATTACH DATABASE ? AS {EVENTS_SCHEMA}", (uri,))
        except sqlite3.Error as exc:
            raise type(exc)(f"{beside}: {exc}") from exc


def _events_schema(con: sqlite3.Connection) -> str:
    """Return the schema of *con* that holds the ``events`` table of ``main``'s database.

    ``main`` for a database in one file, the events file
    :func:`attach_events` attached for one split in two, and nothing for
    a database without events.
    """
    for _, schema, _ in con.execute("PRAGMA database_list").fetchall():
        if schema in ("main", EVENTS_SCHEMA) and con.execute(
            f"SELECT 1 FROM {schema}.sqlite_master WHERE type = 'table' AND name = 'events'"
        ).fetchone():
            return str(schema)
    return ""


def apply_deletions(con: sqlite3.Connection) -> int:
    """Carry out the deletions a database records on the rows it holds.

    A task in ``deleted_tasks`` loses its events (wherever the database
    keeps them, :func:`attach_events`) and its row unless the
    row is younger than the deletion (a reused id is a new task), and
    so does every task the deletions take with them
    (:func:`spread_deletions`).  A chat that lost a task keeps its
    ``chat_summaries`` row and the title the user typed, without what
    the row said of its tasks: the web app works that out again when the
    chat's next task finishes, and ``backfill_task_metadata.py`` does
    for every such chat.  A chat in ``deleted_chats`` loses the row once
    none of its tasks is left.  What was shared of a deleted task or
    chat goes with it (:func:`forget_deleted`), and so does what a
    share of a deleted task that let its grantee write allowed them
    (:func:`end_follow_up_shares`).  Nothing runs out of a
    database being replaced, so no row is a running task's.

    Args:
        con: Connection to the new database, with its deletion records
            carried over and its events file attached if it has one.

    Returns:
        The number of task rows deleted.
    """
    tables = {
        str(row[0])
        for row in con.execute("SELECT name FROM main.sqlite_master WHERE type = 'table'")
    }
    columns = {str(row[1]) for row in con.execute('PRAGMA main.table_info("task_history")')}
    if "id" not in columns:
        return 0
    spread_deletions(con, {"main": columns})
    doomed = (
        'FROM main."task_history" t JOIN main."deleted_tasks" d'
        f' ON d."id" = t."id" WHERE d."deleted_ts" > {_started("t", columns)}'
    )
    summarised = "chat_id" in columns and "chat_summaries" in tables
    # Empty when the database has no such table.
    summary_columns = {
        str(row[1]) for row in con.execute('PRAGMA main.table_info("chat_summaries")')
    }
    if summarised:
        cleared = [
            f"{quote(name)} = {blank}"
            for name, blank in (("summary", "''"), ("last_launched", "0"), ("last_finished", "0"))
            if name in summary_columns
        ]
        # Sub-agent rows do not count, as in the web app: the row is
        # worked out from the chat's listable tasks.
        listable = (
            ' AND (t."parent_task_id" IS NULL OR t."parent_task_id" = \'\')'
            if "parent_task_id" in columns
            else ""
        )
        if cleared:
            con.execute(
                f'UPDATE main."chat_summaries" SET {", ".join(cleared)}'
                f' WHERE "chat_id" IN (SELECT t."chat_id" {doomed}{listable})'
            )
    end_follow_up_shares(con, "main", f's."object_id" IN (SELECT t."id" {doomed})')
    events = _events_schema(con)
    if events:
        con.execute(f'DELETE FROM {events}."events" WHERE "task_id" IN (SELECT t."id" {doomed})')
    deleted = con.execute(
        f'DELETE FROM main."task_history" WHERE "id" IN (SELECT t."id" {doomed})'
    ).rowcount
    if summarised:
        # A chat started again after its deletion (a launch younger than
        # the deletion) is a new chat with the old id and keeps its row.
        launched = (
            'COALESCE("chat_summaries"."last_launched", 0)'
            if "last_launched" in summary_columns
            else "0"
        )
        con.execute(
            'DELETE FROM main."chat_summaries" WHERE EXISTS'
            ' (SELECT 1 FROM main."deleted_chats" d'
            ' WHERE d."chat_id" = "chat_summaries"."chat_id"'
            f' AND d."deleted_ts" * 1000 > {launched})'
            ' AND NOT EXISTS (SELECT 1 FROM main."task_history" t'
            ' WHERE t."chat_id" = "chat_summaries"."chat_id")'
        )
    forget_deleted(con)
    return max(deleted, 0)


def make_private_for_keys(con: sqlite3.Connection, database: str) -> None:
    """Make the new database its owner's alone when API keys are about to be written into it.

    A project's settings may hold API keys of its own, which must be no
    more readable than the key store (``api_keys.env``, mode 0600); the
    web app makes its database private before it stores such a project
    (``persistence._save_project``), and a replacement that gets one
    carried over is treated the same.  SQLite gives a ``-wal`` or
    ``-shm`` file it creates later the mode of the database file.

    Args:
        con: Connection to the new database with the old one attached as
            ``old``.
        database: Path of the new database.
    """
    if "settings" not in {c[0] for c in _columns(con, "old", "projects")}:
        return
    if con.execute(
        'SELECT 1 FROM old."projects" WHERE "settings" LIKE \'%"api_keys"%\' LIMIT 1'
    ).fetchone() is None:
        return
    _make_private(database)


def make_private_for_jobs(con: sqlite3.Connection, database: str) -> None:
    """Make the new database its owner's alone when scheduled jobs are about to be written into it.

    A job carries a prompt or a command.  The web app makes the database
    private whenever it saves jobs (``cron_agent.save_jobs``), as the job
    file of earlier releases was (mode 0600), and a replacement that
    gets jobs carried over is treated the same.

    Args:
        con: Connection to the new database with the old one attached as
            ``old``.
        database: Path of the new database.
    """
    if not _columns(con, "old", "cron"):
        return
    if con.execute('SELECT 1 FROM old."cron" LIMIT 1').fetchone() is None:
        return
    _make_private(database)


def _make_private(database: str) -> None:
    """Make a database and the sidecars it has readable by their owner only.

    Args:
        database: Path of the database.
    """
    for suffix in ("", "-wal", "-shm"):
        with contextlib.suppress(OSError):  # no such sidecar
            os.chmod(database + suffix, 0o600)


def _open(database: str) -> sqlite3.Connection:
    """Open a database that is already there, to update it in place.

    Args:
        database: Path of the database; ``~`` is expanded.

    Returns:
        The connection, its header read: a connection alone opens nothing,
        and a file that is no database would fail the first statement run
        on it, whatever that statement names.  It is opened by URI: that
        is what keeps a file that is not there from being created, and
        what lets an ``ATTACH`` on it name a read-only URI rather than a
        file called "file:...".

    Raises:
        sqlite3.Error: If there is no such file, or it is no database.
    """
    uri = f"{Path(os.path.expanduser(database)).absolute().as_uri()}?mode=rw"
    con = sqlite3.connect(uri, timeout=60.0, uri=True)
    try:
        con.execute("PRAGMA schema_version").fetchone()
    except sqlite3.Error:
        con.close()
        raise
    return con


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


def _attach_read_only(con: sqlite3.Connection, path: str, schema: str) -> None:
    """Attach the database file *path* to *con* as *schema*, read-only.

    SQLite reads a WAL database through its ``-wal`` file, and reading one
    read-only creates an empty one where there is none: the last program
    to close the database deleted it.  The SQLite of the ``python3`` a Mac
    comes with does not, and cannot attach such a database ("unable to open
    database file"), which says nothing about the database.  There a
    connection that may write reads once (:func:`_open`), which has SQLite
    create the file, and is closed once the database is attached beside
    it.  It runs nothing else and is not the last to close, so it folds no
    ``-wal`` in and deletes none; and it is opened only where there is no
    ``-wal`` whose rows it could move and no journal it could roll back.
    Same helper as in ``db_fingerprint.py``, ``running_tasks.py``,
    ``legacy_task_db.py`` and ``scripts/sync-task-db.sh``: each is piped
    alone into a remote ``python3 -`` and can import none of the others.

    Args:
        con: The connection to attach the file to.
        path: The database file.
        schema: The name *con* is to know it by.

    Raises:
        sqlite3.DatabaseError: The file is no database, or a damaged one.
        sqlite3.OperationalError: It cannot be opened or read now (it is
            locked, say).
    """
    attach = f"ATTACH DATABASE ? AS {schema}"
    uri = f"{Path(path).absolute().as_uri()}?mode=ro"
    try:
        con.execute(attach, (uri,))
        return
    except sqlite3.OperationalError:
        if not _lacks_its_wal(path):
            raise
    # Only with a SQLite whose read-only connection creates no ``-wal`` (a Mac's own
    # python3); test_db_helper_scripts.py runs this file under it.
    creator = _open(path)  # pragma: no cover
    try:  # pragma: no cover
        con.execute(attach, (uri,))
    finally:  # pragma: no cover
        creator.close()


def _remove_sidecars(database: str) -> None:
    """Have SQLite remove the ``-wal`` and ``-shm`` files a read left beside a database.

    A read-write connection is opened and closed: closing the last
    connection to a database is where SQLite folds the log into it and
    deletes both files, and it does neither while another connection, of
    this process or any other, has the database open.  Unlinking them from
    here cannot know that: a connection still open goes on using the index
    it has mapped, the next process to open the database makes a new one,
    and the two no longer see each other's locks -- nor is a log that was
    empty when it was measured still empty when it is unlinked.  An SQLite
    built to keep both files (the one of the ``python3`` a Mac comes with)
    keeps them here too, the log empty.

    Args:
        database: Path of a database that had neither file before it was
            read, so that a log found beside it now is its own.
    """
    if os.path.exists(database + "-shm") or os.path.exists(database + "-wal"):
        with contextlib.suppress(sqlite3.Error):
            _open(database).close()


def carry_over(old_database: str, new_database: str) -> tuple[int, int, int]:
    """Carry every unsynced table of one database into another.

    Args:
        old_database: Database that was replaced; its rows are only read.
        new_database: Database that replaced it; updated in place.

    Returns:
        The total number of rows inserted (or given their title or star
        back) and raised, and the number of task rows the carried-over
        deletions removed.  ``(0, 0, 0)`` when there is no old database,
        or a file that is no database or a damaged one -- which is
        usually why it was replaced.

    Raises:
        sqlite3.Error: If the old database could not be looked at or
            opened though it may be one (it is locked, say), or opened but
            the carry-over then failed.  Reporting that as success would
            leave the counters only in a backup file nobody looks at.
    """
    old_path = os.path.expanduser(old_database)
    if not _is_file(old_path):
        return 0, 0, 0
    # Reading a database that was left in WAL mode makes SQLite create the
    # shared-memory index and an empty write-ahead log beside it, even
    # read-only, and a read-only connection leaves them there.  The file
    # they appear beside is a backup nobody is meant to open again, so a
    # database that came without them has them removed below rather than
    # left as debris in ~/.kiss.  One that came with either is left as it
    # was found: a log somebody kept beside it is read from, not folded in.
    had_sidecars = os.path.exists(old_path + "-shm") or os.path.exists(old_path + "-wal")
    con = _open(new_database)
    inserted = raised = deleted = 0
    try:
        attach_events(con, new_database)
        try:
            _attach_read_only(con, old_path, "old")
        except sqlite3.Error as exc:
            # "file is not a database" and "database disk image is malformed"
            # are raised as DatabaseError itself: that is why it was replaced,
            # and there is nothing in it to carry over.  What could not be
            # opened or was locked is raised as a subclass of it and says
            # nothing of what the file holds: its counters are still in it.
            if type(exc) is not sqlite3.DatabaseError:
                raise sqlite3.OperationalError(f"cannot read {old_database}: {exc}") from exc
            print(f"carry_over_tables: {old_database}: {exc}", file=sys.stderr)
            return 0, 0, 0
        try:
            make_private_for_keys(con, os.path.expanduser(new_database))
            make_private_for_jobs(con, os.path.expanduser(new_database))
            with con:
                for ddl in (*DELETED_DDL, PROJECTS_DDL, *SHARES_DDL, CRON_DDL):
                    con.execute(ddl)
                # A new database from before projects recorded their creator
                # gets the column, as the web app adds it: the projects carried
                # over stay their creators'.
                if "user" not in {name for name, _, _ in _columns(con, "main", "projects")}:
                    con.execute(PROJECT_USER_DDL)
                for table, key in CARRIED_TABLES.items():
                    added, lifted = carry_over_table(con, table, key)
                    inserted += added
                    raised += lifted
                for column, unset in CARRIED_CHAT_COLUMNS.items():
                    inserted += carry_over_chat_column(con, column, unset)
                note_self_charged(con)
                raised += raise_spend(
                    con, "old", "task_history", f' AND t."id" NOT IN ({SELF_CHARGED})'
                )
                deleted = apply_deletions(con)
                added, lifted = carry_over_shares(con)
                inserted += added
                raised += lifted
                carry_over_chat_owners(con)
                inserted += carry_over_write_requests(con)
                # The old machine's account of its tasks' sub-agents on other
                # machines, for the tasks that are there once the deletions
                # are carried out: a record with the whole chain it charges,
                # and a row's late charges, its own list, for a row the new
                # database holds none of and its daemon does not charge on.
                if all(
                    "timestamp" in {name for name, _, _ in _columns(con, schema, "task_history")}
                    for schema in ("main", "old")
                ):
                    inserted += carry_over_table(
                        con, "remote_subtasks", ("task_id",), note_whole_accounts(con),
                        raise_numbers=False,
                    )[0]
                    inserted += carry_over_table(
                        con, "remote_charges", ("parent_task_id",),
                        PARENT_IS_THERE + f' AND o."parent_task_id" NOT IN ({SELF_CHARGED})',
                        raise_numbers=False,
                    )[0]
        finally:
            con.execute("DETACH DATABASE old")
    finally:
        con.close()
        if not had_sidecars:
            _remove_sidecars(old_path)
    return inserted, raised, deleted


def main(argv: list[str] | None = None) -> int:
    """Carry the unsynced tables over from the command line.

    Args:
        argv: Arguments ``[old_database, new_database]``, or
            ``[--apply-deletions, database]`` to carry out the deletions
            one database records on itself (prints how many task rows
            went); defaults to ``sys.argv[1:]``.

    Returns:
        Process exit status: 0 on success, 1 when the carry-over failed,
        2 on a usage error.
    """
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) == 2 and args[0] == "--apply-deletions":
        # Only the last step, on a database that already holds its deletion
        # records: a snapshot downloaded whole carries deletions the machine
        # it came from had recorded but not carried out yet.
        try:
            con = _open(args[1])
            try:
                attach_events(con, args[1])
                with con:
                    for ddl in DELETED_DDL:
                        con.execute(ddl)
                    deleted = apply_deletions(con)
            finally:
                con.close()
        except sqlite3.Error as exc:
            print(f"carry_over_tables: {args[1]}: {exc}", file=sys.stderr)
            return 1
        print(deleted)
        return 0
    if len(args) != 2:
        print(
            "usage: carry_over_tables.py OLD_DATABASE NEW_DATABASE"
            " | --apply-deletions DATABASE",
            file=sys.stderr,
        )
        return 2
    old, new = (os.path.expanduser(arg) for arg in args)
    if os.path.isfile(old) and os.path.isfile(new) and os.path.samefile(old, new):
        # Its read-only attachment of itself would hold the lock its writes wait for.
        print(
            "carry_over_tables: OLD_DATABASE and NEW_DATABASE are the same file", file=sys.stderr
        )
        return 2
    try:
        inserted, raised, deleted = carry_over(args[0], args[1])
    except sqlite3.Error as exc:
        print(f"carry_over_tables: {args[1]}: {exc}", file=sys.stderr)
        return 1
    print(
        f"{inserted} row(s) restored, {raised} counter(s) raised"
        + (f", {deleted} deleted task(s) removed" if deleted else "")
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
