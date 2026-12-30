# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""How the rows of a unit travel between a task database and its archive.

The statements of :mod:`kiss.agents.sorcar.history_archive`, which
decides what moves and when.  They run on one private connection
(:func:`open_pairs`) that has the live pair and the archive pair
attached, on the unit whose ids are in its temporary tables
(:func:`set_unit`, :func:`set_archived_unit`).

Nothing here deletes a row from one pair before the other pair holds
it: a copy (:func:`copy_out`, :func:`copy_back` and their ``events``
counterparts) is committed first, and the caller deletes after it has
proved the copy (:func:`event_differences`, :func:`rows_differ`,
:func:`missing_in_live`).  The exception is a copy this machine was
told to give up, which goes from both pairs (:func:`drop_given_up`).
"""

from __future__ import annotations

import contextlib
import os
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass

from kiss.agents.sorcar import persistence
from kiss.agents.sorcar.chat_summary import NOT_SUBAGENT
from kiss.agents.sorcar.db_files import (
    EVENTS_SCHEMA,
    archive_db_path,
    events_db_path,
    has_schema_table,
    keeps_events,
    stays_single_file,
)
from kiss.agents.sorcar.history_columns import OWNER_TABLE

BUSY_TIMEOUT_S = 30.0
"""Seconds a statement of the archive's connection waits for another process's lock."""


@dataclass(frozen=True)
class Table:
    """A table whose rows move with a unit."""

    name: str
    key: str
    """The column that holds the id of the task (or, with ``by_chat``, of the chat)."""
    primary: str = ""
    """The primary key column, when it is not ``key``."""
    events_file: bool = False
    """Whether the table is in the events file."""
    by_chat: bool = False

    def live(self) -> str:
        """The table as the connection names it in the live pair."""
        return f"{EVENTS_SCHEMA if self.events_file else 'main'}.{self.name}"

    def old(self) -> str:
        """The table as the connection names it in the archive pair."""
        return f"{'oldev' if self.events_file else 'old'}.{self.name}"

    def of_unit(self) -> str:
        """The ``WHERE`` clause that keeps the rows of the unit at hand."""
        ids = "unit_chats" if self.by_chat else "unit_tasks"
        return f"WHERE {self.key} IN (SELECT id FROM temp.{ids})"


EVENTS = Table("events", "task_id", events_file=True)

STUBS = Table("stub_transcripts", "task_id", events_file=True)

HISTORY_TABLES: tuple[Table, ...] = (
    Table("first_pieces", "task_id"),
    Table("swept_tasks", "task_id"),
    Table("remote_subtasks", "parent_task_id", primary="task_id"),
    Table("remote_charges", "parent_task_id", primary="id"),
    Table("chat_summaries", "chat_id", by_chat=True),
    Table("task_history", "id"),
)
"""The tables of the history file whose rows move with a unit, the task rows last.

With :data:`EVENTS` and :data:`STUBS`, what
``persistence._delete_task_rows`` and ``persistence._delete_chat_rows``
remove with a task and a chat, less the rows that say who may see
them (``shares``, ``chat_owners``, ``write_requests``): those stay in
the live history file.
"""

TABLES: tuple[Table, ...] = (STUBS, *HISTORY_TABLES)
"""Every table of a unit besides :data:`EVENTS`."""


class UnitChangedError(Exception):
    """The unit at hand is not what the pass planned to move: it is left where it is."""


@contextlib.contextmanager
def txn(conn: sqlite3.Connection, mode: str = "DEFERRED") -> Iterator[None]:
    """Run the block as one transaction of *conn*, rolled back when it raises."""
    conn.execute(f"BEGIN {mode}")
    try:
        yield
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    conn.execute("COMMIT")


def archive_paths(history_path: str) -> tuple[str, str]:
    """Return the history file and the events file of the archive of *history_path*."""
    old = archive_db_path(history_path)
    return old, events_db_path(old)


def file_identity(path: str) -> tuple[int, int] | None:
    """Return ``(st_dev, st_ino)`` of *path*, ``None`` when it cannot be read."""
    try:
        status = os.stat(path)
    except OSError:
        return None
    return (status.st_dev, status.st_ino)


_prepared: dict[str, tuple[int, int]] = {}
"""The identity each archive history file had when this process last made its tables."""

_prepare_lock = threading.Lock()


def prepare_archive(history_path: str) -> None:
    """Create the archive pair of *history_path*, or bring its tables up to this release.

    The archive is a task database like the live one, with the same
    tables and indexes, made by the same code
    (``persistence._init_tables``).  Done once per process and archive
    file; a second process that does it at the same time waits for the
    first one's lock.
    """
    old_path = archive_db_path(history_path)
    with _prepare_lock:
        identity = file_identity(old_path)
        if identity is not None and _prepared.get(old_path) == identity:
            return
        with closing(sqlite3.connect(old_path, timeout=BUSY_TIMEOUT_S)) as conn:
            persistence._enter_wal(conn, "main")
            persistence._init_tables(conn)
            conn.commit()
            persistence._enter_wal(conn, EVENTS_SCHEMA)
        identity = file_identity(old_path)
        if identity is not None:
            _prepared[old_path] = identity


def open_pairs(history_path: str, archiving: bool = True) -> sqlite3.Connection | None:
    """Open the live pair and the archive pair of *history_path* on one private connection.

    ``main`` is the live history file and ``evdb`` its events file,
    ``old`` and ``oldev`` are the archive's two files.  The temporary
    tables ``unit_tasks`` and ``unit_chats`` hold the ids of the unit
    the connection works on, and ``unit_copied`` what the events of
    its tasks were when they were copied out (:func:`copy_events_out`).
    The connection commits nothing by itself (:func:`txn`).  In each
    of the four files it zeroes the rows it deletes and the pages it
    frees (``secure_delete``), as the removal of a copy this machine
    is told to give up does (``kiss.scripts.sync_db._take_back``): a
    row that moved does not stay readable in the file it left.

    Args:
        history_path: The live history file, which exists.
        archiving: Whether the caller moves units into the archive,
            which a history that stays one file does not allow; one
            that only brings units back passes ``False``.

    Returns:
        The connection, which the caller closes; ``None`` for a
        history file that keeps its events (it has no archive), and
        with *archiving* for one that stays one file.
    """
    conn = sqlite3.connect(history_path, isolation_level=None, timeout=BUSY_TIMEOUT_S)
    try:
        if keeps_events(conn) or (archiving and stays_single_file(conn)):
            conn.close()
            return None
        conn.execute(f"ATTACH DATABASE ? AS {EVENTS_SCHEMA}", (events_db_path(history_path),))
        prepare_archive(history_path)
        old_path, old_events = archive_paths(history_path)
        conn.execute("ATTACH DATABASE ? AS old", (old_path,))
        conn.execute("ATTACH DATABASE ? AS oldev", (old_events,))
        for schema in ("main", EVENTS_SCHEMA, "old", "oldev"):
            conn.execute(f"PRAGMA {schema}.secure_delete=ON")
        conn.execute("CREATE TEMP TABLE unit_tasks (id TEXT PRIMARY KEY)")
        conn.execute("CREATE TEMP TABLE unit_chats (id TEXT PRIMARY KEY)")
        conn.execute(
            "CREATE TEMP TABLE unit_copied "
            "(task_id TEXT PRIMARY KEY, n INTEGER, seqs INTEGER, ids INTEGER, last_id INTEGER)"
        )
        conn.row_factory = sqlite3.Row
    except BaseException:
        conn.close()
        raise
    return conn


def set_unit(conn: sqlite3.Connection, tasks: list[str], chats: list[str]) -> None:
    """Make *tasks* and *chats* the unit *conn* works on."""
    conn.execute("DELETE FROM temp.unit_tasks")
    conn.execute("DELETE FROM temp.unit_chats")
    conn.execute("DELETE FROM temp.unit_copied")
    conn.executemany("INSERT INTO temp.unit_tasks VALUES (?)", [(task,) for task in tasks])
    conn.executemany("INSERT INTO temp.unit_chats VALUES (?)", [(chat,) for chat in chats])


_ARCHIVED_UNIT_SQL = (
    # The tasks of the unit's chats,
    "INSERT OR IGNORE INTO temp.unit_tasks SELECT id FROM old.task_history "
    "WHERE chat_id IN (SELECT id FROM temp.unit_chats)",
    # the sub-tasks under the unit's tasks,
    "INSERT OR IGNORE INTO temp.unit_tasks SELECT id FROM old.task_history "
    "WHERE parent_task_id IN (SELECT id FROM temp.unit_tasks)",
    # the tasks they are sub-tasks of,
    "INSERT OR IGNORE INTO temp.unit_tasks SELECT p.id FROM old.task_history t "
    "JOIN old.task_history p ON p.id = t.parent_task_id "
    "WHERE t.id IN (SELECT id FROM temp.unit_tasks)",
    # and the chats of all of those.
    "INSERT OR IGNORE INTO temp.unit_chats SELECT chat_id FROM old.task_history "
    "WHERE id IN (SELECT id FROM temp.unit_tasks) AND COALESCE(chat_id, '') != ''",
)


def set_archived_unit(conn: sqlite3.Connection, chat_id: str = "", task_id: str = "") -> int:
    """Make the archived unit of chat *chat_id* or task *task_id* the one *conn* works on.

    The unit is what the archive holds of it: the rows tied to the
    chat or the task by a common ``chat_id`` or by ``parent_task_id``,
    followed until no row is added.

    Returns:
        The number of tasks in the unit; 0 when the archive holds
        neither the chat nor the task.
    """
    set_unit(conn, [], [chat_id] if chat_id else [])
    if task_id:
        conn.execute(
            "INSERT OR IGNORE INTO temp.unit_tasks SELECT id FROM old.task_history WHERE id = ?",
            (task_id,),
        )
    while True:
        before = conn.total_changes
        for sql in _ARCHIVED_UNIT_SQL:
            conn.execute(sql)
        if conn.total_changes == before:
            break
    return int(conn.execute("SELECT count(*) FROM temp.unit_tasks").fetchone()[0])


def shared_columns(conn: sqlite3.Connection, src: str, dst: str) -> str:
    """Give the table *dst* the columns of *src* it lacks and return those of *src*, for SQL.

    Both are ``schema.table`` of the same table.  The two pairs get
    their tables from the same release, but a database last written by
    another one may hold a column the other pair has not: the rows are
    copied with every column they have.
    """
    src_schema, table = src.split(".")
    dst_schema = dst.split(".")[0]
    have = {str(row[1]) for row in conn.execute(f"PRAGMA {dst_schema}.table_info({table})")}
    columns = []
    for row in conn.execute(f"PRAGMA {src_schema}.table_info({table})").fetchall():
        name = str(row[1])
        if name not in have:
            conn.execute(f'ALTER TABLE {dst} ADD COLUMN "{name}" {row[2]}')
        columns.append(f'"{name}"')
    return ", ".join(columns)


_PRINT_SQL = (
    f"SELECT task_id, count(*), sum(seq), sum(id), max(id) FROM {EVENTS.live()} "
    "WHERE task_id {tasks} GROUP BY task_id"
)
"""What tells the live events of a task apart from any later state of them, from the index alone.

An event is never updated and its id is given once (``AUTOINCREMENT``),
so two readings of a task's events with the same count, seqs and ids
found the same rows.
"""

_OF_UNIT = "IN (SELECT id FROM temp.unit_tasks)"


def event_differences(conn: sqlite3.Connection) -> list[str]:
    """The tasks of the unit whose events the archive is not known to hold as the live pair does.

    The archive holds a task's events as they were when this
    connection copied them out (:func:`copy_events_out`): they are the
    live ones while those read the same as then, and the archive still
    has as many, with the same seqs.  The ids are not compared across
    the two files: an event gets a new one where it is copied to.
    """
    live = {
        str(row[0]): tuple(row[1:]) for row in conn.execute(_PRINT_SQL.format(tasks=_OF_UNIT))
    }
    copied = {
        str(row[0]): tuple(row[1:]) for row in conn.execute("SELECT * FROM temp.unit_copied")
    }
    old = {
        str(row[0]): tuple(row[1:])
        for row in conn.execute(
            f"SELECT task_id, count(*), sum(seq) FROM {EVENTS.old()} "
            f"WHERE task_id {_OF_UNIT} GROUP BY task_id"
        )
    }
    differing = []
    for task in sorted(live.keys() | old.keys()):
        now = live.get(task)
        same = now is not None and copied.get(task) == now and old.get(task) == now[:2]
        if not same:
            differing.append(task)
    return differing


def rows_differ(conn: sqlite3.Connection, table: Table) -> bool:
    """Whether the unit's rows of *table* in the live pair are not those in the archive."""
    columns = shared_columns(conn, table.live(), table.old())
    where = table.of_unit()
    row = conn.execute(
        f"SELECT (SELECT count(*) FROM {table.live()} {where}) "
        f"!= (SELECT count(*) FROM {table.old()} {where}) "
        f"OR EXISTS (SELECT {columns} FROM {table.live()} {where} "
        f"EXCEPT SELECT {columns} FROM {table.old()} {where})"
    ).fetchone()
    return bool(row[0])


def copy_out(conn: sqlite3.Connection, table: Table) -> None:
    """Make the archive hold the unit's rows of *table* as the live pair has them."""
    columns = shared_columns(conn, table.live(), table.old())
    where = table.of_unit()
    conn.execute(f"DELETE FROM {table.old()} {where}")
    conn.execute(
        f"INSERT INTO {table.old()} ({columns}) "
        f"SELECT {columns} FROM {table.live()} {where} ORDER BY rowid"
    )


def _event_columns(conn: sqlite3.Connection, src: str, dst: str) -> str:
    """The columns an event travels with from *src* to *dst*: all but its id.

    The id is the row number the table it was written to gave it, and
    means nothing in another file: one that was made anew since counts
    from 1 again.  Readers order a task's events by ``seq``.
    """
    columns = shared_columns(conn, src, dst).split(", ")
    return ", ".join(column for column in columns if column != '"id"')


def copy_events_out(conn: sqlite3.Connection, tasks: list[str]) -> None:
    """Make the archive hold the events of *tasks* as the live pair has them.

    What the live events of each task read as is noted in the
    transaction of its copy, for :func:`event_differences`.
    """
    if not tasks:
        return
    columns = _event_columns(conn, EVENTS.live(), EVENTS.old())
    for task in tasks:
        conn.execute(f"DELETE FROM {EVENTS.old()} WHERE task_id = ?", (task,))
        conn.execute(
            f"INSERT INTO {EVENTS.old()} ({columns}) "
            f"SELECT {columns} FROM {EVENTS.live()} WHERE task_id = ? ORDER BY seq",
            (task,),
        )
        conn.execute("DELETE FROM temp.unit_copied WHERE task_id = ?", (task,))
        conn.execute(
            "INSERT INTO temp.unit_copied " + _PRINT_SQL.format(tasks="= ?"), (task,)
        )


def copy_back(conn: sqlite3.Connection, table: Table) -> None:
    """Give the live pair the unit's rows of *table* it lacks; a row it has stays as it is."""
    columns = shared_columns(conn, table.old(), table.live())
    conn.execute(
        f"INSERT OR IGNORE INTO {table.live()} ({columns}) "
        f"SELECT {columns} FROM {table.old()} {table.of_unit()} ORDER BY rowid"
    )


def archived_event_counts(conn: sqlite3.Connection) -> list[tuple[str, int]]:
    """Each task of the unit that has events in the archive, with how many."""
    rows = conn.execute(
        f"SELECT task_id, count(*) FROM {EVENTS.old()} {EVENTS.of_unit()} GROUP BY task_id"
    ).fetchall()
    return [(str(row[0]), int(row[1])) for row in rows]


def copy_events_back(conn: sqlite3.Connection, tasks: list[str]) -> None:
    """Give the live pair the events of *tasks* that it lacks (by ``seq``), in ``seq`` order."""
    columns = _event_columns(conn, EVENTS.old(), EVENTS.live())
    for task in tasks:
        conn.execute(
            f"INSERT INTO {EVENTS.live()} ({columns}) "
            f"SELECT {columns} FROM {EVENTS.old()} o WHERE o.task_id = ? "
            f"AND NOT EXISTS (SELECT 1 FROM {EVENTS.live()} l "
            "WHERE l.task_id = o.task_id AND l.seq = o.seq) ORDER BY o.seq",
            (task,),
        )


def record_chat_owners(conn: sqlite3.Connection) -> None:
    """Write down whose each chat of the unit is, for the chats the live history file has no row of.

    Who may use a chat is decided in the live history file
    (``chat_owners``), where the answer stays when the chat leaves.  A
    chat without a row is the user's of its oldest task, one that is
    no sub-agent's when it has such a task
    (``persistence._chat_owners``), which can be asked only while the
    tasks are there: a chat that has neither row nor task is anybody's,
    as one that was never used is.
    """
    conn.execute(
        f"INSERT OR IGNORE INTO main.{OWNER_TABLE} (chat_id, user) "
        "SELECT c.id, (SELECT COALESCE(t.user, '') FROM main.task_history t "
        f"WHERE t.chat_id = c.id ORDER BY {NOT_SUBAGENT} DESC, t.timestamp ASC, t.rowid ASC "
        "LIMIT 1) FROM temp.unit_chats c WHERE c.id != '' "
        "AND EXISTS (SELECT 1 FROM main.task_history t WHERE t.chat_id = c.id)"
    )


def keep_user_marks(conn: sqlite3.Connection) -> None:
    """Give the live summary row of each chat of the unit what only its archived row says.

    A chat that was in both places has two rows, of which the live
    one stays (:func:`copy_back`): the title the user gave the chat
    and the project it is in are taken from the archived row where the
    live one has none.  A project that was deleted while the chat lay
    in the archive is none of the chat's any more: deleting a project
    takes the live chats out of it, and those are the ones it reaches.
    """
    for column in ("user_summary", "project_id"):
        theirs = (
            f"SELECT o.{column} FROM old.chat_summaries o "
            f"WHERE o.chat_id = main.chat_summaries.chat_id AND COALESCE(o.{column}, '') != ''"
        )
        conn.execute(
            f"UPDATE main.chat_summaries SET {column} = ({theirs}) "
            f"WHERE chat_id IN (SELECT id FROM temp.unit_chats) "
            f"AND COALESCE({column}, '') = '' AND EXISTS ({theirs})"
        )
    conn.execute(
        "UPDATE main.chat_summaries SET project_id = '' "
        "WHERE chat_id IN (SELECT id FROM temp.unit_chats) AND COALESCE(project_id, '') != '' "
        "AND project_id NOT IN (SELECT id FROM main.projects)"
    )


def live_events_archived(conn: sqlite3.Connection, task_id: str) -> bool:
    """Whether the archive holds every event, and the stub marks, the live pair has of *task_id*."""
    new_event = conn.execute(
        f"SELECT 1 FROM {EVENTS.live()} l WHERE l.task_id = ? AND NOT EXISTS "
        f"(SELECT 1 FROM {EVENTS.old()} o WHERE o.task_id = l.task_id AND o.seq = l.seq) LIMIT 1",
        (task_id,),
    ).fetchone()
    new_stub = conn.execute(
        f"SELECT 1 FROM {STUBS.live()} l WHERE l.task_id = ? AND NOT EXISTS "
        f"(SELECT 1 FROM {STUBS.old()} o WHERE o.task_id = l.task_id) LIMIT 1",
        (task_id,),
    ).fetchone()
    return new_event is None and new_stub is None


def missing_in_live(conn: sqlite3.Connection) -> bool:
    """Whether the archive holds a row of the unit that the live pair does not."""
    checks = [
        f"SELECT 1 FROM {EVENTS.old()} o {EVENTS.of_unit()} AND NOT EXISTS "
        f"(SELECT 1 FROM {EVENTS.live()} l WHERE l.task_id = o.task_id AND l.seq = o.seq)"
    ]
    for table in TABLES:
        primary = table.primary or table.key
        checks.append(
            f"SELECT 1 FROM {table.old()} o {table.of_unit()} AND NOT EXISTS "
            f"(SELECT 1 FROM {table.live()} l WHERE l.{primary} = o.{primary})"
        )
    return any(conn.execute(sql + " LIMIT 1").fetchone() is not None for sql in checks)


def delete_unit_rows(conn: sqlite3.Connection, table: Table, live: bool) -> int:
    """Delete the unit's rows of *table* from the live pair (*live*) or from the archive.

    Returns:
        The number of rows deleted.
    """
    name = table.live() if live else table.old()
    return int(conn.execute(f"DELETE FROM {name} {table.of_unit()}").rowcount)


_ARCHIVED_ONLY = (
    "(SELECT u.id FROM temp.unit_tasks u WHERE u.id IN (SELECT id FROM old.task_history) "
    "AND NOT EXISTS (SELECT 1 FROM main.task_history m WHERE m.id = u.id))"
)
"""The tasks of the unit whose row is in the archive and not in the live history file.

``NOT EXISTS`` and not ``NOT IN``: a history file can hold a row whose
id is NULL, and ``NOT IN`` a list with a NULL is true of no id at all.
"""


def purge_live_events(conn: sqlite3.Connection, limit: int) -> int:
    """Delete from the live events file up to *limit* archived events of the unit's tasks.

    Only of a task whose row is in the archive and not in the live
    history file, and only what the archive holds of it, both looked
    up in the transaction of the delete: a task that was brought back
    in the meantime keeps its events, and an event written since the
    task was copied stays, for the next pass to merge the unit back
    with (``history_archive._tidy``).  The row of its stub transcript
    goes with the last of them.

    Returns:
        The number of events deleted; fewer than *limit* when none is left.
    """
    deleted = int(conn.execute(
        f"DELETE FROM {EVENTS.live()} WHERE id IN (SELECT l.id FROM {EVENTS.live()} l "
        f"WHERE l.task_id IN {_ARCHIVED_ONLY} AND EXISTS (SELECT 1 FROM {EVENTS.old()} o "
        "WHERE o.task_id = l.task_id AND o.seq = l.seq) LIMIT ?)",
        (limit,),
    ).rowcount)
    if deleted < limit:
        conn.execute(
            f"DELETE FROM {STUBS.live()} WHERE task_id IN {_ARCHIVED_ONLY} "
            f"AND task_id IN (SELECT task_id FROM {STUBS.old()})"
        )
    return deleted


def drop_archived_copy(conn: sqlite3.Connection) -> None:
    """Delete from the archive what was copied there of the unit, which stays in the live pair.

    The rows of the unit's tasks; the summary of a chat goes only when
    the archive holds no other task of that chat.
    """
    delete_unit_rows(conn, EVENTS, live=False)
    for table in TABLES:
        if not table.by_chat:
            delete_unit_rows(conn, table, live=False)
    conn.execute(
        "DELETE FROM old.chat_summaries WHERE chat_id IN (SELECT id FROM temp.unit_chats) "
        "AND NOT EXISTS (SELECT 1 FROM old.task_history t WHERE t.chat_id = chat_summaries.chat_id)"
    )


_GIVEN_UP_SQL = (
    "SELECT o.id, o.chat_id FROM old.task_history o "
    "WHERE COALESCE(o.machine, '') != '' AND o.id IN (SELECT id FROM main.taken_back)"
)
"""The archived copies of tasks this machine was told to hold no copy of.

A sync records such a task in ``taken_back`` of the live history file
and removes the copy it finds in the live pair; it does not write the
archive (``kiss.scripts.sync_db._take_back``, whose rule this is: a
task that ran on this machine stays, whoever names it).
"""

_OF_A_CHAT = (
    ("shares", "kind = 'chat' AND object_id = ?1"),
    (OWNER_TABLE, "chat_id = ?1"),
    ("write_requests", "chat_id = ?1"),
)
"""What the live history file says of a chat whatever file its tasks are in.

Each table with the condition that a row is the chat ``?1``'s: who it
is shared with, whose it is, and the messages that wait for its owner.
"""

_ENDS_FOLLOW_UPS = (
    "DELETE FROM main.shares WHERE kind = 'task' AND mode IN ('full', 'ask') "
    "AND grantee IN (SELECT s.grantee FROM main.shares s WHERE s.kind = 'task' "
    "AND s.mode IN ('full', 'ask') AND s.object_id = ?1) "
    "AND object_id IN (SELECT t.id FROM {place}.task_history t WHERE t.chat_id = ?2 AND "
    "CASE WHEN instr(shares.grantee, '@') THEN t.user = shares.grantee "
    "ELSE COALESCE(t.user, '') NOT IN ('', shares.granted_by) END) "
    "AND NOT EXISTS (SELECT 1 FROM main.task_history WHERE id = ?1)"
)
"""Ends what the shares of the task ``?1`` of the chat ``?2`` allowed their grantees to write.

Whoever was shared a task in full mode or with ask got the same share
of each task they added to its chat after it, and loses it with that
share.  A sync applies the rule to the tasks of the live history file
when it takes a live copy
(``kiss.scripts.carry_over_tables.END_FOLLOW_UP_SHARES``, whose rule
this is); this is the same for the tasks of the history file *place*,
with the chat as that statement compares it: ``''`` is one, NULL none.
"""


def drop_given_up(conn: sqlite3.Connection) -> int:
    """Delete, in the caller's transaction, every copy the archive holds of a task to give up.

    With the archived rows of such a task goes what the live pair
    holds of it without its row: the events a sync wrote for it after
    it left, what a restore that did not end had copied, and its
    shares with what they allowed their grantees to write
    (:data:`_ENDS_FOLLOW_UPS`; a row of it in the live history file is
    the sync's to take).  The archived summary of its chat goes when
    the archive holds no other task of the chat.  Otherwise what that
    row says of the chat's tasks is cleared, as the web app clears it
    before it works a summary out again: its words may be the prompt's
    of the task that went, and it is worked out anew when the chat
    comes back.  A chat left without a task in either history file loses
    what the live one says of it (:data:`_OF_A_CHAT`), as with the
    last copy a sync takes itself
    (``kiss.scripts.carry_over_tables.forget_deleted``).  The tasks
    leave the unit at hand.  No deletion is recorded: it would travel
    to the machine the task ran on.

    Returns:
        The number of copies deleted; the caller empties the logs of
        the live pair after its transaction when there was one
        (:func:`empty_live_logs`).
    """
    if not has_schema_table(conn, "main", "taken_back"):
        return 0
    copies = conn.execute(_GIVEN_UP_SQL).fetchall()
    tasks = [(str(row[0]),) for row in copies]
    chats = sorted({(str(row[1]),) for row in copies if row[1]})
    for table in (EVENTS, *TABLES):
        if not table.by_chat:
            conn.executemany(f"DELETE FROM {table.old()} WHERE {table.key} = ?", tasks)
            conn.executemany(
                f"DELETE FROM {table.live()} WHERE {table.key} = ?1 "
                "AND NOT EXISTS (SELECT 1 FROM main.task_history WHERE id = ?1)",
                tasks,
            )
    for place in ("main", "old"):
        conn.executemany(_ENDS_FOLLOW_UPS.format(place=place), copies)
    conn.executemany(
        "DELETE FROM main.shares WHERE kind = 'task' AND object_id = ?1 "
        "AND NOT EXISTS (SELECT 1 FROM main.task_history WHERE id = ?1)",
        tasks,
    )
    conn.executemany("DELETE FROM temp.unit_tasks WHERE id = ?", tasks)
    conn.executemany(
        "DELETE FROM old.chat_summaries WHERE chat_id = ?1 "
        "AND NOT EXISTS (SELECT 1 FROM old.task_history WHERE chat_id = ?1)",
        chats,
    )
    conn.executemany(
        "UPDATE old.chat_summaries SET summary = '', last_launched = 0, last_finished = 0 "
        "WHERE chat_id = ?",
        chats,
    )
    for name, of_the_chat in _OF_A_CHAT:
        conn.executemany(
            f"DELETE FROM main.{name} WHERE {of_the_chat} "
            "AND NOT EXISTS (SELECT 1 FROM main.task_history WHERE chat_id = ?1) "
            "AND NOT EXISTS (SELECT 1 FROM old.task_history WHERE chat_id = ?1)",
            chats,
        )
    return len(tasks)


_LOG_WAIT_MS = 2000
"""Milliseconds :func:`empty_live_logs` waits for those who read or write a live file."""


def empty_live_logs(conn: sqlite3.Connection) -> None:
    """Copy the logs of the live pair into its two files and cut them, outside a transaction.

    A row this connection deleted is overwritten in the log of the
    file's writes first: the file keeps the old page until the log is
    copied into it, and the log keeps what was written to it before.
    A sync does the same after it removed copies itself
    (``kiss.scripts.sync_db._empty_log``).  A reader that stays longer
    than :data:`_LOG_WAIT_MS` keeps the log, and an error of SQLite
    here undoes nothing: SQLite copies and reuses the log by itself
    later.
    """
    with contextlib.suppress(sqlite3.Error):
        conn.execute(f"PRAGMA busy_timeout = {_LOG_WAIT_MS}")
        for schema in ("main", EVENTS_SCHEMA):
            conn.execute(f"PRAGMA {schema}.wal_checkpoint(TRUNCATE)")
    conn.execute(f"PRAGMA busy_timeout = {int(BUSY_TIMEOUT_S * 1000)}")


_NO_ROW_SQL = (
    "NOT EXISTS (SELECT 1 FROM old.task_history o WHERE o.id = task_id) "
    "AND NOT EXISTS (SELECT 1 FROM main.task_history m WHERE m.id = task_id)"
)
"""That the task ``task_id`` has a row in neither history file (see :data:`_ARCHIVED_ONLY`)."""

_OWNERLESS_SQL = (
    # Each task that has events in the archive, one index seek per task.
    "WITH RECURSIVE seen(task_id) AS ("
    f"SELECT min(task_id) FROM {EVENTS.old()} UNION ALL "
    f"SELECT (SELECT min(task_id) FROM {EVENTS.old()} WHERE task_id > seen.task_id) "
    "FROM seen WHERE seen.task_id IS NOT NULL) "
    f"SELECT task_id FROM seen WHERE task_id IS NOT NULL AND {_NO_ROW_SQL}"
)


def drop_ownerless_archived_events(conn: sqlite3.Connection) -> int:
    """Delete the archived events of tasks that have a row in neither history file.

    Events are copied into the archive before the rows of their tasks;
    a process that died in between left them, and when the task was
    deleted since, nothing else would ever remove them.

    Returns:
        The number of tasks whose events were deleted.
    """
    tasks = [str(row[0]) for row in conn.execute(_OWNERLESS_SQL).fetchall()]
    for task in tasks:
        conn.execute(f"DELETE FROM {EVENTS.old()} WHERE task_id = ?", (task,))
    conn.execute(f"DELETE FROM {STUBS.old()} WHERE {_NO_ROW_SQL}")
    return len(tasks)
