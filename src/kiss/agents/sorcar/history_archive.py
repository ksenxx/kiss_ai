# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The archive of a task database: the chats nobody used for a while.

``history.db`` and ``events.db`` hold what was used in the last
:data:`LIVE_DAYS` days; everything older is moved, once a day, into
the pair beside them, ``history.old.db`` and ``events.old.db``
(:func:`~kiss.agents.sorcar.db_files.archive_db_path`).  KISS Sorcar
reads and writes the live pair only.  A search of the prompts goes on
into the archive (:func:`archive_view`), and a chat found there is
moved back when it is opened, continued or deleted (:func:`ensure_live`).

What is moved is a *unit*: the tasks of a chat, the sub-tasks under
them, the chats of those sub-tasks, and so on (the rows tied by a
common ``chat_id`` or by ``parent_task_id``).  A unit is in one place
only, so a chat is never listed or continued with half of its tasks.
It is archived when every task in it started and ended more than
:data:`LIVE_DAYS` days ago, none is still run by a live process, none
and no chat of it is pinned or a favourite, and it was not brought
back within that time.

With its ``task_history`` rows a unit takes the events and what else
the delete path removes with a task, and the summaries of its chats
(:data:`~kiss.agents.sorcar.archive_moves.TABLES`).  The rows that say
who may see a chat (its owner, its shares, the write requests) stay in
``history.db``, and so do the projects and the tombstones: who may
read an archived chat is decided by the same rows as before.

A commit that spans database files is atomic in each file, not across
them, so no step relies on one.  Rows are first copied to where they
go and committed there; they are deleted from where they were in a
later transaction, which first proves that both places hold the same
rows.  A process that dies in between leaves a unit in both places;
the next pass (:func:`run`) or the next :func:`ensure_live` merges it
back into the live pair, where its rows win.  The events of an
archived task are deleted from ``events.db`` last and a few thousand
at a time, so that no writer waits long.

A writer that knows the live pair only (a sync from another machine,
``kiss.scripts.sync_db``) can add a task to an archived chat, events
to an archived task, or the record of a deletion that applies to one.
Every pass first makes such a unit whole again, in the live pair, and
carries the deletion out (:func:`_tidy`).  A sync also records the
tasks this machine is to hold no copy of.  Neither such a copy nor a
deleted task comes back alive, with a pass or when its chat is named
(:func:`_restore_unit`).

A history that keeps its events itself (a database of an earlier
release whose events were not moved out yet) or stays one file
(:func:`~kiss.agents.sorcar.db_files.stays_single_file`) has no
archive: :func:`run` does nothing there.
"""

from __future__ import annotations

import contextlib
import logging
import operator
import os
import shutil
import sqlite3
import threading
import time
from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO

from kiss.agents.sorcar import archive_moves as moves
from kiss.agents.sorcar import events_split, persistence
from kiss.agents.sorcar.chat_summary import upsert_chat_summary
from kiss.agents.sorcar.db_files import (
    archive_db_path,
    events_schema,
    main_db_path,
    stays_single_file,
)
from kiss.core.file_lock import lock_exclusive

logger = logging.getLogger(__name__)

LIVE_DAYS = 30.0
"""Days a unit stays in the live pair after its last task ended (or it was brought back)."""

RUN_EVERY_S = 24 * 3600.0
"""Seconds between two passes of the daily archiver (:func:`run` with ``every``)."""

_EVENT_BATCH = 20_000
"""Most events one transaction copies into or deletes from the live events file."""

_PAUSE_S = 0.01
"""The shortest rest between two such transactions, for the writers that wait."""

_MIN_FREE_BYTES = 2 * 1024**3
"""Free bytes the disk of the database must have for a pass to move a unit.

A unit is written to the archive before anything of it is deleted,
and the live files do not shrink when it is: a pass on a disk that is
nearly full would take the room every other writer needs.
"""

_RESTORE_ATTEMPTS = 3
"""Times :func:`_restore_unit` copies a unit before it gives up proving the copy complete."""

_LOCK_WAIT_S = 600.0
"""Longest :func:`restore_everything` waits for a pass of another process to end."""

_OPEN_WAIT_S = 5.0
"""The same for a caller that is opening the database, which tries again at its next start."""


@dataclass
class Report:
    """What one pass of :func:`run` did."""

    tasks: int = 0
    """Tasks moved into the archive."""
    events: int = 0
    """Events deleted from the live events file."""
    complete: bool = False
    """Whether every unit that was due was looked at (the pass had the lock and was not stopped)."""
    skipped: list[str] = field(default_factory=list)
    """A task of each unit that was due and stays: it changed under the pass, or the move failed."""


@dataclass
class _Unit:
    """The tasks and chats of a unit of the live pair, and when one of them was last worked on."""

    tasks: list[str]
    chats: list[str]
    last_used: float


def has_archive() -> bool:
    """Whether the active database has an archive on disk."""
    return os.path.exists(archive_db_path(persistence._current_db_path()))


def stamp() -> tuple[object, ...] | None:
    """Return what differs whenever the archive of the active database holds something else.

    For a reader that keeps what it worked out from the archive (the
    spend of its tasks) for as long as that stays true: the archive's
    history file and that file's write-ahead log, each with its size
    and the time it was last written.  A log that holds nothing counts
    as none: a connection that only reads makes one and leaves it.
    Which of the archive's rows :func:`archive_view` shows also
    depends on the live history file, whose copy of a task hides the
    archived one: such a reader watches that file too
    (``persistence._from_archive``).

    Returns:
        The stamp, ``None`` for a database without an archive.
    """
    path = archive_db_path(persistence._current_db_path())
    try:
        status = os.stat(path)
    except FileNotFoundError:
        return None
    try:
        log = os.stat(path + "-wal")
    except FileNotFoundError:
        written: tuple[int, int] = (0, 0)
    else:
        written = (log.st_mtime_ns, log.st_size) if log.st_size else (0, 0)
    return (path, status.st_mtime_ns, status.st_size, *written)


def _stopped(stop: threading.Event | None) -> bool:
    """Whether the caller asked the pass to end."""
    return stop is not None and stop.is_set()


_ROWS_SQL = (
    "SELECT id, chat_id, parent_task_id, timestamp, end_ts, is_favorite, is_pinned, owner, "
    "id IN (SELECT task_id FROM main.swept_tasks) AS swept FROM main.task_history "
)
"""What :func:`_held` and :func:`_live_units` read of each task row."""


def _last_used(row: sqlite3.Row) -> float:
    """When the task of *row* was last worked on, in epoch seconds: its end, else its start."""
    return max(
        persistence._safe_float(row["timestamp"]), persistence._safe_int(row["end_ts"]) / 1000.0
    )


def _held(row: sqlite3.Row, cutoff: float, dead_owners: set[str]) -> bool:
    """Whether the task of *row* keeps its unit in the live pair.

    It was worked on after *cutoff*, it is pinned or a favourite, or
    it has not ended and its owner is not known to be gone: the rule
    by which a delete leaves a running task alone
    (``persistence._idle_owners``).
    """
    if _last_used(row) >= cutoff or row["is_favorite"] or row["is_pinned"]:
        return True
    return (
        not persistence._is_finished(row)
        and persistence._safe_str(row["owner"]) not in dead_owners
    )


def _dead_owners(rows: list[sqlite3.Row]) -> set[str]:
    """The owners of the unfinished tasks of *rows* whose process is gone, and ``""`` (none named).

    The probes touch the filesystem: made with no lock and no transaction held.
    """
    owners = {
        persistence._safe_str(row["owner"]) for row in rows if not persistence._is_finished(row)
    }
    return {owner for owner in owners if not persistence._owner_is_alive(owner)} | {""}


def _root(parent: dict[str, str], node: str) -> str:
    """The representative of *node*'s set in the union-find forest *parent*."""
    while parent[node] != node:
        parent[node] = parent[parent[node]]
        node = parent[node]
    return node


def _live_units(rows: list[sqlite3.Row]) -> list[list[sqlite3.Row]]:
    """Group the task rows of the live history file into units.

    Two rows are in one unit when they have the same non-empty
    ``chat_id`` or one names the other as its ``parent_task_id``,
    directly or through other rows.
    """
    ids = {str(row["id"]) for row in rows}
    parent: dict[str, str] = {}
    for row in rows:
        task = "task:" + str(row["id"])
        parent.setdefault(task, task)
        ties = []
        chat = persistence._safe_str(row["chat_id"])
        if chat:
            ties.append("chat:" + chat)
        above = persistence._safe_str(row["parent_task_id"])
        if above in ids:
            ties.append("task:" + above)
        for other in ties:
            parent.setdefault(other, other)
            parent[_root(parent, task)] = _root(parent, other)
    units: dict[str, list[sqlite3.Row]] = {}
    for row in rows:
        units.setdefault(_root(parent, "task:" + str(row["id"])), []).append(row)
    return list(units.values())


def _due_units(db: sqlite3.Connection, cutoff: float) -> tuple[list[_Unit], set[str]]:
    """Find the units of the live pair that nothing holds there, the longest unused first.

    Returns:
        The units, and the owners whose unfinished rows hold no unit
        (:func:`_dead_owners`), for the look each move takes again in
        its transaction (:func:`_require_due`).
    """
    # A row whose id is NULL names no task: nothing could move it.
    rows = db.execute(_ROWS_SQL + "WHERE id IS NOT NULL").fetchall()
    dead = _dead_owners(rows)
    marked = db.execute(
        "SELECT chat_id FROM main.chat_summaries WHERE is_pinned != 0 OR is_favorite != 0"
    ).fetchall()
    kept_chats = {str(row[0]) for row in marked}
    back = db.execute(
        "SELECT task_id FROM main.restored_tasks WHERE restored_ts >= ?", (cutoff,)
    ).fetchall()
    brought_back = {str(row[0]) for row in back}
    due = []
    for unit_rows in _live_units(rows):
        tasks = [str(row["id"]) for row in unit_rows]
        chats = sorted({persistence._safe_str(row["chat_id"]) for row in unit_rows} - {""})
        if (
            any(_held(row, cutoff, dead) for row in unit_rows)
            or kept_chats.intersection(chats)
            or brought_back.intersection(tasks)
        ):
            continue
        due.append(_Unit(tasks, chats, max(_last_used(row) for row in unit_rows)))
    due.sort(key=operator.attrgetter("last_used"))
    return due, dead


_NOT_DUE_SQL = (
    # Another task of one of the unit's chats,
    "SELECT 1 FROM main.task_history WHERE chat_id IN (SELECT id FROM temp.unit_chats) "
    "AND id NOT IN (SELECT id FROM temp.unit_tasks)",
    # another sub-task of one of its tasks,
    "SELECT 1 FROM main.task_history WHERE parent_task_id IN (SELECT id FROM temp.unit_tasks) "
    "AND id NOT IN (SELECT id FROM temp.unit_tasks)",
    # another task that one of its tasks is a sub-task of,
    "SELECT 1 FROM main.task_history t JOIN main.task_history p ON p.id = t.parent_task_id "
    "WHERE t.id IN (SELECT id FROM temp.unit_tasks) "
    "AND p.id NOT IN (SELECT id FROM temp.unit_tasks)",
    # another chat of one of its tasks,
    "SELECT 1 FROM main.task_history WHERE id IN (SELECT id FROM temp.unit_tasks) "
    "AND COALESCE(chat_id, '') != '' AND chat_id NOT IN (SELECT id FROM temp.unit_chats)",
    # a pin or a star on one of its chats,
    "SELECT 1 FROM main.chat_summaries WHERE chat_id IN (SELECT id FROM temp.unit_chats) "
    "AND (is_pinned != 0 OR is_favorite != 0)",
)
"""Each finds a row when the unit at hand grew or got a mark since it was planned."""


def _require_due(conn: sqlite3.Connection, unit: _Unit, cutoff: float, dead: set[str]) -> None:
    """Prove, in the caller's transaction, that the unit at hand is the planned one and still due.

    Raises:
        moves.UnitChangedError: When a task was added to it, removed from
            it, worked on, marked or brought back since the plan.
    """
    rows = conn.execute(_ROWS_SQL + "WHERE id IN (SELECT id FROM temp.unit_tasks)").fetchall()
    if len(rows) != len(unit.tasks) or any(_held(row, cutoff, dead) for row in rows):
        raise moves.UnitChangedError
    for sql in _NOT_DUE_SQL:
        if conn.execute(sql + " LIMIT 1").fetchone() is not None:
            raise moves.UnitChangedError
    back = conn.execute(
        "SELECT 1 FROM main.restored_tasks WHERE task_id IN (SELECT id FROM temp.unit_tasks) "
        "AND restored_ts >= ? LIMIT 1",
        (cutoff,),
    ).fetchone()
    if back is not None:
        raise moves.UnitChangedError


def _archive_unit(conn: sqlite3.Connection, unit: _Unit, cutoff: float, dead: set[str]) -> None:
    """Move *unit* out of the live history file into the archive.

    Its events are copied first, while every writer goes on.  Under
    the write lock the rest is copied and committed, and then, once
    both places are proved to hold the same rows, deleted from the
    live history file.  The events stay in the live events file,
    reachable by nobody, until :func:`_purge_events` deletes them.

    Raises:
        moves.UnitChangedError: When the unit is not the planned one any
            more; the live pair is as it was.
    """
    moves.set_unit(conn, unit.tasks, unit.chats)
    changed = moves.event_differences(conn)
    if changed:
        with moves.txn(conn):
            moves.copy_events_out(conn, changed)
    with persistence._rw_lock.write_lock():
        with moves.txn(conn, "IMMEDIATE"):
            _require_due(conn, unit, cutoff, dead)
            # Whose a chat is stays in the live file, where who may see a row is decided:
            # said now for a chat that has no row of it.
            moves.record_chat_owners(conn)
            moves.copy_events_out(conn, moves.event_differences(conn))
            for table in moves.TABLES:
                moves.copy_out(conn, table)
        with moves.txn(conn, "IMMEDIATE"):
            _require_due(conn, unit, cutoff, dead)
            if moves.event_differences(conn) or any(
                moves.rows_differ(conn, table) for table in moves.TABLES
            ):
                raise moves.UnitChangedError
            for table in moves.HISTORY_TABLES:
                moves.delete_unit_rows(conn, table, live=True)
            conn.execute(
                "DELETE FROM main.restored_tasks "
                "WHERE task_id IN (SELECT id FROM temp.unit_tasks)"
            )


def _purge_events(conn: sqlite3.Connection, stop: threading.Event | None) -> int:
    """Delete from the live events file the events of the unit's tasks that are archived.

    A few thousand per transaction (:data:`_EVENT_BATCH`), each of
    which looks again whether the task is still out of the live
    history file.  The readers of this process are not kept out:
    nobody reads the events of a task that has no row.  After each
    transaction the pass rests for as long as it took, so the writers
    that waited get the file as often as the pass does.  What a
    stopped pass leaves is deleted by the next one (:func:`_tidy`).

    Returns:
        The number of events deleted.
    """
    total = 0
    while not _stopped(stop):
        started = time.monotonic()
        with moves.txn(conn, "IMMEDIATE"):
            deleted = moves.purge_live_events(conn, _EVENT_BATCH)
        total += deleted
        if deleted < _EVENT_BATCH:
            break
        time.sleep(max(_PAUSE_S, time.monotonic() - started))
    return total


def _readers_out(exclusive: bool) -> contextlib.AbstractContextManager[object]:
    """The write lock of this process's connections, or nothing when not *exclusive*."""
    return persistence._rw_lock.write_lock() if exclusive else contextlib.nullcontext()


def _copy_events_back(conn: sqlite3.Connection, tasks: list[str], exclusive: bool) -> None:
    """Copy the archived events of *tasks* into the live events file, in one transaction.

    A copy this machine was told to give up goes in that transaction
    instead (:func:`moves.drop_given_up`): no event of one is written
    to the live pair once a sync has recorded it.
    """
    if not tasks:
        return
    with _readers_out(exclusive), moves.txn(conn, "IMMEDIATE"):
        gave_up = moves.drop_given_up(conn)
        moves.copy_events_back(conn, tasks)
    if gave_up:
        moves.empty_live_logs(conn)


def _restore_unit(conn: sqlite3.Connection, stamp: float, exclusive: bool = True) -> list[str]:
    """Move the unit at hand from the archive back into the live pair, less what has to go.

    The live pair gets the rows it lacks, and keeps the ones it has:
    the events first, a few thousand per transaction (they show only
    once their task row is there), then the rest with the task rows.
    The unit is deleted from the archive, events first, once the live
    pair is proved to hold every row of it; a process that purges the
    events of archived tasks at that moment (:func:`_purge_events`)
    makes the copy start over.

    Nothing comes back alive that has to go.  A copy this machine was
    told to give up is deleted instead of copied
    (:func:`moves.drop_given_up`): in each transaction that copies
    events and in the one that makes the task rows live, which a sync
    that names one either precedes or finds the row of; the logs of
    the live pair are emptied after a transaction in which one went
    (:func:`moves.empty_live_logs`).  A task that a recorded deletion
    applies to is deleted once the unit is back
    (:func:`_carry_out_deletions`), unless the process has no
    connection to the database yet (not *exclusive*): the deletion
    then waits for the next sync, as one of a running task does.

    Args:
        conn: The connection of :func:`moves.open_pairs`, its unit set.
        stamp: The time to note the unit as brought back at, which
            keeps it in the live pair for :data:`LIVE_DAYS` more days;
            0 notes nothing (a unit that was in both places).
        exclusive: Whether to keep the readers of this process out of
            each step (``persistence._rw_lock``).  False only for a
            database the process has no connection to yet, whose
            caller may hold that lock (:func:`restore_everything`).

    Returns:
        The chats of the unit.

    Raises:
        sqlite3.Error: When a copy fails or the live pair keeps losing
            rows of the unit; the archive still holds all of it.
    """
    chats = [str(row[0]) for row in conn.execute("SELECT id FROM temp.unit_chats").fetchall()]
    for _attempt in range(_RESTORE_ATTEMPTS):
        batch: list[str] = []
        size = 0
        for task, count in moves.archived_event_counts(conn):
            batch.append(task)
            size += count
            if size >= _EVENT_BATCH:
                _copy_events_back(conn, batch, exclusive)
                batch, size = [], 0
        _copy_events_back(conn, batch, exclusive)
        with _readers_out(exclusive):
            with moves.txn(conn, "IMMEDIATE"):
                gave_up = moves.drop_given_up(conn)
                for table in moves.TABLES:
                    moves.copy_back(conn, table)
                # A chat that had tasks in both places kept its live row: it gets what
                # the user set on the archived one, and says what all its tasks make it.
                moves.keep_user_marks(conn)
                for chat in chats:
                    upsert_chat_summary(conn, chat)
                if stamp:
                    conn.execute(
                        "INSERT OR REPLACE INTO main.restored_tasks (task_id, restored_ts) "
                        "SELECT id, ? FROM temp.unit_tasks",
                        (stamp,),
                    )
            if gave_up:
                moves.empty_live_logs(conn)
            with moves.txn(conn, "IMMEDIATE"):
                complete = not moves.missing_in_live(conn)
                if complete:
                    moves.delete_unit_rows(conn, moves.EVENTS, live=False)
                    moves.delete_unit_rows(conn, moves.STUBS, live=False)
            if not complete:
                continue
            with moves.txn(conn, "IMMEDIATE"):
                for table in moves.HISTORY_TABLES:
                    moves.delete_unit_rows(conn, table, live=False)
        if exclusive:
            _carry_out_deletions(conn)
        return chats
    raise sqlite3.OperationalError("an archived unit could not be proved complete in the live pair")


_TIED_SQL = (
    "SELECT o.id FROM old.task_history o WHERE "
    # The task itself,
    "EXISTS (SELECT 1 FROM main.task_history m WHERE m.id = o.id) "
    # another task of its chat (a row whose id is NULL is none: see _due_units),
    "OR (COALESCE(o.chat_id, '') != '' AND EXISTS (SELECT 1 FROM main.task_history m "
    "WHERE m.chat_id = o.chat_id AND m.id IS NOT NULL)) "
    # a sub-task of it,
    "OR EXISTS (SELECT 1 FROM main.task_history m "
    "WHERE m.parent_task_id = o.id AND m.id IS NOT NULL) "
    # or the task it is a sub-task of.
    "OR (COALESCE(o.parent_task_id, '') != '' "
    "AND EXISTS (SELECT 1 FROM main.task_history m WHERE m.id = o.parent_task_id)) "
    "LIMIT 1"
)
"""An archived task whose unit has a row in the live history file.

Left by a pass or a restore that did not end, or made by a writer
that does not ask for the chat first (:func:`ensure_live`): a sync
from another machine (``kiss.scripts.sync_db``) adds the rows that
machine has to the live pair.
"""

_DELETED_SQL = (
    "SELECT o.id FROM {place}.task_history o WHERE "
    "(EXISTS (SELECT 1 FROM main.deleted_tasks d "
    "WHERE d.id = o.id AND d.deleted_ts > COALESCE(o.timestamp, 0)) "
    "OR EXISTS (SELECT 1 FROM main.deleted_chats c "
    "WHERE c.chat_id = o.chat_id AND c.deleted_ts > COALESCE(o.timestamp, 0)))"
)
"""The tasks of a history file (*place*: ``old`` or ``main``) that a recorded deletion applies to.

A deletion made on another machine arrives with a sync, which carries
it out on the live pair alone; a task started after it is not its
(the rule of ``sync_db._deleted_task_filter``).
"""

_LEFT_EVENTS_SQL = (
    "SELECT o.id FROM old.task_history o "
    "WHERE NOT EXISTS (SELECT 1 FROM main.task_history m WHERE m.id = o.id) "
    f"AND (EXISTS (SELECT 1 FROM {moves.EVENTS.live()} e WHERE e.task_id = o.id) "
    f"OR EXISTS (SELECT 1 FROM {moves.STUBS.live()} s WHERE s.task_id = o.id))"
)
"""The archived tasks that still have events, or a stub transcript, in the live events file."""


def _carry_out_deletions(conn: sqlite3.Connection) -> None:
    """Delete the tasks of the unit, just brought back, that a recorded deletion applies to.

    As the web app deletes a task (``persistence._delete_task``), on
    the connection of this process: the caller holds neither the write
    lock of its connections, which that takes, nor a transaction.  A
    task that another process still runs stays for now, as a sync
    leaves it: the next sync deletes it.
    """
    deleted = _DELETED_SQL.format(place="main") + " AND o.id IN (SELECT id FROM temp.unit_tasks)"
    for task in [str(row[0]) for row in conn.execute(deleted).fetchall()]:
        try:
            persistence._delete_task(task)
        except persistence.TaskRunningError:
            logger.info("task %s was deleted elsewhere and runs here: it stays for now", task)


def _merge_back(conn: sqlite3.Connection, task_id: str) -> None:
    """Merge the archived unit of task *task_id* into the live pair, where it is the one in use.

    Less what has to go (:func:`_restore_unit`).  It is not noted as
    brought back: nobody asked for it, and it is archived again once
    nothing holds it.
    """
    with _restore_lock:
        if moves.set_archived_unit(conn, task_id=task_id):
            for chat in _restore_unit(conn, 0.0):
                persistence._invalidate_chat_context_cache(chat)


def _tidy(conn: sqlite3.Connection, stop: threading.Event | None) -> None:
    """Make every unit whole again, in one of the two places.

    What a pass or a restore that did not end has left, and what a
    writer that knows only the live pair has made:

    * An archived copy of a task this machine was told to give up is
      removed from the archive, overwritten as in the live pair, with
      the events that waited for it in the live events file, and no
      deletion is recorded: that would travel to the machine the task
      ran on (:func:`moves.drop_given_up`).
    * An archived unit that has a row in the live history file is
      merged back into the live pair (:data:`_TIED_SQL`).
    * An archived task that a deletion applies to is deleted, as the
      web app deletes it: its unit is merged back, which deletes it
      (:data:`_DELETED_SQL`, :func:`_carry_out_deletions`).
    * The events an archived task still has in the live events file
      are deleted there when the archive holds them all; otherwise
      they were written since, and the unit is merged back.
    * The archived events of tasks that exist nowhere any more are
      deleted from the archive.
    """
    with moves.txn(conn, "IMMEDIATE"):
        gave_up = moves.drop_given_up(conn)
    if gave_up:
        moves.empty_live_logs(conn)
    while not _stopped(stop):
        row = conn.execute(_TIED_SQL).fetchone()
        if row is None:
            break
        _merge_back(conn, str(row[0]))
    deleted = conn.execute(_DELETED_SQL.format(place="old")).fetchall()
    for task in [str(row[0]) for row in deleted]:
        if _stopped(stop):
            return
        _merge_back(conn, task)
    purged = []
    for task in [str(row[0]) for row in conn.execute(_LEFT_EVENTS_SQL).fetchall()]:
        if moves.live_events_archived(conn, task):
            purged.append(task)
        else:
            _merge_back(conn, task)
    if purged:
        moves.set_unit(conn, purged, [])
        _purge_events(conn, stop)
    with moves.txn(conn, "IMMEDIATE"):
        moves.drop_ownerless_archived_events(conn)


@contextlib.contextmanager
def _pass_lock(history_path: str, wait: float = 0.0) -> Iterator[IO[str] | None]:
    """Hold the lock of the one process that may archive the database at *history_path*.

    The lock file, ``<history.db>.archive.lock``, holds the time of
    the last pass that archived what was due (:func:`_last_pass`).

    Args:
        history_path: The live history file.
        wait: Seconds to wait for another holder; 0 does not wait.

    Yields:
        The open lock file, or ``None`` when another process holds it.
    """
    with open(history_path + ".archive.lock", "a+", encoding="utf-8") as handle:
        try:
            held = lock_exclusive(handle, blocking=wait > 0, timeout=wait or None)
        except TimeoutError:
            held = False
        yield handle if held else None


def _last_pass(handle: IO[str]) -> float:
    """The time the lock file *handle* records, 0 when it records none."""
    handle.seek(0)
    try:
        return float(handle.read().strip() or 0)
    except ValueError:
        return 0.0


def _move_due_units(
    conn: sqlite3.Connection, units: list[_Unit], cutoff: float, dead: set[str],
    stop: threading.Event | None, report: Report,
) -> bool:
    """Archive *units* one by one and count them in *report*; False when the pass was ended.

    A unit that changed under the pass, or whose move failed, stays in
    the live pair (what was copied of it is taken out of the archive
    again) and is named in ``report.skipped``; the next pass looks at
    it anew.  A full disk ends the pass: every other unit would fail
    the same way.  So does one with less than :data:`_MIN_FREE_BYTES`
    free, before the unit that would fill it.
    """
    folder = os.path.dirname(main_db_path(conn))
    for unit in units:
        if _stopped(stop) or stays_single_file(conn):
            return False
        if shutil.disk_usage(folder).free < _MIN_FREE_BYTES:
            logger.warning(
                "%s has less than %d MiB free: no more chats are archived",
                folder, _MIN_FREE_BYTES >> 20,
            )
            return False
        try:
            _archive_unit(conn, unit, cutoff, dead)
        except (moves.UnitChangedError, sqlite3.Error) as exc:
            if not isinstance(exc, moves.UnitChangedError):
                logger.warning("chat %s was not archived", unit.chats[:1], exc_info=True)
            with moves.txn(conn, "IMMEDIATE"):
                moves.drop_archived_copy(conn)
            report.skipped.append(unit.tasks[0])
            if getattr(exc, "sqlite_errorcode", None) == sqlite3.SQLITE_FULL:
                return False
            continue
        report.tasks += len(unit.tasks)
        report.events += _purge_events(conn, stop)
        for chat in unit.chats:
            persistence._invalidate_chat_context_cache(chat)
    return True


def run(
    now: float | None = None, stop: threading.Event | None = None, every: float = 0.0
) -> Report:
    """Make one pass over the active database: archive every unit that is due.

    One process at a time makes a pass (:func:`_pass_lock`); a second
    one returns at once.  Every pass first finishes what an earlier
    one, or a restore, left undone (:func:`_tidy`).  The archive's two
    files are created by the first pass that has a unit to move.

    Args:
        now: The time the pass takes as the present, in epoch seconds
            (the clock's when ``None``): a unit is due when nothing
            touched it in the :data:`LIVE_DAYS` days before.
        stop: Set by the caller to end the pass after the unit, or the
            lot of events, at hand; the next pass goes on from there.
        every: When positive, archive nothing unless the last pass
            that did is at least this many seconds old
            (:data:`RUN_EVERY_S` for the daemon's daily pass).

    Returns:
        What the pass did.
    """
    report = Report()
    history_path = persistence._current_db_path()
    db = persistence._get_db()
    if events_schema(db) == "main" or stays_single_file(db):
        return report
    with _pass_lock(history_path) as handle:
        if handle is None:
            return report
        started = time.time() if now is None else now
        conn = moves.open_pairs(history_path) if has_archive() else None
        try:
            if conn is not None:
                _tidy(conn, stop)
            if every > 0 and started - _last_pass(handle) < every:
                return report
            cutoff = started - LIVE_DAYS * 86400.0
            units, dead = _due_units(db, cutoff)
            if units and conn is None:
                conn = moves.open_pairs(history_path)
            if conn is not None and not _move_due_units(conn, units, cutoff, dead, stop, report):
                return report
            with persistence._rw_lock.write_lock(), persistence._immediate_txn(db):
                db.execute("DELETE FROM restored_tasks WHERE restored_ts < ?", (cutoff,))
        finally:
            if conn is not None:
                # Nothing else writes the archive: the log a large chat left would stay
                # as large until the next pass.
                for schema in ("old", "oldev"):
                    conn.execute(f"PRAGMA {schema}.wal_checkpoint(TRUNCATE)")
                conn.close()
        report.complete = True
        handle.seek(0)
        handle.truncate()
        handle.write(repr(started))
    if report.tasks:
        logger.info(
            "archived %d tasks (%d events) of %s", report.tasks, report.events, history_path
        )
    return report


def _archived(old_path: str, chat_id: str, task_id: str) -> bool:
    """Whether the archive at *old_path* holds a task of chat *chat_id* or the task *task_id*."""
    uri = Path(old_path).absolute().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=moves.BUSY_TIMEOUT_S)) as conn:
        if chat_id and conn.execute(
            "SELECT 1 FROM task_history WHERE chat_id = ? LIMIT 1", (chat_id,)
        ).fetchone():
            return True
        return bool(task_id) and conn.execute(
            "SELECT 1 FROM task_history WHERE id = ?", (task_id,)
        ).fetchone() is not None


_restore_lock = threading.Lock()
"""One thread of the process brings units back at a time."""


def ensure_live(chat_id: str = "", task_id: str = "") -> bool:
    """Bring the chat *chat_id*, or the chat of task *task_id*, back from the archive.

    Called wherever a chat or a task is named by its id to be opened,
    continued or deleted: the caller then finds its rows in the live
    pair, as if they had never left.  The whole unit comes back, and
    stays for :data:`LIVE_DAYS` days; what has to go of it (a copy
    this machine was told to give up, a task deleted on another
    machine) is gone instead (:func:`_restore_unit`).  Costs one
    ``stat`` where the database has no archive, and a look into the
    archive's index where it has one.

    Args:
        chat_id: A chat's id, or ``""``.
        task_id: A task's id, or ``""``.

    Returns:
        True when the unit was in the archive and what stays of it is
        now in the live pair.  False when there was nothing to bring
        back, and when it could not be brought back (logged): the
        archive then still holds it.
    """
    if not (chat_id or task_id):
        return False
    history_path = persistence._current_db_path()
    old_path = archive_db_path(history_path)
    if not (os.path.exists(old_path) and os.path.exists(history_path)):
        return False
    try:
        if not _archived(old_path, chat_id, task_id):
            return False
        with _restore_lock:
            conn = moves.open_pairs(history_path, archiving=False)
            if conn is None:
                return False
            with closing(conn):
                if not moves.set_archived_unit(conn, chat_id, task_id):
                    return False
                chats = _restore_unit(conn, time.time())
    except sqlite3.Error:
        logger.warning(
            "chat %s / task %s stays in the archive: it could not be brought back",
            chat_id, task_id, exc_info=True,
        )
        return False
    for chat in chats:
        persistence._invalidate_chat_context_cache(chat)
    return True


def restore_everything(history_path: str = "") -> int:
    """Bring every archived unit back into the live pair and delete the archive's files.

    For a history that from now on stays one file
    (``persistence._make_single_file``).  Waits for a pass of another
    process to end (it ends after the unit at hand, see
    :func:`_move_due_units`) and keeps the pass lock, so that nothing
    is archived behind it.  A unit comes back less what has to go
    (:func:`_restore_unit`).

    Args:
        history_path: The live history file; ``""`` is the active
            database's.  A caller that names it is about to open the
            process's first connection to that database
            (``persistence._ensure_events_split``) and may hold the
            read side of ``persistence._rw_lock``: the lock is then
            not taken, there being no reader to keep out.

    Returns:
        The number of units brought back.

    Raises:
        TimeoutError: When another process keeps archiving for longer
            than :data:`_LOCK_WAIT_S` (:data:`_OPEN_WAIT_S` for a
            caller that names the history file).
        sqlite3.Error: When a unit could not be brought back; the
            archive still holds it and everything after it.
    """
    exclusive = not history_path
    history_path = history_path or persistence._current_db_path()
    old_path, old_events = moves.archive_paths(history_path)
    if not os.path.exists(old_path):
        return 0
    units = 0
    # A caller that may hold the read lock waits for no thread that may want the write lock:
    # not long for a pass, and not at all for another restore, whose steps mix with these.
    wait = _LOCK_WAIT_S if exclusive else _OPEN_WAIT_S
    one_restore = _restore_lock if exclusive else contextlib.nullcontext()
    with _pass_lock(history_path, wait) as handle, one_restore:
        if handle is None:
            raise TimeoutError(f"{history_path} is being archived by another process")
        conn = moves.open_pairs(history_path, archiving=False)
        if conn is None:
            return 0
        with closing(conn):
            while True:
                row = conn.execute("SELECT id FROM old.task_history LIMIT 1").fetchone()
                if row is None:
                    break
                moves.set_archived_unit(conn, task_id=str(row[0]))
                _restore_unit(conn, 0.0, exclusive)
                units += 1
        events_split.remove_db_files(old_path)
        events_split.remove_db_files(old_events)
    persistence._invalidate_chat_context_cache()
    return units


@contextlib.contextmanager
def archive_view() -> Iterator[sqlite3.Connection | None]:
    """Make the reads of ``persistence`` on the calling thread see the archive.

    Inside the block ``persistence._get_db()`` returns a read-only
    connection on which the tables that move with a unit
    (``task_history``, ``chat_summaries``, ``events`` and the rest of
    :data:`moves.TABLES`) are the archive's, and every other table is
    the live history file's: a reader's SQL runs unchanged, and who
    may see a row is decided by the live rows that say so.  For the
    search of the prompts (``persistence._load_history``) and what a
    page of its results shows of each chat.

    Yields:
        The connection, or ``None`` when the active database has no
        archive: the block then reads the live pair, as outside it.

    Raises:
        sqlite3.Error: Before the block is entered, when a file of the
            archive cannot be opened or lacks one of these tables.
    """
    history_path = persistence._current_db_path()
    old_path, old_events = moves.archive_paths(history_path)
    if not (os.path.exists(old_path) and os.path.exists(history_path)):
        yield None
        return
    moves.prepare_archive(history_path)
    conn = sqlite3.connect(
        Path(history_path).absolute().as_uri() + "?mode=ro", uri=True,
        timeout=moves.BUSY_TIMEOUT_S,
    )
    local = persistence._thread_local
    try:
        conn.row_factory = sqlite3.Row
        conn.execute("ATTACH DATABASE ? AS old", (Path(old_path).absolute().as_uri() + "?mode=ro",))
        conn.execute(
            "ATTACH DATABASE ? AS oldev", (Path(old_events).absolute().as_uri() + "?mode=ro",)
        )
        persistence._install_user_sql(conn, history_path)
        for table in (moves.EVENTS, *moves.TABLES):
            # A task that a pass was stopped in the middle of moving is in both files until
            # the next pass (_tidy): it is the live one's, and listed once.
            only_archived = (
                " WHERE NOT EXISTS (SELECT 1 FROM main.task_history m WHERE m.id = o.id)"
                if table.name == "task_history"
                else ""
            )
            conn.execute(
                f"CREATE TEMP VIEW {table.name} AS "
                f"SELECT o.rowid, o.* FROM {table.old()} o{only_archived}"
            )
            # A view is not looked into until it is read: a file that is none of the
            # archive's (an empty one, say) is found here and not by the block's reader.
            conn.execute(f"SELECT 1 FROM {table.old()} LIMIT 1").fetchone()
        outer = getattr(local, "archive_view", None)
        local.archive_view = conn
        try:
            yield conn
        finally:
            local.archive_view = outer
    finally:
        conn.close()
