# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""SQLite persistence for task history, chat events, model and file usage.

All data is stored in a single SQLite database, ``history.db`` in the
KISS home directory (``$KISS_HOME`` or the brand's home, e.g.
``~/.s10s`` for Seamless Loop), using WAL mode for concurrent access.
Its tables hold task history, per-chat summaries, chat events, model
and file usage counters, text typed into running tasks, tombstones of
deleted tasks and chats, and the replayed event journals.

Thread safety is achieved with:
- **Per-thread connections** via ``threading.local()`` so concurrent
  threads never share a Python ``sqlite3.Connection`` object (which
  avoids cursor-state interference).
- A **read-write lock** (``_rw_lock``) that allows concurrent readers
  but gives writers exclusive access, matching SQLite's own WAL
  constraint of at most one writer at a time.
- **Reads that take no lock**, for the rows another daemon's link
  waits a few seconds for: the CHATS page (``_load_history``,
  ``_chat_first_tasks``, ``_chat_summaries``, ``_history_date_range``),
  whose its rows are on a machine that has guests (``_chat_owners``,
  ``_chat_projects``, ``_project_owners``, ``_top_level_task``) and
  the spend sync (``_task_usage``).  ``_rw_lock`` is
  writer-preferring, so a reader under it queues behind a writer that
  waits for the database (another process's write transaction, up to
  the 30 s of ``_BUSY_TIMEOUT_MS``) and behind one that waits for a slow
  reader (a session replay loading the transcripts of a hundred
  sub-agents): a daemon busy that way answered neither request within
  :data:`kiss.agents.sorcar.machines.REQUEST_TIMEOUT` and was shown as
  not answering.  In WAL mode a SELECT reads one snapshot of the
  database on the thread's own connection and neither waits for a
  writer nor holds one up, and every write of several statements to
  the data is one transaction (:func:`_immediate_txn`), so a snapshot
  holds whole writes only.  The two statements of a spend read (the
  spend sync, and the Spend panel's ``_spend_by_day_and_model``) must
  agree and share one deferred transaction (:func:`_spend_snapshot`),
  as do the statements of ``_chat_owners`` and of ``_top_level_task``.
"""

from __future__ import annotations

import atexit
import gc
import json
import logging
import math
import os
import re
import sqlite3
import sys
import threading
import time
import uuid
import weakref
from collections import deque
from collections.abc import (
    Callable,
    Collection,
    Generator,
    Iterable,
    Iterator,
    Sequence,
)
from contextlib import AbstractContextManager, closing, contextmanager, nullcontext
from pathlib import Path
from types import TracebackType
from typing import IO, Any, Literal, TypeGuard, cast

from kiss.agents.sorcar import db_files, event_text, events_split
from kiss.agents.sorcar.chat_summary import (
    _MAX_EPOCH_MS,
    NOT_SUBAGENT,
    launch_ms,
    upsert_chat_summary,
)
from kiss.agents.sorcar.db_files import (
    EVENTS_SCHEMA,
    TRIPWIRE_DDL,
    archive_db_path,
    attach_events_db,
    events_db_path,
    events_schema,
    is_attached,
)
from kiss.agents.sorcar.history_columns import (
    ADDED_PROJECT_COLUMNS,
    ADDED_SUMMARY_COLUMNS,
    ADDED_TASK_COLUMNS,
    CHAT_TABLE,
    OWNER_DDL,
    OWNER_TABLE,
    PROJECT_TABLE,
    TASK_TABLE,
    add_missing_columns,
    complete_rows,
    has_table,
    missing_columns,
    record_chat_owners,
    task_origins,
)
from kiss.agents.sorcar.task_metadata import (
    has_secret_value,
    scan_trajectory,
    write_task_tags,
)
from kiss.core import singularity
from kiss.core.config import adopt_legacy_file, is_pre_2026_04_db, machine_home
from kiss.core.file_lock import lock_exclusive, unlock
from kiss.core.locked import LockTimeoutError, _race_delay, locked, locked_call
from kiss.core.memoryfield.evaluate import (
    is_failed_result as _is_failed_result,  # noqa: F401  (server.py imports it)
)
from kiss.core.models.model_info import _strip_provider_prefix, get_default_model
from kiss.core.printer import event_cost
from kiss.core.tool_interrupt import call_without_injection

logger = logging.getLogger(__name__)

#: How long a statement of a connection waits for SQLite's lock, in milliseconds.
_BUSY_TIMEOUT_MS = 30000

#: The part of that wait SQLite makes in one call, a connection's ``busy_timeout``, in
#: milliseconds: no exception injected into the thread (a Stop) is raised during the call, so
#: the statement is repeated for the rest of the wait (:meth:`_LockedCursor._wait_out_busy`).
#: A second before SQLite 3.43, which may be built to sleep in whole seconds only (no
#: ``HAVE_USLEEP``): there a shorter ``busy_timeout`` is no wait at all.
_BUSY_SLICE_MS = 100 if sqlite3.sqlite_version_info >= (3, 43) else 1000


@contextmanager
def _immediate_txn(db: sqlite3.Connection) -> Iterator[None]:
    """Run a read-modify-write sequence as ONE atomic transaction.

    Connections are opened with ``isolation_level=None`` (autocommit),
    so without an explicit transaction every statement of a
    read-modify-write sequence commits on its own and another PROCESS
    can interleave between them — ``_rw_lock`` is a ``threading``
    primitive and provides no cross-process exclusion.  ``BEGIN
    IMMEDIATE`` takes SQLite's write lock for the whole block, which
    every process on the database respects.

    The ``BEGIN`` runs inside the ``try``: a Stop injected on the task
    thread lands at the bytecode boundary right after the statement
    returned, and with the BEGIN outside the handler the interrupt
    escaped with the transaction still open on this thread's
    connection — SQLite's write lock then stayed held for the
    connection's life and every other thread's next write waited the
    30 s of ``_BUSY_TIMEOUT_MS`` ("a peer hung on a leaked lock" in the
    persistence hammer).  ``in_transaction`` tells whether the BEGIN
    took effect before the interrupt, so nothing is rolled back that
    was never begun.  The ``COMMIT`` is inside too: SQLite keeps the
    transaction open after a ``COMMIT`` that failed with ``BUSY``
    (possible in rollback-journal mode while another connection
    reads), and the connection would otherwise answer every later
    ``BEGIN`` with "cannot start a transaction within a transaction".

    Args:
        db: The connection to run the transaction on.

    Yields:
        ``None`` — run the statements inside the ``with`` block.
    """
    try:
        db.execute("BEGIN IMMEDIATE")
        yield
        db.execute("COMMIT")
    except BaseException:
        _roll_back_through_stops(db)
        raise


def _roll_back_through_stops(db: sqlite3.Connection) -> None:
    """Roll back the transaction open on *db*, retrying through stops injected meanwhile.

    A stop landing anywhere on the way to the ``ROLLBACK`` statement
    (the ``in_transaction`` check, the cursor, the connection lock)
    would otherwise leave the transaction open: every later ``BEGIN`` on
    the connection fails with "cannot start a transaction within a
    transaction", and SQLite's write lock stays held, so every other
    writer waits out the 30 s of ``_BUSY_TIMEOUT_MS``.  The attempts are
    bounded, and the last stop caught is re-raised once the rollback is
    done, as :meth:`_RWLock._teardown` does.

    Args:
        db: The connection whose transaction to roll back.
    """
    caught: BaseException | None = None
    for _ in range(8):
        try:
            if db.in_transaction:  # raises too once the connection is closed
                db.execute("ROLLBACK")
            break
        except sqlite3.Error:  # a closed connection: nothing left to roll back
            break
        except BaseException as exc:  # a stop injected mid-rollback
            caught = exc
    if caught is not None:
        try:
            raise caught
        finally:
            caught = None  # no cycle through this frame (see _RWLock._teardown)


class _Token:
    """Per-acquisition ownership token for :class:`_RWLock`.

    A plain ``object()`` cannot be weak-referenced; this can.  The
    acquisition's generator frame holds the primary strong reference,
    so in the common case the token dies with the frame and the lock's
    weakref machinery observes the release.

    Frames, however, can outlive their acquisition: an exception that
    escapes the acquisition (e.g. an injected stop whose unwind skipped
    the ``finally``) carries a traceback that retains the generator's
    frame — and with it the token — for as long as any handler or
    stored exception keeps the traceback alive.  ``gen`` therefore
    records a WEAK reference to the acquisition's own generator: once
    that generator is collected, or is CLOSED (``gi_frame is None`` no
    matter who still retains the frame object),
    :meth:`_RWLock._token_active` pronounces the acquisition over.  The
    reference must be weak, and the frame must not hold its own
    generator either (the generator pops itself out of the ``box`` it
    arrives in): either would close a cycle through the frame, and an
    acquisition leaked WITHOUT ``__exit__`` (an injected stop can land
    between ``__enter__`` returning and the ``with`` block installing,
    orphaning the context manager) would then block other threads until
    a garbage collection, instead of dying by refcount, on its own
    thread, the moment its context manager is released.

    ``owner`` records the acquiring thread.  A dead exception↔frame
    reference CYCLE (the stop's traceback in a killed thread) can keep
    even the weakly-referenced generator alive until a gc pass, so
    liveness additionally requires the owning thread to still be alive
    — the one fact about an abandoned acquisition that neither
    refcounting nor gc timing can misreport.
    """

    __slots__ = ("gen", "owner", "__weakref__")

    def __init__(self) -> None:
        self.gen: weakref.ref[Any] | None = None
        self.owner: threading.Thread = threading.current_thread()


class _TokenRef(weakref.ref):  # type: ignore[type-arg]
    """Weak reference to a :class:`_Token`, hashed and compared by identity.

    A plain ``weakref.ref`` derives its hash from the referent and caches
    it on first use; ``set.discard`` on a DEAD ref whose hash was never
    computed raises ``TypeError: weak object has gone away``.  An
    injected stop landing between the ref's creation and its ``set.add``
    produces exactly that ref, and its callback — the lock's healing
    path — would then die as an unraisable exception.  Identity hashing
    never touches the referent, so the callback is safe at every
    boundary.  ``__ne__`` is overridden too: ``weakref.ref.__ne__``
    compares referents, so without it two distinct refs to one live
    token would be neither ``==`` nor ``!=``.
    """

    __slots__ = ()
    __hash__ = object.__hash__
    __eq__ = object.__eq__
    __ne__ = object.__ne__


class _RWLock:
    """Writer-preferring read-write lock, safe against injected stops.

    Multiple readers can hold the lock concurrently.  A writer gets
    exclusive access — no readers or other writers may proceed while a
    write lock is held.  Pending writers block new readers to prevent
    writer starvation.

    Not reentrant, in either mode.  A thread holding a read token that
    takes a second one while a writer is pending waits for that writer,
    which waits for the first token: deadlock.  Never call a locking
    helper from inside a ``read_lock()`` / ``write_lock()`` block: a
    helper that runs under its caller's lock takes the connection as
    an argument and says so in its docstring.

    Interrupt safety.  The server stops a task by injecting
    ``KeyboardInterrupt`` at an ARBITRARY bytecode boundary
    (``PyThreadState_SetAsyncExc``) — including between a C-level
    ``acquire()`` returning and the very next bytecode, and including
    the boundary at a ``finally`` block's entry, where the injection
    makes the interpreter skip the block's body entirely.  No
    Python-level bookkeeping that must EXECUTE after the stop can
    therefore be trusted; this lock is instead built so that every
    stranded acquisition heals without its own code running:

    * Ownership lives in per-acquisition :class:`_Token` objects held
      by the acquisition's frame and tracked here through weak
      references.  The wait predicates ignore tokens that are dead OR
      whose acquisition generator has been closed
      (:meth:`_token_active`): an escaped exception's traceback may
      retain the acquisition frame — and so the token — indefinitely,
      but the closed generator's ``gi_frame`` is ``None`` from the
      moment the exception left it, so a stranded acquisition stops
      blocking others within one bounded ``wait`` tick even when the
      token object itself never dies.  Each weakref's callback also
      re-checks waiters on token death, and the bounded ``wait``
      timeout below covers a lost callback or a still-referenced
      closed frame.
    * Registration and withdrawal are SINGLE atomic C operations
      (``set.add`` / ``set.discard`` / one ``STORE_ATTR``), each
      idempotently reversible without knowing whether it executed, so
      no state/flag pairing exists to tear.
    * The condition's mutex is an ``RLock``: its C ``acquire`` records
      the owning thread and recursion level atomically, so
      :meth:`_teardown` consults ``RLock._recursion_count()`` — ground
      truth, not a flag a torn store could miss — and releases every
      level this thread still holds, except those of a critical
      section a garbage collection interrupted to finalize an orphaned
      acquisition.  Being reentrant, teardown can always re-enter the
      mutex even when the injection landed while it was already held
      (a plain ``Lock`` self-deadlocks there).  Teardown retries a
      bounded number of times, re-raising a newly injected exception
      only AFTER the repair committed.

    * The wait loops run in :meth:`_await`'s own frame: CPython 3.13
      raises an injected exception taken on a ``while`` loop's
      back-edge outside the handlers of that frame (cpython gh-130279),
      so a wait loop inside the acquisition's ``try`` would skip the
      ``finally`` on a single stop and strand the held mutex.

    Residual window, deliberate and documented: the mutex itself can
    only be stranded if one injection interrupts an acquisition WHILE
    the mutex is held and a SECOND, separately timed injection then
    lands exactly on the unwinding ``finally``'s entry boundary —
    skipping the teardown that would release it.  A single stop
    (``task_runner.inject_keyboard_interrupt`` performs one injection
    per attempt) can never wedge the lock, and the random-time stress
    regression (hundreds of real injections over ~10⁵ acquisitions)
    shows no deadlock.
    """

    _REPAIR_ATTEMPTS = 8
    # Upper bound on how long a waiter can oversleep a wakeup whose
    # notify was lost (possible only when an injected stop lands inside
    # a weakref callback); predicates re-check liveness on every tick.
    _WAIT_RECHECK_S = 1.0

    def __init__(self) -> None:
        self._mutex = threading.RLock()
        self._cond = threading.Condition(self._mutex)
        self._reader_refs: set[weakref.ref[_Token]] = set()
        self._pending_refs: set[weakref.ref[_Token]] = set()
        self._writer_ref: weakref.ref[_Token] | None = None

    @staticmethod
    def _token_active(ref: weakref.ref[_Token]) -> bool:
        """Return True while *ref*'s acquisition is genuinely in progress.

        Three conditions must hold: the token object is still alive,
        its acquisition generator is still alive, and that generator
        has not been closed.  The ``gi_frame`` check heals the
        traceback-retention case — an escaped exception keeps the
        acquisition frame (and token) reachable, but the generator's
        ``gi_frame`` drops to ``None`` the moment the exception left
        it, independent of garbage collection.  The generator weakref
        heals the orphaned-context-manager case — a stop landing
        between ``__enter__`` and the ``with`` block installation
        leaks a SUSPENDED generator, which then dies by refcount with
        its context manager.  A token without a recorded generator is
        treated as active (fail-closed).

        Args:
            ref: The acquisition's weak reference.

        Returns:
            Whether the acquisition still owns or awaits the lock.
        """
        token = ref()
        if token is None:
            return False
        if not token.owner.is_alive():
            # The acquiring thread is gone; whatever retains the token
            # (a dead thread's exception↔frame cycle awaiting gc) no
            # longer represents a live acquisition.
            return False
        gen_ref = token.gen
        if gen_ref is None:
            return True
        gen = gen_ref()
        return gen is not None and gen.gi_frame is not None

    def _writer_alive(self) -> bool:
        """Return True when a live writer token holds exclusive access."""
        ref = self._writer_ref
        return ref is not None and self._token_active(ref)

    @classmethod
    def _any_alive(cls, refs: set[weakref.ref[_Token]]) -> bool:
        """Return True when any weakref in *refs* has an active token.

        Walks a snapshot: a garbage collection during the walk can run a
        token's weakref callback, or an orphaned acquisition's teardown,
        on this thread, and both discard from *refs*.
        """
        return any(cls._token_active(ref) for ref in tuple(refs))

    def _drop_reader_ref(self, ref: weakref.ref[_Token]) -> None:
        """Withdraw a reader registration and wake waiters.

        Doubles as the token's weakref callback: it runs even when an
        injected stop skipped the acquisition's own teardown, as soon
        as the acquisition frame — the only strong token holder — is
        destroyed.  A callback runs on whatever thread dropped the
        token, a task thread with a stop pending included, so the
        mutex is taken through :func:`locked_call`: a plain ``with``
        would keep it for that thread when the stop lands right after
        its ``acquire`` returns.

        Args:
            ref: The reader acquisition's weak reference.
        """
        locked_call(self._cond, self._discard_reader_locked, ref)

    def _discard_reader_locked(self, ref: weakref.ref[_Token]) -> None:
        """Body of :meth:`_drop_reader_ref`; the caller holds the mutex."""
        self._reader_refs.discard(ref)
        self._cond.notify_all()

    def _drop_writer_ref(self, ref: weakref.ref[_Token]) -> None:
        """Withdraw a writer registration (pending or holding) and wake
        waiters; also the writer token's weakref callback (see
        :meth:`_drop_reader_ref` for why it takes the mutex through
        :func:`locked_call`).

        Args:
            ref: The writer acquisition's weak reference.
        """
        locked_call(self._cond, self._discard_writer_locked, ref)

    def _discard_writer_locked(self, ref: weakref.ref[_Token]) -> None:
        """Body of :meth:`_drop_writer_ref`; the caller holds the mutex."""
        self._pending_refs.discard(ref)
        if self._writer_ref is ref:
            self._writer_ref = None
        self._cond.notify_all()

    def read_lock(self) -> AbstractContextManager[None]:
        """Acquire shared read access (use as ``with lock.read_lock():``).

        See the class docstring for why an injected stop landing at
        any bytecode boundary here cannot wedge the lock.  The box
        dance hands the acquisition generator to its own token BEFORE
        any registration, so :meth:`_token_active` can pronounce the
        acquisition over (``gi_frame is None``) even when an escaped
        exception's traceback retains the frame and token forever.
        The generator pops itself out of the box, so its frame keeps no
        strong reference to it and an orphaned acquisition dies with
        its context manager.

        Returns:
            A context manager holding read access for its block.
        """
        box: list[Any] = []
        cm = self._read_lock_gen(box)
        box.append(cm.gen)
        return cm

    @contextmanager
    def _read_lock_gen(self, box: list[Any]) -> Iterator[None]:
        """Generator body of :meth:`read_lock`; *box* carries its generator."""
        token = _Token()
        token.gen = weakref.ref(box.pop()) if box else None
        ref = _TokenRef(token, self._drop_reader_ref)
        try:
            self._cond.acquire()
            self._await(self._readers_clear)
            self._reader_refs.add(ref)
            self._cond.release()
            yield
        finally:
            self._teardown(ref, token, writer=False)

    def _readers_clear(self) -> bool:
        """Return True when a reader may enter: no writer holds or awaits the lock."""
        return not (self._writer_alive() or self._any_alive(self._pending_refs))

    def _writers_clear(self) -> bool:
        """Return True when a writer may enter: no writer holds the lock, no reader is active."""
        return not (self._writer_alive() or self._any_alive(self._reader_refs))

    def _await(self, clear: Callable[[], bool]) -> None:
        """Wait on the held mutex until ``clear()`` holds.

        A frame of its own on purpose: CPython 3.13 leaves a ``while``
        loop's back-edge outside the exception table of the handlers of
        its own frame (cpython gh-130279), so an injected stop raised on
        the back-edge of a wait loop written inside an acquisition's
        ``try`` skips the ``finally`` and strands the mutex this thread
        holds.  Raised here, the stop reaches the acquisition at its
        call of this method, which the ``finally`` does cover.

        Args:
            clear: The predicate that ends the wait.
        """
        while not clear():
            self._cond.wait(timeout=self._WAIT_RECHECK_S)

    def write_lock(self) -> AbstractContextManager[None]:
        """Acquire exclusive write access (use as ``with lock.write_lock():``).

        See the class docstring for the interrupt-safety design.  The
        writer publication (``_writer_ref = ref``) happens before the
        pending-ref withdrawal; an injection between the two leaves a
        state (writer + still pending) that only blocks others
        conservatively until :meth:`_teardown` — idempotent for both
        pieces — or the token's deactivation repairs it.  As in
        :meth:`read_lock`, the token records its own acquisition
        generator so traceback retention cannot prolong ownership.

        Returns:
            A context manager holding write access for its block.
        """
        box: list[Any] = []
        cm = self._write_lock_gen(box)
        box.append(cm.gen)
        return cm

    @contextmanager
    def _write_lock_gen(self, box: list[Any]) -> Iterator[None]:
        """Generator body of :meth:`write_lock`; *box* carries its generator."""
        token = _Token()
        token.gen = weakref.ref(box.pop()) if box else None
        ref = _TokenRef(token, self._drop_writer_ref)
        try:
            self._cond.acquire()
            self._pending_refs.add(ref)
            self._await(self._writers_clear)
            self._writer_ref = ref
            self._pending_refs.discard(ref)
            self._cond.release()
            yield
        finally:
            self._teardown(ref, token, writer=True)

    def _teardown(
        self, ref: weakref.ref[_Token], token: _Token, writer: bool,
    ) -> None:
        """Withdraw *ref* from every piece of lock state and wake waiters.

        Every operation is idempotent, so it is safe regardless of how
        far the acquisition got before an injected stop unwound it.
        The bounded retry loop absorbs FURTHER exceptions injected
        while the repair itself runs; the last one is re-raised once
        the repair has committed (never swallowed: a stop aimed at the
        surrounding task must still reach it).

        A ``GeneratorExit`` in flight means ``close()`` is finalizing an
        orphaned acquisition suspended at its ``yield``, which holds no
        mutex level of its own.  That finalizer can run inside a garbage
        collection on any thread, in the middle of another critical
        section of this lock, so the levels found on entry stay held.
        Every other teardown runs on the acquiring thread outside any
        critical section, and every level it finds is released.

        Args:
            ref: The acquisition's weak reference to withdraw.
            token: The acquisition's token; the explicit parameter
                keeps it alive so its weakref callback — the redundant
                healing path — cannot run concurrently with this one.
            writer: Whether the acquisition was a write acquisition.
        """
        keep = (
            self._mutex._recursion_count()  # type: ignore[attr-defined]
            if isinstance(sys.exception(), GeneratorExit)
            else 0
        )
        caught: BaseException | None = None
        for _ in range(self._REPAIR_ATTEMPTS):
            try:
                try:
                    if writer:
                        self._drop_writer_ref(ref)
                    else:
                        self._drop_reader_ref(ref)
                    break
                finally:
                    # Ground truth from the C RLock: releases every
                    # level above ``keep`` this thread still holds —
                    # whether the injection landed before, inside, or
                    # after the acquisition's own release.
                    while self._mutex._recursion_count() > keep:  # type: ignore[attr-defined]
                        self._cond.release()
            except BaseException as exc:  # second injected stop mid-repair
                caught = exc
        if caught is not None:
            try:
                raise caught
            finally:
                # The raise puts this frame in the stop's traceback; a
                # local still naming the stop would be a cycle that keeps
                # the stop, and through its context the frames of the
                # stop it unwound, alive until a garbage collection.
                caught = None


#: Taken BEFORE SQLite's write lock: a reader here can wait out another process's transaction
#: (``_BUSY_TIMEOUT_MS`` per writer ahead of it); the other order makes all writers wait out a read.
_rw_lock = _RWLock()

_init_tables_lock = threading.RLock()

# Serializes a task's usage finalization against spend charged to it
# from another thread: a run's final "read the ledger, save the row with
# its end stamp" and its last ``usage_info`` on one side, a late charge's
# "is the row finished? then add to the row, else bank on the live
# ledger and publish" on the other (``charge_side_channel_usage``).
# Without it a charge could check the row (unfinished), lose the CPU to
# the final save, then bank on a ledger nothing reads again — or publish
# newer totals that the run's stale last event then overwrites.  Held
# only around those short DB/ledger/printer sections, never across a
# join or a model call.  Task threads take it through
# :func:`kiss.core.locked.locked_call` (hence the
# reentrant type: it is never taken reentrantly, but a Stop interrupt
# landing right after the acquisition must be able to release it).
TASK_USAGE_LOCK = threading.RLock()


# chat id -> (text, the connection that read it, its data_version then)
_chat_context_text_cache: dict[str, tuple[str, sqlite3.Connection, int]] = {}
_chat_context_cache_lock = threading.RLock()
_chat_context_cache_gen: int = 0


@locked(_chat_context_cache_lock)
def _invalidate_chat_context_cache(chat_id: str = "") -> None:
    """Drop the cached chat-context text for *chat_id*.

    When *chat_id* is empty, the entire cache is cleared (used by test
    fixtures that swap the underlying database file).
    """
    global _chat_context_cache_gen
    if chat_id:
        _chat_context_text_cache.pop(chat_id, None)
    else:
        _chat_context_text_cache.clear()
    _chat_context_cache_gen += 1


_KISS_DIR = machine_home()
_DB_PATH = _KISS_DIR / "history.db"


def _current_db_path() -> str:
    """Return the active database path as a string.

    The event queue stamps each pending write with the database it was
    produced against (:func:`_queue_chat_event`), so a late write can
    never land in a *different* database after ``_DB_PATH`` has been
    reassigned (test fixtures, a daemon restarted against another home
    dir), where the same id may name an unrelated task's row.
    """
    return str(_DB_PATH)

_MAX_FILE_USAGE_ENTRIES = 10000

# Cap on the ``steer_inputs`` table (messages typed into a running
# task's composer, kept only so autocomplete can offer them again).
_MAX_STEER_INPUTS = 1000

# Cap on the composer's ArrowUp history sent to every (re)connecting
# client.  Unbounded, a long-lived install ships every prompt ever
# typed (tens of thousands of rows, megabytes) on each connect.
_MAX_INPUT_HISTORY = 500

# The longest text the ArrowUp history offers, in characters.  A
# pasted document or a generated continuation prompt (tens of
# kilobytes each) is not something the arrow keys recall, yet a
# hundred of them made the list a fresh page downloads two megabytes
# (half a megabyte deflated) ahead of its CHATS rows on a slow link.
# The texts stay persisted and listable; only the arrow history skips
# them.
INPUT_HISTORY_TEXT_CHARS = 4_000

_OWNER_DIR_NAME = "task-owners"

#: The ``owner`` of a row whose process could publish no liveness marker: no
#: marker ever bears the name, so the row counts as dead, as a legacy row's
#: empty owner does, but it is not taken for one (``task_metadata._FINALIZED``).
_UNTRACKED_OWNER = "untracked"

_owner_state: tuple[str, str, IO[Any]] | None = None
_owner_state_lock = threading.RLock()


def _ensure_kiss_dir() -> None:
    _KISS_DIR.mkdir(parents=True, exist_ok=True)


def _owner_dir() -> Path:
    """Return the directory holding one liveness marker per process."""
    return _KISS_DIR / _OWNER_DIR_NAME


@locked(_owner_state_lock)
def _process_owner_token() -> str:
    """Return this process's owner token, publishing its liveness marker.

    The database is shared by every Sorcar process on the machine (the
    ``kiss-web`` daemon, a ``kiss`` CLI run, a daemon restart), so
    "is the task that wrote this row still running?" cannot be answered
    from Python memory.  Each process therefore creates
    ``<KISS_HOME>/task-owners/<token>.lock`` and holds an exclusive
    ``flock`` on it for its whole lifetime: the kernel releases that
    lock when the process dies, however violently, so any other
    process can test liveness by trying to take the lock.

    The token is re-minted when ``_KISS_DIR`` is redirected (test
    fixtures, a daemon pointed at another home) so the marker always
    lives next to the database the rows are written to; the marker of
    the home being left is deleted, and so is this process's marker
    when the interpreter exits normally (:func:`_release_owner_marker`).
    Without that, every daemon and CLI lifecycle would leave one file
    behind forever, since a marker is otherwise only unlinked when
    some *other* process happens to test a sentinel row of the dead
    owner.

    Returns:
        The token to store in ``task_history.owner``, or ``""`` when
        the marker could not be created (liveness then degrades to the
        previous timestamp-only heuristic).
    """
    global _owner_state
    current_dir = str(_owner_dir())
    if _owner_state is not None and _owner_state[0] == current_dir:
        return _owner_state[1]
    _discard_owner_state()
    token = f"{os.getpid()}-{uuid.uuid4().hex}"
    marker = Path(current_dir) / f"{token}.lock"
    handle: IO[Any] | None = None
    try:
        _ensure_kiss_dir()
        Path(current_dir).mkdir(parents=True, exist_ok=True)
        handle = open(marker, "w", encoding="utf-8")
        if not lock_exclusive(handle, blocking=False):  # pragma: no cover
            raise BlockingIOError(f"{token}.lock is already held")
        handle.write(f"{os.getpid()}\n")
        handle.flush()
        _owner_state = (current_dir, token, handle)
    except OSError:
        logger.warning(
            "could not publish task-owner liveness marker", exc_info=True,
        )
        return ""
    finally:
        if _owner_state is None:
            # Not kept (an I/O failure, a Stop): no row will ever name
            # this token, so nothing else would delete the file.
            _delete_owner_marker(handle, marker)
    return token


def _delete_owner_marker(handle: IO[Any] | None, marker: Path) -> None:
    """Close *handle* (``None``: never opened), releasing its kernel lock, and delete *marker*."""
    try:
        if handle is not None:
            handle.close()
    except OSError:  # a publish whose flush failed fails again on close
        pass
    try:
        marker.unlink()
    except OSError:  # never created, or already swept by another process
        pass


def _discard_owner_state() -> None:
    """Close and delete this process's current liveness marker.

    Caller holds :data:`_owner_state_lock` (or is the ``atexit`` hook,
    which takes it).  Deleting the file is what keeps
    ``task-owners/`` from growing by one entry per process lifetime;
    the kernel lock is released by the close either way.
    """
    global _owner_state
    if _owner_state is None:
        return
    directory, token, handle = _owner_state
    _owner_state = None
    _delete_owner_marker(handle, Path(directory) / f"{token}.lock")


def _release_owner_marker() -> None:
    """``atexit`` hook: drop this process's liveness marker on exit."""
    locked_call(_owner_state_lock, _discard_owner_state)


atexit.register(_release_owner_marker)


def _owner_is_alive(token: str) -> bool:
    """Return True when the process that recorded *token* is still running.

    A missing marker file, or one whose ``flock`` can be taken, means
    the owning process is gone.  Stale markers are unlinked as they are
    discovered so ``task-owners/`` cannot grow without bound.  A marker
    that cannot be probed (no permission, no free descriptor, an I/O
    error) proves nothing: its process counts as running, so that no
    caller finalizes the rows of a live task on a failed probe.

    Args:
        token: The value of a row's ``owner`` column.  ``""`` (legacy
            rows written before owner tracking) reports not alive.

    Returns:
        True when the owning process still holds its marker, or the
        marker could not be probed.
    """
    if not token or token == _UNTRACKED_OWNER:  # no marker was ever published for it
        return False
    state = _owner_state  # one read: another thread may reset the global
    if state is not None and state[1] == token:
        return True
    marker = _owner_dir() / f"{token}.lock"
    try:
        with open(marker, "r+", encoding="utf-8") as handle:
            if not lock_exclusive(handle, blocking=False):
                return True
            unlock(handle)
    except FileNotFoundError:
        return False
    except OSError:
        logger.warning(
            "cannot probe task-owner marker %s; its process counts as running",
            marker, exc_info=True,
        )
        return True
    try:
        marker.unlink()
    except OSError:  # pragma: no cover — concurrent sweep won the unlink
        pass
    return False


_HistoryEntry = dict[str, object]


def _safe_int(value: object, default: int = 0) -> int:
    """Coerce *value* to ``int``, returning *default* on failure.

    Non-finite floats (NaN/Inf) yield *default* rather than raising
    ``OverflowError``, and so does a number farther from zero than
    ``_MAX_EPOCH_MS``, the bound ``chat_summary.end_ms`` reads a time
    column with: no time a JavaScript ``Date`` holds lies beyond it, no
    token or step count comes near it, and an integer past 2**63 is one
    SQLite refuses to store.  Any object whose conversion raises an
    arbitrary exception is treated as the default rather than
    propagating — this keeps the task-completion finally robust
    against caller-supplied misbehaving objects.
    """
    try:
        result: int = int(value)  # type: ignore[call-overload]
        return result if abs(result) <= _MAX_EPOCH_MS else default
    except Exception:
        return default


def _safe_float(value: object, default: float = 0.0) -> float:
    """Coerce *value* to ``float``, returning *default* on failure.

    Non-finite floats (NaN/Inf) yield *default* so the value never
    leaks into a JSON-serialised payload that would break SQLite's
    ``json_valid``.  Any object whose ``__eq__`` raises an arbitrary
    exception is treated as the default rather than propagating.
    """
    try:
        if value is None or value == "":
            return default
        result = float(value)  # type: ignore[arg-type]
        if not math.isfinite(result):
            return default
        return result
    except Exception:
        return default


def _safe_str(value: object, default: str = "") -> str:
    """Coerce *value* to ``str`` for JSON-bound payloads.

    bughunt8: SQLite's dynamic typing lets a hand-edited /
    3rd-party-source DB store a BLOB in a TEXT column, and
    ``json.dumps`` raises ``TypeError`` on ``bytes``, which blanked the
    whole history sidebar over one corrupt row.  BLOBs are decoded as
    UTF-8 with replacement so the result is always JSON-serialisable;
    other non-string scalars go through ``str()``.  A non-finite float
    or a ``__str__`` that raises yields *default* so one bad field in a
    ``_save_task_extra`` payload never aborts the whole UPDATE.
    """
    if value is None:
        return default
    if isinstance(value, str):
        return value
    if isinstance(value, (bytes, bytearray)):
        return bytes(value).decode("utf-8", errors="replace")
    if isinstance(value, float) and not math.isfinite(value):
        return default
    try:
        return str(value)
    except Exception:
        return default


_thread_local = threading.local()
_db_generation: int = 0


def _bump_db_generation() -> None:
    """Retire every thread's cached connection lazily (caller holds ``_init_tables_lock``).

    Every bumper (sidecar recovery, and the tests' reset) runs this
    under that lock, so no bump is ever lost.  ``_get_db`` reads the
    counter without the lock (a stale read only costs one extra
    reconnect).
    """
    global _db_generation
    _db_generation += 1


class _LockedCursor(sqlite3.Cursor):
    """Cursor of a :class:`_LockedConnection`.

    Every call that steps the statement (``execute``, the ``fetch*``
    family, iteration) runs under the connection's lock, so the
    connection is never closed from another thread while this cursor
    is inside ``sqlite3_step``.
    """

    #: Whether the last ``execute`` may have been a write that returns its rows (:meth:`_step`).
    _commits_at_last_row = False

    def __init__(self, connection: sqlite3.Connection) -> None:
        super().__init__(connection)
        self.lock = cast(_LockedConnection, connection).lock

    def _run(self, step: Callable[..., Any], *args: Any) -> None:
        """Call *step* under the lock; after ``SQLITE_BUSY_SNAPSHOT``, collect garbage and retry.

        That error means a write found this connection's own read
        snapshot stale: one of its SELECTs is still active (executed,
        not read to the end) while another connection committed.  Every
        cursor a caller can reach is read to the end or dropped before
        the next write, so the active one is unreachable garbage: a
        stop landed on its thread between the SELECT's execute and its
        fetch, and the interrupted frames, which hold the cursor, ended
        in a reference cycle (a second stop that unwinds the first is
        retained together with it, and the ``__exit__`` of a generator
        context manager keeps the stop it was unwinding in a frame that
        stop's own traceback reaches).  Collecting frees the cursor,
        whose statement is then reset and the snapshot ended.  A
        snapshot a reachable cursor holds fails the retry the same way.

        The retry replays *step* whole, so it happens only when the
        failed attempt changed nothing: an autocommit ``executemany``
        commits each parameter set on its own, and the snapshot can go
        stale between two of them, after the first ones were written.
        """
        if not locked_call(self.lock, self._attempt, step, *args):
            gc.collect()
            locked_call(self.lock, step, *args)

    def _attempt(self, step: Callable[..., Any], *args: Any) -> bool:
        """Run *step*; false when it hit a stale snapshot before changing anything."""
        changes = self.connection.total_changes
        try:
            step(*args)
        except sqlite3.OperationalError as exc:
            if (
                getattr(exc, "sqlite_errorcode", None) != sqlite3.SQLITE_BUSY_SNAPSHOT
                or self.connection.total_changes != changes
            ):
                raise
            return False
        return True

    def _wait_out_busy(self, sql: str, parameters: Any) -> None:
        """Execute *sql*, again while SQLite gave up its wait for a busy database.

        SQLite waits :data:`_BUSY_SLICE_MS` in one call, where a Stop
        injected into the thread stays pending: the statement is
        repeated until :data:`_BUSY_TIMEOUT_MS` have passed, the Stop
        raised in between, and SQLite's last error is the outcome
        then.  SQLite undoes a statement that ends this way (with its
        commit, outside a transaction), so it can be repeated unless
        the transaction around it went as well.  Only an attempt SQLite
        waited for is repeated (it lasted half a slice at least):
        SQLite does not wait where the connection itself is in the way
        (a write under its own read transaction, which would deadlock
        with a committer in rollback-journal mode) or was told not to
        (``busy_timeout=0``); it answers at once, and so does this.
        An attempt that only took long is tried once more.
        """
        connection = self.connection
        in_transaction = connection.in_transaction
        started = time.monotonic()
        deadline = started + _BUSY_TIMEOUT_MS / 1000
        while True:
            try:
                super().execute(sql, parameters)
                break
            except sqlite3.OperationalError as exc:
                now = time.monotonic()
                if (
                    getattr(exc, "sqlite_errorcode", 0) & 0xFF != sqlite3.SQLITE_BUSY
                    or connection.in_transaction != in_transaction
                    or now - started < _BUSY_SLICE_MS / 2000  # SQLite did not wait
                    or now >= deadline
                ):
                    raise
                started = now
        # SQLite counts a statement's changes when it ends, and nothing else tells a write.
        self._commits_at_last_row = self.description is not None and "returning" in sql.lower()

    def _step(self, fetch: Callable[..., Any], *args: Any) -> Any:
        """Return ``fetch(*args)``, stepping under the lock.

        A write that returns its rows commits as the last one is
        fetched, which cannot be repeated: SQLite makes the whole wait
        for a busy database there (:meth:`_LockedConnection._unsliced`).
        """
        if self._commits_at_last_row:
            return cast(_LockedConnection, self.connection)._unsliced(
                locked_call, self.lock, fetch, *args,
            )
        return locked_call(self.lock, fetch, *args)

    def execute(self, sql: str, parameters: Any = (), /) -> _LockedCursor:
        """Run *sql* with *parameters* under the connection's lock, waiting for a busy database."""
        self._run(self._wait_out_busy, sql, parameters)
        return self

    def executemany(self, sql: str, seq_of_parameters: Any, /) -> _LockedCursor:
        """Run *sql* once per parameter set under the connection's lock.

        The sets are read into a list first: SQLite takes a set before
        the write that may find the snapshot stale, and the retry has
        to replay every one of them.  A set that finds the database
        busy cannot be waited for by replaying the call (outside a
        transaction the sets before it are committed): SQLite makes
        the whole wait (:meth:`_LockedConnection._unsliced`).
        """
        cast(_LockedConnection, self.connection)._unsliced(
            self._run, super().executemany, sql, list(seq_of_parameters),
        )
        return self

    def fetchone(self) -> Any:
        """Return the next row, or ``None``, stepping under the lock."""
        return self._step(super().fetchone)

    def fetchmany(self, size: int | None = None) -> list[Any]:
        """Return up to *size* (default ``arraysize``) rows, stepping under the lock."""
        rows: list[Any] = self._step(super().fetchmany, self.arraysize if size is None else size)
        return rows

    def fetchall(self) -> list[Any]:
        """Return every remaining row, stepping under the lock."""
        rows: list[Any] = self._step(super().fetchall)
        return rows

    def executescript(self, sql_script: str, /) -> _LockedCursor:
        """Run *sql_script* under the connection's lock."""
        cast(_LockedConnection, self.connection)._unsliced(
            locked_call, self.lock, super().executescript, sql_script,
        )
        return self

    def __next__(self) -> Any:
        return self._step(super().__next__)


class _LockedConnection(sqlite3.Connection):
    """``sqlite3.Connection`` whose statement steps run under ``self.lock``.

    Connections are opened with ``check_same_thread=False`` and cached
    per thread, and :func:`_recover_orphaned_sidecars` has to close
    handles that belong to OTHER threads (SQLite drops a dead ``-shm``
    mapping only when the last connection using it closes).  Closing a
    ``sqlite3.Connection`` while its owner is inside ``sqlite3_step``
    is a use-after-free in CPython, so every step on the connection —
    and :meth:`close` — holds a reentrant lock: a handle whose lock can
    be taken is idle and safe to close from any thread (its owner's
    next statement raises ``ProgrammingError`` instead of crashing);
    one whose lock is held is left to its owner.

    :meth:`close` closes the connection's cursors first.  SQLite keeps
    a closed handle open for as long as one of its statements is not
    read to its end (``sqlite3_close_v2``), descriptors and shared
    ``-shm`` mapping included: a handle that the recovery closed while
    its owner stood between two rows kept the dead mapping alive, and
    the connection opened next joined it.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.lock = threading.RLock()
        #: Whether a call waits for a busy database.  Who sets ``busy_timeout`` to 0 for a
        #: while clears this for as long: :meth:`_with_whole_wait` then leaves the 0 alone.
        self.waits = True
        #: Weak references to the cursors of this connection that are alive (:meth:`close`).
        self._cursors: set[weakref.ref[sqlite3.Cursor]] = set()

    def cursor(self, factory: Any = None) -> Any:
        """Return a :class:`_LockedCursor` (or a *factory* cursor), which :meth:`close` closes."""
        cursor = super().cursor(_LockedCursor if factory is None else factory)
        self._cursors.add(weakref.ref(cursor, self._cursors.discard))
        return cursor

    def execute(self, sql: str, parameters: Any = (), /) -> _LockedCursor:
        """Run *sql* on a new locked cursor and return it."""
        cursor: _LockedCursor = self.cursor()
        return cursor.execute(sql, parameters)

    def executemany(self, sql: str, seq_of_parameters: Any, /) -> _LockedCursor:
        """Run *sql* once per parameter set on a new locked cursor."""
        cursor: _LockedCursor = self.cursor()
        return cursor.executemany(sql, seq_of_parameters)

    def executescript(self, sql_script: str, /) -> _LockedCursor:
        """Run *sql_script* on a new locked cursor."""
        cursor: _LockedCursor = self.cursor()
        return cursor.executescript(sql_script)

    def _unsliced(self, call: Callable[..., Any], *args: Any) -> Any:
        """Return ``call(*args)``, SQLite itself making the whole wait for a busy database.

        For a call that cannot be repeated from the statement that
        found the database busy, as :meth:`_LockedCursor._wait_out_busy`
        repeats one: a script, the sets of an ``executemany``, the
        commit of ``with conn:``, the last row of a write that returns
        rows.  A Stop injected meanwhile is raised as
        the call ends, where the C call would raise it, so none leaves
        the connection waiting like this.
        """
        return call_without_injection(self._with_whole_wait, call, *args)

    def _with_whole_wait(self, call: Callable[..., Any], *args: Any) -> Any:
        """Return ``call(*args)``, the connection's ``busy_timeout`` the whole wait meanwhile.

        A connection that was told not to wait (:attr:`waits` is
        false, its ``busy_timeout`` 0) is not made to: the call
        answers a busy database at once, as a statement of it does
        (:meth:`_LockedCursor._wait_out_busy`).
        """
        if not self.waits:
            return call(*args)
        self.execute(f"PRAGMA busy_timeout={_BUSY_TIMEOUT_MS}")
        try:
            return call(*args)
        finally:
            try:
                self.execute(f"PRAGMA busy_timeout={_BUSY_SLICE_MS}")
            except sqlite3.Error:  # closed meanwhile
                pass

    def commit(self) -> None:
        """Commit the open transaction under the lock."""
        self._unsliced(locked_call, self.lock, super().commit)

    def rollback(self) -> None:
        """Roll back the open transaction under the lock."""
        locked_call(self.lock, super().rollback)

    def _close_with_cursors(self) -> None:
        """Close the cursors that are alive, then the connection; the caller holds the lock.

        A cursor that is closed ends its statement.  Its owner's next
        row raises ``ProgrammingError``, as on a closed connection.
        """
        for cursor in filter(None, [ref() for ref in tuple(self._cursors)]):
            try:
                cursor.close()
            except sqlite3.Error:  # the connection is closed already
                logger.debug("Exception caught", exc_info=True)
        super().close()

    def close(self) -> None:
        """Close the connection and its cursors; waits for a statement in flight on it."""
        locked_call(self.lock, self._close_with_cursors)

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
        /,
    ) -> Literal[False]:
        # ``with conn:`` commits or rolls back from C, bypassing the
        # Python overrides above, so the lock is taken here.
        result: Literal[False] = self._unsliced(
            locked_call, self.lock, super().__exit__, exc_type, exc, tb,
        )
        return result


#: Every connection :func:`_get_db` has opened in this process and not
#: yet closed, keyed by ``id(conn)`` -> ``(conn, owning thread, db
#: path)``.  ``sqlite3.Connection`` cannot be weakly referenced, so a
#: connection whose owning thread died without ``_close_thread_db()``
#: is closed and dropped by :func:`_prune_dead_thread_conns` instead of
#: being pinned here forever.  Guarded by ``_init_tables_lock``.  Exists
#: for the two places that close connections of other threads: the
#: orphaned-sidecar recovery in :func:`_recover_orphaned_sidecars`,
#: which has to close ALL connections to a database (see
#: :func:`_sidecars_orphaned`), and :func:`_let_go_of_events_file`.
_open_conns: dict[int, tuple[_LockedConnection, threading.Thread, str]] = {}

#: How long :func:`_recover_orphaned_sidecars` waits, in total, for
#: other threads' statements in flight to finish.  They are interrupted
#: first, so this is normally instant; the bound only matters for a
#: handle in the 30 s wait for a busy database (``_BUSY_TIMEOUT_MS``,
#: which ``interrupt`` does not end), and it exceeds that wait so the
#: recovery outlasts it rather than failing the task that ran into the
#: deleted sidecars.
_RECOVERY_IDLE_WAIT_S = 35.0

#: Per database path: ``(db_file_id, shm_file_id)`` of the ``-shm``
#: sidecar the connections in this process are mapped to.  An entry
#: exists exactly while at least one registered connection to that
#: path is open (SQLite deletes the sidecars on the last close, so the
#: next connection records a fresh identity).  Guarded by
#: ``_init_tables_lock`` for writes; read without the lock (a stale read
#: only delays detection by one call).
_attached_shm: dict[str, tuple[tuple[int, int], tuple[int, int]]] = {}


def _path_has_open_conns(path: str) -> bool:
    """Return whether any registered connection to *path* is open."""
    return any(p == path for _c, _o, p in _open_conns.values())


def _drop_open_conn_locked(key: int) -> None:
    """Forget registry entry *key*; drop the path's ``-shm`` identity if
    it was the last connection to that path.  Caller holds the lock."""
    entry = _open_conns.pop(key, None)
    if entry is not None and not _path_has_open_conns(entry[2]):
        _attached_shm.pop(entry[2], None)
        _attached_events_shm.pop(entry[2], None)


def _prune_dead_thread_conns() -> None:
    """Close and forget connections whose owning thread has exited.

    Caller holds ``_init_tables_lock``.  A thread that ended without
    calling ``_close_thread_db()`` used to leave its connection to the
    garbage collector; the registry pins it, so it is closed here.
    """
    for key, (conn, owner, _path) in list(_open_conns.items()):
        if not owner.is_alive():
            _drop_open_conn_locked(key)
            try:
                conn.close()
            except sqlite3.Error:
                pass


#: One ``_attached_shm`` entry: ``(db_file_id, shm_file_id)``.
_ShmMapping = tuple[tuple[int, int], tuple[int, int]]

#: The ``shm_file_id`` recorded for a mapping whose ``-shm`` was unlinked
#: before the connection that created it was registered.  No file has
#: it, so :func:`_sidecars_orphaned` finds that mapping dead.
_SHM_DELETED: tuple[int, int] = (-2, -2)

#: Per database path: the ``-shm`` of its events file that the connections
#: in this process are mapped to, as ``(history mapping, events file,
#: its file id, its -shm id)``.  The events file is a database of its own,
#: with sidecars of its own that can be unlinked like the history file's
#: (:func:`_sidecars_orphaned`).  An entry counts while the
#: ``_attached_shm`` entry of the path is the *history mapping* object it
#: was recorded with, and goes when that one goes.  Guarded like it.
_attached_events_shm: dict[str, tuple[_ShmMapping, str, tuple[int, int], tuple[int, int]]] = {}


def _shm_replaced(path: str, db_id: tuple[int, int], shm_id: tuple[int, int]) -> bool:
    """Whether database file *path* is still *db_id* while its ``-shm`` is no longer *shm_id*."""
    on_disk = _db_file_identity(path + "-shm")
    if on_disk is _FILE_ID_UNKNOWN or on_disk == shm_id:
        return False
    # The -shm differs.  Re-stat the database file AFTER the -shm so a
    # concurrent deletion of the whole database (db, then -wal, then
    # -shm — the redirect/delete pattern of the test fixtures) is not
    # mistaken for an orphaned mapping: a deleted or replaced database
    # is handled per thread by the identity check in ``_get_db``.
    return _db_file_identity(path) == db_id


def _sidecars_orphaned(
    current_path: str, current_id: tuple[int, int] | None, attached: _ShmMapping,
) -> bool:
    """Return ``True`` when this process is mapped to a dead ``-shm``.

    SQLite maps exactly ONE ``-shm`` per process per database inode —
    shared by every connection in the process — but opens the ``-wal``
    by *name* for each connection.  When something outside this process
    unlinks ``history.db-wal``/``history.db-shm`` (the daemon was found
    holding sixteen descriptors to ``history.db-wal (deleted)``), the
    connections that are already open keep working against a deleted
    inode (so every frame they commit is lost on a hard kill), other
    processes read a database missing those frames, and every NEW
    connection in this process inherits the dead ``-shm`` mapping while
    opening a fresh ``-wal`` — the two disagree and the connection fails
    with ``sqlite3.OperationalError: disk I/O error``
    (``SQLITE_IOERR_SHORT_READ``).  That is the "every new task fails
    within 100 ms" failure.

    The condition is detected by identity: the ``-shm`` on disk (missing,
    or a different inode because another process already recreated it)
    is not the one this process attached to.  A transient ``os.stat``
    failure (:data:`_FILE_ID_UNKNOWN`) proves nothing and is ignored.

    The same holds for the events file attached to every connection
    (``events.db-wal``/``events.db-shm``, :data:`_attached_events_shm`):
    the events committed into its unlinked ``-wal`` would be lost the
    same way.

    Args:
        current_path: The active database path.
        current_id: Identity of the database file itself (already
            computed by the caller); the recorded ``-shm`` identity only
            applies to connections opened against this same file.
        attached: The :data:`_attached_shm` entry of *current_path* as
            the caller read it; the caller hands the same object to
            :func:`_recover_orphaned_sidecars`.
    """
    db_id, shm_id = attached
    if db_id != current_id:
        return False
    if _shm_replaced(current_path, db_id, shm_id):
        return True
    events = _attached_events_shm.get(current_path)
    return events is not None and events[0] is attached and _shm_replaced(*events[1:])


def _recover_orphaned_sidecars(current_path: str, observed: _ShmMapping) -> None:
    """Drop the dead ``-shm`` mapping *observed*: checkpoint, close every connection.

    Called by :func:`_get_db` when :func:`_sidecars_orphaned` is true or
    when a brand-new connection failed with ``SQLITE_IOERR``.  While the
    old mapping is still valid, the frames this process committed into
    the deleted ``-wal`` are folded into the main file with a passive
    checkpoint (so they survive), then every open connection to
    *current_path* in the process is interrupted and closed — SQLite
    releases the shared ``-shm`` mapping only when the last connection
    using it closes, so closing just the calling thread's connection
    would leave every new connection failing.  A handle is closed only
    once its :class:`_LockedConnection` lock is held, i.e. while no
    other thread is inside a statement on it (the interrupt makes a
    statement in flight abort promptly): closing it under its owner's
    feet would crash the process.  A handle whose owner keeps it busy
    beyond :data:`_RECOVERY_IDLE_WAIT_S` stays open and the owner
    retires it on its next ``_get_db()`` — the generation counter is
    bumped so every thread's next ``_get_db()`` reconnects — and this
    call raises ``OperationalError`` without reopening anything, since
    a connection opened while an old handle lives joins the dead
    mapping for good; the ``_attached_shm`` entry stays so every
    ``_get_db()`` retries the recovery until the last old handle is
    retired.  A thread whose idle handle was closed here fails once
    with ``ProgrammingError`` on a statement it runs on the old handle.

    Idempotent under ``_init_tables_lock``: a racing thread that finds
    *observed* no longer recorded returns without doing anything — a
    recovery that completed while it queued for the lock dropped that
    mapping, and the entry recorded now (if any) is the live mapping
    the reconnects since then joined, whose handles must stay open.  A
    recovery that gave up on a busy handle keeps the entry, so a queued
    observer of a still-dead mapping does recover it.

    Args:
        current_path: The active database path.
        observed: The :data:`_attached_shm` entry the caller found dead
            (or was mapped to when its open failed).
    """
    if locked_call(_init_tables_lock, _recover_orphaned_sidecars_locked, current_path, observed):
        _invalidate_chat_context_cache("")


def _close_idle_conn(conn: _LockedConnection, checkpointed: bool) -> bool:
    """Close *conn*, a handle on a dead mapping, checkpointing first unless one was.

    The caller holds ``conn.lock``, so no statement runs on the handle.

    Args:
        conn: The handle to close.
        checkpointed: Whether an earlier handle already checkpointed.

    Returns:
        Whether a checkpoint has been taken, by now or before.
    """
    if not checkpointed:
        # Fails with "interrupted" on a handle whose paused statement
        # the caller's interrupt hit; the next idle handle checkpoints
        # instead.
        try:
            conn.execute("PRAGMA wal_checkpoint(PASSIVE)")
            checkpointed = True
        except sqlite3.Error:
            logger.debug("Exception caught", exc_info=True)
    try:
        conn.close()
    except sqlite3.Error:
        logger.debug("Exception caught", exc_info=True)
    return checkpointed


def _recover_orphaned_sidecars_locked(current_path: str, observed: _ShmMapping) -> bool:
    """Body of :func:`_recover_orphaned_sidecars`; the caller holds ``_init_tables_lock``.

    Returns:
        True when connections were recovered, False when nothing was to do.
    """
    # Identity, not equality: a recreated ``-shm`` may get the deleted
    # one's inode number back, while every re-record stores a new tuple.
    if _attached_shm.get(current_path) is not observed:
        return False
    _prune_dead_thread_conns()
    doomed = [
        (key, conn) for key, (conn, _owner, path) in _open_conns.items()
        if path == current_path
    ]
    logger.error(
        "%s-wal/-shm, or those of its events file, were deleted or replaced "
        "under this process while %d connection(s) were open; checkpointing "
        "and reconnecting every thread (new connections were failing with "
        "'disk I/O error' until now)",
        current_path,
        len(doomed),
    )
    deadline = time.monotonic() + _RECOVERY_IDLE_WAIT_S
    checkpointed = False
    for key, conn in doomed:
        # Thread-safe by SQLite's contract; a statement another
        # thread is stepping on this handle aborts with
        # "interrupted", which releases the handle's lock.  (A
        # busy-timeout wait is not interruptible, so a thread
        # queued behind another process's write transaction can
        # keep its lock past the deadline.)
        try:
            conn.interrupt()
        except sqlite3.Error:  # already closed behind the registry's back
            logger.debug("Exception caught", exc_info=True)
        try:
            checkpointed = locked_call(
                conn.lock,
                _close_idle_conn,
                conn,
                checkpointed,
                acquire_timeout=max(0.0, deadline - time.monotonic()),
            )
        except LockTimeoutError:
            continue  # busy: its owner closes it on its next _get_db()
        _drop_open_conn_locked(key)
    _bump_db_generation()
    busy = sum(1 for _c, _o, path in _open_conns.values() if path == current_path)
    if busy:
        # A connection opened now would join the dead mapping for
        # good (SQLite keeps one shared-memory node per database
        # per process while any handle uses it), so nothing is
        # reopened: the ``_attached_shm`` entry stays, every
        # ``_get_db()`` re-runs this recovery until the owners
        # retire their handles, and this call fails instead.
        raise sqlite3.OperationalError(
            f"disk I/O error: {current_path}-wal/-shm were deleted while "
            f"{busy} connection(s) are still busy; retry once their "
            "statements finish"
        )
    _attached_shm.pop(current_path, None)
    _attached_events_shm.pop(current_path, None)
    return True


def _forget_open_conn(conn: sqlite3.Connection) -> None:
    """Remove *conn* from :data:`_open_conns` (no-op if absent)."""
    locked_call(_init_tables_lock, _drop_open_conn_locked, id(conn))


def _retire_conn(conn: sqlite3.Connection) -> None:
    """Forget and close *conn*, the calling thread's own handle (best effort).

    The registry entry goes BEFORE the close so a close that raises
    cannot leave a dead handle registered.
    """
    _forget_open_conn(conn)
    try:
        conn.close()
    except Exception:
        logger.debug("Exception caught", exc_info=True)


def _close_thread_db() -> None:
    """Close and forget the CALLING thread's cached connection only.

    Closes the thread-local connection (best-effort) and resets every
    thread-local cache field, so the thread's next ``_get_db()``
    reconnects from scratch.  The global generation counter is left
    untouched, so every other thread's cached connection stays valid.
    Used by short-lived background threads (e.g. the startup
    orphan-task sweep in ``AgentServer.__init__``) to release their
    per-thread SQLite connection when they finish, instead of leaking
    an open connection for the life of the process.
    """
    tl_conn: sqlite3.Connection | None = getattr(_thread_local, "conn", None)
    # Forgotten BEFORE it is closed, as in ``_get_db``: a Stop landing in
    # the retirement must not leave the cache pointing at a closed
    # connection, which ``_get_db`` would hand out as valid from then on.
    _thread_local.conn = None
    _thread_local.gen = -1
    _thread_local.path = None
    _thread_local.file_id = None
    if tl_conn is not None:
        _retire_conn(tl_conn)


def _let_go_of_events_file(own: sqlite3.Connection, current_path: str) -> None:
    """On Windows, have no connection of this process keep the events file open.

    For the events file of a history made one file
    (:func:`_make_single_file`), which Windows deletes only once no
    handle has it open.  The calling thread's connection *own* detaches
    it and stays as it is, with the settings its caller gave it; the
    connections of the threads that have ended (the event writer, which
    the caller stopped) and of the other threads to the database at
    *current_path* are closed, each after the statement in flight on
    it, and those threads open a new one at their next ``_get_db()``
    (the generation is bumped).  Elsewhere the file goes while it is
    open and nothing is done.
    """
    if os.name != "nt":
        return
    own.execute(f"DETACH DATABASE {EVENTS_SCHEMA}")
    locked_call(_init_tables_lock, _close_other_conns_locked, own, current_path)


def _close_other_conns_locked(own: sqlite3.Connection, current_path: str) -> None:
    """Body of :func:`_let_go_of_events_file`; the caller holds ``_init_tables_lock``."""
    _prune_dead_thread_conns()
    _bump_db_generation()
    _thread_local.gen = _db_generation  # *own* stays this thread's connection
    for key, (conn, _owner, path) in list(_open_conns.items()):
        if path == current_path and conn is not own:
            _drop_open_conn_locked(key)
            conn.close()


_HISTORY_SELECT = (
    "SELECT id, timestamp, task, has_events, result, chat_id, "
    "model, work_dir, version, tokens, cost, steps, "
    "is_parallel, "
    "start_ts, end_ts, is_favorite, parent_task_id, max_budget, "
    "is_side_channel, tags, sea, success, is_cron, machine, is_pinned, user "
    "FROM task_history "
)

# Row shape shared by the composer-history queries
# (``_prefix_match_tasks``, ``_load_input_texts``): task_history rows
# are UNIONed with ``steer_inputs`` rows, whose ``rid`` is 0 so a
# timestamp tie is broken in favour of the task_history row.
_INPUT_TEXTS_SELECT = (
    "SELECT task, timestamp, rowid AS rid FROM task_history "
)

_TASK_ID_RE = re.compile(r"^[0-9a-f]{32}$")


def is_task_history_id(value: object) -> TypeGuard[str]:
    """Return True when *value* is shaped like a ``task_history.id``.

    The canonical id format is 32 lowercase hex digits without
    hyphens: ``uuid.uuid4().hex``, or an id of that shape which the
    task runner builds for the rows of one run (not a UUID4: no
    reader parses a version).  Callers use this guard at IPC / SQL
    boundaries to reject malformed or legacy-int payloads before
    they propagate.
    """
    return isinstance(value, str) and _TASK_ID_RE.fullmatch(value) is not None


def _coerce_parent_task_id(value: object) -> str:
    """Return a canonical ``parent_task_id`` column value.

    Accepts only a 32-char lowercase-hex id (:func:`is_task_history_id`).
    Any other shape (None, empty, int, list, dict, any other string)
    maps to the empty-string sentinel that ``NOT_SUBAGENT`` treats as
    "not a sub-agent" — preventing garbage parent ids from being
    silently persisted as text that never matches any real row id.
    """
    return value if is_task_history_id(value) else ""


def _extract_parent_task_id(payload: dict[str, object]) -> str:
    """Extract the canonical parent task id from an extra payload.

    Shared by :func:`_add_task` and :func:`_save_task_extra`, which
    both accept the parent link in two shapes: a flat
    ``parent_task_id`` value, or the legacy nested
    ``{"subagent": {"parent_task_id": <uuid>}}`` object (a bare
    ``"subagent": <uuid>`` string is tolerated too).  The two shapes
    are mutually exclusive — passing both keys is always rejected, so
    a caller can never smuggle two conflicting parents into one write.

    Args:
        payload: The extra dict a caller handed to the task writer.

    Returns:
        The coerced parent task id (``""`` when absent or malformed —
        see :func:`_coerce_parent_task_id`).

    Raises:
        ValueError: If *payload* contains both ``'subagent'`` and
            ``'parent_task_id'`` keys.
    """
    if "subagent" in payload and "parent_task_id" in payload:
        raise ValueError(
            "Cannot pass both 'parent_task_id' and 'subagent' "
            "in a task extra payload"
        )
    sub = payload.get("subagent")
    if isinstance(sub, dict):
        return _coerce_parent_task_id(sub.get("parent_task_id"))
    if sub is not None:
        return _coerce_parent_task_id(sub)
    return _coerce_parent_task_id(payload.get("parent_task_id"))


def _row_to_extra_json(row: sqlite3.Row) -> str:
    """Build the legacy-compat ``extra`` JSON string from typed columns.

    Many consumers (history sidebar, replay) read ``entry["extra"]`` as
    a JSON-encoded string.  This helper synthesizes the same shape from
    the new flat columns so those consumers continue to work unchanged.
    """
    payload: dict[str, object] = {}
    try:
        payload["model"] = _safe_str(row["model"])
        payload["work_dir"] = _safe_str(row["work_dir"])
        payload["version"] = _safe_str(row["version"])
        payload["tokens"] = _safe_int(row["tokens"], 0)
        payload["cost"] = _safe_float(row["cost"], 0.0)
        payload["steps"] = _safe_int(row["steps"], 0)
        payload["is_parallel"] = bool(row["is_parallel"])
        # The same fallback to the insertion timestamp the history
        # sidebar applies, so replay synthesis (task_settings events)
        # and the sidebar agree on when a legacy task started.
        payload["startTs"] = launch_ms(row["start_ts"], row["timestamp"])
        payload["endTs"] = _safe_int(row["end_ts"], 0)
        payload["max_budget"] = _safe_float(row["max_budget"], 0.0)
        payload["is_favorite"] = bool(row["is_favorite"])
        # Only when set, so a row without them reads exactly as before
        # the columns existed.
        for key in ("tags", "sea", "user"):
            if row[key]:
                payload[key] = _safe_str(row[key])
        if row["is_cron"]:
            payload["is_cron"] = True
        if row["parent_task_id"]:
            sub: dict[str, object] = {
                "parent_task_id": _safe_str(row["parent_task_id"]),
            }
            if row["is_side_channel"]:
                sub["side_channel"] = True
            payload["subagent"] = sub
    except (KeyError, IndexError):
        return ""
    # Strings, bounded ints, finite floats and booleans only (the
    # ``_safe_*`` coercers, ``launch_ms``): always valid RFC 8259 JSON.
    return json.dumps(payload, allow_nan=False)


def _history_row_to_dict(row: sqlite3.Row) -> dict[str, object]:
    """Convert a ``_HISTORY_SELECT`` row into a consumer-friendly dict.

    Exposes every selected typed column (``model``, ``cost``, etc.) so
    callers that switched to the new flat schema can read them
    directly, AND synthesises the legacy ``extra`` JSON string so
    callers that still parse ``entry["extra"]`` continue to work
    without any migration on their end.
    """
    out: dict[str, object] = {col: row[col] for col in row.keys()}
    out["extra"] = _row_to_extra_json(row)
    return out


_INDEX_DDL: tuple[str, ...] = (
    "CREATE INDEX IF NOT EXISTS idx_th_timestamp ON task_history(timestamp)",
    "CREATE INDEX IF NOT EXISTS idx_th_task ON task_history(task)",
    "CREATE INDEX IF NOT EXISTS idx_th_chat_id ON task_history(chat_id)",
    # A chat's tasks in the order they ran: its last task, and the task
    # just before another (``_chat_parent_locked``, ``_LINEAGE_STEP``),
    # are one seek instead of a scan of the chat per lookup.
    "CREATE INDEX IF NOT EXISTS idx_th_chat_timestamp "
    "ON task_history(chat_id, timestamp)",
    "CREATE INDEX IF NOT EXISTS idx_th_parent_task_id "
    "ON task_history(parent_task_id)",
)

_EVENT_INDEX_DDL: tuple[str, ...] = (
    "CREATE INDEX IF NOT EXISTS {schema}.idx_ev_task_id ON events(task_id)",
    # UNIQUE: the database is shared by several processes whose
    # in-memory ``_next_seq_cache`` counters cannot see each other, so
    # a stale counter must FAIL the insert (and force a re-read of
    # ``MAX(seq)``) instead of silently persisting a duplicate
    # ``(task_id, seq)`` pair that misorders replay.
    "CREATE UNIQUE INDEX IF NOT EXISTS {schema}.idx_ev_task_seq "
    "ON events(task_id, seq)",
)
"""The indexes of ``events``, to be created in the schema that holds it (``events_schema``)."""

_EVENT_TABLES_DDL = """
    -- No foreign key to task_history: the tasks are in the history
    -- file, and a key cannot cross files.  The writer inserts for a
    -- task that has a row (_write_event_batch_locked) and a delete
    -- takes a task's events with it (_delete_task_rows).
    CREATE TABLE IF NOT EXISTS {schema}.events (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        task_id TEXT NOT NULL,
        seq INTEGER NOT NULL,
        event_json TEXT NOT NULL,
        timestamp REAL NOT NULL
    );
    -- Claimed failed-event journal snapshots whose rows have been
    -- committed to ``events``.  The marker is inserted in the SAME
    -- transaction as the rows, so a replayer that dies between the
    -- commit and the snapshot file's unlink cannot cause the next
    -- replayer to insert the rows again under fresh seqs (the
    -- snapshot's unique ``.consumed-<pid>-<uuid>`` claim name is
    -- the key).  Rows are pruned once the file is really gone.
    CREATE TABLE IF NOT EXISTS {schema}.replayed_journals (
        snapshot TEXT PRIMARY KEY,
        timestamp REAL NOT NULL DEFAULT 0
    );
    -- The seqs of the stub transcript of a task that recorded none
    -- (_write_stub_transcript), written in the transaction of its
    -- rows.  A journal replay that brings the prompt or the result
    -- the task did record deletes the stub by them
    -- (_drop_disproved_stubs).
    CREATE TABLE IF NOT EXISTS {schema}.stub_transcripts (
        task_id TEXT PRIMARY KEY,
        first_seq INTEGER NOT NULL,
        last_seq INTEGER NOT NULL
    );
"""
"""The tables of the events file (``db_files.EVENT_TABLES``), for the schema that holds them.

The marker and the stub seqs are with the events they are committed
with: a transaction over two files commits each file on its own.
"""


def _dedupe_event_seqs(conn: sqlite3.Connection) -> None:
    """Resequence events of tasks holding duplicate ``(task_id, seq)`` rows.

    Databases written before ``idx_ev_task_seq`` existed can already
    contain duplicate sequence numbers (two processes with stale
    ``_next_seq_cache`` counters).  Creating the unique index over
    them would fail forever, so this migration renumbers every
    affected task's events to ``0..n-1`` in their existing order
    (``seq`` first, insertion ``id`` as the tie-break, so the first
    occurrence keeps its position).  No row is deleted — resequencing
    preserves every recorded event, which is the safest repair.

    Args:
        conn: Connection to migrate (caller manages the transaction).
    """
    dup_tasks = [
        row[0] for row in conn.execute(
            "SELECT DISTINCT task_id FROM ("
            "SELECT task_id FROM events "
            "GROUP BY task_id, seq HAVING COUNT(*) > 1)"
        ).fetchall()
    ]
    for tid in dup_tasks:
        rows = conn.execute(
            "SELECT id FROM events WHERE task_id = ? ORDER BY seq, id",
            (tid,),
        ).fetchall()
        for new_seq, row in enumerate(rows):
            conn.execute(
                "UPDATE events SET seq = ? WHERE id = ?", (new_seq, row[0]),
            )
    if dup_tasks:
        logger.warning(
            "resequenced duplicate event seqs for %d task(s) before "
            "creating idx_ev_task_seq", len(dup_tasks),
        )


def _repair_and_create_index(conn: sqlite3.Connection, ddl: str) -> None:
    """Atomically repair duplicate event seqs and create *ddl*'s index.

    ``_init_tables_lock`` is process-LOCAL, so a concurrent old
    process can insert another duplicate ``(task_id, seq)`` row
    between an autocommit repair and the index retry — leaving
    duplicate rows AND no ``idx_ev_task_seq``.  Repair and creation
    therefore run together inside ONE cross-process SQLite write
    transaction (``BEGIN IMMEDIATE``), which every process on the
    database respects, and the combined step is retried a bounded
    number of times so a writer that sneaks a duplicate in between
    attempts cannot strand the database without the index.

    Args:
        conn: Connection to repair and create the index on.  When it
            already owns a transaction (the legacy-schema migration
            runs inside its own ``BEGIN IMMEDIATE``), the repair joins
            that transaction — the caller's write lock already
            excludes other processes — instead of nesting a ``BEGIN``.

    Raises:
        sqlite3.IntegrityError: When every attempt was refused (only
            possible if duplicates keep reappearing, which a held
            write transaction prevents; kept as a bounded safety
            valve rather than an infinite loop).
    """
    if conn.in_transaction:
        _dedupe_event_seqs(conn)
        conn.execute(ddl)
        return
    attempts = 3
    for attempt in range(attempts):
        try:
            with _immediate_txn(conn):
                _dedupe_event_seqs(conn)
                conn.execute(ddl)
            return
        except sqlite3.IntegrityError:
            if attempt == attempts - 1:
                raise
            _race_delay()


def _apply_index_ddl(conn: sqlite3.Connection) -> None:
    """Create every index in :data:`_INDEX_DDL` on *conn*.

    The unique ``idx_ev_task_seq`` index can be refused by a
    pre-existing database that already holds duplicate
    ``(task_id, seq)`` rows; those are repaired and the creation
    retried atomically via :func:`_repair_and_create_index`.

    Args:
        conn: Connection to create the indexes on.
    """
    schema = events_schema(conn)
    for ddl in (*_INDEX_DDL, *(ddl.format(schema=schema) for ddl in _EVENT_INDEX_DDL)):
        try:
            conn.execute(ddl)
        except sqlite3.IntegrityError:
            _repair_and_create_index(conn, ddl)


def _init_tables(conn: sqlite3.Connection) -> None:
    """Create all tables and indexes.

    The tables of the events go into the events file, which is
    attached to *conn* here when its opener did not
    (:func:`~kiss.agents.sorcar.db_files.attach_events_db`), or stay in
    the history file of a database whose events were not moved out yet
    (:func:`~kiss.agents.sorcar.db_files.events_schema`).
    """
    attach_events_db(conn)
    conn.executescript(_EVENT_TABLES_DDL.format(schema=events_schema(conn)))
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS task_history (
            id TEXT PRIMARY KEY,
            timestamp REAL NOT NULL,
            task TEXT NOT NULL,
            has_events INTEGER DEFAULT 0,
            result TEXT DEFAULT '',
            chat_id CHAR(32) DEFAULT '',
            model TEXT DEFAULT '',
            work_dir TEXT DEFAULT '',
            version TEXT DEFAULT '',
            tokens INTEGER DEFAULT 0,
            cost REAL DEFAULT 0.0,
            steps INTEGER DEFAULT 0,
            -- The framework (AgentState, sorcar.run()) defaults the
            -- toggle to ON, so a row whose producer did not state a
            -- value must read as ON too; DEFAULT 0 would label it
            -- "no parallel" in the history sidebar.
            is_parallel INTEGER DEFAULT 1,
            start_ts INTEGER DEFAULT 0,
            end_ts INTEGER DEFAULT 0,
            is_favorite INTEGER DEFAULT 0,
            parent_task_id TEXT DEFAULT '',
            -- The run's budget cap in USD (0.0 = unknown / legacy
            -- row); shown by the static task panel's settings info.
            max_budget REAL DEFAULT 0.0,
            -- Token of the process that created the row; see
            -- _process_owner_token / _recover_orphaned_tasks.
            owner TEXT DEFAULT '',
            -- 1 for a side-channel sub-agent (the /ask answerer): its
            -- result lands in the parent's transcript, so replays close
            -- its nested tab instead of re-opening it.
            is_side_channel INTEGER DEFAULT 0,
            -- Comma-separated classification of the task ("work,coding");
            -- written when the task finishes (task_metadata.classify_task_tags).
            tags TEXT DEFAULT '',
            -- File stem of the SEA that ran the task
            -- ("write_paper_sea", "cron_agent"); '' for a plain run.
            sea TEXT DEFAULT '',
            -- The agent's own finish() verdict: 0 for
            -- finish(success=False), 1 for success, NULL when the run
            -- returned no verdict (a crash, a stop, a legacy row).
            success INTEGER,
            -- 1 for tasks started by the scheduler, an agent or another
            -- program rather than by a user, and for their sub-tasks.
            -- The Chats list hides these unless its Cron chip is on.
            is_cron INTEGER DEFAULT 0,
            -- JSON {model: [cost, tokens]} of the task's own LLM calls
            -- (its llm_call events), written with the final cost, so the
            -- Spend panel files a set_model switch under the model that
            -- ran; '' = not recorded (legacy row).
            model_costs TEXT DEFAULT '',
            -- Short host name of the machine the task ran on, stamped
            -- by kiss.scripts.sync_db when it copies the row in from
            -- that machine's database; '' = this database's machine.
            machine TEXT DEFAULT '',
            -- The task this one continues in its chat's tree: the task
            -- the user loaded before running it, else the chat's last
            -- task then.  '' for a chat's first task, a sub-agent's row
            -- (it continues the task that dispatched it, parent_task_id)
            -- and a row from before the column; see _load_task_lineage.
            chat_parent_id TEXT DEFAULT '',
            -- 1 when the user pinned the task in the CHATS panel, which
            -- lists pinned rows right after the running ones
            -- (_set_task_pinned, _history_order_sql).
            is_pinned INTEGER DEFAULT 0,
            -- 1 once the user edited the task's tags in the Task Info
            -- panel (_set_task_tags): the tags are the user's from
            -- then on, and nothing derives them again
            -- (task_metadata.write_task_tags).
            tags_edited INTEGER DEFAULT 0,
            -- The user whose command started the task: the e-mail
            -- address that user signed in with (kiss.server.users), ''
            -- while nobody is signed in on the machine.  A sub-agent's
            -- row carries its parent's (_add_task).
            user TEXT DEFAULT ''
        );
        -- One row per chat: a 6-8 word summary of what the chat's tasks
        -- did, the launch instant (epoch ms) of its latest task and
        -- that task's completion instant (0 while it runs).
        -- Maintained by _save_task_extra when a task finishes.
        -- user_summary is the title the user typed over it in the
        -- CHATS panel ('' = none), is_favorite the star the user
        -- gave the chat there, is_pinned the pin and project_id the
        -- project the chat is in ('' = none, else projects.id); all
        -- four survive every recompute.
        CREATE TABLE IF NOT EXISTS chat_summaries (
            chat_id TEXT PRIMARY KEY,
            summary TEXT DEFAULT '',
            last_launched INTEGER DEFAULT 0,
            last_finished INTEGER DEFAULT 0,
            user_summary TEXT DEFAULT '',
            is_favorite INTEGER DEFAULT 0,
            is_pinned INTEGER DEFAULT 0,
            project_id TEXT DEFAULT ''
        );
        -- One row per project of the Projects page: a named group of
        -- chats (chat_summaries.project_id) with settings of its own.
        -- settings is a JSON object holding only what differs from the
        -- settings of the product (see projects.settings_overrides): a
        -- key that is absent follows config.json and the key store.
        -- is_pinned lists the project in the Pinned section of the
        -- CHATS panel; created_at and updated_at are epoch seconds.
        -- user is who created the project, the one it belongs to
        -- ('' = the owner of the machine).
        CREATE TABLE IF NOT EXISTS projects (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL DEFAULT '',
            description TEXT NOT NULL DEFAULT '',
            settings TEXT NOT NULL DEFAULT '{}',
            is_pinned INTEGER NOT NULL DEFAULT 0,
            created_at REAL NOT NULL DEFAULT 0,
            updated_at REAL NOT NULL DEFAULT 0,
            user TEXT DEFAULT ''
        );
        -- The tables from here to chat_group_created are written only
        -- where the installation shares things between users and has
        -- the chat between them; elsewhere they stay empty.  They are
        -- declared here, with the rest of the schema, so that one
        -- history opens in every installation.
        -- What its owner lets others see or use: a task, a chat or a
        -- project (kind, object_id) shared with grantee (a lower-cased
        -- e-mail address, '*' for everybody who may sign in to this
        -- machine, or 'group:<group_id>' for the members of a group of
        -- the user chat) to read ('read'), to write messages that run
        -- once an owner allows them ('ask'), or to send messages to
        -- as well ('full'); granted_by is the sharer ('' = the owner
        -- of a machine signed in nowhere).  The rules are in
        -- kiss.server.access.  A row goes with the object it names.
        -- (Whose a chat is, chat_owners, is created with its rows in
        -- _add_missing_columns.)
        CREATE TABLE IF NOT EXISTS shares (
            kind TEXT NOT NULL,
            object_id TEXT NOT NULL,
            grantee TEXT NOT NULL,
            mode TEXT NOT NULL,
            granted_by TEXT NOT NULL,
            created_at REAL NOT NULL,
            PRIMARY KEY (kind, object_id, grantee)
        );
        CREATE INDEX IF NOT EXISTS idx_shares_grantee ON shares(grantee, kind);
        -- The message somebody a chat is shared with in 'ask' mode
        -- wrote into it (a server for several users records it), which
        -- waits for an owner of the chat to allow or deny it: one per
        -- chat and sender.  The sender is who the server stamped the
        -- command with: user, an address ('' = the owner of a machine
        -- signed in nowhere), and by_owner, whether that was the
        -- owner of this machine (1) or a guest (0).  peer says how
        -- a guest got in: through another daemon that has this
        -- machine registered, which lets its own users in (1), or
        -- by signing in to this machine (0).  The address alone does
        -- not tell: this machine may have listed it once.  command
        -- is the command as its sender sent it (JSON), which Allow
        -- runs.  A row goes with its chat, and when it is allowed,
        -- denied or withdrawn.
        CREATE TABLE IF NOT EXISTS write_requests (
            chat_id TEXT NOT NULL,
            user TEXT NOT NULL,
            by_owner INTEGER NOT NULL,
            peer INTEGER NOT NULL,
            id TEXT NOT NULL,
            command TEXT NOT NULL,
            created_at REAL NOT NULL,
            PRIMARY KEY (chat_id, user, by_owner)
        );
        -- The named groups of the user chat that the users of this
        -- machine are in, with their members, as the tunnel server
        -- last said (the chat between the users keeps them up): what is
        -- shared with a group (shares.grantee = 'group:<group_id>')
        -- is shared with the members listed here.
        CREATE TABLE IF NOT EXISTS chat_groups (
            group_id INTEGER PRIMARY KEY,
            name TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS chat_group_members (
            group_id INTEGER NOT NULL,
            member TEXT NOT NULL,
            PRIMARY KEY (group_id, member)
        );
        CREATE INDEX IF NOT EXISTS idx_chat_group_members_member
            ON chat_group_members(member);
        -- The identity of the tunnel server's chat store that the groups
        -- above were last copied from (one row at most; none, or '',
        -- for a store that tells none).  The ids of the groups are
        -- counted per store: what is shared with a group ends when the
        -- store is another one.
        CREATE TABLE IF NOT EXISTS chat_store (
            id TEXT NOT NULL
        );
        -- As of which number the groups above were last cleared (one row
        -- at most).  They count for the access rules only in a process
        -- that holds this number for the history: whoever keeps them
        -- takes another one to have them count for nothing at once,
        -- without a write.
        -- claim counts the keepers that took the groups over, one after
        -- the other: the one that cleared them last is the newest, and
        -- one that it replaced clears nothing any more.
        CREATE TABLE IF NOT EXISTS chat_groups_cleared (
            gen INTEGER NOT NULL,
            claim INTEGER NOT NULL
        );
        -- When each group of the user chat was created, by the tunnel
        -- server's word.  Kept whatever is forgotten of the groups: a
        -- group that is described under an id with another time is
        -- another group (of another store, or of one restored from a
        -- backup, which names itself as before), and what was shared
        -- with the group of that id ends.
        CREATE TABLE IF NOT EXISTS chat_group_created (
            group_id INTEGER PRIMARY KEY,
            created INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS model_usage (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            model TEXT NOT NULL UNIQUE,
            count INTEGER DEFAULT 0,
            -- ``is_last`` is retained in the schema for backward
            -- compatibility with existing databases, but is no longer
            -- read or written (the default model is a setting stored in
            -- ``config.json``, see _load_default_model).  Keeping the
            -- column here ensures the table schema does not change for
            -- new or existing databases.
            is_last INTEGER DEFAULT 0,
            -- When the model was picked last (epoch seconds), 0 for a
            -- model picked only before the column existed.
            last_used REAL DEFAULT 0
        );
        CREATE TABLE IF NOT EXISTS file_usage (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            path TEXT NOT NULL UNIQUE,
            count INTEGER DEFAULT 0,
            last_used REAL DEFAULT 0
        );
        -- Neither written nor read any more (it fed the Frequent-tasks
        -- menu, which is gone).  Kept so that a database from an
        -- earlier release keeps its rows and the scripts that name
        -- the table (carry_over_tables.py) keep working.
        CREATE TABLE IF NOT EXISTS frequent_tasks (
            task TEXT PRIMARY KEY,
            count INTEGER NOT NULL DEFAULT 0,
            timestamp REAL NOT NULL DEFAULT 0
        );
        -- Text the user typed into a RUNNING task's composer (steer
        -- mode).  Such a message never gets a task_history row, so it
        -- is remembered here for the composer's autocomplete (prefix
        -- completions, ghost text, ArrowUp history).
        -- user is who typed it last ('' for the owner of the machine):
        -- the one whose composer offers it again.
        CREATE TABLE IF NOT EXISTS steer_inputs (
            text TEXT PRIMARY KEY,
            timestamp REAL NOT NULL DEFAULT 0,
            user TEXT NOT NULL DEFAULT ''
        );
        -- The id of every task the user deleted (_delete_task_rows), with
        -- the moment of the deletion.  The task database is synced between
        -- machines by adding the rows one of them lacks
        -- (kiss.scripts.sync_db), and without this record a task deleted
        -- here would come back from the other machine on the next sync;
        -- with it the deletion travels instead.  Rows are never pruned:
        -- a tombstone is a few dozen bytes.
        CREATE TABLE IF NOT EXISTS deleted_tasks (
            id TEXT PRIMARY KEY,
            deleted_ts REAL NOT NULL
        );
        -- The same for a deleted chat: its tasks are in deleted_tasks, and
        -- this says that its chat_summaries row (the title the user gave
        -- it, among other things) went too -- deleting a task keeps the
        -- chat's row unless it was the chat's last, so the task
        -- tombstones alone cannot tell.
        CREATE TABLE IF NOT EXISTS deleted_chats (
            chat_id TEXT PRIMARY KEY,
            deleted_ts REAL NOT NULL
        );
        -- A sub-agent this daemon's task ran on another machine
        -- (run_agent(machine=...)): its row lives in that machine's
        -- history only.  cost/tokens/steps are what the local parent
        -- has been charged for it so far (the fold at dispatch return,
        -- then each late delta); model_costs is the machine's split of
        -- that spend by model (JSON {model: [cost, tokens]}, '' until
        -- the machine reported one).  See _record_remote_subtask.
        CREATE TABLE IF NOT EXISTS remote_subtasks (
            task_id TEXT PRIMARY KEY,
            parent_task_id TEXT NOT NULL,
            machine TEXT NOT NULL,
            model TEXT DEFAULT '',
            cost REAL DEFAULT 0,
            tokens INTEGER DEFAULT 0,
            steps INTEGER DEFAULT 0,
            model_costs TEXT DEFAULT '',
            timestamp REAL NOT NULL
        );
        -- A late charge (task_id's spend) owed to or held by a row
        -- (parent_task_id) whose ledger did not carry it: the growth of a
        -- remote_subtasks record owed to a RUNNING ancestor, whose live
        -- agent banks it on its ledger, marked so first (banked, with the
        -- ledger totals before it), or late spend added straight to a
        -- FINISHED row whose ledger never had it (settled at once).  The
        -- row holds a charge once settled into its totals; every
        -- absolute snapshot of the row's ledger settles the charges it
        -- does not hold again.  Kept as long as the row exists.  See
        -- _charge_remote_subtask, _add_late_usage_locked and
        -- _settle_remote_charges.
        CREATE TABLE IF NOT EXISTS remote_charges (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            task_id TEXT NOT NULL,
            parent_task_id TEXT NOT NULL,
            cost REAL NOT NULL,
            tokens INTEGER NOT NULL,
            steps INTEGER NOT NULL,
            banked INTEGER NOT NULL DEFAULT 0,
            banked_cost REAL NOT NULL DEFAULT 0,
            banked_tokens INTEGER NOT NULL DEFAULT 0,
            banked_steps INTEGER NOT NULL DEFAULT 0,
            settled INTEGER NOT NULL DEFAULT 0
        );
        CREATE INDEX IF NOT EXISTS idx_rc_parent_task_id
            ON remote_charges(parent_task_id);
        -- The rows the orphan sweep finalized for a process that was
        -- gone (_backfill_orphan_progress), each with the time from
        -- which it counts as finished: its end_ts when it had one,
        -- else the sweep's clock.  Such a row's totals are rebuilt from
        -- its events whenever more of them arrive (_recover_usage), and
        -- an event created from that time on is the row's own totals
        -- after a late charge, not the dead task's ledger.  Kept as
        -- long as the row exists.
        CREATE TABLE IF NOT EXISTS swept_tasks (
            task_id TEXT PRIMARY KEY,
            finished_ts REAL NOT NULL
        );
        -- What a chat loaded in pieces is sent of a task before its
        -- Trajectory panel is opened (piece, see
        -- server/lazy_replay.py: first_piece), kept so that opening
        -- the chat again reads neither the task's events nor a scan of
        -- them.  It holds while the task has the events it was laid
        -- out from (events of them, the last at last_seq) and the
        -- layout that made it stands (layout).  It names event rows
        -- and holds none of their text.  Dropped with its task.
        CREATE TABLE IF NOT EXISTS first_pieces (
            task_id TEXT PRIMARY KEY,
            events INTEGER NOT NULL,
            last_seq INTEGER NOT NULL,
            layout INTEGER NOT NULL,
            piece TEXT NOT NULL
        );
        -- The tasks that were brought back from the archive
        -- (history_archive.ensure_live), with the time: opened again,
        -- their chat stays in this file for as long as one that was
        -- just used.  Pruned by the daily pass (history_archive.run).
        CREATE TABLE IF NOT EXISTS restored_tasks (
            task_id TEXT PRIMARY KEY,
            restored_ts REAL NOT NULL
        );
        -- The scheduled automations of this machine (cron_agent): the
        -- job list, one row per job in list order (rowid), the whole
        -- job record as a JSON object in job and its "id" beside it.
        -- The id is not unique: the list never had to hold an id once
        -- (the job file of earlier releases could be edited by hand),
        -- and a removal takes every job of an id.  The machine's own:
        -- no sync moves it, and a snapshot that leaves the machine is
        -- emptied of it (scripts/sync-task-db.sh), because a job
        -- copied to another machine would fire on both.
        CREATE TABLE IF NOT EXISTS cron (
            id TEXT NOT NULL,
            job TEXT NOT NULL
        );
    """)
    # Columns first: an index over a column this version added to an
    # existing table can only be created once the column is there.
    _add_missing_columns(conn)
    _apply_index_ddl(conn)
    if events_schema(conn) != "main":
        # No release that knows one file only may create ``events`` here.
        conn.execute(TRIPWIRE_DDL.format(schema="main"))


_ADDED_CHARGE_COLUMNS: tuple[tuple[str, str], ...] = (("settled", "INTEGER NOT NULL DEFAULT 0"),)
"""Columns of ``remote_charges`` added after its first release (as ``ADDED_TASK_COLUMNS``)."""

_ADDED_USAGE_COLUMNS: tuple[tuple[str, str], ...] = (("last_used", "REAL DEFAULT 0"),)
"""Columns of ``model_usage`` added after its first release (as ``ADDED_TASK_COLUMNS``)."""

_ADDED_STEER_COLUMNS: tuple[tuple[str, str], ...] = (("user", "TEXT NOT NULL DEFAULT ''"),)
"""Columns of ``steer_inputs`` added after its first release (as ``ADDED_TASK_COLUMNS``).

A text from before ``user`` is the machine owner's: the default."""


def _add_missing_columns(conn: sqlite3.Connection) -> None:
    """Add columns introduced after a database was first created.

    ``CREATE TABLE IF NOT EXISTS`` cannot extend an existing table, so
    every column added to :func:`_init_tables` after the first release
    needs a matching ``ALTER TABLE`` here.  The columns and their
    backfills live in :mod:`kiss.agents.sorcar.history_columns`, shared
    with ``kiss.scripts.sync_db`` so that a database synced across two
    releases comes out the same as one migrated here; the columns of
    ``remote_charges``, ``model_usage`` and ``steer_inputs``, which are
    not synced, are :data:`_ADDED_CHARGE_COLUMNS`,
    :data:`_ADDED_USAGE_COLUMNS` and :data:`_ADDED_STEER_COLUMNS`.
    ``chat_owners`` (whose each chat is) is created here rather than in
    :func:`_init_tables`, with a row for every chat the database
    already holds (:func:`record_chat_owners`): like a column and its
    backfill, the table and its rows land together or not at all.

    The columns and their backfill run as ONE transaction: the
    connection is autocommit, and a column that landed without its
    backfill (a Stop injected on the opening task thread, a crash)
    would never be backfilled, since the next open finds it present.
    SQLite's DDL is transactional, so the rollback drops the column
    again and the next open redoes both.  A caller that already owns a
    transaction (``backfill_task_metadata``'s ``with conn:``) covers
    the atomicity itself, as in :func:`_repair_and_create_index`.

    The transaction is opened only when a column is absent.  This runs
    for every connection a thread opens (every reader and writer calls
    ``_get_db()`` before taking ``_rw_lock``, so no token is held for
    it), and ``BEGIN IMMEDIATE`` waits up to ``_BUSY_TIMEOUT_MS``
    behind any other process's write transaction; a reader must not
    pay that when there is nothing to migrate.  The checks run again inside the
    transaction, so a peer that migrated in between adds nothing twice.

    Args:
        conn: Connection whose ``task_history``, ``chat_summaries``,
            ``projects``, ``remote_charges``, ``model_usage`` and
            ``steer_inputs`` tables to extend, and to give ``chat_owners``.
    """
    if not (
        missing_columns(conn, TASK_TABLE, ADDED_TASK_COLUMNS)
        or missing_columns(conn, CHAT_TABLE, ADDED_SUMMARY_COLUMNS)
        or missing_columns(conn, "remote_charges", _ADDED_CHARGE_COLUMNS)
        or missing_columns(conn, "model_usage", _ADDED_USAGE_COLUMNS)
        or missing_columns(conn, "steer_inputs", _ADDED_STEER_COLUMNS)
        or missing_columns(conn, PROJECT_TABLE, ADDED_PROJECT_COLUMNS)
        or not has_table(conn, OWNER_TABLE)
    ):
        return
    txn = nullcontext() if conn.in_transaction else _immediate_txn(conn)
    with txn:
        complete_rows(conn, add_missing_columns(conn, TASK_TABLE, ADDED_TASK_COLUMNS))
        add_missing_columns(conn, CHAT_TABLE, ADDED_SUMMARY_COLUMNS)
        # A charge of a remote_charges table from before ``settled`` is one
        # its row has not settled (settling dropped them then): the default.
        add_missing_columns(conn, "remote_charges", _ADDED_CHARGE_COLUMNS)
        if add_missing_columns(conn, "model_usage", _ADDED_USAGE_COLUMNS):
            # The picks made so far carry no date.  The one whose place in
            # time is known is the last: it is dated now.
            conn.execute(
                "UPDATE model_usage SET last_used = ? WHERE model = ?",
                (time.time(), _load_last_model()),
            )
        add_missing_columns(conn, "steer_inputs", _ADDED_STEER_COLUMNS)
        # A project from before ``user`` is the machine owner's: the default.
        add_missing_columns(conn, PROJECT_TABLE, ADDED_PROJECT_COLUMNS)
        if not has_table(conn, OWNER_TABLE):
            conn.execute(OWNER_DDL)
            record_chat_owners(conn)


_MACHINES_BACKFILLED = "task-machines-backfilled"
"""Marker file, next to ``history.db``, of a database :func:`_backfill_task_machines` repaired."""


def _backfill_task_machines() -> int:
    """Stamp ``machine`` on the rows a history sync copied in before the column existed.

    Such rows read '' like this machine's own, so the CHATS panel listed
    them as tasks of this machine;
    :func:`~kiss.agents.sorcar.history_columns.task_origins` works out
    where each one ran from its first events.  That read takes about a
    minute on a history of several GB, so it runs on a connection of its
    own and outside ``_rw_lock``, on the daemon thread ``AgentServer``
    starts for it; only the UPDATE takes SQLite's write lock, and it
    sets rows that are still unstamped only.  Runs once per database: a
    marker file next to it records the repair, and a failure (logged)
    leaves no marker, so the next start tries again.

    Returns:
        The number of rows stamped.
    """
    db_path = _DB_PATH
    marker = db_path.parent / _MACHINES_BACKFILLED
    if marker.exists():
        return 0
    # Release only a thread connection this call opens: a caller's own stays usable.
    opened_here = getattr(_thread_local, "conn", None) is None
    try:
        try:
            _get_db()  # the migration that adds the column
            conn = db_files.connect(db_path, isolation_level=None, timeout=30.0)
            try:
                origins = task_origins(conn)
                with _immediate_txn(conn):
                    conn.executemany(
                        "UPDATE task_history SET machine = ?"
                        " WHERE id = ? AND COALESCE(machine, '') = ''",
                        origins,
                    )
            finally:
                conn.close()
            marker.touch()
        except (sqlite3.Error, OSError):
            logger.warning(
                "Could not work out where the synced tasks of %s ran", db_path, exc_info=True,
            )
            return 0
        return len(origins)
    finally:
        if opened_here:
            _close_thread_db()


def _migrate_old_schema_if_needed(conn: sqlite3.Connection) -> bool:
    """Port a pre-UUID task_history DB to the new schema in-place.

    Detects the old schema (``task_history.id`` is ``INTEGER``), creates
    new-shaped tables under temporary names, assigns each row a fresh
    ``uuid.uuid4().hex``, copies row data into the typed columns, remaps
    every ``events.task_id`` to the new UUID, then atomically replaces
    the old tables.  The JSON ``extra`` column holds the per-row
    metadata; a database from before 2026-04-13 has no such column,
    and its rows migrate with the metadata defaults.

    Returns ``True`` when migration was performed, ``False`` when the
    DB already has the new schema or no ``task_history`` table yet.
    """
    cols = {
        r[1]: (r[2] or "").upper()
        for r in conn.execute("PRAGMA table_info(task_history)").fetchall()
    }
    if not cols or cols.get("id") == "TEXT":
        return False
    conn.execute("PRAGMA foreign_keys=OFF")
    try:
        with _immediate_txn(conn):
            return _migrate_old_schema_locked(conn)
    finally:
        conn.execute("PRAGMA foreign_keys=ON")


def _legacy_flag(v: object, missing: int = 0) -> int:
    """Coerce a legacy ``extra`` value to a 0/1 column value.

    *missing* is returned for a key the old row never recorded —
    the framework toggles predate their own persistence, so
    mapping their absence to 0 would assert that a legacy run had
    worktree/parallel/auto-commit explicitly DISABLED, the exact
    opposite of the framework default at the time.
    """
    if v is None:
        return missing
    if isinstance(v, str):
        return 0 if v.strip().lower() in {"", "0", "false", "no"} else 1
    return 1 if bool(v) else 0


def _migrate_old_schema_locked(conn: sqlite3.Connection) -> bool:
    """Body of :func:`_migrate_old_schema_if_needed` inside its write transaction.

    Re-checks the schema under the lock (another process may have
    migrated first) and returns ``False`` without writing when there
    is nothing to port.
    """
    cols_locked = {
        r[1]: (r[2] or "").upper()
        for r in conn.execute(
            "PRAGMA table_info(task_history)"
        ).fetchall()
    }
    if not cols_locked or cols_locked.get("id") == "TEXT":
        return False
    extra_column = "extra" if "extra" in cols_locked else "''"
    conn.execute("DROP TABLE IF EXISTS task_history__new")
    conn.execute("DROP TABLE IF EXISTS events__new")
    conn.execute(
        "CREATE TABLE task_history__new ("
        "id TEXT PRIMARY KEY, "
        "timestamp REAL NOT NULL, "
        "task TEXT NOT NULL, "
        "has_events INTEGER DEFAULT 0, "
        "result TEXT DEFAULT '', "
        "chat_id CHAR(32) DEFAULT '', "
        "model TEXT DEFAULT '', "
        "work_dir TEXT DEFAULT '', "
        "version TEXT DEFAULT '', "
        "tokens INTEGER DEFAULT 0, "
        "cost REAL DEFAULT 0.0, "
        "steps INTEGER DEFAULT 0, "
        "is_parallel INTEGER DEFAULT 1, "
        "start_ts INTEGER DEFAULT 0, "
        "end_ts INTEGER DEFAULT 0, "
        "is_favorite INTEGER DEFAULT 0, "
        "parent_task_id TEXT DEFAULT '', "
        "owner TEXT DEFAULT ''"
        ")"
    )
    conn.execute(
        "CREATE TABLE events__new ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "task_id TEXT NOT NULL REFERENCES task_history__new(id), "
        "seq INTEGER NOT NULL, "
        "event_json TEXT NOT NULL, "
        "timestamp REAL NOT NULL"
        ")"
    )
    rows = conn.execute(
        "SELECT id, timestamp, task, has_events, result, chat_id, "
        f"{extra_column} FROM task_history ORDER BY id ASC"
    ).fetchall()
    id_map: dict[int, str] = {int(r[0]): uuid.uuid4().hex for r in rows}
    dropped_unknown_keys = 0
    known_extra_keys = {
        "model", "work_dir", "version", "tokens", "cost", "steps",
        "is_parallel", "startTs", "endTs", "is_favorite", "subagent",
    }
    for r in rows:
        old_id = int(r[0])
        extra_raw = r[6] or ""
        try:
            extra = json.loads(extra_raw) if extra_raw else {}
        except (json.JSONDecodeError, TypeError):
            extra = {}
        if not isinstance(extra, dict):
            extra = {}
        parent_task_id = ""
        sub = extra.get("subagent")
        if isinstance(sub, dict):
            old_parent = sub.get("parent_task_id")
            if isinstance(old_parent, int):
                parent_task_id = id_map.get(old_parent, "")
            elif (
                isinstance(old_parent, str)
                and _TASK_ID_RE.fullmatch(old_parent)
            ):
                parent_task_id = old_parent
        for k in extra:
            if k not in known_extra_keys:
                dropped_unknown_keys += 1
        conn.execute(
            "INSERT INTO task_history__new (id, timestamp, task, "
            "has_events, result, chat_id, model, work_dir, version, "
            "tokens, cost, steps, is_parallel, "
            "start_ts, end_ts, is_favorite, "
            "parent_task_id) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                id_map[old_id], r[1], r[2],
                r[3] or 0, r[4] or "", r[5] or "",
                _safe_str(extra.get("model")), _safe_str(extra.get("work_dir")),
                _safe_str(extra.get("version")), _safe_int(extra.get("tokens")),
                _safe_float(extra.get("cost")),
                _safe_int(extra.get("steps")),
                _legacy_flag(extra.get("is_parallel"), missing=1),
                _safe_int(extra.get("startTs")),
                _safe_int(extra.get("endTs")),
                _legacy_flag(extra.get("is_favorite")), parent_task_id,
            ),
        )
    has_events_table = conn.execute(
        "SELECT 1 FROM sqlite_master "
        "WHERE type='table' AND name='events'"
    ).fetchone() is not None
    dropped_events = 0
    if has_events_table:
        ev_rows = conn.execute(
            "SELECT task_id, seq, event_json, timestamp FROM events"
        ).fetchall()
        for er in ev_rows:
            try:
                new_tid = id_map.get(int(er[0]))
            except (TypeError, ValueError):
                new_tid = None
            if new_tid is None:
                dropped_events += 1
                continue
            conn.execute(
                "INSERT INTO events__new "
                "(task_id, seq, event_json, timestamp) "
                "VALUES (?, ?, ?, ?)",
                (new_tid, er[1], er[2], er[3]),
            )
        conn.execute("DROP TABLE events")
    conn.execute("DROP TABLE task_history")
    conn.execute(
        "ALTER TABLE task_history__new RENAME TO task_history"
    )
    conn.execute(
        "ALTER TABLE events__new RENAME TO events"
    )
    _apply_index_ddl(conn)
    if dropped_unknown_keys:
        logger.warning(
            "task_history migration dropped %d unknown extra key(s)",
            dropped_unknown_keys,
        )
    if dropped_events:
        logger.warning(
            "task_history migration dropped %d orphan event row(s) "
            "whose task_id had no surviving parent",
            dropped_events,
        )
    return True


#: Sentinel returned by :func:`_db_file_identity` when ``os.stat``
#: failed for a reason OTHER than the file being absent (EACCES, EIO,
#: EMFILE, ...).  Impossible as a real ``(st_dev, st_ino)`` pair.
_FILE_ID_UNKNOWN: tuple[int, int] = (-1, -1)


def _db_file_identity(path: str) -> tuple[int, int] | None:
    """Return the ``(st_dev, st_ino)`` identity of *path*.

    ``None`` means the file is CONFIRMED absent — ``os.stat`` raised
    ``FileNotFoundError`` (ENOENT/ENOTDIR).  Any other ``OSError`` is a
    transient or environmental failure that says nothing about whether
    the file exists, so the distinct sentinel :data:`_FILE_ID_UNKNOWN`
    is returned instead; callers must treat it as "identity unknown,
    assume unchanged" — never as "file deleted or replaced".

    Conflating the two was catastrophic: one transient stat failure
    under heavy load made every thread treat its healthy connection as
    stale, and the reconnect path then deleted the LIVE ``-wal``/
    ``-shm`` sidecars out from under the remaining connections,
    corrupting the database and losing every commit still in the WAL.

    The identity distinguishes a file that was deleted and recreated
    at the same pathname from the original file — a plain existence
    check cannot.
    """
    try:
        st = os.stat(path)
    except FileNotFoundError:
        return None
    except OSError:
        logger.warning(
            "transient stat failure on %s; assuming file unchanged",
            path,
            exc_info=True,
        )
        return _FILE_ID_UNKNOWN
    return (st.st_dev, st.st_ino)


class _DbFileReplaced(sqlite3.OperationalError):
    """A new connection is not on the file its pathname names (:func:`_require_opened_file`)."""


#: Connections one :func:`_get_db` call opens at most; a file replaced
#: during every one of those setups fails the call (:class:`_DbFileReplaced`).
_DB_CONNECT_ATTEMPTS = 5


def _require_opened_file(current_path: str, file_id: tuple[int, int] | None) -> None:
    """Raise :class:`_DbFileReplaced` unless *current_path* names the file a connection opened.

    *file_id* is the identity read BEFORE the connection's open: SQLite
    opens the pathname itself, so an identity read after the open may be
    that of a file put there since, and the old file's handle cached
    under it passes :func:`_get_db`'s validity test for good while its
    writes go into the unlinked file.  A file the open created has no
    such identity (``None``).  A stat that fails for another reason than
    absence proves nothing and passes.
    """
    if file_id is None or _db_file_identity(current_path) not in (file_id, _FILE_ID_UNKNOWN):
        raise _DbFileReplaced(
            f"{current_path} was created or replaced while a connection to it was set up"
        )


def _get_db() -> sqlite3.Connection:
    """Return a per-thread database connection, creating one if needed.

    Each calling thread gets its own ``sqlite3.Connection`` so that
    concurrent threads never share cursor state.  Connections are
    cached in ``threading.local()`` and invalidated when:

    * ``_db_generation`` is bumped (:func:`_bump_db_generation`),
    * ``_DB_PATH`` changes (test redirects), or
    * the file at ``_DB_PATH`` is deleted or replaced on disk (its
      ``(st_dev, st_ino)`` identity no longer matches the one the
      cached connection was opened against), or
    * the ``-shm`` sidecar this process is mapped to was deleted or
      replaced on disk (:func:`_sidecars_orphaned`) — then EVERY
      connection in the process is closed first
      (:func:`_recover_orphaned_sidecars`), because a new connection
      cannot work while any old one keeps the dead mapping alive.

    A new connection is returned only if the file it opened is the one
    at ``_DB_PATH`` once it is set up (:func:`_require_opened_file`);
    otherwise another is opened, :data:`_DB_CONNECT_ATTEMPTS` in all,
    and the last one's :class:`_DbFileReplaced` is the call's.

    Inside ``history_archive.archive_view()`` the calling thread gets
    that block's read-only connection instead, on which the tables of
    the archived chats stand for the live ones.
    """
    tl = _thread_local
    view: sqlite3.Connection | None = getattr(tl, "archive_view", None)
    if view is not None:
        return view
    tl_conn: sqlite3.Connection | None = getattr(tl, "conn", None)
    tl_gen: int = getattr(tl, "gen", -1)
    tl_path: str | None = getattr(tl, "path", None)
    current_path = _current_db_path()
    current_id = _db_file_identity(current_path)
    _maybe_reset_caches(current_path, current_id)
    attached = _attached_shm.get(current_path)
    if attached is not None and _sidecars_orphaned(current_path, current_id, attached):
        _recover_orphaned_sidecars(current_path, attached)
    # Read AFTER the recovery above: it bumps the generation, and this
    # thread's cached handle (closed by it) must be seen as stale.
    gen_snapshot = _db_generation

    if (
        tl_conn is not None
        and tl_gen == gen_snapshot
        and tl_path == current_path
        and (
            # A transient stat failure proves nothing about the file;
            # keep using the healthy cached connection rather than
            # tearing it down and reconnecting to a database that is
            # momentarily unreadable.
            current_id is _FILE_ID_UNKNOWN
            or (
                current_id is not None
                and getattr(tl, "file_id", None) == current_id
            )
        )
    ):
        return tl_conn

    if tl_conn is not None:
        # Forget the handle BEFORE closing it: when the reconnect
        # below raises (the database file is unreadable right now) the
        # cache must not keep pointing at a closed connection that a
        # later call would hand out as valid.
        tl.conn = None
        tl.file_id = None
        _retire_conn(tl_conn)

    _ensure_kiss_dir()
    _adopt_legacy_db_name(current_path)
    _ensure_events_split(current_path)
    for _retry in range(_DB_CONNECT_ATTEMPTS - 1):
        try:
            return _connect_thread_db(current_path, gen_snapshot)
        except _DbFileReplaced:
            pass  # that connection is retired: connect to the file now there
    return _connect_thread_db(current_path, gen_snapshot)


def _connect_thread_db(current_path: str, gen_snapshot: int) -> sqlite3.Connection:
    """Open a connection to *current_path* and cache it on the calling thread.

    The connection is cached under the identity of the file it opened
    (:func:`_open_db_connection`) and returned only if the pathname
    still names that file once it is set up; :class:`_DbFileReplaced`
    otherwise.  On that, a Stop or any other exception, the thread's
    cache is emptied and the connection closed: the registry would hold
    it open for as long as the thread lives, cached by nobody.

    Args:
        current_path: The database file.
        gen_snapshot: The ``_db_generation`` the caller read before the
            open, cached with the connection.

    Returns:
        The connection, now the calling thread's cached one.
    """
    attached = _attached_shm.get(current_path)
    try:
        try:
            conn = _open_db_connection(current_path, gen_snapshot)
        except sqlite3.OperationalError as exc:
            code = getattr(exc, "sqlite_errorcode", 0) or 0
            # A fresh connection failing with SQLITE_IOERR while older ones
            # are open is the dead -shm mapping (see ``_sidecars_orphaned``)
            # caught before the identity check could see it — e.g. the
            # sidecars were unlinked between the stat above and the open.
            # The mapping the open joined is the one recorded before it; a
            # recovery completed since then (the entry is a new object, or
            # gone) stands down.  When nothing was recorded before the open,
            # the first connection of the process was registered during it
            # and the entry it recorded is the one the open joined.
            if attached is None:
                attached = _attached_shm.get(current_path)
            if code & 0xFF != sqlite3.SQLITE_IOERR or attached is None:
                raise
            _recover_orphaned_sidecars(current_path, attached)
            # The recovery bumped the generation; snapshot again BEFORE the
            # reopen (never after: a bump racing the open must still retire
            # this connection on the next call).
            gen_snapshot = _db_generation
            conn = _open_db_connection(current_path, gen_snapshot)
        _adopt_legacy_journal_snapshots(conn, current_path)
        _require_opened_file(current_path, _thread_local.file_id)
    except BaseException:
        _close_thread_db()
        raise
    return conn


_LEGACY_DB_NAME = "sorcar.db"  # the database's name before version 2026.10.2


def _is_another_databases(path: Path) -> bool:
    """Say that the file at *path*, the new name of an events file or an archive, is to go.

    :func:`adopt_legacy_file` asks while the history file is still
    under its legacy name, and so are its other files: a distinct file
    that has one of their new names already belongs to another database.
    """
    return True


def _adopt_legacy_db_name(current_path: str) -> None:
    """Rename a ``sorcar.db`` left by a pre-2026.10.2 install to *current_path*.

    The database was ALSO called ``history.db`` from March 2026 until
    2026-04-24, when it became ``sorcar.db`` and the old file was left
    where it was.  An install from those weeks has both names when it
    upgrades, and the leftover under the new name is not the database:
    its schema cannot even be opened (``no such column:
    parent_task_id``), while every task since lives in ``sorcar.db``.
    :func:`kiss.core.config.is_pre_2026_04_db` recognises
    the leftover by its schema and :func:`adopt_legacy_file` sets it
    aside (as ``history.db.stale-<UTC time>``) before the rename.

    The journals named after the database (:func:`_failed_events_path`,
    :func:`_final_results_path`) are adopted on their own, so that they
    follow even when the database itself was renamed by the deploy
    scripts (``rsorcar``, ``scripts/sync-task-db.sh``), which only
    know about the database and its ``-wal``/``-shm`` sidecars.

    A database that had its events in a file of their own, and an
    archive, under the legacy name keeps them: those files are renamed
    first, the history file last, so that nobody opens the database
    under its new name before what it reads is beside it.  Only with
    the history file, though: beside a database that keeps its current
    name, files under the legacy one belong to another database.  A
    distinct file that has one of the new names already is another
    database's too and is set aside first (``<name>.stale-<UTC time>``):
    left there, the renamed database would show that file's events and
    its own would stay under the legacy name.
    """
    db_file = Path(current_path)
    legacy_file = db_file.with_name(_LEGACY_DB_NAME)
    database = ("-wal", "-shm", "")
    if (
        legacy_file.is_file()
        and not legacy_file.is_symlink()
        and (not db_file.exists() or is_pre_2026_04_db(db_file))
    ):
        old_db = archive_db_path(db_file)
        legacy_old = os.path.basename(archive_db_path(legacy_file))
        # The legacy names by the rule alone: an adoption that was cut short left a link
        # under the archive's, and the events file of what it leads to has its new name.
        for path, legacy in (
            (events_db_path(old_db), db_files.events_name(legacy_old)),
            (old_db, legacy_old),
            (events_db_path(db_file), db_files.events_name(_LEGACY_DB_NAME)),
        ):
            adopt_legacy_file(Path(path), legacy, database, stale=_is_another_databases)
    adopt_legacy_file(db_file, _LEGACY_DB_NAME, database, stale=is_pre_2026_04_db)
    for journal in (".failed_events.jsonl", ".final_results.jsonl"):
        adopt_legacy_file(db_file.with_name(db_file.name + journal), _LEGACY_DB_NAME + journal)


def _adopt_legacy_journal_snapshots(conn: sqlite3.Connection | None, current_path: str) -> bool:
    """Rename claimed journal snapshots of the legacy database after *current_path*.

    A ``.consumed-*`` snapshot (:func:`_claim_journal_snapshots`) left
    by a replay that crashed or was refused is only discovered under
    the active database's name.  Its basename is also its exactly-once
    marker in ``replayed_journals``, so the marker is re-keyed too and
    a snapshot whose rows were committed before the crash is still
    never inserted twice.

    The marker is copied to the new name BEFORE the rename and the old
    one deleted after it.  This runs outside :func:`_journal_file_lock`
    (the replayer holds that lock while it calls :func:`_get_db`), so a
    replay in another thread may claim the renamed snapshot the instant
    it appears; it must find the marker already there, or it would
    insert the committed rows a second time.  A copy left behind by a
    failed rename is a stale row, which is harmless.

    The LEGACY journal's lock is held for all of it, taken without
    waiting.  A process of the previous version, which the symlink
    :func:`_adopt_legacy_db_name` leaves keeps working, replays these
    snapshots under that lock and commits their rows with a marker
    under the legacy name: a snapshot renamed between its read and
    that commit carried no marker along, and the next replay under the
    new name inserted its rows again.  While that lock is held the
    adoption is left to the next attempt: every new connection makes
    one, and so does every flush (:func:`_replay_failed_events`, with
    *conn* ``None``: the calling thread's connection, fetched once a
    legacy snapshot is seen).  A thread keeps its connection for as
    long as the database file stays, so without the flush a snapshot
    whose replayer died before its commit, the lock free again, was
    never adopted.  A database that itself has the legacy name has
    nothing to adopt: renamed to its own name, a snapshot would only
    lose its marker.

    A refused write (the busy timeout expired behind another process's
    transaction, a ``disk I/O error``) or a database that cannot be
    opened is logged and ends the adoption for now; the snapshot stays
    under its legacy name until the next attempt.  It must not
    propagate: an exception here makes :func:`_connect_thread_db`
    close *conn*, and every :func:`_get_db` call of the thread would
    fail the same way; out of a flush it would end the event writer.

    Returns:
        False while a snapshot waits under its legacy name for a later
        attempt (its replayer holds the lock, the database or the
        directory refused; a directory that cannot be listed may hold
        one).  Its rows are older than every row journalled under the
        new name, so the caller replays none of those before it.
    """
    legacy_base = _failed_events_path(_LEGACY_DB_NAME)
    legacy_prefix = legacy_base + _JOURNAL_CONSUMED_SUFFIX
    directory = os.path.dirname(current_path) or "."
    new_base = os.path.basename(_failed_events_path(current_path))
    try:
        names = [name for name in os.listdir(directory) if name.startswith(legacy_prefix)]
    except FileNotFoundError:  # pragma: no cover — no journal directory, so no snapshot
        return True
    except OSError:
        return False
    if not names or new_base == legacy_base:
        return True
    if conn is None:
        try:
            # Before the lock: a connection opened here adopts on its own, under it.
            conn = _get_db()
        except Exception:
            logger.warning(
                "legacy journal snapshots not adopted; retrying on the next flush", exc_info=True
            )
            return False
    with _journal_file_lock(os.path.join(directory, legacy_base), timeout=0) as locked:
        if not locked:
            return False
        for name in names:
            new_name = new_base + name[len(legacy_base):]
            try:
                conn.execute(
                    "INSERT OR IGNORE INTO replayed_journals (snapshot, timestamp) "
                    "SELECT ?, timestamp FROM replayed_journals WHERE snapshot = ?",
                    (new_name, name),
                )
                try:
                    os.replace(os.path.join(directory, name), os.path.join(directory, new_name))
                except FileNotFoundError:  # pragma: no cover — another process adopted it first
                    continue
                _race_delay()
                conn.execute("DELETE FROM replayed_journals WHERE snapshot = ?", (name,))
            except (sqlite3.Error, OSError):  # an OSError: the rename was refused
                logger.warning(
                    "legacy journal snapshot %s not adopted; retrying on the next flush",
                    name, exc_info=True,
                )
                return False
    return True


_split_checked: dict[str, tuple[int, int] | None] = {}
"""The identity each database file had when this process last looked whether its events
have a file of their own (:func:`_ensure_events_split`)."""

_SPLIT_LOCK_TIMEOUT_S = 600.0
"""Longest wait for another process that is splitting the database.

Its split of a large database keeps the lock for the copy of the
history tables and :data:`events_split.SPLIT_GRACE_S` after it.
"""


def _ensure_events_split(current_path: str) -> None:
    """Give the database at *current_path* its events file before a connection opens it.

    A database written by a release that kept the events in
    ``history.db`` is split here (:mod:`kiss.agents.sorcar.events_split`),
    once per file and process: the look that tells whether there is
    work costs two short-lived connections, and nothing once the file
    is known.  One process at a time works on the files, under the
    lock file ``<history.db>.split.lock``; a second one waits for it
    and then finds the work done.

    A split that cannot be made now (another process has the database
    open, the database refuses) is logged and left for the next
    process to start: the connection then finds the events where they
    were, and everything works as it did on one file.

    A history that stays one file (``db_files.SINGLE_FILE_MARKER_TABLE``)
    is not split; one that was split before it became such takes its
    archived chats and its events back here, when
    :func:`_make_single_file` did not finish.
    """
    file_id = _db_file_identity(current_path)
    unknown = file_id is None or file_id is _FILE_ID_UNKNOWN
    if unknown or _split_checked.get(current_path) == file_id:
        return
    join = events_split.events_join_needed(current_path)
    if join or events_split.events_split_needed(current_path):
        try:
            with open(current_path + ".split.lock", "a+", encoding="utf-8") as handle:
                lock_exclusive(handle, timeout=_SPLIT_LOCK_TIMEOUT_S)
                if join:
                    from kiss.agents.sorcar import history_archive

                    # First: a history that holds its events has no way back from the archive.
                    history_archive.restore_everything(current_path)
                    events_split.join_events_file(current_path)
                else:
                    events_split.split_events(
                        current_path, _migrate_old_schema_if_needed, events_split.SPLIT_GRACE_S
                    )
        except (sqlite3.Error, OSError, TimeoutError):
            logger.warning(
                "the events of %s were not moved %s; the next start tries again",
                current_path, "back" if join else "to their own file", exc_info=True,
            )
    _split_checked[current_path] = _db_file_identity(current_path)


def _make_single_file() -> None:
    """Bring the events file and the archive of the active database back into its history file.

    For the caller that just made the history one that stays one file
    (``db_files.SINGLE_FILE_MARKER_TABLE``, the history vault of the
    private package): from here on every row of the database is in
    ``history.db``, which is the file that caller looks after.  The
    archived chats come back first
    (:func:`kiss.agents.sorcar.history_archive.restore_everything`),
    then the tables of the events file
    (:func:`kiss.agents.sorcar.events_split.join_events`), in one
    transaction under the write lock; the files that are left empty
    are deleted.  On a large database both take minutes, once.  On
    Windows no connection of this process has the events file open by
    then (:func:`_let_go_of_events_file`).

    A crash on the way is finished by the next process to open the
    database (:func:`_ensure_events_split`) and by the next run of
    the archive (``history_archive.run``).
    """
    from kiss.agents.sorcar import history_archive

    history_archive.restore_everything()
    db = _get_db()
    if not is_attached(db):
        return
    _stop_event_writer()  # nothing is left to write to the events file
    with _rw_lock.write_lock():
        events_split.join_events(db)
    _let_go_of_events_file(db, _current_db_path())
    events_split.remove_db_files(events_db_path(_current_db_path()))


def _set_aside_stale_events(current_path: str) -> None:
    """Rename the events file and the archive of a history file that does not exist.

    The history file about to be created is a new database, and the
    files beside its name are those of the one that was deleted:
    attached, the events would be the transcripts of whichever new
    task gets the id of an old one, and a search would list the chats
    of the old archive.  Each is kept, never deleted
    (``events_split.set_aside``).  Called under ``_init_tables_lock``
    and only while the history file is absent: a file a peer just
    created has its own files.

    A peer, a thread that is past its own look or another process,
    creates the history file and its events file at any moment, and
    its archive later: those new files must stay.  So what is renamed,
    under the database's lock file (``<history.db>.split.lock``), is
    what is found there before a second look, under the lock, still
    finds no history file: an events file and an archive are made only
    beside a history file, so new ones have theirs there by then, and
    a file that shows up after that look is one of a peer's new
    database.  The history file is created, empty, before the lock is
    released, so that an opener that waited for the lock finds it and
    renames nothing.  With nothing to rename no lock is taken, and the
    connection creates the history file as it does for every new
    database.

    Raises:
        TimeoutError: When another process keeps the lock file for
            longer than :data:`_SPLIT_LOCK_TIMEOUT_S`.
    """
    if os.path.exists(current_path):
        return
    old_path = archive_db_path(current_path)
    paths = (events_db_path(current_path), old_path, events_db_path(old_path))
    if not any(map(os.path.exists, paths)):
        return
    with open(current_path + ".split.lock", "a+", encoding="utf-8") as handle:
        lock_exclusive(handle, timeout=_SPLIT_LOCK_TIMEOUT_S)
        stale = [path for path in paths if os.path.exists(path)]
        if os.path.exists(current_path):
            return
        for path in stale:
            logger.warning(
                "%s has no history file; kept as %s", path, events_split.set_aside(path)
            )
        # By SQLite, as the connection would: with its mode, and its error where it cannot.
        sqlite3.connect(current_path).close()


def _enter_wal(conn: sqlite3.Connection, schema: str) -> str:
    """Switch the database *conn* knows as *schema* to WAL and return its journal mode.

    Retried for 30 seconds while another connection holds the file busy.
    """
    wal_deadline = time.monotonic() + 30.0
    while True:
        try:
            return str(conn.execute(f"PRAGMA {schema}.journal_mode=WAL").fetchone()[0])
        except sqlite3.OperationalError as exc:
            code = getattr(exc, "sqlite_errorcode", None)
            busy = (
                code in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)
                if code is not None
                else "locked" in str(exc).lower()
                or "busy" in str(exc).lower()
            )
            if not busy or time.monotonic() >= wal_deadline:
                raise
            time.sleep(0.05)


def _register_new_conn(conn: _LockedConnection, current_path: str) -> None:
    """Switch *conn* to WAL, create the schema and enter it in :data:`_open_conns`.

    Both files of the database are switched: the history file and the
    events file attached to it.  The caller holds ``_init_tables_lock``
    (see :func:`_open_db_connection`).
    """
    journal_mode = _enter_wal(conn, "main")
    events_mode = _enter_wal(conn, EVENTS_SCHEMA) if is_attached(conn) else ""
    _migrate_old_schema_if_needed(conn)
    _init_tables(conn)
    # The first live connection is the one that created (or
    # re-created) the process's -shm mapping; a later one only
    # joins it.  Re-record for the first so an identity left
    # over from a fully closed earlier generation (SQLite
    # deletes the sidecars on the last close) is not compared
    # against the new mapping.
    _prune_dead_thread_conns()
    first_live = not _path_has_open_conns(current_path)
    _open_conns[id(conn)] = (
        conn, threading.current_thread(), current_path,
    )
    db_id = _db_file_identity(current_path)
    shm_id = _db_file_identity(current_path + "-shm")
    if shm_id is None and journal_mode == "wal":
        # The statements above mapped a -shm that is gone by now: the
        # sidecars were unlinked while this connection was set up.
        # Left unrecorded, no ``_get_db()`` looked for them again and
        # every new connection failed with ``disk I/O error``.
        shm_id = _SHM_DELETED
    attached = _attached_shm.get(current_path)
    if (
        db_id is not None
        and db_id is not _FILE_ID_UNKNOWN
        and shm_id is not None
        and shm_id is not _FILE_ID_UNKNOWN
        and (first_live or attached is None or attached[0] != db_id)
    ):
        _attached_shm[current_path] = mapping = (db_id, shm_id)
        _record_events_shm(current_path, mapping, events_mode)


def _record_events_shm(current_path: str, mapping: _ShmMapping, journal_mode: str) -> None:
    """Record the ``-shm`` of the events file the process is mapped to since *mapping* was.

    Called under ``_init_tables_lock`` by the connection that recorded
    *mapping*, once its schema is in place: its events file was read
    by then, so its ``-shm`` exists unless it was unlinked meanwhile.

    Args:
        current_path: The history file.
        mapping: The ``_attached_shm`` entry just recorded for it.
        journal_mode: The journal mode of the events file on that
            connection; ``""`` for a history that keeps its events.
    """
    _attached_events_shm.pop(current_path, None)
    if journal_mode != "wal":
        return
    events_path = events_db_path(current_path)
    db_id = _db_file_identity(events_path)
    shm_id = _db_file_identity(events_path + "-shm")
    if db_id is None or db_id is _FILE_ID_UNKNOWN or shm_id is _FILE_ID_UNKNOWN:
        return
    _attached_events_shm[current_path] = (
        mapping, events_path, db_id, _SHM_DELETED if shm_id is None else shm_id,
    )


def _install_user_sql(conn: sqlite3.Connection, current_path: str) -> None:
    """Give *conn* what the SQL of the stores of an installation with several users needs.

    Where the installation has the groups of the chat between users,
    the SQL of their store runs on a connection to the history; so does
    the SQL of the store of what its users share with each other.  For
    every connection that such SQL runs on: the ones of
    :func:`_get_db` and the one that reads the archive
    (``history_archive.archive_view``).

    Args:
        conn: A connection to the history, just opened.
        current_path: The history file it is on.
    """
    groups = singularity.module("userchat.groups_store")
    if groups is not None:
        groups.on_connection(conn, current_path)
    shares = singularity.module("multiuser.shares_store")
    if shares is not None:
        shares.on_connection(conn)


def _open_db_connection(current_path: str, gen_snapshot: int) -> _LockedConnection:
    """Open, configure, register and cache one new connection to *current_path*.

    Runs the WAL pragma (retried while another connection holds the
    database busy), the schema migration and table initialisation under
    ``_init_tables_lock``, then records the connection in
    :data:`_open_conns` and — for the first connection to this database
    file — the identity of the ``-shm`` sidecar the process is now
    mapped to (:data:`_attached_shm`), which is what
    :func:`_sidecars_orphaned` later compares against.

    Args:
        current_path: The database file to open.
        gen_snapshot: The ``_db_generation`` to cache with the connection.

    Returns:
        The configured connection, already the calling thread's cached
        one (a Stop landing as this returns finds it there), under the
        identity of the file read before the open, which no later
        replacement of the file can be mistaken for.  On any failure
        the half-open connection is closed before the exception
        propagates.
    """
    tl = _thread_local
    # Deliberately NO manual cleanup of stale ``-wal``/``-shm``
    # sidecars here.  Application-level unlink of SQLite's sidecar
    # files is impossible to make safe: any check-then-unlink is racy
    # against other threads and OTHER PROCESSES concurrently opening
    # or holding the same database, and unlinking a live WAL destroys
    # committed-but-uncheckpointed pages (the root cause of the
    # 2026-08-15 history.db corruption).  SQLite itself handles a
    # leftover sidecar of a deleted-and-recreated database safely: a
    # WAL whose salt/checksums do not match is ignored and reset on
    # the first write, so no cleanup is needed for correctness.
    file_id = _db_file_identity(current_path)
    if file_id is None:
        locked_call(_init_tables_lock, _set_aside_stale_events, current_path)
    conn = _LockedConnection(current_path, check_same_thread=False, isolation_level=None)
    try:
        # Before the first statement.  The WAL of a handle on a replaced
        # file is still found by name: what the handle wrote, the next
        # connection replays over the file now at the pathname.
        # So is every commit of a handle still open on the old file: no check makes a swap under
        # open connections safe; scripts/sync-task-db.sh stops the app for its own.
        _require_opened_file(current_path, file_id)
        # The one busy handler; ``sqlite3.connect(timeout=...)`` would
        # install another that this pragma immediately replaces.  It
        # waits one slice of ``_BUSY_TIMEOUT_MS`` (``_wait_out_busy``).
        conn.execute(f"PRAGMA busy_timeout={_BUSY_SLICE_MS}")
        conn.execute("PRAGMA foreign_keys=ON")
        # The events file, under the name every statement finds its tables by
        # (none for a history file that keeps the events itself).
        attach_events_db(conn, current_path)
        conn.row_factory = sqlite3.Row
        _install_user_sql(conn, current_path)
        locked_call(_init_tables_lock, _register_new_conn, conn, current_path)
        tl.gen = gen_snapshot
        tl.path = current_path
        tl.file_id = file_id
        tl.conn = conn  # in the ``try``: from here the thread's cache owns the handle
        return conn
    except BaseException:
        # A Stop as this returned: out of the cache before it is closed, or a
        # second Stop in the caller's cleanup leaves the thread a closed handle.
        tl.conn = None
        _forget_open_conn(conn)
        try:
            conn.close()
        except sqlite3.Error:
            pass
        raise


def _bring_back(chat_id: str = "", task_id: object = "") -> None:
    """Move chat *chat_id*, or the chat of task *task_id*, back from the archive if it is there.

    Called where a chat is continued or deleted by its id, before its
    rows are read: the caller then finds them in the live database, as
    if they had never left (``history_archive.ensure_live``).  One
    ``stat`` where the database has no archive.

    Args:
        chat_id: A chat's id, or ``""``.
        task_id: A task's id, or anything else for none.
    """
    from kiss.agents.sorcar import history_archive

    history_archive.ensure_live(chat_id, task_id if isinstance(task_id, str) else "")


def _chat_parent_locked(
    db: sqlite3.Connection, chat_id: str, loaded_task_id: object,
    visible: _RowFilter = ("", ()),
) -> str:
    """Under ``_rw_lock``: the task the next task of chat *chat_id* continues.

    The tasks of a chat form a tree: a task run after the user loaded
    one continues that task, any other continues the chat's last task
    (its most recent row that is no sub-agent's).  A sender who may not
    read every task of the chat continues the last one they may read.

    Args:
        db: The connection to read with.
        chat_id: The chat the next task runs in; ``""`` has no task yet.
        loaded_task_id: The ``task_history.id`` the user loaded, if any.
            One that names no row (a task deleted since) is ignored.
        visible: The rows the next task's sender may read
            (:data:`_RowFilter`, of ``access.visible_tasks_sql``); every
            row by default.  A loaded task it drops is ignored too.

    Returns:
        The parent's row id, or ``""`` when the next task is the
        chat's first: the first its sender may read.
    """
    where, params = visible
    if (
        isinstance(loaded_task_id, str)
        and loaded_task_id
        and db.execute(
            f"SELECT 1 FROM task_history WHERE id = ? {where}", (loaded_task_id, *params),
        ).fetchone()
    ):
        return loaded_task_id
    if not chat_id:
        return ""
    row = db.execute(
        f"SELECT id FROM task_history WHERE chat_id = ? AND {NOT_SUBAGENT} {where}"
        "ORDER BY timestamp DESC, rowid DESC LIMIT 1",
        (chat_id, *params),
    ).fetchone()
    return str(row[0]) if row else ""


def _next_task_parent_among(chat_id: str, loaded_task_id: str, visible: _RowFilter) -> str:
    """Return the task the next task of chat *chat_id* continues, among the rows *visible* keeps.

    A sender who may not read every task of the chat (someone a single
    task of it was shared with) continues the latest one they may read;
    :data:`_EVERY_ROW` keeps the whole chat.  Thread-safe.

    Args:
        chat_id: The chat the next task runs in.
        loaded_task_id: The task its sender loaded before running it,
            if any; ignored when *visible* drops it.
        visible: The rows the sender may read (:data:`_RowFilter`).

    Returns:
        The ``task_history.id`` of the next task's parent, or ``""``
        when the sender may read no task of the chat.
    """
    _bring_back(chat_id, loaded_task_id)
    db = _get_db()
    with _rw_lock.read_lock():
        return _chat_parent_locked(db, chat_id, loaded_task_id, visible)


def _add_task(
    task: str,
    chat_id: str = "",
    extra: dict[str, object] | None = None,
    task_id: str = "",
    follows: tuple[str, _RowFilter] | None = None,
) -> tuple[str, str]:
    """Append a task to the history and return ``(task_id, chat_id)``.

    When *chat_id* is ``""`` (new session), a new UUID-style string
    is generated as the chat session identifier.
    Otherwise the given *chat_id* is stored directly (continuation task).

    When *extra* is provided, its known keys (see ``_EXTRA_COL_MAP``)
    are written into their typed columns in the same INSERT so that
    values known at task creation time (model, work_dir, version,
    toggles) are immediately visible in the history sidebar — even
    before the task completes.  Callers that need to add
    post-completion values (tokens, cost) later call
    :func:`_save_task_extra`, which updates only the columns it is
    given (so an ``is_favorite`` flag set in the meantime survives).

    The row also records the task it continues in its chat's tree
    (``chat_parent_id``, read back by :func:`_load_task_lineage`): the
    ``chat_parent_id`` of *extra* when that task exists, else the
    chat's last task at the insert (:func:`_chat_parent_locked`).  A
    sub-agent's row records none: it continues its dispatching task.

    The first task of a chat that is no sub-agent's makes the chat its
    user's (``chat_owners``, :func:`record_chat_owners`); the later
    ones, whoever sends them, leave that as it is.

    Where the machine has several users, a task that follows one
    shared with its sender in full mode is shared with them too, in
    the transaction that writes its row: the row and its share are
    there together, so whatever the chat's owner says about that share
    comes after it.  On a machine of one user nothing is shared.

    Thread-safe: all writes are protected by ``_rw_lock.write_lock()``.
    The row's ``timestamp`` is taken once ``BEGIN IMMEDIATE`` holds the
    database's write lock: a reader's ``newest`` watermark (the
    composer history's incremental refresh, ``timestamp > since``) is
    the time of a committed row, so a row stamped before the lock but
    committed after another process's newer row would sit behind a
    watermark already issued and never reach the page.

    Args:
        task: The task description string.
        chat_id: Chat session identifier.  ``""`` starts a new session.
        extra: Optional dict of metadata to store immediately.
        task_id: The row's id, a fresh one of the caller's (32 lowercase
            hex digits, :func:`is_task_history_id`); ``""`` generates
            one.  A caller that must finish the row
            even when interrupted as this call returns (a Stop is raised
            before the returned id is bound) chooses the id itself.  An
            id that is not fresh is refused (``sqlite3.IntegrityError``):
            its row is in the table, or lies sealed away under its
            user's key (the private package's history vault).
        follows: Who sent the task and the rows they may read (a
            lower-cased e-mail address and the :data:`_RowFilter` of
            ``access.visible_tasks_sql``), for the share of a task that
            follows one; ``None`` for a task that gets none (a
            sub-agent's, the task of whoever owns every row).

    Returns:
        ``(task_id, chat_id)`` — the inserted row id and the
        chat session identifier.
    """
    # A chat that was archived is continued where its tasks are: here.
    _bring_back(chat_id, task_id)
    db = _get_db()
    payload = dict(extra) if extra else {}
    parent_task_id = _extract_parent_task_id(payload)
    sub = payload.get("subagent")
    is_side_channel = (
        1 if parent_task_id and isinstance(sub, dict)
        and sub.get("side_channel") else 0
    )
    # Minting the marker is file I/O (first call per home); keep it out
    # of the write lock.
    owner = _process_owner_token() or _UNTRACKED_OWNER
    # The row of an id the caller chose may lie sealed away under its user's key (the
    # private package's history vault): the id is taken then, as one in the table is.
    vault = singularity.module("multiuser.history_vault") if task_id else None
    with _rw_lock.write_lock(), _immediate_txn(db):
        if chat_id == "":
            chat_id = _allocate_chat_id()
        if vault is not None and vault.moved("task", task_id):
            raise sqlite3.IntegrityError(f"task_history.id {task_id} is sealed away")
        task_id = task_id or uuid.uuid4().hex
        chat_parent_id = (
            ""
            if parent_task_id
            else _chat_parent_locked(db, chat_id, payload.get("chat_parent_id"))
        )
        # A sub-agent runs for the user of the task that started it,
        # whichever connection its own command came over.
        parent = db.execute(
            "SELECT user FROM task_history WHERE id = ?", (parent_task_id,),
        ).fetchone() if parent_task_id else None
        user = _safe_str(payload.get("user", "") or "") if parent is None else parent[0] or ""
        db.execute(
            "INSERT INTO task_history (id, timestamp, task, chat_id, result, "
            "model, work_dir, version, tokens, cost, steps, is_parallel, "
            "start_ts, end_ts, is_favorite, "
            "parent_task_id, max_budget, owner, is_side_channel, sea, is_cron, "
            "chat_parent_id, user) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                task_id, time.time(), task, chat_id,
                "Agent Failed Abruptly",
                _safe_str(payload.get("model", "") or ""),
                _safe_str(payload.get("work_dir", "") or ""),
                _safe_str(payload.get("version", "") or ""),
                _safe_int(payload.get("tokens"), 0),
                _safe_float(payload.get("cost"), 0.0),
                _safe_int(payload.get("steps"), 0),
                1 if payload.get("is_parallel") else 0,
                _safe_int(payload.get("startTs"), 0),
                _safe_int(payload.get("endTs"), 0),
                1 if payload.get("is_favorite") else 0,
                parent_task_id,
                _safe_float(payload.get("max_budget"), 0.0),
                owner,
                is_side_channel,
                _safe_str(payload.get("sea", "") or ""),
                1 if payload.get("is_cron") else 0,
                chat_parent_id,
                user,
            ),
        )
        if not parent_task_id:
            record_chat_owners(db, [chat_id])
            if follows is not None:
                shares = singularity.module("multiuser.shares_store")
                if shares is not None:
                    shares.share_follow_up(db, task_id, chat_id, *follows)
    _invalidate_chat_context_cache(chat_id)
    return task_id, chat_id


def _task_user(task_id: str, unknown: str = "") -> str:
    """Return the user the task *task_id* runs for: the ``user`` of its row.

    Empty for a task nobody signed in started; *unknown* for an id that
    names no row (a sub-task's parent that ran on another machine).
    """
    with _rw_lock.read_lock():
        row = _get_db().execute(
            "SELECT user FROM task_history WHERE id = ?", (task_id,),
        ).fetchone()
    return _safe_str(row[0]) if row is not None else unknown


def _allocate_chat_id() -> str:
    """Pre-allocate a chat session id without keeping a task row.

    Generates a new UUID-style string that can be used as a unique
    chat session identifier.

    Used by ``ChatSorcarAgent.run`` to fix the session id *before* the
    first task row is persisted, so every early consumer (worktree
    setup, printers) sees the same id the row will carry.

    Returns:
        A unique 32-character string suitable for use as a ``chat_id``.
    """
    return uuid.uuid4().hex


def _mark_legacy_side_channel_rows(task_template: str) -> int:
    """Stamp ``is_side_channel`` on sub-agent rows persisted before their
    runner set the flag.

    A side-channel child (see ``_add_task``) is recognised by its prompt:
    *task_template* is that prompt with a ``{task_id}`` placeholder
    standing for the child's ``parent_task_id``.  Rows already stamped
    are left alone, so the call is idempotent and cheap to repeat.

    Args:
        task_template: The child's prompt template, e.g.
            ``"What have the task with {task_id} done so far ..."``.

    Returns:
        The number of rows newly stamped.
    """
    prefix, _, suffix = task_template.partition("{task_id}")
    db = _get_db()
    with _rw_lock.write_lock():
        cursor = db.execute(
            "UPDATE task_history SET is_side_channel = 1 "
            "WHERE is_side_channel = 0 AND parent_task_id IS NOT NULL "
            "AND parent_task_id != '' AND task = ? || parent_task_id || ?",
            (prefix, suffix),
        )
    return int(cursor.rowcount or 0)


_TAG_FILTER_RE = re.compile(r"^[a-z]+$")


def _tag_filter_sql(tag: str) -> tuple[str, tuple[str, ...]]:
    """Build the ``AND`` clause that keeps only rows tagged ``tag``.

    ``tags`` is a comma-joined string (``"work,coding,testing"``), so the
    row matches when ``,tag,`` occurs in ``,tags,``.  A tag that is not a
    plain lowercase word (the whole vocabulary is) cannot come from the
    history panel's dropdown and is ignored: no clause, no filtering.

    Args:
        tag: The tag to keep, or ``""`` for no tag filter.

    Returns:
        The SQL fragment (empty or ``"AND ... "``) and its parameters.
    """
    if not _TAG_FILTER_RE.match(tag):
        return "", ()
    return "AND (',' || COALESCE(tags, '') || ',') LIKE ? ", (f"%,{tag},%",)


# The instant (epoch seconds) the Chats panel sorts, dates and filters a
# task by: its completion ``end_ts`` (epoch ms); a row without one (still
# running, or a legacy row) falls back to its launch ``timestamp``.  NULL
# when neither is an instant a JavaScript ``Date`` holds (``_MAX_EPOCH_MS``
# either side of the epoch), which is what the panel dates a row with.
# SQLite's dynamic typing lets a foreign tool store text, a BLOB or an
# infinity in either column; ``BETWEEN`` two numbers is false for all
# three (text and BLOBs compare greater than every number).  NULL sorts
# last in ``DESC`` and ``MIN``/``MAX`` skip it.
_HISTORY_DONE_SQL = (
    f"CASE WHEN end_ts BETWEEN 1 AND {_MAX_EPOCH_MS} THEN end_ts / 1000.0 "
    f"WHEN timestamp BETWEEN {-_MAX_EPOCH_MS / 1000} AND {_MAX_EPOCH_MS / 1000} "
    "THEN timestamp END"
)


# A row the Chats panel lists as pinned: the user pinned the task
# itself (``_set_task_pinned``) or its chat (``_set_chat_pinned``).
_HISTORY_PINNED_SQL = (
    "(is_pinned != 0 OR chat_id IN "
    "(SELECT chat_id FROM chat_summaries WHERE is_pinned != 0))"
)


def _history_order_sql(running_task_ids: set[str] | None) -> tuple[str, tuple[str, ...]]:
    """Order running tasks first, then pinned rows, then the rest.

    Inside each of the three the most recently completed row comes
    first.  A pinned task that runs is listed with the running ones.
    """
    ids = tuple(sorted(running_task_ids or ()))
    running = f"WHEN id IN ({','.join('?' for _ in ids)}) THEN 2 " if ids else ""
    section = f"CASE {running}WHEN {_HISTORY_PINNED_SQL} THEN 1 ELSE 0 END DESC, "
    return section + f"{_HISTORY_DONE_SQL} DESC, rowid DESC", ids


_RowFilter = tuple[str, Sequence[object]]
"""A filter a reader applies to the rows it lists: an ``AND (...) `` SQL
fragment and its parameters.  ``kiss.server.access`` builds them from who
is asking (``visible_tasks_sql`` over the columns of ``task_history``,
``visible_projects_sql`` over those of ``projects``, ``own_rows_sql``
over a ``user`` column); this module only puts them into its queries,
so that a page cut by ``LIMIT`` and ``OFFSET`` holds rows the asker may
see and nothing else."""

_EVERY_ROW: _RowFilter = ("", ())
"""The :data:`_RowFilter` that keeps every row: what each reader did before it took one."""


def _load_history(
    limit: int = 0, offset: int = 0, tag: str = "", *,
    query: str = "", work_dir: str = "", running_task_ids: set[str] | None = None,
    own_only: bool = False, project_id: str = "", visible: _RowFilter = _EVERY_ROW,
    visible_names: _RowFilter | None = None,
) -> list[_HistoryEntry]:
    """Load task history entries (most-recent-first). Thread-safe.

    Running tasks come first, then the pinned rows, then the rest
    (:func:`_history_order_sql`), so a page cut by *limit* and *offset*
    shows an old pinned task before a newer one that is not.

    Args:
        limit: Maximum number of entries to return.
            0 returns all entries (no cap).
        offset: Number of entries to skip before returning results.
        tag: When set, only entries carrying this tag are returned.
        query: When set, a case-insensitive substring of the task text
            or the name shown in the chat's header.
        work_dir: When set, only entries whose ``work_dir`` equals it
            (the history panel's WORKDIR dropdown).
        running_task_ids: Tasks to put before completed history, including
            tasks older than the first chronological page.
        own_only: When True, only the tasks that ran on this machine:
            rows a history sync copied in from another machine (a
            non-empty ``machine``) are left out.
        project_id: When set, only the tasks of the chats that are in
            this project (``chat_summaries.project_id``).
        visible: Only the rows this filter keeps: those the asker may
            see (``access.visible_tasks_sql``).
        visible_names: Which chat names the asker may search. Without
            it a restricted task list matches prompts only: a share of
            one task need not include the name of its chat.

    Returns:
        List of history entry dicts with ``id``, ``timestamp``,
        ``task``, ``has_events``, ``result``, and ``chat_id`` keys.
        A search (*query*) goes on into the archive once the tasks of
        the live database are listed (:func:`_archived_matches`); an
        entry found there carries ``archived`` (True).
    """
    query_sql = ""
    query_params: tuple[object, ...] = ()
    if query:
        escaped = query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        pattern = f"%{escaped}%"
        if visible_names is None:
            visible_names = ("AND 0 ", ()) if visible[0] else _EVERY_ROW
        # Match the displayed name (_chat_summaries), not a summary the user replaced.
        query_sql = (
            "AND (task LIKE ? ESCAPE '\\' OR chat_id IN ("
            "SELECT chat_id FROM chat_summaries "
            "WHERE COALESCE(NULLIF(user_summary, ''), summary) LIKE ? ESCAPE '\\' "
            f"{visible_names[0]})) "
        )
        query_params = (pattern, pattern, *visible_names[1])
    work_dir_sql = "AND work_dir = ? " if work_dir else ""
    work_dir_params: tuple[str, ...] = (work_dir,) if work_dir else ()
    own_sql = "AND COALESCE(machine, '') = '' " if own_only else ""
    project_sql = (
        "AND chat_id IN (SELECT chat_id FROM chat_summaries WHERE project_id = ?) "
        if project_id else ""
    )
    project_params: tuple[str, ...] = (project_id,) if project_id else ()
    db = _get_db()
    effective_limit = limit if limit > 0 else -1
    tag_sql, tag_params = _tag_filter_sql(tag)
    order_sql, order_params = _history_order_sql(running_task_ids)
    where_sql = (
        f"FROM task_history WHERE {NOT_SUBAGENT} "
        + query_sql
        + tag_sql
        + work_dir_sql
        + own_sql
        + project_sql
        + visible[0]
    )
    where_params = (
        *query_params, *tag_params, *work_dir_params, *project_params, *visible[1],
    )
    # The page's rows are picked first, by rowid, and read whole after:
    # ordering every row of the table with its texts in tow took three
    # times as long on a history of 100,000 tasks.
    sql = (
        _HISTORY_SELECT
        + f"WHERE rowid IN (SELECT rowid {where_sql}"
        + f"ORDER BY {order_sql} LIMIT ? OFFSET ?) ORDER BY {order_sql}"
    )
    # One SELECT, no ``_rw_lock``: see the module docstring.
    rows = db.execute(
        sql, (*where_params, *order_params, effective_limit, offset, *order_params),
    ).fetchall()
    entries = [_history_row_to_dict(r) for r in rows]
    if query and (limit <= 0 or len(entries) < limit):
        if offset and not entries:
            # The page starts past the last live match: by how many rows?
            offset -= min(
                offset, db.execute("SELECT count(*) " + where_sql, where_params).fetchone()[0],
            )
        else:
            offset = 0
        entries += _archived_matches(
            sql, (*where_params, *order_params), limit - len(entries) if limit > 0 else -1,
            offset, order_params,
        )
    return entries


def _archived_matches(
    sql: str, params: tuple[object, ...], limit: int, offset: int, order_params: tuple[str, ...],
) -> list[_HistoryEntry]:
    """Run a page query of :func:`_load_history` over the archive of the active database.

    The chats nobody used for a while are in ``history.old.db``
    (:mod:`kiss.agents.sorcar.history_archive`); a search of prompts
    and chat names lists them after matches in the live database. The
    same SQL runs on a connection where ``task_history`` and
    ``chat_summaries`` are the archive's and the tables that say who
    may see a row are the live ones.

    Args:
        sql: The page query, ending in its ``LIMIT ? OFFSET ?`` and the outer order.
        params: Its parameters up to the limit.
        limit: The most rows to return; -1 for all.
        offset: The archived matches to skip.
        order_params: The parameters of the outer order.

    Returns:
        The entries, each with ``archived`` set; none when the
        database has no archive.
    """
    from kiss.agents.sorcar import history_archive

    try:
        with history_archive.archive_view() as view:
            if view is None:
                return []
            rows = view.execute(sql, (*params, limit, offset, *order_params)).fetchall()
    except sqlite3.Error:
        # The live matches are listed all the same.
        logger.warning("the archive of the history could not be searched", exc_info=True)
        return []
    entries = [_history_row_to_dict(r) for r in rows]
    for entry in entries:
        entry["archived"] = True
    return entries


_archive_reads: tuple[object, dict[str, Any]] = (None, {})
"""The state the archive was shown in and what :func:`_from_archive` read of every row then."""


def _from_archive[T](read: Callable[[_RowFilter], T], rows: _RowFilter) -> T | None:
    """Return ``read(rows)`` over the tasks that lie in the archive of the history.

    For what is shown of all the work ever done (the Spend subpanel,
    the dates a search spans): a chat nobody used for a month has left
    the live database (:mod:`~kiss.agents.sorcar.history_archive`).
    What lies in the archive changes once a day at most, so what a
    reader finds over every row (the filter of a machine with one
    user) is read once for each state the archive is shown in, not
    once per request.  That state is the archive's own
    (``history_archive.stamp``) and which of its tasks the live
    history file holds as well, hidden in the view: a pass and a
    restore change that with a commit of their own connection to the
    live file, which changes the ``PRAGMA data_version`` of this
    process's.  A filter may read what stays in the live database
    (whom a chat is shared with): with one, the archive is read each
    time.

    Args:
        read: A reader of ``task_history`` through :func:`_get_db`.
        rows: Its row filter.

    Returns:
        What *read* returned, not to be changed by the caller: the
        next call may get the same object.  ``None`` for a database
        without an archive and for one whose archive cannot be read
        (logged).
    """
    from kiss.agents.sorcar import history_archive

    global _archive_reads
    name = read.__name__
    # Read before the rows: a commit landing between the two makes the
    # kept state stale, so the next call reads again.
    state = _archive_state()
    if state is None:
        return None
    every_row = not rows[0]
    if every_row and _archive_reads[0] == state and name in _archive_reads[1]:
        kept: T = _archive_reads[1][name]
        return kept
    try:
        with history_archive.archive_view() as view:
            if view is None:
                return None  # no archive: the block would read the live rows again
            result = read(rows)
    except sqlite3.Error:
        logger.warning("the archive of the history could not be read", exc_info=True)
        return None
    if every_row:
        if _archive_reads[0] != state:
            _archive_reads = (state, {})
        _archive_reads[1][name] = result
    return result


def _archive_state() -> tuple[object, ...] | None:
    """Return the state :func:`_from_archive` reads the archive in, ``None`` without an archive.

    It differs once a task has moved between the live history file
    and the archive: the move commits to the live file on a connection
    of its own, which changes this thread's ``PRAGMA data_version``.
    """
    from kiss.agents.sorcar import history_archive

    stamp = history_archive.stamp()
    if stamp is None:
        return None
    db = _get_db()
    with _rw_lock.read_lock():
        return (stamp, db, db.execute("PRAGMA main.data_version").fetchone()[0])


def _chat_first_tasks(chat_ids: list[str], visible: _RowFilter = _EVERY_ROW) -> dict[str, str]:
    """Return each chat's first (oldest) listable task text. Thread-safe.

    The History sidebar shows one collapsible panel per chat whose
    header is the chat's FIRST task — which may lie beyond the rows the
    current page carries, so it is looked up here over the same row set
    the sidebar lists (sub-agent rows excluded).

    Args:
        chat_ids: Chat session ids to look up; empty ids are skipped.
        visible: Only the rows this filter keeps count: the chat's
            first task among those the asker may see
            (``access.visible_tasks_sql``).

    Returns:
        Mapping of chat id to the task text of its earliest listable
        row — ties on ``timestamp`` break on ``rowid``, the project's
        chronological order (coarse clocks and imported databases do
        produce ties, and a bare column beside ``MIN()`` picks among
        them plan-dependently). The text is truncated to 1000
        characters: the header clamps to 3 lines and its tooltip needs
        no more, while the text is stamped on EVERY row of the chat —
        an unbounded prompt would multiply itself across the whole
        page's JSON. Chats with no listable row are absent.
    """
    ids = sorted({c for c in chat_ids if c})
    if not ids:
        return {}
    db = _get_db()
    placeholders = ",".join("?" * len(ids))
    # One SELECT, no ``_rw_lock``: see the module docstring.
    # NOT_SUBAGENT and the filter are unqualified, so they bind to t2
    # inside the subquery (innermost scope); NOT_SUBAGENT to t outside.
    rows = db.execute(
        "SELECT chat_id, substr(task, 1, 1000) AS task "
        "FROM task_history t "
        f"WHERE chat_id IN ({placeholders}) AND {NOT_SUBAGENT} "
        "AND rowid = (SELECT t2.rowid FROM task_history t2 "
        "WHERE t2.chat_id = t.chat_id "
        f"AND {NOT_SUBAGENT} {visible[0]}"
        "ORDER BY t2.timestamp ASC, t2.rowid ASC LIMIT 1)",
        (*ids, *visible[1]),
    ).fetchall()
    return {str(r["chat_id"]): _safe_str(r["task"]) for r in rows}


def _history_date_range(
    visible: _RowFilter = _EVERY_ROW, archived: bool = False,
) -> tuple[float | None, float | None]:
    """Return the first and last task completion times in the history.

    Computes the min and max of each task's completion time (launch
    time when it has none, see ``_HISTORY_DONE_SQL``) over the same row
    set the History sidebar lists (i.e. excluding sub-agent rows) so
    the sidebar's From/To date inputs can be pre-filled with the
    first and last task dates the date filter compares.  A row whose
    time columns hold no valid instant is left out, so both values
    are finite numbers.  Thread-safe.

    Args:
        visible: Only the rows this filter keeps count: those the
            asker may see (``access.visible_tasks_sql``).
        archived: Whether the tasks in the archive of the history
            count too: a search of the prompts lists them, and the
            page hides a row dated outside the range it is sent.

    Returns:
        ``(min_ts, max_ts)`` in epoch seconds, or ``(None, None)``
        when no listable row has a valid time.
    """
    first, last = _listed_date_range(visible)
    if archived:
        old_first, old_last = _from_archive(_listed_date_range, visible) or (None, None)
        if old_first is not None and old_last is not None:
            first = old_first if first is None else min(first, old_first)
            last = old_last if last is None else max(last, old_last)
    return (first, last)


def _listed_date_range(visible: _RowFilter) -> tuple[float | None, float | None]:
    """Return :func:`_history_date_range` of the tasks the calling thread's connection shows."""
    db = _get_db()
    # One SELECT, no ``_rw_lock``: see the module docstring.
    row = db.execute(
        f"SELECT MIN({_HISTORY_DONE_SQL}) AS mn, MAX({_HISTORY_DONE_SQL}) AS mx "
        f"FROM task_history WHERE {NOT_SUBAGENT} {visible[0]}",
        tuple(visible[1]),
    ).fetchone()
    if row is None or row["mn"] is None or row["mx"] is None:
        return (None, None)
    return (float(row["mn"]), float(row["mx"]))


def _history_work_dirs(visible: _RowFilter = _EVERY_ROW) -> list[str]:
    """Return the folders the listed tasks ran in, the most recently used first.

    Over the same row set the History sidebar lists (sub-agent rows
    excluded), so the WORKDIR dropdown of someone who may see only
    some of the rows offers the folders of those rows and no other.
    Thread-safe.

    Args:
        visible: Only the rows this filter keeps count: those the
            asker may see (``access.visible_tasks_sql``).

    Returns:
        The distinct non-empty ``work_dir`` values, ordered by the
        launch time of the newest task that ran in each.
    """
    db = _get_db()
    # One SELECT, no ``_rw_lock``: see the module docstring.
    rows = db.execute(
        f"SELECT work_dir FROM task_history WHERE {NOT_SUBAGENT} "
        f"AND COALESCE(work_dir, '') != '' {visible[0]}"
        "GROUP BY work_dir ORDER BY MAX(timestamp) DESC, work_dir ASC",
        tuple(visible[1]),
    ).fetchall()
    return [_safe_str(row["work_dir"]) for row in rows]


def _split_tree_spend(
    root: dict[str, Any],
    children: dict[str, list[dict[str, Any]]],
    field: str,
) -> dict[str, float]:
    """Split a top-level task's *field* (``cost`` or ``tokens``) by model.

    A task's persisted total already includes the spend of the
    sub-agents folded into it, which may run on other models.  Each
    task on the tree is credited with its own share, its total minus
    its sub-agents' totals, split by :func:`_split_own_share` among the
    models its own calls ran on, so the shares add up to the top-level
    task's total exactly.  When a task's sub-agents add up to more than
    the task itself (spend that was never folded into it, e.g. rows
    written before a fold was added), they are scaled down to fit and
    the task's own share is 0.

    Args:
        root: The top-level ``task_history`` row (``id``, ``m``, ``mc``,
            *field*).
        children: Sub-agent rows keyed by their ``parent_task_id``.
        field: The column to split, ``"cost"`` or ``"tokens"``.

    Returns:
        Model name to its share of *root*'s *field*.
    """
    shares: dict[str, float] = {}
    stack = [(root, 1.0)]
    seen: set[str] = set()
    while stack:
        row, scale = stack.pop()
        if row["id"] in seen:
            continue
        seen.add(row["id"])
        total = max(float(row[field] or 0), 0.0)
        kids = children.get(row["id"], [])
        kids_total = sum(max(float(k[field] or 0), 0.0) for k in kids)
        kid_scale = scale
        if kids_total > total:
            kid_scale = scale * total / kids_total
        own = _split_own_share(row, max(total - kids_total, 0.0), field)
        for model, amount in own.items():
            shares[model] = shares.get(model, 0.0) + amount * scale
        stack.extend((k, kid_scale) for k in kids)
    return shares


def _split_own_share(row: dict[str, Any], own: float, field: str) -> dict[str, float]:
    """Split a task's *own* spend among the models its own calls ran on.

    The row's ``mc`` (``model_costs``) records the cost and tokens of
    the task's own LLM calls per model (see :func:`_own_model_costs`).
    Each model is credited with what its calls spent; spend no call
    accounts for (a ``decide`` call, a late side-channel charge) stays
    with the row's model.  Should the calls add up to more than *own*,
    they are scaled down to fit.  A row with no record (a legacy row)
    credits everything to its model, and so does one whose amounts add
    up to no finite number: the proportions of such a record are lost
    (infinity times a fit of 0 is NaN, which no JSON reply can carry).

    Args:
        row: The ``task_history`` row (``m``, ``mc``).
        own: The task's own share of *field*, sub-agents excluded.
        field: ``"cost"`` or ``"tokens"``.

    Returns:
        Model name to its part of *own*; the parts add up to *own*.
    """
    try:
        recorded = json.loads(row["mc"] or "{}")
    except (TypeError, ValueError):
        recorded = {}
    index = 0 if field == "cost" else 1
    calls: dict[str, float] = {}
    if isinstance(recorded, dict):
        for model, sums in recorded.items():
            if isinstance(sums, list) and len(sums) == 2:
                calls[model] = max(_safe_float(sums[index]), 0.0)
    called = sum(calls.values())
    if not math.isfinite(called):
        calls, called = {}, 0.0
    fit = min(own / called, 1.0) if called > 0 else 0.0
    split = {model: amount * fit for model, amount in calls.items()}
    split[row["m"]] = split.get(row["m"], 0.0) + own - called * fit
    return split


def _round_shares(shares: dict[str, float], total: int) -> dict[str, int]:
    """Round *shares* to integers that add up to *total* (largest remainder).

    Args:
        shares: Non-negative fractional shares summing to *total*.
        total: The integer the rounded shares must add up to.

    Returns:
        The same keys with integer shares; ties go to the key that sorts
        first, so the result is deterministic.
    """
    rounded = {key: math.floor(value) for key, value in shares.items()}
    by_remainder = sorted(shares, key=lambda key: (rounded[key] - shares[key], key))
    for key in by_remainder[: max(total - sum(rounded.values()), 0)]:
        rounded[key] += 1
    return rounded


def _spend_by_day_and_model(own: _RowFilter = _EVERY_ROW) -> list[dict[str, object]]:
    """Aggregate cost, tokens and task count per local calendar day and model.

    Covers the same top-level tasks the History sidebar lists, on the
    daemon's local date each task started, over the whole history, so
    the sidebar's Spend subpanel can draw its daily heatmap and
    cost-by-model bars.  A top-level task's cost and tokens (which
    include its sub-agents') are split among the models its task tree
    ran on (see :func:`_split_tree_spend`), so sub-agents on another
    model are not filed under the top-level task's model while the
    per-day sums still equal the listed tasks' totals.  A sub-agent that
    ran on another machine has no row here: its ``remote_subtasks``
    record stands in for it (:func:`_spend_children`), read in the
    rows' snapshot (:func:`_spend_snapshot`).  ``tasks`` counts
    top-level tasks under the model they were started with.  An empty
    or NULL model is reported as ``"unknown"``.  The tasks that were
    moved to the archive of the history count as the others do
    (:func:`_from_archive`).  The live tasks and the archived ones are
    two reads: a chat archived or brought back between them would be
    in both or in neither, so they are taken again while a commit
    landed across them (:func:`_archive_state`), :data:`_SPEND_READS`
    times at most.  Thread-safe.

    Args:
        own: Only the spend of the tasks this filter keeps: those the
            asker started (``access.own_rows_sql``, over
            ``task_history.user``).  A sub-agent runs for its task's
            user, so a task's tree is counted whole or not at all.

    Returns:
        ``{"date": "YYYY-MM-DD", "model": str, "cost": float,
        "tokens": int, "tasks": int}`` dicts in ascending date order;
        a day's models in descending cost order.
    """
    reads_left = _SPEND_READS
    while True:
        state = _archive_state()
        sums = _spend_sums(own)
        archived_sums = _from_archive(_spend_sums, own) or {}
        reads_left -= 1
        if not reads_left or _archive_state() == state:
            break
    for key, archived in archived_sums.items():
        acc = sums.setdefault(key, [0.0, 0.0, 0])
        for i, amount in enumerate(archived):
            acc[i] += amount
    result: list[dict[str, object]] = [
        {
            "date": day,
            "model": model,
            "cost": acc[0],
            "tokens": int(acc[1]),
            "tasks": int(acc[2]),
        }
        for (day, model), acc in sums.items()
    ]
    result.sort(key=lambda r: (r["date"], -float(r["cost"]), r["model"]))  # type: ignore[arg-type]
    return result


_SPEND_READS = 3
"""How many times :func:`_spend_by_day_and_model` reads the live and the archived tasks at most."""

_SpendSums = dict[tuple[str, str], list[float]]
"""``[cost, tokens, tasks]`` of the top-level tasks of each ``(local day, model)``."""


def _spend_sums(own: _RowFilter) -> _SpendSums:
    """Sum the spend of the top-level tasks *own* keeps, per local day and model.

    Of the tasks the calling thread's connection shows: the live ones,
    or inside ``history_archive.archive_view()`` the archived ones.
    See :func:`_spend_by_day_and_model` for how a task's spend is split
    among the models of its tree.
    """
    rows, children = _spend_snapshot(
        f"SELECT {_SPEND_COLUMNS} FROM task_history WHERE 1 {own[0]}", tuple(own[1])
    )
    sums: _SpendSums = {}
    for root in rows:
        if root["p"] or not root["d"]:
            continue
        day = str(root["d"])
        costs = _split_tree_spend(root, children, "cost")
        tokens = _round_shares(
            _split_tree_spend(root, children, "tokens"),
            max(int(root["tokens"] or 0), 0),
        )
        for model in costs.keys() | tokens.keys() | {root["m"]}:
            acc = sums.setdefault((day, model), [0.0, 0.0, 0])
            acc[0] += costs.get(model, 0.0)
            acc[1] += tokens.get(model, 0)
        sums[(day, root["m"])][2] += 1
    return sums


_SPEND_COLUMNS = (
    "id, COALESCE(parent_task_id, '') AS p, "
    "date(timestamp, 'unixepoch', 'localtime') AS d, "
    "COALESCE(NULLIF(model, ''), 'unknown') AS m, "
    "COALESCE(cost, 0) AS cost, COALESCE(tokens, 0) AS tokens, "
    "COALESCE(steps, 0) AS steps, COALESCE(model_costs, '') AS mc"
)
"""The ``task_history`` columns :func:`_split_tree_spend` reads, as it names them."""


def _spend_rows(cursor: Iterable[sqlite3.Row]) -> list[dict[str, Any]]:
    """Return the :data:`_SPEND_COLUMNS` rows of *cursor* as dicts.

    A launch name such as "anthropic/claude-sonnet-4-6" is served (and
    its llm_call events named) as "claude-sonnet-4-6": both are filed
    alike.  ``cost``, ``tokens`` and ``steps`` are numbers whatever the
    columns hold: SQLite's dynamic typing lets a foreign tool store
    text there, which counts as 0, and the model is text: a BLOB is
    decoded (an empty one is ``"unknown"``, as empty text is).  One
    such row, a sub-agent's or a ``remote_subtasks`` record, raised out
    of the whole Spend report and of its parent's usage, which the
    daemon then never answered.
    """
    return [
        dict(
            row,
            m=_strip_provider_prefix(_safe_str(row["m"]) or "unknown"),
            cost=_safe_float(row["cost"]),
            tokens=_safe_int(row["tokens"]),
            steps=_safe_int(row["steps"]),
        )
        for row in cursor
    ]


def _spend_children(
    db: sqlite3.Connection, rows: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """Return the sub-agents of *rows* keyed by ``parent_task_id`` (in the snapshot of *rows*).

    The sub-agent rows among *rows*, plus one stand-in row per
    ``remote_subtasks`` record (a sub-agent run on another machine,
    whose spend the parent's total includes): its model, the spend the
    parent was charged for it, and the machine's split of that spend
    by model as its ``mc``.  A record whose task has a row among *rows*
    (one copied over from the machine) counts once: the row, unless the
    record has grown past it in cost or, at the same cost, in tokens
    (late spend the parent was charged after the copy, on a free model
    at times) or holds the machine's split of the same cost, when the
    record replaces it.  A stand-in holding that split is a leaf.
    """
    children: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if row["p"]:
            children.setdefault(row["p"], []).append(row)
    copies = {row["id"]: row for row in rows}
    remote = db.execute(
        "SELECT task_id AS id, parent_task_id AS p, '' AS d, "
        "COALESCE(NULLIF(model, ''), 'unknown') AS m, cost, tokens, steps, "
        "model_costs AS mc FROM remote_subtasks"
    )
    leaves: list[str] = []
    for row in _spend_rows(remote):
        copy = copies.get(row["id"])
        if copy is None:
            children.setdefault(row["p"], []).append(row)
        elif copy["p"] == row["p"] and (
            float(row["cost"]) > float(copy["cost"])
            or (
                float(row["cost"]) == float(copy["cost"])
                and (int(row["tokens"]) > int(copy["tokens"]) or row["mc"])
            )
        ):
            siblings = children[row["p"]]
            siblings[siblings.index(copy)] = row
        else:
            continue
        if row["mc"]:
            leaves.append(row["id"])
    # A stand-in with the machine's split is a leaf: the split covers its
    # whole tree there, local rows under it included (a mirrored copy's
    # descendants, or a sub-agent it dispatched back to this machine).
    for task_id in leaves:
        children.pop(task_id, None)
    return children


def _spend_snapshot(
    select: str, params: Sequence[object] = (),
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """Return the rows of *select* and their sub-agents (:func:`_spend_children`), one snapshot.

    Takes no ``_rw_lock`` (see the module docstring).  The rows and the
    ``remote_subtasks`` records must agree (a charge moves both in one
    write), so the two SELECTs read one snapshot: a deferred
    transaction, which holds whole writes only, those of other
    processes too.  Read apart, a charge committed in between was in
    the record and not in the parent's row, and came out of the
    parent's own model.  The transaction begins and ends inside this
    frame's ``try``, as :func:`_immediate_txn`'s does inside its
    generator, and not in a context manager: a stop landing in a
    ``with`` statement's own enter or exit would leave it open on the
    thread's connection.  Not to be called inside a transaction: SQLite
    refuses the ``BEGIN``.

    Args:
        select: A SELECT of :data:`_SPEND_COLUMNS` from ``task_history``.
        params: Its parameters.

    Returns:
        ``(rows, children)``.
    """
    db = _get_db()
    try:
        db.execute("BEGIN")
        rows = _spend_rows(db.execute(select, params))
        children = _spend_children(db, rows)
        db.execute("COMMIT")
    except BaseException:
        _roll_back_through_stops(db)
        raise
    return rows, children


def _task_usage(task_ids: list[str]) -> dict[str, dict[str, object]]:
    """Return the totals of each task of *task_ids* that has a row, with their split by model.

    What a machine answers a daemon that ran these tasks as sub-agents
    there (``getTaskUsage``): each task's ``cost``, ``tokens`` and
    ``steps`` as its row holds them now (late charges included), and
    ``models``, ``{model: [cost, tokens]}`` of that spend split over the
    task's tree (:func:`_split_tree_spend`).  The rows and the records
    are one snapshot, read without ``_rw_lock`` (:func:`_spend_snapshot`):
    not to be called inside a transaction.
    """
    if not task_ids:
        return {}
    marks = ",".join("?" * len(task_ids))
    rows, children = _spend_snapshot(
        "WITH RECURSIVE tree(id) AS ("
        f"SELECT id FROM task_history WHERE id IN ({marks}) "
        "UNION SELECT t.id FROM task_history t JOIN tree ON t.parent_task_id = tree.id"
        f") SELECT {_SPEND_COLUMNS} FROM task_history WHERE id IN tree",
        task_ids,
    )
    usage: dict[str, dict[str, object]] = {}
    for row in rows:
        if row["id"] not in task_ids:
            continue
        costs = _split_tree_spend(row, children, "cost")
        tokens = _split_tree_spend(row, children, "tokens")
        usage[row["id"]] = {
            "cost": float(row["cost"]), "tokens": int(row["tokens"]), "steps": int(row["steps"]),
            "models": {
                model: [costs.get(model, 0.0), tokens.get(model, 0.0)]
                for model in costs.keys() | tokens.keys()
            },
        }
    return usage


def _record_remote_subtask(
    task_id: str, parent_task_id: str, machine: str, model: str,
    cost: float, tokens: int, steps: int,
) -> None:
    """Record that *parent_task_id* folded the spend of *task_id*, a sub-agent on *machine*.

    Called when ``run_agent(machine=...)`` returns and the sub-agent's
    totals are folded into its local parent.  The record is the parent's
    side of the account: the Spend panel files the spend under the
    sub-agent's *model* (:func:`_spend_children`) instead of the
    parent's, and a later charge to the sub-agent's row on the machine
    (an ``/ask`` answer or task update finishing after it) reaches the
    parent as the growth of the machine's totals over the recorded ones
    (:func:`_charge_remote_subtask`).  A task already recorded keeps
    its record.
    """
    db = _get_db()
    with _rw_lock.write_lock():
        db.execute(
            "INSERT OR IGNORE INTO remote_subtasks (task_id, parent_task_id, machine, "
            "model, cost, tokens, steps, timestamp) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (task_id, parent_task_id, machine, model, max(cost, 0.0), max(tokens, 0),
             max(steps, 0), time.time()),
        )


def _remote_subtask_ids(machine: str, since: float) -> list[str]:
    """Return the sub-agents run on *machine* since *since* whose parent still has a row."""
    db = _get_db()
    with _rw_lock.read_lock():
        rows = db.execute(
            "SELECT r.task_id FROM remote_subtasks r JOIN task_history t "
            "ON t.id = r.parent_task_id WHERE r.machine = ? AND r.timestamp >= ? "
            "ORDER BY r.timestamp DESC",
            (machine, since),
        ).fetchall()
    return [str(row[0]) for row in rows]


def _charge_remote_subtask(
    task_id: str, cost: float, tokens: int, steps: int, models: object,
) -> tuple[str, float, int, int, list[tuple[str, int, float, int]], str, int] | None:
    """Move *task_id*'s record up to the machine's current totals and charge its parent the growth.

    The machine reported *cost*, *tokens* and *steps* as the sub-agent's
    row holds them now, cumulative, and *models* as their split by model
    (stored when it is a dict).  The growth over the recorded totals is
    what its local parent has not been charged yet: it is added to the
    parent's row and its finished ancestors' the way a side channel's
    late spend is (:func:`_add_late_task_usage`), in the transaction
    that moves the record up to the reported totals, so a report seen
    twice, or one equal to the folded amount, charges nothing, a daemon
    killed between the record and the charge charges nothing twice or
    not at all, and a charge that fails leaves the record where it was,
    so a later report owes the growth again.  A report below the record
    (spend the fold counted before the machine's row did) lowers
    nothing.

    The growth the chain's first unfinished row owes is written to
    ``remote_charges`` in the same transaction: the caller banks it on
    that row's live agent afterwards (marking it so first,
    :func:`_mark_remote_charge_banked`), but the record's advance is
    durable before the bank, and a daemon that dies in between would
    otherwise have acknowledged growth nobody was charged.  The row's
    final save or orphan recovery settles the charge into the row's
    totals (:func:`_settle_remote_charges`), and the charge stays with
    the row, as does the share added to each finished row
    (:func:`_add_late_usage_locked`), so that any later absolute
    snapshot of a row's ledger settles them again rather than
    overwriting them.

    Returns:
        ``(parent_task_id, cost, tokens, steps, updated, running,
        charge)``: the growth charged, with the finished rows it was
        added to and the first unfinished row of the chain as
        :func:`_add_late_task_usage` returns them (the caller banks the
        growth on that row's live agent), and the ``remote_charges`` id
        of the growth that row owes (``0`` when every row is finished);
        or ``None`` for a task not recorded, and for one whose growth is
        kept for its parent's row, which is sealed away
        (:func:`_add_late_usage`).
    """
    db = _get_db()
    with _rw_lock.read_lock():
        row = db.execute(
            "SELECT parent_task_id FROM remote_subtasks WHERE task_id = ?", (task_id,),
        ).fetchone()
    if row is None:
        return None
    _flush_chat_events(str(row["parent_task_id"]))
    with _rw_lock.write_lock(), _immediate_txn(db):
        row = db.execute(
            "SELECT parent_task_id, cost, tokens, steps, model_costs FROM remote_subtasks "
            "WHERE task_id = ?",
            (task_id,),
        ).fetchone()
        if row is None:
            return None
        # The split follows only a report not below the record in cost, tokens
        # or steps (SET reads the old values): an older report keeps the newer
        # split with its totals.  Cost alone does not order the reports of a
        # free model, whose spend moves the tokens and the steps only.
        db.execute(
            "UPDATE remote_subtasks SET cost = MAX(cost, ?), tokens = MAX(tokens, ?), "
            "steps = MAX(steps, ?), model_costs = CASE WHEN ? >= cost AND ? >= tokens "
            "AND ? >= steps THEN ? ELSE model_costs END WHERE task_id = ?",
            (cost, tokens, steps, cost, tokens, steps,
             json.dumps(models) if isinstance(models, dict) else row["model_costs"], task_id),
        )
        parent_id = str(row["parent_task_id"])
        cost = max(cost - _safe_float(row["cost"]), 0.0)
        tokens = max(tokens - _safe_int(row["tokens"]), 0)
        steps = max(steps - _safe_int(row["steps"]), 0)
        updated: list[tuple[str, int, float, int]] = []
        running = ""
        charge = 0
        if cost > 0 or tokens > 0 or steps > 0:
            updated, running, kept = _add_late_usage_locked(db, parent_id, tokens, cost, steps)
            if kept:
                return None  # with the record moved up: the growth is charged
            if running:
                cursor = db.execute(
                    "INSERT INTO remote_charges (task_id, parent_task_id, cost, tokens, steps) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (task_id, running, cost, tokens, steps),
                )
                charge = int(cursor.lastrowid or 0)
    return parent_id, cost, tokens, steps, updated, running, charge


def _write_admission() -> Generator[None, tuple[str, tuple[Any, ...]]]:
    """Take ``_rw_lock``'s write side and a transaction now; write the statement sent later.

    For a write whose commit must be one step with what follows it for
    an injected Stop (``sorcar_agent._bank_remote_charge``): the first
    ``next`` does all the waiting, for the lock and for ``BEGIN
    IMMEDIATE``, ahead of the caller's hold, so a Stop lands there as
    in any other write: in the wait for the lock, and in the wait for
    another process's transaction (up to ``_BUSY_TIMEOUT_MS``), between
    two of the slices SQLite makes it in.
    ``send((sql, parameters))`` then executes the statement, commits
    and releases; ``close()`` before it rolls back and releases.  The
    caller keeps it in a ``closing`` block: left suspended in a frame
    that a Stop's traceback retains, it would keep the lock.

    Yields:
        ``None`` twice: with the lock and the transaction held, then
        with the statement sent there committed and both released.
    """
    db = _get_db()
    with _rw_lock.write_lock(), _immediate_txn(db):
        sql, parameters = yield
        db.execute(sql, parameters)
    yield


def _mark_remote_charge_banked(
    charge: int, cost: float, tokens: int, steps: int,
    admission: Generator[None, tuple[str, tuple[Any, ...]]] | None = None,
) -> None:
    """Mark ``remote_charges`` row *charge* banked on its row's live agent, before the bank.

    Committed before the ledger record is appended, so a process that
    dies anywhere around the bank leaves either a mark with no bank
    (the row's usage events persisted meanwhile hold the ledger before
    the charge) or a bank with its mark: never a bank nobody can tell
    from an unbanked charge.  *cost*, *tokens* and *steps* are the
    ledger totals the charge is banked over, read under the publish
    lock with the mark and the bank (``task_update._bank_remote_charge``),
    so a persisted usage event of the row holds the charge exactly when
    its offsets reach them plus the charge
    (:func:`_charges_held_by_usage_event`).  Not so after a Stop that
    cut the bank behind its mark in a process that lives on: its later
    events reach those offsets by other spend, and only the final
    save's bank of the marked charge (:func:`_pending_remote_charges`)
    puts it on the ledger; a kill before that save loses it once.

    Args:
        charge: The ``remote_charges`` id :func:`_charge_remote_subtask`
            returned.
        cost: The row's ledger USD before the bank.
        tokens: The row's ledger tokens before the bank.
        steps: The row's ledger steps before the bank.
        admission: The :func:`_write_admission` the mark is written in,
            its waiting over (the bank's, taken ahead of its hold);
            ``None`` for one of the mark's own.
    """
    with closing(admission or _write_admission()) as held:
        if admission is None:
            next(held)
        held.send((
            "UPDATE remote_charges SET banked = 1, banked_cost = ?, banked_tokens = ?, "
            "banked_steps = ? WHERE id = ?",
            (float(cost), int(tokens), int(steps), int(charge)),
        ))


def _pending_remote_charges(task_id: str) -> list[tuple[int, float, int, int, bool]]:
    """Return the remote charges owed to the unfinished row *task_id* that its totals do not hold.

    A charge recorded while the row ran with no live agent to bank it
    on (a bridge-owned run already unregistered before its final save,
    a run in a process other than the daemon's) is neither banked nor
    settled.  The run's final save banks these on its ledger before its
    snapshot (``ChatSorcarAgent._save_final_usage``), so the totals its
    caller folds hold them too, not only the row.  The charges already
    marked banked are returned as well: the ledger counts a charge's
    key once, so re-banking one the live agent took adds nothing, and
    one whose mark committed before a Stop cut its bank is banked by
    the retried save.

    Args:
        task_id: The row the charges are owed to.

    Returns:
        ``(id, cost, tokens, steps, marked)`` of each such charge,
        oldest first; *marked* is whether it is marked banked.
    """
    db = _get_db()
    with _rw_lock.read_lock():
        rows = db.execute(
            "SELECT id, cost, tokens, steps, banked FROM remote_charges "
            "WHERE parent_task_id = ? AND settled = 0 ORDER BY id",
            (task_id,),
        ).fetchall()
    return [
        (
            int(r["id"]), _safe_float(r["cost"]), _safe_int(r["tokens"]),
            _safe_int(r["steps"]), bool(r["banked"]),
        )
        for r in rows
    ]


def _settle_remote_charges(db: sqlite3.Connection, task_id: str) -> None:
    """Add to the finished row *task_id* the remote charges its totals do not hold yet.

    Inside the transaction that finalizes the row (its final save, a
    replay refresh, its orphan recovery).  ``settled`` says which
    charges the row's totals hold: a writer of absolute totals (a
    snapshot of the row's ledger, :func:`_save_task_extra_locked`)
    resets the flags to the banked charges, which its totals hold,
    then this adds the others and marks them settled.  A finalization
    that rewrites no totals (a refresh, a save without them, an orphan
    recovery, which only raises them: :func:`_recover_usage`) adds
    nothing twice, and the charges stay with the row
    (:func:`_delete_task_rows` drops them with it) so the next absolute
    snapshot settles them again instead of losing them.

    Args:
        db: The connection holding the write transaction.
        task_id: The finished row's id.
    """
    charges = db.execute(
        "SELECT id, cost, tokens, steps FROM remote_charges "
        "WHERE parent_task_id = ? AND settled = 0 ORDER BY id",
        (task_id,),
    ).fetchall()
    for charge in charges:
        _add_usage_locked(
            db, task_id, _safe_int(charge["tokens"]), _safe_float(charge["cost"]),
            _safe_int(charge["steps"]),
        )
        db.execute("UPDATE remote_charges SET settled = 1 WHERE id = ?", (charge["id"],))


def user_tasks_since(
    since: float, own: _RowFilter = _EVERY_ROW, *, results: bool = True,
) -> list[dict[str, object]]:
    """List the tasks the user started on or after *since* (epoch seconds).

    Only top-level tasks the user asked for: sub-agent rows
    (``parent_task_id`` set) and side-channel rows (``/ask``) are left
    out.  Rows carry the ``sea`` the task ran under so a caller can drop
    automations (cron runs, the recommendations agent itself); there is
    no row limit, so such a caller never loses a user task to a burst
    of automation rows.  Thread-safe.

    Args:
        since: Epoch seconds; rows with ``timestamp >= since`` qualify.
        own: Only the tasks this filter keeps: those the asker started
            (``access.own_rows_sql``, over ``task_history.user``).
        results: Whether to read the result texts.  A caller that only
            needs the tasks and their state (the sidebar's poll) passes
            ``False`` and gets ``""`` for every ``result``.

    Returns:
        ``{"task", "workDir", "timestamp", "model", "sea", "success",
        "running", "result"}`` dicts, newest first.  ``success`` is
        ``None`` for a task without a verdict: one the user stopped, one
        that crashed, or one still ``running``.  A task is running, as
        the orphan sweep judges it (:func:`_recover_orphaned_tasks`),
        while its row holds the placeholder result of its creation and
        the process that created it is alive.
    """
    db = _get_db()
    result_sql = "result" if results else "''"
    with _rw_lock.read_lock():
        rows = db.execute(
            f"SELECT task, work_dir, timestamp, model, sea, success, {result_sql} AS result, "
            "owner, result = ? AS pending "
            f"FROM task_history WHERE timestamp >= ? AND {NOT_SUBAGENT} "
            f"AND is_side_channel = 0 {own[0]}ORDER BY timestamp DESC",
            ("Agent Failed Abruptly", float(since), *own[1]),
        ).fetchall()
    # The liveness probe touches the filesystem: one per owner, with no lock held.
    pending_owners = {_safe_str(row["owner"]) for row in rows if row["pending"]}
    alive = {owner for owner in pending_owners if _owner_is_alive(owner)}
    return [
        {
            "task": _safe_str(row["task"]),
            "workDir": _safe_str(row["work_dir"]),
            "timestamp": _safe_float(row["timestamp"], 0.0),
            "model": _safe_str(row["model"]),
            "sea": _safe_str(row["sea"]),
            "success": None if row["success"] is None else bool(row["success"]),
            "running": bool(row["pending"]) and _safe_str(row["owner"]) in alive,
            "result": _safe_str(row["result"]),
        }
        for row in rows
    ]


def reported_user_tasks(
    since: float, min_result_chars: int, own: _RowFilter = _EVERY_ROW,
) -> list[dict[str, object]]:
    """List the tasks of the user's own that ended in a report, on or after *since*.

    What the memory self-quiz reads: top-level tasks (no sub-agent, no
    ``/ask``) that ran no SEA and no cron job and succeeded with a result
    of at least *min_result_chars* characters, on this machine: a row a
    history sync copied in belongs to the machine it ran on, where its
    work dir exists.  Thread-safe.

    Args:
        since: Epoch seconds; rows with ``timestamp >= since`` qualify.
        min_result_chars: The shortest ``result`` that counts as a report.
        own: Only the tasks this filter keeps: those the asker started
            (``access.caller_rows_sql``).

    Returns:
        The rows with every typed column (``id``, ``task``, ``result``,
        ``work_dir``, ``timestamp``, ...), newest first.
    """
    db = _get_db()
    with _rw_lock.read_lock():
        rows = db.execute(
            _HISTORY_SELECT
            + f"WHERE timestamp >= ? AND {NOT_SUBAGENT} AND is_side_channel = 0 "
            "AND is_cron = 0 AND (sea IS NULL OR sea = '') AND success = 1 "
            "AND COALESCE(machine, '') = '' "
            f"AND length(result) >= ? {own[0]}ORDER BY timestamp DESC, rowid DESC",
            (float(since), int(min_result_chars), *own[1]),
        ).fetchall()
    return [_history_row_to_dict(row) for row in rows]


def task_tree_ids(task_id: str, own: _RowFilter = _EVERY_ROW) -> list[str]:
    """Return the id of task *task_id* and of every sub-task below it.

    The ids a memory page's ``task`` frontmatter can hold when the task,
    or a sub-agent it dispatched, wrote the page.  Thread-safe.

    Args:
        task_id: The ``task_history`` id of the task at the top.
        own: Only the tasks this filter keeps: those the asker started
            (``access.caller_rows_sql``).  A task it leaves out is not
            in the tree, nor is anything below it: the tree of a task
            that is not the asker's is empty.

    Returns:
        The ids; none when *task_id* names no task *own* keeps.
    """
    db = _get_db()
    with _rw_lock.read_lock():
        rows = db.execute(
            "WITH RECURSIVE tree(id) AS ("
            f"SELECT id FROM task_history WHERE id = ? {own[0]}UNION "
            "SELECT t.id FROM task_history t JOIN tree ON t.parent_task_id = tree.id "
            f"WHERE 1 {own[0]}) SELECT id FROM tree",
            (task_id, *own[1], *own[1]),
        ).fetchall()
    return [_safe_str(row["id"]) for row in rows]


def tasks_matching(
    id_prefix: str = "", sea: str = "", limit: int = 20, own: _RowFilter = _EVERY_ROW,
) -> list[dict[str, object]]:
    """List the newest tasks whose id starts with *id_prefix* and that ran the SEA *sea*.

    An empty filter matches every task, sub-agents included.  A task
    that is named by its id and lies in the archive of the history
    comes back with its chat first, as wherever a task is named
    (:func:`_bring_back`).  Thread-safe.

    Args:
        id_prefix: The leading characters of the ``task_history`` id.
        sea: The row's ``sea`` column, the stem of the SEA file (``write_paper_sea``).
        limit: The most rows to return.
        own: Only the tasks this filter keeps: those the asker started
            (``access.caller_rows_sql``).

    Returns:
        The rows with every typed column (``id``, ``task``, ``result``,
        ``timestamp``, ``success``, ``steps``, ...), newest first.
    """
    rows = _newest_matching(id_prefix, sea, limit, own)
    if id_prefix and not rows:
        from kiss.agents.sorcar import history_archive

        archived: list[dict[str, object]] = []
        try:
            with history_archive.archive_view() as view:
                if view is not None:
                    archived = _newest_matching(id_prefix, sea, limit, own)
        except sqlite3.Error:
            logger.warning("the archive of the history could not be read", exc_info=True)
        for row in archived:
            _bring_back(task_id=str(row["id"]))
        if archived:
            rows = _newest_matching(id_prefix, sea, limit, own)
    return rows


def _newest_matching(
    id_prefix: str, sea: str, limit: int, own: _RowFilter
) -> list[dict[str, object]]:
    """Return :func:`tasks_matching` of the tasks the calling thread's connection shows."""
    db = _get_db()
    with _rw_lock.read_lock():
        rows = db.execute(
            _HISTORY_SELECT
            + f"WHERE substr(id, 1, ?) = ? AND (? = '' OR sea = ?) {own[0]}"
            "ORDER BY timestamp DESC, rowid DESC LIMIT ?",
            (len(id_prefix), id_prefix, sea, sea, *own[1], int(limit)),
        ).fetchall()
    return [_history_row_to_dict(row) for row in rows]


# Collapse the union to one row per distinct text, most recent first.
_INPUT_TEXTS_RECENT_TAIL = (
    "GROUP BY task ORDER BY MAX(timestamp) DESC, MAX(rid) DESC LIMIT ?"
)


def _input_texts_sql(
    columns: str, task_where: str, steer_where: str, tail: str, own: _RowFilter,
) -> str:
    """Build the query over every text one user typed into the composer.

    Unions the listable ``task_history`` rows with the ``steer_inputs``
    table (both exposed as ``task, timestamp, rid``) so the callers
    only differ in their filters and in what they do with the rows.
    Both tables record who typed a text in a ``user`` column, so one
    filter keeps the asker's rows of each.

    Args:
        columns: Column list of the outer ``SELECT``.
        task_where: ``WHERE`` predicate on the ``task_history`` side.
        steer_where: ``WHERE`` predicate on the ``steer_inputs`` side.
        tail: Clauses appended after the union (``GROUP BY`` ...).
        own: The filter that keeps the asker's rows, applied to both
            sides: its parameters follow those of each side's predicate.
    """
    tasks = f"{_INPUT_TEXTS_SELECT}WHERE {task_where} {own[0]}"
    steer = (
        "SELECT text AS task, timestamp, 0 AS rid FROM steer_inputs "
        f"WHERE {steer_where} {own[0]}"
    )
    return f"SELECT {columns} FROM ({tasks} UNION ALL {steer}) {tail}"


def _prefix_match_tasks(query: str, limit: int = 8, own: _RowFilter = _EVERY_ROW) -> list[str]:
    """Find recent unique tasks starting with *query* (case-sensitive).

    The SQL ``GLOB`` filter does case-sensitive prefix matching, and the
    ``GROUP BY task`` tail collapses identical task strings to one row
    ordered by their latest use, so the dropdown menu never shows the
    same suggestion twice.

    Args:
        query: The prefix string to match against task text.
        limit: Maximum number of distinct matches to return.
        own: Only the texts this filter keeps: those the asker typed
            (``access.own_rows_sql``).

    Returns:
        Up to *limit* full task strings, most recent first.  Empty when
        *query* is empty or no task matches.
    """
    if not query or limit <= 0:
        return []
    db = _get_db()
    with _rw_lock.read_lock():
        escaped = query.replace("[", "[[]").replace("*", "[*]").replace("?", "[?]")
        pattern = escaped + "*"
        match = (pattern, len(query), *own[1])
        rows = db.execute(
            _input_texts_sql(
                "task",
                f"CAST(task AS TEXT) GLOB ? AND LENGTH(task) > ? AND {NOT_SUBAGENT}",
                "text GLOB ? AND LENGTH(text) > ?",
                _INPUT_TEXTS_RECENT_TAIL,
                own,
            ),
            (*match, *match, limit),
        ).fetchall()
    return [_safe_str(row["task"]) for row in rows]


def _load_input_texts(
    limit: int = _MAX_INPUT_HISTORY, since: float = 0.0, own: _RowFilter = _EVERY_ROW,
) -> list[tuple[str, float]]:
    """Return ``(text, time of its most recent use)`` pairs of the composer history.

    The most recent distinct texts the user typed into the composer,
    most recent first: the listable ``task_history`` rows (sub-agent
    rows excluded) combined with the ``steer_inputs`` table, a text's
    position being that of its most recent use in either table.  Feeds
    the composer's ArrowUp history (the server's ``inputHistory``
    reply).  Thread-safe.

    With a positive *since* only the texts used after that time are
    returned: a page that holds the whole list refreshes it with the
    one or two texts a task start or finish added, not the whole list
    again (half a megabyte on a slow network, at every task event).

    Texts longer than :data:`INPUT_HISTORY_TEXT_CHARS` are left out.

    The texts go through :func:`_safe_str`, as every other JSON-bound
    column read does: a BLOB in the TEXT ``task`` column (a hand-edited
    or third-party database) made ``json.dumps`` of the
    ``inputHistory`` reply raise, so the composer's history request
    was never answered.  The readers that filter on the text
    (:func:`_prefix_match_tasks`, :func:`_load_slash_command_usage`)
    match ``CAST(task AS TEXT)``: whether ``GLOB`` matches a BLOB at all
    depends on how SQLite was built (``LIKE_DOESNT_MATCH_BLOBS``).

    Args:
        limit: Maximum number of pairs returned (the most recent ones);
            defaults to :data:`_MAX_INPUT_HISTORY`.
        since: A time (seconds, as the rows' ``timestamp``) a reply
            reported as its newest use; ``0`` for every text.
        own: Only the texts this filter keeps: those the asker typed
            (``access.own_rows_sql``).
    """
    task_where = f"{NOT_SUBAGENT} AND LENGTH(task) <= ?"
    steer_where = "LENGTH(text) <= ?"
    bounds: tuple[object, ...] = (INPUT_HISTORY_TEXT_CHARS,)
    if since > 0:
        task_where += " AND timestamp > ?"
        steer_where += " AND timestamp > ?"
        bounds = (INPUT_HISTORY_TEXT_CHARS, float(since))
    bounds = (*bounds, *own[1])
    db = _get_db()
    with _rw_lock.read_lock():
        rows = db.execute(
            _input_texts_sql(
                "task, MAX(timestamp) AS used", task_where, steer_where,
                _INPUT_TEXTS_RECENT_TAIL, own,
            ),
            (*bounds, *bounds, int(limit)),
        ).fetchall()
    return [(_safe_str(row["task"]), _safe_float(row["used"], 0.0)) for row in rows]


# The ``/name`` head of a slash-command prompt: the same characters
# ``sea_commands._split_slash_command`` accepts, followed by whitespace
# or the end of the prompt (``/xxxfoo`` is not a command).
_SLASH_COMMAND_HEAD_RE = re.compile(r"/([A-Za-z0-9_-]+)(?:\s|$)")


def _load_slash_command_usage(own: _RowFilter = _EVERY_ROW) -> dict[str, tuple[int, float]]:
    """Return how often and how recently each slash command was run.

    Reads the texts the user typed that are a ``/name ...`` slash
    command and aggregates them by command name: the listable
    ``task_history`` rows (sub-agent rows excluded; a slash run keeps
    the raw ``/xxx text`` as its task text) and the ``steer_inputs``
    rows (a ``/ask`` typed into a running chat lands only there; that
    table holds one row per distinct text, so repeating the very same
    message counts once).  Feeds the ordering of the composer's ``/``
    command popup.  Thread-safe.

    Args:
        own: Only the runs this filter keeps: those the asker typed
            (``access.own_rows_sql``).

    Returns:
        ``{command_name: (run_count, last_run_timestamp)}``.  A run
        whose ``timestamp`` is no finite number (text, a BLOB or an
        infinity a foreign tool stored) counts with time 0, as in
        :func:`_load_input_texts`.
    """
    db = _get_db()
    with _rw_lock.read_lock():
        rows = db.execute(
            _input_texts_sql(
                "task, timestamp",
                f"CAST(task AS TEXT) GLOB '/*' AND {NOT_SUBAGENT}",
                "text GLOB '/*'",
                "",
                own,
            ),
            (*own[1], *own[1]),
        ).fetchall()
    usage: dict[str, tuple[int, float]] = {}
    for row in rows:
        m = _SLASH_COMMAND_HEAD_RE.match(_safe_str(row["task"]))
        if m is None:
            continue
        count, last = usage.get(m.group(1), (0, 0.0))
        usage[m.group(1)] = (count + 1, max(last, _safe_float(row["timestamp"], 0.0)))
    return usage


def _record_steer_input(text: str, user: str = "") -> None:
    """Remember *text* typed into the composer where no local task row will hold it.

    That is a message typed into a running task (an ``appendUserMessage``,
    a ``/ask`` line, a ``run`` sent to a busy tab; see
    ``_echo_injected_prompt``) and any prompt or message typed into a tab
    bound to a remote machine, whose task row and steer echo are the
    machine's (``RemoteTabs.route``).  Without the row the composer
    history (ArrowUp, ghost completions, ``/`` popup order) built by
    :func:`_load_input_texts` would never offer the text again.

    Upserts the ``steer_inputs`` row so a repeated message only
    refreshes its ``timestamp`` and whose it is: a text is offered
    again to the one who typed it last, and to nobody else (the table
    holds a text once).  The table is capped at
    :data:`_MAX_STEER_INPUTS` rows: inserting a new text beyond the cap
    first evicts the oldest row, inside the same ``BEGIN IMMEDIATE``
    transaction (two processes could otherwise both see "under the
    cap" and both insert).

    Args:
        text: The message as typed.  Blank strings are ignored.
        user: Who typed it, as ``task_history.user`` records a task's
            sender: a guest's address, ``""`` or the owner's address
            for the owner of the machine.
    """
    if not text.strip():
        return
    _capped_upsert(
        "steer_inputs", "text", text, _MAX_STEER_INPUTS, "timestamp ASC",
        "INSERT INTO steer_inputs (text, user, timestamp) VALUES (?, ?, ?) "
        "ON CONFLICT(text) DO UPDATE SET timestamp = ?, user = excluded.user",
        (text, user),
    )


def _capped_upsert(
    table: str, key_col: str, key: str, cap: int, evict_order: str,
    upsert_sql: str, params: tuple[object, ...],
) -> None:
    """Run *upsert_sql* against the capped *table* in one write transaction.

    Evicts rows first when *key* is new and the table is at *cap* (see
    :func:`_evict_for_new_key`), inside the same ``BEGIN IMMEDIATE``
    transaction as the upsert.  The row's time is taken inside that
    transaction too: a writer stamped before it waited for the write
    lock would commit with a time older than a row that committed
    meanwhile, and a reader that refreshes with that row's time as its
    watermark (``_load_input_texts(since=...)``) would never see it.

    Args:
        table: Table name (a literal from this module).
        key_col: The table's unique text column.
        key: The value about to be upserted.
        cap: Maximum number of rows the table may hold.
        evict_order: ``ORDER BY`` clause selecting the rows to evict first.
        upsert_sql: The ``INSERT ... ON CONFLICT`` statement; its last
            two placeholders take the current time (insert, then update).
        params: Its bound parameters before those two.
    """
    db = _get_db()
    with _rw_lock.write_lock(), _immediate_txn(db):
        _evict_for_new_key(db, table, key_col, key, cap, evict_order)
        now = time.time()
        db.execute(upsert_sql, (*params, now, now))


def _evict_for_new_key(
    db: sqlite3.Connection, table: str, key_col: str, key: str, cap: int, evict_order: str,
) -> None:
    """Make room in a capped table for an upsert of *key*.

    No-op when *key* already has a row (the upsert only refreshes it)
    or the table is under *cap*; otherwise deletes the first rows in
    *evict_order* until the insert will leave exactly *cap* rows — a
    table an older daemon let grow past the cap shrinks back to it
    too.  Runs inside the caller's ``BEGIN IMMEDIATE`` transaction: as
    separate autocommit statements, two PROCESSES could both observe
    "cap not reached" and both insert, pushing the table permanently
    over the cap.

    Args:
        db: The connection holding the write transaction.
        table: Table name (a literal from this module).
        key_col: The table's unique text column.
        key: The value about to be upserted.
        cap: Maximum number of rows the table may hold.
        evict_order: ``ORDER BY`` clause selecting the rows to evict first.
    """
    existing = db.execute(
        f"SELECT 1 FROM {table} WHERE {key_col} = ?", (key,),
    ).fetchone()
    if existing is not None:
        return
    row = db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()
    _race_delay()
    if row[0] >= cap:
        db.execute(
            f"DELETE FROM {table} WHERE {key_col} IN "
            f"(SELECT {key_col} FROM {table} ORDER BY {evict_order} LIMIT ?)",
            (row[0] - cap + 1,),
        )


def _resolve_task_id(
    db: sqlite3.Connection,
    task_id: str | None,
) -> str | None:
    """Return *task_id* when it names an existing ``task_history`` row.

    Args:
        db: Active database connection.
        task_id: Row id to check.

    Returns:
        The row id, or ``None`` when *task_id* is not a history id or
        names no row.
    """
    if not is_task_history_id(task_id):
        return None
    row = db.execute(
        "SELECT id FROM task_history WHERE id = ?", (task_id,)
    ).fetchone()
    return str(row["id"]) if row is not None else None


def _log_orphaned_task_forensics(
    db: sqlite3.Connection,
    rowids: list[int],
) -> None:
    """Log diagnostic info for each row still carrying the orphan sentinel.

    Called by :func:`_recover_orphaned_tasks` (under the write lock)
    before it rewrites the sentinel rows, so the startup log captures
    exactly which tasks were interrupted and their last recorded
    state.  This is the primary forensic evidence when a kill
    (SIGKILL / OOM) prevents the normal
    ``_save_task_result`` → ``_append_chat_event`` finally block from
    running.  Where the installation has several users, the private
    package says what the log gets of a row's prompt
    (``history_vault.log_text``): of a guest's, only how long it is.

    Args:
        db: Active database connection.
        rowids: The ``rowid``s about to be rewritten.  Empty is a
            no-op.
    """
    if not rowids:
        return
    placeholders = ",".join(["?"] * len(rowids))
    diag_rows = db.execute(
        "SELECT id, task, chat_id, model, start_ts, steps, cost, user "
        f"FROM task_history WHERE rowid IN ({placeholders})",
        list(rowids),
    ).fetchall()
    vault = singularity.module("multiuser.history_vault")
    for row in diag_rows:
        task_id_val = row["id"]
        last_events = db.execute(
            "SELECT seq, event_json, timestamp FROM events "
            "WHERE task_id = ? ORDER BY seq DESC LIMIT 3",
            (task_id_val,),
        ).fetchall()
        last_event_summaries = []
        for ev in last_events:
            try:
                ev_data = json.loads(ev["event_json"])
                ev_type = ev_data.get("type", "unknown")
                ev_ts = _safe_float(ev["timestamp"], 0.0)
            except Exception:
                ev_type = "parse_error"
                ev_ts = 0
            last_event_summaries.append(
                f"seq={ev['seq']} type={ev_type} ts={ev_ts:.1f}"
            )
        model_name = row["model"] or "unknown"
        start_ts = row["start_ts"] or 0
        steps = row["steps"] if row["steps"] is not None else "?"
        cost = row["cost"] if row["cost"] is not None else "?"
        task_preview = (row["task"] or "")[:120]
        if vault is not None:
            task_preview = vault.log_text(row["user"] or "", row["task"] or "", 120)
        logger.warning(
            "Orphaned task recovered: id=%s chat_id=%s model=%s "
            "startTs=%s steps=%s cost=%s task=%r last_events=[%s]",
            task_id_val,
            row["chat_id"] or "",
            model_name,
            start_ts,
            steps,
            cost,
            task_preview,
            "; ".join(last_event_summaries),
        )


_KILLED_RESULT = "Task terminated unexpectedly (process killed)"
"""The result :func:`_recover_orphaned_tasks` gives a task its process was killed under."""

_USAGE_STEPS_RE = re.compile(r"Steps:\s*(\d+)")
_USAGE_TOKENS_RE = re.compile(r"Total tokens:\s*([\d,]+)")
_USAGE_COST_RE = re.compile(r"Budget:\s*\$([0-9][\d,]*\.?\d*)")


def _recovered_progress_from_events(
    db: sqlite3.Connection, task_id: str, finished_ts: float,
) -> tuple[int, int, float]:
    """Return the most ``(steps, tokens, cost)`` the events of swept row *task_id* show it holds.

    When the owning process dies before the task runner's cleanup can
    call ``_save_task_extra``, the ``steps``/``tokens``/``cost``
    columns keep their creation-time zeros and the history UI shows
    "0 steps, 0 tok" for a task that may have run for hours.  The
    surviving ``events`` rows record how far the task actually got:
    each ``usage_info`` event it wrote is a publication of its ledger,
    the task's totals at that moment.  The row holds those totals plus
    the remote charges they do not hold
    (:func:`_charges_held_by_usage_event`).  The ledger never
    decreases, so that sum is largest for the last publication, in
    every column: the per-column maximum over all of them is returned.
    Neither the order the events reached the database in (a deferred
    journal lands behind newer rows) nor how many are in yet decides
    which one counts.

    Read as publications: the per-task counter events emitted once per
    agent step (text ``"Steps: 175/10000, ... Total tokens: 33,641,687,
    Budget: $56.4682/$1000.00"``; their structured
    ``total_steps``/``total_tokens``/``cost`` fields, task totals across
    continuation sessions, win over the session-relative text), the
    run's closing event (text ``Steps: N,``) and the events with no
    text below.  Not read: the live-usage monitor's ``usage_info``
    events, whose text has no ``Steps:`` and whose structured fields
    are CROSS-TASK aggregates ("incl. parallel sub-agents") that would
    overstate the task.

    Args:
        db: Active database connection (caller holds the write lock).
        task_id: The swept row whose events should be inspected.
        finished_ts: When the row became finished, epoch seconds (its
            ``swept_tasks.finished_ts``).

    Returns:
        ``(steps, tokens, cost)``, zeros where no event tells.  Values
        are parsed defensively: a malformed or foreign-format
        ``usage_info`` event contributes nothing and never raises, and a
        count SQLite cannot store reads as zero (raising would fail the
        row's refresh, and the replay of its journal, for good).
    """
    charges = db.execute(
        "SELECT id, steps, tokens, cost, banked, banked_steps, banked_tokens, banked_cost "
        "FROM remote_charges WHERE parent_task_id = ? ORDER BY id",
        (task_id,),
    ).fetchall()
    most = (0, 0, 0.0)
    by_bank_totals: set[int] = set()
    by_step_totals: set[int] = set()
    usage_rows = db.execute(
        "SELECT event_json, timestamp FROM events "
        "WHERE task_id = ? AND event_json LIKE '%\"usage_info\"%'",
        (task_id,),
    )
    for usage_row in usage_rows:
        try:
            event = json.loads(usage_row["event_json"])
        except (TypeError, ValueError, RecursionError):
            continue
        if not isinstance(event, dict) or event.get("type") != "usage_info":
            continue
        text = str(event.get("text", ""))
        steps_m = _USAGE_STEPS_RE.search(text)
        found: dict[str, int | float] = {}
        session: dict[str, int | float] = {}
        # The text is the executor's own session-relative counter, but
        # the printer rewrites the structured fields of the same event
        # to task totals (sessions banked by earlier continuations
        # added), which is what the task actually spent.
        totals = _structured_usage_totals(event)
        if steps_m is None:
            # No text: a publication of the ledger with no step of its own.
            # Spend banked on the running task (a side channel, a side
            # call's charge, a sub-agent's fold; task_update._publish_charge),
            # stamped ``banked`` with the ledger, or a final save's totals,
            # the ledger itself.  Its structured fields are the task's
            # totals, so it rests on them (no session part).  One created
            # once the row was finished that carries no ledger is not the
            # task's: it is the finished row's own totals after a late
            # charge (_add_late_usage_locked), which hold every charge of
            # the row and which the row is never below.  Every event of the
            # dead task was created before, and a journalled event keeps its
            # creation time.
            # Any other text is not the per-step counter form: the live
            # monitor's "Tokens: N, Budget: $C (live, incl. parallel
            # sub-agents)" has no "Steps:" marker, and its figures are
            # cross-task aggregates that must not be mistaken for this
            # task's.
            if text.strip() or "cost" not in totals or (
                "banked" not in event and _safe_float(usage_row["timestamp"]) >= finished_ts
            ):
                continue
        else:
            tokens_m = _USAGE_TOKENS_RE.search(text)
            cost_m = _USAGE_COST_RE.search(text)
            try:
                found["steps"] = int(steps_m.group(1))
                if tokens_m:
                    found["tokens"] = int(tokens_m.group(1).replace(",", ""))
                if cost_m:
                    found["cost"] = float(cost_m.group(1).replace(",", ""))
            except ValueError:
                # The token/cost regexes admit comma-only or otherwise
                # unconvertible digit groups; a corrupt event must not
                # abort the recovery sweep.
                continue
            if text[steps_m.end():steps_m.end() + 1] == "/":
                session = found
        held = _charges_held_by_usage_event(
            charges, _usage_event_offsets(event, session, totals),
        )
        if "banked" not in event:
            # Told from its totals, an event from before the stamp can hold
            # a charge it does not (logged below).  Not the run's closing
            # event (text ``Steps: N,``): its totals are the ledger's own.
            if steps_m is None:
                by_bank_totals |= held
            elif session:
                by_step_totals |= held
        shown = {**found, **totals}
        steps = _safe_int(shown.get("steps"))
        tokens = _safe_int(shown.get("tokens"))
        cost = _safe_float(shown.get("cost"))
        for charge in charges:
            if charge["id"] not in held:
                steps += _safe_int(charge["steps"])
                tokens += _safe_int(charge["tokens"])
                cost += _safe_float(charge["cost"])
        most = (max(most[0], steps), max(most[1], tokens), max(most[2], cost))
    if by_bank_totals:
        # A bank publication from before the stamp also counted the
        # in-flight session, so its totals can reach a charge marked
        # after it: such a charge is lost once.
        logger.warning(
            "Task %s: an unstamped bank event holds remote charges %s by its "
            "totals; one marked after the event is lost once", task_id, sorted(by_bank_totals),
        )
    if by_step_totals:
        logger.warning(
            "Task %s: a usage event from before the stamp holds remote charges %s by its "
            "totals; a charge of cost alone among them banked after the event is lost once",
            task_id, sorted(by_step_totals),
        )
    return most


def _usage_event_offsets(
    event: dict[str, Any], session: dict[str, int | float], totals: dict[str, int | float],
) -> tuple[float, int, int]:
    """Return the ledger totals ``(cost, tokens, steps)`` a persisted usage event rests on.

    They are the printer's offsets when the event was printed: the
    task's ledger as last published (``publish_usage_offsets``), which
    holds a remote charge exactly when the charge was banked before
    that publication (:func:`_charges_held_by_usage_event`).  A
    per-step event carries them as its ``banked`` stamp, the triple the
    printer added to the session's counters, exactly as published.  The
    run's closing event (text ``Steps: N,``; no stamp, it is sent with
    the ledger's own totals) rests on its totals themselves, its exact
    ``cost_usd`` included.  An event from before the stamp rests at
    most on its totals: its token and step offsets are its totals less
    the session's figures in its text, exact; its cost offset is its
    cost total, the most it can be (the session's own cost is in the
    total, and its text carries the task's cumulative budget, not the
    session's).  A charge that total falls short of is never held; one
    it reaches is: a charge of cost alone marked before and banked
    after such an event is lost once when the session had already
    spent as much (the recovery logs the charges such an event holds).
    No released version marked charges, so only a daemon upgraded from
    an intermediate build of this version recovers such an event.

    Args:
        event: The decoded per-step or closing ``usage_info`` event.
        session: The session-relative ``steps``/``tokens`` of its text,
            empty for the closing event.
        totals: Its structured task totals
            (:func:`_structured_usage_totals`).
    """
    stamp = event.get("banked")
    if isinstance(stamp, list) and len(stamp) == 3 and all(
        isinstance(value, (int, float)) and not isinstance(value, bool) for value in stamp
    ):
        return _safe_float(stamp[0]), _safe_int(stamp[1]), _safe_int(stamp[2])
    tokens = _safe_int(totals.get("tokens")) - _safe_int(session.get("tokens"))
    steps = _safe_int(totals.get("steps")) - _safe_int(session.get("steps"))
    return _safe_float(totals.get("cost")), tokens, steps


def _charges_held_by_usage_event(
    charges: list[sqlite3.Row], offsets: tuple[float, int, int],
) -> set[int]:
    """Return the ids of the remote charges a persisted usage event's totals hold.

    A remote charge is banked on the ledger after its mark
    (:func:`_mark_remote_charge_banked`): the ledger totals before the
    charge, committed under the publish lock with the bank, so every
    publication of the ledger is either before the mark, at most those
    totals in every dimension, or after the bank, at least them plus
    the charge in every dimension (the ledger's sums never decrease;
    its cost is a left-to-right sum of doubles, so the publication
    after the bank is exactly the marked cost plus the charge, or
    larger).  The event's *offsets*, the publication its totals rest on
    (:func:`_usage_event_offsets`), therefore hold a marked charge
    exactly when they reach the marked totals plus the charge in cost,
    tokens and steps, each compared exactly.  An unmarked charge is on
    no ledger.

    Args:
        charges: The ``remote_charges`` rows of the event's task.
        offsets: The event's ``(cost, tokens, steps)`` offsets.

    Returns:
        The ``remote_charges`` ids the event holds.
    """
    cost, tokens, steps = offsets
    return {
        int(charge["id"]) for charge in charges
        if charge["banked"]
        and _safe_int(charge["banked_tokens"]) + _safe_int(charge["tokens"]) <= tokens
        and _safe_int(charge["banked_steps"]) + _safe_int(charge["steps"]) <= steps
        and _safe_float(charge["banked_cost"]) + _safe_float(charge["cost"]) <= cost
    }


def usage_totals_event(task_id: str, tokens: int, cost: float, steps: int) -> dict[str, Any]:
    """Return the ``usage_info`` event that carries a task's totals and no text.

    What a task's panels show after a charge that came with no step of
    its own (a late charge, a sub-task's spend, the totals of a finished
    run), in the fields :func:`_structured_usage_totals` reads back: the
    exact cost next to its four-decimal display string.

    Args:
        task_id: The task the totals are of.
        tokens: Its total tokens.
        cost: Its total cost in USD.
        steps: Its total steps.
    """
    return {
        "type": "usage_info",
        "text": "",
        "taskId": task_id,
        "total_tokens": tokens,
        "cost": f"${cost:.4f}",
        "cost_usd": cost,
        "total_steps": steps,
    }


def _structured_usage_totals(event: dict[str, Any]) -> dict[str, int | float]:
    """Return the task-total counters carried by a per-step ``usage_info`` event.

    Args:
        event: A decoded ``usage_info`` event whose text is the per-step
            counter form.

    Returns:
        The subset of ``steps``/``tokens``/``cost`` present as valid
        ``total_steps``/``total_tokens``/``cost`` fields (events written
        by versions that predate these fields contribute nothing).  The
        cost is the exact ``cost_usd`` when the event carries it, else
        the four-decimal ``cost`` string.
    """
    totals: dict[str, int | float] = {}
    steps = event.get("total_steps")
    tokens = event.get("total_tokens")
    if isinstance(steps, int) and not isinstance(steps, bool):
        totals["steps"] = steps
    if isinstance(tokens, int) and not isinstance(tokens, bool):
        totals["tokens"] = tokens
    cost = event_cost(event)
    if cost is not None:
        totals["cost"] = cost
    return totals


def _recover_usage(db: sqlite3.Connection, task_id: str) -> list[tuple[str, int, float, int]]:
    """Bring swept row *task_id* up to what its events and remote charges show.

    The row's process died before its final save, so its events and
    its ``remote_charges`` are the only record of what the task spent.
    Called when the orphan sweep finalizes the row
    (:func:`_backfill_orphan_progress`) and again whenever a journal
    replay writes more of its events
    (:func:`_refresh_finished_row_locked`), with the same result
    whichever came first and in however many pieces the events came:

    * each remote charge the row does not hold yet is added, once, so
      the row holds every charge (:func:`_settle_swept_charges`);
    * ``steps``/``tokens``/``cost`` are raised, each on its own and
      never lowered, to the most the task's events show the row holds
      (:func:`_recovered_progress_from_events`): what a partial cleanup
      wrote before the kill stays when it is more, and so does a total
      floored above the events' (:func:`_floor_orphan_costs`);
    * ``end_ts`` is raised to the newest event of any type the task
      wrote, the last activity observed.

    A row the sweep did not finalize (no ``swept_tasks`` mark) is left
    alone: a task that finished wrote its totals itself, a snapshot of
    its ledger that no publication of the ledger is above.

    Args:
        db: The connection holding the write transaction.
        task_id: The row's id.

    Returns:
        The new totals of the finished rows above that took a charge
        the row owed (:func:`_settle_swept_charges`), for the caller to
        publish once its transaction has committed.
    """
    mark = db.execute(
        "SELECT finished_ts FROM swept_tasks WHERE task_id = ?", (task_id,),
    ).fetchone()
    if mark is None:
        return []
    raised = _settle_swept_charges(db, task_id)
    steps, tokens, cost = _recovered_progress_from_events(db, task_id, mark["finished_ts"])
    newest = db.execute(
        "SELECT MAX(timestamp) AS ts FROM events WHERE task_id = ? AND timestamp < ?",
        (task_id, mark["finished_ts"]),
    ).fetchone()
    db.execute(
        "UPDATE task_history SET steps = MAX(COALESCE(steps, 0), ?), "
        "tokens = MAX(COALESCE(tokens, 0), ?), cost = MAX(COALESCE(cost, 0), ?), "
        "end_ts = MAX(COALESCE(end_ts, 0), ?) WHERE id = ?",
        (steps, tokens, cost, int(_safe_float(newest["ts"]) * 1000), task_id),
    )
    return raised


def _settle_swept_charges(
    db: sqlite3.Connection, task_id: str,
) -> list[tuple[str, int, float, int]]:
    """Add to swept row *task_id* the remote charges it owes, and pass on those above it.

    A charge the row owes was recorded when the walk of a late add
    (:func:`_add_late_usage_locked`) stopped at it, then unfinished.
    One the row's ledger never held (not marked banked) reached nobody
    above: the walk goes on from the row through the finished rows up
    the chain, the dead rows swept with it among them, as if the charge
    had come after the sweep.  It stops at the first unfinished row and
    leaves nothing there: a task still running takes its sub-task's
    spend when it folds the sub-task's totals, this charge in them, and
    a record owed besides would count it twice.  One banked on the
    ledger is part of it and goes up with it, at the fold a task makes
    when it ends; the dead task's never came, and the cost floor counts
    the row (:func:`_floor_orphan_costs`).  Each charge is settled here
    once: no snapshot of a ledger overwrites a swept row.

    Args:
        db: The connection holding the write transaction.
        task_id: The swept row's id.

    Returns:
        The new totals ``(id, tokens, cost, steps)`` of each finished
        row above that took a charge, as :func:`_add_late_task_usage`
        returns them.
    """
    raised: list[tuple[str, int, float, int]] = []
    unbanked = db.execute(
        "SELECT id, task_id, cost, tokens, steps FROM remote_charges "
        "WHERE parent_task_id = ? AND settled = 0 AND banked = 0 ORDER BY id",
        (task_id,),
    ).fetchall()
    for charge in unbanked:
        # ``banked``: the row's share keeps this record, not a retained one.
        updated, _running, _kept = _add_late_usage_locked(
            db, task_id, _safe_int(charge["tokens"]), _safe_float(charge["cost"]),
            _safe_int(charge["steps"]), banked=True, key=str(charge["task_id"]),
        )
        db.execute("UPDATE remote_charges SET settled = 1 WHERE id = ?", (charge["id"],))
        raised += updated[1:]  # the first is the swept row itself
    _settle_remote_charges(db, task_id)
    return raised


def _backfill_orphan_progress(
    db: sqlite3.Connection, rowids: list[int],
) -> list[tuple[str, int, float, int]]:
    """Finalize just-recovered orphan rows: progress, model split, tags, chat summary.

    Called by :func:`_recover_orphaned_tasks` (inside its write
    transaction) for the dead rows it selected.  Each is marked swept
    (``swept_tasks``) with the time from which it counts as finished:
    its ``end_ts`` when a save before the kill left one, else now.  Its
    ``steps``/``tokens``/``cost``/``end_ts`` are then brought up to
    what its surviving events and remote charges show
    (:func:`_recover_usage`), so the history sidebar shows the task's
    real last-known progress instead of "0 steps, 0 tok".  Every row is
    marked before any is recovered: a charge one of them owes then
    walks through the whole dead chain whichever row comes first
    (:func:`_settle_swept_charges`).

    The backfill is best-effort by construction: any per-row failure
    is logged and skipped, because an exception escaping here would
    roll back the enclosing transaction and undo the sentinel rewrite
    itself — losing the primary purpose of the sweep over a cosmetic
    reconstruction.

    Args:
        db: Active database connection (caller holds the write lock).
        rowids: The ``rowid``s of the dead rows.

    Returns:
        What :func:`_recover_usage` returned for the rows, to publish
        after the transaction.
    """
    now = time.time()
    dead: list[tuple[int, str]] = []
    for rid in rowids:
        try:
            row = db.execute(
                "SELECT id, end_ts FROM task_history WHERE rowid = ?", (rid,),
            ).fetchone()
            if row is None or not row["id"]:
                continue
            end_ts = _safe_int(row["end_ts"], 0)
            # OR IGNORE: a row no event dated and no tag marks is selected
            # by every sweep, and was finished from the first one on.
            db.execute(
                "INSERT OR IGNORE INTO swept_tasks (task_id, finished_ts) VALUES (?, ?)",
                (str(row["id"]), min(end_ts / 1000, now) if end_ts > 0 else now),
            )
            dead.append((rid, str(row["id"])))
        except Exception:
            logger.warning("orphan progress backfill failed for rowid %s", rid, exc_info=True)
    raised: list[tuple[str, int, float, int]] = []
    for rid, task_id in dead:
        try:
            raised += _recover_usage(db, task_id)
            # The split of the task's own spend by model, from its
            # persisted llm_call and charge records, as a final save
            # writes it (_save_task_extra_locked): without it the Spend
            # panel files all of a recovered task's own spend under its
            # launch model, whatever set_model switched to.
            db.execute(
                "UPDATE task_history SET model_costs = ? "
                "WHERE rowid = ? AND COALESCE(model_costs, '') = ''",
                (_own_model_costs(db, task_id), rid),
            )
            # The row's result is terminal (just rewritten, or committed
            # before the process died) and its ``end_ts`` recovered above
            # when an event dates it: derive its tags (``failed`` included)
            # and refresh its chat's summary row (``last_finished`` reads
            # that ``end_ts``), as _save_task_extra does for a task that
            # ends normally.  The tags written mark the row finalized.
            _finalize_task_metadata(db, task_id)
        except Exception:
            logger.warning(
                "orphan progress backfill failed for rowid %s", rid,
                exc_info=True,
            )
    _floor_orphan_costs_at_records(db, rowids)
    return raised


def _orphan_depth(db: sqlite3.Connection, task_id: str) -> int:
    """Return how many ``parent_task_id`` links lead up from *task_id* (cycles stop it)."""
    seen = {task_id}
    current = task_id
    while True:
        row = db.execute(
            "SELECT parent_task_id FROM task_history WHERE id = ?", (current,),
        ).fetchone()
        parent = _safe_str(row["parent_task_id"]) if row is not None else ""
        if not parent or parent in seen:
            return len(seen) - 1
        seen.add(parent)
        current = parent


def _floor_orphan_costs_at_records(db: sqlite3.Connection, rowids: list[int]) -> None:
    """Raise each recovered row's cost, tokens and steps to at least what its records show.

    A killed task's cost is recovered from its persisted usage events
    (:func:`_recovered_progress_from_events`), which miss the spend
    after the last: a run that printed no such event (a terminal ``s10s -t``
    run) keeps $0, and the spend of local sub-agents that died with the
    process was never folded into the parent's ledger.  The task owes
    its own ``llm_call`` and charge records (:func:`_own_model_costs`)
    plus its sub-agents' spend: a local sub-agent's row cost, and a
    remote one's folded record (``remote_subtasks.cost``; its mirror row
    may be ahead of the record, and the growth past it is charged when
    reported).  Its ``tokens`` are floored the same way.  Its ``steps``
    are floored at its sub-agents' steps plus the highest step number
    its own ``llm_call`` records carry: a lower bound of its own steps,
    never an overcount (a keep-alive ping repeats its step's number, a
    continuation session counts from one again).  Rows are floored
    deepest first, so a parent counts the floored totals of a sub-agent
    recovered with it.  The floor never lowers a column (each is raised
    on its own), and runs after finalization has settled the row's
    remote charges, so nothing is counted twice.  Best-effort per row,
    as :func:`_backfill_orphan_progress` is.

    Args:
        db: Active database connection (caller holds the write lock).
        rowids: The ``rowid``s of the recovered rows.
    """
    ids: list[str] = []
    for rid in rowids:
        row = db.execute(
            "SELECT id FROM task_history WHERE rowid = ?", (rid,),
        ).fetchone()
        if row is not None and row["id"]:
            ids.append(str(row["id"]))
    _floor_orphan_costs(db, ids)


def _refloor_killed_chain(db: sqlite3.Connection, task_id: str) -> None:
    """Floor again the swept rows of *task_id*'s chain after records reached it late.

    A record replayed from the event journal after the orphan sweep
    (:func:`_refresh_finished_row_locked`) lands on a row the sweep
    already finalized, so no later sweep floors it: the swept row and
    each swept ancestor up its chain are floored again here
    (:func:`_floor_orphan_costs`), as the sweep floored them, whatever
    result they carry (the killed text, or one saved before the kill or
    restored from the final-results journal).  A row a build without
    the ``swept_tasks`` mark swept is told by the killed text.

    Args:
        db: The connection holding the write transaction.
        task_id: The row the replayed records were written to.
    """
    chain: list[str] = []
    seen: set[str] = set()
    current = task_id
    while current and current not in seen:
        seen.add(current)
        row = db.execute(
            "SELECT result, parent_task_id, id IN (SELECT task_id FROM swept_tasks) AS swept "
            "FROM task_history WHERE id = ?",
            (current,),
        ).fetchone()
        if row is None:
            break
        if row["swept"] or _safe_str(row["result"]) == _KILLED_RESULT:
            chain.append(current)
        current = _safe_str(row["parent_task_id"])
    if chain:
        _floor_orphan_costs(db, chain)


def _floor_orphan_costs(db: sqlite3.Connection, ids: list[str]) -> None:
    """Body of :func:`_floor_orphan_costs_at_records`, by task id."""
    depths = {task_id: _orphan_depth(db, task_id) for task_id in ids}
    for task_id in sorted(ids, key=lambda tid: -depths[tid]):
        try:
            own = [
                spend for spend in json.loads(_own_model_costs(db, task_id) or "{}").values()
                if isinstance(spend, list) and len(spend) == 2
            ]
            step = db.execute(
                "SELECT MAX(json_extract(event_json, '$.step')) FROM events "
                "WHERE task_id = ? AND event_json LIKE '%\"llm_call\"%' "
                "AND json_valid(event_json) "
                "AND json_extract(event_json, '$.type') = 'llm_call'",
                (task_id,),
            ).fetchone()[0]
            sums = "COALESCE(SUM(cost), 0), COALESCE(SUM(tokens), 0), COALESCE(SUM(steps), 0)"
            local = db.execute(
                f"SELECT {sums} FROM task_history "
                "WHERE parent_task_id = ? AND id != ? "
                "AND id NOT IN (SELECT task_id FROM remote_subtasks)",
                (task_id, task_id),
            ).fetchone()
            remote = db.execute(
                f"SELECT {sums} FROM remote_subtasks WHERE parent_task_id = ?", (task_id,),
            ).fetchone()
            floors = {
                "cost": sum(_safe_float(spend[0]) for spend in own)
                + (_safe_float(local[0]) + _safe_float(remote[0])),
                "tokens": sum(_safe_int(spend[1]) for spend in own)
                + _safe_int(local[1]) + _safe_int(remote[1]),
                "steps": _safe_int(step) + _safe_int(local[2]) + _safe_int(remote[2]),
            }
            raised: list[str] = []
            for column, floor in floors.items():
                cursor = db.execute(
                    f"UPDATE task_history SET {column} = ? "
                    f"WHERE id = ? AND COALESCE({column}, 0) < ?",
                    (floor, task_id, floor),
                )
                if cursor.rowcount:
                    raised.append(f"{column} raised to {floor}")
            if raised:
                logger.warning(
                    "Task %s: recovered %s, its own records and sub-agents' spend",
                    task_id, ", ".join(raised),
                )
        except Exception:
            logger.warning(
                "orphan cost floor failed for task %s", task_id, exc_info=True,
            )


def _queue_row_totals(task_ids: list[str]) -> None:
    """Queue a ``usage_info`` with the totals each row of *task_ids* holds now.

    The publication of an add to finished rows that is committed
    already (the orphan sweep's), made with ``TASK_USAGE_LOCK`` held.
    Every late charge holds that lock from its add to the row to its
    event, so the totals read here hold each charge published before,
    and a charge made after publishes after: the row's latest
    ``usage_info`` is never behind the row.  Totals captured in the
    add's own transaction would be, once a charge landed between its
    commit and this event.

    Args:
        task_ids: The rows whose totals the add changed.
    """
    marks = ",".join("?" * len(task_ids))
    with _rw_lock.read_lock():
        rows = _get_db().execute(
            f"SELECT id, tokens, cost, steps FROM task_history WHERE id IN ({marks})", task_ids,
        ).fetchall()
    for row in rows:
        task_id = str(row["id"])
        event = usage_totals_event(
            task_id, _safe_int(row["tokens"]), _safe_float(row["cost"]), _safe_int(row["steps"]),
        )
        _queue_chat_event({**event, "ts": int(time.time() * 1000)}, task_id)


def _recover_orphaned_tasks(
    active_task_ids: set[str],
    created_before: float | None = None,
) -> int:
    """Replace the ``"Agent Failed Abruptly"`` sentinel on dead rows.

    The sentinel is written by :func:`_add_task` at task-creation
    time and is supposed to be overwritten by
    :func:`_save_task_result` from ``_TaskRunnerMixin._run_task_inner``'s
    cleanup ``finally``.  When the host process is killed externally
    (SIGKILL, OOM) mid-task the Python
    ``finally`` never runs and the sentinel survives in the history
    sidebar verbatim as "Agent Failed Abruptly".  Catching the
    in-process ``BaseException`` variants in the task runner cannot
    cover this case because no Python code runs to catch anything.

    The remedy is a startup-time sweep: on every fresh ``AgentServer``
    instantiation (one per Python process) we scan ``task_history``
    for any row that still carries the sentinel AND whose id is not
    in *active_task_ids* (the currently-running tasks in THIS
    process), and rewrite ``result`` to a diagnostic message that
    truthfully describes what happened.  A sentinel row whose final
    result survives in the plain-file sidecar journal (see
    :func:`_journal_final_result`) actually FINISHED — its committed
    result was lost by the database afterwards (WAL discarded after a
    ``disk I/O error``) — so the journalled result is restored instead
    of the "process killed" message.  While the journal cannot be read
    whole, the sentinel rows are left as they are: one of them may
    have finished, its result in what could not be read, and the
    "process killed" message would stand for good.  The progress
    columns of each rewritten row are then brought up to what the
    task's surviving events show (see
    :func:`_backfill_orphan_progress`) so the history sidebar shows
    the real last-known step/token/cost state
    instead of "0 steps, 0 tok".  A dead row that already carries a
    terminal result but no ``end_ts`` (the shutdown placeholder of
    :func:`_shutdown_persist_in_flight_results`, or a result
    :func:`_save_task_result` committed before the process died ahead
    of :func:`_save_task_extra`) keeps its result and is finalized the
    same way: ``end_ts`` when an event dates it, tags and its chat's
    summary.  Its empty ``tags`` is what marks it unfinalized, so a row
    no event could date is finalized once, not at every sweep.

    Liveness is decided from the DATABASE, not from process memory:
    every row records the ``owner`` token of the process that created
    it (see :func:`_process_owner_token`), and a row whose owner still
    holds its liveness marker is skipped.  Without that check a second
    Sorcar process — a ``kiss`` CLI run, a restarted daemon — rewrote the
    rows of tasks that were still RUNNING in the first process, painting
    a red failure dot on a live task; and because the sentinel was gone,
    neither the shutdown safety net nor a later sweep could ever record
    the real outcome.

    Args:
        active_task_ids: Row ids that are still being processed in
            the current process and must therefore NOT be rewritten.
            Pass an empty set at fresh-server startup — by then any
            row carrying the sentinel must belong to a prior process,
            live or dead.
        created_before: Optional epoch-seconds cut-off.  When given,
            only sentinel rows whose ``timestamp`` column is strictly
            older are rewritten.  ``AgentServer`` passes its boot
            timestamp here because its sweep runs on a BACKGROUND
            thread: a task legitimately started after boot (inserting
            a fresh sentinel row) must never be mistaken for an
            orphan of a prior process by a sweep whose UPDATE races
            past the insertion — that mislabels a live task as
            "process killed" and defeats the pre-emptive shutdown
            persistence in ``_stop_active_agent_tasks`` (which only
            rewrites rows still carrying the sentinel).  ``None``
            applies no time filter.

    Returns:
        The number of rows recovered (``result`` rewritten or the row
        finalized).
    """
    db = _get_db()
    active_ids = {str(t) for t in active_task_ids}
    # ``rowid`` rather than ``id``: ``id`` is a TEXT primary key, so
    # SQLite accepts NULL there (a partial INSERT from an older
    # release or an external tool), and such a row could then never be
    # targeted by an id-based UPDATE.  Every non-WITHOUT-ROWID table
    # has a unique, non-NULL rowid.
    select_sql = (
        "SELECT rowid AS rid, id, owner, result FROM task_history "
        "WHERE (result = ? OR (COALESCE(tags, '') = '' AND COALESCE(end_ts, 0) = 0)) "
    )
    params: list[object] = ["Agent Failed Abruptly"]
    if created_before is not None:
        select_sql += "AND timestamp < ? "
        params.append(float(created_before))
    sidecar = _final_results_path(_current_db_path())
    try:
        journalled = _load_final_results(sidecar)
    except OSError:
        logger.warning(
            "final-results journal %s cannot be read; the tasks without a result "
            "wait for a sweep that can read it", sidecar, exc_info=True,
        )
        journalled = {}
        select_sql += "AND result IS NOT ? "
        params.append("Agent Failed Abruptly")
    with _rw_lock.read_lock():
        candidates = db.execute(select_sql, params).fetchall()
    # The liveness probes touch the filesystem (flock per marker), so
    # they run outside the write transaction; the transaction below
    # re-checks that each row still carries the sentinel AND is still
    # the probed row: ``task_history`` has no AUTOINCREMENT, so a task
    # started in the gap after the dead candidate was deleted can
    # reuse its rowid (with a fresh id, and a timestamp past any
    # cut-off) while carrying the same sentinel.
    probed = [
        (int(row["rid"]), str(row["id"] or ""))
        for row in candidates
        if str(row["id"] or "") not in active_ids
        and not _owner_is_alive(row["owner"] or "")
    ]
    if not probed:
        _prune_final_results_journal(sidecar)
        return 0
    raised: list[tuple[str, int, float, int]] = []
    with _rw_lock.write_lock(), _immediate_txn(db):
        placeholders = ",".join(["?"] * len(probed))
        still_dead = {
            int(row["rid"]): (str(row["id"] or ""), str(row["result"] or ""))
            for row in db.execute(
                f"{select_sql}AND rowid IN ({placeholders})",
                [*params, *[rid for rid, _tid in probed]],
            ).fetchall()
        }
        dead_rows = [
            (rid, tid) for rid, tid in probed
            if rid in still_dead and still_dead[rid][0] == tid]
        sentinel_rows = [
            (rid, tid) for rid, tid in dead_rows
            if still_dead[rid][1] == "Agent Failed Abruptly"]
        # A dead row whose final result survives in the sidecar journal
        # was NOT killed mid-task: its result was saved to the database
        # but the committed pages were later lost (e.g. the 2026-09-12
        # WAL loss after a ``disk I/O error``).  Restore the journalled
        # result instead of mislabeling the task as "process killed".
        restored = [(rid, tid) for rid, tid in sentinel_rows if tid in journalled]
        killed_rowids = [rid for rid, tid in sentinel_rows if tid not in journalled]
        _log_orphaned_task_forensics(db, killed_rowids)
        rowcount = len(dead_rows) - len(sentinel_rows)
        for rid, tid in restored:
            cursor = db.execute(
                "UPDATE task_history SET result = ?, success = ? "
                "WHERE rowid = ? AND result = ?",
                [
                    journalled[tid]["result"],
                    journalled[tid]["success"],
                    rid,
                    "Agent Failed Abruptly",
                ],
            )
            rowcount += cursor.rowcount or 0
            logger.warning(
                "Task result lost by the database was restored from "
                "the final-results journal: id=%s", tid,
            )
        if killed_rowids:
            placeholders = ",".join(["?"] * len(killed_rowids))
            cursor = db.execute(
                "UPDATE task_history SET result = ? "
                f"WHERE rowid IN ({placeholders}) AND result = ?",
                [
                    _KILLED_RESULT,
                    *killed_rowids,
                    "Agent Failed Abruptly",
                ],
            )
            rowcount += cursor.rowcount or 0
        if dead_rows:
            raised = _backfill_orphan_progress(db, [rid for rid, _tid in dead_rows])
    # Committed (a queued event is not rolled back): each finished row above a
    # swept row shows the totals a charge that row owed gave it, as the callers
    # of a late add publish them, so its replayed transcript ends with its cost.
    # Read again under the lock those callers hold, not taken from ``raised``:
    # a late charge may have been added and published since the commit.
    if raised:
        locked_call(TASK_USAGE_LOCK, _queue_row_totals, sorted({row[0] for row in raised}))
    if rowcount:
        logger.warning(
            "Recovered %d orphaned task(s) from prior process kill",
            rowcount,
        )
        _invalidate_chat_context_cache("")
    _prune_final_results_journal(sidecar)
    return rowcount


def _shutdown_persist_in_flight_results(task_ids: set[str]) -> int:
    """Pre-emptive sentinel rewrite for in-flight tasks during shutdown.

    Called from the thread :meth:`RemoteAccessServer._stop_active_agent_tasks`
    starts once it has signalled the workers to stop, beside its joins
    of them.  For each row in *task_ids* that still carries the
    ``"Agent Failed Abruptly"`` sentinel (set by :func:`_add_task` at
    task creation time and
    normally overwritten by :func:`_save_task_result` from
    ``_TaskRunnerMixin._run_task_inner``'s cleanup ``finally``), the
    column is rewritten to ``"Task interrupted by server
    restart/shutdown"``.

    This is a safety net for the failure mode where the worker thread
    cannot reach ``_save_task_result`` before the process exits — e.g.
    because it is wedged in C code (a blocking LLM API call ignoring
    ``KeyboardInterrupt``) or its cleanup ``finally`` exceeds the
    shutdown timeout.  Without the pre-emptive rewrite, the row stays
    at the sentinel and the next startup's orphan sweep
    (:func:`_recover_orphaned_tasks`) rewrites it to ``"Task
    terminated unexpectedly (process killed)"`` — the silent failure
    mode users report as "the agent was killed mid-task".

    The rewrite races the workers' own cleanup, and either order is
    right.  A worker that finishes its cleanup afterwards overwrites
    this placeholder with a more detailed message (e.g. the per-task
    summary or "Task interrupted by server restart/shutdown" from the
    same cleanup path): :func:`_save_task_result` writes its result
    whatever the row holds.  A worker that finished first is never
    clobbered: only rows still at the sentinel are touched, so a row
    carrying a real result stays as it is.

    Args:
        task_ids: Row ids whose still-pending sentinel rows should be
            pre-emptively rewritten.

    Returns:
        The number of rows whose ``result`` column was rewritten.
    """
    if not task_ids:
        return 0
    db = _get_db()
    id_list = [str(t) for t in task_ids]
    placeholders = ",".join(["?"] * len(id_list))
    sql = (
        f"UPDATE task_history SET result = ? "
        f"WHERE id IN ({placeholders}) AND result = ?"
    )
    with _rw_lock.write_lock(), _immediate_txn(db):
        cursor = db.execute(
            sql,
            ["Task interrupted by server restart/shutdown",
             *id_list, "Agent Failed Abruptly"],
        )
        rowcount = cursor.rowcount or 0
    if rowcount:
        logger.warning(
            "Pre-emptively persisted shutdown result for %d in-flight task(s)",
            rowcount,
        )
        # The process is shutting down: clearing the whole chat-context
        # cache is as good as finding the affected chats.
        _invalidate_chat_context_cache("")
    return rowcount


def _save_task_result(
    result: str,
    task_id: str | None = None,
    *,
    success: bool | None = None,
) -> None:
    """Save the result summary (and the agent's verdict) for a task.

    Drains the queued events first, so the save is ordered after every
    event the task has emitted so far, and does nothing more for an id
    that names no row.  No event table changes.  The result is
    additionally journalled to a plain-file sidecar (see
    :func:`_journal_final_result`) so the startup orphan sweep can
    restore it if the database write is later lost to an I/O failure —
    the sweep would otherwise mislabel the finished task as "process
    killed".

    Args:
        result: The task result text to store in the history entry.
        task_id: Stable row id to update.
        success: The ``success`` key of the agent's ``finish()`` result
            when the run returned one; ``False`` makes the history
            sidebar show the task as failed (see
            :func:`_is_failed_result`).  ``None`` (a crash, a stop, a
            caller without a verdict) leaves the column untouched.
    """
    if not is_task_history_id(task_id):
        _flush_chat_events()
        return
    _flush_chat_events(task_id)
    verdict = None if success is None else int(success)
    db = _get_db()
    with _rw_lock.write_lock(), _immediate_txn(db):
        row = db.execute("SELECT chat_id FROM task_history WHERE id = ?", (task_id,)).fetchone()
        if row is None:
            return
        db.execute(
            "UPDATE task_history SET result = ?, success = COALESCE(?, success) WHERE id = ?",
            (result, verdict, task_id),
        )
    _journal_final_result(task_id, result, verdict)
    _invalidate_chat_context_cache(row["chat_id"] or "")


def _set_task_flag(task_id: str, column: str, value: bool) -> bool:
    """Write *column*, a flag the user sets on a task row in the CHATS panel.

    Thread-safe: drains the background event queue first so the flag
    write is ordered after any in-flight event inserts for the same
    task, then acquires the process-wide write lock.

    Args:
        task_id: Primary key of the ``task_history`` row to update.
        column: ``"is_favorite"`` or ``"is_pinned"``.
        value: New value for the flag.

    Returns:
        True when the row existed and was updated, False otherwise.
    """
    _flush_chat_events(task_id)
    db = _get_db()
    with _rw_lock.write_lock():
        cursor = db.execute(
            f"UPDATE task_history SET {column} = ? WHERE id = ?",
            (1 if value else 0, task_id),
        )
        return (cursor.rowcount or 0) > 0


def _set_task_favorite(task_id: str, is_favorite: bool) -> bool:
    """Toggle the ``is_favorite`` column for a task row (:func:`_set_task_flag`).

    Args:
        task_id: Primary key of the ``task_history`` row to update.
        is_favorite: New value for the ``is_favorite`` flag.

    Returns:
        True when the row existed and was updated, False otherwise.
    """
    return _set_task_flag(task_id, "is_favorite", is_favorite)


def _set_task_pinned(task_id: str, is_pinned: bool) -> bool:
    """Toggle the ``is_pinned`` column for a task row (:func:`_set_task_flag`).

    The CHATS panel lists a pinned row right after the running ones
    (:func:`_history_order_sql`).

    Args:
        task_id: Primary key of the ``task_history`` row to update.
        is_pinned: New value for the ``is_pinned`` flag.

    Returns:
        True when the row existed and was updated, False otherwise.
    """
    return _set_task_flag(task_id, "is_pinned", is_pinned)


def _task_liveness(task_id: str, active_task_ids: set[str]) -> tuple[str | None, bool]:
    """Return the owner of task row *task_id* and whether its task is alive.

    Alive, as the orphan sweep judges it, is a task this process is
    running (*active_task_ids*) and one whose row names an owner
    process that still holds its liveness marker
    (:func:`_owner_is_alive`): the two tests by which
    :func:`_recover_orphaned_tasks` leaves a row alone.  The marker
    probe touches the filesystem, so it is made with no lock and no
    transaction held, as the sweep's is.  The row can therefore change
    before the caller's next statement, which tests that the row still
    names the owner returned here (:data:`_TAGS_EDITABLE`).

    Args:
        task_id: Primary key of the ``task_history`` row.
        active_task_ids: Row ids of the tasks this process is running.

    Returns:
        The row's ``owner`` (``""``: none recorded) and whether its
        task is alive; ``(None, False)`` for a row that does not exist.
    """
    db = _get_db()
    with _rw_lock.read_lock():
        row = db.execute("SELECT owner FROM task_history WHERE id = ?", (task_id,)).fetchone()
    if row is None:
        return None, False
    owner = row["owner"] or ""
    return owner, task_id in active_task_ids or _owner_is_alive(owner)


_TAGS_EDITABLE = (
    "COALESCE(owner, '') = ? AND COALESCE(tags, '') != '' "
    "AND (COALESCE(end_ts, 0) > 0 OR NOT ?)"
)
"""SQL test of a ``task_history`` row: are its tags the user's to edit?

They are once the row has tags and its task is over: the row has an
end, or its task is not alive.  Having tags does not say the task is
over: ``backfill_task_metadata`` tags the row of a running task that
records no owner (an earlier release's tagged any running task's), and
that task's end derives them again.  A row from before ``end_ts``
was recorded, or of a task killed before it wrote one, has tags, no
end and no task left to write it.

The two parameters are the row's :func:`_task_liveness`, probed before
the statement: its owner and whether its task is alive.  That verdict
is about the row naming that owner and holds for no other, so the test
fails for a row that was not there to probe (``NULL`` equals no owner)
and for one deleted and added again since by another process.  A dead
owner stays dead; a task found alive that has written its end since
passes on the end.
"""


def _load_task_tags(task_id: str, active_task_ids: set[str]) -> tuple[list[str], bool]:
    """Return the tags of task row *task_id* and whether the user may edit them.  Thread-safe.

    A row gets its tags when its task finishes
    (:func:`_finalize_task_metadata`), when the orphan sweep finalizes
    it, or from a metadata backfill (``task_metadata._FINALIZED``: a
    row neither of those is still to write).

    Args:
        task_id: Primary key of the ``task_history`` row.
        active_task_ids: Row ids of the tasks this process is running.

    Returns:
        The row's tags in the order stored, ``[]`` when it has none or
        does not exist, and whether :func:`_set_task_tags` would replace
        them (:data:`_TAGS_EDITABLE`).
    """
    probed = _task_liveness(task_id, active_task_ids)
    db = _get_db()
    with _rw_lock.read_lock():
        row = db.execute(
            f"SELECT tags, {_TAGS_EDITABLE} AS editable FROM task_history WHERE id = ?",
            (*probed, task_id),
        ).fetchone()
    if row is None:
        return [], False
    return [tag for tag in _safe_str(row["tags"]).split(",") if tag], bool(row["editable"])


def _set_task_tags(
    task_id: str, tags: list[str], active_task_ids: set[str], expected: list[str] | None = None,
) -> bool:
    """Replace the tags of a finished task row with the set the user edited in Task Info.

    Only a row whose tags are editable is written
    (:data:`_TAGS_EDITABLE`: it has tags and its task is over), and
    never with an empty set: an empty ``tags`` column marks a row whose
    task has not been finalized (the orphan sweep and
    ``backfill_task_metadata`` select on it).  The row is marked
    ``tags_edited``: its tags are the user's from then on, and no
    derivation replaces them (``task_metadata.write_task_tags``).

    The liveness probe is made before the write lock is taken and the
    UPDATE tests the row as it is then: only the row that was probed
    is written (one inserted since, the row of a task just starting,
    is not), and a task found alive only if it got its end meanwhile.

    An edit made on the tags a page showed names them as *expected*:
    the row is written only while it still holds them, so two windows
    editing one task's tags cannot undo each other's edit.

    Thread-safe, as :func:`_set_task_flag` is.

    Args:
        task_id: Primary key of the ``task_history`` row to update.
        tags: The new tags, at least one, stored comma-joined in this order.
        active_task_ids: Row ids of the tasks this process is running.
        expected: The tags the row must hold, in the order stored
            (:func:`_load_task_tags`); ``None`` writes whatever it holds.

    Returns:
        True when the row's tags were editable (and *expected*) and are
        now *tags*, False otherwise.
    """
    _flush_chat_events(task_id)
    probed = _task_liveness(task_id, active_task_ids)
    db = _get_db()
    sql = f"UPDATE task_history SET tags = ?, tags_edited = 1 WHERE id = ? AND {_TAGS_EDITABLE}"
    params: tuple[Any, ...] = (",".join(tags), task_id, *probed)
    if expected is not None:
        sql += " AND tags = ?"
        params += (",".join(expected),)
    with _rw_lock.write_lock():
        cursor = db.execute(sql, params)
        return (cursor.rowcount or 0) > 0


def _add_usage_locked(
    db: sqlite3.Connection, task_id: str, tokens: int, cost: float, steps: int,
) -> tuple[int, float, int] | None:
    """Add spend to a row's ``tokens`` / ``cost`` / ``steps`` and return the new totals.

    Args:
        db: The connection holding the write transaction.
        task_id: Primary key of the ``task_history`` row to update.
        tokens: Tokens to add.
        cost: USD to add.
        steps: Steps to add.

    Returns:
        The row's new ``(tokens, cost, steps)``, or ``None`` when no
        such row exists.
    """
    cursor = db.execute(
        "UPDATE task_history SET tokens = COALESCE(tokens, 0) + ?, "
        "cost = COALESCE(cost, 0.0) + ?, steps = COALESCE(steps, 0) + ? "
        "WHERE id = ?",
        (int(tokens), float(cost), int(steps), task_id),
    )
    if (cursor.rowcount or 0) == 0:
        return None
    row = db.execute(
        "SELECT tokens, cost, steps FROM task_history WHERE id = ?",
        (task_id,),
    ).fetchone()
    return (_safe_int(row[0]), _safe_float(row[1]), _safe_int(row[2]))


_FINISHED_COLUMNS = "end_ts, id IN (SELECT task_id FROM swept_tasks) AS swept"
"""The ``task_history`` columns :func:`_is_finished` reads."""


def _is_finished(row: sqlite3.Row) -> bool:
    """Whether the row read with :data:`_FINISHED_COLUMNS` is finished: late spend is added to it.

    A row with an end, and a row the orphan sweep finalized before any
    event dated it (its ``swept_tasks`` mark): its process is gone, so
    no live agent will take the spend and no final save will settle it.
    """
    return bool(_safe_int(row["end_ts"], 0) or row["swept"])


def _add_late_task_usage(
    task_id: str, tokens: int, cost: float, steps: int, banked: bool = False,
) -> tuple[list[tuple[str, int, float, int]], str]:
    """Charge side-channel spend to *task_id* and its finished ancestors.

    A side channel (an ``/ask`` answerer, a task-update run) can end
    after the task it works for has finished, when that task's
    ``tokens`` / ``cost`` / ``steps`` are final and folded, where it
    has one, into its parent's.  The spend is therefore added to the
    row itself and to every finished ancestor up the
    ``parent_task_id`` chain, stopping at the first unfinished row
    (:func:`_is_finished`): that task is still running, so the caller banks the
    spend on its live agent instead, from which it reaches the rows
    above through the normal sub-agent fold.  The walk and the updates
    are one transaction, so a row cannot finish between the check and
    the add.

    Args:
        task_id: Primary key of the ``task_history`` row the spend is for.
        tokens: Tokens to add.
        cost: USD to add.
        steps: Steps to add.
        banked: The spend is already on *task_id*'s own ledger (its
            agent's counters: ``charge_side_channel_usage`` with no
            live agent, ``SorcarAgent._charge_last_task``), so its row's
            share is mirrored without a retained charge: the next
            absolute snapshot of that ledger carries it.

    Returns:
        ``(updated, running)``: the finished rows updated, as ``(id,
        tokens, cost, steps)`` with their new totals, bottom-up; and the
        id of the first unfinished row on the chain (*task_id* itself
        when it is still running), or ``""`` when every row on the
        chain is finished or the chain reaches a missing row.
    """
    return _add_late_usage(task_id, tokens, cost, steps, banked) or ([], "")


def _add_late_usage(
    task_id: str, tokens: int, cost: float, steps: int, banked: bool = False,
) -> tuple[list[tuple[str, int, float, int]], str] | None:
    """:func:`_add_late_task_usage` for a caller that acts when no row took the spend.

    Such a caller banks the spend on a live agent or makes the row.  A
    row that is sealed away under its user's key (the private
    package's history vault; no row is on a machine of one user) is
    not in the history, and is no row to bank for or to make: the
    charge is kept for it and added when it is back
    (:func:`_add_late_usage_locked`).

    Returns:
        What :func:`_add_late_task_usage` returns, or ``None`` when the
        charge is kept for *task_id*'s sealed row: it is committed, and
        nothing is left to bank, to make or to publish.
    """
    # A task whose chat was archived is charged where its row is: here.
    _bring_back(task_id=task_id)
    _flush_chat_events(task_id)
    db = _get_db()
    with _rw_lock.write_lock(), _immediate_txn(db):
        updated, running, kept = _add_late_usage_locked(db, task_id, tokens, cost, steps, banked)
    return None if kept else (updated, running)


def _add_keyed_task_usage(
    task_id: str, key: str, tokens: int, cost: float, steps: int,
) -> tuple[list[tuple[str, int, float, int]], str, int] | None:
    """Charge the spend keyed *key* to *task_id* and its finished ancestors, once.

    :func:`_add_late_task_usage` for a charge its caller may make again
    under the same key (a side call that a stop ended is charged
    twice, ``SorcarAgent._charge_side_call_usage``).  The finished
    rows' retained charges carry *key* in place of the task id, and
    *task_id*'s own is the charge's receipt: a transaction that finds it
    changes nothing, so a stop landing anywhere after the first commit
    cannot double the spend.  What a running ancestor owes is recorded
    in the transaction too, as a remote sub-agent's growth is
    (:func:`_charge_remote_subtask`): the caller banks it on that row's
    live agent, and were it stopped before, the row's final save
    settles it.  A running *task_id* leaves no receipt: its live
    ledger, which counts a key once, is where that spend is committed,
    and the row's final save writes that ledger's totals.  A row that
    finished since holds the key without a receipt, so the caller asks
    the ledger first (``task_update._key_on_ledger``; without the
    bridge, ``SorcarAgent._charge_side_call_usage``).

    Args:
        task_id: Primary key of the ``task_history`` row the spend is for.
        key: The charge's key.
        tokens: Tokens to add.
        cost: USD to add.
        steps: Steps to add.

    Returns:
        ``(updated, running, charge)``: the first two as
        :func:`_add_late_task_usage` returns them, and the
        ``remote_charges`` id of what a running ancestor owes (``0``
        without one); or ``None`` when *key* was charged to the finished
        *task_id* before, or is kept for a *task_id* that is sealed away
        (:func:`_add_late_usage`; once for a key).
    """
    # A task whose chat was archived is charged where its row is: here.
    _bring_back(task_id=task_id)
    _flush_chat_events(task_id)
    db = _get_db()
    with _rw_lock.write_lock(), _immediate_txn(db):
        if db.execute(
            "SELECT 1 FROM remote_charges WHERE parent_task_id = ? AND task_id = ? LIMIT 1",
            (task_id, key),
        ).fetchone():
            return None
        updated, running, kept = _add_late_usage_locked(
            db, task_id, tokens, cost, steps, key=key,
        )
        if kept:
            return None
        charge = 0
        if updated and running:
            cursor = db.execute(
                "INSERT INTO remote_charges (task_id, parent_task_id, cost, tokens, steps) "
                "VALUES (?, ?, ?, ?, ?)",
                (key, running, float(cost), int(tokens), int(steps)),
            )
            charge = int(cursor.lastrowid or 0)
    return updated, running, charge


def _unpublished_keyed_charge(
    task_id: str, key: str, by_key: bool = False,
) -> tuple[list[tuple[str, int, float, int]], str, bool]:
    """What a keyed charge committed before but may not have published.

    A Stop between :func:`_add_keyed_task_usage`'s commit and the
    caller's publication of the new totals leaves the rows charged and
    their latest persisted ``usage_info`` / ``result`` (what a replay
    and the UI show) on the old totals; the retry finds the receipt and
    charges nothing.  The rows the charge updated are *task_id* and its
    finished ancestors; those the retry must publish are returned.

    Args:
        task_id: The finished row holding *key*'s receipt.
        key: The charge's key.
        by_key: Whether the charge's events carry ``charge_key`` (its
            share went to a running ancestor's live agent, and its
            ``ancestor_charged`` delta must be published once per row
            even when a later charge's event shows the row's totals): a
            row is unpublished when no persisted event carries *key*.
            Otherwise when its latest totals event differs from the row
            in cost, tokens or steps (a charge can be of tokens and
            steps alone; absolute totals, so publishing twice is harmless).

    Returns:
        ``(stale, running, owed)``: the stale rows as
        :func:`_add_late_task_usage` returns ``updated``, the first
        running ancestor (``""`` without one), and whether the charge
        recorded a share for that running ancestor.
    """
    stale: list[tuple[str, int, float, int]] = []
    seen: set[str] = set()
    current = task_id
    running = ""
    while current and current not in seen:
        seen.add(current)
        _flush_chat_events(current)
        db = _get_db()
        with _rw_lock.read_lock():
            row = db.execute(
                f"SELECT {_FINISHED_COLUMNS}, parent_task_id, tokens, cost, steps "
                "FROM task_history WHERE id = ?",
                (current,),
            ).fetchone()
            if row is None:
                break
            if not _is_finished(row):
                running = current
                break
            if by_key:
                found = db.execute(
                    "SELECT event_json FROM events WHERE task_id = ? AND "
                    "event_json LIKE '{\"type\": \"usage_info\"%' AND "
                    "event_json LIKE '%\"charge_key\"%'",
                    (current,),
                ).fetchall()
            else:
                found = db.execute(
                    "SELECT event_json FROM events WHERE task_id = ? AND "
                    "(event_json LIKE '{\"type\": \"usage_info\"%' OR "
                    "event_json LIKE '{\"type\": \"result\"%') ORDER BY seq DESC LIMIT 1",
                    (current,),
                ).fetchall()
        tokens, cost, steps = (
            _safe_int(row["tokens"], 0), _safe_float(row["cost"]), _safe_int(row["steps"], 0),
        )
        events: list[dict[str, Any]] = []
        for (event_json,) in found:
            try:
                event = json.loads(event_json)
            except ValueError:
                continue
            if isinstance(event, dict):
                events.append(event)
        if by_key:
            published = any(e.get("charge_key") == key for e in events)
        else:
            latest = events[0] if events else {}
            shown = event_cost(latest)
            published = (
                shown is not None and abs(shown - cost) <= 1e-9
                and latest.get("total_tokens") == tokens
                # A ``result`` event names its steps ``step_count``.
                and latest.get("step_count", latest.get("total_steps")) == steps
            )
        if not published:
            stale.append((current, tokens, cost, steps))
        current = _safe_str(row["parent_task_id"])
    owed = False
    if running:
        with _rw_lock.read_lock():
            owed = _get_db().execute(
                "SELECT 1 FROM remote_charges WHERE task_id = ? AND parent_task_id = ? LIMIT 1",
                (key, running),
            ).fetchone() is not None
    return stale, running, owed


def _add_late_usage_locked(
    db: sqlite3.Connection, task_id: str, tokens: int, cost: float, steps: int,
    banked: bool = False, key: str = "", origin: str = "",
) -> tuple[list[tuple[str, int, float, int]], str, bool]:
    """The walk and the updates of :func:`_add_late_task_usage`, in the caller's write transaction.

    Each finished row's share is also retained as a settled
    ``remote_charges`` row of that row: its totals hold the spend, but
    its ledger never did, so a later absolute snapshot of the ledger
    (a second final save, a repeated finalization) would erase it;
    such a save settles the retained charges again instead
    (:func:`_save_task_extra_locked`, :func:`_settle_remote_charges`).
    Not retained: the share of *task_id*'s own row when the spend is
    *banked* on its ledger already, which every later snapshot of that
    ledger carries (its finished ancestors' ledgers never did: their
    shares are retained).

    A row of the chain that is sealed away under its user's key (the
    private package's history vault) is not in the history: the vault
    keeps what the walk still carries, in this transaction, and goes
    on with the walk from that row when it is back
    (``history_vault.keep_charge``), naming the row the spend was for
    as *origin*.  The daemon has loaded the vault long before a task
    thread asks for it here.

    Args:
        db: The connection holding the write transaction.
        task_id: Primary key of the ``task_history`` row the spend is for.
        tokens: Tokens to add.
        cost: USD to add.
        steps: Steps to add.
        banked: As :func:`_add_late_task_usage` takes it.
        key: The key a retained charge carries in place of *task_id*
            (:func:`_add_keyed_task_usage`), or ``""``.
        origin: The row the spend was for, where the walk goes on
            from *task_id*, a row above it; ``""`` where *task_id* is
            that row.

    Returns:
        ``(updated, running, kept)``: the first two as
        :func:`_add_late_task_usage` returns them, and whether the
        charge is kept for *task_id*'s own row, which is sealed away.
    """
    origin = origin or task_id
    updated: list[tuple[str, int, float, int]] = []
    seen: set[str] = set()
    current = task_id
    while current and current not in seen:
        seen.add(current)
        row = db.execute(
            f"SELECT {_FINISHED_COLUMNS}, parent_task_id FROM task_history WHERE id = ?",
            (current,),
        ).fetchone()
        if row is None:
            vault = singularity.module("multiuser.history_vault")
            kept = vault is not None and vault.keep_charge(
                db, current, origin, key, tokens, cost, steps, banked,
            )
            return updated, "", bool(kept) and current == task_id
        if not _is_finished(row):
            return updated, current, False
        totals = _add_usage_locked(db, current, tokens, cost, steps)
        if totals is not None:  # pragma: no branch — row read just above
            updated.append((current, *totals))
            if not (banked and current == task_id):
                db.execute(
                    "INSERT INTO remote_charges (task_id, parent_task_id, cost, tokens, steps, "
                    "settled) VALUES (?, ?, ?, ?, ?, 1)",
                    (key or origin, current, float(cost), int(tokens), int(steps)),
                )
        current = _safe_str(row["parent_task_id"])
    return updated, "", False


def _flag_int(value: object) -> int:
    """Coerce a truthy flag to ``1``/``0`` for an INTEGER column.

    Non-finite floats (NaN/Inf) are truthy but store ``0``, matching
    the numeric coercers.
    """
    if isinstance(value, float) and not math.isfinite(value):
        return 0
    try:
        return 1 if value else 0
    except Exception:
        return 0


# ``extra`` key -> (task_history column, coercion to the column's type).
_EXTRA_COL_MAP: dict[str, tuple[str, Callable[[object], object]]] = {
    "model": ("model", _safe_str),
    "work_dir": ("work_dir", _safe_str),
    "version": ("version", _safe_str),
    "tokens": ("tokens", _safe_int),
    "cost": ("cost", _safe_float),
    "steps": ("steps", _safe_int),
    "is_parallel": ("is_parallel", _flag_int),
    "startTs": ("start_ts", _safe_int),
    "endTs": ("end_ts", _safe_int),
    "max_budget": ("max_budget", _safe_float),
    "sea": ("sea", _safe_str),
    "is_cron": ("is_cron", _flag_int),
}


def _save_task_extra(
    extra: dict[str, object],
    task_id: str | None = None,
    *,
    owed_through: int | None = None,
) -> bool:
    """Save extra metadata for a task into typed columns.

    Writes each known key from *extra* to its column in
    ``task_history``.  Unknown keys are silently ignored.  Keys absent
    from *extra* are NOT included in the UPDATE — so the
    ``is_favorite`` flag (set independently by
    :func:`_set_task_favorite`) is automatically preserved.

    The legacy nested ``{"subagent": {"parent_task_id": <uuid>}}``
    payload is translated to a write of the ``parent_task_id`` column
    (only when the payload contains the dotted shape).

    Args:
        extra: Dictionary of metadata to persist.
        task_id: Stable row id to update.
        owed_through: For a snapshot of a ledger that banked the row's
            pending remote charges first (:func:`_pending_remote_charges`):
            the id of the newest one that bank read, ``0`` for none.  A
            row owed a newer charge not marked banked (another process
            recorded it since) is not written: the finalization would
            add that charge to the row alone, past the ledger the run's
            caller folds.  The caller banks it and saves again.

    Returns:
        Whether the row was written (always, without *owed_through*).

    Raises:
        ValueError: When *extra* carries ``is_favorite`` (checked before
            any I/O: the flush, the trajectory scan and the write lock
            are all for a payload this function will write).
    """
    if "is_favorite" in extra:
        raise ValueError(
            "_save_task_extra does not write 'is_favorite'; "
            "use _set_task_favorite() instead"
        )
    _flush_chat_events(task_id if is_task_history_id(task_id) else None)
    db = _get_db()
    finished = _safe_int(extra.get("endTs"), 0) > 0
    scan = _scan_finished_trajectory(db, task_id) if finished else None
    return _write_finished_row(
        db, task_id, scan, _save_task_extra_locked, extra, finished, owed_through
    )


def _save_task_extra_locked(
    db: sqlite3.Connection,
    task_id: str | None,
    scan: tuple[int, bool] | None,
    extra: dict[str, object],
    finished: bool,
    owed_through: int | None,
) -> bool:
    """The UPDATE of :func:`_save_task_extra`, in :func:`_write_finished_row`'s transaction.

    Totals in *extra* are a snapshot of the task's ledger (its final
    saves), which holds the remote charges banked on it and no other:
    the charges' ``settled`` flags are reset to that, so the
    finalization adds the others on top, every time such a snapshot is
    written (:func:`_settle_remote_charges`).

    Args:
        db: The connection holding the write transaction.
        task_id: The row to update.
        scan: The up-to-date :func:`_scan_finished_trajectory` result,
            or ``None``.
        extra: The metadata to persist.
        finished: Whether *extra* carries an ``endTs``: the row's tags
            and its chat's summary are then derived.
        owed_through: As :func:`_save_task_extra` takes it.

    Returns:
        As :func:`_save_task_extra`.
    """
    resolved = _resolve_task_id(db, task_id)
    if resolved is None:
        return True
    if owed_through is not None and db.execute(
        "SELECT 1 FROM remote_charges WHERE parent_task_id = ? AND settled = 0 "
        "AND banked = 0 AND id > ? LIMIT 1",
        (resolved, owed_through),
    ).fetchone():
        return False
    pairs: list[tuple[str, object]] = []
    parent = _extract_parent_task_id(extra)
    if parent:
        pairs.append(("parent_task_id = ?", parent))
    for k, v in extra.items():
        if k in ("parent_task_id", "subagent"):
            continue
        mapping = _EXTRA_COL_MAP.get(k)
        if mapping is None:
            continue
        col, coerce = mapping
        pairs.append((f"{col} = ?", coerce(v)))
    if "cost" in extra:
        pairs.append(("model_costs = ?", _own_model_costs(db, resolved)))
    if not pairs:
        return True
    sets = [s for s, _ in pairs]
    vals = [v for _, v in pairs]
    vals.append(resolved)
    db.execute(
        f"UPDATE task_history SET {', '.join(sets)} WHERE id = ?", vals
    )
    if "cost" in extra:
        db.execute(
            "UPDATE remote_charges SET settled = banked WHERE parent_task_id = ?", (resolved,)
        )
    if finished:
        _finalize_task_metadata(db, resolved, scan)
    return True


def _write_finished_row[T](
    db: sqlite3.Connection,
    task_id: str | None,
    scan: tuple[int, bool] | None,
    write: Callable[..., T],
    *args: object,
) -> T:
    """Run *write* in a write transaction whose secret scan of *task_id* is current.

    *scan* is the :func:`_scan_finished_trajectory` result taken holding
    no lock (``None`` when nothing was scanned: *write* then scans in
    place, or has no verdict to derive).  Inside
    ``_rw_lock.write_lock()`` and ``BEGIN IMMEDIATE`` the scan may have
    been overtaken: a journal replay by another thread or process
    landed between it and the transaction, a whole deferred transcript
    at times.  Those events are never read there, where every reader
    and writer of the daemon and every other process writing
    ``history.db`` would wait for it: the transaction is left with
    nothing written (one indexed read of the newest event id is all it
    cost), the newer events are scanned with both locks free, and the
    transaction retried, until a round is not overtaken.  A finished
    task's events come from a finite journal and a few late usage
    events, so the rounds end; a ``secret`` verdict ends them at once.
    Shared by the finish save (:func:`_save_task_extra`) and the
    refresh after a replay (:func:`_refresh_finished_rows`).

    Args:
        db: The calling thread's connection.
        task_id: The finished row's id.
        scan: The unlocked scan's ``(watermark, verdict)``, or ``None``.
        write: Called as ``write(db, task_id, scan, *args)`` inside
            the transaction, *scan* brought up to date.
        *args: Passed on to *write*.

    Returns:
        What *write* returned.
    """
    while True:
        with _rw_lock.write_lock(), _immediate_txn(db):
            if scan is None or not _scan_overtaken(db, task_id, scan):
                return write(db, task_id, scan, *args)
        scan = _secret_since_scan(db, task_id, scan)


def _scan_overtaken(
    db: sqlite3.Connection, task_id: str | None, scan: tuple[int, bool]
) -> bool:
    """Whether events of *task_id* landed after *scan*'s watermark (one indexed read).

    A ``True`` verdict is never overtaken: no event can clear it.
    """
    last_event, has_secret = scan
    if has_secret:
        return False
    (newest,) = db.execute(
        "SELECT COALESCE(MAX(id), 0) FROM events WHERE task_id = ?", (task_id,)
    ).fetchone()
    return int(newest) > last_event


def _scan_finished_trajectory(
    db: sqlite3.Connection, task_id: str | None
) -> tuple[int, bool] | None:
    """Scan the trajectory of finished task *task_id* for a secret, holding no lock.

    :func:`_save_task_extra` calls this before it takes the write lock
    and its ``BEGIN IMMEDIATE``: the scan reads every persisted event of
    the task (seconds for a long one), and under those locks it stalled
    every reader and writer of the daemon and every other process
    writing ``history.db``.  A WAL reader needs neither lock.

    The id of the task's newest event is read BEFORE the scan
    (:func:`scan_trajectory`): an
    event committed after it (a journal replay by another thread or
    process landing between this scan and the save's transaction) has
    a greater id, and :func:`_write_finished_row` scans those newer
    events, holding no lock either, before the verdict is written, so
    no verdict missed an event.

    Args:
        db: The calling thread's connection.
        task_id: The finished row's id.

    Returns:
        The newest event id before the scan and the scan's verdict
        (:func:`scan_trajectory`), or ``None`` when no
        row has the id (the save then finds none either, or scans under
        its lock should the row appear in between).
    """
    if not is_task_history_id(task_id):
        return None
    row = db.execute(
        "SELECT task, result FROM task_history WHERE id = ?", (task_id,)
    ).fetchone()
    if row is None:
        return None
    return scan_trajectory(db, task_id, row["task"], row["result"])


def _secret_since_scan(
    db: sqlite3.Connection, task_id: str | None, scan: tuple[int, bool]
) -> tuple[int, bool]:
    """Extend a :func:`_scan_finished_trajectory` result over the events committed since.

    Only the events above *scan*'s watermark are read, up to the newest
    id read first (the next round covers what lands meanwhile).  Called
    holding no lock by :func:`_write_finished_row`'s rounds, never
    inside a transaction: a replay can land any number of events
    between a scan and the write, and reading them under the locks
    would stall every reader and writer for as long as they take.

    Args:
        db: The calling thread's connection.
        task_id: The finished row's id.
        scan: The ``(watermark, verdict)`` so far.

    Returns:
        The ``(watermark, verdict)`` covering the newer events; *scan*
        itself when there are none or the verdict is already ``True``.
    """
    last_event, has_secret = scan
    if has_secret:
        return scan
    (newest,) = db.execute(
        "SELECT COALESCE(MAX(id), 0) FROM events WHERE task_id = ?", (task_id,)
    ).fetchone()
    if int(newest) <= last_event:
        return scan
    newer = db.execute(
        "SELECT event_json FROM events WHERE task_id = ? AND id > ? AND id <= ? "
        "ORDER BY seq, id",
        (task_id, last_event, newest),
    )
    return int(newest), has_secret_value(str(ev[0] or "") for ev in newer)


def _charge_recorded(db: sqlite3.Connection, task_id: str, key: str) -> bool:
    """Whether a charge record (:func:`_record_model_charge`) with *key* exists under *task_id*."""
    return db.execute(
        "SELECT 1 FROM events WHERE task_id = ? AND event_json LIKE '%\"gate_stage\"%' "
        "AND json_valid(event_json) AND json_extract(event_json, '$.type') = 'gate_stage' "
        "AND json_extract(event_json, '$.stage') = 'charge' "
        "AND json_extract(event_json, '$.key') = ? LIMIT 1",
        (task_id, key),
    ).fetchone() is not None


def _charge_key(event_json: str) -> str | None:
    """The key of a charge record of :func:`_record_model_charge`; ``None`` for any other event.

    A text that cannot be decoded, whatever decoding it raises (a
    number past the int conversion limit is a plain ``ValueError``,
    one nested too deep a ``RecursionError``), is no charge record:
    raising on it failed its batch at every write and replay.
    """
    if '"gate_stage"' not in event_json:
        return None
    try:
        event = json.loads(event_json)
    except (ValueError, TypeError, RecursionError):
        return None
    if not isinstance(event, dict) or event.get("stage") != "charge":
        return None
    key = event.get("key")
    return key if isinstance(key, str) and key else None


def _own_model_costs(db: sqlite3.Connection, task_id: str) -> str:
    """Sum the task's own ``llm_call`` events per model, as JSON.

    Every billed LLM call of a task persists one ``llm_call`` event under
    the task's own id (a sub-agent's calls sit under the sub-agent's id),
    carrying the model that served it, its USD cost and its token
    counts.  The Spend panel splits a task's own spend by this record, so
    a task that switched models with ``set_model`` is not filed entirely
    under the model it was launched with.  A model call made for the task
    outside its agent loop (the commit message, a ``talk`` synthesis,
    a ``decide`` call) emits no ``llm_call``; the
    ``gate_stage`` record each such charge leaves (``stage`` ``charge``,
    with ``model``, ``cost_usd`` and ``tokens``, see
    :func:`_record_model_charge`) is counted under its model the same way:
    one with a cost, and one that cost nothing but used tokens (a free
    model), as a free ``llm_call`` is.  A record with neither moves
    nothing, and a cost below zero counts as none.
    A row that is not JSON (a damaged block, a hand-edited database) is
    left out: ``json_extract`` raises on it, and that failed the task's
    final save.

    Args:
        db: The connection (inside the caller's transaction).
        task_id: The ``task_history`` row id.

    Returns:
        ``{"model": [cost, tokens], ...}`` as JSON, or ``""`` when the
        task has neither record.
    """
    rows = db.execute(
        "SELECT json_extract(event_json, '$.model') AS m, "
        "SUM(json_extract(event_json, '$.cost')) AS c, "
        "SUM(COALESCE(json_extract(event_json, '$.input_tokens'), 0)"
        " + COALESCE(json_extract(event_json, '$.output_tokens'), 0)"
        " + COALESCE(json_extract(event_json, '$.cache_read'), 0)"
        " + COALESCE(json_extract(event_json, '$.cache_write'), 0)) AS t "
        "FROM events WHERE task_id = ? AND event_json LIKE '%\"llm_call\"%' "
        "AND json_valid(event_json) "
        "AND json_extract(event_json, '$.type') = 'llm_call' GROUP BY m",
        (task_id,),
    ).fetchall()
    rows += db.execute(
        "SELECT json_extract(event_json, '$.model') AS m, "
        "SUM(MAX(COALESCE(json_extract(event_json, '$.cost_usd'), 0), 0)) AS c, "
        "SUM(COALESCE(json_extract(event_json, '$.tokens'), 0)) AS t "
        "FROM events WHERE task_id = ? AND event_json LIKE '%\"gate_stage\"%' "
        "AND json_valid(event_json) "
        "AND json_extract(event_json, '$.type') = 'gate_stage' "
        "AND json_extract(event_json, '$.stage') = 'charge' "
        "AND (json_extract(event_json, '$.cost_usd') > 0"
        " OR json_extract(event_json, '$.tokens') > 0) GROUP BY m",
        (task_id,),
    ).fetchall()
    if not rows:
        return ""
    sums: dict[str, list[float | int]] = {}
    for r in rows:
        entry = sums.setdefault(str(r[0] or "unknown"), [0.0, 0])
        entry[0] = float(entry[0]) + float(r[1] or 0.0)
        entry[1] = int(entry[1]) + int(r[2] or 0)
    return json.dumps(sums)


def _record_model_charge(task_id: str, model: str, cost: float, tokens: int, key: str) -> None:
    """Record under *task_id* that a model call on *model* outside its agent loop was charged to it.

    The commit message, a ``talk`` synthesis or a ``decide`` call
    emits no ``llm_call``: this
    ``gate_stage`` record (``stage`` ``charge``) is what files its *cost*
    and *tokens* under *model* in the row's split by model
    (:func:`_own_model_costs`).  Written as the spend is charged, so a
    call a Stop ended is recorded too.  A row already finished (the
    charge landed after its final save) has its split refreshed now;
    an unfinished row's final save computes it.

    Idempotent by *key*: a record already persisted (or queued) under
    the row with the same key is not written again, so a caller may
    retry a recording a Stop cut short; the finished row's split is
    refreshed either way.  A copy the database refused and the journal
    still holds (its replay deferred behind a peer's lock) is not seen
    here; the event writer drops the later copy when it inserts it
    (:func:`_write_event_batch_locked`).

    Args:
        task_id: The run's persisted row id.
        model: The model the call ran on.
        cost: The call's spend in USD.
        tokens: Its tokens.
        key: The charge's key, unique to the charge.
    """
    # A task whose chat was archived gets its record where its row is: here.
    _bring_back(task_id=task_id)
    _flush_chat_events(task_id)
    db = _get_db()
    with _rw_lock.read_lock():
        recorded = _charge_recorded(db, task_id, key)
    if not recorded:
        _append_chat_event({
            "type": "gate_stage", "stage": "charge", "seconds": 0.0, "outcome": "charged",
            "model": model, "cost_usd": cost, "tokens": tokens, "key": key,
            "taskId": task_id, "ts": int(time.time() * 1000),
        }, task_id=task_id)
    with _rw_lock.write_lock(), _immediate_txn(db):
        resolved = _resolve_task_id(db, task_id)
        if resolved is None:
            return
        row = db.execute("SELECT end_ts FROM task_history WHERE id = ?", (resolved,)).fetchone()
        if row is not None and _safe_int(row["end_ts"], 0):
            db.execute("UPDATE task_history SET model_costs = ? WHERE id = ?",
                       (_own_model_costs(db, resolved), resolved))


def _finalize_task_metadata(
    db: sqlite3.Connection, task_id: str, scan: tuple[int, bool] | None = None
) -> None:
    """Derive the finished task's ``tags`` and refresh its chat's summary row.

    Called inside :func:`_save_task_extra`'s transaction once the row
    carries an ``endTs`` (and by the replay refresh and the orphan
    sweep): the late remote spend the row owes is settled into its
    totals (:func:`_settle_remote_charges`), the result
    (``_save_task_result`` runs first) decides the ``failed`` tag, the
    persisted events decide whether the trajectory holds a secret
    (``secret`` tag), and a listable (non-sub-agent) task refreshes the
    ``chat_summaries`` row of its chat.

    Args:
        db: The connection holding the write transaction.
        task_id: The finished row's id.
        scan: The :func:`_scan_finished_trajectory` result
            :func:`_write_finished_row` brought up to date before this
            transaction (its verdict covers every event of the task,
            so no event is read here); ``None`` scans the events here.
            The row's task and result are scanned here either way: a
            save since the scan (``_save_task_result``) changes them
            without an event for the scan's watermark to show.
    """
    row = db.execute(
        "SELECT task, result, success, chat_id, parent_task_id "
        "FROM task_history WHERE id = ?",
        (task_id,),
    ).fetchone()
    if row is None:
        return
    _settle_remote_charges(db, task_id)
    has_secret = None if scan is None else (
        scan[1] or has_secret_value((str(row["task"] or ""), str(row["result"] or "")))
    )
    write_task_tags(db, task_id, row, has_secret)
    if not row["parent_task_id"] and row["chat_id"]:
        upsert_chat_summary(db, _safe_str(row["chat_id"]))


def _chat_summaries(chat_ids: list[str]) -> dict[str, dict[str, object]]:
    """Return the ``chat_summaries`` rows of *chat_ids*. Thread-safe.

    Args:
        chat_ids: Chat session ids to look up; empty ids are skipped.

    Returns:
        Mapping of chat id to ``{"summary": str, "last_launched": int,
        "last_finished": int, "is_favorite": bool, "is_pinned": bool}``
        (instants in epoch ms; ``last_finished`` is 0 while the newest
        task runs); ``summary`` is the title the user typed in the
        CHATS panel when there is one, else the computed one,
        ``is_favorite`` the star the user gave the chat there and
        ``is_pinned`` its pin.  Chats without a row are absent.
    """
    ids = sorted({c for c in chat_ids if c})
    if not ids:
        return {}
    db = _get_db()
    placeholders = ",".join("?" * len(ids))
    # One SELECT, no ``_rw_lock``: see the module docstring.
    rows = db.execute(
        "SELECT chat_id, summary, last_launched, last_finished, user_summary, "
        f"is_favorite, is_pinned FROM chat_summaries WHERE chat_id IN ({placeholders})",
        ids,
    ).fetchall()
    return {
        _safe_str(r["chat_id"]): {
            "summary": _safe_str(r["user_summary"]) or _safe_str(r["summary"]),
            "last_launched": _safe_int(r["last_launched"], 0),
            "last_finished": _safe_int(r["last_finished"], 0),
            "is_favorite": bool(r["is_favorite"]),
            "is_pinned": bool(r["is_pinned"]),
        }
        for r in rows
    }


def task_end_ms(task_id: str) -> int:
    """Return when task *task_id*'s row was finished, in epoch milliseconds. Thread-safe.

    The row's ``end_ts``: 0 while the task runs (or when the row is
    missing).  A caller deciding whether a final save already committed
    reads it under ``TASK_USAGE_LOCK``, which every finishing write and
    late add to the row also takes.

    Args:
        task_id: Primary key of the ``task_history`` row.
    """
    db = _get_db()
    with _rw_lock.read_lock():
        row = db.execute(
            "SELECT end_ts FROM task_history WHERE id = ?", (task_id,),
        ).fetchone()
    return 0 if row is None else _safe_int(row["end_ts"], 0)


def task_chat_id(task_id: str, visible: _RowFilter = _EVERY_ROW) -> str:
    """Return the id of the chat task *task_id* is in. Thread-safe.

    Args:
        task_id: Primary key of the ``task_history`` row.
        visible: Only a task this filter keeps: one the asker may see
            (``access.visible_tasks_sql``).

    Returns:
        The row's ``chat_id``; ``""`` when the row is missing (the task
        was deleted, with its chat or alone), is none *visible* keeps,
        or names no chat.
    """
    db = _get_db()
    with _rw_lock.read_lock():
        row = db.execute(
            f"SELECT chat_id FROM task_history WHERE id = ? {visible[0]}",
            (task_id, *visible[1]),
        ).fetchone()
    return "" if row is None else _safe_str(row["chat_id"])


def task_start_ms(task_id: str) -> int:
    """Return when task *task_id* started, in epoch milliseconds. Thread-safe.

    The row's ``start_ts``, or its insertion ``timestamp`` for a legacy
    row (:func:`launch_ms`).  Every run — each ``<task>`` block of a
    sequential submission, each ``run_parallel`` child — allocates its
    own row with its own start, so this dates the run itself.

    Args:
        task_id: Primary key of the ``task_history`` row.

    Returns:
        The launch instant, or 0 when the row is missing or carries no
        usable time.
    """
    db = _get_db()
    with _rw_lock.read_lock():
        row = db.execute(
            "SELECT start_ts, timestamp FROM task_history WHERE id = ?", (task_id,),
        ).fetchone()
    if row is None:
        return 0
    return launch_ms(row["start_ts"], row["timestamp"])


def _set_chat_summary(chat_id: str, summary: str) -> bool:
    """Store *summary* as the title the user gave chat *chat_id*.

    The text replaces the computed summary in the CHATS panel from now
    on, whatever tasks the chat runs later; an empty *summary* drops the
    user's title and the computed one shows again.  A chat that has no
    ``chat_summaries`` row yet (no finished task) gets one.

    Args:
        chat_id: The chat session id.
        summary: The user's title, whitespace-trimmed by the caller.

    Returns:
        True when a row was written, False for an empty *chat_id*.
    """
    if not chat_id:
        return False
    db = _get_db()
    with _rw_lock.write_lock():
        db.execute(
            "INSERT INTO chat_summaries (chat_id, user_summary) VALUES (?, ?) "
            "ON CONFLICT(chat_id) DO UPDATE SET user_summary = excluded.user_summary",
            (chat_id, summary),
        )
    return True


def _set_chat_flag(chat_id: str, column: str, value: bool) -> bool:
    """Write *column*, a flag the user sets on chat *chat_id* in the CHATS panel.

    The flag is the chat's own, whatever its tasks carry
    (:func:`_set_task_flag`), and stays through every recompute of the
    chat's row.  A chat that has no ``chat_summaries`` row yet (no
    finished task) gets one, as in :func:`_set_chat_summary`.

    Args:
        chat_id: The chat session id.
        column: ``"is_favorite"`` or ``"is_pinned"``.
        value: New value for the flag.

    Returns:
        True when a row was written, False for an empty *chat_id*.
    """
    if not chat_id:
        return False
    db = _get_db()
    with _rw_lock.write_lock():
        db.execute(
            f"INSERT INTO chat_summaries (chat_id, {column}) VALUES (?, ?) "
            f"ON CONFLICT(chat_id) DO UPDATE SET {column} = excluded.{column}",
            (chat_id, 1 if value else 0),
        )
    return True


def _set_chat_favorite(chat_id: str, is_favorite: bool) -> bool:
    """Set the ``is_favorite`` flag of chat *chat_id*: its star in the CHATS panel.

    Args:
        chat_id: The chat session id.
        is_favorite: New value for the ``is_favorite`` flag.

    Returns:
        True when a row was written, False for an empty *chat_id*
        (:func:`_set_chat_flag`).
    """
    return _set_chat_flag(chat_id, "is_favorite", is_favorite)


def _set_chat_pinned(chat_id: str, is_pinned: bool) -> bool:
    """Set the ``is_pinned`` flag of chat *chat_id*: its pin in the CHATS panel.

    Every task of a pinned chat is listed right after the running ones
    (:func:`_history_order_sql`).

    Args:
        chat_id: The chat session id.
        is_pinned: New value for the ``is_pinned`` flag.

    Returns:
        True when a row was written, False for an empty *chat_id*
        (:func:`_set_chat_flag`).
    """
    return _set_chat_flag(chat_id, "is_pinned", is_pinned)


def _project_row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    """Return a ``projects`` row in the shape the ``projects`` event carries.

    Args:
        row: A row of the ``projects`` table.

    Returns:
        ``{"id", "name", "description", "settings", "isPinned",
        "createdAt", "updatedAt"}``; ``settings`` is the stored JSON
        object, ``{}`` when the text is not one.
    """
    try:
        settings = json.loads(_safe_str(row["settings"]) or "{}")
    except ValueError:
        settings = {}
    return {
        "id": _safe_str(row["id"]),
        "name": _safe_str(row["name"]),
        "description": _safe_str(row["description"]),
        "settings": settings if isinstance(settings, dict) else {},
        "isPinned": bool(row["is_pinned"]),
        "createdAt": _safe_float(row["created_at"]),
        "updatedAt": _safe_float(row["updated_at"]),
    }


def _list_projects(visible: _RowFilter = _EVERY_ROW) -> list[dict[str, Any]]:
    """Return every project, oldest first. Thread-safe.

    Args:
        visible: Only the projects this filter keeps: those the asker
            may see (``access.visible_projects_sql``).

    Returns:
        The projects in the shape of :func:`_project_row_to_dict`,
        ordered by creation time, then id.
    """
    db = _get_db()
    with _rw_lock.read_lock():
        rows = db.execute(
            f"SELECT * FROM projects WHERE 1 {visible[0]}ORDER BY created_at ASC, id ASC",
            tuple(visible[1]),
        ).fetchall()
    return [_project_row_to_dict(r) for r in rows]


def _get_project(project_id: str) -> dict[str, Any] | None:
    """Return project *project_id*, or ``None`` when there is none. Thread-safe.

    Args:
        project_id: The project's id; ``""`` names no project.

    Returns:
        The project in the shape of :func:`_project_row_to_dict`.
    """
    if not project_id:
        return None
    db = _get_db()
    with _rw_lock.read_lock():
        row = db.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
    return None if row is None else _project_row_to_dict(row)


def _make_db_private() -> None:
    """Make the database file and its sidecars readable by their owner only.

    Called before a project's API keys are written: they must be no more
    readable than the key store (``api_keys.env``, mode 0600).  SQLite
    gives a ``-wal`` or ``-shm`` it creates later the mode of the
    database file, so all three stay private from here on.
    """
    for suffix in ("", "-wal", "-shm"):
        try:
            os.chmod(f"{_DB_PATH}{suffix}", 0o600)
        except OSError:  # no such sidecar, or a file of another owner
            pass


def _project_with_changes(
    stored: dict[str, Any],
    name: str,
    description: str,
    settings: dict[str, Any] | None,
    changed: list[Any],
) -> tuple[str, str, dict[str, Any] | None]:
    """Return the name, description and settings project *stored* has once a save changed some.

    Args:
        stored: The project as stored (:func:`_project_row_to_dict`).
        name: The name the save carries.
        description: The description the save carries.
        settings: The settings the save carries; ``None`` for none.
        changed: What the save changes: ``"name"``, ``"description"``,
            ``"settings.<key>"`` for a setting and ``"api_keys.<NAME>"``
            for an API key.  A setting or a key it names and does not
            carry is the project's no longer; an entry that is none of
            these names nothing.

    Returns:
        *name* and *description* where named, else the stored ones,
        and the stored settings with the named ones as *settings* has
        them; ``None`` for the settings of a save that carries none.
        Stored settings that still have ``victory_sound``, the one box
        there was for both chat sounds, get the two it stands for in
        its place when the save names one of them: left there, it
        would speak again for a sound the save drops.
    """
    if "name" not in changed:
        name = stored["name"]
    if "description" not in changed:
        description = stored["description"]
    if settings is None:
        return name, description, None
    merged = dict(stored["settings"])
    sounds = ("send_sound", "finish_sound")
    if "victory_sound" in merged and any(f"settings.{sound}" in changed for sound in sounds):
        both = merged.pop("victory_sound")
        for sound in sounds:
            merged.setdefault(sound, both)
    keys = merged.pop("api_keys", None)
    keys = dict(keys) if isinstance(keys, dict) else {}
    groups = {"settings": (merged, settings), "api_keys": (keys, settings.get("api_keys", {}))}
    for entry in changed:
        group, _, key = str(entry).partition(".")
        # The keys are named one by one: as a setting they would all go at once.
        if group not in groups or key == "api_keys":
            continue
        kept, carried = groups[group]
        if key in carried:
            kept[key] = carried[key]
        else:
            kept.pop(key, None)
    if keys:
        merged["api_keys"] = keys
    return name, description, merged


def _save_project(
    project_id: str,
    name: str,
    description: str,
    settings: dict[str, Any] | None,
    is_pinned: bool | None = None,
    user: str = "",
    changed: list[Any] | None = None,
) -> str:
    """Create a project, or replace the name, description and settings of one.

    Args:
        project_id: The project to update; ``""`` creates a new one.
        name: The project's name.
        description: The project's description.
        settings: What the project overrides (replaces the stored
            object; nothing is merged unless *changed* says what to
            write).  ``None`` leaves the settings of an existing
            project alone, whichever process saved them last (they
            are not read and written back), and creates a new one
            with none.
        is_pinned: The project's pin; ``None`` leaves the pin of an
            existing project alone and creates a new one unpinned.
        user: Who creates the project (``""`` = the owner of the
            machine): a new project is theirs.  An existing project
            stays its creator's, whoever saves it.
        changed: What of an existing project this save changes
            (:func:`_project_with_changes`): the rest stays as the row
            has it when the save is written, whichever page or
            process saved it last.  A page sends the fields its user
            left alone from a copy of the project that may be older
            than the row.  ``None`` replaces the three as given.

    Returns:
        The id of the project written, or ``""`` when *project_id*
        names no project.
    """
    db = _get_db()
    now = time.time()
    if settings and settings.get("api_keys"):
        _make_db_private()
    with _rw_lock.write_lock(), _immediate_txn(db):
        if not project_id:
            project_id = uuid.uuid4().hex
            db.execute(
                "INSERT INTO projects (id, name, description, settings, is_pinned, "
                "created_at, updated_at, user) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    project_id, name, description, json.dumps(settings or {}, sort_keys=True),
                    1 if is_pinned else 0, now, now, user,
                ),
            )
            return project_id
        if changed is not None:
            row = db.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
            if row is None:
                return ""
            name, description, settings = _project_with_changes(
                _project_row_to_dict(row), name, description, settings, changed,
            )
        updated = db.execute(
            "UPDATE projects SET name = ?, description = ?, settings = COALESCE(?, settings), "
            "updated_at = ?, is_pinned = COALESCE(?, is_pinned) WHERE id = ?",
            (
                name, description,
                None if settings is None else json.dumps(settings, sort_keys=True), now,
                None if is_pinned is None else int(is_pinned), project_id,
            ),
        ).rowcount
    return project_id if updated else ""


def _set_project_pinned(project_id: str, is_pinned: bool) -> bool:
    """Set the pin of project *project_id*: its place in the Pinned section.

    Args:
        project_id: The project's id.
        is_pinned: New value for the ``is_pinned`` flag.

    Returns:
        True when the project exists.
    """
    db = _get_db()
    with _rw_lock.write_lock():
        updated = db.execute(
            "UPDATE projects SET is_pinned = ? WHERE id = ?", (int(is_pinned), project_id),
        ).rowcount
    return bool(updated)


def _delete_project(project_id: str) -> bool:
    """Delete project *project_id* and take its chats out of it.

    The chats and their tasks stay; they are in no project afterwards.
    What the project was shared with whom (``shares``) goes with it.

    Args:
        project_id: The project's id.

    Returns:
        True when a project was deleted.
    """
    db = _get_db()
    with _rw_lock.write_lock(), _immediate_txn(db):
        removed = db.execute("DELETE FROM projects WHERE id = ?", (project_id,)).rowcount
        db.execute(
            "UPDATE chat_summaries SET project_id = '' WHERE project_id = ?", (project_id,),
        )
        db.execute(
            "DELETE FROM shares WHERE kind = 'project' AND object_id = ?", (project_id,),
        )
    return bool(removed)


def _chat_project(chat_id: str) -> str:
    """Return the id of the project chat *chat_id* is in. Thread-safe.

    Args:
        chat_id: The chat session id.

    Returns:
        The project's id, or ``""`` when the chat is in none.
    """
    if not chat_id:
        return ""
    db = _get_db()
    with _rw_lock.read_lock():
        row = db.execute(
            "SELECT project_id FROM chat_summaries WHERE chat_id = ?", (chat_id,),
        ).fetchone()
    return "" if row is None else _safe_str(row["project_id"])


def _chat_projects(
    visible: _RowFilter = _EVERY_ROW, chat_ids: Collection[str] | None = None,
) -> dict[str, str]:
    """Return the project of every chat that is in one. Thread-safe.

    Args:
        visible: Only the chats of the projects this filter keeps:
            those the asker may see (``access.visible_projects_sql``).
        chat_ids: When given, only these chats.

    Returns:
        Mapping of chat id to project id.
    """
    sql = "SELECT chat_id, project_id FROM chat_summaries WHERE COALESCE(project_id, '') != '' "
    params: list[object] = []
    if chat_ids is not None:
        sql += f"AND chat_id IN ({','.join('?' * len(chat_ids))}) "
        params += chat_ids
    if visible[0]:
        sql += f"AND project_id IN (SELECT id FROM projects WHERE 1 {visible[0]})"
        params += visible[1]
    # One SELECT, no ``_rw_lock``: see the module docstring.
    rows = _get_db().execute(sql, params).fetchall()
    return {_safe_str(r["chat_id"]): _safe_str(r["project_id"]) for r in rows}


def _project_owners(project_ids: Collection[str]) -> dict[str, str]:
    """Return who created each project of *project_ids*: whose it is. Thread-safe.

    Args:
        project_ids: The projects to look up.

    Returns:
        Mapping of project id to its ``user`` (``""`` = the owner of the
        machine); an id that names no project is absent.
    """
    ids = sorted({project_id for project_id in project_ids if project_id})
    if not ids:
        return {}
    # One SELECT, no ``_rw_lock``: see the module docstring.
    rows = _get_db().execute(
        f"SELECT id, user FROM projects WHERE id IN ({','.join('?' * len(ids))})", ids,
    ).fetchall()
    return {_safe_str(r["id"]): _safe_str(r["user"]) for r in rows}


def _chat_owners(chat_ids: Collection[str]) -> dict[str, str]:
    """Return whose each chat of *chat_ids* is. Thread-safe.

    The chat's ``chat_owners`` row, written with its first task
    (:func:`_add_task`).  A chat that has tasks and no row (a program
    from before the table wrote them into this database) is the user's
    of its oldest task, one that is no sub-agent's when it has such a
    task: what the row would have said.  The tasks of a chat nobody
    used for a month lie in the archive
    (:mod:`~kiss.agents.sorcar.history_archive`), which leaves the row
    here; a chat without one is looked for there by the same rule (a
    database put in place of this one brings no row of a chat it holds
    no task of), and so is not taken for one nobody has started.

    Takes no ``_rw_lock`` (see the module docstring).  Not to be called
    inside a transaction: SQLite refuses the ``BEGIN``.

    Args:
        chat_ids: The chats to look up.

    Returns:
        Mapping of chat id to the owner's ``user`` (``""`` = the owner
        of the machine); a chat that has neither a row nor a task, which
        is nobody's yet, is absent.
    """
    ids = sorted({chat_id for chat_id in chat_ids if chat_id})
    if not ids:
        return {}
    owners = _chat_owners_in(_get_db(), ids)
    unknown = [chat_id for chat_id in ids if chat_id not in owners]
    # Inside a view of the archive the tasks just read were the archive's.
    if unknown and getattr(_thread_local, "archive_view", None) is None:
        owners.update(_archived_chat_owners(unknown))
    return owners


def _archived_chat_owners(ids: list[str]) -> dict[str, str]:
    """Return whose each chat of *ids* is by the tasks the archive holds of it. Thread-safe.

    For the chats the live database has neither a row nor a task of.
    One that was brought back since the live database was read is in
    neither place as read, so what the archive does not know is looked
    up in the live database once more: a chat is moved by copying it
    before it is deleted where it was, and is in one of the two then.

    Args:
        ids: The chats to look up.

    Returns:
        As :func:`_chat_owners`.  An archive that cannot be read says
        nothing (logged): no chat can be opened out of it either.
    """
    from kiss.agents.sorcar import history_archive

    owners: dict[str, str] = {}
    try:
        with history_archive.archive_view() as view:
            if view is not None:
                owners = _chat_owners_in(view, ids)
    except sqlite3.Error:
        logger.warning("could not look for whose a chat is in the archive", exc_info=True)
    # Also where no archive was found: one that held the chat a moment ago may be gone,
    # every chat of it brought back (``history_archive.restore_everything``).
    moved = [chat_id for chat_id in ids if chat_id not in owners]
    if moved:
        owners.update(_chat_owners_in(_get_db(), moved))
    return owners


def _chat_owners_in(db: sqlite3.Connection, ids: list[str]) -> dict[str, str]:
    """Return whose each chat of *ids* is as *db* shows it.

    The rows and the tasks of the chats that have none are one
    snapshot: a deferred transaction, begun and ended in this frame as
    in :func:`_spend_snapshot`.

    Args:
        db: The connection of this thread (:func:`_get_db`), or a view
            of the archive (``history_archive.archive_view``).
        ids: The chats to look up.

    Returns:
        As :func:`_chat_owners`.
    """
    try:
        db.execute("BEGIN")
        owners = {
            _safe_str(r["chat_id"]): _safe_str(r["user"])
            for r in db.execute(
                f"SELECT chat_id, user FROM {OWNER_TABLE} "
                f"WHERE chat_id IN ({','.join('?' * len(ids))})",
                ids,
            ).fetchall()
        }
        for chat_id in ids:
            if chat_id in owners:
                continue
            row = db.execute(
                "SELECT user FROM task_history WHERE chat_id = ? "
                f"ORDER BY {NOT_SUBAGENT} DESC, timestamp ASC, rowid ASC LIMIT 1",
                (chat_id,),
            ).fetchone()
            if row is not None:
                owners[chat_id] = _safe_str(row["user"])
        db.execute("COMMIT")
    except BaseException:
        _roll_back_through_stops(db)
        raise
    return owners


def _top_level_task(task_id: str) -> dict[str, str] | None:
    """Return the task at the top of the tree task *task_id* is in. Thread-safe.

    The task itself unless it is a sub-agent's row; then the task that
    dispatched it, or that one's dispatcher, up to the row that has no
    ``parent_task_id``.  A row whose parent is not in this database (it
    ran on another machine) is the top of what is here.

    Takes no ``_rw_lock`` (see the module docstring).  The rows on the
    way up are one snapshot: a deferred transaction, begun and ended
    in this frame as in :func:`_spend_snapshot`.  Not to be called
    inside a transaction: SQLite refuses the ``BEGIN``.

    Args:
        task_id: A ``task_history`` row id.

    Returns:
        ``{"id", "chat_id", "user"}`` of that row, or ``None`` when
        *task_id* names no row.
    """
    top: sqlite3.Row | None = None
    seen: set[str] = set()
    db = _get_db()
    try:
        db.execute("BEGIN")
        while task_id and task_id not in seen:
            seen.add(task_id)
            row = db.execute(
                "SELECT id, chat_id, user, parent_task_id FROM task_history WHERE id = ?",
                (task_id,),
            ).fetchone()
            if row is None:
                break
            top = row
            task_id = _safe_str(row["parent_task_id"])
        db.execute("COMMIT")
    except BaseException:
        _roll_back_through_stops(db)
        raise
    if top is None:
        return None
    return {key: _safe_str(top[key]) for key in ("id", "chat_id", "user")}


def _set_chat_project(chat_id: str, project_id: str) -> bool:
    """Put chat *chat_id* in project *project_id*, or in none.

    The membership is the chat's own and stays through every recompute
    of its row, like its star and its pin (:func:`_set_chat_flag`); a
    chat that has no ``chat_summaries`` row yet gets one.

    Args:
        chat_id: The chat session id.
        project_id: The project's id; ``""`` takes the chat out of its
            project.

    Returns:
        True when the chat's project changed, False when it was that
        one already (or *chat_id* is empty).

    Raises:
        LookupError: *project_id* is not empty and names no project.
    """
    if not chat_id:
        return False
    db = _get_db()
    with _rw_lock.write_lock(), _immediate_txn(db):
        if project_id and db.execute(
            "SELECT 1 FROM projects WHERE id = ?", (project_id,),
        ).fetchone() is None:
            raise LookupError(f"No project {project_id!r}")
        row = db.execute(
            "SELECT project_id FROM chat_summaries WHERE chat_id = ?", (chat_id,),
        ).fetchone()
        if _safe_str(row["project_id"] if row else "") == project_id:
            return False
        db.execute(
            "INSERT INTO chat_summaries (chat_id, project_id) VALUES (?, ?) "
            "ON CONFLICT(chat_id) DO UPDATE SET project_id = excluded.project_id",
            (chat_id, project_id),
        )
    return True


def _task_tree_ids(db: sqlite3.Connection, root_ids: list[str]) -> list[str]:
    """The ids of *root_ids* and every sub-task under them, by ``parent_task_id``."""
    found: list[str] = []
    seen: set[str] = set()
    frontier = [tid for tid in root_ids if tid]
    while frontier:
        batch = [tid for tid in frontier if tid not in seen]
        if not batch:
            break
        seen.update(batch)
        found.extend(batch)
        marks = ",".join("?" * len(batch))
        rows = db.execute(
            f"SELECT id FROM task_history WHERE parent_task_id IN ({marks})", batch
        ).fetchall()
        frontier = [str(row[0]) for row in rows]
    return found


def _chat_tree_ids(db: sqlite3.Connection, chat_id: str) -> list[str]:
    """The ids of chat *chat_id*'s tasks and every sub-task under them."""
    rows = db.execute("SELECT id FROM task_history WHERE chat_id = ?", (chat_id,)).fetchall()
    return _task_tree_ids(db, [str(row["id"]) for row in rows])


class TaskRunningError(Exception):
    """A delete was refused: a task it would remove is still running."""


def _unfinished_owners(db: sqlite3.Connection, task_ids: list[str]) -> set[str]:
    """The ``owner`` of each row of *task_ids* whose task has not ended (``""``: none recorded)."""
    marks = ",".join("?" * len(task_ids))
    rows = db.execute(
        f"SELECT owner, {_FINISHED_COLUMNS} FROM task_history WHERE id IN ({marks})", task_ids
    ).fetchall()
    return {_safe_str(row["owner"]) for row in rows if not _is_finished(row)}


def _idle_owners(task_ids: list[str]) -> set[str]:
    """The owners whose unfinished rows among *task_ids* a delete may remove.

    This process is one: which of its tasks run is its caller's to
    know (the daemon's agent states).  A row that names no owner is
    nobody's to run.  Every other owner must be gone
    (:func:`_owner_is_alive`): a ``kiss`` CLI run or a second daemon on
    the same database is known here by its rows alone, and one that
    lost its row to a delete had its events, its result and its end
    saved nowhere.  The marker probes touch the filesystem, so they are
    made with no lock and no transaction held, as the orphan sweep's
    are; :func:`_delete_task_rows` then tests, in its transaction, that
    the rows it finds unfinished are of these owners.

    Raises:
        TaskRunningError: When an unfinished row is owned by another
            process that is still running.
    """
    db = _get_db()
    with _rw_lock.read_lock():
        owners = _unfinished_owners(db, task_ids)
    state = _owner_state  # one read: another thread may reset the global
    own = state[1] if state is not None else ""
    if any(_owner_is_alive(owner) for owner in owners - {own}):
        raise TaskRunningError
    return owners | {own, ""}


def _delete_task_rows(
    db: sqlite3.Connection,
    task_ids: list[str],
    chat_id: str = "",
    idle_owners: set[str] | None = None,
    gone: list[str] | None = None,
) -> int:
    """Under the write lock: drop *task_ids*, their sub-tasks and their events in one transaction.

    When *chat_id* is set, the chat's tasks are dropped too and its
    ``chat_summaries`` row goes in the same transaction; otherwise the
    rows of the chats the dropped listable tasks belonged to are
    recomputed from the tasks that remain (:func:`upsert_chat_summary`),
    and a chat left with no task is deleted as a chat is.  The sub-tasks
    (and the chat's tasks) are looked up inside the transaction, once
    ``BEGIN IMMEDIATE`` holds the database's write lock: ``_rw_lock``
    orders this process only, and a sub-task another process committed
    while the deletion waited for that lock would otherwise stay behind
    under a parent that is gone.  Given *idle_owners*
    (:func:`_idle_owners`), nothing is dropped when a row found there
    is unfinished and of another owner: its process was not probed, and
    was running when it wrote the row.  The ``remote_subtasks`` records of the
    dropped tasks (their side of the account of sub-agents run on other
    machines) go with them, the ``remote_charges`` they owe, their
    ``swept_tasks`` marks, the
    ``first_pieces`` kept of their transcripts and what was shared of
    them with whom (``shares``; a chat's ``chat_owners`` row too, and
    the messages that wait for its owner, ``write_requests``).  Where
    the machine has several users, a share that let its grantee
    write, in full mode or with ask, and goes with its task ends what
    it allowed, as one that is lowered does.  Each
    deleted id is recorded in
    ``deleted_tasks`` in that transaction too (and the chat in
    ``deleted_chats``), so that the deletion travels to the other
    machines the database is synced with instead of the task coming
    back from them.  Given *gone*, the ids of the chats that were
    deleted (*chat_id*, and each chat left with no task) are appended to
    it once the transaction is committed: only the transaction knows
    which task was a chat's last, another delete may run beside it.

    Returns:
        The number of ``task_history`` rows removed.

    Raises:
        TaskRunningError: When *idle_owners* is given and does not hold
            the owner of every unfinished row.  Nothing was changed.
    """
    removed = 0
    deleted_chats = [chat_id] if chat_id else []
    with _immediate_txn(db):
        if chat_id:
            rows = db.execute(
                "SELECT id FROM task_history WHERE chat_id = ?", (chat_id,)
            ).fetchall()
            task_ids = [*task_ids, *(str(row[0]) for row in rows)]
        task_ids = _task_tree_ids(db, task_ids)
        if idle_owners is not None and not _unfinished_owners(db, task_ids) <= idle_owners:
            raise TaskRunningError
        marks = ",".join("?" * len(task_ids))
        chats: list[str] = []
        if task_ids:
            if not chat_id:
                chats = [
                    _safe_str(row[0]) for row in db.execute(
                        f"SELECT DISTINCT chat_id FROM task_history WHERE id IN ({marks}) "
                        f"AND {NOT_SUBAGENT} AND chat_id != ''",
                        task_ids,
                    ).fetchall()
                ]
            shares = singularity.module("multiuser.shares_store")
            if shares is not None:
                shares.end_follow_up_shares_of(db, task_ids)
            db.execute(f"DELETE FROM events WHERE task_id IN ({marks})", task_ids)
            db.execute(f"DELETE FROM stub_transcripts WHERE task_id IN ({marks})", task_ids)
            db.execute(f"DELETE FROM first_pieces WHERE task_id IN ({marks})", task_ids)
            cursor = db.execute(f"DELETE FROM task_history WHERE id IN ({marks})", task_ids)
            removed = cursor.rowcount or 0
            db.execute(
                f"DELETE FROM remote_subtasks WHERE parent_task_id IN ({marks})", task_ids
            )
            db.execute(
                f"DELETE FROM remote_charges WHERE parent_task_id IN ({marks})", task_ids
            )
            db.execute(f"DELETE FROM swept_tasks WHERE task_id IN ({marks})", task_ids)
            db.execute(
                f"DELETE FROM shares WHERE kind = 'task' AND object_id IN ({marks})", task_ids
            )
            now = time.time()
            db.executemany(
                "INSERT OR REPLACE INTO deleted_tasks (id, deleted_ts) VALUES (?, ?)",
                [(task_id, now) for task_id in task_ids],
            )
        if chat_id:
            _delete_chat_rows(db, chat_id)
        for chat in chats:
            if db.execute(
                "SELECT 1 FROM task_history WHERE chat_id = ? LIMIT 1", (chat,)
            ).fetchone() is None:
                _delete_chat_rows(db, chat)
                deleted_chats.append(chat)
                continue
            db.execute(
                "UPDATE chat_summaries SET summary = '', last_launched = 0, last_finished = 0 "
                "WHERE chat_id = ?",
                (chat,),
            )
            upsert_chat_summary(db, chat)
    locked_call(_caches_lock, _drop_event_caches, set(task_ids))
    if gone is not None:
        gone += deleted_chats
    return removed


def _delete_chat_rows(db: sqlite3.Connection, chat_id: str) -> None:
    """Inside the caller's transaction: drop chat *chat_id*'s own rows and tombstone it.

    Its ``chat_summaries`` row, its owner, its shares and the messages
    that wait for its owner go, and the chat is recorded in
    ``deleted_chats`` so that the deletion travels to synced machines.
    """
    db.execute("DELETE FROM chat_summaries WHERE chat_id = ?", (chat_id,))
    db.execute(f"DELETE FROM {OWNER_TABLE} WHERE chat_id = ?", (chat_id,))
    db.execute("DELETE FROM shares WHERE kind = 'chat' AND object_id = ?", (chat_id,))
    db.execute("DELETE FROM write_requests WHERE chat_id = ?", (chat_id,))
    db.execute(
        "INSERT OR REPLACE INTO deleted_chats (chat_id, deleted_ts) VALUES (?, ?)",
        (chat_id, time.time()),
    )


def _task_tree(task_id: str) -> list[str]:
    """The ids :func:`_delete_task` would remove: *task_id* and its sub-tasks.

    Args:
        task_id: A ``task_history`` row id (``""`` yields ``[]``).
    """
    if not task_id:
        return []
    db = _get_db()
    with _rw_lock.read_lock():
        return _task_tree_ids(db, [task_id])


def _chat_task_tree(chat_id: str) -> list[str]:
    """The ids :func:`_delete_chat` would remove: the chat's tasks and their sub-tasks.

    Args:
        chat_id: The chat session id (``""`` yields ``[]``).
    """
    if not chat_id:
        return []
    db = _get_db()
    with _rw_lock.read_lock():
        return _chat_tree_ids(db, chat_id)


def _delete_task(task_id: str, gone: list[str] | None = None) -> int:
    """Delete task *task_id*, its sub-tasks and all their events from the database.

    Sub-tasks are the rows whose ``parent_task_id`` chain leads to
    *task_id* (a ``run_parallel`` child's trajectory is meaningless
    without its parent).  The chat's ``chat_summaries`` row is
    recomputed from the tasks that remain; a chat left with no task is
    deleted as :func:`_delete_chat` deletes it.

    Args:
        task_id: Primary key of the ``task_history`` row to delete.
        gone: When given, the id of the chat that was deleted with its
            last task is appended to it.

    Returns:
        The number of ``task_history`` rows removed (0 when no such task).

    Raises:
        TaskRunningError: When another process still runs one of the
            tasks (:func:`_idle_owners`).  Nothing was deleted.
    """
    if not task_id:
        return 0
    _bring_back(task_id=task_id)
    _flush_chat_events(task_id)
    idle_owners = _idle_owners(_task_tree(task_id))
    db = _get_db()
    with _rw_lock.write_lock():
        removed = _delete_task_rows(db, [task_id], idle_owners=idle_owners, gone=gone)
    _invalidate_chat_context_cache("")
    return removed


def _delete_chat(chat_id: str, gone: list[str] | None = None) -> int:
    """Delete chat *chat_id*: every task of the chat, their events and its summary.

    Args:
        chat_id: The chat session id.
        gone: When given, *chat_id* is appended to it once the chat is
            deleted.

    Returns:
        The number of ``task_history`` rows removed (0 for an unknown chat).

    Raises:
        TaskRunningError: When another process still runs one of the
            tasks (:func:`_idle_owners`).  Nothing was deleted.
    """
    if not chat_id:
        return 0
    _bring_back(chat_id)
    _flush_chat_events()
    idle_owners = _idle_owners(_chat_task_tree(chat_id))
    db = _get_db()
    with _rw_lock.write_lock():
        removed = _delete_task_rows(db, [], chat_id, idle_owners, gone)
    _invalidate_chat_context_cache(chat_id)
    return removed


#: Queued events, oldest first; ``append`` is one atomic C call, so a Stop
#: injected into the producer lands before it (nothing queued) or after it
#: (queued, will be written), never inside, and the producers keep no
#: count that could go stale.
#: The writer persists the head of the deque in place and pops it only
#: afterwards, so a writer that dies mid-batch leaves the batch for its
#: replacement, and an event is persisted exactly when it has left the
#: deque.  Producers append without ``_pending_cond``: a reader takes a
#: snapshot in one C call (``list(_event_deque)``) or reads the head by
#: index (:func:`_take_batch_locked`) rather than iterating the live
#: deque, which an append would invalidate.
_event_deque: deque[tuple[str, str, float, str]] = deque()
#: Events the writer has popped off ``_event_deque``, counted right after
#: each pop, under ``_pending_cond``.  A flusher waits for the count at
#: which its event has left the deque (:func:`_flush_target`) instead of
#: searching the deque on every tick.  A writer that dies between a pop
#: and its count leaves this behind, never ahead: no flusher is released
#: early, and one the count alone would keep waiting returns once the
#: deque is empty (:func:`_left_the_queue`).
_events_popped = 0
_event_writer_thread: threading.Thread | None = None
_event_writer_lock = threading.RLock()
_event_writer_stop = threading.Event()
_journal_lock = threading.RLock()
#: Serialises the writer's pops and the flushers' reads of ``_event_deque``
#: (always taken through ``locked_call``: task threads receive injected Stops).
_pending_cond = threading.Condition()
_next_seq_cache: dict[str, int] = {}
_marked_has_events: set[str] = set()
_caches_db_key: tuple[str, tuple[int, int] | None] | None = None
_caches_lock = threading.RLock()


def _maybe_reset_caches(
    current_path: str, file_id: tuple[int, int] | None = None,
) -> None:
    """Clear seq/has_events caches when the database is swapped out.

    Triggered both by a ``_DB_PATH`` reassignment (test fixtures) and
    by an on-disk replacement of the SAME pathname (*file_id* — the
    file's ``(st_dev, st_ino)`` — changes): the cached sequence
    counters and has-events marks were seeded from the previous
    database and are meaningless for the new one.  A *file_id* of
    :data:`_FILE_ID_UNKNOWN` (a transient ``stat`` failure) proves
    nothing and leaves the caches alone, exactly as :func:`_get_db`
    leaves its connection alone.
    """
    if file_id is _FILE_ID_UNKNOWN:
        return
    key = (current_path, file_id)
    if _caches_db_key == key:
        return
    if locked_call(_caches_lock, _reset_caches_locked, key):
        _invalidate_chat_context_cache("")


def _reset_caches_locked(key: tuple[str, tuple[int, int] | None]) -> bool:
    """Clear the seq/has_events caches unless *key* is already current.

    The caller holds ``_caches_lock``.

    Returns:
        True when the caches were cleared, False when *key* was current.
    """
    global _caches_db_key
    if _caches_db_key == key:
        return False
    _next_seq_cache.clear()
    _marked_has_events.clear()
    _caches_db_key = key
    return True

_BATCH_MAX = 256
_BATCH_WINDOW_S = 0.020
#: The queue length from which a producer wakes the writer
#: (:func:`_queue_chat_event`): 1 while the writer waits for a first
#: event, ``_BATCH_MAX`` while it waits for its batch to fill, and never
#: while it writes (it looks at the queue again on its own).  Set by the
#: writer under ``_pending_cond``, before it looks at the queue it then
#: waits for; read by the producers after their append, without it.
_writer_wakes_at = 1


def _start_event_writer() -> None:
    """Lazily spawn the background event writer thread (idempotent)."""
    if _event_writer_thread is not None and _event_writer_thread.is_alive():
        return
    locked_call(_event_writer_lock, _start_event_writer_locked)


def _start_event_writer_locked() -> None:
    """Spawn the writer thread unless one is alive; caller holds ``_event_writer_lock``.

    The start runs under :func:`call_without_injection`, so a Stop
    cannot strand the lock of ``Thread.start``'s internal wait; the
    thread is published once started.
    """
    global _event_writer_thread, _event_writer_stop
    if _event_writer_thread is not None and _event_writer_thread.is_alive():
        return
    stop = threading.Event()
    t = threading.Thread(
        target=_event_writer_loop,
        args=(stop,),
        name="kiss-event-writer",
        daemon=True,
    )
    call_without_injection(t.start)
    _event_writer_stop = stop
    _event_writer_thread = t


def _is_published_writer() -> bool:
    """Whether the calling thread is the published writer; caller holds ``_event_writer_lock``."""
    return threading.current_thread() is _event_writer_thread


def _event_writer_loop(stop: threading.Event) -> None:
    """Drain the event queue in batches and persist them.

    The queue's retained head has one consumer: a thread whose starter
    a Stop cut before publishing it returns without taking a batch (the
    starter holds ``_event_writer_lock`` until it has published).

    Args:
        stop: This writer's private stop event (set by
            ``_stop_event_writer``); private so a concurrent
            ``_start_event_writer`` can never un-stop it.
    """
    if not locked_call(_event_writer_lock, _is_published_writer):
        return
    while not stop.is_set():
        batch = locked_call(_pending_cond, _take_batch_locked)
        if not batch:
            continue
        _persist_batch_with_retry(batch)
        locked_call(_pending_cond, _release_batch_locked, len(batch))


def _take_batch_locked() -> list[tuple[str, str, float, str]]:
    """Return up to ``_BATCH_MAX`` events from the head of the queue, leaving them queued.

    Waits up to 0.2 s for a first event, then up to ``_BATCH_WINDOW_S``
    for the batch to fill.  The caller holds ``_pending_cond``.

    Each wait says at what queue length it wants to be ended
    (``_writer_wakes_at``) before it looks at the queue: an event
    appended before that look is seen by it, and one appended after it
    finds the length to wake at.  The events of a stream that arrive
    inside the window, which are nearly all of them, wake nobody: a
    wake-up for each took the interpreter from the thread that was
    sending that very event to its viewers.

    The head is read by index, one atomic C call for each event.  An
    iterator over the deque (``islice``) is made in one call and read
    in the next: a producer that appended between the two, which it does
    without ``_pending_cond``, made the read raise ``RuntimeError: deque
    mutated during iteration``, and that ended the writer thread; the
    queue then stood unwritten until the next event started another
    writer.  Appends leave the head where it is, and nothing but the
    writer pops it, under ``_pending_cond``.
    """
    global _writer_wakes_at
    _writer_wakes_at = 1
    if not _event_deque:
        _pending_cond.wait(0.2)
    if not _event_deque:
        return []
    _writer_wakes_at = _BATCH_MAX
    deadline = time.monotonic() + _BATCH_WINDOW_S
    while len(_event_deque) < _BATCH_MAX:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        _pending_cond.wait(remaining)
    _writer_wakes_at = sys.maxsize
    return [_event_deque[at] for at in range(min(len(_event_deque), _BATCH_MAX))]


def _release_batch_locked(n: int) -> None:
    """Pop and count the *n* persisted head events, then wake the flushers.

    The caller holds ``_pending_cond``.
    """
    global _events_popped
    for _ in range(n):
        _event_deque.popleft()
        _events_popped += 1
    _pending_cond.notify_all()


def _persist_batch_with_retry(batch: list[tuple[str, str, float, str]]) -> None:
    """Persist *batch*, retrying a few times before giving up.

    Transient failures (e.g. external lock contention beyond the busy
    timeout) must not silently drop events; a bounded retry keeps the
    writer from stalling forever while still recovering the common
    case.  Events are only abandoned — with an ``error`` log — after
    every attempt fails.

    A batch is written live only once the journal is empty: a
    journalled row gets its ``seq`` when it is replayed, so a live row
    written while an older one still sits in the journal would order
    before it in the transcript for good.  The journal is replayed
    first (a database that accepts writes again just takes the batch
    after it); rows it still refuses hold the batch back in the
    journal behind them.  Rows the journal cannot take either (a
    directory that can be neither listed nor written, a process out of
    file descriptors) are written live after all: out of order rather
    than lost.
    """
    path = _failed_events_path(_current_db_path())
    if _journal_has_pending_rows(path):
        _replay_failed_events()
        if _journal_has_pending_rows(path):
            batch = _journal_failed_events(batch, 0)
            if not batch:
                return
    attempts = 4
    for attempt in range(attempts):
        try:
            _write_event_batch(batch)
            return
        except Exception:
            if attempt < attempts - 1:
                logger.warning("event writer batch failed; retrying", exc_info=True)
                time.sleep(0.05 * (attempt + 1))
            else:
                _journal_failed_events(batch, attempts)


def _failed_events_path(db_path: str) -> str:
    """Return the journal path holding unwritable events for *db_path*."""
    return db_path + ".failed_events.jsonl"


def _final_results_path(db_path: str) -> str:
    """Return the sidecar path journalling final task results for *db_path*."""
    return db_path + ".final_results.jsonl"


#: Journalled final results older than this are pruned at sweep time.
#: By then the row either kept its committed result (the journal entry
#: was never needed) or an earlier sweep already restored it.
_FINAL_RESULTS_MAX_AGE_S = 30 * 24 * 3600.0


def _journal_final_result(
    task_id: str, result: str, success: int | None = None,
) -> None:
    """Best-effort append of a task's final result to a sidecar file.

    SQLite alone is not a sufficient store for the terminal ``result``
    of a task: in the 2026-09-12 incident the database entered a
    ``disk I/O error`` state, every WAL frame committed during the
    final minutes of a task was silently discarded when the next
    process opened the file, and the startup sweep
    (:func:`_recover_orphaned_tasks`) — seeing the creation sentinel
    where the successful result used to be — mislabeled the finished
    task as "process killed".

    The remedy is a plain append-only JSON-lines sidecar next to the
    database: a medium that does not share SQLite's failure modes.  The
    sweep consults it before declaring a sentinel row killed and
    restores the journalled result instead (see
    :func:`_load_final_results`).

    The append is serialised against concurrent appends and the
    sweep-time prune in other processes by
    :func:`_journal_file_lock`; a record that could not take the lock
    in time is spilled to its own file (see :data:`_SPILL_SUFFIX`).
    Failures are logged and swallowed: the journal is a safety net,
    and the primary database write has already succeeded when this
    runs.

    Args:
        task_id: History row id whose result was just saved.
        result: The result text that was written to the database.
        success: The row's ``success`` column value saved with it
            (``0``, ``1`` or ``None``), restored alongside the text.
    """
    sidecar = _final_results_path(_current_db_path())
    line = json.dumps({
        "task_id": task_id, "result": result, "success": success, "ts": time.time(),
    })
    locked_call(_journal_lock, _append_final_result, sidecar, task_id, line)


def _append_final_result(sidecar: str, task_id: str, line: str) -> None:
    """Append *line* to the final-results journal; caller holds ``_journal_lock``."""
    try:
        with _journal_file_lock(sidecar) as locked:
            if not locked:
                _spill_journal_lines(sidecar, [line + "\n"])
                return
            with open(sidecar, "a", encoding="utf-8") as stream:
                stream.write(_torn_tail_prefix(sidecar) + line + "\n")
    except OSError:
        logger.warning(
            "final result for task %s could not be journalled in %s",
            task_id, sidecar, exc_info=True,
        )


def _torn_tail_prefix(path: str) -> str:
    """Return ``"\\n"`` when the journal *path* ends in a torn record, else ``""``.

    A process killed mid-append can leave a torn last record with no
    trailing newline; appending directly onto that fragment would fuse
    the next record into one malformed line and lose it too.  The
    caller writes the returned prefix first so only the torn record is
    discarded by the replay.
    """
    if not os.path.exists(path) or not os.path.getsize(path):
        return ""
    with open(path, "rb") as tail:
        tail.seek(-1, os.SEEK_END)
        return "" if tail.read(1) == b"\n" else "\n"


#: Suffix of a journal record written while a peer process kept the
#: journal lock past its timeout (:data:`_JOURNAL_LOCK_TIMEOUT_S` for a
#: final result, :data:`_JOURNAL_APPEND_TIMEOUT_S` for a failed-events
#: batch).  The record must not be appended to the sidecar itself
#: without the lock: the holder may be the prune, which replaces the
#: final-results sidecar's inode, or a replayer renaming or unlinking
#: the failed-events sidecar, and a record landing in the old inode
#: would be erased with it.  Nor may a failed-events batch be
#: published as a claimed snapshot: a claim key taken now sorts BEFORE
#: the key the live sidecar gets when it is claimed later, which would
#: replay the spilled rows ahead of the rows already waiting there.
#: So the record goes to its own ``<sidecar>.spill-<stamp>-<pid>-
#: <uuid>`` file — written under a private name and renamed into
#: place, so no reader ever sees a partial record — which
#: :func:`_load_final_results` reads alongside its sidecar and the next
#: locked prune folds back into it, and which the next holder of the
#: failed-events lock claims right behind the live sidecar
#: (:func:`_claim_journal_rows`).
_SPILL_SUFFIX = ".spill-"


def _journal_spills(sidecar: str) -> list[str]:
    """Return the spill files of *sidecar*, oldest first (see :data:`_SPILL_SUFFIX`).

    Args:
        sidecar: Path returned by :func:`_final_results_path` or
            :func:`_failed_events_path`.

    Raises:
        OSError: When the journal directory exists and cannot be
            listed: its spills are unknown then, not absent.
    """
    directory = os.path.dirname(sidecar) or "."
    prefix = os.path.basename(sidecar) + _SPILL_SUFFIX
    try:
        names = os.listdir(directory)
    except FileNotFoundError:  # no journal directory, so no spills
        return []
    return sorted(os.path.join(directory, name) for name in names if name.startswith(prefix))


def _spill_journal_lines(sidecar: str, lines: list[str]) -> str:
    """Write *lines* to a fresh spill file of *sidecar*, bypassing its lock.

    The file is renamed into place complete, so a claim never moves a
    half-written one.  Its zero-padded stamp is the clock's ``time_ns``
    pushed past the stamp of every spill already there
    (:func:`_next_claim_key`), so the spills sort as they were written
    whatever the clock did in between: a stub transcript
    (:func:`_write_stub_transcript`) sorted ahead of the recording it
    waits behind would be written beside it.  A write that does not
    complete (a full disk, a Stop) removes its staging file, which no
    reader names.

    Args:
        sidecar: The live sidecar the records belong to.
        lines: The journal records, each newline-terminated.

    Returns:
        The spill path.

    Raises:
        OSError: When the spill could not be written.
    """
    unique = f"{os.getpid()}-{uuid.uuid4().hex}"
    writing = f"{sidecar}.writing-{unique}"
    try:
        with open(writing, "w", encoding="utf-8") as stream:
            stream.writelines(lines)
        stamp = _next_claim_key(
            os.path.dirname(sidecar) or ".", os.path.basename(sidecar) + _SPILL_SUFFIX,
        )
        spill = f"{sidecar}{_SPILL_SUFFIX}{stamp:0{_CLAIM_KEY_WIDTH}d}-{unique}"
        os.replace(writing, spill)
    except BaseException:
        try:
            os.unlink(writing)
        except OSError:  # never created, or renamed: the write's own failure (or Stop) is raised
            pass
        raise
    return spill


def _journal_lines(path: str) -> Iterator[str]:
    """Yield the lines of the journal file at *path*; a missing file has none.

    Bytes that are not UTF-8 (a damaged block; the records themselves
    are ASCII) decode to U+FFFD, so their line fails to parse like any
    other corrupt one instead of raising out of the read.

    Raises:
        OSError: When the file exists and cannot be read to its end:
            the records not read are unknown then, not absent.
    """
    try:
        with open(path, encoding="utf-8", errors="replace") as stream:
            yield from stream
    except FileNotFoundError:
        return


def _load_final_results(sidecar: str) -> dict[str, dict[str, object]]:
    """Load the journalled final results from *sidecar* and its spill files.

    Args:
        sidecar: Path returned by :func:`_final_results_path`.

    Returns:
        Mapping of task id to its most recently journalled
        ``{"result": text, "success": 0 | 1 | None}`` (a record from
        before the verdict was journalled loads with ``None``).  The
        record with the latest ``ts`` wins, whichever file holds it —
        the sidecar and a spill file do not order each other.  Missing
        files and corrupt lines (a torn write from a killed process)
        yield/skip to an empty or partial map.

        The files are read without the journal lock.  A peer's prune
        (:func:`_prune_final_results_journal`) folds the spill files
        into a new sidecar and then deletes them, so a spill listed
        here and gone by the end of the read may have been read as
        empty while the sidecar read predates the fold: the read then
        starts over on the new sidecar (a few times at most; prunes
        are one per sweep).

    Raises:
        OSError: When the spills cannot be listed or a file that
            exists cannot be read whole.  A task without a record may
            then have one in what was not read: the caller must not
            take it for a task that never saved a result.
    """
    results: dict[str, dict[str, object]] = {}
    for _attempt in range(3):
        results = {}
        journalled_at: dict[str, float] = {}
        spills = _journal_spills(sidecar)
        for path in (sidecar, *spills):
            for raw in _journal_lines(path):
                try:
                    entry = json.loads(raw)
                    task_id = entry["task_id"]
                    result = entry["result"]
                    success = entry.get("success")
                    ts = _safe_float(entry.get("ts"), 0.0)
                except Exception:
                    # Whatever reading a damaged line raises: ValueError,
                    # or RecursionError when it nests too deep to parse.
                    continue
                if not (isinstance(task_id, str) and isinstance(result, str)):
                    continue
                if ts < journalled_at.get(task_id, ts):
                    continue
                journalled_at[task_id] = ts
                results[task_id] = {
                    "result": result,
                    "success": success if success in (0, 1) else None,
                }
        if all(os.path.exists(spill) for spill in spills):
            break
    return results


def _prune_final_results_journal(sidecar: str) -> None:
    """Drop journal entries older than :data:`_FINAL_RESULTS_MAX_AGE_S`.

    Called after each orphan sweep so the sidecar stays a bounded
    incident log (one small line per finished task) instead of growing
    forever.  Spill files are folded into the sidecar at the same
    time.  The rewrite happens under :func:`_journal_file_lock` and
    lands via an atomic rename, so a concurrent append in another
    process is either retained or ordered after the prune — never
    torn.  A file that cannot be read whole stops the prune before
    anything is replaced or deleted: a sidecar rewritten from the
    records that could be read would lose the others for good.  All
    failures are logged and swallowed.

    Args:
        sidecar: Path returned by :func:`_final_results_path`.
    """
    cutoff = time.time() - _FINAL_RESULTS_MAX_AGE_S
    with _journal_lock:
        try:
            with _journal_file_lock(sidecar) as locked:
                # A rewrite without the lock could drop a peer's
                # concurrent append; the next sweep prunes instead.
                if not locked:
                    return
                spills = _journal_spills(sidecar)
                if not spills and not os.path.exists(sidecar):
                    return
                kept: list[tuple[float, str]] = []
                dropped = False
                for path in (sidecar, *spills):
                    for raw in _journal_lines(path):
                        try:
                            entry_ts = float(json.loads(raw)["ts"])
                        except Exception:  # a damaged line, as in _load_final_results
                            dropped = True
                            continue
                        if entry_ts >= cutoff:
                            kept.append((entry_ts, raw.rstrip("\n") + "\n"))
                        else:
                            dropped = True
                if not dropped and not spills:
                    return
                # By ts alone: the stable sort keeps equal-ts records in
                # read order, the last of which _load_final_results takes.
                kept.sort(key=lambda entry: entry[0])
                tmp_path = sidecar + ".pruning"
                with open(tmp_path, "w", encoding="utf-8") as stream:
                    stream.writelines(raw for _ts, raw in kept)
                os.replace(tmp_path, sidecar)
                for spill in spills:
                    os.unlink(spill)
        except OSError:
            logger.warning(
                "final-results journal %s could not be pruned",
                sidecar, exc_info=True,
            )


#: Suffix of a journal file a replayer has taken ownership of.  The
#: live sidecar is renamed to ``<sidecar>.consumed-<pid>-<uuid>``
#: before it is replayed, so the file that is finally deleted is
#: exactly the one that was written to the database — never a file
#: another process has appended to since.
_JOURNAL_CONSUMED_SUFFIX = ".consumed-"

# Zero-padded width of the monotonic claim key embedded in a claimed
# snapshot's filename (see _claim_journal_snapshots).  Wide enough for
# any time.time_ns() value; also what distinguishes a claim key from
# the pid in a legacy ``.consumed-<pid>-<uuid>`` name.
_CLAIM_KEY_WIDTH = 20


#: Longest wait for a peer process's :func:`_journal_file_lock`.  The
#: lock is taken on task threads (every final-result save flushes and
#: replays), so a peer wedged under it must cost them a bounded time,
#: not the peer's lifetime.
_JOURNAL_LOCK_TIMEOUT_S = 5.0

#: Longest wait of the event-writer thread for the journal lock before
#: a failed batch is spilled instead of appended
#: (:func:`_journal_failed_events`).  Longer than the task-thread wait
#: because an append out of place costs ordering, and long enough to
#: outlast a healthy replayer's single database write attempt.
_JOURNAL_APPEND_TIMEOUT_S = _JOURNAL_LOCK_TIMEOUT_S * 6


@contextmanager
def _journal_file_lock(
    sidecar: str, timeout: float = _JOURNAL_LOCK_TIMEOUT_S,
) -> Iterator[bool]:
    """Hold an inter-process lock on *sidecar* for the whole block.

    The database and its journal are shared by every Sorcar process on
    the machine (the ``kiss-web`` daemon, a ``kiss`` CLI run, a daemon
    restart), so the module-level :data:`_journal_lock` — a plain
    thread lock — cannot order an append in one process against a
    replay in another.  Without that ordering a replayer deletes
    batches a peer appended after the replayer read the file, and two
    replayers write the same batch twice.

    The lock lives in a sibling ``<sidecar>.lock`` file rather than in
    the journal itself, because the journal is renamed and deleted
    while the lock is held.  Closing the handle releases the kernel
    lock, and the kernel releases it anyway if the process dies.

    Args:
        sidecar: Path of the journal file being appended or replayed.
        timeout: Longest wait for a peer's lock, in seconds; ``0``
            takes the lock only if it is free.

    Yields:
        ``True`` with the lock held for the duration of the block.
        ``False`` when the lock file cannot be opened or a peer kept
        the lock for *timeout*.  The block must then leave the shared
        journal file alone: the peer may be replacing or unlinking its
        inode, so an unlocked append could land in a file nobody reads
        again.  A replay, prune or adoption
        (:func:`_adopt_legacy_journal_snapshots`) skips and is retried by
        the next flush or sweep; an append writes its record elsewhere.
    """
    try:
        handle = open(sidecar + ".lock", "a+", encoding="utf-8")
    except OSError:  # pragma: no cover — unwritable journal directory
        yield False
        return
    try:
        try:
            lock_exclusive(handle, timeout=timeout)
        except TimeoutError:
            logger.warning(
                "journal lock %s.lock held by another process for over %.0fs; "
                "an append goes to a spill file, a replay, prune or adoption "
                "waits for the next round", sidecar, timeout,
            )
            yield False
            return
        yield True
    finally:
        handle.close()


def _journal_failed_events(
    batch: list[tuple[str, str, float, str]], attempts: int,
) -> list[tuple[str, str, float, str]]:
    """Preserve a permanently unwritable batch in a durable sidecar file.

    A batch that failed every write attempt must not be silently
    acknowledged and lost — ``_flush_chat_events`` would then report
    completion for events that were never persisted.  The rows are
    appended as JSON lines to ``<db>.failed_events.jsonl`` and replayed
    by :func:`_replay_failed_events` as soon as the database accepts
    writes again, so the transcript is recoverable instead of merely
    inspectable.  *attempts* is ``0`` for a batch journalled without a
    write attempt, behind rows the database still refuses
    (:func:`_persist_batch_with_retry`).

    Each row is journalled next to the database it was PRODUCED
    against (its own ``origin_db_path``), not next to whichever
    database happens to be active now: after a database swap the two
    differ, and a journal written next to the new database would be
    replayed into it and dropped.

    The append is serialised against every other process's append and
    replay by :func:`_journal_file_lock`, so a batch can never be
    written into a file another process is in the middle of consuming.
    It waits for that lock up to :data:`_JOURNAL_APPEND_TIMEOUT_S`:
    this runs on the event-writer thread, which every
    ``_flush_chat_events`` (so every final-result save on a task
    thread) waits for, and a peer wedged under the lock must not stall
    those for its lifetime.  A holder that is a healthy replayer lets
    go within its one database write attempt (SQLite's busy timeout),
    which the wait covers; past it the rows go to a private spill file
    (:func:`_spill_journal_lines`) that the next locked append or
    replay claims as a snapshot behind the live sidecar
    (:func:`_claim_journal_rows`), so they stay durable and in order.
    An append that finds such spills claims them first, so its own
    rows land in a fresh sidecar that sorts after them; while one of
    them cannot be claimed, its rows go to a spill of their own,
    behind those that wait.

    Returns:
        The rows no journal file took: lost when every write attempt
        failed, and for the caller to write when it made none yet.
    """
    unjournalled: list[tuple[str, str, float, str]] = []
    by_origin: dict[str, list[tuple[str, str, float, str]]] = {}
    for row in batch:
        by_origin.setdefault(row[3], []).append(row)
    with _journal_lock:
        for origin, rows in by_origin.items():
            sidecar = _failed_events_path(origin)
            lines = [
                json.dumps({
                    "task_id": task_id,
                    "event_json": event_json,
                    "timestamp": timestamp,
                    "origin_db_path": origin_path,
                }) + "\n"
                for task_id, event_json, timestamp, origin_path in rows
            ]
            try:
                with _journal_file_lock(sidecar, timeout=_JOURNAL_APPEND_TIMEOUT_S) as locked:
                    if locked and _claim_journal_rows(sidecar, only_spilled=True):
                        _append_journal_lines(sidecar, lines)
                        target = sidecar
                    else:
                        target = _spill_journal_lines(sidecar, lines)
                logger.error(
                    "%d chat events journalled in %s for replay "
                    "(%d failed write attempts)",
                    len(rows), target, attempts, exc_info=attempts > 0,
                )
            except OSError:
                unjournalled += rows
                if attempts:
                    logger.error(
                        "dropping %d chat events after %d failed write attempts "
                        "(sidecar %s also unwritable)",
                        len(rows), attempts, sidecar, exc_info=True,
                    )
                else:
                    logger.warning(
                        "%d chat events not journalled in %s: written ahead of the "
                        "rows that wait there", len(rows), sidecar, exc_info=True,
                    )
    return unjournalled


def _append_journal_lines(sidecar: str, lines: list[str]) -> None:
    """Append *lines* to the live *sidecar*, all of them or none.

    A write that fails part-way (a full disk, a file size limit) may
    have appended whole lines; the rows of a failed append are the
    caller's to write, and lines left here would be replayed behind
    them, twice in the transcript.  The file is cut back to its length
    before the append once it is closed: the close writes what the
    failed write left buffered.  Caller holds :func:`_journal_file_lock`.

    Raises:
        OSError: When the lines could not be appended.
    """
    prefix = _torn_tail_prefix(sidecar)
    length = os.path.getsize(sidecar) if os.path.exists(sidecar) else 0
    try:
        with open(sidecar, "a", encoding="utf-8") as stream:
            stream.writelines([prefix, *lines])
    except OSError:
        if os.path.exists(sidecar):
            os.truncate(sidecar, length)
        raise


def _replay_failed_events() -> None:
    """Re-insert events journalled while the database was unwritable.

    Called from :func:`_flush_chat_events`, so the recovery happens on
    the very next write-ordering barrier after the database becomes
    writable again — before ``_task_has_transcript_events`` decides that
    a task produced no transcript and a stub stream must be synthesized in
    its place.

    A snapshot is only removed once every row it holds has landed in
    the database; a still-failing replay leaves it on disk for the next
    attempt.

    Concurrency: the journal is shared by every Sorcar process, so the
    whole claim → write → delete sequence runs under
    :func:`_journal_file_lock`, and the rows are claimed by *renaming*
    the sidecar aside first.  Deleting the renamed snapshot can
    therefore never destroy a batch a peer appended in the meantime —
    that batch goes to a fresh sidecar — and no batch is ever replayed
    by two processes at once.

    A snapshot whose replay fails stays under its claimed name — it is
    deliberately NOT renamed back to the live sidecar.  A restored
    file would receive LATER appends, mixing the directory's oldest
    and newest rows into one file whose last-append mtime postdates
    snapshots holding middle-aged rows; no per-snapshot ordering can
    replay such a mixture chronologically.  Claimed names are still
    discovered by :func:`_journal_has_pending_rows` and
    :func:`_claim_journal_snapshots`, so nothing is lost.  The loop
    also stops at the first failure (the database refuses the write,
    or the snapshot cannot be read): committing a newer snapshot
    before an older one retries would hand newer rows the lower seqs.

    A snapshot still under the database's legacy name is given its new
    one first (:func:`_adopt_legacy_journal_snapshots`): the adoption a
    new connection left to the legacy replayer holding the lock is
    tried again here, on the connection the thread has.  While it
    cannot be adopted nothing is replayed: its rows are older than
    every row journalled under the new name.
    """
    current_path = _current_db_path()
    path = _failed_events_path(current_path)
    if not _journal_has_pending_rows(path):
        # The overwhelmingly common case: nothing ever failed to write.
        # Checked before locking so a healthy database never pays for
        # the lock file or the lock itself.
        return
    if _adopt_legacy_journal_snapshots(None, current_path):
        locked_call(_journal_lock, _replay_journal_files, path)


def _replay_journal_files(path: str) -> None:
    """Replay every snapshot of the journal at *path*; caller holds ``_journal_lock``.

    Without the cross-process lock nothing is replayed: a peer may be
    replaying the same snapshots, and the next flush tries again.
    """
    with _journal_file_lock(path) as locked:
        if not locked:
            return
        for snapshot in _claim_journal_snapshots(path):
            if not _replay_journal_snapshot(snapshot):
                break


def _journal_has_pending_rows(path: str) -> bool:
    """Return True when a journal, a spill or an unfinished snapshot exists.

    A snapshot still under the database's legacy name is one
    (:func:`_adopt_legacy_journal_snapshots`): a row written live while
    its replayer of the previous version holds it would order before
    its rows for good.  So is whatever a journal directory that cannot
    be listed holds: its rows are unknown, not absent, and a row (or a
    stub transcript, :func:`_write_stub_transcript`) written as if
    there were none would land ahead of them.

    Args:
        path: The live sidecar path for the active database.
    """
    base = os.path.basename(path)
    prefixes = (
        base + _JOURNAL_CONSUMED_SUFFIX,
        base + _SPILL_SUFFIX,
        _failed_events_path(_LEGACY_DB_NAME) + _JOURNAL_CONSUMED_SUFFIX,
    )
    try:
        names = os.listdir(os.path.dirname(path) or ".")
    except FileNotFoundError:  # no journal directory, so no journal
        return False
    except OSError:
        return True
    return any(name == base or name.startswith(prefixes) for name in names)


def _claim_journal_snapshots(path: str) -> list[str]:
    """Take ownership of *path* and return every snapshot to replay.

    The live sidecar is renamed to a unique
    ``.consumed-<claim key>-<pid>-<uuid>`` sibling, which is what
    makes the later delete safe.  Snapshots a previous replayer left
    behind — it crashed, or the database was still refusing writes —
    are picked up too, so a rename is never a way to lose events.

    Replay assigns fresh monotonically increasing seqs in list order,
    so the order must be CHRONOLOGICAL.  The claim key — a wall-clock
    nanosecond timestamp forced past every claim key already in the
    directory (claims are serialised by :func:`_journal_file_lock`, so
    the maximum is race-free) — records exactly that: every row of an
    earlier-claimed snapshot predates every row of a later-claimed one
    because the earlier sidecar was renamed aside before the later
    sidecar received its first append.  Unlike ``st_mtime_ns``, the
    key is immutable once assigned, total (never a tie), and immune to
    filesystem timestamp granularity.

    Args:
        path: The live sidecar path for the active database.

    Returns:
        Snapshot paths to replay, oldest snapshot first.  Caller holds
        :func:`_journal_file_lock`.
    """
    directory = os.path.dirname(path) or "."
    prefix = os.path.basename(path) + _JOURNAL_CONSUMED_SUFFIX
    _claim_journal_rows(path)
    try:
        names = os.listdir(directory)
    except OSError:  # pragma: no cover — unreadable journal directory
        return []
    return sorted(
        (
            os.path.join(directory, name)
            for name in names
            if name.startswith(prefix)
        ),
        key=lambda snapshot: _snapshot_order_key(snapshot, prefix),
    )


def _claim_journal_rows(path: str, only_spilled: bool = False) -> bool:
    """Rename the live sidecar at *path*, then its spill files, into claimed snapshots.

    The spills (:func:`_spill_journal_lines`) were written while a peer
    held the lock, after every row then in the live sidecar, so they
    get the claim keys right behind it, oldest spill first; rows this
    process appends to the fresh sidecar afterwards sort after them
    all.  The claim stops at the first file it cannot rename, and
    before the first when the spills cannot be listed: a younger file
    claimed past an older one would get the lower key and be replayed
    ahead of it for good.  Caller holds :func:`_journal_file_lock`.

    Args:
        path: The live sidecar path for the active database.
        only_spilled: Claim nothing where there is no spill: the live
            sidecar then keeps taking the appends.

    Returns:
        False when a file is left unclaimed.  Rows appended to the live
        sidecar now would be replayed ahead of the spills that wait.
    """
    directory = os.path.dirname(path) or "."
    prefix = os.path.basename(path) + _JOURNAL_CONSUMED_SUFFIX
    try:
        spills = _journal_spills(path)
        if only_spilled and not spills:
            return True
        for source in (path, *spills):
            try:
                os.replace(source, _new_snapshot_path(directory, prefix))
            except FileNotFoundError:  # no live sidecar
                pass
    except OSError:
        logger.warning("could not claim the journal rows of %s", path, exc_info=True)
        return False
    return True


def _parse_claim_key(name: str, prefix: str) -> int | None:
    """Extract the monotonic claim key from a snapshot file *name*.

    Args:
        name: Basename of a ``.consumed-*`` snapshot file.
        prefix: The live sidecar basename plus the consumed suffix.

    Returns:
        The claim key, or ``None`` for a legacy
        ``.consumed-<pid>-<uuid>`` name that predates claim keys (a
        pid never has the key's fixed 20-digit width).
    """
    head = name[len(prefix):].split("-", 1)[0]
    # isdecimal, not isdigit: only the digits ``int`` accepts (not "\u00b2").
    if len(head) == _CLAIM_KEY_WIDTH and head.isdecimal():
        return int(head)
    return None


def _new_snapshot_path(directory: str, prefix: str) -> str:
    """Return a fresh ``<prefix><claim key>-<pid>-<uuid>`` snapshot path in *directory*."""
    return os.path.join(directory, (
        f"{prefix}{_next_claim_key(directory, prefix):0{_CLAIM_KEY_WIDTH}d}"
        f"-{os.getpid()}-{uuid.uuid4().hex}"
    ))


def _next_claim_key(directory: str, prefix: str) -> int:
    """Return a claim key greater than every key already in *directory*.

    Starts from ``time.time_ns()`` and bumps past any existing key, so
    the sequence stays strictly increasing even across a wall-clock
    step backwards.  Caller holds :func:`_journal_file_lock`, or stamps
    a spill (:func:`_spill_journal_lines`), which is written without
    the lock and only has to sort behind the spills already there.

    Args:
        directory: The journal directory.
        prefix: The live sidecar basename plus the consumed suffix, or
            plus :data:`_SPILL_SUFFIX` for a spill's stamp.
    """
    key = time.time_ns()
    try:
        names = os.listdir(directory)
    except OSError:  # unreadable journal directory: the clock alone orders the key
        return key
    for name in names:
        if not name.startswith(prefix):
            continue
        existing = _parse_claim_key(name, prefix)
        if existing is not None and existing >= key:
            key = existing + 1
    return key


def _snapshot_order_key(snapshot: str, prefix: str) -> tuple[int, int, str]:
    """Sort key ordering claimed journal snapshots oldest-first.

    Args:
        snapshot: Path of a ``.consumed-*`` snapshot file.
        prefix: The live sidecar basename plus the consumed suffix.

    Returns:
        ``(claim key, mtime ns, path)``.  A legacy snapshot without a
        claim key falls back to its last-append mtime, which compares
        correctly against real claim keys: a snapshot's claim always
        happens after its own last append and before any younger
        sidecar's first append.  The path tie-breaks (only reachable
        between legacy names on a coarse-timestamp filesystem, where
        no chronology survives at all).  A vanished file sorts first;
        replay tolerates it (a snapshot that is gone is skipped).
    """
    try:
        mtime = os.stat(snapshot).st_mtime_ns
    except OSError:  # pragma: no cover — concurrently removed snapshot
        mtime = 0
    claim = _parse_claim_key(os.path.basename(snapshot), prefix)
    return (mtime if claim is None else claim, mtime, snapshot)


def _replay_journal_snapshot(snapshot: str) -> bool:
    """Write one claimed journal *snapshot* to the database and delete it.

    Args:
        snapshot: Path of a ``.consumed-*`` file this process owns.

    Returns:
        True when the snapshot was replayed (or held nothing usable)
        and removed, or is gone already; False when it cannot be read
        or the database still refuses the write, in which case the
        snapshot is kept for the next attempt and stops the replay: a
        newer snapshot committed before it would take the lower seqs.
        One that cannot be read holds nothing back once an earlier
        replay has committed it (:func:`_replay_committed`).

    Exactly-once: the SQLite commit and the file unlink cannot be
    atomic, so the batch is committed together with a marker row in
    ``replayed_journals`` keyed by the snapshot's unique claim name.
    A crash (or unlink failure) between the two steps leaves the file
    behind, but the next replayer finds the marker and only removes
    the file — the events are never inserted twice.

    A line that can never be written is skipped like one that cannot
    be parsed: a string SQLite cannot bind (a lone surrogate) would
    fail the batch at every replay and hold back every later event
    behind it (:func:`_persist_batch_with_retry`).
    """
    try:
        # errors="replace": a damaged block is a malformed line, skipped
        # below whatever reading it raises (ValueError, or RecursionError
        # when it nests too deep to parse).  Raising on it failed every
        # flush for good and killed the event writer with its batch still
        # queued.
        with open(snapshot, encoding="utf-8", errors="replace") as stream:
            lines = stream.read().splitlines()
    except FileNotFoundError:
        return True
    except OSError:
        logger.warning("journal snapshot %s cannot be read; keeping it", snapshot, exc_info=True)
        return _replay_committed(os.path.basename(snapshot))
    batch: list[tuple[str, str, float, str]] = []
    stub = True  # every row is a stub transcript's (:func:`_write_stub_transcript`)
    for line in lines:
        try:
            record = json.loads(line)
            row = (
                str(record["task_id"]),
                str(record["event_json"]),
                _safe_float(record["timestamp"], 0.0),
                str(record["origin_db_path"]),
            )
            for bound in (row[0], row[1], _charge_key(row[1]) or ""):
                bound.encode()
            batch.append(row)
            stub = stub and record.get("stub") is True
        except Exception:
            logger.warning("skipping malformed journal line", exc_info=True)
    marker = os.path.basename(snapshot)
    if batch:
        try:
            _write_event_batch(batch, replay_marker=marker, stub=stub)
            _refresh_finished_rows({tid for tid, _ev, _ts, _op in batch})
        except Exception:
            logger.warning(
                "replay of %d journalled events failed; keeping %s",
                len(batch), snapshot, exc_info=True,
            )
            return False
        logger.info("replayed %d journalled chat events", len(batch))
    try:
        os.unlink(snapshot)
    except OSError:  # pragma: no cover — concurrent unlink
        # The marker row stays: with the file still on disk, a later
        # replay must keep skipping the already-committed rows.
        return True
    _delete_replay_marker(marker)
    return True


def _refresh_finished_rows(task_ids: set[str]) -> None:
    """Derive again the metadata of the finished rows among *task_ids* after a replay.

    A row finalized while its events waited in the journal (the
    replay deferred behind a peer's lock, :func:`_journal_file_lock`)
    derived its split by model (``model_costs``) and its tags from the
    transcript without them; now that they are in, the final save's
    derivation (:func:`_save_task_extra`) is repeated, the secret scan
    before the write lock as there (:func:`_write_finished_row`).

    Finished as a late charge takes it (:func:`_is_finished`): a row
    with an end, and a row the orphan sweep finalized before any event
    dated it, which no later sweep selects.  A swept row has nobody
    left to write its totals: they are brought up first to what its
    events now show (:func:`_recover_usage`), at every replay, since a
    deferred transcript arrives one journal snapshot at a time.  A
    running task's row and a dead row the next sweep takes are left
    alone.
    """
    db = _get_db()
    for task_id in task_ids:
        with _rw_lock.read_lock():
            row = db.execute(
                f"SELECT {_FINISHED_COLUMNS} FROM task_history WHERE id = ?", (task_id,)
            ).fetchone()
        if row is None or not _is_finished(row):
            continue
        scan = _scan_finished_trajectory(db, task_id)
        _write_finished_row(db, task_id, scan, _refresh_finished_row_locked)


def _refresh_finished_row_locked(
    db: sqlite3.Connection, task_id: str, scan: tuple[int, bool] | None
) -> None:
    """One row's write of :func:`_refresh_finished_rows`, in the shared write transaction.

    Args:
        db: The connection holding the write transaction.
        task_id: The finished row's id.
        scan: The up-to-date :func:`_scan_finished_trajectory` result.
    """
    # Nothing comes back to publish: the sweep passed on what the row owed.
    _recover_usage(db, task_id)
    db.execute("UPDATE task_history SET model_costs = ? WHERE id = ?",
               (_own_model_costs(db, task_id), task_id))
    _finalize_task_metadata(db, task_id, scan)
    _refloor_killed_chain(db, task_id)


def _replay_committed(marker: str) -> bool:
    """Whether an earlier replay committed the snapshot *marker* names.

    ``False`` when the database cannot tell: the snapshot then counts
    as one still to replay.

    Args:
        marker: The snapshot's basename, as stored by
            :func:`_write_event_batch_locked`.
    """
    try:
        db = _get_db()
        with _rw_lock.read_lock():
            return db.execute(
                "SELECT 1 FROM replayed_journals WHERE snapshot = ?", (marker,)
            ).fetchone() is not None
    except sqlite3.Error:
        return False


def _delete_replay_marker(marker: str) -> None:
    """Prune *marker* from ``replayed_journals`` (best-effort).

    Called only AFTER the snapshot file it names was unlinked: from
    that point no replayer can rediscover the snapshot, so the marker
    has done its job.  A failure here merely leaves a stale row.

    Args:
        marker: The snapshot's basename, as stored by
            :func:`_write_event_batch_locked`.
    """
    try:
        db = _get_db()
        with _rw_lock.write_lock(), _immediate_txn(db):
            db.execute(
                "DELETE FROM replayed_journals WHERE snapshot = ?",
                (marker,),
            )
    except Exception:  # pragma: no cover — pruning is best-effort
        logger.warning(
            "could not prune replay marker %s", marker, exc_info=True,
        )


def _is_active_db(origin_db_path: str) -> bool:
    """Whether *origin_db_path* names the active database.

    A row journalled before version 2026.10.2 carries the database's
    former path (``sorcar.db``): the active database's own name before
    the rename (:func:`_adopt_legacy_db_name`).  The symlink the rename
    leaves behind resolves it to ``history.db``; where there is none
    (Windows, or a user deleted it) the old name is accepted as long as
    no file exists under it -- an actual ``sorcar.db`` beside the active
    database is an unrelated database, not its former name.

    A string that is no path at all (an embedded NUL or a lone
    surrogate, in a damaged journal row) names no database: raising
    for it failed the row's whole batch at every replay.
    """
    current_path = _current_db_path()
    if origin_db_path == current_path:
        return True
    try:
        origin = os.path.realpath(origin_db_path)
    except ValueError:
        return False
    if origin == os.path.realpath(current_path):
        return True
    legacy_path = os.path.join(os.path.dirname(current_path), _LEGACY_DB_NAME)
    return origin == os.path.realpath(legacy_path) and not os.path.exists(legacy_path)


def _write_event_batch(
    batch: list[tuple[str, str, float, str]],
    replay_marker: str | None = None,
    stub: bool = False,
) -> None:
    """Persist a batch of (task_id, event_json, timestamp, origin_db_path) rows.

    Rows whose ``origin_db_path`` no longer matches the active
    ``_DB_PATH`` are dropped: their ``task_id`` belongs to the
    database that was active when they were enqueued, so writing them
    into the current database would attach them to an unrelated task
    that merely shares the same row id.

    Args:
        batch: The rows to insert.
        replay_marker: For journal replays, the claimed snapshot's
            basename; committed with the rows so a replay is
            exactly-once (see :func:`_replay_journal_snapshot`).
            ``None`` on the ordinary event-writer path.
        stub: The rows are a stub transcript
            (:func:`_write_stub_transcript`): those of a task that has
            a transcript event by now are not inserted.
    """
    batch = [row for row in batch if _is_active_db(row[3])]
    if not batch:
        return
    db = _get_db()
    task_ids = {tid for (tid, _ej, _ts, _op) in batch}
    with _rw_lock.write_lock():
        locked_call(
            _caches_lock, _write_event_batch_retrying, db, batch, task_ids, replay_marker, stub,
        )


def _write_event_batch_retrying(
    db: sqlite3.Connection,
    batch: list[tuple[str, str, float, str]],
    task_ids: set[str],
    replay_marker: str | None,
    stub: bool,
) -> None:
    """Write *batch*, retrying once after a cross-process seq collision.

    The caller holds the write lock and ``_caches_lock``.  The
    transaction itself is rolled back by :func:`_immediate_txn` on
    ANY exception — including the runner's Stop, which lands on the
    task thread when the batch is a journal replay run by
    ``_flush_chat_events`` — so this only drops the caches.
    """
    try:
        try:
            _write_event_batch_locked(db, batch, task_ids, replay_marker, stub)
        except sqlite3.IntegrityError:
            # ``idx_ev_task_seq`` refused a duplicate ``(task_id,
            # seq)``: another PROCESS (journal replay from a CLI run,
            # a second daemon) inserted seqs this process's
            # ``_next_seq_cache`` never saw.  Re-read ``MAX(seq)``
            # from the database and retry ONCE; a second refusal is a
            # real error and propagates like any other failure.
            _drop_event_caches(task_ids)
            _write_event_batch_locked(db, batch, task_ids, replay_marker, stub)
    except BaseException:
        _drop_event_caches(task_ids)
        raise


def _drop_event_caches(task_ids: set[str]) -> None:
    """Drop the seq/has_events cache entries of a rolled-back batch.

    The seq cache may have advanced past rows that were rolled back,
    and another process may have moved the on-disk ``MAX(seq)`` in
    the meantime; dropping the entries forces the next attempt to
    recompute them from the database.

    Args:
        task_ids: Tasks whose cache entries must be invalidated.
    """
    for tid in task_ids:
        _next_seq_cache.pop(tid, None)
        _marked_has_events.discard(tid)


def _write_event_batch_locked(
    db: sqlite3.Connection,
    batch: list[tuple[str, str, float, str]],
    task_ids: set[str],
    replay_marker: str | None = None,
    stub: bool = False,
) -> None:
    """Insert *batch* inside one explicit transaction.

    Caller holds ``_rw_lock.write_lock()`` and ``_caches_lock`` and
    invalidates the seq caches on any failure; the transaction is
    :func:`_immediate_txn`, which rolls back on any exception
    (including an injected Stop), so a mid-batch error can never
    diverge the cache from the database or leave SQLite's write lock
    held on this thread's connection.

    When *replay_marker* is given and already present in
    ``replayed_journals``, a previous replayer committed this very
    snapshot and died before removing its file: nothing is inserted,
    so the transcript never gets duplicate events.

    A charge record (:func:`_record_model_charge`) is unique by its key
    under its task: a second copy, in this batch or already persisted,
    is dropped.  The recorder's own lookup cannot see a copy the
    journal still holds (its replay deferred behind a peer's lock), so
    a retry of the same key queues it again; the two copies meet here,
    inside the database's write lock, whichever is replayed first.

    With *stub*, the rows are a stub transcript
    (:func:`_write_stub_transcript`): those of a task that has a
    transcript event by now are dropped, in the transaction that
    would insert them, so a transcript that landed meanwhile (the
    journalled rows the stub waited behind) is never shown twice.
    The seqs of the ones written are noted with them, and a replayed
    batch that brings what the task did record deletes them
    (:func:`_drop_disproved_stubs`): a stub can be written ahead of
    the rows it should have waited behind
    (:func:`_write_stub_transcript`).
    """
    with _immediate_txn(db):
        if replay_marker is not None:
            seen = db.execute(
                "SELECT 1 FROM replayed_journals WHERE snapshot = ?",
                (replay_marker,),
            ).fetchone()
            if seen is not None:
                return
            db.execute(
                "INSERT INTO replayed_journals (snapshot, timestamp) "
                "VALUES (?, ?)",
                (replay_marker, time.time()),
            )
        if stub:
            recorded = {tid for tid in task_ids if _has_transcript_events(db, tid)}
            batch = [row for row in batch if row[0] not in recorded]
        for tid in task_ids:
            if tid not in _next_seq_cache:
                exists = db.execute(
                    "SELECT 1 FROM task_history WHERE id = ?", (tid,),
                ).fetchone()
                if exists is None:
                    continue
                row = db.execute(
                    "SELECT COALESCE(MAX(seq), -1) + 1 AS next_seq "
                    "FROM events WHERE task_id = ?",
                    (tid,),
                ).fetchone()
                _next_seq_cache[tid] = row["next_seq"] if row else 0
        if replay_marker is not None and not stub:
            # After the seqs above were read: the rows that replace a
            # stub take higher seqs than it had, so no seq is reused.
            _drop_disproved_stubs(db, batch)
        rows: list[tuple[str, int, str, float]] = []
        charged: set[tuple[str, str]] = set()
        for tid, ev_json, ts, _op in batch:
            seq = _next_seq_cache.get(tid)
            if seq is None:
                continue
            key = _charge_key(ev_json)
            if key is not None:
                if (tid, key) in charged or _charge_recorded(db, tid, key):
                    continue
                charged.add((tid, key))
            _next_seq_cache[tid] = seq + 1
            rows.append((tid, seq, ev_json, ts))
        db.executemany(
            "INSERT INTO events (task_id, seq, event_json, timestamp) "
            "VALUES (?, ?, ?, ?)",
            rows,
        )
        if stub:
            spans: dict[str, tuple[int, int]] = {}
            for tid, seq, _ev_json, _ts in rows:
                spans[tid] = (spans.get(tid, (seq, seq))[0], seq)
            db.executemany(
                "INSERT OR REPLACE INTO stub_transcripts (task_id, first_seq, last_seq) "
                "VALUES (?, ?, ?)",
                [(tid, first, last) for tid, (first, last) in spans.items()],
            )
        to_mark = [
            tid for tid in task_ids
            if tid in _next_seq_cache and tid not in _marked_has_events
        ]
        if to_mark:
            placeholders = ",".join("?" * len(to_mark))
            db.execute(
                f"UPDATE task_history SET has_events = 1 "
                f"WHERE id IN ({placeholders})",
                to_mark,
            )
            _marked_has_events.update(to_mark)


def _drop_disproved_stubs(
    db: sqlite3.Connection, batch: list[tuple[str, str, float, str]],
) -> None:
    """Delete the stub transcript of each task a replayed *batch* has the recording of.

    A stub is the prompt and the result of a task that recorded none.
    It is written ahead of journalled rows where it cannot wait behind
    them (:func:`_write_stub_transcript`), and a replayed ``prompt`` or
    ``result`` event of its task then shows that the task did record
    its own: the stub's rows go in the transaction that inserts them,
    with the first piece kept of the transcript that held the stub.
    Rows of another kind leave a stub alone: the totals of a late
    charge (:func:`usage_totals_event`) follow a stub that is right.
    Caller holds the write transaction.

    Args:
        db: The connection holding the write transaction.
        batch: The replayed ``(task_id, event_json, timestamp,
            origin_db_path)`` rows, none of them a stub's.
    """
    task_ids = sorted({row[0] for row in batch})
    stubs = {
        row[0]: (row[1], row[2])
        for row in db.execute(
            "SELECT task_id, first_seq, last_seq FROM stub_transcripts "
            f"WHERE task_id IN ({','.join('?' * len(task_ids))})",
            task_ids,
        )
    }
    for task_id, event_json, _ts, _origin in batch:
        if task_id not in stubs:
            continue
        try:
            event = json.loads(event_json)
        except (ValueError, TypeError, RecursionError):
            continue
        if not isinstance(event, dict) or event.get("type") not in ("prompt", "result"):
            continue
        first, last = stubs.pop(task_id)
        db.execute(
            "DELETE FROM events WHERE task_id = ? AND seq BETWEEN ? AND ?",
            (task_id, first, last),
        )
        db.execute("DELETE FROM stub_transcripts WHERE task_id = ?", (task_id,))
        db.execute("DELETE FROM first_pieces WHERE task_id = ?", (task_id,))


def _queue_chat_event(
    event: dict[str, object] | str,
    task_id: str,
) -> None:
    """Asynchronously persist an event for a known task_id.

    Sub-microsecond enqueue from the producer's perspective.  A
    background writer thread (started lazily) batches enqueued events
    and persists them with one transaction per batch.

    Callers that need ordering relative to a subsequent synchronous
    write to ``task_history`` (``_save_task_result``, ``_save_task_extra``)
    must call ``_flush_chat_events()`` first.

    Args:
        event: The event dict to persist, or its ``json.dumps``
            encoding (lets a caller encode before taking a lock).
        task_id: Stable ``task_history`` row id.  Must be non-None.

    The event is stamped with the active database path, the one
    *task_id* was resolved against: the background writer drops it if
    the active database has changed since (see :func:`_current_db_path`).
    """
    # Build the complete item first: ``json.dumps`` raises TypeError on a
    # non-serialisable value.  The single ``append`` publishes it; the
    # wake-up is best effort (the writer polls every 0.2 s anyway), so a
    # Stop injected anywhere in here leaves nothing half-done.  The
    # writer is woken only by the event it waits for (the first of a
    # batch, the one that fills it): see ``_take_batch_locked``.
    item = (
        task_id,
        event if isinstance(event, str) else json.dumps(event),
        time.time(),
        _current_db_path(),
    )
    _event_deque.append(item)
    _start_event_writer()
    if len(_event_deque) >= _writer_wakes_at:
        locked_call(_pending_cond, _pending_cond.notify_all)


@locked(_pending_cond)
def _pending_count() -> int:
    """Return the number of unwritten events."""
    return len(_event_deque)


class _WriterStalledError(Exception):
    """No queued event was written for the stall bound of a flush (:func:`_flush_chat_events`)."""


def _flush_chat_events(task_id: str | None = None, stall_s: float | None = None) -> None:
    """Block until queued events have been persisted.

    Waits on the writer's condition variable rather than polling, and
    re-plays any events that were journalled while the database was
    unwritable so the caller's "everything is persisted" assumption
    actually holds.

    Safe to call when no events are queued (returns immediately).  MUST
    be called BEFORE acquiring ``_rw_lock.write_lock()`` from the same
    thread — the writer thread also takes that lock per batch, so
    calling this while holding the write lock would deadlock.

    Args:
        task_id: When given, only that task's events are waited for.
            Write ordering only matters within one task, so a caller
            updating task A must not be delayed by a high-volume run
            in task B.  ``None`` waits for every queued event.
        stall_s: How long the flush waits while no queued event is
            written; ``None`` waits for as long as the writer takes.
            The exit's drain sets it where no thread can watch the
            wait (:func:`_drain_events_at_exit`).  The journal is then
            left for the next start: its replay waits for the locks
            of the database, which have no such bound, and the rows
            in it are on disk already.

    Raises:
        _WriterStalledError: No queued event was written for *stall_s* seconds.
    """
    target = locked_call(_pending_cond, _flush_target, task_id)
    popped, since = _events_popped, time.monotonic()
    while target is not None and not locked_call(_pending_cond, _left_the_queue, target):
        if popped != _events_popped:
            popped, since = _events_popped, time.monotonic()
        elif stall_s is not None and time.monotonic() - since >= stall_s:
            raise _WriterStalledError
        _start_event_writer()
    if stall_s is None:
        _replay_failed_events()


def _flush_target(task_id: str | None) -> int | None:
    """Return the pop count at which every event of *task_id* queued so far is persisted.

    The writer pops in queue order and counts its pops
    (``_events_popped``), so the task's newest queued event has left the
    queue once the count has grown by that event's position in it.
    ``None`` for *task_id* covers every queued event; ``None`` is returned
    when nothing of the task's is queued.  The caller holds
    ``_pending_cond``, which keeps the head of the queue and the count in
    place; producers may still append, so the scan runs on a snapshot.  It
    runs from the newest end, so a task flushing its own events (the
    common case) finds its last one at once.
    """
    queued = list(_event_deque)
    if task_id is None:
        return _events_popped + len(queued) if queued else None
    for position in range(len(queued), 0, -1):
        if queued[position - 1][0] == task_id:
            return _events_popped + position
    return None


def _left_the_queue(target: int) -> bool:
    """Return True once the writer has popped *target* events in all; else wait one tick.

    *target* is a :func:`_flush_target` count.  Pops are FIFO, so the
    flusher's event and every event queued before it are gone by then.
    They are gone from an empty queue too, whatever the count says (a
    writer that died between a pop and its count left it behind).  Both
    checks cost the same however long the queue is: a flusher that
    searched the queue for its event here, on every tick, took the GIL
    from the rest of the daemon once many of them waited behind a long
    queue.  The caller holds ``_pending_cond``.  The wait is skipped when
    no writer is alive, so the caller starts one before retrying.
    """
    if _events_popped >= target or not _event_deque:
        return True
    writer = _event_writer_thread
    if writer is not None and writer.is_alive():
        _pending_cond.wait(0.05)
    return False


def _stop_event_writer(stall_s: float | None = None) -> None:
    """Drain and stop the writer thread (at exit, and in the tests' reset).

    A producer can enqueue an event *after* the drain below but
    *before* the old writer observes its stop flag, in which case the
    stopped writer exits without consuming it.  The loop re-checks the
    queue after each stopped writer and drains again (starting a fresh
    writer if needed) until nothing is left unfinished, so no queued
    event is ever stranded.

    Args:
        stall_s: The stall bound of each drain (:func:`_flush_chat_events`).

    Raises:
        _WriterStalledError: No queued event was written for *stall_s* seconds.
    """
    while True:
        _flush_chat_events(stall_s=stall_s)
        t, stop = locked_call(_event_writer_lock, _writer_and_stop)
        if t is not None:
            stop.set()
            locked_call(_pending_cond, _pending_cond.notify_all)
            t.join(timeout=5)
            if t.is_alive():
                logger.warning(
                    "event writer thread did not stop within 5s; "
                    "deferring writer cleanup until it exits"
                )
                return
            locked_call(_event_writer_lock, _forget_writer, t)
        if not _pending_count():
            break
    locked_call(_caches_lock, _clear_seq_caches)


def _clear_seq_caches() -> None:
    """Drop the seq/has_events caches and their database key; caller holds ``_caches_lock``."""
    global _caches_db_key
    _next_seq_cache.clear()
    _marked_has_events.clear()
    _caches_db_key = None


def _writer_and_stop() -> tuple[threading.Thread | None, threading.Event]:
    """Return the current writer thread and its stop flag; caller holds ``_event_writer_lock``."""
    return _event_writer_thread, _event_writer_stop


def _forget_writer(t: threading.Thread) -> None:
    """Clear ``_event_writer_thread`` if it is still *t*; caller holds ``_event_writer_lock``."""
    global _event_writer_thread
    if _event_writer_thread is t:
        _event_writer_thread = None


#: How long the exit waits for its drain (:func:`_drain_events_at_exit`) while no queued event
#: is written: a fifth more than a healthy writer keeps one batch when the database is busy
#: (four attempts of ``_BUSY_TIMEOUT_MS`` each, then the append to the journal).
_EXIT_DRAIN_STALL_S = 1.2 * (4 * _BUSY_TIMEOUT_MS / 1000 + _JOURNAL_APPEND_TIMEOUT_S)


def _drain_events_at_exit() -> None:
    """``atexit`` hook: flush queued events before interpreter teardown.

    The writer is a daemon thread, so a process exiting right after
    ``JsonPrinter`` enqueued events would otherwise lose them.  The
    drain runs on a thread of its own, and the exit waits for it only
    while events leave the queue: a writer inside a write that never
    returns, or behind a lock nobody releases, costs the exit
    ``_EXIT_DRAIN_STALL_S`` and the events still queued, not a process
    that never ends.  Where no thread can be started the drain runs
    here and keeps that bound itself, in its wait for the writer.
    """
    drain = threading.Thread(target=_drain_events, name="kiss-event-drain", daemon=True)
    try:
        drain.start()
    except RuntimeError:
        stalled = _drain_events(_EXIT_DRAIN_STALL_S)
    else:
        popped, since = _events_popped, time.monotonic()
        while drain.is_alive() and time.monotonic() - since < _EXIT_DRAIN_STALL_S:
            drain.join(0.05)
            if popped != _events_popped:
                popped, since = _events_popped, time.monotonic()
        stalled = drain.is_alive()
    if stalled:
        logger.warning(
            "no queued event was written for %.0fs: exiting with %d event(s) unwritten",
            _EXIT_DRAIN_STALL_S, len(_event_deque),
        )


def _drain_events(stall_s: float | None = None) -> bool:
    """Drain and stop the writer; a failure is logged, since the interpreter is exiting.

    Args:
        stall_s: The stall bound of the drain (:func:`_flush_chat_events`),
            for the caller no thread watches.

    Returns:
        True when the drain gave up: no queued event was written for *stall_s* seconds.
    """
    try:
        _stop_event_writer(stall_s)
    except _WriterStalledError:
        return True
    except Exception:  # pragma: no cover — interpreter shutdown edge
        logger.debug("event drain at exit failed", exc_info=True)
    return False


atexit.register(_drain_events_at_exit)


def _append_chat_event(
    event: dict[str, object],
    task_id: str | None = None,
) -> None:
    """Append a single event to the saved chat events for a task.

    Synchronous: completes the write before returning.  Callers that
    can tolerate asynchronous persistence should prefer
    ``_queue_chat_event`` instead.

    Args:
        event: The event dict to append.
        task_id: Stable row id to update.
    """
    db = _get_db()
    with _rw_lock.read_lock():
        resolved = _resolve_task_id(db, task_id)
    if resolved is None:
        return
    _queue_chat_event(event, resolved)
    # Only this task's events: a side-channel charge calls this under
    # TASK_USAGE_LOCK, and waiting for every task's queue there would
    # park another task's finishing write behind a high-volume run.
    _flush_chat_events(resolved)


def _task_has_transcript_events(task_id: str) -> bool:
    """Return whether any TRANSCRIPT events are persisted for *task_id*.

    Flushes the asynchronous event queue first so events enqueued by a
    recording printer (which land on the events table via the background
    writer) are visible before the check.  The run's single
    ``task_settings`` metadata event and the ``attachments`` event of
    the files it was sent with, which are broadcast (and persisted)
    BEFORE the agent produces any output, are ignored.  Used
    by :meth:`ChatSorcarAgent._persist_replay_events_if_missing` to
    decide whether it must synthesize a minimal replayable event stream
    (prompt + result) for a run that happened outside a chat page —
    without a recording printer that would have persisted the live
    event stream; a run that failed right after allocation must still
    get its synthesized events even though the metadata events already
    exist.

    Args:
        task_id: Stable ``task_history`` row id.

    Returns:
        ``True`` if at least one persisted event is neither a
        ``task_settings`` or ``attachments`` event nor a charge record.
    """
    _flush_chat_events(task_id)
    db = _get_db()
    with _rw_lock.read_lock():
        return _has_transcript_events(db, task_id)


def _has_transcript_events(db: sqlite3.Connection, task_id: str) -> bool:
    """The check of :func:`_task_has_transcript_events`; caller holds ``_rw_lock``.

    A row that cannot be decoded counts as a transcript event: what
    it is cannot be told, and a stub must not be written beside one.
    """
    # Read lazily: a transcript's first rows settle it, and a run's
    # metadata rows (its settings, the charges of its decide/talk and
    # review calls) are not bounded, so no window of them is proof.
    rows = db.execute(
        "SELECT event_json FROM events WHERE task_id = ? ORDER BY seq ASC", (task_id,)
    )
    for row in rows:
        try:
            event = json.loads(row["event_json"])
        except (ValueError, TypeError, RecursionError):
            return True
        if not isinstance(event, dict):
            return True
        # Metadata, not transcript: the run's settings, the files it
        # was sent with, and the charge records of its model calls
        # outside the agent loop (_record_model_charge: commit
        # message, talk, decide).
        if event.get("type") in ("task_settings", "attachments") or (
            event.get("type") == "gate_stage" and event.get("stage") == "charge"
        ):
            continue
        return True
    return False


def _write_stub_transcript(batch: list[tuple[str, str, float, str]]) -> None:
    """Persist *batch* as the transcript of a task that recorded none.

    The rows of a task that has a transcript event by now are not
    written (:func:`_write_event_batch_locked`), so a caller that found
    none (:func:`_task_has_transcript_events`) never shows an exchange
    twice.  It found none in the database, which is the whole answer
    only once the journal is empty: while a replay is deferred (a peer
    process holds the journal lock, or the database refuses the rows)
    the transcript the task recorded may still wait there.  The stub is
    then journalled behind those rows, in a spill file of its own that
    the next replay claims after them (:func:`_claim_journal_rows`) and
    writes under the same condition (:func:`_replay_journal_snapshot`).
    A stub no spill can take (a directory that cannot be written, a
    process out of file descriptors) is written now after all, rather
    than failing the final save that makes it, and one spilled into a
    directory that cannot be listed is stamped by the clock alone
    (:func:`_next_claim_key`), which may order it ahead of the
    recording.  Either way the stub is written first and stays only
    until the replay brings the prompt or the result its task
    recorded (:func:`_drop_disproved_stubs`).

    Args:
        batch: The stub's ``(task_id, event_json, timestamp,
            origin_db_path)`` rows.
    """
    sidecar = _failed_events_path(_current_db_path())
    if _journal_has_pending_rows(sidecar):
        try:
            _spill_journal_lines(sidecar, [
                json.dumps({
                    "task_id": task_id,
                    "event_json": event_json,
                    "timestamp": timestamp,
                    "origin_db_path": origin,
                    "stub": True,
                }) + "\n"
                for task_id, event_json, timestamp, origin in batch
            ])
            return
        except OSError:
            logger.warning(
                "stub transcript not journalled in %s: written ahead of the rows "
                "that wait there", sidecar, exc_info=True,
            )
    _write_event_batch(batch, stub=True)


#: The rows of a task whose ``seq`` is in a JSON array, as
#: :func:`_select_event_rows` returns its rows of more bytes than
#: :data:`MAX_EVENT_ROW_CHARS`: whole when a row has no more
#: characters than that, and clipped by SQLite otherwise.  A row is
#: read and its length counted once, in a subquery the planner cannot
#: merge into the statement (both are ordered, and the ``LIMIT`` keeps
#: the subquery's order): merged, a row was read and its characters
#: counted wherever it or its length is named, and such a row has up
#: to 100 MB of them.  One statement reads them all: a statement per
#: row gave its buffers back after every row, and getting 4 MB and
#: more again for the next one cost half as much again.
_LONG_EVENT_ROWS_SQL = (
    "SELECT seq, timestamp, "
    "CASE WHEN size <= ? THEN event_json END AS event_json, size, "
    "CASE WHEN size > ? AND json_valid(event_json) "
    "THEN json_extract(event_json, '$.type') END AS big_type, "
    "CASE WHEN size > ? AND json_valid(event_json) "
    "THEN substr(json_extract(event_json, '$.text'), 1, ?) END AS big_text, "
    "CASE WHEN size > ? AND json_valid(event_json) "
    "AND length(json_remove(event_json, '$.text')) <= ? "
    "THEN json_remove(event_json, '$.text') END AS big_rest "
    "FROM (SELECT seq, timestamp, event_json, length(event_json) AS size "
    "FROM events WHERE task_id = ? AND seq IN (SELECT value FROM json_each(?)) "
    "ORDER BY seq LIMIT -1) ORDER BY seq"
)


def _select_event_rows(
    db: sqlite3.Connection,
    task_id: str,
    spans: list[tuple[int, int]] | None = None,
) -> list[sqlite3.Row]:
    """Return the raw event rows of *task_id* in seq order, oversized rows clipped.

    Callers must hold ``_rw_lock.read_lock()`` (or ``write_lock()``);
    every transcript loader (this module's and
    :func:`task_digest.load_task`) runs only this SELECT under the lock
    and calls :func:`_decode_event_rows` outside it, because the lock is
    writer-preferring and a decode held under it would stall every
    write in the process for its duration.
    Rows longer than :data:`MAX_EVENT_ROW_CHARS` (tool output recorded
    before the per-call cap, up to 100 MB each) are never transferred
    to Python: SQLite returns only their ``type`` and the first
    :data:`MAX_EVENT_TEXT_CHARS` characters of their ``text``, and
    :func:`_decode_event_rows` replaces the row by a clipped event (or
    a ``system_output`` note naming the event type and size when it
    carried no ``text``).
    Nearly every row is whole for sure: one of at most
    :data:`MAX_EVENT_ROW_CHARS` bytes has no more characters than
    that, and SQLite has a text's size in bytes at hand, where
    ``length`` reads every character of it (counting them cost more
    than a third of reading the transcript).  The size is asked for
    as the length of the text as a BLOB, which every SQLite answers,
    at no cost for a row it returns (``octet_length``, there from
    3.43 on, only spares it the reading of a row of more bytes).
    Only the rows of more bytes are read again, by the statement that
    counts their characters and clips them
    (:data:`_LONG_EVENT_ROWS_SQL`); one that is gone by then (another
    process deleted it) is left out.

    Args:
        db: Active database connection.
        task_id: Primary key of the ``task_history`` row.
        spans: ``(first seq, last seq)`` ranges, ascending and disjoint,
            to read instead of the whole transcript (a part of a
            lazily loaded one: :func:`_load_task_events_by_seq`).

    Returns:
        The rows.  ``seq``, ``timestamp`` and ``event_json`` are their
        first three columns (:func:`_decode_event_row` reads the last
        two by position) and the only ones of a row that is whole.
    """
    sql = (
        "SELECT seq, timestamp, "
        "CASE WHEN length(CAST(event_json AS BLOB)) <= ? THEN event_json END AS event_json "
        "FROM events WHERE task_id = ? "
    )
    params = (MAX_EVENT_ROW_CHARS, task_id)
    if spans is None:
        rows = db.execute(sql + "ORDER BY seq", params).fetchall()
    else:
        rows = []
        for first, last in spans:
            rows += db.execute(
                sql + "AND seq BETWEEN ? AND ? ORDER BY seq", (*params, first, last),
            ).fetchall()
    long_seqs = [r[0] for r in rows if r[2] is None]
    if not long_seqs:
        return rows
    long_params = (
        MAX_EVENT_ROW_CHARS,
        MAX_EVENT_ROW_CHARS,
        MAX_EVENT_ROW_CHARS,
        MAX_EVENT_TEXT_CHARS,
        MAX_EVENT_ROW_CHARS,
        MAX_EVENT_REST_CHARS,
        task_id,
        json.dumps(long_seqs),
    )
    long_rows = {r[0]: r for r in db.execute(_LONG_EVENT_ROWS_SQL, long_params)}
    return [
        long_rows[r[0]] if r[2] is None else r
        for r in rows
        if r[2] is not None or r[0] in long_rows
    ]


#: Reads the JSON value a text begins with: returns the value and
#: where it ends.
_decode_json = json.JSONDecoder().raw_decode

#: A stored row of at least this many characters keeps its JSON text
#: on the event it is decoded into (:func:`_decode_event_row`).  Nine
#: rows in ten are a streamed token's, far shorter: a replay merges
#: those, and keeping a text costs what writing a few hundred
#: characters does.
KEPT_ROW_CHARS = 1024


def _decode_event_row(r: sqlite3.Row) -> dict[str, object] | None:
    """Decode one row of :func:`_select_event_rows`; ``None`` for one that cannot be shown.

    The event dict has its ``_timestamp`` field injected from the
    row's ``events.timestamp`` column.  A row whose ``event_json``
    fails to decode yields ``None`` (logged at DEBUG level), whatever
    decoding it raises: a BLOB that is not UTF-8 and a number past the
    int conversion limit are plain ``ValueError``, a text nested too
    deep a ``RecursionError``.  Raising on one row hid the task's
    whole transcript.

    A row is nearly always one JSON value and nothing else, which one
    call of the decoder reads; ``json.loads`` spends half as long
    again around that call on the row of a streamed token, which most
    rows are.  Any other text (white space around the value, bytes, a
    malformed row) is left to ``json.loads``, which decodes or refuses
    it as before.

    A long row read by that one call keeps its text
    (:data:`KEPT_ROW_CHARS`): its event is a
    :class:`~kiss.agents.sorcar.event_text.SerialisedEvent`, which a
    replay sends as that text with its stamps added, where it wrote
    the megabytes it had just read twice over.  The text is what
    ``json.dumps`` wrote for the event (:func:`_queue_chat_event`);
    one that is not ASCII is not that, and is not kept: a replay
    counts a text's characters as its bytes.

    Args:
        r: The row: its second column is the event's ``timestamp``
            and its third the ``event_json``, ``NULL`` in a row
            SQLite clipped.
    """
    timestamp, text = r[1], r[2]
    ev: dict[str, object]
    try:
        if text is None:
            clipped = _clipped_event_row(r["big_type"], r["big_text"], r["big_rest"], r["size"])
            if clipped is None:
                return None
            ev = clipped
        else:
            try:
                ev, end = _decode_json(text)
            except (ValueError, TypeError):
                ev = json.loads(text)
            else:
                if end != len(text):
                    ev = json.loads(text)
                elif end >= KEPT_ROW_CHARS and type(ev) is dict and text.isascii():
                    ev = event_text.holding(ev, text)
        ev["_timestamp"] = timestamp
    except (ValueError, TypeError, RecursionError):
        logger.debug("Exception caught", exc_info=True)
        return None
    return ev


def _decode_event_rows(event_rows: list[sqlite3.Row]) -> list[dict[str, object]]:
    """Decode the rows of :func:`_select_event_rows`; needs no lock.

    Each surviving event dict has its ``_timestamp`` field injected
    from the matching ``events.timestamp`` column.  Rows whose
    ``event_json`` fails to decode are silently dropped.

    Args:
        event_rows: The rows, already fetched.

    Returns:
        List of event dicts with ``_timestamp`` injected.
    """
    decoded = (_decode_event_row(r) for r in event_rows)
    return [ev for ev in decoded if ev is not None]


def _load_task_events_by_seq(
    task_id: str, spans: list[tuple[int, int]],
) -> dict[int, dict[str, object]]:
    """Load the events of *task_id* whose ``seq`` lies in one of *spans*.

    The part of a transcript a lazily loaded chat asks for
    (``server/lazy_replay.py``): only these rows leave the database.
    Decoded like every transcript loader's (oversized rows clipped,
    undecodable rows left out), outside the read lock.

    Args:
        task_id: Primary key of the ``task_history`` row.
        spans: ``(first seq, last seq)`` ranges, ascending and disjoint.

    Returns:
        The events by ``seq``, in ``seq`` order.
    """
    db = _get_db()
    with _rw_lock.read_lock():
        rows = _select_event_rows(db, task_id, spans)
    events: dict[int, dict[str, object]] = {}
    for r in rows:
        ev = _decode_event_row(r)
        if ev is not None:
            events[r["seq"]] = ev
    return events


#: The events of the model's streamed words, nine in ten of a
#: transcript's: its layout reads their type and nothing else.
STREAM_EVENT_TYPES = ("thinking_start", "thinking_delta", "thinking_end", "text_delta", "text_end")
#: The fields of any other event the layout reads, the ``facts`` of
#: :func:`_scan_task_events`.
EVENT_SCAN_FIELDS = (
    "name", "steer", "early", "is_error", "command", "manual", "success",
    "total_steps", "step_count", "ts", "promptIds", "deleted",
)
#: SQL counting the ``images`` entries of event ``j`` that embed a
#: picture (a non-empty ``b64`` string); ``{also}`` narrows the count.
_EVENT_IMAGES_SQL = (
    "CASE WHEN pictures THEN ("
    "SELECT count(*) FROM json_each(j, '$.images') WHERE type = 'object' "
    "AND json_type(value, '$.b64') = 'text' AND json_extract(value, '$.b64') <> ''{also}"
    ") ELSE 0 END"
)
#: The light scan of :func:`_scan_task_events`.  ``j`` is NULL for a
#: row :func:`_select_event_rows` clips or the decoder drops (too
#: long, not JSON, not an object).  Each ``LIMIT -1`` keeps SQLite
#: from merging the subquery into its parent, which would parse the
#: event once per use of ``j`` and ``type`` instead of once.
_EVENT_SCAN_SQL = (
    "SELECT seq, timestamp, j IS NULL AS odd, type, "
    f"CASE WHEN type IS NULL OR type NOT IN ({', '.join(map(repr, STREAM_EVENT_TYPES))}) "
    f"THEN json_extract(j, {', '.join(repr('$.' + f) for f in EVENT_SCAN_FIELDS)}) END AS facts, "
    "CASE WHEN type = 'system_output' THEN json_type(j, '$.text') = 'text' END AS merges, "
    "CASE WHEN type = 'usage_info' AND json_extract(j, '$.total_steps') IS NULL "
    "THEN substr(json_extract(j, '$.text'), 1, 1000) END AS usage_text, "
    f"{_EVENT_IMAGES_SQL.format(also='')} AS images, "
    + _EVENT_IMAGES_SQL.format(
        also=" AND json_type(value, '$.mime') = 'text' AND json_extract(value, '$.mime') <> ''",
    )
    + " AS media "
    "FROM (SELECT seq, timestamp, j, json_extract(j, '$.type') AS type, "
    "json_type(j, '$.images') = 'array' AS pictures "
    "FROM (SELECT seq, timestamp, CASE WHEN length(event_json) <= ? "
    "AND json_valid(event_json) AND json_type(event_json) = 'object' THEN event_json END AS j "
    "FROM events WHERE task_id = ? AND seq <= ? ORDER BY seq LIMIT -1) LIMIT -1)"
)


def _scan_task_events(task_id: str, upto: int) -> list[sqlite3.Row]:
    """Scan the events of *task_id* up to ``seq`` *upto* without loading their bodies, in seq order.

    One row per event: its ``seq``, its row ``timestamp``, its
    ``type``, how many pictures it embeds (``images``; ``media``: with
    a mime type) and, unless it is one of :data:`STREAM_EVENT_TYPES`,
    its ``facts``: the JSON array of its :data:`EVENT_SCAN_FIELDS`,
    which is all a transcript's layout reads of it besides ``merges``
    (a ``system_output`` whose ``text`` is a string) and
    ``usage_text`` (the head of the text of a ``usage_info`` without
    ``total_steps``).  A row with ``odd`` set is one the decoder clips
    or drops; its other columns are NULL and
    :func:`_load_task_events_by_seq` says what it decodes to.  Costs
    what loading the transcript costs the database and sends nothing
    of it on.

    Nothing is flushed here: the stamp *upto* comes from was read
    behind the flush (:func:`_task_events_stamp`), and an event
    queued since lies past *upto*, outside the scan.

    Args:
        task_id: Primary key of the ``task_history`` row.
        upto: The ``seq`` of the last event to scan: the last of the
            state the scan is of (:func:`_task_events_stamp`).
    """
    db = _get_db()
    with _rw_lock.read_lock():
        return db.execute(_EVENT_SCAN_SQL, (MAX_EVENT_ROW_CHARS, task_id, upto)).fetchall()


def _task_events_stamp(task_id: str, upto: int | None = None) -> tuple[object, int, int]:
    """What tells one state of *task_id*'s stored transcript from the next.

    The database, how many events the task has in it and the last
    one's ``seq`` (-1 without events): events are appended to a task
    and deleted with it, never changed, so a scan of the transcript up
    to that ``seq`` (:func:`_scan_task_events`) holds for as long as
    its stamp does, and the stamp of an earlier state is read again by
    its last ``seq``.  Read from the index alone.

    Args:
        task_id: Primary key of the ``task_history`` row.
        upto: The ``seq`` of the last event of the state asked for;
            ``None`` for the present one.
    """
    _flush_chat_events(task_id)
    db = _get_db()
    with _rw_lock.read_lock():
        count, last = db.execute(
            "SELECT count(*), coalesce(max(seq), -1) FROM events "
            "WHERE task_id = ? AND seq <= coalesce(?, seq)",
            (task_id, upto),
        ).fetchone()
    return (_caches_db_key, count, last)


def _first_piece_kept(
    task_id: str, stamp: tuple[object, int, int], layout: int,
) -> dict[str, Any] | None:
    """The first piece kept of *task_id*'s lazily loaded transcript, if it still holds.

    Args:
        task_id: Primary key of the ``task_history`` row.
        stamp: The transcript's present state (:func:`_task_events_stamp`).
        layout: The version of the layout the piece must be of.

    Returns:
        What :func:`_keep_first_piece` was given for this state and
        layout; ``None`` when nothing was, or what was kept cannot be
        read.
    """
    db = _get_db()
    with _rw_lock.read_lock():
        row = db.execute(
            "SELECT piece FROM first_pieces WHERE task_id = ? AND events = ? "
            "AND last_seq = ? AND layout = ?",
            (task_id, stamp[1], stamp[2], layout),
        ).fetchone()
    try:
        return cast("dict[str, Any]", json.loads(row[0])) if row else None
    except ValueError:
        return None


def _keep_first_piece(
    task_id: str, stamp: tuple[object, int, int], layout: int, piece: dict[str, Any],
) -> None:
    """Keep *piece* as the first piece of *task_id*'s lazily loaded transcript at *stamp*.

    Nothing is kept of a task deleted meanwhile.  Nothing is kept
    either while the database cannot be written (a read-only one, a
    writer of another process in the way): the piece is then laid out
    again the next time the chat is opened.  Such a writer is not
    waited for: the chat being opened would wait with it, and behind
    the write lock held meanwhile every reader of this process.

    Args:
        task_id: Primary key of the ``task_history`` row.
        stamp: The state of the transcript the piece was laid out from
            (:func:`_task_events_stamp`).
        layout: The version of the layout that made the piece.
        piece: The piece, JSON-serializable.
    """
    db = _get_db()
    try:
        with _rw_lock.write_lock():
            db.execute("PRAGMA busy_timeout=0")
            try:
                with _immediate_txn(db):
                    db.execute(
                        "INSERT OR REPLACE INTO first_pieces "
                        "(task_id, events, last_seq, layout, piece) SELECT ?, ?, ?, ?, ? "
                        "WHERE EXISTS (SELECT 1 FROM task_history WHERE id = ?)",
                        (task_id, stamp[1], stamp[2], layout, json.dumps(piece), task_id),
                    )
            finally:
                db.execute(f"PRAGMA busy_timeout={_BUSY_SLICE_MS}")
    except sqlite3.Error:
        logger.debug("first piece of task %s not kept", task_id, exc_info=True)


#: An event row longer than this is clipped by SQLite instead of being
#: loaded (see :func:`_select_event_rows`).  Generous enough
#: for a ``tool_result`` carrying a few embedded screenshots.
MAX_EVENT_ROW_CHARS = 4 * 1024 * 1024
#: How much of an oversized row's ``text`` survives.
MAX_EVENT_TEXT_CHARS = 200_000
#: An oversized row whose fields other than ``text`` fit in this many
#: characters keeps them all (its bulk was the text); otherwise only
#: the type is known and the row becomes a note.
MAX_EVENT_REST_CHARS = 64 * 1024


def _clipped_event_row(
    big_type: object, big_text: object, big_rest: object, size: int,
) -> dict[str, object] | None:
    """Build the stand-in for an event row too large to load.

    Args:
        big_type: The row's ``type`` (``None`` for malformed JSON).
        big_text: The first :data:`MAX_EVENT_TEXT_CHARS` characters of
            its ``text`` (``None`` when the event has no text).
        big_rest: The event without its ``text``, when that fits in
            :data:`MAX_EVENT_REST_CHARS` (``None`` otherwise).
        size: The row's length in characters.

    Returns:
        A clipped copy of a text-bearing event (its other fields kept
        when *big_rest* is available), a ``system_output`` note for
        any other, or ``None`` for a malformed row.
    """
    if not isinstance(big_type, str):
        return None
    if isinstance(big_text, str):
        rest: dict[str, object] = (
            json.loads(big_rest) if isinstance(big_rest, str) else {"type": big_type}
        )
        rest["text"] = big_text + (
            f"\n... [truncated: this {big_type} event was {size // 1_000_000} MB] ...\n"
        )
        return rest
    return {
        "type": "system_output",
        "text": f"[a {big_type} event of {size // 1_000_000} MB was not replayed]",
    }


def _events_session_dict(
    row: sqlite3.Row, event_rows: list[sqlite3.Row],
) -> dict[str, object]:
    """Build the replay-session dict shared by every chat-events loader.

    Decodes the event rows of :func:`_select_event_rows` and needs
    no lock: the loaders call it after leaving ``_rw_lock.read_lock()``
    so the JSON work of a large transcript never blocks the writer.

    Args:
        row: A ``task_history`` row from ``_HISTORY_SELECT``.
        event_rows: Its raw event rows (``[]`` for a deferred replay).

    Returns:
        Dict with ``task``, ``task_id``, ``events``, ``chat_id``, and
        ``extra`` keys (``task`` through :func:`_safe_str`: the dict is
        JSON-bound, and a hand-edited database can hold a BLOB there).
    """
    return {
        "task": _safe_str(row["task"]),
        "task_id": str(row["id"]),
        "events": _decode_event_rows(event_rows),
        "chat_id": str(row["chat_id"] or ""),
        "extra": _row_to_extra_json(row) or "",
    }


def _load_events_session_row(
    where_sql: str,
    params: tuple[object, ...],
    with_events: bool,
) -> dict[str, object] | None:
    """Load one ``task_history`` row and its events as a session dict.

    Shared engine of :func:`_load_latest_chat_events_by_chat_id` and
    :func:`_load_chat_events_by_task_id` — runs ``_HISTORY_SELECT``
    plus *where_sql* under the read lock and converts the first
    matching row via :func:`_events_session_dict`.

    Args:
        where_sql: SQL appended to ``_HISTORY_SELECT`` (the
            WHERE/ORDER BY/LIMIT clauses).
        params: Bind parameters for *where_sql*.
        with_events: ``False`` skips the events table (``events`` is
            then ``[]``).

    Returns:
        A dict with ``task`` (str), ``task_id`` (str), ``events``
        (list of event dicts), ``chat_id`` (str), and ``extra`` (str,
        JSON metadata), or ``None`` when no row matches.
    """
    db = _get_db()
    with _rw_lock.read_lock():
        row = db.execute(_HISTORY_SELECT + where_sql, params).fetchone()
        if row is None:
            return None
        event_rows = _select_event_rows(db, str(row["id"])) if with_events else []
    return _events_session_dict(row, event_rows)


def _load_latest_chat_events_by_chat_id(
    chat_id: str,
    visible: _RowFilter = _EVERY_ROW,
) -> dict[str, object] | None:
    """Load the latest task of a chat session, without its events.

    Finds the most recent NON-sub-agent task in the given chat session
    that *visible* keeps and returns its row as a session dict.  Its
    events are read by its id (:func:`_load_chat_events_by_task_id`,
    or in pieces: ``server/lazy_replay.py``).
    Sub-agent rows (``extra.subagent`` present, identified by a
    non-NULL ``parent_task_id`` column) share the parent's ``chat_id``
    and are persisted AFTER the parent row, so a chat-id-only lookup
    (e.g. the chat page's post-restart ``resumeSession``) must skip them —
    otherwise a restored parent tab would replay the last sub-agent's
    events and be styled as a sub-agent tab.  Sub-agent rows are only
    ever loaded explicitly by task id
    (:func:`_load_chat_events_by_task_id`).

    Args:
        chat_id: The string chat session identifier.
        visible: The rows the asker may see
            (``kiss.server.access.visible_tasks_sql``): the chat is
            shown task by task, so its latest task is the latest of
            those.

    Returns:
        A dict with ``task`` (str), ``task_id`` (str), ``events``
        (``[]``), ``chat_id`` (str), and ``extra`` (str, JSON
        metadata), or ``None`` if chat_id is ``""`` or has no
        non-sub-agent task among the visible ones.
    """
    if not chat_id:
        return None
    visible_sql, visible_params = visible
    return _load_events_session_row(
        f"WHERE chat_id = ? AND {NOT_SUBAGENT} {visible_sql}"
        "ORDER BY timestamp DESC, rowid DESC LIMIT 1",
        (chat_id, *visible_params),
        False,
    )


def _load_chat_events_by_task_id(
    task_id: str,
    with_events: bool = True,
) -> dict[str, object] | None:
    """Load a specific task and its events by the task row ID.

    Unlike ``_load_latest_chat_events_by_chat_id`` which always picks
    the most recent task in a chat session, this loads the exact task
    identified by *task_id*.

    Args:
        task_id: The primary key of the ``task_history`` row.
        with_events: ``False`` skips the events table (``events`` is
            then ``[]``).

    Returns:
        A dict with ``task`` (str), ``task_id`` (str), ``events``
        (list of event dicts), ``chat_id`` (str), and ``extra`` (str,
        JSON metadata), or ``None`` if no such row exists.
    """
    return _load_events_session_row("WHERE id = ?", (task_id,), with_events)


def _load_all_chat_events_by_chat_id(
    chat_id: str,
    max_json_bytes: int | None = None,
    visible: _RowFilter = _EVERY_ROW,
) -> tuple[list[dict[str, object]], bool]:
    """Load every task of a chat session and its events, oldest first.

    Powers the daemon's ``shareChatTasks`` command: the chat page
    exports a chat as one standalone HTML page and needs the
    transcripts of ALL of the chat's tasks, not just the latest one
    (:func:`_load_latest_chat_events_by_chat_id`) — earlier tasks are
    no longer in the page's DOM after a reload, because a session
    replay repaints only one task.  Sub-agent rows are skipped exactly
    like the latest-task lookup skips them: they replay inside their
    parent's transcript, not as chat tasks of their own.

    The rows are walked newest first so a *max_json_bytes* budget can
    stop BEFORE fetching an oversized chat's older transcripts — the
    newest ones are the ones the page cannot redraw from its own
    DOM — instead of materializing every event and discarding the
    surplus afterwards.  Each task's rows are fetched under their own
    read lock and decoded (and measured) outside it, so a long export
    never holds the writer-preferring lock for more than one SELECT.

    Args:
        chat_id: The string chat session identifier.
        max_json_bytes: Optional byte budget; each task is charged the
            UTF-8 length of its JSON encoding, and loading stops at
            the first task that does not fit.  ``None`` loads all.
        visible: Only the tasks this filter keeps: those the asker may
            read (:data:`_RowFilter`).  A task it leaves out is not
            fetched and costs nothing of the budget, so it cannot
            crowd out an older one the asker may read.

    Returns:
        ``(tasks, truncated)``.  *tasks* is ordered by ``timestamp
        ASC, rowid ASC`` (the order the tasks ran in), each dict with
        ``task`` (str), ``task_id`` (str), ``events`` (list of event
        dicts), ``chat_id`` (str), and ``extra`` (str, JSON metadata);
        empty when *chat_id* is ``""`` or names no non-sub-agent
        tasks.  *truncated* is True when the budget dropped at least
        one (oldest) task.
    """
    if not chat_id:
        return [], False
    out: list[dict[str, object]] = []
    truncated = False
    budget = max_json_bytes
    db = _get_db()
    with _rw_lock.read_lock():
        rows = db.execute(
            _HISTORY_SELECT
            + f"WHERE chat_id = ? AND {NOT_SUBAGENT} {visible[0]}"
            "ORDER BY timestamp DESC, rowid DESC",
            (chat_id, *visible[1]),
        ).fetchall()
    for row in rows:
        with _rw_lock.read_lock():
            event_rows = _select_event_rows(db, str(row["id"]))
        entry = _events_session_dict(row, event_rows)
        if budget is not None:
            budget -= len(json.dumps(entry))  # ASCII, so its bytes: no copy to count them
            if budget < 0:
                truncated = True
                break
        out.append(entry)
    out.reverse()
    return out, truncated


def _load_subagent_rows_by_parent_task_id(parent_task_id: str) -> list[dict[str, object]]:
    """Return persisted sub-agent rows whose parent is *parent_task_id*, without their events.

    Used by :meth:`AgentServer._replay_session` when the user clicks
    a parent task in the history sidebar: every sub-agent fanned out
    by the parent's ``run_parallel`` tool call is reopened in its own
    sub-agent tab so the loaded view mirrors the live execution
    layout.

    A sub-agent row is identified by its ``parent_task_id`` column
    matching *parent_task_id* — the dedicated column written for a
    run submitted with ``parentTaskId`` (a ``run_agent`` sub-task; the
    ``extra`` payload's ``subagent`` object is synthesized back from
    this column by :func:`_row_to_extra_json`).

    The sub-agent tabs are being announced, their transcripts
    deferred: each is read by its task id when its tab asks for it.

    Args:
        parent_task_id: Primary key (32-hex UUID TEXT id) of the
            parent ``task_history`` row.

    Returns:
        List of dicts ordered by ``rowid`` ASC (the order in which
        the parent enqueued sub-agents).  Each dict has ``task_id``
        (str, the row's UUID TEXT id), ``task`` (str), ``chat_id``
        (str), ``events`` (``[]``), and ``extra`` (str, JSON metadata
        synthesized by :func:`_row_to_extra_json`).
        Empty list when no sub-agent rows exist.
    """
    if not isinstance(parent_task_id, str) or not parent_task_id:
        return []
    db = _get_db()
    with _rw_lock.read_lock():
        rows = db.execute(
            _HISTORY_SELECT
            + "WHERE parent_task_id = ? ORDER BY rowid ASC",
            (parent_task_id,),
        ).fetchall()
    return [_events_session_dict(row, []) for row in rows]


def _get_adjacent_task_by_chat_id(
    chat_id: str, current_task_id: str | None, direction: str, with_events: bool = True,
    visible: _RowFilter = _EVERY_ROW,
) -> dict[str, object] | None:
    """Return the adjacent task within a chat session, relative to *current_task_id*.

    Args:
        chat_id: The string chat session identifier.
        current_task_id: The DB row id of the current task used to find
            the reference timestamp within the chat.  Using the row id
            (rather than the task description string) ensures that
            duplicate task texts within the same chat are navigated
            unambiguously.
        direction: ``"prev"`` for the earlier task, ``"next"`` for the
            later task in the same chat session.
        with_events: ``False`` skips the events table (``events`` is
            then ``[]``).
        visible: Only the rows this filter keeps count: the tasks the
            asker may not see (``access.visible_tasks_sql``) are
            stepped over.

    Returns:
        A dict with ``task`` (str), ``task_id`` (str) and ``events``
        (list of event dicts), or ``None`` if no adjacent task exists.
    """
    if not chat_id or current_task_id is None:
        return None
    db = _get_db()
    with _rw_lock.read_lock():
        row = db.execute(
            "SELECT rowid, id, timestamp FROM task_history "
            "WHERE id = ? AND chat_id = ?",
            (current_task_id, chat_id),
        ).fetchone()
        if not row:
            return None
        ts = row["timestamp"]
        cur_rowid = row["rowid"]
        cmp, order = ("<", "DESC") if direction == "prev" else (">", "ASC")
        adj = db.execute(
            _HISTORY_SELECT
            + "WHERE chat_id = ? "
            f"AND (timestamp {cmp} ? OR (timestamp = ? AND rowid {cmp} ?)) "
            f"AND {NOT_SUBAGENT} {visible[0]}"
            f"ORDER BY timestamp {order}, rowid {order} LIMIT 1",
            (chat_id, ts, ts, cur_rowid, *visible[1]),
        ).fetchone()
        if not adj:
            return None
        event_rows = _select_event_rows(db, str(adj["id"])) if with_events else []
    # The synthesized extra lets the replay reply builder attach
    # a task_settings event for rows that predate the event.
    return _events_session_dict(adj, event_rows)


def _load_chat_context(chat_id: str) -> list[_HistoryEntry]:
    """Load all tasks and results for a chat session in chronological order.

    Sub-agent rows (those with a non-empty ``parent_task_id`` column —
    set on the task row of every run submitted with ``parentTaskId``,
    a ``run_agent`` sub-task) are filtered out via the shared
    ``NOT_SUBAGENT`` SQL predicate.  Sub-agent
    tasks/results are an internal implementation detail of the
    parent's ``run_parallel`` tool call; surfacing them in the chat
    context would (a) fill the text the composer's ghost completion
    draws on (:func:`_load_chat_context_text`) with N copies of every
    fan-out task, and (b) cause the parent tab's history panel to
    list the sub-agent rows alongside the parent task that already
    summarises them.  A task's prompt is built from its own path in
    the chat's tree instead (:func:`_load_task_lineage`).

    Args:
        chat_id: The string chat session identifier.

    Returns:
        List of dicts with ``task`` and ``result`` keys, ordered by
        timestamp ascending (oldest first), excluding sub-agent rows.
    """
    if not chat_id:
        return []
    db = _get_db()
    with _rw_lock.read_lock():
        rows = db.execute(
            "SELECT task, result FROM task_history "
            f"WHERE chat_id = ? AND {NOT_SUBAGENT} "
            "ORDER BY timestamp ASC, rowid ASC",
            (chat_id,),
        ).fetchall()
    return [{"task": r["task"], "result": r["result"]} for r in rows]


#: One step of :func:`_load_task_lineage`: a task's text and result, and
#: its parent in its chat's tree.  The parent is the first of these that
#: names a row: the task it recorded (``chat_parent_id``), the task that
#: dispatched it (a sub-agent's ``parent_task_id``), the task just
#: before it in its chat (``NOT_SUBAGENT`` binds to ``p`` there).
_LINEAGE_STEP = (
    "SELECT t.task, t.result, COALESCE("
    "(SELECT p.id FROM task_history p WHERE p.id = t.chat_parent_id), "
    "(SELECT p.id FROM task_history p WHERE p.id = t.parent_task_id), "
    "(SELECT p.id FROM task_history p "
    f"WHERE p.chat_id = t.chat_id AND p.chat_id != '' AND {NOT_SUBAGENT} "
    "AND (p.timestamp, p.rowid) < (t.timestamp, t.rowid) "
    "ORDER BY p.timestamp DESC, p.rowid DESC LIMIT 1), "
    "'') AS parent "
    "FROM task_history t WHERE t.id = ? "
)


def _load_task_lineage(task_id: str, visible: _RowFilter = _EVERY_ROW) -> list[_HistoryEntry]:
    """Load the tasks and results on the path from a tree's root to a task.

    The tasks of a chat form a tree whose root is the chat's first
    task.  Each row records the task it continues (``chat_parent_id``,
    see :func:`_add_task`); a row that records none, or one deleted
    since, continues the task that dispatched it when it is a
    sub-agent's and else the task just before it in its chat (a row
    from before the parent was recorded ran after that one).  So the
    path exists for every row, whatever was deleted or synced in from
    another machine, and it is what a task continuing *task_id* is
    given as its previous tasks
    (:meth:`ChatSorcarAgent.build_chat_prompt`).

    The path is cut at the first task *visible* drops: what a task
    inherits from the tasks before it stops at what its sender may
    read, so the tasks from there to the root are not loaded.

    Traversal is cycle-safe (each row id is visited at most once).

    Args:
        task_id: The ``task_history.id`` the path leads to.
        visible: The rows the reader may read (:data:`_RowFilter`, of
            ``access.visible_tasks_sql``); every row by default.

    Returns:
        List of dicts with ``task`` and ``result`` keys, the root
        (or the oldest task below the cut) first and the *task_id*
        row last.  Empty when *task_id* is empty, has no persisted
        row or is dropped by *visible*.
    """
    db = _get_db()
    rows: list[sqlite3.Row] = []
    seen: set[str] = set()
    current = task_id
    where, params = visible
    with _rw_lock.read_lock():
        while current and current not in seen:
            seen.add(current)
            row = db.execute(_LINEAGE_STEP + where, (current, *params)).fetchone()
            if row is None:
                break
            rows.append(row)
            current = str(row["parent"])
    return [{"task": r["task"], "result": r["result"]} for r in reversed(rows)]


def _load_chat_context_text(chat_id: str) -> str:
    """Return the joined task+result text for *chat_id* with caching.

    Concatenates the ``task`` and ``result`` strings of every entry
    returned by :func:`_load_chat_context` with newline separators.
    The joined string is cached in ``_chat_context_text_cache`` and
    automatically invalidated by :func:`_add_task` and
    :func:`_save_task_result` so callers (notably the ghost-text
    autocomplete, which calls this on every keystroke) never re-run
    the SQL or rejoin the text while the chat context is unchanged.
    That invalidation reaches this process only, so an entry is also
    dropped once another connection committed, in this process or
    another (a CLI run, a database sync): the entry records the
    connection that read it and its ``PRAGMA data_version`` then,
    which every other connection's commit changes.

    Args:
        chat_id: The string chat session identifier.  Empty string
            short-circuits to ``""``.

    Returns:
        Newline-joined concatenation of every prior task and result
        in the session, or ``""`` when *chat_id* is empty or no prior
        rows exist.
    """
    if not chat_id:
        return ""
    db = _get_db()
    # Read before the rows: a commit landing between the two makes the
    # stored version stale, so the next call reads again.
    with _rw_lock.read_lock():
        version = _safe_int(db.execute("PRAGMA data_version").fetchone()[0], 0)
    cached, snapshot_gen = locked_call(
        _chat_context_cache_lock, _cached_chat_context, chat_id, db, version)
    if cached is not None:
        return cached
    parts: list[str] = []
    for entry in _load_chat_context(chat_id):
        task = entry.get("task")
        result = entry.get("result")
        if isinstance(task, str):
            parts.append(task)
        if isinstance(result, str):
            parts.append(result)
    text = "\n".join(parts)
    locked_call(
        _chat_context_cache_lock, _store_chat_context, chat_id, text, snapshot_gen, db, version)
    return text


def _cached_chat_context(
    chat_id: str, db: sqlite3.Connection, version: int,
) -> tuple[str | None, int]:
    """Return the cached text of *chat_id* (None when absent or stale) and the cache generation.

    The entry is current while *db* is the connection that filled it
    and *version*, its ``PRAGMA data_version`` now, is the one read
    then: no other connection has committed since.
    """
    entry = _chat_context_text_cache.get(chat_id)
    if entry is None or entry[1] is not db or entry[2] != version:
        return None, _chat_context_cache_gen
    return entry[0], _chat_context_cache_gen


def _store_chat_context(
    chat_id: str, text: str, snapshot_gen: int, db: sqlite3.Connection, version: int,
) -> None:
    """Cache *text* for *chat_id* unless the cache changed since *snapshot_gen*."""
    if _chat_context_cache_gen == snapshot_gen:
        _chat_context_text_cache[chat_id] = (text, db, version)


def _load_model_usage() -> dict[str, tuple[int, float]]:
    """Return each picked model's ``(pick count, epoch seconds of its last pick)``.

    Both come from one read of the model's row, so the pair is one the
    table held: a pick another process commits meanwhile shows whole
    or not at all, never dated but uncounted.  The date is ``0`` for a
    model picked only before picks were dated.
    """
    db = _get_db()
    with _rw_lock.read_lock():
        rows = db.execute("SELECT model, count, last_used FROM model_usage").fetchall()
        return {r["model"]: (r["count"], r["last_used"] or 0) for r in rows}


def _load_last_model() -> str:
    """Return the model picked last under the releases that stored one, or ``""``.

    ``last_model`` of the brand home's ``config.json`` (see
    ``kiss.core.user_config``).  Until 2026-11 every pick in a model
    picker was written there and became the default of new chats; a
    pick is its chat's alone now and the key is no longer written.
    """
    from kiss.core.user_config import load_config

    return str(load_config().get("last_model", "") or "")


def _load_default_model(strict: bool = False, offered: Sequence[str] | None = None) -> str:
    """Return the model of a task that names none and whose chat and project name none.

    In order: ``default_model`` of ``config.json`` (the Settings
    sheet's "Default model"), the model picked last under the releases
    that stored one (:func:`_load_last_model`), ``$KISS_MODEL``, the
    best model for the configured API keys.  One chain for the daemon
    and the ``sorcar`` command.

    Args:
        strict: Raise for a ``config.json`` that is there but cannot be
            read, instead of taking it for one that names no model.
        offered: The names of the models the caller offers.  A source
            that names another (a model an update dropped from the
            catalog, a custom model since removed) is passed over for
            the next one; the last source is returned as it is.
            ``None``: every name is taken.

    Raises:
        OSError: With *strict*, the file cannot be read.
    """
    from kiss.core.user_config import CONFIG_PATH, _read_stored_config, sanitize_config

    stored = sanitize_config(_read_stored_config(CONFIG_PATH, strict=strict))
    for model in (
        stored.get("default_model"), stored.get("last_model"), os.environ.get("KISS_MODEL"),
    ):
        if model and (offered is None or model in offered):
            return str(model)
    return get_default_model()


def _record_model_usage(model: str) -> None:
    """Count and date a pick of *model* (the ``model_usage`` table).

    The model picker lists the models picked last first, then the
    others ever picked by how often.  A pick changes no default.

    Args:
        model: The picked model.
    """
    db = _get_db()
    with _rw_lock.write_lock():
        db.execute(
            "INSERT INTO model_usage (model, count, last_used) VALUES (?, 1, ?) "
            "ON CONFLICT(model) DO UPDATE SET count = count + 1, last_used = excluded.last_used",
            (model, time.time()),
        )


def _load_file_usage() -> dict[str, int]:
    """Return file usage counts ordered oldest-first (by last_used).

    The returned dict preserves insertion order so that callers can
    derive recency from key position.
    """
    db = _get_db()
    with _rw_lock.read_lock():
        rows = db.execute(
            "SELECT path, count FROM file_usage ORDER BY last_used ASC"
        ).fetchall()
        return {r["path"]: r["count"] for r in rows}


def _record_file_usage(path: str) -> None:
    """Increment the access count for a file path atomically.

    The table is capped at ``_MAX_FILE_USAGE_ENTRIES`` rows: a new
    path at the cap evicts the least recently used one first (see
    :func:`_evict_for_new_key`).
    """
    _capped_upsert(
        "file_usage", "path", path, _MAX_FILE_USAGE_ENTRIES, "last_used ASC",
        "INSERT INTO file_usage (path, count, last_used) VALUES (?, 1, ?) "
        "ON CONFLICT(path) DO UPDATE SET count = count + 1, last_used = ?",
        (path,),
    )


# The private stores whose SQL runs on every connection (_open_db_connection)
# are loaded with this module, on the thread that imports it, so that no
# thread loads them while it opens its connection: a Stop that lands inside
# an import leaks the import system's lock, and every thread that connects
# afterwards would wait for it for the life of the process.  At the end of
# the file because both stores import names from it.
singularity.module("userchat.groups_store")
singularity.module("multiuser.shares_store")
