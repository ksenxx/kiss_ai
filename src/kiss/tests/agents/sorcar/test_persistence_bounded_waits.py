# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Read-only and journal paths must not wait on another process's locks.

Two waits in ``persistence`` were unbounded or needless:

* Every new per-thread connection ran the column migration under
  ``BEGIN IMMEDIATE`` even when no column was missing, so the first
  ``_get_db()`` of a thread (a history request, a sub-agent) sat in
  SQLite's 30 s ``busy_timeout`` behind any other process's write
  transaction, holding the ``_rw_lock`` read token for that whole wait.
* ``_journal_file_lock`` took the cross-process ``flock`` with no
  timeout, so a peer wedged under the journal lock stalled every
  ``_flush_chat_events`` (and so every final-result save) in this
  daemon for as long as it held the file.

What a journal write does once that timeout fires is pinned here too.
It must never touch the shared file without the lock: the holder may
be the prune replacing the sidecar's inode or a replayer unlinking the
snapshot it just claimed, and a record written into either inode is
gone.  A final result (task thread) goes to a private spill file that
the loader reads and the next prune folds in; a failed-events batch
(writer thread) waits longer, because its rows should land in the live
sidecar in order, but past ``_JOURNAL_APPEND_TIMEOUT_S`` it is spilled
to a private file that the next locked append or replay claims as a
snapshot AFTER the live sidecar, so a wedged peer can never hang the
task thread's final flush and the transcript order survives.

Also here: ``_record_file_usage`` trims a ``file_usage`` table that is
already past its cap back down to it.

Also here: the metadata backfill honours the ``success`` column the
live finalizer honours, so ``--refresh`` reproduces the daemon's tags.

Also here: the wait a statement does make for another process's write
transaction (30 s at most) is taken in slices, so the Stop of a task
reaches a thread in it; its length, SQLite's error at its end and the
refusals SQLite makes without waiting are those of one unbroken wait.

Everything is real: a real second connection holding SQLite's write
lock, a real second OS process holding the kernel file lock, real
threads and the real module state.  Nothing is mocked or patched.
"""

from __future__ import annotations

import functools
import json
import os
import sqlite3
import subprocess
import sys
import threading
import time
import traceback
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import FrameType

import pytest

from kiss.agents.sorcar import persistence
from kiss.agents.sorcar.history_columns import (
    ADDED_TASK_COLUMNS,
    TASK_TABLE,
    missing_columns,
)
from kiss.agents.sorcar.task_metadata import backfill_task_metadata
from kiss.core import file_lock
from kiss.core.tool_interrupt import inject_async_exception
from kiss.tests.agents.sorcar import rwlock_probe
from kiss.tests.conftest import is_root, made_unreadable

_HOLD_WRITE_SCRIPT = """
import sqlite3, sys
db = sqlite3.connect(sys.argv[1], isolation_level=None)
db.execute("BEGIN IMMEDIATE")
open(sys.argv[2], "w").close()
sys.stdin.readline()
db.execute("ROLLBACK")
"""

_HOLD_LOCK_SCRIPT = """
import sys, time
from kiss.core.file_lock import lock_exclusive
handle = open(sys.argv[1], "a+")
lock_exclusive(handle)
open(sys.argv[2], "w").close()
time.sleep(float(sys.argv[3]))
"""


def wait_until_ready(child: subprocess.Popen[str], ready: Path) -> None:
    """Wait for *child* to create *ready*; kill and reap it if it exits or takes 20 s."""
    deadline = time.monotonic() + 20.0
    while not ready.exists():
        if child.poll() is not None or time.monotonic() > deadline:
            child.kill()
            child.wait(10)
            raise AssertionError(f"the child never created {ready.name}")
        time.sleep(0.02)


@contextmanager
def child_running(
    script: str, *args: str, ready: Path, stdin: int | None = None,
) -> Iterator[subprocess.Popen[str]]:
    """Run *script* in a child process until the block ends, from when it has created *ready*.

    The child is killed and reaped when the block ends, however it ends.
    """
    child = subprocess.Popen(
        [sys.executable, "-c", script, *args], stdin=stdin, text=True,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
    )
    try:
        wait_until_ready(child, ready)
        yield child
    finally:
        child.kill()
        child.wait(10)
        if child.stdin is not None:
            child.stdin.close()


def get_db_on_new_thread(done: threading.Event, errors: list[BaseException]) -> None:
    """Thread body: open this thread's connection, then signal *done*."""
    try:
        persistence._get_db()
    except BaseException as exc:
        errors.append(exc)
    finally:
        persistence._close_thread_db()
        done.set()


def test_a_new_thread_connects_while_a_peer_holds_the_write_lock(kiss_home: Path) -> None:
    """A complete schema needs no write lock: the connection opens at once."""
    persistence._get_db()  # creates the full schema on the main thread
    peer = sqlite3.connect(str(persistence._DB_PATH), isolation_level=None, timeout=1)
    peer.execute("BEGIN IMMEDIATE")
    done = threading.Event()
    errors: list[BaseException] = []
    opener = threading.Thread(target=get_db_on_new_thread, args=(done, errors), daemon=True)
    try:
        opener.start()
        # A connection that needed the write lock waits as long as the peer holds it.
        finished = done.wait(20.0)
    finally:
        peer.execute("ROLLBACK")
        peer.close()
        if opener.ident is not None:
            opener.join(30)
    assert finished, "the new thread's _get_db() waited for the peer's transaction"
    assert errors == []


def test_a_missing_column_is_still_added_with_its_backfill(kiss_home: Path) -> None:
    """The write transaction is taken only when a column is absent, and then adds it."""
    conn = sqlite3.connect(str(persistence._DB_PATH), isolation_level=None)
    persistence._init_tables(conn)
    assert missing_columns(conn, TASK_TABLE, ADDED_TASK_COLUMNS) == []
    conn.execute("ALTER TABLE task_history DROP COLUMN sea")
    assert [name for name, _ in missing_columns(conn, TASK_TABLE, ADDED_TASK_COLUMNS)] == ["sea"]
    persistence._add_missing_columns(conn)
    assert missing_columns(conn, TASK_TABLE, ADDED_TASK_COLUMNS) == []
    assert not conn.in_transaction
    conn.close()


def note_busy_attempt(busy: threading.Event, frame: FrameType, event: str, arg: object) -> None:
    """Profile hook (*busy* bound): set *busy* once SQLite has refused an attempt as busy."""
    sliced = persistence._LockedCursor._wait_out_busy.__code__
    if event == "c_exception" and frame.f_code is sliced:
        busy.set()


def record_a_file_on_new_thread(outcome: list[object], busy: threading.Event) -> None:
    """Thread body: one write; *outcome* gets how it ended, then whether a transaction is left.

    *busy* is set once SQLite has made one whole wait of the write for a busy database.
    """
    sys.setprofile(functools.partial(note_busy_attempt, busy))
    try:
        persistence._record_file_usage("waited.py")
        outcome.append("written")
    except BaseException as exc:
        outcome.append(type(exc).__name__)
    finally:
        sys.setprofile(None)
        outcome.append(persistence._get_db().in_transaction)
        persistence._close_thread_db()


def test_a_stop_reaches_a_write_that_waits_for_another_process(kiss_home: Path) -> None:
    """A write behind another process's transaction is stopped at once; left alone, it waits.

    The wait was one C call of up to 30 s (SQLite's busy handler), in
    which no injected exception is raised: the Stop of a task stayed
    pending until the other process let go of the database.
    """
    persistence._get_db()  # the schema: the writers' connections open without a write
    stopped: list[object] = []
    waited: list[object] = []
    stoppee_busy, waiter_busy = threading.Event(), threading.Event()
    stoppee = threading.Thread(
        target=record_a_file_on_new_thread, args=(stopped, stoppee_busy), daemon=True)
    waiter = threading.Thread(
        target=record_a_file_on_new_thread, args=(waited, waiter_busy), daemon=True)
    held = kiss_home / "write-held"
    try:
        with child_running(
            _HOLD_WRITE_SCRIPT, str(persistence._DB_PATH), str(held), ready=held,
            stdin=subprocess.PIPE,
        ) as peer:
            stoppee.start()
            assert stoppee_busy.wait(10.0), "the write never found the database busy"
            assert inject_async_exception(stoppee.ident or 0, KeyboardInterrupt) == 1
            stoppee.join(persistence._BUSY_SLICE_MS / 1000 + 0.9)  # 1 s, unless SQLite is old
            assert not stoppee.is_alive(), "the Stop waited for the other process's transaction"
            assert stopped == ["KeyboardInterrupt", False]
            assert not rwlock_probe.writer(persistence._rw_lock)
            waiter.start()
            assert waiter_busy.wait(10.0), "the write never found the database busy"
            waiter.join(2.0)
            assert waiter.is_alive(), "the write gave up on a database that was busy for 2 s"
            peer.communicate("release\n", timeout=10)
        waiter.join(10.0)
        assert waited == ["written", False]
    finally:
        for thread in (stoppee, waiter):
            if thread.ident is not None:
                thread.join(10.0)
    counts = persistence._get_db().execute("SELECT path, count FROM file_usage").fetchall()
    assert [tuple(row) for row in counts] == [("waited.py", 1)]


def test_a_busy_database_is_given_up_on_after_the_whole_wait_or_where_sqlite_refuses(
    kiss_home: Path,
) -> None:
    """The wait ends in SQLite's own error after its whole length; none is made in SQLite's place.

    SQLite refuses the write of a connection that holds a read
    transaction without waiting (in rollback-journal mode the two
    would wait for each other); repeating the statement must not wait
    for it either.
    """
    saved = persistence._BUSY_TIMEOUT_MS
    persistence._BUSY_TIMEOUT_MS = 500  # the whole wait, shortened
    try:
        db = persistence._get_db()
        for path in ("a.py", "b.py"):
            persistence._record_file_usage(path)
        peer = sqlite3.connect(str(persistence._DB_PATH), isolation_level=None, timeout=1)
        peer.execute("BEGIN IMMEDIATE")
        try:
            started = time.monotonic()
            with pytest.raises(sqlite3.OperationalError, match="database is locked") as info:
                persistence._record_file_usage("c.py")
            elapsed = time.monotonic() - started
            assert info.value.sqlite_errorcode == sqlite3.SQLITE_BUSY
            assert 0.5 <= elapsed < 3.0, f"gave up after {elapsed:.2f}s of a 0.5 s wait"
            assert not db.in_transaction and not rwlock_probe.writer(persistence._rw_lock)
            persistence._BUSY_TIMEOUT_MS = saved  # 30 s: what a wait in SQLite's place would last
            half_read = db.execute("SELECT path FROM file_usage")
            half_read.fetchone()
            started = time.monotonic()
            with pytest.raises(sqlite3.OperationalError, match="database is locked"):
                db.execute("BEGIN IMMEDIATE")
            assert time.monotonic() - started < 1.0, "waited where SQLite does not"
            half_read.close()
        finally:
            peer.close()
    finally:
        persistence._BUSY_TIMEOUT_MS = saved


def test_a_new_database_gets_its_tables_once_a_peer_lets_go_of_it(kiss_home: Path) -> None:
    """The schema script waits for a peer's transaction the whole wait, not for one slice.

    The wait is shortened to three slices, so the first open gives up
    in SQLite's own busy error from the script itself after all three;
    with the peer gone, the next open creates the tables.
    """
    peer = sqlite3.connect(str(persistence._DB_PATH), isolation_level=None, timeout=1)
    peer.execute("PRAGMA journal_mode=WAL")
    peer.execute("BEGIN IMMEDIATE")
    saved = persistence._BUSY_TIMEOUT_MS
    persistence._BUSY_TIMEOUT_MS = 3 * persistence._BUSY_SLICE_MS
    try:
        started = time.monotonic()
        with pytest.raises(sqlite3.OperationalError, match="database is locked") as info:
            persistence._get_db()
        elapsed = time.monotonic() - started
    finally:
        persistence._BUSY_TIMEOUT_MS = saved
        peer.execute("ROLLBACK")
        peer.close()
    assert info.value.sqlite_errorcode == sqlite3.SQLITE_BUSY
    assert "_init_tables" in [frame.name for frame in traceback.extract_tb(info.tb)]
    whole_s = 3 * persistence._BUSY_SLICE_MS / 1000
    assert whole_s <= elapsed < whole_s + 5.0, f"gave up after {elapsed:.2f}s of {whole_s} s"
    assert persistence._get_db().execute("SELECT COUNT(*) FROM task_history").fetchone()[0] == 0


class ReaderInTheWay:
    """A second connection whose half-read SELECT keeps a commit waiting for :attr:`HOLD_S`.

    The database is in rollback-journal mode, where a commit needs
    every reader gone.  The hold outlasts one busy slice, so a wait cut
    to a slice gives up before the reader lets go.
    """

    HOLD_S = max(0.5, 1.5 * persistence._BUSY_SLICE_MS / 1000)

    def __init__(self, path: Path) -> None:
        self.conn = sqlite3.connect(str(path), isolation_level=None, check_same_thread=False)
        self.inserts = 0
        self.timers: list[threading.Timer] = []

    def read(self) -> None:
        """Start the SELECT; a timer thread ends it :attr:`HOLD_S` later."""
        cursor = self.conn.execute("SELECT x FROM t")
        cursor.fetchone()
        timer = threading.Timer(self.HOLD_S, cursor.close)
        try:
            timer.start()
        except BaseException:
            cursor.close()
            raise
        self.timers.append(timer)

    def close(self) -> None:
        """Let the pending reads end, then close the connection."""
        try:
            for timer in self.timers:
                timer.join(10)
        finally:
            self.conn.close()

    def read_before_the_second_insert(self, sql: str) -> None:
        """Trace callback of the writer: the first INSERT commits freely, the second waits."""
        self.inserts += sql.startswith("INSERT")
        if self.inserts == 2:
            self.inserts += 1
            self.read()


def stop_as_the_slice_is_set_back(frame: FrameType, event: str, arg: object) -> None:
    """Profile hook: a Stop for the calling thread as its connection sets the slice back."""
    if (
        event == "call"
        and frame.f_code is persistence._LockedConnection.execute.__code__
        and frame.f_locals["sql"] == f"PRAGMA busy_timeout={persistence._BUSY_SLICE_MS}"
    ):
        sys.setprofile(None)
        inject_async_exception(threading.get_ident(), KeyboardInterrupt)


def commit_stopped_there(conn: sqlite3.Connection, outcome: list[object]) -> None:
    """Thread body: *outcome* gets how the commit ended and the ``busy_timeout`` it left."""
    sys.setprofile(stop_as_the_slice_is_set_back)
    try:
        conn.commit()
    except BaseException as exc:
        outcome.append(type(exc).__name__)
    finally:
        sys.setprofile(None)
    outcome.append(conn.execute("PRAGMA busy_timeout").fetchone()[0])


def test_the_calls_that_run_their_statements_from_c_wait_as_long(tmp_path: Path) -> None:
    """``commit()``, ``with conn:`` and a later set of an autocommit ``executemany`` wait it out.

    None can be repeated from the statement that found the database
    busy: SQLite makes their whole wait, which a slice of it would cut
    short here, and no Stop leaves the connection waiting that way.
    So does the last row of a write that returns rows, where it
    commits.  A statement that is repeated is applied once, also when
    SQLite counted a trigger's change in the attempts it undid.
    """
    path = tmp_path / "journal.db"
    conn = persistence._LockedConnection(path, check_same_thread=False, isolation_level=None)
    conn.execute(f"PRAGMA busy_timeout={persistence._BUSY_SLICE_MS}")  # as _get_db() opens one
    conn.execute("CREATE TABLE t (x INTEGER)")
    conn.executemany("INSERT INTO t VALUES (?)", [(1,), (2,)])
    reader = ReaderInTheWay(path)
    waits = []
    try:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("INSERT INTO t VALUES (3)")
        started = time.monotonic()  # each wait is timed from before its reader starts
        reader.read()
        conn.commit()
        waits.append(time.monotonic() - started)
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("INSERT INTO t VALUES (4)")
            started = time.monotonic()
            reader.read()
        waits.append(time.monotonic() - started)
        conn.set_trace_callback(reader.read_before_the_second_insert)
        started = time.monotonic()
        conn.executemany("INSERT INTO t VALUES (?)", [(5,), (6,)])
        waits.append(time.monotonic() - started)
        conn.set_trace_callback(None)
        returned = conn.execute("WITH v(x) AS (SELECT 7) INSERT INTO t SELECT x FROM v RETURNING x")
        started = time.monotonic()
        reader.read()
        assert [tuple(row) for row in returned.fetchall()] == [(7,)]
        waits.append(time.monotonic() - started)
        conn.execute("CREATE TABLE log (x INTEGER)")
        conn.execute(
            "CREATE TRIGGER logged AFTER INSERT ON t BEGIN INSERT INTO log VALUES (new.x); END",
        )
        started = time.monotonic()
        reader.read()
        conn.execute("INSERT INTO t VALUES (8)")
        waits.append(time.monotonic() - started)
        assert [wait >= reader.HOLD_S for wait in waits] == [True] * 5, waits
        assert [row[0] for row in conn.execute("SELECT x FROM t")] == list(range(1, 9))
        assert [row[0] for row in conn.execute("SELECT x FROM log")] == [8]
        assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == persistence._BUSY_SLICE_MS
        stopped: list[object] = []
        worker = threading.Thread(target=commit_stopped_there, args=(conn, stopped), daemon=True)
        worker.start()
        worker.join(10.0)
        assert stopped == ["KeyboardInterrupt", persistence._BUSY_SLICE_MS]
        conn._unsliced(conn.close)  # closed by the call itself: nothing is left to set back
    finally:
        conn.close()
        reader.close()
    with pytest.raises(sqlite3.ProgrammingError, match="closed database"):
        conn.commit()


def hold_journal_lock_in_subprocess(lock_file: Path, hold_s: float) -> subprocess.Popen[str]:
    """Start a child process that holds the kernel lock on *lock_file* for *hold_s* seconds."""
    locked = lock_file.with_suffix(".locked")
    child = subprocess.Popen(
        [sys.executable, "-c", _HOLD_LOCK_SCRIPT, str(lock_file), str(locked), str(hold_s)],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}, text=True,
    )
    wait_until_ready(child, locked)
    return child


def test_flush_returns_while_a_peer_process_holds_the_journal_lock(kiss_home: Path) -> None:
    """A wedged peer costs ``_flush_chat_events`` at most the lock timeout."""
    persistence._get_db()
    journal = Path(persistence._failed_events_path(str(persistence._DB_PATH)))
    journal.write_text("", encoding="utf-8")  # makes the replay take the lock
    child = hold_journal_lock_in_subprocess(Path(str(journal) + ".lock"), 60.0)
    try:
        started = time.monotonic()
        persistence._flush_chat_events()
        elapsed = time.monotonic() - started
    finally:
        child.kill()
        child.wait()
    assert persistence._JOURNAL_LOCK_TIMEOUT_S <= elapsed < persistence._JOURNAL_LOCK_TIMEOUT_S + 3
    # The replay was skipped, not run unserialised: the live journal is untouched.
    assert journal.exists()


def test_journal_appends_go_through_when_the_lock_holder_is_slow(kiss_home: Path) -> None:
    """An append waits out a slow peer and, past the timeout, still lands.

    The timed-out record goes to a private spill file, never into the
    shared sidecar the lock holder may be rewriting; the next
    uncontended prune folds it into the sidecar.
    """
    persistence._get_db()
    sidecar = Path(persistence._final_results_path(str(persistence._DB_PATH)))
    child = hold_journal_lock_in_subprocess(Path(str(sidecar) + ".lock"), 60.0)
    try:
        persistence._journal_final_result("t1", "done", 1)
        assert not sidecar.exists()
        assert len(persistence._journal_spills(str(sidecar))) == 1
        assert persistence._load_final_results(str(sidecar)) == {
            "t1": {"result": "done", "success": 1},
        }
    finally:
        child.kill()
        child.wait()
    persistence._prune_final_results_journal(str(sidecar))
    assert persistence._journal_spills(str(sidecar)) == []
    assert '"task_id": "t1"' in sidecar.read_text(encoding="utf-8")
    assert persistence._load_final_results(str(sidecar)) == {
        "t1": {"result": "done", "success": 1},
    }


_PAUSED_PRUNE_SCRIPT = """
import os, sys, time
from kiss.agents.sorcar import persistence
sidecar, paused, go = sys.argv[1], sys.argv[2], sys.argv[3]
prune = persistence._prune_final_results_journal.__code__
def hook(frame, event, arg):
    if event == "c_call" and arg is os.replace and frame.f_code is prune:
        open(paused, "w").close()
        deadline = time.monotonic() + 60  # a failsafe: the parent may be gone
        while not os.path.exists(go) and time.monotonic() < deadline:
            time.sleep(0.02)
sys.setprofile(hook)
persistence._prune_final_results_journal(sidecar)
"""

_PAUSED_REPLAY_SCRIPT = """
import os, sys, time
from pathlib import Path
from kiss.agents.sorcar import persistence
from kiss.tests.persistence_helpers import close_db
home, paused, go = sys.argv[1], sys.argv[2], sys.argv[3]
persistence._KISS_DIR = Path(home)
persistence._DB_PATH = Path(home) / "history.db"
claim = persistence._claim_journal_snapshots.__code__
def hook(frame, event, arg):
    if event == "call" and frame.f_code is claim:
        open(paused, "w").close()
        deadline = time.monotonic() + 60  # a failsafe: the parent may be gone
        while not os.path.exists(go) and time.monotonic() < deadline:
            time.sleep(0.02)
sys.setprofile(hook)
persistence._replay_failed_events()
close_db()
"""


def test_a_timed_out_final_result_survives_a_concurrent_prune(kiss_home: Path) -> None:
    """A record journalled past the lock timeout is not erased by the prune
    that held the lock: it never shares the inode the prune replaces."""
    persistence._get_db()
    sidecar = Path(persistence._final_results_path(str(persistence._DB_PATH)))
    sidecar.write_text(
        '{"task_id": "stale", "result": "x", "success": 1, "ts": 1.0}\n', encoding="utf-8",
    )
    paused, go = kiss_home / "prune-paused", kiss_home / "prune-go"
    with child_running(
        _PAUSED_PRUNE_SCRIPT, str(sidecar), str(paused), str(go), ready=paused,
    ) as child:
        started = time.monotonic()
        persistence._journal_final_result("new", "new result", 1)
        assert time.monotonic() - started >= persistence._JOURNAL_LOCK_TIMEOUT_S
        go.touch()
        assert child.wait(timeout=20) == 0
    assert persistence._load_final_results(str(sidecar)) == {
        "new": {"result": "new result", "success": 1},
    }
    persistence._prune_final_results_journal(str(sidecar))
    assert persistence._journal_spills(str(sidecar)) == []
    assert persistence._load_final_results(str(sidecar)) == {
        "new": {"result": "new result", "success": 1},
    }


def test_a_later_record_in_the_sidecar_beats_an_earlier_spill(kiss_home: Path) -> None:
    """Last write wins by journal time, whichever file the record sits in."""
    persistence._get_db()
    sidecar = Path(persistence._final_results_path(str(persistence._DB_PATH)))
    child = hold_journal_lock_in_subprocess(Path(str(sidecar) + ".lock"), 60.0)
    try:
        persistence._journal_final_result("t1", "first", None)
    finally:
        child.kill()
        child.wait()
    persistence._journal_final_result("t1", "second", 1)
    assert sidecar.exists() and len(persistence._journal_spills(str(sidecar))) == 1
    assert persistence._load_final_results(str(sidecar)) == {
        "t1": {"result": "second", "success": 1},
    }
    persistence._prune_final_results_journal(str(sidecar))
    assert persistence._load_final_results(str(sidecar)) == {
        "t1": {"result": "second", "success": 1},
    }


class AppendWatch:
    """A failed-events append on a thread of its own, watched through a profile hook.

    :attr:`refused` is set once the append has found the journal lock
    held, :attr:`opened` once it has opened the sidecar, where it then
    waits for :attr:`resume`; :attr:`outcome` gets what it returned.
    """

    def __init__(self) -> None:
        self.refused = threading.Event()
        self.opened = threading.Event()
        self.resume = threading.Event()
        self.outcome: list[object] = []

    def append(self, batch: list[tuple[str, str, float, str]]) -> None:
        """Thread body: journal *batch*; :attr:`outcome` gets the result or the exception."""
        try:
            self.outcome.append(persistence._journal_failed_events(batch, 4))
        except BaseException as exc:
            self.outcome.append(exc)

    def profile(self, frame: FrameType, event: str, arg: object) -> None:
        """Profile hook of the appender thread."""
        if event == "return" and arg is False and frame.f_code is file_lock._try_lock.__code__:
            self.refused.set()
        elif (
            event == "c_return" and arg is open
            and frame.f_code is persistence._append_journal_lines.__code__
        ):
            self.opened.set()
            self.resume.wait(60)


def test_a_batch_journalled_during_a_slow_replay_is_still_replayed(kiss_home: Path) -> None:
    """The failed-events append waits out a replayer that lets go within
    the append timeout and lands in the live sidecar: a batch written
    into the sidecar a replayer is consuming would be unlinked with it."""
    persistence._get_db()
    task_id, _chat = persistence._add_task("slow replay task")
    sidecar = Path(persistence._failed_events_path(str(persistence._DB_PATH)))
    sidecar.write_text("", encoding="utf-8")  # makes the replay take the lock
    paused, go = kiss_home / "replay-paused", kiss_home / "replay-go"
    watch = AppendWatch()
    origin = str(persistence._DB_PATH)
    batch = [(task_id, json.dumps({"type": "text", "text": "late"}), 1.5, origin)]
    appender = threading.Thread(target=watch.append, args=(batch,), daemon=True)
    with child_running(
        _PAUSED_REPLAY_SCRIPT, str(kiss_home), str(paused), str(go), ready=paused,
    ) as child:
        previous = threading.getprofile()
        threading.setprofile(watch.profile)
        try:
            appender.start()
            assert watch.refused.wait(20), "the append never tried the replayer's lock"
            assert not watch.opened.is_set(), "the sidecar was opened while the replayer held it"
            go.touch()
            assert child.wait(timeout=20) == 0
            assert watch.opened.wait(persistence._JOURNAL_APPEND_TIMEOUT_S), "never appended"
        finally:
            threading.setprofile(previous)
            watch.resume.set()
            if appender.ident is not None:
                appender.join(30)
    assert not appender.is_alive()
    assert watch.outcome == [[]], "the batch was not journalled"
    assert sidecar.exists()
    persistence._flush_chat_events()
    rows = persistence._get_db().execute(
        "SELECT event_json FROM events WHERE task_id = ?", (task_id,),
    ).fetchall()
    assert [json.loads(r[0])["text"] for r in rows] == ["late"]


def failed_event_batch(
    task_id: str, text: str, timestamp: float,
) -> list[tuple[str, str, float, str]]:
    """Return a one-event failed-events batch for *task_id* against the active database."""
    origin = str(persistence._DB_PATH)
    return [(task_id, json.dumps({"type": "text", "text": text}), timestamp, origin)]


@pytest.mark.skipif(sys.platform == "win32", reason="RLIMIT_FSIZE is POSIX")
def test_a_journal_append_cut_short_leaves_no_line_behind(kiss_home: Path) -> None:
    """A failed-events append that fails part-way takes back the lines it wrote.

    Its rows all go back to the caller, which writes them itself.  The
    first line, appended whole before the file size limit cut the
    second, stayed in the sidecar and was replayed behind them: twice
    in the transcript (S9-RR3).
    """
    import resource

    persistence._get_db()
    task_id, _chat = persistence._add_task("cut short task")
    origin = str(persistence._DB_PATH)
    sidecar = Path(persistence._failed_events_path(origin))
    # Longer than every other file this process writes meanwhile: the
    # limit below cuts the sidecar alone.
    waiting = json.dumps({"filler": "x" * (8 << 20)}) + "\n"
    sidecar.write_text(waiting, encoding="utf-8")
    batch = failed_event_batch(task_id, "first", 1.0) + failed_event_batch(task_id, "second", 2.0)
    line = json.dumps({
        "task_id": task_id, "event_json": batch[0][1], "timestamp": 1.0,
        "origin_db_path": origin,
    }) + "\n"
    soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    resource.setrlimit(resource.RLIMIT_FSIZE, (len(waiting) + len(line) + 4, hard))
    try:
        unjournalled = persistence._journal_failed_events(batch, 0)
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))
    assert unjournalled == batch
    assert sidecar.stat().st_size == len(waiting)


def test_a_failed_batch_spills_when_a_peer_keeps_the_journal_lock(
    kiss_home: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A peer wedged under the journal lock costs the writer thread at most
    the append timeout; the batch lands in a spill file the next locked
    append or replay folds in AFTER the rows already in the live sidecar
    and BEFORE the rows appended later, so the flush that waits for the
    writer returns and the transcript keeps its order."""
    persistence._get_db()
    task_id, _chat = persistence._add_task("wedged peer task")
    sidecar = Path(persistence._failed_events_path(str(persistence._DB_PATH)))
    persistence._journal_failed_events(failed_event_batch(task_id, "first", 1.0), 4)
    live_before = sidecar.read_text(encoding="utf-8")
    monkeypatch.setattr(persistence, "_JOURNAL_APPEND_TIMEOUT_S", 2.0)
    child = hold_journal_lock_in_subprocess(Path(str(sidecar) + ".lock"), 120.0)
    appender = threading.Thread(
        target=persistence._journal_failed_events,
        args=(failed_event_batch(task_id, "second", 2.0), 4),
    )
    try:
        started = time.monotonic()
        appender.start()
        appender.join(persistence._JOURNAL_APPEND_TIMEOUT_S + 5)
        elapsed = time.monotonic() - started
        stalled = appender.is_alive()
    finally:
        child.kill()
        child.wait()
        if appender.ident is not None:
            appender.join(30)
    assert not stalled, "the append waited on the wedged peer past the append timeout"
    assert elapsed >= 2.0
    assert sidecar.read_text(encoding="utf-8") == live_before, "sidecar written without the lock"
    spills = persistence._journal_spills(str(sidecar))
    assert len(spills) == 1
    assert not [p for p in kiss_home.iterdir() if ".consumed-" in p.name]
    # The peer is gone: this append takes the lock and must land after the spill.
    persistence._journal_failed_events(failed_event_batch(task_id, "third", 3.0), 4)
    persistence._flush_chat_events()
    rows = persistence._get_db().execute(
        "SELECT event_json FROM events WHERE task_id = ? ORDER BY seq", (task_id,),
    ).fetchall()
    assert [json.loads(r[0])["text"] for r in rows] == ["first", "second", "third"]
    assert not persistence._journal_has_pending_rows(str(sidecar))
    assert not [p for p in kiss_home.iterdir() if ".spill-" in p.name or ".consumed-" in p.name]


def test_a_spill_alone_is_found_and_replayed(
    kiss_home: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A spill left with no live sidecar (the peer replayed it) is still pending and replayed."""
    persistence._get_db()
    task_id, _chat = persistence._add_task("lone spill task")
    sidecar = Path(persistence._failed_events_path(str(persistence._DB_PATH)))
    monkeypatch.setattr(persistence, "_JOURNAL_APPEND_TIMEOUT_S", 0.2)
    child = hold_journal_lock_in_subprocess(Path(str(sidecar) + ".lock"), 120.0)
    try:
        persistence._journal_failed_events(failed_event_batch(task_id, "lone", 1.0), 4)
    finally:
        child.kill()
        child.wait()
    assert not sidecar.exists()
    assert persistence._journal_has_pending_rows(str(sidecar))
    # A batch the writer gets while the directory cannot be listed waits
    # behind the spill it cannot see: written live, it kept the lower
    # seq for good.
    with made_unreadable(kiss_home):
        persistence._persist_batch_with_retry(failed_event_batch(task_id, "later", 2.0))
    persistence._flush_chat_events()
    rows = persistence._get_db().execute(
        "SELECT event_json FROM events WHERE task_id = ? ORDER BY seq", (task_id,),
    ).fetchall()
    assert [json.loads(r[0])["text"] for r in rows] == ["lone", "later"]
    assert persistence._journal_spills(str(sidecar)) == []
    assert not persistence._journal_has_pending_rows(str(sidecar))


@pytest.mark.skipif(is_root(), reason="root lists a directory of any mode")
def test_a_batch_goes_behind_the_spills_it_cannot_claim(
    kiss_home: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rows journalled while the spills cannot be claimed go to a spill of their own.

    Appended to the live sidecar instead, they were replayed with its
    older rows, ahead of the spilled rows written before them, and
    kept those seqs for good.  Here the journal directory cannot be
    listed, so whether a spill waits is not known.  A rename that
    fails takes the same path, and stops the claim at its file so
    that no younger one is claimed past it; no rename of one file
    among others fails for an unprivileged user without a test double.
    """
    persistence._get_db()
    task_id, _chat = persistence._add_task("unclaimed spill task")
    sidecar = Path(persistence._failed_events_path(str(persistence._DB_PATH)))
    persistence._journal_failed_events(failed_event_batch(task_id, "first", 1.0), 4)
    monkeypatch.setattr(persistence, "_JOURNAL_APPEND_TIMEOUT_S", 0.2)
    child = hold_journal_lock_in_subprocess(Path(str(sidecar) + ".lock"), 120.0)
    try:
        persistence._journal_failed_events(failed_event_batch(task_id, "second", 2.0), 4)
    finally:
        child.kill()
        child.wait()
    with made_unreadable(kiss_home):  # files open by name; the names cannot be read
        persistence._journal_failed_events(failed_event_batch(task_id, "third", 3.0), 4)
    assert len(persistence._journal_spills(str(sidecar))) == 2
    persistence._flush_chat_events()
    rows = persistence._get_db().execute(
        "SELECT event_json FROM events WHERE task_id = ? ORDER BY seq", (task_id,),
    ).fetchall()
    assert [json.loads(r[0])["text"] for r in rows] == ["first", "second", "third"]
    assert not persistence._journal_has_pending_rows(str(sidecar))


def test_an_oversized_file_usage_table_is_trimmed_to_the_cap(kiss_home: Path) -> None:
    """A table already past the cap (an older daemon's database) shrinks
    back to the cap on the first new path, evicting the least recently used."""
    db = persistence._get_db()
    cap = persistence._MAX_FILE_USAGE_ENTRIES
    with persistence._immediate_txn(db):
        db.executemany(
            "INSERT INTO file_usage (path, count, last_used) VALUES (?, 1, ?)",
            [(f"file-{i}", float(i)) for i in range(cap + 2)],
        )
    persistence._record_file_usage("file-0")  # an existing path: refreshed, nothing evicted
    assert db.execute("SELECT COUNT(*) FROM file_usage").fetchone()[0] == cap + 2
    persistence._record_file_usage("new-path")
    assert db.execute("SELECT COUNT(*) FROM file_usage").fetchone()[0] == cap
    kept = {row[0] for row in db.execute("SELECT path FROM file_usage").fetchall()}
    assert "new-path" in kept and "file-0" in kept
    assert {"file-1", "file-2", "file-3"}.isdisjoint(kept)


def test_the_prune_is_skipped_while_a_peer_holds_the_journal_lock(kiss_home: Path) -> None:
    """A rewrite without the lock could drop a peer's append: the prune waits for the next sweep."""
    sidecar = Path(persistence._final_results_path(str(persistence._DB_PATH)))
    stale = '{"task_id": "old", "result": "x", "success": 1, "ts": 1.0}\n'
    sidecar.write_text(stale, encoding="utf-8")
    child = hold_journal_lock_in_subprocess(Path(str(sidecar) + ".lock"), 60.0)
    try:
        persistence._prune_final_results_journal(str(sidecar))
    finally:
        child.kill()
        child.wait()
    assert sidecar.read_text(encoding="utf-8") == stale
    persistence._prune_final_results_journal(str(sidecar))
    assert sidecar.read_text(encoding="utf-8") == ""


def test_backfill_flags_a_row_the_agent_declared_failed(kiss_home: Path) -> None:
    """``success == 0`` with an ordinary summary tags ``failed``, as the live path does."""
    conn = sqlite3.connect(str(persistence._DB_PATH), isolation_level=None)
    persistence._init_tables(conn)
    conn.execute(
        "INSERT INTO task_history (id, timestamp, task, result, success, tags) "
        "VALUES ('t1', 1.0, 'Write the quarterly report', 'done', 0, '')"
    )
    counts = backfill_task_metadata(conn)
    tags = conn.execute("SELECT tags FROM task_history WHERE id = 't1'").fetchone()[0]
    conn.close()
    assert counts["tags"] == 1
    assert "failed" in tags.split(",")
