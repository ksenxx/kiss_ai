# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Orphaned-sidecar recovery must never close a handle another thread is using.

``_recover_orphaned_sidecars`` has to close every connection of the
process to drop a dead ``-shm`` mapping (see
``test_concaudit_wal_sidecar_orphan_recovery.py``).  It used to close
other threads' handles outright, and closing a ``sqlite3.Connection``
while its owner is inside ``sqlite3_step`` crashes CPython.  Now every
statement step holds the connection's lock (``_LockedConnection``) and
recovery closes a handle only once it can take that lock; a handle kept
busy beyond ``_RECOVERY_IDLE_WAIT_S`` stays with its owner, who retires
it on its next ``_get_db()``.

Real threads, real SQLite files, real ``os.unlink``; no mocks.
"""

from __future__ import annotations

import os
import shutil
import sqlite3
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

import kiss.agents.sorcar.persistence as th
from kiss.tests.conftest import posix_only
from kiss.tests.persistence_helpers import redirect_db, restore_db
from kiss.tests.server.pause import Pause


def _on_sidecar_b(_locals: dict[str, object]) -> bool:
    return threading.current_thread().name == "sidecar-b"


_SLOW_COUNT = (
    "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c WHERE x < 500000000) "
    "SELECT count(*) FROM c"
)
_THOUSAND_ROWS = (
    "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c WHERE x < 1000) SELECT x FROM c"
)


def _unlink_sidecars(db_path: Path) -> None:
    for suffix in ("-wal", "-shm"):
        os.unlink(str(db_path) + suffix)


def _open_file_links() -> list[str]:
    """Targets of this process's open file descriptors (Linux ``/proc``)."""
    links = []
    for fd in os.listdir("/proc/self/fd"):
        try:
            links.append(os.readlink(f"/proc/self/fd/{fd}"))
        except FileNotFoundError:  # the listing's own descriptor, already closed
            pass
    return links


class _HeldStep:
    """A SQL function that keeps its statement inside one step until :attr:`release` is set."""

    def __init__(self) -> None:
        self.stepping = threading.Event()
        self.release = threading.Event()

    def __call__(self) -> int:
        self.stepping.set()
        assert self.release.wait(timeout=30)
        return 1


@contextmanager
def _running(
    target: Callable[[], None], *releases: Callable[[], object], name: str | None = None
) -> Iterator[threading.Thread]:
    """Run *target* on a daemon thread for the block.

    On exit, also when the block fails, every one of *releases* is called
    (setting the events and releasing the pauses the thread may wait on)
    and the thread is joined, so it never runs on into the test's teardown.
    """
    thread = threading.Thread(target=target, name=name, daemon=True)
    thread.start()
    try:
        yield thread
    finally:
        for release in releases:
            release()
        thread.join(timeout=60)
        assert not thread.is_alive(), f"{thread.name} still ran after its releases"


def _held_by_another_thread(lock: threading.RLock) -> bool:
    """Whether a second thread finds *lock* taken."""
    taken: list[bool] = []
    probe = threading.Thread(target=_try_acquire, args=(lock, taken))
    probe.start()
    probe.join(timeout=30)
    return taken == [False]


def _try_acquire(lock: threading.RLock, taken: list[bool]) -> None:
    acquired = lock.acquire(blocking=False)
    taken.append(acquired)
    if acquired:
        lock.release()


@posix_only("unlinking WAL sidecars another connection holds open")
class TestRecoveryWithLiveThreads:
    def setup_method(self) -> None:
        self.tmpdir = tempfile.mkdtemp()
        self.saved = redirect_db(Path(self.tmpdir) / ".kiss")

    def teardown_method(self) -> None:
        restore_db(self.saved)
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_handle_mid_statement_is_interrupted_not_closed_underneath(self) -> None:
        """Recovery interrupts a running statement, then closes the idle handle.

        Thread B is inside ``sqlite3_step`` of a multi-second query when the
        main thread recovers.  B's statement must fail with
        ``OperationalError: interrupted`` (never a crash), B's next
        ``_get_db()`` must hand it a working connection, and both threads'
        later writes must land.
        """
        th._add_task("seed")
        stepping = threading.Event()
        cancel = threading.Event()  # set on exit: a failed test never leaves B counting
        outcome: dict[str, object] = {}

        def progress() -> bool:
            """Called by SQLite from inside the step: B is really in it."""
            stepping.set()
            if cancel.is_set():
                outcome["cancelled"] = True  # this, not recovery, aborts the statement
                return True
            return False

        def run_b() -> None:
            try:
                db = th._get_db()
                db.set_progress_handler(progress, 1000)
                try:
                    db.execute(_SLOW_COUNT).fetchone()
                except sqlite3.OperationalError as exc:
                    outcome["error"] = exc
                outcome["after"] = th._add_task("B after recovery")[0]
            except BaseException as exc:  # noqa: BLE001 — recorded for the assertion
                outcome["fatal"] = exc
            finally:
                th._close_thread_db()

        with _running(run_b, cancel.set) as b:
            assert stepping.wait(timeout=30)
            _unlink_sidecars(th._DB_PATH)
            started = time.monotonic()
            th._get_db()  # recovery: interrupt B, take its lock, close, reconnect
            assert time.monotonic() - started < th._RECOVERY_IDLE_WAIT_S
            th._add_task("main after recovery")
        assert not b.is_alive(), "thread B hung"
        assert "fatal" not in outcome, repr(outcome.get("fatal"))
        assert "interrupted" in str(outcome["error"])
        assert "cancelled" not in outcome, "the cleanup, not recovery, stopped B"
        assert outcome["after"] is not None
        tasks = {h["task"] for h in th._load_history()}
        assert tasks == {"seed", "B after recovery", "main after recovery"}

    def test_handle_idle_between_rows_is_closed_and_owner_reconnects(self) -> None:
        """A handle paused between two rows is idle: recovery closes it.

        Thread B's next row then raises ``ProgrammingError`` (the documented
        fail-once), and B's next ``_get_db()`` reconnects.

        The statement B read one row of goes with B's handle.  While it
        lived, SQLite kept the closed handle open and the dead mapping
        with it: what main opened next joined that mapping, and every
        ``_get_db()`` from then on recovered again, closing the handle
        another thread was about to use.
        """
        th._add_task("seed")
        first_row = threading.Event()
        resume = threading.Event()
        outcome: dict[str, object] = {}

        def run_b() -> None:
            try:
                rows: list[int] = []
                cursor = th._get_db().execute(_THOUSAND_ROWS)
                try:
                    for row in cursor:
                        rows.append(row[0])
                        if len(rows) == 1:
                            first_row.set()
                            assert resume.wait(timeout=30)
                except sqlite3.ProgrammingError as exc:
                    outcome["error"] = exc
                outcome["rows"] = rows
                outcome["after"] = th._add_task("B after recovery")[0]
            except BaseException as exc:  # noqa: BLE001 — recorded for the assertion
                outcome["fatal"] = exc
            finally:
                th._close_thread_db()

        with _running(run_b, resume.set) as b:
            assert first_row.wait(timeout=30)
            _unlink_sidecars(th._DB_PATH)
            db = th._get_db()
            shm = th._attached_shm[str(th._DB_PATH)][1]
            assert shm == th._db_file_identity(f"{th._DB_PATH}-shm"), "main joined the dead mapping"
            if os.path.isdir("/proc/self/fd"):
                assert f"{th._DB_PATH}-shm (deleted)" not in _open_file_links(), _open_file_links()
            resume.set()
            th._add_task("main after recovery")
        assert not b.is_alive(), "thread B hung"
        assert "fatal" not in outcome, repr(outcome.get("fatal"))
        assert "closed" in str(outcome["error"])
        assert outcome["rows"] == [1]
        assert outcome["after"] is not None
        assert db.execute("SELECT 1").fetchone()[0] == 1, "B's reconnect closed main's handle"
        tasks = {h["task"] for h in th._load_history()}
        assert tasks == {"seed", "B after recovery", "main after recovery"}

    def test_handle_busy_past_the_wait_is_left_to_its_owner(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A step that outlasts the wait keeps the handle; its owner retires it.

        While the busy handle pins the dead mapping, nothing may be
        reopened (a new connection would join that mapping for good), so
        the recovering thread's ``_get_db()`` raises and leaves the handle
        registered under B.  B's statement ends with ``interrupted``, B's
        own next ``_get_db()`` completes the recovery, and from then on
        every thread connects to a live mapping again.
        """
        monkeypatch.setattr(th, "_RECOVERY_IDLE_WAIT_S", 0.3)
        th._add_task("seed")
        held = _HeldStep()
        outcome: dict[str, object] = {}

        def run_b() -> None:
            try:
                db = th._get_db()
                db.create_function("hold_step", 0, held)
                try:
                    db.execute("SELECT hold_step()").fetchone()
                except sqlite3.OperationalError as exc:
                    outcome["error"] = exc
                outcome["after"] = th._add_task("B after recovery")[0]
            except BaseException as exc:  # noqa: BLE001 — recorded for the assertion
                outcome["fatal"] = exc
            finally:
                th._close_thread_db()

        with _running(run_b, held.release.set) as b:
            assert held.stepping.wait(timeout=30)  # B is inside the held step
            _unlink_sidecars(th._DB_PATH)
            with pytest.raises(sqlite3.OperationalError, match="still busy"):
                th._get_db()
            assert b.is_alive(), "B's statement must still be running"
            assert any(owner is b for _conn, owner, _path in th._open_conns.values()), (
                "B's busy handle must stay registered for B to retire"
            )
            assert str(th._DB_PATH) in th._attached_shm, "the recovery must stay pending"
        assert not b.is_alive(), "thread B hung"
        assert "fatal" not in outcome, repr(outcome.get("fatal"))
        assert "interrupted" in str(outcome["error"])
        assert outcome["after"] is not None
        assert not any(owner is b for _conn, owner, _path in th._open_conns.values())
        th._add_task("main after B reconnected")
        tasks = {h["task"] for h in th._load_history()}
        assert tasks == {"seed", "B after recovery", "main after B reconnected"}
        if os.path.isdir("/proc/self/fd"):  # the dead mapping is really gone
            assert f"{th._DB_PATH}-shm (deleted)" not in _open_file_links(), _open_file_links()

    def test_a_late_observer_of_the_dead_mapping_does_not_recover_twice(self) -> None:
        """A thread that saw the dead mapping before another thread's recovery
        finished must find nothing to do once it holds the lock.

        B's ``_get_db()`` finds the dead ``-shm`` (the old identity is
        still recorded) and queues for ``_init_tables_lock``; meanwhile
        main recovers, reconnects and records the identity of the fresh
        ``-shm``.  B's recovery used to take ``current_path in
        _attached_shm`` as "still to do" and closed main's brand-new
        handle, so the statement main was about to run on it (the
        ``_get_db()`` / ``execute`` pair of every writer) failed with
        ``ProgrammingError: Cannot operate on a closed database``.
        Pinned with a settrace pause holding B at the recovery's entry.
        """
        th._add_task("seed")
        ready = threading.Event()
        go = threading.Event()
        outcome: dict[str, object] = {}

        def run_b() -> None:
            try:
                th._get_db()
                ready.set()
                assert go.wait(timeout=30)
                outcome["after"] = th._add_task("B after recovery")[0]
            except BaseException as exc:  # noqa: BLE001 — recorded for the assertion
                outcome["fatal"] = exc
            finally:
                th._close_thread_db()

        hold_b = Pause(th._recover_orphaned_sidecars.__code__, _on_sidecar_b)
        with hold_b, _running(run_b, go.set, hold_b.release, name="sidecar-b") as b:
            assert ready.wait(timeout=30)
            _unlink_sidecars(th._DB_PATH)
            go.set()
            assert hold_b.paused.wait(30), "B never observed the dead mapping"
            db = th._get_db()  # main recovers, reconnects, records the fresh -shm
            hold_b.release()
        assert not b.is_alive(), "thread B hung"
        assert "fatal" not in outcome, repr(outcome.get("fatal"))
        assert outcome["after"] is not None
        assert db.execute("SELECT 1").fetchone()[0] == 1, "main's fresh handle was closed"
        th._add_task("main after recovery")
        tasks = {h["task"] for h in th._load_history()}
        assert tasks == {"seed", "B after recovery", "main after recovery"}

    def test_a_late_observer_still_recovers_a_mapping_a_busy_handle_kept_alive(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Only a *completed* recovery makes a queued observer stand down.

        Main's recovery gives up on C's busy handle (the dead mapping and
        its entry stay, the generation is bumped).  B, queued at the
        recovery's entry since before that, must then retry the recovery
        — and fail the same way while C is busy — rather than skip it and
        open a connection that joins the dead mapping for good (a
        generation check would have let it, and that connection's
        writes corrupted the database).
        """
        monkeypatch.setattr(th, "_RECOVERY_IDLE_WAIT_S", 0.3)
        th._add_task("seed")
        held = _HeldStep()
        ready = threading.Event()
        go = threading.Event()
        outcome: dict[str, object] = {}

        def run_c() -> None:
            try:
                db = th._get_db()
                db.create_function("hold_step", 0, held)
                try:
                    db.execute("SELECT hold_step()").fetchone()
                except sqlite3.OperationalError as exc:
                    outcome["c_error"] = exc
            finally:
                th._close_thread_db()

        def run_b() -> None:
            try:
                th._get_db()
                ready.set()
                assert go.wait(timeout=30)
                outcome["b_after"] = th._add_task("B after recovery")[0]
            except BaseException as exc:  # noqa: BLE001 — recorded for the assertion
                outcome["b_error"] = exc
            finally:
                th._close_thread_db()

        hold_b = Pause(th._recover_orphaned_sidecars.__code__, _on_sidecar_b)
        with hold_b, _running(run_c, held.release.set) as c:
            assert held.stepping.wait(timeout=30)  # C is inside the step, holding its lock
            with _running(run_b, go.set, hold_b.release, name="sidecar-b") as b:
                assert ready.wait(timeout=30)
                _unlink_sidecars(th._DB_PATH)
                go.set()
                assert hold_b.paused.wait(30), "B never observed the dead mapping"
                with pytest.raises(sqlite3.OperationalError, match="still busy"):
                    th._get_db()  # main's recovery gives up on C
                hold_b.release()
            assert not b.is_alive(), "thread B hung"
            assert "b_after" not in outcome, "B opened a connection onto the dead mapping"
            assert "still busy" in str(outcome.get("b_error")), repr(outcome.get("b_error"))
            held.release.set()
        assert not c.is_alive(), "thread C hung"
        assert "interrupted" in str(outcome.get("c_error")), repr(outcome.get("c_error"))
        th._get_db()  # C retired the last old handle: the recovery completes
        th._add_task("main after recovery")
        tasks = {h["task"] for h in th._load_history()}
        assert tasks == {"seed", "main after recovery"}
        assert th._get_db().execute("PRAGMA integrity_check").fetchone()[0] == "ok"

    def test_context_manager_and_scripts_run_under_the_lock(self) -> None:
        """The commit of ``with conn:`` and an ``executescript`` hold the connection's lock.

        A trace callback sees the ``COMMIT`` that ``__exit__`` issues and a
        SQL function runs inside the script; from each, a second thread
        must find the lock taken.
        """
        db = th._get_db()
        assert isinstance(db, th._LockedConnection)
        db.execute("CREATE TABLE IF NOT EXISTS r2_probe (x INTEGER)")
        commits: list[bool] = []

        def on_statement(sql: str) -> None:
            if sql == "COMMIT":
                commits.append(_held_by_another_thread(db.lock))

        def lock_held() -> int:
            return int(_held_by_another_thread(db.lock))

        db.set_trace_callback(on_statement)
        try:
            with db:
                db.execute("BEGIN")
                db.execute("INSERT INTO r2_probe VALUES (1)")
        finally:
            db.set_trace_callback(None)
        db.create_function("lock_held", 0, lock_held)
        db.cursor().executescript(
            "INSERT INTO r2_probe VALUES (1 + lock_held()); INSERT INTO r2_probe VALUES (3);"
        )
        assert commits == [True]
        assert [row[0] for row in db.execute("SELECT x FROM r2_probe ORDER BY x")] == [1, 2, 3]
