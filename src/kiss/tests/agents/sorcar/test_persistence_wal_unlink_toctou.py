# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Regression test: ``_get_db()`` must never unlink a LIVE database's
``-wal``/``-shm`` side files.

Before the fix, ``_get_db()``'s stale-side-file cleanup re-read the
``_DB_PATH`` global between the "main file missing?" existence check
and the unlink of the ``-wal``/``-shm`` targets — a TOCTOU race.  Any
test (or embedder) that redirects ``_DB_PATH`` to a scratch directory,
deletes that scratch database, and restores the original path could
interleave so that this thread observed "missing" for the SCRATCH
file but computed the unlink targets from the freshly RESTORED shared
path — deleting the live shared database's ``-shm`` out from under
every open connection.  SQLite then fails every NEW connection to the
shared database with a permanent ``sqlite3.OperationalError: disk I/O
error`` for as long as any old connection keeps the unlinked ``-shm``
mapped (e.g. the long-lived ``kiss-event-writer`` thread).  This was
the shared root cause of the order-dependent ``disk I/O error``
failures across the server test suites in large parallel runs.

The stress swaps persistence's module globals from several threads, so
it runs in a child interpreter: a worker stalled while holding a
persistence lock, or a late path swap, can then neither hang nor
corrupt the pytest process, and the parent kills the child at a hard
deadline.

Runs against real SQLite databases, real threads and a real subprocess —
no mocks, patches, fakes, or test doubles.  POSIX only: the scenario
deletes a database file a connection still holds open, which Windows
refuses.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path

import kiss.agents.sorcar.persistence as th
from kiss.agents.sorcar.persistence import _add_task
from kiss.tests.conftest import posix_only, source_pinned_env
from kiss.tests.persistence_helpers import redirect_db

#: How long the workers run while the main thread watches the shared ``-shm``.
STRESS_S = 5.0
#: Bound on every join: a worker blocked in SQLite fails the test.
JOIN_TIMEOUT_S = 30.0
#: Hard deadline of the child interpreter, which is killed past it.
CHILD_TIMEOUT_S = 120.0


def _loop_and_record(
    body: Callable[[], None], stop: threading.Event, errors: list[BaseException],
) -> None:
    """Thread body: run *body* until *stop* is set, recording an unexpected exception."""
    try:
        while not stop.is_set():
            body()
    except BaseException as exc:  # re-raised by the main thread
        errors.append(exc)


def _join_all(threads: list[threading.Thread]) -> None:
    """Join every started thread within :data:`JOIN_TIMEOUT_S` and assert they ended."""
    for t in threads:
        t.join(JOIN_TIMEOUT_S)
    stuck = [t.name for t in threads if t.is_alive()]
    assert not stuck, f"threads never finished: {stuck}"


def _stress(tmpdir: Path) -> None:
    """Child-process body: hammer redirect/delete/restore against ``_get_db()``.

    The shared database lives in *tmpdir*; the child exits when this
    returns or raises, so nothing is restored.

    Args:
        tmpdir: A private folder for the shared and scratch databases.
    """
    redirect_db(tmpdir / ".kiss")
    shared_path = th._DB_PATH
    shared_kiss_dir = th._KISS_DIR
    _add_task("toctou seed", chat_id="")
    shm = Path(str(shared_path) + "-shm")
    assert shm.exists()
    shm_ino = os.stat(shm).st_ino

    stop = threading.Event()
    problems: list[str] = []
    errors: list[BaseException] = []
    cycles: list[int] = []

    def redirect_delete_restore() -> None:
        """Emulate a test that redirects, deletes, and restores."""
        scratch = Path(tempfile.mkdtemp(prefix="scratch_", dir=tmpdir))
        kd = scratch / ".kiss"
        kd.mkdir()
        th._DB_PATH = kd / "history.db"
        th._KISS_DIR = kd
        try:
            try:
                _add_task("scratch row", chat_id="")
            except Exception:  # noqa: BLE001 — path swap races are expected here
                pass
            for suffix in ("", "-wal", "-shm"):
                Path(str(kd / "history.db") + suffix).unlink(missing_ok=True)
            time.sleep(0.0005)
        finally:
            th._DB_PATH = shared_path
            th._KISS_DIR = shared_kiss_dir
        cycles.append(1)

    def background_get_db() -> None:
        """Emulate background threads (event writer, orphan sweep)
        repeatedly opening fresh per-thread connections."""
        try:
            th._get_db()
        except Exception:  # noqa: BLE001 — path swap races are expected here
            pass
        th._close_thread_db()
        time.sleep(0.0002)

    started: list[threading.Thread] = []
    try:
        for body in (redirect_delete_restore, background_get_db, background_get_db):
            w = threading.Thread(
                target=_loop_and_record, args=(body, stop, errors), daemon=True,
            )
            w.start()
            started.append(w)
        deadline = time.monotonic() + STRESS_S
        while time.monotonic() < deadline and not problems and not errors:
            try:
                if os.stat(shm).st_ino != shm_ino:
                    problems.append("shared -shm was unlinked and recreated")
            except FileNotFoundError:
                problems.append("shared -shm was unlinked")
            time.sleep(0.005)
    finally:
        stop.set()
        _join_all(started)

    if errors:
        raise errors[0]
    assert not problems, problems[0]
    assert cycles, "no redirect/delete/restore cycle completed"
    assert th._DB_PATH == shared_path and th._KISS_DIR == shared_kiss_dir
    # A fresh connection to the shared DB must work (no ``disk I/O error``).
    th._close_thread_db()
    _add_task("toctou health check", chat_id="")


@posix_only("unlinking a SQLite file another connection holds open")
class TestWalUnlinkToctou:
    """Run :func:`_stress` in a child interpreter under a hard deadline."""

    def setup_method(self) -> None:
        self.tmpdir = tempfile.mkdtemp(prefix="kiss_toctou_")

    def teardown_method(self) -> None:
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_shared_db_survives_concurrent_scratch_redirects(self) -> None:
        """The shared DB's ``-shm`` must never be unlinked (and new
        connections must never see ``disk I/O error``) while other
        threads redirect ``_DB_PATH`` to scratch dirs, delete the
        scratch DB files, and restore the shared path — the exact
        pattern used by persistence tests like
        ``test_persistence_db_deleted_file``."""
        code = (
            "from pathlib import Path\n"
            "from kiss.tests.agents.sorcar.test_persistence_wal_unlink_toctou import _stress\n"
            f"_stress(Path({self.tmpdir!r}))\n"
        )
        # ``run`` kills and reaps the child when the deadline passes.
        done = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True, text=True, timeout=CHILD_TIMEOUT_S,
            env=source_pinned_env(),
        )
        assert done.returncode == 0, done.stderr[-4000:]
