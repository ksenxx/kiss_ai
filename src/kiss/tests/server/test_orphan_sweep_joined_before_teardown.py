# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The startup orphan sweep must finish before a test closes the DB.

Every :class:`~kiss.server.server.AgentServer` constructor starts a
daemon thread named ``orphan-task-sweep`` that rewrites the
``"Agent Failed Abruptly"`` sentinel of tasks killed with their owning
process (``persistence._recover_orphaned_tasks``).  The sweep runs on
its own per-thread SQLite connection, which was often the process's
newest one: the one test teardowns used to close.

Roughly 150 test files across ``tests/agents/sorcar`` and
``tests/webapp`` construct a server in ``setUp`` and then, in
``tearDown``, closed that connection and deleted the temporary
KISS_HOME.  When the sweep is still inside ``db.execute(...)`` at that
moment, the C-level ``pysqlite_connection_execute`` call dereferences a
freed connection and the whole interpreter dies with SIGSEGV — a crash
that takes down the entire pytest process, not just one test.  It was
observed in the wild as::

    Fatal Python error: Segmentation fault
    Current thread [orphan-task-sweep] (most recent call first):
      File "src/kiss/agents/sorcar/persistence.py", line 1193
        in _recover_orphaned_tasks
    Thread 0x1f5861d80 (most recent call first):
      File "src/kiss/tests/.../test_bughunt6_ghost_quote_suffix.py",
        line 72 in tearDown

The root ``tests/conftest.py`` therefore joins every live sweep thread
BEFORE each ``unittest.TestCase.tearDown`` body runs, while the
connection is still valid.  This test pins that guarantee.

The interleaving is made deterministic without any mock: a
:class:`~kiss.tests.server.pause.Pause` holds the sweep thread at the
entry of its body, and a second hook lets it go only when the harness's
``join_orphan_sweeps`` starts.  The sweep is therefore still unstarted
when ``tearDown`` is due, exactly the window in which ``tearDown`` used
to pull the connection out from under it, however fast the sweep is.
"""

from __future__ import annotations

import functools
import shutil
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any

import kiss.agents.sorcar.persistence as th
from kiss.server.server import AgentServer
from kiss.tests.conftest import join_orphan_sweeps
from kiss.tests.server.pause import Pause, Pauses, any_call

SENTINEL = "Agent Failed Abruptly"
RECOVERED = "Task terminated unexpectedly (process killed)"


def _live_sweep_threads() -> list[threading.Thread]:
    """Return every still-running ``orphan-task-sweep`` thread."""
    return [
        thread
        for thread in threading.enumerate()
        if thread.name == "orphan-task-sweep" and thread.is_alive()
    ]


def _release_at_join(held: Pause, _frame_locals: dict[str, Any]) -> bool:
    """Let *held* go once the harness starts joining: a *matching* of :class:`Pause`."""
    held.release()
    return False


class TestOrphanSweepJoinedBeforeTearDown(unittest.TestCase):
    """A test's ``tearDown`` never races the startup orphan sweep."""

    BACKLOG = 3

    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp()
        self.saved: tuple[Path, Path] = (
            th._DB_PATH, th._KISS_DIR,
        )
        kiss_dir = Path(self.tmpdir) / ".kiss"
        kiss_dir.mkdir(parents=True, exist_ok=True)
        th._KISS_DIR = kiss_dir
        th._DB_PATH = kiss_dir / "history.db"
        stale = time.time() - 600
        th._get_db().executemany(
            "INSERT INTO task_history (task, timestamp, result) "
            "VALUES (?, ?, ?)",
            [(f"orphan {i}", stale, SENTINEL) for i in range(self.BACKLOG)],
        )
        th._get_db().commit()

    def tearDown(self) -> None:
        # Recorded before any cleanup: the harness must already have
        # joined the sweep by the time this body runs.
        still_sweeping = [thread.name for thread in _live_sweep_threads()]
        try:
            recovered = th._get_db().execute(
                "SELECT COUNT(*) FROM task_history WHERE result = ?",
                (RECOVERED,),
            ).fetchone()[0]
        finally:
            th._close_thread_db()
            th._DB_PATH, th._KISS_DIR = self.saved
            shutil.rmtree(self.tmpdir, ignore_errors=True)
        self.assertEqual(
            still_sweeping, [],
            "the orphan-task sweep was still running SQL when tearDown "
            "closed the database connection — that is the SIGSEGV race",
        )
        self.assertEqual(
            recovered, self.BACKLOG,
            "the joined sweep must have rewritten every sentinel row "
            f"before tearDown closed the connection; got {recovered}",
        )

    def test_startup_sweep_finishes_before_the_test_closes_the_db(
        self,
    ) -> None:
        """The sweep is asynchronous, yet complete by ``tearDown``."""
        held = Pause(AgentServer._run_orphan_sweep.__code__, any_call)
        release = Pause(join_orphan_sweeps.__code__, functools.partial(_release_at_join, held))
        # Left installed past the body: the harness's join releases the sweep.
        self.enterContext(Pauses(held, release))
        self.server = AgentServer()
        self.assertTrue(
            held.paused.wait(10),
            "AgentServer must sweep orphaned tasks on a background "
            "thread so startup does not block on the database",
        )
        self.assertEqual(
            th._get_db().execute(
                "SELECT COUNT(*) FROM task_history WHERE result = ?",
                (SENTINEL,),
            ).fetchone()[0],
            self.BACKLOG,
            "the held sweep must not have rewritten anything yet",
        )
