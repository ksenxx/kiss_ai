# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""kiss-web restart after ``install.sh`` must not be delayed by history.db.

Production symptom
==================
After running ``install.sh`` (or the Update button), the freshly
respawned ``kiss-web`` daemon took a long time to come back up: the
"KISS Sorcar Server is starting ..." overlay lingered and install.sh's
bounded wait for the daemon's local endpoint timed out.

Root cause
==========
``RemoteAccessServer.__init__`` constructs a ``AgentServer``, whose
``__init__`` ran the orphan-task recovery sweep
(:func:`kiss.agents.sorcar.persistence._recover_orphaned_tasks`)
**synchronously** — an UPDATE on ``task_history`` behind the
persistence write lock, against connections configured with
``PRAGMA busy_timeout=30000``.  All of this happened BEFORE
``_setup_server`` bound the WSS listener.  During an install
restart the previous daemon is SIGTERM/SIGKILLed mid-write, so the
new daemon regularly found the SQLite lock still held (straggler
process flushing, WAL recovery on a multi-GB database) and blocked
for up to ~30 s inside ``__init__`` — with no listening socket the
whole time.

Fix
===
``AgentServer.__init__`` starts the sweep on a background daemon
thread (``orphan-task-sweep``).  Startup binds the sockets promptly;
the sweep completes — and still rewrites the sentinel rows — as soon
as the database lock becomes available.

These are end-to-end tests: a real ``RemoteAccessServer`` is
constructed against a real on-disk SQLite database whose write lock
is genuinely held by a second connection (exactly what a dying
previous daemon does), and readiness is probed by connecting to the
real local WSS endpoint.
"""

from __future__ import annotations

import asyncio
import sqlite3
import tempfile
import time
from pathlib import Path
from unittest import IsolatedAsyncioTestCase

import kiss.agents.sorcar.persistence as _persistence
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.local_ws import open_local_connection
from kiss.tests.persistence_helpers import close_db, redirect_db, restore_db
from kiss.tests.server.conftest import find_free_port

_SENTINEL = "Agent Failed Abruptly"
_RECOVERED = "Task terminated unexpectedly (process killed)"

_STARTUP_BUDGET_SECS = 12.0


def _disown(task_id: str) -> None:
    """Make *task_id* look like a row left behind by a dead daemon.

    ``_add_task`` stamps every row with the creating process's owner
    token, and :func:`kiss.agents.sorcar.persistence._recover_orphaned_tasks`
    deliberately never rewrites a row whose owning process is still
    alive.  These tests seed their "orphan" from the live pytest
    process, so the token has to be cleared for the row to represent
    what a SIGKILLed previous daemon actually leaves behind.
    """
    _persistence._get_db().execute(
        "UPDATE task_history SET owner = '' WHERE id = ?", (task_id,)
    )


def _row_result(db_path: Path, task_id: str) -> str:
    """Read ``task_history.result`` for *task_id* via a fresh connection."""
    conn = sqlite3.connect(str(db_path))
    try:
        row = conn.execute(
            "SELECT result FROM task_history WHERE id = ?", (task_id,),
        ).fetchone()
    finally:
        conn.close()
    assert row is not None, f"task_history row {task_id} missing"
    return str(row[0])


class StartupNotBlockedByLockedDbTest(IsolatedAsyncioTestCase):
    """Server must bind its sockets while history.db is write-locked."""

    async def asyncSetUp(self) -> None:
        tmpdir = tempfile.TemporaryDirectory(prefix="kiss-orphan-sweep-")
        self.addCleanup(tmpdir.cleanup)
        tmp = Path(tmpdir.name)
        self.addCleanup(restore_db, redirect_db(tmp / ".kiss"))
        self.db_path = tmp / ".kiss" / "history.db"
        self.endpoint_file = tmp / "sorcar-local.json"
        self.url_file = tmp / "remote-url.json"
        self.server: RemoteAccessServer | None = None
        self.locker: sqlite3.Connection | None = None
        # Cleanups unwind last-in first: this one runs before restore_db.
        self.addAsyncCleanup(self._release_lock_and_stop)

    async def _release_lock_and_stop(self) -> None:
        """Free the write lock, stop the server, then wait for its sweep."""
        if self.locker is not None:
            try:
                self.locker.rollback()
            except sqlite3.Error:
                pass
            self.locker.close()
        if self.server is None:
            return
        await self.server.stop_async()
        sweep = self.server._agent_server._orphan_sweep_thread
        if sweep is not None:
            await asyncio.to_thread(sweep.join, 60)
            self.assertFalse(sweep.is_alive(), "orphan sweep never finished")

    async def test_startup_binds_listener_while_db_write_locked(self) -> None:
        """End-to-end reproduction of the slow install-restart.

        1. Seed the database with an orphaned task row (the sentinel a
           killed daemon leaves behind — precisely the state after
           ``install.sh`` kills the old daemon mid-task).
        2. Hold the SQLite write lock from a second connection, playing
           the role of the dying previous daemon's final writes.
        3. Start a real ``RemoteAccessServer`` and require the local
           listener to accept a connection within
           ``_STARTUP_BUDGET_SECS`` — before the fix this took the
           full 30 s ``busy_timeout``.
        4. Release the lock and verify the background sweep still
           recovers the orphaned row.
        """
        orphan_id, _chat = _persistence._add_task(
            "orphan left by daemon killed during install.sh",
            chat_id="install-restart-chat",
        )
        _disown(orphan_id)
        assert _row_result(self.db_path, orphan_id) == _SENTINEL
        close_db()

        self.locker = sqlite3.connect(
            str(self.db_path), isolation_level=None,
        )
        self.locker.execute("BEGIN IMMEDIATE")

        started = time.monotonic()
        self.server = RemoteAccessServer(
            host="127.0.0.1",
            port=find_free_port(),
            use_tunnel=False,
            url_file=self.url_file,
            local_endpoint_file=self.endpoint_file,
        )
        await self.server.start_async()
        reader = writer = None
        try:
            reader, writer = await asyncio.wait_for(
                open_local_connection(self.endpoint_file),
                timeout=_STARTUP_BUDGET_SECS,
            )
        finally:
            if writer is not None:
                writer.close()
                try:
                    await writer.wait_closed()
                except (ConnectionError, OSError):
                    pass
        elapsed = time.monotonic() - started
        assert elapsed < _STARTUP_BUDGET_SECS, (
            f"server took {elapsed:.1f}s to accept a local connection while "
            f"history.db was write-locked — startup is blocked on the "
            f"orphan-task sweep (pre-fix behaviour: ~30s busy_timeout)"
        )
        assert _row_result(self.db_path, orphan_id) == _SENTINEL, (
            "orphan row was rewritten while the write lock was held"
        )

        self.locker.rollback()
        self.locker.close()
        self.locker = None
        sweep = self.server._agent_server._orphan_sweep_thread
        assert sweep is not None, "orphan sweep thread was not started"
        await asyncio.to_thread(sweep.join, 60)
        assert not sweep.is_alive(), "orphan sweep never finished"
        assert _row_result(self.db_path, orphan_id) == _RECOVERED, (
            "background sweep failed to recover the orphaned row"
        )

    async def test_sweep_recovers_orphans_without_contention(self) -> None:
        """Happy path: with no lock held, startup is fast AND the
        orphaned row is recovered shortly after boot — the deferred
        sweep must not lose the recovery semantics the synchronous
        sweep provided.
        """
        orphan_id, _chat = _persistence._add_task(
            "orphan recovered on uncontended boot",
            chat_id="install-restart-chat-2",
        )
        _disown(orphan_id)
        close_db()

        started = time.monotonic()
        self.server = RemoteAccessServer(
            host="127.0.0.1",
            port=find_free_port(),
            use_tunnel=False,
            url_file=self.url_file,
            local_endpoint_file=self.endpoint_file,
        )
        await self.server.start_async()
        elapsed = time.monotonic() - started
        assert elapsed < _STARTUP_BUDGET_SECS, (
            f"uncontended startup took {elapsed:.1f}s"
        )
        sweep = self.server._agent_server._orphan_sweep_thread
        assert sweep is not None, "orphan sweep thread was not started"
        await asyncio.to_thread(sweep.join, 60)
        assert not sweep.is_alive(), "orphan sweep never finished"
        assert _row_result(self.db_path, orphan_id) == _RECOVERED
