# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the ``updateModels`` daemon command.

The settings panel's "Update Models" button (5th button next to Tips /
Git Commit / Update / Reset Server) sends ``{type: 'updateModels'}``
straight to the daemon over the WebSocket.  The daemon runs
``kiss.scripts.update_models --model-info $KISS_HOME/MODEL_INFO.json``
as a detached subprocess logging to
``~/.kiss/update_models.log``, guards against concurrent runs, and
reports the exit to the clicking window only.

Every test drives the REAL :class:`RemoteAccessServer` over its local
WSS channel (the daemon and the window client of
:class:`~kiss.tests.server.per_window_harness.PerWindowDaemonTestCase`)
with the updater argv pointed at real stub scripts — no mocks or doubles.
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any
from unittest import skipUnless

from kiss.core.config import machine_home
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.conftest import nproc_limit_lowered_to_one, thread_start_can_be_starved
from kiss.tests.local_ws import LocalReader, LocalWriter
from kiss.tests.server.pause import Pause
from kiss.tests.server.per_window_harness import PerWindowDaemonTestCase

SUCCEEDING_UPDATER = """
import sys
print("catalog refreshed")
sys.exit(0)
"""

FAILING_UPDATER = """
import sys
print("boom")
sys.exit(7)
"""

# Blocks until the test creates the release file, then succeeds.  The
# updater runs detached and outlives a killed pytest worker, so it also
# gives up once {tmpdir} is gone or after two minutes.
HELD_UPDATER = """
import pathlib, sys, time
deadline = time.monotonic() + 120
while not pathlib.Path({release!r}).exists():
    if not pathlib.Path({tmpdir!r}).is_dir():
        sys.exit(5)
    if time.monotonic() > deadline:
        sys.exit(6)
    time.sleep(0.05)
sys.exit(0)
"""

# Waits for one byte on the FIFO {fifo}.  Opened non-blocking, it never
# hangs on a FIFO whose writer is already gone (it reads EOF and exits),
# and it gives up after two minutes.
FIFO_UPDATER = """
import os, select
fd = os.open({fifo!r}, os.O_RDONLY | os.O_NONBLOCK)
if select.select([fd], [], [], 120)[0]:
    os.read(fd, 1)
"""


def _has_type(reply_type: str) -> Callable[[dict[str, Any]], bool]:
    def _pred(msg: dict[str, Any]) -> bool:
        return msg.get("type") == reply_type

    return _pred


class TestUpdateModelsCommand(PerWindowDaemonTestCase):
    """The daemon runs the catalog updater and reports its exit.

    The daemon, its windows (``_connect``, ``_send``) and the one-deadline
    read of their events (``_drain_until``) are the shared harness's.
    """

    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.log_path = Path(self.tmpdir) / "update_models.log"
        self.server._update_models_log_path = self.log_path
        self.release = Path(self.tmpdir) / "release"
        # Cleanups run last-registered first: the windows a test opened
        # close, the updater is reaped, then the harness's own run (the
        # database comes back and the directory goes).
        self.addAsyncCleanup(self._reap_updater)

    async def _reap_updater(self) -> None:
        """Stop the server and reap the updater it started.

        The updater is detached by design and outlives ``stop_async``
        (whose cancelled watcher no longer reaps it).  A spawn still in
        flight hands its process over first, so the one read here is the
        last; it is released, and killed if it does not exit.
        """
        await self.server.stop_async()
        await self._wait_until(lambda: not self.server._update_models_starting, "the spawn")
        self.release.write_text("")
        proc = self.server._update_models_proc
        if proc is None:
            return
        try:
            await asyncio.to_thread(proc.wait, 10)
        except subprocess.TimeoutExpired:
            proc.kill()
            await asyncio.to_thread(proc.wait, 5)

    async def _wait_until(
        self, predicate: Callable[[], object], what: str, timeout: float = 10.0,
    ) -> None:
        """Poll *predicate* every 20 ms until it is true; fail after *timeout* seconds."""
        deadline = time.monotonic() + timeout
        while not predicate():
            if time.monotonic() >= deadline:
                raise AssertionError(f"timed out waiting for {what}")
            await asyncio.sleep(0.02)

    def _held_updater(self) -> str:
        return HELD_UPDATER.format(release=str(self.release), tmpdir=self.tmpdir)

    def _updater_stub(self, body: str) -> None:
        """Point the daemon's updater argv at a real stub script."""
        script = Path(self.tmpdir) / "updater_stub.py"
        script.write_text(body)
        self.server._update_models_argv = [sys.executable, str(script)]

    async def _banners_before_probe(
        self, reader: LocalReader, writer: LocalWriter,
    ) -> list[dict[str, Any]]:
        """Return the notice/error events queued on a window before a probe."""
        await self._send(writer, {"type": "activeTasksQuery"})
        seen: list[dict[str, Any]] = []

        def _probe(msg: dict[str, Any]) -> bool:
            seen.append(msg)
            return msg.get("type") == "activeTasksResponse"

        await self._drain_until(reader, _probe)
        return [m for m in seen if m.get("type") in ("notice", "error")]

    async def _wait_for_spawn(self) -> asyncio.Task[None]:
        await self._wait_until(
            lambda: self.server._update_models_watch_task is not None, "the updater's spawn",
        )
        task = self.server._update_models_watch_task
        assert task is not None
        return task

    async def test_success_notifies_the_clicking_window_only(self) -> None:
        self._updater_stub(SUCCEEDING_UPDATER)
        reader_a, writer_a = await self._connect()
        reader_b, writer_b = await self._connect()

        await self._send(writer_a, {"type": "updateModels"})
        notice = await self._drain_until(reader_a, _has_type("notice"))
        self.assertIn("Updating the model catalog", str(notice.get("text", "")))
        done = await self._drain_until(reader_a, _has_type("notice"))
        self.assertIn(
            "Model catalog update complete", str(done.get("text", ""))
        )
        # Both name the update they are about, the second as its last
        # word: the page shows them as this update's and nothing else's.
        self.assertEqual((notice["command"], "done" in notice), ("updateModels", False))
        self.assertEqual((done["command"], done["done"]), ("updateModels", True))
        self.assertIn("catalog refreshed", self.log_path.read_text())
        proc = self.server._update_models_proc
        assert proc is not None
        self.assertEqual(proc.returncode, 0)
        # The other window saw none of it.
        self.assertEqual(await self._banners_before_probe(reader_b, writer_b), [])

    async def test_failure_reports_the_exit_code_and_log_path(self) -> None:
        self._updater_stub(FAILING_UPDATER)
        reader_a, writer_a = await self._connect()

        await self._send(writer_a, {"type": "updateModels"})
        await self._drain_until(reader_a, _has_type("notice"))
        err = await self._drain_until(reader_a, _has_type("error"))
        text = str(err.get("text", ""))
        self.assertIn("Model catalog update failed (exit 7)", text)
        self.assertIn(str(self.log_path), text)
        self.assertEqual((err["command"], err["done"]), ("updateModels", True))
        self.assertIn("boom", self.log_path.read_text())

    async def test_second_click_while_running_is_refused(self) -> None:
        self._updater_stub(self._held_updater())
        reader_a, writer_a = await self._connect()

        await self._send(writer_a, {"type": "updateModels"})
        await self._drain_until(reader_a, _has_type("notice"))
        await self._wait_for_spawn()
        proc = self.server._update_models_proc
        assert proc is not None
        self.assertIsNone(proc.poll())

        await self._send(writer_a, {"type": "updateModels"})
        second = await self._drain_until(reader_a, _has_type("notice"))
        self.assertIn(
            "already running", str(second.get("text", ""))
        )
        self.release.write_text("")
        done = await self._drain_until(reader_a, _has_type("notice"))
        self.assertIn("complete", str(done.get("text", "")))

    def _is_updater_delivery(self, loc: dict[str, Any]) -> bool:
        """Pause matcher: an executor future receiving a started updater, kept in ``_delivered``."""
        if isinstance(loc["result"], subprocess.Popen):
            self._delivered = loc["result"]
            return True
        return False

    async def test_click_during_the_spawn_hand_over_is_refused(self) -> None:
        """A click landing before the loop took over a finished spawn is refused.

        Window A's updater has exited by the time its worker thread
        delivers it.  A click admitted then started a second updater,
        and window A's handler put its own finished watcher over the
        live one's handle, which ``stop_async`` then never cancelled.
        """
        self._updater_stub(SUCCEEDING_UPDATER)
        reader_a, writer_a = await self._connect()
        reader_b, writer_b = await self._connect()
        # Holds window A's worker between the spawn's return and the
        # hand-over of its result to the event loop.
        with Pause(Future.set_result.__code__, self._is_updater_delivery) as pause:
            await self._send(writer_a, {"type": "updateModels"})
            self.assertTrue(await asyncio.to_thread(pause.paused.wait, 30))
            await asyncio.to_thread(self._delivered.wait, 10)
            self._updater_stub(self._held_updater())
            await self._send(writer_b, {"type": "updateModels"})
            second = await self._drain_until(reader_b, _has_type("notice"))
            self.assertIn("already running", str(second.get("text", "")))
        await self._drain_until(reader_a, _has_type("notice"))
        done = await self._drain_until(reader_a, _has_type("notice"))
        self.assertIn("complete", str(done.get("text", "")))
        self.assertIs(self.server._update_models_proc, self._delivered)
        self.assertFalse(self.server._update_models_starting)

    async def test_spawn_failure_is_reported_and_starts_no_watcher(self) -> None:
        self._updater_stub(SUCCEEDING_UPDATER)
        blocker = Path(self.tmpdir) / "not-a-dir"
        blocker.write_text("")
        self.server._update_models_log_path = blocker / "update_models.log"
        reader_a, writer_a = await self._connect()

        await self._send(writer_a, {"type": "updateModels"})
        await self._drain_until(reader_a, _has_type("notice"))
        err = await self._drain_until(reader_a, _has_type("error"))
        self.assertIn(
            "Failed to start the model catalog update", str(err.get("text", ""))
        )
        self.assertEqual((err["command"], err["done"]), ("updateModels", True))
        # The spawn thread reports the failure before the loop's
        # done-callback releases the single-flight guard, so the error
        # can be read first.  Commands on one connection are dispatched
        # sequentially: a probe round-trip proves _handle_update_models
        # has finished.
        self.assertEqual(await self._banners_before_probe(reader_a, writer_a), [])
        self.assertIsNone(self.server._update_models_watch_task)
        self.assertFalse(self.server._update_models_starting)

    async def test_a_refused_spawn_submission_releases_the_guard(self) -> None:
        """A click whose spawn the executor refused left every later one "already running"."""
        self._updater_stub(SUCCEEDING_UPDATER)
        reader_a, writer_a = await self._connect()
        loop = asyncio.get_running_loop()
        pool = ThreadPoolExecutor()
        loop.set_default_executor(pool)
        pool.shutdown()
        try:
            await self._send(writer_a, {"type": "updateModels"})
            # The handler sends this notice and submits its spawn in one loop step.
            first = await self._drain_until(reader_a, _has_type("notice"))
            self.assertIn("Updating the model catalog", str(first.get("text", "")))
        finally:
            # The cleanups' to_thread calls need a working executor too.
            loop.set_default_executor(ThreadPoolExecutor())
        await self._send(writer_a, {"type": "updateModels"})
        second = await self._drain_until(reader_a, _has_type("notice"))
        self.assertIn("Updating the model catalog", str(second.get("text", "")))
        done = await self._drain_until(reader_a, _has_type("notice"))
        self.assertIn("complete", str(done.get("text", "")))

    def _note_updater(self, loc: dict[str, Any]) -> bool:
        """Pause matcher that holds nothing: every updater a future receives, in ``_updaters``."""
        if isinstance(loc["result"], subprocess.Popen):
            self._updaters.append(loc["result"])
        return False

    @skipUnless(thread_start_can_be_starved(), "RLIMIT_NPROC does not starve threads here")
    async def test_a_spawn_queued_by_a_refused_submission_never_runs(self) -> None:
        """A thread that could not start left the spawn queued: it ran beside the next click's."""
        fifo = Path(self.tmpdir) / "hold"
        os.mkfifo(fifo)
        self._updater_stub(FIFO_UPDATER.format(fifo=str(fifo)))
        self._updaters: list[subprocess.Popen[bytes]] = []
        asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max_workers=1))
        with open(fifo, "r+b", buffering=0) as hold:
            try:
                with Pause(Future.set_result.__code__, self._note_updater):
                    with nproc_limit_lowered_to_one(), self.assertRaises(RuntimeError):
                        await self.server._handle_update_models("")
                    # The same executor can start its one thread now: the queued job runs first.
                    await self.server._handle_update_models("")
                self.assertEqual(self._updaters, [self.server._update_models_proc])
                self.assertFalse(self.server._update_models_starting)
            finally:
                hold.write(b"xx")  # a byte lets one stand-in go
                for updater in self._updaters:
                    try:
                        await asyncio.to_thread(updater.wait, 10)
                    except subprocess.TimeoutExpired:
                        updater.kill()
                        await asyncio.to_thread(updater.wait, 5)

    async def test_stop_cancels_a_pending_watcher(self) -> None:
        self._updater_stub(self._held_updater())
        reader_a, writer_a = await self._connect()
        await self._send(writer_a, {"type": "updateModels"})
        await self._drain_until(reader_a, _has_type("notice"))
        task = await self._wait_for_spawn()
        self.assertFalse(task.done())
        await self.server.stop_async()
        self.assertTrue(task.cancelled())
        self.assertIsNone(self.server._update_models_watch_task)

    async def test_stop_during_the_spawn_installs_no_watcher(self) -> None:
        """A spawn still in flight when ``stop_async`` returns installs no watcher.

        The handler is awaited inline by the connection task, which the
        listener close does not cancel, so the spawn completes after the
        stop; a watcher created then would poll the detached updater on
        the stopped server's loop for the updater's whole lifetime.
        """
        self._updater_stub(self._held_updater())
        reader_a, writer_a = await self._connect()
        with Pause(
            RemoteAccessServer._spawn_detached.__code__,
            lambda loc: loc["self"] is self.server,
        ) as pause:
            await self._send(writer_a, {"type": "updateModels"})
            await self._drain_until(reader_a, _has_type("notice"))
            self.assertTrue(await asyncio.to_thread(pause.paused.wait, 30))
            await self.server.stop_async()
            pause.release()
        # The done-callback records the process, releases the guard and
        # decides on the watcher in one loop step.
        await self._wait_until(
            lambda: not self.server._update_models_starting, "the spawn's hand-over", 30,
        )
        self.assertIsNotNone(self.server._update_models_proc, "the released spawn never ran")
        self.assertIsNone(
            self.server._update_models_watch_task,
            "regression: a watcher was installed after stop_async returned",
        )

    async def test_default_argv_targets_the_user_catalog(self) -> None:
        """The production argv runs update_models against $KISS_HOME."""
        self.assertEqual(
            self.server._update_models_argv,
            [
                sys.executable, "-m", "kiss.scripts.update_models",
                "--model-info", str(machine_home() / "MODEL_INFO.json"),
            ],
        )
