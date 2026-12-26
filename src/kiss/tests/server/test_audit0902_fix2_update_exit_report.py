# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests: the daemon reports a failed ``runUpdate`` installer.

Review 2026-09-02 round 2 (review2-vscode.md #5): ``runUpdate`` told the
requesting window that an update "is getting installed", spawned
``install.sh`` detached and never looked at it again.  When the installer
lost the cross-process update lock it exited 1 with ``another KISS update
is already running (pid N); exiting.`` -- visible only in ``update.log`` --
and the window kept believing an update was under way.

The fix keeps the installer detached (``start_new_session=True``: it may
restart this very daemon) but watches its exit from an asyncio task that
polls ``Popen.poll`` without blocking the event loop or an executor
thread.  A non-zero exit is reported to the requesting connection only:
with the installer's own refusal line when this run's slice of
``update.log`` contains one, otherwise as a generic ``update failed (exit
N)`` pointing at the log.  A clean exit reports nothing more.

Every test drives the REAL :class:`RemoteAccessServer` over its local
channel from two client connections (two chat clients) and runs a
real stub ``install.sh``.
"""

from __future__ import annotations

import asyncio
import subprocess
import sys
import unittest
from collections.abc import Callable
from pathlib import Path
from typing import Any

from kiss.core.brand import PRODUCT_NAME
from kiss.tests.local_ws import LocalReader, LocalWriter
from kiss.tests.server.per_window_harness import PerWindowDaemonTestCase

REFUSAL = "another KISS update is already running (pid 123); exiting."

REFUSING_INSTALL_SH = f"""#!/bin/bash
echo "starting"
echo "{REFUSAL}" >&2
exit 1
"""

FAILING_INSTALL_SH = """#!/bin/bash
echo "ERROR: Node.js, npm, and npx are required to build the extension."
exit 3
"""

SUCCEEDING_INSTALL_SH = """#!/bin/bash
echo "=== Source bootstrap complete ==="
exit 0
"""

# Blocks until the test creates the release file, then fails.  The stub
# also gives up once its own directory is gone, and after two minutes
# with exit 6: it runs detached (``start_new_session=True``) and outlives
# pytest, so a pytest worker killed before its cleanup (which leaves the
# tmpdir in place) must not leave a ``bash ... install.sh`` spinning
# under systemd forever.
HELD_INSTALL_SH = """#!/bin/bash
n=0
while [ ! -e "{release}" ]; do
    [ -d "{tmpdir}" ] || exit 5
    n=$((n + 1))
    [ "$n" -lt 2400 ] || exit 6
    sleep 0.05
done
exit 5
"""


def _has_type(reply_type: str) -> Callable[[dict[str, Any]], bool]:
    def _pred(msg: dict[str, Any]) -> bool:
        return msg.get("type") == reply_type

    return _pred


class TestRunUpdateExitReport(PerWindowDaemonTestCase):
    """The requesting window learns when the spawned installer fails.

    The daemon, its windows (``_connect``, ``_send``) and the one-deadline
    read of their events (``_drain_until``) are the shared harness's.
    """

    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.install_root = Path(self.tmpdir) / "kiss_ai"
        self.install_root.mkdir()
        self.server._install_root = self.install_root
        self.log_path = Path(self.tmpdir) / "update.log"
        self.server._update_log_path = self.log_path
        self.release = Path(self.tmpdir) / "release"
        # Cleanups run last-registered first: the windows a test opened
        # close, the installer is reaped, then the harness's own run (the
        # server stops, the database comes back and the directory goes).
        self.addAsyncCleanup(self._reap_installer)

    async def _reap_installer(self) -> None:
        """Release and reap the detached stub BEFORE the tmpdir is removed.

        Otherwise a stub that has not polled yet never sees the release
        and is orphaned to systemd --user.  Both waits are bounded and
        run off the loop.
        """
        self.release.write_text("")
        proc = self.server._update_proc
        if proc is None or proc.poll() is not None:
            return
        try:
            await asyncio.to_thread(proc.wait, 5)
        except subprocess.TimeoutExpired:
            proc.kill()
            await asyncio.to_thread(proc.wait, 5)

    def _install_stub(self, body: str) -> None:
        script = self.install_root / "install.sh"
        script.write_text(body)
        script.chmod(0o755)

    def _held_stub(self) -> str:
        return HELD_INSTALL_SH.format(release=self.release, tmpdir=self.tmpdir)

    async def _banners_before_probe(
        self, reader: LocalReader, writer: LocalWriter,
    ) -> list[dict[str, Any]]:
        """Return the notice/error events queued on a window before a probe.

        ``activeTasksQuery`` is answered directly, so everything the
        broadcast pipeline already queued for this window is read first.
        """
        await self._send(writer, {"type": "activeTasksQuery"})
        seen: list[dict[str, Any]] = []

        def _probe(msg: dict[str, Any]) -> bool:
            seen.append(msg)
            return msg.get("type") == "activeTasksResponse"

        await self._drain_until(reader, _probe)
        return [m for m in seen if m.get("type") in ("notice", "error")]

    async def _wait_for_spawn(self) -> asyncio.Task[None]:
        """Return the watcher task of the spawned installer.

        The "getting installed" notice is sent BEFORE the executor spawns
        the installer, so the task may not exist yet when the notice
        arrives; one deadline, :attr:`event_timeout`, covers the wait.
        """
        try:
            async with asyncio.timeout(self.event_timeout):
                while (task := self.server._update_watch_task) is None:
                    await asyncio.sleep(0.025)
        except TimeoutError:
            raise AssertionError("installer never spawned") from None
        return task

    async def _wait_for_watcher(self) -> None:
        """Wait until the installer has exited and its watcher has returned.

        A watcher that raised or was cancelled fails the test here.
        """
        task = await self._wait_for_spawn()
        await asyncio.wait_for(asyncio.shield(task), timeout=10)

    async def test_lock_refusal_is_reported_to_the_clicking_window_only(self) -> None:
        self._install_stub(REFUSING_INSTALL_SH)
        reader_a, writer_a = await self._connect()
        reader_b, writer_b = await self._connect()

        await self._send(writer_a, {"type": "runUpdate"})
        notice = await self._drain_until(reader_a, _has_type("notice"))
        self.assertIn("is getting installed", str(notice.get("text", "")))
        err = await self._drain_until(reader_a, _has_type("error"))
        self.assertIn(REFUSAL, str(err.get("text", "")))
        self.assertNotIn("connId", err)
        # Both name the update they are about, the failure as its last
        # word: the page shows them as this update's and nothing else's.
        self.assertEqual((notice["command"], "done" in notice), ("runUpdate", False))
        self.assertEqual((err["command"], err["done"]), ("runUpdate", True))
        # The installer's own output is still in the log.
        self.assertIn(REFUSAL, self.log_path.read_text())
        self.assertEqual(await self._banners_before_probe(reader_b, writer_b), [])

    async def test_other_failures_get_a_generic_report_pointing_at_the_log(self) -> None:
        self._install_stub(FAILING_INSTALL_SH)
        reader_a, writer_a = await self._connect()

        await self._send(writer_a, {"type": "runUpdate"})
        await self._drain_until(reader_a, _has_type("notice"))
        err = await self._drain_until(reader_a, _has_type("error"))
        text = str(err.get("text", ""))
        self.assertIn("update failed (exit 3)", text)
        self.assertIn(str(self.log_path), text)
        self.assertNotIn("already running", text)

    async def test_refusal_search_covers_only_this_run(self) -> None:
        # A refusal left in the log by an EARLIER run must not be blamed
        # on this one: only the slice appended by this installer counts.
        self.log_path.write_text(f"old run\n{REFUSAL}\n")
        self._install_stub(FAILING_INSTALL_SH)
        reader_a, writer_a = await self._connect()
        await self._send(writer_a, {"type": "runUpdate"})
        err = await self._drain_until(reader_a, _has_type("error"))
        self.assertIn("update failed (exit 3)", str(err.get("text", "")))

    async def test_clean_exit_reports_nothing_more(self) -> None:
        self._install_stub(SUCCEEDING_INSTALL_SH)
        reader_a, writer_a = await self._connect()
        await self._send(writer_a, {"type": "runUpdate"})
        await self._drain_until(reader_a, _has_type("notice"))
        await self._wait_for_watcher()
        proc = self.server._update_proc
        assert proc is not None
        self.assertEqual(proc.returncode, 0)
        self.assertEqual(await self._banners_before_probe(reader_a, writer_a), [])
        self.assertIn("Source bootstrap complete", self.log_path.read_text())

    @unittest.skipIf(sys.platform == "win32",
                     "Windows refuses to unlink a log the installer holds open")
    async def test_missing_log_still_reports_the_generic_failure(self) -> None:
        # The log vanishing under a running installer (a cleanup of
        # ~/.kiss) must not turn the report into an unhandled exception.
        self._install_stub(self._held_stub())
        reader_a, writer_a = await self._connect()
        await self._send(writer_a, {"type": "runUpdate"})
        await self._drain_until(reader_a, _has_type("notice"))
        await self._wait_for_spawn()
        proc = self.server._update_proc
        assert proc is not None
        self.assertIsNone(proc.poll())
        self.log_path.unlink()
        self.release.write_text("")
        err = await self._drain_until(reader_a, _has_type("error"))
        self.assertIn("update failed (exit 5)", str(err.get("text", "")))

    async def test_spawn_failure_is_reported_and_starts_no_watcher(self) -> None:
        # The update log's directory being a plain file makes the spawn
        # itself fail (mkdir raises): the error is reported as before and
        # there is no process to watch.
        self._install_stub(SUCCEEDING_INSTALL_SH)
        blocker = Path(self.tmpdir) / "not-a-dir"
        blocker.write_text("")
        self.server._update_log_path = blocker / "update.log"
        reader_a, writer_a = await self._connect()
        await self._send(writer_a, {"type": "runUpdate"})
        await self._drain_until(reader_a, _has_type("notice"))
        err = await self._drain_until(reader_a, _has_type("error"))
        self.assertIn(f"Failed to start {PRODUCT_NAME} update", str(err.get("text", "")))
        self.assertEqual((err["command"], err["done"]), ("runUpdate", True))
        # Commands on one connection are dispatched sequentially, so a
        # probe round-trip proves _handle_run_update has finished.
        self.assertEqual(await self._banners_before_probe(reader_a, writer_a), [])
        self.assertIsNone(self.server._update_watch_task)
        self.assertFalse(self.server._update_starting)

    async def test_stop_cancels_a_pending_watcher(self) -> None:
        self._install_stub(self._held_stub())
        reader_a, writer_a = await self._connect()
        await self._send(writer_a, {"type": "runUpdate"})
        await self._drain_until(reader_a, _has_type("notice"))
        task = await self._wait_for_spawn()
        self.assertFalse(task.done())
        await self.server.stop_async()
        self.assertTrue(task.cancelled())
        self.assertIsNone(self.server._update_watch_task)
