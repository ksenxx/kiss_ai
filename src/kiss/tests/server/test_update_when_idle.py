# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the update toast's "Update when idle" action.

Pressing "Update when idle" sends ``updateWhenIdle`` to the daemon, which
arms a poller that runs ``install.sh`` the first time no task is in
flight, and rebroadcasts ``update_available`` with ``pendingIdle`` so
every chat window's toast shows the armed state.  ``cancel: true``
disarms it; a direct ``runUpdate`` supersedes it.

The daemon is real (local WSS transport, fake PyPI endpoint, a stub
``install.sh`` that records each launch in a marker file); a running
task is represented by a live ``AgentState`` in the agent registry,
exactly as the task runner registers one.  A command that leaves the
``pendingIdle`` flag as it was is fenced with a ``ping`` on the same
connection (:meth:`_commands_handled`): a periodic publication with the
old flag says nothing about whether the command was handled.  Once no
poller exists and no installer runs, nothing can launch any more, so
the launch count is final there and no test sleeps for it.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import kiss.server.agent_state as agent_state
import kiss.server.web_server as ws
from kiss.tests.local_ws import LocalReader, LocalWriter
from kiss.tests.server.parallel_agent_harness import override_attribute
from kiss.tests.server.test_update_available_check import _UpdateCheckTestBase

INSTALL_SH = """#!/bin/bash
echo launched >> "{marker}"
exit 0
"""

# Blocks until the release file appears, so an update can be held "in
# progress" for as long as a test needs; gives up once the tmpdir is
# gone or after two minutes because it runs detached and outlives pytest.
HELD_INSTALL_SH = """#!/bin/bash
while [ ! -e "{release}" ]; do
    [ -d "{tmpdir}" ] || exit 5
    [ "$SECONDS" -lt 120 ] || exit 6
    sleep 0.05
done
exit 0
"""


class TestUpdateWhenIdle(_UpdateCheckTestBase):
    """Arm, wait for idle, install; cancel; supersede; idempotence."""

    async def asyncSetUp(self) -> None:
        override_attribute(self, ws, "_IDLE_UPDATE_POLL_S", 0.05)
        await super().asyncSetUp()
        self.install_root = Path(self.tmpdir) / "kiss_ai"
        self.install_root.mkdir()
        self.server._install_root = self.install_root
        self.server._update_log_path = Path(self.tmpdir) / "update.log"
        self.marker = Path(self.tmpdir) / "launched"
        self.release = Path(self.tmpdir) / "release"
        self._install_stub(INSTALL_SH.format(marker=self.marker))
        self.busy = agent_state.AgentState(
            "idle-update-task", tab_id="idle-update-tab", is_task_active=True,
        )
        # Cleanups run after asyncTearDown: the poller is disarmed first.
        self.addCleanup(agent_state.unregister, self.busy.task_id, self.busy)
        self._writers: list[LocalWriter] = []
        self.addAsyncCleanup(self._close_writers)

    async def asyncTearDown(self) -> None:
        await self._end_updates(self.release)
        await super().asyncTearDown()

    async def _close_writers(self) -> None:
        for writer in self._writers:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass

    def _install_stub(self, body: str) -> None:
        script = self.install_root / "install.sh"
        script.write_text(body)
        script.chmod(0o755)

    def _launches(self) -> int:
        if not self.marker.exists():
            return 0
        return len(self.marker.read_text().splitlines())

    async def _client(self) -> tuple[LocalReader, LocalWriter]:
        reader, writer = await self._connect_local()
        self._writers.append(writer)
        await self._send_ready(writer, "tab-idle-update")
        return reader, writer

    async def _send(self, writer: LocalWriter, cmd: dict[str, object]) -> None:
        writer.write(json.dumps(cmd).encode("utf-8") + b"\n")
        await writer.drain()

    async def _wait_pending_idle(
        self, reader: LocalReader, expected: bool,
    ) -> dict[str, object]:
        """Read events until an ``update_available`` with the wanted flag."""
        return await self._wait_for_event(
            reader, "update_available", timeout=15.0, pendingIdle=expected,
        )

    async def _wait_launches(self, count: int) -> None:
        await self._wait_until(lambda: self._launches() >= count, f"{count} launches")

    async def _wait_nothing_pending(self) -> None:
        """Wait until no poller exists and no installer runs: the launch count is final."""
        await self._wait_until(
            lambda: (
                self.server._update_when_idle_task is None
                and not self.server._update_in_progress()
            ),
            "the poller and the installer to finish",
        )

    async def test_installs_once_the_running_task_finishes(self) -> None:
        agent_state.register(self.busy)
        reader, writer = await self._client()
        ev = await self._wait_pending_idle(reader, False)
        self.assertTrue(ev["available"])

        await self._send(writer, {"type": "updateWhenIdle"})
        await self._wait_pending_idle(reader, True)
        # Still armed: the launch consumes the armed generation.
        self.assertTrue(self.server._update_when_idle_armed)
        self.assertEqual(self._launches(), 0)

        # The task finishes: the poller disarms, installs (the "getting
        # installed" notice goes to every window), then rebroadcasts.
        self.busy.is_task_active = False
        notice = await self._wait_for_event(reader, "notice")
        self.assertIn("getting installed", str(notice["text"]))
        self.assertNotIn("connId", notice)
        await self._wait_pending_idle(reader, False)
        await self._wait_launches(1)
        self.assertFalse(self.server._update_when_idle_armed)
        # The finished poller drops its own task reference.
        await self._wait_nothing_pending()
        self.assertEqual(self._launches(), 1)

    async def test_installs_immediately_when_already_idle(self) -> None:
        reader, writer = await self._client()
        await self._wait_pending_idle(reader, False)
        await self._send(writer, {"type": "updateWhenIdle"})
        await self._wait_launches(1)
        self.assertFalse(self.server._update_when_idle_armed)

    async def test_cancel_disarms_and_nothing_is_installed(self) -> None:
        agent_state.register(self.busy)
        reader, writer = await self._client()
        await self._wait_pending_idle(reader, False)
        await self._send(writer, {"type": "updateWhenIdle"})
        await self._wait_pending_idle(reader, True)

        await self._send(writer, {"type": "updateWhenIdle", "cancel": True})
        await self._wait_pending_idle(reader, False)
        await self._commands_handled(reader, writer)
        self.assertIsNone(self.server._update_when_idle_task)
        self.assertFalse(self.server._update_when_idle_armed)

        self.busy.is_task_active = False
        await self._wait_nothing_pending()
        self.assertEqual(self._launches(), 0)

    async def test_cancel_with_nothing_pending_is_harmless(self) -> None:
        reader, writer = await self._client()
        await self._wait_pending_idle(reader, False)
        await self._send(writer, {"type": "updateWhenIdle", "cancel": True})
        await self._commands_handled(reader, writer)
        self.assertIsNone(self.server._update_when_idle_task)
        self.assertFalse(self.server._update_when_idle_armed)
        self.assertFalse(self.server._update_in_progress())
        self.assertEqual(self._launches(), 0)

    async def test_direct_update_supersedes_pending_idle_update(self) -> None:
        agent_state.register(self.busy)
        reader, writer = await self._client()
        await self._wait_pending_idle(reader, False)
        await self._send(writer, {"type": "updateWhenIdle"})
        await self._wait_pending_idle(reader, True)

        await self._send(writer, {"type": "runUpdate"})
        await self._wait_pending_idle(reader, False)
        await self._wait_launches(1)
        await self._commands_handled(reader, writer)
        self.assertIsNone(self.server._update_when_idle_task)

        # The poller was disarmed, so the task finishing launches nothing.
        self.busy.is_task_active = False
        await self._wait_nothing_pending()
        self.assertEqual(self._launches(), 1)

    async def test_arming_twice_keeps_the_single_poller(self) -> None:
        """A second arm is ignored while a poller task exists.

        The same ``_update_when_idle_task is None`` gate also rejects a
        re-arm during a finished poller's final broadcast (after a very
        fast installer exit); that window cannot be held open
        deterministically without patching the broadcast, so only the
        armed case is exercised here.
        """
        agent_state.register(self.busy)
        reader, writer = await self._client()
        await self._wait_pending_idle(reader, False)
        await self._send(writer, {"type": "updateWhenIdle"})
        await self._wait_pending_idle(reader, True)
        first = self.server._update_when_idle_task
        armed = self.server._update_when_idle_armed

        await self._send(writer, {"type": "updateWhenIdle"})
        await self._commands_handled(reader, writer)
        self.assertIs(self.server._update_when_idle_task, first)
        self.assertEqual(self.server._update_when_idle_armed, armed)

        self.busy.is_task_active = False
        await self._wait_launches(1)
        await self._wait_nothing_pending()
        self.assertEqual(self._launches(), 1)

    async def test_not_armed_while_an_update_is_already_running(self) -> None:
        self._install_stub(
            HELD_INSTALL_SH.format(release=self.release, tmpdir=self.tmpdir),
        )
        reader, writer = await self._client()
        await self._wait_pending_idle(reader, False)
        await self._send(writer, {"type": "runUpdate"})
        notice = await self._wait_for_event(reader, "notice")
        self.assertIn("getting installed", str(notice["text"]))
        await self._wait_until(
            lambda: self.server._update_in_progress() and self.server._update_proc,
            "the installer to run",
        )

        await self._send(writer, {"type": "updateWhenIdle"})
        await self._commands_handled(reader, writer)
        self.assertIsNone(self.server._update_when_idle_task)
        self.assertFalse(self.server._update_when_idle_armed)

    async def test_shutdown_cancels_the_pending_poller(self) -> None:
        agent_state.register(self.busy)
        reader, writer = await self._client()
        await self._wait_pending_idle(reader, False)
        await self._send(writer, {"type": "updateWhenIdle"})
        await self._wait_pending_idle(reader, True)
        task = self.server._update_when_idle_task
        assert task is not None

        await self.server.stop_async()
        self.assertTrue(task.cancelled())
        self.assertIsNone(self.server._update_when_idle_task)
        self.busy.is_task_active = False
        self.assertFalse(self.server._update_in_progress())
        self.assertEqual(self._launches(), 0)

    async def test_a_server_that_stops_installs_nothing(self) -> None:
        """Neither the poller armed before a stop nor one asked for during it installs.

        The stop waits for a start in flight (the lifecycle lock, held
        here the way that start holds it) before it sweeps the server's
        loops and tasks.  The armed poller woke in that wait, found the
        last task ended and the sweep not begun, and started an
        installer on a server that stops.  An ``updateWhenIdle`` handled
        in it (a command read just before) started a new poller that
        nothing cancelled.
        """
        agent_state.register(self.busy)
        reader, writer = await self._client()
        await self._wait_pending_idle(reader, False)
        await self._send(writer, {"type": "updateWhenIdle"})
        await self._wait_pending_idle(reader, True)
        async with self.server._lifecycle_lock:
            stop = asyncio.ensure_future(self.server.stop_async())
            await asyncio.sleep(0)  # the stop runs up to its first wait
            self.busy.is_task_active = False
            await self.server._handle_update_when_idle()
            # Six polls of the armed poller with the daemon idle: the
            # window in which it used to start the installer.
            await asyncio.sleep(ws._IDLE_UPDATE_POLL_S * 6)
            self.assertFalse(stop.done(), "the stop did not wait for the lifecycle lock")
        await stop
        self.assertIsNone(self.server._update_when_idle_task)
        self.assertFalse(self.server._update_when_idle_armed)
        self.assertFalse(self.server._update_in_progress())
        self.assertEqual(self._launches(), 0)

    async def test_update_handled_as_the_server_stops_installs_nothing(self) -> None:
        """A ``runUpdate`` read before the stop and handled once it began starts no installer."""
        stop = asyncio.ensure_future(self.server.stop_async())
        update = asyncio.ensure_future(self.server._handle_run_update())
        await asyncio.gather(stop, update)
        # Its guards are released: neither an installer in progress nor tasks refused.
        self.assertFalse(self.server._update_in_progress())
        self.assertFalse(self.server._agent_server._update_installing)
        self.assertEqual(self._launches(), 0)
