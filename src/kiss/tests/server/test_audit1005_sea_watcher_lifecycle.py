# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The daemon's SEA slash-command registry subscription lifecycle.

End-to-end over a real :class:`RemoteAccessServer` and a real local
WebSocket client:

* while the server runs, a registry change fans a ``seaCommands``
  event out to every connected client (the subscription installed by
  ``_start_sea_command_watcher``);
* the subscription is installed exactly once even when the start hook
  runs again (a rebound listener);
* ``stop_async`` removes the subscription and stops the poller, so a
  server torn down in-process leaves no subscriber bound to its dead
  printer behind;
* the watcher's first scan of the SEA folders, made while the server
  starts, does not keep the clients that connect meanwhile waiting.
"""

from __future__ import annotations

import asyncio
import functools
import json
import os
import shutil
import tempfile
import threading
from pathlib import Path
from typing import Any
from unittest import IsolatedAsyncioTestCase

from kiss.agents.sorcar import sea_commands
from kiss.server import agent_state
from kiss.server.web_server import RemoteAccessServer, WebPrinter
from kiss.tests.agents.sorcar.conftest import reset_sea_registry
from kiss.tests.local_ws import LocalReader, open_local_connection
from kiss.tests.persistence_helpers import redirect_db, restore_db
from kiss.tests.server.parallel_agent_harness import restore_env
from kiss.tests.server.pause import Pause


def _watcher_threads() -> list[threading.Thread]:
    return [
        t for t in threading.enumerate() if t.name == "kiss-sea-registry-watcher" and t.is_alive()
    ]


def _on_broadcast_thread(held: list[threading.Thread], _locals: dict[str, Any]) -> bool:
    """Pause predicate: the entering thread is the detached SEA-command broadcaster.

    Every such thread is appended to *held*, so the test can join it.
    """
    thread = threading.current_thread()
    if thread.name != "kiss-sea-commands-broadcast":
        return False
    held.append(thread)
    return True


async def _serve(
    server: RemoteAccessServer, started: threading.Event, stop: threading.Event,
) -> None:
    """Run *server* on this thread's loop from its start until *stop* is set."""
    await server.start_async()
    started.set()
    try:
        while not stop.is_set():
            await asyncio.sleep(0.02)
    finally:
        await server.stop_async()


class _PrivateHomeCase(IsolatedAsyncioTestCase):
    """A server that is not started yet, in a KISS home of the test's own."""

    async def asyncSetUp(self) -> None:
        # Each change registers its undo at once: a later set-up step that
        # raises skips asyncTearDown, never these cleanups (run in reverse).
        reset_sea_registry()
        self.addCleanup(reset_sea_registry)
        self.tmpdir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmpdir, True)
        kiss_dir = Path(self.tmpdir) / ".kiss"
        # A private KISS home: the test writes its own ``SEAS.md`` there
        # and never touches the suite-wide one.
        self.addCleanup(restore_env, "KISS_HOME", os.environ.get("KISS_HOME"))
        os.environ["KISS_HOME"] = str(kiss_dir)
        self.addCleanup(restore_db, redirect_db(kiss_dir))
        self.addCleanup(agent_state.agent_states.clear)
        self.server = RemoteAccessServer(
            host="127.0.0.1",
            port=0,
            url_file=Path(self.tmpdir) / "remote-url.json",
            local_endpoint_file=Path(self.tmpdir) / "sorcar-local.json",
        )


class SeaWatcherStartTest(_PrivateHomeCase):
    """The watcher's first scan is not made on the server's event loop."""

    async def test_clients_are_served_while_the_first_scan_runs(self) -> None:
        """A client that connects during the start-up scan of the SEA folders is answered.

        The listeners are bound and the endpoint is published before the
        watcher starts, and its first scan parses every SEA script it
        finds.  Made on the event loop, it left whoever connected
        meanwhile (a window reopened right after a restart, another
        daemon dialling this machine) without an answer for as long as
        it took: seconds on a busy machine, more than a handshake waits.
        """
        started, stop = threading.Event(), threading.Event()
        serving = threading.Thread(
            target=asyncio.run, args=(_serve(self.server, started, stop),), daemon=True
        )
        with Pause(sea_commands._scan_sources.__code__, lambda _locals: True) as scan:
            serving.start()
            try:
                self.assertTrue(await asyncio.to_thread(scan.paused.wait, 30), "no first scan")
                _reader, writer = await open_local_connection(self.server)
                writer.close()
                await writer.wait_closed()
            finally:
                scan.release()
                stop.set()
                await asyncio.to_thread(serving.join, 60)
        self.assertTrue(started.is_set(), "the server did not finish starting")
        self.assertFalse(serving.is_alive(), "the server did not stop")


class SeaWatcherLifecycleTest(_PrivateHomeCase):
    """The server subscribes once, broadcasts changes, and unsubscribes on stop."""

    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        # Registered before the start, so a start that raises is stopped too.
        self.addAsyncCleanup(self.server.stop_async)
        await self.server.start_async()

    async def _recv_until(
        self,
        reader: LocalReader,
        event_type: str,
        timeout: float = 5.0,
    ) -> dict[str, Any]:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while True:
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise AssertionError(f"no {event_type!r} event within {timeout}s")
            line = await asyncio.wait_for(reader.readline(), remaining)
            if not line:
                raise AssertionError("connection closed before the event arrived")
            event: dict[str, Any] = json.loads(line)
            if event.get("type") == event_type:
                return event

    async def test_registry_change_reaches_clients_and_stop_unsubscribes(
        self,
    ) -> None:
        """One subscription while running; broadcast on change; none after stop."""
        with sea_commands._lock:
            subscribers = list(sea_commands._subscribers)
        self.assertEqual(len(subscribers), 1)
        self.assertTrue(_watcher_threads(), "registry poller not started")

        # A second start hook (a rebound listener) must not stack a
        # duplicate subscriber.
        self.server._start_sea_command_watcher()
        with sea_commands._lock:
            self.assertEqual(len(sea_commands._subscribers), 1)

        reader, writer = await open_local_connection(self.server)
        try:
            folder = Path(self.tmpdir) / "seas"
            sea = folder / "auditfcmd" / "auditfcmd_sea.py"
            sea.parent.mkdir(parents=True)
            sea.write_text("# stub SEA\n", encoding="utf-8")
            sea_commands.seas_md_path().write_text(f"{folder}\n", encoding="utf-8")
            # The poller would notice within its interval; refresh now
            # so the test exercises the subscriber -> broadcast path
            # without waiting on it.
            await asyncio.to_thread(sea_commands.refresh_registry)
            # The startup rescan's broadcast, carrying the list from
            # before the write, may reach this client first.
            event = await self._recv_until(reader, "seaCommands")
            while "auditfcmd" not in event["commands"]:
                event = await self._recv_until(reader, "seaCommands")
        finally:
            writer.close()
            await writer.wait_closed()

        await self.server.stop_async()
        with sea_commands._lock:
            self.assertEqual(sea_commands._subscribers, [])
        self.assertFalse(self.server._sea_command_subscribed)
        self.assertEqual(_watcher_threads(), [])
        # Stopping twice is harmless (the blocking start() cleanup and
        # stop_async may both run in one process).
        self.server._stop_sea_command_watcher()
        with sea_commands._lock:
            self.assertEqual(sea_commands._subscribers, [])

    async def test_detached_broadcast_never_leaves_clients_on_a_stale_list(
        self,
    ) -> None:
        """A rescan published between the detached broadcaster's last registry
        check and its send must not be taken back by that (older) send: the
        last ``seaCommands`` event a client receives is the current registry.
        """
        folder = Path(self.tmpdir) / "seas"
        for name in ("stalecmdone", "stalecmdtwo"):
            sea = folder / name / f"{name}_sea.py"
            sea.parent.mkdir(parents=True)
        (folder / "stalecmdone" / "stalecmdone_sea.py").write_text("# stub SEA\n", encoding="utf-8")
        sea_commands.seas_md_path().write_text(f"{folder}\n", encoding="utf-8")
        await asyncio.to_thread(sea_commands.refresh_registry)
        reader, writer = await open_local_connection(self.server)
        held: list[threading.Thread] = []
        try:
            matching = functools.partial(_on_broadcast_thread, held)
            with Pause(WebPrinter.broadcast_to_user.__code__, matching) as pause:
                # A notification on the loop (a rescan made there) starts
                # the detached broadcaster; it is held at its send, after
                # its last registry check.
                self.server._on_sea_commands_changed(sea_commands.list_commands())
                self.assertTrue(await asyncio.to_thread(pause.paused.wait, 30))
                (folder / "stalecmdtwo" / "stalecmdtwo_sea.py").write_text(
                    "# stub SEA\n", encoding="utf-8",
                )
                await asyncio.to_thread(sea_commands.refresh_registry)
                newer = await self._recv_until(reader, "seaCommands")
                self.assertIn("stalecmdtwo", newer["commands"])
                pause.release()
            for thread in held:
                await asyncio.to_thread(thread.join, 30)
                self.assertFalse(thread.is_alive(), "the released broadcaster did not finish")
            # Everything the broadcaster sent precedes this probe's reply.
            writer.write(json.dumps({"type": "activeTasksQuery"}).encode() + b"\n")
            await writer.drain()
            last = newer
            loop = asyncio.get_running_loop()
            deadline = loop.time() + 10
            while True:
                line = await asyncio.wait_for(reader.readline(), max(0.0, deadline - loop.time()))
                self.assertTrue(line, "connection closed before the probe's reply")
                event = json.loads(line)
                if event.get("type") == "activeTasksResponse":
                    break
                if event.get("type") == "seaCommands":
                    last = event
            self.assertIn(
                "stalecmdtwo", last["commands"],
                "regression: the detached broadcaster's older list was delivered last",
            )
        finally:
            writer.close()
            await writer.wait_closed()
