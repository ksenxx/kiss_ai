# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration tests: the bottom strip's machine pick is ONE global value.

``setMachine`` from any connection (the bottom-strip machine drop-down)
is the machine a new chat's tasks run on for every connection: the
daemon persists it as ``config.json`` ``last_machine`` (``configData``
carries it on load) and broadcasts ``machineChanged`` to every client.
A chat that already shows a task keeps that task's machine on the
client side (``kiss.server.remote_tabs`` binds it); the global pick
never moves a bound tab.

These tests bind a loopback WSS listener on an ephemeral port with an
endpoint file under a temp dir and open two real local client
connections that simulate two surfaces.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import tempfile
import threading
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any
from unittest import IsolatedAsyncioTestCase

import kiss.core.user_config as vc
from kiss.server.commands import _CommandsMixin
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.local_ws import LocalReader, LocalWriter, open_local_connection
from kiss.tests.server.conftest import redirect_persistence, restore_persistence, run_workers
from kiss.tests.server.pause import Pause, Pauses, any_call, noted


async def _close_writer(writer: LocalWriter) -> None:
    """Close one client connection and wait for it to be gone."""
    writer.close()
    try:
        await writer.wait_closed()
    except (ConnectionError, OSError):
        pass  # the daemon closed it first


class TestGlobalMachinePick(IsolatedAsyncioTestCase):
    """Two local connections (= two surfaces) sharing one machine pick."""

    async def asyncSetUp(self) -> None:
        # Cleanups, each registered as its resource is taken, not
        # asyncTearDown: unittest skips the tear-down when the set-up
        # fails.  ``config.json`` itself is put back by the shared
        # ``_isolated_shared_config`` fixture.
        self.tmpdir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)
        self.addCleanup(restore_persistence, redirect_persistence(self.tmpdir))
        certfile = Path(self.tmpdir) / "cert.pem"
        keyfile = Path(self.tmpdir) / "key.pem"
        from kiss.tests.local_ws import _generate_self_signed_cert
        _generate_self_signed_cert(certfile, keyfile)
        self.server = RemoteAccessServer(
            host="127.0.0.1",
            port=0,
            certfile=str(certfile),
            keyfile=str(keyfile),
            url_file=Path(self.tmpdir) / "remote-url.json",
            local_endpoint_file=Path(self.tmpdir) / "sorcar-local.json",
        )
        # Registered before the start: one that fails part-way is stopped too.
        self.addAsyncCleanup(self.server.stop_async)
        await self.server.start_async()

    async def _connect(self) -> tuple[LocalReader, LocalWriter]:
        """Open one local connection (simulates one surface)."""
        reader, writer = await open_local_connection(
            self.server, limit=16 * 1024 * 1024,
        )
        self.addAsyncCleanup(_close_writer, writer)  # before the daemon stops
        return reader, writer

    async def _send(self, writer: LocalWriter, cmd: dict[str, Any]) -> None:
        writer.write(json.dumps(cmd).encode("utf-8") + b"\n")
        await writer.drain()

    async def _drain_until(
        self,
        reader: LocalReader,
        predicate: Callable[[dict[str, Any]], bool],
        max_events: int = 100,
        timeout: float = 5.0,
    ) -> dict[str, Any]:
        """Read events until *predicate* matches, within one *timeout* for them all.

        Raises:
            TimeoutError: *timeout* seconds passed with no match.
            AssertionError: *max_events* events passed with no match.
        """
        async with asyncio.timeout(timeout):
            for _ in range(max_events):
                line = await reader.readline()
                assert line, "connection closed unexpectedly"
                msg = json.loads(line.decode("utf-8"))
                assert isinstance(msg, dict)
                if predicate(msg):
                    return msg
        raise AssertionError(
            f"predicate never matched within {max_events} events",
        )

    @staticmethod
    def _machine_changed(machine: str) -> Callable[[dict[str, Any]], bool]:
        """Predicate: the ``machineChanged`` broadcast for *machine*."""
        def _pred(msg: dict[str, Any]) -> bool:
            return msg.get("type") == "machineChanged" and msg.get("machine") == machine
        return _pred

    async def _config_of(
        self, reader: LocalReader, writer: LocalWriter,
    ) -> dict[str, Any]:
        """This daemon's ``configData`` reply to a ``getConfig`` on *writer*."""
        await self._send(writer, {"type": "getConfig"})
        ev = await self._drain_until(
            reader,
            lambda m: m.get("type") == "configData" and not m.get("forwarded"),
        )
        cfg = ev["config"]
        assert isinstance(cfg, dict)
        return cfg

    async def test_set_machine_persists_and_reaches_every_surface(self) -> None:
        """A pick on one surface is persisted and broadcast to both
        surfaces; ``getConfig`` then reports it to both; a pick of this
        machine (``""``) clears it the same way."""
        reader_a, writer_a = await self._connect()
        reader_b, writer_b = await self._connect()
        await self._send(writer_a, {"type": "setMachine", "machine": "gpu-box"})
        for rd in (reader_a, reader_b):
            await self._drain_until(rd, self._machine_changed("gpu-box"))
        self.assertEqual(vc.load_config().get("last_machine"), "gpu-box")
        for rd, wr in ((reader_a, writer_a), (reader_b, writer_b)):
            cfg = await self._config_of(rd, wr)
            self.assertEqual(cfg["last_machine"], "gpu-box")

        await self._send(writer_b, {"type": "setMachine", "machine": ""})
        for rd in (reader_a, reader_b):
            await self._drain_until(rd, self._machine_changed(""))
        self.assertEqual(vc.load_config().get("last_machine"), "")
        cfg = await self._config_of(reader_a, writer_a)
        self.assertEqual(cfg["last_machine"], "")

    async def test_unchanged_or_junk_pick_is_not_broadcast(self) -> None:
        """Picking the machine already picked, or sending a pick that is
        not a string, changes nothing: no broadcast, config untouched.
        The next real pick is still broadcast (nothing is wedged)."""
        reader_a, writer_a = await self._connect()
        await self._send(writer_a, {"type": "setMachine", "machine": "gpu-box"})
        await self._drain_until(reader_a, self._machine_changed("gpu-box"))
        await self._send(writer_a, {"type": "setMachine", "machine": "gpu-box"})
        await self._send(writer_a, {"type": "setMachine", "machine": 42})
        await self._send(writer_a, {"type": "setMachine", "machine": "office"})
        ev = await self._drain_until(
            reader_a, lambda m: m.get("type") == "machineChanged",
        )
        self.assertEqual(ev["machine"], "office", "only the real change is broadcast")
        self.assertEqual(vc.load_config().get("last_machine"), "office")

    async def test_racing_picks_end_with_the_persisted_one_broadcast_last(
        self,
    ) -> None:
        """Commands run on a thread pool, so two surfaces' picks can
        race.  The broadcast goes out under the config lock: the LAST
        ``machineChanged`` every client sees names the persisted pick,
        so no surface is left showing a pick ``config.json`` lost.

        The ``configData`` reply to a ``getConfig`` sent once every pick
        has returned is the fence: it is sent under the same config lock,
        and a connection's frames go out in the order they were queued,
        so it follows the broadcasts of them all and ends the read,
        however long a loaded event loop takes to deliver them."""
        reader, writer = await self._connect()
        backend = self.server._agent_server
        names = ["gpu-box", "office", "lab", "rack-7"]
        # Bounded: a worker that could not start breaks it for the others.
        barrier = threading.Barrier(len(names) * 4, timeout=20)

        def pick(i: int) -> None:
            barrier.wait()
            backend._cmd_set_machine({"type": "setMachine", "machine": names[i % len(names)]})

        # Joined off the loop: a broadcast the picks make may need it.
        errors = await asyncio.to_thread(
            run_workers, [partial(pick, i) for i in range(len(names) * 4)], 60,
        )
        self.assertEqual(errors, [])
        persisted = vc.load_config().get("last_machine")
        self.assertIn(persisted, names)
        await self._send(writer, {"type": "getConfig"})
        seen: list[str] = []
        async with asyncio.timeout(30):
            while True:
                ev = await self._drain_until(reader, self._selection, timeout=30)
                if ev["type"] == "configData":
                    break
                seen.append(str(ev["machine"]))
        self.assertTrue(seen, "at least one pick was broadcast")
        self.assertEqual(seen[-1], persisted, "the last broadcast names the persisted pick")
        self.assertEqual(ev["config"]["last_machine"], persisted)

    @staticmethod
    def _selection(msg: dict[str, Any]) -> bool:
        """Predicate: a ``machineChanged``, or this daemon's ``configData``."""
        return msg.get("type") == "machineChanged" or (
            msg.get("type") == "configData" and not msg.get("forwarded")
        )

    async def _next_selection(self, reader: LocalReader) -> str:
        """The machine the next ``machineChanged`` or ``configData`` puts a surface on."""
        ev = await self._drain_until(reader, self._selection)
        picked = ev["type"] == "machineChanged"
        return str(ev["machine"] if picked else ev["config"]["last_machine"])

    async def test_config_reply_in_flight_does_not_undo_a_newer_pick(self) -> None:
        """A ``getConfig`` reply in flight does not put its surface back on an older machine.

        The reply is held (a :class:`Pause` hook) once it has read
        ``config.json``, and another surface picks a machine.  The
        requesting surface adopts ``machineChanged`` and ``configData``
        ``last_machine`` alike: the last one it receives must name the
        persisted pick, as on the other surface.  The reply is let go
        only once the pick's command has started to run.
        """
        reader_a, writer_a = await self._connect()
        reader_b, writer_b = await self._connect()
        picked = self._machine_changed("gpu-box")
        reply = Pause(vc.get_current_api_keys.__code__, any_call)
        entered = threading.Event()
        admitted = Pause(_CommandsMixin._cmd_set_machine.__code__, partial(noted, entered))
        with Pauses(reply, admitted):
            await self._send(writer_a, {"type": "getConfig"})
            self.assertTrue(await asyncio.to_thread(reply.paused.wait, 10))
            await self._send(writer_b, {"type": "setMachine", "machine": "gpu-box"})
            self.assertTrue(
                await asyncio.to_thread(entered.wait, 10), "the pick never started to run",
            )
            try:  # the pick lands inside the window (the defect) or waits for the reply
                await self._drain_until(reader_b, picked, timeout=1.0)
            except TimeoutError:
                reply.release()
                await self._drain_until(reader_b, picked)
        self.assertFalse(reply.expired, "the held reply was let go by its own timeout")
        adopted = [await self._next_selection(reader_a) for _ in range(2)]
        self.assertEqual(adopted[-1], "gpu-box", f"surface A ends on a superseded pick: {adopted}")
        self.assertEqual(vc.load_config().get("last_machine"), "gpu-box")

    async def test_settings_save_keeps_the_pick(self) -> None:
        """The settings sheet's ``saveConfig`` (which never carries the
        pick) merges into ``config.json``: the pick survives it."""
        reader_a, writer_a = await self._connect()
        await self._send(writer_a, {"type": "setMachine", "machine": "gpu-box"})
        await self._drain_until(reader_a, self._machine_changed("gpu-box"))
        await self._send(
            writer_a, {"type": "saveConfig", "config": {"max_budget": 7}},
        )
        cfg = await self._config_of(reader_a, writer_a)
        self.assertEqual(cfg["last_machine"], "gpu-box")
        self.assertEqual(vc.load_config().get("last_machine"), "gpu-box")
