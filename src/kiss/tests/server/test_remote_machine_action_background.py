# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end test: a slow ``machineAction`` does not hold up the connection's other commands.

A real daemon and a client on its local connection.  The client adds a
machine whose address is a listener that accepts and then never
answers (``add`` tries the TLS handshake for ``REQUEST_TIMEOUT``
twice), and sends ``ping`` right behind it.  The ``pong`` must arrive
at once -- the round trip runs in the background like the subpanel's
poll -- and the refused ``add`` is answered with its ``machines``
reply afterwards.
"""

from __future__ import annotations

import asyncio
import functools
import json
import shutil
import socket
import sys
import tempfile
import time
from pathlib import Path
from typing import Any
from unittest import IsolatedAsyncioTestCase

from kiss.agents.sorcar import machines as mach
from kiss.server import sidebar_panels
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.local_ws import _generate_self_signed_cert, open_local_connection
from kiss.tests.remote_daemon import forget_machines
from kiss.tests.server.pause import Pause, Pauses


def _pings(name: str, local: dict[str, Any]) -> bool:
    """Pause matcher at ``MachineLink.request``: a ``ping`` of machine *name*."""
    return bool(local["cmd"].get("type") == "ping" and local["self"].machine.name == name)


def _dials_for_work_dirs(_local: dict[str, Any]) -> bool:
    """Pause matcher at ``MachineLink._dial``: a dial made by ``machine_work_dirs``."""
    frame = sys._getframe()
    while frame is not None and frame.f_code is not sidebar_panels.machine_work_dirs.__code__:
        frame = frame.f_back  # type: ignore[assignment]
    return frame is not None


class TestMachineActionInBackground(IsolatedAsyncioTestCase):
    """``machineAction``, ``getMachineWorkDirs`` and ``setWorkDir(machine)`` run off the stream."""

    async def asyncSetUp(self) -> None:
        # Cleanups, each registered as its resource starts, not asyncTearDown:
        # unittest skips the tear-down when the set-up fails.
        self.tmpdir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)
        forget_machines()
        self.addCleanup(forget_machines)  # the pins of the silent machines, too
        root = Path(self.tmpdir)
        # A listener that accepts connections and never speaks: every
        # handshake against it runs to its timeout.
        self.silent = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.addCleanup(self.silent.close)
        self.silent.bind(("127.0.0.1", 0))
        self.silent.listen(8)
        self.silent_url = f"https://127.0.0.1:{self.silent.getsockname()[1]}"
        self.certfile = root / "cert.pem"
        keyfile = root / "key.pem"
        _generate_self_signed_cert(self.certfile, keyfile)
        self.server = RemoteAccessServer(
            host="127.0.0.1", port=0, certfile=str(self.certfile),
            keyfile=str(keyfile), url_file=root / "remote-url.json",
            local_endpoint_file=root / "sorcar-local.json",
        )
        # Registered before the start: one that fails part-way is stopped too.
        self.addAsyncCleanup(self.server.stop_async)
        await self.server.start_async()
        self.reader, self.writer = await open_local_connection(self.server)
        self.addCleanup(self.writer.close)

    async def _send(self, cmd: dict[str, Any]) -> None:
        self.writer.write(json.dumps(cmd).encode("utf-8") + b"\n")
        await self.writer.drain()

    async def _assert_pong_is_prompt(self, cmd: dict[str, Any], reply_type: str) -> dict[str, Any]:
        """Send *cmd* then ``ping``; the pong must not wait for *cmd*'s *reply_type* reply.

        Returns the *reply_type* reply.  The order of the two is the test;
        the reply's error, the silent listener's TLS handshake timing out,
        proves the machine held the command, however long the client
        took to send it (a time bound on the client's clock would not:
        the registry watcher's ping of a machine just registered may have
        started the link's wait before the command was sent).
        """
        await self._send(cmd)
        sent = time.monotonic()
        await self._send({"type": "ping"})
        pong_at: float | None = None
        deadline = sent + 60.0
        while True:
            remaining = deadline - time.monotonic()
            self.assertGreater(remaining, 0, f"no {reply_type} reply within 60s")
            line = await asyncio.wait_for(self.reader.readline(), timeout=remaining)
            assert line, "local connection closed"
            msg: dict[str, Any] = json.loads(line.decode("utf-8"))
            if msg.get("type") == "pong":
                pong_at = time.monotonic()
            elif msg.get("type") == reply_type:
                break
        self.assertIsNotNone(pong_at, "the pong waited for the machine round trip")
        self.assertIn(
            "timed out", msg.get("error", ""),
            "the machine did not hold the command: the test exercised nothing",
        )
        return msg

    def _register_silent_machine(self, name: str) -> None:
        """Register *name* at the silent listener with a pinned certificate.

        With the pin the link really connects (and stalls in the TLS
        handshake) rather than failing at once on a missing pin.
        """
        machine = mach.Machine(name=name, url=self.silent_url, password="pw")
        machine.cert_file().parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.certfile, machine.cert_file())
        mach.save_machines([*mach.load_machines(), machine])

    async def test_add_of_a_silent_host_does_not_block_ping(self) -> None:
        reply = await self._assert_pong_is_prompt({
            "type": "machineAction", "action": "add", "name": "mute",
            "address": self.silent_url, "machinePassword": "pw",
        }, "machines")
        self.assertEqual(reply["action"], "add")
        self.assertNotEqual(reply["error"], "")
        self.assertEqual([m["name"] for m in reply["machines"]][1:], [])

    async def _next_of(self, *types: str) -> dict[str, Any]:
        """Return the next message of one of *types*, waited for 60 s in all."""
        async with asyncio.timeout(60.0):
            while True:
                line = await self.reader.readline()
                assert line, "local connection closed"
                msg: dict[str, Any] = json.loads(line.decode("utf-8"))
                if msg.get("type") in types:
                    return msg

    async def _assert_pong_while_dialing(self, name: str, cmd: dict[str, Any]) -> dict[str, Any]:
        """Register silent machine *name*, send *cmd* for it and ``ping`` while its dial is held.

        The registry watch's ping of the new machine is held at its
        request first: its timeout would back the link off, and *cmd*
        would be answered with that cached failure without dialing.
        *cmd*'s own dial is held at its start, past the back-off check,
        and the ``pong`` must arrive meanwhile.  Returns the
        ``machineWorkDirs`` reply, which follows once the dial is let go.
        """
        watched = Pause(mach.MachineLink.request.__code__, functools.partial(_pings, name))
        dialing = Pause(mach.MachineLink._dial.__code__, _dials_for_work_dirs)
        with Pauses(watched, dialing):
            self._register_silent_machine(name)
            self.assertTrue(await asyncio.to_thread(watched.paused.wait, 60.0))
            await self._send(cmd)
            self.assertTrue(await asyncio.to_thread(dialing.paused.wait, 60.0))
            await self._send({"type": "ping"})
            first = await self._next_of("pong", "machineWorkDirs")
            self.assertEqual(first["type"], "pong", "the pong waited for the machine")
        reply = await self._next_of("machineWorkDirs")
        self.assertFalse(watched.expired or dialing.expired)
        self.assertIn("timed out", reply["error"])
        return reply

    async def test_work_dirs_of_a_silent_machine_do_not_block_ping(self) -> None:
        # Each command gets a machine of its own, registered right
        # before it: a link that timed out backs off and answers the
        # next request at once.
        reply = await self._assert_pong_while_dialing(
            "mute", {"type": "getMachineWorkDirs", "machine": "mute"},
        )
        self.assertEqual(reply["machine"], "mute")
        self.assertNotIn("set", reply)
        reply = await self._assert_pong_while_dialing(
            "mute2", {"type": "setWorkDir", "machine": "mute2", "workDir": self.tmpdir},
        )
        self.assertEqual(reply["machine"], "mute2")
        self.assertIs(reply["set"], True)
        self.assertNotEqual(reply["error"], "")

    async def test_machine_replies_keep_command_order(self) -> None:
        """A quick command for a machine sent behind a slow one for it is answered after it.

        ``setWorkDir`` on the silent machine stalls for the handshake
        timeout; ``machineAction remove`` of that machine answers
        without any network.  Run as independent background tasks the
        quick reply would overtake the slow one (and a later
        ``setWorkDir`` could apply before an earlier one): one
        machine's replies must come back in the order the commands were
        sent.  Another machine's are not held up
        (``test_machine_queues_sweep1030.py``).
        """
        self._register_silent_machine("mute")
        await self._send({"type": "setWorkDir", "machine": "mute", "workDir": self.tmpdir})
        await self._send({"type": "machineAction", "action": "remove", "name": "mute"})
        replies: list[str] = []
        deadline = time.monotonic() + 60.0
        while len(replies) < 2:
            remaining = deadline - time.monotonic()
            self.assertGreater(remaining, 0, "no machineWorkDirs or remove reply within 60s")
            line = await asyncio.wait_for(self.reader.readline(), timeout=remaining)
            assert line, "local connection closed"
            msg: dict[str, Any] = json.loads(line.decode("utf-8"))
            if msg.get("type") == "machineWorkDirs" or msg.get("action") == "remove":
                replies.append(msg["type"])
        self.assertEqual(replies, ["machineWorkDirs", "machines"])
