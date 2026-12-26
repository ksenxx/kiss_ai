# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end test: a ``machineAction`` whose action blows up still answers (F11).

A machine action can raise something other than ``MachineError`` (the
``OSError`` of a registry whose lock file cannot be opened);
``_reply_machine_action`` ran that in a background task without the
``try/except`` of its sibling replies, so the task died silently and
the client never got its ``machines`` reply.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any
from unittest import IsolatedAsyncioTestCase

from kiss.agents.sorcar import machines as mach
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.conftest import find_free_port
from kiss.tests.local_ws import _generate_self_signed_cert, open_local_connection
from kiss.tests.server.conftest import recv_until


class TestMachineActionReplyOnUnexpectedError(IsolatedAsyncioTestCase):
    """A ``machineAction`` that raises an unexpected exception is answered with its error."""

    async def asyncSetUp(self) -> None:
        # Each cleanup is registered as its resource starts: unittest skips
        # asyncTearDown when the set-up fails part-way.
        self.tmpdir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)
        mach.save_machines([])
        self.addCleanup(mach.save_machines, [])
        root = Path(self.tmpdir)
        certfile = root / "cert.pem"
        keyfile = root / "key.pem"
        _generate_self_signed_cert(certfile, keyfile)
        self.server = RemoteAccessServer(
            host="127.0.0.1", port=find_free_port(), certfile=str(certfile),
            keyfile=str(keyfile), url_file=root / "remote-url.json",
            local_endpoint_file=root / "sorcar-local.json",
        )
        # Registered before the start: one that fails part-way is stopped too.
        self.addAsyncCleanup(self.server.stop_async)
        await self.server.start_async()
        self.reader, self.writer = await open_local_connection(self.server)
        self.addCleanup(self.writer.close)

    async def _ask(self, cmd: dict[str, Any], reply_type: str) -> dict[str, Any]:
        """Send *cmd*; return the *reply_type* frame answering it, all within one 20 s deadline.

        A ``machineAction`` is answered by the ``machines`` frame naming its
        action: the registry watch pushes ones of its own (``action`` "").
        """
        self.writer.write(json.dumps(cmd).encode("utf-8") + b"\n")
        await self.writer.drain()
        async with asyncio.timeout(20):
            while True:
                msg = await recv_until(self.reader.readline, reply_type, 20)
                if cmd["type"] != "machineAction" or msg.get("action") == cmd["action"]:
                    return msg

    async def test_malformed_ipv6_address_is_answered_with_an_error(self) -> None:
        reply = await self._ask({
            "type": "machineAction", "action": "add", "name": "",
            "address": "[::1", "machinePassword": "pw",
        }, "machines")
        self.assertEqual(reply["action"], "add")
        self.assertIn("Invalid IPv6 URL", reply["error"])
        # Nothing was registered: the report lists this daemon alone.
        self.assertEqual([m for m in reply["machines"] if not m["local"]], [])
        # The connection is still served: a plain poll answers too.
        polled = await self._ask({"type": "getMachines"}, "machines")
        self.assertEqual(polled["error"], "")

    async def test_an_action_that_raises_is_answered_with_its_error(self) -> None:
        # A directory where the registry's lock file belongs: opening it is an OSError.
        lock = mach.machines_file().with_suffix(".lock")
        lock.unlink(missing_ok=True)
        lock.mkdir()
        try:
            with self.assertLogs("kiss.server.sorcar", "WARNING") as logged:
                reply = await self._ask(
                    {"type": "machineAction", "action": "remove", "name": "box"}, "machines",
                )
        finally:
            lock.rmdir()
        self.assertIn("machineAction remove failed", "\n".join(logged.output))
        self.assertEqual(reply["action"], "remove")
        self.assertIn(lock.name, reply["error"])
        polled = await self._ask({"type": "getMachines"}, "machines")
        self.assertEqual(polled["error"], "")
