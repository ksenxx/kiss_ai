# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E: the reply to a ``cronAction`` or a ``machineAction`` names the row it acted on.

A clicked Delete of the Schedule subpanel stays spent (disabled) until
the reply to its own removal comes back: the subpanel re-arms it only
on a ``remove`` reply naming its row, so the reply to another row's
removal, sent meanwhile, does not.  The replies name the row, ``jobId``
for a cron job and ``name`` for a machine (the web app lists machines
in no subpanel any more; the command and its reply are as they were),
this daemon's own and those of a registered machine relayed here (or
made up here when the machine cannot be asked).

Real local daemon, real local connection; the "machine" of the relayed
replies is one that is not registered, so the relay makes up the reply;
no mocks, patches or test doubles.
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


class PanelRemoveNamesRowTest(IsolatedAsyncioTestCase):
    """``cronAction`` / ``machineAction`` replies name their ``jobId`` / ``name``."""

    async def asyncSetUp(self) -> None:
        # Each resource's cleanup is registered as it is acquired, so a
        # failed connection still stops the started server (LIFO) before
        # its files go: unittest skips the teardown of a failed setUp.
        tmpdir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmpdir, ignore_errors=True)
        self.addCleanup(mach.save_machines, [])
        mach.save_machines([])
        root = Path(tmpdir)
        certfile = root / "cert.pem"
        keyfile = root / "key.pem"
        _generate_self_signed_cert(certfile, keyfile)
        self.server = RemoteAccessServer(
            host="127.0.0.1", port=find_free_port(), certfile=str(certfile),
            keyfile=str(keyfile), url_file=root / "remote-url.json",
            local_endpoint_file=root / "sorcar-local.json",
        )
        await self.server.start_async()
        self.addAsyncCleanup(self.server.stop_async)
        self.reader, self.writer = await open_local_connection(self.server)
        self.addCleanup(self.writer.close)

    async def _ask(self, cmd: dict[str, Any], reply_type: str) -> dict[str, Any]:
        self.writer.write(json.dumps(cmd).encode("utf-8") + b"\n")
        await self.writer.drain()
        async with asyncio.timeout(20.0):  # one deadline for the whole exchange
            while True:
                line = await self.reader.readline()
                assert line, "local connection closed"
                msg: dict[str, Any] = json.loads(line.decode("utf-8"))
                if msg.get("type") == reply_type:
                    return msg

    async def test_a_refused_job_removal_names_its_job(self) -> None:
        reply = await self._ask(
            {"type": "cronAction", "action": "remove", "jobId": "no-such-job"}, "cronJobs",
        )
        self.assertEqual((reply["action"], reply["jobId"]), ("remove", "no-such-job"))
        self.assertTrue(reply["error"], "removing a job that does not exist is refused")

    async def test_a_refused_machine_removal_names_its_machine(self) -> None:
        reply = await self._ask(
            {"type": "machineAction", "action": "remove", "name": "ghost"}, "machines",
        )
        self.assertEqual((reply["action"], reply["name"]), ("remove", "ghost"))
        self.assertTrue(reply["error"], "removing a machine never registered is refused")
        polled = await self._ask({"type": "getMachines"}, "machines")
        self.assertEqual((polled["action"], polled["name"]), ("", ""))

    async def test_a_relayed_refusal_names_its_row(self) -> None:
        job = await self._ask({
            "type": "cronAction", "action": "remove", "jobId": "j1", "machine": "nowhere",
        }, "cronJobs")
        self.assertEqual(
            (job["machine"], job["action"], job["jobId"]), ("nowhere", "remove", "j1"),
        )
        self.assertIn("no machine named 'nowhere'", job["error"])
        machine = await self._ask({
            "type": "machineAction", "action": "remove", "name": "box", "machine": "nowhere",
        }, "machines")
        self.assertEqual(
            (machine["machine"], machine["action"], machine["name"]), ("nowhere", "remove", "box"),
        )
        self.assertIn("no machine named 'nowhere'", machine["error"])
        polled = await self._ask({"type": "getCronJobs", "machine": "nowhere"}, "cronJobs")
        self.assertNotIn("jobId", polled, "a poll names no row")
