# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of a daemon that tells the machines registered on it where its tunnel is.

One daemon in this process, which publishes in the test home's URL file,
and one remote daemon in a subprocess, which this machine adds.  A
tunnel URL published here (``RemoteAccessServer._publish_tunnel_url``,
what a tunnel that came up leads to) is announced on a background task
(``machines.announce``), and the remote machine registers it as this
machine's address.  It does not dial that address to register it, so
no tunnel has to run.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from kiss.agents.sorcar import machine_channel
from kiss.agents.sorcar import machines as mach
from kiss.server import web_server
from kiss.tests.remote_daemon import start_remote_daemon
from kiss.tests.server.pause import Pause, any_call
from kiss.tests.server.test_local_lan_urls import _LiveServerCase

ONE, TWO = "https://one.tunnel.example", "https://two.tunnel.example"
NO_ADDRESS = "https://["
"""A tunnel URL that names no host: the card of this machine cannot be made with it."""


class TestTunnelUrlAnnounced(_LiveServerCase):
    """The daemon of the test home, and a remote daemon that this machine added as ``box``."""

    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.addCleanup(mach.close_links)
        self.addCleanup(mach.save_machines, [])
        self.remote = await asyncio.to_thread(
            start_remote_daemon, Path(self.work_dir) / "remote-home", password="pw-remote",
        )
        self.addCleanup(self.remote.stop)
        await asyncio.to_thread(mach.add_and_introduce, "box", self.remote.url, "pw-remote")

    def _address_there(self) -> str:
        """Return the address that the remote daemon's registry holds for this machine."""
        own = machine_channel.encoded(mach.own_key().public)
        registry = json.loads((self.remote.home / mach.MACHINES_FILE).read_text(encoding="utf-8"))
        return next(str(entry["url"]) for entry in registry["machines"] if entry["key"] == own)

    async def test_each_tunnel_url_that_is_published_is_told_to_the_machine_added_here(
        self,
    ) -> None:
        """A URL published while another is announced is announced after it, by the same task."""
        await self.server._publish_tunnel_url(None)
        self.assertIsNone(self.server._announce_task)  # no tunnel: nothing to announce
        with self.assertLogs(web_server.logger, "INFO") as logged:
            # Held once the card that names ONE is made, before the machine is told it.
            with Pause(mach._tell_all.__code__, any_call) as telling:
                await self.server._publish_tunnel_url(ONE)
                self.assertTrue(await asyncio.to_thread(telling.paused.wait, 30))
                announcing = self.server._announce_task
                assert announcing is not None
                await self.server._publish_tunnel_url(TWO)
                self.assertIs(self.server._announce_task, announcing)
                telling.release()
                await announcing
        self.assertFalse(telling.expired, "the first announcement was held past its limit")
        self.assertEqual(self._address_there(), TWO)
        told = [line for line in logged.output if "Told the tunnel URL to the machines box" in line]
        self.assertEqual(len(told), 2, logged.output)

    async def test_a_tunnel_url_that_cannot_be_announced_is_logged(self) -> None:
        """The announcement fails, the publication does not: the machine keeps what it has."""
        before = self._address_there()
        with self.assertLogs(web_server.logger, "INFO") as logged:
            await self.server._publish_tunnel_url(NO_ADDRESS)
            announcing = self.server._announce_task
            assert announcing is not None
            await announcing
        self.assertTrue(
            any("were not told the tunnel URL: " in line for line in logged.output), logged.output,
        )
        self.assertEqual(self._address_there(), before)
