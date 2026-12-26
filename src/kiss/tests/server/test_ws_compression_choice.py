# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E test: who gets compressed WebSocket frames from the daemon.

A page on this machine (a direct loopback peer whose request names
this machine) is answered without ``permessage-deflate``: its frames
never touch a wire, and deflating them was most of what the event
loop spent on a flood of events.  Everybody whose frames a network
carries keeps the compression they offer: a visitor a tunnel relays
(a loopback peer too, with a forwarded client address) and a page of
another site in a browser here.  For them the daemon looks back the
32 KiB deflate allows, not the 4 KiB it used to: what a chat repeats
lies further back than that.  A client that offers none (the local
client, a machine link) is served as before.  The page on this
machine is also the one whose big frames are not held for room
(``WebPrinter.add_client(near=True)``): no link to it is slow.
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import shutil
import tempfile
from pathlib import Path
from unittest import IsolatedAsyncioTestCase

from websockets.asyncio.client import connect

import kiss.core.user_config as vc
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.local_ws import _generate_self_signed_cert
from kiss.tests.server.conftest import (
    Relay,
    find_free_port,
    redirect_persistence,
    restore_persistence,
)

_PASSWORD = "Correct-Horse-Battery-1"


class TestCompressionChoice(IsolatedAsyncioTestCase):
    """The daemon's answer to a ``permessage-deflate`` offer depends on where the peer is."""

    async def asyncSetUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp(prefix="kiss-ws-compression-")
        self.saved = redirect_persistence(self.tmpdir)
        self._orig_cfg_dir = vc.CONFIG_DIR
        self._orig_cfg_path = vc.CONFIG_PATH
        vc.CONFIG_DIR = Path(self.tmpdir) / "config"
        vc.CONFIG_PATH = vc.CONFIG_DIR / "config.json"
        self._orig_home = os.environ.get("HOME")
        os.environ["HOME"] = self.tmpdir
        certfile = Path(self.tmpdir) / "cert.pem"
        keyfile = Path(self.tmpdir) / "key.pem"
        _generate_self_signed_cert(certfile, keyfile)
        self.port = find_free_port()
        self.server = RemoteAccessServer(
            host="127.0.0.1",
            port=self.port,
            certfile=str(certfile),
            keyfile=str(keyfile),
            url_file=Path(self.tmpdir) / "remote-url.json",
            local_endpoint_file=Path(self.tmpdir) / "sorcar-local.json",
        )
        await self.server.start_async()

    async def asyncTearDown(self) -> None:
        await self.server.stop_async()
        restore_persistence(self.saved)
        vc.CONFIG_DIR = self._orig_cfg_dir
        vc.CONFIG_PATH = self._orig_cfg_path
        if self._orig_home is None:
            del os.environ["HOME"]
        else:
            os.environ["HOME"] = self._orig_home
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    async def _served(
        self, headers: dict[str, str], offer: bool = True, admitted: bool = True,
        token: str = "",
    ) -> list[str]:
        """Connect with *headers*; the extensions the handshake agreed on.

        A peer that is *admitted* without a password also logs in (as
        a local client with the daemon's *token*), so that a frame
        travels each way over what was agreed; only a page is then
        registered as one of this machine's.
        """
        printer = self.server._printer
        async with connect(
            f"ws://127.0.0.1:{self.port}/ws", additional_headers=headers,
            compression="deflate" if offer else None,
        ) as ws:
            if admitted:
                await ws.send(json.dumps({"type": "auth", "password": "", "token": token}))
                answer = json.loads(await asyncio.wait_for(ws.recv(), 5))
                self.assertEqual(answer["type"], "auth_ok")
                self.assertEqual(len(printer._near_clients), 0 if token else 1)
            return [extension.name for extension in ws.protocol.extensions]

    async def test_a_page_on_this_machine_is_served_uncompressed(self) -> None:
        """The page's offer is declined, and the connection works as any other."""
        page = {"Origin": f"http://127.0.0.1:{self.port}"}
        self.assertEqual(await self._served(page), [])
        self.assertEqual(await self._served({}), [], "a program that names no origin")

    async def test_a_peer_a_network_carries_keeps_its_compression(self) -> None:
        """A tunnelled visitor and another site's page are loopback peers that are not local."""
        for headers in ({"X-Forwarded-For": "203.0.113.9"}, {"Origin": "https://other.example"}):
            extensions = await self._served(headers, admitted=False)
            self.assertEqual(extensions, ["permessage-deflate"], headers)

    async def test_a_visitor_s_frames_are_deflated_over_the_32_kib_deflate_allows(self) -> None:
        """What a frame repeats 20,000 characters on costs a visitor next to nothing.

        The visitor comes through a tunnel (a relay that counts the
        bytes, and a forwarded address) and logs in with the remote
        password.  Its command is of an unknown type, two copies of
        20,000 characters that do not shrink below half, and the
        daemon's answer quotes it whole: the second copy is free only
        for a daemon that looks back that far.  The visitor is asked
        to look back 4 KiB in its own frames, as before.
        """
        vc.save_config({"remote_password": _PASSWORD})
        relay = Relay(self, self.port)
        block = random.Random(20).randbytes(10_000).hex()
        text = block + block
        async with connect(
            f"ws://127.0.0.1:{relay.door.getsockname()[1]}/ws",
            additional_headers={"X-Forwarded-For": "203.0.113.9"},
        ) as ws:
            (deflate,) = ws.protocol.extensions
            self.assertEqual(vars(deflate)["remote_max_window_bits"], 15)
            self.assertEqual(vars(deflate)["local_max_window_bits"], 12)
            await ws.send(json.dumps({"type": "auth", "password": _PASSWORD}))
            self.assertEqual(json.loads(await asyncio.wait_for(ws.recv(), 5))["type"], "auth_ok")
            passed = relay.passed[ws.local_address]  # what the relay carried of this connection
            before = passed["to_link"]
            await ws.send(json.dumps({"type": text, "password": _PASSWORD}))
            answer: dict[str, str] = {}
            while answer.get("type") != "error":  # frames the daemon sends unasked are skipped
                answer = json.loads(await asyncio.wait_for(ws.recv(), 5))
            self.assertEqual(answer["text"], f"Unknown command: {text}")
            self.assertGreater(passed["to_link"] - before, len(text) // 4)
            self.assertLess(passed["to_link"] - before, len(text) * 2 // 5)

    async def test_a_client_that_offers_no_compression_is_served_as_before(self) -> None:
        """The local client and a machine link offer none: there is nothing to decline."""
        self.assertEqual(await self._served({}, offer=False), [])
        local = await self._served({}, offer=False, token=self.server.local_token)
        self.assertEqual(local, [])
        self.assertEqual(self.server._printer._near_clients, set(), "a page that left stayed")
