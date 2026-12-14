# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A ``MachineLink`` compresses what it carries (its channel deflates a text before sealing it).

A registered machine's CHATS page (``history``, 70-180 KB of JSON) and
every transcript relayed into a bound tab (``task_events``, up to a few
MB) cross the network between the two daemons; uncompressed, on a slow
link, that was most of the wait after a click on a remote machine's
row.  A link's messages are sealed, and sealed bytes do not shrink, so
the WebSocket's own permessage-deflate would gain nothing: each end's
channel deflates a text before it seals it
(``machine_channel.Channel``), on the shared request socket and on a
stream socket alike.

Real daemon (``RemoteAccessServer`` with TLS on a free port), real
link, dialled through a TCP relay that counts the bytes it passes on;
no mocks.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import socket
import socketserver
import tempfile
import threading
from pathlib import Path
from typing import cast
from unittest import TestCase

import kiss.agents.sorcar.machines as mach
import kiss.agents.sorcar.persistence as th
import kiss.core.user_config as vc
from kiss.agents.sorcar.local_endpoint import FrameJoiner
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.conftest import find_free_port
from kiss.tests.local_ws import _generate_self_signed_cert
from kiss.tests.persistence_helpers import close_db

# Bigger than one deflate block, than the transport's write limit and
# than a part of a big frame, so the reply is sent in several steps.
# Deflated it is about a twentieth of this (15 kB crossed the relay);
# a fifth is the bound: one part of the five left as it is breaks it.
_BIG_FILE_CHARS = 300_000


class _Relay(socketserver.ThreadingTCPServer):
    """A TCP relay to a local port that counts the bytes it passes on, each way."""

    daemon_threads = True

    def __init__(self, port: int) -> None:
        super().__init__(("127.0.0.1", 0), _RelayedConnection)
        self.port = port
        self.passed = {"to_daemon": 0, "to_link": 0}


class _RelayedConnection(socketserver.BaseRequestHandler):
    """One connection through a :class:`_Relay`: copied both ways until an end closes."""

    def handle(self) -> None:
        relay = cast(_Relay, self.server)
        with socket.create_connection(("127.0.0.1", relay.port)) as daemon:
            back = threading.Thread(
                target=_copy, args=(daemon, self.request, relay.passed, "to_link"), daemon=True,
            )
            back.start()
            _copy(self.request, daemon, relay.passed, "to_daemon")
            back.join()


def _copy(source: socket.socket, sink: socket.socket, passed: dict[str, int], way: str) -> None:
    """Copy *source* to *sink* until it ends, adding the bytes copied to ``passed[way]``."""
    try:
        while data := source.recv(65536):
            passed[way] += len(data)  # counted before the receiver can have it
            sink.sendall(data)
    except OSError:
        pass  # an end was closed under the copy
    try:
        sink.shutdown(socket.SHUT_WR)
    except OSError:
        pass  # already closed


class TestMachineLinkDeflate(TestCase):
    """One real daemon, one ``MachineLink`` to it through a relay that counts the bytes."""

    def setUp(self) -> None:
        self.tmpdir = Path(tempfile.mkdtemp(prefix="kiss-link-deflate-"))
        self._saved_persistence = (th._DB_PATH, th._KISS_DIR)
        kiss_dir = self.tmpdir / ".kiss"
        kiss_dir.mkdir()
        th._KISS_DIR = kiss_dir
        th._DB_PATH = kiss_dir / "history.db"
        self._saved_cfg = (vc.CONFIG_DIR, vc.CONFIG_PATH)
        vc.CONFIG_DIR = self.tmpdir / "config"
        vc.CONFIG_PATH = vc.CONFIG_DIR / "config.json"
        # A daemon takes a machine that proves its remote password.
        vc.save_config({"remote_password": "pw-box"})
        certfile, keyfile = self.tmpdir / "cert.pem", self.tmpdir / "key.pem"
        _generate_self_signed_cert(certfile, keyfile)
        self.port = find_free_port()
        self.server = RemoteAccessServer(
            host="127.0.0.1", port=self.port, certfile=str(certfile), keyfile=str(keyfile),
            url_file=self.tmpdir / "remote-url.json",
            local_endpoint_file=self.tmpdir / "sorcar-local.json",
            work_dir=str(self.tmpdir),
        )
        self.loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self._thread.start()
        asyncio.run_coroutine_threadsafe(self.server.start_async(), self.loop).result(60)
        self.relay = _Relay(self.port)
        threading.Thread(target=self.relay.serve_forever, daemon=True).start()
        mach.save_machines([])
        self.machine = mach.add_and_introduce(
            "box", f"https://127.0.0.1:{self.relay.server_address[1]}", "pw-box",
        ).machine
        self.link = mach.link_for(self.machine)
        # Line numbers keep the text from being one repeated byte.
        self.text = "".join(
            f"line {i}: the quick brown fox jumps over the lazy dog\n" for i in range(9000)
        )[:_BIG_FILE_CHARS]
        self.big = self.tmpdir / "big.txt"
        # Bytes, not ``write_text``: that would store CRLF line ends on
        # Windows, and ``openFile`` returns the file as it is on disk.
        self.big.write_bytes(self.text.encode("utf-8"))

    def tearDown(self) -> None:
        try:
            mach.save_machines([])
            self.relay.shutdown()
            self.relay.server_close()
            asyncio.run_coroutine_threadsafe(self.server.stop_async(), self.loop).result(60)
        finally:
            self.loop.call_soon_threadsafe(self.loop.stop)
            self._thread.join(timeout=30)
            self.loop.close()
            close_db()
            th._DB_PATH, th._KISS_DIR = self._saved_persistence
            vc.CONFIG_DIR, vc.CONFIG_PATH = self._saved_cfg
            shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_request_socket_carries_big_frames_deflated_both_ways(self) -> None:
        """A big reply arrives whole in a fraction of its bytes; so does a big command."""
        self.assertEqual(self.link.request({"type": "ping"}, "pong")["type"], "pong")
        passed = dict(self.relay.passed)  # the socket is open: its handshake is not counted
        reply = self.link.request(
            {"type": "openFile", "path": str(self.big), "tabId": "tab-1"}, "fileContent",
            timeout=30,
        )
        self.assertEqual(reply.get("content"), self.text)
        self.assertLess(self.relay.passed["to_link"] - passed["to_link"], len(self.text) // 5)
        # The daemon ignores what a ``ping`` carries besides its type.
        self.assertEqual(
            self.link.request({"type": "ping", "padding": self.text}, "pong")["type"], "pong",
        )
        self.assertLess(self.relay.passed["to_daemon"] - passed["to_daemon"], len(self.text) // 5)

    def test_stream_socket_carries_a_big_reply_deflated(self) -> None:
        """A tab's stream socket (``open_connection``) is compressed too."""
        stream = self.link.open_connection()
        self.addCleanup(stream.close)
        passed = self.relay.passed["to_link"]
        stream.send(json.dumps({"type": "openFile", "path": str(self.big), "tabId": "tab-1"}))
        joiner = FrameJoiner()
        reply: dict[str, object] = {}
        while reply.get("type") != "fileContent":
            raw = stream.recv(timeout=30, decode=True)
            whole = joiner.feed(json.loads(raw), raw)  # a big frame comes in parts
            reply = cast(dict[str, object], whole[0]) if whole is not None else {}
        self.assertEqual(reply.get("content"), self.text)
        self.assertLess(self.relay.passed["to_link"] - passed, len(self.text) // 5)
