# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A ``MachineLink`` compresses what it carries (its channel shrinks a text before sealing it).

A registered machine's CHATS page (``history``, 70-180 KB of JSON) and
every transcript relayed into a bound tab (``task_events``, up to a few
MB) cross the network between the two daemons; uncompressed, on a slow
link, that was most of the wait after a click on a remote machine's
row.  A link's messages are sealed, and sealed bytes do not shrink, so
the WebSocket's own permessage-deflate would gain nothing: each end's
channel deflates a text before it seals it
(``machine_channel.Channel``), on the shared request socket and on a
stream socket alike.  Two ends that both say that they open Zstandard
seal with that instead, which takes a sixth of the time; an end that
does not say so (an older version) is sent deflate, as before.

Real daemon (``RemoteAccessServer`` with TLS on a free port), real
link, dialled through a TCP relay that counts the bytes it passes on;
no mocks.  The older daemon is the stand-in of
``kiss.tests.link_stand_in``, whose ``auth_ok`` says nothing about
Zstandard.
"""

from __future__ import annotations

import json
import random
import socket
import unittest
import zlib
from typing import Any
from unittest import TestCase

import pytest

import kiss.agents.sorcar.machines as mach
import kiss.core.user_config as vc
from kiss.agents.sorcar.local_endpoint import send
from kiss.tests import link_stand_in
from kiss.tests.conftest import nproc_limit_lowered_to_one, thread_start_can_be_starved
from kiss.tests.remote_daemon import forget_machines
from kiss.tests.server.conftest import Relay, recv_frame, start_threaded_tls_daemon

OWNERS = {"user": "", "isOwner": True}
"""What a command carries over a machine's link when the owner of the machine that sends it asks.

The daemons of these tests are signed in nowhere, so their owner has no address.  A command
that names no user is nobody's: the daemon refuses it.
"""

# Bigger than one deflate block, than the transport's write limit and
# than a part of a big frame, so the reply is sent in several steps.
# Deflated it is about a twentieth of this (15 kB crossed the relay);
# a fifth is the bound: one part of the five left as it is breaks it.
_BIG_FILE_CHARS = 300_000


def _far_repeating_text() -> str:
    """Return a text of hex digits that repeats every 33,000 characters.

    Deflate looks 32 KiB back and never sees the repeat: it leaves the
    text at more than half its length (a hex digit carries four bits).
    Zstandard sees it, in a whole message and inside one part of a big
    frame, and leaves well under two fifths.  How many bytes cross the
    relay so tells which of the two an end sealed with.
    """
    block = random.Random(33).randbytes(16_500).hex()
    text = (block * 10)[:_BIG_FILE_CHARS]
    assert len(zlib.compress(text.encode())) > len(text) // 2
    return text


def _pong(command: dict[str, Any]) -> list[dict[str, Any]]:
    """Answer a ``ping`` of a link, and nothing else: the script of a stand-in daemon."""
    return [{"type": "pong"}] if command.get("type") == "ping" else []


@pytest.mark.skipif(not thread_start_can_be_starved(), reason="Thread.start cannot be starved")
def test_a_relay_whose_thread_cannot_start_cleans_up() -> None:
    """A relay's cleanup joins only the threads that started; a dial it cannot copy ends at once."""

    class Starved(TestCase):
        def test_relay(self) -> None:
            with nproc_limit_lowered_to_one(), pytest.raises(RuntimeError):
                Relay(self, 9)  # the accept loop cannot start: the port is never dialled

        def test_copy(self) -> None:
            target = socket.create_server(("127.0.0.1", 0))
            self.addCleanup(target.close)
            target.settimeout(10)
            relay = Relay(self, target.getsockname()[1])
            relay.opened.clear()
            door = ("127.0.0.1", relay.door.getsockname()[1])
            client = socket.create_connection(door, timeout=10)
            self.addCleanup(client.close)
            assert relay.arrived.wait(10)
            with nproc_limit_lowered_to_one():
                relay.opened.set()  # its copies cannot start: both peers are closed
                assert client.recv(1) == b""
            inside, _ = target.accept()
            inside.settimeout(10)
            self.addCleanup(inside.close)
            assert inside.recv(1) == b""
            again = socket.create_connection(door, timeout=10)
            self.addCleanup(again.close)
            target.accept()[0].close()  # the accept loop lived on: the next dial is relayed
            assert again.recv(1) == b""

    for name in ("test_relay", "test_copy"):
        result = unittest.TestResult()
        Starved(name).run(result)  # the run makes the relay's cleanups too
        assert result.wasSuccessful(), (name, result.errors + result.failures)


class TestMachineLinkDeflate(TestCase):
    """One real daemon, one ``MachineLink`` to it through a relay that counts the bytes.

    Only the bytes of the socket under test are counted (``Relay.passed``
    of its local address): the daemon's registry watcher may dial the
    relay too, to ping the machine just added.
    """

    def setUp(self) -> None:
        # Each cleanup is registered as its resource starts: unittest
        # skips ``tearDown`` when the set-up fails.
        server, _loop, self.tmpdir = start_threaded_tls_daemon(self, "kiss-link-deflate-")
        # A daemon takes a machine that proves its remote password.
        vc.save_config({"remote_password": "pw-box"})
        self.relay = Relay(self, server.port)
        forget_machines()
        self.addCleanup(forget_machines)
        self.addCleanup(mach.close_links)
        self.machine = mach.add_and_introduce(
            "box", f"https://127.0.0.1:{self.relay.door.getsockname()[1]}", "pw-box",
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

    def test_request_socket_carries_big_frames_deflated_both_ways(self) -> None:
        """A big reply arrives whole in a fraction of its bytes; so does a big command."""
        self.assertEqual(self.link.request({"type": "ping"}, "pong")["type"], "pong")
        assert self.link._ws is not None
        counts = self.relay.passed[self.link._ws.local_address[:2]]
        passed = dict(counts)  # the socket is open: its handshake is not counted
        reply = self.link.request(
            {"type": "openFile", "path": str(self.big), "tabId": "tab-1", **OWNERS}, "fileContent",
            timeout=30,
        )
        self.assertEqual(reply.get("content"), self.text)
        self.assertLess(counts["to_link"] - passed["to_link"], len(self.text) // 5)
        # The daemon ignores what a ``ping`` carries besides its type.
        self.assertEqual(
            self.link.request({"type": "ping", "padding": self.text}, "pong")["type"], "pong",
        )
        self.assertLess(counts["to_daemon"] - passed["to_daemon"], len(self.text) // 5)

    def test_stream_socket_carries_a_big_reply_deflated(self) -> None:
        """A tab's stream socket (``open_connection``) is compressed too."""
        stream = self.link.open_connection()
        self.addCleanup(stream.close)
        counts = self.relay.passed[stream.local_address[:2]]
        passed = counts["to_link"]
        send(stream, json.dumps(
            {"type": "openFile", "path": str(self.big), "tabId": "tab-1", **OWNERS},
        ))
        reply = json.loads(recv_frame(stream, "fileContent", 30.0))
        self.assertEqual(reply.get("content"), self.text)
        self.assertLess(counts["to_link"] - passed, len(self.text) // 5)

    def test_two_ends_that_open_zstandard_seal_with_it_both_ways(self) -> None:
        """A text that repeats further back than deflate looks crosses in under two fifths."""
        text = _far_repeating_text()
        self.big.write_bytes(text.encode("utf-8"))
        self.assertEqual(self.link.request({"type": "ping"}, "pong")["type"], "pong")
        assert self.link._ws is not None
        counts = self.relay.passed[self.link._ws.local_address[:2]]
        passed = dict(counts)
        reply = self.link.request(
            {"type": "openFile", "path": str(self.big), "tabId": "tab-1", **OWNERS}, "fileContent",
            timeout=30,
        )
        self.assertEqual(reply.get("content"), text)
        self.assertLess(counts["to_link"] - passed["to_link"], len(text) * 2 // 5)
        self.assertEqual(
            self.link.request({"type": "ping", "padding": text}, "pong")["type"], "pong",
        )
        self.assertLess(counts["to_daemon"] - passed["to_daemon"], len(text) * 2 // 5)

    def _sent_to_a_stand_in(self, name: str, auth_ok: dict[str, Any], text: str) -> int:
        """Return the bytes a link sends for a ``ping`` that carries *text*.

        The link is to a stand-in daemon that admits it with *auth_ok*,
        dialled through a relay of its own; *name* is the directory of
        the stand-in's certificate.  The test's cleanups close the link,
        then stop the relay, then shut the stand-in down.
        """
        tmp = self.tmpdir / name
        tmp.mkdir()
        server, machine, ca_file = link_stand_in.stand_in(tmp, _pong, auth_ok=auth_ok)
        self.addCleanup(server.shutdown)
        relay = Relay(self, server.socket.getsockname()[1])
        behind = mach.Machine(
            name, f"https://127.0.0.1:{relay.door.getsockname()[1]}", key=machine.key,
        )
        link = mach.MachineLink(behind, cert_file=ca_file)
        self.addCleanup(link.close)
        self.assertEqual(link.request({"type": "ping"}, "pong")["type"], "pong")
        assert link._ws is not None
        counts = relay.passed[link._ws.local_address[:2]]
        passed = counts["to_daemon"]
        self.assertEqual(
            link.request({"type": "ping", "padding": text}, "pong")["type"], "pong",
        )
        return counts["to_daemon"] - passed

    def test_a_daemon_is_sent_zstandard_only_when_its_auth_ok_says_that_it_opens_it(self) -> None:
        """An older daemon says nothing and is sent deflate; one that says so, Zstandard."""
        text = _far_repeating_text()
        older = self._sent_to_a_stand_in("older", link_stand_in.AUTH_OK, text)
        current = self._sent_to_a_stand_in(
            "current", {**link_stand_in.AUTH_OK, "zstd": True}, text,
        )
        self.assertGreater(older, len(text) // 2)
        self.assertLess(current, len(text) * 2 // 5)
