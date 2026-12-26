# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A sidebar panel's reply overtakes the transcripts queued ahead of it.

The CHATS rows a page opens on are a ``history`` reply of a few
kilobytes, yet a page over a slow link waited for them behind what the
``ready`` had queued first (replayed transcripts of several megabytes),
because a connection's frames went out strictly in queue order
(``WebPrinter._locked_send`` under its ``FifoSendLock``).  Now a reply
of one of :data:`~kiss.server.web_server.URGENT_REPLY_TYPES` takes the
lock ahead of the queue, and a big frame under way lets it through
between two of its parts; the parts of two big frames still never
interleave (the joiners drop a frame's gathered parts at another
frame's part): an urgent reply bigger than a part takes the ordinary
lane, in parts (A21-2, audit 2026-11-07: sent whole and ahead, a page
of fifty long rows gave a slow browser no complete frame for the
minutes it took, and its stale check dropped the connection), and a
frame that is not urgent still waits its turn.

A reply may name the user it is meant for (``connUser``).  It is asked
about when its turn comes, a later part of it too: nothing of it is
written to a connection that is another user's by then, as the
connection of the owner is once the machine is signed in as somebody
else.

Real ``websockets`` server and a throttled synchronous client on
loopback (the harness of ``test_send_parts_slow_reader``), no mocks.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import itertools
import json
import os
import shutil
import socket
import ssl
import tempfile
import threading
import time
import unittest
from collections.abc import Sequence
from concurrent.futures import Future as ConcurrentFuture
from pathlib import Path
from typing import cast

import pytest
from websockets.sync.client import connect as sync_connect

from kiss.agents.sorcar.local_endpoint import PART_CHARS, FrameJoiner, frame_parts
from kiss.server.web_server import (
    _PART_ROOM_BYTES,
    URGENT_REPLY_TYPES,
    FifoSendLock,
    RemoteAccessServer,
    _unsent_bytes,
)
from kiss.tests.conftest import posix_only
from kiss.tests.local_ws import _generate_self_signed_cert
from kiss.tests.server.conftest import no_verify_ssl, sign_in
from kiss.tests.server.test_send_parts_slow_reader import (
    _FRAME_CHARS,
    _READ_RATE,
    _SEND_TIMEOUT,
    _incompressible_frame,
    _SlowReaderCase,
    _small_buffers,
    _ThrottledSocket,
)

OWNER, OTHER, GUEST = "owner@example.com", "other@example.com", "guest@example.org"
"""Who the machine is signed in as, who it is signed in as later, and a user it lets in."""


_TRANSFER_S = 120.0
"""How long a reader's whole transfer, its connect included, may take."""

_HOLD_S = 60.0
"""How long a held reader waits for its gate; a sender to it waits longer (``2 * _HOLD_S``)."""


class _WireReader:
    """A throttled synchronous client on a thread of its own, for an ``async with``.

    The first *frames* joined frames go in :attr:`received`; every wire
    message's landing time, kind (``part`` or the frame's type) and
    ``seq`` (a part's number, else ``None``) goes in :attr:`wire`.
    :attr:`done` is set once the frames are in.  With *hold_after*, the
    client stops reading after that many wire messages until
    :attr:`gate` is set: the sender is then held by the peer, however
    fast the transfer would otherwise have been.  Leaving the block
    releases the connection and waits for the thread, and every wait
    fails at once when the client has failed, and once the transfer
    has taken :data:`_TRANSFER_S`.
    """

    def __init__(self, port: int, frames: int, hold_after: int = 0) -> None:
        self.received: list[str] = []
        self.wire: list[tuple[float, str, object]] = []
        self.done = threading.Event()
        self.gate = threading.Event()
        self._release = threading.Event()
        self._port, self._frames, self._hold_after = port, frames, hold_after
        self._deadline = time.monotonic() + _TRANSFER_S
        self._sock = _small_buffers(_ThrottledSocket(socket.AF_INET, socket.SOCK_STREAM))
        self._task = asyncio.ensure_future(asyncio.to_thread(self._read))

    async def __aenter__(self) -> _WireReader:
        return self

    async def __aexit__(self, exc_type: type[BaseException] | None, *_rest: object) -> None:
        self.gate.set()
        self._release.set()
        if exc_type is None:
            await asyncio.wait_for(self._task, 60)
            return
        # The test failed: a client still waiting for frames ends now, its own
        # error left behind the test's.
        with contextlib.suppress(OSError):
            self._sock.shutdown(socket.SHUT_RDWR)
        await asyncio.wait([self._task], timeout=60)

    def _read(self) -> None:
        """Read the frames; hold the connection until the block is left."""
        sock = self._sock
        sock.settimeout(5.0)  # a connect that cannot outlast the test's waits
        sock.connect(("127.0.0.1", self._port))
        sock.settimeout(None)  # the client sets its own timeouts
        joiner = FrameJoiner()
        # A held client must not read on into its message queue either.
        with sock, sync_connect(
            f"ws://127.0.0.1:{self._port}/", sock=sock, compression="deflate",
            max_size=None, max_queue=1 if self._hold_after else 16,
        ) as client:
            while len(self.received) < self._frames:
                message = client.recv(timeout=60)
                assert isinstance(message, str)
                decoded = json.loads(message)
                self.wire.append(
                    (time.monotonic(), str(decoded.get("type")), decoded.get("seq")),
                )
                if len(self.wire) == self._hold_after and not self.gate.wait(_HOLD_S):
                    raise AssertionError(f"the held reader was not let go within {_HOLD_S} s")
                whole = joiner.feed(decoded, message)
                if whole is not None:
                    self.received.append(whole[1])
            self.done.set()
            self._release.wait(60)

    def running(self) -> bool:
        """Return whether the frames are still on their way; raise what stopped the client."""
        if self.done.is_set():
            return False
        if self._task.done():
            self._task.result()
            raise AssertionError("the reader ended before its frames were in")
        if time.monotonic() > self._deadline:
            raise AssertionError(f"the transfer took over {_TRANSFER_S} s")
        return True

    async def wire_has(self, count: int) -> None:
        """Wait until *count* wire messages have landed."""
        while len(self.wire) < count:
            if not self.running():
                raise AssertionError(f"the frames were in after {len(self.wire)} messages")
            await asyncio.sleep(0.005)

    async def finished(self) -> None:
        """Wait until the frames are in."""
        while self.running():
            await asyncio.sleep(0.005)


class TestUrgentReplyLane(_SlowReaderCase):
    """A ``history`` reply reaches a slow reader while a transcript is still in transit."""

    compression = "deflate"

    async def test_history_reply_lands_between_the_parts_of_a_transcript(self) -> None:
        big_one = _incompressible_frame(_FRAME_CHARS)
        big_two = _incompressible_frame(_FRAME_CHARS // 4)
        after = json.dumps({"type": "after"})
        async with _WireReader(self.port, 4) as reader:
            received, wire = reader.received, reader.wire
            endpoint = await asyncio.wait_for(self.registered.get(), 5)
            self.printer.bind_conn("page", endpoint)
            started = time.monotonic()
            self.printer._send_to_local_clients(big_one)
            self.printer._send_to_local_clients(big_two)
            # The first part is on its way: now the page's rows are ready.
            await reader.wire_has(2)
            self.printer.broadcast({"type": "history", "connId": "page", "sessions": []})
            self.printer._send_to_local_clients(after)
            history_sent = time.monotonic()
            await reader.finished()
            ended = time.monotonic()
            kinds = [json.loads(m)["type"] for m in received]
            self.assertEqual(kinds, ["history", "task_events", "task_events", "after"])
            self.assertEqual(received[1:], [big_one, big_two, after])
            self.assertNotIn("connId", json.loads(received[0]))
            # On the wire: parts, the reply, the rest of the parts (the
            # first transcript's and then the second's, never mixed),
            # the plain frame last.
            wire_kinds = [kind for _at, kind, _seq in wire]
            history_at = wire_kinds.index("history")
            self.assertGreater(history_at, 0)
            self.assertLess(
                history_at, len(frame_parts(big_one)),
                "the reply must not wait for the whole first transcript",
            )
            self.assertEqual(
                wire_kinds,
                ["part"] * history_at + ["history"]
                + ["part"] * (len(frame_parts(big_one)) + len(frame_parts(big_two)) - history_at)
                + ["after"],
            )
            self.assertLess(
                wire[history_at][0] - history_sent, (ended - started) / 2,
                "the reply must land in a fraction of the transfer",
            )
            self.assertIn(endpoint, self.printer._local_clients)

    async def test_a_plain_small_frame_still_waits_its_turn(self) -> None:
        """Only the urgent types overtake: another small reply queues behind the transcript."""
        self.assertNotIn("models", URGENT_REPLY_TYPES)
        big = _incompressible_frame(_FRAME_CHARS // 2)
        async with _WireReader(self.port, 2) as reader:
            received, wire = reader.received, reader.wire
            endpoint = await asyncio.wait_for(self.registered.get(), 5)
            self.printer.bind_conn("page", endpoint)
            self.printer._send_to_local_clients(big)
            await reader.wire_has(2)
            self.printer.broadcast({"type": "models", "connId": "page", "models": []})
            await reader.finished()
            self.assertEqual(received[0], big)
            self.assertEqual(json.loads(received[1])["type"], "models")
            self.assertEqual(
                [kind for _at, kind, _seq in wire],
                ["part"] * len(frame_parts(big)) + ["models"],
            )

    async def test_an_urgent_reply_bigger_than_a_part_takes_the_ordinary_lane(self) -> None:
        """A ``history`` page bigger than a part (50 long rows run past 64 KB) goes
        out in parts behind the transcript, every part a complete frame the slow
        reader sees land (whole and ahead, it was one frame of minutes of silence
        to the browser's stale check); a small ``machines`` reply right behind it
        still overtakes both, and no two frames' parts interleave."""
        big = _incompressible_frame(_FRAME_CHARS // 2)
        rows = base64.b64encode(os.urandom(3 * PART_CHARS * 3 // 4)).decode()
        async with _WireReader(self.port, 3) as reader:
            received, wire = reader.received, reader.wire
            endpoint = await asyncio.wait_for(self.registered.get(), 5)
            self.printer.bind_conn("page", endpoint)
            self.printer._send_to_local_clients(big)
            await reader.wire_has(2)
            self.printer.broadcast(
                {"type": "history", "connId": "page", "sessions": [{"title": rows}]},
            )
            self.printer.broadcast({"type": "machines", "connId": "page", "machines": []})
            await reader.finished()
            decoded = [json.loads(m) for m in received]
            self.assertEqual([d["type"] for d in decoded], ["machines", "task_events", "history"])
            self.assertEqual(received[1], big)
            self.assertEqual(decoded[2]["sessions"], [{"title": rows}])
            # On the wire: the transcript's first parts, the small reply
            # as one frame, the transcript's remaining parts, then the
            # page's own parts, each a complete frame.
            page_parts = len(frame_parts(received[2]))
            self.assertGreater(page_parts, 1, "a page past one part")
            kinds = [kind for _at, kind, _seq in wire]
            machines_at = kinds.index("machines")
            self.assertGreater(machines_at, 0)
            self.assertEqual(
                [seq for _at, _kind, seq in wire],
                list(range(machines_at)) + [None]
                + list(range(machines_at, len(frame_parts(big)))) + list(range(page_parts)),
            )

    async def test_a_panel_reply_sent_direct_overtakes_the_transcript(self) -> None:
        """A ``machines`` reply written by ``RemoteAccessServer._reply_direct`` (the
        path of a ``getMachines`` answer, not ``broadcast``) lands between the parts too."""
        home = tempfile.mkdtemp(prefix="kiss-reply-direct-")
        self.addCleanup(shutil.rmtree, home, ignore_errors=True)
        server = RemoteAccessServer(
            local_endpoint_file=Path(home) / "sorcar-local.json", work_dir=home,
        )
        # The reader registers with the server's own printer.
        self.printer = server._printer
        self.printer._loop = asyncio.get_running_loop()
        self.printer._send_timeout = _SEND_TIMEOUT
        big = _incompressible_frame(_FRAME_CHARS // 2)
        async with _WireReader(self.port, 2) as reader:
            received, wire = reader.received, reader.wire
            endpoint = await asyncio.wait_for(self.registered.get(), 5)
            self.printer._send_to_local_clients(big)
            await reader.wire_has(2)
            await server._reply_direct(
                endpoint, {"type": "machines", "machines": [], "checkedAt": 0}, "getMachines",
            )
            await reader.finished()
            self.assertEqual(
                [json.loads(m)["type"] for m in received], ["machines", "task_events"],
            )
            self.assertEqual(received[1], big)
            kinds = [kind for _at, kind, _seq in wire]
            machines_at = kinds.index("machines")
            self.assertGreater(machines_at, 0)
            self.assertLess(machines_at, len(frame_parts(big)))


class TestReplyThatNamesItsUser(_SlowReaderCase):
    """A reply for one connection that names the user it is meant for (``connUser``).

    The peer is a remote browser.  It is the guest's whose session admitted it, else the
    owner's: whoever the machine is signed in as when the turn of the reply comes.
    """

    compression = "deflate"
    local = False

    @pytest.fixture(autouse=True)
    def _home(self, kiss_home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """A KISS home of the test's own, signed in to the tunnel server as :data:`OWNER`."""
        for name in ("KISS_RELAY_URL", "KISS_RELAY_NAME"):
            monkeypatch.delenv(name, raising=False)
        self.home = kiss_home
        sign_in(kiss_home, email=OWNER)

    async def test_it_is_not_written_once_the_machine_is_signed_in_as_somebody_else(self) -> None:
        """The machine changes hands while a reply for its owner is under way and another
        waits behind it: the peer gets no further part of the first and nothing of the second."""
        big = _incompressible_frame(_FRAME_CHARS)
        # ``first`` and two parts of the big reply are there, and the peer takes no more
        # until the machine is somebody else's: the printer must not give up on it first.
        self.printer._send_timeout = 2 * _HOLD_S
        async with _WireReader(self.port, 2, hold_after=3) as reader:
            received, wire = reader.received, reader.wire
            endpoint = await asyncio.wait_for(self.registered.get(), 5)
            self.printer.bind_conn("page", endpoint)
            for event in ({"type": "first"}, json.loads(big), {"type": "keys"}):
                self.printer.broadcast({**event, "connId": "page", "connUser": OWNER})
            self.printer.broadcast({"type": "after", "connId": "page"})
            await reader.wire_has(3)
            sign_in(self.home, email=OTHER)
            unsent = [_unsent_bytes(endpoint.transport)]
            reader.gate.set()
            while reader.running():
                await asyncio.sleep(0.002)
                unsent.append(_unsent_bytes(endpoint.transport))
            # Nothing of the reply was written from then on, not even the part that was
            # waiting for the peer to take the earlier ones: what the peer had not taken
            # only shrank, but for the small frame that names nobody.
            self.assertLess(
                max((b - a for a, b in itertools.pairwise(unsent)), default=0), PART_CHARS // 4,
            )
            # What named the owner reached the peer while it was the owner's, unstamped;
            # what names nobody reaches it as before.
            self.assertEqual([json.loads(m)["type"] for m in received], ["first", "after"])
            self.assertEqual([sorted(json.loads(m)) for m in received], [["ts", "type"]] * 2)
            kinds = [kind for _at, kind, _seq in wire]
            self.assertEqual(kinds, ["first"] + ["part"] * (len(kinds) - 2) + ["after"])
            self.assertLess(len(kinds) - 2, len(frame_parts(big)))

    async def test_a_guests_connection_is_the_guests_whoever_owns_the_machine(self) -> None:
        """What names the guest reaches the peer; what names the owner or anybody else does not."""
        client, endpoint = await self._connect_paused()
        # A session of the guest's admitted the peer.
        self.printer.add_client(endpoint, parts=True, user=GUEST)
        self.printer.bind_conn("page", endpoint)
        for user in (GUEST, OWNER, OTHER, GUEST, ""):
            reply = {"type": "reply", "for": user, "connId": "page", "connUser": user}
            self.printer.broadcast(reply)
        got: list[str] = []
        while "" not in got:
            got.append(json.loads(await asyncio.wait_for(client.recv(), 5))["for"])
        self.assertEqual(got, [GUEST, GUEST, ""])

    async def _asks_connect_as_nobody(self, signed_in_meanwhile: bool) -> list[dict[str, object]]:
        """Have the page of a machine that is signed in nowhere ask KISS Connect for a sync.

        A real daemon answers the ``connectSync`` (a machine that is signed in nowhere has
        nothing to sync with, and is told so) while a big frame holds the page's queue.
        With *signed_in_meanwhile* the machine is signed in before the answer's turn comes.

        The big frame holds the queue as a replayed transcript does: its place is reserved
        before the daemon is asked, and the frame is supplied once the answer waits behind
        it.  A frame that is under way would be through within a second, and on a busy
        machine the helper process of KISS Connect takes longer than that to answer: the
        answer would find the queue empty and be written before the machine is signed in.

        Returns:
            The frames the peer got, decoded.
        """
        (self.home / "relay" / "credentials.json").unlink()
        server = RemoteAccessServer(
            local_endpoint_file=self.home / "sorcar-local.json", work_dir=str(self.home),
        )
        # The reader registers with the server's own printer, which keeps the daemon's time
        # for a peer that reads nothing.
        self.printer = server._printer
        self.printer._loop = asyncio.get_running_loop()
        frames = 2 if signed_in_meanwhile else 3
        big: ConcurrentFuture[str] = ConcurrentFuture()
        async with _WireReader(self.port, frames) as reader:
            endpoint = await asyncio.wait_for(self.registered.get(), 5)
            self.printer.bind_conn("page", endpoint)
            self.printer._reserve_replay_send(big, "page", "")  # holds the queue from here on
            try:
                await server._run_cmd({"type": "connectSync", "connId": "page"})
                # The job is retired once its thread has handed the answer to the printer.
                deadline = time.monotonic() + 60
                while self._connect_job_open(server):
                    self.assertLess(time.monotonic(), deadline, "KISS Connect never answered")
                    await asyncio.sleep(0.01)
                if signed_in_meanwhile:
                    sign_in(self.home, email=OTHER)
                self.printer.broadcast({"type": "after", "connId": "page"})
                big.set_result(_incompressible_frame(_FRAME_CHARS // 2))
            finally:
                big.cancel()  # after a step that failed: no frame comes, the queue is let go
            await reader.finished()
            return [json.loads(m) for m in reader.received]

    @staticmethod
    def _connect_job_open(server: RemoteAccessServer) -> bool:
        """Return whether a KISS Connect job of *server*'s (this test's own) is at work."""
        agent = server._agent_server
        with agent._state_lock:
            return bool(agent._connect_jobs)

    async def test_an_answer_for_nobody_reaches_the_page_of_a_machine_signed_in_nowhere(
        self,
    ) -> None:
        """The owner of a machine that is signed in nowhere has no address: KISS Connect's
        answer to that owner's page is written when its turn comes, and names no user."""
        got = await self._asks_connect_as_nobody(signed_in_meanwhile=False)
        self.assertEqual([m["type"] for m in got], ["task_events", "connectSynced", "after"])
        self.assertTrue(got[1]["error"])
        self.assertNotIn("connUser", got[1])

    async def test_an_answer_for_nobody_is_not_written_once_the_machine_is_signed_in(self) -> None:
        """The answer waits behind a big frame, and the machine is signed in meanwhile: the
        page is that owner's by the answer's turn, and gets nothing of what was for nobody."""
        got = await self._asks_connect_as_nobody(signed_in_meanwhile=True)
        self.assertEqual([m["type"] for m in got], ["task_events", "after"])


class TestSenderKeepsPaceWithThePeer(_SlowReaderCase):
    """The parts of a big frame never run far ahead of what a slow remote peer has taken.

    With the kernel's own buffer sizing (no :func:`_small_buffers`): it
    grows the send queue for a peer that reads slowly, which is what
    put hundreds of KB between an urgent reply and the wire.  A peer
    on this machine (a ``daemon_client`` run, a page opened at the
    loopback address) is not held back.
    """

    compression = "deflate"
    small_buffers = False
    local = False

    async def _unsent_while_sending(self, big: str, user: str = "") -> tuple[list[int], float]:
        """Send *big* to a throttled reader; return the sender's unsent bytes seen and the time.

        With *user*, the reader is that guest's and *big* a reply to it that names the guest.
        """
        async with _WireReader(self.port, 1) as reader:
            endpoint = await asyncio.wait_for(self.registered.get(), 5)
            started = time.monotonic()
            if user:
                self.printer.add_client(endpoint, parts=True, user=user)
                self.printer.bind_conn("page", endpoint)
                self.printer._send_to_conn("page", big, user=user)
            else:
                self.printer._send_to_ws_clients(big)
            unsent: list[int] = []
            while reader.running():
                unsent.append(_unsent_bytes(endpoint.transport))
                await asyncio.sleep(0.005)
            ended = time.monotonic()
            self.assertEqual(reader.received, [big])
            self.assertEqual(len(reader.wire), len(frame_parts(big)))
            return unsent, ended - started

    async def test_a_later_part_waits_for_the_peer_to_take_the_earlier_ones(self) -> None:
        big = _incompressible_frame(_FRAME_CHARS)
        unsent, took = await self._unsent_while_sending(big)
        # Between two looks the peer has at most the part under way on
        # top of the room left for it; a sender that wrote the parts
        # as fast as the transport took them ran several hundred KB
        # ahead here.
        self.assertLessEqual(
            max(unsent), _PART_ROOM_BYTES + 2 * PART_CHARS,
            f"the sender ran {max(unsent)} bytes ahead of the peer",
        )
        # Pacing costs the transfer next to nothing: the peer's reading
        # rate sets its time.
        self.assertLess(took, 3 * len(big) / _READ_RATE + 1)

    # Running ahead shows in the kernel's send queue, which
    # ``_unsent_bytes`` reads on Linux and macOS only: the loop's write
    # buffer, all it has on Windows, holds about one part whether the
    # sender is paced or not (``websockets`` drains each part before
    # the next is written), so there the sibling's ceiling is never
    # exceeded and a sender that was held back would look the same.
    @posix_only("_unsent_bytes counts the kernel's send queue on Linux and macOS only")
    async def test_a_loopback_peer_is_not_held_back(self) -> None:
        """A ``daemon_client`` peer gets the parts as fast as the transport takes them."""
        self.local = True
        big = _incompressible_frame(_FRAME_CHARS)
        unsent, _took = await self._unsent_while_sending(big)
        self.assertGreater(
            max(unsent), _PART_ROOM_BYTES + 2 * PART_CHARS,
            "the sender was paced for a loopback peer",
        )

    @posix_only("_unsent_bytes counts the kernel's send queue on Linux and macOS only")
    async def test_a_page_on_this_machine_is_not_held_back(self) -> None:
        """Nor is a page opened at the loopback address: a part alone is more than the room."""
        self.near = True
        big = _incompressible_frame(_FRAME_CHARS)
        unsent, _took = await self._unsent_while_sending(big)
        self.assertGreater(
            max(unsent), _PART_ROOM_BYTES + 2 * PART_CHARS,
            "the sender was paced for a page on this machine",
        )

    async def test_a_reply_that_names_its_user_waits_for_the_peer_as_well(self) -> None:
        """A download or a long history of the chat is such a reply: megabytes for one page."""
        big = _incompressible_frame(_FRAME_CHARS)
        unsent, _took = await self._unsent_while_sending(big, user=GUEST)
        self.assertLessEqual(
            max(unsent), _PART_ROOM_BYTES + 2 * PART_CHARS,
            f"the sender of a reply that names its user ran {max(unsent)} bytes ahead",
        )


class TestUnsentBytesUnderTls(unittest.IsolatedAsyncioTestCase):
    """Under TLS the encrypted bytes the raw transport still holds are unsent too."""

    async def _accept(self, _reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self.accepted.put_nowait(writer)

    @posix_only("_unsent_bytes counts the kernel's send queue on Linux and macOS only")
    async def test_the_count_holds_the_backlog_and_shrinks_as_the_peer_reads(self) -> None:
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        _generate_self_signed_cert(tmp / "cert.pem", tmp / "key.pem")
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(tmp / "cert.pem", tmp / "key.pem")
        self.accepted: asyncio.Queue[asyncio.StreamWriter] = asyncio.Queue()
        server = await asyncio.start_server(self._accept, "127.0.0.1", 0, ssl=context)
        self.addAsyncCleanup(server.wait_closed)
        self.addCleanup(server.close)
        port = server.sockets[0].getsockname()[1]
        reader, client = await asyncio.open_connection("127.0.0.1", port, ssl=no_verify_ssl())
        self.addCleanup(client.transport.abort)
        # The writer stays referenced: one that is collected closes its transport.
        writer = await asyncio.wait_for(self.accepted.get(), 10)
        transport = writer.transport
        self.addCleanup(transport.abort)
        # A peer that reads nothing, and a small kernel send buffer: all
        # but a sliver of what is written waits in the raw transport.
        # (A stream writer's transport reads too; its annotation is write-only.)
        receiving = cast(asyncio.Transport, client.transport)
        receiving.pause_reading()
        transport.get_extra_info("socket").setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 8192)
        size = 4 * 1024 * 1024
        self.assertFalse(transport.is_closing())
        transport.write(b"x" * size)
        backlog = _unsent_bytes(transport)
        self.assertGreater(backlog, size // 2, "the raw transport's share is not counted")
        receiving.resume_reading()
        await asyncio.wait_for(reader.readexactly(size // 4), 30)
        self.assertLess(
            _unsent_bytes(transport), backlog - size // 8, "the peer's reading did not show",
        )


class TestFifoSendLockAhead(unittest.IsolatedAsyncioTestCase):
    """The lock's ``ahead`` lane: served first, in order, counted; FIFO for the rest."""

    async def _all_done(self, tasks: Sequence[asyncio.Future[None]]) -> None:
        """Wait for *tasks* (and those they add meanwhile) for ten seconds; raise their failure.

        A waiter that a lost wake-up left parked is cancelled and drained,
        and the test fails.
        """
        try:
            async with asyncio.timeout(10):
                while not all(task.done() for task in tasks):
                    await asyncio.wait(tasks)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        for task in tasks:
            task.result()

    async def test_ahead_waiters_go_first_and_are_counted(self) -> None:
        lock = FifoSendLock()
        await lock.acquire()
        order: list[str] = []

        async def take(name: str, ahead: bool) -> None:
            await lock.acquire(ahead)
            order.append(name)
            lock.release()

        tasks = [
            asyncio.ensure_future(take("first in line", False)),
            asyncio.ensure_future(take("second in line", False)),
        ]
        await asyncio.sleep(0)
        self.assertEqual(lock.ahead_waiting, 0)
        tasks.append(asyncio.ensure_future(take("urgent", True)))
        await asyncio.sleep(0)
        self.assertEqual(lock.ahead_waiting, 1)
        tasks.append(asyncio.ensure_future(take("later urgent", True)))
        await asyncio.sleep(0)
        self.assertEqual(lock.ahead_waiting, 2)
        lock.release()
        await self._all_done(tasks)
        self.assertEqual(order, ["urgent", "later urgent", "first in line", "second in line"])
        self.assertEqual(lock.ahead_waiting, 0)

    async def test_let_ahead_serves_the_ahead_lane_then_the_owner_again(self) -> None:
        """The owner's ``let_ahead`` hands the lock to every ahead waiter, those that
        ask meanwhile too, and gets it back before the waiters in turn."""
        lock = FifoSendLock()
        await lock.acquire()
        order: list[str] = []
        second_urgent_asked = asyncio.Event()
        tasks: list[asyncio.Future[None]] = []

        async def take(name: str, ahead: bool) -> None:
            await lock.acquire(ahead)
            order.append(name)
            if name == "urgent":
                # The lock is this waiter's: another urgent one asks now.
                tasks.append(asyncio.ensure_future(take("urgent meanwhile", True)))
                await asyncio.sleep(0)
                second_urgent_asked.set()
            lock.release()

        tasks += [
            asyncio.ensure_future(take("in line", False)),
            asyncio.ensure_future(take("urgent", True)),
        ]
        await asyncio.sleep(0)
        self.assertEqual(lock.ahead_waiting, 1)
        try:
            async with asyncio.timeout(10):
                await lock.let_ahead()
        except BaseException:
            await self._all_done(tasks)
            raise
        order.append("owner again")
        self.assertTrue(second_urgent_asked.is_set())
        self.assertEqual(lock.ahead_waiting, 0)
        lock.release()
        await self._all_done(tasks)
        self.assertEqual(order, ["urgent", "urgent meanwhile", "owner again", "in line"])

    async def test_a_cancelled_ahead_waiter_is_uncounted(self) -> None:
        lock = FifoSendLock()
        await lock.acquire()
        waiter = asyncio.ensure_future(lock.acquire(ahead=True))
        await asyncio.sleep(0)
        self.assertEqual(lock.ahead_waiting, 1)
        waiter.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await waiter
        self.assertEqual(lock.ahead_waiting, 0)
        lock.release()
        # The cancelled waiter was skipped: the lock is free again.
        await asyncio.wait_for(lock.acquire(), 1)
        lock.release()


if __name__ == "__main__":
    unittest.main()
