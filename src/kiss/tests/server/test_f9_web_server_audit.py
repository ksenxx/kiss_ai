# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end checks of the web_server.py audit fixes (F9, audits V1/V2).

Every test drives a real :class:`RemoteAccessServer` over TLS on
loopback with real ``websockets`` clients or raw sockets; nothing is
replaced.  ``tests/server/pause.py`` holds a daemon thread where a race
window must be widened.

* V1-1 — the watchdog's ``heartbeat`` is queued behind the frames
  already in a connection's send FIFO instead of being awaited under
  the pong budget: a peer that just answered the ping must not be
  aborted because a large replay is still draining ahead of the
  heartbeat.
* V1-2 — the receive queue holds far more frames than a client sends
  behind a slow command, so such a client keeps answering pings (a
  paused transport held back the pong too, and the watchdog aborted a
  live client).  It is not unbounded: past ``_RECEIVE_QUEUE_FRAMES``
  the rest waits in the peer's socket.
* V1-3 — a connection still sniffing its first byte, or in its TLS
  handshake, is closed with the listeners instead of lingering until
  its own timeout.
* V1-6 / V2-4 — the per-frame password check costs a ``stat`` unless
  ``config.json`` changed, and still sees a same-length rotation that
  lands a few milliseconds after the previous frame was served (the
  mtime of two such writes coincides on a jiffy-grained kernel; the
  inode tells them apart).
"""

from __future__ import annotations

import asyncio
import json
import socket
import sys
import tempfile
import threading
import time
import unittest
from asyncio import sslproto
from collections import Counter
from concurrent.futures import Future as ConcurrentFuture
from functools import partial
from pathlib import Path
from typing import Any
from unittest import IsolatedAsyncioTestCase

from websockets.asyncio.client import connect
from websockets.asyncio.server import ServerConnection

import kiss.server.web_server as ws
from kiss.agents.sorcar import machine_channel, machines
from kiss.core import pqc
from kiss.core.config import machine_home
from kiss.core.user_config import CONFIG_PATH, load_config, save_config
from kiss.server import machine_brand, sorcar
from kiss.server.server import AgentServer
from kiss.server.web_server import _SNIFF_TIMEOUT_SECONDS, RemoteAccessServer
from kiss.tests.server.conftest import find_free_port, no_verify_ssl, sign_in
from kiss.tests.server.pause import Pause
from kiss.tests.server.test_plain_http_loopback_and_frame_password import AUTH_OK_LOCAL


def _restore_config(text: str | None) -> None:
    """Put back the ``config.json`` *text* the test found (None: there was none)."""
    if text is not None:
        CONFIG_PATH.write_text(text)
    elif CONFIG_PATH.exists():
        CONFIG_PATH.unlink()


class _LoopbackServerCase(IsolatedAsyncioTestCase):
    """A TLS daemon on 127.0.0.1 with its own periodic senders stopped."""

    password = ""

    async def asyncSetUp(self) -> None:
        # Every cleanup is registered as soon as its state is taken, so
        # a setup step that raises after the start still stops the
        # daemon, removes the directory and restores the config.
        self.port = find_free_port()
        self.addCleanup(setattr, ws, "_WS_PING_TIMEOUT", ws._WS_PING_TIMEOUT)
        self.addCleanup(
            _restore_config, CONFIG_PATH.read_text() if CONFIG_PATH.exists() else None,
        )
        save_config({"remote_password": self.password})
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.server = RemoteAccessServer(
            host="127.0.0.1",
            port=self.port,
            work_dir=str(tmp),
            use_tunnel=False,
            local_endpoint_file=tmp / "sorcar-local.json",
        )
        self.server._printer._send_timeout = 5.0
        self.stopped = False
        await self.server.start_async()
        self.addAsyncCleanup(self._stop_unless_stopped)
        # The watchdog runs the very ping under test and the version
        # check broadcasts an ``update_available`` the frame-order
        # assertions below would trip over.
        for task in (self.server._version_check_task, self.server._watchdog_task):
            if task is not None:
                await ws._cancel_task(task)
        # So would the ``seaCommands`` the SEA registry watcher broadcasts
        # when its first rescan ends: after the test's client connected,
        # on a loaded machine.
        await asyncio.to_thread(self.server._stop_sea_command_watcher)

    async def _stop_unless_stopped(self) -> None:
        """Stop the daemon unless the test already did."""
        if not self.stopped:
            await self.server.stop_async()

    async def _connect(self, **headers: str) -> tuple[Any, ServerConnection]:
        """Open one authenticated browser peer; return (client, server endpoint)."""
        client = await connect(
            f"wss://127.0.0.1:{self.port}/ws", ssl=no_verify_ssl(), max_size=None,
            additional_headers=headers,
        )
        self.addCleanup(client.transport.abort)
        await client.send(json.dumps({"type": "auth", "password": self.password}))
        reply = json.loads(await asyncio.wait_for(client.recv(), 5))
        self.assertEqual(reply.get("type"), "auth_ok", reply)
        assert self.server._ws_server is not None
        endpoints = list(self.server._ws_server.connections)
        self.assertEqual(len(endpoints), 1)
        return client, endpoints[0]

    async def _recv(self, client: Any) -> dict[str, Any]:
        return dict(json.loads(await asyncio.wait_for(client.recv(), 10)))


class TestHeartbeatBehindTheFifo(_LoopbackServerCase):
    """V1-1: the heartbeat takes its FIFO place; the watchdog does not wait for it."""

    async def test_heartbeat_behind_a_held_send_slot_keeps_the_peer(self) -> None:
        client, endpoint = await self._connect()
        # A reserved replay slot (what ``replay_snapshot`` queues) holds
        # the connection's send FIFO until its payload is set.
        slot: ConcurrentFuture[str] = ConcurrentFuture()
        self.server._printer._schedule_send(endpoint, slot)
        ws._WS_PING_TIMEOUT = 0.5

        # The ping and pong complete; the tick returns while the slot
        # is still held, so it did not wait for the heartbeat.
        await asyncio.wait_for(self.server._watchdog_ping_clients(), 5)
        self.assertFalse(slot.done())
        # Longer than the pong budget the heartbeat used to be awaited
        # under: the peer must still be there.
        await asyncio.sleep(1.0)
        self.assertFalse(endpoint.transport.is_closing())
        self.assertIn(endpoint, self.server._printer._remote_clients)

        # The replay payload arrives first, the heartbeat behind it.
        slot.set_result(json.dumps({"type": "notice", "text": "replay"}))
        self.assertEqual(await self._recv(client), {"type": "notice", "text": "replay"})
        self.assertEqual(await self._recv(client), {"type": "heartbeat"})


class TestReceiveQueue(_LoopbackServerCase):
    """V1-2: frames queued behind a slow command do not hold back the pong."""

    async def test_flood_behind_a_slow_command_keeps_the_pong(self) -> None:
        client, endpoint = await self._connect()
        # Hold this connection's handler inside the backend command it
        # forwarded to the executor; every frame the client sends
        # meanwhile waits in the library's receive queue.
        pause = Pause(
            AgentServer._handle_command.__code__,
            lambda frame_locals: frame_locals["cmd"].get("type") == "getConfig",
        )
        with pause:
            await client.send(json.dumps({"type": "getConfig"}))
            self.assertTrue(await asyncio.to_thread(pause.paused.wait, 10))
            for _ in range(64):
                await client.send(json.dumps({"type": "ping"}))
            # The server has read them all into the receive queue.
            queued = endpoint.recv_messages.frames
            deadline = time.monotonic() + 10
            while len(queued) < 64 and time.monotonic() < deadline:
                await asyncio.sleep(0.01)
            self.assertGreaterEqual(len(queued), 64)
            ws._WS_PING_TIMEOUT = 1.0
            await asyncio.wait_for(self.server._watchdog_ping_clients(), 10)
            self.assertFalse(
                endpoint.transport.is_closing(),
                "a live client with queued frames was aborted for a missing pong",
            )
        # Released: the heartbeat (queued the moment the pong arrived)
        # and every reply reach the client.
        types: Counter[str] = Counter()
        while types["pong"] < 64 or not types["heartbeat"]:
            types[(await self._recv(client))["type"]] += 1

    async def test_frames_past_the_queue_bound_stop_the_reading(self) -> None:
        client, endpoint = await self._connect()
        pause = Pause(
            AgentServer._handle_command.__code__,
            lambda frame_locals: frame_locals["cmd"].get("type") == "getConfig",
        )
        sent = ws._RECEIVE_QUEUE_FRAMES + 64
        with pause:
            await client.send(json.dumps({"type": "getConfig"}))
            self.assertTrue(await asyncio.to_thread(pause.paused.wait, 10))
            for _ in range(sent):
                await client.send(json.dumps({"type": "ping"}))
            # More than the queue holds: the daemon stops reading the
            # connection instead of queueing whatever the client sends.
            deadline = time.monotonic() + 10
            while endpoint.transport.is_reading() and time.monotonic() < deadline:
                await asyncio.sleep(0.05)
            self.assertFalse(
                endpoint.transport.is_reading(), "the daemon reads on past its queue bound",
            )
            # The pong of a ping sent now waits in the socket the daemon
            # itself is not reading: its absence is not the peer's doing.
            # (A budget far below the time the released daemon takes to
            # serve its queue, see below.)
            ws._WS_PING_TIMEOUT = 0.02
            await self.server._watchdog_ping_clients()
            await asyncio.sleep(1.0)
            self.assertFalse(
                endpoint.transport.is_closing(),
                "a live client was aborted for a pong the daemon did not read",
            )
        # Released: every frame is served, and the reading resumed.  The
        # daemon serves its queue in one step of the event loop, longer
        # than the pong budget, and resumes reading within it: that time
        # is not the peer's either.  The pong read next keeps the peer,
        # which gets the heartbeat that follows a pong.
        types: Counter[str] = Counter()
        while types["pong"] < sent or not types["heartbeat"]:
            types[(await self._recv(client))["type"]] += 1
        self.assertTrue(endpoint.transport.is_reading())
        self.assertFalse(
            endpoint.transport.is_closing(),
            "a live client was aborted for the time the daemon took to serve its queue",
        )


class TestSniffingConnectionsCloseWithTheListeners(_LoopbackServerCase):
    """V1-3: a connection websockets does not know yet is closed on stop."""

    async def test_stop_closes_sniffing_and_handshaking_peers(self) -> None:
        peers: list[socket.socket] = []
        for first_bytes in (b"", b"\x16"):
            raw = socket.create_connection(("127.0.0.1", self.port), 5)
            raw.settimeout(5)
            self.addCleanup(raw.close)
            if first_bytes:
                raw.sendall(first_bytes)  # the server now waits for the ClientHello
            peers.append(raw)
        # Both accepted: one sniffing, one handed to the TLS layer.
        deadline = time.monotonic() + 10
        while not self._one_sniffing_one_handshaking() and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        self.assertTrue(self._one_sniffing_one_handshaking(), self.server._sniffing)

        started = time.monotonic()
        await asyncio.wait_for(self.server.stop_async(), 10)
        self.stopped = True
        for raw in peers:
            self.assertEqual(await asyncio.to_thread(raw.recv, 1), b"")
        self.assertLess(time.monotonic() - started, _SNIFF_TIMEOUT_SECONDS / 2)
        self.assertEqual(self.server._sniffing, set())

    def _one_sniffing_one_handshaking(self) -> bool:
        """Whether two raw transports are tracked, one of them in its TLS handshake."""
        protocols = [type(t.get_protocol()) for t in self.server._sniffing]
        return len(protocols) == 2 and protocols.count(sslproto.SSLProtocol) == 1


class TestStoredPasswordCache(_LoopbackServerCase):
    """V1-6 / V2-4: the per-frame check stats config.json and still sees every rotation."""

    password = "Correct-Horse-Battery-1"

    async def _remote(self) -> Any:
        """A password-authenticated client (forwarded, so not a loopback peer)."""
        client, _endpoint = await self._connect(**{"X-Forwarded-For": "203.0.113.9"})
        return client

    async def test_same_length_rotation_right_after_a_frame_is_seen(self) -> None:
        client = await self._remote()
        await client.send(json.dumps({"type": "ping", "password": self.password}))
        self.assertEqual((await self._recv(client))["type"], "pong")
        stamp, _password = self.server._remote_password_cache
        self.assertIsNotNone(stamp)
        # Same length, written right behind the frame that was just
        # served: the file's mtime usually does not move.
        save_config({"remote_password": "Correct-Horse-Battery-2"})
        await client.send(json.dumps({"type": "ping", "password": self.password}))
        self.assertEqual((await self._recv(client))["code"], "auth_failed")

    async def test_missing_config_refuses_the_frame(self) -> None:
        client = await self._remote()
        await client.send(json.dumps({"type": "ping", "password": self.password}))
        self.assertEqual((await self._recv(client))["type"], "pong")
        self.assertIsNotNone(self.server._remote_password_cache[0])
        # A config.json that went away reads as "no password": remote
        # access is off and the cached value must not keep serving.
        CONFIG_PATH.unlink()
        await client.send(json.dumps({"type": "ping", "password": self.password}))
        self.assertEqual((await self._recv(client))["code"], "auth_failed")
        self.assertEqual(self.server._remote_password_cache, (None, ""))

    async def test_an_older_refresh_cannot_keep_a_rotated_out_password(self) -> None:
        """Two refreshes interleaved: the cache never pairs an old password with the current stamp.

        An executor-side refresh (``_lan_urls`` calls the same method)
        has read the file and is held before it publishes; the
        password rotates; the loop's own refresh reads the new file
        and is held just before it publishes, where the old refresh is
        let finish first.  Whatever each publishes, the frame's reply
        and the next frame's must refuse the rotated-out password.
        """
        client = await self._remote()
        await client.send(json.dumps({"type": "ping", "password": self.password}))
        self.assertEqual((await self._recv(client))["type"], "pong")
        # A same-password save gives the file a new inode, so the old
        # refresh really reads it instead of keeping the cached pair.
        save_config({"remote_password": self.password})
        cache_code = RemoteAccessServer._stored_remote_password.__code__
        load_code = load_config.__code__
        loop_tid = threading.get_ident()
        old_loaded = threading.Event()
        release_old = threading.Event()
        old_done = threading.Event()
        loop_loaded = False
        # What the gates saw: the loop let the old refresh go, and the
        # old refresh was let go rather than its wait running out.
        seen = {"loop_released": False, "old_released": False}

        def old_refresh() -> None:
            prior = sys.gettrace()
            sys.settrace(trace)
            try:
                self.server._stored_remote_password()
            finally:
                sys.settrace(prior)
                old_done.set()

        old = threading.Thread(target=old_refresh, name="old-password-refresh")

        def trace(frame: Any, event: str, _arg: Any) -> Any:
            nonlocal loop_loaded
            in_refresh = (
                event == "return" and frame.f_code is load_code
                and frame.f_back is not None and frame.f_back.f_code is cache_code
            )
            # By ident: ``current_thread()`` in a thread that is past its
            # own unregistering registers a dummy thread for it, for good.
            if threading.get_ident() == old.ident and in_refresh:
                old_loaded.set()
                seen["old_released"] = release_old.wait(10)
            elif threading.get_ident() == loop_tid:
                if in_refresh:
                    loop_loaded = True
                elif loop_loaded and event == "line" and frame.f_code is cache_code:
                    # The first line after the loop's read: let the old
                    # refresh publish its stale read first.
                    loop_loaded = False
                    seen["loop_released"] = True
                    release_old.set()
                    assert old_done.wait(10), "the old refresh did not finish"
            return trace

        # Traced: the old refresh's thread (above) and this, the loop's.
        prior = sys.gettrace()
        sys.settrace(trace)
        try:
            old.start()
            self.assertTrue(await asyncio.to_thread(old_loaded.wait, 5))
            save_config({"remote_password": "Correct-Horse-Battery-2"})
            await client.send(json.dumps({"type": "ping", "password": self.password}))
            self.assertEqual((await self._recv(client))["code"], "auth_failed")
        finally:
            sys.settrace(prior)
            release_old.set()
            await asyncio.to_thread(old.join, 5)
        self.assertFalse(old.is_alive(), "the old refresh did not end")
        self.assertEqual(seen, {"loop_released": True, "old_released": True})
        # The refused frame closed the connection; the cache stays
        # coherent for the next client: only the new password is in force.
        self.assertEqual(self.server._stored_remote_password(), "Correct-Horse-Battery-2")
        self.password = "Correct-Horse-Battery-2"
        client = await self._remote()
        await client.send(json.dumps({"type": "ping", "password": "Correct-Horse-Battery-1"}))
        self.assertEqual((await self._recv(client))["code"], "auth_failed")


class TestLinkHandshakeOffTheLoop(_LoopbackServerCase):
    """V1-4: the handshake of a machine's link holds up no other connection.

    The daemon answers a link's hello with a signature of its own key,
    which reads the key files and signs; done on the event loop, every
    machine-link handshake froze every connection's frames for that
    long.  A machine is registered in the test home before the daemon
    starts, its link dials the daemon, and the daemon's answer is
    held: a browser's ping must still be answered meanwhile.
    """

    async def asyncSetUp(self) -> None:
        self.peer_key = pqc.new_sign_key()
        registered = machines.load_machines()
        peer = machines.Machine(
            "peer-under-test", key=machine_channel.encoded(self.peer_key.public),
        )
        machines.save_machines([*registered, peer])
        self.addCleanup(machines.save_machines, registered)
        await super().asyncSetUp()

    async def test_a_browser_is_answered_while_a_link_s_hello_is_answered(self) -> None:
        browser, _endpoint = await self._connect()
        hello, kem = machine_channel.new_hello("peer-under-test", self.peer_key.public)
        with Pause(sorcar._answered_hello.__code__, lambda local: True) as held:
            peer = await connect(
                f"wss://127.0.0.1:{self.port}/ws", ssl=no_verify_ssl(), max_size=None,
            )
            self.addCleanup(peer.transport.abort)
            await peer.send(json.dumps({"type": "auth", "machine": hello.fields()}))
            self.assertTrue(
                await asyncio.to_thread(held.paused.wait, 10), "the answer to the link's hello",
            )
            await browser.send(json.dumps({"type": "ping"}))
            self.assertEqual((await self._recv(browser))["type"], "pong")
            self.assertFalse(held.expired, "the browser waited for the answer")
        # The held handshake goes on: the peer takes the answer of the
        # daemon's key, signs, and is admitted as a registered machine is.
        session, _key = machine_channel.accept(
            hello, kem, await self._recv(peer), machines.own_key().public,
        )
        channel = session.channel(client=True)
        finish = machine_channel.finish(session, self.peer_key, role={"link": True})
        await peer.send(channel.seal(json.dumps(finish)))
        reply = json.loads(channel.open(await asyncio.wait_for(peer.recv(), 10)))
        self.assertEqual(reply, {**AUTH_OK_LOCAL, "zstd": True})


def _second(kind: str, seen: list[str], frame_locals: dict[str, Any]) -> bool:
    """Match the second command of type *kind*: a *matching* of :class:`Pause`."""
    seen.append(str(frame_locals["cmd"].get("type")))
    return seen.count(kind) == 2


class TestCheapReplies(_LoopbackServerCase):
    """I21: a ``pong`` and a ``configData`` cost fewer looks at the disk and are what they were."""

    async def _labels(self, client: Any, frames: int) -> list[str]:
        """The next *frames* frames of *client*: the text of a notice, the type of another."""
        received = [await self._recv(client) for _ in range(frames)]
        return [frame.get("text", frame["type"]) for frame in received]

    async def test_a_pong_names_whoever_is_signed_in_by_then(self) -> None:
        """A login saved, replaced or removed under an open connection is in its next ``pong``."""
        client, _endpoint = await self._connect()
        credentials = machine_home() / "relay" / "credentials.json"
        self.addCleanup(credentials.unlink, missing_ok=True)
        pong = {"type": "pong", "brand": machine_brand.brand_info()}
        pong["machine"] = machines.local_machine_name()
        for email in ("", "Owner@Example.com", "next@example.com", ""):
            if email:
                sign_in(machine_home(), email=email)
            else:
                credentials.unlink(missing_ok=True)
            await client.send(json.dumps({"type": "ping"}))
            self.assertEqual(await self._recv(client), {**pong, "user": email.lower()})

    async def test_a_reply_keeps_its_place_among_the_events_of_its_connection(self) -> None:
        """Neither reply overtakes what was queued for its connection before it.

        A ``pong`` is written by its command's task, a ``configData`` is queued from a
        thread.  A replay slot holds the send FIFO meanwhile, as in the heartbeat test.
        """
        client, endpoint = await self._connect()
        other = await connect(f"wss://127.0.0.1:{self.port}/ws", ssl=no_verify_ssl())
        self.addCleanup(other.transport.abort)
        await other.send(json.dumps({"type": "auth", "password": self.password}))
        printer = self.server._printer

        slot: ConcurrentFuture[str] = ConcurrentFuture()
        printer._schedule_send(endpoint, slot)
        printer.broadcast({"type": "notice", "text": "before the ping"})
        await client.send(json.dumps({"type": "ping"}))
        # The other page's later ping is answered: this one's pong is waiting for its turn.
        await other.send(json.dumps({"type": "ping"}))
        while (await self._recv(other))["type"] != "pong":
            pass
        slot.set_result(json.dumps({"type": "notice", "text": "replay"}))
        self.assertEqual(await self._labels(client, 3), ["replay", "before the ping", "pong"])

        slot = ConcurrentFuture()
        printer._schedule_send(endpoint, slot)
        printer.broadcast({"type": "notice", "text": "before"})
        with Pause(AgentServer._handle_command.__code__, partial(_second, "getConfig", [])) as held:
            for _ in range(2):
                await client.send(json.dumps({"type": "getConfig"}))
            # The second is entered once the first was answered: that reply is queued.
            self.assertTrue(await asyncio.to_thread(held.paused.wait, 10))
            printer.broadcast({"type": "notice", "text": "after"})
        slot.set_result(json.dumps({"type": "notice", "text": "replay"}))
        expected = ["replay", "before", "configData", "after", "configData"]
        self.assertEqual(await self._labels(client, 5), expected)

    async def test_a_command_that_fails_costs_neither_the_connection_nor_the_loop(self) -> None:
        """A handler that raises on its thread is logged, and the next command is answered."""
        client, _endpoint = await self._connect()
        with self.assertLogs("kiss.server.web_server", level="WARNING") as logs:
            # A lone surrogate is no text that the history can be asked for.
            await client.send(json.dumps({"type": "getTaskTags", "taskId": "\ud800"}))
            await client.send(json.dumps({"type": "ping"}))
            self.assertEqual((await self._recv(client))["type"], "pong")
        self.assertIn("command 'getTaskTags'; connection kept", "\n".join(logs.output))


if __name__ == "__main__":
    unittest.main()
