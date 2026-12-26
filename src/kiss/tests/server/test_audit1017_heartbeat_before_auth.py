# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A watchdog ``heartbeat`` queued ahead of ``auth_ok`` is not a refusal.

The daemon's watchdog used to push its ``{"type": "heartbeat"}`` frame
at every socket whose WebSocket handshake had completed, authenticated
or not.  A tick landing between that handshake and the daemon's
``auth_ok`` queued a heartbeat ahead of it, and both Python clients
(``MachineLink._connect`` and ``local_endpoint.connect``) read exactly
one frame after their ``auth``: the link reported
``refused the connection: {'type': 'heartbeat'}`` and backed the
machine off for 30 s, a ``daemon_client`` run failed with
``rejected the local token``.

Two fixes, each with its own test against real sockets:

* the daemon heartbeats only sockets the printer has registered,
  which happens after ``auth_ok`` is written (a real in-process daemon
  with a 50 ms watchdog, a raw socket of a registered machine that
  waits several ticks before it opens its link's handshake);
* both clients skip heartbeats while waiting for an answer of the
  handshake, so a daemon that heartbeats early is handled too (a
  stand-in daemon that sends two heartbeats ahead of each answer),
  and the auth deadline still bounds a peer that sends nothing else.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import tempfile
import threading
import time
from functools import partial
from pathlib import Path
from unittest import IsolatedAsyncioTestCase, TestCase

from websockets.asyncio.server import ServerConnection
from websockets.exceptions import ConnectionClosed
from websockets.sync.client import connect as ws_connect

import kiss.agents.sorcar.local_endpoint as local_endpoint
import kiss.agents.sorcar.machines as mach
import kiss.server.web_server as web_server
from kiss.agents.sorcar import machine_channel
from kiss.core import pqc
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.local_ws import fake_daemon
from kiss.tests.persistence_helpers import close_db
from kiss.tests.server.parallel_agent_harness import IsolatedKissHome, override_attribute

WATCHDOG_INTERVAL = 0.05
_HEARTBEAT = json.dumps({"type": "heartbeat"})


class TestDaemonHeartbeatsOnlyAuthenticatedSockets(TestCase):
    """The real daemon (50 ms watchdog) sends no heartbeat before ``auth_ok``."""

    def setUp(self) -> None:
        home = IsolatedKissHome(prefix="kiss-hb-daemon-")
        self.addCleanup(home.cleanup)
        self.addCleanup(close_db)
        # The watchdog reads the module constant on every tick.
        override_attribute(self, web_server, "TUNNEL_CHECK_INTERVAL", WATCHDOG_INTERVAL)
        # Port 0: the OS picks one, which the endpoint file then names.
        self.endpoint_file = home.tmpdir / local_endpoint.LOCAL_ENDPOINT_FILE
        self.server = RemoteAccessServer(
            host="127.0.0.1", port=0, work_dir=str(home.repo),
            url_file=home.tmpdir / "remote-url.json", local_endpoint_file=self.endpoint_file,
            scheduler=False,
        )
        self.loop = asyncio.new_event_loop()
        self.loop_thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.loop_thread.start()
        self.addCleanup(self._stop_daemon)
        asyncio.run_coroutine_threadsafe(self.server.start_async(), self.loop).result(60)

    def _stop_daemon(self) -> None:
        try:
            asyncio.run_coroutine_threadsafe(self.server.stop_async(), self.loop).result(60)
        finally:
            self.loop.call_soon_threadsafe(self.loop.stop)
            self.loop_thread.join(timeout=30)
            self.loop.close()

    def _ping_every_client(self) -> int:
        """Run one watchdog ping round on the daemon's loop to its end; return the pings run."""
        return asyncio.run_coroutine_threadsafe(_ping_round(self.server), self.loop).result(30)

    def test_first_frame_after_a_late_auth_is_auth_ok(self) -> None:
        """A watchdog ping round ends before ``auth``; the handshake's answers still come first.

        The socket is a registered machine's link, dialled by hand:
        the daemon's answer to its hello is the first frame, the
        ``auth_ok`` the first sealed one.
        """
        key = pqc.new_sign_key()
        mach.save_machines([mach.Machine("late", url="", key=machine_channel.encoded(key.public))])
        endpoint = local_endpoint.read_endpoint(self.endpoint_file)
        assert endpoint is not None
        ctx = local_endpoint.client_ssl_context(endpoint)
        with ws_connect(endpoint.url, ssl=ctx, max_queue=None) as ws:
            # The socket is open on the daemon's side too: a round of the
            # watchdog's pings run to its end now includes it, the moment
            # the pre-fix daemon queued its heartbeat ahead of ``auth_ok``.
            self.assertGreater(self._ping_every_client(), 0)
            hello, kem = machine_channel.new_hello("late", key.public)
            ws.send(json.dumps({"type": "auth", "machine": hello.fields()}))
            answer = json.loads(ws.recv(timeout=5))
            self.assertEqual(answer.get("type"), machine_channel.ANSWER_TYPE, answer)
            session, _ = machine_channel.accept(hello, kem, answer, None)
            channel = session.channel(client=True)
            finish = machine_channel.finish(session, key, role={"link": True})
            ws.send(channel.seal(json.dumps(finish)))
            first = json.loads(channel.open(ws.recv(timeout=5)))
            self.assertEqual(first.get("type"), "auth_ok", first)
            # Once admitted the socket does get the watchdog's
            # heartbeats (the browser transport's proof of life); other
            # broadcasts (the periodic ``update_available``) may come first.
            deadline = time.monotonic() + 5
            frame: dict = {}
            while frame != {"type": "heartbeat"}:
                remaining = deadline - time.monotonic()
                self.assertGreater(remaining, 0, "no heartbeat within 5 s of auth_ok")
                frame = json.loads(channel.open(ws.recv(timeout=remaining)))


async def _ping_round(server: RemoteAccessServer) -> int:
    """Run :meth:`_watchdog_ping_clients` once and wait (10 s at most) for every ping it holds."""
    await server._watchdog_ping_clients()
    pings = list(server._ping_tasks.values())
    if pings:
        _, pending = await asyncio.wait(pings, timeout=10)
        assert not pending, "a ping of the round did not end"
    return len(pings)


async def _legacy_daemon(ws: ServerConnection) -> None:
    """Answer ``auth`` like a pre-fix daemon whose watchdog ticked twice first."""
    first = json.loads(await ws.recv())
    assert first.get("type") == "auth", first
    await ws.send(_HEARTBEAT)
    await ws.send(_HEARTBEAT)
    await ws.send(json.dumps({"type": "auth_ok", "local": True}))
    async for message in ws:
        cmd = json.loads(message)
        if cmd.get("type") == "ping":
            await ws.send(json.dumps({"type": "pong", "generation": cmd.get("generation")}))


async def _heartbeats_first_link_daemon(ws: ServerConnection, key: pqc.SignKey) -> None:
    """Admit a machine's link like a daemon whose watchdog ticks twice ahead of each answer.

    The daemon's end of the handshake of ``machine_channel``, signed
    with *key*: the heartbeats ahead of its answer to the hello go out
    in the clear, those ahead of its ``auth_ok`` sealed, as every
    message is from that answer on.
    """
    hello = machine_channel.Hello.parse(json.loads(await ws.recv())["machine"])
    answer, session = machine_channel.answer(hello, key)
    channel = session.channel(client=False)
    await ws.send(_HEARTBEAT)
    await ws.send(_HEARTBEAT)
    await ws.send(json.dumps(answer))
    channel.open(await ws.recv())  # the machine's finish
    await ws.send(channel.seal(_HEARTBEAT))
    await ws.send(channel.seal(_HEARTBEAT))
    await ws.send(channel.seal(json.dumps({"type": "auth_ok", "local": True})))
    async for message in ws:
        cmd = json.loads(channel.open(message))
        if cmd.get("type") == "ping":
            pong = {"type": "pong", "generation": cmd.get("generation")}
            await ws.send(channel.seal(json.dumps(pong)))


async def _heartbeats_only(ws: ServerConnection) -> None:
    """Never answer ``auth``: heartbeat until the client gives up."""
    await ws.recv()
    try:
        while True:
            await ws.send(_HEARTBEAT)
            await asyncio.sleep(0.02)
    except ConnectionClosed:
        return


async def _heartbeat_flood(ws: ServerConnection) -> None:
    """Never answer ``auth``: heartbeat as fast as the socket takes them."""
    await ws.recv()
    try:
        while True:
            await ws.send(_HEARTBEAT)
            await asyncio.sleep(0)
    except ConnectionClosed:
        return


def _auth_reply_under_flood(endpoint_file: Path, timeout: float) -> float:
    """Send ``auth`` to the flooding stand-in; return how long ``recv_auth_reply`` waited."""
    endpoint = local_endpoint.read_endpoint(endpoint_file)
    assert endpoint is not None
    ws = ws_connect(
        endpoint.url, ssl=local_endpoint.client_ssl_context(endpoint),
        open_timeout=5.0, max_queue=None,
    )
    try:
        ws.send(json.dumps({"type": "auth", "token": "t"}))
        started = time.monotonic()
        try:
            local_endpoint.recv_auth_reply(ws, timeout=timeout)
        except TimeoutError:
            return time.monotonic() - started
        raise AssertionError("recv_auth_reply returned although only heartbeats arrived")
    finally:
        ws.close()


def _connect_and_ping(endpoint_file: Path) -> object:
    """Connect as a local client and return the answer to one ``ping``."""
    ws = local_endpoint.connect(endpoint_file, open_timeout=5.0)
    try:
        ws.send(json.dumps({"type": "ping", "generation": 7}))
        return json.loads(ws.recv(timeout=5))
    finally:
        ws.close()


def _machine_for(endpoint_file: Path, key: pqc.SignKey) -> tuple[mach.Machine, Path]:
    """The stand-in daemon as a machine registered with *key*, with its pinned certificate."""
    endpoint = local_endpoint.read_endpoint(endpoint_file)
    assert endpoint is not None and endpoint.ca is not None
    url = "https://" + endpoint.url[len("wss://"):-len("/ws")]
    return (
        mach.Machine("legacy", url=url, key=machine_channel.encoded(key.public)),
        Path(endpoint.ca),
    )


class TestClientsSkipHeartbeatsBeforeAuthOk(IsolatedAsyncioTestCase):
    """Both Python clients read past heartbeats to the ``auth`` answer."""

    def setUp(self) -> None:
        self.scratch = Path(tempfile.mkdtemp(prefix="kiss-hb-auth-"))
        self.key = pqc.new_sign_key()

    def tearDown(self) -> None:
        shutil.rmtree(self.scratch, ignore_errors=True)

    async def test_local_endpoint_connect_reaches_auth_ok(self) -> None:
        """``local_endpoint.connect`` returns a working socket despite the heartbeats."""
        async with fake_daemon(self.scratch, _legacy_daemon, answer_auth=False) as endpoint_file:
            # The sync client runs off the loop thread the stand-in serves on.
            reply = await asyncio.to_thread(_connect_and_ping, endpoint_file)
        self.assertEqual(reply, {"type": "pong", "generation": 7})

    async def test_machine_link_request_reaches_auth_ok(self) -> None:
        """``MachineLink.request`` answers over a link whose handshake's answers came late."""
        daemon = partial(_heartbeats_first_link_daemon, key=self.key)
        async with fake_daemon(self.scratch, daemon, answer_auth=False) as endpoint_file:
            machine, ca_file = _machine_for(endpoint_file, self.key)
            link = mach.MachineLink(machine, cert_file=ca_file)
            try:
                reply = await asyncio.to_thread(link.request, {"type": "ping"}, "pong", 5.0)
                self.assertEqual(reply["type"], "pong")
                self.assertEqual(link._health.retry_at, 0.0)
            finally:
                # Off the loop the stand-in serves on, which answers the close.
                await asyncio.to_thread(link.close)

    async def test_the_auth_deadline_still_bounds_a_peer_that_only_heartbeats(self) -> None:
        """Heartbeats alone do not keep either client waiting past its budget."""
        async with fake_daemon(self.scratch, _heartbeats_only, answer_auth=False) as endpoint_file:
            started = time.monotonic()
            with self.assertRaisesRegex(ConnectionError, "did not complete the local auth"):
                await asyncio.to_thread(local_endpoint.connect, endpoint_file, open_timeout=0.5)
            self.assertLess(time.monotonic() - started, 5.0)
            machine, ca_file = _machine_for(endpoint_file, self.key)
            link = mach.MachineLink(machine, cert_file=ca_file)
            started = time.monotonic()
            with self.assertRaisesRegex(mach.MachineError, "did not complete the handshake"):
                await asyncio.to_thread(link.request, {"type": "ping"}, "pong", 0.5)
            self.assertLess(time.monotonic() - started, 5.0)
            self.assertGreater(link._health.retry_at, 0.0)

    async def test_a_heartbeat_flood_cannot_extend_the_auth_deadline(self) -> None:
        """Heartbeats arriving faster than the per-frame floor still end at the deadline.

        ``recv_auth_reply`` used to give every heartbeat a fresh 1 ms
        read budget, so a peer sending them back to back kept the
        client reading past its deadline.
        """
        async with fake_daemon(self.scratch, _heartbeat_flood, answer_auth=False) as endpoint_file:
            took = await asyncio.to_thread(_auth_reply_under_flood, endpoint_file, 0.5)
        # The last ``recv`` wait may end a millisecond early on Windows
        # (its wait primitives round the timeout to the timer tick).
        self.assertGreaterEqual(took, 0.45, f"recv_auth_reply gave up after only {took:.3f}s")
        self.assertLess(took, 3.0, f"recv_auth_reply gave up only after {took:.2f}s")
