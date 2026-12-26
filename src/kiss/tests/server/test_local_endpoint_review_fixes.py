# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Regression tests for the local-WSS endpoint review findings.

Every test drives a real ``RemoteAccessServer`` (or the real
``local_endpoint`` helpers against real files and sockets):

1. The private daemon (``start_private_async``) admits token clients
   only: an empty remote password does not open it to other users.
2. The per-IP password lockout never shuts out a client holding the
   local token (tunnelled visitors share ``127.0.0.1`` with it).
3. A listener bound to ``localhost`` publishes an endpoint URL whose
   address and port belong to the same bound socket.
4. Publication and ownership-checked removal of the endpoint file are
   serialised by one lock.
5. An endpoint record whose URL is not a WebSocket one (``ws://`` or
   ``wss://``) is treated as "no daemon", so ``connect`` raises
   ``ConnectionError`` instead of ``ValueError``.
6. ``local_endpoint.send`` gives up on a daemon that stopped reading.
7. Closing the listeners (the blocking shutdown path) removes the
   endpoint file.
8. A cancelled private startup leaves no listener and no endpoint file.
9. A listener on a single LAN address also binds the loopback alias so
   the endpoint names a loopback address local clients can use.
10. The endpoint lock wait is bounded: a stuck holder makes publication
    fail (and a startup roll back), and neither the publication nor the
    removal of the rollback waits for the lock on the event loop.
11. The launcher's startup abort stops a private daemon whose startup
    completed before the cancel landed.
12. An endpoint write that failed after the loopback alias was
    reclaimed is made again at the next watchdog tick.
13. A start waits for the tabs of the daemon it replaces off the event
    loop: requests wait for it, and a cancelled start gives the tabs back.
14. A wildcard listener is not named as the loopback endpoint while
    another process holds ``127.0.0.1`` of its port (macOS).
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import errno
import hashlib
import json
import queue
import select
import socket
import ssl
import struct
import sys
import tempfile
import threading
import time
from functools import partial
from pathlib import Path
from unittest import IsolatedAsyncioTestCase, TestCase

from websockets.asyncio.client import ClientConnection, connect
from websockets.asyncio.server import ServerConnection
from websockets.exceptions import ConnectionClosed
from websockets.protocol import State
from websockets.sync.client import ClientConnection as SyncClientConnection
from websockets.sync.client import connect as sync_connect

import kiss.core.user_config as vc
from kiss.agents.sorcar import local_endpoint
from kiss.agents.third_party_agents import _kiss_web_launcher as launcher
from kiss.core import tool_interrupt
from kiss.core.file_lock import exclusive_file_lock
from kiss.server.sorcar import is_loopback_ip
from kiss.server.tab_registry import TabRegistry
from kiss.server.web_server import (
    _AUTH_FAIL_MAX,
    RemoteAccessServer,
    _bound_loopback,
    _cancel_task,
    _get_local_ips,
    _live_servers,
)
from kiss.tests.local_ws import (
    _generate_self_signed_cert,
    connect_local,
    fake_daemon,
    make_test_tls,
)
from kiss.tests.server.conftest import (
    FORWARDED_VISITOR,
    redirect_persistence,
    restore_persistence,
)
from kiss.tests.server.pause import Pause, any_call, noted


async def _ping(ws: ClientConnection) -> None:
    """Send ``ping`` and wait for its ``pong``, skipping the daemon's own broadcasts.

    The startup PyPI check broadcasts ``update_available`` to every
    client the moment it completes, which on a loaded machine is just
    after this connection opened.
    """
    await ws.send(json.dumps({"type": "ping"}))
    deadline = asyncio.get_running_loop().time() + 10
    while True:
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            raise TimeoutError("no pong within 10 s")
        frame = json.loads(await asyncio.wait_for(ws.recv(), remaining))
        if frame.get("type") == "pong":
            return


def _hold_lock(lock: Path, held: threading.Event, release: threading.Event) -> None:
    """Hold the file lock *lock* until *release*, as a daemon that still writes its file does."""
    with exclusive_file_lock(lock, timeout=30):
        held.set()
        release.wait(60)


def _joined(thread: threading.Thread) -> None:
    """Join *thread*; fail when it has not ended within ten seconds."""
    thread.join(10)
    if thread.is_alive():
        raise AssertionError(f"thread {thread.name} did not end")


async def _drained(task: asyncio.Future[None]) -> None:
    """Cancel *task* and wait for its end, whatever ended it."""
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError, Exception):
        await asyncio.wait_for(task, 30)


def _of_path(path: Path, frame_locals: dict[str, object]) -> bool:
    """Pause matcher: the call is about the endpoint file *path*."""
    return frame_locals.get("path") == path


class _ServerBase(IsolatedAsyncioTestCase):
    """Temp KISS state plus a server factory; subclasses start what they need."""

    async def asyncSetUp(self) -> None:
        # Each cleanup is registered as its change is made: unittest skips
        # asyncTearDown when the set-up fails.
        self.tmpdir = self.enterContext(
            tempfile.TemporaryDirectory(prefix="kiss-ep-fixes-", ignore_cleanup_errors=True),
        )
        self.addCleanup(restore_persistence, redirect_persistence(self.tmpdir))
        for name in ("CONFIG_DIR", "CONFIG_PATH"):
            self.addCleanup(setattr, vc, name, getattr(vc, name))
        vc.CONFIG_DIR = Path(self.tmpdir) / "config"
        vc.CONFIG_PATH = vc.CONFIG_DIR / "config.json"
        self.certfile = Path(self.tmpdir) / "cert.pem"
        self.keyfile = Path(self.tmpdir) / "key.pem"
        _generate_self_signed_cert(self.certfile, self.keyfile)
        self.endpoint_file = Path(self.tmpdir) / "sorcar-local.json"

    def _new_server(self, host: str = "127.0.0.1") -> RemoteAccessServer:
        """Return a server of this test's files, not started; its stop is the caller's."""
        return RemoteAccessServer(
            host=host,
            port=0,
            certfile=str(self.certfile),
            keyfile=str(self.keyfile),
            url_file=Path(self.tmpdir) / "remote-url.json",
            local_endpoint_file=self.endpoint_file,
        )

    def _make_server(self, host: str = "127.0.0.1") -> RemoteAccessServer:
        """Return a server of this test's files, not started, stopped by a cleanup."""
        server = self._new_server(host)
        self.addAsyncCleanup(server.stop_async)
        return server

    def _held(self, lock: Path) -> threading.Event:
        """Hold *lock* on a thread until the returned event is set (by a cleanup at the latest)."""
        held, release = threading.Event(), threading.Event()
        holder = threading.Thread(target=_hold_lock, args=(lock, held, release))
        holder.start()
        self.addCleanup(_joined, holder)
        self.addCleanup(release.set)
        self.assertTrue(held.wait(30), "the lock holder did not get the lock")
        return release

    def _lock_timeout(self, seconds: float) -> None:
        """Bound the endpoint lock waits to *seconds* for this test."""
        self.addCleanup(setattr, local_endpoint, "_LOCK_TIMEOUT", local_endpoint._LOCK_TIMEOUT)
        local_endpoint._LOCK_TIMEOUT = seconds

    async def _stop_watchdog(self, server: RemoteAccessServer) -> None:
        """End *server*'s watchdog: the test makes its ticks by hand."""
        await _cancel_task(server._watchdog_task)

    async def _auth_attempt(self, fields: dict[str, str], headers: dict[str, str]) -> dict:
        """One browser-style ``auth`` with *fields*; returns the daemon's first reply.

        With the :data:`FORWARDED_VISITOR` *headers* the client carries a
        forwarded client IP, as a cloudflared visitor does; without, it
        is a direct loopback browser.
        """
        endpoint = local_endpoint.read_endpoint(self.endpoint_file)
        assert endpoint is not None
        async with connect(
            endpoint.url, ssl=local_endpoint.client_ssl_context(endpoint),
            compression=None, additional_headers=headers, open_timeout=10,
        ) as ws:
            try:
                await ws.send(json.dumps({"type": "auth", **fields}))
            except ConnectionClosed:
                # Refused before any frame was read (no password is set):
                # the refusal is already queued for the recv below.
                pass
            return dict(json.loads(await asyncio.wait_for(ws.recv(), 10)))


class TestPrivateDaemonIsLocalOnly(_ServerBase):
    async def test_password_auth_is_refused(self) -> None:
        server = self._make_server()
        await server.start_private_async()
        self.assertTrue(server.local_only)
        # The empty remote password admits a direct loopback browser on the
        # public daemon (below); the private daemon refuses it, and a
        # tunnelled visitor too ...
        for headers in ({}, FORWARDED_VISITOR):
            reply = await self._auth_attempt({"password": ""}, headers)
            self.assertEqual(
                (reply.get("type"), reply.get("code")), ("error", "auth_failed"), (headers, reply),
            )
        # ... while the token still works.
        ws = await connect_local(server)
        await _ping(ws)
        await ws.close()
        await server.stop_async()
        public = self._make_server()
        await public.start_async()
        self.assertEqual((await self._auth_attempt({"password": ""}, {})).get("type"), "auth_ok")


class TestLockoutDoesNotBlockLocalToken(_ServerBase):
    async def test_local_token_passes_a_locked_ip(self) -> None:
        server = self._make_server()
        await server.start_async()
        vc.save_config({"remote_password": "s3cret"})
        for i in range(_AUTH_FAIL_MAX):
            await self._auth_attempt({"password": f"wrong-{i}"}, FORWARDED_VISITOR)
        self.assertGreater(server._auth_lock_remaining(FORWARDED_VISITOR["X-Forwarded-For"]), 0.0)
        # A browser from the locked IP is still told it is locked ...
        reply = await self._auth_attempt({"password": "s3cret"}, FORWARDED_VISITOR)
        self.assertEqual(reply.get("type"), "auth_locked")
        # ... and wrong tokens from this machine lock the loopback address
        # that the extension / Python client connects from ...
        for i in range(_AUTH_FAIL_MAX):
            await self._auth_attempt({"token": f"{i:064x}"}, {})
        self.assertGreater(server._auth_lock_remaining("127.0.0.1"), 0.0)
        # ... but that client, with the token, gets in.
        ws = await connect_local(server, open_timeout=5.0)
        await _ping(ws)
        await ws.close()


class TestEndpointNamesABoundSocket(_ServerBase):
    async def test_localhost_listener_publishes_reachable_url(self) -> None:
        server = self._make_server(host="localhost")
        await server.start_async()
        endpoint = local_endpoint.read_endpoint(self.endpoint_file)
        assert endpoint is not None
        bound = {
            (sock.family, sock.getsockname()[1]) for sock in server._ws_server.sockets
        }
        self.assertIn((socket.AF_INET, server.port), bound)
        self.assertEqual(endpoint.url, f"ws://127.0.0.1:{server.port}/ws")
        self.assertIsNone(local_endpoint.client_ssl_context(endpoint))
        ws = await connect_local(server, open_timeout=5.0)
        await ws.close()

    async def test_wildcard_listener_is_not_the_loopback_of_a_port_another_holds(self) -> None:
        """P201-3: on macOS another process may bind ``127.0.0.1`` of a
        wildcard listener's port and answer there; the server then has
        no alias, and its ``0.0.0.0`` socket is not named as the
        loopback endpoint (``test_web_server_loopback_alias`` checks the
        endpoint file in that state, which only a Mac gets into).
        Where the address is the server's own, ``127.0.0.1`` is named."""
        server = self._make_server(host="0.0.0.0")
        await server.start_async()
        endpoint = local_endpoint.read_endpoint(self.endpoint_file)
        assert endpoint is not None
        self.assertEqual(endpoint.url, f"ws://127.0.0.1:{server.port}/ws")
        self.assertEqual(
            _bound_loopback(server._ws_server, wildcard_v4=False), ("0.0.0.0", server.port),
        )

    async def test_lan_only_listener_publishes_loopback_alias(self) -> None:
        lan_ips = sorted(ip for ip in _get_local_ips() if not is_loopback_ip(ip) and ":" not in ip)
        if not lan_ips:
            self.skipTest("no non-loopback IPv4 address on this host")
        server = self._make_server(host=lan_ips[0])
        await server.start_async()
        self.assertIsNotNone(server._ws_loopback_server, "loopback alias must be bound")
        endpoint = local_endpoint.read_endpoint(self.endpoint_file)
        assert endpoint is not None
        self.assertEqual(endpoint.url, f"ws://127.0.0.1:{server.port}/ws")
        ws = await connect_local(server, open_timeout=5.0)
        await _ping(ws)
        await ws.close()

    async def test_os_picked_port_moves_off_a_loopback_port_held_elsewhere(self) -> None:
        """The OS picks a port free on the LAN address only; when another
        socket holds ``127.0.0.1`` of it (seen under a loaded Linux run),
        an ephemeral-port server moves to a port it can share, while a
        caller-chosen port keeps it and waits for the watchdog."""
        lan_ips = sorted(ip for ip in _get_local_ips() if not is_loopback_ip(ip) and ":" not in ip)
        if not lan_ips:
            self.skipTest("no non-loopback IPv4 address on this host")
        server = self._make_server(host=lan_ips[0])
        await server.start_async()
        await self._stop_watchdog(server)
        holder = socket.socket()
        self.addCleanup(holder.close)
        holder.bind(("127.0.0.1", 0))
        holder.listen(1)
        held = holder.getsockname()[1]
        # Put the server where a port-0 bind could land: LAN:held free,
        # 127.0.0.1:held taken.
        for listener in (server._ws_loopback_server, server._ws_server):
            listener.close()
            await listener.wait_closed()
        server._ws_loopback_server = None
        server.port = held
        server._ws_server = await server._serve_wss(lan_ips[0])
        await server._bind_loopback_alias_or_repick_port(ephemeral=False)
        self.assertIsNone(server._ws_loopback_server)
        self.assertEqual(server.port, held)

        # P201-14: a peer that reached the port being given up and says
        # nothing must not hold the move (it waited for it, with no bound).
        silent = await asyncio.to_thread(socket.create_connection, (lan_ips[0], held), 5)
        self.addCleanup(silent.close)
        async with asyncio.timeout(10):
            while not server._sniffing:
                await asyncio.sleep(0.01)
        await asyncio.wait_for(server._bind_loopback_alias_or_repick_port(ephemeral=True), 5)
        self.assertIsNotNone(server._ws_loopback_server, "loopback alias must be bound")
        self.assertNotEqual(server.port, held)
        self.assertEqual(_bound_loopback(server._ws_loopback_server)[1], server.port)
        self.assertEqual(server._ws_server.sockets[0].getsockname()[1], server.port)

    async def _lan_only_at_a_held_port(
        self, server: RemoteAccessServer, lan_ip: str,
    ) -> tuple[int, socket.socket]:
        """Listen on *lan_ip* alone, at a port whose ``127.0.0.1`` another socket holds.

        Checks that *server* publishes no endpoint then.

        Returns:
            The port and the socket that holds its ``127.0.0.1``.
        """
        for listener in (server._ws_loopback_server, server._ws_server):
            if listener is not None:
                listener.close()
                await listener.wait_closed()
        server._ws_loopback_server = None
        # Another process may hold the LAN half of the picked port: the
        # pair is then picked again.
        for _attempt in range(5):
            holder = socket.socket()
            self.addCleanup(holder.close)
            holder.bind(("127.0.0.1", 0))
            holder.listen(1)
            held = holder.getsockname()[1]
            server.port = held
            try:
                server._ws_server = await server._serve_wss(lan_ip)
            except OSError as e:
                if e.errno != errno.EADDRINUSE:
                    raise
                holder.close()
            else:
                break
        else:
            self.fail(f"another process held {lan_ip} at every picked port")
        await server._bind_loopback_alias_or_repick_port(ephemeral=False)
        self.assertIsNone(server._ws_loopback_server)
        # What ``start_async`` published names the closed port: a fresh
        # daemon in this situation has published nothing yet.
        self.endpoint_file.unlink(missing_ok=True)
        server._write_local_endpoint_file()
        self.assertIsNone(
            local_endpoint.read_endpoint(self.endpoint_file),
            "regression: an endpoint no same-machine client can use was published",
        )
        return held, holder

    async def test_no_loopback_listener_publishes_no_endpoint(self) -> None:
        """A LAN listener whose ``127.0.0.1`` port another process holds
        publishes no local endpoint: a same-machine client dialling the
        LAN address is a non-loopback peer, refused as plaintext and
        never honoured with the token, so the ``ws://LAN:port/ws`` the
        fallback used to publish could only fail.  The watchdog's
        reclaim publishes the loopback endpoint, which then works."""
        lan_ips = sorted(ip for ip in _get_local_ips() if not is_loopback_ip(ip) and ":" not in ip)
        if not lan_ips:
            self.skipTest("no non-loopback IPv4 address on this host")
        server = self._make_server(host=lan_ips[0])
        await server.start_async()
        await self._stop_watchdog(server)
        self._lock_timeout(0.3)
        # Another process may take the loopback port the test frees
        # before the reclaim binds it: the scenario then starts again
        # at a new port.
        for _attempt in range(5):
            held, holder = await self._lan_only_at_a_held_port(server, lan_ips[0])
            # P201-2: the reclaim binds the alias, and its write of the
            # endpoint gives up on a lock that another holds.  The next
            # tick makes the write again: it used to find the alias
            # bound and return, and the daemon stayed unpublished for good.
            with exclusive_file_lock(local_endpoint._lock_path(self.endpoint_file), timeout=30):
                holder.close()
                try:
                    await server._watchdog_reclaim_loopback()
                except TimeoutError:
                    break
            self.assertIsNone(
                server._ws_loopback_server,
                "regression: the alias was bound and its endpoint not written",
            )
        else:
            self.fail("another process took every freed 127.0.0.1 port")
        self.assertIsNotNone(server._ws_loopback_server)
        self.assertIsNone(local_endpoint.read_endpoint(self.endpoint_file))
        await server._watchdog_reclaim_loopback()
        endpoint = local_endpoint.read_endpoint(self.endpoint_file)
        assert endpoint is not None
        self.assertEqual(endpoint.url, f"ws://127.0.0.1:{held}/ws")
        ws = await connect_local(server, open_timeout=5.0)
        await _ping(ws)
        await ws.close()

    async def test_stuck_endpoint_lock_fails_startup_and_rolls_back(self) -> None:
        """A private and a public start both give up on a lock that stays held (P201-9)."""
        self._lock_timeout(1.0)
        self._held(local_endpoint._lock_path(self.endpoint_file))
        for start in (RemoteAccessServer.start_private_async, RemoteAccessServer.start_async):
            with self.subTest(start=start.__name__):
                server = self._make_server()
                with self.assertRaises(TimeoutError):
                    await asyncio.wait_for(start(server), 30)
                self.assertIsNone(
                    server._ws_server, "a failed publication must close the listener",
                )
                self.assertFalse(self.endpoint_file.exists())

    async def test_the_endpoint_lock_is_waited_for_off_the_loop(self) -> None:
        """The loop runs while a start waits for the endpoint lock (P201-9).

        The lock waits up to 30 s here.  Once the start is in the real
        lock wait, the loop itself lets the holder go, and the start then
        publishes: a wait on the loop would hold this test's code until
        the lock gave up, and the start would fail.
        """
        self._lock_timeout(30.0)
        for start in (RemoteAccessServer.start_private_async, RemoteAccessServer.start_async):
            with self.subTest(start=start.__name__):
                release = self._held(local_endpoint._lock_path(self.endpoint_file))
                server = self._make_server()
                entered = threading.Event()
                # The generator under ``@contextmanager``: looked up, it is untyped.
                locking = getattr(local_endpoint._endpoint_lock, "__wrapped__").__code__  # noqa: B009
                with Pause(locking, partial(noted, entered)):
                    starting = asyncio.ensure_future(start(server))
                    self.addAsyncCleanup(_drained, starting)
                    async with asyncio.timeout(30):
                        while not entered.is_set():
                            if starting.done():
                                await starting  # raises what ended it
                                self.fail("the start ended before it waited for the lock")
                            await asyncio.sleep(0.01)
                self.assertFalse(starting.done(), "the start did not wait for the lock")
                release.set()
                await asyncio.wait_for(starting, 30)
                self.assertTrue(self.endpoint_file.exists())
                await server.stop_async()

    async def test_a_private_start_cancelled_in_its_rollback_is_counted_out(self) -> None:
        """A cancel that lands while the rollback removes the endpoint skips none of it (P201-9).

        The removal waits for the lock off the loop.  A start cancelled
        during that wait stayed among the servers of the process that
        listen, with a listener that was closed: the guests were kept
        from its dead port, and the server that stopped last left the
        MCP connections and the talk player to it.
        """
        self._lock_timeout(0.3)
        self._held(local_endpoint._lock_path(self.endpoint_file))
        server = self._make_server()
        # The publication gives up on the lock; the rollback closes the
        # listener and then removes the endpoint, held here at its entry.
        removing = local_endpoint.remove_endpoint_if_owned.__code__
        with Pause(removing, partial(_of_path, self.endpoint_file)) as removal:
            starting = asyncio.ensure_future(server.start_private_async())
            self.addAsyncCleanup(_drained, starting)
            self.assertTrue(
                await asyncio.to_thread(removal.paused.wait, 30),
                "the rollback did not remove the endpoint",
            )
            self.assertIsNone(server._ws_server)
            self.assertFalse(starting.done(), "the rollback did not wait for the endpoint removal")
            starting.cancel()
            await asyncio.sleep(0.1)
            self.assertFalse(starting.done(), "the cancel skipped the rest of the rollback")
            removal.release()
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(starting, 30)
        self.assertNotIn(server, _live_servers)

    async def test_launcher_abort_stops_a_completed_startup(self) -> None:
        private_dir = Path(self.tmpdir) / "private"
        private_dir.mkdir()
        # The server runs on the loop of a thread of its own, which the
        # launcher's abort stops: it is no server of the cleanups.
        server = self._new_server()
        loop = asyncio.new_event_loop()
        thread = threading.Thread(target=loop.run_forever, daemon=True)
        thread.start()
        startup = asyncio.run_coroutine_threadsafe(server.start_private_async(), loop)
        try:
            startup.result(timeout=30)
            self.assertTrue(self.endpoint_file.exists())
            listener = server._ws_server
            assert listener is not None
            sockets = list(listener.sockets)
        finally:
            # The abort runs after startup already completed: cancel() is a
            # no-op, so the listener and endpoint must be torn down anyway.
            await asyncio.to_thread(
                launcher._abort_api_server_startup, loop, thread, server, startup,
                str(private_dir),
            )
        self.assertFalse(thread.is_alive(), "the private loop thread must stop")
        self.assertTrue(loop.is_closed(), "the private loop must be closed")
        self.assertFalse(self.endpoint_file.exists(), "endpoint must be removed")
        self.assertFalse(private_dir.exists(), "the private directory must be removed")
        self.assertIsNone(server._ws_server)
        self.assertEqual([sock.fileno() for sock in sockets], [-1] * len(sockets))

    async def test_close_listeners_removes_endpoint(self) -> None:
        server = self._make_server()
        await server.start_async()
        self.assertTrue(self.endpoint_file.exists())
        server._close_ws_listeners()
        self.assertFalse(self.endpoint_file.exists())

    async def test_cancelled_private_startup_leaves_nothing(self) -> None:
        for delay in (0.0, 0.002, 0.02, 0.1):
            server = self._make_server()
            task = asyncio.ensure_future(server.start_private_async())
            await asyncio.sleep(delay)
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            if not task.cancelled():
                # Startup won the race: a complete daemon, cleaned up below.
                self.assertTrue(self.endpoint_file.exists())
                await server.stop_async()
                continue
            self.assertIsNone(server._ws_server, f"listener left after cancel at {delay}s")
            self.assertFalse(self.endpoint_file.exists(), f"endpoint left after cancel at {delay}s")


class TestStartTakesTheTabsOverOffTheLoop(_ServerBase):
    """P201-9: a start waits for the daemon it replaces off the event loop.

    That daemon holds the lock beside ``tabs.json`` until it has written
    the tabs a last time (up to 30 s).  The wait ran on the event loop,
    which did nothing else meanwhile, an embedder's own tasks included.
    """

    def _held_tabs(self, server: RemoteAccessServer) -> tuple[Path, threading.Event]:
        """Hold the lock of *server*'s tabs on a thread; return its file and what lets it go."""
        registry = server._agent_server.tab_registry
        lock = registry._path.with_name(registry._path.name + ".lock")
        return lock, self._held(lock)

    async def _start_until_the_takeover(self, server: RemoteAccessServer) -> asyncio.Future[None]:
        """Start *server*; return its start once that is in the real takeover of the tabs."""
        entered = threading.Event()
        with Pause(TabRegistry.take_over.__code__, partial(noted, entered)):
            starting = asyncio.ensure_future(server.start_async())
            async with asyncio.timeout(60):
                while not entered.is_set():
                    if starting.done():
                        await starting  # raises what ended it
                        self.fail("the start ended before it took the tabs over")
                    await asyncio.sleep(0.01)
        return starting

    async def test_the_loop_runs_while_the_start_waits_for_the_tabs(self) -> None:
        """The loop itself lets the old daemon go here; a request that came meanwhile waits."""
        server = self._make_server()
        _lock, release = self._held_tabs(server)
        started = time.monotonic()
        starting = await self._start_until_the_takeover(server)
        self.assertLess(time.monotonic() - started, 10, "the takeover held the event loop")
        page = asyncio.ensure_future(
            connect(f"ws://127.0.0.1:{server.port}/ws", compression=None, open_timeout=60),
        )
        await asyncio.sleep(0.5)
        self.assertFalse(page.done(), "a request was answered on the tabs read before the takeover")
        self.assertFalse(starting.done())
        self.assertFalse(self.endpoint_file.exists())

        release.set()
        await asyncio.wait_for(starting, 30)
        await (await asyncio.wait_for(page, 30)).close()
        self.assertTrue(server._agent_server.tab_registry._owned)

    async def test_a_start_cancelled_while_it_waits_gives_the_tabs_back(self) -> None:
        """The cancelled start ends once its takeover has, and holds no lock of the tabs after.

        A worker thread cannot be stopped: one left waiting behind a
        start that had rolled back took the lock when the old daemon let
        go, for a server that was gone, and the next daemon got none.
        """
        server = self._make_server()
        lock, release = self._held_tabs(server)
        starting = await self._start_until_the_takeover(server)
        starting.cancel()
        await asyncio.sleep(0.3)
        self.assertFalse(starting.done(), "the cancelled start left its takeover running")

        release.set()
        with self.assertRaises(asyncio.CancelledError):
            await asyncio.wait_for(starting, 30)
        self.assertIsNone(server._ws_server)
        with exclusive_file_lock(lock, blocking=False) as free:
            self.assertTrue(free, "the cancelled start kept the tabs from the next daemon")


class TestEndpointFileHelpers(TestCase):
    def setUp(self) -> None:
        self.tmp = Path(self.enterContext(
            tempfile.TemporaryDirectory(prefix="kiss-ep-helpers-", ignore_cleanup_errors=True),
        ))
        self.path = self.tmp / "sorcar-local.json"

    def _endpoint(self, url: str = "wss://127.0.0.1:1/ws") -> local_endpoint.LocalEndpoint:
        return local_endpoint.LocalEndpoint(url=url, token="t" * 64, ca=None, pid=1)

    def test_removal_waits_for_the_publication_lock(self) -> None:
        local_endpoint.write_endpoint(self.path, self._endpoint())
        held, release = threading.Event(), threading.Event()
        holder = threading.Thread(
            target=_hold_lock, args=(local_endpoint._lock_path(self.path), held, release),
        )
        holder.start()
        self.addCleanup(_joined, holder)
        self.addCleanup(release.set)
        self.assertTrue(held.wait(30), "the lock holder did not get the lock")
        # While the lock is held the removal gives up on it, file left.
        self.addCleanup(setattr, local_endpoint, "_LOCK_TIMEOUT", local_endpoint._LOCK_TIMEOUT)
        local_endpoint._LOCK_TIMEOUT = 0.3
        with self.assertLogs("kiss.agents.sorcar.local_endpoint", level="WARNING"):
            local_endpoint.remove_endpoint_if_owned(self.path, "t" * 64)
        self.assertTrue(self.path.exists(), "the removal did not wait for the lock holder")
        release.set()
        _joined(holder)
        local_endpoint.remove_endpoint_if_owned(self.path, "t" * 64)
        self.assertFalse(self.path.exists())

    def test_non_websocket_record_is_not_an_endpoint(self) -> None:
        self.path.write_text(json.dumps({
            "url": "http://127.0.0.1:1/ws", "token": "t" * 64, "ca": None, "pid": 1,
        }))
        self.assertIsNone(local_endpoint.read_endpoint(self.path))
        # ``wait`` (the one connection ``daemon_client.run`` opens) reads the
        # same record.  It differs only where Windows cannot open a file that
        # is being replaced, which nothing here brings about without a
        # stand-in for ``open``.
        for wait in (False, True):
            with self.assertRaises(ConnectionError):
                local_endpoint.connect(self.path, open_timeout=2.0, wait=wait)


def _upgrade_only_server(
    tmp: Path,
    drain: threading.Event | None = None,
    drained: queue.SimpleQueue[int] | None = None,
) -> tuple[threading.Thread, int, Path, partial[None]]:
    """A TLS server that completes the WebSocket upgrade and then never reads.

    With *drain*, it reads again once that event is set, to the end of
    the connection, and puts the number of bytes read on *drained*.

    Returns the serving thread, the port, the CA file and the stop event.
    """
    certfile, keyfile, ca_file = make_test_tls(tmp)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(certfile, keyfile)
    ctx.num_tickets = 0
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(4)
    listener.settimeout(0.2)
    port = listener.getsockname()[1]
    stop = threading.Event()
    active: list[socket.socket] = []

    def serve() -> None:
        try:
            while not stop.is_set():
                try:
                    raw, _ = listener.accept()
                except TimeoutError:
                    continue
                # The handshake and the request have 10 s together: a
                # client gone before its upgrade holds the thread no
                # longer.  :func:`_halt` shuts the socket down, which
                # wakes a read or a write that is blocked: through a
                # duplicate, as ``wrap_socket`` detaches *raw*.
                deadline = time.monotonic() + 10
                waker = raw.dup()
                active.append(waker)
                with waker:
                    if stop.is_set():  # halted before the socket was listed
                        raw.close()
                        break
                    raw.settimeout(10)
                    try:
                        tls = ctx.wrap_socket(raw, server_side=True)
                    except OSError:
                        raw.close()
                        continue
                    with tls:
                        request = _upgrade_request(tls, stop, deadline)
                        if request is None:
                            continue
                        key = ""
                        for line in request.decode("latin-1").split("\r\n"):
                            if line.lower().startswith("sec-websocket-key:"):
                                key = line.split(":", 1)[1].strip()
                        accept = base64.b64encode(hashlib.sha1(
                            (key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode(),
                        ).digest()).decode()
                        try:
                            tls.sendall(
                                b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\n"
                                b"Connection: Upgrade\r\nSec-WebSocket-Accept: "
                                + accept.encode() + b"\r\n\r\n",
                            )
                        except OSError:  # the client is gone, or the server halted
                            continue
                        # Never read again: the client's writes pile up.
                        (drain or stop).wait(30)
                        if drained is not None:
                            drained.put(_read_to_the_end(tls))
        finally:
            listener.close()

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    return thread, port, ca_file, partial(_halt, stop, active, drain)


def _halt(
    stop: threading.Event, active: list[socket.socket], drain: threading.Event | None,
) -> None:
    """End an :func:`_upgrade_only_server`: set *stop* and *drain*, wake what its sockets block."""
    stop.set()
    if drain is not None:
        drain.set()
    for raw in active:
        with contextlib.suppress(OSError):  # closed already
            raw.shutdown(socket.SHUT_RDWR)


def _upgrade_request(tls: ssl.SSLSocket, stop: threading.Event, deadline: float) -> bytes | None:
    """Read a client's whole upgrade request from *tls* by *deadline*.

    Returns:
        The request, or ``None`` when the client ended it, sent too
        much, was too slow, or *stop* was set.
    """
    request = b""
    try:
        while b"\r\n\r\n" not in request:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or stop.is_set() or len(request) >= 65536:
                return None
            # In slices that look at *stop*: the shutdown of :func:`_halt`
            # does not wake a read that is blocked on Windows.
            tls.settimeout(min(remaining, 0.1))
            try:
                chunk = tls.recv(4096)
            except TimeoutError:
                continue
            if not chunk:
                return None
            request += chunk
    except OSError:
        return None
    return request


def _read_to_the_end(tls: ssl.SSLSocket) -> int:
    """Read *tls* until the client ends the connection; return the number of bytes read."""
    count = 0
    tls.settimeout(20)
    try:
        while chunk := tls.recv(1 << 20):
            count += len(chunk)
    except OSError:  # a connection ended without a TLS close, or silent for 20 s
        pass
    return count


def _is_the_send_writer(frame_locals: dict[str, object]) -> bool:
    """Pause matcher at ``Thread._delete``: the thread ending is ``send``'s writer."""
    return getattr(frame_locals.get("self"), "name", "") == "sorcar-local-send"


#: A frame too long for its caller to write itself (``send`` starts a writer for it).
_LONG = "l" * (local_endpoint._AT_ONCE_CHARS + 1)

#: Bytes of the header of a client's frame of fewer than 126 bytes.
_HEADER = 6


def _send(ws: SyncClientConnection, text: str, timeout: float, errors: list[BaseException]) -> None:
    """Thread body: ``local_endpoint.send``, its error appended to *errors*."""
    try:
        local_endpoint.send(ws, text, timeout=timeout)
    except BaseException as exc:  # noqa: BLE001 - reported by the test
        errors.append(exc)


class TestConnectLocalClosesAFailedConnection(IsolatedAsyncioTestCase):
    """``connect_local`` closes its connection when the ``auth`` answer is missing or no JSON."""

    async def _closed_after_failure(self, answer: str | None, error: type[Exception]) -> bool:
        """Return whether the daemon saw the client close after ``connect_local`` raised *error*."""
        closed: asyncio.Queue[bool] = asyncio.Queue()

        async def _handler(ws: ServerConnection) -> None:
            await ws.recv()
            if answer is not None:
                await ws.send(answer)
            try:
                await asyncio.wait_for(ws.wait_closed(), 5)
            except TimeoutError:
                closed.put_nowait(False)
                return
            closed.put_nowait(True)

        with tempfile.TemporaryDirectory() as tmp:
            async with fake_daemon(Path(tmp), _handler, answer_auth=False) as path:
                with self.assertRaises(error):
                    await connect_local(path, open_timeout=1)
                return await asyncio.wait_for(closed.get(), 10)

    async def test_an_unanswered_auth_closes_the_connection(self) -> None:
        self.assertTrue(await self._closed_after_failure(None, TimeoutError))

    async def test_a_malformed_auth_answer_closes_the_connection(self) -> None:
        self.assertTrue(await self._closed_after_failure("not json", ValueError))


class TestBoundedSend(TestCase):
    def _serve(
        self,
        drain: threading.Event | None = None,
        drained: queue.SimpleQueue[int] | None = None,
    ) -> SyncClientConnection:
        """Connect through the endpoint file of an :func:`_upgrade_only_server` of this test.

        Each cleanup is registered as its resource is made; the serving
        thread is woken, and seen to end, before its directory goes.
        """
        tmp = Path(self.enterContext(
            tempfile.TemporaryDirectory(prefix="kiss-ep-send-", ignore_cleanup_errors=True),
        ))
        thread, port, ca_file, halt = _upgrade_only_server(tmp, drain, drained)
        self.addCleanup(_joined, thread)
        self.addCleanup(halt)
        if drain is not None:
            self.addCleanup(drain.set)
        path = tmp / "sorcar-local.json"
        local_endpoint.write_endpoint(path, local_endpoint.LocalEndpoint(
            url=f"wss://127.0.0.1:{port}/ws", token="t" * 64, ca=str(ca_file), pid=1,
        ))
        endpoint = local_endpoint.read_endpoint(path)
        assert endpoint is not None
        ws = sync_connect(
            endpoint.url, ssl=local_endpoint.client_ssl_context(endpoint),
            open_timeout=5.0, compression=None,
        )
        self.addCleanup(ws.close_socket)
        return ws

    def test_the_stand_in_ends_while_an_upgrade_request_trickles_in(self) -> None:
        """Halted in the middle of a client's slow upgrade request, the stand-in ends at once."""
        tmp = Path(self.enterContext(
            tempfile.TemporaryDirectory(prefix="kiss-ep-send-", ignore_cleanup_errors=True),
        ))
        thread, port, ca_file, halt = _upgrade_only_server(tmp)
        self.addCleanup(_joined, thread)
        self.addCleanup(halt)
        ctx = ssl.create_default_context(cafile=str(ca_file))
        ctx.check_hostname = False
        raw = socket.create_connection(("127.0.0.1", port), timeout=10)
        tls = self.enterContext(ctx.wrap_socket(raw))
        tls.sendall(b"GET /ws HTTP/1.1\r\n")
        time.sleep(0.2)  # the stand-in is now in its read of the request
        halt()
        thread.join(5)
        self.assertFalse(thread.is_alive(), "the stand-in waited on its client after the halt")

    def test_the_stand_in_ends_when_halted_with_an_idle_client(self) -> None:
        """Halted at its read gate, or in its drain, while the client neither writes nor closes."""
        for drain_first in (False, True):
            with self.subTest(drain_first=drain_first):
                tmp = Path(self.enterContext(
                    tempfile.TemporaryDirectory(prefix="kiss-ep-send-", ignore_cleanup_errors=True),
                ))
                drain = threading.Event()
                drained: queue.SimpleQueue[int] = queue.SimpleQueue()
                thread, port, ca_file, halt = _upgrade_only_server(tmp, drain, drained)
                self.addCleanup(_joined, thread)
                self.addCleanup(halt)
                ctx = ssl.create_default_context(cafile=str(ca_file))
                ctx.check_hostname = False
                ws = sync_connect(
                    f"wss://127.0.0.1:{port}/ws", ssl=ctx, open_timeout=5.0, compression=None,
                )
                self.addCleanup(ws.close_socket)
                if drain_first:
                    drain.set()
                    time.sleep(0.2)  # the stand-in is now in its drain
                halt()
                thread.join(5)
                self.assertFalse(thread.is_alive(), "the stand-in waited on its idle client")
                self.assertEqual(drained.get(timeout=5), 0)

    def test_send_times_out_when_the_daemon_stops_reading(self) -> None:
        ws = self._serve()
        with self.assertRaises(ConnectionError):
            local_endpoint.send(ws, "x" * (64 * 1024 * 1024), timeout=1.0)
        ws.close()

    def test_an_interrupted_send_releases_its_blocked_writer(self) -> None:
        """A Stop that lands while ``send`` waits for its writer must still
        close the socket underneath the writer.

        The writer holds the connection's protocol mutex while the
        daemon does not read, so the caller's cleanup ``ws.close()``
        would otherwise wait behind it for good (audit A09).
        """
        self._interrupt_send("call", threading.Thread.join.__code__, 30.0)

    def test_a_send_interrupted_as_its_writer_starts_releases_it(self) -> None:
        """The writer exists once ``Thread.start()`` returns: a Stop there is the same Stop."""
        self._interrupt_send("return", threading.Thread.start.__code__, 30.0)

    def test_a_send_interrupted_after_its_deadline_releases_its_writer(self) -> None:
        """A Stop between the timed-out wait and the timeout's own close of the socket."""
        self._interrupt_send("call", SyncClientConnection.close_socket.__code__, 0.5)

    def test_a_write_that_ended_is_no_timeout_while_its_thread_still_lives(self) -> None:
        """The deadline passes with the frame written and the writer thread not yet gone.

        Before: a writer thread still alive at the deadline was taken
        for a write still blocked: ``send`` closed the socket and
        reported a frame the daemon had as never sent, so a ``run``
        the daemon had started was reported as not started.
        """
        drain = threading.Event()
        drained: queue.SimpleQueue[int] = queue.SimpleQueue()
        ws = self._serve(drain, drained)
        # ``Thread._delete`` is private and untyped: looked up, not named.
        delete = getattr(threading.Thread, "_delete")  # noqa: B009
        with Pause(delete.__code__, _is_the_send_writer) as held:
            local_endpoint.send(ws, _LONG, timeout=0.3)
            self.assertTrue(held.paused.is_set(), "the writer was not held at its exit")
        self.assertIs(ws.protocol.state, State.OPEN)
        drain.set()
        ws.close_socket()
        self.assertGreaterEqual(drained.get(timeout=30), len(_LONG))

    def test_a_write_that_ends_as_the_deadline_closes_the_socket_is_no_timeout(self) -> None:
        """The daemon reads the frame whole between the timed-out wait and the close.

        ``send`` returns: the frame is with the daemon.  The socket is
        closed by then, which the next read reports.  Before:
        ``ConnectionError``, the frame reported as never sent.
        """
        frame = "x" * (64 * 1024 * 1024)
        drain = threading.Event()
        drained: queue.SimpleQueue[int] = queue.SimpleQueue()
        ws = self._serve(drain, drained)
        errors: list[BaseException] = []
        sender = threading.Thread(target=_send, args=(ws, frame, 0.5, errors), daemon=True)
        with Pause(SyncClientConnection.close_socket.__code__, any_call) as held:
            sender.start()
            self.assertTrue(held.paused.wait(30), "the deadline's close was not reached")
            drain.set()  # the daemon reads again: the blocked write ends
            self._join_the_writer()
        sender.join(30)
        self.assertFalse(sender.is_alive())
        self.assertEqual(errors, [])
        with self.assertRaises(ConnectionClosed):
            ws.recv(timeout=5)
        self.assertGreaterEqual(drained.get(timeout=30), len(frame))

    def test_a_write_not_begun_when_the_last_wait_ends_is_a_timeout(self) -> None:
        """The writer gets no core before the deadline, its close and the wait after it are over.

        The frame was not written, and ``send`` says so.  The writer,
        once it runs, finds the socket closed: the daemon reads nothing.
        """
        drain = threading.Event()
        drained: queue.SimpleQueue[int] = queue.SimpleQueue()
        ws = self._serve(drain, drained)
        with Pause(local_endpoint._write.__code__, any_call) as held:
            with self.assertRaisesRegex(
                ConnectionError, f"did not accept a {len(_LONG)}-byte command",
            ):
                local_endpoint.send(ws, _LONG, timeout=0.3)
            self.assertTrue(held.paused.is_set(), "the writer was not held ahead of its write")
        self._join_the_writer()
        drain.set()
        self.assertEqual(drained.get(timeout=30), 0)

    def test_a_short_frame_is_written_by_its_caller(self) -> None:
        """No writer thread for a frame the socket takes at once.

        The thread cost a command more than a daemon on this machine
        takes to answer it.  A writer, held here before its write,
        would end the ``send`` in its timeout.
        """
        drain = threading.Event()
        drained: queue.SimpleQueue[int] = queue.SimpleQueue()
        ws = self._serve(drain, drained)
        with Pause(local_endpoint._write.__code__, any_call) as held:
            local_endpoint.send(ws, "short", timeout=5.0)
            self.assertFalse(held.paused.is_set(), "a writer thread was started")
        self.assertIs(ws.protocol.state, State.OPEN)
        drain.set()
        ws.close_socket()
        self.assertEqual(drained.get(timeout=30), _HEADER + len("short"))

    def test_a_short_frame_for_a_socket_without_room_has_the_deadline_of_a_long_one(self) -> None:
        """The daemon stopped reading and the socket is full: no write on the caller's thread.

        Written there it would wait for the daemon with no deadline.
        """
        drain = threading.Event()
        drained: queue.SimpleQueue[int] = queue.SimpleQueue()
        ws = self._serve(drain, drained)
        # Filled beneath TLS, through a duplicate of the socket's
        # descriptor: the socket's own mode stays as its reader has it.
        with socket.socket(fileno=socket.dup(ws.socket.fileno())) as raw:
            if sys.platform == "win32":
                # Winsock has no MSG_DONTWAIT. It queues a whole write while
                # writable; wait out any delayed acknowledgements before stopping.
                while select.select((), (raw,), (), 0.3)[1]:
                    raw.send(bytes(1024))
            else:
                # Full is a socket that took no write, down to a single byte,
                # three times 0.1 s apart; one refusal is not.  Linux has room
                # for 123 KiB within 0.12 s of it: the acknowledgements of what
                # is under way.  Darwin makes a write of more than is free wait
                # once fewer than 2048 bytes are, and up to 1040 stayed free,
                # which the frame fits in (both measured).  Each write waits
                # 0.1 s at most, by a send timeout of these writes only:
                # MSG_DONTWAIT does not keep a Darwin send from waiting.
                # Darwin stays full for four seconds, the send below needs half
                # of one: TCP's persist timer then sends on what the peer's
                # window still allowed, and that room comes back.
                wait = struct.pack("ll", 0, 100000)
                old = raw.getsockopt(socket.SOL_SOCKET, socket.SO_SNDTIMEO, len(wait))
                raw.setsockopt(socket.SOL_SOCKET, socket.SO_SNDTIMEO, wait)
                try:
                    for size in (1 << 16, 1):
                        refused = 0
                        while refused < 3:
                            try:
                                raw.send(bytes(size))
                            except BlockingIOError:
                                refused += 1
                            else:
                                refused = 0
                finally:
                    raw.setsockopt(socket.SOL_SOCKET, socket.SO_SNDTIMEO, old)
        started = time.monotonic()
        with self.assertRaisesRegex(ConnectionError, "did not accept a 5-byte command"):
            local_endpoint.send(ws, "short", timeout=0.5)
        self.assertLess(time.monotonic() - started, 5.0)

    def test_a_short_frame_does_not_wait_for_another_threads_long_write(self) -> None:
        """A long write that starts as a short frame is about to go out waits for that frame.

        The short frame's caller has seen room in the socket.  A long
        write let in at that moment fills the socket of a daemon that
        does not read and holds the connection's mutex up to its own
        deadline; the short frame, written by its caller with no
        deadline, waited behind it and missed its own.
        """
        drain = threading.Event()
        drained: queue.SimpleQueue[int] = queue.SimpleQueue()
        ws = self._serve(drain, drained)
        short_errors: list[BaseException] = []
        long_errors: list[BaseException] = []
        short = threading.Thread(target=_send, args=(ws, "short", 0.2, short_errors), daemon=True)
        long = threading.Thread(
            target=_send, args=(ws, "l" * (64 << 20), 4.0, long_errors), daemon=True,
        )
        with Pause(SyncClientConnection.send.__code__, any_call) as held:
            short.start()
            self.assertTrue(held.paused.wait(30), "the caller did not write the frame itself")
            long.start()
            time.sleep(0.5)  # time for the long frame's writer to fill the socket, were it let in
            started = time.monotonic()
        short.join(30)
        waited = time.monotonic() - started
        ws.close_socket()  # ends the long write, which no daemon reads
        long.join(30)
        self.assertFalse(short.is_alive() or long.is_alive())
        self.assertEqual(short_errors, [])
        self.assertLess(waited, 1.0)
        self.assertEqual(len(long_errors), 1)
        drain.set()
        self.assertGreaterEqual(drained.get(timeout=30), _HEADER + len("short"))

    def test_a_stop_injected_as_a_short_frame_is_written_is_raised_once_it_is_out(self) -> None:
        """The Stop finds the caller inside the socket's ``send``: it is not raised there.

        Raised there it could leave the connection's mutex held, which
        is why the long write has a thread of its own.  Held back, the
        frame goes out whole and the connection takes the next one.
        """
        drain = threading.Event()
        drained: queue.SimpleQueue[int] = queue.SimpleQueue()
        ws = self._serve(drain, drained)
        errors: list[BaseException] = []
        sender = threading.Thread(target=_send, args=(ws, "short", 5.0, errors), daemon=True)
        with Pause(SyncClientConnection.send.__code__, any_call) as held:
            sender.start()
            self.assertTrue(held.paused.wait(30), "the caller did not write the frame itself")
            assert sender.ident is not None
            tool_interrupt.inject_async_exception(sender.ident, KeyboardInterrupt)
        sender.join(30)
        self.assertFalse(sender.is_alive())
        self.assertEqual([type(error) for error in errors], [KeyboardInterrupt])
        local_endpoint.send(ws, "next", timeout=5.0)
        drain.set()
        ws.close_socket()
        self.assertEqual(drained.get(timeout=30), 2 * _HEADER + len("short") + len("next"))

    def _join_the_writer(self) -> None:
        """Wait for the end of ``send``'s writer thread."""
        for writer in threading.enumerate():
            if writer.name == "sorcar-local-send":
                writer.join(30)
                self.assertFalse(writer.is_alive(), "the write did not end")

    def _interrupt_send(self, at_event: str, at_code: object, timeout: float) -> None:
        """Raise a Stop in ``send`` at *at_event* of *at_code*; nothing may stay blocked."""
        ws = self._serve()
        previous = sys.getprofile()

        def interrupt_the_join(frame: object, event: str, arg: object) -> None:
            # The KeyboardInterrupt of a Stop, delivered the moment the
            # caller's thread reaches that point (no sleeps, no patches).
            if event == at_event and getattr(frame, "f_code", None) is at_code:
                sys.setprofile(previous)
                raise KeyboardInterrupt

        sys.setprofile(interrupt_the_join)
        try:
            with self.assertRaises(KeyboardInterrupt):
                local_endpoint.send(ws, "x" * (64 * 1024 * 1024), timeout=timeout)
        finally:
            sys.setprofile(previous)
        closer = threading.Thread(target=ws.close, daemon=True)
        closer.start()
        closer.join(5.0)
        self.assertFalse(
            closer.is_alive(), "ws.close() hung behind the writer the interrupt abandoned",
        )
        for writer in threading.enumerate():
            if writer.name == "sorcar-local-send":
                writer.join(5.0)
                self.assertFalse(
                    writer.is_alive(), "the abandoned writer is still blocked on the daemon",
                )
