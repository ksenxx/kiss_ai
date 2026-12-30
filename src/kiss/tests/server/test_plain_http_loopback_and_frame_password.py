"""E2E: one port speaks plain HTTP to loopback and TLS to everyone; a
browser on the daemon's own machine needs no password; every frame of a
password-authenticated client must carry the password.

Covers, against a live ``RemoteAccessServer`` on ``0.0.0.0``:

* ``http://127.0.0.1:PORT/`` and ``ws://127.0.0.1:PORT/ws`` are served
  without TLS; ``https://`` / ``wss://`` on the same port still work
  (the first byte of each connection decides); a plain-HTTP request
  from a non-loopback peer is refused with 400 before any byte of the
  app is served; a HEAD health check works on both transports.
* The endpoint file names a ``ws://`` URL and local clients connect to
  it without a TLS context; the URL file's ``loopback`` is ``http://``.
* With ``remote_password`` configured, a DIRECT loopback peer (no
  forwarded client IP) is admitted on its ``auth`` frame without a
  password, gets no ``local`` privileges, and its later frames need no
  password either (a ``password`` key it sends is dropped unread); a
  loopback peer carrying ``Cf-Connecting-Ip`` / ``X-Forwarded-For`` (a
  cloudflared visitor) and a LAN peer still need the password; a
  ``local_only`` daemon still refuses a loopback browser.
* For a password-authenticated (forwarded) client the ``auth`` frame is
  checked against the stored password; a later frame without the
  password (or with a wrong one) is answered with ``error`` /
  ``auth_failed`` and the socket is closed; a frame with the password
  is served.  Rotating the password on disk shuts an authenticated
  session out at its next command.
* ``configData`` carries ``remote_password`` (the Settings panel shows
  it read-only) and ``saveConfig`` cannot change it.  (The browser side
  — ``ws://`` on an ``http:`` page, the password repeated in every
  frame — is covered by ``webapp/test/transportFramePassword.test.js``.)
* A local-token client whose upgrade request has neither ``User-Agent``
  nor ``Origin`` (the retired VS Code extension's hand-written client)
  is sent a ``notice`` pointing at the web app after ``auth_ok``; the
  ``websockets`` client (which sends ``User-Agent``) is not.

Unreachable branch (documented, not mocked): a peer that connects and
sends nothing for ``_SNIFF_TIMEOUT_SECONDS`` (10 s) is dropped; the
suite does not wait that long.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import socket
import ssl
import struct
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from asyncio.selector_events import BaseSelectorEventLoop
from functools import partial
from pathlib import Path
from typing import Any
from unittest import IsolatedAsyncioTestCase

from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed
from websockets.typing import Origin

from kiss.agents.sorcar import local_endpoint
from kiss.core.brand import PRODUCT_NAME
from kiss.core.remote_password import generate_password
from kiss.core.user_config import CONFIG_PATH, load_config, save_config
from kiss.server.http_speed import GzipCache
from kiss.server.web_server import RemoteAccessServer, _build_html
from kiss.tests.conftest import posix_only
from kiss.tests.server.conftest import find_free_port, lan_ip, no_verify_ssl
from kiss.tests.server.pause import Pause, any_call, noted_on

AUTH_OK = {"type": "auth_ok", "local": False, "echoesGeneration": True}
"""The daemon's ``auth_ok`` to a password or loopback client (``sorcar._auth_ok``)."""
AUTH_OK_LOCAL = {"type": "auth_ok", "local": True, "echoesGeneration": True}
"""The daemon's ``auth_ok`` to a client with the local token."""


def _unpark(held: int, fifo: Path, parked: Path) -> None:
    """Let go of the reader parked on *fifo*; with none parked (*held* < 0),
    move the FIFO out of a later reader's reach, then let go of one that got in."""
    if held >= 0:
        os.close(held)
        return
    with contextlib.suppress(OSError):
        os.rename(fifo, parked)
        os.close(os.open(parked, os.O_WRONLY | os.O_NONBLOCK))


def _note_thread(threads: list[threading.Thread], _frame_locals: dict[str, Any]) -> bool:
    """Note the calling thread and let it go on: a *matching* of :class:`Pause`."""
    threads.append(threading.current_thread())
    return False


def _set_env(name: str, value: str | None) -> None:
    """Set the environment variable *name* to *value*; ``None`` removes it."""
    if value is None:
        os.environ.pop(name, None)
    else:
        os.environ[name] = value


class _ServerCase(IsolatedAsyncioTestCase):
    password = ""

    async def asyncSetUp(self) -> None:
        self._port = find_free_port()
        self._orig_config = CONFIG_PATH.read_text() if CONFIG_PATH.exists() else None
        save_config({"remote_password": self.password})
        # Removed after asyncTearDown has stopped the daemon.
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self._endpoint_file = root / "sorcar-local.json"
        (root / "work").mkdir()
        self._server = RemoteAccessServer(
            host="0.0.0.0", port=self._port, work_dir=str(root / "work"),
            use_tunnel=False, local_endpoint_file=self._endpoint_file,
        )
        await self._server.start_async()

    async def asyncTearDown(self) -> None:
        try:
            await self._server.stop_async()
        finally:
            if self._orig_config is not None:
                CONFIG_PATH.write_text(self._orig_config)
            elif CONFIG_PATH.exists():
                CONFIG_PATH.unlink()

    def _get(self, url: str) -> tuple[int, bytes]:
        try:
            with urllib.request.urlopen(url, context=no_verify_ssl(), timeout=10) as resp:
                return int(resp.status), resp.read()
        except urllib.error.HTTPError as exc:
            return int(exc.code), exc.read()

    def _raw(self, host: str, request: bytes, tls: bool) -> bytes:
        with socket.create_connection((host, self._port), 10) as raw:
            if not tls:
                raw.sendall(request)
                return raw.recv(4096)
            with no_verify_ssl().wrap_socket(raw, server_hostname=host) as sock:
                sock.sendall(request)
                return sock.recv(4096)

    async def _recv(self, ws: Any) -> dict[str, Any]:
        """The next frame that is not one of the daemon's unsolicited broadcasts.

        Those are ``update_available``, the watchdog's ``heartbeat``
        (every 15 s, to every registered socket) and ``seaCommands``,
        the SEA command list sent when the registry's watcher ends a
        rescan that changed it: its first one included, which on a
        loaded machine is after the test's client connected.
        """
        while True:
            reply = dict(json.loads(await asyncio.wait_for(ws.recv(), timeout=10)))
            if reply["type"] not in ("update_available", "heartbeat", "seaCommands"):
                return reply

    def _token(self) -> str:
        endpoint = local_endpoint.read_endpoint(self._endpoint_file)
        assert endpoint is not None
        return endpoint.token


class TestPlainHttpLoopback(_ServerCase):
    """The listener serves plain HTTP on loopback and TLS everywhere."""

    async def test_plain_and_tls_on_one_port(self) -> None:
        """GET / works over http:// and https:// at the same port."""
        for scheme in ("http", "https"):
            status, body = await asyncio.to_thread(
                self._get, f"{scheme}://127.0.0.1:{self._port}/",
            )
            self.assertEqual(status, 200, scheme)
            self.assertIn(b"<html", body.lower(), scheme)

    async def test_empty_password_loopback_refuses_other_port_origin(self) -> None:
        """With no password, a page on another localhost port is a foreign page."""
        for origin in (
            Origin(f"http://127.0.0.1:{self._port + 1}"),
            Origin(f"http://localhost:{self._port + 1}"),
        ):
            async with connect(f"ws://127.0.0.1:{self._port}/ws", origin=origin) as ws:
                await ws.send(json.dumps({"type": "auth", "password": ""}))
                reply = await self._recv(ws)
                self.assertNotEqual(reply["type"], "auth_ok", reply)

    async def test_own_https_origin_admitted_as_loopback_not_foreign(self) -> None:
        """The daemon also serves TLS on its port: its own https page is not foreign.

        With no password set, the page at ``https://127.0.0.1:<port>`` is admitted as
        ``loopback`` (``local: false``), never ``local: true``, and holds no local
        terminal or out-of-workspace file capability; a page on another port with
        ``https`` is still refused.
        """
        origin = Origin(f"https://127.0.0.1:{self._port}")
        async with connect(
            f"wss://127.0.0.1:{self._port}/ws", origin=origin, ssl=no_verify_ssl(),
        ) as ws:
            await ws.send(json.dumps({"type": "auth", "password": ""}))
            reply = await self._recv(ws)
            self.assertEqual(reply.get("type"), "auth_ok", reply)
            self.assertIs(reply.get("local"), False, reply)
            await ws.send(json.dumps({
                "type": "terminalOpen", "tab_id": "https-t", "cols": 80, "rows": 24,
            }))
            self.assertEqual((await self._recv(ws))["type"], "terminalError")
            await ws.send(json.dumps({
                "type": "openFile", "path": str(self._endpoint_file), "token": "ep",
            }))
            ep_reply = await self._recv(ws)
            self.assertTrue(ep_reply.get("error"), ep_reply)
            self.assertNotIn(self._token(), json.dumps(ep_reply))
        other = Origin(f"https://127.0.0.1:{self._port + 1}")
        async with connect(
            f"wss://127.0.0.1:{self._port}/ws", origin=other, ssl=no_verify_ssl(),
        ) as ws:
            await ws.send(json.dumps({"type": "auth", "password": ""}))
            reply = await self._recv(ws)
            self.assertNotEqual(reply["type"], "auth_ok", reply)

        async with connect(
            f"wss://127.0.0.1:{self._port}/ws",
            origin=Origin("http://127.0.0.1:notaport"),
            ssl=no_verify_ssl(),
        ) as ws_bad_port:
            await ws_bad_port.send(json.dumps({"type": "auth", "password": ""}))
            bad_port = await self._recv(ws_bad_port)
            assert bad_port.get("code") == "localhost_only", bad_port

    async def test_head_health_check_on_both_transports(self) -> None:
        """Cloudflared's HEAD probe is answered with 200 plain or TLS."""
        head = b"HEAD / HTTP/1.1\r\nHost: kiss\r\n\r\n"
        for tls in (False, True):
            reply = await asyncio.to_thread(self._raw, "127.0.0.1", head, tls)
            self.assertTrue(reply.startswith(b"HTTP/1.1 200"), (tls, reply))

    async def test_tls_request_and_close_notify_in_one_write(self) -> None:
        """TLS 1.3 may deliver the request and the EOF right behind the handshake.

        Both then reach the connection before ``_sniff`` has handed the
        transport to websockets; they must be replayed in order, so the
        HEAD is still answered.
        """
        reply = await asyncio.to_thread(self._tls_head_then_close_notify, "127.0.0.1")
        self.assertTrue(reply.startswith(b"HTTP/1.1 200"), reply)

    def _tls_head_then_close_notify(self, host: str) -> bytes:
        incoming, outgoing = ssl.MemoryBIO(), ssl.MemoryBIO()
        tls = no_verify_ssl().wrap_bio(incoming, outgoing, server_hostname=host)
        with socket.create_connection((host, self._port), 10) as raw:
            while True:
                try:
                    tls.do_handshake()
                    break
                except ssl.SSLWantReadError:
                    raw.sendall(outgoing.read())
                    incoming.write(raw.recv(65536) or self.fail("closed in the TLS handshake"))
            # The client's Finished is still in ``outgoing``: send it, the
            # request and the close_notify as one TCP write.
            tls.write(b"HEAD / HTTP/1.1\r\nHost: kiss\r\n\r\n")
            with contextlib.suppress(ssl.SSLWantReadError):
                tls.unwrap()
            raw.sendall(outgoing.read())
            reply = b""
            while b"\r\n\r\n" not in reply:
                data = raw.recv(65536)
                if not data:
                    return reply
                incoming.write(data)
                while True:
                    try:
                        chunk = tls.read(65536)
                    except ssl.SSLWantReadError:
                        break  # the record is incomplete: read more of the socket
                    except ssl.SSLZeroReturnError:
                        return reply  # the server's close_notify
                    if not chunk:
                        return reply
                    reply += chunk
            return reply

    def _note_refusal(self, record: logging.LogRecord) -> bool:
        """Logging filter of the daemon's logger: sets ``_refused`` at a "Refusing ..." line."""
        if "Refusing" in record.getMessage():
            self._refused.set()
        return True

    @posix_only("the test injects a TCP reset during an in-memory TLS handshake")
    async def test_a_client_gone_behind_its_request_is_not_logged_as_remote(self) -> None:
        """A loopback TLS client that reset its connection was logged as a non-localhost peer."""
        loop = asyncio.get_running_loop()
        incoming, outgoing = ssl.MemoryBIO(), ssl.MemoryBIO()
        tls = no_verify_ssl().wrap_bio(incoming, outgoing, server_hostname="127.0.0.1")
        raw = socket.create_connection(("127.0.0.1", self._port), 10)
        self.addCleanup(raw.close)
        raw.setblocking(False)
        async with asyncio.timeout(10):
            while True:
                try:
                    tls.do_handshake()
                    break
                except ssl.SSLWantReadError:
                    await loop.sock_sendall(raw, outgoing.read())
                    incoming.write(await loop.sock_recv(raw, 65536) or self.fail("TLS closed"))
        tls.write(b"GET / HTTP/1.1\r\nHost: kiss\r\n\r\n")
        logger = logging.getLogger("kiss.server.web_server")
        self._refused = asyncio.Event()
        logger.addFilter(self._note_refusal)
        self.addCleanup(logger.removeFilter, self._note_refusal)
        with self.assertLogs(logger, "DEBUG") as logs:
            # One write (Finished + request) and a reset before the server's loop runs.
            data = outgoing.read()
            self.assertEqual(raw.send(data), len(data))
            raw.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
            raw.close()
            await asyncio.wait_for(self._refused.wait(), 10)
        refusals = [r.getMessage() for r in logs.records if "Refusing" in r.getMessage()]
        self.assertEqual(refusals, ["Refusing a request whose client has gone"])

    def _handlers(self) -> list[Any]:
        """The connections in their opening handshake or their handler, on both listeners."""
        servers = (self._server._ws_server, self._server._ws_loopback_server)
        return [c for s in servers if s is not None for c in s.handlers]

    def _leave(self, raw: socket.socket, graceful: bool) -> None:
        """End the client side of *raw*: a FIN when *graceful*, else a reset."""
        if graceful:
            raw.shutdown(socket.SHUT_WR)
        else:
            raw.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
            raw.close()

    async def _leave_a_page_load(
        self, headers: bytes = b"", *, graceful: bool = False, stage: str = "render",
    ) -> None:
        """Ask for the page, leave before it is answered, and check that nothing is logged.

        Finishing the answer made ``websockets`` log two errors: the
        connection it wrote to was closed already.  The render parks
        on a FIFO (the bundled tricks: a writer opens once a reader
        waits); the client then leaves with a FIN (*graceful*) or a
        reset, at *stage*: ``"render"`` while the render is parked,
        ``"gzip"`` while the rendered page's compression is held in
        its thread, ``"ready"`` with the loop held from the render's
        release until the render's result is queued on it, ahead of
        the leaving, which then reaches the daemon one step of the
        handshake later.
        """
        fifo = Path(self.enterContext(tempfile.TemporaryDirectory())) / "INJECTIONS.md"
        parked = fifo.with_name("parked")
        os.mkfifo(fifo)
        self.addCleanup(_set_env, "KISS_INJECTIONS_PATH", os.environ.get("KISS_INJECTIONS_PATH"))
        os.environ["KISS_INJECTIONS_PATH"] = str(fifo)
        loop = asyncio.get_running_loop()
        raw = socket.create_connection(("127.0.0.1", self._port), 10)
        self.addCleanup(raw.close)
        render_threads: list[threading.Thread] = []
        held, deadline = -1, loop.time() + 30
        with self.assertNoLogs("websockets.server", "ERROR"):
            try:
                with Pause(_build_html.__code__, partial(_note_thread, render_threads)):
                    raw.sendall(b"GET / HTTP/1.1\r\nHost: kiss\r\n" + headers + b"\r\n")
                    while held < 0:
                        self.assertLess(loop.time(), deadline, "the page was never rendered")
                        try:
                            held = os.open(fifo, os.O_WRONLY | os.O_NONBLOCK)
                        except OSError:
                            await asyncio.sleep(0.02)
                os.rename(fifo, parked)
                (connection,) = self._handlers()
                (render_thread,) = render_threads
                if stage == "ready":
                    queued = threading.Event()
                    write_to_self = vars(BaseSelectorEventLoop)["_write_to_self"].__code__
                    with Pause(write_to_self, partial(noted_on, render_thread, queued)):
                        os.close(held)
                        held = -1
                        self._leave(raw, graceful)
                        # Blocks the loop: the render's call_soon_threadsafe wakes it.
                        self.assertTrue(queued.wait(10), "the render never finished")
                elif stage == "gzip":
                    with Pause(GzipCache.compress.__code__, any_call) as gzip:
                        os.close(held)
                        held = -1
                        self.assertTrue(await asyncio.to_thread(gzip.paused.wait, 10))
                        self._leave(raw, graceful)
                        await asyncio.wait_for(
                            asyncio.shield(connection.connection_lost_waiter), 10,
                        )
                else:
                    self._leave(raw, graceful)
                    await asyncio.wait_for(asyncio.shield(connection.connection_lost_waiter), 10)
            finally:
                _unpark(held, fifo, parked)
            while self._handlers():
                self.assertLess(loop.time(), deadline, "the handshake never ended")
                await asyncio.sleep(0.02)
        status, _body = await asyncio.to_thread(self._get, f"http://127.0.0.1:{self._port}/")
        self.assertEqual(status, 200)

    @unittest.skipUnless(hasattr(os, "mkfifo"), "the hold is a FIFO")
    async def test_a_client_gone_while_its_page_renders_is_not_answered(self) -> None:
        """The handshake of a client that reset its connection during the render ends there."""
        await self._leave_a_page_load()

    @unittest.skipUnless(hasattr(os, "mkfifo"), "the hold is a FIFO")
    async def test_a_client_gone_while_its_page_is_compressed_is_not_answered(self) -> None:
        """The reset reaches the daemon after the render, while the gzip runs in its thread."""
        await self._leave_a_page_load(b"Accept-Encoding: gzip\r\n", stage="gzip")

    @unittest.skipUnless(hasattr(os, "mkfifo"), "the hold is a FIFO")
    async def test_a_client_that_closed_as_its_page_was_ready_is_not_answered(self) -> None:
        """A FIN ends it too: ``websockets``' side is closed a loop turn before the loss."""
        await self._leave_a_page_load(graceful=True, stage="ready")

    async def test_plain_http_from_lan_peer_is_refused(self) -> None:
        """A non-loopback peer gets 400 before the app is served in the clear."""
        ip = lan_ip()
        if ip is None:
            self.skipTest("machine has no non-loopback interface")
        reply = await asyncio.to_thread(
            self._raw, ip, b"GET / HTTP/1.1\r\nHost: kiss\r\n\r\n", False,
        )
        self.assertTrue(reply.startswith(b"HTTP/1.1 400"), reply)
        self.assertIn(b"use https://", reply)
        # TLS from the same peer is served (no password: 403 is the gate).
        status, _ = await asyncio.to_thread(self._get, f"https://{ip}:{self._port}/")
        self.assertEqual(status, 403)

    async def test_urls_and_endpoint_file_are_plain(self) -> None:
        """loopbackUrl is http:// and local clients use ws:// with no TLS."""
        self.assertEqual(self._server._loopback_url, f"http://127.0.0.1:{self._port}")
        endpoint = local_endpoint.read_endpoint(self._endpoint_file)
        assert endpoint is not None
        self.assertEqual(endpoint.url, f"ws://127.0.0.1:{self._port}/ws")
        self.assertIsNone(local_endpoint.client_ssl_context(endpoint))
        async with connect(endpoint.url) as ws:
            await ws.send(json.dumps({"type": "auth", "token": endpoint.token}))
            reply = await self._recv(ws)
        self.assertEqual(reply, AUTH_OK_LOCAL)
        # A legacy wss:// endpoint keeps a TLS context; junk is refused.
        wss = local_endpoint.LocalEndpoint(
            url=f"wss://127.0.0.1:{self._port}/ws", token="t", ca=None, pid=0,
        )
        self.assertIsNotNone(local_endpoint.client_ssl_context(wss))
        junk = self._endpoint_file.with_name("junk.json")
        junk.write_text(json.dumps({"url": "https://x/ws", "token": "t"}))
        self.assertIsNone(local_endpoint.read_endpoint(junk))

    async def test_empty_password_loopback_browser_is_served(self) -> None:
        """With no password set, a loopback browser authenticates with "" and bare frames pass."""
        async with connect(f"ws://127.0.0.1:{self._port}/ws") as ws:
            await ws.send(json.dumps({"type": "auth", "password": ""}))
            self.assertEqual(await self._recv(ws), AUTH_OK)
            await ws.send(json.dumps({"type": "ping"}))
            self.assertEqual((await self._recv(ws))["type"], "pong")

    async def test_empty_password_page_of_another_site_is_refused(self) -> None:
        """With no password set, another site's page in this machine's browser is not admitted.

        The same-origin policy does not bind a WebSocket: any page the
        browser shows may open one to 127.0.0.1, naming its site as
        ``Origin``.  The local token is a secret no page has, so a
        client that sends it is admitted whatever its origin.
        """
        url = f"ws://127.0.0.1:{self._port}/ws"
        for origin in ("https://evil.example", f"http://evil.example:{self._port}", "null"):
            async with connect(url, origin=Origin(origin)) as ws:
                await ws.send(json.dumps({"type": "auth", "password": ""}))
                self.assertEqual((await self._recv(ws)).get("code"), "localhost_only", origin)
            async with connect(url, origin=Origin(origin)) as ws:
                await ws.send(json.dumps({"type": "auth", "token": self._token()}))
                self.assertEqual(await self._recv(ws), AUTH_OK_LOCAL, origin)
        # A page that was asked for the password and waits: clearing the password admits it no more.
        save_config({"remote_password": "Correct-Horse-Battery-1"})
        async with connect(url, origin=Origin("https://evil.example")) as ws:
            await ws.send(json.dumps({"type": "auth", "password": ""}))
            self.assertEqual((await self._recv(ws))["type"], "auth_required")
            save_config({"remote_password": ""})
            await ws.send(json.dumps({"type": "auth", "password": ""}))
            self.assertEqual((await self._recv(ws)).get("code"), "localhost_only")


class TestLoopbackNeedsNoPassword(_ServerCase):
    """The web app opened at a loopback address on the daemon's machine needs no password."""

    password = "Correct-Horse-Battery-1"

    def _origin(self, host: str = "127.0.0.1") -> Origin:
        """The ``Origin`` a browser sends for the page served at *host*."""
        return Origin(f"http://{host}:{self._port}")

    async def test_loopback_browser_auth_without_password(self) -> None:
        """``auth`` with "" from the page at 127.0.0.1 gets ``auth_ok`` (not local).

        Bare frames are served.
        """
        async with connect(f"ws://127.0.0.1:{self._port}/ws", origin=self._origin()) as ws:
            await ws.send(json.dumps({"type": "auth", "password": ""}))
            self.assertEqual(await self._recv(ws), AUTH_OK)
            await ws.send(json.dumps({"type": "getConfig"}))
            while (reply := await self._recv(ws))["type"] != "configData":
                pass
            self.assertEqual(reply["config"]["remote_password"], self.password)
            # A stale password the browser still repeats is dropped unread.
            await ws.send(json.dumps({"type": "ping", "password": "stale-wrong"}))
            self.assertEqual((await self._recv(ws))["type"], "pong")
        # The page at http://localhost:<port> is the same browser.
        async with connect(
            f"ws://127.0.0.1:{self._port}/ws", origin=self._origin("localhost"),
        ) as ws:
            await ws.send(json.dumps({"type": "auth", "password": ""}))
            self.assertEqual(await self._recv(ws), AUTH_OK)

    async def test_wrong_password_from_loopback_browser_is_still_admitted(self) -> None:
        """What the ``auth`` frame carries is irrelevant for the loopback page (and not counted)."""
        for _ in range(6):  # more than the brute-force lockout allows
            async with connect(f"ws://127.0.0.1:{self._port}/ws", origin=self._origin()) as ws:
                await ws.send(json.dumps({"type": "auth", "password": "wrong"}))
                self.assertEqual(await self._recv(ws), AUTH_OK)

    async def test_loopback_program_and_foreign_page_still_need_the_password(self) -> None:
        """No ``Origin`` (a program on this machine) or a foreign one: password required.

        A foreign ``Origin`` is a proxied page.
        """
        for origin in (None, Origin("https://proxy.example"), Origin("http://10.0.0.5:8787")):
            async with connect(f"ws://127.0.0.1:{self._port}/ws", origin=origin) as ws:
                await ws.send(json.dumps({"type": "auth", "password": ""}))
                self.assertEqual((await self._recv(ws))["type"], "auth_required", origin)
                await ws.send(json.dumps({"type": "auth", "password": self.password}))
                self.assertEqual(await self._recv(ws), AUTH_OK, origin)

    async def test_loopback_origin_requires_matching_port_and_http_scheme(self) -> None:
        """Only a page at this daemon's own http port skips the password."""
        for origin in (
            Origin(f"http://127.0.0.1:{self._port + 1}"),
            Origin(f"http://localhost:{self._port + 1}"),
            Origin(f"https://127.0.0.1:{self._port}"),
        ):
            async with connect(f"ws://127.0.0.1:{self._port}/ws", origin=origin) as ws:
                await ws.send(json.dumps({"type": "auth", "password": ""}))
                self.assertEqual((await self._recv(ws))["type"], "auth_required", origin)
        async with connect(f"ws://127.0.0.1:{self._port}/ws", origin=self._origin()) as ws:
            await ws.send(json.dumps({"type": "auth", "password": ""}))
            self.assertEqual(await self._recv(ws), AUTH_OK)

    async def test_remote_password_client_cannot_escape_workspace_via_work_dir(self) -> None:
        """A `local: false` password session cannot redirect `workDir` outside `work_dir`."""
        outside = Path(self._endpoint_file).parent / "outside"
        outside.mkdir()
        target = outside / "escaped.txt"
        target.write_text("before")
        async with connect(f"ws://127.0.0.1:{self._port}/ws") as ws:
            await ws.send(json.dumps({"type": "auth", "password": self.password}))
            self.assertEqual((await self._recv(ws))["type"], "auth_ok")
            for cmd in (
                {
                    "type": "fsAction", "action": "newFile",
                    "path": str(outside / "new.txt"), "workDir": str(outside),
                },
                {
                    "type": "saveFile", "path": str(target),
                    "content": "after", "workDir": str(outside),
                },
                {
                    "type": "saveFile",
                    "path": str(Path(self._server.work_dir) / ".git" / "config"),
                    "content": "[core]\n\tfsmonitor = true\n",
                },
            ):
                await ws.send(json.dumps(dict(cmd, password=self.password)))
                reply = await self._recv(ws)
                self.assertTrue(reply.get("error") or not reply.get("ok"), reply)
        self.assertFalse((outside / "new.txt").exists())
        self.assertEqual(target.read_text(), "before")

        # openFile, symlink reads and global work_dir changes cannot leave base work_dir.
        work_root = Path(self._server.work_dir).resolve()
        link_inside = work_root / "link_outside.txt"
        link_inside.symlink_to(target)
        async with connect(f"ws://127.0.0.1:{self._port}/ws") as ws:
            await ws.send(json.dumps({"type": "auth", "password": self.password}))
            self.assertEqual((await self._recv(ws))["type"], "auth_ok")

            seq = [0]

            async def rpc(payload: dict) -> dict:
                seq[0] += 1
                tok = f"rpc-{seq[0]}"
                await ws.send(json.dumps(dict(payload, token=tok, password=self.password)))
                deadline = asyncio.get_event_loop().time() + 10
                while asyncio.get_event_loop().time() < deadline:
                    msg = await asyncio.wait_for(ws.recv(), timeout=10)
                    data: dict[str, Any] = json.loads(msg)
                    if data.get("token") == tok:
                        return data
                raise AssertionError(f"Timed out waiting for reply to {payload['type']}")

            async def push(payload: dict) -> None:
                await ws.send(json.dumps(dict(payload, password=self.password)))
                deadline = asyncio.get_event_loop().time() + 5
                while asyncio.get_event_loop().time() < deadline:
                    srv = getattr(self._server, "_agent_server", self._server)
                    if os.path.realpath(srv.work_dir) == os.path.realpath(str(outside)):
                        return
                    await asyncio.sleep(0.05)

            for open_cmd in (
                {"type": "openFile", "path": str(target)},
                {"type": "openFile", "path": str(target), "workDir": str(outside)},
                {"type": "openFile", "path": str(link_inside)},
            ):
                opened = await rpc(open_cmd)
                self.assertTrue(opened.get("error") and not opened.get("content"), opened)

            await push({"type": "setWorkDir", "workDir": str(outside)})
            await push({"type": "saveConfig", "config": {"work_dir": str(outside)}})
            srv = getattr(self._server, "_agent_server", self._server)
            self.assertEqual(
                os.path.realpath(srv.work_dir), os.path.realpath(str(outside)),
            )
            reread = await rpc({"type": "openFile", "path": str(target)})
            self.assertTrue(reread.get("error") and not reread.get("content"), reread)
            landed = outside / "landed.txt"
            saved = await rpc({
                "type": "saveFile", "path": str(landed), "content": "escaped",
            })
            self.assertTrue(not saved.get("ok"), saved)
            self.assertFalse(landed.exists())

    async def test_forwarded_visitor_on_loopback_still_needs_the_password(self) -> None:
        """A relayed visitor arrives on loopback with a forwarded IP: password required.

        Whatever the header says.  A proxy appends the visitor's address
        to the ``X-Forwarded-For`` it is sent, so an earlier hop (and a
        ``Cf-Connecting-Ip`` no Cloudflare edge wrote) is the visitor's
        own text; one naming this machine, or left empty, passed him
        for the browser on it, which needs no password.  So did a
        request with ``X-Forwarded-Host`` and ``X-Forwarded-Proto``
        alone: a Go reverse proxy sets both and drops
        ``X-Forwarded-For`` when it does not know its peer's
        address.  Each case is another visitor: one visitor's wrong
        guesses add up to a lockout.
        """
        for headers in (
            [("Cf-Connecting-Ip", "203.0.113.1")],
            [("X-Forwarded-For", "203.0.113.2")],
            [("X-Forwarded-For", "127.0.0.1, 203.0.113.3")],
            [("X-Forwarded-For", ", 203.0.113.4")],
            [("Cf-Connecting-Ip", "::1")],
            [("X-Forwarded-For", "127.0.0.1"), ("X-Forwarded-For", "203.0.113.5")],
            [("X-Forwarded-Host", "t1.example.test"), ("X-Forwarded-Proto", "https")],
        ):
            async with connect(
                f"ws://127.0.0.1:{self._port}/ws",
                origin=self._origin(),
                additional_headers=headers,
            ) as ws:
                await ws.send(json.dumps({"type": "auth", "password": ""}))
                self.assertEqual((await self._recv(ws))["type"], "auth_required", headers)
                await ws.send(json.dumps({"type": "auth", "password": "wrong"}))
                reply = await self._recv(ws)
                self.assertEqual(reply["type"], "error", headers)
                self.assertEqual(reply["code"], "auth_failed", headers)

    async def test_lan_peer_still_needs_the_password(self) -> None:
        """A non-loopback peer is not a browser on this machine."""
        ip = lan_ip()
        if ip is None:
            self.skipTest("machine has no non-loopback interface")
        async with connect(f"wss://{ip}:{self._port}/ws", ssl=no_verify_ssl()) as ws:
            await ws.send(json.dumps({"type": "auth", "password": ""}))
            self.assertEqual((await self._recv(ws))["type"], "auth_required")
            await ws.send(json.dumps({"type": "auth", "password": self.password}))
            self.assertEqual(await self._recv(ws), AUTH_OK)

    async def test_local_token_still_gets_local_privileges(self) -> None:
        """The token path is unchanged: ``auth_ok`` with ``local: true``."""
        async with connect(f"ws://127.0.0.1:{self._port}/ws") as ws:
            await ws.send(json.dumps({"type": "auth", "token": self._token()}))
            self.assertEqual(await self._recv(ws), AUTH_OK_LOCAL)


class TestLocalOnlyDaemonUnchanged(IsolatedAsyncioTestCase):
    """A ``local_only`` daemon admits token clients only, loopback browser or not."""

    async def test_loopback_browser_is_refused(self) -> None:
        orig = CONFIG_PATH.read_text() if CONFIG_PATH.exists() else None
        save_config({"remote_password": "Correct-Horse-Battery-1"})
        # Removed after the ``finally`` below has stopped the daemon.
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        endpoint_file = root / "sorcar-local.json"
        (root / "work").mkdir()
        server = RemoteAccessServer(
            host="127.0.0.1", port=0, work_dir=str(root / "work"),
            use_tunnel=False, local_endpoint_file=endpoint_file,
        )
        await server.start_private_async()
        try:
            endpoint = local_endpoint.read_endpoint(endpoint_file)
            assert endpoint is not None
            origin = Origin(f"http://127.0.0.1:{server.port}")
            async with connect(endpoint.url, origin=origin) as ws:
                await ws.send(json.dumps({"type": "auth", "password": ""}))
                reply = json.loads(await asyncio.wait_for(ws.recv(), timeout=10))
                self.assertEqual(reply["type"], "error")
                self.assertEqual(reply["code"], "auth_failed")
            async with connect(endpoint.url) as ws:
                await ws.send(json.dumps({"type": "auth", "token": endpoint.token}))
                reply = json.loads(await asyncio.wait_for(ws.recv(), timeout=10))
                self.assertEqual(reply, AUTH_OK_LOCAL)
        finally:
            await server.stop_async()
            if orig is not None:
                CONFIG_PATH.write_text(orig)
            elif CONFIG_PATH.exists():
                CONFIG_PATH.unlink()


class TestVsCodeNotice(_ServerCase):
    """The retired VS Code extension's client is told to use the web app."""

    async def test_token_client_without_user_agent_and_origin_gets_the_notice(self) -> None:
        """No ``User-Agent`` and no ``Origin`` on the upgrade: ``notice`` follows ``auth_ok``."""
        async with connect(
            f"ws://127.0.0.1:{self._port}/ws", user_agent_header=None,
        ) as ws:
            await ws.send(json.dumps({"type": "auth", "token": self._token()}))
            self.assertEqual(await self._recv(ws), AUTH_OK_LOCAL)
            notice = await self._recv(ws)
        self.assertEqual(notice["type"], "notice")
        self.assertEqual(
            notice["text"],
            f"VS Code is no longer supported by {PRODUCT_NAME}. "
            f"Use the web app instead: http://127.0.0.1:{self._port}",
        )

    async def test_other_clients_get_no_notice(self) -> None:
        """A ``User-Agent`` (websockets client), an ``Origin`` (browser) or no token: no notice."""
        url = f"ws://127.0.0.1:{self._port}/ws"
        clients: tuple[dict[str, Any], ...] = (
            {},  # the websockets client's default User-Agent: Python/...
            {"user_agent_header": None, "additional_headers": {"Origin": "http://x"}},
        )
        for kwargs in clients:
            async with connect(url, **kwargs) as ws:
                await ws.send(json.dumps({"type": "auth", "token": self._token()}))
                self.assertEqual(await self._recv(ws), AUTH_OK_LOCAL)
                await ws.send(json.dumps({"type": "ping"}))
                self.assertEqual((await self._recv(ws))["type"], "pong", kwargs)
        # A loopback browser admitted without a token is not the extension.
        async with connect(
            f"ws://127.0.0.1:{self._port}/ws", user_agent_header=None,
            origin=Origin(f"http://127.0.0.1:{self._port}"),
        ) as ws:
            await ws.send(json.dumps({"type": "auth", "password": ""}))
            self.assertEqual(await self._recv(ws), AUTH_OK)
            await ws.send(json.dumps({"type": "ping"}))
            self.assertEqual((await self._recv(ws))["type"], "pong")


class TestFramePassword(_ServerCase):
    """Every frame of a password-authenticated client carries the password.

    The clients here connect from 127.0.0.1 with ``X-Forwarded-For`` set,
    as a cloudflared visitor does, so they are NOT direct loopback peers.
    """

    password = "Correct-Horse-Battery-1"
    _forwarded = {"X-Forwarded-For": "203.0.113.9"}

    async def _authed(self, scheme: str = "ws") -> Any:
        ssl = no_verify_ssl() if scheme == "wss" else None
        ws = await connect(
            f"{scheme}://127.0.0.1:{self._port}/ws", ssl=ssl,
            additional_headers=self._forwarded,
        )
        await ws.send(json.dumps({"type": "auth", "password": self.password}))
        self.assertEqual(await self._recv(ws), AUTH_OK)
        return ws

    async def test_auth_checks_the_stored_password(self) -> None:
        """The password in config.json, as install.sh wrote it, decides the handshake."""
        self.assertEqual(load_config()["remote_password"], self.password)
        async with connect(
            f"wss://127.0.0.1:{self._port}/ws", ssl=no_verify_ssl(),
            additional_headers=self._forwarded,
        ) as ws:
            await ws.send(json.dumps({"type": "auth", "password": "wrong"}))
            self.assertEqual((await self._recv(ws))["type"], "auth_required")
        ws = await self._authed("wss")
        await ws.close()

    async def test_frame_with_password_is_served(self) -> None:
        ws = await self._authed()
        await ws.send(json.dumps({"type": "ping", "password": self.password}))
        self.assertEqual((await self._recv(ws))["type"], "pong")
        await ws.close()

    async def test_frame_without_password_closes_socket(self) -> None:
        for bad in ({}, {"password": "wrong"}, {"password": 42}):
            ws = await self._authed()
            try:
                await ws.send(json.dumps({"type": "ping", **bad}))
                reply = await self._recv(ws)
                self.assertEqual(reply["type"], "error", bad)
                self.assertEqual(reply["code"], "auth_failed", bad)
                # A timeout is no ConnectionClosed: a silent open socket fails.
                with self.assertRaises(ConnectionClosed, msg=bad):
                    await asyncio.wait_for(ws.recv(), timeout=10)
            finally:
                await ws.close()

    async def test_rotated_password_shuts_session_out(self) -> None:
        """install.sh re-run (new password on disk) stops the old session at its next frame."""
        ws = await self._authed()
        await ws.send(json.dumps({"type": "ping", "password": self.password}))
        self.assertEqual((await self._recv(ws))["type"], "pong")
        new_password = generate_password()
        save_config({"remote_password": new_password})
        await ws.send(json.dumps({"type": "ping", "password": self.password}))
        self.assertEqual((await self._recv(ws))["code"], "auth_failed")
        await ws.close()
        self.password = new_password
        ws = await self._authed()
        await ws.send(json.dumps({"type": "ping", "password": new_password}))
        self.assertEqual((await self._recv(ws))["type"], "pong")
        await ws.close()

    async def test_config_carries_the_password_and_save_config_sets_it(self) -> None:
        """configData shows the password; saveConfig with another one stores it.

        The saving session is told the new password
        (``remotePasswordChanged``) and carries on with it; the full
        story is in test_save_config_remote_password.py.
        """
        ws = await self._authed()
        await ws.send(json.dumps({"type": "getConfig", "password": self.password}))
        while (reply := await self._recv(ws))["type"] != "configData":
            pass
        self.assertEqual(reply["config"]["remote_password"], self.password)
        await ws.send(json.dumps({
            "type": "saveConfig", "password": self.password,
            "config": {"remote_password": "Other-Password-2", "max_budget": 7},
        }))
        while (reply := await self._recv(ws))["type"] != "remotePasswordChanged":
            pass
        self.assertEqual(reply["password"], "Other-Password-2")
        while (reply := await self._recv(ws))["type"] != "configData":
            pass
        self.assertEqual(reply["config"]["remote_password"], "Other-Password-2")
        self.assertEqual(reply["config"]["max_budget"], 7)
        self.assertEqual(load_config()["remote_password"], "Other-Password-2")
        while (await self._recv(ws))["type"] != "models":  # the save's last reply
            pass
        await ws.send(json.dumps({"type": "ping", "password": "Other-Password-2"}))
        self.assertEqual((await self._recv(ws))["type"], "pong")
        await ws.close()
