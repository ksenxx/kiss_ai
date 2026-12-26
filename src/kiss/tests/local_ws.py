# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Test-side local client for the daemon's WSS endpoint.

The daemon's local channel is a token-authenticated WebSocket (see
:mod:`kiss.agents.sorcar.local_endpoint`).  Tests that drive a
:class:`~kiss.server.web_server.RemoteAccessServer` as a local client
(a VS Code window) use :func:`open_local_connection`, which reads the
server's endpoint file, connects with the pinned CA, completes the
``auth`` handshake and returns a ``(reader, writer)`` pair with the
newline-delimited surface of ``asyncio.open_unix_connection``:
``writer.write(json_line)`` sends one text frame per line and
``reader.readline()`` returns one event per frame with a trailing
newline (``b""`` once the connection is closed).  Keeping that surface
means a test written against the former Unix socket reads the same.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shutil
import ssl
import tempfile
import threading
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path
from typing import Any

from websockets.asyncio.client import ClientConnection, connect
from websockets.asyncio.server import ServerConnection, serve
from websockets.exceptions import ConnectionClosed

from kiss.agents.sorcar import local_endpoint
from kiss.core import tls_certs

_DEFAULT_MAX_SIZE = 64 * 1024 * 1024


class LocalReader:
    """``StreamReader``-shaped reader over a WebSocket connection."""

    def __init__(self, ws: ClientConnection) -> None:
        self._ws = ws
        self._eof = False

    async def readline(self) -> bytes:
        """Return the next event as ``json + b"\\n"``, or ``b""`` at EOF."""
        if self._eof:
            return b""
        try:
            message = await self._ws.recv()
        except ConnectionClosed:
            self._eof = True
            return b""
        data = message.encode("utf-8") if isinstance(message, str) else bytes(message)
        return data + b"\n"


class LocalWriter:
    """``StreamWriter``-shaped writer over a WebSocket connection.

    Bytes given to :meth:`write` are split on newlines and every
    complete line is sent as one text frame by :meth:`drain` (or by the
    next :meth:`write`, so callers that never await ``drain`` still get
    their frames out).
    """

    def __init__(self, ws: ClientConnection) -> None:
        self._ws = ws
        self._buffer = b""
        self._sends: list[asyncio.Task[None]] = []
        self._closing = False

    def write(self, data: bytes) -> None:
        """Buffer *data*; each complete line is queued as one frame."""
        self._buffer += data
        while b"\n" in self._buffer:
            line, self._buffer = self._buffer.split(b"\n", 1)
            if not line.strip():
                continue
            self._sends.append(asyncio.ensure_future(self._send(line)))

    async def _send(self, line: bytes) -> None:
        try:
            await self._ws.send(line.decode("utf-8"))
        except ConnectionClosed:
            pass

    async def drain(self) -> None:
        """Wait until every queued frame has been handed to the transport."""
        sends, self._sends = self._sends, []
        for task in sends:
            await task

    def close(self) -> None:
        """Start closing the connection (idempotent)."""
        if self._closing:
            return
        self._closing = True
        asyncio.ensure_future(self._ws.close())

    async def wait_closed(self) -> None:
        """Wait for the closing handshake to finish."""
        await self._ws.wait_closed()


def _endpoint_file(server_or_path: Any) -> Path:
    """Accept a server, an endpoint path, or a directory holding one."""
    if isinstance(server_or_path, (str, Path)):
        path = Path(server_or_path)
        return path / local_endpoint.LOCAL_ENDPOINT_FILE if path.is_dir() else path
    return Path(server_or_path._local_endpoint_file)


async def connect_local(
    server_or_path: Any,
    *,
    max_size: int | None = _DEFAULT_MAX_SIZE,
    open_timeout: float = 10.0,
) -> ClientConnection:
    """Connect to the daemon behind *server_or_path* as an authenticated local client.

    Args:
        server_or_path: A ``RemoteAccessServer``, its endpoint file, or
            the directory that holds one.
        max_size: Largest incoming frame accepted.
        open_timeout: Seconds allowed for the handshake and ``auth_ok``.

    Returns:
        The raw ``websockets`` connection, already past ``auth_ok``.

    Raises:
        ConnectionError: When the endpoint file is missing or the daemon
            does not accept the token as local.
        TimeoutError: When the daemon does not answer ``auth`` within
            *open_timeout*.  The connection is closed on every failure.
    """
    path = _endpoint_file(server_or_path)
    endpoint = local_endpoint.read_endpoint(path)
    if endpoint is None:
        raise ConnectionError(f"no daemon endpoint file at {path}")
    ws = await connect(
        endpoint.url,
        ssl=local_endpoint.client_ssl_context(endpoint),
        open_timeout=open_timeout,
        close_timeout=2.0,
        compression=None,
        max_size=max_size,
    )
    try:
        await ws.send(json.dumps({"type": "auth", "token": endpoint.token}))
        reply = json.loads(await asyncio.wait_for(ws.recv(), open_timeout))
        if reply.get("type") != "auth_ok" or not reply.get("local"):
            raise ConnectionError(f"local auth rejected: {reply!r}")
    except BaseException:
        await ws.close()
        raise
    return ws


async def open_local_connection(
    server_or_path: Any,
    *,
    limit: int | None = None,
    open_timeout: float = 10.0,
) -> tuple[LocalReader, LocalWriter]:
    """Open a local connection with a ``(reader, writer)`` line surface.

    Args:
        server_or_path: A ``RemoteAccessServer``, its endpoint file, or
            the directory that holds one.
        limit: Largest incoming frame accepted (the old ``StreamReader``
            ``limit``); ``None`` keeps the 64 MiB daemon frame limit.
        open_timeout: Seconds allowed for the handshake and ``auth_ok``.

    Returns:
        ``(reader, writer)`` speaking newline-delimited JSON.
    """
    ws = await connect_local(
        server_or_path,
        max_size=limit if limit is not None else _DEFAULT_MAX_SIZE,
        open_timeout=open_timeout,
    )
    return LocalReader(ws), LocalWriter(ws)


def _generate_self_signed_cert(
    cert_path: Path,
    key_path: Path,
) -> None:
    """Generate a locally-signed TLS cert/key pair at *cert_path*/*key_path*.

    Creates (or reuses) the machine-local CA beside the certificate
    (``ca.pem`` / ``ca-key.pem`` in ``cert_path.parent``) and issues a
    server certificate signed by it covering ``localhost``, the
    hostname, ``127.0.0.1`` and ``::1`` (see
    :mod:`kiss.core.tls_certs`).  For the test fixtures that build
    throwaway servers; the daemon itself goes through
    ``web_server._create_ssl_context``, which also adds the LAN IPs.

    Args:
        cert_path: Where to write the PEM-encoded certificate.
        key_path: Where to write the PEM-encoded private key.
    """
    ca_cert, ca_key = tls_certs.ensure_local_ca(cert_path.parent)
    tls_certs.issue_server_cert(
        cert_path, key_path, ca_cert, ca_key, *tls_certs.server_cert_names(),
    )


def make_test_tls(tmp_dir: Path) -> tuple[Path, Path, Path]:
    """Issue a throwaway server certificate under *tmp_dir*.

    Returns ``(certfile, keyfile, ca_file)``; the CA beside the
    certificate is what a local client pins.
    """
    certfile, keyfile = tmp_dir / "cert.pem", tmp_dir / "key.pem"
    _generate_self_signed_cert(certfile, keyfile)
    return certfile, keyfile, tmp_dir / "ca.pem"


@contextlib.asynccontextmanager
async def fake_daemon(
    tmp_dir: Path,
    handler: Callable[[ServerConnection], Awaitable[None]],
    *,
    token: str = "test-token",
    answer_auth: bool = True,
    endpoint_file: Path | None = None,
) -> AsyncIterator[Path]:
    """Serve a stand-in daemon over ``wss://`` and yield its endpoint file.

    For tests of the daemon's *clients* (``daemon_client.run``, the
    channel-agent launcher, the active-tasks probe).  Listens on an
    ephemeral loopback port with a certificate from
    :func:`make_test_tls`, writes an endpoint file and, unless
    *answer_auth* is false, consumes the client's ``auth`` frame and
    answers ``auth_ok`` (``local`` true iff the token matches) before
    *handler* runs with the connection.

    Args:
        tmp_dir: Directory for the certificate, CA and endpoint file.
        handler: Coroutine run per authenticated connection.
        token: The local token the endpoint file advertises.
        answer_auth: Whether to handle the ``auth`` frame here.
        endpoint_file: Where to write the endpoint (default
            ``tmp_dir / "sorcar-local.json"``).

    Yields:
        The endpoint file path (pass as ``endpoint_file=`` to clients).
    """
    certfile, keyfile, ca_file = make_test_tls(tmp_dir)
    ssl_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ssl_ctx.load_cert_chain(certfile, keyfile)
    ssl_ctx.num_tickets = 0  # same reason as web_server._create_ssl_context
    path = endpoint_file or tmp_dir / local_endpoint.LOCAL_ENDPOINT_FILE

    async def _serve(ws: ServerConnection) -> None:
        if answer_auth:
            try:
                first = json.loads(await ws.recv())
            except (ConnectionClosed, ValueError):
                return
            ok = isinstance(first, dict) and first.get("type") == "auth"
            local = ok and first.get("token") == token
            if not ok:
                await ws.send(json.dumps({"type": "auth_required"}))
                return
            await ws.send(json.dumps({"type": "auth_ok", "local": local}))
        await handler(ws)

    async with serve(
        _serve, "127.0.0.1", 0, ssl=ssl_ctx, compression=None,
        max_size=_DEFAULT_MAX_SIZE,
    ) as server:
        port = next(iter(server.sockets)).getsockname()[1]
        local_endpoint.write_endpoint(
            path,
            local_endpoint.LocalEndpoint(
                url=f"wss://127.0.0.1:{port}/ws", token=token,
                ca=str(ca_file), pid=os.getpid(),
            ),
        )
        try:
            yield path
        finally:
            server.close(close_connections=True)


class ThreadedFakeDaemon:
    """A :func:`fake_daemon` served on an event loop of its own thread.

    For tests whose client under test (``daemon_client.run``) blocks the
    test thread.  Subclasses implement :meth:`_handle`, and set the
    attributes it reads before calling ``super().__init__``: the server
    is up when the constructor returns.  The thread owns the loop from
    the start: a failed start is re-raised by the constructor after the
    thread ended, and :meth:`close` stops the server, verifies the
    thread ended (the loop is closed on it) and removes the temp dir.
    """

    def __init__(self, prefix: str) -> None:
        """Start serving in a new temp dir named *prefix*; return once it is up."""
        self._dir = Path(tempfile.mkdtemp(prefix=prefix))
        self.endpoint_file = self._dir / "sorcar-local.json"
        self._ready = threading.Event()
        self._error: BaseException | None = None
        self._closed = asyncio.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        try:
            self._loop = asyncio.new_event_loop()
            try:
                self._thread.start()
            except BaseException:
                self._loop.close()
                raise
        except BaseException:  # nothing serves yet: clean up here
            shutil.rmtree(self._dir, ignore_errors=True)
            raise
        try:
            if not self._ready.wait(30) or self._error is not None:
                raise AssertionError("the daemon stand-in never came up") from self._error
        except BaseException:  # also an interrupt of the wait: stop the started thread
            self.close()
            raise

    def _run(self) -> None:
        """Serve on this thread's loop until :meth:`close`, then close the loop here."""
        try:
            self._loop.run_until_complete(self._serve())
        except BaseException as exc:  # noqa: BLE001 -- re-raised by __init__
            self._error = exc
        finally:
            self._ready.set()
            self._loop.close()
            # Also when :meth:`close` gave up waiting for this thread.
            shutil.rmtree(self._dir, ignore_errors=True)

    async def _serve(self) -> None:
        """Keep the stand-in up until :meth:`close`."""
        async with fake_daemon(self._dir, self._handle, endpoint_file=self.endpoint_file):
            self._ready.set()
            await self._closed.wait()

    async def _handle(self, ws: ServerConnection) -> None:
        """Serve one authenticated client connection."""
        raise NotImplementedError

    def close(self) -> None:
        """Stop serving, close every connection and remove the temp dir (idempotent)."""
        try:
            self._loop.call_soon_threadsafe(self._closed.set)
        except RuntimeError:  # the loop already ended (a failed start, a second close)
            pass
        self._thread.join(timeout=30)
        assert not self._thread.is_alive(), "the daemon stand-in did not stop"
        shutil.rmtree(self._dir, ignore_errors=True)
