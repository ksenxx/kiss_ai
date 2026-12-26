# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Audit 2026-10-12 (sorcar-core): ``MachineLink.request`` cannot wedge on a deaf daemon.

The synchronous ``websockets`` client writes with no deadline.
``MachineLink.request`` sent under ``MachineLink._lock``, so a remote
daemon that stopped reading (frozen, suspended, half-open NAT) left the
send blocked for good with the lock held: every later request to that
machine, and the link's close at daemon exit, blocked behind it.  Both
sends now go through ``local_endpoint.send``, which closes the socket
under a write that misses its deadline.

The test runs a REAL TLS server on the loopback that completes the
WebSocket upgrade, admits the link as a daemon does (the handshake of
``machine_channel``, ending in its sealed ``auth_ok``) and then never
reads again, so a large command fills the kernel buffers.  The link
deflates a command before it seals it, so the command is one that
deflating does not shrink.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import os
import re
import shutil
import socket
import ssl
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.sorcar import machine_channel
from kiss.agents.sorcar.machines import Machine, MachineError, MachineLink
from kiss.core import pqc
from kiss.tests.local_ws import make_test_tls

_AUTH_OK = '{"type": "auth_ok"}'
_PAD_BYTES = 12 * 1024 * 1024
"""Random bytes in the command's pad: sealed, far more than the kernel buffers of a socket hold."""


def _read_exactly(tls: ssl.SSLSocket, n: int) -> bytes:
    data = b""
    while len(data) < n:
        chunk = tls.recv(n - len(data))
        if not chunk:
            raise ConnectionError("client went away")
        data += chunk
    return data


def _read_client_frame(tls: ssl.SSLSocket) -> bytes:
    """Read one (masked) client frame and return its payload."""
    header = _read_exactly(tls, 2)
    length = header[1] & 0x7F
    if length == 126:
        length = int.from_bytes(_read_exactly(tls, 2), "big")
    elif length == 127:
        length = int.from_bytes(_read_exactly(tls, 8), "big")
    mask = _read_exactly(tls, 4)
    payload = _read_exactly(tls, length)
    return bytes(byte ^ mask[i % 4] for i, byte in enumerate(payload))


def _server_frame(first_byte: int, payload: bytes) -> bytes:
    """Return *payload* as one server frame (``0x81`` a whole text, ``0x82`` a whole binary)."""
    if len(payload) < 126:
        return bytes([first_byte, len(payload)]) + payload
    return bytes([first_byte, 126]) + len(payload).to_bytes(2, "big") + payload


def _admit(tls: ssl.SSLSocket, key: pqc.SignKey) -> bytes:
    """Run the daemon's end of the link's handshake with the machine that dialled *tls*.

    Returns:
        The frame that admits the machine (the sealed ``auth_ok``), for
        the caller to send, alone or with what follows it.
    """
    hello = machine_channel.Hello.parse(json.loads(_read_client_frame(tls))["machine"])
    answer, session = machine_channel.answer(hello, key)
    tls.sendall(_server_frame(0x81, json.dumps(answer).encode()))
    _read_client_frame(tls)  # the machine's finish: this stand-in admits whoever dials
    return _server_frame(0x82, session.channel(client=False).seal(_AUTH_OK))


def _admit_then_stop_reading(
    raw: socket.socket, ctx: ssl.SSLContext, sign_key: pqc.SignKey, stop: threading.Event,
) -> None:
    """Serve the connection *raw*: the upgrade, the link's handshake, then no read until *stop*.

    The server's teardown shuts the socket down, which ends a read still under way here.
    """
    raw.settimeout(10.0)  # a peer that stalls mid-handshake cannot keep this thread
    try:
        _upgrade_and_admit(raw, ctx, sign_key, stop)
    except OSError:
        if not stop.is_set():
            raise


def _upgrade_and_admit(
    raw: socket.socket, ctx: ssl.SSLContext, sign_key: pqc.SignKey, stop: threading.Event,
) -> None:
    """The body of :func:`_admit_then_stop_reading`."""
    with ctx.wrap_socket(raw, server_side=True) as tls:
        request = b""
        while b"\r\n\r\n" not in request:
            chunk = tls.recv(4096)
            if not chunk:
                break
            request += chunk
        key = ""
        for line in request.decode("latin-1").split("\r\n"):
            if line.lower().startswith("sec-websocket-key:"):
                key = line.split(":", 1)[1].strip()
        accept = base64.b64encode(
            hashlib.sha1(
                (key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode(),
            ).digest()
        ).decode()
        tls.sendall(
            b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\n"
            b"Connection: Upgrade\r\nSec-WebSocket-Accept: "
            + accept.encode()
            + b"\r\n\r\n",
        )
        tls.sendall(_admit(tls, sign_key))
        # Never read again: the client's writes pile up.
        stop.wait(60)


def _request_then_close(link: MachineLink, outcome: list[object]) -> None:
    """Send one request on *link*, then close it; record the error and both durations.

    Run on a thread other than the one whose request failed: the link's
    lock is re-entrant, so an acquisition that request leaked would
    admit its own thread again and block every other.
    """
    started = time.monotonic()
    try:
        link.request({"type": "history"}, "history", timeout=2.0)
    except MachineError as exc:
        outcome.append(exc)
    outcome.append(time.monotonic() - started)
    started = time.monotonic()
    link.close()
    outcome.append(time.monotonic() - started)


def _auth_ok_then_deaf_server(
    tmp: Path, sign_key: pqc.SignKey,
) -> tuple[threading.Thread, int, Path, threading.Event]:
    """A daemon stand-in, known by *sign_key*, that admits the link and then stops reading.

    Every connection is admitted, each on a thread of its own: a chat
    tab's bind opens two streams at once (the tab's and the machine's
    view stream), and a stand-in that served one connection at a time
    left whichever came second without a TLS handshake, so the bind
    failed as unreachable before anything was written.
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

    def serve() -> None:
        connections: list[threading.Thread] = []
        # A duplicate of each accepted socket: shutting it down ends whatever read its
        # handler is in (the TLS wrapper takes over the original's descriptor).
        controls: list[socket.socket] = []
        try:
            while not stop.is_set():
                try:
                    raw, _ = listener.accept()
                except TimeoutError:
                    continue
                controls.append(raw.dup())
                connection = threading.Thread(
                    target=_admit_then_stop_reading, args=(raw, ctx, sign_key, stop),
                    name="deaf-daemon-connection", daemon=True,
                )
                try:
                    connection.start()
                except BaseException:
                    raw.close()
                    raise
                connections.append(connection)
        finally:
            listener.close()
            for control in controls:
                with contextlib.suppress(OSError):
                    control.shutdown(socket.SHUT_RDWR)
                control.close()
            for connection in connections:
                connection.join(5)

    thread = threading.Thread(target=serve, name="deaf-daemon", daemon=True)
    thread.start()
    return thread, port, ca_file, stop


def test_request_to_a_daemon_that_stopped_reading_fails_in_time_and_frees_the_link() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="kiss-deaf-link-"))
    sign_key = pqc.new_sign_key()
    thread, port, ca_file, stop = _auth_ok_then_deaf_server(tmp, sign_key)
    link = MachineLink(
        Machine(
            name="deaf", url=f"https://127.0.0.1:{port}",
            key=machine_channel.encoded(sign_key.public),
        ),
        cert_file=ca_file,
    )
    pad = base64.b64encode(os.urandom(_PAD_BYTES)).decode()
    try:
        started = time.monotonic()
        # The write is what fails: the command never went out whole.
        with pytest.raises(MachineError, match="did not answer: .* did not accept"):
            link.request({"type": "history", "pad": pad}, "history", timeout=2.0)
        assert time.monotonic() - started < 10.0
        # The lock is free again: from another thread the next request fails
        # fast (backoff, same error) and the close does not block.
        outcome: list[Any] = []
        other = threading.Thread(target=_request_then_close, args=(link, outcome), daemon=True)
        other.start()
        other.join(10)
        assert not other.is_alive(), "the failed request left the link's lock held"
        error, request_s, close_s = outcome
        assert isinstance(error, MachineError)
        assert re.search("did not answer: .* did not accept", str(error)), error
        assert request_s < 1.0
        assert close_s < 1.0
    finally:
        link.close()
        stop.set()
        thread.join(5)
        shutil.rmtree(tmp, ignore_errors=True)
