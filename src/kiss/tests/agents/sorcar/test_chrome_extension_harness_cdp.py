# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The DevTools connection of the extension harness, against a browser that stops reading.

A loopback socket stands where the browser's DevTools endpoint is.  It
answers the WebSocket handshake, answers the first command, takes the
second and the head of a third and reads nothing more: the write of the
third, larger than the socket buffers of both ends, stands still for as
long as the socket lives.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
import socket
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from typing import Any

import pytest
from websockets.exceptions import ConnectionClosed

from kiss.tests.agents.sorcar.chrome_extension_harness import Cdp
from kiss.tests.conftest import IS_WINDOWS

_WEBSOCKET_GUID = b"258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
# What the listener keeps unread of a connection (the accepted socket inherits it).
_RECEIVE_BUFFER = 1 << 16
# More than a sender's socket buffer grows to (4 MiB on Linux) plus that receive buffer.
_BLOB = "x" * (32 << 20)


def _exactly(conn: socket.socket, count: int) -> bytes:
    """The next *count* bytes the client sent on *conn*."""
    data = b""
    while len(data) < count:
        chunk = conn.recv(count - len(data))
        assert chunk, "the client hung up"
        data += chunk
    return data


def _shake_hands(conn: socket.socket) -> None:
    """Answer the opening handshake of the WebSocket client on *conn*."""
    head = b""
    while not head.endswith(b"\r\n\r\n"):
        chunk = conn.recv(65536)
        assert chunk, "the client hung up"
        head += chunk
    key = re.search(rb"Sec-WebSocket-Key: (\S+)", head)
    assert key, head
    accept = base64.b64encode(hashlib.sha1(key[1] + _WEBSOCKET_GUID).digest())
    conn.sendall(
        b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
        b"Sec-WebSocket-Accept: " + accept + b"\r\n\r\n"
    )


def _command(conn: socket.socket) -> dict[str, Any]:
    """The command in the next text frame of the client on *conn* (masked, as a client's are)."""
    length = _exactly(conn, 2)[1] & 0x7F
    if length > 125:
        length = int.from_bytes(_exactly(conn, 2 if length == 126 else 8))
    mask = _exactly(conn, 4)
    payload = _exactly(conn, length)
    command: dict[str, Any] = json.loads(bytes(b ^ mask[i % 4] for i, b in enumerate(payload)))
    return command


def _stalled_browser(
    listener: socket.socket, stalled: threading.Event, release: threading.Event
) -> list[str]:
    """Answer the first command, take the second and the head of a third, then read nothing more.

    *stalled* is set once the third is being written.  The connection
    lives until *release* is set, for 30 seconds at most.  Returns the
    methods of the first two commands.
    """
    conn, _ = listener.accept()
    with closing(conn):
        conn.settimeout(30)
        _shake_hands(conn)
        first = _command(conn)
        reply = json.dumps({"id": first["id"], "result": {"n": 1}}).encode()
        conn.sendall(bytes([0x81, len(reply)]) + reply)
        second = _command(conn)
        _exactly(conn, 14)  # of the third: its header, its length and its mask
        stalled.set()
        release.wait(30)
    return [first["method"], second["method"]]


def _no_event(message: dict[str, Any]) -> None:
    """The browser of this module sends no event."""
    raise AssertionError(f"an event nobody sent: {message}")


def test_a_command_behind_a_write_that_stands_still_is_given_up_at_its_own_deadline() -> None:
    """A frame the browser does not take in time closes the connection for every caller.

    The frame is written outside the lock of the pending replies, each
    write with its caller's deadline.  The fourth command waits for the
    socket behind the write of the third, which the browser does not
    read, and gives up after its one second, not after the third's two
    minutes: the connection is closed, which ends the write of the
    third, fails the second command, still unanswered, and refuses every
    later one.

    Winsock takes a whole frame at once, so on Windows the write of the
    third has ended: the fourth waits behind its bytes, its own write the
    one that stands still, and the third fails as the second does.
    """
    stalled, release = threading.Event(), threading.Event()
    with (
        closing(socket.create_server(("127.0.0.1", 0))) as listener,
        ThreadPoolExecutor(2) as pool,
    ):
        listener.settimeout(30)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, _RECEIVE_BUFFER)
        browser = pool.submit(_stalled_browser, listener, stalled, release)
        try:
            cdp = Cdp(f"ws://127.0.0.1:{listener.getsockname()[1]}", _no_event)
            assert cdp.call("First.command") == {"n": 1}
            second = cdp.post("Second.command")
            third = pool.submit(cdp.post, "Third.command", {"blob": _BLOB}, "", 120.0)
            assert stalled.wait(30), "the third command was never written"
            with pytest.raises(ConnectionError):
                cdp.call("Fourth.command", timeout=1)
            if IS_WINDOWS:
                with pytest.raises(RuntimeError, match="the DevTools connection closed"):
                    third.result(30).result(30)
            else:
                with pytest.raises(ConnectionClosed):
                    third.result(30)
            with pytest.raises(RuntimeError, match="the DevTools connection closed"):
                second.result(30)
            with pytest.raises(RuntimeError, match="the DevTools connection closed"):
                cdp.post("Fifth.command")
        finally:
            release.set()
        assert browser.result(30) == ["First.command", "Second.command"]
