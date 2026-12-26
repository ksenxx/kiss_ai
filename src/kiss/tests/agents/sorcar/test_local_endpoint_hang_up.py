# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""``local_endpoint.connect`` to a peer that hangs up at once raises ``ConnectionError``.

A listener that closes each connection as it accepts it (a daemon on
its way down) makes websockets' client raise ``ConnectionClosedError``
from the opening handshake when the close arrives before the client
has written its upgrade request.  ``_dial`` translated ``OSError``,
``InvalidHandshake`` and ``InvalidURI`` only, so ``connect`` raised an
exception its contract does not name, and ``daemon_client.run`` ended
on it in the middle of its reconnect window without another attempt.

``local_endpoint.hang_up`` ends a read in flight whatever the peer does:
on Windows it shut the socket down only, which ends no read there.
"""

from __future__ import annotations

import contextlib
import os
import socket
import threading
from collections import Counter
from pathlib import Path

import pytest
from websockets.exceptions import ConnectionClosed
from websockets.sync.client import connect
from websockets.utils import accept_key

from kiss.agents.sorcar import local_endpoint

ATTEMPTS = 60
"""Dials made: whether the hang-up lands before or after the client's
request is the kernel's choice, and most of them land before."""


def _hang_up_on_everyone(listener: socket.socket) -> None:
    """Close every connection as it is accepted, until the listener is closed."""
    while True:
        try:
            client, _ = listener.accept()
        except OSError:
            return
        client.close()


def test_a_peer_that_hangs_up_at_accept_is_a_connection_error(tmp_path: Path) -> None:
    """Every dial of a listener that hangs up ends in the ``ConnectionError`` of the contract."""
    listener = socket.create_server(("127.0.0.1", 0))
    acceptor = threading.Thread(target=_hang_up_on_everyone, args=(listener,), daemon=True)
    acceptor.start()
    endpoint_file = tmp_path / "endpoint.json"
    local_endpoint.write_endpoint(
        endpoint_file,
        local_endpoint.LocalEndpoint(
            url=f"ws://127.0.0.1:{listener.getsockname()[1]}/ws",
            token="not-checked",
            ca=None,
            pid=os.getpid(),
        ),
    )
    raised: Counter[str] = Counter()
    try:
        for _ in range(ATTEMPTS):
            try:
                local_endpoint.connect(endpoint_file, open_timeout=5.0).close()
                raised["connected"] += 1
            except ConnectionError:
                raised["ConnectionError"] += 1
            except Exception as exc:  # the regression: an exception the contract does not name
                raised[type(exc).__name__] += 1
    finally:
        # Linux wakes a thread blocked in accept() when the listening socket is shut down,
        # not when it is closed; BSD and Windows refuse the shutdown and wake it on the close.
        with contextlib.suppress(OSError):
            listener.shutdown(socket.SHUT_RDWR)
        listener.close()
        acceptor.join(10)
    assert not acceptor.is_alive()
    assert raised == {"ConnectionError": ATTEMPTS}, raised


def _answer_then_stay_silent(listener: socket.socket, done: threading.Event) -> None:
    """Answer one WebSocket handshake on *listener*, then write and close nothing until *done*."""
    client, _ = listener.accept()
    with client:
        request = b""
        while b"\r\n\r\n" not in request:
            request += client.recv(4096)
        key = request.split(b"Sec-WebSocket-Key: ")[1].split(b"\r\n")[0].decode()
        client.sendall(
            b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
            b"Sec-WebSocket-Accept: " + accept_key(key).encode() + b"\r\n\r\n"
        )
        done.wait(60)


def test_hang_up_ends_the_read_of_a_peer_that_stays_silent() -> None:
    """A read on a connection that was hung up on ends with ``ConnectionClosed``.

    Whatever the peer does: this one answered the handshake and neither writes nor
    closes, like the daemon of a host that went to sleep.  Winsock's ``shutdown`` ends
    no read another thread waits in, the socket's receive thread here, which read on.
    """
    done = threading.Event()
    with socket.create_server(("127.0.0.1", 0)) as listener:
        peer = threading.Thread(target=_answer_then_stay_silent, args=(listener, done), daemon=True)
        peer.start()
        url = f"ws://127.0.0.1:{listener.getsockname()[1]}"
        ws = connect(url, ping_interval=None, close_timeout=1)
        try:
            local_endpoint.hang_up(ws)
            with pytest.raises(ConnectionClosed):
                ws.recv(timeout=10)
        finally:
            ws.close()  # ends the receive thread when the hang-up did not
            done.set()
            peer.join(10)
    assert not peer.is_alive()
