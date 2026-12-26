# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A loopback daemon for the page's transport: the test decides what it answers and when.

:class:`LoopbackPeer` serves the page the daemon serves (the HTML that
``kiss.server.web_server`` builds, and every ``/media/`` file it names)
on one loopback port, and accepts the WebSocket the page's transport
(``media/transport.js``) opens at ``/ws``.  It answers
nothing by itself: the test sends each frame, drops a connection or
turns connections away, and reads what the page sent, so a handshake can
be held at any point (before the ``auth_ok``, before the ``pong``) while
the page is driven.  Every wait is bounded.

Used by the Chromium tests of the transport's reconnects, where a real
socket's open, message and close arrive as the browser delivers them.
"""

from __future__ import annotations

import http
import json
import mimetypes
import threading
from typing import Any, Self

from playwright.sync_api import Page
from websockets.datastructures import Headers
from websockets.exceptions import ConnectionClosed
from websockets.http11 import Request, Response
from websockets.sync.server import ServerConnection, serve

from kiss.server.helpers import media_bytes
from kiss.server.web_server import _build_html

_WAIT_S = 20.0
_LOOK_S = 0.02  # how long the reader waits for a frame before it counts an idle look

# For ``page.add_init_script``: what the transport hands the app, in order.
# ``window.__delivered`` holds the type of every message, and
# ``window.__statuses`` every ``daemonStatus`` as ``[connected, reconnecting]``.
RECORD_MESSAGES_JS = """
window.__delivered = [];
window.__statuses = [];
window.addEventListener('message', ev => {
  if (!ev.data || typeof ev.data.type !== 'string') return;
  window.__delivered.push(ev.data.type);
  if (ev.data.type === 'daemonStatus') {
    window.__statuses.push([ev.data.connected === true, ev.data.reconnecting === true]);
  }
});
"""
_DELIVERED_JS = "kind => window.__delivered.filter(type => type === kind).length"
_STATUS_SINCE_JS = (
    "([seen, connected]) => window.__statuses.slice(seen).some(status => status[0] === connected)"
)


def deliver(page: Page, connection: PeerConnection, frame: dict[str, Any]) -> None:
    """Send *frame* to the page and wait until the page's scripts have handled it.

    For a frame the transport hands to the app (anything but the
    handshake's own ``auth_ok`` and ``pong``), on a page that records
    its messages (:data:`RECORD_MESSAGES_JS`).  The frames sent before
    it on the same connection have been handled by then too.
    """
    kind = frame["type"]
    before = page.evaluate(_DELIVERED_JS, kind)
    connection.send(frame)
    grown_js = f"([kind, before]) => ({_DELIVERED_JS})(kind) > before"
    page.wait_for_function(grown_js, arg=[kind, before])


def admit(page: Page, connection: PeerConnection) -> PeerConnection:
    """Answer *connection*'s handshake with ``auth_ok`` and wait until the app is told it is up."""
    seen = page.evaluate("() => window.__statuses.length")
    connection.send({"type": "auth_ok"})
    page.wait_for_function(_STATUS_SINCE_JS, arg=[seen, True])
    return connection


def lose(page: Page, peer: LoopbackPeer, connection: PeerConnection) -> None:
    """Drop the session on *connection* and leave *peer* down; return once the app is told."""
    seen = page.evaluate("() => window.__statuses.length")
    peer.refusing = True
    connection.drop()
    page.wait_for_function(_STATUS_SINCE_JS, arg=[seen, False])


def _http_response(status: http.HTTPStatus, content_type: str, body: bytes) -> Response:
    """An HTTP answer of *body*, after which the connection is closed."""
    headers = Headers({
        "Content-Type": content_type,
        "Content-Length": str(len(body)),
        "Cache-Control": "no-store",
        "Connection": "close",
    })
    return Response(status.value, status.phrase, headers, body)


class PeerConnection:
    """One WebSocket the page opened: the frames it sent, and the test's side of it."""

    def __init__(self, socket: ServerConnection, changed: threading.Condition) -> None:
        self._socket = socket
        self._changed = changed
        self.received: list[dict[str, Any]] = []
        self.closed = False
        self._idle_looks = 0  # times the reader found no frame waiting

    def send(self, frame: dict[str, Any]) -> None:
        """Send *frame* to the page as the daemon would."""
        self._socket.send(json.dumps(frame))

    def frames(self, kind: str) -> list[dict[str, Any]]:
        """The frames of type *kind* the page has sent on this connection, in order."""
        with self._changed:
            return [frame for frame in self.received if frame.get("type") == kind]

    def _has(self, kind: str, count: int) -> bool:
        return len([frame for frame in self.received if frame.get("type") == kind]) >= count

    def frame(self, kind: str, count: int = 1) -> dict[str, Any]:
        """Wait for the *count*-th frame of type *kind* from the page and return it."""
        with self._changed:
            arrived = self._changed.wait_for(lambda: self._has(kind, count), _WAIT_S)
            assert arrived, f"no {kind} frame #{count} within {_WAIT_S} s: {self.received}"
        return self.frames(kind)[count - 1]

    def settle(self) -> None:
        """Wait until what the page sent before the call is in :attr:`received`.

        The browser answers a ping sent now on the same socket, behind
        the frames it had already written, so those are queued here once
        the answer is.  The reader has recorded them once it has since
        found nothing waiting, twice: its first look may have begun
        before the answer came.
        """
        assert self._socket.ping().wait(_WAIT_S), "the browser never answered the ping"
        with self._changed:
            looked = self._idle_looks + 2
            recorded = self._changed.wait_for(
                lambda: self._idle_looks >= looked or self.closed, _WAIT_S
            )
            assert recorded, "the peer never caught up with the page's frames"

    def drop(self) -> None:
        """Close the connection from this side and wait until it is closed."""
        self._socket.close()
        with self._changed:
            assert self._changed.wait_for(lambda: self.closed, _WAIT_S), "the socket stayed open"


class LoopbackPeer:
    """The page and its WebSocket endpoint on one loopback port.

    While :attr:`refusing` is set every WebSocket is turned away with a
    503, as a daemon that is down behind its proxy: an outage.
    """

    def __init__(self) -> None:
        self.refusing = False
        self.connections: list[PeerConnection] = []
        self._changed = threading.Condition()
        self._server = serve(self._serve, "127.0.0.1", 0, process_request=self._answer_http)
        self.url = f"http://127.0.0.1:{self._server.socket.getsockname()[1]}/"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        """Stop serving, close every connection and join the server's thread."""
        self._server.shutdown()
        self._thread.join(_WAIT_S)
        assert not self._thread.is_alive(), "the loopback peer did not stop"

    def _answer_http(self, connection: ServerConnection, request: Request) -> Response | None:
        """Serve the page and its media; let ``/ws`` through unless the peer is refusing."""
        path = request.path.split("?", 1)[0]
        if path == "/ws":
            if self.refusing:
                return _http_response(http.HTTPStatus.SERVICE_UNAVAILABLE, "text/plain", b"down\n")
            return None
        if path == "/":
            page = _build_html().encode()
            return _http_response(http.HTTPStatus.OK, "text/html; charset=utf-8", page)
        name = path.removeprefix("/media/")
        try:
            if name == path or ".." in name:
                raise FileNotFoundError(path)
            body = media_bytes(name)
        except OSError:
            return _http_response(http.HTTPStatus.NOT_FOUND, "text/plain", b"not found\n")
        content_type = mimetypes.guess_type(name)[0] or "application/octet-stream"
        return _http_response(http.HTTPStatus.OK, content_type, body)

    def _serve(self, socket: ServerConnection) -> None:
        """Record what the page sends on *socket* until it closes."""
        connection = PeerConnection(socket, self._changed)
        with self._changed:
            self.connections.append(connection)
            self._changed.notify_all()
        try:
            while True:
                try:
                    message = socket.recv(timeout=_LOOK_S)
                except TimeoutError:
                    message = None
                with self._changed:
                    if message is None:
                        connection._idle_looks += 1
                    else:
                        connection.received.append(json.loads(message))
                    self._changed.notify_all()
        except ConnectionClosed:
            pass
        finally:
            with self._changed:
                connection.closed = True
                self._changed.notify_all()

    def connection(self, index: int, wait_s: float = _WAIT_S) -> PeerConnection | None:
        """The page's *index*-th connection, waited for at most *wait_s*; else None."""
        with self._changed:
            if not self._changed.wait_for(lambda: len(self.connections) > index, wait_s):
                return None
            return self.connections[index]

    def accept(self, index: int) -> PeerConnection:
        """The page's *index*-th connection once its ``auth`` frame has arrived."""
        connection = self.connection(index)
        assert connection is not None, f"the page opened no connection #{index}"
        connection.frame("auth")
        return connection

    def reconnect(self, page: Page, index: int) -> PeerConnection:
        """Have the page open its *index*-th connection now and return it, ``auth`` arrived.

        The page reconnects at once when the browser comes back online;
        the event is repeated until the page, which may not have seen
        its last socket close yet, acts on it.
        """
        for _ in range(int(_WAIT_S)):
            page.evaluate("() => { window.dispatchEvent(new Event('online')); }")
            connection = self.connection(index, wait_s=1.0)
            if connection is not None:
                connection.frame("auth")
                return connection
        raise AssertionError(f"the page opened no connection #{index}")

    def sent(self, kind: str) -> list[dict[str, Any]]:
        """Every frame of type *kind* the page has sent, connection by connection."""
        return [frame for connection in list(self.connections) for frame in connection.frames(kind)]
