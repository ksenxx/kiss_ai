# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Shared helpers for channel backend polling and lifecycle management."""

from __future__ import annotations

import io
import queue
import socket
import sys
import threading
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn
from typing import Any

from kiss.agents.sorcar.channel_workspace import current_workspace, use_workspace
from kiss.core import user_context

_NO_GUEST_LISTENER = (
    "a guest's connector does not listen for connections on this machine in this "
    "version: the port would be the machine's own, open under the owner's account"
)


class ThreadedHTTPServer(ThreadingMixIn, HTTPServer):
    """HTTP server with per-request threads and (POSIX) address reuse.

    ``SO_REUSEADDR`` lets a restarted backend rebind while the old
    connections sit in ``TIME_WAIT`` on POSIX.  Winsock gives the same
    option a different meaning: a second socket that also sets it may
    bind a port another socket is already *listening* on (Microsoft,
    "Using SO_REUSEADDR and SO_EXCLUSIVEADDRUSE"), so "bind failed" is
    never reported and two backends silently share one port.  The option
    is therefore left off on Windows.

    ``socketserver`` listens with a backlog of 5.  When the accept loop
    is starved (a busy daemon holding the GIL) a burst of more than five
    pending connections overflows that queue and the kernel answers the
    excess with a reset, which the sender sees as ``ConnectionResetError``
    before any handler ran.  128 pending connections are queued instead.

    The server belongs to the account of the code that builds it
    (:func:`~kiss.agents.sorcar.channel_workspace.current_workspace`):
    every request thread works on that account, so a handler that reads
    the connector's config (an inbound webhook's verification key) reads
    that account's.

    Every accepted connection gets a socket timeout
    (``connection_timeout`` seconds per read or write), so a peer that
    goes silent mid-request gives its handler thread back instead of
    holding it, and the socket, for as long as the process lives.  A
    handler class's own ``timeout`` replaces it for its connections.

    A server that is stopped (:func:`stop_http_server`) takes no further
    request: what its open connections still read ends, and a body that
    was being received is answered 503 instead of being handled
    (:func:`refuse_if_stopped`).  A request whose body was read before
    the stop is served to its end.
    """

    daemon_threads = True
    allow_reuse_address = sys.platform != "win32"
    request_queue_size = 128
    connection_timeout = 60.0

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.workspace = current_workspace()
        self.stopped = False
        self._connections: set[socket.socket] = set()
        self._connections_lock = threading.Lock()

    def get_request(self) -> tuple[Any, Any]:
        """Accept a connection and bound every read and write on it.

        Returns:
            ``(connection, peer address)``, as ``socketserver`` expects.
        """
        conn, addr = super().get_request()
        conn.settimeout(self.connection_timeout)
        return conn, addr

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        """Serve one request on its thread, for the account the server was built for.

        Args:
            request: The accepted connection.
            client_address: The peer's address.
        """
        with self._connections_lock:
            self._connections.add(request)
        try:
            with use_workspace(self.workspace):
                super().process_request_thread(request, client_address)
        finally:
            with self._connections_lock:
                self._connections.discard(request)

    def stop_receiving(self) -> None:
        """Mark the server stopped and end what its open connections still read.

        A handler waiting for the rest of a request reads its end at
        once instead of the rest; one whose connection is not known yet
        (its thread has only just started) finds the mark when its body
        is in (:func:`refuse_if_stopped`).  Nothing a connection is being sent
        is cut: a request served by then gets its answer.

        Winsock ends no read that way: a handler that waits goes on
        waiting, and the rest of its request then resets the connection
        instead of being read, so the sender never gets the 503.  On
        Windows the connections are therefore left as they are: each
        handler reads what its sender still sends (within its timeout)
        and finds the mark, like one whose connection is not known yet.
        """
        with self._connections_lock:
            self.stopped = True
            connections = list(self._connections)
        if sys.platform == "win32":  # pragma: no cover — Windows-only branch
            return
        for connection in connections:
            try:
                connection.shutdown(socket.SHUT_RD)
            except OSError:  # its handler closed it meanwhile
                pass


class _DeadlineReader(io.RawIOBase):
    """What a connection receives, with every read ending by one deadline."""

    def __init__(self, connection: socket.socket) -> None:
        self._connection = connection
        self.deadline = float("inf")

    def readable(self) -> bool:
        """Return True: this is the read side of the connection."""
        return True

    def readinto(self, buffer: Any) -> int:
        """Receive into *buffer*, waiting no longer than the deadline allows.

        Raises:
            TimeoutError: When the deadline has passed, or passes (or the
                connection's own timeout runs out) before a byte arrives.
        """
        left = self.deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError("the request was not received in time")
        per_read = self._connection.gettimeout()
        self._connection.settimeout(left if per_read is None else min(per_read, left))
        try:
            return self._connection.recv_into(buffer)
        finally:
            self._connection.settimeout(per_read)


class DeadlineRequestHandler(BaseHTTPRequestHandler):
    """Request handler that gives a sender ``timeout`` seconds in all to send a request.

    ``socketserver`` applies ``timeout`` to each read, so a sender that
    trickles its headers or body holds the handler thread for as long as
    it likes.  Here the reads of one request also end ``timeout``
    seconds after the request was begun: a read past that raises
    ``TimeoutError``, which ``handle_one_request`` answers by dropping
    the connection.  What the handler does after it has read the body
    (run a task, write the answer) is not bounded by it.
    """

    timeout = 30.0

    def setup(self) -> None:
        """Read the connection through a reader that keeps the request's deadline."""
        super().setup()
        self.rfile.close()
        self._received = _DeadlineReader(self.connection)
        self.rfile = io.BufferedReader(self._received)

    def handle_one_request(self) -> None:
        """Serve one request, begun now, of the connection."""
        # A handler class without a ``timeout`` (``None``) sets no deadline either.
        self._received.deadline = time.monotonic() + (self.timeout or float("inf"))
        super().handle_one_request()


MAX_DRAIN_BYTES = 8 * 1024 * 1024
"""Upper bound on how much of a rejected request body is read and discarded.

Bounds :func:`drain_request_body` so a client claiming an enormous
``Content-Length`` cannot pin a handler thread; a genuinely oversized
sender past this bound still gets the connection reset, which is the
correct outcome for an abusive request.
"""


def drain_request_body(handler: Any, claimed_length: int | None) -> None:
    """Read and discard a request body the handler is not going to use.

    An HTTP handler that answers an error status (401/404/413/...)
    without reading the request body closes the connection with unread
    bytes in the socket's receive queue; the kernel then sends RST, the
    still-sending client's write fails, and the already-written response
    is discarded — the client sees ``ConnectionResetError`` instead of
    the status code.  Draining the (bounded) body lets the client finish
    sending and read the response.

    Call this AFTER writing the response.  A probe that claimed a
    ``Content-Length`` it never sends already has the status line by
    then: a probe that closes after reading it ends the drain with an
    immediate EOF, while one that instead reads until EOF stalls the
    handler only for the bounded per-read timeout below.  For a client
    mid-send of a large body the order is irrelevant: the small
    response fits the socket buffer, the drain unblocks the client's
    send, and the client then reads the response.

    Args:
        handler: The ``BaseHTTPRequestHandler`` serving the request.
        claimed_length: The parsed ``Content-Length``, or ``None`` when
            the header is missing or malformed (nothing can be safely
            read then — without a length the connection would block
            waiting for EOF the keep-alive client never sends).
    """
    if not claimed_length or claimed_length < 0:
        return
    try:
        handler.connection.settimeout(10.0)
        remaining = min(claimed_length, MAX_DRAIN_BYTES)
        while remaining > 0:
            chunk = handler.rfile.read(min(65536, remaining))
            if not chunk:
                break
            remaining -= len(chunk)
    except OSError:  # pragma: no cover — client gone mid-drain
        pass


def announced_length(handler: Any) -> int | None:
    """Return the ``Content-Length`` a request announces, when it is a plain length.

    Args:
        handler: The ``BaseHTTPRequestHandler`` serving the request.

    Returns:
        The length; ``None`` for a header that is missing, negative, not
        a plain decimal integer, or longer than 10 digits (an absurd
        length: ``int()`` raises past Python's integer-string conversion
        limit on a header of thousands of digits).
    """
    value = (handler.headers.get("Content-Length") or "").strip()
    if not value.isascii() or not value.isdigit() or len(value) > 10:
        return None
    return int(value)


def read_body(handler: Any, length: int) -> bytes | None:
    """Read the *length* bytes of body a request announced.

    Args:
        handler: The ``BaseHTTPRequestHandler`` serving the request.
        length: The announced length (:func:`announced_length`).

    Returns:
        The body; ``None`` when the sender closed before it had sent all
        of it (``rfile.read`` then returns what arrived): a part of a
        body is not handled as one.

    Raises:
        TimeoutError: The listener was stopped while the body arrived
            (:func:`refuse_if_stopped`).
    """
    body: bytes = handler.rfile.read(length)
    refuse_if_stopped(handler)
    return body if len(body) == length else None


def refuse_if_stopped(handler: Any) -> None:
    """Answer 503 and end the request of *handler* if its listener was stopped as it arrived.

    A request whose body is in only after its listener was stopped
    (:meth:`ThreadedHTTPServer.stop_receiving`) is not handled: its
    message would be kept, or its task begun, after the stop.  Its
    sender is told to send it again, and the ``TimeoutError`` ends the
    handler as a request received too late does: ``http.server`` closes
    the connection.

    Args:
        handler: The ``BaseHTTPRequestHandler`` serving the request, on a
            :class:`ThreadedHTTPServer`.

    Raises:
        TimeoutError: The listener was stopped.
    """
    if handler.server.stopped:
        handler.send_response(503)
        handler.end_headers()
        raise TimeoutError("the listener was stopped before the request was whole")


def drain_queue_messages(
    message_queue: queue.Queue[dict[str, Any]],
    *,
    limit: int,
    keep: Callable[[dict[str, Any]], bool] | None = None,
) -> list[dict[str, Any]]:
    """Drain up to ``limit`` messages from a queue, optionally filtering.

    Only the messages queued when the call begins are read: one that
    arrives meanwhile waits for the next call, so a producer refilling
    the queue with messages the filter discards cannot keep one poll
    running.

    Args:
        message_queue: Queue containing message dicts.
        limit: Maximum number of kept messages to return.
        keep: Optional predicate deciding whether a drained message should be kept.

    Returns:
        The kept messages in dequeue order.
    """
    messages: list[dict[str, Any]] = []
    for _ in range(message_queue.qsize()):
        if len(messages) >= limit:
            break
        try:
            message = message_queue.get_nowait()
        except queue.Empty:  # another consumer took it
            break
        if keep is None or keep(message):
            messages.append(message)
    return messages


def start_http_server(
    address: tuple[str, Any],
    handler_class: type,
    *,
    log: Any,
    started_log: str | None,
    error_prefix: str,
    error_log: str,
    catch: tuple[type[BaseException], ...] = (OSError,),
) -> tuple[ThreadedHTTPServer | None, threading.Thread | None, str | None]:
    """Start a :class:`ThreadedHTTPServer` on a daemon thread.

    Shared START half of the embedded HTTP-server lifecycle (the STOP
    half is :func:`stop_http_server`).  Constructs the server (coercing
    the port with ``int()`` inside the guarded region so string ports
    fail like a bind error), starts ``serve_forever()`` on a daemon
    thread, and logs per the caller's labels.

    Nothing is started for a guest (:mod:`kiss.core.user_context`): a
    listener inside the daemon would take a port of the machine in the
    owner's name, so the start fails with that reason.

    Args:
        address: ``(host, port)`` bind address; the port may be a
            string and is coerced with ``int()``.
        handler_class: ``BaseHTTPRequestHandler`` subclass serving
            requests.
        log: The calling module's logger.
        started_log: %-style info log format with one placeholder for
            the bound port, logged on success; ``None`` when the caller
            does its own success logging (e.g. to include the bound
            port in its connection info).
        error_prefix: Prefix for the returned error string, formatted
            as ``"{error_prefix}: {exception}"``.
        error_log: %-style warning log format with one placeholder for
            the exception, logged on failure.
        catch: Exception types treated as a start failure.

    Returns:
        ``(server, thread, None)`` on success, or ``(None, None,
        error_info)`` when construction raised one of *catch* or the
        caller runs for a guest.
    """
    if user_context.current() is not None:
        log.warning(error_log, _NO_GUEST_LISTENER)
        return None, None, f"{error_prefix}: {_NO_GUEST_LISTENER}"
    try:
        server = ThreadedHTTPServer((address[0], int(address[1])), handler_class)
    except catch as e:
        log.warning(error_log, e)
        return None, None, f"{error_prefix}: {e}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    if started_log is not None:
        log.info(started_log, server.server_address[1])
    return server, thread, None


def stop_http_server(
    server: ThreadedHTTPServer | None, server_thread: threading.Thread | None
) -> tuple[None, None]:
    """Shut down an embedded HTTP server and join its thread.

    The requests its connections were still sending are not handled
    once this has returned (:meth:`ThreadedHTTPServer.stop_receiving`).

    Args:
        server: HTTP server instance to stop.
        server_thread: Background thread running ``serve_forever()``.

    Returns:
        ``(None, None)`` so callers can reset both attributes succinctly.
    """
    if server is not None:
        server.shutdown()
        server.server_close()
        server.stop_receiving()
    if server_thread is not None:
        server_thread.join(timeout=5.0)
    return None, None
