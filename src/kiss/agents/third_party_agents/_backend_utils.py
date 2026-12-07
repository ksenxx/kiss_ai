# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Shared helpers for channel backend polling and lifecycle management."""

from __future__ import annotations

import queue
import sys
import threading
from collections.abc import Callable
from http.server import HTTPServer
from socketserver import ThreadingMixIn
from typing import Any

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
    """

    daemon_threads = True
    allow_reuse_address = sys.platform != "win32"
    request_queue_size = 128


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


def drain_queue_messages(
    message_queue: queue.Queue[dict[str, Any]],
    *,
    limit: int,
    keep: Callable[[dict[str, Any]], bool] | None = None,
) -> list[dict[str, Any]]:
    """Drain up to ``limit`` messages from a queue, optionally filtering.

    Args:
        message_queue: Queue containing message dicts.
        limit: Maximum number of kept messages to return.
        keep: Optional predicate deciding whether a drained message should be kept.

    Returns:
        The kept messages in dequeue order.
    """
    messages: list[dict[str, Any]] = []
    while len(messages) < limit:
        try:
            message = message_queue.get_nowait()
        except queue.Empty:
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
    server: HTTPServer | None, server_thread: threading.Thread | None
) -> tuple[None, None]:
    """Shut down an embedded HTTP server and join its thread.

    Args:
        server: HTTP server instance to stop.
        server_thread: Background thread running ``serve_forever()``.

    Returns:
        ``(None, None)`` so callers can reset both attributes succinctly.
    """
    if server is not None:
        server.shutdown()
        server.server_close()
    if server_thread is not None:
        server_thread.join(timeout=5.0)
    return None, None
