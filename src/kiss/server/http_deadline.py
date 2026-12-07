# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""HTTP requests that end at a deadline, however slowly the other side answers.

A socket timeout bounds each step of a request, not the request: an answer
that drips a byte a second never times out.  :class:`Deadline` is the one
deadline of a request.  Its timer shuts the request's connections down when
the time is up, which ends a blocked read and lets nothing more be sent, and
it can be expired early (:meth:`Deadline.expire`), which is how a request
ends with the daemon.

:func:`opener` makes the ``urllib`` opener that the daemon asks the KISS
tunnel server with (:mod:`kiss.server.visitor_login`,
:mod:`kiss.server.relay_key`, :mod:`kiss.server.user_chat`): its connections
are made under a deadline, it follows no redirect and its TLS is that of
every first-party connection (:func:`kiss.core.tls_certs.apply_tls_policy`).
:func:`fetch` is one request through it.  :class:`HTTPConnection` and
:class:`HTTPSConnection` are for a caller that picks the address to connect
to itself (:mod:`kiss.server.link_preview`).
"""

from __future__ import annotations

import ctypes
import http.client
import socket
import ssl
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any

from kiss.core import tls_certs

Connect = Callable[[tuple[str, int], float | None, tuple[str, int] | None], socket.socket]
"""What makes a connection's socket, called as ``socket.create_connection`` is."""


class Deadline:
    """The one deadline of an HTTP request.

    It expires once, when its timer runs or :meth:`expire` is called: what
    is read of an answer from then on is no answer, and once the request's
    connections are shut down nothing more is sent on them.  A connection
    that is made after the deadline's time has passed is closed unused.  The
    timer works on handles of its own, duplicates of the connections'
    sockets, so it never touches a socket that the request's thread may be
    closing.

    On Windows a shutdown does not end a read that is already waiting, and
    nothing ends one that waits in ``select``, as the read of a socket with
    a timeout does.  A connection is a blocking socket there, with the
    timeout kept by the socket itself (:func:`_block_with_timeouts`), and
    the read that waits is cancelled after the shutdown
    (:func:`_cancel_wait`).

    Attributes:
        seconds: The time the request has in all.
        expired: Whether the deadline expired: what was read of an answer
            may be cut off, and is no answer.
    """

    def __init__(self, seconds: float) -> None:
        """Start the deadline, which expires in *seconds*; :meth:`close` ends it.

        Raises:
            RuntimeError: The process cannot start the timer's thread.
        """
        self._lock = threading.Lock()
        self._ends = time.monotonic() + seconds
        self._handles: list[socket.socket] = []
        self.seconds = seconds
        self.expired = False
        self._timer = threading.Timer(seconds, self.expire)
        self._timer.start()

    def connect(
        self,
        address: tuple[str, int],
        timeout: float | None,
        source_address: tuple[str, int] | None,
    ) -> socket.socket:
        """Connect to *address* as ``socket.create_connection`` does, under the deadline.

        Args:
            address: The host and port to connect to.
            timeout: The seconds each address of the host is tried for, and
                each later step on the socket may take.
            source_address: The host and port to connect from, if any.

        Returns:
            The connected socket, which the deadline shuts down when it expires.

        Raises:
            TimeoutError: The deadline passed before the connection was
                made; it is closed, and nothing was sent on it.
            OSError: No connection could be made.
        """
        connected = socket.create_connection(address, timeout, source_address)
        try:
            if sys.platform == "win32":
                _block_with_timeouts(connected)
            with self._lock:
                if self.expired or time.monotonic() >= self._ends:
                    raise TimeoutError("the server was not reached in time")
                self._handles.append(connected.dup())
        except OSError:
            connected.close()
            raise
        return connected

    def expire(self) -> None:
        """Shut every connection down: a blocked read ends, and no send succeeds any more.

        The timer calls this when the time is up; anyone may call it
        sooner, from any thread, to end the request now.
        """
        with self._lock:
            self.expired = True
            for handle in self._handles:
                try:
                    handle.shutdown(socket.SHUT_RDWR)
                except OSError:  # the server reset it in this instant
                    pass
                if sys.platform == "win32":
                    _cancel_wait(handle)

    def close(self) -> None:
        """Stop the timer and close the handles; the request's thread is done with it."""
        self._timer.cancel()
        with self._lock:
            for handle in self._handles:
                handle.close()
            self._handles.clear()


def _block_with_timeouts(connected: socket.socket) -> None:  # pragma: no cover — Windows
    """Make *connected* a blocking socket whose reads and writes keep its timeout.

    Windows only.  Python waits for a socket with a timeout in ``select``,
    which no shutdown wakes there: the request's thread would sit out a
    server that says nothing, whatever :meth:`Deadline.expire` did.  A
    blocking socket waits in the read or the write itself, which
    :func:`_cancel_wait` ends.  The timeout is then the socket's own
    (``SO_RCVTIMEO``, ``SO_SNDTIMEO``), and a step that runs into it raises
    ``TimeoutError`` as before.
    """
    timeout = connected.gettimeout()
    connected.settimeout(None)
    if timeout is not None:
        milliseconds = max(1, round(timeout * 1000))
        connected.setsockopt(socket.SOL_SOCKET, socket.SO_RCVTIMEO, milliseconds)
        connected.setsockopt(socket.SOL_SOCKET, socket.SO_SNDTIMEO, milliseconds)


def _cancel_wait(handle: socket.socket) -> None:  # pragma: no cover — Windows
    """End the read or the write that a thread is blocked in on *handle*'s connection.

    Windows only, after the shutdown, which fails every later read and write
    of the connection but leaves the one in progress waiting.  ``CancelIoEx``
    interrupts that one: it fails as interrupted, or is tried again and fails
    on the connection that is shut down.  Nothing in progress is no error.
    """
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
    kernel32.CancelIoEx(ctypes.c_void_p(handle.fileno()), None)


class HTTPConnection(http.client.HTTPConnection):
    """A plain-HTTP connection whose socket the caller's function makes."""

    def __init__(self, host: str, *, connect: Connect, **kwargs: Any) -> None:
        """Create the connection to *host*; *connect* makes its socket."""
        super().__init__(host, **kwargs)
        # http.client connects with this before it asks a proxy for anything.
        self._create_connection = connect


class HTTPSConnection(http.client.HTTPSConnection):
    """An HTTPS connection whose socket the caller's function makes."""

    def __init__(self, host: str, *, connect: Connect, **kwargs: Any) -> None:
        """Create the connection to *host*; *connect* makes its socket."""
        super().__init__(host, **kwargs)
        # http.client connects with this before it asks a proxy for a tunnel and before TLS.
        self._create_connection = connect


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse every redirect: a request goes to the server it was made for, nowhere else."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> None:
        """Follow nothing; the redirect is then raised as the HTTP error it is."""
        return None


class _HTTPHandler(urllib.request.HTTPHandler):
    """An HTTP handler whose connections are made under one request's deadline."""

    def __init__(self, deadline: Deadline) -> None:
        """Remember the deadline of the one request this handler serves."""
        super().__init__()
        self._deadline = deadline

    def http_open(self, req: urllib.request.Request) -> Any:
        """Open *req* on a connection the deadline can end."""
        return self.do_open(self._connection, req)

    def _connection(self, host: str, **kwargs: Any) -> http.client.HTTPConnection:
        """Make the connection to *host* that urllib asks for."""
        return HTTPConnection(host, connect=self._deadline.connect, **kwargs)


class _HTTPSHandler(urllib.request.HTTPSHandler):
    """An HTTPS handler whose connections are made under one request's deadline."""

    _context: ssl.SSLContext  # urllib's handler makes it; its stub does not say so

    def __init__(self, deadline: Deadline) -> None:
        """Remember the deadline of the one request this handler serves."""
        super().__init__()
        tls_certs.apply_tls_policy(self._context)
        self._deadline = deadline

    def https_open(self, req: urllib.request.Request) -> Any:
        """Open *req* on a connection the deadline can end."""
        return self.do_open(self._connection, req)

    def _connection(self, host: str, **kwargs: Any) -> http.client.HTTPSConnection:
        """Make the connection to *host* that urllib asks for, with the handler's TLS settings."""
        return HTTPSConnection(
            host, connect=self._deadline.connect, context=self._context, **kwargs
        )


def opener(deadline: Deadline) -> urllib.request.OpenerDirector:
    """Return an opener of ``http(s)`` requests whose connections end at *deadline*.

    It asks through the proxies of the environment as ``urllib`` does and
    follows no redirect, which is then raised as the ``HTTPError`` it is: a
    credential the request carries goes to the server it was made for,
    nowhere else.  An ``https`` server is spoken to in TLS 1.3 or not at
    all.  The steps before a connection exists are not cut short: the
    lookup of the name ends when the system's resolver gives up, and each
    address is tried with the timeout the request is opened with.

    Args:
        deadline: The deadline of the one request the opener is for.
    """
    # urllib's handlers for HTTP and no others: its FTP handler, which a proxy
    # of that kind brings in, would connect where the deadline cannot reach.
    director = urllib.request.OpenerDirector()
    for handler in (
        urllib.request.ProxyHandler(),
        urllib.request.UnknownHandler(),
        urllib.request.HTTPDefaultErrorHandler(),
        urllib.request.HTTPErrorProcessor(),
        _NoRedirect(),
        _HTTPHandler(deadline),
        _HTTPSHandler(deadline),
    ):
        director.add_handler(handler)
    return director


def fetch(request: urllib.request.Request, seconds: float, most: int) -> tuple[int, bytes]:
    """Send *request* through an :func:`opener` and return the answer's status and body.

    The request has *seconds* in all, however slowly the answer comes: at
    their end, or as soon after it as its thread gets to run, the
    :class:`Deadline` shuts the request's connection down, so that nothing
    more is sent on it, and an answer is returned only if the deadline had
    not expired when it had been read.  An answer with an error status is
    returned like any other.  A connection made after the deadline's time
    is closed unused.

    Args:
        request: The ``http(s)`` request to send.
        seconds: The time the request has in all, and each of its steps at most.
        most: How many bytes of the body the caller reads.

    Returns:
        The HTTP status and the first ``most + 1`` bytes of the body: one
        byte more than *most* shows that the body is longer.

    Raises:
        OSError: The server did not answer, or not in time (``URLError``,
            a timeout).
        http.client.HTTPException: Its answer was no HTTP, or the URL holds
            a character that no request line can (``InvalidURL``, raised
            before any connection is made).
        ValueError: A header or the URL of *request* cannot go into an
            HTTP request, or the answer redirects to what is no URL.  A
            request that the deadline cuts short raises one of these
            three: what the step it was at fails with, else
            ``TimeoutError``.
        RuntimeError: The deadline could not be started; nothing was sent.
    """
    deadline = Deadline(seconds)
    try:
        try:
            with opener(deadline).open(request, timeout=seconds) as response:
                status, body = int(response.status), response.read(most + 1)
        except urllib.error.HTTPError as refused:
            with refused:
                status, body = refused.code, refused.read(most + 1)
    finally:
        deadline.close()
    if deadline.expired:  # the bytes that came before the cut may even parse
        raise TimeoutError("the server did not finish its answer in time")
    return status, body
