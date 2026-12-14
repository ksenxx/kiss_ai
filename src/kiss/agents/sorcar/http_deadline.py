# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""HTTP requests that end at a deadline, however slowly the other side answers.

A socket timeout bounds each step of a request, not the request: an answer
that drips a byte a second never times out.  :class:`Deadline` is the one
deadline of a request, and the one place it is kept for every request this
project makes with ``urllib`` or ``http.client``.  Its timer shuts the
request's connections down when the time is up, which ends a blocked read
and lets nothing more be sent, and it can be expired early
(:meth:`Deadline.expire`), which is how a request ends with the daemon.
What no shutdown ends is given the time that is left: the lookup of a name
runs on a thread of its own, and each address is tried for no longer.

:func:`opener` makes the ``urllib`` opener of such a request: its
connections are made under the deadline and it opens ``http(s)`` addresses
only.  As the daemon asks the KISS tunnel server with it
(:mod:`kiss.server.relay_key`), it follows no redirect and its TLS is that
of every first-party connection (:func:`kiss.core.tls_certs.apply_tls_policy`).
A request that carries no credential gives it the redirects to follow
(:mod:`kiss.server.tunnel_backends`, :func:`kiss.agents.sorcar.web_stealth.read_url`,
:mod:`kiss.agents.sorcar.skill_registry`), and one to a server of somebody
else's asks for the TLS that server speaks.
:func:`fetch` is one request through it.  :class:`HTTPConnection` and
:class:`HTTPSConnection` are for a caller that picks the address to connect
to itself, as is :meth:`Deadline.watch` for one that makes its own socket.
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
from functools import partial
from typing import Any

from kiss.agents.sorcar.local_endpoint import call_off_thread
from kiss.core import tls_certs
from kiss.core.tool_interrupt import call_without_injection

Connect = Callable[[tuple[str, int], float | None, tuple[str, int] | None], socket.socket]
"""What makes a connection's socket, called as ``socket.create_connection`` is."""

# The name lookups in flight: one the resolver never answers keeps its
# thread, and the requests must not add to those without end.
_LOOKUPS = threading.BoundedSemaphore(8)
# What a wait may end before its time is up: Windows ends the wait of a
# socket at a tick of its clock, up to one tick (1/64 s) early.
_TICK_SECONDS = 0.02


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

    A thread that a Stop can be injected into may make the request: the
    start of the timer and the two short steps that take the deadline's
    lock on the request's thread hold an injected exception back until
    they are done (:func:`~kiss.core.tool_interrupt.call_without_injection`),
    so none leaves the timer's thread blocked or the lock held.

    Attributes:
        seconds: The time the request has in all.
    """

    def __init__(self, seconds: float) -> None:
        """Start the deadline, which expires in *seconds*; :meth:`close` ends it.

        Raises:
            RuntimeError: The process cannot start the timer's thread.
        """
        self._lock = threading.Lock()
        self._ends = time.monotonic() + seconds
        self._handles: list[socket.socket] = []
        self._expired = False
        self.seconds = seconds
        self._timer = threading.Timer(seconds, self.expire)
        self._timer.daemon = True
        call_without_injection(self._timer.start)

    @property
    def expired(self) -> bool:
        """Whether the time is up or :meth:`expire` was called: what was read may be cut off.

        The clock is asked as well as the timer: an answer that ends after
        its time is no answer, whether the timer's thread has run by then
        or not.
        """
        return self._expired or time.monotonic() >= self._ends

    def left(self) -> float:
        """Return the seconds the request has left.

        Raises:
            TimeoutError: It has none.
        """
        left = self._ends - time.monotonic()
        if self._expired or left <= 0:
            raise TimeoutError("the server was not reached in time")
        return left

    def watch(self, connected: socket.socket) -> None:
        """Shut the connection of *connected* down when the deadline expires.

        For a socket the caller made itself; :meth:`connect` watches its own.

        Raises:
            TimeoutError: The deadline has expired; the socket is the
                caller's to close, and nothing was sent on it.
        """
        if sys.platform == "win32":
            _block_with_timeouts(connected)
        call_without_injection(self._keep, connected)

    def _keep(self, connected: socket.socket) -> None:
        """Keep a handle of *connected* for :meth:`expire`, unless the deadline has expired."""
        with self._lock:
            if self.expired:
                raise TimeoutError("the server was not reached in time")
            self._handles.append(connected.dup())

    def connect(
        self,
        address: tuple[str, int],
        timeout: float | None,
        source_address: tuple[str, int] | None,
    ) -> socket.socket:
        """Connect to *address* as ``socket.create_connection`` does, in the time that is left.

        The stock function looks the host up before any timeout applies, and
        the resolver takes none; it then gives each address of the host, and
        each redirect followed, the request's whole timeout again.  Here a
        name is looked up on a thread of its own, left behind when it stalls
        (:func:`_addresses`), and the lookup and each address have what the
        request has left by then, *timeout* at most.

        Args:
            address: The host and port to connect to.
            timeout: The seconds each step may take: the lookup, each
                address tried and each later step on the socket.
            source_address: The host and port to connect from, if any.

        Returns:
            The connected socket, which the deadline shuts down when it expires.

        Raises:
            TimeoutError: The deadline passed before the connection was
                made; it is closed, and nothing was sent on it.
            OSError: No connection could be made.
            RuntimeError: The process cannot start the lookup's thread.
        """
        host, port = address
        # Anything else is http.client's marker for "no timeout was given".
        numeric = timeout is None or isinstance(timeout, (int, float))
        step = timeout if numeric else socket.getdefaulttimeout()
        failure = OSError(f"no address for {host}")
        for family, kind, protocol, _name, where in _addresses(host, port, self._within(step)):
            connected = socket.socket(family, kind, protocol)
            try:
                connected.settimeout(self._within(step))
                if source_address:
                    connected.bind(source_address)
                connected.connect(where)
                connected.settimeout(step)
                self.watch(connected)
                return connected
            except OSError as error:
                connected.close()
                failure = error
        if isinstance(failure, TimeoutError):
            # A wait that the deadline bounded can end a clock tick before the clock
            # gets there (Windows): seen out, the caller finds the deadline expired.
            early = self._ends - time.monotonic()
            if 0 < early <= _TICK_SECONDS:
                time.sleep(early)
        raise failure

    def _within(self, step: float | None) -> float:
        """Return the seconds a step bounded by *step* may take: what the request has left at most.

        Raises:
            TimeoutError: The request has no time left.
        """
        left = self.left()
        return left if step is None else min(step, left)

    def expire(self) -> None:
        """Shut every connection down: a blocked read ends, and no send succeeds any more.

        The timer calls this when the time is up; anyone may call it
        sooner, from any thread, to end the request now.
        """
        with self._lock:
            self._expired = True
            for handle in self._handles:
                try:
                    handle.shutdown(socket.SHUT_RDWR)
                except OSError:  # the server reset it in this instant
                    pass
                if sys.platform == "win32":
                    _cancel_wait(handle)

    def close(self) -> None:
        """Stop the timer and close the handles; the request's thread is done with it."""
        call_without_injection(self._let_go)

    def _let_go(self) -> None:
        """Cancel the timer and close the handles that were kept for it."""
        self._timer.cancel()
        with self._lock:
            for handle in self._handles:
                handle.close()
            self._handles.clear()


def _lookup(host: str, port: int) -> list[Any]:
    """Return the addresses of *host* for a TCP connection; one of the :data:`_LOOKUPS` meanwhile.

    Raises:
        OSError: The host has no address, or as many lookups as may run
            are stalled.
    """
    if not _LOOKUPS.acquire(blocking=False):
        raise OSError("too many address lookups are stalled")
    try:
        return socket.getaddrinfo(host, port, 0, socket.SOCK_STREAM)
    finally:
        _LOOKUPS.release()


def _addresses(host: str, port: int, seconds: float) -> list[Any]:
    """Return the addresses to try for *host*, a name being looked up within *seconds*.

    The resolver takes no timeout and comes before any socket one could
    run on: a lookup that stalled held its request, and whoever waited for
    it, for good.  A name is looked up on a thread of its own, which is
    left behind when it stalls; an address in figures needs no resolver
    and no thread.

    Raises:
        TimeoutError: The lookup stalled.
        OSError: The host has no address, or too many lookups are stalled.
        RuntimeError: The process cannot start the lookup's thread.
    """
    try:
        return socket.getaddrinfo(host, port, 0, socket.SOCK_STREAM, 0, socket.AI_NUMERICHOST)
    except socket.gaierror:  # a name
        pass
    try:
        return call_off_thread(partial(_lookup, host, port), seconds)
    except TimeoutError:
        raise TimeoutError(f"the address lookup of {host} took too long") from None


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

    def __init__(self, deadline: Deadline, first_party: bool) -> None:
        """Remember the deadline of the one request this handler serves.

        Args:
            deadline: The request's deadline.
            first_party: Whether the server is one of this project's,
                spoken to in TLS 1.3 or not at all.
        """
        super().__init__()
        if first_party:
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


def opener(
    deadline: Deadline,
    redirects: urllib.request.HTTPRedirectHandler | None = None,
    *,
    first_party: bool = True,
    direct: bool = False,
) -> urllib.request.OpenerDirector:
    """Return an opener of ``http(s)`` requests whose connections end at *deadline*.

    It follows no redirect but those of *redirects*; any other is raised as
    the ``HTTPError`` it is: a credential the request carries goes to the
    server it was made for, nowhere else.  The time before a connection
    exists counts as well (:meth:`Deadline.connect`).

    Args:
        deadline: The deadline of the one request the opener is for.
        redirects: Decides which redirects are followed, for a request
            that carries no credential; none is followed without it.
        first_party: Whether an ``https`` server is one of this project's,
            spoken to in TLS 1.3 or not at all; a server of somebody
            else's is spoken to as ``urllib`` speaks to one.
        direct: Whether to ask the server itself, whatever proxies the
            environment names; they are asked through, as ``urllib``
            does, otherwise.
    """
    # urllib's handlers for HTTP and no others: its FTP handler, which a proxy
    # of that kind or a redirect brings in, would connect where the deadline
    # cannot reach.
    director = urllib.request.OpenerDirector()
    for handler in (
        urllib.request.ProxyHandler({} if direct else None),
        urllib.request.UnknownHandler(),
        urllib.request.HTTPDefaultErrorHandler(),
        urllib.request.HTTPErrorProcessor(),
        redirects or _NoRedirect(),
        _HTTPHandler(deadline),
        _HTTPSHandler(deadline, first_party),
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
