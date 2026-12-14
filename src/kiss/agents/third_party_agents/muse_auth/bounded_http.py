# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Requests sessions whose connections all end at one deadline.

``requests`` takes a timeout for each step of a request (the connect, each
read of the socket), not for the request: an endpoint that sends a byte now
and then keeps its caller for as long as it likes, and so does one whose
headers, redirect body or encoded body arrive slowly, which ``requests``
and ``urllib3`` read in loops of their own.  A session made here
(:func:`session_within`) puts the TCP socket of every connection it opens
under one :class:`~kiss.agents.sorcar.http_deadline.Deadline`, which shuts
them down when the time is up, wherever the exchange is.
"""

from __future__ import annotations

import contextlib
import socket
import threading
from collections.abc import Iterator
from typing import Any

import requests
import urllib3.connection
from requests.adapters import HTTPAdapter
from urllib3 import connectionpool

from kiss.agents.sorcar import http_deadline

# The deadline of the session whose request this thread is making: urllib3
# makes a connection deep inside a request, where nothing of the session can
# be reached.
_OF_THREAD = threading.local()


class WatchedConnection(urllib3.connection.HTTPConnection):
    """Connection mixin: the TCP socket ends with the deadline of its thread's session."""

    def _new_conn(self) -> socket.socket:
        """Make the connection's TCP socket and put it under the deadline, before any TLS.

        Raises:
            TimeoutError: The deadline has expired; the socket is closed unused.
        """
        sock = super()._new_conn()
        deadline = getattr(_OF_THREAD, "deadline", None)
        if deadline is not None:
            try:
                deadline.watch(sock)
            except TimeoutError:
                sock.close()
                raise
        return sock


class _HTTPConnection(WatchedConnection, urllib3.connection.HTTPConnection):
    """A plain-HTTP connection under its session's deadline."""


class _HTTPSConnection(WatchedConnection, urllib3.connection.HTTPSConnection):
    """A TLS connection under its session's deadline."""


class _HTTPPool(connectionpool.HTTPConnectionPool):
    """Pool of :class:`_HTTPConnection` connections."""

    # A genuine urllib3 HTTPConnection subclass; pyright cannot see that it
    # satisfies the pool's structural protocol.
    ConnectionCls = _HTTPConnection  # pyright: ignore[reportAssignmentType]


class _HTTPSPool(connectionpool.HTTPSConnectionPool):
    """Pool of :class:`_HTTPSConnection` connections."""

    ConnectionCls = _HTTPSConnection  # pyright: ignore[reportAssignmentType]


class WatchedAdapter(HTTPAdapter):
    """Requests adapter whose connections end with their session's deadline.

    Attributes:
        pools: The connection pool class of each scheme; those of a
            subclass make connections that are :class:`WatchedConnection`\\ s too.
    """

    pools: dict[str, type] = {"http": _HTTPPool, "https": _HTTPSPool}

    def init_poolmanager(self, *args: Any, **kwargs: Any) -> None:
        """Build the pool manager, then swap in the adapter's pool classes.

        Args:
            *args: Positional pool-manager options from HTTPAdapter.
            **kwargs: Keyword pool-manager options from HTTPAdapter.
        """
        super().init_poolmanager(*args, **kwargs)
        self.poolmanager.pool_classes_by_scheme = self.pools


@contextlib.contextmanager
def session_within(
    seconds: float, adapter: type[WatchedAdapter] = WatchedAdapter
) -> Iterator[requests.Session]:
    """Yield a session whose requests, made on this thread, end within *seconds* in all.

    The session is immune to the environment (no proxy, no ``.netrc``),
    as a request that carries a credential must be.  When the time is up
    its connections are shut down and it gets no new one, so nothing more
    is sent and no read waits any longer.

    Args:
        seconds: The time the block has for all its requests together.
        adapter: The adapter the session sends with.

    Raises:
        requests.Timeout: The time was up before the block was done:
            whatever the block made of its cut connections, an error or
            an answer that ends where it was cut, says nothing of the server.
        RuntimeError: The deadline could not be started; nothing was sent.
    """
    late = f"the exchange was not over within {seconds:g}s"
    deadline = http_deadline.Deadline(seconds)
    before = getattr(_OF_THREAD, "deadline", None)
    _OF_THREAD.deadline = deadline
    session = requests.Session()
    session.trust_env = False
    session.mount("http://", adapter())
    session.mount("https://", adapter())
    try:
        yield session
    except Exception as cut:
        if deadline.expired and not isinstance(cut, requests.Timeout):
            # Without the cut's own text: it can name the URL, credential and all.
            raise requests.Timeout(late) from None
        raise
    finally:
        _OF_THREAD.deadline = before
        session.close()
        deadline.close()
    if deadline.expired:
        raise requests.Timeout(late)
