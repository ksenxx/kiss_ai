# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E: a request under a ``Deadline`` ends when the deadline does, whatever its server does.

The server here is the worst case for the request's thread: it takes the
request and then says nothing, so the thread waits in one read that only
the deadline or the socket's timeout ends.  A server that drips its answer
is in ``test_link_preview`` and ``test_visitor_login``; a name lookup that
stalls, and the cap on stalled lookups, are in ``test_skill_install`` and
``test_speech_download_once_sweep1026``, which give a child process a
resolver that never answers.

Not reached here: the two Windows arms of the module (a blocking socket
with the timeout kept by the socket, and the cancelled wait), which need
Windows' socket calls.
"""

from __future__ import annotations

import http.client
import socket
import ssl
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from kiss.agents.sorcar import http_deadline
from kiss.tests.local_ws import make_test_tls

WAIT_SECONDS = 30.0
"""How long a step of these tests may take before the test has failed."""


def _hold_one_request(
    listener: socket.socket,
    context: ssl.SSLContext | None,
    asked: threading.Event,
    release: threading.Event,
) -> None:
    """Take one connection, read its request and answer nothing until *release* is set."""
    connection, _ = listener.accept()
    connection.settimeout(WAIT_SECONDS)  # an accepted socket blocks for good otherwise
    try:
        if context is not None:
            connection = context.wrap_socket(connection, server_side=True)
        connection.recv(65536)
        asked.set()
        release.wait(WAIT_SECONDS * 2)
    finally:
        connection.close()


def _ask(
    url: str, deadline: http_deadline.Deadline, timeout: float, outcome: list[object]
) -> None:
    """Ask for *url* under *deadline* and append its body, or the error that ended the request."""
    try:
        # direct: the server is on loopback, never behind the environment's proxy.
        with http_deadline.opener(deadline, direct=True).open(url, timeout=timeout) as reply:
            outcome.append(reply.read())
    except (OSError, http.client.HTTPException) as ended:
        outcome.append(ended)
    finally:
        deadline.close()


@pytest.fixture(params=["http", "https"])
def held(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[tuple[str, threading.Event]]:
    """A server that holds its one request back: its URL, and the event set once it was asked."""
    context = None
    if request.param == "https":
        certificate, key, authority = make_test_tls(tmp_path)
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(str(certificate), str(key))
        monkeypatch.setenv("SSL_CERT_FILE", str(authority))
    listener = socket.create_server(("127.0.0.1", 0))
    listener.settimeout(WAIT_SECONDS)
    asked, release = threading.Event(), threading.Event()
    server = threading.Thread(target=_hold_one_request, args=(listener, context, asked, release))
    server.start()
    try:
        yield f"{request.param}://127.0.0.1:{listener.getsockname()[1]}/", asked
    finally:
        release.set()
        server.join(WAIT_SECONDS * 2)
        listener.close()
    assert not server.is_alive(), "the held request's server thread hung"


def test_a_request_that_is_held_back_ends_when_its_deadline_expires(
    held: tuple[str, threading.Event],
) -> None:
    """``expire`` ends the read of an answer that never comes, well before the socket's timeout."""
    url, asked = held
    deadline = http_deadline.Deadline(WAIT_SECONDS * 2)
    outcome: list[object] = []
    asking = threading.Thread(target=_ask, args=(url, deadline, WAIT_SECONDS, outcome))
    asking.start()
    assert asked.wait(WAIT_SECONDS), outcome
    started = time.monotonic()
    deadline.expire()
    asking.join(WAIT_SECONDS * 2)
    assert time.monotonic() - started < WAIT_SECONDS / 3
    assert deadline.expired
    assert len(outcome) == 1 and isinstance(outcome[0], Exception), outcome


def test_a_step_of_a_held_request_ends_at_the_sockets_timeout(
    held: tuple[str, threading.Event],
) -> None:
    """Without the deadline's help a silent server costs the socket's timeout, as a timeout."""
    url, asked = held
    deadline = http_deadline.Deadline(WAIT_SECONDS * 2)
    outcome: list[object] = []
    started = time.monotonic()
    _ask(url, deadline, 1.0, outcome)
    assert 0.9 <= time.monotonic() - started < WAIT_SECONDS / 3
    assert asked.is_set(), "the timeout was not the held server's"
    assert not deadline.expired
    assert len(outcome) == 1 and isinstance(outcome[0], TimeoutError), outcome


def test_a_connect_that_nobody_takes_ends_with_the_deadline_expired() -> None:
    """A connect left waiting has the time the request has left, and no answer after it.

    The listener's queue is full, so a connect to it waits for an answer
    that never comes.  The step's timeout ends that wait a few milliseconds
    before the deadline, as Windows ends the wait of a socket a clock tick
    early: the caller must find the deadline expired all the same, or it
    reports a server that refused where the time was up.
    """
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(0)
    where = listener.getsockname()
    filling = http_deadline.Deadline(WAIT_SECONDS)
    queued: list[socket.socket] = []
    try:
        # Connections nobody accepts, each made from the address the caller names,
        # until the queue is full and one is left waiting.
        try:
            while len(queued) < 64:
                queued.append(filling.connect(where, 0.3, ("127.0.0.1", 0)))
        except TimeoutError:
            pass
        if len(queued) == 64:
            pytest.skip("this system queues every connection, so none is left waiting")
        assert all(made.getsockname()[0] == "127.0.0.1" for made in queued)
        deadline = http_deadline.Deadline(1.0)
        started = time.monotonic()
        try:
            with pytest.raises(TimeoutError):
                deadline.connect(where, 0.99, None)
            assert deadline.expired, time.monotonic() - started
            assert 0.9 <= time.monotonic() - started < WAIT_SECONDS / 3
            with pytest.raises(TimeoutError):  # and nothing is asked for after it
                deadline.connect(where, 0.99, None)
        finally:
            deadline.close()
    finally:
        filling.close()
        for made in queued:
            made.close()
        listener.close()
