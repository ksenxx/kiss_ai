# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E: a request under a ``Deadline`` ends when the deadline does, whatever its server does.

The server here is the worst case for the request's thread: it takes the
request and then says nothing, so the thread waits in one read that only
the deadline or the socket's timeout ends.  A server that drips its answer
is in ``test_link_preview`` and ``test_visitor_login``.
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

from kiss.server import http_deadline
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
        with http_deadline.opener(deadline).open(url, timeout=timeout) as reply:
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
    yield f"{request.param}://127.0.0.1:{listener.getsockname()[1]}/", asked
    release.set()
    server.join()
    listener.close()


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
    url, _ = held
    deadline = http_deadline.Deadline(WAIT_SECONDS * 2)
    outcome: list[object] = []
    started = time.monotonic()
    _ask(url, deadline, 1.0, outcome)
    assert 0.9 <= time.monotonic() - started < WAIT_SECONDS / 3
    assert not deadline.expired
    assert len(outcome) == 1 and isinstance(outcome[0], TimeoutError), outcome
