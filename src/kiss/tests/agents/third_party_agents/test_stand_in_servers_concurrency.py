# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Concurrency and fault regressions of the stand-in servers the third-party tests share.

Every test drives the real stand-in over loopback sockets.  Requests that
must overlap are lined up at the stand-in's own lock: the test holds it
until every request has arrived, so they contend for it when it is released.
A thread that cannot start is a real one, under a lowered ``RLIMIT_NPROC``.
"""

from __future__ import annotations

import base64
import hashlib
import imaplib
import re
import socket
import ssl
import struct
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from functools import partial
from operator import attrgetter
from pathlib import Path
from types import CodeType
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest
import requests

from kiss.tests.agents.third_party_agents.email_test_utils import (
    _ImapLiteServer,
    _make_ssl_context,
    _TlsLiteServer,
    raw_plain,
)
from kiss.tests.agents.third_party_agents.google_test_utils import (
    CLIENT_ID,
    CLIENT_SECRET,
    REFRESH_TOKEN,
    GoogleServer,
)
from kiss.tests.agents.third_party_agents.recording_http import (
    RecordingHandler,
    RecordingServer,
    recording_server,
    send_pieces,
    serving,
)
from kiss.tests.agents.third_party_agents.telegram_bot_api import (
    TOKEN,
    BotApiServer,
    _BotApiHandler,
)
from kiss.tests.conftest import (
    in_call,
    nproc_limit_lowered_to_one,
    thread_start_can_be_starved,
    wait_for,
)
from kiss.tests.server.pause import CallSeen

_REDIRECT = "http://127.0.0.1:1/callback"

starved = pytest.mark.skipif(
    not thread_start_can_be_starved(), reason="Thread.start cannot be starved on this host"
)


def _answers_once_released(
    lock: threading.Lock, arrived: Callable[[], bool], *calls: Callable[[], Any]
) -> list[Any]:
    """Run *calls* at once, held at *lock* until *arrived* holds; return their results in order."""
    with ThreadPoolExecutor(len(calls)) as pool:
        with lock:
            pending = [pool.submit(call) for call in calls]
            assert wait_for(arrived, 10), "the requests did not reach the stand-in"
        return [answer.result(10) for answer in pending]


def _answers_once_all_ask(
    lock: threading.Lock, *calls: tuple[CodeType, Callable[[], Any]]
) -> list[Any]:
    """Run *calls* held at *lock* until each has asked for it; return their results in order.

    A call comes with the code in which the stand-in takes *lock* for it.
    Each is started once the one before was seen asking for the lock
    there, and the lock is let go when the last one was: a stand-in that
    serves a call without the lock fails the test.
    """
    with ThreadPoolExecutor(len(calls)) as pool:
        with lock:
            pending = []
            for code, call in calls:
                with CallSeen(code, type(lock).__enter__, lock) as asking:
                    pending.append(pool.submit(call))
                    assert asking.seen.wait(10), "a call did not ask for the stand-in's lock"
        return [answer.result(10) for answer in pending]


# ---------------------------------------------------------------- Google


def _refreshes_wait(google: GoogleServer) -> bool:
    """Return whether two refreshes are recorded and their handlers are in ``_refresh``."""
    waiting = sum(in_call(thread, "_refresh") for thread in threading.enumerate())
    return len(google.token_requests("refresh_token")) == 2 and waiting >= 2


def test_two_refreshes_of_one_rotating_grant_give_one_token() -> None:
    """Two refreshes presenting one rotating token at once: one is served, one refused."""
    with serving(GoogleServer()) as google:
        google.rotate = True
        google.refresh_tokens[REFRESH_TOKEN] = {"scope-a"}
        form = {"client_id": CLIENT_ID, "client_secret": CLIENT_SECRET}
        form |= {"grant_type": "refresh_token", "refresh_token": REFRESH_TOKEN}
        refresh = partial(requests.post, f"{google.base_url}/token", data=form, timeout=10)
        answers = _answers_once_released(
            google.lock, partial(_refreshes_wait, google), refresh, refresh
        )
        assert sorted(answer.status_code for answer in answers) == [200, 400]
        served, refused = sorted(answers, key=attrgetter("status_code"))
        assert served.json()["refresh_token"] == f"{REFRESH_TOKEN}-1"
        assert refused.json()["error"] == "invalid_grant"
        assert google.refreshes == 1
        assert google.refresh_tokens == {f"{REFRESH_TOKEN}-1": {"scope-a"}}


def _allow(google: GoogleServer, flow: str) -> str:
    """Ask for the scope *flow* and press Allow; return the code the redirect carries.

    The flow's name is also its ``state`` and its PKCE verifier, so only the
    code of this very consent can be exchanged with it.
    """
    challenge = base64.urlsafe_b64encode(hashlib.sha256(flow.encode()).digest()).rstrip(b"=")
    asked = {"client_id": CLIENT_ID, "redirect_uri": _REDIRECT, "scope": flow, "state": flow}
    asked |= {"code_challenge": challenge.decode(), "code_challenge_method": "S256"}
    page = requests.get(f"{google.base_url}/o/oauth2/v2/auth", params=asked, timeout=10)
    request = re.search(r'name="request" value="(\d+)"', page.text)
    assert request is not None, page.text
    landed = requests.get(
        f"{google.base_url}/consent",
        params={"request": request[1], "choice": "allow"},
        allow_redirects=False,
        timeout=10,
    )
    answer = parse_qs(urlsplit(landed.headers["Location"]).query)
    assert answer["state"] == [flow], answer
    return answer["code"][0]


def _exchange(google: GoogleServer, flow: str, code: str) -> requests.Response:
    """Exchange *code* as the client of the consent *flow*."""
    form = {"client_id": CLIENT_ID, "client_secret": CLIENT_SECRET, "code": code}
    form |= {"grant_type": "authorization_code", "redirect_uri": _REDIRECT, "code_verifier": flow}
    return requests.post(f"{google.base_url}/token", data=form, timeout=10)


def test_a_consent_code_is_not_issued_again_while_a_later_one_is_pending() -> None:
    """Consents A and B, A exchanged, consent C: B and C keep codes and grants of their own."""
    with serving(GoogleServer()) as google:
        code_a, code_b = _allow(google, "flow-a"), _allow(google, "flow-b")
        assert _exchange(google, "flow-a", code_a).json()["scope"] == "flow-a"
        code_c = _allow(google, "flow-c")
        assert len({code_a, code_b, code_c}) == 3
        assert _exchange(google, "flow-c", code_c).json()["scope"] == "flow-c"
        assert _exchange(google, "flow-b", code_b).json()["scope"] == "flow-b"
        assert google.codes == {}


# -------------------------------------------------------------- Telegram


def test_overlapping_confirmations_never_put_an_update_back() -> None:
    """A poll from offset 1 overlapping one that confirms both updates leaves none queued."""
    with recording_server(_BotApiHandler, BotApiServer) as server:
        server.confirms = True
        both = [{"update_id": 1}, {"update_id": 2}]
        server.updates = list(both)
        url = f"{server.base_url}/bot{TOKEN}/getUpdates"
        handler = _BotApiHandler.do_POST.__code__
        older, newer = _answers_once_all_ask(
            server.lock,
            (handler, partial(requests.post, url, json={"offset": 1}, timeout=10)),
            (handler, partial(requests.post, url, json={"offset": 3}, timeout=10)),
        )
        assert (older.status_code, newer.status_code) == (200, 200)
        assert older.json()["result"] in (both, [])  # served before the confirmation, or after
        assert newer.json()["result"] == []
        assert server.updates == []
        assert requests.post(url, json={"offset": 1}, timeout=10).json()["result"] == []
        assert sorted(request["json"]["offset"] for request in server.requests) == [1, 1, 3]


# ------------------------------------------------------------ IMAP over TLS


def _inbox(port: int) -> imaplib.IMAP4_SSL:
    """Log a real IMAP client in to the stand-in on *port* and select its INBOX."""
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE
    client = imaplib.IMAP4_SSL("127.0.0.1", port, ssl_context=context, timeout=10)
    client.login("bot@example.com", "app-password")
    client.select("INBOX")
    return client


def test_expunge_during_fetch_and_store_keeps_every_uid_its_own_message(tmp_path: Path) -> None:
    """UID 1 expunged while UID 2 is fetched and flagged: body and flag stay with UID 2."""
    imap = _ImapLiteServer(_make_ssl_context(tmp_path))
    try:
        bodies = {uid: raw_plain(Subject=f"message {uid}") for uid in (1, 2, 3)}
        for uid, raw in bodies.items():
            imap.add_message(raw, f"<m{uid}@example.com>")
        reader, writer = _inbox(imap.port), _inbox(imap.port)
        serve, expunge = _ImapLiteServer._serve.__code__, _ImapLiteServer.expunge.__code__
        fetched, stored, _ = _answers_once_all_ask(
            imap._mailbox_lock,
            (serve, partial(reader.uid, "FETCH", "2", "(BODY.PEEK[])")),
            (serve, partial(writer.uid, "STORE", "2", "+FLAGS", "(\\Seen)")),
            (expunge, partial(imap.expunge, 1)),
        )
        label, body = fetched[1][0]
        assert fetched[0] == stored[0] == "OK"
        assert b"UID 2 " in label and body == bodies[2]
        assert [(m["uid"], m["seen"], m["raw"]) for m in imap.messages] == [
            (2, True, bodies[2]),
            (3, False, bodies[3]),
        ]
        assert imap.stored_flags == ["+FLAGS (\\Seen)"]
        assert reader.logout()[0] == writer.logout()[0] == "BYE"
    finally:
        imap.close()


def _server_in(error: BaseException) -> _TlsLiteServer:
    """Return the stand-in whose constructor raised *error*, from the traceback that keeps it."""
    trace = error.__traceback__
    while trace is not None:
        owner = trace.tb_frame.f_locals.get("self")
        if isinstance(owner, _TlsLiteServer):
            return owner
        trace = trace.tb_next
    raise AssertionError("no stand-in constructor in the traceback")


@starved
def test_tls_stand_in_closes_its_listener_when_its_accept_thread_cannot_start(
    tmp_path: Path,
) -> None:
    """The half-built server a failed start leaves in the traceback holds no open listener."""
    context = _make_ssl_context(tmp_path)
    with nproc_limit_lowered_to_one(), pytest.raises(RuntimeError) as denied:
        _ImapLiteServer(context)
    assert _server_in(denied.value)._sock.fileno() == -1


@starved
def test_tls_stand_in_refuses_a_peer_it_has_no_thread_for(tmp_path: Path) -> None:
    """A peer whose handler thread cannot start is closed and not tracked; the next is served."""
    imap = _ImapLiteServer(_make_ssl_context(tmp_path))
    try:
        with (
            nproc_limit_lowered_to_one(),
            socket.create_connection(("127.0.0.1", imap.port), timeout=10) as peer,
        ):
            assert peer.recv(1) == b""  # closed with no handshake
        assert imap._handlers == [] and imap._thread.is_alive()
        assert _inbox(imap.port).logout()[0] == "BYE"
    finally:
        imap.close()  # joins every tracked handler: an unstarted one would raise here


# ------------------------------------------------------ recording HTTP helpers


@starved
def test_serving_closes_a_server_whose_thread_cannot_start() -> None:
    """The bound server is closed while the failed start's exception is still held."""
    server = RecordingServer(("127.0.0.1", 0), RecordingHandler)
    try:
        with nproc_limit_lowered_to_one(), pytest.raises(RuntimeError) as denied:
            with serving(server):
                pytest.fail("served without a thread")
        assert denied.value.__traceback__ is not None and server.fileno() == -1
    finally:
        server.server_close()


def _serve_one(
    listener: socket.socket,
    answer: Callable[[socket.socket, threading.Event], None],
    done: threading.Event,
    closed: threading.Event,
) -> None:
    """Accept one connection of *listener* for *answer* to serve; set *closed* once it is closed."""
    try:
        conn, _ = listener.accept()
    except OSError:  # no client came within the listener's timeout
        return
    with conn, suppress(ConnectionError):  # the client may leave first
        conn.settimeout(10)
        answer(conn, done)
    closed.set()


@contextmanager
def _peer(
    answer: Callable[[socket.socket, threading.Event], None],
    closed: threading.Event | None = None,
) -> Iterator[int]:
    """Yield the port of a loopback listener whose one connection *answer* serves on a thread.

    *answer* gets the connection and an event set when the test is done with it;
    *closed*, when given, is set once the peer has closed the connection.
    """
    done = threading.Event()
    with socket.create_server(("127.0.0.1", 0)) as listener:
        listener.settimeout(10)
        serve = (listener, answer, done, closed or threading.Event())
        thread = threading.Thread(target=_serve_one, args=serve, daemon=True)
        thread.start()
        try:
            yield listener.getsockname()[1]
        finally:
            done.set()
            thread.join(10)
    assert not thread.is_alive(), "the peer's thread did not end"


def _read_request(conn: socket.socket) -> None:
    """Read what the client sends until it ends its upload."""
    while conn.recv(4096):
        pass


def _trickle(conn: socket.socket, done: threading.Event) -> None:
    """Answer one byte every 50 ms, for two seconds, then close."""
    _read_request(conn)
    for _ in range(40):
        if done.wait(0.05):
            return
        conn.sendall(b".")


def _stay_silent(conn: socket.socket, done: threading.Event) -> None:
    """Keep the connection open without an answer until the test is done."""
    _read_request(conn)
    done.wait(30)


def _answer_and_close(conn: socket.socket, done: threading.Event) -> None:
    """Answer ``bye`` and close."""
    _read_request(conn)
    conn.sendall(b"bye")


def _reset(conn: socket.socket, done: threading.Event) -> None:
    """Read the first piece, then reset the connection (a close with ``SO_LINGER`` 0)."""
    conn.recv(4096)
    conn.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))


@pytest.mark.parametrize("answer", [_trickle, _stay_silent])
def test_send_pieces_gives_an_answer_one_deadline_in_all(
    answer: Callable[[socket.socket, threading.Event], None],
) -> None:
    """A server still sending bytes past the deadline times out like one that stays silent."""
    with _peer(answer) as port, pytest.raises(TimeoutError):
        send_pieces(port, [b"request"], timeout=0.5)


def test_send_pieces_returns_what_a_closing_server_answered() -> None:
    """A server that answers and closes within the deadline is no timeout."""
    with _peer(_answer_and_close) as port:
        assert send_pieces(port, [b"request"]) == b"bye"


def _rest_once_closed(pieces: list[bytes], closed: threading.Event) -> Iterator[bytes]:
    """Give the first of *pieces*, and the others (or the end) once the peer has closed."""
    yield pieces[0]
    assert closed.wait(10), "the peer did not close the connection"
    yield from pieces[1:]


@pytest.mark.parametrize("pieces", [[b"one", b"two"], [b"request"]])
def test_send_pieces_takes_a_reset_for_a_close_with_no_answer(pieces: list[bytes]) -> None:
    """A reset met by the next piece, or by the end of the upload, is no answer and no error.

    The sender goes on from its first piece only when the peer has reset the connection.
    """
    closed = threading.Event()
    with _peer(_reset, closed) as port:
        assert send_pieces(port, _rest_once_closed(pieces, closed)) == b""
        assert closed.is_set()
