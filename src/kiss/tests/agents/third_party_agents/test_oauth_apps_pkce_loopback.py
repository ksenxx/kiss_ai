# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the KISS OAuth app registry and the PKCE loopback flow.

Covers ``kiss.agents.third_party_agents._oauth_apps`` and the
``PkceProvider`` / ``LoopbackPkceSession`` / ``_loopback_step`` additions
to ``kiss.agents.third_party_agents._device_auth``.  Every test runs a
real local token endpoint (``http.server`` on a thread) and plays the
browser by issuing real HTTP GETs to the session's loopback callback.

Each test binds its redirect server on a free port through the
``redirect_uri`` constructor parameter instead of the fixed production
port 53682, so parallel test processes never collide.

Unreachable branch: ``redirect.port or 80`` in ``LoopbackPkceSession``
falls back to port 80 for a redirect URI without a port; binding port 80
needs root, so that fallback is not exercised here.
"""

from __future__ import annotations

import base64
import concurrent.futures
import errno
import hashlib
import socket
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Iterator
from functools import partial
from typing import Any, cast
from urllib.parse import parse_qs, parse_qsl, urlsplit

import pytest
import requests

from kiss.agents.sorcar.channel_workspace import use_workspace
from kiss.agents.third_party_agents import _oauth_apps
from kiss.agents.third_party_agents._backend_utils import ThreadedHTTPServer
from kiss.agents.third_party_agents._device_auth import (
    ConsentSession,
    LoopbackPkceSession,
    PkceProvider,
    TokenGrant,
    _CallbackHandler,
    _loopback_step,
    consent_instructions,
)
from kiss.tests.agents.third_party_agents.recording_http import RecordingHandler, serving
from kiss.tests.conftest import (
    IS_WINDOWS,
    find_free_port,
    nproc_limit_lowered_to_one,
    thread_start_can_be_starved,
)
from kiss.tests.server.pause import Pause, on_thread

# ---------------------------------------------------------------------------
# Local token endpoint
# ---------------------------------------------------------------------------


class _TokenHandler(RecordingHandler):
    """Records every POSTed form and answers with the configured reply."""

    def do_POST(self) -> None:  # noqa: N802 - http.server naming
        form = dict(parse_qsl(self._read_raw().decode()))
        server = cast(_TokenServer, self.server)
        server.forms.append(form)
        status, body = server.reply
        self._json(status, body)


class _TokenServer(ThreadedHTTPServer):
    """Token endpoint whose reply a test can choose."""

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _TokenHandler)
        self.forms: list[dict[str, str]] = []
        self.reply: tuple[int, dict[str, Any]] = (
            200,
            {"access_token": "at-123", "refresh_token": "rt-456", "expires_in": 3600},
        )

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}"


@pytest.fixture
def token_server() -> Iterator[_TokenServer]:
    with serving(_TokenServer()) as server:
        yield server


@pytest.fixture
def service() -> Iterator[str]:
    """A unique service name whose session is cancelled after the test."""
    name = f"pkce_{uuid.uuid4().hex[:8]}"
    try:
        yield name
    finally:
        ConsentSession.cancel_active(name)


def _port(session: LoopbackPkceSession) -> int:
    """Return the loopback port a session's redirect URI is bound to."""
    return int(urlsplit(session.redirect_uri).port or 80)


def _start(
    service: str,
    server: _TokenServer,
    port: int | None = None,
    path: str = "/callback",
    lifetime: float = 30.0,
    register: bool = True,
) -> LoopbackPkceSession:
    """Register a PKCE session bound to a loopback redirect server.

    With ``port=None`` a free port is picked and, because another process
    may grab it between the probe and the bind, ``EADDRINUSE`` is retried
    with a fresh port a bounded number of times.  An explicit ``port`` is
    bound exactly once so tests about port conflicts see the real error.
    ``register=False`` leaves the registration to the test.
    """
    provider = PkceProvider(
        authorize_url=f"{server.base}/authorize", token_url=f"{server.base}/token"
    )
    for attempt in range(5):
        chosen = find_free_port() if port is None else port
        try:
            session = LoopbackPkceSession(
                service,
                provider,
                "public-client-id",
                f"http://localhost:{chosen}{path}",
                {"scope": "chat:write users:read", "user_scope": "chat:write"},
                lifetime=lifetime,
            )
        except OSError as exc:
            if port is not None or exc.errno != errno.EADDRINUSE or attempt == 4:
                raise
            continue
        if register:
            session.register()
        return session
    raise AssertionError("unreachable")


def _query(session: LoopbackPkceSession) -> dict[str, str]:
    parts = urlsplit(session.verification_uri)
    return {k: v[0] for k, v in parse_qs(parts.query).items()}


def _can_bind(port: int) -> bool:
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", port))
        except OSError:
            return False
        return True


# ---------------------------------------------------------------------------
# _oauth_apps
# ---------------------------------------------------------------------------


def test_loopback_redirect_constant() -> None:
    assert _oauth_apps.LOOPBACK_PORT == 53682
    assert _oauth_apps.LOOPBACK_REDIRECT_URI == "http://localhost:53682/callback"


def test_oauth_client_id_env_override_wins(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KISS_SLACK_CLIENT_ID", "  12345.67890  ")
    assert _oauth_apps.oauth_client_id("slack") == "12345.67890"


def test_oauth_client_id_blank_env_falls_back_to_embedded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KISS_GITHUB_CLIENT_ID", "   ")
    assert _oauth_apps.oauth_client_id("github") == _oauth_apps.KISS_OAUTH_CLIENT_IDS["github"]
    monkeypatch.delenv("KISS_GITHUB_CLIENT_ID")
    assert _oauth_apps.oauth_client_id("github") == _oauth_apps.KISS_OAUTH_CLIENT_IDS["github"]


def test_oauth_client_id_unknown_provider_is_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KISS_NOSUCHPROVIDER_CLIENT_ID", raising=False)
    assert _oauth_apps.oauth_client_id("nosuchprovider") == ""


def test_missing_client_id_error_names_env_var() -> None:
    message = _oauth_apps.missing_client_id_error("msteams", "Microsoft Teams")
    assert "KISS_MSTEAMS_CLIENT_ID" in message
    assert "Microsoft Teams OAuth app" in message
    assert "_oauth_apps.py" in message


# ---------------------------------------------------------------------------
# LoopbackPkceSession
# ---------------------------------------------------------------------------


def test_pkce_happy_path(token_server: _TokenServer, service: str) -> None:
    session = _start(service, token_server)
    port = _port(session)
    query = _query(session)
    assert session.verification_uri.startswith(f"{token_server.base}/authorize?")
    assert query["response_type"] == "code"
    assert query["client_id"] == "public-client-id"
    assert query["redirect_uri"] == f"http://localhost:{port}/callback"
    assert query["code_challenge_method"] == "S256"
    assert query["scope"] == "chat:write users:read"
    assert query["user_scope"] == "chat:write"
    assert session.loopback is True

    resp = requests.get(
        f"http://127.0.0.1:{port}/callback",
        params={"code": "auth-code-1", "state": query["state"]},
        timeout=10,
    )
    assert resp.status_code == 200
    assert "Sign-in received" in resp.text

    finished, status = ConsentSession.finish(service, wait_seconds=15)
    assert status == "ok"
    assert finished is session
    assert session.result == {
        "access_token": "at-123",
        "refresh_token": "rt-456",
        "expires_in": 3600,
    }
    assert TokenGrant.from_session(session).access_token == "at-123"

    assert len(token_server.forms) == 1
    form = token_server.forms[0]
    assert form["grant_type"] == "authorization_code"
    assert form["code"] == "auth-code-1"
    assert form["client_id"] == "public-client-id"
    assert form["redirect_uri"] == f"http://localhost:{port}/callback"
    assert "client_secret" not in form
    digest = hashlib.sha256(form["code_verifier"].encode()).digest()
    assert base64.urlsafe_b64encode(digest).rstrip(b"=").decode() == query["code_challenge"]

    # The finished session released the redirect port and its ownership.
    assert LoopbackPkceSession._port_owner is not session
    assert _can_bind(port)


def test_pkce_state_mismatch_refused(token_server: _TokenServer, service: str) -> None:
    port = _port(_start(service, token_server))
    requests.get(
        f"http://127.0.0.1:{port}/callback", params={"code": "c", "state": "forged"}, timeout=10
    )
    finished, status = ConsentSession.finish(service, wait_seconds=15)
    assert finished is None
    assert status == "sign-in refused (state mismatch)"
    assert token_server.forms == []


def test_pkce_access_denied_redirect(token_server: _TokenServer, service: str) -> None:
    session = _start(service, token_server)
    port = _port(session)
    requests.get(
        f"http://127.0.0.1:{port}/callback",
        params={
            "error": "access_denied",
            "error_description": "The user denied the request",
            "state": _query(session)["state"],
        },
        timeout=10,
    )
    finished, status = ConsentSession.finish(service, wait_seconds=15)
    assert finished is None
    assert status == "sign-in refused (access_denied: The user denied the request)"
    assert token_server.forms == []


def test_pkce_slack_style_ok_false(token_server: _TokenServer, service: str) -> None:
    token_server.reply = (200, {"ok": False, "error": "invalid_code"})
    session = _start(service, token_server)
    port = _port(session)
    requests.get(
        f"http://127.0.0.1:{port}/callback",
        params={"code": "bad", "state": _query(session)["state"]},
        timeout=10,
    )
    finished, status = ConsentSession.finish(service, wait_seconds=15)
    assert finished is None
    assert status == "code exchange refused (invalid_code)"
    assert token_server.forms[0]["code"] == "bad"


def test_pkce_slack_style_ok_true_is_success(token_server: _TokenServer, service: str) -> None:
    body = {"ok": True, "authed_user": {"access_token": "xoxp-1"}}
    token_server.reply = (200, body)
    session = _start(service, token_server)
    port = _port(session)
    requests.get(
        f"http://127.0.0.1:{port}/callback",
        params={"code": "good", "state": _query(session)["state"]},
        timeout=10,
    )
    finished, status = ConsentSession.finish(service, wait_seconds=15)
    assert status == "ok"
    assert finished is session
    assert session.result == body


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ((400, {"error": "invalid_grant"}), "code exchange refused (invalid_grant)"),
        ((200, {"error": "bad_verifier"}), "code exchange refused (bad_verifier)"),
        ((500, {}), "code exchange refused (HTTP 500)"),
    ],
)
def test_pkce_http_error_and_200_error_field(
    token_server: _TokenServer, service: str, reply: tuple[int, dict[str, Any]], expected: str
) -> None:
    """A refused exchange reports the token endpoint's error, or the HTTP status without one."""
    token_server.reply = reply
    session = _start(service, token_server)
    port = _port(session)
    requests.get(
        f"http://127.0.0.1:{port}/callback",
        params={"code": "c", "state": _query(session)["state"]},
        timeout=10,
    )
    finished, status = ConsentSession.finish(service, wait_seconds=15)
    assert finished is None
    assert status == expected


def test_pkce_wrong_path_404_then_callback_completes(
    token_server: _TokenServer, service: str
) -> None:
    session = _start(service, token_server)
    port = _port(session)
    wrong = requests.get(f"http://127.0.0.1:{port}/not-the-callback?code=x", timeout=10)
    assert wrong.status_code == 404
    finished, status = ConsentSession.finish(service, wait_seconds=1.0)
    assert (finished, status) == (None, "pending")
    assert session._callback is None

    requests.get(
        f"http://127.0.0.1:{port}/callback",
        params={"code": "c2", "state": _query(session)["state"]},
        timeout=10,
    )
    finished, status = ConsentSession.finish(service, wait_seconds=15)
    assert status == "ok"
    assert token_server.forms[0]["code"] == "c2"


def test_pkce_redirect_uri_without_path_uses_root(token_server: _TokenServer, service: str) -> None:
    session = _start(service, token_server, path="")
    port = _port(session)
    assert _query(session)["redirect_uri"] == f"http://localhost:{port}"
    requests.get(
        f"http://127.0.0.1:{port}/",
        params={"code": "root", "state": _query(session)["state"]},
        timeout=10,
    )
    finished, status = ConsentSession.finish(service, wait_seconds=15)
    assert status == "ok"
    assert token_server.forms[0]["redirect_uri"] == f"http://localhost:{port}"


def test_pkce_cancel_releases_port(token_server: _TokenServer, service: str) -> None:
    first = _start(service, token_server)
    port = _port(first)
    assert LoopbackPkceSession._port_owner is first
    first.cancel()
    assert LoopbackPkceSession._port_owner is None
    assert _can_bind(port)

    # A fresh session works after the cancel.  It picks its own port:
    # re-binding ``port`` explicitly would race another test process
    # that may have been handed the released port meanwhile (the
    # same-port takeover is covered by the replacement test below).
    other = f"{service}_b"
    try:
        second = _start(other, token_server)
        assert LoopbackPkceSession._port_owner is second
        requests.get(
            f"http://127.0.0.1:{_port(second)}/callback",
            params={"code": "after-cancel", "state": _query(second)["state"]},
            timeout=10,
        )
        finished, status = ConsentSession.finish(other, wait_seconds=15)
        assert status == "ok"
        assert finished is second
    finally:
        ConsentSession.cancel_active(other)


def test_pkce_second_session_replaces_first(token_server: _TokenServer, service: str) -> None:
    first = _start(service, token_server)
    port = _port(first)
    other = f"{service}_b"
    try:
        # A second session on the same fixed port (another service) takes
        # the port over; the first is cancelled rather than failing to bind.
        second = _start(other, token_server, port)
        assert first._cancelled is True
        assert LoopbackPkceSession._port_owner is second

        finished, status = ConsentSession.finish(service, wait_seconds=15)
        assert (finished, status) == (None, "sign-in failed")

        requests.get(
            f"http://127.0.0.1:{port}/callback",
            params={"code": "second", "state": _query(second)["state"]},
            timeout=10,
        )
        finished, status = ConsentSession.finish(other, wait_seconds=15)
        assert status == "ok"
        assert finished is second
        assert [f["code"] for f in token_server.forms] == ["second"]
    finally:
        ConsentSession.cancel_active(other)


def test_pkce_accounts_of_one_service_share_the_listener(
    token_server: _TokenServer, service: str
) -> None:
    first = _start(service, token_server)
    port = _port(first)
    serving_thread = first._server_thread
    other = f"{service}_b"
    try:
        # The sign-ins of other accounts of the service wait on the first one's listener,
        # which hands each the redirect that carries its state.
        with use_workspace("work"):
            second = _start(service, token_server, port)
        with use_workspace("team"):
            third = _start(service, token_server, port)
        assert LoopbackPkceSession._port_owner is first and first._cancelled is False
        requests.get(
            f"http://127.0.0.1:{port}/callback",
            params={"code": "second", "state": _query(second)["state"]},
            timeout=10,
        )
        with use_workspace("work"):
            assert ConsentSession.finish(service, wait_seconds=15) == (second, "ok")
        # The listening account's sign-in started again ends the first one, whose listener
        # goes to a waiting sign-in as it is: the same thread serves the same open socket.
        again = _start(service, token_server, port)
        assert first._cancelled is True and third._cancelled is False
        assert LoopbackPkceSession._port_owner is third
        assert third._server_thread is serving_thread and serving_thread.is_alive()
        assert requests.get(f"http://127.0.0.1:{port}/nope", timeout=10).status_code == 404
        # Another service takes the port, and every sign-in that waited on the listener ends.
        fourth = _start(other, token_server, port)
        assert LoopbackPkceSession._port_owner is fourth and not serving_thread.is_alive()
        assert third._cancelled is True and again._cancelled is True
        assert ConsentSession.finish(service, wait_seconds=15) == (None, "sign-in failed")
        # So does another account's sign-in whose redirect address is not the listener's:
        # that listener could not hand it its redirect.
        with use_workspace("work"):
            fifth = _start(other, token_server)
        assert fourth._cancelled is True and LoopbackPkceSession._port_owner is fifth
        assert _can_bind(port)
        fifth.cancel()
        assert LoopbackPkceSession._port_owner is None and _can_bind(_port(fifth))
    finally:
        ConsentSession.cancel_active(other)
        for account in ("work", "team"):
            with use_workspace(account):
                ConsentSession.cancel_active(service)
                ConsentSession.cancel_active(other)


def test_pkce_port_in_use_raises_oserror(token_server: _TokenServer, service: str) -> None:
    with socket.socket() as holder:
        holder.bind(("127.0.0.1", 0))
        holder.listen(1)
        port = holder.getsockname()[1]
        provider = PkceProvider(f"{token_server.base}/authorize", f"{token_server.base}/token")
        with pytest.raises(OSError):
            LoopbackPkceSession(service, provider, "cid", f"http://localhost:{port}/callback", {})


def test_pkce_expires_without_redirect(token_server: _TokenServer, service: str) -> None:
    port = _port(_start(service, token_server, lifetime=1.0))
    finished, status = ConsentSession.finish(service, wait_seconds=15)
    assert finished is None
    assert status == "the sign-in request expired before it was approved"
    assert _can_bind(port)


def test_pkce_half_open_connection_does_not_pin_the_port(
    token_server: _TokenServer, service: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The handler's socket timeout is what frees the serving thread; 0.5 s
    # proves the same thing as the production 5 s without the wait.
    monkeypatch.setattr(_CallbackHandler, "timeout", 0.5)
    session = _start(service, token_server)
    port = _port(session)
    # A browser that opens the connection but never finishes its request:
    # the handler's socket timeout must return the serving thread to its
    # stop check instead of blocking on the missing headers forever.
    half_open = socket.create_connection(("127.0.0.1", port), timeout=10)
    try:
        half_open.sendall(b"GET /callback HTTP/1.1\r\n")
        # The handler's socket timeout closes the half-open connection and
        # the serving thread goes back to answering requests on the port
        # it still owns.
        assert half_open.recv(1) == b""
        assert session._server_thread.is_alive()
        assert LoopbackPkceSession._port_owner is session
        assert requests.get(f"http://127.0.0.1:{port}/nope", timeout=10).status_code == 404
        started = time.monotonic()
        session.cancel()  # joins the serving thread
        assert time.monotonic() - started < 5
        assert not session._server_thread.is_alive()
        assert LoopbackPkceSession._port_owner is None
        assert _can_bind(port)
    finally:
        half_open.close()


def test_pkce_concurrent_constructors_leave_one_port_owner(
    token_server: _TokenServer, service: str
) -> None:
    # The port comes from a session that already owns it (``_start`` retries
    # a probed port another process grabbed first); the racing constructors
    # below take it over from that owner, so no bare probe-then-bind remains.
    # The constructor body runs under ``_port_lock``, so the two constructors
    # of a round are serialised and every round is deterministic; four rounds
    # (each costing two 0.25 s ``handle_request`` joins) are enough to pin the
    # repeated take-over.
    seed = _start(service, token_server)
    port = _port(seed)
    provider = seed.provider
    redirect_uri = seed.redirect_uri
    sessions: list[LoopbackPkceSession] = [seed]
    errors: list[BaseException] = []
    lock = threading.Lock()

    def construct(name: str, go: threading.Event) -> None:
        go.wait(30)
        try:
            session = LoopbackPkceSession(name, provider, "cid", redirect_uri, {})
        except BaseException as e:  # noqa: BLE001 - every failure is a test failure
            with lock:
                errors.append(e)
            return
        with lock:
            sessions.append(session)

    try:
        for round_no in range(4):
            go = threading.Event()
            threads = [
                threading.Thread(target=construct, args=(f"race_{round_no}_{i}", go))
                for i in range(2)
            ]
            for thread in threads:
                thread.start()
            go.set()
            for thread in threads:
                thread.join(30)
                assert not thread.is_alive()
            assert errors == []
            pair = sessions[-2:]
            assert len(pair) == 2
            owner = LoopbackPkceSession._port_owner
            assert owner in pair
            loser = pair[0] if pair[1] is owner else pair[1]
            assert loser._cancelled is True
            assert owner._cancelled is False
            assert not loser._server_thread.is_alive()
            assert owner._server_thread.is_alive()
            # Only the owner serves the port.
            assert requests.get(f"http://127.0.0.1:{port}/nope", timeout=10).status_code == 404
    finally:
        for session in sessions:
            session.cancel()
    assert LoopbackPkceSession._port_owner is None
    assert all(not s._server_thread.is_alive() for s in sessions)
    assert _can_bind(port)


def _redirect(port: int, session: LoopbackPkceSession, code: str) -> None:
    """Play the browser: land the redirect that carries *session*'s state on *port*."""
    requests.get(
        f"http://127.0.0.1:{port}/callback",
        params={"code": code, "state": _query(session)["state"]},
        timeout=10,
    )


def test_pkce_sign_in_replaced_before_it_registered_leaves_the_newer_one(
    token_server: _TokenServer, service: str
) -> None:
    """Two sign-ins built in one order and registered in the other: the newer one stays."""
    first = _start(service, token_server, register=False)
    port = _port(first)
    second = _start(service, token_server, port)  # takes the port from the first, and registers
    with pytest.raises(RuntimeError, match="replaced by a newer sign-in"):
        first.register()
    assert first._thread.ident is None and ConsentSession._active[service] is second
    assert second._cancelled is False and LoopbackPkceSession._port_owner is second
    _redirect(port, second, "newer")
    assert ConsentSession.finish(service, wait_seconds=15) == (second, "ok")

    # Two accounts of the service, registered in the reverse of the order they were built
    # in, replace nothing: the one built first holds the listener, the other waits on it.
    holder = _start(service, token_server, register=False)
    port = _port(holder)
    try:
        with use_workspace("work"):
            waiting = _start(service, token_server, port)
        holder.register()
        assert LoopbackPkceSession._port_owner is holder
        assert (holder._cancelled, waiting._cancelled) == (False, False)
        _redirect(port, waiting, "waiting")
        with use_workspace("work"):
            assert ConsentSession.finish(service, wait_seconds=15) == (waiting, "ok")
    finally:
        with use_workspace("work"):
            ConsentSession.cancel_active(service)


def test_pkce_sign_in_replaced_as_it_waited_on_another_account_leaves_the_newer_one(
    token_server: _TokenServer, service: str
) -> None:
    """Of two sign-ins of one account that wait on another's listener, the one built last stays."""
    holder = _start(service, token_server)  # the default account's: it holds the port
    port = _port(holder)
    with use_workspace("work"):
        try:
            older = _start(service, token_server, port, register=False)
            newer = _start(service, token_server, port)
            with pytest.raises(RuntimeError, match="replaced by a newer sign-in"):
                older.register()
            assert older._thread.ident is None and newer._cancelled is False
            _redirect(port, newer, "newer")
            assert ConsentSession.finish(service, wait_seconds=15) == (newer, "ok")
        finally:
            ConsentSession.cancel_active(service)
    # The default account's sign-in went on undisturbed.
    assert LoopbackPkceSession._port_owner is holder and holder._pending()
    _redirect(port, holder, "holder")
    assert ConsentSession.finish(service, wait_seconds=15) == (holder, "ok")


def test_pkce_finish_finds_a_sign_in_that_is_registering_with_its_thread_running(
    token_server: _TokenServer, service: str
) -> None:
    """A finish that arrives while a sign-in starts its poll thread answers ``pending``."""
    session = _start(service, token_server, register=False)
    registering = threading.Thread(target=session.register, daemon=True)
    with (
        Pause(threading.Thread.start.__code__, partial(on_thread, registering)) as pause,
        concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool,
    ):
        registering.start()
        assert pause.paused.wait(30.0)  # held as it starts the session's poll thread
        finishing = pool.submit(ConsentSession.finish, service, 0.0)
        # The finish does not get the session before that thread runs: it waits for the
        # registry, which a session enters started.
        concurrent.futures.wait([finishing], timeout=0.3)
        pause.release()
        assert finishing.result(timeout=30.0) == (None, "pending")
    registering.join(30.0)
    assert not registering.is_alive() and session._thread.is_alive()


@pytest.mark.skipif(
    not thread_start_can_be_starved(), reason="Thread.start cannot be starved on this host"
)
def test_pkce_sign_in_whose_threads_cannot_start_holds_nothing(
    token_server: _TokenServer, service: str
) -> None:
    """With no thread to be had a sign-in is neither registered nor listening."""
    session = _start(service, token_server, register=False)
    port = _port(session)
    with nproc_limit_lowered_to_one(), pytest.raises(RuntimeError, match="thread"):
        session.register()  # its poll thread cannot start
    assert ConsentSession.finish(service)[1].startswith("no sign-in in progress")
    assert LoopbackPkceSession._port_owner is None and _can_bind(port)
    with nproc_limit_lowered_to_one(), pytest.raises(RuntimeError, match="thread"):
        _start(service, token_server, port)  # nor can the thread that serves its listener
    assert service not in ConsentSession._active
    assert LoopbackPkceSession._port_owner is None and _can_bind(port)
    # Nothing is left half-started: the next sign-in works.
    again = _start(service, token_server, port)
    _redirect(port, again, "again")
    assert ConsentSession.finish(service, wait_seconds=15) == (again, "ok")


# What the test below runs in a process of its own: a cancel whose wait for the
# serving thread a SIGINT interrupts, twice, and the sign-in started after each.
_INTERRUPTED_CANCEL = r"""
import signal, socket, sys, threading, time, urllib.error, urllib.request
from http.server import BaseHTTPRequestHandler

from kiss.agents.sorcar.channel_workspace import use_workspace
from kiss.agents.third_party_agents._device_auth import LoopbackPkceSession, PkceProvider

port = int(sys.argv[1])
signal.signal(signal.SIGINT, signal.default_int_handler)  # also where the caller ignores it


def session():
    provider = PkceProvider("http://127.0.0.1:9/authorize", "http://127.0.0.1:9/token")
    return LoopbackPkceSession("svc", provider, "cid", f"http://localhost:{port}/callback", {})


def runs(code, thread):
    # Whether *thread* got to run *code* within 30 seconds, and is still in it.
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        frame = sys._current_frames().get(thread.ident)
        while frame is not None:
            if frame.f_code is code:
                return True
            frame = frame.f_back
        time.sleep(0.005)
    return False


def interrupt_main_in_its_join():
    main = threading.main_thread()
    if runs(threading.Thread.join.__code__, main):  # it waits for the serving thread
        signal.pthread_kill(main.ident, signal.SIGINT)


def interrupted_cancel(owner):
    thread = owner._server_thread
    # A request whose headers do not end keeps the serving thread in its handler.
    browser = socket.create_connection(("127.0.0.1", port), timeout=30)
    browser.sendall(b"GET /nope HTTP/1.1\r\n")
    # Not before the handler has the request: a thread that has not accepted it
    # yet ends at its first look at ``closing``, and the cancel waits for nothing.
    if not runs(BaseHTTPRequestHandler.handle_one_request.__code__, thread):
        raise SystemExit("the serving thread never took the request")
    threading.Thread(target=interrupt_main_in_its_join).start()
    try:
        owner.cancel()
    except KeyboardInterrupt:
        browser.sendall(b"\r\n")
        browser.makefile("rb").read()  # answered: the serving thread goes on to its end
        browser.close()
        thread.join(10)
        return
    raise SystemExit("the cancel was not interrupted")


def listening():
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{port}/nope", timeout=10)
    except urllib.error.HTTPError as error:
        return error.code == 404
    return False


first = session()
interrupted_cancel(first)
second = session()  # ends what the interrupt left of the first's cancel, then listens
assert LoopbackPkceSession._port_owner is second and listening()
interrupted_cancel(second)
with use_workspace("work"):
    other = session()  # another account's does not wait on a listener that is closing
assert LoopbackPkceSession._port_owner is other and listening()
other.cancel()
assert LoopbackPkceSession._port_owner is None
socket.create_server(("127.0.0.1", port)).close()
print("the port was free in the end")
"""


@pytest.mark.skipif(IS_WINDOWS, reason="needs a SIGINT sent to the main thread")
def test_pkce_cancel_interrupted_in_its_wait_leaves_the_port_to_the_next_sign_in() -> None:
    """A cancel interrupted while its listener closes does not make the next sign-in spin.

    In a process of its own, ended after two minutes: the interrupt is a
    real SIGINT, and a sign-in that spins under the port lock would hold
    every later test of this process.
    """
    result = subprocess.run(
        [sys.executable, "-c", _INTERRUPTED_CANCEL, str(find_free_port())],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.stdout.strip() == "the port was free in the end", result.stderr


# ---------------------------------------------------------------------------
# _loopback_step / consent_instructions
# ---------------------------------------------------------------------------


def test_loopback_step_only_for_loopback_sessions(token_server: _TokenServer, service: str) -> None:
    plain = ConsentSession("plain", 60.0, 1.0)
    assert _loopback_step(plain) == ""
    plain.verification_uri = "https://example.test/device"
    assert "curl" not in consent_instructions("plain", "Plain", plain)

    session = _start(service, token_server)
    step = _loopback_step(session)
    assert "ANOTHER device" in step
    assert "curl -s '<pasted URL>'" in step
    text = consent_instructions(service, "Slack", session, opened_in="default_browser")
    assert text.endswith(step)
    text = consent_instructions(service, "Slack", session, opened_in="browser_tab")
    assert text.endswith(step)
    assert session.verification_uri in text
    assert f"finish_{service}_auth()" in text
