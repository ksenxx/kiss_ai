# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests: the users of one daemon do not see each other's connector sign-ins.

One kiss-web daemon serves the owner of the machine and its guests
(:mod:`kiss.core.user_context`) as threads of one process.  Every test
here runs the owner and two guests, A and B, side by side in this
process: each guest has a store and a home of their own in the test's
temp dir, the owner has the test's ``KISS_HOME``.  What one of them
starts, saves or connects, the other two must not see, collect, cancel
or reach.

The provider is a real local HTTP server.  That makes it an address
of this machine, which a guest's requests may not reach
(:func:`kiss.core.guard_proxy.guarded_for_guest`): the owner's
sign-ins run against it for real, and a guest's are refused there
with the guard's reason, which is what these tests assert of them.

What no test reaches: a guest's sign-in whose request fails because
the network is down (it is polled again later, like the owner's, which
``test_a_pending_sign_in_is_collected_and_cancelled_by_its_user_only``
shows with a provider that hangs up).  A guest connects to public
addresses only, so that takes a public server that does not answer.
"""

from __future__ import annotations

import contextlib
import inspect
import json
import logging
import math
import os
import socket
import sqlite3
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, cast
from urllib.parse import parse_qs, parse_qsl, urlsplit

import pytest
import requests
from slack_sdk.errors import SlackApiError

from kiss.agents.sorcar import cron_agent
from kiss.agents.third_party_agents import _kiss_web_launcher
from kiss.agents.third_party_agents._backend_utils import start_http_server, stop_http_server
from kiss.agents.third_party_agents._channel_agent_utils import (
    BaseChannelAgent,
    ChannelConfig,
    ToolMethodBackend,
)
from kiss.agents.third_party_agents._device_auth import (
    DEVICE_CODE_GRANT,
    ConsentSession,
    DeviceFlowProvider,
    DeviceFlowSession,
    LoopbackPkceSession,
    PkceProvider,
    consent_required,
    sign_in_callback,
)
from kiss.agents.third_party_agents.brave import brave_sea
from kiss.agents.third_party_agents.msteams.msteams_sea import MSTeamsAgent
from kiss.agents.third_party_agents.muse_auth._common import muse_auth_dir, muse_auth_enabled
from kiss.agents.third_party_agents.muse_auth.client import MuseAuthError, ensure_daemon
from kiss.agents.third_party_agents.nextcloud import nextcloud_sea
from kiss.agents.third_party_agents.slack import slack_sea
from kiss.agents.third_party_agents.telegram import telegram_sea
from kiss.agents.third_party_agents.whatsapp import whatsapp_sea
from kiss.core import browser_handoff, guest, user_context
from kiss.core.browser_handoff import MY_CHROME, NOT_OPENED, open_for_user, set_user_browser_opener
from kiss.core.config import kiss_home
from kiss.core.user_config import get_custom_model_entry
from kiss.core.user_context import UserContext
from kiss.server import sidebar_panels
from kiss.tests.agents.third_party_agents.recording_http import (
    RecordingHandler,
    RecordingServer,
    recording_server,
)
from kiss.tests.conftest import find_free_port, wait_for

# What the guard says of every address a guest may not connect to.
_PUBLIC_ONLY = "guests reach public addresses only"
# A public address by its number that no network leads to (an ORCHID, RFC 7343).
_UNROUTED = "2001:20::1"
_ROUNDS = 25

# Where the audit hook below notes the processes this process starts:
# the list of the test that listens (the ``spawns`` fixture), else nowhere.
_spawn_log: list[tuple[str, tuple[Any, ...]]] | None = None
_SPAWN_EVENTS = frozenset({
    "subprocess.Popen", "os.posix_spawn", "os.fork", "os.forkpty", "os.exec", "os.spawn",
    "os.system",
})


def _note_spawn(event: str, arguments: tuple[Any, ...]) -> None:
    """Audit hook: note every start of a process while a test listens."""
    if _spawn_log is not None and event in _SPAWN_EVENTS:
        _spawn_log.append((event, arguments))


sys.addaudithook(_note_spawn)


class _ProviderHandler(RecordingHandler):
    """A provider's device and token endpoints, and a page to fetch; every request is recorded."""

    def do_GET(self) -> None:  # noqa: N802 - http.server naming
        if self.record_request(None)["path"].endswith("/room"):  # Nextcloud's check of a login
            self._json(200, {"ocs": {"meta": {"statuscode": 200}, "data": []}})
        else:
            self._reply(200, "a page of the local server", "text/plain")

    def do_POST(self) -> None:  # noqa: N802 - http.server naming
        form = dict(parse_qsl(self._read_raw().decode()))
        login = self.headers.get("Proxy-Authorization", "")
        path = self.record_request(form, proxy_login=login)["path"]
        provider = cast(_Provider, self.server)
        if provider.down:
            self.close_connection = True  # hung up on, without an answer
        elif path == "/api/oauth.v2.access":  # Slack's token endpoint, asked for as of a proxy
            self._json(200, {"ok": True, "access_token": "xoxp-rotated"})
        elif path == "/device":
            self._json(200, {
                "device_code": "device-1", "user_code": "WDJB-MJHT", "interval": 1,
                "verification_uri": f"{provider.base_url}/activate",
            })
        elif path == "/index.php/login/v2":  # Nextcloud's Login Flow v2
            self._json(200, {
                "login": f"{provider.base_url}/login/v2/flow",
                "poll": {"token": "poll-1", "endpoint": f"{provider.base_url}/login/v2/poll"},
            })
        elif path == "/login/v2/poll" and not provider.approved:
            self._json(404, {})
        elif path == "/login/v2/poll":
            self._json(200, {"loginName": "the-owner", "appPassword": "app-password-1"})
        elif form.get("grant_type") == DEVICE_CODE_GRANT and not provider.approved:
            self._json(400, {"error": "authorization_pending"})
        else:
            self._json(200, {"access_token": f"token of {form.get('code') or 'the device'}"})


class _Provider(RecordingServer):
    """The local stand-in for a provider.

    The user approves a device sign-in with ``approved``; while ``down``
    it hangs up on every request.
    """

    approved = False
    down = False

    @property
    def device_flow(self) -> DeviceFlowProvider:
        """The endpoints of its device authorization grant."""
        return DeviceFlowProvider(f"{self.base_url}/device", f"{self.base_url}/token")

    @property
    def pkce(self) -> PkceProvider:
        """The endpoints of its authorization-code grant."""
        return PkceProvider(f"{self.base_url}/authorize", f"{self.base_url}/token")


class _ScriptedSession(ConsentSession):
    """A sign-in that needs no network: its poll answers what the test put in ``answer``."""

    def __init__(self, service: str) -> None:
        super().__init__(service, lifetime=120.0, interval=0.02)
        self.verification_uri = "https://provider.example/activate"
        self.user_code = "WDJB-MJHT"
        self.answer: dict[str, Any] | None = None

    def _poll_once(self) -> dict[str, Any] | None:
        return self.answer


def _guest_context(root: Path, name: str) -> UserContext:
    """Return a guest of the machine whose store and home are new folders under *root*."""
    context = UserContext(f"{name}@example.com", root / name / "store", root / name / "home")
    context.store.mkdir(parents=True)
    context.home.mkdir()
    return context


@pytest.fixture
def guests(tmp_path: Path) -> tuple[UserContext, UserContext]:
    """Guests A and B of a daemon that serves guests (:func:`kiss.core.guest.install`)."""
    guest.install()
    return _guest_context(tmp_path, "a"), _guest_context(tmp_path, "b")


@pytest.fixture
def provider() -> Iterator[_Provider]:
    with recording_server(_ProviderHandler, _Provider) as server:
        yield server


@pytest.fixture
def spawns() -> Iterator[list[tuple[str, tuple[Any, ...]]]]:
    """The processes this process starts during the test: (audit event, its arguments)."""
    global _spawn_log
    _spawn_log = []
    try:
        yield _spawn_log
    finally:
        _spawn_log = None


@pytest.fixture
def service(guests: tuple[UserContext, UserContext]) -> Iterator[str]:
    """A service name of the test's own; what any user left pending for it is cancelled."""
    name = f"svc_{uuid.uuid4().hex[:8]}"
    try:
        yield name
    finally:
        for context in (None, *guests):
            with user_context.use(context):
                ConsentSession.cancel_active(name)


def _pending_for(service: str) -> list[ConsentSession]:
    """Return every user's registered sign-in of *service*."""
    with ConsentSession._registry_lock:
        return [session for session in ConsentSession._active.values()
                if session.service == service]


def _state(session: ConsentSession) -> str:
    """Return the ``state`` a sign-in's page hands the provider, as a browser reads it."""
    return parse_qs(urlsplit(session.verification_uri).query)["state"][0]


# ---------------------------------------------------------------------------
# Pending sign-ins
# ---------------------------------------------------------------------------


def test_a_pending_sign_in_is_collected_and_cancelled_by_its_user_only(
    provider: _Provider, guests: tuple[UserContext, UserContext], service: str,
) -> None:
    a, b = guests
    # A guest's device sign-in at a server of this machine is refused before it is asked.
    with user_context.use(a), pytest.raises(requests.ConnectionError, match=_PUBLIC_ONLY):
        DeviceFlowSession(service, provider.device_flow, "client-id", "read")
    assert provider.requests == []

    # The provider goes down under the owner's first sign-in: a poll
    # without an answer is repeated later, for the owner as ever.
    owner_first = DeviceFlowSession(service, provider.device_flow, "client-id", "read")
    provider.down = True
    owner_first.register()
    assert wait_for(lambda: owner_first._interval > 1.0)
    assert ConsentSession.finish(service, 0.05) == (None, "pending") and not owner_first.error
    provider.down = False

    owner_session = DeviceFlowSession(service, provider.device_flow, "client-id", "read")
    owner_session.register()
    assert owner_first._cancelled
    # A guest who started none has none to collect, and cancels nobody's.
    none_started = (None, f"no sign-in in progress; call authenticate_{service}() first")
    for context in guests:
        with user_context.use(context):
            assert ConsentSession.finish(service, 0.05) == none_started
            ConsentSession.cancel_active(service)
    assert _pending_for(service) == [owner_session] and not owner_session._cancelled
    with user_context.use(a):
        a_first = _ScriptedSession(service)
        a_first.register()
    with user_context.use(b):
        b_session = LoopbackPkceSession(
            service, provider.pkce, "client-id", "http://localhost:1/callback", {},
        )
        b_session.register()
    # Three sign-ins of one service: the owner's under the service name
    # as ever, a guest's under the guest's store as well.
    assert ConsentSession._active[service] is owner_session
    assert ConsentSession._active[(str(a.store), service)] is a_first
    assert ConsentSession._active[(str(b.store), service)] is b_session
    for whose in (None, a, b):
        with user_context.use(whose):
            assert ConsentSession.finish(service, 0.05) == (None, "pending")

    # A starts over: A's earlier sign-in is cancelled, nobody else's.
    with user_context.use(a):
        a_session = _ScriptedSession(service)
        a_session.register()
    assert a_first._cancelled
    assert not owner_session._cancelled and not b_session._cancelled

    # B gives up: B has none any more, A's and the owner's stay.
    with user_context.use(b):
        ConsentSession.cancel_active(service)
        assert ConsentSession.finish(service, 0.05) == none_started
    assert b_session._cancelled
    assert not a_session._cancelled and not owner_session._cancelled

    # B starts again, so each of the three has one pending.  A's approval
    # lands: A collects A's own, and the other two are still pending.
    with user_context.use(b):
        b_again = _ScriptedSession(service)
        b_again.register()
    a_session.answer = {"access_token": "a-token"}
    with user_context.use(a):
        assert ConsentSession.finish(service, 30.0) == (a_session, "ok")
    assert a_session.result == {"access_token": "a-token"}
    for context in (None, b):
        with user_context.use(context):
            assert ConsentSession.finish(service, 0.05) == (None, "pending")
    # The owner's approval lands.  Until the owner collects it, it is not
    # A's to collect or cancel, who has none pending any more, nor B's.
    provider.approved = True
    assert wait_for(lambda: owner_session.result is not None)
    with user_context.use(a):
        assert ConsentSession.finish(service, 0.05) == none_started
        ConsentSession.cancel_active(service)
    with user_context.use(b):
        assert ConsentSession.finish(service, 0.05) == (None, "pending")
    assert ConsentSession.finish(service, 30.0) == (owner_session, "ok")
    assert owner_session.result == {"access_token": "token of the device"}
    assert _pending_for(service) == [b_again]
    # The provider heard from the owner alone: two sign-ins and their polls.
    assert {request["body"]["client_id"] for request in provider.requests} == {"client-id"}
    assert provider.paths()[:3] == ["/device", "/token", "/device"]
    assert set(provider.paths()[3:]) == {"/token"}


def _sign_in_repeatedly(
    context: UserContext | None, service: str, gate: threading.Barrier, outcomes: list[Any],
) -> None:
    """As *context*, start a sign-in of *service*, start over, collect it, and give one up.

    Runs :data:`_ROUNDS` rounds together with the other users of
    *gate*; every round's outcome is appended to *outcomes*.
    """
    with user_context.use(context):
        gate.wait(timeout=60)
        for number in range(_ROUNDS):
            abandoned = _ScriptedSession(service)
            abandoned.register()
            session = _ScriptedSession(service)
            session.register()
            session.answer = {"user": str(context and context.user), "round": number}
            collected, status = ConsentSession.finish(service, 60.0)
            given_up = _ScriptedSession(service)
            given_up.register()
            ConsentSession.cancel_active(service)
            outcomes.append((
                abandoned._cancelled, collected is session, status, session._cancelled,
                given_up._cancelled, ConsentSession.finish(service, 0.0)[0],
            ))


def test_three_users_sign_in_to_one_service_at_once(
    guests: tuple[UserContext, UserContext], service: str,
) -> None:
    users = (None, *guests)
    gate = threading.Barrier(len(users))
    outcomes: list[list[Any]] = [[] for _ in users]
    threads = [
        threading.Thread(target=_sign_in_repeatedly, args=(context, service, gate, outcome))
        for context, outcome in zip(users, outcomes)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=120)
    # Every round of every user: only the user's own earlier sign-in was
    # cancelled by the new one, the user collected their own, and the one
    # they gave up was theirs.
    for outcome in outcomes:
        assert outcome == [(True, True, "ok", False, True, None)] * _ROUNDS
    assert _pending_for(service) == []


def _finds_no_nextcloud_sign_in(context: UserContext, server: str) -> None:
    """Assert that a run of guest *context* has no Nextcloud sign-in to collect or to drop.

    It tries with the Nextcloud tools a guest's run holds, *server*
    being a Nextcloud server of this machine.
    """
    with user_context.use(context):
        tools = {tool.__name__: tool for tool in nextcloud_sea.NextcloudTalkAgent()._get_tools()}
        assert json.loads(tools["finish_nextcloud_auth"]())["error"] == (
            "Nextcloud sign-in failed: no sign-in in progress; call authenticate_nextcloud() first"
        )
        # Clearing the connection, and a login typed by hand, drop the
        # sign-in their user has pending; a guest's own is refused there.
        assert tools["clear_nextcloud_auth"]() == "Nextcloud authentication cleared."
        typed = json.loads(tools["authenticate_nextcloud"](server, "a-name", "a-password"))
        assert typed["error"].startswith("Authentication failed: ConnectionError")
        assert _PUBLIC_ONLY in json.loads(tools["authenticate_nextcloud"](server))["error"]
        assert nextcloud_sea._config.load() is None


def test_a_nextcloud_sign_in_is_collected_and_cancelled_by_its_user_only(
    provider: _Provider, guests: tuple[UserContext, UserContext], monkeypatch: pytest.MonkeyPatch,
) -> None:
    a, b = guests
    # Without the credential daemon the owner's app password is kept in the owner's file.
    monkeypatch.setenv("KISS_MUSE_AUTH", "0")
    owner_tools = {tool.__name__: tool for tool in nextcloud_sea.NextcloudTalkAgent()._get_tools()}
    started = json.loads(owner_tools["authenticate_nextcloud"](provider.base_url))
    try:
        assert started["verification_uri"] == f"{provider.base_url}/login/v2/flow"
        owner_session = ConsentSession._active["nextcloud"]
        # The owner's sign-in is no guest's while it waits for the
        # owner's approval, nor once that has landed and waits for the owner.
        _finds_no_nextcloud_sign_in(a, provider.base_url)
        assert ConsentSession.finish("nextcloud", 0.05) == (None, "pending")
        provider.approved = True
        assert wait_for(lambda: owner_session.result is not None)
        _finds_no_nextcloud_sign_in(b, provider.base_url)
        assert not owner_session._cancelled
        assert json.loads(owner_tools["finish_nextcloud_auth"]()) == {
            "ok": True, "message": "Nextcloud credentials saved.",
        }
    finally:
        ConsentSession.cancel_active("nextcloud")
    assert nextcloud_sea._config.load() == {
        "url": provider.base_url, "username": "the-owner", "password": "app-password-1",
        "login_flow": "true",
    }
    # The server heard from the owner alone: one sign-in, its polls, the check of its login.
    assert provider.paths()[0] == "/index.php/login/v2"
    assert set(provider.paths()[1:-1]) == {"/login/v2/poll"}
    assert provider.paths()[-1] == "/ocs/v2.php/apps/spreed/api/v4/room"


# ---------------------------------------------------------------------------
# A guest's loopback sign-in
# ---------------------------------------------------------------------------


def test_a_guest_hands_over_the_address_a_loopback_sign_in_ended_on(
    provider: _Provider, guests: tuple[UserContext, UserContext], service: str,
) -> None:
    a, b = guests
    # Every KISS app registers one redirect port: the owner's sign-in
    # listens on it, and a guest's, started for the same address, binds
    # nothing and takes the port from nobody.
    redirect = f"http://localhost:{find_free_port()}/callback"
    owner_session = LoopbackPkceSession(service, provider.pkce, "client-id", redirect, {})
    owner_session.register()
    # A guest who started none can neither hand over the address of the
    # owner's sign-in, nor collect that sign-in, nor cancel it.
    with user_context.use(a):
        owners = sign_in_callback(f"{redirect}?code=o-code&state={_state(owner_session)}")
        assert "belongs to no sign-in of yours" in json.loads(owners)["error"]
        assert ConsentSession.finish(service, 0.05)[1].startswith("no sign-in in progress")
        ConsentSession.cancel_active(service)
    assert owner_session._callback is None and not owner_session._cancelled
    sessions = []
    for user in guests:
        with user_context.use(user):
            session = LoopbackPkceSession(service, provider.pkce, "client-id", redirect, {})
            session.register()
            sessions.append(session)
    a_session, b_session = sessions
    assert len(_pending_for(service)) == 3 and not owner_session._cancelled

    # The page of a guest is opened nowhere on this machine, and its
    # instructions end with the address the guest pastes back; a sign-in
    # without a loopback redirect, and the owner's, have no such step.
    with user_context.use(a):
        answer = consent_required(service, "Acme", a_session)
        device_answer = consent_required(service, "Acme", _ScriptedSession(service))
    assert (answer["opened_in"], answer["browser_opened"]) == ("", False)
    assert a_session.verification_uri in answer["instructions"]
    assert "2) Call sign_in_callback() with the pasted address" in answer["instructions"]
    assert "curl" not in answer["instructions"]
    assert (device_answer["opened_in"], device_answer["browser_opened"]) == ("", False)
    assert "sign_in_callback" not in device_answer["instructions"]
    owner_answer = consent_required(service, "Acme", owner_session)
    assert "sign_in_callback" not in owner_answer["instructions"]
    assert "curl -s '<pasted URL>'" in owner_answer["instructions"]

    # An address that is not of a sign-in of A's is not taken: another
    # user's, one without a state, one with a wrong state, no address.
    refused = [
        f"{redirect}?code=b-code&state={_state(b_session)}",
        f"{redirect}?code=o-code&state={_state(owner_session)}",
        f"{redirect}?code=a-code",
        f"{redirect}?code=a-code&state=not-the-state",
        "the page did not load",
        "http://[",
    ]
    with user_context.use(a):
        answers = [json.loads(sign_in_callback(url)) for url in refused]
    assert [answer["ok"] for answer in answers] == [False] * len(refused)
    assert all("belongs to no sign-in of yours" in answer["error"] for answer in answers)
    assert all(s._callback is None for s in (owner_session, a_session, b_session))
    for whose in (None, a, b):
        with user_context.use(whose):
            assert ConsentSession.finish(service, 0.05) == (None, "pending")

    # A's own address is taken by A's sign-in.  The code is then exchanged
    # at the provider, which here is a server of this machine: the guard
    # refuses the guest's request, and the sign-in ends with its reason.
    with user_context.use(a):
        taken = sign_in_callback(f"  {redirect}?code=a-code&state={_state(a_session)}\n")
        assert json.loads(taken) == {
            "ok": True, "next": f"call finish_{service}_auth() now",
        }
        collected, error = ConsentSession.finish(service, 30.0)
    assert collected is None and error.endswith(_PUBLIC_ONLY)
    assert a_session.error == error and provider.requests == []

    # B's browser runs on this very machine, so its redirect reaches the
    # owner's listener: that hands it to B's sign-in and keeps its own.
    listener = redirect.replace("localhost", "127.0.0.1")
    assert requests.get(f"{listener}?code=b-code&state={_state(b_session)}", timeout=30).ok
    with user_context.use(b):
        collected, error = ConsentSession.finish(service, 30.0)
    assert collected is None and error.endswith(_PUBLIC_ONLY)
    assert b_session.error == error and provider.requests == []
    assert ConsentSession.finish(service, 0.05) == (None, "pending")

    # The owner's own redirect is taken as ever, and its code is
    # exchanged at the provider.
    assert requests.get(f"{listener}?code=o-code&state={_state(owner_session)}", timeout=30).ok
    assert ConsentSession.finish(service, 30.0) == (owner_session, "ok")
    assert owner_session.result == {"access_token": "token of o-code"}
    assert [request["body"]["code"] for request in provider.requests] == ["o-code"]


# ---------------------------------------------------------------------------
# The owner's browser
# ---------------------------------------------------------------------------


class _OwnersChrome:
    """The daemon's way into the owner's Chrome; it records the pages it is asked to open."""

    def __init__(self) -> None:
        self.pages: list[str] = []

    def __call__(self, url: str) -> tuple[str, int]:
        self.pages.append(url)
        return MY_CHROME, 7


@pytest.fixture
def owners_chrome() -> Iterator[_OwnersChrome]:
    chrome = _OwnersChrome()
    registered = browser_handoff._user_browser_opener
    set_user_browser_opener(chrome)
    try:
        yield chrome
    finally:
        set_user_browser_opener(registered)


def test_a_guests_page_is_not_opened_in_the_owners_browser(
    owners_chrome: _OwnersChrome, guests: tuple[UserContext, UserContext],
) -> None:
    a, _b = guests
    page = f"https://provider.example/sign-in/{uuid.uuid4().hex}"
    with user_context.use(a):
        assert open_for_user(page) == NOT_OPENED
    assert owners_chrome.pages == []
    assert open_for_user(page) == MY_CHROME
    assert owners_chrome.pages == [page]
    # Nor does a guest share the page the owner has just opened.
    with user_context.use(a):
        assert open_for_user(page) == NOT_OPENED
    assert owners_chrome.pages == [page]


# ---------------------------------------------------------------------------
# Connector tools
# ---------------------------------------------------------------------------


class _Backend(ToolMethodBackend):
    """A connector's backend with one tool."""

    def fetch_page(self, url: str, timeout: float = 30.0) -> str:
        """Fetch a page of the service.

        Args:
            url: The address of the page.
            timeout: Seconds to wait for the page.

        Returns:
            The text of the page.
        """
        return requests.get(url, timeout=timeout).text


class _Connector(BaseChannelAgent):
    """A connector with one sign-in tool; it is signed in when ``signed_in`` says so."""

    signed_in = False

    def __init__(self) -> None:
        super().__init__()
        self._backend = _Backend()

    def _is_authenticated(self) -> bool:
        return self.signed_in

    def _get_auth_tools(self) -> list:
        return [self.authenticate_acme]

    def authenticate_acme(self, token: str) -> str:
        """Sign in to Acme with a token of the account.

        Args:
            token: The token.

        Returns:
            Whether the token was taken.
        """
        self.signed_in = bool(token)
        return "signed in" if token else "a token is needed"


class _AskingConnector(_Connector):
    """A connector that asks its service whether it is signed in."""

    def __init__(self, service_url: str) -> None:
        super().__init__()
        self.service_url = service_url

    def _is_authenticated(self) -> bool:
        return requests.get(self.service_url, timeout=30).ok


def _names(tools: list[Any]) -> list[str]:
    return [tool.__name__ for tool in tools]


def test_a_guests_connector_tools_reach_public_addresses_only(
    provider: _Provider, guests: tuple[UserContext, UserContext],
) -> None:
    a, _b = guests
    page = f"{provider.base_url}/page"
    connector = _Connector()
    # The owner's connector, not signed in: the sign-in tool, and the
    # owner's Chrome to complete the sign-in page in.
    assert _names(connector._get_tools()) == ["authenticate_acme", "use_my_chrome"]
    with user_context.use(a):
        assert _names(connector._get_tools()) == ["authenticate_acme", "sign_in_callback"]

    connector.signed_in = True
    owner_tools = connector._get_tools()
    assert _names(owner_tools) == ["authenticate_acme", "fetch_page"]
    assert owner_tools[1](page) == "a page of the local server"
    assert provider.paths() == ["/page"]

    # A guest holds the same tools, each as the model reads it, and the
    # tool that takes a pasted callback address.
    with user_context.use(a):
        guest_tools = connector._get_tools()
    for held, tool in zip(guest_tools, (*owner_tools, sign_in_callback), strict=True):
        assert (held.__name__, held.__doc__, inspect.signature(held)) == (
            tool.__name__, tool.__doc__, inspect.signature(tool),
        )
    # They do not reach a server of this machine, on whichever thread
    # they are called: not on one that never ran for the guest either.
    with user_context.use(a), pytest.raises(requests.ConnectionError, match=_PUBLIC_ONLY):
        guest_tools[1](page)
    with ThreadPoolExecutor(max_workers=1) as pool:
        on_another_thread = pool.submit(guest_tools[1], url=page, timeout=5.0)
        with pytest.raises(requests.ConnectionError, match=_PUBLIC_ONLY):
            on_another_thread.result(timeout=60)
    assert guest_tools[0](token="t") == "signed in"
    assert provider.paths() == ["/page"]

    # A connector whose sign-in check connects: the owner's asks the
    # local server, a guest's is refused before the server is asked.
    asking = _AskingConnector(page)
    assert _names(asking._get_tools()) == ["authenticate_acme", "fetch_page"]
    with user_context.use(a), pytest.raises(requests.ConnectionError, match=_PUBLIC_ONLY):
        asking._get_tools()
    assert provider.paths() == ["/page", "/page"]


def test_a_guests_slack_token_refresh_takes_no_proxy_from_the_daemons_environment(
    provider: _Provider, guests: tuple[UserContext, UserContext], monkeypatch: pytest.MonkeyPatch,
) -> None:
    a, _b = guests
    # The daemon reaches the network through a proxy it has a login for.
    # No network leads to Slack here: only the proxy answers for it.
    monkeypatch.setenv("KISS_SLACK_BASE_URL", f"http://[{_UNROUTED}]")
    for name in ("HTTP_PROXY", "http_proxy"):
        monkeypatch.setenv(name, provider.base_url.replace("//", "//owner:secret@"))
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    stored = {"access_token": "xoxp-old", "refresh_token": "xoxe-1", "client_id": "client-id"}
    # The owner's refresh goes through the proxy, under the login.
    assert slack_sea._refresh_legacy_token("default", stored)["access_token"] == "xoxp-rotated"
    asked = [(request["path"], request["proxy_login"]) for request in provider.requests]
    assert asked == [("/api/oauth.v2.access", "Basic b3duZXI6c2VjcmV0")]
    # A guest's goes for Slack itself: the proxy hears nothing of it.
    with user_context.use(a):
        with pytest.raises(SlackApiError, match="token refresh failed: Connect"):
            slack_sea._refresh_legacy_token("default", stored)
        assert slack_sea._load_config("default") is None
    assert len(provider.requests) == 1


# ---------------------------------------------------------------------------
# A connector's config file
# ---------------------------------------------------------------------------


def _read_by_each(
    config: ChannelConfig, users: tuple[UserContext | None, ...],
) -> list[dict[str, str] | None]:
    """Return what each of *users* loads from *config*."""
    loaded = []
    for context in users:
        with user_context.use(context):
            loaded.append(config.load())
    return loaded


def test_a_connectors_config_file_is_every_users_own(
    guests: tuple[UserContext, UserContext], tmp_path: Path,
) -> None:
    a, b = guests
    users = (None, a, b)
    home = kiss_home()
    # The dir of a bundled connector lies under the KISS home, the dir of
    # a channel module of the user's own may lie anywhere.
    under_home = ChannelConfig(home / "third_party_agents" / "acme", ("token",))
    elsewhere = ChannelConfig(tmp_path / "elsewhere" / "acme_too", ("token",))
    for config in (under_home, elsewhere):
        with user_context.use(a):
            config.save({"token": "of a"})
        assert _read_by_each(config, users) == [None, {"token": "of a"}, None]
        config.save({"token": "of the owner"})
        with user_context.use(b):
            config.save({"token": "of b"})
        assert _read_by_each(config, users) == [
            {"token": "of the owner"}, {"token": "of a"}, {"token": "of b"},
        ]
        with user_context.use(a):
            config.clear()
        assert _read_by_each(config, users) == [{"token": "of the owner"}, None, {"token": "of b"}]

    # The owner's files are where they were before there were guests;
    # a guest's are inside the guest's store, also for a dir elsewhere.
    assert under_home.path == home / "third_party_agents" / "acme" / "config.json"
    assert elsewhere.path == tmp_path / "elsewhere" / "acme_too" / "config.json"
    assert under_home.path.is_file() and elsewhere.path.is_file()
    with user_context.use(b):
        assert under_home.path == b.store / "third_party_agents" / "acme" / "config.json"
        assert elsewhere.path == b.store / "third_party_agents" / "acme_too" / "config.json"
        assert under_home.path.is_file() and elsewhere.path.is_file()

    # A connector module first loaded by a guest's run builds its dir
    # from that guest's store: it is still every user's own file.
    with user_context.use(a):
        loaded_for_a = ChannelConfig(kiss_home() / "third_party_agents" / "acme", ("token",))
    for context in users:
        with user_context.use(context):
            assert loaded_for_a.path == under_home.path


# ---------------------------------------------------------------------------
# What is the owner's alone
# ---------------------------------------------------------------------------


def _auth_tool(agent: BaseChannelAgent, name: str) -> Any:
    """Return the sign-in tool *name* of *agent*."""
    return next(tool for tool in agent._get_auth_tools() if tool.__name__ == name)


def test_the_muse_credential_daemon_is_the_owners(
    guests: tuple[UserContext, UserContext],
    spawns: list[tuple[str, tuple[Any, ...]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    a, _b = guests
    # The owner switches Muse-auth with KISS_MUSE_AUTH, as ever; without
    # it MS Teams tells the owner how to switch it on.
    monkeypatch.setenv("KISS_MUSE_AUTH", "0")
    assert not muse_auth_enabled()
    owners_answer = json.loads(_auth_tool(MSTeamsAgent(), "authenticate_msteams")())
    assert not owners_answer["ok"] and "KISS_MUSE_AUTH" in owners_answer["error"]
    monkeypatch.setenv("KISS_MUSE_AUTH", "1")
    assert muse_auth_enabled()

    # For a guest it is off whatever the variable says: no daemon is
    # started for one, and MS Teams, which needs it, says so.
    with user_context.use(a):
        assert not muse_auth_enabled()
        with pytest.raises(MuseAuthError, match="the muse-auth daemon is the owner's"):
            ensure_daemon()
        assert muse_auth_dir() == a.store / "muse_auth"
        answer = json.loads(_auth_tool(MSTeamsAgent(), "authenticate_msteams")())
    assert not answer["ok"]
    assert answer["error"].endswith("MS Teams is not available to a guest in this version.")
    assert spawns == []
    assert not (a.store / "muse_auth").exists() and not muse_auth_dir().exists()


class _Served(RecordingHandler):
    """Answers every GET with one line."""

    def do_GET(self) -> None:  # noqa: N802 - http.server naming
        self._reply(200, "served", "text/plain")


def _start_server(port: int) -> tuple[Any, Any, str | None]:
    """Start a connector's embedded HTTP server on *port* the way the connectors do."""
    return start_http_server(
        ("127.0.0.1", port), _Served, log=logging.getLogger(__name__), started_log=None,
        error_prefix="Webhook server failed", error_log="webhook server failed: %s",
    )


def test_a_guests_connector_neither_listens_on_this_machine_nor_launches_a_run(
    guests: tuple[UserContext, UserContext], spawns: list[tuple[str, tuple[Any, ...]]],
) -> None:
    a, _b = guests
    port = find_free_port()
    with user_context.use(a):
        server, thread, error = _start_server(port)
    assert (server, thread) == (None, None)
    assert error is not None and error.startswith(
        "Webhook server failed: a guest's connector does not listen for connections",
    )
    with pytest.raises(ConnectionRefusedError):
        socket.create_connection(("127.0.0.1", port), timeout=30)
    # The owner's connector serves, on the very port.
    server, thread, error = _start_server(port)
    try:
        assert error is None
        assert requests.get(f"http://127.0.0.1:{port}/", timeout=30).text == "served"
    finally:
        stop_http_server(server, thread)

    # The launcher submits every task as the owner: a guest's call ends
    # before the prompt is looked at, with nothing started.
    agent = BaseChannelAgent()
    assert "empty prompt" in _kiss_web_launcher.run_agent_via_kiss_web(agent, " ")
    launcher = (_kiss_web_launcher._API_SERVER, _kiss_web_launcher._API_SERVER_THREAD)
    threads = set(threading.enumerate())
    with user_context.use(a), pytest.raises(PermissionError, match="not available to a guest"):
        _kiss_web_launcher.run_agent_via_kiss_web(agent, " ")
    with user_context.use(a), pytest.raises(PermissionError, match="not available to a guest"):
        _kiss_web_launcher.run_agent_via_kiss_web(agent, "say hello")
    assert (_kiss_web_launcher._API_SERVER, _kiss_web_launcher._API_SERVER_THREAD) == launcher
    assert set(threading.enumerate()) <= threads and spawns == []


def test_a_guests_model_list_names_the_custom_endpoint_without_its_key(
    guests: tuple[UserContext, UserContext],
) -> None:
    a, _b = guests
    settings = {
        "custom_endpoint": "https://x.example/v1", "custom_api_key": "k", "custom_headers": "A: b",
    }
    owners = get_custom_model_entry(settings)
    with user_context.use(a):
        a_guests = get_custom_model_entry(settings)
    assert owners is not None and a_guests is not None
    assert (owners["name"], owners["endpoint"]) == ("custom/v1", "https://x.example/v1")
    assert (owners["api_key"], owners["extra_headers"]) == ("k", {"A": "b"})
    assert a_guests == {**owners, "api_key": "", "extra_headers": {}}


# ---------------------------------------------------------------------------
# The Connectors panel
# ---------------------------------------------------------------------------


def _connected(reply: dict[str, Any]) -> set[str]:
    """Return the names of the apps a Connectors reply shows as connected."""
    return {app["name"] for app in reply["apps"] if app["authenticated"]}


def _channels(reply: dict[str, Any]) -> dict[str, Any]:
    """Return the task channel of every app a Connectors reply shows one for."""
    return {app["name"]: app["channel"] for app in reply["apps"] if app["channel"] is not None}


@pytest.fixture
def panel(guests: tuple[UserContext, UserContext]) -> Iterator[None]:
    """Make the panel forget, after the test, what it showed the test's users."""
    yield
    sidebar_panels._apps_attempted_at, sidebar_panels._apps_cache = -math.inf, []
    for context in guests:
        sidebar_panels._guest_apps.pop(str(context.store), None)


def _paired_bridge(repo: Path) -> Path:
    """Make *repo* a WhatsApp bridge that is paired with a phone; return its session database."""
    database = repo / "whatsapp-bridge" / "store" / "whatsapp.db"
    database.parent.mkdir(parents=True)
    with contextlib.closing(sqlite3.connect(database)) as session:
        session.execute("CREATE TABLE whatsmeow_device (jid TEXT)")
        session.execute("INSERT INTO whatsmeow_device VALUES ('14155550001@s.whatsapp.net')")
        session.commit()
    return database


def test_the_connectors_panel_shows_and_disconnects_a_users_own_sign_ins(
    guests: tuple[UserContext, UserContext], spawns: list[tuple[str, tuple[Any, ...]]],
    panel: None, tmp_path: Path,
) -> None:
    a, b = guests
    # A pasted a bot token into Telegram.  The owner has a Brave key, a
    # gateway that serves a Telegram chat and a WhatsApp bridge paired
    # with the owner's phone, which the WhatsApp settings in A's store
    # name as well.
    with user_context.use(a):
        telegram_sea._config.save({"bot_token": "123456:of-a"})
    brave_sea._config.save({"api_key": "of-the-owner"})
    whatsapp_session = _paired_bridge(tmp_path / "bridge")
    for context in (None, a):
        with user_context.use(context):
            whatsapp_sea._config.save({"repo_dir": str(tmp_path / "bridge")})
    cron_agent.save_jobs([{
        "id": "tg", "name": "tg", "schedule": "every 1m",
        "command": cron_agent.gateway_command("telegram", "-100123"),
    }])
    gateway = {"telegram": {"chats": ["-100123"], "error": ""}}

    # The three open the panel at once: each is shown their own
    # sign-ins, and the gateway to the owner alone.
    with ThreadPoolExecutor(max_workers=3) as pool:
        reads = [
            pool.submit(user_context.run_in, context, sidebar_panels.apps_reply, True)
            for context in (a, b, None)
        ]
        a_reply, b_reply, owner_reply = (read.result(timeout=300) for read in reads)
    # WhatsApp is the owner's: a guest's panel never shows it as connected.
    assert (_connected(a_reply), _channels(a_reply)) == ({"telegram"}, {})
    assert (_connected(b_reply), _channels(b_reply)) == (set(), {})
    assert (_connected(owner_reply), _channels(owner_reply)) == ({"brave", "whatsapp"}, gateway)
    # Each was read by a helper process of the daemon on that user's store,
    # a guest's one told to connect to public addresses only.
    helpers = [
        (arguments[3]["KISS_HOME"], "--guest" in arguments[1])
        for event, arguments in spawns if event == "subprocess.Popen"
    ]
    assert sorted(helpers) == sorted([
        (str(a.store), True), (str(b.store), True), (str(kiss_home()), False),
    ])
    # While A's panel is read again (its helper process runs), nobody else waits for it.
    del spawns[:]
    with ThreadPoolExecutor(max_workers=1) as pool:
        again = pool.submit(user_context.run_in, a, sidebar_panels.apps_reply, True)
        while not spawns and not again.done():
            time.sleep(0.01)
        assert _connected(sidebar_panels.apps_reply()) == {"brave", "whatsapp"}
        with user_context.use(b):
            assert _connected(sidebar_panels.apps_reply()) == set()
        assert not again.done()
        assert _connected(again.result(timeout=300)) == {"telegram"}

    with user_context.use(a):
        # A guest has no channel to stop.
        reply = sidebar_panels.app_action("stopChannel", "telegram")
        assert (reply["action"], reply["app"], reply["error"]) == (
            "stopChannel", "telegram",
            "A task channel is the owner's on this machine: a guest has none to stop.",
        )
        assert _connected(reply) == {"telegram"}
        # A's disconnect forgets A's sign-in; the one of the owner's app is no guest's to forget.
        reply = sidebar_panels.app_action("disconnect", "telegram")
        assert (reply["error"], _connected(reply), _channels(reply)) == ("", set(), {})
        assert telegram_sea._config.load() is None
        assert sidebar_panels.app_action("disconnect", "brave")["error"] == ""
        # Nor is the owner's WhatsApp bridge: its session is not deleted.
        assert sidebar_panels.app_action("disconnect", "whatsapp")["error"] == ""
    assert whatsapp_session.exists()
    # A helper process told that it works for a guest, but not for which, does nothing.
    nameless = subprocess.run(
        [sys.executable, "-m", "kiss.agents.third_party_agents.auth_status", "--guest",
         "--disconnect", "whatsapp"],
        env={**os.environ, "KISS_HOME": str(a.store)}, capture_output=True, timeout=300,
    )
    assert (nameless.returncode, nameless.stdout) == (1, b"") and whatsapp_session.exists()
    # The owner's sign-ins and the owner's gateway are as they were.
    assert brave_sea._config.load() == {"api_key": "of-the-owner"}
    assert [job["id"] for job in cron_agent.load_jobs()] == ["tg"]
    owner_reply = sidebar_panels.apps_reply(True)
    assert (_connected(owner_reply), _channels(owner_reply)) == ({"brave", "whatsapp"}, gateway)
