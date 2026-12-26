# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the Connect-style consent flows.

Exercises the Muse-app-like sign-in of the four connectors whose
providers support a poll-based grant — GitHub, Twitch and Microsoft
Teams (OAuth 2.0 device authorization grant, RFC 8628) and Nextcloud
Talk (Login Flow v2) — against real loopback emulators of the
authorization servers and APIs, with the real Muse-auth daemon storing
and refreshing the resulting credentials.  No mocks: the agent code
talks HTTP to the emulators exactly as it would to the providers, and
the daemon runs as a separate process.
"""

from __future__ import annotations

import functools
import inspect
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlencode, urlsplit

import pytest
import requests
from nio import AsyncClient
from patchright.sync_api import sync_playwright

from kiss.agents.sorcar import my_chrome, web_stealth
from kiss.agents.sorcar.chrome_bridge import ChromeBridge, extension_dir
from kiss.agents.sorcar.web_use_tool import WebUseTool
from kiss.agents.third_party_agents import _device_auth
from kiss.agents.third_party_agents._channel_agent_utils import config_file_lock
from kiss.agents.third_party_agents._device_auth import (
    ConsentSession,
    DeviceFlowProvider,
    DeviceFlowSession,
    NextcloudLoginSession,
    TokenGrant,
    consent_instructions,
)
from kiss.agents.third_party_agents._oauth_apps import missing_client_id_error
from kiss.agents.third_party_agents.github.github_sea import GitHubAgent
from kiss.agents.third_party_agents.github.github_sea import _config as gh_config
from kiss.agents.third_party_agents.matrix.matrix_sea import (
    MatrixAgent,
    MatrixChannelBackend,
    _client_from_config,
)
from kiss.agents.third_party_agents.matrix.matrix_sea import _config as mx_config
from kiss.agents.third_party_agents.msteams.msteams_sea import MSTeamsAgent
from kiss.agents.third_party_agents.msteams.msteams_sea import _config as ms_config
from kiss.agents.third_party_agents.muse_auth._common import muse_auth_dir
from kiss.agents.third_party_agents.muse_auth.client import (
    MuseAuthError,
    MuseBoundarySession,
    mint_surrogate,
    store_credentials,
    vault_has_credentials,
)
from kiss.agents.third_party_agents.nextcloud.nextcloud_sea import (
    NextcloudTalkAgent,
    NextcloudTalkChannelBackend,
    _current_turn,
    _take_turn,
)
from kiss.agents.third_party_agents.nextcloud.nextcloud_sea import _config as nc_config
from kiss.agents.third_party_agents.signal.signal_sea import (
    SignalAgent,
    SignalLinkSession,
    _start_capture,
)
from kiss.agents.third_party_agents.signal.signal_sea import _config as sg_config
from kiss.agents.third_party_agents.twitch.twitch_sea import TwitchAgent
from kiss.agents.third_party_agents.twitch.twitch_sea import _config as tw_config
from kiss.core.brand import PRODUCT_NAME
from kiss.core.browser_handoff import (
    my_chrome_tab,
    set_browser_tab_opener,
    set_user_browser_opener,
)
from kiss.core.processes import pid_alive
from kiss.server.browser_tab import BrowserTabService
from kiss.tests.agents.third_party_agents.conftest import FAKE_SIGNAL_LINK_CLI
from kiss.tests.agents.third_party_agents.muse_test_utils import (
    auth_tools,
    finish_tool,
    loopback_policy,
    wait_until,
)
from kiss.tests.agents.third_party_agents.recording_http import (
    RecordingHandler,
    RecordingServer,
    serve_recording,
)
from kiss.tests.conftest import IS_WINDOWS, install_cli_script, source_pinned_env
from kiss.tests.server._memory_printer import MemoryPrinter
from kiss.tests.server.pause import Pause, Pauses, any_call, noted_on

_MS_TENANT = "contoso.onmicrosoft.com"

# --------------------------------------------------------------- emulators


class _DeviceState:
    """One pending device authorization on the emulated server."""

    def __init__(self, dialect: str, scope: str) -> None:
        self.dialect = dialect
        self.scope = scope
        self.approved = False
        self.denied = False
        self.polls = 0


class _AuthServer(RecordingServer):
    """Emulates GitHub / Twitch / Microsoft device flows plus their APIs.

    Behaviour knobs (set by tests before the flow runs):

    * ``expiring``: token answers carry ``refresh_token``/``expires_in``.
    * ``expires_in``: access-token lifetime announced to the client.
    * ``slow_down_once``: the first poll answers ``slow_down``.
    * ``refresh_error``: refresh grants fail with this OAuth error code.
    * ``omit_code``: device answers carry no ``verification_uri``.
    """

    def __init__(self, address: tuple[str, int], handler: type) -> None:
        super().__init__(address, handler)
        self.devices: dict[str, _DeviceState] = {}
        self.access_tokens: dict[str, str] = {}
        self.refresh_tokens: dict[str, str] = {}
        self.expiring = False
        self.expires_in = 3600
        self.slow_down_once = False
        self.refresh_error = ""
        self.refresh_status = 400
        self.omit_code = False
        self.complete_uri = False
        self.plain_text_device = False
        self.bad_expires_in = False
        self.bad_access_token = False
        self.bad_refresh_token = False
        self.rotate = True
        self.refreshes = 0
        # Graph probe status (Teams); 200 answers the team list.
        self.graph_status = 200
        # Matrix homeserver knobs: OAuth API present, registrations made,
        # tokens revoked, whoami/joined_rooms token check.
        self.matrix_oauth = True
        self.matrix_insecure_revocation = False
        self.refresh_hook: Any = None
        self.matrix_registrations: list[dict[str, Any]] = []
        self.revoked: list[str] = []
        self._counters: dict[str, int] = {}
        self._lock = threading.Lock()

    def next_id(self, prefix: str) -> str:
        """Return a fresh unique identifier."""
        with self._lock:
            self._counters[prefix] = self._counters.get(prefix, 0) + 1
            return f"{prefix}-{self._counters[prefix]}"

    def pending_codes(self) -> list[str]:
        """Return the device codes not yet approved or denied.

        Snapshots the dict: handler threads delete redeemed codes concurrently.
        """
        return [c for c, d in list(self.devices.items()) if not d.approved and not d.denied]

    def approve(self, device_code: str | None = None) -> None:
        """Approve the given (or the only pending) device code."""
        code = device_code or self.pending_codes()[0]
        self.devices[code].approved = True

    def deny(self) -> None:
        """Deny the only pending device code."""
        self.devices[self.pending_codes()[0]].denied = True

    def issue(
        self, scope: str, refresh_scope: str = "", expiring: bool | None = None
    ) -> dict[str, Any]:
        """Mint a token answer for *scope* (``expiring`` overrides the knob)."""
        access = "bad\ntoken" if self.bad_access_token else self.next_id("access")
        self.access_tokens[access] = scope
        body: dict[str, Any] = {"access_token": access, "token_type": "bearer"}
        if self.expiring if expiring is None else expiring:
            body["expires_in"] = "later" if self.bad_expires_in else self.expires_in
            if self.rotate or not self.refresh_tokens:
                refresh = "bad\nrefresh" if self.bad_refresh_token else self.next_id("refresh")
                self.refresh_tokens[refresh] = refresh_scope or scope
                body["refresh_token"] = refresh
        return body


class _AuthHandler(RecordingHandler):
    """Request handler for :class:`_AuthServer`."""

    server: Any

    def _json(self, status: int, body: Any, content_type: str = "application/json") -> None:
        if urlsplit(
            self.path
        ).path == "/login/oauth/access_token" and "application/json" not in self.headers.get(
            "Accept", ""
        ):
            # GitHub's real default: form-encoded unless JSON is requested.
            form = urlencode({k: str(v) for k, v in body.items()})
            self._reply(status, form, "application/x-www-form-urlencoded")
        else:
            super()._json(status, body, content_type)

    def _form(self) -> dict[str, str]:
        self._raw_body = self._read_raw().decode()
        return {k: v[0] for k, v in parse_qs(self._raw_body).items()}

    def _record(self, form: dict[str, str]) -> None:
        self.server.requests.append(
            {
                "path": self.path,
                "headers": dict(self.headers),
                "form": form,
                "raw_body": getattr(self, "_raw_body", ""),
            }
        )

    # ---- device authorization ------------------------------------------

    def do_POST(self) -> None:  # noqa: N802 - http.server API
        """Serve the device, token and login endpoints."""
        path = urlsplit(self.path).path
        form = self._form()
        self._record(form)
        if path == "/login/device/code":
            self._device("github", form, "https://github.com/login/device", scope_key="scope")
        elif path == "/oauth2/device":
            self._device("twitch", form, None, scope_key="scopes")
        elif path == "/mas/oauth2/device":
            self._device("matrix", form, "https://account.example/link", scope_key="scope")
        elif path == "/mas/oauth2/registration":
            self._register_matrix_client()
        elif path == "/mas/oauth2/revoke":
            token = form.get("token", "")
            self.server.access_tokens.pop(token, None)
            self.server.revoked.append(token)
            self._json(200, {})
        elif path in (
            f"/{_MS_TENANT}/oauth2/v2.0/devicecode",
            "/organizations/oauth2/v2.0/devicecode",
        ):
            self._device("ms", form, "https://microsoft.com/devicelogin", scope_key="scope")
        elif path in (
            "/login/oauth/access_token",
            "/oauth2/token",
            "/mas/oauth2/token",
            f"/{_MS_TENANT}/oauth2/v2.0/token",
            "/organizations/oauth2/v2.0/token",
        ):
            self._token(form)
        else:
            self._json(404, {"error": "not_found"})

    def _register_matrix_client(self) -> None:
        """Dynamic client registration (Matrix spec): JSON in, 201 + client_id out."""
        try:
            metadata = json.loads(self._raw_body)
        except ValueError:
            metadata = None
        if not isinstance(metadata, dict) or not str(metadata.get("client_uri", "")).startswith(
            "https://"
        ):
            self._json(400, {"error": "invalid_client_metadata"})
            return
        self.server.matrix_registrations.append(metadata)
        client_id = self.server.next_id("mas-client")
        self._json(201, {"client_id": client_id, **metadata})

    def _matrix_metadata(self) -> dict[str, Any]:
        base = self.server.base_url
        return {
            "issuer": f"{base}/mas/",
            "authorization_endpoint": f"{base}/mas/authorize",
            "token_endpoint": f"{base}/mas/oauth2/token",
            "registration_endpoint": f"{base}/mas/oauth2/registration",
            "device_authorization_endpoint": f"{base}/mas/oauth2/device",
            "revocation_endpoint": (
                "http://revoke.example/oauth2/revoke"
                if self.server.matrix_insecure_revocation
                else f"{base}/mas/oauth2/revoke"
            ),
            "grant_types_supported": [
                "authorization_code",
                "refresh_token",
                _device_auth.DEVICE_CODE_GRANT,
            ],
            "response_types_supported": ["code"],
            "code_challenge_methods_supported": ["S256"],
        }

    def _device(self, dialect: str, form: dict[str, str], uri: str | None, scope_key: str) -> None:
        if not form.get("client_id"):
            self._json(400, {"error": "invalid_request"})
            return
        if form.get("client_id") == "rejected-client":
            self._json(401, {"error": "invalid_client", "error_description": "unknown app"})
            return
        if self.server.plain_text_device:
            data = b"<html>maintenance</html>"
            self._reply(503, data, "text/html")
            return
        code = self.server.next_id("device")
        self.server.devices[code] = _DeviceState(dialect, form.get(scope_key, ""))
        user_code = f"CODE-{code[-1]}"
        body: dict[str, Any] = {
            "device_code": code,
            "user_code": user_code,
            "expires_in": 120,
            "interval": 1,
        }
        if self.server.complete_uri:
            body["verification_uri_complete"] = f"{uri}?user_code={user_code}"
        if not self.server.omit_code:
            if dialect == "twitch":
                body["verification_uri"] = (
                    f"https://www.twitch.tv/activate?public=true&device-code={user_code}"
                )
            else:
                body["verification_uri"] = uri
        self._json(200, body)

    def _token(self, form: dict[str, str]) -> None:
        grant = form.get("grant_type")
        if grant == "refresh_token":
            self._refresh(form)
            return
        if grant != _device_auth.DEVICE_CODE_GRANT:
            self._json(400, {"error": "unsupported_grant_type"})
            return
        state = self.server.devices.get(form.get("device_code", ""))
        if state is None:
            self._json(400, {"error": "incorrect_device_code"})
            return
        state.polls += 1
        if state.dialect == "twitch" and form.get("scopes") != state.scope:
            self._json(400, {"status": 400, "message": "missing scopes"})
            return
        if self.server.slow_down_once and state.polls == 1:
            self._json(400, {"error": "slow_down", "interval": 6})
            return
        if state.denied:
            code = "authorization_declined" if state.dialect == "ms" else "access_denied"
            self._json(400, {"error": code})
            return
        if not state.approved:
            if state.dialect == "twitch":
                self._json(400, {"status": 400, "message": "authorization_pending"})
            else:
                self._json(400, {"error": "authorization_pending"})
            return
        # pop() claims the approved code atomically: of two concurrent polls
        # exactly one is granted, the other gets incorrect_device_code.
        if self.server.devices.pop(form["device_code"], None) is None:
            self._json(400, {"error": "incorrect_device_code"})
            return
        # A Matrix homeserver MUST issue a refresh token (short-lived tokens).
        body = self.server.issue(
            state.scope, form.get("scope", ""), True if state.dialect == "matrix" else None
        )
        if state.dialect == "twitch":
            body["scope"] = state.scope.split()
        elif state.dialect == "github":
            # Real GitHub answers with the granted scopes COMMA-separated
            # ("read:org,read:user,repo") although the request format is
            # space-separated — verified against live GitHub 2026-09-15.
            body["scope"] = ",".join(state.scope.split())
        else:
            body["scope"] = state.scope
        self._json(200, body)

    def _refresh(self, form: dict[str, str]) -> None:
        with self.server._lock:  # handlers run concurrently; += is not atomic
            self.server.refreshes += 1
        if self.server.refresh_hook is not None:
            # Something happens on the client while the grant is in flight.
            self.server.refresh_hook()
        if self.server.refresh_error == "plain":
            data = b"Bad Request"
            self._reply(self.server.refresh_status, data, "text/plain")
            return
        if self.server.refresh_error:
            self._json(self.server.refresh_status, {"error": self.server.refresh_error})
            return
        refresh_token = form.get("refresh_token", "")
        if not form.get("client_id") or form.get("client_secret"):
            self._json(400, {"error": "invalid_grant"})
            return
        # pop() consumes a rotating token atomically: of two concurrent
        # redemptions exactly one is granted, the other gets invalid_grant.
        tokens = self.server.refresh_tokens
        scope = tokens.pop(refresh_token, None) if self.server.rotate else tokens.get(refresh_token)
        if scope is None:
            self._json(400, {"error": "invalid_grant"})
            return
        self._json(200, self.server.issue(scope))

    # ---- protected APIs --------------------------------------------------

    def do_GET(self) -> None:  # noqa: N802 - http.server API
        """Serve the GitHub, Twitch Helix and Graph probe endpoints."""
        path = urlsplit(self.path).path
        self._record({})
        if path == "/_matrix/client/v1/auth_metadata":
            if self.server.matrix_oauth:
                self._json(200, self._matrix_metadata())
            else:
                self._json(404, {"errcode": "M_UNRECOGNIZED", "error": "Unrecognized request"})
            return
        auth = self.headers.get("Authorization", "")
        token = auth.removeprefix("Bearer ").strip()
        if token not in self.server.access_tokens:
            if path.startswith("/_matrix/"):
                self._json(401, {"errcode": "M_UNKNOWN_TOKEN", "error": "Unrecognised token"})
                return
            self._json(401, {"error": {"code": "InvalidAuthenticationToken"}})
            return
        if path == "/_matrix/client/v3/account/whoami":
            scope = self.server.access_tokens[token]
            device = next(
                (
                    s.rsplit(":", 1)[1]
                    for s in scope.split()
                    if s.startswith("urn:matrix:client:device:")
                ),
                "LEGACYDEV",
            )
            self._json(200, {"user_id": "@alice:example.org", "device_id": device})
        elif path == "/_matrix/client/v3/joined_rooms":
            self._json(200, {"joined_rooms": ["!room:example.org"]})
        elif path == "/user":
            self._json(200, {"login": "octocat", "id": 1})
        elif path == "/helix/users":
            if not self.headers.get("Client-ID"):
                self._json(401, {"error": "Unauthorized", "message": "Client-ID missing"})
                return
            self._json(200, {"data": [{"id": "42", "login": "kisscaster"}]})
        elif path == "/v1.0/teams":
            if self.server.graph_status != 200:
                self._json(self.server.graph_status, {"error": {"code": "ServiceUnavailable"}})
                return
            self._json(200, {"value": [{"id": "team-1", "displayName": "KISS"}]})
        else:
            self._json(404, {"error": "not_found"})


# The page a flow's login URL shows a signed-in user: one press on the button grants.
_GRANT_PAGE = """<!doctype html><title>Nextcloud</title>
<h1>Connect to your account</h1>
<p>You are about to grant KISS Sorcar access to the account alice@example.com.</p>
<form method="post" action="/login/v2/grant">
<input type="hidden" name="stateToken" value="{token}">
<a href="/">Cancel</a> <button type="submit">Grant access</button>
</form>"""


class _NextcloudServer(RecordingServer):
    """Emulates Nextcloud Login Flow v2 (its sign-in page too) and the Talk ``/room`` read."""

    def __init__(self, address: tuple[str, int], handler: type) -> None:
        super().__init__(address, handler)
        self.flows: dict[str, bool] = {}
        self._flow_count = 0
        # Guards ``flows`` and ``_flow_count``: handler threads and the test change them.
        self._lock = threading.Lock()
        self.app_passwords: dict[str, str] = {}
        self.login_name = "alice@example.com"
        self.disabled = False
        self.foreign_endpoint = False
        self.plain_text = False
        self.poll_error = False
        # ``server`` reported by the poll answer (defaults to the base URL).
        self.reported_server = ""
        self.revoked: list[str] = []
        # When set, ``/room`` redirects to an endpoint that accepts any credential.
        self.redirect_room = False

    def open_flow(self) -> str:
        """Start a login flow and return its poll token (``poll-1``, ``poll-2``, ...)."""
        with self._lock:
            self._flow_count += 1
            token = f"poll-{self._flow_count}"
            self.flows[token] = False
            return token

    def grant(self, token: str | None = None) -> None:
        """Simulate the user clicking "Grant access" on *token* (default: the only open flow)."""
        with self._lock:
            if token is None:
                token = next(t for t, done in self.flows.items() if not done)
            self.flows[token] = True

    def redeem(self, token: str) -> bool:
        """Consume the flow *token* if it was granted; tell whether it was."""
        with self._lock:
            if not self.flows.get(token):
                return False
            del self.flows[token]
            return True


class _NextcloudHandler(RecordingHandler):
    """Request handler for :class:`_NextcloudServer`."""

    server: Any

    def do_POST(self) -> None:  # noqa: N802 - http.server API
        """Serve ``/index.php/login/v2`` and ``/login/v2/poll``."""
        path = urlsplit(self.path).path
        form = {k: v[0] for k, v in parse_qs(self._read_raw().decode()).items()}
        self.server.requests.append({"path": path, "headers": dict(self.headers), "form": form})
        if path == "/index.php/login/v2":
            if self.server.disabled:
                self._json(404, {"message": "not found"})
                return
            if self.server.plain_text:
                data = b"<html>login page</html>"
                self._reply(200, data, "text/html")
                return
            token = self.server.open_flow()
            endpoint_base = self.server.base_url
            if self.server.foreign_endpoint:
                endpoint_base = "http://nextcloud.evil.example"
            self._json(
                200,
                {
                    "poll": {"token": token, "endpoint": f"{endpoint_base}/login/v2/poll"},
                    "login": f"{self.server.base_url}/login/v2/flow/{token}",
                },
            )
        elif path == "/login/v2/poll":
            token = form.get("token", "")
            if self.server.poll_error:
                self._json(500, {"message": "database down"})
                return
            if not self.server.redeem(token):
                self._json(404, {})
                return
            app_password = f"app-password-{token}"
            self.server.app_passwords[app_password] = self.server.login_name
            self._json(
                200,
                {
                    "server": self.server.reported_server or self.server.base_url,
                    "loginName": self.server.login_name,
                    "appPassword": app_password,
                },
            )
        elif path == "/login/v2/grant":
            self.server.grant(form["stateToken"])
            self._reply(200, "<!doctype html><h1>Account connected</h1>", "text/html")
        else:
            self._json(404, {})

    def _basic_password(self) -> str | None:
        """Return the app password of a valid Basic credential, else None."""
        import base64

        auth = self.headers.get("Authorization", "")
        if not auth.startswith("Basic "):
            return None
        try:
            user, _, password = base64.b64decode(auth[6:]).decode().partition(":")
        except Exception:
            return None
        return password if self.server.app_passwords.get(password) == user else None

    def do_GET(self) -> None:  # noqa: N802 - http.server API
        """Serve a flow's sign-in page, and the OCS ``/room`` read with Basic-auth checking."""
        path = urlsplit(self.path).path
        self.server.requests.append({"path": path, "headers": dict(self.headers), "form": {}})
        if path.startswith("/login/v2/flow/"):
            self._reply(200, _GRANT_PAGE.format(token=path.rpartition("/")[2]), "text/html")
            return
        if self.server.redirect_room and path.endswith("/room"):
            self.send_response(302)
            self.send_header("Location", f"{self.server.base_url}/accepting")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        ok = path == "/accepting" or self._basic_password() is not None
        meta = {"status": "ok" if ok else "failure", "statuscode": 200 if ok else 997}
        rooms = [{"token": "r1", "displayName": "General"}] if ok else []
        body = {"ocs": {"meta": meta, "data": rooms}}
        self._json(200 if ok else 401, body)

    def do_DELETE(self) -> None:  # noqa: N802 - http.server API
        """Serve ``DELETE /ocs/v2.php/core/apppassword`` (revoke current)."""
        path = urlsplit(self.path).path
        self.server.requests.append({"path": path, "headers": dict(self.headers), "form": {}})
        password = self._basic_password()
        if path != "/ocs/v2.php/core/apppassword" or password is None:
            self._json(401, {"ocs": {"meta": {"status": "failure", "statuscode": 997}}})
            return
        del self.server.app_passwords[password]
        self.server.revoked.append(password)
        self._json(200, {"ocs": {"meta": {"status": "ok", "statuscode": 200}, "data": []}})


# ---------------------------------------------------------------- fixtures


@pytest.fixture()
def auth_server() -> Any:
    """Run the device-flow emulator on a loopback port."""
    yield from serve_recording(_AuthHandler, _AuthServer)


@pytest.fixture()
def nextcloud_server() -> Any:
    """Run the Nextcloud emulator on a loopback port."""
    yield from serve_recording(_NextcloudHandler, _NextcloudServer)


# GitHub, Twitch and MS Teams have fixed cloud API hosts, so their
# loopback emulators are reached through ``extra_hosts``; Nextcloud is
# origin-bound at enrollment and needs no host entry, but clearing a
# login-flow connection revokes the app password with a DELETE (a
# write) through the boundary.
MUSE_POLICY = loopback_policy("github", "twitch", "msteams")
MUSE_POLICY["services"]["nextcloud"] = {"write": "allow"}


@pytest.fixture(autouse=True)
def _no_leftover_sessions() -> Any:
    """Cancel any consent session a test left behind."""
    yield
    while ConsentSession._active:
        ConsentSession._active.popitem()[1].cancel()


def _vault_entry(service: str) -> dict[str, Any]:
    """Read a vault file (test-side inspection of the daemon's storage)."""
    return dict(json.loads((muse_auth_dir() / "vault" / f"{service}.json").read_text()))


# ------------------------------------------------------------ GitHub (Muse)


def test_github_device_flow_enrolls_bearer_and_connects(
    muse_env: Path, auth_server: _AuthServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """GitHub: consent_required → user approves → token validated and vaulted."""
    monkeypatch.setenv("GITHUB_OAUTH_BASE", auth_server.base_url)
    monkeypatch.setenv("KISS_GITHUB_CLIENT_ID", "kiss-app")
    agent = GitHubAgent()
    agent._backend._base_url = auth_server.base_url
    tools = auth_tools(agent)

    # No client ID anywhere: the setup error, and no network call.
    monkeypatch.setenv("KISS_GITHUB_CLIENT_ID", "")
    missing = json.loads(tools["authenticate_github"]())
    assert missing == {"ok": False, "error": missing_client_id_error("github", "GitHub")}
    assert not auth_server.requests
    monkeypatch.setenv("KISS_GITHUB_CLIENT_ID", "kiss-app")

    started = json.loads(tools["authenticate_github"](read_only=True))
    assert started["status"] == "consent_required"
    assert started["verification_uri"] == "https://github.com/login/device"
    assert started["user_code"].startswith("CODE-")
    assert "OWN browser" in started["instructions"]
    assert started["user_code"] in started["instructions"]
    assert "finish_github_auth" in started["instructions"]
    device_request = auth_server.requests[0]
    assert device_request["form"] == {"client_id": "kiss-app", "scope": "repo read:org read:user"}
    assert device_request["headers"]["Accept"] == "application/json"
    # Nothing is written until the sign-in lands.
    assert not gh_config.path.exists()

    monkeypatch.setattr(_device_auth, "_FINISH_WAIT_S", 0.2)
    pending = json.loads(tools["finish_github_auth"]())
    # Whoever completes the page finishes it: the agent in the user's
    # Chrome or in the Browser tab, else the user; the answer never sends
    # a page the agent can work back to the user.
    assert pending == {
        "ok": False,
        "status": "pending",
        "error": "The sign-in has not been approved yet; finish the page as the "
        "'instructions' said (yourself in the user's Chrome or in the Browser "
        "tab, else ask the user to finish it), then call this tool again.",
    }
    auth_server.approve()
    done = finish_tool(tools["finish_github_auth"])
    assert done == {
        "ok": True,
        "message": "GitHub connected.",
        "login": "octocat",
        "read_only": True,
        "scope": "repo read:org read:user",
    }
    assert agent._is_authenticated() is True
    assert agent._backend._read_only is True
    # Non-expiring token → plain bearer credential in the vault.
    assert _vault_entry("github")["authorized_user_info"] == {
        "kind": "bearer",
        "token": "access-1",
    }
    assert agent._backend._token.startswith("muse-sgt.github.")
    # Real GitHub reports granted scopes comma-separated; the adapter
    # splits them into individual vault scope entries.
    assert _vault_entry("github")["scopes"] == ["repo", "read:org", "read:user"]
    assert "token" not in json.loads(gh_config.path.read_text())
    assert json.loads(tools["check_github_auth"]()) == {"ok": True, "read_only": True}
    # The next sign-in uses the same KISS app.
    again = json.loads(tools["authenticate_github"]())
    assert again["status"] == "consent_required"
    assert auth_server.requests[-1]["form"]["client_id"] == "kiss-app"
    assert tools["clear_github_auth"]() == "GitHub configuration cleared."
    assert not vault_has_credentials("github")
    assert "github" not in ConsentSession._active


def test_github_expiring_token_is_refreshed_by_daemon(
    muse_env: Path, auth_server: _AuthServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An expiring grant becomes an oauth2_refresh_token entry the daemon renews."""
    monkeypatch.setenv("GITHUB_OAUTH_BASE", auth_server.base_url)
    monkeypatch.setenv("KISS_GITHUB_CLIENT_ID", "env-app")
    auth_server.expiring = True
    auth_server.expires_in = 30  # inside the 60 s skew: refresh on first use
    agent = GitHubAgent()
    agent._backend._base_url = auth_server.base_url
    tools = auth_tools(agent)
    started = json.loads(tools["authenticate_github"](scope="repo"))
    assert started["status"] == "consent_required"
    assert auth_server.requests[0]["form"]["client_id"] == "env-app"
    auth_server.approve()
    done = finish_tool(tools["finish_github_auth"])
    assert done["ok"] is True and done["login"] == "octocat"
    entry = _vault_entry("github")["authorized_user_info"]
    assert entry["kind"] == "oauth2_refresh_token"
    assert entry["token_url"] == f"{auth_server.base_url}/login/oauth/access_token"
    assert entry["client_id"] == "env-app"
    assert "token_scope" not in entry
    # The /user validation used the freshly issued token directly (no
    # refresh yet); the first boundary call forces one (30 s lifetime).
    assert auth_server.refreshes == 0
    data, error = agent._backend._api("GET", "/user")
    assert error == "" and data["login"] == "octocat"
    assert auth_server.refreshes == 1
    refresh_request = next(
        r for r in auth_server.requests if r["form"].get("grant_type") == "refresh_token"
    )
    assert refresh_request["form"] == {
        "grant_type": "refresh_token",
        "refresh_token": "refresh-1",
        "client_id": "env-app",
    }
    # GitHub answers form-encoded unless JSON is asked for explicitly.
    assert refresh_request["headers"]["Accept"] == "application/json"
    # The rotated refresh token replaced the stored one; every later
    # call refreshes again because the lifetime stays within the skew.
    assert _vault_entry("github")["authorized_user_info"]["refresh_token"] == "refresh-2"
    data, error = agent._backend._api("GET", "/user")
    assert error == "" and data["login"] == "octocat"
    assert auth_server.refreshes == 2
    # A refresh refusal surfaces as a boundary error naming the OAuth code only.
    auth_server.refresh_error = "invalid_grant"
    with pytest.raises(MuseAuthError, match="invalid_grant"):
        agent._backend._api("GET", "/user")


def test_github_denied_and_rejected_client(
    muse_env: Path, auth_server: _AuthServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Denied consent and a refused client ID report errors and enroll nothing."""
    monkeypatch.setenv("GITHUB_OAUTH_BASE", auth_server.base_url)
    agent = GitHubAgent()
    tools = auth_tools(agent)
    monkeypatch.setenv("KISS_GITHUB_CLIENT_ID", "rejected-client")
    rejected = json.loads(tools["authenticate_github"]())
    assert rejected == {
        "ok": False,
        "error": "device authorization refused (invalid_client: unknown app)",
    }
    assert "github" not in ConsentSession._active

    monkeypatch.setenv("KISS_GITHUB_CLIENT_ID", "kiss-app")
    assert json.loads(tools["authenticate_github"]())["status"] == ("consent_required")
    auth_server.deny()
    denied = finish_tool(tools["finish_github_auth"])
    assert denied == {
        "ok": False,
        "error": "GitHub sign-in failed: sign-in refused (access_denied)",
    }
    assert not vault_has_credentials("github")
    assert agent._is_authenticated() is False
    # Without a session, finish explains what to do.
    assert json.loads(tools["finish_github_auth"]()) == {
        "ok": False,
        "error": "GitHub sign-in failed: no sign-in in progress; call authenticate_github() first",
    }


# ---------------------------------------------------------- GitHub (legacy)


def test_github_device_flow_legacy_mode(
    isolated_kiss_home: Path, auth_server: _AuthServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With Muse-auth off the device-flow token lands in config.json."""
    assert os.environ.get("KISS_MUSE_AUTH") == "0"  # pinned by tests/conftest.py
    monkeypatch.setenv("GITHUB_OAUTH_BASE", auth_server.base_url)
    monkeypatch.setenv("KISS_GITHUB_CLIENT_ID", "kiss-app")
    agent = GitHubAgent()
    agent._backend._base_url = auth_server.base_url
    tools = auth_tools(agent)
    unauth = tools["check_github_auth"]()
    assert "finish_github_auth" in unauth and "github.com/login/device" in unauth
    started = json.loads(tools["authenticate_github"]())
    assert started["status"] == "consent_required"
    auth_server.approve()
    done = finish_tool(tools["finish_github_auth"])
    assert done["ok"] is True and done["read_only"] is False
    assert json.loads(gh_config.path.read_text()) == {
        "token": "access-1",
        "read_only": "false",
    }
    assert agent._backend._token == "access-1"
    assert json.loads(tools["check_github_auth"]()) == {"ok": True, "read_only": False}


# ------------------------------------------------------------------- Twitch


def test_twitch_device_code_grant_and_refresh(
    muse_env: Path, auth_server: _AuthServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Twitch: pre-filled activate link, scopes repeated on poll, daemon refresh."""
    monkeypatch.setenv("TWITCH_OAUTH_BASE", auth_server.base_url)
    auth_server.expiring = True
    auth_server.expires_in = 30
    agent = TwitchAgent()
    agent._backend._helix_base = f"{auth_server.base_url}/helix"
    tools = auth_tools(agent)
    empty = tools["authenticate_twitch"]("  ")
    assert empty.startswith("client_id cannot be empty.")
    assert "https://dev.twitch.tv/console/apps" in empty and "ask_user_question" in empty
    unauth = tools["check_twitch_auth"]()
    assert "twitch.tv/activate" in unauth and "finish_twitch_auth" in unauth

    started = json.loads(tools["authenticate_twitch"]("cid1", channel_name="kisscaster"))
    assert started["status"] == "consent_required"
    assert started["verification_uri"].startswith(
        "https://www.twitch.tv/activate?public=true&device-code=CODE-"
    )
    assert auth_server.requests[0]["form"]["scopes"].startswith("user:read:chat user:write:chat")
    # Nothing is written until the sign-in lands.
    assert not tw_config.path.exists()
    auth_server.approve()
    done = finish_tool(tools["finish_twitch_auth"])
    assert done == {
        "ok": True,
        "message": "Twitch credentials saved (Muse-auth).",
        "login": "kisscaster",
    }
    polls = [r["form"] for r in auth_server.requests if r["path"] == "/oauth2/token"]
    assert polls[0]["grant_type"] == _device_auth.DEVICE_CODE_GRANT
    assert polls[0]["scopes"] == auth_server.requests[0]["form"]["scopes"]
    entry = _vault_entry("twitch")["authorized_user_info"]
    assert entry["kind"] == "oauth2_refresh_token"
    assert entry["token_url"] == f"{auth_server.base_url}/oauth2/token"
    # The pre-store probe used the fresh token directly; the first
    # boundary read forces a refresh (30 s lifetime).
    assert auth_server.refreshes == 0
    assert agent._backend._client_id == "cid1"
    assert agent._backend._muse is True
    assert json.loads(tools["check_twitch_auth"]())["login"] == "kisscaster"
    assert auth_server.refreshes == 1
    assert json.loads(tw_config.path.read_text()) == {
        "client_id": "cid1",
        "channel_name": "kisscaster",
    }
    assert tools["clear_twitch_auth"]() == "Twitch authentication cleared."
    assert not vault_has_credentials("twitch")


def test_twitch_slow_down_and_token_path(
    muse_env: Path, auth_server: _AuthServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A slow_down answer backs off; the direct access-token path still works."""
    monkeypatch.setenv("TWITCH_OAUTH_BASE", auth_server.base_url)
    auth_server.slow_down_once = True
    agent = TwitchAgent()
    agent._backend._helix_base = f"{auth_server.base_url}/helix"
    tools = auth_tools(agent)
    monkeypatch.setattr(_device_auth, "_SLOW_DOWN_STEP", 0.05)
    tools["authenticate_twitch"]("cid1", scopes="clips:edit")
    session = ConsentSession._active["twitch"]
    assert isinstance(session, DeviceFlowSession)
    auth_server.approve()
    done = finish_tool(tools["finish_twitch_auth"])
    assert done["ok"] is True
    assert session._interval == pytest.approx(1.05)  # 1 s + the slow-down step
    assert _vault_entry("twitch")["authorized_user_info"] == {
        "kind": "bearer",
        "token": "access-1",
    }
    # Direct token: enrolled as bearer, validated, secret never persisted.
    auth_server.access_tokens["hand-token"] = "clips:edit"
    direct = json.loads(
        tools["authenticate_twitch"]("cid1", "unused-secret", "hand-token", "kisscaster")
    )
    assert direct["ok"] is True and direct["login"] == "kisscaster"
    assert _vault_entry("twitch")["authorized_user_info"] == {
        "kind": "bearer",
        "token": "hand-token",
    }
    assert "unused-secret" not in tw_config.path.read_text()


def test_twitch_legacy_mode_device_flow(
    isolated_kiss_home: Path, auth_server: _AuthServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With Muse-auth off the device-code access token is stored in config.json."""
    monkeypatch.setenv("TWITCH_OAUTH_BASE", auth_server.base_url)
    auth_server.expiring = True
    agent = TwitchAgent()
    agent._backend._helix_base = f"{auth_server.base_url}/helix"
    tools = auth_tools(agent)
    assert json.loads(tools["authenticate_twitch"]("cid1"))["status"] == "consent_required"
    auth_server.approve()
    done = finish_tool(tools["finish_twitch_auth"])
    assert done["ok"] is True and done["login"] == "kisscaster"
    saved = json.loads(tw_config.path.read_text())
    assert saved["access_token"] == "access-1" and saved["client_id"] == "cid1"
    assert "refresh-1" not in tw_config.path.read_text()
    # Legacy direct path keeps its behaviour.
    auth_server.access_tokens["hand-token"] = ""
    direct = json.loads(tools["authenticate_twitch"]("cid1", "sec", "hand-token", "chan"))
    assert direct["ok"] is True
    assert json.loads(tw_config.path.read_text())["client_secret"] == "sec"


def _validating_twitch(frame_locals: dict[str, Any]) -> bool:
    """Match the pre-store ``/users`` validation of a Twitch sign-in."""
    return frame_locals.get("client_id") == "cid1"


@pytest.mark.parametrize("home", ["isolated_kiss_home", "muse_env"])
def test_twitch_clear_during_validation_is_not_undone(
    home: str,
    request: pytest.FixtureRequest,
    auth_server: _AuthServer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A clear that lands while a finished sign-in is validated stays cleared.

    The finish takes its session out of the registry before validating,
    so the clear had no session to cancel and the late store signed the
    account back in.  It now refuses to store once a clear changed the
    sign-in id since the sign-in started.
    """
    request.getfixturevalue(home)
    monkeypatch.setenv("TWITCH_OAUTH_BASE", auth_server.base_url)
    agent = TwitchAgent()
    agent._backend._helix_base = f"{auth_server.base_url}/helix"
    tools = auth_tools(agent)
    assert json.loads(tools["authenticate_twitch"]("cid1"))["status"] == "consent_required"
    auth_server.approve()
    result: list[dict[str, Any]] = []
    signer = threading.Thread(
        target=_finish_into, args=(tools["finish_twitch_auth"], result), daemon=True
    )
    from kiss.agents.third_party_agents.twitch.twitch_sea import _probe_token

    with Pause(_probe_token.__code__, _validating_twitch) as pause:
        signer.start()
        assert pause.paused.wait(30.0)
        assert tools["clear_twitch_auth"]() == "Twitch authentication cleared."
        pause.release()
        signer.join(30.0)
    assert not signer.is_alive()
    assert result[0]["ok"] is False and "cleared meanwhile" in result[0]["error"]
    assert not agent._is_authenticated()
    assert not tw_config.path.exists() and not vault_has_credentials("twitch")


def _finish_into(finish: Any, result: list[dict[str, Any]]) -> None:
    """Run :func:`finish_tool` on *finish* and append its answer to *result*."""
    result.append(finish_tool(finish))


def _answer_into(call: Any, answers: list[str]) -> None:
    """Append the answer of *call* to *answers* (a thread's target)."""
    answers.append(call())


# The generator behind the ``config_file_lock`` context manager: it starts at the lock's entry.
_CONFIG_LOCK_CODE = inspect.unwrap(config_file_lock).__code__


def _assert_blocked(thread: threading.Thread, entered: threading.Event) -> None:
    """Assert *thread* reached the lock or turn it races for (*entered*) and waits there."""
    assert entered.wait(10.0), "the competitor never tried for the lock"
    thread.join(0.2)
    assert thread.is_alive(), "the competitor got past a lock the held thread owns"


def _join_started(*threads: threading.Thread) -> None:
    """Join every started one of *threads* for at most 30 seconds (a test's cleanup)."""
    for thread in threads:
        if thread.ident is not None:
            thread.join(30.0)


# ----------------------------------------------------------------- MS Teams


def test_msteams_device_code_delegated_token(
    muse_env: Path, auth_server: _AuthServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MS Teams: device code → refresh-token entry with scope, probed via Graph."""
    monkeypatch.setenv("MSTEAMS_LOGIN_BASE", auth_server.base_url)
    monkeypatch.setenv("KISS_MSTEAMS_CLIENT_ID", "app-1")
    auth_server.expiring = True
    agent = MSTeamsAgent()
    agent._backend._graph_base = f"{auth_server.base_url}/v1.0"
    tools = auth_tools(agent)
    unauth = tools["check_msteams_auth"]()
    assert "microsoft.com/devicelogin" in unauth and "finish_msteams_auth" in unauth
    monkeypatch.setenv("KISS_MSTEAMS_CLIENT_ID", "")
    missing = json.loads(tools["authenticate_msteams"]())
    assert missing == {
        "ok": False,
        "error": missing_client_id_error("msteams", "Microsoft Teams"),
    }
    monkeypatch.setenv("KISS_MSTEAMS_CLIENT_ID", "app-1")
    assert "GUID or verified domain" in tools["authenticate_msteams"]("bad/tenant")
    assert not auth_server.requests

    started = json.loads(tools["authenticate_msteams"](_MS_TENANT, bot_id="B1"))
    assert started["status"] == "consent_required"
    assert started["verification_uri"] == "https://microsoft.com/devicelogin"
    assert started["user_code"]
    device = auth_server.requests[0]
    assert device["path"] == f"/{_MS_TENANT}/oauth2/v2.0/devicecode"
    assert device["form"]["scope"].startswith("offline_access User.Read")
    # Nothing is written until the sign-in lands.
    assert not ms_config.path.exists()
    auth_server.approve()
    done = finish_tool(tools["finish_msteams_auth"])
    assert done == {"ok": True, "message": "MS Teams credentials saved (Muse-auth)."}
    assert json.loads(ms_config.path.read_text()) == {"tenant_id": _MS_TENANT, "bot_id": "B1"}
    entry = _vault_entry("msteams")["authorized_user_info"]
    assert entry["kind"] == "oauth2_refresh_token"
    assert entry["token_url"] == f"{auth_server.base_url}/{_MS_TENANT}/oauth2/v2.0/token"
    assert entry["client_id"] == "app-1"
    assert entry["token_scope"] == device["form"]["scope"]
    assert agent._backend._access_token.startswith("muse-sgt.msteams.")
    assert agent._backend._bot_id == "B1"
    # The scratch validation entry is gone; only the live one remains.
    vault_files = sorted(p.name for p in (muse_auth_dir() / "vault").glob("*.json"))
    assert vault_files == ["msteams.json"]
    checked = json.loads(tools["check_msteams_auth"]())
    assert checked == {"ok": True, "message": "MS Teams authenticated (Muse-auth)."}
    # Force a refresh: rewrite the expiry (test-side) and read again.
    entry_file = muse_auth_dir() / "vault" / "msteams.json"
    payload = json.loads(entry_file.read_text())
    payload["authorized_user_info"]["expires_at"] = time.time() - 1
    entry_file.write_text(json.dumps(payload))
    assert json.loads(tools["check_msteams_auth"]())["ok"] is True
    refresh = next(
        r["form"] for r in auth_server.requests if r["form"].get("grant_type") == "refresh_token"
    )
    assert refresh["client_id"] == "app-1" and refresh["scope"] == device["form"]["scope"]
    assert "client_secret" not in refresh
    assert tools["clear_msteams_auth"]() == "MS Teams authentication cleared."


def _storing_msteams(frame_locals: dict[str, Any]) -> bool:
    """Match the ``store_credentials`` call that enrolls the live ``msteams`` credential."""
    return frame_locals.get("service") == "msteams"


def test_msteams_clear_waits_for_a_sign_in_under_way(
    muse_env: Path, auth_server: _AuthServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A clear that arrives while a sign-in is being enrolled lands after it, whole.

    The sign-in saved its metadata and then stored its credential with no
    lock across the two, and the clear removed the two separately: a
    clear in between left the sign-in's credential in the vault with no
    metadata next to it.

    The other half of the enrollment, a backend that cannot be wired
    once the credential is stored, needs a daemon that fails between two
    consecutive calls and is not reachable without a test double.
    """
    monkeypatch.setenv("MSTEAMS_LOGIN_BASE", auth_server.base_url)
    monkeypatch.setenv("KISS_MSTEAMS_CLIENT_ID", "app-1")
    auth_server.expiring = True  # the sign-in needs the refresh token it comes with
    agent = MSTeamsAgent()
    agent._backend._graph_base = f"{auth_server.base_url}/v1.0"
    tools = auth_tools(agent)
    assert json.loads(tools["authenticate_msteams"](_MS_TENANT))["status"] == "consent_required"
    auth_server.approve()
    results: list[dict[str, Any]] = []
    answers: list[str] = []
    signer = threading.Thread(
        target=_finish_into, args=(tools["finish_msteams_auth"], results), daemon=True
    )
    clearer = threading.Thread(
        target=_answer_into, args=(tools["clear_msteams_auth"], answers), daemon=True
    )
    locking = threading.Event()
    hold = Pause(store_credentials.__code__, _storing_msteams)
    try:
        with Pauses(hold, Pause(_CONFIG_LOCK_CODE, functools.partial(noted_on, clearer, locking))):
            signer.start()
            assert hold.paused.wait(30.0)
            clearer.start()
            # It waits for the enrollment's lock instead of landing inside it.
            _assert_blocked(clearer, locking)
    finally:
        _join_started(signer, clearer)
    assert not signer.is_alive() and not clearer.is_alive()
    assert results[0]["ok"] is True and answers == ["MS Teams authentication cleared."]
    assert not ms_config.path.exists() and not vault_has_credentials("msteams")


def test_msteams_device_code_requires_refresh_token_and_muse(
    muse_env: Path, auth_server: _AuthServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without offline_access (no refresh token) the sign-in is rejected."""
    monkeypatch.setenv("MSTEAMS_LOGIN_BASE", auth_server.base_url)
    monkeypatch.setenv("KISS_MSTEAMS_CLIENT_ID", "app-1")
    agent = MSTeamsAgent()
    agent._backend._graph_base = f"{auth_server.base_url}/v1.0"
    tools = auth_tools(agent)
    # With no tenant the multi-tenant "organizations" authority is used.
    assert json.loads(tools["authenticate_msteams"]())["status"] == "consent_required"
    assert auth_server.requests[0]["path"] == "/organizations/oauth2/v2.0/devicecode"
    assert auth_server.requests[0]["form"]["client_id"] == "app-1"
    auth_server.approve()
    result = finish_tool(tools["finish_msteams_auth"])
    assert result["ok"] is False and "offline_access" in result["error"]
    assert not vault_has_credentials("msteams")
    # The tenant rides on the session, so a config.json edited while the
    # sign-in is pending cannot redirect the finish step.
    assert json.loads(tools["authenticate_msteams"](_MS_TENANT))["status"] == ("consent_required")
    ms_config.path.parent.mkdir(parents=True, exist_ok=True)
    ms_config.path.write_text(json.dumps({"tenant_id": "bad/tenant"}))
    auth_server.approve()
    result = finish_tool(tools["finish_msteams_auth"])
    assert result["ok"] is False and "offline_access" in result["error"]
    assert not vault_has_credentials("msteams")


def test_msteams_legacy_mode_rejects_device_code(
    isolated_kiss_home: Path, auth_server: _AuthServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Legacy mode has no vault to refresh in; the tool says so and does nothing."""
    monkeypatch.setenv("MSTEAMS_LOGIN_BASE", auth_server.base_url)
    monkeypatch.setenv("KISS_MSTEAMS_CLIENT_ID", "app-1")
    agent = MSTeamsAgent()
    tools = auth_tools(agent)
    result = json.loads(tools["authenticate_msteams"](_MS_TENANT))
    assert result["ok"] is False and "KISS_MUSE_AUTH=0" in result["error"]
    assert not auth_server.requests
    assert "msteams" not in ConsentSession._active


# ----------------------------------------------------------------- Nextcloud


def test_nextcloud_login_flow_v2_enrolls_app_password(
    muse_env: Path, nextcloud_server: _NextcloudServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nextcloud: URL only → login link → grant → app password in the vault."""
    agent = NextcloudTalkAgent()
    tools = auth_tools(agent)
    unauth = tools["check_nextcloud_auth"]()
    assert "authenticate_nextcloud(url=...)" in unauth and "finish_nextcloud_auth" in unauth
    assert tools["authenticate_nextcloud"]("  ") == "url cannot be empty."
    assert json.loads(tools["authenticate_nextcloud"]("https://bad..host"))["ok"] is False
    assert "together" in tools["authenticate_nextcloud"](nextcloud_server.base_url, "alice")

    started = json.loads(tools["authenticate_nextcloud"](nextcloud_server.base_url + "/"))
    assert started["status"] == "consent_required"
    assert started["verification_uri"] == f"{nextcloud_server.base_url}/login/v2/flow/poll-1"
    assert started["user_code"] == ""
    assert "enter the code" not in started["instructions"]
    assert nextcloud_server.requests[0]["headers"]["User-Agent"] == PRODUCT_NAME
    monkeypatch.setattr(_device_auth, "_FINISH_WAIT_S", 0.2)
    pending = json.loads(tools["finish_nextcloud_auth"]())
    assert pending["status"] == "pending"
    nextcloud_server.grant()
    done = finish_tool(tools["finish_nextcloud_auth"])
    assert done == {"ok": True, "message": "Nextcloud credentials saved (Muse-auth)."}
    import base64

    expected = "Basic " + base64.b64encode(b"alice@example.com:app-password-poll-1").decode()
    entry = _vault_entry("nextcloud")
    assert entry["authorized_user_info"] == {
        "kind": "header",
        "header": "Authorization",
        "token": expected,
    }
    assert entry["hosts"] == [f"127.0.0.1:{nextcloud_server.server_port}"]
    assert json.loads(nc_config.path.read_text()) == {
        "url": nextcloud_server.base_url,
        "username": "alice@example.com",
        "login_flow": "true",
    }
    assert agent._backend._muse is True and agent._backend._auth == ("alice@example.com", "")
    checked = json.loads(tools["check_nextcloud_auth"]())
    assert checked == {"ok": True, "room_count": 1}
    # A password revoked server-side is reported, not hidden behind an
    # empty room list.
    nextcloud_server.app_passwords.clear()
    revoked = json.loads(tools["check_nextcloud_auth"]())
    assert revoked == {"ok": False, "error": "Authentication failed: HTTP 401, OCS statuscode 997"}
    nextcloud_server.app_passwords["app-password-poll-1"] = "alice@example.com"
    # Clearing a login-flow connection revokes its app password on the server.
    assert tools["clear_nextcloud_auth"]() == (
        "Nextcloud authentication cleared; the app password was revoked."
    )
    assert nextcloud_server.revoked == ["app-password-poll-1"]
    assert not vault_has_credentials("nextcloud")
    assert not nc_config.path.exists()


@pytest.fixture()
def users_chrome(isolated_kiss_home: Path, tmp_path: Path) -> Any:
    """The user's Chrome as the kiss-web daemon reaches it.

    A real Chromium runs the extension this installation ships, connected
    to this process's bridge, and sign-in pages go to it through the
    opener the daemon registers at start-up.
    """
    bridge = ChromeBridge.instance(takeover=True)
    extension = str(extension_dir())
    try:
        with sync_playwright() as playwright:
            context = playwright.chromium.launch_persistent_context(
                str(tmp_path / "chrome_profile"),
                channel="chromium",
                headless=True,
                args=[f"--disable-extensions-except={extension}", f"--load-extension={extension}"],
            )
            try:
                assert bridge.wait_for_extension(30), "the extension never connected"
                set_user_browser_opener(my_chrome.open_here)
                yield
            finally:
                set_user_browser_opener(None)
                context.close()
    finally:
        ChromeBridge.shutdown()


def test_the_agent_completes_the_nextcloud_sign_in_in_the_users_chrome(
    muse_env: Path, nextcloud_server: _NextcloudServer, users_chrome: None
) -> None:
    """With the user's Chrome reachable the whole sign-in runs without the user.

    The page opens as a tab of that Chrome, the tool the agent holds
    while Nextcloud is not signed in presses "Grant access" on it, and
    the finish tool enrolls the app password: nobody is asked anything.
    """
    agent = NextcloudTalkAgent()
    tools = auth_tools(agent)
    started = json.loads(tools["authenticate_nextcloud"](nextcloud_server.base_url))
    assert started["status"] == "consent_required" and started["opened_in"] == "my_chrome"
    tab = my_chrome_tab(started["verification_uri"])
    assert f"is open in the user's own Chrome (tab id {tab})" in started["instructions"]
    assert "Work the page YOURSELF with use_my_chrome" in started["instructions"]
    # What the instructions ask of the agent: snapshot the tab, press the button.
    use_my_chrome = agent._get_tools()[-1]
    assert use_my_chrome.__name__ == "use_my_chrome"
    page = use_my_chrome("snapshot", tab_id=tab).split("\n")
    (grant,) = [line for line in page if line.endswith('<button> "Grant access"')]
    clicked = use_my_chrome("click", tab_id=tab, uid=int(grant[1 : grant.index("]")]))
    assert "Grant access" in clicked
    # The page confirms (its text is read with evaluate: a snapshot lists only
    # controls), and the agent closes the tab it worked in, as the rule says.
    assert "read the page's text or a value with evaluate" in started["instructions"]
    assert "close that tab with close_tab" in started["instructions"]
    deadline = time.monotonic() + 15
    while "Account connected" not in use_my_chrome(
        "evaluate", tab_id=tab, script="document.body.innerText"
    ):
        assert time.monotonic() < deadline, "the page never confirmed"
        time.sleep(0.1)
    assert f"id={tab} " in use_my_chrome("list_tabs")
    assert use_my_chrome("close_tab", tab_id=tab) == "Tab closed."
    assert f"id={tab} " not in use_my_chrome("list_tabs")
    done = finish_tool(tools["finish_nextcloud_auth"])
    granted = [r["form"] for r in nextcloud_server.requests if r["path"] == "/login/v2/grant"]
    assert granted == [{"stateToken": "poll-1"}]  # the page's own form, sent by that Chrome
    assert done == {"ok": True, "message": "Nextcloud credentials saved (Muse-auth)."}
    assert json.loads(tools["check_nextcloud_auth"]()) == {"ok": True, "room_count": 1}
    # Signed in, the agent holds the Nextcloud tools and no browser tool.
    assert "use_my_chrome" not in [tool.__name__ for tool in agent._get_tools()]


@pytest.fixture()
def browser_tab_daemon(
    isolated_kiss_home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Any:
    """The Browser tab as the kiss-web daemon offers it on a machine without a desktop.

    The daemon's real service streams a real Chromium; sign-in pages go
    to it through the opener the daemon registers at start-up, and the
    agent's browser tool is given the service, as the daemon gives it.
    """
    monkeypatch.setenv("KISS_HEADLESS", "1")
    printer = MemoryPrinter()
    service = BrowserTabService(printer, tmp_path / "tab_profile")
    tool = WebUseTool(user_data_dir=str(tmp_path / "agent_profile"), live_browser=service)
    set_browser_tab_opener(service.open_for_user, service.waits_for_user)
    try:
        yield service, printer, tool
    finally:
        set_browser_tab_opener(None)
        tool.close()
        service.shutdown()
        web_stealth.stop_virtual_display()


def _tab_events(printer: MemoryPrinter, kind: str) -> list[str]:
    """The tab ids of the *kind* events the service has broadcast so far."""
    return [e["tab_id"] for e in list(printer.emitted) if e["type"] == kind]


def test_the_agent_completes_the_nextcloud_sign_in_in_the_browser_tab(
    muse_env: Path, nextcloud_server: _NextcloudServer, browser_tab_daemon: Any
) -> None:
    """On a machine without a desktop the agent completes the sign-in in the Browser tab.

    The page opens in the tab every surface shows, the agent's own
    ``go_to_url`` of that URL puts it on that very tab (no second tab,
    no second load), it presses "Grant access" there, the finish tool
    enrolls the app password, and ``show_browser(visible=False)`` closes
    the tab: nobody is asked anything.
    """
    service, printer, tool = browser_tab_daemon
    agent = NextcloudTalkAgent()
    tools = auth_tools(agent)
    started = json.loads(tools["authenticate_nextcloud"](nextcloud_server.base_url))
    assert started["status"] == "consent_required" and started["opened_in"] == "browser_tab"
    login_url = started["verification_uri"]
    assert f"The sign-in page {login_url} is open in the Browser tab" in started["instructions"]
    assert "Work the page YOURSELF with your browser tools" in started["instructions"]
    opened = _tab_events(printer, "openBrowserTab")  # announced, then focused
    (tab_id,) = set(opened)
    flow_path = urlsplit(login_url).path

    # What the instructions ask of the agent: go to that exact URL, press the button.
    page = tool.go_to_url(login_url)
    assert page.startswith("Note: you are on the page in the Browser tab that the user sees")
    assert tool._live_tab == tab_id and _tab_events(printer, "openBrowserTab") == opened
    loads = [r for r in nextcloud_server.requests if r["path"] == flow_path]
    assert len(loads) == 1  # the daemon's load; the agent's go_to_url added none
    (grant,) = [line for line in page.split("\n") if 'button "Grant access"' in line]
    confirmed = tool.click(int(grant[grant.index("[") + 1 : grant.index("]")]))
    assert "Account connected" in confirmed

    done = finish_tool(tools["finish_nextcloud_auth"])
    granted = [r["form"] for r in nextcloud_server.requests if r["path"] == "/login/v2/grant"]
    assert granted == [{"stateToken": "poll-1"}]  # the page's own form, sent by that tab
    assert done == {"ok": True, "message": "Nextcloud credentials saved (Muse-auth)."}
    assert json.loads(tools["check_nextcloud_auth"]()) == {"ok": True, "room_count": 1}

    # The page confirmed: the agent leaves, the tab closes, nothing is loaded again.
    assert "call show_browser(visible=False), which closes that tab" in started["instructions"]
    asked = [r["path"] for r in nextcloud_server.requests]
    assert tool.show_browser(visible=False) == "Browser is now headless."
    deadline = time.monotonic() + 15
    while _tab_events(printer, "closeBrowserTab") != [tab_id]:
        assert time.monotonic() < deadline, "the tab never closed"
        time.sleep(0.05)
    assert [r["path"] for r in nextcloud_server.requests] == asked


def test_nextcloud_login_flow_failure_paths(
    muse_env: Path, nextcloud_server: _NextcloudServer
) -> None:
    """Servers without Login Flow v2 or with a foreign poll endpoint are refused."""
    agent = NextcloudTalkAgent()
    tools = auth_tools(agent)
    nextcloud_server.disabled = True
    refused = json.loads(tools["authenticate_nextcloud"](nextcloud_server.base_url))
    assert refused == {
        "ok": False,
        "error": f"{nextcloud_server.base_url} did not offer Nextcloud Login Flow v2 (HTTP 404)",
    }
    nextcloud_server.disabled = False
    nextcloud_server.foreign_endpoint = True
    foreign = json.loads(tools["authenticate_nextcloud"](nextcloud_server.base_url))
    assert foreign["ok"] is False and "another origin" in foreign["error"]
    assert "nextcloud" not in ConsentSession._active
    assert json.loads(tools["finish_nextcloud_auth"]()) == {
        "ok": False,
        "error": "Nextcloud sign-in failed: no sign-in in progress; call "
        "authenticate_nextcloud() first",
    }
    # Starting a new flow cancels the previous pending one.
    nextcloud_server.foreign_endpoint = False
    tools["authenticate_nextcloud"](nextcloud_server.base_url)
    first = ConsentSession._active["nextcloud"]
    tools["authenticate_nextcloud"](nextcloud_server.base_url)
    second = ConsentSession._active["nextcloud"]
    assert first is not second and first._cancelled is True
    first._thread.join(timeout=3.0)
    assert not first._thread.is_alive()
    # Direct credentials still work (and reject a wrong app password).
    nextcloud_server.app_passwords["manual-pw"] = "bob"
    direct = json.loads(
        tools["authenticate_nextcloud"](nextcloud_server.base_url, "bob", "manual-pw")
    )
    assert direct["ok"] is True
    bad = json.loads(tools["authenticate_nextcloud"](nextcloud_server.base_url, "bob", "wrong"))
    assert bad == {"ok": False, "error": "Authentication failed: HTTP 401, OCS statuscode 997"}
    # The rejected attempt left bob's working credential in place.
    assert vault_has_credentials("nextcloud")
    assert json.loads(tools["check_nextcloud_auth"]()) == {"ok": True, "room_count": 1}
    # A hand-supplied app password is not revoked when cleared.
    assert tools["clear_nextcloud_auth"]() == "Nextcloud authentication cleared."
    assert nextcloud_server.revoked == []


def _for_nextcloud(frame_locals: dict[str, Any]) -> bool:
    """Match the Muse client call made for the ``nextcloud`` service."""
    return frame_locals.get("service") == "nextcloud"


def test_nextcloud_login_flow_marker_stays_with_its_own_sign_in(
    muse_env: Path, nextcloud_server: _NextcloudServer
) -> None:
    """A direct sign-in made while a browser sign-in is finishing is not marked browser-managed.

    The marker was added in a second write after the backend was wired,
    to whatever config was stored by then; on a hand-given app password
    it makes clearing the connection revoke that password.
    """
    tools = auth_tools(NextcloudTalkAgent())
    started = json.loads(tools["authenticate_nextcloud"](nextcloud_server.base_url))
    assert started["status"] == "consent_required"
    nextcloud_server.grant()
    nextcloud_server.app_passwords["direct-pw"] = "bob"
    direct_sign_in = functools.partial(
        auth_tools(NextcloudTalkAgent())["authenticate_nextcloud"],
        nextcloud_server.base_url,
        "bob",
        "direct-pw",
    )
    results: list[dict[str, Any]] = []
    answers: list[str] = []
    browser = threading.Thread(
        target=_finish_into, args=(tools["finish_nextcloud_auth"], results), daemon=True
    )
    direct = threading.Thread(target=_answer_into, args=(direct_sign_in, answers), daemon=True)
    turning = threading.Event()
    hold = Pause(mint_surrogate.__code__, _for_nextcloud)
    try:
        with Pauses(hold, Pause(_take_turn.__code__, functools.partial(noted_on, direct, turning))):
            browser.start()
            assert hold.paused.wait(10.0)  # stored, and now wiring its backend
            direct.start()
            _assert_blocked(direct, turning)  # it lands once the browser sign-in is through
    finally:
        _join_started(browser, direct)
    assert not browser.is_alive() and not direct.is_alive()
    assert results[0]["ok"] is True and json.loads(answers[0])["ok"] is True
    stored = json.loads(nc_config.path.read_text())
    assert stored == {"url": nextcloud_server.base_url, "username": "bob"}


def _browser_probe(frame_locals: dict[str, Any]) -> bool:
    """Match the credential check of the browser sign-in (the emulator's login name)."""
    return frame_locals.get("username") == "alice@example.com"


@pytest.mark.parametrize("later", ["direct", "clear"])
def test_nextcloud_browser_sign_in_checked_during_a_later_one_is_not_stored(
    later: str, muse_env: Path, nextcloud_server: _NextcloudServer
) -> None:
    """A collected browser grant whose check outlasts a direct sign-in or a clear stores nothing."""
    from kiss.agents.third_party_agents.nextcloud.nextcloud_sea import _probe_credentials

    tools = auth_tools(NextcloudTalkAgent())
    started = json.loads(tools["authenticate_nextcloud"](nextcloud_server.base_url))
    assert started["status"] == "consent_required"
    nextcloud_server.grant()
    nextcloud_server.app_passwords["direct-pw"] = "bob"
    other = auth_tools(NextcloudTalkAgent())
    results: list[dict[str, Any]] = []
    browser = threading.Thread(
        target=_finish_into, args=(tools["finish_nextcloud_auth"], results), daemon=True
    )
    with Pause(_probe_credentials.__code__, _browser_probe) as pause:
        browser.start()
        assert pause.paused.wait(10.0)  # the grant is collected, its check not sent
        if later == "direct":
            direct = other["authenticate_nextcloud"]
            assert json.loads(direct(nextcloud_server.base_url, "bob", "direct-pw"))["ok"]
        else:
            assert other["clear_nextcloud_auth"]() == "Nextcloud authentication cleared."
        pause.release()
        browser.join(10.0)
    assert not browser.is_alive()
    assert results[0]["ok"] is False and "Not stored" in results[0]["error"]
    if later == "direct":
        stored = json.loads(nc_config.path.read_text())
        assert stored == {"url": nextcloud_server.base_url, "username": "bob"}
    else:
        assert not nc_config.path.exists() and not vault_has_credentials("nextcloud")


@pytest.mark.parametrize("later", ["direct", "clear"])
def test_nextcloud_browser_sign_in_finished_before_a_later_one_cancels_it_is_not_stored(
    later: str, isolated_kiss_home: Path, nextcloud_server: _NextcloudServer
) -> None:
    """A browser sign-in finished between a later one's turn and its cancel stores nothing."""
    tools = auth_tools(NextcloudTalkAgent())
    started = json.loads(tools["authenticate_nextcloud"](nextcloud_server.base_url))
    assert started["status"] == "consent_required"
    nextcloud_server.grant()
    nextcloud_server.app_passwords["direct-pw"] = "bob"
    other = auth_tools(NextcloudTalkAgent())
    answers: list[str] = []
    if later == "direct":
        call = functools.partial(
            other["authenticate_nextcloud"], nextcloud_server.base_url, "bob", "direct-pw"
        )
    else:
        call = other["clear_nextcloud_auth"]
    later_thread = threading.Thread(target=_answer_into, args=(call, answers), daemon=True)
    results: list[dict[str, Any]] = []
    browser = threading.Thread(
        target=_finish_into, args=(tools["finish_nextcloud_auth"], results), daemon=True
    )
    looking = threading.Event()
    hold = Pause(ConsentSession.cancel_active.__code__, any_call)
    look = Pause(_current_turn.__code__, functools.partial(noted_on, browser, looking))
    try:
        with Pauses(hold, look):
            later_thread.start()
            # The later one took its turn, the session is not cancelled.
            assert hold.paused.wait(10.0)
            browser.start()
            # It would finish here unless the turn and the cancel are one step.
            _assert_blocked(browser, looking)
    finally:
        _join_started(later_thread, browser)
    assert not browser.is_alive() and not later_thread.is_alive()
    assert results[0]["ok"] is False
    if later == "direct":
        assert json.loads(answers[0])["ok"] is True
        assert json.loads(nc_config.path.read_text())["username"] == "bob"
    else:
        assert answers[0] == "Nextcloud authentication cleared."
        assert not nc_config.path.exists()


def test_nextcloud_credential_check_follows_no_redirect(
    isolated_kiss_home: Path, nextcloud_server: _NextcloudServer
) -> None:
    """A ``/room`` that redirects to an endpoint accepting anything does not pass the check."""
    nextcloud_server.app_passwords["good-pw"] = "bob"
    tools = auth_tools(NextcloudTalkAgent())
    assert json.loads(tools["authenticate_nextcloud"](nextcloud_server.base_url, "bob", "good-pw"))[
        "ok"
    ]
    nextcloud_server.redirect_room = True
    bad = json.loads(tools["authenticate_nextcloud"](nextcloud_server.base_url, "eve", "nope"))
    assert bad["ok"] is False and "HTTP 302" in bad["error"]
    assert json.loads(nc_config.path.read_text())["username"] == "bob"
    assert "/accepting" not in [r["path"] for r in nextcloud_server.requests]


@pytest.mark.parametrize("same_agent", [False, True])
@pytest.mark.parametrize("home", ["isolated_kiss_home", "muse_env"])
def test_nextcloud_clear_leaves_a_sign_in_made_during_its_revocation(
    home: str, same_agent: bool, request: pytest.FixtureRequest, nextcloud_server: _NextcloudServer
) -> None:
    """A sign-out that waits for its revocation leaves a later sign-in, its own agent's too."""
    request.getfixturevalue(home)
    tools = auth_tools(NextcloudTalkAgent())
    assert json.loads(tools["authenticate_nextcloud"](nextcloud_server.base_url))["status"] == (
        "consent_required"
    )
    nextcloud_server.grant()
    assert finish_tool(tools["finish_nextcloud_auth"])["ok"] is True
    nextcloud_server.app_passwords["direct-pw"] = "bob"
    clearing = threading.Thread(target=tools["clear_nextcloud_auth"], daemon=True)
    with Pause(NextcloudTalkChannelBackend.revoke_app_password.__code__, any_call) as pause:
        clearing.start()
        assert pause.paused.wait(10.0)  # the sign-in to clear is read, its revocation not sent
        signing_in = tools if same_agent else auth_tools(NextcloudTalkAgent())
        direct = signing_in["authenticate_nextcloud"]
        assert json.loads(direct(nextcloud_server.base_url, "bob", "direct-pw"))["ok"] is True
        pause.release()
        clearing.join(10.0)
    assert not clearing.is_alive()
    assert "direct-pw" not in nextcloud_server.revoked
    assert json.loads(nc_config.path.read_text())["username"] == "bob"
    if same_agent:  # the agent is left on the sign-in it made meanwhile
        assert json.loads(tools["check_nextcloud_auth"]()) == {"ok": True, "room_count": 1}
    later = auth_tools(NextcloudTalkAgent())
    assert json.loads(later["check_nextcloud_auth"]()) == {"ok": True, "room_count": 1}
    # A config that is no JSON names no browser sign-in: it is cleared, nothing is revoked.
    nc_config.path.write_text("{corrupt")
    assert later["clear_nextcloud_auth"]() == "Nextcloud authentication cleared."
    assert not nc_config.path.exists() and "direct-pw" not in nextcloud_server.revoked


def test_nextcloud_clear_revokes_the_sign_in_it_read(
    muse_env: Path, nextcloud_server: _NextcloudServer
) -> None:
    """The revoking backend gets the sign-in the clear read, before its agent signs in again.

    It copied the agent's live surrogate after the read: a direct
    sign-in of the same agent landing between the two had its own app
    password revoked by the clear of the browser one.
    """
    tools = auth_tools(NextcloudTalkAgent())
    assert json.loads(tools["authenticate_nextcloud"](nextcloud_server.base_url))["status"] == (
        "consent_required"
    )
    nextcloud_server.grant()
    assert finish_tool(tools["finish_nextcloud_auth"])["ok"] is True
    nextcloud_server.app_passwords["direct-pw"] = "bob"
    clearing = threading.Thread(target=tools["clear_nextcloud_auth"], daemon=True)
    answers: list[str] = []
    direct_sign_in = functools.partial(
        tools["authenticate_nextcloud"], nextcloud_server.base_url, "bob", "direct-pw"
    )
    sign_in = threading.Thread(target=_answer_into, args=(direct_sign_in, answers), daemon=True)
    turning = threading.Event()
    hold = Pause(mint_surrogate.__code__, _for_nextcloud)
    try:
        with Pauses(
            hold, Pause(_take_turn.__code__, functools.partial(noted_on, sign_in, turning))
        ):
            clearing.start()
            assert hold.paused.wait(10.0)  # the revoking backend is being made
            sign_in.start()
            _assert_blocked(sign_in, turning)  # it lands once the clear has read its sign-in
    finally:
        _join_started(clearing, sign_in)
    assert not clearing.is_alive() and not sign_in.is_alive()
    assert json.loads(answers[0])["ok"] is True
    # Its surrogate ends with the later store, so the revocation may be refused; it
    # never reaches the later sign-in's password.
    assert set(nextcloud_server.revoked) <= {"app-password-poll-1"}
    assert json.loads(nc_config.path.read_text())["username"] == "bob"
    assert json.loads(tools["check_nextcloud_auth"]()) == {"ok": True, "room_count": 1}


def test_nextcloud_login_flow_legacy_mode(
    isolated_kiss_home: Path, nextcloud_server: _NextcloudServer, refusing_port: int
) -> None:
    """With Muse-auth off the app password is written to config.json."""
    agent = NextcloudTalkAgent()
    tools = auth_tools(agent)
    assert json.loads(tools["authenticate_nextcloud"](nextcloud_server.base_url))["status"] == (
        "consent_required"
    )
    nextcloud_server.grant()
    done = finish_tool(tools["finish_nextcloud_auth"])
    assert done == {"ok": True, "message": "Nextcloud credentials saved."}
    assert json.loads(nc_config.path.read_text()) == {
        "url": nextcloud_server.base_url,
        "username": "alice@example.com",
        "password": "app-password-poll-1",
        "login_flow": "true",
    }
    assert json.loads(tools["check_nextcloud_auth"]()) == {"ok": True, "room_count": 1}
    # A rejected app password (legacy) reports the failure and leaves
    # the working credential in place.
    bad = json.loads(tools["authenticate_nextcloud"](nextcloud_server.base_url, "bob", "nope"))
    assert bad == {"ok": False, "error": "Authentication failed: HTTP 401, OCS statuscode 997"}
    assert agent._is_authenticated() is True
    assert agent._backend._auth == ("alice@example.com", "app-password-poll-1")
    # A server that cannot be reached is reported, not raised.
    down = json.loads(
        tools["authenticate_nextcloud"](f"http://127.0.0.1:{refusing_port}", "bob", "nope")
    )
    assert down["ok"] is False and "Authentication failed: ConnectionError" in down["error"]
    # Clearing revokes the login-flow password (legacy Basic auth).
    assert tools["clear_nextcloud_auth"]() == (
        "Nextcloud authentication cleared; the app password was revoked."
    )
    assert nextcloud_server.revoked == ["app-password-poll-1"]


# ------------------------------------------------------- daemon validation


def test_daemon_validates_refresh_token_entries(muse_env: Path, auth_server: _AuthServer) -> None:
    """The daemon refuses malformed or unpinned oauth2_refresh_token payloads."""
    good = {
        "kind": "oauth2_refresh_token",
        "token_url": f"{auth_server.base_url}/login/oauth/access_token",
        "client_id": "app",
        "access_token": "a",
        "refresh_token": "r",
        "expires_at": time.time() + 100,
    }
    store_credentials("github", good, [])
    assert vault_has_credentials("github")
    with pytest.raises(MuseAuthError, match="unpinned OAuth token endpoint"):
        store_credentials("github", {**good, "token_url": "https://evil.example/token"}, [])
    with pytest.raises(MuseAuthError, match="invalid refresh_token value"):
        store_credentials("github", {**good, "refresh_token": "bad\nvalue"}, [])
    with pytest.raises(MuseAuthError, match="invalid expires_at value"):
        store_credentials("github", {**good, "expires_at": "soon"}, [])
    with pytest.raises(MuseAuthError, match="invalid expires_at value"):
        store_credentials("github", {**good, "expires_at": float("inf")}, [])
    with pytest.raises(MuseAuthError, match="invalid token_scope value"):
        store_credentials("github", {**good, "token_scope": "a\x00b"}, [])
    # Twitch's pinned host is id.twitch.tv; github.com is not accepted there.
    with pytest.raises(MuseAuthError, match="unpinned"):
        store_credentials(
            "twitch", {**good, "token_url": "https://github.com/login/oauth/access_token"}, []
        )
    # A malformed persisted expiry is treated as expired: the daemon refreshes.
    auth_server.expiring = True
    auth_server.refresh_tokens["r"] = "repo"
    entry_file = muse_auth_dir() / "vault" / "github.json"
    payload = json.loads(entry_file.read_text())
    payload["authorized_user_info"]["expires_at"] = 1e308
    entry_file.write_text(json.dumps(payload))
    handle = mint_surrogate("github")
    assert handle is not None
    resp = MuseBoundarySession("github").get(
        f"{auth_server.base_url}/user", headers={"Authorization": f"Bearer {handle.token}"}
    )
    assert resp.status_code == 200 and auth_server.refreshes == 1


# ------------------------------------------------------- session mechanics


def test_device_session_expiry_and_bounds(auth_server: _AuthServer) -> None:
    """A never-approved flow expires; announced lifetimes are clamped."""
    provider = DeviceFlowProvider(
        device_url=f"{auth_server.base_url}/login/device/code",
        token_url=f"{auth_server.base_url}/login/oauth/access_token",
    )
    session = DeviceFlowSession("github", provider, "app", "repo")
    # An already-passed deadline makes the expiry branch run on the first loop check.
    session._deadline = time.monotonic()
    session.register()
    session._thread.join(timeout=10.0)
    assert session.result is None
    assert session.error == "the sign-in request expired before it was approved"
    assert ConsentSession.finish("github") == (None, session.error)
    assert _device_auth._bounded("nan", 5.0, 1.0, 60.0) == 5.0
    assert _device_auth._bounded(float("inf"), 5.0, 1.0, 60.0) == 5.0
    assert _device_auth._bounded(0, 5.0, 1.0, 60.0) == 1.0
    assert _device_auth._bounded(10**9, 5.0, 1.0, 60.0) == 60.0
    # A device answer without a verification URI is a refusal.
    auth_server.omit_code = True
    with pytest.raises(RuntimeError, match="device authorization refused \\(HTTP 200\\)"):
        DeviceFlowSession("github", provider, "app", "repo")


def test_token_grant_and_instructions() -> None:
    """TokenGrant maps token bodies to vault payloads; instructions mention the code."""
    grant = TokenGrant.from_response(
        {"access_token": "a", "refresh_token": "r", "expires_in": "oops", "scope": ["x", "y"]}
    )
    assert grant.scope == "x y" and grant.expires_in == 0.0
    info = grant.vault_credential("https://id.twitch.tv/oauth2/token", "cid", refresh_scope="x y")
    assert info["kind"] == "oauth2_refresh_token" and info["token_scope"] == "x y"
    assert 3500 < info["expires_at"] - time.time() <= 3600
    plain = TokenGrant.from_response({"access_token": "a", "expires_in": 100})
    assert plain.vault_credential("https://x/t", "cid") == {"kind": "bearer", "token": "a"}

    session = NextcloudLoginSession.__new__(NextcloudLoginSession)
    ConsentSession.__init__(session, "nextcloud", 120.0, 1.0)
    session.verification_uri = "https://cloud.example/login/v2/flow/abc"
    text = consent_instructions("nextcloud", "Nextcloud", session)
    assert "https://cloud.example/login/v2/flow/abc" in text
    assert "OWN browser" in text and "finish_nextcloud_auth()" in text
    assert "password" in text and "enter the code" not in text
    assert "about 2 minutes" in text
    session.user_code = "WDJB-MJHT"
    assert "enter the code WDJB-MJHT" in consent_instructions("nextcloud", "Nextcloud", session)


# ------------------------------------------------------- prompt contract


@pytest.mark.parametrize(
    ("agent_cls", "service"),
    [
        (GitHubAgent, "github"),
        (TwitchAgent, "twitch"),
        (MSTeamsAgent, "msteams"),
        (NextcloudTalkAgent, "nextcloud"),
    ],
    ids=["github", "twitch", "msteams", "nextcloud"],
)
def test_channel_prompt_pins_connect_hand_off(
    isolated_kiss_home: Path, agent_cls: type[Any], service: str
) -> None:
    """Every Connect-style agent's prompt names real tools and the safe hand-off."""
    import re

    prompt = agent_cls.channel_system_prompt
    for phrase in (
        f"check_{service}_auth()",
        f"finish_{service}_auth()",
        "consent_required",
        "OWN browser",
        "never ask for or type the user's password or 2FA code",
        "Do NOT open the URL or any sign-in page in your built-in browser",
        "Nothing is pasted back",
        "Muse app",
    ):
        assert phrase in prompt, f"{service}: missing {phrase!r}"
    for banned in ("curl", "paste back the", "stuck on login or captcha", "autonomously"):
        assert banned not in prompt, f"{service}: stale wording {banned!r}"
    tools = {t.__name__ for t in agent_cls()._get_auth_tools()}
    named = set(re.findall(r"\b((?:check|authenticate|finish|clear)_[a-z_]+)\(", prompt))
    assert named and named <= tools, f"{service}: prompt names unknown tools {named - tools}"
    assert {f"check_{service}_auth", f"authenticate_{service}", f"finish_{service}_auth"} <= tools


# ---------------------------------------------------- remaining branches


def test_daemon_refresh_edge_cases(
    muse_env: Path, auth_server: _AuthServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tampered expiry strings, odd expires_in and non-rotating providers."""
    monkeypatch.setenv("GITHUB_OAUTH_BASE", auth_server.base_url)
    monkeypatch.setenv("KISS_GITHUB_CLIENT_ID", "kiss-app")
    auth_server.expiring = True
    auth_server.rotate = False
    auth_server.bad_expires_in = True
    agent = GitHubAgent()
    agent._backend._base_url = auth_server.base_url
    tools = auth_tools(agent)
    tools["authenticate_github"]()
    auth_server.approve()
    assert finish_tool(tools["finish_github_auth"])["ok"] is True
    entry_file = muse_auth_dir() / "vault" / "github.json"
    info = json.loads(entry_file.read_text())["authorized_user_info"]
    # An unparseable expires_in from the grant defaults to one hour.
    assert 3500 < info["expires_at"] - time.time() <= 3600
    assert auth_server.refreshes == 0
    # A non-numeric persisted expiry counts as expired → refresh; the
    # provider answers without a new refresh token, so the old one stays.
    payload = json.loads(entry_file.read_text())
    payload["authorized_user_info"]["expires_at"] = "soon"
    entry_file.write_text(json.dumps(payload))
    data, error = agent._backend._api("GET", "/user")
    assert error == "" and data["login"] == "octocat"
    assert auth_server.refreshes == 1
    refreshed = json.loads(entry_file.read_text())["authorized_user_info"]
    assert refreshed["refresh_token"] == info["refresh_token"] == "refresh-1"
    assert refreshed["access_token"] == "access-2"
    assert 3500 < refreshed["expires_at"] - time.time() <= 3600


def test_device_flow_complete_uri_and_non_json_answers(auth_server: _AuthServer) -> None:
    """verification_uri_complete pre-fills the code (still shown); non-JSON = refusal."""
    provider = DeviceFlowProvider(
        device_url=f"{auth_server.base_url}/login/device/code",
        token_url=f"{auth_server.base_url}/login/oauth/access_token",
    )
    auth_server.complete_uri = True
    session = DeviceFlowSession("github", provider, "app", "repo")
    session.cancel()
    assert session.verification_uri.startswith("https://github.com/login/device?user_code=CODE-")
    # RFC 8628 section 3.3.1: the code is still displayed for confirmation.
    assert session.user_code == "CODE-1" and session.code_prefilled is True
    assert "confirm the code shown is CODE-1" in consent_instructions("github", "GitHub", session)
    auth_server.plain_text_device = True
    with pytest.raises(RuntimeError, match=r"device authorization refused \(HTTP 503\)"):
        DeviceFlowSession("github", provider, "app", "repo")


def test_nextcloud_non_json_and_poll_error(nextcloud_server: _NextcloudServer) -> None:
    """A non-JSON login answer is refused; a failing poll ends the session."""
    nextcloud_server.plain_text = True
    with pytest.raises(RuntimeError, match=r"did not offer Nextcloud Login Flow v2 \(HTTP 200\)"):
        NextcloudLoginSession("nextcloud", nextcloud_server.base_url)
    nextcloud_server.plain_text = False
    nextcloud_server.poll_error = True
    session = NextcloudLoginSession("nextcloud", nextcloud_server.base_url)
    session.register()
    session._thread.join(timeout=10.0)
    assert ConsentSession.finish("nextcloud") == (
        None,
        "Nextcloud login poll failed (HTTP 500)",
    )


def _forget_issued_token(auth_server: _AuthServer, service: str) -> None:
    """Wait until *service*'s approved sign-in got its token, then make the server forget it."""
    session = ConsentSession._active[service]
    session._thread.join(timeout=10.0)
    assert not session._thread.is_alive() and session.result, "the approved poll got no token"
    del auth_server.access_tokens[session.result["access_token"]]


def test_failure_paths_after_approval(
    muse_env: Path, auth_server: _AuthServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Refused clients, missing sessions, vault refusals and API rejections."""
    monkeypatch.setenv("TWITCH_OAUTH_BASE", auth_server.base_url)
    monkeypatch.setenv("MSTEAMS_LOGIN_BASE", auth_server.base_url)
    monkeypatch.setenv("KISS_MSTEAMS_CLIENT_ID", "app-1")
    monkeypatch.setenv("GITHUB_OAUTH_BASE", auth_server.base_url)
    monkeypatch.setenv("KISS_GITHUB_CLIENT_ID", "kiss-app")
    twitch = TwitchAgent()
    twitch._backend._helix_base = f"{auth_server.base_url}/helix"
    tw_tools = auth_tools(twitch)
    ms_tools = auth_tools(MSTeamsAgent())
    assert json.loads(tw_tools["authenticate_twitch"]("rejected-client")) == {
        "ok": False,
        "error": "device authorization refused (invalid_client: unknown app)",
    }
    monkeypatch.setenv("KISS_MSTEAMS_CLIENT_ID", "rejected-client")
    assert json.loads(ms_tools["authenticate_msteams"](_MS_TENANT)) == {
        "ok": False,
        "error": "device authorization refused (invalid_client: unknown app)",
    }
    assert "no sign-in in progress" in json.loads(tw_tools["finish_twitch_auth"]())["error"]
    assert "no sign-in in progress" in json.loads(ms_tools["finish_msteams_auth"]())["error"]

    # Twitch: the API rejects the freshly issued token → nothing enrolled.
    tw_tools["authenticate_twitch"]("cid1")
    auth_server.approve()
    _forget_issued_token(auth_server, "twitch")
    rejected = finish_tool(tw_tools["finish_twitch_auth"])
    assert rejected == {"ok": False, "error": "Twitch rejected the new token: HTTP 401"}
    assert not vault_has_credentials("twitch") and twitch._is_authenticated() is False
    assert not tw_config.path.exists()

    # GitHub: a malformed token value fails the probe → no enrollment.
    auth_server.bad_access_token = True
    github = GitHubAgent()
    github._backend._base_url = auth_server.base_url
    gh_tools = auth_tools(github)
    gh_tools["authenticate_github"]()
    auth_server.approve()
    result = finish_tool(gh_tools["finish_github_auth"])
    assert result == {
        "ok": False,
        "error": "GitHub rejected the new token: InvalidHeader while validating the token",
    }
    assert not vault_has_credentials("github") and github._is_authenticated() is False


def test_twitch_legacy_failure_paths(
    isolated_kiss_home: Path,
    auth_server: _AuthServer,
    monkeypatch: pytest.MonkeyPatch,
    refusing_port: int,
) -> None:
    """Legacy mode reports API rejections and unreachable servers."""
    monkeypatch.setenv("TWITCH_OAUTH_BASE", auth_server.base_url)
    agent = TwitchAgent()
    agent._backend._helix_base = f"{auth_server.base_url}/helix"
    tools = auth_tools(agent)
    bad = json.loads(tools["authenticate_twitch"]("cid1", "", "unknown-token"))
    assert bad["ok"] is False and "InvalidAuthenticationToken" in bad["error"]
    agent._backend._helix_base = f"http://127.0.0.1:{refusing_port}/helix"
    down = json.loads(tools["authenticate_twitch"]("cid1", "", "unknown-token"))
    assert down["ok"] is False and "Connection" in down["error"]
    assert not tw_config.path.exists()


# ------------------------------------------------- review-driven regressions


class _ScriptedSession(ConsentSession):
    """A consent session whose polls are scripted by the test."""

    def __init__(self, service: str, steps: list[Any], interval: float = 0.2) -> None:
        super().__init__(service, 60.0, interval)
        self.steps = list(steps)
        self.polls = 0

    def _poll_once(self) -> dict[str, Any] | None:
        self.polls += 1
        step = self.steps.pop(0)
        if isinstance(step, BaseException):
            raise step
        if callable(step):
            return step()  # type: ignore[no-any-return]
        return step  # type: ignore[no-any-return]


def _noted_join(
    thread: threading.Thread, joining: threading.Event, frame_locals: dict[str, Any]
) -> bool:
    """Note a join of *thread* and let it go on: a *matching* of :class:`Pause`."""
    if frame_locals.get("self") is thread:
        joining.set()
    return False


def _register_once_joined(joining: threading.Event, late: _ScriptedSession) -> dict[str, Any]:
    """A scripted poll: once a finish waits on this session, let *late* replace it, approve."""
    if not joining.wait(10.0):
        raise RuntimeError("no finish waited on the first session")
    late.register()
    return {"access_token": "stale"}


def test_session_registry_is_race_safe_and_backs_off_on_timeouts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A newer session survives a stale finish; timeouts slow the poll down."""
    # Compare-and-pop: the stale session A completes while finish() waits
    # on it, but session B took A's place meanwhile → A is not handed out.
    # A approves only once finish() is joining A's thread, so finish()
    # really picked A before B replaced it.
    late = _ScriptedSession("scripted", [None] * 200)
    joining = threading.Event()
    first = _ScriptedSession(
        "scripted", [functools.partial(_register_once_joined, joining, late)], 0.05
    )
    try:
        with Pause(
            threading.Thread.join.__code__, functools.partial(_noted_join, first._thread, joining)
        ):
            first.register()
            assert ConsentSession.finish("scripted", wait_seconds=10.0) == (None, "pending")
        assert first.result == {"access_token": "stale"} and not first._thread.is_alive()
        assert ConsentSession._active["scripted"] is late
    finally:
        first.cancel()
        ConsentSession.cancel_active("scripted")
        _join_started(first._thread, late._thread)
    assert not late._thread.is_alive() and "scripted" not in ConsentSession._active

    # RFC 8628 section 3.5: a connection timeout is not terminal; the
    # interval grows by one step (capped) and polling continues.
    monkeypatch.setattr(_device_auth, "_SLOW_DOWN_STEP", 0.05)
    flaky = _ScriptedSession(
        "flaky",
        [requests.ConnectionError("boom"), requests.Timeout("slow"), {"access_token": "t"}],
        0.1,
    )
    flaky.register()
    flaky._thread.join(timeout=30.0)
    assert flaky.result == {"access_token": "t"} and flaky.polls == 3
    assert flaky._interval == pytest.approx(0.2)
    assert flaky.result_at > 0
    got, status = ConsentSession.finish("flaky")
    assert got is flaky and status == "ok"

    # Any other exception ends the session with its message.
    broken = _ScriptedSession("broken", [RuntimeError("sign-in refused (access_denied)")])
    broken.register()
    broken._thread.join(timeout=10.0)
    assert ConsentSession.finish("broken") == (None, "sign-in refused (access_denied)")


def test_token_lifetime_counts_from_acquisition_and_origins_ignore_default_ports() -> None:
    """A late finish must not extend the access token; default ports compare equal."""
    session = _ScriptedSession(
        "late", [{"access_token": "a", "refresh_token": "r", "expires_in": 100}], 0.1
    )
    session.register()
    session._thread.join(timeout=10.0)
    got, status = ConsentSession.finish("late")
    assert got is session and status == "ok"
    # The token arrived well before this finish: the lifetime counts from then.
    session.result_at -= 50.0
    grant = TokenGrant.from_session(session)  # type: ignore[arg-type]
    assert grant.acquired_at == session.result_at
    info = grant.vault_credential("https://id.example/token", "cid")
    # Exact: a relative approx of an epoch time tolerates about half an hour.
    assert info["expires_at"] == session.result_at + 100

    origin = _device_auth._origin
    assert origin("https://cloud.example.com") == origin("https://cloud.example.com:443/x")
    assert origin("http://cloud.example.com") == origin("HTTP://Cloud.Example.com:80")
    assert origin("https://cloud.example.com") != origin("https://cloud.example.com:8443")
    assert origin("https://cloud.example.com") != origin("http://cloud.example.com")


def test_github_sign_in_never_disturbs_the_working_credential(
    muse_env: Path, auth_server: _AuthServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Starting, failing or superseding a sign-in leaves the current token intact."""
    monkeypatch.setenv("GITHUB_OAUTH_BASE", auth_server.base_url)
    monkeypatch.setenv("KISS_GITHUB_CLIENT_ID", "kiss-app")
    agent = GitHubAgent()
    agent._backend._base_url = auth_server.base_url
    tools = auth_tools(agent)
    tools["authenticate_github"](read_only=True)
    auth_server.approve()
    assert finish_tool(tools["finish_github_auth"])["ok"] is True
    assert json.loads(tools["check_github_auth"]()) == {"ok": True, "read_only": True}
    working = {"kind": "bearer", "token": "access-1"}

    # Starting a sign-in changes nothing.
    started = json.loads(tools["authenticate_github"]())
    assert started["status"] == "consent_required"
    assert json.loads(gh_config.path.read_text()) == {"read_only": "true"}
    assert _vault_entry("github")["authorized_user_info"] == working
    data, error = agent._backend._api("GET", "/user")
    assert error == "" and data["login"] == "octocat"

    # The API rejects the new token → the old one stays enrolled and usable.
    auth_server.approve()
    _forget_issued_token(auth_server, "github")
    rejected = finish_tool(tools["finish_github_auth"])
    assert rejected == {"ok": False, "error": "GitHub rejected the new token: HTTP 401"}
    assert _vault_entry("github")["authorized_user_info"] == working
    assert json.loads(tools["check_github_auth"]()) == {"ok": True, "read_only": True}

    # A newer sign-in supersedes a pending one, and a successful sign-in
    # applies the options chosen when it was started.
    assert json.loads(tools["authenticate_github"]())["status"] == "consent_required"
    pending = ConsentSession._active["github"]
    started = json.loads(tools["authenticate_github"](read_only=False))
    assert started["status"] == "consent_required"
    assert pending._cancelled is True and ConsentSession._active["github"] is not pending
    auth_server.approve(auth_server.pending_codes()[-1])
    done = finish_tool(tools["finish_github_auth"])
    assert done["ok"] is True and done["read_only"] is False
    assert json.loads(gh_config.path.read_text()) == {"read_only": "false"}
    assert _vault_entry("github")["authorized_user_info"]["kind"] == "bearer"
    assert _vault_entry("github")["authorized_user_info"] != working

    # GitHub accepts the new token but the vault refuses to store it →
    # the mode chosen for it is not written either.
    working = _vault_entry("github")["authorized_user_info"]
    auth_server.expiring = auth_server.bad_refresh_token = True
    tools["authenticate_github"](read_only=True)
    auth_server.approve(auth_server.pending_codes()[-1])
    refused = finish_tool(tools["finish_github_auth"])
    assert refused["ok"] is False and "invalid refresh_token value" in refused["error"]
    assert json.loads(gh_config.path.read_text()) == {"read_only": "false"}
    assert _vault_entry("github")["authorized_user_info"] == working
    fresh = auth_tools(GitHubAgent())
    assert json.loads(fresh["check_github_auth"]()) == {"ok": True, "read_only": False}


def test_device_polling_ignores_ambient_proxy_settings(
    muse_env: Path,
    auth_server: _AuthServer,
    monkeypatch: pytest.MonkeyPatch,
    refusing_port: int,
) -> None:
    """A proxy in the environment never sees the device code or the token."""
    monkeypatch.setenv("GITHUB_OAUTH_BASE", auth_server.base_url)
    monkeypatch.setenv("KISS_GITHUB_CLIENT_ID", "kiss-app")
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY"):
        monkeypatch.setenv(name, f"http://127.0.0.1:{refusing_port}")
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    agent = GitHubAgent()
    agent._backend._base_url = auth_server.base_url
    tools = auth_tools(agent)
    assert json.loads(tools["authenticate_github"]())["status"] == ("consent_required")
    auth_server.approve()
    done = finish_tool(tools["finish_github_auth"])
    assert done["ok"] is True and done["login"] == "octocat"


def test_msteams_graph_permission_verdicts_and_superseding(
    muse_env: Path, auth_server: _AuthServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A 401 from Graph rejects the token; 403 proves it; a new sign-in supersedes."""
    monkeypatch.setenv("MSTEAMS_LOGIN_BASE", auth_server.base_url)
    monkeypatch.setenv("KISS_MSTEAMS_CLIENT_ID", "app-1")
    auth_server.expiring = True
    auth_server.graph_status = 401
    agent = MSTeamsAgent()
    agent._backend._graph_base = f"{auth_server.base_url}/v1.0"
    tools = auth_tools(agent)
    assert json.loads(tools["authenticate_msteams"](_MS_TENANT))["status"] == ("consent_required")
    auth_server.approve()
    result = finish_tool(tools["finish_msteams_auth"])
    assert result == {
        "ok": False,
        "error": "Microsoft Graph rejected the acquired token (HTTP 401)",
    }
    assert not vault_has_credentials("msteams") and not ms_config.path.exists()
    assert agent._is_authenticated() is False
    # A 403 (token fine, permission missing) counts as proof of the exchange.
    auth_server.graph_status = 403
    assert json.loads(tools["authenticate_msteams"](_MS_TENANT))["status"] == ("consent_required")
    auth_server.approve()
    assert finish_tool(tools["finish_msteams_auth"])["ok"] is True
    assert vault_has_credentials("msteams")
    # A newer sign-in supersedes a pending one.
    assert json.loads(tools["authenticate_msteams"](_MS_TENANT))["status"] == ("consent_required")
    pending = ConsentSession._active["msteams"]
    tools["authenticate_msteams"](_MS_TENANT)
    assert pending._cancelled is True and ConsentSession._active["msteams"] is not pending


def test_twitch_token_supersedes_pending_sign_in(
    muse_env: Path, auth_server: _AuthServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A hand-supplied Twitch token cancels the pending device-code session."""
    monkeypatch.setenv("TWITCH_OAUTH_BASE", auth_server.base_url)
    agent = TwitchAgent()
    agent._backend._helix_base = f"{auth_server.base_url}/helix"
    tools = auth_tools(agent)
    assert json.loads(tools["authenticate_twitch"]("cid1"))["status"] == "consent_required"
    pending = ConsentSession._active["twitch"]
    auth_server.access_tokens["direct"] = "clips:edit"
    # A hand-supplied token is probed before it is stored.
    bad = json.loads(tools["authenticate_twitch"]("cid1", access_token="unknown"))
    assert bad == {"ok": False, "error": "Twitch rejected the token: HTTP 401"}
    assert not vault_has_credentials("twitch")
    direct = json.loads(tools["authenticate_twitch"]("cid1", access_token="direct"))
    assert direct == {
        "ok": True,
        "message": "Twitch credentials saved (Muse-auth).",
        "login": "kisscaster",
    }
    assert pending._cancelled is True and "twitch" not in ConsentSession._active
    assert _vault_entry("twitch")["authorized_user_info"] == {"kind": "bearer", "token": "direct"}

    # A rejected browser sign-in leaves the working token untouched.
    assert json.loads(tools["authenticate_twitch"]("cid1"))["status"] == "consent_required"
    auth_server.approve(auth_server.pending_codes()[-1])  # the cancelled flow's code lingers
    _forget_issued_token(auth_server, "twitch")
    rejected = finish_tool(tools["finish_twitch_auth"])
    assert rejected == {"ok": False, "error": "Twitch rejected the new token: HTTP 401"}
    assert _vault_entry("twitch")["authorized_user_info"] == {"kind": "bearer", "token": "direct"}
    auth_server.access_tokens["direct"] = "clips:edit"
    assert json.loads(tools["check_twitch_auth"]()) == {"ok": True, "login": "kisscaster"}


def test_nextcloud_uses_the_server_url_the_login_flow_reports(
    muse_env: Path, nextcloud_server: _NextcloudServer
) -> None:
    """The credential is bound to the canonical server URL from the poll answer."""
    nextcloud_server.reported_server = f"{nextcloud_server.base_url}/cloud/"
    agent = NextcloudTalkAgent()
    tools = auth_tools(agent)
    assert json.loads(tools["authenticate_nextcloud"](nextcloud_server.base_url))["status"] == (
        "consent_required"
    )
    nextcloud_server.grant()
    assert finish_tool(tools["finish_nextcloud_auth"])["ok"] is True
    assert json.loads(nc_config.path.read_text())["url"] == f"{nextcloud_server.base_url}/cloud"
    assert agent._backend._url == f"{nextcloud_server.base_url}/cloud"
    assert json.loads(tools["check_nextcloud_auth"]()) == {"ok": True, "room_count": 1}
    room_reads = [r["path"] for r in nextcloud_server.requests if r["path"].endswith("/room")]
    assert room_reads and all(p.startswith("/cloud/ocs/") for p in room_reads)
    # An unusable reported server falls back to the URL the user gave.
    session = NextcloudLoginSession.__new__(NextcloudLoginSession)
    ConsentSession.__init__(session, "nextcloud", 120.0, 1.0)
    session.base_url = "https://cloud.example.com"
    for bad in ("", "ftp://cloud.example.com", "not a url", "https:///x"):
        session.result = {"server": bad}
        assert session.server_url() == "https://cloud.example.com"
    session.result = {"server": "https://Cloud.example.com/nextcloud/"}
    assert session.server_url() == "https://Cloud.example.com/nextcloud"


# ------------------------------------------------------------------- Matrix


def _matrix_client(homeserver: str, access_token: str) -> AsyncClient:
    """A real nio client for *homeserver* carrying *access_token*."""
    client = AsyncClient(homeserver)
    client.access_token = access_token
    return client


def test_matrix_oauth_device_flow_registers_client_and_refreshes(
    isolated_kiss_home: Path, auth_server: _AuthServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Matrix: discovery → dynamic registration → device grant → self-refresh → revoke."""
    auth_server.expiring = True
    auth_server.expires_in = 300
    agent = MatrixAgent()
    tools = auth_tools(agent)
    unauth = tools["check_matrix_auth"]()
    assert "finish_matrix_auth" in unauth
    assert "opens a sign-in page where the access is approved" in unauth
    assert tools["authenticate_matrix"]("  ") == "homeserver_url cannot be empty."
    assert json.loads(tools["authenticate_matrix"]("not a url"))["ok"] is False

    started = json.loads(tools["authenticate_matrix"](auth_server.base_url + "/"))
    assert started["status"] == "consent_required"
    assert started["verification_uri"] == "https://account.example/link"
    assert started["user_code"] == "CODE-1"
    # Public client registered with the spec's metadata; no config yet.
    assert len(auth_server.matrix_registrations) == 1
    registration = auth_server.matrix_registrations[0]
    assert registration["token_endpoint_auth_method"] == "none"
    assert registration["grant_types"] == [_device_auth.DEVICE_CODE_GRANT, "refresh_token"]
    assert registration["client_uri"] == "https://kisssorcar.github.io/"
    assert "redirect_uris" not in registration
    device = next(r for r in auth_server.requests if r["path"] == "/mas/oauth2/device")
    assert device["form"]["client_id"] == "mas-client-1"
    scope_tokens = device["form"]["scope"].split()
    assert scope_tokens[0] == "urn:matrix:client:api:*"
    assert scope_tokens[1].startswith("urn:matrix:client:device:")
    device_id = scope_tokens[1].rsplit(":", 1)[1]
    assert len(device_id) == 10 and device_id.isalnum()
    assert not mx_config.path.exists()

    monkeypatch.setattr(_device_auth, "_FINISH_WAIT_S", 0.2)
    assert json.loads(tools["finish_matrix_auth"]())["status"] == "pending"
    auth_server.approve()
    done = finish_tool(tools["finish_matrix_auth"])
    assert done["ok"] is True and done["user_id"] == "@alice:example.org"
    assert done["device_id"] == device_id
    assert "warning" not in done
    client = agent._backend._client
    assert isinstance(client, AsyncClient) and client.homeserver == auth_server.base_url
    assert client.access_token == "access-1" and client.user_id == "@alice:example.org"
    assert client.device_id == device_id
    cfg = json.loads(mx_config.path.read_text())
    assert cfg["access_token"] == "access-1" and cfg["refresh_token"] == "refresh-1"
    assert cfg["oauth_client_id"] == "mas-client-1"
    assert cfg["token_url"] == f"{auth_server.base_url}/mas/oauth2/token"
    assert cfg["revocation_url"] == f"{auth_server.base_url}/mas/oauth2/revoke"
    assert "oauth_issuer" not in cfg
    assert cfg["device_id"] == device_id and cfg["user_id"] == "@alice:example.org"
    assert 200 < float(cfg["expires_at"]) - time.time() <= 300

    # The backend renews the short-lived token by itself before it expires.
    backend = MatrixChannelBackend()
    try:
        # The client of the stored sign-in, as connect() makes it: a renewed token goes
        # only to a client that names the homeserver, user and device of the sign-in.
        backend._client = _client_from_config(cfg)
        backend.refresh_if_needed()
        assert backend._client.access_token == "access-1" and auth_server.refreshes == 0
        cfg["expires_at"] = str(time.time() + 30)  # inside the skew
        mx_config.save(cfg)

        async def _noop() -> str:
            return "ran"

        assert backend._run(_noop()) == "ran"
        assert auth_server.refreshes == 1
        refresh = next(
            r for r in auth_server.requests if r["form"].get("grant_type") == "refresh_token"
        )
        assert refresh["form"] == {
            "grant_type": "refresh_token",
            "refresh_token": "refresh-1",
            "client_id": "mas-client-1",
        }
        assert backend._client.access_token == "access-2"
        renewed = json.loads(mx_config.path.read_text())
        assert renewed["access_token"] == "access-2" and renewed["refresh_token"] == "refresh-2"
        assert float(renewed["expires_at"]) > time.time() + 200
    finally:
        backend.disconnect()  # stops the loop thread _run started

    # Matrix spec: every authorisation flow registers the client anew.
    assert json.loads(tools["authenticate_matrix"](auth_server.base_url))["status"] == (
        "consent_required"
    )
    assert len(auth_server.matrix_registrations) == 2
    ConsentSession.cancel_active("matrix")

    # Clearing revokes the session on the authorization server.
    assert tools["clear_matrix_auth"]() == "Matrix authentication cleared; the session was revoked."
    assert auth_server.revoked == ["access-2"]
    assert not mx_config.path.exists()


def test_matrix_refresh_failures_follow_the_spec(
    isolated_kiss_home: Path, auth_server: _AuthServer, refusing_port: int
) -> None:
    """5xx/network → keep the old token and retry later; 4xx → logged out."""
    mx_config.save(
        {
            "homeserver_url": auth_server.base_url,
            "access_token": "old",
            "refresh_token": "refresh-x",
            "expires_at": "0",
            "token_url": f"{auth_server.base_url}/mas/oauth2/token",
            "oauth_client_id": "mas-client-9",
        }
    )
    backend = MatrixChannelBackend()
    backend2 = MatrixChannelBackend()
    try:
        backend._client = _matrix_client(auth_server.base_url, "old")
        # The emulator refuses unknown refresh tokens with 400 invalid_grant.
        auth_server.refresh_error = "server_error"
        auth_server.refresh_status = 503

        async def _noop() -> str:
            return "ran"

        assert backend._run(_noop()) == "ran"  # 5xx: session kept
        assert backend._client.access_token == "old"
        backend2._client = _matrix_client(f"http://127.0.0.1:{refusing_port}", "old")
        cfg = mx_config.load() or {}
        cfg["token_url"] = f"http://127.0.0.1:{refusing_port}/token"
        mx_config.save(cfg)
        assert backend2._run(_noop()) == "ran"  # unreachable: session kept
        cfg["token_url"] = f"{auth_server.base_url}/mas/oauth2/token"
        mx_config.save(cfg)
        # A 4xx without a JSON body is still a logout, not a transient failure.
        auth_server.refresh_error = "plain"
        auth_server.refresh_status = 400
        with pytest.raises(RuntimeError, match=r"logged out \(HTTP 400\)"):
            backend._run(_noop())
        auth_server.refresh_error = ""
        with pytest.raises(RuntimeError, match=r"logged out \(invalid_grant\)"):
            backend._run(_noop())
        # A legacy (hand-supplied) token never refreshes.
        mx_config.save({"homeserver_url": auth_server.base_url, "access_token": "legacy"})
        assert backend._run(_noop()) == "ran"
        assert auth_server.refreshes == 3
    finally:
        backend.disconnect()  # stops the loop threads _run started
        backend2.disconnect()


def test_matrix_refresh_never_resurrects_a_cleared_or_replaced_session(
    isolated_kiss_home: Path, auth_server: _AuthServer
) -> None:
    """A clear (or direct re-auth) that lands mid-refresh wins; minted tokens are revoked."""
    auth_server.expiring = True
    auth_server.refresh_tokens["refresh-old"] = "urn:matrix:client:api:*"
    auth_server.refresh_hook = lambda: mx_config.clear()
    mx_config.save(
        {
            "homeserver_url": auth_server.base_url,
            "access_token": "old",
            "refresh_token": "refresh-old",
            "expires_at": "0",
            "token_url": f"{auth_server.base_url}/mas/oauth2/token",
            "oauth_client_id": "mas-client-9",
            "revocation_url": f"{auth_server.base_url}/mas/oauth2/revoke",
        }
    )
    backend = MatrixChannelBackend()
    backend._client = _matrix_client(auth_server.base_url, "old")
    backend.refresh_if_needed()
    assert not mx_config.path.exists()
    assert backend._client.access_token == "old"
    assert auth_server.revoked == ["access-1"]
    # Replaced by a direct re-authentication mid-refresh: the new config stays.
    auth_server.refresh_tokens["refresh-old2"] = "urn:matrix:client:api:*"
    replacement = {"homeserver_url": auth_server.base_url, "access_token": "hand-supplied"}
    auth_server.refresh_hook = lambda: mx_config.save(replacement)
    mx_config.save(
        {
            "homeserver_url": auth_server.base_url,
            "access_token": "old2",
            "refresh_token": "refresh-old2",
            "expires_at": "0",
            "token_url": f"{auth_server.base_url}/mas/oauth2/token",
            "oauth_client_id": "mas-client-9",
        }
    )
    backend.refresh_if_needed()
    assert mx_config.load() == replacement
    assert auth_server.revoked == ["access-1"]  # no revocation URL configured this time


def _hold_grant(
    answering: threading.Event, held: threading.Event, expired: threading.Event
) -> None:
    """Say that a refresh grant is being answered; hold the answer until *held* is set.

    *expired* is set when the hold ended on its own after 60 seconds.
    """
    answering.set()
    if not held.wait(60.0):
        expired.set()


# A backend of the account in another process (argv: the ready and trying files). It
# makes its client, says so, waits for a line on stdin, renews the token and prints the
# one its client holds then; it says when it tries for the renewal gate.
_RENEW_IN_ANOTHER_PROCESS = """
import functools, inspect, sys
from pathlib import Path
from kiss.agents.third_party_agents.matrix import matrix_sea
from kiss.core.file_lock import exclusive_file_lock
from kiss.tests.server.pause import Pause

def note_gate(trying, frame_locals):
    if Path(frame_locals["lock_path"]).name.startswith("matrix-renewal-"):
        trying.touch()
    return False

ready, trying = (Path(arg) for arg in sys.argv[1:3])
backend = matrix_sea.MatrixChannelBackend()
backend._client = matrix_sea._client_from_config(matrix_sea._config.load())
ready.touch()
sys.stdin.readline()
with Pause(inspect.unwrap(exclusive_file_lock).__code__, functools.partial(note_gate, trying)):
    backend.refresh_if_needed()
print(backend._client.access_token)
"""


def _exists_or_exited(path: Path, process: subprocess.Popen[str]) -> bool:
    """Tell whether *path* exists or *process* has exited (a :func:`wait_until` predicate)."""
    return path.exists() or process.poll() is not None


def _reap(process: subprocess.Popen[str]) -> None:
    """Kill *process* if it still runs, wait for it (bounded) and close its pipes."""
    if process.poll() is None:
        process.kill()
    process.wait(10.0)
    for stream in (process.stdin, process.stdout):
        if stream is not None:
            stream.close()


def test_matrix_refresh_is_shared_by_the_backends_of_an_account(
    isolated_kiss_home: Path, auth_server: _AuthServer, tmp_path: Path
) -> None:
    """A token one backend renewed reaches the others; a deleted account does not come back."""
    auth_server.expiring = True
    auth_server.refresh_tokens["refresh-old"] = "urn:matrix:client:api:*"
    mx_config.save(
        {
            "homeserver_url": auth_server.base_url,
            "access_token": "old",
            "refresh_token": "refresh-old",
            "expires_at": "0",
            "token_url": f"{auth_server.base_url}/mas/oauth2/token",
            "oauth_client_id": "mas-client-9",
        }
    )
    first, third = (MatrixChannelBackend() for _ in range(2))
    for backend in (first, third):
        backend._client = _matrix_client(auth_server.base_url, "old")
    # Two backends want the token renewed at once, the second one in another process (a
    # gateway beside an agent): it waits for the grant of the first and uses its answer.
    # Both redeemed the refresh token: the server granted one of them, and the other took
    # the refusal for a logout while the first had not stored its answer yet.
    answering, held, expired = threading.Event(), threading.Event(), threading.Event()
    auth_server.refresh_hook = functools.partial(_hold_grant, answering, held, expired)
    renewal = threading.Thread(target=first.refresh_if_needed, daemon=True)
    ready, trying = tmp_path / "ready", tmp_path / "trying"
    other = subprocess.Popen(
        [sys.executable, "-c", _RENEW_IN_ANOTHER_PROCESS, str(ready), str(trying)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        env=source_pinned_env(),  # this checkout's matrix_sea, not an installed one
    )
    try:
        wait_until(functools.partial(_exists_or_exited, ready, other), timeout=60.0)
        assert ready.exists(), "the other process exited before its client was made"
        renewal.start()
        assert answering.wait(10.0)
        assert other.stdin is not None
        other.stdin.write("go\n")
        other.stdin.flush()
        wait_until(functools.partial(_exists_or_exited, trying, other), timeout=30.0)
        assert trying.exists(), "the other process never tried for the renewal gate"
        with pytest.raises(subprocess.TimeoutExpired):
            other.wait(0.5)  # it waits at the gate for the grant in flight
        assert auth_server.refreshes == 1
        held.set()
        renewal.join(10.0)
        output, _ = other.communicate(timeout=30.0)
        assert not renewal.is_alive() and other.returncode == 0
        assert first._client.access_token == output.strip() == "access-1"
    finally:
        held.set()
        _reap(other)
        _join_started(renewal)
    assert not expired.is_set(), "the grant was answered before the other process waited"
    # A backend that finds the stored token still valid uses it: the one it holds was
    # replaced by the renewal.
    third.refresh_if_needed()
    assert third._client.access_token == "access-1"
    assert auth_server.refreshes == 1
    # A client of another account (a new sign-in replaced the stored one) is left alone.
    third._client.user_id = "@ann:example.org"
    stored = mx_config.load() or {}
    mx_config.save({**stored, "access_token": "other", "user_id": "@other:example.org"})
    third.refresh_if_needed()
    assert third._client.access_token == "access-1"
    # So is one that names no user or device (it was made from a hand-written config)
    # when the sign-in names them, and one of another homeserver.
    for homeserver, sign_in in (
        (auth_server.base_url, {"user_id": "@other:example.org", "device_id": "DEVICE2"}),
        ("https://elsewhere.example", {}),
    ):
        unnamed = MatrixChannelBackend()
        unnamed._client = _matrix_client(homeserver, "hand-supplied")
        mx_config.save({**stored, "access_token": "other", **sign_in})
        unnamed.refresh_if_needed()
        assert unnamed._client.access_token == "hand-supplied"
    # The account is deleted, its folder with it, while a grant is in flight.
    mx_config.save({**stored, "expires_at": "0"})
    auth_server.refresh_hook = functools.partial(shutil.rmtree, mx_config.path.parent)
    first.refresh_if_needed()
    assert not mx_config.path.parent.exists()


def test_matrix_without_oauth_api_and_failure_paths(
    isolated_kiss_home: Path, auth_server: _AuthServer, refusing_port: int
) -> None:
    """No OAuth API → explanatory error; refusals and rejected tokens enroll nothing."""
    agent = MatrixAgent()
    tools = auth_tools(agent)
    auth_server.matrix_oauth = False
    result = json.loads(tools["authenticate_matrix"](auth_server.base_url))
    assert result["ok"] is False and "does not offer the Matrix OAuth 2.0 API" in result["error"]
    assert "access_token=..." in result["error"]
    down = json.loads(tools["authenticate_matrix"](f"http://127.0.0.1:{refusing_port}"))
    assert down["ok"] is False and "ConnectionError" in down["error"]
    auth_server.matrix_oauth = True
    assert "no sign-in in progress" in json.loads(tools["finish_matrix_auth"]())["error"]

    # The homeserver rejects the freshly issued token → nothing stored.
    assert json.loads(tools["authenticate_matrix"](auth_server.base_url))["status"] == (
        "consent_required"
    )
    auth_server.approve()
    _forget_issued_token(auth_server, "matrix")
    rejected = finish_tool(tools["finish_matrix_auth"])
    assert rejected == {
        "ok": False,
        "error": "the homeserver rejected the new token: M_UNKNOWN_TOKEN",
    }
    assert not mx_config.path.exists()

    # Denied consent.
    assert json.loads(tools["authenticate_matrix"](auth_server.base_url))["status"] == (
        "consent_required"
    )
    auth_server.deny()
    assert finish_tool(tools["finish_matrix_auth"]) == {
        "ok": False,
        "error": "Matrix sign-in failed: sign-in refused (access_denied)",
    }

    # An insecure (http) revocation endpoint never receives a token.
    auth_server.matrix_insecure_revocation = True
    auth_server.expiring = True
    assert json.loads(tools["authenticate_matrix"](auth_server.base_url))["status"] == (
        "consent_required"
    )
    auth_server.approve()
    assert finish_tool(tools["finish_matrix_auth"])["ok"] is True
    assert json.loads(mx_config.path.read_text())["revocation_url"] == ""
    assert tools["clear_matrix_auth"]() == "Matrix authentication cleared."
    assert auth_server.revoked == []
    auth_server.matrix_insecure_revocation = False

    # A hand-supplied token supersedes a pending sign-in (legacy path).
    assert json.loads(tools["authenticate_matrix"](auth_server.base_url))["status"] == (
        "consent_required"
    )
    pending = ConsentSession._active["matrix"]
    legacy = json.loads(tools["authenticate_matrix"](auth_server.base_url, "tok"))
    assert legacy == {
        "ok": True,
        "message": "Matrix credentials saved.",
        "homeserver": auth_server.base_url,
    }
    assert json.loads(mx_config.path.read_text())["access_token"] == "tok"
    assert agent._backend._client.access_token == "tok"
    assert pending._cancelled is True and "matrix" not in ConsentSession._active
    assert tools["clear_matrix_auth"]() == "Matrix authentication cleared."


# ------------------------------------------------------------------- Signal


@pytest.fixture()
def fake_signal_cli(tmp_path: Path) -> Iterator[Path]:
    """Install the scripted signal-cli stand-in and yield its path."""
    binary = tmp_path / "signal-cli"
    install_cli_script(binary, FAKE_SIGNAL_LINK_CLI)
    yield binary
    (tmp_path / "fail").touch()  # ends a stand-in that a failed test left waiting for the phone


def _link_files() -> list[str]:
    """Return the names of the files of link attempts in the Signal account's folder."""
    return sorted(path.name for path in sg_config.account_path().glob("link-qr-*"))


def _no_link_files() -> bool:
    """Whether every link attempt has removed its files (a cancelled one does as it ends)."""
    return not _link_files()


def test_signal_link_flow_renders_qr_and_records_linked_account(
    isolated_kiss_home: Path, fake_signal_cli: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Signal: ``signal-cli link`` → QR → phone scans → account recorded."""
    agent = SignalAgent()
    tools = auth_tools(agent)
    unauth = tools["check_signal_auth"]()
    assert "finish_signal_auth" in unauth and "Linked devices" in unauth
    assert "verify CODE" not in unauth and "register &&" not in unauth
    assert tools["authenticate_signal"]("  ") == "phone_number cannot be empty."

    started = json.loads(tools["authenticate_signal"](signal_cli_path=str(fake_signal_cli)))
    assert started["status"] == "consent_required"
    uri = "sgnl://linkdevice?uuid=abc-123&pub_key=BQ%2Fkey"
    assert started["verification_uri"] == uri
    assert (fake_signal_cli.parent / "device-name").read_text().strip() == PRODUCT_NAME
    # The QR is rendered as half-block text and as an SVG page (0600).
    qr_text = started["qr_text"]
    assert len(qr_text.splitlines()) >= 10 and set(qr_text) <= set(" \u2580\u2584\u2588\n")
    assert qr_text in started["instructions"]
    page = Path(started["qr_page"])
    assert page.parent == sg_config.account_path() and page.name in _link_files()
    # NTFS has no POSIX mode bits: chmod(0o600) is a no-op there.
    assert IS_WINDOWS or (page.stat().st_mode & 0o777) == 0o600
    html = page.read_text()
    assert "<svg" in html and "uuid=abc-123&amp;pub_key=BQ%2Fkey" in html
    assert "Linked devices" in started["instructions"]
    assert "PIN" in started["instructions"] and "verification code" in started["instructions"]
    # The QR decodes back to the URI (module matrix round trip).
    from kiss.agents.third_party_agents.signal.signal_sea import _qr_rows, _qr_text

    assert _qr_text(_qr_rows(uri)) == qr_text
    assert not sg_config.path.exists()

    monkeypatch.setattr(_device_auth, "_FINISH_WAIT_S", 0.2)
    pending = json.loads(tools["finish_signal_auth"]())
    assert pending["status"] == "pending" and "scan" in pending["error"]
    (fake_signal_cli.parent / "scanned").touch()
    done = finish_tool(tools["finish_signal_auth"], attempts=60)
    assert done == {"ok": True, "message": "Signal linked.", "phone_number": "+15550001111"}
    assert json.loads(sg_config.path.read_text()) == {
        "phone_number": "+15550001111",
        "signal_cli_path": str(fake_signal_cli),
    }
    assert agent._backend._phone_number == "+15550001111"
    assert agent._is_authenticated() is True
    assert tools["clear_signal_auth"]() == "Signal configuration cleared."
    assert not sg_config.path.exists()


def test_signal_link_failure_paths(isolated_kiss_home: Path, fake_signal_cli: Path) -> None:
    """Missing binary, no URI, link failure, silent success, cancel, and superseding."""
    agent = SignalAgent()
    tools = auth_tools(agent)
    state = fake_signal_cli.parent
    missing = json.loads(tools["authenticate_signal"](signal_cli_path=str(state / "nope")))
    assert missing["ok"] is False and "could not start" in missing["error"]
    (state / "no-uri").touch()
    no_uri = json.loads(tools["authenticate_signal"](signal_cli_path=str(fake_signal_cli)))
    assert no_uri == {"ok": False, "error": "signal-cli link failed: Failed to link"}
    (state / "no-uri").unlink()
    assert "no sign-in in progress" in json.loads(tools["finish_signal_auth"]())["error"]

    # The phone never scans and signal-cli gives up.
    assert (
        json.loads(tools["authenticate_signal"](signal_cli_path=str(fake_signal_cli)))["status"]
        == "consent_required"
    )
    (state / "fail").touch()
    failed = finish_tool(tools["finish_signal_auth"], attempts=60)
    assert failed == {
        "ok": False,
        "error": "Signal linking failed: linking failed: Link request timed out",
    }
    (state / "fail").unlink()

    # Older signal-cli prints no "Associated with" line → listAccounts.
    (state / "silent").touch()
    assert (
        json.loads(tools["authenticate_signal"](signal_cli_path=str(fake_signal_cli)))["status"]
        == "consent_required"
    )
    (state / "scanned").touch()
    done = finish_tool(tools["finish_signal_auth"], attempts=60)
    assert done["ok"] is True and done["phone_number"] == "+15550009999"
    (state / "scanned").unlink()
    (state / "silent").unlink()

    # Cancelling ends the signal-cli process; a recorded number supersedes
    # a pending link.
    assert (
        json.loads(tools["authenticate_signal"](signal_cli_path=str(fake_signal_cli)))["status"]
        == "consent_required"
    )
    session = ConsentSession._active["signal"]
    assert isinstance(session, SignalLinkSession)
    assert session._process.poll() is None
    direct = json.loads(tools["authenticate_signal"]("+15550002222", str(fake_signal_cli)))
    assert direct["ok"] is True and "signal" not in ConsentSession._active
    session._thread.join(timeout=10)
    assert not session._thread.is_alive()
    # Reaped (no zombie: returncode collected) and the QR page removed.
    assert session._process.returncode is not None
    assert not Path(session.page).exists()
    assert json.loads(sg_config.path.read_text())["phone_number"] == "+15550002222"

    # A chatty signal-cli (2 MiB on stderr) cannot stall the linking.
    (state / "noisy").touch()
    started = json.loads(tools["authenticate_signal"](signal_cli_path=str(fake_signal_cli)))
    assert started["status"] == "consent_required"
    (state / "scanned").touch()
    done = finish_tool(tools["finish_signal_auth"], attempts=100)
    assert done["ok"] is True and done["phone_number"] == "+15550001111"
    (state / "scanned").unlink()
    (state / "noisy").unlink()

    # The provisioning URI expires: the session reports it and reaps signal-cli.
    expiring = json.loads(tools["authenticate_signal"](signal_cli_path=str(fake_signal_cli)))
    assert expiring["status"] == "consent_required"
    session = ConsentSession._active["signal"]
    assert isinstance(session, SignalLinkSession)
    session._deadline = time.monotonic()
    session._thread.join(timeout=15)
    assert not session._thread.is_alive()
    assert session._process.returncode is not None and not Path(session.page).exists()
    assert finish_tool(tools["finish_signal_auth"]) == {
        "ok": False,
        "error": "Signal linking failed: the sign-in request expired before it was approved",
    }


def test_signal_link_ends_what_its_launcher_left_running(
    isolated_kiss_home: Path, fake_signal_cli: Path
) -> None:
    """A process that outlives the launcher with its output open neither stalls the link nor stays.

    The output was read from a pipe.  With the launcher gone and the pipe
    still open in that process, the session waited on its reader for ever:
    finish_signal_auth() kept answering 'pending' and the process ran on.
    """
    state = fake_signal_cli.parent
    (state / "orphan").touch()
    tools = auth_tools(SignalAgent())
    started = json.loads(tools["authenticate_signal"](signal_cli_path=str(fake_signal_cli)))
    assert started["status"] == "consent_required"
    (state / "scanned").touch()
    done = finish_tool(tools["finish_signal_auth"], attempts=100)
    assert done == {"ok": True, "message": "Signal linked.", "phone_number": "+15550001111"}
    assert not pid_alive(int((state / "orphan-pid").read_text())) and _link_files() == []
    # Ended by a SIGTERM, which it records; Windows has none and terminates its job.
    assert IS_WINDOWS or (state / "orphan-ended").exists()


def _interrupt(*_: object) -> None:
    """``sys.monitoring`` callback: raise in the function that is returning."""
    raise KeyboardInterrupt


@pytest.mark.parametrize(
    "returning",
    [_start_capture, ConsentSession.register, SignalLinkSession.__init__],
    ids=["start", "registration", "constructor"],
)
def test_signal_link_interrupted_on_its_way_to_its_poll_thread_has_an_owner(
    isolated_kiss_home: Path, fake_signal_cli: Path, returning: Any
) -> None:
    """An interrupt raised as a step of starting the link returns leaves no process or file.

    As the start of ``signal-cli link`` returned, the clean-up began after
    it, so the command ran on with nothing left to end it.  The session was
    registered by the auth tool once its constructor had returned: an
    interrupt in between left the command without an owner too.  A session
    that was made is the active sign-in now, and is ended as one.
    """
    session = SignalLinkSession.__new__(SignalLinkSession)
    monitoring, code = sys.monitoring, returning.__code__
    returned = monitoring.events.PY_RETURN
    hook = "kiss.tests interrupt the start of signal-cli link"
    tool = next(i for i in range(6) if monitoring.get_tool(i) is None)
    try:  # from before the hook is installed: it is removed however far that got
        monitoring.use_tool_id(tool, hook)
        monitoring.register_callback(tool, returned, _interrupt)
        monitoring.set_local_events(tool, code, returned)
        with pytest.raises(KeyboardInterrupt):
            SignalLinkSession.__init__(session, str(fake_signal_cli))
    finally:
        if monitoring.get_tool(tool) == hook:
            monitoring.set_local_events(tool, code, 0)
            monitoring.register_callback(tool, returned, None)
            monitoring.free_tool_id(tool)
    if ConsentSession._active.get("signal") is session:
        ConsentSession.cancel_active("signal")
        session._thread.join(timeout=15)
    assert not pid_alive(session._process.pid) and _link_files() == []


@pytest.mark.parametrize(
    ("script", "uri"),
    [
        (  # written in two pieces, by a command that runs on
            "import sys, time\nsys.stdout.write('sgnl://linkdevice?uuid=first')\n"
            "sys.stdout.flush()\ntime.sleep(0.6)\nprint('-second', flush=True)\ntime.sleep(60)\n",
            "sgnl://linkdevice?uuid=first-second",
        ),
        (  # the last output, without a newline, of a command that exits
            "import sys\nsys.stdout.write('sgnl://linkdevice?uuid=last')\n",
            "sgnl://linkdevice?uuid=last",
        ),
    ],
)
def test_signal_link_shows_the_uri_once_its_line_is_whole(
    isolated_kiss_home: Path, tmp_path: Path, script: str, uri: str
) -> None:
    """The provisioning URI is shown whole: a line that is still being written is not one yet."""
    binary = tmp_path / "signal-cli"
    install_cli_script(binary, "#!/usr/bin/env python3\n" + script)
    tools = auth_tools(SignalAgent())
    started = json.loads(tools["authenticate_signal"](signal_cli_path=str(binary)))
    assert started["verification_uri"] == uri
    assert tools["clear_signal_auth"]() == "Signal configuration cleared."
    assert wait_until(_no_link_files, timeout=30.0)


def test_signal_kept_messages_do_not_outlive_their_sign_in(isolated_kiss_home: Path) -> None:
    """A clear and the sign-in of another number remove the inbox; the same number keeps it."""
    tools = auth_tools(SignalAgent())
    inbox = sg_config.account_path("inbox.json")
    inbox.parent.mkdir(parents=True, exist_ok=True)
    for number, kept in (("+15550001111", False), ("+15550001111", True), ("+15550002222", False)):
        inbox.write_text('[{"text": "received before"}]')
        assert json.loads(tools["authenticate_signal"](number))["ok"] is True
        assert inbox.exists() is kept
    inbox.write_text('[{"text": "received before"}]')
    assert tools["clear_signal_auth"]() == "Signal configuration cleared."
    assert not inbox.exists()


def test_signal_link_started_again_keeps_its_own_page(
    isolated_kiss_home: Path, fake_signal_cli: Path
) -> None:
    """The attempt that replaces a pending link keeps its page when the replaced one ends.

    Both attempts wrote one page path, and the replaced attempt deleted,
    on its way out, the page its successor had just written.  Each attempt
    has files of its own now; those a killed process left behind go when
    the next attempt starts.
    """
    folder = sg_config.account_path()
    folder.mkdir(parents=True, exist_ok=True)
    abandoned, recent = folder / "link-qr-abandoned.html", folder / "link-qr-recent.log"
    abandoned.touch()
    recent.touch()
    long_ago = time.time() - 3600
    os.utime(abandoned, (long_ago, long_ago))
    tools = auth_tools(SignalAgent())
    first = json.loads(tools["authenticate_signal"](signal_cli_path=str(fake_signal_cli)))
    replaced = ConsentSession._active["signal"]
    second = json.loads(tools["authenticate_signal"](signal_cli_path=str(fake_signal_cli)))
    replaced._thread.join(timeout=15)
    assert not replaced._thread.is_alive() and not Path(first["qr_page"]).exists()
    assert "uuid=abc-123" in Path(second["qr_page"]).read_text()
    assert not abandoned.exists() and recent.exists()
    current = ConsentSession._active["signal"]
    assert tools["clear_signal_auth"]() == "Signal configuration cleared."
    current._thread.join(timeout=15)
    assert _link_files() == [recent.name]


def test_signal_link_without_a_poll_thread_ends_signal_cli_itself(
    isolated_kiss_home: Path, fake_signal_cli: Path
) -> None:
    """An attempt that no poll thread will end stops signal-cli and deletes its files itself.

    A provisioning URI that no QR code holds fails the making of the page:
    signal-cli was left running, with no session that could be cancelled.
    """
    state = fake_signal_cli.parent
    (state / "long-uri").touch()
    tools = auth_tools(SignalAgent())
    failed = json.loads(tools["authenticate_signal"](signal_cli_path=str(fake_signal_cli)))
    assert failed["ok"] is False and "version" in failed["error"]  # the QR library's refusal
    assert not pid_alive(int((state / "pid").read_text()))
    assert _link_files() == [] and "signal" not in ConsentSession._active


def _fetch_tokens(base_url: str, codes: list[str], errors: list[BaseException]) -> None:
    """Redeem every approved device code over HTTP (each redemption deletes it)."""
    try:
        with requests.Session() as session:
            for code in codes:
                form = {
                    "grant_type": _device_auth.DEVICE_CODE_GRANT,
                    "device_code": code,
                    "client_id": "cid",
                }
                session.post(f"{base_url}/login/oauth/access_token", data=form, timeout=10)
    except BaseException as exc:  # noqa: BLE001 (surfaced on the test thread)
        errors.append(exc)


def test_pending_codes_tolerates_concurrent_token_redemptions(auth_server: _AuthServer) -> None:
    """``pending_codes()`` on the test thread survives handler threads deleting codes."""
    codes = [f"device-{i}" for i in range(400)]
    for code in codes:
        auth_server.devices[code] = _DeviceState("github", "repo")
        auth_server.devices[code].approved = True
    errors: list[BaseException] = []
    worker = threading.Thread(
        target=_fetch_tokens, args=(auth_server.base_url, codes, errors), daemon=True
    )
    switch_interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    deadline = time.monotonic() + 60
    try:
        worker.start()
        while worker.is_alive():
            assert time.monotonic() < deadline, "token redemptions did not finish in 60 s"
            auth_server.pending_codes()
    finally:
        sys.setswitchinterval(switch_interval)
        worker.join(timeout=30)
    assert not worker.is_alive() and errors == []
    assert auth_server.devices == {} and auth_server.pending_codes() == []


def _post_token_form(base_url: str, form: dict[str, str], answers: list[Any]) -> None:
    """Post *form* to the token endpoint; record (status, body) or the error."""
    try:
        with requests.Session() as session:
            response = session.post(
                f"{base_url}/login/oauth/access_token",
                data=form,
                headers={"Accept": "application/json"},
                timeout=10,
            )
        answers.append((response.status_code, response.json()))
    except requests.RequestException as exc:
        answers.append(("dropped", str(exc)))


class _ParkAfterLookup:
    """A ``threading.settrace`` hook holding two handlers at one rendezvous.

    Each handler of *server* running *code* is parked once its frame has
    bound the local *name* (its lookup is done) until the other one has
    too, so the step after the lookup is really contended.  The parked
    threads are recorded, so a test joins its own handlers and no other
    thread of the process (another emulator's handlers are not traced).
    """

    def __init__(self, server: _AuthServer, code: Any, name: str) -> None:
        self.server = server
        self.code = code
        self.name = name
        self.looked_up = threading.Barrier(2, timeout=10)
        self.threads: list[threading.Thread] = []

    def __call__(self, frame: Any, event: str, arg: Any) -> Any:
        """Trace *frame*: park it at the rendezvous right after its lookup."""
        if frame.f_code is not self.code or frame.f_locals["self"].server is not self.server:
            return None
        if self.name not in frame.f_locals:
            return self
        # Returning None does not clear an installed local trace (CPython
        # keeps ``f_trace``), so stop tracing explicitly: one rendezvous.
        frame.f_trace = None
        self.threads.append(threading.current_thread())
        self.looked_up.wait()
        return None


def _post_twice_contended(hook: _ParkAfterLookup, base_url: str, form: dict[str, str]) -> list[Any]:
    """Post *form* from two clients at once with *hook* tracing; return both answers."""
    answers: list[Any] = []
    workers = [
        threading.Thread(target=_post_token_form, args=(base_url, form, answers)) for _ in range(2)
    ]
    previous = threading.gettrace()
    threading.settrace(hook)
    try:
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(timeout=30)
    finally:
        threading.settrace(previous)
        # Both handlers are done once they have answered: a hook that kept
        # tracing past its one rendezvous used to park the loser at a second
        # barrier wait until the barrier broke, ten seconds after the test.
        for handler in hook.threads:
            handler.join(timeout=5)
    assert not any(worker.is_alive() for worker in workers)
    assert len(hook.threads) == 2 and not hook.looked_up.broken, "no contended rendezvous"
    assert not any(handler.is_alive() for handler in hook.threads), "a handler is still parked"
    return sorted(answers, key=str)


def test_concurrent_redemptions_of_a_one_use_refresh_token(auth_server: _AuthServer) -> None:
    """Two simultaneous refreshes: one grant and one ``invalid_grant``, no dropped connection.

    A trace hook parks each handler thread right after its token lookup
    until the other has looked up too, so consuming the token is really
    contended; the loser must be answered rather than crash its handler.
    """
    auth_server.expiring = True
    auth_server.refresh_tokens["one-use"] = "repo"
    hook = _ParkAfterLookup(auth_server, _AuthHandler._refresh.__code__, "scope")
    form = {"grant_type": "refresh_token", "refresh_token": "one-use", "client_id": "cid"}
    granted = {"access_token": "access-1", "token_type": "bearer", "expires_in": 3600}
    assert _post_twice_contended(hook, auth_server.base_url, form) == [
        (200, {**granted, "refresh_token": "refresh-1"}),
        (400, {"error": "invalid_grant"}),
    ]
    assert list(auth_server.refresh_tokens) == ["refresh-1"]
    assert auth_server.refreshes == 2  # both counted, though they ran at once


def test_concurrent_polls_of_one_approved_device_code(auth_server: _AuthServer) -> None:
    """Two simultaneous polls of an approved code: one token, one refusal, nothing dropped."""
    auth_server.devices["device-x"] = _DeviceState("github", "repo")
    auth_server.approve("device-x")
    hook = _ParkAfterLookup(auth_server, _AuthHandler._token.__code__, "state")
    form = {"grant_type": _device_auth.DEVICE_CODE_GRANT, "device_code": "device-x"}
    granted = {"access_token": "access-1", "token_type": "bearer", "scope": "repo"}
    assert _post_twice_contended(hook, auth_server.base_url, form) == [
        (200, granted),
        (400, {"error": "incorrect_device_code"}),
    ]
    assert auth_server.access_tokens == {"access-1": "repo"} and auth_server.devices == {}


def _start_nextcloud_flow(base_url: str) -> str:
    """Start a Login Flow v2 on the emulator; return its poll token."""
    reply = requests.post(f"{base_url}/index.php/login/v2", timeout=10).json()
    return str(reply["poll"]["token"])


def test_nextcloud_flow_tokens_are_never_reused(nextcloud_server: _NextcloudServer) -> None:
    """A flow started after another was redeemed gets a new poll token and app password."""
    base = nextcloud_server.base_url
    first, second = _start_nextcloud_flow(base), _start_nextcloud_flow(base)
    nextcloud_server.grant(first)
    redeemed = requests.post(f"{base}/login/v2/poll", data={"token": first}, timeout=10)
    assert redeemed.json()["appPassword"] == "app-password-poll-1"
    third = _start_nextcloud_flow(base)
    assert (first, second, third) == ("poll-1", "poll-2", "poll-3")
    assert nextcloud_server.flows == {"poll-2": False, "poll-3": False}
