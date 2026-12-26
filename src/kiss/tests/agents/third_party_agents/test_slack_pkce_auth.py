# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of the Slack click-Allow sign-in (legacy storage mode).

``authenticate_slack()`` starts a PKCE authorization-code session on the
loopback redirect port; the tests play the user's browser by requesting
the loopback callback with the code, and a real local HTTP
server (``KISS_SLACK_BASE_URL``) plays Slack's token endpoint and Web
API.  Muse-auth mode is covered in ``test_muse_auth_channels.py``.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterator
from functools import partial
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest
import requests

from kiss.agents.third_party_agents import _device_auth, _oauth_apps, auth_status
from kiss.agents.third_party_agents._device_auth import ConsentSession
from kiss.agents.third_party_agents.slack.slack_sea import (
    _USER_SCOPES,
    SlackAgent,
    _legacy_client,
    _list_workspaces,
    _load_config,
    _make_backend,
    _remove_workspace,
    _store_grant,
    accounts,
)
from kiss.tests.agents.third_party_agents.muse_test_utils import auth_tools, tools_by_name
from kiss.tests.agents.third_party_agents.recording_http import recording_server
from kiss.tests.agents.third_party_agents.slack_oauth_test_utils import (
    CLIENT_ID,
    SlackApiHandler,
    SlackApiServer,
    SlackOAuthState,
    sign_in,
    start_sign_in,
)
from kiss.tests.conftest import occupy_loopback_port
from kiss.tests.server.pause import Pause


@pytest.fixture()
def slack(
    loopback_redirect_port: int, monkeypatch: pytest.MonkeyPatch
) -> Iterator[tuple[SlackOAuthState, SlackApiServer]]:
    """Run the emulated Slack in legacy (plaintext token file) mode.

    The redirect listener runs on the test's own ephemeral port.
    """
    with recording_server(SlackApiHandler, SlackApiServer) as server:
        try:
            monkeypatch.setenv("KISS_MUSE_AUTH", "0")
            monkeypatch.setenv("KISS_SLACK_BASE_URL", server.base_url + "/")
            monkeypatch.setenv("KISS_SLACK_CLIENT_ID", CLIENT_ID)
            yield server.oauth, server
        finally:
            # Also on a failing test: the consent session owns the redirect
            # listener thread and port and would otherwise outlive the test.
            ConsentSession.cancel_active("slack")


def _last_auth_test(server: SlackApiServer) -> tuple[str, str]:
    """Return ``(path, Authorization)`` of the last request *server* recorded."""
    last = server.requests[-1]
    return last["path"], last["authorization"]


def test_missing_client_id_is_reported(
    slack: tuple[SlackOAuthState, SlackApiServer], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without an embedded or overridden client ID nothing starts."""
    monkeypatch.delenv("KISS_SLACK_CLIENT_ID")
    monkeypatch.setitem(_oauth_apps.KISS_OAUTH_CLIENT_IDS, "slack", "")
    result = json.loads(auth_tools(SlackAgent())["authenticate_slack"]())
    assert result["ok"] is False
    assert "KISS_SLACK_CLIENT_ID" in result["error"]


def test_authorize_url_requests_user_scopes_with_pkce(
    slack: tuple[SlackOAuthState, SlackApiServer], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The sign-in URL targets Slack's authorize page with PKCE and user scopes."""
    oauth, server = slack
    # The pending check below joins the poll thread for ``_FINISH_WAIT_S``
    # (5 s by default, resolved at call time); no redirect ever lands here.
    monkeypatch.setattr(_device_auth, "_FINISH_WAIT_S", 0.2)
    tools = auth_tools(SlackAgent())
    started = start_sign_in(tools, oauth)
    assert started["status"] == "consent_required"
    assert "finish_slack_auth()" in started["instructions"]
    parts = urlsplit(started["verification_uri"])
    assert f"{parts.scheme}://{parts.netloc}{parts.path}" == f"{server.base_url}/oauth/v2/authorize"
    query = {k: v[0] for k, v in parse_qs(parts.query).items()}
    assert query["client_id"] == CLIENT_ID
    assert query["user_scope"] == _USER_SCOPES
    assert "scope" not in query  # bot scopes need an https redirect
    assert query["code_challenge_method"] == "S256"
    assert query["redirect_uri"] == _oauth_apps.LOOPBACK_REDIRECT_URI

    # Before the user approves, finishing reports pending; clearing
    # cancels the session and frees the redirect port.
    assert json.loads(tools["finish_slack_auth"]())["status"] == "pending"
    assert "cleared" in tools["clear_slack_auth"]()
    assert "authenticate_slack()" in json.loads(tools["finish_slack_auth"]())["error"]

    # The disconnect of a workspace ends its sign-in under way as well: finished afterwards,
    # it would bring the workspace back.
    work = tools_by_name(SlackAgent(workspace="work"))
    start_sign_in(work, oauth)
    assert json.loads(work["finish_slack_auth"]())["status"] == "pending"
    assert auth_status.disconnect_channel("slack", "work") == ""
    assert "authenticate_slack()" in json.loads(work["finish_slack_auth"]())["error"]


def test_sign_in_stores_rotating_user_token_and_refreshes(
    slack: tuple[SlackOAuthState, SlackApiServer],
    capsys: pytest.CaptureFixture,
    refusing_port: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The user token is validated, saved with its refresh token, and rotated."""
    oauth, server = slack
    agent = SlackAgent()
    tools = auth_tools(agent)

    done = sign_in(tools, oauth)
    assert done["ok"] is True
    assert (done["team"], done["user"]) == ("KISS", "alice")
    exchange = oauth.forms[-1]
    assert exchange["grant_type"] == "authorization_code"
    assert exchange["redirect_uri"] == _oauth_apps.LOOPBACK_REDIRECT_URI
    assert "client_secret" not in exchange
    assert _last_auth_test(server) == ("/api/auth.test", "Bearer xoxp-access-1")
    cfg = _load_config("default")
    assert cfg is not None
    assert cfg["access_token"] == "xoxp-access-1"
    assert cfg["refresh_token"] == "xoxe-1-refresh-1"
    assert cfg["client_id"] == CLIENT_ID
    assert abs(float(cfg["expires_at"]) - (time.time() + 43200)) < 60

    checked = json.loads(tools["check_slack_auth"]())
    assert checked["ok"] is True and checked["user_id"] == "U1"
    _list_workspaces()
    assert "✓ valid" in capsys.readouterr().out

    # A token about to expire is refreshed in-process before the call.
    oauth.expires_in = 30
    assert sign_in(tools, oauth)["ok"] is True  # issues xoxp-access-2
    assert json.loads(tools["check_slack_auth"]())["ok"] is True
    refresh = oauth.forms[-1]
    assert refresh == {
        "grant_type": "refresh_token",
        "refresh_token": "xoxe-1-refresh-2",
        "client_id": CLIENT_ID,
    }
    assert _last_auth_test(server) == ("/api/auth.test", "Bearer xoxp-access-3")
    cfg = _load_config("default")
    assert cfg is not None
    assert (cfg["access_token"], cfg["refresh_token"]) == ("xoxp-access-3", "xoxe-1-refresh-3")

    # Poll mode builds the same refreshing client from the file.
    backend = _make_backend("default")
    assert backend.connect()
    assert _last_auth_test(server) == ("/api/auth.test", "Bearer xoxp-access-4")

    # A revoked refresh token, then an unreachable Slack, surface as errors.
    oauth.refresh_token = "revoked"
    failed = json.loads(tools["check_slack_auth"]())
    assert failed["ok"] is False and "invalid_refresh_token" in failed["error"]
    # The token endpoint is read from the environment at refresh time.
    monkeypatch.setenv("KISS_SLACK_BASE_URL", f"http://127.0.0.1:{refusing_port}/")
    failed = json.loads(tools["check_slack_auth"]())
    assert failed["ok"] is False and "ConnectionError" in failed["error"]


def test_rejected_or_failed_sign_in_keeps_the_stored_token(
    slack: tuple[SlackOAuthState, SlackApiServer],
) -> None:
    """Failed sign-ins never replace the working credential."""
    oauth, server = slack
    agent = SlackAgent()
    tools = auth_tools(agent)
    assert "Slack sign-in failed" in json.loads(tools["finish_slack_auth"]())["error"]
    assert sign_in(tools, oauth)["ok"] is True

    # auth.test rejects the new token.
    oauth.invalid_next = True
    failed = sign_in(tools, oauth)
    assert failed["ok"] is False and "invalid_auth" in failed["error"]

    # The code exchange fails (PKCE verifier mismatch).
    started = start_sign_in(tools, oauth)
    oauth.challenge = "not-the-challenge"
    state = parse_qs(urlsplit(started["verification_uri"]).query)["state"][0]
    requests.get(
        f"http://127.0.0.1:{_oauth_apps.LOOPBACK_PORT}/callback",
        params={"code": "test-code", "state": state},
        timeout=10,
    )
    failed = json.loads(tools["finish_slack_auth"]())
    assert failed["ok"] is False and "invalid_code_verifier" in failed["error"]

    cfg = _load_config("default")
    assert cfg is not None and cfg["access_token"] == "xoxp-access-1"
    assert json.loads(tools["check_slack_auth"]())["ok"] is True
    assert _last_auth_test(server) == ("/api/auth.test", "Bearer xoxp-access-1")


def _storing(frame_locals: dict[str, Any]) -> bool:
    """Match the ``_store_grant`` call of a finished Slack sign-in."""
    return "grant" in frame_locals


def _finish_into(finish: Any, result: list[dict[str, Any]]) -> None:
    """Call *finish* and append its decoded answer to *result*."""
    result.append(json.loads(finish()))


def test_clear_or_removal_during_a_finish_is_not_undone(
    slack: tuple[SlackOAuthState, SlackApiServer],
) -> None:
    """A clear or a workspace removal while a finished sign-in is stored stays done.

    The finish takes its session out of the registry before it validates
    and stores, so the clear (or the Connectors disconnect) had no session
    to cancel and the late store brought the workspace back.
    """
    oauth, _server = slack
    agent = SlackAgent()
    tools = auth_tools(agent)
    for undo in (tools["clear_slack_auth"], partial(_remove_workspace, "default")):
        started = start_sign_in(tools, oauth)
        query = parse_qs(urlsplit(started["verification_uri"]).query)
        requests.get(  # the user's browser after Allow
            query["redirect_uri"][0],
            params={"code": "test-code", "state": query["state"][0]},
            timeout=10,
        )
        result: list[dict[str, Any]] = []
        signer = threading.Thread(
            target=_finish_into, args=(tools["finish_slack_auth"], result), daemon=True
        )
        with Pause(_store_grant.__code__, _storing) as pause:
            signer.start()
            assert pause.paused.wait(30.0)
            undo()
            pause.release()
            signer.join(30.0)
        assert not signer.is_alive()
        assert result[0]["ok"] is False and "cleared or replaced" in result[0]["error"]
        assert _load_config("default") is None and accounts() == []
        assert not agent._is_authenticated()


def test_answer_without_user_token_is_refused(
    slack: tuple[SlackOAuthState, SlackApiServer],
) -> None:
    """An exchange answer lacking ``authed_user.access_token`` stores nothing."""
    oauth, _server = slack
    oauth.omit_user_token = True
    tools = auth_tools(SlackAgent())
    failed = sign_in(tools, oauth)
    assert failed["ok"] is False and "no user token" in failed["error"]
    assert _load_config("default") is None


def test_second_client_reuses_token_rotated_by_the_first(
    slack: tuple[SlackOAuthState, SlackApiServer],
) -> None:
    """Two clients built from one expiring token file refresh it only once.

    Slack refuses a consumed refresh token, so the second client must
    reload the file the first client rotated instead of replaying the
    refresh token it was constructed with.
    """
    oauth, server = slack
    tools = auth_tools(SlackAgent())
    oauth.expires_in = 30  # the stored token is inside the refresh margin
    assert sign_in(tools, oauth)["ok"] is True  # xoxp-access-1 / refresh-1
    oauth.expires_in = 43200
    api_base = server.base_url + "/api/"
    first = _legacy_client("default", api_base)
    second = _legacy_client("default", api_base)
    assert first is not None and second is not None
    assert first.token == second.token == "xoxp-access-1"

    assert first.auth_test()["ok"] is True
    assert _last_auth_test(server) == ("/api/auth.test", "Bearer xoxp-access-2")
    assert second.auth_test()["ok"] is True
    assert _last_auth_test(server) == ("/api/auth.test", "Bearer xoxp-access-2")

    refreshes = [f for f in oauth.forms if f.get("grant_type") == "refresh_token"]
    assert refreshes == [
        {"grant_type": "refresh_token", "refresh_token": "xoxe-1-refresh-1", "client_id": CLIENT_ID}
    ]
    cfg = _load_config("default")
    assert cfg is not None
    assert (cfg["access_token"], cfg["refresh_token"]) == ("xoxp-access-2", "xoxe-1-refresh-2")
    assert second.token == "xoxp-access-2"


def test_busy_redirect_port_is_reported(
    slack: tuple[SlackOAuthState, SlackApiServer],
) -> None:
    """Another program holding the redirect port makes the start fail cleanly."""
    with occupy_loopback_port(_oauth_apps.LOOPBACK_PORT):
        result = json.loads(auth_tools(SlackAgent())["authenticate_slack"]())
    assert result["ok"] is False
    assert "Could not start the Slack sign-in" in result["error"]
