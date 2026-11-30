# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for Google Chat sign-in: the user's Google sign-in and Chat bot keys.

The user path signs in at the local stand-in for Google of
``google_test_utils`` and runs the real googleapiclient Chat service
against a local Chat API server (``GOOGLE_API_BASE``).  The
service-account path loads a real, freshly generated RSA
service-account key.  No mocks or patches.
"""

from __future__ import annotations

import functools
import json
import os
import stat
from collections.abc import Iterator
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from kiss.agents.third_party_agents.googlechat.googlechat_sea import (
    GoogleChatAgent,
    _load_service,
    _service_account_path,
    connection_status,
)
from kiss.tests.agents.third_party_agents.google_test_utils import TOKEN, GoogleServer, approve
from kiss.tests.agents.third_party_agents.muse_test_utils import auth_tools
from kiss.tests.agents.third_party_agents.recording_http import (
    RecordingHandler,
    RecordingServer,
    recording_server,
)
from kiss.tests.conftest import IS_WINDOWS, posix_only


class _ChatHandler(RecordingHandler):
    """Serves spaces.list for the access token Google issued, else 401."""

    def do_GET(self) -> None:  # noqa: N802 (BaseHTTPRequestHandler API)
        """Answer GET /v1/spaces."""
        self.record_request(None)
        ok = self.bearer_ok(TOKEN)
        self._json(
            200 if ok else 401,
            {"spaces": [{"name": "spaces/A", "displayName": "Team", "type": "ROOM"}]}
            if ok
            else {"error": {"code": 401, "message": "Invalid Credentials"}},
        )


pytestmark = pytest.mark.usefixtures("isolated_kiss_home")


@pytest.fixture()
def chat(
    google: GoogleServer, monkeypatch: pytest.MonkeyPatch
) -> Iterator[tuple[GoogleServer, RecordingServer]]:
    """Run a local Chat API in place of chat.googleapis.com.

    Yields:
        ``(google, chat_server)``: the stand-in for Google's sign-in and
        the local Chat server every Chat API call goes to.
    """
    with recording_server(_ChatHandler) as server:
        monkeypatch.setenv("GOOGLE_API_BASE", server.base_url)
        yield google, server


@functools.cache
def _service_account_pem() -> str:
    """One real RSA private key per module: the tests only ever parse it, never sign."""
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    return key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    ).decode()


def _write_service_account_key(path: Path) -> None:
    """Write a real service-account JSON key with a parseable RSA private key."""
    pem = _service_account_pem()
    path.write_text(
        json.dumps(
            {
                "type": "service_account",
                "project_id": "kiss-test",
                "private_key_id": "k1",
                "private_key": pem,
                "client_email": "bot@kiss-test.iam.gserviceaccount.com",
                "client_id": "1",
                "token_uri": "https://oauth2.googleapis.com/token",
            }
        )
    )


def test_unauthenticated_without_key_or_connection() -> None:
    """With neither a key nor a connection, the agent offers the auth tools."""
    agent = GoogleChatAgent()
    assert agent._is_authenticated() is False
    assert agent._backend._service is None
    assert _load_service() is None
    assert "Not authenticated with Google Chat" in auth_tools(agent)["check_googlechat_auth"]()
    assert list(auth_tools(agent)) == [
        "check_googlechat_auth",
        "authenticate_googlechat",
        "clear_googlechat_auth",
        "finish_googlechat_auth",
        "authenticate_googlechat_service_account",
    ]


def test_sign_in_flow_builds_the_chat_service(chat) -> None:
    """authenticate -> approve -> finish gives a Chat service signed with Google's token."""
    google, server = chat
    agent = GoogleChatAgent()
    tools = auth_tools(agent)
    started = json.loads(tools["authenticate_googlechat"]())
    assert started["status"] == "consent_required"
    approve(google, started)
    assert json.loads(tools["finish_googlechat_auth"]())["ok"] is True
    assert agent._is_authenticated() is True
    result = json.loads(agent._backend.list_spaces())
    assert result["spaces"] == [{"name": "spaces/A", "display_name": "Team", "type": "ROOM"}]
    assert server.requests[-1]["authorization"] == f"Bearer {TOKEN}"
    # A new agent picks the stored sign-in up on its own.
    assert GoogleChatAgent()._backend._service is not None


def test_service_account_tool_copies_key_and_authenticates(tmp_path: Path) -> None:
    """A key elsewhere is loaded, copied to the default path at 0600, and used."""
    key_file = tmp_path / "bot.json"
    _write_service_account_key(key_file)
    agent = GoogleChatAgent()
    result = json.loads(auth_tools(agent)["authenticate_googlechat_service_account"](str(key_file)))
    assert result == {"ok": True, "message": "Google Chat service account loaded."}
    assert agent._backend._service is not None
    assert agent._is_authenticated() is True
    saved = _service_account_path()
    assert json.loads(saved.read_text()) == json.loads(key_file.read_text())
    assert IS_WINDOWS or stat.S_IMODE(saved.stat().st_mode) == 0o600
    # The saved default key now loads without a path.
    again = json.loads(auth_tools(GoogleChatAgent())["authenticate_googlechat_service_account"]())
    assert again["ok"] is True
    assert _load_service() is not None


def test_clear_forgets_the_service_account_key(chat, tmp_path: Path) -> None:
    """clear_googlechat_auth deletes the stored key and drops the loaded service."""
    google, _server = chat
    key_file = tmp_path / "bot.json"
    _write_service_account_key(key_file)
    agent = GoogleChatAgent()
    tools = auth_tools(agent)
    assert json.loads(tools["authenticate_googlechat_service_account"](str(key_file)))["ok"]
    assert _service_account_path().exists() and agent._backend._service is not None
    assert json.loads(tools["check_googlechat_auth"]())["ok"] is True

    # Only a bot key was stored: there is no access for the user to remove at Google.
    assert tools["clear_googlechat_auth"]() == "Google Chat connection cleared on this machine."
    assert not _service_account_path().exists()
    assert agent._backend._service is None
    assert agent._is_authenticated() is False
    assert "Not authenticated with Google Chat" in tools["check_googlechat_auth"]()
    # A Chat bot key is forgotten here; Google was never asked anything.
    assert google.requests == []
    # A fresh agent no longer finds a key either.
    assert GoogleChatAgent()._backend._service is None


def test_cron_preflight_status_prefers_a_usable_service_account(chat) -> None:
    """The cron pre-flight hook is ACTIVE on a parsable Chat-bot key, else asks Google."""
    google, _server = chat
    google.expires_in = 1  # every access token is due for a refresh at once
    assert connection_status() == ""
    path = _service_account_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    # A corrupt key is not a connection: with no Google sign-in either, nothing.
    path.write_text("{}")
    assert _load_service() is None
    assert connection_status() == ""
    _write_service_account_key(path)
    assert connection_status() == "ACTIVE"
    path.unlink()
    agent = GoogleChatAgent()
    approve(google, json.loads(auth_tools(agent)["authenticate_googlechat"]()))
    assert json.loads(auth_tools(agent)["finish_googlechat_auth"]())["ok"] is True
    assert connection_status() == "ACTIVE"
    google.refresh_status = 503  # Google's token endpoint is down
    assert connection_status() == "UNKNOWN"
    path.write_text("{}")
    assert connection_status() == "UNKNOWN"  # a corrupt key falls through to the sign-in
    _write_service_account_key(path)
    assert connection_status() == "ACTIVE"  # a usable key needs no network call
    # The agent's own check agrees: a sign-in Google refuses does not matter beside a bot key.
    google.refresh_status = 400
    check = auth_tools(GoogleChatAgent())["check_googlechat_auth"]
    assert json.loads(check()) == {"ok": True, "message": "Google Chat is connected."}
    path.unlink()
    assert connection_status() == "EXPIRED"
    assert "Google no longer accepts the stored Google Chat sign-in" in check()


def test_malformed_stored_key_is_not_authenticated() -> None:
    """An unreadable default service_account.json leaves the agent unauthenticated."""
    path = _service_account_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{not json")
    agent = GoogleChatAgent()
    assert agent._backend._service is None
    assert agent._is_authenticated() is False
    assert _load_service() is None
    assert "Not authenticated with Google Chat" in auth_tools(agent)["check_googlechat_auth"]()

    # Valid JSON that is not a service-account key fails the same way.
    path.write_text(json.dumps({"type": "service_account", "client_email": "x"}))
    assert GoogleChatAgent()._is_authenticated() is False


@posix_only("file modes")
def test_unreadable_stored_key_is_not_authenticated() -> None:
    """A usable key file the process cannot read leaves the agent unauthenticated.

    The key is a valid one, so only the failed read can make the check
    false (a malformed key would be refused for its content alone).
    """
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        pytest.skip("root ignores file modes, so an unreadable key cannot be simulated")
    path = _service_account_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_service_account_key(path)
    assert GoogleChatAgent()._is_authenticated() is True
    path.chmod(0)
    try:
        assert GoogleChatAgent()._is_authenticated() is False
    finally:
        path.chmod(0o600)


def test_service_account_tool_rejects_missing_or_bad_keys(tmp_path: Path) -> None:
    """Missing or malformed keys fail clearly and are not copied."""
    tools = auth_tools(GoogleChatAgent())
    missing = json.loads(tools["authenticate_googlechat_service_account"]())
    assert missing["ok"] is False and "service_account.json" in missing["error"]
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    broken = json.loads(tools["authenticate_googlechat_service_account"](str(bad)))
    assert broken["ok"] is False and str(bad) in broken["error"]
    assert not _service_account_path().exists()
