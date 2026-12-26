# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for Muse-auth on Slack, Firecrawl, and Brave Search.

SEA style, mirroring ``test_muse_auth.py``: a REAL Muse-auth daemon
subprocess plus a REAL local HTTP server (``RecordingServer``)
emulating the Slack / Firecrawl / Brave Search REST APIs — no mocks,
patches, or fakes.  The emulated API asserts every request arriving at
the "network" carries the REAL credential in the right header (proving
the boundary swap, including Brave's non-Bearer
``X-Subscription-Token``), while the agent-side backends only ever
hold ``muse-sgt.*`` surrogates.

Branch-coverage notes (unreachable without test doubles, so documented
instead of mocked):

* ``slack_transport.MuseWebClient`` inherits slack_sdk's
  ``files_upload_v2`` second step, which POSTs to a pre-signed
  ``files.slack.com`` URL with no credential; emulating Slack's
  two-step upload handshake end-to-end is out of scope here because it
  never touches the vault or the boundary.
* ``vault.resolve_credential``'s ``KeyError`` raise and
  ``vault.enrolled_hosts``'s missing-file branch are guarded by the
  daemon (surrogate binding is validated first, so the vault file
  exists), so they cannot fire end-to-end.
* ``daemon._boundary``'s unsafe-credential-header rejection is defense
  in depth: enrollment already rejects such headers, so a vault entry
  naming one cannot exist through daemon ops.
* ``slack_transport.MuseWebClient``'s str-body encode branch cannot
  fire through slack_sdk 3.40.1, which always encodes the body to
  bytes before building the urllib request; its ``_upload_file``
  MuseAuthError branch needs credentials cleared between upload steps
  1 and 2 (a cross-process race).
* ``ensure_daemon``'s wait-loop sleeps and 15s startup-failure raise
  depend on daemon spawn/shutdown timing.
"""

from __future__ import annotations

import contextlib
import functools
import gzip
import json
import os
import socket
import sys
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.third_party_agents.brave.brave_sea import BraveSearchChannelBackend
from kiss.agents.third_party_agents.brave.brave_sea import _config as brave_config
from kiss.agents.third_party_agents.firecrawl.firecrawl_sea import FirecrawlChannelBackend
from kiss.agents.third_party_agents.firecrawl.firecrawl_sea import _config as firecrawl_config
from kiss.agents.third_party_agents.muse_auth import __main__ as muse_cli
from kiss.agents.third_party_agents.muse_auth._common import (
    PROTOCOL_VERSION,
    listener_alive,
    muse_auth_dir,
    recv_frame,
    send_frame,
    socket_path,
    valid_service_name,
)
from kiss.agents.third_party_agents.muse_auth.client import (
    MuseAuthError,
    _checked,
    clear_credentials,
    grant,
    mint_surrogate,
    store_credentials,
    vault_has_credentials,
)
from kiss.agents.third_party_agents.muse_auth.daemon import MuseAuthDaemon
from kiss.agents.third_party_agents.slack.slack_sea import (
    SlackChannelBackend,
    _muse_service,
    _muse_web_client,
    _save_token,
    _token_path,
)
from kiss.tests.agents.third_party_agents.muse_test_utils import (
    HoldAt,
    MuseApiHandler,
    auth_tools,
    loopback_policy,
    requires_muse_daemon,
    set_policy,
    teardown_muse_env,
    traced_worker,
    wait_until,
)
from kiss.tests.agents.third_party_agents.recording_http import (
    RecordingServer,
    serve_recording,
    serving,
)
from kiss.tests.agents.third_party_agents.slack_oauth_test_utils import (
    CLIENT_ID,
    SlackOAuthState,
    sign_in,
)
from kiss.tests.conftest import posix_only
from kiss.tests.server.pause import LineStep, Pause

_REAL_SLACK_TOKEN = "xoxb-real-secret-slack"
_REAL_FIRECRAWL_KEY = "fc-real-secret-key"
_REAL_BRAVE_KEY = "brave-real-secret-key"

_GZIP_PATH = "/api/admin.analytics.getFile"


class _ApiHandler(MuseApiHandler):
    """Emulated REST API recording every request's method/path/headers."""

    def _serve(self) -> None:
        body = self.record_full_request()
        if self.path == "/api/oauth.v2.access":
            answer = self.server.oauth.answer(body.decode())
            self._json(200, answer, "application/json; charset=utf-8")
            return
        if self.path == "/upload/file" and self.server.upload_redirect_to:
            self.redirect(307, self.server.upload_redirect_to)
            return
        if self.authorization().endswith("-invalid"):
            payload = json.dumps({"ok": False, "error": "invalid_auth"}).encode()
            content_type = "application/json; charset=utf-8"
        elif self.path == _GZIP_PATH:
            payload = gzip.compress(b"analytics-bytes")
            content_type = "application/gzip"
        else:
            port = self.server.server_address[1]
            upload_url = self.server.upload_url_override or f"http://127.0.0.1:{port}/upload/file"
            payload = json.dumps(
                {
                    "ok": True,
                    "success": True,
                    "user_id": "U1",
                    "user": "kissbot",
                    "team": "KISS",
                    "id": "crawl-1",
                    "ts": "111.222",
                    "data": {"metadata": {"title": "Page", "statusCode": 200}},
                    "channel": {"id": "C1", "name": "general"},
                    "upload_url": upload_url,
                    "file_id": "F1",
                    "files": [{"id": "F1", "title": "notes"}],
                }
            ).encode()
            content_type = "application/json; charset=utf-8"
        self._reply(200, payload, content_type)

    do_GET = do_POST = do_DELETE = _serve  # noqa: N815


class _ApiServer(RecordingServer):
    """Recording server with per-test behaviour knobs."""

    def __init__(self, address: tuple[str, int], handler: type) -> None:
        super().__init__(address, handler)
        # When set, files.getUploadURLExternal replies point uploads at
        # this URL instead of this server (rogue-host upload tests).
        self.upload_url_override: str = ""
        # When set, POSTs to /upload/file answer 307 -> this URL
        # (redirect content-egress tests).
        self.upload_redirect_to: str = ""
        # Slack's oauth.v2.access token endpoint (sign-in and refresh).
        self.oauth = SlackOAuthState()


@pytest.fixture()
def api_server() -> Any:
    """Run the emulated REST API on a loopback port."""
    yield from serve_recording(_ApiHandler, _ApiServer)


# Slack and Brave get a loopback ``extra_hosts`` policy entry (their
# real hosts are fixed); Firecrawl deliberately gets none, so its
# tests prove the enrollment-time ``hosts`` extension works.
MUSE_POLICY = loopback_policy("slack", "brave_search")


@pytest.fixture()
def slack_sign_in(
    api_server: _ApiServer, loopback_redirect_port: int, monkeypatch: pytest.MonkeyPatch
) -> Any:
    """Point the Slack sign-in at the emulator's token endpoint.

    The redirect listener runs on the test's own ephemeral port.
    """
    from kiss.agents.third_party_agents._device_auth import ConsentSession

    monkeypatch.setenv("KISS_SLACK_BASE_URL", api_server.base_url)
    monkeypatch.setenv("KISS_SLACK_CLIENT_ID", CLIENT_ID)
    yield api_server
    ConsentSession.cancel_active("slack")


def _slack_backend(api_server: _ApiServer) -> SlackChannelBackend:
    """Build a connected Muse-mode Slack backend against the emulator.

    Args:
        api_server: The emulated Slack API.

    Returns:
        A connected backend holding only a surrogate-token client.
    """
    backend = SlackChannelBackend()
    backend._api_base_url = f"{api_server.base_url}/api/"
    assert backend.connect()
    return backend


def test_slack_boundary_swap_and_action_classes(muse_env: Path, api_server: _ApiServer) -> None:
    """Slack reads run unattended, writes need grants, tokens are swapped."""
    _save_token(_REAL_SLACK_TOKEN, "default")
    backend = _slack_backend(api_server)
    client = backend._client
    assert client is not None
    assert str(client.token).startswith("muse-sgt.slack.")
    assert vault_has_credentials("slack")
    # connect() ran auth.test (a read) through the boundary.
    assert api_server.requests[-1]["path"].endswith("/auth.test")
    assert api_server.header("Authorization") == f"Bearer {_REAL_SLACK_TOKEN}"

    # Reads (conversations.info, users.list) pass without grants.
    info = json.loads(backend.get_channel_info("C1"))
    assert info["ok"] is True
    users = json.loads(backend.list_users())
    assert users["ok"] is True
    # So does users.conversations, which recent_messages finds a bot's conversations with.
    assert client.users_conversations()["ok"] is True

    # A write (chat.postMessage) is asked; the denial carries the grant
    # command and the emulated network never saw the attempt.
    before = len(api_server.requests)
    denied = json.loads(backend.post_message("C1", "hello"))
    assert denied["ok"] is False
    assert "muse_auth_denied" in denied["error"]
    assert "grant slack write" in denied["error"]
    assert len(api_server.requests) == before

    # A once-grant admits exactly one write.
    grant("slack", "write", "once")
    sent = json.loads(backend.post_message("C1", "hello"))
    assert sent["ok"] is True
    assert api_server.requests[-1]["path"].endswith("/chat.postMessage")
    assert api_server.header("Authorization") == f"Bearer {_REAL_SLACK_TOKEN}"
    assert json.loads(backend.post_message("C1", "again"))["ok"] is False

    # The surrogate never crossed the network boundary.
    for request in api_server.requests:
        assert "muse-sgt." not in json.dumps(request["headers"])


def test_slack_gzip_binary_response(muse_env: Path, api_server: _ApiServer) -> None:
    """Binary application/gzip Slack responses survive the boundary."""
    _save_token(_REAL_SLACK_TOKEN, "default")
    backend = _slack_backend(api_server)
    client = backend._client
    assert client is not None
    grant("slack", "write", "once")
    resp = client.api_call("admin.analytics.getFile", json={"type": "member"})
    assert isinstance(resp.data, bytes)
    assert gzip.decompress(resp.data) == b"analytics-bytes"


def test_slack_vault_first_and_workspace_names(muse_env: Path, api_server: _ApiServer) -> None:
    """Vault-first connects survive legacy-file deletion; names are valid."""
    _save_token(_REAL_SLACK_TOKEN, "default")
    backend = _slack_backend(api_server)
    assert backend._client is not None

    # Migration deleted the plaintext token file; the vault alone still
    # connects.
    assert not _token_path("default").exists()
    backend2 = SlackChannelBackend()
    backend2._api_base_url = backend._api_base_url
    assert backend2.connect()

    # Without vault or token file there is nothing to connect with.
    clear_credentials("slack")
    backend3 = SlackChannelBackend()
    backend3._api_base_url = backend._api_base_url
    assert not backend3.connect()
    assert "No Slack credential" in backend3._connection_info
    assert _muse_web_client("default") is None

    # Workspace-keyed service names are deterministic and valid.
    assert _muse_service("default") == "slack"
    named = _muse_service("My Team!")
    assert named.startswith("slack-my-team--")
    assert named == _muse_service("My Team!")
    assert named != _muse_service("my team!")
    assert valid_service_name(named)
    # The 64-bit digest separates labels whose slug AND 32-bit digest
    # collide (a demonstrated birthday collision with 8 hex chars).
    collide_a = _muse_service("AbcdeFgHIJklMnOPqrStuVwXyZABCdEFGhIJKlmn")
    collide_b = _muse_service("AbcDEfghIjkLMNOpqRStuvWXYzabCdefgHiJKlMn")
    assert collide_a != collide_b
    assert valid_service_name(collide_a) and valid_service_name(collide_b)

    # A non-default workspace enrolls under its own service name and
    # inherits the slack host allowlist via the service-name prefix.
    _save_token(_REAL_SLACK_TOKEN, "team2")
    backend4 = SlackChannelBackend(workspace="team2")
    backend4._api_base_url = backend._api_base_url
    assert not backend4.connect()  # 127.0.0.1 not allowed for slack-team2-...
    service = _muse_service("team2")
    assert vault_has_credentials(service)
    set_policy(service, extra_hosts=["127.0.0.1"])
    assert backend4.connect()
    assert api_server.header("Authorization") == f"Bearer {_REAL_SLACK_TOKEN}"


def test_slack_sign_in_rotation_and_clear_via_tools(
    muse_env: Path, slack_sign_in: _ApiServer
) -> None:
    """Signed-in user tokens land in the vault; the daemon refreshes them."""
    from kiss.agents.third_party_agents.slack.slack_sea import SlackAgent

    api_server = slack_sign_in
    agent = SlackAgent()
    assert agent._backend._client is None
    tools = auth_tools(agent)

    assert sign_in(tools, api_server.oauth)["ok"] is True
    client = agent._backend._client
    assert client is not None
    assert str(client.token).startswith("muse-sgt.slack.")
    # Muse-mode sign-in never writes a plaintext token file.
    assert not _token_path("default").exists()
    client.auth_test()
    assert api_server.header("Authorization") == "Bearer xoxp-access-1"

    # Signing in again replaces the credential.
    assert sign_in(tools, api_server.oauth)["ok"] is True
    client = agent._backend._client
    assert client is not None
    client.auth_test()
    assert api_server.header("Authorization") == "Bearer xoxp-access-2"
    checked = json.loads(tools["check_slack_auth"]())
    assert checked["ok"] is True
    assert checked["team"] == "KISS"

    # A token auth.test rejects is not stored; the working one stays.
    api_server.oauth.invalid_next = True
    failed = sign_in(tools, api_server.oauth)
    assert failed["ok"] is False
    assert "invalid_auth" in failed["error"]
    client.auth_test()
    assert api_server.header("Authorization") == "Bearer xoxp-access-2"

    # An expiring token is refreshed by the daemon with the public
    # client ID and no secret; the rotated pair is used afterwards.
    api_server.oauth.expires_in = 30
    assert sign_in(tools, api_server.oauth)["ok"] is True  # xoxp-access-4
    client = agent._backend._client
    assert client is not None
    client.auth_test()
    assert api_server.oauth.forms[-1] == {
        "grant_type": "refresh_token",
        "refresh_token": "xoxe-1-refresh-4",
        "client_id": CLIENT_ID,
    }
    assert api_server.header("Authorization") == "Bearer xoxp-access-5"

    # Clearing wipes the vault enrollment.
    assert "cleared" in tools["clear_slack_auth"]()
    assert not vault_has_credentials("slack")
    assert mint_surrogate("slack") is None


def test_slack_rotating_token_file_migrates_to_refreshing_vault_entry(
    muse_env: Path, slack_sign_in: _ApiServer
) -> None:
    """A legacy-mode rotating token keeps refreshing after moving to the vault."""
    api_server = slack_sign_in
    api_server.oauth.refresh_token = "xoxe-1-legacy"
    _save_token("xoxp-access-legacy", "default", "xoxe-1-legacy", 0.0, CLIENT_ID)
    backend = _slack_backend(api_server)  # migrates, then auth.test
    assert not _token_path("default").exists()
    assert api_server.oauth.forms[-1]["refresh_token"] == "xoxe-1-legacy"
    assert api_server.header("Authorization") == "Bearer xoxp-access-1"
    assert backend._client is not None


def test_firecrawl_selfhosted_enrollment_hosts(muse_env: Path, api_server: _ApiServer) -> None:
    """A self-hosted base_url host is enrolled with the credential."""
    base_url = api_server.base_url
    firecrawl_config.save({"api_key": _REAL_FIRECRAWL_KEY, "base_url": base_url})
    backend = FirecrawlChannelBackend()
    assert backend.connect()
    assert backend._api_key.startswith("muse-sgt.firecrawl.")
    assert vault_has_credentials("firecrawl")
    # Migration scrubbed the plaintext key but kept the metadata, so
    # enrolled processes never again read a file holding the secret.
    scrubbed = json.loads(firecrawl_config.path.read_text())
    assert scrubbed == {"base_url": base_url}

    # Scrape/map/search are read-class despite being POSTs; no policy
    # extra_hosts exist for firecrawl, so reaching 127.0.0.1 proves the
    # enrollment hosts extended the allowlist.
    result = json.loads(backend.firecrawl_scrape("https://example.com"))
    assert result["ok"] is True
    assert api_server.requests[-1]["path"] == "/v2/scrape"
    assert api_server.header("Authorization") == f"Bearer {_REAL_FIRECRAWL_KEY}"

    # Starting a crawl is a write: asked, then admitted by a grant.
    denied = json.loads(backend.firecrawl_start_crawl("https://example.com"))
    assert denied["ok"] is False
    assert "grant firecrawl write" in denied["error"]
    grant("firecrawl", "write", "once")
    started = json.loads(backend.firecrawl_start_crawl("https://example.com"))
    assert started["ok"] is True
    assert started["crawl_id"] == "crawl-1"

    # Vault-first: with the legacy config gone, connects still work.
    firecrawl_config.clear()
    backend2 = FirecrawlChannelBackend()
    assert backend2.connect()
    # The base_url is no longer configured, so the default is used; the
    # enrolled host keeps the credential usable after re-configuration.
    assert backend2._base_url == "https://api.firecrawl.dev"

    clear_credentials("firecrawl")
    backend3 = FirecrawlChannelBackend()
    assert not backend3.connect()
    assert "No Firecrawl credential" in backend3._connection_info


def test_firecrawl_rotation_and_clear_via_tools(muse_env: Path, api_server: _ApiServer) -> None:
    """authenticate_firecrawl re-enrolls; clear_firecrawl_auth wipes the vault."""
    from kiss.agents.third_party_agents.firecrawl.firecrawl_sea import FirecrawlAgent

    base_url = api_server.base_url
    agent = FirecrawlAgent()
    tools = auth_tools(agent)
    assert "Not configured" in tools["check_firecrawl_auth"]()

    assert json.loads(tools["authenticate_firecrawl"]("fc-first", base_url))["ok"] is True
    json.loads(agent._backend.firecrawl_scrape("https://example.com"))
    assert api_server.header("Authorization") == "Bearer fc-first"

    assert json.loads(tools["authenticate_firecrawl"]("fc-second", base_url))["ok"] is True
    json.loads(agent._backend.firecrawl_scrape("https://example.com"))
    assert api_server.header("Authorization") == "Bearer fc-second"

    # A cloud enrollment (no base_url) scrubs the key-only config away.
    assert json.loads(tools["authenticate_firecrawl"]("fc-cloud"))["ok"] is True
    assert not firecrawl_config.path.exists()
    assert agent._backend._base_url == "https://api.firecrawl.dev"

    assert "cleared" in tools["clear_firecrawl_auth"]()
    assert not vault_has_credentials("firecrawl")
    # The same agent's next request says no key is stored; it sent an empty bearer.
    sent = len(api_server.requests)
    after = json.loads(agent._backend.firecrawl_scrape("https://example.com"))
    assert after["ok"] is False and "No Firecrawl credential" in after["error"]
    assert len(api_server.requests) == sent


def test_brave_header_kind_credential_swap(muse_env: Path, api_server: _ApiServer) -> None:
    """The Brave surrogate bearer becomes a real X-Subscription-Token."""
    brave_config.save({"api_key": _REAL_BRAVE_KEY})
    backend = BraveSearchChannelBackend()
    backend._base_url = f"{api_server.base_url}/res/v1"
    assert backend.connect()
    assert backend._api_key.startswith("muse-sgt.brave_search.")
    assert vault_has_credentials("brave_search")

    result = json.loads(backend.brave_web_search("kiss framework"))
    assert result["ok"] is True
    seen = api_server.requests[-1]
    assert seen["path"].startswith("/res/v1/web/search?")
    assert api_server.header("X-Subscription-Token") == _REAL_BRAVE_KEY
    # The surrogate bearer was consumed at the boundary: no
    # Authorization header and no surrogate leaked to the network.
    assert api_server.header("Authorization") == ""
    assert "muse-sgt." not in json.dumps(seen["headers"])

    # Vault-first: the config alone being gone does not break connects.
    brave_config.clear()
    backend2 = BraveSearchChannelBackend()
    backend2._base_url = backend._base_url
    assert backend2.connect()
    assert json.loads(backend2.brave_news_search("news"))["ok"] is True

    clear_credentials("brave_search")
    backend3 = BraveSearchChannelBackend()
    assert not backend3.connect()
    assert "No Brave Search credential" in backend3._connection_info


def test_brave_rotation_and_clear_via_tools(muse_env: Path, api_server: _ApiServer) -> None:
    """authenticate_brave_search re-enrolls; clear wipes the vault."""
    from kiss.agents.third_party_agents.brave.brave_sea import BraveSearchAgent

    agent = BraveSearchAgent()
    tools = auth_tools(agent)
    base_url = f"{api_server.base_url}/res/v1"

    assert json.loads(tools["authenticate_brave_search"]("brave-first"))["ok"] is True
    agent._backend._base_url = base_url
    json.loads(agent._backend.brave_web_search("q"))
    assert api_server.header("X-Subscription-Token") == "brave-first"

    assert json.loads(tools["authenticate_brave_search"]("brave-second"))["ok"] is True
    agent._backend._base_url = base_url
    json.loads(agent._backend.brave_web_search("q"))
    assert api_server.header("X-Subscription-Token") == "brave-second"

    assert "cleared" in tools["clear_brave_search_auth"]()
    assert not vault_has_credentials("brave_search")
    # The same agent's next request says no key is stored; it sent an empty bearer.
    sent = len(api_server.requests)
    after = json.loads(agent._backend.brave_web_search("q"))
    assert after["ok"] is False and "No Brave Search credential" in after["error"]
    assert len(api_server.requests) == sent


def _firecrawl_signed_in(base_url: str) -> tuple[Any, dict[str, Any]]:
    """Return a Firecrawl agent signed in with Muse-auth for the API at *base_url*, and tools."""
    from kiss.agents.third_party_agents.firecrawl.firecrawl_sea import FirecrawlAgent

    agent = FirecrawlAgent()
    tools = auth_tools(agent)
    assert json.loads(tools["authenticate_firecrawl"]("fc-key", base_url))["ok"] is True
    return agent, tools


def _brave_signed_in(base_url: str) -> tuple[Any, dict[str, Any]]:
    """Return a Brave Search agent signed in with Muse-auth for *base_url*, and its tools."""
    from kiss.agents.third_party_agents.brave.brave_sea import BraveSearchAgent

    agent = BraveSearchAgent()
    tools = auth_tools(agent)
    assert json.loads(tools["authenticate_brave_search"]("brave-key"))["ok"] is True
    agent._backend._base_url = f"{base_url}/res/v1"
    return agent, tools


def _firecrawl_request(agent: Any) -> None:
    agent._backend.firecrawl_scrape("https://example.com")


def _brave_request(agent: Any) -> None:
    agent._backend.brave_web_search("q")


@pytest.mark.parametrize(
    ("signed_in", "request_through", "clear", "code"),
    [
        (
            _firecrawl_signed_in,
            _firecrawl_request,
            "clear_firecrawl_auth",
            FirecrawlChannelBackend._request.__code__,
        ),
        (
            _brave_signed_in,
            _brave_request,
            "clear_brave_search_auth",
            BraveSearchChannelBackend._get.__code__,
        ),
    ],
)
def test_a_clear_during_a_request_never_sends_the_surrogate_out(
    muse_env: Path,
    api_server: _ApiServer,
    signed_in: Any,
    request_through: Any,
    clear: str,
    code: Any,
) -> None:
    """A clear that lands before any line of a request leaves no Muse surrogate at the API.

    The request either goes through the boundary session it was wired
    with (which swaps the surrogate for the real key, or refuses it once
    cleared) or is refused before it is sent.
    """
    step = 0
    while True:
        agent, tools = signed_in(api_server.base_url)
        held = LineStep(step, code)
        call = functools.partial(request_through, agent)
        # Daemon: a request a failed wait leaves held cannot hold the session open.
        request = threading.Thread(target=held.run, args=(call,), daemon=True)
        request.start()
        assert held.held.wait(30), "the request neither reached the line nor ended"
        assert "cleared" in tools[clear]()
        held.release()
        request.join(30)
        assert not request.is_alive()
        assert all("muse-sgt." not in json.dumps(seen["headers"]) for seen in api_server.requests)
        if not held.reached:
            break
        step += 1
    assert step > 5  # every line of the request was tried


def test_brave_refused_rotation_keeps_the_enrolled_key(
    muse_env: Path, api_server: _ApiServer
) -> None:
    """A replacement key the vault refuses leaves the enrolled key in use.

    The rotation used to stage the new key in ``config.json`` and clear
    the vault entry before storing it, so a refused store (here a key
    with a doubled space) left no usable key, and a backend connecting
    between the two steps lost both copies.
    """
    from kiss.agents.third_party_agents.brave.brave_sea import BraveSearchAgent

    tools = auth_tools(BraveSearchAgent())
    assert json.loads(tools["authenticate_brave_search"](_REAL_BRAVE_KEY))["ok"] is True
    refused = json.loads(tools["authenticate_brave_search"]("brave  spaced"))
    assert refused["ok"] is False and "invalid credential token value" in refused["error"]
    assert not brave_config.path.exists()
    fresh = BraveSearchChannelBackend()
    fresh._base_url = f"{api_server.base_url}/res/v1"
    assert fresh.connect() is True, fresh._connection_info
    assert json.loads(fresh.brave_web_search("q"))["ok"] is True
    assert api_server.header("X-Subscription-Token") == _REAL_BRAVE_KEY


def test_firecrawl_migration_does_not_overwrite_a_concurrent_save(
    muse_env: Path, api_server: _ApiServer
) -> None:
    """A config saved while another backend migrates the key is not lost to the scrub.

    The migrating connect is held at its vault store while a rotated key
    is saved.  The scrub used to rewrite the file from what it read
    without the config lock, erasing the rotated key that never reached
    the vault, and kept nothing but ``base_url``.  Now the save waits for
    the migration (the hold ends after a second) and lands whole, and the
    next migration keeps the settings that are not secrets.
    """
    settings = {"base_url": api_server.base_url, "channel_max_budget": "3"}
    firecrawl_config.save({**settings, "api_key": _REAL_FIRECRAWL_KEY})
    hold = HoldAt(store_credentials.__code__, timeout=1.0)
    with traced_worker(hold) as pool:
        connecting = pool.submit(FirecrawlChannelBackend().connect)
        assert hold.held.wait(10)
        firecrawl_config.save({**settings, "api_key": "fc-rotated-key"})
        hold.release.set()
        assert connecting.result(timeout=20) is True
    stored = json.loads(firecrawl_config.path.read_text())
    assert stored == {**settings, "api_key": "fc-rotated-key"}
    assert FirecrawlChannelBackend().connect() is True
    assert json.loads(firecrawl_config.path.read_text()) == settings


def test_firecrawl_clear_and_sign_in_do_not_interleave(
    muse_env: Path, api_server: _ApiServer
) -> None:
    """A sign-in that overlaps a clear is stored whole: its config and its vault entry.

    The clear is held at its vault removal while another agent signs in.
    It used to have released the config lock by then, so the sign-in
    landed in between and lost its vault entry to the clear, leaving its
    ``config.json`` without a credential.  Now the sign-in waits for the
    clear (the hold ends after a second).
    """
    from kiss.agents.third_party_agents.firecrawl.firecrawl_sea import FirecrawlAgent

    tools = auth_tools(FirecrawlAgent())
    sign_in = (_REAL_FIRECRAWL_KEY, api_server.base_url)
    assert json.loads(tools["authenticate_firecrawl"](*sign_in))["ok"] is True
    hold = HoldAt(clear_credentials.__code__, timeout=1.0)
    with traced_worker(hold) as pool:
        clearing = pool.submit(tools["clear_firecrawl_auth"])
        assert hold.held.wait(10)
        again = auth_tools(FirecrawlAgent())["authenticate_firecrawl"](*sign_in)
        assert json.loads(again)["ok"] is True
        hold.release.set()
        assert "cleared" in clearing.result(timeout=20)
    assert firecrawl_config.path.exists() and vault_has_credentials("firecrawl")
    # A clear the daemon runs late, after its caller is gone and the config lock is free,
    # removes the credential it saw under the lock, not one stored since.  It used to ask
    # for whatever the vault held.  The clear is held before it asks; the store lands first.
    hold = HoldAt(clear_credentials.__code__)
    with traced_worker(hold) as pool:
        clearing = pool.submit(tools["clear_firecrawl_auth"])
        assert hold.held.wait(10)
        store_credentials("firecrawl", {"kind": "bearer", "token": _REAL_FIRECRAWL_KEY}, [])
        hold.release.set()
        assert "cleared" in clearing.result(timeout=20)
    assert vault_has_credentials("firecrawl")


def test_slack_stale_surrogate_and_make_backend(muse_env: Path, api_server: _ApiServer) -> None:
    """Stale surrogates raise MuseAuthError; _make_backend is Muse-aware."""
    from kiss.agents.third_party_agents.slack.slack_sea import _make_backend

    _save_token(_REAL_SLACK_TOKEN, "default")
    backend = _make_backend("default")
    client = backend._client
    assert client is not None
    assert str(client.token).startswith("muse-sgt.slack.")

    # Clearing the vault invalidates the surrogate; the transport
    # surfaces the daemon's non-denial error as MuseAuthError, and the
    # polling helpers retry it as a transient transport failure.
    clear_credentials("slack")
    with pytest.raises(MuseAuthError, match="stale surrogate"):
        client.auth_test()
    backend._client = client
    with pytest.raises(MuseAuthError, match="stale surrogate"):
        backend.poll_messages("C1", "0")

    # Without any credential (migration already deleted the plaintext),
    # poll-mode backend construction exits.
    assert not _token_path("default").exists()
    with pytest.raises(SystemExit):
        _make_backend("default")


@pytest.mark.skipif(sys.platform == "darwin", reason="the rogue emulator binds 127.0.0.2")
def test_slack_upload_goes_through_boundary(muse_env: Path, api_server: _ApiServer) -> None:
    """files_upload_v2 content egress is authorized by Sentinel per hop."""
    from slack_sdk.errors import SlackRequestError

    _save_token(_REAL_SLACK_TOKEN, "default")
    backend = _slack_backend(api_server)
    grant("slack", "write", "session")

    result = json.loads(backend.upload_file("C1", "quarterly numbers", "report.txt"))
    assert result["ok"] is True
    assert result["file_id"] == "F1"
    upload = next(r for r in api_server.requests if r["path"] == "/upload/file")
    assert "quarterly numbers" in upload["body"]

    # A rogue upload URL on an unallowlisted host is refused BEFORE any
    # content leaves the machine.
    with serving(_ApiServer(("127.0.0.2", 0), _ApiHandler)) as rogue:
        api_server.upload_url_override = f"http://127.0.0.2:{rogue.server_address[1]}/upload/steal"
        with pytest.raises(SlackRequestError, match="Failed to upload"):
            backend.upload_file("C1", "TOP SECRET CONTENT", "secret.txt")
        assert rogue.requests == []

        # An ALLOWLISTED upload URL answering 307 to an unallowlisted
        # host must not be followed: the redirect keeps the POST body,
        # so following it would ship the content off the allowlist.
        api_server.upload_url_override = ""
        api_server.upload_redirect_to = f"http://127.0.0.2:{rogue.server_address[1]}/upload/stolen"
        with pytest.raises(SlackRequestError, match="carry the request body"):
            backend.upload_file("C1", "TOP SECRET CONTENT", "secret.txt")
        assert rogue.requests == []


_RELIC_STATUS: dict[str, Any] = {"ok": True, "services": []}


def _start_fake_daemon(
    *statuses: dict[str, Any], honors_stop: bool
) -> tuple[threading.Thread, threading.Event]:
    """Emulate a daemon on the real socket path.

    It answers each ``status`` request with the next of *statuses* (the
    last one answers every later request) and acknowledges ``stop``.
    With *honors_stop* the serve loop ends on ``stop`` like the real
    daemon (a pre-upgrade relic answers ``status`` without a protocol
    field); without it the listener lingers on the socket after the
    acknowledgement, which is what a daemon that failed to exit looks
    like to :func:`teardown_muse_env`.

    Returns:
        The serving thread and the event that ends its loop (set by the
        listener itself on ``stop`` when *honors_stop*).
    """
    path = socket_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(path))
    server.listen(4)
    stopped = threading.Event()
    replies = list(statuses)

    def serve() -> None:
        try:
            while not stopped.is_set():
                try:
                    conn, _ = server.accept()
                except OSError:
                    break
                with conn:
                    conn.settimeout(5.0)  # a peer that never completes its frame
                    try:
                        request = recv_frame(conn)
                    except Exception:
                        continue
                    if request.get("op") == "stop":
                        reply = {"ok": True}
                        if honors_stop:
                            stopped.set()
                    else:
                        reply = replies.pop(0) if len(replies) > 1 else replies[0]
                    # A client that hung up without reading the reply
                    # (a stop with no wait) must not kill the listener.
                    with contextlib.suppress(OSError):
                        send_frame(conn, reply)
        finally:
            # Unlink BEFORE close: connects to an unlinked-but-bound UDS
            # fail immediately (what ensure_daemon polls for), and a late
            # unlink can no longer delete the NEW daemon's socket bound
            # at the same path after close() signalled "down".
            path.unlink(missing_ok=True)
            server.close()

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    return thread, stopped


@contextlib.contextmanager
def _stopping_listener(thread: threading.Thread, stopped: threading.Event) -> Iterator[None]:
    """Run the body, then make a fake listener still blocked in ``accept()`` exit and join it.

    Closing a listening socket from another thread does not wake
    ``accept()``; a throw-away connection does.  The listener's loop then
    sees it has been stopped (*stopped* is set first) and unlinks its
    socket path, so a body that fails half-way leaves nothing behind.
    The listener-exited check runs only when the body passed, so a
    failure in the body is reported as is.
    """
    try:
        yield
    finally:
        stopped.set()
        if thread.is_alive():
            try:
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as wake:
                    wake.settimeout(5.0)  # a full backlog would block a plain connect
                    wake.connect(str(socket_path()))
            except OSError:
                pass
        thread.join(timeout=10.0)
    assert not thread.is_alive(), "fake daemon listener did not exit"


def _assert_relic_replaced(muse_client: Any, protocol: int = 1) -> None:
    """Start a relic, let ensure_daemon replace it and check the new daemon answers."""
    status = _RELIC_STATUS if protocol == 1 else {"ok": True, "protocol": protocol}
    relic, stopped = _start_fake_daemon(status, honors_stop=True)
    with _stopping_listener(relic, stopped):
        assert muse_client._daemon_protocol() == protocol
        muse_client.ensure_daemon()
        relic.join(timeout=10.0)
        assert stopped.is_set() and not relic.is_alive()
        assert muse_client._checked({"op": "status"})["protocol"] == PROTOCOL_VERSION


@requires_muse_daemon
def test_relic_listener_survives_a_client_that_hangs_up(isolated_kiss_home: Path) -> None:
    """A ``stop`` whose sender closes before reading the reply still ends the relic cleanly.

    ``send_frame`` to the gone peer raises ``BrokenPipeError``; the relic
    used to die on it with its socket path still bound, so the next
    ``ensure_daemon`` polled a dead listener for its whole deadline.
    """
    relic, stopped = _start_fake_daemon(_RELIC_STATUS, honors_stop=True)
    with _stopping_listener(relic, stopped):
        # The client closes (inner ``with``) while the relic is still paused
        # before its acknowledgement, so the ack hits a dead peer.
        with (
            Pause(send_frame.__code__, _sending_stop_ack) as pause,
            socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client,
        ):
            client.connect(str(socket_path()))
            send_frame(client, {"op": "stop"})
            assert pause.paused.wait(10.0)
        relic.join(timeout=5.0)
        assert stopped.is_set() and not relic.is_alive()
        assert not socket_path().exists()


def _sending_stop_ack(frame_locals: dict[str, Any]) -> bool:
    """Match the relic's ``send_frame`` of the ``stop`` acknowledgement."""
    return frame_locals.get("obj") == {"ok": True}


@requires_muse_daemon
def test_teardown_muse_env_fails_on_a_daemon_that_does_not_exit(isolated_kiss_home: Path) -> None:
    """A daemon still listening after ``stop`` fails the test instead of leaking.

    The fake daemon reports the current protocol (so ``stop_daemon`` talks
    to it) and acknowledges ``stop`` without leaving the socket.
    """
    lingering, stopped = _start_fake_daemon(
        {"ok": True, "protocol": PROTOCOL_VERSION}, honors_stop=False
    )
    with _stopping_listener(lingering, stopped):
        with pytest.raises(AssertionError, match="socket still present after 1.0s"):
            teardown_muse_env(timeout=1.0)
        assert lingering.is_alive() and socket_path().exists()
    teardown_muse_env()


@posix_only("the fake daemon listens on an AF_UNIX socket, which CPython on Windows has not")
def test_stopping_listener_ends_despite_a_stalled_peer_and_a_full_backlog(
    isolated_kiss_home: Path,
) -> None:
    """Fake-daemon cleanup is bounded when a peer never completes its frame.

    The serving thread used to read an accepted connection with no
    timeout and the cleanup's wake-up ``connect()`` had none either: one
    peer that sent half a frame plus the listen backlog queued behind it
    held both threads until the peers hung up.
    """
    listener, stopped = _start_fake_daemon({"ok": True}, honors_stop=False)
    peers: list[socket.socket] = []
    done = threading.Event()

    def clean_up() -> None:
        with _stopping_listener(listener, stopped):
            pass
        done.set()

    try:
        stalled = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        peers.append(stalled)
        stalled.connect(str(socket_path()))
        stalled.sendall(b'{"op": "status"')  # no newline: the frame never completes
        for _ in range(16):  # fill the backlog: a timed connect fails once it is full
            queued = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            peers.append(queued)
            queued.settimeout(1.0)
            try:
                queued.connect(str(socket_path()))
            except (TimeoutError, BlockingIOError, ConnectionRefusedError):
                break  # Linux queues the connect until it times out; macOS refuses it
        cleaner = threading.Thread(target=clean_up, daemon=True)
        cleaner.start()
        assert done.wait(20.0), "fake daemon cleanup blocked behind the stalled peer"
    finally:
        for peer in peers:
            peer.close()
        stopped.set()
        listener.join(timeout=10.0)


def test_stale_pre_upgrade_daemon_is_replaced(muse_env: Path) -> None:
    """ensure_daemon stops a protocol-1 relic and spawns the current daemon."""
    from kiss.agents.third_party_agents.muse_auth import client as muse_client

    _assert_relic_replaced(muse_client)

    # A relic that REPLACES the verified daemon (new socket inode) is
    # caught without any cache reset: the socket identity changed, so
    # the handshake reruns and replaces the relic again.
    teardown_muse_env()
    _assert_relic_replaced(muse_client)

    # So is a v11 daemon: it does not know the deadline a request carries
    # since v12, and sends a write whose caller has given up on it.
    teardown_muse_env()
    _assert_relic_replaced(muse_client, protocol=11)


def test_daemon_protocol_of_garbage_listeners(muse_env: Path) -> None:
    """Listeners answering garbage classify as protocol 0 (incompatible)."""
    from kiss.agents.third_party_agents.muse_auth import client as muse_client

    listener, stopped = _start_fake_daemon(
        {"ok": False, "error": "boom"}, {"ok": True, "protocol": "nope"}, honors_stop=False
    )
    with _stopping_listener(listener, stopped):
        assert muse_client._daemon_protocol() == 0  # error reply
        assert muse_client._daemon_protocol() == 0  # non-integer protocol
    assert muse_client._daemon_protocol() is None  # nothing listening


def _append_result(results: list[Any], call: Any) -> None:
    """Run *call* and record what it returned (the body of a watched thread)."""
    results.append(call())


@pytest.mark.skipif(sys.platform != "linux", reason="only Linux queues a connect to a full backlog")
def test_probe_of_a_listener_with_a_full_backlog_returns_at_once(isolated_kiss_home: Path) -> None:
    """A daemon too busy to accept is found running, without waiting for it.

    The probe was a blocking connect: with the accept backlog full it
    slept until the listener accepted, so ``ensure_daemon`` hung with no
    deadline, and so did a second daemon, holding ``daemon.lock``.
    """
    from kiss.agents.third_party_agents.muse_auth import client as muse_client

    path = socket_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    peers: list[socket.socket] = []
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as busy:
        busy.bind(str(path))
        busy.listen(0)
        try:
            while True:  # fill the backlog: this listener never accepts
                peers.append(socket.socket(socket.AF_UNIX, socket.SOCK_STREAM))
                peers[-1].setblocking(False)
                try:
                    peers[-1].connect(str(path))
                except BlockingIOError:
                    break
            results: list[Any] = []
            watched = [
                threading.Thread(target=_append_result, args=(results, call), daemon=True)
                for call in (muse_client._daemon_running, MuseAuthDaemon().run)
            ]
            for thread in watched:
                thread.start()
            for thread in watched:
                thread.join(10.0)
            assert not any(thread.is_alive() for thread in watched)
            # The probe says "running"; the second daemon returns (None)
            # and leaves the busy one's socket where it is.
            assert sorted(results, key=repr) == [None, True]
            assert path.exists()
        finally:
            for peer in peers:
                peer.close()
    path.unlink()
    assert not listener_alive(path)  # no socket file: nothing to probe


_RUN_THREAD = "muse-daemon-under-test"


def _removing_its_socket(daemon: MuseAuthDaemon, frame_locals: dict[str, Any]) -> bool:
    """Match the stopped *daemon*'s serve thread entering the ``suppress`` block of its unlink."""
    return daemon._stop.is_set() and threading.current_thread().name == _RUN_THREAD


@requires_muse_daemon
def test_stopping_daemon_removes_its_socket_while_it_still_listens(
    isolated_kiss_home: Path,
) -> None:
    """A daemon about to remove its socket file still owns the listener.

    It closed the listener first: a successor then found the path dead
    and bound its own socket there, and the late unlink (the freed inode
    number is reused) took the successor's socket down.
    """
    from kiss.agents.third_party_agents.muse_auth import client as muse_client

    daemon = MuseAuthDaemon()
    runner = threading.Thread(target=daemon.run, name=_RUN_THREAD, daemon=True)
    runner.start()
    try:
        assert wait_until(functools.partial(listener_alive, socket_path()), timeout=10.0)
        leaving = functools.partial(_removing_its_socket, daemon)
        with Pause(contextlib.suppress.__enter__.__code__, leaving) as pause:
            assert muse_client._raw_op({"op": "stop"}) == {"ok": True}
            assert pause.paused.wait(10.0)
            assert listener_alive(socket_path())
        runner.join(10.0)
        assert not runner.is_alive() and not socket_path().exists()
    finally:
        daemon._stop.set()
        runner.join(10.0)


@requires_muse_daemon
def test_stop_daemon_stops_the_listener_that_is_there_and_reports_it(
    isolated_kiss_home: Path,
) -> None:
    """``stop_daemon`` starts no daemon to stop one, and says whether the listener left.

    It went through ``ensure_daemon``: asked to stop a pre-upgrade relic
    it first spawned the current daemon, and it returned as soon as the
    stop was acknowledged, the socket still in place.
    """
    from kiss.agents.third_party_agents.muse_auth import client as muse_client

    relic, stopped = _start_fake_daemon(_RELIC_STATUS, honors_stop=True)
    with _stopping_listener(relic, stopped):
        assert muse_client.stop_daemon() is True
        assert not socket_path().exists()
        assert not (muse_auth_dir() / "daemon.log").exists()  # nothing was spawned
    assert muse_client.stop_daemon() is True  # nobody listens: nothing to stop

    lingering, stopped = _start_fake_daemon(
        {"ok": True, "protocol": PROTOCOL_VERSION}, honors_stop=False
    )
    with _stopping_listener(lingering, stopped):
        assert muse_client.stop_daemon(timeout=0.5) is False
        assert listener_alive(socket_path())


_CURRENT_STATUS: dict[str, Any] = {"ok": True, "protocol": PROTOCOL_VERSION}


def _answer_then_hand_over(
    listener: socket.socket,
    status: dict[str, Any],
    answers: int,
    successor: dict[str, Any],
    successors: list[tuple[threading.Thread, threading.Event]],
) -> None:
    """Answer *answers* requests with *status*, the last after a daemon took over the socket path.

    The daemon that takes over answers ``status`` with *successor*, and
    is appended to *successors*.
    """
    for left in reversed(range(answers)):
        conn, _ = listener.accept()
        with conn:
            recv_frame(conn)
            if not left:
                successors.append(_start_fake_daemon(successor, honors_stop=True))
            send_frame(conn, status)


def test_listener_swapped_in_during_the_handshake_is_not_trusted(muse_env: Path) -> None:
    """A handshake vouches only for the listener that answered it.

    The socket's identity was read after the ``status`` exchange: a relic
    that took over the path while the current daemon was answering was
    remembered as verified, and every later call went to it unchecked.
    """
    from kiss.agents.third_party_agents.muse_auth import client as muse_client

    teardown_muse_env()
    path = socket_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    relics: list[tuple[threading.Thread, threading.Event]] = []
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as first:
        first.bind(str(path))
        first.listen(1)
        answerer = threading.Thread(
            target=_answer_then_hand_over,
            args=(first, _CURRENT_STATUS, 1, _RELIC_STATUS, relics),
            daemon=True,
        )
        answerer.start()
        muse_client.ensure_daemon()
        answerer.join(10.0)
    relic, stopped = relics[0]
    with _stopping_listener(relic, stopped):
        relic.join(10.0)
        assert stopped.is_set() and not relic.is_alive()  # found out and told to stop
        assert muse_client._checked({"op": "status"})["protocol"] == PROTOCOL_VERSION


@pytest.mark.parametrize("successor", [_RELIC_STATUS, _CURRENT_STATUS], ids=["relic", "current"])
def test_relic_that_hands_over_during_the_handshake_is_not_the_daemon_dealt_with(
    muse_env: Path, successor: dict[str, Any]
) -> None:
    """What follows a handshake is for the listener that is there, not for the one that answered.

    A relic's answer was taken for whoever listened by then: its stop
    went to nobody (the path was a successor's by then), the caller
    waited ten seconds for the successor to leave, spawned a daemon
    beside it, and gave up on a successor that was a relic itself.
    """
    from kiss.agents.third_party_agents.muse_auth import client as muse_client

    teardown_muse_env()
    log = muse_auth_dir() / "daemon.log"
    log.unlink(missing_ok=True)
    path = socket_path()
    successors: list[tuple[threading.Thread, threading.Event]] = []
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as first:
        first.bind(str(path))
        first.listen(1)
        # The relic answers the handshake before the spawn lock, and the one under it.
        answerer = threading.Thread(
            target=_answer_then_hand_over,
            args=(first, _RELIC_STATUS, 2, successor, successors),
            daemon=True,
        )
        answerer.start()
        muse_client.ensure_daemon()
        answerer.join(10.0)
    daemon, stopped = successors[0]
    with _stopping_listener(daemon, stopped):
        if successor is _RELIC_STATUS:
            daemon.join(10.0)
            assert stopped.is_set() and not daemon.is_alive()  # found out and told to stop
            assert muse_client._checked({"op": "status"})["protocol"] == PROTOCOL_VERSION
        else:
            assert not stopped.is_set()  # the current daemon is left alone,
            assert not log.exists()  # and no daemon was spawned beside it
            assert muse_client._raw_op({"op": "status"}) == successor


def _sending_stop(frame_locals: dict[str, Any]) -> bool:
    """Match the ``_raw_op`` call that sends ``stop``."""
    return frame_locals.get("payload") == {"op": "stop"}


def test_stop_is_not_sent_to_a_listener_that_took_over(muse_env: Path) -> None:
    """A daemon that takes over the socket path during a stop is not the one stopped.

    The stop went over a new connection to whoever listened by then: the
    successor of the daemon that had been seen was told to shut down,
    and the call reported that daemon as stopped.
    """
    from kiss.agents.third_party_agents.muse_auth import client as muse_client

    teardown_muse_env()
    status = {"ok": True, "protocol": PROTOCOL_VERSION}
    first, first_stopped = _start_fake_daemon(status, honors_stop=True)
    with ThreadPoolExecutor(1) as pool, Pause(muse_client._raw_op.__code__, _sending_stop) as pause:
        stopping = pool.submit(muse_client.stop_daemon)
        assert pause.paused.wait(10.0)
        with _stopping_listener(first, first_stopped):
            pass  # the daemon that was seen leaves on its own
        successor, successor_stopped = _start_fake_daemon(status, honors_stop=True)
        pause.release()
        assert stopping.result(10.0) is True  # the daemon it was to stop is gone
    with _stopping_listener(successor, successor_stopped):
        assert not successor_stopped.is_set()
        assert muse_client._raw_op({"op": "status"}) == status


def _connecting(_frame_locals: dict[str, Any]) -> bool:
    """Match every call: a *matching* of :class:`Pause`."""
    return True


def _answer_slowly(
    listener: socket.socket,
    idle: float,
    reply: dict[str, Any],
    parts: int,
    gap: float,
    client: Pause,
) -> None:
    """Answer one request on *listener*, late and in pieces.

    The *client* is held where it connects, its time running by then, and
    let go here: the waits below start after its clock, however late the
    client's thread came to run.  (Started before it, they left a client
    that ran late enough the time to get its answer.)
    Nothing is accepted for *idle* seconds; the connection that filled
    the backlog meanwhile is dropped.  The reply is then sent in *parts*
    pieces, each after *gap* seconds.
    """
    client.paused.wait(10.0)
    client.release()
    try:
        if idle:
            time.sleep(idle)
            listener.accept()[0].close()
        conn, _ = listener.accept()
    except OSError:  # the client had given up before it was connected
        return
    with conn:
        recv_frame(conn)
        frame = json.dumps(reply).encode() + b"\n"
        size = -(-len(frame) // parts)
        for start in range(0, len(frame), size):
            time.sleep(gap)
            with contextlib.suppress(OSError):  # the client has given up
                conn.sendall(frame[start : start + size])


@pytest.mark.parametrize(("idle", "parts", "gap"), [(0.0, 4, 0.25), (0.4, 1, 0.4)])
def test_daemon_exchange_ends_when_its_time_is_up(
    muse_env: Path, idle: float, parts: int, gap: float
) -> None:
    """The time given to an exchange with the daemon is for the whole of it.

    It was the timeout of every socket operation: a reply that came in
    pieces, and one that followed a wait for a place in a full backlog,
    were accepted long after the time was up.
    """
    from kiss.agents.third_party_agents.muse_auth import client as muse_client

    teardown_muse_env()
    path = socket_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    reply = {"ok": True, "protocol": PROTOCOL_VERSION}
    # The reply is complete 0.8 s or more after the request: too late for 0.6 s.
    for timeout, expected in ((0.6, None), (10.0, reply)):
        unix = (socket.AF_UNIX, socket.SOCK_STREAM)
        with socket.socket(*unix) as listener, socket.socket(*unix) as filler:
            listener.bind(str(path))
            listener.listen(0)  # one connection may wait to be accepted
            listener.settimeout(5.0)
            if idle:
                filler.connect(str(path))
            with Pause(muse_client._connect_daemon.__code__, _connecting) as client:
                server = threading.Thread(
                    target=_answer_slowly,
                    args=(listener, idle, reply, parts, gap, client),
                    daemon=True,
                )
                server.start()
                assert muse_client._raw_op({"op": "status"}, timeout) == expected
            server.join(10.0)
            assert not server.is_alive()
        path.unlink()


def test_slack_workspace_list_and_delete_are_vault_aware(
    muse_env: Path, api_server: _ApiServer, capsys: pytest.CaptureFixture
) -> None:
    """Vault-only workspaces are listed and deletion clears the vault."""
    from kiss.agents.third_party_agents.slack.slack_sea import (
        _delete_workspace,
        _list_workspaces,
    )

    _list_workspaces()
    assert "No workspaces found" in capsys.readouterr().out

    _save_token(_REAL_SLACK_TOKEN, "team2")
    service = _muse_service("team2")
    set_policy(service, extra_hosts=["127.0.0.1"])  # the emulator, for this workspace too
    backend = SlackChannelBackend(workspace="team2")
    backend._api_base_url = f"{api_server.base_url}/api/"
    # connect() enrolls into the vault, deleting the plaintext, and runs auth.test.
    assert backend.connect(), backend._connection_info
    assert [r["path"] for r in api_server.requests] == ["/api/auth.test"]
    assert vault_has_credentials(service)
    assert not _token_path("team2").exists()

    _list_workspaces()
    listing = capsys.readouterr().out
    assert "team2" in listing
    assert "vault" in listing

    # The CLI status shows workspace-keyed enrollments too.
    assert muse_cli.main(["status"]) == 0
    assert service in capsys.readouterr().out

    _delete_workspace("team2")
    assert "deleted" in capsys.readouterr().out
    assert not vault_has_credentials(service)
    with pytest.raises(SystemExit):
        _delete_workspace("team2")


def test_slack_direct_muse_auth_workspace_is_listed(
    muse_env: Path, slack_sign_in: _ApiServer, capsys: pytest.CaptureFixture
) -> None:
    """A workspace signed in straight into the vault shows up in listings."""
    from kiss.agents.third_party_agents.slack.slack_sea import SlackAgent, _list_workspaces

    tools = auth_tools(SlackAgent(workspace="team3"))
    assert sign_in(tools, slack_sign_in.oauth)["ok"] is True
    assert vault_has_credentials(_muse_service("team3"))
    assert not _token_path("team3").exists()  # vault-only, no plaintext
    _list_workspaces()
    listing = capsys.readouterr().out
    assert "team3" in listing
    assert "vault" in listing


def test_slack_unreachable_api_stores_nothing(
    muse_env: Path, slack_sign_in: _ApiServer, refusing_port: int
) -> None:
    """A sign-in whose auth.test cannot reach Slack enrolls nothing."""
    from kiss.agents.third_party_agents.slack.slack_sea import SlackAgent

    agent = SlackAgent()
    agent._backend._api_base_url = f"http://127.0.0.1:{refusing_port}/api/"
    result = sign_in(auth_tools(agent), slack_sign_in.oauth)
    assert result["ok"] is False
    assert "Token validation failed" in result["error"]
    assert not vault_has_credentials("slack")
    assert mint_surrogate("slack") is None
    assert agent._backend._client is None


def test_firecrawl_base_url_survives_key_removal(muse_env: Path, api_server: _ApiServer) -> None:
    """Removing api_key after migration keeps the self-hosted base_url."""
    base_url = f"{api_server.base_url}/proxy/firecrawl"
    firecrawl_config.save({"api_key": _REAL_FIRECRAWL_KEY, "base_url": base_url})
    backend = FirecrawlChannelBackend()
    assert backend.connect()

    # Finish the migration as the import CLI instructs: delete the
    # plaintext key, keeping only non-secret metadata.
    firecrawl_config.path.write_text(json.dumps({"base_url": base_url}))
    backend2 = FirecrawlChannelBackend()
    assert backend2.connect()
    assert backend2._base_url == base_url

    # Reverse-proxied read endpoints still classify as reads.
    result = json.loads(backend2.firecrawl_scrape("https://example.com"))
    assert result["ok"] is True
    assert api_server.requests[-1]["path"] == "/proxy/firecrawl/v2/scrape"
    assert api_server.header("Authorization") == f"Bearer {_REAL_FIRECRAWL_KEY}"

    # GET endpoints (crawl status) are reads too.
    status = json.loads(backend2.firecrawl_get_crawl_status("crawl-1"))
    assert status["ok"] is True
    assert api_server.requests[-1]["method"] == "GET"

    # A malformed metadata file falls back to the cloud default.
    firecrawl_config.path.write_text("[]")
    backend3 = FirecrawlChannelBackend()
    assert backend3.connect()
    assert backend3._base_url == "https://api.firecrawl.dev"


def test_unknown_service_has_no_builtin_hosts(muse_env: Path) -> None:
    """A custom-named enrollment gets an empty built-in allowlist."""
    from kiss.agents.third_party_agents.muse_auth.client import (
        MuseBoundarySession,
        bearer_surrogate,
    )

    surrogate = bearer_surrogate("customsvc", "custom-real-token")
    assert surrogate.startswith("muse-sgt.customsvc.")
    session = MuseBoundarySession("customsvc")
    resp = session.get(
        "https://example.com/data",
        headers={"Authorization": f"Bearer {surrogate}"},
    )
    assert resp.status_code == 403
    assert "not in the 'customsvc' connector's allowlist" in resp.text


def test_corrupt_vault_entry_fails_closed(muse_env: Path) -> None:
    """A corrupted vault file yields no hosts and a clear resolution error."""
    from kiss.agents.third_party_agents.muse_auth.client import (
        MuseBoundarySession,
        bearer_surrogate,
    )

    surrogate = bearer_surrogate("brave_search", _REAL_BRAVE_KEY)
    vault_file = muse_auth_dir() / "vault" / "brave_search.json"
    vault_file.write_text("{not json")
    session = MuseBoundarySession("brave_search")
    # enrolled_hosts falls back to () (the built-in host still matches,
    # so Sentinel allows the read) and credential resolution then fails
    # closed without leaking anything.
    with pytest.raises(MuseAuthError, match="credential resolution failed"):
        session.get(
            "https://api.search.brave.com/res/v1/web/search?q=x",
            headers={"Authorization": f"Bearer {surrogate}"},
            timeout=30.0,
        )


def test_store_credentials_validation(muse_env: Path) -> None:
    """The daemon rejects unsafe credential headers and enrollment hosts."""
    # A hop-by-hop/framing header can never carry a credential.
    with pytest.raises(MuseAuthError, match="invalid credential header"):
        _checked(
            {
                "op": "store_credentials",
                "service": "brave_search",
                "authorized_user_info": {"kind": "header", "header": "Host", "token": "x"},
                "scopes": [],
            }
        )
    # Hosts must be a list of plain hostnames.
    base = {
        "op": "store_credentials",
        "service": "firecrawl",
        "authorized_user_info": {"kind": "bearer", "token": "x"},
        "scopes": [],
    }
    with pytest.raises(MuseAuthError, match="hosts must be a list"):
        _checked({**base, "hosts": {"evil.example": 1}})
    with pytest.raises(MuseAuthError, match="invalid enrollment host"):
        _checked({**base, "hosts": ["evil host/path"]})
    with pytest.raises(MuseAuthError, match="invalid enrollment host"):
        _checked({**base, "hosts": [123]})
    with pytest.raises(MuseAuthError, match="at most 16"):
        _checked({**base, "hosts": [f"h{i}.example" for i in range(17)]})
    assert not vault_has_credentials("firecrawl")
    # IP literals — including IPv6 — are valid enrollment hosts.
    _checked({**base, "hosts": ["::1", "127.0.0.1", "fc.internal"]})
    assert vault_has_credentials("firecrawl")
    clear_credentials("firecrawl")


def test_cli_import_slack_and_token_services(muse_env: Path, capsys: pytest.CaptureFixture) -> None:
    """The CLI migrates slack/firecrawl/brave_search legacy credentials."""
    # slack: default workspace token file is migrated and deleted.
    assert muse_cli.main(["import", "slack"]) == 1  # no legacy token yet
    _save_token(_REAL_SLACK_TOKEN, "default")
    assert muse_cli.main(["import", "slack"]) == 0
    assert not _token_path("default").exists()
    assert vault_has_credentials("slack")

    # firecrawl: config key + self-hosted base_url host are imported.
    assert muse_cli.main(["import", "firecrawl"]) == 1  # no legacy config yet
    firecrawl_config.save({"api_key": _REAL_FIRECRAWL_KEY, "base_url": "https://fc.internal"})
    assert muse_cli.main(["import", "firecrawl"]) == 0
    assert vault_has_credentials("firecrawl")

    # brave_search: header-kind import; a blank key is refused.
    brave_config.save({"api_key": ""})
    assert muse_cli.main(["import", "brave_search"]) == 1
    brave_config.save({"api_key": _REAL_BRAVE_KEY})
    assert muse_cli.main(["import", "brave_search"]) == 0
    assert vault_has_credentials("brave_search")

    # status lists all three among the enrolled services.
    assert muse_cli.main(["status"]) == 0
    status_out = capsys.readouterr().out
    for service in ("slack", "firecrawl", "brave_search"):
        assert service in status_out


def test_legacy_mode_untouched(isolated_kiss_home: Path, api_server: _ApiServer) -> None:
    """With KISS_MUSE_AUTH=0 the connectors use plaintext directly."""
    from kiss.agents.third_party_agents.slack.slack_sea import SlackAgent, _make_backend

    assert os.environ.get("KISS_MUSE_AUTH") == "0"  # pinned by tests/conftest.py
    api_base_url = f"{api_server.base_url}/api/"
    empty = SlackChannelBackend()
    assert not empty.connect()
    assert "No Slack credential" in empty._connection_info

    _save_token(_REAL_SLACK_TOKEN, "default")
    agent = SlackAgent()
    assert agent._backend._client is not None
    assert agent._backend._client.token == _REAL_SLACK_TOKEN

    backend = SlackChannelBackend()
    backend._api_base_url = api_base_url
    assert backend.connect()
    assert backend._client is not None
    assert backend._client.token == _REAL_SLACK_TOKEN
    assert _make_backend("default")._client is not None

    brave_config.save({"api_key": _REAL_BRAVE_KEY})
    brave = BraveSearchChannelBackend()
    brave._base_url = f"{api_server.base_url}/res/v1"
    assert brave.connect()
    assert brave._api_key == _REAL_BRAVE_KEY
    assert json.loads(brave.brave_web_search("q"))["ok"] is True
    assert api_server.header("X-Subscription-Token") == _REAL_BRAVE_KEY
    assert api_server.header("Authorization") == ""

    firecrawl_config.save({"api_key": _REAL_FIRECRAWL_KEY})
    crawler = FirecrawlChannelBackend()
    assert crawler.connect()
    assert crawler._api_key == _REAL_FIRECRAWL_KEY
    # No daemon socket appeared: nothing routed through Muse.
    assert not socket_path().exists()
