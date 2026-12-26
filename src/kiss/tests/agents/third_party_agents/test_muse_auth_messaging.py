# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for Muse-auth on the remaining messaging connectors.

SEA style, mirroring ``test_muse_auth_devices.py``: a REAL Muse-auth
daemon subprocess plus a REAL local HTTP server (stdlib
``RecordingServer``) emulating the Mattermost / Twitch / Zalo /
LINE / Nextcloud Talk / BlueBubbles / Synology Chat APIs — no mocks,
patches, or fakes.  The emulated API records every request arriving at
the "network" so tests can prove the boundary swap for each credential
placement: bearer (Mattermost, Twitch, LINE), custom header (Zalo's
``access_token``), Basic (Nextcloud), and the NEW query-kind
credentials (BlueBubbles' ``password=`` and Synology's webhook
``token=`` URL parameters), while the agent side only ever holds
``muse-sgt.*`` surrogates.

Branch-coverage notes (unreachable without test doubles, so documented
instead of mocked):

* The ``# pragma: no cover`` defense-in-depth branches after
  ``store_credentials`` + ``_wire_muse`` (wire failing although the
  credential was just stored) need the vault cleared between the store
  and the mint by another process.
* ``BlueBubblesChannelBackend.connect``'s Muse branch and the
  BlueBubbles tool methods are macOS-gated (``sys.platform``); on this
  Linux CI they are unreachable without faking the platform, so the
  Muse plumbing is exercised through ``_muse_authenticate`` (its
  direct probe is ungated), ``_wire_muse`` and the ungated
  ``poll_messages``/``send_message`` paths instead.  This includes
  ``get_server_info``'s strict HTTP-status + ``status == 200`` envelope
  check (an HTTP 401 body no longer reads as success), which sits
  behind the same gate.
* ``_SdkLineApi``'s method bodies require the ``linebot`` SDK, which is
  not installed in this environment; its constructor's ImportError path
  (legacy mode) IS covered.
* ``_MuseMattermostDriver.get_users``/``get_channel``/
  ``create_direct_message_channel``/``get_channels_for_user`` are thin
  ``_call`` wrappers exercised via the same boundary path as the
  covered methods.
"""

from __future__ import annotations

import base64
import functools
import importlib.util
import inspect
import json
import os
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, quote_plus, urlsplit

import pytest
import requests

from kiss.agents.sorcar.cron_agent import _deliver_to_channel
from kiss.agents.third_party_agents._channel_agent_utils import (
    ChannelConfig,
    clear_enrollment,
    config_file_lock,
    delete_named_account,
    enroll_credential,
    save_json_config,
    write_private_file,
)
from kiss.agents.third_party_agents.bluebubbles import bluebubbles_sea
from kiss.agents.third_party_agents.bluebubbles.bluebubbles_sea import (
    BlueBubblesAgent,
    BlueBubblesChannelBackend,
    _muse_authenticate,
)
from kiss.agents.third_party_agents.bluebubbles.bluebubbles_sea import _config as bb_config
from kiss.agents.third_party_agents.line import line_sea
from kiss.agents.third_party_agents.line.line_sea import (
    LineAgent,
    LineChannelBackend,
    _scrub_config_token,
)
from kiss.agents.third_party_agents.line.line_sea import _config as line_config
from kiss.agents.third_party_agents.mattermost import mattermost_sea
from kiss.agents.third_party_agents.mattermost.mattermost_sea import (
    MattermostAgent,
    MattermostChannelBackend,
    _base_url_from_config,
)
from kiss.agents.third_party_agents.mattermost.mattermost_sea import _config as mm_config
from kiss.agents.third_party_agents.muse_auth import __main__ as muse_cli
from kiss.agents.third_party_agents.muse_auth._common import (
    insecure_origin_hosts,
    muse_auth_dir,
)
from kiss.agents.third_party_agents.muse_auth.client import (
    MuseAuthError,
    MuseBoundarySession,
    clear_credentials,
    ensure_daemon,
    grant,
    mint_surrogate,
    store_credentials,
    vault_has_credentials,
)
from kiss.agents.third_party_agents.muse_auth.vault import CredentialVault
from kiss.agents.third_party_agents.nextcloud import nextcloud_sea
from kiss.agents.third_party_agents.nextcloud.nextcloud_sea import (
    NextcloudTalkAgent,
    NextcloudTalkChannelBackend,
)
from kiss.agents.third_party_agents.nextcloud.nextcloud_sea import _config as nc_config
from kiss.agents.third_party_agents.slack.slack_sea import (
    _remove_workspace as slack_remove_workspace,
)
from kiss.agents.third_party_agents.slack.slack_sea import _token_path as slack_token_path
from kiss.agents.third_party_agents.synology import synology_sea
from kiss.agents.third_party_agents.synology.synology_sea import (
    SynologyChatAgent,
    SynologyChatChannelBackend,
    _embedded_token,
    _scrub_config_webhook_token,
)
from kiss.agents.third_party_agents.synology.synology_sea import _config as syno_config
from kiss.agents.third_party_agents.synology.synology_sea import _muse_authenticate as syno_auth
from kiss.agents.third_party_agents.twitch import twitch_sea
from kiss.agents.third_party_agents.twitch.twitch_sea import TwitchAgent, TwitchChannelBackend
from kiss.agents.third_party_agents.twitch.twitch_sea import _config as twitch_config
from kiss.agents.third_party_agents.webhook.webhook_sea import WebhookChannelBackend
from kiss.agents.third_party_agents.zalo import zalo_sea
from kiss.agents.third_party_agents.zalo.zalo_sea import ZaloAgent, ZaloChannelBackend
from kiss.agents.third_party_agents.zalo.zalo_sea import _config as zalo_config
from kiss.tests.agents.third_party_agents.muse_test_utils import (
    MuseApiHandler,
    allow_hosts,
    auth_tools,
    held_at_config_lock,
    loopback_policy,
)
from kiss.tests.agents.third_party_agents.recording_http import (
    RecordingServer,
    serve_recording,
)
from kiss.tests.agents.third_party_agents.test_bughunt_irc_feishu_zalo_line import (
    _line_event,
    _line_signature,
    _post_event,
)
from kiss.tests.server.pause import Pause, Pauses, on_thread

_REAL_MM_TOKEN = "mm-real-secret"
_REAL_TWITCH_TOKEN = "twitch-real-secret"
_REAL_ZALO_TOKEN = "zalo-real-secret"
_REAL_LINE_TOKEN = "line-real-secret"
_REAL_NC_PASSWORD = "nc-real-secret"
_REAL_BB_PASSWORD = "bb-real-secret"
_REAL_SYNO_TOKEN = "syno-real-secret"
# The posts of the emulated Mattermost channels by number, the newest first; 151 is the bot's.
_MM_CHANNEL_POSTS = {
    "BACKLOG": list(range(151, 100, -1)),
    "LONG": list(range(650, 100, -1)),
    "LOOP": list(range(650, 100, -1)),
    "SHRINK": list(range(302, 100, -1)),
    "ENDLESS": [],
}


def _mm_created(channel: str, number: int) -> int:
    """Return when post *number* of an emulated channel was created, in milliseconds.

    In LONG and SHRINK two posts at a time were created in the same millisecond.
    """
    return number - number % 2 if channel in ("LONG", "SHRINK") else number


def _require_linebot_absent() -> None:
    """Skip when the ``linebot`` SDK is installed (its ImportError path is unreachable)."""
    if importlib.util.find_spec("linebot") is not None:
        pytest.skip("linebot installed; legacy ImportError path not reachable")


class _MessagingApiHandler(MuseApiHandler):
    """Emulated REST API recording every request's method/path/headers."""

    def _serve(self) -> None:
        self.record_full_request()
        path = self.path.split("?", 1)[0]
        if path == "/redirect-offsite":
            # Cross-origin redirect target configured by the test.
            self.redirect(302, self.server.offsite_location)
            return
        if path in ("/chain-middle", "/redirect-onsite"):
            # Same-origin redirect: the boundary must re-authorize the
            # hop and re-inject the (query-kind) credential; as a second
            # hop (A -> B -> B) it proves a foreign allowlisted origin
            # cannot regain a query credential.
            self.redirect(302, "/api/v1/server/info")
            return
        credential = (
            self.authorization()
            or self.headers.get("access_token", "")
            or parse_qs(urlsplit(self.path).query).get("password", [""])[0]
        )
        if credential.startswith("Basic "):
            credential = base64.b64decode(credential[6:]).decode("utf-8", errors="replace")
        status = 200
        if credential.endswith("-nonjson"):
            # A proxy-style failure: non-JSON body with a 5xx status
            # (drives the strict validators' JSON-decode fallbacks).
            self.send_response(500)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", "11")
            self.end_headers()
            self.wfile.write(b"bad gateway")
            return
        if credential.endswith("-invalid"):
            status = 401
            if "/ocs/" in path:
                # Nextcloud wraps even auth failures in an "ocs" envelope
                # (envelope presence must not read as success).
                payload = json.dumps(
                    {"ocs": {"meta": {"status": "failure", "statuscode": 401}, "data": []}}
                ).encode()
            else:
                payload = json.dumps({"message": "invalid credentials"}).encode()
        elif path.endswith("/api/v4/users/me"):
            payload = json.dumps({"id": "U1", "username": "mmbot"}).encode()
        elif path.endswith("/api/v4/teams"):
            payload = json.dumps([{"id": "T1", "name": "team", "display_name": "Team"}]).encode()
        elif path.endswith("/api/v4/channels/C1/posts"):
            payload = json.dumps(
                {
                    "order": ["P1"],
                    "posts": {
                        "P1": {
                            "id": "P1",
                            "message": "hello",
                            "user_id": "U2",
                            "create_at": 1700000000000,
                        }
                    },
                }
            ).encode()
        elif path.endswith("/posts") and path.split("/")[-2] in _MM_CHANNEL_POSTS:
            channel = path.split("/")[-2]
            found = self.server.mm_page(channel, parse_qs(urlsplit(self.path).query))
            payload = json.dumps(
                {
                    "order": [f"P{n}" for n in found],
                    "posts": {
                        f"P{n}": {
                            "id": f"P{n}",
                            "message": f'post "{n}" ' + "\\ long " * 30,
                            "user_id": "U1" if n == 151 else "U2",
                            "create_at": _mm_created(channel, n),
                        }
                        for n in found
                    },
                }
            ).encode()
        elif path.endswith("/api/v4/posts") and self.command == "POST":
            payload = json.dumps({"id": "P2"}).encode()
        elif path.endswith("/api/v4/users/me/typing"):
            payload = b"{}"
        elif path.endswith("/helix/users"):
            payload = json.dumps({"data": [{"id": "T1", "login": "kisscaster"}]}).encode()
        elif path.endswith("/helix/streams"):
            payload = json.dumps({"data": []}).encode()
        elif path.endswith("/helix/chat/messages"):
            payload = json.dumps({"data": [{"message_id": "tm1", "is_sent": True}]}).encode()
        elif path.endswith("/getoa"):
            payload = json.dumps({"error": 0, "data": {"name": "kiss-oa", "oa_id": "OA1"}}).encode()
        elif path.endswith("/message/text") and "/v2.0/oa" in path:
            payload = json.dumps({"error": 0, "data": {"message_id": "Z1"}}).encode()
        elif path.endswith("/upload/image"):
            payload = json.dumps({"error": 0, "data": {"attachment_id": "ATT1"}}).encode()
        elif "/v2.0/oa/" in path:
            # Generic Zalo OA endpoints (profile, followers, chats, ...).
            payload = json.dumps({"error": 0, "data": {}}).encode()
        elif path.endswith("/v2/bot/message/quota"):
            payload = json.dumps({"type": "limited", "value": 500}).encode()
        elif "/v2/bot/profile/" in path:
            payload = json.dumps(
                {
                    "displayName": "Ann",
                    "userId": "U1",
                    "pictureUrl": "https://line.example/p.png",
                    "statusMessage": "hi",
                }
            ).encode()
        elif path.startswith("/v2/bot/"):
            payload = b"{}"
        elif path.endswith("/spreed/api/v4/room") and self.command == "GET":
            payload = json.dumps(
                {
                    "ocs": {
                        "meta": {"statuscode": 200},
                        "data": [
                            {
                                "token": "r1",
                                "displayName": "Room",
                                "type": 3,
                                "participantCount": 2,
                            }
                        ],
                    }
                }
            ).encode()
        elif path.endswith(("/participants/active", "/name")):
            payload = json.dumps({"ocs": {"meta": {"statuscode": 200}, "data": {}}}).encode()
        elif "/spreed/api/v4/chat/" in path and self.command == "POST":
            payload = json.dumps(
                {"ocs": {"meta": {"statuscode": 201}, "data": {"id": 42}}}
            ).encode()
        elif "/spreed/api/v4/chat/" in path:
            payload = json.dumps(
                {
                    "ocs": {
                        "meta": {"statuscode": 200},
                        "data": [
                            {
                                "id": 7,
                                "actorId": "ann",
                                "message": "hello",
                                "timestamp": 1700000000,
                            }
                        ],
                    }
                }
            ).encode()
        elif path.endswith("/api/v1/server/info"):
            payload = json.dumps({"status": 200, "data": {"os_version": "14.0"}}).encode()
        elif path.endswith("/api/v1/message/query"):
            payload = json.dumps(
                {
                    "status": 200,
                    "data": [
                        {
                            "guid": "g1",
                            "text": "hi",
                            "dateCreated": 1700000000000,
                            "isFromMe": False,
                            "chats": [{"guid": "chat1"}],
                            "sender": {"address": "+15550000000"},
                        }
                    ],
                }
            ).encode()
        elif path.endswith("/api/v1/message/text"):
            payload = json.dumps({"status": 200, "data": {}}).encode()
        elif path.endswith("/webapi/entry.cgi"):
            query = parse_qs(urlsplit(self.path).query)
            if query.get("token", [""])[0] == _REAL_SYNO_TOKEN:
                payload = json.dumps({"success": True}).encode()
            else:
                payload = json.dumps({"success": False, "error": {"code": 404}}).encode()
        else:
            payload = json.dumps({"ok": True}).encode()
        self._reply(status, payload, "application/json; charset=utf-8")

    do_GET = do_POST = do_DELETE = do_PUT = _serve  # noqa: N815


class _MessagingApiServer(RecordingServer):
    """Recording server with per-test behaviour knobs."""

    def __init__(self, address: tuple[str, int], handler: type) -> None:
        super().__init__(address, handler)
        # Redirect target served by /redirect-offsite.
        self.offsite_location: str = ""
        self.mm_posts = {channel: list(posts) for channel, posts in _MM_CHANNEL_POSTS.items()}

    def mm_page(self, channel: str, query: dict[str, list[str]]) -> list[int]:
        """Return the numbers of the posts on the page of *channel* that *query* asks for.

        As the server lists a channel: the newest posts first, a page at
        a time, of all its posts or of those created before the
        millisecond of the post ``before``.  LOOP has no end: every page
        of it is the first one.  ENDLESS has none either: every page of
        it holds posts not listed before.  SHRINK loses its newest post
        when its first page has been served.
        """
        page = int(query.get("page", ["0"])[0])
        per_page = int(query.get("per_page", ["60"])[0])
        before = int(query.get("before", ["P0"])[0][1:])
        if channel == "ENDLESS":
            start = before or 10**9 - page * per_page
            return list(range(start - 1, start - 1 - per_page, -1))
        posts = self.mm_posts[channel]
        if channel == "LOOP":
            return posts[:per_page]
        if before:
            posts = [n for n in posts if _mm_created(channel, n) < _mm_created(channel, before)]
        elif channel == "SHRINK" and page == 0:
            self.mm_posts[channel] = posts[1:]
        return posts[page * per_page : (page + 1) * per_page]

    def query(self, index: int = -1) -> dict[str, list[str]]:
        """Return a recorded request's parsed query parameters.

        Args:
            index: Which recorded request to inspect (default: last).

        Returns:
            ``parse_qs`` of the recorded URL's query string.
        """
        return parse_qs(urlsplit(self.requests[index]["path"]).query)


@pytest.fixture()
def api_server() -> Any:
    """Run the emulated messaging REST API on a loopback port."""
    yield from serve_recording(_MessagingApiHandler, _MessagingApiServer)


@pytest.fixture()
def rogue_server() -> Any:
    """Run a second, off-allowlist emulator for redirect tests."""
    yield from serve_recording(_MessagingApiHandler, _MessagingApiServer)


# Twitch, Zalo, and LINE get a loopback ``extra_hosts`` policy entry
# (their real hosts are fixed cloud endpoints); Mattermost, Nextcloud,
# BlueBubbles, and Synology deliberately get none, so their tests
# prove the enrollment-time origin binding.
MUSE_POLICY = loopback_policy("twitch", "zalo", "line")


# ---------------------------------------------------------------- Mattermost


def _mm_config(api_server: _MessagingApiServer, token: str = _REAL_MM_TOKEN) -> None:
    """Save a legacy Mattermost config pointing at the emulator."""
    mm_config.save(
        {
            "url": "127.0.0.1",
            "token": token,
            "port": str(api_server.server_address[1]),
            "scheme": "http",
        }
    )


def test_mattermost_muse_driver_swap_and_scrub(
    muse_env: Path, api_server: _MessagingApiServer
) -> None:
    """The Muse driver shim spends the real PAT only at the boundary."""
    _mm_config(api_server)
    # Settings that are no strings: the migration wrote them back as text ("False", "None").
    legacy = json.loads(mm_config.path.read_text()) | {
        "port": api_server.server_address[1],
        "notify": False,
        "retries": 0,
        "teams": [],
        "nickname": None,
    }
    mm_config.path.write_text(json.dumps(legacy))
    backend = MattermostChannelBackend()
    assert backend.connect() is True
    assert isinstance(backend._driver, mattermost_sea._MuseMattermostDriver)
    # The emulated server saw the REAL bearer; the agent holds a surrogate.
    assert api_server.header("Authorization") == f"Bearer {_REAL_MM_TOKEN}"
    assert backend._token.startswith("muse-sgt.mattermost.")
    assert "Authenticated as mmbot" in backend._connection_info
    # The plaintext token is scrubbed; the other settings survive as they were stored.
    del legacy["token"]
    assert json.loads(mm_config.path.read_text()) == legacy
    assert vault_has_credentials("mattermost")
    # Reads flow without grants: polling and every GET namespace method.
    messages, cursor = backend.poll_messages("C1", "0")
    assert [m["text"] for m in messages] == ["hello"]
    assert cursor == "1700000000000"
    # Without a cursor the poll starts at the connect: that post is older.
    assert backend.poll_messages("C1", "") == ([], "")
    assert json.loads(backend.list_teams())["ok"] is True
    driver = backend._driver
    assert driver.get_users(params={"page": 0}) == {"ok": True}
    assert driver.get_channel("C9") == {"ok": True}
    assert driver.get_channels_for_user("me", "T1") == {"ok": True}
    # Creating a DM channel is a write.
    grant("mattermost", "write", "once")
    assert driver.create_direct_message_channel(["U1", "U2"]) == {"ok": True}


def test_mattermost_write_needs_grant_and_typing_is_read(
    muse_env: Path, api_server: _MessagingApiServer
) -> None:
    """create_post asks for a write grant; the typing POST stays a read."""
    _mm_config(api_server)
    backend = MattermostChannelBackend()
    assert backend.connect() is True
    api_server.requests.clear()
    # The ephemeral typing indicator must not need (or burn) a grant.
    backend.send_typing("C1", thread_ts="P1")
    assert api_server.requests[-1]["path"].endswith("/users/me/typing")
    assert api_server.header("Authorization") == f"Bearer {_REAL_MM_TOKEN}"
    # A post is a write: ask -> grant once -> allowed.
    denied = json.loads(backend.create_post("C1", "hi"))
    assert denied["ok"] is False
    assert "requires user approval" in denied["error"]
    grant("mattermost", "write", "once")
    assert json.loads(backend.create_post("C1", "hi"))["ok"] is True
    assert api_server.requests[-1]["path"].endswith("/api/v4/posts")
    # The one-shot grant is spent.
    assert json.loads(backend.delete_post("P1"))["ok"] is False


def test_mattermost_muse_authenticate_rotation_rollback_clear(
    muse_env: Path, api_server: _MessagingApiServer
) -> None:
    """The authenticate tool enrolls; a rejected rotation keeps the old token; clear empties."""

    agent = MattermostAgent()
    tools = auth_tools(agent)
    result = json.loads(
        tools["authenticate_mattermost"](
            "127.0.0.1", _REAL_MM_TOKEN, port=api_server.server_address[1], scheme="http"
        )
    )
    assert result["ok"] is True
    assert result["username"] == "mmbot"
    assert vault_has_credentials("mattermost")
    # config.json never saw the token.
    stored = json.loads(mm_config.path.read_text())
    assert "token" not in stored
    assert json.loads(tools["check_mattermost_auth"]())["ok"] is True
    # A rejected rotation is probed before anything is stored: the
    # working token stays enrolled and the connection keeps using it.
    result = json.loads(
        tools["authenticate_mattermost"](
            "127.0.0.1", "mm-rotated-invalid", port=api_server.server_address[1], scheme="http"
        )
    )
    assert result["ok"] is False
    assert "rejected the token" in result["error"]
    assert vault_has_credentials("mattermost")
    assert json.loads(tools["check_mattermost_auth"]())["ok"] is True
    assert api_server.header("Authorization") == f"Bearer {_REAL_MM_TOKEN}"
    # A token the server accepts but the vault refuses (doubled space)
    # fails at the store; the working token stays enrolled and in use.
    result = json.loads(
        tools["authenticate_mattermost"](
            "127.0.0.1", "mm  spaced", port=api_server.server_address[1], scheme="http"
        )
    )
    assert result["ok"] is False
    assert "invalid credential token value" in result["error"]
    assert json.loads(tools["check_mattermost_auth"]())["ok"] is True
    assert api_server.header("Authorization") == f"Bearer {_REAL_MM_TOKEN}"
    # A malformed server URL is rejected before any state change.
    result = json.loads(
        tools["authenticate_mattermost"](
            "bad..host", _REAL_MM_TOKEN, port=api_server.server_address[1], scheme="http"
        )
    )
    assert result["ok"] is False
    assert "not a valid" in result["error"]
    # Re-enroll, then clear.
    assert (
        json.loads(
            tools["authenticate_mattermost"](
                "127.0.0.1", _REAL_MM_TOKEN, port=api_server.server_address[1], scheme="http"
            )
        )["ok"]
        is True
    )
    assert "cleared" in tools["clear_mattermost_auth"]()
    assert not vault_has_credentials("mattermost")
    assert agent._backend._driver_obj is None


def test_mattermost_wire_failure_paths(muse_env: Path) -> None:
    """Missing config, malformed URL, and empty vault each fail closed."""
    backend = MattermostChannelBackend()
    assert backend._wire_muse() is False
    assert "No Mattermost config found" in backend._connection_info
    mm_config.save({"url": "bad..host", "token": "t", "port": "443", "scheme": "https"})
    assert backend._wire_muse() is False
    assert "not a valid" in backend._connection_info
    # The malformed config was NOT scrubbed (fail closed).
    assert json.loads(mm_config.path.read_text())["token"] == "t"
    mm_config.clear()
    mm_config.save({"url": "127.0.0.1", "port": "443", "scheme": "https"})
    assert backend._wire_muse() is False
    assert "No Mattermost credential" in backend._connection_info
    # An unreadable or non-dict config is no config, and is left as it is.
    for text in ("not json", '["a list"]'):
        mm_config.path.write_text(text)
        assert backend._wire_muse() is False
        assert "No Mattermost config found" in backend._connection_info
        assert mm_config.path.read_text() == text


def test_mattermost_poll_drains_a_backlog_oldest_first(
    muse_env: Path, api_server: _MessagingApiServer
) -> None:
    """A backlog larger than a poll is delivered over the polls, each post once.

    The poll kept the newest ``limit`` posts of the answer and moved the
    cursor to the newest, so the older ones were never delivered; it
    asked for the posts changed ``since`` the cursor, of which the
    server answers only a part when there are many; and the gateway's
    own posts were answered like anyone's, each reply starting the next
    task.
    """
    _mm_config(api_server)
    backend = MattermostChannelBackend()
    assert backend.is_from_bot({"user": ""}) is False  # nobody is signed in yet
    assert backend.connect() is True
    first, cursor = backend.poll_messages("BACKLOG", "100", limit=50)
    assert [m["id"] for m in first] == [f"P{n}" for n in range(101, 151)] and cursor == "150"
    second, cursor = backend.poll_messages("BACKLOG", cursor, limit=50)
    assert [m["id"] for m in second] == ["P151"] and cursor == "151"
    assert backend.is_from_bot(second[0]) is True and backend.is_from_bot(first[0]) is False
    # Nothing is left, and the cursor stays.
    assert backend.poll_messages("BACKLOG", cursor, limit=50) == ([], "151")
    # A backlog of several pages is read down to the cursor, so its oldest posts
    # come first: the third page is the last one, and the second ends the read
    # for a cursor in it.  Posts created in the same millisecond come together,
    # on two pages too (P451 ends the first, P450 starts the second).
    asked = len(api_server.requests)
    first, cursor = backend.poll_messages("LONG", "100", limit=3)
    assert [m["id"] for m in first] == ["P102", "P103", "P104", "P105"] and cursor == "104"
    queries = [parse_qs(urlsplit(r["path"]).query) for r in api_server.requests[asked:]]
    assert [query.get("before") for query in queries] == [None, ["P452"], ["P254"]]
    tied, cursor = backend.poll_messages("LONG", "448", limit=1)
    assert [m["id"] for m in tied] == ["P450", "P451"] and cursor == "450"
    assert len(api_server.requests) == asked + 5
    # A listing that serves the same page again has no end to read to: no cursor.
    assert backend.poll_messages("LOOP", "100", limit=3) == ([], "100")
    assert len(api_server.requests) == asked + 7
    # Nor has a channel whose every page holds posts not read before: the poll ends
    # after _POLL_PAGES pages.  It did not end, and held the tick of its gateway.
    assert backend.poll_messages("ENDLESS", "100", limit=3) == ([], "100")
    assert len(api_server.requests) == asked + 7 + mattermost_sea._POLL_PAGES
    # The 51 posts are more than a tool result holds: it is cut to whole
    # posts and stays valid JSON (it was cut in the middle of a string).
    text = backend.list_channel_posts("BACKLOG", per_page=60)
    listed = json.loads(text)
    assert len(text) <= 8000 and listed["ok"] is True and listed["truncated"] is True
    assert 0 < len(listed["posts"]) < 51


def test_mattermost_first_poll_of_a_gateway_reads_the_newest_posts(
    muse_env: Path, api_server: _MessagingApiServer
) -> None:
    """Without a cursor a poll returns the newest posts, and the next one what came since.

    It read the channel from its first post on: a new gateway answered
    the oldest fifty posts of the channel, and then the rest of its past.
    """
    _mm_config(api_server)
    backend = MattermostChannelBackend()
    assert backend.connect() is True
    asked = len(api_server.requests)
    first, cursor = backend.poll_messages("BACKLOG", "0", limit=50)
    assert [m["id"] for m in first] == [f"P{n}" for n in range(102, 152)] and cursor == "151"
    assert len(api_server.requests) == asked + 1 and api_server.query()["per_page"] == ["50"]
    api_server.mm_posts["BACKLOG"].insert(0, 152)  # a post arrives
    second, cursor = backend.poll_messages("BACKLOG", cursor, limit=50)
    assert [m["id"] for m in second] == ["P152"] and cursor == "152"


def test_mattermost_poll_loses_no_post_to_a_deletion_between_its_pages(
    muse_env: Path, api_server: _MessagingApiServer
) -> None:
    """A post deleted while a poll reads the channel costs no other post its delivery.

    The pages were asked for by their number.  SHRINK loses its newest
    post once its first page (P302 to P103) is served: the second page
    then began one post later, at P101, and P102, now the last post of
    the first page, was never read while the cursor moved past it.  P102
    and P103 were created in the same millisecond, so asking for the
    posts before P103 would leave P102 out as well.
    """
    _mm_config(api_server)
    backend = MattermostChannelBackend()
    assert backend.connect() is True
    messages, cursor = backend.poll_messages("SHRINK", "98", limit=50)
    assert [m["id"] for m in messages] == [f"P{n}" for n in range(101, 152)] and cursor == "150"
    assert api_server.query()["before"] == ["P104"]


def test_mattermost_migration_and_a_config_save_do_not_interleave(
    muse_env: Path, api_server: _MessagingApiServer
) -> None:
    """A config saved while its legacy token is migrated lands whole, after the migration.

    The migration read the config, stored its token and then scrubbed the
    token from whatever the file held by then: a config saved in between
    lost its own token, which never reached the vault.
    """
    _mm_config(api_server)
    replacement = {"url": "127.0.0.1", "token": "newer-token", "port": "8065", "scheme": "http"}
    migrator = threading.Thread(target=MattermostChannelBackend()._wire_muse, daemon=True)
    saver = threading.Thread(target=mm_config.save, args=(replacement,), daemon=True)
    with Pause(store_credentials.__code__, functools.partial(_storing, "mattermost")) as pause:
        migrator.start()
        assert pause.paused.wait(10.0)
        saver.start()
        saver.join(0.5)
        assert saver.is_alive()  # it waits for the migration instead of landing inside it
        pause.release()
        migrator.join(10.0)
        saver.join(10.0)
    assert not migrator.is_alive() and not saver.is_alive()
    assert json.loads(mm_config.path.read_text()) == replacement


def test_mattermost_migration_and_an_account_deletion_do_not_interleave(
    muse_env: Path, api_server: _MessagingApiServer
) -> None:
    """An account deleted while a connect looks at its config stays deleted.

    The migration looked whether there was a config and then took the
    config's lock, which makes the lock file: a deletion in between
    removed the account's folder, and the lock file brought it back.
    """
    _mm_config(api_server)
    folder = mm_config.path.parent
    clear = functools.partial(clear_enrollment, mm_config.path, "mattermost")
    migrator = threading.Thread(target=mattermost_sea._migrate_legacy_token, daemon=True)
    deleter = threading.Thread(
        target=delete_named_account, args=(folder, clear, "mattermost"), daemon=True
    )
    taking_the_lock = inspect.unwrap(config_file_lock).__code__
    with Pause(taking_the_lock, functools.partial(on_thread, migrator)) as pause:
        migrator.start()
        assert pause.paused.wait(10.0)
        deleter.start()
        deleter.join(0.5)
        assert deleter.is_alive()  # it waits for the migration instead of landing inside it
        pause.release()
        migrator.join(10.0)
        deleter.join(10.0)
    assert not migrator.is_alive() and not deleter.is_alive()
    assert not folder.exists() and not vault_has_credentials("mattermost")
    # A config that is no JSON object has nothing to migrate.
    folder.mkdir()
    for text in ("not json", "[]"):
        mm_config.path.write_text(text)
        assert mattermost_sea._migrate_legacy_token() == {}
        assert mm_config.path.read_text() == text


# ------------------------------------------------------------------- Twitch


def test_twitch_bearer_swap_and_secret_scrub(
    muse_env: Path, api_server: _MessagingApiServer
) -> None:
    """The Twitch surrogate becomes the real bearer; client_secret is scrubbed."""
    twitch_config.save(
        {
            "client_id": "cid1",
            "client_secret": "cs-secret",
            "access_token": _REAL_TWITCH_TOKEN,
            "channel_name": "kisscaster",
        }
    )
    backend = TwitchChannelBackend(helix_base=api_server.base_url + "/helix")
    assert backend.connect() is True
    assert backend._muse is True
    assert api_server.header("Authorization") == f"Bearer {_REAL_TWITCH_TOKEN}"
    assert api_server.header("Client-ID") == "cid1"
    assert backend._access_token.startswith("muse-sgt.twitch.")
    stored = json.loads(twitch_config.path.read_text())
    assert "access_token" not in stored
    assert "client_secret" not in stored
    assert stored["client_id"] == "cid1"
    # Reads flow without grants; a chat send is a write.
    assert json.loads(backend.get_stream_info("kisscaster"))["ok"] is True
    denied = json.loads(backend.send_chat_message("T1", "T1", "hi"))
    assert denied.get("ok") is False
    grant("twitch", "write", "once")
    assert json.loads(backend.send_chat_message("T1", "T1", "hi"))["ok"] is True


def test_twitch_muse_authenticate_rollback_and_clear(
    muse_env: Path, api_server: _MessagingApiServer
) -> None:
    """authenticate_twitch never persists secrets and rolls back bad tokens."""

    agent = TwitchAgent()
    agent._backend._helix_base = api_server.base_url + "/helix"
    tools = auth_tools(agent)
    result = json.loads(
        tools["authenticate_twitch"]("cid1", "cs-secret", _REAL_TWITCH_TOKEN, "kisscaster")
    )
    assert result["ok"] is True
    assert result["login"] == "kisscaster"
    stored = json.loads(twitch_config.path.read_text())
    assert stored == {"client_id": "cid1", "channel_name": "kisscaster"}
    assert vault_has_credentials("twitch")
    assert json.loads(tools["check_twitch_auth"]())["ok"] is True
    result = json.loads(tools["authenticate_twitch"]("cid1", "", "twitch-rotated-invalid", ""))
    assert result["ok"] is False
    # A rejected rotation is probed before it is stored: the working
    # credential stays enrolled and usable.
    assert vault_has_credentials("twitch")
    assert json.loads(tools["check_twitch_auth"]())["ok"] is True
    assert (
        json.loads(tools["authenticate_twitch"]("cid1", "", _REAL_TWITCH_TOKEN, ""))["ok"] is True
    )
    assert "cleared" in tools["clear_twitch_auth"]()
    assert not vault_has_credentials("twitch")


def test_twitch_wire_failure_and_off_allowlist(
    muse_env: Path, api_server: _MessagingApiServer, rogue_server: Any
) -> None:
    """An empty vault fails closed; an off-allowlist origin is denied."""
    backend = TwitchChannelBackend(helix_base=api_server.base_url + "/helix")
    assert backend.connect() is False
    assert "No Twitch credential" in backend._connection_info
    # Enroll, then aim the backend at a host missing from the twitch
    # allowlist (the policy allows 127.0.0.1; use localhost instead).
    twitch_config.save({"client_id": "cid1", "access_token": _REAL_TWITCH_TOKEN})
    backend = TwitchChannelBackend(
        helix_base=f"http://localhost:{rogue_server.server_address[1]}/helix"
    )
    assert backend.connect() is False
    assert "not in the 'twitch' connector's allowlist" in backend._connection_info
    assert not rogue_server.requests


# --------------------------------------------------------------------- Zalo


def test_zalo_header_kind_swap_and_scrub(muse_env: Path, api_server: _MessagingApiServer) -> None:
    """The surrogate bearer becomes Zalo's real ``access_token`` header."""
    zalo_config.save({"access_token": _REAL_ZALO_TOKEN, "oa_id": "OA1"})
    backend = ZaloChannelBackend(api_base=api_server.base_url + "/v2.0/oa")
    assert backend._wire_muse() is True
    assert backend._access_token.startswith("muse-sgt.zalo.")
    result = json.loads(backend.get_oa_info())
    assert result["ok"] is True
    # The server saw the REAL token in the custom header and no
    # Authorization header at all (the surrogate bearer was consumed).
    assert api_server.header("access_token") == _REAL_ZALO_TOKEN
    assert api_server.header("Authorization") == ""
    stored = json.loads(zalo_config.path.read_text())
    assert stored == {"oa_id": "OA1"}
    assert vault_has_credentials("zalo")


def test_zalo_write_grant_and_multipart_upload(
    muse_env: Path, api_server: _MessagingApiServer, tmp_path: Path
) -> None:
    """Sends/uploads are writes; multipart bodies survive the boundary."""
    zalo_config.save({"access_token": _REAL_ZALO_TOKEN})
    backend = ZaloChannelBackend(api_base=api_server.base_url + "/v2.0/oa")
    assert backend._wire_muse() is True
    assert not zalo_config.path.exists()  # nothing but the migrated token was stored
    denied = json.loads(backend.send_text_message("U9", "hello"))
    assert denied["ok"] is False
    grant("zalo", "write", "session")
    assert json.loads(backend.send_text_message("U9", "hello"))["ok"] is True
    assert api_server.header("access_token") == _REAL_ZALO_TOKEN
    image = tmp_path / "pic.png"
    image.write_bytes(b"png-bytes-123")
    result = json.loads(backend.upload_image(str(image)))
    assert result == {"ok": True, "attachment_id": "ATT1"}
    recorded = api_server.requests[-1]
    assert recorded["path"].endswith("/upload/image")
    assert "multipart/form-data" in api_server.header("Content-Type")
    assert "png-bytes-123" in recorded["body"]


def test_zalo_muse_authenticate_rollback_and_clear(
    muse_env: Path, api_server: _MessagingApiServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """authenticate_zalo enrolls into the vault; a rejected token changes nothing."""

    monkeypatch.setenv("ZALO_API_BASE", api_server.base_url + "/v2.0/oa")
    agent = ZaloAgent()
    tools = auth_tools(agent)
    result = json.loads(tools["authenticate_zalo"](_REAL_ZALO_TOKEN, oa_id="OA1"))
    assert result["ok"] is True
    assert vault_has_credentials("zalo")
    assert json.loads(zalo_config.path.read_text()) == {"oa_id": "OA1"}
    assert json.loads(tools["check_zalo_auth"]())["ok"] is True
    result = json.loads(tools["authenticate_zalo"]("zalo-rotated-invalid"))
    assert result["ok"] is False
    # Probed before anything is stored: the working token, its oa_id
    # metadata and the live connection all survive the rejected rotation.
    assert vault_has_credentials("zalo")
    assert json.loads(zalo_config.path.read_text()) == {"oa_id": "OA1"}
    assert json.loads(tools["check_zalo_auth"]())["ok"] is True
    assert api_server.header("access_token") == _REAL_ZALO_TOKEN
    # Zalo accepts it but the vault refuses it (doubled space): the
    # store fails and the working token stays enrolled and in use.
    result = json.loads(tools["authenticate_zalo"]("zalo  spaced", oa_id="OA1"))
    assert result["ok"] is False
    assert "invalid credential token value" in result["error"]
    assert json.loads(tools["check_zalo_auth"]())["ok"] is True
    assert api_server.header("access_token") == _REAL_ZALO_TOKEN
    # The OA secret key (webhook verification) is stored beside the oa_id,
    # and renewing the token without repeating the key keeps it.
    renewed = tools["authenticate_zalo"](_REAL_ZALO_TOKEN, oa_id="OA1", oa_secret_key="oa-secret")
    assert json.loads(renewed)["ok"] is True
    stored = {"oa_id": "OA1", "oa_secret_key": "oa-secret"}
    assert json.loads(zalo_config.path.read_text()) == stored
    assert json.loads(tools["authenticate_zalo"](_REAL_ZALO_TOKEN))["ok"] is True
    assert json.loads(zalo_config.path.read_text()) == stored
    assert "cleared" in tools["clear_zalo_auth"]()
    assert not vault_has_credentials("zalo")


def _assert_waits_for(
    first: Callable[[], object],
    held_at: Callable[..., Any],
    service: str,
    second: Callable[[], object],
) -> None:
    """Hold *first* at its *held_at* call for *service*: *second* must wait until it is through."""
    _assert_waits_at(first, held_at, functools.partial(_storing, service), second)


def _assert_waits_at(
    first: Callable[[], object],
    held_at: Callable[..., Any],
    matching: Callable[[dict[str, Any]], bool],
    second: Callable[[], object],
) -> None:
    """Hold *first* at its *matching* call of *held_at*: *second* must wait until it is through."""
    threads = [threading.Thread(target=target, daemon=True) for target in (first, second)]
    with Pause(held_at.__code__, matching) as pause:
        threads[0].start()
        assert pause.paused.wait(10.0)
        threads[1].start()
        threads[1].join(0.5)
        assert threads[1].is_alive()  # it waits instead of landing between the first one's steps
        pause.release()
        for thread in threads:
            thread.join(10.0)
    assert not any(thread.is_alive() for thread in threads)


@pytest.mark.parametrize(
    ("service", "agent_cls", "config"),
    [("twitch", TwitchAgent, twitch_config), ("zalo", ZaloAgent, zalo_config)],
)
def test_migration_and_clear_are_one_step_for_other_config_writers(
    muse_env: Path, service: str, agent_cls: Any, config: ChannelConfig
) -> None:
    """A config written while a token is migrated, or a sign-in cleared, lands whole after it.

    The migration stored the token it had read and scrubbed whatever the
    file held by then, and the clear removed the vault credential of a
    sign-in that arrived after it had deleted the file.
    """
    agent = agent_cls()
    config.save({"client_id": "cid1", "access_token": "old-token"})
    newer = {"client_id": "cid2", "access_token": "new-token"}
    save_newer = functools.partial(config.save, newer)
    _assert_waits_for(agent._backend._wire_muse, store_credentials, service, save_newer)
    assert json.loads(config.path.read_text()) == newer

    credential = {"kind": "bearer", "token": "t"}
    sign_in = functools.partial(
        enroll_credential, config.path, {"client_id": "cid3"}, service, credential
    )
    clear = auth_tools(agent)[f"clear_{service}_auth"]
    _assert_waits_for(clear, clear_credentials, service, sign_in)
    assert json.loads(config.path.read_text()) == {"client_id": "cid3"}
    assert vault_has_credentials(service)


def _reading_oa_secret_key(frame_locals: dict[str, Any]) -> bool:
    """Match the ``ChannelConfig.load_secret`` call that reads Zalo's OA secret key."""
    return frame_locals.get("key") == "oa_secret_key"


def test_zalo_renewal_reads_the_ids_and_the_key_of_one_config(
    muse_env: Path, api_server: _MessagingApiServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A renewal keeps the key stored with the IDs it read: a config saved in between waits.

    The IDs and the key came from two reads of config.json, so a config
    saved between them paired one account's IDs with another's key.
    """
    monkeypatch.setenv("ZALO_API_BASE", api_server.base_url + "/v2.0/oa")
    zalo_config.save({"oa_id": "OA1", "oa_secret_key": "key-1"})
    renew = functools.partial(auth_tools(ZaloAgent())["authenticate_zalo"], _REAL_ZALO_TOKEN)
    save_other = functools.partial(zalo_config.save, {"oa_id": "OA2", "oa_secret_key": "key-2"})
    _assert_waits_at(renew, ChannelConfig.load_secret, _reading_oa_secret_key, save_other)
    assert vault_has_credentials("zalo")


# --------------------------------------------------------------------- LINE


def test_line_muse_adapter_reads_and_writes(
    muse_env: Path, api_server: _MessagingApiServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The LINE Muse adapter spends the real bearer only at the boundary."""
    monkeypatch.setenv("LINE_API_BASE", api_server.base_url)
    line_config.save({"channel_access_token": _REAL_LINE_TOKEN, "channel_secret": "cs1"})
    backend = LineChannelBackend()
    assert backend._wire_muse() is True
    # Reads: quota and profile (camelCase JSON mapped to snake_case).
    assert json.loads(backend.get_quota()) == {"ok": True, "type": "limited", "value": 500}
    assert api_server.header("Authorization") == f"Bearer {_REAL_LINE_TOKEN}"
    profile = json.loads(backend.get_profile("U1"))
    assert profile["display_name"] == "Ann"
    assert profile["user_id"] == "U1"
    # The channel access token is scrubbed; the inbound webhook secret
    # (never egressed) survives.
    assert json.loads(line_config.path.read_text()) == {"channel_secret": "cs1"}
    # Writes ask for a grant.
    denied = json.loads(backend.push_text_message("U1", "hello"))
    assert denied["ok"] is False
    assert "requires user approval" in denied["error"]
    grant("line", "write", "session")
    assert json.loads(backend.push_text_message("U1", "hello"))["ok"] is True
    sent = json.loads(api_server.requests[-1]["body"])
    assert sent == {"to": "U1", "messages": [{"type": "text", "text": "hello"}]}
    assert json.loads(backend.reply_message("rt1", '[{"type":"text","text":"pong"}]'))["ok"] is True
    assert (
        json.loads(backend.push_image_message("U1", "http://i/1.png", "http://i/2.png"))["ok"]
        is True
    )
    assert json.loads(backend.leave_group("G1"))["ok"] is True
    assert api_server.requests[-1]["path"].endswith("/v2/bot/group/G1/leave")


def test_line_muse_authenticate_rollback_and_clear(
    muse_env: Path, api_server: _MessagingApiServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """authenticate_line enrolls into the vault; a rejected token changes nothing."""

    monkeypatch.setenv("LINE_API_BASE", api_server.base_url)
    agent = LineAgent()
    tools = auth_tools(agent)
    result = json.loads(tools["authenticate_line"](_REAL_LINE_TOKEN, "cs1"))
    assert result["ok"] is True
    assert vault_has_credentials("line")
    assert json.loads(line_config.path.read_text()) == {"channel_secret": "cs1"}
    assert json.loads(tools["check_line_auth"]())["ok"] is True
    first_sign_in = line_sea.sign_in_id(line_config)
    result = json.loads(tools["authenticate_line"]("line-rotated-invalid"))
    assert result["ok"] is False
    assert "rejected the token" in result["error"]
    # Probed before anything is stored: the working token, the webhook
    # secret and the live adapter all survive the rejected rotation.
    assert vault_has_credentials("line")
    assert json.loads(line_config.path.read_text()) == {"channel_secret": "cs1"}
    assert json.loads(tools["check_line_auth"]())["ok"] is True
    assert api_server.header("Authorization") == f"Bearer {_REAL_LINE_TOKEN}"
    # LINE accepts it but the vault refuses it (doubled space): the
    # store fails and the working token stays enrolled and in use.
    result = json.loads(tools["authenticate_line"]("line  spaced", "cs1"))
    assert result["ok"] is False
    assert "invalid credential token value" in result["error"]
    assert json.loads(tools["check_line_auth"]())["ok"] is True
    assert api_server.header("Authorization") == f"Bearer {_REAL_LINE_TOKEN}"
    # A renewal of the same channel (its secret) keeps the sign-in and its inbox ...
    assert json.loads(tools["authenticate_line"](_REAL_LINE_TOKEN, "cs1"))["ok"] is True
    assert line_sea.sign_in_id(line_config) == first_sign_in
    # ... another channel's secret, or none, starts a new sign-in.
    assert json.loads(tools["authenticate_line"](_REAL_LINE_TOKEN, "cs2"))["ok"] is True
    second_sign_in = line_sea.sign_in_id(line_config)
    assert second_sign_in != first_sign_in
    assert json.loads(tools["authenticate_line"](_REAL_LINE_TOKEN))["ok"] is True
    assert line_sea.sign_in_id(line_config) != second_sign_in
    assert "cleared" in tools["clear_line_auth"]()
    assert not vault_has_credentials("line")
    assert agent._backend._api is None


def test_line_migration_waits_for_an_enrollment(muse_env: Path) -> None:
    """A backend migrating a legacy file and a sign-in elsewhere do not mix their halves.

    The test is the sign-in of another process: holding the config lock,
    as ``enroll_credential`` does, it writes the new secret and stores
    the new token.  A backend wiring itself meanwhile must wait: the file
    it scrubs is then the one that sign-in left, not the legacy file it
    could read before, whose secret it would otherwise write back.
    """
    assert not vault_has_credentials("line")  # the daemon is up
    line_config.save({"channel_access_token": "line-old", "channel_secret": "cs-old"})
    backend = LineChannelBackend()
    with held_at_config_lock(line_config.path, backend._wire_muse) as wiring:
        write_private_file(line_config.path, json.dumps({"channel_secret": "cs-new"}))
        store_credentials("line", {"kind": "bearer", "token": "line-new"}, [])
    assert wiring.result(timeout=30) is True
    assert json.loads(line_config.path.read_text()) == {"channel_secret": "cs-new"}


def _asks_for_sign_in_lock(
    after: Pause, asked: threading.Event, frame_locals: dict[str, Any]
) -> bool:
    """Note a call for LINE's sign-in lock made once *after* holds its thread.

    A *matching* of :class:`Pause` on ``config_file_lock``.
    """
    if after.paused.is_set() and frame_locals.get("path") == line_config.account_path("sign_in"):
        asked.set()
    return False


def test_line_older_clear_keeps_what_a_newer_sign_in_received(
    muse_env: Path, api_server: _MessagingApiServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A clear removes sign-in and inbox as one step: no sign-in is saved in between.

    The clear is held where it removes the inbox, and the sign-in made
    then is seen asking for the lock the clear holds: it is saved after
    the inbox is gone, so a message LINE sends for it next is kept.
    """
    monkeypatch.setenv("LINE_API_BASE", api_server.base_url)
    tools = auth_tools(LineAgent())
    assert json.loads(tools["authenticate_line"](_REAL_LINE_TOKEN, "cs1"))["ok"] is True
    waiting = threading.Event()
    dropping = Pause(line_sea.drop_account_inbox.__code__, lambda _locals: True)
    asking = Pause(
        config_file_lock.__wrapped__.__code__,  # type: ignore[attr-defined]
        partial(_asks_for_sign_in_lock, dropping, waiting),
    )
    with ThreadPoolExecutor(2) as pool, Pauses(dropping, asking):
        clear = pool.submit(tools["clear_line_auth"])
        assert dropping.paused.wait(10) and not line_config.path.exists()
        sign_in = auth_tools(LineAgent())["authenticate_line"]
        signed_in = pool.submit(sign_in, _REAL_LINE_TOKEN, "cs2")
        assert waiting.wait(10) and not line_config.path.exists()
        dropping.release()
        assert "cleared" in clear.result(10)
        assert json.loads(signed_in.result(10))["ok"] is True
    listener = LineChannelBackend()
    assert listener._start_webhook_server(0) is True
    try:
        assert listener._webhook_server is not None
        port = listener._webhook_server.server_address[1]
        event = _line_event("first")
        assert _post_event(port, "X-Line-Signature", event, _line_signature("cs2", event)) == 200
    finally:
        listener.disconnect()
    polled = LineChannelBackend().poll_messages("", "")[0]
    assert [m["event_id"] for m in polled] == ["first"]
    assert line_config.load_secret("channel_secret") == "cs2"


def test_line_delivery_needs_neither_the_secret_nor_the_webhook_port(
    muse_env: Path, api_server: _MessagingApiServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cron job's result and a forwarded webhook are pushed by a sign-in that only sends.

    A delivery gets the adapter ready and starts no listener: it needs
    no channel secret, and works beside a gateway that listens on the
    webhook port.  (Taking the fixed port 18081 here, to show the
    latter, would fail the tests that bind it when run at the same time.)
    """
    monkeypatch.setenv("LINE_API_BASE", api_server.base_url)
    line_config.save({"channel_access_token": _REAL_LINE_TOKEN})
    assert LineChannelBackend()._wire_muse() is True
    grant("line", "write", "session")
    assert _deliver_to_channel("line", "U1", "from cron") == "sent to line:U1"
    assert WebhookChannelBackend()._deliver(line_sea.__name__, "U1", "from a webhook") is True
    pushes = [r for r in api_server.requests if r["path"].endswith("/v2/bot/message/push")]
    texts = [json.loads(push["body"])["messages"][0]["text"] for push in pushes]
    assert texts == ["from cron", "from a webhook"]


def test_line_first_use_reads_the_sign_in_stored_then(
    muse_env: Path, api_server: _MessagingApiServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The factory builds no adapter: a sign-in cleared before the first use is not sent with."""
    monkeypatch.setenv("LINE_API_BASE", api_server.base_url)
    line_config.save({"channel_access_token": _REAL_LINE_TOKEN})
    backend = line_sea._make_backend()
    assert "cleared" in auth_tools(LineAgent())["clear_line_auth"]()
    assert backend._prepare_delivery() is False and backend.connect() is False
    assert "No LINE credential" in backend._connection_info


def test_line_wire_failure_without_credential(muse_env: Path) -> None:
    """An empty vault and config fail closed."""
    backend = LineChannelBackend()
    assert backend._wire_muse() is False
    assert "No LINE credential" in backend._connection_info


# ----------------------------------------------------------- Nextcloud Talk


def _nc_expected_basic() -> str:
    """Return the Basic header value the emulator must receive."""
    return "Basic " + base64.b64encode(f"bot:{_REAL_NC_PASSWORD}".encode()).decode()


def test_nextcloud_basic_swap_and_scrub(muse_env: Path, api_server: _MessagingApiServer) -> None:
    """The surrogate bearer becomes the real ``Authorization: Basic``."""
    nc_config.save({"url": api_server.base_url, "username": "bot", "password": _REAL_NC_PASSWORD})
    backend = NextcloudTalkChannelBackend()
    assert backend.connect() is True
    assert backend._muse is True
    assert api_server.header("Authorization") == _nc_expected_basic()
    assert api_server.header("OCS-APIRequest") == "true"
    assert backend._surrogate.startswith("muse-sgt.nextcloud.")
    # The password is scrubbed; the username (needed for is_from_bot)
    # and URL survive.
    stored = json.loads(nc_config.path.read_text())
    assert "password" not in stored
    assert stored["username"] == "bot"
    assert backend.is_from_bot({"user": "bot"}) is True
    assert backend.is_from_bot({"user": "ann"}) is False
    assert vault_has_credentials("nextcloud")


def test_nextcloud_join_and_post_are_writes_needing_grants(
    muse_env: Path, api_server: _MessagingApiServer
) -> None:
    """participants/active is a state-changing join: a write, like posting."""
    nc_config.save({"url": api_server.base_url, "username": "bot", "password": _REAL_NC_PASSWORD})
    backend = NextcloudTalkChannelBackend()
    assert backend.connect() is True
    api_server.requests.clear()
    # Joining a room creates an active participant session on the
    # server; without a write grant it must never reach the API.
    backend.join_channel("r1")
    assert api_server.requests == []
    # Reads: room listing and message polling.
    messages, cursor = backend.poll_messages("r1", "")
    assert [m["text"] for m in messages] == ["hello"]
    assert cursor == "7"
    # Writes: sending raises on the Sentinel denial, then a grant opens
    # both the message send and the participant join.
    with pytest.raises(RuntimeError, match="send failed"):
        backend.send_message("r1", "hi there")
    grant("nextcloud", "write", "session")
    backend.join_channel("r1")
    assert api_server.requests[-1]["path"].endswith("/room/r1/participants/active")
    assert api_server.header("Authorization") == _nc_expected_basic()
    backend.send_message("r1", "hi there")
    assert json.loads(backend.post_message("r1", "again"))["ok"] is True
    assert json.loads(backend.set_room_name("r1", "Renamed"))["ok"] is True
    assert json.loads(backend.delete_message("r1", 7))["ok"] is True


def test_nextcloud_muse_authenticate_rollback_and_clear(
    muse_env: Path, api_server: _MessagingApiServer
) -> None:
    """authenticate_nextcloud enrolls the Basic pair and rolls back."""

    agent = NextcloudTalkAgent()
    tools = auth_tools(agent)
    result = json.loads(
        tools["authenticate_nextcloud"](api_server.base_url, "bot", _REAL_NC_PASSWORD)
    )
    assert result["ok"] is True
    assert vault_has_credentials("nextcloud")
    stored = json.loads(nc_config.path.read_text())
    assert "password" not in stored
    assert json.loads(tools["check_nextcloud_auth"]())["ok"] is True
    result = json.loads(
        tools["authenticate_nextcloud"](api_server.base_url, "bot", "nc-rotated-invalid")
    )
    assert result["ok"] is False
    # A rejected rotation leaves the working credential in place.
    assert vault_has_credentials("nextcloud")
    assert json.loads(tools["check_nextcloud_auth"]())["ok"] is True
    result = json.loads(
        tools["authenticate_nextcloud"]("https://bad..host", "bot", _REAL_NC_PASSWORD)
    )
    assert result["ok"] is False
    assert "not a valid" in result["error"]
    assert (
        json.loads(tools["authenticate_nextcloud"](api_server.base_url, "bot", _REAL_NC_PASSWORD))[
            "ok"
        ]
        is True
    )
    assert "cleared" in tools["clear_nextcloud_auth"]()
    assert not vault_has_credentials("nextcloud")


def test_nextcloud_wire_failure_paths(muse_env: Path) -> None:
    """Missing config, malformed URL, and empty vault each fail closed."""
    backend = NextcloudTalkChannelBackend()
    assert backend._wire_muse() is False
    assert "No Nextcloud config found" in backend._connection_info
    nc_config.save({"url": "https://bad..host", "username": "bot", "password": "pw"})
    assert backend._wire_muse() is False
    assert "not a valid" in backend._connection_info
    # The malformed config was NOT scrubbed (fail closed).
    assert json.loads(nc_config.path.read_text())["password"] == "pw"
    nc_config.clear()
    nc_config.save({"url": "https://cloud.example.com", "username": "bot", "password": ""})
    assert backend._wire_muse() is False
    assert "No Nextcloud credential" in backend._connection_info


def test_nextcloud_migration_and_clear_are_one_step_for_other_config_writers(
    muse_env: Path,
) -> None:
    """A sign-in made while a password is migrated, or a sign-in cleared, lands whole after it."""
    agent = NextcloudTalkAgent()
    nc_config.save({"url": "https://nc.example", "username": "alice", "password": "old-pw"})
    newer = {"url": "https://nc2.example", "username": "bob", "password": "new-pw"}
    save_newer = functools.partial(nc_config.save, newer)
    _assert_waits_for(agent._backend._wire_muse, store_credentials, "nextcloud", save_newer)
    assert json.loads(nc_config.path.read_text()) == newer

    carol = {"url": "https://nc3.example", "username": "carol"}
    credential = {"kind": "header", "header": "Authorization", "token": "Basic Y2Fyb2w6cHc="}
    sign_in = functools.partial(
        enroll_credential,
        nc_config.path,
        carol,
        "nextcloud",
        credential,
        hosts=("nc3.example:443",),
    )
    clear = auth_tools(agent)["clear_nextcloud_auth"]
    _assert_waits_for(clear, clear_credentials, "nextcloud", sign_in)
    assert json.loads(nc_config.path.read_text()) == carol
    assert vault_has_credentials("nextcloud")


# -------------------------------------------------------------- BlueBubbles


def _bb_backend(api_server: _MessagingApiServer) -> BlueBubblesChannelBackend:
    """Enroll and wire a BlueBubbles backend against the emulator."""
    bb_config.save({"server_url": api_server.base_url, "password": _REAL_BB_PASSWORD})
    backend = BlueBubblesChannelBackend()
    assert backend._wire_muse() is True
    return backend


def test_bluebubbles_query_kind_password_injection(
    muse_env: Path, api_server: _MessagingApiServer
) -> None:
    """The real password travels only as a boundary-injected query param."""
    backend = _bb_backend(api_server)
    assert backend._muse is True
    assert backend._surrogate.startswith("muse-sgt.bluebubbles.")
    # The password is scrubbed from the config; server_url survives.
    assert json.loads(bb_config.path.read_text()) == {"server_url": api_server.base_url}
    assert vault_has_credentials("bluebubbles")
    # message/query is a POST that only retrieves data: a read.
    messages, cursor = backend.poll_messages("chat1", "")
    assert [m["text"] for m in messages] == ["hi"]
    assert cursor == "1700000000000"
    recorded = api_server.query()
    assert recorded.get("password") == [_REAL_BB_PASSWORD]
    # The surrogate bearer was consumed at the boundary; nothing
    # Authorization-shaped reaches the server for query-kind services.
    assert api_server.header("Authorization") == ""
    # Sending is a write: denial raises, a grant opens it.
    with pytest.raises(RuntimeError, match="send failed"):
        backend.send_message("chat1", "hello")
    grant("bluebubbles", "write", "once")
    backend.send_message("chat1", "hello")
    assert api_server.query().get("password") == [_REAL_BB_PASSWORD]


def test_bluebubbles_caller_password_param_is_stripped(
    muse_env: Path, api_server: _MessagingApiServer
) -> None:
    """A caller-supplied ``password=`` never survives next to the real one."""
    backend = _bb_backend(api_server)
    session = MuseBoundarySession("bluebubbles")
    resp = session.get(
        api_server.base_url + "/api/v1/server/info",
        params={"password": "attacker-chosen", "limit": "5"},
        headers={"Authorization": f"Bearer {backend._surrogate}"},
    )
    assert resp.status_code == 200
    recorded = api_server.query()
    assert recorded.get("password") == [_REAL_BB_PASSWORD]
    assert recorded.get("limit") == ["5"]


@pytest.mark.parametrize("allowlisted", [False, True], ids=["unlisted", "allowlisted"])
def test_bluebubbles_cross_origin_redirect_drops_password(
    muse_env: Path, api_server: _MessagingApiServer, rogue_server: Any, allowlisted: bool
) -> None:
    """A redirect off the enrolled origin is followed without the credential.

    A query credential binds to the exact origin it was consented for: a
    redirect to a *different* origin, even one on the service's policy
    ``extra_hosts``, is followed with a credential-free URL.
    """
    backend = _bb_backend(api_server)
    if allowlisted:
        allow_hosts("bluebubbles", f"127.0.0.1:{rogue_server.server_address[1]}")
    api_server.offsite_location = rogue_server.base_url + "/api/v1/server/info"
    session = MuseBoundarySession("bluebubbles")
    resp = session.get(
        api_server.base_url + "/redirect-offsite",
        headers={"Authorization": f"Bearer {backend._surrogate}"},
    )
    assert resp.status_code == 200
    assert len(rogue_server.requests) == 1
    assert rogue_server.query().get("password") is None
    assert rogue_server.header("Authorization") == ""
    # The on-origin hop DID carry the credential.
    assert api_server.query(index=-1).get("password") == [_REAL_BB_PASSWORD]


def test_bluebubbles_rotation_invalidates_surrogates(
    muse_env: Path, api_server: _MessagingApiServer
) -> None:
    """Replacing a query-kind credential kills outstanding surrogates."""
    backend = _bb_backend(api_server)
    old_surrogate = backend._surrogate
    store_credentials(
        "bluebubbles",
        {"kind": "query", "param": "password", "token": "bb-rotated"},
        [],
        hosts=(f"127.0.0.1:{api_server.server_address[1]}",),
    )
    session = MuseBoundarySession("bluebubbles")
    with pytest.raises(MuseAuthError, match="stale surrogate"):
        session.get(
            api_server.base_url + "/api/v1/server/info",
            headers={"Authorization": f"Bearer {old_surrogate}"},
        )
    # A fresh wire uses the rotated credential.
    assert backend._wire_muse() is True
    backend.poll_messages("chat1", "")
    assert api_server.query().get("password") == ["bb-rotated"]


def test_bluebubbles_wire_failure_paths(muse_env: Path) -> None:
    """Missing config, malformed URL, and empty vault each fail closed."""
    backend = BlueBubblesChannelBackend()
    assert backend._wire_muse() is False
    assert "No BlueBubbles config found" in backend._connection_info
    bb_config.save({"server_url": "http://bad..host:1234", "password": "pw"})
    assert backend._wire_muse() is False
    assert "not a valid" in backend._connection_info
    assert json.loads(bb_config.path.read_text())["password"] == "pw"
    bb_config.clear()
    bb_config.save({"server_url": "http://127.0.0.1:9", "password": ""})
    assert backend._wire_muse() is False
    assert "No BlueBubbles credential" in backend._connection_info


# ------------------------------------------------------------ Synology Chat


def test_synology_webhook_token_extraction_and_send(
    muse_env: Path, api_server: _MessagingApiServer
) -> None:
    """The URL-embedded token moves to the vault; sends re-inject it."""
    webhook = (
        f"{api_server.base_url}/webapi/entry.cgi?api=SYNO.Chat.External&method=incoming"
        f"&version=2&token={_REAL_SYNO_TOKEN}"
    )
    syno_config.save({"webhook_url": webhook, "token": "outgoing-verify"})
    backend = SynologyChatChannelBackend()
    assert backend._wire_muse() is True
    assert backend._muse is True
    # The stored URL lost its token; the outgoing verification token
    # (inbound-only) survives.
    stored = json.loads(syno_config.path.read_text())
    assert "token=" not in stored["webhook_url"]
    assert stored["token"] == "outgoing-verify"
    assert vault_has_credentials("synology")
    assert "token=" not in backend._webhook_url
    # Sending is a write: denial raises, a grant opens it; the emulator
    # only reports success when the REAL token arrives in the query.
    with pytest.raises(RuntimeError, match="send failed"):
        backend.send_message("", "hello team")
    grant("synology", "write", "once")
    backend.send_message("", "hello team")
    recorded = api_server.query()
    assert recorded.get("token") == [_REAL_SYNO_TOKEN]
    assert recorded.get("api") == ["SYNO.Chat.External"]
    assert "payload" in parse_qs(api_server.requests[-1]["body"])
    grant("synology", "write", "session")
    assert json.loads(backend.post_message("hi", user_ids="u1,u2"))["ok"] is True
    assert json.loads(backend.send_file_message("hi", "http://f/1.png"))["ok"] is True


def _land_while_synology_stores(first: threading.Thread, second: threading.Thread) -> None:
    """Run *second* while *first* is held where it stores the Synology token, then let both end.

    *second* must still be waiting half a second later: it lands after
    what *first* is doing, not inside it.
    """
    with Pause(store_credentials.__code__, functools.partial(_storing, "synology")) as pause:
        first.start()
        assert pause.paused.wait(10.0)
        second.start()
        second.join(0.5)
        assert second.is_alive()
        pause.release()
        first.join(10.0)
        second.join(10.0)
    assert not first.is_alive() and not second.is_alive()


def test_synology_migration_and_a_config_save_do_not_interleave(muse_env: Path) -> None:
    """A config saved while an embedded token is migrated lands whole, after the migration.

    The wire-up read the stored URL and enrolled its token without the
    file's lock, which it took for the scrub alone: a configuration
    saved in between was left with the vault credential of the URL it
    had replaced.
    """
    syno_config.save({"webhook_url": f"http://127.0.0.1:9/hook?token={_REAL_SYNO_TOKEN}"})
    newer = {"webhook_url": "http://127.0.0.1:9/newer"}
    migrator = threading.Thread(target=SynologyChatChannelBackend()._wire_muse, daemon=True)
    saver = threading.Thread(target=syno_config.save, args=(newer,), daemon=True)
    _land_while_synology_stores(migrator, saver)
    assert json.loads(syno_config.path.read_text()) == newer


def test_synology_enrollment_and_a_tokenless_setup_do_not_interleave(
    muse_env: Path, api_server: _MessagingApiServer
) -> None:
    """A tokenless setup made while a webhook token is enrolled lands whole, after it.

    The enrollment saved its settings, released the file's lock and
    then stored the token: a tokenless setup in between cleared the
    vault first and was left with the credential of the URL it had
    replaced.
    """
    tokenless = api_server.base_url + "/webapi/entry.cgi?api=X"
    setups = [
        threading.Thread(
            target=syno_auth, args=(SynologyChatChannelBackend(), webhook, ""), daemon=True
        )
        for webhook in (f"{tokenless}&token={_REAL_SYNO_TOKEN}", tokenless)
    ]
    _land_while_synology_stores(*setups)
    assert json.loads(syno_config.path.read_text()) == {"webhook_url": tokenless}
    assert not vault_has_credentials("synology")


def test_synology_setup_keeps_the_webhook_port(
    muse_env: Path, api_server: _MessagingApiServer
) -> None:
    """Signing in again keeps the receiver's ``webhook_port``, which no sign-in names."""
    syno_config.save({"webhook_url": api_server.base_url + "/old", "webhook_port": "18379"})
    webhook = f"{api_server.base_url}/webapi/entry.cgi?api=X&token={_REAL_SYNO_TOKEN}"
    assert json.loads(syno_auth(SynologyChatChannelBackend(), webhook, ""))["ok"] is True
    assert json.loads(syno_config.path.read_text())["webhook_port"] == "18379"


def test_synology_clear_and_a_setup_do_not_interleave(
    muse_env: Path, api_server: _MessagingApiServer
) -> None:
    """A setup made while a clear empties the vault lands whole, after the clear.

    The clear removed the config, released its locks and then cleared
    the vault whatever it held by then: a setup enrolled in between was
    left with its config and without its webhook token.
    """
    webhook = f"{api_server.base_url}/webapi/entry.cgi?api=X&token={_REAL_SYNO_TOKEN}"
    tools = auth_tools(SynologyChatAgent())
    assert json.loads(tools["authenticate_synology"](webhook))["ok"] is True
    clear = threading.Thread(target=tools["clear_synology_auth"], daemon=True)
    setup = threading.Thread(
        target=syno_auth, args=(SynologyChatChannelBackend(), webhook, ""), daemon=True
    )
    with Pause(clear_credentials.__code__, functools.partial(on_thread, clear)) as pause:
        clear.start()
        assert pause.paused.wait(10.0)
        setup.start()
        setup.join(1.0)  # it ends here only where the clear is not one step
        pause.release()
        clear.join(10.0)
        setup.join(10.0)
    assert not clear.is_alive() and not setup.is_alive()
    assert json.loads(syno_config.path.read_text())["muse"] == "1"
    assert vault_has_credentials("synology")


def test_synology_tokenless_setup_that_cannot_clear_the_vault_changes_nothing(
    muse_env: Path, api_server: _MessagingApiServer
) -> None:
    """A tokenless setup whose vault clear fails puts back the stored config, or leaves none.

    A file stands in the Muse directory's place during the setup, so
    the daemon can be neither reached nor started.
    """
    tools = auth_tools(SynologyChatAgent())
    tokenless = api_server.base_url + "/webapi/entry.cgi?api=X"
    ensure_daemon()
    muse_dir = muse_auth_dir()
    hidden = muse_dir.with_name("muse_auth.hidden")
    for enrolled in ("", f"{tokenless}&token={_REAL_SYNO_TOKEN}"):
        if enrolled:
            assert json.loads(tools["authenticate_synology"](enrolled))["ok"] is True
        stored = syno_config.path.read_text() if enrolled else None
        muse_dir.rename(hidden)
        muse_dir.write_text("")
        try:
            answer = json.loads(tools["authenticate_synology"](tokenless))
        finally:
            muse_dir.unlink()
            hidden.rename(muse_dir)
        assert answer["ok"] is False
        assert (syno_config.path.read_text() if syno_config.path.exists() else None) == stored
    assert vault_has_credentials("synology")


def test_synology_tokenless_webhook_stays_legacy(muse_env: Path) -> None:
    """A webhook URL with no embedded token keeps the legacy direct path."""
    syno_config.save({"webhook_url": "http://127.0.0.1:9/webapi/entry.cgi?api=X"})
    backend = SynologyChatChannelBackend()
    assert backend._wire_muse() is True
    assert backend._muse is False
    assert backend._http is requests
    assert not vault_has_credentials("synology")


def test_synology_muse_authenticate_and_clear(
    muse_env: Path, api_server: _MessagingApiServer
) -> None:
    """authenticate_synology scrubs the URL and enrolls the vault."""

    agent = SynologyChatAgent()
    tools = auth_tools(agent)
    webhook = api_server.base_url + f"/webapi/entry.cgi?api=X&token={_REAL_SYNO_TOKEN}"
    result = json.loads(tools["authenticate_synology"](webhook, token="verify1"))
    assert result["ok"] is True
    assert vault_has_credentials("synology")
    stored = json.loads(syno_config.path.read_text())
    assert "token=" not in stored["webhook_url"]
    assert stored["token"] == "verify1"
    assert "ok" in tools["check_synology_auth"]()
    result = json.loads(tools["authenticate_synology"]("http://bad..host/x", token=""))
    assert result["ok"] is False
    assert "not a valid" in result["error"]
    assert "cleared" in tools["clear_synology_auth"]()
    assert not vault_has_credentials("synology")


def test_synology_wire_failure_paths(muse_env: Path) -> None:
    """Missing config and malformed URL fail closed without scrubbing."""
    backend = SynologyChatChannelBackend()
    assert backend._wire_muse() is False
    assert "No Synology Chat config found" in backend._connection_info
    bad = "http://bad..host/webapi/entry.cgi?token=s"
    syno_config.save({"webhook_url": bad})
    assert backend._wire_muse() is False
    assert "not a valid" in backend._connection_info
    assert json.loads(syno_config.path.read_text())["webhook_url"] == bad


# ----------------------------------------------- query-kind daemon contract


def test_query_kind_store_validation(muse_env: Path) -> None:
    """Malformed query-kind credentials are refused at enrollment."""
    ensure_daemon()
    with pytest.raises(MuseAuthError, match="query parameter name"):
        store_credentials("bluebubbles", {"kind": "query", "param": "bad name!", "token": "pw"}, [])
    with pytest.raises(MuseAuthError, match="token value"):
        store_credentials(
            "bluebubbles", {"kind": "query", "param": "password", "token": "bad\nvalue"}, []
        )
    assert not vault_has_credentials("bluebubbles")


def test_query_kind_vault_resolution(isolated_kiss_home: Path) -> None:
    """The vault resolves query-kind credentials with their placement."""

    vault = CredentialVault()
    vault.store("synology", {"kind": "query", "param": "token", "token": "qv"}, [])
    assert vault.resolve_credential("synology") == ("query", "token", "qv")
    vault.store("zalo", {"kind": "header", "header": "access_token", "token": "hv"}, [])
    assert vault.resolve_credential("zalo") == ("header", "access_token", "hv")
    vault.clear("synology")
    vault.clear("zalo")


def test_underscore_header_kind_accepted(muse_env: Path) -> None:
    """Zalo's ``access_token`` header name (with underscore) enrolls fine."""
    store_credentials("zalo", {"kind": "header", "header": "access_token", "token": "tok"}, [])
    assert mint_surrogate("zalo") is not None
    clear_credentials("zalo")


# -------------------------------------------------------------- CLI imports


def test_cli_import_messaging_services(muse_env: Path, api_server: _MessagingApiServer) -> None:
    """``muse_auth import`` migrates every messaging connector's secrets."""
    _mm_config(api_server)
    assert muse_cli.main(["import", "mattermost"]) == 0
    assert vault_has_credentials("mattermost")
    assert "token" not in json.loads(mm_config.path.read_text())

    twitch_config.save(
        {"client_id": "cid1", "client_secret": "cs", "access_token": _REAL_TWITCH_TOKEN}
    )
    assert muse_cli.main(["import", "twitch"]) == 0
    stored = json.loads(twitch_config.path.read_text())
    assert "access_token" not in stored
    assert "client_secret" not in stored
    assert stored["client_id"] == "cid1"

    zalo_config.save({"access_token": _REAL_ZALO_TOKEN, "oa_id": "OA1"})
    assert muse_cli.main(["import", "zalo"]) == 0
    assert json.loads(zalo_config.path.read_text()) == {"oa_id": "OA1"}

    line_config.save({"channel_access_token": _REAL_LINE_TOKEN, "channel_secret": "cs1"})
    assert muse_cli.main(["import", "line"]) == 0
    assert json.loads(line_config.path.read_text()) == {"channel_secret": "cs1"}

    nc_config.save({"url": api_server.base_url, "username": "bot", "password": _REAL_NC_PASSWORD})
    assert muse_cli.main(["import", "nextcloud"]) == 0
    stored = json.loads(nc_config.path.read_text())
    assert "password" not in stored
    assert stored["username"] == "bot"

    bb_config.save({"server_url": api_server.base_url, "password": _REAL_BB_PASSWORD})
    assert muse_cli.main(["import", "bluebubbles"]) == 0
    assert json.loads(bb_config.path.read_text()) == {"server_url": api_server.base_url}

    webhook = api_server.base_url + f"/webapi/entry.cgi?api=X&token={_REAL_SYNO_TOKEN}"
    syno_config.save({"webhook_url": webhook})
    assert muse_cli.main(["import", "synology"]) == 0
    stored = json.loads(syno_config.path.read_text())
    assert "token=" not in stored["webhook_url"]
    for service in ("mattermost", "twitch", "zalo", "line", "nextcloud", "bluebubbles", "synology"):
        assert vault_has_credentials(service)
    # The imported credentials are actually spendable: a Synology send
    # succeeds against the emulator (which validates the real token).
    backend = SynologyChatChannelBackend()
    assert backend._wire_muse() is True
    grant("synology", "write", "once")
    backend.send_message("", "imported and working")
    assert api_server.query().get("token") == [_REAL_SYNO_TOKEN]


def _storing(service: str, frame_locals: dict[str, Any]) -> bool:
    """Match the ``store_credentials`` call that enrolls *service*."""
    return frame_locals.get("service") == service


@pytest.mark.parametrize(
    ("service", "old", "new"),
    [
        (
            "nextcloud",
            {"url": "https://nc.example", "username": "bot", "password": "old-pw"},
            {"url": "https://nc2.example", "username": "bot2", "password": "new-pw"},
        ),
        (
            "synology",
            {"webhook_url": "https://syno.example/webapi/entry.cgi?api=X&token=old-token"},
            {"webhook_url": "https://syno2.example/webapi/entry.cgi?api=X&token=new-token"},
        ),
        (
            "zalo",
            {"access_token": "old-token", "oa_id": "OA1"},
            {"access_token": "new-token", "oa_id": "OA2"},
        ),
        ("slack", {"access_token": "xoxb-old-token"}, {"access_token": "xoxb-new-token"}),
    ],
)
def test_cli_import_and_a_config_save_do_not_interleave(
    muse_env: Path, service: str, old: dict[str, str], new: dict[str, str]
) -> None:
    """A config saved while its import is under way lands whole, after the import.

    The import read the config, stored its secret and then scrubbed (for
    Slack: deleted) whatever the file held by then: a config saved in
    between lost its own secret, which never reached the vault.
    """
    path = muse_env / "third_party_agents" / service / "config.json"
    if service == "slack":
        path = slack_token_path("default")
    save_json_config(path, old)
    importer = threading.Thread(target=muse_cli.main, args=(["import", service],), daemon=True)
    saver = threading.Thread(target=save_json_config, args=(path, new), daemon=True)
    with Pause(store_credentials.__code__, functools.partial(_storing, service)) as pause:
        importer.start()
        assert pause.paused.wait(10.0)
        saver.start()
        saver.join(0.5)
        assert saver.is_alive()  # it waits for the import instead of landing inside it
        pause.release()
        importer.join(10.0)
        saver.join(10.0)
    assert not importer.is_alive() and not saver.is_alive()
    assert json.loads(path.read_text()) == new
    assert vault_has_credentials(service)


def test_cli_slack_import_of_the_flat_layout_waits_out_a_workspace_removal(muse_env: Path) -> None:
    """A workspace removed while its flat legacy token file is imported goes after the import.

    The import moved the old ``slack/token.json`` into the workspace's
    folder before it took the lock that orders removals: a removal in
    between took the folder away under the move, which failed.
    """
    folder = slack_token_path("default").parent
    legacy = folder.parent / "token.json"
    save_json_config(legacy, {"access_token": "xoxb-old-token"})
    importer = threading.Thread(target=muse_cli.main, args=(["import", "slack"],), daemon=True)
    remover = threading.Thread(target=slack_remove_workspace, args=("default",), daemon=True)
    taking_the_lock = inspect.unwrap(config_file_lock).__code__
    with Pause(taking_the_lock, functools.partial(on_thread, importer)) as pause:
        importer.start()
        assert pause.paused.wait(10.0)
        remover.start()
        remover.join(0.5)
        assert remover.is_alive()  # it waits for the import instead of landing inside it
        pause.release()
        importer.join(10.0)
        remover.join(10.0)
    assert not importer.is_alive() and not remover.is_alive()
    assert not legacy.exists() and not folder.exists() and not vault_has_credentials("slack")


def test_cli_import_rejects_malformed_configs(muse_env: Path) -> None:
    """Imports fail closed on missing/invalid URLs and secrets."""
    # Mattermost: composed URL must validate.
    mm_config.save({"url": "bad..host", "token": "t", "port": "443", "scheme": "https"})
    assert muse_cli.main(["import", "mattermost"]) == 1
    assert not vault_has_credentials("mattermost")
    assert json.loads(mm_config.path.read_text())["token"] == "t"
    # BlueBubbles: server_url is required and must validate.
    bb_config.save({"password": "pw"})
    assert muse_cli.main(["import", "bluebubbles"]) == 1
    bb_config.save({"server_url": "http://bad..host", "password": "pw"})
    assert muse_cli.main(["import", "bluebubbles"]) == 1
    assert not vault_has_credentials("bluebubbles")
    # Nextcloud: needs url+username+password, and a valid URL.
    assert muse_cli.main(["import", "nextcloud"]) == 1
    nc_config.save({"url": "https://cloud.example.com", "username": "bot", "password": ""})
    assert muse_cli.main(["import", "nextcloud"]) == 1
    nc_config.save({"url": "https://u:p@cloud.example.com", "username": "b", "password": "pw"})
    assert muse_cli.main(["import", "nextcloud"]) == 1
    assert not vault_has_credentials("nextcloud")
    # Synology: needs a config, a valid URL, and an embedded token.
    assert muse_cli.main(["import", "synology"]) == 1
    syno_config.save({"webhook_url": "http://bad..host/webapi/entry.cgi?token=s"})
    assert muse_cli.main(["import", "synology"]) == 1
    syno_config.save({"webhook_url": "http://127.0.0.1:9/webapi/entry.cgi?api=X"})
    assert muse_cli.main(["import", "synology"]) == 1
    assert not vault_has_credentials("synology")


# --------------------------------------------------- legacy mode unchanged


def test_legacy_mode_unchanged(isolated_kiss_home: Path, api_server: _MessagingApiServer) -> None:
    """With Muse off, every connector still sends its credential directly."""
    assert os.environ.get("KISS_MUSE_AUTH") == "0"  # pinned by tests/conftest.py
    # Mattermost: the typing indicator posts the real bearer directly.
    backend_mm = MattermostChannelBackend(base_url=api_server.base_url, token=_REAL_MM_TOKEN)
    backend_mm.send_typing("C1")
    assert api_server.header("Authorization") == f"Bearer {_REAL_MM_TOKEN}"
    assert backend_mm._http is requests
    # Twitch: direct connect with the stored token.
    twitch_config.save({"client_id": "cid1", "access_token": _REAL_TWITCH_TOKEN})
    backend_tw = TwitchChannelBackend(helix_base=api_server.base_url + "/helix")
    assert backend_tw.connect() is True
    assert backend_tw._muse is False
    assert backend_tw._access_token == _REAL_TWITCH_TOKEN
    assert api_server.header("Authorization") == f"Bearer {_REAL_TWITCH_TOKEN}"
    # Zalo: the real token rides the custom header directly.
    zalo_config.save({"access_token": _REAL_ZALO_TOKEN})
    backend_z = ZaloChannelBackend(api_base=api_server.base_url + "/v2.0/oa")
    backend_z._access_token = _REAL_ZALO_TOKEN
    assert json.loads(backend_z.get_oa_info())["ok"] is True
    assert api_server.header("access_token") == _REAL_ZALO_TOKEN
    assert backend_z._headers() == {"access_token": _REAL_ZALO_TOKEN}
    # Nextcloud: requests derives the Basic header from the auth tuple.
    nc_config.save({"url": api_server.base_url, "username": "bot", "password": _REAL_NC_PASSWORD})
    backend_nc = NextcloudTalkChannelBackend()
    assert backend_nc.connect() is True
    assert backend_nc._muse is False
    assert api_server.header("Authorization") == _nc_expected_basic()
    # BlueBubbles: the password rides the query string directly.
    backend_bb = BlueBubblesChannelBackend()
    backend_bb._server_url = api_server.base_url
    backend_bb._password = _REAL_BB_PASSWORD
    backend_bb.poll_messages("chat1", "")
    assert api_server.query().get("password") == [_REAL_BB_PASSWORD]
    assert backend_bb._headers() == {}
    # Synology: the token-bearing webhook URL is posted directly.
    backend_sy = SynologyChatChannelBackend()
    backend_sy._webhook_url = (
        api_server.base_url + f"/webapi/entry.cgi?api=X&token={_REAL_SYNO_TOKEN}"
    )
    backend_sy.send_message("", "legacy hello")
    assert api_server.query().get("token") == [_REAL_SYNO_TOKEN]


def test_line_legacy_mode_unchanged(isolated_kiss_home: Path) -> None:
    """With Muse off and no LINE SDK, the legacy constructor's error reaches the tool.

    Its own test so the skip (the SDK installed) does not relabel the
    other connectors' legacy checks as skipped.
    """
    _require_linebot_absent()
    assert os.environ.get("KISS_MUSE_AUTH") == "0"  # pinned by tests/conftest.py
    line_config.clear()
    agent = LineAgent()
    tools = auth_tools(agent)
    result = json.loads(tools["authenticate_line"]("tok"))
    assert result["ok"] is False
    assert line_config.load() is None


def test_scrub_helpers_tolerate_malformed_configs(isolated_kiss_home: Path) -> None:
    """Scrub helpers no-op on unreadable, non-dict, or secret-free files."""
    for cfg, scrub in (
        (line_config, _scrub_config_token),
        (syno_config, _scrub_config_webhook_token),
        (twitch_config, twitch_sea._migrate_legacy_token),
        (zalo_config, zalo_sea._migrate_legacy_token),
    ):
        scrub()  # missing file
        cfg.path.parent.mkdir(parents=True, exist_ok=True)
        cfg.path.write_text("not json")
        scrub()  # unreadable
        assert cfg.path.read_text() == "not json"
        cfg.path.write_text('["a list"]')
        scrub()  # non-dict
        assert json.loads(cfg.path.read_text()) == ["a list"]
        cfg.path.write_text('{"other": "keep"}')
        scrub()  # nothing secret to remove
        assert json.loads(cfg.path.read_text()) == {"other": "keep"}
        cfg.clear()
    # A config holding ONLY the secret is deleted outright.
    twitch_config.save({"client_secret": "cs"})
    twitch_sea._migrate_legacy_token()
    assert not twitch_config.path.exists()
    line_config.save({"channel_access_token": "t", "channel_secret": ""})
    _scrub_config_token()
    assert not line_config.path.exists()


def test_base_url_from_config_edge_cases(muse_env: Path) -> None:
    """Mattermost's composed base URL tolerates junk config values."""

    assert _base_url_from_config({}) == ""
    assert _base_url_from_config({"url": "mm.example.com"}) == "https://mm.example.com:443"
    assert (
        _base_url_from_config({"url": "mm.example.com", "scheme": "http", "port": "8065"})
        == "http://mm.example.com:8065"
    )
    assert _base_url_from_config({"url": "mm.example.com", "port": "junk"}) == ""


def test_embedded_token_helper(muse_env: Path) -> None:
    """Synology's embedded-token extraction handles all URL shapes."""

    assert _embedded_token("http://nas:5001/webapi/entry.cgi?api=X&token=abc") == "abc"
    assert _embedded_token("http://nas:5001/webapi/entry.cgi?api=X") == ""
    assert _embedded_token("not a url") == ""
    assert _embedded_token("http://nas:5001/x?token=%22quoted%22") == '"quoted"'


# ------------------------------------------------------ coverage completion


def test_connect_failure_paths_under_muse(muse_env: Path, api_server: _MessagingApiServer) -> None:
    """connect() fails closed without credentials or with a bad token."""
    assert MattermostChannelBackend().connect() is False
    assert ZaloChannelBackend(api_base=api_server.base_url + "/v2.0/oa").connect() is False
    assert SynologyChatChannelBackend().connect() is False
    backend_line = LineChannelBackend()
    assert backend_line.connect() is False
    assert "No LINE credential" in backend_line._connection_info
    # A LINE token without the channel secret: webhook events could not be
    # verified, so no listener is started for them.
    line_config.save({"channel_access_token": _REAL_LINE_TOKEN})
    assert backend_line.connect() is False
    assert "No LINE channel secret stored" in backend_line._connection_info
    assert backend_line._webhook_server is None
    # connect() itself must start the listener; a bind failure is not a successful connection.
    line_config.save({"channel_access_token": _REAL_LINE_TOKEN, "channel_secret": "line-secret"})
    try:
        assert backend_line.connect() is True, backend_line.connection_info
        assert backend_line.connection_info == "Connected to LINE"
        server = backend_line._webhook_server
        assert server is not None
        assert backend_line._webhook_thread is not None and backend_line._webhook_thread.is_alive()
        response = requests.post(
            f"http://127.0.0.1:{server.server_address[1]}/", json={}, timeout=10
        )
        assert response.status_code == 401  # The live listener refuses an unsigned event.
    finally:
        backend_line.disconnect()
    # A Zalo token without the OA secret key is refused the same way.
    zalo_config.save({"access_token": _REAL_ZALO_TOKEN})
    backend_zalo = ZaloChannelBackend(api_base=api_server.base_url + "/v2.0/oa")
    assert backend_zalo.connect() is False
    assert "No Zalo OA secret key stored" in backend_zalo._connection_info
    assert backend_zalo._webhook_server is None
    # A bad enrolled Mattermost token makes the boundary /users/me 401.
    _mm_config(api_server, token="mm-token-invalid")
    backend = MattermostChannelBackend()
    assert backend.connect() is False
    assert "Mattermost connection failed" in backend._connection_info


def test_make_backends_muse_mode(
    muse_env: Path, api_server: _MessagingApiServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every _make_backend wires the Muse boundary or exits when unenrolled."""

    for module in (
        bluebubbles_sea,
        line_sea,
        mattermost_sea,
        nextcloud_sea,
        synology_sea,
        zalo_sea,
    ):
        with pytest.raises(SystemExit):
            module._make_backend()
    monkeypatch.setenv("LINE_API_BASE", api_server.base_url)
    _mm_config(api_server)
    zalo_config.save({"access_token": _REAL_ZALO_TOKEN})
    line_config.save({"channel_access_token": _REAL_LINE_TOKEN})
    nc_config.save({"url": api_server.base_url, "username": "bot", "password": _REAL_NC_PASSWORD})
    bb_config.save({"server_url": api_server.base_url, "password": _REAL_BB_PASSWORD})
    syno_config.save(
        {"webhook_url": api_server.base_url + f"/webapi/entry.cgi?api=X&token={_REAL_SYNO_TOKEN}"}
    )
    # Mattermost's factory leaves the wiring and the account lookup to the tick's connect().
    made_mm = mattermost_sea._make_backend()
    assert made_mm._driver_obj is None
    assert made_mm.connect() is True
    assert isinstance(made_mm._driver, mattermost_sea._MuseMattermostDriver)
    assert [r["path"] for r in api_server.requests].count("/api/v4/users/me") == 1
    assert zalo_sea._make_backend()._muse is True
    # LINE's factory leaves the adapter to the first use: one surrogate a tick.
    made_line = line_sea._make_backend()
    assert made_line._api is None
    assert made_line._prepare_delivery() is True and made_line._api is not None
    # Nextcloud's factory leaves the wiring to the tick's connect(): one surrogate a tick.
    made_nc = nextcloud_sea._make_backend()
    assert made_nc._muse is False
    assert made_nc.connect() is True and made_nc._muse is True
    assert bluebubbles_sea._make_backend()._muse is True
    assert synology_sea._make_backend()._muse is True


def test_mattermost_poll_factory_leaves_the_login_to_connect(
    isolated_kiss_home: Path, api_server: _MessagingApiServer
) -> None:
    """Without Muse the poll factory only checks the stored config; ``connect()`` logs in.

    ``connect()`` itself is not called: the legacy driver is the optional
    ``mattermostdriver`` package, which not every environment has.
    """
    with pytest.raises(SystemExit):
        mattermost_sea._make_backend()
    _mm_config(api_server)
    backend = mattermost_sea._make_backend()
    assert api_server.requests == [] and backend._driver_obj is None


def test_mattermost_login_and_reaction(muse_env: Path, api_server: _MessagingApiServer) -> None:
    """The shim's ``users/me`` read and create_reaction write work at the boundary."""
    _mm_config(api_server)
    backend = MattermostChannelBackend()
    assert backend.connect() is True
    assert backend._driver.users.get_user("me")["username"] == "mmbot"
    denied = json.loads(backend.add_reaction("U1", "P1", "thumbsup"))
    assert denied["ok"] is False
    grant("mattermost", "write", "once")
    assert json.loads(backend.add_reaction("U1", "P1", "thumbsup"))["ok"] is True
    assert api_server.requests[-1]["path"].endswith("/api/v4/reactions")


def test_zalo_remaining_reads_and_image_send(
    muse_env: Path, api_server: _MessagingApiServer
) -> None:
    """Every remaining Zalo tool method flows through the boundary."""
    zalo_config.save({"access_token": _REAL_ZALO_TOKEN})
    backend = ZaloChannelBackend(api_base=api_server.base_url + "/v2.0/oa")
    assert backend._wire_muse() is True
    assert json.loads(backend.get_follower_profile("U1"))["ok"] is True
    assert json.loads(backend.get_followers())["ok"] is True
    assert json.loads(backend.get_recent_messages())["ok"] is True
    assert json.loads(backend.get_conversation("U1"))["ok"] is True
    assert api_server.header("access_token") == _REAL_ZALO_TOKEN
    grant("zalo", "write", "once")
    assert json.loads(backend.send_image_message("U1", "http://i/1.png", "cap"))["ok"] is True
    assert api_server.requests[-1]["path"].endswith("/message")


def test_line_send_message_uses_adapter(
    muse_env: Path, api_server: _MessagingApiServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """send_message goes through the Muse adapter, never the LINE SDK."""
    monkeypatch.setenv("LINE_API_BASE", api_server.base_url)
    line_config.save({"channel_access_token": _REAL_LINE_TOKEN})
    backend = LineChannelBackend()
    assert backend._wire_muse() is True
    grant("line", "write", "once")
    backend.send_message("U1", "direct send")
    sent = json.loads(api_server.requests[-1]["body"])
    assert sent["messages"][0]["text"] == "direct send"


def test_line_legacy_sdk_missing(isolated_kiss_home: Path, api_server: _MessagingApiServer) -> None:
    """Without the SDK, legacy LINE construction fails soft (or raises in poll mode)."""
    _require_linebot_absent()
    line_config.save({"channel_access_token": "tok", "channel_secret": ""})
    agent = LineAgent()  # constructor swallows the ImportError
    assert agent._backend._api is None
    backend = LineChannelBackend()
    assert backend.connect() is False
    assert "LINE connection failed" in backend._connection_info
    with pytest.raises(Exception, match="linebot"):
        line_sea._make_backend()._prepare_delivery()


def test_bluebubbles_muse_authenticate_rollbacks(
    muse_env: Path, api_server: _MessagingApiServer
) -> None:
    """_muse_authenticate validates the URL, then probes before storing.

    The emulator answers 401 to a ``password=`` ending in ``-invalid``.
    The direct probe is not platform-gated, so enrollment succeeds off
    macOS too, and a rejected rotation leaves the working password
    enrolled, ``config.json`` unchanged and the backend wired.
    """

    backend = BlueBubblesChannelBackend()
    result = json.loads(_muse_authenticate(backend, "http://bad..host", "pw"))
    assert result["ok"] is False
    assert "not a valid" in result["error"]
    result = json.loads(_muse_authenticate(backend, api_server.base_url, "bb-invalid"))
    assert result["ok"] is False
    assert not vault_has_credentials("bluebubbles")
    assert not bb_config.path.exists()
    assert backend._muse is False
    assert backend._http is requests
    result = json.loads(_muse_authenticate(backend, api_server.base_url, _REAL_BB_PASSWORD))
    assert result["ok"] is True
    assert vault_has_credentials("bluebubbles")
    assert json.loads(bb_config.path.read_text()) == {"server_url": api_server.base_url}
    assert backend._muse is True
    surrogate = backend._surrogate
    result = json.loads(_muse_authenticate(backend, api_server.base_url, "bb-rotated-invalid"))
    assert result["ok"] is False
    assert vault_has_credentials("bluebubbles")
    assert json.loads(bb_config.path.read_text()) == {"server_url": api_server.base_url}
    assert backend._muse is True and backend._surrogate == surrogate
    # Accepted by the server but refused by the vault (doubled space).
    result = json.loads(_muse_authenticate(backend, api_server.base_url, "bb  spaced"))
    assert result["ok"] is False
    assert "invalid credential token value" in result["error"]
    assert backend._surrogate == surrogate
    backend.poll_messages("chat1", "")
    assert api_server.query().get("password") == [_REAL_BB_PASSWORD]


def test_bluebubbles_agent_init_and_clear_tool(
    muse_env: Path, api_server: _MessagingApiServer
) -> None:
    """The agent wires Muse on its first request; the clear tool empties the vault."""

    bb_config.save({"server_url": api_server.base_url, "password": _REAL_BB_PASSWORD})
    agent = BlueBubblesAgent()
    assert agent._is_authenticated() and agent._backend._muse is False
    before = len(api_server.requests)
    agent._backend.poll_messages("chat1", "")
    assert agent._backend._muse is True
    assert vault_has_credentials("bluebubbles")
    assert len(api_server.requests) == before + 1
    assert api_server.query().get("password") == [_REAL_BB_PASSWORD]
    # A retry reuses the wiring: one more boundary request, same surrogate.
    surrogate = agent._backend._surrogate
    agent._backend.poll_messages("chat1", "")
    assert len(api_server.requests) == before + 2
    assert agent._backend._surrogate == surrogate
    assert "muse-sgt." not in json.dumps(api_server.requests[before:])
    tools = auth_tools(agent)
    assert "cleared" in tools["clear_bluebubbles_auth"]()
    assert not vault_has_credentials("bluebubbles")
    assert agent._backend._muse is False


def test_query_kind_same_origin_redirect_reinjects(
    muse_env: Path, api_server: _MessagingApiServer
) -> None:
    """A same-origin redirect hop re-resolves and re-injects the query credential."""
    backend = _bb_backend(api_server)
    session = MuseBoundarySession("bluebubbles")
    resp = session.get(
        api_server.base_url + "/redirect-onsite",
        headers={"Authorization": f"Bearer {backend._surrogate}"},
    )
    assert resp.status_code == 200
    assert resp.json()["status"] == 200
    # Both the initial hop and the redirected hop carried the credential.
    assert api_server.query(index=-2).get("password") == [_REAL_BB_PASSWORD]
    assert api_server.query(index=-1).get("password") == [_REAL_BB_PASSWORD]
    assert api_server.requests[-1]["path"].split("?")[0] == "/api/v1/server/info"


def test_insecure_origin_hosts_non_loopback(muse_env: Path) -> None:
    """Only plain-HTTP non-loopback bases enroll insecure origins."""

    assert insecure_origin_hosts("http://nas.lan:5001") == ("nas.lan:5001",)
    assert insecure_origin_hosts("http://127.0.0.1:5001") == ()
    assert insecure_origin_hosts("https://nas.lan:5001") == ()
    assert insecure_origin_hosts("not a url") == ()


def test_cli_import_synology_empty_url(muse_env: Path) -> None:
    """A config whose webhook_url key is empty is rejected."""
    syno_config.path.parent.mkdir(parents=True, exist_ok=True)
    syno_config.path.write_text(json.dumps({"webhook_url": ""}))
    assert muse_cli.main(["import", "synology"]) == 1
    assert not vault_has_credentials("synology")


# ------------------------------------------------ review round-1 regressions


def test_query_kind_error_text_hides_encoded_credential(muse_env: Path, refusing_port: int) -> None:
    """Transport errors never reflect the credential, raw or percent-encoded.

    The sent URL carries the percent-encoded credential and the HTTP
    stack embeds that URL verbatim in exception text (e.g. "Max retries
    exceeded with url: /x?password=a%2Fb"), so plain raw-value redaction
    is not enough.
    """

    secret = "slash/plus+question?percent%"
    url = f"http://127.0.0.1:{refusing_port}/api/v1/server/info"
    store_credentials(
        "bluebubbles",
        {"kind": "query", "param": "password", "token": secret},
        [],
        hosts=(f"127.0.0.1:{refusing_port}",),
    )
    handle = mint_surrogate("bluebubbles")
    assert handle is not None
    session = MuseBoundarySession("bluebubbles")
    with pytest.raises(MuseAuthError) as err:
        # The refused connect is a real transport error.
        session.get(url, headers={"Authorization": f"Bearer {handle.token}"})
    text = str(err.value)
    assert secret not in text
    assert quote_plus(secret) not in text
    assert quote(secret, safe="") not in text
    # Only the exception class and the credential-free URL survive.
    assert f"ConnectionError contacting {url}" in text


def test_synology_tokenless_rotation_never_revives_vault_token(
    muse_env: Path, api_server: _MessagingApiServer
) -> None:
    """Rotating to an explicitly tokenless webhook clears the stale vault entry."""

    agent = SynologyChatAgent()
    tools = auth_tools(agent)
    webhook = api_server.base_url + f"/webapi/entry.cgi?api=X&token={_REAL_SYNO_TOKEN}"
    assert json.loads(tools["authenticate_synology"](webhook))["ok"] is True
    assert vault_has_credentials("synology")
    tokenless = api_server.base_url + "/webapi/entry.cgi?api=X"
    result = json.loads(tools["authenticate_synology"](tokenless))
    assert result["ok"] is True
    assert not vault_has_credentials("synology")
    backend = agent._backend
    assert backend._muse is False
    api_server.requests.clear()
    # The emulator only accepts the REAL token, so the tokenless send is
    # rejected — proving the stale vault token never reached the wire.
    with pytest.raises(RuntimeError, match="send failed"):
        backend.send_message("", "no secret here")
    assert api_server.query().get("token") is None


def test_synology_wire_tokenless_config_ignores_stale_vault(
    muse_env: Path, api_server: _MessagingApiServer
) -> None:
    """A tokenless webhook URL without the migration marker stays direct.

    Even with a stale synology credential in the vault, a config whose
    URL carries no ``token=`` and no ``muse`` marker is explicit user
    intent to run without a secret: no surrogate is minted and the old
    token never reaches the new URL.
    """
    store_credentials(
        "synology",
        {"kind": "query", "param": "token", "token": "stale-synology-token"},
        [],
        hosts=(f"127.0.0.1:{api_server.server_address[1]}",),
    )
    syno_config.save({"webhook_url": api_server.base_url + "/webapi/entry.cgi?api=X"})
    backend = SynologyChatChannelBackend()
    assert backend._wire_muse() is True
    assert backend._muse is False
    assert backend._http is requests
    # The emulator only accepts the REAL token, so the tokenless send is
    # rejected — proving the stale vault token never reached the wire.
    with pytest.raises(RuntimeError, match="send failed"):
        backend.send_message("", "hello")
    assert api_server.query().get("token") is None
    clear_credentials("synology")


def test_synology_scrubbed_config_marker_rewires(
    muse_env: Path, api_server: _MessagingApiServer
) -> None:
    """A Muse-scrubbed config carries the marker and keeps re-wiring."""
    webhook = api_server.base_url + f"/webapi/entry.cgi?api=X&token={_REAL_SYNO_TOKEN}"
    syno_config.save({"webhook_url": webhook})
    first = SynologyChatChannelBackend()
    assert first._wire_muse() is True
    stored = json.loads(syno_config.path.read_text())
    assert stored["muse"] == "1"
    assert "token=" not in stored["webhook_url"]
    second = SynologyChatChannelBackend()
    assert second._wire_muse() is True
    assert second._muse is True
    grant("synology", "write", "once")
    second.send_message("", "hi")
    assert api_server.query().get("token") == [_REAL_SYNO_TOKEN]


def test_synology_authenticate_invalid_embedded_token_keeps_config(
    muse_env: Path, api_server: _MessagingApiServer
) -> None:
    """A doomed enrollment never mutates the stored configuration."""

    prev = {"webhook_url": api_server.base_url + "/webapi/entry.cgi?api=Y"}
    syno_config.save(prev)
    backend = SynologyChatChannelBackend()
    bad = api_server.base_url + "/webapi/entry.cgi?api=X&token=line%0Abreak"
    result = json.loads(syno_auth(backend, bad, ""))
    assert result["ok"] is False
    assert "control characters" in result["error"]
    assert json.loads(syno_config.path.read_text()) == prev
    assert not vault_has_credentials("synology")


def test_nextcloud_ocs_error_envelope_is_rejected(
    muse_env: Path, api_server: _MessagingApiServer
) -> None:
    """An HTTP 401 with an OCS failure envelope is a failure, not a success."""

    nc_config.save({"url": api_server.base_url, "username": "bot", "password": "nc-bad-invalid"})
    backend = NextcloudTalkChannelBackend()
    assert backend.connect() is False
    assert "HTTP 401" in backend._connection_info
    clear_credentials("nextcloud")
    nc_config.clear()
    agent = NextcloudTalkAgent()
    tools = auth_tools(agent)
    result = json.loads(
        tools["authenticate_nextcloud"](api_server.base_url, "bot", "nc-bad-invalid")
    )
    assert result["ok"] is False
    assert "401" in result["error"]
    assert not vault_has_credentials("nextcloud")


def test_cli_import_mattermost_rejects_non_string_url(muse_env: Path) -> None:
    """JSON ``true``/boolean fields never compose a Mattermost origin."""
    mm_config.path.parent.mkdir(parents=True, exist_ok=True)
    mm_config.path.write_text(json.dumps({"url": True, "token": "tok"}))
    assert muse_cli.main(["import", "mattermost"]) == 1
    assert not vault_has_credentials("mattermost")
    assert json.loads(mm_config.path.read_text())["token"] == "tok"
    mm_config.path.write_text(json.dumps({"url": "chat.example.com", "port": True, "token": "tok"}))
    assert muse_cli.main(["import", "mattermost"]) == 1
    assert not vault_has_credentials("mattermost")
    mm_config.path.write_text(
        json.dumps({"url": "chat.example.com", "scheme": "ftp", "token": "tok"})
    )
    assert muse_cli.main(["import", "mattermost"]) == 1
    assert not vault_has_credentials("mattermost")


def test_nextcloud_non_json_failure_is_rejected(
    muse_env: Path, api_server: _MessagingApiServer
) -> None:
    """A 5xx with a non-JSON body fails validation instead of crashing."""
    nc_config.save({"url": api_server.base_url, "username": "bot", "password": "nc-bad-nonjson"})
    backend = NextcloudTalkChannelBackend()
    assert backend.connect() is False
    assert "HTTP 500" in backend._connection_info
    assert "None" in backend._connection_info  # no OCS statuscode at all


def test_cli_import_mattermost_default_scheme_port(muse_env: Path) -> None:
    """Absent scheme/port default to https:443 (junk ports: ``..._rejects_bad_ports``)."""
    mm_config.path.parent.mkdir(parents=True, exist_ok=True)
    mm_config.path.write_text(json.dumps({"url": "chat.example.com", "token": "tok"}))
    assert muse_cli.main(["import", "mattermost"]) == 0
    assert vault_has_credentials("mattermost")
    # The plaintext token was scrubbed after a successful import.
    assert "token" not in json.loads(mm_config.path.read_text())
    clear_credentials("mattermost")


def test_synology_marker_with_empty_vault_fails_closed(
    muse_env: Path, api_server: _MessagingApiServer
) -> None:
    """A scrubbed config whose vault entry is gone needs re-authentication.

    The ``muse`` marker means the webhook token was moved to the vault, so
    its absence is a lost credential, not a tokenless choice: the direct
    path would post the message body past Sentinel's write approval.
    """
    syno_config.save({"webhook_url": api_server.base_url + "/webapi/entry.cgi?api=X", "muse": "1"})
    backend = SynologyChatChannelBackend()
    assert backend.connect() is False
    assert "reauthentication required" in backend._connection_info
    assert backend._muse is False
    assert backend._webhook_url == ""
    assert backend._webhook_server is None
    # The lazily wired agent backend refuses the send the same way.
    agent = SynologyChatAgent()
    with pytest.raises(MuseAuthError, match="reauthentication required"):
        agent._backend.send_message("", "hello")
    assert api_server.requests == []


# ------------------------------------------------ review round-2 regressions


def test_query_kind_two_hop_allowlisted_chain_never_regains_credential(
    muse_env: Path, api_server: _MessagingApiServer, rogue_server: Any
) -> None:
    """A -> allowlisted B -> B carries the query credential on NO B request.

    The credential is pinned to the origin of the initially authorized
    request for the whole redirect chain; a same-origin hop *within* the
    foreign origin must not re-qualify it.
    """
    backend = _bb_backend(api_server)
    allow_hosts("bluebubbles", f"127.0.0.1:{rogue_server.server_address[1]}")
    api_server.offsite_location = rogue_server.base_url + "/chain-middle"
    session = MuseBoundarySession("bluebubbles")
    resp = session.get(
        api_server.base_url + "/redirect-offsite",
        headers={"Authorization": f"Bearer {backend._surrogate}"},
    )
    assert resp.status_code == 200
    assert len(rogue_server.requests) == 2
    assert rogue_server.query(index=0).get("password") is None
    assert rogue_server.query(index=1).get("password") is None
    assert rogue_server.header("Authorization", index=0) == ""
    assert rogue_server.header("Authorization", index=1) == ""
    # The initial on-origin hop DID carry the credential.
    assert api_server.query(index=0).get("password") == [_REAL_BB_PASSWORD]


def test_header_kind_allowlisted_cross_origin_redirect_keeps_header(
    muse_env: Path, api_server: _MessagingApiServer, rogue_server: Any
) -> None:
    """Header-kind behavior is unchanged: an allowlisted hop keeps the header."""
    zalo_config.save({"access_token": _REAL_ZALO_TOKEN})
    backend = ZaloChannelBackend()
    assert backend._wire_muse() is True
    allow_hosts("zalo", "127.0.0.1", f"127.0.0.1:{rogue_server.server_address[1]}")
    api_server.offsite_location = rogue_server.base_url + "/v2.0/oa/getoa"
    session = MuseBoundarySession("zalo")
    resp = session.get(
        api_server.base_url + "/redirect-offsite",
        headers={"Authorization": f"Bearer {backend._access_token}"},
    )
    assert resp.status_code == 200
    assert len(rogue_server.requests) == 1
    # The real Zalo header credential crossed to the allowlisted origin,
    # exactly as before the query-kind pinning fix.
    assert rogue_server.header("access_token") == _REAL_ZALO_TOKEN


def test_cli_import_mattermost_rejects_bad_ports(muse_env: Path) -> None:
    """Junk and JSON float ports are malformed (never truncated); the token stays in place."""
    mm_config.path.parent.mkdir(parents=True, exist_ok=True)
    for bad_port in ("not-a-port", 443.9, 443.0):
        mm_config.path.write_text(
            json.dumps({"url": "chat.example.com", "port": bad_port, "token": "tok"})
        )
        assert muse_cli.main(["import", "mattermost"]) == 1
        assert not vault_has_credentials("mattermost")
        assert json.loads(mm_config.path.read_text())["token"] == "tok"
    # A plain JSON integer port stays importable.
    mm_config.path.write_text(json.dumps({"url": "chat.example.com", "port": 8065, "token": "tok"}))
    assert muse_cli.main(["import", "mattermost"]) == 0
    assert vault_has_credentials("mattermost")
    clear_credentials("mattermost")
