# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for Discord's click-Allow OAuth sign-in.

A local ``http.server`` plays discord.com: the OAuth token endpoint
(``/api/oauth2/token``), the REST API (``/api/v10``) and the incoming
webhook the token answer hands out.  ``DISCORD_OAUTH_BASE`` and
``DISCORD_API_BASE`` point the agent at it.  The tests play the
browser by issuing a real GET to the loopback callback.  The product
binds the fixed redirect port 53682 (Discord matches redirect URIs
exactly), but the emulator accepts any redirect URI, so
``discord_server`` moves the listener to an ephemeral port and tests
in concurrent pytest processes never collide on it.

Unreachable without test doubles: the ``OSError`` branch when the
redirect port is held by another process, and transport failures of the
``/users/@me`` probe (``requests.RequestException``) other than a
refused connection, which ``test_finish_reports_unreachable_api``
covers.
"""

from __future__ import annotations

import functools
import json
import os
import shutil
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, parse_qsl, urlsplit

import pytest
import requests

from kiss.agents.third_party_agents import _device_auth, _oauth_apps
from kiss.agents.third_party_agents._channel_agent_utils import config_file_lock
from kiss.agents.third_party_agents._device_auth import ConsentSession
from kiss.agents.third_party_agents.discord import discord_sea
from kiss.agents.third_party_agents.discord.discord_sea import (
    DiscordAgent,
    DiscordChannelBackend,
    _config,
    _make_backend,
    _webhook_config,
)
from kiss.core.file_lock import unlock
from kiss.core.tool_interrupt import inject_async_exception
from kiss.tests.agents.third_party_agents.muse_test_utils import (
    HoldAt,
    asking_for_config_lock,
    auth_tools,
    finish_tool,
    loopback_policy,
    tools_by_name,
    traced_worker,
)
from kiss.tests.agents.third_party_agents.recording_http import (
    RecordingHandler,
    RecordingServer,
    serving,
)
from kiss.tests.conftest import IS_WINDOWS
from kiss.tests.server.pause import Pause

_USER_TOKEN = "user-access-token"
_BOT_TOKEN = "bot-secret-token"
_HOOK_PATH = "/api/webhooks/901/hook-secret-token"


class _DiscordHandler(RecordingHandler):
    """Emulates the Discord endpoints the agent uses."""

    server: _DiscordServer  # type: ignore[assignment]

    def do_GET(self) -> None:  # noqa: N802 - http.server naming
        auth = self.headers.get("Authorization", "")
        self.server.auth_headers.append(auth)
        path = urlsplit(self.path).path
        if auth == "Bearer html-token":
            payload = b"<html>Bad Gateway</html>"
            self.send_response(502)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        elif auth not in (f"Bearer {_USER_TOKEN}", f"Bot {_BOT_TOKEN}"):
            self._json(401, {"message": "401: Unauthorized", "code": 0})
        elif path == "/api/v10/users/@me":
            self._json(200, {"id": "42", "username": "alice", "discriminator": "0"})
        elif path == "/api/v10/users/@me/guilds":
            self._json(200, [{"id": "777", "name": "Guild"}])
        else:
            self._json(404, {"message": "Unknown"})

    def do_POST(self) -> None:  # noqa: N802 - http.server naming
        url = urlsplit(self.path)
        if url.path == "/api/oauth2/token":
            self.server.token_forms.append(dict(parse_qsl(self._read_raw().decode())))
            self._json(200, self.server.token_answer)
        elif url.path == _HOOK_PATH:
            self.server.webhook_posts.append((url.query, json.loads(self._read_raw())))
            self._json(200, {"id": "m-1", "channel_id": "555"})
        else:
            self._json(404, {"message": "Unknown"})


class _DiscordServer(RecordingServer):
    """Local Discord emulator with recorded requests."""

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _DiscordHandler)
        self.token_forms: list[dict[str, str]] = []
        self.webhook_posts: list[tuple[str, dict[str, Any]]] = []
        self.auth_headers: list[str] = []
        self.token_answer: dict[str, Any] = {
            "access_token": _USER_TOKEN,
            "refresh_token": "user-refresh-token",
            "expires_in": 604800,
            "token_type": "Bearer",
            "scope": "identify guilds webhook.incoming",
            "webhook": {
                "id": "901",
                "token": "hook-secret-token",
                "channel_id": "555",
                "guild_id": "777",
                "url": f"{self.base_url}{_HOOK_PATH}",
            },
        }


@pytest.fixture()
def discord_server(
    isolated_kiss_home: Path, loopback_redirect_port: int, monkeypatch: pytest.MonkeyPatch
) -> Iterator[_DiscordServer]:
    """Run the emulator and point the agent at it (legacy, non-Muse mode).

    The redirect listener runs on the test's own ephemeral port.
    """
    with serving(_DiscordServer()) as server:
        monkeypatch.setenv("DISCORD_OAUTH_BASE", server.base_url)
        monkeypatch.setenv("DISCORD_API_BASE", f"{server.base_url}/api/v10")
        monkeypatch.setenv("KISS_DISCORD_CLIENT_ID", "kiss-discord-app")
        yield server
        ConsentSession.cancel_active("discord")


def _start(tools: dict[str, Any]) -> str:
    """Call authenticate_discord() and return its answer."""
    return str(tools["authenticate_discord"]())


def _approve(answer: str) -> dict[str, Any]:
    """Play the browser: approve the consent URL in *answer*.

    Args:
        answer: The JSON returned by authenticate_discord().

    Returns:
        The query parameters of the authorization URL.
    """
    started = json.loads(answer)
    assert started.get("status") == "consent_required", started
    query = {k: v[0] for k, v in parse_qs(urlsplit(started["verification_uri"]).query).items()}
    resp = requests.get(
        _oauth_apps.LOOPBACK_REDIRECT_URI,
        params={"code": "the-code", "state": query["state"]},
        timeout=10,
    )
    assert resp.status_code == 200
    return query


def test_sign_in_stores_token_and_webhook(discord_server: _DiscordServer) -> None:
    """Consent URL, PKCE exchange, storage, and webhook posting work end to end."""
    agent = DiscordAgent()
    tools = auth_tools(agent)
    assert "start_discord_browser_auth" not in tools
    assert not agent._is_authenticated()
    assert "authenticate_discord()" in tools["check_discord_auth"]()

    query = _approve(_start(tools))
    assert urlsplit(query["redirect_uri"]).port == _oauth_apps.LOOPBACK_PORT
    assert query["client_id"] == "kiss-discord-app"
    assert query["scope"] == "identify guilds webhook.incoming"
    assert query["code_challenge_method"] == "S256"

    done = finish_tool(tools["finish_discord_auth"])
    assert done["ok"] is True and done["username"] == "alice"
    assert done["webhook_channel_id"] == "555" and done["webhook_guild_id"] == "777"
    assert "hook-secret-token" not in json.dumps(done)
    form = discord_server.token_forms[0]
    assert form["grant_type"] == "authorization_code" and form["code"] == "the-code"
    assert "code_verifier" in form and "client_secret" not in form

    # Legacy storage: the refreshable user token in config, webhook in
    # its own 0600 file.
    stored = json.loads(_config.path.read_text())
    assert stored["auth_mode"] == "user" and stored["access_token"] == _USER_TOKEN
    assert stored["refresh_token"] == "user-refresh-token"
    assert stored["client_id"] == "kiss-discord-app" and float(stored["expires_at"]) > time.time()
    hook = json.loads(_webhook_config.path.read_text())
    assert hook["url"].endswith(_HOOK_PATH) and hook["channel_id"] == "555"
    assert IS_WINDOWS or stat.S_IMODE(_webhook_config.path.stat().st_mode) == 0o600

    check = json.loads(tools["check_discord_auth"]())
    assert check["auth"] == "user" and check["webhook_channel_id"] == "555"
    assert "bot token" in check["note"]

    backend = agent._backend
    assert json.loads(backend.list_guilds()) == {
        "ok": True,
        "guilds": [{"id": "777", "name": "Guild"}],
    }
    assert discord_server.auth_headers[-1] == f"Bearer {_USER_TOKEN}"
    posted = json.loads(backend.post_message("555", "hello"))
    assert posted == {"ok": True, "id": "m-1"}
    assert discord_server.webhook_posts == [("wait=true", {"content": "hello", "tts": False})]

    # A fresh agent reloads the user sign-in from config.
    reloaded = DiscordAgent()
    assert reloaded._backend._user_auth and reloaded._backend.connect()
    assert reloaded._backend.connection_info.endswith("(user sign-in)")


def test_user_sign_in_refuses_bot_only_features(discord_server: _DiscordServer) -> None:
    """Bot-only tools, other channels, replies and poll mode say a bot token is needed."""
    agent = DiscordAgent()
    tools = auth_tools(agent)
    _approve(_start(tools))
    assert finish_tool(tools["finish_discord_auth"])["ok"] is True
    backend = agent._backend
    for result in (
        backend.list_channels("777"),
        backend.get_channel("555"),
        backend.get_channel_messages("555"),
        backend.edit_message("555", "1", "x"),
        backend.delete_message("555", "1"),
        backend.add_reaction("555", "1", "x"),
        backend.create_thread("555", "1", "t"),
        backend.list_guild_members("777"),
        backend.create_invite("555"),
    ):
        error = json.loads(result)
        assert error["ok"] is False and "authenticate_discord(bot_token=" in error["error"]
    other = json.loads(backend.post_message("556", "hi"))
    assert other["ok"] is False and "only to channel 555" in other["error"]
    reply = json.loads(backend.post_message("555", "hi", reply_to="9"))
    assert reply["ok"] is False and "cannot reply" in reply["error"]
    assert backend.find_channel("general") is None
    assert discord_server.webhook_posts == []

    with pytest.raises(SystemExit):
        _make_backend()

    _webhook_config.clear()
    missing = json.loads(backend.post_message("555", "hi"))
    assert missing["ok"] is False and "No Discord webhook" in missing["error"]


def test_finish_denied_and_rejected(
    discord_server: _DiscordServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """finish reports no session, a sign-in still open, a denial, and a token Discord rejects."""
    tools = auth_tools(DiscordAgent())
    assert "failed" in json.loads(tools["finish_discord_auth"]())["error"]

    started = json.loads(_start(tools))
    state = parse_qs(urlsplit(started["verification_uri"]).query)["state"][0]
    # While the user has not approved yet, finish answers "pending" after
    # waiting ``_FINISH_WAIT_S`` for the callback; shorten that one wait
    # (the later calls keep the default so the landed callback is seen).
    with monkeypatch.context() as patch:
        patch.setattr(_device_auth, "_FINISH_WAIT_S", 0.2)
        pending = json.loads(tools["finish_discord_auth"]())
    assert pending["ok"] is False and pending["status"] == "pending"
    assert "has not been approved yet" in pending["error"]
    refused = requests.get(
        _oauth_apps.LOOPBACK_REDIRECT_URI,
        params={"error": "access_denied", "state": state},
        timeout=10,
    )
    assert refused.status_code == 200
    denied = finish_tool(tools["finish_discord_auth"])
    assert denied["ok"] is False and "access_denied" in denied["error"]

    for bad in ("bad", "html-token"):
        discord_server.token_answer = {**discord_server.token_answer, "access_token": bad}
        _approve(_start(tools))
        rejected = finish_tool(tools["finish_discord_auth"])
        assert rejected["ok"] is False and "rejected the new token" in rejected["error"]
    assert not _config.path.exists() and not _webhook_config.path.exists()


def test_finish_reports_unreachable_api(
    discord_server: _DiscordServer, refusing_port: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A refused /users/@me probe is reported and nothing is stored."""
    monkeypatch.setenv("DISCORD_API_BASE", f"http://127.0.0.1:{refusing_port}/api/v10")
    tools = auth_tools(DiscordAgent())
    _approve(_start(tools))
    result = finish_tool(tools["finish_discord_auth"])
    assert result["ok"] is False and "unreachable" in result["error"]
    assert not _config.path.exists()


def test_webhook_failures_hide_the_url(discord_server: _DiscordServer, refusing_port: int) -> None:
    """Failed webhook posts report the failure without leaking the webhook URL."""
    agent = DiscordAgent()
    tools = auth_tools(agent)
    _approve(_start(tools))
    assert finish_tool(tools["finish_discord_auth"])["ok"] is True
    stored = _webhook_config.load() or {}
    for url in (
        f"{discord_server.base_url}/api/webhooks/901/wrong-secret",
        f"http://127.0.0.1:{refusing_port}/api/webhooks/901/refused-secret",
    ):
        _webhook_config.save({**stored, "url": url})
        result = agent._backend.post_message("555", "hi")
        assert json.loads(result)["ok"] is False and "webhook post failed" in result
        assert "secret" not in result
    # A webhook file that does not name the stored sign-in is not that sign-in's webhook.
    _webhook_config.save({**stored, "sign_in": "another"})
    assert "No Discord webhook is stored" in agent._backend.post_message("555", "hi")
    # A sign-in stored before sign-ins were tagged names none on either side: still one pair.
    profile = json.loads(_config.path.read_text())
    del profile["sign_in"]
    _config.path.write_text(json.dumps(profile))
    _webhook_config.save({key: value for key, value in stored.items() if key != "sign_in"})
    untagged = DiscordAgent()
    assert json.loads(untagged._backend.post_message("555", "hi"))["ok"] is True
    assert json.loads(auth_tools(untagged)["check_discord_auth"]())["webhook_channel_id"] == "555"


def test_storage_failure_is_reported(
    discord_server: _DiscordServer, isolated_kiss_home: Path
) -> None:
    """A config directory that cannot be created fails finish cleanly."""
    tools = auth_tools(DiscordAgent())
    _approve(_start(tools))
    blocker = _config.path.parent
    shutil.rmtree(blocker)  # the sign-in that started keeps its generation in there
    blocker.write_text("not a directory")
    result = finish_tool(tools["finish_discord_auth"])
    assert result["ok"] is False and "storing the sign-in failed" in result["error"]


def test_sign_in_without_webhook_and_bot_token_path(discord_server: _DiscordServer) -> None:
    """A grant without a webhook stores no webhook; a bot token replaces the sign-in."""
    discord_server.token_answer = {
        k: v for k, v in discord_server.token_answer.items() if k != "webhook"
    }
    agent = DiscordAgent()
    tools = auth_tools(agent)
    _approve(_start(tools))
    assert finish_tool(tools["finish_discord_auth"])["webhook_channel_id"] == ""
    assert not _webhook_config.path.exists()
    assert "webhook_channel_id" not in json.loads(tools["check_discord_auth"]())

    # Starting a sign-in and then storing a bot token cancels the sign-in.
    json.loads(_start(tools))
    assert json.loads(tools["authenticate_discord"](bot_token=_BOT_TOKEN))["ok"] is True
    assert "no sign-in in progress" in ConsentSession.finish("discord")[1]
    assert json.loads(_config.path.read_text())["bot_token"] == _BOT_TOKEN
    assert not agent._backend._user_auth
    assert discord_server.auth_headers[-1] == f"Bot {_BOT_TOKEN}"
    assert json.loads(tools["check_discord_auth"]())["auth"] == "bot"
    assert _make_backend()._token == _BOT_TOKEN

    assert tools["clear_discord_auth"]() == "Discord authentication cleared."
    assert not _config.path.exists() and not agent._is_authenticated()


def _expire_stored_token() -> dict[str, str]:
    """Rewrite config.json so the stored user token is already expired.

    Returns:
        The rewritten config dict.
    """
    cfg = _config.load_metadata()
    assert cfg is not None and cfg["refresh_token"] == "user-refresh-token"
    cfg["expires_at"] = str(time.time() - 60)
    _config.save(cfg)
    return cfg


def test_legacy_expired_token_is_refreshed_on_load(discord_server: _DiscordServer) -> None:
    """Loading an expired legacy user token rotates it with the public client."""
    tools = auth_tools(DiscordAgent())
    _approve(_start(tools))
    assert finish_tool(tools["finish_discord_auth"])["ok"] is True
    _expire_stored_token()
    discord_server.token_answer = {
        "access_token": "rotated-user-token",
        "refresh_token": "user-refresh-token-2",
        "expires_in": 3600,
        "token_type": "Bearer",
    }

    agent = DiscordAgent()  # legacy mode: _load_legacy_config refreshes
    assert agent._backend._user_auth and agent._backend._token == "rotated-user-token"
    assert len(discord_server.token_forms) == 2
    refresh = discord_server.token_forms[1]
    assert refresh == {
        "grant_type": "refresh_token",
        "refresh_token": "user-refresh-token",
        "client_id": "kiss-discord-app",
    }
    stored = json.loads(_config.path.read_text())
    assert stored["auth_mode"] == "user" and stored["client_id"] == "kiss-discord-app"
    assert stored["access_token"] == "rotated-user-token"
    assert stored["refresh_token"] == "user-refresh-token-2"
    assert abs(float(stored["expires_at"]) - (time.time() + 3600)) < 60

    # A token that is still valid is not refreshed again.
    DiscordAgent()
    assert len(discord_server.token_forms) == 2


def test_legacy_refused_refresh_keeps_the_old_token(
    discord_server: _DiscordServer, refusing_port: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A refused or unreachable refresh leaves config.json and the token alone."""
    tools = auth_tools(DiscordAgent())
    _approve(_start(tools))
    assert finish_tool(tools["finish_discord_auth"])["ok"] is True
    expired = _expire_stored_token()

    # Discord answers the refresh grant with an error body.
    discord_server.token_answer = {"error": "invalid_grant"}
    agent = DiscordAgent()
    assert discord_server.token_forms[-1]["grant_type"] == "refresh_token"
    assert agent._backend._token == _USER_TOKEN
    assert json.loads(_config.path.read_text()) == expired

    # The token endpoint is unreachable.
    monkeypatch.setenv("DISCORD_OAUTH_BASE", f"http://127.0.0.1:{refusing_port}")
    agent = DiscordAgent()
    assert agent._backend._token == _USER_TOKEN
    assert json.loads(_config.path.read_text()) == expired
    # The still-stored token keeps working against the API.
    assert json.loads(auth_tools(agent)["check_discord_auth"]())["auth"] == "user"


def test_second_sign_in_without_webhook_clears_the_old_webhook(
    discord_server: _DiscordServer,
) -> None:
    """A new grant without a channel choice stops posting through the old webhook."""
    agent = DiscordAgent()
    tools = auth_tools(agent)
    _approve(_start(tools))
    assert finish_tool(tools["finish_discord_auth"])["webhook_channel_id"] == "555"
    assert _webhook_config.path.exists()

    discord_server.token_answer = {
        k: v for k, v in discord_server.token_answer.items() if k != "webhook"
    }
    _approve(_start(tools))
    done = finish_tool(tools["finish_discord_auth"])
    assert done["ok"] is True and done["webhook_channel_id"] == ""
    assert not _webhook_config.path.exists()
    missing = json.loads(agent._backend.post_message("555", "hi"))
    assert missing["ok"] is False and "No Discord webhook" in missing["error"]
    assert discord_server.webhook_posts == []
    assert "webhook_channel_id" not in json.loads(tools["check_discord_auth"]())


def test_migration_scrubs_every_refresh_field(
    discord_server: _DiscordServer, muse_env: Path
) -> None:
    """Migrating to the vault removes the refresh token and its expiry/client metadata too."""
    secrets = {
        "access_token": _USER_TOKEN,
        "refresh_token": "user-refresh-token",
        "expires_at": str(time.time() + 3600),
        "client_id": "kiss-discord-app",
    }
    _config.save({"auth_mode": "user", "application_id": "app-1", **secrets})
    assert DiscordChannelBackend()._wire_muse() is True
    assert json.loads(_config.path.read_text()) == {"auth_mode": "user", "application_id": "app-1"}

    # Nothing but secrets stored: the file goes away.
    _config.save(secrets)
    assert DiscordChannelBackend()._wire_muse() is True
    assert not _config.path.exists()


_CLEAR = """
from kiss.agents.third_party_agents.discord.discord_sea import DiscordAgent
print({tool.__name__: tool for tool in DiscordAgent()._get_auth_tools()}["clear_discord_auth"]())
"""


def _clear_here() -> str:
    """Clear the sign-in through another agent of this process."""
    return str(auth_tools(DiscordAgent())["clear_discord_auth"]())


def _clear_elsewhere() -> str:
    """Clear the sign-in in another process, as a second KISS of the same user does."""
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(entry for entry in sys.path if entry)}
    done = subprocess.run(
        [sys.executable, "-c", _CLEAR], env=env, capture_output=True, text=True, timeout=120
    )
    return done.stdout.strip() or done.stderr[-2000:]


@pytest.mark.parametrize("clear", [_clear_here, _clear_elsewhere])
def test_clear_during_validation_is_not_undone(
    discord_server: _DiscordServer, clear: Callable[[], str]
) -> None:
    """A sign-in cleared while Discord validates its token is not stored afterwards.

    ``finish_discord_auth`` claims the session before the ``/users/@me``
    read, so a clear that lands during that read finds no session to
    cancel; the finish used to store the grant all the same, bringing
    back the sign-in the user had just cleared.  A clear made by another
    process was then counted in that process's memory only.
    """
    tools = auth_tools(DiscordAgent())
    _approve(_start(tools))
    hold = HoldAt(discord_sea._probe_user.__code__, timeout=120)
    with traced_worker(hold) as pool:
        finishing = pool.submit(finish_tool, tools["finish_discord_auth"])
        assert hold.held.wait(10)
        assert clear() == "Discord authentication cleared."
        hold.release.set()
        result = finishing.result(timeout=20)
    assert result["ok"] is False and "cleared or replaced" in result["error"]
    assert not _config.path.exists() and not _webhook_config.path.exists()


def test_newer_sign_in_wins_over_one_still_being_validated(discord_server: _DiscordServer) -> None:
    """Of two sign-ins validated at once, the one started last is stored, also when stored last.

    Both had read one count of the account's changes: the older one,
    stored first, made the newer one look replaced.
    """
    first, second = auth_tools(DiscordAgent()), auth_tools(DiscordAgent())
    _approve(_start(first))
    older = HoldAt(discord_sea._probe_user.__code__)
    newer = HoldAt(discord_sea._probe_user.__code__)
    with traced_worker(older) as older_pool:
        finishing_older = older_pool.submit(finish_tool, first["finish_discord_auth"])
        assert older.held.wait(10)
        discord_server.token_answer = {**discord_server.token_answer, "refresh_token": "refresh-b"}
        _approve(_start(second))
        with traced_worker(newer) as newer_pool:
            finishing_newer = newer_pool.submit(finish_tool, second["finish_discord_auth"])
            assert newer.held.wait(10)
            older.release.set()
            late = finishing_older.result(timeout=20)
            newer.release.set()
            stored = finishing_newer.result(timeout=20)
    assert late["ok"] is False and "cleared or replaced" in late["error"]
    assert stored["ok"] is True
    assert json.loads(_config.path.read_text())["refresh_token"] == "refresh-b"


def test_of_two_sign_ins_started_at_once_the_later_one_can_be_stored(
    discord_server: _DiscordServer,
) -> None:
    """Two overlapping starts leave one active sign-in, and it is the one that is stored.

    The first start is held where it builds its session, its generation
    named, until the second has asked for the account's lock.  The second
    used to run to its end meanwhile; the first then replaced it as the
    active sign-in, with a generation the second had superseded: neither
    could be stored.
    """
    first, second = auth_tools(DiscordAgent()), auth_tools(DiscordAgent())
    hold = HoldAt(_device_auth.LoopbackPkceSession.__init__.__code__)
    with ThreadPoolExecutor(1) as other, traced_worker(hold) as pool:
        starting = pool.submit(_start, first)
        assert hold.held.wait(10)
        with asking_for_config_lock(_webhook_config.path) as asked:
            starting_later = other.submit(_start, second)
            assert asked.wait(10)
        assert not starting_later.done()
        hold.release.set()
        assert json.loads(starting.result(timeout=20))["status"] == "consent_required"
        later = starting_later.result(timeout=20)
    _approve(later)
    assert finish_tool(second["finish_discord_auth"])["ok"] is True


def _stop_at_the_first_call(seen: list[int], _frame_locals: dict[str, Any]) -> bool:
    """A *matching* of :class:`Pause` that holds nobody: the first call it sees gets a Stop."""
    if not seen:
        seen.append(inject_async_exception(threading.get_ident(), KeyboardInterrupt))
    return False


def test_sign_in_stopped_after_its_profile_is_saved_keeps_its_webhook(
    discord_server: _DiscordServer,
) -> None:
    """A second sign-in interrupted once its profile is stored is left with its own webhook.

    The Stop lands where the lock of ``config.json`` is released, the
    profile written.  Every failure of that store used to put the
    previous webhook back, so the new profile got the channel of the
    sign-in it had replaced.
    """
    tools = auth_tools(DiscordAgent())
    _approve(_start(tools))
    assert finish_tool(tools["finish_discord_auth"])["ok"] is True
    answer = discord_server.token_answer
    discord_server.token_answer = {
        **answer,
        "refresh_token": "refresh-b",
        "webhook": {**answer["webhook"], "channel_id": "666"},
    }
    _approve(_start(tools))
    stop = functools.partial(_stop_at_the_first_call, [])
    with Pause(unlock.__code__, stop), ThreadPoolExecutor(1) as pool:
        with pytest.raises(KeyboardInterrupt):
            pool.submit(finish_tool, tools["finish_discord_auth"]).result(timeout=20)
    assert json.loads(_config.path.read_text())["refresh_token"] == "refresh-b"
    status = json.loads(auth_tools(DiscordAgent())["check_discord_auth"]())
    assert status["webhook_channel_id"] == "666"


def test_clear_that_follows_a_sign_in_being_stored_is_not_undone(
    discord_server: _DiscordServer,
) -> None:
    """A clear that arrives while a sign-in is being stored leaves the agent signed out.

    The finish is held where it releases the lock of ``config.json``,
    its profile saved, until the clear has asked for the account's lock.
    It used to wire the agent's backend after it had left the account's
    lock, and the clear reset the backend before it took that lock: the
    finish signed the cleared agent in again.
    """
    agent = DiscordAgent()
    tools = auth_tools(agent)
    _approve(_start(tools))
    hold = HoldAt(unlock.__code__)
    with ThreadPoolExecutor(1) as other, traced_worker(hold) as pool:
        finishing = pool.submit(finish_tool, tools["finish_discord_auth"])
        assert hold.held.wait(10)
        with asking_for_config_lock(_webhook_config.path) as asked:
            clearing = other.submit(tools["clear_discord_auth"])
            assert asked.wait(10)
        assert not clearing.done()
        hold.release.set()
        assert finishing.result(timeout=20)["ok"] is True
        assert clearing.result(timeout=20) == "Discord authentication cleared."
    assert not agent._is_authenticated() and not agent._backend._user_auth
    assert not _config.path.exists() and not _webhook_config.path.exists()


def test_bot_token_ends_the_webhook_of_the_user_sign_in(discord_server: _DiscordServer) -> None:
    """A bot token that replaces a user sign-in takes that sign-in's webhook with it.

    The webhook file stayed: the status named its channel for the bot,
    and a backend still in user mode went on posting through it.
    """
    tools = auth_tools(DiscordAgent())
    _approve(_start(tools))
    assert finish_tool(tools["finish_discord_auth"])["ok"] is True
    user_backend = DiscordAgent()._backend  # of the user sign-in, made before the bot token
    assert json.loads(tools["authenticate_discord"](bot_token=_BOT_TOKEN))["ok"] is True
    assert "webhook_channel_id" not in json.loads(tools["check_discord_auth"]())
    assert not _webhook_config.path.exists()
    refused = json.loads(user_backend.post_message("555", "hi"))
    assert refused["ok"] is False and "No Discord webhook is stored" in refused["error"]
    assert discord_server.webhook_posts == []


def test_overlapping_sign_ins_store_one_sign_in(discord_server: _DiscordServer) -> None:
    """Two sign-ins finishing at once leave one's profile with that one's webhook.

    The first finish is held where it asks for the webhook file's lock
    while the second sign-in runs to its end.  The first used to have
    saved its profile by then and wrote its webhook afterwards, next to
    the second one's profile.  Now that lock is taken before either
    write, and the first finish, which the second one superseded while
    it waited, is refused.
    """
    first, second = auth_tools(DiscordAgent()), auth_tools(DiscordAgent())
    _approve(_start(first))
    hold = HoldAt(config_file_lock.__wrapped__.__code__, path=_webhook_config.path)  # type: ignore[attr-defined]
    with traced_worker(hold) as pool:
        finishing = pool.submit(finish_tool, first["finish_discord_auth"])
        assert hold.held.wait(10)
        answer = discord_server.token_answer
        discord_server.token_answer = {
            **answer,
            "refresh_token": "refresh-b",
            "webhook": {**answer["webhook"], "channel_id": "666"},
        }
        _approve(_start(second))
        assert finish_tool(second["finish_discord_auth"])["ok"] is True
        hold.release.set()
        late = finishing.result(timeout=20)
    assert late["ok"] is False and "cleared or replaced" in late["error"]
    profile = json.loads(_config.path.read_text())["refresh_token"]
    webhook = (_webhook_config.load() or {}).get("channel_id")
    assert (profile, webhook) == ("refresh-b", "666")


def test_status_read_across_a_replaced_sign_in_is_not_a_mix_of_the_two(
    discord_server: _DiscordServer,
) -> None:
    """A status check that a second sign-in overtakes says so instead of mixing the two.

    The check is held where it looks the user up, and a second sign-in
    with another channel is stored meanwhile.  The answer used to name
    the user of the first sign-in with the channel of the second.
    """
    first, second = auth_tools(DiscordAgent()), auth_tools(DiscordAgent())
    _approve(_start(first))
    assert finish_tool(first["finish_discord_auth"])["ok"] is True
    hold = HoldAt(DiscordChannelBackend._get.__code__)
    with traced_worker(hold) as pool:
        checking = pool.submit(first["check_discord_auth"])
        assert hold.held.wait(10)
        webhook = {**discord_server.token_answer["webhook"], "channel_id": "666"}
        discord_server.token_answer = {**discord_server.token_answer, "webhook": webhook}
        _approve(_start(second))
        assert finish_tool(second["finish_discord_auth"])["ok"] is True
        hold.release.set()
        status = json.loads(checking.result(timeout=20))
    assert status["ok"] is False and "changed during this check" in status["error"]
    # An agent built before the second sign-in was stored still holds the first one's
    # token.  Its check read the account of that token and the channel of the second
    # sign-in: nothing changed during the check, so it answered ok with the two mixed.
    stale = auth_tools(DiscordAgent())
    _approve(_start(second))
    assert finish_tool(second["finish_discord_auth"])["ok"] is True
    replaced = json.loads(stale["check_discord_auth"]())
    assert replaced["ok"] is False and "replaced after this agent loaded it" in replaced["error"]
    assert json.loads(second["check_discord_auth"]())["webhook_channel_id"] == "666"


def test_failed_webhook_write_keeps_the_previous_sign_in(discord_server: _DiscordServer) -> None:
    """A sign-in whose webhook cannot be stored does not replace the stored profile."""
    agent = DiscordAgent()
    tools = auth_tools(agent)
    _approve(_start(tools))
    assert finish_tool(tools["finish_discord_auth"])["ok"] is True
    before = _config.path.read_text()
    discord_server.token_answer = {**discord_server.token_answer, "refresh_token": "refresh-b"}
    _approve(_start(tools))
    shutil.rmtree(_webhook_config.path.parent)
    _webhook_config.path.parent.write_text("not a directory")
    result = finish_tool(tools["finish_discord_auth"])
    assert result["ok"] is False and "storing the sign-in failed" in result["error"]
    assert _config.path.read_text() == before
    # Where the webhook cannot even be locked, the user's tool and a new sign-in answer so.
    refused = json.loads(agent._backend.post_message("555", "hi"))
    assert refused == {"ok": False, "error": "The Discord webhook cannot be read: FileExistsError"}
    assert discord_server.webhook_posts == []
    assert "cannot start the Discord sign-in" in json.loads(_start(tools))["error"]


def test_rejected_bot_token_keeps_the_user_sign_in(discord_server: _DiscordServer) -> None:
    """A bot token Discord rejects leaves the agent on the sign-in it had."""
    agent = DiscordAgent()
    tools = auth_tools(agent)
    _approve(_start(tools))
    assert finish_tool(tools["finish_discord_auth"])["ok"] is True
    assert json.loads(tools["authenticate_discord"](bot_token="wrong-token"))["ok"] is False
    assert (agent._backend._token, agent._backend._user_auth) == (_USER_TOKEN, True)
    assert json.loads(tools["check_discord_auth"]())["auth"] == "user"


def test_poll_backend_connects_as_the_identity_it_was_made_with(
    discord_server: _DiscordServer,
) -> None:
    """The connect after ``_make_backend`` validates the bot identity the factory checked.

    It used to load the config a second time, so a user sign-in that
    landed in between entered poll mode past the factory's bot-only check.
    """
    _config.save({"bot_token": _BOT_TOKEN})
    backend = _make_backend()
    _config.save({"auth_mode": "user", "access_token": _USER_TOKEN})
    assert backend.connect() is True
    assert (backend._token, backend._user_auth) == (_BOT_TOKEN, False)


def test_missing_client_id(discord_server: _DiscordServer, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without a client ID the sign-in names the environment variable."""
    monkeypatch.delenv("KISS_DISCORD_CLIENT_ID")
    result = json.loads(auth_tools(DiscordAgent())["authenticate_discord"]())
    assert result["ok"] is False and "KISS_DISCORD_CLIENT_ID" in result["error"]
    with pytest.raises(SystemExit):
        _make_backend()


def test_prompt_describes_click_allow_sign_in() -> None:
    """The prompt names the sign-in tools, the scope, and the bot-token form once."""
    prompt = DiscordAgent.channel_system_prompt
    assert "authenticate_discord()" in prompt
    assert "finish_discord_auth()" in prompt
    assert "webhook.incoming" in prompt
    assert prompt.count("authenticate_discord(bot_token=...)") == 1
    assert "developers/applications" not in prompt


MUSE_POLICY = loopback_policy("discord")


def test_muse_sign_in_uses_vault(discord_server: _DiscordServer, muse_env: Path) -> None:
    """In Muse mode the grant goes to the vault and only a surrogate stays here."""
    from kiss.agents.third_party_agents.muse_auth.client import vault_has_credentials

    # A legacy user sign-in migrates into the vault as a bearer on
    # first use: building the agent exposes the tools but wires
    # nothing (no daemon round trip).
    _config.save({"auth_mode": "user", "access_token": _USER_TOKEN})
    migrated = DiscordAgent()
    assert migrated._backend._user_auth and migrated._is_authenticated()
    assert not migrated._backend._muse and not vault_has_credentials("discord")
    # The status tool is the first use: it reports the signed-in
    # account (wiring the surrogate) instead of asking to sign in.
    status = json.loads(auth_tools(migrated)["check_discord_auth"]())
    assert status["ok"] is True and status["auth"] == "user", status
    assert migrated._backend._muse and vault_has_credentials("discord")
    assert json.loads(_config.path.read_text()) == {"auth_mode": "user"}
    # Cached tools keep working on retries with the one surrogate.
    list_guilds = tools_by_name(migrated)["list_guilds"]
    surrogate = migrated._backend._token
    for _ in range(2):
        assert json.loads(list_guilds())["ok"] is True
        assert discord_server.auth_headers[-1] == f"Bearer {_USER_TOKEN}"
    assert migrated._backend._token == surrogate

    agent = DiscordAgent()
    tools = auth_tools(agent)
    _approve(_start(tools))
    assert finish_tool(tools["finish_discord_auth"])["ok"] is True
    assert vault_has_credentials("discord")
    sign_in = (_webhook_config.load() or {})["sign_in"]  # the two files name one sign-in
    assert json.loads(_config.path.read_text()) == {"auth_mode": "user", "sign_in": sign_in}
    backend = agent._backend
    assert backend._muse and backend._user_auth
    assert backend._token.startswith("muse-sgt.discord.")
    assert json.loads(backend.list_guilds())["ok"] is True
    # The daemon swapped the surrogate for the real user token.
    assert discord_server.auth_headers[-1] == f"Bearer {_USER_TOKEN}"

    rewired = DiscordAgent()
    assert rewired._backend._user_auth and rewired._is_authenticated()
    assert json.loads(rewired._backend.list_guilds())["ok"] is True
    assert rewired._backend._muse

    assert tools["clear_discord_auth"]() == "Discord authentication cleared."
    assert not vault_has_credentials("discord")


def test_muse_clear_during_the_first_use_of_a_backend_is_not_undone(
    discord_server: _DiscordServer, muse_env: Path
) -> None:
    """A clear that arrives while an agent's backend is wired on its first use leaves it cleared.

    The first use is held where it builds the boundary session, until the
    clear has asked for the lock of ``config.json``.  The backend used to
    be wired after that lock was left: the clear ran in between, and the
    first use then marked the cleared backend as wired.
    """
    from kiss.agents.third_party_agents.muse_auth.client import MuseBoundarySession

    tools = auth_tools(DiscordAgent())
    _approve(_start(tools))
    assert finish_tool(tools["finish_discord_auth"])["ok"] is True
    agent = DiscordAgent()  # wired on its first use
    hold = HoldAt(MuseBoundarySession.__init__.__code__)
    with ThreadPoolExecutor(1) as other, traced_worker(hold) as pool:
        using = pool.submit(agent._backend.list_guilds)
        assert hold.held.wait(10)
        with asking_for_config_lock(_config.path) as asked:
            clearing = other.submit(auth_tools(agent)["clear_discord_auth"])
            assert asked.wait(10)
        assert not clearing.done()
        hold.release.set()
        using.result(timeout=20)
        assert clearing.result(timeout=20) == "Discord authentication cleared."
    backend = agent._backend
    assert not backend._muse and not backend._token and not agent._is_authenticated()


def test_muse_migrates_refreshable_legacy_sign_in(
    discord_server: _DiscordServer, muse_env: Path
) -> None:
    """A legacy sign-in with a refresh token becomes a daemon-refreshed vault entry."""
    from kiss.agents.third_party_agents.muse_auth._common import muse_auth_dir

    expires_at = time.time() + 3600
    _config.save(
        {
            "auth_mode": "user",
            "access_token": _USER_TOKEN,
            "refresh_token": "user-refresh-token",
            "expires_at": str(expires_at),
            "client_id": "kiss-discord-app",
        }
    )
    agent = DiscordAgent()
    assert agent._backend._user_auth and agent._is_authenticated()
    # The migration runs on the first request, which the daemon
    # serves by spending the migrated access token for the surrogate.
    assert not agent._backend._muse
    assert json.loads(agent._backend.list_guilds())["ok"] is True
    assert agent._backend._muse
    assert discord_server.auth_headers[-1] == f"Bearer {_USER_TOKEN}"
    stored = json.loads((muse_auth_dir() / "vault" / "discord.json").read_text())
    info = stored["authorized_user_info"]
    assert info["kind"] == "oauth2_refresh_token"
    assert info["token_url"] == f"{discord_server.base_url}/api/oauth2/token"
    assert info["client_id"] == "kiss-discord-app"
    assert info["access_token"] == _USER_TOKEN
    assert info["refresh_token"] == "user-refresh-token"
    assert abs(float(info["expires_at"]) - expires_at) < 1
    # Every secret and its refresh metadata left config.json.
    assert json.loads(_config.path.read_text()) == {"auth_mode": "user"}
    # The daemon spends the migrated access token for the surrogate.
    assert json.loads(agent._backend.list_guilds())["ok"] is True
    assert discord_server.auth_headers[-1] == f"Bearer {_USER_TOKEN}"
