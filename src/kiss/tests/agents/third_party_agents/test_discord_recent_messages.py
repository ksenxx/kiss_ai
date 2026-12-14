# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of ``DiscordChannelBackend.recent_messages`` — no mocks.

A local Discord-shaped HTTP server holds the servers, channels and messages a
test gives it and records every request.  ``DISCORD_API_BASE`` points the
backend at it, and the backend is the one of ``DiscordAgent()`` with a stored
bot token, never connected: what the reader's caller
(:func:`kiss.agents.third_party_agents.recent_messages.channel_messages`) uses.

The reader looks no name up (authors, channels and servers come with the
listings), so there is no name cache to test.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import requests

from kiss.agents.third_party_agents._channel_agent_utils import derive_state_path
from kiss.agents.third_party_agents.discord.discord_sea import DiscordAgent, _config
from kiss.tests.agents.third_party_agents.muse_test_utils import loopback_policy
from kiss.tests.agents.third_party_agents.recording_http import (
    RecordingHandler,
    RecordingServer,
    serving,
)

# Policy of the ``muse_env`` fixture: reads pass, a write would ask the user.
MUSE_POLICY = loopback_policy("discord")

_TOKEN = "bot-token"
_BOT_ID = "900"
_DAY = 86400.0
_NOW = 1_796_700_000.0  # the ages of the test messages count back from here
_SINCE = _NOW - 3 * _DAY


def _snowflake(age: float) -> str:
    """Return a Discord id made *age* seconds before ``_NOW``."""
    return str((int((_NOW - age) * 1000) - 1420070400000) << 22)


def _channel(ident: str, name: str, age: float, kind: int = 0) -> dict[str, Any]:
    """Return a channel object whose last message is *age* seconds older than ``_NOW``."""
    return {"id": ident, "type": kind, "name": name, "last_message_id": _snowflake(age)}


def _message(age: float, content: str, **fields: Any) -> dict[str, Any]:
    """Return a message object that Ann wrote *age* seconds before ``_NOW``."""
    author = {"id": "1", "username": "ann", "global_name": "Ann Lee"}
    return {"id": _snowflake(age), "type": 0, "content": content, "author": author, **fields}


def _entry(age: float, sender: str, where: str, text: str, mine: bool = False) -> dict[str, Any]:
    """Return the reader's entry for a message written *age* seconds before ``_NOW``."""
    return {"time": _NOW - age, "sender": sender, "where": where, "text": text, "mine": mine}


def _files(home: Path) -> dict[str, bytes]:
    """Return the content of every file under *home*, by relative path."""
    return {str(p.relative_to(home)): p.read_bytes() for p in home.rglob("*") if p.is_file()}


class _DiscordServer(RecordingServer):
    """Local Discord API: a test sets the servers, each one's channels, each channel's messages.

    An answer is the JSON array of the listing, of which a request with a ``limit``
    gets that many entries from the top, or ``(status, error object)``.
    """

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _DiscordHandler)
        self.guilds: Any = [{"id": "1", "name": "Lab"}]
        self.channels: dict[str, Any] = {}
        self.messages: dict[str, Any] = {}


class _DiscordHandler(RecordingHandler):
    """Records every request and answers the reader's four GETs for the bot token."""

    server: _DiscordServer  # type: ignore[assignment]

    def do_GET(self) -> None:  # noqa: N802 - http.server naming
        """Answer as Discord does; a path the test gave no answer for breaks the request."""
        entry = self.record_request(None)
        path, limit = entry["path"], entry["query"].get("limit")
        ident = path.split("/")[2]
        if self.headers.get("Authorization") != f"Bot {_TOKEN}":
            self._json(401, {"message": "401: Unauthorized", "code": 0})
        elif path == "/users/@me":
            self._json(200, {"id": _BOT_ID, "username": "kissbot"})
        else:
            if path == "/users/@me/guilds":
                answer = self.server.guilds
            elif path.startswith("/guilds/"):
                answer = self.server.channels[ident]
            else:
                answer = self.server.messages[ident]
            status, body = answer if isinstance(answer, tuple) else (200, answer)
            self._json(status, body[: int(limit[0])] if limit and status == 200 else body)

    # A write would be recorded too, and fail the tests' check of the methods.
    do_POST = do_PUT = do_PATCH = do_DELETE = do_GET  # noqa: N815


@pytest.fixture()
def discord(isolated_kiss_home: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[_DiscordServer]:
    """Run the stand-in, point the backend at it and store a bot token (Muse-auth off)."""
    with serving(_DiscordServer()) as server:
        monkeypatch.setenv("DISCORD_API_BASE", server.base_url)
        monkeypatch.setenv("KISS_MUSE_AUTH", "0")
        _config.save({"bot_token": _TOKEN})
        yield server


def test_reads_the_active_channels_newest_first(
    discord: _DiscordServer, isolated_kiss_home: Path
) -> None:
    """Every field is mapped, the newest message leads, and the read sends GETs and keeps nothing.

    No request goes to a category, a forum, a channel nobody wrote in or one silent for
    four days.  Left out: a voice channel the bot may not open, a join, a thread notice,
    a message whose text Discord blanked and one older than the window.
    """
    discord.guilds = [{"id": "1", "name": "Lab"}, {"id": "2", "name": "Home"}]
    discord.channels = {
        "1": [
            _channel("11", "dev", 60),
            {"id": "12", "type": 4, "name": "Text Channels"},
            _channel("13", "quiet", 4 * _DAY),
            {"id": "14", "type": 0, "name": "empty", "last_message_id": None},
            _channel("15", "ideas", 5, kind=15),
        ],
        "2": [_channel("21", "news", 10, kind=5), _channel("22", "Lounge", 20, kind=2)],
    }
    discord.messages = {
        "11": [
            _message(60, "Can you review\nthe parser fix?"),
            _message(90, "", type=7),
            _message(100, "release notes", type=18),
            _message(120, ""),
            _message(130, " \n"),
            _message(200, "merged", type=19, author={"id": _BOT_ID, "username": "kissbot"}),
            _message(4 * _DAY, "last week's plan"),
        ],
        "21": [_message(10, "v2 is out")],
        "22": (403, {"message": "Missing Access", "code": 50001}),
    }
    # The cursor file of a gateway poller of #dev, next to the stored token.
    cursor_file = derive_state_path(DiscordAgent, "Discord", "", "dev")
    cursor_file.write_text('{"cursor": "42"}')
    backend = DiscordAgent()._backend
    state, files = dict(vars(backend)), _files(isolated_kiss_home)

    assert backend.recent_messages(_SINCE, 30) == [
        _entry(10, "Ann Lee", "#news (Home)", "v2 is out"),
        _entry(60, "Ann Lee", "#dev (Lab)", "Can you review\nthe parser fix?"),
        _entry(200, "kissbot", "#dev (Lab)", "merged", mine=True),
    ]
    # The channels are read from the most recently active one on.
    assert [(r["method"], r["path"], r["query"]) for r in discord.requests] == [
        ("GET", "/users/@me", {}),
        ("GET", "/users/@me/guilds", {"limit": ["10"]}),
        ("GET", "/guilds/1/channels", {}),
        ("GET", "/guilds/2/channels", {}),
        ("GET", "/channels/21/messages", {"limit": ["100"]}),
        ("GET", "/channels/22/messages", {"limit": ["100"]}),
        ("GET", "/channels/11/messages", {"limit": ["100"]}),
    ]
    # The read keeps nothing: no cursor or id on the backend, no file made or changed.
    assert vars(backend) == state and _files(isolated_kiss_home) == files
    assert cursor_file.read_text() == '{"cursor": "42"}'


def test_limit_and_channel_cap(discord: _DiscordServer) -> None:
    """At most *limit* messages come back, 100 are asked per channel, 40 channels are read.

    Two joins on top of each channel do not use up what a *limit* of two reads of it.
    """
    discord.channels = {"1": [_channel(str(100 + n), f"c{n}", n) for n in range(42)]}
    discord.messages = {
        str(100 + n): [
            _message(n, "", type=7),
            _message(n + 0.25, "", type=7),
            _message(n + 0.5, f"note {n}"),
        ]
        for n in range(42)
    }
    backend = DiscordAgent()._backend

    assert [m["text"] for m in backend.recent_messages(_SINCE, 2)] == ["note 0", "note 1"]
    reads = [r for r in discord.requests if r["path"].endswith("/messages")]
    # The 40 most recently active channels; the two quietest are not asked.
    assert [r["path"] for r in reads] == [f"/channels/{100 + n}/messages" for n in range(40)]
    assert {r["query"]["limit"][0] for r in reads} == {"100"}  # the most Discord serves per call

    assert len(backend.recent_messages(_SINCE, 500)) == 40
    assert discord.requests[-1]["query"] == {"limit": ["100"]}


def test_raises_when_discord_cannot_be_read(
    discord: _DiscordServer, refusing_port: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A refused listing, a failing channel, a rejected token and an unreachable server raise."""
    backend = DiscordAgent()._backend
    limited = {"message": "You are being rate limited.", "retry_after": 1.5, "global": False}
    discord.guilds = (429, limited)
    with pytest.raises(RuntimeError, match="refused a listing: .*rate limited"):
        backend.recent_messages(_SINCE, 30)

    discord.guilds = [{"id": "1", "name": "Lab"}]
    discord.channels = {"1": [_channel("11", "dev", 60)]}
    discord.messages = {"11": (500, {"message": "500: Internal Server Error", "code": 0})}
    with pytest.raises(RuntimeError, match="refused a listing: .*Internal Server Error"):
        backend.recent_messages(_SINCE, 30)

    _config.save({"bot_token": "revoked-token"})
    discord.requests.clear()
    with pytest.raises(RuntimeError, match="rejected the credential: .*401: Unauthorized"):
        DiscordAgent()._backend.recent_messages(_SINCE, 30)
    assert discord.paths() == ["/users/@me"]

    monkeypatch.setenv("DISCORD_API_BASE", f"http://127.0.0.1:{refusing_port}")
    with pytest.raises(requests.ConnectionError):
        DiscordAgent()._backend.recent_messages(_SINCE, 30)


def test_user_sign_in_cannot_read(discord: _DiscordServer) -> None:
    """A user sign-in, which Discord lets read no channel messages, raises before any request."""
    _config.save({"auth_mode": "user", "access_token": "user-token"})
    with pytest.raises(RuntimeError, match="needs a bot token"):
        DiscordAgent()._backend.recent_messages(_SINCE, 30)
    assert discord.requests == []


def test_reads_under_muse_auth(discord: _DiscordServer, muse_env: Path) -> None:
    """Under Muse-auth it raises without a credential; with one, every request passes as a read.

    ``muse_env`` comes after ``discord``, so its ``KISS_MUSE_AUTH=1`` wins; the first
    request enrols the stored token in the vault, and the daemon sends the real one.
    """
    discord.channels = {"1": [_channel("11", "dev", 60)]}
    discord.messages = {"11": [_message(60, "ping")]}
    _config.clear()
    with pytest.raises(RuntimeError, match="No Discord credential"):
        DiscordAgent()._backend.recent_messages(_SINCE, 30)
    assert discord.requests == []

    _config.save({"bot_token": _TOKEN})
    backend = DiscordAgent()._backend
    assert [m["text"] for m in backend.recent_messages(_SINCE, 30)] == ["ping"]
    assert backend._token.startswith("muse-sgt.discord.")
    assert {(r["method"], r["authorization"]) for r in discord.requests} == {
        ("GET", f"Bot {_TOKEN}")
    }
