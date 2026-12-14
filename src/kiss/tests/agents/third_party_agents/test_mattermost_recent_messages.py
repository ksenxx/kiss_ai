# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of ``MattermostChannelBackend.recent_messages``, no mocks.

A local HTTP server answers the four REST routes the reader uses the way
Mattermost documents them, for a user on two teams, and records every
request.  The backend is the one of ``MattermostAgent()`` with a stored
token, which is how the collector of recent messages gets it.  Every read
goes through the Muse-auth driver and a live daemon, the one driver that
does not need ``mattermostdriver``: that package is not a dependency, so
the same calls on the real driver are not run here.
"""

from __future__ import annotations

import calendar
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

import pytest

from kiss.agents.third_party_agents.mattermost.mattermost_sea import (
    _MAX_HISTORY_CHANNELS,
    MattermostAgent,
    MattermostChannelBackend,
    _config,
)
from kiss.tests.agents.third_party_agents.muse_test_utils import loopback_policy
from kiss.tests.agents.third_party_agents.recording_http import (
    RecordingHandler,
    RecordingServer,
    recording_server,
)

# Mattermost binds its credential to the enrolled origin: no extra hosts.
MUSE_POLICY = loopback_policy()

_TOKEN = "mm-token"

# The window the reads below ask for starts at 2026-12-05 09:00 UTC.
_SINCE = float(calendar.timegm((2026, 12, 5, 9, 0, 0)))

# The users ``GET /users/{id}`` knows; the token is ksen's.
_USERS = {
    "id-ksen": {"username": "ksen", "first_name": "Koushik", "last_name": "Sen"},
    "id-ann": {"username": "ann", "first_name": "Ann", "last_name": "Lee"},
    "id-raj": {"username": "raj", "first_name": "", "last_name": ""},
}

# ksen's channels by team; the direct and the group channel belong to no team.
_CHANNELS: dict[str, list[dict[str, str]]] = {
    "eng": [
        {"id": "town", "type": "O", "display_name": "Town Square", "name": "town-square"},
        {"id": "quiet", "type": "O", "display_name": "Off-Topic", "name": "off-topic"},
    ],
    "ops": [{"id": "oncall", "type": "P", "display_name": "", "name": "on-call"}],
    "": [
        {"id": "dm", "type": "D", "display_name": "", "name": "id-ann__id-ksen"},
        {"id": "gm", "type": "G", "display_name": "ann, raj", "name": "9f3c"},
    ],
}

_HOOK = {"from_webhook": "true"}

# (channel, seconds after _SINCE, post), the oldest first.
_POSTS: list[tuple[str, int, dict[str, Any]]] = [
    ("quiet", -2 * 86400, {"user_id": "id-ann", "message": "Shipped on Thursday"}),
    ("town", -60, {"user_id": "id-raj", "message": "Anyone around?"}),
    ("town", 100, {"user_id": "id-ann", "message": "Can you review the parser fix?"}),
    ("town", 200, {"user_id": "id-raj", "type": "system_join_channel", "message": "raj joined."}),
    ("dm", 300, {"user_id": "id-ann", "message": "Lunch at noon?"}),
    ("gm", 400, {"user_id": "id-raj", "message": "Standup moved to 10"}),
    ("oncall", 500, {
        "user_id": "id-ksen", "message": "Build 512 failed",
        "props": {**_HOOK, "override_username": "Jenkins"},
    }),
    ("dm", 600, {"user_id": "id-ksen", "message": "On it"}),
    ("town", 700, {"user_id": "id-ann", "message": "", "file_ids": ["f1"]}),
    ("town", 750, {"user_id": "id-ann", "message": " \n", "file_ids": ["f2"]}),
    ("oncall", 800, {"user_id": "id-ksen", "message": "Deploy finished", "props": _HOOK}),
    ("town", 900, {"user_id": "id-ann", "message": "Who owns the deploy?"}),
]


class _Mattermost(RecordingServer):
    """A recording server with the channels and posts it serves, which a test may add to."""

    def __init__(self, address: tuple[str, int], handler: type) -> None:
        super().__init__(address, handler)
        self.channels = {team: list(channels) for team, channels in _CHANNELS.items()}
        self.posts = list(_POSTS)

    def posts_of(self, channel: str) -> list[dict[str, Any]]:
        """Return the posts of *channel* as the API serves them, the newest first."""
        return [
            {"id": f"{channel}{at}", "create_at": int((_SINCE + at) * 1000), "type": "", **post}
            for where, at, post in reversed(self.posts)
            if where == channel
        ]


class _MattermostHandler(RecordingHandler):
    """Mattermost for ksen: the four routes ``recent_messages`` reads, as the API documents them.

    A team lists its channels and, like every other team, the user's direct
    and group channels, each with the time of its last post.  A page of
    posts holds 60 unless ``per_page`` says otherwise, at most 200, the
    newest first.  Another token than ksen's is an expired session and
    every other path is not found.
    """

    def do_GET(self) -> None:  # noqa: N802
        entry = self.record_request(None)
        server = cast(_Mattermost, self.server)
        answer: Any = None
        match entry["path"].removeprefix("/api/v4/").split("/"):
            case ["users", "me", "teams"]:
                answer = [{"id": team} for team in server.channels if team]
            case ["users", "me", "teams", team, "channels"] if team in server.channels:
                answer = [
                    {**channel, "last_post_at": server.posts_of(channel["id"])[0]["create_at"]}
                    for channel in server.channels[team] + server.channels[""]
                ]
            case ["channels", channel, "posts"]:
                per_page = min(int(entry["query"].get("per_page", ["60"])[0]), 200)
                posts = server.posts_of(channel)[:per_page]
                answer = {"order": [p["id"] for p in posts], "posts": {p["id"]: p for p in posts}}
            case ["users", user] if user in ("me", *_USERS):
                user_id = "id-ksen" if user == "me" else user
                answer = {"id": user_id, **_USERS[user_id]}
        if not self.bearer_ok(_TOKEN):
            self._json(401, {"id": "api.context.session_expired.app_error", "status_code": 401})
        elif answer is None:
            self._json(404, {"id": "api.context.404.app_error", "status_code": 404})
        else:
            self._json(200, answer)


@pytest.fixture()
def mattermost(muse_env: Path) -> Iterator[_Mattermost]:
    """Serve the stand-in Mattermost, with Muse-auth on."""
    with recording_server(_MattermostHandler, _Mattermost) as server:
        yield server


def _signed_in(server: _Mattermost, token: str = _TOKEN) -> MattermostChannelBackend:
    """Store *token* for *server* and return the backend of the ``MattermostAgent`` that loads it.

    This is how the collector of recent messages gets the backend it reads with.
    """
    port = str(server.server_address[1])
    _config.save({"url": "127.0.0.1", "port": port, "scheme": "http", "token": token})
    backend: MattermostChannelBackend = MattermostAgent()._backend
    return backend


def _rows(*rows: tuple[int, str, str, bool]) -> list[dict[str, Any]]:
    """Return the reader's dicts for *rows* of ``(seconds after _SINCE, sender, where, mine)``."""
    texts = {offset: post["message"] for _, offset, post in _POSTS}
    return [
        {"time": _SINCE + at, "sender": sender, "where": where, "text": texts[at], "mine": mine}
        for at, sender, where, mine in rows
    ]


def _asked(server: _Mattermost) -> list[str]:
    """Return what *server* was asked: ``METHOD path`` under ``/api/v4/`` and the query, if any."""
    return [
        f"{r['method']} {r['path'].removeprefix('/api/v4/')}"
        + "".join(f" {key}={values[0]}" for key, values in r["query"].items())
        for r in server.requests
    ]


class TestRecentMessages:
    """``recent_messages`` of a user on two teams."""

    def test_reads_the_newest_posts_of_the_active_channels(self, mattermost: _Mattermost) -> None:
        """System posts, posts without text and posts before the window are left out."""
        assert _signed_in(mattermost).recent_messages(_SINCE, 30) == _rows(
            (900, "Ann Lee", "Town Square", False),
            (800, "Koushik Sen", "on-call", False),  # ksen's webhook, with no name of its own
            (600, "Koushik Sen", "direct message", True),
            (500, "Jenkins", "on-call", False),  # ksen's webhook: the name it posts under
            (400, "raj", "group chat", False),  # no full name: the username
            (300, "Ann Lee", "direct message", False),
            (100, "Ann Lee", "Town Square", False),
        )
        # Reads only.  Both teams list the direct and the group channel; each channel is read
        # once, the most recently active first, and the quiet one not at all.  Ann and Raj are
        # looked up once, ksen (the answer to users/me) never.
        assert _asked(mattermost) == [
            "GET users/me",
            "GET users/me/teams",
            "GET users/me/teams/eng/channels",
            "GET users/me/teams/ops/channels",
            "GET channels/town/posts per_page=200",
            "GET channels/oncall/posts per_page=200",
            "GET channels/dm/posts per_page=200",
            "GET channels/gm/posts per_page=200",
            "GET users/id-ann",
            "GET users/id-raj",
        ]

    def test_limit_keeps_and_names_only_the_newest(self, mattermost: _Mattermost) -> None:
        """Each channel is asked for a full page; the newest *limit* of all are kept and named.

        Two joins on top of a channel do not use up what a *limit* of two reads of it.
        """
        join = {"user_id": "id-raj", "type": "system_join_channel", "message": "raj joined."}
        mattermost.posts += [("town", 1000, join), ("town", 1001, join)]
        assert _signed_in(mattermost).recent_messages(_SINCE, 2) == _rows(
            (900, "Ann Lee", "Town Square", False),
            (800, "Koushik Sen", "on-call", False),
        )
        assert _asked(mattermost)[4:] == [
            "GET channels/town/posts per_page=200",
            "GET channels/oncall/posts per_page=200",
            "GET channels/dm/posts per_page=200",
            "GET channels/gm/posts per_page=200",
            "GET users/id-ann",
        ]

    def test_reads_only_the_most_recently_active_channels(self, mattermost: _Mattermost) -> None:
        """Of more channels than one run reads, the most recently active get their one request."""
        busy = range(1, _MAX_HISTORY_CHANNELS + 3)
        mattermost.channels["big"] = [
            {"id": f"busy{n}", "type": "O", "display_name": f"Busy {n}", "name": f"busy-{n}"}
            for n in busy
        ]
        mattermost.posts += [
            (f"busy{n}", 1000 + n, {"user_id": "id-ann", "message": f"Update {n}"}) for n in busy
        ]
        newest = _signed_in(mattermost).recent_messages(_SINCE, 3)
        assert [m["where"] for m in newest] == [f"Busy {n}" for n in reversed(busy[-3:])]
        assert [asked for asked in _asked(mattermost) if "/posts" in asked] == [
            f"GET channels/busy{n}/posts per_page=200" for n in reversed(busy[2:])
        ]

    def test_leaves_the_poll_cursor_and_the_stored_config_alone(
        self, mattermost: _Mattermost
    ) -> None:
        """A read moves neither the cursor of the gateway's poller nor the config on disk."""
        backend = _signed_in(mattermost)
        assert backend.connect() is True, backend._connection_info
        cursor, stored = backend._last_post_time, _config.path.read_bytes()
        assert len(backend.recent_messages(_SINCE, 30)) == 7
        assert (backend._last_post_time, _config.path.read_bytes()) == (cursor, stored)

    def test_refused_token_raises(self, mattermost: _Mattermost) -> None:
        """A token the server refuses raises, which the collector reports as the channel's error."""
        with pytest.raises(RuntimeError, match="GET /users/me failed: HTTP 401"):
            _signed_in(mattermost, "revoked").recent_messages(_SINCE, 30)

    def test_without_a_credential_raises(self) -> None:
        """With no token stored there is no driver, and the read says so."""
        with pytest.raises(RuntimeError, match="no Mattermost credential is stored"):
            MattermostAgent()._backend.recent_messages(_SINCE, 30)
