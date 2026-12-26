# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration tests for SlackChannelBackend — no mocks or test doubles.

Tests the SlackChannelBackend class with invalid tokens to verify error
handling, method signatures, and protocol conformance. A real in-process
HTTP server emulates the Slack Web API answering ``ok:false`` /
``invalid_auth`` for every call (same local-server pattern as
``test_bughunt_slack_rename.py``), so a real ``slack_sdk.WebClient``
raises ``SlackApiError`` deterministically without network access.

``recent_messages`` and the chat page use a small workspace that answers
Slack Web API requests with the token ``SlackAgent`` loads from disk.
"""

from __future__ import annotations

import calendar
import json
import time
from collections.abc import Iterator
from typing import Any
from urllib.parse import parse_qs

import pytest
from slack_sdk import WebClient
from slack_sdk.errors import SlackApiError

from kiss.agents.third_party_agents.slack.slack_sea import (
    SlackAgent,
    SlackChannelBackend,
    _save_token,
)
from kiss.tests.agents.third_party_agents.recording_http import (
    RecordingHandler,
    RecordingServer,
    recording_server,
)
from kiss.tests.agents.third_party_agents.slack_invalid_auth import (
    InvalidAuthHandler,
    slack_method,
)


def _send_json(handler: RecordingHandler, payload: dict[str, Any]) -> None:
    """Consume the request body and answer *payload* as JSON."""
    handler._read_raw()
    handler._json(200, payload)


class TestSlackChannelBackendMethods:
    """Tests for SlackChannelBackend methods with invalid token."""

    server: RecordingServer
    backend: SlackChannelBackend

    @pytest.fixture(autouse=True)
    def _fresh_backend(self, invalid_auth_server: RecordingServer) -> None:
        """A backend whose client talks to the module's ``invalid_auth`` server."""
        self.server = invalid_auth_server
        self.server.requests.clear()
        self.backend = SlackChannelBackend()
        self.backend._bot_user_id = "U_BOT_TEST"
        self._use_server(invalid_auth_server)

    def test_find_channel_raises_on_api_error(self) -> None:
        """find_channel raises SlackApiError with invalid token."""
        with pytest.raises(SlackApiError):
            self.backend.find_channel("nonexistent")

    def test_find_user_raises_on_api_error(self) -> None:
        """find_user raises SlackApiError with invalid token."""
        with pytest.raises(SlackApiError):
            self.backend.find_user("nobody")

    def _use_server(self, server: RecordingServer) -> None:
        self.backend._client = WebClient(
            token="xoxb-invalid-test-token-for-methods",
            base_url=f"{server.base_url}/",
            retry_handlers=[],
        )

    def test_find_channel_verifies_conversation_id(self) -> None:
        """find_channel returns a conversation ID once conversations.info is ok.

        A dedicated local server answers ``ok:true`` to ``conversations.info``
        and ``invalid_auth`` to everything else, so getting the ID back
        proves the direct-by-ID path was taken without a name lookup.
        """
        requests: list[str] = []

        class _InfoOkHandler(InvalidAuthHandler):
            def _respond(self) -> None:
                method = slack_method(self.path)
                requests.append(method)
                if method != "conversations.info":
                    super()._respond()
                    return
                _send_json(self, {"ok": True, "channel": {"id": "x"}})

        with recording_server(_InfoOkHandler) as server:
            self._use_server(server)
            assert self.backend.find_channel("C0AKYSNLB7W") == "C0AKYSNLB7W"
            assert self.backend.find_channel("G012ABCDEFG") == "G012ABCDEFG"
            assert self.backend.find_channel("D012ABCDEFG") == "D012ABCDEFG"
        assert requests == ["conversations.info"] * 3

    def test_find_channel_unverifiable_id_falls_back_to_name_lookup(self) -> None:
        """An ID that conversations.info rejects is looked up by name instead.

        The local server rejects ``conversations.info`` (``channel_not_found``)
        but lists a channel literally named like the ID, so the returned ID
        and the recorded request order prove the fallback name lookup ran.
        """
        requests: list[str] = []

        class _InfoFailsListOkHandler(InvalidAuthHandler):
            def _respond(self) -> None:
                method = slack_method(self.path)
                requests.append(method)
                if method == "conversations.info":
                    _send_json(self, {"ok": False, "error": "channel_not_found"})
                elif method == "conversations.list":
                    _send_json(
                        self,
                        {
                            "ok": True,
                            "channels": [{"id": "C_BY_NAME", "name": "C0AKYSNLB7W"}],
                            "response_metadata": {"next_cursor": ""},
                        },
                    )
                else:
                    super()._respond()

        with recording_server(_InfoFailsListOkHandler) as server:
            self._use_server(server)
            assert self.backend.find_channel("C0AKYSNLB7W") == "C_BY_NAME"
        assert requests == ["conversations.info", "conversations.list"]

    def test_find_channel_unverifiable_id_raises_when_name_lookup_fails(self) -> None:
        """With every call rejected, the fallback name lookup raises.

        The recorded request sequence proves ``conversations.info`` was
        tried first and ``conversations.list`` second for each ID prefix.
        """
        for ident in ("C0AKYSNLB7W", "G012ABCDEFG", "D012ABCDEFG"):
            self.server.requests.clear()
            with pytest.raises(SlackApiError):
                self.backend.find_channel(ident)
            # slack_sdk's urllib transport sends every Web API call as POST and
            # carries GET-style parameters in the query string.
            assert [(r["method"], r["path"]) for r in self.server.requests] == [
                ("POST", "/conversations.info"),
                ("POST", "/conversations.list"),
            ]

    def test_find_user_passes_user_id_through(self) -> None:
        """find_user returns a user ID as-is without any API call.

        The server answers invalid_auth to every call, so getting the ID
        back (instead of SlackApiError) proves no request was made.
        """
        assert self.backend.find_user("UD7PM70GG") == "UD7PM70GG"
        assert self.backend.find_user("W012ABCDEFG") == "W012ABCDEFG"

    def test_join_channel_swallows_api_error(self) -> None:
        """join_channel silently ignores SlackApiError."""
        self.backend.join_channel("C_FAKE_CHANNEL")

    def test_strip_bot_mention_no_mention(self) -> None:
        """strip_bot_mention returns text unchanged if no mention."""
        assert self.backend.strip_bot_mention("hello world") == "hello world"

    def test_strip_bot_mention_no_bot_id(self) -> None:
        """strip_bot_mention returns text when bot_user_id is empty."""
        self.backend._bot_user_id = ""
        assert self.backend.strip_bot_mention("<@U_OTHER> hello") == "<@U_OTHER> hello"

    def test_poll_messages_raises_on_api_error(self) -> None:
        """poll_messages raises SlackApiError with invalid token."""
        with pytest.raises(SlackApiError):
            self.backend.poll_messages("C_FAKE", "0.000000")

    def test_send_message_raises_on_api_error(self) -> None:
        """send_message raises SlackApiError with invalid token, with or without a thread."""
        with pytest.raises(SlackApiError):
            self.backend.send_message("C_FAKE", "test message")
        with pytest.raises(SlackApiError):
            self.backend.send_message("C_FAKE", "reply", thread_ts="1234.5678")


# The window the reads below ask for starts at 2026-12-05 09:00 UTC.
_SINCE = float(calendar.timegm((2026, 12, 5, 9, 0, 0)))

# The users ``users.info`` knows; U_GONE is not one of them.
_USERS = {
    "U_ME": {"name": "ksen", "real_name": "Koushik Sen"},
    "U_ANN": {"name": "ann", "real_name": "Ann Lee"},
    "U_RAJ": {"name": "raj", "real_name": ""},
}

# The conversations of the signed-in identity, by the ``types`` value that lists them.
_CONVERSATIONS: dict[str, list[dict[str, Any]]] = {
    "public_channel": [
        {"id": "C_DEV", "name": "dev", "is_im": False, "is_mpim": False},
        {"id": "C_OLD", "name": "old", "is_im": False, "is_mpim": False, "is_archived": True},
    ],
    "mpim": [
        {
            "id": "G_TEAM", "name": "mpdm-ann--raj--ksen-1", "is_im": False, "is_mpim": True,
            "latest": {"ts": f"{_SINCE + 900:.6f}"},
        }
    ],
    "im": [
        {"id": "D_ANN", "is_im": True, "user": "U_ANN", "updated": int((_SINCE + 600) * 1000)}
    ],
}

# (conversation, seconds after _SINCE, message), the oldest first.  The first 150 are a busy day
# before the window: more than the 100 messages Slack serves when asked for too large a page.
_MESSAGES: list[tuple[str, int, dict[str, str]]] = [
    *(("C_DEV", at - 3 * 86400, {"user": "U_ANN", "text": f"Step {at}"}) for at in range(150)),
    ("C_DEV", -2 * 86400, {"user": "U_ANN", "text": "Shipped on Thursday"}),
    ("C_DEV", 100, {"user": "U_ANN", "text": "Can you review the parser fix?"}),
    ("C_DEV", 200, {"user": "U_RAJ", "subtype": "channel_join", "text": "<@U_RAJ> has joined"}),
    ("D_ANN", 300, {"user": "U_ANN", "text": "Lunch at noon?"}),
    ("G_TEAM", 400, {"user": "U_RAJ", "text": "Standup moved to 10"}),
    ("C_DEV", 500, {"subtype": "bot_message", "username": "github", "text": "Build failed"}),
    ("D_ANN", 600, {"user": "U_ME", "text": "On it"}),
    ("C_DEV", 700, {"user": "U_GONE", "subtype": "channel_leave", "text": "<@U_GONE> has left"}),
    ("G_TEAM", 800, {"user": "U_RAJ", "subtype": "group_topic", "text": "set the topic"}),
    ("G_TEAM", 900, {"user": "U_GONE", "text": "Who owns the deploy?"}),
]

# The error of a call the stand-in refuses, by method.
_REFUSALS = {
    "search.messages": "not_allowed_token_type",  # a bot token may not search
    "users.info": "user_not_found",
}

# The conversations whose history the stand-in refuses, each with Slack's error (a test adds them).
_UNREADABLE: dict[str, str] = {}


def _search(args: dict[str, str]) -> list[dict[str, Any]]:
    """Answer ``search.messages``: the matches after the day of ``query``, at most ``count``.

    ``after:<day>`` is taken at its latest: from the midnight that ends the
    day in the time zone furthest behind UTC (UTC-12).  Joins, leaves and
    topic changes are not served.  The newest come first only for
    ``sort=timestamp``; Slack's default order is by relevance.
    """
    start = calendar.timegm(time.strptime(args["query"], "after:%Y-%m-%d")) + 36 * 3600
    channels = {c["id"]: c for listed in _CONVERSATIONS.values() for c in listed}
    matches = [
        {
            # The channel of a direct message is named by the other user's id.
            "channel": {"name": channels[where].get("user"), **channels[where]},
            "user": msg.get("user", ""),
            "username": msg.get("username") or _USERS.get(msg.get("user", ""), {}).get("name", ""),
            "text": msg["text"],
            "ts": f"{_SINCE + offset:.6f}",
        }
        for where, offset, msg in _MESSAGES
        if _SINCE + offset >= start and msg.get("subtype", "bot_message") == "bot_message"
    ]
    if args.get("sort") == "timestamp" and args.get("sort_dir", "desc") == "desc":
        matches.reverse()
    return matches[: int(args.get("count", 20))]


def _conversations(args: dict[str, str]) -> list[dict[str, Any]]:
    """Answer ``users.conversations``: public channels only unless ``types`` names more."""
    return [
        conversation
        for kind in args.get("types", "public_channel").split(",")
        for conversation in _CONVERSATIONS.get(kind, [])
        if not (args.get("exclude_archived") in ("1", "true") and conversation.get("is_archived"))
    ]


def _history(args: dict[str, str]) -> list[dict[str, Any]]:
    """Answer ``conversations.history``: the newest ``limit`` messages after ``oldest``.

    Slack does not refuse a ``limit`` above 1000: it serves its default page of
    100 messages (seen on 2026-12-08).
    """
    limit = int(args.get("limit", 100))
    return [
        {"type": "message", "ts": f"{_SINCE + offset:.6f}", **msg}
        for where, offset, msg in reversed(_MESSAGES)
        if where == args["channel"] and _SINCE + offset > float(args.get("oldest", 0))
    ][: limit if limit <= 1000 else 100]


class _WorkspaceHandler(InvalidAuthHandler):
    """Slack for a workspace with a channel, a group chat and a direct message.

    A token that starts with ``xoxb-`` is a bot's.  The arguments of a call
    (form for reads, JSON for ``chat.postMessage``) are recorded as its ``body``.
    """

    def _respond(self) -> None:
        raw = self._read_raw()
        if self.headers.get_content_type() == "application/json":
            args = json.loads(raw)
        else:
            args = {key: values[0] for key, values in parse_qs(raw.decode()).items()}
        bot = self.record_request(args)["authorization"].startswith("Bearer xoxb-")
        method = slack_method(self.path)
        answer: dict[str, Any] = {"error": _REFUSALS.get(method, "unknown_method")}
        if method == "auth.test":
            answer = {"user_id": "U_ME", "team": "Acme", **({"bot_id": "B_ME"} if bot else {})}
        elif method == "search.messages" and not bot:
            answer = {"messages": {"matches": _search(args)}}
        elif method == "users.conversations":
            channels = _conversations(args)
            start = int(args.get("cursor", 0))
            end = start + min(int(args["limit"]), 40 if bot else 2)
            answer = {"channels": channels[start:end]}
            if end < len(channels):
                answer["response_metadata"] = {"next_cursor": str(end)}
        elif (
            method in ("conversations.history", "chat.postMessage")
            and args["channel"] in _UNREADABLE
        ):
            answer = {"error": _UNREADABLE[args["channel"]]}
        elif method == "conversations.history":
            answer = {"messages": _history(args)}
        elif method == "chat.postMessage":
            answer = {"channel": args["channel"]}
            if args["channel"] != "C_NO_RECEIPT":
                answer["ts"] = f"{_SINCE + 901.125:.6f}"
                answer["message"] = {"user": "U_ME", "text": args["text"]}
        elif method == "users.info" and args["user"] in _USERS:
            answer = {"user": {"id": args["user"], **_USERS[args["user"]]}}
        self._json(200, {"ok": "error" not in answer, **answer})


@pytest.fixture()
def workspace(monkeypatch: pytest.MonkeyPatch) -> Iterator[RecordingServer]:
    """Serve the stand-in workspace as the Slack the client talks to."""
    with recording_server(_WorkspaceHandler) as server:
        monkeypatch.setenv("KISS_SLACK_BASE_URL", server.base_url)
        yield server


def _signed_in(token: str) -> SlackChannelBackend:
    """Store *token* and return the backend of the ``SlackAgent`` that loads it.

    This is how the collector of recent messages gets the backend it reads with.
    """
    _save_token(token)
    backend: SlackChannelBackend = SlackAgent()._backend
    return backend


def _rows(*rows: tuple[int, str, str, bool]) -> list[dict[str, Any]]:
    """Return the reader's dicts for *rows* of ``(seconds after _SINCE, sender, where, mine)``."""
    texts = {offset: msg["text"] for _, offset, msg in _MESSAGES}
    return [
        {"time": _SINCE + at, "sender": sender, "where": where, "text": texts[at], "mine": mine}
        for at, sender, where, mine in rows
    ]


def _asked(server: RecordingServer) -> list[tuple[str, str]]:
    """Return the Slack methods *server* was asked, each with the conversation or user it named."""
    return [
        (slack_method(r["path"]), r["body"].get("channel") or r["body"].get("user") or "")
        for r in server.requests
    ]


class TestRecentMessages:
    """``recent_messages`` with a bot token (history) and a user token (search)."""

    def test_bot_token_reads_the_history_of_its_conversations(
        self, workspace: RecordingServer
    ) -> None:
        """Joins, leaves and topic changes are dropped and every sender is looked up once."""
        assert _signed_in("xoxb-bot").recent_messages(_SINCE, 30) == _rows(
            (900, "U_GONE", "group chat", False),  # users.info refuses: the id
            (600, "Koushik Sen", "direct message", True),
            (500, "github", "#dev", False),  # no user: the integration's username
            (400, "raj", "group chat", False),  # no real name: the handle
            (300, "Ann Lee", "direct message", False),
            (100, "Ann Lee", "#dev", False),
        )
        # Reads only; the archived channel is not read and Ann is looked up once.
        assert _asked(workspace) == [
            ("auth.test", ""),
            ("users.conversations", ""),
            ("conversations.history", "C_DEV"),
            ("conversations.history", "G_TEAM"),
            ("conversations.history", "D_ANN"),
            ("users.info", "U_GONE"),
            ("users.info", "U_ME"),
            ("users.info", "U_RAJ"),
            ("users.info", "U_ANN"),
        ]
        assert workspace.requests[1]["body"] == {
            "types": "public_channel,private_channel,mpim,im",
            "exclude_archived": "1",
            "limit": "40",
        }

    def test_bot_token_limit_keeps_other_people_before_the_bot(
        self, workspace: RecordingServer
    ) -> None:
        """Other people's newest messages take *limit* first; the bot's own fill what is left."""
        backend = _signed_in("xoxb-bot")
        # The bot's "On it" (600) is newer than the build notice (500) and gives way to it.
        assert backend.recent_messages(_SINCE, 2) == _rows(
            (900, "U_GONE", "group chat", False),
            (500, "github", "#dev", False),
        )
        # Only the senders of the kept messages are looked up (the integration has no user).
        assert [who for method, who in _asked(workspace) if method == "users.info"] == ["U_GONE"]
        # With room left (five from other people, six asked for) the bot's own is back in its place.
        assert [row["mine"] for row in backend.recent_messages(_SINCE, 6)] == [
            False, True, False, False, False, False,
        ]
        # Each conversation is asked for a page that a bot's several replies cannot fill.
        pages = {r["body"]["limit"] for r in workspace.requests if "oldest" in r["body"]}
        assert pages == {"200"}

    def test_bot_token_skips_a_conversation_it_may_no_longer_read(
        self, workspace: RecordingServer, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A history refused for its conversation alone is skipped; any other refusal raises."""
        backend = _signed_in("xoxb-bot")
        # Since they were listed, the bot was removed from the group chat and the direct
        # message was deleted: the channel is read all the same.
        monkeypatch.setitem(_UNREADABLE, "G_TEAM", "not_in_channel")
        monkeypatch.setitem(_UNREADABLE, "D_ANN", "channel_not_found")
        assert backend.recent_messages(_SINCE, 30) == _rows(
            (500, "github", "#dev", False),
            (100, "Ann Lee", "#dev", False),
        )
        # A refusal that is not about the one conversation (a scope the token lacks) raises.
        monkeypatch.setitem(_UNREADABLE, "D_ANN", "missing_scope")
        with pytest.raises(SlackApiError, match="missing_scope"):
            backend.recent_messages(_SINCE, 30)

    def test_user_token_searches_every_conversation_in_one_call(
        self, workspace: RecordingServer
    ) -> None:
        """One search from two days before *since*, the newest first, named by the match."""
        assert _signed_in("xoxp-user").recent_messages(_SINCE, 30) == _rows(
            (900, "U_GONE", "group chat", False),  # no username: the id
            (600, "ksen", "direct message", True),
            (500, "github", "#dev", False),
            (400, "raj", "group chat", False),
            (300, "ann", "direct message", False),
            (100, "ann", "#dev", False),
        )
        assert _asked(workspace) == [("auth.test", ""), ("search.messages", "")]
        assert workspace.requests[-1]["body"]["query"] == "after:2026-12-03"

    def test_user_token_limit_keeps_the_newest(self, workspace: RecordingServer) -> None:
        """The search is asked for *limit* matches."""
        assert _signed_in("xoxp-user").recent_messages(_SINCE, 2) == _rows(
            (900, "U_GONE", "group chat", False),
            (600, "ksen", "direct message", True),
        )

    def test_limit_above_a_slack_page_is_capped(self, workspace: RecordingServer) -> None:
        """A large *limit* asks Slack for its largest page, so a busy conversation is read whole."""
        week = _SINCE - 7 * 86400
        # The 150 of the busy day, the one of the day after and the six of the window.
        assert len(_signed_in("xoxb-bot").recent_messages(week, 5000)) == 157
        assert len(_signed_in("xoxp-user").recent_messages(week, 5000)) == 100
        assert workspace.requests[-1]["body"]["count"] == "100"

    def test_refused_token_raises(
        self, monkeypatch: pytest.MonkeyPatch, invalid_auth_server: RecordingServer
    ) -> None:
        """A token Slack refuses raises, which the collector reports as the channel's error."""
        monkeypatch.setenv("KISS_SLACK_BASE_URL", invalid_auth_server.base_url)
        with pytest.raises(SlackApiError):
            _signed_in("xoxb-revoked").recent_messages(_SINCE, 30)

    def test_without_a_credential_raises(self) -> None:
        """With no token stored there is no client, and the read says so."""
        with pytest.raises(RuntimeError, match="no Slack credential is stored"):
            SlackAgent()._backend.recent_messages(_SINCE, 30)


class TestSlackChat:
    """The chat page calls a signed-in agent's backend without a prior connect."""

    def test_conversations_sort_across_pages_before_limiting(
        self, workspace: RecordingServer
    ) -> None:
        """The DM on page two precedes the channel with no known activity time."""
        backend = _signed_in("xoxp-user")
        rows = backend.chat_conversations(10)
        assert rows == [
            {
                "id": "G_TEAM", "name": "mpdm-ann--raj--ksen-1", "kind": "group",
                "where": "Acme", "time": _SINCE + 900,
            },
            {
                "id": "D_ANN", "name": "Ann Lee", "kind": "direct",
                "where": "Acme", "time": _SINCE + 600,
            },
            {"id": "C_DEV", "name": "#dev", "kind": "channel", "where": "Acme", "time": 0.0},
        ]
        assert _asked(workspace) == [
            ("auth.test", ""), ("users.conversations", ""),
            ("users.conversations", ""), ("users.info", "U_ANN"),
        ]
        assert workspace.requests[1]["body"]["types"] == "public_channel,private_channel,mpim,im"
        assert backend.chat_conversations(2) == rows[:2]

    def test_messages_read_the_newest_oldest_first(self, workspace: RecordingServer) -> None:
        """Read a DM without marking or polling it; the signed-in user's reply is mine."""
        backend = _signed_in("xoxp-user")
        rows = backend.chat_messages("D_ANN", 10)
        assert rows == [
            {
                "id": f"{_SINCE + 300:.6f}", "time": _SINCE + 300, "sender": "Ann Lee",
                "text": "Lunch at noon?", "mine": False,
            },
            {
                "id": f"{_SINCE + 600:.6f}", "time": _SINCE + 600, "sender": "Koushik Sen",
                "text": "On it", "mine": True,
            },
        ]
        assert _asked(workspace) == [
            ("auth.test", ""), ("conversations.history", "D_ANN"),
            ("users.info", "U_ANN"), ("users.info", "U_ME"),
        ]
        assert backend.chat_messages("D_ANN", 1) == rows[1:]

    def test_sender_names_and_channel_events(self, workspace: RecordingServer) -> None:
        """Skip channel events, keep integration names and look each sender up just once."""
        messages = _signed_in("xoxp-user").chat_messages("C_DEV", 5)
        assert [(m["sender"], m["text"]) for m in messages] == [
            ("Ann Lee", "Shipped on Thursday"), ("Ann Lee", "Can you review the parser fix?"),
            ("github", "Build failed"),
        ]
        assert _asked(workspace).count(("users.info", "U_ANN")) == 1

    def test_send_writes_once(self, workspace: RecordingServer) -> None:
        """A send posts the original text once and returns the timestamp Slack assigned."""
        text = "Yes, at noon.\nA & B?"
        sent = _signed_in("xoxp-user").chat_send("D_ANN", text)
        assert sent == {
            "id": f"{_SINCE + 901.125:.6f}", "time": _SINCE + 901.125,
            "sender": "Koushik Sen", "text": text, "mine": True,
        }
        assert _asked(workspace) == [
            ("auth.test", ""), ("users.info", "U_ME"), ("chat.postMessage", "D_ANN"),
        ]
        assert workspace.requests[-1]["body"] == {"channel": "D_ANN", "text": text}

    def test_send_without_a_receipt(self, workspace: RecordingServer) -> None:
        """Do not invent a timestamp or repeat the write when Slack gives none."""
        assert _signed_in("xoxp-user").chat_send("C_NO_RECEIPT", "Hello") is None
        assert _asked(workspace).count(("chat.postMessage", "C_NO_RECEIPT")) == 1

    def test_refused_history_and_send(
        self, workspace: RecordingServer, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A conversation that is no longer accessible reports the refusal, not an empty chat."""
        monkeypatch.setitem(_UNREADABLE, "C_DEV", "not_in_channel")
        backend = _signed_in("xoxp-user")
        with pytest.raises(RuntimeError, match="^Slack said: not_in_channel$"):
            backend.chat_messages("C_DEV", 10)
        with pytest.raises(RuntimeError, match="^Slack said: not_in_channel$"):
            backend.chat_send("C_DEV", "Hello")
        assert _asked(workspace).count(("chat.postMessage", "C_DEV")) == 1

    def test_missing_and_revoked_credentials(
        self, monkeypatch: pytest.MonkeyPatch, invalid_auth_server: RecordingServer
    ) -> None:
        """A missing or rejected token raises a short error without the HTTP response."""
        monkeypatch.setenv("KISS_SLACK_BASE_URL", invalid_auth_server.base_url)
        with pytest.raises(RuntimeError, match="no Slack credential is stored"):
            SlackAgent()._backend.chat_conversations(10)
        with pytest.raises(RuntimeError, match="^Slack said: invalid_auth$"):
            _signed_in("xoxp-revoked").chat_conversations(10)


class _PagingHandler(InvalidAuthHandler):
    """Slack for one channel whose lists are served a page at a time.

    ``conversations.history`` serves the messages at ``stamps`` newest first, at
    most ``page_cap`` a page, honouring ``oldest``, ``latest`` (both bounds
    belong to the range when ``inclusive`` is set), ``limit`` and ``cursor``
    (the timestamp the next page starts below), the way Slack documents them.
    ``conversations.replies`` serves the thread of the message at ``ts``, the
    parent and then the ``stamps`` from ``oldest`` on, oldest first, with the
    index of the next page's first message as the cursor; the messages at
    ``bot_stamps`` are the bot's.  A ``looping`` thread names the first page's
    cursor again on the second page.  A page that another follows says so in
    each of the ``signals`` (``has_more``, ``next_cursor``).
    ``conversations.list`` and
    ``users.list`` serve ``listing``: for the cursor asked (``""`` on the first
    page) the names on that page and the next cursor.  The arguments of a call
    are recorded as its ``body``.
    """

    stamps: list[str] = []
    bot_stamps: tuple[str, ...] = ()
    page_cap = 1000
    looping = False
    signals: tuple[str, ...] = ("has_more", "next_cursor")
    text = "hi"
    listing: dict[str, tuple[list[str], str]] = {}

    def _page(self, stamps: list[str], cursor: str) -> dict[str, Any]:
        """Return the answer that serves the messages at *stamps* and names *cursor* as the next."""
        message = {"type": "message", "text": self.text}
        users = ["U_BOT" if ts in self.bot_stamps else "U_ANN" for ts in stamps]
        answer: dict[str, Any] = {
            "messages": [{**message, "user": user, "ts": ts} for user, ts in zip(users, stamps)],
        }
        if "has_more" in self.signals:
            answer["has_more"] = bool(cursor)
        if "next_cursor" in self.signals:
            answer["response_metadata"] = {"next_cursor": cursor}
        return answer

    def _history(self, args: dict[str, str]) -> dict[str, Any]:
        oldest, latest = float(args.get("oldest", 0)), float(args.get("latest", "inf"))
        below = float(args.get("cursor") or "inf")
        inclusive = args.get("inclusive") == "1"
        unread = [
            ts
            for ts in sorted(self.stamps, key=float, reverse=True)
            if (oldest <= float(ts) <= latest if inclusive else oldest < float(ts) < latest)
            and float(ts) < below
        ]
        page = unread[: min(int(args.get("limit", 100)), self.page_cap)]
        return self._page(page, page[-1] if len(unread) > len(page) else "")

    def _replies(self, args: dict[str, str]) -> dict[str, Any]:
        oldest = float(args.get("oldest", 0))
        thread = [args["ts"]] + [ts for ts in self.stamps if float(ts) >= oldest]
        start = int(args.get("cursor", 0))
        end = start + min(int(args.get("limit", 100)), self.page_cap)
        following = self.page_cap if self.looping else end
        return self._page(thread[start:end], str(following) if end < len(thread) else "")

    def _respond(self) -> None:
        form = parse_qs(self._read_raw().decode())
        args = {key: values[0] for key, values in form.items()}
        self.record_request(args)
        method = slack_method(self.path)
        answer: dict[str, Any] = {"error": "unknown_method"}
        if method == "conversations.history":
            answer = self._history(args)
        elif method == "conversations.replies":
            answer = self._replies(args)
        elif method in ("conversations.list", "users.list"):
            names, cursor = self.listing[args.get("cursor", "")]
            rows = [{"id": f"ID_{name}", "name": name} for name in names]
            answer = {"channels": rows, "members": rows}
            answer["response_metadata"] = {"next_cursor": cursor}
        self._json(200, {"ok": "error" not in answer, **answer})


def _paging_slack(**served: Any) -> type[_PagingHandler]:
    """Return a :class:`_PagingHandler` that serves *served* (``stamps``, ``page_cap``, ...)."""
    return type("_PagingSlack", (_PagingHandler,), served)


def _client_of(server: RecordingServer) -> SlackChannelBackend:
    """Return a fresh backend (what each gateway tick starts with) that talks to *server*."""
    backend = SlackChannelBackend()
    backend._client = WebClient(
        token="xoxb-paging", base_url=f"{server.base_url}/", retry_handlers=[]
    )
    return backend


def _stamps(first: int, count: int) -> list[str]:
    """Return *count* message timestamps one second apart, starting *first* seconds after _SINCE."""
    return [f"{_SINCE + first + at:.6f}" for at in range(count)]


class TestGatewayPolling:
    """``poll_messages`` and the name lookups against a Slack that pages its answers."""

    def test_backlog_larger_than_a_batch_is_delivered_oldest_first(self) -> None:
        """51 unread messages reach two ticks as 50 and 1, and one that lands on the cursor is kept.

        Slack's pages (20 here) are smaller than the batch asked for.  The
        poll used to return the newest page and move the cursor past all
        51, and asked for messages *after* a cursor that is itself the
        first timestamp a new message can have.
        """
        stamps = _stamps(1, 51)
        with recording_server(_paging_slack(stamps=stamps, page_cap=20)) as server:
            first, cursor = _client_of(server).poll_messages("C_DEV", f"{_SINCE:.6f}", limit=50)
            assert [m["ts"] for m in first] == stamps[:50]
            assert cursor == f"{_SINCE + 50.000001:.6f}"
            assert len(server.requests) == 3  # 20 + 20 + 11
            second, cursor = _client_of(server).poll_messages("C_DEV", cursor, limit=50)
            assert [m["ts"] for m in second] == stamps[50:]
            stamps.append(cursor)  # a message exactly 1 microsecond after the last one delivered
            third, after = _client_of(server).poll_messages("C_DEV", cursor, limit=50)
            assert [m["ts"] for m in third] == [cursor] and float(after) > float(cursor)
            assert _client_of(server).poll_messages("C_DEV", after, limit=50) == ([], after)

    def test_first_poll_reads_only_the_newest_page(self) -> None:
        """From the cursor ``"0"`` the recent messages are the answer: older history is not read."""
        stamps = _stamps(1, 51)
        with recording_server(_paging_slack(stamps=stamps)) as server:
            messages, cursor = _client_of(server).poll_messages("C_DEV", "0", limit=50)
            assert [m["ts"] for m in messages] == stamps[1:]
            assert float(cursor) > float(stamps[-1])
            assert len(server.requests) == 1

    def test_backlog_beyond_the_page_cap_is_read_on_by_the_next_polls(self) -> None:
        """A poll that stops after 100 pages hands on nothing; the next ones reach the oldest.

        The poll used to hand on the oldest messages it had seen and
        move the cursor past them: the two below the 100 pages were
        never read.  Each poll is a new backend given the cursor of the
        one before, as the ticks of a gateway are.
        """
        stamps = _stamps(1, 106)
        with recording_server(_paging_slack(stamps=stamps, page_cap=1)) as server:
            cursor = f"{_SINCE:.6f}"
            polled: list[list[str]] = []
            asked: list[int] = []
            for _ in range(5):
                server.requests.clear()
                messages, cursor = _client_of(server).poll_messages("C_DEV", cursor, limit=3)
                polled.append([m["ts"] for m in messages])
                asked.append(len(server.requests))
            # 100 pages reach down to the seventh message; the six below it take two polls.
            assert polled == [[], stamps[:3], stamps[3:6], stamps[6:9], stamps[9:12]]
            assert asked == [100, 6, 3, 100, 97]
            assert float(stamps[11]) < float(cursor) < float(stamps[12])

    def test_thread_replies_follow_short_pages_to_the_limit(self) -> None:
        """A page shorter than the limit that names a next one is not the end of the thread.

        Only the first page was read, so a bot reply past a short page
        was never seen.  The pages are followed until the limit is
        full; a page Slack names twice ends the read with an error.
        """
        parent, replies = f"{_SINCE:.6f}", _stamps(1, 40)
        thread = _paging_slack(stamps=replies, bot_stamps=(replies[-1],), page_cap=15)
        with recording_server(thread) as server:
            backend = _client_of(server)
            backend._bot_user_id = "U_BOT"
            read, cursor = backend.poll_thread_messages("C_DEV", parent, "0", limit=100)
            assert [m["ts"] for m in read] == replies and backend.is_from_bot(read[-1])
            assert [r["body"].get("cursor") for r in server.requests] == [None, "15", "30"]
            assert float(cursor) > float(replies[-1])
            assert backend.poll_thread_messages("C_DEV", parent, cursor, limit=100) == ([], cursor)
            # A full result ends at the limit, with the cursor of the reply after it.
            first, cursor = backend.poll_thread_messages("C_DEV", parent, "0", limit=20)
            assert [m["ts"] for m in first] == replies[:20]
            rest, _ = backend.poll_thread_messages("C_DEV", parent, cursor, limit=20)
            assert [m["ts"] for m in rest] == replies[20:]
        with recording_server(_paging_slack(stamps=replies, page_cap=15, looping=True)) as server:
            with pytest.raises(RuntimeError, match="repeats the cursor"):
                _client_of(server).poll_thread_messages("C_DEV", parent, "0", limit=100)

    def test_a_further_page_is_followed_by_either_of_its_signals(self) -> None:
        """A page is followed when Slack names its cursor or says ``has_more``, not only for both.

        The channel history looked at ``has_more`` alone and the thread
        at the cursor alone: a backlog served with cursors only was
        handed on newest page first with the cursor moved past the
        rest, and a thread served with ``has_more`` only ended at its
        first page.
        """
        stamps, parent = _stamps(1, 51), f"{_SINCE:.6f}"
        cursors_only = _paging_slack(stamps=stamps, page_cap=20, signals=("next_cursor",))
        with recording_server(cursors_only) as server:
            first, _ = _client_of(server).poll_messages("C_DEV", parent, limit=50)
            assert [m["ts"] for m in first] == stamps[:50]
        flags_only = _paging_slack(stamps=stamps, page_cap=15, signals=("has_more",))
        with recording_server(flags_only) as server:
            read, cursor = _client_of(server).poll_thread_messages("C_DEV", parent, "0", limit=100)
            assert [m["ts"] for m in read] == stamps and float(cursor) > float(stamps[-1])
            assert [r["body"]["oldest"] for r in server.requests][:2] == [
                "0", f"{float(stamps[13]) + 0.000001:.6f}",
            ]
        # A page of the parent alone that says more follow leads nowhere.
        parent_only = _paging_slack(stamps=stamps, page_cap=1, signals=("has_more",))
        with recording_server(parent_only) as server:
            with pytest.raises(RuntimeError, match="goes on after a page without a reply"):
                _client_of(server).poll_thread_messages("C_DEV", parent, "0", limit=100)

    def test_lookups_follow_the_pages_and_stop_when_a_cursor_repeats(self) -> None:
        """A name on the second page is found; a cursor Slack names twice ends the lookup.

        The lookups used to ask for the repeated cursor forever.
        """
        pages = {"": (["general"], "p2"), "p2": (["dev"], "")}
        with recording_server(_paging_slack(listing=pages)) as server:
            backend = _client_of(server)
            assert backend.find_channel("dev") == "ID_dev" == backend.find_user("dev")
            assert backend.find_channel("ops") is None and backend.find_user("ops") is None
        same: dict[str, tuple[list[str], str]] = {"": ([], "same"), "same": ([], "same")}
        cycle: dict[str, tuple[list[str], str]] = {
            "": ([], "a"), "a": ([], "b"), "b": ([], "a"),
        }
        for pages, asked in ((same, [None, "same"]), (cycle, [None, "a", "b"])):
            with recording_server(_paging_slack(listing=pages)) as server:
                backend = _client_of(server)
                for find in (backend.find_channel, backend.find_user):
                    server.requests.clear()
                    with pytest.raises(RuntimeError, match="repeats the cursor"):
                        find("dev")
                    assert [r["body"].get("cursor") for r in server.requests] == asked

    def test_read_messages_sends_both_bounds_and_cuts_whole_rows(self) -> None:
        """``newest`` is sent as Slack's ``latest``, and a large page is cut between messages.

        The tool sent ``newest``, which Slack ignores, and cut the JSON
        text at 8000 characters: unparsable, and without the cursor.
        """
        stamps = _stamps(1, 21)
        with recording_server(_paging_slack(stamps=stamps, text='é"' * 250)) as server:
            tools = {tool.__name__: tool for tool in _client_of(server).get_tool_methods()}
            text = tools["read_messages"]("C_DEV", oldest=stamps[0], newest=stamps[-1])
            bounds = server.requests[-1]["body"]
            assert (bounds["oldest"], bounds["latest"]) == (stamps[0], stamps[-1])
            assert "newest" not in bounds
            page = json.loads(text)
            kept = len(page["messages"])
            assert len(text) <= 8000 and 0 < kept < 19 and page["truncated"] is True
            assert {m["text"] for m in page["messages"]} == {'é"' * 250}
            # A page of that many messages fits, with the cursor of the rest.
            smaller = json.loads(tools["read_messages"]("C_DEV", limit=kept))
            assert len(smaller["messages"]) == kept and "truncated" not in smaller
            assert smaller["next_cursor"] == stamps[-kept]
