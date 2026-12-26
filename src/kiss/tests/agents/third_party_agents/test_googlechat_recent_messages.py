# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the Google Chat reader and the conversations in Meetings.

The user signs in at the stand-in for Google of ``google_test_utils``; the backend's real
googleapiclient service then reads from a local Chat API (``GOOGLE_API_BASE``) that checks
the token's scopes and filters, orders and pages messages as Chat does.  No mocks or patches.
"""

from __future__ import annotations

from calendar import timegm
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any, cast

import pytest
from googleapiclient.errors import HttpError

from kiss.agents.third_party_agents.googlechat.googlechat_sea import (
    GoogleChatAgent,
    GoogleChatChannelBackend,
)
from kiss.agents.third_party_agents.recent_messages import channel_messages
from kiss.tests.agents.third_party_agents.google_test_utils import GoogleServer, sign_in
from kiss.tests.agents.third_party_agents.muse_test_utils import files_under, loopback_policy
from kiss.tests.agents.third_party_agents.recording_http import (
    RecordingHandler,
    RecordingServer,
    recording_server,
)

# Policy of the ``muse_env`` fixture: the daemon may reach the local Chat API on loopback.
MUSE_POLICY = loopback_policy("googlechat")

_AUTH = "https://www.googleapis.com/auth/"
# Method -> the scopes of a user's sign-in that Google's discovery document accepts for it.
_ACCEPTED = {
    "spaces": {_AUTH + "chat.spaces", _AUTH + "chat.spaces.readonly"},
    "members": {_AUTH + "chat.memberships", _AUTH + "chat.memberships.readonly"},
    "messages": {_AUTH + "chat.messages", _AUTH + "chat.messages.readonly"},
}


def _at(day: int, hour: int, minute: int, second: float = 0.0) -> float:
    """Return the epoch seconds of a moment in December 2026 (UTC)."""
    return timegm((2026, 12, day, hour, minute, 0)) + second


_SINCE = _at(5, 4, 43, 39.5)


def _space(name: str, kind: str, last: str = "", display: str = "") -> dict[str, str]:
    """Return a space as ``spaces.list`` lists it: Chat leaves out what it has no value for."""
    fields = {"name": name, "spaceType": kind, "lastActiveTime": last, "displayName": display}
    return {key: value for key, value in fields.items() if value}


def _message(created: str, user: str, name: str = "", **content: str) -> dict[str, Any]:
    """Return a message as ``spaces.messages.list`` lists it."""
    sender = {"name": user} | ({"displayName": name} if name else {})
    return {"createTime": created, "sender": sender, **content}


def _created(message: dict[str, Any]) -> datetime:
    """Return when *message* was created."""
    return datetime.fromisoformat(message["createTime"])


def _entry(time: float, sender: str, where: str, text: str, mine: bool = False) -> dict[str, Any]:
    """Return a message as the reader returns it."""
    return {"time": time, "sender": sender, "where": where, "text": text, "mine": mine}


class _ChatServer(RecordingServer):
    """The local Chat API; a test fills in what the signed-in user can read."""

    google: GoogleServer  # the stand-in that issued the access tokens

    def __init__(self, address: tuple[str, int], handler: type) -> None:
        super().__init__(address, handler)
        self.spaces: list[dict[str, str]] = []  # the answer of spaces.list
        self.members: dict[str, list[str]] = {}  # space name -> its members' resource names
        self.names: dict[str, str] = {}  # user resource name -> visible display name
        self.return_created = True
        self.messages: dict[str, list[dict[str, Any]]] = {}  # space name -> its messages
        self.page_cap = 1000  # most entries of one answer, whatever ``pageSize`` asks for


class _ChatHandler(RecordingHandler):
    """List spaces, members and messages and accept a new message from a signed-in user."""

    def do_POST(self) -> None:  # noqa: N802 (BaseHTTPRequestHandler API)
        """Store a message only if the token grants write access, then return what was stored."""
        chat = cast(_ChatServer, self.server)
        entry = self.record_request(self._read_body())
        token = entry["authorization"].removeprefix("Bearer ")
        if _AUTH + "chat.messages" not in chat.google.access_tokens.get(token, set()):
            self._json(403, {"error": {"code": 403, "message": "Cannot post messages."}})
            return
        space = entry["path"].removeprefix("/v1/").removesuffix("/messages")
        history = chat.messages.setdefault(space, [])
        msg = _message("2026-12-07T13:00:00Z", "users/1", "Ada", text=entry["body"]["text"])
        msg["name"] = f"{space}/messages/{len(history) + 1}"
        msg["clientAssignedMessageId"] = entry["query"]["messageId"][0]
        history.append(msg)
        self._json(200, msg if chat.return_created else {})

    def do_GET(self) -> None:  # noqa: N802 (BaseHTTPRequestHandler API)
        """Answer a token Google issued with one of the method's scopes, refuse any other."""
        chat = cast(_ChatServer, self.server)
        entry = self.record_request(None)
        space, _, method = entry["path"].removeprefix("/v1/").rpartition("/")
        query = entry["query"]
        granted = chat.google.access_tokens.get(entry["authorization"].removeprefix("Bearer "))
        if granted is None:
            self._json(401, {"error": {"code": 401, "message": "Invalid Credentials"}})
        elif granted.isdisjoint(_ACCEPTED[method]):
            message = "Request had insufficient authentication scopes."
            self._json(403, {"error": {"code": 403, "message": message}})
        elif method == "spaces":
            self._listed("spaces", chat.spaces, query)
        elif method == "members":
            members = [
                {"member": {"name": user, "displayName": chat.names.get(user, "")}}
                for user in chat.members[space]
            ]
            self._listed("memberships", members, query)
        else:
            # A listing without a filter is one of everything.
            asked = query.get("filter", ['createTime > "0001-01-01T00:00:00+00:00"'])[0]
            after = asked.removeprefix('createTime > "').removesuffix('"')
            found = [m for m in chat.messages[space] if _created(m) > datetime.fromisoformat(after)]
            found.sort(key=_created, reverse=query["orderBy"] == ["createTime desc"])
            self._listed("messages", found, query)

    def _listed(self, key: str, items: list[Any], query: dict[str, list[str]]) -> None:
        """Answer a list call as Chat does: a page of *items* and the token of the next page.

        A page holds ``pageSize`` entries (100 when the call names none), the server's
        ``page_cap`` at most; the answer is an empty object when there is nothing to list.
        A page token that is not one of these answers is refused, as Chat refuses an expired one.
        """
        token = query.get("pageToken", ["0"])[0]
        if not token.isdigit():
            self._json(400, {"error": {"code": 400, "message": "Invalid page token."}})
            return
        start = int(token)
        size = min(int(query.get("pageSize", ["100"])[0]), cast(_ChatServer, self.server).page_cap)
        body: dict[str, Any] = {key: items[start : start + size]} if items[start:] else {}
        if start + size < len(items):
            body["nextPageToken"] = str(start + size)
        self._json(200, body)


@pytest.fixture()
def chat(google: GoogleServer, monkeypatch: pytest.MonkeyPatch) -> Iterator[_ChatServer]:
    """Run a local Chat API in place of chat.googleapis.com and sign the user in to Google."""
    with recording_server(_ChatHandler, _ChatServer) as server:
        server.google = google
        monkeypatch.setenv("GOOGLE_API_BASE", server.base_url)
        sign_in(google, "googlechat")
        yield server


def test_recent_messages_maps_the_active_spaces_newest_first(
    chat: _ChatServer, isolated_kiss_home: Path
) -> None:
    """Every field of every message, the order, what is left out and the six GETs it takes."""
    chat.spaces = [
        _space("spaces/TEAM", "SPACE", "2026-12-07T10:30:00.250Z", "Launch team"),
        # Its last message is half a second older than the window: it is not read.
        _space("spaces/STALE", "SPACE", "2026-12-05T04:43:39Z", "Archive"),
        # An unnamed group chat that comes without the time of its last message: read last.
        _space("spaces/GROUP", "GROUP_CHAT"),
        _space("spaces/DM_BO", "DIRECT_MESSAGE", "2026-12-07T11:00:00Z"),
        _space("spaces/DM_CY", "DIRECT_MESSAGE", "2026-11-30T08:00:00Z"),
    ]
    # users/1 is in both direct messages: the signed-in user.
    chat.members = {"spaces/DM_BO": ["users/1", "users/2"], "spaces/DM_CY": ["users/3", "users/1"]}
    chat.messages = {
        "spaces/TEAM": [
            _message("2026-12-05T04:43:39Z", "users/2", "Bo", text="Before the window"),
            _message("2026-12-06T08:00:00Z", "users/2", "Bo"),  # an image without a text
            _message("2026-12-06T09:00:00Z", "users/9", "CI", fallbackText="Build 512 failed"),
            _message("2026-12-07T10:30:00.250Z", "users/2", "Bo", text="Ship on Friday?"),
        ],
        "spaces/GROUP": [_message("2026-12-06T12:00:00Z", "users/3", "Cy", text="Lunch?")],
        "spaces/DM_BO": [
            # Chat gives no display name for a user whose profile the caller may not see.
            _message("2026-12-07T10:59:00Z", "users/2", text="Can you review the deck?"),
            _message("2026-12-07T11:00:00Z", "users/1", "Ada", text="On it"),
        ],
    }
    stored = files_under(isolated_kiss_home)

    expected = [
        _entry(_at(7, 11, 0), "Ada", "direct message", "On it", mine=True),
        _entry(_at(7, 10, 59), "users/2", "direct message", "Can you review the deck?"),
        _entry(_at(7, 10, 30, 0.25), "Bo", "Launch team", "Ship on Friday?"),
        _entry(_at(6, 12, 0), "Cy", "group chat", "Lunch?"),
        _entry(_at(6, 9, 0), "CI", "Launch team", "Build 512 failed"),
    ]
    assert GoogleChatAgent()._backend.recent_messages(_SINCE, 30) == expected
    assert [(r["method"], r["path"]) for r in chat.requests] == [
        ("GET", "/v1/spaces"),
        ("GET", "/v1/spaces/DM_BO/members"),
        ("GET", "/v1/spaces/DM_CY/members"),
        ("GET", "/v1/spaces/DM_BO/messages"),  # the most recently active space first
        ("GET", "/v1/spaces/TEAM/messages"),
        ("GET", "/v1/spaces/GROUP/messages"),
    ]
    assert chat.requests[0]["query"] == {"pageSize": ["1000"], "alt": ["json"]}
    assert chat.requests[3]["query"] == {
        "pageSize": ["100"],
        "filter": ['createTime > "2026-12-05T04:43:39+00:00"'],
        "orderBy": ["createTime desc"],
        "alt": ["json"],
    }
    # The collector of the /recommendations agent finds the reader and gets the same messages.
    collected: list[dict[str, Any]] = []
    channel_messages("googlechat", _SINCE, 30, collected)
    assert [(app["messages"], app["error"]) for app in collected] == [(expected, "")]
    # Nothing changed under KISS_HOME, where the sign-in and the gateway's poll cursors live.
    assert stored and files_under(isolated_kiss_home) == stored


def test_recent_messages_reads_forty_spaces_and_returns_limit_messages(chat: _ChatServer) -> None:
    """The 40 most recently active spaces are asked for a page of 100; the newest *limit* return."""
    for n in range(45):
        last = f"2026-12-07T10:{n:02}:00Z"
        chat.spaces.append(_space(f"spaces/S{n:02}", "SPACE", last, f"Room {n}"))
        chat.messages[f"spaces/S{n:02}"] = [
            _message(f"2026-12-07T09:{n:02}:00Z", "users/2", "Bo", text=f"first {n}"),
            _message(last, "users/2", "Bo", text=f"last {n}"),
        ]
    # Two direct messages without a common member (Chat does not list a bot's own
    # membership) do not tell who the caller is.
    chat.spaces.append(_space("spaces/DM_BO", "DIRECT_MESSAGE", "2026-11-30T08:00:00Z"))
    chat.spaces.append(_space("spaces/DM_CY", "DIRECT_MESSAGE", "2026-11-30T09:00:00Z"))
    chat.members = {"spaces/DM_BO": ["users/2"], "spaces/DM_CY": ["users/3"]}

    assert GoogleChatAgent()._backend.recent_messages(_SINCE, 3) == [
        _entry(_at(7, 10, n), "Bo", f"Room {n}", f"last {n}") for n in (44, 43, 42)
    ]
    paths = chat.paths()
    assert paths[:3] == ["/v1/spaces", "/v1/spaces/DM_BO/members", "/v1/spaces/DM_CY/members"]
    assert paths[3:] == [f"/v1/spaces/S{n:02}/messages" for n in range(44, 4, -1)]
    assert {r["query"]["pageSize"][0] for r in chat.requests[3:]} == {"100"}


def test_recent_messages_follows_the_page_tokens(chat: _ChatServer) -> None:
    """Chat may put fewer entries in an answer than asked for: the next pages are read too.

    A space is read until it gave *limit* messages with a text (a blank caption is none), a
    listing for five pages at most.
    """
    chat.page_cap = 1
    chat.spaces = [
        _space("spaces/QUIET", "SPACE", "2026-12-01T08:00:00Z", "Archive"),
        _space("spaces/TEAM", "SPACE", "2026-12-07T10:30:00Z", "Launch team"),
        *(_space(f"spaces/OLD{n}", "SPACE", "2026-12-01T08:00:00Z") for n in range(3)),
        _space("spaces/SIXTH", "SPACE", "2026-12-07T11:00:00Z", "On the sixth page"),
    ]
    chat.messages = {
        "spaces/TEAM": [
            _message("2026-12-07T10:30:00Z", "users/2", "Bo", text="Ship on Friday?"),
            _message("2026-12-07T10:20:00Z", "users/2", "Bo"),  # an image without a text
            _message("2026-12-07T10:15:00Z", "users/2", "Bo", text=" \n"),  # a blank caption
            _message("2026-12-07T10:10:00Z", "users/3", "Cy", text="The deck is ready"),
            _message("2026-12-07T10:00:00Z", "users/3", "Cy", text="Beyond the limit"),
        ]
    }
    newest = GoogleChatAgent()._backend.recent_messages(_SINCE, 2)
    assert [message["text"] for message in newest] == ["Ship on Friday?", "The deck is ready"]
    assert [(r["path"], r["query"].get("pageToken", [""])[0]) for r in chat.requests] == [
        *(("/v1/spaces", token) for token in ("", "1", "2", "3", "4")),
        *(("/v1/spaces/TEAM/messages", token) for token in ("", "1", "2", "3")),
    ]


def test_recent_messages_keeps_a_message_sent_as_the_window_opens(chat: _ChatServer) -> None:
    """Chat's filter is strict and takes whole seconds: it is asked from the second before."""
    chat.spaces = [_space("spaces/TEAM", "SPACE", "2026-12-05T04:43:39Z", "Launch team")]
    chat.messages = {
        "spaces/TEAM": [
            _message("2026-12-05T04:43:38.500Z", "users/2", "Bo", text="Half a second early"),
            _message("2026-12-05T04:43:39Z", "users/2", "Bo", text="Right on time"),
        ]
    }
    collected: list[dict[str, Any]] = []
    channel_messages("googlechat", _at(5, 4, 43, 39.0), 250, collected)
    assert [message["text"] for message in collected[0]["messages"]] == ["Right on time"]
    assert chat.requests[-1]["query"] == {
        "pageSize": ["250"],  # a limit above the page of 100 is asked for as it is
        "filter": ['createTime > "2026-12-05T04:43:38+00:00"'],
        "orderBy": ["createTime desc"],
        "alt": ["json"],
    }


def test_recent_messages_raises_when_chat_cannot_be_read(chat: _ChatServer) -> None:
    """A backend without a Chat service and a sign-in removed at Google make the reader raise."""
    with pytest.raises(RuntimeError, match="Google Chat is not connected"):
        GoogleChatChannelBackend().recent_messages(_SINCE, 30)
    backend = GoogleChatAgent()._backend
    assert backend.recent_messages(_SINCE, 30) == []  # an account without a space is no error
    chat.google.access_tokens.clear()  # the user removes the access at Google
    with pytest.raises(HttpError, match="Invalid Credentials"):
        backend.recent_messages(_SINCE, 30)
    assert chat.paths() == ["/v1/spaces", "/v1/spaces"]


def test_recent_messages_under_muse_auth(muse_env: Path, chat: _ChatServer) -> None:
    """Under Muse-auth every request of the reader passes the Sentinel as a read."""
    chat.spaces = [_space(name, "DIRECT_MESSAGE") for name in ("spaces/DM_BO", "spaces/DM_CY")]
    chat.members = {"spaces/DM_BO": ["users/1", "users/2"], "spaces/DM_CY": ["users/3", "users/1"]}
    said = _message("2026-12-07T11:00:00Z", "users/1", "Ada", text="On it")
    chat.messages = {"spaces/DM_BO": [said], "spaces/DM_CY": []}  # nothing new in the second
    backend = GoogleChatAgent()._backend
    assert backend.recent_messages(_SINCE, 30) == [
        _entry(_at(7, 11, 0), "Ada", "direct message", "On it", mine=True)
    ]
    # The policy passes reads and asks for writes: the daemon sent the five GETs with
    # Google's token and holds a message back.
    with pytest.raises(HttpError, match="requires user approval"):
        backend.send_message("spaces/DM_BO", "hello")
    assert [r["method"] for r in chat.requests] == ["GET"] * 5


def test_chat_conversations_names_and_limits_spaces(chat: _ChatServer) -> None:
    """Sort before clipping; show the participants when Google leaves a conversation unnamed."""
    chat.page_cap = 2
    chat.spaces = [
        _space("spaces/G", "GROUP_CHAT"),
        _space("spaces/TEAM", "SPACE", "2026-12-07T10:30:00.250Z", "Launch"),
        _space("spaces/DM", "DIRECT_MESSAGE", "2026-12-07T11:00:00Z"),
        _space("spaces/OLD", "DIRECT_MESSAGE"),
    ]
    chat.members = {"spaces/DM": ["users/1", "users/2"], "spaces/G": []}
    chat.names = {"users/2": "Bo"}
    assert GoogleChatChannelBackend().chat_conversations(3) == [
        {"id": "spaces/DM", "name": "users/1, Bo", "kind": "direct", "where": "",
         "time": _at(7, 11, 0)},
        {"id": "spaces/TEAM", "name": "Launch", "kind": "channel", "where": "",
         "time": _at(7, 10, 30, 0.25)},
        {"id": "spaces/G", "name": "spaces/G", "kind": "group", "where": "", "time": 0.0},
    ]
    assert chat.paths("GET") == [
        "/v1/spaces", "/v1/spaces", "/v1/spaces/DM/members", "/v1/spaces/G/members"
    ]
    assert not chat.paths("POST")


def test_chat_messages_reads_newest_text_oldest_first(
    chat: _ChatServer, isolated_kiss_home: Path
) -> None:
    """Read past an image on a short page, keeping the newest texts without moving a cursor."""
    chat.page_cap = 2
    chat.spaces = [_space(name, "DIRECT_MESSAGE") for name in ("spaces/BO", "spaces/CY")]
    chat.members = {"spaces/BO": ["users/1", "users/2"], "spaces/CY": ["users/3", "users/1"]}
    chat.messages["spaces/BO"] = [
        _message("2026-12-07T09:00:00Z", "users/2", text="Too old"),
        _message("2026-12-07T10:00:00Z", "users/2", fallbackText="Ready?")
        | {"name": "spaces/BO/messages/2"},
        _message("2026-12-07T10:30:00Z", "users/2"),
        _message("2026-12-07T11:00:00.500Z", "users/1", "Ada", text="Yes!")
        | {"name": "spaces/BO/messages/4"},
    ]
    stored = files_under(isolated_kiss_home)
    assert GoogleChatAgent()._backend.chat_messages("spaces/BO", 2) == [
        {"id": "spaces/BO/messages/2", "time": _at(7, 10, 0), "sender": "users/2",
         "text": "Ready?", "mine": False},
        {"id": "spaces/BO/messages/4", "time": _at(7, 11, 0, 0.5), "sender": "Ada",
         "text": "Yes!", "mine": True},
    ]
    assert all(r["method"] == "GET" for r in chat.requests)
    assert chat.requests[-2]["query"] == {
        "pageSize": ["2"], "orderBy": ["createTime desc"], "alt": ["json"]
    }
    assert chat.requests[-1]["query"]["pageToken"] == ["2"]
    assert stored and files_under(isolated_kiss_home) == stored


def test_chat_send_uses_one_approved_write(muse_env: Path, chat: _ChatServer) -> None:
    """One approval sends one message through the Sentinel, not a second one."""
    from kiss.agents.third_party_agents.muse_auth.client import grant

    backend = GoogleChatAgent()._backend
    grant("googlechat", "write", "once")
    assert backend.chat_send("spaces/TEAM", "Ship it!") == {
        "id": "spaces/TEAM/messages/1", "time": _at(7, 13, 0), "sender": "Ada",
        "text": "Ship it!", "mine": True,
    }
    with pytest.raises(RuntimeError, match="requires user approval"):
        backend.chat_send("spaces/TEAM", "Not approved")
    assert chat.paths() == ["/v1/spaces/TEAM/messages"]
    assert chat.requests[0]["method"] == "POST"
    assert chat.requests[0]["body"] == {"text": "Ship it!"}
    assert chat.requests[0]["query"]["messageId"][0].startswith("client-kiss-")


def test_chat_send_does_not_retry_an_empty_answer(chat: _ChatServer) -> None:
    """A successful write without a returned message is not a reason to post again."""
    chat.return_created = False
    assert GoogleChatChannelBackend().chat_send("spaces/TEAM", "Only once") is None
    assert chat.paths() == ["/v1/spaces/TEAM/messages"]
    assert [msg["text"] for msg in chat.messages["spaces/TEAM"]] == ["Only once"]


def test_chat_refuses_an_invalid_space_or_a_revoked_sign_in(chat: _ChatServer) -> None:
    """Only a space resource name may be used; a refusal should show Google's reason alone."""
    backend = GoogleChatAgent()._backend
    with pytest.raises(ValueError, match="Invalid Google Chat space"):
        backend.chat_send("spaces/TEAM/messages/1", "Wrong target")
    assert not chat.requests
    chat.google.access_tokens.clear()
    with pytest.raises(RuntimeError, match="^Google Chat: Invalid Credentials$"):
        backend.chat_conversations(10)
    with pytest.raises(RuntimeError, match="^Google Chat: Invalid Credentials$"):
        backend.chat_messages("spaces/TEAM", 10)
    with pytest.raises(RuntimeError, match=r"^Google Chat: Cannot post messages\.$"):
        backend.chat_send("spaces/TEAM", "Refused")
    assert not chat.messages


@pytest.mark.usefixtures("isolated_kiss_home")
def test_chat_without_a_sign_in() -> None:
    """Trying a new backend without a stored sign-in explains what is missing."""
    with pytest.raises(RuntimeError, match="Google Chat is not connected"):
        GoogleChatChannelBackend().chat_conversations(5)
