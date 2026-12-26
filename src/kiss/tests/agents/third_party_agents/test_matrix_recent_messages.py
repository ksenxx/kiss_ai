# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Matrix room history, the chat's room list and its single-request sends.

Every request goes through the real nio ``AsyncClient`` the backend builds, against a
local homeserver stand-in.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import pytest

from kiss.agents.third_party_agents._channel_agent_utils import (
    default_channel_state,
    derive_state_path,
    save_channel_state,
)
from kiss.agents.third_party_agents.matrix.matrix_sea import (
    _MAX_RECENT_ROOMS,
    _RECENT_ROOM_EVENTS,
    MatrixAgent,
    MatrixChannelBackend,
    _client_from_config,
    _config,
)
from kiss.tests.agents.third_party_agents.recording_http import (
    RecordingHandler,
    RecordingServer,
    serve_recording,
)

_V3 = "/_matrix/client/v3"
_ME = "@me:example.org"
_ANN = "@ann:example.org"
_BOB = "@bob:example.org"
_DEV = "!dev:example.org"
_DM = "!dm:example.org"
_OPS = "!ops:example.org"
_GROUP = "!group:example.org"
_DIRECT = f"/user/{_ME}/account_data/m.direct"
_SEND = f"/rooms/{_DEV}/send/m.room.message"
_NOW = 1796700000.0
_SINCE = _NOW - 3 * 86400
_REACTION = {"m.relates_to": {"rel_type": "m.annotation", "event_id": "$10", "key": "+1"}}


def _event(
    sender: str, age: float, content: dict[str, Any], kind: str = "m.room.message", **extra: Any
) -> dict[str, Any]:
    """Return a room event of type *kind* that *sender* sent *age* seconds before :data:`_NOW`."""
    return {
        "type": kind,
        "event_id": f"${age}",
        "sender": sender,
        "origin_server_ts": int((_NOW - age) * 1000),
        "content": content,
        **extra,
    }


def _text(sender: str, age: float, body: str, msgtype: str = "m.text") -> dict[str, Any]:
    """Return a textual ``m.room.message`` event (see :func:`_event`)."""
    return _event(sender, age, {"msgtype": msgtype, "body": body})


def _message(age: float, sender: str, where: str, text: str, mine: bool = False) -> dict[str, Any]:
    """Return the reader's dict for a message sent *age* seconds before :data:`_NOW`."""
    return {"time": _NOW - age, "sender": sender, "where": where, "text": text, "mine": mine}


class _Homeserver(RecordingServer):
    """Homeserver stand-in answering Matrix reads and sends from two tables.

    ``answers`` maps a client-server path (unquoted, without the
    ``/_matrix/client/v3`` prefix) to its JSON answer, of which a history
    is cut to the ``limit`` newest events asked for, and ``refused`` holds
    the paths answered 403 ``M_FORBIDDEN``. A ``PUT`` to send a message is
    looked up without its transaction id. Other requests get 404 ``M_NOT_FOUND``.
    """

    def __init__(self, address: tuple[str, int], handler: type) -> None:
        super().__init__(address, handler)
        self.answers: dict[str, Any] = {}
        self.refused: set[str] = set()

    def serve_rooms(self, rooms: dict[str, list[dict[str, Any]]]) -> None:
        """Answer the room list with *rooms*, each room's history with its events, whoami."""
        self.answers["/account/whoami"] = {"user_id": _ME}
        self.answers["/joined_rooms"] = {"joined_rooms": list(rooms)}
        for room, events in rooms.items():
            self.answers[f"/rooms/{room}/messages"] = {"chunk": events, "start": "t9", "end": "t1"}

    def seen(self) -> list[str]:
        """Return the unquoted paths of the recorded requests, without the API prefix."""
        return [unquote(path).removeprefix(_V3) for path in self.paths()]


class _Handler(RecordingHandler):
    """Records each request and answers it from the tables of :class:`_Homeserver`."""

    server: _Homeserver  # type: ignore[assignment]

    def _serve(self) -> None:
        """Record the request; answer the path's refusal, its answer or 404."""
        entry = self.record_request(self._read_body())
        path = unquote(entry["path"]).removeprefix(_V3)
        if self.command == "PUT" and "/send/m.room.message/" in path:
            path = path.rsplit("/", 1)[0]
        answer = self.server.answers.get(path) if self.command in ("GET", "PUT") else None
        if path in self.server.refused:
            self._json(403, {"errcode": "M_FORBIDDEN", "error": "refused"})
        elif answer is None:
            self._json(404, {"errcode": "M_NOT_FOUND", "error": "not found"})
        elif "chunk" in answer:
            self._json(200, answer | {"chunk": answer["chunk"][: int(entry["query"]["limit"][0])]})
        else:
            self._json(200, answer)

    do_GET = do_POST = do_PUT = _serve  # noqa: N815


@pytest.fixture
def homeserver(isolated_kiss_home: Path) -> Iterator[_Homeserver]:
    """A local homeserver stand-in; ``KISS_HOME`` is isolated so no real config is read."""
    yield from serve_recording(_Handler, _Homeserver)


def _read(server: _Homeserver, limit: int = 25, user_id: str = _ME) -> list[dict[str, Any]]:
    """Read the messages since :data:`_SINCE` through a real nio client talking to *server*."""
    backend = MatrixChannelBackend()
    backend._client = _client_from_config(
        {"homeserver_url": server.base_url, "access_token": "tok", "user_id": user_id}
    )
    try:
        return backend.recent_messages(_SINCE, limit)
    finally:
        backend.disconnect()


def test_text_messages_of_every_room_are_mapped_newest_first(homeserver: _Homeserver) -> None:
    """Text, notice and emote messages of the window come back; every other event is skipped.

    Each room costs one history request, and each room name and sender one state lookup;
    a room without a name goes by its canonical alias, which is one more lookup.
    """
    megolm = {"algorithm": "m.megolm.v1.aes-sha2", "ciphertext": "AwgA", "sender_key": "k"}
    megolm |= {"device_id": "D", "session_id": "s"}
    homeserver.serve_rooms(
        {
            _DEV: [
                _text(_ANN, 10, "Can you review the parser fix?"),
                _event(_BOB, 20, {"membership": "leave"}, "m.room.member", state_key=_BOB),
                _event(_BOB, 30, {"name": "Dev"}, "m.room.name", state_key=""),
                _event(_ANN, 40, _REACTION, "m.reaction"),
                _text(_ME, 50, "is on it", "m.emote"),
                _event(_ANN, 60, {"msgtype": "m.image", "body": "shot.png", "url": "mxc://e/s"}),
                _text(_ANN, 70, " \n"),
                _event(_ANN, 80, {}, unsigned={"redacted_because": _text(_ANN, 75, "")}),
                _event(_ANN, 90, megolm, "m.room.encrypted"),
                {"type": "m.room.message", "content": {"msgtype": "m.text", "body": "no sender"}},
                _text(_ANN, 100, "Build 512 passed", "m.notice"),
                _text(_ANN, 3 * 86400 + 1, "older than the window"),
            ],
            _DM: [_text(_BOB, 25, "Lunch tomorrow?")],
            _OPS: [_text(_BOB, 35, "Disk is full on build-3")],
        }
    )
    alias = {"alias": "#ops:example.org", "alt_aliases": ["#oncall:example.org"]}
    homeserver.answers[f"/rooms/{_OPS}/state/m.room.canonical_alias"] = alias
    homeserver.answers[f"/rooms/{_DEV}/state/m.room.name"] = {"name": "Dev"}
    homeserver.answers[f"/rooms/{_DEV}/state/m.room.member/{_ANN}"] = {"displayname": "Ann Lee"}
    homeserver.answers[f"/rooms/{_DM}/state/m.room.member/{_BOB}"] = {"membership": "join"}
    homeserver.refused.add(f"/rooms/{_DM}/state/m.room.name")
    assert _read(homeserver) == [
        _message(10, "Ann Lee", "Dev", "Can you review the parser fix?"),
        _message(25, _BOB, "direct message", "Lunch tomorrow?"),
        _message(35, _BOB, "#ops:example.org", "Disk is full on build-3"),
        _message(50, _ME, "Dev", "is on it", mine=True),
        _message(100, "Ann Lee", "Dev", "Build 512 passed"),
    ]
    assert homeserver.seen() == [
        "/joined_rooms",
        f"/rooms/{_DEV}/messages",
        f"/rooms/{_DM}/messages",
        f"/rooms/{_OPS}/messages",
        f"/rooms/{_DEV}/state/m.room.member/{_ANN}",
        f"/rooms/{_DEV}/state/m.room.name",
        f"/rooms/{_DM}/state/m.room.member/{_BOB}",
        f"/rooms/{_DM}/state/m.room.name",
        f"/rooms/{_DM}/state/m.room.canonical_alias",
        f"/rooms/{_OPS}/state/m.room.member/{_BOB}",
        f"/rooms/{_OPS}/state/m.room.name",
        f"/rooms/{_OPS}/state/m.room.canonical_alias",
        f"/rooms/{_DEV}/state/m.room.member/{_ME}",
    ]
    sent = {(request["method"], request["authorization"]) for request in homeserver.requests}
    assert sent == {("GET", "Bearer tok")}
    assert homeserver.requests[1]["query"] == {"dir": ["b"], "limit": [str(_RECENT_ROOM_EVENTS)]}


def test_events_without_text_do_not_use_up_the_page_of_a_room(homeserver: _Homeserver) -> None:
    """A room is asked for 100 events at least: 60 reactions do not hide the text under them."""
    reactions = [_event(_ANN, age, _REACTION, "m.reaction") for age in range(1, 61)]
    homeserver.serve_rooms({_DEV: [*reactions, _text(_ANN, 70, "Ship it")]})
    assert [message["text"] for message in _read(homeserver, limit=1)] == ["Ship it"]
    assert [message["text"] for message in _read(homeserver, limit=150)] == ["Ship it"]
    asked = [r["query"]["limit"] for r in homeserver.requests if r["path"].endswith("/messages")]
    assert (_RECENT_ROOM_EVENTS, asked) == (100, [["100"], ["150"]])


def test_room_cap_and_limit_bound_the_requests(homeserver: _Homeserver) -> None:
    """Only the first rooms are read, and only the newest ``limit`` messages are named."""
    rooms = [f"!r{index}:example.org" for index in range(_MAX_RECENT_ROOMS + 2)]
    homeserver.serve_rooms(
        {room: [_text(_ANN, 1000 - index, f"m{index}")] for index, room in enumerate(rooms)}
    )
    messages = _read(homeserver, limit=2)
    newest = [_MAX_RECENT_ROOMS - 1, _MAX_RECENT_ROOMS - 2]
    assert [message["text"] for message in messages] == [f"m{index}" for index in newest]
    assert homeserver.seen()[1:] == [
        *(f"/rooms/{room}/messages" for room in rooms[:_MAX_RECENT_ROOMS]),
        *(
            f"/rooms/{rooms[index]}/state/{event}"
            for index in newest
            for event in (f"m.room.member/{_ANN}", "m.room.name", "m.room.canonical_alias")
        ),
    ]


def test_token_owner_is_asked_when_the_config_stores_no_user_id(homeserver: _Homeserver) -> None:
    """A hand-supplied token without a user id still marks the user's own messages."""
    homeserver.serve_rooms({_DEV: [_text(_ME, 10, "done"), _text(_ANN, 20, "thanks")]})
    messages = _read(homeserver, user_id="")
    assert [message["mine"] for message in messages] == [True, False]
    assert homeserver.seen()[:3] == ["/joined_rooms", "/account/whoami", f"/rooms/{_DEV}/messages"]
    assert homeserver.seen().count("/account/whoami") == 1


@pytest.mark.parametrize(
    ("path", "action"),
    [
        ("/joined_rooms", "room list"),
        ("/account/whoami", "account lookup"),
        (f"/rooms/{_DEV}/messages", f"history of {_DEV}"),
    ],
)
def test_refused_request_raises(homeserver: _Homeserver, path: str, action: str) -> None:
    """A refused room list, account lookup or history fails the read with the server's error."""
    homeserver.serve_rooms({_DEV: [_text(_ANN, 10, "hi")]})
    homeserver.refused.add(path)
    with pytest.raises(RuntimeError, match=f"Matrix {action} failed: M_FORBIDDEN refused"):
        _read(homeserver, user_id="")
    assert homeserver.seen()[-1] == path


def test_missing_sign_in_raises() -> None:
    """Without a client there is nothing to read from."""
    with pytest.raises(RuntimeError, match="Matrix client not connected"):
        MatrixChannelBackend().recent_messages(_SINCE, 25)


def _files(root: Path) -> dict[Path, tuple[bytes, int]]:
    """Return the content and modification time of every file under *root*."""
    return {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in root.rglob("*") if p.is_file()}


def test_read_moves_no_sync_token_and_changes_no_file(
    homeserver: _Homeserver, isolated_kiss_home: Path
) -> None:
    """Between two polls of the gateway the read makes no sync and leaves every file as it was."""
    homeserver.serve_rooms({_DEV: [_text(_ANN, 10, "ping")]})
    homeserver.answers["/sync"] = {"next_batch": "s2"}
    homeserver.answers[f"/rooms/{_DEV}/state/m.room.name"] = {"name": "Dev"}
    _config.save({"homeserver_url": homeserver.base_url, "access_token": "tok", "user_id": _ME})
    state_path = derive_state_path(MatrixAgent, "Matrix", "default", _DEV)
    backend = MatrixAgent()._backend
    try:
        cursor = backend.poll_messages(_DEV, "0")[1]
        save_channel_state(state_path, {**default_channel_state(), "cursor": cursor})
        before = _files(isolated_kiss_home)
        assert {_config.path, state_path} <= before.keys()
        assert [message["text"] for message in backend.recent_messages(_SINCE, 25)] == ["ping"]
        assert [room["id"] for room in backend.chat_conversations(10)] == [_DEV]
        assert [message["text"] for message in backend.chat_messages(_DEV, 25)] == ["ping"]
        assert _files(isolated_kiss_home) == before
        assert (cursor, backend._next_batch, backend._client.next_batch) == ("s2", "s2", "s2")
        backend.poll_messages(_DEV, cursor)
    finally:
        backend.disconnect()
    syncs = [r["query"].get("since") for r in homeserver.requests if r["path"].endswith("/sync")]
    assert syncs == [None, ["s2"]]
    assert {request["method"] for request in homeserver.requests} == {"GET"}


@pytest.fixture
def chat(homeserver: _Homeserver) -> Iterator[MatrixChannelBackend]:
    """A signed-in agent, not yet connected, whose token has no stored user id."""
    homeserver.serve_rooms({_DEV: []})
    _config.save({"homeserver_url": homeserver.base_url, "access_token": "tok"})
    agent = MatrixAgent()
    assert agent._is_authenticated()
    try:
        yield agent._backend
    finally:
        agent._backend.disconnect()


def test_chat_conversations(homeserver: _Homeserver, chat: MatrixChannelBackend) -> None:
    """Name direct, group and channel rooms and take the most recently active, not first joined."""
    homeserver.serve_rooms(
        {
            _OPS: [],
            _DEV: [_text(_ME, 60, "ready")],
            _DM: [_text(_ANN, 7.25, "hi")],
            _GROUP: [_text(_BOB, 10, "lunch?")],
        }
    )
    homeserver.answers[_DIRECT] = {_ANN: [_DM, "!left:example.org"]}
    homeserver.answers[f"/rooms/{_DM}/state/m.room.member/{_ANN}"] = {"displayname": "Ann Lee"}
    homeserver.answers[f"/rooms/{_GROUP}/joined_members"] = {
        "joined": {_ME: {}, _BOB: {}, _ANN: {"display_name": "Ann"}}
    }
    homeserver.answers[f"/rooms/{_DEV}/state/m.room.name"] = {"name": "Dev"}
    homeserver.answers[f"/rooms/{_OPS}/state/m.room.canonical_alias"] = {
        "alias": "#ops:example.org"
    }
    rooms = chat.chat_conversations(10)
    assert [(r["id"], r["name"], r["kind"], r["time"]) for r in rooms] == [
        (_DM, "Ann Lee", "direct", _NOW - 7.25),
        (_GROUP, f"{_BOB}, Ann", "group", _NOW - 10),
        (_DEV, "Dev", "channel", _NOW - 60),
        (_OPS, "#ops:example.org", "channel", 0.0),
    ]
    assert {r["where"] for r in rooms} == {"example.org"}
    assert chat.chat_conversations(2) == rooms[:2]
    assert homeserver.seen().count("/account/whoami") == 1
    requests = {(r["method"], r["authorization"]) for r in homeserver.requests}
    assert requests == {("GET", "Bearer tok")}


def test_chat_without_direct_map(homeserver: _Homeserver, chat: MatrixChannelBackend) -> None:
    """A missing m.direct account record is normal; an unnamed pair is still a direct chat."""
    homeserver.answers[f"/rooms/{_DEV}/joined_members"] = {"joined": {_ME: {}, _BOB: {}}}
    assert chat.chat_conversations(1) == [
        {"id": _DEV, "name": _BOB, "kind": "direct", "where": "example.org", "time": 0.0}
    ]


def test_chat_messages(homeserver: _Homeserver, chat: MatrixChannelBackend) -> None:
    """Return the last text messages in reading order and look up each sender just once."""
    homeserver.serve_rooms(
        {
            _DEV: [
                _text(_ME, 10.5, "yes"),
                _event(_ANN, 15, _REACTION, "m.reaction"),
                _text(_ANN, 20, "ready?"),
                _text(_ANN, 30, " "),
                _text(_ANN, 40, "hi", "m.notice"),
                _text(_ME, 50, "too old"),
            ]
        }
    )
    member = f"/rooms/{_DEV}/state/m.room.member/{_ANN}"
    homeserver.answers[member] = {"displayname": "Ann"}
    assert chat.chat_messages(_DEV, 3) == [
        {"id": "$40", "time": _NOW - 40, "sender": "Ann", "text": "hi", "mine": False},
        {"id": "$20", "time": _NOW - 20, "sender": "Ann", "text": "ready?", "mine": False},
        {"id": "$10.5", "time": _NOW - 10.5, "sender": _ME, "text": "yes", "mine": True},
    ]
    assert homeserver.seen().count(member) == 1
    history = [r["query"] for r in homeserver.requests if r["path"].endswith("/messages")]
    assert history == [{"dir": ["b"], "limit": [str(_RECENT_ROOM_EVENTS)]}]


def test_chat_send(homeserver: _Homeserver, chat: MatrixChannelBackend) -> None:
    """A send writes one text event; Matrix acknowledges the id but supplies no timestamp."""
    homeserver.answers[_SEND] = {"event_id": "$sent"}
    homeserver.answers[f"/rooms/{_DEV}/state/m.room.member/{_ME}"] = {"displayname": "Lee"}
    text = "Can we ship?\nThanks!"
    assert chat.chat_send(_DEV, text) == {
        "id": "$sent",
        "time": 0.0,
        "sender": "Lee",
        "text": text,
        "mine": True,
    }
    (write,) = [r for r in homeserver.requests if r["method"] != "GET"]
    assert (write["method"], write["authorization"]) == ("PUT", "Bearer tok")
    path, transaction = unquote(write["path"]).rsplit("/", 1)
    assert path == _V3 + _SEND and transaction
    assert write["body"] == {"msgtype": "m.text", "body": text}


def test_chat_never_sends_plaintext_to_encrypted_rooms(
    homeserver: _Homeserver, chat: MatrixChannelBackend
) -> None:
    """An access token alone cannot decrypt or safely post in an encrypted room."""
    homeserver.answers[f"/rooms/{_DEV}/state/m.room.encryption"] = {
        "algorithm": "m.megolm.v1.aes-sha2"
    }
    assert chat.chat_conversations(1) == []
    with pytest.raises(RuntimeError, match="encrypted"):
        chat.chat_send(_DEV, "private")
    assert {r["method"] for r in homeserver.requests} == {"GET"}


@pytest.mark.parametrize(
    "path",
    [
        "/joined_rooms",
        _DIRECT,
        f"/rooms/{_DEV}/joined_members",
        f"/rooms/{_DEV}/state/m.room.encryption",
    ],
)
def test_chat_list_refused(homeserver: _Homeserver, chat: MatrixChannelBackend, path: str) -> None:
    """A refusal must not be taken for an empty account or a missing optional state event."""
    homeserver.refused.add(path)
    with pytest.raises(RuntimeError, match="M_FORBIDDEN refused"):
        chat.chat_conversations(5)


def test_chat_history_and_send_refused(homeserver: _Homeserver, chat: MatrixChannelBackend) -> None:
    """Refusals of room history and sending reach the caller; a rejected send is not retried."""
    homeserver.refused.update({f"/rooms/{_DEV}/messages", _SEND})
    with pytest.raises(RuntimeError, match=f"history of {_DEV} failed: M_FORBIDDEN refused"):
        chat.chat_messages(_DEV, 5)
    with pytest.raises(RuntimeError, match=f"send to {_DEV} failed: M_FORBIDDEN refused"):
        chat.chat_send(_DEV, "no")
    assert len(homeserver.paths("PUT")) == 1
