# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration tests reproducing verified bugs in twitch_sea.

Runs a real in-process HTTP server that records request paths/bodies and
returns Helix-shaped JSON. No mocks, patches, or test doubles.  (The Tlon
bugs found in the same hunt live in test_bughunt_round2_tlon_phone_wa.py.)

Bugs covered:
- Twitch Helix endpoint corruption: ``/third_party_agents`` -> ``/channels``
  and ``/search/third_party_agents`` -> ``/search/channels``.
- Twitch ``send_message`` omitting the required ``sender_id`` field.
- Twitch ``_get``/``_post`` silently swallowing HTTP 4xx errors.
- A failed read reported as "offline", "not found" or an empty list.
- A chat message Twitch dropped (``is_sent: false``) reported as sent.
- A large page cut in the middle of its JSON.
- A rejected new token left in the agent's backend.
- A refused or malformed ``/users`` answer saved as a sign-in.
- The sender id of a replaced sign-in cached for the new one.

A sign-in is stored and taken over by the agent's backend under one
lock, which a clear takes too, so a clear cannot come between the two
steps and be undone by the second.  No test stops a sign-in between its
steps: nothing real (a request, a file lock) lies between them to hold
it at, only a patch of the product code would.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Any

import pytest
import requests

from kiss.agents.third_party_agents.twitch import twitch_sea
from kiss.agents.third_party_agents.twitch.twitch_sea import TwitchAgent, TwitchChannelBackend
from kiss.tests.agents.third_party_agents.muse_test_utils import auth_tools
from kiss.tests.agents.third_party_agents.recording_http import (
    RecordingHandler,
    RecordingServer,
    recording_server,
)
from kiss.tests.server.pause import Pause, any_call


class _HelixHandler(RecordingHandler):
    """Serves the Twitch Helix endpoints the backend uses."""

    canned: tuple[int, dict[str, Any]] | None = None  # the answer to every request, when set

    def do_GET(self) -> None:  # noqa: N802
        self.record_request(None)
        token = self.headers.get("Authorization", "").removeprefix("Bearer ")
        if self.canned:
            self._json(*self.canned)
        elif self.path.startswith("/users"):
            user_id = "botid123" if token.startswith("tok") else f"id-of-{token}"
            self._json(200, {"data": [{"id": user_id, "login": "kissbot"}]})
        elif self.path.startswith("/channels"):
            self._json(200, {"data": [{"broadcaster_id": "123", "broadcaster_login": "streamer"}]})
        elif self.path.startswith("/search/channels"):
            self._json(200, {"data": [{"broadcaster_login": "streamer"}]})
        else:
            self._json(404, {"error": "Not Found", "status": 404})

    def do_POST(self) -> None:  # noqa: N802
        self.record_request(self._read_raw().decode())
        if self.canned:
            self._json(*self.canned)
        elif self.path.startswith("/chat/messages"):
            self._json(200, {"data": [{"message_id": "m1", "is_sent": True}]})
        elif self.path.startswith("/moderation/bans"):
            self._json(400, {"error": "Bad Request", "status": 400, "message": "missing field"})
        else:
            self._json(404, {"error": "Not Found", "status": 404})


@pytest.fixture()
def server() -> Iterator[RecordingServer]:
    """A recording server emulating Twitch Helix."""
    with recording_server(_HelixHandler) as srv:
        yield srv


class TestTwitchBackendBugs:
    """Twitch Helix endpoint corruption, missing sender_id, silent HTTP errors."""

    @pytest.fixture(autouse=True)
    def _backend(self, server: RecordingServer) -> None:
        self.server = server
        self.backend = TwitchChannelBackend(helix_base=server.base_url)
        self.backend._client_id = "cid"
        self.backend._access_token = "tok"

    def test_get_channel_info_hits_channels_endpoint(self) -> None:
        """get_channel_info must call GET /channels?broadcaster_id=..."""
        result = json.loads(self.backend.get_channel_info("123"))
        gets = [r for r in self.server.requests if r["method"] == "GET"]
        assert any(
            r["path"] == "/channels" and r["query"].get("broadcaster_id") == ["123"] for r in gets
        ), f"expected GET /channels?broadcaster_id=123, saw {gets}"
        assert not any("third_party_agents" in r["path"] for r in gets), gets
        assert result["ok"] is True
        assert result["channel"]["broadcaster_login"] == "streamer"

    def test_search_hits_search_channels_endpoint(self) -> None:
        """Channel search must call GET /search/channels."""
        result = json.loads(self.backend.search_channels("streamer"))
        paths = self.server.paths("GET")
        assert "/search/channels" in paths, f"expected GET /search/channels, saw {paths}"
        assert not any("third_party_agents" in p for p in paths), paths
        assert result["ok"] is True

    def test_send_message_includes_sender_id(self) -> None:
        """Contract send_message must POST /chat/messages with sender_id."""
        self.backend.send_message("bcast1", "hello there")
        posts = [
            r
            for r in self.server.requests
            if r["method"] == "POST" and r["path"].startswith("/chat/messages")
        ]
        assert posts, f"no POST /chat/messages seen: {self.server.requests}"
        body = json.loads(posts[-1]["body"])
        assert body["broadcaster_id"] == "bcast1"
        assert body["message"] == "hello there"
        assert body.get("sender_id") == "botid123", f"sender_id missing/wrong in body: {body}"

    def test_send_chat_message_still_includes_sender_id(self) -> None:
        """Explicit send_chat_message keeps passing sender_id through."""
        result = json.loads(self.backend.send_chat_message("bcast1", "sender9", "hi"))
        body = json.loads(self.server.requests[-1]["body"])
        assert body["sender_id"] == "sender9"
        assert result["ok"] is True

    def test_post_http_error_is_not_reported_ok(self) -> None:
        """A 4xx Helix response must not be reported as ok: true."""
        result = json.loads(self.backend.ban_user("b1", "m1", "u1", duration=10, reason="spam"))
        assert result["ok"] is False, f"4xx error reported as success: {result}"

    @pytest.mark.parametrize("status", [401, 503])
    def test_failed_read_is_not_an_empty_answer(
        self, status: int, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A read Helix refused is ``ok: false``; only a 200 without rows means "none"."""
        refused = {"error": "Refused", "status": status, "message": "try later"}
        monkeypatch.setattr(_HelixHandler, "canned", (status, refused))
        for answer in (
            self.backend.get_stream_info("streamer"),
            self.backend.get_channel_info("123"),
            self.backend.get_user_info("streamer"),
            self.backend.search_channels("streamer"),
            self.backend.get_clips("123"),
            self.backend.get_chatters("123"),
        ):
            assert json.loads(answer)["ok"] is False and "try later" in answer, answer
        with pytest.raises(RuntimeError, match="try later"):
            self.backend.send_message("bcast1", "hi")  # its sender lookup failed
        assert self.server.paths("POST") == []

        monkeypatch.setattr(_HelixHandler, "canned", (200, {"data": []}))
        offline = {"ok": True, "live": False, "channel": "streamer"}
        assert json.loads(self.backend.get_stream_info("streamer")) == offline
        assert json.loads(self.backend.search_channels("streamer")) == {"ok": True, "channels": []}
        assert json.loads(self.backend.get_clips("123")) == {"ok": True, "clips": []}
        assert json.loads(self.backend.get_channel_info("123"))["error"] == "Channel not found"
        assert json.loads(self.backend.get_user_info("streamer"))["error"] == "User not found"

    def test_dropped_chat_message_is_a_failed_send(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A 200 whose receipt is not ``is_sent: true`` (AutoMod, a ban) is no sent message."""
        reason = {"code": "msg_rejected", "message": "held by AutoMod"}
        receipt = {"message_id": "", "is_sent": False, "drop_reason": reason}
        monkeypatch.setattr(_HelixHandler, "canned", (200, {"data": [receipt]}))
        self.backend._user_id = "botid123"
        result = json.loads(self.backend.send_chat_message("bcast1", "sender9", "hi"))
        assert result["ok"] is False and "held by AutoMod" in result["error"]
        with pytest.raises(RuntimeError, match="held by AutoMod"):
            self.backend.send_message("bcast1", "hi")
        monkeypatch.setattr(_HelixHandler, "canned", (200, {"data": []}))
        assert json.loads(self.backend.send_chat_message("bcast1", "sender9", "hi"))["ok"] is False

    def test_large_page_is_cut_to_valid_json(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A page over the 8000-character cap loses rows, not the end of its JSON text."""
        rows = [{"broadcaster_login": f"streamer{n}", "title": "t" * 200} for n in range(100)]
        monkeypatch.setattr(_HelixHandler, "canned", (200, {"data": rows}))
        for answer in (
            self.backend.search_channels("streamer"),
            self.backend.get_clips("123"),
            self.backend.get_chatters("123"),
            self.backend.get_channel_info("123"),
        ):
            result = json.loads(answer)
            assert len(answer) <= 8000 and result["ok"] is True, answer
        assert result == {"ok": True, "channel": rows[0]}  # the one channel fits
        assert json.loads(self.backend.get_clips("123"))["truncated"] is True


def test_rejected_token_leaves_the_working_sign_in_in_use(server: RecordingServer) -> None:
    """authenticate_twitch checks a new token before the agent's backend uses it."""
    agent = TwitchAgent()
    backend = agent._backend
    backend._helix_base = server.base_url
    tools = auth_tools(agent)
    assert json.loads(tools["authenticate_twitch"]("cid", access_token="tok"))["ok"] is True
    backend._user_id = "account-of-an-earlier-sign-in"
    _HelixHandler.canned = (401, {"error": "Unauthorized", "status": 401, "message": "bad token"})
    try:
        rejected = json.loads(tools["authenticate_twitch"]("other-cid", access_token="bad"))
    finally:
        _HelixHandler.canned = None
    assert rejected["ok"] is False and "bad token" in rejected["error"]
    assert (backend._client_id, backend._access_token) == ("cid", "tok")
    assert json.loads(tools["check_twitch_auth"]()) == {"ok": True, "login": "kissbot"}
    assert server.requests[-1]["authorization"] == "Bearer tok"

    # A sign-in that was accepted is another account: its id is looked up anew.
    assert json.loads(tools["authenticate_twitch"]("cid", access_token="tok2"))["ok"] is True
    backend.send_message("bcast1", "hi")
    assert json.loads(server.requests[-1]["body"])["sender_id"] == "botid123"


@pytest.mark.parametrize(
    "answer",
    [
        (401, {"data": []}),
        (200, {"data": [None]}),
        (200, {"data": [{"id": {"unexpected": True}, "login": "test"}]}),  # no sender id
        (200, {"data": [{"id": "u1", "login": 7}]}),
    ],
)
def test_refused_or_malformed_lookup_is_not_a_sign_in(
    server: RecordingServer, answer: tuple[int, dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A ``/users`` answer Helix refused, or one without an account row, replaces no sign-in."""
    agent = TwitchAgent()
    backend = agent._backend
    backend._helix_base = server.base_url
    tools = auth_tools(agent)
    assert json.loads(tools["authenticate_twitch"]("cid", access_token="tok"))["ok"] is True
    saved = twitch_sea._config.path.read_text()
    monkeypatch.setattr(_HelixHandler, "canned", answer)
    assert json.loads(tools["authenticate_twitch"]("other-cid", access_token="bad"))["ok"] is False
    assert twitch_sea._config.path.read_text() == saved
    assert (backend._client_id, backend._access_token, backend._user_id) == (
        "cid",
        "tok",
        "botid123",
    )
    assert json.loads(tools["check_twitch_auth"]())["ok"] is False
    assert TwitchChannelBackend(server.base_url).connect() is False


def test_chat_message_is_posted_with_the_sign_in_of_its_sender(server: RecordingServer) -> None:
    """A send that has its sender posts as that sender, whatever signs in before the POST.

    The POST took the session and the headers the backend had by then:
    the sender of one sign-in went out with the token of the next.
    """
    agent = TwitchAgent()
    backend = agent._backend
    backend._helix_base = server.base_url
    tools = auth_tools(agent)
    assert json.loads(tools["authenticate_twitch"]("cid", access_token="a"))["ok"] is True
    held = Pause(TwitchChannelBackend._send_chat.__code__, any_call)
    with ThreadPoolExecutor(1) as pool, held:
        send = pool.submit(backend.send_message, "bcast1", "from a")
        assert held.paused.wait(10.0)  # the sender is chosen: the one of "a"
        assert json.loads(tools["authenticate_twitch"]("cid", access_token="b"))["ok"] is True
        held.release()
        send.result(timeout=10)
    posted = server.requests[-1]
    assert json.loads(posted["body"])["sender_id"] == "id-of-a"
    assert posted["authorization"] == "Bearer a"


def _users_answer_of(token: str, frame_locals: dict[str, Any]) -> bool:
    """Match the read of a ``/users`` answer to *token*: a *matching* of :class:`Pause`."""
    request = frame_locals["self"].request
    return (
        request is not None
        and request.path_url.startswith("/users")
        and request.headers.get("Authorization") == f"Bearer {token}"
    )


def test_sender_of_a_replaced_sign_in_is_not_cached(server: RecordingServer) -> None:
    """A sender lookup answered after another sign-in took the backend over is not that one's.

    The lookup is held where its answer has arrived but is not read yet,
    so the sign-in of "b" lands before the send compares the sign-ins.
    """
    first = TwitchAgent()
    first._backend._helix_base = server.base_url
    assert json.loads(auth_tools(first)["authenticate_twitch"]("cid", access_token="a"))["ok"]
    agent = TwitchAgent()  # holds the stored sign-in; its first send looks the sender up
    backend = agent._backend
    backend._helix_base = server.base_url
    held = Pause(requests.Response.json.__code__, partial(_users_answer_of, "a"))
    with ThreadPoolExecutor(1) as pool:
        with held:  # leaving it releases the lookup, also when an assertion fails
            send = pool.submit(backend.send_message, "bcast1", "from a")
            assert held.paused.wait(10)
            answer = auth_tools(agent)["authenticate_twitch"]("cid", access_token="b")
            assert json.loads(answer)["ok"] is True
        with pytest.raises(RuntimeError, match="sign-in changed"):
            send.result(timeout=10)
    assert not held.expired  # the lookup went on when released, after the sign-in of "b"
    assert backend._user_id == "id-of-b"
    assert server.paths("POST") == []
    backend.send_message("bcast1", "from b")
    assert json.loads(server.requests[-1]["body"])["sender_id"] == "id-of-b"
    assert server.requests[-1]["authorization"] == "Bearer b"
