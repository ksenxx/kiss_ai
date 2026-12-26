# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Round-2 bug-hunt integration tests for BlueBubbles, Nextcloud Talk, and
Synology Chat channel backends.

No mock/patch libraries: real in-process ``RecordingServer`` instances
record every request (method/path/query/body) and return BlueBubbles-,
Nextcloud-OCS-, and Synology-shaped JSON.  Backends read their server URL
from ``<KISS_HOME>/third_party_agents/*/config.json``; each test runs
under an isolated ``KISS_HOME``.
"""

from __future__ import annotations

import json
import sys
import threading
import urllib.error
import urllib.request
from collections.abc import Callable
from operator import itemgetter
from pathlib import Path
from typing import Any, cast
from urllib.parse import parse_qs, urlencode

import pytest

from kiss.agents.third_party_agents._account_inbox import INBOX_FILE
from kiss.agents.third_party_agents.bluebubbles.bluebubbles_sea import (
    BlueBubblesAgent,
    BlueBubblesChannelBackend,
)
from kiss.agents.third_party_agents.bluebubbles.bluebubbles_sea import _config as bb_config
from kiss.agents.third_party_agents.nextcloud import nextcloud_sea as nc_mod
from kiss.agents.third_party_agents.nextcloud.nextcloud_sea import NextcloudTalkChannelBackend
from kiss.agents.third_party_agents.synology import synology_sea as syno_mod
from kiss.agents.third_party_agents.synology.synology_sea import SynologyChatChannelBackend
from kiss.agents.third_party_agents.webhook.webhook_sea import WebhookChannelBackend
from kiss.core.file_lock import unlock
from kiss.tests.agents.third_party_agents.muse_test_utils import (
    HoldAt,
    auth_tools,
    ended_or_stopped,
    traced_worker,
)
from kiss.tests.agents.third_party_agents.recording_http import (
    RecordingHandler,
    RecordingServer,
    recording_server,
    send_pieces,
)
from kiss.tests.server.pause import CallSeen

Responder = Callable[[str, str, dict[str, list[str]], bytes], tuple[int, dict[str, Any]]]


def _ok_responder(
    method: str, path: str, query: dict[str, list[str]], body: bytes
) -> tuple[int, dict[str, Any]]:
    return 200, {}


class _ResponderServer(RecordingServer):
    """Recording server whose JSON answers come from a swappable ``responder``."""

    def __init__(self, address: tuple[str, int], handler: type) -> None:
        super().__init__(address, handler)
        self.responder: Responder = _ok_responder


class _Handler(RecordingHandler):
    def _handle(self) -> None:
        srv = cast(_ResponderServer, self.server)
        body = self._read_raw()
        entry = self.record_request(body.decode("utf-8", "replace"), raw_path=self.path)
        status, payload = srv.responder(self.command, entry["path"], entry["query"], body)
        self._json(status, payload)

    do_GET = do_POST = do_PUT = do_DELETE = _handle  # noqa: N815


_BB_MSG_PENDING = {
    "guid": "m-guid-1",
    "text": "hello agent",
    "dateCreated": 1700000000123,
    "isFromMe": False,
    "sender": {"address": "+15550001111"},
    "chats": [{"guid": "iMessage;-;+15550001111"}],
}
_BB_MSG_FROM_ME = {
    "guid": "m-guid-2",
    "text": "my own reply",
    "dateCreated": 1700000000456,
    "isFromMe": True,
    "sender": {"address": "me@example.com"},
    "chats": [{"guid": "iMessage;-;+15550001111"}],
}


def _bb_responder(messages: list[dict[str, Any]], send_status: int = 200) -> Responder:
    def respond(
        method: str, path: str, query: dict[str, list[str]], body: bytes
    ) -> tuple[int, dict[str, Any]]:
        if path == "/api/v1/server/info":
            return 200, {"status": 200, "data": {"os_version": "test"}}
        if path == "/api/v1/message/query":
            return 200, {"status": 200, "data": messages}
        if path == "/api/v1/message/text":
            if send_status != 200:
                return send_status, {"status": send_status, "error": {"message": "send failed"}}
            return 200, {"status": 200, "data": {"guid": "sent-guid"}}
        return 404, {"status": 404, "error": {"message": f"unknown path {path}"}}

    return respond


def _bb_query_responder(messages: list[dict[str, Any]]) -> Responder:
    """Answer a message query as the server does: after-filter, sort, then offset and page limit.

    A page longer than 1000 messages is refused.
    """

    def respond(
        method: str, path: str, query: dict[str, list[str]], body: bytes
    ) -> tuple[int, dict[str, Any]]:
        ask = json.loads(body)
        if ask["limit"] > 1000:
            return 400, {"status": 400, "error": {"message": "limit must be at most 1000"}}
        rows = [m for m in messages if m["dateCreated"] > ask.get("after", 0)]
        rows.sort(key=itemgetter("dateCreated"), reverse=ask["sort"] == "DESC")
        return 200, {"status": 200, "data": rows[ask.get("offset", 0) :][: ask["limit"]]}

    return respond


def _fixed_responder(status: int, payload: dict[str, Any]) -> Responder:
    """Answer every request with *status* and *payload*."""

    def respond(
        method: str, path: str, query: dict[str, list[str]], body: bytes
    ) -> tuple[int, dict[str, Any]]:
        return status, payload

    return respond


def _note_answer(answers: list[str], tool: Callable[[], str]) -> None:
    """Thread body: append what *tool* answered to *answers*."""
    answers.append(tool())


# The BlueBubbles tools, ``connect()`` and ``authenticate_bluebubbles`` answer
# with a platform error anywhere but on macOS, so the tests of what they do
# with a server's reply cannot run elsewhere without replacing ``sys.platform``.
_macos_only = pytest.mark.skipif(
    sys.platform != "darwin", reason="the BlueBubbles tools answer on macOS only"
)


class _EmulatorCase:
    """Every test gets a clean config dir and a fresh recording server (``self._server``)."""

    @pytest.fixture(autouse=True)
    def _isolated(self, isolated_kiss_home: Path):
        """Clean config plus a fresh recording server per test."""
        with recording_server(_Handler, _ResponderServer) as server:
            self._server, self._url = server, server.base_url
            yield


class TestBlueBubbles(_EmulatorCase):
    """BlueBubbles backend: cursor handling, chat filtering, send errors."""

    def _make_backend(self) -> BlueBubblesChannelBackend:
        backend = BlueBubblesChannelBackend()
        backend._server_url = self._url
        backend._password = "pw"
        return backend

    def test_poll_oldest_zero_returns_pending_message(self) -> None:
        """poll_messages(channel, '0') right after connect() must return the
        pending message the server serves (no after-NOW filter), via the
        documented POST /api/v1/message/query endpoint filtered by chatGuid.

        The regression was a zero cursor falling back to the time of
        ``connect()`` as an ``after`` filter, which hid the message
        pending at 1700000000123."""
        self._server.responder = _bb_responder([_BB_MSG_PENDING])
        backend = self._make_backend()
        messages, cursor = backend.poll_messages("iMessage;-;+15550001111", "0", limit=50)
        assert len(messages) == 1
        assert messages[0]["text"] == "hello agent"
        assert messages[0]["user"] == "+15550001111"
        assert messages[0]["chat_guid"] == "iMessage;-;+15550001111"
        assert cursor == "1700000000123"
        query_reqs = [r for r in self._server.requests if r["path"] == "/api/v1/message/query"]
        assert len(query_reqs) == 1
        req = query_reqs[0]
        assert req["method"] == "POST"
        assert req["query"].get("password") == ["pw"]
        req_body = json.loads(req["body"])
        assert req_body["chatGuid"] == "iMessage;-;+15550001111"
        assert "after" not in req_body

    def test_poll_with_real_cursor_sends_after(self) -> None:
        """A non-zero oldest cursor must be forwarded as the 'after' filter."""
        self._server.responder = _bb_responder([_BB_MSG_PENDING])
        backend = self._make_backend()
        backend.poll_messages("iMessage;-;+15550001111", "1600000000000", limit=10)
        req = [r for r in self._server.requests if r["path"] == "/api/v1/message/query"][0]
        req_body = json.loads(req["body"])
        assert req_body["after"] == 1600000000000

    def test_poll_after_cursor_serves_a_burst_page_by_page(self) -> None:
        """A burst longer than the page arrives whole, oldest first, over the next polls.

        The query after a cursor used to ask for the NEWEST page and commit
        its newest timestamp, so the oldest messages of the burst were never
        fetched.  Two of the 52 messages were created in the same
        millisecond (150) and the first full page ends between them: that
        pair is left whole to the second poll instead of being split by the
        cursor.
        """
        stamps = sorted([*range(101, 151), 150, 151])
        burst = [
            {**_BB_MSG_PENDING, "guid": f"g{i}", "dateCreated": ts} for i, ts in enumerate(stamps)
        ]
        self._server.responder = _bb_query_responder(burst)
        backend = self._make_backend()
        delivered: list[str] = []
        cursors = ["100"]
        for _ in range(3):
            page, cursor = backend.poll_messages("iMessage;-;+15550001111", cursors[-1], limit=50)
            delivered += [m["guid"] for m in page]
            cursors.append(cursor)
        assert delivered == [m["guid"] for m in burst]
        assert cursors == ["100", "149", "151", "151"]

    def test_poll_returns_whole_a_millisecond_group_longer_than_the_page(self) -> None:
        """Messages of one millisecond that fill the page are fetched whole, none is skipped.

        The cursor is a millisecond and the query asks for what is strictly
        after it: a full page of one millisecond used to move the cursor to
        that millisecond, and the rest of its messages was never served.
        So was the rest of a group longer than the longest page (1000).
        """
        for stamps, limit in (
            ([101, 101, 101], 2),
            ([101, 101], 1),
            ([101, 101, 101, 102], 2),
            ([101] * 1300, 10),
        ):
            burst = [
                {**_BB_MSG_PENDING, "guid": f"g{i}", "dateCreated": ts}
                for i, ts in enumerate(stamps)
            ]
            self._server.responder = _bb_query_responder(burst)
            backend = self._make_backend()
            delivered: list[str] = []
            cursor = "100"
            for _ in stamps[:4]:
                page, cursor = backend.poll_messages("iMessage;-;+15550001111", cursor, limit)
                delivered += [m["guid"] for m in page]
            assert delivered == [m["guid"] for m in burst], (len(stamps), limit)
            assert cursor == str(stamps[-1])

    def _endless_group(
        self, method: str, path: str, query: dict[str, list[str]], body: bytes
    ) -> tuple[int, dict[str, Any]]:
        """Serve a full page of one millisecond's messages at any offset; refuse the 30th query."""
        if len(self._server.requests) >= 30:
            return 400, {"status": 400, "error": {"message": "too many queries"}}
        ask = json.loads(body)
        first = ask.get("offset", 0)
        page = [
            {**_BB_MSG_PENDING, "guid": f"g{first + i}", "dateCreated": 101}
            for i in range(ask["limit"])
        ]
        return 200, {"status": 200, "data": page}

    def test_poll_gives_up_on_a_millisecond_group_without_end(self) -> None:
        """A server that serves a full page at any offset does not keep the poll reading.

        The walk over the offsets of one millisecond's messages ended only
        at a short page, so such a server kept the tick asking, each page
        added to what it held: it read until the 30th query was refused.
        Now the poll ends by itself, as a refused one does: nothing is
        returned and the cursor stays.
        """
        self._server.responder = self._endless_group
        backend = self._make_backend()
        assert backend.poll_messages("iMessage;-;+15550001111", "100", limit=50) == ([], "100")
        assert len(self._server.requests) < 30

    @_macos_only
    def test_refused_reads_are_errors_not_empty_results(self) -> None:
        """Only an HTTP 200 reply with a 200 envelope is a result, however empty."""
        backend = self._make_backend()
        for status, envelope in ((401, 401), (200, 500)):
            self._server.responder = _fixed_responder(status, {"status": envelope})
            reads = (backend.list_chats(), backend.get_chat("g"), backend.get_chat_messages("g"))
            assert [json.loads(raw)["ok"] for raw in reads] == [False, False, False], reads
        self._server.responder = _fixed_responder(200, {"status": 200, "data": []})
        assert json.loads(backend.list_chats()) == {"ok": True, "chats": []}
        assert json.loads(backend.get_chat_messages("g")) == {"ok": True, "messages": []}

    @_macos_only
    def test_rejected_sign_in_keeps_the_previous_one(self) -> None:
        """A sign-in the server refuses changes neither the agent's backend nor the config."""
        agent = BlueBubblesAgent()
        authenticate = auth_tools(agent)["authenticate_bluebubbles"]
        self._server.responder = _bb_responder([])
        assert json.loads(authenticate(self._url, "pw"))["ok"] is True
        self._server.responder = _fixed_responder(401, {"status": 401})
        assert json.loads(authenticate(self._url + "/other", "bad"))["ok"] is False
        assert (agent._backend._server_url, agent._backend._password) == (self._url, "pw")
        assert bb_config.load() == {"server_url": self._url, "password": "pw"}

    @_macos_only
    def test_clear_that_follows_a_sign_in_being_saved_is_not_undone(self) -> None:
        """A clear that arrives while a sign-in is being saved leaves the agent signed out.

        The sign-in is held where it releases the lock of ``config.json``,
        its file written, until the clear, on a thread of its own, is
        seen asking for the backend's lock that the sign-in has.  It
        used to give its backend the URL and password after the save,
        and the clear reset the backend before it took that lock: the
        sign-in configured the cleared agent again.
        """
        agent = BlueBubblesAgent()
        tools = auth_tools(agent)
        clear, wire_lock = tools["clear_bluebubbles_auth"], agent._backend._wire_lock
        self._server.responder = _bb_responder([])
        hold = HoldAt(unlock.__code__)
        answers: list[str] = []
        clearing = threading.Thread(target=_note_answer, args=(answers, clear), daemon=True)
        with traced_worker(hold) as pool:
            signing_in = pool.submit(tools["authenticate_bluebubbles"], self._url, "pw")
            assert hold.held.wait(10)
            with CallSeen(clear.__code__, type(wire_lock).__enter__, wire_lock) as asking:
                clearing.start()
                try:
                    assert asking.seen.wait(10), "the clear never asked for the sign-in's lock"
                    hold.release.set()
                    assert json.loads(signing_in.result(timeout=20))["ok"] is True
                finally:
                    # The clear waits for the lock the held sign-in has: let that go first.
                    hold.release.set()
                    assert ended_or_stopped(clearing, 20), "the clear outlived the sign-in"
        assert answers == ["BlueBubbles configuration cleared."]
        assert (agent._backend._server_url, agent._backend._password) == ("", "")
        assert not bb_config.path.exists()

    def test_poll_captures_is_from_me_and_is_from_bot(self) -> None:
        """isFromMe must be captured and is_from_bot must flag the bot's own
        messages so the bot does not reply to itself."""
        self._server.responder = _bb_responder([_BB_MSG_FROM_ME, _BB_MSG_PENDING])
        backend = self._make_backend()
        messages, _ = backend.poll_messages("iMessage;-;+15550001111", "0", limit=10)
        assert len(messages) == 2
        by_guid = {m["guid"]: m for m in messages}
        assert backend.is_from_bot(by_guid["m-guid-2"]) is True
        assert backend.is_from_bot(by_guid["m-guid-1"]) is False

    def test_send_message_raises_on_error(self) -> None:
        """send_message must raise RuntimeError on failure (runner retry contract)."""
        self._server.responder = _bb_responder([], send_status=401)
        backend = self._make_backend()
        with pytest.raises(RuntimeError):
            backend.send_message("iMessage;-;+15550001111", "hi")

    def test_send_message_ok_on_success(self) -> None:
        """send_message must not raise when the server reports status 200."""
        self._server.responder = _bb_responder([])
        backend = self._make_backend()
        backend.send_message("iMessage;-;+15550001111", "hi")
        req = [r for r in self._server.requests if r["path"] == "/api/v1/message/text"][0]
        assert json.loads(req["body"])["message"] == "hi"


_NC_API_PREFIX = "/ocs/v2.php/apps/spreed/api/v4"


def _nc_ocs(status: int, data: Any) -> dict[str, Any]:
    return {"ocs": {"meta": {"status": "ok", "statuscode": status}, "data": data}}


def _nc_responder(chat_messages: list[dict[str, Any]], post_statuscode: int = 201) -> Responder:
    def respond(
        method: str, path: str, query: dict[str, list[str]], body: bytes
    ) -> tuple[int, dict[str, Any]]:
        if path == f"{_NC_API_PREFIX}/room" and method == "GET":
            return 200, _nc_ocs(200, [{"token": "roomtok", "displayName": "Room"}])
        if path == f"{_NC_API_PREFIX}/room/roomtok/participants/active":
            return 200, _nc_ocs(200, {})
        if path == f"{_NC_API_PREFIX}/chat/roomtok" and method == "GET":
            return 200, _nc_ocs(200, chat_messages)
        if path == f"{_NC_API_PREFIX}/chat/roomtok" and method == "POST":
            if post_statuscode >= 400:
                return post_statuscode, _nc_ocs(post_statuscode, {})
            return 201, _nc_ocs(post_statuscode, {"id": 99})
        return 404, _nc_ocs(404, {})

    return respond


def _nc_backlog_responder(ids: list[int]) -> Responder:
    """Answer a chat read as Talk does: the newest page, or what follows ``lastKnownMessageId``."""

    def respond(
        method: str, path: str, query: dict[str, list[str]], body: bytes
    ) -> tuple[int, dict[str, Any]]:
        if path != f"{_NC_API_PREFIX}/chat/roomtok":
            return 200, _nc_ocs(200, [{"token": "roomtok"}])
        limit = int(query["limit"][0])
        if query["lookIntoFuture"] == ["1"]:
            known = int(query["lastKnownMessageId"][0])
            page = [i for i in ids if i > known][:limit]
            if not page:
                return 304, {}  # nothing newer: no envelope
        else:
            page = ids[::-1][:limit]
        return 200, _nc_ocs(200, [{"id": i, "actorId": "alice", "message": f"m{i}"} for i in page])

    return respond


_NC_MESSAGES = [
    {"id": 7, "actorId": "alice", "message": "newest", "timestamp": 1700000700},
    {"id": 5, "actorId": "bob", "message": "older", "timestamp": 1700000500},
]


class TestNextcloudTalk(_EmulatorCase):
    """Nextcloud Talk backend: URL normalization, poll cursor/ts, send/join."""

    def _save_config_with_trailing_slash(self) -> None:
        nc_mod._config.save({"url": self._url + "/", "username": "bot", "password": "pw"})

    def test_urls_single_slash_with_trailing_slash_config(self) -> None:
        """All load sites must rstrip('/') the configured URL: no '//' after host."""
        self._save_config_with_trailing_slash()
        self._server.responder = _nc_responder(_NC_MESSAGES)
        backend = NextcloudTalkChannelBackend()
        assert backend.connect() is True
        assert backend._url == self._url, "connect() must rstrip('/') the URL"
        backend.poll_messages("roomtok", "0", limit=10)
        made_backend = nc_mod._make_backend()
        assert made_backend._url == self._url, "_make_backend() must rstrip('/') the URL"
        made_backend.poll_messages("roomtok", "0", limit=10)
        agent = nc_mod.NextcloudTalkAgent()
        assert agent._backend._url == self._url, "__init__ must rstrip('/') the URL"
        assert self._server.requests, "no requests recorded"
        for req in self._server.requests:
            assert "//" not in req["path"], f"double slash in {req['raw_path']}"

    def test_authenticate_persists_normalized_url(self) -> None:
        """authenticate_nextcloud must persist the rstripped URL."""
        self._server.responder = _nc_responder(_NC_MESSAGES)
        agent = nc_mod.NextcloudTalkAgent()
        result = json.loads(
            auth_tools(agent)["authenticate_nextcloud"](self._url + "/", "bot", "pw")
        )
        assert result["ok"] is True
        saved = json.loads(nc_mod._config.path.read_text())
        assert saved["url"] == self._url

    def test_poll_returns_message_id_ts_and_max_cursor(self) -> None:
        """poll_messages must fetch latest (lookIntoFuture=0, no
        lastKnownMessageId), emit ts = Talk message id string, keep the unix
        epoch under 'timestamp', and return max id as the new cursor."""
        self._save_config_with_trailing_slash()
        self._server.responder = _nc_responder(_NC_MESSAGES)
        backend = NextcloudTalkChannelBackend()
        assert backend.connect() is True
        messages, cursor = backend.poll_messages("roomtok", "0", limit=10)
        assert cursor == "7"
        assert sorted(m["ts"] for m in messages) == ["5", "7"]
        newest = [m for m in messages if m["ts"] == "7"][0]
        assert newest["user"] == "alice"
        assert newest["timestamp"] == "1700000700"
        chat_reqs = [
            r
            for r in self._server.requests
            if r["path"] == f"{_NC_API_PREFIX}/chat/roomtok" and r["method"] == "GET"
        ]
        assert chat_reqs
        assert chat_reqs[-1]["query"].get("lookIntoFuture") == ["0"]
        assert "lastKnownMessageId" not in chat_reqs[-1]["query"]
        messages2, cursor2 = backend.poll_messages("roomtok", cursor, limit=10)
        assert messages2 == []
        assert cursor2 == "7"

    def test_send_message_posts_reply_to_as_int_message_id(self) -> None:
        """send_message with thread_ts must post replyTo as the int message id."""
        self._save_config_with_trailing_slash()
        self._server.responder = _nc_responder(_NC_MESSAGES)
        backend = NextcloudTalkChannelBackend()
        assert backend.connect() is True
        backend.send_message("roomtok", "reply text", thread_ts="7")
        post_reqs = [
            r
            for r in self._server.requests
            if r["path"] == f"{_NC_API_PREFIX}/chat/roomtok" and r["method"] == "POST"
        ]
        assert len(post_reqs) == 1
        body = json.loads(post_reqs[0]["body"])
        assert body["message"] == "reply text"
        assert body["replyTo"] == 7

    def test_send_message_raises_on_ocs_error(self) -> None:
        """send_message must raise RuntimeError on OCS failure."""
        self._save_config_with_trailing_slash()
        self._server.responder = _nc_responder(_NC_MESSAGES, post_statuscode=400)
        backend = NextcloudTalkChannelBackend()
        assert backend.connect() is True
        with pytest.raises(RuntimeError):
            backend.send_message("roomtok", "reply text")

    def test_join_channel_uses_self_join_endpoint(self) -> None:
        """join_channel must POST to /room/{token}/participants/active."""
        self._save_config_with_trailing_slash()
        self._server.responder = _nc_responder(_NC_MESSAGES)
        backend = NextcloudTalkChannelBackend()
        assert backend.connect() is True
        backend.join_channel("roomtok")
        join_reqs = [r for r in self._server.requests if "/participants" in r["path"]]
        assert len(join_reqs) == 1
        assert join_reqs[0]["path"].endswith("/room/roomtok/participants/active")
        assert join_reqs[0]["method"] == "POST"

    def test_poll_delivers_a_backlog_longer_than_a_page_once(self) -> None:
        """Every message after the cursor is delivered once, oldest first, over several ticks."""
        self._save_config_with_trailing_slash()
        ids = list(range(3, 400, 3))  # sparse ids, 123 of them after the cursor
        self._server.responder = _nc_backlog_responder(ids)
        backend = NextcloudTalkChannelBackend()
        assert backend.connect() is True
        seen: list[int] = []
        cursor = "30"
        for _ in range(3):
            messages, cursor = backend.poll_messages("roomtok", cursor, limit=50)
            seen += [int(m["ts"]) for m in messages]
        assert seen == [i for i in ids if i > 30]
        # Nothing newer: Talk answers 304 without a body, and the cursor stays.
        assert backend.poll_messages("roomtok", cursor, limit=50) == ([], "399")

    def test_tools_report_refused_operations(self) -> None:
        """A refusal inside an OCS envelope, under HTTP 403 or HTTP 200, is no success."""
        self._save_config_with_trailing_slash()
        agent = nc_mod.NextcloudTalkAgent()
        backend = agent._backend
        check = auth_tools(agent)["check_nextcloud_auth"]
        calls: tuple[tuple[Callable[..., str], tuple[Any, ...]], ...] = (
            (backend.post_message, ("roomtok", "hi")),
            (backend.create_room, (3, "", "Ops")),
            (backend.list_rooms, ()),
            (backend.get_room, ("roomtok",)),
            (backend.list_participants, ("roomtok",)),
            (backend.list_messages, ("roomtok",)),
            (backend.set_room_name, ("roomtok", "New")),
            (backend.delete_message, ("roomtok", 7)),
        )
        for http_status, data in ((403, {}), (200, [])):
            self._server.responder = _fixed_responder(http_status, _nc_ocs(403, data))
            refusal = f"HTTP {http_status}, OCS statuscode 403"
            for tool, args in calls:
                assert json.loads(tool(*args)) == {"ok": False, "error": refusal}
            failed = {"ok": False, "error": f"Authentication failed: {refusal}"}
            assert json.loads(check()) == failed
        # 304 says "nothing to read" to a chat read; any other request it answers is refused.
        self._server.responder = _fixed_responder(304, {})
        refused = {"ok": False, "error": "HTTP 304, OCS statuscode None"}
        for tool, args in calls:
            nothing_read = {"ok": True, "messages": []}
            assert json.loads(tool(*args)) == (
                nothing_read if tool == backend.list_messages else refused
            )
        assert json.loads(check())["error"] == f"Authentication failed: {refused['error']}"
        # Accepted operations keep their results; the check counts the rooms of its one read.
        self._server.responder = _nc_responder(_NC_MESSAGES)
        assert json.loads(backend.post_message("roomtok", "hi")) == {"ok": True, "id": 99}
        assert [r["token"] for r in json.loads(backend.list_rooms())["rooms"]] == ["roomtok"]
        self._server.requests.clear()
        assert json.loads(check()) == {"ok": True, "room_count": 1}
        assert len(self._server.requests) == 1

    def test_long_room_list_stays_valid_json(self) -> None:
        """A room list longer than the result cap is shortened, not cut inside a token."""
        self._save_config_with_trailing_slash()
        rooms = [{"token": f"tok{i}", "displayName": "Room " * 20 + str(i)} for i in range(100)]
        self._server.responder = _fixed_responder(200, _nc_ocs(200, rooms))
        agent = nc_mod.NextcloudTalkAgent()
        text = agent._backend.list_rooms()
        assert len(text) <= 8000
        listed = json.loads(text)
        assert listed["ok"] is True and listed["truncated"] is True
        counted = json.loads(auth_tools(agent)["check_nextcloud_auth"]())
        assert counted == {"ok": True, "room_count": 100}


class TestSynologyChat(_EmulatorCase):
    """Synology Chat backend: webhook form parsing, send body, poll drain."""

    @pytest.fixture(autouse=True)
    def _disconnected(self):
        """Stop the webhook server of the backend a test built, if any."""
        self._backend: SynologyChatChannelBackend | None = None
        try:
            yield
        finally:
            if self._backend is not None:
                self._backend.disconnect()

    def _post_webhook(self, fields: dict[str, str]) -> None:
        assert self._backend is not None and self._backend._webhook_server is not None
        port = self._backend._webhook_server.server_address[1]
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/",
            data=urlencode(fields).encode("utf-8"),
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            assert resp.status == 200

    def test_webhook_parses_synology_form_fields(self) -> None:
        """Synology outgoing webhooks POST form fields directly (not a
        Slack-style payload= JSON blob); the handler must parse them and
        verify the configured token.

        Drives the PUBLIC configured ``connect()`` end to end — config
        loading, attribute wiring, and the webhook server start.  The
        config's ``webhook_port`` of ``0`` makes the OS assign a free
        port (the fixed 18083 would race with parallel pytest
        processes); the bound port is reported in the connection info.
        """
        syno_mod._config.save(
            {"webhook_url": self._url + "/webhook", "token": "sekret", "webhook_port": "0"}
        )
        self._backend = SynologyChatChannelBackend()
        assert self._backend.connect() is True
        assert self._backend._webhook_server is not None
        bound = self._backend._webhook_server.server_address[1]
        assert bound != 0
        assert self._backend._connection_info == (
            f"Synology Chat configured (webhook port {bound})"
        )
        assert self._backend._webhook_url == self._url + "/webhook"
        assert self._backend._token == "sekret"
        self._post_webhook(
            {
                "token": "sekret",
                "user_id": "42",
                "username": "alice",
                "post_id": "100001",
                "timestamp": "1700000000",
                "text": "hello bot",
            }
        )
        self._post_webhook({"token": "wrong", "user_id": "13", "text": "spoofed"})
        messages, _ = self._backend.poll_messages("", "0", limit=10)
        assert len(messages) == 1
        assert messages[0]["user"] == "42"
        assert messages[0]["text"] == "hello bot"
        assert messages[0]["ts"] == "1700000000"

    def test_send_message_posts_payload_in_body_without_channel_id(self) -> None:
        """send_message must send payload= in the POST body (not URL params)
        and must not include the unsupported channel_id key."""
        self._server.responder = lambda method, path, query, body: (200, {"success": True})
        backend = SynologyChatChannelBackend()
        backend._webhook_url = self._url + "/webhook"
        long_text = "x" * 5000
        backend.send_message("channel-7", long_text)
        req = self._server.requests[0]
        assert req["query"] == {}, "payload must not be sent as URL params"
        form = parse_qs(req["body"])
        payload = json.loads(form["payload"][0])
        assert payload["text"] == long_text
        assert "channel_id" not in payload

    def test_send_message_raises_on_failure(self) -> None:
        """A send Synology refuses raises, and the send tools answer ``ok: false``.

        A removed or mistyped webhook is answered HTTP 200 with
        ``success: false``: the tools used to report it as delivered.
        """
        backend = SynologyChatChannelBackend()
        backend._webhook_url = self._url + "/webhook"
        for status, payload in ((200, {"success": False, "error": {"code": 404}}), (500, {})):
            self._server.responder = _fixed_responder(status, payload)
            with pytest.raises(RuntimeError, match="Synology Chat send failed"):
                backend.send_message("", "hi")
            for answer in (backend.post_message("hi"), backend.send_file_message("hi", "u")):
                assert json.loads(answer)["ok"] is False
                assert json.loads(answer)["error"].startswith("Synology Chat send failed")
        self._server.responder = _fixed_responder(200, {"success": True})
        assert json.loads(backend.post_message("hi", user_ids="u1")) == {"ok": True}
        assert json.loads(backend.send_file_message("hi", "u")) == {"ok": True}

    def _listening(self) -> None:
        """Configure a webhook on a free port and start the backend's server."""
        syno_mod._config.save({"webhook_url": self._url + "/webhook", "webhook_port": "0"})
        self._backend = SynologyChatChannelBackend()
        assert self._backend.connect() is True

    def test_sign_in_again_keeps_the_webhook_port(self) -> None:
        """A new webhook URL keeps the receiver's ``webhook_port``, which no sign-in names."""
        syno_mod._config.save({"webhook_url": self._url + "/old", "webhook_port": "18379"})
        authenticate = auth_tools(syno_mod.SynologyChatAgent())["authenticate_synology"]
        assert json.loads(authenticate(self._url + "/new"))["ok"] is True
        assert syno_mod._config.load() == {
            "webhook_url": self._url + "/new",
            "token": "",
            "webhook_port": "18379",
        }

    def test_a_trickling_webhook_call_is_dropped(self) -> None:
        """A sender that trickles its request is dropped at the request deadline.

        Every pause is shorter than the deadline, so a per-read timeout
        never fires; the whole request takes longer than the deadline.
        """
        self._listening()
        assert self._backend is not None and self._backend._webhook_server is not None
        handler: Any = self._backend._webhook_server.RequestHandlerClass
        handler.timeout = 0.2  # this server's own class: it is made per connect
        port = self._backend._webhook_server.server_address[1]
        body = b"text=slow&channel_id=c"
        head = f"POST / HTTP/1.1\r\nContent-Length: {len(body)}\r\n\r\n".encode()
        pieces = [head, *(body[i : i + 4] for i in range(0, len(body), 4))]
        assert send_pieces(port, pieces, gap=0.1) == b""
        assert self._backend.poll_messages("", "0") == ([], "0")

    def test_delivery_beside_a_listening_gateway(self) -> None:
        """A webhook route delivers through Synology while a gateway holds the receiver's port."""
        self._listening()
        assert self._backend is not None and self._backend._webhook_server is not None
        port = str(self._backend._webhook_server.server_address[1])
        syno_mod._config.save({"webhook_url": self._url + "/webhook", "webhook_port": port})
        self._server.responder = _fixed_responder(200, {"success": True})
        assert WebhookChannelBackend()._deliver(syno_mod.__name__, "", "hello") is True
        payload = json.loads(parse_qs(self._server.requests[-1]["body"])["payload"][0])
        assert payload == {"text": "hello"}
        syno_mod._config.clear()
        assert WebhookChannelBackend()._deliver(syno_mod.__name__, "", "lost") is False

    def test_messages_wait_in_the_inbox_for_a_later_tick(self) -> None:
        """What a tick's poll does not take is delivered by the next tick's backend.

        Three messages arrive and the first tick's poll takes two.  A
        fourth is acknowledged after that poll, while the tick still
        handles its batch.  The backend of the next tick (a new process)
        gets both, also after the ticks of another channel's gateway,
        which take that channel's message and leave these.
        """
        self._listening()
        assert self._backend is not None
        self._post_webhook({"channel_id": "chanB", "text": "elsewhere"})
        for i in range(3):
            self._post_webhook({"channel_id": "chanA", "text": f"m{i}"})
        messages, _ = self._backend.poll_messages("chanA", "0", limit=2)
        assert [m["text"] for m in messages] == ["m0", "m1"]
        self._post_webhook({"channel_id": "chanA", "text": "late"})
        self._backend.disconnect()
        for expected in (["elsewhere"], []):
            messages, _ = SynologyChatChannelBackend().poll_messages("chanB", "0", limit=1)
            assert [m["text"] for m in messages] == expected
        messages, _ = SynologyChatChannelBackend().poll_messages("chanA", "0", limit=10)
        assert [m["text"] for m in messages] == ["m2", "late"]

    def test_a_stopped_tick_is_given_its_batch_again(self) -> None:
        """The batch a tick did not settle is returned first by the next tick's poll.

        The runner parks what a poll returned in the gateway's state and
        takes each message out once it is settled
        (``ChannelRunner._run_tick``): the saved state of a tick that
        was stopped during the first of two messages holds both.  The
        tick here ended right after that save, with the batch still in
        the inbox too: the state names it, and the next poll takes it
        out there first.
        """
        self._listening()
        assert self._backend is not None
        for text in ("one", "two", "three"):
            self._post_webhook({"channel_id": "chanA", "text": text})
        state: dict[str, Any] = {}
        self._backend.bind_channel_state(state)
        batch, _ = self._backend.poll_messages("chanA", "0", limit=2)
        state["pending_envelopes"] = [*batch, *state["pending_envelopes"]]
        saved = json.dumps(state)  # the runner's save
        self._backend.disconnect()
        polled = []
        for state in (json.loads(saved), {}):  # the stopped tick's state, then a settled one
            restarted = SynologyChatChannelBackend()
            restarted.bind_channel_state(state)
            polled.append([m["text"] for m in restarted.poll_messages("chanA", "0", limit=2)[0]])
        assert polled == [["one", "two"], ["three"]]

    def test_a_message_that_cannot_be_kept_is_not_acknowledged(self) -> None:
        """A webhook call is answered 503 unless its message is in the inbox file."""
        self._listening()
        inbox = syno_mod._config.account_path(INBOX_FILE)
        inbox.write_text(json.dumps([{"text": "kept"}] * syno_mod._MAX_INBOX_MESSAGES))
        with pytest.raises(urllib.error.HTTPError, match="503"):  # the inbox is full
            self._post_webhook({"text": "one too many"})
        inbox.unlink()
        inbox.mkdir()
        with pytest.raises(urllib.error.HTTPError, match="503"):  # the file cannot be written
            self._post_webhook({"text": "nowhere to go"})
        inbox.rmdir()
        inbox.write_text("[{damaged")
        with pytest.raises(urllib.error.HTTPError, match="503"):  # the file cannot be read
            self._post_webhook({"text": "would replace what it holds"})
        assert inbox.read_text() == "[{damaged"
        inbox.unlink()
        self._post_webhook({"text": "kept until the sign-in is cleared"})
        auth_tools(syno_mod.SynologyChatAgent())["clear_synology_auth"]()
        with pytest.raises(urllib.error.HTTPError, match="503"):  # nobody is signed in
            self._post_webhook({"text": "for nobody"})
        assert SynologyChatChannelBackend().poll_messages("", "0") == ([], "0")


def test_synology_webhook_port_from_config() -> None:
    """``webhook_port`` is honoured (0 included); absent, non-numeric or
    out-of-range values fall back to the default so a bad config still
    starts the server."""
    default = syno_mod._DEFAULT_WEBHOOK_PORT
    assert syno_mod._webhook_port({}) == default
    assert syno_mod._webhook_port({"webhook_port": ""}) == default
    assert syno_mod._webhook_port({"webhook_port": "0"}) == 0
    assert syno_mod._webhook_port({"webhook_port": "18090"}) == 18090
    for bad in ("abc", "-1", "65536"):
        assert syno_mod._webhook_port({"webhook_port": bad}) == default
