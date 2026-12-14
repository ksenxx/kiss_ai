# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration tests reproducing bugs in the msteams/mattermost backends.

Uses a real in-process HTTP server that returns Microsoft-Graph-shaped JSON and
records every request path, so the tests verify actual wire behavior with no
mocks or test doubles.
"""

from __future__ import annotations

import json
from urllib.parse import parse_qs, urlsplit

import pytest

from kiss.agents.third_party_agents.mattermost.mattermost_sea import MattermostChannelBackend
from kiss.agents.third_party_agents.mattermost.mattermost_sea import _config as _mm_config
from kiss.agents.third_party_agents.msteams.msteams_sea import _POLL_PAGES, MSTeamsChannelBackend
from kiss.tests.agents.third_party_agents.recording_http import (
    RecordingHandler,
    RecordingServer,
    recording_server,
    serve_recording,
)

_GRAPH_MESSAGE = {
    "id": "MSG1",
    "lastModifiedDateTime": "2024-05-01T00:00:00Z",
    "createdDateTime": "2024-05-01T00:00:00Z",
    "from": {"user": {"id": "U1", "displayName": "Alice"}},
    "body": {"content": "hello", "contentType": "html"},
}


# Shape from Microsoft's channel-list-messages example (GitHub issue #74).
_GRAPH_SYSTEM_EVENT = {
    "id": "MSG2",
    "lastModifiedDateTime": "2024-05-01T00:01:00Z",
    "createdDateTime": "2024-05-01T00:01:00Z",
    "messageType": "systemEventMessage",
    "from": None,
    "body": {"content": "<systemEventMessage/>", "contentType": "html"},
}


class _GraphHandler(RecordingHandler):
    """Records request paths and returns Graph-shaped JSON responses."""

    def do_GET(self) -> None:  # noqa: N802 (BaseHTTPRequestHandler API)
        """Serve a recorded GET with a Graph list payload."""
        self.record_request(None)
        self._json(200, {"value": [dict(_GRAPH_MESSAGE)]})

    def do_POST(self) -> None:  # noqa: N802 (BaseHTTPRequestHandler API)
        """Serve a recorded POST with a Graph create payload."""
        self.record_request(self._read_raw().decode())
        self._json(200, {"id": "NEW1"})


class _GraphSystemEventHandler(RecordingHandler):
    """Returns a user message followed by a sender-less system event."""

    def do_GET(self) -> None:  # noqa: N802 (BaseHTTPRequestHandler API)
        """Serve a recorded GET with a user message and a system event."""
        self.record_request(None)
        self._json(200, {"value": [dict(_GRAPH_MESSAGE), dict(_GRAPH_SYSTEM_EVENT)]})


@pytest.fixture()
def graph_server():
    """Start a recording HTTP server that mimics Microsoft Graph."""
    yield from serve_recording(_GraphHandler)


def _make_backend(server: RecordingServer) -> MSTeamsChannelBackend:
    """Create an MS Teams backend pointed at the local Graph server."""
    backend = MSTeamsChannelBackend(graph_base=server.base_url)
    backend._access_token = "test-token"
    return backend


def test_msteams_poll_uses_channels_url_and_message_ids(graph_server) -> None:
    """poll_messages must hit /channels/ and emit message ids as ts/thread_ts."""
    backend = _make_backend(graph_server)
    msgs, cursor = backend.poll_messages("team1:chan1", "0", limit=5)
    req = graph_server.requests[0]
    assert "/teams/team1/channels/chan1/messages" in req["path"]
    assert "third_party_agents" not in req["path"]
    assert "$filter" not in req["query"]
    assert len(msgs) == 1
    assert msgs[0]["ts"] == "MSG1"
    assert msgs[0]["thread_ts"] == "MSG1"
    assert msgs[0]["user"] == "U1"
    assert cursor == "2024-05-01T00:00:00Z"


def test_msteams_system_event_does_not_drop_batch() -> None:
    """A ``"from": null`` system event must not discard the user messages.

    Reproduces GitHub issue #74: the poll returned no messages and kept
    its cursor, so every later poll failed the same way.
    """
    with recording_server(_GraphSystemEventHandler) as server:
        backend = _make_backend(server)
        msgs, cursor = backend.poll_messages("team1:chan1", "0", limit=5)
        assert [(m["id"], m["user"], m["text"]) for m in msgs] == [("MSG1", "U1", "hello")]
        assert cursor == "2024-05-01T00:01:00Z"
        listed = json.loads(backend.list_channel_messages("team1", "chan1"))
        assert listed["ok"] is True
        assert [m["from"] for m in listed["messages"]] == ["Alice", ""]


def _post(msg_id: str, created: str, modified: str = "", **fields: object) -> dict[str, object]:
    """Return a channel post created (and last modified) at ``2024-05-01T<time>Z``."""
    return {
        "id": msg_id,
        "createdDateTime": f"2024-05-01T{created}Z",
        "lastModifiedDateTime": f"2024-05-01T{modified or created}Z",
        "from": {"user": {"id": "U1", "displayName": "Alice"}},
        "body": {"content": msg_id, "contentType": "html"},
        **fields,
    }


class _GraphChannelHandler(RecordingHandler):
    """Lists a channel as Graph does: by latest activity, a page at a time, with no filter."""

    def do_GET(self) -> None:  # noqa: N802 (BaseHTTPRequestHandler API)
        """Serve page ``?page=<n>`` of ``server.pages`` with a link to the next one.

        The last page links nothing, or the first page again when the
        server is ``cyclic``.  An ``endless`` server has no last page:
        past its pages it serves the last of them again, under a new link.
        """
        server = self.server
        assert isinstance(server, _GraphChannelServer)
        self.record_request(None)
        if server.refuse:
            self._json(400, {"error": {"code": "BadRequest", "message": "unsupported query"}})
            return
        number = int(parse_qs(urlsplit(self.path).query).get("page", ["0"])[0])
        page: dict[str, object] = {"value": server.pages[min(number, len(server.pages) - 1)]}
        if number + 1 < len(server.pages) or server.cyclic or server.endless:
            following = number + 1 if server.endless else (number + 1) % len(server.pages)
            page["@odata.nextLink"] = (
                f"{server.base_url}/teams/team1/channels/chan1/messages?page={following}"
            )
        self._json(200, page)


class _GraphChannelServer(RecordingServer):
    """Recording server holding the pages of one channel."""

    def __init__(self, address: tuple[str, int], handler: type) -> None:
        super().__init__(address, handler)
        self.refuse = False
        self.cyclic = False
        self.endless = False
        self.pages: list[list[dict[str, object]]] = [
            [
                # An old post edited since comes first and is not new.
                _post("EDITED", "01:00:00", modified="05:00:00"),
                _post("P4", "04:00:00"),
                _post("B", "03:00:00"),
                _post("SYS", "03:30:00", messageType="systemEventMessage") | {"from": None},
            ],
            [_post("A", "03:00:00"), _post("P2", "02:00:00"), _post("P1", "01:30:00")],
        ]


def test_msteams_poll_reads_a_channel_as_graph_lists_it() -> None:
    """Polls deliver each post created after the cursor once, oldest first, over the pages.

    The poll asked Graph to filter and order by modification time, which
    a channel does not support: served the ordinary listing it returned
    every row of the first page again on every tick and moved the cursor
    back to the time of the page's last row.
    """
    with recording_server(_GraphChannelHandler, _GraphChannelServer) as server:
        backend = _make_backend(server)
        cursor = "2024-05-01T02:00:00Z"
        delivered: list[list[str]] = []
        cursors: list[str] = []
        for _ in range(4):
            msgs, cursor = backend.poll_messages("team1:chan1", cursor, limit=1)
            delivered.append([m["id"] for m in msgs])
            cursors.append(cursor[11:19])
        # A and B were created at the same instant: one batch, or the
        # cursor would pass the second.  The system event is consumed.
        assert delivered == [["A", "B"], [], ["P4"], []]
        assert cursors == ["03:00:00", "03:30:00", "04:00:00", "04:00:00"]
        queries = [request["query"] for request in server.requests]
        assert not any("$filter" in query or "$orderby" in query for query in queries)
        assert queries[0]["$expand"] == ["replies"]
        # The last two polls stop at the first page: its last thread is no newer than the cursor.
        assert [query.get("page") for query in queries] == [None, ["1"], None, ["1"], None, None]

        # A refused request is an error, not an empty channel.
        server.refuse = True
        with pytest.raises(RuntimeError, match="MS Teams GET"):
            backend.poll_messages("team1:chan1", cursor, limit=1)


def test_msteams_poll_reads_a_long_backlog_to_its_cursor() -> None:
    """A poll reads every page down to its cursor, and fails when it cannot reach it.

    The poll stopped after twenty pages, returned the oldest posts of
    those and moved the cursor to them: the posts of the pages it had
    not read were older than the new cursor and never delivered.
    """
    with recording_server(_GraphChannelHandler, _GraphChannelServer) as server:
        backend = _make_backend(server)
        # One post a page, the newest first: 22 pages.  The posts of pages 19 and 20
        # were created at the same instant, and page 21 holds the oldest.
        times = [f"02:00:{second:02d}" for second in range(22, 2, -1)] + ["02:00:03", "02:00:01"]
        server.pages = [[_post(f"N{number}", time)] for number, time in enumerate(times)]
        msgs, cursor = backend.poll_messages("team1:chan1", "2024-05-01T02:00:00Z", limit=2)
        assert [m["id"] for m in msgs] == ["N21", "N19", "N20"]
        assert cursor == "2024-05-01T02:00:03Z"
        assert len(server.requests) == 22

        # A link followed already ends the poll without a new cursor (the last page
        # links the first, which links the second again), and so does a link to
        # another host, which is not followed.
        server.cyclic = True
        with pytest.raises(RuntimeError, match="cannot read the next page"):
            backend.poll_messages("team1:chan1", "2024-05-01T02:00:00Z", limit=2)
        assert len(server.requests) == 45
        elsewhere = MSTeamsChannelBackend(graph_base=f"http://localhost:{server.server_address[1]}")
        elsewhere._access_token = "test-token"
        with pytest.raises(RuntimeError, match="cannot read the next page http://127.0.0.1"):
            elsewhere.poll_messages("team1:chan1", "2024-05-01T02:00:00Z", limit=2)
        assert len(server.requests) == 46

        # A listing without an end, every page of it under a link not seen before, ends
        # the poll as well: it held the gateway's tick for good.
        server.cyclic, server.endless = False, True
        with pytest.raises(RuntimeError, match="cannot read the next page"):
            backend.poll_messages("team1:chan1", "2024-05-01T02:00:00Z", limit=2)
        assert len(server.requests) == 46 + _POLL_PAGES + 1


class _GraphRefusingHandler(RecordingHandler):
    """Refuses every POST with 429, as Graph does when it throttles."""

    def do_POST(self) -> None:  # noqa: N802 (BaseHTTPRequestHandler API)
        """Record the POST and answer 429."""
        self.record_request(self._read_raw().decode())
        self._json(429, {"error": {"code": "TooManyRequests", "message": "slow down"}})


def test_msteams_send_message_reports_a_refused_post() -> None:
    """A post Graph refuses, or that has no destination, is a delivery error.

    ``send_message`` dropped Graph's answer and returned normally, so the
    gateway counted a throttled reply as delivered and forgot it.
    """
    with recording_server(_GraphRefusingHandler) as server:
        backend = _make_backend(server)
        with pytest.raises(RuntimeError, match="slow down"):
            backend.send_message("team1:chan1", "hi")
        with pytest.raises(RuntimeError, match="/messages/MSG1/replies"):
            backend.send_message("team1:chan1", "hi", thread_ts="MSG1")
        assert len(server.requests) == 2
        for destination in ("", "team1", "team1:", ":chan1"):
            with pytest.raises(ValueError, match="<team id>:<channel id>"):
                backend.send_message(destination, "hi")
        assert len(server.requests) == 2  # nothing was posted for them


class _GraphLongListHandler(RecordingHandler):
    """Lists sixty messages whose bodies need escaping: more than a tool result holds."""

    def do_GET(self) -> None:  # noqa: N802 (BaseHTTPRequestHandler API)
        """Serve the long list."""
        self.record_request(None)
        body = {"content": '"quoted" \\ text ' * 20, "contentType": "html"}
        self._json(200, {"value": [_post(f"M{n}", "01:00:00", body=body) for n in range(60)]})


def test_msteams_long_listing_stays_valid_json() -> None:
    """A listing larger than a tool result is shortened to whole messages, not cut mid-token."""
    with recording_server(_GraphLongListHandler) as server:
        text = _make_backend(server).list_channel_messages("team1", "chan1", top=60)
    listed = json.loads(text)
    assert len(text) <= 8000 and listed["ok"] is True and listed["truncated"] is True
    assert 0 < len(listed["messages"]) < 60


def test_msteams_send_message_reply_targets_message_id(graph_server) -> None:
    """Threaded replies must POST to /channels/<chan>/messages/<msg-id>/replies."""
    backend = _make_backend(graph_server)
    backend.send_message("team1:chan1", "hi there", thread_ts="MSG1")
    req = graph_server.requests[0]
    assert "/teams/team1/channels/chan1/messages/MSG1/replies" in req["path"]
    assert "third_party_agents" not in req["path"]
    # The message id, not its timestamp, is the reply target.
    assert "2024-05-01" not in req["path"] + str(req["query"])


def test_msteams_send_message_without_thread(graph_server) -> None:
    """Non-threaded sends must POST to /channels/<chan>/messages."""
    backend = _make_backend(graph_server)
    backend.send_message("team1:chan1", "hi there")
    path = graph_server.paths()[0]
    assert path.endswith("/teams/team1/channels/chan1/messages")


def test_msteams_tool_urls_use_channels(graph_server) -> None:
    """All channel tool methods must use the Graph 'channels' resource."""
    backend = _make_backend(graph_server)
    assert json.loads(backend.list_channels("team1"))["ok"]
    assert json.loads(backend.list_channel_messages("team1", "chan1"))["ok"]
    assert json.loads(backend.post_channel_message("team1", "chan1", "x"))["ok"]
    assert json.loads(backend.reply_to_message("team1", "chan1", "MSG1", "y"))["ok"]
    paths = graph_server.paths()
    assert any(p.endswith("/teams/team1/channels") for p in paths)
    assert any("/teams/team1/channels/chan1/messages" in p for p in paths)
    assert any("/teams/team1/channels/chan1/messages/MSG1/replies" in p for p in paths)
    assert all("third_party_agents" not in p for p in paths)


@pytest.mark.usefixtures("isolated_kiss_home")
def test_mattermost_connect_returns_false_on_malformed_port() -> None:
    """Regression: a malformed persisted port must not raise out of connect().

    The scheme/port/base-URL/token derivation in ``connect()`` used to run
    before the ``try`` block, so a config.json with ``port='not-a-number'``
    raised ``ValueError`` instead of returning ``False``.  ``connect()``
    must swallow the error and record a helpful ``_connection_info``.
    """
    _mm_config.save({"url": "127.0.0.1", "token": "tok", "port": "not-a-number", "scheme": "http"})
    backend = MattermostChannelBackend()
    assert backend.connect() is False
    assert "Mattermost connection failed" in backend._connection_info
    assert backend._driver is None
