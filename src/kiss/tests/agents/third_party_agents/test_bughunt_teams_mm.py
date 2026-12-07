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

import pytest

from kiss.agents.third_party_agents.mattermost.mattermost_sea import MattermostChannelBackend
from kiss.agents.third_party_agents.mattermost.mattermost_sea import _config as _mm_config
from kiss.agents.third_party_agents.msteams.msteams_sea import MSTeamsChannelBackend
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


def test_msteams_poll_applies_filter_for_real_cursor(graph_server) -> None:
    """A genuine datetime cursor still produces a $filter query."""
    backend = _make_backend(graph_server)
    backend.poll_messages("team1:chan1", "2024-01-01T00:00:00Z", limit=5)
    assert "2024-01-01" in graph_server.requests[0]["query"]["$filter"][0]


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
