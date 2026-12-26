# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of the MS Teams recent reader and the Meetings chat.

The real ``MSTeamsChannelBackend`` reads a loopback stand-in for
Microsoft Graph that answers each path with a canned body, paged as
Graph pages a collection, and records every request.  The Muse tests
run the agent's own backend through a real Muse-auth daemon whose
policy allows reads and asks for writes.

There is no sender-name cache to test: the reader looks no name up,
Graph writes the display name into every message.  The gateway poller
keeps its cursor in the gateway's state, not in this backend, so the
state the read must leave alone is the channel's files on disk.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import UTC, datetime
from operator import itemgetter
from pathlib import Path
from typing import Any, cast
from urllib.parse import urlencode

import pytest

from kiss.agents.third_party_agents.msteams.msteams_sea import (
    MSTeamsAgent,
    MSTeamsChannelBackend,
    _config,
)
from kiss.agents.third_party_agents.muse_auth._common import muse_auth_dir
from kiss.agents.third_party_agents.muse_auth.client import grant, store_credentials
from kiss.tests.agents.third_party_agents.muse_test_utils import loopback_policy
from kiss.tests.agents.third_party_agents.recording_http import (
    RecordingHandler,
    RecordingServer,
    serve_recording,
)

MUSE_POLICY = loopback_policy("msteams")
SINCE = 1796700000.0  # 2026-12-08T03:20:00Z
ME = {"user": {"id": "u-me", "displayName": "Koushik Sen"}, "application": None}
ANN = {"user": {"id": "u-ann", "displayName": "Ann Lee"}, "application": None}
BOT = {"user": None, "application": {"id": "app-1", "displayName": "GitHub"}}
MENTION = '<p>Hi <at id="0">Koushik</at>, ship&nbsp;it &amp; tag</p>'


class _GraphServer(RecordingServer):
    """Recording server whose ``routes`` map a path to the ``(status, JSON body)`` it answers."""

    def __init__(self, address: tuple[str, int], handler: type) -> None:
        super().__init__(address, handler)
        self.routes: dict[str, tuple[int, Any]] = {}


def _page(body: dict[str, Any], request: dict[str, Any], base_url: str) -> dict[str, Any]:
    """Return the page of the collection *body* that *request* asks for, as Graph answers it.

    The rows are those a ``$filter`` on their last change keeps, sorted by the ``$orderby``
    property when it is a time of theirs, without their ``replies`` unless ``$expand`` asks
    for them, and cut to ``$top`` from the offset in ``$skiptoken``.  ``@odata.nextLink``
    repeats the request for the rows that follow.
    """
    query = {key: values[0] for key, values in request["query"].items()}
    rows = body["value"]
    if "$filter" in query:
        after = query["$filter"].removeprefix("lastModifiedDateTime gt ")
        rows = [row for row in rows if row["lastModifiedDateTime"] > after]
    order = query.get("$orderby", "").removesuffix(" desc")
    if order in ("createdDateTime", "lastModifiedDateTime"):
        rows = sorted(rows, key=itemgetter(order), reverse=True)
    if query.get("$expand") != "replies":
        rows = [
            {key: value for key, value in row.items() if not key.startswith("replies")}
            for row in rows
        ]
    start = int(query.get("$skiptoken", 0))
    end = start + int(query["$top"])
    page = {**body, "value": rows[start:end]}
    if end < len(rows):
        rest = urlencode({**query, "$skiptoken": end})
        page["@odata.nextLink"] = f"{base_url}{request['path']}?{rest}"
    return page


class _GraphHandler(RecordingHandler):
    """Record every request, whatever its method; answer from the server's ``routes``, else 404.

    A collection asked for with ``$top`` is answered a page at a time (:func:`_page`).
    """

    def do_GET(self) -> None:  # noqa: N802
        request = self.record_request(self._read_body())
        server = cast(_GraphServer, self.server)
        missing = {"error": {"code": "NotFound", "message": request["path"]}}
        status, body = server.routes.get(request["path"], (404, missing))
        if status == 200 and "$top" in request["query"]:
            body = _page(body, request, server.base_url)
        self._json(status, body)

    do_POST = do_PUT = do_PATCH = do_DELETE = do_GET  # noqa: N815


@pytest.fixture()
def graph() -> Iterator[_GraphServer]:
    """Run the Graph stand-in on a loopback port."""
    yield from serve_recording(_GraphHandler, _GraphServer)


def _backend(graph: _GraphServer) -> MSTeamsChannelBackend:
    """Return a backend that holds a token and reads the stand-in."""
    backend = MSTeamsChannelBackend(graph_base=graph.base_url)
    backend._access_token = "test-token"
    return backend


def _iso(at: float) -> str:
    """Return epoch seconds the way Graph writes a time (``2026-12-08T03:20:00.000Z``)."""
    return datetime.fromtimestamp(at, UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _values(*items: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """Return the route answer of a Graph collection holding *items*."""
    return 200, {"value": list(items)}


def _chat(
    chat_id: str, last: float | None, chat_type: str = "oneOnOne", topic: str | None = None
) -> dict[str, Any]:
    """Return a Graph ``chat`` whose last message was written at *last* (``None``: no message)."""
    preview = None if last is None else {"createdDateTime": _iso(last), "messageType": "message"}
    return {"id": chat_id, "topic": topic, "chatType": chat_type, "lastMessagePreview": preview}


def _message(
    at: float, content: str, sender: dict[str, Any] | None = ANN, kind: str = "text", **fields: Any
) -> dict[str, Any]:
    """Return a Graph ``chatMessage`` that *sender* wrote at *at*, *fields* overriding its own."""
    return {
        "messageType": "message",
        "createdDateTime": _iso(at),
        "lastModifiedDateTime": _iso(at),
        "deletedDateTime": None,
        "subject": None,
        "from": sender,
        "body": {"contentType": kind, "content": content},
        **fields,
    }


def _row(offset: float, sender: str, where: str, text: str, mine: bool = False) -> dict[str, Any]:
    """Return the reader's dict for a message written *offset* seconds after ``SINCE``."""
    return {"time": SINCE + offset, "sender": sender, "where": where, "text": text, "mine": mine}


def _workspace() -> dict[str, tuple[int, Any]]:
    """Return the routes of an account with two active chats and a team of two channels."""
    return {
        "/me": (200, ME["user"]),
        "/me/chats": _values(
            _chat("c-ann", SINCE + 500),
            _chat("c-rel", SINCE + 100, "group", "Release 5"),
            _chat("c-quiet", SINCE - 10, "meeting", "Standup"),
            _chat("c-empty", None),
        ),
        "/me/chats/c-ann/messages": _values(
            _message(SINCE + 500, "Can you review\nthe parser fix?"),
            _message(SINCE + 400, "On it", ME),
            _message(SINCE + 300, "<systemEventMessage/>", None, messageType="systemEventMessage"),
            _message(SINCE + 200, "", deletedDateTime=_iso(SINCE + 250), subject="Withdrawn"),
        ),
        "/me/chats/c-rel/messages": _values(
            _message(SINCE + 100, MENTION, kind="html"), _message(SINCE, "Kickoff at ten")
        ),
        "/me/joinedTeams": _values(
            {"id": "t-eng", "displayName": "Engineering", "isArchived": False},
            {"id": "t-old", "displayName": "Old project", "isArchived": True},
        ),
        "/teams/t-eng/channels": _values(
            {"id": "ch-gen", "displayName": "General"}, {"id": "ch-dep", "displayName": "Deploys"}
        ),
        # Graph lists a channel's posts by the latest activity in their threads.
        "/teams/t-eng/channels/ch-gen/messages": _values(
            _message(
                SINCE - 5000,
                "a post from before the window",
                replies=[_message(SINCE + 470, "Count me in", ME)],
            ),
            _message(SINCE + 450, "<p>Fill in the sheet</p>", kind="html", subject="Q1 planning"),
            _message(SINCE + 350, '<attachment id="a1"></attachment>', kind="html"),
        ),
        "/teams/t-eng/channels/ch-dep/messages": _values(
            _message(SINCE + 50, "Build 71 failed", BOT)
        ),
    }


def test_lists_chat_and_channel_messages_newest_first(
    graph: _GraphServer, isolated_kiss_home: Path
) -> None:
    """Every field is mapped, events / deleted / empty / old messages are left out, only GETs.

    A reply to an old channel post and a chat message written exactly at ``SINCE`` are kept.
    """
    graph.routes = _workspace()
    _config.save({"tenant_id": "tenant-1", "bot_id": "bot-1"})
    on_disk = {path: path.read_bytes() for path in isolated_kiss_home.rglob("*") if path.is_file()}

    assert _backend(graph).recent_messages(SINCE, 25) == [
        _row(500, "Ann Lee", "direct message", "Can you review the parser fix?"),
        _row(470, "Koushik Sen", "Engineering / General", "Count me in", mine=True),
        _row(450, "Ann Lee", "Engineering / General", "Q1 planning: Fill in the sheet"),
        _row(400, "Koushik Sen", "direct message", "On it", mine=True),
        _row(100, "Ann Lee", "Release 5", "Hi Koushik , ship it & tag"),
        _row(50, "GitHub", "Engineering / Deploys", "Build 71 failed"),
        _row(0, "Ann Lee", "Release 5", "Kickoff at ten"),
    ]

    # The quiet chat, the chat without a message and the archived team cost no request.
    assert [(r["method"], r["path"], r["authorization"]) for r in graph.requests] == [
        ("GET", path, "Bearer test-token")
        for path in (
            "/me",
            "/me/chats",
            "/me/joinedTeams",
            "/teams/t-eng/channels",
            "/me/chats/c-ann/messages",
            "/me/chats/c-rel/messages",
            "/teams/t-eng/channels/ch-gen/messages",
            "/teams/t-eng/channels/ch-dep/messages",
        )
    ]
    queries = {r["path"]: r["query"] for r in graph.requests}
    assert queries["/me/chats"] == {
        "$top": ["20"],
        "$expand": ["lastMessagePreview"],
        "$orderby": ["lastMessagePreview/createdDateTime desc"],
    }
    # Graph's ``gt`` is strict: the chat is asked from the whole second before ``SINCE``.
    assert queries["/me/chats/c-ann/messages"] == {
        "$top": ["50"],
        "$orderby": ["lastModifiedDateTime desc"],
        "$filter": ["lastModifiedDateTime gt 2026-12-08T03:19:59.000Z"],
    }
    assert queries["/teams/t-eng/channels"] == {"$select": ["id,displayName"]}
    assert queries["/teams/t-eng/channels/ch-gen/messages"] == {
        "$top": ["50"],
        "$expand": ["replies"],
    }
    # The read left the channel's files as they were.
    assert on_disk and on_disk == {
        path: path.read_bytes() for path in isolated_kiss_home.rglob("*") if path.is_file()
    }


def test_cuts_to_limit_and_asks_graph_for_at_most_fifty(graph: _GraphServer) -> None:
    """The newest *limit* messages are returned; a page is 50 long, whatever *limit* is.

    So two events on top of a chat do not use up what a *limit* of two reads of it.
    """
    joined: dict[str, Any] = {"messageType": "systemEventMessage", "from": None}
    graph.routes = {
        "/me": (200, ME["user"]),
        "/me/chats": _values(_chat("c-grp", SINCE + 50, "group")),
        "/me/chats/c-grp/messages": _values(
            *(_message(SINCE + n, f"m{n}") for n in (10, 30, 20)),
            *(_message(SINCE + n, "<systemEventMessage/>", **joined) for n in (40, 50)),
        ),
        "/me/joinedTeams": _values(),
    }
    backend = _backend(graph)

    assert backend.recent_messages(SINCE, 2) == [
        _row(30, "Ann Lee", "group chat", "m30"),
        _row(20, "Ann Lee", "group chat", "m20"),
    ]
    assert len(backend.recent_messages(SINCE, 200)) == 3
    pages = [r["query"]["$top"] for r in graph.requests if r["path"].endswith("/messages")]
    assert pages == [["50"], ["50"]]


def test_messages_touched_after_the_newest_one_do_not_stand_in_for_it(graph: _GraphServer) -> None:
    """A first page full of messages of the window that changed later is not the end of a chat."""
    touched = [
        _message(SINCE + n, f"m{n}", lastModifiedDateTime=_iso(SINCE + 900 + n)) for n in range(50)
    ]
    graph.routes = {
        "/me": (200, ME["user"]),
        "/me/chats": _values(_chat("c-grp", SINCE + 60, "group")),
        "/me/chats/c-grp/messages": _values(*touched, _message(SINCE + 60, "the newest")),
        "/me/joinedTeams": _values(),
    }

    newest = _backend(graph).recent_messages(SINCE, 1)

    assert newest == [_row(60, "Ann Lee", "group chat", "the newest")]


def test_reads_the_next_pages_while_a_page_ends_inside_the_window(graph: _GraphServer) -> None:
    """Old messages that changed since do not hide a new one behind the first page.

    ``@odata.nextLink`` is followed as Graph gives it, for three pages at most, until a page
    ends with a change older than the window or *limit* messages are as new as its last entry.
    A link that points out of Graph is not followed, even one that begins as Graph's address
    does (here another port of the same host).  A page that ends with an old post is not the
    end either when Graph left replies to that post for a further request: one of them may
    have changed since.
    """
    edited = [
        _message(SINCE - 9000 - n, f"old {n}", lastModifiedDateTime=_iso(SINCE + 900 - n))
        for n in range(160)
    ]
    old = [_message(SINCE - 9000 - n, f"old {n}") for n in range(60)]
    away = {"@odata.nextLink": f"{graph.base_url}9/elsewhere"}
    replies: dict[str, Any] = {
        "replies": [_message(SINCE - 8000, "An old reply")],
        "replies@odata.nextLink": f"{graph.base_url}/teams/t/channels/long/messages/1/replies",
    }
    long_thread = _message(SINCE - 9000, "A post with more replies than Graph sends", **replies)
    graph.routes = {
        "/me": (200, ME["user"]),
        "/me/chats": _values(
            _chat("c-edit", SINCE + 300), _chat("c-flood", SINCE + 20), _chat("c-busy", SINCE + 60)
        ),
        "/me/chats/c-edit/messages": _values(*edited[:50], _message(SINCE + 300, "Sign this?")),
        "/me/chats/c-flood/messages": _values(*edited, _message(SINCE + 20, "On page four")),
        "/me/chats/c-busy/messages": _values(
            *(_message(SINCE + 1 + n, f"busy {n}") for n in range(60))
        ),
        "/me/joinedTeams": _values({"id": "t", "displayName": "Eng"}),
        "/teams/t/channels": _values(
            *(
                {"id": name, "displayName": name}
                for name in ("bumped", "stale", "long", "empty", "away")
            )
        ),
        "/teams/t/channels/bumped/messages": _values(
            *edited[:50], _message(SINCE + 200, "Under fifty bumped posts")
        ),
        "/teams/t/channels/stale/messages": _values(_message(SINCE + 100, "One new post"), *old),
        "/teams/t/channels/long/messages": _values(
            *edited[:49], long_thread, _message(SINCE + 150, "Behind a long thread")
        ),
        "/teams/t/channels/empty/messages": _values(),
        "/teams/t/channels/away/messages": (200, {"value": [_message(SINCE + 90, "Stay")]} | away),
    }

    texts = [message["text"] for message in _backend(graph).recent_messages(SINCE, 25)]

    assert texts == [
        "Sign this?",
        "Under fifty bumped posts",
        "Behind a long thread",
        "One new post",
        "Stay",
        *(f"busy {n}" for n in range(59, 39, -1)),
    ]
    reads = [r for r in graph.requests if r["path"].endswith("/messages")]
    assert [(r["path"], r["query"].get("$skiptoken", [""])[0]) for r in reads] == [
        ("/me/chats/c-edit/messages", ""),
        ("/me/chats/c-edit/messages", "50"),
        ("/me/chats/c-flood/messages", ""),
        ("/me/chats/c-flood/messages", "50"),
        ("/me/chats/c-flood/messages", "100"),
        ("/me/chats/c-busy/messages", ""),  # 25 messages are as new as its first page's last
        ("/teams/t/channels/bumped/messages", ""),
        ("/teams/t/channels/bumped/messages", "50"),
        ("/teams/t/channels/stale/messages", ""),  # its first page ends before the window
        ("/teams/t/channels/long/messages", ""),
        ("/teams/t/channels/long/messages", "50"),
        ("/teams/t/channels/empty/messages", ""),
        ("/teams/t/channels/away/messages", ""),
    ]
    # A followed link carries the whole request of the first page.
    assert reads[1]["query"] == reads[0]["query"] | {"$skiptoken": ["50"]}


def test_reads_at_most_twenty_channels(graph: _GraphServer) -> None:
    """Channels are read in team order up to the cap; a team past it is not even listed."""
    graph.routes = {"/me": (200, ME["user"]), "/me/chats": _values()}
    teams = {"t1": 12, "t2": 12, "t3": 1}
    graph.routes["/me/joinedTeams"] = _values(*({"id": t, "displayName": t} for t in teams))
    for team, count in teams.items():
        ids = [f"{team}-{n}" for n in range(count)]
        graph.routes[f"/teams/{team}/channels"] = _values(
            *({"id": i, "displayName": i} for i in ids)
        )
        for n, i in enumerate(ids):
            graph.routes[f"/teams/{team}/channels/{i}/messages"] = _values(_message(SINCE + n, i))

    messages = _backend(graph).recent_messages(SINCE, 50)

    read = [path for path in graph.paths() if path.endswith("/messages")]
    assert read == [f"/teams/t1/channels/t1-{n}/messages" for n in range(12)] + [
        f"/teams/t2/channels/t2-{n}/messages" for n in range(8)
    ]
    assert "/teams/t3/channels" not in graph.paths()
    assert len(messages) == 20 and messages[0] == _row(11, "Ann Lee", "t1 / t1-11", "t1-11")


def test_graph_error_raises(graph: _GraphServer) -> None:
    """A request Graph refuses fails the read with Graph's reason."""
    refusal = {"error": {"code": "Forbidden", "message": "Missing scope permissions"}}
    graph.routes = {"/me": (200, ME["user"]), "/me/chats": (403, refusal)}

    with pytest.raises(RuntimeError, match="MS Teams GET /me/chats: .*Missing scope permissions"):
        _backend(graph).recent_messages(SINCE, 25)


def test_missing_credential_raises_before_any_request(muse_env: Path, graph: _GraphServer) -> None:
    """With nothing in the vault the agent's backend cannot be wired and the read fails."""
    agent = MSTeamsAgent()
    agent._backend._graph_base = graph.base_url

    with pytest.raises(RuntimeError, match="No MS Teams credential in the Muse vault"):
        agent._backend.recent_messages(SINCE, 25)
    assert graph.requests == []


def test_every_request_passes_the_sentinel_as_a_read(muse_env: Path, graph: _GraphServer) -> None:
    """Under a policy that asks for writes, the whole read is allowed as ``read`` actions."""
    store_credentials("msteams", {"kind": "bearer", "token": "graph-token"}, [])
    graph.routes = _workspace()
    agent = MSTeamsAgent()
    agent._backend._graph_base = graph.base_url

    assert len(agent._backend.recent_messages(SINCE, 25)) == 7

    audit = (muse_auth_dir() / "audit.jsonl").read_text().splitlines()
    decisions = [(json.loads(line)["action"], json.loads(line)["verdict"]) for line in audit]
    assert decisions == [("read", "allow")] * 8
    assert [r["authorization"] for r in graph.requests] == ["Bearer graph-token"] * 8


def test_chat_conversations_names_orders_and_limits(graph: _GraphServer) -> None:
    """Prefer topics, omit the signed-in member, and show channels under their active team."""
    members = [
        {"userId": "u-me", "displayName": "Koushik Sen"},
        {"userId": "u-ann", "displayName": "Ann Lee"},
        {"userId": "u-pat", "displayName": "Pat Kim"},
        {"userId": "u-left", "displayName": None},
    ]
    graph.routes = _workspace()
    graph.routes["/me/chats"] = _values(
        _chat("empty", None),
        _chat("group", SINCE, "group") | {"members": members},
        _chat("19:ann@thread.v2", SINCE + 0.5) | {"members": members[:2]},
        _chat("call", None, "meeting", "Standup")
        | {"members": members, "lastUpdatedDateTime": _iso(SINCE - 5)},
    )
    graph.routes["/teams/t-eng/channels"] = _values(
        {"id": "old", "displayName": "Closed", "isArchived": True},
        {"id": "19:gen@thread.tacv2", "displayName": "General"},
        {"id": "other", "displayName": "Other"},
    )

    listed = _backend(graph).chat_conversations(5)

    assert [(c["id"], c["name"], c["kind"], c["where"], c["time"]) for c in listed] == [
        ("19:ann@thread.v2", "Ann Lee", "direct", "", SINCE + 0.5),
        ("group", "Ann Lee, Pat Kim", "group", "", SINCE),
        ("call", "Standup", "group", "", SINCE - 5),
        ("empty", "direct message", "direct", "", 0.0),
        ("t-eng/19:gen@thread.tacv2", "General", "channel", "Engineering", 0.0),
    ]
    assert graph.paths() == graph.paths("GET") == [
        "/me",
        "/me/chats",
        "/me/joinedTeams",
        "/teams/t-eng/channels",
    ]
    query = graph.requests[1]["query"]
    assert set(query["$expand"][0].split(",")) == {"members", "lastMessagePreview"}
    assert query["$orderby"] == ["lastMessagePreview/createdDateTime desc"]


def test_chat_conversations_pages_without_overfetching_teams(graph: _GraphServer) -> None:
    """Follow Graph's second page and stop as soon as the requested list is full."""
    graph.routes = {
        "/me": (200, ME["user"]),
        "/me/chats": _values(*(_chat(str(i), SINCE - i, "group") for i in range(60))),
    }
    listed = _backend(graph).chat_conversations(51)
    assert [c["id"] for c in listed] == [str(i) for i in range(51)]
    assert listed[-1]["name"] == "group chat"
    assert graph.paths() == ["/me", "/me/chats", "/me/chats"]
    assert graph.requests[-1]["query"]["$skiptoken"] == ["50"]


def test_chat_messages_and_channel_replies_oldest_first(graph: _GraphServer) -> None:
    """Keep the newest written messages, not deleted posts or events, and map users and apps."""
    graph.routes = {
        "/me": (200, ME["user"]),
        "/me/chats/19:ann@thread.v2/messages": _values(
            _message(SINCE + 4, "joined", None, messageType="systemEventMessage"),
            _message(SINCE + 3, "gone", deletedDateTime=_iso(SINCE + 4)),
            _message(SINCE + 2, "One\ntwo", ME, id="2"),
            _message(SINCE + 1, "<p>A &amp; B</p>", kind="html", id="1"),
            _message(SINCE, "older", id="0"),
        ),
        "/teams/t-eng/channels/19:gen@thread.tacv2/messages": _values(
            _message(
                SINCE,
                "Ready",
                BOT,
                id="p",
                subject="Build",
                createdDateTime=None,
                replies=[_message(SINCE + 1, "Ship it", ME, id="r")],
            )
        ),
    }
    backend = _backend(graph)
    assert backend.chat_messages("19:ann@thread.v2", 2) == [
        {"id": "1", "time": SINCE + 1, "sender": "Ann Lee", "text": "A & B", "mine": False},
        {"id": "2", "time": SINCE + 2, "sender": "Koushik Sen", "text": "One\ntwo", "mine": True},
    ]
    assert backend.chat_messages("t-eng/19:gen@thread.tacv2", 5) == [
        {"id": "p", "time": 0.0, "sender": "GitHub", "text": "Build: Ready", "mine": False},
        {"id": "r", "time": SINCE + 1, "sender": "Koushik Sen", "text": "Ship it", "mine": True},
    ]
    assert graph.paths() == graph.paths("GET")


def test_chat_send_uses_one_muse_write(muse_env: Path, graph: _GraphServer) -> None:
    """The agent uses its delegated identity and the one approved POST sends literal text."""
    store_credentials("msteams", {"kind": "bearer", "token": "graph-token"}, [])
    backend = MSTeamsAgent()._backend
    backend._graph_base = graph.base_url
    path = "/me/chats/19:ann@thread.v2/messages"
    text = "a < b & c\nnext line"
    graph.routes[path] = (201, _message(SINCE, text, ME, id="m"))
    grant("msteams", "write", "once")

    assert backend.chat_send("19:ann@thread.v2", text) == {
        "id": "m",
        "time": SINCE,
        "sender": "Koushik Sen",
        "text": text,
        "mine": True,
    }
    assert graph.paths() == graph.paths("POST") == [path]
    assert graph.requests[0]["body"] == {"body": {"content": text, "contentType": "text"}}
    assert graph.requests[0]["authorization"] == "Bearer graph-token"


def test_chat_send_channel_without_message(graph: _GraphServer) -> None:
    """An accepted post with no message to display is not sent a second time."""
    path = "/teams/t-eng/channels/19:gen@thread.tacv2/messages"
    graph.routes[path] = (204, {})
    assert _backend(graph).chat_send("t-eng/19:gen@thread.tacv2", "ok") is None
    assert graph.paths() == graph.paths("POST") == [path]
    assert graph.requests[0]["body"] == {"body": {"content": "ok", "contentType": "text"}}


def test_chat_refusals_raise_without_a_retry(graph: _GraphServer) -> None:
    """Neither a failed list or read nor a denied send is an empty success."""
    refusal = (403, {"error": {"code": "Forbidden", "message": "Missing permission"}})
    path = "/me/chats/c/messages"
    graph.routes = {"/me": (200, ME["user"]), "/me/chats": refusal, path: refusal}
    backend = _backend(graph)
    with pytest.raises(RuntimeError, match="Missing permission"):
        backend.chat_conversations(5)
    with pytest.raises(RuntimeError, match="Missing permission"):
        backend.chat_messages("c", 5)
    with pytest.raises(RuntimeError, match="Missing permission"):
        backend.chat_send("c", "hello")
    assert graph.paths("POST") == [path]


def test_chat_empty_limits_and_invalid_destinations(graph: _GraphServer) -> None:
    """No request is needed for zero rows or a malformed conversation key."""
    backend = _backend(graph)
    assert backend.chat_conversations(0) == []
    assert backend.chat_messages("c", 0) == []
    for key in ("", "t/", "../c", "t/c/extra"):
        with pytest.raises(ValueError, match="conversation"):
            backend.chat_send(key, "hello")
    assert not graph.requests
