# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration tests for gmail_sea — no mocks or test doubles.

Tests tool creation, GmailAgent construction, the Google sign-in
workflow, body extraction, tool error handling and the reader of the
recent mail (``recent_messages``).  The sign-in runs
against the local stand-in for Google of ``google_test_utils``, and
Gmail API calls go through the real googleapiclient to a local Gmail
endpoint (``GOOGLE_API_BASE``).
"""

from __future__ import annotations

import base64
import json
from collections.abc import Iterator
from typing import Any

import pytest
from googleapiclient.errors import HttpError

from kiss.agents.third_party_agents._google_oauth import (
    clear_connection,
    is_connected,
    service_dir,
)
from kiss.agents.third_party_agents.gmail.gmail_sea import (
    _SERVICE,
    GmailAgent,
    GmailChannelBackend,
    _extract_attachments,
    _extract_body,
)
from kiss.tests.agents.third_party_agents.google_test_utils import (
    TOKEN,
    GoogleServer,
    approve,
    read_json,
    sign_in,
)
from kiss.tests.agents.third_party_agents.muse_test_utils import tools_by_name
from kiss.tests.agents.third_party_agents.recording_http import (
    RecordingHandler,
    RecordingServer,
    recording_server,
)

pytestmark = pytest.mark.usefixtures("isolated_kiss_home")


class TestBodyExtraction:
    """Tests for _extract_body and _extract_attachments helpers."""

    def test_plain_text_body(self) -> None:
        data = base64.urlsafe_b64encode(b"Hello world").decode()
        payload = {"mimeType": "text/plain", "body": {"data": data}}
        assert _extract_body(payload) == "Hello world"

    def test_html_body_fallback(self) -> None:
        data = base64.urlsafe_b64encode(b"<p>Hello</p>").decode()
        payload = {"mimeType": "text/html", "body": {"data": data}}
        assert _extract_body(payload) == "<p>Hello</p>"

    def test_multipart_plain(self) -> None:
        data = base64.urlsafe_b64encode(b"Multipart text").decode()
        payload = {
            "mimeType": "multipart/alternative",
            "parts": [
                {"mimeType": "text/plain", "body": {"data": data}},
                {"mimeType": "text/html", "body": {"data": "aW50ZXJuZXQ="}},
            ],
        }
        assert _extract_body(payload) == "Multipart text"

    def test_multipart_html_only(self) -> None:
        data = base64.urlsafe_b64encode(b"<b>HTML</b>").decode()
        payload = {
            "mimeType": "multipart/alternative",
            "parts": [
                {"mimeType": "text/html", "body": {"data": data}},
            ],
        }
        assert _extract_body(payload) == "<b>HTML</b>"

    def test_nested_multipart(self) -> None:
        data = base64.urlsafe_b64encode(b"Nested text").decode()
        payload = {
            "mimeType": "multipart/mixed",
            "parts": [
                {
                    "mimeType": "multipart/alternative",
                    "parts": [
                        {"mimeType": "text/plain", "body": {"data": data}},
                    ],
                },
            ],
        }
        assert _extract_body(payload) == "Nested text"

    def test_plain_text_no_data(self) -> None:
        payload = {"mimeType": "text/plain", "body": {}}
        assert _extract_body(payload) == ""

    def test_html_no_data(self) -> None:
        payload = {"mimeType": "text/html", "body": {}}
        assert _extract_body(payload) == ""

    def test_multipart_plain_no_data(self) -> None:
        payload = {
            "mimeType": "multipart/alternative",
            "parts": [{"mimeType": "text/plain", "body": {}}],
        }
        assert _extract_body(payload) == ""

    def test_extract_attachments_nested(self) -> None:
        payload = {
            "parts": [
                {
                    "mimeType": "multipart/mixed",
                    "parts": [
                        {
                            "filename": "nested.txt",
                            "mimeType": "text/plain",
                            "body": {"size": 42, "attachmentId": "att-456"},
                        },
                    ],
                },
            ],
        }
        result = _extract_attachments(payload)
        assert len(result) == 1
        assert result[0]["filename"] == "nested.txt"

    def test_extract_attachments_skip_non_files(self) -> None:
        payload = {
            "parts": [
                {"mimeType": "text/plain", "body": {"data": "dGVzdA=="}},
                {
                    "filename": "image.png",
                    "mimeType": "image/png",
                    "body": {"size": 2048, "attachmentId": "att-789"},
                },
            ],
        }
        result = _extract_attachments(payload)
        assert len(result) == 1
        assert result[0]["filename"] == "image.png"


_SINCE = 1796700000  # the reader tests ask for the mail from here on (2026-12-08 03:20 UTC)
# The mailbox of the local Gmail endpoint by message id, newest first, each message as Gmail
# returns it: the snippet HTML-escaped, internalDate a string of milliseconds, an unsent draft
# labelled DRAFT alone and no labelIds on a read, archived mail.
_MAILBOX: dict[str, dict[str, Any]] = {
    "m5": {"labelIds": ["DRAFT"], "internalDate": "1796700500000", "snippet": "Not sent yet",
           "headers": {"Subject": "Re: Parser fix", "From": "Me <me@example.com>"}},
    "m4": {"labelIds": ["SENT"], "internalDate": "1796700400250",
           "snippet": "Sure, I&#39;ll review it today",
           "headers": {"Subject": "Re: Parser fix", "From": "Me <me@example.com>"}},
    "d1": {"labelIds": ["DRAFT"], "internalDate": "1796700350000", "snippet": "Half a reply",
           "headers": {"Subject": "Re: Parser fix", "From": "Me <me@example.com>"}},
    "m3": {"labelIds": ["UNREAD", "IMPORTANT", "CATEGORY_PERSONAL", "INBOX"],
           "internalDate": "1796700300000",
           "snippet": "Can you review &quot;the fix&quot;? It&#39;s small &amp; urgent",
           "headers": {"Subject": "Parser fix", "From": "Ann Lee <ann@example.com>"}},
    "m2": {"internalDate": "1796700200000", "snippet": "Thanks, the invoice is paid",
           "headers": {"From": "bob@example.com", "Date": "Tue, 8 Dec 2026 03:23:20 +0000"}},
    "m1": {"labelIds": ["INBOX"], "internalDate": "1796700100000", "snippet": "",
           "headers": {"Subject": "", "From": "carol@example.com"}},
    "m0": {"labelIds": ["INBOX"], "internalDate": "1796699900000", "snippet": "Too old",
           "headers": {"Subject": "Last week", "From": "dan@example.com"}},
}
# Mail from before _SINCE, for the tools: a body of 1,500 characters, each of which JSON
# escapes as six, and forty more messages, a listing longer than one tool result may be.
_BIG_BODY = "日本語のメール本文。" * 150
_MAILBOX["big"] = {"labelIds": ["INBOX"], "internalDate": "1796600000000", "snippet": "日本語",
                   "headers": {"Subject": "報告", "From": "ann@example.com"}, "body": _BIG_BODY}
_MAILBOX.update(
    (f"old{i}", {"labelIds": ["INBOX"], "internalDate": str(1796500000000 - i),
                 "snippet": f"Minutes of the meeting of week {i}",
                 "headers": {"Subject": f"Minutes {i}", "From": "ann@example.com"}})
    for i in range(40)
)
# The drafts Gmail's search knows as drafts: d1 was saved a moment ago and is not one of them yet.
_INDEXED_DRAFTS = {"m5"}


def _attachment(size: int) -> bytes:
    """The attachment of *size* bytes that the endpoint serves as attachment ``<size>``."""
    return bytes(i % 251 for i in range(size))


def _rfc2822(message: dict[str, Any]) -> bytes:
    """*message* as Gmail's ``raw`` format holds it: the header lines, an empty line, the body."""
    lines = [f"{name}: {value}" for name, value in message["headers"].items()]
    return "\r\n".join([*lines, "", message.get("body", "")]).encode()


def _gmail_read(resource: str, query: dict[str, list[str]]) -> dict[str, Any] | None:
    """Answer ``GET users/me/<resource>`` as Gmail does, None for what is not served here.

    ``messages`` lists the ids of all that is newer than the query's ``after:<seconds>``, the
    newest ``maxResults`` of them (100 if the query names no number): drafts too, except those
    the search knows (:data:`_INDEXED_DRAFTS`) when the query has ``-in:drafts``.  It has no
    ``messages`` key without a match, and a ``nextPageToken`` when the page is not all of them.
    ``messages/<id>`` returns the message with the headers named in ``metadataHeaders``, with
    all of them if none is named, and its body if it has one; format ``minimal`` returns no
    payload and ``raw`` the RFC 2822 text in its place.  ``messages/<id>/attachments/<n>`` is
    an attachment of *n* bytes, ``labels`` two hundred labels and ``threads/<id>`` a thread of
    forty messages.
    """
    if resource == "profile":
        return {"emailAddress": "me@example.com", "messagesTotal": 3}
    if resource == "labels":
        return {"labels": [{"id": f"Label_{i}", "name": f"Client {i}", "type": "user"}
                           for i in range(200)]}
    if resource.startswith("threads/"):
        return {"id": resource.removeprefix("threads/"),
                "messages": [_gmail_read("messages/m3", query)] * 40}
    if "/attachments/" in resource:
        size = int(resource.rsplit("/", 1)[1])
        return {"size": size, "data": base64.urlsafe_b64encode(_attachment(size)).decode()}
    if resource == "messages":
        terms = query["q"][0].split()
        after = int(terms[0].removeprefix("after:")) * 1000
        left_out = _INDEXED_DRAFTS if "-in:drafts" in terms else set()
        newer = [
            i for i, message in _MAILBOX.items()
            if int(message["internalDate"]) > after and i not in left_out
        ]
        page = newer[: int(query.get("maxResults", ["100"])[0])]
        found: dict[str, Any] = {}
        if page:
            found["messages"] = [{"id": i, "threadId": i} for i in page]
        if len(page) < len(newer):
            found["nextPageToken"] = "next"
        return {**found, "resultSizeEstimate": len(newer)}
    msg_id = resource.removeprefix("messages/")
    if msg_id not in _MAILBOX:
        return None
    message = dict(_MAILBOX[msg_id])
    wanted = [name.lower() for name in query.get("metadataHeaders", [])]
    headers = [
        {"name": name, "value": value}
        for name, value in message.pop("headers").items()
        if not wanted or name.lower() in wanted
    ]
    body = message.pop("body", "")
    listed = {"id": msg_id, "threadId": msg_id, **message}
    form = query.get("format", ["full"])[0]
    if form == "minimal":
        return listed
    if form == "raw":
        return {**listed, "raw": base64.urlsafe_b64encode(_rfc2822(_MAILBOX[msg_id])).decode()}
    payload: dict[str, Any] = {"headers": headers}
    if body:
        data = base64.urlsafe_b64encode(body.encode()).decode()
        payload.update(mimeType="text/plain", body={"data": data})
    return {**listed, "payload": payload}


class _GmailHandler(RecordingHandler):
    """Answers the profile call and the mail reads for the access token Google issued, else 401."""

    def _handle(self) -> None:
        entry = self.record_request(None)
        # Any access token the stand-in issued: each sign-in gets its own.
        signed_in = self.headers.get("Authorization", "").startswith(f"Bearer {TOKEN}")
        answer = None
        if signed_in and self.command == "GET":
            answer = _gmail_read(entry["path"].split("/users/me/", 1)[-1], entry["query"])
        if answer is not None:
            self._json(200, answer, "application/json; charset=UTF-8")
            return
        body = json.dumps(
            {
                "error": {
                    "code": 401,
                    "message": "Invalid Credentials",
                    "errors": [
                        {
                            "message": "Invalid Credentials",
                            "domain": "global",
                            "reason": "authError",
                        }
                    ],
                    "status": "UNAUTHENTICATED",
                }
            }
        ).encode("utf-8")
        self._reply(401, body, "application/json; charset=UTF-8")

    do_GET = do_POST = do_PUT = do_PATCH = do_DELETE = _handle  # noqa: N815


@pytest.fixture()
def gmail_server(
    google: GoogleServer, monkeypatch: pytest.MonkeyPatch
) -> Iterator[tuple[GoogleServer, RecordingServer]]:
    """Run a local Gmail endpoint in place of gmail.googleapis.com, with Gmail signed in.

    Yields:
        ``(google, server)``: the stand-in for Google's sign-in and the
        local Gmail server every Gmail API call goes to.
    """
    with recording_server(_GmailHandler) as server:
        monkeypatch.setenv("GOOGLE_API_BASE", server.base_url)
        sign_in(google, _SERVICE)
        yield google, server


def _make_error_backend() -> GmailChannelBackend:
    """Create a connected GmailChannelBackend whose token Gmail rejects."""
    record = service_dir(_SERVICE) / "oauth.json"
    record.write_text(json.dumps({**read_json(record), "access_token": "invalid-token-for-test"}))
    backend = GmailChannelBackend()
    assert backend.connect() is False
    assert "Gmail auth failed" in backend.connection_info
    return backend


_ME = "/gmail/v1/users/me"
# (tool, arguments, the Gmail request the tool makes and the endpoint rejects).
# A reply fetches the message it answers before sending, so that fetch is
# the rejected request.
_GMAIL_TOOL_ERROR_CASES = [
    ("get_profile", {}, ("GET", f"{_ME}/profile")),
    ("list_messages", {}, ("GET", f"{_ME}/messages")),
    ("get_message", {"message_id": "fake-id"}, ("GET", f"{_ME}/messages/fake-id")),
    (
        "send_email",
        {"to": "test@example.com", "subject": "Test", "body": "Hello"},
        ("POST", f"{_ME}/messages/send"),
    ),
    (
        "reply_to_message",
        {"message_id": "fake-id", "body": "Reply"},
        ("GET", f"{_ME}/messages/fake-id"),
    ),
    (
        "create_draft",
        {"to": "test@example.com", "subject": "Test", "body": "Draft"},
        ("POST", f"{_ME}/drafts"),
    ),
    ("trash_message", {"message_id": "fake-id"}, ("POST", f"{_ME}/messages/fake-id/trash")),
    ("untrash_message", {"message_id": "fake-id"}, ("POST", f"{_ME}/messages/fake-id/untrash")),
    (
        "modify_labels",
        {"message_id": "fake-id", "add_label_ids": "STARRED"},
        ("POST", f"{_ME}/messages/fake-id/modify"),
    ),
    ("list_labels", {}, ("GET", f"{_ME}/labels")),
    ("create_label", {"name": "TestLabel"}, ("POST", f"{_ME}/labels")),
    (
        "get_attachment",
        {"message_id": "fake-id", "attachment_id": "att-fake"},
        ("GET", f"{_ME}/messages/fake-id/attachments/att-fake"),
    ),
    ("get_thread", {"thread_id": "fake-thread"}, ("GET", f"{_ME}/threads/fake-thread")),
]


class TestGmailTools:
    """Tests for GmailChannelBackend tool creation and error handling."""

    @pytest.mark.parametrize("tool_name,kwargs,rejected", _GMAIL_TOOL_ERROR_CASES)
    def test_tool_returns_error_on_invalid_token(
        self, gmail_server, tool_name: str, kwargs: dict, rejected: tuple[str, str]
    ) -> None:
        """Every Gmail tool returns {ok: false, error: ...} with invalid credentials.

        The error must be the endpoint's own 401, reached through the tool's
        one request: a tool refused earlier (the sign-in, argument validation)
        also answers ``ok: false`` but proves nothing about the Gmail call.
        """
        _, server = gmail_server
        backend = _make_error_backend()
        server.requests.clear()  # connect()'s own profile call
        fn = next(t for t in backend.get_tool_methods() if t.__name__ == tool_name)
        result = json.loads(fn(**kwargs))
        assert result["ok"] is False
        assert "HttpError 401" in result["error"] and "Invalid Credentials" in result["error"]
        assert [(r["method"], r["path"]) for r in server.requests] == [rejected]

    def test_a_result_over_the_size_limit_is_cut_inside_its_values(self, gmail_server) -> None:
        """A result of more than 8,000 characters loses list items or the end of a text.

        It still parses, says ``"truncated": true`` and keeps its other
        keys; a short result is as it was.  A page that lost messages
        comes without the token of the page after it, which would skip
        them.
        """
        backend = GmailAgent()._backend
        listing = json.loads(backend.list_messages(query="after:0", max_results=40))
        assert listing["ok"] is True and listing["truncated"] is True
        assert "next_page_token" not in listing and listing["result_size_estimate"] == 48
        ids = [message["id"] for message in listing["messages"]]
        assert 0 < len(ids) < 40 and ids == list(_MAILBOX)[: len(ids)]
        for text, key, count in (
            (backend.list_labels(), "labels", 200),
            (backend.get_thread("t1"), "messages", 40),
        ):
            assert len(text) <= 8000
            result = json.loads(text)
            assert result["ok"] is True and result["truncated"] is True
            assert 0 < len(result[key]) < count
        message = json.loads(backend.get_message("big"))
        assert (message["truncated"], message["subject"]) == (True, "報告")
        assert 0 < len(message["body"]) < 1500 and _BIG_BODY.startswith(message["body"])
        assert json.loads(backend.get_message("m3")) == {
            "ok": True,
            "id": "m3",
            "thread_id": "m3",
            "label_ids": ["UNREAD", "IMPORTANT", "CATEGORY_PERSONAL", "INBOX"],
            "snippet": "Can you review &quot;the fix&quot;? It&#39;s small &amp; urgent",
            "subject": "Parser fix",
            "from": "Ann Lee <ann@example.com>",
            "to": "",
            "cc": "",
            "date": "",
            "body": "",
            "attachments": [],
        }

    def test_get_message_raw_is_the_rfc_2822_text(self, gmail_server) -> None:
        """Format ``raw`` returns the source of the message, ``minimal`` neither it nor headers."""
        backend = GmailAgent()._backend
        raw = json.loads(backend.get_message("m3", format="raw"))
        assert (raw["ok"], raw["id"], raw["label_ids"][0]) == (True, "m3", "UNREAD")
        assert raw["raw"] == "Subject: Parser fix\r\nFrom: Ann Lee <ann@example.com>\r\n\r\n"
        assert raw["raw"].encode() == _rfc2822(_MAILBOX["m3"])
        big = json.loads(backend.get_message("big", format="raw"))
        assert big["truncated"] is True and len(big["raw"]) > 1000
        assert _rfc2822(_MAILBOX["big"]).decode().startswith(big["raw"])
        minimal = json.loads(backend.get_message("m3", format="minimal"))
        assert minimal["snippet"].startswith("Can you review") and "raw" not in minimal
        assert (minimal["subject"], minimal["body"]) == ("", "")

    def test_get_attachment_returns_all_of_it_or_an_error(self, gmail_server) -> None:
        """An attachment comes back byte for byte, or not at all when a result cannot hold it."""
        backend = GmailAgent()._backend
        for size in (2999, 3000, 3001, 5925):
            result = json.loads(backend.get_attachment("big", str(size)))
            assert (result["ok"], result["size"]) == (True, size)
            assert base64.urlsafe_b64decode(result["data"]) == _attachment(size)
        too_large = json.loads(backend.get_attachment("big", "5926"))
        assert too_large["ok"] is False and "data" not in too_large
        assert "5926 bytes" in too_large["error"] and "5925" in too_large["error"]


class TestRecentMessages:
    """Tests for GmailChannelBackend.recent_messages, the read-only reader of the recent mail."""

    def test_maps_received_and_sent_mail(self, gmail_server) -> None:
        """The listed mail comes back as plain text, without the drafts, read with GETs alone."""
        _, server = gmail_server
        backend = GmailAgent()._backend
        sent = {"time": 1796700400.25, "sender": "Me <me@example.com>", "where": "sent",
                "text": "Re: Parser fix: Sure, I'll review it today", "mine": True}
        # The newest message is a draft: it is not listed, so it takes no place of the page.
        assert backend.recent_messages(_SINCE + 0.5, 1) == [sent]
        server.requests.clear()
        assert backend.recent_messages(_SINCE + 0.5, 30) == [
            sent,
            {"time": 1796700300.0, "sender": "Ann Lee <ann@example.com>", "where": "inbox, unread",
             "text": 'Parser fix: Can you review "the fix"? It\'s small & urgent', "mine": False},
            {"time": 1796700200.0, "sender": "bob@example.com", "where": "mail",
             "text": "Thanks, the invoice is paid", "mine": False},
            # Neither a subject nor a text: an empty text, which the collector drops.
            {"time": 1796700100.0, "sender": "carol@example.com", "where": "inbox",
             "text": "", "mine": False},
        ]
        # Nothing is that new: Gmail's answer has no "messages" key.  At most 100 are asked for.
        assert backend.recent_messages(_SINCE + 3600, 500) == []
        assert {r["method"] for r in server.requests} == {"GET"}
        listing, *gets, empty_listing = server.requests
        # The draft that Gmail lists all the same (d1) is fetched, and skipped by its label.
        assert [r["path"] for r in gets] == [
            f"{_ME}/messages/{i}" for i in ("m4", "d1", "m3", "m2", "m1")
        ]
        assert listing["path"] == empty_listing["path"] == f"{_ME}/messages"
        assert listing["query"] == {
            "q": [f"after:{_SINCE} -category:promotions -category:social -in:chats -in:drafts"],
            "maxResults": ["30"],
            "alt": ["json"],
        }
        assert empty_listing["query"]["maxResults"] == ["100"]
        metadata = {"format": ["metadata"], "metadataHeaders": ["Subject", "From"], "alt": ["json"]}
        assert [r["query"] for r in gets] == [metadata] * 5

    def test_raises_when_gmail_cannot_be_read(self, gmail_server) -> None:
        """A backend never connected raises; Gmail's refusal is passed on, unlike a tool's."""
        _, server = gmail_server
        with pytest.raises(RuntimeError, match="Gmail is not connected"):
            GmailChannelBackend().recent_messages(_SINCE, 30)
        assert server.requests == []
        backend = _make_error_backend()
        with pytest.raises(HttpError, match="HttpError 401 .*Invalid Credentials"):
            backend.recent_messages(_SINCE, 30)
        # connect()'s profile call, then the list request Gmail refused.
        assert server.paths() == [f"{_ME}/profile", f"{_ME}/messages"]


class TestGmailAgent:
    """Tests for GmailAgent construction and the Google sign-in tools."""

    def test_check_auth_unauthenticated(self) -> None:
        agent = GmailAgent()
        assert agent._is_authenticated() is False
        assert agent._backend._service is None
        check = tools_by_name(agent)["check_gmail_auth"]
        result = check()
        assert "Not authenticated with Gmail" in result
        assert "authenticate_gmail()" in result

    def test_connect_without_connection_fails(self) -> None:
        backend = GmailChannelBackend()
        assert backend.connect() is False
        assert "not connected" in backend.connection_info

    def test_sign_in_flow_builds_service(self, gmail_server) -> None:
        """authenticate -> approve -> finish wires a working Gmail service."""
        google, server = gmail_server
        clear_connection(_SERVICE)
        agent = GmailAgent()
        tools = tools_by_name(agent)
        approve(google, json.loads(tools["authenticate_gmail"]()))
        assert json.loads(tools["finish_gmail_auth"]())["ok"] is True
        assert agent._is_authenticated() is True
        assert agent._backend.connection_info == "Authenticated as me@example.com"
        assert json.loads(agent._backend.get_profile())["email"] == "me@example.com"
        # The calls carry the new sign-in's token, not the cleared one's.
        assert {r["authorization"] for r in server.requests} == {f"Bearer {TOKEN}.2"}

    def test_new_agent_uses_recorded_connection(self, gmail_server) -> None:
        """A new agent builds its service from the stored sign-in."""
        agent = GmailAgent()
        assert agent._is_authenticated() is True
        assert json.loads(agent._backend.get_profile())["email"] == "me@example.com"

    def test_clear_auth(self, gmail_server) -> None:
        google, _ = gmail_server
        agent = GmailAgent()
        clear = tools_by_name(agent)["clear_gmail_auth"]
        sent = len(google.requests)
        assert "cleared" in clear().lower()
        # The sign-in is forgotten here; nothing is revoked at Google.
        assert not is_connected(_SERVICE) and len(google.requests) == sent
        assert agent._is_authenticated() is False
