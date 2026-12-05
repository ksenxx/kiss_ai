# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (the fixtures of real_relay are imported and re-bound as test parameters)
"""E2E: the user chat against the real KISS tunnel server, the Go binary of ``projects/relay``.

``test_user_chat`` tests the daemon's bridge against a stand-in that stores
what the contract says.  This test proves that the real tunnel server says the
same: a real daemon, two users with a page each, and ``kiss-relay server`` on
loopback, built from this tree (:mod:`kiss.tests.server.real_relay`).  The
tunnel server's own client signed the machine in, and both users signed in
at the real server too; an identity provider of the test stands in for Okta.

The stand-in is only worth testing against if it refuses what the real
tunnel server refuses.  :func:`refusals` is the list of that: every check of
``chatstore.go`` and ``chatapi.go`` in its order, each request with the
status that answers it, and what is taken at each bound.  It is asked of
the stand-in and of the real tunnel server, the same requests of both; the
real one has for that a tenant that ``kiss-relay admin add`` made, which
needs no sign-in.
"""

from __future__ import annotations

import collections
import http.client
import itertools
import json
import threading
import time
import urllib.parse
from collections.abc import Callable
from pathlib import Path
from typing import Any

from kiss.server import tunnel_backends, user_chat
from kiss.tests.server.chat_relay import TOKEN, ChatRelay
from kiss.tests.server.real_relay import (  # noqa: F401  (the fixtures of the tests)
    RealRelay,
    RealRelayCase,
    relay_binary,
    tunnel_server,
)
from kiss.tests.server.test_user_chat import THIRD, ChatCase
from kiss.tests.server.users_harness import EVENT_SECONDS, GUEST, OWNER

MESSAGE_KEYS = {
    "id", "conversation", "sender", "ts", "text", "thread", "replies", "last_reply", "edited",
    "deleted", "rev", "client_id", "files", "reactions", "previews",
}
"""The fields of a message, as the contract names them."""
MEMBERS = [GUEST, OWNER]
MISSING = 999_999
"""The id of no conversation, no message and no file."""
PREVIEW_ROOM = 8142
"""The bytes the texts of one preview can have: the 8192 of a message's previews less
the 50 of ``[{"url":"","title":"","description":"","site":""}]``."""


class TestRealTunnelServer(RealRelayCase, ChatCase):
    """Two users of one machine chat through the real tunnel server, which signed them in."""

    async def test_two_users_chat_through_the_real_tunnel_server(self) -> None:
        """Open, send, thread, react, read, edit, files, list, typing, delete and the refusals."""
        owner, guest = await self.users(GUEST)
        opened = await self.opened(owner, GUEST)
        conversation = opened["conversation"]
        self.assertEqual(opened, {
            "type": "userChatOpened", "peer": GUEST, "conversation": conversation,
            "members": MEMBERS, "messages": [], "more": False, "read": {GUEST: 0, OWNER: 0},
            "limits": {"fileBytes": 1 << 20, "textChars": 40_000, "filesPerMessage": 10},
        })
        self.assertEqual((await self.opened(guest, OWNER))["conversation"], conversation)

        # A message, told to the other user; sent again under its client id it is the same.
        first = await self.sent(owner, conversation, "hello \U0001f44b", clientId="c-1")
        self.assertEqual(set(first), MESSAGE_KEYS)
        self.assertEqual(
            (first["sender"], first["text"], first["client_id"], first["thread"], first["rev"]),
            (OWNER, "hello \U0001f44b", "c-1", 0, 1),
        )
        self.assertEqual(await guest.event("userChatEvent"), {
            "type": "userChatEvent", "conversation": conversation, "members": MEMBERS,
            "kind": "message", "message": first,
        })
        again = await self.sent(owner, conversation, "hello \U0001f44b", told=False, clientId="c-1")
        self.assertEqual(again["id"], first["id"])

        # A reply in the thread: both pages are told the reply, and then its root, which
        # counts it and is a newer copy of itself for that.
        await guest.send("userChatSend", conversation=conversation, text="hi", thread=first["id"])
        for page in (guest, owner):
            reply = (await page.event("userChatEvent", kind="message"))["message"]
            self.assertEqual(
                (reply["sender"], reply["text"], reply["thread"]), (GUEST, "hi", first["id"]),
            )
            root = (await page.event("userChatEvent", kind="edit"))["message"]
            self.assertEqual(
                (root["id"], root["replies"], root["last_reply"]), (first["id"], 1, reply["ts"]),
            )
            self.assertGreater(root["rev"], first["rev"])
        # A reaction and a read mark of the guest.
        named = {"conversation": conversation, "message": first["id"]}
        await guest.send("userChatReact", **named, emoji="\U0001f44d", on=True)
        await guest.send("userChatRead", conversation=conversation, message=reply["id"])
        reacted = (await owner.event("userChatEvent", kind="react"))["message"]
        self.assertEqual(reacted["reactions"], [{"emoji": "\U0001f44d", "users": [GUEST]}])
        read = await owner.event("userChatEvent", kind="read")
        self.assertEqual(read["read"], {"user": GUEST, "message": reply["id"]})

        # An edit, the thread and the list.
        await owner.send("userChatEdit", **named, text="hello!")
        edited = (await guest.event("userChatEvent", kind="edit"))["message"]
        self.assertEqual((edited["text"], edited["replies"]), ("hello!", 1))
        self.assertGreater(edited["edited"], 0)
        await guest.send("userChatHistory", conversation=conversation, before=0, thread=first["id"])
        thread = await guest.event("userChatHistory")
        self.assertEqual(
            [message["id"] for message in thread.pop("messages")], [first["id"], reply["id"]],
        )
        self.assertEqual(thread, {
            "type": "userChatHistory", "conversation": conversation, "thread": first["id"],
            "before": 0, "more": False, "read": {GUEST: reply["id"], OWNER: 0},
        })
        await owner.send("userChatList")
        listed = (await owner.event("userChatConversations"))["conversations"]
        self.assertEqual(
            [(entry["conversation"], entry["peer"], entry["unread"]) for entry in listed],
            [(conversation, GUEST, 1)],
        )
        self.assertEqual(listed[0]["last"]["id"], reply["id"])

        # A file of two chunks goes up, is attached and comes down to the other user.
        data = bytes(range(256)) * 1200
        described: dict[str, Any] = {
            "name": "photo \u00e9.png", "mime": "image/png", "meta": {"width": 3},
        }
        file = await self.upload(owner, conversation, data, **described)
        self.assertEqual(file, {
            "id": file["id"], "name": "photo \u00e9.png", "type": "image/png",
            "size": len(data), "meta": {"width": 3},
        })
        message = await self.sent(owner, conversation, "", files=[file["id"]])
        self.assertEqual(message["files"], [file])
        chunks = await self.download(guest, conversation, file["id"])
        self.assertEqual([len(chunk) for chunk in chunks], [196_608, 110_592])
        self.assertEqual(b"".join(chunks), data)
        # More than this tunnel server stores of a file is not sent to it.
        await self.chunk(owner, conversation, "u-2", 0, b"x", size=(1 << 20) + 1)
        self.assertEqual(
            await owner.event("userChatError"),
            self.error("userChatUpload", "too_large", conversation=conversation, uploadId="u-2"),
        )

        # Typing is told to the other user.
        await owner.send("userChatTyping", conversation=conversation)
        self.assertEqual(await guest.event("userChatTyping"), {
            "type": "userChatTyping", "conversation": conversation, "user": OWNER,
        })

        # What the real tunnel server refuses has the codes of the contract.
        await guest.send("userChatEdit", **named, text="mine now")
        self.assertEqual(
            await guest.event("userChatError"), self.error("userChatEdit", "forbidden", **named),
        )
        await owner.send("userChatHistory", conversation=conversation + 1000)
        self.assertEqual(await owner.event("userChatError"), self.error(
            "userChatHistory", "not_found", conversation=conversation + 1000, thread=0, before=0,
        ))
        nowhere = {"conversation": conversation, "file": file["id"] + 1000}
        await owner.send("userChatDownload", **nowhere)
        self.assertEqual(
            await owner.event("userChatError"),
            self.error("userChatDownload", "not_found", **nowhere),
        )
        unsendable = (({"text": ""}, "invalid"), ({"files": [nowhere["file"]]}, "not_found"))
        for refused, code in unsendable:
            await owner.send("userChatSend", conversation=conversation, **refused)
            self.assertEqual(
                await owner.event("userChatError"),
                self.error("userChatSend", code, conversation=conversation),
            )

        # The reply is deleted: both pages are told so, and then that its root counts it no more.
        await guest.send("userChatDelete", conversation=conversation, message=reply["id"])
        for page in (guest, owner):
            gone = (await page.event("userChatEvent", kind="delete"))["message"]
            self.assertEqual((gone["id"], gone["text"]), (reply["id"], ""))
            root = (await page.event("userChatEvent", kind="edit"))["message"]
            self.assertEqual(
                (root["id"], root["replies"], root["last_reply"]), (first["id"], 0, 0),
            )
            self.assertGreater(root["rev"], edited["rev"])
        # Deleted, the first message is a tombstone, which cannot be edited.
        await owner.send("userChatDelete", **named)
        gone = (await guest.event("userChatEvent", kind="delete"))["message"]
        self.assertEqual((gone["id"], gone["text"], gone["reactions"]), (first["id"], "", []))
        self.assertGreater(gone["deleted"], 0)
        await owner.send("userChatEdit", **named, text="again")
        self.assertEqual(
            await owner.event("userChatError"),
            self.error("userChatEdit", "invalid", user_chat.DELETED, **named),
        )
        token = tunnel_backends.relay_token()[1]
        self.assertTrue(token)
        self.assertNotIn(token, self.caplog.text)
        self.assertNotIn(token, json.dumps(await self.chat_events(guest)))


class Machine:
    """A machine of the tenant, which asks the chat routes of one tunnel server."""

    def __init__(self, url: str, token: str) -> None:
        """Ask the tunnel server at *url*, as the tenant whose token is *token*."""
        self._address = urllib.parse.urlsplit(url).netloc
        self._token = token

    def ask(self, status: int, target: str, body: Any = None, token: str = "") -> dict[str, Any]:
        """Make one request and check the status that answers it.

        Args:
            status: The status the tunnel server must answer with.
            target: The route and its query, below ``/v1/chat/``.  A file
                and the events are read with GET; all else is a POST.
            body: What to send: bytes as they are, anything else as JSON,
                ``None`` for no body.
            token: The bearer to ask with, when it is not the tenant's.

        Returns:
            The answer when it is a JSON object, else nothing.
        """
        method = "GET" if target.startswith(("files/", "events")) else "POST"
        sent = body if isinstance(body, bytes | None) else json.dumps(body).encode()
        headers = {"Authorization": f"Bearer {token or self._token}"}
        while True:
            connection = http.client.HTTPConnection(self._address, timeout=EVENT_SECONDS)
            try:
                connection.request(method, f"/v1/chat/{target}", sent, headers)
                response = connection.getresponse()
                raw = response.read()
            finally:
                connection.close()
            if response.status != 429:
                break
            time.sleep(0.1)  # the real one takes 200 requests of a tenant at once, then 20 a second
        assert response.status == status, (response.status, method, target[:200], str(body)[:200])
        try:
            answer = json.loads(raw)
        except ValueError:
            return {}
        return answer if isinstance(answer, dict) else {}


def body_of(size: int) -> bytes:
    """Return a body for ``/v1/chat/list`` of exactly *size* bytes, most of it a field unknown."""
    start = json.dumps({"user": OWNER, "padding": ""}).encode()[:-2]
    return start + b"x" * (size - len(start) - 2) + b'"}'


def upload_of(**described: Any) -> str:
    """Return the target of the upload that the query parameters *described* describe."""
    return "files?" + urllib.parse.urlencode(described)


def refusals(ask: Callable[..., dict[str, Any]]) -> None:
    """Ask a tunnel server all that it refuses, and what it takes at each of its bounds.

    The requests follow the checks of ``chatapi.go`` and ``chatstore.go``
    in their order, so that a request that fails two checks tells which
    comes first.  At the end the events tell what each request that was
    taken changed.  The tunnel server stores files of at most 1 MiB, 2 MiB
    of them in all.

    Args:
        ask: Makes one request and checks its status (:meth:`Machine.ask`).
    """
    value: Any  # what a loop below puts in the place of one field
    more: dict[str, Any]  # the fields a loop below changes of a request that is taken
    # chatEnter and the mux: no route is no route whoever asks; a route wants the token.
    for target in ("nothing", "upload", "files/", "files/1/2"):
        ask(404, target, token="unknown")
    for target in ("list", "files?conversation=1", "files/1", "events"):
        ask(401, target, token="unknown")

    # chatRoute.ServeHTTP: the body is one JSON object in UTF-8 of at most 256 KiB, whose
    # fields have the types of the route's; a field it does not know is not looked at.
    listing = json.dumps({"user": OWNER}).encode()
    for status, body in (
        (200, b" \t\r\n" + listing), (400, None), (400, b"null"), (400, b"[]"), (400, b'"text"'),
        (400, b"7"), (400, listing[:-1]), (400, listing + b"x"),
        (400, listing[:-1] + b', "x": NaN}'), (400, listing[:-1] + b', "x": "\xff"}'),
        (400, listing[:-1] + b', "x": "\xed\xa0\x80"}'), (400, b'{"user": 1}'),
        (200, body_of(256 << 10)), (400, body_of((256 << 10) + 1)),
    ):
        ask(status, "list", body)
    for value in ("1", 1.0, True, 1 << 63, [1], {"id": 1}):
        ask(400, "history", {"user": OWNER, "conversation": value})
    for value in (None, -(1 << 63)):  # no value is 0; the least number is one, and no conversation
        ask(404, "history", {"user": OWNER, "conversation": value, "limit": None})

    # open
    opened = ask(200, "open", {"user": OWNER, "members": [OWNER, GUEST]})
    conversation = opened["conversation"]["id"]
    other = ask(200, "open", {"user": OWNER, "members": [THIRD, OWNER]})["conversation"]["id"]
    for status, members in (
        (400, None), (400, [OWNER]), (400, [OWNER, GUEST, THIRD]), (400, [GUEST, GUEST]),
        (400, [GUEST, THIRD]), (400, [OWNER, ""]), (400, [OWNER, "a\nb"]),
        (400, [OWNER, "x" * 255]), (200, [OWNER, "x" * 254]), (200, [GUEST, OWNER]),
    ):
        ask(status, "open", {"user": OWNER, "members": members})
    # The acting user twice: their notes, a conversation of that user alone, the same one
    # each time, which nobody else reads and in which nothing is unread.
    notes = ask(200, "open", {"user": OWNER, "members": [OWNER, OWNER]})["conversation"]
    assert (notes["kind"], notes["members"]) == ("note", [OWNER]) and notes["id"] != conversation
    assert ask(200, "open", {"user": OWNER, "members": [OWNER, OWNER]})["conversation"] == notes
    ask(403, "history", {"user": GUEST, "conversation": notes["id"]})
    listed = ask(200, "list", {"user": OWNER})["conversations"]
    assert [
        (entry["kind"], entry["members"], entry["unread"]) for entry in listed
        if entry["id"] == notes["id"]
    ] == [("note", [OWNER], 0)]

    # list
    for status, user in ((400, ""), (400, "x" * 255), (400, "a\x7fb"), (200, "x" * 254)):
        ask(status, "list", {"user": user})

    # history: the limit and before, then the conversation, then the thread
    paging = {"user": OWNER, "conversation": conversation}
    nowhere = {"conversation": MISSING}
    for status, more in (
        (400, {**nowhere, "limit": 0}), (400, {**nowhere, "limit": 101}),
        (400, {**nowhere, "before": -1}), (400, {**nowhere, "user": ""}), (404, nowhere),
        (403, {"user": THIRD}), (404, {"thread": MISSING}), (200, {"limit": 1}),
        (200, {"limit": 100, "before": 1}),
    ):
        ask(status, "history", {**paging, **more})

    # send: the conversation, the sizes, the text, the previews; then a client id that
    # was used is the message of then; then the thread, then each file
    saying = {"user": OWNER, "conversation": conversation, "text": "hello"}
    first = ask(200, "send", {**saying, "client_id": "c-1"})["message"]["id"]
    reply = ask(200, "send", {**saying, "thread": first})["message"]["id"]
    apart = ask(200, "send", {**saying, "conversation": other})["message"]["id"]
    preview = {"url": "https://example.org/", "title": "A page"}
    for status, more in (
        (400, {"user": ""}), (404, {"conversation": MISSING}), (403, {"user": THIRD}),
        (400, {"files": [MISSING] * 11}), (400, {"client_id": "x" * 257}),
        (200, {"client_id": "x" * 256}), (400, {"text": ""}), (400, {"text": "\u00e9" * 40_001}),
        (200, {"text": "\u00e9" * 40_000}), (400, {"previews": [preview] * 6}),
        (200, {"previews": [preview] * 5}), (400, {"previews": [{"url": 1}]}),
        (200, {"previews": [{"title": "x" * PREVIEW_ROOM}]}),
        (400, {"previews": [{"title": "x" * (PREVIEW_ROOM + 1)}]}),
        (400, {"previews": [{"title": "\u2028" * (PREVIEW_ROOM // 6 + 1)}]}),  # 6 bytes each
        (400, {"client_id": "c-1", "text": ""}),
        (200, {"client_id": "c-1", "thread": MISSING, "files": [MISSING]}),
        (404, {"thread": MISSING}), (404, {"thread": reply}), (404, {"thread": apart}),
        (404, {"thread": MISSING, "files": [MISSING]}),
    ):
        ask(status, "send", {**saying, **more})
    for status, thread in ((404, reply), (404, apart), (200, first)):
        ask(status, "history", {**paging, "thread": thread})

    # receiveUpload and startUpload: the query and its conversation, the size, the
    # conversation's member, the name and the type, the meta, the quota
    filing = {"conversation": conversation, "user": OWNER, "name": "notes.txt"}
    for status, more in (
        (400, {"conversation": "x"}), (400, {"conversation": 0}), (400, {"conversation": -1}),
        (400, {"conversation": (1 << 62) + 1}), (400, {"user": ""}),
        (404, {"conversation": MISSING}), (403, {"user": THIRD}), (400, {"name": ""}),
        (400, {"name": "x" * 256}), (400, {"name": "a\nb"}), (400, {"type": "x" * 256}),
        (400, {"meta": "x"}), (400, {"meta": "[]"}), (400, {"meta": "null"}),
        (400, {"meta": '{"a": NaN}'}), (400, {"meta": json.dumps({"x": "x" * 2040})}),
        (200, {"meta": json.dumps({"x": "x" * 2039})}),
        (200, {"name": "x" * 255, "type": "x" * 255}), (200, {"type": "", "meta": ""}),
    ):
        ask(status, upload_of(**{**filing, **more}), b"data")
    for status, target in (
        (400, "files?conversation=%zz"), (400, f"files?conversation={conversation};user={OWNER}"),
        (404, upload_of(user=OWNER, name="notes.txt")),  # no conversation is conversation 0
        (200, upload_of(**filing) + "&conversation=x&name="),  # of two values the first counts
    ):
        ask(status, target, b"data")
    mine = ask(200, upload_of(**filing), b"mine")["file"]["id"]
    theirs = ask(200, upload_of(**{**filing, "user": GUEST}), b"theirs")["file"]["id"]
    elsewhere = ask(200, upload_of(**{**filing, "conversation": other}), b"there")["file"]["id"]
    full = bytes(1 << 20)
    for status, more, data in (
        (413, {"conversation": MISSING}, full + b"x"), (200, {}, b""), (200, {}, full),
        (400, {"name": ""}, full), (507, {}, full),
    ):
        ask(status, upload_of(**{**filing, **more}), data)

    # attach: a file that is not there, then one that is not the sender's to attach
    attaching = {**saying, "text": "see"}
    for status, files in (
        (404, [MISSING]), (400, [theirs]), (400, [elsewhere]), (400, [mine, mine]),
        (404, [mine, MISSING]), (400, [theirs, MISSING]),
    ):
        ask(status, "send", {**attaching, "files": files})
    carrier = ask(200, "send", {**attaching, "files": [mine]})["message"]["id"]
    ask(400, "send", {**attaching, "files": [mine]})

    # handleChatDownload and file: no body, the id and the query, the file, the
    # conversation's member, and for a file that no message carries its uploader
    for status, target in (
        (400, "files/x"), (400, f"files/{1 << 63}"), (400, f"files/{mine}?user=%zz"),
        (404, f"files/{MISSING}"), (400, f"files/{theirs}"), (403, f"files/{theirs}?user={THIRD}"),
        (404, f"files/{theirs}?user={OWNER}"), (200, f"files/{theirs}?user={GUEST}"),
        (200, f"files/{mine}?user={GUEST}"),
    ):
        ask(status, target)
    ask(400, f"files/{mine}?user={OWNER}", b"body")

    # edit: the message, its conversation's member, its sender, deleted or not, the change
    editing = {"user": OWNER, "message": first, "text": "hello!"}
    for status, more in (
        (404, {"message": MISSING, "user": ""}), (400, {"user": ""}), (403, {"user": THIRD}),
        (403, {"user": GUEST}), (400, {"text": None}), (400, {"text": 5}),
        (400, {"text": "\u00e9" * 40_001}), (400, {"text": ""}),
        (400, {"previews": [preview] * 6}), (200, {}), (200, {}),
        (200, {"text": None, "previews": []}), (200, {"message": carrier, "text": ""}),
    ):
        ask(status, "edit", {**editing, **more})

    # remove, and what is left of a deleted message
    removing = {"user": OWNER, "message": carrier}
    for status, more in (
        (404, {"message": MISSING}), (400, {"user": ""}), (403, {"user": THIRD}),
        (403, {"user": GUEST}), (200, {}), (200, {}),
    ):
        ask(status, "delete", {**removing, **more})
    ask(404, f"files/{mine}?user={OWNER}")
    for status, more in ((403, {"user": GUEST}), (409, {}), (409, {"text": None})):
        ask(status, "edit", {**editing, "message": carrier, **more})

    # react: the message and its conversation's member, the emoji, deleted or not, 50 emoji
    reacting = {"user": OWNER, "message": first, "emoji": "\U0001f44d", "on": True}
    for status, more in (
        (404, {"message": MISSING}), (403, {"user": THIRD}), (400, {"emoji": ""}),
        (400, {"emoji": "x" * 65}), (400, {"emoji": "\x07"}), (400, {"on": 1}),
        (200, {"emoji": "x" * 64}), (200, {}), (200, {}), (200, {"on": False}),
        (200, {"on": False}), (409, {"message": carrier}),
        (400, {"message": carrier, "emoji": ""}), (200, {"message": carrier, "on": False}),
    ):
        ask(status, "react", {**reacting, **more})
    for count in range(50):
        ask(200, "react", {**reacting, "message": reply, "emoji": f"e-{count}"})
    ask(400, "react", {**reacting, "message": reply, "emoji": "e-50"})
    ask(200, "react", {**reacting, "message": reply, "emoji": "e-49", "user": GUEST})

    # markRead: the conversation's member, then a message of that conversation
    reading = {"user": OWNER, "conversation": conversation, "message": first}
    for status, more in (
        (400, {"user": ""}), (404, {"conversation": MISSING}), (403, {"user": THIRD}),
        (404, {"message": MISSING}), (404, {"message": apart}), (200, {}), (200, {}),
        (200, {"message": None}),
    ):
        ask(status, "read", {**reading, **more})

    # handleChatEvents: no body, the query, after from -1 and wait up to 25
    for status, target in (
        (400, "events?after=-2"), (400, "events?after=x"), (400, f"events?after={(1 << 62) + 1}"),
        (400, "events?wait=26"), (400, "events?wait=-1"), (400, "events?after=%zz"),
        (400, "events?after=1;wait=0"), (200, "events"), (200, "events?after=-1"),
        (200, f"events?after={1 << 62}&wait=25"), (200, "events?after=%2B1&wait=0&after=x"),
    ):
        ask(status, target)
    ask(400, "events", b"body")

    # What changed a message left one event about it and raised its rev by one, a reply
    # its root's as well; what changed nothing left no event.
    told = ask(200, "events")["events"]
    about = collections.Counter(event["message"]["id"] for event in told if "message" in event)
    for event in told:
        assert "message" not in event or event["message"]["rev"] == about[event["message"]["id"]]
    kinds = [(kind, len(list(run))) for kind, run in itertools.groupby(e["type"] for e in told)]
    assert kinds == [
        ("message", 2), ("edit", 1), ("message", 6), ("edit", 2), ("delete", 1), ("react", 54),
        ("read", 2),
    ]


class TestStandInAgainstReal:
    """The stand-in answers each request of :func:`refusals` with the status of the real one."""

    def test_the_stand_in_refuses_what_the_list_says(self) -> None:
        """The stand-in of the chat tests, with the limits the real one is started with."""
        relay = ChatRelay()
        relay.limits["file_bytes"], relay.quota = 1 << 20, 2 << 20
        threading.Thread(target=relay.serve_forever, daemon=True).start()
        try:
            refusals(Machine(relay.url, TOKEN).ask)
        finally:
            relay.shutdown()
            relay.server_close()

    def test_the_real_tunnel_server_refuses_what_the_list_says(
        self, relay_binary: Path, tmp_path: Path,
    ) -> None:
        """``kiss-relay server``, built from this tree, at a port of loopback that is free."""
        real = RealRelay(relay_binary, tmp_path)
        try:
            real.start(quota_mb=2)
            refusals(Machine(real.url, real.token).ask)
        finally:
            real.stop()
