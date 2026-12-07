# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E: the chat between the users of a machine, from a page to the tunnel server and back.

The daemon is a real ``RemoteAccessServer`` (``users_harness``), the pages are
real websockets of one to three users, and the tunnel server is
``chat_relay.ChatRelay``: its chat routes on a real socket, with a store in
memory.  ``test_user_chat_real_relay`` runs the same bridge against the Go
binary.  Another machine of the owner's account is a second daemon in a
process of its own (``remote_daemon``), signed in to the same tunnel server.

Not covered, because nothing but a test double reaches it: nothing.  The one
thing that depends on the machine is a request that gets no deadline because
the daemon cannot start one more thread; it fails as every request that
cannot be made does, through the same ``except``.
"""

from __future__ import annotations

import asyncio
import base64
import gc
import json
import logging
import threading
import time
from typing import Any

import pytest

from kiss.core.user_config import load_config
from kiss.server import link_preview, user_chat
from kiss.tests.remote_daemon import start_remote_daemon
from kiss.tests.server.chat_relay import TOKEN, ChatRelay
from kiss.tests.server.conftest import sign_in
from kiss.tests.server.test_link_preview import Pages, html, loopback
from kiss.tests.server.test_visitor_login import PASSWORD
from kiss.tests.server.users_harness import EVENT_SECONDS, GUEST, OWNER, Page, UsersCase

THIRD = "third@example.net"
"""A second user the owner lets sign in, who is in no conversation of the other two."""
FAR, FAR_TOO, FAR_NEW = "far@example.net", "far-too@example.net", "far-new@example.net"
"""Users of another machine of the owner's account, who never signed in to this one."""
ELSEWHERE = "somebody@elsewhere.example"
"""The owner of another account of the tunnel server."""
LIMITS = {"fileBytes": 26_214_400, "textChars": 40_000, "filesPerMessage": 10}
"""The tunnel server's limits, as a page is told them."""
MARK = "the mark"
"""No user: a page that asks for the chat with it is refused, which marks a point in
its events."""
POLL_SECONDS = 1
"""How long the stand-in holds a request for events back in the tests of the stream's end."""
STREAM = "user-chat-events"
"""The name of the thread that reads the event stream."""


def padded(size: int) -> bytes:
    """Return an answer to ``/v1/chat/list`` of exactly *size* bytes: no conversation."""
    start = b'{"conversations": [], "padding": "'
    return start + b"x" * (size - len(start) - 2) + b'"}'


class ChatCase(UsersCase):
    """A daemon signed in to a stand-in tunnel server that has the chat routes."""

    relay: ChatRelay

    @pytest.fixture(autouse=True)
    def _patching(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Keep the fixture that changes a constant of the bridge for one test."""
        self.monkeypatch = monkeypatch

    def make_relay(self) -> ChatRelay:
        """Return the stand-in tunnel server: the visitor API and the chat routes."""
        return ChatRelay()

    async def users(self, *guests: str) -> list[Page]:
        """Open a page of the owner, let *guests* sign in and open a page of each.

        Returns:
            The owner's page, then the pages of *guests* in their order.
        """
        owner = await self.open_page(PASSWORD)
        await owner.send("setAllowedUsers", emails=list(guests))
        await owner.event("tunnelStatus", allowedUsers=sorted(guests))
        pages = [owner]
        for number, guest in enumerate(guests):
            answer = await self.sign_in_as(guest)
            self.assertEqual(answer["status"], "ok", answer)
            pages.append(await self.open_page(answer["password"], f"203.0.113.{50 + number}"))
        return pages

    async def opened(self, page: Page, peer: str) -> dict[str, Any]:
        """Open the chat of *page* with *peer*; return the ``userChatOpened`` answer."""
        await page.send("userChatOpen", peer=peer)
        return await page.event("userChatOpened", peer=peer)

    async def sent(
        self, page: Page, conversation: int, text: str, told: bool = True, **more: Any,
    ) -> dict[str, Any]:
        """Send a message as *page*; return the message of the ``userChatSent`` answer.

        The page is told the message as an event of the conversation as
        well, before the answer or after it, as the two come from two
        requests to the tunnel server; that event is read here too.

        Args:
            page: The page that sends.
            conversation: The conversation it sends to.
            text: The text of the message.
            told: Whether the event is to come: not for a message that is
                sent again under the client id of one that was stored.
            more: Further fields of the command (``files``, ``thread``, ``clientId``).
        """
        await page.send("userChatSend", conversation=conversation, text=text, **more)
        answered: list[dict[str, Any]] = []
        events: list[dict[str, Any]] = []
        async with asyncio.timeout(EVENT_SECONDS):
            while not answered or (told and answered[0] not in events):
                event = json.loads(await page.socket.recv())
                if event["type"] == "userChatSent":
                    answered.append(event["message"])
                elif event["type"] == "userChatEvent" and event["kind"] == "message":
                    events.append(event["message"])
        return answered[0]

    def error(self, command: str, code: str, text: str = "", **named: Any) -> dict[str, Any]:
        """Return the ``userChatError`` of *code* that answers *command*, which failed.

        *named* is what the error repeats of the command, to name what failed.
        """
        return {
            "type": "userChatError", "text": text or user_chat.TEXTS[code], "code": code,
            "command": command, **named,
        }

    async def chat_events(self, page: Page) -> list[dict[str, Any]]:
        """Return the ``userChat*`` events *page* was sent up to now, in order.

        The page asks for the chat with :data:`MARK`; what came before the
        refusal of that, which follows the answers of all it sent
        before, is what it was sent until then.
        """
        await page.send("userChatOpen", peer=MARK)
        events: list[dict[str, Any]] = []
        async with asyncio.timeout(EVENT_SECONDS):
            while True:
                event = json.loads(await page.socket.recv())
                event.pop("ts", None)
                if event.get("peer") == MARK:
                    return events
                if event["type"].startswith("userChat"):
                    events.append(event)

    async def requests(self, route: str, count: int) -> list[Any]:
        """Wait until the tunnel server was asked *count* times for *route*.

        Returns:
            What each request for *route* carried (``ChatRelay.carried``).
        """
        async with asyncio.timeout(EVENT_SECONDS):
            while len(self.relay.carried(route)) < count:
                await asyncio.sleep(0.02)
        return self.relay.carried(route)

    async def stream_ended(self) -> None:
        """Wait until no thread reads the event stream any more."""
        async with asyncio.timeout(EVENT_SECONDS):
            while any(thread.name == STREAM for thread in threading.enumerate()):
                await asyncio.sleep(0.02)

    def save_login(self, token: str) -> None:
        """Sign the machine in again, as the same account: the tunnel server gave it *token*."""
        saved = {"relay": self.relay.url, "name": "box", "email": OWNER, "token": token}
        (self.home / "relay" / "credentials.json").write_text(json.dumps(saved))

    async def chunk(
        self, page: Page, conversation: Any, upload_id: str, seq: int, data: Any,
        last: bool = False, **described: Any,
    ) -> None:
        """Send one chunk of an upload of *page*: *data*, as base64 when it is bytes.

        Args:
            page: The page that uploads.
            conversation: The conversation the file is for.
            upload_id: The id the page gave the upload.
            seq: The number of the chunk.
            data: Its bytes, or what a broken page sends instead of base64.
            last: Whether it is the last chunk.
            described: What differs from a text file of ten bytes
                (``name``, ``mime``, ``size``, ``meta``).
        """
        fields = {"name": "notes.txt", "mime": "text/plain", "size": 10, **described}
        if isinstance(data, bytes):
            data = base64.b64encode(data).decode()
        await page.send(
            "userChatUpload", conversation=conversation, uploadId=upload_id, seq=seq, data=data,
            last=last, **fields,
        )

    async def acked(self, page: Page, upload_id: str, seq: int) -> None:
        """Check that the next ack *page* is sent is that of chunk *seq* of *upload_id*."""
        self.assertEqual(
            await page.event("userChatUploadAck"),
            {"type": "userChatUploadAck", "uploadId": upload_id, "seq": seq},
        )

    async def upload(
        self, page: Page, conversation: int, data: bytes, upload_id: str = "u-1", **described: Any,
    ) -> dict[str, Any]:
        """Upload *data* as *page* in chunks, each acknowledged; return the file it became."""
        size = user_chat.CHUNK_BYTES
        chunks = [data[at:at + size] for at in range(0, len(data), size)] or [b""]
        for seq, chunk in enumerate(chunks):
            await self.chunk(
                page, conversation, upload_id, seq, chunk, seq == len(chunks) - 1,
                **{"size": len(data), **described},
            )
            await self.acked(page, upload_id, seq)
        uploaded = await page.event("userChatUploaded")
        self.assertEqual(uploaded["uploadId"], upload_id)
        return dict(uploaded["file"])

    async def download(self, page: Page, conversation: int, file: int) -> list[bytes]:
        """Download the file *file* as *page*; return its chunks, which came in order."""
        await page.send("userChatDownload", conversation=conversation, file=file)
        chunks: list[bytes] = []
        while True:
            event = await page.event("userChatFile")
            self.assertEqual((event["file"], event["seq"]), (file, len(chunks)))
            chunks.append(base64.b64decode(event["data"]))
            if event["last"]:
                return chunks


class TestUserChat(ChatCase):
    """Two users of one machine chat; a third one is not told."""

    async def test_two_users_chat_and_a_third_is_not_told(self) -> None:
        """Open, send, thread, edit, react, read, type, list, delete: each reaches who it must."""
        self.caplog.set_level(logging.DEBUG)
        owner, guest, third = await self.users(GUEST, THIRD)
        second = await self.open_page(PASSWORD, "203.0.113.10")  # another page of the owner
        opened = await self.opened(owner, GUEST)
        conversation = opened["conversation"]
        members = [GUEST, OWNER]
        self.assertEqual(opened, {
            "type": "userChatOpened", "peer": GUEST, "conversation": conversation,
            "members": members, "messages": [], "more": False,
            "read": {GUEST: 0, OWNER: 0}, "limits": LIMITS,
        })
        # The peer is found however the page writes the address, and named as it wrote it.
        again = await self.opened(guest, OWNER.upper())
        self.assertEqual((again["conversation"], again["peer"]), (conversation, OWNER.upper()))

        # A message is answered to its sender and told to every page of both members.
        first = await self.sent(owner, conversation, "hello", files=[], thread=0, clientId="c-1")
        self.assertEqual(
            (first["sender"], first["text"], first["client_id"], first["rev"]),
            (OWNER, "hello", "c-1", 1),
        )
        told = {
            "type": "userChatEvent", "conversation": conversation, "members": members,
            "kind": "message", "message": first,
        }
        for page in (second, guest):  # and the sender's own page (see ``sent``)
            self.assertEqual(await page.event("userChatEvent"), told)
        # Sent again under the same client id (a page that reconnected), it is the same one.
        again = await self.sent(owner, conversation, "hello", told=False, clientId="c-1")
        self.assertEqual(again["id"], first["id"])

        # A reply in its thread: every page is told the reply and then its root, which
        # counts it.  Each change of a message raises its ``rev``, which is passed on.
        await guest.send(
            "userChatSend", conversation=conversation, text="hi \U0001f44b", thread=first["id"],
        )
        reply = (await guest.event("userChatEvent", kind="message"))["message"]
        self.assertEqual(
            (reply["sender"], reply["text"], reply["thread"], reply["rev"]),
            (GUEST, "hi \U0001f44b", first["id"], 1),
        )
        counted = {**first, "replies": 1, "last_reply": reply["ts"], "rev": 2}
        self.assertEqual((await guest.event("userChatEvent", kind="edit"))["message"], counted)
        for page in (owner, second):
            self.assertEqual((await page.event("userChatEvent", kind="message"))["message"], reply)
            self.assertEqual((await page.event("userChatEvent", kind="edit"))["message"], counted)
        # A reaction and a read mark of the guest; a read mark changes no message.
        await guest.send(
            "userChatReact", conversation=conversation, message=first["id"], emoji="\U0001f44d",
            on=True,
        )
        await guest.send("userChatRead", conversation=conversation, message=reply["id"])
        reacted = await owner.event("userChatEvent")
        self.assertEqual((reacted["kind"], reacted["message"]["rev"]), ("react", 3))
        read = await owner.event("userChatEvent", kind="read")
        self.assertEqual(read["read"], {"user": GUEST, "message": reply["id"]})
        self.assertNotIn("message", read)

        # The owner edits the first message, and reads the thread and the list.
        await owner.send(
            "userChatEdit", conversation=conversation, message=first["id"], text="hello!",
        )
        edited = (await guest.event("userChatEvent", kind="edit"))["message"]
        self.assertEqual((edited["text"], edited["replies"], edited["rev"]), ("hello!", 1, 4))
        self.assertEqual(edited["reactions"], [{"emoji": "\U0001f44d", "users": [GUEST]}])
        await owner.send("userChatHistory", conversation=conversation, before=0, thread=first["id"])
        thread = await owner.event("userChatHistory")
        self.assertEqual(
            [message["id"] for message in thread.pop("messages")], [first["id"], reply["id"]],
        )
        self.assertEqual(thread, {
            "type": "userChatHistory", "conversation": conversation, "thread": first["id"],
            "before": 0, "more": False, "read": {GUEST: reply["id"], OWNER: 0},
        })
        await owner.send("userChatList")
        listed = await owner.event("userChatConversations")
        self.assertEqual(listed["conversations"], [{
            "conversation": conversation, "peer": GUEST, "unread": 1,
            "last": {**reply, "text": "hi \U0001f44b"},
        }])
        await guest.send("userChatList")
        listed = await guest.event("userChatConversations")
        self.assertEqual(
            [(entry["peer"], entry["unread"]) for entry in listed["conversations"]], [(OWNER, 0)],
        )

        # Typing is told to the pages of the other member only, and stored nowhere.
        await guest.send("userChatTyping", conversation=conversation)
        typing = {"type": "userChatTyping", "conversation": conversation, "user": GUEST}
        for page in (owner, second):
            self.assertEqual(await page.event("userChatTyping"), typing)

        # The reply is deleted: every page is told so, and then that its root counts it no more.
        await guest.send("userChatDelete", conversation=conversation, message=reply["id"])
        for page in (owner, second, guest):
            gone = (await page.event("userChatEvent", kind="delete"))["message"]
            self.assertEqual((gone["id"], gone["text"], gone["rev"]), (reply["id"], "", 2))
            root = (await page.event("userChatEvent", kind="edit"))["message"]
            self.assertEqual(
                (root["id"], root["replies"], root["last_reply"], root["rev"]),
                (first["id"], 0, 0, 5),
            )
        # Deleted, the message is a tombstone for everyone.
        await owner.send("userChatDelete", conversation=conversation, message=first["id"])
        gone = (await guest.event("userChatEvent", kind="delete"))["message"]
        self.assertEqual(
            (gone["id"], gone["text"], gone["reactions"], gone["rev"]), (first["id"], "", [], 6),
        )
        self.assertGreater(gone["deleted"], 0)
        # A page is told a message as the tunnel server has it, ``rev`` and all.
        self.assertEqual(gone, self.relay.messages[first["id"]])

        # The guest was sent no typing notice of their own, and the third user nothing.
        self.assertNotIn("userChatTyping", [e["type"] for e in await self.chat_events(guest)])
        self.assertEqual(await self.chat_events(third), [])
        # Every request carried the machine's token, each as the user of its page.
        self.assertEqual({bearer for _, bearer, _ in self.relay.requests}, {f"Bearer {TOKEN}"})
        self.assertEqual(
            [body["user"] for body in self.relay.carried("send")], [OWNER, OWNER, GUEST],
        )
        self.assertEqual({route for route, _, _ in self.relay.requests}, {
            "open", "history", "send", "react", "read", "edit", "list", "delete", "events",
        })
        self.assertNotIn(TOKEN, self.caplog.text)

    async def test_typing_in_a_conversation_the_daemon_has_not_opened(self) -> None:
        """Who is in a conversation made elsewhere is asked once; the others are told."""
        self.caplog.set_level(logging.DEBUG)
        owner, guest, _ = await self.users(GUEST, THIRD)
        # Made by another machine of the account, which shares the workspace.
        made = json.dumps({"user": GUEST, "members": [GUEST, OWNER]}).encode()
        _, answer = self.relay.answer("open", "open", "", made, f"Bearer {TOKEN}")
        conversation = answer["conversation"]["id"]
        for _ in range(2):
            await owner.send("userChatTyping", conversation=conversation)
            self.assertEqual(await guest.event("userChatTyping"), {
                "type": "userChatTyping", "conversation": conversation, "user": OWNER,
            })
        self.assertEqual(self.relay.carried("list"), [{"user": OWNER}])
        # The events are read from the owner's first command on, which its page is told.
        await owner.event("userChatResync")

        # A notice that cannot be passed on is not answered, as nobody could act on that: no
        # such conversation, a chat of two others, ids that are none, no tunnel server.
        other = (await self.opened(guest, THIRD))["conversation"]
        self.relay.scripted["list"] = [(200, {"conversations": []}), (500, {"error": "down"})]
        for nowhere in (conversation + 50, other, "1", -1, 1.5, True, conversation + 51):
            await owner.send("userChatTyping", conversation=nowhere)
        self.assertEqual(await self.chat_events(owner), [])
        said = [
            record.getMessage() for record in self.caplog.records
            if "typing notice" in record.getMessage()
        ]
        self.assertEqual(said, [
            f"User chat: a typing notice was not passed on ({code})"
            for code in ("not_found", "forbidden", *["invalid"] * 4, "unavailable")
        ])

        # Only a conversation of the user and one other, and the user's own notes, are
        # listed as chats; the notes are the chat with oneself.
        self.relay.scripted["list"] = [(200, {"conversations": [
            {"id": 90, "kind": "group", "members": [OWNER, GUEST, THIRD]},
            {"id": 91, "kind": "dm", "members": [GUEST, THIRD], "unread": 4},
            {"id": 92, "kind": "dm", "members": [OWNER, THIRD]},
            {"id": 93, "kind": "note", "members": [GUEST]},
            {"id": 94, "kind": "note", "members": [OWNER]},
            {"id": 95, "kind": "note", "members": [OWNER, THIRD]},
        ]})]
        await owner.send("userChatList")
        self.assertEqual((await owner.event("userChatConversations"))["conversations"], [
            {"conversation": 92, "peer": THIRD, "unread": 0, "last": None},
            {"conversation": 94, "peer": OWNER, "unread": 0, "last": None},
        ])

    async def test_a_user_keeps_notes_in_a_chat_with_themself(self) -> None:
        """The chat with oneself is a conversation of one: all of a chat, and nobody else's."""
        owner, guest = await self.users(GUEST)
        second = await self.open_page(PASSWORD, "203.0.113.10")  # another page of the owner
        opened = await self.opened(owner, OWNER)
        await self.requests("events", 2)  # the second waits for something to be written
        notes = opened["conversation"]
        self.assertEqual(opened, {
            "type": "userChatOpened", "peer": OWNER, "conversation": notes, "members": [OWNER],
            "messages": [], "more": False, "read": {OWNER: 0}, "limits": LIMITS,
        })
        # The same ones however the address is written, apart from the chat with another
        # user; each user has their own.
        self.assertEqual((await self.opened(second, OWNER.upper()))["conversation"], notes)
        chat = (await self.opened(owner, GUEST))["conversation"]
        theirs = (await self.opened(guest, GUEST))["conversation"]
        self.assertEqual(len({notes, chat, theirs}), 3)

        # A note, a reply with a file, an edit, a reaction, a read mark and a delete: the
        # user's other page is told each, as in any chat.
        note = await self.sent(owner, notes, "buy milk", clientId="n-1")
        self.assertEqual((await second.event("userChatEvent", kind="message"))["message"], note)
        file = await self.upload(owner, notes, b"eggs", name="list.txt")
        reply = await self.sent(owner, notes, "", files=[file["id"]], thread=note["id"])
        self.assertEqual(reply["files"], [file])
        for kind in ("message", "edit"):  # the reply, and its root, which counts it
            await second.event("userChatEvent", kind=kind)
        self.assertEqual(b"".join(await self.download(second, notes, file["id"])), b"eggs")
        named = {"conversation": notes, "message": note["id"]}
        await owner.send("userChatEdit", **named, text="buy oat milk")
        await owner.send("userChatReact", **named, emoji="\u2705", on=True)
        await owner.send("userChatRead", conversation=notes, message=reply["id"])
        await owner.send("userChatDelete", conversation=notes, message=reply["id"])
        await owner.send("userChatTyping", conversation=notes)
        await owner.event("userChatEvent", kind="delete")
        kept = (await owner.event("userChatEvent", kind="edit"))["message"]
        self.assertEqual(
            (kept["id"], kept["text"], kept["replies"], kept["reactions"]),
            (note["id"], "buy oat milk", 0, [{"emoji": "\u2705", "users": [OWNER]}]),
        )
        # Listed as the chat with oneself, the newest first, in which nothing is ever unread.
        await owner.send("userChatList")
        listed = (await owner.event("userChatConversations"))["conversations"]
        self.assertEqual(listed, [
            {"conversation": notes, "peer": OWNER, "unread": 0, "last": kept},
            {"conversation": chat, "peer": GUEST, "unread": 0, "last": None},
        ])
        # The other page was told all of it and no typing: nobody else is there to be told.
        told = await self.chat_events(second)
        self.assertEqual(
            [(event["type"], event["kind"], event["members"]) for event in told],
            [("userChatEvent", kind, [OWNER]) for kind in (
                "edit", "react", "read", "delete", "edit",
            )],
        )
        self.assertEqual(told[2]["read"], {"user": OWNER, "message": reply["id"]})
        self.assertEqual(told[-1]["message"], kept)

        # Nobody else reads them, writes in them or is told of them.
        await guest.send("userChatTyping", conversation=notes)
        await guest.send("userChatHistory", conversation=notes)
        self.assertEqual(await guest.event("userChatError"), self.error(
            "userChatHistory", "forbidden", conversation=notes, thread=0, before=0,
        ))
        await guest.send("userChatSend", conversation=notes, text="hello?")
        self.assertEqual(
            await guest.event("userChatError"),
            self.error("userChatSend", "forbidden", conversation=notes),
        )
        for page in (guest, second, owner):
            self.assertEqual(await self.chat_events(page), [])
        self.assertEqual([body["members"] for body in self.relay.carried("open")], [
            [OWNER, OWNER], [OWNER, OWNER], [OWNER, GUEST], [GUEST, GUEST],
        ])


class TestRefusals(ChatCase):
    """What cannot be done says why, by a code and in the daemon's own words."""

    async def test_what_is_refused_is_told_by_its_code(self) -> None:
        """Each refusal of the tunnel server, and each answer that is none, has its code."""
        owner, guest, third = await self.users(GUEST, THIRD)
        conversation = (await self.opened(owner, GUEST))["conversation"]
        message = (await self.sent(owner, conversation, "one"))["id"]
        named = {"conversation": conversation, "message": message}

        # Not allowed: by the daemon (who can be chatted with) and by the tunnel server.
        for peer in ("nobody@example.com", 7):
            await owner.send("userChatOpen", peer=peer)
            self.assertEqual(
                await owner.event("userChatError"),
                self.error("userChatOpen", "forbidden", user_chat.NOT_A_USER, peer=peer),
            )
        # A tunnel server from before the notes takes them for a malformed request, which is
        # told as what it is; whatever else fails is told as it is for any chat.
        old = (400, {"error": "members must be two different users"})
        for peer, refusal, code, text in (
            (OWNER, old, "unavailable", user_chat.NO_NOTES),
            (OWNER, (500, {"error": "down"}), "unavailable", ""),
            (GUEST, old, "invalid", ""),
        ):
            self.relay.scripted["open"] = [refusal]
            await owner.send("userChatOpen", peer=peer)
            self.assertEqual(
                await owner.event("userChatError"),
                self.error("userChatOpen", code, text, peer=peer),
            )
        await guest.send("userChatEdit", **named, text="mine now")
        self.assertEqual(
            await guest.event("userChatError"), self.error("userChatEdit", "forbidden", **named),
        )
        await third.send("userChatSend", conversation=conversation, text="hello?", clientId="c-3")
        self.assertEqual(
            await third.event("userChatError"),
            self.error("userChatSend", "forbidden", conversation=conversation, clientId="c-3"),
        )

        # Not there: a conversation, a thread, a message, a file to attach.  The error of a
        # request for messages says which request it was, by its thread and where it began.
        await owner.send("userChatHistory", conversation=conversation + 100)
        self.assertEqual(await owner.event("userChatError"), self.error(
            "userChatHistory", "not_found", conversation=conversation + 100, thread=0, before=0,
        ))
        await owner.send(
            "userChatHistory", conversation=conversation, thread=message + 100, before=9,
        )
        self.assertEqual(await owner.event("userChatError"), self.error(
            "userChatHistory", "not_found", conversation=conversation, thread=message + 100,
            before=9,
        ))
        await owner.send("userChatDelete", conversation=conversation, message=message + 100)
        self.assertEqual(await owner.event("userChatError"), self.error(
            "userChatDelete", "not_found", conversation=conversation, message=message + 100,
        ))
        await owner.send(
            "userChatSend", conversation=conversation, text="see", files=[message + 100],
        )
        self.assertEqual(
            await owner.event("userChatError"),
            self.error("userChatSend", "not_found", conversation=conversation),
        )

        # Not accepted: a message without text and files, a change of a deleted message.
        await owner.send("userChatSend", conversation=conversation, text="")
        self.assertEqual(
            await owner.event("userChatError"),
            self.error("userChatSend", "invalid", conversation=conversation),
        )
        await owner.send("userChatDelete", **named)
        await owner.send("userChatEdit", **named, text="again")
        self.assertEqual(
            await owner.event("userChatError"),
            self.error("userChatEdit", "invalid", user_chat.DELETED, **named),
        )
        await guest.send("userChatReact", **named, emoji="\U0001f44d", on=True)
        self.assertEqual(
            await guest.event("userChatError"),
            self.error("userChatReact", "invalid", user_chat.DELETED, **named),
        )

        # Too many requests.
        self.relay.scripted["read"] = [(429, {"error": "slow down"})]
        await owner.send("userChatRead", **named)
        self.assertEqual(
            await owner.event("userChatError"), self.error("userChatRead", "rate", **named),
        )

        # A command that lacks a field is refused before the bridge, as any command is.
        await owner.send("userChatOpen")
        await owner.event("error")

        # An answer as long as the daemon reads one at most is understood; a byte more is not.
        self.relay.scripted["list"] = [(200, padded(user_chat.ANSWER_MAX_BYTES))]
        await owner.send("userChatList")
        self.assertEqual((await owner.event("userChatConversations"))["conversations"], [])
        self.relay.scripted["list"] = [(200, padded(user_chat.ANSWER_MAX_BYTES + 1))]
        await owner.send("userChatList")
        self.assertEqual(
            await owner.event("userChatError"), self.error("userChatList", "unavailable"),
        )

        # A tunnel server without the chat, one that fails, and answers that are none;
        # the last one never ends, and is cut off when the request's time is up: half
        # way between two of its bytes, which come a second apart, so that it is the
        # request's time that ends it and never the wait for its next byte.
        self.monkeypatch.setattr(user_chat, "RELAY_TIMEOUT_SECONDS", 1.5)
        self.relay.drip_release.clear()
        no_answers: list[tuple[Any, str]] = [
            ((404, b"404 page not found\n"), user_chat.NO_CHAT),  # an older tunnel server
            ((405, b""), user_chat.NO_CHAT),
            ((500, {"error": "the disk is on fire"}), ""),
            ((302, b""), ""),
            ((200, b"<html>not the tunnel server</html>"), ""),
            ((200, b"[" * 2000), ""),
            ((200, []), ""),
            ((200, {"conversations": {}}), ""),
            ((200, {"conversations": [7]}), ""),
            ((200, {"conversations": [{"id": "1", "members": [OWNER, GUEST]}]}), ""),
            ((200, {"conversations": [{"id": 1, "members": [OWNER, 7]}]}), ""),
            ((200, {"conversations": [{"id": 1, "members": OWNER}]}), ""),
            (None, ""),
            ((-2, b'{"conversations": []}'), ""),
        ]
        for answer, text in no_answers:
            self.relay.scripted["list"] = [answer]
            await owner.send("userChatList")
            self.assertEqual(
                await owner.event("userChatError"),
                self.error("userChatList", "unavailable", text), answer,
            )
        self.relay.drip_release.set()
        # The redirect was not followed: the token went to the tunnel server only.
        self.assertNotIn("elsewhere", {route for route, _, _ in self.relay.requests})

        # Answers of the other routes that lack what they must carry.
        for route, answer, command, fields in (
            ("open", {"conversation": [1]}, "userChatOpen", {"peer": GUEST}),
            ("open", {"conversation": {"id": "1"}}, "userChatOpen", {"peer": GUEST}),
            ("open", {"conversation": {"id": 1}}, "userChatOpen", {"peer": GUEST}),
            ("history", {"messages": {}, "read": {}}, "userChatHistory", {"thread": 0}),
            ("history", {"messages": [], "read": []}, "userChatHistory", {"before": 0}),
            ("send", {"message": 5}, "userChatSend", {"text": "two", "clientId": "c-2"}),
        ):
            self.relay.scripted[route] = [(200, answer)]
            fields = fields if "peer" in fields else {"conversation": conversation, **fields}
            await owner.send(command, **fields)
            repeated: dict[str, Any] = {
                name: value for name, value in fields.items() if name != "text"
            }
            if command == "userChatHistory":
                repeated.update(thread=0, before=0)
            self.assertEqual(
                await owner.event("userChatError"),
                self.error(command, "unavailable", **repeated), answer,
            )

        # No tunnel server at all.
        self.relay.shutdown()
        self.relay.server_close()
        await owner.send("userChatList")
        self.assertEqual(
            await owner.event("userChatError"), self.error("userChatList", "unavailable"),
        )

    async def test_the_limits_are_those_the_tunnel_server_announces(self) -> None:
        """What it names is passed on, capped; what it does not name is the default."""
        owner, _ = await self.users(GUEST)
        history: tuple[int, dict[str, Any]] = (200, {"messages": [], "read": {}})
        described = {"id": 5, "kind": "dm", "members": [GUEST, OWNER], "created": 1}
        for limits, told in (
            ({"limits": {"file_bytes": "many", "text_chars": 100}}, {**LIMITS, "textChars": 100}),
            ({"limits": {"file_bytes": 1 << 40, "files_per_message": 2}}, {
                **LIMITS, "fileBytes": 1 << 30, "filesPerMessage": 2,
            }),
            ({}, LIMITS),
        ):
            self.relay.scripted["open"] = [(200, {"conversation": described, **limits})]
            self.relay.scripted["history"] = [history]
            self.assertEqual(await self.opened(owner, GUEST), {
                "type": "userChatOpened", "peer": GUEST, "conversation": 5,
                "members": [GUEST, OWNER], "messages": [], "more": False, "read": {},
                "limits": told,
            })

    async def test_a_machine_that_is_signed_out_has_no_chat(self) -> None:
        """Without a login at the tunnel server every command is answered ``signed_out``."""
        owner, _ = await self.users(GUEST)
        conversation = (await self.opened(owner, GUEST))["conversation"]
        await owner.send("tunnelLogout")
        await owner.event("tunnelStatus")
        asked = [route for route, _, _ in self.relay.requests if route != "events"]
        commands: dict[str, dict[str, Any]] = {
            "userChatList": {},
            "userChatOpen": {"peer": GUEST},
            "userChatHistory": {"conversation": conversation, "thread": 4, "before": 9},
            "userChatSend": {"conversation": conversation, "clientId": "c-1"},
            "userChatEdit": {"conversation": conversation, "message": 1},
            "userChatDelete": {"conversation": conversation, "message": 1},
            "userChatRead": {"conversation": conversation, "message": 1},
            "userChatDownload": {"conversation": conversation, "file": 1},
        }
        for command, named in commands.items():
            await owner.send(command, **named, text="x")
            self.assertEqual(
                await owner.event("userChatError"),
                self.error(command, "signed_out", **named), command,
            )
        await owner.send(
            "userChatReact", conversation=conversation, message=1, emoji="\U0001f44d", on=True,
        )
        self.assertEqual(
            await owner.event("userChatError"),
            self.error("userChatReact", "signed_out", conversation=conversation, message=1),
        )
        await self.chunk(owner, conversation, "u-1", 0, b"0123456789", last=True)
        self.assertEqual(
            await owner.event("userChatError"),
            self.error("userChatUpload", "signed_out", conversation=conversation, uploadId="u-1"),
        )
        await owner.send("userChatUploadCancel", uploadId="u-1")  # of nothing: not answered
        await owner.send("userChatTyping", conversation=conversation)  # nor is typing that fails
        self.assertEqual(await self.chat_events(owner), [])
        self.assertEqual(
            [route for route, _, _ in self.relay.requests if route != "events"], asked,
        )


class TestFiles(ChatCase):
    """Files go to the tunnel server and come from it in chunks."""

    async def taken(self, page: Page, conversation: int, upload_id: str) -> None:
        """Send a whole file of ten bytes as *page*, named as its upload; wait for the ack."""
        await self.chunk(page, conversation, upload_id, 0, b"0123456789", True, name=upload_id)
        await self.acked(page, upload_id, 0)

    @staticmethod
    def held() -> int:
        """Return how many uploads this process has in memory, wherever they are kept."""
        gc.collect()
        return sum(isinstance(found, user_chat._Upload) for found in gc.get_objects())

    async def test_a_file_goes_up_and_comes_down_in_chunks(self) -> None:
        """Three chunks up, each acknowledged; three chunks down, to the page that asked."""
        owner, guest = await self.users(GUEST)
        conversation = (await self.opened(owner, GUEST))["conversation"]
        data = bytes(range(256)) * 1800  # 460,800 bytes
        described: dict[str, Any] = {
            "name": "photo \u00e9.png", "mime": "image/png", "meta": {"width": 3},
        }
        file = await self.upload(owner, conversation, data, **described)
        self.assertEqual(file, {
            "id": file["id"], "name": "photo \u00e9.png", "type": "image/png",
            "size": len(data), "meta": {"width": 3},
        })
        self.assertEqual(self.relay.carried("upload"), [{
            "conversation": str(conversation), "user": OWNER, "name": "photo \u00e9.png",
            "type": "image/png", "meta": '{"width": 3}',
        }])

        # Until it is attached to a message, the file is its uploader's alone.
        named = {"conversation": conversation, "file": file["id"]}
        await guest.send("userChatDownload", **named)
        self.assertEqual(
            await guest.event("userChatError"),
            self.error("userChatDownload", "not_found", **named),
        )
        message = await self.sent(owner, conversation, "", files=[file["id"]])
        self.assertEqual(message["files"], [file])
        chunks = await self.download(guest, conversation, file["id"])
        self.assertEqual([len(chunk) for chunk in chunks], [196_608, 196_608, 67_584])
        self.assertEqual(b"".join(chunks), data)
        self.assertEqual(self.relay.carried("download")[-1], {"user": GUEST})
        # The owner's page was sent none of the guest's chunks.
        kinds = {event["type"] for event in await self.chat_events(owner)}
        self.assertNotIn("userChatFile", kinds)

        # A file without bytes is one chunk, the last.
        empty = await self.upload(owner, conversation, b"", "u-2")
        self.assertEqual(empty["size"], 0)
        self.assertEqual(await self.download(owner, conversation, empty["id"]), [b""])

    async def test_an_upload_that_does_not_arrive_as_sent_is_dropped(self) -> None:
        """A chunk out of order, too long or not base64 ends its upload, and says so."""
        owner, _ = await self.users(GUEST)
        conversation = (await self.opened(owner, GUEST))["conversation"]
        bad = self.error(
            "userChatUpload", "invalid", user_chat.BAD_UPLOAD, conversation=conversation,
            uploadId="u",
        )
        whole = b"0123456789"
        broken: list[list[tuple[int, Any, bool, dict[str, Any]]]] = [
            [(1, whole, True, {})],  # the first chunk never came
            [(0, whole[:5], False, {}), (2, whole[5:], True, {})],
            [(1, whole[5:], True, {})],  # of the upload that was just dropped
            [(0, "not base64!", True, {})],
            [(0, 7, True, {})],
            [(0, b"x" * (user_chat.CHUNK_BYTES + 1), False, {"size": 400_000})],
            [(0, whole, True, {"size": 4})],
            [(0, whole[:5], True, {})],  # ends short of its size
            [(0, whole, True, {"name": 7})],
            [(0, whole, True, {"mime": 7})],
            [(0, whole, True, {"meta": []})],
            [(0, whole, True, {"size": "10"})],
            [(0, whole, True, {"size": -1})],
            [(0, whole, True, {"size": True})],
        ]
        for chunks in broken:
            for seq, data, last, described in chunks[:-1]:
                await self.chunk(owner, conversation, "u", seq, data, last, **described)
                await self.acked(owner, "u", seq)
            seq, data, last, described = chunks[-1]
            await self.chunk(owner, conversation, "u", seq, data, last, **described)
            self.assertEqual(await owner.event("userChatError"), bad, chunks[-1][2:])
        await self.chunk(owner, "x", "u", 0, whole, True)
        self.assertEqual(
            await owner.event("userChatError"), {**bad, "conversation": "x"},
        )
        # A file larger than the tunnel server stores is refused before its bytes come.
        await self.chunk(owner, conversation, "u", 0, whole, size=LIMITS["fileBytes"] + 1)
        self.assertEqual(
            await owner.event("userChatError"),
            self.error("userChatUpload", "too_large", conversation=conversation, uploadId="u"),
        )

        # A chunk after the last one: what the tunnel server makes of the file is told nobody.
        self.relay.proceed.clear()
        await self.chunk(owner, conversation, "u", 0, whole, True)
        await self.acked(owner, "u", 0)
        await self.requests("upload", 1)
        await self.chunk(owner, conversation, "u", 1, b"", True)
        self.assertEqual(await owner.event("userChatError"), bad)
        self.assertEqual(len(self.server.user_chat._uploads), 1)  # held until it is sent
        self.relay.proceed.set()
        await asyncio.sleep(0.3)
        self.assertEqual(await self.chat_events(owner), [])
        self.assertEqual(self.server.user_chat._uploads, {})

    async def test_three_uploads_of_a_connection_at_once_and_a_cancelled_one_is_gone(self) -> None:
        """The fourth is refused until one ends; a cancelled or orphaned one is forgotten."""
        owner, _ = await self.users(GUEST)
        second = await self.open_page(PASSWORD, "203.0.113.10")  # another page of the owner
        conversation = (await self.opened(owner, GUEST))["conversation"]
        half = b"01234"
        for number in range(3):
            await self.chunk(owner, conversation, f"u-{number}", 0, half)
            await self.acked(owner, f"u-{number}", 0)
        await self.chunk(owner, conversation, "u-3", 0, half)
        self.assertEqual(await owner.event("userChatError"), self.error(
            "userChatUpload", "rate", user_chat.TOO_MANY_UPLOADS, conversation=conversation,
            uploadId="u-3",
        ))
        # Another connection has three of its own, under ids of its own.
        await self.chunk(second, conversation, "u-0", 0, half)
        await self.acked(second, "u-0", 0)

        await owner.send("userChatUploadCancel", uploadId="u-1")
        await self.chunk(owner, conversation, "u-3", 0, half)
        await self.acked(owner, "u-3", 0)
        await self.chunk(owner, conversation, "u-1", 1, half, True)
        self.assertEqual(await owner.event("userChatError"), self.error(
            "userChatUpload", "invalid", user_chat.BAD_UPLOAD, conversation=conversation,
            uploadId="u-1",
        ))
        await self.chunk(owner, conversation, "u-0", 1, half, True)
        await self.acked(owner, "u-0", 1)
        uploaded = await owner.event("userChatUploaded")
        self.assertEqual((uploaded["uploadId"], uploaded["file"]["size"]), ("u-0", 10))

        # Cancelled while the tunnel server stores it: the page hears no more of it.
        self.relay.proceed.clear()
        await self.chunk(owner, conversation, "u-2", 1, half, True)
        await self.acked(owner, "u-2", 1)
        await self.requests("upload", 2)
        await owner.send("userChatUploadCancel", uploadId="u-2")
        await owner.send("getUsers")
        await owner.event("users")  # the cancel before it was taken
        self.relay.proceed.set()
        await asyncio.sleep(0.3)
        self.assertEqual(await self.chat_events(owner), [])

        # The uploads of a connection end with it.
        self.assertEqual(len(self.server.user_chat._uploads), 2)  # u-3, and the second page's
        await second.socket.close()
        async with asyncio.timeout(EVENT_SECONDS):
            while len(self.server.user_chat._uploads) > 1:
                await asyncio.sleep(0.02)

    async def test_a_cancelled_upload_is_dropped_wherever_it_is(self) -> None:
        """One that waits for a worker is never sent; one being sent keeps its place till then."""
        owner, _ = await self.users(GUEST)
        second = await self.open_page(PASSWORD, "203.0.113.10")  # another page of the owner
        conversation = (await self.opened(owner, GUEST))["conversation"]
        uploads = self.server.user_chat._uploads
        backlog = self.server.user_chat._transfers._work_queue  # what waits for a worker
        idle = self.held()
        self.relay.proceed.clear()
        # Three of one connection are being sent to the tunnel server, which holds them up.
        # Cancelled, their bytes are held until they are sent: no fourth beside them.
        for number in range(3):
            await self.taken(owner, conversation, f"u-{number}")
        await self.requests("upload", 3)
        for number in range(3):
            await owner.send("userChatUploadCancel", uploadId=f"u-{number}")
        await self.chunk(owner, conversation, "u-3", 0, b"0123456789", True)
        self.assertEqual(await owner.event("userChatError"), self.error(
            "userChatUpload", "rate", user_chat.TOO_MANY_UPLOADS, conversation=conversation,
            uploadId="u-3",
        ))
        # The fourth worker sends one of another connection; two more of it wait for a worker.
        for number in range(3):
            await self.taken(second, conversation, f"s-{number}")
        await self.requests("upload", 4)
        # One that waits is cancelled: it is gone at once, so another takes its place, and a
        # fifth has none.  Cancelled and sent again, over and over, the daemon holds no more
        # for it: the four that are being sent and the two that wait, each for a worker.
        for number in range(3, 9):
            await second.send("userChatUploadCancel", uploadId=f"s-{number - 2}")
            await self.taken(second, conversation, f"s-{number}")
            self.assertEqual((self.held() - idle, backlog.qsize()), (6, 2))
        await self.chunk(second, conversation, "s-9", 0, b"0123456789", True)
        self.assertEqual(await second.event("userChatError"), self.error(
            "userChatUpload", "rate", user_chat.TOO_MANY_UPLOADS, conversation=conversation,
            uploadId="s-9",
        ))
        # A worker holds the upload it sends and none that waited beside it: the oldest
        # request is answered, and its worker takes the first of the two that wait.
        self.relay.pass_one()
        await self.requests("upload", 5)
        # Then the connection goes away, and what waits goes with it.
        await second.socket.close()
        async with asyncio.timeout(EVENT_SECONDS):
            while len(uploads) > 4:  # the four that are being sent
                await asyncio.sleep(0.02)
        self.assertEqual(self.held() - idle, 4)
        # What was being sent is stored, and nobody is told; of the others nothing is sent.
        self.relay.proceed.set()
        async with asyncio.timeout(EVENT_SECONDS):
            while uploads:
                await asyncio.sleep(0.02)
        self.assertEqual(await self.chat_events(owner), [])
        await self.upload(owner, conversation, b"0123456789", "u-4", name="u-4")
        self.assertEqual(
            sorted(query["name"] for query in self.relay.carried("upload")),
            ["s-0", "s-7", "u-0", "u-1", "u-2", "u-4"],
        )

    async def test_what_the_tunnel_server_cannot_store_or_send(self) -> None:
        """Its limits and its failures, for a file on the way up and on the way down."""
        self.monkeypatch.setattr(user_chat, "TRANSFER_BASE_SECONDS", 2.0)
        self.caplog.set_level(logging.DEBUG)
        owner, _ = await self.users(GUEST)
        conversation = (await self.opened(owner, GUEST))["conversation"]
        data = b"0123456789" * 10
        file = (await self.upload(owner, conversation, data, size=100))["id"]

        # The tunnel server announces a smaller limit: an upload beyond it is not begun,
        # and a file beyond it is not passed on.
        self.relay.limits["file_bytes"] = 64
        opened = await self.opened(owner, GUEST)
        self.assertEqual(opened["limits"]["fileBytes"], 64)
        await self.chunk(owner, conversation, "u-2", 0, data[:65], True, size=65)
        self.assertEqual(
            await owner.event("userChatError"),
            self.error("userChatUpload", "too_large", conversation=conversation, uploadId="u-2"),
        )
        named = {"conversation": conversation, "file": file}
        await owner.send("userChatDownload", **named)
        self.assertEqual(
            await owner.event("userChatError"),
            self.error("userChatDownload", "too_large", **named),
        )

        # What the tunnel server itself refuses of an upload: too large, no room, no file.
        refusals: list[tuple[Any, str]] = [
            ((413, {"error": "too large"}), "too_large"),
            ((507, {"error": "full"}), "quota"),
            ((200, {"file": 7}), "unavailable"),
        ]
        for answer, code in refusals:
            self.relay.scripted["upload"] = [answer]
            await self.chunk(owner, conversation, "u-2", 0, data[:10], True)
            await self.acked(owner, "u-2", 0)
            self.assertEqual(
                await owner.event("userChatError"),
                self.error("userChatUpload", code, conversation=conversation, uploadId="u-2"),
            )
        self.relay.quota = 150  # the store's own bookkeeping: 100 bytes are in it
        await self.chunk(owner, conversation, "u-2", 0, data[:60], True, size=60)
        await self.acked(owner, "u-2", 0)
        self.assertEqual(
            await owner.event("userChatError"),
            self.error("userChatUpload", "quota", conversation=conversation, uploadId="u-2"),
        )

        # Ids that are none.
        for no_id in ("7", -1, True, 1.5):
            await owner.send("userChatDownload", conversation=conversation, file=no_id)
            self.assertEqual(
                await owner.event("userChatError"),
                self.error("userChatDownload", "invalid", conversation=conversation, file=no_id),
            )
        # An answer that is no file, no answer, and one that never ends: two seconds, and
        # the second for each 64 KiB that a file may have, are all a transfer gets.
        unavailable = self.error("userChatDownload", "unavailable", **named)
        self.relay.drip_release.clear()
        no_files: list[Any] = [(201, b"made"), None, (-2, b"start")]
        for answer in no_files:
            self.relay.scripted["download"] = [answer]
            started = time.monotonic()
            await owner.send("userChatDownload", **named)
            self.assertEqual(await owner.event("userChatError"), unavailable, answer)
            self.assertLess(time.monotonic() - started, 10)
        self.relay.drip_release.set()
        # A file that ends before its length: the chunks that came whole, then the failure.
        self.relay.limits["file_bytes"] = 1 << 20
        await self.opened(owner, GUEST)
        cut = b"HTTP/1.1 200 OK\r\nContent-Length: 600000\r\n\r\n" + b"x" * 400_000
        self.relay.scripted["download"] = [(-1, cut)]
        await owner.send("userChatDownload", **named)
        for seq in range(2):
            chunk = await owner.event("userChatFile")
            self.assertEqual((chunk["seq"], chunk["last"]), (seq, False))
        self.assertEqual(await owner.event("userChatError"), unavailable)
        self.assertEqual(await self.chat_events(owner), [])
        # The log names the route, not who asked for which file, and no secret.
        self.assertIn(f"{self.relay.url}/v1/chat/files/{file} cannot be asked", self.caplog.text)
        self.assertNotIn("user=", self.caplog.text)
        self.assertNotIn(TOKEN, self.caplog.text)


class TestEventStream(ChatCase):
    """The one request for events of the daemon: when it runs, and what it does on failure."""

    def asked_at(self) -> list[float]:
        """Return when each request for events came to the tunnel server."""
        return [at for route, at in self.relay.times if route == "events"]

    async def ended(self) -> None:
        """Check that the stream ended within one request: nothing asks for events any more."""
        await asyncio.sleep(POLL_SECONDS + 0.5)
        asked = len(self.relay.carried("events"))
        await asyncio.sleep(POLL_SECONDS + 0.5)
        self.assertEqual(len(self.relay.carried("events")), asked)

    async def test_the_stream_is_read_only_while_somebody_can_chat(self) -> None:
        """It needs a login and a page that asked for a chat; it starts from the events of then."""
        self.monkeypatch.setattr(user_chat, "POLL_WAIT_SECONDS", POLL_SECONDS)
        # Pages that asked for no chat wait for nothing: the tunnel server is not asked.
        owner = await self.open_page(PASSWORD)
        second = await self.open_page(PASSWORD, "203.0.113.10")
        await asyncio.sleep(0.5)
        self.assertEqual(self.relay.requests, [])
        # One user is enough: what they write in their notes is told to their other page.
        notes = (await self.opened(owner, OWNER))["conversation"]
        asked = await self.requests("events", 2)  # the second waits for something to be written
        self.assertEqual(asked[:2], [
            {"after": "-1", "wait": str(POLL_SECONDS)}, {"after": "0", "wait": str(POLL_SECONDS)},
        ])
        message = await self.sent(owner, notes, "to myself")
        self.assertEqual((await second.event("userChatEvent"))["message"], message)
        await second.socket.close()

        # Other users come and go: the stream goes on as it is.
        guest = await self.guest_page(owner)
        conversation = (await self.opened(guest, OWNER))["conversation"]
        message = await self.sent(guest, conversation, "hello")
        told = await owner.event("userChatEvent", conversation=conversation)
        self.assertEqual(told["message"], message)
        await owner.send("setAllowedUsers", emails=[])
        await guest.shut_out()
        await self.sent(owner, notes, "alone again")
        starts = [query["after"] for query in self.relay.carried("events")].count("-1")
        self.assertEqual(starts, 1)

        # No page is open: nobody to tell.  One that asks again: the stream is back, from
        # the events of then.
        await owner.socket.close()
        await self.ended()
        before = len(self.relay.carried("events"))
        owner = await self.open_page(PASSWORD)
        await owner.send("userChatList")
        self.assertEqual((await self.requests("events", before + 1))[before]["after"], "-1")

        # The machine signs out of the tunnel server: nothing to ask.
        await owner.send("tunnelLogout")
        await owner.event("tunnelStatus")
        await self.ended()

    async def test_a_failing_stream_backs_off_and_the_pages_load_again(self) -> None:
        """The pause doubles up to its most; when the stream is back, the chats are loaded again."""
        self.monkeypatch.setattr(user_chat, "BACKOFF_FIRST_SECONDS", 0.25)
        self.monkeypatch.setattr(user_chat, "BACKOFF_MOST_SECONDS", 0.6)
        owner, guest = await self.users(GUEST)
        conversation = (await self.opened(owner, GUEST))["conversation"]
        await self.requests("events", 2)  # the second waits for something to be written
        failures: list[Any] = [
            (500, {"error": "down"}),
            (200, {"events": [7], "next": 9}),
            (200, {"events": [], "next": "9"}),
            (200, {"events": [{"conversation": 1, "members": [OWNER, 7]}], "next": 9}),
            None,
            (200, {"events": {}, "next": 9}),
        ]
        self.relay.scripted["events"] = list(failures)
        await self.sent(guest, conversation, "before the gap")
        await owner.event("userChatEvent")  # of the request that was under way
        await self.requests("events", 2 + len(failures) + 2)  # all failed, and it is back
        at = self.asked_at()[2:-1]
        pauses = [later - sooner for sooner, later in zip(at, at[1:], strict=False)]
        for pause, least in zip(pauses, (0.25, 0.5, 0.6, 0.6, 0.6, 0.6), strict=True):
            self.assertGreaterEqual(pause, least - 0.01, pauses)
        self.assertLess(sum(pauses[2:]), 5.0, pauses)  # 15 seconds, were the pause not capped
        self.assertEqual(
            {query["after"] for query in self.relay.carried("events")[3:-1]}, {"-1"},
        )

        # Back: both pages, which asked for a chat, load it again and are told what is new.
        for page in (owner, guest):
            await page.event("userChatResync")
        after = await self.sent(guest, conversation, "after the gap")
        self.assertEqual((await owner.event("userChatEvent", kind="message"))["message"], after)
        said = [
            record.getMessage() for record in self.caplog.records
            if "the event stream" in record.getMessage()
        ]
        self.assertEqual(said, [
            f"User chat: the event stream of {self.relay.url} failed (unavailable); "
            "it is tried again",
        ])

    async def test_another_login_is_followed_from_its_events_of_then(self) -> None:
        """The machine gets another token: the stream goes on with it, and the pages load again."""
        self.monkeypatch.setattr(user_chat, "POLL_WAIT_SECONDS", POLL_SECONDS)
        owner, guest = await self.users(GUEST)
        conversation = (await self.opened(owner, GUEST))["conversation"]
        await self.requests("events", 2)
        # The stream's own first resync may have reached the page after its
        # userChatOpened: read here, it is not taken for the new login's.
        await self.chat_events(owner)
        self.save_login("second-token")
        self.relay.token = "second-token"
        await owner.event("userChatResync")
        message = await self.sent(guest, conversation, "with the new token")
        self.assertEqual((await owner.event("userChatEvent"))["message"], message)
        bearers = [bearer for route, bearer, _ in self.relay.requests if route == "events"]
        self.assertEqual(bearers[-1], "Bearer second-token")

    async def test_a_stream_that_asked_nothing_for_too_long_starts_over(self) -> None:
        """Once events it has not read may be deleted (the machine slept), it starts over."""
        self.monkeypatch.setattr(user_chat, "POLL_WAIT_SECONDS", POLL_SECONDS)
        self.monkeypatch.setattr(user_chat, "EVENTS_KEPT_SECONDS", 0.5)
        owner, _ = await self.users(GUEST)
        await self.opened(owner, GUEST)
        # The second request is answered a second after it was made, which is too long ago.
        asked = [query["after"] for query in await self.requests("events", 4)]
        self.assertEqual(asked[:4], ["-1", "0", "-1", "0"])
        for _ in range(2):
            await owner.event("userChatResync")

    async def test_the_stream_ends_with_the_daemon(self) -> None:
        """A request that the tunnel server holds back is ended when the daemon stops."""
        owner, _ = await self.users(GUEST)
        await owner.send("userChatList")
        await self.requests("events", 2)  # the second is held back for 25 seconds
        started = time.monotonic()
        await self.server.stop_async()
        await self.stream_ended()
        self.assertLess(time.monotonic() - started, 10)


class TestOtherMachines(ChatCase):
    """A user chats with the users of the other machines of the owner's account."""

    async def test_the_users_of_a_registered_machine_of_the_account_are_chatted_with(self) -> None:
        """The machine is asked who they are, and what it says is remembered for a while."""
        self.monkeypatch.setattr(user_chat, "MACHINE_USERS_SECONDS", 0.0)  # ask every time
        home = self.tmp_path / "far-home"
        sign_in(home, relay=self.relay.url, name="far", email=ELSEWHERE)
        far = await asyncio.to_thread(
            start_remote_daemon, home, password="pw-far",
            config={"kiss_relay_url": self.relay.url, "allowed_users": [FAR, FAR_TOO]},
        )
        self.addCleanup(far.stop)
        owner = await self.open_page(PASSWORD)
        await owner.send(
            "machineAction", action="add", name="far", address=far.url, machinePassword="pw-far",
        )
        self.assertEqual((await owner.event("machines"))["error"], "")

        # A machine of another account keeps its chats apart: nobody there to chat with.
        await owner.send("userChatOpen", peer=FAR)
        self.assertEqual(
            await owner.event("userChatError"),
            self.error("userChatOpen", "forbidden", user_chat.NOT_A_USER, peer=FAR),
        )
        # Signed in with the owner's account, its users are listed through this daemon,
        sign_in(home, relay=self.relay.url, name="far")
        await owner.send("getUsers", machine="far")
        listed = await owner.event("users", forwarded=True, me=OWNER)
        self.assertEqual(
            (listed["isOwner"], listed["chat"], listed["machine"]), (True, True, "far"),
        )
        self.assertEqual(
            [(row["email"], row["owner"], row["online"]) for row in listed["users"]],
            [(OWNER, True, False), (FAR_TOO, False, False), (FAR, False, False)],
        )
        # the owner adds one more there, which changes nothing here,
        await owner.send("addAllowedUser", machine="far", email=FAR_NEW.upper())
        added = await owner.event("users", forwarded=True, email=FAR_NEW.upper())
        self.assertEqual(
            ("error" in added, added["machine"], [row["email"] for row in added["users"]]),
            (False, "far", [OWNER, FAR_NEW, FAR_TOO, FAR]),
        )
        stored = json.loads((home / "config.json").read_text())
        self.assertEqual(stored["allowed_users"], [FAR, FAR_TOO, FAR_NEW])
        self.assertNotIn("allowed_users", load_config())
        # and they are users to chat with.
        opened = await self.opened(owner, FAR)
        self.assertEqual((opened["members"], opened["messages"]), ([FAR, OWNER], []))

        # What the machine said is remembered: a moment later it need not answer.
        self.monkeypatch.setattr(user_chat, "MACHINE_USERS_SECONDS", 600.0)
        await asyncio.to_thread(far.stop)
        self.assertEqual((await self.opened(owner, FAR_TOO))["members"], [FAR_TOO, OWNER])
        # Asked again and gone, it has nobody new to chat with; a chat that exists goes on.
        self.monkeypatch.setattr(user_chat, "MACHINE_USERS_SECONDS", 0.0)
        await owner.send("userChatOpen", peer=FAR_NEW)
        self.assertEqual(
            await owner.event("userChatError"),
            self.error("userChatOpen", "forbidden", user_chat.NOT_A_USER, peer=FAR_NEW),
        )
        self.assertEqual((await self.opened(owner, FAR))["conversation"], opened["conversation"])

    async def test_a_user_of_a_machine_that_is_not_registered_can_be_answered(self) -> None:
        """Who wrote first is somebody to chat with, also for the only user of this machine."""
        owner = await self.open_page(PASSWORD)
        await owner.send("userChatOpen", peer=FAR)
        self.assertEqual(
            await owner.event("userChatError"),
            self.error("userChatOpen", "forbidden", user_chat.NOT_A_USER, peer=FAR),
        )
        await self.requests("events", 2)  # the second waits for something to be written
        # Another machine of the account, which shares the workspace, opens the chat and writes.
        bearer = f"Bearer {TOKEN}"
        made = json.dumps({"user": FAR, "members": [FAR, OWNER]}).encode()
        conversation = self.relay.answer("open", "open", "", made, bearer)[1]["conversation"]["id"]
        said = {"user": FAR, "conversation": conversation, "text": "hello from afar"}
        self.relay.answer("send", "send", "", json.dumps(said).encode(), bearer)
        told = await owner.event("userChatEvent", kind="message")
        self.assertEqual(
            (told["conversation"], told["members"], told["message"]["sender"]),
            (conversation, [FAR, OWNER], FAR),
        )
        # The chat is listed with what is unread in it, opens, and takes the answer.
        await owner.send("userChatList")
        listed = (await owner.event("userChatConversations"))["conversations"]
        self.assertEqual(
            [(entry["conversation"], entry["peer"], entry["unread"]) for entry in listed],
            [(conversation, FAR, 1)],
        )
        opened = await self.opened(owner, FAR)
        self.assertEqual(
            (opened["conversation"], [message["text"] for message in opened["messages"]]),
            (conversation, ["hello from afar"]),
        )
        answer = await self.sent(owner, conversation, "hello back")
        self.assertEqual((answer["sender"], answer["conversation"]), (OWNER, conversation))


class TestThreads(ChatCase):
    """Nothing waits for the tunnel server but the command that asks it."""

    async def test_a_slow_tunnel_server_holds_up_only_who_asks_it(self) -> None:
        """One connection's commands are carried out in order, beside those of the others."""
        owner, guest = await self.users(GUEST)
        second = await self.open_page(PASSWORD, "203.0.113.10")  # another page of the owner
        conversation = (await self.opened(owner, GUEST))["conversation"]
        self.relay.proceed.clear()
        for text in ("one", "two"):
            await owner.send("userChatSend", conversation=conversation, text=text)
        await owner.send("userChatList")
        await guest.send("userChatList")
        await second.send("userChatList")
        await second.send("userChatSend", conversation=conversation, text="never")
        # The lists of the two other pages are asked beside the owner's first message;
        # what each page sent after that waits for its answer.
        listed = sorted(body["user"] for body in await self.requests("list", 2))
        self.assertEqual(listed, [GUEST, OWNER])
        self.assertEqual([body["text"] for body in await self.requests("send", 1)], ["one"])
        await owner.send("getUsers")
        await owner.event("users")  # the daemon answers everything else meanwhile

        # A page that leaves: what it sent and no worker has begun is not carried out.
        pages = len(self.server._users.pages())
        await second.socket.close()
        async with asyncio.timeout(EVENT_SECONDS):
            while len(self.server._users.pages()) == pages:
                await asyncio.sleep(0.02)
        self.relay.proceed.set()
        kinds = [event["type"] for event in await self.chat_events(owner)]
        answers = [kind for kind in kinds if kind != "userChatEvent"]
        self.assertEqual(answers, ["userChatSent", "userChatSent", "userChatConversations"])
        self.assertEqual([body["text"] for body in self.relay.carried("send")], ["one", "two"])

    async def test_a_command_that_comes_while_the_daemon_stops_is_dropped(self) -> None:
        """After the bridge was shut down nothing is asked, nothing answered, nothing started."""
        owner, _ = await self.users(GUEST)
        conversation = (await self.opened(owner, GUEST))["conversation"]
        # What is under way ends at once, and so does what waits behind it.
        self.relay.proceed.clear()
        for _ in range(2):
            await owner.send("userChatList")
        await self.requests("list", 1)
        started = time.monotonic()
        self.server.user_chat.shutdown()
        unavailable = self.error("userChatList", "unavailable")
        for _ in range(2):
            self.assertEqual(await owner.event("userChatError"), unavailable)
        self.assertLess(time.monotonic() - started, 10)
        self.relay.proceed.set()
        async with asyncio.timeout(EVENT_SECONDS):
            while self.server.user_chat._lanes:  # the worker is done with the connection
                await asyncio.sleep(0.02)
        asked = [route for route, _, _ in self.relay.requests if route != "events"]
        self.assertEqual(asked.count("list"), 1)
        await owner.send("userChatList")
        await owner.send("userChatDownload", conversation=conversation, file=1)
        await self.chunk(owner, conversation, "u-1", 0, b"0123456789", last=True)
        await self.open_page(PASSWORD, "203.0.113.10")  # a page connects: no stream for it
        await owner.send("getUsers")
        kinds = []
        async with asyncio.timeout(EVENT_SECONDS):
            while (event := json.loads(await owner.socket.recv()))["type"] != "users":
                kinds.append(event["type"])
        self.assertEqual(
            [kind for kind in kinds if kind.startswith("userChat")], ["userChatUploadAck"],
        )
        self.assertEqual(
            [route for route, _, _ in self.relay.requests if route != "events"], asked,
        )
        await self.stream_ended()


class TestPreviews(ChatCase):
    """The links of a sent message are looked up, and what was found is stored with it."""

    async def test_the_links_of_a_sent_message_get_their_previews(self) -> None:
        """Both members are told the previews as an edit; a page of this machine has none."""
        pages = Pages()
        self.addCleanup(pages.close)
        pages.pages["/doc"] = html('<title>The doc</title><meta name="description" content="It">')
        url = f"{pages.url}/doc"
        previews = [{"url": url, "title": "The doc", "description": "It", "site": "127.0.0.1"}]
        owner, guest = await self.users(GUEST)
        conversation = (await self.opened(owner, GUEST))["conversation"]

        # As the daemon comes, it asks no page of the machine it runs on.
        # A thread of the daemon's looks the links up once the message is
        # sent, with the previews the daemon holds then: so the lookup is
        # waited for before the daemon gets previews that ask such pages.
        # On a busy machine it had not begun yet, found the page with the
        # new ones, and its edit came where the second message's is awaited.
        as_it_comes = self.server.user_chat.previews
        looked_up = threading.Event()

        def previews_of_the_first(text: str) -> list[dict[str, str]]:
            try:
                return link_preview.LinkPreviews.previews(as_it_comes, text)
            finally:
                looked_up.set()

        as_it_comes.previews = previews_of_the_first  # type: ignore[method-assign]
        await self.sent(owner, conversation, f"see {url}")
        self.assertTrue(await asyncio.to_thread(looked_up.wait, EVENT_SECONDS))
        self.server.user_chat.previews = link_preview.LinkPreviews(allowed=loopback)
        second = await self.sent(owner, conversation, f"now see {url}.", clientId="c-2")
        self.assertEqual(second["previews"], [])
        for page in (owner, guest):
            edit = await page.event("userChatEvent", kind="edit")
            self.assertEqual(edit["message"], {**second, "previews": previews, "rev": 2})
        self.assertEqual(await self.requests("edit", 1), [
            {"user": OWNER, "message": second["id"], "previews": previews},
        ])
        self.assertEqual(pages.paths(), ["/doc"])

        # Sent again under its client id, the message has its previews: no second lookup.
        again = await self.sent(owner, conversation, f"now see {url}.", told=False, clientId="c-2")
        self.assertEqual(again["previews"], previews)
        # Nothing to look up: no link, a link in code, an answer without a text.
        await self.sent(owner, conversation, f"the address is `{url}`")
        self.relay.scripted["send"] = [(200, {"message": {"id": 99}})]
        await self.sent(owner, conversation, f"lost {url}", told=False)
        # A link without a page to show: nothing is stored.
        await self.sent(owner, conversation, f"{pages.url}/missing")
        # A message that is deleted before its previews come: nothing is said.
        self.relay.scripted["edit"] = [(409, {"error": "the message is deleted"})]
        await self.sent(owner, conversation, f"last {url}")
        self.assertEqual(len(await self.requests("edit", 2)), 2)
        async with asyncio.timeout(EVENT_SECONDS):
            while len(pages.asked) < 3:
                await asyncio.sleep(0.02)
        await asyncio.sleep(0.3)
        self.assertEqual(sorted(pages.paths()), ["/doc", "/doc", "/missing"])
        self.assertEqual(len(self.relay.carried("edit")), 2)
        kinds = {event["type"] for event in await self.chat_events(owner)}
        self.assertNotIn("userChatError", kinds)


class TestSecrets(ChatCase):
    """The machine's token reaches no log and no page, whatever the tunnel server answers."""

    async def test_a_reflected_token_and_one_no_header_can_carry_are_not_logged(self) -> None:
        """An error whose text quotes the token is logged by its kind alone."""
        self.caplog.set_level(logging.DEBUG)
        owner, _ = await self.users(GUEST)
        # A status line that is none, and repeats what the request carried.
        unavailable = self.error("userChatList", "unavailable")
        self.relay.scripted["list"] = [(-1, b"$AUTHORIZATION\r\n\r\n")]
        await owner.send("userChatList")
        self.assertEqual(await owner.event("userChatError"), unavailable)
        self.assertIn("/v1/chat/list cannot be asked: BadStatusLine", self.caplog.text)

        # A token with a line break in it goes into no request.
        self.save_login("first-half\nsecond-half")
        asked = len(self.relay.carried("list"))
        await owner.send("userChatList")
        self.assertEqual(await owner.event("userChatError"), unavailable)
        self.assertIn("/v1/chat/list cannot be asked: ValueError", self.caplog.text)
        self.assertEqual(len(self.relay.carried("list")), asked)
        for secret in (TOKEN, "first-half", "second-half"):
            self.assertNotIn(secret, self.caplog.text)
