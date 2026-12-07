# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A stand-in for the chat routes of the KISS tunnel server, on a real socket.

:class:`ChatRelay` is the scripted tunnel server of ``test_visitor_login``
(its visitor API) with the chat routes of ``src/kiss/relay`` beside it:
``/v1/chat/open``, ``list``, ``history``, ``send``, ``edit``, ``delete``,
``react``, ``read``, ``files`` and ``events``.  It keeps one workspace in
memory and stores and returns what the routes of the real tunnel server
do, so that the daemon's bridge (``kiss.server.user_chat``) can be tested
from a page to the store and back without the Go binary.  A test can script
the answer of a route (a refusal, an answer that is no JSON, no answer at
all), hold every answer back and give the held ones one at a time.

It refuses what the real store refuses (``chatstore.go``, ``chatapi.go``),
with the same status and after the same checks in the same order;
``test_user_chat_real_relay`` asks both the same and compares.  What it
does not do: the limits on a tenant's requests (429, 503: a test scripts
those), the megabyte at which an answer stops, the day after which events
and unattached uploads are deleted, the thousand conversations a user can
be in, the quota on what a workspace stores besides its files (507), and
the 405 for a route asked with the wrong method.  It reads JSON as Python
does where that is not as Go does and the daemon cannot send it: a field
named in another case is not that field, and half a surrogate pair written
as an escape stays one.
"""

from __future__ import annotations

import copy
import functools
import json
import re
import threading
import time
import unicodedata
import urllib.parse
from collections.abc import Callable
from typing import Any, cast

from kiss.tests.server.test_visitor_login import _Handler, _Relay

TOKEN = "tenant-token"
"""The token ``conftest.sign_in`` saves, which the stand-in accepts as the bearer."""
BODY_BYTES = 256 << 10
"""The longest JSON body of a chat route."""
NUMBER = re.compile(r"[+-]?0*[0-9]{1,19}")
"""A whole number in a query or a path, as Go's ``strconv.ParseInt`` reads one."""
INT64 = range(-(1 << 63), 1 << 63)
"""The whole numbers the tunnel server has room for."""
BROKEN = re.compile(r"%(?![0-9A-Fa-f]{2})|;")
"""What a query has that Go's ``url.ParseQuery`` does not take: half an escape, a semicolon."""
FILE = re.compile(r"files/[^/]+")
"""The path of a file below ``/v1/chat/``."""
PREVIEW = {"url": "", "title": "", "description": "", "site": ""}
FIELDS: dict[str, dict[str, Any]] = {
    "open": {"user": "", "members": [""]},
    "list": {"user": ""},
    "history": {"user": "", "conversation": 0, "before": 0, "limit": (0,), "thread": 0},
    "send": {
        "user": "", "conversation": 0, "text": "", "files": [0], "thread": 0, "client_id": "",
        "previews": [PREVIEW],
    },
    "edit": {"user": "", "message": 0, "text": ("",), "previews": ([PREVIEW],)},
    "delete": {"user": "", "message": 0},
    "react": {"user": "", "message": 0, "emoji": "", "on": False},
    "read": {"user": "", "conversation": 0, "message": 0},
}
"""The body of each JSON route: per field, the zero value of its type.  A list
holds the zero value of its items; a field in a tuple may be absent, which is
not the same as its zero value."""


class RefusedError(Exception):
    """A request the store refuses: the status and the ``error`` of its answer."""

    def __init__(self, status: int, error: str) -> None:
        super().__init__(error)
        self.status = status
        self.error = error


def decoded(value: Any, like: Any) -> Any:
    """Return the JSON *value* as the tunnel server reads it into a field like *like*.

    As Go's ``json.Unmarshal`` does: ``null`` and an absent field are the
    zero value (``None`` for a field that may be absent), a field the route
    does not know is dropped, and a whole number is no fraction, no
    boolean and of 64 bits.

    Raises:
        ValueError: *value* is of another type than *like*.
    """
    if isinstance(like, tuple):
        return None if value is None else decoded(value, like[0])
    if isinstance(like, dict):
        fields = {} if value is None else value
        if not isinstance(fields, dict):
            raise ValueError("not an object")
        return {name: decoded(fields.get(name), zero) for name, zero in like.items()}
    if isinstance(like, list):
        items = [] if value is None else value
        if not isinstance(items, list):
            raise ValueError("not an array")
        return [decoded(item, like[0]) for item in items]
    if value is None:
        return like
    if type(value) is not type(like) or (type(value) is int and value not in INT64):
        raise ValueError("not of the type of the field")
    return value


def no_json(constant: str) -> Any:
    """Refuse ``NaN`` and the infinities, which Python reads as JSON and Go does not."""
    raise ValueError(f"{constant} is no JSON")


def parsed(text: str) -> Any:
    """Return the JSON value that *text* is to the tunnel server.

    Raises:
        ValueError: *text* is no JSON.
    """
    return json.loads(text, parse_constant=no_json)


def label(text: str, most: int) -> bool:
    """Whether *text* can name something: 1 to *most* bytes of UTF-8, no control character."""
    try:
        size = len(text.encode())
    except UnicodeEncodeError:  # what was sent is not UTF-8
        return False
    return 0 < size <= most and not any(unicodedata.category(char) == "Cc" for char in text)


def whole(text: str) -> int | None:
    """Return the whole number of 64 bits that *text* is; ``None`` when it is none."""
    if NUMBER.fullmatch(text) and int(text) in INT64:
        return int(text)
    return None


def asked(query: str) -> dict[str, str]:
    """Return the parameters of the query string *query*: of each, the first value.

    Raises:
        RefusedError: 400 for a query that is not well-formed.
    """
    if BROKEN.search(query):
        raise RefusedError(400, "the query must be well-formed")
    pairs = urllib.parse.parse_qsl(query, keep_blank_values=True, errors="surrogateescape")
    return dict(reversed(pairs))


def number(query: dict[str, str], name: str, least: int, most: int) -> int:
    """Return the whole number *name* of *query*, from *least* to *most*; 0 when it is absent."""
    if name not in query:
        return 0
    found = whole(query[name])
    if found is None or not least <= found <= most:
        raise RefusedError(400, f"the query must be well-formed, and {name} a number in its range")
    return found


def route_of(name: str) -> str:
    """Return the route that serves the path *name* below ``/v1/chat/``; ``""`` when none does.

    A route is called by its path, but for the two of files: ``upload``
    and ``download``.
    """
    if name == "files":
        return "upload"
    if FILE.fullmatch(name):
        return "download"
    return "" if name in ("upload", "download") else name


def newest(entry: dict[str, Any]) -> tuple[int, int]:
    """Return what a listed conversation is ordered by: its last message, then its own id."""
    return (entry["last"] or {"id": 0})["id"], entry["id"]


def now() -> int:
    """Return the time as the store keeps it, in milliseconds."""
    return int(time.time() * 1000)


class _ChatHandler(_Handler):
    """Answer the chat routes from the store, and everything else as the visitor API does."""

    def do_POST(self) -> None:  # noqa: N802
        """Answer a POST: a chat route, or a scripted route of the visitor API."""
        if self.path.startswith("/v1/chat/"):
            self._chat()
        else:
            super().do_POST()

    def do_GET(self) -> None:  # noqa: N802
        """Answer a GET of the chat: the bytes of a file, or the event stream.

        Any other path is no request of the chat: it gets what the tunnel
        server answers for a route it does not have.  The daemon asks for
        one, the tunnel server's signing key, which the tunnel server of
        these tests does not have.
        """
        if self.path.startswith("/v1/chat/"):
            self._chat()
        else:
            self._answer(404, b"404 page not found\n")

    def _chat(self) -> None:
        """Record the request, then give the scripted answer of its route, else the store's."""
        relay = cast(ChatRelay, self.server)
        sent = self.rfile.read(int(self.headers["Content-Length"] or 0))
        parts = urllib.parse.urlsplit(self.path)
        query = dict(urllib.parse.parse_qsl(
            parts.query, keep_blank_values=True, errors="surrogateescape",
        ))
        name = parts.path.removeprefix("/v1/chat/")
        route = route_of(name)
        relay.times.append((route, time.monotonic()))
        relay.requests.append((route, self.headers["Authorization"], query or sent))
        relay.proceed.wait(30)
        scripted = relay.scripted.get(route)
        if scripted:
            answer = scripted.pop(0)
            if answer is None:  # hang up without an answer
                self.close_connection = True
                return
            status, body = answer
        else:
            status, body = relay.answer(
                route, name, parts.query, sent, self.headers["Authorization"],
            )
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        try:
            self._answer(status, data)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True  # the daemon hung up: it stopped, or read enough

    def _answer(self, status: int, data: bytes) -> None:
        """Send the answer *status* with the body *data*, or what a negative *status* stands for."""
        relay = cast(ChatRelay, self.server)
        if status == -1:  # a raw answer, not from BaseHTTPRequestHandler
            self.close_connection = True
            bearer = self.headers["Authorization"].encode()
            self.wfile.write(data.replace(b"$AUTHORIZATION", bearer))
            return
        self.send_response(200 if status == -2 else status)
        if 300 <= status < 400:
            self.send_header("Location", f"{relay.url}/v1/chat/elsewhere")
        # An answer that never finishes (-2) promises more than it sends, then drips.
        self.send_header("Content-Length", str(len(data) + (1 << 20) * (status == -2)))
        self.end_headers()
        self.wfile.write(data)
        if status == -2:
            self.wfile.flush()
            self._drip()


class _Gate(threading.Event):
    """A ``proceed`` that, while it is clear, can let the requests it holds up go on one by one."""

    def __init__(self) -> None:
        super().__init__()
        self._lock = threading.Lock()
        self._held: list[threading.Event] = []  # one per request held up, the oldest first

    def wait(self, timeout: float | None = None) -> bool:
        """Hold the calling request up while the gate is clear.

        Returns:
            Whether the request may go on: the gate was set or let it pass
            within *timeout* seconds.
        """
        with self._lock:
            if self.is_set():
                return True
            turn = threading.Event()
            self._held.append(turn)
        return turn.wait(timeout)

    def set(self) -> None:
        """Let every request go on: those that are held up and those that come."""
        with self._lock:
            super().set()
            for turn in self._held:
                turn.set()
            self._held.clear()

    def pass_one(self) -> None:
        """Let the request go on that has been held up the longest; the gate stays clear."""
        with self._lock:
            self._held.pop(0).set()


class ChatRelay(_Relay):
    """The tunnel server's visitor API (scripted) and its chat routes (one workspace in memory).

    Attributes:
        proceed: As in ``_Relay``; cleared, :meth:`pass_one` gives one held answer.
        token: The bearer the chat routes accept; any other is 401.
        limits: What ``/v1/chat/open`` announces, and what is enforced.
        quota: The bytes of files the workspace holds; an upload beyond is 507.
        scripted: Per route (``open``, ``list``, ``history``, ``send``,
            ``edit``, ``delete``, ``react``, ``read``, ``upload``,
            ``download``, ``events``), the answers to give instead of the
            store's, each once: ``(status, body)``, ``(-1, raw bytes)``,
            ``(-2, the start of a body that never finishes)`` or ``None``
            to hang up.
        requests: The ``(route, Authorization, query or body)`` of every
            chat request, in order.
        times: The ``(route, time.monotonic())`` of every chat request, noted
            before the request is.
        messages: The messages by id.
        conversations: The conversations by id.
    """

    def __init__(self) -> None:
        super().__init__()
        self.RequestHandlerClass = _ChatHandler
        self._gate = _Gate()
        self._gate.set()
        self.proceed = self._gate
        self.token = TOKEN
        self.limits = {"file_bytes": 26_214_400, "text_chars": 40_000, "files_per_message": 10}
        self.quota = 1 << 30
        self.scripted: dict[str, list[tuple[int, Any] | None]] = {}
        self.requests: list[tuple[str, str | None, Any]] = []
        self.times: list[tuple[str, float]] = []
        self.conversations: dict[int, dict[str, Any]] = {}
        self.messages: dict[int, dict[str, Any]] = {}
        self._files: dict[int, dict[str, Any]] = {}
        self._reactions: dict[int, list[tuple[str, str]]] = {}
        self._reads: dict[tuple[int, str], int] = {}
        self._events: list[dict[str, Any]] = []
        self._last_id = 0
        self._changed = threading.Condition()
        self._routes: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
            "open": self._open, "list": self._list, "history": self._history,
            "send": self._send, "edit": self._edit, "delete": self._delete,
            "react": self._react, "read": self._read,
        }

    def pass_one(self) -> None:
        """Answer the request that ``proceed``, cleared, has held up the longest."""
        self._gate.pass_one()

    def carried(self, route: str) -> list[Any]:
        """Return what each request for *route* carried: its query, else its body as JSON."""
        return [
            carried if isinstance(carried, dict) else json.loads(carried)
            for name, _, carried in self.requests if name == route
        ]

    def answer(
        self, route: str, name: str, query: str, sent: bytes, bearer: str | None,
    ) -> tuple[int, Any]:
        """Return the status and the body the real tunnel server answers a chat request with.

        The body is the store's state of the moment: what is written
        after does not change it.

        Args:
            route: The route asked (:func:`route_of`).
            name: Its path below ``/v1/chat/``.
            query: Its query string, which only the routes without a JSON body read.
            sent: Its body.
            bearer: Its ``Authorization`` header.
        """
        if route not in ("upload", "download", "events", *self._routes):
            return 404, b"404 page not found\n"  # no route: the answer is not the chat's
        try:
            if bearer != f"Bearer {self.token}":
                raise RefusedError(401, "unknown token")
            with self._changed:
                if route in self._routes:
                    answer: Any = self._routes[route](self._body(route, sent))
                elif route == "upload":
                    answer = self._upload(asked(query), sent)
                elif sent:
                    raise RefusedError(400, "this route takes no body")
                elif route == "download":
                    answer = self._download(name.removeprefix("files/"), asked(query))
                else:
                    answer = self._stream(asked(query))
                return 200, copy.deepcopy(answer)
        except RefusedError as refused:
            return refused.status, {"error": refused.error}

    @staticmethod
    def _body(route: str, sent: bytes) -> dict[str, Any]:
        """Return the JSON object *sent* to *route*, with every field of the route's body."""
        try:
            body = parsed(sent.decode()) if len(sent) <= BODY_BYTES else None
            if not isinstance(body, dict):
                raise ValueError("not a JSON object")
            return cast(dict[str, Any], decoded(body, FIELDS[route]))
        except ValueError:
            raise RefusedError(
                400, "the body must be the route's JSON object in UTF-8, of at most 256 KiB",
            ) from None

    # ------------------------------------------------------------------
    # The store; every method runs with ``_changed`` held, and checks
    # all it refuses before it changes anything
    # ------------------------------------------------------------------

    def _next(self) -> int:
        """Return the next number of the store's one counter (ids and event numbers)."""
        self._last_id += 1
        return self._last_id

    def _member(self, user: str, conversation: int) -> dict[str, Any]:
        """Return the conversation with the id *conversation*, of which *user* is a member."""
        if not label(user, 254):
            raise RefusedError(400, "user must be 1 to 254 bytes without control characters")
        found = self.conversations.get(conversation)
        if found is None:
            raise RefusedError(404, "no such conversation")
        if user not in found["members"]:
            raise RefusedError(403, "the user is not a member of the conversation")
        return found

    def _message(self, user: str, message: int) -> dict[str, Any]:
        """Return the message with the id *message*, of whose conversation *user* is a member."""
        found = self.messages.get(message)
        if found is None:
            raise RefusedError(404, "no such message")
        self._member(user, found["conversation"])
        return found

    def _root(self, conversation: int, thread: int) -> dict[str, Any]:
        """Return the top-level message of *conversation* that the thread *thread* hangs on."""
        root = self.messages.get(thread)
        if root is None or root["thread"] or root["conversation"] != conversation:
            raise RefusedError(404, "no such thread")
        return root

    def _text(self, text: str, files: int) -> None:
        """Refuse a text that is too long, or empty on a message without files."""
        if len(text) > self.limits["text_chars"]:
            raise RefusedError(400, f"text is longer than {self.limits['text_chars']} characters")
        if not text and not files:
            raise RefusedError(400, "a message needs text or files")

    @staticmethod
    def _previews(previews: list[dict[str, str]]) -> None:
        """Refuse more previews than a message takes, by the JSON the real store keeps of them."""
        stored = json.dumps(previews, ensure_ascii=False, separators=(",", ":"))
        stored = stored.replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")  # as Go writes
        if len(previews) > 5 or len(stored.encode()) > 8192:
            raise RefusedError(400, "at most 5 previews of 8192 bytes in all")

    def _event(self, kind: str, conversation: int, **carried: Any) -> None:
        """Append an event of *conversation* and wake the readers of the stream.

        An event about a message, which every event but ``read`` is,
        raises the ``rev`` of that message: its content changed.
        """
        if "message" in carried:
            carried["message"]["rev"] += 1
        self._events.append({
            "seq": self._next(), "type": kind, "conversation": conversation,
            "members": self.conversations[conversation]["members"], **carried,
        })
        self._changed.notify_all()

    def _recount(self, root: dict[str, Any]) -> None:
        """Have *root* say what its thread holds now, and tell: a reply was sent or deleted."""
        replies = [
            message for message in self.messages.values()
            if message["thread"] == root["id"] and not message["deleted"]
        ]
        root["replies"] = len(replies)
        root["last_reply"] = max((message["ts"] for message in replies), default=0)
        self._event("edit", root["conversation"], message=root)

    def _open(self, body: dict[str, Any]) -> dict[str, Any]:
        user, members = body["user"], body["members"]
        if len(members) != 2 or user not in members or not all(
            label(member, 254) for member in members
        ):
            raise RefusedError(
                400, "members must be two users of 1 to 254 bytes, one of them the acting user, "
                "or that user twice for their notes",
            )
        # The acting user twice: their notes, a conversation of that user alone.
        kind, listed = ("note" if members[0] == members[1] else "dm"), sorted(set(members))
        for found in self.conversations.values():
            if found["kind"] == kind and found["members"] == listed:
                break
        else:
            found = {"id": self._next(), "kind": kind, "members": listed, "created": now()}
            self.conversations[found["id"]] = found
        return {"conversation": found, "limits": self.limits}

    def _list(self, body: dict[str, Any]) -> dict[str, Any]:
        user, listed = body["user"], []
        if not label(user, 254):
            raise RefusedError(400, "user must be 1 to 254 bytes without control characters")
        for found in self.conversations.values():
            if user in found["members"]:
                kept = [
                    message for message in self.messages.values()
                    if message["conversation"] == found["id"] and not message["deleted"]
                ]
                read = self._reads.get((found["id"], user), 0)
                listed.append({
                    "id": found["id"], "kind": found["kind"], "members": found["members"],
                    "unread": sum(m["sender"] != user and m["id"] > read for m in kept),
                    "last": kept[-1] if kept else None,
                })
        return {"conversations": sorted(listed, key=newest, reverse=True)}

    def _history(self, body: dict[str, Any]) -> dict[str, Any]:
        before, thread = body["before"], body["thread"]
        limit = 50 if body["limit"] is None else body["limit"]
        if not 1 <= limit <= 100 or before < 0:
            raise RefusedError(400, "limit must be 1 to 100 and before not negative")
        found = self._member(body["user"], body["conversation"])
        root = [self._root(found["id"], thread)] if thread else []
        listed = [
            message for message in self.messages.values()
            if message["conversation"] == found["id"] and message["thread"] == thread
            and (not before or message["id"] < before)
        ]
        read = {user: self._reads.get((found["id"], user), 0) for user in found["members"]}
        return {"messages": root + listed[-limit:], "more": len(listed) > limit, "read": read}

    def _send(self, body: dict[str, Any]) -> dict[str, Any]:
        user, files, thread, client_id = (
            body["user"], body["files"], body["thread"], body["client_id"],
        )
        found = self._member(user, body["conversation"])
        if len(client_id.encode()) > 256 or len(files) > self.limits["files_per_message"]:
            raise RefusedError(400, "too many files, or more than 256 bytes of client_id")
        self._text(body["text"], len(files))
        self._previews(body["previews"])
        for sent in self.messages.values():
            if client_id and (sent["client_id"], sent["sender"], sent["conversation"]) == (
                client_id, user, found["id"],
            ):
                return {"message": sent}
        root = self._root(found["id"], thread) if thread else None
        attached: list[dict[str, Any]] = []
        for file in files:
            entry = self._files.get(file)
            if entry is None:
                raise RefusedError(404, "no such file")
            if entry in attached or entry["message"] or (entry["user"], entry["conversation"]) != (
                user, found["id"],
            ):
                raise RefusedError(
                    400, "a file must be the sender's own upload to the conversation that no "
                    "message carries yet",
                )
            attached.append(entry)
        message = {
            "id": self._next(), "conversation": found["id"], "sender": user, "ts": now(),
            "text": body["text"], "thread": thread, "replies": 0, "last_reply": 0, "edited": 0,
            "deleted": 0, "rev": 0, "client_id": client_id,
            "files": [entry["file"] for entry in attached], "reactions": [],
            "previews": body["previews"],
        }
        for entry in attached:
            entry["message"] = message["id"]
        self.messages[message["id"]] = message
        self._event("message", found["id"], message=message)
        if root is not None:
            self._recount(root)
        return {"message": message}

    def _edit(self, body: dict[str, Any]) -> dict[str, Any]:
        message = self._message(body["user"], body["message"])
        if message["sender"] != body["user"]:
            raise RefusedError(403, "only its sender can edit a message")
        if message["deleted"]:
            raise RefusedError(409, "the message was deleted")
        if body["text"] is None and body["previews"] is None:
            raise RefusedError(400, "an edit needs text or previews")
        text = message["text"] if body["text"] is None else body["text"]
        previews = message["previews"] if body["previews"] is None else body["previews"]
        if text != message["text"]:
            self._text(text, len(message["files"]))
        self._previews(previews)
        if (text, previews) != (message["text"], message["previews"]):
            if text != message["text"]:
                message["edited"] = now()
            message["text"], message["previews"] = text, previews
            self._event("edit", message["conversation"], message=message)
        return {"message": message}

    def _delete(self, body: dict[str, Any]) -> dict[str, Any]:
        message = self._message(body["user"], body["message"])
        if message["sender"] != body["user"]:
            raise RefusedError(403, "only its sender can delete a message")
        if not message["deleted"]:
            for file in message["files"]:
                del self._files[file["id"]]
            self._reactions.pop(message["id"], None)
            message.update(text="", files=[], reactions=[], previews=[], deleted=now())
            self._event("delete", message["conversation"], message=message)
            if message["thread"]:
                self._recount(self.messages[message["thread"]])
        return {"message": message}

    def _react(self, body: dict[str, Any]) -> dict[str, Any]:
        user, emoji, on = body["user"], body["emoji"], body["on"]
        message = self._message(user, body["message"])
        if not label(emoji, 64):
            raise RefusedError(400, "emoji must be 1 to 64 bytes")
        rows = self._reactions.setdefault(message["id"], [])
        used = {each for each, _ in rows}
        if on and message["deleted"]:
            raise RefusedError(409, "the message was deleted")
        if on and emoji not in used and len(used) >= 50:
            raise RefusedError(400, "a message takes at most 50 different emoji")
        if on != ((emoji, user) in rows):
            if on:
                rows.append((emoji, user))
            else:
                rows.remove((emoji, user))
            grouped: dict[str, list[str]] = {}
            for each, who in rows:
                grouped.setdefault(each, []).append(who)
            message["reactions"] = [
                {"emoji": each, "users": users} for each, users in grouped.items()
            ]
            self._event("react", message["conversation"], message=message)
        return {"message": message}

    def _read(self, body: dict[str, Any]) -> dict[str, Any]:
        user, mark = body["user"], body["message"]
        found = self._member(user, body["conversation"])
        if mark and self.messages.get(mark, {}).get("conversation") != found["id"]:
            raise RefusedError(404, "no such message")
        if self._reads.get((found["id"], user), 0) != mark:
            self._reads[(found["id"], user)] = mark
            self._event("read", found["id"], read={"user": user, "message": mark})
        return {"read": mark}

    def _upload(self, query: dict[str, str], sent: bytes) -> dict[str, Any]:
        conversation = number(query, "conversation", 1, 1 << 62)
        if len(sent) > self.limits["file_bytes"]:
            raise RefusedError(413, f"the file is larger than {self.limits['file_bytes']} bytes")
        user = query.get("user", "")
        found = self._member(user, conversation)
        name, kind = query.get("name", ""), query.get("type") or "application/octet-stream"
        if not (label(name, 255) and label(kind, 255)):
            raise RefusedError(
                400, "name and type must be 1 to 255 bytes without control characters",
            )
        meta = query.get("meta") or "{}"
        try:
            described = parsed(meta) if len(meta.encode()) <= 2048 else None
        except ValueError:
            described = None
        if not isinstance(described, dict):
            raise RefusedError(400, "meta must be a JSON object of at most 2048 bytes")
        if sum(len(entry["data"]) for entry in self._files.values()) + len(sent) > self.quota:
            raise RefusedError(507, f"the files of this workspace would exceed {self.quota} bytes")
        stored = self._next()
        file = {"id": stored, "name": name, "type": kind, "size": len(sent), "meta": described}
        self._files[stored] = {
            "file": file, "data": sent, "user": user, "conversation": found["id"], "message": 0,
        }
        return {"file": file}

    def _download(self, file: str, query: dict[str, str]) -> bytes:
        user, found = query.get("user", ""), whole(file)
        if found is None:
            raise RefusedError(400, "the file id must be a number, and the query well-formed")
        entry = self._files.get(found)
        if entry is None:
            raise RefusedError(404, "no such file")
        self._member(user, entry["conversation"])
        if not entry["message"] and entry["user"] != user:
            raise RefusedError(404, "no such file")
        return cast(bytes, entry["data"])

    def _after(self, after: int) -> list[dict[str, Any]]:
        """Return the events with a number above *after*."""
        return [event for event in self._events if event["seq"] > after]

    def _stream(self, query: dict[str, str]) -> dict[str, Any]:
        after, wait = number(query, "after", -1, 1 << 62), number(query, "wait", 0, 25)
        last = self._events[-1]["seq"] if self._events else 0
        if after < 0 or after > last:
            return {"events": [], "next": last}
        self._changed.wait_for(functools.partial(self._after, after), timeout=wait)
        found = self._after(after)[:200]
        return {"events": found, "next": found[-1]["seq"] if found else after}
