# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The user chat: the bridge between a page and the chat store of the KISS tunnel server.

The users of a machine (:mod:`kiss.server.users`) chat with each other in an
editor tab of the web app.  Their messages and files are stored on the KISS
tunnel server, in the workspace of the account this machine is signed in to
it with; the page speaks to the daemon only.  The machines signed in with
one account share that workspace, so a user also chats with the users of the
other machines of the account, and with themself: their notes, a
conversation that nobody else is in.  :class:`UserChat` is the
daemon's part: it carries a page's ``userChat*`` commands out against the
tunnel server's chat routes (``/v1/chat/*``) as the user of the page's
connection, answers the page with events, and passes on what the tunnel
server's event stream says was written to the pages of the users it concerns.

Every request carries the tunnel server's token of this machine.  Neither the
token nor a text of the tunnel server's reaches a log or a page: a failure is
logged by the kind of its error and told to the page in the daemon's own
words (:class:`ChatError`).

Threads: :meth:`UserChat.handle` is called on the server's event loop and
never waits.  It takes the chunks of an upload there, in the order they
arrive, and hands every command that asks the tunnel server to a pool of
worker threads, which carry out the commands of one connection one at a
time, in the order it sent them (two messages typed one after the other are
stored in that order), and those of different connections side by side.
The transfer of a file takes long and has workers of its own, so no message
waits for one.  No request to the tunnel server is made on the event loop
and none while a lock is held.  One more thread reads the event stream.
"""

from __future__ import annotations

import base64
import collections
import functools
import http.client
import json
import logging
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any, NamedTuple, TypeGuard

from kiss.agents.sorcar import machines
from kiss.server import http_deadline, link_preview, sidebar_panels, tunnel_backends, users
from kiss.server.commands import broadcast_to_conn

logger = logging.getLogger(__name__)

CHUNK_BYTES = 196_608
"""The most bytes of a file in one ``userChatUpload`` or ``userChatFile``."""
UPLOADS_PER_CONNECTION = 3
PAGE_MESSAGES = 50
"""The messages of one page of a conversation."""
WORKERS = 8
"""Connections whose commands are carried out at once; the tunnel server serves a
machine 32 requests at once, the transfers and the event stream among them."""
TRANSFERS = 4
"""Files on their way to the tunnel server or from it at once."""
LOOKUPS = 2
"""Messages whose links are looked up at once (:mod:`kiss.server.link_preview`)."""
RELAY_TIMEOUT_SECONDS = 15.0
"""What a request to the tunnel server has in all; a file and the event stream have more."""
STEP_TIMEOUT_SECONDS = 30.0
"""What one step of a request may take at most: connecting, a write, a read."""
TRANSFER_BASE_SECONDS = 30.0
"""What the transfer of a file has in all, besides a second for every 64 KiB a file may have."""
ANSWER_MAX_BYTES = 8 * 1024 * 1024
"""The longest answer that is read: the megabyte of messages the tunnel server puts in one."""
POLL_WAIT_SECONDS = 25
"""How long the tunnel server holds a request for events back while there is none."""
POLL_GRACE_SECONDS = 5.0
BACKOFF_FIRST_SECONDS = 1.0
BACKOFF_MOST_SECONDS = 60.0
"""The pause after a failed request for events: it doubles from the first to the most."""
EVENTS_KEPT_SECONDS = 86_400.0
"""How long the tunnel server keeps an event.  A stream whose last request is
older (the machine slept) cannot tell what it missed, and starts over."""
DEFAULT_LIMITS = {"file_bytes": 26_214_400, "text_chars": 40_000, "files_per_message": 10}
"""The tunnel server's limits, for one that names none."""
FILE_BYTES_MOST = 1 << 30
"""The largest file this daemon passes on, whatever the tunnel server allows."""
MACHINE_USERS_SECONDS = 5.0
"""How long the users of the registered machines are remembered before they are asked again."""

TEXTS = {
    "signed_out": "Chat needs this machine to be signed in to the KISS tunnel server.",
    "unavailable": "The KISS tunnel server cannot be reached; try again later.",
    "forbidden": "You are not allowed to do that in this conversation.",
    "not_found": "That conversation, message or file does not exist any more.",
    "too_large": "That file is larger than the tunnel server accepts.",
    "quota": "The chat storage of this account is full; delete messages or files to make room.",
    "rate": "Too many requests at once; try again in a moment.",
    "invalid": "The tunnel server did not accept that.",
}
"""What a page is told for each code of a ``userChatError``."""
NO_CHAT = "This KISS tunnel server has no chat yet."
NO_NOTES = "This KISS tunnel server keeps no notes yet."
DELETED = "That message was deleted."
NOT_A_USER = (
    "You can chat only with the users of this machine and of the other machines of its account."
)
TOO_MANY_UPLOADS = "Three files are being uploaded already; wait for one to finish."
BAD_UPLOAD = "The file did not arrive as it was sent; attach it again."

_CODES = {
    400: "invalid", 401: "signed_out", 403: "forbidden",
    413: "too_large", 429: "rate", 507: "quota",
}
"""The code of each status the tunnel server refuses a request with; any other
status is ``unavailable``, and 404, 405 and 409 depend on more (:func:`_refusal`)."""
_NAMING = ("peer", "conversation", "clientId", "message", "uploadId", "file")
"""The fields of a command that a ``userChatError`` repeats, to name what failed."""


class ChatError(Exception):
    """A chat command that failed: the ``userChatError`` its page is answered.

    Attributes:
        code: One of the keys of :data:`TEXTS`.
        text: What the user is told.
    """

    def __init__(self, code: str, text: str = "") -> None:
        """Create the failure *code*, told with *text* (the code's own text when empty)."""
        super().__init__(code)
        self.code = code
        self.text = text or TEXTS[code]


class _Login(NamedTuple):
    """The tunnel server this machine is signed in to and the machine's token.  Never logged."""

    url: str
    token: str


class _Upload:
    """A file on its way from a page to the tunnel server.

    Attributes:
        conversation: The conversation it is uploaded to.
        name: Its file name.
        mime: Its media type.
        meta: What the page says about it (a JSON object).
        size: The bytes the page said it has.
        data: The bytes that came so far.
        seq: The number of the chunk that comes next.
        whole: Whether the last chunk came.
        asked: The command that brought the last chunk, without the chunk, once the
            file waits for a worker to send it; empty before.
        sending: Whether a worker is sending it to the tunnel server.
        dropped: Whether it was cancelled, or its page went away, while it was sent.
    """

    def __init__(self, cmd: dict[str, Any], most: int) -> None:
        """Start the upload that *cmd*, its first chunk, describes.

        Raises:
            ChatError: ``too_large`` for a file of more than *most* bytes,
                ``invalid`` for a description that is none.
        """
        self.conversation, self.name, self.mime = cmd["conversation"], cmd["name"], cmd["mime"]
        self.meta, self.size = cmd.get("meta", {}), cmd["size"]
        described = (
            _is_count(self.conversation) and isinstance(self.name, str)
            and isinstance(self.mime, str) and isinstance(self.meta, dict)
            and _is_count(self.size)
        )
        if not described:
            raise ChatError("invalid", BAD_UPLOAD)
        if self.size > most:
            raise ChatError("too_large")
        self.data = bytearray()
        self.seq = 0
        self.whole = False
        self.asked: dict[str, Any] = {}
        self.sending = False
        self.dropped = False

    def take(self, cmd: dict[str, Any]) -> None:
        """Add the chunk *cmd* carries.

        Raises:
            ChatError: ``invalid`` for a chunk that is not the next one,
                is no base64 of at most :data:`CHUNK_BYTES` bytes, takes
                the file over its size or ends it short of it.
        """
        data = cmd["data"]
        if self.whole or cmd["seq"] != self.seq or not isinstance(data, str):
            raise ChatError("invalid", BAD_UPLOAD)
        try:
            chunk = base64.b64decode(data[: CHUNK_BYTES * 2], validate=True)
        except ValueError:
            raise ChatError("invalid", BAD_UPLOAD) from None
        size, last = len(self.data) + len(chunk), bool(cmd["last"])
        if len(chunk) > CHUNK_BYTES or size > self.size or (last and size < self.size):
            raise ChatError("invalid", BAD_UPLOAD)
        self.data += chunk
        self.whole = last
        self.seq += 1


class _FileStream:
    """Passes a file on to the page that asked for it, chunk by chunk, as it arrives.

    A chunk is held back until the next one comes, so that the last one
    can say that it is the last.
    """

    def __init__(self, send: Callable[[dict[str, Any]], None], file: int, most: int) -> None:
        """Create the stream of the file with the id *file*.

        Args:
            send: Sends an event to the page.
            file: The id the page asked for.
            most: The bytes after which the file is too large to pass on.
        """
        self._send = send
        self._file = file
        self._most = most
        self._held: bytes | None = None
        self._seq = 0
        self._bytes = 0

    def take(self, chunk: bytes) -> None:
        """Take the next bytes of the file.

        Raises:
            ChatError: ``too_large`` once the file is longer than a file may be.
        """
        self._bytes += len(chunk)
        if self._bytes > self._most:
            raise ChatError("too_large")
        if self._held is not None:
            self._emit(self._held, False)
        self._held = chunk

    def end(self) -> None:
        """Send the last chunk: the file came whole."""
        self._emit(self._held or b"", True)

    def _emit(self, chunk: bytes, last: bool) -> None:
        """Send *chunk* as the next ``userChatFile``."""
        self._send({
            "type": "userChatFile", "file": self._file, "seq": self._seq,
            "data": base64.b64encode(chunk).decode(), "last": last,
        })
        self._seq += 1


def _is_count(value: object) -> TypeGuard[int]:
    """Whether *value* is a whole number that is not negative (and no boolean)."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _json_object(raw: bytes) -> dict[str, Any] | None:
    """Return the JSON object that *raw* is; ``None`` for anything else, or for too much."""
    try:
        answer = json.loads(raw) if len(raw) <= ANSWER_MAX_BYTES else None
    except (ValueError, RecursionError):
        answer = None
    return answer if isinstance(answer, dict) else None


def _refusal(status: int, answer: dict[str, Any] | None) -> ChatError:
    """Return what an answer of the tunnel server that is not the one asked for means.

    Args:
        status: Its HTTP status.
        answer: The JSON object it carries, if it carries one.

    Returns:
        The failure to tell the page.  A 404 that says what is missing
        (``{"error": ...}``, as the chat routes answer) is ``not_found``;
        a 404 that does not, and a 405, come from a tunnel server without
        the chat routes.  A 200 that got here was not understood.
    """
    if status == 404 and answer is not None and "error" in answer:
        return ChatError("not_found")
    if status in (404, 405):
        return ChatError("unavailable", NO_CHAT)
    if status == 409:  # the one conflict of the chat routes
        return ChatError("invalid", DELETED)
    return ChatError(_CODES.get(status, "unavailable"))


def _answer(status: int, raw: bytes) -> dict[str, Any]:
    """Return the JSON object the tunnel server answered with 200.

    Raises:
        ChatError: What any other answer means (:func:`_refusal`).
    """
    answer = _json_object(raw)
    if status != 200 or answer is None:
        raise _refusal(status, answer)
    return answer


def _part(answer: dict[str, Any], name: str, kind: type) -> Any:
    """Return the part *name* of an answer of the tunnel server, which is a *kind*.

    Raises:
        ChatError: ``unavailable`` when the answer has no such part: it
            is not one this daemon understands.
    """
    value = answer.get(name)
    if not isinstance(value, kind):
        raise ChatError("unavailable")
    return value


def _members(described: dict[str, Any]) -> list[str]:
    """Return the ``members`` of a conversation or an event the tunnel server describes.

    Raises:
        ChatError: ``unavailable`` when they are not a list of user ids.
    """
    members: list[str] = _part(described, "members", list)
    if not all(isinstance(member, str) for member in members):
        raise ChatError("unavailable")
    return members


def _limit(announced: object, name: str) -> int:
    """Return the limit *name* that the tunnel server announced; the default when it named none."""
    value = announced.get(name) if isinstance(announced, dict) else None
    return value if _is_count(value) else DEFAULT_LIMITS[name]


def _sharing_users(name: str, owner: str) -> list[str]:
    """Return the users of the registered machine *name* if it shares the chat of *owner*.

    The machine is asked for its users as the Users subpanel asks it
    (``getUsers``).  It shares the chat when it is signed in to the tunnel
    server with the account this machine is: its owner is *owner*.  A
    machine of another account, one that is signed out and one that does not
    answer have nobody to chat with from here.

    Args:
        name: The name the machine is registered with.
        owner: The owner of this machine.
    """
    listed = sidebar_panels.machine_panel_reply(name, {"type": "getUsers"}).get("users")
    rows = [row for row in listed if isinstance(row, dict)] if isinstance(listed, list) else []
    if not (owner and any(row.get("owner") is True and row.get("email") == owner for row in rows)):
        return []
    return [email for email in (users.normalized_email(row.get("email")) for row in rows) if email]


def _exchange(
    login: _Login,
    method: str,
    path: str,
    deadline: http_deadline.Deadline,
    body: bytes | bytearray | None,
    content_type: str,
    sink: Callable[[bytes], None] | None,
) -> tuple[int, bytes]:
    """Make one request to the tunnel server, with the machine's token as the bearer.

    The request ends at *deadline*, which is closed when this returns.  No
    redirect is followed: the token goes to the tunnel server signed in
    to, nowhere else.

    Args:
        login: The tunnel server and the token.
        method: ``GET`` or ``POST``.
        path: The path of the route, with its query.
        deadline: The deadline of this request.
        body: What is sent, if anything.
        content_type: The media type of *body*.
        sink: Takes the body of an answer with the status 200, in chunks
            of at most :data:`CHUNK_BYTES` bytes, instead of it being
            returned.

    Returns:
        The HTTP status and the answer's body, of which no more than a
        byte over :data:`ANSWER_MAX_BYTES` is read; empty for a body that
        went to *sink*.

    Raises:
        OSError: The tunnel server did not answer, or not in time.
        http.client.HTTPException: Its answer was no HTTP.
        ValueError: The token or the URL cannot go into an HTTP request.
        ChatError: What *sink* raised.
    """
    headers = {"Authorization": f"Bearer {login.token}"}
    if body is not None:
        headers["Content-Type"] = content_type
    try:
        request = urllib.request.Request(
            f"{login.url}{path}", data=body, headers=headers, method=method,
        )
        try:
            step = min(deadline.seconds, STEP_TIMEOUT_SECONDS)
            with http_deadline.opener(deadline).open(request, timeout=step) as reply:
                status, raw = int(reply.status), b""
                if sink is None or status != 200:
                    raw = reply.read(ANSWER_MAX_BYTES + 1)
                else:
                    while chunk := reply.read(CHUNK_BYTES):
                        sink(chunk)
                    if reply.length:  # the connection ended before the body did
                        raise http.client.IncompleteRead(b"", reply.length)
        except urllib.error.HTTPError as refused:
            with refused:
                status, raw = refused.code, refused.read(ANSWER_MAX_BYTES + 1)
    finally:
        deadline.close()
    if deadline.expired:  # the bytes that came before the cut are no answer
        raise TimeoutError("the tunnel server did not finish its answer in time")
    return status, raw


class UserChat:
    """The chats between the users of this machine, kept on the KISS tunnel server.

    One per daemon.  :meth:`handle` takes the ``userChat*`` commands of the
    pages, :meth:`wake` tells the event stream that who is here may have
    changed, :meth:`viewer_gone` forgets a connection and :meth:`shutdown`
    ends everything.  All four may be called from any thread.

    The event stream is one request for ``/v1/chat/events`` at a time, for
    the whole daemon.  It is read only while the machine is signed in to
    the tunnel server and a connection that asked for a chat is open (a
    page of the web app asks as soon as it can chat; a client that never
    does has the tunnel server asked nothing), which is looked at before
    every request, so the stream ends within one request of either
    holding no more, and starts again, from the events of then, when
    :meth:`wake` is called and they hold.  One user is enough: what they
    change in their notes reaches their pages by the stream, as does what
    a user of another machine writes them.  A request that fails is tried
    again after a pause that doubles from :data:`BACKOFF_FIRST_SECONDS` to
    :data:`BACKOFF_MOST_SECONDS`.  The
    stream of another login, a stream that starts again, one that failed
    and one that asked nothing for :data:`EVENTS_KEPT_SECONDS` start from
    the events of then (``after=-1``): what was written before is
    unknown, so every connection that has asked for a chat is sent
    ``userChatResync`` and loads its chats again.

    Attributes:
        previews: The fetcher of the link previews of sent messages.  A
            test whose pages are on loopback sets one that may ask there.
    """

    def __init__(self, printer: Any, machine_users: users.Users) -> None:
        """Create the bridge; nothing runs until a page uses it.

        Args:
            printer: The daemon's printer; ``broadcast(event)`` delivers
                an event that carries ``connId`` to that connection only.
            machine_users: The users of this machine and their open pages.
        """
        self._printer = printer
        self._users = machine_users
        self.previews = link_preview.LinkPreviews()
        self._lock = threading.Lock()
        self._pages: set[str] = set()
        self._lanes: dict[str, collections.deque[dict[str, Any]]] = {}
        self._uploads: dict[tuple[str, str], _Upload] = {}
        # The calls of _store that wait for a worker: one for each upload that does, and
        # those left of uploads that were dropped, which the next uploads to wait use.
        self._stores = 0
        self._conversations: dict[tuple[_Login, int], list[str]] = {}
        # When (time.monotonic) the registered machines were asked for
        # their users, and those of the machines that share this
        # machine's chat; replaced in one assignment.
        self._machine_users: tuple[float, frozenset[str]] = (float("-inf"), frozenset())
        self._requests: set[http_deadline.Deadline] = set()
        self._file_bytes = DEFAULT_LIMITS["file_bytes"]
        self._stream: threading.Thread | None = None
        self._changed = threading.Event()
        self._stop = threading.Event()
        self._pool = ThreadPoolExecutor(max_workers=WORKERS, thread_name_prefix="user-chat")
        self._transfers = ThreadPoolExecutor(
            max_workers=TRANSFERS, thread_name_prefix="user-chat-file",
        )
        self._lookups = ThreadPoolExecutor(max_workers=LOOKUPS, thread_name_prefix="link-preview")
        self._handlers: dict[str, Callable[[dict[str, Any], _Login, str], None]] = {
            "userChatList": self._list,
            "userChatOpen": self._open,
            "userChatHistory": self._history,
            "userChatSend": self._send,
            "userChatEdit": self._edit,
            "userChatDelete": self._delete,
            "userChatReact": self._react,
            "userChatRead": self._read,
            "userChatTyping": self._typing,
            "userChatDownload": self._download,
        }

    # ------------------------------------------------------------------
    # What the daemon calls
    # ------------------------------------------------------------------

    def handle(self, cmd: dict[str, Any]) -> None:
        """Take one ``userChat*`` command of a page; its answer comes as an event.

        Returns at once.  The chunks of an upload are taken here, in the
        order they arrive, and so is its cancellation; a command that
        asks the tunnel server is carried out on a worker thread, after
        the commands its connection sent before it (a download beside
        them).  The acting user is the ``user`` the daemon stamped on
        the command.

        Args:
            cmd: The command, validated against the catalog and stamped
                with ``user`` and ``connId``.
        """
        conn_id, kind = cmd["connId"], cmd["type"]
        with self._lock:
            asked_before = conn_id in self._pages
            self._pages.add(conn_id)
        if not asked_before:
            self.wake()  # the events are waited for from now on
        if kind == "userChatUpload":
            self._upload(cmd)
        elif kind == "userChatUploadCancel":
            with self._lock:
                self._drop(self._upload_key(cmd))
        elif kind == "userChatDownload":
            self._submit(self._transfers, self._run, cmd)
        else:
            with self._lock:
                lane = self._lanes.get(conn_id)
                if lane is None:
                    self._lanes[conn_id] = collections.deque([cmd])
                else:  # a worker is carrying out the connection's commands: after them
                    lane.append(cmd)
            if lane is None:
                self._submit(self._pool, self._carry_out, conn_id)

    def wake(self) -> None:
        """Have the event stream look at whether it is needed now.

        Called when a page connected or left, the users of the machine
        changed or the machine signed in to the tunnel server or out of
        it, and by :meth:`handle` when a connection asks for a chat for
        the first time.  Starts the stream's thread at the first call.
        """
        with self._lock:
            if self._stream is None and not self._stop.is_set():
                self._stream = threading.Thread(
                    target=self._follow_events, name="user-chat-events", daemon=True,
                )
                self._stream.start()
        self._changed.set()

    def viewer_gone(self, conn_id: str) -> None:
        """Forget the connection *conn_id*, which closed.

        Its uploads are dropped (:meth:`_drop`), and so are its commands
        that no worker has begun.
        """
        with self._lock:
            self._pages.discard(conn_id)
            self._lanes.get(conn_id, collections.deque()).clear()
            for key in [key for key in self._uploads if key[0] == conn_id]:
                self._drop(key)

    def shutdown(self) -> None:
        """End the event stream and every request under way; the daemon is stopping.

        A command that comes after this is dropped: nobody is answered any more.
        """
        with self._lock:
            self._stop.set()
            requests = list(self._requests)
            self._uploads.clear()
        self._changed.set()
        for deadline in requests:
            deadline.expire()
        self.previews.close()
        for pool in (self._pool, self._transfers, self._lookups):
            pool.shutdown(wait=False, cancel_futures=True)

    def _submit(self, pool: ThreadPoolExecutor, work: Callable[..., None], *args: Any) -> None:
        """Have a thread of *pool* call ``work(*args)``; nothing once the daemon is stopping."""
        with self._lock:
            if not self._stop.is_set():
                pool.submit(work, *args)

    # ------------------------------------------------------------------
    # Answers
    # ------------------------------------------------------------------

    def _reply(self, cmd: dict[str, Any], event: dict[str, Any]) -> None:
        """Send *event* to the connection that sent *cmd*, and to no other."""
        broadcast_to_conn(self._printer, event, cmd["connId"])

    @staticmethod
    def _failure(cmd: dict[str, Any], error: ChatError) -> dict[str, Any]:
        """Return the ``userChatError`` that answers *cmd*: *error*, the command and what failed.

        What failed is named by the fields of :data:`_NAMING` that the
        command has; a request for messages also by its ``thread`` and
        ``before``, as its answer would be.
        """
        event = {
            "type": "userChatError", "text": error.text, "code": error.code,
            "command": cmd["type"],
        }
        for name in _NAMING:
            if name in cmd:
                event[name] = cmd[name]
        if cmd["type"] == "userChatHistory":
            event.update(thread=cmd.get("thread", 0), before=cmd.get("before", 0))
        return event

    def _send_to(self, user: str, event: dict[str, Any]) -> None:
        """Send *event* to every open page of *user*."""
        for conn_id in self._users.connections(user):
            self._printer.broadcast({**event, "connId": conn_id})

    # ------------------------------------------------------------------
    # Requests to the tunnel server
    # ------------------------------------------------------------------

    @staticmethod
    def _login(cmd: dict[str, Any]) -> _Login:
        """Return the tunnel-server login that *cmd* is carried out with.

        Raises:
            ChatError: ``signed_out`` when the machine is not signed in to
                the tunnel server or the command's connection has no user.
        """
        login = _Login(*tunnel_backends.relay_token())
        if not (cmd["user"] and login.token):
            raise ChatError("signed_out")
        return login

    def _reach(
        self,
        login: _Login,
        method: str,
        path: str,
        seconds: float,
        body: bytes | bytearray | None = None,
        content_type: str = "",
        sink: Callable[[bytes], None] | None = None,
        level: int = logging.WARNING,
    ) -> tuple[int, bytes]:
        """Ask the tunnel server within *seconds*, or less when the daemon stops.

        Args:
            login: The tunnel server and the token.
            method: ``GET`` or ``POST``.
            path: The path of the route, with its query.
            seconds: What the request has in all.
            body: What is sent, if anything.
            content_type: The media type of *body*.
            sink: Takes the body of an answer that is not a refusal (see
                :func:`_exchange`).
            level: The level a failure is logged at.

        Returns:
            The HTTP status and the answer's body.

        Raises:
            ChatError: ``unavailable`` when the tunnel server cannot be
                asked or did not answer in time (logged by the kind of
                the error), and what *sink* raised.
        """
        try:
            deadline = http_deadline.Deadline(seconds)
            with self._lock:
                self._requests.add(deadline)
                if self._stop.is_set():
                    deadline.expire()
            try:
                return _exchange(login, method, path, deadline, body, content_type, sink)
            finally:
                with self._lock:
                    self._requests.discard(deadline)
        except (OSError, RuntimeError, ValueError, http.client.HTTPException) as exc:
            # The text of such an error can quote a status line in which the
            # tunnel server reflects the token, or a token that no header can
            # carry: its kind is logged, never its text, and the query of the
            # path, which names a user and a file, is not logged either.
            logger.log(
                level, "User chat: %s%s cannot be asked: %s",
                login.url, path.partition("?")[0], type(exc).__name__,
            )
            raise ChatError("unavailable") from None

    def _ask(self, login: _Login, route: str, body: dict[str, Any]) -> dict[str, Any]:
        """POST *body* to the chat route *route*; return the JSON object it answers.

        Raises:
            ChatError: The request failed or was refused.
        """
        # In UTF-8, as the tunnel server measures a body; a lone surrogate
        # goes as it is, for the tunnel server to refuse.
        encoded = json.dumps(body, ensure_ascii=False).encode("utf-8", "surrogatepass")
        status, raw = self._reach(
            login, "POST", f"/v1/chat/{route}", RELAY_TIMEOUT_SECONDS, encoded, "application/json",
        )
        return _answer(status, raw)

    def _transfer_seconds(self) -> float:
        """Return what the transfer of a file has in all: what the tunnel server gives it."""
        return TRANSFER_BASE_SECONDS + self._file_bytes / 65536

    # ------------------------------------------------------------------
    # Commands that ask the tunnel server (worker threads)
    # ------------------------------------------------------------------

    def _carry_out(self, conn_id: str) -> None:
        """Carry out the commands that wait for the connection *conn_id*, in their order."""
        while True:
            with self._lock:
                lane = self._lanes[conn_id]
                if not lane:
                    del self._lanes[conn_id]
                    return
                cmd = lane.popleft()
            self._run(cmd)

    def _run(self, cmd: dict[str, Any]) -> None:
        """Carry out *cmd* as its user; a failure is answered as ``userChatError``.

        Not the failure of ``userChatTyping``: typing is said on a
        best-effort basis, and its failure is nothing the user can act on.
        """
        try:
            self._handlers[cmd["type"]](cmd, self._login(cmd), cmd["user"])
        except ChatError as error:
            if cmd["type"] == "userChatTyping":
                logger.debug("User chat: a typing notice was not passed on (%s)", error.code)
            else:
                self._reply(cmd, self._failure(cmd, error))

    def _remember(self, login: _Login, conversation: int, members: list[str]) -> None:
        """Remember who is in *conversation*, for the typing notices."""
        with self._lock:
            self._conversations[(login, conversation)] = members

    def _direct(self, login: _Login, user: str) -> list[tuple[int, str, dict[str, Any]]]:
        """Ask for the conversations of *user*; return the direct ones and the user's notes.

        Returns:
            Per conversation between *user* and one other: its id, the
            other member and what the tunnel server says about it.  The
            same for the notes of *user*, whose other member is *user*.
        """
        listed = _part(self._ask(login, "list", {"user": user}), "conversations", list)
        direct = []
        for entry in listed:
            if not isinstance(entry, dict):
                raise ChatError("unavailable")
            conversation, members = _part(entry, "id", int), _members(entry)
            self._remember(login, conversation, members)
            if entry.get("kind") == "dm" and len(members) == 2 and user in members:
                peer = members[1] if members[0] == user else members[0]
                direct.append((conversation, peer, entry))
            elif entry.get("kind") == "note" and members == [user]:
                direct.append((conversation, user, entry))
        return direct

    def _on_other_machine(self, peer: str) -> bool:
        """Whether *peer* is a user of a registered machine that shares this machine's chat.

        Every registered machine is asked (:func:`_sharing_users`), one
        after the other; what they answer is remembered for
        :data:`MACHINE_USERS_SECONDS`, so the chats a page opens together
        ask once.
        """
        asked, found = self._machine_users
        if time.monotonic() - asked >= MACHINE_USERS_SECONDS:
            own = self._users.owner()
            found = frozenset(
                user
                for machine in machines.load_machines()
                for user in _sharing_users(machine.name, own)
            )
            self._machine_users = (time.monotonic(), found)
        return peer in found

    def _may_chat(self, login: _Login, user: str, peer: str) -> bool:
        """Whether *user* may open the conversation with *peer*.

        With themself (their notes), with a user of this machine, with
        whoever they have a conversation with already (a user of another
        machine of the account who wrote first, be this machine
        registered there or not) and with a user of a machine that is
        registered here and shares this machine's chat
        (:meth:`_on_other_machine`).  Asked in this order: each asks
        more than the one before, the tunnel server and then the
        machines.
        """
        return bool(peer) and (
            peer == user
            or self._users.in_roster(peer)
            or any(peer == partner for _, partner, _ in self._direct(login, user))
            or self._on_other_machine(peer)
        )

    def _list(self, cmd: dict[str, Any], login: _Login, user: str) -> None:
        """``userChatList``: the user's direct conversations and notes, with their unread counts.

        The notes are the entry whose ``peer`` is the user; nothing in
        them is ever unread.
        """
        conversations = [
            {
                "conversation": conversation, "peer": peer,
                "unread": entry.get("unread", 0), "last": entry.get("last"),
            }
            for conversation, peer, entry in self._direct(login, user)
        ]
        self._reply(cmd, {"type": "userChatConversations", "conversations": conversations})

    def _page(
        self, login: _Login, user: str, conversation: object, before: object, thread: object,
    ) -> dict[str, Any]:
        """Ask for a page of messages; return its ``messages``, ``more`` and ``read``."""
        answer = self._ask(login, "history", {
            "user": user, "conversation": conversation, "before": before,
            "limit": PAGE_MESSAGES, "thread": thread,
        })
        return {
            "messages": _part(answer, "messages", list),
            "more": bool(answer.get("more")),
            "read": _part(answer, "read", dict),
        }

    def _open(self, cmd: dict[str, Any], login: _Login, user: str) -> None:
        """``userChatOpen``: the conversation with a user, or the user's own notes, and its end.

        The ``peer`` is whoever :meth:`_may_chat` allows; the user
        themself opens their notes, which the tunnel server keeps as a
        conversation with one member.  A tunnel server from before the
        notes refuses them as a malformed request, which is told as
        :data:`NO_NOTES`.
        """
        peer = users.normalized_email(cmd["peer"])
        if not self._may_chat(login, user, peer):
            raise ChatError("forbidden", NOT_A_USER)
        try:
            opened = self._ask(login, "open", {"user": user, "members": [user, peer]})
        except ChatError as error:
            if peer == user and error.code == "invalid":
                raise ChatError("unavailable", NO_NOTES) from None
            raise
        described = _part(opened, "conversation", dict)
        conversation, members = _part(described, "id", int), _members(described)
        self._remember(login, conversation, members)
        announced = opened.get("limits")
        self._file_bytes = min(_limit(announced, "file_bytes"), FILE_BYTES_MOST)
        self._reply(cmd, {
            "type": "userChatOpened", "peer": cmd["peer"], "conversation": conversation,
            "members": members, **self._page(login, user, conversation, 0, 0),
            "limits": {
                "fileBytes": self._file_bytes,
                "textChars": _limit(announced, "text_chars"),
                "filesPerMessage": _limit(announced, "files_per_message"),
            },
        })

    def _history(self, cmd: dict[str, Any], login: _Login, user: str) -> None:
        """``userChatHistory``: an earlier page of a conversation, or the messages of a thread."""
        before, thread = cmd.get("before", 0), cmd.get("thread", 0)
        self._reply(cmd, {
            "type": "userChatHistory", "conversation": cmd["conversation"], "thread": thread,
            "before": before, **self._page(login, user, cmd["conversation"], before, thread),
        })

    def _send(self, cmd: dict[str, Any], login: _Login, user: str) -> None:
        """``userChatSend``: a new message; its links are looked up once it is sent."""
        client_id = cmd.get("clientId", "")
        sent = self._ask(login, "send", {
            "user": user, "conversation": cmd["conversation"], "text": cmd.get("text", ""),
            "files": cmd.get("files", []), "thread": cmd.get("thread", 0),
            "client_id": client_id,
        })
        message = _part(sent, "message", dict)
        self._reply(cmd, {
            "type": "userChatSent", "conversation": cmd["conversation"],
            "clientId": client_id, "message": message,
        })
        text = message.get("text")
        if isinstance(text, str) and not message.get("previews") and link_preview.links(text):
            self._submit(self._lookups, self._look_up, login, user, message.get("id"), text)

    def _look_up(self, login: _Login, user: str, message: object, text: str) -> None:
        """Look the links of a sent message up and store their previews with it."""
        previews = self.previews.previews(text)
        if previews:
            try:
                self._ask(login, "edit", {"user": user, "message": message, "previews": previews})
            except ChatError:
                pass  # deleted meanwhile, or the tunnel server is away: no preview

    def _edit(self, cmd: dict[str, Any], login: _Login, user: str) -> None:
        """``userChatEdit``: another text, other previews, or both."""
        change: dict[str, Any] = {
            name: cmd[name] for name in ("text", "previews") if name in cmd
        }
        self._ask(login, "edit", {"user": user, "message": cmd["message"], **change})

    def _delete(self, cmd: dict[str, Any], login: _Login, user: str) -> None:
        """``userChatDelete``: the message is gone for everyone."""
        self._ask(login, "delete", {"user": user, "message": cmd["message"]})

    def _react(self, cmd: dict[str, Any], login: _Login, user: str) -> None:
        """``userChatReact``: put an emoji on a message or take it off."""
        self._ask(login, "react", {
            "user": user, "message": cmd["message"], "emoji": cmd["emoji"], "on": cmd["on"],
        })

    def _read(self, cmd: dict[str, Any], login: _Login, user: str) -> None:
        """``userChatRead``: how far the user has read."""
        self._ask(login, "read", {
            "user": user, "conversation": cmd["conversation"], "message": cmd["message"],
        })

    def _typing(self, cmd: dict[str, Any], login: _Login, user: str) -> None:
        """``userChatTyping``: tell the pages of the other members; nothing is stored.

        The pages of this machine, that is: a member on another machine is
        not told, and the notes of a user have no other member to tell.
        """
        conversation = cmd["conversation"]
        if not _is_count(conversation):
            raise ChatError("invalid")
        with self._lock:
            members = self._conversations.get((login, conversation))
        if members is None:  # not opened since the daemon started: ask who is in it
            self._direct(login, user)
            with self._lock:
                members = self._conversations.get((login, conversation))
        if members is None:
            raise ChatError("not_found")
        if user not in members:
            raise ChatError("forbidden")
        for member in members:
            if member != user:
                self._send_to(
                    member, {"type": "userChatTyping", "conversation": conversation, "user": user},
                )

    def _download(self, cmd: dict[str, Any], login: _Login, user: str) -> None:
        """``userChatDownload``: the bytes of a file, in chunks, to the page that asked."""
        file = cmd["file"]
        if not _is_count(file):
            raise ChatError("invalid")
        stream = _FileStream(functools.partial(self._reply, cmd), file, self._file_bytes)
        query = urllib.parse.urlencode({"user": user}, errors="surrogatepass")
        status, raw = self._reach(
            login, "GET", f"/v1/chat/files/{file}?{query}", self._transfer_seconds(),
            sink=stream.take,
        )
        if status != 200:
            raise _refusal(status, _json_object(raw))
        stream.end()

    # ------------------------------------------------------------------
    # Uploads
    # ------------------------------------------------------------------

    @staticmethod
    def _upload_key(cmd: dict[str, Any]) -> tuple[str, str]:
        """Return what names the upload of *cmd*: its connection and the id the page gave it."""
        return cmd["connId"], str(cmd["uploadId"])

    def _upload(self, cmd: dict[str, Any]) -> None:
        """``userChatUpload``: take the next chunk of a file; store the file once it is whole.

        Runs on the event loop, so the chunks of a connection are taken
        in the order it sent them.  The chunks are kept in memory, at
        most the bytes the tunnel server stores of a file and
        :data:`UPLOADS_PER_CONNECTION` files of a connection at once: an
        upload counts from its first chunk until its bytes are let go,
        when the tunnel server has the file or when the upload is dropped
        before a worker sends it (:meth:`_drop`).  A whole upload waits
        among the uploads for a worker, and nowhere else: the calls of
        :meth:`_store` that wait hold nothing, and one more is made only
        when fewer of them wait than uploads do.
        """
        key = self._upload_key(cmd)
        try:
            if cmd["seq"] == 0:  # before the bytes come: is there anyone to store them for?
                self._login(cmd)
            with self._lock:
                upload = self._uploads.get(key)
                if upload is None and cmd["seq"] == 0:
                    under_way = sum(conn_id == key[0] for conn_id, _ in self._uploads)
                    if under_way >= UPLOADS_PER_CONNECTION:
                        raise ChatError("rate", TOO_MANY_UPLOADS)
                    upload = _Upload(cmd, self._file_bytes)
                    self._uploads[key] = upload
                if upload is None:  # a chunk of an upload that was dropped
                    raise ChatError("invalid", BAD_UPLOAD)
                try:
                    upload.take(cmd)
                except ChatError:
                    self._drop(key)
                    raise
        except ChatError as error:
            self._reply(cmd, self._failure(cmd, error))
            return
        self._reply(
            cmd, {"type": "userChatUploadAck", "uploadId": cmd["uploadId"], "seq": cmd["seq"]},
        )
        if not upload.whole:
            return
        with self._lock:  # after the ack: the file's answer follows that of its last chunk
            upload.asked = {name: value for name, value in cmd.items() if name != "data"}
            if self._stores >= len(self._waiting()):
                return  # a call that was made for an upload dropped since will send it
            self._stores += 1
        self._submit(self._transfers, self._store)

    def _waiting(self) -> list[tuple[tuple[str, str], _Upload]]:
        """Return the whole uploads that no worker has begun to send (the lock is held)."""
        return [
            (key, upload) for key, upload in self._uploads.items()
            if upload.asked and not upload.sending
        ]

    def _drop(self, key: tuple[str, str]) -> None:
        """Forget the upload *key*, if there is one: nobody waits for its file any more.

        Called with the lock held, when the upload is cancelled, its
        connection went away or a chunk of it did not arrive as sent.
        Nothing is kept of it and it is never sent, unless a worker is
        sending it: then its bytes are held, and the upload is counted
        among those of its connection, until that request has ended.
        """
        upload = self._uploads.get(key)
        if upload is not None and upload.sending:
            upload.dropped = True
        else:
            self._uploads.pop(key, None)

    def _store(self) -> None:
        """Send an upload that waits to the tunnel server and tell its page the file.

        Runs on a worker thread.  There is none to send when the upload
        the call was made for was dropped before a worker got to it.
        One that is dropped while it is sent is told nobody; the tunnel
        server then has a file that no message carries, which it deletes
        after a day: it has no route to delete such a file with.
        """
        with self._lock:
            self._stores -= 1
            waiting = self._waiting()
            if not waiting:
                return
            key, upload = waiting[0]
            del waiting  # the others are not held here: dropped, their bytes go at once
            upload.sending = True
        cmd = upload.asked
        try:
            event = {
                "type": "userChatUploaded", "uploadId": cmd["uploadId"],
                "file": self._stored(self._login(cmd), cmd["user"], upload),
            }
        except ChatError as error:
            event = self._failure(cmd, error)
        with self._lock:
            # No longer among the uploads when the daemon stopped meanwhile.
            waited_for = self._uploads.pop(key, None) is upload and not upload.dropped
        if waited_for:
            self._reply(cmd, event)

    def _stored(self, login: _Login, user: str, upload: _Upload) -> dict[str, Any]:
        """POST the bytes of *upload* to the tunnel server; return the file it made of them."""
        query = urllib.parse.urlencode({
            "conversation": upload.conversation, "user": user, "name": upload.name,
            "type": upload.mime, "meta": json.dumps(upload.meta, ensure_ascii=False),
        }, errors="surrogatepass")
        status, raw = self._reach(
            login, "POST", f"/v1/chat/files?{query}", self._transfer_seconds(),
            upload.data, "application/octet-stream",
        )
        stored: dict[str, Any] = _part(_answer(status, raw), "file", dict)
        return stored

    # ------------------------------------------------------------------
    # The event stream (its own thread)
    # ------------------------------------------------------------------

    def _stream_login(self) -> _Login | None:
        """Return the login whose events pages wait for; ``None`` while none does.

        One does while the machine is signed in to the tunnel server and
        a connection that asked for a chat is open.
        """
        login = _Login(*tunnel_backends.relay_token())
        with self._lock:
            asked = bool(self._pages)
        if login.token and asked:
            return login
        return None

    def _follow_events(self) -> None:
        """Read the event stream whenever it is needed, until the daemon stops."""
        while True:
            # Cleared before the look, so that a change during it is not missed.
            self._changed.clear()
            if self._stop.is_set():
                return
            login = self._stream_login()
            if login is None:
                self._changed.wait()
            else:
                self._read_events(login)

    def _read_events(self, login: _Login) -> None:
        """Read the event stream of *login* for as long as it is the one that is needed."""
        after, pause, asked = -1, 0.0, time.time()
        while not self._stop.is_set() and self._stream_login() == login:
            if time.time() - asked > EVENTS_KEPT_SECONDS:
                after = -1  # the machine slept: the events since then may be deleted
            asked = time.time()
            try:
                events, following = self._events(login, after)
                if after == -1:
                    self._resync()
                for event in events:
                    self._pass_on(login, event)
            except ChatError as error:
                # What is written from now on is not known: start over from the
                # events of then, and the pages load their chats again.
                if not (pause or self._stop.is_set()):  # said once for the time it fails
                    logger.warning(
                        "User chat: the event stream of %s failed (%s); it is tried again",
                        login.url, error.code,
                    )
                after = -1
                pause = min(pause * 2, BACKOFF_MOST_SECONDS) or BACKOFF_FIRST_SECONDS
                self._stop.wait(pause)
                continue
            after, pause = following, 0.0

    def _events(self, login: _Login, after: int) -> tuple[list[Any], int]:
        """Ask for the events after number *after*; return them and the number to ask with next.

        Args:
            login: The tunnel server and the token.
            after: The number of the last event read; -1 for none, which
                is answered at once with the number of the newest event.

        Raises:
            ChatError: The request failed, or its answer is not understood.
        """
        query = urllib.parse.urlencode({"after": after, "wait": POLL_WAIT_SECONDS})
        status, raw = self._reach(
            login, "GET", f"/v1/chat/events?{query}", POLL_WAIT_SECONDS + POLL_GRACE_SECONDS,
            level=logging.DEBUG,  # the stream says that it failed, once
        )
        answer = _answer(status, raw)
        return _part(answer, "events", list), _part(answer, "next", int)

    def _resync(self) -> None:
        """Tell every connection that asked for a chat to load its chats again."""
        with self._lock:
            pages = sorted(self._pages)
        for conn_id in pages:
            self._printer.broadcast({"type": "userChatResync", "connId": conn_id})

    def _pass_on(self, login: _Login, event: object) -> None:
        """Send one event of the stream to the open pages of the conversation's members.

        Raises:
            ChatError: ``unavailable`` for an event that is not understood.
        """
        if not isinstance(event, dict):
            raise ChatError("unavailable")
        conversation, members = _part(event, "conversation", int), _members(event)
        self._remember(login, conversation, members)
        passed = {
            "type": "userChatEvent", "conversation": conversation, "members": members,
            "kind": event.get("type"),
        }
        for name in ("message", "read"):
            if name in event:
                passed[name] = event[name]
        for member in members:
            self._send_to(member, passed)
