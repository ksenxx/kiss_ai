# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The user's own browser for a daemon: where a sign-in page goes, across two daemons too.

A connector's sign-in page belongs in the browser the user is signed
in to everything with: the one of the machine they sit at.  That is
not always the machine that runs the task.  The web app's page talks
to a daemon "L" on the user's machine; a chat tab bound to a registered
machine runs its tasks on that machine's daemon "R", over a stream
socket L dialled (:class:`~kiss.server.machine_stream.MachineStream`).
The connector, its credentials and its redirect listener live on R,
the browser on L's machine.  This module is both ends of what joins
them.

**R, the daemon that runs the task** (on one machine: the only daemon
there is) has one :class:`UserBrowser`.  Its :meth:`~UserBrowser.open`
is the daemon's sign-in opener
(:func:`kiss.core.browser_handoff.set_user_browser_opener`) and its
:meth:`~UserBrowser.call` the relay of ``use_my_chrome``
(:func:`kiss.agents.sorcar.my_chrome.set_relay`).  A page goes, in this
order: to the daemon the task's chat tab is shown through, when that
daemon said it can take it; to this machine's Chrome through the
bridge extension; and, when the daemon is watched only from elsewhere
(this machine's default browser would open where nobody looks), to
the browser its viewer looks from, as a link in the chat they open
themselves (they are signed in there), or to the streamed Browser
tab when that browser could not complete the page (a sign-in that
ends on a loopback redirect, a file of this machine); else nowhere,
which makes the core try this machine's default browser.

**L, the daemon of the machine the user sits at**, has one
:class:`StreamHost` per stream.  It takes the relay frames off the
stream before they reach a page, serves each on a worker thread and
answers on the same socket.

The frames, all on a stream socket:

* L to R, in ``auth``: ``"userBrowser": <id of L's process>``.  R
  records it for the connection; an L that sends none is never sent a
  relay frame, and an R that knows none ignores the field.  It is an
  id rather than ``true`` because one daemon dials one stream per bound
  chat tab and one for the machine's views: a page opened off a task
  thread is relayed only when the streams that addressed a chat tab of
  R's owner are all one daemon's.
* R to L ``userBrowserOpen {requestId, url, user}``, answered
  ``userBrowserOpened {requestId, surface, chromeTab}`` (``surface``:
  ``"my_chrome"``, ``"default_browser"`` or ``""`` for nowhere).
  ``user`` is whose task asks: the address R's owner is signed in
  with, empty while R is signed in nowhere.
* R to L ``userChromeCall {requestId, action, args, timeout, user}``,
  answered ``userChromeResult {requestId, data, more}``: ``data`` is a
  piece of the JSON text of ``{"result": ...}`` or ``{"error": "..."}``
  and ``more`` says another piece follows.  A screenshot is megabytes,
  and a stream gives one frame
  :data:`~kiss.agents.sorcar.machines.REQUEST_TIMEOUT` seconds.
* L to R ``userBrowserLoopback {requestId, port, target}``, answered
  ``userBrowserLoopbackReply {requestId, status, contentType, body}``
  (``body`` in base64).  An OAuth sign-in of a public client ends with
  the browser redirected to ``http://localhost:PORT/...``: that
  listener is on R, the browser on L's machine.  When the page L is
  asked to open names such a ``redirect_uri``, L listens on the port
  itself and hands each GET to R, which makes it against its own
  loopback and returns the answer.  A sign-in of L's own machine that
  needs the port takes it (:func:`stop_forwarding`).

Every wait is bounded, and a connection that closes fails the requests
waiting on it at once.

The trust boundary: the browser of a machine is its owner's, and
machines of different accounts can be registered with each other.  R
asks only through a stream that addressed a chat tab of R's own owner
(:meth:`UserBrowser.note_tab`): the daemon of somebody else, a guest's
one included, is sent no page and no call.  L acts only on frames
that arrive on a stream L itself dialled to a machine the user
registered, and not on a request that names the user of another
account (:func:`_names_another`).  A relayed page is
http(s) only.  A relayed Chrome call runs only while L's
``chrome_bridge`` setting is on, and only an action the
``use_my_chrome`` tool has.  R serves a forwarded GET only for a
port it named, in the ``redirect_uri`` of a page it asked that very
connection to open, in the last :data:`GRANT_SECS` seconds; only on its
own loopback; only for a path; :data:`LOOPBACK_GETS` at a time for a
connection; with the body capped.
"""

from __future__ import annotations

import base64
import http.client
import io
import json
import logging
import secrets
import socket
import sys
import threading
import time
from collections.abc import Buffer, Callable
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qsl, urlsplit

from kiss.agents.sorcar import chrome_bridge, machines, my_chrome
from kiss.core import tool_interrupt
from kiss.core.browser_handoff import (
    BROWSER_TAB,
    DEFAULT_BROWSER,
    HAND_OVER,
    MY_CHROME,
    NOT_OPENED,
    Opened,
    open_in_default_browser,
    set_loopback_port_releaser,
    set_user_browser_opener,
)
from kiss.core.locked import locked_call
from kiss.core.user_config import load_config
from kiss.server import agent_state, users

if TYPE_CHECKING:
    from kiss.server.browser_tab import BrowserTabService
    from kiss.server.json_printer import JsonPrinter

logger = logging.getLogger(__name__)

OPEN_WAIT_SECS = 45.0
"""Seconds R waits for the answer to a ``userBrowserOpen``.

The extension waits up to 30 s for the page and its reply may come 10 s
late (:func:`kiss.agents.sorcar.my_chrome.open_here`); a default
browser that fails to start is noticed within a few more.
"""
CALL_MARGIN_SECS = 20.0
"""Seconds past a Chrome call's own timeout R waits for its answer to begin.

L waits 5 s for the extension to connect and up to 10 s for a late
reply (:func:`kiss.agents.sorcar.my_chrome.call_here`).
"""
RESULT_SECS = 120.0
"""Seconds more R waits for the rest of a Chrome call's answer that began in time.

In all, in however many pieces the rest comes.
"""
CALL_MAX_SECS = 120.0
"""The longest timeout L gives a relayed Chrome call (the tool's own bound)."""
GRANT_SECS = 30 * 60.0
"""Seconds a sign-in's loopback port stays forwarded: R's leave and L's listener."""
RELEASE_SECS = 5.0
"""Seconds a sign-in of L's own machine waits for L's listener to give up its port."""
HOST_WORKERS = 8
"""Relayed requests one stream serves at a time; a further one is dropped."""
RESULT_CHUNK_CHARS = 256 * 1024
"""Characters of a Chrome call's answer per ``userChromeResult`` frame."""
RESULT_MAX_CHARS = 2 * chrome_bridge.MAX_MESSAGE_BYTES
"""Most characters of a Chrome call's answer R keeps; a longer one fails the call.

Twice the most the extension may send the bridge in one message: the
answer is that message, as JSON text again.
"""
LOOPBACK_REQUEST_SECS = 5.0
"""Seconds a browser's GET has to arrive at L's listener, in all; its answer as long again."""
LOOPBACK_REPLY_SECS = 15.0
"""Seconds L's listener waits for R's answer to one forwarded GET."""
LOOPBACK_GET_SECS = 10.0
"""Seconds R's own loopback listener has to answer a forwarded GET, in all."""
LOOPBACK_GETS = 4
"""Forwarded GETs R makes at a time for one connection; a further one is refused."""
LOOPBACK_BODY_BYTES = 256 * 1024
"""Most bytes of a loopback answer's body R returns."""
LOOPBACK_TARGET_CHARS = 8192
"""Longest request target of a forwarded GET R accepts."""
LOOP_GUARD_HEADER = "X-Kiss-Loopback-Forward"
"""Header of R's own GET: a listener of L on the same machine does not forward it back."""
NOT_THE_OWNERS = (
    "the machine you sit at runs Chrome calls for its own owner alone,"
    " and this task is another account's"
)
"""The error L answers a ``userChromeCall`` that names the user of another account."""

_TEXT = "text/plain; charset=utf-8"
_NO_ANSWER = (
    502,
    _TEXT,
    b"KISS Sorcar: the machine that runs the task did not answer this sign-in redirect."
    b" Copy this page's address into the chat instead.",
)

_daemon: UserBrowser | None = None
"""This process's daemon object (:meth:`UserBrowser.install`), for its stream hosts."""


def _is_web_url(url: str) -> bool:
    """Whether *url* is an http(s) URL: the only kind that is relayed."""
    try:
        return urlsplit(url).scheme in ("http", "https")
    except ValueError:
        return False


def loopback_port(url: str) -> int:
    """Return the port of the loopback ``redirect_uri`` of the sign-in page *url*.

    Both daemons read it off the same URL: R grants the port to the
    connection it asks, L listens on it.

    Args:
        url: The sign-in page's URL.

    Returns:
        The explicit port of a ``redirect_uri`` query parameter that is
        an ``http`` URL on ``localhost`` or ``127.0.0.1``; ``0`` when
        the page names no such redirect.  One to ``[::1]`` is none:
        the sign-in listeners bind the IPv4 loopback, which is where R
        makes the GET.
    """
    try:
        redirect = urlsplit(dict(parse_qsl(urlsplit(url).query)).get("redirect_uri", ""))
        if redirect.scheme == "http" and redirect.hostname in ("localhost", "127.0.0.1"):
            return redirect.port or 0
    except ValueError:  # not a URL, or a port that is no port
        pass
    return 0


def _names_another(msg: dict[str, Any]) -> bool:
    """Whether the request *msg* of the task's daemon names a user who is not this machine's owner.

    The task's daemon names whose task asks (``user``: the address its
    owner is signed in with), and this machine's browser is its
    owner's.  A request that names no address is served as it always
    was, and so is every request while this machine is signed in
    nowhere: there is nothing to compare then (an older daemon names
    nobody; a daemon that is signed in nowhere has no address, and
    serves whoever registered it).
    """
    asker, owner = msg.get("user"), users.owner_now()
    return bool(asker and owner) and (not isinstance(asker, str) or users.folded(asker) != owner)


def _json_object(text: str) -> dict[str, Any]:
    """Return the JSON object *text* spells (``{}`` when it spells none)."""
    try:
        value = json.loads(text)
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


def _loopback_reply(status: int, content_type: str, body: bytes) -> dict[str, Any]:
    """Return the ``userBrowserLoopbackReply`` frame of one answer, without its ``requestId``."""
    return {
        "type": "userBrowserLoopbackReply",
        "status": status,
        "contentType": content_type,
        "body": base64.b64encode(body).decode("ascii"),
    }


class _DeadlineSocket(socket.socket):
    """A TCP socket whose peer has until one moment to send all it sends.

    A socket's timeout bounds one read: a peer that sends a byte now
    and then would be read without end.

    Attributes:
        read_by: The ``time.monotonic()`` from which a read fails.
    """

    read_by = 0.0

    def recv_into(self, buffer: Buffer, nbytes: int = 0, flags: int = 0) -> int:
        """Read as :meth:`socket.socket.recv_into` does, in the time left until ``read_by``.

        Args:
            buffer: Where the bytes go.
            nbytes: The most bytes to read (0: as many as *buffer* holds).
            flags: The flags of ``recv(2)``.

        Returns:
            The number of bytes read.

        Raises:
            TimeoutError: When nothing came in that time.
        """
        left = self.read_by - time.monotonic()
        if left <= 0:
            raise TimeoutError("the peer sent too slowly")
        self.settimeout(left)
        return super().recv_into(buffer, nbytes, flags)


def _get_own_loopback(port: int, target: str) -> tuple[int, str, bytes]:
    """GET *target* from the listener on this machine's own loopback *port*.

    The listener has :data:`LOOPBACK_GET_SECS` in all to answer.

    Returns:
        Its status, its content type and at most
        :data:`LOOPBACK_BODY_BYTES` of its body.

    Raises:
        OSError: When nothing listens there, or the answer did not come in time.
        http.client.HTTPException: When the answer is no HTTP, or *target* no request target.
    """
    connection = http.client.HTTPConnection("127.0.0.1", port)
    sock = connection.sock = _DeadlineSocket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.read_by = time.monotonic() + LOOPBACK_GET_SECS
        sock.settimeout(LOOPBACK_GET_SECS)
        sock.connect(("127.0.0.1", port))
        connection.request("GET", target, headers={LOOP_GUARD_HEADER: "1"})
        response = connection.getresponse()
        return (
            response.status,
            response.getheader("Content-Type") or _TEXT,
            response.read(LOOPBACK_BODY_BYTES),
        )
    finally:
        connection.close()


class _Request:
    """One relayed request waiting for the other daemon's answer.

    Attributes:
        done: Set once the answer is final: its last frame arrived, or
            the connection closed (``answer`` is ``None`` then).
        answer: The answering frame (the last one of an answer in pieces).
        text: The ``data`` of the ``userChromeResult`` frames so far.
    """

    def __init__(self) -> None:
        self.done = threading.Event()
        self.answer: dict[str, Any] | None = None
        self.text = io.StringIO()


@dataclass
class _Watcher:
    """One connection somebody watches this daemon through.

    Attributes:
        here: It is a chat page in a browser or app on this machine.
        daemon: The id of the daemon that dialled it as a stream and
            takes relay frames (``""``: a page, or an older daemon).
        tabs: The owner's chat tabs the stream addressed.
        ports: Loopback port to the time its forwarding leave ends.
        gets: Forwarded GETs being made for the connection now.
        requests: Request id to the request waiting on the connection.
    """

    here: bool
    daemon: str
    tabs: set[str] = field(default_factory=set)
    ports: dict[int, float] = field(default_factory=dict)
    gets: int = 0
    requests: dict[str, _Request] = field(default_factory=dict)


class UserBrowser:
    """Where this daemon's sign-in pages and ``use_my_chrome`` calls go.

    One per daemon.  It knows the connections somebody watches the
    daemon through (:meth:`connected`, :meth:`note_tab`,
    :meth:`disconnected`) and decides from them
    (:meth:`open`, :meth:`call`); see the module docstring.  The lock
    is reentrant and taken through :func:`~kiss.core.locked.locked_call`:
    :meth:`open` and :meth:`call` run on task threads, which a Stop can
    interrupt at any point.
    """

    def __init__(self, printer: JsonPrinter, browser_tabs: BrowserTabService) -> None:
        """Create the daemon's object.

        Args:
            printer: The daemon's printer: it knows the calling
                thread's task, the tabs showing a task, and sends a
                frame to one connection.
            browser_tabs: The daemon's streamed Browser tabs.
        """
        self._printer = printer
        self._browser_tabs = browser_tabs
        self._lock = threading.RLock()
        self._watchers: dict[str, _Watcher] = {}

    def install(self) -> None:
        """Make this object the process's sign-in opener, Chrome relay and stream hosts' daemon.

        :func:`stop_forwarding` becomes what gives up a loopback port
        for a sign-in of this machine.
        """
        global _daemon
        set_user_browser_opener(self.open)
        set_loopback_port_releaser(stop_forwarding)
        my_chrome.set_relay(self.call)
        _daemon = self

    def uninstall(self) -> None:
        """Undo :meth:`install`: the process has no daemon's opener, releaser and relay any more."""
        global _daemon
        set_user_browser_opener(None)
        set_loopback_port_releaser(None)
        my_chrome.set_relay(None)
        _daemon = None

    def connected(self, conn_id: str, kind: str, daemon: str) -> None:
        """Record a connection that authenticated, when somebody watches the daemon through it.

        A chat page in a browser on this machine (*kind* ``"loopback"``)
        is a watcher here.  A password client (``"remote"``: a phone, a
        browser elsewhere, an older daemon's stream) and a stream whose
        daemon announced itself are watchers elsewhere.  A token client
        that announced nothing (a command-line run) is no watcher.
        Neither is a stream this daemon dialled to itself: asked to
        open a page, its host would wait for this daemon's own opening
        of that page to end.

        Not for another daemon's request socket (``Auth.link``), which
        nobody watches through.

        Args:
            conn_id: The connection's id.
            kind: How it authenticated (``Auth.kind``).
            daemon: What its ``auth`` frame announced (``Auth.user_browser``).
        """
        if daemon == machines.DAEMON_ID or (kind == "local" and not daemon):
            return
        watcher = _Watcher(here=kind == "loopback", daemon=daemon)
        locked_call(self._lock, self._watchers.__setitem__, conn_id, watcher)

    def note_tab(self, conn_id: str, tab_id: str) -> None:
        """Record that the stream *conn_id* addressed the chat tab *tab_id*, when it is the owner's.

        A task shown in that tab is then shown through that stream's
        daemon.  The printer cannot say so: a password client is sent
        every tab's frames, whichever tabs it shows.

        Only a tab of the owner's own counts: the command that named
        it was admitted as the owner's, so the daemon at the other end
        is the owner's too, and so is the browser of its machine.  A
        daemon of somebody else addresses none (machines of different
        accounts can be registered with each other, and a guest's
        daemon names the guest's tabs).  Nor does a daemon that
        forwards for one of its guests, whose tab is kept under that
        guest: the guest may be the owner here, the browser over there
        is that machine's owner's.

        Args:
            conn_id: The id of the connection a command came on.
            tab_id: The command's tab id.
        """
        if not self._printer.tab_user(tab_id):
            locked_call(self._lock, self._note_tab, conn_id, tab_id)

    def _note_tab(self, conn_id: str, tab_id: str) -> None:
        """:meth:`note_tab` under the lock."""
        watcher = self._watchers.get(conn_id)
        if watcher is not None and watcher.daemon:
            watcher.tabs.add(tab_id)

    def disconnected(self, conn_id: str) -> None:
        """Forget a closed connection; the requests waiting on it fail at once.

        Args:
            conn_id: The connection's id (one never recorded is fine).
        """
        for request in locked_call(self._lock, self._forget_watcher, conn_id):
            request.done.set()

    def _forget_watcher(self, conn_id: str) -> list[_Request]:
        """Under the lock: drop *conn_id*'s record and return the requests waiting on it."""
        watcher = self._watchers.pop(conn_id, None)
        return list(watcher.requests.values()) if watcher is not None else []

    def watched_only_from_elsewhere(self) -> bool:
        """Return whether somebody watches this daemon and nobody does from a page on its machine.

        This machine's default browser would then open where nobody
        looks.
        """
        return locked_call(self._lock, self._elsewhere)

    def _elsewhere(self) -> bool:
        """:meth:`watched_only_from_elsewhere` under the lock."""
        return bool(self._watchers) and not any(w.here for w in self._watchers.values())

    def open(self, url: str) -> Opened:
        """Show the sign-in page *url* to the user of the calling thread's task.

        The daemon's opener for
        :func:`kiss.core.browser_handoff.open_for_user`; the order is
        the module docstring's.

        Args:
            url: The page's URL.

        Returns:
            ``(surface, chrome_tab)``: ``MY_CHROME`` with the page's tab
            id in the user's Chrome, ``DEFAULT_BROWSER`` (of the machine
            the user sits at, when another daemon opened it there),
            ``BROWSER_TAB``, ``HAND_OVER`` for the core to open nothing
            (the user opens the link in the browser they look from), or
            ``NOT_OPENED`` for the core to go on with this machine's
            default browser.
        """
        opened = self._relay_open(url)
        if opened[0] == NOT_OPENED:
            opened = my_chrome.open_here(url)
        if opened[0] == NOT_OPENED and self.watched_only_from_elsewhere():
            # The viewer's own browser cannot complete a sign-in that
            # redirects to this machine's loopback, nor show its files.
            if _is_web_url(url) and not loopback_port(url):
                opened = (HAND_OVER, 0)
            elif self._browser_tabs.open_for_user(url):
                opened = (BROWSER_TAB, 0)
        return opened

    def _relay_open(self, url: str) -> Opened:
        """Have the daemon the calling task is shown through open *url*; where it did."""
        if not _is_web_url(url):
            return NOT_OPENED, 0
        frame = {"type": "userBrowserOpen", "url": url}
        request = self._ask(frame, OPEN_WAIT_SECS, loopback_port(url))
        answer = (request.answer if request is not None else None) or {}
        surface, tab = answer.get("surface"), answer.get("chromeTab")
        if surface == MY_CHROME:
            return MY_CHROME, tab if isinstance(tab, int) else 0
        if surface == DEFAULT_BROWSER:
            return DEFAULT_BROWSER, 0
        return NOT_OPENED, 0

    def call(self, action: str, args: dict[str, Any], timeout: float) -> Any:
        """Run a ``use_my_chrome`` action in the Chrome of the machine the task's user sits at.

        The relay of :func:`kiss.agents.sorcar.my_chrome.call`.

        Args:
            action: The extension's command.
            args: Its arguments.
            timeout: Seconds the extension has to answer.

        Returns:
            The extension's result.

        Raises:
            my_chrome.NotRelayed: When the calling task is shown through
                no daemon that takes the call: its user sits at this machine.
            chrome_bridge.ChromeBridgeError: When that daemon reports an
                error, does not answer in time, answers more than
                :data:`RESULT_MAX_CHARS`, or its connection is lost.
        """
        frame = {"type": "userChromeCall", "action": action, "args": args, "timeout": timeout}
        request = self._ask(frame, timeout + CALL_MARGIN_SECS)
        if request is None:
            raise my_chrome.NotRelayed
        if request.answer is None:
            raise chrome_bridge.ChromeBridgeError(
                "the daemon of the machine you sit at did not answer"
                " (its connection may be lost)"
            )
        payload = _json_object(request.text.getvalue())
        if "result" in payload:
            return payload["result"]
        raise chrome_bridge.ChromeBridgeError(
            str(payload.get("error") or "the answer of the machine you sit at is unreadable")
        )

    def _ask(self, frame: dict[str, Any], seconds: float, port: int = 0) -> _Request | None:
        """Send *frame* to the daemon the calling task is shown through and wait for its answer.

        The frame names whose task asks (``user``): this machine's
        owner, whose pages and Chrome calls alone come here.  That
        daemon serves its own owner (:func:`_names_another`).

        Args:
            frame: The request, without its ``requestId``.
            seconds: How long to wait for the answer; one in pieces
                that began by then has :data:`RESULT_SECS` more to end.
            port: A loopback port that daemon may forward GETs to from
                now on, for :data:`GRANT_SECS` (``0``: none).

        Returns:
            The request, with ``answer`` ``None`` when none came in time
            or the connection closed; ``None`` when no daemon is asked.
        """
        shown = self._shown_tabs()
        request_id = secrets.token_hex(8)
        request = _Request()
        # Registered inside the ``try``: a Stop may land anywhere from here.
        try:
            conn_id = locked_call(self._lock, self._register, shown, request_id, request, port)
            if not conn_id:
                return None
            self._printer.broadcast({
                **frame, "user": users.owner_now(), "requestId": request_id, "connId": conn_id,
            })
            if (
                not tool_interrupt.wait_interruptible(request.done, seconds)
                and request.text.tell()
            ):
                tool_interrupt.wait_interruptible(request.done, RESULT_SECS)
        finally:
            locked_call(self._lock, self._unregister, request_id)
        return request

    def _shown_tabs(self) -> list[set[str]] | None:
        """Return the chat tabs showing the calling thread's task, then each ancestor's.

        A sub-agent is watched by the task that dispatched it, in a tab
        no page shows; the tab its user looks at is an ancestor's.

        Returns:
            One set of tab ids per task, the calling thread's first;
            ``None`` off a task thread.
        """
        task = self._printer.thread_binding()
        if not task:
            return None
        shown: list[set[str]] = []
        walked: set[str] = set()
        while task and task not in walked:
            walked.add(task)
            shown.append(set(self._printer.viewer_tab_ids(task)))
            state = agent_state.get(task)
            task = (state.parent_task_id or "") if state is not None else ""
        return shown

    def _streams(self, shown: list[set[str]] | None) -> list[tuple[str, _Watcher]]:
        """Under the lock: the streams the calling task is shown through.

        Of the streams that addressed a tab of the owner's, which
        alone are known to be a daemon's of the owner (:meth:`note_tab`):
        those that addressed a tab of the task or, when none did, of
        its nearest ancestor one did; every one off a task thread.
        """
        streams = [(conn_id, w) for conn_id, w in self._watchers.items() if w.tabs]
        if shown is None:
            return streams
        for tabs in shown:
            through = [(conn_id, w) for conn_id, w in streams if w.tabs & tabs]
            if through:
                return through
        return []

    def _register(
        self, shown: list[set[str]] | None, request_id: str, request: _Request, port: int,
    ) -> str:
        """Under the lock: pick the stream to ask and record *request* and *port* on it.

        The streams the task is shown through (:meth:`_streams`) must
        all be one daemon's.

        Returns:
            The stream's connection id, or ``""`` when no daemon is asked.
        """
        streams = self._streams(shown)
        if len({watcher.daemon for _, watcher in streams}) != 1:
            return ""
        conn_id, watcher = streams[-1]
        watcher.requests[request_id] = request
        if port:
            watcher.ports[port] = time.monotonic() + GRANT_SECS
        return conn_id

    def _unregister(self, request_id: str) -> None:
        """Under the lock: *request_id* waits on no connection any more."""
        for watcher in self._watchers.values():
            watcher.requests.pop(request_id, None)

    def answered(self, conn_id: str, cmd: dict[str, Any]) -> None:
        """Hand an answering frame of the other daemon to the request waiting for it.

        Args:
            conn_id: The connection the frame came on.
            cmd: A ``userBrowserOpened`` or ``userChromeResult`` frame;
                one that answers no waiting request is dropped.
        """
        request = locked_call(self._lock, self._waiting, conn_id, cmd)
        if request is not None:
            request.answer = cmd
            request.done.set()

    def _waiting(self, conn_id: str, cmd: dict[str, Any]) -> _Request | None:
        """Under the lock: the request *cmd* settles, after keeping a piece of its answer.

        A request settles once: it waits on the connection no more, so
        a frame that follows the one that settled it is dropped.  An
        answer that grows past :data:`RESULT_MAX_CHARS` settles its
        request as an error.
        """
        watcher = self._watchers.get(conn_id)
        requests = watcher.requests if watcher is not None else {}
        request_id = str(cmd["requestId"])
        request = requests.get(request_id)
        if request is None:
            return None
        if cmd["type"] == "userChromeResult":
            request.text.write(str(cmd.get("data") or ""))
            if request.text.tell() > RESULT_MAX_CHARS:
                request.text = io.StringIO()
                request.text.write('{"error": "the answer of the machine you sit at is too long"}')
            elif cmd.get("more"):
                return None
        del requests[request_id]
        return request

    def serve_loopback(self, conn_id: str, port: Any, target: Any) -> dict[str, Any]:
        """Answer a GET the other daemon's listener received, from this machine's own loopback.

        Served only for a path; only for a port this daemon named, in
        the ``redirect_uri`` of a page it asked the connection
        *conn_id* to open, in the last :data:`GRANT_SECS` seconds; and
        :data:`LOOPBACK_GETS` at a time for the connection.  Blocks for
        up to :data:`LOOPBACK_GET_SECS`: not for the event loop.

        Args:
            conn_id: The connection the ``userBrowserLoopback`` came on.
            port: Its ``port``.
            target: Its ``target``: the request target the browser sent.

        Returns:
            The ``userBrowserLoopbackReply`` frame, without its
            ``requestId``: the listener's status, content type and
            (capped) body, or why nothing was asked of it.
        """
        if not (
            isinstance(target, str)
            and target.startswith("/")
            and target.isascii()
            and len(target) <= LOOPBACK_TARGET_CHARS
        ):
            return _loopback_reply(400, _TEXT, b"KISS Sorcar: not a path.")
        refusal = locked_call(self._lock, self._admit, conn_id, port)
        if refusal is not None:
            return refusal
        try:
            return _loopback_reply(*_get_own_loopback(port, target))
        except (OSError, http.client.HTTPException) as exc:
            logger.info("Forwarded sign-in redirect to port %s was not answered: %r", port, exc)
            return _loopback_reply(502, _TEXT, b"KISS Sorcar: the sign-in is not waiting any more.")
        finally:
            locked_call(self._lock, self._release, conn_id)

    def _admit(self, conn_id: str, port: Any) -> dict[str, Any] | None:
        """Under the lock: count in a GET of *conn_id* to *port*, or return what refuses it."""
        watcher = self._watchers.get(conn_id)
        if not (
            watcher is not None
            and isinstance(port, int)
            and watcher.ports.get(port, 0.0) > time.monotonic()
        ):
            return _loopback_reply(403, _TEXT, b"KISS Sorcar: no sign-in waits on this port.")
        if watcher.gets >= LOOPBACK_GETS:
            return _loopback_reply(503, _TEXT, b"KISS Sorcar: too many sign-in redirects at once.")
        watcher.gets += 1
        return None

    def _release(self, conn_id: str) -> None:
        """Under the lock: a GET counted in for *conn_id* ended (the connection may have, too)."""
        watcher = self._watchers.get(conn_id)
        if watcher is not None:
            watcher.gets -= 1


class StreamHost:
    """This machine's browser, at the service of the daemon at the other end of one stream.

    One per :class:`~kiss.server.machine_stream.MachineStream`, which
    hands it every frame (:meth:`handle`) and ends it with the stream
    (:meth:`close`).  None of its threads is a task thread.
    """

    def __init__(self, send: Callable[[dict[str, Any]], None]) -> None:
        """Create the host of one stream.

        Args:
            send: Sends a frame on the stream
                (:meth:`~kiss.server.machine_stream.MachineStream.send`).
        """
        self._send = send
        self._slots = threading.BoundedSemaphore(HOST_WORKERS)
        self._lock = threading.Lock()
        self._replies: dict[str, _Request] = {}
        self._closed = False  # written under ``_forwarders_lock``

    def handle(self, msg: dict[str, Any]) -> bool:
        """Take *msg* off the stream when it is a relay frame of the other daemon.

        Never blocks: the page and the Chrome call are served on a
        worker thread, a loopback answer only wakes the GET waiting for
        it.

        Args:
            msg: A decoded frame of the stream.

        Returns:
            ``True`` when the frame was a relay frame: it must go no
            further (never to a page).
        """
        kind = msg.get("type")
        if kind == "userBrowserOpen":
            self._start(self._open, msg)
        elif kind == "userChromeCall":
            self._start(self._chrome_call, msg)
        elif kind == "userBrowserLoopbackReply":
            with self._lock:  # the first answer settles its GET
                request = self._replies.pop(str(msg.get("requestId")), None)
            if request is not None:
                request.answer = msg
                request.done.set()
        else:
            return False
        return True

    def close(self) -> None:
        """End the host with its stream: its listeners close, the GETs waiting on it are refused.

        The stream's socket is closed by now: a GET that comes before
        its listener has closed is refused by the failing send.  A
        request still on its way to a worker thread listens nowhere.
        """
        with _forwarders_lock:
            self._closed = True
            for forwarder in _forwarders.values():
                if forwarder.host is self:
                    forwarder.ends_at = 0.0
        with self._lock:
            waiting = list(self._replies.values())
        for request in waiting:
            request.done.set()

    def _start(self, work: Callable[[dict[str, Any]], None], msg: dict[str, Any]) -> None:
        """Run ``work(msg)`` on a worker thread; drop *msg* when none is to be had.

        The other daemon's wait for the answer is bounded, so a dropped
        request costs it that wait and nothing else.
        """
        if not self._slots.acquire(blocking=False):
            logger.warning(
                "%s dropped: this stream serves %d requests already", msg.get("type"), HOST_WORKERS,
            )
            return
        try:
            threading.Thread(
                target=self._serve, args=(work, msg), name="user-browser-host", daemon=True,
            ).start()
        except RuntimeError:  # thread exhaustion
            self._slots.release()
            logger.warning("%s dropped: no thread could start", msg.get("type"), exc_info=True)

    def _serve(self, work: Callable[[dict[str, Any]], None], msg: dict[str, Any]) -> None:
        """Body of a worker thread: ``work(msg)``, whose failure must not end the stream."""
        try:
            work(msg)
        except machines.MachineError as exc:
            logger.debug("The answer to %s was not sent: %s", msg.get("type"), exc)
        except Exception:  # noqa: BLE001 - a malformed frame, a browser that misbehaves
            logger.warning("Serving %s failed", msg.get("type"), exc_info=True)
        finally:
            self._slots.release()

    def _open(self, msg: dict[str, Any]) -> None:
        """Open the page of a ``userBrowserOpen`` on this machine and answer where it went.

        In this machine's Chrome through the extension, else in its
        default browser, unless this daemon is itself watched only from
        elsewhere (a phone through its tunnel): the answer is "nowhere"
        then, and the task's daemon goes on as one watched only from
        elsewhere (:meth:`UserBrowser.open`).
        The task's daemon opens a page once
        (:func:`kiss.core.browser_handoff.open_for_user`), so this one
        opens every page it is asked to.  "Nowhere" is the answer too
        to a request that names the user of another account
        (:func:`_names_another`).
        """
        url = msg["url"]
        surface, tab = NOT_OPENED, 0
        if isinstance(url, str) and _is_web_url(url) and not _names_another(msg):
            self._forward_redirect(url)
            surface, tab = my_chrome.open_here(url)
            if (
                surface == NOT_OPENED
                and not (_daemon is not None and _daemon.watched_only_from_elsewhere())
                and open_in_default_browser(url, once=False)
            ):
                surface = DEFAULT_BROWSER
        self._send({
            "type": "userBrowserOpened",
            "requestId": msg["requestId"],
            "surface": surface,
            "chromeTab": tab,
        })

    def _chrome_call(self, msg: dict[str, Any]) -> None:
        """Run the action of a ``userChromeCall`` in this machine's Chrome and answer its result.

        Only for this machine's owner (:func:`_names_another`), only
        while this machine's ``chrome_bridge`` setting is on, and only
        an action of the ``use_my_chrome`` tool.
        """
        payload: dict[str, Any]
        try:
            if _names_another(msg):
                raise chrome_bridge.ChromeBridgeError(NOT_THE_OWNERS)
            if not load_config().get("chrome_bridge"):
                raise chrome_bridge.ChromeBridgeError(
                    "the Chrome bridge is switched off in the settings of the machine you sit at"
                )
            if msg["action"] not in my_chrome.ACTIONS:
                raise chrome_bridge.ChromeBridgeError(
                    f"KISS Sorcar on the machine you sit at knows no action {msg['action']!r}"
                    " (update it there)"
                )
            # In this order a NaN becomes the lower bound.
            timeout = max(1.0, min(float(msg["timeout"]), CALL_MAX_SECS))
            payload = {"result": my_chrome.call_here(msg["action"], msg["args"], timeout)}
        except (my_chrome.BridgeNotStartedError, chrome_bridge.ChromeBridgeError) as exc:
            payload = {"error": str(exc)}
        text = json.dumps(payload)
        for start in range(0, len(text), RESULT_CHUNK_CHARS):
            end = start + RESULT_CHUNK_CHARS
            self._send({
                "type": "userChromeResult",
                "requestId": msg["requestId"],
                "data": text[start:end],
                "more": end < len(text),
            })

    def _forward_redirect(self, url: str) -> None:
        """Listen where the sign-in of *url* will redirect the browser, if that is a loopback port.

        One listener per port for the whole process: the redirect port
        of a connector is fixed, so the stream that asks last gets the
        listener, with :data:`GRANT_SECS` again.  A port that is taken
        on this machine is not forwarded; the page opens all the same.
        Neither is any port once the stream has ended (:meth:`close`),
        which nothing would close the listener for.
        """
        port = loopback_port(url)
        if not port:
            return
        with _forwarders_lock:
            if self._closed:
                return
            forwarder = _forwarders.get(port)
            if forwarder is not None:
                forwarder.host, forwarder.ends_at = self, time.monotonic() + GRANT_SECS
                return
            try:
                _forwarders[port] = _Forwarder(port, self)
            except (OSError, RuntimeError) as exc:
                logger.info("Port %d is not forwarded to the task's machine: %r", port, exc)

    def loopback(self, port: int, target: str) -> tuple[int, str, bytes]:
        """Have the task's machine make the GET of *target* on its own loopback *port*.

        Args:
            port: The port the browser was redirected to.
            target: The request target the browser sent.

        Returns:
            ``(status, content type, body)`` of the machine's listener;
            a ``502`` saying what to do instead when the machine did
            not answer within :data:`LOOPBACK_REPLY_SECS` or the stream
            ended.
        """
        request_id = secrets.token_hex(8)
        request = _Request()
        with self._lock:
            self._replies[request_id] = request
        frame = {
            "type": "userBrowserLoopback", "requestId": request_id, "port": port, "target": target,
        }
        try:
            self._send(frame)
            request.done.wait(LOOPBACK_REPLY_SECS)
        except machines.MachineError as exc:
            logger.debug("The sign-in redirect to port %d was not forwarded: %s", port, exc)
        finally:
            with self._lock:
                self._replies.pop(request_id, None)
        reply = request.answer
        if reply is None:
            return _NO_ANSWER
        try:
            status, content_type = int(reply["status"]), str(reply["contentType"])
            body = base64.b64decode(reply["body"], validate=True)
        except (KeyError, TypeError, ValueError, OverflowError):
            return _NO_ANSWER
        # Both go into the head of the HTTP answer to the browser.
        if 100 <= status <= 599 and content_type.isprintable():
            return status, content_type, body
        return _NO_ANSWER


class _ForwardHandler(BaseHTTPRequestHandler):
    """Answers a browser's GET with what the task's machine answers it."""

    server: _Forwarder  # type: ignore[assignment]

    def do_GET(self) -> None:  # noqa: N802 - http.server naming
        """Forward the GET and relay the answer."""
        # The request came in its time (``_Forwarder.get_request``);
        # the browser has as long again to take the answer.
        self.connection.settimeout(LOOPBACK_REQUEST_SECS)
        if self.headers.get(LOOP_GUARD_HEADER):
            # The GET of a task's daemon that runs on this very machine:
            # its own listener is gone, and forwarding would come back here.
            self.send_error(502)
            return
        status, content_type, body = self.server.forward(self.path)
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args: Any) -> None:  # type: ignore[override]
        """Silence per-request logging."""


class _Forwarder(HTTPServer):
    """A listener on this machine's loopback, standing in for a sign-in's on the task's machine.

    It serves one GET at a time on its own thread, until the first GET
    the task's machine answered with a success, until :attr:`ends_at`,
    until its stream ends (:meth:`StreamHost.close`), or until a
    sign-in of this machine takes the port (:func:`stop_forwarding`),
    whichever is first; the thread then closes it and takes it out of
    :data:`_forwarders`.

    Attributes:
        host: The stream's host the GETs are handed to.
        ends_at: The ``time.monotonic()`` it ends at.  Both are written
            under :data:`_forwarders_lock`.
        closed: Set once the listener's socket is closed.
    """

    # Winsock lets a second socket that sets SO_REUSEADDR bind a port
    # another one listens on: "the port is taken" must be an error here.
    allow_reuse_address = sys.platform != "win32"
    # Poll interval of ``handle_request``: how soon the thread sees the end.
    timeout = 0.25

    def __init__(self, port: int, host: StreamHost) -> None:
        """Bind ``127.0.0.1:port`` and start serving for *host*.

        Raises:
            OSError: When the port is taken.
            RuntimeError: When the thread cannot start (the socket is
                closed then).
        """
        super().__init__(("127.0.0.1", port), _ForwardHandler)
        self.host = host
        self.ends_at = time.monotonic() + GRANT_SECS
        self.closed = threading.Event()
        try:
            threading.Thread(
                target=self._serve, name=f"loopback-forward-{port}", daemon=True,
            ).start()
        except RuntimeError:  # thread exhaustion
            self.server_close()
            raise

    def get_request(self) -> tuple[socket.socket, Any]:
        """Accept a browser's connection, whose request has a time to arrive in.

        :data:`LOOPBACK_REQUEST_SECS` in all: a request that comes a
        byte at a time must not keep the listener's one thread from
        seeing the listener's end.

        Returns:
            The connection and the browser's address.
        """
        accepted, address = super().get_request()
        browser = _DeadlineSocket(accepted.family, accepted.type, accepted.proto, accepted.detach())
        browser.read_by = time.monotonic() + LOOPBACK_REQUEST_SECS
        return browser, address

    def handle_error(self, request: Any, client_address: Any) -> None:
        """Log a GET that failed instead of printing its traceback to the daemon's stderr.

        The usual cause is a browser that went away before its answer
        was written.

        Args:
            request: The browser's connection.
            client_address: The browser's address.
        """
        logger.debug("A forwarded sign-in redirect failed", exc_info=True)

    def _serve(self) -> None:
        """Body of the listener's thread."""
        while self._goes_on():
            self.handle_request()

    def _goes_on(self) -> bool:
        """Whether to serve on; a listener that ends is closed and forgotten in the same hold."""
        with _forwarders_lock:
            if time.monotonic() < self.ends_at:
                return True
            self.server_close()
            del _forwarders[self.server_port]
            self.closed.set()
            return False

    def forward(self, target: str) -> tuple[int, str, bytes]:
        """Hand the browser's GET of *target* to the task's machine.

        Args:
            target: The request target the browser sent.

        Returns:
            ``(status, content type, body)`` to answer the browser with.
        """
        with _forwarders_lock:
            host, ends_at = self.host, self.ends_at
        answer = host.loopback(self.server_port, target)
        if 200 <= answer[0] < 300:
            with _forwarders_lock:
                if self.ends_at == ends_at:  # no sign-in asked for the port meanwhile
                    self.ends_at = 0.0
        return answer


_forwarders: dict[int, _Forwarder] = {}
"""Port to this process's listener on it; guarded by :data:`_forwarders_lock`."""
_forwarders_lock = threading.RLock()
"""Reentrant for :func:`~kiss.core.locked.locked_call`: :func:`stop_forwarding` takes it too."""


def stop_forwarding(port: int) -> None:
    """End this process's forwarder of the loopback *port*, for a sign-in of this machine.

    The daemon's releaser
    (:func:`kiss.core.browser_handoff.set_loopback_port_releaser`).  A
    connector's redirect port is fixed, so the listener that a sign-in
    relayed from another machine left here (abandoned, it stays for
    :data:`GRANT_SECS`) would keep a sign-in that a task of this
    machine starts from binding its own.  The newest sign-in wins, as
    among the connectors' listeners themselves.

    Returns once the forwarder's socket is closed, which takes one poll
    of its thread.  A forwarder that is answering a GET closes when the
    GET ends and is waited for :data:`RELEASE_SECS` at most: the port
    is still taken after that, and the sign-in's bind says so.  Called
    on a task thread.

    Args:
        port: The port the sign-in is about to bind; one that nothing
            is forwarded on is fine.

    Raises:
        ToolCallInterrupted: When the calling tool call was stopped meanwhile.
    """
    forwarder = locked_call(_forwarders_lock, _end_forwarder, port)
    if forwarder is not None:
        tool_interrupt.wait_interruptible(forwarder.closed, RELEASE_SECS)


def _end_forwarder(port: int) -> _Forwarder | None:
    """Under :data:`_forwarders_lock`: tell the forwarder of *port* to end, and return it."""
    forwarder = _forwarders.get(port)
    if forwarder is not None:
        forwarder.ends_at = 0.0
    return forwarder
