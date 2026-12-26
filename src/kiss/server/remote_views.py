# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Terminal and browser tabs of a registered remote machine.

The machine drop-down of the bottom strip chooses where a chat's tasks
run; the Terminal and Browser buttons of such a chat open a shell, or
a page of the browser, on that same machine: ``terminalOpen`` and
``browserOpen`` carry the pick as ``machine``.  :class:`RemoteViews`
keeps one :class:`RemoteViewStream` per machine in use: an
authenticated WebSocket to the machine's daemon
(:meth:`~kiss.agents.sorcar.machines.MachineLink.open_connection`),
opened on the first such command, or when a chat tab is bound to the
machine (:meth:`RemoteViews.bind`, told by
:class:`~kiss.server.remote_tabs.RemoteTabs`), and closed once it
carries no terminal or page and no tab is bound to the machine any
more (or when this daemon stops), over which the commands are
forwarded and the machine's terminal and browser events are relayed
to this daemon's clients.  A tab on its way to the machine keeps the
stream as a bound one does (:meth:`RemoteViews.expect`): a page that
switches between two chats of one machine binds a new tab and closes
the one it left, and the stream closed in between was connected
again, a handshake and a login the chat's first frame waited for.
A tab's binding keeps the stream because
the agent of a task running on the machine may call for the user
(``show_browser``, a sign-in hand-off): the page it opens is
announced, focused, to every client of the machine's daemon, and the
stream relays it to every surface here the same way.  A stream lost
while a tab is still bound to its machine is opened again after
:data:`REOPEN_DELAY` (a machine that drops every socket costs one
connection per delay, not a connect loop).  A stream does not outlive
the registration it was opened for: once the name is registered again
(another daemon, another address) or removed, the next command asking
for the machine's stream ends it as a lost one
(:meth:`RemoteViews._stream_for`).  A stream that opens asks
the machine for the pages its browser already has open
(``browserList``, answered with the ``browserTabs`` snapshot a
``ready`` gets, or with an ``error`` by an older daemon) and shows
them here, unfocused.

The remote daemon owns the shells and the pages exactly as it would
for its own surfaces; this daemon's clients see them as they see the
local ones, with two differences:

* **Browser tab ids are namespaced.**  The remote mints
  ``browser__N``, as this daemon does, so every relayed id is
  ``browser__N@machine`` (:func:`namespaced`) and every browser
  command naming such an id goes to that machine with the plain id
  (:func:`split_tab_id`).  A terminal tab's id is minted by the client
  and forwarded as it is; the stream remembers which connection opened
  it.
* **Every relayed event is stamped ``machine``**, so a surface labels
  the tab with the machine, and a stream passes over what its machine
  stamped: a page of yet another machine shown there, not one of the
  machine's own (:meth:`RemoteViewStream._relay_frame`).  A ``ready``
  is answered with one
  ``browserTabs`` snapshot flagged ``remote`` listing the pages of
  every machine (each stamped), against which the surface reconciles
  all its remote browser tabs, those of machines whose stream is gone
  included.

The remote addresses a ``terminalData`` or ``browserFrame`` to the
stream's connection; the stream hands it to the connection that opened
the terminal, or to every connection watching the page
(``browserViewport``).  The stream acknowledges every frame to the
machine as it arrives (``browserFrameAck``), so the machine keeps at
most two frames in flight on the link (:mod:`kiss.server.frame_flow`)
and a slow link carries the newest picture at its own pace instead of
a backlog that delays the link's keepalive and loses the stream; the
connections watching the page here acknowledge their frames to this
daemon the same way, and the stream holds the newest frame back for
one that is behind.  A terminal takes input, a resize and a close
from the connection that opened it only, as the local
:class:`~kiss.server.terminal_tab.TerminalService` does.  A connection
that drops stops watching its pages, and its shells are hung up after
:data:`~kiss.server.terminal_tab.GRACE_SECONDS` unless a reconnecting
page claims them with ``terminalOpen`` first.  A ``browserOpen`` is
forwarded with an ``openId`` the machine echoes on its answer, so the
answers to several opens in flight reach the connections that asked
in whatever order the machine finishes them.  A lost stream ends its
terminals with a ``terminalError`` naming the machine, answers the
``browserOpen`` requests it never replied to with a ``browserError``,
and closes its browser tabs on every surface.

Two locks keep what this daemon recorded and what the machine sees in
step.  A command's bookkeeping and its send are one step under the
stream's ``send_lock`` (so a stale hide cannot overtake a show, a
later ``browserOpen`` cannot overtake an earlier one and take its
reply, and the grace hang-up cannot close a shell a reload reclaimed
meanwhile); the state ``lock`` is never held across a send.  Relayed
events are delivered under the state ``lock`` (the printer's sends
are scheduled, not awaited), and a ``ready`` snapshot is copied and
delivered under every stream's lock, so a surface never sees a
snapshot that predates a close it already got.
"""

from __future__ import annotations

import contextlib
import json
import logging
import threading
import uuid
from collections.abc import Callable
from typing import Any

from kiss.agents.sorcar.machines import Machine, MachineError, load_machines
from kiss.core import user_context
from kiss.server import users
from kiss.server.frame_flow import FrameFlow
from kiss.server.machine_stream import MachineStream
from kiss.server.terminal_tab import GRACE_SECONDS

logger = logging.getLogger(__name__)

TERMINAL_COMMANDS = frozenset({
    "terminalOpen", "terminalInput", "terminalResize", "terminalClose",
})
BROWSER_COMMANDS = frozenset({
    "browserOpen", "browserClose", "browserNavigate", "browserInput", "browserViewport",
    "browserFrameAck",
})
VIEW_COMMANDS = TERMINAL_COMMANDS | BROWSER_COMMANDS
"""The commands :meth:`RemoteViews.route` looks at."""

TERMINAL_EVENTS = frozenset({"terminalData", "terminalOpened", "terminalExit", "terminalError"})
BROWSER_EVENTS = frozenset({
    "openBrowserTab", "browserFrame", "browserTouch", "browserState",
    "closeBrowserTab", "browserError",
})

_MACHINE_SEPARATOR = "@"

REOPEN_DELAY = 3.0
"""Seconds before a stream lost while a tab is still bound to its machine is opened again."""

_PAGES_REQUEST = "browserList"
_PAGES_UNKNOWN = f"Unknown command: {_PAGES_REQUEST}"
"""The ``error`` an older daemon answers :meth:`RemoteViewStream.request_pages` with."""


def namespaced(tab_id: str, machine_name: str) -> str:
    """The id a remote browser tab *tab_id* of *machine_name* has on this daemon."""
    return f"{tab_id}{_MACHINE_SEPARATOR}{machine_name}"


def split_tab_id(tab_id: str) -> tuple[str, str]:
    """Split a browser tab id into the remote's own id and the machine ("" when local)."""
    remote_id, sep, machine_name = tab_id.rpartition(_MACHINE_SEPARATOR)
    if not sep:
        return tab_id, ""
    return remote_id, machine_name


def registered_machine(name: str) -> Machine | None:
    """The registered machine called *name* (None when none is).

    By name only, unlike :func:`~kiss.agents.sorcar.machines.find_machine`,
    which also matches a host: the view streams here and the bound tabs
    of :mod:`kiss.server.remote_tabs` are keyed by the machine's name.
    """
    return next((m for m in load_machines() if m.name == name), None)


def _shows(cmd: dict[str, Any]) -> bool:
    """Whether the ``browserViewport`` *cmd* shows its page, as the machine's daemon reads it.

    That daemon reads it as this one reads a local page's
    (``_cmd_browser_viewport``): ``visible`` defaults to true, and a
    size that is no number counts as 0.  Read otherwise here, the
    stream would count a viewer the machine sends no frames for, or
    none for the frames it sends.
    """
    try:
        return (
            bool(cmd.get("visible", True))
            and int(cmd.get("width") or 0) > 0
            and int(cmd.get("height") or 0) > 0
        )
    except (TypeError, ValueError, OverflowError):  # text, a list, NaN, Infinity
        return False


class RemoteViewStream(MachineStream):
    """One machine's stream: its terminals and browser pages shown here.

    Attributes:
        terminals: By terminal tab id, the connection that opened it
            (the one its output goes to).
        opening: The terminal tab ids whose ``terminalOpen`` the machine
            has not answered with ``terminalOpened`` yet: a
            ``terminalExit`` arriving meanwhile is the previous shell's
            (one a hang-up closed just before the re-open) and goes to
            nobody.  The replies carry no request id, so an open
            answered only after a close and re-open of its tab (a
            round trip's window) is taken for the re-open's answer and
            lets the old exit through; the page then shows an exit
            note its fresh shell clears.
        openers: By the ``openId`` its ``browserOpen`` was forwarded
            with, the connection awaiting the reply (the focused
            ``openBrowserTab`` or a ``browserError`` addressed to the
            stream, which echoes the id), oldest first.
        browser_tabs: By the remote's own tab id, the last
            ``openBrowserTab`` of every page the machine's browser has
            open, already namespaced and stamped (unfocused): a
            connecting surface is told them (:meth:`RemoteViews.replay_to`).
        viewers: By the remote's own tab id, the connections watching
            the page (a visible ``browserViewport``): every frame of
            the page goes to each of them.
        flows: By the remote's own tab id, the frames in flight to each
            of the page's viewers and the one held back for a viewer
            that is behind (:class:`~kiss.server.frame_flow.FrameFlow`,
            frames in their wire form).
        seen: The remote ids of the pages opened or closed over the
            stream before the machine answered :meth:`request_pages`
            (None once it has, or once it answered that it does not
            know the command: an older daemon): the answer is older
            than those events, so it may not resurrect them.
        lock: Guards the attributes above and ``retired``; relayed
            events are delivered under it, nothing is sent under it.
        send_lock: Makes a command's bookkeeping and its send one step
            (taken before ``lock``, released after the send).
    """

    def __init__(self, machine: Machine, owner: RemoteViews) -> None:
        """Connect to *machine* and start relaying its frames.

        Raises:
            MachineError: When the machine is unreachable or refuses the
                link.
        """
        self.terminals: dict[str, str] = {}
        self.opening: set[str] = set()
        self.openers: dict[str, str] = {}
        self.browser_tabs: dict[str, dict[str, Any]] = {}
        self.viewers: dict[str, set[str]] = {}
        self.flows: dict[str, FrameFlow[str]] = {}
        self.seen: set[str] | None = set()
        self.send_lock = threading.Lock()
        super().__init__(machine, owner, f"remote-views-{machine.name}", views=True)

    def _frame(self, cmd: dict[str, Any]) -> dict[str, Any]:
        """*cmd* as the machine's daemon gets it: naming whose it is (``user``).

        A client's command was stamped where it was dispatched.  What
        this daemon sends over the stream itself (the ``browserList``
        of :meth:`request_pages`, the ``browserFrameAck`` of a frame,
        the ``browserViewport`` and the ``terminalClose`` of a viewer
        that left, the answers of the stream's host) is this machine's
        owner's, on whose surfaces the machine's pages are shown: a
        frame that names nobody is taken by the machine for its own
        owner's, and this machine's owner may be a guest there.
        """
        frame = super()._frame(cmd)
        frame.setdefault("user", users.owner_now())
        return frame

    def request_pages(self) -> None:
        """Ask the machine for the pages its browser has open (``browserList``).

        Sent once the stream is the machine's registered one, so the
        ``browserTabs`` answer (:meth:`_relay_snapshot`) is relayed by
        a stream a ``ready`` snapshot sees too.  A stream lost this
        early is reported by its relay thread.
        """
        with contextlib.suppress(MachineError):
            self.send({"type": _PAGES_REQUEST})

    def _relay_frame(self, msg: dict[str, Any], text: str) -> None:
        """Deliver one decoded frame of the machine's terminals and pages.

        A frame stamped ``machine`` is not of them: the machine relays
        it from another machine (this one, maybe) to its own surfaces,
        and a stream is sent what they are.  Relayed once more it would
        be a page of the machine here (``browser__1@other@machine``),
        and two daemons with a stream to each other would hand it back
        and forth without end, a tab more on every surface each time.

        A machine shows the pages of its browser to its owner alone:
        where this daemon's owner is a guest it refuses what the stream
        asks of them (:data:`users.OWNER_ONLY
        <kiss.server.users.OWNER_ONLY>`).  The refusal names no
        command, and every such command of the stream is refused alike:
        whoever waited longest for a page is told the reason, as when
        the machine's browser could not open one; nobody, when no
        ``browserOpen`` waits (the stream's own ``browserList``).
        """
        if "machine" in msg:
            return
        kind = str(msg.get("type") or "")
        if kind in TERMINAL_EVENTS:
            self._relay_terminal(msg)
        elif kind == "browserTabs":
            self._relay_snapshot(msg)
        elif kind in BROWSER_EVENTS:
            self._relay_browser(kind, msg)
        elif kind == "error" and msg.get("text") == users.OWNER_ONLY:
            refused = {"type": "browserError", "tab_id": "", "text": users.OWNER_ONLY}
            self._relay_browser("browserError", refused)
        elif kind == "error" and msg.get("text") == _PAGES_UNKNOWN:
            # No snapshot is coming: nothing to hold back for it.
            with self.lock:
                self.seen = None

    def _relay_snapshot(self, msg: dict[str, Any]) -> None:
        """Show the pages of the machine's ``browserTabs`` snapshot here, unfocused.

        The answer to :meth:`request_pages`, taken once: a page the
        stream has seen opened or closed meanwhile (``seen``) is left
        as the stream has it, as the machine took the snapshot before
        it sent those events; any other page is cached and told to
        every client as an unfocused ``openBrowserTab``.
        """
        with self.lock:
            if self.retired or self.seen is None:
                return
            seen, self.seen = self.seen, None
            for tab in msg.get("tabs") or ():
                if not isinstance(tab, dict):
                    continue
                remote_id = str(tab.get("tab_id") or "")
                if not remote_id or remote_id in seen or remote_id in self.browser_tabs:
                    continue
                event = self._stamped(tab)
                event["tab_id"] = namespaced(remote_id, self.machine.name)
                event["focus"] = False
                self.browser_tabs[remote_id] = event
                self._owner.deliver(json.dumps(event))

    def _relay_terminal(self, msg: dict[str, Any]) -> None:
        """A terminal event goes to the connection that opened the terminal."""
        tab_id = str(msg.get("tab_id") or "")
        kind = msg.get("type")
        with self.lock:
            if self.retired:
                return
            if kind == "terminalOpened":
                self.opening.discard(tab_id)
            elif kind == "terminalExit" and tab_id in self.opening:
                return  # the shell closed just before the re-open; not the new one's
            conn_id = self.terminals.get(tab_id, "")
            if conn_id:
                self._owner.deliver_to(conn_id, json.dumps(self._stamped(msg)))

    def _relay_browser(self, kind: str, msg: dict[str, Any]) -> None:
        """Relay a browser event with namespaced ids and the ``machine`` stamp.

        A frame goes to the page's viewers, and so does the machine's
        word on a finger one of them put down (``browserTouch``).  The
        reply to a ``browserOpen`` (a focused, non-popup
        ``openBrowserTab``, or a ``browserError`` without a tab: the
        browser could not launch)
        goes to the opener it answers (:meth:`_take_opener`); a
        focused ``openBrowserTab`` that answers none is an agent's call
        for attention: every client gets it, focused, as the remote's
        own surfaces do.  Everything else goes to every client.  The
        event is delivered under the lock, in the order the
        bookkeeping saw it (a ``ready`` snapshot copies the bookkeeping
        under the same lock).

        A frame is acknowledged to the machine once it is here (after
        the lock: nothing is sent under it), whether or not anyone
        watches the page still; it goes to each viewer that is not
        behind, and is held back for one that is (:attr:`flows`).
        """
        remote_id = str(msg.get("tab_id") or "")
        event = self._stamped(msg)
        if "tab_id" in msg:
            event["tab_id"] = namespaced(remote_id, self.machine.name)
        text = json.dumps(event)
        to: list[str] | None = None  # None = every client
        answered = False  # a browserOpen of ours failed: its opener is told
        with self.lock:
            if self.retired:
                return
            if self.seen is not None and kind in ("openBrowserTab", "closeBrowserTab"):
                self.seen.add(remote_id)
            if kind == "browserFrame":
                flow = self.flows.get(remote_id)
                if flow is None:
                    flow = self.flows[remote_id] = FrameFlow(
                        send=self._owner.deliver_to, schedule=self._later,
                    )
                for conn_id in self.viewers.get(remote_id, ()):
                    flow.offer(conn_id, text)
                to = []
            elif kind == "browserTouch":
                to = list(self.viewers.get(remote_id, ()))
            elif kind == "openBrowserTab":
                self.browser_tabs[remote_id] = dict(event, focus=False)
                if msg.get("focus") and not msg.get("popup"):
                    opener = self._take_opener(msg)
                    if opener is not None:
                        to = [opener]
            elif kind == "browserState":
                cached = self.browser_tabs.get(remote_id)
                if cached is not None:
                    cached.update({k: v for k, v in event.items() if k in cached and k != "type"})
            elif kind == "closeBrowserTab":
                self.browser_tabs.pop(remote_id, None)
                self.viewers.pop(remote_id, None)
                flow = self.flows.pop(remote_id, None)
                if flow is not None:
                    flow.close()
            elif kind == "browserError" and not remote_id:
                opener = self._take_opener(msg)
                if opener is None:
                    return
                to = [opener]
                answered = True
            if to is None:
                self._owner.deliver(text)
            else:
                for conn_id in to:
                    self._owner.deliver_to(conn_id, text)
        if kind == "browserFrame":
            with contextlib.suppress(MachineError):
                self.send({"type": "browserFrameAck", "tab_id": remote_id})
        elif kind == "closeBrowserTab" or answered:
            self._owner.close_if_idle(self)

    def _take_opener(self, msg: dict[str, Any]) -> str | None:
        """The connection whose ``browserOpen`` *msg* answers, no longer waiting (under ``lock``).

        The machine echoes the open's ``openId``.  A daemon older than
        the id echoes none: its reply goes to the oldest waiting
        opener.  Such a reply was addressed to this stream, so it has
        no ``tabId``; an announcement to all of the machine's clients
        (an agent's page) is stamped with one and answers no open.

        Returns:
            The opener's connection id, or None when *msg* answers no
            waiting open.
        """
        open_id = str(msg.get("openId") or "")
        if not open_id and "tabId" not in msg:
            open_id = next(iter(self.openers), "")
        return self.openers.pop(open_id, None)

    def frame_acked(self, remote_id: str, conn_id: str) -> None:
        """The connection *conn_id* received a frame of the page *remote_id*.

        The frame held back for it while it was behind, if any, goes
        to it now; see :attr:`flows`.
        """
        with self.lock:
            flow = self.flows.get(remote_id)
            if flow is not None:
                flow.acked(conn_id)

    def _later(self, delay: float, callback: Callable[[], None]) -> None:
        """Run *callback* under the lock after *delay* seconds (a flow's grace release)."""
        def run() -> None:
            with self.lock:
                if not self.retired:
                    callback()

        timer = threading.Timer(delay, run)
        timer.daemon = True
        timer.start()

    def _stamped(self, msg: dict[str, Any]) -> dict[str, Any]:
        """A copy of *msg* without the remote's addressing, stamped with the machine."""
        event = {k: v for k, v in msg.items() if k not in ("connId", "tabId", "openId")}
        event["machine"] = self.machine.name
        return event


class RemoteViews:
    """The terminal and browser tabs this daemon shows from remote machines."""

    def __init__(self, backend: Any) -> None:
        """*backend* is the daemon (``ServerBackend``): its printer."""
        self._backend = backend
        self._streams: dict[str, RemoteViewStream] = {}
        # By chat tab id, the machine the tab is bound to.
        self._bound: dict[str, str] = {}
        # The machine of every bind on its way (:meth:`expect`), once
        # per bind.  Under a lock of its own, never held across I/O:
        # the event loop takes it.
        self._expected: list[str] = []
        self._expected_lock = threading.Lock()
        # Set by close_all: no stream is registered (or opened) from then on.
        self._closing = False
        self._lock = threading.Lock()

    def bind(self, tab_id: str, machine_name: str) -> None:
        """Record that the chat tab *tab_id* is bound to *machine_name* ("" when not any more).

        A stream to the machine stays open while a tab is bound to it,
        so a page its agent opens for the user is shown here (see the
        module).  Quick, under :class:`~kiss.server.remote_tabs.RemoteTabs`'
        registry lock, as the registry changes (a tab registered, a
        stream retired), so the bindings here are the registry's; the
        caller then opens the machine's stream (:meth:`open_for`) or
        releases the previous one (:meth:`release`) outside its lock.
        """
        with self._lock:
            self._bound.pop(tab_id, None)
            if machine_name:
                self._bound[tab_id] = machine_name

    def expect(self, machine_name: str) -> None:
        """Note that a chat tab is about to be bound to *machine_name*.

        Called on the event loop when the daemon takes a command that
        binds its tab, before it takes the connection's next one.  The
        machine's stream stays open from here as for a bound tab: the
        page that sent the command closes the tab it left right after
        it, and when that tab was the last one bound to the machine
        the stream closed with it, before the new tab was registered.
        The caller drops the note with :meth:`settled` once the
        command is done.
        """
        with self._expected_lock:
            self._expected.append(machine_name)

    def settled(self, machine_name: str) -> None:
        """Drop one note of :meth:`expect`, on the event loop.

        The bind registered its tab (which keeps the stream from now
        on), was refused or stood down.  The caller then calls
        :meth:`release`, off the event loop: a stream the note alone
        kept is closed when idle.
        """
        with self._expected_lock:
            self._expected.remove(machine_name)

    def warm(self, machine_name: str) -> threading.Thread:
        """Start opening the stream of *machine_name* in the background; return the thread.

        For a bind (:meth:`kiss.server.remote_tabs.RemoteTabs._bind`):
        the stream is connected alongside the tab's own stream instead
        of after it (each is a TLS handshake and a login away, several
        round trips on a remote link), so the chat opened from the
        machine, or the run sent to it, waits for one round of
        handshakes, not two.  The caller joins the thread before
        :meth:`open_for`, which then finds the stream open (or opens
        it, when this could not), and calls :meth:`release` when the
        bind did not bind after all: a stream opened for nothing is
        closed when idle.  A stream that cannot be opened is reported
        by :meth:`open_for`, not here.
        """
        thread = threading.Thread(
            target=self._warm, args=(machine_name,), daemon=True,
            name=f"remote-views-warm-{machine_name}",
        )
        thread.start()
        return thread

    def _warm(self, machine_name: str) -> None:
        """:meth:`warm`'s body: open the stream, quietly."""
        with contextlib.suppress(MachineError):
            self._stream_for(machine_name)

    def open_for(self, machine_name: str) -> None:
        """Open (or keep) the stream of *machine_name* while a tab is bound to it.

        Blocks on the handshake (already done when :meth:`warm` opened
        the stream): a bound tab's task is forwarded only
        once the stream is open, so the page its agent opens for the
        user finds it subscribed.  Nothing is opened once the binding
        is gone (an unbind while the reopen of :meth:`dropped` waited)
        or the daemon is stopping; a stream opened for a binding that
        an unbind took away while it was connecting is closed again
        when idle.  A machine whose stream cannot be opened is logged
        and left alone: the tab's own stream found it reachable just
        now, and nothing of the user's is lost but the hand-off.
        """
        with self._lock:
            wanted = not self._closing and machine_name in self._bound.values()
        if not wanted:
            return
        try:
            stream = self._stream_for(machine_name)
        except MachineError as exc:
            logger.warning("the browser pages of %s are not shown here: %s", machine_name, exc)
            return
        self.close_if_idle(stream)

    def release(self, machine_name: str) -> None:
        """Close the stream of *machine_name* once it is idle and no tab is bound to the machine.

        A tab on its way to the machine keeps it too: see :meth:`close_if_idle`.
        """
        with self._lock:
            stream = self._streams.get(machine_name)
        if stream is not None:
            self.close_if_idle(stream)

    def route(self, cmd: dict[str, Any]) -> bool:
        """Send *cmd* to its machine when it addresses a remote terminal or page.

        A ``terminalOpen`` or ``browserOpen`` stamped ``machine`` opens
        the machine's stream when needed; the other terminal commands
        follow the terminal's stream, the other browser commands the
        machine of their namespaced tab id.

        Returns:
            True when the command was consumed (forwarded, refused
            with a ``terminalError``/``browserError`` to its sender, or
            ignored as another page's); False when this daemon handles
            it.
        """
        name = str(cmd["type"])
        if name not in VIEW_COMMANDS:
            return False
        tab_id = str(cmd.get("tab_id") or "")
        conn_id = str(cmd.get("connId") or "")
        frame = dict(cmd)
        if name in ("terminalOpen", "browserOpen"):
            machine_name = str(cmd.get("machine") or "")
            if not machine_name:
                return False
            # An idle stream closes under a command that reached it
            # just too late (``_book`` finds it retired): the next
            # look-up opens a fresh one.
            for _attempt in range(2):
                try:
                    stream = self._stream_for(machine_name)
                except MachineError as exc:
                    self._refuse(name, tab_id, conn_id, str(exc))
                    return True
                if self._forward(stream, name, tab_id, conn_id, frame):
                    break
            else:
                self._refuse(name, tab_id, conn_id, f"lost the connection to {machine_name}")
                return True
        elif name in TERMINAL_COMMANDS:
            found = self._terminal_stream(tab_id)
            if found is None:
                return False
            stream = found
            self._forward(stream, name, tab_id, conn_id, frame)
        else:
            remote_id, machine_name = split_tab_id(tab_id)
            if not machine_name:
                return False
            with self._lock:
                existing = self._streams.get(machine_name)
            if existing is None:
                return True  # the page went with its stream: nothing left to tell
            stream = existing
            if name == "browserFrameAck":
                # Answers a frame this stream relayed, not one of the
                # machine's: the stream acknowledged that one itself.
                stream.frame_acked(remote_id, conn_id)
                return True
            frame["tab_id"] = remote_id
            self._forward(stream, name, remote_id, conn_id, frame)
        if name == "terminalClose":
            self.close_if_idle(stream)
        return True

    def _forward(
        self, stream: RemoteViewStream, name: str, tab_id: str, conn_id: str,
        frame: dict[str, Any],
    ) -> bool:
        """Book *frame* on *stream* and send it, as one step; False when not booked.

        A send that fails ends the stream, whose relay thread then runs
        :meth:`dropped` as lost: that tells the booked terminal owner,
        opener or page viewers (the sender among them) once.
        """
        with stream.send_lock:
            if not self._book(stream, name, tab_id, conn_id, frame):
                return False
            try:
                stream.send(frame)
            except MachineError:
                pass
        return True

    def _book(
        self, stream: RemoteViewStream, name: str, tab_id: str, conn_id: str,
        cmd: dict[str, Any],
    ) -> bool:
        """Record what *cmd* means for *stream*; False when it must not be sent.

        A retired stream takes nothing.  A terminal's input, resize and
        close count only from the connection that opened it.  A
        ``browserOpen`` is stamped (*cmd* is the frame to send) with
        the ``openId`` its opener waits under.  A
        ``browserViewport`` hiding the page is sent only once nobody on
        this daemon watches it: the remote tracks one viewer, this
        stream, whose last visible size it keeps.  One for a page the
        stream does not have (it closed meanwhile) is dropped: nothing
        would ever remove its viewers.
        """
        with stream.lock:
            if stream.retired:
                return False
            if name == "terminalOpen":
                stream.terminals[tab_id] = conn_id
                stream.opening.add(tab_id)
            elif name in TERMINAL_COMMANDS:
                if stream.terminals.get(tab_id) != conn_id:
                    return False
                if name == "terminalClose":
                    del stream.terminals[tab_id]
                    stream.opening.discard(tab_id)
            elif name == "browserOpen":
                cmd["openId"] = open_id = uuid.uuid4().hex
                stream.openers[open_id] = conn_id
            elif name == "browserViewport":
                if tab_id not in stream.browser_tabs:
                    return False
                watching = stream.viewers.setdefault(tab_id, set())
                if _shows(cmd):
                    watching.add(conn_id)
                else:
                    watching.discard(conn_id)
                    flow = stream.flows.get(tab_id)
                    if flow is not None:
                        flow.forget(conn_id)
                    if watching:
                        return False
        return True

    def _terminal_stream(self, tab_id: str) -> RemoteViewStream | None:
        """The stream whose terminal *tab_id* is (None when it is not a remote terminal)."""
        with self._lock:
            streams = list(self._streams.values())
        for stream in streams:
            with stream.lock:
                if tab_id in stream.terminals:
                    return stream
        return None

    def _stream_for(self, machine_name: str) -> RemoteViewStream:
        """The stream of the registered machine *machine_name*, opened when needed.

        The stream is the machine's as the registry names it now.  One
        opened for an earlier registration of the name (another daemon
        registered under it since, another address) or for a machine
        removed since is ended as a lost one is (:meth:`dropped`: its
        terminals, opens and pages are told), so no open reaches the
        daemon the name stood for before.

        Connecting blocks (up to the link's timeout) outside the lock;
        a stream another command opened meanwhile wins, and the one
        opened here is closed, as it is when the daemon stopped
        meanwhile (:meth:`close_all` leaves nothing behind) or the
        registration changed during the handshake (one that starts
        after the change is refused by the machine's link).  The key
        that the stream's own dial gave an entry of an older version
        is no such change: the registry is compared with the machine
        as the stream dialled it (:attr:`MachineStream.machine
        <kiss.server.machine_stream.MachineStream.machine>`).

        Raises:
            MachineError: When the machine is not registered,
                unreachable, or refuses the link, its registration
                changed while the stream connected, or the daemon is
                stopping.
        """
        with self._lock:
            stream = self._streams.get(machine_name)
            closing = self._closing
        # Read after the stream was: an older reading would end the stream
        # another command has just opened for the registration as it is.
        machine = registered_machine(machine_name)
        if stream is not None:
            if stream.machine == machine:
                return stream
            self.dropped(stream, lost=True, text=f"{machine_name}: the machine registry changed")
            stream.close()
        if closing:
            raise MachineError(f"{machine_name}: this daemon is stopping")
        if machine is None:
            raise MachineError(f"{machine_name} is not a registered machine")
        stream = RemoteViewStream(machine, self)
        unchanged = registered_machine(machine_name) == stream.machine
        lost = False
        with self._lock, stream.lock:
            winner = self._streams.get(machine_name)
            closing = self._closing
            if winner is None and not closing and unchanged:
                lost = stream.retired  # dropped before it could be registered
                if not lost:
                    self._streams[machine_name] = stream
            else:
                stream.retired = True
            # Buffered events belong only to the winner, even if closing a
            # rejected candidate's socket takes time. Never wait under a lock.
            stream.registered.set()
        if winner is not None:
            stream.close()
            return self._stream_for(machine_name)  # checked against the registry like any other
        if closing:
            stream.close()
            raise MachineError(f"{machine.name}: this daemon is stopping")
        if not unchanged:
            stream.close()
            raise MachineError(f"{machine.name}: the machine registry changed, try again")
        if lost:
            raise MachineError(f"lost the connection to {machine.name}")
        stream.request_pages()
        return stream

    def close_if_idle(self, stream: RemoteViewStream) -> None:
        """Close *stream* once it carries no terminal, page or pending open.

        A stream whose machine a chat tab is bound to stays (see
        :meth:`bind`), and so does one a tab is on its way to (see
        :meth:`expect`).
        """
        name = stream.machine.name
        with self._lock:
            with self._expected_lock:
                expected = name in self._expected
            if expected or name in self._bound.values():
                return
            with stream.lock:
                if stream.retired or stream.terminals or stream.browser_tabs or stream.openers:
                    return
                stream.retired = True
            if self._streams.get(stream.machine.name) is stream:
                del self._streams[stream.machine.name]
        stream.close()

    def _refuse(self, name: str, tab_id: str, conn_id: str, text: str) -> None:
        """Tell the sender of a command that could not be forwarded why."""
        if name in TERMINAL_COMMANDS:
            event = {"type": "terminalError", "tab_id": tab_id, "text": text}
        else:
            event = {"type": "browserError", "tab_id": "" if name == "browserOpen" else tab_id,
                     "text": text}
        self.deliver_to(conn_id, json.dumps(event))

    def replay_to(self, conn_id: str) -> None:
        """Tell the connection *conn_id* every remote browser page (its ``ready``).

        One ``browserTabs`` flagged ``remote`` lists the pages of every
        machine; the surface drops every remote tab not in it.  Copied
        and delivered under every stream's lock, so no close or open
        relayed meanwhile is told out of order.  The machines are the
        owner's, and so is what their pages show: a guest's connection
        is told nothing, and neither is a connection whose ``ready`` is
        a guest's (another daemon's, which names the user of each
        command it forwards; the calling code runs for that guest).
        """
        if conn_id in self._backend._printer.guest_conns or user_context.current() is not None:
            return
        with self._lock, contextlib.ExitStack() as held:
            tabs: list[dict[str, Any]] = []
            for stream in self._streams.values():
                held.enter_context(stream.lock)
                if not stream.retired:
                    tabs.extend(dict(t) for t in stream.browser_tabs.values())
            snapshot = {"type": "browserTabs", "remote": True, "tabs": tabs}
            self.deliver_to(conn_id, json.dumps(snapshot))

    def viewer_gone(self, conn_id: str) -> None:
        """The connection *conn_id* dropped: it watches no page, its shells get a grace period.

        Called from the server loop's connection-closed path: the work
        waits for each stream's ``send_lock`` (a command's send to the
        machine may be stalled for up to its timeout) and sends over the
        socket itself, so it runs on a thread of its own, like the grace
        timers it starts.  When no thread can be started it is done
        here, at the cost of that wait: left undone, the connection
        would watch its pages and own its shells for good.
        """
        thread = threading.Thread(
            target=self._viewer_gone, args=(conn_id,),
            name=f"remote-views-gone-{conn_id}", daemon=True,
        )
        try:
            thread.start()
        except RuntimeError:
            self._viewer_gone(conn_id)

    def _viewer_gone(self, conn_id: str) -> None:
        """Do :meth:`viewer_gone`'s bookkeeping and sends.

        Off the server loop, unless no thread could be started.
        """
        with self._lock:
            streams = list(self._streams.values())
        for stream in streams:
            hidden: list[str] = []
            with stream.send_lock:
                with stream.lock:
                    for flow in stream.flows.values():
                        flow.forget(conn_id)
                    for remote_id, watching in stream.viewers.items():
                        if conn_id in watching:
                            watching.discard(conn_id)
                            if not watching:
                                hidden.append(remote_id)
                    detached = [t for t, c in stream.terminals.items() if c == conn_id]
                for remote_id in hidden:
                    self._send_quietly(stream, {
                        "type": "browserViewport", "tab_id": remote_id, "visible": False,
                        "width": 0, "height": 0,
                    })
            for tab_id in detached:
                timer = threading.Timer(
                    GRACE_SECONDS, self._hang_up_detached, (stream, tab_id, conn_id),
                )
                timer.daemon = True
                try:
                    timer.start()
                except RuntimeError:
                    # No thread is left for the grace period: hung up at
                    # once, or nothing would ever end the shell.
                    self._hang_up_detached(stream, tab_id, conn_id)

    def _hang_up_detached(self, stream: RemoteViewStream, tab_id: str, conn_id: str) -> None:
        """Hang the shell of *tab_id* up unless another connection claimed it meanwhile.

        The check and the ``terminalClose`` are one step: a
        ``terminalOpen`` reclaiming the shell either went first (the
        shell is kept) or waits and starts a fresh shell.
        """
        with stream.send_lock:
            with stream.lock:
                if stream.retired or stream.terminals.get(tab_id) != conn_id:
                    return
                del stream.terminals[tab_id]
                stream.opening.discard(tab_id)
            self._send_quietly(stream, {"type": "terminalClose", "tab_id": tab_id})
        self.close_if_idle(stream)

    def _send_quietly(self, stream: RemoteViewStream, cmd: dict[str, Any]) -> None:
        """Send *cmd* down *stream*; a lost stream is reported by its relay thread."""
        try:
            stream.send(cmd)
        except MachineError:
            logger.debug("the stream of %s is gone", stream.machine.name, exc_info=True)

    def deliver(self, text: str) -> None:
        """Send one frame of a remote daemon to every client."""
        self._backend._printer._send_to_ws_clients(text, "")

    def deliver_to(self, conn_id: str, text: str) -> None:
        """Send one frame of a remote daemon to the connection *conn_id* only."""
        self._backend._printer._send_to_conn(conn_id, text)

    def dropped(self, stream: RemoteViewStream, lost: bool, text: str = "") -> None:
        """A stream ended: forget it, and when *lost* end its terminals, opens and pages here.

        A stream lost while a tab is still bound to its machine is
        opened again after :data:`REOPEN_DELAY`, if the tab is still
        bound then (the machine may have dropped the socket alone; a
        machine that is gone takes the tabs' own streams with it,
        which unbinds them).

        Args:
            stream: The stream that ended.
            lost: Whether what it showed ends with it (its relay ended
                unasked, or its machine's registration changed), as
                opposed to a stream closed idle or with the daemon.
            text: What the pages showing its terminals and awaiting its
                opens are told (``""``: the connection was lost).
        """
        name = stream.machine.name
        text = text or f"lost the connection to {name}"
        with self._lock, stream.lock:
            registered = self._streams.get(name) is stream
            if registered:
                del self._streams[name]
            still_bound = (
                lost and registered and not self._closing and name in self._bound.values()
            )
            stream.retired = True
            # Only the registered stream's loss ends anything here: a
            # candidate that lost the registration (``_stream_for``)
            # relayed the same machine's pages, whose ids are the
            # machine's, so its loss must not close the winner's pages.
            if lost and registered:
                logger.warning(
                    "%s: %d page(s) and %d terminal(s) shown from it close here",
                    text, len(stream.browser_tabs), len(stream.terminals),
                )
                for tab_id, conn_id in stream.terminals.items():
                    self.deliver_to(conn_id, json.dumps({
                        "type": "terminalError", "tab_id": tab_id, "text": text, "machine": name,
                    }))
                for conn_id in stream.openers.values():
                    self.deliver_to(conn_id, json.dumps({
                        "type": "browserError", "tab_id": "", "text": text, "machine": name,
                    }))
                for remote_id in stream.browser_tabs:
                    self.deliver(json.dumps({
                        "type": "closeBrowserTab", "tab_id": namespaced(remote_id, name),
                        "machine": name,
                    }))
            stream.terminals.clear()
            stream.opening.clear()
            stream.openers.clear()
            stream.browser_tabs.clear()
            stream.viewers.clear()
            for flow in stream.flows.values():
                flow.close()
            stream.flows.clear()
        if still_bound:
            timer = threading.Timer(REOPEN_DELAY, self.open_for, (name,))
            timer.daemon = True
            timer.start()

    def close_all(self) -> None:
        """Close every stream (daemon shutdown); none is opened or registered from now on."""
        with self._lock:
            self._closing = True
            self._bound.clear()
            streams = list(self._streams.values())
            self._streams.clear()
            for stream in streams:
                with stream.lock:
                    stream.retired = True
        for stream in streams:
            stream.close()
