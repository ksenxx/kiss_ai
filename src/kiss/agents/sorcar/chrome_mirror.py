# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The tabs ``use_my_chrome`` works in, shown as Browser tabs.

A tab of the user's own Chrome is invisible to a user who sits at
another computer.  The daemon's Browser tab service streams it to every
KISS surface once it has a :class:`~kiss.agents.sorcar.tab_mirror.MirrorSession`
for it: here :class:`ChromeTabSession`, the DevTools protocol of the tab
spoken through the debugger of the Bridge extension
(:mod:`kiss.agents.sorcar.chrome_bridge`).  :func:`show` hands the tab
of every action to that service.

The extension's debugger is attached to a tab only between
:meth:`ChromeTabSession.attach` and :meth:`ChromeTabSession.detach`,
which the service calls when the first viewer has the tab on screen and
when the last one leaves: Chrome shows a "debugging this browser" bar
for as long.
"""

from __future__ import annotations

import functools
import logging
import threading
from collections import deque
from collections.abc import Callable
from typing import Any

from kiss.agents.sorcar import tab_mirror
from kiss.agents.sorcar.chrome_bridge import ChromeBridge, ChromeBridgeError, ChromeTabGoneError

logger = logging.getLogger(__name__)

#: The most of a tab's events that wait for a viewer, in characters of their frames.
MAX_BACKLOG = 16 * 1024 * 1024
# How long the extension is given to attach, to run a DevTools command and to detach.
_COMMAND_SECS = 30.0
# The actions the extension answers with the tab they worked in: its id, URL and title.
_TAB_ACTIONS = ("open_tab", "navigate", "activate_tab")
# Chrome's words for a tab whose page holds a frame of an extension other than the one
# that asks for its debugger, and what the Browser tab says before them: they tell a user
# neither what is in the way nor that it ends by itself.  Chrome takes the debugger back
# from a tab that gets such a frame and gives it again once the frame is gone.  Nothing is
# said of the agent: on a page that forbids eval its actions need the same debugger.
_OTHER_EXTENSION = "Cannot access a chrome-extension:// URL of different extension"
_NO_PICTURE = (
    "No live picture for now: this Chrome tab holds a frame of another extension (a password"
    " manager's pop-up, for example), and Chrome lets no other extension watch such a tab."
    " The picture comes by itself once that frame is gone."
)


def _tell(callback: Callable[..., None], *args: Any) -> None:
    """Call a viewer's *callback*; what it raises is logged, and the session goes on."""
    try:
        callback(*args)
    except Exception:
        logger.warning("A viewer of a Chrome tab failed on what it was told", exc_info=True)


def _in_plain_words(refusal: str) -> str:
    """Chrome's *refusal* of a tab's debugger, after what it means where its words do not say."""
    if _OTHER_EXTENSION in refusal:
        return f"{_NO_PICTURE} (Chrome: {refusal})"
    return refusal


class _Feed:
    """One attachment of the extension's debugger to a tab, told to its viewer in order.

    The bridge hands each message over on the thread that reads all of
    its replies (:meth:`put`), where nothing may wait: a viewer is told
    on a thread of the feed's own, so one that is slow, or that calls
    the bridge back, holds up nobody else.  What waits for the viewer
    is bounded (:data:`MAX_BACKLOG`): past it the feed is over and the
    tab is let go at once, since leaving single events out would break
    what the viewer makes of them without a word (a picture that is
    never acknowledged is the last one Chrome sends).  A viewer that
    never returns from what it is told keeps the feed's thread for
    good: nobody can take a thread back from the call it is in.
    """

    def __init__(
        self,
        bridge: ChromeBridge,
        tab_id: int,
        on_event: Callable[[str, dict[str, Any]], None],
        on_detached: Callable[[str], None],
    ) -> None:
        self._bridge = bridge
        self._tab_id = tab_id
        self._on_event = on_event
        self._on_detached = on_detached
        self.watch = 0  # the bridge's number of the attachment, once attached
        self._thread = threading.Thread(target=self._run, name=f"chrome-tab-{tab_id}", daemon=True)
        self._backlog: deque[tuple[dict[str, Any], int]] = deque()  # events and their sizes
        self._size = 0  # of the backlog
        self._end = ""  # why the events ended, once they have
        self._closed = False  # detach(): the viewer is told nothing more
        self._ready = threading.Condition()  # guards the four above

    @property
    def over(self) -> bool:
        """Whether the feed takes no more messages: it was closed, or its events ended."""
        return self._closed or bool(self._end)

    def attach(self) -> None:
        """Attach the extension's debugger to the tab; what it says waits for :meth:`start`.

        Raises:
            ChromeTabGoneError: Chrome has no such tab.
            ChromeBridgeError: No extension is connected, or Chrome
                refused the attach.
        """
        self.watch = self._bridge.attach_debugger(self._tab_id, self.put, _COMMAND_SECS)

    def start(self) -> None:
        """Start telling the viewer, on a thread of the feed's own."""
        self._thread.start()

    def put(self, msg: dict[str, Any], size: int) -> None:
        """Take one message of the attachment from the bridge (its listener); never waits.

        Args:
            msg: A ``debugger_event``, or the ``debugger_detached`` that
                ends them, with its ``reason``.
            size: The length of the message's frame.
        """
        with self._ready:
            if self.over:
                return
            if msg["type"] == "debugger_detached":
                self._end = f"the tab's debugger was detached: {msg.get('reason')}"
                if msg.get("reason") == "target_closed":
                    # Chrome's word for a tab that closed and for one that went to a page
                    # no extension may debug: the tab may still be there.
                    self._end = tab_mirror.Taken(self._end)
            elif self._backlog and self._size + size > MAX_BACKLOG:
                self._backlog.clear()
                self._end = (
                    f"the viewer fell behind: more than {MAX_BACKLOG >> 20} MB of the tab's "
                    "events waited for it"
                )
                # Now, not behind a viewer that may never return, and not on this thread,
                # which reads the extension's answer.  By the number the event carries:
                # a tab taken from another viewer has events before attach() has its number.
                threading.Thread(target=self._let_go, args=(msg["watch"],), daemon=True).start()
            else:
                self._backlog.append((msg, size))
                self._size += size
            self._ready.notify()

    def close(self) -> None:
        """Tell the viewer nothing more, and have the extension let go of the tab."""
        with self._ready:
            self._closed = True
            self._backlog.clear()
            self._ready.notify()
        self._let_go(self.watch)

    def join(self) -> None:
        """Wait until the viewer is told nothing any more, :data:`_COMMAND_SECS` at most.

        A closed feed tells nothing new, so this waits for what the
        viewer is being told; a viewer that closes its feed from what
        it is told has nothing to wait for.
        """
        if threading.current_thread() is not self._thread:
            self._thread.join(_COMMAND_SECS)

    def _let_go(self, watch: int) -> None:
        """Have the extension detach its debugger, unless the attachment *watch* is over there.

        The bridge knows: it sends nothing for an attachment Chrome
        ended, another viewer took or a lost connection carried.
        """
        try:
            self._bridge.detach_debugger(self._tab_id, watch, _COMMAND_SECS)
        except ChromeBridgeError as e:  # the connection went meanwhile, and the debugger with it
            logger.debug("Chrome tab %d was not detached: %s", self._tab_id, e)

    def _run(self) -> None:
        """Tell the viewer each event, then why they ended; nothing once the feed is closed."""
        while True:
            with self._ready:
                while not (self._backlog or self.over):
                    self._ready.wait()
                if self._closed:
                    return
                if not self._backlog:
                    break
                msg, size = self._backlog.popleft()
                self._size -= size
            _tell(self._on_event, msg["method"], msg.get("params") or {})
        _tell(self._on_detached, self._end)


class ChromeTabSession:
    """The DevTools protocol of one tab of the user's Chrome, through the Bridge extension.

    A :class:`~kiss.agents.sorcar.tab_mirror.MirrorSession`.  The tab's
    events and the end of the session are told on a thread of the
    session's own, in order, so a viewer may call the session from
    them.  A session never closes, navigates or resizes its tab.
    """

    def __init__(self, bridge: ChromeBridge, tab_id: int) -> None:
        """Name the tab; nothing is attached yet.

        Args:
            bridge: The bridge the Chrome's extension is connected to.
            tab_id: Chrome's id of the tab.
        """
        self._bridge = bridge
        self._tab_id = tab_id
        self._lock = threading.Lock()  # one attach or detach at a time
        self._feed: _Feed | None = None  # of the latest attachment

    def attach(
        self,
        on_event: Callable[[str, dict[str, Any]], None],
        on_detached: Callable[[str], None],
    ) -> None:
        """Attach the extension's debugger to the tab and start telling its DevTools events.

        An attachment of the session that ended before is closed first,
        as by :meth:`detach`: what its viewer is being told of it is
        waited for, and it is told no more of that attachment.  Of two
        callers that attach at once, one is refused.

        Args:
            on_event: Called with the method and the params of every
                DevTools event of the tab, in the order Chrome sent
                them.
            on_detached: Called once, with the reason, when the session
                ends other than through :meth:`detach`: Chrome detached
                the debugger (the tab was closed, the user cancelled
                the "debugging this browser" bar), the extension's
                connection was lost, another session took the tab, or
                the viewer fell more than :data:`MAX_BACKLOG` behind
                (or the bridge behind what the extension sent it).  The
                reason is a :class:`~kiss.agents.sorcar.tab_mirror.Taken`
                when Chrome says the tab closed, which it says of a
                living tab it took the debugger from as well.

        Raises:
            TabGoneError: Chrome has no such tab (any more).
            MirrorError: The session is attached already, no extension
                is connected, or Chrome refused (the tab shows a page
                that may not be debugged); the message is Chrome's,
                after what it means when the page holds a frame of
                another extension (:data:`_NO_PICTURE`).
        """
        with self._lock:
            old = self._feed
            if old is not None and not old.over:
                raise tab_mirror.MirrorError(f"tab {self._tab_id} is attached already")
            if old is not None:
                old.close()
        if old is not None:  # not under the lock, which what the viewer is being told may ask for
            old.join()
        with self._lock:
            if self._feed is not old:  # another caller attached meanwhile
                raise tab_mirror.MirrorError(f"tab {self._tab_id} is attached already")
            feed = _Feed(self._bridge, self._tab_id, on_event, on_detached)
            try:
                feed.attach()
            except ChromeTabGoneError as e:
                raise tab_mirror.TabGoneError(str(e)) from e
            except ChromeBridgeError as e:
                raise tab_mirror.MirrorError(_in_plain_words(str(e))) from e
            # The session's before the viewer is told anything: an event can
            # outrun the attach, and a viewer may send from what it is told.
            self._feed = feed
            try:
                feed.start()
            except BaseException:  # no thread to be had: nobody would let go of the tab
                self._feed = old
                feed.close()
                raise

    def send(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        """Run one DevTools command on the tab.

        Args:
            method: The command, e.g. ``"Page.startScreencast"``.
            params: Its parameters.

        Returns:
            The command's result.

        Raises:
            MirrorError: The session is not attached, or Chrome refused
                the command or did not answer.
        """
        feed = self._feed
        if feed is None or feed.over:
            raise tab_mirror.MirrorError(f"tab {self._tab_id} is not attached")
        command = {"tabId": self._tab_id, "watch": feed.watch, "method": method, "params": params}
        try:
            result: dict[str, Any] = self._bridge.call("debugger_send", command, _COMMAND_SECS)
        except ChromeBridgeError as e:
            raise tab_mirror.MirrorError(str(e)) from e
        return result

    def detach(self) -> None:
        """Detach the extension's debugger and leave the tab as it is; a no-op when not attached.

        Nothing the viewer is told begins once this has returned: what
        it is being told meanwhile is waited for, :data:`_COMMAND_SECS`
        at most (a viewer that never returns keeps its thread).  A
        viewer may call this from what it is told: nothing is waited
        for then, and that is the last it is told.
        """
        with self._lock:
            feed = self._feed
            if feed is not None:
                feed.close()
        if feed is not None:  # not under the lock, which what the viewer is being told may ask for
            feed.join()


REMOVAL_THREAD = "chrome-tab-removed"
"""The name of every thread that closes the Browser tab of a tab Chrome closed."""


def _key(tab_id: Any) -> str:
    """What names a Chrome tab among the tabs that are shown."""
    return f"chrome:{tab_id}"


def _unmirror_closed(bridge: ChromeBridge, origin: int, tab_id: int) -> None:
    """Close the Browser tab of a tab Chrome closed (*bridge*'s ``on_tab_removed``).

    On a thread of its own: the bridge's thread, which calls this, reads
    every reply and must not wait for what closes the Browser tab.
    """
    threading.Thread(
        target=_unmirror_removed, args=(bridge, origin, tab_id), name=REMOVAL_THREAD, daemon=True
    ).start()


def _unmirror_removed(bridge: ChromeBridge, origin: int, tab_id: int) -> None:
    """Close the Browser tab of *tab_id*, a tab the Chrome of the connection *origin* closed.

    Unless a later connection showed a tab of that id, in one step with
    that (:meth:`ChromeBridge.tab_gone`): the Chrome that said so may
    have been replaced by another profile's, whose tab of that id is
    another tab.
    """
    bridge.tab_gone(origin, tab_id, functools.partial(tab_mirror.unmirror, _key(tab_id)))


def show(bridge: ChromeBridge, origin: int, action: str, args: dict[str, Any], result: Any) -> None:
    """Hand the tab a ``use_my_chrome`` action worked in to what shows tabs.

    ``close_tab`` closes the tab's Browser tab, ``list_tabs`` shows
    nothing, and every other action shows its tab (the new one of
    ``open_tab``), with the URL and the title the extension answered
    with when it answered with the tab.  A tab Chrome closes later is
    closed there too.  An answer shown once another Chrome connected
    shows nothing, and closes no tab that Chrome's actions showed
    (:meth:`ChromeBridge.tab_shown`, :meth:`ChromeBridge.tab_gone`).
    Showing is :mod:`~kiss.agents.sorcar.tab_mirror`'s: it does nothing
    in a process without a daemon and never raises.

    Args:
        bridge: The bridge *action* went through.
        origin: The number of the connection that answered
            (:meth:`ChromeBridge.call_from`).
        action: The action that succeeded.
        args: Its arguments, under the extension's names.
        result: The extension's answer.
    """
    if action == "list_tabs":
        return
    tab = result if action in _TAB_ACTIONS and isinstance(result, dict) else {}
    tab_id = tab.get("id", args.get("tabId"))
    if not isinstance(tab_id, int):
        return  # nothing names the tab: Chrome's ids are integers
    if action == "close_tab":
        _unmirror_removed(bridge, origin, tab_id)
        return
    bridge.on_tab_removed = functools.partial(_unmirror_closed, bridge)
    session = ChromeTabSession(bridge, tab_id)
    url, title = str(tab.get("url") or ""), str(tab.get("title") or "")
    mirror = functools.partial(tab_mirror.mirror, _key(tab_id), session, url, title)
    bridge.tab_shown(origin, tab_id, mirror)
