# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A tab of a browser the daemon did not launch, shown as a Browser tab (a mirrored tab).

The Browser tab service (:mod:`kiss.server.browser_tab`) streams the
pages of the browser it launched.  A tab an agent drives in the user's
own Chrome (``attach_to_chrome``, ``use_my_chrome``) reaches the
service as a :class:`~kiss.agents.sorcar.tab_mirror.MirrorSession`, the
DevTools protocol of that one tab, and is shown the same way: a
:class:`MirroredTab` casts its picture to the surfaces that show it,
and runs on it what a viewer does there.

The tab stays the user's.  It is shown as it is: the screencast scales
its picture down to what the largest viewer shows, and nothing here
changes the page's size or zoom, navigates it or closes it; only what
a viewer does in the Browser tab reaches it.  Its session is attached
while a surface shows the tab and at no other time: a browser tells
its user about an attached debugger.

A browser may take its debugger from a tab that is still there (Chrome
does when the tab goes to a page no extension may debug) and refuse it
for as long.  The Browser tab stays: the session is attached again
``_ATTACH_INTERVAL`` seconds later, and at that pace while somebody
watches and it cannot be attached, which the viewers are told in the
browser's words.

A browser draws no picture of a tab its window does not show (a tab
behind another tab of the window, a minimised window) and casts none:
it sends ``Page.screencastVisibilityChanged`` instead.  A screenshot
makes it draw the tab once, without showing it, and the running
screencast then sends that picture as a frame.  While a hidden tab is
watched it is asked for a screenshot ``_DRAW_INTERVAL`` seconds after
each such report, the report that follows a screenshot's frame
included (Chrome for Testing 153 on Linux, 30 Nov 2026: the first
screenshot of a hidden tab took 3.0 s, the later ones 14 to 25 ms).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from kiss.agents.sorcar.tab_mirror import MirrorError, MirrorSession, TabGoneError, Taken
from kiss.server.frame_flow import FrameFlow

logger = logging.getLogger(__name__)

_ATTACH_INTERVAL = 2.0
# How long what a viewer asked of a tab before it was let go may still
# run: a browser that has stopped answering spends up to a command's
# whole timeout on each, and the detach waits behind them all.
_DRAIN_TIMEOUT = 2.0
_DRAW_INTERVAL = 0.25
# The screenshot that makes a browser draw a tab it does not show: of
# the whole view (a clipped one draws the page at the clip's size), and
# as cheap to encode and to carry as a picture gets, for it is not
# looked at.
_DRAW_PARAMS = {"format": "jpeg", "quality": 1, "optimizeForSpeed": True}


class _DroppedError(MirrorError):
    """A call asked of a tab nobody had watched for ``_DRAIN_TIMEOUT`` seconds was not made."""


class MirroredTab:
    """One mirrored tab: who watches it, its session while they do, its picture and its address.

    Lives on the service's loop: every method is called there.  The
    session's methods block, so a thread of the tab's own makes its
    calls, one at a time and in the order they were asked for.
    """

    def __init__(
        self,
        tab_id: str,
        key: str,
        session: MirrorSession,
        url: str,
        title: str,
        emit: Callable[[dict[str, Any], str], None],
        on_detached: Callable[[MirroredTab, str], None],
        quality: int,
        frame_interval: float,
    ) -> None:
        """Set up the mirror of one tab; nothing is asked of *session* before a viewer shows it.

        Args:
            tab_id: The Browser tab's id on every surface.
            key: What names the mirrored tab among all mirrors.
            session: The DevTools protocol of the tab.
            url: The page the tab shows, until the session says.
            title: The page's title, until the session says.
            emit: Sends an event to one connection (its id) or, given
                ``""``, to every client.
            on_detached: Called with this tab and the reason when the
                session has ended on its own for good (the tab closed,
                its debugger was cancelled, the connection was lost),
                or found its tab gone when it was to be attached.
            quality: The JPEG quality of the screencast's pictures.
            frame_interval: The least time between two frames sent on,
                in seconds.
        """
        self.tab_id = tab_id
        self.key = key
        self.url = url
        self.title = title
        self.can_go_back = False
        self.can_go_forward = False
        self._session = session
        self._emit = emit
        self._on_detached = on_detached
        self._quality = quality
        self._frame_interval = frame_interval
        self._loop = asyncio.get_running_loop()
        self._worker = ThreadPoolExecutor(1, thread_name_prefix=f"kiss-mirror-{tab_id}")
        # Per viewer (its connection id), the pixels its picture has at most.
        self._viewers: dict[str, tuple[int, int]] = {}
        self._flow: FrameFlow[dict[str, Any]] = FrameFlow(self._send_frame, self._loop.call_later)
        self._syncing = asyncio.Lock()
        self._attached = False
        self._ended = False
        # While nobody watches the tab (the last viewer left, or the mirror
        # ended), the time.monotonic() until which the calls asked for before
        # still run; those not started by then are dropped.  None while watched.
        self._drain_by: float | None = None
        # The newest frame not sent on yet, with the number the browser gave it.
        self._pending: tuple[dict[str, Any], int] | None = None
        # The picture of the newest frame kept since the screencast started.
        self._picture = ""
        self._last_frame_at = 0.0
        self._flush_handle: asyncio.TimerHandle | None = None
        self._draw_handle: asyncio.TimerHandle | None = None
        self._attach_handle: asyncio.TimerHandle | None = None
        # What the viewers were told when the session could not be attached; "" once it is.
        self._refusal = ""

    # ------------------------------------------------------------------
    # What the service asks of the tab
    # ------------------------------------------------------------------

    async def show(self, conn_id: str, width: int, height: int) -> None:
        """Record that a viewer shows the tab, and cast to it.

        Args:
            conn_id: The viewer's connection id.
            width: The most pixels its picture of the page has across.
            height: The most it has down.
        """
        if conn_id not in self._viewers:
            # With _sync's lines, the log says of a tab without a picture how far it got.
            logger.info("browser mirror: %s is shown by %s", self.tab_id, conn_id)
        self._viewers[conn_id] = (width, height)
        self._drain_by = None
        await self._sync()

    async def hide(self, conn_id: str) -> None:
        """Record that a viewer no longer shows the tab (it hid it, or disconnected).

        Args:
            conn_id: The viewer's connection id; one that does not show
                the tab is ignored.
        """
        self._flow.forget(conn_id)
        if self._viewers.pop(conn_id, None) is not None:
            if not self._viewers:
                self._start_draining()
            await self._sync()

    def acked(self, conn_id: str) -> None:
        """Record that a viewer received a frame (see :mod:`kiss.server.frame_flow`).

        Args:
            conn_id: The viewer's connection id.
        """
        self._flow.acked(conn_id)

    def describe(self, url: str, title: str) -> None:
        """Take the address and the title the tab's tool gives for it.

        They are shown while nobody watches the tab; a watched one
        reports its page's own.

        Args:
            url: The page the tab shows; ``""`` when the tool does not say.
            title: The page's title.
        """
        if self._attached or not url or (url, title) == (self.url, self.title):
            return
        self.url, self.title = url, title
        self._tell_state()

    async def call(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        """Run one DevTools command on the tab, after the ones asked for before it.

        Args:
            method: The command, e.g. ``"Page.reload"``.
            params: Its parameters.

        Returns:
            The command's result.

        Raises:
            MirrorError: Nobody watches the tab, so its session is not
                attached; or the session did not run the command.
        """
        return await self._run_attached(self._session.send, method, params)

    def post(self, method: str, params: dict[str, Any]) -> None:
        """Run one DevTools command on the tab without waiting for it; a failure is logged.

        The command is handed to the tab's thread before this returns:
        whatever is asked of the tab next (an address to load, the
        session let go) comes after it.

        Args:
            method: The command, e.g. ``"Input.dispatchKeyEvent"``.
            params: Its parameters.
        """
        asyncio.Task(self._call_quietly(method, params), loop=self._loop, eager_start=True)

    async def navigate(self, action: str, url: str) -> None:
        """Do what a viewer asked of the tab's address bar; a failure is shown in the tab.

        Args:
            action: ``back``, ``forward``, ``reload``, or ``go`` to *url*.
            url: The address to load.
        """
        try:
            if action in ("back", "forward"):
                await self._run_attached(self._step_history, 1 if action == "forward" else -1)
            elif action == "reload":
                await self.call("Page.reload", {})
            else:
                answer = await self.call("Page.navigate", {"url": url})
                if "errorText" in answer:
                    raise MirrorError(answer["errorText"])
        except MirrorError as exc:
            self._tell({"type": "browserError", "tab_id": self.tab_id, "text": str(exc)})

    async def answer_touch(self, touch_id: Any, question: str) -> None:
        """Tell the tab's viewers what a drag to the right from a finger's point would scroll.

        The tab's own document answers.  For a point on a page embedded
        in it the answer is that page's, which a session of this one
        tab cannot ask: as on what a plugin draws, a drag nobody can
        vouch for stays the page's.

        Args:
            touch_id: The id the viewer gave the finger, sent back with
                the answer.
            question: A script that is ``false`` in the tab's page when
                such a drag would scroll nothing.

        Raises:
            MirrorError: The tab did not answer (see :meth:`call`).
        """
        answer = await self.call(
            "Runtime.evaluate", {"expression": question, "returnByValue": True}
        )
        scrolls = answer["result"].get("value") is not False
        for conn_id in list(self._viewers):
            self._tell(
                {
                    "type": "browserTouch",
                    "tab_id": self.tab_id,
                    "id": touch_id,
                    "scrollsLeft": scrolls,
                },
                conn_id,
            )

    def end(self) -> asyncio.Future[None]:
        """End the mirror, once: nothing more of it is shown, and its session is detached.

        The mirrored tab itself stays as it is.

        Returns:
            What is done once the session is detached, after what it
            was doing.  Cancelling it leaves the detach to be made:
            a daemon that shuts down cancels whoever waits for it.
        """
        self._ended = True
        self._attached = False
        self._start_draining()
        self._stop_casting()
        self._cancel_attach_later()
        self._flow.close()
        detached = asyncio.shield(self._run(self._session.detach))
        self._worker.shutdown(wait=False)
        return detached

    # ------------------------------------------------------------------
    # The session, attached while somebody watches
    # ------------------------------------------------------------------

    def _run[T](self, call: Callable[..., T], *args: Any) -> asyncio.Future[T]:
        """Have the tab's thread make a blocking *call* of the session, after the ones before."""
        return self._loop.run_in_executor(self._worker, call, *args)

    async def _run_attached[T](self, call: Callable[..., T], *args: Any) -> T:
        """:meth:`_run` *call*, which uses the session; see :meth:`call` for the MirrorError."""
        if not self._attached:
            raise MirrorError("The browser of this tab is attached only while the tab is shown.")
        return await self._run(self._unless_let_go, call, *args)

    def _start_draining(self) -> None:
        """Nobody watches the tab: give what it was asked ``_DRAIN_TIMEOUT`` seconds more, once."""
        if self._drain_by is None:
            self._drain_by = time.monotonic() + _DRAIN_TIMEOUT

    def _unless_let_go[T](self, call: Callable[..., T], *args: Any) -> T:
        """On the tab's thread: make *call*, unless nobody has watched the tab for too long.

        What was asked before the last viewer left (the text typed
        last) still reaches the tab for ``_DRAIN_TIMEOUT`` seconds;
        past that it is dropped, so the detach queued behind it comes
        soon, a screencast restart of a resize just before included.
        """
        drain_by = self._drain_by
        if drain_by is not None and time.monotonic() > drain_by:
            raise _DroppedError("Nobody watched this tab any more when this was to be done.")
        return call(*args)

    def _step_history(self, step: int) -> None:
        """On the tab's thread: go *step* entries through the tab's history, if it has them.

        The entry is looked up and gone to in one call, so a command
        asked for meanwhile (another address to load, a second Back)
        runs after both: it cannot land between them and be undone.
        """
        history = self._session.send("Page.getNavigationHistory", {})
        entries = history["entries"]
        at = history["currentIndex"] + step
        if 0 <= at < len(entries):
            self._session.send("Page.navigateToHistoryEntry", {"entryId": entries[at]["id"]})

    async def _call_quietly(self, method: str, params: dict[str, Any]) -> None:
        try:
            await self.call(method, params)
        except MirrorError as exc:
            logger.debug("browser mirror: %s did not run %s: %s", self.tab_id, method, exc)

    async def _sync(self) -> None:
        """Attach the session and cast while somebody watches; let the session go when nobody does.

        One change at a time, in the order the viewers came and went.
        The screencast is started over for every viewer that comes or
        goes: its pictures are as large as the largest viewer shows
        them, and a browser casts a frame when the page has changed,
        the first one of a screencast aside.  A session that cannot be
        attached, or does not cast, is let go and the reason shown in
        the tab; it is tried again ``_ATTACH_INTERVAL`` seconds later,
        and when a viewer reports.  One whose tab is gone has nothing
        to show: it has ended as if it had said so itself.
        """
        async with self._syncing:
            if self._ended:
                return
            sizes = list(self._viewers.values())
            try:
                if not sizes:
                    self._refusal = ""
                    await self._let_go()
                    return
                if self._attached:
                    await self.call("Page.stopScreencast", {})
                else:
                    await self._run(
                        self._session.attach, self._on_session_event, self._on_session_detached
                    )
                    if self._ended:
                        return  # ended meanwhile: the detach waits behind this attach
                    self._attached = True
                    self._refusal = ""
                    self._cancel_attach_later()  # a viewer's report was faster
                    logger.info("browser mirror: %s is attached", self.tab_id)
                    await self.call("Page.enable", {})
                    await self._report_state()
                self._picture = ""  # who has come gets the first frame, whatever it shows
                await self.call(
                    "Page.startScreencast",
                    {
                        "format": "jpeg",
                        "quality": self._quality,
                        "maxWidth": max(width for width, _ in sizes),
                        "maxHeight": max(height for _, height in sizes),
                        "everyNthFrame": 1,
                    },
                )
            except TabGoneError as exc:
                self._on_detached(self, str(exc))
            except _DroppedError:
                # Late, not refused: a viewer back meanwhile has its own
                # sync queued behind this one, which attaches again.
                await self._let_go()
            except MirrorError as exc:
                await self._let_go()
                if not self._viewers:
                    return  # they left meanwhile: nothing was refused to anybody
                if str(exc) != self._refusal:  # in the log once, not at every try
                    logger.info("browser mirror: %s is not attached: %s", self.tab_id, exc)
                self._refusal = str(exc)
                self._tell({"type": "browserError", "tab_id": self.tab_id, "text": self._refusal})
                self._attach_later()

    def _attach_later(self) -> None:
        """Have the session attached again in ``_ATTACH_INTERVAL`` seconds, by one timer.

        Not that of a mirror that has ended: a refusal may arrive after it.
        """
        if self._attach_handle is None and not self._ended:
            self._attach_handle = self._loop.call_later(_ATTACH_INTERVAL, self._attach_again)

    def _cancel_attach_later(self) -> None:
        """Forget the try that is waited for, if one is: the session is attached, or has ended."""
        if self._attach_handle is not None:
            self._attach_handle.cancel()
            self._attach_handle = None

    def _attach_again(self) -> None:
        self._attach_handle = None
        asyncio.ensure_future(self._sync())

    async def _let_go(self) -> None:
        """Detach the session, which ends its screencast; a no-op when it is not attached."""
        if not self._attached:
            return
        self._attached = False
        self._stop_casting()
        await self._run(self._session.detach)

    def _on_session_event(self, method: str, params: dict[str, Any]) -> None:
        """A DevTools event of the tab, on a thread of its session: handled on the loop."""
        self._to_loop(self._on_event, method, params)

    def _on_session_detached(self, reason: str) -> None:
        """The session has ended on its own, said on a thread of its own: taken on the loop."""
        self._to_loop(self._on_ended, reason)

    def _on_ended(self, reason: str) -> None:
        """The session has ended on its own: for good, unless its browser took the debugger away.

        Then the tab may still be there (:class:`~kiss.agents.sorcar.tab_mirror.Taken`):
        its Browser tab stays, and the session is attached again.  Not
        that of a mirror that has ended meanwhile (its tab was closed).
        """
        if self._ended or not isinstance(reason, Taken):
            self._on_detached(self, reason)
            return
        logger.info("browser mirror: %s: %s; the Browser tab stays", self.tab_id, reason)
        self._attached = False
        self._stop_casting()
        self._attach_later()

    def _to_loop(self, callback: Callable[..., None], *args: Any) -> None:
        # A loop that is closed is that of a daemon that has shut down.
        with contextlib.suppress(RuntimeError):
            self._loop.call_soon_threadsafe(callback, *args)

    def _on_event(self, method: str, params: dict[str, Any]) -> None:
        if not self._attached:
            return  # of a session let go since
        if method == "Page.screencastFrame":
            self._on_frame(params)
        elif method == "Page.screencastVisibilityChanged":
            if not params["visible"] and self._draw_handle is None:
                self._draw_handle = self._loop.call_later(_DRAW_INTERVAL, self._draw)
        elif (
            method in ("Page.frameNavigated", "Page.navigatedWithinDocument", "Page.loadEventFired")
            and "parentId" not in params.get("frame", {})  # not of a page embedded in the tab's
        ):
            asyncio.ensure_future(self._report_state_quietly())

    # ------------------------------------------------------------------
    # The address and the title
    # ------------------------------------------------------------------

    async def _report_state(self) -> None:
        """Tell every surface the address, the title and the history the tab's page has now."""
        history = await self.call("Page.getNavigationHistory", {})
        if not self._attached:
            # Let go while the page answered: the tab shows what its tool
            # says (describe), which may be newer than this answer.
            return
        at = history["currentIndex"]
        entry = history["entries"][at]
        self.url, self.title = entry["url"], entry["title"]
        self.can_go_back = at > 0
        self.can_go_forward = at < len(history["entries"]) - 1
        self._tell_state()

    async def _report_state_quietly(self) -> None:
        with contextlib.suppress(MirrorError):  # let go since the page said it had moved
            await self._report_state()

    def _tell_state(self) -> None:
        self._tell(
            {
                "type": "browserState",
                "tab_id": self.tab_id,
                "url": self.url,
                "title": self.title,
                "canGoBack": self.can_go_back,
                "canGoForward": self.can_go_forward,
            }
        )
        if self._refusal:  # a page takes a state for the end of an error, and this one holds
            self._tell({"type": "browserError", "tab_id": self.tab_id, "text": self._refusal})

    def _tell(self, event: dict[str, Any], conn_id: str = "") -> None:
        """Send *event* on, unless the mirror has ended: its tab is closed on every surface."""
        if not self._ended:
            self._emit(event, conn_id)

    # ------------------------------------------------------------------
    # The picture
    # ------------------------------------------------------------------

    def _on_frame(self, params: dict[str, Any]) -> None:
        """Keep a screencast frame for the viewers, who get one every ``frame_interval`` at most.

        The browser casts its next frame once this one is acknowledged,
        which it is when it is sent on or a newer one has replaced it:
        the browser captures no faster than the viewers are served.
        The frame carries the size of the page in CSS pixels, in which
        the viewers send their pointer positions.  A frame that shows
        what the one before it did is not kept: a tab its window does
        not show is drawn, and cast, again and again (:meth:`_draw`).
        """
        number = int(params["sessionId"])
        if params["data"] == self._picture:
            self._ack(number)
            return
        self._picture = params["data"]
        if self._pending is not None:
            self._ack(self._pending[1])
        size = params.get("metadata", {})
        frame = {
            "type": "browserFrame",
            "tab_id": self.tab_id,
            "data": params["data"],
            "width": size.get("deviceWidth", 0),
            "height": size.get("deviceHeight", 0),
        }
        self._pending = (frame, number)
        if self._flush_handle is None:
            wait = self._last_frame_at + self._frame_interval - time.monotonic()
            self._flush_handle = self._loop.call_later(max(0.0, wait), self._flush)

    def _flush(self) -> None:
        """Send the kept frame to every viewer its link has room for, and acknowledge it."""
        self._flush_handle = None
        assert self._pending is not None  # kept with the timer that runs this
        frame, number = self._pending
        self._pending = None
        self._ack(number)
        self._last_frame_at = time.monotonic()
        for conn_id in list(self._viewers):
            self._flow.offer(conn_id, frame)

    def _ack(self, number: int) -> None:
        self.post("Page.screencastFrameAck", {"sessionId": number})

    def _send_frame(self, conn_id: str, frame: dict[str, Any]) -> None:
        self._tell(dict(frame), conn_id)

    def _draw(self) -> None:
        """Have the browser draw the tab its window does not show, once (see the module's text)."""
        self._draw_handle = None
        self.post("Page.captureScreenshot", _DRAW_PARAMS)

    def _stop_casting(self) -> None:
        """Forget the frame kept and the timers of a screencast that is over."""
        for handle in (self._flush_handle, self._draw_handle):
            if handle is not None:
                handle.cancel()
        self._flush_handle = self._draw_handle = None
        self._pending = None
