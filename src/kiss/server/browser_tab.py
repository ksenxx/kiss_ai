# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Stream the daemon machine's browser into a tab on every surface.

The daemon may run on a remote machine the user reaches only over ssh.
This service launches that machine's default browser (or the closest
Chromium-family browser, see :mod:`kiss.core.default_browser`) with a
KISS-owned persistent profile, and turns every browser page into one
KISS tab: JPEG frames from the DevTools ``Page.startScreencast`` API are
pushed to every client that shows the tab, and the clients' mouse,
wheel, keyboard and paste events are replayed through ``Input.*``.
A client acknowledges every frame it gets (``browserFrameAck``), and
no more than two frames are in flight to it at a time
(:mod:`kiss.server.frame_flow`): a slow link gets the newest frame at
its own pace instead of a backlog that stalls the link's keepalive
and drops the connection.

A viewer reports the CSS size it shows the page at and the device
pixels its screen has per CSS pixel (``browserViewport`` {width, height,
scale}).  The page takes that size as its viewport and is streamed at
that scale, so a frame has one pixel per pixel of the viewer's screen:
a frame of one pixel per CSS pixel, stretched over the 2x2 device pixels
of a HiDPI screen, looked soft and grainy.  A browser nobody can look
at (headless, or headed on a virtual display) draws the page enlarged
for this, see ``BrowserTabService._fit``; a browser on a real desktop
is drawn by its display, and is streamed at up to the viewer's scale.

The browser is this daemon's machine's.  A ``browserOpen`` stamped
``machine`` (the chat is bound to a registered machine) goes to that
machine's daemon instead, through :mod:`kiss.server.remote_views`,
which shows the page here as the tab ``browser__N@machine`` and
forwards the tab-addressed commands by that id.

An agent drives a page of this browser through a tab of its own
(:meth:`BrowserTabService.open_for_agent`).  A page opened for the
user (:meth:`BrowserTabService.open_for_user`: a connector's sign-in
page) is remembered under its URL while its tab is open, and the agent
that asks for that URL is given that very tab, once
(:meth:`BrowserTabService.take_for_agent`): it completes the page in
front of the user instead of loading a copy of it elsewhere.

A tab an agent drives in a browser the daemon did not launch (the
user's own Chrome: ``attach_to_chrome``, ``use_my_chrome``) is shown
the same way, as a tab of this service with an id from the same
counter (:meth:`BrowserTabService.mirror`, the
:class:`~kiss.agents.sorcar.tab_mirror.TabMirrors` of the daemon).  Its
page is not the service's: it is cast as it is, never fitted to a
viewer, and closing its Browser tab leaves it open
(:mod:`kiss.server.browser_mirror`).

Playwright is asyncio-based, so the service owns a private event loop
thread; the public methods are thread-safe and may be called from the
daemon's command executor threads or from its server loop.

Events broadcast to clients (``tabId: ""`` reaches every client; frames
and ``browserTouch`` carry ``connId`` and reach only the clients that
show the tab):

- ``openBrowserTab``  {tab_id, url, title, browser, note, focus, popup}
- ``browserTabs``     {tabs: [openBrowserTab events]} - the snapshot a
  connecting client reconciles against (drops tabs closed while it
  was away)
- ``browserState``    {tab_id, url, title, canGoBack, canGoForward}
- ``browserFrame``    {tab_id, data (base64 JPEG), width, height} -
  ``width`` and ``height`` are the page's size in CSS pixels, whatever
  the scale of the picture (pointer positions are sent in them);
  answered by the client with ``browserFrameAck`` {tab_id}
- ``browserTouch``    {tab_id, id, scrollsLeft} - the answer to a
  ``browserInput`` event {kind: "touch", id, x, y} (a finger went
  down on the page at that point): whether a drag to the right from
  there would scroll something on the page.  The phone layout of the
  webapp turns such a drag into its swipe back only when it would not.
- ``closeBrowserTab`` {tab_id}
- ``browserError``    {tab_id, text}
"""

from __future__ import annotations

import asyncio
import base64
import concurrent.futures
import contextlib
import functools
import ipaddress
import json
import logging
import math
import os
import re
import signal
import sys
import threading
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar
from urllib.parse import quote, urlsplit

from kiss.agents.sorcar import tab_mirror
from kiss.agents.sorcar.web_stealth import (
    SHIM_DIR_NAME,
    disabled_blink_features,
    external_app_guard,
    headed_user_agent,
    virtual_display,
)
from kiss.agents.sorcar.web_use_tool import end_driver_and_browser
from kiss.core.browser_handoff import is_headless_environment
from kiss.core.config import machine_home
from kiss.core.default_browser import ResolvedBrowser, resolve_browser
from kiss.core.locked import locked_call
from kiss.core.processes import child_environ, process_identity, signal_unreaped_child
from kiss.core.tool_interrupt import call_without_injection
from kiss.server.browser_mirror import MirroredTab
from kiss.server.cdp_relay import CdpRelay
from kiss.server.frame_flow import FrameFlow

if TYPE_CHECKING:
    from playwright.async_api import (
        BrowserContext,
        CDPSession,
        Frame,
        Page,
        Playwright,
        ViewportSize,
    )
    from playwright.async_api._context_manager import PlaywrightContextManager

    from kiss.server.json_printer import JsonPrinter

logger = logging.getLogger(__name__)
_T = TypeVar("_T")

TAB_ID_PREFIX = "browser__"
_FALLBACK_HOME = "https://www.google.com"
_DEFAULT_VIEWPORT = (1280, 800)
# Unchanged by the viewer's scale.  On a dense text page shown 1280x720
# on a screen of two device pixels per CSS pixel, a frame at scale 1 is
# 186 KB and 18.0 dB (PSNR against the page as that screen would draw
# it), and 18.2 dB at quality 90 for 355 KB: the stretch is what blurs,
# not the encoding.  At scale 2 quality 60 gives 27.0 dB for 497 KB, and
# quality 80 another 1.4 dB for 696 KB, a difference nobody sees once a
# frame pixel is a device pixel.
_JPEG_QUALITY = 60
_MIN_FRAME_INTERVAL = 1 / 15
# The most device pixels per CSS pixel a page is streamed at (a phone's
# screen has 3), and the most pixels a frame gets through the scale: a
# viewer larger than this at scale 1 (4K) is streamed as it always was.
_MAX_SCALE = 3.0
_MAX_FRAME_PIXELS = 3840 * 2160
# How long a change of a page's zoom waits for the browser to answer the
# viewers' pointer events under way: see ``_remapped``.
_ANSWER_TIMEOUT = 1.0
# How soon a screencast change that Chrome refused is tried again, and
# the longest pause between two tries (it doubles): see ``_sync_cast``.
_CAST_RETRY_MIN = 0.05
_CAST_RETRY_MAX = 2.0
# How long Chrome gets to cast the first frame of a screencast before
# the screencast is started over, twice as long each time up to
# ``_CAST_RETRY_MAX``: see ``_watch_cast``.
_FIRST_FRAME_TIMEOUT = 0.5
# How many times a page whose frames show a view of another size than
# the one it was fitted to is given that size again, for each fit: see
# ``_on_frame``.
_VIEW_RESTORES = 3
# How many frames in a row whose picture is not of the view they report
# are kept from the viewers: see ``_on_frame``.
_STALE_PICTURES = 3
_OPEN_TIMEOUT = 90.0
_CALL_TIMEOUT = 30.0
# How long attaching a CDP session to a new page gets (_register): three
# round trips to a browser that has just created the page.  A browser
# that stops answering would otherwise hold every waiter on the
# attachment for good: the open, a second registration of the page and
# the cleanup of a cancelled open.
_ATTACH_TIMEOUT = 10.0
# How long a browser that has just been launched gets to write its
# DevTools endpoint to the profile, and how often the profile is read
# for it: see ``_cdp_url_published``.
_PORT_FILE_TIMEOUT = 10.0
_PORT_FILE_POLL = 0.02
# Longest an agent thread waiting for an open goes without a bytecode
# check point, i.e. without noticing the task runner's Stop.
_WAIT_SLICE = 0.5
# After terminating a hung script, how long the page gets to answer a probe.
_INTERRUPT_PROBE_TIMEOUT = 3.0
# How long ``page.close()`` gets before the page is closed through
# DevTools instead (a normal close takes milliseconds; see _close_page).
_CLOSE_TIMEOUT = 2.0
# How long closing the browser (``context.close()``: Playwright waits for
# the browser *process* to exit, with no deadline of its own) and stopping
# the driver each get in _teardown_locked.  A healthy browser exits in well
# under a second; one that does not exit on ``Browser.close`` must not
# keep the lifecycle lock, or every later open would queue behind it.
_TEARDOWN_TIMEOUT = 5.0
# The longest side of a page's viewport, in CSS pixels: no screen has
# one that long (an 8K screen is 7680 wide), and Chrome takes none
# above 10,000,000, which a viewer that reports nonsense may name.
_MAX_VIEWPORT_SIDE = 16384
# Longest line kept from a browser's own stderr in a launch-failure summary.
_FAILURE_LINE_LIMIT = 300

# How the bar of a mirrored tab names its browser: the user's own, which
# the daemon neither launched nor knows the name of.
_MIRRORED_BROWSER = ResolvedBrowser("Your Chrome", None, False)

_MODIFIER_BITS = {"alt": 1, "ctrl": 2, "meta": 4, "shift": 8}
_KEY_TEXT = {"Enter": "\r"}
# What a drag to the right from a point of a document would scroll, for
# _scrolls_left.  True when something around the point scrolls sideways
# and stands more than a pixel (sizes are rounded) from its left end:
# the element at the point, one of its ancestors (through open shadow
# roots and slots) or the window.  As the browser has it:
# - an element scrolls when its overflow-x is auto or scroll, unless it
#   is a row or a column of a table (or a group of them), and a text
#   field always;
# - the window scrolls unless the overflow-x of the root element says
#   otherwise, or the body's while the root's overflow is visible; the
#   element that speaks for the window is no scroller of its own, nor
#   is the one whose offsets and sizes are the window's (the root, or
#   the body of a page without a doctype);
# - offsets start at the right end, and are then 0 or less, where the
#   text runs from right to left or the lines do: for the window, where
#   the body's do;
# - the body is not heard, on either count, when it has no box or
#   containment is in effect on it or on the root: the root alone then
#   speaks for the window, and the body scrolls like any element.
#   Style containment always is in effect (contain, a size
#   container-type and content-visibility bring it); size containment
#   is not on a table or a part of one other than its caption, layout
#   and paint containment are not on a table's rows and columns, and
#   none of the three is on an inline box.
# The frame element when the point is on an embedded page, whose own
# answer then decides.  True as well on what a plugin draws (a PDF, an
# <object>): nothing here can look into it, and a drag nobody can vouch
# for stays the page's.  False otherwise.
_SCROLLS_LEFT_JS = """([x, y]) => {
  let el = document.elementFromPoint(x, y);
  while (el && el.shadowRoot) {
    const inner = el.shadowRoot.elementFromPoint(x, y);
    if (inner === el) break;
    el = inner;
  }
  const offLeftEnd = (box, left, flow) => {
    const fromRight = flow.writingMode === 'horizontal-tb'
      ? flow.direction === 'rtl'
      : flow.writingMode.endsWith('-rl');
    return left + (fromRight ? box.scrollWidth - box.clientWidth : 0) > 1;
  };
  const root = document.documentElement;
  const body = document.body;
  const rootStyle = getComputedStyle(root);
  const bodyStyle = body && getComputedStyle(body);
  const tablePart = /^table-(row|column|header|footer)/;
  const contained = ({contain, containerType, contentVisibility, display}) => {
    if (/style|content|strict/.test(contain) || /size/.test(containerType)
        || /auto|hidden/.test(contentVisibility)) return true;
    if (/^(none|contents|inline)$/.test(display)) return false;
    return /size/.test(contain) && !/^(inline-)?table(?!-caption)/.test(display)
      || /layout|paint/.test(contain) && !tablePart.test(display);
  };
  const heard = body && !/^(none|contents)$/.test(bodyStyle.display)
    && !contained(rootStyle) && !contained(bodyStyle);
  const rootIsSilent = rootStyle.overflowX === 'visible' && rootStyle.overflowY === 'visible';
  const speaker = heard && rootIsSilent ? body : root;
  const scroller = document.scrollingElement;
  for (let node = el; node; node = node.assignedSlot || node.parentNode || node.host) {
    if (node.nodeType !== 1 || node === speaker || node === scroller) continue;
    const style = getComputedStyle(node);
    const scrolls = (style.overflowX === 'auto' || style.overflowX === 'scroll')
      && !tablePart.test(style.display) || node instanceof HTMLInputElement;
    if (scrolls && offLeftEnd(node, node.scrollLeft, style)) return true;
  }
  const overflow = getComputedStyle(speaker).overflowX;
  if (overflow !== 'hidden' && overflow !== 'clip'
      && offLeftEnd(scroller || root, scrollX, heard ? bodyStyle : rootStyle)) return true;
  if (el instanceof HTMLIFrameElement || el instanceof HTMLFrameElement) return el;
  return el instanceof HTMLEmbedElement || el instanceof HTMLObjectElement;
}"""
# Where the point (x, y) of a document lies in the page a frame element
# of it embeds, however the frame is drawn (scaled, turned, zoomed).
# The browser maps it: a mouse event on the element carries the point
# as offsets from the element's padding edge, in zoomed pixels.  They
# are read while the event is on its way, when it still has its target
# (one in a shadow tree loses it afterwards).  A browser without
# currentCSSZoom (Chromium before 128) gives no point: the question
# then fails, and a finger without an answer scrolls the page.
_FRAME_POINT_JS = """(frame, [x, y]) => {
  let at;
  frame.addEventListener('kiss-touch', e => { at = [e.offsetX, e.offsetY]; }, {once: true});
  frame.dispatchEvent(new MouseEvent('kiss-touch', {clientX: x, clientY: y}));
  const style = getComputedStyle(frame);
  const zoom = frame.currentCSSZoom;
  return [
    at[0] / zoom - parseFloat(style.paddingLeft),
    at[1] / zoom - parseFloat(style.paddingTop),
  ];
}"""
# A host name, with what may follow it directly: a port, then a path, a
# query or a fragment.
_HOST_RE = re.compile(r"^[\w.-]+(\.[a-z]{2,})(:\d+)?([/?#].*)?$", re.IGNORECASE)
# A scheme and ``://`` where the text starts (``blob:`` and
# ``view-source:`` wrap such a URL): a ``://`` further in belongs to a
# URL in a query, or among the words of a search.
_SCHEME_RE = re.compile(r"(?:(?:blob|view-source):)?[a-z][a-z0-9+.-]*://", re.IGNORECASE)
# The ``BrowserType.launch_persistent_context: `` prefix of a Playwright
# message: a capitalised class name, a dot and a method (a lower-case
# ``chrome.exe: Access is denied.`` is a file name, not an API).
_PLAYWRIGHT_API_PREFIX_RE = re.compile(r"^[A-Z]\w+\.\w+: ")


def _set_event() -> asyncio.Event:
    """An event that is set."""
    event = asyncio.Event()
    event.set()
    return event


@dataclass
class _PageRecord:
    """One browser page and the clients currently looking at it."""

    tab_id: str
    page: Page
    cdp: CDPSession | None = None
    # Chromium's target id: how an agent's own CDP client names this page.
    target_id: str = ""
    # Set once the CDP session is attached (or attaching failed): a
    # second registration of the same page waits for it.
    attached: asyncio.Event = field(default_factory=asyncio.Event)
    # Per viewer, the CSS size it shows the page at and the scale it is
    # streamed at (_frame_scale); ``shown`` is the last one reported,
    # which the page takes (_fit).
    viewers: dict[str, tuple[int, int, float]] = field(default_factory=dict)
    shown: tuple[int, int, float] = (*_DEFAULT_VIEWPORT, 1.0)
    # How many times its CSS size the page is drawn (_fit): a pointer's
    # position is in CSS pixels times this.
    zoom: float = 1.0
    # The CSS size and the zoom the service's own device metrics override
    # last gave the page; None while the page has only Playwright's.
    metrics: tuple[int, int, float] | None = None
    # What the page was fitted to before and what it is fitted to now
    # (_fit), each as (the picture's size in pixels, the page's CSS
    # size): the CSS size of the page in a frame of that many pixels.
    fits: list[tuple[tuple[int, int], tuple[int, int]]] = field(
        default_factory=lambda: [(_DEFAULT_VIEWPORT, _DEFAULT_VIEWPORT)]
    )
    # Set by a frame of a view that has neither size (_on_frame) until
    # the view is given its size again (_fit), and how many times that
    # was since the page's fit last changed.
    astray: bool = False
    strays: int = 0
    # How many frames in a row had a picture of another view than the
    # one they report (_on_frame).
    stale: int = 0
    # Per viewer, the frames in flight and the one held back (see
    # frame_flow); set by _reserve, which creates the record.
    flow: FrameFlow[dict[str, Any]] = field(init=False)
    # Whether Chrome is screencasting the page, and the lock under which
    # ``_sync_cast`` changes that, one command at a time.
    casting: bool = False
    cast_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    # Whether the screencast started last has yet to cast a frame that
    # was sent on, and the timer that starts it over unless it does
    # (_watch_cast): None once one came, and while the page is not cast.
    frameless: bool = False
    frame_watch: asyncio.TimerHandle | None = None
    # The timer that tries again the change of the screencast Chrome
    # refused last (_sync_cast): None unless one is to be tried again.
    cast_retry: asyncio.TimerHandle | None = None
    # Held while the page's size or zoom changes (_fit) and while an
    # agent's screenshot of it is taken (_take_screenshot).
    drawing: asyncio.Lock = field(default_factory=asyncio.Lock)
    # A pointer event is sent multiplied by the zoom, and must meet that
    # zoom (_remapped): ``steady`` is cleared while the page is drawn at
    # another, and ``idle`` while the browser has not answered a
    # viewer's pointer event (``pointing`` counts them).  A viewer's
    # events wait ``in_turn`` for the ones before them to be sent.
    steady: asyncio.Event = field(default_factory=_set_event)
    idle: asyncio.Event = field(default_factory=_set_event)
    pointing: int = 0
    in_turn: asyncio.Lock = field(default_factory=asyncio.Lock)
    last_frame_at: float = 0.0
    pending_frame: dict[str, Any] | None = None
    pending_session: int | None = None
    flush_handle: asyncio.TimerHandle | None = None
    url: str = ""
    title: str = ""
    can_go_back: bool = False
    can_go_forward: bool = False
    # Set when the service closes the page itself: a navigation this
    # aborts is no error to report.
    closing: bool = False
    # The URL ``open_for_user`` opened this tab on, until an agent takes
    # the tab over (``take_for_agent``); ``None`` for every other tab.
    handoff_url: str | None = None


@dataclass
class _OpenClaim:
    """Who owns the tab an agent thread's open makes; read and written on the loop only.

    The open records its tab here unless the thread stopped waiting
    (``abandoned``), and closes the tab itself when it did; the
    thread's give-up closes a tab already recorded.  Both steps run on
    the loop without an ``await`` inside, so exactly one of them sees
    the other's mark and the tab is never left without an owner.
    """

    abandoned: bool = False
    tab_id: str = ""


@dataclass(frozen=True)
class AgentTab:
    """A browser tab opened for an agent, which drives it through its own CDP client.

    Attributes:
        tab_id: The KISS tab id (``browser__N``) shown on every surface.
        target_id: Chromium's target id of the page, so a second CDP
            client can tell this page from the user's other tabs.
        cdp_url: ``ws://127.0.0.1:<port>/devtools/browser/<id>``, the
            DevTools endpoint to attach to (``connect_over_cdp`` accepts
            it): the browser's own, or that of the relay which keeps a
            page drawn enlarged for its viewers in CSS pixels for the
            agent (:mod:`kiss.server.cdp_relay`).  The id is minted at
            launch, so it names this browser instance.
    """

    tab_id: str
    target_id: str
    cdp_url: str


def home_url() -> str:
    """The page a new browser tab opens on: ``$KISS_BROWSER_HOME`` or Google."""
    return os.environ.get("KISS_BROWSER_HOME", "").strip() or _FALLBACK_HOME


def normalize_url(text: str) -> str:
    """Turn address-bar input into a URL.

    Args:
        text: What the user typed: a URL, a bare host name, or words.

    Returns:
        ``text`` unchanged when it starts with a scheme, ``https://`` + text
        for a host name, ``http://`` + text for an IP address or
        ``localhost`` (as browsers do: a LAN device or local server has
        no certificate), otherwise a Google search for the words.
    """
    text = text.strip()
    if not text:
        return home_url()
    if _SCHEME_RE.match(text) or text.startswith(("about:", "chrome:", "data:", "file:")):
        return text
    if " " not in text:
        if _is_ip_address(text):
            return "http://" + text
        if _HOST_RE.match(text):
            return "https://" + text
    return "https://www.google.com/search?q=" + quote(text)


def _result_in_slices[T](future: concurrent.futures.Future[T], timeout: float) -> T:
    """Return *future*'s result, waiting in :data:`_WAIT_SLICE` slices.

    One ``future.result(timeout)`` is a C-level wait that an exception
    injected into the thread (the task runner's Stop) cannot interrupt:
    it would land only once the open finished, possibly minutes later.
    The Stop is raised between two steps of the wait, never inside one
    (``call_without_injection``): each takes a lock the loop thread
    needs to end the future, and a Stop raised as it is taken would
    leave it held for good (CPython gh-74174).

    Raises:
        TimeoutError: *timeout* passed first.
    """
    deadline = time.monotonic() + timeout
    while not call_without_injection(future.done):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"no answer from the browser within {timeout:g}s")
        call_without_injection(concurrent.futures.wait, [future], min(remaining, _WAIT_SLICE))
    return call_without_injection(future.result)


def _offer_new_loop(offered: list[asyncio.AbstractEventLoop]) -> None:
    """Make an event loop and put it in *offered*: one step for ``call_without_injection``."""
    offered.append(asyncio.new_event_loop())


def _run_loop(offered: list[asyncio.AbstractEventLoop], requests: set[asyncio.Task[Any]]) -> None:
    """Run the loop *offered* until it is stopped, then close it: the service's loop thread.

    The loop is the thread's once it has taken it out of *offered*, and
    a starter that gives the start up takes it back the same way:
    whoever takes the loop closes it, so no start leaves one open.  A
    stop asked for before the loop runs ends the run at once.

    *requests*, the loop's requests in flight (:func:`_run_request`),
    are let go of when the thread stops running the loop, however that
    ends: one the loop did not end never will.
    """
    try:
        loop = offered.pop()
    except IndexError:
        return  # the starter took it back
    try:
        loop.run_forever()
        loop.close()
    finally:
        requests.clear()


def _run_request(
    requests: set[asyncio.Task[Any]],
    future: concurrent.futures.Future[Any],
    timeout: float | None,
    request: Callable[[], Coroutine[Any, Any, Any]],
) -> None:
    """Start ``request()`` on the running loop: the loop's side of ``_run_threadsafe``.

    The coroutine is made here, on the loop's thread, which no Stop is
    injected into: the thread that asked never holds one it could
    leave un-awaited.  *future*, which that thread made before it
    queued this call, ends as the request does (cancelling it does not
    stop the request: no caller does).

    Args:
        requests: The loop's requests in flight, which holds this one
            until it ends.
        future: The asking thread's handle on the request.
        timeout: Seconds after which the request is cancelled
            (``asyncio.wait_for``); ``None`` for no limit.
        request: Makes the coroutine to run.
    """
    coro = request()
    if timeout is not None:
        coro = asyncio.wait_for(coro, timeout)
    task = asyncio.ensure_future(coro)
    requests.add(task)
    task.add_done_callback(requests.discard)
    task.add_done_callback(functools.partial(_hand_over, future))


def _hand_over(future: concurrent.futures.Future[Any], task: asyncio.Task[Any]) -> None:
    """Done callback of *task*: end *future*, its handle for the other threads, as it ended."""
    if task.cancelled():
        future.cancel()
    if not future.set_running_or_notify_cancel():
        return  # cancelled, and that call has told those waiting on the future
    error = task.exception()
    if error is None:
        future.set_result(task.result())
    else:
        future.set_exception(error)


def _start(request: Coroutine[Any, Any, Any]) -> asyncio.Task[Any]:
    """Start *request* on the running loop; it runs up to its first wait before this returns."""
    return asyncio.Task(request, loop=asyncio.get_running_loop(), eager_start=True)


async def _within[T](call: Awaitable[T], seconds: float | None) -> T:
    """Return what *call* returns, unless it takes more than *seconds* (``None``: however long).

    It is then cancelled and waited for no longer, where
    ``asyncio.wait_for`` waits for the call it cancelled to end: a
    Playwright call that is cancelled ends when the driver has answered
    that it is aborted, and a driver that answers no more (it is
    stopped, or hangs) would keep the caller, and the lock it holds,
    for as long as it kept the call.  A caller that is cancelled itself
    does not wait for the call either, whatever *seconds* are.

    Raises:
        TimeoutError: *call* had not ended after *seconds*.
    """
    task = asyncio.ensure_future(call)
    try:
        done, _ = await asyncio.wait({task}, timeout=seconds)
        if not done:
            raise TimeoutError
        return task.result()
    finally:
        if not task.done():
            task.cancel()
            task.add_done_callback(_log_future_error)


async def _attach_cdp(page: Page) -> tuple[CDPSession, dict[str, Any]]:
    """Open a CDP session on *page*, with page events on, and ask for its target's info."""
    cdp = await page.context.new_cdp_session(page)
    # For ``Page.frameNavigated`` (_on_new_document).
    await cdp.send("Page.enable")
    return cdp, await cdp.send("Target.getTargetInfo")


async def _browser_pid(context: BrowserContext) -> int | None:
    """Ask the browser of *context* for the pid of its main process; ``None`` if it names none.

    Round trips through the driver to the browser process and to no
    page: a caller that bounds the wait learns of a browser, or of a
    driver, that answers no more, whatever a page of its does.
    """
    browser = context.browser
    if browser is None:
        return None
    session = await browser.new_browser_cdp_session()
    info = await session.send("SystemInfo.getProcessInfo")
    await session.detach()
    for process in info.get("processInfo", []):
        if process.get("type") == "browser":
            return int(process["id"])
    return None


async def _end_browser(
    context: BrowserContext | None,
    relay: CdpRelay | None,
    playwright: Playwright | None,
    process: tuple[int, str | None] | None,
    answers: bool,
) -> None:
    """Close *context*'s browser, then *relay*, then stop the driver (see ``_teardown_locked``).

    A browser that *answers* no more is not asked to close, nor its
    driver given the time to stop.
    """
    if context is not None and answers:
        try:
            await _within(context.close(), _TEARDOWN_TIMEOUT)
        except TimeoutError:
            logger.warning("browser tab: the browser did not exit; stopping the driver")
        except Exception as exc:  # noqa: BLE001 — browser may already be gone
            logger.debug("browser tab: context close: %s", exc)
    if relay is not None:
        # After the browser, whose exit has ended the agents'
        # connections: nothing is left to wait for.
        await relay.close()
    if playwright is not None:
        await _stop_driver(playwright, process, _TEARDOWN_TIMEOUT if answers else 0.0)


async def _stop_starting(
    manager: PlaywrightContextManager, starting: asyncio.Future[Playwright]
) -> None:
    """End the driver *manager* is starting: stopped once started, killed if its hello is overdue.

    The hello gets ``_TEARDOWN_TIMEOUT``; a start that failed left no
    driver to end.  A driver that has not said hello by then (stopped,
    or hung) is killed and reaped; it has launched no browser yet.
    """
    done, _ = await asyncio.wait({starting}, timeout=_TEARDOWN_TIMEOUT)
    if done:
        if not starting.cancelled() and starting.exception() is None:
            await _stop_driver(starting.result(), None)
        return
    starting.cancel()
    # Failed by the kill below, with nobody left to ask for its error.
    manager._connection.playwright_future.add_done_callback(_log_future_error)
    driver = getattr(manager._connection._transport, "_proc", None)
    if driver is None or driver.returncode is not None:
        return
    logger.warning("browser tab: the driver did not start; killing it")
    if sys.platform == "win32":  # pragma: no cover — the kill goes through the process handle
        driver.kill()
    else:
        # Through a pidfd, while the driver is still this process's child.
        signal_unreaped_child(driver.pid, signal.SIGKILL)
    with contextlib.suppress(TimeoutError):
        await _within(driver.wait(), _TEARDOWN_TIMEOUT)  # the loop reaps it


async def _stop_driver(
    playwright: Playwright,
    process: tuple[int, str | None] | None,
    grace: float = _TEARDOWN_TIMEOUT,
) -> None:
    """Stop the driver behind *playwright*; kill it, and the browser it leaves, when it is overdue.

    Stopping closes the driver's stdin, on which it closes its browser
    and exits.  One that has not after *grace* seconds is stopped
    itself or hangs, or waits for a browser that answers no more.  Left
    alone, a driver that never exits kept its browser, and the browser
    the profile: every later launch failed.  It is killed, its browser
    exits as the pipe between them closes, and a browser that does not
    (*process*: its pid and identity, when known) is killed as well
    (``end_driver_and_browser``).  The stop then ends, and with it every
    call the driver was left with.  It is one call, waited for twice: a
    stop that is cancelled leaves Playwright unable to be stopped again.
    """
    stop = asyncio.ensure_future(playwright.stop())
    stop.add_done_callback(_log_future_error)
    done, _ = await asyncio.wait({stop}, timeout=grace)
    if not done:
        logger.warning("browser tab: the driver did not stop; killing it and its browser")
        await asyncio.to_thread(end_driver_and_browser, playwright, process)
        await asyncio.wait({stop}, timeout=_TEARDOWN_TIMEOUT)


def _dispatch(
    act: Callable[..., Any] | None, request: Coroutine[Any, Any, Any]
) -> asyncio.Task[Any] | None:
    """Send *request* under the leave *act* gives: its task, or None once the leave is refused.

    *act* (the agent watchdog's, see :meth:`BrowserTabService.interrupt`)
    runs the start under the lock the end of the hung call takes, and
    the task is eager: *request* runs up to its first wait, which is
    after Playwright wrote it to its driver.  The leave and the send
    are thus one step, which the end of the hung call comes wholly
    before or after: a recovery never reaches the script, or the page,
    of the call that follows.  Without *act*, *request* is just sent.
    """
    task: asyncio.Task[Any] | None = _start(request) if act is None else act(_start, request)
    if task is None:
        request.close()
    return task


def launch_failure_summary(exc: BaseException) -> str:
    """Return the lines of a browser launch failure a person needs to read.

    Playwright's message for a browser that would not start repeats the
    whole command line and the call log.  The headline ("Failed to
    launch the browser process.", without the API name Playwright puts
    in front), the first line of the browser's own stderr (tagged
    ``[pid=N][err]``: a library it cannot load, a corrupt install) and
    the way it ended (``<process did exit: ...>``) say what happened;
    everything else is noise in a notification or a tooltip.

    Args:
        exc: The exception the launch raised.

    Returns:
        One to three lines; ``""`` for an exception without a message.
    """
    lines = [line.strip() for line in str(exc).splitlines() if line.strip()]
    if not lines:
        return ""
    summary = [_PLAYWRIGHT_API_PREFIX_RE.sub("", lines[0])]
    for marker in ("[err]", "<process did exit"):
        for line in lines[1:]:
            if marker in line:
                summary.append(line.split("] ", 1)[-1][:_FAILURE_LINE_LIMIT])
                break
    return "\n".join(summary)


def _is_ip_address(text: str) -> bool:
    """Whether *text* is an IP address (IPv6 in brackets) or ``localhost``.

    An optional ``:port`` and path may follow.
    """
    try:
        parts = urlsplit("//" + text)
        if parts.hostname != "localhost":
            ipaddress.ip_address(parts.hostname or "")
        _ = parts.port  # a port that is not a number raises
    except ValueError:
        return False
    return True


class BrowserTabService:
    """Launch the machine's browser and mirror its pages as KISS tabs.

    One instance lives on the daemon's :class:`AgentServer`.  Nothing
    starts until a tab is first opened (:meth:`open`,
    :meth:`open_for_agent`, :meth:`open_for_user`); :meth:`shutdown`
    stops the browser and the private event loop.
    """

    def __init__(self, printer: JsonPrinter, profile_dir: Path) -> None:
        """Create an idle service.

        Args:
            printer: The daemon printer whose thread-safe ``broadcast``
                delivers events to the connected clients.
            profile_dir: Persistent ``--user-data-dir`` for the browser
                (cookies and logins survive between sessions).
        """
        self._printer = printer
        self._profile_dir = profile_dir
        # Reached from agent task threads (``open_for_agent``,
        # ``tab_for_target``), where the runner's Stop injects
        # ``KeyboardInterrupt``: those entries go through ``locked_call``
        # on a reentrant lock, never a plain ``with``.
        self._lock = threading.RLock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        # The requests in flight on the loop, a set of its own for each
        # loop, touched on the loop's thread alone.  An event loop
        # refers to its tasks weakly: a request that waits on something
        # nothing else refers to would be garbage, collected mid-flight,
        # and its future never end.
        self._requests: set[asyncio.Task[Any]] = set()
        # The cleanups that outlive a cancelled caller (:meth:`_own`),
        # of the same loop, held as strongly.
        self._cleanups: set[asyncio.Task[None]] = set()
        self._playwright: Playwright | None = None
        self._context: BrowserContext | None = None
        self._browser: ResolvedBrowser | None = None
        # The running browser's main process, its pid and identity, for
        # a teardown its driver can no longer do (_stop_driver).
        self._process: tuple[int, str | None] | None = None
        # Whether nobody can look at the running browser's own window
        # (headless, or headed on a virtual display), and the DevTools
        # endpoint of such a browser for agents: its pages may be drawn
        # enlarged (_fit), which the relay keeps from an agent's client.
        self._unattended = False
        self._relay: CdpRelay | None = None
        self._pages: dict[str, _PageRecord] = {}
        self._by_page: dict[int, _PageRecord] = {}
        self._next_id = 1
        self._closed = False
        # Serialises every browser lifecycle step on the private loop:
        # launching, creating a page, closing a page and tearing the
        # browser down.  Two opens racing must not start two browsers;
        # a launch on a profile whose previous browser is still exiting
        # fails; and whether the last close empties the browser is only
        # known once the page creation racing it has reserved its page.
        self._launch_lock = asyncio.Lock()
        # Pages being created by _open (not popups) - see _on_page.
        self._creating = 0
        # The mirrored tabs by tab id (see ``mirror``), and the keys of
        # those whose Browser tab the user closed: such a key is not
        # shown again before its tool has let go of it (``unmirror``).
        self._mirrors: dict[str, MirroredTab] = {}
        self._closed_mirrors: set[str] = set()

    # ------------------------------------------------------------------
    # Thread-safe public API
    # ------------------------------------------------------------------

    def open(self, url: str, conn_id: str, open_id: str = "") -> None:
        """Open *url* in a new browser page and announce the tab everywhere.

        Returns at once; the first call also launches the browser, which
        can take seconds.  Launch failures reach *conn_id* as a
        ``browserError`` event, as does an open for whose loop no thread
        could be started; one arriving after :meth:`shutdown` is dropped.

        Args:
            url: Address to load (normalised with :func:`normalize_url`).
            conn_id: Connection that asked.
            open_id: The ``openId`` of the command, echoed on its answer
                (see :meth:`_answer`).
        """
        try:
            future = self._run_threadsafe(
                functools.partial(self._open_reporting, normalize_url(url), conn_id, open_id)
            )
        except RuntimeError as exc:
            if not self._closed:
                logger.warning("browser tab: cannot open %s: %s", url, exc)
                self._answer(
                    {"type": "browserError", "tab_id": "", "text": str(exc)}, conn_id, open_id
                )
            return
        future.add_done_callback(_log_future_error)

    def open_for_agent(self) -> AgentTab:
        """Open a blank tab for an agent and switch every surface to it.

        Blocks until the tab is announced (launching the browser first
        when needed).  The agent then attaches its own Playwright client
        to :attr:`AgentTab.cdp_url` and drives the page whose target id
        is :attr:`AgentTab.target_id`, live in front of the user.

        Returns:
            The new tab's ids and the browser's DevTools endpoint.

        Raises:
            RuntimeError: The service is shut down or the browser cannot
                be launched.
        """
        claim = _OpenClaim()
        try:
            future = self._run_threadsafe(
                functools.partial(self._open_for_agent, claim), _OPEN_TIMEOUT
            )
            return _result_in_slices(future, _OPEN_TIMEOUT + _CALL_TIMEOUT)
        except BaseException as exc:
            # Also the task runner's Stop: nobody is left to use the tab.
            self._submit(self._abandon, claim)
            if isinstance(exc, Exception):
                raise RuntimeError(f"Cannot open a Browser tab: {exc}") from exc
            raise

    def open_for_user(self, url: str) -> bool:
        """Open *url* in a new tab that every surface switches to, for the user to see.

        The hand-off behind :func:`kiss.core.browser_handoff.open_for_user`:
        a sign-in page, consent screen or developer portal.  The user
        sees it at once, and the agent that asks for the same URL takes
        the tab over and works the page there (:meth:`take_for_agent`);
        an agent without browser tools leaves the page to the user.
        Blocks until the page has started loading (launching the browser
        first when needed), so the caller knows the user is looking at
        it.

        Args:
            url: The page to load, as given (no address-bar normalisation).

        Returns:
            ``True`` once the tab is announced and the navigation
            committed; ``False`` when the service is shut down, the
            browser cannot be launched or *url* cannot be loaded (the
            blank tab is closed again).
        """
        claim = _OpenClaim()
        try:
            future = self._run_threadsafe(
                functools.partial(self._open_for_user, url, claim), _OPEN_TIMEOUT
            )
            _result_in_slices(future, _OPEN_TIMEOUT + _CALL_TIMEOUT)
        except BaseException as exc:
            # Also the task runner's Stop: nobody is left to use the tab.
            self._submit(self._abandon, claim)
            if not isinstance(exc, Exception):
                raise
            # The caller falls back to another browser.
            logger.warning("browser tab: cannot open %s for the user: %s", url, exc)
            return False
        return True

    def take_for_agent(self, url: str) -> AgentTab | None:
        """Hand the tab :meth:`open_for_user` opened on *url* to an agent, once.

        The agent that asks for the page the user was handed drives that
        very tab, in front of the user, instead of a copy of the page in
        a browser of its own.  Nothing is announced: every surface shows
        the tab already.  A tab taken as a Stop lands is closed (nobody
        is left to use it).  Called on the agent's thread; no browser is
        launched for the question.

        Args:
            url: Exactly the URL :meth:`open_for_user` was given.

        Returns:
            The tab's ids and the DevTools endpoint to attach to, as
            :meth:`open_for_agent` returns them; ``None`` when no tab
            opened for the user on *url* waits (none was opened, it is
            closed or closing, or it was taken before).  Of several
            that wait, the newest: the one every surface switched to
            last.  A tab a surface opened itself is never handed out.
        """
        taken: list[str] = []
        try:
            return locked_call(self._lock, self._take_locked, url, taken)
        except BaseException:
            # Also the task runner's Stop: nobody is left to use the tab.
            for tab_id in taken:
                self.close(tab_id)
            raise

    def _take_locked(self, url: str, taken: list[str]) -> AgentTab | None:
        """:meth:`take_for_agent` under the lock; *taken* gets the tab's id before it is taken."""
        rec = self._waiting_locked(url)
        if rec is None:
            return None
        taken.append(rec.tab_id)
        rec.handoff_url = None
        return AgentTab(rec.tab_id, rec.target_id, self._agent_endpoint())

    def waits_for_user(self, url: str) -> bool:
        """Whether a tab :meth:`open_for_user` opened on *url* still waits for the user.

        The reopen guard of :func:`kiss.core.browser_handoff.open_for_user`
        asks before it answers a hand-off that is started again with the
        tab of the first one: a tab that was closed, or that an agent
        took over, no longer counts, and the page is opened again.

        Args:
            url: Exactly the URL :meth:`open_for_user` was given.

        Returns:
            ``True`` while such a tab is open and no agent has taken it.
        """
        return locked_call(self._lock, self._waiting_locked, url) is not None

    def _waiting_locked(self, url: str) -> _PageRecord | None:
        """The newest open tab that waits for the user on *url*; the caller holds the lock."""
        for rec in reversed(self._pages.values()):
            if rec.handoff_url == url and not (rec.closing or rec.page.is_closed()):
                return rec
        return None

    def _agent_endpoint(self) -> str:
        """The DevTools endpoint an agent attaches to: the relay's where one runs."""
        return self._relay.url if self._relay is not None else self._cdp_url()

    def tab_for_target(self, target_id: str) -> str | None:
        """The tab id of the attached page whose Chromium target id is *target_id*, if any."""
        return locked_call(self._lock, self._tab_for_target_locked, target_id)

    def _tab_for_target_locked(self, target_id: str) -> str | None:
        for rec in self._pages.values():
            if rec.target_id == target_id and rec.cdp is not None:
                return rec.tab_id
        return None

    def interrupt(self, tab_id: str, act: Callable[..., Any] | None = None) -> None:
        """Unwedge a page whose script hangs: stop the script, or close the tab.

        An agent's raw input call (a key press, a wheel event) blocks
        forever while a page handler spins in ``while(true)``.  Killing
        the browser is not an option here (it is the user's), so the
        running script is terminated, and the page closed when it still
        does not answer.  Fire and forget.

        Args:
            tab_id: The tab whose page hangs.
            act: The agent watchdog's leave to act (``act(send,
                *args)`` runs *send* unless the hung call has ended).
                The recovery sends its terminate, and its close, through
                it once it runs on the service's loop, and does nothing
                when refused: the script running by then, and its
                page, belong to the next call (:func:`_dispatch`).
                A page still wedged once the terminate has freed the
                hung call is thus the caller's to have closed
                (:meth:`close`), before its next call.
        """
        self._submit(self._interrupt, tab_id, act)

    def close(self, tab_id: str) -> None:
        """Close the browser page behind *tab_id* (every surface drops the tab)."""
        self._submit(self._close, tab_id)

    def navigate(self, tab_id: str, action: str, url: str) -> None:
        """Drive the address bar: ``go`` (to *url*), ``back``, ``forward`` or ``reload``."""
        self._submit(self._navigate, tab_id, action, url)

    def input(self, tab_id: str, event: dict[str, Any]) -> None:
        """Replay a client mouse/key/text event on the page (fire and forget).

        A ``touch`` event replays nothing: it asks what a drag from a
        finger's point would scroll, and the tab's viewers get the
        answer as a ``browserTouch`` event.
        """
        self._submit(self._input, tab_id, event)

    def viewport(
        self,
        tab_id: str,
        conn_id: str,
        width: int,
        height: int,
        visible: bool,
        scale: float = 1.0,
    ) -> None:
        """Record that *conn_id* shows (or hid) the tab at *width* x *height* CSS px.

        Frames are streamed only while at least one connection shows
        the tab; the page viewport follows the most recent visible size,
        and the frames the scale reported with it.

        Args:
            tab_id: The tab shown or hidden.
            conn_id: The connection that shows it.
            width: Width of the viewer's picture of the page, in CSS pixels.
            height: Its height.
            visible: False once the connection no longer shows the tab.
            scale: Device pixels per CSS pixel of the viewer's screen, a
                finite number of at least 1 (1 for a viewer that does
                not report it).  Frames have that many pixels per CSS
                pixel, up to ``_MAX_SCALE`` and ``_MAX_FRAME_PIXELS``.
        """
        self._submit(self._viewport, tab_id, conn_id, width, height, visible, scale)

    def frame_acked(self, tab_id: str, conn_id: str) -> None:
        """Record that *conn_id* received a frame of the tab (its ``browserFrameAck``).

        The frame held back for the connection while it was behind, if
        any, is sent now (see :mod:`kiss.server.frame_flow`).
        """
        self._submit(self._frame_acked, tab_id, conn_id)

    def viewer_gone(self, conn_id: str) -> None:
        """Forget every tab *conn_id* was watching (the client disconnected)."""
        self._submit(self._viewer_gone, conn_id)

    def mirror(
        self, key: str, session: tab_mirror.MirrorSession, url: str = "", title: str = ""
    ) -> None:
        """Show a tab of a browser the daemon did not launch as a Browser tab on every surface.

        What :class:`~kiss.agents.sorcar.tab_mirror.TabMirrors` asks of
        the daemon.  Returns at once; the tab is announced like the one
        :meth:`open_for_agent` opens, and *session* is attached only
        while a surface shows it.  A call arriving after
        :meth:`shutdown` is dropped.

        Args:
            key: What names the mirrored tab among all mirrors.  A key
                that is mirrored keeps its Browser tab, which takes
                *url* and *title* while nobody watches it; one whose
                Browser tab the user closed is not shown again before
                :meth:`unmirror`.
            session: The DevTools protocol of the tab.
            url: The page the tab shows, for the Browser tab's address.
            title: The page's title.
        """
        try:
            future = self._run_threadsafe(functools.partial(self._mirror, key, session, url, title))
        except RuntimeError as exc:
            logger.info("browser tab: %s is not mirrored: %s", key, exc)
            return
        # Not cut by a Stop: it takes the lock the loop ends the future under.
        call_without_injection(future.add_done_callback, _log_future_error)

    def unmirror(self, key: str) -> None:
        """Close the Browser tab that mirrors *key*; the mirrored tab itself stays open.

        Args:
            key: The key given to :meth:`mirror`; one that is not
                mirrored is ignored.
        """
        self._submit(self._unmirror, key)

    def open_events(self) -> list[dict[str, Any]]:
        """Return one unfocused ``openBrowserTab`` event per live, attached tab and per mirror."""
        with self._lock:
            tabs: list[_PageRecord | MirroredTab] = [
                rec for rec in self._pages.values() if rec.cdp is not None
            ]
            tabs.extend(self._mirrors.values())
            return [self._open_event(tab, focus=False) for tab in tabs]

    def snapshot_event(self) -> dict[str, Any]:
        """The ``browserTabs`` event a connecting client reconciles its tabs against."""
        return {"type": "browserTabs", "tabs": self.open_events()}

    def send_snapshot(self, conn_id: str) -> None:
        """Send *conn_id* the ``browserTabs`` snapshot it reconciles its tabs against.

        Captured and sent in one step of the private loop, the thread
        every page's open and close is announced from in one step too:
        the snapshot either lists a page and precedes its
        ``closeBrowserTab``, or omits it and follows.  A snapshot
        captured off the loop and sent later could follow a close it
        predates, and the client, taking it as authoritative, would
        reopen the closed page on that surface alone.  Without a loop
        (no browser launched yet, or the service shut down) nothing is
        in flight and the empty snapshot goes at once; decided under
        the lock the first open starts the loop under and the shutdown
        stops it under, so the send lands on a running loop or goes
        directly, never on neither.

        Args:
            conn_id: The connection that asked (a ``ready``, a
                ``browserList``); ``""`` reaches every client.
        """
        with self._lock:
            if self._loop is None:
                self._emit(self.snapshot_event(), conn_id)
            else:
                self._submit(self._send_snapshot, conn_id)

    async def _send_snapshot(self, conn_id: str) -> None:
        self._emit(self.snapshot_event(), conn_id)

    def shutdown(self) -> None:
        """Close the browser, end every mirror, stop the private loop and join its thread."""
        with self._lock:
            self._closed = True
            loop, thread = self._loop, self._thread
            self._loop, self._thread = None, None
        if loop is None or thread is None:
            return
        try:
            future = asyncio.run_coroutine_threadsafe(self._stop(), loop)
            future.result(_CALL_TIMEOUT)
        except Exception as exc:  # noqa: BLE001 — shutdown must not raise
            logger.debug("browser tab: shutdown error: %s", exc)
        # Teardown can leave independent navigation/input callbacks
        # suspended. Settle their submitted futures and finalizers before
        # closing the loop, including a teardown that missed its deadline.
        drain = asyncio.run_coroutine_threadsafe(self._cancel_pending(), loop)
        try:
            drain.result(_CLOSE_TIMEOUT + 1)
        except Exception as exc:  # noqa: BLE001 — a wedged loop must not block shutdown
            drain.cancel()
            logger.debug("browser tab: draining shutdown tasks: %s", exc)
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=10)
        if thread.is_alive():
            # A callback is wedged on the loop: closing a running loop
            # raises, and the rest of the daemon's shutdown must go on.
            logger.warning("browser tab: the loop thread did not stop; leaving it behind")
            return
        loop.close()  # a no-op unless the thread died without closing it

    async def _stop(self) -> None:
        """End every mirror, then close the browser (what :meth:`shutdown` runs on the loop).

        The sessions get ``_CLOSE_TIMEOUT`` to be detached; one that
        takes longer is left to its thread.  The teardown waits as long
        for ``_launch_lock``, then has the requests in flight cancelled:
        an open waiting for a page holds the lock for up to
        ``_OPEN_TIMEOUT``, longer than the shutdown waits, and the
        teardown queued behind it was cancelled with it, leaving the
        browser and its driver running.  A cancelled request's cleanup
        (:meth:`_own`: a browser it had begun to end, a driver it was
        starting) is waited for last.
        """
        with self._lock:
            mirrors = list(self._mirrors.values())
        if mirrors:
            await asyncio.wait([self._end_mirror(tab) for tab in mirrors], timeout=_CLOSE_TIMEOUT)
        try:
            async with asyncio.timeout(_CLOSE_TIMEOUT):
                await self._launch_lock.acquire()
        except TimeoutError:
            for task in self._requests:
                task.cancel()
            await self._launch_lock.acquire()
        try:
            await self._teardown_locked(announce=True)
        finally:
            self._launch_lock.release()
        if self._cleanups:
            await asyncio.wait(set(self._cleanups))

    async def _cancel_pending(self) -> None:
        """Cancel outstanding service operations while the private loop still runs."""
        current = asyncio.current_task()
        pending = {task for task in asyncio.all_tasks() if task is not current}
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.wait(pending, timeout=_CLOSE_TIMEOUT)

    # ------------------------------------------------------------------
    # Loop plumbing
    # ------------------------------------------------------------------

    def _run_threadsafe(
        self,
        request: Callable[[], Coroutine[Any, Any, _T]],
        timeout: float | None = None,
        start: bool = True,
    ) -> concurrent.futures.Future[_T]:
        """Run ``request()`` on the private loop (started on first use) and return its future.

        The shutdown check and the hand-over are one critical section
        under ``_lock``, the lock :meth:`shutdown` flips ``_closed``
        under before it stops the loop: a request accepted here is
        queued ahead of the teardown and runs (finding the service
        closed under ``_launch_lock`` at worst); one that arrives later
        is refused at once instead of landing on a stopped loop, where
        nothing would ever resolve its future and the caller would
        wait out its whole timeout.

        The caller may be a task thread, which the task runner's Stop
        interrupts at any step.  The request's coroutine is therefore
        made on the loop's thread (:func:`_run_request`), never here:
        one made here and not yet the loop's would be nobody's to
        await or close.  A Stop leaves the request not queued, or
        running with nobody waiting for it, as a Stop that lands after
        this has returned does.

        Args:
            request: Makes the coroutine to run.
            timeout: Seconds after which the loop cancels the request
                (``asyncio.wait_for``); ``None`` for no limit.
            start: Whether to start the loop when it does not run yet.

        Raises:
            RuntimeError: The service is shut down, the loop does not
                run and is not to be started, or no thread could be
                started for it.
        """
        future: concurrent.futures.Future[_T] = concurrent.futures.Future()
        locked_call(self._lock, self._run_threadsafe_locked, start, future, timeout, request)
        return future

    def _run_threadsafe_locked(
        self,
        start: bool,
        future: concurrent.futures.Future[Any],
        timeout: float | None,
        request: Callable[[], Coroutine[Any, Any, Any]],
    ) -> None:
        loop = self._ensure_loop_locked(start)
        loop.call_soon_threadsafe(_run_request, self._requests, future, timeout, request)

    def _ensure_loop_locked(self, start: bool = True) -> asyncio.AbstractEventLoop:
        """Return the private event loop, started on first use if *start*; ``_lock`` held.

        The loop and its thread are recorded once the thread runs.  A
        start that fails (no thread to be had, or a task runner's Stop,
        which can land at any step from the loop's creation to the
        record) leaves them unrecorded, where no :meth:`shutdown` would
        find them: the loop is closed here when the thread has not
        taken it, and will not (:func:`_run_loop`), else asked to stop,
        and the thread ends and closes it.  The next open starts anew.
        """
        if self._closed:
            raise RuntimeError("The browser service is shut down.")
        if self._loop is None:
            if not start:
                raise RuntimeError("The browser service has not started.")
            loop: asyncio.AbstractEventLoop | None = None
            offered: list[asyncio.AbstractEventLoop] = []
            try:
                # The Stop waits for the loop to be made and for the
                # thread to be started: raised inside, it left a loop
                # half made that nothing names, or the thread blocked
                # coming up (the lock of its start held, gh-74174).
                call_without_injection(_offer_new_loop, offered)
                loop = offered[0]
                self._requests, self._cleanups = set(), set()
                thread = threading.Thread(
                    target=_run_loop,
                    args=(offered, self._requests),
                    name="kiss-browser-tab",
                    daemon=True,
                )
                call_without_injection(thread.start)
                self._loop, self._thread = loop, thread
            except BaseException:
                try:
                    offered.pop().close()  # no thread will ever run it
                except IndexError:
                    if loop is not None:
                        loop.call_soon_threadsafe(loop.stop)  # the thread has it
                raise
        return self._loop

    def _submit[**P](
        self, request: Callable[P, Coroutine[Any, Any, Any]], *args: P.args, **kwargs: P.kwargs
    ) -> None:
        """Run ``request(*args, **kwargs)`` on the private loop without waiting; log failures.

        For what acts on the tabs the browser has: before an open has
        started the loop there is none, and the request is dropped.
        """
        try:
            future = self._run_threadsafe(functools.partial(request, *args, **kwargs), start=False)
        except RuntimeError:
            return
        # Not cut by a Stop: it takes the lock the loop ends the future under.
        call_without_injection(future.add_done_callback, _log_future_error)

    def _emit(self, event: dict[str, Any], conn_id: str = "") -> None:
        """Broadcast *event* to one connection (*conn_id*) or to every client."""
        if conn_id:
            event["connId"] = conn_id
        else:
            event["tabId"] = ""
        self._printer.broadcast(event)

    # ------------------------------------------------------------------
    # Browser lifecycle (private loop)
    # ------------------------------------------------------------------

    async def _launch(self) -> BrowserContext:
        """Launch the resolved browser with the persistent profile, once.

        The caller holds ``_launch_lock``.
        """
        if self._context is None:
            self._context = await self._launch_new()
            if self._unattended:
                # Before any page can be drawn enlarged (_fit): an agent
                # attached past the relay would click beside its mark.
                try:
                    self._relay = CdpRelay(
                        self._cdp_url, self._zoom_of, self._screenshot, asyncio.get_running_loop()
                    )
                except (OSError, RuntimeError):
                    # No port to listen on, or no thread to serve it.  The
                    # browser is not kept: the next open would use it as it
                    # is, with no tab to close it and no relay to draw a
                    # page enlarged.
                    await self._teardown_locked(announce=False)
                    raise
        return self._context

    async def _start_driver(self) -> Playwright:
        """Start a Playwright driver; the one a cancelled start spawned is ended all the same.

        Playwright spawns the driver, then waits for its hello: a cancel
        that lands in that wait left the driver running, nobody's to
        stop.  The start goes on behind the cancel instead, and the
        driver is ended by a cleanup of the service's own
        (:func:`_stop_starting` under :meth:`_own`), which the
        shutdown waits for.
        """
        # Heavy import, deferred until the first browser tab opens.
        from playwright.async_api import async_playwright  # noqa: PLC0415

        manager = async_playwright()
        starting = asyncio.ensure_future(manager.start())
        try:
            return await asyncio.shield(starting)
        except asyncio.CancelledError:
            await self._own(_stop_starting(manager, starting))
            raise

    async def _own(self, cleanup: Coroutine[Any, Any, None]) -> None:
        """Run *cleanup* to its end, however its caller is cancelled; :meth:`_stop` waits for it.

        For the steps that end what nothing else will once they have
        begun (a driver being started, a browser whose handles a
        teardown has taken): a cancelled caller stops waiting, and the
        cleanup goes on.
        """
        task = asyncio.ensure_future(cleanup)
        self._cleanups.add(task)
        task.add_done_callback(self._cleanups.discard)
        task.add_done_callback(_log_future_error)
        await asyncio.shield(task)

    async def _launch_new(self) -> BrowserContext:
        self._browser = resolve_browser()
        self._profile_dir.mkdir(parents=True, exist_ok=True)
        playwright = await self._start_driver()
        self._playwright = playwright
        try:
            # An abandoned open's cancellation ends the wait at once
            # (:func:`_within`), a driver that answers no more included:
            # the wait kept ``_launch_lock`` for as long as that driver
            # kept its call, which no open and no close got past.
            context = await _within(self._launch_masked(playwright), None)
        except (Exception, asyncio.CancelledError):
            # The driver (a node process) must not outlive the failed
            # (or, past ``_OPEN_TIMEOUT``, abandoned) launch: stopping it
            # also closes a browser it already launched, so the next open
            # starts a fresh one on a free profile.  A shutdown that ran
            # meanwhile has already taken and stopped it.  The stop is
            # bounded as in ``_teardown_locked``: a driver that does not
            # exit would otherwise hold ``_launch_lock`` for good.  It is
            # owned (:meth:`_own`) as there too: the handles are no longer
            # the service's, so a shutdown cancelling this open would
            # find nothing of the driver left to stop.
            if self._playwright is playwright:
                self._playwright = None
                process, self._process = self._process, None
                await self._own(_stop_driver(playwright, process))
            raise
        logger.info(
            "browser tab: launched %s (%s) with profile %s",
            self._browser.name, self._browser.executable, self._profile_dir,
        )
        context.on("page", self._on_page)
        context.on("close", self._on_context_close)
        return context

    async def _launch_masked(self, playwright: Playwright) -> BrowserContext:
        """Launch the browser, mask its user agent and record its process: one step for the caller.

        The mask's own awaits are the last points where an abandoned
        open's cancellation can land: the caller stops the driver, and
        with it the launched browser, whichever of them it lands in.
        """
        context = await self._launch_resolved(playwright)
        await self._mask_headless_user_agent(context)
        await self._note_process(context)
        return context

    async def _launch_resolved(self, playwright: Playwright) -> BrowserContext:
        """Launch the resolved browser, else Playwright's bundled Chromium.

        An installed browser can still be unable to start: a Chrome whose
        update replaced the launcher but lost the framework it loads
        aborts on every start until it is reinstalled, for instance.
        The bundled Chromium then shows the page, and the tab's badge
        names the browser that failed and why (``ResolvedBrowser.note``).
        """
        assert self._browser is not None
        try:
            return await self._launch_browser(playwright)
        except Exception as exc:  # noqa: BLE001 — any failure of that binary means "use ours"
            if self._browser.executable is None:
                raise
            reason = launch_failure_summary(exc) or repr(exc)
            logger.warning(
                "browser tab: %s (%s) cannot start, using the bundled Chromium: %s",
                self._browser.name, self._browser.executable, reason,
            )
            note = f"{self._browser.name} could not be started: {reason}"
            self._browser = ResolvedBrowser("Chromium (bundled)", None, False, note)
            return await self._launch_browser(playwright)

    async def _note_process(self, context: BrowserContext) -> None:
        """Record the main process of *context*'s browser, just launched (see ``_process``)."""
        try:
            pid = await _browser_pid(context)
        except Exception as exc:  # noqa: BLE001 — the browser runs; only its pid is not known
            logger.debug("browser tab: the browser's pid could not be read: %s", exc)
            return
        if pid is not None:
            self._process = (pid, await asyncio.to_thread(process_identity, pid))

    async def _launch_browser(self, playwright: Playwright) -> BrowserContext:
        """Launch headed on the desktop (or a shared Xvfb), else headless."""
        display = None
        headless = is_headless_environment()
        if headless:
            # No window server: run a *headed* browser on a shared Xvfb
            # when one can be started.  Chromium brands headless mode
            # "HeadlessChrome" in the User-Agent and the Sec-CH-UA client
            # hints on purpose, and Google's sign-in answers that (and
            # navigator.webdriver) with "Couldn't sign you in", which
            # would break every OAuth hand-off streamed through the tab.
            display = virtual_display()
            headless = display is None
        try:
            return await self._launch_context(playwright, headless, display)
        except Exception:
            if headless:
                raise
        # A desktop session without a reachable window server (a Mac
        # reached over ssh, for instance): fall back to headless.
        try:
            return await self._launch_context(playwright, True, None)
        except Exception:
            # The headed browser can die while it writes a new profile's
            # first ``Local State`` and leave that file empty.  Chromium's
            # headless shell moves an unreadable one aside and exits
            # instead of starting, so its second start finds none.
            return await self._launch_context(playwright, True, None)

    async def _launch_context(
        self, playwright: Playwright, headless: bool, display: str | None
    ) -> BrowserContext:
        assert self._browser is not None
        width, height = _DEFAULT_VIEWPORT
        # Whoever uses the tab watches the stream, never this browser's
        # own window: there is none when it is headless, nobody looks
        # at Xvfb, and on a desktop the window lies behind the user's
        # own (a viewer on another machine has no way to it at all).
        # A dialog Chrome puts up in it, over the page, is in no frame
        # of the stream and is answered by nobody, so Chrome is kept
        # from raising one, wherever it runs: Duo's "Use Touch ID"
        # wedged a sign-in on a Mac that way (29 Nov 2026).
        # Nobody looks at its own window when it is headless or on Xvfb.
        self._unattended = headless or display is not None
        # Chrome's question before it opens a desktop application's link.
        env = external_app_guard(True, machine_home() / SHIM_DIR_NAME)
        if display:
            env["DISPLAY"] = display
        stale = self._published_cdp_url()
        context = await playwright.chromium.launch_persistent_context(
            str(self._profile_dir),
            executable_path=self._browser.executable,
            headless=headless,
            viewport={"width": width, "height": height},
            env={**child_environ(), **env} if env else None,
            args=[
                # Clears navigator.webdriver (dropping --enable-automation
                # is not enough) and WebAuthn with its native
                # security-key dialog.
                disabled_blink_features(unattended=True),
                "--no-first-run",
                "--no-default-browser-check",
                # The debugging port lets an agent attach a second CDP
                # client (open_for_agent); 0 picks a free port, recorded
                # in the profile's DevToolsActivePort file.
                "--remote-debugging-port=0",
            ],
            ignore_default_args=["--enable-automation"],
        )
        await self._cdp_url_published(stale)
        return context

    async def _mask_headless_user_agent(self, context: BrowserContext) -> None:
        """Rewrite a headless browser's ``HeadlessChrome`` UA token to ``Chrome``.

        Many sites answer that token with a bot challenge instead of
        content, which would hit the user in every streamed tab.  Both
        places a site reads it are patched: the ``User-Agent`` header
        and ``navigator.userAgent``.  A headed browser has no such token.
        """
        try:
            probe = context.pages[0] if context.pages else await context.new_page()
            headed = headed_user_agent(await probe.evaluate("navigator.userAgent"))
            if headed is None:
                return
            await context.set_extra_http_headers({"User-Agent": headed})
            await context.add_init_script(
                "Object.defineProperty(navigator, 'userAgent', "
                f"{{get: () => {json.dumps(headed)}}});"
            )
        except Exception:  # pragma: no cover - a fresh page rarely refuses evaluate
            logger.debug("browser tab: could not mask the headless user agent", exc_info=True)

    def _cdp_url(self) -> str:
        """The browser's DevTools websocket endpoint, from the profile's ``DevToolsActivePort``.

        The path carries an id minted at launch, so the URL also tells
        one browser instance from the next on the same port.
        """
        port, path = (self._profile_dir / "DevToolsActivePort").read_text().split()[:2]
        return f"ws://127.0.0.1:{port}{path}"

    def _published_cdp_url(self) -> str | None:
        """The endpoint the profile names, as :meth:`_cdp_url`, or None while it names none."""
        try:
            return self._cdp_url()
        except (OSError, ValueError):
            return None

    async def _cdp_url_published(self, stale: str | None) -> None:
        """Wait until the browser just launched has written its endpoint to the profile.

        Chrome writes ``DevToolsActivePort`` on a thread of its own once
        its DevTools server listens, and the launch does not wait for
        the file.  On a busy Windows machine the file came up to 160 ms
        after the first read of it (2 of 120 launches, 30 at a time):
        the agent that asked for a tab was told "No such file or
        directory", and on a profile used before it was sent to the
        endpoint of a browser that is gone.  *stale* is that endpoint,
        what the profile named before the launch.  A browser that
        publishes none in ``_PORT_FILE_TIMEOUT`` still shows its tabs:
        only an agent cannot attach to it.
        """
        try:
            async with asyncio.timeout(_PORT_FILE_TIMEOUT):
                while self._published_cdp_url() in (None, stale):
                    await asyncio.sleep(_PORT_FILE_POLL)
        except TimeoutError:
            logger.warning(
                "browser tab: the browser published no DevTools endpoint in %ss: "
                "no agent can attach to it",
                _PORT_FILE_TIMEOUT,
            )

    def _zoom_of(self, target_id: str) -> float | None:
        """How many times its CSS size the tab's page with the target id *target_id* is drawn.

        None for a target that is no page of a tab.  Called by the relay
        on its own thread.
        """
        with self._lock:
            tab_id = self._tab_for_target_locked(target_id)
            return None if tab_id is None else self._pages[tab_id].zoom

    async def _screenshot(self, target_id: str, params: dict[str, Any]) -> dict[str, Any]:
        """Take the screenshot an agent asked of the tab's page with the target id *target_id*.

        Args:
            target_id: The page's Chromium target id.
            params: The agent's ``Page.captureScreenshot`` parameters.

        Returns:
            The command's result.

        Raises:
            RuntimeError: No tab has that page any more.
        """
        with self._lock:
            tab_id = self._tab_for_target_locked(target_id)
            rec = self._pages[tab_id] if tab_id is not None else None
        if rec is None:
            raise RuntimeError("No tab has this page")
        # The agent that asked waits for the page's turn itself: the
        # screenshots of one that has gone leave the queue here, and no
        # new size of a viewer waits for them.
        await rec.drawing.acquire()
        # Begun, it is taken to its end even when the agent that asked
        # has gone: the browser does so too, see _take_screenshot.  A
        # page that gives no answer keeps it, and its viewers' pointer
        # events and new sizes behind it, for as long as it would keep
        # them itself, which answers neither; a tab that closes ends it,
        # with nobody left to tell.
        capture = asyncio.ensure_future(self._take_screenshot(rec, params))
        capture.add_done_callback(_log_future_error)
        return await asyncio.shield(capture)

    async def _take_screenshot(self, rec: _PageRecord, params: dict[str, Any]) -> dict[str, Any]:
        """Take the screenshot of *rec*'s page for *params*, at the size they give in CSS pixels.

        Through the session that sets the page's zoom, and in turn with
        its changes (:meth:`_fit`) and with other screenshots: Chrome
        ends a screenshot by putting back the device metrics the page
        had for the session when it began, which would undo a change
        made meanwhile, and which for another session's screenshot are
        none, the page at its plain size.  The caller has taken that
        turn (``rec.drawing``); it is given back here.

        A ``clip`` has a scale of its own, here divided by the zoom.  A
        screenshot without one is the page's picture as drawn, the zoom
        times its CSS size, like that of a page on a HiDPI screen.
        """
        async with contextlib.AsyncExitStack() as turn:
            turn.callback(rec.drawing.release)
            assert rec.cdp is not None
            if rec.zoom != 1:
                # Chrome draws an enlarged page at another scale for the
                # time of a screenshot.
                await turn.enter_async_context(self._remapped(rec))
            if "clip" in params:
                params["clip"]["scale"] = params["clip"].get("scale", 1) / rec.zoom
            result: dict[str, Any] = await rec.cdp.send("Page.captureScreenshot", params)
            if rec.zoom != 1:
                # Chrome answers as it tells the page to go back to its
                # zoom, and the page takes a pointer event before that
                # message.  Its own answer comes after it.  A page that
                # gives none, for a second (its script hangs) or because
                # it is gone, has its screenshot all the same.
                with contextlib.suppress(Exception):
                    async with asyncio.timeout(_ANSWER_TIMEOUT):
                        await rec.cdp.send("Page.getLayoutMetrics")
            return result

    async def _open_reporting(self, url: str, conn_id: str, open_id: str = "") -> None:
        try:
            await asyncio.wait_for(self._open(url, conn_id, open_id), _OPEN_TIMEOUT)
        except Exception as exc:  # noqa: BLE001 — any launch failure is reported to the user
            logger.warning("browser tab: cannot open %s: %s", url, exc)
            self._answer(
                {"type": "browserError", "tab_id": "", "text": launch_failure_summary(exc)},
                conn_id, open_id,
            )

    def _answer(self, event: dict[str, Any], conn_id: str, open_id: str) -> None:
        """Send *event* to *conn_id* as the answer to its ``browserOpen``, echoing *open_id*.

        A daemon showing this machine's pages forwards its clients'
        opens over one connection and tells their answers apart by the
        id it stamped each with (:mod:`kiss.server.remote_views`).
        """
        if open_id:
            event["openId"] = open_id
        self._emit(event, conn_id)

    async def _open(self, url: str, conn_id: str, open_id: str = "") -> str:
        rec = await self._new_tab()
        # Everyone gets the tab; only the surface that asked switches to it.
        if conn_id:
            self._answer(self._open_event(rec, focus=True), conn_id, open_id)
        try:
            await rec.page.goto(url, wait_until="commit")
        except Exception as exc:  # noqa: BLE001 — a bad URL must not kill the tab
            # A tab closed while still loading is no error.
            if not (rec.closing or rec.page.is_closed()):
                self._emit({"type": "browserError", "tab_id": rec.tab_id, "text": str(exc)})
        return rec.tab_id

    async def _open_for_agent(self, claim: _OpenClaim) -> AgentTab:
        rec = await self._claimed_tab(claim)
        return AgentTab(rec.tab_id, rec.target_id, self._agent_endpoint())

    async def _open_for_user(self, url: str, claim: _OpenClaim) -> None:
        rec = await self._claimed_tab(claim)
        try:
            await rec.page.goto(url, wait_until="commit")
        except Exception:
            # A page that cannot load is no hand-off: drop the blank tab
            # so the caller can fall back to another browser.
            await self._close_page(rec)
            raise
        # From here the agent that asks for this URL takes the tab over.
        rec.handoff_url = url

    async def _claimed_tab(self, claim: _OpenClaim) -> _PageRecord:
        """Open a tab for the agent thread behind *claim* and switch every surface to it.

        The agent wants the user's attention, or the user has to act on
        the page.  A thread that stopped waiting meanwhile gets no tab:
        it is closed again before it is ever focused.

        Raises:
            RuntimeError: The thread stopped waiting (see :class:`_OpenClaim`).
        """
        rec = await self._new_tab()
        if claim.abandoned:
            await self._close_page(rec)
            raise RuntimeError("Nobody is waiting for the tab any more.")
        claim.tab_id = rec.tab_id
        self._emit(self._open_event(rec, focus=True))
        return rec

    async def _abandon(self, claim: _OpenClaim) -> None:
        """Give up the open behind *claim*: close its tab now, or let the open close it."""
        claim.abandoned = True
        if claim.tab_id:
            await self._close(claim.tab_id)

    async def _new_tab(self) -> _PageRecord:
        """Launch the browser if needed, create a page and announce it unfocused.

        Under ``_launch_lock``: a close of the last tab that is still in
        flight finishes first (its teardown included, so the launch below
        finds a free profile), and the page is created before any later
        close or teardown runs.
        """
        async with self._launch_lock:
            if self._closed:
                # Queued just ahead of the shutdown's teardown: launching
                # now would hold the lock the teardown waits for.
                raise RuntimeError("The browser service is shut down.")
            context = await self._launch()
            creation = asyncio.ensure_future(self._create_page(context))
            creation.add_done_callback(_log_future_error)
            try:
                done, _ = await asyncio.wait({creation}, timeout=_TEARDOWN_TIMEOUT)
                if not done and await self._withdraw_if_silent():
                    # Not for the open's whole ``_OPEN_TIMEOUT`` with the
                    # lock held, which is longer than a shutdown waits.
                    raise RuntimeError("The browser stopped answering and was closed.")
                page = await asyncio.shield(creation)
            except asyncio.CancelledError:
                # The open timed out (``_OPEN_TIMEOUT``) while the browser
                # was creating the page.  The creation goes on, and the
                # context's ``page`` event may announce the page: nobody
                # wants it, so it is closed once the creation returns it.
                self._schedule(self._close_created(creation))
                raise
        rec = None
        try:
            rec = await self._register(page, popup=False)
        finally:
            if rec is None:
                # The open timed out (``_OPEN_TIMEOUT``) while the page
                # was being attached, or the attach failed (the browser
                # closed the page, refused a CDP session or stopped
                # answering, ``_ATTACH_TIMEOUT``): nobody wants the page,
                # and a claim cannot close it (its tab id is unknown
                # until here), so it goes once its attachment has settled.
                self._schedule(self._close_unwanted(page))
        if rec is None:
            raise RuntimeError("The browser closed the new page before it could be attached.")
        return rec

    async def _create_page(self, context: BrowserContext) -> Page:
        """``context.new_page()``, counted in ``_creating`` until it returns (see _on_page).

        A browser that could not create the page is not kept without a
        tab (:meth:`_close_tabless`): the page closed while it was
        created, and the browser was launched for it.
        """
        self._creating += 1
        try:
            return await context.new_page()
        except Exception:
            self._schedule(self._close_tabless(context))
            raise
        finally:
            self._creating -= 1

    async def _close_created(self, creation: asyncio.Task[Page]) -> None:
        """Close the page of *creation*, whose open was cancelled before it returned."""
        try:
            page = await creation
        except Exception as exc:  # noqa: BLE001 — no page was created
            logger.debug("browser tab: abandoned page creation failed: %s", exc)
            return
        await self._close_unwanted(page)

    async def _close_unwanted(self, page: Page) -> None:
        """Close *page*, whose open gave it up while it was being created or attached.

        The open was cancelled, or its registration came back without a
        record.  The page event's own registration may still be
        attaching it: once that has settled (within ``_ATTACH_TIMEOUT``,
        whatever the browser does), a page it announced closes like any
        tab (its listener tells every surface); one never announced has
        no listener and is closed directly, and its browser with it
        when that leaves it no tab.
        """
        with self._lock:
            rec = self._by_page.get(id(page))
        if rec is not None:
            await rec.attached.wait()
            if rec.cdp is not None:
                await self._close_page(rec)
                return
        try:
            await _within(page.close(), _CLOSE_TIMEOUT)
        except Exception as exc:  # noqa: BLE001 — the page may be gone already
            logger.debug("browser tab: unwanted page not closed: %s", exc)
        await self._close_tabless(page.context)

    async def _close_tabless(self, context: BrowserContext) -> None:
        """Close the browser of *context* if it is left without a tab.

        No listener closes the browser with a page that was never
        announced, as one does with the last tab (_on_page_closed): the
        page of a first open that failed or could not be created, or a
        popup the last tab left behind, would leave a browser no surface
        shows and nothing closes.  Decided once the pages being attached
        have settled (one that fails to is forgotten), and under the
        lock, as there: an open made meanwhile has reserved its page.
        """
        with self._lock:
            records = list(self._pages.values())
        for rec in records:
            await rec.attached.wait()
        async with self._launch_lock:
            if not self._pages and context is self._context:
                await self._teardown_locked(announce=False)

    async def _register(self, page: Page, popup: bool) -> _PageRecord | None:
        """Give *page* a tab id, wire its events and announce it (idempotent).

        Both ``context.new_page()`` in :meth:`_open` and the context's
        ``page`` event call this for the same page, so the record is
        reserved under the lock before the first ``await``.  A page that
        closes (or refuses a CDP session, or whose browser does not
        answer within ``_ATTACH_TIMEOUT``) while being attached is
        forgotten again and never announced; the caller gets ``None``.
        The bound is what lets every waiter on ``attached`` settle: the
        second registration below, and :meth:`_close_unwanted`.

        *popup* is what the caller takes the page for; a page another
        page opened is one whatever the caller says (:meth:`_on_page`
        cannot tell while an open creates its own page).

        Neither is a tab a teardown withdrew during an ``await`` here (a
        shutdown tells every surface the tab is closed and only then has
        the browser exit, so the page is still open): announced, or
        handed to the open that goes on to answer its surface, the tab
        would stay there with nothing left to close it.
        """
        rec, is_new = self._reserve(page)
        if not is_new:
            await rec.attached.wait()
            return rec if rec.cdp is not None and self._record(rec.tab_id) is rec else None
        try:
            # Bounded by ``_within``, not ``asyncio.timeout``: a cancelled
            # Playwright call waits for the driver to say it is aborted,
            # which a driver that answers no more never says.
            deadline = asyncio.get_running_loop().time() + _ATTACH_TIMEOUT
            popup = popup or await _within(page.opener(), _ATTACH_TIMEOUT) is not None
            cdp, info = await _within(
                _attach_cdp(page), deadline - asyncio.get_running_loop().time()
            )
            rec.target_id = info["targetInfo"]["targetId"]
            # Checked AFTER the last await: the transport dispatches every
            # message it has buffered without yielding, so the page's
            # ``close`` can be delivered (with no listener yet) between
            # the ``getTargetInfo`` reply and this coroutine resuming.
            # A record completed for such a page would be a tab nobody
            # can close.  Nothing yields between here and ``page.on``
            # below, so a close that arrives later reaches the listener.
            if page.is_closed():
                raise RuntimeError("page closed while attaching")
            if self._record(rec.tab_id) is not rec:
                raise RuntimeError("tab withdrawn while attaching")
        except BaseException as exc:  # noqa: BLE001 — a vanished popup is not an error
            # ``BaseException``: the ``asyncio.wait_for`` around
            # :meth:`_open` cancels this coroutine on timeout, and a
            # cancelled attach must forget the page too, or a second
            # ``_register`` for it would wait on ``attached`` forever.
            logger.debug("browser tab: %s not attached: %s", rec.tab_id, exc)
            with self._lock:
                self._pages.pop(rec.tab_id, None)
                self._by_page.pop(id(page), None)
            rec.attached.set()
            if isinstance(exc, asyncio.CancelledError):
                raise
            if popup:
                # No open waits for a popup (``_new_tab`` closes the
                # page of a failed open itself): close it here, or it
                # lives on with no record, shown by no surface.
                self._schedule(self._close_unwanted(page))
            return None
        rec.cdp = cdp
        rec.attached.set()
        cdp.on("Page.screencastFrame", lambda params: self._on_frame(rec, params))
        cdp.on("Page.frameNavigated", lambda params: self._on_new_document(rec, params))
        page.on("framenavigated", lambda frame: self._on_navigated(rec, frame))
        page.on("load", lambda _page: self._schedule_state(rec))
        page.on("close", lambda _page: self._schedule(self._on_page_closed(rec)))
        self._emit(self._open_event(rec, focus=popup, popup=popup))
        return rec

    def _reserve(self, page: Page) -> tuple[_PageRecord, bool]:
        """Return the record of *page* and whether this call created it."""
        with self._lock:
            existing = self._by_page.get(id(page))
            if existing is not None:
                return existing, False
            tab_id = f"{TAB_ID_PREFIX}{self._next_id}"
            self._next_id += 1
            rec = _PageRecord(tab_id=tab_id, page=page, url=page.url)
            rec.flow = FrameFlow(
                send=lambda conn_id, frame: self._emit(dict(frame), conn_id),
                schedule=asyncio.get_running_loop().call_later,
            )
            self._pages[tab_id] = rec
            self._by_page[id(page)] = rec
            return rec, True

    def _open_event(
        self, rec: _PageRecord | MirroredTab, focus: bool, popup: bool = False
    ) -> dict[str, Any]:
        """The ``openBrowserTab`` announcement of *rec*, a page of the browser or a mirror.

        ``focus`` asks the receiving surface to switch to the tab;
        ``popup`` marks a page the browser opened itself (a client only
        honours ``focus`` for a popup while it is showing a browser tab,
        so a popup never yanks a surface out of its chat).
        """
        browser = _MIRRORED_BROWSER if isinstance(rec, MirroredTab) else self._browser
        return {
            "type": "openBrowserTab",
            "tab_id": rec.tab_id,
            "url": rec.url,
            "title": rec.title,
            "browser": browser.name if browser else "",
            "isDefaultBrowser": bool(browser and browser.is_default),
            "note": browser.note if browser else "",
            "focus": focus,
            "popup": popup,
            "canGoBack": rec.can_go_back,
            "canGoForward": rec.can_go_forward,
        }

    def _on_page(self, page: Page) -> None:
        """A new page appeared: mirror it.

        Fires for popups and ``target=_blank`` links, but also for the
        pages :meth:`_open` creates; the counter tells them apart (so a
        page the user asked for is not announced as a focus-stealing
        popup, whichever registration runs first), but for a popup that
        arrives while an open creates its page: :meth:`_register` knows
        that one by its opener.  A page of a browser that was withdrawn
        meanwhile is none of this service's any more.
        """
        if page.context is self._context:
            self._schedule(self._register(page, popup=self._creating == 0))

    def _on_context_close(self, context: BrowserContext) -> None:
        """The browser exited (headed window closed, crash): drop every tab.

        A context the service closed itself was taken out of ``_context``
        before its close, so its event is stale: acting on it would tear
        down the browser launched since.  The check is made again under
        the lock (:meth:`_teardown`): the close of the last tab, which
        the same exit fires first, tears the browser down ahead of this,
        and a reopen queued between the two launches a new one.
        """
        if context is self._context:
            logger.warning("browser tab: the browser exited on its own; closing every tab")
            self._schedule(self._teardown(announce=True, context=context))

    async def _on_page_closed(self, rec: _PageRecord) -> None:
        with self._lock:
            known = self._pages.pop(rec.tab_id, None) is not None
            self._by_page.pop(id(rec.page), None)
            remaining = len(self._pages)
        if rec.flush_handle is not None:
            rec.flush_handle.cancel()
        self._unwatch_cast(rec)
        rec.flow.close()
        if not known:
            # Already withdrawn by a teardown, whose context close is
            # what fired this event: nothing left to announce or close.
            return
        logger.info(
            "browser tab: %s closed (%s); %d tab(s) left", rec.tab_id, rec.url, remaining,
        )
        self._emit({"type": "closeBrowserTab", "tab_id": rec.tab_id})
        if remaining:
            return
        # The last tab closes the browser.  Decided under the lock: a
        # page being created meanwhile (the user closed one tab while
        # opening another) has been reserved by the time it is free.
        async with self._launch_lock:
            if not self._pages:
                await self._teardown_locked(announce=False)

    async def _teardown(self, announce: bool, context: BrowserContext | None = None) -> None:
        """Close the browser and forget every page; given *context*, only while it is current."""
        async with self._launch_lock:
            if context is None or context is self._context:
                await self._teardown_locked(announce)

    async def _teardown_locked(self, announce: bool, answers: bool = True) -> None:
        """Close the browser and forget every page (caller holds ``_launch_lock``).

        A browser that has just left a question unanswered (*answers*
        false, :meth:`_withdraw_if_silent`) is not asked to close, nor
        its driver given the time to: both are ended at once.

        Both awaits are bounded by ``_TEARDOWN_TIMEOUT``: a browser that
        does not exit on ``Browser.close`` (wedged, stopped, waiting on a
        native modal) would otherwise hold ``_launch_lock`` for good and
        kill the feature until the daemon restarts.  Stopping the driver
        closes its stdin: the driver then SIGKILLs a browser whose close
        is still pending and exits, which frees the profile for the next
        launch.  A driver that does not even manage that is killed, and
        its browser with it (:func:`_stop_driver`).  One that answers no
        more does not keep the close of the browser either
        (:func:`_within`), behind which its own stop would wait.
        """
        with self._lock:
            records = list(self._pages.values())
            self._pages.clear()
            self._by_page.clear()
            context, playwright = self._context, self._playwright
            self._context, self._playwright = None, None
            process, self._process = self._process, None
            relay, self._relay = self._relay, None
        if context is not None and answers:
            logger.info(
                "browser tab: closing the browser (%s)",
                "it exited or the daemon stops" if announce else "its last tab closed",
            )
        for rec in records:
            rec.closing = True  # the close below aborts a load: no error to report
            if rec.flush_handle is not None:
                rec.flush_handle.cancel()
            self._unwatch_cast(rec)
            rec.flow.close()
            if announce:
                self._emit({"type": "closeBrowserTab", "tab_id": rec.tab_id})
        # The handles are this teardown's alone now: a cancel of its
        # caller (the shutdown's, of an open ending a silent browser)
        # must not leave the browser and its driver running.
        await self._own(_end_browser(context, relay, playwright, process, answers))

    async def _withdraw_if_silent(self) -> bool:
        """End the browser, with every tab, if it answers no more (``_launch_lock`` held).

        Asked once a call to a page of its is overdue.  A page can
        hang, and is then left to the user; a browser or a driver that
        answers a question needing no page (:func:`_browser_pid`) no
        more than the page's would keep every later open waiting for
        it with the lock held, the open's whole ``_OPEN_TIMEOUT`` each.
        It is withdrawn instead (every surface is told that its tabs
        are closed) and ended (:func:`_stop_driver`), so that the next
        open launches another.

        Returns:
            Whether the browser was withdrawn.
        """
        context = self._context
        if context is None:
            return False
        try:
            await _within(_browser_pid(context), _TEARDOWN_TIMEOUT)
        except TimeoutError:
            logger.warning("browser tab: the browser answers no more; ending it with every tab")
            await self._teardown_locked(announce=True, answers=False)
            return True
        except Exception as exc:  # noqa: BLE001 — it answered; if it exited, its own event says so
            logger.debug("browser tab: the browser, asked for its pid: %s", exc)
        return False

    # ------------------------------------------------------------------
    # Mirrored tabs (private loop)
    # ------------------------------------------------------------------

    def _mirror_of(self, tab_id: str) -> MirroredTab | None:
        with self._lock:
            return self._mirrors.get(tab_id)

    def _mirror_keyed(self, key: str) -> MirroredTab | None:
        with self._lock:
            return next((tab for tab in self._mirrors.values() if tab.key == key), None)

    async def _mirror(
        self, key: str, session: tab_mirror.MirrorSession, url: str, title: str
    ) -> None:
        """Announce the mirror of *key* on every surface, focused like an agent's own tab.

        One mirror for a key: a second call gives the tab that has it
        the address and title to show while nobody watches it.
        """
        mirror = self._mirror_keyed(key)
        if mirror is not None:
            mirror.describe(url, title)
            return
        if key in self._closed_mirrors:
            return
        with self._lock:
            tab_id = f"{TAB_ID_PREFIX}{self._next_id}"
            self._next_id += 1
            mirror = self._mirrors[tab_id] = MirroredTab(
                tab_id,
                key,
                session,
                url,
                title,
                self._emit,
                self._on_mirror_detached,
                _JPEG_QUALITY,
                _MIN_FRAME_INTERVAL,
            )
        logger.info("browser tab: %s mirrors %s (%s)", tab_id, key, url)
        self._emit(self._open_event(mirror, focus=True))

    async def _unmirror(self, key: str) -> None:
        self._closed_mirrors.discard(key)
        mirror = self._mirror_keyed(key)
        if mirror is not None:
            await self._end_mirror(mirror)

    def _on_mirror_detached(self, mirror: MirroredTab, reason: str) -> None:
        """*mirror*'s session has ended for good, or found its tab gone: the Browser tab closes."""
        if self._mirror_of(mirror.tab_id) is mirror:
            logger.info("browser tab: %s: %s", mirror.tab_id, reason)
            self._end_mirror(mirror)

    def _end_mirror(self, mirror: MirroredTab) -> asyncio.Future[None]:
        """Close *mirror*, one the service has, on every surface; its session is detached.

        Returns:
            What is done once the session is detached.
        """
        with self._lock:
            del self._mirrors[mirror.tab_id]
        logger.info("browser tab: %s closed (the mirror of %s)", mirror.tab_id, mirror.key)
        self._emit({"type": "closeBrowserTab", "tab_id": mirror.tab_id})
        detached = mirror.end()
        detached.add_done_callback(_log_future_error)
        return detached

    @staticmethod
    async def _mirror_input(mirror: MirroredTab, ev: dict[str, Any]) -> None:
        """Replay the viewer's event *ev* on *mirror*'s page, which is drawn at its own size."""
        kind = ev.get("kind")
        if kind == "mouse":
            mirror.post("Input.dispatchMouseEvent", _mouse_params(ev))
        elif kind == "key":
            mirror.post("Input.dispatchKeyEvent", _key_params(ev))
        elif kind == "text":
            mirror.post("Input.insertText", {"text": str(ev.get("text", ""))})
        elif kind == "touch":
            point = [float(ev.get("x", 0)), float(ev.get("y", 0))]
            await mirror.answer_touch(ev.get("id"), f"({_SCROLLS_LEFT_JS})({json.dumps(point)})")

    # ------------------------------------------------------------------
    # Navigation and state
    # ------------------------------------------------------------------

    def _record(self, tab_id: str) -> _PageRecord | None:
        with self._lock:
            return self._pages.get(tab_id)

    async def _close(self, tab_id: str) -> None:
        mirror = self._mirror_of(tab_id)
        if mirror is not None:
            # The user's own close: not undone by the tool that mirrors the tab.
            self._closed_mirrors.add(mirror.key)
            await self._end_mirror(mirror)
            return
        rec = self._record(tab_id)
        if rec is not None:
            await self._close_page(rec)

    async def _close_page(self, rec: _PageRecord, act: Callable[..., Any] | None = None) -> None:
        """Close *rec*'s page (under ``_launch_lock``, like every lifecycle step).

        A recovery closes under its watchdog's leave *act*: the close is
        sent in the step that gets the leave (:func:`_dispatch`), and
        the page is left alone once it is refused.

        Chromium now and then swallows the close of a page whose
        navigation is committing (a tab closed right after it opened):
        ``page.close()`` then never returns, and neither does a second
        one, which only re-awaits the same closed promise.  The page
        would live on with no surface showing it, keeping the browser
        alive.  The DevTools ``Page.close`` command still closes such a
        page, so it is sent when the close is overdue.

        Every step is bounded, and waited for no longer than that
        (:func:`_within`): a browser that stops answering (and may exit
        meanwhile, which leaves Playwright's request pending for good),
        or a driver that does, must not keep the lock, or its own close
        events and every later open would queue behind this close
        forever.  Nor may it stay the service's browser: the next open
        would wait for it in turn (:meth:`_withdraw_if_silent`).
        """
        if act is None:
            rec.closing = True  # at once: a load that fails while this waits is no error
        async with self._launch_lock:
            close = _dispatch(act, rec.page.close())
            if close is None:
                logger.info("browser tab: %s stays open: its hung call has ended", rec.tab_id)
                return
            rec.closing = True
            try:
                await _within(close, _CLOSE_TIMEOUT)
                return
            except TimeoutError:
                logger.info("browser tab: %s: close swallowed; closing via DevTools", rec.tab_id)
            try:
                if rec.cdp is not None:
                    await _within(rec.cdp.send("Page.close"), _CLOSE_TIMEOUT)
                await _within(rec.page.close(), _CLOSE_TIMEOUT)
            except TimeoutError:
                # The tab stays for the user to close again, unless it is
                # its browser that answers nothing.
                logger.warning("browser tab: %s did not close", rec.tab_id)
                await self._withdraw_if_silent()
            except Exception as exc:  # noqa: BLE001 — the tab stays; the user can close it again
                logger.warning("browser tab: %s did not close: %s", rec.tab_id, exc)

    async def _interrupt(self, tab_id: str, act: Callable[..., Any] | None = None) -> None:
        rec = self._record(tab_id)
        if rec is None or rec.cdp is None:
            return
        terminate = _dispatch(act, rec.cdp.send("Runtime.terminateExecution"))
        if terminate is None:
            return
        try:
            # Bounded like the probe: a browser that stops answering
            # would otherwise keep the recovery (and the agent's blocked
            # input call behind it) waiting on the terminate request
            # for good, the bounded close below never reached.
            await _within(terminate, _INTERRUPT_PROBE_TIMEOUT)
            await _within(rec.page.evaluate("1"), _INTERRUPT_PROBE_TIMEOUT)
        except Exception as exc:  # noqa: BLE001 — still wedged: the tab is lost
            logger.warning("browser tab: %s does not answer, closing it: %s", tab_id, exc)
            await self._close_page(rec, act)

    async def _navigate(self, tab_id: str, action: str, url: str) -> None:
        mirror = self._mirror_of(tab_id)
        if mirror is not None:
            await mirror.navigate(action, normalize_url(url))
            return
        rec = self._record(tab_id)
        if rec is None:
            return
        try:
            if action == "back":
                await rec.page.go_back(wait_until="commit")
            elif action == "forward":
                await rec.page.go_forward(wait_until="commit")
            elif action == "reload":
                await rec.page.reload(wait_until="commit")
            else:
                await rec.page.goto(normalize_url(url), wait_until="commit")
        except Exception as exc:  # noqa: BLE001 — navigation errors are shown, not raised
            # A tab closed while still loading is no error (as in _open).
            if not (rec.closing or rec.page.is_closed()):
                self._emit({"type": "browserError", "tab_id": tab_id, "text": str(exc)})

    def _on_navigated(self, rec: _PageRecord, frame: Any) -> None:
        if frame == rec.page.main_frame:
            rec.url = frame.url
            self._schedule_state(rec)

    def _on_new_document(self, rec: _PageRecord, params: dict[str, Any]) -> None:
        """*rec*'s page shows a new document: start its screencast over.

        Chrome casts a frame when what the page shows has changed, and
        the first picture of a new document is such a change.  Chrome
        does not always cast it: Chrome 158, headless on a Mac whose
        screen was locked, sent no frame after five of six navigations
        from one page that never repaints to another (30 Nov 2026), and
        the tab went on showing the page left.  A screencast started
        when the document is in place casts its first picture, or is
        started over until it does (:meth:`_watch_cast`).

        Not on a navigation within the document (a fragment, the
        History API), which brings no new picture and may come many
        times a second, nor for a frame embedded in the page.
        """
        if "parentId" not in params["frame"]:
            self._schedule(self._sync_cast(rec))

    def _schedule_state(self, rec: _PageRecord) -> None:
        self._schedule(self._emit_state(rec))

    async def _emit_state(self, rec: _PageRecord) -> None:
        """Tell every surface the address, the title and the history *rec*'s page has now.

        The title and the history are asked for one after the other, and
        the page may move on meanwhile.  What was read is then dropped:
        it would tell the title of the page left with the address of the
        new one, whose own state the move has asked for (_on_navigated).
        """
        if rec.cdp is None or rec.page.is_closed():
            return
        url = rec.page.url
        try:
            title = await rec.page.title()
            history = await rec.cdp.send("Page.getNavigationHistory")
        except Exception:  # noqa: BLE001 — page navigated away mid-query
            return
        if rec.page.url != url:
            return
        index = int(history.get("currentIndex", 0))
        entries = history.get("entries", [])
        # A page created through CDP starts on an about:blank entry that
        # a real new tab would not show; going "back" to it is pointless.
        real_before = [e for e in entries[:index] if e.get("url") != "about:blank"]
        rec.url, rec.title = url, title
        rec.can_go_back = bool(real_before)
        rec.can_go_forward = index < len(entries) - 1
        self._emit(
            {
                "type": "browserState",
                "tab_id": rec.tab_id,
                "url": rec.url,
                "title": rec.title,
                "canGoBack": rec.can_go_back,
                "canGoForward": rec.can_go_forward,
            }
        )

    # ------------------------------------------------------------------
    # Screencast
    # ------------------------------------------------------------------

    async def _viewport(
        self, tab_id: str, conn_id: str, width: int, height: int, visible: bool, scale: float
    ) -> None:
        # A viewer larger than any screen is shown the largest page there is.
        width, height = min(width, _MAX_VIEWPORT_SIDE), min(height, _MAX_VIEWPORT_SIDE)
        mirror = self._mirror_of(tab_id)
        if mirror is not None:
            # A mirrored page keeps its size: the viewer's only bounds its picture.
            if visible and width > 0 and height > 0:
                scale = _frame_scale(width, height, scale)
                await mirror.show(conn_id, int(width * scale), int(height * scale))
            else:
                await mirror.hide(conn_id)
            return
        rec = self._record(tab_id)
        if rec is None:
            return
        if visible and width > 0 and height > 0:
            # A resize keeps the viewer's frames in flight on its
            # account: the window is the viewer's, not the size's.
            rec.viewers[conn_id] = rec.shown = (width, height, _frame_scale(width, height, scale))
        else:
            rec.viewers.pop(conn_id, None)
            rec.flow.forget(conn_id)
        await self._sync_cast(rec)

    async def _frame_acked(self, tab_id: str, conn_id: str) -> None:
        mirror = self._mirror_of(tab_id)
        if mirror is not None:
            mirror.acked(conn_id)
            return
        rec = self._record(tab_id)
        if rec is not None:
            rec.flow.acked(conn_id)

    async def _viewer_gone(self, conn_id: str) -> None:
        """Forget the viewer *conn_id* of every page and mirror it showed.

        Each on its own: a page whose browser does not answer (its
        screencast cannot be stopped) keeps neither the other pages nor
        the mirrors waiting for it.
        """
        with self._lock:
            records = list(self._pages.values())
            mirrors = list(self._mirrors.values())
        for rec in records:
            rec.flow.forget(conn_id)
            if rec.viewers.pop(conn_id, None) is not None:
                self._schedule(self._sync_cast(rec))
        for mirror in mirrors:
            self._schedule(mirror.hide(conn_id))

    async def _sync_cast(
        self,
        rec: _PageRecord,
        retry_in: float = _CAST_RETRY_MIN,
        frame_in: float = _FIRST_FRAME_TIMEOUT,
        retry: asyncio.TimerHandle | None = None,
    ) -> None:
        """Start or stop the screencast to match whether anyone is watching.

        One change at a time (``cast_lock``), and ``casting`` follows
        what Chrome did, not what it was asked to do: Chrome refuses the
        ``Page`` commands ("Not attached to an active page") for the
        moment in which a navigation swaps the page's renderer.  A tab
        shown in that moment used to stay blank, its refused start
        counted as done, until the viewer resized it.  A refused change
        is tried again after *retry_in* seconds, then after twice that
        and so on up to ``_CAST_RETRY_MAX``, for as long as the page is
        open: a closed page has nothing left to change, which ends the
        retries.

        The page is fitted to the viewer that reported last (:meth:`_fit`)
        between the stop and the start, one report at a time, so the
        frames of a cast are all of one size and zoom.

        A screencast that is started gets *frame_in* seconds to cast
        its first frame (:meth:`_watch_cast`), unless that frame came
        before the start was back here (``frameless``): Chrome's answer
        to the start and the frame can be read in one go, and the frame
        is then handled first.

        One refused change of a page is to be tried again at a time
        (``cast_retry``): a change made since does all that the one
        refused before it would, so that one is not tried again, and a
        try (*retry* is its timer) that a change overtook does nothing.
        Every refused change used to be tried again for itself, as often
        each as the page was shown or resized while Chrome refused.
        """
        if rec.cdp is None:
            return
        async with rec.cast_lock:
            if retry is not None and retry is not rec.cast_retry:
                return
            if rec.cast_retry is not None:
                rec.cast_retry.cancel()
                rec.cast_retry = None
            try:
                if rec.casting and not rec.page.is_closed():
                    # Also ahead of a start: a new or resized viewer
                    # needs a fresh frame right away.
                    await rec.cdp.send("Page.stopScreencast")
                    rec.casting = False
                    self._unwatch_cast(rec)
                if rec.viewers and not rec.page.is_closed():
                    await self._fit(rec)
                    rec.frameless = True
                    await self._start_cast(rec)
                    rec.casting = True
                    if rec.frameless:
                        self._watch_cast(rec, frame_in)
                return
            except Exception as exc:  # noqa: BLE001 — the page is navigating, or closing
                logger.debug("browser tab: screencast toggle: %s", exc)
            rec.cast_retry = asyncio.get_running_loop().call_later(
                retry_in, self._retry_cast, rec, min(2 * retry_in, _CAST_RETRY_MAX), frame_in
            )

    def _retry_cast(self, rec: _PageRecord, retry_in: float, frame_in: float) -> None:
        """Try the change of *rec*'s screencast that Chrome refused again: its timer has run."""
        self._schedule(self._sync_cast(rec, retry_in, frame_in, rec.cast_retry))

    def _watch_cast(self, rec: _PageRecord, frame_in: float) -> None:
        """Start *rec*'s screencast over unless Chrome casts a frame of it in *frame_in* seconds.

        A screencast that is started casts a frame of what the page
        shows, at once or when the page first paints.  Chrome does not
        always: Chrome 158, headless on a Mac, cast none, then or
        later, for 7 of 75 screencasts started right after the page was
        given another size (:meth:`_fit`) while a new document had yet
        to paint (30 Nov 2026), and the tab stayed blank on a page that
        never repaints.  Started over, each cast its frame within 20
        ms.  The screencast is started over for as long as it casts
        nothing, which a page that has yet to paint does not either:
        after *frame_in* seconds, then after twice that and so on up to
        ``_CAST_RETRY_MAX``.
        """
        self._unwatch_cast(rec)
        rec.frame_watch = asyncio.get_running_loop().call_later(
            frame_in, self._recast, rec, min(2 * frame_in, _CAST_RETRY_MAX)
        )

    def _recast(self, rec: _PageRecord, frame_in: float) -> None:
        """Start over *rec*'s screencast, which cast no frame; the next gets *frame_in* seconds."""
        rec.frame_watch = None
        logger.debug("browser tab: no frame of %s's screencast: starting it over", rec.tab_id)
        self._schedule(self._sync_cast(rec, frame_in=frame_in))

    @staticmethod
    def _unwatch_cast(rec: _PageRecord) -> None:
        """Stop waiting for the first frame of *rec*'s screencast: it came, or the cast ended."""
        if rec.frame_watch is not None:
            rec.frame_watch.cancel()
            rec.frame_watch = None

    async def _fit(self, rec: _PageRecord) -> None:
        """Give *rec*'s page the size and the scale of the viewer that reported last.

        One page has one size and one scale.  Its viewport is the CSS
        size of the viewer whose report came last, as it always was,
        and by the same rule it is streamed at that viewer's scale; the
        other viewers of the page get the same frames.

        A page nobody can look at in the browser's own window (an
        unattended browser: the relay is up) is drawn enlarged for a
        scale above 1.  It is laid out in the viewer's CSS pixels as
        before, with ``devicePixelRatio`` the scale, and painted
        ``zoom`` times larger into a view that large, which is what the
        screencast captures: Chrome emulates a device scale factor
        without painting one more pixel, so it is the scale of the
        picture that enlarges it.  An agent's client is kept unaware of
        the zoom by :mod:`kiss.server.cdp_relay`.

        That device metrics override is the service's own, on its own
        session, beside Playwright's, which ``set_viewport_size`` sends
        with every new size (it also sizes a headed browser's window)
        and which paints at the plain size.  Chrome keeps one override
        per session: the one sent last is in force until the page moves
        to another process (a navigation to another site), where each
        session's own is applied again, the service's after
        Playwright's; and it ignores an override equal to the last one
        of the same session.  So a page that was once enlarged has the
        service's override follow every change from then on, at scale 1
        too, which keeps that override the one in force and never twice
        the same; a page that stays at scale 1 has Playwright's alone,
        as it always had.

        A browser on a real desktop is left as it is: its display
        decides how many pixels it paints, and the user may be looking
        at its window.

        A view that lost the size it was given here (``astray``, see
        :meth:`_on_frame`) is given it again.
        """
        assert rec.cdp is not None
        width, height, scale = rec.shown
        size: ViewportSize = {"width": width, "height": height}
        relay = self._relay
        zoom = scale if relay is not None else 1.0
        # Whole pixels, rounded down: never more than ``_MAX_FRAME_PIXELS``.
        picture = (int(width * zoom), int(height * zoom))
        metrics = (width, height, zoom)
        resized = rec.page.viewport_size != size
        redrawn = metrics != rec.metrics and (rec.metrics is not None or zoom != 1)
        if resized or redrawn:
            # In turn with the agents' screenshots (_take_screenshot).
            async with contextlib.AsyncExitStack() as turn:
                await turn.enter_async_context(rec.drawing)
                if rec.zoom != 1 or zoom != 1:
                    # A new size takes an enlarged page through zoom 1 too.
                    await turn.enter_async_context(self._remapped(rec))
                if resized:
                    await rec.page.set_viewport_size(size)
                    rec.zoom = 1.0
                if redrawn:
                    await self._draw(rec, metrics, picture)
        if rec.astray:
            # In turn with the agents' screenshots, as the changes above.
            async with rec.drawing:
                await rec.cdp.send(
                    "Emulation.setVisibleSize", {"width": picture[0], "height": picture[1]}
                )
            rec.astray = False
        fit = (picture, (width, height))
        if fit != rec.fits[-1]:
            # Chrome may still send a frame of the page as it was.
            rec.fits = [rec.fits[-1], fit]
            rec.strays = 0

    @contextlib.asynccontextmanager
    async def _remapped(self, rec: _PageRecord) -> AsyncIterator[None]:
        """For the time *rec*'s page is drawn at another zoom, send it no pointer event.

        A pointer event is multiplied by the page's zoom before it is
        sent, by :meth:`_input` for a viewer and by the relay for an
        agent, and the browser divides it by the zoom the page has when
        the event gets there: one sent at one zoom and met by another
        lands at half or twice its position.  So the block is entered
        once no more are sent, the browser has answered those under way
        and the page has handled them (:meth:`_handled`), or a second
        has passed (a frame whose script hangs answers none), and they
        flow again when it is left.
        """
        relay = self._relay
        rec.steady.clear()
        try:
            patience = asyncio.get_running_loop().time() + _ANSWER_TIMEOUT
            with contextlib.suppress(TimeoutError):
                async with asyncio.timeout_at(patience):
                    await rec.idle.wait()
            try:
                if relay is not None:
                    await relay.hold(rec.target_id)
                await self._handled(rec, patience)
                yield
            finally:
                if relay is not None:
                    relay.release(rec.target_id)
        finally:
            rec.steady.set()

    @staticmethod
    async def _handled(rec: _PageRecord, by: float) -> None:
        """Wait until *rec*'s page has handled the pointer events it was sent, or until *by*.

        The browser's answer to a pointer event is no proof of that:
        when the page has handled one, Chrome answers the oldest
        unanswered one of every session.  With a viewer and an agent
        pressing at once, the press of the one was answered when the
        page had handled the other's, and a change of the zoom that
        waited for these answers reached the page ahead of the press,
        which landed at two or three times its position: one press in
        some 300,000 on a machine with three times as much work as
        cores (5 Dec 2026).  An answer does say that the browser has
        passed the event on, and Chrome answers a scroll gesture once
        the page has handled the input passed on before it: one that
        scrolls nothing fires no event in the page, and was answered
        in 30 to 260 ms where it was measured (it waits for the input
        queued before it and for a frame; *by* is what bounds it).
        *by* is when the second ends that the page had for
        its answers, on the loop's clock: a page that used it up (its
        script hangs, or it is far behind) is not asked, and is held
        no longer than it was.  The frame of another site that has a
        process of its own is not waited for: the gesture does not
        pass through it.
        """
        assert rec.cdp is not None
        if asyncio.get_running_loop().time() < by:
            with contextlib.suppress(Exception):
                async with asyncio.timeout_at(by):
                    await rec.cdp.send("Input.synthesizeScrollGesture", {"x": 0, "y": 0})

    @staticmethod
    async def _draw(
        rec: _PageRecord, metrics: tuple[int, int, float], picture: tuple[int, int]
    ) -> None:
        """Have *rec*'s page laid out and drawn at *metrics* (CSS width, height, zoom).

        By the service's own device metrics override (:meth:`_fit`), into
        a view of *picture* pixels.
        """
        assert rec.cdp is not None
        width, height, zoom = metrics
        await rec.cdp.send(
            "Emulation.setDeviceMetricsOverride",
            {
                # As Playwright's, but for the two scales and the
                # visible size, which is set to the picture's below.
                "width": width,
                "height": height,
                "screenWidth": width,
                "screenHeight": height,
                "screenOrientation": {"angle": 0, "type": "landscapePrimary"},
                "mobile": False,
                "deviceScaleFactor": zoom,
                "scale": zoom,
                "dontSetVisibleSize": True,
            },
        )
        await rec.cdp.send("Emulation.setVisibleSize", {"width": picture[0], "height": picture[1]})
        rec.metrics, rec.zoom = metrics, zoom

    async def _start_cast(self, rec: _PageRecord) -> None:
        """Start the screencast, at up to the pixels of the largest viewer in each dimension.

        Chrome scales a picture larger than that down to it and none
        up: the frames are the page as it is drawn (:meth:`_fit`, or
        the display of a browser on a desktop) unless no viewer has
        that many pixels.
        """
        assert rec.cdp is not None
        width = max(int(w * scale) for w, _, scale in rec.viewers.values())
        height = max(int(h * scale) for _, h, scale in rec.viewers.values())
        await rec.cdp.send(
            "Page.startScreencast",
            {
                "format": "jpeg",
                "quality": _JPEG_QUALITY,
                "maxWidth": width,
                "maxHeight": height,
                "everyNthFrame": 1,
            },
        )

    def _on_frame(self, rec: _PageRecord, params: dict[str, Any]) -> None:
        """Queue a screencast frame for the viewers, rate limited.

        The frame is acknowledged only when it is sent (or superseded by
        a newer one), so Chrome's own in-flight limit throttles capture
        to what the daemon actually forwards.

        The view of an unattended browser's page has the size the page
        was fitted to (:meth:`_fit`), or still the one before.  Google
        Chrome's headless window takes it away again: the window is the
        size of the page's viewport, toolbar included, and when Chrome
        lays it out, after the fit, the view gets what the toolbar
        leaves (a page of 554x822 was streamed 554x735, one of 474x822
        at scale 2 as a view of 500x735 instead of 948x1644; Chrome 158
        on a Mac, 30 Nov 2026).  The view is given its size again and
        the screencast started over, ``_VIEW_RESTORES`` times at most
        for one fit.  A frame of the view it had meanwhile is not sent
        on: where in the page a press on it lands is not where the
        viewer aimed (on the second frame above, a press for the page's
        point 200, 230 reached it at 211, 177).  A browser that goes on
        taking the size away is left with the view it wants, and its
        frames are sent on as they are.

        Chrome reports with a frame the size its view has when the
        frame is sent; the picture is the view as it was captured.  The
        first frame after the view got its size may still be a picture
        of the view before (after the fit to 474x822 at scale 2 above,
        a picture of 948x1394 pixels came as one of a view of 948x1644,
        and the picture of that view 2 to 8 ms later: 5 of 13 fits).
        Such a frame is not sent on either: the viewer shows it as the
        whole page, and a press 230 down the page went to 197.5.
        ``_STALE_PICTURES`` in a row at most: a browser whose pictures
        go on having other proportions than its view has them sent on.

        The screencast has cast a frame (:meth:`_watch_cast`) once one
        is sent on.
        """
        session = int(params["sessionId"])
        meta = params.get("metadata", {})
        # Chrome reports the size of the view the frame shows.  That is
        # the page's size in CSS pixels, except for a page drawn enlarged
        # (_fit), whose view has the size of its picture.
        view = (meta.get("deviceWidth", 0), meta.get("deviceHeight", 0))
        fits = dict(rec.fits)
        if self._relay is not None:
            if view not in fits:
                if not rec.astray and rec.strays < _VIEW_RESTORES:
                    rec.astray = True
                    rec.strays += 1
                    self._schedule(self._sync_cast(rec))
                if rec.astray:
                    self._ack(rec, session)
                    return
            if _is_picture_of(params["data"], view):
                rec.stale = 0
            elif rec.stale < _STALE_PICTURES:
                rec.stale += 1
                logger.debug(
                    "browser tab: %s sent a picture of %s pixels as its view of %s",
                    rec.tab_id,
                    _jpeg_size(params["data"]),
                    view,
                )
                self._ack(rec, session)
                return
        rec.frameless = False
        self._unwatch_cast(rec)
        if rec.pending_session is not None:
            self._ack(rec, rec.pending_session)
        rec.pending_session = session
        width, height = fits.get(view, view)
        rec.pending_frame = {
            "type": "browserFrame",
            "tab_id": rec.tab_id,
            "data": params["data"],
            "width": width,
            "height": height,
        }
        if rec.flush_handle is None:
            # Never flushed here, whatever is due: a timer armed for a frame
            # before would stay armed and send the next frame early.
            wait = rec.last_frame_at + _MIN_FRAME_INTERVAL - time.monotonic()
            loop = asyncio.get_running_loop()
            rec.flush_handle = loop.call_later(max(0.0, wait), self._flush_frame, rec)

    def _flush_frame(self, rec: _PageRecord) -> None:
        rec.flush_handle = None
        frame, session = rec.pending_frame, rec.pending_session
        rec.pending_frame, rec.pending_session = None, None
        if session is not None:
            self._ack(rec, session)
        if frame is None or not rec.viewers:
            return
        rec.last_frame_at = time.monotonic()
        for conn_id in list(rec.viewers):
            rec.flow.offer(conn_id, frame)

    def _ack(self, rec: _PageRecord, session: int) -> None:
        if rec.cdp is not None and not rec.page.is_closed():
            self._schedule(rec.cdp.send("Page.screencastFrameAck", {"sessionId": session}))

    # ------------------------------------------------------------------
    # Input
    # ------------------------------------------------------------------

    async def _input(self, tab_id: str, ev: dict[str, Any]) -> None:
        mirror = self._mirror_of(tab_id)
        if mirror is not None:
            await self._mirror_input(mirror, ev)
            return
        rec = self._record(tab_id)
        if rec is None or rec.cdp is None or rec.page.is_closed():
            return
        kind = ev.get("kind")
        try:
            # Sent in the order they came, as they always were: a pointer
            # event waits while the page is drawn at another zoom
            # (_remapped), and what the viewer did next waits behind it.
            # Nothing yields between the turn's end and the send.
            async with rec.in_turn:
                while kind == "mouse" and not rec.steady.is_set():
                    await rec.steady.wait()
            if kind == "mouse":
                await self._point(rec, ev)
            elif kind == "key":
                await rec.cdp.send("Input.dispatchKeyEvent", _key_params(ev))
            elif kind == "text":
                await rec.cdp.send("Input.insertText", {"text": str(ev.get("text", ""))})
            elif kind == "touch":
                await self._answer_touch(rec, ev)
        except Exception as exc:  # noqa: BLE001 — input on a closing page is dropped
            logger.debug("browser tab: input %s: %s", kind, exc)

    @staticmethod
    async def _point(rec: _PageRecord, ev: dict[str, Any]) -> None:
        """Send the viewer's pointer event *ev* to *rec*'s page, at the zoom it will meet there.

        The page is steady (:meth:`_input` waited for that), and a
        change of its zoom waits for the browser's answer to this event
        (:meth:`_remapped`).
        """
        assert rec.cdp is not None
        rec.pointing += 1
        rec.idle.clear()
        try:
            await rec.cdp.send("Input.dispatchMouseEvent", _mouse_params(ev, rec.zoom))
        finally:
            rec.pointing -= 1
            if not rec.pointing:
                rec.idle.set()

    async def _answer_touch(self, rec: _PageRecord, ev: dict[str, Any]) -> None:
        """Tell *rec*'s viewers what a drag to the right from the finger of *ev* would scroll.

        Every viewer is told: the one whose finger it is knows the id.
        """
        point = float(ev.get("x", 0)), float(ev.get("y", 0))
        scrolls = await _scrolls_left(rec.page.main_frame, *point)
        for conn_id in list(rec.viewers):
            self._emit(
                {
                    "type": "browserTouch",
                    "tab_id": rec.tab_id,
                    "id": ev.get("id"),
                    "scrollsLeft": scrolls,
                },
                conn_id,
            )

    def _schedule(self, coro: Any) -> None:
        """Run *coro* from a Playwright callback (already on the private loop)."""
        task = asyncio.ensure_future(coro)
        task.add_done_callback(_log_future_error)


async def _scrolls_left(frame: Frame, x: float, y: float) -> bool:
    """Whether a drag to the right from (*x*, *y*) of *frame*'s viewport would scroll something.

    Looks at what is under the point, in *frame* and in the pages
    embedded there (of other sites too), see :data:`_SCROLLS_LEFT_JS`.
    """
    found = await frame.evaluate_handle(_SCROLLS_LEFT_JS, [x, y])
    try:
        owner = found.as_element()
        if owner is None:
            return bool(await found.json_value())
        embedded = await owner.content_frame()
        # A frame element has a frame, unless it left the page since
        # (the caller drops an input that fails).
        assert embedded is not None
        return await _scrolls_left(embedded, *await owner.evaluate(_FRAME_POINT_JS, [x, y]))
    finally:
        await found.dispose()


def _modifiers(ev: dict[str, Any]) -> int:
    return sum(bit for name, bit in _MODIFIER_BITS.items() if ev.get(name))


def _frame_scale(width: int, height: int, scale: float) -> float:
    """The scale a viewer of *width* x *height* CSS pixels asking for *scale* is streamed at.

    At most ``_MAX_SCALE`` and what keeps a frame within
    ``_MAX_FRAME_PIXELS``, and never less than 1: a viewer too large
    for that many pixels at its scale gets as many as fit, and one
    larger than that at scale 1 is streamed as it always was.
    """
    return max(1.0, min(scale, _MAX_SCALE, math.sqrt(_MAX_FRAME_PIXELS / (width * height))))


def _jpeg_size(data: str) -> tuple[int, int]:
    """Return the width and height in pixels of the JPEG picture that *data* is the base64 text of.

    From its frame header, which Chrome's encoder writes in the first
    bytes; (0, 0) for a picture without one in its first 3 kB.
    """
    head = base64.b64decode(data[:4096])
    at = 2
    while at + 9 <= len(head) and head[at] == 0xFF:
        marker = head[at + 1]
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            return (
                int.from_bytes(head[at + 7 : at + 9], "big"),
                int.from_bytes(head[at + 5 : at + 7], "big"),
            )
        at += 2 + int.from_bytes(head[at + 2 : at + 4], "big")
    return 0, 0


def _is_picture_of(data: str, view: tuple[float, float]) -> bool:
    """Whether the JPEG picture *data* (base64) has the proportions of a view of the size *view*.

    Chrome scales the picture of a view down to what the screencast may
    send, by one factor both ways and to whole pixels: a pixel either
    way is allowed for.  A picture whose size cannot be read is one.
    """
    wide, high = _jpeg_size(data)
    width, height = view
    return abs(wide * height - high * width) <= width + height


def _mouse_params(ev: dict[str, Any], zoom: float = 1.0) -> dict[str, Any]:
    """Translate a client pointer/wheel event into ``Input.dispatchMouseEvent`` params.

    The client's position is in the page's CSS pixels; a page drawn
    *zoom* times its CSS size takes it in the pixels of that picture.
    """
    params: dict[str, Any] = {
        "type": str(ev.get("action", "mouseMoved")),
        "x": float(ev.get("x", 0)) * zoom,
        "y": float(ev.get("y", 0)) * zoom,
        "button": str(ev.get("button", "none")),
        "buttons": int(ev.get("buttons", 0)),
        "clickCount": int(ev.get("clickCount", 0)),
        "modifiers": _modifiers(ev),
    }
    if params["type"] == "mouseWheel":
        params["deltaX"] = float(ev.get("deltaX", 0))
        params["deltaY"] = float(ev.get("deltaY", 0))
    return params


def _key_params(ev: dict[str, Any]) -> dict[str, Any]:
    """Translate a client ``keydown``/``keyup`` into ``Input.dispatchKeyEvent`` params.

    Printable keys (and Enter) carry ``text`` so the page receives a
    character; with Ctrl/Alt/Meta held the key is a shortcut and no
    text is sent, exactly as a physical keyboard behaves.
    """
    key = str(ev.get("key", ""))
    key_code = int(ev.get("keyCode", 0) or 0)
    params: dict[str, Any] = {
        "key": key,
        "code": str(ev.get("code", "")),
        "windowsVirtualKeyCode": key_code,
        "nativeVirtualKeyCode": key_code,
        "modifiers": _modifiers(ev),
        "autoRepeat": bool(ev.get("repeat", False)),
    }
    if ev.get("action") == "up":
        params["type"] = "keyUp"
        return params
    shortcut = bool(ev.get("ctrl") or ev.get("alt") or ev.get("meta"))
    text = "" if shortcut else (_KEY_TEXT.get(key) or (key if len(key) == 1 else ""))
    if text:
        params.update({"type": "keyDown", "text": text, "unmodifiedText": text})
    else:
        params["type"] = "rawKeyDown"
    return params


def _log_future_error(future: Any) -> None:
    if future.cancelled():
        return
    exc = future.exception()
    if exc is not None:
        logger.debug("browser tab: background task failed: %s", exc)
