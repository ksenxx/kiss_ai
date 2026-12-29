# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Browser automation tool for LLM agents using Playwright.

Drives a Chromium that no window shows by default (page analysis via the
accessibility tree, clicking, typing, screenshots).  ``show_browser()``
switches the session to a visible window when a page needs a human
(interactive login, CAPTCHA, bot check).

Bot-protection vendors (Cloudflare, Akamai, PerimeterX, Anubis, ...)
blocked 95 hosts in the task history, so the browser is made to look and
behave like a person's Chrome — see :mod:`kiss.agents.sorcar.web_stealth`:
Patchright's leak-free driver, a *headed* Chromium on a private Xvfb
display where one is available (headless mode is the strongest bot
signal), no fingerprint overrides, curved pointer paths, uneven typing
cadence, and challenge pages that are waited out and reported plainly.

The browser of a guest of the machine (:mod:`kiss.core.user_context`) is
the guest's own: its profiles and its driver's files are in the guest's
store, its only way to the network is the guard proxy
(:mod:`kiss.core.guard_proxy`), it opens web addresses only
(:func:`_guest_address`), and the tools that reach the owner's Chrome,
the Browser tab or the machine's display are not for it
(:data:`_OWNERS_TOOLS`).
"""

from __future__ import annotations

import asyncio
import atexit
import ctypes
import gc
import inspect
import json
import logging
import os
import random
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import weakref
from collections import Counter, deque
from collections.abc import Callable, Iterator
from concurrent.futures import Future
from contextlib import ExitStack, contextmanager, nullcontext, suppress
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any, TypeGuard
from urllib.parse import urlparse

from websockets.exceptions import ConnectionClosed
from websockets.sync.client import connect

from kiss.agents.sorcar import my_chrome, tab_mirror, web_stealth
from kiss.agents.sorcar.tab_mirror import MirrorError, TabGoneError
from kiss.agents.sorcar.useful_tools import resolve_tool_path
from kiss.core import browser_handoff, guard_proxy, guest, user_context
from kiss.core.config import kiss_home, machine_home
from kiss.core.file_lock import exclusive_file_lock
from kiss.core.kiss_tmp import kiss_tmp_dir
from kiss.core.processes import (
    IS_WINDOWS,
    SIGKILL,
    child_environ,
    end_pinned_descendants,
    exited_unreaped,
    kill_process_tree,
    pin_process,
    signal_unreaped_child,
    start_process_group,
    unpin_process,
)
from kiss.core.processes import pid_alive as _pid_alive
from kiss.core.processes import process_identity as _process_identity
from kiss.core.tool_interrupt import call_without_injection

logger = logging.getLogger(__name__)

_SINGLETON_FILES = ("SingletonLock", "SingletonCookie", "SingletonSocket")

_ACCOUNTS_GOOGLE_URL_RE = re.compile(r"^https?://accounts\.google\.com/")

# The tools that reach beyond the tool's own browser, and why a guest of
# the machine gets none of them (``WebUseTool._owners_tool``).
_OWNERS_TOOLS = {
    "attach_to_chrome": "it drives a Chrome that runs on this machine",
    "use_my_chrome": my_chrome.NOT_FOR_A_GUEST,
    "open_in_user_browser": "the browsers it opens a page in are its owner's",
    "show_browser": "the Browser tab and the machine's display are its owner's",
}

# What a guest's browser opens: pages of the web, and what a page makes
# itself.  A file of the machine, a page of the browser itself (its
# settings, its debugger), the source of a page and a script given as an
# address are the owner's to open.
_GUEST_SCHEMES = frozenset({"http", "https", "about", "data", "blob"})
# The two ``about:`` addresses that are no page of the browser itself:
# Chromium opens ``about:version`` as ``chrome://version``.
_GUEST_ABOUT = frozenset({"blank", "srcdoc"})
# What Chromium calls the page it shows for a navigation that failed.
_ERROR_PAGE_SCHEME = "chrome-error"
_WEB_ONLY = (
    "a guest of this machine opens web pages only "
    "(http:, https:, data:, blob: and about:blank)"
)
_SCHEME_RE = re.compile(r"[a-z][a-z0-9+.-]*")
# What a browser drops from an address before it reads it: the tabs and
# line ends anywhere in it, the spaces and control characters around it.
_ADDRESS_NOISE = str.maketrans("", "", "\t\n\r")
_ADDRESS_EDGES = "".join(map(chr, range(0x21)))


def _scheme(url: str) -> str:
    """Return the scheme of *url*, lower-cased; ``''`` when it names none."""
    scheme, colon, _rest = url.partition(":")
    scheme = scheme.lower()
    return scheme if colon and _SCHEME_RE.fullmatch(scheme) else ""


def _guest_address(url: str) -> str:
    """Return *url* as a guest's browser may open it, read the way the browser reads it.

    Args:
        url: The address a navigation was asked for.

    Returns:
        *url* without what a browser drops from an address, so that the
        address judged here is the one the browser gets.

    Raises:
        guest.Refused: *url* is no ``http:``, ``https:``, ``data:`` or
            ``blob:`` address and neither ``about:blank`` nor
            ``about:srcdoc``.
    """
    address = url.translate(_ADDRESS_NOISE).strip(_ADDRESS_EDGES)
    scheme = _scheme(address)
    page = re.split("[?#]", address.partition(":")[2], maxsplit=1)[0].lower()
    if scheme in _GUEST_SCHEMES and (scheme != "about" or page in _GUEST_ABOUT):
        return address
    what = f"{scheme}: addresses" if scheme and scheme != "about" else repr(address[:80])
    raise guest.Refused(f"{_WEB_ONLY}, not {what}")


# What a Chromium that runs inside a guest's sandbox is started with besides.
# Its zygote and its GPU process open ``/proc/`` when they start and abort
# where that fails (``proc_util.cc``), and a sandbox without a PID namespace
# opens nothing there: with these switches no process of the browser does it.
_SANDBOXED_SWITCHES = ["--no-zygote", "--in-process-gpu"]
# And the variable such a Chromium has from the start.  With ``--in-process-gpu``
# the GPU code is a thread of the browser's main process, and ANGLE sets
# ``VK_ICD_FILENAMES`` there while it loads SwiftShader, then unsets it.  A
# variable the environment lacks can make the C library move its list of
# variables, and glibc before 2.41 frees the old list, which fontconfig is
# walking with ``getenv`` on another thread just then: 15 of 240 starts died
# in ``getenv`` on a machine whose list had the length that moves.  A variable
# that is there is replaced in place.  ANGLE reads an empty one as not set and
# removes it when it is done, as it does without this.
_SANDBOXED_ENV = {"VK_ICD_FILENAMES": ""}


def _guard_proxy_switches() -> list[str]:
    """Return the Chromium switches that leave a guest's browser one way out: the guard proxy.

    The proxy (:mod:`kiss.core.guard_proxy`) connects to public addresses
    only, so the browser reaches neither the daemon's own port nor any
    other service of the machine or its network.  The switches after the
    first close what Chromium would otherwise send around a proxy.

    Raises:
        RuntimeError, OSError: The proxy did not start: there is then
            no browser for the guest.
    """
    with user_context.use(None):  # the proxy is the daemon's, whoever needs it first
        port = guard_proxy.start()
    return [
        f"--proxy-server=http://127.0.0.1:{port}",
        # Loopback and link-local addresses go around a proxy unless told so.
        "--proxy-bypass-list=<-loopback>",
        # WebRTC sends UDP to any address a page names (a STUN server on
        # 127.0.0.1 got its requests).  Chromium 153 reads the first
        # spelling and ignores the second, which older builds read.
        "--webrtc-ip-handling-policy=disable_non_proxied_udp",
        "--force-webrtc-ip-handling-policy=disable_non_proxied_udp",
        # QUIC is UDP as well.
        "--disable-quic",
        # No name is resolved here (a prefetch, DNS over HTTPS): the proxy
        # resolves every target, and judges the addresses it gets.
        "--host-resolver-rules=MAP * ~NOTFOUND , EXCLUDE 127.0.0.1",
        # The proxy an extension sets outranks the command line's.
        "--disable-extensions",
    ]


def _without_show_browser(advice: str) -> str:
    """Return *advice* for a run that has no ``show_browser()``: its other way out alone.

    Args:
        advice: A way out of :func:`web_stealth.block_advice`: "... Call
            show_browser() so the user can ..., or use another source
            for the same information."

    Returns:
        *advice* with the way out it gives besides ``show_browser()`` as
        a sentence of its own ("... Use another source for the same
        information."); *advice* itself when it does not name the tool.
    """
    before, _, way_out = advice.partition("Call show_browser() so the user can ")
    other = way_out.partition(", or ")[2]
    return before + other[:1].upper() + other[1:]


# Upper bound for every read of page state (title, text, aria snapshot).
# A page whose main thread is stuck (a script spinning forever, a
# renderer that never answers after a timed-out ``goto``) must surface as
# a tool error, never as a tool call that hangs the whole task.
_PAGE_READ_TIMEOUT_MS = 10000

# How many navigations a single page read follows (see
# ``WebUseTool._read_page``): a challenge page reloading into the real
# page, which then redirects once more, is the longest chain seen live.
_PAGE_READ_NAVIGATIONS = 3

# How long to wait for a tab the browser has to show up in this tool's
# own CDP client: one the daemon opened in the Browser tab's browser,
# and one an action of the tool opened (``WebUseTool._adopt_new_tab``).
_LIVE_PAGE_TIMEOUT = 15.0

# How long a dead-driver cleanup waits for the daemon to register a popup
# this tool followed just before (it maps the popup's target id to a tab
# id only once its own client has attached to the page).
_LIVE_TAB_LOOKUP_SECS = 3.0

# First line of ``go_to_url``'s answer when it took over the Browser tab
# the daemon had opened the page in for the user
# (``WebUseTool._take_handoff_tab``): how the agent tells that tab from a
# copy of the page loaded in its own browser.
_HANDOFF_NOTE = (
    "Note: you are on the page in the Browser tab that the user sees; it was not loaded again."
)

# Deadline, on this side of the driver, for the round trips to a
# Browser-tab page that have no usable one of their own: the liveness
# probe (``WebUseTool._is_alive``; a closed page or an exited browser
# fails it at once, the bound only caps the wait on a page that is not
# answering, which counts as alive) and the CDP session calls that read
# a page's target id (``WebUseTool._target_id``: attaching a session and
# ``Target.getTargetInfo``, both answered by the browser process in
# milliseconds; Playwright gives neither a timeout, and its driver fails
# a pending request of a CDP session only on the session's own detach
# event, never when the browser stops answering or exits under it).
_CDP_CALL_TIMEOUT_SECS = 3.0

# How long the attached Chrome gets to answer the Browser tab that
# shows one of its tabs (``_DevToolsLink``): to take the connection,
# and to answer each command.  Far more than a round trip: a press is
# answered once the page has handled it, an address once its page
# starts to load, and the first picture of a tab its window does not
# show took three seconds.
_DEVTOOLS_TAB_TIMEOUT_SECS = 30.0

# Longest numbered accessibility tree a tool result carries; longer
# trees are cut with a ``[truncated]`` marker.
_AX_TREE_MAX_CHARS = 50000

# Deadline for raw input operations (keyboard.press/type, mouse.move/wheel)
# that have no Playwright timeout parameter.  A page event handler that
# wedges the renderer in response to our own input (e.g. a ``keydown``
# listener entering ``while(true)``) passes the pre-input liveness probe
# and then blocks the input call forever; a watchdog kills Chromium at
# this deadline so the pending call raises instead of hanging the task.
_INPUT_WATCHDOG_SECS = _PAGE_READ_TIMEOUT_MS / 1000 + 5.0

# How long the browser gets to say which tabs a page has opened
# (``WebUseTool._popups``): it is asked before each click and key press,
# and while a tab that one of them opened is waited for.  Far more than
# the round trip it takes, so that the question ends no browser that
# the action itself would have let live: a driver that takes no
# cancelled call back is killed a round trip after the call's deadline
# (:func:`_cdp_call`), and that is the input watchdog's own deadline
# then, not the six seconds of a plain round trip.
_POPUPS_TIMEOUT_SECS = _INPUT_WATCHDOG_SECS - _CDP_CALL_TIMEOUT_SECS

# How long after the input watchdog's deadline the Node driver is killed as
# well.  The watchdog's recovery ends the pending call only through a
# driver that still reports it: Chromium's exit (SIGTERM, then SIGKILL two
# seconds later) or a Browser-tab page the daemon stopped or closed (12 s
# of timed steps once it holds its launch lock).  A stalled driver
# reports neither.
_INPUT_DRIVER_GRACE_SECS = 15.0

# How long a Browser-tab page whose hung script was stopped gets before it
# is asked whether it answers.  A task the stopped handler had queued is
# due at once: a read sent sooner could be answered just before that task
# hangs the page again.
_STOPPED_SCRIPT_SETTLE_MS = 300

# The driver's deadlines for an action (click, hover, screenshot) and for
# a browser launch or connect: Playwright's defaults, passed with each
# request so that the deadline ``WebUseTool._driver_call`` keeps on this
# side is the same number.
_ACTION_TIMEOUT_MS = 30000
_LAUNCH_TIMEOUT_MS = 180000

# Longest wait for another kiss process to finish its browser launch under
# ``<profile>.lock`` (``WebUseTool._profile_lock``).  A legitimate holder
# keeps it for one launch: Playwright's 30 s launch deadline, up to three
# 3 s pid-capture round trips and the cleanup of stale ``_N`` profiles.
# A bounded wait polls the lock in Python instead of blocking in one
# kernel ``flock`` call, so a Stop reaches the task thread within 50 ms
# while a holder wedged inside Playwright keeps the file.
_PROFILE_LOCK_TIMEOUT_SECS = 120.0

# Deadline for the one-time ``playwright install chromium`` download.
_CHROMIUM_INSTALL_SECS = 900.0

# What a step that needs a browser is told once the interpreter's exit has
# closed the tool (:meth:`WebUseTool.close`).
_EXITING = "the interpreter is exiting: no browser is opened"

# How many times ``go_to_url`` issues a navigation that Chromium aborted with
# ``net::ERR_NETWORK_CHANGED`` (a host interface came or went mid-request).
_NETWORK_CHANGE_ATTEMPTS = 3

# How long a challenge widget (Turnstile's "Verify you are human" box,
# HUMAN's "Press & Hold" bar) must have been showing before it is pressed:
# a person's reading/reaction time, during which the pointer keeps drifting.
_WIDGET_REACTION_SECS = 1.2

# How long the press-and-hold bar must stay showing after a hold before it
# is held again (HUMAN's two-step variant).  A cleared bar says
# "completed, please wait" and reloads the page about 2 s after release;
# a second hold inside that window threw away a fiverr pass.  A person
# watches what happens first.
_WIDGET_RETRY_SECS = 5.0

# How long a site's front page is looked at before the wanted page is
# opened again (:meth:`WebUseTool._start_over`): a person arriving reads
# it first, and HUMAN's script rates the browser meanwhile (3 s were
# enough on walmart.com).
_FRONT_PAGE_READ_SECS = (3.0, 4.5)
# How often a page is opened again from the front page while the check
# keeps coming back after a front page that loaded: a second time costs
# about 9 s, the two holds that follow 40 s (and walmart.com accepted no
# hold in that state on 22 Nov 2026).
_START_OVER_TRIES = 2

# DevTools-grade observation (evaluate_script, list_console_messages,
# list_network_requests, wait_for): per-page ring buffers so a chatty page
# (an analytics beacon loop, a logging SPA) cannot grow memory without
# bound, and per-entry caps so one huge message or URL cannot blow up a
# tool result.
_CONSOLE_LOG_LIMIT = 200
_NETWORK_LOG_LIMIT = 300
_MESSAGE_TEXT_MAX = 500
_URL_TEXT_MAX = 300

# Caps for the results of evaluate_script, for wait_for's timeout and for
# scroll's step count: an agent must not be able to turn one tool call
# into an unbounded read or an unbounded block of the task thread.
_EVAL_RESULT_MAX_CHARS = 20000
_WAIT_FOR_MAX_SECS = 120.0
_SCROLL_MAX_STEPS = 50


def _abort_route(route: Any) -> None:
    """Abort a Playwright route request (used to block accounts.google.com)."""
    route.abort()


def _get_frontmost_app() -> str | None:
    """Return the name of the frontmost macOS application, or None on failure."""
    if sys.platform != "darwin":
        return None
    try:
        r = subprocess.run(
            [
                "osascript",
                "-e",
                'tell application "System Events" to get name of first '
                "application process whose frontmost is true",
            ],
            capture_output=True,
            text=True,
            timeout=3,
        )
        return r.stdout.strip() or None
    except Exception:
        return None


def _activate_app(name: str | None) -> None:
    """Bring *name* to the foreground on macOS. No-op if name is None or non-macOS."""
    if not name or sys.platform != "darwin":
        return
    try:
        subprocess.run(
            ["osascript", "-e", f'tell application "{name}" to activate'],
            capture_output=True,
            text=True,
            timeout=3,
        )
    except Exception:
        pass


INTERACTIVE_ROLES = {
    "link",
    "button",
    "textbox",
    "searchbox",
    "combobox",
    "checkbox",
    "radio",
    "switch",
    "slider",
    "spinbutton",
    "tab",
    "menuitem",
    "menuitemcheckbox",
    "menuitemradio",
    "option",
    "treeitem",
}

# The interactive roles ARIA names by what they contain.  What the others
# contain is their value: a text field's text, a list box's options.
_NAMED_BY_CONTENT = INTERACTIVE_ROLES - {"textbox", "searchbox", "combobox", "slider", "spinbutton"}
# The roles whose content is part of the name of such an element around
# them (the others, a figure or a group, keep theirs to themselves), as
# Playwright computes names (``allowsNameFromContent`` of its roleUtils),
# with the two an AI-mode snapshot has for text and for a plain container.
_NAMING_ROLES = frozenset(
    "text generic button cell checkbox columnheader gridcell heading link menuitem"
    " menuitemcheckbox menuitemradio option radio row rowheader switch tab tooltip treeitem"
    " caption code contentinfo definition deletion emphasis insertion list listitem mark"
    " paragraph region rowgroup strong subscript superscript table term time".split()
)

# One line of Playwright's ``mode="ai"`` ARIA snapshot: its indentation,
# the quote YAML puts around a key that needs one, the node's role
# (``/url`` on the line of a property of the node above), its accessible
# name (a JSON string, or bare when it starts and ends with a slash), its
# bracketed attributes and, after a colon, its text.  A bare colon ends
# the line of a node whose children follow.
_SNAPSHOT_LINE_RE = re.compile(
    r"""^( *)- ('?)(/?\w+)( (?:"(?:[^"\\]|\\.)*"|/(?:.*?/)?))?((?: \[[^\]]*\])*)\2(:(?: .*)?)?$""",
    re.MULTILINE,
)
_NAME_UNESCAPE_RE = re.compile(r'\\(["\\])')
# What makes YAML, and so Playwright, put a node's key in single quotes.
_QUOTED_KEY_RE = re.compile(r":\s|\s#|[{}`]")

# The reference such a snapshot gives an element among its attributes:
# ``aria-ref=<ref>`` selects that very DOM node, or nothing once the node
# has left the page.
_REF_RE = re.compile(r" \[ref=(\w+)\]")
# The attributes only such a snapshot has.
_AI_ATTRS_RE = re.compile(r" \[(?:ref=\w+|cursor=pointer|active|aria-hidden)\]")

# How long a read of the tree waits for the page's iframes: the AI-mode
# snapshot reads them too and, when this runs out, returns without the
# ones that have not answered.  A page that is itself busy by then is
# given the usual ``_PAGE_READ_TIMEOUT_MS`` (``WebUseTool._aria_snapshot``).
_FRAMES_TIMEOUT_MS = 2000

# What the agent is told to do about an element id it can no longer use.
_READ_AGAIN = "Call get_page_content() to read the page again and use the IDs it shows."

_SCROLL_DELTA = {"down": (0, 300), "up": (0, -300), "right": (300, 0), "left": (-300, 0)}

# Scroll by (dx, dy) what a wheel turned at (x, y) scrolls: the nearest
# box around the point that scrolls that way and has room left, else the
# page.  For a point over an iframe whose renderer does not answer, where
# the wheel itself is held as the pointer was (``WebUseTool.scroll``).
# The boxes around the point are those of the innermost element there
# that the page's script reaches, in open shadow trees and in frames of
# the page's own site as well (drawn at whatever scale), where the
# documents scroll too.  As for a wheel, a box or a document that hides
# what it does not show (``overflow: hidden``) is passed over, and one
# that keeps its scrolling to itself (``overscroll-behavior``) ends the
# search, scrolled or not.  The boxes are taken from the element tree:
# one that is laid out against a box further out (``position: fixed`` in
# a box that scrolls) is still looked for in the boxes it is written in.
# Each is scrolled by the delta in its own pixels, which is not what a
# wheel turns a zoomed one by.
_SCROLL_AT_POINT_JS = """([x, y, dx, dy]) => {
  const [flow, chain] = dy
    ? ["overflowY", "overscrollBehaviorY"] : ["overflowX", "overscrollBehaviorX"];
  const inside = (el) => {
    if (el.shadowRoot) return el.shadowRoot.elementFromPoint(x, y);
    const doc = el.contentDocument;
    if (!doc) return null;
    const box = el.getBoundingClientRect();
    const style = el.ownerDocument.defaultView.getComputedStyle(el);
    // A frame's document is measured in the frame's own pixels, drawn at any scale.
    x = (x - box.left) / (box.width / el.offsetWidth || 1);
    y = (y - box.top) / (box.height / el.offsetHeight || 1);
    x -= el.clientLeft + parseFloat(style.paddingLeft);
    y -= el.clientTop + parseFloat(style.paddingTop);
    // No element is at the frame's own scroll bar, where a wheel scrolls the frame's document.
    const {innerWidth, innerHeight} = doc.defaultView;
    const shown = x >= 0 && y >= 0 && x < innerWidth && y < innerHeight;
    return doc.elementFromPoint(x, y) || (shown ? doc.documentElement : null);
  };
  const moved = (target, at) => {
    const before = at();
    target.scrollBy({left: dx, top: dy, behavior: "instant"});
    return at().some((offset, axis) => offset !== before[axis]);
  };
  let el = document.elementFromPoint(x, y) || document.documentElement;
  for (let inner; el && (inner = inside(el)) && inner !== el; el = inner);
  while (el) {
    const doc = el.ownerDocument, view = doc.defaultView, root = doc.documentElement;
    const style = (of) => view.getComputedStyle(of);
    const contained = (of) => {
      const {contain, contentVisibility = "visible", containerType = "normal"} = style(of);
      // A container that answers scroll-state queries only keeps nothing to itself.
      return contain !== "none" || contentVisibility !== "visible"
        || !/^(normal|scroll-state)$/.test(containerType);
    };
    // The window scrolls as the root element says, or as the body does for a root that says
    // nothing either way, unless one of the two is contained: the body then scrolls itself.
    const {overflowX, overflowY} = style(root);
    const body = doc.body && doc.body.localName === "body" ? doc.body : null;
    const shown = body && overflowX === "visible" && overflowY === "visible"
      && !contained(root) && !contained(body) ? body : root;
    if (el !== root && el !== shown) {
      const {display, [flow]: overflow, [chain]: kept} = style(el);
      if (/auto|scroll/.test(overflow) && moved(el, () => [el.scrollLeft, el.scrollTop])) break;
      // Scrolling is kept by a box that scrolls, not by a wrapper that has no such box.
      const boxed = !/^(contents|inline|table-(row|header|footer).*)$/.test(display);
      if (boxed && !/visible|clip/.test(overflow) && kept !== "auto") break;
    }
    const outer = el.assignedSlot || el.parentElement || el.getRootNode().host;
    if (outer) {
      el = outer;
      continue;
    }
    if (!/hidden|clip/.test(style(shown)[flow]) && moved(view, () => [view.scrollX, view.scrollY]))
      break;
    if (style(root)[chain] !== "auto") break;
    el = view.frameElement;
  }
  return [true];
}"""


_CLOSE_WATCHDOG_SECS = 15.0
# How long a new driver may take to answer its handshake before it is
# killed: ``start()`` returns only once it has.
_DRIVER_START_SECS = 30.0
# How long ``playwright.stop()`` may run before the driver is killed: the
# stop waits for the driver's stdout to close, which a driver that no
# longer drains its pipe (suspended, wedged) never does.
_DRIVER_STOP_SECS = 5.0
# How long a killed Playwright driver is given to exit so it can be reaped.
_DRIVER_REAP_SECS = 5.0
# The drivers this process killed on Windows (:func:`_kill_with_descendants`):
# dead at once, before a call has run their event loop to see them exit.
_KILLED_DRIVERS: weakref.WeakSet[Any] = weakref.WeakSet()
# How long the files of the browser a close has ended may stay in use on
# Windows before its throwaway profile is left behind (:func:`_rmtree_when_free`).
_PROFILE_FREE_SECS = 5.0


def _rmtree_when_free(path: str, wait: float) -> None:
    """``shutil.rmtree(path)``, tried again on Windows for *wait* seconds while a file is in use.

    Windows deletes no file that a process has open, and the processes
    of a killed browser close theirs as they end: after the kill has
    returned, and after the browser reads as gone (:func:`_wait_pid_exit`
    reads its exit code, which is set first).  A removal right after
    the kill failed on the first such file, and the throwaway profile
    of a tool closed that way stayed on the disk.

    A name does not say what it names a moment later: while a removal
    waits, what is left of the directory can be removed by another and
    its name given to a new profile.  Each try is therefore made only
    while *path* is still the directory the removal began with (the
    same file of the same volume); once it is not, that directory is
    gone, and the removal ends as it does for a path that is not there.
    The look and the try are two steps: a directory that takes the
    place between them is not seen.

    Which directory that is, is read once, before the first try.  Where
    it cannot be read (the look fails, or the filesystem gives its
    files no number to tell them apart by), nothing is removed and
    nothing is tried again: a later look would go by whatever has the
    name by then.

    Args:
        path: Directory to delete.
        wait: Seconds the removal is tried again for, on Windows.

    Raises:
        FileNotFoundError: *path* is not there or, after a try that
            failed, is no longer the directory the removal began with.
        OSError: The directory *path* names could not be told at the
            start; else what ``shutil.rmtree`` raised, on Windows what
            it still raised once *wait* seconds had passed.
    """
    began_with = os.lstat(path)
    if not began_with.st_ino:  # pragma: no cover — no filesystem of the tests is without file ids
        raise OSError(f"{path} has no file id to be told by: it is not removed")
    deadline = time.monotonic() + wait
    while True:
        try:
            found = os.lstat(path)
            if not os.path.samestat(found, began_with):  # pragma: no cover — Windows-only
                raise FileNotFoundError(f"{path} is no longer the directory being removed")
            shutil.rmtree(path)
            return
        except FileNotFoundError:
            raise
        except OSError:  # pragma: no cover — Windows-only; elsewhere permissions/filesystem races
            if not IS_WINDOWS or time.monotonic() >= deadline:
                raise
            time.sleep(0.05)  # in use still: the process that has it open is ending


def _wait_pid_exit(pid: int, timeout: float) -> bool:
    """Poll until *pid* exits, returning True if it died within *timeout*.

    Args:
        pid: Process id to wait for.
        timeout: Maximum seconds to wait.

    Returns:
        True iff the process no longer exists.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _pid_alive(pid):
            return True
        time.sleep(0.05)
    return not _pid_alive(pid)  # pragma: no cover — timing-dependent


def _unwatched(send: Callable[..., Any], *args: Any) -> Any:
    """Send at once: the ``act`` of a caller that is no watchdog (see :class:`_Watchdog`)."""
    return send(*args)


def _send_signal(pidfd: int, pinned: int | None, pid: int, sig: int) -> bool:
    """Send *sig* through *pidfd*, or to the bare *pid* where there is none; True once sent.

    With a :func:`pin_process` handle *pinned* (Windows) the process's
    descendants are ended in the same step, even when the signal finds
    it already gone: the kill ends the operation the watchdog guards,
    so a later step would no longer be allowed to run.
    """
    try:
        if pidfd >= 0 and sys.platform == "linux":
            signal.pidfd_send_signal(pidfd, sig)
        else:
            os.kill(pid, sig)
    finally:
        if pinned is not None:  # pragma: no cover — Windows-only
            end_pinned_descendants(pinned)
    return True


def _terminate_pid_escalating(
    pid: int, identity: str | None, act: Callable[..., Any] = _unwatched
) -> None:
    """Kill *pid* with SIGTERM then SIGKILL, verifying identity before EACH signal.

    Fails closed: signals are sent only when the process's current
    identity fingerprint is readable and equal to the one recorded at
    capture time.  This refuses recycled PIDs (the browser exited and the
    OS reassigned its PID — possibly between SIGTERM and SIGKILL) and
    unverifiable targets — killing an unrelated process would be far
    worse than leaking a browser.  Where the kernel has pidfds (Linux)
    the signals go through one opened before the first check: it names
    the process that was verified and no later holder of its pid, which
    closes the window between a check and its signal (the browser is
    the driver's child, reaped by it the moment it exits, and the
    identity read runs ``ps`` in between).  On Windows a handle opened
    the same way (:func:`pin_process`) keeps the pid from being reused,
    and once the browser is verified and killed its descendants are
    ended too: Windows ends no child with its parent, and a killed
    Chromium left its renderer, GPU and utility processes running.
    Elsewhere the bare pid is signalled.

    The line that refuses a process says what the recorded one and
    the one now there were started with, for the owner.  That holds
    the path of the browser's profile, so for a guest's browser the
    line says no more than that the two differ
    (:func:`kiss.core.user_context.log_value`): the caller runs for
    the user whom the browser was started for.

    Args:
        pid: Process id to terminate.
        identity: Identity string recorded when the PID was captured.
        act: A watchdog's :meth:`_Watchdog.act`: each signal goes through
            it, and none is sent once the watchdog's operation has ended.
    """
    pidfd = -1
    pidfd_open = getattr(os, "pidfd_open", None)
    if pidfd_open is not None:
        try:
            pidfd = pidfd_open(pid)
        except ProcessLookupError:
            return
        except OSError:  # pragma: no cover — a kernel or seccomp profile without pidfd_open
            logger.debug("pidfd_open(%d) failed; signalling the pid instead", pid, exc_info=True)
    pinned = pin_process(pid)
    try:
        for sig in (signal.SIGTERM, SIGKILL):
            if not _pid_alive(pid):
                return
            current = _process_identity(pid)
            if current is None:
                return
            if identity is None or current != identity:
                logger.warning(
                    "Refusing to kill pid %d: cannot verify it is our browser "
                    "(recorded=%r, current=%r)",
                    pid,
                    user_context.log_value(identity),
                    user_context.log_value(current),
                )
                return
            logger.warning("Killing leaked Chromium (pid %d) with signal %d", pid, sig)
            try:
                if not act(_send_signal, pidfd, pinned, pid, sig):
                    return  # the watchdog's operation has ended: the browser is the next call's
            except OSError:  # died between the check and the signal
                return
            if _wait_pid_exit(pid, 2.0):
                return
        logger.error(  # pragma: no cover — SIGKILL cannot be ignored
            "Chromium (pid %d) could not be killed",
            pid,
        )
    finally:
        if pidfd >= 0:
            os.close(pidfd)
        if pinned is not None:  # pragma: no cover — Windows-only
            unpin_process(pinned)


def _killable_live_pid(pid: int | None) -> TypeGuard[int]:
    """Return whether *pid* names a live process a watchdog may target.

    The shared arming guard of the graceful-close watchdog
    (:meth:`WebUseTool._close_browser_only`) and the raw-input watchdog
    (:meth:`WebUseTool._input_hang_watchdog`); the two previously
    duplicated it inverted, a drift hazard for a predicate whose
    failure mode is signalling the wrong process.  Refuses ``None``
    and non-positive pids (``0``/negatives address process groups) and
    this process's own pid, and requires the process to still exist.

    Args:
        pid: The recorded browser pid, or ``None`` when none was
            captured.

    Returns:
        True when a watchdog may be armed against *pid* (narrowing it to
        ``int`` for the caller).
    """
    return pid is not None and pid > 0 and pid != os.getpid() and _pid_alive(pid)


def _watchdog_kill(
    pid: int,
    identity: str | None,
    operation: str = "graceful browser close",
    deadline_secs: float = _CLOSE_WATCHDOG_SECS,
    *,
    act: Callable[..., Any] = _unwatched,
) -> None:
    """Watchdog timer body: kill a Chromium whose driver call hung.

    Killing the browser process also unwedges the hung driver call (the
    driver observes the browser exit and completes/raises the call).

    Args:
        pid: Browser process id recorded at launch.
        identity: Identity string recorded at PID capture time.
        operation: Human-readable name of the hung operation, for the log.
        deadline_secs: The deadline that expired, for the log.
        act: The watchdog's :meth:`_Watchdog.act`, for the signals.
    """
    logger.warning(
        "%s is hung after %.0fs; killing Chromium (pid %d) directly",
        operation,
        deadline_secs,
        pid,
    )
    _terminate_pid_escalating(pid, identity, act)


def _watchdog_kill_as(
    user: user_context.UserContext | None, *args: Any, act: Callable[..., Any] = _unwatched
) -> None:
    """Watchdog timer body: :func:`_watchdog_kill` with *args*, run for *user*.

    The thread of a timer runs for whoever started it, which need not
    be the user of the tool (the daemon closes a guest's browser, and
    every browser when the process exits), and the kill logs what a
    guest's browser was started with for nobody but the owner
    (:func:`_terminate_pid_escalating`).

    Args:
        user: The user whom the browser was started for; ``None`` for the owner.
        *args: The arguments of :func:`_watchdog_kill` before ``act``.
        act: The watchdog's :meth:`_Watchdog.act`, for the signals.
    """
    with user_context.use(user):
        _watchdog_kill(*args, act=act)


def _driver_is_dead(playwright: Any) -> bool:
    """Return True iff the driver process behind a sync *playwright* has gone.

    The Node driver can crash under the tool (an internal assertion in
    its CDP session on a crashed renderer has been seen).  The sync API
    fails the first call after that (its request dies with the closed
    pipe) and, unguarded, hangs every later one for good -- the
    watchdog's kill of Chromium unwedges nothing since no driver observes
    it.  :mod:`web_stealth` turns those hangs into errors; this check is
    what lets the tool *recover*: the page's and context's local state
    (``is_closed()``, ``pages``) never learns of the exit, so without it
    every later call would fail the same way instead of relaunching.
    The transport records the failure in ``on_error_future`` (also set
    when the driver's stdout closes), and its subprocess has a return
    code once reaped; both are updated only by a call that runs the
    loop, so a death while idle is noticed by the first call after it.
    The driver is as good as dead, too, once its event loop no longer
    runs on the calling thread, under a live process.  A Stop raised in
    the loop's frames ends the loop: the sync API (1.64) throws it into
    the call and would run the loop again for the next one, on whatever
    the Stop left of it -- a navigation still under way, or a pipe
    reader whose wakeup went with the Stop, which no later call and no
    watchdog's kill would ever get an answer from.  And a call from
    another thread (an ``atexit`` hook's or an asyncio owner's close of
    a tool a worker started) cannot switch to the loop's greenlet, but
    is left with that loop as its thread's running loop: the owner's
    own loop then fails every task it steps.  A greenlet whose thread
    has exited is dead, so a thread id used again names no loop here.

    On Windows a driver this process killed is dead whatever its loop
    has seen.  Its browser is ended before it
    (:func:`_kill_with_descendants`), and the driver may answer the
    call the kill is to end with the browser's death first: that call
    is back before the loop has seen the driver go, and the next one
    launched its browser on the dying driver.
    """
    try:
        connection = playwright._impl_obj._connection
        transport = connection._transport
        loop_thread = connection._loop._thread_id
    except AttributeError:
        return False
    if connection._dispatcher_fiber.dead or loop_thread != threading.get_ident():
        return True
    future = getattr(transport, "on_error_future", None)
    if future is not None and future.done():
        return True
    proc = getattr(transport, "_proc", None)
    return proc is not None and (proc.returncode is not None or proc in _KILLED_DRIVERS)


def _kill_with_descendants(proc: Any) -> None:  # pragma: no cover — Windows-only
    """Kill the Node driver *proc* and the processes it started (Windows).

    Windows ends no child with its parent.  A Chromium the driver
    launched does exit when the driver's pipe closes, but a renderer
    that is busy then (the wedged page a watchdog is here for) never
    learns of it and spins on a core until the machine restarts.  The
    descendants are ended first, while the browser still hangs off the
    live driver and its own children can be found through it.  The
    driver is recorded as killed (:data:`_KILLED_DRIVERS`), for
    :func:`_driver_is_dead`.

    Args:
        proc: The driver's asyncio subprocess.
    """
    pinned = pin_process(proc.pid)
    try:
        if pinned is not None:
            try:
                end_pinned_descendants(pinned)
            finally:
                unpin_process(pinned)
    finally:
        proc.kill()
        _KILLED_DRIVERS.add(proc)


def _kill_driver_process(playwright: Any, act: Callable[..., Any] = _unwatched) -> int | None:
    """Send SIGKILL to the Node driver behind a sync *playwright*; return the pid to reap.

    The driver is this process's child and is signalled only while it
    is still an unreaped one (:func:`kiss.core.processes.signal_unreaped_child`):
    asyncio's ``Process.kill`` signals the bare pid, which, once the
    loop's child watcher has reaped the driver, may belong to another
    process.  On Windows the kill goes through the process handle, takes
    the driver's descendants with it (:func:`_kill_with_descendants`) and
    there is nothing to reap.  A watchdog sends the signal through its
    *act* (:meth:`_Watchdog.act`): not at all once its operation ended.

    Returns:
        The driver's pid while it is this process's unreaped child
        (signalled now, or exited already), else None: reaped, Windows,
        or another Playwright layout.
    """
    try:
        proc = playwright._impl_obj._connection._transport._proc
    except AttributeError:  # another Playwright layout
        logger.debug("Could not find the Playwright driver", exc_info=True)
        return None
    pid = int(proc.pid)
    if proc.returncode is not None:
        return None
    if IS_WINDOWS:  # pragma: no cover — Windows-only branch
        act(_kill_with_descendants, proc)
        return None
    try:
        return pid if act(signal_unreaped_child, pid, SIGKILL) else None
    except OSError:  # no descriptor for the pidfd: the driver stays rather than a stranger risked
        logger.warning("Could not kill the Playwright driver (pid %d)", pid, exc_info=True)
        return None


def _kill_driver(
    playwright: Any,
    deadline_secs: float,
    operation: str = "Raw input to the attached Chrome",
    act: Callable[..., Any] = _unwatched,
) -> None:
    """Watchdog timer body: kill the Node driver whose call hung.

    Armed around raw input to an attached Chrome (the browser is the
    user's own, which is never signalled), around raw input to a
    launched browser whose pid could not be captured, and around
    ``playwright.stop()`` (:func:`_stop_playwright`).  The driver's exit
    fails the blocked call instead (its request dies with the driver's
    pipe), and :func:`_driver_is_dead` lets the next call discard the
    driver and relaunch, or say how to reconnect; a Chromium the driver
    launched exits with it (its remote-debugging pipe closes; on Windows
    it and its renderers are ended, :func:`_kill_with_descendants`).  It
    is also the deadline of a navigation and the failsafe of raw input.

    Args:
        playwright: The sync Playwright whose driver to kill.
        deadline_secs: The deadline that expired, for the log.
        operation: Human-readable name of the hung operation, for the log.
        act: The watchdog's :meth:`_Watchdog.act`, for the signal.
    """
    logger.warning(
        "%s is hung after %.0fs; killing the Playwright driver", operation, deadline_secs
    )
    _kill_driver_process(playwright, act)


def _driver_spawned(starting: Any) -> bool:
    """Whether the start that *starting* stands for has kept the driver it spawned."""
    try:
        return starting._impl_obj._connection._transport._proc is not None
    except AttributeError:  # not yet, or another Playwright layout
        return False


def _kill_starting_driver(starting: Any, deadline_secs: float, act: Callable[..., Any]) -> None:
    """Watchdog timer body of a start: kill the driver that has not answered, once there is one.

    The start keeps the process it spawns only when the spawn has
    returned, which a machine short of memory or processes holds back
    past the deadline: a driver kept after it, and silent, would be
    waited for with no watchdog left.  So the kill waits for the driver
    for as long as the start goes on.

    Args:
        starting: Stands for the Playwright object the start has not
            returned (:func:`_end_start`).
        deadline_secs: The deadline that expired, for the log.
        act: The watchdog's :meth:`_Watchdog.act`, which answers None
            once the start has ended.
    """
    while (spawned := act(_driver_spawned, starting)) is False:
        time.sleep(0.05)
    if spawned:
        _kill_driver(starting, deadline_secs, "Starting the Playwright driver", act)


def _stop_loop(loop: asyncio.AbstractEventLoop) -> None:
    """Ask *loop* to stop from another thread, unless it has been closed meanwhile."""
    with suppress(RuntimeError):  # closed by the stop as it returned
        loop.call_soon_threadsafe(loop.stop)


def _kill_stopping_driver(playwright: Any, deadline_secs: float, act: Callable[..., Any]) -> None:
    """Watchdog timer body of a stop: kill the driver, then end the stop's wait if the kill did not.

    ``stop()`` waits on the event loop for the driver's transport to see
    the pipe close, which the kill makes it do.  A Stop that landed as
    the loop ran the handle waking the transport's reader (the loop
    ended with that wakeup) left the reader suspended for good:
    nothing sees the pipe close, and the wait would never end.  The loop
    is stopped once the kill has had :data:`_DRIVER_REAP_SECS` to end
    the stop; ``stop()`` then fails, and :func:`_stop_playwright` reaps
    the driver and closes the loop.

    Args:
        playwright: The sync Playwright being stopped.
        deadline_secs: The deadline that expired, for the log.
        act: The watchdog's :meth:`_Watchdog.act`, which answers None
            once the stop has ended.
    """
    _kill_driver(playwright, deadline_secs, "Stopping the Playwright driver", act)
    deadline = time.monotonic() + _DRIVER_REAP_SECS
    while (now := act(time.monotonic)) is not None and now < deadline:
        time.sleep(0.05)
    with suppress(AttributeError):  # another Playwright layout
        act(_stop_loop, playwright._impl_obj._connection._loop)


def _forget_finished_operations(loop: Any) -> bool:  # pragma: no cover — Windows-only
    """Have the proactor of *loop* forget its overlapped operations that are over (Windows).

    The close of a proactor waits until the completion port has
    reported every operation it registered.  A Stop raised in the
    loop's select as ``GetQueuedCompletionStatus`` returned took the
    report that call returned with it (the read of the driver's pipe:
    its answer is what ended the wait), and the port reports nothing
    twice: the close of the stopped loop waited for good.  An operation
    that is over has nothing left for the close to wait for, reported
    or not, and is unregistered, as asyncio unregisters the read of its
    own self-pipe when a run ends.  One still under way is left to the
    close, which cancels it and waits for its report; so are the waits
    on a handle, which the close takes back from the system first.
    asyncio's selector loop has no proactor, and its close waits for
    nothing: it alone is passed over, by its class and no other.

    asyncio has no public way to say this.  The proactor is reached by
    names of its own, as CPython 3.15 has them: ``_proactor``, its
    ``_cache`` of ``(future, overlapped, object, callback)`` entries,
    ``_OverlappedFuture``, ``pending``, ``_unregister`` and ``_poll``.
    A loop that lacks one of them (one with no proactor, of whatever
    kind, among them), or keeps its entries in another shape, is asked
    nothing further, and nothing is raised.  ``_unregister`` is asked
    for before the entries are read: a proactor that has no operation
    to forget, and nothing to call by that name, is not laid out as
    above either.

    Args:
        loop: The event loop about to be closed, which is not running.

    Returns:
        True for asyncio's selector loop, and for a loop whose proactor
        is laid out as above and has forgotten its operations that are
        over.  False for every other loop: nothing tells what its close
        waits for, and it may wait for good.
    """
    if type(loop) is asyncio.SelectorEventLoop:
        return True
    try:
        proactor = loop._proactor
        if not callable(proactor._unregister):
            return False
        overlapped_future = asyncio.windows_events._OverlappedFuture  # type: ignore[attr-defined]
        for future, overlapped, _obj, _callback in proactor._cache.values():
            if isinstance(future, overlapped_future) and not overlapped.pending:
                proactor._unregister(overlapped)
        proactor._poll(0)
    except (AttributeError, TypeError, ValueError):
        return False
    return True


def _close_loop(loop: asyncio.AbstractEventLoop) -> None:
    """Close *loop*, the driver's, which an interrupt may have ended in its select.

    On Windows the operations of the loop that are over are forgotten
    first (:func:`_forget_finished_operations`).  Where the loop is not
    laid out as that needs, nothing tells whether the close would end,
    and one that does not end holds the tool for good: the loop is left
    open instead.  The collector closes an open loop it frees, and so
    does the interpreter as it exits, with the same wait; the loop is
    therefore given a reference that is never returned, and is never
    freed.  That costs its memory and its handles (the completion port
    and the self-pipe among them) until the process ends, once for each
    driver stopped this way, and nothing waits.
    """
    if IS_WINDOWS and not _forget_finished_operations(loop):  # pragma: no cover — Windows-only
        logger.warning(
            "The event loop of a stopped Playwright driver is neither asyncio's selector loop "
            "nor a proactor loop laid out as expected: it is left open"
        )
        ctypes.pythonapi["Py_IncRef"](ctypes.py_object(loop))
        return
    loop.close()


def _close_stopped_loop(playwright: Any) -> None:
    """Close the event loop of a sync *playwright* whose ``stop()`` failed on its own thread.

    As ``stop()`` would have once the driver was gone: the requests
    still waiting for an answer fail, the tasks are cancelled and the
    loop closed.  The loop is not run again: the caller may be on
    another thread, inside a loop of its own (an asyncio owner's close).
    A loop still running in its thread's dispatcher greenlet is left
    alone.

    Args:
        playwright: The sync Playwright whose stop failed.
    """
    try:
        connection = playwright._impl_obj._connection
        loop = connection._loop
    except AttributeError:  # another Playwright layout
        return
    if loop.is_running() or loop.is_closed():
        return
    connection.cleanup()
    for task in asyncio.all_tasks(loop):
        task.cancel()
    _close_loop(loop)


def _stop_playwright(playwright: Any) -> None:
    """Stop a sync *playwright*; kill and reap its Node driver when ``stop()`` cannot run.

    ``stop()`` runs only on the thread that started Playwright: from any
    other (the atexit hook, or the daemon's close, of a tool created on
    a pool worker) it raises ``greenlet.error``, and its request never
    reaches the driver -- closing the driver's stdin is left to the event
    loop, which no longer turns.  Each such close left a ``node
    run-driver`` process alive until the daemon exited.  The driver is
    killed here instead and reaped (the loop's child watcher never runs
    again either, so a zombie would stay); the Chromium it launched is
    the caller's business (:meth:`WebUseTool._kill_browser_process`).
    On its own thread ``stop()`` waits for the driver's stdout to close,
    which a driver that no longer drains its pipe never does: a watchdog
    kills it after :data:`_DRIVER_STOP_SECS`, and the loop then sees the
    pipe close and reaps it -- or, when nothing on the loop is left to
    see it, the watchdog stops the loop (:func:`_kill_stopping_driver`)
    and the loop is closed here.

    Args:
        playwright: The sync Playwright to stop.
    """
    watchdog = _Watchdog(
        _DRIVER_STOP_SECS, _kill_stopping_driver, args=(playwright, _DRIVER_STOP_SECS)
    )
    try:
        _under_timer(watchdog, playwright.stop)
    except Exception:  # noqa: BLE001 - greenlet.error off the starting thread, or a stopped loop
        logger.warning("Stopping the Playwright driver failed; killing it", exc_info=True)
        _end_driver(playwright)
        _close_stopped_loop(playwright)


def _end_driver(playwright: Any) -> None:
    """Kill the Node driver behind *playwright* and reap it, as nothing else will."""
    pid = _kill_driver_process(playwright)
    if pid is None:
        return
    deadline = time.monotonic() + _DRIVER_REAP_SECS
    while time.monotonic() < deadline:
        try:
            if os.waitpid(pid, os.WNOHANG)[0] == pid:
                return
        except ChildProcessError:  # reaped by the loop's child watcher after all
            return
        time.sleep(0.05)
    logger.warning("Killed Playwright driver (pid %d) did not exit", pid)


def end_driver_and_browser(playwright: Any, browser: tuple[int, str | None] | None) -> None:
    """Kill the Node driver behind *playwright* and see to it that the browser it launched is gone.

    For a driver whose ``stop()`` is overdue (the daemon's Browser tab
    service, ``kiss.server.browser_tab``, whose loop reaps the driver).
    The browser exits when the pipe to its driver closes; one that
    does not within two seconds answers nothing either and is killed
    by its pid, after the identity check of
    :func:`_terminate_pid_escalating`.  Blocks for six seconds at most.

    Args:
        playwright: The Playwright whose driver to kill.
        browser: The pid of the browser's main process and its
            ``process_identity`` when the pid was read, or ``None``
            when they are not known: the browser is then left to exit
            with its driver.
    """
    _kill_driver_process(playwright)
    if browser is None:
        return
    pid, identity = browser
    if _killable_live_pid(pid) and not _wait_pid_exit(pid, 2.0):
        logger.warning("Chromium (pid %d) outlived its killed driver", pid)
        _terminate_pid_escalating(pid, identity)


def _keep_spawned_driver(transport: Any, loop: asyncio.AbstractEventLoop) -> None:
    """Have *transport*, whose start on *loop* failed, keep the driver that start spawned.

    The transport keeps the driver's process (``_proc``, where
    :func:`_kill_driver_process` finds it) once the call that spawned
    it has returned to it.  An interrupt raised before that assignment
    (the ``KeyboardInterrupt`` of a ``SIGINT``: a Stop is held back for
    the start, :meth:`WebUseTool._start_playwright`) left a running
    driver that nothing named: no ``close()`` ended it.  The
    start made *loop* itself (one found running is refused before
    there is a transport), so a subprocess on that loop is its driver;
    asyncio keeps no list of a loop's subprocesses, so it is looked
    for among the collector's objects (its child watcher keeps it
    alive) and kept as the spawning call was about to return it.  A
    subprocess asyncio has no pid for is not kept: the interrupt reached
    asyncio as it spawned that driver, and asyncio killed it there.

    Args:
        transport: The Playwright transport of the start that failed.
        loop: The event loop that start made.
    """
    if getattr(transport, "_proc", None) is not None:
        return
    for spawned in gc.get_objects():
        # By its type, not ``isinstance``: that reads ``__class__``, which
        # a proxy among the collector's objects answers with its own code.
        if (
            issubclass(type(spawned), asyncio.SubprocessTransport)
            and getattr(spawned, "_loop", None) is loop
            and spawned.get_pid() is not None
        ):
            transport._proc = asyncio.subprocess.Process(spawned, spawned.get_protocol(), loop)


async def _end_tasks_and_reap(starting: Any, transport: Any) -> None:
    """On the loop of a start that failed: end its tasks, kill its driver, have the loop reap it.

    Every other task of the loop is the start's: Playwright's, and
    asyncio's own while it connects the driver's pipes.  One cancel
    does not end a request of Playwright's: it answers with an abort
    sent to the driver and waits for the reply, which nothing reads any
    more.  The driver is looked for and killed once the tasks have
    ended: a step the interrupt left queued on the loop may be the one
    that spawns it, and asyncio, cancelled in that spawn, checks on the
    driver itself, where one already dead would be reaped behind the
    back of the loop's child watcher.

    The loop is given one turn after the driver's death, in which its
    child watcher reaps the driver and closes its pidfd.  asyncio's own
    ``wait()`` is no use for that: it returns once each of the driver's
    pipes has been connected and closed as well, and a spawn stopped
    midway connects no more of them.  Closing asyncio's transport then
    closes the pipes it has connected, and reaps a driver whose spawn
    was stopped before it had a watcher; the driver's ``Popen`` closes
    the pipes asyncio had not connected.

    Args:
        starting: Stands for the Playwright object the start did not return.
        transport: The Playwright transport of that start.
    """
    this = asyncio.current_task()
    while tasks := asyncio.all_tasks() - {this}:
        for task in tasks:
            task.cancel()
        await asyncio.sleep(0)
    _keep_spawned_driver(transport, asyncio.get_running_loop())
    driver = getattr(transport, "_proc", None)
    if driver is None:
        return
    _kill_driver_process(starting)
    spawn = driver._transport
    popen = spawn.get_extra_info("subprocess")
    while not exited_unreaped(popen):
        await asyncio.sleep(0.01)
    await asyncio.sleep(0.01)
    spawn.close()
    await asyncio.sleep(0)  # the pipes are closed by callbacks
    with popen:
        pass


def _end_start(starting: Any) -> None:
    """End a Playwright start that did not return: its driver, and the event loop it made.

    Stopped once the driver had answered, the start is complete but
    for its return, and its loop still runs under the thread, which
    can start no other Playwright meanwhile: it is stopped as a started
    driver is (:func:`_stop_playwright`).  Stopped sooner, the loop has
    ended its run and nothing would turn it again: it is run until its
    tasks have ended and it has reaped the killed driver
    (:func:`_end_tasks_and_reap`), then closed.  The loop's child
    watcher holds a descriptor on the driver (a pidfd) that only the
    loop's own reap closes: reaped here in the loop's place, the driver
    of each stopped start left one open for the life of the process.  A
    start that failed once its driver had answered or died has stopped
    itself and closed its loop.  A driver that outlives its loop is
    killed and reaped here.

    Args:
        starting: Stands for the Playwright object the start did not
            return: ``_impl_obj`` is its context manager and ``stop``
            that manager's exit.
    """
    manager = starting._impl_obj
    try:
        loop, transport = manager._loop, manager._connection._transport
    except AttributeError:  # refused before it had made them: no driver, no loop of its own
        return
    if loop.is_running():
        _stop_playwright(starting)
    elif not loop.is_closed():
        ending = asyncio.wait_for(_end_tasks_and_reap(starting, transport), _DRIVER_REAP_SECS)
        with suppress(TimeoutError):  # a driver that outlived its kill is reported below
            loop.run_until_complete(ending)
        _close_loop(loop)
    _end_driver(starting)


class _Watchdog(threading.Timer):
    """A timer that acts for one operation, and only until that operation has ended.

    ``cancel()`` does not stop a timer whose thread is already in its
    body, and a recovery handed to the daemon's loop runs later still:
    each used to kill the driver or the browser, or stop the script,
    of whatever ran next.  *recover* therefore gets ``act=`` :meth:`act`
    and sends every signal through it, under the lock :meth:`end`
    takes: nothing is signalled for an operation that has ended.
    Nothing that can block runs under that lock (messages are logged
    outside it), so an operation that has ended waits for a signal
    under way and for nothing else.  ``acted`` tells, once the
    operation has ended, whether a signal was sent for it.
    """

    def __init__(self, secs: float, recover: Callable[..., Any], args: tuple[Any, ...]) -> None:
        super().__init__(secs, recover, args, {"act": self.act})
        self.daemon = True
        self._deciding = threading.Lock()
        self._ended = False
        self.acted = False

    def end(self) -> None:
        """Mark the operation ended, then cancel the timer."""
        with self._deciding:
            self._ended = True
        self.cancel()

    def act(self, send: Callable[..., Any], *args: Any) -> Any:
        """Run ``send(*args)``, which must not block, unless the operation has ended.

        Returns:
            What *send* returned, or None once the operation has ended.
        """
        with self._deciding:
            if self._ended:
                return None
            self.acted = True
            return send(*args)


def _under_timer(timer: _Watchdog, operation: Callable[[], Any]) -> Any:
    """Run *operation* with the watchdog *timer* armed; end it however the operation ends.

    The timer starts inside the ``try`` whose ``finally`` ends it, so
    a Stop (the ``ToolCallInterrupted`` the daemon injects into the task
    thread asynchronously) that lands once the timer's thread exists can
    only unwind through the cancel.  A context manager cannot promise
    that: a Stop raised while its ``__enter__`` returns (inside
    ``Thread.start`` after the thread was started, or at the return
    itself under a tracer) skips ``__exit__``, and the armed watchdog
    then killed the browser or driver of whatever ran next.  One raised
    as the start takes the lock of the thread's event would leave that
    thread blocked for good: it is held back until the start returns.

    Args:
        timer: The watchdog to arm; ended on return (cancelled, and
            refused its signals once it has fired).
        operation: The guarded call.

    Returns:
        *operation*'s result.
    """
    try:
        call_without_injection(timer.start)
        return operation()
    finally:
        timer.end()


def _kill_driver_unless_done(
    done: threading.Event, playwright: Any, deadline_secs: float, operation: str
) -> None:
    """Loop timer body of :func:`_cdp_call`: :func:`_kill_driver`, unless the call is *done*.

    Args:
        done: Set once the guarded call ended, however it ended.
        playwright: The sync Playwright whose driver to kill.
        deadline_secs: The deadline that expired, for the log.
        operation: Human-readable name of the hung operation, for the log.
    """
    if not done.is_set():
        _kill_driver(playwright, deadline_secs, operation)


def _build_bounded(built: list[Any], call: Any, timeout_secs: float) -> None:
    """Complete *built* to *call*'s coroutine and its ``wait_for`` wrapper, in that order.

    The building step of :func:`_cdp_call`, which makes it with the Stop
    held back: each coroutine is in *built* before a Stop can unwind
    past it.

    Args:
        built: The list of the calling :func:`_cdp_call`: empty, or the
            coroutine it was handed already built.
        call: Its *call*, which builds the coroutine of an empty *built*.
        timeout_secs: Its deadline in seconds.
    """
    if not built:
        built.append(call())
    built.append(asyncio.wait_for(built[0], timeout_secs))


def _cdp_call(sync_obj: Any, call: Any, timeout_secs: float = _CDP_CALL_TIMEOUT_SECS) -> Any:
    """Run the Playwright ``_impl`` coroutine *call* builds on the sync API's loop, with a deadline.

    Playwright's sync wrappers run every call through ``SyncBase._sync``,
    whose greenlet dispatcher keeps the event loop turning while the
    caller blocks, so the loop's own timer can cut a call short:
    ``asyncio.wait_for`` cancels the pending request and raises.  The
    sync API has no other deadline for a CDP round trip
    (``BrowserContext.new_cdp_session``, ``CDPSession.send``), and a
    helper thread cannot provide one: sync API objects belong to the
    greenlet of the thread that started Playwright.  Relies on the
    ``_sync`` / ``_impl_obj`` surface shared by Playwright and
    Patchright (verified on Playwright 1.63; the live-browser tests
    exercise it).

    The cancel needs the driver too: the request is aborted by a
    message the driver acknowledges (``Connection._abort`` awaits the
    acknowledgement), so a driver that no longer answers at all would
    hold the cancelled call as it held the call.  A loop timer
    therefore kills the driver a round trip after the deadline
    (:func:`_kill_driver`): its closed pipes fail the call at once, and
    the next tool call discards the dead driver and relaunches
    (:func:`_driver_is_dead`).  The timer's leave to kill is the
    ``done`` event, not its handle: a Stop (the ``ToolCallInterrupted``
    the daemon injects into the task thread) landing as ``call_later``
    returns has registered the timer but not assigned the handle the
    ``finally`` cancels, so the event, set there whatever happened,
    is what makes such a timer inert when the loop next turns
    (:func:`_kill_driver_unless_done`).

    The coroutine is built here, not by the caller: one built before
    the call was left never awaited (a ``RuntimeWarning`` when it was
    collected) by a Stop that landed before the ``try``.  It and its
    ``wait_for`` wrapper are built with the Stop held back
    (:func:`_build_bounded`), and the ``finally`` ends whichever of
    the two never started (:func:`_end_unstarted`).

    A driver that is dead to this thread (:func:`_driver_is_dead`) is
    sent nothing, unless its loop is closed, which rejects the call
    itself.  The call a ``finally`` makes right after a Stop ended the
    loop (the release of a page read's handle, a CDP detach) ran the
    loop again: the next tool call then took the driver for a sound
    one, and the call itself waited for good when the Stop had taken
    the pipe reader's wakeup.

    Args:
        sync_obj: Any sync API object of the Playwright instance (all of
            them share one loop, dispatcher and driver).
        call: What builds the ``_impl_obj`` coroutine to run, called with
            no argument: a bound method, or a ``partial`` of one.  A
            coroutine already built is run as it is, and closed like one
            built here when it never starts.
        timeout_secs: The deadline in seconds; :data:`_CDP_CALL_TIMEOUT_SECS`
            (a plain round trip) unless the call legitimately runs longer,
            as ``Runtime.evaluate`` of a page script does.

    Returns:
        The coroutine's result (an ``_impl`` object or plain data, not a
        sync wrapper).

    Raises:
        TimeoutError: The coroutine did not finish within *timeout_secs*.
        Error: Playwright's, when the driver is dead to this thread
            or its loop is closed.
    """
    loop = sync_obj._loop
    done = threading.Event()
    kill = None
    # The coroutine, then its deadline wrapper.
    built: list[Any] = [] if callable(call) else [call]
    try:
        if not loop.is_closed():
            if _driver_is_dead(sync_obj):
                raise web_stealth.playwright_api().Error(web_stealth.DRIVER_EXITED_MESSAGE)
            grace = timeout_secs + _CDP_CALL_TIMEOUT_SECS
            kill = loop.call_later(
                grace,
                _kill_driver_unless_done,
                done,
                sync_obj,
                grace,
                "A cancelled browser call",
            )
        call_without_injection(_build_bounded, built, call, timeout_secs)
        return sync_obj._sync(built[1])
    finally:
        done.set()
        if kill is not None:
            kill.cancel()
        # A Stop as ``_sync`` is entered leaves both never awaited, and a
        # stopped Playwright (closed loop) rejects the call before the
        # wrapper runs and closes only the wrapper.  Once started, a
        # coroutine finished or was cancelled on the loop and is left alone.
        for coro in reversed(built):
            if inspect.getcoroutinestate(coro) == inspect.CORO_CREATED:
                _end_unstarted(loop, coro)


def _end_unstarted(loop: asyncio.AbstractEventLoop, coro: Any) -> None:
    """End the coroutine *coro*, which never started: cancel the task made of it, else close it.

    A Stop inside ``SyncBase._sync``, after its ``create_task`` and
    before the loop turned, leaves the deadline wrapper to a task: closed
    under it, the wrapper made the task fail on the loop's next turn
    (``cannot reuse already awaited coroutine``, an exception nobody
    retrieved).  The cancelled task ends there without running it.
    """
    for task in asyncio.all_tasks(loop):
        if task.get_coro() is coro:
            task.cancel()
            return
    coro.close()


def _round_trip_secs(deadline: float) -> float:
    """The seconds a CDP round trip may take when its caller must be done at *deadline*.

    Args:
        deadline: A ``time.monotonic()`` instant.

    Returns:
        :data:`_CDP_CALL_TIMEOUT_SECS`, or what is left until *deadline*
        when that is less (0 once it has passed).
    """
    return min(_CDP_CALL_TIMEOUT_SECS, _secs_until(deadline))


def _secs_until(deadline: float) -> float:
    """The seconds left until the ``time.monotonic()`` instant *deadline*: 0 once it has passed."""
    return max(0.0, deadline - time.monotonic())


def _page_read(sync_obj: Any, call: Any, timeout_ms: float) -> Any:
    """Run a page read's ``_impl`` coroutine under its driver-side *timeout_ms*, bounded here too.

    The ``timeout`` of ``wait_for_function``, ``aria_snapshot`` and
    ``inner_text`` is enforced by the Node driver's progress controller,
    which bounds a renderer that no longer answers but not a driver
    that no longer does: a stalled ``node run-driver`` (alive, its pipes
    open, every request unanswered) held each of these reads for good.
    :func:`_cdp_call` adds the loop's own deadline, a round trip beyond
    the driver's so a timeout the driver reports keeps its error text.

    Args:
        sync_obj: Any sync API object of the Playwright instance.
        call: What builds the read's ``_impl_obj`` coroutine, with
            ``timeout=timeout_ms`` (see :func:`_cdp_call`).
        timeout_ms: The driver-side timeout the coroutine is given.

    Returns:
        The coroutine's result (an ``_impl`` object or plain data).

    Raises:
        TimeoutError: The driver did not answer within the deadline.
    """
    try:
        return _cdp_call(sync_obj, call, timeout_secs=timeout_ms / 1000 + _CDP_CALL_TIMEOUT_SECS)
    except TimeoutError:
        raise TimeoutError(
            f"Timeout {timeout_ms:.0f}ms exceeded: the browser did not answer"
        ) from None


def _wait_for_function(page: Any, expression: str, arg: Any, timeout_ms: float) -> Any:
    """``page.wait_for_function`` as a bounded page read; return the ``_impl`` handle.

    ``polling=100`` (not the default ``raf``) so throttled background
    tabs still answer.  The caller releases the handle with
    :meth:`WebUseTool._dispose_handle`.

    Args:
        page: The sync Playwright page to read.
        expression: JavaScript function source whose truthy result ends
            the wait.
        arg: Argument passed to the function.
        timeout_ms: The wait's deadline, driver-side and here.

    Returns:
        The ``_impl`` ``JSHandle`` of the expression's result.
    """
    return _page_read(
        page,
        partial(
            page._impl_obj.wait_for_function, expression, arg=arg, timeout=timeout_ms, polling=100
        ),
        timeout_ms,
    )


@dataclass
class _Session:
    """What moves with the browsing session between two browsers."""

    url: str
    # The context's cookies; ``None`` when they were not read (the user's
    # own Chrome, or a browser that did not answer), which is not an
    # empty jar: nothing is deleted for it on the other side.
    cookies: list[Any] | None
    # The page's origin and the ``[key, value]`` pairs of its localStorage
    # (empty origin: the storage could not be read).
    origin: str = ""
    local_storage: list[list[str]] = field(default_factory=list)


class _PageRecord:
    """What the tool keeps for one open page (:meth:`WebUseTool._record`).

    The DevTools buffers are bounded deques: a page logging in a loop or
    beaconing every second must not grow memory forever.
    """

    def __init__(self) -> None:
        # Console messages and uncaught errors (``list_console_messages``).
        self.console: deque[dict[str, str]] = deque(maxlen=_CONSOLE_LOG_LIMIT)
        # Requests and their outcome (``list_network_requests``).
        self.network: deque[dict[str, Any]] = deque(maxlen=_NETWORK_LOG_LIMIT)
        # Request object -> its entry in ``network``, until the response
        # or the failure arrives to complete it.
        self.pending: dict[Any, dict[str, Any]] = {}
        # The page's one CDP session (:meth:`WebUseTool._page_session`).
        self.session: Any = None
        # ``Runtime.enable`` was answered on ``session``: console capture runs.
        self.console_on = False
        # The network listeners are registered (:meth:`WebUseTool._observe_page`).
        self.observed = False


# Writes *items* and drops *removed* in the page's localStorage, unless
# the page landed on another origin (a redirect): a token must never be
# handed to a site it was not set by.  Returns ``[written]`` (a list, as
# ``WebUseTool._read_page`` requires).
_RESTORE_STORAGE_JS = """([origin, items, removed]) => {
  if (location.origin !== origin) return [false];
  for (const [k, v] of items) localStorage.setItem(k, v);
  for (const k of removed) localStorage.removeItem(k);
  return [true];
}"""


def _cookie_key(cookie: dict[str, Any]) -> tuple[str, str, str, str, bool]:
    """The identity of a cookie: name, domain, path and (CHIPS) partition.

    Chromium keeps one cookie per partition (the top-level site a
    third-party cookie was set under, and whether a cross-site frame
    sat between the two: the driver's ``_crHasCrossSiteAncestor``,
    true by default as in :meth:`WebUseTool._delete_cookie`): the same
    ``session`` cookie of an identity provider may be alive under one
    site and logged out under another, and one must not stand in for
    the other.
    """
    partition = cookie.get("partitionKey") or ""
    ancestor = bool(partition and cookie.get("_crHasCrossSiteAncestor", True))
    return (cookie["name"], cookie["domain"], cookie["path"], partition, ancestor)


def _is_browser_ui(page: Any) -> bool:
    """Whether *page* is part of Chrome's own UI rather than a web page.

    The new-tab page and other ``chrome://`` pages, DevTools windows and
    extension pages of a Chrome the user started are never the tab an
    agent drives there (``attach_to_chrome``).
    """
    return str(page.url).startswith(("chrome://", "devtools://", "chrome-extension://"))


def _devtools_endpoint(cdp_url: str) -> str:
    """The address of the DevTools websocket of the browser at *cdp_url*.

    *cdp_url* is what ``attach_to_chrome`` was given: that address
    itself, or the HTTP address of the browser's debugging port, which
    names it under ``/json/version`` (asked directly: no proxy stands
    between this machine and a debugging port).  The port has
    :data:`_DEVTOOLS_TAB_TIMEOUT_SECS` for its whole answer, the first
    64 KiB of which are read.
    """
    if cdp_url.startswith(("ws://", "wss://")):
        return cdp_url
    version_url = cdp_url.rstrip("/") + "/json/version"
    answer = web_stealth.read_url(version_url, _DEVTOOLS_TAB_TIMEOUT_SECS, 65536, direct=True)
    return str(json.loads(answer)["webSocketDebuggerUrl"])


def _cut_connection(sock: socket.socket, act: Callable[..., Any]) -> None:
    """Watchdog timer body: shut *sock* down, which fails the read or the write blocked on it.

    Args:
        sock: The socket of a browser that takes too long over an answer
            or does not read what it is sent.
        act: The watchdog's :meth:`_Watchdog.act`: a connection whose
            operation has ended is left alone.
    """
    with suppress(OSError):  # the connection dropped in this instant
        act(sock.shutdown, socket.SHUT_RDWR)


class _DevToolsLink:
    """A DevTools session on one tab of a browser, over a connection of its own to that browser.

    What a :class:`_DevToolsTab` has while it is attached.  A thread of
    the link's reads what the browser sends: the answer to a command
    goes to the thread that waits for it, an event of the tab to
    *on_event*, and an end of the session that :meth:`close` did not
    bring about (the tab closed, the browser exited) to *on_detached*.
    """

    def __init__(
        self,
        cdp_url: str,
        target_id: str,
        on_event: Callable[[str, dict[str, Any]], None],
        on_detached: Callable[[str], None],
    ) -> None:
        """Connect to the browser at *cdp_url* and attach to its tab *target_id*.

        Raises:
            TabGoneError: The browser has no such tab any more.
            MirrorError: The browser cannot be reached, or does not attach the tab.
        """
        self._on_event = on_event
        self._on_detached = on_detached
        self._lock = threading.Lock()
        self._answers: dict[int, Future[dict[str, Any]]] = {}
        self._last_id = 0
        self._attach_id = 0  # the id of the command whose answer names the session
        self._session_id = ""
        self._closed = False
        self._over = ""  # why the session is over, once it is
        try:
            self._socket = connect(
                _devtools_endpoint(cdp_url),
                max_size=None,
                proxy=None,
                open_timeout=_DEVTOOLS_TAB_TIMEOUT_SECS,
            )
        except Exception as exc:  # noqa: BLE001 - whatever keeps the browser out of reach
            raise MirrorError(f"The browser at {cdp_url} cannot be reached: {exc}") from exc
        self._reader = threading.Thread(target=self._read, name="kiss-devtools-tab", daemon=True)
        try:
            self._reader.start()
            tabs = self._ask("Target.getTargets", {})["targetInfos"]
            if all(tab["targetId"] != target_id for tab in tabs):
                raise TabGoneError("The tab was closed.")
            # The reader names the session from the answer, before it reads
            # on: what the browser sends right behind it is the tab's already.
            self._attach_id = self._last_id + 1
            self._ask("Target.attachToTarget", {"targetId": target_id, "flatten": True})
            if not self._session_id:
                raise KeyError("sessionId")
        except (KeyError, TypeError) as exc:
            self.close()
            wrong = f"The browser at {cdp_url} answers as no DevTools do: {exc!r}"
            raise MirrorError(wrong) from exc
        except BaseException:
            self.close()
            raise

    def send(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        """Run one DevTools command on the tab.

        Args:
            method: The command, e.g. ``"Page.startScreencast"``.
            params: Its parameters.

        Returns:
            The command's result.

        Raises:
            MirrorError: The session is over, or the browser refused
                the command or did not answer it.
        """
        return self._ask(method, params, self._session_id)

    def close(self) -> None:
        """End the session and the connection; *on_detached* is not told."""
        self._closed = True
        self._socket.close()
        if self._reader.is_alive():  # not one that could not be started
            self._reader.join(_DEVTOOLS_TAB_TIMEOUT_SECS)

    def _ask(self, method: str, params: dict[str, Any], session_id: str = "") -> dict[str, Any]:
        """Send a command to the browser, or to its session *session_id*, and await the answer.

        The command has :data:`_DEVTOOLS_TAB_TIMEOUT_SECS` in all.  A
        browser that does not read it blocks the write, which no lock
        of the link is held for: the watchdog then cuts the connection,
        and the reader, which sees it drop, ends the session.
        """
        answer: Future[dict[str, Any]] = Future()
        with self._lock:
            if self._over:
                raise MirrorError(self._over)
            self._last_id += 1
            request_id = self._last_id
            self._answers[request_id] = answer
        message = {"id": request_id, "method": method, "params": params}
        if session_id:
            message["sessionId"] = session_id
        deadline = time.monotonic() + _DEVTOOLS_TAB_TIMEOUT_SECS
        unread = _Watchdog(_DEVTOOLS_TAB_TIMEOUT_SECS, _cut_connection, args=(self._socket.socket,))
        try:
            # A connection that has just dropped takes nothing: the
            # reader, which sees it drop, then answers for the browser.
            with suppress(ConnectionClosed):
                _under_timer(unread, partial(self._socket.send, json.dumps(message)))
            reply = answer.result(max(0.0, deadline - time.monotonic()))
        except TimeoutError:
            raise MirrorError(f"The browser did not answer {method}.") from None
        finally:
            self._answers.pop(request_id, None)
        if "error" in reply:
            raise MirrorError(str(reply["error"]["message"]))
        result: dict[str, Any] = reply.get("result", {})
        return result

    def _read(self) -> None:
        """Hand on what the browser sends, until the session or the connection ends.

        *on_detached* is told before the commands still waiting are
        answered with the reason: who hears of a failed command then
        knows the session is over.
        """
        reason = "The connection to the browser was lost."
        try:
            with suppress(ConnectionClosed):
                for text in self._socket:
                    message = json.loads(text)
                    if "id" in message:
                        if message["id"] == self._attach_id:
                            # Anything but a name leaves the attach without a session.
                            result = message.get("result")
                            named = result.get("sessionId") if isinstance(result, dict) else None
                            self._session_id = named if isinstance(named, str) else ""
                        answer = self._answers.pop(message["id"], None)
                        if answer is not None:  # else its caller gave up on it
                            answer.set_result(message)
                    elif message.get("sessionId") == self._session_id:
                        self._on_event(message["method"], message.get("params", {}))
                    elif (
                        message["method"] == "Target.detachedFromTarget"
                        and message["params"]["sessionId"] == self._session_id
                    ):
                        reason = "The tab was closed."
                        break
        finally:
            with self._lock:
                self._over = reason
                unanswered = list(self._answers.values())
                self._answers.clear()
            if not self._closed:
                self._on_detached(reason)
            for answer in unanswered:
                answer.set_result({"error": {"message": reason}})
            self._socket.close()


class _DevToolsTab:
    """One tab of the Chrome the tool is attached to, for the Browser tab that shows it.

    A :class:`~kiss.agents.sorcar.tab_mirror.MirrorSession` over a
    connection of its own to the DevTools endpoint the tool attached
    to, made when the session is attached and closed when it is
    detached: the tool's connection is Playwright's, and is used on
    the tool's thread alone.
    """

    def __init__(self, cdp_url: str, target_id: str) -> None:
        """Name the tab; nothing is connected before :meth:`attach`.

        Args:
            cdp_url: The DevTools endpoint ``attach_to_chrome`` was given.
            target_id: The tab's target id in that browser.
        """
        self._cdp_url = cdp_url
        self._target_id = target_id
        self._lock = threading.Lock()
        self._link: _DevToolsLink | None = None

    def attach(
        self,
        on_event: Callable[[str, dict[str, Any]], None],
        on_detached: Callable[[str], None],
    ) -> None:
        """Start a DevTools session on the tab; a session that is attached stays as it is.

        Args:
            on_event: Called with the method and the params of every
                DevTools event of the tab, on a thread of the session's.
            on_detached: Called once with the reason, on that thread,
                when the tab closes or its browser goes away.

        Raises:
            TabGoneError: The browser has no such tab any more.
            MirrorError: The browser cannot be reached, or does not attach the tab.
        """
        with self._lock:
            if self._link is None:
                self._link = _DevToolsLink(self._cdp_url, self._target_id, on_event, on_detached)

    def send(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        """Run one DevTools command on the tab.

        Args:
            method: The command, e.g. ``"Page.startScreencast"``.
            params: Its parameters.

        Returns:
            The command's result.

        Raises:
            MirrorError: The session is not attached, or the browser
                refused the command or did not answer it.
        """
        link = self._link
        if link is None:
            raise MirrorError("The tab is not attached.")
        return link.send(method, params)

    def detach(self) -> None:
        """End the session and leave the tab as it is; a no-op when not attached."""
        with self._lock:
            link, self._link = self._link, None
        if link is not None:
            link.close()


def _install_chromium(
    command: list[str] | None = None, timeout: float = _CHROMIUM_INSTALL_SECS
) -> None:
    """Install Playwright's Chromium with a Stop-interruptible wait.

    The wait polls the child from Python in sleeps of 50 ms, so a Stop
    injected into the task thread lands within one of them;
    ``subprocess.run`` waits in one ``select`` call that
    only output, the child's exit or the deadline ends, which deferred a
    Stop for up to ``_CHROMIUM_INSTALL_SECS`` while a download stalled.
    The installer runs in its own process group (Job Object on Windows)
    and the whole group is killed when the wait ends early or times out:
    the ``python -m playwright`` launcher only spawns the Node CLI that
    does the download, so killing the launcher alone left that CLI
    running and holding the browser-cache lock.  The launcher is watched
    without being reaped and reaped only once the wait is over: a Stop
    landing after the reap kills nothing, its pid (the group's id)
    being free for a stranger's group by then.  The ``Popen`` is made
    before the spawn, which runs inside the ``try``: a Stop raised as
    the spawning call returns found the installer bound to no name,
    and it ran on past its timeout, owned by nothing
    (:func:`kiss.core.processes.start_process_group`).  Output is
    discarded as before (``capture_output`` never surfaced it).

    Args:
        command: The installer command; ``None`` installs Chromium with
            the configured Playwright package.
        timeout: Seconds the installer may run.

    Raises:
        RuntimeError: When the installer exits with a non-zero status.
        subprocess.TimeoutExpired: When it outlives *timeout*.
    """
    if command is None:
        # -P: not the ``playwright`` of the working directory, which a user the
        # owner shares the folder with may have put there.
        command = [
            sys.executable, "-P", "-m", web_stealth.playwright_package(), "install", "chromium",
        ]
    installer: subprocess.Popen[Any] = object.__new__(subprocess.Popen)
    try:
        start_process_group(
            installer, command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        deadline = time.monotonic() + timeout
        while not exited_unreaped(installer):
            if time.monotonic() >= deadline:
                raise subprocess.TimeoutExpired(command, timeout)
            time.sleep(0.05)
    except BaseException:
        # Only a spawn that failed has reaped the launcher (its status
        # is kept then): otherwise, alive or a zombie, its pid (the
        # group id) cannot have been recycled.
        if getattr(installer, "pid", None) is not None and installer.returncode is None:
            kill_process_tree(installer)
            installer.wait()
        raise
    if installer.wait():
        raise RuntimeError(f"{' '.join(command)} exited with status {installer.returncode}")


def _read_lock_pid(profile_dir: str) -> int | None:
    """Return the PID recorded in a profile's ``SingletonLock`` symlink.

    Chromium's lock symlink targets ``hostname-pid``.  Returns ``None``
    when the lock is absent or unparsable.

    Args:
        profile_dir: Path to the Chromium user-data directory.

    Returns:
        The recorded PID, or ``None``.

    Raises:
        PermissionError: The symlink cannot be read.  An inaccessible
            lock may belong to a live foreign-owned Chromium, so the
            callers must not treat it as free.
    """
    lock_path = Path(profile_dir) / "SingletonLock"
    if not lock_path.is_symlink():
        return None
    try:
        target = os.readlink(str(lock_path))
        pid = int(target.rsplit("-", 1)[-1])
        return pid if pid > 0 else None
    except PermissionError:
        raise
    except (OSError, ValueError, IndexError):
        return None


def _profile_lock_state(profile_dir: str, temp: str | None = None) -> tuple[int | None, bool]:
    """Return ``(pid, in_use)`` for a Chromium profile directory's lock.

    On POSIX Chromium creates a ``SingletonLock`` symlink whose target is
    ``hostname-pid`` when a profile is opened; *pid* is that PID (``None``
    when the lock is absent, unparsable or unreadable) and the profile
    is in use while the PID is alive, or while the lock cannot be read.
    On Windows Chromium instead holds ``lockfile`` open without write
    sharing (delete-on-close, so a crash leaves nothing behind); the
    profile is in use while that file cannot be opened for writing, and
    *pid* is always ``None``.  A guest's profile is in use while its
    Chromium listens (:func:`kiss.core.guest.profile_in_use`).

    Args:
        profile_dir: Path to the Chromium user-data directory.
        temp: The temp folder of the browsers of the guest who asks
            (the current user); the owner's question needs none.

    Returns:
        The lock's PID (``None`` if unknown) and whether the profile is
        currently locked by a live process.
    """
    if sys.platform == "win32":  # pragma: no cover — Windows-only branch
        try:
            # ``r+`` never creates the file, so a probe that races the
            # browser's delete-on-close cannot leave a stale lockfile.
            with open(Path(profile_dir) / "lockfile", "r+"):
                return None, False
        except FileNotFoundError:
            return None, False
        except PermissionError:
            return None, True
    try:
        pid = _read_lock_pid(profile_dir)
    except PermissionError:
        return None, True
    return pid, pid is not None and guest.profile_in_use(profile_dir, pid, temp)


def _folder_identity(folder: str) -> tuple[int, int] | None:
    """Return what tells *folder* from one made at its name later; ``None`` when none is there."""
    try:
        status = os.stat(folder)
    except OSError:
        return None
    return status.st_dev, status.st_ino


def _hold_folder(folder: str) -> int | None:
    """Return a descriptor of *folder*, ``None`` when there is none.

    While it is open the folder keeps what tells it from any other
    (:func:`_folder_identity`), also once it is deleted.
    """
    try:
        return os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except OSError:
        return None


def _scalar_text(scalar: str) -> str:
    """The text of a snapshot scalar (a name, a node's text): unescaped when double-quoted."""
    return _NAME_UNESCAPE_RE.sub(r"\1", scalar[1:-1]) if scalar.startswith('"') else scalar


def _spelled_name(nodes: list[tuple[str, ...]], position: int) -> str:
    """The name that the descendants of a snapshot node spell, as it follows a role.

    Playwright leaves an element's name out of an AI-mode snapshot when
    its descendants spell all of it (a link around a heading).  The name
    is put together again from them: a descendant's own name or, of one
    that has none and a role of :data:`_NAMING_ROLES`, its text and what
    its descendants spell in turn.  What is hidden from the
    accessibility tree is no part of it.

    Args:
        nodes: The lines of the snapshot (:data:`_SNAPSHOT_LINE_RE`).
        position: The index of the node's line.

    Returns:
        A space and the name as a JSON string; ``""`` when the
        descendants spell nothing, or more than Playwright itself prints
        as a name (900 characters).
    """
    indent = len(nodes[position][0])
    words: list[str] = []
    passed_over: int | None = None  # indentation of the node whose descendants do not count
    for index in range(position + 1, len(nodes)):
        spaces, quote, role, name, attrs, colon = nodes[index]
        if len(spaces) <= indent:
            break
        if passed_over is not None and len(spaces) > passed_over:
            continue
        passed_over = None
        if " [aria-hidden]" in attrs or not (name or role in _NAMING_ROLES):
            passed_over = len(spaces)
        elif name:
            words.append(_scalar_text(name[1:].replace("''", "'") if quote else name[1:]))
            passed_over = len(spaces)
        else:
            words.append(_scalar_text(colon[2:]))
    spelled = " ".join(filter(None, words))
    return f" {json.dumps(spelled, ensure_ascii=False)}" if 0 < len(spelled) <= 900 else ""


def _inner_reference(nodes: list[tuple[str, ...]], position: int) -> str:
    """The reference of the first node inside a snapshot node that the pointer can reach.

    An element the pointer cannot reach itself (no box of its own, no
    pointer events) can hold a node that it can, a link around a
    positioned image: pressing that node presses the element.  What lies
    inside another interactive element or an iframe is not looked at:
    pressing it presses that one.

    Args:
        nodes: The lines of the snapshot (:data:`_SNAPSHOT_LINE_RE`).
        position: The index of the node's line.

    Returns:
        The reference, or ``""`` when the node holds none.
    """
    indent = len(nodes[position][0])
    passed_over: int | None = None  # indentation of the node whose descendants do not count
    for index in range(position + 1, len(nodes)):
        spaces, _quote, role, _name, attrs, _colon = nodes[index]
        if len(spaces) <= indent:
            break
        if passed_over is not None and len(spaces) > passed_over:
            continue
        passed_over = None
        if role in INTERACTIVE_ROLES or role == "iframe":
            passed_over = len(spaces)
            continue
        ref = _REF_RE.search(attrs)
        if ref:
            return ref.group(1)
    return ""


def _number_interactive_elements(snapshot: str) -> tuple[str, list[str]]:
    """Turn Playwright's ``mode="ai"`` ARIA snapshot into the tree the agent reads.

    The tree is the page as its accessibility tree has it, a line per
    node, the way Playwright's plain snapshot prints it.  What this
    snapshot adds for a model that acts through Playwright itself is
    left out: the nodes it marks as hidden from the accessibility tree
    though visible on screen (``[aria-hidden]``), the documents of the
    iframes, the ``generic`` containers (what they hold moves up a
    level) and the references.  The name it leaves to an element's
    descendants is put back (:func:`_spelled_name`).  An interactive
    element is given an id, ``[N]``, when the snapshot has a reference
    for it.  Playwright gives none to an element the pointer cannot
    reach (no box of its own, no pointer events): its id is then that
    of a node inside it that the pointer can reach
    (:func:`_inner_reference`).  An element that holds none, an option
    of a closed list, is shown without an id, since nothing else
    selects one element and no other.

    A hidden container around a single element is not in the snapshot
    (Playwright folds it into the element), so that element is shown:
    nothing tells it from one that is not hidden.

    Args:
        snapshot: The snapshot, as Playwright returned it.

    Returns:
        The tree, and the reference behind each id: that of ``[N]`` at
        index ``N - 1``.
    """
    nodes: list[tuple[str, ...]] = _SNAPSHOT_LINE_RE.findall(snapshot)
    shown: list[tuple[int, str]] = []  # the tree's lines, each with the width of its indentation
    refs: list[str] = []
    left_out: int | None = None  # indentation of the node whose descendants are not shown
    unwrapped: list[int] = []  # indentation of the generic nodes around the current line
    for position, (spaces, quote, role, name, attrs, colon) in enumerate(nodes):
        indent = len(spaces)
        if left_out is not None and indent > left_out:
            continue
        left_out = None
        while unwrapped and unwrapped[-1] >= indent:
            unwrapped.pop()
        pad = spaces[2 * len(unwrapped) :]
        if " [aria-hidden]" in attrs:
            left_out = indent
            continue
        ref = _REF_RE.search(attrs)
        if role == "generic":
            if colon == ":":
                unwrapped.append(indent)
            elif colon or (name and ref):  # its text: its name, when it is on screen to say it
                text = colon or ":" + (name.replace("''", "'") if quote else name)
                shown.append((len(pad), f"{pad}- text{text}"))
            continue
        reference = ""
        if role in INTERACTIVE_ROLES:
            reference = ref.group(1) if ref else _inner_reference(nodes, position)
        number = ""
        if reference:
            refs.append(reference)
            number = f"[{len(refs)}] "
            if not name and role in _NAMED_BY_CONTENT:
                name = _spelled_name(nodes, position)
                if _QUOTED_KEY_RE.search(name):
                    quote, name = "'", name.replace("'", "''")
        if role == "iframe":
            left_out, colon = indent, ""
        attrs = _AI_ATTRS_RE.sub("", attrs)
        shown.append((len(pad), f"{pad}- {number}{quote}{role}{name}{attrs}{quote}{colon}"))
    # A node all of whose children were left out has none: its line ends without the colon.
    widths_after = [width for width, _ in shown[1:]] + [0]
    tree = "\n".join(
        line[:-1] if line.endswith(":") and width >= after else line
        for (width, line), after in zip(shown, widths_after)
    )
    return tree, refs


class WebUseTool:
    """Browser automation tool driving Chromium through Playwright/Patchright.

    Browsing shows no window by default (``headless=True``): nothing
    steals the user's focus, and screenshots still work because Chromium
    renders off-screen exactly as it does on screen.  On Linux with Xvfb
    installed that "no window" is a *headed* Chromium on a private virtual
    display, which bot-protection vendors cannot tell from a desktop
    browser; elsewhere Chromium's real headless mode is used.  All
    browsing happens in a single Chromium instance with a persistent
    profile, so logins — and the clearance cookies challenge pages hand
    out — survive across sessions.

    When a page needs a human — an interactive login, a CAPTCHA, a bot
    check, a live demo — :meth:`show_browser` moves the session to the
    user's Browser tab: the daemon's browser (``live_browser``, a
    :class:`kiss.server.browser_tab.BrowserTabService`) opens a tab that
    every KISS surface streams, and this tool drives that page through a
    second CDP client while the user watches and interacts.  That browser
    keeps its own persistent profile across tasks and daemon restarts;
    the cookies of the headless session are carried into it (and back).
    Without a daemon, :meth:`show_browser` reopens the profile in a
    visible window instead.

    A page the daemon itself opened in a Browser tab for the user (a
    connector's sign-in page) is taken over by :meth:`go_to_url` of the
    same URL: the tool drives that very tab, and nothing is carried into
    it or out of it (:meth:`_take_handoff_tab`).

    A tool made in a guest context (:mod:`kiss.core.user_context`) is
    that guest's browser for good, whoever calls it later: Playwright
    runs the driver's start and every event handler where nobody is
    current, so the guest is remembered here, not asked for.  Its
    profiles are in the guest's store (an explicit ``user_data_dir``
    elsewhere is refused), it shows no window and takes no Browser tab,
    and a call made for another user is refused.

    Raises:
        guest.Refused: *user_data_dir* names a folder outside the store
            of the guest the tool is made for.
    """

    _DEFAULT_USER_DATA_DIR = "__kiss_default_browser_profile__"

    # Window size of a headed launch and the viewport of a real headless one.
    viewport: tuple[int, int] = (1280, 900)

    def __init__(
        self,
        user_data_dir: str | None = _DEFAULT_USER_DATA_DIR,
        headless: bool = True,
        work_dir: str | None = None,
        ephemeral: bool = False,
        live_browser: Any = None,
        scratch_dir: str | None = None,
    ) -> None:
        # The guest this browser is for; None for the owner.
        self._guest = user_context.current()
        # Where a guest's driver keeps its own files (downloads, the profile
        # of a launch that found every profile busy) and where a guest's
        # throwaway profiles go: in the store, where the files of its
        # profiles are.  None: the machine's temp folder, the owner's.
        self._tmp_dir: str | None = None
        # The profile folder the sandbox of a guest's driver writes besides
        # that one ("": none); None until a driver was started.
        self._sandbox_profile: str | None = None
        # Which folder that was: one made at its name later is another.
        # None: none, or not known (:meth:`_started_for`).
        self._sandbox_folder: tuple[int, int] | None = None
        # That folder, held while a driver starts (:meth:`_driver_command`).
        self._starting_folder: int | None = None
        if self._guest is not None:
            # The Browser tab and a window on the machine's display are the owner's.
            live_browser, headless = None, True
            self._tmp_dir = str(kiss_home() / "browser_profile_tmp")
            if not ephemeral and user_data_dir and user_data_dir != self._DEFAULT_USER_DATA_DIR:
                # Inside the store, not the store itself: the numbered
                # variants of a busy profile are its siblings.
                store = os.path.realpath(kiss_home())
                if not os.path.realpath(user_data_dir).startswith(store + os.sep):
                    raise guest.Refused(
                        f"{user_data_dir} is outside the store of the guest the browser is for"
                    )
        self._live_browser = live_browser
        # The task's scratch dir (a sub-agent's private folder, deleted
        # when the sub-agent ends): where the files the tool names itself
        # go.  Without one they go to the agents' temp directory.
        self._scratch_dir = scratch_dir
        # True while the session lives in the Browser tab (show_browser);
        # _live_tab is the id of the tab this tool opened there.
        self._live = False
        self._live_tab: str | None = None
        # The Chromium target id of the page driven in the Browser tab,
        # read when the page is adopted: the daemon's service maps it to
        # the tab id without this tool's driver (see _live_tab_id).
        self._live_target: str | None = None
        # The DevTools endpoint _browser is connected to in the Browser
        # tab; a relaunched browser listens on a new one (see _attach_live).
        self._live_cdp_url: str | None = None
        # What the last switch of browser carried in: cookies, and the
        # localStorage keys of one origin.  Those that have died by the
        # next switch are deleted on the other side too.
        self._carried_cookies: list[Any] = []
        self._carried_storage: tuple[str, set[str]] = ("", set())
        # The session of a show_browser() that could not open its browser,
        # until a browser of this tool launches and takes it.
        self._stranded_session: _Session | None = None
        # The id of the tab taken over from a hand-off to the user
        # (_take_handoff_tab), while the tool is in the Browser tab's
        # browser by way of it: no session is carried into or out of that
        # browser, and the tab is closed when the tool leaves it.
        self._handoff: str | None = None
        # This tool's own session as it was when its browser was closed
        # for such a tab, until that browser launches again and takes it.
        self._parked_session: _Session | None = None
        # A throwaway profile (sub-agents): the directory is created by the
        # first launch, not here, so a tool that never opens a page leaves
        # nothing behind when its process dies without ``close()``.
        self._ephemeral = ephemeral
        self._ephemeral_dir: str | None = None
        if ephemeral:
            user_data_dir = None
        elif user_data_dir == self._DEFAULT_USER_DATA_DIR:
            user_data_dir = str(kiss_home() / "browser_profile")
        self.user_data_dir = user_data_dir
        self._headless = headless
        self.work_dir = work_dir
        self._playwright: Any = None
        self._browser: Any = None
        self._context: Any = None
        self._page: Any = None
        # The reference of the element behind each id of the last tree read.
        self._elements: list[str] = []
        # Pages whose renderer-crash handler is armed (:meth:`_adopt_page`).
        self._crash_wired: weakref.WeakSet[Any] = weakref.WeakSet()
        # The pages whose renderer crashed: none is made the tool's page (again).
        self._crashed: weakref.WeakSet[Any] = weakref.WeakSet()
        self._browser_pid: int | None = None
        self._browser_identity: str | None = None
        # Chromium's ``--headless`` switch for the current launch: False
        # when the "no window" default runs headed on a virtual display.
        self._chromium_headless = headless
        # Whether this launch already discarded a remembered user agent
        # that named another Chromium build (at most once per launch).
        self._user_agent_relearned = False
        # Last pointer position the tool moved to; curved mouse paths
        # start here.  ``None`` until the first move after a launch.
        self._mouse_xy: tuple[float, float] | None = None
        # Page -> its CDP session and DevTools buffers (see _record), so
        # background tabs keep their own.
        self._page_records: dict[Any, _PageRecord] = {}
        # The CDP endpoint of a browser the user launched and this tool
        # attached to (``attach_to_chrome``); ``None`` while driving the
        # tool's own stealth Chromium.
        self._attached_url: str | None = None
        # The tabs of that browser shown as Browser tabs (_mirror_page):
        # the key each is mirrored under -> its page, whose close ends it.
        self._mirrored: dict[str, Any] = {}
        # Whether the interpreter's exit has closed the tool (:meth:`close`).
        self._exiting = False
        atexit.register(self.close, True)

    def _logged(self, address: str) -> str:
        """Return what the machine's log may say of *address*, a URL or a host this browser was on.

        All of it for the owner's browser.  For a guest's only how long
        it is (:func:`kiss.core.user_context.log_text`): the log is the
        machine's, and where a guest's browser went is the guest's, the
        query of a URL included.  So it is with the path of a profile
        of the browser's: a guest's is in the guest's store, whose
        folder is named for the guest's address.  It is asked as the
        user of this tool: the thread that logs need not run for that
        user.
        """
        with user_context.use(self._guest):
            return user_context.log_text(address, len(address))

    def _log_failure(self, level: int, message: str, *args: object) -> None:
        """Log that this browser failed at something; called while its exception is handled.

        With the traceback for the owner's browser.  For a guest's with
        the kind of the exception and no more
        (:func:`kiss.core.user_context.log_failure`): the text of a
        browser's error quotes the URL, the selector or the typed text
        it was raised over.  It is logged as the user of this tool: the
        thread that logs need not run for that user (the handlers of a
        page's events are called in a context of the driver's own, and
        the tool is closed when the process exits).

        Args:
            level: The level to log at.
            message: What failed, a ``%`` format string.
            *args: The arguments of *message*; an address among them as
                :meth:`_logged` returns it.
        """
        with user_context.use(self._guest):
            user_context.log_failure(logger, message, *args, level=level)

    def _context_args(self) -> dict[str, Any]:
        """Return the browser-context options for the current launch mode.

        No locale, timezone or device-scale override is set: Chromium then
        reports the machine's real values, which is what a person's
        browser does, and a fixed ``America/Los_Angeles`` next to a
        different egress IP (or a Retina scale factor on a Linux server)
        is exactly the inconsistency fingerprinting scripts look for.
        For the same reason a server that keeps UTC launches Chromium in
        the zone of its address (:func:`web_stealth.browser_timezone`,
        through ``TZ`` in :meth:`_ensure_browser`, not an override).  A
        headed window gets ``no_viewport`` so the page fills the window
        like a desktop browser; only real headless mode, which has no
        window, is given an explicit viewport.
        """
        if self._chromium_headless:
            return {"viewport": {"width": self.viewport[0], "height": self.viewport[1]}}
        return {"no_viewport": True}

    def _viewport_size(self) -> tuple[int, int]:
        """Return the live page viewport in CSS pixels.

        Playwright reports no viewport for ``no_viewport`` contexts (the
        headed window), so the page is asked for its inner size, with the
        same bounded wait as :meth:`_page_title`.
        """
        if self._page is None:
            return self.viewport
        size = self._page.viewport_size
        if size:
            return int(size["width"]), int(size["height"])
        width, height = self._read_page(self._page, "() => [innerWidth, innerHeight]")
        return int(width), int(height)

    def _is_alive(self) -> bool:
        """Return True iff the current page/context survived (not crashed/closed)."""
        if self._playwright is None or self._context is None or self._page is None:
            return False
        if _driver_is_dead(self._playwright):
            # ``is_closed()`` is local state the dead driver never updated.
            return False
        if self._live:
            # In the Browser tab the user closes tabs and navigates too, and
            # this client only hears of that while it talks to the browser:
            # a round trip first, so a closed tab, an exited browser and the
            # page's current URL are all up to date when ``is_closed()``/
            # ``url`` are read next.  A bounded page read, not a CDP
            # session's ``detach()``: the driver fails a pending request of
            # such a session only on the session's own detach event, never
            # when the browser exits under it, so that round trip hung
            # forever on a browser closing at that very moment.  A closed
            # or crashed page fails the read at once; a slow or wedged
            # page merely times out, and is alive.  The deadline is
            # ``_cdp_call``'s, on this side: the driver's own timeout
            # (``wait_for_function``'s) never fires on a page whose
            # renderer crashed while it showed ``about:blank``, and the
            # driver does not abort that call either.
            try:
                _cdp_call(self._page, partial(self._page._impl_obj.evaluate, "1"))
            except Exception:  # noqa: BLE001 - closed, exited, crashed, or not answering
                self._log_failure(logging.DEBUG, "Exception caught")
            # The round trip delivers a crash or an exit to the handlers
            # that drop the page -- or is the first to learn that the
            # driver itself died while the tool was idle.
            if self._page is None or _driver_is_dead(self._playwright):
                return False
            if self._live_tab is None:
                # The tab of a followed popup or a switched-to page is
                # learned while the driver can still be asked (the daemon
                # registers a popup a moment after the tool adopts it):
                # once the driver has died, an unidentified tab could not
                # be closed (:meth:`_discard_dead_driver`).
                self._live_tab_id()
        try:
            return not self._page.is_closed()
        except Exception:  # pragma: no cover — Playwright internals rarely throw here
            self._log_failure(logging.DEBUG, "Exception caught")
            return False

    def _adopt_page(self, page: Any) -> None:
        """Make *page* the active page and arm the renderer-crash handler.

        Every path that points ``self._page`` at a page must go through
        here: a renderer crash on an unwatched page leaves ``_page``
        referencing a crashed-but-not-closed page that ``_is_alive``
        still reports live, wedging every later call.  The per-page
        state is reset with it — the element ids of the old page, the
        pointer position, and the Browser-tab id (resolved again from
        the new page by the next call's :meth:`_is_alive`, or when
        needed, see :meth:`_live_tab_id`), so the hang watchdog
        interrupts the page it is driving, not the one it left.  In the
        Browser tab the new page's target id is read now, while the
        driver can be asked: a popup the daemon has not registered yet
        has no tab id at this point, and a driver that dies before the
        next call could not be asked for anything, yet the tab must
        still be identifiable to be closed (:meth:`_discard_dead_driver`).
        A tab of a Chrome the tool is attached to is shown in a Browser
        tab (:meth:`_mirror_page`).  Adopting the current page again
        changes nothing.  The crash handler is armed before the browser
        is asked anything, and the page becomes the tool's in one step
        at the end (:meth:`_make_current`): a Stop landing on the way
        leaves the page before as it was, and adopting this one again
        does what is still missing.

        Raises:
            RuntimeError: The renderer of *page* has crashed, on the way
                or as a background tab before: the tool stays on the
                page it was on, with everything it knows about it.
        """
        if page is self._page:
            return
        call_without_injection(self._watch_for_crash, page)
        live_target = None
        if self._live:
            try:
                live_target = self._target_id(page)
            except Exception:  # noqa: BLE001 - the page closed under us
                self._log_failure(logging.DEBUG, "Exception caught")
        self._observe_page(page)
        if self._attached_url is not None:
            self._mirror_page(page, self._attached_url)
        call_without_injection(self._make_current, page, live_target)

    def _watch_for_crash(self, page: Any) -> None:
        """Arm the renderer-crash handler of *page*: in memory, so no Stop lands inside."""
        # A page re-adopted after a tab switch already carries the handler;
        # registering it again would stack one listener per adoption.
        if page not in self._crash_wired:
            page.on("crash", self._on_page_crash)
            self._crash_wired.add(page)

    def _make_current(self, page: Any, live_target: str | None) -> None:
        """Point the tool at *page*: in memory, so no Stop lands inside.

        Raises:
            RuntimeError: The renderer of *page* crashed; nothing is changed.
        """
        if page in self._crashed:
            raise RuntimeError("The tab crashed.")
        self._page = page
        self._elements = []
        self._mouse_xy = None
        self._live_tab = None
        self._live_target = live_target

    def _mirror_page(self, page: Any, cdp_url: str) -> None:
        """Show *page*, a tab of the Chrome attached at *cdp_url*, as a Browser tab.

        On every KISS surface (:mod:`kiss.agents.sorcar.tab_mirror`),
        until the tab closes or the tool lets go of that Chrome
        (:meth:`_unmirror_tabs`).  The key names the tab and this tool:
        of two tools attached to one Chrome, each has its Browser tabs,
        which end with its own attachment.  Best effort: a tab that
        does not say what it is (it closed, the browser does not
        answer) is driven all the same, unseen.  Nothing is asked of
        the browser in a process that shows no tabs (no daemon serves).
        """
        if not tab_mirror.mirroring():
            return
        try:
            reply = _cdp_call(page, partial(self._page_session(page).send, "Target.getTargetInfo"))
        except Exception:  # noqa: BLE001 - the tab closed under us
            self._log_failure(logging.DEBUG, "Exception caught")
            return
        info = reply["targetInfo"]
        key = f"attach_to_chrome:{id(self):x}:{info['targetId']}"
        if self._mirrored.get(key) is not page:
            self._mirrored[key] = page
            page.once("close", partial(self._on_mirrored_page_closed, key))
        session = _DevToolsTab(cdp_url, info["targetId"])
        tab_mirror.mirror(key, session, info["url"], info["title"])

    def _on_mirrored_page_closed(self, key: str, page: Any) -> None:
        """A tab shown as a Browser tab closed in its Chrome: the Browser tab closes with it."""
        if self._mirrored.get(key) is page:
            del self._mirrored[key]
            tab_mirror.unmirror(key)

    def _unmirror_tabs(self, keep: Any = None) -> None:
        """Close the Browser tabs of the Chrome the tool has let go of; its tabs stay open.

        Args:
            keep: The page whose Browser tab stays, if any: the one the
                tool has adopted again from that Chrome.
        """
        mirrored = self._mirrored
        self._mirrored = {key: page for key, page in mirrored.items() if page is keep}
        for key in mirrored.keys() - self._mirrored.keys():
            tab_mirror.unmirror(key)

    def _observe_page(self, page: Any) -> None:
        """Attach network capture to *page* once, for the DevTools tools.

        Every adopted page (including background tabs followed later)
        gets bounded ring buffers for its network traffic and console
        messages (:class:`_PageRecord`), so ``list_network_requests`` and
        ``list_console_messages`` can answer what a bare accessibility
        tree never shows: why a click did nothing (a 500, a TypeError).
        Handlers are bound to the page's record with
        :func:`functools.partial` so a page's events land in its own
        buffers; they must never raise into the driver loop.  Console
        capture starts here only in the Browser tab
        (:meth:`_capture_console`).
        """
        record = self._record(page)
        if not record.observed:
            call_without_injection(self._listen_to_network, page, record)
        if self._live:
            self._capture_console(page)

    def _listen_to_network(self, page: Any, record: _PageRecord) -> None:
        """Put the four network listeners on *page*: all of them, whenever a Stop lands."""
        page.on("request", partial(self._on_request, record))
        page.on("response", partial(self._on_response, record))
        page.on("requestfinished", partial(self._on_request_finished, record))
        page.on("requestfailed", partial(self._on_request_failed, record))
        record.observed = True

    def _record(self, page: Any) -> _PageRecord:
        """Return what the tool keeps for *page*, creating it on first use.

        The records of pages that closed since are pruned whenever one is
        created; all of them go with the browser (:meth:`_on_browser_lost`).
        """
        record = self._page_records.get(page)
        if record is None:
            self._page_records = {p: r for p, r in self._page_records.items() if not p.is_closed()}
            record = self._page_records[page] = _PageRecord()
        return record

    def _page_session(self, page: Any, timeout_secs: float = _CDP_CALL_TIMEOUT_SECS) -> Any:
        """Return *page*'s CDP session, attaching it on first use.

        One bare session per page serves every raw CDP need: the target
        id (:meth:`_target_id`), ``evaluate_script`` and, once enabled,
        console capture (:meth:`_capture_console`), whose listeners are
        registered here, once.  Attaching answers at once even when a
        script has wedged the renderer, but ``detach()`` waits for the
        renderer and would hang forever, so the session is never
        detached: it lives as long as the page.  The attach has no
        timeout of its own and the driver never fails it when the
        browser stops answering or exits under it, so it goes through
        :func:`_cdp_call`; a failed attach stores nothing and the next
        caller tries again.

        Args:
            page: The page whose session is wanted.
            timeout_secs: How long an attach may take.

        Raises:
            TimeoutError: The browser did not answer within *timeout_secs*.
        """
        record = self._record(page)
        if record.session is None:
            context = page.context
            session = _cdp_call(
                context, partial(context._impl_obj.new_cdp_session, page._impl_obj), timeout_secs
            )
            session.on("Runtime.consoleAPICalled", partial(self._on_console_api, record))
            session.on("Runtime.exceptionThrown", partial(self._on_exception_thrown, record))
            record.session = session
        return record.session

    def _capture_console(self, page: Any) -> None:
        """Start *page*'s console capture: enable the Runtime domain on its session, once.

        Capture goes through the page's raw CDP session, not Playwright's
        ``console``/``pageerror`` events, which the stealth driver
        (patchright) does not surface: it never enables the Runtime
        domain, because a page can tell when a DevTools client has (V8
        then formats every logged object once more, so a getter on a
        logged error's ``name`` runs twice).  So on the stealth Chromium
        and in an attached Chrome, capture starts only when
        ``list_console_messages`` asks for it; ``Runtime.enable`` replays
        what the current document has logged so far, so only messages of
        documents already navigated away from are missed.  In the Browser
        tab it starts at adoption: the daemon's own client (upstream
        Playwright) has Runtime enabled there anyway.  A
        ``Runtime.enable`` that times out (a busy renderer) still
        completes later on the same session, so the next call sends it
        again there (a repeated enable is a no-op) instead of attaching
        another session whose listeners would record every message
        twice.  Best effort: browsing works without capture.
        """
        record = self._record(page)
        if record.console_on:
            return
        try:
            _cdp_call(page, partial(self._page_session(page).send, "Runtime.enable"))
        except Exception:  # noqa: BLE001 - capture is best-effort, browsing still works
            self._log_failure(logging.DEBUG, "Could not start console capture for a page")
            return
        record.console_on = True

    def _on_console_api(self, record: _PageRecord, event: dict[str, Any]) -> None:
        """Record one Runtime.consoleAPICalled event in its page's buffer."""
        try:
            parts = []
            for arg in event.get("args", []):
                if "value" in arg:
                    parts.append(str(arg["value"]))
                elif "description" in arg:
                    parts.append(str(arg["description"]))
                else:
                    parts.append(str(arg.get("type", "?")))
            where = ""
            frames = (event.get("stackTrace") or {}).get("callFrames") or []
            if frames and frames[0].get("url"):
                where = f"{frames[0]['url']}:{frames[0].get('lineNumber', 0)}"
            record.console.append(
                {
                    "level": str(event.get("type", "log")),
                    "text": " ".join(parts)[:_MESSAGE_TEXT_MAX],
                    "where": where[:_URL_TEXT_MAX],
                }
            )
        except Exception:  # a driver event must never break the driver loop
            self._log_failure(logging.DEBUG, "Could not record a console message")

    def _on_exception_thrown(self, record: _PageRecord, event: dict[str, Any]) -> None:
        """Record one Runtime.exceptionThrown event as a pageerror entry of its page."""
        try:
            details = event.get("exceptionDetails", {})
            exception = details.get("exception") or {}
            # The description starts with the error's own line and then
            # holds the stack; the first line is the message.
            text = str(exception.get("description") or details.get("text", "Uncaught"))
            text = text.splitlines()[0] if text else "Uncaught"
            where = ""
            if details.get("url"):
                where = f"{details['url']}:{details.get('lineNumber', 0)}"
            record.console.append(
                {
                    "level": "pageerror",
                    "text": text[:_MESSAGE_TEXT_MAX],
                    "where": where[:_URL_TEXT_MAX],
                }
            )
        except Exception:  # a driver event must never break the driver loop
            self._log_failure(logging.DEBUG, "Could not record a page error")

    def _on_request(self, record: _PageRecord, request: Any) -> None:
        """Record an outgoing request of a page; completed by finished/failed events."""
        try:
            entry: dict[str, Any] = {
                "method": str(request.method),
                "url": str(request.url)[:_URL_TEXT_MAX],
                "type": str(request.resource_type),
                "status": None,
                "error": "",
            }
            record.network.append(entry)
            record.pending[request] = entry
            # The ring buffer drops old entries; the pending index must
            # not keep them (and their request objects) alive forever.
            while len(record.pending) > _NETWORK_LOG_LIMIT:
                record.pending.pop(next(iter(record.pending)))
        except Exception:  # a driver event must never break the driver loop
            self._log_failure(logging.DEBUG, "Could not record a network request")

    def _on_response(self, record: _PageRecord, response: Any) -> None:
        """Record the response's status; the request may still fail mid-body."""
        try:
            entry = record.pending.get(response.request)
            if entry is not None:
                entry["status"] = response.status
        except Exception:  # a driver event must never break the driver loop
            self._log_failure(logging.DEBUG, "Could not record a network response")

    def _on_request_finished(self, record: _PageRecord, request: Any) -> None:
        """Retire the request's entry: it completed, body included."""
        try:
            record.pending.pop(request, None)
        except Exception:  # a driver event must never break the driver loop
            self._log_failure(logging.DEBUG, "Could not retire a network request")

    def _on_request_failed(self, record: _PageRecord, request: Any) -> None:
        """Complete the request's entry with its failure reason."""
        try:
            entry = record.pending.pop(request, None)
            if entry is not None:
                entry["error"] = request.failure or "failed"
        except Exception:  # a driver event must never break the driver loop
            self._log_failure(logging.DEBUG, "Could not record a network failure")

    def _on_page_crash(self, _page: Any = None) -> None:
        """Handle a renderer (page) crash without dropping the browser reference.

        When only the page's renderer sub-process dies, the main browser
        process is still alive.  We clear ``_page`` and ``_elements`` but
        keep ``_context`` and ``_browser`` so that
        :meth:`_close_browser_only` can shut down the main process cleanly
        instead of leaking it.

        Crash handlers stay armed on every page ever adopted (they are
        never removed), so this also fires when a BACKGROUND tab
        crashes, or one that is being adopted; only a crash of the
        CURRENT page may clear the active page state — guard by
        identity, otherwise a background-tab crash would trigger a full
        teardown + relaunch of a healthy session.  The page is
        remembered as crashed: it is never made the tool's page
        (:meth:`_make_current`).
        """
        if _page is not None:
            self._crashed.add(_page)
            if _page is not self._page:
                return
        self._page = None
        self._elements = []

    def _on_browser_lost(self, _obj: Any = None) -> None:
        """Drop page/context/browser references after a browser exit or context close.

        Called when the browser main process exits (``context.on("close")``)
        or the Browser tab's connection drops (``browser.on("disconnected")``).
        The Playwright driver (``self._playwright``) is kept running so that the
        next tool call can launch a fresh browser without paying the driver
        start-up again (:meth:`close` is what stops it).  The Browser tabs
        that showed the tabs of an attached Chrome close: the tool has let
        go of that Chrome, or lost it.

        The listeners stay armed on every context and browser ever
        attached, so the event of a replaced one must not clear the
        references to its successor: only the event of the current
        context or browser (or a call without an object) drops them.
        """
        if _obj is not None and _obj is not self._browser and _obj is not self._context:
            return
        self._unmirror_tabs()
        self._page = None
        self._context = None
        self._browser = None
        self._elements = []
        # The pages these records belonged to are gone with the browser
        # (their CDP sessions die with it; no detach needed).
        self._page_records = {}

    def _attach_live(self, handoff: Any = None) -> None:
        """Open a tab in the Browser tab's browser and adopt its page over CDP.

        The daemon's service creates the tab (so every surface shows it)
        and returns the page's target id; this tool connects a second
        Playwright client to the same browser and picks that page.  A tab
        the user closed, or a browser that exited, is replaced by a fresh
        tab on the next call, and so is one whose page crashed: that tab
        is still open, so it is closed here, once the new one exists (the
        browser exits with its last tab).  A tab this client fails to
        pick up and adopt as its own, or stops picking up because a Stop
        landed (the connect can take seconds), is closed again so it does
        not linger blank in front of the user, and a page adopted halfway
        is dropped with it.  The tab is taken inside that clean-up: once
        ``open_for_agent`` has returned, the service's own clean-up no
        longer runs.

        Args:
            handoff: The tab to adopt instead of a new one, with the same
                guarantees: the one :meth:`_take_handoff_tab` took.
        """
        playwright = self._ensure_playwright()
        tab = page = None
        crashed = self._live_tab_id()
        try:
            tab = handoff or self._live_browser.open_for_agent()
            if crashed is not None:
                self._live_browser.close(crashed)  # a no-op for a tab that is gone
            if not self._live_connected(tab.cdp_url):
                self._disconnect_live()
                self._browser = self._driver_call(
                    partial(
                        playwright.chromium.connect_over_cdp,
                        tab.cdp_url,
                        timeout=_LAUNCH_TIMEOUT_MS,
                    ),
                    _LAUNCH_TIMEOUT_MS,
                    "Connecting to the Browser tab",
                )
                self._browser.on("disconnected", self._on_browser_lost)
                self._live_cdp_url = tab.cdp_url
            self._context = self._browser.contexts[0]
            page = self._find_live_page(tab.target_id)
            self._adopt_page(page)
            self._live_tab = tab.tab_id
        except BaseException:
            if tab is not None:
                self._live_browser.close(tab.tab_id)
            if page is not None and self._page is page:
                self._page = self._live_tab = self._live_target = None
            raise

    def _take_handoff_tab(self, url: str) -> bool:
        """Move onto the Browser tab the daemon opened *url* in for the user, if one waits.

        A sign-in page a connector hands to the user is opened by the
        daemon in a tab that every surface shows
        (:func:`kiss.core.browser_handoff.open_for_user`).  The agent that
        asks for that URL works that very page, in front of the user,
        not a copy of it: the tab is taken from the daemon's service
        (once) and adopted as the live tab, with the page as it stands
        (it is not loaded again: it may have gone on to an account
        chooser).

        Such a tab is never part of a session carry.  Nothing of this
        tool's session goes into the Browser tab's browser (no cookie is
        added or deleted there, no localStorage written) and nothing is
        read back when the tab is left, so a sign-in gives this tool's
        browser none of the user's web sessions.  The browser the tool
        is in is closed for the tab, and what the tool comes back to is
        kept for its own browser, whose next launch takes it
        (:meth:`_ensure_browser`):

        * its own browser: the session as it is now, or the one that
          still waits for that browser where a Stop cut its return
          short (:meth:`_resume_parked_session`);
        * a live tab of its own: that tab is closed, and what its
          ordinary leave carries is read now, never from the hand-off
          tab later (:meth:`_resume_stranded_session`; a tab that is
          gone carries nothing, as at its leave);
        * another tab taken over this way: closed, nothing kept.

        A live tool that is on the tab already (the agent switched to
        it with ``tab:N``) stays on it.  The tab it left that way stays
        open and carries nothing, like one that is gone: whatever is
        read now may hold what the sign-in has set already.  A tab that
        cannot be adopted (a failed connect, a Stop) is closed, as
        :meth:`_attach_live` closes one it opened; the next call goes on
        in the tool's own browser.  So does the hand-off end in every
        other way: the tab is closed when the tool leaves it, at the end
        of the task too (:meth:`_close_browser_only`), because no agent
        can take it again.

        Args:
            url: The URL ``go_to_url`` was asked for.

        Returns:
            True when the tool is now on that tab; False when no tab
            waits for *url* (``go_to_url`` then navigates as ever).
        """
        # The Browser tab is the owner's: no guest's call takes a page of it.
        if self._live_browser is None or guest.active():
            return False
        tab = None
        try:
            tab = self._live_browser.take_for_agent(url)
            if tab is None:
                return False
            if not self._handoff:
                alive = self._is_alive()
                on_tab = alive and self._live and self._live_tab_id() == tab.tab_id
                if alive and not on_tab:
                    if self._live:
                        self._stranded_session = self._capture_session()
                    else:
                        # Kept as the page is dropped: this browser is not
                        # used again, whatever a Stop leaves of its close.
                        # A session that still waits for it (a Stop cut its
                        # return short) is the one to keep, not what this
                        # browser holds of it.
                        session = self._parked_session or self._capture_session()
                        self._page, self._parked_session = None, session
                elif self._live:
                    self._restore_session(None)
                if on_tab:
                    self._handoff = tab.tab_id
                    return True
            self._close_browser_only()
            self._live, self._handoff = True, tab.tab_id
            self._attach_live(tab)
        except BaseException:
            # Also the task runner's Stop: nobody else would close the tab.
            if tab is not None:
                self._live_browser.close(tab.tab_id)
                if self._live and not self._is_alive():
                    # The live tab the tool was on went for this one: the
                    # next call goes on in its own browser (_ensure_browser).
                    self._handoff = tab.tab_id
            raise
        return True

    def _live_connected(self, cdp_url: str) -> bool:
        """Whether the CDP connection to the Browser tab's browser is still usable.

        The browser the daemon runs now listens at *cdp_url*, whose path
        carries an id minted at launch; a relaunched one (the last tab
        closed, a crash) has another, so a connection to a different
        endpoint is stale even before this client has heard that it
        dropped.  No round trip: there is none that a browser exiting at
        that moment is guaranteed to fail (see :meth:`_is_alive`).
        """
        return (
            self._browser is not None
            and self._live_cdp_url == cdp_url
            and bool(self._browser.is_connected())
        )

    def _target_id(self, page: Any, deadline: float = float("inf")) -> str:
        """Chromium's target id of *page* (what the daemon's service knows it by).

        Read over the page's CDP session (:meth:`_page_session`), which
        answers at once even when a script has wedged the renderer.  The
        read is bounded by :func:`_cdp_call` like the attach: it has no
        timeout of its own, and the driver never fails it when the
        browser stops answering or exits under it.

        Args:
            page: The page to name.
            deadline: The ``time.monotonic()`` instant a caller with a
                budget of its own must be done by: neither the attach
                nor the read goes on past it (:func:`_round_trip_secs`).

        Raises:
            TimeoutError: The browser did not answer within
                :data:`_CDP_CALL_TIMEOUT_SECS`, or by *deadline*.
        """
        session = self._page_session(page, _round_trip_secs(deadline))
        info = _cdp_call(
            page, partial(session.send, "Target.getTargetInfo"), _round_trip_secs(deadline)
        )
        return str(info["targetInfo"]["targetId"])

    def _find_live_page(self, target_id: str) -> Any:
        """Return the shared context's page whose Chromium target id is *target_id*.

        The page was created by the daemon's client, so this client learns
        about it through a ``page`` event; the scan repeats until it
        arrives.  Pages that close mid-scan are skipped.  A browser
        that answers for none of its pages is waited for once, not once
        for each page: the deadline is looked at before every page, and
        no page is asked, nor the next one waited for, past it.  The
        crash handler of a page is armed before the browser is asked
        about it: the browser still names a page whose renderer crashed
        on the way, and adopting that one fails (:meth:`_make_current`).
        """
        deadline = time.monotonic() + _LIVE_PAGE_TIMEOUT
        while True:
            for page in list(self._context.pages):
                if time.monotonic() > deadline:
                    break
                call_without_injection(self._watch_for_crash, page)
                try:
                    found = self._target_id(page, deadline) == target_id
                except Exception:  # noqa: BLE001 - the page closed under us
                    continue
                if found:
                    return page
            left_ms = 1000 * (deadline - time.monotonic())
            if left_ms <= 0:
                raise RuntimeError("The Browser tab's page did not show up in this client.")
            try:
                # Never 0, which waits without limit.
                self._context.wait_for_event("page", timeout=max(1.0, min(200.0, left_ms)))
            except Exception:  # noqa: BLE001 - timed out: rescan
                self._log_failure(logging.DEBUG, "Exception caught")

    def _live_tab_id(self) -> str | None:
        """The Browser-tab id of the current page, resolved lazily.

        Following a popup (:meth:`_check_for_new_tab`) moves ``_page`` to
        a page the daemon announced on its own; its tab id is looked up
        from the page's target id when first needed (closing it, or
        interrupting a hung script).  The target id read at adoption
        still names the tab once the page is gone: a popup that crashed
        before the lookup is closed through it.
        """
        if self._live_tab is None and (self._live_target or self._page is not None):
            try:
                target = self._live_target or self._target_id(self._page)
                self._live_tab = self._live_browser.tab_for_target(target)
            except Exception:  # noqa: BLE001 - the page is gone
                self._log_failure(logging.DEBUG, "Exception caught")
        return self._live_tab

    def _detach_live(self, close_tab: bool) -> None:
        """Disconnect from the Browser tab's browser, which keeps running.

        Args:
            close_tab: Close this tool's page on every surface too.  False
                leaves it in front of the user (end of a task).
        """
        if close_tab and self._is_alive():
            try:
                # Bounded like the liveness probe: the close is answered
                # by the browser, which may have stopped answering.
                _cdp_call(self._page, self._page._impl_obj.close)
            except Exception:  # noqa: BLE001 - closed by the user meanwhile, or not answering
                self._log_failure(logging.DEBUG, "Could not close the Browser tab's page")
        if _driver_is_dead(self._playwright):
            # The liveness probe (or the close) was the first to learn that
            # the driver died; disconnecting through it would never return.
            self._discard_dead_driver(close_live_tab=close_tab)
            return
        if close_tab and self._page is None and self._live_tab_id() is not None:
            # The page crashed (or went with its browser: a no-op then);
            # only the daemon's service can still close its tab.
            self._live_browser.close(self._live_tab)
        self._live_tab = None
        self._live_target = None
        self._disconnect_live()
        self._on_browser_lost()

    def _disconnect_live(self) -> None:
        """Drop this client's connection to the Browser tab's browser, if any.

        A ``Browser`` object left behind without ``close()`` keeps its
        ``disconnected`` listener and its place in the driver; closing a
        connected-over-CDP browser only disconnects this client, the
        daemon's browser keeps running.  The disconnect waits for the
        browser's side of the socket to close, so it is bounded like the
        page close; the driver finishes it on its own.
        """
        browser, self._browser = self._browser, None
        if browser is not None:
            try:
                _cdp_call(browser, browser._impl_obj.close)
            except Exception:  # noqa: BLE001 - the browser may already be gone
                self._log_failure(logging.DEBUG, "Could not disconnect from the Browser tab")

    def _close_browser_only(self, keep_live_tab: bool = False) -> None:
        """Close context/browser if present, leaving self._playwright running.

        In the Browser tab (``_live``) only this client is detached; the
        daemon's browser is the user's and stays up, its tab closed
        unless *keep_live_tab*.  A tab taken over from a hand-off
        (``_handoff``) goes with the hand-off: it is closed whatever
        *keep_live_tab* says, and another tab the agent went on to from
        it (``tab:N``, a popup) is not the hand-off's and stays open.

        A failed graceful close (a driver connection that is wedged, a
        browser that is gone) is logged at WARNING and followed by
        :meth:`_kill_browser_process`, which guarantees the Chromium OS
        process actually exits instead of leaking forever.  A watchdog
        timer covers the remaining failure mode: a graceful close that
        HANGS (never returns) — after ``_CLOSE_WATCHDOG_SECS`` it kills
        the browser process directly, which also unwedges the hung call
        (the driver instead, when no pid was captured at launch: the
        browser exits with it).  The hang that kill cannot unwedge, a
        driver that no longer answers at all, ends at the loop's own
        deadline on the close (:func:`_cdp_call`, a round trip after the
        watchdog): the driver is then discarded whole, as one that has
        itself exited, or whose loop does not run on the closing thread,
        is without any close being sent (:meth:`_discard_dead_driver`).
        """
        if self._attached_url is not None:
            # A browser this tool attached to over CDP is the user's:
            # closing a connected-over-CDP browser only drops this
            # client, and no PID was ever captured, so nothing here can
            # kill it.  Its context must not be closed either (that is
            # the user's real default profile, tabs included).  This
            # branch comes FIRST: a stale _live flag must never route the
            # user's tab into _detach_live's page.close().  A driver that
            # died is discarded whole like in the launched case: a death
            # while idle is first noticed by the disconnect itself, which
            # fails (a second call into it would never return), so the
            # check is repeated after it.  The browser stays marked as
            # the user's until its page and context are dropped: a Stop
            # landing in the disconnect leaves the tool attached, never
            # on the user's context as if the tool had launched it.
            browser = self._browser
            why = ""
            if browser is not None and not _driver_is_dead(self._playwright):
                try:
                    _cdp_call(browser, browser._impl_obj.close)
                except TimeoutError:
                    why = "did not answer the disconnect from the attached Chrome"
                except Exception:  # noqa: BLE001 - the browser may already be gone
                    self._log_failure(
                        logging.DEBUG, "Could not disconnect from the attached Chrome"
                    )
            if why:
                self._discard_dead_driver(close_live_tab=False, why=why)
            elif _driver_is_dead(self._playwright):
                self._discard_dead_driver(close_live_tab=False)
            else:
                self._on_browser_lost()
            self._attached_url = None
            return
        if self._handoff:
            # No agent can take the tab again, so nobody would close it
            # later.  The daemon's service closes it: that needs no driver
            # and finds the tab wherever the agent went on from it.
            self._live_browser.close(self._handoff)
            keep_live_tab = True
        if _driver_is_dead(self._playwright):
            self._discard_dead_driver(close_live_tab=not keep_live_tab)
            return
        if self._live:
            self._detach_live(close_tab=not keep_live_tab)
            return
        pid = self._browser_pid
        identity = self._browser_identity
        watchdog: _Watchdog | None = None
        if self._context is not None or self._browser is not None:
            if _killable_live_pid(pid):
                watchdog = _Watchdog(
                    _CLOSE_WATCHDOG_SECS, _watchdog_kill_as, args=(self._guest, pid, identity)
                )
            else:
                watchdog = _Watchdog(
                    _CLOSE_WATCHDOG_SECS,
                    _kill_driver,
                    args=(self._playwright, _CLOSE_WATCHDOG_SECS, "Graceful browser close"),
                )
        try:
            if watchdog is not None:
                call_without_injection(watchdog.start)
            for obj in (self._context, self._browser):
                if obj is None:
                    continue
                if _driver_is_dead(self._playwright):
                    # A driver that died while the tool was idle is first
                    # noticed by the close before this one, which fails;
                    # the next call into it would never return.
                    self._discard_dead_driver(close_live_tab=False)
                    return
                try:
                    # The watchdog fires first; a driver that answers fails
                    # the close within a round trip of its kill.
                    _cdp_call(
                        obj,
                        obj._impl_obj.close,
                        timeout_secs=_CLOSE_WATCHDOG_SECS + _CDP_CALL_TIMEOUT_SECS,
                    )
                except TimeoutError:
                    self._discard_dead_driver(
                        close_live_tab=False, why="did not answer the graceful browser close"
                    )
                    return
                except Exception:
                    self._log_failure(
                        logging.WARNING,
                        "Graceful browser close failed; killing the Chromium "
                        "process if it survived",
                    )
        finally:
            if watchdog is not None:
                watchdog.end()
        self._kill_browser_process()
        self._on_browser_lost()

    def _discard_dead_driver(
        self, close_live_tab: bool, why: str = "exited under the browser tool"
    ) -> None:
        """Drop a Playwright whose driver process died, or stopped answering, under the tool.

        No graceful close goes to a dead driver (it would never return,
        see :func:`_driver_is_dead`): Chromium is killed directly when
        this tool launched it (in the Browser tab the browser is the
        daemon's and no pid is recorded), every reference is dropped and
        the driver stopped, so the next call starts a fresh driver and
        browser instead of wedging the task thread forever.  ``stop()``
        on a dead driver returns at once (its transport already finished);
        off the starting thread :func:`_stop_playwright` reaps it, and
        a driver that is alive but no longer answers is killed by its
        bounded stop.  A Stop landing on the way still stops the driver,
        which stays ``self._playwright`` until that stop has returned,
        as the browser's pid stays recorded until its kill has
        (:meth:`_kill_browser_process`): what a Stop leaves undone,
        :meth:`close` finds.

        Args:
            close_live_tab: In the Browser tab, also close this tool's tab
                on every surface -- through the daemon's service, the only
                way left without a driver.  False leaves it in front of
                the user (end of a task).
            why: What the driver did, for the log.
        """
        logger.warning("Playwright driver %s; discarding it and relaunching on the next call", why)
        playwright = self._playwright
        live_tab, self._live_tab = self._live_tab, None
        target, self._live_target = self._live_target, None
        try:
            if self._live and close_live_tab:
                try:
                    if live_tab is None and target is not None:
                        # A popup followed just before the driver died: the
                        # daemon knows the tab by the target id read at
                        # adoption -- from the moment its own client has
                        # attached to the popup, which may still be under way.
                        deadline = time.monotonic() + _LIVE_TAB_LOOKUP_SECS
                        while (
                            live_tab := self._live_browser.tab_for_target(target)
                        ) is None and time.monotonic() < deadline:
                            time.sleep(0.05)
                    if live_tab is None:
                        logger.warning(
                            "The Browser tab of the dead driver's page is unknown; it stays"
                        )
                    else:
                        self._live_browser.close(live_tab)
                except Exception:  # noqa: BLE001 - closed by the user meanwhile
                    self._log_failure(logging.DEBUG, "Could not close the Browser tab's page")
            self._kill_browser_process()
        finally:
            self._on_browser_lost()
            _stop_playwright(playwright)
            self._playwright = None

    def _kill_browser_process(self) -> None:
        """Ensure the recorded Chromium OS process is dead, escalating to signals.

        Called after the graceful Playwright close attempts.  Waits briefly
        for a clean exit, then sends SIGTERM and finally SIGKILL (after an
        identity check so a recycled PID is never signalled).  Without
        this, a close whose driver call raised (wedged connection,
        cross-thread greenlet error) silently leaked the Chromium process —
        the root cause of long-horizon tasks accumulating open browsers.
        The pid stays recorded until the process is known to be gone or
        killed: a Stop landing in the wait leaves it to the next call.
        """
        pid = self._browser_pid
        identity = self._browser_identity
        if _killable_live_pid(pid) and not _wait_pid_exit(pid, 2.0):
            logger.warning("Chromium (pid %d) survived graceful close", pid)
            # As the user of this tool: what it logs of a guest's browser is not the owner's.
            with user_context.use(self._guest):
                _terminate_pid_escalating(pid, identity)
        self._browser_pid = None
        self._browser_identity = None

    def _capture_browser_pid(self) -> None:
        """Record the OS PID of the just-launched Chromium main process.

        Read over a browser-level CDP session (``SystemInfo.getProcessInfo``),
        which a persistent context exposes through its ``browser`` as well.
        A recorded PID lets :meth:`_kill_browser_process` guarantee the
        process dies even when the graceful Playwright close fails.  The
        round trips go through :func:`_cdp_call`: the sync CDP API has
        no deadline, and a Chromium that wedges right after launch would
        otherwise pin the task thread here forever.
        """
        self._browser_pid = None
        self._browser_identity = None
        browser = self._browser or self._context.browser
        try:
            cdp = _cdp_call(browser, browser._impl_obj.new_browser_cdp_session)
            try:
                info = _cdp_call(browser, partial(cdp.send, "SystemInfo.getProcessInfo"))
            finally:
                try:
                    _cdp_call(browser, cdp.detach)
                except Exception:  # pragma: no cover — detach rarely fails
                    self._log_failure(logging.DEBUG, "CDP detach failed")
            for proc in info.get("processInfo", []):
                if proc.get("type") == "browser":
                    # A guest's Chromium tells its number inside its sandbox.
                    driver = self._playwright._impl_obj._connection._transport._proc.pid
                    with user_context.use(self._guest):
                        self._browser_pid = guest.browser_pid(driver, int(proc["id"]))
                    if self._browser_pid is not None:
                        self._browser_identity = _process_identity(self._browser_pid)
                    return
        except Exception:  # pragma: no cover — CDP rarely fails
            self._log_failure(logging.DEBUG, "CDP browser PID capture failed")

    def _ensure_browser(self) -> None:
        """Ensure a Playwright browser page is ready, installing Chromium if needed.

        Detects and recovers from a previously-crashed Chromium by tearing down
        stale references and relaunching. This handles the common case where
        "Google Chrome for Testing quit unexpectedly" leaves the tool with a
        dead page that would otherwise fail every subsequent call.

        Raises:
            guest.Refused: The call is made for a guest this browser is
                not for, or a guest's page was on an address a guest may
                not open (:meth:`_leave_refused_page`).
            RuntimeError: The interpreter's exit has closed the tool
                (:meth:`close`): no browser is opened after it.
        """
        caller = user_context.current()
        if caller is not None and caller != self._guest:
            raise guest.Refused("this browser is another user's")
        if self._exiting:
            raise RuntimeError(_EXITING)
        if self._is_alive():
            if not self._live:
                # What a hand-off kept for this browser, where a Stop cut
                # short the launch that was to take it.
                self._resume_parked_session()
                self._resume_stranded_session()
            self._leave_refused_page()
            return
        if _driver_is_dead(self._playwright):
            # Before anything consults the dead driver's local state
            # (``context.pages``, a Browser-tab connection that still
            # reads as connected): drop it, a fresh one starts below.  The
            # Browser tab it drove is closed, ``_attach_live`` opens a new
            # one rather than leaving the old one adrift in front of the
            # user.  On a hand-off the tab to close is the taken one,
            # which the branch below closes: the tab the tool is on may
            # be another one by now, the user's own.
            self._discard_dead_driver(close_live_tab=not self._handoff)
        if self._handoff:
            # The page the tool was on by way of a hand-off is gone (the
            # user closed the tab, it crashed, it could not be adopted, or
            # it was a popup that closed): the hand-off ends and no other
            # tab is opened for its page.  Browsing goes on in this tool's
            # own browser, launched below.
            self._close_browser_only()
            self._live, self._handoff = False, None
        if self._live:
            # The user closed the tab (or it crashed, or the browser exited):
            # open a new one.
            self._attach_live()
            return
        if self._page is not None and self._context is not None:
            try:
                pages = [
                    p for p in self._context.pages if not p.is_closed() and p not in self._crashed
                ]
            except Exception:  # pragma: no cover — context already dead
                self._log_failure(logging.DEBUG, "Exception caught")
                pages = []
            if self._attached_url is not None:
                # The user's other tabs, never their browser's own UI.
                pages = [p for p in pages if not _is_browser_ui(p)]
            if pages:
                self._adopt_page(pages[-1])
                return
        if self._attached_url is not None:
            # The driven tab's renderer crashed (only the page was dropped;
            # the connection and the user's other tabs are fine), or the
            # user's own browser exited or the connection dropped:
            # relaunching the stealth Chromium instead would silently swap
            # the logged-in session the agent was driving for a synthetic
            # profile, so fail with the way back.
            if self._page is None and self._context is not None:
                lost = "The attached tab crashed"
            elif self._page is not None and self._context is not None:
                lost = (
                    "The attached tab was closed and no other tab is open in that Chrome; "
                    "open one there"
                )
            else:
                lost = f"The Chrome at {self._attached_url} disconnected"
            raise RuntimeError(
                f'{lost}. Reconnect with attach_to_chrome("{self._attached_url}"), or call '
                "close_browser() to return to the built-in Chromium."
            )
        atexit.unregister(self.close)
        atexit.register(self.close, True)
        self._close_browser_only()

        # A launch that shows no window never raises one, so there is no
        # focus to save and restore.
        prev_app = None if self._headless else _get_frontmost_app()
        try:
            # Without a window anybody sees, Chrome's question before it
            # opens a desktop application's link would block the page.
            # Before the driver starts: the sandbox of a guest's driver
            # reads the folder of the stand-in, which is made here.
            sandboxed_env = self._browser_env()
            with user_context.use(self._guest):  # a guest's folder is in the store
                env = web_stealth.external_app_guard(
                    unattended=self._headless,
                    shim_dir=self._shim_dir(),
                    path=sandboxed_env.get("PATH"),
                )
            launcher = self._ensure_playwright().chromium
            # "No window" is implemented as a headed Chromium on a private
            # Xvfb display when one can be started: headless mode is the
            # first thing bot-protection scripts detect.  Real headless
            # is the fallback (macOS, Windows, Linux without Xvfb).
            with user_context.use(self._guest):  # a guest has no display
                display = web_stealth.virtual_display() if self._headless else None
            self._chromium_headless = self._headless and display is None
            self._user_agent_relearned = False
            channel = web_stealth.chrome_channel()
            kwargs: dict[str, Any] = {
                "headless": self._chromium_headless,
                # Google Chrome when installed; otherwise the "chromium"
                # channel selects the full Chromium binary, which headless
                # runs in Chrome's new headless mode (the same renderer as
                # a headed window) instead of the stripped-down
                # chrome-headless-shell.
                "channel": channel,
                "args": [
                    web_stealth.disabled_blink_features(unattended=self._headless),
                    "--no-first-run",
                    "--no-default-browser-check",
                    "--disable-breakpad",
                    "--noerrdialogs",
                    "--disable-dev-shm-usage",
                    f"--window-size={self.viewport[0]},{self.viewport[1]}",
                    # Without a GPU Chromium blocklists GL and ships no
                    # WebGL at all, which almost no human browser lacks
                    # and challenge scripts test first.  Off the
                    # blocklist it renders through Mesa's llvmpipe like
                    # any Linux desktop without a GPU.
                    "--ignore-gpu-blocklist",
                ],
            }
            if display is not None:
                env["DISPLAY"] = display
            # A server's UTC clock next to its address's region is a tell:
            # Chromium reports the zone of that region instead.
            zone = web_stealth.browser_timezone(machine_home() / "browser_timezone.json")
            if zone is not None:
                env["TZ"] = zone
            if self._guest is not None:
                kwargs["args"] += [*_guard_proxy_switches(), *_SANDBOXED_SWITCHES]
                # Always named: left out, it is the driver's, whose temp
                # folder is too deep in the store for Chromium's sockets.
                kwargs["env"] = {**sandboxed_env, **_SANDBOXED_ENV, **env}
            elif env:
                kwargs["env"] = {**child_environ(), **env}
            # Real headless mode reports ``HeadlessChrome``; the headed
            # string of this build, once known, is set with Chrome's own
            # switch (``_launch_browser`` learns it on the first launch).
            switch = web_stealth.user_agent_switch(channel) if self._chromium_headless else None
            if switch is not None:
                kwargs["args"].append(switch)

            if self._exiting:
                # The exit's close ran while the driver was starting: no
                # browser is asked for.
                raise RuntimeError(_EXITING)
            try:
                self._launch_browser(launcher, kwargs)
            except Exception as exc:  # pragma: no cover – Chromium pre-installed in CI
                message = str(exc)
                if (
                    "Executable doesn't exist" not in message
                    and "playwright install" not in message
                    and "patchright install" not in message
                ):
                    # Profile locks, missing display libraries, resource
                    # exhaustion, etc. — installing Chromium would not
                    # help and would only bury the real error.
                    raise
                if self._guest is not None:
                    # What is installed on the machine is its owner's matter.
                    raise RuntimeError(
                        "no browser is installed on this machine, and none is installed "
                        "for a guest: the first browser use of the machine's owner installs it"
                    ) from exc
                logger.info("Playwright Chromium not found, installing...")
                self._close_browser_only()
                _install_chromium()
                self._launch_browser(launcher, kwargs)
            if self._exiting:
                # The exit's close ran while this launch was under way and
                # found no browser to close yet.
                raise RuntimeError(_EXITING)
            # The tool's own session first: what a live tab of its own
            # carried was read after it.
            self._resume_parked_session()
            self._resume_stranded_session()
        except Exception:  # pragma: no cover — Playwright init failure
            if self._exiting:
                # No attempt follows the exit's close: what this one made
                # since (a browser, the driver, an ephemeral profile) goes,
                # also where the launch failed on the driver that close
                # stopped.
                self.close()
                raise RuntimeError(_EXITING) from None
            # Only the half-launched browser goes; the driver, the atexit
            # hook and an ephemeral profile stay for the next attempt.
            self._close_browser_only()
            raise
        finally:
            _activate_app(prev_app)

    def _clean_singleton_locks(self, profile_dir: str) -> None:
        """Remove stale Singleton* files from a previously crashed Chromium.

        Chromium writes Singleton{Lock,Cookie,Socket} when a persistent profile
        is opened. If the process dies without cleaning up, the next launch
        may fail or crash. Safe to call unconditionally — live Chromium
        recreates the files during startup.

        Args:
            profile_dir: The profile directory to clean.
        """
        for name in _SINGLETON_FILES:
            try:
                (Path(profile_dir) / name).unlink(missing_ok=True)
            except OSError:  # pragma: no cover — race with another launch
                self._log_failure(logging.DEBUG, "Exception caught")

    def _resolve_user_data_dir(self, held: ExitStack) -> str | None:
        """Return a profile directory not locked by another Chromium process.

        If ``self.user_data_dir`` is ``None``, returns ``None`` (non-persistent).
        If the configured directory is already locked by a live Chromium,
        numbered variants (``<dir>_1``, ``<dir>_2``, …) are tried until a
        free one is found.  Crashed or leaked Chromiums leave such
        variants behind with dead ``SingletonLock`` PIDs; every one of
        those is deleted on the way (whether or not the base profile is
        free) so escalation dirs cannot accumulate across crash/relaunch
        cycles.  Live profiles and lock-less directories are never
        touched.  An ephemeral profile is private to this process and
        is used as is.

        A numbered variant can be the profile of another tool as well
        (one given ``<dir>_1`` itself, or the directory that a link named
        ``<dir>_1`` leads to), whose launches hold the lock named for it
        (:meth:`_profile_lock`), not this tool's.  A variant is therefore
        looked at, deleted and chosen under that lock only, taken
        without waiting: one whose lock is held is the profile of a
        launch under way and is passed over, and so is one whose lock
        cannot be made.

        Args:
            held: Receives the lock of a variant that is chosen, to be
                kept until the browser has the profile open.

        Returns:
            An available profile directory path, or ``None`` to fall back to
            a non-persistent (temporary) context.
        """
        if not self.user_data_dir:
            return None
        if self._ephemeral:
            return self.user_data_dir
        in_use = self._profile_state(self.user_data_dir)[1]
        chosen = None if in_use else self.user_data_dir
        for i in range(1, 100):
            candidate = f"{self.user_data_dir}_{i}"
            if chosen is not None and not os.path.lexists(candidate):
                continue  # nothing to delete: no lock file for a variant that is not there
            lock = exclusive_file_lock(Path(f"{os.path.realpath(candidate)}.lock"), blocking=False)
            with ExitStack() as mine:
                try:
                    if not mine.enter_context(lock):
                        continue
                except OSError:  # it leads where no lock file can be made
                    self._log_failure(
                        logging.DEBUG, "Cannot lock the profile variant %s", self._logged(candidate)
                    )
                    continue
                pid, in_use = self._profile_state(candidate)
                if pid is not None and not in_use:
                    self._rmtree_logged(candidate)
                if chosen is None and not in_use:
                    chosen = candidate
                    held.enter_context(mine.pop_all())
        return chosen

    def _profile_state(self, profile: str) -> tuple[int | None, bool]:
        """:func:`_profile_lock_state` of *profile*, asked as the user of this tool."""
        with user_context.use(self._guest):
            return _profile_lock_state(profile, self._tmp_dir)

    def _rmtree_logged(self, path: str, wait: float = 0.0) -> None:
        """Remove the profile *path* recursively, logging a WARNING if it survives.

        Args:
            path: Directory to delete.
            wait: Seconds its files may stay in use on Windows
                (:func:`_rmtree_when_free`): the profile of a browser
                that was ended just before.
        """
        try:
            _rmtree_when_free(path, wait)
        except FileNotFoundError:
            return
        except OSError:  # pragma: no cover — permissions/filesystem races
            # The error names a file of the profile, some of which are named for a site.
            self._log_failure(
                logging.WARNING, "Failed to remove profile directory %s", self._logged(path)
            )
        if os.path.exists(path):  # pragma: no cover — partial deletion is rare
            logger.warning("Profile directory %s still exists after removal", self._logged(path))

    @contextmanager
    def _profile_lock(self) -> Iterator[None]:
        """Hold the machine-wide lock over this tool's profile family for the block.

        The profile directory (and its ``_N`` escalation variants) is
        shared by every kiss process on the machine, so the
        check-then-use sequence in :meth:`_launch_browser` must be
        atomic across *processes*: otherwise two of them both see a
        lock-free profile, the second deletes the first's live
        ``SingletonLock``, and Chromium either opens one profile twice
        (corrupting the stored logins) or aborts with "Failed to create
        a ProcessSingleton for your profile directory".  Threads of one
        process are excluded the same way: each holder opens its own
        file description.

        One lock file sits beside the base profile and therefore covers
        every escalation variant derived from it (a variant that is the
        profile of another tool too has that tool's lock as well,
        :meth:`_resolve_user_data_dir`).  It is named for the
        directory the profile path resolves to: named for the path as
        given, a profile and a symlink to it were guarded by two locks,
        and a launch through the link opened the profile another launch
        had chosen and was about to clean.  The file named for the path
        as given is locked as well, and first: it is the only one a kiss
        daemon from before that change locks, and an upgrade leaves such
        a daemon running beside this one for a while.  The resolved name
        is the last lock any holder takes, so no two wait for each
        other.  Where both names are one file (no link at the end of the
        path) it is locked once: a second open would wait for the first.

        Each wait is bounded by ``_PROFILE_LOCK_TIMEOUT_SECS`` so it polls
        in Python, where a Stop injected into the task thread lands at
        once; an unbounded wait sits in one kernel ``flock`` call that no
        Stop can interrupt while a holder wedged in Playwright keeps the
        file.  On timeout the ``TimeoutError`` (naming the lock file)
        surfaces as the tool's ``Error <context>: ...`` string.

        Nothing is locked when this tool uses no persistent profile or
        an ephemeral one (nobody else can open it, and the lock file
        would outlive the directory).

        Raises:
            TimeoutError: A lock file was still held by another process
                after ``_PROFILE_LOCK_TIMEOUT_SECS``.
        """
        if not self.user_data_dir or self._ephemeral:
            yield
            return
        given = Path(f"{self.user_data_dir}.lock")
        resolved = Path(f"{os.path.realpath(self.user_data_dir)}.lock")
        with exclusive_file_lock(given, timeout=_PROFILE_LOCK_TIMEOUT_SECS):
            second = (
                nullcontext()
                if resolved.exists() and resolved.samefile(given)
                else exclusive_file_lock(resolved, timeout=_PROFILE_LOCK_TIMEOUT_SECS)
            )
            with second:
                yield

    def _launch_browser(self, launcher: Any, kwargs: dict[str, Any]) -> None:
        if self._ephemeral and self._ephemeral_dir is None:
            # A guest's is in the guest's store, like the profile of a launch
            # that finds every profile busy (the driver makes that one in
            # its temp folder, :meth:`_start_playwright`).
            self._ephemeral_dir = tempfile.mkdtemp(prefix="kiss_web_profile_", dir=self._tmp_dir)
            self.user_data_dir = self._ephemeral_dir
        with self._profile_lock(), ExitStack() as held:
            effective_dir = self._resolve_user_data_dir(held)
            if effective_dir:
                Path(effective_dir).mkdir(parents=True, exist_ok=True)
                self._clean_singleton_locks(effective_dir)
                launcher = self._driver_for(effective_dir, launcher)
                launch = partial(
                    launcher.launch_persistent_context,
                    effective_dir,
                    **kwargs,
                    **self._context_args(),
                    timeout=_LAUNCH_TIMEOUT_MS,
                )
                self._context = self._driver_call(launch, _LAUNCH_TIMEOUT_MS, "Browser launch")
                self._capture_browser_pid()
                page = self._context.pages[0] if self._context.pages else self._new_page()
            else:
                launcher = self._driver_for("", launcher)
                launch = partial(launcher.launch, **kwargs, timeout=_LAUNCH_TIMEOUT_MS)
                self._browser = self._driver_call(launch, _LAUNCH_TIMEOUT_MS, "Browser launch")
                self._capture_browser_pid()
                self._context = self._driver_call(
                    partial(self._browser.new_context, **self._context_args()),
                    _ACTION_TIMEOUT_MS,
                    "Opening a browser context",
                )
                page = self._new_page()
        self._driver_call(
            partial(self._context.route, _ACCOUNTS_GOOGLE_URL_RE, _abort_route),
            _ACTION_TIMEOUT_MS,
            "Installing a route",
        )
        self._context.on("close", self._on_browser_lost)
        self._adopt_page(page)
        self._settle_fresh_window()
        if self._chromium_headless:
            self._reconcile_headless_user_agent(launcher, kwargs)

    def _settle_fresh_window(self) -> None:
        """Make the fresh window show its blank page before the agent's first page.

        Observed: after a watchdog kill and relaunch on Xvfb, a first
        page whose ``mousemove`` handler spins forever
        (``test_webuse_unresponsive_page_timeout``'s ``/wheelwedge``)
        wedged the renderer before any tool-issued input, so every later
        read timed out — unless the fresh window's ``about:blank`` was
        read first.  Any renderer round trip on the blank page (an
        evaluation, ``title()``, a screenshot) prevents it; a sleep or a
        ``goto("about:blank")`` does not.  The suspected mechanism is one
        stray ``mousemove`` from the window system (the Xvfb pointer sits
        at the screen centre, over the window) delivered to the first
        document the window renders; this bounded ``_read_page`` makes
        that document the blank page rather than the agent's first page.
        Until the native user-agent switch, the launch-time
        ``navigator.userAgent`` read did this by accident in every mode.
        """
        try:
            self._read_page(self._page, "() => [document.readyState]")
        except Exception:  # pragma: no cover — a fresh blank page rarely fails to answer
            self._log_failure(logging.DEBUG, "Could not settle the fresh browser window")

    def _reconcile_headless_user_agent(self, launcher: Any, kwargs: dict[str, Any]) -> None:
        """Relaunch a real-headless browser so it reports its headed user agent.

        Headless Chromium advertises ``HeadlessChrome/<version>``, which
        sites treat as a bot signal.  Rewriting it from inside the page
        is a tell of its own (``navigator.appVersion`` keeps the raw
        token, the redefined property is detectable), and Cloudflare's
        managed challenge rejected every such browser; Chrome's own
        ``--user-agent`` switch sets the header, ``navigator.userAgent``
        and ``navigator.appVersion`` consistently (see
        :func:`web_stealth.headed_user_agent`).  The headed string is only
        known once a browser of this build has reported its own, so the
        first headless launch in the process is asked and relaunched;
        later launches get the switch up front
        (:func:`web_stealth.user_agent_switch`).  A launch whose switch
        names another major version than the browser (Chrome updated
        under the running daemon) forgets the string and relaunches
        without the switch, which learns the new one — once per launch,
        so a build whose own string never matches its version is kept
        rather than relaunched forever.

        Args:
            launcher: The Playwright browser type that launched the browser.
            kwargs: The launch arguments, extended with (or stripped of)
                the switch for the relaunch.
        """
        channel = str(kwargs["channel"])
        switch = next((arg for arg in kwargs["args"] if arg.startswith("--user-agent=")), None)
        if switch is not None:
            version = self._browser_version()
            if (
                self._user_agent_relearned
                or version is None
                or web_stealth.user_agent_matches_version(switch, version)
            ):
                return
            logger.info("remembered user agent is for another Chromium build; relearning")
            self._user_agent_relearned = True
            web_stealth.forget_user_agent(channel)
            self._close_browser_only()
            kwargs["args"] = [arg for arg in kwargs["args"] if arg != switch]
            self._launch_browser(launcher, kwargs)
            return
        try:
            # Bounded like every other page read (``_read_page``), not a
            # bare ``evaluate`` with no timeout.
            user_agent = str(self._read_page(self._page, "() => [navigator.userAgent]")[0])
        except Exception:  # pragma: no cover — evaluate on a fresh page rarely fails
            self._log_failure(logging.DEBUG, "Could not read the headless user agent")
            return
        headed = web_stealth.headed_user_agent(user_agent)
        if headed is None:
            return
        web_stealth.remember_user_agent(channel, headed)
        logger.info("relaunching headless Chromium with its headed user agent")
        self._close_browser_only()
        kwargs["args"] = [*kwargs["args"], f"--user-agent={headed}"]
        self._launch_browser(launcher, kwargs)

    def _browser_version(self) -> str | None:
        """Return the running browser's version string, or ``None`` if unknown."""
        try:
            browser = self._browser
            if browser is None and self._context is not None:
                browser = self._context.browser
            return None if browser is None else str(browser.version)
        except Exception:  # pragma: no cover — driver-side failure only
            self._log_failure(logging.DEBUG, "Could not read the browser version")
            return None

    def _page_title(self, page: Any) -> str:
        """Return *page*'s title without hanging on an unresponsive renderer.

        Playwright's ``Page.title()`` accepts no timeout: it waits for the
        frame's execution context to answer, which never happens while the
        renderer main thread is busy (e.g. a page script that spins forever
        after ``goto`` timed out on ``domcontentloaded``). That froze a
        task inside ``get_page_content`` indefinitely.
        ``Locator.evaluate(timeout=...)`` is not a fix either: its timeout
        bounds only element-handle resolution, so a page that shadows
        ``document.title`` with a never-returning getter hangs the
        evaluation phase forever.  ``wait_for_function``'s timeout is
        enforced by the driver-side progress controller for the whole
        operation — it raises ``TimeoutError`` on schedule even while the
        renderer is wedged inside the evaluated expression.  The title is
        wrapped in a list so an empty title is still truthy and resolves
        immediately; ``polling=100`` (not the default ``raf``) so
        throttled background tabs still answer.  Works for SVG and other
        non-HTML documents (``document.title`` is defined for them).  The
        follow-up ``json_value()`` is bounded by :meth:`_read_page`: a
        getter that answers at once with an object whose own getter
        never returns passes the first wait and wedges the serialization.
        A hostile getter still leaves the renderer spinning after the
        bounded error (its loop never exits); ``close_browser()`` is the
        agent's escape hatch, exactly as for any other wedged page.
        """
        return str(self._read_page(page, "() => [document.title]")[0])

    def _read_page(self, page: Any, expression: str, arg: Any = None) -> Any:
        """Evaluate *expression* (a function returning a non-empty list) on *page*.

        ``wait_for_function`` (not ``evaluate``) bounds the read (see
        :meth:`_page_title`); ``polling=100`` so throttled background
        tabs still answer.  It also survives navigations: Playwright
        re-arms it in the new document.  The follow-up ``json_value()``
        does not.  A page that navigates itself — a Cloudflare challenge
        reloading the real page once its checks pass, a redirecting
        landing page — can destroy the execution context between the two
        calls, which surfaced as ``Error navigating to ...:
        JSHandle.json_value: Execution context was destroyed``.  The read
        is then repeated on the new document, following up to
        ``_PAGE_READ_NAVIGATIONS`` navigations in a row (a challenge page
        that reloads into the real page, which then redirects again).

        ``json_value()`` is a second renderer round trip with no deadline
        of its own: serializing the answer runs the page's getters, and a
        value whose getter never returns (or a renderer that wedged in
        between) would hang it forever.  It runs under what is left of
        the read's deadline (never less than :data:`_CDP_CALL_TIMEOUT_SECS`)
        through :func:`_cdp_call`, and the handle it leaves in the driver
        is released with the same bound (:meth:`_dispose_handle`).

        Args:
            page: The Playwright page to read.
            expression: JavaScript function source returning a list.
            arg: Optional argument passed to the function.

        Returns:
            The list the expression returned, as Python values.

        Raises:
            TimeoutError: The serialization of the answer did not finish
                within the read's deadline.
        """
        for attempt in range(_PAGE_READ_NAVIGATIONS + 1):
            deadline = time.monotonic() + _PAGE_READ_TIMEOUT_MS / 1000
            try:
                handle = _wait_for_function(page, expression, arg, _PAGE_READ_TIMEOUT_MS)
                try:
                    return _cdp_call(
                        page,
                        handle.json_value,
                        timeout_secs=max(deadline - time.monotonic(), _CDP_CALL_TIMEOUT_SECS),
                    )
                except TimeoutError:
                    raise TimeoutError(
                        f"Timeout {_PAGE_READ_TIMEOUT_MS}ms exceeded: the page did not hand "
                        "over its answer (a getter that never returns?)"
                    ) from None
                finally:
                    self._dispose_handle(page, handle)
            except web_stealth.playwright_api().Error as exc:
                # A page that keeps navigating surfaces its error like any other.
                if (
                    "Execution context was destroyed" not in str(exc)
                    or attempt == _PAGE_READ_NAVIGATIONS
                ):
                    raise
                self._log_failure(
                    logging.DEBUG, "page navigated under the read; reading the new document"
                )
                page.wait_for_load_state("domcontentloaded", timeout=_PAGE_READ_TIMEOUT_MS)
        raise AssertionError("unreachable")  # pragma: no cover

    def _dispose_handle(self, page: Any, handle: Any) -> None:
        """Release the temporary ``JSHandle`` *handle* of a page read, with a deadline.

        ``wait_for_function`` returns a handle that ``json_value()`` leaves
        registered in the driver's connection, where Python's garbage
        collector never reaches it: every title, tree, viewport, challenge
        or liveness read would otherwise keep one for the life of the page.
        The release is a renderer round trip of its own, so it runs through
        :func:`_cdp_call`; a page whose context is gone or whose renderer
        no longer answers fails or times it out, which is logged and
        ignored (the handle dies with the page).

        Args:
            page: The sync Playwright page the handle belongs to.
            handle: The ``_impl`` ``JSHandle`` to release.
        """
        try:
            _cdp_call(page, handle.dispose)
        except Exception:  # noqa: BLE001 - context gone, renderer wedged, driver dead
            self._log_failure(logging.DEBUG, "Could not release a page-read handle")

    def _require_responsive_renderer(self) -> None:
        """Raise ``TimeoutError`` unless the page's renderer answers promptly.

        ``keyboard.press``/``keyboard.type``, ``mouse.move``/``mouse.wheel``
        and ``Locator.count`` have no timeout parameter and block for as
        long as the renderer stays silent. Call this right before them so
        an already-unresponsive page turns into a fast, clean tool error
        (browser kept alive) instead of a tool call that never returns.
        The probe cannot bound the input call itself — a page whose event
        handler wedges the renderer in response to our input passes the
        probe first — so the callers also wrap the input in
        :meth:`_input_hang_watchdog`.
        """
        handle = _wait_for_function(self._page, "() => 1", None, _PAGE_READ_TIMEOUT_MS)
        self._dispose_handle(self._page, handle)

    def _input_hang_watchdog(
        self, operation: Callable[[], Any], deadline_secs: float = _INPUT_WATCHDOG_SECS
    ) -> Any:
        """Run *operation*, a raw input call, cut off if it outlives *deadline_secs*.

        Raw input operations (``keyboard.press``/``type``,
        ``mouse.move``/``wheel``) carry no timeout in the Playwright
        protocol, so a page event handler that enters ``while(true)`` on
        ``keydown``/``mousemove``/``wheel`` blocks them forever — after the
        pre-input liveness probe already passed.  Killing the browser
        process unwedges the pending driver call (it raises), the tool
        returns its documented error string, and the next tool call
        relaunches a fresh browser via ``_ensure_browser``.  A page in
        that state is permanently wedged, so losing the session is the
        correct recovery, exactly like the graceful-close watchdog.  In
        a Chrome the user started (``attach_to_chrome``) the tool's own
        Node driver is killed instead (:func:`_kill_driver`): the user's
        browser is never signalled, and the next call reports the lost
        connection with the way back.  The driver is also what goes when
        no browser pid is known (its capture at launch timed out, a
        tolerated failure): the Chromium it launched exits with it.
        Every recovery that leaves the driver alone needs it to end the
        call, so a failsafe kills the driver
        :data:`_INPUT_DRIVER_GRACE_SECS` after the deadline; it is the
        only bound of a Browser-tab page whose tab id is unknown.

        The watchdogs are armed and ended by :func:`_under_timer`: a
        ``with`` block cannot guarantee the cancel against a Stop.

        Args:
            operation: The guarded raw input call.
            deadline_secs: Seconds *operation* may run before the
                watchdog fires.  Callers whose legitimate duration scales
                with input size (``type_text`` delay, ``scroll`` steps)
                pass a proportionally larger deadline.

        Returns:
            *operation*'s result.
        """
        failsafe_secs = deadline_secs + _INPUT_DRIVER_GRACE_SECS
        failsafe = _Watchdog(
            failsafe_secs, _kill_driver, args=(self._playwright, failsafe_secs, "Raw browser input")
        )
        guarded = partial(_under_timer, failsafe, operation)
        if self._attached_url is not None:
            timer = _Watchdog(deadline_secs, _kill_driver, args=(self._playwright, deadline_secs))
        elif self._live:
            # The browser is the user's: the daemon's service stops the
            # hung script (and closes only that tab if it stays wedged,
            # which is this thread's to see once the call is back).
            tab_id = self._live_tab_id()
            if tab_id is None:
                return guarded()
            timer = _Watchdog(deadline_secs, self._live_browser.interrupt, args=(tab_id,))
            result = _under_timer(timer, guarded)
            if timer.acted:
                self._close_tab_left_wedged(tab_id)
            return result
        elif not _killable_live_pid(self._browser_pid):
            timer = _Watchdog(
                deadline_secs,
                _kill_driver,
                args=(self._playwright, deadline_secs, "Raw browser input"),
            )
        else:
            pid, identity = self._browser_pid, self._browser_identity
            timer = _Watchdog(
                deadline_secs,
                _watchdog_kill_as,
                args=(self._guest, pid, identity, "Raw browser input", deadline_secs),
            )
        return _under_timer(timer, guarded)

    def _close_tab_left_wedged(self, tab_id: str) -> None:
        """Have the Browser tab *tab_id* closed unless its page answers, its script stopped.

        The service stopped the script that hung a raw input call
        (:meth:`_input_hang_watchdog`), and the call came back.  The
        page may not have: a task the stopped handler had queued hangs
        it again.  The service closes a page that stays wedged only
        while the hung call lasts (afterwards it cannot tell that task
        from the script of this tool's next call, whose page a close
        must not take), so whenever the stop freed the call first the
        wedged tab stayed open for good.  On this thread the next call
        has not begun: what was queued gets
        :data:`_STOPPED_SCRIPT_SETTLE_MS` to start, and a page that
        does not answer a read after that is lost; only its tab goes.

        The service closes the tab on its own loop, where the close
        may wait its turn until this tool's next call is under way:
        the tool gives the tab up first, so that call opens a fresh
        one instead of running on a page about to be closed.

        Raises:
            RuntimeError: The page did not answer; its tab is being closed.
        """
        self._pause(_STOPPED_SCRIPT_SETTLE_MS)
        try:
            self._require_responsive_renderer()
        except (TimeoutError, web_stealth.playwright_api().TimeoutError) as exc:
            self._detach_live(close_tab=False)
            self._live_browser.close(tab_id)
            raise RuntimeError(
                "The page stayed unresponsive after its hung script was stopped; "
                "its Browser tab is being closed."
            ) from exc

    def _ensure_playwright(self) -> Any:
        """The Playwright driver (``self._playwright``), started first when there is none."""
        if self._playwright is None:
            self._start_playwright()
        return self._playwright

    def _start_playwright(self) -> Any:
        """Start a Playwright driver, keep it as ``self._playwright`` and return it.

        ``start()`` returns once the driver it spawned has answered the
        handshake.  One that has not within :data:`_DRIVER_START_SECS` is
        killed (:func:`_kill_starting_driver`), which fails the start
        instead of waiting for good.  A Stop injected meanwhile is raised once the
        start has ended
        (:func:`~kiss.core.tool_interrupt.call_without_injection`).
        Raised inside the start, which runs asyncio's and Playwright's
        code on this thread, it lost what that code had in hand (the
        pidfd asyncio had just opened on the driver stayed open), and a
        ``ToolCallInterrupted`` that landed in a task of the loop stayed
        with that task, as asyncio lets only ``KeyboardInterrupt`` and
        ``SystemExit`` out of one (the start then waited out its
        watchdog and failed with another error).  The Stop is no later
        for it: the thread waits in the loop's select until the driver
        answers or is killed, and an injected exception lands only
        then.  A start that does not return (that failure, the Stop, or
        the ``KeyboardInterrupt`` of a ``SIGINT``, which nothing holds
        back) leaves a driver no Playwright object owns and no
        ``close()`` could find: it is ended here with the start's event
        loop (:func:`_end_start`), also when it was interrupted before
        the transport had kept the driver it spawned
        (:func:`_keep_spawned_driver`).

        A guest's driver is no helper of the daemon
        (:func:`kiss.core.guest.helper`): the pages its browser opens
        are the guest's choice, so it starts inside the guest's sandbox
        (:meth:`_driver_command`), and the Chromium it launches with
        it.  It gets none of the machine's API keys, and its temp
        folder is one of the guest's store
        (:func:`web_stealth.start_driver`): what it makes there itself
        (the files of downloads, the profile of a launch that found
        every profile busy) stays with the guest's profiles.
        """
        manager = web_stealth.playwright_api().sync_playwright()
        # Until the handshake there is no Playwright object: the driver's
        # process hangs off the manager, where ``_kill_driver`` finds it.
        starting = SimpleNamespace(_impl_obj=manager, stop=manager.__exit__)
        timer = _Watchdog(
            _DRIVER_START_SECS, _kill_starting_driver, args=(starting, _DRIVER_START_SECS)
        )
        start = partial(call_without_injection, manager.start)
        if self._tmp_dir is not None:
            os.makedirs(self._tmp_dir, mode=0o700, exist_ok=True)
            if self._sandbox_profile is None:
                # The profile the first launch opens unless another browser has it.
                named = not self._ephemeral and self.user_data_dir
                self._sandbox_profile = named or ""
            start = partial(web_stealth.start_driver, start, {}, self._driver_command)
        try:
            with user_context.use(self._guest):
                self._playwright = _under_timer(timer, start)
        except BaseException:
            _end_start(starting)
            raise
        finally:
            self._sandbox_folder = self._started_for()
        return self._playwright

    def _started_for(self) -> tuple[int, int] | None:
        """Let go of the folder held for a driver's start; return which folder its sandbox has.

        The launcher looked for the profile folder by its name after
        the folder was held (:meth:`_driver_command`).  While it is held
        no folder made later has its number, so a name that leads to
        it now leads to the held folder itself, and did when the
        launcher looked: a deleted folder does not come back, and
        nothing renames a profile folder away and back.  The sandbox
        has it then.  A name that leads elsewhere, or nowhere, tells
        that the folder was deleted meanwhile (the launch of another
        browser clears away the profile a dead one left): the sandbox
        may have none.

        Returns:
            What tells the folder (:func:`_folder_identity`); ``None``
            when none was held or it is not known what the sandbox has.
        """
        held, self._starting_folder = self._starting_folder, None
        if held is None:
            return None
        try:
            status = os.fstat(held)
            folder = status.st_dev, status.st_ino
            return folder if _folder_identity(self._sandbox_profile or "") == folder else None
        finally:
            os.close(held)

    def _driver_command(
        self, argv: list[str], env: dict[str, str]
    ) -> tuple[list[str], dict[str, str], str | None]:
        """How a guest's driver is started: inside the guest's sandbox.

        The sandbox writes the browser's temp folder and one profile
        folder (:attr:`_sandbox_profile`), reads the folder of the
        ``xdg-settings`` stand-in, and holds whatever the driver starts
        (:func:`kiss.core.guest.browser_command`).

        Args:
            argv: The command the package starts its driver with.
            env: What the package adds to the driver's environment.

        Returns:
            The command, the environment and the folder to start it in.
        """
        write = [folder for folder in (self._tmp_dir, self._sandbox_profile) if folder]
        with user_context.use(self._guest):
            command = guest.browser_command(argv, env, write, [str(self._shim_dir())])
        # The launcher finds the profile folder by its name a moment from now.
        self._starting_folder = _hold_folder(self._sandbox_profile or "")
        return command

    def _driver_for(self, profile: str, launcher: Any) -> Any:
        """Return the launcher of a driver whose browser can open *profile*.

        That is *launcher* for the owner.  The sandbox of a guest's
        driver writes the folders that were named when it started, and
        a launch picks its profile later: the one of the tool, or a
        numbered sibling when another browser has that one.  A driver
        that was started for another folder is stopped and one started
        for *profile*: for another name, for a folder that has been
        deleted since and made again at its name (the sibling a
        browser that died left behind), which the sandbox does not
        know, and when it is not known which folder the sandbox has
        (:meth:`_started_for`).  A launch that found every profile
        busy has a throwaway profile in the temp folder: its driver
        writes that folder alone, not the profile another browser has
        open.

        Args:
            profile: The profile folder of the launch; ``""`` for none.
            launcher: The ``chromium`` of the running driver.

        Returns:
            The ``chromium`` to launch with.
        """
        if self._guest is None or self._ephemeral:
            return launcher
        known = self._sandbox_folder
        if profile == self._sandbox_profile and (
            not profile or (known is not None and known == _folder_identity(profile))
        ):
            return launcher
        _stop_playwright(self._playwright)
        self._playwright = None
        self._sandbox_profile = profile
        return self._start_playwright().chromium

    def _browser_env(self) -> dict[str, str]:
        """The environment a guest's Chromium starts with; empty for the owner's own."""
        if self._tmp_dir is None:
            return {}
        with user_context.use(self._guest):
            return guest.browser_env(self._tmp_dir)

    def _shim_dir(self) -> Path:
        """Where the ``xdg-settings`` stand-in of this browser is kept.

        The owner's in the machine home.  A guest's in the guest's
        store, beside the browser's temp folder: the browser's sandbox
        reads the folder and cannot write it.
        """
        home = Path(self._tmp_dir).parent if self._tmp_dir is not None else machine_home()
        return home / web_stealth.SHIM_DIR_NAME

    def _driver_call(self, call: Callable[[], Any], timeout_ms: float, operation: str) -> Any:
        """Run *call*, a request to the driver, ended on this side if the driver stalls.

        The driver enforces a request's timeout, and answers a request
        that has none within moments; one that no longer answers does
        neither, and the sync call waited on it for good.  Such a driver
        is killed a round trip after *timeout_ms* (:func:`_kill_driver`),
        which fails the pending call with its usual error; the next tool
        call relaunches.

        Args:
            call: The sync API call.
            timeout_ms: The request's timeout in milliseconds, the one
                the driver was given with it (how long a request without
                one may take at most).
            operation: Human-readable name of the request, for the log.

        Returns:
            What *call* returned.
        """
        secs = timeout_ms / 1000 + _CDP_CALL_TIMEOUT_SECS
        timer = _Watchdog(secs, _kill_driver, args=(self._playwright, secs, operation))
        return _under_timer(timer, call)

    def _pause(self, ms: float) -> None:
        """Wait *ms* milliseconds while the page's events keep being handled."""
        self._driver_call(partial(self._page.wait_for_timeout, ms), ms, "A pause")

    def _new_page(self) -> Any:
        """Open a tab in the context (a request without a timeout of its own)."""
        return self._driver_call(self._context.new_page, _ACTION_TIMEOUT_MS, "Opening a tab")

    def _goto(self, url: str, wait_until: str = "domcontentloaded") -> Any:
        """Open *url* in the active tab within the navigation's 30 s; return its response.

        Raises:
            guest.Refused: The browser is a guest's and *url* is not an
                address a guest may open (:func:`_guest_address`).
        """
        if self._guest is not None:
            url = _guest_address(url)
        goto = partial(self._page.goto, url, wait_until=wait_until, timeout=30000)
        return self._driver_call(goto, 30000, "Navigation")

    def _leave_refused_page(self) -> None:
        """Take a guest's page off an address a guest may not open, wherever it came by it.

        Every navigation the tool makes is judged before it is made
        (:meth:`_goto`); this is for what the browser does by itself.
        Called before a page is read: when a tool call begins and before
        the page's tree is taken.

        Raises:
            guest.Refused: The page was on such an address; it shows a
                blank page now.
        """
        if self._guest is None or self._page is None:
            return
        scheme = _scheme(str(self._page.url))
        # A tab that has loaded nothing yet names no address at all.
        if not self._page.url or scheme in _GUEST_SCHEMES or scheme == _ERROR_PAGE_SCHEME:
            return
        self._goto("about:blank")
        raise guest.Refused(f"{_WEB_ONLY}; the page had gone to a {scheme}: address and was left")

    def _move_mouse_to(self, x: float, y: float) -> bool:
        """Move the pointer to (*x*, *y*) along a curved, decelerating path.

        Playwright's ``click()`` teleports the pointer onto the target,
        which behavioural bot detectors score as automation.  The path
        starts at the last position this tool moved to (or a random
        point of the viewport right after a launch).  Callers hold
        :meth:`_input_hang_watchdog` because ``mouse.move`` has no timeout.

        A move is acknowledged by the renderer of the frame under the
        pointer, which for an iframe of another site is not the page's
        own.  One that never answers (a script that does not return)
        held the move of a path that merely crossed it until the
        watchdog killed the browser, under a page that was answering
        all along, and the click failed for it.  Each move therefore
        gets a round trip (:meth:`_pointer_step`).  When such a frame
        holds one, the path ends there and the pointer goes straight
        to the target, the way Playwright's own click puts it; what is
        under the target then decides, as it did.

        Args:
            x: Target x in viewport CSS pixels.
            y: Target y in viewport CSS pixels.

        Returns:
            Whether what is at the target took the pointer: ``False``
            when that is a frame that does not answer, in a page that
            does.  Raw input sent there next is held as the move was.
        """
        if self._mouse_xy is None:
            vw, vh = self._viewport_size()
            self._mouse_xy = (
                random.uniform(vw * 0.2, vw * 0.8),
                random.uniform(vh * 0.2, vh * 0.8),
            )
        taken = True
        for px, py in web_stealth.mouse_path(self._mouse_xy, (x, y)):
            if not self._pointer_step(px, py, steps=2):
                logger.debug("a frame under the pointer's path does not answer; path cut short")
                taken = self._pointer_step(x, y, steps=1)
                break
        self._mouse_xy = (x, y)
        return taken

    def _pointer_step(self, x: float, y: float, steps: int) -> bool:
        """Move the pointer to (*x*, *y*) and tell whether what is there took the move.

        The move gets a round trip to be acknowledged.  One that is not
        is given up (:func:`_cdp_call`): the events of it the browser
        has dispatched stay with the frame that does not take them.
        Whose frame that is, the page tells.  One that does not answer
        either was wedged by the move (a ``mousemove`` handler of its
        own that never returns): the move is sent again without a
        deadline, raw input that hangs, which the caller's watchdog
        ends as it ends any other.

        Args:
            x: Target x in viewport CSS pixels.
            y: Target y in viewport CSS pixels.
            steps: How many events the move is made of (Playwright
                spreads them evenly from where it last put the pointer).

        Returns:
            ``False`` when the move was not acknowledged within
            :data:`_CDP_CALL_TIMEOUT_SECS` although the page answers:
            the frame under the pointer has a renderer of its own,
            which does not.
        """
        try:
            _cdp_call(self._page, partial(self._page.mouse._impl_obj.move, x, y, steps=steps))
            return True
        except TimeoutError:
            pass
        try:
            self._require_responsive_renderer()
        except (TimeoutError, web_stealth.playwright_api().TimeoutError):
            self._page.mouse.move(x, y, steps=steps)
            return True
        return False

    def _human_click(self, locator: Any, hover_only: bool = False) -> None:
        """Click (or only hover) *locator* the way a person does.

        Scrolls the element into view, glides the pointer onto a random
        point near its middle, pauses, then presses for 45-140 ms.  The
        press itself goes through Playwright's ``click``/``hover`` so its
        actionability checks (visible, stable, enabled, receives events)
        still apply; when the chosen point is not hittable within 5 s
        (e.g. the gap between two lines of a wrapped link) the plain
        centre click is used, exactly as before.  Only a hover onto the
        point is bounded that way: a click's own timeout also covers the
        navigation it starts, and a slow form submission must not be
        submitted again at the centre.  A hover, not a ``trial`` click:
        the driver carries a trial's press out for real and keeps it
        from the page with a listener, which a trial ended by its
        timeout in the middle of the press withdrew ahead of the rest of
        it, a click the page took and this method then issued again.
        The click is issued once.  An element without a rendered box is
        clicked the plain way straight away.  Every one of these requests,
        the click and the hover themselves included, ends on this side
        when the driver stalls (:meth:`_driver_call`).

        Args:
            locator: Playwright locator of the element.
            hover_only: Move onto the element without pressing.
        """
        press_ms = random.randint(45, 140)
        api = web_stealth.playwright_api()
        # Probe before the glide, outside the fallback below: a wedged
        # renderer must surface as a 10 s error, not as a glide failure
        # followed by a 30 s plain click on the same page.
        self._require_responsive_renderer()
        try:
            position = self._glide_onto(locator)
        except api.Error:
            # A navigation in flight (e.g. a site's client-side redirect
            # right after load) destroys the element's context mid-glide;
            # Playwright's plain click below retries through that.
            self._log_failure(logging.DEBUG, "pointer glide failed; falling back to plain click")
            position = None
        if position is not None:
            try:
                self._driver_call(
                    partial(locator.hover, position=position, timeout=5000), 5000, "Hover"
                )
                if hover_only:
                    return
            except api.TimeoutError:
                self._log_failure(logging.DEBUG, "point not hittable; falling back to centre click")
                position = None
        if hover_only:
            action = partial(locator.hover, timeout=_ACTION_TIMEOUT_MS)
        else:
            action = partial(
                locator.click, position=position, delay=press_ms, timeout=_ACTION_TIMEOUT_MS
            )
        self._driver_call(action, _ACTION_TIMEOUT_MS, "Hover" if hover_only else "Click")

    def _glide_onto(self, locator: Any) -> dict[str, float] | None:
        """Scroll *locator* into view and glide the pointer onto it.

        Args:
            locator: Playwright locator of the element.

        Returns:
            The chosen point as an offset inside the element (for
            ``click(position=...)``), or ``None`` when the element has no
            rendered box.
        """
        self._driver_call(
            partial(locator.scroll_into_view_if_needed, timeout=_PAGE_READ_TIMEOUT_MS),
            _PAGE_READ_TIMEOUT_MS,
            "Scrolling an element into view",
        )
        box = self._driver_call(
            partial(locator.bounding_box, timeout=_PAGE_READ_TIMEOUT_MS),
            _PAGE_READ_TIMEOUT_MS,
            "Reading an element's box",
        )
        if not box or box["width"] < 1 or box["height"] < 1:  # pragma: no cover
            # scroll_into_view_if_needed already waited for visibility;
            # only an element removed between the two calls lands here.
            return None
        ox = box["width"] * random.uniform(0.35, 0.65)
        oy = box["height"] * random.uniform(0.35, 0.65)
        self._input_hang_watchdog(lambda: self._move_mouse_to(box["x"] + ox, box["y"] + oy))
        self._pause(random.randint(40, 160))
        return {"x": ox, "y": oy}

    def _idle_mouse(self) -> None:
        """Nudge the pointer a little, as a person waiting on a page does."""
        vw, vh = self._viewport_size()
        x0, y0 = self._mouse_xy or (vw / 2, vh / 2)
        x = min(max(x0 + random.uniform(-80, 80), 4), vw - 4)
        y = min(max(y0 + random.uniform(-60, 60), 4), vh - 4)
        self._input_hang_watchdog(lambda: self._move_mouse_to(x, y))

    def _challenge_vendor(self) -> str | None:
        """Return the bot-protection vendor whose interstitial is showing, if any."""
        return self._challenge_snapshot()[1]

    def _challenge_snapshot(self) -> tuple[str, str | None]:
        """Return the page's title and the vendor of the interstitial showing, from one read.

        The title, the head of the body text and the page's script URLs
        (AWS WAF's blank interstitial is known by its script alone) go to
        :func:`web_stealth.challenge_vendor`.
        """
        title, body_head, scripts = self._read_page(
            self._page,
            "() => [document.title, document.body ? document.body.innerText.slice(0, 1500) : '',"
            " Array.from(document.scripts, s => s.src).filter(Boolean).join(' ').slice(0, 4000)]",
        )
        return str(title), web_stealth.challenge_vendor(str(title), str(body_head), str(scripts))

    def _frame_checkbox(self, frame_url_part: str) -> dict[str, float] | None:
        """Return the box of the checkbox in the widget frame whose URL contains *frame_url_part*.

        Args:
            frame_url_part: What tells the widget's frame apart:
                ``challenges.cloudflare.com`` for Turnstile,
                ``/recaptcha/api2/anchor`` for reCAPTCHA v2's "I'm not a
                robot" box.

        Returns:
            The checkbox's bounding box in main-frame viewport pixels, or
            ``None`` while no such frame, or only its spinner, is showing.
        """
        frame = next((f for f in self._page.frames if frame_url_part in f.url), None)
        if frame is None:
            return None
        try:
            box = self._driver_call(
                partial(frame.get_by_role("checkbox").first.bounding_box, timeout=1500),
                1500,
                "Reading an element's box",
            )
        except web_stealth.playwright_api().Error:
            # Still in the spinner phase, or the frame is being replaced.
            self._log_failure(logging.DEBUG, "Turnstile checkbox not ready")
            return None
        # ``None`` when rendered but hidden: the widget is still spinning.
        return box or None

    def _challenge_widget(self, vendor: str) -> dict[str, float] | None:
        """Return the box of the element a person would press on *vendor*'s page.

        Two widgets are pressed on the user's behalf: Cloudflare Turnstile's
        checkbox (in its cross-origin ``challenges.cloudflare.com`` iframe,
        shown when the silent checks do not rate the browser human enough;
        its accessible element spans the square and the "Verify you are
        human" label, people press the square) and HUMAN / PerimeterX's
        "Press & Hold" button, found in the visible frame of the
        ``#px-captcha`` widget (:data:`web_stealth.PRESS_AND_HOLD_BOX_JS`,
        :func:`web_stealth.press_and_hold_box`; the widget can be wider
        than its button) and pressed anywhere on it.  CAPTCHA puzzles
        (AWS WAF's "Begin" button opens one) and hard blocks have no such
        element and are reported for :meth:`show_browser`.

        Args:
            vendor: The label :meth:`_challenge_vendor` returned.

        Returns:
            The box to press, in main-frame viewport pixels, or ``None``
            when the page shows nothing to press.
        """
        if vendor in (web_stealth.CLOUDFLARE_CHALLENGE, web_stealth.STACK_OVERFLOW_CAPTCHA):
            box = self._frame_checkbox(
                "challenges.cloudflare.com"
                if vendor == web_stealth.CLOUDFLARE_CHALLENGE
                else "/recaptcha/api2/anchor"
            )
            if box is None:
                return None
            side = min(box["width"], box["height"])
            return {"x": box["x"], "y": box["y"], "width": side, "height": box["height"]}
        if vendor == web_stealth.PERIMETERX_CHECK:
            boxes = self._read_page(self._page, web_stealth.PRESS_AND_HOLD_BOX_JS)
            if not boxes:
                return None
            # Frame-owner box reads carry no protocol timeout, as raw input.  A frame
            # that cannot be read is logged: as the user of this tool.
            with user_context.use(self._guest):
                button: dict[str, float] | None = self._input_hang_watchdog(
                    lambda: web_stealth.press_and_hold_box(self._page, boxes[0])
                )
            return button
        return None

    def _puzzle_open(self, vendor: str) -> bool:
        """Whether *vendor*'s page has opened a puzzle that only a person solves.

        Stack Overflow's reCAPTCHA box, once ticked, either passes (the
        page submits itself) or opens a picture puzzle
        (:data:`web_stealth.RECAPTCHA_PUZZLE_OPEN_JS`); waiting on the
        puzzle helps nobody, so the challenge wait ends when it shows.

        Args:
            vendor: The label :meth:`_challenge_vendor` returned.

        Returns:
            ``True`` when the puzzle is showing; ``False`` for every other
            page and vendor.
        """
        if vendor != web_stealth.STACK_OVERFLOW_CAPTCHA:
            return False
        (shown,) = self._read_page(self._page, web_stealth.RECAPTCHA_PUZZLE_OPEN_JS)
        return bool(shown)

    def _release_mouse(self) -> None:
        """Let go of the mouse button after a press that a Stop or an error cut short.

        The button must not stay down for whatever uses the page next.
        The release is raw input like the press, so it has a watchdog of
        its own: a page that does not take it within a round trip is
        ended like any page that hangs raw input
        (:meth:`_input_hang_watchdog`).  A failure (the page closed, the
        watchdog ended it) is logged and ignored: the caller re-raises
        what cut the press short.  A Stop that ended Playwright's loop
        leaves nothing to release: the next call discards the driver
        and its browser (:func:`_driver_is_dead`).
        """
        if _driver_is_dead(self._playwright):
            return
        try:
            self._input_hang_watchdog(self._page.mouse.up, _CDP_CALL_TIMEOUT_SECS)
        except Exception:  # noqa: BLE001 - the page closed, or the watchdog ended it
            self._log_failure(logging.DEBUG, "Could not release the mouse button")

    def _bar_full(self, vendor: str) -> Callable[[], bool] | None:
        """Return what tells, while *vendor*'s widget is held, that it has had enough.

        HUMAN's "Press & Hold" bar fills at its own pace and says when it
        is full (:func:`web_stealth.press_and_hold_full`); the other
        widgets are clicks.

        Args:
            vendor: The label :meth:`_challenge_vendor` returned.

        Returns:
            The check :meth:`_press_at` asks once the drawn hold is over,
            or ``None`` when the hold is its drawn length whatever the
            widget shows.  The check reads the widget's frame as the
            user of this tool, whatever thread asks it.
        """
        if vendor != web_stealth.PERIMETERX_CHECK:
            return None
        boxes = self._read_page(self._page, web_stealth.PRESS_AND_HOLD_BOX_JS)
        if not boxes:
            return None
        # Frame-owner box reads carry no protocol timeout, as raw input.  A frame that
        # cannot be read is logged, now and by the check: as the user of this tool.
        with user_context.use(self._guest):
            full: Callable[[], bool] | None = self._input_hang_watchdog(
                lambda: web_stealth.press_and_hold_full(self._page, boxes[0])
            )
        return None if full is None else partial(user_context.run_in, self._guest, full)

    def _press_at(
        self, box: dict[str, float], hold_secs: float, full: Callable[[], bool] | None = None
    ) -> None:
        """Press the element *box* like a person and keep it down for *hold_secs*.

        A curved approach to the middle of the box, a short pause, then
        the button goes down and, while held, the pointer drifts as a
        resting hand does — all by pointer coordinates because the
        element is in a cross-origin frame.  A Stop or an error during
        the hold lets the button go too (:meth:`_release_mouse`).

        A widget that fills while held is not let go half full: with
        *full* the button stays down past *hold_secs* until *full* says
        so, and a moment longer (a person sees it first), for at most
        :data:`web_stealth.BAR_FILL_EXTRA_SECS` more.

        Args:
            box: Box to press, in main-frame viewport pixels
                (:meth:`_challenge_widget`).
            hold_secs: How long the button stays down
                (:func:`web_stealth.press_hold_secs`).
            full: Asked on every tremor once *hold_secs* are over
                (:meth:`_bar_full`); ``None`` for a plain press.
        """
        x = box["x"] + box["width"] * random.uniform(0.35, 0.65)
        y = box["y"] + box["height"] * random.uniform(0.35, 0.65)
        extra_secs = web_stealth.BAR_FILL_EXTRA_SECS if full is not None else 0.0
        held_secs = 0.0

        def hold() -> None:
            nonlocal held_secs
            self._move_mouse_to(x, y)
            self._page.wait_for_timeout(random.randint(200, 600))
            try:
                self._page.mouse.down()
                pressed_at = time.monotonic()
                release_at = pressed_at + hold_secs
                give_up_at = release_at + extra_secs
                watched = False
                while True:
                    self._page.wait_for_timeout(random.randint(60, 140))
                    now = time.monotonic()
                    if now >= release_at:
                        if full is None or now >= give_up_at or full():
                            break
                        watched = True  # still filling: the hold goes on
                    self._page.mouse.move(*web_stealth.hold_tremor(x, y), steps=2)
                if watched and now < give_up_at:
                    # It filled under the eyes: the hand lets go a moment later.
                    self._page.wait_for_timeout(random.randint(300, 900))
                self._page.mouse.up()
                held_secs = time.monotonic() - pressed_at
            except BaseException:
                self._release_mouse()
                raise

        self._input_hang_watchdog(hold, _INPUT_WATCHDOG_SECS + hold_secs + extra_secs)
        logger.info(
            "pressed the challenge widget for %.1fs on %s", held_secs, self._logged(self._page.url)
        )

    def _start_over(self, vendor: str, url: str) -> str | None:
        """Open *url* again as a visitor *vendor* has not rated yet; return what shows then.

        HUMAN's press-and-hold page is the answer to a page opened cold,
        and the browser is remembered for it
        (:func:`web_stealth.front_page_url`).  What HUMAN keeps about the
        browser on this site is forgotten (its own cookies and storage
        keys, nothing of the site's: a login stays), the site's front
        page is opened and looked at for a moment, and *url* is opened
        again.  The pointer rests meanwhile: on walmart.com the page then
        came 22 times in 24, and 5 times in 7 with the pointer idling
        about.  What decides the other times is not known, so a check
        that is back after a front page that loaded gets all this once
        more (the one time that was seen, the check came back again);
        one that the front page shows too does not.  Not in a browser
        the user attached: its cookies are theirs.

        Args:
            vendor: The label of the check that is showing.
            url: The URL that was asked for.

        Returns:
            The label of the check showing now: *vendor* itself when the
            page was left as it is, otherwise what opening *url* again
            met (``None``: content).

        Raises:
            Exception: Opening *url* again failed, as any navigation can.
        """
        if vendor != web_stealth.PERIMETERX_CHECK or self._attached_url is not None:
            return vendor
        showing: str | None = vendor
        for _ in range(_START_OVER_TRIES):
            blocked = self._page.url
            front = web_stealth.front_page_url(blocked, url)
            if front is None:
                break
            host = urlparse(blocked).hostname or ""
            try:
                self._read_page(self._page, web_stealth.FORGET_PERIMETERX_JS)
                self._driver_call(
                    partial(self._context.clear_cookies, **web_stealth.perimeterx_cookies(host)),
                    _ACTION_TIMEOUT_MS,
                    "Forgetting the check's cookies",
                )
            except Exception:  # noqa: BLE001 — nothing to start over from: the check stays
                self._log_failure(
                    logging.INFO, "Could not forget the check's rating on %s", self._logged(host)
                )
                break
            rated = loaded = False
            try:
                self._goto_retrying_network_change(front)
                self._wait_for_stable()
                rated = self._challenge_vendor() is None
                leave_at = time.monotonic() + random.uniform(*_FRONT_PAGE_READ_SECS)
                while rated and time.monotonic() < leave_at:
                    self._pause(random.randint(500, 900))
                loaded = True
            except Exception:  # noqa: BLE001 — the wanted page is opened again all the same
                self._log_failure(logging.INFO, "Front page %s did not load", self._logged(front))
                rated = False
            for last in (loaded, True):
                try:
                    self._goto_retrying_network_change(url)
                    break
                except Exception:
                    # The error page of a front page that failed commits
                    # after its ``goto`` raised and can interrupt this
                    # navigation, which is then tried once more.
                    if last:
                        raise
                    self._log_failure(
                        logging.DEBUG, "Reopening %s was interrupted; retrying", self._logged(url)
                    )
                    self._pause(500)
            self._wait_for_stable()
            showing = self._challenge_vendor()
            logger.info(
                "started over at %s for %s: %s",
                self._logged(front),
                self._logged(url),
                showing or "content",
            )
            if showing != web_stealth.PERIMETERX_CHECK or not rated:
                break
        return showing

    def _settle_challenge(self, url: str | None = None) -> str:
        """Wait out a bot-protection interstitial; describe it when it stays.

        Cloudflare's managed challenge (and Anubis' proof-of-work page,
        AWS WAF's blank token challenge) run their checks in the browser
        and then reload the real page on their own — for a browser they
        rate as human.  Returning the
        interstitial's accessibility tree would make the agent retry or
        give up, so the tool waits up to
        :func:`web_stealth.challenge_wait_secs` with small pointer
        movements for the page to clear, and presses the widget a person
        would press (:meth:`_challenge_widget`) when one shows; an
        interstitial that gives way to another vendor's page (AWS WAF's
        token challenge, then its CAPTCHA puzzle) gets that page's own,
        possibly shorter, wait from then on, and a widget that answers
        the press with a puzzle (:meth:`_puzzle_open`) ends the wait.
        Presses are counted per vendor (:func:`web_stealth.widget_presses`)
        from one request of the tool's to the next, so two pages that
        keep handing over to each other run out of them.  The tool asks
        again only for Cloudflare's block page, while its script is
        given a clearance not tried on it (:meth:`_reopen_cleared`, a
        bounded number of times); what answers is waited on and pressed
        as a new page.  A
        Google "unusual traffic" page is not waited on: it rates the
        network's IP, not the browser, so the same query is opened on
        Bing; a semanticscholar.org page kept behind AWS WAF's puzzle (the
        same kind of rating) is looked up on Crossref instead
        (:func:`web_stealth.content_fallback`); Reddit's static block page
        gets no wait either (:func:`web_stealth.challenge_wait_secs`).
        HUMAN's press-and-hold page met by ``go_to_url`` is first
        answered by opening the URL again from the site's front page
        (:meth:`_start_over`); only when the check is back is it pressed.
        The interstitial is recognised by what the page shows
        (:func:`web_stealth.challenge_vendor`), which is also what tells
        when it has cleared.

        Args:
            url: The URL ``go_to_url`` was asked for; ``None`` when the
                page was reached another way (a click, a key, a tab).

        Returns:
            ``""`` when the page is content, otherwise a ``Note:`` line
            for the agent explaining what blocked the page and the way
            out (:func:`web_stealth.block_advice`); for a guest of the
            machine, whose run has no ``show_browser()``, without it.
        """
        vendor = self._challenge_vendor()
        if vendor is None:
            return ""
        started = time.monotonic()
        if url is not None:
            # Opened again from the site's front page it is content, or the
            # check is back and is waited on and pressed like any other.
            again = self._start_over(vendor, url)
            if again is None:
                return ""
            vendor = again
        wait_secs = web_stealth.challenge_wait_secs(vendor)
        deadline = time.monotonic() + wait_secs
        box_seen_at: float | None = None
        presses: Counter[str] = Counter()
        clearances: set[str] = set()
        blocked_again = 0
        while (
            vendor is not None and not vendor.startswith("Google") and time.monotonic() < deadline
        ):
            box = None
            if presses[vendor] < web_stealth.widget_presses(vendor):
                box = self._challenge_widget(vendor)
            if box is None:
                box_seen_at = None
            elif box_seen_at is None:
                box_seen_at = time.monotonic()
            reaction = _WIDGET_RETRY_SECS if presses[vendor] else _WIDGET_REACTION_SECS
            if (
                box is not None
                and box_seen_at is not None
                and time.monotonic() - box_seen_at >= reaction
            ):
                # A person reads the widget before pressing it, moving the
                # pointer meanwhile; a press the instant it appears, with
                # no pointer history, is what the vendors ignore.  The
                # verdict then takes a few seconds.
                self._press_at(box, web_stealth.press_hold_secs(vendor), self._bar_full(vendor))
                presses[vendor] += 1
                box_seen_at = None
                deadline = max(deadline, time.monotonic() + wait_secs)
            else:
                self._idle_mouse()
            self._pause(random.randint(500, 900))
            previous = vendor
            try:
                vendor = self._challenge_vendor()
            except (TimeoutError, web_stealth.playwright_api().TimeoutError):
                # A cleared challenge POSTs its form back to the site, and
                # the read waits on the document that answer brings: one
                # slower than the read's 10 s (worldwide.espacenet.com,
                # 19 Dec 2026) is waited for like the challenge itself.
                # A wedged page fails the tree read that follows anyway.
                logger.info("no document to read on %s yet", self._logged(self._page.url))
                continue
            reopened = vendor == web_stealth.CLOUDFLARE_BLOCK and self._reopen_cleared(
                clearances, blocked_again
            )
            if reopened:
                # What answers is a page of its own: content, the challenge
                # Cloudflare sets a browser it has a session for, or the
                # block page once more.  Its box has not been pressed.
                vendor = self._challenge_vendor()
                blocked_again = blocked_again + 1 if vendor == web_stealth.CLOUDFLARE_BLOCK else 0
                presses.clear()
            if vendor is not None and (reopened or vendor != previous):
                # One interstitial replaced by another's (AWS WAF's token
                # challenge handing over to its puzzle): the new page
                # gets its own wait from now, never more than was left
                # unless it was asked for.
                wait_secs = web_stealth.challenge_wait_secs(vendor)
                deadline = time.monotonic() + wait_secs if reopened else min(
                    deadline, time.monotonic() + wait_secs
                )
                # ... and its own widget: the presses spent on the previous
                # page's box (Turnstile's, cleared into Stack Overflow's
                # reCAPTCHA page) are not this page's, and a page that
                # comes back by itself gets none of its own back.
                box_seen_at = None
            if vendor is not None and self._puzzle_open(vendor):
                logger.info("the widget on %s opened a puzzle", self._logged(self._page.url))
                break
        if vendor is None:
            self._wait_for_stable()
            return ""
        fallback = web_stealth.search_fallback_url(self._page.url)
        if vendor.startswith("Google") and fallback is not None:
            self._goto(fallback)
            self._wait_for_stable()
            return (
                "Note: Google answered with its 'unusual traffic' page. It rates this "
                "network's IP address as automated traffic, which no browser setting "
                "changes, so the same query was opened on Bing instead."
            )
        host = urlparse(self._page.url).netloc
        waited = f"{time.monotonic() - started:.0f}s"
        # A page the user can see stays: they may be solving the puzzle.
        content = None if self._user_sees_page() else web_stealth.content_fallback(self._page.url)
        if content is not None:
            crossref_url, terms = content
            puzzle_url = self._page.url
            try:
                # Retried like the page itself: other jobs' Docker veth
                # links come and go on this box, and one such change
                # aborted half of the Crossref lookups of 12 Nov 2026.
                self._goto_retrying_network_change(crossref_url)
                # Bounded like every other page read, not a bare ``evaluate``.
                render = f"(terms) => [({web_stealth.CROSSREF_RENDER_JS})(terms)]"
                shown = int(self._read_page(self._page, render, terms)[0])
                if shown < 0:
                    raise ValueError("the answer is not Crossref's works list")
            except Exception as exc:  # noqa: BLE001 — best effort; the puzzle is reported then
                with user_context.use(self._guest):  # an error quotes what it was raised over
                    logger.info(
                        "Crossref fallback for %s failed: %s",
                        self._logged(host),
                        user_context.log_error(exc),
                    )
                # Back from Crossref's (error) page to the puzzle, whose tree
                # carries the show_browser() way out.  A failed request's
                # error page commits after ``goto`` raised, whatever
                # ``page.url`` says now, and can interrupt the reopening
                # navigation: that one is tried once more after a pause.
                back: str | None = None
                for attempt in range(2):
                    try:
                        response = self._goto_retrying_network_change(puzzle_url)
                    except Exception as reopen_exc:  # noqa: BLE001 — reported, not hidden
                        back = type(reopen_exc).__name__
                    else:
                        # The puzzle itself is a 405 (the token challenge a
                        # 202); a server error is not the puzzle back.
                        status = 200 if response is None else response.status
                        back = None if status < 500 else f"HTTP {status}"
                        if back is None:
                            break
                    if not attempt:
                        self._pause(500)
                if back is not None:
                    logger.info("Reopening %s failed: %s", self._logged(puzzle_url), back)
                    return (
                        f"Note: {host} answered with a bot-protection page ({vendor}) that did "
                        f"not clear within {waited}; Crossref (api.crossref.org) gave no answer "
                        f"for it and the page could not be reopened afterwards ({back}). "
                        f"Call go_to_url('{puzzle_url}') again, or use another source for "
                        "the same information."
                    )
            else:
                self._wait_for_stable()
                original = (
                    ""
                    if self._owners_tool("show_browser")
                    else f" For the original page, call show_browser() and then "
                    f"go_to_url('{puzzle_url}') so the user can complete the check."
                )
                return (
                    f"Note: {host} answered with a bot-protection page ({vendor}) that did not "
                    f"clear within {waited}. It rates this network's IP address, which no "
                    f"browser setting changes, so '{terms}' was looked up on Crossref "
                    f"(api.crossref.org) instead: {shown} work(s) found.{original}"
                )
        # A page no wait clears (Reddit's) is not said to have been waited on.
        stayed = (
            f" that did not clear within {waited}"
            if web_stealth.challenge_wait_secs(vendor) > 0
            else ""
        )
        advice = web_stealth.block_advice(vendor)
        if self._owners_tool("show_browser"):
            advice = _without_show_browser(advice)
        return f"Note: {host} answered with a bot-protection page ({vendor}){stayed}. {advice}"

    def _reopen_cleared(self, tried: set[str], repeats: int) -> bool:
        """Ask again for the page Cloudflare blocked, with a clearance not tried on it yet.

        Cloudflare's block page never changes by itself, but its script
        may have been given a clearance cookie with which the same
        address is answered differently
        (:func:`web_stealth.untried_clearance`).  The address is opened
        again, not the page reloaded: the block page that follows a
        solved challenge answers the form the challenge posted, and
        medium.com's sign-in address answered that form sent once more
        with HTTP 405.  A form the agent submitted is not sent again
        either; the page is then what its address answers.  An address
        with a ``#fragment`` is opened from a blank page, since opened
        on itself it only scrolls.

        Args:
            tried: The clearances the page was asked for with already;
                the one used now is added.
            repeats: How many of the last of those requests, in a row,
                the block page answered.

        Returns:
            Whether the page was asked for again.

        Raises:
            Exception: Opening the page again failed, as any navigation can.
        """
        url = self._page.url
        cookies = self._driver_call(
            partial(self._context.cookies, url), _ACTION_TIMEOUT_MS, "Reading cookies"
        )
        clearance = web_stealth.untried_clearance(cookies, tried, repeats)
        if clearance is None:
            return False
        tried.add(clearance)
        logger.info("asking again for %s with a new Cloudflare clearance", url)
        if urlparse(url).fragment:
            self._goto("about:blank")
        self._goto_retrying_network_change(url)
        self._wait_for_stable()
        return True

    def _settled_tree(self, url: str | None = None) -> str:
        """The page's tree after a navigation, behind the ``Note:`` of a block that stayed.

        Every action that can land on a new document (``go_to_url``, a
        click on a link or a search result, a typed submission, a key
        press) goes through here, so an interstitial met on the way is
        waited out or reported the same way whichever action met it.

        Args:
            url: The URL ``go_to_url`` was asked for, else ``None``
                (:meth:`_settle_challenge`).
        """
        notice = self._settle_challenge(url)
        tree = self._get_ax_tree()
        return f"{notice}\n\n{tree}" if notice else tree

    def _adopt_new_tab(self, pages_before: list[Any], popups_before: set[str] | None) -> None:
        """Switch to the tab the last action opened, if it opened one.

        A click on, or Enter over, a ``target="_blank"`` link (or a form
        submitting to one) opens a new tab; the agent's attention moves
        there, as a person's would, and so does the challenge handling.
        Only a tab the current page opened counts: the context is shared
        with the tabs of other tasks and the user (the Browser tab, an
        attached Chrome), and one of theirs appearing meanwhile is not
        this action's.

        The driver tells this client of a new tab (a ``page`` event)
        only once it has prepared the page and the tab's site has
        answered.  A site slower than the pause after the action, or a
        busy machine (2 of 25 clicks at a time on such a link), left
        the agent in the page it was on.  So a tab the browser lists by
        now (:meth:`_popups`) is waited for until the driver hands it
        over, it has closed, or ``_LIVE_PAGE_TIMEOUT`` is up.  Past
        that the browser is asked nothing more and the driver is not
        waited for; a question under way then is cancelled, and a
        driver that stands still takes the cancellation back, or is
        killed, a round trip later (:func:`_cdp_call`): that is how
        far past its time the wait can end.

        Args:
            pages_before: The tabs the context had before the action.
            popups_before: What :meth:`_popups` said before the action.
        """
        deadline = time.monotonic() + _LIVE_PAGE_TIMEOUT
        while True:
            opened = [
                page
                for page in self._context.pages
                if page not in pages_before and page.opener() is self._page
            ]
            if (
                opened
                or time.monotonic() > deadline
                or not self._popup_pending(popups_before, deadline)
            ):
                break
            left_ms = 1000 * (deadline - time.monotonic())
            try:
                # Never 0, which waits without limit.
                self._context.wait_for_event("page", timeout=max(1.0, min(200.0, left_ms)))
            except Exception:  # noqa: BLE001 - timed out: look again
                self._log_failure(logging.DEBUG, "Exception caught")
        if opened:
            self._adopt_page(opened[-1])
            self._wait_for_stable()

    def _popups(self, deadline: float = float("inf")) -> set[str] | None:
        """The target ids of the tabs the browser says the current page opened.

        The browser lists a tab as soon as it exists, and is asked over
        the page's CDP session, as for the page's own target id
        (:meth:`_target_id`): for that id, then for its targets.  Best
        effort: None when it does not say (the page closed, no answer
        in time), and no tab is waited for.  The attach and the two
        questions share ``_POPUPS_TIMEOUT_SECS``, not a round trip
        each: the answers take milliseconds, and a driver that stood
        still for seconds on a busy machine, which the click or the
        key press that follows would have waited for, is not killed
        for the question (:func:`_cdp_call`).

        Args:
            deadline: The ``time.monotonic()`` instant a caller with a
                budget of its own must be done by.
        """
        deadline = min(deadline, time.monotonic() + _POPUPS_TIMEOUT_SECS)
        try:
            session = self._page_session(self._page, _secs_until(deadline))
            own = _cdp_call(
                self._page, partial(session.send, "Target.getTargetInfo"), _secs_until(deadline)
            )
            reply = _cdp_call(
                self._page, partial(session.send, "Target.getTargets"), _secs_until(deadline)
            )
        except Exception:  # noqa: BLE001 - the page closed under us
            self._log_failure(logging.DEBUG, "Exception caught")
            return None
        opener = own["targetInfo"]["targetId"]
        return {
            info["targetId"]
            for info in reply["targetInfos"]
            if info["type"] == "page" and info.get("openerId") == opener
        }

    def _popup_pending(self, popups_before: set[str] | None, deadline: float) -> bool:
        """Whether the browser lists a tab the current page opened since *popups_before*.

        Args:
            popups_before: What :meth:`_popups` said before the action.
            deadline: The ``time.monotonic()`` instant the browser is asked until.
        """
        return (
            popups_before is not None
            and (popups := self._popups(deadline)) is not None
            and not popups <= popups_before
        )

    def _user_sees_page(self) -> bool:
        """Whether the user can see the page: the Browser tab, a window, their own Chrome."""
        return self._live or not self._headless or self._attached_url is not None

    def _aria_snapshot(self, timeout_ms: int) -> str:
        """Playwright's ``mode="ai"`` ARIA snapshot of the current page, as a bounded page read.

        It gives every element the pointer can reach a reference that
        selects that very DOM node, and replaces the references of the
        snapshot before it.

        Args:
            timeout_ms: How long the page gets to answer.
        """
        body = self._page.locator("body")._impl_obj
        snapshot = partial(body.aria_snapshot, timeout=timeout_ms, mode="ai")
        return str(_page_read(self._page, snapshot, timeout_ms))

    def _get_ax_tree(self) -> str:
        """The numbered accessibility tree of the current page.

        Reads the page the caller just acted on and nothing else: every
        tool method ensures the browser before acting, and a page that
        died during the action (a hung tab the daemon closed, a popup
        that closed itself) must surface as that tool's error string
        rather than be swapped for a fresh blank tab here, which would
        report the action as a success on an empty page.  The next tool
        call recovers through :meth:`_ensure_browser`.

        The tree and the reference behind each of its ids are one
        snapshot of the page (:func:`_number_interactive_elements`).
        """
        self._leave_refused_page()
        header = f"Page: {self._page_title(self._page)}\nURL: {self._page.url}\n\n"
        # The snapshot replaces the references the page holds, those of another
        # document included: a read that fails leaves no ids to be taken for its own.
        self._elements = []
        try:
            snapshot = self._aria_snapshot(_FRAMES_TIMEOUT_MS)
        except web_stealth.playwright_api().TimeoutError:
            # Not an iframe that kept the snapshot waiting: the page itself is busy.
            snapshot = self._aria_snapshot(_PAGE_READ_TIMEOUT_MS)
        tree, self._elements = _number_interactive_elements(snapshot)
        if not tree:
            return header + "(empty page)"
        if len(tree) > _AX_TREE_MAX_CHARS:
            tree = tree[:_AX_TREE_MAX_CHARS] + "\n... [truncated]"
        return header + tree

    def _wait_for_stable(self) -> None:
        try:
            self._page.wait_for_load_state("domcontentloaded", timeout=5000)
        except Exception:  # pragma: no cover — page load timeout is timing-dependent
            self._log_failure(logging.DEBUG, "Exception caught")
        try:
            self._page.wait_for_load_state("networkidle", timeout=3000)
        except Exception:  # pragma: no cover — network idle timeout is timing-dependent
            self._log_failure(logging.DEBUG, "Exception caught")

    def _check_for_new_tab(self) -> None:
        if self._context is None:
            return
        pages = self._context.pages
        if len(pages) > 1:  # pragma: no branch
            self._adopt_page(pages[-1])

    def _resolve_locator(self, element_id: int) -> Any:
        """The locator of the element the last tree showed as ``[element_id]``.

        It selects the DOM node the id stands for (the element or, for
        one the pointer cannot reach, the node inside it that it can),
        wherever the page has moved it since, and nothing once that node
        has left the page: the id is then refused, never handed to a
        neighbour, and the agent reads the page again.

        Raises:
            ValueError: The last tree has no such id, or its element is gone.
        """
        element_id = int(element_id)
        if not 1 <= element_id <= len(self._elements):
            raise ValueError(f"Element with ID {element_id} not found. {_READ_AGAIN}")
        locator = self._page.locator(f"aria-ref={self._elements[element_id - 1]}")
        self._require_responsive_renderer()
        try:
            found = self._input_hang_watchdog(locator.count)
        except web_stealth.playwright_api().Error as exc:
            if "aria-ref" not in str(exc):
                raise
            found = 0  # the reference is of a document the tab has left
        if not found:
            raise ValueError(
                f"Element with ID {element_id} has changed since the page was read. {_READ_AGAIN}"
            )
        return locator

    def _try_ensure_browser(self, context: str) -> str | None:
        """Start the browser if needed; return an error string on failure.

        Public tools document string error returns, so browser
        startup/install failures must surface as ``Error <context>: ...``
        instead of escaping the method (S2-27).
        """
        try:
            self._ensure_browser()
            return None
        except Exception as exc:
            self._log_failure(logging.WARNING, "browser startup failed")
            return f"Error {context}: {exc}"

    def go_to_url(self, url: str) -> str:
        """Navigate the browser to a URL and return the page accessibility tree.
        Use when you need to open a new page or switch pages. Special values: "tab:list"
        returns a list of open tabs; "tab:N" switches to tab N (0-based). A page that was
        just opened for the user in the Browser tab (a connector's sign-in page) is taken
        over, not loaded again: you then drive that tab, in front of the user, and the
        answer starts with a "Note:" line that says so.

        Args:
            url: Full URL to open, or "tab:list" for tab list, or "tab:N" to switch to tab N.

        Returns:
            On success: page title, URL, and accessibility tree with [N] IDs. For "tab:list":
            list of open tabs with indices. On error: "Error navigating to <url>: <message>"."""
        try:
            if self._take_handoff_tab(url):
                self._wait_for_stable()
                return f"{_HANDOFF_NOTE}\n\n{self._settled_tree()}"
        except Exception as e:
            self._log_failure(
                logging.WARNING, "Could not take over the Browser tab of %s", self._logged(url)
            )
            return f"Error navigating to {url}: {e}"
        return self._open_url(url)

    def _open_url(self, url: str) -> str:
        """:meth:`go_to_url` in the browser the tool is in: no hand-off tab is taken over."""
        err = self._try_ensure_browser(f"navigating to {url}")
        if err is not None:
            return err
        try:
            pages = self._context.pages
            if url == "tab:list":
                lines = [f"Open tabs ({len(pages)}):"]
                for i, page in enumerate(pages):
                    suffix = " (active)" if page == self._page else ""
                    try:
                        title = self._page_title(page)
                    except (TimeoutError, web_stealth.playwright_api().TimeoutError):
                        # One unresponsive tab must not make the whole
                        # listing fail; the agent needs it to switch away.
                        # The built-in TimeoutError is the serialization
                        # deadline of ``_read_page``, Playwright's the
                        # wait's.
                        self._log_failure(logging.DEBUG, "Exception caught")
                        title = "(unresponsive)"
                    lines.append(f"  [{i}] {title} - {page.url}{suffix}")
                return "\n".join(lines)
            if url.startswith("tab:"):
                idx = int(url[4:])
                if 0 <= idx < len(pages):
                    self._adopt_page(pages[idx])
                    # The tab may show an interstitial nothing settled yet
                    # (a popup the page opened, the user's own tab).
                    return self._settled_tree()
                return f"Error: Tab index {idx} out of range (0-{len(pages) - 1})."

            self._goto_retrying_network_change(url)
            self._wait_for_stable()
            return self._settled_tree(url)
        except Exception as e:
            self._log_failure(logging.DEBUG, "Exception caught")
            return f"Error navigating to {url}: {e}"

    def _goto_retrying_network_change(self, url: str) -> Any:
        """Open *url* in the active tab, retrying when a network change aborts it.

        Chromium fails every in-flight request with ``net::ERR_NETWORK_CHANGED``
        when a host interface appears or disappears (Wi-Fi hand-over, VPN
        connect, a container's veth link). The browser's own UI retries that
        error by itself; this tool does the same, up to two more times a
        second apart, so a transient event does not cost the agent a step.
        Any other error, or a third failure, propagates unchanged.

        The navigation's timeout is enforced by the driver: one that no
        longer answers is killed a round trip after it
        (:meth:`_driver_call`), which fails the pending call; the
        next tool call relaunches.
        """
        for attempt in range(_NETWORK_CHANGE_ATTEMPTS):
            try:
                return self._goto(url)
            except web_stealth.playwright_api().Error as exc:
                if (
                    "net::ERR_NETWORK_CHANGED" not in str(exc)
                    or attempt == _NETWORK_CHANGE_ATTEMPTS - 1
                ):
                    raise
                self._log_failure(logging.DEBUG, "Navigation aborted by a network change; retrying")
                time.sleep(1.0)
        raise AssertionError("unreachable")  # pragma: no cover

    def click(self, element_id: int, action: str = "click") -> str:
        """Click or hover on an interactive element by its [N] ID from the accessibility tree.
        Use after get_page_content or go_to_url to interact with links, buttons, tabs, etc.

        Args:
            element_id: Numeric ID shown in brackets [N] next to the element in the tree.
            action: "click" (default) to click the element, "hover" to only move focus.

        Returns:
            Updated accessibility tree (title, URL, numbered elements), or on error
            "Error clicking element <id>: <message>"."""
        err = self._try_ensure_browser(f"clicking element {element_id}")
        if err is not None:
            return err
        try:
            locator = self._resolve_locator(element_id)

            if action == "hover":
                self._human_click(locator, hover_only=True)
                self._pause(300)
                return self._get_ax_tree()

            pages_before = self._context.pages
            popups_before = self._popups()
            self._human_click(locator)
            self._pause(500)
            self._wait_for_stable()
            self._adopt_new_tab(pages_before, popups_before)
            return self._settled_tree()
        except Exception as e:
            self._log_failure(logging.DEBUG, "Exception caught")
            return f"Error clicking element {element_id}: {e}"

    def type_text(self, element_id: int, text: str, press_enter: bool = False) -> str:
        """Type text into a textbox, searchbox, or other editable element by its [N] ID.
        Clears existing content then types the given text. Use for forms, search boxes, etc.

        Args:
            element_id: Numeric ID from the accessibility tree (brackets [N]).
            text: String to type into the element.
            press_enter: If True, press Enter after typing (e.g. to submit a search).

        Returns:
            Updated accessibility tree, or "Error typing into element <id>: <message>" on error."""
        err = self._try_ensure_browser(f"typing into element {element_id}")
        if err is not None:
            return err
        try:
            locator = self._resolve_locator(element_id)
            select_all = "Meta+a" if sys.platform == "darwin" else "Control+a"
            pages_before = self._context.pages
            popups_before = self._popups() if press_enter else None
            self._human_click(locator)
            # Typing spends up to 115 ms per character (260 ms per space)
            # legitimately, so the deadline scales with the text.
            chunks = web_stealth.typing_chunks(text)
            deadline = _INPUT_WATCHDOG_SECS + web_stealth.typing_duration_secs(chunks) + 1.0

            def type_chunks() -> None:
                self._page.keyboard.press(select_all)
                self._page.keyboard.press("Backspace")
                for chunk, delay in chunks:
                    self._page.keyboard.type(chunk, delay=delay)
                if press_enter:
                    # A person pauses before submitting.
                    self._page.wait_for_timeout(random.randint(150, 450))
                    self._page.keyboard.press("Enter")

            self._input_hang_watchdog(type_chunks, deadline)
            if press_enter:
                self._pause(500)
                self._wait_for_stable()
                self._adopt_new_tab(pages_before, popups_before)
                return self._settled_tree()
            return self._get_ax_tree()
        except Exception as e:
            self._log_failure(logging.DEBUG, "Exception caught")
            return f"Error typing into element {element_id}: {e}"

    def press_key(self, key: str) -> str:
        """Press a single key or key combination. Use for navigation, closing dialogs, shortcuts.

        Args:
            key: Key name, e.g. "Enter", "Escape", "Tab", "ArrowDown", "PageDown", "Backspace",
                 or combination like "Control+a", "Shift+Tab".

        Returns:
            Updated accessibility tree, or "Error pressing key '<key>': <message>" on error."""
        err = self._try_ensure_browser(f"pressing key {key!r}")
        if err is not None:
            return err
        try:
            self._require_responsive_renderer()
            pages_before = self._context.pages
            popups_before = self._popups()
            self._input_hang_watchdog(lambda: self._page.keyboard.press(key))
            self._pause(300)
            # Enter on a focused link or form submits: the key may have
            # navigated (or opened a tab), and onto an interstitial.
            self._adopt_new_tab(pages_before, popups_before)
            return self._settled_tree()
        except Exception as e:
            self._log_failure(logging.DEBUG, "Exception caught")
            return f"Error pressing key '{key}': {e}"

    def scroll(self, direction: str = "down", amount: int = 3) -> str:
        """Scroll the current page to reveal more content. Use when needed elements are off-screen.

        Args:
            direction: "down", "up", "left", or "right".
            amount: Number of scroll steps of about 300 pixels (default 3, at most 50).

        Returns:
            Updated accessibility tree after scrolling, or
            "Error scrolling <direction>: <message>" on error."""
        err = self._try_ensure_browser(f"scrolling {direction}")
        if err is not None:
            return err
        try:
            dx, dy = _SCROLL_DELTA.get(direction, (0, 300))
            vw, vh = self._viewport_size()
            self._require_responsive_renderer()
            amount = min(max(int(amount), 0), _SCROLL_MAX_STEPS)
            # Each wheel step waits up to 180 ms legitimately, so the
            # deadline scales with the step count.
            deadline = _INPUT_WATCHDOG_SECS + 0.2 * amount

            def wheel() -> None:
                # Wheel from wherever the pointer lands in the middle
                # of the page, with uneven notches and pauses like a
                # person's scroll wheel.  Over an iframe that does not
                # answer the wheel would be held as the pointer was,
                # until the watchdog killed the browser under a page
                # that answers: the page scrolls what the wheel would
                # have, itself.
                x = random.uniform(vw * 0.3, vw * 0.7)
                y = random.uniform(vh * 0.3, vh * 0.7)
                taken = self._move_mouse_to(x, y)
                for _ in range(amount):
                    notch = random.uniform(0.8, 1.2)
                    if taken:
                        self._page.mouse.wheel(dx * notch, dy * notch)
                    else:
                        turn = [x, y, dx * notch, dy * notch]
                        self._read_page(self._page, _SCROLL_AT_POINT_JS, turn)
                    self._page.wait_for_timeout(random.randint(60, 180))

            self._input_hang_watchdog(wheel, deadline)
            self._pause(300)
            return self._get_ax_tree()
        except Exception as e:
            self._log_failure(logging.DEBUG, "Exception caught")
            return f"Error scrolling {direction}: {e}"

    def screenshot(self, file_path: str = "screenshot.png", description: str = "") -> str:
        """Capture the current viewport of the Chromium browser as an image.

        Use to verify layout, captchas, or visual state of a web page currently
        open in the browser. Works the same whether the browser is headless
        (the default) or visible. This does NOT capture or display local files,
        attached images, or PDFs — it only screenshots the browser page.

        Args:
            file_path: Path where the PNG will be saved (default "screenshot.png"). Parent
                directories are created if needed.
            description: What the screenshot shows, in a few words (e.g. "Login form
                after submit"). The user sees it under the picture in the chat.

        Returns:
            "Screenshot saved to <resolved_path>", or
            "Error taking screenshot: <message>" on error."""
        err = self._try_ensure_browser("taking screenshot")
        if err is not None:
            return err
        try:
            # Same contract as UsefulTools.Write: a path under a worktree
            # the framework already merged and removed falls back to the
            # parent repo, or mkdir() would resurrect a zombie worktree.
            path = resolve_tool_path(file_path, self.work_dir)
            if self._guest is not None:
                return self._save_guest_screenshot(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            self._driver_call(
                partial(
                    self._page.screenshot,
                    path=str(path),
                    full_page=False,
                    timeout=_ACTION_TIMEOUT_MS,
                ),
                _ACTION_TIMEOUT_MS,
                "Screenshot",
            )
            return f"Screenshot saved to {path}"
        except Exception as e:
            self._log_failure(logging.DEBUG, "Exception caught")
            return f"Error taking screenshot: {e}"

    def _save_guest_screenshot(self, path: Path) -> str:
        """:meth:`screenshot` of a guest's browser: saved where the guest may write, or not taken.

        The path is judged before a folder is made or the picture taken
        (:func:`kiss.core.guest.writable`).  This process writes the
        file, not the driver: the driver would follow a symbolic link a
        program of the guest put in the path after that check, which
        :func:`kiss.core.guest.open_file` does not.

        Args:
            path: The resolved path of the PNG.

        Returns:
            What :meth:`screenshot` returns.

        Raises:
            guest.Refused: The path stopped being the guest's to write
                between the check and the write.
        """
        work_dir = self.work_dir or ""
        with user_context.use(self._guest):
            refusal = guest.writable(str(path), work_dir)
            if refusal:
                return f"Error taking screenshot: {refusal}"
            shot = partial(self._page.screenshot, full_page=False, timeout=_ACTION_TIMEOUT_MS)
            png = self._driver_call(shot, _ACTION_TIMEOUT_MS, "Screenshot")
            guest.make_dirs(path.parent, work_dir)
            saved = guest.open_file(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, work_dir)
            with os.fdopen(saved, "wb") as out:
                out.write(png)
        return f"Screenshot saved to {path}"

    def get_page_content(self, text_only: bool = False) -> str:
        """Get the current page content. Use to decide what to click or type next.

        Args:
            text_only: If False (default), return accessibility tree with [N] IDs for interactive
                elements. If True, return plain text only (title, URL, body text).

        Returns:
            Accessibility tree or plain text as described above, or
            "Error getting page content: <message>" on error."""
        err = self._try_ensure_browser("getting page content")
        if err is not None:
            return err
        try:
            if text_only:
                title = self._page_title(self._page)
                url = self._page.url
                body = _page_read(
                    self._page,
                    partial(self._page._impl_obj.inner_text, "body", timeout=_PAGE_READ_TIMEOUT_MS),
                    _PAGE_READ_TIMEOUT_MS,
                )
                return f"Page: {title}\nURL: {url}\n\n{body}"
            return self._get_ax_tree()
        except Exception as e:
            self._log_failure(logging.DEBUG, "Exception caught")
            return f"Error getting page content: {e}"

    def evaluate_script(self, script: str) -> str:
        """Evaluate JavaScript in the current page and return the result as JSON.

        The single most powerful browser tool: read state the accessibility
        tree does not show (computed styles, element attributes, JS variables),
        extract structured data, or act on the page directly (click hidden
        elements, set form values, call the page's own functions). Prefer it
        over guessing when a click did nothing — pair it with
        list_console_messages() and list_network_requests() to see why.

        Args:
            script: A JavaScript function, e.g. "() => document.title" or
                "async () => (await fetch('/api')).status". A function is
                invoked and awaited if it returns a promise. A bare
                expression ("document.title", "(1 + 2)") is returned as is.

        Returns:
            The result: a string as is, anything else as JSON (truncated at
            20000 chars); or "Error evaluating script: <message>" when the
            script throws or the page fails."""
        err = self._try_ensure_browser("evaluating script")
        if err is not None:
            return err
        src = script.strip()
        if not src:
            return "Error evaluating script: empty script."
        try:
            session = self._page_session(self._page)
        except Exception:  # noqa: BLE001 - the browser did not answer the attach
            self._log_failure(logging.DEBUG, "Exception caught")
            return "Error evaluating script: no CDP session for the current page."
        # One-shot evaluation over the page's CDP session: unlike
        # wait_for_function it is never re-armed in a new document, so a
        # script that navigates the page cannot run its side effects
        # twice (the evaluation is cancelled instead and reported as an
        # error).  The typeof check is what lets functions and bare
        # expressions both through.  awaitPromise + returnByValue move
        # promise-waiting and JSON serialization into the browser, and
        # the page-side timeout ends scripts that run long; the
        # _cdp_call deadline covers a renderer that never answers at
        # all.  The script sits on lines of its own, so a line comment
        # ending it cannot swallow the rest of the wrapper.
        expression = (
            f"(async () => {{ const f = (\n{src}\n); try {{"
            " return [true, await (typeof f === 'function' ? f() : f)];"
            " } catch (e) { return [false, String((e && e.stack) || e)]; } })()"
        )
        try:
            reply = _cdp_call(
                self._page,
                partial(
                    session.send,
                    "Runtime.evaluate",
                    {
                        "expression": expression,
                        "awaitPromise": True,
                        "returnByValue": True,
                        "timeout": _PAGE_READ_TIMEOUT_MS,
                    },
                ),
                timeout_secs=_PAGE_READ_TIMEOUT_MS / 1000 + _CDP_CALL_TIMEOUT_SECS,
            )
        except Exception as e:  # protocol errors (cyclic results), timeouts, dead pages
            self._log_failure(logging.DEBUG, "Exception caught")
            return f"Error evaluating script: {e}"
        details = reply.get("exceptionDetails")
        if details is not None:
            exception = details.get("exception") or {}
            message = exception.get("description") or details.get("text") or "unknown error"
            return f"Error evaluating script: {str(message).splitlines()[0]}"
        # The wrapper always resolves to a [ok, value] pair, and returnByValue
        # serializes it (or the call failed above with a protocol error).
        ok, value = reply["result"]["value"]
        if not ok:
            return f"Error evaluating script: {value}"
        text = value if isinstance(value, str) else json.dumps(value, indent=2, default=str)
        if len(text) > _EVAL_RESULT_MAX_CHARS:
            text = text[:_EVAL_RESULT_MAX_CHARS] + "\n... [truncated]"
        return text

    def list_console_messages(self, clear: bool = False) -> str:
        """List console messages and uncaught errors of the current page.

        The accessibility tree never shows a TypeError or a failed
        console.assert; when a click or a page load did not do what it
        should, look here first.  Recording starts with the first call
        for a page: it shows what the current document has logged so
        far, and from then on the page's messages are kept (the last 200).

        Args:
            clear: If True, empty the recorded messages after listing them,
                so the next call shows only what the next action caused.

        Returns:
            One "[level] text (url:line)" line per message, "No console
            messages recorded for the current page." when there are none,
            or "Error listing console messages: <message>" on failure."""
        err = self._try_ensure_browser("listing console messages")
        if err is not None:
            return err
        try:
            self._capture_console(self._page)
            # The sync driver only delivers page events while a call is in
            # flight, so the round trip comes FIRST: it pumps events queued
            # since the last tool call into the buffers.  The snapshot and
            # the clear then happen with no driver yield between them.
            title = self._page_title(self._page)
            url = self._page.url
            log = self._record(self._page).console
            if not log:
                return "No console messages recorded for the current page."
            entries = list(log)
            if clear:
                log.clear()
            header = f"Console messages for {title} ({url}) — {len(entries)}:"
            lines = [header]
            for entry in entries:
                where = f" ({entry['where']})" if entry["where"] else ""
                lines.append(f"[{entry['level']}] {entry['text']}{where}")
            return "\n".join(lines)
        except Exception as e:
            self._log_failure(logging.DEBUG, "Exception caught")
            return f"Error listing console messages: {e}"

    def list_network_requests(self, url_filter: str = "", clear: bool = False) -> str:
        """List recent network requests of the current page with their status.

        Shows what the page actually loaded and what every action triggered:
        method, URL, resource type, HTTP status, and failure reason.  When a
        click silently does nothing, the answer is often here (a 4xx/5xx or
        a failed fetch).  The last 300 requests per page are kept.

        Args:
            url_filter: Only show requests whose URL contains this substring
                (e.g. "/api/"). Empty shows everything.
            clear: If True, empty the recorded requests after listing them,
                so the next call shows only what the next action caused.

        Returns:
            One "METHOD status URL (type)" line per request ("..." while
            pending, "FAILED: <reason>" for failed ones), "No network
            requests recorded for the current page." when there are none,
            or "Error listing network requests: <message>" on failure."""
        err = self._try_ensure_browser("listing network requests")
        if err is not None:
            return err
        try:
            # The sync driver only delivers page events while a call is in
            # flight, so the round trip comes FIRST: it pumps events queued
            # since the last tool call into the buffers.  The snapshot and
            # the clear then happen with no driver yield between them.
            title = self._page_title(self._page)
            url = self._page.url
            record = self._record(self._page)
            if not record.network:
                return "No network requests recorded for the current page."
            entries = list(record.network)
            if clear:
                record.network.clear()
                # Retired entries must not linger in the pending index.
                record.pending.clear()
            entries = [e for e in entries if url_filter in e["url"]] if url_filter else entries
            if not entries:
                return f"No network requests matching {url_filter!r}."
            header = f"Network requests for {title} ({url}) — {len(entries)}:"
            lines = [header]
            for entry in entries:
                if entry["error"]:
                    status = f"FAILED: {entry['error']}"
                elif entry["status"] is None:
                    status = "..."
                else:
                    status = str(entry["status"])
                lines.append(f"{entry['method']} {status} {entry['url']} ({entry['type']})")
            return "\n".join(lines)
        except Exception as e:
            self._log_failure(logging.DEBUG, "Exception caught")
            return f"Error listing network requests: {e}"

    def wait_for(self, text: str, timeout: float = 15.0, disappear: bool = False) -> str:
        """Wait until text appears on (or disappears from) the current page.

        Turns "click and hope" into "click and verify": after submitting a
        form or triggering a load, wait for the success/error message
        instead of polling screenshots.  Faster and more reliable than
        re-reading the page in a loop.

        Args:
            text: Text (substring match on the visible text, any run of
                white space reading as one space) to wait for, e.g.
                "Saved" or "Something went wrong".
            timeout: Seconds to wait at most (default 15, capped at 120).
            disappear: If True, wait until the text is gone instead (e.g.
                a "Loading..." spinner).

        Returns:
            The updated accessibility tree once the condition holds, "Timed
            out after Ns waiting for text ..." when it does not, or
            "Error waiting for text ...: <message>" on failure."""
        err = self._try_ensure_browser(f"waiting for text {text!r}")
        if err is not None:
            return err
        timeout = min(max(float(timeout), 0.5), _WAIT_FOR_MAX_SECS)
        # What a viewer can actually read: copies of *text* hidden by
        # display:none, visibility:hidden or collapse, content-visibility:
        # hidden or a closed <details> (all but its first <summary>) count
        # for neither appearing nor disappearing, ALL visible
        # copies must go for a disappearance, and open shadow roots
        # (including text nodes directly under the root) and the values
        # of textareas and of inputs that render their value as text
        # (a text field, <input type="submit" value="...">; not a
        # checkbox's or radio's submission value, a password's cleartext
        # or a hidden field) count too.  The page's rendered text is rebuilt from its text
        # nodes in rendered order (shadow trees in place, a <slot> of a
        # shadow tree expanded to the light DOM assigned to it, whose
        # visibility and line box then follow the slot, not the host; a
        # <slot> outside any shadow tree renders its own children like
        # any inline element): a text node counts
        # when it has layout boxes of its own (a Range over it has
        # client rects: this leaves out display:none, undistributed
        # light DOM under a shadow host, the options of a collapsed
        # <select>, a textarea's stale default text, and keeps
        # display:contents text) and its element is not visibility- or
        # content-visibility-hidden; text inside one line box is joined
        # (<b>Sa</b>ved, a highlighted search hit, reads "Saved") while
        # a block boundary or a rendered <br> separates (two table cells
        # never read as one word); a collapsed <select> contributes its
        # selected option's label and inputs their value.  White space
        # is NOT reproduced the way CSS renders it: every run of white
        # space (source line breaks, &nbsp;, white-space:pre runs) reads
        # as one space on both sides, so "Changes saved" matches
        # "Changes\nsaved" in the source and "Changes&nbsp;saved" alike.
        # Text under a CSS text-transform is matched in both spellings:
        # as the page wrote it (what the accessibility tree shows) and
        # as it is displayed (a screenshot, the text-only content), the
        # case mapped as Chromium maps it, which is not as
        # String.toUpperCase does: upper and lower case in the language
        # computed for the element (-webkit-locale: a lang attribute or
        # the page's Content-Language), tailored for Turkish, Azeri,
        # Greek and Lithuanian only, with Georgian left without upper
        # case; for capitalize, the first letter of each word of a line
        # to title case, one UTF-16 unit at a time (a digraph and a
        # Greek letter with an iota subscript have a title case of
        # their own; a letter with no title case of one unit stays, as
        # ß does).  Text a stylesheet draws before or after an element
        # (the strings and attr() values of a ::before or ::after
        # `content`; no counter, quote mark or alternative text, and no
        # private-use glyph of an icon font) is read where it is
        # displayed, and *text* is looked for with it (the accessibility
        # tree, a screenshot) and without it (the page's own text).
        # Reading those two styles of every element costs more than the
        # rest of a poll (139 ms against 39 on a page of 28,000
        # elements, 64 against 36 on an MDN page of 5,000), so the
        # rules of the style sheets are read first and then only the
        # elements that the selectors of the rules that draw text find
        # (34 ms on that MDN page).  Reading the rules costs about a
        # microsecond each: 18 ms a poll for the 12,000 of a Stack
        # Overflow page and for the 26,000 of a GitHub one.  Every
        # element is read only where the selectors cannot tell: with a
        # sheet of another origin, whose rules a page cannot read, a
        # nested or scoped rule, one for a ::part(), a keyframe that
        # sets `content`, more than 500 such rules, and in a shadow
        # tree that has any.
        # Chromium's innerText is not used: it lists every option of a
        # collapsed <select>, skips SVG and does not cross shadow roots.
        # The rebuild reads the layout of every text node, so a cheap
        # gate runs first: the rendered letters are a subsequence of the
        # raw letters in rendered order (hidden parts deleted), so a
        # needle whose letters are not such a subsequence cannot be on
        # screen.  Letters are compared as code points (an emoji is one
        # letter on both sides) without case or accents, which is what
        # a text-transform changes: folded to lower case and then to
        # upper, so a letter and its other case fold alike whichever
        # way the transform went (ß and SS, ẞ and ß).  Polled every
        # 100 ms rather than per frame.
        predicate = (
            "([text, disappear]) => {"
            " const parentOf = (n) =>"  # flat-tree parent: the <slot> a slotted node renders in
            "   n.assignedSlot || n.parentElement"
            "   || (n.getRootNode && n.getRootNode().host) || null;"
            " const isField = (el) => el.tagName === 'TEXTAREA' || (el.tagName === 'INPUT'"
            "   && !/^(checkbox|radio|hidden|password|file|color|range|image)$/.test(el.type));"
            " const isMenu = (el) => el.tagName === 'SELECT' && !el.multiple && el.size <= 1;"
            " const folded = (n, holder) =>"  # a closed <details> renders its first <summary> only
            "   !!holder && holder.tagName === 'DETAILS' && !holder.open"
            "   && n !== holder.querySelector(':scope > summary');"
            " const skipped = new Map();"  # inside a content-visibility:hidden subtree
            " const isSkipped = (el) => {"
            "   if (!el) return false;"
            "   if (!skipped.has(el))"
            "     skipped.set(el, getComputedStyle(el).contentVisibility === 'hidden'"
            "       || folded(el, parentOf(el)) || isSkipped(parentOf(el)));"
            "   return skipped.get(el); };"
            " const styles = new Map();"
            " const styleOf = (el) => {"
            "   if (!styles.has(el)) styles.set(el, getComputedStyle(el));"
            "   return styles.get(el); };"
            " const visible = (el) =>"  # visibility is inherited: the element's own value decides
            "   !!el && !/^(hidden|collapse)$/.test(styleOf(el).visibility) && !isSkipped(el);"
            " const boxed = (el) => visible(el) && el.getClientRects().length > 0;"
            " const laidOut = (el) => !!el && (el.getClientRects().length > 0"
            "   || (styleOf(el).display === 'contents' && laidOut(parentOf(el))));"
            " const blocks = new Map();"
            " const blockOf = (el) => {"  # the nearest element that starts its own line
            "   if (!el) return null;"
            "   if (!blocks.has(el))"
            "     blocks.set(el, /^(inline|contents|ruby)/.test(styleOf(el).display)"
            "       ? blockOf(parentOf(el)) || el : el);"
            "   return blocks.get(el); };"
            # A `content` that draws no text: none, or strings of what shows no character
            # (the private-use glyphs of an icon font, a zero-width space).
            " const noText = /^(none|normal|(\"[\\p{Co}\\p{Cf}]*\" *)+(\\/.*)?)?$/u;"
            " const textRules = new Map();"  # sheet: the selectors of its rules that draw text
            " const scan = (rules, found) => {"
            "   for (let i = 0, count = rules.length; i < count; i++) {"
            "     const rule = rules[i], selector = rule.selectorText, inner = rule.cssRules;"
            "     if (inner && inner.length) scan(inner, found);"  # @media, @keyframes, nesting
            "     if (selector === undefined) {"
            "       if (rule.styleSheet) found.push(...rulesOf(rule.styleSheet));"  # @import
            # A keyframe and the declarations nested in a rule have no selector of their own;
            # the rule of a @position-try or a @font-face has no `content`.
            "       if (rule.style && !noText.test(rule.style.content || '')) found.push('&');"
            "     } else if (/::(before|after)/.test(selector)"
            "         && !noText.test(rule.style.content))"
            "       found.push(selector);"
            "   } };"
            " const rulesOf = (sheet) => {"
            "   if (!textRules.has(sheet)) {"
            "     const found = [];"
            "     textRules.set(sheet, found);"
            "     try { scan(sheet.cssRules, found); }"
            "     catch (e) { found.push('&'); }"  # another origin's sheet: its rules are unknown
            "   }"
            "   return textRules.get(sheet); };"
            " const rulesIn = (root) =>"
            "   [...root.styleSheets, ...root.adoptedStyleSheets].flatMap(rulesOf);"
            " const targets = new Set();"  # the elements that a rule of the document may draw by
            # Where a selector does not find the elements of its rule (the base of a nested
            # one, a ::part()), every element is read; and past 500 rules, where a query for
            # each costs as much.
            " const selectors = rulesIn(document);"
            " let everywhere = selectors.length > 500 || selectors.some((selector) => {"
            "   let unknown = false;"
            # The selector without its ::before or ::after; an escape and a string are no syntax.
            "   const base = selector.replace(/\\\\[^]|\"(?:[^\"\\\\]|\\\\[^])*\""
            "|(^|[\\s>+~,])?::(?:before|after)(?=,|$)|(::|&|:scope)/g,"
            "     (all, lead, other) => {"
            "       unknown ||= !!other;"
            "       if (other || /^[\\\\\"]/.test(all)) return all;"
            "       return lead === undefined ? '' : lead + '*'; });"
            "   if (unknown) return true;"
            "   try { for (const el of document.querySelectorAll(base)) targets.add(el); }"
            "   catch (e) { return true; }"
            "   return false; }) ? 1 : 0;"
            # Whether an element renders a ::before and ::after: no replaced element or control,
            # but an image that failed, a date, time or file input, a restyled checkbox or radio.
            " const hasPseudos = (el) => !(el instanceof HTMLElement) ? false"
            "   : el.tagName === 'IMG'"
            "     ? el.complete && !el.naturalWidth && !!(el.currentSrc || el.alt)"
            "   : el.tagName === 'INPUT'"
            "     ? /^(file|date|datetime-local|month|time|week)$/.test(el.type)"
            "       || (/^(checkbox|radio)$/.test(el.type) && styleOf(el).appearance === 'none')"
            "   : !/^(AUDIO|BR|CANVAS|COL|COLGROUP|EMBED|IFRAME|METER|OBJECT|PROGRESS|SELECT"
            "|TEXTAREA|VIDEO|WBR)$/.test(el.tagName);"
            " const stringsOf = (content) => {"  # of a computed `content`, up to its alt text
            "   let out = '', depth = 0;"
            "   for (const [token, string] of"
            "       content.matchAll(/\"((?:[^\"\\\\]|\\\\[^])*)\"|[()\\/]/g)) {"
            "     if (token === '(') depth++;"
            "     else if (token === ')') depth--;"
            "     else if (depth) continue;"  # in a url() or a counter()
            "     else if (token === '/') break;"
            "     else out += string.replace(/\\\\([0-9a-f]{1,6}) ?|\\\\([^])/gi,"
            "       (all, hex, ch) => hex ? String.fromCodePoint(parseInt(hex, 16)) : ch);"
            "   }"
            "   return out; };"
            # Text nodes, <br>s, fields, menus and what a sheet draws, in rendered order.
            " const nodes = [];"
            " const addDrawn = (el, which) => {"  # what a sheet draws before or after el, if text
            "   const style = getComputedStyle(el, which);"
            "   const text = stringsOf(style.content).replace(/\\p{Co}/gu, '');"
            "   if (/^\\p{Cf}*$/u.test(text)) return;"
            "   const drawn = {by: el, text};"
            "   styles.set(drawn, style);"
            "   nodes.push(drawn); };"
            " const visit = (n) => {"
            "   if (n.nodeType === 3) { nodes.push(n); return; }"
            "   if (n.nodeType !== 1) return;"
            # The rules of its shadow tree may draw by it, in the tree and by what it slots.
            "   const inside = n.shadowRoot && rulesIn(n.shadowRoot).length ? 1 : 0;"
            "   everywhere += inside;"
            "   const read = (everywhere || targets.has(n)) && hasPseudos(n);"
            "   if (read) addDrawn(n, '::before');"
            "   if (n.tagName === 'BR' || isField(n) || isMenu(n)) nodes.push(n);"
            "   if (n.shadowRoot) walk(n.shadowRoot);"  # its light DOM shows through <slot>s only
            "   else if (n.tagName === 'SLOT' && n.getRootNode() instanceof ShadowRoot)"
            "     n.assignedNodes({flatten: true}).forEach(visit);"
            "   else walk(n);"
            "   if (read) addDrawn(n, '::after');"
            "   everywhere -= inside; };"
            " const walk = (root) => { for (const c of root.childNodes) visit(c); };"
            " const labelOf = (n) => n.nodeType === 3 ? n.data"
            "   : n.by ? n.text"
            "   : isField(n) ? n.value || ''"
            "   : isMenu(n) && n.selectedIndex >= 0 ? n.options[n.selectedIndex].label : '';"
            " const titleOf = (c) => {"  # the title case of one UTF-16 unit
            "   const p = c.charCodeAt(0);"
            "   if (p >= 0x1C4 && p <= 0x1CC)"  # the digraphs DŽ, LJ and NJ: Dž, Lj, Nj
            "     return String.fromCharCode(p - (p - 0x1C4) % 3 + 1);"
            "   if (p >= 0x1F1 && p <= 0x1F3) return '\\u01F2';"  # DZ: Dz
            "   if (p >= 0x10D0 && p <= 0x10FF) return c;"  # Georgian
            "   const up = c.toUpperCase();"
            "   if (up.length === 1) return up;"
            "   if (p >= 0x1F80 && p <= 0x1FA7 && p % 16 < 8)"  # Greek with an iota subscript
            "     return String.fromCharCode(p + 8);"
            "   if (p === 0x1FB3 || p === 0x1FC3 || p === 0x1FF3)"
            "     return String.fromCharCode(p + 9);"
            "   return c; };"
            " let words;"
            " const shownOf = (s, el, before) => {"  # *s* as el's text-transform displays it
            "   const how = styleOf(el).textTransform;"
            "   const upper = /uppercase/.test(how);"
            "   if (upper || /lowercase/.test(how)) {"
            "     const tailored = /^\"(tr|az|el|lt)[\"_@-]/i.exec(styleOf(el).webkitLocale);"
            "     const lang = tailored ? tailored[1] : 'und';"
            "     return upper ? s.toLocaleUpperCase(lang)"
            "       .replace(/[\\u1C90-\\u1CBF]/g, (c) => c.toLowerCase())"
            "       : s.toLocaleLowerCase(lang);"
            "   }"
            "   if (!/capitalize/.test(how)) return s;"
            "   words = words || new Intl.Segmenter(undefined, {granularity: 'word'});"
            "   let out = '';"  # *before*, the line's last character, may continue a word
            "   for (const w of words.segment(before + s.replace(/\\u00a0/g, ' ')))"
            "     out += w.index ? titleOf(w.segment[0]) + w.segment.slice(1) : w.segment.slice(1);"
            "   return out; };"
            " const squash = (s) => s.replace(/\\s+/g, ' ').trim();"
            " const letters = (s) => Array.from(s.toLowerCase().toUpperCase()"
            "   .normalize('NFD').replace(/\\p{M}|\\s/gu, ''));"
            " const subsequence = (needle, hay) => {"
            "   let i = 0;"
            "   for (const ch of hay) if (ch === needle[i] && ++i === needle.length) return true;"
            "   return needle.length === 0; };"
            " const range = document.createRange();"
            " const rendered = (n) => { range.selectNodeContents(n);"
            "   return range.getClientRects().length > 0; };"
            " const needle = squash(text);"
            " let found = false;"
            " if (document.body) {"
            "   const top = document.documentElement;"  # a sheet may draw by the root element too
            "   const readTop = everywhere || targets.has(top);"
            "   if (readTop) addDrawn(top, '::before');"
            "   visit(document.body);"
            "   if (readTop) addDrawn(top, '::after');"
            "   if (subsequence(letters(needle), letters(nodes.map(labelOf).join('')))) {"
            # Two readings, with and without what a sheet draws: each as written and as
            # displayed, with the last character displayed, which may continue a word.
            "     const full = {out: [], shown: [], last: ' ', box: null};"
            "     const plain = {out: [], shown: [], last: ' ', box: null};"
            "     const add = (to, n, box, holder) => {"
            "       if (to.box !== null && box !== to.box) {"
            "         to.out.push(' '); to.shown.push(' '); to.last = ' '; }"
            "       const shown = shownOf(labelOf(n), holder, to.last);"
            "       to.out.push(labelOf(n)); to.shown.push(shown);"
            "       to.last = shown.slice(-1) || to.last;"
            "       to.box = box; };"
            "     const anyDrawn = nodes.some((n) => n.by);"
            "     for (const n of nodes) {"
            "       let box = n, holder = n;"
            "       if (n.nodeType === 3) {"
            "         holder = parentOf(n);"
            "         if (!visible(holder) || folded(n, holder) || !rendered(n)) continue;"
            "         box = blockOf(holder);"
            "       } else if (n.by) {"
            "         const style = styleOf(n);"
            "         if (style.display === 'none' || /^(hidden|collapse)$/.test(style.visibility)"
            "             || isSkipped(n.by) || !laidOut(n.by)) continue;"
            "         if (/^(inline|contents|ruby)/.test(style.display)) box = blockOf(n.by);"
            "       } else if (!boxed(n)) continue;"
            "       add(full, n, box, holder);"
            "       if (anyDrawn && !n.by) add(plain, n, box, holder);"
            "     }"
            "     found = [full.out, full.shown, plain.out, plain.shown].some((parts) =>"
            "       squash(parts.join('')).includes(needle));"
            "   }"
            " }"
            " return disappear ? !found : found; }"
        )
        try:
            handle = _wait_for_function(self._page, predicate, [text, disappear], timeout * 1000)
            self._dispose_handle(self._page, handle)
            return self._get_ax_tree()
        except web_stealth.playwright_api().TimeoutError:
            verb = "disappear" if disappear else "appear"
            return f"Timed out after {timeout:g}s waiting for text {text!r} to {verb}."
        except Exception as e:
            self._log_failure(logging.DEBUG, "Exception caught")
            return f"Error waiting for text {text!r}: {e}"

    def attach_to_chrome(self, cdp_url: str = "http://localhost:9222") -> str:
        """Attach to a real Chrome/Chromium the user started, and drive its tabs.

        Some tasks need the user's own logged-in browser sessions (SSO,
        corporate apps, accounts with passkeys).  The user starts Chrome
        with remote debugging enabled — e.g.
        ``chrome --remote-debugging-port=9222`` — and this tool connects
        to it over the Chrome DevTools Protocol and adopts its newest
        tab.  From then on every browser tool (click, type_text,
        evaluate_script, list_console_messages, list_network_requests,
        screenshot, ...) operates on the user's real browser, with its
        real cookies and logins.  close_browser() detaches again WITHOUT
        closing the user's Chrome; the built-in stealth Chromium takes
        over on the next call.

        The adopted tab, and every tab you go on to in that Chrome, is
        also shown live in a Browser tab on every KISS surface, where
        the user can watch, click and type, also from a device that
        cannot see that Chrome.  Closing the Browser tab leaves the
        Chrome tab open.

        WARNING: this acts with the full authority of the user's logged-in
        sessions.  Only attach when the user asked for it, and prefer
        reading over acting.

        Args:
            cdp_url: The DevTools endpoint of the user's browser
                (default "http://localhost:9222").

        Returns:
            The accessibility tree of the adopted tab, or
            "Error attaching to Chrome at <url>: <message>" on failure."""
        refusal = self._owners_tool("attach_to_chrome")
        if refusal:
            return refusal
        if self._live:
            # Live mode and an attached user browser are mutually
            # exclusive: leave the Browser tab first (its tab belongs to
            # the daemon's browser; closing it here would be wrong, and
            # a leftover _live flag would route the NEXT teardown into
            # _detach_live's page.close() on the user's tab).  Only a tab
            # taken over from a hand-off is closed, as wherever it is left.
            self._close_browser_only(keep_live_tab=True)
            self._live, self._handoff = False, None
        # Attached again to the Chrome it is attached to, the tool keeps
        # the Browser tab of the tab it adopts again: the detach below is
        # not a leave-taking for that one.  The Browser tabs of the other
        # tabs close once it is adopted: they hang on the pages of the
        # connection that ends here, which never hear of their tabs again.
        kept: dict[str, Any] = {}
        if cdp_url == self._attached_url:
            kept, self._mirrored = self._mirrored, kept
        try:
            self._close_browser_only()
        finally:
            # Also when a Stop ends the detach: the Browser tabs stay the
            # tool's to close.
            self._mirrored.update(kept)
        try:
            playwright = self._ensure_playwright()
            browser = self._driver_call(
                partial(playwright.chromium.connect_over_cdp, cdp_url, timeout=15000),
                15000,
                "Attaching to Chrome",
            )
        except Exception as e:
            self._log_failure(logging.DEBUG, "Exception caught")
            self._unmirror_tabs()
            return f"Error attaching to Chrome at {cdp_url}: {e}"
        try:
            pages = [
                p
                for context in browser.contexts
                for p in context.pages
                if not p.is_closed() and not _is_browser_ui(p)
            ]
            if not pages:
                raise RuntimeError("no open tabs found")
        except Exception as e:
            self._log_failure(logging.DEBUG, "Exception caught")
            try:
                _cdp_call(browser, browser._impl_obj.close)
            except Exception:  # noqa: BLE001 - already gone
                self._log_failure(logging.DEBUG, "Exception caught")
            self._unmirror_tabs()
            return f"Error attaching to Chrome at {cdp_url}: {e}"
        # Marked as the user's before the tool holds anything of it: no
        # Stop leaves its context to be closed as that of a launched browser.
        self._attached_url = cdp_url
        browser.on("disconnected", self._on_browser_lost)
        self._browser = browser
        # The newest regular tab wins; its own context becomes this
        # tool's context (tab listing, popup detection) so a browser
        # with several contexts still behaves.
        self._context = pages[-1].context
        # The user's Chrome took over: a session stranded by a failed
        # show_browser(), or kept for the end of a hand-off, is not
        # brought back after it.
        self._stranded_session = self._parked_session = None
        try:
            self._adopt_page(pages[-1])
            self._unmirror_tabs(keep=pages[-1])
            return self._get_ax_tree()
        except Exception as e:  # a tab that cannot be adopted or read (wedged, no <body>)
            self._log_failure(logging.DEBUG, "Exception caught")
            self._close_browser_only()
            return f"Error attaching to Chrome at {cdp_url}: {e}"

    def use_my_chrome(
        self,
        action: str,
        tab_id: int = 0,
        url: str = "",
        script: str = "",
        uid: int = 0,
        text: str = "",
        timeout: int = 30,
    ) -> str:
        # The docstring is my_chrome.use_my_chrome's (assigned below the
        # method): one tool, whichever agent holds it.  A screenshot goes
        # to the scratch dir, so that it leaves nothing in the work tree.
        refusal = self._owners_tool("use_my_chrome")
        if refusal:
            return refusal
        shot_dir = self._scratch_dir or str(kiss_tmp_dir())
        return my_chrome.run_action(action, tab_id, url, script, uid, text, timeout, shot_dir)

    use_my_chrome.__doc__ = my_chrome.use_my_chrome.__doc__

    def open_in_user_browser(self, url: str) -> str:
        """Open a sign-in, consent or authorization page in the user's own browser.

        Call this the moment you have a URL the user would otherwise have to
        open for an authentication step with a third-party website, app,
        command-line tool or connector (an OAuth consent page, a device-code
        page such as github.com/login/device, a `gh auth login` / `gcloud auth
        login` link, a developer console where a token or API key is made).
        Never just show such a URL and ask the user to open it: open it first,
        then ask for the action. The page goes to the user's Chrome through
        the KISS extension (where they are signed in, and you can complete the
        page with use_my_chrome), else their default browser, else the Browser
        tab streamed to every KISS surface (you complete it there with
        go_to_url of the same URL).

        Args:
            url: The http(s) page to open.

        Returns:
            Where the page opened and what to do next: complete the page
            yourself and ask the user only for a secret of theirs (password,
            passkey, 2FA code, CAPTCHA), or ask the user to complete it in the
            browser it opened in; the URL itself is shown to the user only
            when no browser could be opened.
        """
        refusal = self._owners_tool("open_in_user_browser")
        if refusal:
            return refusal
        if urlparse(url).scheme not in ("http", "https"):
            return f"Error: only an http(s) URL can be opened for the user, not {url!r}."
        return browser_handoff.browser_handoff_note(url, browser_handoff.open_for_user(url))

    def close(self, exiting: bool = False) -> str:
        """Close the browser and release resources. Call when done with the session or before exit.

        A page shown in the Browser tab stays open there for the user;
        only this tool's connection to it is dropped.  A tab taken over
        from a sign-in hand-off is closed: no agent can take it again.

        The next call of a tool launches a browser again, unless the
        interpreter's exit ran this close (the tool's ``atexit`` hook
        passes *exiting*).  A step still under way on another thread
        then opens none (:meth:`_ensure_browser`): no hook is left to
        close it or to delete its throwaway profile.

        Args:
            exiting: Whether the interpreter is exiting.

        Returns:
            "Browser closed." (always, even if nothing was open)."""
        if exiting:
            self._exiting = True
        self._close_browser_only(keep_live_tab=True)
        self._stranded_session = self._parked_session = None
        if self._playwright:
            _stop_playwright(self._playwright)
        self._playwright = None
        atexit.unregister(self.close)
        if self._ephemeral_dir:
            self._rmtree_logged(self._ephemeral_dir, _PROFILE_FREE_SECS)
        return "Browser closed."

    def close_browser(self) -> str:
        """Close the Chromium browser and free its OS process.

        Use when you are done with web browsing for now (its purpose is
        over) so the browser does not stay running for the rest of a
        long task. Safe to call anytime: the next web tool call (e.g.
        go_to_url) automatically relaunches a fresh browser with the same
        profile, so logins are preserved. While the page is shown in the
        Browser tab this closes that tab on every surface.

        Returns:
            "Browser closed. It will relaunch automatically on the next web tool call."."""
        # What a take-over kept is this tool's own session from before it
        # (_take_handoff_tab): the browser that relaunches gets it back.
        handoff = self._handoff
        self._close_browser_only()
        if not handoff:
            self._stranded_session = None
        return "Browser closed. It will relaunch automatically on the next web tool call."

    def show_browser(self, visible: bool = True) -> str:
        """Show the page to the user, live, in a Browser tab on every KISS surface.

        Call this whenever the user should see or interact with a page:
        an interactive login or OAuth consent, a CAPTCHA or "unusual
        traffic" bot check, a demo or test of a web app the user wants to
        watch, or any browsing the user asked to follow live. The page you
        are on reopens as a Browser tab that every surface switches to;
        the user can click and type in it while you keep driving the same
        page with the other web tools (screenshot, click, type_text,
        get_page_content, ...). That browser keeps its cookies and logins
        across tasks and daemon restarts, and the cookies of the current
        headless session are carried into it. Without a KISS daemon the
        browser is shown as a window on the machine instead. Pass
        visible=False when the human part is done: the tab closes and
        browsing continues headless with the cookies carried back.

        A Browser tab you were put on by go_to_url (a sign-in page that
        was opened for the user) is the exception: visible=False closes
        that tab and carries nothing. Its page is not opened again
        anywhere, no cookie of it reaches your headless browser, and you
        continue headless where you were before you took the tab over.

        Args:
            visible: True to show the page to the user, False to return to
                headless browsing.

        Returns:
            The accessibility tree of the reopened page, or
            "Browser is now visible in the Browser tab."/"Browser is now
            headless." when no page was open or the tab you left was one
            go_to_url put you on, or
            "Error <doing something>: <message>" on failure."""
        refusal = self._owners_tool("show_browser")
        if refusal:
            return refusal
        state = "visible" if visible else "headless"
        alive = self._is_alive()
        shown = self._live or not self._headless
        # A Chrome the user started is theirs, not the Browser tab: the page
        # moves into the tab on visible=True, and visible=False leaves that
        # Chrome (running) for the headless browser instead of being a no-op.
        already = shown if visible else not shown and self._attached_url is None
        if already and alive:
            return f"Browser is already {state}."
        # With no browser to capture from, the session an earlier failed
        # switch left behind is still the one to carry.  A tab taken over
        # from a hand-off (_take_handoff_tab) is part of no carry: nothing
        # is read from it, and what that take-over kept goes into this
        # tool's own browser alone, when it launches (_ensure_browser).
        handoff = self._handoff
        session = None
        if not handoff:
            if alive and not self._live:
                # What a hand-off kept for this browser still waits for it
                # where a Stop cut its return short: it goes back first, so
                # that the switch carries this browser with it.
                self._resume_parked_session()
                self._resume_stranded_session()
            session = self._capture_session() if alive else self._stranded_session
            self._stranded_session = None
        try:
            self._close_browser_only()
            self._live = visible and self._live_browser is not None
            self._handoff = None
            self._headless = not visible or self._live
            err = self._try_ensure_browser(f"making the browser {state}")
            if err is None and not handoff:
                self._restore_session(session)
                if session is not None and session.url:
                    return self._open_url(session.url)
        except BaseException:
            # A Stop before the other browser has the session and its
            # page, whose only copy is this call's from the close of the
            # first on: it waits as that of a failed switch does.  With
            # none to keep, the next call opens what this one was asked for.
            if session is not None:
                self._strand(session, handoff)
            raise
        if err is not None:
            self._strand(session, handoff)
            # Browsing goes on headless: a window that cannot open (no X
            # server) would fail every later tool call the same way.
            self._headless = True
            return err
        if self._live:
            return "Browser is now visible in the Browser tab."
        return f"Browser is now {state}."

    def _strand(self, session: _Session | None, handoff: Any) -> None:
        """Keep *session* for the tool's own browser after a switch that did not get there.

        The browser the session was captured from is closed: the session
        waits for the one the next tool call launches, or finds launched
        (:meth:`_resume_stranded_session`).  A Browser tab the switch was
        to move into is left, for headless browsing.  What a hand-off's
        tab held (*handoff*) is part of no carry and is not kept.
        """
        if self._live:
            self._detach_live(close_tab=True)
            self._live, self._headless = False, True
        if not handoff:
            self._stranded_session = session

    def _resume_stranded_session(self) -> None:
        """Move the session of a failed ``show_browser()`` into the browser just launched.

        The switch closed the browser it captured the session from before
        the other one failed to open; without this the headless browser
        that takes over starts on a blank page, logged out.  A page that
        cannot be reopened is logged: the tool call that launched the
        browser goes on with the cookies restored.  A Stop on the way
        leaves the session kept, and the next call brings it back, again
        in full.
        """
        session = self._stranded_session
        if session is None:
            return
        self._restore_session(session)
        if session.url:
            try:
                self._goto(session.url)
            except Exception:  # noqa: BLE001 - unreachable right now
                self._log_failure(logging.DEBUG, "Could not reopen the page of a failed switch")
        self._stranded_session = None

    def _resume_parked_session(self) -> None:
        """Bring this tool's own session back into its browser, launched again after a hand-off.

        The browser was closed for the tab :meth:`_take_handoff_tab` took;
        the one just launched on the same profile gets back what lived in
        memory only (session cookies), the page's ``localStorage`` and the
        page itself.  None of it counts as carried in from another
        browser: the record of what the last switch carried stays as it
        was before the take-over, so the next ordinary switch reconciles
        exactly what it would have without the hand-off.  A page that
        cannot be reopened is logged.  A Stop on the way leaves the
        session kept, and the next call brings it back, again in full
        (:meth:`_ensure_browser`, and :meth:`show_browser` before it
        reads this browser).
        """
        session = self._parked_session
        if session is None:
            return
        carried = self._carried_cookies, self._carried_storage
        try:
            self._carried_cookies, self._carried_storage = [], ("", set())
            self._restore_session(session)
            if session.url:
                try:
                    self._goto(session.url)
                except Exception:  # noqa: BLE001 - the page may be gone by now
                    self._log_failure(
                        logging.DEBUG, "Could not reopen the page left for a hand-off"
                    )
            self._parked_session = None
        finally:
            self._carried_cookies, self._carried_storage = carried

    def _capture_session(self) -> _Session:
        """Return what to carry into the browser that takes over the session.

        Chromium cannot switch between headless and visible without being
        restarted, and the Browser tab is a different browser altogether,
        so the page's URL, the context's cookies (a login or bot-check
        flow is usually mid-way through setting them) and the page
        origin's ``localStorage`` (token-based logins) travel along; they
        are handed to the new browser by :meth:`_restore_session`.  The
        caller checks :meth:`_is_alive` first.

        Returns:
            The session to restore (``url`` empty when nothing worth
            reopening is loaded).
        """
        # The user may have opened a tab themselves while the window was
        # visible; that newest tab is the one worth carrying over.  While
        # no window shows, nobody but the agent opens tabs, and the newest
        # is not its page (a popup it followed and left again); in the
        # Browser tab, and in a Chrome the user started, the newest page
        # may be an unrelated tab of the user's.
        if not self._live and self._attached_url is None and not self._headless:
            self._check_for_new_tab()
        url = self._page.url
        if url.startswith("about:"):
            url = ""
        session = _Session(url, None)
        if self._attached_url is not None:
            # The cookie jar and localStorage are the user's own Chrome
            # profile (attach_to_chrome): only the URL may leave it.
            return session
        try:
            # Bounded like the liveness probe: the Browser tab's browser
            # may have stopped answering (the caller's probe counts a
            # silent one as alive).
            session.cookies = _cdp_call(self._context, self._context._impl_obj.cookies)
        except Exception:  # noqa: BLE001 - closed under the switch, or not answering
            self._log_failure(logging.DEBUG, "Could not read cookies before relaunch")
        if url:
            try:
                session.origin, session.local_storage = self._read_page(
                    self._page, "() => [location.origin, Object.entries(localStorage)]"
                )
            except Exception:  # noqa: BLE001 - opaque origin (data:) or a stuck page
                self._log_failure(logging.DEBUG, "Could not read localStorage before relaunch")
        return session

    def _restore_session(self, session: _Session | None) -> None:
        """Move *session* into the freshly launched browser.

        Cookies are added, and the cookies carried in at the previous
        switch that have since died (logged out, expired) are deleted so
        they do not come back to life; other cookies of the destination
        are left alone.  The origin's ``localStorage`` is reconciled the
        same way by opening the page once before the caller navigates to
        it properly.  With nothing captured (the page was already closed)
        nothing is deleted either, nor when the jar could not be read
        (the user's own Chrome, a browser that did not answer): an empty
        capture is not a logout, and that switch carries no cookies.
        Nor does a switch whose import failed: only cookies the
        destination took can later die there.

        Args:
            session: What :meth:`_capture_session` returned.
        """
        if session is None:
            self._carried_cookies, self._carried_storage = [], ("", set())
            return
        if session.cookies is not None:
            alive = {_cookie_key(c) for c in session.cookies}
            for cookie in self._carried_cookies:
                if _cookie_key(cookie) not in alive:
                    try:
                        self._delete_cookie(cookie)
                    except Exception:  # noqa: BLE001 - the page's CDP session did not answer
                        self._log_failure(
                            logging.DEBUG, "Could not drop a dead cookie after relaunch"
                        )
        self._carried_cookies = []
        if session.cookies:
            try:
                # Bounded like the capture: the Browser tab's browser may
                # stop answering right after it opened the tab.
                _cdp_call(
                    self._context, partial(self._context._impl_obj.add_cookies, session.cookies)
                )
            except Exception:  # noqa: BLE001 - a malformed cookie, or not answering
                self._log_failure(logging.DEBUG, "Could not restore cookies after relaunch")
            else:
                self._carried_cookies = session.cookies
        self._restore_local_storage(session)

    def _delete_cookie(self, cookie: dict[str, Any]) -> None:
        """Delete *cookie* (one name, domain, path and partition) from the current browser.

        ``BrowserContext.clear_cookies`` knows no partition: it takes
        every partition's cookie of that name, domain and path with it,
        another top-level site's live login among them.  The CDP call
        names the partition the way the driver does when it adds a
        partitioned cookie (``hasCrossSiteAncestor`` is the driver's
        non-standard ``_crHasCrossSiteAncestor``, true by default); without
        one, only the unpartitioned cookie goes.  Bounded like every CDP
        round trip (:func:`_cdp_call`).
        """
        params: dict[str, Any] = {
            "name": cookie["name"],
            "domain": cookie["domain"],
            "path": cookie["path"],
        }
        if cookie.get("partitionKey"):
            params["partitionKey"] = {
                "topLevelSite": cookie["partitionKey"],
                "hasCrossSiteAncestor": cookie.get("_crHasCrossSiteAncestor", True),
            }
        session = self._page_session(self._page)
        _cdp_call(self._page, partial(session.send, "Network.deleteCookies", params))

    def _restore_local_storage(self, session: _Session) -> None:
        """Write the captured origin's localStorage into the current browser.

        Keys carried in at the previous switch for the same origin that
        are gone now are removed.  The page is opened once for the write,
        which is skipped if it lands on another origin.  The write is
        bounded like every page read (:meth:`_read_page`): a page whose
        script wedges the renderer right after commit must not hang the
        switch of browser forever.
        """
        keys = {key for key, _ in session.local_storage}
        carried_origin, carried_keys = self._carried_storage
        removed = sorted(carried_keys - keys) if carried_origin == session.origin else []
        # Only keys actually written count as carried: a skipped write must
        # not make their later absence look like a logout.
        self._carried_storage = ("", set())
        if not session.origin or not (session.local_storage or removed):
            return
        try:
            self._goto(session.url, wait_until="commit")
            [written] = self._read_page(
                self._page, _RESTORE_STORAGE_JS, [session.origin, session.local_storage, removed]
            )
        except Exception:  # noqa: BLE001 - the origin is unreachable right now
            self._log_failure(logging.DEBUG, "Could not restore localStorage after relaunch")
            return
        if written:
            self._carried_storage = (session.origin, keys)
        else:
            logger.debug(
                "localStorage not restored: %s moved to another origin", self._logged(session.url)
            )

    def _owners_tool(self, name: str) -> str:
        """Return why the tool *name* is not for a guest; ``''`` when the caller may use it.

        Returns:
            The tool's answer when *name* is one of :data:`_OWNERS_TOOLS`
            and this is a guest's browser or the call is made for a
            guest; ``''`` otherwise.
        """
        why = _OWNERS_TOOLS.get(name)
        if why is None or (self._guest is None and not guest.active()):
            return ""
        return f"Error: {name} is not for a guest of this machine: {why}."

    def get_tools(self) -> list[Callable[..., str]]:
        """Return callable web tools for registration with an agent.

        Returns:
            List of callables: go_to_url, click, type_text, press_key, scroll, screenshot,
            get_page_content, evaluate_script, list_console_messages,
            list_network_requests, wait_for, attach_to_chrome, use_my_chrome,
            open_in_user_browser, show_browser, close_browser. Does not include
            close. A guest of the machine gets them without attach_to_chrome,
            use_my_chrome, open_in_user_browser and show_browser
            (:data:`_OWNERS_TOOLS`)."""
        tools: list[Callable[..., str]] = [
            self.go_to_url,
            self.click,
            self.type_text,
            self.press_key,
            self.scroll,
            self.screenshot,
            self.get_page_content,
            self.evaluate_script,
            self.list_console_messages,
            self.list_network_requests,
            self.wait_for,
            self.attach_to_chrome,
            self.use_my_chrome,
            self.open_in_user_browser,
            self.show_browser,
            self.close_browser,
        ]
        return [tool for tool in tools if not self._owners_tool(tool.__name__)]
