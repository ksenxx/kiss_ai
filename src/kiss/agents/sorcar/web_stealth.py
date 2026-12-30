# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Make the KISS browser look like a person's Chrome to bot-protection vendors.

Analysis of the task history (``history.db`` in the brand's home directory,
Sept 2026) found 95 hosts answering the browser tool with a
bot-protection page: Cloudflare managed challenges
(stackoverflow, dl.acm.org, npmjs, readthedocs sites, congress.gov, ...),
Cloudflare hard blocks (medium.com), Akamai "Access Denied" (carmax,
costco), Anubis (dblp, archwiki), Imperva (cato.org), PerimeterX
(walmart) and Google's ``/sorry/`` "unusual traffic" page.  Measured
against 14 of those URLs from the same machine, the stock configuration
(Playwright driver, headless Chromium) got 4 pages; Patchright driving a
headed Chromium on a virtual display got 11.  Re-measured in Oct 2026
(Patchright 1.63, Google Chrome 154 on Xvfb) all 13 hosts load; what
remained was PerimeterX's press-and-hold widget on walmart product pages
and fiverr (now pressed like a person, see :func:`press_hold_secs`),
Anubis proof-of-work pages that needed more than 12 s on a loaded VM
(see :func:`challenge_wait_secs`), and two article pages that merely
*talked* about "press and hold" being mistaken for the widget (the
patterns below now require the block page's own wording).  The hold
itself is what HUMAN's widget wants: whenever the widget's state could
be read, the bar said "HUMAN CHALLENGE COMPLETED, PLEASE WAIT" after
about 4 s of holding, and fiverr then served the real page (three
natural challenges; a challenge forced with a ``PhantomJS`` user agent
re-serves itself, as HUMAN's docs say).  Whether the vendor *accepts* a
solution is decided on its side from the IP's and session's score: in
two sessions on this datacenter IP the challenge stayed after two holds,
and the page is then reported for the user, as a person stuck in the
same loop would be.  By late Oct 2026 fiverr's widget frame spanned a
600 px column with its 310 px button at the left edge, so holds at the
middle of ``#px-captcha`` often missed the button (fiverr blocked after
two holds on 30 Oct); the button itself is pressed now
(:func:`press_and_hold_box`).  On 30 Oct 2026 semanticscholar.org, which
had served paper and search pages all September, began answering them
with AWS WAF's CAPTCHA action (HTTP 405, title "Human Verification",
"Let's confirm you are human", a "Begin" button opening a picture
puzzle; https://docs.aws.amazon.com/waf/latest/developerguide/waf-captcha-and-challenge.html).
An un-automated Google Chrome with a fresh profile gets the same puzzle
from this machine, so it rates the network's IP address, not the
browser: the page is recognised (by its wording, or by its title and
``captcha.awswaf.com`` script for other languages) and reported after a
3 s grace -- nothing is pressed, since the puzzle needs a person -- and the
same paper or search is then looked up on Crossref, the DOI registry's
open API, which served every probe from this network (:func:`content_fallback`;
Semantic Scholar's own API answers 429 to nine of ten unauthenticated
calls and OpenAlex rate-limits anonymous search under load).  AWS WAF's
*Challenge* action (HTTP 202) is a blank interstitial whose
``token.awswaf.com/.../challenge.js`` acquires a token and reloads the
page in about a second; read before that, it was an "(empty page)" three
times in the task history, so a blank page carrying that script is now
waited out like a Cloudflare challenge.  On 3 Nov 2026 a research task
met two more pages that came back as content, unrecognised: Stack
Overflow's own "Human verification" page (``/nocaptcha?s=<id>``, where
``/search?q=`` redirects a visitor it rates a script; a Google reCAPTCHA
v2 box, "Check the CAPTCHA box, and we'll be out of your way") and
Reddit's "You've been blocked by network security" page (HTTP 403 on
every reddit.com host -- www, old.reddit.com's "whoa there, pardner!",
the ``.json`` API -- its network policy on data-centre, cloud and VPN
addresses, lifted only for logged-in accounts).  The reCAPTCHA box is
ticked like Turnstile's; from this machine the tick opens a picture
puzzle at once (:data:`RECAPTCHA_PUZZLE_OPEN_JS` ends the wait there),
on a network Google rates better the page submits itself.  Reddit's
page is static, so it gets no wait; both are reported with the way out
(:func:`block_advice`).  The same task also got a Cloudflare interstitial
back from a ``click`` on a search result: only ``go_to_url`` settled
challenges, so clicks, typed submissions and key presses that navigate
now do too.  On 22 Nov 2026 walmart.com's product page, which had loaded
on most days, stayed behind HUMAN's press-and-hold page, for four
reasons found one under the other.  The widget was its "Enhanced
Accessibility Mode": a round 40 px "Accessible challenge" icon ahead of
the bar, and the icon was held (:func:`press_and_hold_box` takes the
largest button now).  The bar took up to 9.2 s to fill, more than the low
end of the 8-10 s hold (:func:`press_and_hold_full` keeps it down until
it says it is full).  Held properly, the completed holds were still not
accepted: the site answers every page opened cold with the check and
remembers the browser for it, and serves the same page to a browser that
opened its front page first (:func:`front_page_url`) -- unless that
browser reports UTC, a server's timezone, from an address in Iowa
(:func:`browser_timezone`).  On 24 Dec 2026 medium.com answered pages
opened in a fresh browser with Cloudflare's block page (HTTP 403,
"Sorry, you have been blocked"), which the tool waited on for 12 s and
reported as final.  It is not: the page carries Cloudflare's Precursor
script, which is given a ``cf_clearance`` cookie, and the page asked for
again with it is the ordinary challenge, mostly the block page once
more with a newer clearance, and then the content -- what a person gets
by opening the page again (:func:`untried_clearance`).  justia.com's
block page, new that day and shown to an un-automated Google Chrome
too, came back with its clearance unchanged: it is reported after a
5 s wait with advice that names no check to complete
(:func:`block_advice`).  Four groups of helpers, all consumed by
:mod:`kiss.agents.sorcar.web_use_tool`:

* **Engine**: :func:`playwright_api` prefers Patchright, a patched
  Playwright driver that does not send the ``Runtime.enable`` CDP command
  every anti-bot script fingerprints (https://github.com/Kaliiiiiiiiii-Vinyzu/patchright);
  :func:`chrome_channel` prefers an installed Google Chrome over the
  bundled Chromium.
* **Virtual display**: :func:`virtual_display` starts one Xvfb per process
  so Chromium runs *headed* on a server without a screen.  Headless mode
  is the single strongest bot signal (benchmark: 100% -> 40% bypass for
  the same engine, https://github.com/techinz/browsers-benchmark).
* **Timezone**: :func:`browser_timezone` gives Chromium on a machine that
  keeps UTC the zone of the address it reaches the web from.
* **Human input**: :func:`mouse_path` (Bezier pointer paths),
  :func:`typing_chunks` (uneven typing cadence), :func:`hold_tremor`
  (the resting hand on a held button) and :func:`challenge_vendor`
  (recognise a bot-protection page so the tool can wait for it to clear,
  press its widget, and report it plainly), with
  :func:`challenge_wait_secs` / :func:`press_hold_secs` /
  :func:`widget_presses` / :data:`PRESS_AND_HOLD_BOX_JS` /
  :func:`press_and_hold_box` / :func:`press_and_hold_full` describing
  how each vendor's page is waited on and pressed, and
  :func:`front_page_url` / :func:`perimeterx_cookies` /
  :data:`FORGET_PERIMETERX_JS` how HUMAN's check is started over, and
  :func:`untried_clearance` when a page Cloudflare blocked is asked for
  again.
"""

from __future__ import annotations

import atexit
import contextlib
import http.client
import json
import logging
import os
import queue
import random
import re
import selectors
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import zoneinfo
from collections.abc import Callable
from functools import partial
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import Any
from urllib.parse import parse_qs, quote_plus, unquote, urlparse, urlsplit

from kiss.agents.sorcar import http_deadline
from kiss.core import user_context
from kiss.core.locked import locked
from kiss.core.processes import (
    child_environ,
    exited_unreaped,
    pid_handed_on,
    terminate_process_group,
)
from kiss.core.tool_interrupt import call_without_injection, raise_if_interrupted

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Engine selection
# ---------------------------------------------------------------------------

_API_MODULE: ModuleType | None = None
_API_LOCK = threading.RLock()


@locked(_API_LOCK)
def playwright_api() -> ModuleType:
    """Return the sync Playwright API module to drive Chromium with.

    Patchright is a drop-in replacement whose driver avoids the
    ``Runtime.enable`` / ``Console.enable`` CDP leaks that Cloudflare,
    Akamai and DataDome fingerprint; it is used whenever it is importable
    and the stock ``playwright`` package is the fallback.

    Task threads call this concurrently; the lock makes the import and
    the dead-driver guard install one critical section, and the module
    is published only once it is guarded, so no caller drives an
    unguarded API and ``SyncBase._sync`` is wrapped exactly once.  The
    way to give a driver an environment of its own is installed in the
    same section (:func:`start_driver`).

    Returns:
        ``patchright.sync_api`` or ``playwright.sync_api``.
    """
    global _API_MODULE
    if _API_MODULE is None:
        try:
            api = import_module("patchright.sync_api")
        except ImportError:  # pragma: no cover — patchright is a declared dependency
            api = import_module("playwright.sync_api")
        _guard_sync_api_against_dead_driver(api)
        _hand_drivers_their_environment(api)
        _API_MODULE = api
    return _API_MODULE


# The environment of the driver the calling thread is starting (``env``),
# from :func:`start_driver` until the driver's start has taken it.  It is
# per thread, not a context variable: the sync API spawns the driver in
# its dispatcher greenlet, which runs on the calling thread but in an
# empty ``contextvars`` context.
_DRIVER_START = threading.local()


def start_driver(
    start: Callable[[], Any],
    env: dict[str, str],
    command: Callable[[list[str], dict[str, str]], tuple[list[str], dict[str, str], str | None]]
    | None = None,
) -> Any:
    """Call *start*, the ``start`` of a sync Playwright manager, so that its driver gets *env*.

    The package starts its Node driver with a copy of this process's
    environment and takes no other.  The driver of a guest's browser
    (:mod:`kiss.core.user_context`) must not carry the machine's API
    keys, and its temporary files (downloads, a profile it makes itself)
    belong in the guest's store, which it finds through ``TMPDIR``; the
    browser the driver launches inherits what the driver has unless the
    launch names an environment.  A guest's driver is also not started
    as the package starts it: *command* turns that start into one
    inside the guest's sandbox (:func:`kiss.core.guest.browser_command`).

    Args:
        start: Starts the driver on the calling thread and returns the
            Playwright object.
        env: The driver's complete environment; the variables the
            package adds for its driver are added to it.
        command: Given the command the package starts its driver with
            and that environment, returns the command and the
            environment to start instead and the folder to start it in
            (``None``: this process's).  ``None`` starts the driver as
            the package does.

    Returns:
        What *start* returned.

    Raises:
        RuntimeError: The driver started without taking *env* or
            *command* (a layout of the package this module does not
            know): the caller must stop it.
    """
    _DRIVER_START.env = env
    _DRIVER_START.command = command
    try:
        playwright = start()
        if _DRIVER_START.env is not None or _DRIVER_START.command is not None:
            raise RuntimeError(
                "the Playwright driver did not take the environment and the command it was given"
            )
        return playwright
    finally:
        _DRIVER_START.env = _DRIVER_START.command = None


def _hand_drivers_their_environment(api: ModuleType) -> None:
    """Make a driver start of *api*'s package take the environment :func:`start_driver` names.

    Wraps the function the package's transport builds the driver's
    environment with (:func:`playwright_api` calls this once per
    process): a start made through :func:`start_driver` gets that call's
    environment plus what the package itself sets for its driver, every
    other start what it got before.  The transport's ``asyncio``, whose
    ``create_subprocess_exec`` starts the driver, is wrapped the same
    way for the command of such a start (:class:`_DriverSpawner`).
    """
    pkg = api.__name__.split(".")[0]
    try:
        transport = import_module(f"{pkg}._impl._transport")
        original = transport.get_driver_env
        spawner = _DriverSpawner(transport.asyncio)
    except (ImportError, AttributeError):  # pragma: no cover — another API layout
        logger.debug("No driver environment to hand over in %s", pkg, exc_info=True)
        return
    setattr(transport, "get_driver_env", partial(_driver_env, original))
    setattr(transport, "asyncio", spawner)


class _DriverSpawner:
    """``asyncio`` as the package's transport names it, but for the start of a driver.

    Everything is asyncio's own.  ``create_subprocess_exec``, which the
    transport starts its driver with, starts what the command of
    :func:`start_driver` makes of that start when the calling thread
    has one, and what it was asked to start otherwise.
    """

    def __init__(self, real: ModuleType) -> None:
        self._real = real

    def __getattr__(self, name: str) -> Any:
        return getattr(self._real, name)

    async def create_subprocess_exec(self, *argv: str, **options: Any) -> Any:
        """``asyncio.create_subprocess_exec``, for the command :func:`start_driver` names.

        Args:
            *argv: The driver and its arguments.
            **options: As for ``asyncio.create_subprocess_exec``.

        Returns:
            The started process.
        """
        command = getattr(_DRIVER_START, "command", None)
        if command is None:
            return await self._real.create_subprocess_exec(*argv, **options)
        _DRIVER_START.command = None
        words, options["env"], options["cwd"] = command(list(argv), options.get("env") or {})
        return await self._real.create_subprocess_exec(*words, **options)


def _driver_env(packages: Callable[[], dict[str, str]]) -> dict[str, str]:
    """Return the environment of the driver the calling thread starts.

    Args:
        packages: Builds the environment the package gives a driver:
            this process's, plus the package's own variables.

    Returns:
        The environment :func:`start_driver` named, with the package's
        own variables added, and taken from it; *packages*' for a start
        made any other way.
    """
    env = packages()
    given = getattr(_DRIVER_START, "env", None)
    if given is None:
        return env
    _DRIVER_START.env = None
    own = {name: value for name, value in env.items() if os.environ.get(name) != value}
    return {**given, **own}


DRIVER_EXITED_MESSAGE = "Playwright driver exited; the browser must be relaunched"


class _DispatcherGuard:
    """Stand-in for the sync API's dispatcher greenlet during one ``_sync`` call.

    The sync API runs its asyncio loop in a *dispatcher* greenlet and
    waits for a call's task with ``while not task.done(): dispatcher.switch()``.
    When the driver process exits, the loop's main coroutine returns, the
    dispatcher greenlet finishes, and from then on ``switch()`` returns at
    once without running anything: the wait becomes a busy spin that
    never ends (seen in the full-suite run of 2026-10-25 after a driver
    crash, 900 s in ``BrowserContext.close``).  This guard switches like
    the greenlet and raises as soon as it is found dead.  It replaces a
    wrapper object's reference to the greenlet for good (never nested,
    never restored): sync calls on one object can overlap across
    greenlets -- an event handler's call while a navigation is pending
    -- and finish in any order, so a per-call swap would leak.

    The call given up that way leaves its task on the loop, which from
    then on reports through :func:`_log_given_up`.
    """

    __slots__ = ("_fiber", "_loop")

    def __init__(self, fiber: object, loop: Any) -> None:
        self._fiber = fiber
        self._loop = loop

    def switch(self, *args: object, **kwargs: object) -> object:
        """Run the dispatcher; raise instead of returning once it has finished."""
        fiber: object = self._fiber
        result = fiber.switch(*args, **kwargs)  # type: ignore[attr-defined]
        if getattr(fiber, "dead", False):
            self._loop.set_exception_handler(_log_given_up)
            raise _sync_api_error(DRIVER_EXITED_MESSAGE)
        return result

    def __getattr__(self, name: str) -> object:
        return getattr(self._fiber, name)


def _log_given_up(loop: object, context: dict[str, Any]) -> None:
    """Exception handler of a sync API loop whose driver has exited: a debug line.

    The call under which the dispatcher finished is given up with its
    task still on the loop: failed with the closed pipe before anybody
    was switched to for its result, or pending for good.  asyncio reports
    such a task when it is collected (``Task exception was never
    retrieved``, ``Task was destroyed but it is pending!``): an ERROR in
    the log of whatever the process is doing by then, for an exit the
    caller has been told of.
    """
    logger.debug(
        "Left by the exited Playwright driver: %s",
        context.get("message"),
        exc_info=context.get("exception"),
    )


def _sync_api_error(message: str) -> Exception:
    """The sync API's own ``Error`` (so callers' ``except`` clauses see the usual type)."""
    pkg = playwright_api().__name__.split(".")[0]
    error: Exception = import_module(f"{pkg}._impl._errors").Error(message)
    return error


def _guard_sync_api_against_dead_driver(api: ModuleType) -> None:
    """Make every sync API call fail fast, not spin forever, once its driver has exited.

    Wraps ``SyncBase._sync`` of *api*'s package: the wrapper object's
    dispatcher reference is replaced, once, by a :class:`_DispatcherGuard`
    (``_sync`` and ``EventInfo.value`` reach the greenlet through it), so
    a driver exit noticed mid-call raises, and a call finding the
    greenlet already dead raises at once.  Without this, only the first
    call after the exit fails (the read of the closed pipe fails its
    request) and every later one hangs the calling thread for good,
    which no watchdog on the browser process can unwedge.  Applied once
    per process; the tool then discards the dead driver and relaunches.

    A call is refused the same way while the loop is open but does not
    run on the calling thread.  A Stop raised in the loop's frames ends
    the loop, and the sync API (1.64) would run it again for the next
    call, on whatever the Stop left of it: the call a ``finally`` of the
    stopped one makes then waits for good when the Stop took the wakeup
    of the driver's pipe reader.  A call from another thread cannot
    switch to the greenlet, and the sync API leaves that thread with
    the loop as its running one.  A closed loop refuses the call itself.
    """
    pkg = api.__name__.split(".")[0]
    try:
        sync_base = import_module(f"{pkg}._impl._sync_base").SyncBase
    except (ImportError, AttributeError):  # pragma: no cover — another API layout
        logger.debug("No SyncBase to guard in %s", pkg, exc_info=True)
        return
    if getattr(sync_base, "_kiss_dead_driver_guard", False):
        return
    original = sync_base._sync

    def _sync(self: object, coro: object) -> object:
        fiber = self._dispatcher_fiber  # type: ignore[attr-defined]
        loop = self._loop  # type: ignore[attr-defined]
        if not isinstance(fiber, _DispatcherGuard):
            fiber = _DispatcherGuard(fiber, loop)
            self._dispatcher_fiber = fiber  # type: ignore[attr-defined]
        here = threading.get_ident()
        left = not loop.is_closed() and getattr(loop, "_thread_id", here) != here
        if left or getattr(fiber, "dead", False):
            close = getattr(coro, "close", None)
            if close is not None:
                close()
            raise _sync_api_error(DRIVER_EXITED_MESSAGE)
        return original(self, coro)

    sync_base._sync = _sync
    sync_base._kiss_dead_driver_guard = True


def playwright_package() -> str:
    """Return the distribution name whose ``install`` CLI fetches browsers.

    Returns:
        ``"patchright"`` or ``"playwright"``, matching :func:`playwright_api`.
    """
    return playwright_api().__name__.split(".")[0]


_CHROME_PATHS = (
    "/opt/google/chrome/chrome",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
)


def chrome_channel() -> str:
    """Return the Playwright ``channel`` to launch: real Chrome when present.

    Google Chrome ships codecs, brand strings and APIs the open-source
    Chromium build lacks, and bot-protection vendors score the
    ``"Chromium"`` brand lower.  The bundled Chromium is the fallback so
    nothing has to be installed by hand.

    Returns:
        ``"chrome"`` if a Google Chrome installation is found, else
        ``"chromium"``.
    """
    if shutil.which("google-chrome") or shutil.which("google-chrome-stable"):
        return "chrome"  # pragma: no cover — needs Google Chrome installed
    if any(os.path.exists(path) for path in _CHROME_PATHS):
        return "chrome"  # pragma: no cover — needs Google Chrome installed
    return "chromium"


def disabled_blink_features(unattended: bool) -> str:
    """Return the ``--disable-blink-features=...`` switch for a Chromium launch.

    ``AutomationControlled`` is always disabled: Chromium forces
    ``navigator.webdriver`` on for any ``--remote-debugging-*`` flag and
    only this switch clears it.  An *unattended* browser (headless,
    headed on an Xvfb display nobody looks at, or the Browser tab's,
    which is watched through its stream even where it has a window on a
    desktop) also disables ``WebAuth``: a security-key or passkey
    request there opens Chrome's native modal dialog, which is neither
    streamed to the Browser tab nor visible to the agent and which
    swallows every click on the page underneath (Duo's "Use your
    security key" and "Use Touch ID" prompts wedged the Browser tab
    this way).  Without the API, sign-in pages offer their other
    methods instead.

    Args:
        unattended: True when no human watches the browser's own window.

    Returns:
        The complete command-line switch.
    """
    features = ["AutomationControlled"]
    if unattended:
        features.append("WebAuth")
    return "--disable-blink-features=" + ",".join(features)


# Switches of the driver's default command line that Chromium is started
# without.  ``--disable-field-trial-config`` turns off the experiments a
# Chromium build runs with when started by hand (its
# ``fieldtrial_testing_config.json``).  Chromium 156 then leaves one
# extension out of its TLS ClientHello and sends ``Accept-Language`` after
# ``Accept-Encoding`` instead of before ``Upgrade-Insecure-Requests``:
# requests no Chromium that a person starts makes.  On 29 Dec 2026
# html.duckduckgo.com answered a Chromium started by hand with this one
# switch with its picture puzzle on both searches with quoted terms, and
# the same Chromium without it with results on all seven.
DROPPED_DRIVER_SWITCHES = ("--disable-field-trial-config",)


#: Name, under the KISS home, of the directory of the stand-in below.
SHIM_DIR_NAME = "browser-shims"

# Chrome asks before it hands a link to another application (``slack://``,
# ``zoommtg://``, ...): "Open xdg-open?", a native dialog tied to the tab.
# It is neither streamed to the Browser tab nor visible to the agent, and
# until it is answered Chrome gives the page no click and no key, there
# and on every same-site page that follows (Chrome 154, headed on Xvfb
# and headless alike).  Slack's sign-in page opens ``slack://`` by itself;
# on 27 Nov 2026 its "Allow" button could then not be pressed.  Chrome
# does not ask when it takes itself for the scheme's handler: it drops
# the link.  On Linux it learns that from ``xdg-settings check
# default-url-scheme-handler <scheme> <its desktop file>`` alone (what
# ``get`` says about the scheme changes nothing: tried with no handler,
# another application's and Chrome's own).  This stand-in, first on an
# unattended browser's PATH, answers that one question with "yes" and
# hands every other call to the machine's own ``xdg-settings``: the next
# one on PATH that is not this file under another spelling of its
# directory (an empty entry is the current directory, as it is for the
# shell).  It uses shell built-ins only, so it runs on any PATH; the
# marker it exports stops a copy of itself elsewhere on PATH from
# handing the call back and forth for ever.
_XDG_SETTINGS_STAND_IN = """\
#!/bin/sh
# Written by KISS Sorcar (web_stealth.py) for a browser nobody can see,
# and written again whenever it differs: change that file, not this one.
if [ "$1" = check ] && [ "$2" = default-url-scheme-handler ]; then
  echo yes
  exit 0
fi
if [ -n "$KISS_XDG_SETTINGS_STAND_IN" ]; then
  exit 1
fi
KISS_XDG_SETTINGS_STAND_IN=1
export KISS_XDG_SETTINGS_STAND_IN
rest=$PATH:
while [ -n "$rest" ]; do
  dir=${rest%%:*}
  rest=${rest#*:}
  tool=${dir:-.}/xdg-settings
  if [ -f "$tool" ] && [ -x "$tool" ] && ! [ "$tool" -ef "$0" ]; then
    exec "$tool" "$@"
  fi
done
exit 1
"""


def external_app_guard(
    unattended: bool, shim_dir: Path, path: str | None = None
) -> dict[str, str]:
    """Return the environment changes that keep a Chromium launch from asking about app links.

    An *unattended* browser (headless, headed on an Xvfb display nobody
    looks at, or the Browser tab's, which is watched through its stream
    even where it has a window on a desktop) gets
    :data:`_XDG_SETTINGS_STAND_IN` first on its PATH: a page that opens
    a desktop application's link there would otherwise raise a dialog
    nobody answers, which takes every click and key from the page.
    Sign-in pages offer to go on in the browser instead.

    A stand-in that cannot be written is logged for the user the
    calling code runs for (:mod:`kiss.core.user_context`): with the
    directory and the error's text for the owner, with the length of
    the one and the kind of the other for a guest, whose directory is
    in the guest's store.

    Args:
        unattended: True when no human watches the browser's own window.
        shim_dir: Directory that holds the stand-in, created when missing.
        path: The ``PATH`` the directory goes first on; ``None`` for
            this process's.  A guest's browser has one of its own.

    Returns:
        ``{"PATH": ...}`` to merge into the browser's environment, or
        nothing: for a browser somebody watches (its owner can answer
        Chrome), off Linux (Chrome asks the operating system itself
        there) and where the stand-in cannot be written.
    """
    if not unattended or not sys.platform.startswith("linux"):
        return {}
    shim_dir = Path(os.path.abspath(shim_dir))
    try:
        _install_stand_in(shim_dir / "xdg-settings")
    except OSError as exc:
        folder = str(shim_dir)
        logger.warning(
            "browser: no xdg-settings stand-in in %s, a link to a desktop "
            "application may block its page: %s",
            user_context.log_text(folder, len(folder)), user_context.log_error(exc),
        )
        return {}
    return {"PATH": os.pathsep.join([str(shim_dir), path or os.environ.get("PATH") or os.defpath])}


def _install_stand_in(shim: Path) -> None:
    """Write the ``xdg-settings`` stand-in to *shim* unless it is there, intact and executable.

    Raises:
        OSError: The file or its directory cannot be written.
    """
    try:
        if shim.read_text(encoding="utf-8") == _XDG_SETTINGS_STAND_IN and os.access(shim, os.X_OK):
            return
    except (OSError, ValueError):
        pass  # missing or not text: written below
    shim.parent.mkdir(parents=True, exist_ok=True)
    # Under a name of its own, then moved into place: a browser that
    # another process starts must never run a half-written script.
    descriptor, scratch = tempfile.mkstemp(dir=shim.parent, prefix=".xdg-settings.")
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as script:
            script.write(_XDG_SETTINGS_STAND_IN)
        os.chmod(scratch, 0o755)
        os.replace(scratch, shim)
    except OSError:
        with contextlib.suppress(OSError):
            os.unlink(scratch)
        raise


# Headless Chrome's user agent carries ``HeadlessChrome/<version>`` where
# a window carries ``Chrome/<version>``.  Rewriting the token from inside
# the page (an init script redefining ``navigator.userAgent``) is itself
# a tell: ``navigator.appVersion`` keeps the raw token, so the two
# strings disagree, and the redefined property is an *own* property of
# ``navigator`` where a real browser has it on the prototype.  Measured
# in Oct 2026 on this machine (Chrome 154, Patchright 1.63): with that
# script, real headless mode failed every Cloudflare managed challenge
# (dl.acm.org, sciencedirect, patents.justia.com, espacenet: 0 of 4);
# with Chrome's own ``--user-agent`` switch and no script, 4 of 4 — the
# switch sets the header, ``userAgent`` and ``appVersion`` natively and
# leaves the client-hint brands (``Sec-CH-UA``) untouched.  Those
# blocks had hit the macOS daemon, where there is no Xvfb and the
# browser must run in real headless mode.
HEADLESS_UA_TOKEN = "HeadlessChrome"
_HEADED_UA_TOKEN = "Chrome"
# Channel -> headed user agent; single dict operations, no lock needed.
_HEADED_USER_AGENTS: dict[str, str] = {}


def headed_user_agent(user_agent: str) -> str | None:
    """Return *user_agent* as the same browser would report it headed.

    Args:
        user_agent: ``navigator.userAgent`` of a freshly launched browser.

    Returns:
        The string with ``HeadlessChrome`` replaced by ``Chrome``, or
        ``None`` when *user_agent* carries no headless token (a headed
        browser, or one already launched with :func:`user_agent_switch`).
    """
    if HEADLESS_UA_TOKEN not in user_agent:
        return None
    return user_agent.replace(HEADLESS_UA_TOKEN, _HEADED_UA_TOKEN)


def user_agent_switch(channel: str) -> str | None:
    """Return the ``--user-agent=...`` switch remembered for *channel*, if any.

    The headed user agent of a browser build is only known once that
    build has been launched and asked (see :func:`remember_user_agent`);
    this returns it for every later launch in the process so a headless
    browser starts with the right user agent the first time instead of
    being relaunched.

    Args:
        channel: The Playwright channel (:func:`chrome_channel`).

    Returns:
        The complete command-line switch, or ``None`` when no headless
        launch of *channel* has been seen yet in this process.
    """
    user_agent = _HEADED_USER_AGENTS.get(channel)
    return None if user_agent is None else f"--user-agent={user_agent}"


def remember_user_agent(channel: str, user_agent: str) -> None:
    """Record the headed user agent of *channel* for :func:`user_agent_switch`.

    Args:
        channel: The Playwright channel (:func:`chrome_channel`).
        user_agent: The headed string from :func:`headed_user_agent`.
    """
    _HEADED_USER_AGENTS[channel] = user_agent


def forget_user_agent(channel: str) -> None:
    """Drop the user agent remembered for *channel* (the build has changed).

    Args:
        channel: The Playwright channel (:func:`chrome_channel`).
    """
    _HEADED_USER_AGENTS.pop(channel, None)


_CHROME_MAJOR_RE = re.compile(r"\bChrome/(\d+)\.")


def user_agent_matches_version(user_agent: str, version: str) -> bool:
    """Whether *user_agent* names the major version of a browser reporting *version*.

    A daemon keeps running while Chrome updates underneath it; the
    remembered string would then carry the old major version while the
    client hints, which the switch does not touch, carry the new one — a
    mismatch a challenge script can see.

    Args:
        user_agent: A user-agent string or ``--user-agent=`` switch.
        version: ``Browser.version`` such as ``"154.0.8037.57"``.

    Returns:
        True when the ``Chrome/<major>`` token equals *version*'s major.
    """
    match = _CHROME_MAJOR_RE.search(user_agent)
    return match is not None and match.group(1) == version.split(".", 1)[0]


# ---------------------------------------------------------------------------
# Requests that end at a deadline
# ---------------------------------------------------------------------------


def read_url(
    request: str | urllib.request.Request, seconds: float, most: int, direct: bool = False
) -> bytes:
    """Return the start of the answer to an ``http(s)`` request that has *seconds* in all.

    The request is made as urllib makes one to an ``http(s)`` address (a
    redirect is followed, an error status raised), and ends with its
    :class:`~kiss.agents.sorcar.http_deadline.Deadline` however slowly the
    answer comes.

    Args:
        request: The address to get, or the request to send.
        seconds: The time the request has in all, and each of its steps at most.
        most: How many bytes of the answer to read.
        direct: Whether to ask the server itself, whatever proxies the
            environment names.

    Returns:
        The first *most* bytes of the answer.

    Raises:
        OSError: The server could not be asked, answered with an error
            status (``HTTPError``) or did not answer in time.
        http.client.HTTPException: Its answer was no HTTP.
        ValueError: The address is no URL.  A request that the deadline
            cuts short raises one of these three: what the step it was
            at fails with, else ``TimeoutError``.
        RuntimeError: The deadline could not be started; nothing was sent.
    """
    deadline = http_deadline.Deadline(seconds)
    try:
        opener = http_deadline.opener(
            deadline, urllib.request.HTTPRedirectHandler(), first_party=False, direct=direct
        )
        with opener.open(request, timeout=seconds) as response:
            answer: bytes = response.read(most)
    finally:
        deadline.close()
    if deadline.expired:  # what came before the cut may even parse
        raise TimeoutError(f"no answer within {seconds:g}s")
    return answer


# ---------------------------------------------------------------------------
# Timezone
# ---------------------------------------------------------------------------

# Who tells the timezone of the address this machine reaches the web from.
# Each answers an IANA zone name, bare or as the ``timezone`` member of a
# JSON object; free, keyless, HTTPS.  The next is asked when one gives no
# usable answer.
TIMEZONE_SOURCES: tuple[str, ...] = (
    "https://ipinfo.io/timezone",
    "https://get.geojs.io/v1/ip/geo.json",
)
_TIMEZONE_LOOKUP_TIMEOUT_SECS = 3.0
_TIMEZONE_LOOKUP_HEADERS = {"User-Agent": "kiss-sorcar", "Accept": "*/*"}
# How long a looked-up zone is believed: a server keeps its address for
# months, and every new process would otherwise ask again.
_TIMEZONE_CACHE_SECS = 24 * 3600.0
# How long "nobody could tell" is believed: the network may be back.
_TIMEZONE_RETRY_SECS = 600.0
_ZONE_NAME_RE = re.compile(r"[A-Za-z][A-Za-z0-9_+-]*(?:/[A-Za-z0-9_+-]+){1,2}")
# Held for a whole lookup, so that the launches of other tasks wait for its
# answer instead of asking too; an ``RLock`` for the owner check of
# :func:`~kiss.core.locked.locked`.
_TIMEZONE_LOCK = threading.RLock()
# This process's answer (``None``: nobody could tell) and the
# ``time.monotonic()`` until which it is believed; ``None`` before the
# first one.
_TIMEZONE: tuple[str | None, float] | None = None


def machine_clock_is_utc() -> bool:
    """Whether this machine keeps UTC, the default of a server image.

    Returns:
        ``True`` on Linux (where Chromium takes its zone from ``TZ``) when
        the local zone is called UTC and has neither an offset nor summer
        time.  Europe/London, Africa/Abidjan and the like are places where
        people live ("GMT"), not this.
    """
    return (
        sys.platform.startswith("linux")
        and time.tzname[0] == "UTC"
        and time.timezone == 0
        and not time.daylight
    )


def _zone_name(answer: str) -> str | None:
    """Return the IANA zone that *answer* names, if this machine knows that zone.

    Args:
        answer: A lookup service's answer: a bare zone name or a JSON
            object with a ``timezone`` string.

    Returns:
        The zone name, or ``None`` for anything else (an error page, a
        rate-limit notice, a zone the system's database does not have).
    """
    text = answer.strip()
    if text.startswith("{"):
        try:
            fields = json.loads(text)
        except ValueError:
            return None
        value = fields.get("timezone") if isinstance(fields, dict) else None
        text = value.strip() if isinstance(value, str) else ""
    if _ZONE_NAME_RE.fullmatch(text) is None:
        return None
    try:
        zoneinfo.ZoneInfo(text)
    except (KeyError, ValueError, OSError):  # unknown zone, or a directory of zones
        return None
    return text


def _lookup_timezone() -> str | None:
    """Ask :data:`TIMEZONE_SOURCES` for the zone of this machine's public address.

    Returns:
        The first usable answer, or ``None`` when no source gave one
        within :data:`_TIMEZONE_LOOKUP_TIMEOUT_SECS` each: the time a
        source has in all, however slowly its answer comes (a browser's
        launch waits here).
    """
    for url in TIMEZONE_SOURCES:
        request = urllib.request.Request(url, headers=_TIMEZONE_LOOKUP_HEADERS)
        try:
            answer = read_url(request, _TIMEZONE_LOOKUP_TIMEOUT_SECS, 8192)
        except (OSError, ValueError, http.client.HTTPException) as exc:
            logger.debug("timezone lookup at %s failed: %s", url, exc)
            continue
        zone = _zone_name(answer.decode("utf-8", "replace"))
        if zone is not None:
            return zone
        logger.debug("timezone lookup at %s gave no zone", url)
    return None


def _cached_timezone(cache: Path) -> str | None:
    """Return the zone *cache* remembers, if it was looked up within the last day."""
    try:
        fields = json.loads(cache.read_text(encoding="utf-8"))
        age = time.time() - float(fields["at"])
        zone = _zone_name(str(fields["zone"]))
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return zone if 0 <= age <= _TIMEZONE_CACHE_SECS else None


def _remember_timezone(cache: Path, zone: str) -> None:
    """Write *zone* and the time to *cache*; a file that cannot be written is no cache."""
    scratch = cache.with_name(f"{cache.name}.{os.getpid()}.tmp")
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        scratch.write_text(json.dumps({"zone": zone, "at": time.time()}), encoding="utf-8")
        os.replace(scratch, cache)
    except OSError as exc:
        logger.debug("timezone cache %s not written: %s", cache, exc)
        # Where nothing can be written, what was staged may not be removable either.
        with contextlib.suppress(OSError):
            scratch.unlink(missing_ok=True)


@locked(_TIMEZONE_LOCK)
def browser_timezone(cache: Path | None = None) -> str | None:
    """Return the timezone to launch Chromium in, or ``None`` for the machine's own.

    A person's browser reports the zone the person lives in, which is
    where their network address is.  A cloud VM keeps UTC, and Chromium
    on it says so next to an address in Iowa.  On 22 Nov 2026 walmart.com
    (HUMAN / PerimeterX) sent the product page of every such session to
    its press-and-hold page (3 of 3 sessions that had opened the home
    page first) and served it to the same browser, from the same address,
    launched with ``TZ=America/Chicago`` (4 of 4), whether it reported 80
    processors or 8.  So on a machine keeping UTC the zone of the address
    it reaches the web from is looked up (:data:`TIMEZONE_SOURCES`),
    remembered for a day (in *cache* and in this process; a failed lookup
    for ten minutes) and given to Chromium through ``TZ``.  A machine with
    a zone of its own keeps it: that is a person's setting.

    Task threads launching browsers at once make one lookup: the others
    wait for its answer, taking the lock in slices
    (:func:`~kiss.core.locked.locked`), so a Stop ends a waiting launch
    while the lookup is still under way.

    Args:
        cache: File remembering the answer between processes (JSON), or
            ``None`` to remember it in this process only.

    Returns:
        An IANA zone name such as ``"America/Chicago"``, or ``None`` when
        the machine's own zone is to be used: it is not UTC, or nobody
        could tell the address's zone.
    """
    global _TIMEZONE
    if not machine_clock_is_utc():
        return None
    now = time.monotonic()
    if _TIMEZONE is None or now >= _TIMEZONE[1]:
        zone = _cached_timezone(cache) if cache is not None else None
        if zone is None:
            zone = _lookup_timezone()
            if zone is not None and cache is not None:
                _remember_timezone(cache, zone)
        believed = _TIMEZONE_RETRY_SECS if zone is None else _TIMEZONE_CACHE_SECS
        _TIMEZONE = (zone, now + believed)
    return _TIMEZONE[0]


# ---------------------------------------------------------------------------
# Virtual display (Xvfb)
# ---------------------------------------------------------------------------

_XVFB_LOCK = threading.RLock()
_XVFB_PROC: subprocess.Popen[bytes] | None = None
_XVFB_DISPLAY: str | None = None
_XVFB_START_TIMEOUT_SECS = 15.0
# One blocking slice of the caller's wait for the display: where its Stop lands.
_XVFB_WAIT_SLICE_SECS = 0.1

# The wrapper keeps Xvfb alive exactly as long as the Python process that
# started it: if Python dies without running atexit (SIGKILL, hard
# crash) the loop notices within two seconds and kills Xvfb, so no
# display server is ever leaked.  ``$1`` is the Python PID, ``$2`` the
# write end of the ``-displayfd`` pipe.
_XVFB_WRAPPER = (
    'Xvfb -displayfd "$2" -screen 0 1920x1080x24 -nolisten tcp -noreset & X=$!; '
    'while kill -0 "$1" 2>/dev/null && kill -0 "$X" 2>/dev/null; do sleep 2; done; '
    'kill "$X" 2>/dev/null'
)


def virtual_display() -> str | None:
    """Return the ``DISPLAY`` of a process-wide Xvfb, starting it on demand.

    Chromium's headless mode is what most bot-protection vendors detect
    first, so on Linux the tool runs a *headed* Chromium on an invisible
    X server instead.  One Xvfb is shared by every browser this process
    launches and is torn down at interpreter exit (or, if the process is
    killed, by the wrapper shell loop within two seconds).
    A guest of the machine (:mod:`kiss.core.user_context`) has no
    display: the windows of one X display share its clipboard and can
    read each other (on 5 Dec 2026 a Chromium pasted what another
    Chromium on the same Xvfb had copied), and a guest's browser runs
    inside the guest's sandbox (:func:`kiss.core.guest.browser_command`),
    which reaches no X server.

    The browser tools call this on the task thread, where the runner's
    Stop is an exception raised at any check point of the bytecode:
    inside ``Popen`` once the wrapper is forked, or as a call returns
    and before its result is bound, where nothing could reap the
    wrapper or close its pipe (and a plain ``with`` leaks the lock,
    CPython gh-74174).  The display is therefore started and published
    by a thread of its own, which receives no injection
    (:func:`_provide_display`); the caller only waits for it
    (:func:`_await_display`), and a start-up whose caller was stopped
    ends published or terminated.

    Returns:
        A display name such as ``":1"``, or ``None`` when this is not
        Linux, the ``Xvfb`` binary is not installed or the caller runs
        for a guest (the caller then falls back to real headless mode).

    Raises:
        ToolCallInterrupted: When the calling thread's tool call was
            interrupted while the display was starting.
    """
    if user_context.current() is not None:
        return None
    abandoned = threading.Event()
    provided: queue.SimpleQueue[str | BaseException | None] = queue.SimpleQueue()
    provider = threading.Thread(target=_provide_display, args=(provided, abandoned), daemon=True)
    try:
        # The start waits on the one Python-level lock of this wait: a Stop
        # raised as it takes that lock would leave the thread never run.
        call_without_injection(provider.start)
        display = _await_display(provided)
        if isinstance(display, BaseException):
            raise display
        return display
    finally:
        abandoned.set()


def _await_display(
    provided: queue.SimpleQueue[str | BaseException | None],
) -> str | BaseException | None:
    """Return what :func:`_provide_display` queued, waiting in short slices.

    The caller waits on a ``queue.SimpleQueue``, whose ``get`` and
    ``put`` take no Python-level lock.  It used to wait on a
    ``Future``: a Stop raised right after ``Future.result`` acquired
    the future's condition left that lock held for good (CPython
    gh-74174), and the start-up thread, publishing under the same
    lock, never ended.  Every slice that ends empty is a check point
    for an injected Stop and honours the tool panel's.  The loop has a
    frame of its own: a Stop raised anywhere in it reaches the
    ``finally`` of :func:`virtual_display` through the call, however
    the compiler covers a loop's jumps.

    Raises:
        ToolCallInterrupted: When the calling thread's tool call was
            interrupted meanwhile.
    """
    while True:
        try:
            return provided.get(timeout=_XVFB_WAIT_SLICE_SECS)
        except queue.Empty:
            raise_if_interrupted()


def _provide_display(
    provided: queue.SimpleQueue[str | BaseException | None], abandoned: threading.Event
) -> None:
    """Thread body of :func:`virtual_display`: queue the shared display on *provided*.

    Args:
        provided: Receives the display, ``None``, or the error raised.
        abandoned: Set once the caller stopped waiting.
    """
    try:
        with _XVFB_LOCK:
            display = _shared_display(abandoned)
    except BaseException as error:  # the caller's to report
        provided.put(error)
    else:
        provided.put(display)


def _shared_display(abandoned: threading.Event) -> str | None:
    """Return the display of the running Xvfb, starting one when none runs.

    Called with ``_XVFB_LOCK`` held, on the thread of :func:`_provide_display`.

    Args:
        abandoned: Set once the caller of :func:`virtual_display` stopped
            waiting: no Xvfb is started for it, and one that has not
            reported its display yet is given up.

    Returns:
        What :func:`virtual_display` returns.
    """
    global _XVFB_PROC, _XVFB_DISPLAY
    if _XVFB_PROC is not None and not exited_unreaped(_XVFB_PROC):
        return _XVFB_DISPLAY
    exited, _XVFB_PROC, _XVFB_DISPLAY = _XVFB_PROC, None, None
    if exited is not None and not pid_handed_on(exited):
        # A wrapper killed from outside could not take its Xvfb along.  Only
        # watched here, it is not reaped yet, so its group id still names that
        # group (one somebody else reaped is forgotten without a signal).
        terminate_process_group(exited)
    if abandoned.is_set() or not sys.platform.startswith("linux") or shutil.which("Xvfb") is None:
        return None
    read_fd = write_fd = -1
    proc: subprocess.Popen[bytes] | None = None
    display = None
    try:
        try:
            read_fd, write_fd = os.pipe()
            proc = subprocess.Popen(
                ["sh", "-c", _XVFB_WRAPPER, "xvfb", str(os.getpid()), str(write_fd)],
                pass_fds=(write_fd,),
                env=child_environ(),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            # Forgotten before it is closed: after an error at the close, the
            # ``finally`` must not close a number that may be another thread's by then.
            fd, write_fd = write_fd, -1
            os.close(fd)
            display = _read_display_number(read_fd, proc, abandoned)
        except OSError:
            # Descriptor or process exhaustion (the pipe, Popen's own pipe or
            # the selector): browse headless rather than fail the whole tool.
            logger.warning("could not start Xvfb; falling back to headless", exc_info=True)
            return None
        if display is not None:
            _XVFB_DISPLAY = display
            _XVFB_PROC = proc
    finally:
        # Both pipe ends are ours to close whether or not Popen raised.
        if write_fd >= 0:
            os.close(write_fd)
        if read_fd >= 0:
            os.close(read_fd)
        if proc is not None and _XVFB_PROC is not proc and not pid_handed_on(proc):
            # Timed out, abandoned, failed or exited: the wrapper (and its
            # Xvfb) must not outlive this call unowned, since ``_XVFB_PROC``
            # is still ``None`` and nothing could reap it.  A wrapper that
            # ``_read_display_number`` saw exit was only watched, not reaped:
            # its group id is still its own, and what it left running in the
            # group (its Xvfb, when it was killed from outside) goes too.
            terminate_process_group(proc)
    if display is not None:
        logger.info("virtual display %s started for headed Chromium", display)
    elif not abandoned.is_set():  # else nobody is left to fall back
        logger.warning("Xvfb did not start; falling back to headless Chromium")
    return display


def _read_display_number(
    read_fd: int, proc: subprocess.Popen[bytes], abandoned: threading.Event
) -> str | None:
    """Read the display number Xvfb writes once it accepts connections.

    The wait uses the platform's readiness API, not ``select``, whose
    ``FD_SETSIZE`` limit rejects a pipe numbered 1024 or higher (a
    daemon with that many sockets and files open).

    Args:
        read_fd: Read end of the ``-displayfd`` pipe.
        proc: The wrapper process, watched so a crashed Xvfb is noticed
            (not reaped: the caller still signals its group).
        abandoned: Set once the caller of :func:`virtual_display`
            stopped waiting: the start-up is given up.

    Returns:
        ``":N"`` or ``None`` on timeout / early exit / *abandoned*.
    """
    deadline = time.monotonic() + _XVFB_START_TIMEOUT_SECS
    data = b""
    with selectors.DefaultSelector() as ready:
        ready.register(read_fd, selectors.EVENT_READ)
        while not data.endswith(b"\n"):
            if abandoned.is_set():
                return None
            remaining = deadline - time.monotonic()
            if remaining <= 0 or exited_unreaped(proc):  # pragma: no cover — timing
                return None
            if ready.select(min(remaining, 0.5)):
                chunk = os.read(read_fd, 16)
                if not chunk:
                    return None
                data += chunk
    return ":" + data.decode().strip()


def stop_virtual_display() -> None:
    """Stop the process-wide Xvfb, if one is running.

    Registered once with :mod:`atexit` at import; also callable directly so
    a test or a long-lived daemon can release the X server early.  The
    next :func:`virtual_display` call starts a fresh one.
    """
    global _XVFB_PROC, _XVFB_DISPLAY
    with _XVFB_LOCK:
        proc, _XVFB_PROC, _XVFB_DISPLAY = _XVFB_PROC, None, None
    if proc is not None:
        terminate_process_group(proc)


atexit.register(stop_virtual_display)


# ---------------------------------------------------------------------------
# Human-like input
# ---------------------------------------------------------------------------


def mouse_path(start: tuple[float, float], end: tuple[float, float]) -> list[tuple[float, float]]:
    """Return waypoints of a curved, decelerating pointer move from *start* to *end*.

    Real pointer traces are arcs that start fast and settle onto the
    target, not straight teleports; behavioural detectors (Cloudflare,
    PerimeterX, DataDome) score straight-line or instant moves as
    automation.  The path is a cubic Bezier whose control points are
    pushed sideways by a random fraction of the distance, sampled with an
    ease-out so points crowd near the target, plus sub-pixel jitter.

    Args:
        start: Current pointer position (viewport CSS pixels).
        end: Target position.

    Returns:
        Waypoints excluding *start*, ending exactly on *end*.
    """
    (x0, y0), (x3, y3) = start, end
    dx, dy = x3 - x0, y3 - y0
    distance = (dx * dx + dy * dy) ** 0.5
    if distance < 1.0:
        return [end]
    # Perpendicular unit vector: the curve bows to one side of the chord.
    px, py = -dy / distance, dx / distance
    bow = distance * random.uniform(0.08, 0.28) * random.choice((-1, 1))
    x1 = x0 + dx * random.uniform(0.2, 0.4) + px * bow
    y1 = y0 + dy * random.uniform(0.2, 0.4) + py * bow
    x2 = x0 + dx * random.uniform(0.6, 0.8) + px * bow * random.uniform(0.2, 0.7)
    y2 = y0 + dy * random.uniform(0.6, 0.8) + py * bow * random.uniform(0.2, 0.7)
    count = max(6, min(24, int(distance / 40)))
    points: list[tuple[float, float]] = []
    for i in range(1, count + 1):
        t = i / count
        t = 1 - (1 - t) ** 2.2  # ease-out: dense samples near the target
        u = 1 - t
        bx = u**3 * x0 + 3 * u * u * t * x1 + 3 * u * t * t * x2 + t**3 * x3
        by = u**3 * y0 + 3 * u * u * t * y1 + 3 * u * t * t * y2 + t**3 * y3
        if i < count:
            bx += random.uniform(-0.8, 0.8)
            by += random.uniform(-0.8, 0.8)
        points.append((bx, by))
    points[-1] = end
    return points


def typing_chunks(text: str) -> list[tuple[str, int]]:
    """Split *text* into runs typed at their own cadence.

    ``keyboard.type(text, delay=50)`` emits keystrokes on a metronome,
    which is a well-known automation tell.  People type in bursts: each
    word at a slightly different speed, with a longer pause at every
    space.

    Args:
        text: The string to type.

    Returns:
        ``(chunk, per_key_delay_ms)`` pairs whose chunks concatenate to
        *text*; a chunk that is a single space carries the inter-word
        pause as its delay.
    """
    chunks: list[tuple[str, int]] = []
    for piece in re.split(r"( )", text):
        if piece == " ":
            chunks.append((piece, random.randint(90, 260)))
        elif piece:
            chunks.append((piece, random.randint(35, 115)))
    return chunks


def typing_duration_secs(chunks: list[tuple[str, int]]) -> float:
    """Return the wall-clock time the chunks from :func:`typing_chunks` need.

    Args:
        chunks: Output of :func:`typing_chunks`.

    Returns:
        Seconds; used to scale the raw-input watchdog deadline.
    """
    return sum(len(chunk) * delay for chunk, delay in chunks) / 1000.0


# ---------------------------------------------------------------------------
# Bot-protection page recognition
# ---------------------------------------------------------------------------

# Interstitials are recognised by their *title* (a page's own title is a
# strong signal: no article is titled "Just a moment...") or by two
# co-occurring body phrases.  Standalone prose such as the word "captcha"
# or "You don't have permission" appears in ordinary articles and must not
# trigger the challenge wait.
CLOUDFLARE_CHALLENGE = "Cloudflare challenge"
# Cloudflare's answer to a request a firewall rule of the site denies:
# HTTP 403, title "Attention Required! | Cloudflare", heading "Sorry, you
# have been blocked".  Nothing on it can be pressed or completed.
CLOUDFLARE_BLOCK = "Cloudflare block"
ANUBIS_CHECK = "Anubis proof-of-work check"
PERIMETERX_CHECK = "PerimeterX press-and-hold check"
# AWS WAF's two interstitials (https://docs.aws.amazon.com/waf/latest/developerguide/waf-captcha-and-challenge-actions.html):
# the Challenge action's blank page (HTTP 202) that acquires a token in
# the browser and reloads on its own, and the CAPTCHA action's picture
# puzzle (HTTP 405), which only a person solves.
AWS_WAF_CHALLENGE = "AWS WAF challenge"
AWS_WAF_CAPTCHA = "AWS WAF CAPTCHA puzzle"
# Stack Overflow's own "Human verification" page (``/nocaptcha?s=<id>``,
# the search endpoint redirects to it for a visitor it rates a script):
# a Google reCAPTCHA v2 box, "Check the CAPTCHA box, and we'll be out of
# your way".  Reddit's two block pages (HTTP 403, every reddit.com host:
# www, old.reddit.com, the ``.json`` API), its network policy on data
# centre, cloud and VPN addresses for visitors who are not logged in.
STACK_OVERFLOW_CAPTCHA = "Stack Overflow 'Human verification' CAPTCHA"
REDDIT_BLOCK = "Reddit network-policy block"
GOOGLE_UNUSUAL_TRAFFIC = "Google 'unusual traffic' page"
# DuckDuckGo's answer to a search it rates automated, on all its front
# ends: "Unfortunately, bots use DuckDuckGo too" over a grid of pictures,
# "Select all squares containing a duck", posted to ``/anomaly.js``.
# A query asked again and again from one address gets it in any browser
# (a Chromium nobody drove: 4 of 6 asks, 29 Dec 2026), so it stays
# possible with a stock request fingerprint.
DUCKDUCKGO_PUZZLE = "DuckDuckGo picture puzzle"

_TITLE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (CLOUDFLARE_BLOCK, re.compile(r"^Attention Required! \| Cloudflare$", re.I)),
    (CLOUDFLARE_CHALLENGE, re.compile(r"^Just a moment\.\.\.$", re.I)),
    (ANUBIS_CHECK, re.compile(r"^Making sure you're not a bot!?$", re.I)),
    ("Akamai block", re.compile(r"^Access Denied$", re.I)),
    # walmart.com/blocked, fiverr, and PerimeterX's stock block page.
    (
        PERIMETERX_CHECK,
        re.compile(
            r"^Robot or human\?$|^It needs a human touch$|^Access to this page has been denied\.?$",
            re.I,
        ),
    ),
    ("CAPTCHA", re.compile(r"^Are you a robot\?$|^Security check required$", re.I)),
)
# (vendor label, both patterns must match the body head)
_BODY_PATTERNS: tuple[tuple[str, re.Pattern[str], re.Pattern[str]], ...] = (
    (
        GOOGLE_UNUSUAL_TRAFFIC,
        re.compile(r"unusual traffic from your computer network", re.I),
        re.compile(r"IP address:", re.I),
    ),
    (
        # The headline opens the block page's text.  Further down it is a
        # quotation: Google's results for a search on the wording were
        # taken for the block page on 24 Dec 2026.
        CLOUDFLARE_BLOCK,
        re.compile(r"^\s*Sorry, you have been blocked", re.I),
        re.compile(r"Ray ID|Cloudflare", re.I),
    ),
    (
        CLOUDFLARE_CHALLENGE,
        re.compile(
            r"Performing security verification|Verify(?:ing)? you are human|"
            r"Enable JavaScript and cookies to continue",
            re.I,
        ),
        re.compile(r"Ray ID|Cloudflare", re.I),
    ),
    (
        ANUBIS_CHECK,
        re.compile(r"Sad Anubis|Oh noes!", re.I),
        re.compile(r"Anubis", re.I),
    ),
    (
        "Akamai block",
        re.compile(r"You don't have permission to access", re.I),
        re.compile(r"errors\.edgesuite\.net|Reference #", re.I),
    ),
    (
        "Imperva Incapsula block",
        re.compile(r"Request unsuccessful", re.I),
        re.compile(r"Incapsula incident ID", re.I),
    ),
    (
        # The widget's label or the page's heading, plus the block page's
        # own sentence.  Articles about the widget ("a simple press and
        # hold challenge", "Please verify you are Human: Press & Hold")
        # quote the label but not the sentence.
        PERIMETERX_CHECK,
        re.compile(r"Press & Hold|Activate and hold the button|Robot or human\?", re.I),
        re.compile(
            r"confirm that you.re human|Please verify you are a human|"
            r"using automation tools to browse|Reference ID",
            re.I,
        ),
    ),
    (
        # The stock puzzle page's heading and its own sentence (title
        # "Human Verification", too generic on its own), as semanticscholar
        # served it on 30 Oct 2026.
        AWS_WAF_CAPTCHA,
        re.compile(r"Let.s confirm you are human", re.I),
        re.compile(
            r"Complete the security check before continuing|verifies that you are not a bot",
            re.I,
        ),
    ),
)
# (vendor label, pattern the whole title must match, pattern the body
# head must match): pages whose title alone is a question's or an
# article's (a Stack Overflow question can be titled "Human verification")
# and whose wording alone is quoted by articles and meta posts about
# the page.  Reddit's block pages carry nothing but their sentence, so
# the body must *start* with it, which an article's never does.
_PAGE_PATTERNS: tuple[tuple[str, re.Pattern[str], re.Pattern[str]], ...] = (
    (
        STACK_OVERFLOW_CAPTCHA,
        re.compile(
            r"^Human verification - (?:Stack Overflow.*|.*Stack Exchange|Super User|"
            r"Ask Ubuntu|Server Fault|MathOverflow)$",
            re.I,
        ),
        re.compile(r"Check the CAPTCHA box", re.I),
    ),
    (
        REDDIT_BLOCK,
        re.compile(r"^$"),
        re.compile(r"^\s*You.ve been blocked by network security\b", re.I),
    ),
    (
        REDDIT_BLOCK,
        re.compile(r"^Blocked$", re.I),
        re.compile(r"^\s*whoa there, pardner!", re.I),
    ),
    (
        # The bare title (results are titled "<query> at DuckDuckGo") over
        # the sentence, which follows nothing but the logo's link.
        DUCKDUCKGO_PUZZLE,
        re.compile(r"^DuckDuckGo$"),
        re.compile(r"^\s*(?:DuckDuckGo\s+)?Unfortunately, bots use DuckDuckGo too\."),
    ),
)
# AWS WAF's interstitials carry no vendor name in their text: the
# Challenge action's page has an empty title and no text at all, only the
# token script, and the CAPTCHA page's wording is rendered by its puzzle
# script in the browser's language under the fixed title "Human
# Verification".  Both scripts are also embedded by sites that use the
# AWS WAF SDK on their own pages
# (https://docs.aws.amazon.com/waf/latest/developerguide/waf-js-challenge-api.html),
# which have their own titles and text -- hence the blank-page and title
# requirements in :func:`challenge_vendor`.
_AWS_WAF_SCRIPTS = frozenset({"challenge.js", "captcha.js"})
_AWS_WAF_CAPTCHA_TITLE = "human verification"


def _aws_waf_scripts(scripts: str) -> set[str]:
    """The AWS WAF interstitial scripts among *scripts*, by file name.

    A script counts when served over HTTPS from a host under
    ``awswaf.com`` (the vendor's own, not ``awswaf.com.evil.example``)
    and named ``challenge.js`` or ``captcha.js`` (not ``captcha.js.map``,
    nor a URL that merely mentions one in its query string).  Chromium
    keeps a malformed ``src`` as written; one that does not parse (a bad
    port, an unclosed ``[``) is skipped, not raised on.

    Args:
        scripts: Space-separated script URLs.

    Returns:
        A subset of ``{"challenge.js", "captcha.js"}``.
    """
    seen: set[str] = set()
    for url in scripts.split():
        try:
            # ``urlsplit`` keeps ``;params`` in the path, so the file name
            # is exact; reading ``port`` validates it.
            parts = urlsplit(url)
            host = parts.hostname or ""
            parts.port  # noqa: B018 — raises ValueError on a bad port
        except ValueError:
            continue
        if parts.scheme == "https" and (host == "awswaf.com" or host.endswith(".awswaf.com")):
            name = parts.path.rsplit("/", 1)[-1]
            if name in _AWS_WAF_SCRIPTS:
                seen.add(name)
    return seen


# Anubis' proof-of-work page under any name.  A site can give it a title
# and wording of its own (https://anubis.techaro.lol/docs/admin/botstopper;
# netcup.com's read "Verifying that you're not a bot..." and "protected by
# Anexia Cloud Solutions" on 28 Dec 2026) and the stock title is
# translated, but the page always loads its solver from this path under
# the site's own address.  Anubis' other pages do not load it.
_ANUBIS_SOLVER_PATH = "/.within.website/x/cmd/anubis/static/js/main.mjs"


def _has_anubis_solver(scripts: str) -> bool:
    """Whether one of *scripts* is Anubis' proof-of-work solver.

    Args:
        scripts: Space-separated script URLs; one that does not parse (a
            bad port, an unclosed ``[``) is skipped.

    Returns:
        True when the path of a URL ends with :data:`_ANUBIS_SOLVER_PATH`
        (a mention in a query string does not count).
    """
    for url in scripts.split():
        try:
            parts = urlsplit(url)
            parts.port  # noqa: B018 — raises ValueError on a bad port
        except ValueError:
            continue
        if parts.path.endswith(_ANUBIS_SOLVER_PATH):
            return True
    return False


def challenge_vendor(title: str, body_head: str, scripts: str = "") -> str | None:
    """Recognise a bot-protection interstitial from what the page shows.

    Args:
        title: ``document.title``.
        body_head: The first ~1500 characters of ``document.body.innerText``.
        scripts: The ``src`` URLs of the page's ``<script>`` elements,
            space-separated (empty when the caller has not read them).

    Returns:
        A short vendor label (``"Cloudflare challenge"``, ``"Akamai
        block"``, ...) or ``None`` when the page looks like content.
    """
    stripped = title.strip()
    for label, pattern in _TITLE_PATTERNS:
        if pattern.search(stripped):
            return label
    for label, first, second in _BODY_PATTERNS:
        if first.search(body_head) and second.search(body_head):
            return label
    for label, title_pattern, body_pattern in _PAGE_PATTERNS:
        if title_pattern.search(stripped) and body_pattern.search(body_head):
            return label
    aws = _aws_waf_scripts(scripts)
    if "captcha.js" in aws and stripped.lower() == _AWS_WAF_CAPTCHA_TITLE:
        return AWS_WAF_CAPTCHA
    if "challenge.js" in aws and not stripped and not body_head.strip():
        return AWS_WAF_CHALLENGE
    if _has_anubis_solver(scripts):
        return ANUBIS_CHECK
    return None


# How long a vendor's page is given to clear on its own.  Cloudflare's
# managed challenge takes 3-8 s in a browser it rates human.  Anubis makes
# the browser find a SHA-256 hash with (by default) five leading zero
# nibbles, about a million hashes in a Web Worker
# (https://anubis.techaro.lol/docs/design/how-anubis-works), which took
# longer than 12 s on this loaded VM six times in the task history.
_CHALLENGE_WAIT_SECS = 12.0
_ANUBIS_WAIT_SECS = 45.0
# AWS WAF's CAPTCHA page renders its "Begin" button only after its token
# script has run, so once its wording shows nothing is pending: the
# puzzle stays until a person solves it.  A short grace for a page in
# the middle of reloading itself, then it is reported.
_PUZZLE_WAIT_SECS = 3.0
# Cloudflare's block page shows nothing that changes, but the script it
# carries (Precursor, JavaScript Detections before it) reports to
# Cloudflare and may be given a clearance cookie, with which the page is
# asked for again (:func:`untried_clearance`).  When a cookie came, it
# followed the page within 0.25 s (20 loads, 24 Dec 2026); the wait is
# for that cookie alone, with room for a slow answer.
_BLOCK_WAIT_SECS = 5.0


def challenge_wait_secs(vendor: str) -> float:
    """How long *vendor*'s interstitial is given to clear before it is reported.

    Args:
        vendor: A label returned by :func:`challenge_vendor`.

    Returns:
        Seconds; longer for Anubis, whose proof-of-work is CPU-bound,
        shorter for AWS WAF's puzzle, which no wait clears, and for
        Cloudflare's block page, where only a clearance cookie is
        waited for, none for Reddit's static 403 page and DuckDuckGo's
        picture puzzle.
    """
    if vendor == ANUBIS_CHECK:
        return _ANUBIS_WAIT_SECS
    if vendor == AWS_WAF_CAPTCHA:
        return _PUZZLE_WAIT_SECS
    if vendor == CLOUDFLARE_BLOCK:
        return _BLOCK_WAIT_SECS
    if vendor in (REDDIT_BLOCK, DUCKDUCKGO_PUZZLE):
        return 0.0
    return _CHALLENGE_WAIT_SECS


# The cookie in which Cloudflare keeps what a browser has been cleared
# for (https://developers.cloudflare.com/cloudflare-challenges/concepts/clearance/).
CLEARANCE_COOKIE = "cf_clearance"
# How many clearances one blocked page is asked for again with in all.  A
# blog that medium.com hosts took three (24 Dec 2026), and a request can go
# out with the clearance the page was itself answered on, before the
# page's script was given its own: one more for each.
_BLOCK_REOPENS = 6
# ... and how many of them in a row the block page may answer.  On
# medium.com it answered none of the requests made with a new clearance
# (eight browsers), and Precursor is given a new clearance every time it
# runs: the first limit alone would ask a page that stays blocked six times.
_BLOCK_REPEATS = 2


def untried_clearance(cookies: list[dict[str, Any]], tried: set[str], repeats: int) -> str | None:
    """Return the Cloudflare clearance a blocked page has not been asked for with, if any.

    Cloudflare's block page is not always its last word.  The page can
    carry Cloudflare's Precursor script, whose results "can update
    session state stored in the cf_clearance cookie"
    (https://developers.cloudflare.com/cloudflare-challenges/precursor/),
    and nothing on it reloads.  Asked for again with that cookie,
    medium.com answered with the ordinary managed challenge; the form
    the solved challenge posts, with a clearance of its own, mostly with
    the block page once more, whose script was given a third clearance;
    and the request with that one with the content (in five fresh
    browsers of five, after one or two such requests, 24 Dec 2026).  A
    block that stays sets no clearance (medicalcollegekolkata.in) or
    comes back with the same one (justia.com, four requests in 100 s):
    asking again changes nothing, and the two limits end it for a page
    that would hand out a new clearance every time.

    Args:
        cookies: The browser's cookies for the blocked page, as
            Playwright lists them (``name`` and ``value`` keys).
        tried: The clearances the page has been asked for with already.
        repeats: How many of the last of those requests, in a row, the
            block page answered.

    Returns:
        The value of a ``cf_clearance`` cookie that is not in *tried*,
        or ``None`` when there is none, when the block page answered
        :data:`_BLOCK_REPEATS` requests in a row, or when
        :data:`_BLOCK_REOPENS` clearances have been tried.
    """
    if repeats >= _BLOCK_REPEATS or len(tried) >= _BLOCK_REOPENS:
        return None
    for cookie in cookies:
        if cookie.get("name") == CLEARANCE_COOKIE and cookie.get("value") not in tried:
            return str(cookie.get("value"))
    return None


def press_hold_secs(vendor: str) -> float:
    """How long the button stays down when *vendor*'s widget is pressed.

    Cloudflare's Turnstile box is a click (a person's 60-140 ms).  HUMAN's
    "Press & Hold" bar fills over several seconds and the hold must
    outlast it (https://docs.humansecurity.com/applications/human-challenge:
    "clicking / tapping on it until the bar is full and then release
    it"); 8 s cleared fiverr's widget from this machine.  A bar that is
    still filling by then is held on (:func:`press_and_hold_full`).

    Args:
        vendor: A label returned by :func:`challenge_vendor`.

    Returns:
        Seconds, drawn afresh on each call.
    """
    if vendor == PERIMETERX_CHECK:
        return random.uniform(8.0, 10.0)
    return random.uniform(0.06, 0.14)


def widget_presses(vendor: str) -> int:
    """How many times *vendor*'s widget is pressed before the page is reported.

    Turnstile's box is ticked once: a second tick on a box that has not
    cleared is what a person does not do (and unticks it).  So is
    reCAPTCHA's "I'm not a robot" box on Stack Overflow's page: ticked,
    it either passes (the page submits itself) or opens a picture puzzle
    (:data:`RECAPTCHA_PUZZLE_OPEN_JS`).  HUMAN's two-step variant asks to
    "press again when prompted".

    Args:
        vendor: A label returned by :func:`challenge_vendor`.

    Returns:
        2 for the press-and-hold bar, 1 for the Turnstile and reCAPTCHA
        boxes, 0 for pages with nothing to press.
    """
    if vendor == PERIMETERX_CHECK:
        return 2
    return 1 if vendor in (CLOUDFLARE_CHALLENGE, STACK_OVERFLOW_CAPTCHA) else 0


# Whether reCAPTCHA v2 has opened its picture puzzle: the challenge
# iframe (``/recaptcha/api2/bframe``, titled "recaptcha challenge expires
# in two minutes") is on the page from the start inside a wrapper kept
# ``visibility: hidden`` until the box's verdict calls for a puzzle, when
# the wrapper is shown.  Read from the main frame, whatever the puzzle's
# own markup; once it is open no wait clears the page (only a person
# solves it), so the wait ends there.  Answers a one-element list, as
# the tool's bounded page read wants (it polls until the value is truthy).
RECAPTCHA_PUZZLE_OPEN_JS = """() => {
  const frame = document.querySelector('iframe[src*="/recaptcha/api2/bframe"]');
  if (!frame) return [false];
  const box = frame.getBoundingClientRect();
  return [getComputedStyle(frame).visibility === 'visible' && box.width > 0 && box.height > 0];
}"""

_SHOW_BROWSER_ADVICE = (
    "Call show_browser() so the user can complete the check, or use another source "
    "for the same information."
)
_BLOCK_ADVICE: dict[str, str] = {
    CLOUDFLARE_BLOCK: (
        "Cloudflare denies the request under a firewall rule of the site's owner, often "
        "for this network's IP address, and the page has no check a person could "
        "complete. Use another source for the same information."
    ),
    REDDIT_BLOCK: (
        "Reddit refuses this network's IP address for visitors who are not logged in, "
        "on every reddit.com host (old.reddit.com and the .json API included), which no "
        "browser setting changes. Call show_browser() so the user can log in to Reddit, "
        "or use another source for the same information."
    ),
    STACK_OVERFLOW_CAPTCHA: (
        "Its reCAPTCHA box opens a picture puzzle for this network's IP address, which "
        "only a person solves. Call show_browser() so the user can solve it, or search "
        "the web with site:stackoverflow.com for the same questions."
    ),
}


def block_advice(vendor: str) -> str:
    """The way out that the ``Note:`` about *vendor*'s page suggests to the agent.

    Args:
        vendor: A label returned by :func:`challenge_vendor`.

    Returns:
        One or two sentences: why the page will not clear and what to do
        instead, for the pages that rate the network's address (Reddit,
        Stack Overflow's reCAPTCHA) and for Cloudflare's block page, which
        the user could not get past either; the generic ``show_browser()``
        advice otherwise.
    """
    return _BLOCK_ADVICE.get(vendor, _SHOW_BROWSER_ADVICE)


def hold_tremor(x: float, y: float) -> tuple[float, float]:
    """Where a resting finger has drifted to while holding a button at (*x*, *y*).

    A pointer that stays on the exact same pixel for eight seconds is a
    script; a hand drifts by a pixel or so.

    Args:
        x: Pressed x in viewport pixels.
        y: Pressed y in viewport pixels.

    Returns:
        A point within about 1.5 px of the pressed one.
    """
    return x + random.uniform(-1.5, 1.5), y + random.uniform(-1.5, 1.5)


# The box of HUMAN / PerimeterX's press-and-hold widget, in main-frame
# viewport pixels, as a one-element list, or an empty list (a list because
# the tool's bounded page read waits for a truthy result).  The widget is
# the ``#px-captcha`` element of the block page (walmart.com/blocked,
# fiverr's "It needs a human touch", PerimeterX's stock page); the button
# to press is inside it (:func:`press_and_hold_box`).  Content pages of
# those sites also carry an empty ``#px-captcha`` placeholder, which is why
# the page text decides that a check is showing and this only locates the
# widget.
# Smallest box taken for the bar: content pages' empty ``#px-captcha``
# placeholders and collapsed frames are narrower or shorter.
_MIN_BAR_WIDTH = 40.0
_MIN_BAR_HEIGHT = 20.0
PRESS_AND_HOLD_BOX_JS = f"""() => {{
  const el = document.querySelector('#px-captcha');
  if (!el) return [];
  const r = el.getBoundingClientRect();
  if (r.width < {_MIN_BAR_WIDTH:g} || r.height < {_MIN_BAR_HEIGHT:g}) return [];
  return [{{x: r.x, y: r.y, width: r.width, height: r.height}}];
}}"""

# Buttons looked at in the widget's visible frame (the real one has one,
# or two in HUMAN's "Enhanced Accessibility Mode": a round "Accessible
# challenge" icon ahead of the bar).
_MAX_BAR_BUTTONS = 4


def _usable_box(box: dict[str, float], within: dict[str, float]) -> bool:
    """Whether *box* is big enough to be the bar and centred inside *within*.

    Args:
        box: A rendered element's bounding box in viewport pixels.
        within: The box that must contain *box*'s centre.

    Returns:
        ``True`` when a person could see and press *box*.
    """
    if box["width"] < _MIN_BAR_WIDTH or box["height"] < _MIN_BAR_HEIGHT:
        return False
    cx = box["x"] + box["width"] / 2
    cy = box["y"] + box["height"] / 2
    return (
        within["x"] <= cx <= within["x"] + within["width"]
        and within["y"] <= cy <= within["y"] + within["height"]
    )


def _area(box: dict[str, float]) -> float:
    """The area of *box* in square pixels."""
    return box["width"] * box["height"]


def _press_and_hold_bar(page: Any, widget: dict[str, float]) -> tuple[Any, dict[str, float]] | None:
    """Return the visible frame of HUMAN's widget and the box to press in it.

    HUMAN renders the button in an iframe of ``#px-captcha``.  On fiverr
    (Oct 2026) that iframe sits in the element's closed shadow root next
    to four ``display: none`` copies (the "multiple iframes" honeypots of
    https://docs.humansecurity.com/applications/human-challenge) and spans
    the whole element, a 600 px block, while its button is 310 px at the
    left edge: holds at the middle of *widget* landed right of the button
    on empty frame, never reached the bar, and the page stayed blocked.
    The page's frame tree also lists frames in closed shadow roots, so the
    widget's visible frame is found there (a hidden copy has no box, or
    with ``visibility: hidden`` one that does not show) and the button in
    it by its ARIA role.

    The frame can hold a second button.  walmart.com/blocked (22 Nov 2026)
    serves the widget's "Enhanced Accessibility Mode" (same HUMAN page): a
    round 40 px "Accessible challenge" icon, first in the frame, left of
    the 238 px bar.  Taken for the bar, the icon was held instead, which
    switched the widget to its accessible flow ("PLEASE WAIT", then
    "PRESS AGAIN") and left the page blocked.  The bar is the largest
    button of the frame, whatever language its label is in.

    Args:
        page: The Playwright page showing the check.
        widget: The ``#px-captcha`` element's box
            (:data:`PRESS_AND_HOLD_BOX_JS`), in main-frame viewport pixels.

    Returns:
        The frame and the button's box in main-frame viewport pixels (the
        frame's own box when no button in it can be pressed), or ``None``
        while no frame of the widget shows (still rendering, or the page
        is reloading under the read).
    """
    error = playwright_api().Error
    for frame in page.frames:
        if frame.parent_frame is None:
            continue
        try:
            owner = frame.frame_element()
            try:
                box: dict[str, float] | None = owner.bounding_box() if owner.is_visible() else None
            finally:
                owner.dispose()  # the widget is polled: a kept handle per frame adds up
            if box is None or not _usable_box(box, widget):
                continue  # a hidden copy, a collapsed frame, or one elsewhere
            buttons = frame.get_by_role("button")
            bar: dict[str, float] | None = None
            for i in range(min(buttons.count(), _MAX_BAR_BUTTONS)):
                button: dict[str, float] | None = buttons.nth(i).bounding_box(timeout=1500)
                if button is None or not _usable_box(button, box):
                    continue
                if bar is None or _area(button) > _area(bar):
                    bar = button
            if bar is not None:
                return frame, bar
        except error:
            # The frame detached or navigated under the read.
            user_context.log_failure(logger, "press-and-hold frame unreadable", level=logging.DEBUG)
            continue
        return frame, box
    return None


def press_and_hold_box(page: Any, widget: dict[str, float]) -> dict[str, float] | None:
    """Return the box of the "Press & Hold" button inside HUMAN's widget.

    Args:
        page: The Playwright page showing the check.
        widget: The ``#px-captcha`` element's box
            (:data:`PRESS_AND_HOLD_BOX_JS`), in main-frame viewport pixels.

    Returns:
        The button's box in main-frame viewport pixels, or the visible
        frame's box when no button in it can be pressed, or ``None`` while
        no frame of the widget shows (:func:`_press_and_hold_bar`).
    """
    found = _press_and_hold_bar(page, widget)
    return None if found is None else found[1]


# How much longer than the drawn hold the bar is kept down while it still
# shows what it showed before the press.  walmart.com's bar took 8.5 s and
# 9.2 s to fill on the first challenge of a page (22 Nov 2026; 2.8-4.7 s
# on the one served after it): more than the low end of the 8-10 s hold,
# and a bar let go before it is full is a failed attempt.
BAR_FILL_EXTRA_SECS = 6.0
_BAR_TEXT_TIMEOUT_MS = 1000


def _frame_text(frame: Any) -> str | None:
    """The text *frame* shows, or ``None`` when it cannot be read (detached, hung)."""
    try:
        return str(frame.locator("body").inner_text(timeout=_BAR_TEXT_TIMEOUT_MS))
    except playwright_api().Error:
        user_context.log_failure(
            logger, "press-and-hold frame text unreadable", level=logging.DEBUG
        )
        return None


def press_and_hold_full(page: Any, widget: dict[str, float]) -> Callable[[], bool] | None:
    """Return a check telling, while HUMAN's bar is held, whether it has stopped filling.

    The bar fills while it is held ("Solve the challenge by clicking /
    tapping on it until the bar is full and then release it",
    https://docs.humansecurity.com/applications/human-challenge) and how
    long that takes is the widget's to say.  Its frame's text stays as it
    was until the bar is full ("PRESS & HOLD ... UNTIL VERIFIED") and then
    reads "HUMAN CHALLENGE COMPLETED, PLEASE WAIT" (walmart 22 Nov 2026,
    fiverr Oct 2026), so the bar is still filling for as long as the text
    is what it was before the press, in whatever language.

    Args:
        page: The Playwright page showing the check, before the press.
        widget: The ``#px-captcha`` element's box
            (:data:`PRESS_AND_HOLD_BOX_JS`), in main-frame viewport pixels.

    Returns:
        A function answering ``False`` while the widget's frame still
        shows its text of now, ``True`` once it shows another or cannot be
        read (nothing is known to be filling then); ``None`` when the
        frame or its text cannot be read to begin with.
    """
    found = _press_and_hold_bar(page, widget)
    if found is None:
        return None
    frame = found[0]
    before = _frame_text(frame)
    if before is None:
        return None
    return lambda: _frame_text(frame) != before


# What HUMAN / PerimeterX keeps about a visitor in the browser, by name:
# the cookies ``_px3`` (its rating), ``_pxvid``, ``_pxhd``, ``_pxde`` and
# ``pxcts``, and the storage keys ``PX<app id>_px_hvd`` / ``_px_fp`` /
# ``_px-ff``, ``_px_acp`` and ``pxsid`` (walmart.com, 22 Nov 2026).
_PERIMETERX_ID_PATTERN = "^_?px"
_PERIMETERX_ID_RE = re.compile(_PERIMETERX_ID_PATTERN, re.I)

# Removes those keys from the page's local and session storage and answers
# how many went, as a one-element list (a page without storage: none).
FORGET_PERIMETERX_JS = f"""() => {{
  let gone = 0;
  try {{
    for (const store of [localStorage, sessionStorage])
      for (const key of Object.keys(store))
        if (/{_PERIMETERX_ID_PATTERN}/i.test(key)) {{ store.removeItem(key); gone++; }}
  }} catch (e) {{}}
  return [gone];
}}"""


def perimeterx_cookies(host: str) -> dict[str, re.Pattern[str]]:
    """Return the ``clear_cookies`` filter for what HUMAN keeps on *host*'s pages.

    Args:
        host: The host name of the page showing HUMAN's check.

    Returns:
        ``name`` and ``domain`` patterns selecting HUMAN's cookies set for
        *host* or a parent domain of it; the site's own cookies (a login,
        a cart) and other sites' are not matched.
    """
    labels = host.lower().strip(".").split(".")
    domains = [".".join(labels[i:]) for i in range(max(len(labels) - 1, 1))]
    domain = re.compile(rf"^\.?(?:{'|'.join(map(re.escape, domains))})$", re.I)
    return {"name": _PERIMETERX_ID_RE, "domain": domain}


def front_page_url(blocked: str, wanted: str) -> str | None:
    """Return the front page of the site whose check page is at *blocked*.

    HUMAN rates a visitor from what its script sees on the first page a
    site serves them.  A deep link opened cold has no rating: on 22 Nov
    2026 walmart.com answered every product page opened first in a
    browser with its press-and-hold page (HTTP 307 to ``/blocked``), did
    not accept the completed holds, and from then on kept that browser on
    the check page, across restarts, by the cookies and storage keys
    :func:`perimeterx_cookies` and :data:`FORGET_PERIMETERX_JS` name.  The
    same browser was served the product page when it had opened the
    site's front page first (4 of 4 sessions), and after the check too,
    once those names were removed and the front page opened (23 of 27;
    never with the names kept, 4 of 4, with the cookies alone removed, 3
    of 3, or without the front page, 1 of 1).  So the check is answered
    by starting over there.

    Args:
        blocked: URL of the page showing the check (the wanted page, or
            the check page the site redirected to).
        wanted: The URL that was asked for.

    Returns:
        ``scheme://host/`` of *blocked*, or ``None`` when there is no
        other page to start from: *blocked* is no web page, or *wanted*
        is the front page itself.
    """
    parts = urlsplit(blocked)
    if parts.scheme not in ("http", "https") or not parts.netloc:
        return None
    front = f"{parts.scheme}://{parts.netloc}/"
    asked = urlsplit(wanted)
    if (
        asked.scheme == parts.scheme
        and asked.netloc.lower() == parts.netloc.lower()
        and asked.path in ("", "/")
        and not asked.query
    ):
        return None
    return front


_GOOGLE_SEARCH_HOST_RE = re.compile(r"^(www\.)?google\.[a-z.]+$", re.I)
# DuckDuckGo's front ends: the scripted one at ``/`` and the two plain
# ones, ``html.duckduckgo.com/html/`` and ``lite.duckduckgo.com/lite/``.
_DUCKDUCKGO_SEARCH_HOST_RE = re.compile(r"^(?:www\.|html\.|lite\.)?duckduckgo\.com$", re.I)
_DUCKDUCKGO_SEARCH_PATHS = frozenset({"", "/", "/html", "/html/", "/lite", "/lite/"})
# Why a search engine's block page is answered on Bing, by vendor label:
# the opening of the ``Note:`` that says so.
_SEARCH_BLOCK_REASONS: dict[str, str] = {
    GOOGLE_UNUSUAL_TRAFFIC: (
        "Google answered with its 'unusual traffic' page. It rates this network's IP "
        "address as automated traffic, which no browser setting changes"
    ),
    DUCKDUCKGO_PUZZLE: (
        "DuckDuckGo answered with its picture puzzle ('bots use DuckDuckGo too'), which "
        "only a person solves"
    ),
}


def search_block_reason(vendor: str) -> str | None:
    """Why *vendor*'s page is answered by the same search on Bing.

    Args:
        vendor: A label returned by :func:`challenge_vendor`.

    Returns:
        The sentence(s) the ``Note:`` opens with, without the final
        full stop, or ``None`` for a page that is not a search engine's
        block of the search.
    """
    return _SEARCH_BLOCK_REASONS.get(vendor)


def search_fallback_url(url: str) -> str | None:
    """Return a Bing URL for the same query when *url* is a Google or DuckDuckGo search.

    Google answers search traffic from cloud / VPN address space with its
    ``/sorry/`` "unusual traffic" page regardless of how human the
    browser looks (https://support.google.com/websearch/answer/86640),
    and from a cloud VM it usually shows no solvable CAPTCHA at all.
    Bing served 72 of 73 searches in the task history from this network,
    so a blocked Google query is retried there.  So is a DuckDuckGo
    query answered with its picture puzzle (over 130 times in the task
    history up to 29 Dec 2026), whose address keeps the terms in ``q``
    unless the search was POSTed.

    Args:
        url: The URL that was navigated to.

    Returns:
        ``https://www.bing.com/search?q=...`` or ``None`` when *url* is
        not a Google or DuckDuckGo search with a query.
    """
    parsed = urlparse(url)
    query = parse_qs(parsed.query)
    if _DUCKDUCKGO_SEARCH_HOST_RE.match(parsed.netloc):
        searched = parsed.path in _DUCKDUCKGO_SEARCH_PATHS
    elif _GOOGLE_SEARCH_HOST_RE.match(parsed.netloc):
        if parsed.path.startswith("/sorry/"):
            # /sorry/index?continue=<original search url>&q=<opaque token>:
            # the search terms live in the ``continue`` URL, not in ``q``.
            parsed = urlparse((query.get("continue") or [""])[0])
            query = parse_qs(parsed.query)
        searched = parsed.path == "/search"
    else:
        return None
    terms = query.get("q") or []
    if not searched or not terms:
        return None
    return "https://www.bing.com/search?q=" + quote_plus(terms[0])


_SEMANTIC_SCHOLAR_HOST_RE = re.compile(r"^(www\.)?semanticscholar\.org$", re.I)
# /paper/<title words and first authors, hyphenated>/<40-hex paper id>; the
# id alone (no slug) names no words to search for.
_SEMANTIC_SCHOLAR_PAPER_RE = re.compile(r"^/paper/(?:([^/]+)/)?[0-9a-f]{40}/?$", re.I)
CROSSREF_WORKS_URL = "https://api.crossref.org/works"
_CROSSREF_FIELDS = "DOI,title,author,container-title,issued,abstract,is-referenced-by-count,URL"


def content_fallback(url: str) -> tuple[str, str] | None:
    """Return a Crossref query answering a semanticscholar.org page the site's CAPTCHA keeps back.

    Since 30 Oct 2026 semanticscholar.org answers paper and search pages
    from this network's address space with AWS WAF's CAPTCHA puzzle, which
    an un-automated Chrome gets too, so no browser setting clears it.
    Crossref's public works API (https://api.crossref.org/swagger-ui/index.html,
    no key, no CAPTCHA) finds the same paper from the words of the page's
    URL slug -- ``query.bibliographic`` matches title words and author
    names together -- and answers a search query with its own ranked list;
    it served every probe from this network (Semantic Scholar's own API
    answers 429 to most unauthenticated calls, OpenAlex rate-limits
    anonymous search under load).

    Args:
        url: The URL that was navigated to.

    Returns:
        ``(crossref_url, terms)`` -- the API URL to open and the words
        searched for -- or ``None`` when *url* is not a semanticscholar.org
        search with a query or paper page with a title slug.
    """
    parsed = urlparse(url)
    # ``hostname``: lower-cased, without port or userinfo (so an authority of
    # ``semanticscholar.org@evil.example`` is evil.example).
    if not _SEMANTIC_SCHOLAR_HOST_RE.match(parsed.hostname or ""):
        return None
    if parsed.path.rstrip("/") == "/search":
        terms = (parse_qs(parsed.query).get("q") or [""])[0]
        rows = 10
    else:
        match = _SEMANTIC_SCHOLAR_PAPER_RE.match(parsed.path)
        if match is None or not match.group(1):
            return None
        terms = unquote(match.group(1)).replace("-", " ")
        rows = 5
    terms = " ".join(terms.split())
    if not terms:
        return None
    return (
        f"{CROSSREF_WORKS_URL}?query.bibliographic={quote_plus(terms)}"
        f"&rows={rows}&select={_CROSSREF_FIELDS}",
        terms,
    )


# Turns the Crossref JSON the browser shows as text into a readable page:
# one article per work (title, authors, year, venue, DOI link, citation
# count, abstract when deposited) under a heading naming the terms, with
# the document title set so the agent and the bench can tell the page.
# Evaluated with the search terms as its argument; returns the number of
# works shown, or -1 when the page is not Crossref's JSON.
CROSSREF_RENDER_JS = """(terms) => {
  const pre = document.querySelector("pre");
  let data;
  try {
    data = JSON.parse((pre ? pre.textContent : document.body.innerText) || "");
  } catch (e) {
    return -1;
  }
  const items = data && data.message && Array.isArray(data.message.items)
    ? data.message.items : null;
  if (items === null) { return -1; }
  const esc = (s) => String(s == null ? "" : s).replace(/[&<>"]/g,
    (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
  const first = (v) => Array.isArray(v) ? (v.length ? v[0] : "") : (v == null ? "" : v);
  const articles = items.map((w) => {
    const authors = (w.author || []).map((a) =>
      [a.given, a.family].filter(Boolean).join(" ") || a.name || "").filter(Boolean).join(", ");
    const parts = w.issued && w.issued["date-parts"] && w.issued["date-parts"][0];
    const year = parts && parts[0] ? parts[0] : "";
    const venue = first(w["container-title"]);
    const abstract = String(w.abstract || "").replace(/<[^>]+>/g, " ").replace(/\\s+/g, " ").trim();
    const doi = w.DOI ? "https://doi.org/" + w.DOI : "";
    return "<article><h2>" + esc(first(w.title)) + "</h2>"
      + "<p>" + esc(authors) + (year ? " (" + esc(year) + ")" : "")
      + (venue ? ". " + esc(venue) : "") + "</p>"
      + (doi ? '<p>DOI: <a href="' + esc(doi) + '">' + esc(doi) + "</a></p>" : "")
      + "<p>Cited by " + esc(w["is-referenced-by-count"] || 0) + " (Crossref)</p>"
      + (abstract ? "<p>" + esc(abstract) + "</p>" : "")
      + "</article>";
  });
  document.title = "Crossref: " + terms;
  const heading = items.length + " works on Crossref for \\"" + terms + "\\"";
  document.body.innerHTML = "<h1>" + esc(heading) + "</h1>" + articles.join("");
  return items.length;
}"""
