# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Hand sign-in pages to the user: their own browser first, the streamed Browser tab last.

Every connector's authentication ends on a page of the service: an
OAuth consent screen, a device-code page, a developer portal where a
token is created.  The user is signed in to most services already in
the browser they use every day, so that is where the page belongs:
there a sign-in is one press on Allow, which the agent makes itself
when it can drive that browser, and the user is needed only when the
page asks for a secret of theirs (a password, a passkey, a one-time
code).  :func:`open_for_user` tries, in order:

1. The user's browser as the kiss-web daemon reaches it
   (:func:`set_user_browser_opener`): the user's own Chrome through the
   Chrome extension (:data:`MY_CHROME`; the agent works the page with
   ``use_my_chrome``), on this machine or, for a task that runs on
   another machine, on the one the user sits at.
2. The default browser of this machine (:func:`open_in_default_browser`,
   :data:`DEFAULT_BROWSER`).  The agent cannot operate it: the user
   completes the page, and is still shown the URL in case no window
   appeared.
3. The Browser tab (:data:`BROWSER_TAB`).  Inside the kiss-web daemon
   the machine's browser is streamed as a tab in every browser (see
   :mod:`kiss.server.browser_tab`); the daemon registers its opener
   with :func:`set_browser_tab_opener`, and the page opens there with
   every surface switched to it.  It is the last resort, for a machine
   without a desktop that no machine of the user is linked to: the user
   is signed in to nothing in that browser.  The agent works the page
   there too, in front of the user: its ``go_to_url`` of the same URL
   takes that tab over (:data:`WORK_THE_BROWSER_TAB_YOURSELF`).
4. Nothing: the user has to open the URL themselves.  The daemon's
   opener says so at once (:data:`HAND_OVER`) for a user who watches
   only from a browser on another device: a link in the chat opens
   there, where they are signed in, and steps 2 and 3 are skipped.

Code that calls a connector's sign-in tool with nobody there to sign in
(a sync in the background) runs it under :func:`no_pages`: every page
is then step 4's, opened nowhere.

:func:`open_in_default_browser` honours ``$BROWSER`` (the ``webbrowser``
module convention: a command, with an optional ``%s`` placeholder for
the URL) and otherwise uses the platform opener (``open`` on macOS,
``os.startfile`` on Windows, ``xdg-open`` elsewhere).  It never waits
for the browser to finish (only a few seconds to catch an opener that
fails at once) and never raises; a headless environment simply yields
``False``.

:func:`open_with_default_app` hands a FILE of this machine to the
application its type is associated with, through the same platform
opener (never ``$BROWSER``, which names a browser): the chat page's
links to files no tab can show open that way.  It never starts a
program.
"""

from __future__ import annotations

import contextvars
import logging
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from kiss.core import user_context
from kiss.core.default_browser import browser_commands_from_env
from kiss.core.locked import ACQUIRE_SLICE_SECONDS, locked, locked_call
from kiss.core.tool_interrupt import call_without_injection

logger = logging.getLogger(__name__)

# Where open_for_user() put the page.
MY_CHROME = "my_chrome"  # the user's own Chrome, through the extension: the agent can drive it
DEFAULT_BROWSER = "default_browser"  # the default browser of the machine the user sits at
BROWSER_TAB = "browser_tab"  # the Browser tab streamed to every KISS surface: the agent drives it
NOT_OPENED = ""
# What the daemon's user-browser opener answers for a page it opens
# nowhere on purpose: the user opens the link themselves, in the browser
# they are looking from.  open_for_user() reports NOT_OPENED for it.
HAND_OVER = "hand_over"

# What a launcher answers: the surface it opened the page on and the id
# of the page's tab in the user's Chrome (0 off MY_CHROME).
Opened = tuple[str, int]
_NOWHERE: Opened = (NOT_OPENED, 0)

# Only pages we built ourselves (file://) or public sign-in pages.
_ALLOWED_SCHEMES = ("http", "https", "file")
# A URL opened this recently is not opened again: check_<service>_auth()
# may run several times while a credential is still missing, and one
# tab per attempt is what the user wants, not one per tool call.
_REOPEN_AFTER = 120.0
# How long to watch the opener for an immediate failure (unknown
# command, xdg-open without a handler) before assuming it succeeded.
_LAUNCH_GRACE = 3.0

# Longest a caller waits for another caller's in-flight launch of the
# same page (the Browser tab alone may take up to its 90 s open timeout).
_SETTLE_TIMEOUT = 120.0


@dataclass
class _Opening:
    """One page being (or recently) opened for the user.

    Attributes:
        opened_at: ``time.monotonic()`` when the page opened (the launch
            settled), which the reopen guard counts from; until then,
            when the launch was claimed.
        surface: Where the launch put the page (:data:`MY_CHROME`,
            :data:`DEFAULT_BROWSER` or :data:`BROWSER_TAB`), known once
            it is settled.
        chrome_tab: The id of the page's tab in the user's Chrome
            (0 off :data:`MY_CHROME`).
        settled: ``True`` once the launch succeeded; a failed launch is
            removed from :data:`_recent` instead.
        owner: The thread that claimed the launch: only it settles or
            releases the claim.  Until it has, the launch is in flight
            and nobody starts it again, however long it takes; a thread
            that leaves the queue behind it (a Stop), or whose own
            failed launch a waiter has retried meanwhile, leaves the
            claim it finds to its owner.
    """

    opened_at: float
    surface: str = NOT_OPENED
    chrome_tab: int = 0
    settled: bool = False
    owner: int = field(default_factory=threading.get_ident)


_recent: dict[str, _Opening] = {}
# Over the default RLock: every taker runs on a task thread, where a
# Stop injection landing right after a plain ``with``'s ``__enter__``
# would leak the lock for every later hand-off of the daemon.
_lock = threading.Condition()
# Registered by the kiss-web daemon: opens a URL in the streamed Browser
# tab, focused on every surface; returns whether it could.
_browser_tab_opener: Callable[[str], bool] | None = None
# Registered with it: whether the tab it opened on a URL still waits for
# the user (not closed, not taken over by an agent).
_browser_tab_waits: Callable[[str], bool] | None = None
# Registered by the kiss-web daemon: opens a URL in the user's own
# browser where the daemon reaches one beyond this machine's opener.
_user_browser_opener: Callable[[str], Opened] | None = None
# Registered by the kiss-web daemon: gives up a loopback port the daemon
# listens on itself, for a sign-in's redirect listener to bind it.
_loopback_port_releaser: Callable[[int], None] | None = None
# Whether the calling context opens no page for the user (no_pages()).
_no_pages: contextvars.ContextVar[bool] = contextvars.ContextVar("kiss_no_pages", default=False)


@contextmanager
def no_pages() -> Iterator[None]:
    """Open no page for the user from the calling context until the block ends.

    For code that calls a connector's sign-in tool where nobody is there
    to sign in: a sync that stores, in the background, the sign-ins made
    elsewhere, or a form of another server.  A tool that starts a
    sign-in of its own there (a consent page, a code to scan) has it
    cancelled by that caller at once, so its page would be opened for
    nobody, on every round of the sync.  Inside the block
    :func:`open_for_user` answers :data:`NOT_OPENED` without opening or
    recording the page: the same page is opened as usual for whoever
    signs in next.

    The block covers the calling context: the calling thread, and what
    runs with a copy of its context (an ``asyncio`` task; a thread, where
    Python hands threads their starter's context).
    """
    token = _no_pages.set(True)
    try:
        yield
    finally:
        _no_pages.reset(token)


def set_user_browser_opener(opener: Callable[[str], Opened] | None) -> None:
    """Register the daemon's way into the user's own browser (``None`` unregisters it).

    Args:
        opener: Called with a URL; answers the surface the page is on
            and the id of its tab in the user's Chrome:
            ``(MY_CHROME, <tab id>)`` when it opened in the user's
            Chrome through the extension (the agent can drive that
            tab), ``(DEFAULT_BROWSER, 0)`` when it opened in the
            default browser of the machine the user sits at,
            ``(BROWSER_TAB, 0)`` when the daemon showed it in the
            streamed Browser tab itself, and ``(NOT_OPENED, 0)`` when
            it has no way of its own: this machine's default browser
            is tried then, and the Browser tab after it.
            ``(HAND_OVER, 0)`` when the user opens the link themselves,
            in the browser they are looking from (a web page on another
            device, where they are signed in): nothing is opened here,
            by the opener or after it, and :func:`open_for_user`
            reports :data:`NOT_OPENED`.  Raising counts as not opened.
            Blocking is fine: the tool waits for the page to open.
    """
    global _user_browser_opener
    _user_browser_opener = opener


def set_loopback_port_releaser(releaser: Callable[[int], None] | None) -> None:
    """Register the daemon's way to free a loopback port for a sign-in (``None`` unregisters it).

    Args:
        releaser: Called with a port of ``127.0.0.1`` right before a
            sign-in's redirect listener binds it; ends what the daemon
            itself listens there with (its stand-in for the listener of
            a sign-in that runs on another machine) and returns once
            the port is free, or after a bounded wait for that.
    """
    global _loopback_port_releaser
    _loopback_port_releaser = releaser


def release_loopback_port(port: int) -> None:
    """Have the daemon give up the loopback *port* a sign-in's redirect listener is about to bind.

    A connector's redirect port is fixed and the newest sign-in wins
    it: a redirect listener calls this right before it binds.  A no-op
    without a daemon.  A releaser that fails is logged, not raised: the
    bind that follows reports a port that is still taken.

    Args:
        port: The port, on ``127.0.0.1``.
    """
    releaser = _loopback_port_releaser
    if releaser is None:
        return
    try:
        releaser(port)
    except Exception as exc:  # noqa: BLE001 — the bind reports a port still taken
        logger.warning("loopback port %d: cannot release it: %s", port, exc)


def set_browser_tab_opener(
    opener: Callable[[str], bool] | None, waits: Callable[[str], bool] | None = None
) -> None:
    """Register the daemon's Browser-tab opener (``None`` unregisters it).

    Args:
        opener: Called with a URL; opens it as a Browser tab that every
            KISS surface switches to and returns ``True``, or returns
            ``False`` (or raises) when the browser cannot be launched.
            Blocking is fine: the tool waits for the page to open.
        waits: Called with a URL the opener opened; whether a tab of it
            still waits for the user (it was not closed, and no agent
            took it over).  The reopen guard answers for the page only
            while one does: a hand-off of it that is started again
            then opens it again.  Without *waits* the page counts as
            waiting until the guard runs out.
    """
    global _browser_tab_opener, _browser_tab_waits
    _browser_tab_opener, _browser_tab_waits = opener, waits


def _allowed(url: str) -> bool:
    """Whether *url* is a page the user may be handed (http(s) or file)."""
    try:
        return urlsplit(url).scheme.lower() in _ALLOWED_SCHEMES
    except ValueError:
        return False


def _claim(url: str, once: bool = True, record: bool = True) -> str | None:
    """Record that *url* is being opened, unless it is open already.

    Args:
        url: The page.
        once: ``False`` replaces a settled claim (the page was opened
            and is to be opened again); a launch still in flight is
            shared either way.
        record: ``False`` only looks: where nothing is on record,
            nothing is claimed and :data:`NOT_OPENED` is returned (a
            caller whose own launch failed joins a launch that took the
            page over, and opens nothing more).

    Returns:
        Where *url* was opened within the last :data:`_REOPEN_AFTER`
        seconds (the caller must not open it again), or ``None`` once
        the claim is recorded.  A page in the Browser tab counts as
        opened only while a tab of it waits there
        (:func:`_left_the_browser_tab`).  While another caller's launch
        of the same page is in flight this waits for its outcome: a
        success is shared, a failure (the claim is released) lets this
        caller open the page itself.  So concurrent callers never open a
        second copy, nor report a page that never appeared: a wait that
        runs out (:data:`_SETTLE_TIMEOUT`) while the launch is still in
        flight returns :data:`NOT_OPENED`, and the launch stays its
        owner's.
    """
    deadline = time.monotonic() + _SETTLE_TIMEOUT
    return locked_call(_lock, _claim_locked, url, once, record, deadline)


def _claim_locked(url: str, once: bool, record: bool, deadline: float) -> str | None:
    """The body of :func:`_claim`; the caller holds ``_lock``."""
    now = time.monotonic()
    # The record is pruned here, every page's: a settled launch past the
    # reopen guard is spent, and no two sign-in URLs are alike (each
    # carries its own state), so one replaced only on its own next claim
    # stayed on record for the daemon's lifetime.  A launch in flight
    # stays until its owner settles or releases it.
    for page, stale in list(_recent.items()):
        if stale.settled and now - stale.opened_at >= _REOPEN_AFTER:
            del _recent[page]
    while True:
        now = time.monotonic()
        opening = _recent.get(url)
        # Only a page that opened is opened again (long enough ago, on
        # request, or once its Browser tab is gone).  A launch in flight
        # is waited for: taken for spent once it outlived the reopen
        # guard, it was started a second time.
        if opening is None or (
            opening.settled
            and (
                not once
                or now - opening.opened_at >= _REOPEN_AFTER
                or _left_the_browser_tab(url, opening)
            )
        ):
            if not record:
                return NOT_OPENED
            _recent[url] = _Opening(now)
            return None
        if opening.settled:
            return opening.surface
        if now >= deadline:
            return NOT_OPENED
        # In slices: a Stop injected into this thread is raised between two waits.
        _lock.wait(min(ACQUIRE_SLICE_SECONDS, deadline - now))
        once = True  # joined the launch in flight: share its outcome, do not repeat it


def _left_the_browser_tab(url: str, opening: _Opening) -> bool:
    """Whether *url* was put in the Browser tab and no tab of it waits there any more.

    The daemon's service knows (:func:`set_browser_tab_opener`): the
    tab was closed, or an agent took it over.  The reopen guard must
    not answer a sign-in that is started again with a tab that is gone.
    Where nobody is registered to ask (an opener without a checker, or
    a daemon that has stopped), the page counts as opened until the
    guard runs out, as on every other surface.
    """
    waits = _browser_tab_waits
    return opening.surface == BROWSER_TAB and waits is not None and not waits(url)


@locked(_lock)
def _settle(url: str, surface: str, chrome_tab: int) -> None:
    """Record where this thread's claimed launch put *url* and wake waiting callers."""
    opening = _recent.get(url)
    if opening is not None and opening.owner == threading.get_ident():
        opening.surface = surface
        opening.chrome_tab = chrome_tab
        opening.settled = True
        # The page opened now: a launch slower than the reopen guard is
        # not spent the moment it settles (its waiters would repeat it).
        opening.opened_at = time.monotonic()
    _lock.notify_all()


@locked(_lock)
def my_chrome_tab(url: str) -> int:
    """The id of the tab of the user's Chrome that *url* was opened in, or 0.

    Args:
        url: A page :func:`open_for_user` reported on :data:`MY_CHROME`.

    Returns:
        The tab id for ``use_my_chrome``; 0 when the page is on another
        surface or its record has passed the reopen guard.
    """
    opening = _recent.get(url)
    if opening is None or not opening.settled:
        return 0
    # A spent record stays until the next claim prunes it (:func:`_claim_locked`).
    return opening.chrome_tab if time.monotonic() - opening.opened_at < _REOPEN_AFTER else 0


@locked(_lock)
def _release(url: str) -> None:
    """Forget this thread's claim whose launch failed, so the next attempt opens again.

    A settled claim stays: a Stop landing in :func:`_claim` while this
    thread re-checks a page it has opened reaches here too.
    """
    opening = _recent.get(url)
    if opening is not None and opening.owner == threading.get_ident() and not opening.settled:
        del _recent[url]
    _lock.notify_all()


DOCKER_MARKER = Path("/.dockerenv")


def in_docker(marker: Path = DOCKER_MARKER) -> bool:
    """Return True when this process runs inside a Docker container.

    Docker creates ``/.dockerenv`` in every container it starts; its
    presence is the check.  *marker* names that file (a test points it
    at a file it can create).
    """
    return marker.exists()


def is_headless_environment() -> bool:
    """Return True when running in a headless/Docker/Linux environment.

    Checks in order:
    1. KISS_HEADLESS env var (explicit override, "1"/"true"/"yes" → headless)
    2. Presence of /.dockerenv (running inside Docker)
    3. Linux with no $DISPLAY and no $WAYLAND_DISPLAY set
    """
    env = os.environ.get("KISS_HEADLESS", "").lower()
    if env in ("1", "true", "yes"):  # pragma: no branch
        return True
    if env in ("0", "false", "no"):  # pragma: no branch
        return False
    if in_docker():  # pragma: no branch
        return True
    if sys.platform.startswith("linux"):  # pragma: no branch
        if (  # pragma: no branch
            not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY")
        ):
            return True
    return False


def _launch_commands(url: str) -> list[list[str]]:
    """Return the command lines that may open *url*, in order of preference.

    ``$BROWSER`` wins when set: every ``os.pathsep``-separated entry is a
    candidate (``%s`` is replaced by the URL, otherwise the URL is
    appended), tried in order until one starts.  Without it the platform
    opener is used.

    Args:
        url: The page to open.

    Returns:
        The candidate command lines; empty when ``$BROWSER`` is malformed.
    """
    if not os.environ.get("BROWSER", "").strip():
        return [_platform_opener(url)]
    commands = []
    for argv in browser_commands_from_env():
        if any("%s" in arg for arg in argv):
            commands.append([arg.replace("%s", url) for arg in argv])
        else:
            commands.append([*argv, url])
    return commands


def _platform_opener(target: str) -> list[str]:
    """Return the command line of the platform opener for *target*.

    Args:
        target: A URL or a file's path.

    Returns:
        ``open`` on macOS, ``xdg-open`` elsewhere, with *target*.
        Windows has no opener executable (see :func:`_launch_platform`).
    """
    return ["open" if sys.platform == "darwin" else "xdg-open", target]


def _popen_args(command: list[str]) -> list[str] | str:
    """Return *command* in the form ``subprocess.Popen`` must receive it.

    A batch-file opener (``BROWSER=chrome.cmd``, the shape of every npm
    shim) is run by ``cmd.exe``, which parses the argument line itself
    and treats ``&``, ``|``, ``^`` and ``%`` as operators -- and
    ``Popen`` only quotes arguments containing whitespace, so an OAuth
    URL would be cut at its first ``&``.  Every argument of a batch
    file is therefore wrapped in double quotes, which ``cmd.exe`` and
    the script's ``%*`` pass through verbatim.

    Args:
        command: The opener command line.

    Returns:
        *command* itself, or the quoted command-line string for a
        ``.bat`` / ``.cmd`` opener on Windows.

    Raises:
        ValueError: If an argument for a batch file contains a double
            quote or a line break.  ``cmd.exe`` has no escape for a
            quote inside a quoted argument, so such an argument could
            end the quote and run the rest as commands; a URL never
            legitimately contains either (they are ``%22`` / ``%0A``).
    """
    if os.name != "nt" or not command[0].lower().endswith((".bat", ".cmd")):
        return command
    for arg in command[1:]:  # pragma: no cover
        if '"' in arg or "\r" in arg or "\n" in arg:
            raise ValueError(f"unsafe argument for a batch-file opener: {arg!r}")
    return " ".join(  # pragma: no cover
        [subprocess.list2cmdline(command[:1]), *(f'"{arg}"' for arg in command[1:])]
    )


def _launch(command: list[str]) -> bool:
    """Start *command* detached and report whether it looks successful.

    Args:
        command: The opener command line.

    Returns:
        ``True`` when the process exited 0 within the grace period or is
        still running after it (the opener is the browser itself, e.g.
        ``BROWSER=firefox``); ``False`` when it could not be started or
        exited with an error right away.
    """
    try:
        proc = subprocess.Popen(
            _popen_args(command),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except (OSError, ValueError):
        return False
    try:
        return proc.wait(timeout=_LAUNCH_GRACE) == 0
    except subprocess.TimeoutExpired:
        return True


def open_in_default_browser(url: str, *, once: bool = True) -> bool:
    """Try to open *url* in the user's default browser on this machine.

    Never raises: a malformed URL or ``$BROWSER`` simply counts as not
    opened.

    Args:
        url: An ``http(s)://`` sign-in page or a ``file://`` page this
            program wrote.  Any other scheme is refused.
        once: Open a page opened in the last two minutes again only
            when ``False``.  The default suits a credential check that
            runs several times while the user signs in (one tab per
            attempt); a link the user clicks is opened every time,
            except that a launch of the same page already in flight is
            shared rather than doubled.

    Returns:
        ``True`` when the page is (or was very recently) opened in a
        browser the user can see; ``False`` when this process runs
        headless (no display, Docker, ``KISS_HEADLESS=1``), the scheme
        is not allowed, or no opener could be started or all failed
        right away.  The caller must still show the URL to the user in
        both cases.
    """
    return _open_default(url, once) != NOT_OPENED


def _launch_default(url: str) -> Opened:
    """Start the ``$BROWSER`` or platform opener for *url*.

    Returns:
        :data:`DEFAULT_BROWSER` when an opener looks successful, else
        nowhere.  A headless process starts nothing.
    """
    if is_headless_environment():
        return _NOWHERE
    if sys.platform == "win32" and not os.environ.get("BROWSER", "").strip():  # pragma: no cover
        opened = _launch_platform(url)
    else:
        opened = any(_launch(command) for command in _launch_commands(url))
    return (DEFAULT_BROWSER, 0) if opened else _NOWHERE


def _launch_platform(target: str) -> bool:
    """Open *target* through the platform's shell association.

    Args:
        target: A URL or a file's path.

    Returns:
        Whether the opener looks successful (see :func:`_launch`).
    """
    if sys.platform == "win32":  # pragma: no cover
        # Windows has no opener executable; the shell association is
        # only reachable through os.startfile (not testable on Linux).
        try:
            os.startfile(target)  # type: ignore[attr-defined]
        except OSError:
            return False
        return True
    return _launch(_platform_opener(target))


# How a program begins: a native executable (ELF, PE/DOS ``MZ``, Mach-O
# in its 32-bit, 64-bit, byte-swapped and universal forms) and a script
# that names its interpreter (``#!``).
_PROGRAM_MAGICS = (
    b"\x7fELF",
    b"MZ",
    b"\xfe\xed\xfa\xce",
    b"\xfe\xed\xfa\xcf",
    b"\xce\xfa\xed\xfe",
    b"\xcf\xfa\xed\xfe",
    b"\xca\xfe\xba\xbe",
    b"#!",
)


# The file name extensions a desktop's shell runs rather than shows, the
# same on every platform (Wine gives a Linux or macOS desktop Windows'
# own): Java archives and launchers, Python and shell scripts, the
# launchers, locations and terminal scripts of Linux and macOS, and
# Windows' programs, scripts, installers, help files, shortcuts and
# registry entries (its default PATHEXT among them).
_PROGRAM_SUFFIXES = frozenset(
    (
        ".jar .jnlp .py .pyw .pyc .pyo .pyz .pyzw .sh"
        " .desktop .command .tool .terminal .fileloc .inetloc .webloc"
        " .com .exe .bat .cmd .vbs .vbe .js .jse .wsf .wsh .msc"
        " .msi .msp .application .appref-ms .scr .pif .cpl .lnk .url .hta .chm .reg"
    ).split()
)


def _is_program(path: Path) -> bool:
    """Whether opening the file *path* would run it rather than show it.

    True for an extension a shell runs (:data:`_PROGRAM_SUFFIXES`, on
    Windows those of ``%PATHEXT%`` too) and for a native executable or
    a ``#!`` script, told by its first bytes (:data:`_PROGRAM_MAGICS`).
    The execute permission bit says nothing about a named type (a
    document copied out of a zip or from a Windows share often carries
    it), so it counts only where the shell itself goes by it: macOS
    runs a file that has no extension in Terminal when the bit is set.

    Args:
        path: The file.

    Returns:
        Whether the file is a program.

    Raises:
        OSError: *path* cannot be read.
    """
    suffix = path.suffix.lower()
    if suffix in _PROGRAM_SUFFIXES:
        return True
    if sys.platform == "win32":  # pragma: no cover
        if suffix and suffix in os.environ.get("PATHEXT", "").lower().split(os.pathsep):
            return True
    # O_NONBLOCK: a FIFO that took the file's name must not hold the caller.
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0))
    try:
        if sys.platform == "darwin" and not suffix:  # pragma: no cover
            if os.fstat(fd).st_mode & 0o111:
                return True
        return os.read(fd, 4).startswith(_PROGRAM_MAGICS)
    finally:
        os.close(fd)


def open_with_default_app(path: Path) -> bool:
    """Try to open the file *path* with the application this machine opens its type with.

    The platform's shell association picks the application (``open`` on
    macOS, ``os.startfile`` on Windows, ``xdg-open`` elsewhere).  A
    program is never started (:func:`_is_program`): the caller opens
    files a transcript links to, and a click on a link must not run
    code.  The check and the opener both name the file by its path (an
    application opens a path, not a descriptor), so this keeps a click
    from starting a program that is there; it is no barrier against a
    process that replaces the file in between, which already runs with
    this user's rights.  Never raises.

    Args:
        path: An existing regular file, resolved: its own name tells
            its type.

    Returns:
        ``True`` when the opener exited 0 within the grace period or is
        still running after it; ``False`` when this process runs
        headless (no display, Docker, ``KISS_HEADLESS=1``), the file is
        a program or cannot be read, or the opener could not be started
        or failed right away (no application for the type).
    """
    if is_headless_environment():
        return False
    try:
        program = _is_program(path)
    except OSError:
        return False
    return not program and _launch_platform(str(path))


def _open_default(url: str, once: bool) -> str:
    """Open *url* in the default browser and return the surface it ended up on.

    The surface is :data:`DEFAULT_BROWSER` after this launch, or
    whichever surface another caller's recent or in-flight launch of
    the same page used (see :func:`_claim`), or :data:`NOT_OPENED`.
    """
    if not _allowed(url):
        return NOT_OPENED
    return _open_on(url, _launch_default, once)


def _open_on(url: str, launch: Callable[[str], Opened], once: bool = True) -> str:
    """Claim *url*, *launch* it and put the outcome on record; where the page is.

    Args:
        url: The page.
        launch: Opens *url*; answers the surface it opened it on and the
            id of its Chrome tab, or nowhere.
        once: As for :func:`_claim`.

    Returns:
        The surface *launch* opened the page on; else the one another
        caller's recent or in-flight launch of the same page used, or
        :data:`NOT_OPENED` when there is none or the wait for it ran out
        (see :func:`_claim`).  A caller whose own launch failed joins a
        launch that took the page over meanwhile (a waiter retried it)
        and reports where that one put the page, not "nowhere"; it
        opens nothing more itself.
    """
    recent: str | None = None
    opened = _NOWHERE
    try:
        recent = _claim(url, once)
        if recent is not None:
            return recent
        opened = launch(url)
    finally:
        # Settle or release even when interrupted, so no waiter hangs on
        # a claim that will never be resolved.  A Stop may land as the
        # claim returns, and while the outcome goes on record: one
        # injected during that step is held back until it is done, and
        # one set just before it is raised ahead of it, so the step is
        # taken once more.
        try:
            call_without_injection(_resolve, url, opened, recent is None)
        except BaseException:
            call_without_injection(_resolve, url, opened, recent is None)
            raise
    return opened[0] or _claim(url, record=False) or NOT_OPENED


def _resolve(url: str, opened: Opened, claimed: bool) -> None:
    """Put on record where this thread's launch put *url*, or that it put it nowhere.

    Args:
        url: The page.
        opened: What the launch answered (nowhere when it did not run).
        claimed: Whether :func:`_claim` did not report the page open
            already, so a claim of this thread may be on record.
    """
    if opened[0]:
        _settle(url, *opened)
    elif claimed:
        _release(url)


def _launch_in_user_browser(url: str) -> Opened:
    """Run the daemon's user-browser opener on *url*; one that raised counts as failed."""
    opener = _user_browser_opener
    if opener is None:
        return _NOWHERE
    try:
        return opener(url)
    except Exception as exc:  # noqa: BLE001 — a failed launch falls back
        logger.warning("user browser: cannot open %s: %s", url, exc)
        return _NOWHERE


def _launch_in_browser_tab(url: str) -> Opened:
    """Run the daemon's Browser-tab opener on *url*; one that raised counts as failed."""
    opener = _browser_tab_opener
    if opener is None:
        return _NOWHERE
    try:
        opened = opener(url)
    except Exception as exc:  # noqa: BLE001 — a failed launch falls back
        logger.warning("browser tab: cannot open %s: %s", url, exc)
        return _NOWHERE
    return (BROWSER_TAB, 0) if opened else _NOWHERE


def _launch_for_user(url: str) -> Opened:
    """Open *url* on the first surface that takes it, in the order of :func:`open_for_user`.

    The daemon's opener answering :data:`HAND_OVER` ends the search:
    the page is the user's to open, so it is opened nowhere.
    """
    for launch in (_launch_in_user_browser, _launch_default, _launch_in_browser_tab):
        opened = launch(url)
        if opened[0]:
            return _NOWHERE if opened[0] == HAND_OVER else opened
    return _NOWHERE


def open_for_user(url: str) -> str:
    """Put *url* in front of the user: in their own browser, else in the Browser tab.

    The user's own browser comes first, because that is where they are
    signed in: as the kiss-web daemon reaches it (the opener registered
    with :func:`set_user_browser_opener`: the user's Chrome through the
    extension, on this machine or on the one the user sits at), else
    this machine's default browser.  The streamed Browser tab
    (:func:`set_browser_tab_opener`) is the last resort; it is not
    subject to the headless check, since the streamed browser is
    headless by design.  A daemon's opener that leaves the page to the
    user (:data:`HAND_OVER`) ends the search: nothing is opened.  Never
    raises.

    A page of a guest (:mod:`kiss.core.user_context`) is opened nowhere:
    the Chrome the extension reaches and this machine's default browser
    are the owner's, and the Browser tab is streamed to every surface,
    so the page is the guest's to open and the caller relays its URL.
    Neither is a page that is asked for inside :func:`no_pages`, where
    nobody is there to sign in.

    Args:
        url: An ``http(s)://`` sign-in page or a ``file://`` page this
            program wrote.  Any other scheme is refused.

    Returns:
        :data:`MY_CHROME` when the page is (or was very recently)
        opened in the user's Chrome through the extension (its tab id:
        :func:`my_chrome_tab`), :data:`DEFAULT_BROWSER` when it is open
        in the default browser of the machine the user sits at,
        :data:`BROWSER_TAB` when it is in the streamed Browser tab
        (the agent's ``go_to_url`` of *url* takes that tab over),
        :data:`NOT_OPENED` (empty string) when none could be done or
        the page is the user's to open.  A launch of the same page by
        another caller is shared, and the surface reported is the one
        that launch used.
    """
    if not _allowed(url) or _no_pages.get() or user_context.current() is not None:
        return NOT_OPENED
    return _open_on(url, _launch_for_user)


def _work_the_page(drive: str, tab: str, leave: str, tools: str) -> str:
    """Word, for one surface, the rule for a sign-in page the agent can drive.

    Args:
        drive: The tools the agent drives the page with there, and how.
        tab: What the page's tab is called there.
        leave: What the agent does with the tab once the page is done.
        tools: What an agent that cannot drive the page lacks.

    Returns:
        What the agent does on the page, and the only things it may ask
        the user for.
    """
    return (
        f"Work the page YOURSELF with {drive}: pick the "
        "account or workspace the user named (ask which one only when the page "
        "offers several and none was named), press Continue / Allow / Authorize, "
        "fill in what is not a secret. The user is needed only when the page asks "
        "for a secret of theirs (a password, a passkey, a one-time or 2FA code, a "
        f"CAPTCHA): ask them with ask_user_question() to enter it in {tab} "
        "themselves and to reply when done, then carry on. Never ask the user "
        "to tell you such a secret and never type one, and never ask them to do "
        "on the page what you can do (only when the same click has had no effect "
        "twice, ask them to press it). Ask before a step that costs money or "
        "changes their account beyond this connection. Decline an offer to trust "
        "or remember this browser or device for later sign-ins unless the user "
        "said otherwise, and say in your answer that you did; a plain \"stay "
        "signed in\" is fine to accept. Once the page confirms the "
        f"connection, or you have read the value you came for, {leave}. Without "
        f"{tools}, ask the user to complete the page in {tab} instead."
    )


#: What the agent does with a page in the user's own Chrome
#: (:data:`MY_CHROME`), and the only things it may ask the user for.
WORK_THE_PAGE_YOURSELF = _work_the_page(
    "use_my_chrome (snapshot the tab, click and type_text by uid, snapshot "
    "again; a snapshot lists only what can be clicked or filled in, so read "
    "the page's text or a value with evaluate, e.g. document.body.innerText)",
    "that Chrome tab",
    "close that tab with close_tab (never a tab you did not open)",
    "a use_my_chrome tool",
)

#: The same for a page in the Browser tab (:data:`BROWSER_TAB`), which the
#: agent's ``go_to_url`` of the page's URL takes over; it follows a
#: sentence that names that URL.
WORK_THE_BROWSER_TAB_YOURSELF = (
    _work_the_page(
        "your browser tools (go_to_url with that exact URL puts you on that tab "
        "without loading the page again, and its answer starts with a \"Note:\" "
        "line that says so; then get_page_content, click and type_text)",
        "the Browser tab",
        "call show_browser(visible=False), which closes that tab",
        "browser tools",
    )
    + " When go_to_url did not put you on the page in the Browser tab (no such "
    "\"Note:\" line: the tab was closed, or the page failed to load), start the "
    "sign-in again with the tool that gave you the URL; it opens a fresh page "
    "there. Never give the user the URL to open unless they say they cannot "
    "see the page."
)


def my_chrome_page(url: str) -> str:
    """Name, for the agent, the tab of the user's Chrome that *url* was opened in.

    Args:
        url: A page :func:`open_for_user` reported on :data:`MY_CHROME`.

    Returns:
        ``"the user's own Chrome (tab id N)"``; without the id when the
        record of the page is gone, with how to find the tab instead.
    """
    tab = my_chrome_tab(url)
    if tab:
        return f"the user's own Chrome (tab id {tab})"
    return "the user's own Chrome (find its tab id with use_my_chrome('list_tabs'))"


def browser_handoff_note(url: str, opened_in: str) -> str:
    """Describe to the agent what happened to *url* and what it must do next.

    Args:
        url: The page to complete.
        opened_in: The result of :func:`open_for_user`.

    Returns:
        A few sentences to embed in tool output: in the user's Chrome
        and in the Browser tab the agent works the page itself and asks
        the user only for a secret (in the Browser tab the user watches,
        and is given the URL only when they cannot see the page); in the
        default browser the user completes the page and the URL is still
        shown via ask_user_question() as a fallback; when nothing opened
        the user must open it themselves.
    """
    if opened_in == MY_CHROME:
        return (
            f"{url} is now open in {my_chrome_page(url)}, where the user is "
            f"normally signed in already. {WORK_THE_PAGE_YOURSELF}"
        )
    if opened_in == BROWSER_TAB:
        return (
            f"{url} is now open in the Browser tab that every KISS surface has "
            f"just switched to, so the user sees it. {WORK_THE_BROWSER_TAB_YOURSELF}"
        )
    if opened_in == DEFAULT_BROWSER:
        return (
            f"{url} has just been opened in the user's default browser, which you "
            "cannot operate, so the user completes the page. Tell them what to do "
            "on it with ask_user_question(), and still show them this exact URL so "
            "they can open it themselves if no browser window appeared."
        )
    return (
        "No browser could be opened from this machine (headless or remote), so "
        f"the user must open {url} themselves: show them this exact URL with "
        "ask_user_question() to open in their OWN browser."
    )


def portal_handoff(url: str) -> str:
    """Open a developer portal for the user and describe the outcome.

    For connectors whose credential is a token or key created in a web
    console: the console is opened with :func:`open_for_user`, and the
    returned sentences tell the agent whether it creates and reads the
    credential there itself (the user's Chrome, the Browser tab) or the
    user does, with the URL when they must open it themselves.

    Args:
        url: The portal page where the credential is created.

    Returns:
        The :func:`browser_handoff_note` for *url*; where the agent
        drives the page it adds that the agent creates the credential
        and reads it back.
    """
    opened_in = open_for_user(url)
    note = browser_handoff_note(url, opened_in)
    if opened_in in (MY_CHROME, BROWSER_TAB):
        note += (
            " Create the token or key described above on that page and read it "
            "back from the page yourself: the user does not copy it for you."
        )
    return note
