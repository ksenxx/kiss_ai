# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end: ``show_browser`` moves the session into the streamed Browser tab.

Under the ``kiss-web`` daemon the agent's ``WebUseTool`` is handed the
daemon's :class:`BrowserTabService`.  ``show_browser()`` must then open
the page in a tab that every surface streams (instead of a window on the
daemon machine), keep driving that very page through the other web tools
while the user watches, and carry cookies between the headless browser
and the tab's persistent profile.  These tests run a REAL service (its
own Chromium and event loop) and a REAL ``WebUseTool`` (a second CDP
client on that Chromium); no mocks.

The last part of the module is the take-over of a tab the daemon opened
for the user (``open_for_user``: a connector's sign-in page).  The
tool's ``go_to_url`` of that URL must put it on that very tab, without a
second tab or a second load, and no session may travel between the
tool's own browser and the tab's in either direction: the cookies are
read on both sides, in two real browsers.  Every branch of that code is
reached here (a Stop during the take-over and while the tool's own
session comes back, a browser that exits before the tool connects, a
driver that dies, a page that is gone when the tool comes back to it).

Branches that cannot be reached without doubles: the headed
``_mask_headless_user_agent`` no-op needs a display; the "page closed
while being scanned" skip in ``_find_live_page`` and the ``except`` arms
of ``_live_tab_id``/``_disconnect_live`` need the browser or the page to
vanish between two CDP round trips; the localStorage restore failure
needs the page's origin to be unreachable at exactly that moment.
"""

# ruff: noqa: F811  (the `service` / `tool` fixtures are imported from
# test_web_use_tool_attach_stop_wave2 and re-exported for pytest's collector)
from __future__ import annotations

import asyncio
import contextlib
import errno
import functools
import os
import signal
import threading
import time
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, cast

import pytest

from kiss.agents.sorcar import web_stealth
from kiss.agents.sorcar import web_use_tool as wut
from kiss.agents.sorcar.web_use_tool import WebUseTool
from kiss.core.processes import process_identity
from kiss.core.tool_interrupt import ToolCallInterrupted
from kiss.server.browser_tab import BrowserTabService
from kiss.tests.agents.sorcar.test_web_devtools_tools import needs_cookie_persistence
from kiss.tests.agents.sorcar.test_web_use_sweep1030 import _UserChrome
from kiss.tests.agents.sorcar.test_web_use_tool import _wait_until_exited
from kiss.tests.agents.sorcar.test_web_use_tool_attach_stop_wave2 import (  # noqa: F401
    _events,
    _wait,
    require_playwright_chromium,
    service,
    tool,
)
from kiss.tests.conftest import IS_WINDOWS, posix_only
from kiss.tests.server._memory_printer import MemoryPrinter
from kiss.tests.server.pause import Pause, Pauses, logged, stop_once

SESSION_COOKIE = "sid=only-in-memory"
TAB_COOKIE = "tab=set-in-the-browser-tab"
PERSISTENT_COOKIE = "keep=on-disk"
SIGN_IN_COOKIE = "granted=by-the-sign-in"


class _Server(ThreadingHTTPServer):
    """The test site: what it was asked for, and its state, are its own, not shared.

    ``requests`` lists every path asked for; ``flip_served`` whether ``/flip``
    was served once; with ``drop`` set, every request is recorded and its
    connection closed with no answer (a site that went away).
    """

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.lock = threading.Lock()
        self.requests: list[str] = []
        self.flip_served = False
        self.drop = False

    @property
    def url(self) -> str:
        """The site's origin."""
        return f"http://127.0.0.1:{self.server_address[1]}"


@contextlib.contextmanager
def _serving() -> Iterator[_Server]:
    """Run a :class:`_Server` for the block."""
    httpd = _Server()
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        yield httpd
    finally:
        httpd.shutdown()
        httpd.server_close()


class _Handler(BaseHTTPRequestHandler):
    """``/login`` sets a session cookie, ``/tab-login`` another, ``/cookies``
    echoes them, ``/ua`` echoes the User-Agent, ``/form`` has a textbox
    and a ``target=_blank`` link, ``/flip`` is a page the first time and a
    redirect to the same server under the ``localhost`` origin afterwards,
    ``/handoff`` is a sign-in page whose Allow link leads to ``/callback``,
    which sets a persistent cookie; anything else is inert.  Every path
    asked for is recorded in the :class:`_Server`'s ``requests``."""

    def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        """Answer according to the path."""
        site = cast(_Server, self.server)
        with site.lock:
            site.requests.append(self.path)
            flipped = self.path == "/flip" and site.flip_served
            site.flip_served = site.flip_served or self.path == "/flip"
        if site.drop:
            self.close_connection = True
            return
        if flipped:
            port = self.headers.get("Host", "").rsplit(":", 1)[-1]
            self.send_response(302)
            self.send_header("Location", f"http://localhost:{port}/inert")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        body, cookie = "a page", ""
        if self.path == "/login":
            body, cookie = "logged in", f"{SESSION_COOKIE}; Path=/"
        elif self.path == "/tab-login":
            body, cookie = "tab logged in", f"{TAB_COOKIE}; Path=/"
        elif self.path == "/cookies":
            body = self.headers.get("Cookie", "(none)")
        elif self.path == "/ua":
            body = self.headers.get("User-Agent", "")
        elif self.path == "/form":
            body = (
                "<title>Form</title><input aria-label='Name' id='name'>"
                "<a href='/inert' target='_blank'>open</a>"
            )
        elif self.path == "/persist-login":
            body, cookie = "kept", f"{PERSISTENT_COOKIE}; Path=/; Max-Age=3600"
        elif self.path == "/logout":
            body, cookie = "logged out", "keep=; Path=/; Max-Age=0"
        elif self.path.startswith("/handoff"):
            body = "<title>Sign in</title><a href='/callback?code=1'>Allow</a>"
        elif self.path.startswith("/callback"):
            body, cookie = "<title>Connected</title>done", f"{SIGN_IN_COOKIE}; Path=/; Max-Age=3600"
        elif self.path == "/hang":
            body = (
                "<title>Hang</title><input id='h' autofocus>"
                "<script>document.getElementById('h').addEventListener('keydown',"
                " () => { while (true) {} });</script>"
            )
        elif self.path == "/hang-again":
            # Stopping the handler is not enough: the task it queued hangs too.
            body = (
                "<title>Hang</title><input id='h' autofocus>"
                "<script>document.getElementById('h').addEventListener('keydown',"
                " () => { setTimeout(() => { while (true) {} }, 0); while (true) {} });"
                "</script>"
            )
        elif self.path == "/hang-wheel":
            # The same on a wheel event, the whole of a scroll step: the stop of
            # the handler ends the tool's call, and the queued task hangs the page.
            body = (
                "<title>Hang</title><div id='w' style='height:3000px'>tall</div>"
                "<script>document.getElementById('w').addEventListener('wheel',"
                " () => { setTimeout(() => { while (true) {} }, 0); while (true) {} },"
                " {passive: false});</script>"
            )
        payload = body.encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        if cookie:
            self.send_header("Set-Cookie", cookie)
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - stdlib signature
        """Keep the test output quiet."""


@pytest.fixture
def httpd() -> Iterator[_Server]:
    with _serving() as site:
        yield site


@pytest.fixture
def server(httpd: _Server) -> str:
    return httpd.url


def _send(pid: int, pidfd: int | None, identity: str | None, sig: int) -> None:
    """Send *sig* to the process pinned as *pid*; one that is gone is fine.

    Through *pidfd* where the OS has them.  Elsewhere the pid is signalled
    only while it is still the process of *identity*
    (:func:`~kiss.core.processes.process_identity`, read when it was
    pinned): once that process is gone, its pid may be another's.
    """
    try:
        if pidfd is not None:
            signal.pidfd_send_signal(pidfd, sig)
        elif identity is not None and process_identity(pid) == identity:
            os.kill(pid, sig)
    except ProcessLookupError:
        pass


def _pidfd(pid: int) -> int | None:
    """Open a pidfd of the process *pid*; None where the OS has none.

    No ``os.pidfd_open``, or a kernel or a seccomp profile without the
    call (``ENOSYS``, ``EPERM``), as ``kiss.core.processes`` tells them.
    Any other failure is the test's to report and is raised: no
    descriptor left, no such process.
    """
    pidfd_open = getattr(os, "pidfd_open", None)
    if pidfd_open is None:
        return None
    try:
        pidfd: int = pidfd_open(pid)
    except OSError as exc:
        if exc.errno not in (errno.ENOSYS, errno.EPERM):
            raise
        return None
    return pidfd


def _kill_while_pinned(
    pinned: threading.Event, ending: threading.Lock, send: Callable[[int], None]
) -> None:
    """SIGKILL the process :func:`_frozen` pinned (*send*), unless its block has ended.

    A kill left for later (a callback of a loop, another thread) must not
    come after the block: the number of its pidfd may be another
    process's by then.  *ending* is held over the look at *pinned* and
    the signal, and by the end of the block while it clears *pinned*: a
    kill under way is sent before the pidfd is closed.
    """
    with ending:
        if pinned.is_set():
            send(signal.SIGKILL)


@contextlib.contextmanager
def _frozen(pid: int, rescue_after: float) -> Iterator[Callable[[], None]]:
    """Keep the browser process *pid* stopped (SIGSTOP) for the block; yield its SIGKILL.

    The process is pinned, by a pidfd where the OS has them
    (:func:`_pidfd`) and by its identity elsewhere (:func:`_send`), so
    no signal reaches a process that took the pid over once it exited:
    not the stop, not the kill the block may send (what is yielded; it
    does nothing once the block has ended, which waits for one under
    way), not the rescue.  The rescue is a timer that resumes the
    browser after *rescue_after* seconds should the block hang.  It is
    armed once the browser is stopped (one armed before could fire
    first, and rescue nothing) and, on exit, cancelled and joined before
    the browser is resumed (when it is still there) and the pidfd
    closed.  A failure to arm it resumes the browser too.
    """
    pidfd = _pidfd(pid)
    identity = process_identity(pid) if pidfd is None else None
    if pidfd is None and identity is None:
        pytest.skip("nothing here tells the browser from a later process with its pid")
    send = functools.partial(_send, pid, pidfd, identity)
    pinned = threading.Event()
    ending = threading.Lock()
    rescue = threading.Timer(rescue_after, send, (signal.SIGCONT,))
    rescue.daemon = True
    try:
        send(signal.SIGSTOP)
        rescue.start()
        pinned.set()
        yield functools.partial(_kill_while_pinned, pinned, ending, send)
    finally:
        with ending:
            pinned.clear()
        rescue.cancel()
        if rescue.ident is not None:
            rescue.join()  # a signal is all it sends: nothing to wait out
        send(signal.SIGCONT)
        if pidfd is not None:
            os.close(pidfd)


def _kill_under(
    transport: Any,
    is_request: Callable[[dict[str, Any]], bool],
    kill: Callable[[], None],
    requested: threading.Event,
    frame_locals: dict[str, Any],
) -> bool:
    """Pause matcher at a driver transport's ``send``: *kill* under the first *is_request*.

    The message is on its way into the pipe of *transport*'s driver (the
    service's own driver sends through the same code), on the thread
    that turns the tool's Playwright loop.  The kill is left to that
    loop's next turn: the transport has written the message by then and
    the call waits for its reply, so the driver takes the request before
    it can hear that the browser is gone.  A browser killed any earlier
    may be gone before the driver has the request, which the driver then
    refuses at once: not a browser that exits under a pending request.
    """
    if (
        frame_locals["self"] is transport
        and not requested.is_set()
        and is_request(frame_locals["message"])
    ):
        requested.set()
        asyncio.get_running_loop().call_soon(kill)
    return False


@contextlib.contextmanager
def _killed_under(
    tool: WebUseTool, is_request: Callable[[dict[str, Any]], bool], rescue_after: float
) -> Iterator[threading.Event]:
    """Stop the Browser tab's Chromium for the block and SIGKILL it under a request of *tool*.

    The request is the first message to *tool*'s driver that *is_request*
    takes (:func:`_kill_under`); the event yielded tells whether there
    was one.  A block that sends none leaves a stopped browser, which
    :func:`_frozen` resumes on exit, or after *rescue_after* seconds.
    """
    requested = threading.Event()
    transport = tool._playwright._impl_obj._connection._transport
    with _frozen(_daemon_browser_pid(tool), rescue_after) as kill:
        matching = functools.partial(_kill_under, transport, is_request, kill, requested)
        with Pause(type(transport).send.__code__, matching):
            yield requested


def _act_when_paused(pause: Pause, act: Callable[[], None], errors: list[BaseException]) -> None:
    """Run *act* once the tool is held at *pause*, then let the tool go on, whatever happened."""
    try:
        assert pause.paused.wait(30), "the tool never reached the pause"
        act()
    except BaseException as exc:  # handed to the test's thread
        errors.append(exc)
    finally:
        pause.release()


def _hold_at_entry(_locals: dict[str, Any]) -> bool:
    """Pause matcher: hold the first thread that enters."""
    return True


@contextlib.contextmanager
def _acting_while_held(code: Any, act: Callable[[], None]) -> Iterator[None]:
    """Run *act* on another thread while the tool's thread is held at the entry of *code*.

    The hold ends once *act* is done (or failed), and on any way out of the
    block; the worker is joined, its failure raised here, and the pause
    must have held the tool and been released, not expired.
    """
    errors: list[BaseException] = []
    with Pause(code, _hold_at_entry) as pause:
        worker = threading.Thread(target=_act_when_paused, args=(pause, act, errors), daemon=True)
        worker.start()
        try:
            yield
        finally:
            pause.release()
            worker.join(60)
    assert not worker.is_alive(), "the act while the tool was held never ended"
    if errors:
        raise errors[0]
    assert pause.paused.is_set() and not pause.expired


def _in_service(svc: BrowserTabService, tab_id: str, expression: str) -> Any:
    """Evaluate *expression* on the tab's page through the DAEMON's client."""
    rec = svc._pages[tab_id]
    assert svc._loop is not None
    return asyncio.run_coroutine_threadsafe(rec.page.evaluate(expression), svc._loop).result(10)


class _LatePort:
    """A profile that the browser's ``DevToolsActivePort`` reaches after the service looked for it.

    Two *matching* of :class:`Pause` that hold nobody and act on the
    service's own thread.  What the browser writes is taken back between
    two steps of the launch, so the profile is as it was before the
    launch (no file, or the one a previous browser left) when the
    service first looks at it, and is written again when the service
    looks for the second time: the order of a busy machine, where the
    thread of Chrome that writes the file runs late.
    """

    def __init__(self, port_file: Path, before: str | None) -> None:
        self._port_file = port_file
        self._before = before
        self.written = ""  # by the browser: empty until it is taken back
        self.looks = 0  # of the service at the file, since it was taken back

    def take_back(self, _frame_locals: dict[str, Any]) -> bool:
        """On ``_launch_context``, each time the service's loop resumes the launch."""
        if self.written:
            return False
        try:
            written = self._port_file.read_text()
            if written in ("", self._before):
                return False
            if self._before is None:
                self._port_file.unlink()
            else:
                self._port_file.write_text(self._before)
        except OSError:  # not written yet, or (Windows) not yet closed by the browser
            return False
        self.written = written
        return False

    def looked(self, _frame_locals: dict[str, Any]) -> bool:
        """On ``_cdp_url``: the file is there again when the service looks for the second time."""
        if self.written:
            self.looks += 1
            if self.looks == 2:
                self._port_file.write_text(self.written)
        return False


def test_show_browser_opens_the_page_in_a_focused_tab_on_every_surface(tool, service, server):
    """The headless page reopens as a Browser tab that every surface switches to,
    with its session cookie, and the tool keeps driving that same page."""
    svc, printer = service
    tool.go_to_url(f"{server}/login")
    tool.go_to_url(f"{server}/form")
    own_pid = tool._browser_pid
    assert own_pid is not None

    tree = tool.show_browser()

    # Announced to everyone, then focused on every surface (the agent wants
    # the user's attention): a broadcast focused event, no connId.
    focused = _events(printer, "openBrowserTab", focus=True)
    assert len(focused) == 1 and focused[0]["tabId"] == "" and "connId" not in focused[0]
    assert focused[0]["popup"] is False
    tab_id = focused[0]["tab_id"]
    assert tool._live and tool._live_tab == tab_id and tool._headless
    # The tool's own Chromium is gone; the daemon's browser is what it drives.
    assert tool._browser_pid is None
    assert tree.startswith("Page: Form") and f"{server}/form" in tree
    assert svc._pages[tab_id].page.url == f"{server}/form"

    # Every web tool now acts on the page the user sees.
    tool.type_text(1, "Ada")
    assert _in_service(svc, tab_id, "document.getElementById('name').value") == "Ada"
    shot_path = Path(svc._profile_dir).parent / "live.png"
    assert tool.screenshot(file_path=str(shot_path)).startswith("Screenshot saved")
    assert shot_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    # The headless session's cookie travelled into the tab's profile.
    tool.go_to_url(f"{server}/cookies")
    assert SESSION_COOKIE in tool.get_page_content(text_only=True)
    assert svc._pages[tab_id].page.url == f"{server}/cookies"
    _wait(lambda: _events(printer, "browserState", tab_id=tab_id, url=f"{server}/cookies"), "state")

    assert tool.show_browser() == "Browser is already visible."


@pytest.mark.parametrize(
    "left_behind",
    [None, "9\n/devtools/browser/of-a-browser-that-is-gone"],
    ids=["no-file", "a-previous-browsers-file"],
)
def test_show_browser_waits_for_the_browser_to_publish_its_endpoint(
    tool, service, server, left_behind
):
    """A browser that writes its ``DevToolsActivePort`` late is attached to all the same.

    Until then the profile holds no file, or the one a previous browser
    left (Chrome does not remove it when it exits): the launch waits
    for this browser's, where the tool was told "No such file" for the
    one and sent to the endpoint of the browser that is gone for the
    other.
    """
    svc, _printer = service
    port_file = svc._profile_dir / "DevToolsActivePort"
    if left_behind is not None:
        port_file.parent.mkdir(parents=True)
        port_file.write_text(left_behind)
    late = _LatePort(port_file, left_behind)
    with Pauses(
        Pause(BrowserTabService._launch_context.__code__, late.take_back),
        Pause(BrowserTabService._cdp_url.__code__, late.looked),
    ):
        tool.show_browser()

    assert tool._live and tool._live_tab in svc._pages
    assert late.looks >= 2, "the service never looked at the profile before the browser's file came"
    assert tool.go_to_url(f"{server}/form").startswith("Page: Form")
    assert svc._pages[tool._live_tab].page.url == f"{server}/form"


def test_a_browser_that_publishes_no_endpoint_still_shows_the_users_tab(service, server, caplog):
    """The launch waits ``_PORT_FILE_TIMEOUT`` for the file and goes on: only agents need it."""
    svc, printer = service
    late = _LatePort(svc._profile_dir / "DevToolsActivePort", None)
    with Pause(BrowserTabService._launch_context.__code__, late.take_back):
        svc.open(f"{server}/inert", "user")
        _wait(lambda: _events(printer, "openBrowserTab"), "the user's tab", timeout=60)

    assert late.written and not (svc._profile_dir / "DevToolsActivePort").exists()
    assert "the browser published no DevTools endpoint" in caplog.text


def test_user_closing_the_tab_gets_a_fresh_tab_on_the_next_call(tool, service, server):
    """A tab the user closed is replaced, over the same connection, on the next call."""
    svc, printer = service
    svc.open(f"{server}/inert", "user")  # the user's own tab keeps the browser running
    _wait(lambda: _events(printer, "openBrowserTab"), "user tab")
    tool.show_browser()
    first = tool._live_tab
    connection = tool._browser
    svc.close(first)
    _wait(lambda: _events(printer, "closeBrowserTab", tab_id=first), "closeBrowserTab")
    assert not tool._is_alive()

    tree = tool.go_to_url(f"{server}/inert")
    assert tree.startswith("Page:")
    assert tool._live_tab != first and tool._live_tab in svc._pages
    assert tool._browser is connection


def test_browser_exit_after_the_last_tab_closes_is_survived(tool, service, server):
    """Closing the agent's only tab exits the daemon browser; the next call
    relaunches it and reconnects (the old connection is dead)."""
    svc, printer = service
    tool.show_browser()
    first = tool._live_tab
    connection = tool._browser
    svc.close(first)
    _wait(lambda: _events(printer, "closeBrowserTab", tab_id=first), "closeBrowserTab")
    _wait(lambda: svc._context is None, "browser exited")

    assert tool.go_to_url(f"{server}/inert").startswith("Page:")
    assert tool._live_tab in svc._pages and tool._browser is not connection


def test_back_to_headless_closes_the_tab_and_carries_cookies_back(tool, service, server):
    """``show_browser(False)`` closes the agent's tab everywhere and continues
    headless on the same page, with the cookies set while in the tab."""
    svc, printer = service
    tool.go_to_url(f"{server}/inert")
    tool.show_browser()
    tab_id = tool._live_tab
    tool.go_to_url(f"{server}/tab-login")  # "the user logged in" while watching

    tree = tool.show_browser(visible=False)

    assert tree.startswith("Page:") and tool._page.url == f"{server}/tab-login"
    assert not tool._live and tool._live_tab is None and tool._headless
    assert tool._browser_pid is not None  # the tool's own Chromium again
    _wait(lambda: _events(printer, "closeBrowserTab", tab_id=tab_id), "closeBrowserTab")
    assert tab_id not in svc._pages
    tool.go_to_url(f"{server}/cookies")
    assert TAB_COOKIE in tool.get_page_content(text_only=True)
    assert tool.show_browser(visible=False) == "Browser is already headless."


def test_task_end_leaves_the_tab_open_for_the_user(tool, service, server):
    """``close()`` (end of a task) only disconnects: the page stays on every surface."""
    svc, printer = service
    tool.go_to_url(f"{server}/inert")
    tool.show_browser()
    tab_id = tool._live_tab

    assert tool.close() == "Browser closed."

    assert tool._browser is None and tool._page is None and tool._live_tab is None
    assert tab_id in svc._pages and not svc._pages[tab_id].page.is_closed()
    assert not _events(printer, "closeBrowserTab", tab_id=tab_id)
    # Cookies live in the tab's persistent profile, not in the tool.
    assert _in_service(svc, tab_id, "location.href") == f"{server}/inert"


def test_close_browser_closes_the_tab_and_the_next_call_reopens_one(tool, service, server):
    """The explicit ``close_browser`` tool closes the agent's tab everywhere;
    browsing stays in the Browser tab afterwards."""
    svc, printer = service
    tool.show_browser()
    tab_id = tool._live_tab

    assert tool.close_browser().startswith("Browser closed.")

    _wait(lambda: _events(printer, "closeBrowserTab", tab_id=tab_id), "closeBrowserTab")
    assert tool._live and tool._live_tab is None and tool._browser is None
    tool.go_to_url(f"{server}/inert")
    assert tool._live_tab is not None and tool._live_tab != tab_id
    assert tool._live_tab in svc._pages


def _kill_agent_driver(tool: WebUseTool) -> None:
    """SIGKILL the Node driver behind the agent's own Playwright client (a crash).

    Returns once the driver has exited (a kill is delivered asynchronously).
    """
    pid = tool._playwright._impl_obj._connection._transport._proc.pid
    os.kill(pid, signal.SIGKILL)
    _wait_until_exited(pid)


@posix_only("SIGKILL of the driver process")
@pytest.mark.timeout(120)
def test_agent_driver_death_while_idle_is_survived_in_the_tab(tool, service, server):
    """The agent's Playwright driver dying between calls (a driver crash) is
    noticed by the next call's liveness probe; the tool drops the driver, closes
    the tab it can no longer drive and opens a fresh one over a fresh driver
    instead of hanging on the dead one."""
    svc, printer = service
    svc.open(f"{server}/inert", "user")  # the user's own tab keeps the browser running
    _wait(lambda: _events(printer, "openBrowserTab"), "user tab")
    tool.show_browser()
    first = tool._live_tab
    old_playwright = tool._playwright
    _kill_agent_driver(tool)

    assert not tool._is_alive()
    tree = tool.go_to_url(f"{server}/inert")
    assert tree.startswith("Page:"), tree
    assert tool._playwright is not old_playwright
    assert tool._live and tool._live_tab != first and tool._live_tab in svc._pages
    _wait(lambda: _events(printer, "closeBrowserTab", tab_id=first), "closeBrowserTab")
    assert first not in svc._pages


@posix_only("SIGKILL of the driver process")
@pytest.mark.timeout(120)
def test_close_browser_after_agent_driver_death_closes_the_tab(tool, service, server):
    """``close_browser`` after the agent's driver died still closes the agent's
    tab everywhere (through the daemon's service, the only way left) and
    returns; browsing stays in the Browser tab afterwards."""
    svc, printer = service
    svc.open(f"{server}/inert", "user")
    _wait(lambda: _events(printer, "openBrowserTab"), "user tab")
    tool.show_browser()
    tab_id = tool._live_tab
    _kill_agent_driver(tool)

    started = time.monotonic()
    assert tool.close_browser().startswith("Browser closed.")
    assert time.monotonic() - started < 30
    _wait(lambda: _events(printer, "closeBrowserTab", tab_id=tab_id), "closeBrowserTab")
    assert tool._live and tool._live_tab is None and tool._browser is None
    assert tool._playwright is None
    tool.go_to_url(f"{server}/inert")
    assert tool._live_tab is not None and tool._live_tab != tab_id
    assert tool._live_tab in svc._pages


def test_service_shutdown_while_attached_is_reported_and_recoverable(tool, service, server):
    """The daemon browser exiting (the service shut down) drops the connection;
    the tool reports the error and ``show_browser(False)`` goes back to headless."""
    svc, _printer = service
    tool.show_browser()
    svc.shutdown()
    assert not tool._is_alive()

    err = tool.go_to_url(f"{server}/inert")
    assert err.startswith("Error") and "shut down" in err
    tree = tool.show_browser(visible=False)
    assert tree == "Browser is now headless." and tool._is_alive() and not tool._live


def test_show_browser_reports_an_unavailable_service_and_stays_usable(tmp_path, service, server):
    """When the Browser tab cannot be opened the tool says so and keeps browsing headless."""
    svc, _printer = service
    svc.shutdown()
    web = WebUseTool(user_data_dir=str(tmp_path / "p"), live_browser=svc)
    try:
        web.go_to_url(f"{server}/inert")
        err = web.show_browser()
        assert err.startswith("Error making the browser visible:") and "shut down" in err
        assert not web._live and web._headless
        assert web.go_to_url(f"{server}/inert").startswith("Page:")
    finally:
        web.close()


def test_show_browser_without_a_page_reports_the_tab(tool, service):
    """Switching before any navigation opens a blank tab and says where the browser is."""
    svc, _printer = service
    assert tool.show_browser() == "Browser is now visible in the Browser tab."
    assert tool._is_alive() and tool._live_tab in svc._pages


def test_find_live_page_gives_up_on_an_unknown_target(tool, service, monkeypatch):
    """A target id no page carries is reported after the deadline (rescans in between)."""
    tool.show_browser()
    monkeypatch.setattr(wut, "_LIVE_PAGE_TIMEOUT", 0.5)
    with pytest.raises(RuntimeError, match="did not show up"):
        tool._find_live_page("no-such-target")


@posix_only("the browser is frozen with SIGSTOP")
def test_find_live_page_gives_up_at_its_deadline_whatever_the_tabs_of_a_silent_browser(
    tool, service, monkeypatch
):
    """A browser that answers for none of its tabs is waited for once, not once per tab.

    The deadline was looked at after a whole scan, and each tab of a
    browser that does not answer takes the scan a CDP timeout: with four
    tabs the 0.5 s search took twelve seconds.  Looked at before each
    tab only, it left the tab asked last its whole CDP timeout: the
    0.5 s search took three seconds.
    """
    svc, _printer = service
    tool.show_browser()
    for _ in range(3):
        tool._find_live_page(svc.open_for_agent().target_id)
    monkeypatch.setattr(wut, "_LIVE_PAGE_TIMEOUT", 0.5)
    with _frozen(_daemon_browser_pid(tool), rescue_after=60):
        started = time.monotonic()
        with pytest.raises(RuntimeError, match="did not show up"):
            tool._find_live_page("no-such-target")
        elapsed = time.monotonic() - started
    assert elapsed < wut._CDP_CALL_TIMEOUT_SECS, f"the search took {elapsed:.1f}s"


def test_tab_browser_hides_its_headless_user_agent(tool, service, server):
    """The daemon's browser (headless on a server) must not announce ``HeadlessChrome``
    to sites, or the user would meet bot challenges in every streamed tab."""
    svc, _printer = service
    tool.show_browser()
    tool.go_to_url(f"{server}/ua")
    assert "HeadlessChrome" not in tool.get_page_content(text_only=True)
    assert "HeadlessChrome" not in _in_service(svc, tool._live_tab, "navigator.userAgent")


def test_agent_tab_cdp_url_points_at_the_browser(service):
    """``open_for_agent`` returns the DevTools endpoint recorded by the browser."""
    svc, printer = service
    tab = svc.open_for_agent()
    assert tab.tab_id in svc._pages and tab.target_id
    assert tab.cdp_url.startswith("ws://127.0.0.1:") and "/devtools/browser/" in tab.cdp_url
    assert _events(printer, "openBrowserTab", tab_id=tab.tab_id, focus=True)
    assert svc.tab_for_target(tab.target_id) == tab.tab_id
    assert svc.tab_for_target("no-such-target") is None
    svc.interrupt("browser__999")  # unknown tab: a no-op, never an error
    # A responsive page just keeps running: the whole recovery, run to its end, closes nothing.
    asyncio.run_coroutine_threadsafe(svc._interrupt(tab.tab_id), svc._loop).result(30)
    assert not svc._pages[tab.tab_id].page.is_closed()
    assert _in_service(svc, tab.tab_id, "1 + 1") == 2
    # The path names the browser instance: a relaunch gets another.
    svc.close(tab.tab_id)
    _wait(lambda: svc._context is None, "browser exited")
    assert svc.open_for_agent().cdp_url != tab.cdp_url


def test_agent_hands_its_live_browser_to_the_web_tool(service):
    """The ``show_browser`` tool the agent registers reaches the daemon's service
    (``run(live_browser=...)`` stores it; ``_get_tools`` passes it on)."""
    from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent

    svc, printer = service
    agent = ChatSorcarAgent("live-browser-wiring-test")
    agent._live_browser = svc  # what run(live_browser=svc) records
    try:
        tools = {t.__name__: t for t in agent._get_tools()}
        assert tools["show_browser"]() == "Browser is now visible in the Browser tab."
        assert _events(printer, "openBrowserTab", focus=True)
        assert agent.web_use_tool is not None and agent.web_use_tool._live_tab in svc._pages
    finally:
        if agent.web_use_tool is not None:
            agent.web_use_tool.close()


def test_browser_that_cannot_launch_is_reported_by_show_browser(
    tmp_path, service, server, monkeypatch
):
    """A launch failure surfaces as the tool's error and browsing continues headless."""
    svc, printer = service
    # A "browser" that exits at once.  Windows takes no script for a program (the
    # variable is passed over for the machine's default browser, which launches):
    # there the stand-in is ``whoami``, which refuses Chromium's switches.
    if IS_WINDOWS:
        fake = Path(os.environ["SystemRoot"], "System32", "whoami.exe")
    else:
        fake = tmp_path / "not-a-browser"
        fake.write_text("#!/bin/sh\nexit 0\n")
        fake.chmod(0o755)
    monkeypatch.setenv("KISS_BROWSER", str(fake))
    monkeypatch.setenv("KISS_HEADLESS", "1")
    web = WebUseTool(user_data_dir=str(tmp_path / "p"), live_browser=svc)
    try:
        web.go_to_url(f"{server}/inert")
        # The tab service falls back to Playwright's bundled Chromium when
        # KISS_BROWSER cannot start; hide it from the service's driver (started
        # by show_browser) so the launch fails for good.  The tool's own driver
        # already runs and keeps browsing headless on the real one.
        monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(tmp_path / "no-browsers"))
        err = web.show_browser()
        assert err.startswith("Error making the browser visible: Cannot open a Browser tab:")
        assert not web._live and not _events(printer, "openBrowserTab")
        assert web.go_to_url(f"{server}/inert").startswith("Page:")
    finally:
        web.close()


def test_following_a_popup_moves_tab_ownership(tool, service, server):
    """After following a ``target=_blank`` link the popup is the tool's page:
    ``close_browser`` closes THAT tab, and a user closing it is noticed."""
    svc, printer = service
    tool.show_browser()
    first = tool._live_tab
    tool.go_to_url(f"{server}/form")
    tool.click(2)
    _wait(lambda: tool._page.url == f"{server}/inert", "popup adopted")
    # The popup is a real tab on every surface too, once the service attached it.
    popup = _wait(lambda: svc.tab_for_target(tool._live_target), "popup registered")
    assert popup != first and len(svc._pages) == 2
    assert tool._live_tab_id() == popup  # what the hang watchdog would interrupt

    tool.close_browser()

    _wait(lambda: _events(printer, "closeBrowserTab", tab_id=popup), "popup closed")
    assert first in svc._pages and not svc._pages[first].page.is_closed()


@posix_only("SIGKILL of the driver process")
@pytest.mark.timeout(120)
def test_followed_popup_is_closed_even_after_the_driver_died(tool, service, server):
    """A followed popup's target id is read when it is adopted, so ``close_browser``
    after the agent's driver died right after the click still closes THAT tab
    (the daemon maps the target id to the tab without the dead driver)."""
    svc, printer = service
    tool.show_browser()
    first = tool._live_tab
    tool.go_to_url(f"{server}/form")
    tool.click(2)
    _wait(lambda: tool._page.url == f"{server}/inert", "popup adopted")
    assert tool._live_target is not None
    _kill_agent_driver(tool)

    # No wait for the daemon to register the popup: the cleanup itself
    # waits (bounded) for the target id to map to a tab.
    tool.close_browser()

    closed = _wait(
        lambda: [e for e in _events(printer, "closeBrowserTab") if e.get("tab_id") != first],
        "popup closed",
    )
    assert len(closed) == 1
    assert tool._playwright is None and tool._live_tab is None
    assert first in svc._pages and not svc._pages[first].page.is_closed()


def _crash_tab(service: Any, tab_id: str) -> None:
    """Crash the renderer of the Browser tab *tab_id*; return once its browser has reported it.

    ``chrome://crash`` fails the navigation at once (the ``browserError``), and
    the browser reports the crash later: Chrome after a fraction of a second,
    Microsoft Edge (the default browser of a Windows machine) after more than
    five.  Until it has, the tab is one that does not answer, which the tool's
    probe counts as alive.
    """
    svc, printer = service
    assert svc._loop is not None
    crash = svc._pages[tab_id].page.wait_for_event("crash", timeout=60_000)
    crashed = asyncio.run_coroutine_threadsafe(crash, svc._loop)
    svc.navigate(tab_id, "go", "chrome://crash")
    _wait(lambda: _events(printer, "browserError", tab_id=tab_id), "navigation failed")
    crashed.result(60)


def _follow_popup_and_crash_it(tool: WebUseTool, service: Any, server: str) -> tuple[str, str]:
    """Follow ``/form``'s popup and crash it before its tab id was looked up.

    Returns:
        The tab ids of the page the tool opened and of the crashed popup.
    """
    svc = service[0]
    tool.show_browser()
    first = tool._live_tab
    assert first is not None
    tool.go_to_url(f"{server}/form")
    tool.click(2)
    _wait(lambda: tool._page.url == f"{server}/inert", "popup adopted")
    popup = _wait(lambda: svc.tab_for_target(tool._live_target), "popup registered")
    _crash_tab(service, popup)
    assert not tool._is_alive()
    # Only the next call's liveness probe would have looked the tab id up.
    assert tool._page is None and tool._live_tab is None and tool._live_target is not None
    return first, popup


def test_a_followed_popup_that_crashed_is_closed_on_leaving_and_on_reattach(tool, service, server):
    """A popup followed and crashed before any other call has no tab id yet,
    only the target id read when it was adopted: the daemon maps that to the
    tab without a page.  The crashed tab used to stay open on every surface."""
    svc, printer = service
    first, popup = _follow_popup_and_crash_it(tool, service, server)
    tool.close_browser()
    _wait(lambda: _events(printer, "closeBrowserTab", tab_id=popup), "crashed popup closed")
    assert first in svc._pages and not svc._pages[first].page.is_closed()

    first, popup = _follow_popup_and_crash_it(tool, service, server)
    assert tool.go_to_url(f"{server}/inert").startswith("Page:")
    _wait(lambda: popup not in svc._pages, "crashed popup closed for the new tab")
    assert first in svc._pages and tool._live_tab in svc._pages


def _crash_as_asked_about(
    svc: BrowserTabService, tab_id: str, page: Any, crashed: threading.Event, args: dict[str, Any]
) -> bool:
    """Pause matcher: crash *page*, the Browser tab *tab_id*, once, and tell its listeners."""
    if args["page"] is page and not crashed.is_set():
        crashed.set()
        with page.expect_event("crash"):
            svc.navigate(tab_id, "go", "chrome://crash")
    return False


def test_a_tab_that_crashes_while_the_tool_switches_to_it_is_not_its_page(tool, service, server):
    """A tab whose renderer crashes as the tool adopts it is refused: the tool stays where it was.

    The crash handler acted on the tool's page alone, which the tab
    became only after the browser had been asked about it: a crash on
    the way went unheard, and every later call was made on a page that
    answers nothing.  Refused, it took the page the tool was on with
    it: the next call went on in another tab or browser.
    """
    svc, _printer = service
    tool.show_browser()
    first = tool._page
    tool.go_to_url(f"{server}/form")
    tool.click(2)
    _wait(lambda: tool._page.url == f"{server}/inert", "popup adopted")
    popup = tool._page
    tab_id = _wait(lambda: svc.tab_for_target(tool._live_target), "popup registered")
    pages = tool._context.pages
    assert tool.go_to_url(f"tab:{pages.index(first)}").startswith("Page: Form")
    crashed = threading.Event()
    crash = functools.partial(_crash_as_asked_about, svc, tab_id, popup, crashed)
    with Pause(WebUseTool._target_id.__code__, crash):
        reply = tool.go_to_url(f"tab:{pages.index(popup)}")
    assert crashed.is_set()
    assert reply == f"Error navigating to tab:{pages.index(popup)}: The tab crashed."
    assert tool._page is first and tool.get_page_content().startswith("Page: Form")


def _crash_only_tab_as_first_asked_about(
    svc: BrowserTabService, crashed: threading.Event, args: dict[str, Any]
) -> bool:
    """Pause matcher: crash the service's only tab, once, as the tool asks which page it is."""
    if not crashed.is_set():
        ((tab_id, rec),) = svc._pages.items()
        page = args["page"]
        info = page.context.new_cdp_session(page).send("Target.getTargetInfo")
        if info["targetInfo"]["targetId"] == rec.target_id:
            crashed.set()
            with page.expect_event("crash"):
                svc.navigate(tab_id, "go", "chrome://crash")
    return False


def test_a_tab_that_crashes_while_the_tool_looks_for_it_is_not_picked_up(tool, service, server):
    """A new tab whose renderer crashes while the tool looks for its page is closed, not adopted.

    The crash handler was armed when the page was adopted, after the
    search had asked the browser which page it is: the browser names a
    crashed page all the same, the crash went unheard, and the switch
    was announced on a page that answers nothing.
    """
    svc, _printer = service
    crashed = threading.Event()
    crash = functools.partial(_crash_only_tab_as_first_asked_about, svc, crashed)
    with Pause(WebUseTool._target_id.__code__, crash):
        reply = tool.show_browser()
    assert crashed.is_set() and reply.endswith(": The tab crashed.")
    _wait(lambda: not svc._pages, "crashed tab closed")
    assert tool.go_to_url(f"{server}/inert").startswith("Page:")


def test_a_tab_that_crashed_in_the_background_is_not_the_one_to_go_on_in(tmp_path, server):
    """With the tool's tab closed, browsing goes on in a fresh page, not in a crashed tab.

    The newest tab still open was taken, crashed or not: its crash, in
    the background, had been heard and forgotten.
    """
    require_playwright_chromium()
    tool = WebUseTool(user_data_dir=str(tmp_path / "profile"))
    try:
        tool.go_to_url(f"{server}/form")
        crashed = tool._context.new_page()
        assert tool.go_to_url("tab:1").startswith("Page:")
        assert tool.go_to_url("tab:0").startswith("Page: Form")
        with crashed.expect_event("crash"), pytest.raises(web_stealth.playwright_api().Error):
            crashed.goto("chrome://crash")
        tool._page.close()
        assert tool.go_to_url(f"{server}/inert").startswith("Page:")
        assert tool._page is not crashed
    finally:
        tool.close()


def test_user_navigation_in_the_tab_is_what_comes_back_headless(tool, service, server):
    """The page the USER navigated to in the tab (not the tool's last ``go_to_url``)
    is the one reopened headless."""
    svc, printer = service
    tool.go_to_url(f"{server}/inert")
    tool.show_browser()
    tab_id = tool._live_tab
    svc.navigate(tab_id, "go", f"{server}/form")
    _wait(lambda: _events(printer, "browserState", tab_id=tab_id, title="Form"), "user nav")

    tree = tool.show_browser(visible=False)

    assert tree.startswith("Page: Form") and tool._page.url == f"{server}/form"


def test_local_storage_of_the_page_travels_both_ways(tool, service, server):
    """Token-based logins live in localStorage; the page origin's entries move
    into the tab and back, following the latest state each way."""
    svc, _printer = service
    tool.go_to_url(f"{server}/inert")
    tool._page.evaluate("localStorage.setItem('token', 'agent-login')")

    tool.show_browser()
    assert _in_service(svc, tool._live_tab, "localStorage.getItem('token')") == "agent-login"
    _in_service(svc, tool._live_tab, "localStorage.setItem('token', 'user-login')")

    tool.show_browser(visible=False)
    assert tool._page.evaluate("localStorage.getItem('token')") == "user-login"


def test_a_cookie_deleted_while_live_does_not_come_back_headless(tool, service, server):
    """A persistent cookie carried into the tab and deleted there (logout) must
    not be resurrected from the headless profile's disk copy; the tab's other
    cookies are untouched."""
    svc, _printer = service
    tool.go_to_url(f"{server}/persist-login")
    tool.show_browser()
    tool.go_to_url(f"{server}/tab-login")  # a cookie of the tab's own
    tool.go_to_url(f"{server}/logout")
    tool.go_to_url(f"{server}/cookies")
    assert PERSISTENT_COOKIE not in tool.get_page_content(text_only=True)

    tool.show_browser(visible=False)
    tool.go_to_url(f"{server}/cookies")
    served = tool.get_page_content(text_only=True)
    assert PERSISTENT_COOKIE not in served and TAB_COOKIE in served
    # Back in the tab: the cookie stays gone there too, its own cookie remains.
    tool.show_browser()
    tool.go_to_url(f"{server}/cookies")
    served = tool.get_page_content(text_only=True)
    assert PERSISTENT_COOKIE not in served and TAB_COOKIE in served


@pytest.mark.timeout(180)
def test_hung_input_in_the_tab_is_interrupted_without_touching_the_browser(
    tool, service, server
):
    """A key handler spinning forever must not wedge the tool: the daemon stops
    the script (or closes just that tab); the user's browser keeps running.
    A key press that hung nothing comes back just as well, so the key is seen
    to go to the input whose handler spins, and the tool to have that tab's
    script stopped."""
    svc, _printer = service
    tool.show_browser()
    tab_id = tool._live_tab
    assert tool.go_to_url(f"{server}/hang").startswith("Page: Hang")
    assert tool._page.evaluate("document.activeElement.id") == "h", "the key would spin nothing"
    interrupts: list[dict[str, Any]] = []
    started = time.monotonic()
    with Pause(BrowserTabService.interrupt.__code__, functools.partial(logged, interrupts)):
        result = tool.press_key("a")
    assert time.monotonic() - started < wut._INPUT_WATCHDOG_SECS + 20
    assert [call["tab_id"] for call in interrupts] == [tab_id], "the key press did not hang"
    assert result.startswith(("Page: Hang", "Error pressing key 'a'")), result
    assert svc._context is not None
    assert tool.go_to_url(f"{server}/inert").startswith("Page:")


@pytest.mark.timeout(180)
def test_page_that_stays_wedged_after_interrupt_is_closed_alone(tool, service, server):
    """When stopping the script does not free the page, only that tab is closed;
    the user's other tab and the browser survive, and the tool recovers."""
    svc, printer = service
    svc.open(f"{server}/inert", "user")
    _wait(lambda: _events(printer, "openBrowserTab"), "user tab")
    tool.show_browser()
    tab_id = tool._live_tab
    assert tool.go_to_url(f"{server}/hang-again").startswith("Page: Hang")
    started = time.monotonic()
    result = tool.press_key("a")
    assert time.monotonic() - started < wut._INPUT_WATCHDOG_SECS + 30
    # Whether the interrupt frees the key press (so the tool finds the page
    # still wedged and has its tab closed) or the service's close does, the
    # lost page is reported, never swapped for a fresh blank tab that makes
    # the press look successful.
    assert result.startswith("Error pressing key 'a'"), result
    _wait(lambda: _events(printer, "closeBrowserTab", tab_id=tab_id), "hung tab closed")
    assert svc._context is not None and len(svc._pages) == 1
    assert tool.go_to_url(f"{server}/inert").startswith("Page:")


@pytest.mark.timeout(180)
def test_page_wedged_again_once_its_stopped_call_is_back_is_closed_alone(tool, service, server):
    """The stop of a hung wheel handler ends the tool's scroll step at once, and the task
    that handler had queued then hangs the page for good.  The service leaves a page alone
    once the hung call has ended (what keeps it busy may be the next call's script), so the
    wedged tab stayed open: the key press of the test above came back first in one run out
    of five.  The tool, whose next call has not begun, asks the page itself and has only
    that tab closed; the user's other tab and the browser survive, and the tool recovers."""
    svc, printer = service
    svc.open(f"{server}/inert", "user")
    _wait(lambda: _events(printer, "openBrowserTab"), "user tab")
    tool.show_browser()
    tab_id = tool._live_tab
    assert tool.go_to_url(f"{server}/hang-wheel").startswith("Page: Hang")
    result = tool.scroll("down", 1)
    assert result.startswith("Error scrolling down: The page stayed unresponsive"), result
    _wait(lambda: _events(printer, "closeBrowserTab", tab_id=tab_id), "hung tab closed")
    assert svc._context is not None and len(svc._pages) == 1
    assert tool.go_to_url(f"{server}/inert").startswith("Page:")


async def _hold_lock(lock: asyncio.Lock, held: threading.Event, release: threading.Event) -> None:
    """Hold *lock* on its loop from *held* until *release* is set (a minute at most)."""
    async with lock:
        held.set()
        deadline = time.monotonic() + 60
        while not release.is_set() and time.monotonic() < deadline:
            await asyncio.sleep(0.02)


def _set_at_entry(event: threading.Event, _locals: dict[str, Any]) -> bool:
    """Pause matcher: set *event* as a thread enters, and let it run on."""
    event.set()
    return False


@pytest.mark.timeout(180)
def test_tab_left_wedged_is_given_up_before_its_close_is_carried_out(tool, service, server):
    """The service closes a tab on its own loop, once the tool's call has returned: a close
    that waits its turn there (here the lock a tab being opened holds is taken) is carried
    out while the tool's next call runs.  The tool gives the wedged tab up as it asks for
    the close, so that next call opens a fresh tab, which the late close does not take."""
    svc, printer = service
    tool.show_browser()
    tab_id = tool._live_tab
    assert tool.go_to_url(f"{server}/hang-wheel").startswith("Page: Hang")
    held, release = threading.Event(), threading.Event()
    holder = asyncio.run_coroutine_threadsafe(
        _hold_lock(svc._launch_lock, held, release), svc._loop
    )
    try:
        assert held.wait(10), "the lock was not taken"
        result = tool.scroll("down", 1)
        assert result.startswith("Error scrolling down: The page stayed unresponsive"), result
        assert not _events(printer, "closeBrowserTab", tab_id=tab_id), "the close did not wait"
        assert (tool._live_tab, tool._page) == (None, None), "the tool kept the tab being closed"
        # The late close is carried out once the next call is on its way to a fresh tab.
        with Pause(WebUseTool._attach_live.__code__, functools.partial(_set_at_entry, release)):
            assert tool.go_to_url(f"{server}/inert").startswith("Page:")
        assert release.is_set(), "the next call did not attach a tab"
    finally:
        release.set()
        holder.result(70)
    _wait(lambda: _events(printer, "closeBrowserTab", tab_id=tab_id), "hung tab closed")
    assert tool.get_page_content().startswith("Page:")
    assert tool._live_tab_id() not in (None, tab_id)
    assert tool._page is not None and not tool._page.is_closed()


def test_local_storage_is_not_written_to_a_redirect_destination(tool, service, server):
    """A token set on one origin must not be handed to the origin a redirect lands on."""
    svc, _printer = service
    tool.go_to_url(f"{server}/flip")  # served once; reopening it redirects to localhost
    tool._page.evaluate("localStorage.setItem('token', 'SECRET')")

    tree = tool.show_browser()

    assert tool._page.url.startswith("http://localhost:")
    assert tree.startswith("Page:")
    assert _in_service(svc, tool._live_tab, "localStorage.getItem('token')") is None

    # The skipped write is not a transfer: back on the original origin the
    # token's absence in the tab must not delete it from the headless profile.
    tool.go_to_url(f"{server}/inert")
    tool.show_browser(visible=False)
    assert tool._page.evaluate("localStorage.getItem('token')") == "SECRET"


def test_local_storage_removed_while_live_stays_removed(tool, service, server):
    """A logout that deletes a localStorage key in the tab survives the switch back."""
    svc, _printer = service
    tool.go_to_url(f"{server}/inert")
    tool._page.evaluate("localStorage.setItem('token', 'original-login')")
    tool.show_browser()
    assert _in_service(svc, tool._live_tab, "localStorage.getItem('token')") == "original-login"
    _in_service(svc, tool._live_tab, "localStorage.removeItem('token')")

    tool.show_browser(visible=False)

    assert tool._page.evaluate("localStorage.getItem('token')") is None


@needs_cookie_persistence
def test_switching_after_the_page_was_closed_deletes_nothing(tool, service, server):
    """``close_browser`` then ``show_browser(False)`` has no session to capture;
    that must not be mistaken for "every carried cookie was deleted"."""
    tool.go_to_url(f"{server}/persist-login")
    tool.show_browser()
    tool.close_browser()

    assert tool.show_browser(visible=False) == "Browser is now headless."

    tool.go_to_url(f"{server}/cookies")
    assert PERSISTENT_COOKIE in tool.get_page_content(text_only=True)


def _daemon_browser_pid(tool: WebUseTool) -> int:
    """The OS pid of the Browser tab's Chromium, over the tool's own connection."""
    cdp = tool._browser.new_browser_cdp_session()
    try:
        info = cdp.send("SystemInfo.getProcessInfo")
    finally:
        cdp.detach()
    return next(int(p["id"]) for p in info["processInfo"] if p["type"] == "browser")


def _is_liveness_probe(message: dict[str, Any]) -> bool:
    """Whether the driver *message* is the page read of ``WebUseTool._is_alive``."""
    probe: bool = (
        message["method"] == "evaluateExpression" and message["params"]["expression"] == "1"
    )
    return probe


@posix_only("the browser is frozen with SIGSTOP")
def test_liveness_probe_of_a_browser_that_does_not_answer_is_bounded(tool, service, server):
    """``_is_alive`` comes back on its own while the browser is not answering
    (stopped here; shutting down on a loaded machine in the wild).  The old
    probe waited for the browser's reply, so it waited until the browser
    answered again, forever on one that exited under it."""
    tool.show_browser()
    tool.go_to_url(f"{server}/inert")
    with _frozen(_daemon_browser_pid(tool), rescue_after=40):
        started = time.monotonic()
        alive = tool._is_alive()
        elapsed = time.monotonic() - started
    assert alive, "a browser that is merely slow is alive"
    assert elapsed < 30, f"the probe waited {elapsed:.0f}s for the browser"
    assert tool.go_to_url(f"{server}/inert").startswith("Page:")


@posix_only("the browser is frozen with SIGSTOP")
def test_leaving_a_browser_that_does_not_answer_is_bounded(tool, service, server):
    """``show_browser(False)`` on a tab whose browser stopped answering comes
    back on its own: the cookie read, the tab close and the disconnect are
    bounded like the liveness probe, and a jar that could not be read is
    not an empty one, so the cookie carried in earlier is still there
    headless."""
    tool.go_to_url(f"{server}/persist-login")
    tool.show_browser()
    tool.go_to_url(f"{server}/inert")
    assert [c["name"] for c in tool._carried_cookies] == [PERSISTENT_COOKIE.split("=")[0]]
    # Resumed, it may exit at once (its last tab was closed): then nothing is signalled.
    with _frozen(_daemon_browser_pid(tool), rescue_after=120):
        started = time.monotonic()
        tree = tool.show_browser(visible=False)
        elapsed = time.monotonic() - started
    assert tree.startswith("Page:") and not tool._live, tree
    assert elapsed < 90, f"the switch waited {elapsed:.0f}s for the browser"
    assert tool._carried_cookies == []
    tool.go_to_url(f"{server}/cookies")
    assert PERSISTENT_COOKIE in tool.get_page_content(text_only=True)


@posix_only("the browser is frozen with SIGSTOP")
def test_browser_exiting_during_the_liveness_probe_is_noticed(tool, service, server):
    """A browser that dies while ``_is_alive`` waits on it is reported dead at
    once, and the next call reconnects to the browser the daemon relaunches.
    The browser is killed under the probe's own page read, once the driver
    has it: a kill on a timer may land before the probe has begun."""
    svc, _printer = service
    tool.show_browser()
    tool.go_to_url(f"{server}/inert")
    connection = tool._browser
    with _killed_under(tool, _is_liveness_probe, rescue_after=60) as probed:
        started = time.monotonic()
        alive = tool._is_alive()
        elapsed = time.monotonic() - started
    assert probed.is_set(), "the probe read no page"
    assert not alive and elapsed < 30, (alive, elapsed)
    _wait(lambda: svc._context is None, "browser exited")

    assert tool.go_to_url(f"{server}/inert").startswith("Page:")
    assert tool._live_tab in svc._pages and tool._browser is not connection


@pytest.mark.timeout(180)
def test_tab_crashed_while_blank_is_reported_dead_within_the_probe_deadline(tool, service, server):
    """A renderer crash of the tab while it still shows ``about:blank`` is
    answered by the driver with neither the crash nor its own timeout: the
    probe's loop-side deadline must report the page dead, and the next call
    gets a fresh tab.  The crashed tab is closed, there and when the session
    leaves the Browser tab: it used to stay open on every surface."""
    svc = service[0]
    tool.show_browser()
    tab_id = tool._live_tab
    _crash_tab(service, tab_id)
    started = time.monotonic()
    alive = tool._is_alive()
    elapsed = time.monotonic() - started
    assert not alive and elapsed < wut._CDP_CALL_TIMEOUT_SECS + 5, (alive, elapsed)
    assert tool._page is None and tool._browser is not None

    assert tool.go_to_url(f"{server}/inert").startswith("Page:")
    _wait(lambda: list(svc._pages) == [tool._live_tab], "crashed tab closed for the new one")

    svc.navigate(tool._live_tab, "go", "chrome://crash")
    _wait(lambda: not tool._is_alive(), "second crash noticed")
    tool.show_browser(visible=False)
    _wait(lambda: not svc._pages, "crashed tab closed on leaving the Browser tab")


def _close_the_last_tab(svc: BrowserTabService, tab_id: str) -> None:
    """Close the service's last tab, *tab_id*, and wait for its browser to exit."""
    svc.close(tab_id)
    _wait(lambda: svc._context is None, "browser exited")


def test_browser_replaced_under_a_pending_reattach_is_adopted_once(tool, service, server):
    """The tab's renderer crashed (``_page`` dropped, the connection kept);
    before the next call reattaches, the user closes that last tab and the
    daemon's browser exits.  The call must land on the relaunched browser
    with exactly one tab, and the replaced connection's late ``disconnected``
    must not clear the new one."""
    svc, printer = service
    tool.show_browser()
    tool.go_to_url(f"{server}/inert")
    tab_id = tool._live_tab
    old = tool._browser
    svc.navigate(tab_id, "go", "chrome://crash")
    _wait(lambda: not tool._is_alive(), "crash noticed")
    assert tool._page is None and tool._browser is old and old.is_connected()

    with _acting_while_held(
        WebUseTool._attach_live.__code__, functools.partial(_close_the_last_tab, svc, tab_id)
    ):
        tree = tool.go_to_url(f"{server}/inert")
    assert tree.startswith("Page:"), tree
    assert tool._browser is not old and not old.is_connected()
    assert list(svc._pages) == [tool._live_tab]

    page, context, browser = tool._page, tool._context, tool._browser
    tool._on_browser_lost(old)
    assert (tool._page, tool._context, tool._browser) == (page, context, browser)
    assert tool.go_to_url(f"{server}/inert").startswith("Page:")
    assert list(svc._pages) == [tool._live_tab]


def _hand_over(svc: BrowserTabService, printer: MemoryPrinter, url: str) -> str:
    """Open *url* for the user, as the daemon does with a connector's sign-in page; the tab's id."""
    assert svc.open_for_user(url) is True
    return str(_events(printer, "openBrowserTab", focus=True)[-1]["tab_id"])


def _tab_browser_cookies(svc: BrowserTabService) -> set[str]:
    """``name=value`` of every cookie in the Browser tab's browser, read by the DAEMON's client."""
    assert svc._loop is not None and svc._context is not None
    cookies = asyncio.run_coroutine_threadsafe(svc._context.cookies(), svc._loop).result(10)
    return {f"{c.get('name')}={c.get('value')}" for c in cookies}


def _signed_in(svc: BrowserTabService, tab_id: str, server: str) -> bool:
    """Whether the sign-in page of *tab_id* has gone on to its ``/callback``."""
    return bool(svc._pages[tab_id].page.url == f"{server}/callback?code=1")


def test_go_to_url_takes_over_the_tab_a_page_was_handed_to_the_user_in(
    tool, service, server, httpd
):
    """The agent that asks for the page the daemon opened for the user drives that very
    tab: still one tab, the page not loaded again, no second switch on the surfaces,
    and the tool's click lands on the page the user sees."""
    svc, printer = service
    url = f"{server}/handoff"
    tab_id = _hand_over(svc, printer, url)
    target = svc._pages[tab_id].target_id
    _in_service(svc, tab_id, "window.kept = 'by the page'")

    tree = tool.go_to_url(url)

    assert tree.startswith(wut._HANDOFF_NOTE) and "Page: Sign in" in tree, tree
    assert tool._live and (tool._live_tab, tool._live_target) == (tab_id, target)
    assert tool._browser_pid is None  # no browser of the tool's own was launched for it
    assert list(svc._pages) == [tab_id]
    assert httpd.requests.count("/handoff") == 1
    assert _in_service(svc, tab_id, "window.kept") == "by the page"
    assert len(_events(printer, "openBrowserTab", focus=True)) == 1
    tool.click(1)  # the page's one element: its Allow link
    _wait(lambda: _signed_in(svc, tab_id, server), "the click")


def test_a_hand_off_tab_is_taken_once_and_only_for_its_own_url(tool, service, server, httpd):
    """Another URL is opened headless as before; asking for the page a second time
    is a navigation of the tab the tool is on, like any other."""
    svc, printer = service
    url = f"{server}/handoff"
    tab_id = _hand_over(svc, printer, url)

    assert tool.go_to_url(f"{server}/inert").startswith("Page:")
    assert not tool._live and tool._browser_pid is not None and list(svc._pages) == [tab_id]
    assert tool.go_to_url(url).startswith(wut._HANDOFF_NOTE) and tool._live_tab == tab_id
    assert tool.go_to_url(url).startswith("Page: Sign in")
    assert httpd.requests.count("/handoff") == 2 and list(svc._pages) == [tab_id]


def test_a_tab_the_user_opened_or_closed_is_not_taken(tool, service, server, httpd):
    """A tab opened from a surface's address bar is the user's own, and a hand-off tab
    the user closed is gone: ``go_to_url`` loads the page in the tool's browser as before."""
    svc, printer = service
    url = f"{server}/handoff"
    svc.open(url, "user")
    _wait(lambda: _events(printer, "browserState", url=url), "the user's tab")

    assert tool.go_to_url(url).startswith("Page: Sign in") and not tool._live

    closed = _hand_over(svc, printer, f"{url}?closed")
    svc.close(closed)
    _wait(lambda: _events(printer, "closeBrowserTab", tab_id=closed), "the tab closed")
    assert tool.go_to_url(f"{url}?closed").startswith("Page: Sign in") and not tool._live
    assert httpd.requests.count("/handoff?closed") == 2


def test_leaving_a_taken_over_tab_closes_it_and_loads_its_page_nowhere(
    tool, service, server, httpd
):
    """``show_browser(visible=False)`` at the end of a sign-in closes the tab and answers
    without an error; the page the sign-in ended on (a redirect that is spent once it
    was served) is not requested again by any browser."""
    svc, printer = service
    tab_id = _hand_over(svc, printer, f"{server}/handoff")
    tool.go_to_url(f"{server}/handoff")
    tool.click(1)
    _wait(lambda: _signed_in(svc, tab_id, server), "the redirect")

    assert tool.show_browser(visible=False) == "Browser is now headless."

    _wait(lambda: _events(printer, "closeBrowserTab", tab_id=tab_id), "the tab closed")
    assert not tool._live and tool._is_alive() and tool._browser_pid is not None
    assert tool._page.url == "about:blank"
    assert httpd.requests.count("/callback?code=1") == 1
    assert tool.show_browser(visible=False) == "Browser is already headless."
    assert tool.go_to_url(f"{server}/inert").startswith("Page:") and not svc._pages


def test_close_browser_closes_a_taken_over_tab_and_the_own_session_comes_back(
    tool, service, server
):
    """``close_browser()`` on a taken-over tab closes it; the next call is headless again,
    on the page and with the cookie the tool had before the take-over."""
    svc, printer = service
    tool.go_to_url(f"{server}/login")
    tool.go_to_url(f"{server}/cookies")
    tab_id = _hand_over(svc, printer, f"{server}/handoff")
    tool.go_to_url(f"{server}/handoff")

    tool.close_browser()

    _wait(lambda: _events(printer, "closeBrowserTab", tab_id=tab_id), "the tab closed")
    assert SESSION_COOKIE in tool.get_page_content(text_only=True)
    assert not tool._live and tool._page.url == f"{server}/cookies" and not svc._pages


def _go_headless(tool: WebUseTool) -> str:
    """Leave the Browser tab the way the sign-in rule ends: ``show_browser(visible=False)``."""
    return tool.show_browser(visible=False)


def _lose_the_driver(tool: WebUseTool) -> str:
    """The agent's driver dies; its next call notices and ends the hand-off."""
    _kill_agent_driver(tool)
    return tool.get_page_content()


@pytest.mark.parametrize(
    ("leave", "switched"),
    [
        (_go_headless, True),
        (WebUseTool.close_browser, True),
        (WebUseTool.close, True),
        (WebUseTool.close, False),
        pytest.param(_lose_the_driver, True, marks=posix_only("SIGKILL of the driver process")),
    ],
    ids=[
        "show_browser(visible=False)",
        "close_browser()",
        "close()",
        "close()-on-the-tab",
        "driver-death",
    ],
)
def test_a_taken_over_tab_is_closed_however_the_tool_lets_go_of_it(
    tool, service, server, leave, switched
):
    """No agent can take the tab again, so it goes with the hand-off: at the end of the
    task too (``close()``), when the agent's driver died, and also when the agent went
    on to another tab with ``tab:N``.  That other tab is the user's own and stays open."""
    svc, printer = service
    svc.open(f"{server}/form", "user")
    _wait(lambda: _events(printer, "browserState", url=f"{server}/form"), "the user's tab")
    (users,) = svc._pages
    tab_id = _hand_over(svc, printer, f"{server}/handoff")
    tool.go_to_url(f"{server}/handoff")
    if switched:
        tabs = tool.go_to_url("tab:list").splitlines()[1:]
        (index,) = [i for i, line in enumerate(tabs) if line.endswith("/form")]
        assert tool.go_to_url(f"tab:{index}").startswith("Page: Form")

    leave(tool)

    _wait(lambda: _events(printer, "closeBrowserTab", tab_id=tab_id), "the tab closed")
    assert list(svc._pages) == [users] and not _events(printer, "closeBrowserTab", tab_id=users)


def test_a_taken_over_tab_the_user_closes_sends_the_tool_back_to_its_own_browser(
    tool, service, server, httpd
):
    """No other tab is opened for a hand-off page the user closed: the next call is
    headless again, on the page the tool was on before."""
    svc, printer = service
    tool.go_to_url(f"{server}/form")
    tab_id = _hand_over(svc, printer, f"{server}/handoff")
    tool.go_to_url(f"{server}/handoff")
    svc.close(tab_id)
    _wait(lambda: _events(printer, "closeBrowserTab", tab_id=tab_id), "the tab closed")

    tree = tool.get_page_content()

    assert tree.startswith("Page: Form") and not tool._live and not svc._pages
    assert {e["tab_id"] for e in _events(printer, "openBrowserTab")} == {tab_id}
    assert httpd.requests.count("/handoff") == 1


@needs_cookie_persistence
def test_what_a_sign_in_leaves_in_the_browser_tab_stays_there_and_goes_nowhere_else(
    tool, service, server
):
    """A cookie the page sets while the agent works it never reaches the tool's own
    browser, and is still in the Browser tab's browser at the site's next hand-off
    (that browser exits with its last tab and comes back with its profile)."""
    svc, printer = service
    tab_id = _hand_over(svc, printer, f"{server}/handoff")
    tool.go_to_url(f"{server}/handoff")
    tool.click(1)
    _wait(lambda: _signed_in(svc, tab_id, server), "the sign-in")
    assert SIGN_IN_COOKIE in _tab_browser_cookies(svc)

    tool.show_browser(visible=False)

    _wait(lambda: svc._context is None, "the tab's browser exited")
    tool.go_to_url(f"{server}/cookies")
    assert SIGN_IN_COOKIE not in tool.get_page_content(text_only=True)
    _hand_over(svc, printer, f"{server}/cookies")
    assert tool.go_to_url(f"{server}/cookies").startswith(wut._HANDOFF_NOTE)
    assert SIGN_IN_COOKIE in tool.get_page_content(text_only=True)


def test_the_tools_own_session_stays_out_of_the_browser_tab_and_comes_back(tool, service, server):
    """Taking a tab over puts nothing of the headless session into the Browser tab's
    browser; leaving it brings the tool back to that session: its cookie (one that
    lives in memory only), its localStorage and the page it was on."""
    svc, printer = service
    tool.go_to_url(f"{server}/login")
    tool.go_to_url(f"{server}/cookies")
    tool._page.evaluate("localStorage.setItem('token', 'agent-login')")
    tab_id = _hand_over(svc, printer, f"{server}/handoff")

    tool.go_to_url(f"{server}/handoff")

    assert SESSION_COOKIE not in _tab_browser_cookies(svc)
    assert _in_service(svc, tab_id, "localStorage.getItem('token')") is None
    assert tool.show_browser(visible=False) == "Browser is now headless."
    assert tool._page.url == f"{server}/cookies"
    assert SESSION_COOKIE in tool.get_page_content(text_only=True)
    assert tool._page.evaluate("localStorage.getItem('token')") == "agent-login"


def test_a_take_over_deletes_no_cookie_an_earlier_show_browser_carried_in(tool, service, server):
    """A cookie that an ordinary ``show_browser()`` carried into the Browser tab's
    browser, and that has died in the headless browser since, is still there after a
    take-over and after leaving it: only an ordinary switch reconciles the two jars."""
    svc, printer = service
    svc.open(f"{server}/inert", "user")  # the user's own tab keeps the tab's browser running
    _wait(lambda: _events(printer, "openBrowserTab"), "user tab")
    tool.go_to_url(f"{server}/persist-login")
    tool.show_browser()  # carries the cookie into the Browser tab's browser
    tool.show_browser(visible=False)  # and back: headless, it now counts as carried
    tool.go_to_url(f"{server}/logout")  # where it dies
    assert PERSISTENT_COOKIE in _tab_browser_cookies(svc)
    tab_id = _hand_over(svc, printer, f"{server}/handoff")

    tool.go_to_url(f"{server}/handoff")
    assert PERSISTENT_COOKIE in _tab_browser_cookies(svc)
    tool.show_browser(visible=False)

    _wait(lambda: _events(printer, "closeBrowserTab", tab_id=tab_id), "the tab closed")
    assert PERSISTENT_COOKIE in _tab_browser_cookies(svc)
    tool.go_to_url(f"{server}/cookies")
    assert PERSISTENT_COOKIE not in tool.get_page_content(text_only=True)


def test_a_second_take_over_closes_the_first_tab_and_carries_nothing(
    tool, service, server, httpd
):
    """Moving from one hand-off tab to the next closes the first, reads nothing from
    it, and the session the tool comes back to is still the one from before both."""
    svc, printer = service
    tool.go_to_url(f"{server}/login")
    tool.go_to_url(f"{server}/cookies")
    first = _hand_over(svc, printer, f"{server}/handoff")
    tool.go_to_url(f"{server}/handoff")
    tool.click(1)
    _wait(lambda: _signed_in(svc, first, server), "the first sign-in")
    second = _hand_over(svc, printer, f"{server}/handoff?second")

    assert tool.go_to_url(f"{server}/handoff?second").startswith(wut._HANDOFF_NOTE)

    _wait(lambda: _events(printer, "closeBrowserTab", tab_id=first), "the first tab closed")
    assert tool._live_tab == second and list(svc._pages) == [second]
    assert tool.show_browser(visible=False) == "Browser is now headless."
    served = tool.get_page_content(text_only=True)
    assert SESSION_COOKIE in served and SIGN_IN_COOKIE not in served
    assert httpd.requests.count("/callback?code=1") == 1


@pytest.mark.parametrize(
    ("leave", "answer"),
    [(_go_headless, "Browser is now headless."), (WebUseTool.close_browser, "Browser closed.")],
    ids=["show_browser(visible=False)", "close_browser()"],
)
def test_a_tool_live_on_a_tab_of_its_own_ends_on_the_hand_off_tab_alone(
    tool, service, server, leave, answer
):
    """The former live tab is closed for the taken one.  What its ordinary leave
    carries was read before the take-over, never from the hand-off tab afterwards:
    whichever way the tool leaves, it comes back headless on that tab's page, with
    that tab's cookie and without the sign-in's."""
    svc, printer = service
    tool.go_to_url(f"{server}/inert")
    tool.show_browser()
    own = tool._live_tab
    tool.go_to_url(f"{server}/tab-login")
    tool.go_to_url(f"{server}/form")
    tab_id = _hand_over(svc, printer, f"{server}/handoff")

    assert tool.go_to_url(f"{server}/handoff").startswith(wut._HANDOFF_NOTE)

    _wait(lambda: _events(printer, "closeBrowserTab", tab_id=own), "the former tab closed")
    assert tool._live_tab == tab_id and list(svc._pages) == [tab_id]
    tool.click(1)
    _wait(lambda: _signed_in(svc, tab_id, server), "the sign-in")
    assert leave(tool).startswith(answer)
    assert tool.get_page_content().startswith("Page: Form") and not tool._live
    tool.go_to_url(f"{server}/cookies")
    served = tool.get_page_content(text_only=True)
    assert TAB_COOKIE in served and SIGN_IN_COOKIE not in served


def test_show_browser_on_a_taken_over_tab_that_is_gone_writes_nothing_into_its_browser(
    tool, service, server
):
    """What the former live tab's leave carries is for the tool's own browser alone.
    ``show_browser()`` once the taken-over tab is gone opens a blank tab: a cookie
    that died in the Browser tab's browser during the hand-off is not written back."""
    svc, printer = service
    svc.open(f"{server}/inert", "user")  # the user's own tab keeps the tab's browser running
    _wait(lambda: _events(printer, "openBrowserTab"), "user tab")
    tool.go_to_url(f"{server}/inert")
    tool.show_browser()
    tool.go_to_url(f"{server}/persist-login")
    tool.go_to_url(f"{server}/form")
    tab_id = _hand_over(svc, printer, f"{server}/handoff")
    tool.go_to_url(f"{server}/handoff")  # the former tab's leave is read here, cookie included
    tool.go_to_url(f"{server}/logout")  # in the taken-over tab: the cookie dies in its browser
    svc.close(tab_id)
    _wait(lambda: _events(printer, "closeBrowserTab", tab_id=tab_id), "the tab closed")

    assert tool.show_browser() == "Browser is now visible in the Browser tab."

    assert tool._live and not tool._handoff and tool._page.url == "about:blank"
    assert PERSISTENT_COOKIE not in _tab_browser_cookies(svc)


def test_what_a_take_over_kept_survives_a_failed_switch_and_comes_back_in_order(
    tool, service, server
):
    """The tool's own session waits for its own browser: ``show_browser()`` on a
    taken-over tab that is gone puts none of it into the Browser tab's browser, one
    that cannot open a tab loses none of it, and the own browser then gets it back
    before what a live tab of the tool's carried since (the later page wins)."""
    svc, printer = service
    tool.go_to_url(f"{server}/login")
    tool.go_to_url(f"{server}/cookies")
    first = _hand_over(svc, printer, f"{server}/handoff")
    tool.go_to_url(f"{server}/handoff")
    svc.close(first)
    _wait(lambda: _events(printer, "closeBrowserTab", tab_id=first), "the tab closed")

    assert tool.show_browser() == "Browser is now visible in the Browser tab."
    assert SESSION_COOKIE not in _tab_browser_cookies(svc)

    tool.go_to_url(f"{server}/form")
    _hand_over(svc, printer, f"{server}/handoff?second")
    tool.go_to_url(f"{server}/handoff?second")
    svc.shutdown()  # the tab's browser exits under the taken-over tab, and opens no other
    assert tool.show_browser().startswith("Error making the browser visible:")
    assert tool.get_page_content().startswith("Page: Form") and not tool._live
    tool.go_to_url(f"{server}/cookies")
    assert SESSION_COOKIE in tool.get_page_content(text_only=True)


def test_a_hand_off_tab_the_tool_switched_to_itself_is_kept_and_carries_nothing(
    tool, service, server, httpd
):
    """A live tool that went to the hand-off tab with ``tab:N`` and then asks for its
    URL is on that tab already: the tab is not closed for itself and its page is not
    loaded again.  Nothing is read at that point (the sign-in may have set cookies
    by then), so the tab the tool left carries nothing, like one that is gone: no
    cookie comes back, and one that dies headless later is not deleted in the
    Browser tab."""
    svc, printer = service
    tool.go_to_url(f"{server}/persist-login")
    tool.show_browser()
    own = tool._live_tab
    tab_id = _hand_over(svc, printer, f"{server}/handoff")
    tabs = tool.go_to_url("tab:list").splitlines()[1:]
    (index,) = [i for i, line in enumerate(tabs) if line.endswith("/handoff")]
    assert tool.go_to_url(f"tab:{index}").startswith("Page: Sign in")

    assert tool.go_to_url(f"{server}/handoff").startswith(wut._HANDOFF_NOTE)

    assert tool._live_tab == tab_id and set(svc._pages) == {own, tab_id}
    assert httpd.requests.count("/handoff") == 1
    tool.click(1)
    _wait(lambda: _signed_in(svc, tab_id, server), "the sign-in")
    assert tool.show_browser(visible=False) == "Browser is now headless."
    _wait(lambda: _events(printer, "closeBrowserTab", tab_id=tab_id), "the tab closed")
    assert httpd.requests.count("/callback?code=1") == 1
    tool.go_to_url(f"{server}/cookies")
    assert SIGN_IN_COOKIE not in tool.get_page_content(text_only=True)
    tool.go_to_url(f"{server}/logout")
    tool.go_to_url(f"{server}/inert")  # the page the next switch reopens must not log out again
    tool.show_browser()
    assert PERSISTENT_COOKIE in _tab_browser_cookies(svc)


def test_a_closed_tab_of_the_tools_own_carries_nothing_through_a_take_over(tool, service, server):
    """A tool whose own live tab the user closed has nothing to carry, as at that
    tab's ordinary leave: the cookies ``show_browser()`` brought in no longer count
    as carried, so one that dies headless later is not deleted in the Browser tab."""
    svc, printer = service
    svc.open(f"{server}/inert", "user")  # the user's own tab keeps the tab's browser running
    _wait(lambda: _events(printer, "openBrowserTab"), "user tab")
    tool.go_to_url(f"{server}/persist-login")
    tool.show_browser()
    own = tool._live_tab
    svc.close(own)
    _wait(lambda: _events(printer, "closeBrowserTab", tab_id=own), "the own tab closed")
    _hand_over(svc, printer, f"{server}/handoff")

    assert tool.go_to_url(f"{server}/handoff").startswith(wut._HANDOFF_NOTE)

    assert tool.show_browser(visible=False) == "Browser is now headless."
    tool.go_to_url(f"{server}/logout")
    tool.go_to_url(f"{server}/inert")  # the page the next switch reopens must not log out again
    tool.show_browser()
    assert PERSISTENT_COOKIE in _tab_browser_cookies(svc)


@pytest.mark.parametrize(
    ("entered", "live"),
    [
        (BrowserTabService._agent_endpoint, False),
        (WebUseTool._capture_session, False),
        (WebUseTool._live_connected, False),
        (WebUseTool._disconnect_live, True),
    ],
    ids=[
        "service-hands-the-tab-out",
        "tool-leaves-its-browser",
        "tool-attaches",
        "live-tool-has-closed-its-tab",
    ],
)
def test_a_stop_during_the_take_over_closes_the_tab_and_browsing_goes_on_headless(
    tool, service, server, entered, live
):
    """A Stop landing while the service hands the tab out, while the tool leaves its
    own browser (or has just closed the live tab it was on), or while it attaches to
    the tab, leaves no tab adrift and no other tab in its place; the next call is
    headless, on the page and with the cookie the tool had."""
    svc, printer = service
    tool.go_to_url(f"{server}/login")
    tool.go_to_url(f"{server}/cookies")
    if live:
        tool.show_browser()
    tab_id = _hand_over(svc, printer, f"{server}/handoff")
    fired = threading.Event()

    with (
        Pause(entered.__code__, functools.partial(stop_once, fired)),
        pytest.raises(ToolCallInterrupted),
    ):
        tool.go_to_url(f"{server}/handoff")

    assert fired.is_set()
    _wait(lambda: _events(printer, "closeBrowserTab", tab_id=tab_id), "the tab closed")
    assert SESSION_COOKIE in tool.get_page_content(text_only=True)
    assert not tool._live and tool._page.url == f"{server}/cookies" and not svc._pages


@pytest.mark.parametrize(
    ("entered", "live", "then"),
    [
        (WebUseTool._resume_parked_session, False, ""),
        (WebUseTool._restore_session, False, ""),
        (WebUseTool._restore_session, False, "take-over"),
        (WebUseTool._restore_session, False, "show_browser"),
        (WebUseTool._goto, False, ""),
        (WebUseTool._resume_stranded_session, True, ""),
        (WebUseTool._resume_stranded_session, True, "show_browser"),
    ],
    ids=[
        "before-it-starts",
        "cookies",
        "cookies-then-another-take-over",
        "cookies-then-show-browser",
        "page",
        "a-former-live-tabs-leave",
        "a-former-live-tabs-leave-then-show-browser",
    ],
)
def test_a_stop_while_the_tools_own_session_comes_back_loses_none_of_it(
    tool, service, server, entered, live, then
):
    """A Stop landing before or while the session kept for the end of a hand-off goes
    back into the tool's browser (its cookies, then its page) leaves it kept, and the
    record of what the last ordinary switch carried as it was: the next call brings
    all of it back, also when another take-over comes first, and an ordinary
    ``show_browser()`` that comes first shows the user that session, whole.  So it
    does what the leave of a former live tab carried."""
    svc, printer = service
    tool.go_to_url(f"{server}/login")
    tool.go_to_url(f"{server}/cookies")
    tool._page.evaluate("localStorage.setItem('token', 'agent-login')")
    tool.show_browser()
    if not live:
        tool.show_browser(visible=False)  # an ordinary round trip: its carry is on record
    carried = list(tool._carried_cookies), tool._carried_storage
    assert carried[0] and carried[1][1]
    _hand_over(svc, printer, f"{server}/handoff")
    tool.go_to_url(f"{server}/handoff")
    fired = threading.Event()

    with (
        Pause(entered.__code__, functools.partial(stop_once, fired)),
        pytest.raises(ToolCallInterrupted),
    ):
        tool.show_browser(visible=False)

    assert live or (tool._carried_cookies, tool._carried_storage) == carried
    if then == "take-over":
        _hand_over(svc, printer, f"{server}/handoff?again")
        tool.go_to_url(f"{server}/handoff?again")
        tool.show_browser(visible=False)
    if then == "show_browser":
        assert SESSION_COOKIE in tool.show_browser()
        tool.show_browser(visible=False)
    assert SESSION_COOKIE in tool.get_page_content(text_only=True)
    assert tool._page.url == f"{server}/cookies"
    assert tool._parked_session is None and tool._stranded_session is None
    assert live or (tool._carried_cookies, tool._carried_storage) == carried


def test_a_take_over_that_cannot_connect_is_reported_and_browsing_goes_on_headless(
    tool, service, server
):
    """The Browser tab's browser exiting just before the tool connects to it:
    ``go_to_url`` reports the failure, no tab is left, and the next call is headless
    again, on the page and with the cookie the tool had."""
    svc, printer = service
    tool.go_to_url(f"{server}/login")
    tool.go_to_url(f"{server}/cookies")
    _hand_over(svc, printer, f"{server}/handoff")

    with _acting_while_held(WebUseTool._live_connected.__code__, svc.shutdown):
        answer = tool.go_to_url(f"{server}/handoff")

    assert answer.startswith(f"Error navigating to {server}/handoff:"), answer
    assert "connect_over_cdp" in answer, answer  # the connect itself is what failed
    assert not svc._pages and tool._page is None
    content = tool.get_page_content(text_only=True)  # starts the tool's own browser again
    assert SESSION_COOKIE in content and f"\nURL: {server}/cookies\n" in content
    assert not tool._live


def _documents(httpd: _Server) -> list[str]:
    """The paths *httpd* was asked for, but the favicon Chromium fetches on its own."""
    return [path for path in httpd.requests if path != "/favicon.ico"]


def test_a_tool_on_no_page_comes_back_to_no_page_after_a_take_over(tool, service, server, httpd):
    """A tool whose own browser shows no page yet has none to come back to: none is opened."""
    svc, printer = service
    tool.get_page_content()  # the tool's own browser, on its blank page
    tab_id = _hand_over(svc, printer, f"{server}/handoff")
    assert tool.go_to_url(f"{server}/handoff").startswith(wut._HANDOFF_NOTE)
    asked = _documents(httpd)

    assert tool.show_browser(visible=False) == "Browser is now headless."
    _wait(lambda: _events(printer, "closeBrowserTab", tab_id=tab_id), "the tab closed")
    assert tool._page.url == "about:blank" and _documents(httpd) == asked


def test_a_page_that_is_gone_after_the_hand_off_does_not_stop_the_tool(tool, service, server):
    """The page the tool left for a hand-off may be unreachable when the tool comes
    back to it: that is logged, and browsing goes on."""
    svc, printer = service
    with _serving() as elsewhere:  # bound throughout: no other server can take its port
        assert tool.go_to_url(f"{elsewhere.url}/inert").startswith("Page:")
        _hand_over(svc, printer, f"{server}/handoff")
        assert tool.go_to_url(f"{server}/handoff").startswith(wut._HANDOFF_NOTE)
        elsewhere.drop = True  # the site went away: no answer to the page's reload

        assert tool.show_browser(visible=False) == "Browser is now headless."
        assert elsewhere.requests.count("/inert") >= 2, elsewhere.requests
        assert not tool._live
        # Chromium is still committing its error page for an instant, and a navigation
        # started in that instant is interrupted, as after any go_to_url that failed.
        _wait(
            lambda: tool.go_to_url(f"{server}/inert").startswith("Page:"), "browsing goes on"
        )


def test_attaching_to_the_users_chrome_from_a_taken_over_tab_closes_the_tab(
    tool, service, server, tmp_path
):
    """``attach_to_chrome`` from a taken-over tab: the tab goes with the hand-off, the
    user's Chrome takes over, and the session kept for the end of the hand-off is not
    brought back after it (as a stranded one is not)."""
    svc, printer = service
    tool.go_to_url(f"{server}/login")
    tab_id = _hand_over(svc, printer, f"{server}/handoff")
    assert tool.go_to_url(f"{server}/handoff").startswith(wut._HANDOFF_NOTE)
    chrome = _UserChrome(tmp_path / "user-chrome", f"{server}/inert")
    try:
        assert tool.attach_to_chrome(chrome.url).startswith("Page:")
        _wait(lambda: _events(printer, "closeBrowserTab", tab_id=tab_id), "the tab closed")
        assert not tool._live and not tool._handoff and tool._parked_session is None
        assert tool.close_browser().startswith("Browser closed.")
        assert chrome._answers()
    finally:
        chrome.stop()
    # Back in its own browser the tool starts from its profile: nothing kept is restored.
    assert SESSION_COOKIE not in tool.go_to_url(f"{server}/cookies")


def test_a_tool_attached_to_the_users_chrome_leaves_it_running_for_a_hand_off_tab(
    tool, service, server, tmp_path
):
    """A tool attached to a Chrome the user started leaves it, running, for the hand-off
    tab.  Of that Chrome only the page's URL is kept, as at an ordinary switch: the
    tool's own browser opens it when the hand-off ends, without that Chrome's cookies."""
    svc, printer = service
    chrome = _UserChrome(tmp_path / "user-chrome", f"{server}/login")
    try:
        assert tool.attach_to_chrome(chrome.url).startswith("Page:")
        assert SESSION_COOKIE in tool.go_to_url(f"{server}/cookies")
        tab_id = _hand_over(svc, printer, f"{server}/handoff")

        assert tool.go_to_url(f"{server}/handoff").startswith(wut._HANDOFF_NOTE)

        assert tool._live_tab == tab_id and chrome._answers()
        assert tool.show_browser(visible=False) == "Browser is now headless."
        assert chrome._answers()
    finally:
        chrome.stop()
    assert tool._page.url == f"{server}/cookies" and not tool._live
    assert SESSION_COOKIE not in tool.get_page_content(text_only=True)


@pytest.mark.parametrize("attaching", [False, True], ids=["letting-go", "attaching"])
def test_a_stop_never_leaves_the_users_chrome_taken_for_the_tools_own(
    tool, service, server, attaching, tmp_path
):
    """Whatever a Stop leaves the tool holding of an attached Chrome is marked as the user's.

    The mark went first when the tool let go (a Stop in the disconnect
    left the user's page and context looking like a browser the tool had
    launched: driven on as its own, its context closed by the next
    close) and came last when it attached.  The Stop lands in the
    disconnect, or while the tool takes the context of the tab it
    adopts: the one step between the mark's old place and what it marks
    that a Stop can be aimed at without replacing code.
    """
    chrome = _UserChrome(tmp_path / "user-chrome", f"{server}/inert")
    try:
        url = chrome.url
        entered = web_stealth.playwright_api().Page.context.fget if attaching else wut._cdp_call
        if not attaching:
            assert tool.attach_to_chrome(url).startswith("Page:")
        fired = threading.Event()
        with (
            Pause(entered.__code__, functools.partial(stop_once, fired)),
            pytest.raises(ToolCallInterrupted),
        ):
            tool.attach_to_chrome(url) if attaching else tool.close_browser()
        assert fired.is_set()
        assert tool._browser is not None and tool._attached_url == url
        assert tool.close_browser().startswith("Browser closed.")
        assert tool._attached_url is None and tool._browser is None and tool._context is None
        assert chrome._answers()
        assert tool.attach_to_chrome(url).startswith("Page:")
    finally:
        chrome.stop()


@pytest.mark.parametrize(
    ("switching", "resuming"),
    [
        (WebUseTool._kill_browser_process, WebUseTool._restore_session),
        (WebUseTool._live_connected, WebUseTool._restore_session),
        (WebUseTool._live_connected, WebUseTool._goto),
    ],
    ids=["close", "restore", "navigation"],
)
def test_a_stop_during_a_switch_or_while_its_session_comes_back_loses_none_of_it(
    tool, service, server, switching, resuming
):
    """A Stop landing between the two browsers of a switch leaves the session to the next call.

    The session was this call's alone once the browser it was read from
    had closed: a Stop at the end of that close, or while the Browser
    tab was attached, lost the login and the page.  The session a
    switch left behind was likewise let go of before it was back: a
    second Stop, while its cookies or its page came back, lost it too.
    """
    tool.go_to_url(f"{server}/login")
    tool.go_to_url(f"{server}/cookies")
    for entered in (switching, resuming):
        fired = threading.Event()
        with (
            Pause(entered.__code__, functools.partial(stop_once, fired)),
            pytest.raises(ToolCallInterrupted),
        ):
            tool.show_browser() if entered is not resuming else tool.get_page_content()
        assert fired.is_set()
        assert not tool._live and tool._stranded_session is not None
    assert SESSION_COOKIE in tool.get_page_content(text_only=True)
    assert tool._page.url == f"{server}/cookies" and tool._stranded_session is None


@pytest.mark.parametrize("visible", [True, False], ids=["into the tab", "out of the tab"])
def test_a_stop_while_the_page_of_a_switch_reopens_leaves_it_to_the_next_call(
    tool, service, server, visible
):
    """A Stop on the page's way into the other browser of a switch loses neither it nor the login.

    The session was let go of once the other browser had its cookies:
    a Stop while its page opened there left that browser on a blank
    page, with nothing to say which page it had been.
    """
    tool.go_to_url(f"{server}/login")
    tool.go_to_url(f"{server}/cookies")
    if not visible:
        assert SESSION_COOKIE in tool.show_browser()
    fired = threading.Event()
    with (
        Pause(WebUseTool._open_url.__code__, functools.partial(stop_once, fired)),
        pytest.raises(ToolCallInterrupted),
    ):
        tool.show_browser(visible)
    assert fired.is_set()
    assert not tool._live and tool._stranded_session is not None
    assert SESSION_COOKIE in tool.get_page_content(text_only=True)
    assert tool._page.url == f"{server}/cookies" and tool._stranded_session is None
