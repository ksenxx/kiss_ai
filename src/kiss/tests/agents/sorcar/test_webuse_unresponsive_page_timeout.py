# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E test: web tools must not hang forever on an unresponsive page.

A live task froze inside ``get_page_content(text_only=True)`` right after
``go_to_url`` had failed with ``Page.goto: Timeout 30000ms exceeded``.
The page's main thread was stuck, and Playwright's ``Page.title()`` has
no timeout: it waits for the frame's execution context to answer, which
a stuck renderer never does. The tool call never returned and the task
sat idle for good.

The test serves a real page whose script spins forever right after
``DOMContentLoaded`` and drives a real headless Chromium through
``WebUseTool`` from a worker thread; every tool call must come back
(with an error string) well before the worker-thread join deadline.
"""

import asyncio
import contextlib
import functools
import gc
import http.server
import importlib
import logging
import os
import signal
import subprocess
import sys
import threading
import time
from asyncio import selector_events, timeouts
from collections.abc import Callable
from concurrent.futures import Future
from pathlib import Path
from types import CodeType
from typing import Any

import pytest

from kiss.agents.sorcar import web_stealth, web_use_tool
from kiss.agents.sorcar.web_use_tool import (
    _CDP_CALL_TIMEOUT_SECS,
    _DRIVER_START_SECS,
    _DRIVER_STOP_SECS,
    WebUseTool,
    _cdp_call,
    _kill_driver,
    _Session,
    _stop_playwright,
    _wait_pid_exit,
    _watchdog_kill,
)
from kiss.core.processes import pid_alive, signal_unreaped_child
from kiss.core.tool_interrupt import ToolCallInterrupted, inject_async_exception
from kiss.server.browser_tab import BrowserTabService
from kiss.tests.agents.sorcar.test_web_use_sweep1030 import _UserChrome
from kiss.tests.conftest import posix_only
from kiss.tests.server._memory_printer import MemoryPrinter
from kiss.tests.server.pause import Pause, Pauses, logged

_STUCK_PAGE = (
    b"<html><head><title>stuck page</title></head><body><p>hello</p>"
    b"<script>setTimeout(function () { while (true) {} }, 0);</script>"
    b"</body></html>"
)
_OK_PAGE = (
    b"<html><head><title>fine page</title></head><body><p>hello</p>"
    b'<a href="/stuck">go</a></body></html>'
)
# A healthy page that, told to through ``data-busy`` on its root, turns busy
# for 3.5 s as its title is read: past the first deadline of the tree's read.
_BUSY_PAGE = (
    b"<html><head><title>-</title><script>"
    b'Object.defineProperty(document, "title", {get() {'
    b" if (document.documentElement.dataset.busy) {"
    b" delete document.documentElement.dataset.busy;"
    b" setTimeout(function () { const end = Date.now() + 3500; while (Date.now() < end) {} }, 0); }"
    b' return "busy page"; }});'
    b'</script></head><body><a href="/ok">back</a></body></html>'
)
# A top-level SVG document has an <svg> root, not <html>: the title must
# be read through the document root, not a hard-coded "html" selector.
_SVG_PAGE = b'<svg xmlns="http://www.w3.org/2000/svg"><title>svg title</title></svg>'

# The page is fully responsive except that reading document.title runs a
# never-returning getter.  A locator-based title read is only bounded
# during element resolution, so it hangs here; the whole-operation
# deadline of wait_for_function must turn this into a TimeoutError.
_HOSTILE_TITLE_PAGE = (
    b"<html><head><title>real</title></head><body><p>hostile</p><script>"
    b'Object.defineProperty(document, "title", {get() { while (true) {} }});'
    b"</script></body></html>"
)
# Healthy pages whose event handlers wedge the renderer in response to
# our own raw input: the pre-input liveness probe passes, then the
# timeout-less keyboard/mouse call blocks until the input watchdog kills
# Chromium and the pending call raises.
_KEYWEDGE_PAGE = (
    b"<html><head><title>keywedge</title></head><body><p>k</p><script>"
    b'addEventListener("keydown", function () { while (true) {} });'
    b"</script></body></html>"
)
_INPUTWEDGE_PAGE = (
    b"<html><head><title>inputwedge</title></head><body>"
    b'<input aria-label="box"><script>'
    b'addEventListener("keydown", function () { while (true) {} });'
    b"</script></body></html>"
)
_WHEELWEDGE_PAGE = (
    b"<html><head><title>wheelwedge</title></head><body><p>w</p><script>"
    b'addEventListener("mousemove", function () { while (true) {} });'
    b"</script></body></html>"
)
# A button to start from on the left and, on the right, one whose own
# ``mousemove`` handler never returns.  Between them, over the whole height
# of the viewport, an iframe of another site (``localhost``, so a renderer
# of its own) whose ``mousemove`` handler does not return either: a move over
# the iframe is held by the iframe, one onto the button on the right by the page.
_JUMPWEDGE_PAGE = (
    b"<html><head><title>jumpwedge</title></head><body>"
    b'<button style="position: fixed; left: 20px; top: 400px; width: 160px; height: 100px">'
    b"Start</button>"
    b'<button style="position: fixed; left: 900px; top: 400px; width: 200px; height: 100px"'
    b' onmousemove="while (true) {}">Press</button>'
    b'<iframe style="position: fixed; left: 300px; top: 0; width: 400px; height: 100vh;'
    b' border: 0" src="http://localhost:%s/spin"></iframe>'
    b"</body></html>"
)
# The iframe answers until the pointer comes.  One whose first script never
# returns is not sent the pointer's moves by Chromium 156 in a browser with
# a profile folder: the page around it answers them, and no path is cut short.
_SPIN_PAGE = (
    b"<html><body><script>"
    b'addEventListener("mousemove", function () { while (true) {} });'
    b"</script></body></html>"
)
# Where the iframe begins and ends from left to right, and the box of the wedging button.
_SILENT_IFRAME_XS = (300.0, 700.0)
_WEDGING_BUTTON = (900.0, 400.0, 1100.0, 500.0)

# Each bounded read gives up after 10 s (``_PAGE_READ_TIMEOUT_MS``); the
# join deadline leaves generous slack for browser start-up on slow CI.
_JOIN_TIMEOUT_S = 120


class _Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802 — http.server API
        if self.path.startswith("/held"):
            server = self.server
            assert isinstance(server, _Server)
            server.held_arrived.set()
            server.held_go.wait(60)
        if self.path.startswith("/stuck"):
            body, ctype = _STUCK_PAGE, "text/html"
        elif self.path.startswith("/busy"):
            body, ctype = _BUSY_PAGE, "text/html"
        elif self.path.startswith("/svg"):
            body, ctype = _SVG_PAGE, "image/svg+xml"
        elif self.path.startswith("/hostile-title"):
            body, ctype = _HOSTILE_TITLE_PAGE, "text/html"
        elif self.path.startswith("/keywedge"):
            body, ctype = _KEYWEDGE_PAGE, "text/html"
        elif self.path.startswith("/inputwedge"):
            body, ctype = _INPUTWEDGE_PAGE, "text/html"
        elif self.path.startswith("/wheelwedge"):
            body, ctype = _WHEELWEDGE_PAGE, "text/html"
        elif self.path.startswith("/jumpwedge"):
            port = self.headers.get("Host", "").rsplit(":", 1)[-1].encode()
            body, ctype = _JUMPWEDGE_PAGE % port, "text/html"
        elif self.path.startswith("/spin"):
            body, ctype = _SPIN_PAGE, "text/html"
        else:
            body, ctype = _OK_PAGE, "text/html"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 — http.server API
        pass


class _Server(http.server.ThreadingHTTPServer):
    """The pages' server of one test, with a ``/held`` gate of its own.

    ``/held`` reports that its request arrived (``held_arrived``) and is
    answered once let go (``held_go``): a call a test keeps in flight.
    ``held_cancelled`` tells the helper thread that waits on the gate
    that its test is over: woken, it does nothing more.  The events are
    the server's, so a request or a helper left over from one test
    never reaches the gate of the next.
    """

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.base = f"http://127.0.0.1:{self.server_address[1]}"
        self.held_arrived = threading.Event()
        self.held_go = threading.Event()
        self.held_cancelled = threading.Event()


def _serve() -> tuple[_Server, str]:
    srv = _Server()
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, srv.base


class _Helper(threading.Thread):
    """A daemon thread of a test, which keeps what its target raised for :meth:`ended`."""

    def __init__(self, target: Callable[..., object], *args: object) -> None:
        super().__init__(target=target, args=args, name=target.__name__, daemon=True)
        self.error: BaseException | None = None

    def run(self) -> None:
        try:
            super().run()
        except BaseException as exc:  # noqa: BLE001 — raised again where the thread is joined
            self.error = exc

    def ended(self, seconds: float = 30.0) -> None:
        """Join a started thread for *seconds*: fail if it still runs, raise what it raised."""
        if self.ident is None:
            return
        self.join(seconds)
        assert not self.is_alive(), f"{self.name} is still running after {seconds:.0f}s"
        if self.error is not None:
            raise self.error


def _process_listing(timeout: float) -> list[str]:
    """Return every process's command line; a listing that fails, is empty or times out raises."""
    if sys.platform == "win32":
        listing = [
            "powershell",
            "-NoProfile",
            "-Command",
            "$ErrorActionPreference = 'Stop';"
            " Get-CimInstance Win32_Process | ForEach-Object { $_.CommandLine }",
        ]
    else:
        listing = ["ps", "-axww", "-o", "command="]
    output = subprocess.run(listing, capture_output=True, timeout=timeout, check=True).stdout
    lines = output.decode(errors="replace").splitlines()
    assert lines, "the process listing is empty: not even this process is in it"
    return lines


def _lingering_browser_processes(profile: Path, seconds: float = 30.0) -> list[str]:
    """Return the command lines that still name *profile* after *seconds* of waiting.

    Every process of a Chromium (browser, renderers, crash handlers)
    carries its user data directory on its command line.  A listing that
    failed is no proof that nothing is left: it raises, and so does the
    first one when it takes longer than *seconds*.  A later listing gets
    only what is left of *seconds*; when that cuts it short, or nothing
    is left for it, the answer is the one of the listing before it,
    never an empty one (the wait goes on only while something is left).
    """
    deadline = time.monotonic() + seconds
    left = [line for line in _process_listing(seconds) if str(profile) in line]
    while left:
        time.sleep(min(0.5, max(deadline - time.monotonic(), 0.0)))
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        try:
            left = [line for line in _process_listing(remaining) if str(profile) in line]
        except subprocess.TimeoutExpired:
            break
    return left


_Calls = Callable[[WebUseTool, str, dict[str, object]], None]


def _drive(tool: WebUseTool, base: str, out: dict[str, object], calls: _Calls) -> None:
    """Run the tool calls and close the tool on one thread.

    Playwright's sync API is bound to the thread that started it, so the
    orderly ``close()`` must happen here too; the test thread only falls
    back to a cross-thread close when this worker never finishes.
    """
    try:
        calls(tool, base, out)
    finally:
        tool.close()


def _driven(
    tool: WebUseTool, calls: _Calls, timeout: float = _JOIN_TIMEOUT_S
) -> tuple[str, dict[str, object]]:
    """Run *calls* and the tool's close on a worker thread; return the pages' address and results.

    The worker is over when this returns, and the results are read only
    then: what the calls or the close raised is raised here, so calls
    that all came back are no success before the close did as well.  A
    worker still running after *timeout* seconds is wedged in a tool
    call.  It is stopped (the daemon's Stop, which ends the calls that
    are left) and Chromium is reaped from here (the tool kills the
    recorded browser PID directly, which fails the call that waits for
    it); the worker has a minute to end, and the test fails either way.

    The pages' server is given up last: once the worker is over, or
    once it has outlived its Stop, the close of its browser and that
    minute.  That is decided first and fails the test naming the
    worker, whose browser is gone by then, so no page asks the server
    any more.
    """
    srv, base = _serve()
    out: dict[str, object] = {}
    worker = _Helper(_drive, tool, base, out, calls)
    try:
        worker.start()
        worker.join(timeout)
        hung = worker.is_alive()
        if hung:
            assert worker.ident is not None
            inject_async_exception(worker.ident, ToolCallInterrupted)
            try:
                tool.close()
            finally:
                worker.join(60)
    finally:
        over = not worker.is_alive()
        srv.shutdown()
        srv.server_close()
    if not over:
        pytest.fail(
            f"the {worker.name} worker outlived its Stop, the close of its browser and a 60 s"
            f" join.  The calls got as far as: {sorted(out)}"
        )
    if hung:
        pytest.fail(f"a tool call hung; the calls got as far as: {sorted(out)}")
    worker.ended()
    return base, out


def _drive_calls(tool: WebUseTool, base: str, out: dict[str, object]) -> None:
    out["ok_tree"] = tool.go_to_url(f"{base}/ok")
    out["ok_text"] = tool.get_page_content(text_only=True)
    # A page that turns busy for longer than the first deadline of the tree's
    # read (2 s, its wait for iframes) is read all the same, with the usual one.
    tool.go_to_url(f"{base}/busy")
    tool.evaluate_script("() => { document.documentElement.dataset.busy = '1' }")
    out["busy_tree"] = tool.get_page_content()
    tool.go_to_url(f"{base}/ok")
    # The page wedges (for 12 s) after it was read: the lookup of an id's
    # element has no Playwright timeout either and is guarded by the probe.
    tool.evaluate_script(
        "() => { setTimeout(() => { const end = Date.now() + 12000;"
        " while (Date.now() < end) {} }, 0) }"
    )
    out["wedged_click"] = tool.click(1)
    # The aria snapshot of an SVG document fails (it has no <body>; a
    # pre-existing limit), but its title must still be read via the root.
    tool.go_to_url(f"{base}/svg")
    out["svg_tabs"] = tool.go_to_url("tab:list")
    t0 = time.monotonic()
    out["stuck_nav"] = tool.go_to_url(f"{base}/stuck")
    out["stuck_nav_s"] = time.monotonic() - t0
    t0 = time.monotonic()
    out["stuck_text"] = tool.get_page_content(text_only=True)
    out["stuck_text_s"] = time.monotonic() - t0
    out["tabs"] = tool.go_to_url("tab:list")
    # Interaction tools: keyboard/mouse calls have no Playwright timeout
    # of their own, so each must be guarded by the liveness probe.  No
    # tree of this page was read: an id of the page before it is refused.
    out["click"] = tool.click(1)
    out["press"] = tool.press_key("End")
    out["scroll"] = tool.scroll("down", 1)


def test_tools_return_errors_instead_of_hanging_on_stuck_page(tmp_path):
    tool = WebUseTool(user_data_dir=str(tmp_path / "prof"), headless=True)
    base, out = _driven(tool, _drive_calls)

    # Sanity: a responsive page is read through the same bounded path.
    assert str(out["ok_tree"]).startswith("Page: fine page\n")
    assert '[1] link "go"' in str(out["ok_tree"])
    assert str(out["ok_text"]).startswith("Page: fine page\n")
    assert "hello" in str(out["ok_text"])
    assert str(out["busy_tree"]).startswith("Page: busy page\n")
    assert '[1] link "back"' in str(out["busy_tree"])
    assert f"[0] svg title - {base}/svg (active)" in str(out["svg_tabs"])
    assert str(out["wedged_click"]).startswith("Error clicking element 1: ")
    assert "Timeout" in str(out["wedged_click"])

    # The stuck page: navigation reports an error (its read timed out)
    # and get_page_content returns an error string instead of hanging.
    assert str(out["stuck_nav"]).startswith("Error navigating to ")
    assert "Timeout" in str(out["stuck_nav"])
    assert str(out["stuck_text"]).startswith("Error getting page content: ")
    assert "Timeout" in str(out["stuck_text"])
    assert float(out["stuck_nav_s"]) < 60  # type: ignore[arg-type]
    assert float(out["stuck_text_s"]) < 60  # type: ignore[arg-type]

    # Listing tabs still works while the active tab is unresponsive.
    tabs = str(out["tabs"])
    assert tabs.startswith("Open tabs (")
    assert "(unresponsive)" in tabs
    assert f"{base}/stuck (active)" in tabs

    # Interaction tools fail fast with the liveness probe's timeout; an
    # id of a tree read before the reads that failed, at once.
    assert str(out["click"]).startswith("Error clicking element 1: ")
    assert "get_page_content()" in str(out["click"])
    assert str(out["press"]).startswith("Error pressing key 'End': ")
    assert "Timeout" in str(out["press"])
    assert str(out["scroll"]).startswith("Error scrolling down: ")
    assert "Timeout" in str(out["scroll"])


def _drive_hostile_title(tool: WebUseTool, base: str, out: dict[str, object]) -> None:
    """Hostile ``document.title`` getter: every read is a bounded error."""
    out["ok_tree"] = tool.go_to_url(f"{base}/ok")
    t0 = time.monotonic()
    out["hostile_nav"] = tool.go_to_url(f"{base}/hostile-title")
    out["hostile_nav_s"] = time.monotonic() - t0
    t0 = time.monotonic()
    out["hostile_text"] = tool.get_page_content(text_only=True)
    out["hostile_text_s"] = time.monotonic() - t0
    out["hostile_tabs"] = tool.go_to_url("tab:list")
    # Evaluating the hostile getter left the renderer spinning forever
    # (the while(true) never exits), so the tab is permanently wedged —
    # the agent's documented escape hatch is close_browser(), after
    # which the next call relaunches a fresh browser.
    out["closed"] = tool.close_browser()
    out["recovered"] = tool.go_to_url(f"{base}/ok")


def test_hostile_title_getter_times_out_instead_of_hanging(tmp_path):
    tool = WebUseTool(user_data_dir=str(tmp_path / "prof"), headless=True)
    base, out = _driven(tool, _drive_hostile_title)
    assert str(out["ok_tree"]).startswith("Page: fine page\n")
    assert str(out["hostile_nav"]).startswith("Error navigating to ")
    assert "Timeout" in str(out["hostile_nav"])
    assert str(out["hostile_text"]).startswith("Error getting page content: ")
    assert "Timeout" in str(out["hostile_text"])
    assert float(out["hostile_nav_s"]) < 60  # type: ignore[arg-type]
    assert float(out["hostile_text_s"]) < 60  # type: ignore[arg-type]
    tabs = str(out["hostile_tabs"])
    assert tabs.startswith("Open tabs (")
    assert f"(unresponsive) - {base}/hostile-title (active)" in tabs
    assert str(out["closed"]).startswith("Browser closed")
    assert str(out["recovered"]).startswith("Page: fine page\n")


def _drive_input_wedge(tool: WebUseTool, base: str, out: dict[str, object]) -> None:
    """Handlers that wedge the renderer on our input: watchdog unblocks the call.

    Each wedged raw input call is unblocked by the input watchdog killing
    Chromium; the next ``go_to_url`` must transparently relaunch a fresh
    browser, proving the tool recovers after every kill.
    """
    out["key_tree"] = tool.go_to_url(f"{base}/keywedge")
    t0 = time.monotonic()
    out["press"] = tool.press_key("End")
    out["press_s"] = time.monotonic() - t0
    out["input_tree"] = tool.go_to_url(f"{base}/inputwedge")
    t0 = time.monotonic()
    out["type"] = tool.type_text(1, "x")
    out["type_s"] = time.monotonic() - t0
    out["wheel_tree"] = tool.go_to_url(f"{base}/wheelwedge")
    t0 = time.monotonic()
    out["scroll"] = tool.scroll("down", 1)
    out["scroll_s"] = time.monotonic() - t0
    out["recovered"] = tool.go_to_url(f"{base}/ok")


def test_input_wedging_handlers_are_unblocked_by_watchdog(tmp_path):
    tool = WebUseTool(user_data_dir=str(tmp_path / "prof"), headless=True)
    # A tool that has not launched a browser has no recorded PID: the
    # guard arms the driver-kill fallback, cancelled on exit like any other.
    tool._input_hang_watchdog(lambda: None)
    _base, out = _driven(tool, _drive_input_wedge, _JOIN_TIMEOUT_S + 60)
    assert str(out["key_tree"]).startswith("Page: keywedge\n")
    assert str(out["press"]).startswith("Error pressing key 'End': ")
    assert float(out["press_s"]) < 60  # type: ignore[arg-type]
    assert str(out["input_tree"]).startswith("Page: inputwedge\n")
    assert '[1] textbox "box"' in str(out["input_tree"])
    assert str(out["type"]).startswith("Error typing into element 1: ")
    assert float(out["type_s"]) < 60  # type: ignore[arg-type]
    assert str(out["wheel_tree"]).startswith("Page: wheelwedge\n")
    assert str(out["scroll"]).startswith("Error scrolling down: ")
    assert float(out["scroll_s"]) < 60  # type: ignore[arg-type]
    assert str(out["recovered"]).startswith("Page: fine page\n")


def _drive_jump_wedge(
    moves: list[dict[str, Any]], tool: WebUseTool, base: str, out: dict[str, object]
) -> None:
    """Click a button that wedges the page, from one across an iframe that does not answer.

    *moves* gets an empty entry between the moves of the hover and those of the click.
    """
    out["tree"] = tool.go_to_url(f"{base}/jumpwedge")
    browser = tool._browser_pid
    assert browser is not None
    out["hover"] = tool.click(1, "hover")
    moves.append({})
    t0 = time.monotonic()
    out["click"] = tool.click(2)
    out["click_s"] = time.monotonic() - t0
    out["browser_gone"] = _wait_pid_exit(browser, 10.0)
    out["recovered"] = tool.go_to_url(f"{base}/ok")


def test_a_jump_onto_a_wedging_handler_is_unblocked_by_watchdog(tmp_path):
    """The pointer's jump past an iframe that does not answer is raw input like any other.

    A path over such an iframe ends there and the pointer goes straight
    to its target (the iframe holds the move, the page answers).  A
    target whose own handler wedges the page on that jump holds it too,
    and nothing told the two apart: the glide returned as if a frame had
    held the pointer, its watchdog went with it, and the page stayed
    wedged in a browser nothing relaunched.  The watchdog must end the
    call, as it does for a path that meets the handler on its way.

    The path is the tool's own: the pointer is put on the button on the
    left with a hover, and every way from there to the button on the
    right crosses the iframe.  The moves the tool makes are recorded as
    they start (a hook on the real ``_pointer_step``).
    """
    moves: list[dict[str, Any]] = []
    tool = WebUseTool(user_data_dir=str(tmp_path / "prof"), headless=True)
    with Pause(WebUseTool._pointer_step.__code__, functools.partial(logged, moves)):
        calls = functools.partial(_drive_jump_wedge, moves)
        _base, out = _driven(tool, calls, _JOIN_TIMEOUT_S + 60)
    assert '[1] button "Start"' in str(out["tree"])
    assert '[2] button "Press"' in str(out["tree"])
    assert not str(out["hover"]).startswith("Error"), out["hover"]
    assert str(out["click"]).startswith("Error clicking element 2: ")
    assert float(out["click_s"]) < 60  # type: ignore[arg-type]
    # The click's moves: its path up to the first one over the iframe, then the jump.
    *path, held, jump = moves[moves.index({}) + 1 :]
    first, last = _SILENT_IFRAME_XS
    assert all(move["steps"] == 2 and move["x"] < first for move in path), path
    assert held["steps"] == 2 and first <= held["x"] <= last, held
    left, top, right, bottom = _WEDGING_BUTTON
    assert jump["steps"] == 1 and left <= jump["x"] <= right and top <= jump["y"] <= bottom, jump
    assert out["browser_gone"] is True, "the watchdog left the wedged page's browser running"
    assert str(out["recovered"]).startswith("Page: fine page\n")


def _drive_input_wedge_without_pid(tool: WebUseTool, base: str, out: dict[str, object]) -> None:
    """The pid capture timed out at launch (a tolerated failure): raw input still has a deadline.

    With no pid to signal, the watchdog kills the tool's own driver
    instead; the Chromium it launched exits with it, and the next call
    relaunches both.  The capture's failure (a CDP round trip that the
    browser does not answer right after launch) cannot be provoked on
    a healthy Chromium; the state it leaves behind is set up instead.
    """
    out["key_tree"] = tool.go_to_url(f"{base}/keywedge")
    tool._browser_pid = tool._browser_identity = None
    out["pid"] = tool._browser_pid
    t0 = time.monotonic()
    out["press"] = tool.press_key("End")
    out["press_s"] = time.monotonic() - t0
    out["recovered"] = tool.go_to_url(f"{base}/ok")


def test_input_watchdog_without_a_browser_pid_kills_the_driver(tmp_path):
    tool = WebUseTool(user_data_dir=str(tmp_path / "prof"), headless=True)
    _base, out = _driven(tool, _drive_input_wedge_without_pid)
    assert str(out["key_tree"]).startswith("Page: keywedge\n")
    assert out["pid"] is None
    assert str(out["press"]).startswith("Error pressing key 'End': ")
    assert float(out["press_s"]) < 60  # type: ignore[arg-type]
    assert str(out["recovered"]).startswith("Page: fine page\n")
    # The wedged renderer must go with its browser: on Windows it outlived
    # the killed driver and kept a core busy.
    assert _lingering_browser_processes(tmp_path / "prof") == []


def _driver_pid(tool: WebUseTool) -> int:
    """The pid of the Node driver behind *tool*'s Playwright."""
    return int(tool._playwright._impl_obj._connection._transport._proc.pid)


class _Freeze:
    """Stop one driver (``SIGSTOP``) and resume it for sure, signalling that process alone.

    :meth:`stop` pins the driver as it stops it: a pidfd, where the
    kernel has them, names that process for both signals, whoever holds
    its number later (the tool kills and reaps a driver that does not
    answer); elsewhere a signal goes to the pid only while it is this
    process's unreaped child.  The rescue is armed by the stop itself:
    a timer that resumes the driver *resume_after* seconds into the
    freeze, for a call that would wait for good.  :meth:`resume`
    resumes a driver that is stopped, once, on whichever thread asks
    first; :meth:`end` also ends the rescue, which is joined before the
    pin is given up.
    """

    def __init__(self, resume_after: float = 100.0) -> None:
        self.pid: int | None = None  # the driver, once it was stopped
        self._pidfd: int | None = None
        self._asked = False  # a second stop would find the rescue spent
        self._stopped = False
        self._lock = threading.Lock()
        self._rescue = threading.Timer(resume_after, self.resume)
        self._rescue.daemon = True

    def stop(self, pid: int) -> None:
        """Stop *pid*, a running child of this process, and arm the rescue.

        A stop that fails (the child was reaped, the rescue cannot start)
        raises with the freeze ended as by :meth:`end`: the driver running,
        no rescue, no pin, and ``pid`` set only if the driver was stopped.
        """
        with self._lock:
            assert not self._asked, "a freeze stops one driver, once"
            self._asked = True
        try:
            with self._lock:
                with contextlib.suppress(AttributeError, OSError):  # no pidfds here
                    self._pidfd = os.pidfd_open(pid)
                assert self._signal(pid, signal.SIGSTOP), f"driver {pid} was reaped: none to stop"
                self.pid = pid
                self._stopped = True
            self._rescue.start()
        except BaseException:
            self.end()
            raise

    def resume(self) -> None:
        """Resume the driver if it is stopped."""
        with self._lock:
            if self._stopped:
                self._stopped = False
                assert self.pid is not None
                self._signal(self.pid, signal.SIGCONT)

    def end(self) -> None:
        """Resume the driver, end the rescue and give up the pin."""
        self._rescue.cancel()
        self.resume()
        if self._rescue.ident is not None:
            self._rescue.join(30)
            assert not self._rescue.is_alive(), "the rescue of a frozen driver is still running"
        with self._lock:
            if self._pidfd is not None:
                os.close(self._pidfd)
                self._pidfd = None

    def _signal(self, pid: int, sig: int) -> bool:
        """Send *sig* to the driver *pid*; False once it was reaped (nothing is signalled)."""
        if self._pidfd is None:
            return signal_unreaped_child(pid, sig)
        try:
            signal.pidfd_send_signal(self._pidfd, sig)
        except ProcessLookupError:  # killed and reaped meanwhile
            return False
        return True


class _FrozenDriver:
    """Freeze *tool*'s Node driver (``SIGSTOP``) for the block; resume it on exit.

    A driver that no longer answers is what a stalled ``node run-driver``
    looks like to the tool: alive, its pipes open, every request
    unanswered.  Playwright's own ``timeout`` arguments are enforced by
    that driver, so only a deadline on the Python side can end a read.
    *at* names a Playwright ``_impl`` coroutine function: the freeze then
    lands as that coroutine starts (a :class:`Pause` hook acting at its
    entry, once: the hook is told of its resumptions too), so the read
    it belongs to is the one that must time out, after the reads before
    it answered; without *at* the driver is frozen before the block.
    ``freeze`` is the :class:`_Freeze` of that driver, whose rescue
    resumes it *resume_after* seconds into the freeze for an unbounded
    call.  With *until_its_deadline* the driver answers again as soon as
    the deadline of the frozen call has cancelled it: asyncio's own
    ``Timeout._on_timeout`` of the task that runs *at* is watched, and
    the resume is the loop's next callback after the cancel it makes
    (``deadline_reached`` says that it came to that).  *also* are
    further :class:`Pause` hooks, installed with the one of *at* (the
    helper holds a single monitoring tool id).
    """

    def __init__(
        self,
        tool: WebUseTool,
        at: Any = None,
        resume_after: float = 100.0,
        also: tuple[Pause, ...] = (),
        until_its_deadline: bool = False,
    ) -> None:
        self._pid = _driver_pid(tool)
        self.freeze = _Freeze(resume_after)
        self.deadline_reached = False
        self._task: asyncio.Task[Any] | None = None  # the one that runs *at*
        self._pause = None
        if at is not None:
            pauses = [Pause(at.__code__, self._freeze_at_entry), *also]
            if until_its_deadline:
                on_timeout = vars(timeouts.Timeout)["_on_timeout"].__code__
                pauses.append(Pause(on_timeout, self._resume_at_its_deadline))
            self._pause = Pauses(*pauses)

    def _freeze_at_entry(self, entry: dict[str, Any]) -> bool:
        if self.freeze.pid is None:
            self._task = asyncio.current_task()
            self.freeze.stop(self._pid)
        return False

    def _resume_at_its_deadline(self, entry: dict[str, Any]) -> bool:
        task = entry["self"]._task
        if task is self._task and task is not None and not self.deadline_reached:
            self.deadline_reached = True
            task.get_loop().call_soon(self.freeze.resume)
        return False

    def __enter__(self) -> None:
        if self._pause is None:
            self.freeze.stop(self._pid)
        else:
            self._pause.__enter__()

    def __exit__(self, *exc: object) -> None:
        try:
            if self._pause is not None:
                self._pause.__exit__(*exc)
        finally:
            self.freeze.end()


def _bounded_error(call: Callable[[], str], prefix: str, timeout_ms: int, limit: float) -> str:
    """Run *call* against the frozen driver: its deadline's error, within *limit* seconds."""
    t0 = time.monotonic()
    result = call()
    secs = time.monotonic() - t0
    assert secs < limit, f"a read waited {secs:.0f}s for the stalled driver: {result!r}"
    assert result.startswith(prefix), result
    assert f"Timeout {timeout_ms}ms exceeded" in result, result
    return result


@posix_only("the driver is frozen with SIGSTOP")
def test_reads_return_errors_when_the_driver_stalls(tmp_path):
    """Every page read is bounded on the Python side when the driver stalls.

    ``wait_for_function`` (the title read, the pre-input liveness probe
    and ``wait_for``'s predicate), ``aria_snapshot`` (the tree) and
    ``inner_text`` (the text-only body) pass their timeout to the driver,
    which a stalled driver never enforces: each read waited for good.
    Each must now return the tool's error string after its own deadline.
    A driver that does not even acknowledge the cancel is killed and
    discarded: the next call relaunches, so the page is read again.
    The tree's snapshot is asked for with a short deadline first (2 s):
    a stall there is that read's error, not a busy page's, which would
    be given the usual deadline.
    """
    srv, base = _serve()
    tool = WebUseTool(user_data_dir=str(tmp_path / "prof"), headless=True)
    try:
        assert tool.go_to_url(f"{base}/ok").startswith("Page: fine page\n")
        page_impl = type(tool._page._impl_obj)
        locator_impl = type(tool._page.locator("body")._impl_obj)
        content = "Error getting page content: "
        text_only = functools.partial(tool.get_page_content, text_only=True)
        with _FrozenDriver(tool, at=page_impl.inner_text):  # after the title read answered
            _bounded_error(text_only, content, 10000, 30)
        assert tool.go_to_url(f"{base}/ok").startswith("Page: fine page\n")
        with _FrozenDriver(tool, at=locator_impl.aria_snapshot):  # the tree
            _bounded_error(tool.get_page_content, content, 2000, 30)
        assert tool.go_to_url(f"{base}/ok").startswith("Page: fine page\n")
        with _FrozenDriver(tool):  # the pre-input liveness probe
            _bounded_error(lambda: tool.press_key("End"), "Error pressing key 'End': ", 10000, 30)
        assert tool.go_to_url(f"{base}/ok").startswith("Page: fine page\n")
        with _FrozenDriver(tool):  # the predicate wait, with its own timeout
            waiting = "Error waiting for text 'never': "
            _bounded_error(lambda: tool.wait_for("never", timeout=1), waiting, 1000, 15)
        recovered = tool.go_to_url(f"{base}/ok")
        assert recovered.startswith("Page: fine page\n"), recovered
        assert "hello" in tool.get_page_content(text_only=True)
    finally:
        tool.close()
        srv.shutdown()
        srv.server_close()


def _add_button(tool: WebUseTool, name: str) -> None:
    """Put a button called *name* first on the page; a press of it is logged in the title."""
    tool.evaluate_script(
        "() => document.body.insertAdjacentHTML('afterbegin',"
        f" '<button onclick=\"document.title += \\' {name}\\'\">{name}</button>')"
    )


def _refused_untouched(tool: WebUseTool) -> None:
    """Id 1 is refused, to be read again, and nothing on the page was pressed."""
    result = tool.click(1)
    assert tool.evaluate_script("() => document.title") == "fine page", result
    assert result.startswith("Error clicking element 1: "), result
    assert "get_page_content()" in result, result


@posix_only("the driver is frozen with SIGSTOP")
def test_a_failed_read_of_the_tree_leaves_no_ids(tmp_path):
    """A read of the tree that fails leaves no ids: the page is to be read again.

    An id is the element reference of the snapshot it was read from, and
    a snapshot numbers the references of the document in the tab anew
    (two documents both number from ``e2``).  With the driver stalled
    for the read of the document the tab went to, and back before it is
    given up on, that document was numbered though no tree of it was
    returned: an id of the tab's first document, left in force, pressed
    the button the unseen tree had put first.
    """
    srv, base = _serve()
    tool = WebUseTool(user_data_dir=str(tmp_path / "prof"), headless=True)
    try:
        tool.go_to_url("about:blank")
        tool.evaluate_script("() => { document.body.innerHTML = '<button>old</button>' }")
        assert '[1] button "old"' in tool.get_page_content()
        tool.evaluate_script(f"() => {{ location.href = '{base}/ok' }}")
        deadline = time.monotonic() + 10
        while tool.evaluate_script("() => document.title") != "fine page":
            assert time.monotonic() < deadline, "the tab did not navigate"
            time.sleep(0.1)
        _add_button(tool, "other")
        driver = _driver_pid(tool)
        snapshot = type(tool._page.locator("body")._impl_obj).aria_snapshot
        # Stalled until the snapshot's deadline (5 s) has cancelled it: back before the kill (8 s).
        frozen = _FrozenDriver(tool, at=snapshot, until_its_deadline=True)
        with frozen:
            _bounded_error(tool.get_page_content, "Error getting page content: ", 2000, 30)
        assert frozen.deadline_reached, "the read ended before its deadline cancelled it"
        _refused_untouched(tool)
        assert _driver_pid(tool) == driver, "the driver was killed: nothing was tested"
    finally:
        tool.close()
        srv.shutdown()
        srv.server_close()


def _restore_storage(tool: WebUseTool, base: str) -> str:
    """Carry a localStorage entry into the page (a navigation, then the write)."""
    tool._restore_session(_Session(f"{base}/ok", [], origin=base, local_storage=[["k", "v"]]))
    return "restored" if tool._carried_storage[0] else "Error restoring: nothing was written"


def _stalled_call(tool: WebUseTool, base: str, stalled: str, shot: str) -> tuple[Any, ...]:
    """The ``_FrozenDriver`` argument *at*, the error prefix and the call of a case."""
    page = tool._page
    page_impl, locator_impl = type(page._impl_obj), type(page.locator("body")._impl_obj)
    connect = type(tool._playwright.chromium._impl_obj).connect_over_cdp
    call = functools.partial
    key, press = "Error pressing key 'End': ", call(tool.press_key, "End")
    click, attach = "Error clicking element 1: ", "Error attaching to Chrome at "
    cases: dict[str, tuple[Any, ...]] = {
        # frozen at the key press itself, after the preflight read
        "press_key": (type(page.keyboard._impl_obj).press, key, press),
        "go_to_url": (None, "Error navigating to ", call(tool.go_to_url, f"{base}/ok")),
        "screenshot": (None, "Error taking screenshot: ", call(tool.screenshot, shot)),
        # after the glide: the click (after its hover onto the point), and the hover, themselves
        "click": (locator_impl.click, click, call(tool.click, 1)),
        "hover": (locator_impl.hover, click, call(tool.click, 1, "hover")),
        "pause": (page_impl.wait_for_timeout, key, press),  # the one after the key press
        "attach": (connect, attach, call(tool.attach_to_chrome, "http://127.0.0.1:9")),
        "restore": (page_impl.goto, "Error restoring: ", call(_restore_storage, tool, base)),
    }
    return cases[stalled]


@posix_only("the driver is frozen with SIGSTOP")
@pytest.mark.parametrize(
    "stalled",
    ["press_key", "go_to_url", "screenshot", "click", "hover", "pause", "attach", "restore"],
)
def test_input_and_navigation_end_when_the_driver_stalls(tmp_path, stalled):
    """Raw input, navigation and every other driver request end when the driver stalls.

    Chromium's death under the input watchdog reaches the pending key
    press only through the driver, and ``goto``'s timeout is the driver's
    own: with the driver stalled, either call waited until something
    resumed it.  The driver is now killed a grace after each deadline:
    the call returns its error and the next one relaunches both.  (The
    Browser tab's page whose tab id is unknown takes the same failsafe;
    reaching it needs a popup the daemon has not registered yet.)  So
    do the requests whose only deadline was the driver's: a screenshot,
    the click and the hover after the glide, the pause after an input,
    the connect to a Chrome and the navigation that restores
    localStorage (the same call as the fallback navigations).
    """
    srv, base = _serve()
    tool = WebUseTool(user_data_dir=str(tmp_path / "prof"), headless=True)
    try:
        assert tool.go_to_url(f"{base}/ok").startswith("Page: fine page\n")
        driver = _driver_pid(tool)
        at, prefix, call = _stalled_call(tool, base, stalled, str(tmp_path / "shot.png"))
        t0 = time.monotonic()
        with _FrozenDriver(tool, at=at, resume_after=60.0):
            result = call()
        secs = time.monotonic() - t0
        assert result.startswith(prefix) and secs < 50, f"{secs:.0f}s: {result[:200]!r}"
        assert tool.go_to_url(f"{base}/ok").startswith("Page: fine page\n")
        assert _driver_pid(tool) != driver
    finally:
        tool.close()
        srv.shutdown()
        srv.server_close()


def _freeze_first_driver(freeze: _Freeze, entry: dict[str, Any]) -> bool:
    """A :class:`Pause` hook on the transport's read loop: SIGSTOP the first driver started."""
    if freeze.pid is None:
        freeze.stop(entry["self"]._proc.pid)
    return False


@posix_only("the driver is frozen with SIGSTOP")
def test_a_driver_that_stalls_while_starting_fails_the_start(tmp_path):
    """A new driver that never answers its handshake is killed, and the call says so.

    ``start()`` returns once the driver it spawned has answered: with
    that driver stalled from its first moment, the first tool call
    waited until something resumed it.
    """
    srv, base = _serve()
    tool = WebUseTool(user_data_dir=str(tmp_path / "prof"), headless=True)
    transport = importlib.import_module(f"{web_stealth.playwright_package()}._impl._transport")
    freeze = _Freeze(resume_after=60.0)  # armed as the driver is stopped
    try:
        t0 = time.monotonic()
        hook = functools.partial(_freeze_first_driver, freeze)
        with Pause(transport.PipeTransport.run.__code__, hook):
            result = tool.go_to_url(f"{base}/ok")
        secs = time.monotonic() - t0
        assert freeze.pid is not None and secs < 50, f"{secs:.0f}s: {result[:200]!r}"
        assert result.startswith("Error navigating to "), result[:200]
        assert tool.go_to_url(f"{base}/ok").startswith("Page: fine page\n")
    finally:
        freeze.end()
        tool.close()
        srv.shutdown()
        srv.server_close()


def _freeze_driver_as_it_is_spawned(freeze: _Freeze, hold: float, entry: dict[str, Any]) -> bool:
    """A :class:`Pause` hook on asyncio's process object, made as a spawn returns.

    SIGSTOP the first driver spawned, and keep it from the start that
    spawned it for *hold* seconds more.
    """
    if freeze.pid is None:
        freeze.stop(entry["transport"].get_pid())
        time.sleep(hold)
    return False


@posix_only("the driver is frozen with SIGSTOP")
def test_a_driver_kept_after_the_starts_deadline_is_killed_all_the_same(tmp_path, monkeypatch):
    """A start that has its driver only after the deadline still ends when that driver is silent.

    The start keeps the process it spawned once the spawn has returned.
    The watchdog found none at the deadline and was spent: the driver,
    kept a moment later and never answering, was waited for for good.
    """
    monkeypatch.setattr(web_use_tool, "_DRIVER_START_SECS", 2.0)
    srv, base = _serve()
    tool = WebUseTool(user_data_dir=str(tmp_path / "prof"), headless=True)
    freeze = _Freeze(resume_after=20.0)  # armed as the driver is stopped
    try:
        t0 = time.monotonic()
        hook = functools.partial(_freeze_driver_as_it_is_spawned, freeze, 3.0)
        with Pause(asyncio.subprocess.Process.__init__.__code__, hook):
            result = tool.go_to_url(f"{base}/ok")
        secs = time.monotonic() - t0
        assert freeze.pid is not None and secs < 12, f"{secs:.0f}s: {result[:200]!r}"
        assert result.startswith("Error navigating to "), result[:200]
        assert tool.go_to_url(f"{base}/ok").startswith("Page: fine page\n")
    finally:
        freeze.end()
        tool.close()
        srv.shutdown()
        srv.server_close()


def _stop_first_driver(started: list[int], entry: dict[str, Any]) -> bool:
    """A :class:`Pause` hook on the transport's read loop: the Stop, once the first driver runs."""
    if not started:
        started.append(entry["self"]._proc.pid)
        raise ToolCallInterrupted
    return False


@posix_only("the driver is this process's child, reaped before the call returns")
def test_stop_while_the_driver_starts_ends_that_driver(tmp_path):
    """A Stop landing while a new driver starts takes that driver with it.

    No Playwright object exists before ``start()`` returns: the driver
    the Stop left running was owned by nothing, and no ``close()``
    ended it.
    """
    tool = WebUseTool(user_data_dir=str(tmp_path / "prof"), headless=True)
    transport = importlib.import_module(f"{web_stealth.playwright_package()}._impl._transport")
    started: list[int] = []
    stop = functools.partial(_stop_first_driver, started)
    try:
        with Pause(transport.PipeTransport.run.__code__, stop), pytest.raises(ToolCallInterrupted):
            tool.go_to_url("http://127.0.0.1:9/")
        assert started and not pid_alive(started[0]), "the driver outlived the Stop"
    finally:
        tool.close()
        for pid in started:  # a driver that did outlive it is still this process's child
            signal_unreaped_child(pid, signal.SIGKILL)


def _resume_then_let_go(
    srv: _Server, late: Pause, freeze: _Freeze, wait_until_over: Callable[[], object]
) -> None:
    """Resume the driver once its watchdog is held at *late*; let the watchdog go under ``/held``.

    The other thread of the late-watchdog test: the call the watchdog
    guards ends once the driver answers again, and the watchdog is let
    go only when the next call's request has reached the server, which
    answers once the watchdog is over (*wait_until_over*, which raises
    when it is not).  A wait that runs out raises too; one that the end
    of the test woke (``held_cancelled``) is the last thing done.
    """
    try:
        assert late.paused.wait(60), "the watchdog did not fire"
        if not srv.held_cancelled.is_set():
            freeze.resume()
            assert srv.held_arrived.wait(60), "the next call's request did not arrive"
            if not srv.held_cancelled.is_set():
                late.release()
                wait_until_over()
    finally:
        srv.held_go.set()


def _its_watchdog_fires(
    operation: str, fired: list[threading.Thread], entry: dict[str, Any]
) -> bool:
    """A :class:`Pause` matching: the watchdog of *operation*, whose thread is noted in *fired*."""
    if entry["operation"] != operation:
        return False
    fired.append(threading.current_thread())
    return True


class _ThreadErrors:
    """What ended each thread whose ``run`` raised, from now until :meth:`remove`.

    ``threading.excepthook`` is the interpreter's own report of such a
    thread, made on that thread before it is over: the hook found here
    is still called, and :meth:`remove` puts it back.
    """

    def __init__(self) -> None:
        self.raised: dict[threading.Thread, BaseException] = {}
        self._outer = threading.excepthook
        threading.excepthook = self._note

    def _note(self, args: threading.ExceptHookArgs) -> None:
        if args.thread is not None and args.exc_value is not None:
            self.raised[args.thread] = args.exc_value
        self._outer(args)

    def remove(self) -> None:
        """Put back the hook that was there."""
        threading.excepthook = self._outer


@pytest.fixture
def thread_errors(request: pytest.FixtureRequest) -> _ThreadErrors:
    """What ends a thread with an exception while the test runs, for :func:`_joined`."""
    errors = _ThreadErrors()
    request.addfinalizer(errors.remove)
    return errors


def _joined(fired: list[threading.Thread], errors: _ThreadErrors) -> None:
    """Join the watchdog's thread: the one that was held must be over within 30 s.

    A thread that an exception ended is no watchdog that did its work:
    what it raised (noted in *errors*) is raised again here.
    """
    fired[0].join(30)
    assert not fired[0].is_alive(), "the watchdog is still running"
    error = errors.raised.get(fired[0])
    if error is not None:
        raise error


def _end_as_the_task(over: Future[None], task: asyncio.Task[Any]) -> None:
    """End *over* the way *task* ended: cancelled, with its error, or with nothing."""
    error = None if task.cancelled() else task.exception()
    if task.cancelled():
        over.cancel()
    elif error is not None:
        over.set_exception(error)
    else:
        over.set_result(None)


def _its_recovery_starts(
    svc: BrowserTabService, tab: str | None, over: Future[None], entry: dict[str, Any]
) -> bool:
    """A :class:`Pause` matching: the recovery of *tab* by *svc*, on the daemon's loop.

    *over* ends as the task that runs this recovery does, and no other.
    """
    if entry["self"] is not svc or entry["tab_id"] != tab:
        return False
    task = asyncio.current_task()
    assert task is not None
    task.add_done_callback(functools.partial(_end_as_the_task, over))
    return True


# Per kind of watchdog: where its recovery starts, and the name it logs for the call.
_WATCHDOGS: dict[str, tuple[Any, str | None]] = {
    "failsafe": (_kill_driver, "Raw browser input"),
    "navigation": (_kill_driver, "Navigation"),
    "no_pid": (_kill_driver, "Raw browser input"),
    "browser": (_watchdog_kill, "Raw browser input"),
    "attached": (_kill_driver, "Raw input to the attached Chrome"),
    "close": (_kill_driver, "Graceful browser close"),
    "live": (BrowserTabService._interrupt, None),
}
# A script that is still running while the server holds its request.
_HELD_SCRIPT = (
    "() => { const x = new XMLHttpRequest(); x.open('GET', '/held', false); x.send();"
    " return x.status; }"
)


@posix_only("the driver is frozen with SIGSTOP")
@pytest.mark.parametrize("kind", list(_WATCHDOGS))
def test_a_watchdog_that_fired_as_its_call_ended_spares_the_next_call(
    tmp_path, kind, thread_errors
):
    """A watchdog whose call ended while it fired leaves the next call alone.

    Reviews R1 and R2: ``cancel()`` cannot stop a timer whose thread is
    already in its body, and the Browser tab's recovery runs later
    still, on the daemon's loop.  The driver stalls until the watchdog
    of the call (a key press, a navigation, a close) is held where its
    recovery starts, then answers again, so the call ends.  The
    watchdog is let go while the next call waits for ``/held``, and is
    over (its thread joined, the task of the daemon's recovery done
    without an error) before that is answered: it used to kill the
    driver or Chromium under the next call, or stop its script.
    """
    srv, base = _serve()
    svc = BrowserTabService(MemoryPrinter(), tmp_path / "tab") if kind == "live" else None
    chrome = _UserChrome(tmp_path / "chrome", f"{base}/ok") if kind == "attached" else None
    tool = WebUseTool(user_data_dir=str(tmp_path / "prof"), headless=True, live_browser=svc)
    held, name = _WATCHDOGS[kind]
    fired: list[threading.Thread] = []
    over: Future[None] = Future()
    late: Pause | None = None
    other: _Helper | None = None
    try:
        if chrome is not None:
            assert tool.attach_to_chrome(chrome.url).startswith("Page: fine page\n")
        assert tool.go_to_url(f"{base}/ok").startswith("Page: fine page\n")
        if svc is not None:
            tool.show_browser()
            assert tool._live and tool._live_tab_id() is not None
        driver, browser = _driver_pid(tool), tool._browser_pid
        if kind in ("no_pid", "close"):  # the pid capture at launch timed out: tolerated
            tool._browser_pid = tool._browser_identity = None
        call: Callable[[], str] = functools.partial(tool.press_key, "End")
        at = type(tool._page.keyboard._impl_obj).press
        if kind == "navigation":
            at, call = type(tool._page._impl_obj).goto, functools.partial(tool.go_to_url, base)
        elif kind == "close":
            at, call = type(tool._context._impl_obj).close, tool.close_browser
        wait_until_over: Callable[[], object]
        if svc is None:  # a timer's thread: over once it is joined
            assert name is not None
            late = Pause(held.__code__, functools.partial(_its_watchdog_fires, name, fired))
            wait_until_over = functools.partial(_joined, fired, thread_errors)
        else:  # a task of the daemon's loop: over once it is done, and its error is raised
            starts = functools.partial(_its_recovery_starts, svc, tool._live_tab_id(), over)
            late = Pause(held.__code__, starts)
            wait_until_over = functools.partial(over.result, 30)
        frozen = _FrozenDriver(tool, at=at, also=(late,))
        other = _Helper(_resume_then_let_go, srv, late, frozen.freeze, wait_until_over)
        other.start()
        with frozen:
            call()
            assert late.paused.is_set(), "the call ended before its watchdog fired"
            if kind == "live":
                after = tool.evaluate_script(_HELD_SCRIPT)
            else:
                after = tool.go_to_url(f"{base}/held")
            other.ended()
        assert after.startswith("200" if kind == "live" else "Page: fine page\n"), after
        assert over.done() if kind == "live" else not fired[0].is_alive()
        assert _driver_pid(tool) == driver and pid_alive(driver)
        if kind == "browser":
            assert browser is not None and pid_alive(browser), "the late watchdog killed Chromium"
    finally:
        # The helper is woken from whichever wait it is in, does nothing more
        # and is over before the server goes; so is a watchdog still held.
        srv.held_cancelled.set()
        if late is not None:
            late.paused.set()
            late.release()
        srv.held_arrived.set()
        srv.held_go.set()
        try:
            if other is not None:
                other.ended()
        finally:
            tool.close()
            if svc is not None:
                svc.shutdown()
            if chrome is not None:
                chrome.stop()
            srv.shutdown()
            srv.server_close()


def _drain_once_returned(
    blocked: threading.Event, returned: threading.Event, pipe: int, size: int, out: dict[str, bool]
) -> None:
    """Empty the log pipe once the navigation has returned, or 15 s after it blocked; say which."""
    if blocked.wait(60):
        out["returned_while_blocked"] = returned.wait(15)
    os.read(pipe, size)


def _is_the_watchdogs_message(record: logging.LogRecord) -> bool:
    """A filter of the full log sink: the warning of the watchdog that kills the driver."""
    return record.funcName == _kill_driver.__name__


@posix_only("the driver is frozen with SIGSTOP")
@pytest.mark.timeout(600)  # a write to the full pipe that nothing drains would wait for good
def test_a_finished_navigation_does_not_wait_for_its_watchdogs_log_message(
    tmp_path, thread_errors
):
    """A navigation that has ended returns while its watchdog is blocked in the log.

    Review R1 of the second round: the watchdog wrote its message
    holding the lock that the navigation's end takes, so a log sink
    nobody drains (a full pipe behind a real handler) held the finished
    call for good.  The driver stalls until the watchdog's message
    enters that sink, then answers: the navigation must return its page
    while the watchdog's thread is still in the write, and the
    watchdog, once the pipe is drained, must leave the driver alone.

    Only the watchdog's message goes to the full sink (any other
    warning of the tool would block its thread there as well), and the
    sink is installed once the browser runs and the thread that drains
    it has started.
    """
    srv, base = _serve()
    tool = WebUseTool(user_data_dir=str(tmp_path / "prof"), headless=True)
    log = logging.getLogger(WebUseTool.__module__)
    reader, writer = os.pipe()
    os.set_blocking(writer, False)
    size = 0
    with contextlib.suppress(BlockingIOError):
        while True:
            size += os.write(writer, b"x" * 4096)
    os.set_blocking(writer, True)
    sink = logging.StreamHandler(os.fdopen(writer, "w"))
    sink.setLevel(logging.WARNING)
    sink.addFilter(_is_the_watchdogs_message)
    writing: list[threading.Thread] = []
    blocked, returned = threading.Event(), threading.Event()
    out: dict[str, bool] = {}
    drainer = _Helper(_drain_once_returned, blocked, returned, reader, size, out)
    try:
        assert tool.go_to_url(f"{base}/ok").startswith("Page: fine page\n")
        driver = _driver_pid(tool)

        def message_enters_the_sink(entry: dict[str, Any]) -> bool:
            if entry["self"] is sink and not writing:
                writing.append(threading.current_thread())
                frozen.freeze.resume()
                blocked.set()
            return False

        entering = Pause(logging.StreamHandler.emit.__code__, message_enters_the_sink)
        frozen = _FrozenDriver(tool, at=type(tool._page._impl_obj).goto, also=(entering,))
        drainer.start()
        log.addHandler(sink)
        with frozen:
            result = tool.go_to_url(f"{base}/ok")
            still_writing = bool(writing) and writing[0].is_alive()
            returned.set()
            drainer.ended()
        assert out.get("returned_while_blocked") and still_writing, "the call waited for the log"
        assert result.startswith("Page: fine page\n"), result
        _joined(writing, thread_errors)
        assert tool.go_to_url(f"{base}/ok").startswith("Page: fine page\n")
        assert _driver_pid(tool) == driver and pid_alive(driver)
    finally:
        # No further message; the reader, woken, empties the pipe, which lets a
        # thread out of its write.  The pipe is closed once both are over.
        log.removeHandler(sink)
        blocked.set()
        returned.set()
        try:
            drainer.ended()
            if writing:
                _joined(writing, thread_errors)
        finally:
            if not (drainer.is_alive() or any(thread.is_alive() for thread in writing)):
                sink.stream.close()
                os.close(reader)
            tool.close()
            srv.shutdown()
            srv.server_close()


def _stop_in(thread: int, _entry: dict[str, Any]) -> bool:
    """A :class:`Pause` hook: raise the Stop in *thread* at the entry of the hooked function."""
    if threading.get_ident() == thread:
        raise ToolCallInterrupted
    return False


class _StopWhileTimerStarts:
    """Inject a Stop into the thread as its ``threading.Thread.start`` returns.

    A ``sys.monitoring`` hook on the real ``Thread.start`` (nothing is
    replaced; the tool id is this module's own, ``Pause`` holds 3): the
    ``ToolCallInterrupted`` the daemon's Stop injects then lands once
    the watchdog's thread exists and before the guarded operation runs,
    the window in which a context-manager guard loses its ``__exit__``.
    *arming*, another code object, is hooked instead of ``Thread.start``:
    the event loop's ``call_later``, whose return is the same window
    for a loop timer.  Only the thread that entered the block is stopped.
    """

    _TOOL = 4
    _RETURN = sys.monitoring.events.PY_RETURN

    def __init__(self, arming: CodeType = threading.Thread.start.__code__) -> None:
        self._arming = arming
        self._thread = threading.get_ident()

    def __enter__(self) -> None:
        sys.monitoring.use_tool_id(self._TOOL, "kiss.tests stop while a timer starts")
        sys.monitoring.register_callback(self._TOOL, self._RETURN, self._inject)
        sys.monitoring.set_local_events(self._TOOL, self._arming, self._RETURN)

    def __exit__(self, *exc: object) -> None:
        sys.monitoring.set_local_events(self._TOOL, self._arming, 0)
        sys.monitoring.register_callback(self._TOOL, self._RETURN, None)
        sys.monitoring.free_tool_id(self._TOOL)

    def _inject(self, code: Any, offset: int, retval: Any) -> None:
        if threading.get_ident() == self._thread:
            inject_async_exception(self._thread, ToolCallInterrupted)


def test_stop_while_a_watchdog_starts_leaves_it_disarmed(tmp_path):
    """A Stop landing as a watchdog timer starts must not leave it armed.

    The input watchdog kills Chromium (or the driver) and the driver-stop
    watchdog kills the driver when their guarded call outlives the
    deadline.  A ``ToolCallInterrupted`` injected while the timer was
    being started unwound without the cancel: the timer then fired under
    whatever ran next and killed its browser or driver.  The operation is
    never run; the browser and the driver must both survive their
    deadlines and keep serving the tool.
    """
    srv, base = _serve()
    tool = WebUseTool(user_data_dir=str(tmp_path / "prof"), headless=True)
    try:
        assert tool.go_to_url(f"{base}/ok").startswith("Page: fine page\n")
        browser_pid = tool._browser_pid
        assert browser_pid is not None
        playwright = tool._playwright
        driver_pid = _driver_pid(tool)
        ran = False

        def operation() -> None:
            nonlocal ran
            ran = True

        with _StopWhileTimerStarts(), pytest.raises(ToolCallInterrupted):
            tool._input_hang_watchdog(operation, 0.3)
        assert not ran
        time.sleep(1.0)
        assert pid_alive(browser_pid), "the input watchdog fired after the Stop"
        assert tool.get_page_content(text_only=True).startswith("Page: fine page\n")

        with _StopWhileTimerStarts(), pytest.raises(ToolCallInterrupted):
            _stop_playwright(playwright)
        time.sleep(_DRIVER_STOP_SECS + 1.0)
        assert tool._playwright is playwright
        assert pid_alive(driver_pid), "the driver-stop watchdog fired after the Stop"
        assert tool.get_page_content(text_only=True).startswith("Page: fine page\n")

        # Review R8: the kill timer of a CDP call is a loop timer, armed
        # by ``loop.call_later``; a Stop landing as it returns (the timer
        # registered, its handle not yet held) must leave it inert.  The
        # loop turns again under the next read, past the timer's
        # deadline: that read must succeed and the driver outlive it.
        page = tool._page
        with (
            _StopWhileTimerStarts(type(page._loop).call_later.__code__),
            pytest.raises(ToolCallInterrupted),
        ):
            _cdp_call(page, page._impl_obj.evaluate("1"), timeout_secs=0.1)
        time.sleep(0.1 + _CDP_CALL_TIMEOUT_SECS + 0.5)
        assert tool.get_page_content(text_only=True).startswith("Page: fine page\n")
        assert tool._playwright is playwright
        assert pid_alive(driver_pid), "the cancelled-call kill timer fired after the Stop"
    finally:
        tool.close()
        srv.shutdown()
        srv.server_close()


class _StopAsTheDriverIsSpawned(_StopWhileTimerStarts):
    """Inject the Stop as the real ``asyncio.create_subprocess_exec`` returns the first driver.

    The driver runs by then and the transport that asked for it has not
    kept it yet.  ``spawned`` receives its pid.
    """

    def __init__(self, spawned: list[int]) -> None:
        super().__init__(asyncio.create_subprocess_exec.__code__)
        self._spawned = spawned

    def _inject(self, code: Any, offset: int, retval: Any) -> None:
        if threading.get_ident() == self._thread and not self._spawned:
            self._spawned.append(retval.pid)
            super()._inject(code, offset, retval)


@posix_only("the driver is this process's child, reaped before the call returns")
def test_stop_as_the_driver_is_spawned_ends_that_driver(tmp_path):
    """A Stop landing before the transport keeps its new driver takes the driver with it (S18/F3).

    The transport names the driver's process once the call that spawned
    it has returned to it.  Stopped in between, the start left a running
    driver that nothing named: no ``close()`` ended it.  The next call
    starts a driver of its own.
    """
    srv, base = _serve()
    tool = WebUseTool(user_data_dir=str(tmp_path / "prof"), headless=True)
    spawned: list[int] = []
    try:
        with _StopAsTheDriverIsSpawned(spawned), pytest.raises(ToolCallInterrupted):
            tool.go_to_url(f"{base}/ok")
        assert spawned and not pid_alive(spawned[0]), "the driver outlived the Stop"
        assert tool.go_to_url(f"{base}/ok").startswith("Page: fine page\n")
    finally:
        tool.close()
        srv.shutdown()
        srv.server_close()
        for pid in spawned:  # a driver that did outlive it is still this process's child
            signal_unreaped_child(pid, signal.SIGKILL)


async def _navigate_inside_a_loop() -> str:
    """Use the tool where Playwright refuses to start: on a thread whose event loop runs."""
    tool = WebUseTool(ephemeral=True, headless=True)
    try:
        return tool.go_to_url("data:text/html,hello")
    finally:
        tool.close()


def test_a_start_refused_before_it_has_a_driver_is_reported_as_it_is():
    """A start that fails with no connection yet, hence no driver to end, keeps its own error."""
    assert "Playwright Sync API inside the asyncio loop" in asyncio.run(_navigate_inside_a_loop())


class _StopAtTheFirstReturn(_StopWhileTimerStarts):
    """Inject the Stop as the hooked code first returns: the start is then ended undisturbed."""

    _injected = False

    def _inject(self, code: Any, offset: int, retval: Any) -> None:
        if not self._injected and threading.get_ident() == self._thread:
            self._injected = True
            super()._inject(code, offset, retval)


class _SigintAtTheFirstReturn(_StopAtTheFirstReturn):
    """Send this process a ``SIGINT`` there instead: ``KeyboardInterrupt`` is raised on the spot."""

    def _inject(self, code: Any, offset: int, retval: Any) -> None:
        if not self._injected and threading.get_ident() == self._thread:
            self._injected = True
            signal.raise_signal(signal.SIGINT)


def _stop_registering_a_pidfd(thread: int, entry: dict[str, Any]) -> bool:
    """A :class:`Pause` hook on the loop's ``_add_reader``: the Stop, as a child's pidfd goes in."""
    if threading.get_ident() == thread and getattr(entry["callback"], "__name__", "") == "_do_wait":
        inject_async_exception(thread, ToolCallInterrupted)
    return False


def _open_descriptors() -> set[tuple[int, int, int]]:
    """The descriptors the process holds, each as its number and the file it is open on.

    Garbage from earlier tests is collected first, so what it closes is closed before.
    The descriptor ``os.listdir`` opens on ``/dev/fd`` is closed again when listed.
    """
    gc.collect()
    descriptors = set()
    for name in os.listdir("/dev/fd"):
        try:
            status = os.fstat(int(name))
        except OSError:
            continue
        descriptors.add((int(name), status.st_dev, status.st_ino))
    return descriptors


def _left_open(
    opened: set[tuple[int, int, int]], within: float = 5.0
) -> set[tuple[int, int, int]]:
    """The descriptors that stay open beside *opened*: in every listing of *within* seconds.

    Another thread of the process may have a file open for a moment: the sampler of the
    machine's load, which the daemon of an earlier test started, reads ``/proc`` every few
    seconds, and on a busy machine a listing finds it at that.  A leak stays open, so it is
    in every listing; the wait is taken only when a listing shows a descriptor more.
    """
    left = _open_descriptors() - opened
    deadline = time.monotonic() + within
    while left and time.monotonic() < deadline:
        time.sleep(0.02)
        left &= _open_descriptors()
    return left


@posix_only("the open descriptors of the process are listed in /dev/fd")
def test_only_a_descriptor_that_stays_open_is_left_open(tmp_path):
    """A file another thread closes a moment later is no leak; one that stays open is."""
    path = tmp_path / "read"
    path.write_text("")
    opened = _open_descriptors()
    brief = path.open()
    closing = threading.Timer(0.2, brief.close)
    closing.start()
    assert _left_open(opened) == set()
    closing.join()
    with path.open() as kept:
        status = os.fstat(kept.fileno())
        assert _left_open(opened, 0.2) == {(kept.fileno(), status.st_dev, status.st_ino)}


def _stop_a_start(tool: WebUseTool, hook: Callable[[], Any], stop: type[BaseException]) -> None:
    """Start *tool*'s driver under a new *hook*, which interrupts that start once, with *stop*."""
    began = time.monotonic()
    with hook(), pytest.raises(stop):
        tool._start_playwright()
    assert time.monotonic() - began < _DRIVER_START_SECS, "the Stop waited for the start's watchdog"


@posix_only("the open descriptors of the process are listed in /dev/fd")
@pytest.mark.parametrize(
    ("stop", "stopped_as"),
    [
        (KeyboardInterrupt, "the driver is looked up"),
        pytest.param(
            ToolCallInterrupted,
            "its pidfd is being registered",
            marks=pytest.mark.skipif(
                not hasattr(os, "pidfd_open"), reason="asyncio watches a child by pidfd on Linux"
            ),
        ),
        (KeyboardInterrupt, "the driver is spawned"),
        (KeyboardInterrupt, "its pipes are being connected"),
        (ToolCallInterrupted, "the handshake is being sent"),
        (KeyboardInterrupt, "the driver answers"),
        (KeyboardInterrupt, "the start returns"),
    ],
)
def test_a_stopped_start_gives_back_what_it_opened(stop, stopped_as, caplog):
    """Wherever a start is interrupted, no descriptor stays open and the thread can start again.

    The start's event loop was left as the Stop found it.  The loop's
    child watcher holds a descriptor on the driver that only the loop's
    own reap closes (a pidfd): reaped in the loop's place, each stopped
    start left one open for the life of the process (review of S18/F3).
    A start stopped as it returned left its loop running under the
    thread, where every later start was refused.  The driver's first
    answer finds the handshake's request waiting, a task of the loop
    that has to end with it: asyncio reports one left pending, and a
    driver reaped behind its back, in its log.  The loop's first turn
    ends with the driver spawned and asyncio about to connect its
    pipes: cancelled there, asyncio never reports the driver's exit to
    one who waits for it.

    The daemon's Stop is held back until the start has returned,
    wherever it is injected (C1).  Raised on the spot, it left open the
    pidfd asyncio had opened on the driver and not yet registered with
    its loop; and one raised in the task that sends the handshake
    stayed with that task: the start waited out its watchdog and failed
    with another error.  Nothing holds back the ``KeyboardInterrupt``
    of a ``SIGINT``, so the other starts are interrupted by one: each
    is still ended as it was found.
    """
    package = web_stealth.playwright_package()
    transport = importlib.import_module(f"{package}._impl._transport")
    manager = importlib.import_module(f"{package}.sync_api._context_manager")
    hook: Callable[[], Any]
    if stopped_as == "its pidfd is being registered":
        add_reader = vars(selector_events.BaseSelectorEventLoop)["_add_reader"]
        registering = functools.partial(_stop_registering_a_pidfd, threading.get_ident())
        hook = functools.partial(Pause, add_reader.__code__, registering)
    else:
        returning = {
            "the driver is looked up": transport.compute_driver_executable,
            "the driver is spawned": asyncio.create_subprocess_exec,
            "its pipes are being connected": vars(asyncio.BaseEventLoop)["_run_once"],
            "the handshake is being sent": transport.Transport.serialize_message,
            "the driver answers": transport.Transport.deserialize_message,
            "the start returns": manager.PlaywrightContextManager.__enter__,
        }[stopped_as]
        injector = _StopAtTheFirstReturn if stop is ToolCallInterrupted else _SigintAtTheFirstReturn
        hook = functools.partial(injector, returning.__code__)
    tool = WebUseTool(ephemeral=True, headless=True)
    # Python's own handler, whatever the launcher left: a background job inherits SIGINT ignored.
    handler = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        _stop_a_start(tool, hook, stop)  # what the process opens once is open after this one
        opened = _open_descriptors()
        for _ in range(3):
            _stop_a_start(tool, hook, stop)
        # Compared as sets: what another test's thread closes meanwhile is no leak (F3 of 12-14),
        # nor is what such a thread has open for a moment (:func:`_left_open`).
        # The collection also reports a pending task, which is reported when it is collected.
        assert _left_open(opened) == set(), "the stopped starts left descriptors open"
        assert [record.getMessage() for record in caplog.records if record.name == "asyncio"] == []
        tool._start_playwright()
        assert pid_alive(_driver_pid(tool))
    finally:
        signal.signal(signal.SIGINT, handler)
        tool.close()


@posix_only("the driver is frozen with SIGSTOP")
def test_stop_while_discarding_a_stalled_driver_loses_neither_process(tmp_path):
    """A Stop in the discard's wait for Chromium's exit leaves no process behind.

    The discard had forgotten the driver and the browser's pid before it
    waited: the Stop skipped the driver's stop, no later ``close()`` could
    find either, and both ran on.
    """
    srv, base = _serve()
    tool = WebUseTool(user_data_dir=str(tmp_path / "prof"), headless=True)
    try:
        assert tool.go_to_url(f"{base}/ok").startswith("Page: fine page\n")
        driver, browser = _driver_pid(tool), tool._browser_pid
        assert browser is not None
        stop = Pause(_wait_pid_exit.__code__, functools.partial(_stop_in, threading.get_ident()))
        with _FrozenDriver(tool), stop, pytest.raises(ToolCallInterrupted):
            tool._discard_dead_driver(close_live_tab=False, why="did not answer")
    finally:
        tool.close()
        srv.shutdown()
        srv.server_close()
    assert _wait_pid_exit(driver, 10.0), "the driver outlived the interrupted discard and close()"
    assert _wait_pid_exit(browser, 10.0), "Chromium outlived the interrupted discard and close()"


def _stop_once_held(srv: _Server, thread: int, disarming: threading.Lock) -> None:
    """Inject a Stop into *thread* once its navigation waits for ``/held``, then answer it.

    No Stop once the navigation is over: ``held_cancelled`` is set under
    *disarming*, which is held here from the check of it to the injection.
    """
    if srv.held_arrived.wait(60):
        with disarming:
            if not srv.held_cancelled.is_set():
                inject_async_exception(thread, ToolCallInterrupted)
    srv.held_go.set()


def _stop_waiting_for_the_page(tool: WebUseTool, srv: _Server) -> None:
    """Stop *tool*'s navigation while the loop waits in its select for ``/held``."""
    disarming = threading.Lock()
    stopper = _Helper(_stop_once_held, srv, threading.get_ident(), disarming)
    stopper.start()
    try:
        with pytest.raises(ToolCallInterrupted):
            tool.go_to_url(f"{srv.base}/held")
    finally:
        # A Stop is injected before this, or never: one that was is raised here, on
        # this thread, not in what the test does next.
        assert disarming.acquire(timeout=60), "the stopper is still injecting its Stop"
        try:
            srv.held_cancelled.set()
        finally:
            disarming.release()
        srv.held_arrived.set()
        stopper.ended(60)


def _take_the_readers_wakeup(armed: list[bool], entry: dict[str, Any]) -> bool:
    """A :class:`Pause` hook on ``Handle._run``: the Stop, as the driver's pipe reader is woken.

    The handle is off the loop's queue by then: the Stop takes the wakeup with it.
    """
    task = getattr(entry["self"]._callback, "__self__", None)
    if armed and isinstance(task, asyncio.Task):
        if getattr(task.get_coro(), "__qualname__", None) == "Connection.run_as_sync":
            armed.clear()
            raise ToolCallInterrupted
    return False


def _stop_as_the_reader_wakes(tool: WebUseTool, srv: _Server) -> None:
    """Stop *tool*'s navigation as the loop runs the wakeup of the driver's pipe reader."""
    taking = functools.partial(_take_the_readers_wakeup, [True])
    with Pause(asyncio.events.Handle._run.__code__, taking), pytest.raises(ToolCallInterrupted):
        tool.go_to_url(f"{srv.base}/ok")


def _rescue(loop: asyncio.AbstractEventLoop, rescued: threading.Event) -> None:
    """Stop *loop* from another thread: the way out of a wait that nothing else ends."""
    rescued.set()
    loop.call_soon_threadsafe(loop.stop)


@pytest.mark.parametrize("stop", [_stop_waiting_for_the_page, _stop_as_the_reader_wakes])
def test_a_stop_mid_call_does_not_break_every_later_call(tmp_path, stop):
    """The next call after a Stop that ended Playwright's event loop relaunches.

    A Stop raised in the sync API's dispatcher greenlet finishes it while
    the driver process lives on: every later call failed with "driver
    exited" for the rest of the task, since the dead-driver check looked
    only at the process.  A Stop landing as the loop runs the handle that
    wakes the driver's pipe reader takes that wakeup with it: the reader
    never runs again, and the discard's ``stop()``, which waits for it
    to see the pipe close, waited for good.  On Windows a Stop landing
    in the loop's select as the completion port answered takes that
    report with it (the read of the driver's pipe): the close of the
    discarded driver's loop, which waits for every report, waited for
    good.

    The sync API of 1.64 keeps that greenlet and runs the loop again for
    the next call.  What a ``finally`` of the stopped call does (any
    call of the sync API, a round trip with a deadline, the release of
    the mouse button) is refused: it would wait on that reader, or run
    a loop the Stop left with a navigation under way, which the call
    after it then took for a sound one and kept.
    """
    srv, base = _serve()
    tool = WebUseTool(user_data_dir=str(tmp_path / "prof"), headless=True)
    rescued = threading.Event()
    try:
        assert tool.go_to_url(f"{base}/ok").startswith("Page: fine page\n")
        driver = _driver_pid(tool)
        rescue = threading.Timer(30.0, _rescue, args=(tool._page._loop, rescued))
        stop(tool, srv)
        rescue.start()
        try:
            with pytest.raises(web_stealth.playwright_api().Error, match="driver exited"):
                tool._page.title()
            with pytest.raises(web_stealth.playwright_api().Error, match="driver exited"):
                _cdp_call(tool._page, functools.partial(tool._page._impl_obj.evaluate, "1"))
            tool._release_mouse()
            assert tool.go_to_url(f"{base}/ok").startswith("Page: fine page\n")
        finally:
            rescue.cancel()
        assert not rescued.is_set(), "a call on the stopped driver waited for good"
        assert _wait_pid_exit(driver, 10.0), "the discarded driver is still running"
    finally:
        srv.held_go.set()
        tool.close()
        srv.shutdown()
        srv.server_close()


def _navigate_then_stop(tool: WebUseTool, srv: _Server) -> asyncio.AbstractEventLoop:
    """On a worker: navigate, then Stop as the reader wakes; return the driver's event loop."""
    assert tool.go_to_url(f"{srv.base}/ok").startswith("Page: fine page\n")
    loop: asyncio.AbstractEventLoop = tool._page._loop
    _stop_as_the_reader_wakes(tool, srv)
    return loop


async def _close_from_an_asyncio_owner(
    tool: WebUseTool, srv: _Server
) -> tuple[asyncio.AbstractEventLoop, int]:
    """Run the Stop on a worker thread, then close *tool* inside this running loop."""
    loop = await asyncio.to_thread(_navigate_then_stop, tool, srv)
    driver = _driver_pid(tool)
    assert tool.close() == "Browser closed."
    return loop, driver


def test_an_asyncio_owner_closes_a_tool_its_worker_stopped(tmp_path):
    """A close inside a running loop ends a driver whose dispatcher a Stop on a worker ended.

    ``stop()`` fails off the worker's thread; closing the stopped loop
    by running it once more raised "Cannot run the event loop while
    another loop is running", and the tool kept its Playwright.
    """
    srv, _base = _serve()
    tool = WebUseTool(user_data_dir=str(tmp_path / "prof"), headless=True)
    try:
        loop, driver = asyncio.run(_close_from_an_asyncio_owner(tool, srv))
        assert tool._playwright is None
        assert loop.is_closed()
        assert _wait_pid_exit(driver, 10.0), "the stopped driver is still running"
    finally:
        tool.close()
        srv.shutdown()
        srv.server_close()
