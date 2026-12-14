# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E: a tab of a Chrome the daemon did not launch, shown as a Browser tab (a mirrored tab).

A real :class:`BrowserTabService` behind a real :class:`AgentServer`, a
real Chromium started with a remote debugging port as "the user's
Chrome", and the real ``WebUseTool.attach_to_chrome``: the tab the tool
adopts is announced on every surface, streamed only while a surface
shows it, takes the viewer's pointer, keyboard, wheel, finger and
address bar, keeps its size, and ends apart from the Chrome tab.  The
last test puts the page's real view (``browserTab.js`` under
``main.css``) in front of the service, to see a picture of other
proportions than the view drawn undistorted and pressed where it shows.

What the Chrome itself says is read from its own HTTP endpoint (the
titles of its tabs) and from its DevTools endpoint (whether a client is
attached to a tab), never from the code under test.

Every branch of the code these tests are for is reached by them or by
the modules that were there before (the service's own tabs, a tool
that is not attached); none needed a test double.
"""

from __future__ import annotations

import functools
import http.server
import io
import json
import logging
import os
import re
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import suppress
from pathlib import Path
from typing import Any

import pytest
from PIL import Image
from playwright.sync_api import sync_playwright
from websockets.exceptions import ConnectionClosed
from websockets.sync.client import connect
from websockets.sync.server import ServerConnection, serve

from kiss.agents.sorcar import tab_mirror, web_stealth, web_use_tool
from kiss.agents.sorcar.tab_mirror import MirrorError, TabGoneError
from kiss.agents.sorcar.web_use_tool import WebUseTool, _DevToolsTab
from kiss.core.processes import kill_process_tree, popen_process_group
from kiss.core.tool_interrupt import ToolCallInterrupted
from kiss.server.browser_tab import BrowserTabService
from kiss.server.frame_flow import MAX_IN_FLIGHT
from kiss.server.server import AgentServer
from kiss.server.standalone_app import playwright_chromium
from kiss.tests.agents.sorcar.test_web_use_tool_attach_stop_wave2 import _stop_once
from kiss.tests.server.frame_picture import picture
from kiss.tests.server.pause import Pause
from kiss.tests.server.test_browser_tab_service import (
    ConnPrinter,
    _browser_pid,
    _click,
    _events,
    _Viewer,
    _wait,
)
from kiss.tests.test_standalone_app_hangs import _trickle

pytestmark = pytest.mark.skipif(
    not (Path.home() / ".cache" / "ms-playwright").is_dir(),
    reason="Playwright browsers not installed",
)

_MEDIA = Path(__file__).resolve().parents[2] / "webapp" / "media"

# The page of the user's Chrome that is mirrored: a field that puts what
# is typed into the title, a red square, a blue button that says when it
# was pressed, and a link that opens another tab.
_BOARD = (
    "<title>Board</title><body style='margin:0;background:#fff'>"
    "<input style='position:fixed;left:40px;top:40px;width:200px;height:30px'"
    " oninput=\"document.title = 'typed:' + this.value\">"
    "<div style='position:fixed;left:200px;top:200px;width:100px;height:100px;"
    "background:#f00'></div>"
    "<button style='position:fixed;left:600px;top:300px;width:120px;height:60px;border:0;"
    "background:#00f' onclick=\"document.title = 'pressed'\"></button>"
    "<a href='/popup' target='_blank' style='position:fixed;left:40px;top:400px'>Open popup</a>"
    "</body>"
)
# A page larger than its window both ways, whose title is how far it is scrolled.
_WIDE = (
    "<title>0,0</title><body style='margin:0'><div style='width:3000px;height:3000px'></div>"
    "<script>addEventListener('scroll', () => { document.title = scrollX + ',' + scrollY; });"
    "</script></body>"
)
# A page that a press keeps busy for three seconds, having said that the press came
# (the site's ``hits`` has ``/pressed`` then): its Chrome answers the press when it is done.
_SLOW = (
    "<title>Slow</title><body style='margin:0;height:100vh' onmousedown=\""
    "const said = new XMLHttpRequest(); said.open('GET', '/pressed', false); said.send();"
    "const end = Date.now() + 3000; while (Date.now() < end) {} document.title = 'Woke'\">"
    "</body>"
)
_PAGES = {
    "/board": _BOARD,
    "/popup": "<title>Popup</title><p>popup</p>",
    "/next": "<title>Next</title><p>next</p>",
    "/wide": _WIDE,
    "/slow": _SLOW,
}
# What a mirror must leave as it is: the page's size, its scale and its window's size.
_SIZE_JS = "[innerWidth, innerHeight, devicePixelRatio, outerWidth, outerHeight].join()"
_PAGE_SIZE_JS = "[innerWidth, innerHeight, devicePixelRatio].join()"

# The browser tab's view (browserTab.js) where the page mounts it, under
# the page's stylesheet, with a square screen of 400x400: `sent` is what
# the view sends to the daemon.
_VIEWER_PAGE = (
    "<body style='margin:0'><div id='content-tab-area' style='width:400px'>"
    "<div class='content-tab-view browser-tab-view'></div></div></body>"
)
_MOUNT_VIEW_JS = """tabId => {
  window.sent = [];
  window.view = BrowserTabView.create(tabId, {send: msg => window.sent.push(msg)});
  document.querySelector('.browser-tab-view').appendChild(window.view.el);
  const bar = window.view.el.querySelector('.browser-toolbar');
  document.getElementById('content-tab-area').style.height = 400 + bar.offsetHeight + 'px';
  window.view.setVisible(true);
}"""
_PICTURE_SHOWN_JS = """() => {
  const img = document.querySelector('.browser-screen img.browser-frame');
  return img.complete && img.naturalWidth > 0;
}"""


class _Site(http.server.BaseHTTPRequestHandler):
    """The pages above; ``hits`` is every path asked for, in order.

    ``/moved/<port>/...`` redirects to the same path of the local port
    *port*, and what is under ``/gone/`` is not found.
    """

    hits: list[str] = []

    def do_GET(self) -> None:  # noqa: N802 - http.server API
        self.hits.append(self.path)
        moved = re.fullmatch(r"/moved/(\d+)(/.*)", self.path)
        body = _PAGES.get(self.path, "<title>missing</title>").encode()
        self.send_response(302 if moved else 404 if self.path.startswith("/gone/") else 200)
        if moved:
            self.send_header("Location", f"http://127.0.0.1:{moved[1]}{moved[2]}")
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - http.server API
        return


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _ask(endpoint: str, method: str, params: dict[str, Any]) -> dict[str, Any]:
    """Ask one DevTools question over a connection of the test's own, closed with the answer."""
    with connect(endpoint, max_size=None, proxy=None) as ws:
        ws.send(json.dumps({"id": 1, "method": method, "params": params}))
        while True:
            reply = json.loads(ws.recv(timeout=10))
            if reply.get("id") == 1:
                result: dict[str, Any] = reply["result"]
                return result


class _UserChrome:
    """A Chromium the user started with a remote debugging port, as it describes itself.

    Without a *display* it has no window (the new headless mode, where
    every tab is drawn); on one, it is an ordinary window.
    """

    def __init__(self, profile: Path, first_url: str, display: str = "") -> None:
        # Asked on a thread of its own: the lookup may start a sync
        # Playwright, which must not share a thread with a tool's.
        with ThreadPoolExecutor(1) as pool:
            executable = pool.submit(playwright_chromium).result(timeout=120)
        if executable is None:
            pytest.skip("Playwright's Chromium is not installed")
        self._profile = profile
        self._port = 0  # set with url by _answers(), from the port the browser published
        self.url = ""
        args = [
            str(executable),
            "--no-sandbox",
            "--no-first-run",
            "--no-default-browser-check",
            "--window-size=1000,700",
            # Port 0: the browser binds a free port itself and publishes it in its profile
            # dir.  A port found free here first is free only until the probe's socket
            # closes: another test process can bind it before the browser does.
            "--remote-debugging-port=0",
            f"--user-data-dir={profile}",
        ]
        env = dict(os.environ)
        if display:
            env["DISPLAY"] = display
        else:
            args.append("--headless=new")
        said = profile.with_name(profile.name + ".stderr")
        with said.open("wb") as stderr:
            self.proc = popen_process_group(
                [*args, first_url], stdout=subprocess.DEVNULL, stderr=stderr, env=env
            )
        try:
            _wait(self._answers, "the user's Chrome to start")
        except AssertionError as late:
            # Nobody has this Chrome to stop it yet: it is not left behind, and one that
            # died is told from one that is slow.
            status = self.proc.poll()
            self.stop()
            state = "still running" if status is None else f"exited with status {status}"
            last = said.read_text(errors="replace")[-2000:]
            raise AssertionError(f"{late} (its process was {state}); it said:\n{last}") from None

    def _get(self, path: str, method: str = "GET") -> str:
        request = urllib.request.Request(self.url + path, method=method)
        with urllib.request.urlopen(request, timeout=10) as reply:
            return str(reply.read().decode())

    def _answers(self) -> bool:
        """Whether the browser answers on the port it published; sets ``url`` to it."""
        try:
            # Missing, empty or, on Windows, refused to a reader (PermissionError) until
            # the browser has written it.
            self._port = int((self._profile / "DevToolsActivePort").read_text().split("\n")[0])
            self.url = f"http://127.0.0.1:{self._port}"
            return bool(self._get("/json/version"))
        except (OSError, ValueError):
            return False

    def tabs(self) -> list[dict[str, Any]]:
        """The tabs the Chrome has open, oldest first."""
        tabs = [t for t in json.loads(self._get("/json/list")) if t["type"] == "page"]
        return tabs[::-1]

    def titles(self) -> list[str]:
        return sorted(tab["title"] for tab in self.tabs())

    def target(self, title: str) -> str:
        """The target id of the tab that shows *title*, waited for."""
        found: list[dict[str, Any]] = _wait(
            lambda: [tab for tab in self.tabs() if tab["title"] == title], f"a tab titled {title}"
        )
        return str(found[0]["id"])

    def open_tab(self, url: str, title: str) -> str:
        """Open *url* in a new tab, in front; its target id once it shows *title*."""
        self._get(f"/json/new?{url}", "PUT")
        return self.target(title)

    def close_tab(self, target_id: str) -> None:
        self._get(f"/json/close/{target_id}")

    def evaluate(self, target_id: str, expression: str) -> Any:
        """What *expression* is in the tab's page."""
        endpoint = f"ws://127.0.0.1:{self._port}/devtools/page/{target_id}"
        answer = _ask(endpoint, "Runtime.evaluate", {"expression": expression})
        return answer["result"].get("value")

    def endpoint(self) -> str:
        """The address of the Chrome's DevTools websocket."""
        return str(json.loads(self._get("/json/version"))["webSocketDebuggerUrl"])

    def attached(self, target_id: str) -> bool:
        """Whether a DevTools client is attached to the tab, as the Chrome reports it."""
        targets = _ask(self.endpoint(), "Target.getTargets", {})["targetInfos"]
        return bool(next(t for t in targets if t["targetId"] == target_id)["attached"])

    def stop(self) -> None:
        if self.proc.returncode is None:
            kill_process_tree(self.proc)
            self.proc.wait(timeout=30)


@pytest.fixture
def site() -> Iterator[str]:
    _Site.hits.clear()
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Site)
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


@pytest.fixture
def daemon(tmp_path: Path) -> Iterator[tuple[AgentServer, ConnPrinter]]:
    """A daemon whose Browser tab service is the one the tools mirror into."""
    printer = ConnPrinter()
    server = AgentServer(printer)
    server.browser_tabs = BrowserTabService(printer, tmp_path / "profile")
    tab_mirror.set_mirrors(server.browser_tabs)
    yield server, printer
    server.browser_tabs.shutdown()
    tab_mirror.unset_mirrors(server.browser_tabs)
    web_stealth.stop_virtual_display()


@pytest.fixture
def chrome(tmp_path: Path, site: str) -> Iterator[_UserChrome]:
    """The user's Chrome, on the board page."""
    user_chrome = _UserChrome(tmp_path / "chrome", site + "/board")
    yield user_chrome
    user_chrome.stop()


@pytest.fixture
def tool(tmp_path: Path) -> Iterator[WebUseTool]:
    web = WebUseTool(user_data_dir=str(tmp_path / "agent"), headless=True)
    yield web
    web.close()


@pytest.fixture
def display() -> Iterator[str]:
    """An X display of the test's own (Xvfb), for a Chrome with a window."""
    if shutil.which("Xvfb") is None:
        pytest.skip("Xvfb is not installed")
    read, write = os.pipe()
    xvfb = subprocess.Popen(
        ["Xvfb", "-displayfd", str(write), "-screen", "0", "1400x900x24", "-nolisten", "tcp"],
        pass_fds=[write],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    os.close(write)
    # Written once the display is up: the number, and then the end of its line.  The line
    # is read whole: an Xvfb whose pipe is closed between the two dies of it ("Cannot write
    # display number"), and the Chrome meant for it finds no display, or that of the next
    # Xvfb to take the number, which is gone when the test it belongs to ends.
    with os.fdopen(read) as said:
        number = said.readline().strip()
    assert number, "Xvfb did not start"
    yield f":{number}"
    xvfb.terminate()
    xvfb.wait(timeout=30)


def _opened(printer: ConnPrinter, count: int = 1) -> dict[str, Any]:
    """The *count*-th ``openBrowserTab`` announcement, waited for."""
    events: list[dict[str, Any]] = _wait(
        lambda: _events(printer, "openBrowserTab")[count - 1 :], f"Browser tab number {count}"
    )
    return events[0]


def _closed(printer: ConnPrinter, tab_id: str) -> None:
    """Wait until every surface was told to close *tab_id*."""
    _wait(lambda: _events(printer, "closeBrowserTab", tab_id=tab_id), f"{tab_id} to close")


def _tabs_shown(server: AgentServer, printer: ConnPrinter) -> list[str]:
    """The tabs every surface shows, once the service has done all it was asked before."""
    mark = len(_events(printer, "browserTabs"))
    server.browser_tabs.send_snapshot("probe")
    snapshot = _wait(lambda: _events(printer, "browserTabs")[mark:], "the snapshot")[0]
    return [tab["tab_id"] for tab in snapshot["tabs"]]


def _session_of(server: AgentServer, tab_id: str) -> _DevToolsTab:
    """The session of the mirror shown as *tab_id* (white-box)."""
    session = server.browser_tabs._mirrors[tab_id]._session
    assert isinstance(session, _DevToolsTab)
    return session


def _session_attached(server: AgentServer, tab_id: str) -> bool:
    """Whether the mirror's own DevTools connection is up (white-box: the tool has one too)."""
    return _session_of(server, tab_id)._link is not None


def _frame_of(viewer: _Viewer, since: int, page: tuple[int, int], wide: int) -> dict[str, Any]:
    """Wait for a frame after the first *since*: a picture *wide* pixels across of a *page*.

    The page's size is in CSS pixels; the picture keeps its proportions.
    """

    def found() -> dict[str, Any] | None:
        for frame in reversed(viewer.frames()[since:]):
            width, height = picture(frame).size
            proportional = abs(height * page[0] - width * page[1]) <= page[0]
            if (frame["width"], frame["height"]) == page and width == wide and proportional:
                return frame
        return None

    frame: dict[str, Any] = _wait(found, f"a picture {wide} wide of a page of {page}", 60)
    return frame


def _block(image: Image.Image, channel: int) -> tuple[int, int, int, int]:
    """The box (left, top, right, bottom) of *image*'s plainly red (0) or blue (2) pixels."""
    rgb = image.convert("RGB")
    width = rgb.size[0]
    colours = rgb.tobytes()
    others = [c for c in range(3) if c != channel]
    points = [
        divmod(at, width)
        for at in range(len(colours) // 3)
        if colours[3 * at + channel] > 180 and max(colours[3 * at + c] for c in others) < 90
    ]
    assert points, "the block is not in the picture"
    rows, columns = [row for row, _ in points], [column for _, column in points]
    return min(columns), min(rows), max(columns) + 1, max(rows) + 1


def _is_green(frame: dict[str, Any]) -> bool:
    """Whether the picture of *frame* is plainly green near its top left corner."""
    red, green, _blue = picture(frame).convert("RGB").crop((5, 5, 6, 6)).tobytes()
    return green > 200 and red < 90


def _input(server: AgentServer, tab_id: str, **event: Any) -> None:
    server._handle_command({"type": "browserInput", "tab_id": tab_id, "event": event})


def _navigate(server: AgentServer, tab_id: str, action: str, url: str = "") -> None:
    server._handle_command(
        {"type": "browserNavigate", "tab_id": tab_id, "action": action, "url": url}
    )


def _mirror_threads() -> list[str]:
    """The threads that make the calls of a mirror's session, by name: one for each mirror."""
    return [t.name for t in threading.enumerate() if t.name.startswith("kiss-mirror-")]


def _session_threads() -> list[str]:
    """The threads that read what a Chrome sends an attached session: one for each."""
    return [t.name for t in threading.enumerate() if t.name == "kiss-devtools-tab"]


def _state(printer: ConnPrinter, tab_id: str, since: int, **fields: Any) -> dict[str, Any]:
    """Wait for a ``browserState`` of *tab_id* after the first *since* that has *fields*."""
    found: list[dict[str, Any]] = _wait(
        lambda: [
            state
            for state in _events(printer, "browserState", tab_id=tab_id)[since:]
            if all(state[name] == value for name, value in fields.items())
        ],
        f"the state {fields}",
    )
    return found[0]


def test_an_attached_tab_is_announced_once_and_streamed_only_while_watched(
    daemon: tuple[AgentServer, ConnPrinter], chrome: _UserChrome, tool: WebUseTool, site: str
) -> None:
    """The tab ``attach_to_chrome`` adopts is a Browser tab; it costs its Chrome nothing unwatched.

    One announcement, shaped and focused like that of ``show_browser()``,
    whatever the tool does next.  No DevTools connection and no frame
    until a surface shows the tab; then pictures no larger than that
    surface, of the page at its own size; a press at a point of the
    picture lands on what the page has there, typed and pasted text in
    the field with the focus; the page and its window keep their size;
    and the connection is gone again once nobody watches.
    """
    server, printer = daemon
    board = chrome.target("Board")
    size = chrome.evaluate(board, _SIZE_JS)
    page = (1000, int(size.split(",")[1]))
    assert tool.attach_to_chrome(chrome.url).startswith("Page: Board\n")
    assert _opened(printer) == {
        "type": "openBrowserTab",
        "tab_id": "browser__1",
        "url": site + "/board",
        "title": "Board",
        "browser": "Your Chrome",
        "isDefaultBrowser": False,
        "note": "",
        "focus": True,
        "popup": False,
        "canGoBack": False,
        "canGoForward": False,
        "tabId": "",
    }
    # Another action on the tab, and attaching to its Chrome again, announce nothing more.
    assert tool.get_page_content().startswith("Page: Board\n")
    assert tool.attach_to_chrome(chrome.url).startswith("Page: Board\n")
    assert _tabs_shown(server, printer) == ["browser__1"]
    assert len(_events(printer, "openBrowserTab")) == 1
    assert not _events(printer, "closeBrowserTab")
    announced = {name: value for name, value in _opened(printer).items() if name != "tabId"}
    assert server.browser_tabs.open_events() == [{**announced, "focus": False}]
    assert not _session_attached(server, "browser__1")
    assert not _events(printer, "browserFrame")

    viewer = _Viewer(server, printer, "browser__1", "c1")
    viewer.show(500, 400)
    frame = _frame_of(viewer, 0, page, 500)
    assert _session_attached(server, "browser__1")
    _state(printer, "browser__1", 0, url=site + "/board", title="Board")
    # The button, found in the picture and pressed where the page has that point.
    left, top, right, bottom = _block(picture(frame), 2)
    scale = frame["width"] / picture(frame).size[0]
    _click(server, "browser__1", (left + right) / 2 * scale, (top + bottom) / 2 * scale)
    _wait(lambda: chrome.titles() == ["pressed"], "the press to land on the button")
    _click(server, "browser__1", 140, 55)
    _input(server, "browser__1", kind="text", text="héllo ")
    for action in ("down", "up"):
        _input(server, "browser__1", kind="key", action=action, key="w", code="KeyW", keyCode=87)
    _wait(lambda: chrome.titles() == ["typed:héllo w"], "the text to land in the field")
    assert chrome.evaluate(board, _SIZE_JS) == size

    viewer.hide()
    _wait(lambda: not _session_attached(server, "browser__1"), "the session to be let go")
    seen = len(viewer.frames())
    tool.evaluate_script("() => { document.body.style.background = '#0f0'; }")
    # What is done to a tab nobody shows does not reach its page: a press on the button,
    # a finger, an event of no kind the service knows, a stranger's leave.
    _click(server, "browser__1", 660, 330)
    _input(server, "browser__1", kind="touch", id=1, x=660, y=330)
    _input(server, "browser__1", kind="scribble")
    server.browser_tabs.viewer_gone("c9")
    assert _tabs_shown(server, printer) == ["browser__1"]
    assert len(viewer.frames()) == seen
    assert chrome.titles() == ["typed:héllo w"]
    assert not _events(printer, "browserTouch")


def test_closing_the_browser_tab_leaves_the_chrome_tab_and_holds_until_the_tool_lets_go(
    daemon: tuple[AgentServer, ConnPrinter], chrome: _UserChrome, tool: WebUseTool
) -> None:
    """The user's close of the Browser tab ends the mirror alone, and is not undone behind them.

    The Chrome tab stays open and the tool goes on driving it; while it
    does, attaching again does not bring the Browser tab back.  Once
    the tool has let go of the Chrome (``close_browser()``, which closes
    nothing there either), the next attach shows the tab again.
    """
    server, printer = daemon
    tool.attach_to_chrome(chrome.url)
    viewer = _Viewer(server, printer, _opened(printer)["tab_id"], "c1")
    viewer.show(500, 400)
    _wait(viewer.frames, "a frame")
    session = _session_of(server, "browser__1")
    server._handle_command({"type": "browserClose", "tab_id": "browser__1"})
    _closed(printer, "browser__1")
    _wait(lambda: session._link is None, "the session to be let go")
    assert chrome.titles() == ["Board"]
    assert tool.evaluate_script("() => document.title") == "Board"
    assert tool.attach_to_chrome(chrome.url).startswith("Page: Board\n")
    assert _tabs_shown(server, printer) == []

    assert tool.close_browser().startswith("Browser closed.")
    assert tool.attach_to_chrome(chrome.url).startswith("Page: Board\n")
    assert _opened(printer, 2)["tab_id"] == "browser__2"
    tool.close_browser()
    _closed(printer, "browser__2")
    assert chrome.titles() == ["Board"]


def test_closing_the_chrome_tab_closes_its_browser_tab(
    daemon: tuple[AgentServer, ConnPrinter], chrome: _UserChrome, tool: WebUseTool, site: str
) -> None:
    """A mirrored tab that closes in its Chrome closes here: at once when watched, else when
    somebody looks at it or at the tool's next call, whichever comes first.

    The tool's first call after the close of the tab it is in is the
    one that learns of it (and fails, as it did before there were
    mirrors); with the next the tool goes on in a tab that is left,
    which gets a Browser tab of its own.  The close of a tab the tool
    has left costs it nothing: its call succeeds.
    """
    server, printer = daemon
    chrome.open_tab(site + "/next", "Next")
    adopted = tool.attach_to_chrome(chrome.url).split("\n")[0].removeprefix("Page: ")
    left = "Board" if adopted == "Next" else "Next"
    assert _opened(printer)["title"] == adopted
    viewer = _Viewer(server, printer, "browser__1", "c1")
    viewer.show(500, 400)
    _wait(viewer.frames, "a frame")
    chrome.close_tab(chrome.target(adopted))
    _closed(printer, "browser__1")
    tool.get_page_content()  # the tool learns here that its tab is closed
    assert tool.get_page_content().startswith(f"Page: {left}\n")
    assert _opened(printer, 2)["title"] == left

    # The tool turns to a third tab; nobody watches the second when it closes in its Chrome.
    chrome.open_tab(site + "/popup", "Popup")
    tool.get_page_content()  # the tool learns here of the tab the user opened
    listed = tool.go_to_url("tab:list").split("\n")[1:]
    index = next(at for at, line in enumerate(listed) if "] Popup - " in line)
    assert tool.go_to_url(f"tab:{index}").startswith("Page: Popup\n")
    assert _opened(printer, 3)["tab_id"] == "browser__3"
    chrome.close_tab(chrome.target(left))
    _wait(lambda: chrome.titles() == ["Popup"], "the tab to close in its Chrome")
    # Whoever looks at its Browser tab closes it: there is no such tab to show any more.
    _Viewer(server, printer, "browser__2", "c1").show(500, 400)
    _closed(printer, "browser__2")
    assert _tabs_shown(server, printer) == ["browser__3"]
    assert not _events(printer, "browserError")
    assert tool.get_page_content().startswith("Page: Popup\n")
    assert len(_events(printer, "closeBrowserTab", tab_id="browser__2")) == 1


def test_a_tab_the_tool_turns_to_after_it_closed_gets_no_browser_tab(
    daemon: tuple[AgentServer, ConnPrinter], chrome: _UserChrome, tool: WebUseTool, site: str
) -> None:
    """The tool hears of a tab the user closed only when it next talks to the Chrome: turning
    to such a tab shows nothing new, and the tool goes on in the tab it has left."""
    server, printer = daemon
    chrome.open_tab(site + "/next", "Next")
    adopted = tool.attach_to_chrome(chrome.url).split("\n")[0].removeprefix("Page: ")
    other = "Board" if adopted == "Next" else "Next"
    listed = tool.go_to_url("tab:list").split("\n")[1:]
    index = next(at for at, line in enumerate(listed) if f"] {other} - " in line)
    chrome.close_tab(chrome.target(other))
    _wait(lambda: chrome.titles() == [adopted], "the tab to close in its Chrome")
    assert tool.go_to_url(f"tab:{index}").startswith(f"Error navigating to tab:{index}: ")
    assert tool.get_page_content().startswith(f"Page: {adopted}\n")
    assert _tabs_shown(server, printer) == ["browser__1"]
    assert len(_events(printer, "openBrowserTab")) == 1


def test_a_tab_the_tool_follows_a_link_into_gets_a_browser_tab_of_its_own(
    daemon: tuple[AgentServer, ConnPrinter], chrome: _UserChrome, tool: WebUseTool, site: str
) -> None:
    """A popup the tool goes on in is mirrored beside the tab that opened it; the end of the
    task (``close()``) closes both Browser tabs and neither Chrome tab."""
    server, printer = daemon
    tree = tool.attach_to_chrome(chrome.url)
    link = re.search(r"\[(\d+)\] link \"Open popup\"", tree)
    assert link is not None, tree
    assert tool.click(int(link.group(1))).startswith("Page: Popup\n")
    assert _opened(printer, 2)["tab_id"] == "browser__2"
    # Going back to the first tab and on to the popup again opens nothing more.
    assert tool.go_to_url("tab:0").startswith("Page: Board\n")
    assert tool.go_to_url("tab:1").startswith("Page: Popup\n")
    assert _tabs_shown(server, printer) == ["browser__1", "browser__2"]
    assert len(_events(printer, "openBrowserTab")) == 2
    # The popup's own address and title, once a surface shows it.
    _Viewer(server, printer, "browser__2", "c1").show(500, 400)
    _state(printer, "browser__2", 0, url=site + "/popup", title="Popup")
    tool.close()
    _closed(printer, "browser__1")
    _closed(printer, "browser__2")
    assert chrome.titles() == ["Board", "Popup"]


def test_attaching_again_keeps_the_tab_it_adopts_and_lets_go_of_the_others(
    daemon: tuple[AgentServer, ConnPrinter], chrome: _UserChrome, tool: WebUseTool, site: str
) -> None:
    """``attach_to_chrome`` on the Chrome it is attached to starts over with the tab it adopts.

    That tab keeps its Browser tab; the Browser tabs of the tabs the
    tool had gone on to close, for the new connection knows nothing of
    them, and one of them that the tool turns to again is shown anew.
    """
    server, printer = daemon
    chrome.open_tab(site + "/next", "Next")
    first = tool.attach_to_chrome(chrome.url).split("\n")[0].removeprefix("Page: ")
    other = "Board" if first == "Next" else "Next"
    listed = tool.go_to_url("tab:list").split("\n")[1:]
    index = next(at for at, line in enumerate(listed) if f"] {other} - " in line)
    assert tool.go_to_url(f"tab:{index}").startswith(f"Page: {other}\n")
    shown = {_opened(printer, count)["title"]: f"browser__{count}" for count in (1, 2)}
    assert set(shown) == {"Board", "Next"}

    again = tool.attach_to_chrome(chrome.url).split("\n")[0].removeprefix("Page: ")
    left = "Board" if again == "Next" else "Next"
    _closed(printer, shown[left])
    assert _tabs_shown(server, printer) == [shown[again]]
    assert len(_events(printer, "openBrowserTab")) == 2
    listed = tool.go_to_url("tab:list").split("\n")[1:]
    index = next(at for at, line in enumerate(listed) if f"] {left} - " in line)
    assert tool.go_to_url(f"tab:{index}").startswith(f"Page: {left}\n")
    assert _opened(printer, 3)["title"] == left
    assert chrome.titles() == ["Board", "Next"]


def test_a_session_is_attached_only_while_somebody_watches_and_let_go_at_shutdown(
    daemon: tuple[AgentServer, ConnPrinter], chrome: _UserChrome, site: str
) -> None:
    """What the Chrome says of the mirror's session: no client until a viewer shows the tab,
    none once the last one hid it or disconnected, none after the daemon shut down.

    Two viewers get pictures no larger than the larger of them.  A
    service that is shut down mirrors nothing more.
    """
    server, printer = daemon
    service = server.browser_tabs
    board = chrome.target("Board")
    page = (1000, int(chrome.evaluate(board, "innerHeight")))
    session = _DevToolsTab(chrome.url, board)
    tab_mirror.mirror("board", session, site + "/board", "Board")
    assert _tabs_shown(server, printer) == ["browser__1"]
    assert not chrome.attached(board)

    small, large = (_Viewer(server, printer, "browser__1", conn) for conn in ("c1", "c2"))
    small.show(500, 400)
    _frame_of(small, 0, page, 500)
    assert chrome.attached(board)
    seen = len(small.frames())
    large.show(800, 600)
    _frame_of(large, 0, page, 800)
    _frame_of(small, seen, page, 800)
    small.hide()
    assert _tabs_shown(server, printer) == ["browser__1"]
    assert chrome.attached(board)
    service.viewer_gone("c2")
    _wait(lambda: not chrome.attached(board), "the session to be let go")

    small.show(500, 400)
    _wait(lambda: chrome.attached(board), "the session to be attached again")
    service.shutdown()
    _closed(printer, "browser__1")
    assert not chrome.attached(board)
    tab_mirror.mirror("board", session, site + "/board", "Board")
    service.mirror("board", session, site + "/board", "Board")
    service.unmirror("board")
    assert len(_events(printer, "openBrowserTab")) == 1


def test_a_key_has_one_tab_which_follows_the_address_its_tool_gives(
    daemon: tuple[AgentServer, ConnPrinter], chrome: _UserChrome, site: str
) -> None:
    """A second ``mirror`` of a key opens nothing: it updates the address of a tab nobody
    watches (a watched one reports its page's own); ``unmirror`` closes the tab of its key."""
    server, printer = daemon
    service = server.browser_tabs
    session = _DevToolsTab(chrome.url, chrome.target("Board"))
    service.mirror("board", session, site + "/board", "Board")
    service.mirror("board", session, site + "/next", "Next")
    service.mirror("board", session)
    service.mirror("board", session, site + "/next", "Next")
    assert _tabs_shown(server, printer) == ["browser__1"]
    assert len(_events(printer, "openBrowserTab")) == 1
    assert _events(printer, "browserState") == [
        {
            "type": "browserState",
            "tab_id": "browser__1",
            "url": site + "/next",
            "title": "Next",
            "canGoBack": False,
            "canGoForward": False,
            "tabId": "",
        }
    ]
    assert service.open_events()[0]["url"] == site + "/next"
    # Watched, the tab says what its page is, whatever the tool says.
    _Viewer(server, printer, "browser__1", "c1").show(500, 400)
    _state(printer, "browser__1", 1, url=site + "/board", title="Board")
    service.mirror("board", session, site + "/next", "Next")
    service.unmirror("other")
    assert _tabs_shown(server, printer) == ["browser__1"]
    assert len(_events(printer, "browserState")) == 2
    service.unmirror("board")
    _closed(printer, "browser__1")
    assert _tabs_shown(server, printer) == []


def test_what_a_viewer_typed_is_in_the_page_though_it_hid_the_tab_right_after(
    daemon: tuple[AgentServer, ConnPrinter], chrome: _UserChrome, site: str
) -> None:
    """Typed text and the leave that follows it reach the tab in that order.

    A busy daemon gets both in one turn of its loop.  The text used to
    be handed to the tab's thread a turn later, after the leave had let
    the session go, and was dropped.
    """
    server, printer = daemon
    service = server.browser_tabs
    board = chrome.target("Board")
    service.mirror("board", _DevToolsTab(chrome.url, board), site + "/board", "Board")
    viewer = _Viewer(server, printer, _opened(printer)["tab_id"], "c1")
    viewer.show(500, 400)
    _wait(viewer.frames, "a frame")
    _click(server, "browser__1", 140, 55)
    _input(server, "browser__1", kind="text", text="a")
    _wait(lambda: chrome.titles() == ["typed:a"], "the field to have the focus")
    resume = threading.Event()
    assert service._loop is not None
    service._loop.call_soon_threadsafe(resume.wait, 30)
    _input(server, "browser__1", kind="text", text="b")
    viewer.hide()
    resume.set()
    _wait(lambda: not chrome.attached(board), "the session to be let go")
    _wait(lambda: chrome.titles() == ["typed:ab"], "the text typed last", timeout=5)


def test_a_tab_let_go_keeps_the_address_its_tool_gives_when_its_page_answers_late(
    daemon: tuple[AgentServer, ConnPrinter], chrome: _UserChrome, site: str
) -> None:
    """What the page answers after its tab was let go is not the tab's address any more.

    A tab nobody watches shows what its tool says of it.  The answer to
    a question put while it was watched used to replace that with the
    page the tool had left since.
    """
    server, printer = daemon
    service = server.browser_tabs
    board = chrome.target("Board")
    session = _DevToolsTab(chrome.url, board)
    service.mirror("board", session, site + "/board", "Board")
    viewer = _Viewer(server, printer, _opened(printer)["tab_id"], "c1")
    viewer.show(500, 400)
    _wait(viewer.frames, "a frame")
    asked = Pause(
        _DevToolsTab.send.__code__, lambda args: args["method"] == "Page.getNavigationHistory"
    )
    with asked:
        _navigate(server, "browser__1", "reload")
        assert asked.paused.wait(30)
        viewer.hide()
        service.mirror("board", session, site + "/next", "Next")
        _state(printer, "browser__1", 1, url=site + "/next", title="Next")
    _wait(lambda: not chrome.attached(board), "the session to be let go")
    assert _tabs_shown(server, printer) == ["browser__1"]
    assert _events(printer, "browserState", tab_id="browser__1")[-1]["url"] == site + "/next"
    assert service.open_events()[0]["url"] == site + "/next"


@pytest.mark.skipif(sys.platform != "linux", reason="SIGSTOP and /proc")
def test_a_viewer_that_is_gone_is_forgotten_by_a_mirror_though_the_daemons_browser_hangs(
    daemon: tuple[AgentServer, ConnPrinter], chrome: _UserChrome, site: str, tmp_path: Path
) -> None:
    """A viewer that disconnects costs the user's Chrome nothing more, whatever else it showed.

    It also showed a tab of the daemon's own browser, which has stopped
    answering: the stop of that tab's screencast gets no answer, and
    the mirror used to wait behind it, attached and casting to nobody.
    """
    server, printer = daemon
    service = server.browser_tabs
    assert service.open_for_user(site + "/next") is True
    own = _Viewer(server, printer, _opened(printer)["tab_id"], "c1")
    own.show(500, 400)
    _wait(own.frames, "a frame of the daemon's browser")
    board = chrome.target("Board")
    service.mirror("board", _DevToolsTab(chrome.url, board), site + "/board", "Board")
    shown = _wait(lambda: _events(printer, "openBrowserTab", title="Board"), "the mirrored tab")
    mirrored = _Viewer(server, printer, shown[0]["tab_id"], "c1")
    mirrored.show(500, 400)
    _wait(lambda: chrome.attached(board), "the session to be attached")
    browser = _browser_pid(tmp_path / "profile")
    os.kill(browser, signal.SIGSTOP)
    try:
        service.viewer_gone("c1")
        _wait(lambda: not chrome.attached(board), "the session to be let go")
    finally:
        os.kill(browser, signal.SIGCONT)


def test_the_viewers_address_bar_wheel_and_finger_act_on_the_mirrored_tab(
    daemon: tuple[AgentServer, ConnPrinter], chrome: _UserChrome, site: str
) -> None:
    """Go, back, forward and reload move the Chrome tab (the viewer's act) and are reported
    as its state; the wheel scrolls it; a finger is told what a drag to the right would
    scroll; an address that cannot be loaded is an error in the tab."""
    server, printer = daemon
    board = chrome.target("Board")
    server.browser_tabs.mirror("board", _DevToolsTab(chrome.url, board), site + "/board", "Board")
    viewer = _Viewer(server, printer, _opened(printer)["tab_id"], "c1")
    viewer.show(500, 400)
    _wait(viewer.frames, "a frame")

    _navigate(server, "browser__1", "go", site + "/wide")
    _state(printer, "browser__1", 0, url=site + "/wide", canGoBack=True, canGoForward=False)
    _input(server, "browser__1", kind="mouse", action="mouseWheel", x=300, y=300, deltaY=300)
    _wait(lambda: chrome.titles() == ["0,300"], "the wheel to scroll the page down")
    _input(server, "browser__1", kind="touch", id=7, x=100, y=100)
    told = _wait(lambda: _events(printer, "browserTouch", connId="c1"), "the finger's answer")
    assert (told[0]["tab_id"], told[0]["id"], told[0]["scrollsLeft"]) == ("browser__1", 7, False)
    _input(server, "browser__1", kind="mouse", action="mouseWheel", x=300, y=300, deltaX=400)
    _wait(lambda: chrome.titles() == ["400,300"], "the wheel to scroll the page sideways")
    _input(server, "browser__1", kind="touch", id=8, x=100, y=100)
    told = _wait(lambda: _events(printer, "browserTouch", connId="c1")[1:], "the second answer")
    assert (told[0]["id"], told[0]["scrollsLeft"]) == (8, True)

    states = len(_events(printer, "browserState"))
    _navigate(server, "browser__1", "back")
    _state(printer, "browser__1", states, url=site + "/board", canGoBack=False, canGoForward=True)
    # Nothing is before the first page: a second "back" moves nothing.
    _navigate(server, "browser__1", "back")
    _navigate(server, "browser__1", "forward")
    _state(printer, "browser__1", states, url=site + "/wide", canGoBack=True, canGoForward=False)
    loads = _Site.hits.count("/wide")
    _navigate(server, "browser__1", "reload")
    _wait(lambda: _Site.hits.count("/wide") == loads + 1, "the page to be loaded again")
    assert not _events(printer, "browserError")
    _navigate(server, "browser__1", "go", f"http://127.0.0.1:{_free_port()}/")
    refused = _wait(lambda: _events(printer, "browserError", tab_id="browser__1"), "the error")
    assert "ERR_CONNECTION_REFUSED" in refused[0]["text"]

    # The viewer leaves while the page it asked for is on its way (both are asked before
    # the service gets to the first: it needs this lock for it).  The Chrome tab goes
    # there, the session is let go, and what the page said meanwhile is told nobody.
    states = len(_events(printer, "browserState"))
    with server.browser_tabs._lock:
        _navigate(server, "browser__1", "go", site + "/next")
        viewer.hide()
    _wait(lambda: chrome.titles() == ["Next"], "the page to load")
    _wait(lambda: not chrome.attached(board), "the session to be let go")
    assert _tabs_shown(server, printer) == ["browser__1"]
    # The error page's own state may still come in late (each page event is answered with a
    # history round trip of its own); only /next must never be told.
    told = _events(printer, "browserState")[states:]
    assert [state for state in told if state["url"] == site + "/next"] == []


def test_a_tab_in_the_background_of_its_chrome_window_is_still_streamed(
    daemon: tuple[AgentServer, ConnPrinter], tmp_path: Path, site: str, display: str
) -> None:
    """A Chrome with a window does not draw a tab that another tab of the window covers, and
    casts no frame of it.  The viewer still gets pictures, of the page as it is now, and
    the page is neither shown in its window nor resized for them.  While the page stays as
    it is, its picture, which is drawn again and again, is sent once."""
    server, printer = daemon
    user_chrome = _UserChrome(tmp_path / "chrome", site + "/board", display)
    try:
        board = user_chrome.target("Board")
        user_chrome.open_tab(site + "/next", "Next")
        assert user_chrome.evaluate(board, "document.visibilityState") == "hidden"
        # The page's own size, not the window's: of a tab in the background this Chrome
        # reports the window's outer size, the page's or none, as its window stood when the
        # tab was covered (a busy machine shows all three), and corrects it when the tab is
        # drawn.  A window or a page that was resized has another inner size.
        size = user_chrome.evaluate(board, _PAGE_SIZE_JS)
        page = (int(size.split(",")[0]), int(size.split(",")[1]))
        tab_mirror.mirror("board", _DevToolsTab(user_chrome.url, board), site + "/board", "Board")
        viewer = _Viewer(server, printer, _opened(printer)["tab_id"], "c1")
        viewer.show(500, 400)
        _frame_of(viewer, 0, page, 500)
        user_chrome.evaluate(board, "document.body.style.background = '#0f0'")
        _wait(lambda: _is_green(viewer.frames()[-1]), "a picture of the page as it is now")
        seen = len(viewer.frames())
        time.sleep(1.5)  # some five pictures drawn
        assert len(viewer.frames()) == seen
        assert user_chrome.evaluate(board, "document.visibilityState") == "hidden"
        assert user_chrome.evaluate(board, _PAGE_SIZE_JS) == size
    finally:
        user_chrome.stop()


def test_a_viewer_that_does_not_acknowledge_its_frames_is_sent_no_backlog(
    daemon: tuple[AgentServer, ConnPrinter], chrome: _UserChrome, site: str
) -> None:
    """The frames of a mirrored tab go through the flow control of every tab: a viewer gets
    the next one when it has acknowledged, whatever the other viewers of the tab do."""
    server, printer = daemon
    board = chrome.target("Board")
    server.browser_tabs.mirror("board", _DevToolsTab(chrome.url, board), site + "/board", "Board")
    quick = _Viewer(server, printer, _opened(printer)["tab_id"], "c1")
    quick.show(500, 400)
    _wait(quick.frames, "a frame")
    # A second surface, which never says that a frame has arrived.
    silent = {"type": "browserViewport", "tab_id": "browser__1", "connId": "c2"}
    server._handle_command({**silent, "width": 500, "height": 400})
    _wait(lambda: _events(printer, "browserFrame", connId="c2"), "the picture of a page at rest")
    seen = len(quick.frames())
    chrome.evaluate(
        board,
        "setInterval(() => { document.body.style.background ="
        " document.body.style.background === 'red' ? 'blue' : 'red'; }, 40)",
    )
    _wait(lambda: len(quick.frames()) >= seen + 8, "frames for the viewer that acknowledges")
    assert len(_events(printer, "browserFrame", connId="c2")) == MAX_IN_FLIGHT


def test_a_tab_that_ends_while_its_session_is_being_attached_shows_nothing_more(
    daemon: tuple[AgentServer, ConnPrinter], chrome: _UserChrome, site: str
) -> None:
    """Two viewers show a mirrored tab and its tool lets go of it at once: the tab closes, and
    what its session does next (it attaches, or cannot: its tab is gone) is shown nowhere."""
    server, printer = daemon
    service = server.browser_tabs
    board = chrome.target("Board")
    for count, (key, target) in enumerate((("board", board), ("gone", "no-such-tab")), 1):
        service.mirror(key, _DevToolsTab(chrome.url, target), site + "/board", "Board")
        tab_id = _opened(printer, count)["tab_id"]
        # All are asked before the service gets to the first: it needs this lock for it.
        with service._lock:
            for conn_id in ("c1", "c2"):
                _Viewer(server, printer, tab_id, conn_id).show(500, 400)
            service.unmirror(key)
        _closed(printer, tab_id)
        _wait(lambda: not _mirror_threads(), "the session's thread to end")
        assert _tabs_shown(server, printer) == []
    assert not chrome.attached(board)
    for kind in ("browserError", "browserState", "browserFrame"):
        assert not _events(printer, kind), kind


def test_a_chrome_tab_that_closes_while_its_browser_tab_is_being_closed_is_closed_once(
    daemon: tuple[AgentServer, ConnPrinter],
    chrome: _UserChrome,
    site: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The user closes a Browser tab as its tab closes in the Chrome: the session's report of
    that comes second and finds nothing to close; nothing fails, and the service mirrors on."""
    server, printer = daemon
    service = server.browser_tabs
    board = chrome.target("Board")
    following = chrome.open_tab(site + "/next", "Next")
    tab_mirror.mirror("board", _DevToolsTab(chrome.url, board), site + "/board", "Board")
    viewer = _Viewer(server, printer, _opened(printer)["tab_id"], "c1")
    viewer.show(500, 400)
    _wait(viewer.frames, "a frame")
    assert _tabs_shown(server, printer) == ["browser__1"]
    # The close is under way, held at this lock, when the tab closes in its Chrome.
    with service._lock:
        server._handle_command({"type": "browserClose", "tab_id": "browser__1"})
        _wait(lambda: service._requests, "the close to be under way")
        chrome.close_tab(board)
        _wait(lambda: not _session_threads(), "the session to report that its tab closed")
    _closed(printer, "browser__1")
    tab_mirror.mirror("next", _DevToolsTab(chrome.url, following), site + "/next", "Next")
    assert _opened(printer, 2)["tab_id"] == "browser__2"
    assert _tabs_shown(server, printer) == ["browser__2"]
    assert len(_events(printer, "closeBrowserTab")) == 1
    assert not [record for record in caplog.records if record.levelno >= logging.ERROR]


def test_a_tab_closed_behind_a_press_under_way_is_let_go_after_a_shutdown_too(
    daemon: tuple[AgentServer, ConnPrinter], chrome: _UserChrome, site: str
) -> None:
    """The user closes a Browser tab whose page is busy with their press, and the daemon shuts
    down: the session's detach waits behind that press and is made all the same.

    (The shutdown used to cancel it along with whoever waited for it,
    and the Chrome kept a DevTools client nobody had a use for.)
    """
    server, printer = daemon
    slow = chrome.open_tab(site + "/slow", "Slow")
    tab_mirror.mirror("slow", _DevToolsTab(chrome.url, slow), site + "/slow", "Slow")
    viewer = _Viewer(server, printer, _opened(printer)["tab_id"], "c1")
    viewer.show(500, 400)
    _wait(viewer.frames, "a frame")
    _click(server, "browser__1", 100, 100)
    _wait(lambda: "/pressed" in _Site.hits, "the press to reach the page")
    server._handle_command({"type": "browserClose", "tab_id": "browser__1"})
    _closed(printer, "browser__1")
    server.browser_tabs.shutdown()
    assert chrome.attached(slow)  # the press is still under way
    _wait(lambda: "Woke" in chrome.titles(), "the page to be done with the press")
    _wait(lambda: not chrome.attached(slow), "the session to be let go", 10)
    _wait(lambda: not _mirror_threads() + _session_threads(), "the mirror's threads to end", 10)


def test_the_tabs_go_to_the_service_registered_last_until_it_is_unregistered(
    chrome: _UserChrome, tool: WebUseTool, tmp_path: Path, site: str
) -> None:
    """Which service shows the tabs is said by ``set_mirrors`` / ``unset_mirrors`` alone.

    A daemon that was only made shows nothing, and a tool then asks
    its Chrome nothing about the tab it adopts.  Of two services the
    one registered last shows the tabs; the other one's shutdown and
    its leave change nothing; once the last has left, nothing is shown.
    """
    printers = [ConnPrinter(), ConnPrinter()]
    AgentServer(ConnPrinter())  # only made: it serves nobody
    assert not tab_mirror.mirroring()
    assert tool.attach_to_chrome(chrome.url).startswith("Page: Board\n")
    assert tool._mirrored == {}

    old, new = (
        BrowserTabService(printer, tmp_path / f"profile{at}") for at, printer in enumerate(printers)
    )
    session = _DevToolsTab(chrome.url, chrome.target("Board"))
    try:
        tab_mirror.set_mirrors(old)
        tab_mirror.set_mirrors(new)
        old.shutdown()
        tab_mirror.unset_mirrors(old)
        assert tab_mirror.mirroring()
        tab_mirror.mirror("board", session, site + "/board", "Board")
        assert _opened(printers[1])["url"] == site + "/board"
        # The tool is attached to that Chrome: the tab it adopts now is shown too.
        assert tool.attach_to_chrome(chrome.url).startswith("Page: Board\n")
        assert _opened(printers[1], 2)["title"] == "Board"
        assert not _events(printers[0], "openBrowserTab")
    finally:
        new.shutdown()
        tab_mirror.unset_mirrors(new)
    assert not tab_mirror.mirroring()
    tab_mirror.mirror("board", session, site + "/board", "Board")
    assert len(_events(printers[1], "openBrowserTab")) == 2


def test_the_devtools_session_of_a_tab_by_itself(
    chrome: _UserChrome, site: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``_DevToolsTab`` as the ``MirrorSession`` it is, on the Chrome's websocket address.

    Commands only while attached, a refusal and silence as ``MirrorError``;
    the tab's events; one report when the tab closes or the Chrome goes
    away, none for a detach; a Chrome that is gone cannot be attached.
    """
    board = chrome.target("Board")
    events: list[str] = []
    ended: list[str] = []
    session = _DevToolsTab(chrome.endpoint(), board)
    with pytest.raises(MirrorError, match="not attached"):
        session.send("Page.enable", {})
    session.detach()
    session.attach(lambda method, _params: events.append(method), ended.append)
    link = session._link
    session.attach(lambda method, _params: events.append(method), ended.append)
    assert session._link is link
    two = session.send("Runtime.evaluate", {"expression": "1 + 1", "returnByValue": True})
    assert two["result"]["value"] == 2
    with pytest.raises(MirrorError, match="wasn't found"):
        session.send("Page.noSuchCommand", {})
    session.send("Page.enable", {})
    session.send("Page.reload", {})
    _wait(lambda: "Page.loadEventFired" in events, "an event of the tab")
    session.detach()
    _wait(lambda: not chrome.attached(board), "the Chrome to be let go")
    assert not ended

    session.attach(lambda method, _params: events.append(method), ended.append)
    chrome.open_tab(site + "/next", "Next")
    chrome.close_tab(board)
    _wait(lambda: ended, "the report of the tab's end")
    with pytest.raises(MirrorError, match="The tab was closed"):
        session.send("Page.enable", {})
    session.detach()
    assert ended == ["The tab was closed."]
    # The Chrome has no such tab any more: who attaches to it is told so.
    with pytest.raises(TabGoneError, match="The tab was closed"):
        session.attach(lambda method, _params: events.append(method), ended.append)
    assert not _session_threads()

    # A page that never answers, then a Chrome that is gone.
    other = _DevToolsTab(chrome.url, chrome.target("Next"))
    other.attach(lambda method, _params: events.append(method), ended.append)
    monkeypatch.setattr(web_use_tool, "_DEVTOOLS_TAB_TIMEOUT_SECS", 1.0)
    with pytest.raises(MirrorError, match="did not answer Runtime.evaluate"):
        other.send("Runtime.evaluate", {"expression": "while (true) {}"})
    chrome.stop()
    _wait(lambda: ended[1:], "the report of the lost connection")
    assert ended[1:] == ["The connection to the browser was lost."]
    with pytest.raises(MirrorError, match="cannot be reached") as unreachable:
        _DevToolsTab(chrome.url, board).attach(lambda method, _params: None, ended.append)
    assert not isinstance(unreachable.value, TabGoneError)  # the Chrome may be back; its tab is not


def test_a_chrome_that_is_gone_takes_its_browser_tabs_along(
    daemon: tuple[AgentServer, ConnPrinter], chrome: _UserChrome, tool: WebUseTool
) -> None:
    """The Chrome exits under the tool: the tab a surface shows closes at once (its session
    lost the Chrome), the other one when the tool finds that it cannot attach again."""
    server, printer = daemon
    tree = tool.attach_to_chrome(chrome.url)
    link = re.search(r"\[(\d+)\] link \"Open popup\"", tree)
    assert link is not None, tree
    tool.click(int(link.group(1)))
    assert _opened(printer, 2)["tab_id"] == "browser__2"
    viewer = _Viewer(server, printer, "browser__1", "c1")
    viewer.show(500, 400)
    _wait(viewer.frames, "a frame")
    chrome.stop()
    _closed(printer, "browser__1")
    assert not _events(printer, "closeBrowserTab", tab_id="browser__2")
    assert tool.attach_to_chrome(chrome.url).startswith("Error attaching to Chrome at ")
    _closed(printer, "browser__2")
    assert _tabs_shown(server, printer) == []


def test_a_tool_that_goes_over_to_the_daemons_browser_lets_go_of_the_chrome(
    daemon: tuple[AgentServer, ConnPrinter], chrome: _UserChrome, tmp_path: Path
) -> None:
    """``show_browser()`` while attached: the page goes on in the daemon's own browser, whose
    Browser tab takes the place of the mirror's; the tab in the Chrome stays open."""
    server, printer = daemon
    web = WebUseTool(user_data_dir=str(tmp_path / "agent"), live_browser=server.browser_tabs)
    try:
        assert web.attach_to_chrome(chrome.url).startswith("Page: Board\n")
        assert _opened(printer)["browser"] == "Your Chrome"
        assert web.show_browser().startswith("Page: Board\n")
        _closed(printer, "browser__1")
        assert _opened(printer, 2)["browser"] != "Your Chrome"
        assert _tabs_shown(server, printer) == ["browser__2"]
        assert chrome.titles() == ["Board"]
    finally:
        web.close()


def _carry(
    view: Any,
    server: AgentServer,
    printer: ConnPrinter,
    done: Callable[[], Any],
    what: str,
) -> list[dict[str, Any]]:
    """Be the connection between the page's *view* and the daemon until *done*.

    The view's messages go to the daemon as its connection "c1" would
    send them, the daemon's frames for it go to the view (acknowledged,
    as the page does).  Returns the messages the view sent.
    """
    sent: list[dict[str, Any]] = []
    fed = 0
    deadline = time.monotonic() + 60
    while True:
        for message in view.evaluate("window.sent.splice(0)"):
            sent.append(message)
            server._handle_command({**message, "connId": "c1"})
        frames = _events(printer, "browserFrame", connId="c1")
        for frame in frames[fed:]:
            server._handle_command(
                {"type": "browserFrameAck", "tab_id": frame["tab_id"], "connId": "c1"}
            )
            view.evaluate("frame => window.view.frame(frame)", frame)
        fed = len(frames)
        if done():
            return sent
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        time.sleep(0.05)


def test_the_page_shows_a_tab_of_other_proportions_undistorted_and_presses_where_it_shows(
    daemon: tuple[AgentServer, ConnPrinter], chrome: _UserChrome, site: str
) -> None:
    """The page's own view, square, in front of a mirrored tab that is wider than high.

    The picture is as large as the user's Chrome window lets the page
    be, not shaped like the view: it is drawn whole, letterboxed, a
    square of the page a square on screen, and a press on the button
    as the view shows it is a press on the button in the Chrome.
    """
    server, printer = daemon
    board = chrome.target("Board")
    height = int(chrome.evaluate(board, "innerHeight"))
    server.browser_tabs.mirror("board", _DevToolsTab(chrome.url, board), site + "/board", "Board")
    tab_id = _opened(printer)["tab_id"]
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        try:
            view = browser.new_page()
            view.set_content(_VIEWER_PAGE)
            view.add_style_tag(path=str(_MEDIA / "main.css"))
            view.add_script_tag(path=str(_MEDIA / "browserTab.js"))
            view.evaluate(_MOUNT_VIEW_JS, tab_id)
            sent = _carry(
                view, server, printer, lambda: view.evaluate(_PICTURE_SHOWN_JS), "a picture"
            )
            report = next(m for m in sent if m["type"] == "browserViewport")
            assert (report["width"], report["height"], report["visible"]) == (400, 400, True)
            screen = view.locator(".browser-screen")
            shown = Image.open(io.BytesIO(screen.screenshot()))
            # 1000 page pixels across 400 of the screen: 0.4 a pixel, top and bottom bars
            # of equal height around the picture.
            bar = (400 - height * 0.4) / 2
            left, top, right, bottom = _block(shown, 0)
            assert abs(left - 80) <= 2 and abs(right - 120) <= 2, (left, right)
            assert abs(top - (bar + 80)) <= 2 and abs(bottom - (bar + 120)) <= 2, (top, bottom)
            left, top, right, bottom = _block(shown, 2)
            box = screen.bounding_box()
            assert box is not None
            view.mouse.click(box["x"] + (left + right) / 2, box["y"] + (top + bottom) / 2)
            sent = _carry(
                view, server, printer, lambda: chrome.titles() == ["pressed"], "the press"
            )
            press = next(
                m["event"] for m in sent
                if m["type"] == "browserInput" and m["event"]["action"] == "mousePressed"
            )
            assert abs(press["x"] - 660) <= 3 and abs(press["y"] - 330) <= 3, press
        finally:
            browser.close()


class _TroubledBrowser:
    """A DevTools endpoint of the test's own that answers by a script, as no browser does.

    For the answers a Chromium never gives, which a test can therefore
    get from nothing else; every other test here asks a real one.  Its
    Nth connection plays the Nth of *scripts*: it answers each command
    it reads with the next message of the script, then reads on until
    the session hangs up (``hung_up``).
    """

    def __init__(self, *scripts: list[dict[str, Any]]) -> None:
        self._scripts = iter(scripts)
        self.hung_up = threading.Semaphore(0)
        self._server = serve(self._play, "127.0.0.1", 0, compression=None)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> str:
        self._thread.start()
        return f"ws://127.0.0.1:{self._server.socket.getsockname()[1]}"

    def __exit__(self, *exc: object) -> None:
        self._server.shutdown()
        self._thread.join(30)

    def _play(self, ws: ServerConnection) -> None:
        for answer in next(self._scripts):
            asked = json.loads(ws.recv())
            ws.send(json.dumps({"id": asked["id"], **answer}))
        with suppress(ConnectionClosed):
            for _ in ws:
                pass
        self.hung_up.release()


def _is_attach_answer(args: dict[str, Any]) -> bool:
    """Whether the future a thread takes the result of holds the answer that attached a tab."""
    answer = args["self"]._result
    return isinstance(answer, dict) and "sessionId" in (answer.get("result") or {})


def test_a_browser_whose_answers_are_no_devtools_is_let_go_of() -> None:
    """An answer without the tabs, or without a session's name, fails the attach and leaves nothing.

    Either used to escape as a ``KeyError`` that the service does not
    expect, with the connection open and its reader running for good,
    and a session named ``null`` was attached as the session "None".
    A failed start of the reader's thread is closed the same way; no
    test reaches it, as only a process out of threads fails there.
    """
    tabs: dict[str, Any] = {"result": {"targetInfos": [{"targetId": "t"}]}}
    unnamed: list[dict[str, Any]] = [
        {"result": {}},
        {"result": {"sessionId": None}},
        {"result": None},
    ]
    browser = _TroubledBrowser([{"result": {}}], *([tabs, answer] for answer in unnamed))
    with browser as endpoint:
        session = _DevToolsTab(endpoint, "t")
        for _ in range(1 + len(unnamed)):
            with pytest.raises(MirrorError, match="no DevTools"):
                session.attach(lambda _method, _params: None, lambda _reason: None)
            assert browser.hung_up.acquire(timeout=10), "the connection stayed open"
            assert not _session_threads()


def test_a_tab_closed_right_behind_its_attach_answer_is_reported(
    chrome: _UserChrome, site: str
) -> None:
    """The end of a tab that follows the attach answer at once is handed on.

    The session was named by the attaching thread once it woke up: what
    its reader had read by then was of no session it knew, and a tab
    closed in that instant was never reported.  The attaching thread is
    held as it takes the answer, the widest that window gets.
    """
    ended: list[str] = []
    following = chrome.open_tab(site + "/next", "Next")
    session = _DevToolsTab(chrome.url, following)
    with Pause(getattr(Future, "_Future__get_result").__code__, _is_attach_answer) as taking:
        attaching = threading.Thread(
            target=session.attach, args=(lambda _method, _params: None, ended.append), daemon=True
        )
        attaching.start()
        assert taking.paused.wait(30)
        try:
            chrome.close_tab(following)
            _wait(lambda: ended, "the report of the tab's end", timeout=10)
        finally:
            taking.release()
            attaching.join(30)
            session.detach()
    assert ended == ["The tab was closed."]
    assert not _session_threads()


def test_a_command_given_up_on_is_forgotten_and_its_late_answer_ignored(
    chrome: _UserChrome, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A command given up on leaves nothing behind, and its answer, when it comes, ends nothing.

    Each one used to stay in the session's table until its answer came:
    for as long as the session lasted, when none did.
    """
    ended: list[str] = []
    session = _DevToolsTab(chrome.url, chrome.target("Board"))
    session.attach(lambda _method, _params: None, ended.append)
    link = session._link
    assert link is not None
    late = {"expression": "new Promise(done => setTimeout(done, 1500))", "awaitPromise": True}
    with monkeypatch.context() as short:
        short.setattr(web_use_tool, "_DEVTOOLS_TAB_TIMEOUT_SECS", 0.5)
        for _ in range(2):
            with pytest.raises(MirrorError, match="did not answer Runtime.evaluate"):
                session.send("Runtime.evaluate", late)
            assert not link._answers
    # Both late answers have come by the time this one does.
    last = {"expression": "new Promise(done => setTimeout(() => done(7), 2000))"}
    seven = session.send("Runtime.evaluate", {**last, "awaitPromise": True})
    assert seven["result"]["value"] == 7
    assert not ended
    session.detach()
    assert not _session_threads()


@pytest.mark.skipif(sys.platform == "win32", reason="SIGSTOP")
def test_a_browser_that_stops_reading_holds_neither_a_command_nor_the_detach(
    chrome: _UserChrome, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A command the browser does not take in fails at its deadline, and the detach behind it runs.

    The write of a long paste to a browser that had stopped reading
    never returned: the one thread that makes a mirror's calls stayed
    in it, and so did the detach queued behind it.
    """
    session = _DevToolsTab(chrome.url, chrome.target("Board"))
    session.attach(lambda _method, _params: None, lambda _reason: None)
    monkeypatch.setattr(web_use_tool, "_DEVTOOLS_TAB_TIMEOUT_SECS", 1.0)
    # Random, as the connection compresses what it sends: megabytes more
    # than it takes for a browser that reads nothing.
    paste = secrets.token_urlsafe(12_000_000)
    with ThreadPoolExecutor(1) as worker:
        os.killpg(chrome.proc.pid, signal.SIGSTOP)
        try:
            pasted = worker.submit(session.send, "Input.insertText", {"text": paste})
            let_go = worker.submit(session.detach)
            with pytest.raises(MirrorError):
                pasted.result(15)
            let_go.result(15)
        finally:
            os.killpg(chrome.proc.pid, signal.SIGCONT)  # a write still under way is let go on
    with pytest.raises(MirrorError, match="not attached"):
        session.send("Page.enable", {})
    assert not _session_threads()


def test_a_debugging_port_that_trickles_its_answer_holds_no_attach(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The address of the DevTools websocket is asked for within the time one command has.

    The time bounded each read, not the answer: a port that sent a byte
    every 10 ms held the attach, and the thread of its mirror, for as
    long as it went on.
    """
    monkeypatch.setattr(web_use_tool, "_DEVTOOLS_TAB_TIMEOUT_SECS", 1.0)
    for head in (b"HTTP/1.1 200 OK\r\nX-Trickle: ", b"HTTP/1.1 200 OK\r\n\r\n"):
        port = socket.create_server(("127.0.0.1", 0))
        port.settimeout(30)  # the accept, should the session never connect
        hung_up = threading.Event()
        peer = threading.Thread(target=_trickle, args=(port, head, b" ", hung_up), daemon=True)
        peer.start()
        started = time.monotonic()
        with pytest.raises(MirrorError, match="cannot be reached"):
            _DevToolsTab(f"http://127.0.0.1:{port.getsockname()[1]}", "t").attach(
                lambda _method, _params: None, lambda _reason: None
            )
        elapsed = time.monotonic() - started
        peer.join(60)
        assert elapsed < 4.0, f"waited {elapsed:.2f}s for the 1s a command has"
        assert hung_up.is_set() and not peer.is_alive(), "the connection stayed open"


def test_a_debugging_port_is_asked_as_any_http_server_is(chrome: _UserChrome, site: str) -> None:
    """The DevTools websocket is found behind a redirect, and an error is no answer.

    The request that ends at a deadline read the first reply whatever
    its status: a debugging port that had moved gave "no JSON", and the
    page of an error was read as the browser's answer.
    """
    board = chrome.target("Board")
    session = _DevToolsTab(f"{site}/moved/{chrome.url.rsplit(':', 1)[1]}", board)
    session.attach(lambda _method, _params: None, lambda _reason: None)
    try:
        title = session.send("Runtime.evaluate", {"expression": "document.title"})
        assert title["result"]["value"] == "Board"
    finally:
        session.detach()
    with pytest.raises(MirrorError, match="cannot be reached: HTTP Error 404"):
        _DevToolsTab(f"{site}/gone", board).attach(
            lambda _method, _params: None, lambda _reason: None
        )


def test_a_stop_while_attaching_again_leaves_no_browser_tab_without_an_owner(
    daemon: tuple[AgentServer, ConnPrinter], chrome: _UserChrome, tool: WebUseTool
) -> None:
    """A Stop in the detach of an attach to the same Chrome leaves its Browser tabs the tool's.

    They were set aside for the detach in a variable of the call: the
    Stop took it along, and the tabs stayed on every surface for good.
    """
    server, printer = daemon
    assert tool.attach_to_chrome(chrome.url).startswith("Page: Board")
    shown = _opened(printer)["tab_id"]
    fired = threading.Event()
    with (
        Pause(web_use_tool._cdp_call.__code__, functools.partial(_stop_once, fired)),
        pytest.raises(ToolCallInterrupted),
    ):
        tool.attach_to_chrome(chrome.url)
    assert fired.is_set()
    tool.close_browser()
    _wait(lambda: _events(printer, "closeBrowserTab", tab_id=shown), "the tab to close", 10)
    assert _tabs_shown(server, printer) == []
    assert chrome.titles() == ["Board"]
