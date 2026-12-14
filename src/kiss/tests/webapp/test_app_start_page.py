# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The start page (``media/appStart.html``) keeps polling a daemon that accepts but never answers.

The page probes the daemon every half second and reschedules the probe
from the fetch's rejection handler.  A daemon whose listening socket is
bound but whose request loop is not serving yet accepts the connection
and never answers: the fetch neither fulfils nor rejects, so without a
timeout on the probe the dots froze and the counter went stale until
Chromium's own network timeout (minutes) finally rejected it.

The page it hands over to on macOS (``media/appWindow.html``, served by
the daemon) opens the ``?url=`` it is given.  Any site can link to that
page, so it opens a page of the daemon only: a ``javascript:`` URL would
run in the daemon's origin and any other URL would leave it.  Of the
pages that start while no popup is connected, one opens the popup; the
others close themselves once it is connected, which a real daemon
learns from its webapp, the popup.
"""

from __future__ import annotations

import html
import http.server
import socket
import threading
import time
import urllib.parse
from pathlib import Path

from kiss.core.brand import BRAND
from kiss.server import standalone_app
from kiss.tests.conftest import find_free_port, wait_for
from kiss.tests.server.test_explorer_scm_commands import (
    harness,  # noqa: F401  (module fixture used by param name)
)
from kiss.tests.webapp.test_workspace_sections import (
    browser,  # noqa: F401  (module fixture used by param name)
)

# When a start page last noted that it opens the popup (its ``Date.now()``), else null.
_NOTED_JS = "localStorage.getItem('kissAppWindowOpening')"


class _Answer(http.server.BaseHTTPRequestHandler):
    """A stand-in daemon answering every request with an empty page."""

    def do_GET(self) -> None:  # noqa: N802
        """Answer ``200`` with an empty HTML body (a 204 would abort the navigation)."""
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        """Keep the test output clean."""


def _hold_connections(
    listener: socket.socket, held: list[socket.socket], stop: threading.Event
) -> None:
    """Accept every connection on *listener* and keep it open without answering.

    The accept is bounded by the listener's timeout so the loop notices
    *stop*: closing or shutting down a listening socket does not wake a
    blocked ``accept()`` on macOS or Windows (ENOTCONN / WSAENOTCONN).
    """
    while not stop.is_set():
        try:
            conn, _addr = listener.accept()
        except TimeoutError:
            continue
        except OSError:
            return
        held.append(conn)


def test_a_silent_daemon_does_not_freeze_the_start_page() -> None:
    """A probe the daemon accepts but never answers is given up and polling continues."""
    from playwright.sync_api import sync_playwright

    port = find_free_port()
    daemon = f"http://127.0.0.1:{port}"
    url = standalone_app.start_page_url(f"{daemon}/landing", daemon)
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", port))
    listener.listen()
    listener.settimeout(0.1)
    held: list[socket.socket] = []
    stop = threading.Event()
    acceptor = threading.Thread(
        target=_hold_connections, args=(listener, held, stop), daemon=True
    )
    acceptor.start()
    with sync_playwright() as p:
        browser = p.chromium.launch()
        try:
            page = browser.new_page()
            page.goto(url)
            assert page.title() == BRAND["product_name"]
            # The first probe is accepted and never answered; a bounded
            # probe gives up and the catch branch paints the dots.
            page.wait_for_function(
                "document.getElementById('dots').textContent !== ''",
                timeout=6000, polling=100,
            )
            assert page.url == url, "the page moved on without an answer"
            assert held, "the silent daemon never saw the probe"
            # The acceptor must be out of accept() before the port is
            # handed to the answering daemon below.
            stop.set()
            acceptor.join(timeout=5)
            assert not acceptor.is_alive(), "the acceptor kept the port"
            listener.close()
            for conn in held:
                conn.close()
            httpd = http.server.HTTPServer(("127.0.0.1", port), _Answer)
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            try:
                page.wait_for_url(f"{daemon}/landing", timeout=5000)
            finally:
                httpd.shutdown()
        finally:
            browser.close()


class _Site(http.server.BaseHTTPRequestHandler):
    """A stand-in daemon that records which of its other pages are requested.

    It serves the packaged ``appWindow.html`` and ``appWindow.js``,
    says that no popup is open (a daemon learns that one is from the
    popup's WebSocket connection, which these pages do not make), and
    at ``/link?to=<url>`` a page linking to *url* in the window the
    app lives in.  ``requested`` lists ``(Host, path)`` of the rest,
    each a page that loads ``appWindow.js`` as the webapp does.
    ``asked`` has an entry per answered question about the popup: the
    first two are answered ``"together"`` when the second comes within
    a second of the first (``together``), every other one ``"alone"``.
    """

    requested: list[tuple[str, str]] = []
    asked: list[str] = []
    together = threading.Barrier(2)

    def do_GET(self) -> None:  # noqa: N802
        """Serve the pages above, a page of the webapp for anything else."""
        path, _, query = self.path.partition("?")
        if path in (standalone_app.APP_WINDOW_PAGE, "/media/appWindow.js"):
            body = (standalone_app.MEDIA_DIR / Path(path).name).read_bytes()
        elif path == standalone_app.APP_WINDOW_API:
            try:
                self.together.wait(timeout=1)
                self.asked.append("together")
            except threading.BrokenBarrierError:
                self.asked.append("alone")
            body = b'{"open": false}'
        elif path == "/link":
            to = html.escape(urllib.parse.parse_qs(query)["to"][0])
            body = f'<a target="kiss-app-window" href="{to}">open</a>'.encode()
        else:
            self.requested.append((self.headers["Host"], self.path))
            body = b'<script src="/media/appWindow.js"></script>'
        self.send_response(200)
        self.send_header("Content-Type", "text/javascript" if path.endswith(".js") else "text/html")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        """Keep the test output clean."""


def _site() -> http.server.ThreadingHTTPServer:
    """Start the stand-in daemon with nothing recorded; the caller shuts it down."""
    _Site.requested, _Site.asked = [], []
    _Site.together = threading.Barrier(2)
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Site)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


def test_the_app_window_page_opens_only_the_daemons_own_pages() -> None:
    """``appWindow.html`` opens a ``?url=`` on its own origin and nothing else."""
    from playwright.sync_api import sync_playwright

    httpd = _site()
    daemon = f"127.0.0.1:{httpd.server_address[1]}"
    elsewhere = f"localhost:{httpd.server_address[1]}"  # the same site, another origin
    window_page = f"http://{daemon}{standalone_app.APP_WINDOW_PAGE}?url="
    with sync_playwright() as p:
        browser = p.chromium.launch()
        try:
            page = browser.new_page()
            with page.expect_popup() as popup:
                page.goto(standalone_app.app_window_url(f"http://{daemon}/app"))
            popup.value.wait_for_url(f"http://{daemon}/app")
            assert _Site.requested == [(daemon, "/app")]
            # A link on another site into the app's window: its script
            # must not run as the daemon's page.
            script = urllib.parse.quote("javascript:void(fetch('/stolen'))")
            link = urllib.parse.quote(window_page + script)
            page.goto(f"http://{elsewhere}/link?to={link}")
            with page.expect_popup() as popup:
                page.click("a")
            popup.value.wait_for_load_state("networkidle")
            # Another site, also when spelled as a path of this one.
            for away in (f"http://{elsewhere}/away", f"/\\{elsewhere}/away"):
                page.goto(window_page + urllib.parse.quote(away))
                page.wait_for_load_state("networkidle")
            assert _Site.requested == [(daemon, "/app")]
        finally:
            browser.close()
            httpd.shutdown()


def test_app_pages_that_start_together_open_one_popup() -> None:
    """Of the app pages that start while no popup is connected, one opens the popup.

    Two starts at once (``kiss-app`` run twice) are two pages of one
    browser that both learn from the daemon that no popup is connected.
    One of them opens it.  The other waits for that popup to connect
    and opens none, unless the popup closes before it connected: the
    page that waited then opens the next one, and does not wait for
    the note of the first to run out, which that popup took back.
    """
    from playwright.sync_api import sync_playwright

    httpd = _site()
    daemon = f"127.0.0.1:{httpd.server_address[1]}"
    app = (daemon, "/app")
    url = standalone_app.app_window_url(f"http://{daemon}/app")
    with sync_playwright() as p:
        browser = p.chromium.launch()
        try:
            context = browser.new_context()  # one browser profile: every page is of it
            starts = [context.new_page(), context.new_page()]
            with context.expect_page() as opened:
                for start in starts:
                    start.goto(url, wait_until="commit")
            popup = opened.value
            # The page that opened none asks on: the popup is not connected yet.
            assert wait_for(lambda: len(_Site.asked) > 2 or _Site.requested.count(app) > 1)
            assert _Site.requested.count(app) == 1, "both pages opened a popup"
            # It asked after the other had opened the popup: one page at a time asks and opens.
            assert _Site.asked[0] == "alone", "both pages asked before either opened"
            # The popup closes before it connected: the page that waited opens the next.
            popup.wait_for_load_state()
            noted = int(popup.evaluate(_NOTED_JS))
            with context.expect_page() as opened:
                popup.evaluate("setTimeout(() => window.close())")
            opened.value.wait_for_url(f"http://{daemon}/app")
            assert _Site.requested.count(app) == 2
            # It notes the next as it opens it: that is before the first note ran out.
            waited = int(opened.value.evaluate(_NOTED_JS)) - noted
            assert 0 <= waited < standalone_app.APP_WINDOW_SETTLE_SECS * 1000, waited
        finally:
            browser.close()
            httpd.shutdown()


def _start(page, url: str) -> None:
    """Take *page* to the start page *url* the way the window ``kiss-app`` opens comes to it.

    That window shows no page before it.  A page that has one behind it
    (``goto`` leaves the blank page of a new tab there) may not close
    itself.
    """
    page.evaluate("url => location.replace(url)", url)


def test_app_pages_close_themselves_once_the_popup_is_connected(
    browser, harness, monkeypatch, tmp_path,  # noqa: F811
) -> None:
    """A start page that learns from the daemon that the popup is connected closes itself.

    The daemon is a real one and the popup its webapp, whose connection
    (``/ws?appWindow=1``) is what tells the daemon that the popup is
    open.  Of two starts at once one opens the popup and the other asks
    on until the popup is connected; a third starts after that.  Every
    one of them closes itself, and none but the first notes an opening:
    the popup stays the only one.
    """
    # On macOS the daemon would look for the app's browser under HOME as the popup connects.
    monkeypatch.setenv("HOME", str(tmp_path))
    context = browser.new_context(ignore_https_errors=True)
    try:
        url = standalone_app.app_window_url(harness.base_url + "/")
        starts = [context.new_page(), context.new_page()]
        with context.expect_page() as opened:
            for start in starts:
                _start(start, url)
        popup = opened.value
        popup.wait_for_load_state("domcontentloaded")
        noted = popup.evaluate(_NOTED_JS)
        assert noted, "the page that opened the popup left no note of it"
        # The popup connects: the daemon itself answers that it is open.
        state = harness.base_url + standalone_app.APP_WINDOW_API
        deadline = time.monotonic() + 30
        while not context.request.get(state).json()["open"]:
            assert time.monotonic() < deadline, "the daemon never saw the popup connect"
            popup.wait_for_timeout(100)
        late = context.new_page()
        with late.expect_event("close", timeout=10000):
            _start(late, url)
        while not all(start.is_closed() for start in starts):
            assert time.monotonic() < deadline, "a page that started with the popup stayed open"
            popup.wait_for_timeout(50)
        assert context.pages == [popup], "a start page opened a popup of its own"
        assert popup.evaluate(_NOTED_JS) == noted, "a start page noted a popup of its own"
    finally:
        context.close()
