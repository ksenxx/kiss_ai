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

Both pages are the first pictures of one start: what replaces them is
the webapp under its loading cover (``#kiss-server-loading`` of
``chat.html``).  The tests of the look hold the three against each
other: the ring and the line of text at the same place and drawn alike
on the same canvas, so that a page replacing another moves nothing, the
rings of the two pages at the angle the clock gives them, and the start
page's late texts in room that is kept for them.
"""

from __future__ import annotations

import contextlib
import html
import http.server
import json
import mimetypes
import os
import re
import socket
import threading
import time
import urllib.parse
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path

import pytest

from kiss.core.brand import BRAND
from kiss.server import standalone_app, web_server
from kiss.tests.conftest import (
    find_free_port,
    nproc_limit_lowered_to_one,
    stops_after_stale_readiness,
    thread_start_can_be_starved,
    wait_for,
)
from kiss.tests.server.test_explorer_scm_commands import (
    harness,  # noqa: F401  (module fixture used by param name)
)
from kiss.tests.webapp.test_workspace_sections import (
    browser,  # noqa: F401  (module fixture used by param name)
)

# When a start page last noted that it opens the popup (its ``Date.now()``), else null.
_NOTED_JS = "localStorage.getItem('kissAppWindowOpening')"

_WATCHDOG_MS = 60_000
"""How long a step of the start page gets: a watchdog, not a measure of its speed.

A step takes well under two seconds, but Chromium may run the page's
process only now and then under a loaded full run (``_HANDOFF_SECS`` of
``test_standalone_app.py`` records gaps of 3 to 20 s).
"""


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


class _SilentDaemon:
    """Listen on *port* and hold every connection open without answering, until :meth:`close`."""

    def __init__(self, port: int) -> None:
        self.held: list[socket.socket] = []
        self._stop = threading.Event()
        self._listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            self._listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self._listener.bind(("127.0.0.1", port))
            self._listener.listen()
            self._listener.settimeout(0.1)
            self._acceptor = threading.Thread(target=self._hold_connections, daemon=True)
            self._acceptor.start()
        except BaseException:
            self._listener.close()
            raise

    def _hold_connections(self) -> None:
        """Accept every connection and keep it open without answering.

        The accept is bounded by the listener's timeout so the loop notices
        ``_stop``: closing or shutting down a listening socket does not wake a
        blocked ``accept()`` on macOS or Windows (ENOTCONN / WSAENOTCONN).
        """
        while not self._stop.is_set():
            try:
                conn, _addr = self._listener.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            self.held.append(conn)

    def close(self) -> None:
        """Stop accepting and close the listener and every held connection; idempotent.

        The acceptor is out of ``accept()`` when this returns, so the port
        can be handed to another server.
        """
        self._stop.set()
        self._acceptor.join(timeout=5)
        assert not self._acceptor.is_alive(), "the acceptor kept the port"
        self._listener.close()
        for conn in self.held:
            conn.close()


class _Server(http.server.ThreadingHTTPServer):
    """A stand-in daemon serving each connection on its own thread.

    Chromium may hold an idle spare connection open, which would park a
    one-request-at-a-time server and its shutdown.  Closed, it drops the
    connections it accepted, so no request reaches it once a test is
    done with it, and joins their handlers.
    """

    daemon_threads = False

    def __init__(
        self, address: tuple[str, int], handler: type[http.server.BaseHTTPRequestHandler],
    ) -> None:
        # Set first: a failed bind calls server_close from the constructor.
        self.connections: list[socket.socket] = []
        super().__init__(address, handler)

    def get_request(self) -> tuple[socket.socket, object]:
        """Accept a connection and keep it for :meth:`server_close`."""
        conn, addr = super().get_request()
        self.connections.append(conn)
        return conn, addr

    def server_close(self) -> None:
        """Drop every connection still open, close the listening socket and join the handlers."""
        for conn in self.connections:
            with contextlib.suppress(OSError):  # its handler closed it already
                conn.shutdown(socket.SHUT_RDWR)
            if os.name == "nt":
                # Windows wakes a blocked read only when the socket is
                # closed, and ``close()`` waits for the handler's ``rfile``:
                # an idle connection kept the join below for 120 s.
                with contextlib.suppress(OSError):  # its handler closed it already
                    socket.close(conn.detach())
        # ThreadingMixIn lists a handler thread before starting it: one
        # whose start failed would make the join raise over that error.
        threads = vars(self).get("_threads")
        if threads is not None:
            threads.reap()
        super().server_close()


@contextlib.contextmanager
def _serving(httpd: _Server) -> Iterator[_Server]:
    """Serve *httpd* in a thread; stop it and close it on exit.

    The listener's accept has a deadline: the connection ``select``
    announced may be gone when the serving loop accepts it, and an
    accept with no deadline would then block ``shutdown``.  A loop that
    never started is not waited for.
    """
    httpd.socket.settimeout(0.5)
    try:
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            yield httpd
        finally:
            httpd.shutdown()
            thread.join(10)
    finally:
        httpd.server_close()


def test_a_silent_daemon_does_not_freeze_the_start_page() -> None:
    """A probe the daemon accepts but never answers is given up and polling continues."""
    from playwright.sync_api import sync_playwright

    port = find_free_port()
    daemon = f"http://127.0.0.1:{port}"
    url = standalone_app.start_page_url(f"{daemon}/landing", daemon)
    silent = _SilentDaemon(port)
    with contextlib.closing(silent), sync_playwright() as p:
        browser = p.chromium.launch()
        try:
            page = browser.new_page()
            page.goto(url)
            assert page.title() == BRAND["product_name"]
            # The first probe is accepted and never answered; a bounded
            # probe gives up and the catch branch paints the dots.
            page.wait_for_function(
                "document.getElementById('dots').textContent !== ''",
                timeout=_WATCHDOG_MS, polling=100,
            )
            assert page.url == url, "the page moved on without an answer"
            assert silent.held, "the silent daemon never saw the probe"
            silent.close()
            with _serving(_Server(("127.0.0.1", port), _Answer)):
                page.wait_for_url(f"{daemon}/landing", timeout=_WATCHDOG_MS)
        finally:
            browser.close()


class _Site(http.server.BaseHTTPRequestHandler):
    """A stand-in daemon that records which of its other pages are requested.

    It serves the packaged ``appWindow.html``, ``theme.js`` and ``appWindow.js``,
    says that no popup is open (a daemon learns that one is from the
    popup's WebSocket connection, which these pages do not make), and
    at ``/link?to=<url>`` a page linking to *url* in the window the
    app lives in.  What it records is its server's (:class:`_SiteServer`),
    so a late request of an earlier test's page cannot reach the next one.
    """

    server: _SiteServer  # pyright: ignore[reportIncompatibleVariableOverride]

    def do_GET(self) -> None:  # noqa: N802
        """Serve the pages above, a page of the webapp for anything else."""
        site = self.server
        path, _, query = self.path.partition("?")
        if path in (standalone_app.APP_WINDOW_PAGE, "/media/appWindow.js", "/media/theme.js"):
            body = (standalone_app.MEDIA_DIR / Path(path).name).read_bytes()
        elif path == standalone_app.APP_WINDOW_API:
            try:
                site.together.wait(timeout=1)
                site.asked.append("together")
            except threading.BrokenBarrierError:
                site.asked.append("alone")
            body = b'{"open": false}'
        elif path == "/hold.js":
            site.held.append(self.path)
            assert site.release.wait(timeout=60), "the test never released the page"
            body = b""
        elif path == "/link":
            to = html.escape(urllib.parse.parse_qs(query)["to"][0])
            body = f'<a target="kiss-app-window" href="{to}">open</a>'.encode()
        else:
            site.requested.append((self.headers["Host"], self.path))
            body = b'<script src="/hold.js"></script><script src="/media/appWindow.js"></script>'
        self.send_response(200)
        self.send_header("Content-Type", "text/javascript" if path.endswith(".js") else "text/html")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        """Keep the test output clean."""


class _SiteServer(_Server):
    """The stand-in daemon of :class:`_Site` on a free port, with nothing recorded yet.

    ``requested`` lists ``(Host, path)`` of the pages of the webapp, each
    a page that loads ``appWindow.js`` as the webapp does.  ``asked`` has
    an entry per answered question about the popup: the first two are
    answered ``"together"`` when the second comes within a second of the
    first (``together``), every other one ``"alone"``.  A page of the
    webapp loads ``/hold.js`` before ``appWindow.js``, as the webapp's
    scripts come before it: ``held`` lists those requests, each answered
    once ``release`` is set (it starts set, and is set again as it closes).
    """

    def __init__(self) -> None:
        self.requested: list[tuple[str, str]] = []
        self.asked: list[str] = []
        self.together = threading.Barrier(2)
        self.held: list[str] = []
        self.release = threading.Event()
        self.release.set()
        super().__init__(("127.0.0.1", 0), _Site)

    def server_close(self) -> None:
        """Release the held requests, then close as :class:`_Server` does."""
        self.release.set()
        super().server_close()


def test_the_stand_in_daemons_stop_whatever_their_clients_do() -> None:
    """A stand-in daemon stops and closes with no request reaching it afterwards.

    Not held up by a connection ``select`` announced that is gone when
    the loop accepts, nor by a request held at ``/hold.js``; a
    connection still open when it closes is answered nothing more.  A
    serving thread that cannot start leaves the server closed, not its
    caller waiting for a loop that never ran.
    """
    answer = _Server(("127.0.0.1", 0), _Answer)
    with _serving(answer):
        assert stops_after_stale_readiness(answer.server_address[1], answer.shutdown)
    site = _SiteServer()
    port = site.server_address[1]
    with (
        socket.create_connection(("127.0.0.1", port), timeout=10) as idle,
        socket.create_connection(("127.0.0.1", port), timeout=10) as held,
    ):
        with _serving(site):
            site.release.clear()
            held.sendall(b"GET /hold.js HTTP/1.1\r\nHost: x\r\n\r\n")
            assert wait_for(lambda: bool(site.held) and len(site.connections) == 2)
            assert stops_after_stale_readiness(port, site.shutdown)
            closing = time.monotonic()
        assert time.monotonic() - closing < 10, "the held request held up the close"
        with contextlib.suppress(OSError):  # the peer's reset
            idle.sendall(b"GET /after-close HTTP/1.1\r\nHost: x\r\n\r\n")
            assert idle.recv(1024) == b"", "a closed site answered"
        assert ("x", "/after-close") not in site.requested
    if thread_start_can_be_starved():
        starved = _Server(("127.0.0.1", 0), _Answer)
        with pytest.raises(RuntimeError), nproc_limit_lowered_to_one(), _serving(starved):
            pass
        assert starved.socket.fileno() == -1, "the listener was left open"
        # A request whose handler thread cannot start: the client is
        # dropped and the server still closes cleanly.
        running = _Server(("127.0.0.1", 0), _Answer)
        with _serving(running):
            with (
                nproc_limit_lowered_to_one(),
                socket.create_connection(("127.0.0.1", running.server_address[1]), timeout=10) as c,
            ):
                assert c.recv(1024) == b""
        assert running.socket.fileno() == -1, "the listener was left open"


def test_the_app_window_page_opens_only_the_daemons_own_pages() -> None:
    """``appWindow.html`` opens a ``?url=`` on its own origin and nothing else."""
    from playwright.sync_api import sync_playwright

    site = _SiteServer()
    daemon = f"127.0.0.1:{site.server_address[1]}"
    elsewhere = f"localhost:{site.server_address[1]}"  # the same site, another origin
    window_page = f"http://{daemon}{standalone_app.APP_WINDOW_PAGE}?url="
    with _serving(site), sync_playwright() as p:
        browser = p.chromium.launch()
        try:
            page = browser.new_page()
            with page.expect_popup() as popup:
                page.goto(standalone_app.app_window_url(f"http://{daemon}/app"))
            popup.value.wait_for_url(f"http://{daemon}/app")
            assert site.requested == [(daemon, "/app")]
            # A link on another site into the app's window: its script
            # must not run as the daemon's page.
            script = urllib.parse.quote("javascript:void(fetch('/stolen'))")
            link = urllib.parse.quote(window_page + script)
            page.goto(f"http://{elsewhere}/link?to={link}")
            with page.expect_popup() as popup:
                page.click("a")
            popup.value.wait_for_load_state("networkidle")
            # Another site, also when spelled as a path of this one.
            # The page then starts nothing, and shows no loading cover either.
            for away in (f"http://{elsewhere}/away", f"/\\{elsewhere}/away"):
                page.goto(window_page + urllib.parse.quote(away))
                page.wait_for_load_state("networkidle")
                assert page.locator("#kiss-server-loading").is_hidden()
            assert site.requested == [(daemon, "/app")]
        finally:
            browser.close()


def test_app_pages_that_start_together_open_one_popup() -> None:
    """Of the app pages that start while no popup is connected, one opens the popup.

    Two starts at once (``kiss-app`` run twice) are two pages of one
    browser that both learn from the daemon that no popup is connected.
    One of them opens it.  The other waits for that popup to connect
    and opens none, also while the popup reloads, unless the popup
    closes before it connected: the page that waited then opens the
    next one, and does not wait for the note of the first to run out,
    which that popup cut short.
    """
    from playwright.sync_api import sync_playwright

    site = _SiteServer()
    daemon = f"127.0.0.1:{site.server_address[1]}"
    app = (daemon, "/app")
    url = standalone_app.app_window_url(f"http://{daemon}/app")
    with _serving(site), sync_playwright() as p:
        browser = p.chromium.launch()
        try:
            context = browser.new_context()  # one browser profile: every page is of it
            starts = [context.new_page(), context.new_page()]
            with context.expect_page() as opened:
                for start in starts:
                    start.goto(url, wait_until="commit")
            popup = opened.value
            # The page that opened none asks on: the popup is not connected yet.
            assert wait_for(lambda: len(site.asked) > 2 or site.requested.count(app) > 1)
            assert site.requested.count(app) == 1, "both pages opened a popup"
            # It asked after the other had opened the popup: one page at a time asks and opens.
            assert site.asked[0] == "alone", "both pages asked before either opened"
            # The popup closes before it connected: the page that waited opens the next.
            popup.wait_for_load_state()
            noted = int(popup.evaluate(_NOTED_JS))
            # A reload (a failed asset, an offline shell) keeps the popup, which
            # notes anew as it leaves: while the next page waits for its scripts
            # (here until released, three seconds on), the page that waits opens none.
            site.release.clear()
            held = len(site.held)
            popup.evaluate("setTimeout(() => location.reload())")
            assert wait_for(lambda: site.requested.count(app) == 2)  # the reload
            assert wait_for(lambda: len(site.held) > held), "the reload never asked for its script"
            waiting = next(page for page in context.pages if page is not popup)
            renoted = waiting.evaluate(_NOTED_JS)
            assert renoted is not None and int(renoted) >= noted, "the reload took back the note"
            popup.wait_for_timeout(3000)
            assert [page for page in context.pages if page.url.endswith("/app")] == [popup]
            site.release.set()
            popup.wait_for_load_state()
            assert site.requested.count(app) == 2
            # A reload called off leaves the page as it was, which then closes,
            # as a user closes it (its page is not told it closes): the page
            # that waited opens the next, and only that one (a page the browser
            # opens, not a request: the reload's may come late).
            popup.evaluate("location.reload(); window.stop()")
            closed = int(popup.evaluate("Date.now()"))
            pages = list(context.pages)
            with context.expect_page() as opened:
                popup.close(run_before_unload=True)
            opened.value.wait_for_url(f"http://{daemon}/app")
            assert [page for page in context.pages if page not in pages] == [opened.value]
            # It notes the next as it opens it: well before the note ran out.
            waited = int(opened.value.evaluate(_NOTED_JS)) - closed
            assert 0 <= waited < standalone_app.APP_WINDOW_SETTLE_SECS * 1000 / 2, waited
        finally:
            browser.close()


class _Webapp(http.server.BaseHTTPRequestHandler):
    """A stand-in daemon that serves the webapp and leaves its socket unanswered.

    ``/`` is the page a daemon serves and ``/media/...`` are its files,
    and it says that no popup is open.  The page's socket (``/ws``) is
    accepted and never answered, as by a daemon that is still coming
    up, so the page stays under its loading cover.
    """

    def do_GET(self) -> None:  # noqa: N802
        """Serve the page and its files, hold the socket, find nothing else."""
        path = self.path.partition("?")[0]
        body: bytes | None = None
        if path == "/ws":
            self.rfile.read(1)  # returns once the page has gone
            return
        if path == "/":
            body = web_server._build_html().encode()
        elif path == standalone_app.APP_WINDOW_API:
            body = b'{"open": false}'
        elif path.startswith("/media/"):
            body = web_server._read_media_file(path.removeprefix("/media/"))
        if body is None:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", mimetypes.guess_type(path)[0] or "text/html")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        """Keep the test output clean."""


class _Patient(_Server):
    """Keeps the webapp's burst of some forty connections waiting instead of resetting them."""

    request_queue_size = 128


def _webapp(port: int = 0) -> contextlib.AbstractContextManager[_Server]:
    """Serve the stand-in daemon of the webapp on *port* until the ``with`` ends."""
    return _serving(_Patient(("127.0.0.1", port), _Webapp))


# The window, in CSS pixels.
_WINDOW = {"width": 1280, "height": 800}

# What a window shows of the loading cover: where its ring and its line are (numbers, CSS
# pixels) and how they, the canvas and the aurora are drawn.  The aurora is the ``::before``
# of the element the argument selects: the cover's own on the start pages, ``#app``'s in the
# webapp.  A turning ring keeps its centre, so that is what places it.
_LOOK_JS = """
(auroraOf) => {
  const cover = document.getElementById('kiss-server-loading');
  const ring = cover.querySelector('.kiss-server-loading-spinner');
  const line = cover.querySelector('.kiss-server-loading-msg');
  const ringBox = ring.getBoundingClientRect();
  const lineBox = line.getBoundingClientRect();
  const drawn = getComputedStyle(ring);
  const type = getComputedStyle(line);
  const aurora = getComputedStyle(document.querySelector(auroraOf), '::before');
  const root = getComputedStyle(document.documentElement).backgroundColor;
  return {
    ringX: ringBox.x + ringBox.width / 2,
    ringY: ringBox.y + ringBox.height / 2,
    ringWidth: ring.offsetWidth,
    ringHeight: ring.offsetHeight,
    lineX: lineBox.x + lineBox.width / 2,
    lineTop: lineBox.top,
    lineHeight: lineBox.height,
    canvas: root === 'rgba(0, 0, 0, 0)' ? getComputedStyle(document.body).backgroundColor : root,
    cover: getComputedStyle(cover).backgroundColor,
    ring: [drawn.backgroundImage, drawn.maskImage, drawn.borderRadius].join(' '),
    spin: [drawn.animationName, drawn.animationDuration, drawn.animationTimingFunction,
           drawn.animationIterationCount].join(' '),
    size: type.fontSize,
    font: [type.lineHeight, type.fontWeight, type.letterSpacing, type.fontFamily].join(' '),
    ink: type.color + ' ' + type.webkitFontSmoothing,
    aurora: aurora.content === 'none' ? 'none' : aurora.backgroundImage,
  };
}
"""

# The start page's own texts and the cover's line, each as its text and its box.
_TEXTS_JS = """
() => Object.fromEntries(['name', 'waited', 'hint', 'line'].map((key) => {
  const el = key === 'line'
    ? document.querySelector('.kiss-server-loading-msg') : document.getElementById(key);
  const box = el.getBoundingClientRect();
  return [key, {says: el.textContent, left: box.left, top: box.top, right: box.right,
                bottom: box.bottom}];
}))
"""

# Settles once the page has drawn its next frame.
_NEXT_FRAME_JS = """
() => new Promise((drawn) => requestAnimationFrame(() => requestAnimationFrame(drawn)))
"""

# Takes the lock by which app-window pages take turns, for good; settles once it is held.
_HOLD_THE_LOCK_JS = """
() => new Promise((held) => {
  navigator.locks.request('kiss-app-window', () => { held(); return new Promise(() => {}); });
})
"""


def _differences(one: dict, other: dict) -> list[str]:
    """Return what two looks differ in: a place by over half a pixel, anything else at all."""
    differing = []
    for key, value in one.items():
        same = value == other[key] if isinstance(value, str) else abs(value - other[key]) <= 0.5
        if not same:
            differing.append(f"{key}: {value} / {other[key]}")
    return differing


@pytest.mark.parametrize(
    ("scheme", "canvas"), [("dark", "rgb(11, 15, 20)"), ("light", "rgb(248, 250, 252)")]
)
def test_the_webapp_under_its_cover_takes_the_start_pages_place(
    browser, scheme: str, canvas: str,  # noqa: F811
) -> None:
    """The start page and the webapp under its loading cover are one picture.

    The window shows the start page until the daemon answers and the
    webapp from then on, under its cover until its socket is connected.
    The ring and the line of the two are at the same place, of the same
    size and drawn alike on the same canvas, and the start page's
    aurora is the webapp's: the replacement moves nothing.  The start
    page takes the palette the system asks for; the webapp shows the
    same one to a user who chose it there.
    """
    port = find_free_port()
    daemon = f"http://127.0.0.1:{port}"
    context = browser.new_context(color_scheme=scheme, viewport=_WINDOW)
    context.add_init_script(
        f"try {{ localStorage.setItem('kissRemoteTheme', '{scheme}'); }} catch (e) {{}}"
    )
    try:
        page = context.new_page()
        page.goto(standalone_app.start_page_url(f"{daemon}/", daemon))
        page.wait_for_function("document.getElementById('dots').textContent !== ''")
        start = page.evaluate(_LOOK_JS, "#kiss-server-loading")
        assert start["canvas"] == start["cover"] == canvas
        # The daemon comes up: the page's next probe is answered.
        with _webapp(port):
            page.wait_for_url(f"{daemon}/")
            assert _differences(start, page.evaluate(_LOOK_JS, "#app")) == []
    finally:
        context.close()


def test_the_start_pages_late_texts_move_nothing(browser) -> None:  # noqa: F811
    """The dots, the seconds and the hint of a long wait leave the ring and the line in place.

    The page counts its dots from the first unanswered probe, shows the
    seconds from the tenth second and the hint from the 120th.  Here
    the window is left alone for twenty-one minutes (the page's clock
    jumps, as it does over a closed lid): the next probe writes a count
    of four digits and the hint.  The seconds then follow the line, the
    hint is under it and the app's name over the ring, all three inside
    the window, a narrow one too, and none of them took room from the
    ring or the line.
    """
    daemon = f"http://127.0.0.1:{find_free_port()}"  # nothing listens there
    context = browser.new_context(viewport=_WINDOW)
    try:
        page = context.new_page()
        page.clock.install()
        page.goto(standalone_app.start_page_url(f"{daemon}/", daemon))
        page.wait_for_function("document.getElementById('dots').textContent === '.'")
        early = page.evaluate(_LOOK_JS, "#kiss-server-loading")
        said = {key: text["says"] for key, text in page.evaluate(_TEXTS_JS).items()}
        name = BRAND["product_name"]
        assert said == {"name": name, "waited": "", "hint": "", "line": "Starting. "}
        page.clock.fast_forward("21:00")
        page.wait_for_function(
            "document.getElementById('hint').textContent !== ''"
            " && document.getElementById('dots').textContent === '...'"
        )
        assert _differences(early, page.evaluate(_LOOK_JS, "#kiss-server-loading")) == []
        for window in (_WINDOW, {"width": 360, "height": 300}):
            page.set_viewport_size(window)
            look = page.evaluate(_LOOK_JS, "#kiss-server-loading")
            texts = page.evaluate(_TEXTS_JS)
            name, waited, hint, line = (texts[key] for key in ("name", "waited", "hint", "line"))
            assert re.fullmatch(r"Starting\.{1,3} \(126\d s\)", line["says"]), line
            assert hint["says"] == (
                "The daemon has not answered yet; it is started at login and after an install."
            )
            assert abs(waited["top"] - line["top"]) <= 0.5, (waited, line)
            assert line["right"] <= waited["left"] < waited["right"] <= window["width"], waited
            assert 0 <= name["top"] < name["bottom"] <= look["ringY"] - look["ringHeight"] / 2, name
            assert line["bottom"] <= hint["top"] < hint["bottom"] <= window["height"], hint
            assert 0 <= hint["left"] < hint["right"] <= window["width"], hint
    finally:
        context.close()


# What a user may have chosen in the webapp (its "Appearance": theme, contrast, text size)
# and the hour of the day, with the canvas and the text size that then show.  The theme
# "auto" is dark from 7 pm up to 7 am, and a text size outside 10 to 20 px is not taken.
_APPEARANCES = [
    ({}, 12, "rgb(248, 250, 252)", "13px"),
    ({"kissRemoteTheme": "dark", "kissRemoteFontSize": "21"}, 12, "rgb(11, 15, 20)", "13px"),
    (
        {"kissRemoteTheme": "auto", "kissRemoteContrast": "high", "kissRemoteFontSize": "16"},
        20, "rgb(0, 0, 0)", "16px",
    ),
    ({"kissRemoteTheme": "auto"}, 3, "rgb(11, 15, 20)", "13px"),
    (
        {"kissRemoteTheme": "auto", "kissRemoteContrast": "high", "kissRemoteFontSize": "10"},
        12, "rgb(255, 255, 255)", "10px",
    ),
]

# The same on a system that asks for dark pages: where no theme is stored the pages follow
# the system, and a stored "light" is kept.
_ON_A_DARK_SYSTEM = [
    ({}, "rgb(11, 15, 20)"),
    ({"kissRemoteTheme": "light"}, "rgb(248, 250, 252)"),
]


def _window_page_and_cover(
    browser,  # noqa: F811
    base: str,
    stored: dict[str, str],
    hour: int,
    motion: str = "no-preference",
    scheme: str = "light",
) -> tuple[dict, dict]:
    """Return the looks of the app-window page and of the webapp's cover where *stored* was chosen.

    Each look has the line's text too (``says``).  The app-window page
    goes on to the webapp as soon as it may, so it is kept on screen the
    way a second start is: another page of the daemon holds the lock by
    which these pages take turns.  That page was given no ``?url=`` to
    go on to and so shows no cover.
    """
    context = browser.new_context(viewport=_WINDOW, reduced_motion=motion, color_scheme=scheme)
    try:
        context.add_init_script(
            f"try {{ Object.assign(localStorage, {json.dumps(stored)}); }} catch (e) {{}}"
        )
        context.clock.set_fixed_time(datetime(2026, 12, 22, hour))
        looks = []
        holder = context.new_page()
        holder.goto(base + standalone_app.APP_WINDOW_PAGE)
        assert holder.locator("#kiss-server-loading").is_hidden()
        holder.evaluate(_HOLD_THE_LOCK_JS)
        window = standalone_app.app_window_url(f"{base}/")
        for url, aurora in ((window, "#kiss-server-loading"), (f"{base}/", "#app")):
            page = context.new_page()
            page.goto(url)
            says = page.inner_text(".kiss-server-loading-msg")
            looks.append(page.evaluate(_LOOK_JS, aurora) | {"says": says})
        return looks[0], looks[1]
    finally:
        context.close()


def test_the_app_window_page_is_the_webapps_cover_in_the_look_chosen_there(
    browser,  # noqa: F811
) -> None:
    """The app-window page shows what the webapp's loading cover shows, in the user's appearance.

    On macOS the page is on screen between the start page and the
    webapp.  It takes the theme, the contrast and the text size the
    user chose in the webapp from where the webapp keeps them, and its
    ring and line (the same words) are where the cover has them.  A
    browser that keeps no site data (its ``localStorage`` is null)
    shows the webapp's defaults in both.  Where no theme is stored
    both follow the system, with or without site data.
    """
    with _webapp() as httpd:
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        forgetful = browser.browser_type.launch(args=["--disable-local-storage"])
        try:
            for stored, hour, canvas, size in _APPEARANCES:
                window, cover = _window_page_and_cover(browser, base, stored, hour)
                assert _differences(window, cover) == [], stored
                assert (window["canvas"], window["cover"], window["size"]) == (canvas, canvas, size)
            window, cover = _window_page_and_cover(forgetful, base, {"kissRemoteTheme": "dark"}, 12)
            assert _differences(window, cover) == []
            assert (window["canvas"], window["size"]) == _APPEARANCES[0][2:]
            for stored, canvas in _ON_A_DARK_SYSTEM:
                window, cover = _window_page_and_cover(browser, base, stored, 12, scheme="dark")
                assert _differences(window, cover) == [], stored
                assert (window["canvas"], window["cover"]) == (canvas, canvas), stored
            window, cover = _window_page_and_cover(forgetful, base, {}, 12, scheme="dark")
            assert _differences(window, cover) == []
            assert window["canvas"] == _ON_A_DARK_SYSTEM[0][1]
        finally:
            forgetful.close()


def test_a_waiting_app_window_page_follows_the_system_as_it_changes(
    browser,  # noqa: F811
) -> None:
    """An app-window page on screen turns dark or light with the system where no theme is stored.

    The page can wait for its turn for seconds, and the webapp it goes
    on to follows the system while it is open; the cover before it does
    the same, so the two never differ.  A stored choice is kept.
    """
    light, dark = _APPEARANCES[0][2], _ON_A_DARK_SYSTEM[0][1]
    with _webapp() as httpd:
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        for stored, on_a_dark_system in (({}, dark), ({"kissRemoteTheme": "light"}, light)):
            context = browser.new_context(viewport=_WINDOW, color_scheme="light")
            try:
                context.add_init_script(
                    f"try {{ Object.assign(localStorage, {json.dumps(stored)}); }} catch (e) {{}}"
                )
                holder = context.new_page()
                holder.goto(base + standalone_app.APP_WINDOW_PAGE)
                holder.evaluate(_HOLD_THE_LOCK_JS)
                page = context.new_page()
                page.goto(standalone_app.app_window_url(f"{base}/"))
                page.inner_text(".kiss-server-loading-msg")
                canvases = []
                for scheme in ("light", "dark", "light"):
                    page.emulate_media(color_scheme=scheme)
                    page.evaluate(_NEXT_FRAME_JS)  # a page hears of the change with a frame
                    look = page.evaluate(_LOOK_JS, "#kiss-server-loading")
                    assert look["cover"] == look["canvas"], (stored, scheme)
                    canvases.append(look["canvas"])
                assert canvases == [light, on_a_dark_system, light], stored
            finally:
                context.close()


def test_the_start_pages_keep_their_ring_still_where_no_motion_is_asked_for(
    browser,  # noqa: F811
) -> None:
    """With ``prefers-reduced-motion: reduce`` the ring of neither start page turns."""
    with _webapp() as httpd:
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        nowhere = f"http://127.0.0.1:{find_free_port()}"
        context = browser.new_context(reduced_motion="reduce")
        try:
            window, _cover = _window_page_and_cover(browser, base, {}, 12, motion="reduce")
            assert window["spin"].startswith("none "), window["spin"]
            page = context.new_page()
            page.goto(standalone_app.start_page_url(f"{base}/", nowhere))
            look = page.evaluate(_LOOK_JS, "#kiss-server-loading")
            assert look["spin"].startswith("none "), look["spin"]
        finally:
            context.close()


# How far the ring has turned beyond where the clock has it, in degrees (-180 to 180): a
# turn takes a second and begins with one.  A ring that does not turn has no angle (NaN).
_RING_OFF_THE_CLOCK_JS = """
() => {
  const ring = document.querySelector('.kiss-server-loading-spinner');
  const second = (performance.timeOrigin + document.timeline.currentTime) % 1000 / 1000;
  const off = parseFloat(getComputedStyle(ring).rotate) / 360 - second;
  return 360 * (off - Math.round(off));
}
"""


def test_the_rings_of_the_start_pages_turn_with_the_clock(browser) -> None:  # noqa: F811
    """A turn of the ring begins with each second: start page, app-window page and chat page.

    A page that replaces the other then shows its ring at the angle the
    other's was at, instead of a ring that starts over; the chat page's
    ring is that of its loading cover.
    """
    with _webapp() as httpd:
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        nowhere = f"http://127.0.0.1:{find_free_port()}"
        context = browser.new_context(viewport=_WINDOW)
        try:
            holder = context.new_page()
            holder.goto(base + standalone_app.APP_WINDOW_PAGE)
            holder.evaluate(_HOLD_THE_LOCK_JS)
            for url in (
                standalone_app.start_page_url(f"{base}/", nowhere),
                standalone_app.app_window_url(f"{base}/"),
                f"{base}/",
            ):
                page = context.new_page()
                page.goto(url)
                assert abs(page.evaluate(_RING_OFF_THE_CLOCK_JS)) < 1, url
        finally:
            context.close()


def _start(page, url: str) -> None:
    """Take *page* to the start page *url* the way the window ``kiss-app`` opens comes to it.

    That window shows no page before it.  A page that has one behind it
    (``goto`` leaves the blank page of a new tab there) may not close
    itself.
    """
    page.evaluate("url => location.replace(url)", url)


# Keep this test the last of the file.  Its daemon is a real one and answers the popup's
# last questions after the test is over: one of them starts a probe of the connected apps
# in a subprocess, and a test that ran then would be reported as having left it behind.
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
