# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E tests: the remote webapp keeps working on a flaky connection.

The remote webapp must stay usable when the connection to the server is
slow, flaky or gone, and pick up where it was — without reloading the
page — once the server is reachable again.  Three pieces cooperate:

* ``/sw.js`` (``media/sw.js`` rendered by ``_build_service_worker``) is
  a service worker that precaches the app shell — the page plus every
  cache-busted ``/media`` asset it references — and serves it when the
  network fails or stalls;
* the WebSocket shim registers that worker and, when the socket drops
  after the page was authenticated, posts ``daemonStatus
  {connected:false, reconnecting:true}``;
* ``main.js`` then keeps ``#app`` on screen under a slim "Reconnecting
  ..." banner instead of the full-screen overlay, holds prompts back,
  and on the re-authenticated socket sends ``ready`` again so the
  server pushes what changed meanwhile into the page it kept.

The one reload left is for a page the worker served from its cache
while the server was down: its code may be older than the server's, so
it reloads once when the server is back.

The live test boots the production ``RemoteAccessServer`` + headless
Chromium and really stops and restarts the server (Playwright's
``set_offline`` does not reach service-worker fetches) to observe the
banner, the in-place resync on reconnection, and the page served from
the worker while the server is down.
"""

from __future__ import annotations

import asyncio
import http.client
import json
import os
import re
import select
import socket
import ssl
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import Page, sync_playwright
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from kiss.core.brand import PRODUCT_NAME
from kiss.tests.conftest import goto_retrying_network_change
from kiss.tests.server.conftest import environ, find_free_port

MEDIA_URL_RE = re.compile(r"/media/[A-Za-z0-9_.-]+\?v=[0-9a-f]+")


class _LiveServer:
    """The production ``RemoteAccessServer`` on a fixed port, in a thread.

    ``start()`` / ``stop()`` may be called repeatedly so a test can take
    the server away from a connected page and bring it back on the same
    port, as a server restart or a network outage would.
    """

    def __init__(self, tmp_path: Path, port: int) -> None:
        from kiss.tests.local_ws import _generate_self_signed_cert

        self.tmp_path = tmp_path
        self.port = port
        self.certfile = tmp_path / "cert.pem"
        self.keyfile = tmp_path / "key.pem"
        _generate_self_signed_cert(self.certfile, self.keyfile)
        self._thread: threading.Thread | None = None
        self._done = threading.Event()
        self._error: BaseException | None = None
        # The running server and its event loop, for tests that drive a
        # server-side action (the keep-alive watchdog) on demand.
        self.server: Any = None
        self.loop: asyncio.AbstractEventLoop | None = None
        # While set, the server answers the next page (``/``) request
        # only after PAGE_STALL_S — a link so slow the worker must give
        # up on it.  One-shot: the request clears it, so the reload the
        # cached page then performs is answered at once.
        self.stall_page = threading.Event()
        self.resume_page = threading.Event()  # also awaited by the stalled request; stop() sets it
        # The page as a newer server would send it: ``number_pages`` tags
        # each with ``<!-- page N -->``, N counting the pages rendered
        # (``pages_served``); ``page_asset_version`` makes it name a
        # main.js of that version instead of the one precached.
        self.number_pages = False
        self.pages_served = 0
        self.page_asset_version: str | None = None

    PAGE_STALL_S = 7.0

    def edit_page(self, html: str) -> str:
        """Return the page *html* as ``number_pages`` and ``page_asset_version`` make it."""
        self.pages_served += 1
        if self.number_pages:
            html = html.replace("<head>", f"<head><!-- page {self.pages_served} -->", 1)
        if self.page_asset_version is not None:
            html = re.sub(
                r"/media/main\.js\?v=[0-9a-f]+", f"/media/main.js?v={self.page_asset_version}",
                html,
            )
        return html

    def _run(self, ready: threading.Event) -> None:
        from urllib.parse import urlsplit

        from kiss.server.web_server import RemoteAccessServer, _http_response

        live = self

        class _StallablePageServer(RemoteAccessServer):
            async def _process_request(self, connection, request):  # type: ignore[override]
                is_page = urlsplit(request.path).path in ("", "/")
                if live.stall_page.is_set() and is_page:
                    live.stall_page.clear()
                    await asyncio.sleep(live.PAGE_STALL_S)
                    await asyncio.to_thread(live.resume_page.wait)
                response = await super()._process_request(connection, request)
                if is_page and response is not None and response.status_code == 200:
                    html = live.edit_page(response.body.decode("utf-8"))
                    response = _http_response(200, "text/html; charset=utf-8", html.encode("utf-8"))
                return response

        async def scenario() -> None:
            server = _StallablePageServer(
                host="127.0.0.1",
                port=self.port,
                work_dir=str(self.tmp_path),
                certfile=str(self.certfile),
                keyfile=str(self.keyfile),
                url_file=self.tmp_path / "remote-url.json",
                local_endpoint_file=self.tmp_path / "sorcar-local.json",
            )
            started = False
            try:
                await server.start_async()
                started = True
                self.server = server
                self.loop = asyncio.get_running_loop()
                ready.set()
                while not self._done.is_set():
                    await asyncio.sleep(0.02)
            except BaseException as exc:  # pragma: no cover - defensive
                self._error = exc
                ready.set()
            finally:
                if started:
                    await server.stop_async()

        asyncio.run(scenario())

    def start(self) -> None:
        """Boot the server and block until it accepts connections."""
        self._done.clear()
        self.resume_page.clear()
        ready = threading.Event()
        self._thread = threading.Thread(
            target=self._run, args=(ready,), daemon=True
        )
        self._thread.start()
        if not ready.wait(30):
            self.stop()  # a late start_async then sees _done and shuts down
            raise AssertionError("RemoteAccessServer failed to start")
        if self._error is not None:
            raise AssertionError(
                "RemoteAccessServer startup failed"
            ) from self._error

    def ping_clients(self) -> None:
        """Run one round of the server's keep-alive watchdog now."""
        assert self.loop is not None and self.server is not None
        asyncio.run_coroutine_threadsafe(
            self.server._watchdog_ping_clients(), self.loop
        ).result(timeout=30)

    def stop(self) -> None:
        """Shut the server down and block until its port is released."""
        self._done.set()
        self.resume_page.set()
        self.server = None
        self.loop = None
        if self._thread is not None:
            self._thread.join(timeout=30)
            assert not self._thread.is_alive(), "server failed to stop"
            self._thread = None
        if self._error is not None:
            raise AssertionError(
                "RemoteAccessServer thread failed"
            ) from self._error

    def get(self, path: str) -> tuple[int, dict[str, str], bytes]:
        """HTTPS GET *path*; returns (status, lower-cased headers, body)."""
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        conn = http.client.HTTPSConnection(
            "127.0.0.1", self.port, timeout=10, context=ctx
        )
        try:
            conn.request("GET", path)
            resp = conn.getresponse()
            headers = {k.lower(): v for k, v in resp.getheaders()}
            return resp.status, headers, resp.read()
        finally:
            conn.close()


@pytest.fixture
def live_server(tmp_path: Path) -> Iterator[_LiveServer]:
    """A running ``_LiveServer``; stopped at teardown if still up."""
    server = _LiveServer(tmp_path, find_free_port())
    server.start()
    yield server
    if server._thread is not None:
        server.stop()


class _SlowLink:
    """A TCP relay in front of the server: a link that dies in the middle of a response.

    After :meth:`arm`, the first answer to a request sent since that
    grows past ``HELD_AFTER`` is held there until ``resume`` is set, or
    closed there when ``cut`` is set; the arm is spent and its
    ``holding`` set at that point, its ``released`` once that stream
    has ended.  The request counts, not its connection: the browser may
    ask for the page over one it kept open.  Each arm has its own
    ``holding`` and ``released``, and only the answer to a request sent
    under it can spend it: an older request's answer never takes a
    later arm's hold or signals.
    ``HELD_AFTER`` lies past the TLS handshake and the first 16 KiB
    record of the page's response (some 40 KiB gzipped) and before its
    end: the browser has the status line, the headers and the start of
    the body, and no more.
    """

    HELD_AFTER = 24 * 1024

    def __init__(self, target_port: int) -> None:
        self.target_port = target_port
        self.cut = False
        self.resume = threading.Event()
        self.holding = threading.Event()  # the current arm's
        self.released = threading.Event()  # the current arm's
        self._arms = 0  # arms so far: each arm's number
        self._arm = 0  # the current arm's number; 0: none to spend
        self._lock = threading.Lock()  # the arm, and admission against close()
        self._socks: list[socket.socket] = []  # every accepted pair, for close()
        self._relays: list[threading.Thread] = []
        self._closed = threading.Event()
        self._listener = socket.create_server(("127.0.0.1", 0))
        self._listener.setblocking(False)  # accepted under the lock, after a select
        self.port: int = self._listener.getsockname()[1]
        self._thread = threading.Thread(target=self._accept, daemon=True)
        self._thread.start()

    def _accept(self) -> None:
        while not self._closed.is_set():
            try:
                readable, _, _ = select.select([self._listener], [], [], 0.1)
            except (OSError, ValueError):  # close() closed the listener
                return
            if not readable:
                continue
            # Accepted atomically with close().
            with self._lock:
                if self._closed.is_set():
                    return
                try:
                    browser, _ = self._listener.accept()
                except BlockingIOError:  # another wakeup took it
                    continue
            browser.settimeout(None)
            try:
                server = socket.create_connection(("127.0.0.1", self.target_port), timeout=10)
            except OSError:  # the server is down
                browser.close()
                continue
            server.settimeout(None)
            with self._lock:
                if self._closed.is_set():  # connected while close() ran: never relayed
                    browser.close()
                    server.close()
                    continue
                self._socks += (browser, server)
                # The arm that the browser's last request on this pair left under:
                # none (0) until it asks.
                asked = [(0, self.holding, self.released)]
                for source, sink, answers in ((browser, server, False), (server, browser, True)):
                    relay = threading.Thread(
                        target=self._relay, args=(source, sink, answers, asked), daemon=True,
                    )
                    self._relays.append(relay)
                    relay.start()

    def arm(self) -> None:
        """Hold (or cut) the long answer to the next request; fresh ``holding`` and ``released``."""
        with self._lock:
            self._arms += 1
            self._arm = self._arms
            self.holding = threading.Event()
            self.released = threading.Event()

    def _claim(self, number: int) -> bool:
        """Spend arm *number* if it is still the current one; True for the one stream that does."""
        with self._lock:
            if number == 0 or self._arm != number:
                return False
            self._arm = 0
            return True

    def _relay(
        self, source: socket.socket, sink: socket.socket, answers: bool,
        asked: list[tuple[int, threading.Event, threading.Event]],
    ) -> None:
        """Forward *source* to *sink* until either closes.

        *asked* is the pair's: the arm (its number, ``holding`` and
        ``released``) that the browser's last request left under.  The
        browser's direction sets it, as each request passes; the server's
        (*answers*) lets ``HELD_AFTER`` of the request's answer pass and
        spends the arm on the rest.
        """
        arm = asked[0]  # of the request being answered
        room = self.HELD_AFTER  # how much of its answer may still pass
        released: threading.Event | None = None
        try:
            while data := source.recv(65536):
                if not answers:
                    with self._lock:
                        asked[0] = (self._arm, self.holding, self.released)
                else:
                    if asked[0] is not arm:  # the browser asked again: another answer
                        arm, room = asked[0], self.HELD_AFTER
                    if len(data) > room and self._claim(arm[0]):
                        sink.sendall(data[:room])
                        data = data[room:]
                        released = arm[2]
                        arm[1].set()
                        if self.cut:
                            break
                        self.resume.wait()
                    room -= len(data)
                sink.sendall(data)
        except OSError:  # the other direction closed the pair
            pass
        finally:
            for sock in (source, sink):
                try:
                    sock.shutdown(socket.SHUT_RDWR)  # wakes the other direction's recv
                except OSError:
                    pass
                sock.close()
            if released is not None:
                released.set()

    def close(self) -> None:
        """Stop accepting connections, end every relayed connection and free the port.

        Admission ends first, under the lock: a connection the acceptor
        is still opening upstream is closed by it, never relayed, so the
        relays to end are fixed here, whatever the acceptor does next.
        """
        with self._lock:
            self._closed.set()
            self._listener.close()  # no accept() runs: it holds this lock
        self.resume.set()
        for sock in self._socks:
            try:
                sock.shutdown(socket.SHUT_RDWR)  # wakes both directions' recv
            except OSError:  # already closed by its relay
                pass
        deadline = time.monotonic() + 10
        for relay in self._relays:
            relay.join(timeout=max(0.0, deadline - time.monotonic()))
        # The acceptor may be in a connect of up to 10 s before it sees _closed.
        self._thread.join(timeout=15)
        assert not any(relay.is_alive() for relay in self._relays), "a relay still forwards"
        assert not self._thread.is_alive(), "the relay still accepts connections"


@pytest.fixture
def link(live_server: _LiveServer) -> Iterator[_SlowLink]:
    """A ``_SlowLink`` in front of the server; closed at teardown, whatever the browser did."""
    relay = _SlowLink(live_server.port)
    yield relay
    relay.close()


@pytest.mark.timeout(120)
def test_sw_script_precaches_exactly_the_page_assets(
    live_server: _LiveServer, tmp_path: Path,
) -> None:
    """``/sw.js`` is served as JavaScript with a manifest that lists the
    page (``/``) and exactly the cache-busted ``/media`` URLs the rendered
    page references — so the worker can serve every asset the app loads.
    Rendering it spawns no ``git rev-parse``: the version label the page
    shows is not part of the shell, and the browser re-fetches the worker
    on every navigation (A21-2)."""
    git_trace = tmp_path / "git-trace.log"
    os.environ["GIT_TRACE"] = str(git_trace)
    try:
        status, headers, body = live_server.get("/sw.js")
    finally:
        del os.environ["GIT_TRACE"]
    assert not git_trace.exists(), (
        "rendering /sw.js spawned git:\n" + git_trace.read_text(encoding="utf-8")
    )
    assert status == 200
    assert headers["content-type"].startswith("text/javascript")
    script = body.decode("utf-8")
    assert "__KISS_SW_SHELL__" not in script, "placeholder left unrendered"
    manifest = re.search(r"const SHELL = (\{.*?\});", script)
    assert manifest, script[:400]
    shell = json.loads(manifest.group(1))
    assert re.fullmatch(r"[0-9a-f]{16}", shell["version"])
    assert shell["urls"][0] == "/"

    page_status, _, page_body = live_server.get("/")
    assert page_status == 200
    page_urls = set(MEDIA_URL_RE.findall(page_body.decode("utf-8")))
    assert page_urls, "the page references no /media assets?"
    # ... plus the plain /media/<name> files the brand skin (brand.css)
    # pulls in through relative url() outside comments, which the browser
    # requests un-hashed.
    _, _, brand_css = live_server.get("/media/brand.css")
    css_no_comments = re.sub(r"/\*.*?\*/", "", brand_css.decode(), flags=re.DOTALL)
    css_assets = {
        f"/media/{name}"
        for name in re.findall(r"""url\(\s*["']?([A-Za-z0-9_.-]+)["']?\s*\)""", css_no_comments)
    }
    assert set(shell["urls"][1:]) == page_urls | css_assets
    assert any(u.startswith("/media/main.js?v=") for u in page_urls)

    # Every manifest URL is servable, so the install-time addAll succeeds.
    for url in shell["urls"]:
        asset_status, _, _ = live_server.get(url)
        assert asset_status == 200, url

    # Identical assets -> identical script: the browser keeps its worker.
    _, _, again = live_server.get("/sw.js")
    assert again == body


_UI_STATE_JS = r"""
(() => {
  const overlay = document.getElementById('kiss-server-loading');
  const app = document.getElementById('app');
  const msg = document.getElementById('kiss-server-loading-msg');
  const inp = document.getElementById('task-input');
  return {
    overlayShown: !!overlay && overlay.style.display !== 'none',
    banner: !!overlay && overlay.classList.contains('kiss-server-loading--banner'),
    overlayRect: overlay ? overlay.getBoundingClientRect().toJSON() : null,
    appShown: !!app && app.style.display !== 'none',
    msg: msg ? msg.textContent : null,
    firstMsg: window.__banner_first_msg || null,
    input: inp ? inp.value : null,
    controlled: !!(navigator.serviceWorker && navigator.serviceWorker.controller),
    marker: window.__offline_shell_marker || null,
    navType: (performance.getEntriesByType('navigation')[0] || {}).type || null,
    offlineMeta: !!document.querySelector('meta[name="kiss-offline-shell"]'),
    offlineReloaded: sessionStorage.getItem('sorcar-offline-reloaded'),
  };
})()
"""

_ACTIVE_TAB_ID_JS = "window._testApi.getActiveTabId()"

# Ids of every open tab in the chat page's `tabs` array (mirrored from the
# daemon registry).  Chats have no DOM entry of their own any more: only
# the chat on screen and its sub-agents are rendered, on the group strip.
_CHAT_TAB_IDS_JS = "window._testApi.openTabs().map(t => t.id)"

# Open a tab in the shared registry through the shim (as main.js would).
_OPEN_TAB_JS = (
    "window.acquireTransport().postMessage("
    "{type: 'openTab', tabId: '%s', title: '%s'})"
)

# A second, raw WebSocket to the server (no shim in between): records the
# type of every frame after completing the empty-password handshake.
_RAW_WS_JS = r"""
(() => {
  const ws = new WebSocket('wss://' + location.host + '/ws');
  const raw = {authed: false, frames: []};
  window.__rawWs = raw;
  ws.onopen = () => ws.send(JSON.stringify({type: 'auth', password: ''}));
  ws.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.type === 'auth_ok') raw.authed = true;
    raw.frames.push(msg.type);
  };
})()
"""

_CACHE_KEYS_JS = r"""
(async () => {
  const names = (await caches.keys()).filter(n => n.startsWith('kiss-shell-'));
  if (names.length !== 1) return {names};
  const cache = await caches.open(names[0]);
  const keys = (await cache.keys()).map(r => new URL(r.url).pathname + new URL(r.url).search);
  return {names, keys: keys.sort()};
})()
"""

# The worker registration's lifecycle, for the failure message when the
# worker never takes control of the page: which worker slots are filled
# and in what state at the timeout (``found``), and what a fresh
# ``register()`` yields (``retried``) or throws.
_SW_REGISTRATION_STATE_JS = r"""
(async () => {
  const slots = reg => (reg
    ? {installing: reg.installing && reg.installing.state,
       waiting: reg.waiting && reg.waiting.state,
       active: reg.active && reg.active.state}
    : null);
  const found = slots(await navigator.serviceWorker.getRegistration());
  try {
    const reg = await navigator.serviceWorker.register(
      '/sw.js', {updateViaCache: 'none'});
    return {found, retried: slots(reg)};
  } catch (e) {
    return {found, registerError: String(e)};
  }
})()
"""


# True on a page that is the server's own copy (not the worker's cached
# one), reached by a reload, with the app on screen.
_RELOADED_FROM_SERVER_JS = (
    "(performance.getEntriesByType('navigation')[0] || {}).type === 'reload'"
    " && !document.querySelector('meta[name=\"kiss-offline-shell\"]')"
    " && document.getElementById('app')"
    " && document.getElementById('app').style.display === ''"
)

_RECORD_BANNER_MSG_JS = r"""
new MutationObserver(() => {
  const msg = document.querySelector('.kiss-server-loading--banner #kiss-server-loading-msg');
  if (msg) window.__banner_first_msg ||= msg.textContent;
}).observe(document.getElementById('kiss-server-loading'), {attributeFilter: ['class']})
"""


def _wait_for(page: Page, predicate: str, timeout_ms: int = 30_000) -> None:
    """Block until the JS *predicate* expression is truthy on *page*."""
    page.wait_for_function(predicate, timeout=timeout_ms)


def _load_controlled_page(page: Page, url: str) -> None:
    """Load *url*: the app is on screen and the worker controls the page."""
    app_shown = "document.getElementById('app').style.display === ''"
    controlled = "navigator.serviceWorker && !!navigator.serviceWorker.controller"
    goto_retrying_network_change(page, url, wait_until="domcontentloaded")
    _wait_for(page, app_shown)
    try:
        _wait_for(page, controlled)
    except PlaywrightTimeoutError:
        # Registration is best effort in the page (the shim swallows
        # failures).  An install aborted by a host network change
        # (Docker veth churn -> ERR_NETWORK_CHANGED, which makes
        # Chromium drop every in-flight shell fetch) discards the
        # registration; the next page load registers again through the
        # page's own shim, so one more visit is the user's recovery too
        # (a navigation, not a reload: the callers assert on reloads
        # later).  A second miss names the worker's state and fails.
        goto_retrying_network_change(page, url, wait_until="domcontentloaded")
        _wait_for(page, app_shown)
        try:
            _wait_for(page, controlled)
        except PlaywrightTimeoutError as exc:
            state = page.evaluate(_SW_REGISTRATION_STATE_JS)
            raise AssertionError(f"worker never took control of the page: {state!r}") from exc


@pytest.mark.timeout(300)
def test_live_app_survives_outage_and_resyncs_on_reconnect(
    live_server: _LiveServer,
) -> None:
    """Live remote page across a server outage:

    1. the worker installs and precaches the whole shell;
    2. the socket drops -> ``#app`` stays visible under the reconnect
       banner, and a prompt sent meanwhile stays in the composer;
    3. the server returns -> the page is NOT reloaded (same document,
       same JS state, draft still in the composer), the banner goes,
       the command issued during the outage has reached the server,
       and the server's keep-alive round delivers a ``heartbeat``
       frame to an authenticated client;
    4. with the server down, a fresh navigation is answered by the
       worker (page and assets from cache, tagged as the offline shell)
       and the page shows the full "Reconnecting ..." overlay, having
       nothing to show yet;
    5. the server returns -> that page reloads itself and shows the
       server's own copy of the app.
    """
    url = f"https://127.0.0.1:{live_server.port}/"
    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--ignore-certificate-errors"])
        try:
            context = browser.new_context(
                ignore_https_errors=True,
                viewport={"width": 1200, "height": 800},
            )
            page = context.new_page()
            # 1. Connected: the app is on screen and the worker has
            #    precached the shell and taken control of this page.
            _load_controlled_page(page, url)
            _, _, sw_body = live_server.get("/sw.js")
            manifest = re.search(r"const SHELL = (\{.*?\});", sw_body.decode())
            assert manifest, sw_body[:400]
            shell = json.loads(manifest.group(1))
            cached = page.evaluate(_CACHE_KEYS_JS)
            assert cached.get("keys") == sorted(shell["urls"]), cached
            page.evaluate("window.__offline_shell_marker = 'before-outage'")
            # The document's own navigation type: 'navigate', or
            # 'reload' when the shim's one-time recovery from a page
            # script lost to a host network change already reloaded
            # the page at boot.  Whatever it is, an in-place reconnect
            # must leave it (and the marker above) unchanged.
            nav_type = page.evaluate(_UI_STATE_JS)["navType"]
            # A registered tab (the boot placeholder is not in the shared
            # registry and would not come back after a reload).
            page.evaluate(_OPEN_TAB_JS % ("draft-tab", "draft"))
            _wait_for(page, _ACTIVE_TAB_ID_JS + " === 'draft-tab'")
            page.fill("#task-input", "typed while offline")

            # 2. Outage: the socket closes, the app stays visible under
            #    the banner, and sending is held back.
            page.evaluate(_RECORD_BANNER_MSG_JS)  # the wording changes 8 s into an outage
            live_server.stop()
            _wait_for(
                page,
                "document.getElementById('kiss-server-loading')"
                ".classList.contains('kiss-server-loading--banner')",
            )
            page.click("#send-btn")
            page.wait_for_timeout(300)
            during = page.evaluate(_UI_STATE_JS)
            assert during["appShown"], during
            assert during["overlayShown"] and during["banner"], during
            assert during["firstMsg"] == f"Reconnecting to {PRODUCT_NAME} Server ...", during
            assert during["input"] == "typed while offline", during
            assert during["marker"] == "before-outage", during
            rect = during["overlayRect"]
            assert rect["height"] < 80 and rect["width"] < 600, (
                "banner must be a slim pill, not the full-screen overlay; "
                + repr(rect)
            )
            # A command the page issues during the outage (here: a tab
            # opened in the shared registry) is queued and flushed on the
            # new connection.
            page.evaluate(_OPEN_TAB_JS % ("opened-during-outage", "outage"))

            # 3. Reconnection: the same document carries on; the banner
            #    goes and the server's state comes in over the socket.
            live_server.start()
            _wait_for(
                page,
                "!document.getElementById('kiss-server-loading')"
                ".classList.contains('kiss-server-loading--banner') && "
                "document.getElementById('kiss-server-loading')"
                ".style.display === 'none'",
                timeout_ms=60_000,
            )
            after = page.evaluate(_UI_STATE_JS)
            assert after["navType"] == nav_type, (
                "a reconnect must not reload the page; " + repr(after)
            )
            assert after["marker"] == "before-outage", (
                "JS state must survive the reconnect; " + repr(after)
            )
            assert after["appShown"] and not after["overlayShown"], after
            assert not after["offlineMeta"], after
            # The tab opened during the outage reached the server (the
            # resync's registry snapshot lists it) and the draft never
            # left the composer.
            _wait_for(
                page,
                _CHAT_TAB_IDS_JS + ".includes('opened-during-outage')",
            )
            assert page.evaluate(_ACTIVE_TAB_ID_JS) == "draft-tab"
            assert page.input_value("#task-input") == "typed while offline", (
                "the composer draft must survive the reconnect; "
                + repr(page.evaluate(_UI_STATE_JS))
            )
            # A second outage on the very same document: still no reload.
            live_server.stop()
            _wait_for(
                page,
                "document.getElementById('kiss-server-loading')"
                ".classList.contains('kiss-server-loading--banner')",
            )
            live_server.start()
            _wait_for(
                page,
                "document.getElementById('kiss-server-loading')"
                ".style.display === 'none'",
                timeout_ms=60_000,
            )
            again = page.evaluate(_UI_STATE_JS)
            assert again["navType"] == nav_type, again
            assert again["marker"] == "before-outage", again

            # 3a. Keep-alive: a raw authenticated client gets the app-level
            #     heartbeat the shim uses to detect half-open sockets.
            page.evaluate(_RAW_WS_JS)
            _wait_for(page, "window.__rawWs && window.__rawWs.authed")
            live_server.ping_clients()
            _wait_for(
                page,
                "window.__rawWs.frames.includes('heartbeat')",
                timeout_ms=10_000,
            )

            # 3b. Runtime media: an asset outside the manifest is fetched
            #     once and cached (served offline in step 4); a 404 is not.
            icon_url = "/media/kiss-icon.svg?v=runtime"
            missing_url = "/media/no-such-asset.js?v=1"
            fetched = page.evaluate(
                "(urls) => Promise.all(urls.map(u => fetch(u)"
                ".then(r => r.status).catch(e => String(e))))",
                [icon_url, missing_url],
            )
            assert fetched == [200, 404], fetched

            # 3c. Slow link: the server stalls the page past the worker's
            #     timeout, so the navigation is answered from the cache
            #     well before the server would have replied.
            live_server.stall_page.set()
            # The server's answer waits for resume_page, set only below:
            # a committed navigation was answered from the cache.
            # ``commit``, not ``domcontentloaded``: the cached page may
            # reload itself (below) before DCL, and ``goto`` would follow
            # that reload.
            response = page.goto(url, wait_until="commit")
            assert response is not None and response.from_service_worker
            assert not live_server.stall_page.is_set(), "the page request was not stalled"
            # The cached page (tagged as the offline shell, see step 4
            # for the tag itself) connects — the socket is fine — and,
            # being the cached copy, reloads itself once into the
            # server's copy.  That happens within milliseconds, so it is
            # observed through the reloaded page.
            _wait_for(page, _RELOADED_FROM_SERVER_JS, timeout_ms=60_000)
            live_server.resume_page.set()  # not earlier: the reload must be answered first
            fresh = page.evaluate(_UI_STATE_JS)
            assert fresh["offlineReloaded"] is None, (
                "a server-served page clears the reload-once guard; "
                + repr(fresh)
            )

            # 3d. The server is upgraded in place: its page names a main.js
            #     this worker's shell lacks.  It is shown, but the cache
            #     keeps the page of the shell (P264-11).
            live_server.page_asset_version = "0" * 16
            page.reload(wait_until="domcontentloaded")
            _wait_for(page, "document.getElementById('app').style.display === ''")
            assert "/media/main.js?v=" + "0" * 16 in page.content()
            live_server.page_asset_version = None

            # 4. Server down again: a navigation is served by the worker.
            live_server.stop()
            response = page.goto(url, wait_until="domcontentloaded")
            assert response is not None and response.ok, response
            assert response.from_service_worker, (
                "with the server down the page must come from the worker"
            )
            reconnecting = json.dumps(f"Reconnecting to {PRODUCT_NAME} Server ...")
            _wait_for(
                page,
                f"(document.getElementById('kiss-server-loading-msg') || {{}}).textContent"
                f" === {reconnecting}",
            )
            offline = page.evaluate(_UI_STATE_JS)
            assert offline["overlayShown"] and not offline["banner"], offline
            assert not offline["appShown"], offline
            assert offline["msg"] == f"Reconnecting to {PRODUCT_NAME} Server ...", offline
            assert offline["offlineMeta"], offline
            # The one reload an offline copy gets is recorded when it
            # happens, not when the copy is parsed.
            assert offline["offlineReloaded"] is None, offline
            main_js = next(
                u for u in shell["urls"] if u.startswith("/media/main.js?v=")
            )
            assert main_js in page.content(), "the cached page is not the shell's"
            asset = page.evaluate(
                "(u) => fetch(u).then(r => ({ok: r.ok, status: r.status}))"
                ".catch(e => ({error: String(e)}))",
                main_js,
            )
            assert asset.get("ok"), asset
            runtime = page.evaluate(
                "(urls) => Promise.all(urls.map(u => fetch(u)"
                ".then(r => r.status).catch(e => 'error')))",
                [icon_url, missing_url],
            )
            assert runtime == [200, "error"], (
                "an asset fetched while online is served offline; a 404 "
                "was never cached: " + repr(runtime)
            )
            uncached = page.evaluate(
                "fetch('/api/jobs').then(r => ({ok: r.ok}))"
                ".catch(e => ({error: String(e)}))"
            )
            assert "error" in uncached, (
                "non-shell paths must not be answered from the cache; "
                + repr(uncached)
            )

            # 5. Server back: the offline-loaded page reloads itself into
            #    the server's copy of the app.
            live_server.start()
            _wait_for(page, _RELOADED_FROM_SERVER_JS, timeout_ms=60_000)
            final = page.evaluate(_UI_STATE_JS)
            assert final["appShown"] and not final["overlayShown"], final
            assert final["offlineReloaded"] is None, final
        finally:
            browser.close()


_FORGET_CACHED_PAGE_JS = (
    "caches.keys().then(names => Promise.all("
    "names.map(name => caches.open(name).then(cache => cache.delete('/')))))"
)


def _wait_page_cached(page: Page, marker: str, what: str) -> None:
    """Poll until the worker's cached app page contains *marker*; *what* names a timeout.

    Polled here: ``wait_for_function`` returns once a promise settles,
    whatever its value.
    """
    deadline = time.monotonic() + 30
    while marker not in _cached_page(page):
        assert time.monotonic() < deadline, what
        time.sleep(0.05)


def _page_is_cached(page: Page) -> bool:
    """Whether the worker's cache holds the app page."""
    cached: bool = page.evaluate("caches.match('/').then(r => !!r)")
    return cached


def _cached_page(page: Page) -> str:
    """The app page the worker's cache holds, '' when none."""
    html: str = page.evaluate("caches.match('/').then(r => r ? r.text() : '')")
    return html


def _hold_page(page: Page, link: _SlowLink, url: str) -> None:
    """Navigate to *url* with the answer held mid-body: the cached page
    is served and reloads itself into the server's copy."""
    link.arm()
    page.goto(url, wait_until="commit")
    _wait_for(page, _RELOADED_FROM_SERVER_JS)
    assert link.holding.is_set(), "the page's answer was not cut short"


@pytest.mark.timeout(240)
def test_page_whose_body_stalls_or_breaks_is_served_from_the_cache(
    link: _SlowLink, live_server: _LiveServer,
) -> None:
    """The link dies after the page's headers and the start of its body.

    The worker's deadline is for the whole page, not for its headers: a
    body that breaks, or stalls past the deadline, is answered with the
    cached page, which connects and reloads itself into the server's
    copy (the truncated page the worker used to hand over never loaded
    the scripts that reconnect).  The stalled answer, complete at last,
    refreshes the cache.  One that never completes is given up: with no
    cached page to serve, the navigation fails instead of waiting for as
    long as the link stalls.  It does not replace the page of the
    reload that came after it (P264-10).
    """
    # The page is opened at the server's own address and the browser
    # reaches that port through the link: a page at the link's port is
    # one of another site to a server without a password, which
    # refuses its WebSocket (``ServerApi._is_foreign_page``).
    url = f"https://127.0.0.1:{live_server.port}/"
    through_link = f"MAP 127.0.0.1:{live_server.port} 127.0.0.1:{link.port}"
    with sync_playwright() as p:
        browser = p.chromium.launch(
            args=["--ignore-certificate-errors", f"--host-resolver-rules={through_link}"],
        )
        try:
            page = browser.new_context(ignore_https_errors=True).new_page()
            _load_controlled_page(page, url)
            live_server.number_pages = True
            for cut in (True, False):
                link.cut = cut
                _hold_page(page, link, url)
            # The reload's page is cached; the held answer, older, leaves it.
            reloaded = f"<!-- page {live_server.pages_served} -->"
            _wait_page_cached(page, reloaded, "the reload's page was not cached")
            link.resume.set()
            assert link.released.wait(30), "the held answer did not complete"
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline:
                assert reloaded in _cached_page(page), "an older answer replaced the newer page"
                time.sleep(0.05)

            link.resume.clear()
            held = f"<!-- page {live_server.pages_served + 1} -->"  # rendered next
            _hold_page(page, link, url)
            # Still held: once the reload's write is done, only that answer
            # can put the page back in the cache.
            reloaded = f"<!-- page {live_server.pages_served} -->"
            _wait_page_cached(page, reloaded, "the reload's page was not cached")
            page.evaluate(_FORGET_CACHED_PAGE_JS)
            assert not _page_is_cached(page)
            link.resume.set()
            _wait_page_cached(page, held, "the late answer did not refresh the cache")

            page.evaluate(_FORGET_CACHED_PAGE_JS)
            link.resume.clear()
            link.arm()
            # Twice the worker's NAV_ABORT_MS: the error is its, not Playwright's.
            with pytest.raises(PlaywrightError, match="net::ERR_"):
                page.goto(url, wait_until="commit", timeout=60_000)
            assert link.holding.is_set(), "the page's answer was not cut short"
        finally:
            browser.close()


_NAVIGATION_TIMING_JS = "performance.getEntriesByType('navigation')[0].toJSON()"


def _reload_answered_whole(page: Page, served: bytes) -> None:
    """Reload *page* online: the worker answers with *served*, whole, and the app works.

    The document is the server's page byte for byte, a response of the
    worker's making (nothing transferred to the page for it, its whole
    decoded body at hand); the app connects, a tab the server knows
    comes back, and the worker's cache holds the page served.
    """
    reply = page.reload(wait_until="domcontentloaded")
    assert reply is not None and reply.from_service_worker
    assert reply.body() == served, "the document is not the server's page"
    timing: dict[str, Any] = page.evaluate(_NAVIGATION_TIMING_JS)
    assert timing["workerStart"] > 0, timing
    assert timing["transferSize"] == 0, timing
    assert timing["encodedBodySize"] == timing["decodedBodySize"] == len(served), timing
    assert 0 < timing["responseStart"] <= timing["responseEnd"], timing
    _wait_for(page, _RELOADED_FROM_SERVER_JS)
    _wait_for(page, _CHAT_TAB_IDS_JS + ".includes('kept-tab')")
    deadline = time.monotonic() + 30
    while page.evaluate("caches.match('/').then(r => r.text())") != served.decode():
        assert time.monotonic() < deadline, "the cache does not hold the page served"
        time.sleep(0.05)


@pytest.mark.timeout(240)
def test_online_reload_is_answered_whole_with_the_servers_page_never_a_stale_one(
    live_server: _LiveServer, tmp_path: Path,
) -> None:
    """An online reload of a controlled page: the server's page, whole, from the worker.

    Network first: the reload gets the page the server serves now, the
    same as the first load's while the server's page is unchanged and
    the new one once it changed (other tips), never the cached copy.
    """
    tips = tmp_path / "TIPS.md"
    tips.write_text("# Tip\na page built anew\n", encoding="utf-8")
    url = f"https://127.0.0.1:{live_server.port}/"
    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--ignore-certificate-errors"])
        try:
            page = browser.new_context(ignore_https_errors=True).new_page()
            _load_controlled_page(page, url)
            page.evaluate(_OPEN_TAB_JS % ("kept-tab", "kept"))
            _wait_for(page, _ACTIVE_TAB_ID_JS + " === 'kept-tab'")
            _, _, first = live_server.get("/")
            _reload_answered_whole(page, first)
            with environ(KISS_TIPS_PATH=str(tips)):
                _, _, changed = live_server.get("/")
                assert changed != first and b"a page built anew" in changed
                _reload_answered_whole(page, changed)
        finally:
            browser.close()
