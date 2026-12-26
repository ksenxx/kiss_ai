# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (the `harness` module fixture is imported from
#   kiss.tests.server.test_content_tab_file_links and is intentionally
#   shadowed by test parameters of the same name)
"""End-to-end regression tests: the loading overlay lifts, and returns on a drop.

The remote webapp's socket shim (``media/transport.js``) is loaded
before ``media/main.js``, whose window ``message`` listener performs
the ``daemonStatus`` handling that hides the "KISS Sorcar Server is
starting ..." overlay.  When the ``auth_ok`` frame arrived while the
HTML parser was still fetching ``main.js``, the shim's one-shot
``daemonStatus connected:true`` was dispatched with no listener and
lost: the overlay covered ``#app`` forever.  The fix queues app-bound
dispatches while ``document.readyState`` is ``'loading'`` and flushes
them on ``DOMContentLoaded``.

The daemon's frames that wait in that queue are handed out once the
app is drawn, not in the ``DOMContentLoaded`` step: on the daemon's own
machine they are there before the parse ends, and drawing a long Chats
list in that step kept the composer off the screen for as long.  After
one that took the app long the page gets a turn of its event loop, in
which it draws, before the next: handed out in one step, the Chats
list was drawn only after every frame behind it had been handled.

The race test holds the ``main.js`` request until the page has
observably authenticated: the shim asks ``GET /api/daemon`` right after
it dispatched the connected status (``_checkDaemonInstance`` after
``_dispatchConnected`` in the ``auth_ok`` branch), so that request is
the post-auth marker.  The drop test closes the real WebSocket of a
loaded page and keeps the reconnects from reaching the daemon.

These tests drive a REAL browser (Playwright Chromium) against a REAL
:class:`RemoteAccessServer` over real ``wss://`` — no mocks.
"""

from __future__ import annotations

import time

import pytest
from playwright.sync_api import Page, Request, Route, WebSocketRoute, sync_playwright

from kiss.tests.conftest import goto_retrying_network_change
from kiss.tests.server.test_content_tab_file_links import (
    harness,  # noqa: F401  (module fixture used by param name)
)

# 30 s matches every other Playwright wait in the suite: 15 s proved too
# tight when the full suite runs ~30 pytest processes in parallel.
_TIMEOUT_MS = 30000


@pytest.fixture(scope="module")
def browser():
    """One shared headless Chromium for every test in this module."""
    with sync_playwright() as p:
        b = p.chromium.launch(headless=True, args=["--ignore-certificate-errors"])
        yield b
        b.close()


def _wait_until(page: Page, done, what: str) -> None:
    """Pump Playwright events until ``done()`` holds, failing after the shared deadline."""
    deadline = time.monotonic() + _TIMEOUT_MS / 1000
    while not done():
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        page.wait_for_timeout(50)


def test_overlay_lifts_when_auth_beats_main_js_load(browser, harness) -> None:
    """``auth_ok`` before ``main.js`` arrives must still reveal the app.

    ``main.js`` is held until the shim's post-auth ``/api/daemon``
    request is seen (either may come first), so the connected status is
    always produced before the app's ``message`` listener exists — the
    window in which the pre-fix shim lost it forever.
    """
    context = browser.new_context(ignore_https_errors=True)
    page = context.new_page()
    held: list[Route] = []
    daemon_probes: list[str] = []

    def hold(route: Route) -> None:
        held.append(route)

    def note_daemon_probe(request: Request) -> None:
        if "/api/daemon" in request.url:
            daemon_probes.append(request.url)

    page.route("**/main.js*", hold)
    page.on("request", note_daemon_probe)
    try:
        goto_retrying_network_change(page, harness.base_url + "/", wait_until="commit")
        _wait_until(page, lambda: held and daemon_probes, "main.js held and /api/daemon asked")
        # Authenticated, main.js not run: the overlay is the only thing on screen.
        assert page.locator("#kiss-server-loading").is_visible()
        assert page.locator("#app").is_hidden()
        assert len(held) == 1
        held.pop().continue_()
        page.wait_for_selector("#task-input", state="visible", timeout=_TIMEOUT_MS)
        # The cover leaves by a fade over the app it has just shown
        # (main.js setServerLoading): hidden for scripts in that very
        # step, and off the screen when the fade has ended.
        cover = page.locator("#kiss-server-loading")
        assert cover.evaluate("cover => cover.style.display") == "none"
        cover.wait_for(state="hidden", timeout=_TIMEOUT_MS)
    finally:
        for route in held:
            route.abort()
        context.close()


_ORDER_PROBE = """
window.__order = [];
window.WebSocket = class extends WebSocket {
  constructor(...args) {
    super(...args);
    const arrived = new Set();
    this.addEventListener('message', event => {
      arrived.add(JSON.parse(event.data).type);
      window.__answered = arrived.has('projects') && arrived.has('history');
    });
  }
};
let shownAt = 0;
let waited = 0;
window.addEventListener('message', event => {
  const data = event.data;
  if (!data || typeof data.type !== 'string') return;
  window.__order.push(data.type);
  if (data.type !== 'daemonStatus') {
    const until = Date.now() + 10;
    while (Date.now() < until);
    if (++waited === 1 && performance.now() - shownAt > 500) window.__order.push('late');
    setTimeout(() => window.__order.push('turn'), 0);
  }
  if (data.type !== 'daemonStatus' || !data.connected) return;
  shownAt = performance.now();
  requestAnimationFrame(() => {
    const shown = id => document.getElementById(id).style.display !== 'none';
    const usable = shown('app') && !shown('kiss-server-loading')
      && !document.getElementById('task-input').disabled;
    const late = performance.now() - shownAt > 900;
    window.__order.push(late ? 'late' : usable ? 'drawn' : 'covered');
  });
});
"""
"""Notes every event the transport hands the app and, in the first frame drawn after the
``daemonStatus`` of a connection, whether the composer is usable (``late``: the frame took the
browser about a second, after which the transport waits no longer).  Handling a frame of the
daemon takes this app 10 ms, and it notes the next turn of the page's event loop (``turn``);
``late`` also when the first of them was not handled within half a second, with the transport's
second-long timer about to hand out the next one at once.  Sets ``window.__answered`` once the
daemon's projects and Chats list have reached the page's socket."""


def test_composer_is_drawn_before_the_frames_that_waited_are_handled(browser, harness) -> None:
    """The composer is on screen before the daemon's frames that waited for the parse are handled.

    ``voice.js`` (the page's last script, after ``main.js``) is held
    back until the daemon has answered the requests ``main.js`` made
    when it ran, so the answers (the Chats list among them) wait in the
    transport's queue behind the ``daemonStatus`` of the connection.
    Each takes the app long here, so the page gets a turn between the
    first and the second of them.
    """
    context = browser.new_context(ignore_https_errors=True)
    page = context.new_page()
    page.add_init_script(_ORDER_PROBE)
    held = []

    def _hold(route) -> None:
        held.append(route)

    page.route("**/voice.js*", _hold)
    try:
        goto_retrying_network_change(page, harness.base_url + "/", wait_until="commit")
        page.wait_for_function("window.__answered", timeout=_TIMEOUT_MS)
        held[0].continue_()
        page.wait_for_function(
            "window.__order.includes('history') && window.__order.length > 4",
            timeout=_TIMEOUT_MS,
        )
        order = page.evaluate("window.__order")
        if "late" in order:
            pytest.skip("the starved browser took about a second to draw the app or handle a frame")
        assert order[:2] == ["daemonStatus", "drawn"], (
            f"frames were handled before the composer was drawn: {order}"
        )
        assert order[3] == "turn" and "turn" not in (order[2], order[4]), (
            f"the page got no turn after a frame that took long: {order}"
        )
    finally:
        context.close()


def test_overlay_lifts_on_load_and_returns_as_a_banner_on_a_drop(browser, harness) -> None:
    """A normal load reveals the composer; a lost connection brings the overlay back.

    The page's first socket is relayed to the real daemon; once the app
    is up it is closed from the page's side and every reconnect is held
    open with nothing behind it (no ``auth_ok`` ever comes), so the page
    stays disconnected.  An authenticated page keeps ``#app`` on screen
    under the overlay's slim ``reconnecting`` banner.
    """
    context = browser.new_context(ignore_https_errors=True)
    page = context.new_page()
    sockets: list[WebSocketRoute] = []

    def relay_first_socket(ws: WebSocketRoute) -> None:
        if not sockets:
            ws.connect_to_server()
        sockets.append(ws)

    page.route_web_socket("**/ws*", relay_first_socket)
    try:
        goto_retrying_network_change(page, harness.base_url + "/")
        page.wait_for_selector("#task-input", state="visible", timeout=_TIMEOUT_MS)
        # The cover fades out over the app it has just shown and is
        # hidden when the fade has ended (main.js setServerLoading).
        page.wait_for_selector("#kiss-server-loading", state="hidden", timeout=_TIMEOUT_MS)
        sockets[0].close()
        page.wait_for_selector(
            "#kiss-server-loading.kiss-server-loading--banner",
            state="visible",
            timeout=_TIMEOUT_MS,
        )
        assert page.locator("#app").is_visible()
        _wait_until(page, lambda: len(sockets) > 1, "a reconnect attempt")
        assert page.locator("#kiss-server-loading").is_visible()
    finally:
        context.close()
