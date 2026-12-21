# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E tests: the top of the Chats panel.

The history panel begins with the row of the button that makes the
panel fill the window (``.sidebar-expand-row``, which
``panelExpand.js`` puts the button into); the New, Projects and
Settings rows and the search box follow.  The panel has no refresh
button: the app's is at the bottom of the right sidebar.

Below the 900px breakpoint the panel is a drawer.  Worked with a
mouse, the drawer has a close button (``#sidebar-close``) in its top
right corner, and the row keeps the expand button left of it: the two
boxes are disjoint, ``elementFromPoint`` at the expand button's centre
is that button, and a real click there fills the window with the panel
and does not close the drawer.  A phone (a touch device) swipes
between screens that fill the window already: its Chats screen shows
neither button, the row takes no room and "New" is the panel's first
row.  On desktop, where the x is hidden, the row's reserved space goes
away.

The real page (``_build_html``, ``main.css`` + ``remote-codex.css``)
is rendered in headless Chromium at several widths.
"""

from __future__ import annotations

import functools
import http.server
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest
from playwright.sync_api import Browser, Page, sync_playwright

from kiss.server.web_server import _build_html
from kiss.tests.conftest import PageServer, goto_retrying_network_change, write_media
from kiss.tests.webapp.test_phone_machine_dropdown import _IPHONE_UA

NARROW_WIDTHS = (320, 390, 600, 899)
# A phone and a tablet, both held upright.
PHONE_WIDTHS = (390, 768)

_EXPAND_BTN = ".sidebar-expand-row > .kiss-expand-btn"
# The rows over the search box, by id, in the order they stand in.
_ROWS = ["new-chat-row", "projects-row", "settings-row"]

# main.js only reveals #app once the websocket handshake succeeds; a
# static server never completes it, so force the layout visible (see
# test_remote_desktop_layout.py).  The clicks the two buttons take are
# counted.
_PREPARE_JS = """
(expandBtn) => {
  const style = document.createElement('style');
  style.textContent = `
    #app { display: flex !important; }
    #kiss-server-loading { display: none !important; }
    #auth-modal { display: none !important; }
  `;
  document.head.appendChild(style);
  window.__clicks = { expand: 0, close: 0 };
  document.querySelector(expandBtn).addEventListener(
    'click', () => { window.__clicks.expand++; }, true);
  document.getElementById('sidebar-close').addEventListener(
    'click', () => { window.__clicks.close++; }, true);
  document.getElementById('sidebar').classList.add('open');
}
"""

# `above` names every button on show in the sidebar that ends over the
# search box, in document order: by its id, or else its class.
# `refresh` names the sidebar's buttons that are named for a refresh,
# `appRefreshIn` the side panel that holds the one that reloads the app.
_GEOMETRY_JS = """
(expandBtn) => {
  const rect = (el) => {
    const r = el.getBoundingClientRect();
    return { left: r.left, top: r.top, right: r.right, bottom: r.bottom,
             cx: r.left + r.width / 2, cy: r.top + r.height / 2 };
  };
  const shown = (el) => el.getClientRects().length > 0;
  const byId = (id) => document.getElementById(id);
  const expand = document.querySelector(expandBtn);
  const row = expand.parentElement;
  const panel = row.parentElement;
  const close = byId('sidebar-close');
  const search = rect(byId('history-search'));
  const hit = document.elementFromPoint(rect(expand).cx, rect(expand).cy);
  return {
    expand: rect(expand), close: rect(close), row: rect(row),
    newChat: rect(byId('new-chat-row')),
    projects: rect(byId('projects-row')),
    settings: rect(byId('settings-row')),
    search,
    panelTop: rect(panel).top + parseFloat(getComputedStyle(panel).paddingTop),
    expandVisible: shown(expand),
    closeVisible: shown(close),
    hitIsExpand: expand.contains(hit),
    above: Array.from(document.querySelectorAll('#sidebar button'))
      .filter((el) => shown(el) && rect(el).bottom <= search.top)
      .map((el) => el.id || el.className),
    refresh: Array.from(document.querySelectorAll('#sidebar button'))
      .filter((el) => /refresh/i.test(el.getAttribute('aria-label') || ''))
      .map((el) => el.id || el.className),
    appRefreshIn: Array.from(document.querySelectorAll('button[aria-label="Refresh the app"]'))
      .map((el) => (el.closest('#sidebar, #meta-panel') || {}).id),
    rowPaddingRight: getComputedStyle(row).paddingRight,
  };
}
"""


def _serve(directory: Path) -> Iterator[str]:
    """Serve ``directory`` over HTTP on an ephemeral port; yield its URL."""
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(directory))
    httpd = PageServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_address[1]}/index.html"
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


@pytest.fixture(scope="module")
def remote_url(tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    """Serve the real remote HTML page plus the real media assets."""
    root = tmp_path_factory.mktemp("remote-webapp")
    (root / "index.html").write_text(_build_html(), encoding="utf-8")
    write_media(root)
    yield from _serve(root)


@pytest.fixture(scope="module")
def browser() -> Iterator[Browser]:
    """Launch one headless Chromium for the whole module."""
    with sync_playwright() as pw:
        chromium = pw.chromium.launch()
        try:
            yield chromium
        finally:
            chromium.close()


def _open_page(browser: Browser, url: str, width: int, phone: bool = False) -> Page:
    """Open the remote page at ``width`` with the history drawer open.
    ``phone`` makes Chromium a touch phone (``body.remote-mobile``)."""
    options: dict = {"viewport": {"width": width, "height": 800}}
    if phone:
        options.update(is_mobile=True, has_touch=True, user_agent=_IPHONE_UA)
    page = browser.new_page(**options)
    goto_retrying_network_change(page, url)
    page.wait_for_selector(_EXPAND_BTN, state="attached")
    page.evaluate(_PREPARE_JS, _EXPAND_BTN)
    page.wait_for_selector("#new-chat-row", state="visible")
    return page


def _disjoint(a: dict[str, float], b: dict[str, float]) -> bool:
    """True when the two boxes share no point."""
    return (
        a["right"] <= b["left"]
        or b["right"] <= a["left"]
        or a["bottom"] <= b["top"]
        or b["bottom"] <= a["top"]
    )


def _assert_rows_under_the_expand_row_above_search(geo: dict) -> None:
    """The row of the expand button is over the New, Projects and Settings
    rows, which stand in that order, and the search box is under them.
    None of the panel's buttons refreshes: the app's refresh button is
    in the right sidebar."""
    assert geo["refresh"] == [] and geo["appRefreshIn"] == ["meta-panel"], geo
    assert geo["row"]["bottom"] <= geo["newChat"]["top"], geo
    assert geo["newChat"]["bottom"] <= geo["projects"]["top"], geo
    assert geo["projects"]["bottom"] <= geo["settings"]["top"], geo
    assert geo["settings"]["bottom"] <= geo["search"]["top"], geo


@pytest.mark.parametrize("width", NARROW_WIDTHS)
def test_narrow_mouse_window_keeps_the_expand_button_clear_of_the_close_button(
    browser: Browser, remote_url: str, width: int
) -> None:
    """In a drawer worked with a mouse the expand button sits left of the
    x and takes the click."""
    page = _open_page(browser, remote_url, width)
    try:
        page.wait_for_function("() => !document.body.classList.contains('remote-desktop')")
        geo = page.evaluate(_GEOMETRY_JS, _EXPAND_BTN)
        assert geo["closeVisible"] and geo["expandVisible"], geo
        assert _disjoint(geo["expand"], geo["close"]), geo
        assert geo["expand"]["right"] <= geo["close"]["left"], geo
        assert geo["hitIsExpand"], geo
        assert geo["above"] == ["sidebar-close", "kiss-expand-btn", *_ROWS], geo
        _assert_rows_under_the_expand_row_above_search(geo)

        page.mouse.click(geo["expand"]["cx"], geo["expand"]["cy"])
        page.wait_for_selector("#sidebar.kiss-expanded", state="attached")
        assert page.evaluate("() => window.__clicks") == {
            "expand": 1,
            "close": 0,
        }
    finally:
        page.close()


@pytest.mark.parametrize("width", PHONE_WIDTHS)
def test_phone_chats_screen_begins_with_the_new_row(
    browser: Browser, remote_url: str, width: int
) -> None:
    """A phone's Chats screen shows no x and no expand button: their row
    takes no room, and New stands at the panel's top."""
    page = _open_page(browser, remote_url, width, phone=True)
    try:
        page.wait_for_selector("body.remote-mobile:not(.remote-desktop)", state="attached")
        geo = page.evaluate(_GEOMETRY_JS, _EXPAND_BTN)
        assert not geo["closeVisible"] and not geo["expandVisible"], geo
        assert geo["above"] == _ROWS, geo
        assert geo["row"]["bottom"] == geo["row"]["top"], geo
        assert geo["newChat"]["top"] == pytest.approx(geo["panelTop"], abs=0.01), geo
        _assert_rows_under_the_expand_row_above_search(geo)
    finally:
        page.close()


def test_desktop_row_reserves_no_space_for_the_hidden_close(
    browser: Browser, remote_url: str
) -> None:
    """Docked desktop panel: the x is gone, so the row keeps no gap for it."""
    page = _open_page(browser, remote_url, 1280)
    try:
        page.wait_for_selector("body.remote-desktop", state="attached")
        geo = page.evaluate(_GEOMETRY_JS, _EXPAND_BTN)
        assert not geo["closeVisible"] and geo["expandVisible"], geo
        assert geo["rowPaddingRight"] == "0px", geo
        assert geo["expand"]["right"] == pytest.approx(geo["row"]["right"], abs=0.01), geo
        assert geo["hitIsExpand"], geo
        assert geo["above"] == ["kiss-expand-btn", *_ROWS], geo
        _assert_rows_under_the_expand_row_above_search(geo)
    finally:
        page.close()
