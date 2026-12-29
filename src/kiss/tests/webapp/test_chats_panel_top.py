# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (module fixtures imported from
#   kiss.tests.webapp.remote_static_page are used by param name)
"""E2E tests: the top of the Chats panel.

The history panel begins with the New, Projects and Settings rows; the
search box follows.  The panel has no button that makes it fill the
window (``media/panelExpand.js`` gives it none) and no refresh button:
the app's is at the bottom of the right sidebar.

Below the 900px breakpoint the panel is a drawer.  Worked with a
mouse, the drawer has a close button (``#sidebar-close``) in its top
right corner, 12px from the top and from the right, in a row of its
own: "New" begins under it, ``elementFromPoint`` at its centre is that
button, and a real click there closes the drawer.  A phone (a touch
device) swipes between screens that fill the window already: its Chats
screen has no such button and "New" is the panel's first row.  So it
is in the docked panel of the desktop page, where the x is hidden.

The real page (``_build_html``, ``main.css`` + ``remote-codex.css``)
is rendered in headless Chromium at several widths.
"""

from __future__ import annotations

import pytest
from playwright.sync_api import Browser, Page

from kiss.tests.conftest import goto_retrying_network_change
from kiss.tests.webapp.remote_static_page import (  # noqa: F401  (fixtures used by param name)
    browser,
    remote_url,
)
from kiss.tests.webapp.test_phone_machine_dropdown import _IPHONE_UA

NARROW_WIDTHS = (320, 390, 600, 899)
# A phone and a tablet, both held upright.
PHONE_WIDTHS = (390, 768)

# The rows over the search box, by id, in the order they stand in.
_ROWS = ["new-chat-row", "projects-row", "settings-row"]

# main.js only reveals #app once the websocket handshake succeeds; a
# static server never completes it, so force the layout visible as
# the style sheets lay it out: a column, and on the desktop page the
# grid of panes the Chats panel is docked in.  The clicks the close
# button takes are counted.
_PREPARE_JS = """
() => {
  const style = document.createElement('style');
  style.textContent = `
    #app { display: flex !important; }
    body.remote-desktop #app { display: grid !important; }
    #kiss-server-loading { display: none !important; }
    #auth-modal { display: none !important; }
  `;
  document.head.appendChild(style);
  window.__closeClicks = 0;
  document.getElementById('sidebar-close').addEventListener(
    'click', () => { window.__closeClicks++; }, true);
  document.getElementById('sidebar').classList.add('open');
}
"""

# `above` names every button on show in the sidebar that ends over the
# search box, in document order: by its id, or else its class.
# `corner` is how far the close button stands from the top and from
# the right of the sidebar, inside the sidebar's border.
# `docked` tells whether the sidebar is a column at the window's left
# that ends at the window's foot.
# `expand` counts the buttons of panelExpand.js in the sidebar,
# `refresh` names the sidebar's buttons that are named for a refresh,
# `appRefreshIn` the side panel that holds the one that reloads the app.
_GEOMETRY_JS = """
() => {
  const rect = (el) => {
    const r = el.getBoundingClientRect();
    return { left: r.left, top: r.top, right: r.right, bottom: r.bottom,
             cx: r.left + r.width / 2, cy: r.top + r.height / 2 };
  };
  const shown = (el) => el.getClientRects().length > 0;
  const byId = (id) => document.getElementById(id);
  const sidebar = byId('sidebar');
  const frame = getComputedStyle(sidebar);
  const panel = byId('new-chat-row').parentElement;
  const close = byId('sidebar-close');
  const search = rect(byId('history-search'));
  const hit = document.elementFromPoint(rect(close).cx, rect(close).cy);
  return {
    close: rect(close),
    corner: [
      rect(close).top - rect(sidebar).top - parseFloat(frame.borderTopWidth),
      rect(sidebar).right - parseFloat(frame.borderRightWidth) - rect(close).right,
    ],
    newChat: rect(byId('new-chat-row')),
    projects: rect(byId('projects-row')),
    settings: rect(byId('settings-row')),
    search,
    panelTop: rect(panel).top + parseFloat(getComputedStyle(panel).paddingTop),
    docked: rect(sidebar).left === 0 && rect(sidebar).right < innerWidth / 2
      && rect(sidebar).bottom === innerHeight,
    expand: sidebar.querySelectorAll('.kiss-expand-btn').length,
    closeVisible: shown(close),
    hitIsClose: close.contains(hit),
    above: Array.from(document.querySelectorAll('#sidebar button'))
      .filter((el) => shown(el) && rect(el).bottom <= search.top)
      .map((el) => el.id || el.className),
    refresh: Array.from(document.querySelectorAll('#sidebar button'))
      .filter((el) => /refresh/i.test(el.getAttribute('aria-label') || ''))
      .map((el) => el.id || el.className),
    appRefreshIn: Array.from(document.querySelectorAll('button[aria-label="Refresh the app"]'))
      .map((el) => (el.closest('#sidebar, #meta-panel') || {}).id),
  };
}
"""


def _open_page(browser: Browser, url: str, width: int, phone: bool = False) -> Page:
    """Open the remote page at ``width`` with the history drawer open.
    ``phone`` makes Chromium a touch phone (``body.remote-mobile``)."""
    options: dict = {"viewport": {"width": width, "height": 800}}
    if phone:
        options.update(is_mobile=True, has_touch=True, user_agent=_IPHONE_UA)
    page = browser.new_page(**options)
    try:
        goto_retrying_network_change(page, url)
        # panelExpand.js has run: the panels it gives a button have theirs.
        page.wait_for_selector(".kiss-expand-btn", state="attached")
        page.evaluate(_PREPARE_JS)
        page.wait_for_selector("#new-chat-row", state="visible")
    except BaseException:
        # The caller's ``finally`` closes the page only once it is returned.
        page.close()
        raise
    return page


def _assert_rows_above_search(geo: dict) -> None:
    """The New, Projects and Settings rows stand in that order, and the
    search box is under them.  None of the panel's buttons makes it
    fill the window, and none refreshes: the app's refresh button is in
    the right sidebar."""
    assert geo["expand"] == 0, geo
    assert geo["refresh"] == [] and geo["appRefreshIn"] == ["meta-panel"], geo
    assert geo["newChat"]["bottom"] <= geo["projects"]["top"], geo
    assert geo["projects"]["bottom"] <= geo["settings"]["top"], geo
    assert geo["settings"]["bottom"] <= geo["search"]["top"], geo


@pytest.mark.parametrize("width", NARROW_WIDTHS)
def test_narrow_mouse_window_has_the_close_button_over_the_new_row(
    browser: Browser, remote_url: str, width: int
) -> None:
    """In a drawer worked with a mouse the x stands alone in the corner,
    over the New row, and takes the click that closes the drawer."""
    page = _open_page(browser, remote_url, width)
    try:
        page.wait_for_function("() => !document.body.classList.contains('remote-desktop')")
        geo = page.evaluate(_GEOMETRY_JS)
        assert geo["closeVisible"] and geo["hitIsClose"], geo
        assert geo["corner"] == pytest.approx([12, 12], abs=0.01), geo
        assert geo["close"]["bottom"] <= geo["newChat"]["top"], geo
        assert geo["above"] == ["sidebar-close", *_ROWS], geo
        _assert_rows_above_search(geo)

        page.mouse.click(geo["close"]["cx"], geo["close"]["cy"])
        page.wait_for_selector("#sidebar:not(.open)", state="attached")
        assert page.evaluate("() => window.__closeClicks") == 1
    finally:
        page.close()


@pytest.mark.parametrize("width", PHONE_WIDTHS)
def test_phone_chats_screen_begins_with_the_new_row(
    browser: Browser, remote_url: str, width: int
) -> None:
    """A phone's Chats screen shows no x: New stands at the panel's top."""
    page = _open_page(browser, remote_url, width, phone=True)
    try:
        page.wait_for_selector("body.remote-mobile:not(.remote-desktop)", state="attached")
        geo = page.evaluate(_GEOMETRY_JS)
        assert not geo["closeVisible"], geo
        assert geo["above"] == _ROWS, geo
        assert geo["newChat"]["top"] == pytest.approx(geo["panelTop"], abs=0.01), geo
        _assert_rows_above_search(geo)
    finally:
        page.close()


def test_desktop_panel_begins_with_the_new_row(browser: Browser, remote_url: str) -> None:
    """Docked desktop panel, a column at the window's left as high as
    the window leaves it: the x is gone, and New is the first row."""
    page = _open_page(browser, remote_url, 1280)
    try:
        page.wait_for_selector("body.remote-desktop", state="attached")
        geo = page.evaluate(_GEOMETRY_JS)
        assert geo["docked"], geo
        assert not geo["closeVisible"], geo
        assert geo["above"] == _ROWS, geo
        assert geo["newChat"]["top"] == pytest.approx(geo["panelTop"], abs=0.01), geo
        _assert_rows_above_search(geo)
    finally:
        page.close()
