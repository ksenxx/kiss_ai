# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for resizing the docked side panel.

Desktop mode (viewport >= 900px) docks the side panel on the
RIGHT of the chat.  Like the history panel on the left it has a drag
handle — ``#meta-resizer``, a 5px column of the window between the
chat and the panel's LEFT edge — that resizes it: a drag may collapse
the panel to the 10px sliver or widen it until the chat column between
the two panels hits its 360px minimum, a double-click restores the
one-fifth default, and the chosen width persists across reloads via
localStorage.

These tests render the REAL page returned by
:func:`kiss.server.web_server._build_html` (same ``media/chat.html``
template, same ``main.css`` + ``remote-codex.css``, same
``remote-chat`` body class) in headless Chromium, drag with a real
mouse and measure the resulting geometry.

No mocks, patches or fakes: a real HTTP server serves the real assets
to a real browser.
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
from kiss.tests.conftest import (
    PageServer,
    goto_retrying_network_change,
    mark_version_seen,
    write_media,
)

# --sidebar-min-w / --chat-min-w from remote-codex.css: the sliver a
# drag may collapse either docked panel down to, and the chat width
# the panels may never eat into.  Each panel's handle is a column of
# its own, this wide (PANE_HANDLE_W in main.js).
SLIVER_W = 10
MIN_CHAT_W = 360
HANDLE_W = 5

# The docked panels' default share of the browser window (main.js: a
# panel the user gave no width takes a fifth of the window).
PANEL_FRACTION = 0.2

# main.js only reveals #app once the websocket handshake succeeds,
# which never happens against a static server; an !important rule
# beats the inline re-hiding (see test_remote_desktop_layout.py).
# The rule names the display the stylesheet gives #app: a column,
# and on the desktop page the grid whose columns are the panes.
_PREPARE_JS = """
() => {
  const style = document.createElement('style');
  style.textContent = `
    #app { display: flex !important; }
    @media (width >= 900px) {
      body.remote-chat.remote-desktop #app { display: grid !important; }
    }
    #kiss-server-loading { display: none !important; }
    #auth-modal { display: none !important; }
  `;
  document.head.appendChild(style);
}
"""

_GEOMETRY_JS = """
() => {
  const panel = document.getElementById('meta-panel');
  const sidebar = document.getElementById('sidebar');
  const chat = document.getElementById('output');
  const resizer = document.getElementById('meta-resizer');
  const pr = panel.getBoundingClientRect();
  const rr = resizer.getBoundingClientRect();
  return {
    panelLeft: pr.left,
    panelRight: pr.right,
    panelWidth: pr.width,
    resizerVisible: resizer.offsetParent !== null,
    resizerLeft: rr.left,
    resizerRight: rr.right,
    resizerCursor: getComputedStyle(resizer).cursor,
    chatWidth: chat.getBoundingClientRect().width,
    chatRight: chat.getBoundingClientRect().right,
    sidebarWidth: sidebar.getBoundingClientRect().width,
    stored: localStorage.getItem('kiss-meta-w'),
  };
}
"""


def _serve(directory: Path) -> Iterator[str]:
    """Serve ``directory`` over HTTP on an ephemeral port; yield its URL."""
    handler = functools.partial(
        http.server.SimpleHTTPRequestHandler,
        directory=str(directory),
    )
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


def _open_desktop_page(browser: Browser, url: str, width: int) -> Page:
    """Open the remote page at ``width`` in desktop mode, as a profile
    that already saw the running version (every section expanded)."""
    page = browser.new_page(viewport={"width": width, "height": 900})
    mark_version_seen(page)
    goto_retrying_network_change(page, url)
    page.wait_for_selector("body.remote-desktop", state="attached")
    page.evaluate(_PREPARE_JS)
    page.wait_for_selector("#meta-panel", state="visible")
    return page


def _drag_meta_resizer_to(page: Page, x: float) -> None:
    """Drag the side panel's resize handle, whose right edge is the
    panel's left edge, as far as puts that edge at viewport ``x`` (the
    pointer stays inside the window)."""
    box = page.locator("#meta-resizer").bounding_box()
    assert box is not None
    start = box["x"] + box["width"] / 2
    page.mouse.move(start, box["y"] + 200)
    page.mouse.down()
    page.mouse.move(max(0.0, start + x - (box["x"] + box["width"])), box["y"] + 200, steps=8)
    page.mouse.up()


def test_resizer_stands_at_the_panels_left_edge(
    browser: Browser,
    remote_url: str,
) -> None:
    """The handle is visible on desktop, a column of its own between
    the chat and the panel's left edge, and shows the col-resize
    cursor."""
    page = _open_desktop_page(browser, remote_url, 1440)
    try:
        geo = page.evaluate(_GEOMETRY_JS)
        assert geo["resizerVisible"] is True
        assert geo["resizerCursor"] == "col-resize", geo
        assert geo["resizerRight"] == pytest.approx(geo["panelLeft"], abs=0.5), (
            "the handle must end at the panel's LEFT edge (facing the "
            f"chat): {geo}"
        )
        assert geo["resizerRight"] - geo["resizerLeft"] == pytest.approx(HANDLE_W, abs=0.5), geo
        assert geo["chatRight"] == pytest.approx(geo["resizerLeft"], abs=0.5), (
            f"the chat must end where the handle starts: {geo}"
        )
    finally:
        page.close()


def test_drag_left_widens_the_panel_and_chat_follows(
    browser: Browser,
    remote_url: str,
) -> None:
    """Dragging the handle toward the chat widens the panel; the chat
    column's right edge tracks the handle before the panel's new left
    edge."""
    page = _open_desktop_page(browser, remote_url, 1440)
    try:
        _drag_meta_resizer_to(page, 1440 - 500)
        geo = page.evaluate(_GEOMETRY_JS)
        assert geo["panelWidth"] == pytest.approx(500, abs=2), geo
        assert geo["panelRight"] == pytest.approx(1440, abs=1), geo
        assert geo["chatRight"] == pytest.approx(geo["panelLeft"] - HANDLE_W, abs=1), (
            f"the chat must clear the widened panel and its handle: {geo}"
        )
        assert geo["stored"] == "500", (
            f"the drag must persist the width to localStorage: {geo}"
        )
    finally:
        page.close()


def test_drag_right_collapses_to_a_sliver_and_dblclick_restores(
    browser: Browser,
    remote_url: str,
) -> None:
    """A drag to the window's right edge collapses the panel to the
    10px sliver; a double-click restores the one-fifth default and
    clears the persisted width."""
    page = _open_desktop_page(browser, remote_url, 1440)
    try:
        _drag_meta_resizer_to(page, 1440)
        sliver = page.evaluate(_GEOMETRY_JS)
        assert sliver["panelWidth"] == pytest.approx(SLIVER_W, abs=2), (
            "dragging fully right must collapse the panel to the "
            f"{SLIVER_W}px sliver, got {sliver['panelWidth']}px"
        )
        page.locator("#meta-resizer").dblclick()
        restored = page.evaluate(_GEOMETRY_JS)
        assert restored["panelWidth"] == pytest.approx(
            1440 * PANEL_FRACTION, abs=1,
        ), (
            "double-click must restore the one-fifth default width, "
            f"got {restored['panelWidth']}px"
        )
        assert restored["stored"] is None, (
            f"double-click must clear the persisted width: {restored}"
        )
    finally:
        page.close()


def test_drag_left_stops_where_the_chat_keeps_its_minimum(
    browser: Browser,
    remote_url: str,
) -> None:
    """A drag across the whole window stops where the chat column —
    between the history panel and the side panel — keeps 360px."""
    page = _open_desktop_page(browser, remote_url, 1920)
    try:
        _drag_meta_resizer_to(page, 0)
        geo = page.evaluate(_GEOMETRY_JS)
        assert geo["panelWidth"] == pytest.approx(
            1920 - MIN_CHAT_W - geo["sidebarWidth"] - 2 * HANDLE_W, abs=2,
        ), (
            "dragging fully left must stop where the chat keeps its "
            f"minimum beside the history panel: {geo}"
        )
        assert geo["chatWidth"] >= MIN_CHAT_W - 1, geo
    finally:
        page.close()


def test_both_panels_widened_cannot_crush_the_chat(
    browser: Browser,
    remote_url: str,
) -> None:
    """Widening the history panel first must shrink how far the
    side panel may grow: after both drags the chat keeps 360px."""
    page = _open_desktop_page(browser, remote_url, 1920)
    try:
        # Widen the history panel as far as it goes ...
        box = page.locator("#sidebar-resizer").bounding_box()
        assert box is not None
        page.mouse.move(box["x"] + box["width"] / 2, box["y"] + 200)
        page.mouse.down()
        page.mouse.move(1900, box["y"] + 200, steps=8)
        page.mouse.up()
        # ... then try to widen the side panel across the window.
        _drag_meta_resizer_to(page, 0)
        geo = page.evaluate(_GEOMETRY_JS)
        assert geo["chatWidth"] >= MIN_CHAT_W - 1, (
            "after widening BOTH panels the chat column must keep "
            f"{MIN_CHAT_W}px: {geo}"
        )
        assert geo["sidebarWidth"] + geo["panelWidth"] <= (
            1920 - MIN_CHAT_W + 2
        ), geo
    finally:
        page.close()


def test_width_persists_across_reloads(
    browser: Browser,
    remote_url: str,
) -> None:
    """The dragged width is restored from localStorage on the next
    load of the page."""
    page = _open_desktop_page(browser, remote_url, 1440)
    try:
        _drag_meta_resizer_to(page, 1440 - 450)
        assert page.evaluate(_GEOMETRY_JS)["stored"] == "450"
        goto_retrying_network_change(page, page.url)
        page.wait_for_selector("body.remote-desktop", state="attached")
        page.evaluate(_PREPARE_JS)
        page.wait_for_selector("#meta-panel", state="visible")
        geo = page.evaluate(_GEOMETRY_JS)
        assert geo["panelWidth"] == pytest.approx(450, abs=2), (
            f"the persisted width must be restored on reload: {geo}"
        )
    finally:
        page.close()


def test_sliver_keeps_a_grabbable_handle(
    browser: Browser,
    remote_url: str,
) -> None:
    """Collapsed to 10px the panel keeps its handle before it, and a
    drag can re-widen the panel."""
    page = _open_desktop_page(browser, remote_url, 1440)
    try:
        _drag_meta_resizer_to(page, 1440)
        assert page.evaluate(_GEOMETRY_JS)["panelWidth"] == pytest.approx(
            SLIVER_W, abs=2,
        )
        _drag_meta_resizer_to(page, 1440 - 300)
        geo = page.evaluate(_GEOMETRY_JS)
        assert geo["panelWidth"] == pytest.approx(300, abs=2), (
            f"the sliver must still be resizable back out: {geo}"
        )
    finally:
        page.close()


def test_handle_stays_grabbable_when_the_panel_content_scrolls(
    browser: Browser,
    remote_url: str,
) -> None:
    """Long machine names on a short window overflow the panel; the
    body of the panel's first section, which holds the list of the
    machines, scrolls INSIDE the panel (like the history panel's
    #history-list) so the drag handle keeps running along the panel's
    whole edge, down to the strip along the window's bottom, and stays
    under the mouse at any scroll position."""
    page = _open_desktop_page(browser, remote_url, 1000)
    try:
        page.set_viewport_size({"width": 1000, "height": 300})
        page.wait_for_selector("body.remote-desktop", state="attached")
        # The list is all the section shows in a release, and what its
        # Machines tab shows where the installation has several users.
        machines_tab = page.locator("#meta-machines-tab")
        if machines_tab.count():
            machines_tab.click()
        # List machines with realistic long names and collapse the
        # panel so that the rows wrap far past the viewport height.
        page.evaluate(
            """
            () => {
              const long = 'ksen-vm-32.c.r2eg-441800.internal';
              window.dispatchEvent(new MessageEvent('message', {data: {
                type: 'machines', checkedAt: 1, machines: [
                  {name: 'this-' + long, address: 'this machine', local: true,
                   status: 'reachable'},
                  {name: 'build-' + long, address: 'ksen@build-' + long,
                   status: 'reachable'},
                ]}}));
            }
            """
        )
        assert page.locator("#meta-machines-pane .machines-name:visible").all_text_contents() == [
            "this-ksen-vm-32.c.r2eg-441800.internal",
            "build-ksen-vm-32.c.r2eg-441800.internal",
        ]
        _drag_meta_resizer_to(page, 1000 - 60)
        state = page.evaluate(
            """
            () => {
              const panel = document.getElementById('meta-panel');
              const body = document.getElementById('meta-machines-pane');
              body.scrollTop = body.scrollHeight;
              panel.scrollTop = panel.scrollHeight;
              const pr = panel.getBoundingClientRect();
              const rr = document
                .getElementById('meta-resizer')
                .getBoundingClientRect();
              const strip = document
                .getElementById('bottom-strip')
                .getBoundingClientRect();
              const probe = document.elementFromPoint(pr.left - 3, strip.top - 20);
              return {
                overflows: body.scrollHeight > body.clientHeight,
                bodyScrolled: body.scrollTop,
                panelScrolled: panel.scrollTop,
                panelBottom: pr.bottom,
                stripTop: strip.top,
                stripBottom: strip.bottom,
                resizerTop: rr.top,
                resizerBottom: rr.bottom,
                probeId: probe ? probe.id : null,
              };
            }
            """
        )
        assert state["overflows"] is True, (
            f"the long names must overflow the collapsed panel: {state}"
        )
        assert state["bodyScrolled"] > 0, (
            f"the section's body is what scrolls the list: {state}"
        )
        assert state["panelScrolled"] == 0, (
            "the PANEL itself must not scroll (the section's body scrolls "
            f"inside it), or the handle scrolls away with the content: {state}"
        )
        assert state["resizerTop"] == pytest.approx(0, abs=2), state
        # The panel ends where the strip along the window's bottom begins.
        assert state["stripBottom"] == 300 and state["panelBottom"] == state["stripTop"], state
        assert state["resizerBottom"] == pytest.approx(state["panelBottom"], abs=2), (
            f"the handle must keep running along the panel's whole edge: {state}"
        )
        assert state["probeId"] == "meta-resizer", (
            "with the list scrolled to the bottom the mouse must still "
            f"land on the drag handle at the panel's edge: {state}"
        )
        # And the handle really works there: drag the panel back out.
        _drag_meta_resizer_to(page, 1000 - 250)
        geo = page.evaluate(_GEOMETRY_JS)
        assert geo["panelWidth"] == pytest.approx(250, abs=2), geo
    finally:
        page.close()


def test_mobile_hides_the_resizer(
    browser: Browser,
    remote_url: str,
) -> None:
    """Below the 900px breakpoint the drag handle is gone: the panel
    becomes a fixed-width drawer parked off-screen right (see
    test_remote_meta_panel.py), which is never resizable."""
    page = _open_desktop_page(browser, remote_url, 1280)
    try:
        page.set_viewport_size({"width": 420, "height": 900})
        page.wait_for_function(
            "() => !document.body.classList.contains('remote-desktop')"
        )
        assert page.locator("#meta-resizer").is_hidden()
        # The drawer's 0.2s slide-out must end off-screen right.
        page.wait_for_function(
            "() => document.getElementById('meta-panel')"
            ".getBoundingClientRect().left >= window.innerWidth - 1"
        )
    finally:
        page.close()
