# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (module fixtures imported from
#   kiss.tests.webapp.remote_static_page are used by param name)
"""End-to-end layout tests for the remote webapp in desktop mode.

These tests render the REAL page returned by
:func:`kiss.server.web_server._build_html` (same ``media/chat.html``
template, same ``main.css`` + ``remote-codex.css``, same
``remote-chat`` body class) in headless Chromium and measure the
resulting geometry.  A JSDOM test cannot cover any of this because
JSDOM has no layout engine.

Covered behavior:

* The task-history panel's default width is one fifth of the browser
  window, and a resizer double-click restores that fraction.
* The docked history panel is permanent on desktop: the burger button
  (``#menu-btn``) and the drawer close button (``#sidebar-close``) are
  hidden, and both come back below the 900px (mobile) breakpoint.
* The panel resizer may collapse the panel to a 10px sliver and is
  limited on the right only by the chat's minimum width.
* The settings panel is a row of the chat pane, between the two docked
  panels, and its form stays a narrow column instead of stretching
  across a wide desktop window.

No mocks, patches or fakes: a real HTTP server serves the real assets
to a real browser.
"""

from __future__ import annotations

import pytest
from playwright.sync_api import Browser, Page

from kiss.tests.webapp.remote_static_page import (  # noqa: F401
    browser,
    open_desktop_page,
    remote_url,
)

# Widths at or above the 900px desktop breakpoint that the remote
# webapp uses to dock the history panel.
DESKTOP_WIDTHS = (900, 1000, 1280, 1440, 1920)

# --sidebar-min-w / --chat-min-w from remote-codex.css: the sliver a
# drag may collapse the history panel down to, and the chat width the
# panel may never eat into.  The handle of each docked panel is a
# column of its own between the panel and the chat, this wide
# (PANE_HANDLE_W in main.js).
SLIVER_W = 10
MIN_CHAT_W = 360
HANDLE_W = 5

# The docked panel's default share of the browser window (main.js: a
# panel the user gave no width takes a fifth of the window).
PANEL_FRACTION = 0.2

_LAYOUT_JS = """
() => {
  const sidebar = document.getElementById('sidebar');
  const chat = document.getElementById('output');
  const sb = sidebar.getBoundingClientRect();
  const cr = chat.getBoundingClientRect();
  return {
    open: sidebar.classList.contains('open'),
    sidebarRight: sb.right,
    sidebarWidth: sb.width,
    chatLeft: cr.left,
    chatWidth: cr.width,
  };
}
"""


def _drag_resizer_to(page: Page, x: float) -> None:
    """Drag the history panel's resize handle, whose left edge is the
    panel's right edge, as far as puts that edge at viewport ``x``."""
    box = page.locator("#sidebar-resizer").bounding_box()
    assert box is not None
    start = box["x"] + box["width"] / 2
    page.mouse.move(start, box["y"] + 200)
    page.mouse.down()
    page.mouse.move(start + x - box["x"], box["y"] + 200, steps=8)
    page.mouse.up()


def _open_desktop_page(browser: Browser, url: str, width: int) -> Page:
    """Open the remote page at ``width`` and wait until the history panel is laid out."""
    return open_desktop_page(browser, url, width, "#history-filter-btn")


@pytest.mark.parametrize("width", DESKTOP_WIDTHS)
def test_history_panel_takes_one_fifth_of_the_window(
    browser: Browser,
    remote_url: str,
    width: int,
) -> None:
    """The docked panel's default width is exactly window width / 5."""
    page = _open_desktop_page(browser, remote_url, width)
    try:
        layout = page.evaluate(_LAYOUT_JS)
        assert layout["open"] is True
        assert layout["sidebarWidth"] == pytest.approx(
            width * PANEL_FRACTION, abs=1,
        ), (
            f"the history panel must take one fifth of the {width}px "
            f"window, got {layout['sidebarWidth']}px"
        )
        assert layout["chatLeft"] == pytest.approx(
            layout["sidebarWidth"] + HANDLE_W, abs=1,
        ), layout
    finally:
        page.close()


def test_resizer_collapses_to_a_sliver_and_dblclick_restores(
    browser: Browser,
    remote_url: str,
) -> None:
    """A drag may collapse the panel to the 10px sliver; a double-click
    on the resizer restores the one-fifth default."""
    page = _open_desktop_page(browser, remote_url, 1440)
    try:
        _drag_resizer_to(page, 700)
        widened = page.evaluate(_LAYOUT_JS)
        assert widened["sidebarWidth"] == pytest.approx(700, abs=2), widened
        _drag_resizer_to(page, 0)
        narrowed = page.evaluate(_LAYOUT_JS)
        assert narrowed["sidebarWidth"] == pytest.approx(SLIVER_W, abs=2), (
            "dragging fully left must collapse the panel to the "
            f"{SLIVER_W}px sliver, got {narrowed['sidebarWidth']}px"
        )
        page.locator("#sidebar-resizer").dblclick()
        restored = page.evaluate(_LAYOUT_JS)
        assert restored["sidebarWidth"] == pytest.approx(
            1440 * PANEL_FRACTION, abs=1,
        ), (
            "double-click must restore the one-fifth default width, "
            f"got {restored['sidebarWidth']}px"
        )
    finally:
        page.close()


def test_widened_panel_never_crushes_the_chat(
    browser: Browser,
    remote_url: str,
) -> None:
    """A panel widened on a big window keeps the chat usable when the
    window shrinks to the desktop breakpoint."""
    page = _open_desktop_page(browser, remote_url, 1920)
    try:
        _drag_resizer_to(page, 1900)
        wide = page.evaluate(_LAYOUT_JS)
        # The ACTUAL chat column (between the two docked panels) keeps
        # its minimum: the drag cap must reserve the right-hand
        # task-info panel's fifth of the window too.
        assert wide["chatWidth"] >= MIN_CHAT_W - 1, wide

        page.set_viewport_size({"width": 900, "height": 900})
        page.wait_for_timeout(400)
        narrow = page.evaluate(_LAYOUT_JS)
        assert narrow["chatWidth"] >= MIN_CHAT_W - 1, (
            "after shrinking the window the chat must keep at least "
            f"{MIN_CHAT_W}px, but it is {narrow['chatWidth']}px wide "
            f"(panel {narrow['sidebarWidth']}px of 900px)"
        )
    finally:
        page.close()


@pytest.mark.parametrize("width", (1000, 1440))
def test_burger_hidden_and_panel_permanently_docked(
    browser: Browser,
    remote_url: str,
    width: int,
) -> None:
    """Desktop has no burger and no close button: the panel is fixed."""
    page = _open_desktop_page(browser, remote_url, width)
    try:
        docked = page.evaluate(_LAYOUT_JS)
        assert docked["open"] is True
        assert docked["sidebarRight"] > 0, docked
        assert docked["chatLeft"] == pytest.approx(docked["sidebarWidth"] + HANDLE_W), docked

        assert page.locator("#menu-btn").is_hidden(), (
            "the burger only toggled the docked panel; on desktop the "
            "panel is permanent so the button must be gone"
        )
        assert page.locator("#sidebar-close").is_hidden(), (
            "without the burger there would be no way to reopen a panel "
            "dismissed by the drawer close button, so it must be gone too"
        )
        assert page.locator("#sidebar-overlay").count() == 0, (
            "a docked panel lies over nothing, so nothing is dimmed behind it"
        )
        assert page.locator("#card-cover").is_hidden(), (
            "the cover of a phone's cards never shows beside the docked panes"
        )
        # The docked panes have their handles (one for each side panel)
        # and their grips (the two panels' and the chat's).
        assert page.locator(".pane-handle:visible").count() == 2
        assert page.locator(".pane-grip:visible").count() == 3

        # Below the 900px breakpoint the panel is a drawer again, so
        # both controls come back, and the handles and grips go.
        page.set_viewport_size({"width": 420, "height": 900})
        page.wait_for_selector("#menu-btn", state="visible")
        page.wait_for_function(
            "() => !document.body.classList.contains('remote-desktop')"
        )
        assert page.locator(".pane-handle:visible, .pane-grip:visible").count() == 0
        # Widened past the breakpoint again, the panel docks again.
        page.set_viewport_size({"width": width, "height": 900})
        page.wait_for_function("() => document.body.classList.contains('remote-desktop')")
        page.wait_for_selector("#menu-btn", state="hidden")
    finally:
        page.close()


def test_panel_can_grow_beyond_the_old_default_cap(
    browser: Browser,
    remote_url: str,
) -> None:
    """A drag may widen the panel past 820px; only MIN_CHAT_W limits it."""
    page = _open_desktop_page(browser, remote_url, 1920)
    try:
        _drag_resizer_to(page, 1000)
        grown = page.evaluate(_LAYOUT_JS)
        assert grown["sidebarWidth"] == pytest.approx(1000, abs=2), (
            "the resizer used to clamp at --sidebar-max-w (820px); a "
            f"drag to 1000px left the panel at {grown['sidebarWidth']}px"
        )
        _drag_resizer_to(page, 1910)
        maxed = page.evaluate(_LAYOUT_JS)
        # Fully right stops where the chat keeps MIN_CHAT_W between the
        # history panel and the right task-info panel (a fifth of the
        # window), each behind its handle: 1920 * 0.8 - 360 - 2 * 5.
        assert maxed["sidebarWidth"] == pytest.approx(
            1920 * (1 - PANEL_FRACTION) - MIN_CHAT_W - 2 * HANDLE_W, abs=2
        ), (
            "dragging fully right must stop where the chat keeps its "
            f"minimum width, got {maxed['sidebarWidth']}px"
        )
        assert maxed["chatWidth"] >= MIN_CHAT_W - 1, maxed
    finally:
        page.close()


# The open settings panel, the chat pane it is a row of (measured by
# the transcript, the column between the two docked panels) and the
# row of its action buttons, which is as wide as the column the form
# is laid out in.
_SETTINGS_WIDTHS_JS = """
() => {
  const width = el => el.getBoundingClientRect().width;
  return {
    panel: width(document.getElementById('settings-panel')),
    chat: width(document.getElementById('output')),
    form: width(document.getElementById('cfg-update-btn').closest('.config-update-row')),
  };
}
"""


@pytest.mark.parametrize("width", DESKTOP_WIDTHS)
def test_settings_form_is_narrow_on_desktop(
    browser: Browser,
    remote_url: str,
    width: int,
) -> None:
    """The settings panel spans the chat pane; its form stays narrow on a wide window."""
    page = _open_desktop_page(browser, remote_url, width)
    try:
        page.click("#settings-row")
        page.wait_for_selector("#settings-panel.open", state="visible")
        widths = page.evaluate(_SETTINGS_WIDTHS_JS)
        assert widths["panel"] == pytest.approx(widths["chat"], abs=1), (
            f"the settings panel must be a row of the chat pane at viewport {width}px: {widths}"
        )
        # --settings-panel-w is 620px: wide enough for the "Tips",
        # "Update", "Reset Server" and "Update Models" buttons to sit
        # on one line (see remote-codex.css), yet still a narrow column
        # rather than a form stretched across the chat pane.
        assert widths["form"] <= 620, (
            f"the settings form is {widths['form']}px wide at viewport {width}px; "
            "it must stay a narrow column"
        )
        assert widths["form"] >= 300, widths
    finally:
        page.close()


def test_a_failed_page_setup_closes_the_page(
    browser: Browser,
    remote_url: str,
) -> None:
    """When the setup of a page fails (here an invalid ready selector),
    the opener closes the page it made instead of leaking its context
    into the browser shared by the rest of the module."""
    contexts_before = len(browser.contexts)
    with pytest.raises(Exception, match="selector"):
        open_desktop_page(browser, remote_url, 1440, "[[not a selector")
    assert len(browser.contexts) == contexts_before
