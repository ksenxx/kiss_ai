# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (the `harness` / `browser` module fixtures are
#   imported from sibling test modules and reused as parameters)
"""E2E tests: the strip at the bottom of the task-info panel
(``#meta-footer``) and the apps of that panel.

A REAL browser (Playwright Chromium) drives a REAL
:class:`RemoteAccessServer`, on the desktop layout and as a phone:

* the strip is the last thing of the task-info panel, under its
  sections, from one side of the panel to the other and down to its
  bottom edge, and holds its buttons alone (it names nobody): the
  button that reloads the app at its left end, the appearance and
  text size buttons up to its right end, 32px squares around 16px
  icons, 36px for a finger, in order, filled at once under a pointer
  and dimmed where they cannot be pressed; a panel 210px wide holds
  the six in one row, a narrower one gives the five appearance and
  text size buttons a row of their own, and a still narrower one
  wraps those five instead of clipping them;
* the refresh button loads the page again, at the same address;
* the Chats panel has no strip and no refresh button: its list ends
  at the panel's bottom padding and scrolls there; on a phone nothing
  of the strip shows on the Chats screen;
* the apps are tiles of the panel's Apps section, over the strip: the
  free ones by name (Browser to Terminal), then those of the
  enterprise version by name (Baby TV to Spreadsheets).
  Their icons rise under a pointer but not under a phone's hover
  (Git commit and Create pull request are lines of the composer's
  "..." menu); the grid scrolls to a tile in a
  row its share of the panel does not reach; on a phone the strip's buttons
  end 12px above the bottom edge of the screen, and 1.6px above it on
  a screen under 400px tall; a finger presses each over 44px, but not
  under it where the button stands in the home indicator's inset;
* the High contrast and Auto mode buttons are on/off buttons: in each
  of the four palettes a press switches Auto mode on and the next one
  off, and a button that is on is painted unlike one that is off, also
  under the pointer that pressed it;
* the font buttons move the root font size, which every CSS size is a
  rem or em of, and the size survives a reload; the Monaco editors (a
  file's and a diff's, open or opened later; the jsdom suite has no
  diff editor) with their own widgets (Find, the command palette, the
  right-click menu; the jsdom suite has no Monaco), the xterm.js
  terminal, the menu inside a preview and the text of a rendered
  Markdown file take it, the page of an ``.html`` file does not;
* on a phone, the Settings row leaves the Chats screen and the
  Terminal tile the task-info screen, each for what it opens.

Monaco and xterm.js come from the real ``cdn.jsdelivr.net``; when it is
unreachable the test that needs them skips.  The terminals' shell is
the dotfile-free bash of ``test_remote_terminal_tab.py``, with a home
and history of its own.
"""

from __future__ import annotations

import io
from datetime import datetime
from pathlib import Path

import pytest
from PIL import Image, ImageChops
from playwright.sync_api import Locator, expect

from kiss.tests.conftest import reload_retrying_network_change
from kiss.tests.server.test_explorer_scm_commands import (
    harness,  # noqa: F401  (module fixture used by param name)
)
from kiss.tests.webapp.test_content_tab_editing import (
    _dismiss_toasts,
    _fresh_file,
    _open_editor,
)
from kiss.tests.webapp.test_content_tab_file_links import _inject_file_link
from kiss.tests.webapp.test_meta_panel_sections import _suggest_a_task
from kiss.tests.webapp.test_mobile_swipe_screens import (
    _seed_chat,
    _swipe_left,
    _swipe_right,
    _touch_session,
    _wait_screen,
)
from kiss.tests.webapp.test_pane_layout import _drag
from kiss.tests.webapp.test_phone_drawer_buttons import PHONE_UA, _open_phone_page
from kiss.tests.webapp.test_remote_terminal_tab import (
    bash_without_dotfiles,  # noqa: F401  (autouse: the terminal tiles' shells)
)
from kiss.tests.webapp.test_workspace_sections import (
    _open_page,
    _show_view,
    browser,  # noqa: F401  (module fixture used by param name)
)

_ORDER = [
    "app-refresh-btn", "theme-btn", "contrast-btn", "theme-auto-btn",
    "font-step -1", "font-step 1",
]
# The tiles as they read: the free apps by name, then those of the
# enterprise version by name.
_APP_TILES = [
    "browser-btn", "connectors-app-btn", "explorer-app-btn", "extensions-app-btn",
    "machines-app-btn", "plugins-app-btn", "schedule-app-btn", "skills-app-btn",
    "source-control-app-btn", "spend-app-btn", "terminal-btn",
    "simpleapp-btn", "calendar-btn", "chat-btn", "connect-btn", "documents-btn",
    "drive-btn", "meetings-btn", "presentations-btn", "sdlc-btn", "spreadsheets-btn",
]
# The first six tiles should still fit above the fold. The tiles after
# them can scroll into view.
_ABOVE_THE_FOLD = 6

# The boxes [left, top, right, bottom] of the Chats panel and its
# list, the panel's bottom padding, by how much the list is longer
# than its box and how many strip buttons and refresh buttons the
# panel holds; then the task-info panel, the [left, right] inside its
# border, the bottom of the lowest header, body or separator of its
# sections, its strip with each button as [id, left, top, right,
# bottom] (a font button has no id: "font-step " and its step stand
# for it), and the grid of its Apps section with its tiles, each as a
# button is.  Of the strip also the [left, right] of the room inside
# its padding, the text it shows and the [width, height] of each
# button's icon.  The strip's buttons are all the buttons in it.  A
# tile that leaves the page for another view of the daemon
# (data-href) stands by its name among those of the enterprise
# version, in a release that has such a view, and is measured by that
# view's tests.  Last the box of the strip along the window's top.
_LAYOUT_JS = """() => {
  const box = el => {
    const r = el.getBoundingClientRect();
    return [r.left, r.top, r.right, r.bottom].map(Math.round);
  };
  const room = el => {
    const r = el.getBoundingClientRect();
    const cs = getComputedStyle(el);
    return [r.left + parseFloat(cs.paddingLeft), r.right - parseFloat(cs.paddingRight)]
      .map(Math.round);
  };
  const inside = el => {
    const left = el.getBoundingClientRect().left + el.clientLeft;
    return [left, left + el.clientWidth].map(Math.round);
  };
  const size = el => {
    const r = el.getBoundingClientRect();
    return [r.width, r.height];
  };
  const byId = id => document.getElementById(id);
  const list = byId('history-list');
  const info = byId('meta-panel');
  const strip = byId('meta-footer');
  const sections = Array.from(info.querySelectorAll(
    '.meta-section-top, .meta-section-body, .meta-section-resizer'));
  return {
    sidebar: box(byId('sidebar')),
    sidebarPadBottom: parseFloat(getComputedStyle(byId('sidebar')).paddingBottom),
    sidebarTools: byId('sidebar').querySelectorAll(
      '.sidebar-tool-btn, [aria-label="Refresh the app"]').length,
    list: box(list),
    overflow: list.scrollHeight - list.clientHeight,
    info: box(info),
    infoInside: inside(info),
    sectionsBottom: Math.max(...sections.map(el => box(el)[3])),
    footer: box(strip),
    footerRoom: room(strip),
    footerText: strip.innerText.trim(),
    icons: Array.from(strip.querySelectorAll('button svg')).map(size),
    buttons: Array.from(strip.querySelectorAll('button'))
      .map(b => [b.id || 'font-step ' + b.dataset.fontStep, ...box(b)]),
    grid: box(byId('meta-launcher')),
    tiles: Array.from(byId('meta-launcher').children).map(t => [t.id, ...box(t)]),
    windowStrip: box(byId('top-strip')),
    grips: Array.from(document.querySelectorAll(
      '.pane-grip[data-pane="sidebar"], .pane-grip[data-pane="meta"]')).map(box),
  };
}"""

# Whether each docked panel is a fifth of the window, which the page
# makes it when it handles the window's resize event.
_PANELS_FOLLOW_JS = """() => ['sidebar', 'meta-panel'].every(id =>
  Math.round(document.getElementById(id).getBoundingClientRect().width)
    === Math.round(innerWidth / 5))"""
_ROOT_PX = "getComputedStyle(document.documentElement).fontSize"
# The space under the buttons of the strip.
_STRIP_BOTTOM_PAD = (
    "getComputedStyle(document.getElementById('meta-footer')).paddingBottom"
)
# Of each button of the strip, whether a press 2px past its top, right,
# bottom and left edge is the button's.
_PRESSED_AROUND_JS = """() => [...document.querySelectorAll('#meta-footer button')].map(button => {
  const box = button.getBoundingClientRect();
  const x = (box.left + box.right) / 2, y = (box.top + box.bottom) / 2;
  return [[x, box.top - 2], [box.right + 2, y], [x, box.bottom + 2], [box.left - 2, y]]
    .map(point => button.contains(document.elementFromPoint(...point)));
})"""
# The ids of what the presses from now on land on.
_NOTE_PRESSES_JS = """() => {
  window.pressed = [];
  document.addEventListener('click', event => window.pressed.push(event.target.id), true);
}"""
# The size of the text of a row over the Chats list.
_ROW_PX = (
    "parseFloat(getComputedStyle(document.getElementById('settings-row')).fontSize)"
)
# The font size of every Monaco editor of the page (a diff editor is
# two of them), as its distance from Monaco's default.
_MONACO_STEPS_JS = """() => monaco.editor.getEditors().map(
  e => e.getOption(monaco.editor.EditorOption.fontSize)
    - monaco.editor.EditorOptions.fontSize.defaultValue)"""
# The font sizes (px) of the text Monaco's own widgets show: what is
# typed into Find, its count of matches, and the command palette (its
# input and its first command).
_MONACO_WIDGETS_PX_JS = """() => [
  '.find-widget.visible .monaco-findInput textarea',
  '.find-widget.visible .matchesCount',
  '.quick-input-widget .monaco-inputbox input',
  '.quick-input-widget .monaco-list-row .label-name',
].map(selector => {
  const el = document.querySelector('#content-tab-area ' + selector);
  return el && Math.round(parseFloat(getComputedStyle(el).fontSize) * 100) / 100;
})"""
# The font size (px) of the right-click menu Monaco has open, which it
# builds in a shadow tree; null while there is none.
_MONACO_MENU_PX_JS = """() => {
  const host = document.querySelector('#content-tab-area .shadow-root-host');
  const item = host && host.shadowRoot.querySelector('.monaco-menu .action-label');
  return item && parseFloat(getComputedStyle(item).fontSize);
}"""
_VIEW = "#content-tab-area .content-tab-view:not([style*='display: none'])"
_XTERM_ROWS = ".terminal-tab-view .xterm-rows"
_XTERM_PX = f"getComputedStyle(document.querySelector('{_XTERM_ROWS}')).fontSize"
_XTERM_ROW_COUNT = f"document.querySelector('{_XTERM_ROWS}').children.length"
_FRAME = _VIEW + " .content-html-frame"


@pytest.fixture(scope="module")
def chats(harness) -> None:
    """Forty finished chats: more than the Chats list shows at once."""
    for i in range(40):
        _seed_chat(harness, f"strip-chat-{i}", f"Strip chat {i}")


def _in_order_and_inside(buttons: list, strip: list, order: list, size: int) -> None:
    """*buttons* read in *order*, each *size* px square and inside the
    box of its *strip*."""
    left, top, right, bottom = strip
    in_reading_order = sorted(buttons, key=lambda b: (b[2], b[1]))
    assert [b[0] for b in in_reading_order] == order
    for _name, b_left, b_top, b_right, b_bottom in buttons:
        assert (b_right - b_left, b_bottom - b_top) == (size, size)
        assert left <= b_left and b_right <= right
        assert top <= b_top and b_bottom <= bottom


def _strip(page, size: int, docked: bool = True) -> dict:
    """The layout of the strip and the panels, having checked that the
    strip lies along the bottom of the task-info panel, under the
    panel's sections from one of its sides to the other, and shows no
    text, only the *size* px buttons, a 16px icon in each, in order
    from the refresh button at its left end up to its right end (on a
    phone each is the middle of a column 44px wide, a finger's, and
    the columns begin and end the strip), none of them clipped; that
    the Chats panel holds no such button and no refresh button, its
    list ending at the panel's bottom padding; and
    that the strip along the window's top lies over both panels from
    one edge of the window to the other: a *docked* panel begins under
    the grip it is moved by, which begins where the strip ends, and
    ends at the window's lower edge; on a phone a panel begins where
    the strip ends and ends above the screen switcher; ``rows`` is the
    number of rows the buttons take."""
    lay: dict = page.evaluate(_LAYOUT_JS)
    height = page.viewport_size["height"]
    window_strip = lay["windowStrip"]
    assert window_strip[:3] == [0, 0, page.viewport_size["width"]] and window_strip[3] > 0
    panels_top = window_strip[3]
    if docked:
        assert len(lay["grips"]) == 2 and all(g[1] == panels_top for g in lay["grips"])
        (panels_top,) = {grip[3] for grip in lay["grips"]}
    else:
        height = page.locator("#phone-nav").bounding_box()["y"]
    assert lay["info"][1] == lay["sidebar"][1] == panels_top
    assert lay["footer"][3] == lay["info"][3] == lay["sidebar"][3] == height
    assert lay["footer"][0::2] == lay["infoInside"], "the strip reaches the panel's sides"
    assert lay["sectionsBottom"] <= lay["footer"][1], "the sections end where the strip begins"
    lay["rows"] = len({b[2] for b in lay["buttons"]})
    _in_order_and_inside(lay["buttons"], lay["footer"], _ORDER, size)
    assert lay["footerText"] == "", "the strip names nobody"
    assert lay["icons"] == [[16, 16]] * len(_ORDER)
    side = 0 if docked else (44 - size) / 2
    first, last = lay["buttons"][0], lay["buttons"][-1]
    assert first[1] - side == lay["footerRoom"][0], "the refresh button starts the strip"
    assert last[3] + side == lay["footerRoom"][1], "the buttons end at the right"
    assert lay["sidebarTools"] == 0, "the Chats panel has no strip and no refresh button"
    assert lay["list"][3] == lay["sidebar"][3] - lay["sidebarPadBottom"]
    return lay


# The task-info panel at rest: the machine's first answers have put the
# Recommendations on show, which takes its height from the sections
# over it, and no script moves a part of the panel to its new place.
_PANEL_AT_REST_JS = """() => !document.getElementById('meta-recommendations').hidden &&
  !document.getElementById('meta-panel').getAnimations({subtree: true}).some(animation =>
    !(animation instanceof CSSTransition) && !(animation instanceof CSSAnimation))"""


def _apps_are_tiles_in_the_panel(page) -> None:
    """The tiles of the Apps section read in order, the free apps by
    name and then those of the enterprise version by name, and are
    of one size (to the pixel their boxes are rounded to), between the
    sides of the grid, whose box lies in the task-info panel and
    ends above the panel's strip.  Each of the first six starts inside
    the grid and ends above the strip.  A tile after them may lie under
    the grid's lower edge, in a row the grid's share of the panel does
    not reach: the grid scrolls, and brings each of them in whole (to
    that pixel: the share is a fraction of one, a scroll is not).  The
    panel is read at rest: its parts glide when a share changes."""
    page.wait_for_function(_PANEL_AT_REST_JS)
    lay: dict = page.evaluate(_LAYOUT_JS)
    tiles = sorted(lay["tiles"], key=lambda t: (t[2], t[1]))
    assert [t[0] for t in tiles] == _APP_TILES
    left, top, right, bottom = lay["grid"]
    strip_top = lay["footer"][1]
    for _name, t_left, _t_top, t_right, _t_bottom in tiles:
        assert left <= t_left and t_right <= right
    for _name, _t_left, t_top, _t_right, t_bottom in tiles[:_ABOVE_THE_FOLD]:
        assert top <= t_top < bottom and t_bottom <= strip_top
    widths = [t[3] - t[1] for t in tiles]
    heights = [t[4] - t[2] for t in tiles]
    for sizes in (widths, heights):
        assert min(sizes) > 0 and max(sizes) - min(sizes) <= 1, sizes
    assert lay["info"][0] <= left and right <= lay["info"][2]
    assert bottom <= strip_top, "the grid ends over the strip"
    for name, *_box in tiles[_ABOVE_THE_FOLD:]:
        page.locator(f"#{name}").scroll_into_view_if_needed()
        scrolled: dict = page.evaluate(_LAYOUT_JS)
        assert scrolled["grid"] == lay["grid"], "the grid kept its box"
        shown = next(t for t in scrolled["tiles"] if t[0] == name)
        assert top <= shown[2] and shown[4] <= bottom + 1, f"a scroll shows {name} whole"
    page.evaluate("document.getElementById('meta-launcher').scrollTop = 0")


def _set_width(page, width: int) -> None:
    """Make the window *width* px wide and wait until the page has laid
    its panes out for it: a docked panel is a fifth of the window."""
    page.set_viewport_size({"width": width, "height": 900})
    page.wait_for_function(_PANELS_FOLLOW_JS, timeout=10000)


def _wait_chats(page) -> None:
    """Wait for the seeded chats."""
    page.wait_for_selector("#history-list .history-chat-group", timeout=30000)


def _monaco_menu_px(page, text: str) -> float:
    """The font size (px) of the menu a right-click on the Monaco text
    at selector *text* opens."""
    page.click(text, button="right")
    px: float = page.wait_for_function(_MONACO_MENU_PX_JS, timeout=10000).json_value()
    page.keyboard.press("Escape")
    return px


def _wait_terminal(page) -> None:
    """Wait for the terminal on screen (skip when xterm.js, which the
    first terminal downloads from the CDN, could not be loaded)."""
    page.wait_for_selector(_XTERM_ROWS + ", .terminal-load-error", timeout=60000)
    if page.locator(".terminal-load-error").count():
        pytest.skip("xterm.js CDN unreachable: no terminal to size")


def test_strip_ends_the_task_info_panel_on_the_desktop(browser, harness, chats):
    context, page, _frames = _open_page(browser, harness, width=1920)
    try:
        _wait_chats(page)
        lay = _strip(page, 32)
        assert page.evaluate(_STRIP_BOTTOM_PAD) == "8px"
        assert lay["rows"] == 1
        _apps_are_tiles_in_the_panel(page)
        # Under a pointer a button of the strip is filled, at once: of
        # its looks only the give of a press takes time, not its fill.
        smaller = page.locator('[data-font-step="-1"]')
        expect(smaller).to_have_css("background-color", "rgba(0, 0, 0, 0)")
        smaller.hover()
        expect(smaller).to_have_css("transition-property", "transform")
        assert smaller.evaluate("button => button.getAnimations().length") == 0
        expect(smaller).not_to_have_css("background-color", "rgba(0, 0, 0, 0)")
        # The icon rises and brightens; the cell around it stays clear.
        documents = page.locator("#documents-btn")
        icon = documents.locator("svg")
        expect(icon).to_have_css("transform", "none")
        documents.hover()
        expect(icon).to_have_css("filter", "brightness(1.06)")
        expect(icon).to_have_css("transform", "matrix(1.04, 0, 0, 1.04, 0, -1)")
        expect(documents).to_have_css("background-color", "rgba(0, 0, 0, 0)")
        # The Chats list, longer than its panel, scrolls in its box.
        assert lay["overflow"] > 0, "the list is longer than the panel"
        page.evaluate("document.getElementById('history-list').scrollTop = 1e6")
        assert page.evaluate("document.getElementById('history-list').scrollTop") > 0
        assert _strip(page, 32)["list"] == lay["list"], "the list kept its box"

        # With no file open a docked panel is a fifth of the window.
        # The six buttons take 192px in one row: a panel has that room
        # (194px) in a window of 1050px.  In the narrowest window that
        # docks its panels (900px, 164px of room) the refresh button
        # has the first row and the other five (160px) the second; a
        # panel dragged 40px narrower (124px of room) wraps the five
        # too.
        _set_width(page, 1050)
        assert _strip(page, 32)["rows"] == 1
        _set_width(page, 900)
        assert _strip(page, 32)["rows"] == 2
        _drag(page, "#meta-resizer", 40)
        assert _strip(page, 32)["rows"] == 3

        # A button names what its press does next.
        page.click("#theme-btn")
        expect(page.locator("#theme-btn")).to_have_attribute("aria-label", "Light mode")
        assert not page.evaluate("document.body.classList.contains('light-theme')")

        # The button at the strip's left end loads the app again: a
        # new page at the same address.
        url = page.url
        page.evaluate("window.fromBeforeTheReload = true")
        with page.expect_navigation(url=url, wait_until="load"):
            page.click("#app-refresh-btn")
        page.wait_for_selector("#task-input", state="visible", timeout=30000)
        assert page.url == url
        assert page.evaluate("window.fromBeforeTheReload") is None
    finally:
        context.close()


def _shot(button: Locator) -> Image.Image:
    """The pixels of a strip button."""
    return Image.open(io.BytesIO(button.screenshot())).convert("RGB")


def _clear_diffs(one: Image.Image, other: Image.Image) -> int:
    """How many pixels of two shots differ at a glance: by more than 40
    of 255 in a colour channel."""
    raw = ImageChops.difference(one, other).tobytes()
    return sum(max(raw[i : i + 3]) > 40 for i in range(0, len(raw), 3))


def test_contrast_and_auto_buttons_show_whether_they_are_on(browser, harness):
    context, page, _frames = _open_page(browser, harness)
    try:
        contrast = page.locator("#contrast-btn")
        auto = page.locator("#theme-auto-btn")
        edge = (0, 8, 6, 24)  # a button's line and fill, left of its icon
        # The four palettes, each at an hour whose Auto mode is the
        # palette on screen (light at noon, dark at 10 pm), and the
        # button that leads to the next one.
        for hour, high, to_next in (
            (12, False, "#contrast-btn"),
            (12, True, "#theme-btn"),
            (22, True, "#contrast-btn"),
            (22, False, None),
        ):
            page.clock.set_fixed_time(datetime(2026, 11, 23, hour))
            expect(contrast).to_have_attribute("aria-pressed", str(high).lower())
            # A press leaves the pointer on the button: on and off are
            # told apart under it, and the next press is off again.
            auto.hover()
            off = _shot(auto)
            auto.click()
            expect(auto).to_have_attribute("aria-pressed", "true")
            on = _shot(auto)
            assert _clear_diffs(on, off) > 40, (hour, high)
            if high:
                # The contrast button is on too, and wears the same.
                assert _clear_diffs(on.crop(edge), off.crop(edge)) > 0
                assert _clear_diffs(_shot(contrast).crop(edge), on.crop(edge)) == 0
            auto.click()
            expect(auto).to_have_attribute("aria-pressed", "false")
            assert _clear_diffs(_shot(auto), off) == 0, (hour, high)
            if to_next:
                # The press brings another palette, which is watched arriving (main.js
                # revealRemoteTheme): the next palette's buttons are looked at once it is
                # there, not through what is left of the picture of this one.
                page.click(to_next)
                page.wait_for_function(
                    "() => !document.documentElement.matches(':active-view-transition')")
    finally:
        context.close()


def test_font_buttons_resize_the_page_the_editors_and_the_terminal(browser, harness):
    context, page, _frames = _open_page(browser, harness)
    try:
        inc = page.locator('[data-font-step="1"]')
        dec = page.locator('[data-font-step="-1"]')
        assert page.evaluate(_ROOT_PX) == "13px"
        row_px = page.evaluate(_ROW_PX)
        inc.click()
        assert page.evaluate(_ROOT_PX) == "14px"
        assert page.evaluate(_ROW_PX) > row_px, "the page's text grew"

        # A diff and a file opened now start one step above Monaco's
        # default; open, they follow the next step.
        _show_view(page, "scm")
        commit = page.locator(f"#scm-graph .scm-commit[data-scm-sha='{harness.shas['second']}']")
        commit.click()
        commit.locator("xpath=..").locator(".scm-commit-files .scm-row").nth(1).click()
        fallback = "#content-tab-area .content-code-fallback"
        page.wait_for_selector(f"#content-tab-area .monaco-diff-editor, {fallback}", timeout=30000)
        if page.locator(fallback).count():
            pytest.skip("Monaco CDN unreachable: no editor to size")
        modified = _VIEW + " .editor.modified .view-lines:not(.line-delete)"
        assert _monaco_menu_px(page, modified) == 14
        _open_editor(page, str(_fresh_file(harness, "strip_font.py")), "lnk-strip")
        assert page.evaluate(_MONACO_STEPS_JS) == [1, 1, 1]
        inc.click()
        assert page.evaluate(_MONACO_STEPS_JS) == [2, 2, 2]

        # Monaco's own widgets, which its stylesheet sizes in px, have
        # the page's sizes: 15px by now, 12/13 of it for the count.
        assert _monaco_menu_px(page, _VIEW + " .view-lines") == 15
        # Monaco's Find is Cmd+F on macOS, where Ctrl+F moves the cursor.
        page.keyboard.press("ControlOrMeta+f")
        page.keyboard.type("alpha")
        count = page.locator("#content-tab-area .find-widget.visible .matchesCount")
        expect(count).to_contain_text(" of ", timeout=10000)
        page.keyboard.press("F1")
        page.wait_for_selector(_VIEW + " .quick-input-widget .monaco-list-row", timeout=10000)
        assert page.evaluate(_MONACO_WIDGETS_PX_JS) == [15, 13.85, 15, 15]
        dec.click()
        assert page.evaluate(_MONACO_WIDGETS_PX_JS) == [14, 12.92, 14, 14]
        inc.click()
        page.keyboard.press("Escape")

        # A terminal opened from Apps starts at the page's size and is
        # refitted when that changes: smaller cells, more rows.  Its
        # tile is in the grid, which Source Control's back button
        # puts back in the app's place.
        _show_view(page, "launcher")
        page.click("#terminal-btn")
        _wait_terminal(page)
        assert page.evaluate(_XTERM_PX) == "15px"
        rows = page.evaluate(_XTERM_ROW_COUNT)
        dec.click()
        assert page.evaluate(_XTERM_PX) == "14px"
        page.wait_for_function(f"{_XTERM_ROW_COUNT} > {rows}", timeout=10000)

        # The menu inside a preview has the page's size, also after a
        # step taken while the preview is open.
        preview = Path(harness.work_dir) / "strip_preview.html"
        preview.write_text('<!DOCTYPE html><p id="text">Preview text</p>', encoding="utf-8")
        _inject_file_link(page, str(preview), "lnk-strip-preview")
        page.click("#lnk-strip-preview")
        page.wait_for_selector(_FRAME, timeout=30000)
        frame = page.frame_locator(_FRAME)
        menu = frame.locator("#sorcar-content-context-menu")
        for expected in ("14px", "13px"):
            frame.locator("#text").click(button="right", position={"x": 4, "y": 4})
            expect(menu).to_have_css("font-size", expected)
            # The page of an .html file keeps its own sizes.
            expect(frame.locator("#text")).to_have_css("font-size", "16px")
            page.keyboard.press("Escape")
            menu.wait_for(state="detached")
            dec.click()
        # 12px by now; back at 13px the editors have Monaco's default.
        assert page.evaluate(_MONACO_STEPS_JS) == [-1, -1, -1]
        inc.click()
        assert page.evaluate(_MONACO_STEPS_JS) == [0, 0, 0]

        # A rendered Markdown file opens at the text size (the browser's
        # 16px moved by as many px as the page's 13px) and follows a
        # step taken while it is open; its code stays smaller than its
        # text, as at the default size.
        inc.click()
        notes = Path(harness.work_dir) / "strip_notes.md"
        notes.write_text("Notes text and `code`.\n", encoding="utf-8")
        _inject_file_link(page, str(notes), "lnk-strip-notes")
        page.click("#lnk-strip-notes")
        text = page.frame_locator(_FRAME).locator("p", has_text="Notes text")
        for text_px, code_px in (("17px", "13.8125px"), ("16px", "13px")):
            expect(text).to_have_css("font-size", text_px, timeout=30000)
            expect(text.locator("code")).to_have_css("font-size", code_px)
            dec.click()
        expect(text).to_have_css("font-size", "15px")
        inc.click()

        # A button is disabled at its limit, where it is dimmed under
        # the plain cursor; the size survives a reload.
        for _ in range(3):
            dec.click()
        assert page.evaluate(_ROOT_PX) == "10px"
        expect(dec).to_be_disabled()
        expect(dec).to_have_css("opacity", "0.35")
        expect(dec).to_have_css("cursor", "default")
        expect(inc).to_be_enabled()
        expect(inc).to_have_css("opacity", "1")
        reload_retrying_network_change(page)
        page.wait_for_selector("#task-input", state="visible", timeout=30000)
        assert page.evaluate(_ROOT_PX) == "10px"
        expect(dec).to_be_disabled()
    finally:
        context.close()


def test_strip_on_a_phone(browser, harness, chats):
    context, page, _frames = _open_phone_page(browser, harness, PHONE_UA)
    try:
        _dismiss_toasts(page)
        cdp = _touch_session(page)
        # Each swipe rests before it lifts: a tap follows it.
        _swipe_right(cdp, rest=True)
        _wait_screen(page, "chats")
        _wait_chats(page)

        # The Chats screen is the rows over the list and the list,
        # which is longer than the screen and scrolls in its box, down
        # to the screen's bottom padding: nothing of the strip shows
        # on it.
        lay = _strip(page, 36, docked=False)
        assert lay["overflow"] > 0, "the list is longer than the screen"
        page.evaluate("document.getElementById('history-list').scrollTop = 1e6")
        assert page.evaluate("document.getElementById('history-list').scrollTop") > 0
        assert _strip(page, 36, docked=False)["list"] == lay["list"], "the list kept its box"
        for part in page.locator("#meta-footer, #meta-footer button").all():
            expect(part).not_to_be_in_viewport()

        # Settings, a row over the list of this screen, leaves the
        # Chats screen for its sheet. Closing the sheet focuses the chat
        # bubble, not the textbox, whose keyboard would cover half
        # the screen.
        expect(page.locator("#settings-row")).to_be_in_viewport()
        page.tap("#settings-row")
        _wait_screen(page, "chat")
        expect(page.locator("#settings-panel")).to_be_visible()
        expect(page.locator("#sidebar")).not_to_be_in_viewport()
        page.tap("#settings-panel-close")
        expect(page.locator("#settings-panel")).to_be_hidden()
        expect(page.locator("#input-drawer-btn")).to_be_focused()

        # The Apps toolbar is one row of 36px buttons. Their bottom
        # edges are 12px above the screen switcher.
        _swipe_left(cdp, rest=True)
        _wait_screen(page, "info")
        lay = _strip(page, 36, docked=False)
        assert page.evaluate(_STRIP_BOTTOM_PAD) == "12px"
        assert {button[4] for button in lay["buttons"]} == {844 - 44 - 12}
        assert lay["rows"] == 1
        for button in page.locator("#meta-footer button").all():
            expect(button).to_be_in_viewport(ratio=1)
        # Adding a home indicator moves the whole footer up with the
        # switcher. The controls keep their 44px hit targets: a press
        # 2px below the button is its own; 6px below is the strip's.
        assert page.evaluate(_PRESSED_AROUND_JS) == [[True] * 4] * 6
        cdp.send("Emulation.setSafeAreaInsetsOverride", {"insets": {"bottom": 34}})
        assert page.evaluate(_STRIP_BOTTOM_PAD) == "12px"
        lay = _strip(page, 36, docked=False)
        assert {button[4] for button in lay["buttons"]} == {844 - 34 - 44 - 12}
        assert page.evaluate(_PRESSED_AROUND_JS) == [[True] * 4] * 6
        page.evaluate(_NOTE_PRESSES_JS)
        page.mouse.click(190, 844 - 34 - 44 - 6)
        assert page.evaluate("window.pressed") == ["meta-footer"]
        cdp.send("Emulation.setSafeAreaInsetsOverride", {"insets": {"bottom": 0}})
        # A card under 400px tall (the phone on its side) has no room
        # to spare under the buttons: the strip sits a fifth as far
        # above the edge as main.css puts it, as before.
        page.set_viewport_size({"width": 740, "height": 300})
        assert page.evaluate(_STRIP_BOTTOM_PAD) == "1.6px"
        page.set_viewport_size({"width": 390, "height": 844})
        assert page.evaluate(_STRIP_BOTTOM_PAD) == "12px"
        page.tap('[data-font-step="1"]')
        assert page.evaluate(_ROOT_PX) == "14px"

        # A tap switches Auto mode on and the next one off again.  The
        # finger's hover stays where it tapped: it puts no fill on the
        # button that is off.
        auto = page.locator("#theme-auto-btn")
        auto.tap()
        expect(auto).to_have_attribute("aria-pressed", "true")
        auto.tap()
        expect(auto).to_have_attribute("aria-pressed", "false")
        page.wait_for_function("document.querySelector('#theme-auto-btn').matches(':hover')")
        expect(auto).to_have_css("background-color", "rgba(0, 0, 0, 0)")

        # Terminal opens from Apps, which have nothing to fold them by.
        # The card of a suggested task folds and reopens, by the
        # button in its corner, without displacing the strip or
        # folding the Apps.
        expect(page.locator("#meta-launcher-section .meta-section-toggle")).to_have_count(0)
        _suggest_a_task(page)
        fold = page.locator("#meta-recommendations .meta-section-toggle")
        fold.tap()
        expect(fold).to_have_attribute("aria-expanded", "false")
        expect(page.locator("#meta-launcher")).to_be_in_viewport()
        fold.tap()
        expect(fold).to_have_attribute("aria-expanded", "true")
        expect(page.locator("#meta-launcher-section.collapsed")).to_have_count(0)
        _apps_are_tiles_in_the_panel(page)
        terminal = page.locator("#terminal-btn")
        expect(terminal).to_be_in_viewport()
        # A hover on this screen, which a tap leaves where it was, puts
        # no fill on a tile either.  The tile's own tap takes its
        # screen away, so the hover comes from a pointer's move here.
        terminal.hover()
        page.wait_for_function("document.querySelector('#terminal-btn').matches(':hover')")
        terminal.evaluate("tile => tile.getAnimations().forEach(a => a.finish())")
        expect(terminal).to_have_css("background-color", "rgba(0, 0, 0, 0)")
        expect(terminal.locator("svg")).to_have_css("transform", "none")
        terminal.tap()
        _wait_screen(page, "file")
        _wait_terminal(page)
        expect(page.locator(_XTERM_ROWS)).to_be_visible()
        assert page.evaluate(_XTERM_PX) == "14px"
    finally:
        context.close()
