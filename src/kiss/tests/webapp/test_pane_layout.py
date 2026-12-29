# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (module fixtures imported from
#   kiss.tests.server.test_explorer_scm_commands are used by param name)
"""End-to-end browser tests for the panes of the desktop remote page.

Four panes stand side by side in the window: the history panel, the
chat, the content pane (there while a file, browser or terminal tab is
open) and the side panel.

* The panes never overlap and together they fill the window, whatever
  its width and their order.  A file opens beside the side panel,
  which stays where it is and in use.  In a window too narrow for what
  the panes want, the other panes give room back and the chat keeps its
  least width.
* The "_" before the expand button of the side panel's first row
  collapses the panel to the Apps icon at the end of the strip along
  the top of the window, and the icon brings it back.  The content
  pane has the panel's room meanwhile, the chat while no file is open.
  The panel stays collapsed across a reload, and the app it showed is
  open in it when it is back.
* The content pane that fills the window leaves the side panel its
  column: the panel stands beside it at the window's end, in use, its
  handle between the two, and collapses to the Apps icon and comes
  back there as it does among the panes.
* The handle on the edge of a pane that faces the chat sizes the pane:
  a drag or the Left and Right arrow keys move that one boundary, so
  the pane takes from (or gives to) the pane across the handle and the
  other panes stay as they are; a double click gives the pane its share
  of the window back.  The widths survive a reload.
* The grip along the top of a pane moves the pane among the others: a
  drag (the panes trade places under the pointer, Escape gives the drag
  up), the Left and Right arrow keys, and a double click for the first
  order.  Every pane keeps its width through a move.  The order
  survives a reload.
* A window widened across 900px has its panes in place from the first
  frame: the history panel and the side panel, drawers in the narrower
  window, do not slide into their columns across their neighbours.
* A window whose panes stand side by side leaves a chat that rests at
  its end there when it widens, a running chat and a finished one: the
  browser lays it out with the columns of the narrower window first,
  and the scroll of that layout is not taken for the reader's.
* The machine drop-down (this machine's name until a pick is made)
  leads a breadcrumb in the strip along the top edge of the window:
  the body colour at the medium weight, from the window's left edge, a
  ">" between it and the working directory.  Each name's down chevron
  follows it directly, however long the other entries of its list are.
  With a file open the strip stays under every pane, and the chat's
  first row ends at the same height as the content pane's tab row.

Every test drives a REAL headless Chromium (Playwright) against a REAL
:class:`RemoteAccessServer` over ``wss://`` whose work dir is a REAL
git repository — no mocks.
"""

from __future__ import annotations

import functools
import queue

import pytest
from playwright.sync_api import expect

from kiss.tests.conftest import (
    reload_retrying_network_change,
    turn_compact_mode_off,
    wait_two_frames,
)
from kiss.tests.server.parallel_agent_harness import StandInModelServer, finish_response
from kiss.tests.server.test_explorer_scm_commands import (
    harness,  # noqa: F401  (module fixture used by param name)
)
from kiss.tests.webapp.test_chat_follows_beside_content_tab import (
    _PARAGRAPH,
    _PARAGRAPHS,
    _SETTLED,
    _next_step,
    _one_line_width,
    _resize,
    _tell,
)
from kiss.tests.webapp.test_history_failed_red_cross import (
    PAGE_MS,
    await_frame,
    daemon_window,
    received_so_far,
    start_task,
)
from kiss.tests.webapp.test_meta_panel_sections import _let_the_composer_take_the_keyboard
from kiss.tests.webapp.test_workspace_sections import (
    _explorer_row,
    _open_page,
    _show_view,
    browser,  # noqa: F401  (module fixture used by param name)
)

_RECT_JS = "sel => document.querySelector(sel).getBoundingClientRect().toJSON()"


def _rect(page, selector: str) -> dict:
    return dict(page.evaluate(_RECT_JS, selector))


_VIEW = "#content-tab-area .content-tab-view:not([style*='display: none']) "


def _blend_over(page) -> None:
    """Wait until the window's pictures of before and after the content
    pane came or left have blended (main.js blendPane): the window
    answers no hit test while they do."""
    page.wait_for_function("() => !document.documentElement.matches(':active-view-transition')")


def _open_file(page, name: str = "feature.txt") -> None:
    """Open *name* from the Explorer: a text file lands in the editor
    (Monaco, or the plain fallback), a Markdown file in its preview
    frame; both mount asynchronously.  The Explorer opens in the side
    panel, in the place of the Apps grid, and stays open there: the
    content pane holds the file tabs alone."""
    _show_view(page, "explorer")
    page.wait_for_selector(".explorer-row.is-file", timeout=15000)
    _explorer_row(page, name).click()
    page.wait_for_selector("body.content-pane-open", state="attached", timeout=15000)
    page.wait_for_selector("#content-tab-area", state="visible", timeout=15000)
    # The file's own tab is in front: the tab on show until then may be
    # that of a file opened before, which has an editor too.
    page.locator("#content-tab-list .chat-tab.active .chat-tab-label", has_text=name).wait_for(
        timeout=15000,
    )
    page.wait_for_selector(
        _VIEW + ".monaco-editor, " + _VIEW + ".content-code-fallback, "
        + _VIEW + ".content-html-frame",
        timeout=30000,
    )
    _blend_over(page)


# What each pane is measured by: the chat by its transcript, the content
# pane by the area under its tab row.
_PANES = {
    "sidebar": "#sidebar",
    "chat": "#output",
    "content": "#content-tab-area",
    "meta": "#meta-panel",
}
_DEFAULT_ORDER = ["sidebar", "chat", "content", "meta"]
# remote-codex.css: --chat-min-w, --content-min-w, --sidebar-min-w.
_CHAT_MIN = 360
_CONTENT_MIN = 280
_SIDE_MIN = 10

# Every pane and every handle on screen, left to right, as
# [kind, name, left, right, owner]: a handle has the name of the pane
# it sizes, and *owner* is the pane that the element painted in the
# middle of the strip belongs to ('' for none).
_STRIPS_JS = """panes => {
  const strips = [];
  const add = (kind, name, el) => {
    const box = el ? el.getBoundingClientRect() : {width: 0, height: 0};
    if (!box.width || !box.height) return;
    const at = document.elementFromPoint(
      (box.left + box.right) / 2, (box.top + box.bottom) / 2);
    const owner = at && Object.keys(panes).find(pane => at.closest(panes[pane])) || '';
    strips.push([kind, name, box.left, box.right, owner]);
  };
  for (const [name, sel] of Object.entries(panes)) {
    add('pane', name, document.querySelector(sel));
  }
  for (const handle of document.querySelectorAll('.pane-handle')) {
    add('handle', handle.dataset.pane, handle);
  }
  return strips.sort((a, b) => a[2] - b[2]);
}"""


def _tiled_widths(strips: list, order: list[str], window: float) -> dict[str, int]:
    """Check that *strips*, a ``_STRIPS_JS`` measure of a window *window*
    px wide, are the panes in *order*, left to right, each in a strip of
    the window of its own, and return the panes' widths.

    The strips of the panes and of their handles follow each other from
    the window's left edge to its right edge with no gap and no overlap;
    every sized pane has its handle on the edge that faces the chat, so
    one handle lies on each boundary between two panes; and what is
    painted in the middle of a pane is that pane.
    """
    chat_at = order.index("chat")
    expected = []
    for at, name in enumerate(order):
        if at > chat_at:
            expected.append(["handle", name])
        expected.append(["pane", name])
        if at < chat_at:
            expected.append(["handle", name])
    assert [strip[:2] for strip in strips] == expected, strips
    edge = 0.0
    for kind, name, left, right, owner in strips:
        assert left == pytest.approx(edge, abs=0.5), strips
        assert kind == "handle" or owner == name, strips
        edge = right
    assert edge == pytest.approx(window, abs=0.5), strips
    return {
        name: round(right - left)
        for kind, name, left, right, _owner in strips
        if kind == "pane"
    }


def _pane_widths(page, order: list[str]) -> dict[str, int]:
    """Check that the panes on screen stand in *order*, each in a strip
    of the window of its own (``_tiled_widths``), and return their widths."""
    return _tiled_widths(
        page.evaluate(_STRIPS_JS, _PANES), order, page.evaluate("innerWidth"),
    )


def _resize_window(page, width: int) -> None:
    """Give the window *width* px and let the page answer its resize."""
    page.set_viewport_size({"width": width, "height": 900})
    wait_two_frames(page)


def _reload(page) -> None:
    """Reload the page and wait for its desktop layout."""
    reload_retrying_network_change(page)
    page.wait_for_selector("#task-input", state="visible", timeout=30000)
    page.wait_for_selector("body.remote-desktop", state="attached")


def _press(page, selector: str) -> tuple[float, float]:
    """Press the mouse on the middle of *selector*; returns the point."""
    box = page.locator(selector).bounding_box()
    x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    page.mouse.move(x, y)
    page.mouse.down()
    return x, y


def _drag(page, selector: str, dx: float) -> None:
    """Drag *selector* *dx* px to the right with the mouse."""
    x, y = _press(page, selector)
    page.mouse.move(x + dx, y, steps=4)
    page.mouse.up()


def _grip(pane: str) -> str:
    return f".pane-grip[data-pane={pane}]"


# The panes' order and the widths of the three sized ones, as the page
# keeps them across reloads.
_STORED_JS = """() => ['kiss-pane-order', 'kiss-sidebar-w', 'kiss-content-w', 'kiss-meta-w']
  .map(key => localStorage.getItem(key))"""

# What the page last told a screen reader.
_SAID_JS = "document.getElementById('kiss-notification-live-region').textContent"

# A handle as assistive technology sees it: a vertical separator with
# the width of its pane and how narrow and how wide the pane can get.
_SEPARATOR_JS = """sel => {
  const el = document.querySelector(sel);
  return [el.getAttribute('role'), el.getAttribute('aria-orientation'),
          ...['min', 'now', 'max'].map(end => Number(el.getAttribute('aria-value' + end)))];
}"""

# How the pointer meets each handle or grip: the cursor it shows, and
# what a finger on it does to the page ("none": it drags the element
# and the page does not scroll).
_POINTER_JS = """sel => [...document.querySelectorAll(sel)].map(el => {
  const style = getComputedStyle(el);
  return [style.cursor, style.touchAction];
})"""

# Whether a drag across the page selects its text ("none": it does not).
_SELECTS_JS = "getComputedStyle(document.body).userSelect"


@pytest.mark.parametrize("width", [1280, 1600])
def test_the_panes_fill_the_window_side_by_side(browser, harness, width):
    context, page, _ = _open_page(browser, harness, width=width)
    try:
        # No file open: no content pane, nor its tab row, handle and
        # grip.  The chat has what the history panel and the side panel,
        # a fifth of the window each, leave.
        for part in ("#content-tab-area", "#content-tab-bar", "#pane-resizer", _grip("content")):
            assert page.locator(part).is_hidden(), part
        alone = _pane_widths(page, ["sidebar", "chat", "meta"])
        assert alone["sidebar"] == alone["meta"] == round(width / 5)

        # A file opens between the chat and the side panel, in half of
        # what the two panels leave, and they keep their widths.
        _open_file(page)
        both = _pane_widths(page, _DEFAULT_ORDER)
        assert both["sidebar"] == both["meta"] == alone["sidebar"]
        assert abs(both["content"] - both["chat"]) <= 1
        assert both["chat"] > _CHAT_MIN
        # The tab row of the pane is as wide as the pane.
        tabs = _rect(page, "#content-tab-bar")
        area = _rect(page, "#content-tab-area")
        assert (tabs["left"], tabs["right"]) == (area["left"], area["right"])
        assert tabs["bottom"] == pytest.approx(area["top"], abs=1)
        # The side panel stays in use beside the file: the Explorer,
        # still open in it and no tab of the content pane, opens a
        # second file.
        assert page.locator("#meta-app-host #explorer-app").is_visible()
        assert page.locator("#content-tab-list .chat-tab").count() == 1
        _open_file(page, "README.md")
        assert page.locator(_VIEW + ".content-html-frame").is_visible()
        assert page.locator("#content-tab-list .chat-tab").count() == 2
        assert _pane_widths(page, _DEFAULT_ORDER) == both

        # The last file closed, the pane is gone and the chat has its
        # room again.
        for left in (1, 0):
            page.click("#content-tab-list .chat-tab.active .chat-tab-close")
            page.wait_for_function(
                "n => document.querySelectorAll('#content-tab-list .chat-tab').length === n",
                arg=left,
                timeout=15000,
            )
        page.wait_for_selector("body:not(.content-pane-open)", state="attached", timeout=15000)
        _blend_over(page)
        assert page.locator("#content-tab-bar").is_hidden()
        assert _pane_widths(page, ["sidebar", "chat", "meta"]) == alone
    finally:
        context.close()


def test_a_narrow_window_takes_room_from_the_other_panes_not_the_chat(browser, harness):
    context, page, _ = _open_page(browser, harness, width=1000)
    try:
        # Too narrow for a file beside two panels of a fifth of the
        # window: the three give room back, the chat keeps its least
        # width and nothing leaves the window.
        _open_file(page)
        narrow = _pane_widths(page, _DEFAULT_ORDER)
        assert narrow["chat"] == _CHAT_MIN
        assert narrow["content"] >= _CONTENT_MIN
        assert _SIDE_MIN < narrow["sidebar"] == narrow["meta"] < 1000 / 5

        # The panes follow the window as it grows and shrinks.
        _resize_window(page, 1600)
        wide = _pane_widths(page, _DEFAULT_ORDER)
        assert wide["sidebar"] == wide["meta"] == 320
        assert wide["chat"] > _CHAT_MIN
        _resize_window(page, 1000)
        assert _pane_widths(page, _DEFAULT_ORDER) == narrow
    finally:
        context.close()


# The first row of the side panel: that of its Apps section.
_APPS_ROW = "#meta-launcher-section > .meta-section-top > "

# How far right the line of the strip along the top of the window
# reaches: the right edge of the last thing in it but the Apps icon.
_STRIP_LINE_END_JS = """() => Math.max(
  ...[...document.querySelectorAll('#top-strip > :not(#meta-apps-btn)')]
    .map(el => el.getBoundingClientRect().right))"""

# Whether the page keeps the side panel collapsed across reloads.
_COLLAPSED_JS = "localStorage.getItem('kiss-meta-collapsed')"

# How a button is drawn once it has stopped changing: the ground it is
# painted on, the ink of its drawing, its shadow and how a press
# moves it.
_LOOK_JS = """async sel => {
  const button = document.querySelector(sel);
  await Promise.all(button.getAnimations().map(change => change.finished));
  const style = getComputedStyle(button);
  return {
    ground: style.backgroundImage,
    ink: getComputedStyle(button.querySelector('svg')).color,
    shadow: style.boxShadow,
    shift: style.transform,
  };
}"""


def test_the_side_panel_collapses_to_an_apps_icon_that_brings_it_back(browser, harness):
    context, page, _ = _open_page(browser, harness, width=1400)
    try:
        # The composer has stopped asking for the keyboard, which it
        # would take from the button a press below leaves it on.
        _let_the_composer_take_the_keyboard(page)
        # The "_" ends the panel's first row: a square button, with
        # nothing after it.
        alone = _pane_widths(page, ["sidebar", "chat", "meta"])
        handle = _rect(page, "#meta-resizer")["width"]
        under = _rect(page, _APPS_ROW + "#meta-collapse-btn")
        assert under == _rect(page, _APPS_ROW + ":last-child")
        assert under["width"] == under["height"] > 0
        assert page.locator("#meta-apps-btn").is_hidden()

        # No file open: the panel leaves the window with its handle and
        # its grip, and the chat has their room.  The Apps icon, as
        # large as the "_", ends the strip along the top of the window
        # and has the keyboard.
        page.click("#meta-collapse-btn")
        for part in ("#meta-panel", "#meta-resizer", _grip("meta")):
            assert page.locator(part).is_hidden(), part
        freed = alone["meta"] + handle
        chat_alone = {"sidebar": alone["sidebar"], "chat": alone["chat"] + freed}
        assert handle > 0 and _pane_widths(page, ["sidebar", "chat"]) == chat_alone
        assert page.locator("#meta-apps-btn").is_visible()
        icon, strip = _rect(page, "#meta-apps-btn"), _rect(page, "#top-strip")
        assert (icon["width"], icon["height"]) == (under["width"], under["height"])
        assert strip["top"] <= icon["top"] and icon["bottom"] <= strip["bottom"]
        assert 0 <= strip["right"] - icon["right"] < icon["width"]
        assert page.evaluate(_STRIP_LINE_END_JS) <= icon["left"]
        assert page.evaluate("document.activeElement.id") == "meta-apps-btn"

        # The icon is the strip's one button on a filled ground: it
        # is drawn as "New" of the Chats panel is, on the brand's
        # gradient, in the ink read on it and with its shadow, and
        # under the pointer it glows as "New" does.
        looks = []
        for button in ("#new-chat-row", "#meta-apps-btn"):
            at_rest = page.evaluate(_LOOK_JS, button)
            page.hover(button)
            looks.append([at_rest, page.evaluate(_LOOK_JS, button)])
        at_rest, glowing = looks[1]
        assert looks[0] == looks[1] and "gradient" in at_rest["ground"], looks
        assert glowing["shadow"] != at_rest["shadow"] and at_rest["shift"] == "none", looks

        # Pressed it gives way, and the press brings the panel back:
        # every pane is as wide as it was, the icon is gone and the
        # "_" has the keyboard.
        page.mouse.down()
        assert page.evaluate(_LOOK_JS, "#meta-apps-btn")["shift"] != "none"
        page.mouse.up()
        assert _pane_widths(page, ["sidebar", "chat", "meta"]) == alone
        assert page.locator("#meta-apps-btn").is_hidden()
        assert page.evaluate("document.activeElement.id") == "meta-collapse-btn"

        # Two files open, from the Explorer in the panel.  Collapsed,
        # the panel gives its room to the content pane and the chat
        # keeps its width; the icon is there whichever file is in front.
        _open_file(page)
        _open_file(page, "README.md")
        both = _pane_widths(page, _DEFAULT_ORDER)
        tabs = [
            page.locator("#content-tab-list .chat-tab", has_text=name)
            for name in ("feature.txt", "README.md")
        ]
        page.click("#meta-collapse-btn")
        wide = {**both, "content": both["content"] + both["meta"] + handle}
        del wide["meta"]
        for tab in tabs:
            tab.click()
            expect(tab).to_contain_class("active")
            assert _pane_widths(page, ["sidebar", "chat", "content"]) == wide
            assert page.locator("#meta-apps-btn").is_visible()

        # Back, the panel stands beside each file, every pane as wide
        # as before, and the Explorer is still the app open in it.
        page.click("#meta-apps-btn")
        for tab in tabs:
            tab.click()
            expect(tab).to_contain_class("active")
            assert _pane_widths(page, _DEFAULT_ORDER) == both
            assert page.locator("#meta-app-host #explorer-app").is_visible()

        # The panel stays collapsed across a reload, which leaves no
        # file open, and the icon still brings it back.
        page.click("#meta-collapse-btn")
        assert page.evaluate(_COLLAPSED_JS) == "1"
        _reload(page)
        expect(page.locator("#meta-apps-btn")).to_be_visible(timeout=15000)
        assert _pane_widths(page, ["sidebar", "chat"]) == chat_alone
        page.click("#meta-apps-btn")
        assert _pane_widths(page, ["sidebar", "chat", "meta"]) == alone
        assert page.evaluate(_COLLAPSED_JS) is None
    finally:
        context.close()


_PANE_EXPAND = "#content-tab-bar > .kiss-expand-btn"

# The content pane that fills the window, the side panel and the
# panel's handle: the box of each as [left, top, right, bottom, owner],
# *owner* being the one of the three that the element painted in the
# middle of the box belongs to ('' for none of them).
_BESIDE = {"content": "#content-pane", "handle": "#meta-resizer", "meta": "#meta-panel"}
_BESIDE_JS = """parts => Object.fromEntries(Object.entries(parts).map(([name, sel]) => {
  const box = document.querySelector(sel).getBoundingClientRect();
  const at = document.elementFromPoint(
    (box.left + box.right) / 2, (box.top + box.bottom) / 2);
  const owner = at && Object.keys(parts).find(part => at.closest(parts[part])) || '';
  return [name, [box.left, box.top, box.right, box.bottom, owner]];
}))"""


def _fill_window(page, filling: bool) -> None:
    """Press the content pane's expand button: the pane fills the
    window, or gives it back when it does (*filling*: which of the two
    comes of the press)."""
    page.click(_PANE_EXPAND)
    page.wait_for_function(
        "filling => !!document.querySelector('#content-pane.kiss-expanded') === filling",
        arg=filling,
    )
    _blend_over(page)


def _widths_beside(page, order: list[str]) -> dict[str, int]:
    """Check that the content pane fills the window but for what *order*
    names beside it, and return the widths of the parts in *order*.

    *order* lists the parts of ``_BESIDE`` on show, left to right: the
    pane alone, or the pane and the side panel with the panel's handle
    between the two.  Each has a strip of the window of its own, from
    the strip along the top of the window to the window's bottom edge;
    the strips follow each other from the window's left edge to its
    right edge; and what is painted in the middle of each is that part.
    """
    seen = page.evaluate(_BESIDE_JS, _BESIDE)
    top = _rect(page, "#top-strip")["bottom"]
    width, height = page.evaluate("[innerWidth, innerHeight]")
    edge = 0.0
    for name in order:
        left, box_top, right, bottom, owner = seen[name]
        assert (left, box_top, bottom) == pytest.approx((edge, top, height), abs=0.5), seen
        assert owner == name, seen
        edge = right
    assert edge == pytest.approx(width, abs=0.5), seen
    return {name: round(seen[name][2] - seen[name][0]) for name in order}


def _stops_before(page, start: str, count: int) -> list[str]:
    """What the keyboard stops at going back from *start*, *count*
    presses of Shift+Tab: the first class of each control."""
    page.focus(start)
    stops = []
    for _ in range(count):
        page.keyboard.press("Shift+Tab")
        stops.append(page.evaluate("document.activeElement.classList[0] || ''"))
    return stops


def test_the_side_panel_stays_beside_the_content_pane_that_fills_the_window(browser, harness):
    context, page, _ = _open_page(browser, harness, width=1400)
    try:
        _let_the_composer_take_the_keyboard(page)
        _open_file(page)
        rest = _pane_widths(page, _DEFAULT_ORDER)
        handle = round(_rect(page, "#meta-resizer")["width"])
        window = page.evaluate("innerWidth")

        # The pane's own button gives it the window but for the side
        # panel, which keeps its width at the window's end, its handle
        # between the two and its grip away.  The Explorer in the panel
        # is in use there: a file picked in it opens in the pane, which
        # keeps the window.
        _fill_window(page, True)
        both = ["content", "handle", "meta"]
        beside = {"content": window - handle - rest["meta"], "handle": handle, "meta": rest["meta"]}
        assert handle > 0 and _widths_beside(page, both) == beside
        assert page.locator(_grip("meta")).is_hidden()
        _open_file(page, "README.md")
        assert _widths_beside(page, both) == beside

        # The "_" collapses the panel to the Apps icon there too: the
        # pane has the whole window, and the icon brings the panel back
        # beside the pane, which fills the window all the while.
        page.click("#meta-collapse-btn")
        assert _widths_beside(page, ["content"]) == {"content": window}
        for part in ("#meta-panel", "#meta-resizer"):
            assert page.locator(part).is_hidden(), part
        page.click("#meta-apps-btn")
        assert _widths_beside(page, both) == beside
        assert page.locator("#meta-apps-btn").is_hidden()
        assert page.locator("#meta-app-host #explorer-app").is_visible()

        # The handle moves the boundary of the two: the pane gives the
        # room the panel takes, and has that much less among the panes
        # when it gives the window back.
        _drag(page, "#meta-resizer", -40)
        moved = {**beside, "content": beside["content"] - 40, "meta": rest["meta"] + 40}
        assert _widths_beside(page, both) == moved
        _fill_window(page, False)
        after = {**rest, "content": rest["content"] - 40, "meta": moved["meta"]}
        assert _pane_widths(page, _DEFAULT_ORDER) == after
        assert page.locator(_grip("meta")).is_visible()

        # A panel that stands left of the pane is at the window's left
        # end beside the pane that fills the window, its handle on its
        # right, and back in its place afterwards.
        page.locator(_grip("meta")).press("ArrowLeft")
        order = ["sidebar", "chat", "meta", "content"]
        assert _pane_widths(page, order) == after
        # (Going back from the panel's first control the keyboard stops
        # at the panel's grip, then at the handle of the Chats panel.)
        assert _stops_before(page, "#meta-app-back", 2) == ["pane-grip", "pane-handle"]
        _fill_window(page, True)
        assert _widths_beside(page, both[::-1]) == moved
        # The grips, and every handle but the panel's, lie under the
        # pane: they are out of the keyboard's reach as of the
        # pointer's, so that no key moves a pane or sizes one unseen.
        assert not {"pane-grip", "pane-handle"} & set(_stops_before(page, "#meta-app-back", 2))
        page.focus("#meta-collapse-btn")
        page.locator(_grip("chat")).press("ArrowLeft")
        page.locator("#pane-resizer").press("ArrowRight")
        assert _widths_beside(page, both[::-1]) == moved
        _fill_window(page, False)
        assert _pane_widths(page, order) == after

        # What a home indicator covers at the window's lower edge is
        # kept clear once, by the page: the pane ends where the panel
        # beside it does, and there too when it has the window alone.
        _fill_window(page, True)
        context.new_cdp_session(page).send(
            "Emulation.setSafeAreaInsetsOverride", {"insets": {"bottom": 20}}
        )
        foot = page.evaluate("innerHeight") - 20
        page.wait_for_function(
            "foot => document.querySelector('#meta-panel').getBoundingClientRect().bottom === foot",
            arg=foot,
        )
        assert _rect(page, "#content-tab-area")["bottom"] == foot
        page.click("#meta-collapse-btn")
        assert _rect(page, "#content-tab-area")["bottom"] == foot
    finally:
        context.close()


def test_a_window_that_widens_leaves_a_running_chat_at_its_end(browser, tmp_path):
    """A running chat stays at its end in a window that gets wider, and follows what comes.

    On a daemon's own page, whose task runs on a stand-in model and says a paragraph a
    step (``_next_step``).  The side panels take a fifth of the window each, in px the
    page writes when it hears of the window's new size.  The browser lays the window out
    before that, in the columns of the window before: there the chat of a wider window is
    wider than it will be, and where that shortens its transcript, the browser scrolls
    the chat to that bottom.
    """
    lines: queue.Queue[str] = queue.Queue()
    model = StandInModelServer(functools.partial(_next_step, lines))
    try:
        with daemon_window(
            browser, tmp_path / "daemon", [], model_url=model.url, width=1280, height=800
        ) as (page, _sent, received):
            start_task(page, "Describe the fox.")
            try:
                expect(page.locator("#output .task-panel")).to_be_visible(timeout=30000)
                turn_compact_mode_off(page)
                for text in _PARAGRAPHS[:11]:
                    _tell(page, received, lines, text)
                chat = _tell(page, received, lines, _PARAGRAPHS[11])
                assert chat["top"] > 0 and chat["away"] <= 1, chat

                # ``short`` is the narrowest window whose chat wraps the last paragraph as
                # the widest one does; the windows tried on the way leave the chat at its
                # end.
                short = _one_line_width(page)
                assert _resize(page, short - 40)["away"] <= 1
                # 8 px short of that window, the last paragraph takes one more line; in the
                # columns of the window 32 px narrower, the chat is 8 px wider than in the
                # ``short`` window, and the paragraph does not.
                chat = _resize(page, short - 8)
                assert not chat["pill"] and chat["away"] <= 1, chat
                chat = _tell(page, received, lines, "A line after the window widened.")
                assert not chat["pill"] and chat["away"] <= 1, chat
            finally:
                # The task ends before its daemon stops, whatever became of the checks:
                # the model has no step of it open then.
                seen = received_so_far(page, received)
                lines.put("")
                await_frame(page, received, "status", seen, running=False)
    finally:
        # A step that still waits for a line (the task did not get as far as its checks)
        # ends the task.
        lines.put("")
        model.stop()


# A paragraph a little over a line long in a chat 750 px wide, and a task's result of
# eighteen of them: they all take their second line at the same width of the window.
_SHORT_PARAGRAPH = _PARAGRAPH[:102]
_SHORT_PARAGRAPHS = "".join(f"<p>{_SHORT_PARAGRAPH}</p>" for _ in range(18))

# Where the chat rests and how far it can scroll, the height of the last paragraph of the
# result on screen, and whether the page holds the chat for a reader (it switches the
# browser's scroll anchoring on with that lock, setUserScrollLock in main.js).
_RESULT_CHAT_JS = """words => {
  const out = document.getElementById('output');
  const paragraphs = [...out.querySelectorAll('p')].filter(
    p => p.textContent.startsWith(words) && p.getBoundingClientRect().height > 0);
  return {
    top: out.scrollTop,
    max: out.scrollHeight - out.clientHeight,
    held: out.style.overflowAnchor !== 'none',
    last: paragraphs[paragraphs.length - 1].getBoundingClientRect().height,
  };
}"""


def _finish_with_short_paragraphs(_request: dict) -> dict:
    """The stand-in model's answer to every request: the task is over, with its result."""
    return finish_response(_SHORT_PARAGRAPHS)


def _result_chat(page, width: int, height: int) -> dict:
    """Make the window *width* x *height* and return the chat once its width has settled."""
    page.set_viewport_size({"width": width, "height": height})
    page.evaluate(_SETTLED)
    return dict(page.evaluate(_RESULT_CHAT_JS, _SHORT_PARAGRAPH[:20]))


def test_a_window_that_widens_leaves_a_finished_chat_at_its_end(browser, tmp_path):
    """A finished chat that rests at its end stays there in a window that gets wider.

    On a daemon's own page, its panes side by side in every window tried, whose task
    ends at once with a result of eighteen short paragraphs.  The chat that ran it
    rests at the result's end.  In the columns of the window before, where the browser
    lays the wider window out first, every paragraph is on one line and the transcript
    fits the chat, which the browser scrolls to its top; in the window's own columns
    the paragraphs take two lines again.
    """
    model = StandInModelServer(_finish_with_short_paragraphs)
    try:
        with daemon_window(
            browser, tmp_path / "daemon", [], model_url=model.url, width=1280, height=900
        ) as (page, _sent, received):
            seen = received_so_far(page, received)
            start_task(page, "Describe the fox.")
            await_frame(page, received, "status", seen, running=False)
            page.wait_for_function(
                "() => !window._testApi.openTabs().some(tab => tab.isRunning)", timeout=PAGE_MS)

            # ``wide`` is the narrowest window whose chat has a paragraph on one line.
            # The transcript overflows the 900 px window by more than the lines the
            # paragraphs give up there, so the chat is off its top in every window tried.
            one_line = _result_chat(page, 1512, 900)["last"]
            wide, narrow = 1512, 1000
            while wide - narrow > 1:
                middle = (wide + narrow) // 2
                if _result_chat(page, middle, 900)["last"] > one_line:
                    narrow = middle
                else:
                    wide = middle
            chat = _result_chat(page, wide - 40, 900)
            assert chat["last"] > one_line and not chat["held"], chat
            assert chat["top"] == chat["max"] > 18 * one_line, chat

            # A taller window leaves the chat 150 px to scroll, less than the eighteen
            # lines: 32 px wider, in the columns of this window, the transcript fits.
            height = 900 + int(chat["max"]) - 150
            chat = _result_chat(page, wide - 40, height)
            assert chat["top"] == chat["max"] == 150 and not chat["held"], chat
            chat = _result_chat(page, wide - 8, height)
            assert chat["last"] > one_line, chat
            assert chat["top"] == chat["max"] > 0 and not chat["held"], chat
    finally:
        model.stop()


def test_a_handle_moves_one_boundary_and_the_widths_survive_a_reload(browser, harness):
    context, page, _ = _open_page(browser, harness, width=1600)
    try:
        _open_file(page)
        first = _pane_widths(page, _DEFAULT_ORDER)

        # Each handle moves the boundary it stands on: its pane takes
        # from the pane across it (or gives to it) and the other two
        # panes stay as they are.
        _drag(page, "#sidebar-resizer", 60)
        widths = {**first, "sidebar": first["sidebar"] + 60, "chat": first["chat"] - 60}
        assert _pane_widths(page, _DEFAULT_ORDER) == widths
        _drag(page, "#pane-resizer", -40)
        widths = {**widths, "content": widths["content"] + 40, "chat": widths["chat"] - 40}
        assert _pane_widths(page, _DEFAULT_ORDER) == widths
        _drag(page, "#meta-resizer", 50)
        widths = {**widths, "meta": widths["meta"] - 50, "content": widths["content"] + 50}
        assert _pane_widths(page, _DEFAULT_ORDER) == widths
        # A handle stops where the pane across it has no more to give:
        # the chat keeps its least width.  The drag selects no text on
        # its way.
        spare = widths["chat"] - _CHAT_MIN
        assert 0 < spare < 300
        assert page.evaluate(_POINTER_JS, ".pane-handle") == [["col-resize", "none"]] * 3
        x, y = _press(page, "#sidebar-resizer")
        page.mouse.move(x + 300, y, steps=4)
        assert page.evaluate(_SELECTS_JS) == "none"
        page.mouse.up()
        assert page.evaluate(_SELECTS_JS) != "none"
        widths = {**widths, "sidebar": widths["sidebar"] + spare, "chat": _CHAT_MIN}
        assert _pane_widths(page, _DEFAULT_ORDER) == widths

        # Each handle tells its pane's width and how far it can go.
        assert page.evaluate(_SEPARATOR_JS, "#sidebar-resizer") == [
            "separator", "vertical", _SIDE_MIN, widths["sidebar"], widths["sidebar"],
        ]
        assert page.evaluate(_SEPARATOR_JS, "#pane-resizer") == [
            "separator", "vertical", _CONTENT_MIN, widths["content"], widths["content"],
        ]
        assert page.evaluate(_SEPARATOR_JS, "#meta-resizer") == [
            "separator", "vertical", _SIDE_MIN, widths["meta"],
            widths["meta"] + widths["content"] - _CONTENT_MIN,
        ]

        # A smaller window takes room from the panes, not from the chat;
        # the window back, each pane has the width it was given.
        _resize_window(page, 1100)
        small = _pane_widths(page, _DEFAULT_ORDER)
        assert small["chat"] == _CHAT_MIN and small["content"] >= _CONTENT_MIN
        _resize_window(page, 1600)
        assert _pane_widths(page, _DEFAULT_ORDER) == widths

        # The widths are kept: a reload lays the panes out the same.
        kept = [None, *(str(widths[pane]) for pane in ("sidebar", "content", "meta"))]
        assert page.evaluate(_STORED_JS) == kept
        _reload(page)
        _open_file(page)
        assert _pane_widths(page, _DEFAULT_ORDER) == widths

        # A double click on a handle gives its pane its share of the
        # window back.
        for handle in ("#sidebar-resizer", "#pane-resizer", "#meta-resizer"):
            page.dblclick(handle)
        assert _pane_widths(page, _DEFAULT_ORDER) == first
        assert page.evaluate(_STORED_JS) == [None] * 4
    finally:
        context.close()


def test_a_grip_drag_moves_its_pane_and_the_order_survives_a_reload(browser, harness):
    context, page, _ = _open_page(browser, harness, width=1600)
    try:
        _open_file(page)
        first = _pane_widths(page, _DEFAULT_ORDER)

        # The side panel, dragged by its grip, trades places with a
        # pane as the pointer passes that pane's middle: here it is past
        # the middle of the content pane and not of the chat.  The grip
        # shows that it is held, and the drag selects no text.
        assert page.evaluate(_POINTER_JS, ".pane-grip") == [["grab", "none"]] * 4
        _x, y = _press(page, _grip("meta"))
        content = _rect(page, "#content-tab-area")
        page.mouse.move(content["left"] + content["width"] / 4, y, steps=5)
        assert _pane_widths(page, ["sidebar", "chat", "meta", "content"]) == first
        assert page.evaluate(_POINTER_JS, _grip("meta")) == [["grabbing", "none"]]
        assert page.evaluate(_SELECTS_JS) == "none"
        # Let go at the window's left edge, the panel is the first pane.
        # The panes keep their widths, the handles follow them.
        page.mouse.move(20, y, steps=10)
        page.mouse.up()
        assert page.evaluate(_SELECTS_JS) != "none"
        assert page.evaluate("getSelection().toString()") == ""
        moved = ["meta", "sidebar", "chat", "content"]
        assert _pane_widths(page, moved) == first
        assert page.evaluate(_SAID_JS) == "Side panel: place 1 of 4"
        assert page.evaluate(_STORED_JS)[0] == ",".join(moved)

        # Escape gives a drag up: the panes go back, and letting the
        # grip go afterwards moves nothing.
        _x, y = _press(page, _grip("chat"))
        page.mouse.move(1580, y, steps=5)
        assert _pane_widths(page, ["meta", "sidebar", "content", "chat"]) == first
        page.keyboard.press("Escape")
        assert _pane_widths(page, moved) == first
        page.mouse.up()
        assert _pane_widths(page, moved) == first
        assert page.evaluate(_STORED_JS)[0] == ",".join(moved)

        # The order is kept: a reload stands the panes the same way,
        # with and without the content pane.
        _reload(page)
        _open_file(page)
        assert _pane_widths(page, moved) == first
        page.click("#content-tab-list .chat-tab.active .chat-tab-close")
        page.wait_for_selector("body:not(.content-pane-open)", state="attached", timeout=15000)
        _blend_over(page)
        _pane_widths(page, ["meta", "sidebar", "chat"])
        _open_file(page)

        # A pane that moves keeps its width, and so does every other.
        # The history panel gives the chat 200px by its handle.  The
        # content pane had half of what the two panels left before
        # that, and is as wide through a drag that is given up, a move
        # by the keys and its way back, and the double click on a grip
        # that puts the panes back in their first order.
        _drag(page, "#sidebar-resizer", -200)
        sized = {**first, "sidebar": first["sidebar"] - 200, "chat": first["chat"] + 200}
        assert _pane_widths(page, moved) == sized
        _x, y = _press(page, _grip("content"))
        page.mouse.move(20, y, steps=10)
        assert _pane_widths(page, ["content", "meta", "sidebar", "chat"]) == sized
        page.keyboard.press("Escape")
        page.mouse.up()
        assert _pane_widths(page, moved) == sized
        meta = page.locator(_grip("meta"))
        meta.press("ArrowRight")
        assert _pane_widths(page, ["sidebar", "meta", "chat", "content"]) == sized
        meta.press("ArrowLeft")
        assert _pane_widths(page, moved) == sized
        page.dblclick(_grip("sidebar"))
        assert _pane_widths(page, _DEFAULT_ORDER) == sized
        assert page.evaluate(_STORED_JS) == [
            ",".join(_DEFAULT_ORDER), str(sized["sidebar"]), None, None,
        ]
    finally:
        context.close()


# Measures the panes (``_STRIPS_JS``) in every frame the page draws from
# the moment it is on the desktop layout, for a third of a second: longer
# than a drawer takes to slide.  The first measure is taken as the page
# changes its layout, before it has drawn it.  ``window.paneFrames``
# is set to ``{frames}`` once the measures are in, or to ``{error}``
# when one of them throws.
_RECORD_FRAMES_JS = (
    "panes => { const strips = "
    + _STRIPS_JS
    + """;
  window.paneFrames = null;
  const frames = [];
  let end = 0;
  const measure = () => {
    try {
      frames.push(strips(panes));
    } catch (e) {
      window.paneFrames = {error: String(e)};
      return;
    }
    if (performance.now() < end) requestAnimationFrame(measure);
    else window.paneFrames = {frames};
  };
  new MutationObserver((_changes, observer) => {
    if (!document.body.classList.contains('remote-desktop')) return;
    observer.disconnect();
    end = performance.now() + 350;
    measure();
  }).observe(document.body, {attributeFilter: ['class']});
}"""
)

# Whether the history panel and the side panel, drawers in a window
# under 900px, have slid out of it.
_DRAWERS_SHUT_JS = """() => {
  const box = id => document.getElementById(id).getBoundingClientRect();
  return box('sidebar').right < 0.5 && box('meta-panel').left > innerWidth - 0.5;
}"""


def test_a_window_widened_to_the_desktop_layout_has_its_panes_in_place_at_once(browser, harness):
    context, page, _ = _open_page(browser, harness, width=1400)
    try:
        # A file open, and the history panel right of the chat.
        _open_file(page)
        first = _pane_widths(page, _DEFAULT_ORDER)
        page.locator(_grip("sidebar")).press("ArrowRight")
        order = ["chat", "sidebar", "content", "meta"]
        assert _pane_widths(page, order) == first

        # Under 900px the history panel and the side panel are drawers,
        # shut: each has slid out of the window on its side.
        page.set_viewport_size({"width": 899, "height": 900})
        page.wait_for_function(_DRAWERS_SHUT_JS, timeout=15000)

        # The window wide again, they are panes again at once: in every
        # frame, the first one included, each pane has its own strip of
        # the window.  A panel that slid back in as a drawer does would
        # cross the pane on its left on the way.
        page.evaluate(_RECORD_FRAMES_JS, _PANES)
        page.set_viewport_size({"width": 1400, "height": 900})
        page.wait_for_function("window.paneFrames !== null", timeout=15000)
        recorded = page.evaluate("window.paneFrames")
        assert "error" not in recorded, recorded
        frames = recorded["frames"]
        assert len(frames) > 1
        for strips in frames:
            assert _tiled_widths(strips, order, 1400) == first
    finally:
        context.close()


# The content tab on show closes with no press of the mouse, as it
# does when the agent that opened it closes it.
_CLOSE_TAB_JS = (
    "document.querySelector('#content-tab-list .chat-tab.active .chat-tab-close').click()"
)


def test_a_content_pane_that_closes_under_a_drag_ends_the_drag(browser, harness):
    context, page, _ = _open_page(browser, harness, width=1400)
    try:
        # The pane's last tab closes while the mouse holds the pane's
        # handle: the drag ends there with the width it reached.  The
        # mouse, still down, sizes nothing, and the pane opens again as
        # wide as the drag left it.
        _open_file(page)
        first = _pane_widths(page, _DEFAULT_ORDER)
        x, y = _press(page, "#pane-resizer")
        page.mouse.move(x - 40, y, steps=4)
        page.evaluate(_CLOSE_TAB_JS)
        page.wait_for_selector("body:not(.content-pane-open)", state="attached", timeout=15000)
        _blend_over(page)
        assert page.evaluate(_SELECTS_JS) != "none"
        page.mouse.move(x - 200, y, steps=4)
        page.mouse.up()
        alone = _pane_widths(page, ["sidebar", "chat", "meta"])
        assert (alone["sidebar"], alone["meta"]) == (first["sidebar"], first["meta"])
        assert page.evaluate(_STORED_JS) == [None, None, str(first["content"] + 40), None]
        _open_file(page)
        wider = {**first, "chat": first["chat"] - 40, "content": first["content"] + 40}
        assert _pane_widths(page, _DEFAULT_ORDER) == wider

        # The same under the pane's grip, dragged past the chat: the
        # drag is given up, so the pane opens again where it was.
        _x, y = _press(page, _grip("content"))
        page.mouse.move(first["sidebar"] + 50, y, steps=6)
        assert _pane_widths(page, ["sidebar", "content", "chat", "meta"]) == wider
        page.evaluate(_CLOSE_TAB_JS)
        page.wait_for_selector("body:not(.content-pane-open)", state="attached", timeout=15000)
        _blend_over(page)
        assert page.evaluate(_SELECTS_JS) != "none"
        page.mouse.move(10, y, steps=4)
        page.mouse.up()
        assert _pane_widths(page, ["sidebar", "chat", "meta"]) == alone
        assert page.evaluate(_STORED_JS)[0] is None
        _open_file(page)
        assert _pane_widths(page, _DEFAULT_ORDER) == wider
    finally:
        context.close()


def test_the_arrow_keys_move_a_pane_by_its_grip_and_size_it_by_its_handle(browser, harness):
    context, page, _ = _open_page(browser, harness, width=1600)
    try:
        _open_file(page)
        first = _pane_widths(page, _DEFAULT_ORDER)

        # A grip is a button that names its pane and says which keys
        # move it.
        grip = page.locator(_grip("content"))
        assert grip.evaluate("el => el.tagName") == "BUTTON"
        assert grip.get_attribute("aria-label") == "Move editor"
        help_text = page.locator("#" + grip.get_attribute("aria-describedby")).text_content()
        assert "Left or Right arrow" in help_text

        # Each press moves the pane one place and says where it stands.
        grip.press("ArrowLeft")
        assert _pane_widths(page, ["sidebar", "content", "chat", "meta"]) == first
        assert page.evaluate(_SAID_JS) == "Editor: place 2 of 4"
        grip.press("ArrowLeft")
        assert _pane_widths(page, ["content", "sidebar", "chat", "meta"]) == first
        assert page.evaluate(_SAID_JS) == "Editor: place 1 of 4"
        # At the window's edge there is no pane to pass.
        grip.press("ArrowLeft")
        assert _pane_widths(page, ["content", "sidebar", "chat", "meta"]) == first
        grip.press("ArrowRight")
        order = ["sidebar", "content", "chat", "meta"]
        assert _pane_widths(page, order) == first
        assert page.evaluate(_STORED_JS)[0] == ",".join(order)
        # The grip keeps the focus through its moves, for the next press.
        assert grip.evaluate("el => el === document.activeElement")

        # The pane's handle, on its right edge now that the pane stands
        # left of the chat, moves 16px a press: to the right the pane
        # grows and the chat gives the room, to the left it shrinks.
        handle = page.locator("#pane-resizer")
        handle.press("ArrowRight")
        wider = {**first, "content": first["content"] + 16, "chat": first["chat"] - 16}
        assert _pane_widths(page, order) == wider
        assert handle.get_attribute("aria-valuenow") == str(wider["content"])
        handle.press("ArrowLeft")
        handle.press("ArrowLeft")
        narrower = {**first, "content": first["content"] - 16, "chat": first["chat"] + 16}
        assert _pane_widths(page, order) == narrower
        assert page.evaluate(_STORED_JS)[2] == str(narrower["content"])
        assert handle.evaluate("el => el === document.activeElement")
    finally:
        context.close()


# Lists a registered machine whose name is far longer than this
# machine's and measures both drop-downs in the same task (the daemon's
# next `machines` reply repaints the list): how far the right end of
# each drop-down, where its down chevron sits, is from the end of the
# name shown, and the drop-down whose button a click on the name and on
# the chevron lands on.
_CHEVRONS_JS = """() => {
  const strip = document.getElementById('top-strip');
  const machines = document.getElementById('chat-machine');
  window.dispatchEvent(new MessageEvent('message', {data: {
    type: 'machines', checkedAt: 1, machines: [
      {name: machines.options[0].textContent, local: true, status: 'reachable'},
      {name: 'a-machine-with-a-very-long-registered-name-indeed', status: 'reachable'},
    ]}}));
  const measure = id => {
    const wrap = document.getElementById(id + '-wrap');
    const box = wrap.getBoundingClientRect();
    const label = wrap.querySelector('.strip-select-label');
    const text = document.createRange();
    text.selectNodeContents(label);
    // The name ends where its text does, or where the label cuts it.
    const end = Math.min(
      text.getBoundingClientRect().right, label.getBoundingClientRect().right);
    const y = (box.top + box.bottom) / 2;
    const hit = x => {
      const button = document.elementsFromPoint(x, y).find(el => strip.contains(el))
        .closest('.strip-select-btn');
      return button ? button.parentNode.id : '';
    };
    return {gap: box.right - end, hits: [hit((box.left + end) / 2), hit(box.right - 3)]};
  };
  return {listed: machines.options.length,
          machine: measure('chat-machine'), workdir: measure('chat-workdir')};
}"""


def _assert_chevrons_follow_the_names(chevrons: dict) -> None:
    """Check a ``_CHEVRONS_JS`` measurement: each down chevron follows its
    name directly, however long the other entries of the list are, and a
    click on the name or on the chevron lands on the drop-down's button."""
    assert chevrons["listed"] == 2, chevrons
    for which in ("machine", "workdir"):
        assert 0 < chevrons[which]["gap"] <= 16, chevrons
        assert chevrons[which]["hits"] == [f"chat-{which}-wrap"] * 2, chevrons


def test_machine_name_leads_a_breadcrumb_along_the_top_edge_of_the_window(browser, harness):
    context, page, _ = _open_page(browser, harness)
    try:
        page.wait_for_function(
            "document.getElementById('chat-machine').textContent.length > 0",
            timeout=15000,
        )
        # The drop-down's selected entry (its inner_text would be every
        # option, registered machines included), the same daemon-stamped
        # name as the (hidden) status-bar span and as the Machine row of
        # the Task Info line (an unbound tab runs on this daemon).
        name = page.locator("#chat-machine").evaluate(
            "el => el.options[el.selectedIndex].textContent"
        )
        assert name == page.locator("#status-machine").text_content()
        page.wait_for_function(
            "name => document.getElementById('meta-machine').textContent === name",
            arg=name,
            timeout=15000,
        )
        style = page.evaluate(
            """() => {
              const el = document.querySelector('#chat-machine-wrap .strip-select-label');
              const cs = getComputedStyle(el);
              const probe = document.createElement('span');
              probe.style.color = 'var(--fg)';
              document.body.appendChild(probe);
              const fg = getComputedStyle(probe).color;
              probe.remove();
              return {shown: el.textContent, color: cs.color, fg, weight: cs.fontWeight};
            }"""
        )
        # A breadcrumb, not a banner: the name in the body colour (no
        # green) at the medium weight.
        assert style["shown"] == name
        assert style["color"] == style["fg"]
        assert style["weight"] == "500"
        # The strip ("machine > directory") lies along the top edge of
        # the window, as wide as the window, and the composer ends at
        # the window's lower edge.  The strip's line stands in its
        # middle: the app's icon (the page's own favicon, loaded) leads
        # it, the machine name right after it, left of the ">", and the
        # directory right of it.
        strip = _rect(page, "#top-strip")
        width, height = page.evaluate("[innerWidth, innerHeight]")
        assert [strip["left"], strip["right"], strip["top"]] == [0, width, 0]
        assert _rect(page, "#input-area")["bottom"] == pytest.approx(height, abs=1)
        assert page.evaluate(
            """() => {
              const icon = document.getElementById('top-strip-icon');
              const favicon = document.querySelector('link[rel="icon"][type="image/png"]');
              return icon.complete && icon.naturalWidth > 0 && icon.src === favicon.href;
            }"""
        )
        icon = _rect(page, "#top-strip-icon")
        line = page.evaluate(
            """() => {
              const parts = [...document.getElementById('top-strip').children]
                .map(el => el.getBoundingClientRect()).filter(box => box.width > 0);
              return [parts[0].left, parts[parts.length - 1].right];
            }"""
        )
        assert line[0] == pytest.approx(icon["left"], abs=0.5)
        assert sum(line) / 2 == pytest.approx(width / 2, abs=1)
        assert icon["width"] == pytest.approx(icon["height"], abs=0.5)
        machine = _rect(page, "#chat-machine-wrap .strip-select-btn")
        assert icon["right"] < machine["left"] <= icon["right"] + 8
        sep = _rect(page, "#top-strip-sep")
        workdir = _rect(page, "#chat-workdir-wrap .strip-select-btn")
        assert page.locator("#top-strip-sep").inner_text() == ">"
        assert machine["right"] <= sep["left"] + 1 <= workdir["left"]
        assert page.locator("#chat-workdir").input_value() == str(harness.work_dir)
        _assert_chevrons_follow_the_names(page.evaluate(_CHEVRONS_JS))
        # With a file open the strip stays where it is, over the chat
        # and over the pane: the pane's column begins where it ends.
        _open_file(page)
        assert _rect(page, "#top-strip") == strip
        assert _rect(page, _grip("content"))["top"] == pytest.approx(strip["bottom"], abs=1)
    finally:
        context.close()


# The border on *side* ("Top" or "Bottom") of an element: width, style, colour.
_BORDER_JS = """([sel, side]) => {
  const cs = getComputedStyle(document.querySelector(sel));
  return ['Width', 'Style', 'Color'].map(part => cs['border' + side + part]);
}"""

# The children of #app that are on screen in the chat's column at the
# height of the content pane's tab row, each by its id or first class.
_BESIDE_CONTENT_TABS_JS = """() => {
  const row = document.getElementById('content-tab-bar').getBoundingClientRect();
  const chat = document.getElementById('output').getBoundingClientRect();
  return [...document.querySelectorAll('#app > *')].filter(el => {
    const box = el.getBoundingClientRect();
    return box.width > 0 && box.height > 0
      && box.left < chat.right && box.right > chat.left
      && box.top < row.bottom && box.bottom > row.top;
  }).map(el => el.id || el.classList[0]);
}"""


def test_strip_is_parted_from_the_panes_by_the_same_hairline_as_the_tab_rows(browser, harness):
    """The strip ends with the 1px border every other boundary of the
    page uses, the one the content pane's tab row ends in.  With a file
    open nothing of the strip stands beside that tab row: the chat's
    first row has the row's height, and the transcript starts where the
    row ends."""
    context, page, _ = _open_page(browser, harness)
    try:
        page.wait_for_function(
            "document.getElementById('chat-machine').textContent.length > 0",
            timeout=15000,
        )
        border = page.evaluate(_BORDER_JS, ["#top-strip", "Bottom"])
        assert border[0] == "1px" and border[1] == "solid"
        # The chat alone: the hairline is the only thing between the
        # names and the panes under them.
        strip = _rect(page, "#top-strip")
        machine = _rect(page, "#chat-machine-wrap .strip-select-btn")
        assert machine["bottom"] == pytest.approx(strip["bottom"] - 1, abs=0.5)
        assert _rect(page, _grip("chat"))["top"] == pytest.approx(strip["bottom"], abs=1)

        _open_file(page)
        assert page.evaluate(_BORDER_JS, ["#content-tab-bar", "Bottom"]) == border
        # The chat's first row begins and ends with the tab row beside
        # it, under the row of the grips.  It holds the button that
        # makes the chat fill the window and no name (the chat's own
        # tab row would stand there too; a chat without sub-agents
        # shows none).
        tabs = _rect(page, "#content-tab-bar")
        assert _rect(page, _grip("chat"))["bottom"] == pytest.approx(tabs["top"], abs=1)
        assert _rect(page, "#output")["top"] == pytest.approx(tabs["bottom"], abs=1)
        assert page.evaluate(_BESIDE_CONTENT_TABS_JS) == ["kiss-expand-btn"]
        # The machine drop-down holds one pick (no list box) and its
        # button shows this machine's name on one line that still
        # ellipsizes: the strip is as tall as it was without the file.
        assert _rect(page, "#top-strip") == strip
        select = page.evaluate(
            """() => {
              const el = document.getElementById('chat-machine');
              const shown = el.parentNode.querySelector('.strip-select-label');
              const cs = getComputedStyle(shown);
              return {tag: el.tagName, multiple: el.multiple, size: el.size,
                      value: el.value,
                      label: el.options[el.selectedIndex].text,
                      shown: shown.textContent,
                      whiteSpace: cs.whiteSpace, overflow: cs.textOverflow};
            }"""
        )
        assert select["tag"] == "SELECT"
        assert not select["multiple"] and select["size"] <= 1
        assert select["value"] == "" and select["label"].strip()
        assert select["shown"] == select["label"]
        assert select["whiteSpace"] == "nowrap"
        assert select["overflow"] == "ellipsis"
    finally:
        context.close()
