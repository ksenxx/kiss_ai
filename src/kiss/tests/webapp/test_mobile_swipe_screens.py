# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (module fixtures imported from
#   kiss.tests.server.test_explorer_scm_commands /
#   kiss.tests.webapp.test_workspace_sections are re-exported
#   for pytest by name)
"""The phone layout's four screens, stepped through by swiping.

Below the desktop breakpoint the remote page's four side-by-side panes
are four screens in the same order, each a card that fills the window
(how a card follows the finger: test_mobile_cards.py): the chats, the
chat, the open file (a content tab in place of the chat) and the task
info.  A horizontal touch swipe moves one screen in the finger's
direction and skips the file screen while no file is open.
A drag that scrolled something sideways, a two-finger drag, a vertical
drag, a short one, a slow one that ends short of the middle of the
screen, or a selecting drag, one in the composer, or one that began on
an open panel (the settings), is not a swipe; the same drag beside the
panel is one.

The file screen's tab bar lists the open files, terminals and browser
pages and nothing else, also when there is only one (an app of the Apps
grid has no tab: it opens in the task info, in the place of the grid,
and a file picked in its Explorer is a tab of the file screen).  A
swipe right from the file screen goes back to the chat that was on
screen before it (its machine in the strip along the top, its task in
the transcript), whichever chat the tab was opened from.  Stop and
"Save chat", which stay on the file screen, act on that same chat.

The swipes are real touch sequences dispatched through the Chrome
DevTools protocol (``Input.dispatchTouchEvent``), so Chromium produces
the same touch events and native scrolling a finger would.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import functools
import http.server
import os
import threading
import time
from pathlib import Path

import pytest
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from kiss.agents.sorcar import machines as mach
from kiss.agents.sorcar import persistence, web_stealth
from kiss.server.browser_tab import BrowserTabService, _mouse_params
from kiss.tests.remote_daemon import start_remote_daemon
from kiss.tests.server.test_explorer_scm_commands import (
    harness,  # noqa: F401  (module fixture used by param name)
)
from kiss.tests.webapp.test_content_tab_editing import _dismiss_toasts
from kiss.tests.webapp.test_phone_machine_dropdown import _open_phone_page
from kiss.tests.webapp.test_workspace_sections import (
    _explorer_row,
    _open_page,
    _open_page_mobile,
    _show_view,
    browser,  # noqa: F401  (module fixture used by param name)
)

# The screen on view, read the way a user sees it: an open drawer, else
# the active tab of the tab strip.
_SCREEN_JS = """() => {
  if (document.getElementById('sidebar').classList.contains('open')) return 'chats';
  if (document.getElementById('meta-panel').classList.contains('open')) return 'info';
  return document.querySelector('#tab-list .chat-tab.active.content-tab')
    ? 'file' : 'chat';
}"""

# A finger on the chat transcript / content view: mid-screen, clear of
# the tab strip above and the composer below.
_Y = 400
_LEFT_X = 60
_RIGHT_X = 330


def _screen(page) -> str:
    return str(page.evaluate(_SCREEN_JS))


def _touch_session(page):
    """A CDP session with touch emulation on, for dispatching fingers."""
    cdp = page.context.new_cdp_session(page)
    cdp.send("Emulation.setTouchEmulationEnabled", {"enabled": True})
    return cdp


def _points(points: list[tuple[float, float]]) -> list[dict]:
    return [{"x": x, "y": y} for x, y in points]


def _drag(cdp, start: tuple[float, float], end: tuple[float, float],
          steps: int = 6, between=None) -> None:
    """One finger pressed at *start*, moved in *steps* to *end*, lifted.
    *between* runs after the moves and before the lift."""
    cdp.send("Input.dispatchTouchEvent",
             {"type": "touchStart", "touchPoints": _points([start])})
    for i in range(1, steps + 1):
        x = start[0] + (end[0] - start[0]) * i / steps
        y = start[1] + (end[1] - start[1]) * i / steps
        cdp.send("Input.dispatchTouchEvent",
                 {"type": "touchMove", "touchPoints": _points([(x, y)])})
    if between is not None:
        between()
    cdp.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})


# mobileSwipe.js ignores a finger that was down longer than this (a
# press-and-drag).
_SWIPE_MAX_MS = 1500

# Records, next to the detector's own listeners, how long the page saw
# the last finger down: the detector's clock, not the test's.  It starts
# on the window, before the detector's document listener, and stops on
# the document after it, so it never reads less than the detector.
_FINGER_CLOCK_JS = """() => {
  if (window.__fingerDownMs !== undefined) return;
  window.__fingerDownMs = 0;
  let at = 0;
  const opts = {capture: true, passive: true};
  window.addEventListener('touchstart', () => { at = Date.now(); }, opts);
  document.addEventListener('touchend', () => {
    window.__fingerDownMs = Date.now() - at;
  }, opts);
}"""

# Resolves, once the clock above has the lifted finger (it is reset to
# null before each drag), to that finger's time down and the screen
# then on view (``%s``: the screen function).  A finger on a rendered
# preview never reaches this document (the iframe's own detector posts
# the swipe), so after a second the time down stays null.  A swipe
# between the chat and the file changes the screen only once the cover
# card is in (``#card-cover.turning``): the screen is read after that,
# or after five seconds (a cover that never gets in fails the test that
# reads the screen, not the run).
_LIFTED_JS = """new Promise(resolve => {
  const until = Date.now() + 1000;
  const waiting = () =>
    (window.__fingerDownMs === null && Date.now() < until) ||
    (document.querySelector('#card-cover.turning') &&
     Date.now() < until + 4000);
  const read = () => waiting()
    ? setTimeout(read, 10) : resolve([window.__fingerDownMs, (%s)()]);
  read();
})"""

# Records in ``window.__cardsMoved`` the id of every card a finger
# moves: main.js marks the card that follows a finger `card-dragged`.
_WATCH_CARDS_JS = """() => {
  window.__cardsMoved = [];
  new MutationObserver(records => records.forEach(r => {
    if (r.target.classList.contains('card-dragged')) {
      window.__cardsMoved.push(r.target.id);
    }
  })).observe(document.body,
              {attributes: true, attributeFilter: ['class'], subtree: true});
}"""


def _quick_drag(cdp, start: tuple[float, float], end: tuple[float, float],
                steps: int = 6, between=None) -> None:
    """:func:`_drag`, again when the detector may have ignored the
    finger as too slow: every touch event is a CDP round trip, and on a
    loaded machine the whole finger can take longer than a swipe may,
    which the detector rightly ignores.  *between* is :func:`_drag`'s.

    The page clock never reads less than the detector's, so a time
    under the limit is one the detector accepted.  At the limit or over
    it may still have taken the swipe: the clock also counts what the
    swipe does before the clock stops (turning the screen, a few ms).
    So the screen decides: the finger is dragged again only when the
    screen did not change, never after a drag the detector took (that
    would swipe twice).  The detector turns the screen in the same
    touchend dispatch, before the clock stops, or starts the cover
    card that changes it, so the two are read together once the clock
    has the finger and no cover is on its way in.  A finger this
    document never saw (on a preview) is not judged."""
    before = cdp.send("Runtime.evaluate", {
        "expression": f"({_FINGER_CLOCK_JS})(), ({_SCREEN_JS})()",
        "returnByValue": True,
    })["result"]["value"]
    down = 0
    for _ in range(5):
        cdp.send("Runtime.evaluate", {"expression": "window.__fingerDownMs = null"})
        _drag(cdp, start, end, steps, between)
        down, screen = cdp.send("Runtime.evaluate", {
            "expression": _LIFTED_JS % _SCREEN_JS,
            "awaitPromise": True, "returnByValue": True,
        })["result"]["value"]
        if down is None or down < _SWIPE_MAX_MS or screen != before:
            return
    raise AssertionError(f"the finger took {down} ms, never a swipe's time")


def _rest() -> None:
    """Hold the finger still before it lifts, so that it lifts without
    speed and the browser starts no fling.

    A finger that lifts at speed starts one even where nothing scrolls.
    Chromium on macOS and Linux ends it at once; its headless Windows
    build never does, and takes the next touch for the one that stops
    the fling: that touch's tap is no click.  No phone runs that build
    (the phone layout is for a phone's user agent), so a swipe that a
    tap follows rests; to the page's detector it is the same swipe."""
    time.sleep(0.2)


def _swipe_left(cdp, y: float = _Y, rest: bool = False) -> None:
    """The finger moves right to left: the next screen.  *rest*: it
    stops before it lifts (:func:`_rest`), for a tap to follow."""
    _quick_drag(cdp, (_RIGHT_X, y), (_LEFT_X, y), between=_rest if rest else None)


def _swipe_right(cdp, y: float = _Y, rest: bool = False) -> None:
    """The finger moves left to right: the previous screen.  *rest*: it
    stops before it lifts (:func:`_rest`), for a tap to follow."""
    _quick_drag(cdp, (_LEFT_X, y), (_RIGHT_X, y), between=_rest if rest else None)


# What a page shows that did not turn to the screen a test waits for:
# the screen on view, how long the document saw the last finger down
# (null: it never heard that finger lift), the cards a finger left in
# mid-drag, the tabs and the notices.
_STUCK_JS = f"""() => ({{
  screen: ({_SCREEN_JS})(),
  fingerDownMs: window.__fingerDownMs,
  dragged: [...document.querySelectorAll('.card-dragged')].map(el => el.id),
  tabs: [...document.querySelectorAll('#tab-list .chat-tab')].map(t => t.textContent.trim()),
  notices: [...document.querySelectorAll('.kiss-notification')].map(n => n.textContent.trim()),
}})"""


def _wait_screen(page, screen: str) -> None:
    try:
        page.wait_for_function(
            "s => (" + _SCREEN_JS + ")() === s", arg=screen, timeout=10000,
        )
    except PlaywrightTimeoutError:
        raise AssertionError(
            f"the screen never became {screen!r}: {page.evaluate(_STUCK_JS)}"
        ) from None
    # Let the drawer transition settle before the next finger.
    page.wait_for_timeout(400)


def _settled_screen(page) -> str:
    page.wait_for_timeout(400)
    return _screen(page)


_VIEW = "#content-tab-area .content-tab-view:not([style*='display: none']) "


def _press_app_tile(page, tile_id: str) -> None:
    """Press a tile of the Apps grid inside the task-info drawer, opening
    the drawer and bringing the grid back first (the back button of an
    app that is open in its place)."""
    if _screen(page) != "info":
        page.click("#meta-drawer-btn")
        _wait_screen(page, "info")
    _show_view(page, "launcher")
    page.click(f"#{tile_id}")


def _open_file_from_drawer(page, name: str, shown: bool = True) -> None:
    """Open the Explorer in the drawer and pick the file *name* there:
    the drawer closes and the file's tab is on screen.  The Explorer
    has no tab of its own; it stays the open app of the drawer.

    *shown*: wait until the file is drawn, by its editor, the plain
    viewer or its preview.
    """
    if _screen(page) != "info":
        page.click("#meta-drawer-btn")
        _wait_screen(page, "info")
    _show_view(page, "explorer")
    page.wait_for_selector(".explorer-row.is-file", timeout=15000)
    _explorer_row(page, name).click()
    _wait_screen(page, "file")
    if shown:
        page.wait_for_selector(
            _VIEW + ".monaco-editor, " + _VIEW + ".content-code-fallback, "
            + _VIEW + ".content-html-frame",
            timeout=30000,
        )


def _open_mobile(browser, harness):
    context, page, _ = _open_page_mobile(browser, harness)
    try:
        _dismiss_toasts(page)
        return context, page, _touch_session(page)
    except BaseException:
        context.close()
        raise


def _redraw_under_the_finger(page) -> None:
    """The chat redraws: what the finger went down on leaves the document."""
    page.evaluate("document.getElementById('welcome').remove()")
    _rest()


def test_a_swipe_goes_on_when_the_page_redraws_what_is_under_the_finger(browser, harness):
    """The browser sends the rest of a touch whose target left the
    document to that target alone: the swipe still turns the card, and
    no card stays where the finger left it."""
    context, page, cdp = _open_mobile(browser, harness)
    try:
        assert page.evaluate(
            f"document.elementFromPoint({_RIGHT_X}, {_Y}).closest('#welcome') !== null"
        )
        _drag(cdp, (_RIGHT_X, _Y), (_LEFT_X, _Y),
              between=functools.partial(_redraw_under_the_finger, page))
        _wait_screen(page, "info")
        assert page.locator(".card-dragged").count() == 0
    finally:
        context.close()


def test_without_a_file_the_swipes_step_chats_chat_info(browser, harness):
    context, page, cdp = _open_mobile(browser, harness)
    try:
        assert _screen(page) == "chat"
        _swipe_right(cdp)
        _wait_screen(page, "chats")
        # The first screen: nothing further to the left.
        _swipe_right(cdp)
        assert _settled_screen(page) == "chats"
        _swipe_left(cdp)
        _wait_screen(page, "chat")
        # No file is open: the file screen is skipped on the way out...
        _swipe_left(cdp)
        _wait_screen(page, "info")
        # ...the last screen stops the finger...
        _swipe_left(cdp)
        assert _settled_screen(page) == "info"
        # ...and is skipped on the way back.
        _swipe_right(cdp)
        _wait_screen(page, "chat")
        # The drawer buttons and the swipes agree on the screen: a drawer
        # opened by its button is left by the same swipe.
        page.click("#meta-drawer-btn")
        _wait_screen(page, "info")
        _swipe_right(cdp)
        _wait_screen(page, "chat")
        page.click("#menu-btn")
        _wait_screen(page, "chats")
        _swipe_left(cdp)
        _wait_screen(page, "chat")
    finally:
        context.close()


def test_an_open_file_is_the_third_screen(browser, harness):
    context, page, cdp = _open_mobile(browser, harness)
    try:
        _open_file_from_drawer(page, "feature.txt")
        _swipe_left(cdp)
        _wait_screen(page, "info")
        # The Explorer the file was picked in is still the app open in
        # the task info: its window shows there, not the Apps grid.
        assert page.locator("#meta-app-host #explorer-app").is_visible()
        assert not page.locator("#meta-launcher").is_visible()
        _swipe_right(cdp)
        _wait_screen(page, "file")
        assert page.locator("#content-tab-area").is_visible()
        _swipe_right(cdp)
        _wait_screen(page, "chat")
        assert page.locator("#output").is_visible()
        # The file is still open, so it is the next screen again.
        _swipe_left(cdp)
        _wait_screen(page, "file")
        # Chats, chat, file, info: the whole way across and back.
        _swipe_right(cdp)
        _wait_screen(page, "chat")
        _swipe_right(cdp)
        _wait_screen(page, "chats")
        _swipe_left(cdp)
        _wait_screen(page, "chat")
        _swipe_left(cdp)
        _wait_screen(page, "file")
        _swipe_left(cdp)
        _wait_screen(page, "info")
        _swipe_right(cdp)
        _wait_screen(page, "file")
        # The chats drawer opened over the file screen leaves to the chat
        # screen (the screens keep their order).
        page.click("#menu-btn")
        _wait_screen(page, "chats")
        _swipe_left(cdp)
        _wait_screen(page, "chat")
        # A second file: the file screen shows the one viewed last, and
        # once that one is closed, the file that is still open.
        _open_file_from_drawer(page, "README.md")
        _swipe_right(cdp)
        _wait_screen(page, "chat")
        _swipe_left(cdp)
        _wait_screen(page, "file")
        assert "README.md" in page.locator(
            "#tab-list .chat-tab.active.content-tab"
        ).inner_text()
        page.click("#tab-list .chat-tab.active.content-tab .chat-tab-close")
        page.wait_for_function(
            "document.querySelectorAll('#tab-list .chat-tab.content-tab').length === 1",
            timeout=10000,
        )
        if _screen(page) != "chat":
            _swipe_right(cdp)
            _wait_screen(page, "chat")
        _swipe_left(cdp)
        _wait_screen(page, "file")
        assert "feature.txt" in page.locator(
            "#tab-list .chat-tab.active.content-tab"
        ).inner_text()
    finally:
        context.close()


def test_mobile_chat_hides_editor_tabs_without_closing_them(browser, harness):
    """Editor tabs belong to the file screen, not the phone's chat screen."""
    context, page, cdp = _open_mobile(browser, harness)
    try:
        _open_file_from_drawer(page, "feature.txt")
        _open_file_from_drawer(page, "README.md")
        files = page.locator("#tab-list .content-tab")
        file_ids = files.evaluate_all("els => els.map(el => el.dataset.tabId)")
        assert len(file_ids) == 2

        _swipe_right(cdp)
        _wait_screen(page, "chat")
        assert page.locator("#output").is_visible()
        assert page.locator("#task-input").is_visible()
        assert files.count() == 0
        # A lone chat needs no strip, including no empty editor-tab row.
        assert not page.locator("#tab-bar").is_visible()
        assert not page.locator("#content-tab-bar").is_visible()

        # Desktop still shows the retained files on its separate editor row.
        page.set_viewport_size({"width": 900, "height": 844})
        page.wait_for_selector("body.remote-desktop", state="attached")
        desktop_files = page.locator("#content-tab-list .content-tab")
        assert desktop_files.evaluate_all(
            "els => els.map(el => el.dataset.tabId)"
        ) == file_ids
        assert page.locator("#content-tab-bar").is_visible()
        assert files.count() == 0

        # Crossing back to mobile must not leak that row into the chat.
        page.set_viewport_size({"width": 899, "height": 844})
        page.wait_for_selector("body.remote-desktop", state="detached")
        assert files.count() == 0
        assert not page.locator("#tab-bar").is_visible()
        page.set_viewport_size({"width": 390, "height": 844})
        _swipe_left(cdp)
        _wait_screen(page, "file")
        assert files.evaluate_all(
            "els => els.map(el => el.dataset.tabId)"
        ) == file_ids
        assert page.locator("#tab-bar").is_visible()
        assert page.locator("#content-tab-area").is_visible()
        assert "README.md" in page.locator(
            "#tab-list .content-tab.active"
        ).inner_text()

        # Both files remain selectable and closable on the editor screen.
        feature = files.filter(has_text="feature.txt")
        feature.click()
        assert "feature.txt" in page.locator(
            "#tab-list .content-tab.active"
        ).inner_text()
        feature.locator(".chat-tab-close").click()
        _wait_screen(page, "file")
        assert files.count() == 1
        assert "README.md" in files.inner_text()
        files.locator(".chat-tab-close").click()
        _wait_screen(page, "chat")
        assert not page.locator("#tab-bar").is_visible()
        # No file remains: the next swipe skips the editor screen.
        _swipe_left(cdp)
        _wait_screen(page, "info")
    finally:
        context.close()


def test_drags_that_are_not_swipes_keep_the_screen(browser, harness):
    context, page, cdp = _open_mobile(browser, harness)
    try:
        assert _screen(page) == "chat"
        # Mostly vertical: scrolling the transcript.
        _drag(cdp, (_LEFT_X, 300), (_RIGHT_X, 520))
        assert _settled_screen(page) == "chat"
        # Too short to be a swipe.
        _drag(cdp, (_LEFT_X, _Y), (_LEFT_X + 40, _Y))
        assert _settled_screen(page) == "chat"
        # Too slow, and lifted short of the middle of the screen: a
        # press-and-drag, not a swipe.
        _drag(cdp, (_LEFT_X, _Y), (_LEFT_X + 150, _Y),
              between=lambda: page.wait_for_timeout(1700))
        assert _settled_screen(page) == "chat"
        # Two fingers from the start (a pinch).
        cdp.send("Input.dispatchTouchEvent", {
            "type": "touchStart",
            "touchPoints": _points([(_LEFT_X, _Y), (_LEFT_X, _Y + 80)]),
        })
        cdp.send("Input.dispatchTouchEvent", {
            "type": "touchMove",
            "touchPoints": _points([(_RIGHT_X, _Y), (_RIGHT_X, _Y + 80)]),
        })
        cdp.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
        assert _settled_screen(page) == "chat"
        # A second finger joining a one-finger drag, then both lifting.
        cdp.send("Input.dispatchTouchEvent", {
            "type": "touchStart", "touchPoints": _points([(_LEFT_X, _Y)]),
        })
        cdp.send("Input.dispatchTouchEvent", {
            "type": "touchStart",
            "touchPoints": _points([(_LEFT_X, _Y), (_LEFT_X, _Y + 80)]),
        })
        cdp.send("Input.dispatchTouchEvent", {
            "type": "touchMove",
            "touchPoints": _points([(_RIGHT_X, _Y), (_RIGHT_X, _Y + 80)]),
        })
        cdp.send("Input.dispatchTouchEvent", {
            "type": "touchEnd", "touchPoints": _points([(_RIGHT_X, _Y + 80)]),
        })
        cdp.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
        assert _settled_screen(page) == "chat"
        # A cancelled touch (the system took the finger).
        cdp.send("Input.dispatchTouchEvent", {
            "type": "touchStart", "touchPoints": _points([(_LEFT_X, _Y)]),
        })
        cdp.send("Input.dispatchTouchEvent", {
            "type": "touchMove", "touchPoints": _points([(_RIGHT_X, _Y)]),
        })
        cdp.send("Input.dispatchTouchEvent", {"type": "touchCancel", "touchPoints": []})
        assert _settled_screen(page) == "chat"
        # Dragging across the composer: its own swipes (accepting a
        # suggestion, cycling the prompt history).
        box = page.locator("#task-input").bounding_box()
        assert box is not None
        y = box["y"] + box["height"] / 2
        _drag(cdp, (box["x"] + 10, y), (box["x"] + box["width"] - 10, y))
        assert _settled_screen(page) == "chat"
        # A drag that made a text selection (long-press, then drag the
        # handle) selects; it does not swipe.
        page.evaluate(
            """() => {
              const p = document.createElement('p');
              p.id = 'swipe-probe-text';
              p.textContent = 'some words to select';
              document.getElementById('output').appendChild(p);
            }"""
        )
        _drag(
            cdp, (_RIGHT_X, _Y), (_LEFT_X, _Y),
            between=lambda: page.evaluate(
                "() => document.getSelection().selectAllChildren("
                "document.getElementById('swipe-probe-text'))"
            ),
        )
        assert _settled_screen(page) == "chat"
        page.evaluate("() => document.getSelection().removeAllRanges()")
        # The same drag with no selection made is a swipe.
        _swipe_left(cdp)
        _wait_screen(page, "info")
        _swipe_right(cdp)
        _wait_screen(page, "chat")
        # The open settings panel keeps the gesture: the finger is on
        # it (a row of the chat pane, at its top).  Settings
        # is a row of the chats screen and leaves that screen for its
        # panel on the chat screen.
        _swipe_right(cdp)
        _wait_screen(page, "chats")
        page.click("#settings-row")
        page.wait_for_selector("#settings-panel.open", timeout=10000)
        _wait_screen(page, "chat")
        _swipe_right(cdp, y=300)
        assert _settled_screen(page) == "chat"
        assert page.locator("#settings-panel.open").count() == 1
        # The same swipe beside the panel, on the transcript under it,
        # is a swipe: the panel covers nothing.
        panel = page.locator("#settings-panel").bounding_box()
        chat = page.locator("#output").bounding_box()
        assert panel is not None and chat is not None
        assert panel["y"] < 300 < panel["y"] + panel["height"] <= chat["y"], (panel, chat)
        _swipe_right(cdp, y=chat["y"] + chat["height"] / 2)
        _wait_screen(page, "chats")
    finally:
        context.close()


def test_a_sideways_scroll_is_not_a_swipe(browser, harness):
    """A wide transcript block (a long code line) scrolls under the
    finger; the swipe detector leaves the screen alone, and a drag on a
    Monaco editor that scrolled its long line does the same."""
    # One line somewhat wider than a 390px editor: a single drag scrolls
    # it to its end.
    (harness.work_dir / "wide.txt").write_text("x" * 60 + "\n" + "short\n")
    context, page, cdp = _open_mobile(browser, harness)
    try:
        page.evaluate(
            """() => {
              const box = document.createElement('div');
              box.id = 'swipe-probe-scroller';
              box.style.cssText =
                'overflow-x: auto; width: 300px; height: 120px;'
                + ' touch-action: pan-x;';
              const wide = document.createElement('div');
              wide.style.cssText = 'width: 1500px; height: 100px';
              box.appendChild(wide);
              // At the top of the transcript, clear of the composer.
              const out = document.getElementById('output');
              out.insertBefore(box, out.firstChild);
            }"""
        )
        page.evaluate(_WATCH_CARDS_JS)
        box = page.locator("#swipe-probe-scroller").bounding_box()
        assert box is not None
        y = box["y"] + box["height"] / 2
        _drag(cdp, (box["x"] + 250, y), (box["x"] + 20, y), steps=12)
        assert page.evaluate(
            "document.getElementById('swipe-probe-scroller').scrollLeft"
        ) > 0
        assert _settled_screen(page) == "chat"
        # The finger scrolled the block and nothing else: no card came
        # along with it, not even for a moment.
        assert page.evaluate("window.__cardsMoved") == []
        # The block scrolled to its end no longer moves: the next drag on
        # it IS a swipe, and the next card follows that finger.
        page.evaluate(
            "() => { const b = document.getElementById('swipe-probe-scroller');"
            " b.scrollLeft = b.scrollWidth; }"
        )
        _quick_drag(cdp, (box["x"] + 250, y), (box["x"] + 20, y), steps=12)
        _wait_screen(page, "info")
        assert set(page.evaluate("window.__cardsMoved")) == {"meta-panel"}
        _swipe_right(cdp)
        _wait_screen(page, "chat")

        _open_file_from_drawer(page, "wide.txt")
        editor = page.locator(_VIEW + ".monaco-editor")
        if editor.count() == 0:
            pytest.skip("Monaco did not load (no CDN); the plain fallback "
                        "is a scroller the first half already covered")
        page.wait_for_function(
            "() => { const s = document.querySelector("
            "'#content-tab-area .monaco-editor .monaco-scrollable-element');"
            " return s && s.scrollWidth > 0; }",
            timeout=15000,
        )
        line = page.locator(_VIEW + ".monaco-editor .view-line").first
        line.wait_for(timeout=15000)
        lbox = line.bounding_box()
        assert lbox is not None
        y = lbox["y"] + lbox["height"] / 2
        before = page.evaluate(
            "document.querySelector('#content-tab-area .monaco-editor')"
            ".getBoundingClientRect().left"
        )
        page.wait_for_timeout(600)
        page.evaluate("window.__cardsMoved = []")
        # A right-to-left drag scrolls the long line under the finger
        # (to its end: the line is a little wider than the editor)...
        _drag(cdp, (before + 300, y), (before + 60, y), steps=12)
        page.wait_for_function(
            "() => { const lines = document.querySelector("
            "'#content-tab-area .monaco-editor .lines-content');"
            " return lines && lines.getBoundingClientRect().left < "
            + str(before) + " - 50; }",
            timeout=5000,
        )
        # ...so the screen stays, and no card moved with the finger...
        assert _settled_screen(page) == "file"
        assert page.evaluate("window.__cardsMoved") == []
        # ...and with the editor at its end the same drag moves nothing:
        # it is a swipe.  Few steps: Monaco spends ~100ms on every
        # synthetic touchmove, and a swipe must finish within 1.5s.
        _quick_drag(cdp, (before + 300, y), (before + 60, y), steps=4)
        _wait_screen(page, "info")
    finally:
        context.close()


# The box that scrolls a row of tabs sideways and the row it is in, as
# [left, top, right, bottom] boxes, the row's hairline and how far the
# tabs have scrolled.
_TAB_ROW_JS = """sel => {
  const box = el => {
    const r = el.getBoundingClientRect();
    return [r.left, r.top, r.right, r.bottom];
  };
  const list = document.querySelector(sel);
  const row = list.parentElement;
  return {
    list: box(list), row: box(row), scrolled: list.scrollLeft,
    hairline: parseFloat(getComputedStyle(row).borderBottomWidth),
  };
}"""

# How tall a finger needs the box it scrolls (main.css --tab-touch-h).
_FINGER = 44

_DELIVER_JS = "data => window.dispatchEvent(new MessageEvent('message', {data}))"


def _finger_scrolls_tabs(page, cdp, sel: str, x: float, y: float) -> bool:
    """Whether a finger that goes down at (*x*, *y*) and moves 150px to
    the left scrolls the tabs of the row *sel*, which it finds at their
    start, and moves no card."""
    page.evaluate(
        "sel => { document.querySelector(sel).scrollLeft = 0; window.__cardsMoved = []; }", sel,
    )
    _drag(cdp, (x, y), (x - 150, y), steps=10)
    page.wait_for_timeout(500)
    scrolled = page.evaluate(_TAB_ROW_JS, sel)["scrolled"]
    return bool(scrolled > 0 and page.evaluate("window.__cardsMoved") == [])


def test_a_finger_scrolls_the_tabs_from_anywhere_in_their_row(browser, harness):
    """On a phone or tablet the box that scrolls a row of tabs is as
    tall as a finger needs, not as a tab.  On the phone it reaches from
    the strip along the screen's top to the row's hairline, on the chat
    screen and on the file screen: a finger that goes down on its first or last
    pixel rows, at its end, or right beside the button that lies
    against it on the file screen, the "x" of the file's pane (Chromium
    gives that button the touch), scrolls the tabs and turns no card.
    Neither screen shows a button that would make it fill the window.
    In a tablet's wide window the row of the chat's tabs and the row of
    the content pane's are each such a box from top to hairline."""
    context, page, _, _ = _open_phone_page(browser, harness)
    try:
        page.wait_for_selector("#input-drawer-btn", state="visible", timeout=30000)
        page.wait_for_function("document.body.classList.contains('remote-mobile')")
        _dismiss_toasts(page)
        cdp = _touch_session(page)
        page.evaluate(_WATCH_CARDS_JS)
        chat = page.evaluate("() => window._testApi.getActiveTabId()")
        page.evaluate(_DELIVER_JS, {
            "type": "status", "running": True, "tabId": chat, "startTs": 1700000000000,
            "taskId": "parent",
        })
        for n in range(8):
            page.evaluate(_DELIVER_JS, {
                "type": "openSubagentTab", "tab_id": f"{chat}__sub{n}", "parent_tab_id": chat,
                "description": f"child number {n}", "task_id": f"sub{n}", "isSubagentTab": True,
            })
        # The row of the chat's tabs has opened (main.js: openTabStrip).
        page.wait_for_function("() => !document.getElementById('tab-bar').getAnimations().length")
        for screen in ("chat", "file"):
            if screen == "file":
                for n in range(8):
                    page.evaluate(_DELIVER_JS, {
                        "type": "fileContent", "name": f"file-number-{n}.txt",
                        "path": f"/ws/file-number-{n}.txt", "content": "text\n",
                    })
            _wait_screen(page, screen)
            seen = page.evaluate(_TAB_ROW_JS, "#tab-list")
            left, top, right, bottom = seen["list"]
            strip_end = page.evaluate(
                "() => document.getElementById('top-strip').getBoundingClientRect().bottom")
            assert top == strip_end > 0 and bottom - top >= _FINGER, (seen, strip_end)
            assert bottom == pytest.approx(seen["row"][3] - seen["hairline"], abs=0.5), seen
            fills = page.locator(":is(#app, #content-tab-bar) > .kiss-expand-btn:visible")
            assert fills.count() == 0
            # The row's end: its lowest rows on the chat screen; on the
            # file screen right beside the pane's "x", which lies at the
            # row's right, the gap between two buttons (4px) from where
            # the tabs end.
            end = (right - 3, bottom - 3)
            if screen == "file":
                near = page.locator("#content-tab-bar > .content-pane-close").bounding_box()
                assert near["x"] == pytest.approx(right + 4, abs=0.5), (near, seen)
                end = (right - 3, top + 5)
            for x, y in ((right - 60, top + 2), (right - 60, bottom - 2), end):
                assert _finger_scrolls_tabs(page, cdp, "#tab-list", x, y), (screen, x, y)
            assert _screen(page) == screen

        page.set_viewport_size({"width": 1180, "height": 820})
        page.wait_for_selector("body.remote-desktop #content-tab-list .chat-tab.active")
        page.wait_for_selector("#tab-bar", state="visible")
        for sel in ("#tab-list", "#content-tab-list"):
            seen = page.evaluate(_TAB_ROW_JS, sel)
            left, top, right, bottom = seen["list"]
            assert bottom - top >= _FINGER, seen
            ends = [seen["row"][1], seen["row"][3] - seen["hairline"]]
            assert [top, bottom] == pytest.approx(ends, abs=1), seen
            assert _finger_scrolls_tabs(page, cdp, sel, right - 60, bottom - 2), sel
    finally:
        context.close()


def test_a_diff_tab_is_a_file_screen_and_swipes_like_one(browser, harness):
    """A file of the commit graph opens as a Monaco diff editor (two
    code editors in one tab): the tab is the file screen, swiping works
    with it open, and keeps working from the other screens while it
    stays open in the background."""
    context, page, cdp = _open_mobile(browser, harness)
    try:
        page.click("#meta-drawer-btn")
        _wait_screen(page, "info")
        _show_view(page, "scm")
        page.wait_for_selector("#scm-graph .scm-commit.is-worktree", timeout=15000)
        page.locator("#scm-graph .scm-commit.is-worktree").click()
        # A modified file: the working tree against HEAD.
        modified = page.locator(
            "#scm-graph .scm-commit.is-worktree"
        ).locator("xpath=..").locator(
            ".scm-commit-files .scm-row[data-scm-status='M']"
        )
        modified.first.wait_for(timeout=15000)
        modified.first.click()
        _wait_screen(page, "file")
        page.wait_for_selector(
            _VIEW + ".monaco-diff-editor, " + _VIEW + ".content-code-fallback",
            timeout=30000,
        )
        page.wait_for_timeout(600)
        _swipe_left(cdp)
        _wait_screen(page, "info")
        _swipe_right(cdp)
        _wait_screen(page, "file")
        _swipe_right(cdp)
        _wait_screen(page, "chat")
        # The diff tab stays open behind the chat and still lets the
        # chats drawer open.
        _swipe_right(cdp)
        _wait_screen(page, "chats")
        _swipe_left(cdp)
        _wait_screen(page, "chat")
        _swipe_left(cdp)
        _wait_screen(page, "file")
    finally:
        context.close()


def test_desktop_layout_ignores_swipes(browser, harness):
    """The desktop remote page shows all four panes side by side: there
    are no screens to swipe between."""
    context, page, _ = _open_page(browser, harness)
    try:
        cdp = _touch_session(page)
        assert page.evaluate("document.body.classList.contains('remote-desktop')")
        # The history pane is docked open; the task-info panel is docked
        # and never carries the drawer's `open`.
        page.wait_for_selector("#sidebar.open", state="attached", timeout=10000)
        _swipe_left(cdp)
        _swipe_left(cdp)
        page.wait_for_timeout(400)
        assert page.locator("#sidebar.open").count() == 1
        assert not page.evaluate(
            "document.getElementById('meta-panel').classList.contains('open')"
        )
        # No card moved, and none covers the panes.
        assert page.locator(".card-dragged").count() == 0
        assert not page.locator("#card-cover").is_visible()
    finally:
        context.close()


# ---- The file screen's own tab bar, and the way back to the chat ------
#
# These tests leave chats open in the daemon's tab registry (a later
# page adopts them), so they come last in the module.


@pytest.fixture(scope="module")
def box(harness):
    """A second daemon, registered as the machine ``box``, with one chat."""
    daemon = start_remote_daemon(
        Path(harness.tmpdir) / "box-home", password="pw-box",
        seed=[{"chat_id": "box-chat", "task": "Box task", "result": "done"}],
    )
    try:
        mach.save_machines([])
        mach.add_and_introduce("box", daemon.url, "pw-box")
        yield daemon
    finally:
        try:
            daemon.stop()
        finally:
            mach.save_machines([])


# A page 3000px wide: red up to x = 100, green beyond.  Its top third is
# a strip that scrolls sideways on its own, over the same two colours.
_BAND = "width:3000px;background:linear-gradient(90deg,#f00 100px,#0c0 100px)"
_BAND_PAGE = (
    "<!doctype html><html><head><title>Bands</title></head><body style='margin:0'>"
    "<div style='position:absolute;left:0;top:0;width:100vw;height:33vh;overflow-x:auto'>"
    f"<div style='height:100%;{_BAND}'></div></div>"
    f"<div style='height:100vh;{_BAND}'></div></body></html>"
).encode()
# How far down the page the strip and the document under it are touched
# and looked at, as fractions of the page's height.
_STRIP_DOWN = 0.15
_DOCUMENT_DOWN = 0.75

# A page to look at closely, at ``/sharp``: lines half a CSS pixel wide,
# black and white in turn, in the 200x100 CSS px at its top left, and a
# button (100..300 x 200..260) that turns the page green.
_SHARP_PAGE = (
    b"<!doctype html><html><head><title>Sharp</title></head><body style='margin:0'>"
    b"<div style='position:absolute;left:0;top:0;width:200px;height:100px;"
    b"background:repeating-linear-gradient(90deg,#000 0 0.5px,#fff 0.5px 1px)'></div>"
    b"<button style='position:absolute;left:100px;top:200px;width:200px;height:60px'"
    b" onclick=\"document.body.style.background='#0c0'\">Press</button></body></html>"
)

# The colour the streamed picture shows near its left edge, the fraction
# *down* of the way down: red while what is drawn there stands at its
# left edge, green once it is scrolled 100px or more sideways ('' before
# the first frame).
_BAND_JS = """(down) => {
  const img = document.querySelector('.browser-screen img.browser-frame');
  if (!img || !img.naturalWidth) return '';
  const canvas = document.createElement('canvas');
  canvas.width = img.naturalWidth;
  canvas.height = img.naturalHeight;
  const g = canvas.getContext('2d');
  g.drawImage(img, 0, 0);
  const y = Math.round(img.naturalHeight * down);
  const [red, green] = g.getImageData(20, y, 1, 1).data;
  return red > green ? 'red' : 'green';
}"""


def _wait_band(page, down: float, colour: str) -> None:
    """Wait until the streamed picture shows *colour* at its left edge, *down* of the way down."""
    page.wait_for_function(
        f"([down, colour]) => ({_BAND_JS})(down) === colour", arg=[down, colour], timeout=60000,
    )


def _stays_on_the_page(page) -> bool:
    """Whether the browser tab is still on screen after a drag, once
    the swipe can no longer be waiting for the daemon's word on it (the
    view waits TOUCH_ANSWER_MS, 600 ms, for a late answer)."""
    page.wait_for_timeout(800)
    return _settled_screen(page) == "file"


class _BandPage(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802 - http.server API
        body = _SHARP_PAGE if self.path == "/sharp" else _BAND_PAGE
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        pass


@pytest.fixture
def band_page(harness):
    """The daemon's own browser, headless, opening on the band page (the URL of that page)."""
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _BandPage)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    saved = {k: os.environ.get(k) for k in ("KISS_HEADLESS", "KISS_BROWSER_HOME")}
    os.environ["KISS_HEADLESS"] = "1"
    os.environ["KISS_BROWSER_HOME"] = f"http://127.0.0.1:{httpd.server_address[1]}/"
    try:
        yield os.environ["KISS_BROWSER_HOME"]
        # The browser goes before the display it draws on.  It exits with
        # its last tab; the service stays, for the next test's browser.
        service = harness.server._agent_server.browser_tabs
        for opened in service.open_events():
            service.close(opened["tab_id"])
        deadline = time.monotonic() + 30
        while service._context is not None and time.monotonic() < deadline:
            time.sleep(0.05)
        assert service._context is None, "the browser did not close with its last tab"
        if service._loop is not None:
            # The teardown forgets the context first and ends the browser
            # after, under the launch lock: the lock is free once it has.
            asyncio.run_coroutine_threadsafe(
                _launch_lock_free(service), service._loop
            ).result(timeout=30)
        web_stealth.stop_virtual_display()
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        httpd.shutdown()
        httpd.server_close()


async def _launch_lock_free(service: BrowserTabService) -> None:
    """Return once no lifecycle step of *service* (a teardown) holds its launch lock."""
    async with service._launch_lock:
        pass


def _bar(page) -> list[str] | None:
    """The labels on the tab bar, or None while the bar is hidden."""
    if not page.locator("#tab-bar").is_visible():
        return None
    labels: list[str] = page.locator("#tab-list .chat-tab .chat-tab-label").all_inner_texts()
    return labels


# What the hint of the browser tab's address field needs in its font,
# and the room the field has for it: a longer hint is cut.
_HINT_ROOM_JS = """() => {
  const field = document.querySelector('.browser-url');
  const style = getComputedStyle(field);
  const pen = document.createElement('canvas').getContext('2d');
  pen.font = [style.fontStyle, style.fontWeight, style.fontSize, style.fontFamily].join(' ');
  const edges = parseFloat(style.paddingLeft) + parseFloat(style.paddingRight);
  return {needs: pen.measureText(field.placeholder).width, has: field.clientWidth - edges};
}"""


def _seed_chat(harness, chat_id: str, task: str) -> None:
    """A finished one-task chat in the harness daemon's history."""
    task_id, _ = persistence._add_task(
        task, chat_id, {"work_dir": str(harness.work_dir)},
    )
    persistence._save_task_result("done", task_id=task_id)


def _pick_chat(page, cdp, chat_id: str, task: str, machine: str = "") -> None:
    """Swipe to the Chats screen and pick *chat_id*: its task is on the
    chat screen, over a strip that names *machine* ('' = this one)."""
    _swipe_right(cdp)
    _wait_screen(page, "chats")
    page.locator(
        f"#history-list .history-chat-group[data-chat-id='{chat_id}']"
        " .history-chat-header"
    ).click(timeout=30000)
    _wait_screen(page, "chat")
    page.wait_for_function(
        "m => document.getElementById('chat-machine').value === m",
        arg=machine, timeout=30000,
    )
    page.wait_for_selector("#remote-chat-loader", state="detached", timeout=30000)
    assert _chat_on_screen(page)[1] == task


def _chat_on_screen(page) -> tuple[str, str]:
    """The chat screen as the user reads it: the machine the strip along
    the top names and the task the transcript opens with."""
    shown = page.locator("#chat-machine-wrap .strip-select-label")
    assert shown.is_visible()
    machine = shown.inner_text()
    task = page.locator("#output .task-panel .task-panel-text").first.inner_text()
    return machine, task


def test_a_lone_file_or_terminal_has_its_bar_and_swipes_back_to_the_chat_left(
    browser, harness, box,
):
    """One file, then one terminal: the file screen's bar holds that one
    tab.  A swipe right, or closing the tab, goes back to the chat the
    file screen was swiped to from, on its machine, not to the chat the
    tab was opened from."""
    _seed_chat(harness, "local-chat", "Local task")
    context, page, cdp = _open_mobile(browser, harness)
    try:
        _pick_chat(page, cdp, "local-chat", "Local task")
        local = _chat_on_screen(page)[0]
        _open_file_from_drawer(page, "feature.txt")
        assert _bar(page) == ["feature.txt"]
        _press_app_tile(page, "terminal-btn")
        page.wait_for_selector(_VIEW + ".terminal-view", timeout=30000)
        assert _bar(page) == ["feature.txt", "Terminal"]
        page.click("#tab-list .chat-tab:not(.active) .chat-tab-close")
        assert _bar(page) == ["Terminal"]
        # Back on the chat the terminal was opened from: no bar for a
        # lone chat.  A draft keeps that chat open behind the next one.
        _swipe_right(cdp)
        _wait_screen(page, "chat")
        assert _bar(page) is None
        assert _chat_on_screen(page) == (local, "Local task")
        page.fill("#task-input", "a draft keeps this chat open")
        _pick_chat(page, cdp, "box-chat", "Box task", machine="box")
        # The terminal of the local chat, looked at from the chat on box...
        _swipe_left(cdp)
        _wait_screen(page, "file")
        assert _bar(page) == ["Terminal"]
        # ...and the swipe back returns to that chat, on box.
        _swipe_right(cdp)
        _wait_screen(page, "chat")
        assert _chat_on_screen(page) == ("box", "Box task")
        # So does closing the terminal from its bar.
        _swipe_left(cdp)
        _wait_screen(page, "file")
        page.click("#tab-list .chat-tab.active .chat-tab-close")
        _wait_screen(page, "chat")
        assert _bar(page) is None
        assert _chat_on_screen(page) == ("box", "Box task")
    finally:
        context.close()


def test_a_lone_browser_tab_has_its_bar_and_swipes_back_from_its_page(
    browser, harness, band_page,
):
    """The daemon's browser streamed into a tab is alone on the file
    screen and still has its bar.  A swipe right on the streamed page
    goes back to the chat swiped from while what is under the finger
    (the document, or a strip of it that scrolls on its own) stands at
    its left edge; scrolled sideways, the finger scrolls it back.  The
    hint of its address field is whole in the room the bar leaves it."""
    _seed_chat(harness, "alpha-chat", "Alpha task")
    _seed_chat(harness, "beta-chat", "Beta task")
    context, page, cdp = _open_mobile(browser, harness)
    try:
        _pick_chat(page, cdp, "alpha-chat", "Alpha task")
        page.fill("#task-input", "a draft keeps this chat open")
        _pick_chat(page, cdp, "beta-chat", "Beta task")
        _press_app_tile(page, "browser-btn")
        _wait_screen(page, "file")
        _wait_band(page, _DOCUMENT_DOWN, "red")
        bar = _bar(page)
        assert bar is not None and len(bar) == 1
        hint = page.evaluate(_HINT_ROOM_JS)
        assert 0 < hint["needs"] <= hint["has"], hint
        box = page.locator(".browser-screen").bounding_box()
        assert box is not None
        for down in (_DOCUMENT_DOWN, _STRIP_DOWN):
            y = box["y"] + box["height"] * down
            # From its left edge a swipe right leaves for the chat.
            _swipe_right(cdp, y=y)
            _wait_screen(page, "chat")
            assert _chat_on_screen(page)[1] == "Beta task"
            _swipe_left(cdp)
            _wait_screen(page, "file")
            # Leftwards the finger scrolls what is under it and stays...
            _drag(cdp, (_RIGHT_X, y), (_RIGHT_X - 200, y))
            _wait_band(page, down, "green")
            assert _stays_on_the_page(page)
            # ...and rightwards it scrolls that back to its left edge.
            _drag(cdp, (_LEFT_X, y), (_RIGHT_X, y))
            _wait_band(page, down, "red")
            assert _stays_on_the_page(page)
        # From there the next swipe right leaves for the chat again.
        _swipe_right(cdp, y=y)
        _wait_screen(page, "chat")
        assert _chat_on_screen(page)[1] == "Beta task"
    finally:
        context.close()


def _active_tab(page) -> str:
    return str(page.evaluate("window._testApi.getActiveTabId()"))


# Notes each tab the daemon has replayed a chat into.  The page hands
# every frame of the daemon to its app as a "message" event on the
# window (transport.js); this listens after the app, so a tab is noted
# once the app has taken its replay.
_NOTE_REPLAYS_JS = """() => {
  window.__replayedTabs = new Set();
  window.addEventListener('message', (event) => {
    const frame = event.data;
    if (frame && frame.type === 'task_events') window.__replayedTabs.add(frame.tabId);
  });
}"""


def _announce_run(harness, page, tab_id: str) -> None:
    """The daemon announces a task running in *tab_id*, and the page has
    heard it.  (A task needs a model to run; the announcement is the
    daemon's own ``status`` broadcast.)

    The daemon's answer to the pick that opened the chat in the tab
    goes first (``_NOTE_REPLAYS_JS`` notes it): it tells the tab that
    nothing runs there, then sends the chat's transcript.  On a loaded
    machine that answer takes seconds, and a run announced ahead of it
    is over when it lands."""
    page.wait_for_function(
        "id => window.__replayedTabs.has(id)", arg=tab_id, timeout=30000,
    )
    harness.server._printer.broadcast(
        {"type": "status", "running": True, "tabId": tab_id},
    )
    page.wait_for_function(
        "id => window._testApi.openTabs().some(t => t.id === id && t.isRunning)",
        arg=tab_id, timeout=15000,
    )


def test_stop_and_save_chat_on_the_file_screen_act_on_the_chat_swiped_from(
    browser, harness,
):
    """A file opened from one chat and looked at from another: Stop and
    "Save chat" on the file screen act on the chat the screen was swiped
    to from, the one a swipe right returns to, and not on the chat the
    file was opened from."""
    _seed_chat(harness, "owner-chat", "Owner task")
    _seed_chat(harness, "visitor-chat", "Visitor task")
    context, page, sent = _open_page_mobile(browser, harness)
    _dismiss_toasts(page)
    cdp = _touch_session(page)
    stop = page.locator("#stop-btn")
    try:
        # Before the picks, whose answers _announce_run waits for.
        page.evaluate(_NOTE_REPLAYS_JS)
        _pick_chat(page, cdp, "owner-chat", "Owner task")
        owner = _active_tab(page)
        _open_file_from_drawer(page, "feature.txt")
        _swipe_right(cdp)
        _wait_screen(page, "chat")
        page.fill("#task-input", "a draft keeps this chat open")
        _pick_chat(page, cdp, "visitor-chat", "Visitor task")
        visitor = _active_tab(page)
        assert visitor != owner
        # The owner's file, looked at from the visitor chat while only
        # the owner's task runs: there is nothing here to stop.
        _announce_run(harness, page, owner)
        _swipe_left(cdp)
        _wait_screen(page, "file")
        assert _bar(page) == ["feature.txt"]
        assert not stop.is_visible()
        # The visitor's task starts: Stop shows, and stops that task.
        _announce_run(harness, page, visitor)
        stop.wait_for(state="visible", timeout=15000)
        assert _screen(page) == "file"
        stop.click()
        # The daemon answers that nothing runs in the tab it was asked
        # to stop, and the button goes with that tab's run.
        stop.wait_for(state="hidden", timeout=15000)
        assert [f["tabId"] for f in sent if f.get("type") == "stop"] == [visitor]
        # "Save chat" brings the visitor chat back and saves its page.
        assert _screen(page) == "file"
        page.click("#more-btn")
        page.click("#share-btn")
        _wait_screen(page, "chat")
        assert _chat_on_screen(page)[1] == "Visitor task"
        page.locator("#output").get_by_text("Chat page saved to").wait_for(timeout=30000)
        reports = Path(harness.work_dir) / "reports"
        saved = sorted(p.name for p in reports.glob("chat-*.html"))
        assert saved == ["chat-visitor-task-visitor-chat.html"]
        assert "Visitor task" in (reports / saved[0]).read_text()
    finally:
        context.close()


def test_a_swipe_that_begins_on_a_row_menu_closes_it_with_the_drawer(browser, harness):
    """The "…" menu of a chat hangs from its row in the Chats drawer.  A
    finger that lands on the menu dismisses nothing, so a swipe from
    there turns to the chat screen with the menu still open: the menu
    closes with the drawer instead of staying open out of sight."""
    _seed_chat(harness, "menu-chat", "Menu task")
    context, page, cdp = _open_mobile(browser, harness)
    try:
        _swipe_right(cdp)
        _wait_screen(page, "chats")
        header = page.locator(
            "#history-list .history-chat-group[data-chat-id='menu-chat'] .history-chat-header"
        )
        header.locator(":scope > .sidebar-item-more").click(timeout=30000)
        menu = header.locator(":scope > .sidebar-item-actions")
        menu.wait_for(state="visible")
        box = menu.bounding_box()
        assert box is not None
        # From the menu's last line (when the chat's last task ran) to
        # the left.
        start = (box["x"] + box["width"] - 10, box["y"] + box["height"] - 10)
        _quick_drag(cdp, start, (start[0] - 250, start[1]))
        _wait_screen(page, "chat")
        assert not menu.evaluate("menu => menu.matches(':popover-open')")
    finally:
        context.close()


# ---- A press on the streamed page while its picture changes size -------

_MEDIA = Path(__file__).resolve().parents[2] / "webapp" / "media"

# The page the daemon's browser shows: one button, which stays where it
# is when the page is resized, and counts its clicks.
_BUTTON_PAGE = (
    "<body style='margin:0'><button style='position:fixed;left:310px;top:20px;"
    "width:20px;height:20px;padding:0' onclick='window.hits++'></button>"
    "<script>window.hits = 0</script></body>"
)

# The browser tab's view (browserTab.js) where the page mounts it, under
# the page's stylesheet, with a screen of 640x480: `sent` is what the
# view sends to the daemon.
_VIEWER_PAGE = (
    "<body style='margin:0'><div id='content-tab-area' style='width:640px'>"
    "<div class='content-tab-view browser-tab-view'></div></div></body>"
)
_MOUNT_VIEW_JS = """() => {
  window.sent = [];
  window.view = BrowserTabView.create('browser__1', {send: msg => window.sent.push(msg)});
  document.querySelector('.browser-tab-view').appendChild(window.view.el);
  const bar = window.view.el.querySelector('.browser-toolbar');
  document.getElementById('content-tab-area').style.height = 480 + bar.offsetHeight + 'px';
}"""

# *frames* arrive and, before the image has loaded any of them, the
# mouse is pressed and released at (*x*, *y*) of the screen: the mouse
# events the view forwards to the daemon.
_FRAMES_THEN_PRESS_JS = """([frames, x, y]) => {
  const screen = document.querySelector('.browser-screen');
  const box = screen.getBoundingClientRect();
  window.sent.length = 0;
  for (const frame of frames) window.view.frame(frame);
  for (const [type, buttons] of [['pointerdown', 1], ['pointerup', 0]]) {
    screen.dispatchEvent(new PointerEvent(type, {
      pointerType: 'mouse', clientX: box.left + x, clientY: box.top + y,
      button: 0, buttons, bubbles: true, cancelable: true,
    }));
  }
  return window.sent.filter(msg => msg.type === 'browserInput').map(msg => msg.event);
}"""


def _wait_picture(page, width: int) -> None:
    """Wait until the streamed picture is that of the frame *width* pixels wide."""
    page.wait_for_function(
        "width => { const img = document.querySelector('.browser-screen img.browser-frame');"
        " return img.complete && img.naturalWidth === width; }",
        arg=width, timeout=30000,
    )


def test_a_press_while_resized_frames_load_lands_where_the_picture_shows_it(browser):
    """The streamed picture is the last frame the image has loaded, and a
    pointer is mapped to the page through that frame: its picture's size
    and its page's size.  A press that comes while the image is still
    loading frames of the resized page lands on what the picture on
    screen shows under it, not where that point of a frame not shown yet
    would be; once the image shows the last frame, a press is mapped
    through that one.  The forwarded events are replayed on the page the
    frames are pictures of, the way the daemon replays them."""
    with contextlib.ExitStack() as pages:
        remote = browser.new_page(viewport={"width": 640, "height": 480})
        pages.callback(remote.close)
        viewer = browser.new_page()
        pages.callback(viewer.close)
        remote.set_content(_BUTTON_PAGE)
        frames = []
        for width, height in ((640, 480), (1280, 960), (960, 720)):
            remote.set_viewport_size({"width": width, "height": height})
            data = base64.b64encode(remote.screenshot(type="jpeg")).decode()
            frames.append({"data": data, "width": width, "height": height})
        cdp = remote.context.new_cdp_session(remote)
        viewer.set_content(_VIEWER_PAGE)
        viewer.add_style_tag(path=str(_MEDIA / "main.css"))
        viewer.add_script_tag(path=str(_MEDIA / "browserTab.js"))
        viewer.evaluate(_MOUNT_VIEW_JS)
        box = viewer.locator(".browser-screen").bounding_box()
        assert box is not None and (box["width"], box["height"]) == (640, 480)
        viewer.evaluate("frame => window.view.frame(frame)", frames[0])
        _wait_picture(viewer, 640)
        # The page was resized twice and a frame of each size arrives.
        # The picture is still the first frame's, the page at its first
        # size: the button is at (320, 30) of the screen.
        events = viewer.evaluate(_FRAMES_THEN_PRESS_JS, [frames[1:], 320, 30])
        for event in events:
            cdp.send("Input.dispatchMouseEvent", _mouse_params(event))
        assert remote.evaluate("window.hits") == 1, events
        # The picture of the last frame: 960 page pixels across the 640
        # of the screen, the button at two thirds of (320, 30).
        _wait_picture(viewer, 960)
        events = viewer.evaluate(_FRAMES_THEN_PRESS_JS, [[], 320 * 2 / 3, 20])
        for event in events:
            cdp.send("Input.dispatchMouseEvent", _mouse_params(event))
        assert remote.evaluate("window.hits") == 2, events


# ---- The streamed picture on a screen of two device pixels per CSS pixel ----

# The streamed picture as its screen shows it: its pixels per CSS pixel
# of that screen, how far apart neighbouring pixels of the sharp page's
# hairlines are in it (0 to 255), and what the page shows near its
# bottom left (null before the first frame).
_PICTURE_JS = """() => {
  const img = document.querySelector('.browser-screen img.browser-frame');
  if (!img || !img.naturalWidth) return null;
  const canvas = document.createElement('canvas');
  canvas.width = img.naturalWidth;
  canvas.height = img.naturalHeight;
  const g = canvas.getContext('2d');
  g.drawImage(img, 0, 0);
  const line = g.getImageData(0, 20, 100, 1).data;
  let apart = 0;
  for (let i = 0; i < 99; i++) apart += Math.abs(line[4 * i] - line[4 * i + 4]);
  const [red, green, blue] = g.getImageData(20, img.naturalHeight - 20, 1, 1).data;
  return {
    scale: img.naturalWidth / img.closest('.browser-screen').clientWidth,
    apart: apart / 99,
    ground: blue > 200 ? 'white' : green > red ? 'green' : 'other',
  };
}"""


# From now on, keep in ``window.pictures`` each picture the tab shows:
# its pixels across and down, and the CSS size of the screen showing it.
_WATCH_PICTURES_JS = """() => {
  const img = document.querySelector('.browser-screen img.browser-frame');
  const screen = img.closest('.browser-screen');
  window.pictures = [];
  img.addEventListener('load', () => window.pictures.push(
    [img.naturalWidth, img.naturalHeight, screen.clientWidth, screen.clientHeight]));
}"""


def _wait_shown(page, shown: str) -> None:
    """Wait until the streamed picture ``p`` (:data:`_PICTURE_JS`) passes the JS test *shown*."""
    page.wait_for_function(
        f"(() => {{ const p = ({_PICTURE_JS})(); return p !== null && ({shown}); }})()",
        timeout=60000,
    )


def test_the_streamed_picture_has_the_pixels_of_the_screen_that_shows_it(
    browser, harness, band_page,
):
    """The Browser tab's picture has one pixel per device pixel of the
    screen that shows it.  On a screen of one device pixel per CSS pixel
    that is the page's size in CSS pixels, as it always was, and lines
    half a CSS pixel wide run into a grey.  On a screen of two, the
    window narrower (a browser under DevTools' emulation tells a page of
    a new scale only with a new size; a scale that changes alone is
    ``browserTabView.test.js``'s), the page reports the scale with its
    size: the picture has twice the pixels each way and shows every
    line, and a press on it still lands on the button under the pointer.

    Each way: Google Chrome 158 on a Mac sent, as the first picture of
    the view of 948x1644 pixels, one of the view before it got that
    size, 948x1394 (30 Nov 2026, 5 of 13 runs).  The tab showed it as
    the whole page for 70 ms, and a press in that time went to another
    point of the page (the last step here failed in 3 runs of 21)."""
    context, page, sent = _open_page(browser, harness)
    try:
        _dismiss_toasts(page)
        page.click("#browser-btn")
        page.fill(".browser-url", band_page + "sharp")
        page.press(".browser-url", "Enter")
        _wait_shown(page, "p.scale === 1 && p.ground === 'white'")
        assert page.evaluate(_PICTURE_JS)["apart"] < 20
        page.evaluate(_WATCH_PICTURES_JS)

        cdp = context.new_cdp_session(page)
        cdp.send("Emulation.setDeviceMetricsOverride", {
            "width": 1200, "height": 900, "deviceScaleFactor": 2, "mobile": False,
        })
        _wait_shown(page, "p.scale === 2 && p.apart > 100")
        scales = [
            frame["scale"] for frame in sent
            if frame.get("type") == "browserViewport" and frame["visible"]
        ]
        assert scales[0] == 1 and scales[-1] == 2, scales

        box = page.locator(".browser-screen").bounding_box()
        assert box is not None
        page.mouse.click(box["x"] + 200, box["y"] + 230)
        _wait_shown(page, "p.scale === 2 && p.ground === 'green'")
        pictures = page.evaluate("window.pictures")
        assert all(
            high == 2 * tall for wide, high, across, tall in pictures if wide == 2 * across
        ), pictures
    finally:
        context.close()


# Start recording in ``window.browserSeen``: whether the Browser tab's
# view had its "Connecting..." line in the task that put the view into
# the page, and how many fades ran on its error bar in the task that
# first showed the bar.
_WATCH_BROWSER_VIEW_JS = """() => {
  const seen = window.browserSeen = {};
  new MutationObserver(records => {
    for (const record of records) {
      const bar = record.target;
      if (record.type === 'attributes') {
        if ('errorFades' in seen || !bar.matches('.browser-error')) continue;
        if (bar.style.display !== 'none') seen.errorFades = bar.getAnimations().length;
        continue;
      }
      for (const node of record.addedNodes) {
        if (node.nodeType !== 1 || 'lineAtOpen' in seen) continue;
        const view = node.closest('.browser-view') || node.querySelector('.browser-view');
        if (view) seen.lineAtOpen = !!view.querySelector('.browser-placeholder');
      }
    }
  }).observe(
    document, {childList: true, subtree: true, attributes: true, attributeFilter: ['style']});
}"""


def test_a_failed_address_keeps_its_reason_and_the_tab_opens_without_a_flash(
    browser, harness, band_page,
):
    """The Browser tab does not open with "Connecting to the browser..."
    (the line comes when the view has waited 300 ms for its first
    picture: until then it showed for three frames and was gone).  The
    daemon's word on why an address failed comes with a fade and stays
    over the browser's own error page, whose state used to wipe it two
    frames later, until a page is loaded."""
    context, page, sent = _open_page(browser, harness)
    try:
        _dismiss_toasts(page)
        page.evaluate(_WATCH_BROWSER_VIEW_JS)
        page.click("#browser-btn")
        _wait_shown(page, "p.scale === 1")
        page.fill(".browser-url", "http://127.0.0.1:1/")
        page.press(".browser-url", "Enter")
        page.wait_for_function(
            "document.querySelector('.browser-url').value.startsWith('chrome-error:')",
            timeout=60000,
        )
        bar = page.locator(".browser-error")
        bar.wait_for(state="visible", timeout=30000)
        page.wait_for_timeout(500)
        assert "net::ERR_" in bar.inner_text()
        assert page.evaluate("window.browserSeen") == {"lineAtOpen": False, "errorFades": 1}
        page.fill(".browser-url", band_page)
        page.press(".browser-url", "Enter")
        bar.wait_for(state="hidden", timeout=30000)
    finally:
        context.close()


# What the Browser tab's "Connecting..." line and its error bar show
# now: the line is ``gone`` (not in the page, or not drawn), ``leaving``
# or ``shown``, and whether a fade runs on it; the bar's display, its
# text, and whether a fade runs on it.
_LINE_AND_BAR_JS = """() => {
  const line = document.querySelector('.browser-placeholder');
  const bar = document.querySelector('.browser-error');
  const drawn = line && getComputedStyle(line).display !== 'none';
  return [
    !drawn ? 'gone' : 'leaving' in line.dataset ? 'leaving' : 'shown',
    !!line && line.getAnimations().length > 0,
    bar.style.display, bar.textContent, bar.getAnimations().length > 0,
  ];
}"""

# The daemon's *events* arrive in one task.  Over the frames of the next
# 300 ms: the highest opacity the "Connecting..." line is seen at, and
# in how many of them the error bar is drawn with no text in it.
_LINE_AFTER_JS = """async events => {
  for (const data of events) window.dispatchEvent(new MessageEvent('message', {data}));
  const bar = document.querySelector('.browser-error');
  let most = 0;
  let bare = 0;
  for (const until = performance.now() + 300; performance.now() < until;) {
    await new Promise(requestAnimationFrame);
    const line = document.querySelector('.browser-placeholder');
    if (line && getComputedStyle(line).display !== 'none') {
      most = Math.max(most, Number(getComputedStyle(line).opacity));
    }
    if (getComputedStyle(bar).display !== 'none' && !bar.textContent) bare++;
  }
  return [most, bare];
}"""

# The daemon's event *data* arrives, and what it has fade on the error
# bar (kept in ``window.barFades``) fades a hundredth as fast: the fade
# is still under way when the next step of the test reaches the page.
# What the line and the bar show then.
_DELIVER_AND_SLOW_THE_BAR_JS = f"""data => {{
  ({_DELIVER_JS})(data);
  window.barFades = document.querySelector('.browser-error').getAnimations();
  for (const fade of window.barFades) fade.playbackRate = 0.01;
  return ({_LINE_AND_BAR_JS})();
}}"""

_TWO_FRAMES_JS = (
    "() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)))"
)

# When the page is hidden (headless Chromium calls a page hidden only
# while it is being left), keep whether it was and what the error bar
# says then.
_KEEP_THE_HIDDEN_BAR_JS = """() => document.addEventListener('visibilitychange', () => {
  sessionStorage.setItem('hidden bar', JSON.stringify(
    [document.hidden, document.querySelector('.browser-error').textContent]));
})"""


def test_the_connecting_line_and_the_error_bar_leave_by_a_fade_and_stay_gone(browser, harness):
    """The Browser tab's "Connecting to the browser..." shows while the
    view has waited for a first picture and no error says why none
    comes.  It fades out when an error comes and in again when the
    error is cleared (it was switched off and on in one frame), and the
    first picture ends it for good: the state that comes with a first
    picture after an error used to bring the line back over the picture
    for 100 ms.  The bar of a cleared error is hidden at once; its
    picture fades out with its text, which is gone with it (the reason
    stayed readable in the hidden bar), also when the fade does not
    run to its end: a system that asks for less motion meanwhile cuts
    it short, and the reason stayed in the hidden bar for good.
    Nothing listens to a fade that is over, however it ended, and a
    page that is hidden while the bar fades has the reason no longer
    (it kept it until it was looked at again)."""
    context, page, _ = _open_page(browser, harness)
    try:
        _dismiss_toasts(page)
        tab = "browser__line"
        look = f"({_LINE_AND_BAR_JS})()"
        deliver_and_look = f"data => {{ ({_DELIVER_JS})(data); return {look}; }}"
        still = f"(() => {{ const seen = {look}; return !seen[1] && !seen[4]; }})()"
        frame = {
            "type": "browserFrame", "tab_id": tab, "width": 1400, "height": 900,
            "data": base64.b64encode(page.screenshot(type="jpeg")).decode(),
        }
        loaded = {"type": "browserState", "tab_id": tab, "url": "https://example.test/"}
        page.evaluate(_DELIVER_JS, {"type": "openBrowserTab", "tab_id": tab, "focus": True})
        page.locator(".browser-placeholder").wait_for()
        seen = []
        for event in (
            {"type": "browserError", "tab_id": tab, "text": "reason"},
            {"type": "browserState", "tab_id": tab, "url": "chrome-error://chromewebdata/"},
            loaded,
            {"type": "browserError", "tab_id": tab, "text": "again"},
        ):
            page.wait_for_function(still)
            seen.append(page.evaluate(deliver_and_look, event))
        page.wait_for_function(still)
        seen.append(page.evaluate(_LINE_AFTER_JS, [frame, loaded]))
        page.wait_for_function(still)
        seen.append(page.evaluate(look))
        assert seen == [
            ["leaving", True, "", "reason", True],
            ["gone", False, "", "reason", False],
            ["shown", True, "none", "reason", True],
            ["leaving", True, "", "again", True],
            [0, 0],
            ["gone", False, "none", "", False],
        ]

        page.evaluate(_DELIVER_JS, {"type": "browserError", "tab_id": tab, "text": "reason"})
        page.wait_for_function(still)
        leaving = page.evaluate(_DELIVER_AND_SLOW_THE_BAR_JS, loaded)
        assert leaving[2:] == ["none", "reason", True], leaving
        page.emulate_media(reduced_motion="reduce")
        page.wait_for_function(still)
        page.evaluate(_TWO_FRAMES_JS)
        assert page.evaluate(look)[2:] == ["none", "", False]
        cdp = context.new_cdp_session(page)
        fades = page.evaluate("window.barFades.length")
        listened = []
        for index in range(fades):
            fade = cdp.send("Runtime.evaluate", {"expression": f"window.barFades[{index}]"})
            listeners = cdp.send(
                "DOMDebugger.getEventListeners", {"objectId": fade["result"]["objectId"]},
            )
            listened += [listener["type"] for listener in listeners["listeners"]]
        assert fades and listened == []
        page.emulate_media(reduced_motion="no-preference")
        _wait_picture(page, 1400)

        page.evaluate(_DELIVER_JS, {"type": "browserError", "tab_id": tab, "text": "reason"})
        page.wait_for_function(still)
        leaving = page.evaluate(_DELIVER_AND_SLOW_THE_BAR_JS, loaded)
        assert leaving[2:] == ["none", "reason", True], leaving
        page.evaluate(_KEEP_THE_HIDDEN_BAR_JS)
        page.reload()
        assert page.evaluate("JSON.parse(sessionStorage.getItem('hidden bar'))") == [True, ""]
    finally:
        context.close()
