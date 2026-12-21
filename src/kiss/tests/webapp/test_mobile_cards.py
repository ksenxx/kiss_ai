# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (module fixtures imported from
#   kiss.tests.server.test_explorer_scm_commands /
#   kiss.tests.webapp.test_workspace_sections are re-exported
#   for pytest by name)
"""The phone layout's four cards: each fills the window and follows the finger.

Below the desktop breakpoint the chats, the chat, the open file and the
task info are cards that each fill the window, with no backdrop behind
them (which swipe turns to which card: test_mobile_swipe_screens.py).

A finger that drags sideways takes the next card along.  The chats and
the task info slide over the chat, as far as the finger is along, less
the 10 px the detector waits for.  The chat and the file share one
place in the page, so a cover card that wears the name of the one coming
in follows the finger instead; the page changes under it once it fills
the window, and then it fades.  The finger's lift decides: a swipe turns
the card, and so does a finger that lifts, however slowly, with the card
past the middle of the window; a card left short of the middle goes
back.  A drag inside a rendered preview (a sandboxed iframe) moves the
card as well.  A page that is zoomed in pans under the finger and moves
no card.

The fingers are real touch sequences dispatched through the Chrome
DevTools protocol.  Chromium hands a move to the page with the next
frame, and two moves made within one frame as a single one, so every
move waits until the document under the finger has seen it, and comes
a moment after the one before it (``_MOVE_GAP_S``).
"""

from __future__ import annotations

import time

from kiss.tests.server.test_explorer_scm_commands import (
    harness,  # noqa: F401  (module fixture used by param name)
)
from kiss.tests.webapp.test_mobile_swipe_screens import (
    _SCREEN_JS,
    _VIEW,
    _WATCH_CARDS_JS,
    _Y,
    _open_file_from_drawer,
    _open_mobile,
    _points,
    _settled_screen,
    _swipe_left,
    _swipe_right,
    _wait_screen,
)
from kiss.tests.webapp.test_workspace_sections import (
    browser,  # noqa: F401  (module fixture used by param name)
)

# The phone's window (test_workspace_sections._open_page_mobile).
_WIDTH = 390
_WINDOW = {"x": 0, "y": 0, "width": _WIDTH, "height": 844}
# mobileSwipe.js reports a drag from DRAG_SLOP_PX on, less that slop.
_SLOP = 10
# A finger down this long is past mobileSwipe.js's SWIPE_MAX_MS: no swipe.
_TOO_SLOW_MS = 1700
# What a finger waits before each move, so that its moves are as far
# apart in time as a real finger's that are this far apart in space.
# Chromium's scroll prediction resamples moves stamped under 20 ms
# apart, and its headless Windows build then scrolls by nothing for a
# move that reaches a busy page late (the update is resampled twice,
# the second time to 0): a zoomed page did not pan under such a finger.
_MOVE_GAP_S = 0.05

# Counts the touch moves a document has seen, before its detector does.
_COUNT_MOVES_JS = """() => {
  if (window.__moves === undefined) {
    window.__moves = 0;
    window.addEventListener('touchmove', () => { window.__moves += 1; },
                            {capture: true, passive: true});
  }
  return window.__moves;
}"""

# Records in ``window.__coverSteps`` each state the cover card goes
# through: its classes, its name, and the screen under it then (``%s``:
# the screen function).
_WATCH_COVER_JS = """() => {
  window.__coverSteps = [];
  const cover = document.getElementById('card-cover');
  new MutationObserver(() => {
    const step = [cover.className, cover.textContent, (%s)()];
    if (String(window.__coverSteps.at(-1)) !== String(step)) {
      window.__coverSteps.push(step);
    }
  }).observe(cover, {attributes: true, attributeFilter: ['class']});
}"""


def _touch(cdp, kind: str, *at: tuple[float, float]) -> None:
    cdp.send("Input.dispatchTouchEvent",
             {"type": kind, "touchPoints": _points(list(at))})


def _move(cdp, doc, x: float) -> None:
    """The finger moves to x = *x*, :data:`_MOVE_GAP_S` after what it did
    before, and *doc* (the page, or the frame of the preview the finger
    is on) has seen that move."""
    seen = doc.evaluate(_COUNT_MOVES_JS)
    time.sleep(_MOVE_GAP_S)
    _touch(cdp, "touchMove", (x, _Y))
    doc.wait_for_function("n => window.__moves > n", arg=seen, timeout=10000)


def _hold(cdp, doc, start_x: float, end_x: float) -> None:
    """One finger goes down on *doc* at x = *start_x* and moves to
    *end_x*, where it stays down.  It gets there in two moves: the
    detector holds the first move past its slop back."""
    _touch(cdp, "touchStart", (start_x, _Y))
    _move(cdp, doc, start_x + (30 if end_x > start_x else -30))
    _move(cdp, doc, end_x)


def _wait_edge(page, card: str, edge: str, px: int) -> None:
    """Wait until the finger holds the card *card* (an element id) with
    its *edge* ('left' / 'right') *px* from the window's left edge."""
    page.wait_for_function(
        """([id, edge, px]) => {
          const el = document.getElementById(id);
          return el.classList.contains('card-dragged') &&
            Math.round(el.getBoundingClientRect()[edge]) === px;
        }""",
        arg=[card, edge, px], timeout=10000,
    )


def test_each_card_fills_the_window_and_dims_nothing(browser, harness):
    context, page, cdp = _open_mobile(browser, harness)
    try:
        # No backdrop: a card covers the whole page, so nothing is left
        # to dim.  The cover card rests out of sight.
        assert page.locator("#sidebar-overlay, #meta-overlay").count() == 0
        assert not page.locator("#card-cover").is_visible()
        assert page.locator("#app").bounding_box() == _WINDOW
        _swipe_right(cdp)
        _wait_screen(page, "chats")
        assert page.locator("#sidebar").bounding_box() == _WINDOW
        _swipe_left(cdp)
        _wait_screen(page, "chat")
        _swipe_left(cdp)
        _wait_screen(page, "info")
        assert page.locator("#meta-panel").bounding_box() == _WINDOW
        # The file takes the chat's place in the page.
        _open_file_from_drawer(page, "feature.txt")
        assert page.locator("#app").bounding_box() == _WINDOW
        area = page.locator("#content-tab-area").bounding_box()
        assert area is not None and (area["x"], area["width"]) == (0, _WIDTH)
    finally:
        context.close()


def test_the_next_card_follows_the_finger_and_its_lift_decides(browser, harness):
    context, page, cdp = _open_mobile(browser, harness)
    try:
        # Left of where it went down, the finger brings the task info in
        # from the right...
        _hold(cdp, page, 200, 100)
        _wait_edge(page, "meta-panel", "left", _WIDTH - (100 - _SLOP))
        # ...and right of it the chats from the left, instead.
        _move(cdp, page, 320)
        _wait_edge(page, "sidebar", "right", 120 - _SLOP)
        assert page.locator(".card-dragged").count() == 1
        # Lifted slowly, short of the middle: the card goes back.
        page.wait_for_timeout(_TOO_SLOW_MS)
        _touch(cdp, "touchEnd")
        assert _settled_screen(page) == "chat"
        assert page.locator(".card-dragged").count() == 0
        assert not page.locator("#sidebar").is_visible()
        # Lifted as slowly with the card past the middle: it turns.
        _hold(cdp, page, 330, 100)
        _wait_edge(page, "meta-panel", "left", _WIDTH - (230 - _SLOP))
        page.wait_for_timeout(_TOO_SLOW_MS)
        _touch(cdp, "touchEnd")
        _wait_screen(page, "info")
        # The card on view leaves with the finger, the same way.
        _hold(cdp, page, 60, 300)
        _wait_edge(page, "meta-panel", "left", 240 - _SLOP)
        page.wait_for_timeout(_TOO_SLOW_MS)
        _touch(cdp, "touchEnd")
        _wait_screen(page, "chat")
        assert page.locator(".card-dragged").count() == 0
    finally:
        context.close()


def test_a_cover_with_its_name_stands_in_for_the_chat_and_the_file(browser, harness):
    context, page, cdp = _open_mobile(browser, harness)
    try:
        _open_file_from_drawer(page, "feature.txt")
        cover = page.locator("#card-cover")
        page.evaluate(_WATCH_COVER_JS % _SCREEN_JS)
        # On the file a finger that moves right brings the chat's card
        # in from the left, under the chat's name.
        _hold(cdp, page, 60, 300)
        _wait_edge(page, "card-cover", "right", 240 - _SLOP)
        assert cover.is_visible()
        chat = cover.inner_text()
        assert chat
        _touch(cdp, "touchEnd")
        _wait_screen(page, "chat")
        cover.wait_for(state="hidden", timeout=5000)
        # The file stayed until the cover filled the window; the chat
        # came under it, and the cover left.
        assert page.evaluate("window.__coverSteps") == [
            ["from-left card-dragged", chat, "file"],
            ["from-left turning", chat, "file"],
            ["leaving", chat, "chat"],
        ]
        assert page.locator("#tab-list .chat-tab.active").inner_text() == chat
        # A swipe on the chat brings the file's card in from the right.
        page.evaluate("window.__coverSteps = []")
        _swipe_left(cdp)
        _wait_screen(page, "file")
        cover.wait_for(state="hidden", timeout=5000)
        assert page.evaluate("window.__coverSteps") == [
            ["card-dragged", "feature.txt", "chat"],
            ["turning", "feature.txt", "chat"],
            ["leaving", "feature.txt", "file"],
        ]
    finally:
        context.close()


def test_a_drag_in_a_rendered_preview_moves_the_card(browser, harness):
    context, page, cdp = _open_mobile(browser, harness)
    try:
        _open_file_from_drawer(page, "README.md")
        preview = page.locator(_VIEW + "iframe.content-html-frame")
        frame = preview.element_handle().content_frame()
        frame.wait_for_selector("script[data-sorcar-swipe]", state="attached")
        # The preview's own detector reports the finger to the page.
        _hold(cdp, frame, 60, 300)
        _wait_edge(page, "card-cover", "right", 240 - _SLOP)
        _touch(cdp, "touchEnd")
        _wait_screen(page, "chat")
        # The preview goes away under a finger that holds a card (its
        # tab is closed): that finger's drag never ends.  The next touch
        # on the page lets the card go.
        _swipe_left(cdp)
        _wait_screen(page, "file")
        page.locator("#card-cover").wait_for(state="hidden", timeout=5000)
        _hold(cdp, frame, 60, 300)
        _wait_edge(page, "card-cover", "right", 240 - _SLOP)
        page.evaluate(
            "document.querySelector("
            "'#tab-list .chat-tab.content-tab .chat-tab-close').click()"
        )
        _wait_screen(page, "chat")
        _touch(cdp, "touchEnd")
        _touch(cdp, "touchStart", (200, _Y))
        _touch(cdp, "touchEnd")
        page.wait_for_function(
            "!document.querySelector('.card-dragged')", timeout=5000
        )
        page.locator("#card-cover").wait_for(state="hidden", timeout=5000)
        assert _settled_screen(page) == "chat"
        # While the cover comes in over a preview (slowly, here), a finger
        # that drags on the preview moves no card: that would end the
        # turn, and with it the preview's say.
        _open_file_from_drawer(page, "README.md")
        preview = page.locator(_VIEW + "iframe.content-html-frame")
        frame = preview.element_handle().content_frame()
        frame.wait_for_selector("script[data-sorcar-swipe]", state="attached")
        page.add_style_tag(
            content="#card-cover { transition-duration: 3s !important; }"
        )
        _hold(cdp, frame, 60, 300)
        _touch(cdp, "touchEnd")
        page.wait_for_selector("#card-cover.turning", timeout=2000)
        _hold(cdp, frame, 300, 100)
        assert page.locator(".card-dragged").count() == 0
        assert page.evaluate(f"({_SCREEN_JS})()") == "file"
        _touch(cdp, "touchEnd")
        _wait_screen(page, "chat")
        assert page.locator(".card-dragged").count() == 0
    finally:
        context.close()


def test_a_zoomed_page_pans_under_the_finger_and_moves_no_card(browser, harness):
    context, page, cdp = _open_mobile(browser, harness)
    try:
        page.evaluate(_WATCH_CARDS_JS)
        cdp.send("Emulation.setPageScaleFactor", {"pageScaleFactor": 2})
        page.wait_for_function("visualViewport.scale === 2", timeout=5000)
        # The page shows its left half.  A finger that moves right finds
        # nothing more to pan, and still takes no card along, however
        # far it goes before it lifts...
        assert page.evaluate("visualViewport.offsetLeft") == 0
        _hold(cdp, page, 60, 300)
        page.wait_for_timeout(_TOO_SLOW_MS)
        _touch(cdp, "touchEnd")
        assert _settled_screen(page) == "chat"
        # ...and one that moves left pans the page.
        _hold(cdp, page, 300, 100)
        page.wait_for_function("visualViewport.offsetLeft > 50", timeout=5000)
        page.wait_for_timeout(_TOO_SLOW_MS)
        _touch(cdp, "touchEnd")
        assert _settled_screen(page) == "chat"
        assert page.evaluate("window.__cardsMoved") == []
        # At its own size the page has nothing to pan: the card follows.
        cdp.send("Emulation.setPageScaleFactor", {"pageScaleFactor": 1})
        page.wait_for_function("visualViewport.scale === 1", timeout=5000)
        _hold(cdp, page, 300, 100)
        _wait_edge(page, "meta-panel", "left", _WIDTH - (200 - _SLOP))
        _touch(cdp, "touchCancel")
        assert _settled_screen(page) == "chat"
        assert page.locator(".card-dragged").count() == 0
        # A rendered preview is a document of its own, which is never
        # zoomed: the page pans under a finger on it all the same, and
        # no card moves.
        _open_file_from_drawer(page, "README.md")
        preview = page.locator(_VIEW + "iframe.content-html-frame")
        frame = preview.element_handle().content_frame()
        frame.wait_for_selector("script[data-sorcar-swipe]", state="attached")
        page.evaluate("window.__cardsMoved = []")
        cdp.send("Emulation.setPageScaleFactor", {"pageScaleFactor": 2})
        page.wait_for_function("visualViewport.scale === 2", timeout=5000)
        assert frame.evaluate("visualViewport.scale") == 1
        _hold(cdp, frame, 60, 300)
        page.wait_for_timeout(_TOO_SLOW_MS)
        _touch(cdp, "touchEnd")
        assert _settled_screen(page) == "file"
        assert page.evaluate("window.__cardsMoved") == []
    finally:
        context.close()
