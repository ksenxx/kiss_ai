# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (the module fixture imported from
#   kiss.tests.server.test_explorer_scm_commands is re-exported
#   for pytest by name)
"""The phone layout's four cards: each fills the window and follows the finger.

Below the desktop breakpoint the chats, the chat, the open file and the
task info are cards that each fill the window above the screen switcher,
with no backdrop behind them (which swipe turns to which card:
test_mobile_swipe_screens.py).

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

The screen switcher along the bottom is the map of the cards: its pill
stands under the button of the card on view, goes with a finger the
part of the way the next card has come, and lands with the card; a tap
on a button turns to its card.  It stands there in WebKit as well, the
engine of every browser on an iPhone, however the screen came on view.

The fingers are real touch sequences dispatched through the Chrome
DevTools protocol.  Chromium hands a move to the page with the next
frame, and two moves made within one frame as a single one, so every
move waits until the document under the finger has seen it, and comes
a moment after the one before it (``_MOVE_GAP_S``).  WebKit has no
such protocol: the finger of the test that runs in both engines is
made of touch events (``_FINGER_JS``).
"""

from __future__ import annotations

import functools
import time
from pathlib import Path

import pytest
from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
from playwright.sync_api import sync_playwright

from kiss.tests.server.test_explorer_scm_commands import (
    harness,  # noqa: F401  (module fixture used by param name)
)
from kiss.tests.webapp.test_content_tab_editing import _dismiss_toasts
from kiss.tests.webapp.test_content_tab_file_links import _hold_route
from kiss.tests.webapp.test_iphone_heic_attachment import WEBKIT_START_SECS
from kiss.tests.webapp.test_mobile_swipe_screens import (
    _SCREEN_JS,
    _VIEW,
    _WATCH_CARDS_JS,
    _Y,
    _open_file_from_drawer,
    _open_mobile,
    _points,
    _screen,
    _seed_chat,
    _settled_screen,
    _swipe_left,
    _swipe_right,
    _touch_session,
    _wait_screen,
)
from kiss.tests.webapp.test_panel_expand import _open as _open_themed
from kiss.tests.webapp.test_workspace_sections import _explorer_row, _open_page_mobile


@pytest.fixture(scope="module")
def engines():
    """The Playwright of this module's two browsers: a thread can have
    one open at a time."""
    with sync_playwright() as p:
        yield p


@pytest.fixture(scope="module")
def browser(engines):
    """One headless Chromium for the module, launched as
    ``test_workspace_sections.browser`` launches its own."""
    b = engines.chromium.launch(headless=True, args=["--ignore-certificate-errors"])
    yield b
    b.close()


@pytest.fixture(scope="module")
def webkit(engines):
    """One headless WebKit for the module; its tests are skipped by name
    where Playwright has none, or none that starts."""
    if not Path(engines.webkit.executable_path).exists():
        pytest.skip("Playwright WebKit is not installed (uv run playwright install webkit)")
    try:
        b = engines.webkit.launch(headless=True, timeout=WEBKIT_START_SECS * 1000)
    except PlaywrightTimeoutError as exc:
        pytest.skip(
            f"Playwright's WebKit does not start on this machine within {WEBKIT_START_SECS}s: "
            f"{exc}"
        )
    yield b
    b.close()


# The window of the app ``%s`` while it is the one open in the task
# info, in the place of the Apps grid.
_OPEN_APP = "#meta-app-host:not([hidden]) #%s-app:not([hidden])"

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
    cdp.send("Input.dispatchTouchEvent", {"type": kind, "touchPoints": _points(list(at))})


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


# What the screen switcher says: the screen whose button it marks as the
# one on view, whether a finger has its pill, how many buttons from the
# left main.js stands the pill (--nav-pos), and where the pill is: the
# middle of its box, counted in buttons from the left as well.
_NAV_JS = """() => {
  const nav = document.getElementById('phone-nav');
  const middle = el => {
    const box = el.getBoundingClientRect();
    return box.left + box.width / 2;
  };
  const buttons = Array.from(nav.querySelectorAll('.phone-nav-btn'));
  const first = middle(buttons[0]);
  const pill = document.getElementById('phone-nav-pill');
  return {
    on: buttons.filter(b => b.getAttribute('aria-current') === 'page')
      .map(b => b.dataset.screen).join(),
    held: nav.classList.contains('dragging'),
    pos: parseFloat(pill.style.getPropertyValue('--nav-pos')),
    pill: (middle(pill) - first) / (middle(buttons[1]) - first),
  };
}"""


def _wait_nav(page, on: str, pos: float, held: bool = False) -> None:
    """Wait until the switcher marks the button of the screen *on* and
    its pill stands *pos* buttons from the left, where main.js says and
    where it is drawn, in a finger's hold (*held*) or let go."""
    try:
        page.wait_for_function(
            "([on, pos, held]) => { const nav = (" + _NAV_JS + """)();
              return nav.on === on && nav.held === held &&
                Math.abs(nav.pos - pos) < 0.001 && Math.abs(nav.pill - pos) < 0.01;
            }""",
            arg=[on, pos, held], timeout=10000,
        )
    except PlaywrightTimeoutError:
        raise AssertionError(
            f"the switcher never said {(on, pos, held)}: {page.evaluate(_NAV_JS)}"
        ) from None


def _tap(cdp, page, selector: str) -> None:
    """One finger taps the middle of the element *selector*."""
    box = page.locator(selector).bounding_box()
    assert box is not None
    _touch(cdp, "touchStart", (box["x"] + box["width"] / 2, box["y"] + box["height"] / 2))
    _touch(cdp, "touchEnd")


def _wait_edge(page, card: str, edge: str, px: int) -> None:
    """Wait until the finger holds the card *card* (an element id) with
    its *edge* ('left' / 'right') *px* from the window's left edge."""
    page.wait_for_function(
        """([id, edge, px]) => {
          const el = document.getElementById(id);
          return el.classList.contains('card-dragged') &&
            Math.round(el.getBoundingClientRect()[edge]) === px;
        }""",
        arg=[card, edge, px],
        timeout=10000,
    )


# What the page's tooltip says (None: it does not show), and the
# tooltip of the element that has the focus (None: it has none).
_TOOLTIP_JS = """() => {
  const tip = document.getElementById('custom-tooltip');
  const named = document.activeElement.closest('[data-tooltip]');
  return [tip.classList.contains('visible') ? tip.textContent : null,
          named ? named.dataset.tooltip : null];
}"""


def test_a_finger_gets_no_tooltip_and_the_keyboard_gets_one(browser, harness):
    """No tooltip is left standing after a tap; the keyboard's focus still shows one."""
    context, page, cdp = _open_mobile(browser, harness)
    try:
        # Settings, tapped on the Chats card, closes that card, which
        # hands the focus to a button that has a tooltip: a focus that
        # follows a finger, so the tooltip stays shut.
        _tap(cdp, page, ".phone-nav-btn[data-screen='chats']")
        _wait_screen(page, "chats")
        _tap(cdp, page, "#settings-row")
        page.locator("#settings-panel").wait_for()
        page.wait_for_timeout(600)
        shown, named = page.evaluate(_TOOLTIP_JS)
        assert named and shown is None
        # A key moves the focus on: the next control with a tooltip
        # shows it.
        for _ in range(30):
            page.keyboard.press("Tab")
            shown, named = page.evaluate(_TOOLTIP_JS)
            if named:
                break
        assert named and shown == named
    finally:
        context.close()


def test_each_card_fills_the_window_from_the_strip_to_the_switcher_and_dims_nothing(
    browser, harness
):
    context, page, cdp = _open_mobile(browser, harness)
    try:
        # No backdrop: a card covers the whole page under the strip, so
        # nothing is left to dim.  The cover card rests out of sight.
        assert page.locator("#sidebar-overlay, #meta-overlay").count() == 0
        assert not page.locator("#card-cover").is_visible()
        assert page.locator("#app").bounding_box() == _WINDOW
        # The strip begins the window and the switcher ends it. Each
        # card fills the space between the two.
        strip = page.locator("#top-strip").bounding_box()
        assert strip == {**_WINDOW, "height": strip["height"]} and strip["height"] > 0
        bar = page.locator("#phone-nav").bounding_box()
        assert bar == {**_WINDOW, "y": _WINDOW["height"] - 44, "height": 44}
        card = {**_WINDOW, "y": strip["height"], "height": bar["y"] - strip["height"]}
        _swipe_right(cdp)
        _wait_screen(page, "chats")
        assert page.locator("#sidebar").bounding_box() == card
        _swipe_left(cdp)
        _wait_screen(page, "chat")
        _swipe_left(cdp)
        _wait_screen(page, "info")
        assert page.locator("#meta-panel").bounding_box() == card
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


def test_an_editor_made_under_the_finger_does_not_stop_its_drag(browser, harness):
    """The editor of a file comes from the network in a time of its own.
    One that is made while a finger holds the card has not scrolled
    under that finger: the card stays with it and turns when it lifts."""
    held: list = []
    drawn = _VIEW + ".content-monaco-holder :is(.view-line, .content-code-fallback)"
    context, page, cdp = _open_mobile(browser, harness)
    try:
        page.route("**/vs/loader.js", functools.partial(_hold_route, held))
        _open_file_from_drawer(page, "feature.txt", shown=False)
        deadline = time.monotonic() + 30
        while not held:
            assert time.monotonic() < deadline, "the editor's loader was never asked for"
            page.wait_for_timeout(50)
        _hold(cdp, page, 60, 300)
        _wait_edge(page, "card-cover", "right", 240 - _SLOP)
        held.pop().continue_()
        page.wait_for_selector(drawn, timeout=30000)
        if page.locator(_VIEW + ".content-code-fallback").count():
            pytest.skip("the editor did not come from the network within its ten seconds")
        # The next move finds an editor that was not there when the
        # finger went down.
        _move(cdp, page, 320)
        _wait_edge(page, "card-cover", "right", 260 - _SLOP)
        _touch(cdp, "touchEnd")
        _wait_screen(page, "chat")
        assert page.locator(".card-dragged").count() == 0
    finally:
        context.close()


def test_a_drag_in_a_rendered_preview_moves_the_card(browser, harness):
    context, page, cdp = _open_mobile(browser, harness)
    try:
        _open_file_from_drawer(page, "README.md")
        # Closing the preview under the finger must close the last tab:
        # the Explorer the file was picked in has none, it is the app
        # that stays open in the drawer.
        assert page.locator("#tab-list .content-tab").count() == 1
        assert page.locator(_OPEN_APP % "explorer").count() == 1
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
            "document.querySelector('#tab-list .chat-tab.content-tab .chat-tab-close').click()"
        )
        _wait_screen(page, "chat")
        _touch(cdp, "touchEnd")
        _touch(cdp, "touchStart", (200, _Y))
        _touch(cdp, "touchEnd")
        page.wait_for_function("!document.querySelector('.card-dragged')", timeout=5000)
        page.locator("#card-cover").wait_for(state="hidden", timeout=5000)
        assert _settled_screen(page) == "chat"
        # While the cover comes in over a preview (slowly, here), a finger
        # that drags on the preview moves no card: that would end the
        # turn, and with it the preview's say.
        _open_file_from_drawer(page, "README.md")
        # The turn lasts far longer than the test takes to drag; a drag a
        # descheduled test made after it is tried again (see below).
        page.add_style_tag(content="#card-cover { transition-duration: 8s !important; }")
        page.evaluate(_RECORD_PREVIEW_DRAGS_JS)
        for _attempt in range(3):
            if _drag_during_a_turn(page, cdp):
                break
            # The drag came after the turn: back to the file, and again.
            if page.evaluate(f"({_SCREEN_JS})()") == "chat":
                _swipe_left(cdp)
                _wait_screen(page, "file")
        else:
            pytest.fail("no drag landed while the cover was turning")
    finally:
        context.close()


# Each drag the preview reports, as the page handled it: whether the
# cover was turning when the page heard it (a capture listener on the
# window runs before main.js's own), and, once main.js had handled it
# (a listener added after main.js's runs after it), whether a card was
# dragged and which screen was shown.  All of it is read in the page, in
# the one task that handled the message: a later look could see the turn
# end by its timer.
_RECORD_PREVIEW_DRAGS_JS = (
    """() => {
  const screen = """
    + _SCREEN_JS
    + """;
  const isDrag = e => Number.isFinite((e.data || {}).kissMobileDrag);
  window.__previewDrags = [];
  window.addEventListener('message', e => {
    if (isDrag(e)) window.__previewDrags.push({
      turning: document.getElementById('card-cover').classList.contains('turning'),
    });
  }, true);
  window.addEventListener('message', e => {
    const last = window.__previewDrags[window.__previewDrags.length - 1];
    if (isDrag(e) && last) {
      last.dragged = !!document.querySelector('.card-dragged');
      last.screen = screen();
    }
  });
}"""
)


def _drag_during_a_turn(page, cdp) -> bool:
    """Swipe the file's preview back to the chat and, while the cover
    turns, drag on the preview again.  Return whether every move of that
    second drag reached the page during the turn; then it moved no card,
    the file stayed on screen, and the turn ends on the chat by itself.
    Otherwise (the turn ended first, and with it, maybe, the preview the
    finger was to drag on) the drag is let go and nothing is asserted.
    The second finger is cancelled, not lifted: lifted this fast it
    would be a swipe of its own, and turn the cards once more."""
    frame = page.locator(_VIEW + "iframe.content-html-frame").element_handle().content_frame()
    frame.wait_for_selector("script[data-sorcar-swipe]", state="attached")
    _hold(cdp, frame, 60, 300)
    _touch(cdp, "touchEnd")
    page.wait_for_selector("#card-cover.turning", timeout=5000)
    page.evaluate("() => { window.__previewDrags = []; }")
    try:
        _hold(cdp, frame, 300, 100)
    except PlaywrightError:
        # The preview was gone before the finger's moves reached it.
        pass
    during = page.evaluate("() => window.__previewDrags")
    in_turn = bool(during) and all(drag["turning"] for drag in during)
    if in_turn:
        assert all(not drag["dragged"] and drag["screen"] == "file" for drag in during), during
    _touch(cdp, "touchCancel")
    page.wait_for_function("!document.querySelector('.card-dragged')", timeout=5000)
    page.wait_for_function("!document.querySelector('#card-cover.turning')", timeout=20000)
    if in_turn:
        _wait_screen(page, "chat")
    return in_turn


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


# Record what the user sees at a tap, in the click itself, before even
# one frame of a card turn. Waiting for the destination would hide a pill
# still over the old button. Canvas resolves CSS colours in either theme.
_NAV_AT_TAP_JS = """() => {
  const nav = document.getElementById('phone-nav');
  const ctx = document.createElement('canvas').getContext('2d');
  const rgba = colour => {
    ctx.clearRect(0, 0, 1, 1);
    ctx.fillStyle = colour;
    ctx.fillRect(0, 0, 1, 1);
    return Array.from(ctx.getImageData(0, 0, 1, 1).data);
  };
  nav.addEventListener('click', e => {
    const btn = e.target.closest('button');
    const pill = document.getElementById('phone-nav-pill');
    window.atTap = {
      ...(NAV_JS)(),
      label: rgba(getComputedStyle(btn.querySelector('span')).color),
      icon: rgba(getComputedStyle(btn.querySelector('svg')).stroke),
      fill: rgba(getComputedStyle(pill, '::before').backgroundColor),
      other: Array.from(nav.querySelectorAll('button:not([aria-current])'),
                        b => rgba(getComputedStyle(b).color)),
    };
  });
}""".replace("NAV_JS", _NAV_JS)


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_a_tap_marks_the_new_screen_at_once(browser, harness, theme):
    """Each real tap moves the pill and turns only its own label and icon blue."""
    context, page = _open_themed(
        browser, harness, width=_WIDTH, height=844, phone=True, storage={"kissRemoteTheme": theme},
    )
    try:
        cdp = _touch_session(page)
        page.evaluate(_NAV_AT_TAP_JS)
        for screen, index in (("info", 3), ("chats", 0), ("chat", 1), ("file", 2)):
            _tap(cdp, page, f"#phone-nav [data-screen='{screen}']")
            seen = page.evaluate("window.atTap")
            assert seen["on"] == screen and seen["pill"] == pytest.approx(index, abs=0.01), seen
            assert seen["label"] == seen["icon"], seen
            assert seen["label"][2] - seen["label"][0] > 90, seen
            assert len(seen["other"]) == 3 and len(set(map(tuple, seen["other"]))) == 1, seen
            neutral = seen["other"][0][:3]
            assert max(neutral) - min(neutral) < 60, seen
            assert seen["fill"][3] >= 0.2 * 255 and seen["fill"][2] > seen["fill"][0], seen
            _wait_screen(page, screen)
            if screen == "info":
                _open_file_from_drawer(page, "feature.txt")
        nav = page.locator("#phone-nav")
        names = ["Chats", "Agent", "Content", "Apps"]
        assert nav.locator(".phone-nav-label").all_inner_texts() == names
        for name in names:
            assert nav.get_by_role("button", name=name, exact=True).count() == 1
    finally:
        context.close()


def test_the_switchers_pill_follows_the_finger_and_lands_with_the_card(browser, harness):
    context, page, cdp = _open_mobile(browser, harness)
    try:
        # The chat is on view, the second of the four: the pill is under
        # its button.  No file is open: a tap on that button turns no
        # card and says how one is opened, in a notice that leaves by
        # itself.
        _wait_nav(page, "chat", 1)
        files = page.locator(".phone-nav-btn[data-screen='file']")
        assert files.get_attribute("aria-disabled") == "true"
        _tap(cdp, page, ".phone-nav-btn[data-screen='file']")
        notice = page.locator(".kiss-notification")
        notice.wait_for()
        assert notice.get_attribute("aria-label") == (
            "No file is open: Tap a file name in a chat, or pick one in Apps under Explorer."
        )
        assert notice.get_attribute("data-notification-sticky") == "false"
        _wait_nav(page, "chat", 1)
        assert _settled_screen(page) == "chat"
        # A finger brings the task info in, two buttons on: the pill is
        # as far along that way as the card is across the window...
        _hold(cdp, page, 200, 100)
        _wait_edge(page, "meta-panel", "left", _WIDTH - (100 - _SLOP))
        _wait_nav(page, "chat", 1 + 2 * (100 - _SLOP) / _WIDTH, held=True)
        # ...and goes back with the finger, towards the chats then, one
        # button the other way.
        _move(cdp, page, 320)
        _wait_edge(page, "sidebar", "right", 120 - _SLOP)
        _wait_nav(page, "chat", 1 - (120 - _SLOP) / _WIDTH, held=True)
        # Lifted slowly, short of the middle: the card goes back, and
        # the pill with it.
        page.wait_for_timeout(_TOO_SLOW_MS)
        _touch(cdp, "touchEnd")
        _wait_nav(page, "chat", 1)
        assert _settled_screen(page) == "chat"
        # Lifted with the card past the middle: the pill lands under
        # the button of the card that came.
        _hold(cdp, page, 330, 100)
        _wait_nav(page, "chat", 1 + 2 * (230 - _SLOP) / _WIDTH, held=True)
        page.wait_for_timeout(_TOO_SLOW_MS)
        _touch(cdp, "touchEnd")
        _wait_nav(page, "info", 3)
        _wait_screen(page, "info")
        # A tap on a button turns to its card: the chats, three buttons
        # back, and the chat again.
        _tap(cdp, page, ".phone-nav-btn[data-screen='chats']")
        _wait_nav(page, "chats", 0)
        _wait_screen(page, "chats")
        _tap(cdp, page, ".phone-nav-btn[data-screen='chat']")
        _wait_nav(page, "chat", 1)
        _wait_screen(page, "chat")
        assert page.locator(".card-dragged").count() == 0
        # A file that opens takes the screen, and has a button to tap
        # from then on.
        _open_file_from_drawer(page, "feature.txt")
        _wait_nav(page, "file", 2)
        _tap(cdp, page, ".phone-nav-btn[data-screen='chat']")
        _wait_nav(page, "chat", 1)
        _wait_screen(page, "chat")
        _tap(cdp, page, ".phone-nav-btn[data-screen='file']")
        _wait_nav(page, "file", 2)
        _wait_screen(page, "file")
    finally:
        context.close()


# One event of a finger made of touch events, which the page's detector
# takes (mobileSwipe.js): Playwright's WebKit has no finger that moves.
# The finger goes down on the element under it, which gets the rest of
# its touch, as a browser sends it.  WebKit has no Touch constructor,
# Chromium no document.createTouch.
_FINGER_JS = """([kind, x, y]) => {
  if (kind === 'touchstart') window.__under = document.elementFromPoint(x, y);
  const el = window.__under;
  const touch = document.createTouch
    ? document.createTouch(window, el, 1, x, y, x, y)
    : new Touch({identifier: 1, target: el, clientX: x, clientY: y});
  const list = touches =>
    document.createTouchList ? document.createTouchList(...touches) : touches;
  const down = list(kind === 'touchend' ? [] : [touch]);
  el.dispatchEvent(new TouchEvent(kind, {
    bubbles: true, cancelable: true,
    touches: down, targetTouches: down, changedTouches: list([touch]),
  }));
}"""

# The screens, in the order of the switcher's buttons.
_SCREENS = ["chats", "chat", "file", "info"]
_BUTTON = ".phone-nav-btn[data-screen='%s']"


def _put_finger(page, start_x: float, end_x: float) -> None:
    """A finger of touch events goes down at x = *start_x* and moves to
    *end_x*, where it stays down.  It gets there in two moves: the
    detector holds the first move past its slop back."""
    page.evaluate(_FINGER_JS, ["touchstart", start_x, _Y])
    for x in (start_x + (30 if end_x > start_x else -30), end_x):
        page.evaluate(_FINGER_JS, ["touchmove", x, _Y])


def _lift_finger(page, x: float) -> None:
    page.evaluate(_FINGER_JS, ["touchend", x, _Y])


def _wait_on(page, screen: str) -> None:
    """Wait until *screen* is on view and the switcher says so: its
    button is the current one and the pill is drawn under it."""
    _wait_nav(page, screen, _SCREENS.index(screen))
    _wait_screen(page, screen)


def _tap_button(page, screen: str) -> None:
    """Tap the switcher's button of *screen*, which comes on view."""
    page.tap(_BUTTON % screen)
    _wait_on(page, screen)


@pytest.mark.parametrize("motion", ["no-preference", "reduce"])
@pytest.mark.parametrize("engine", ["browser", "webkit"])
def test_the_pill_is_under_the_button_of_the_screen_on_view_however_it_came(
    request, harness, engine, motion
):
    """In Chromium and in WebKit, with the cards sliding and with motion reduced."""
    chat_id = f"pill-{engine}-{motion}"
    _seed_chat(harness, chat_id, "an older chat")
    context, page, _ = _open_page_mobile(request.getfixturevalue(engine), harness, phone=True)
    try:
        page.emulate_media(reduced_motion=motion)
        _wait_on(page, "chat")
        # A tap on each button that has a card.
        for screen in ("info", "chats", "chat"):
            _tap_button(page, screen)
        # A swipe, each way.
        _put_finger(page, 330, 60)
        _lift_finger(page, 60)
        _wait_on(page, "info")
        _put_finger(page, 60, 330)
        _lift_finger(page, 330)
        _wait_on(page, "chat")
        # A slow finger has the pill, the part of the way its card has
        # come: let go short of the middle, the pill returns...
        _put_finger(page, 200, 100)
        _wait_nav(page, "chat", 1 + 2 * (100 - _SLOP) / _WIDTH, held=True)
        page.wait_for_timeout(_TOO_SLOW_MS)
        _lift_finger(page, 100)
        _wait_on(page, "chat")
        # ...and past the middle it lands with the card.
        _put_finger(page, 330, 100)
        _wait_nav(page, "chat", 1 + 2 * (230 - _SLOP) / _WIDTH, held=True)
        page.wait_for_timeout(_TOO_SLOW_MS)
        _lift_finger(page, 100)
        _wait_on(page, "info")
        # An app of the Apps screen opens on that screen, in the place
        # of the tiles, and gives the Content screen no card.  A file
        # picked in the Explorer opens on the Content screen, which has
        # a button from then on; its tab closed, the chat is back.
        page.tap("#explorer-app-btn")
        page.wait_for_selector(_OPEN_APP % "explorer", state="visible")
        _wait_on(page, "info")
        assert page.get_attribute(_BUTTON % "file", "aria-disabled") == "true"
        _explorer_row(page, "feature.txt").tap()
        _wait_on(page, "file")
        _tap_button(page, "chat")
        _tap_button(page, "file")
        page.click("#tab-list .content-tab.active .chat-tab-close")
        _wait_on(page, "chat")
        # A chat picked in Chats, and a new one, whose composer has the
        # keyboard until a tap on the chat takes it.
        _tap_button(page, "chats")
        page.click(
            f"#history-list .history-chat-group[data-chat-id='{chat_id}'] .history-chat-header"
        )
        _wait_on(page, "chat")
        _tap_button(page, "chats")
        page.tap("#new-chat-row")
        _wait_on(page, "chat")
        page.touchscreen.tap(_WIDTH / 2, 300)
        # The phone turned on its side and back; a window as wide as a
        # desktop's, which has no switcher, and narrow again.
        _tap_button(page, "info")
        page.set_viewport_size({"width": 844, "height": _WIDTH})
        _wait_on(page, "info")
        _tap_button(page, "chats")
        page.set_viewport_size({"width": _WIDTH, "height": 844})
        _wait_on(page, "chats")
        page.set_viewport_size({"width": 1280, "height": 800})
        page.wait_for_function("document.body.classList.contains('remote-desktop')")
        assert not page.locator("#phone-nav").is_visible()
        page.set_viewport_size({"width": _WIDTH, "height": 844})
        _wait_on(page, "chat")
        # The page loaded again: by Reload, and by the browser's Back
        # and Forward (the page keeps no history of its screens).
        _tap_button(page, "info")
        page.reload()
        page.wait_for_selector("#input-drawer-btn", state="visible", timeout=30000)
        _wait_on(page, "chat")
        _tap_button(page, "chats")
        page.go_back()
        page.go_forward()
        page.wait_for_selector("#input-drawer-btn", state="visible", timeout=30000)
        _wait_on(page, "chat")
        assert page.locator(".card-dragged").count() == 0
    finally:
        context.close()


# What a finger meets at the middle of the element *sel*: the id of the
# element there, or its class where it has no id.
_AT_MIDDLE_JS = """sel => {
  const box = document.querySelector(sel).getBoundingClientRect();
  const at = document.elementFromPoint(box.left + box.width / 2, box.top + box.height / 2);
  return at.id || at.className;
}"""

# Two presses in one task: the chats' button, which sends the notice
# off, and the Content button, which wants it back.  What the page holds
# of notices after each: whether each is inert and marked as leaving.
_OFF_AND_BACK_JS = """() => {
  const notices = () => Array.from(document.querySelectorAll('.kiss-notification'),
                                  n => [n.inert, 'leaving' in n.dataset]);
  const press = screen => document.querySelector(`.phone-nav-btn[data-screen=${screen}]`).click();
  press('chats');
  const off = notices();
  press('file');
  return [off, notices()];
}"""


# An older notice stands under the notice of the Content button (a notice
# comes up over the ones that are there), and the user goes on to the
# chats: where the older one is drawn at that press (`from`) and in
# each of the 20 frames after it (`tops`).  The page is on the chats'
# screen with the notice of the Content button up: the chat's screen
# sends that one off first.
_OLDER_NOTICE_JS = """async () => {
  const frames = async count => {
    for (let i = 0; i < count; i += 1) await new Promise(requestAnimationFrame);
  };
  const press = screen => document.querySelector(`.phone-nav-btn[data-screen=${screen}]`).click();
  press('chat');
  await frames(30);
  window.dispatchEvent(new MessageEvent('message', {data: {
    type: 'notification', id: 'older', sticky: true, severity: 'error',
    message: 'A previous notice'}}));
  press('file');
  await frames(30);
  const older = Array.from(document.querySelectorAll('.kiss-notification'))
    .find(notice => notice.dataset.notificationId === 'older');
  const top = () => older.getBoundingClientRect().top;
  const from = top();
  press('chats');
  const tops = [];
  for (let i = 0; i < 20; i += 1) {
    await frames(1);
    tops.push(top());
  }
  return {from, tops};
}"""


# The notice of the Content button is sent off two frames after it came
# up, on its way in from the side: where its left edge is drawn before
# that press (`before`) and in the task of it (`after`), and where its
# row begins (`home`).
_OFF_ON_ITS_WAY_IN_JS = """async () => {
  const frames = async count => {
    for (let i = 0; i < count; i += 1) await new Promise(requestAnimationFrame);
  };
  const press = screen => document.querySelector(`.phone-nav-btn[data-screen=${screen}]`).click();
  press('chat');
  await frames(30);
  press('file');
  await frames(2);
  const notice = Array.from(document.querySelectorAll('.kiss-notification'))
    .find(one => one.dataset.notificationId !== 'older');
  const left = () => notice.getBoundingClientRect().left;
  const home = notice.parentNode.getBoundingClientRect().left;
  const before = left();
  press('chats');
  return {home, before, after: left()};
}"""


# Notice *name* comes up over the stack, or is drawn anew where it is,
# saying *message*: where the oldest notice (the last of the stack) is
# drawn before that (`from`), in the task that brings it (`at`) and in
# each of the 20 frames after it (`tops`).  The first notice of all
# has none under it.
_NOTICE_COMES_JS = """async ([name, message]) => {
  const oldest = document.querySelector('.kiss-notification:last-child');
  const top = () => (oldest ? oldest.getBoundingClientRect().top : 0);
  const from = top();
  window.dispatchEvent(new MessageEvent('message', {data: {
    type: 'notification', id: name, sticky: true, severity: 'error', message}}));
  const at = top();
  const tops = [];
  for (let i = 0; i < 20; i += 1) {
    await new Promise(requestAnimationFrame);
    tops.push(top());
  }
  return {from, at, tops};
}"""


def test_a_notice_that_comes_lets_the_older_ones_glide_out_of_its_way(browser, harness):
    """A notice comes up over the ones that are there, and is then
    drawn anew with more lines.  Neither pushes the older ones down
    in one frame: each is drawn where it was in the task that brings
    the change and glides to its place from there.  Where no motion
    is wanted they are at their places at once."""
    context, page, _ = _open_page_mobile(browser, harness, phone=True)
    try:
        _dismiss_toasts(page)
        page.evaluate(_NOTICE_COMES_JS, ["first", "A notice"])
        for message in ("A notice", "A notice that has more to say. " * 6):
            older = page.evaluate(_NOTICE_COMES_JS, ["second", message])
            rest = older["tops"][-1]
            assert rest - older["from"] > 15, older
            assert abs(older["at"] - older["from"]) < 1, older
            on_the_way = {top for top in older["tops"] if older["from"] + 1 < top < rest - 1}
            assert len(on_the_way) >= 3, older
        page.emulate_media(reduced_motion="reduce")
        older = page.evaluate(_NOTICE_COMES_JS, ["third", "A notice"])
        assert older["at"] - older["from"] > 40, older
        assert older["tops"] == [older["at"]] * 20, older
    finally:
        context.close()


# `timersLeft(step)`: how many timers of five seconds or more *step*
# sets and leaves armed.
_TIMERS_LEFT_JS = """const timersLeft = step => {
  const timers = new Set();
  const {setTimeout: set, clearTimeout: clear} = window;
  window.setTimeout = (run, ms, ...rest) => {
    const timer = set.call(window, run, ms, ...rest);
    if (ms >= 5000) timers.add(timer);
    return timer;
  };
  window.clearTimeout = timer => {
    timers.delete(timer);
    clear.call(window, timer);
  };
  step();
  window.setTimeout = set;
  window.clearTimeout = clear;
  return timers.size;
};"""

# The notice of the Content button, with a later notice over it and the
# focus on its Close button, is sent off by the press that goes on to
# the chats: how far that press moves it (`moved`), how many timers it
# leaves armed (`timers`), whether the notice leaves the document
# (`gone`) and what its element carries inline once it has (`style`).
_SENT_OFF_JS = (
    "async () => {"
    + _TIMERS_LEFT_JS
    + """
  const frames = async count => {
    for (let i = 0; i < count; i += 1) await new Promise(requestAnimationFrame);
  };
  const press = screen => document.querySelector(`.phone-nav-btn[data-screen=${screen}]`).click();
  press('chat');
  await frames(30);
  press('file');
  const notice = document.querySelector('.kiss-notification');
  window.dispatchEvent(new MessageEvent('message', {data: {
    type: 'notification', id: 'later', sticky: true, severity: 'error',
    message: 'A later notice'}}));
  await frames(30);
  notice.querySelector('button').focus();
  const top = () => notice.getBoundingClientRect().top;
  const from = top();
  const timers = timersLeft(() => press('chats'));
  const moved = notice.isConnected ? top() - from : 0;
  for (let i = 0; i < 60 && notice.isConnected; i += 1) await frames(1);
  return {moved, timers, gone: !notice.isConnected, style: notice.getAttribute('style') || ''};
}"""
)

# A notice that leaves by itself is closed by its Close button, which
# holds the focus: how many timers that press leaves armed.
_CLOSED_JS = (
    "() => {"
    + _TIMERS_LEFT_JS
    + """
  window.dispatchEvent(new MessageEvent('message', {data: {
    type: 'notification', id: 'plain', message: 'A notice that leaves by itself'}}));
  const close = document.querySelector('.kiss-notification-close');
  close.focus();
  return timersLeft(() => close.click());
}"""
)


def test_a_notice_that_was_sent_off_leaves_nothing_behind(browser, harness):
    """A notice that is sent off fades where it stood, out of its row.
    Once it is out of the document its element carries nothing of
    that place, and the focus it lost on its way arms no timer for
    it, after a fade and where no motion is wanted alike.  Nor does
    a notice that is closed by its Close button leave a timer."""
    context, page, _ = _open_page_mobile(browser, harness, phone=True)
    try:
        _dismiss_toasts(page)
        for motion in ("no-preference", "reduce"):
            page.emulate_media(reduced_motion=motion)
            off = page.evaluate(_SENT_OFF_JS)
            assert abs(off["moved"]) < 1 and off["gone"], (motion, off)
            assert not off["style"] and not off["timers"], (motion, off)
        assert page.evaluate(_CLOSED_JS) == 0
    finally:
        context.close()


# A notice lies over an older one and is closed, by its Close button
# or (`way` "timer") by its own five seconds: where the older one is
# drawn before that (`from`), in the task of the press (`at`), in each
# frame until the closed one is out of the document and in 20 frames
# more (`tops`), and how many notices the page counts in the task of
# the press (`live`).
_NOTICE_CLOSES_JS = """async way => {
  const frames = async count => {
    for (let i = 0; i < count; i += 1) await new Promise(requestAnimationFrame);
  };
  const show = (id, sticky) => window.dispatchEvent(new MessageEvent('message', {data: {
    type: 'notification', id, sticky, message: 'A notice'}}));
  show('under', true);
  show('over', way === 'button');
  await frames(30);
  const live = () => document.querySelectorAll('.kiss-notification:not([data-leaving])');
  const [over, under] = live();
  const top = () => under.getBoundingClientRect().top;
  const from = top();
  if (way === 'button') over.querySelector('.kiss-notification-close').click();
  const closed = {from, at: top(), live: live().length, tops: []};
  for (let left = 20; left > 0; left -= over.isConnected ? 0 : 1) {
    await frames(1);
    closed.tops.push(top());
  }
  return closed;
}"""


def test_a_notice_that_is_closed_lets_the_ones_under_it_glide_into_its_room(browser, harness):
    """A notice is closed by its Close button, or leaves after its
    five seconds.  The page counts it no longer from that task on,
    and the notice under it is not moved up in one frame: it is drawn
    where it was in that task and glides into the room from there.
    Where no motion is wanted it is at its place at once."""
    context, page, _ = _open_page_mobile(browser, harness, phone=True)
    try:
        for way in ("button", "timer"):
            _dismiss_toasts(page)
            under = page.evaluate(_NOTICE_CLOSES_JS, way)
            rest = under["tops"][-1]
            assert under["from"] - rest > 40, (way, under)
            assert abs(under["at"] - under["from"]) < 1, (way, under)
            assert under["live"] == (1 if way == "button" else 2), (way, under)
            on_the_way = {top for top in under["tops"] if rest + 1 < top < under["from"] - 1}
            assert len(on_the_way) >= 3, (way, under)
        _dismiss_toasts(page)
        page.emulate_media(reduced_motion="reduce")
        under = page.evaluate(_NOTICE_CLOSES_JS, "button")
        assert under["from"] - under["at"] > 40 and under["live"] == 1, under
        assert under["tops"] == [under["at"]] * 20, under
    finally:
        context.close()


def test_the_no_file_notice_takes_no_press_of_the_screen_the_user_goes_on_to(browser, harness):
    """The notice of the Content button stays while the user stays where it
    came up.  Once they go on it is out of the finger's way: the Close
    button of the settings, which stands where the notice lay, is under
    the finger and closes them at the first tap."""
    context, page, _ = _open_page_mobile(browser, harness, phone=True)
    try:
        _dismiss_toasts(page)
        cdp = _touch_session(page)
        # A notice on its way out is a picture, marked data-leaving.
        notice = page.locator(".kiss-notification:not([data-leaving])")
        _tap(cdp, page, ".phone-nav-btn[data-screen='file']")
        notice.wait_for()
        page.wait_for_timeout(1000)
        assert _screen(page) == "chat" and notice.count() == 1
        # On to the chats and from there to the settings, well within
        # the five seconds after which the notice leaves by itself.
        _tap(cdp, page, ".phone-nav-btn[data-screen='chats']")
        _wait_screen(page, "chats")
        _tap(cdp, page, "#settings-row")
        page.locator("#settings-panel-close").wait_for()
        _wait_screen(page, "chat")
        assert page.evaluate(_AT_MIDDLE_JS, "#settings-panel-close") == "settings-panel-close"
        _tap(cdp, page, "#settings-panel-close")
        page.locator("#settings-panel").wait_for(state="hidden", timeout=5000)
        assert notice.count() == 0
        # Sent off, the notice is closed off at once and only its
        # picture fades; wanted again meanwhile, it is the one notice
        # again and does not go with that fade.
        _tap(cdp, page, ".phone-nav-btn[data-screen='file']")
        notice.wait_for()
        assert page.evaluate(_OFF_AND_BACK_JS) == [[[True, True]], [[False, False]]]
        page.wait_for_timeout(400)
        assert notice.count() == 1
        # An older notice under it glides into the room it gives up:
        # it is not left where it was and then moved in one frame.
        older = page.evaluate(_OLDER_NOTICE_JS)
        rest = older["tops"][-1]
        assert older["from"] - rest > 40, older
        on_the_way = {top for top in older["tops"] if rest + 1 < top < older["from"] - 1}
        assert len(on_the_way) >= 3, older
        # Sent off on its way in, the notice leaves from where it is seen.
        early = page.evaluate(_OFF_ON_ITS_WAY_IN_JS)
        assert early["before"] > early["home"] + 1, early
        assert abs(early["after"] - early["before"]) < 1, early
    finally:
        context.close()
