# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here

"""Every scrolling element wears the same slim scrollbar, out of sight until used.

In a real Chromium with native (non-overlay) scrollbars the bar is a
6px gutter holding a 4px pill thumb, on the history list as well as on
the list panes of the bottom sheets and the task text of a task panel.
Chromium drops the ``::-webkit-scrollbar`` styling on any element that
also sets the standard ``scrollbar-width`` / ``scrollbar-color``, which
used to leave those elements with its 10px or 15px native bar; the
gutter widths here catch that.

The gutter is bare until the user scrolls: the thumb shows for a scroll
the user makes (the wheel, a scroll key, a press on the bar) and under
the pointer, where it is stronger, and goes again shortly after the
last scroll.  A scroll the page makes itself shows none.  The sidebar's
list and the chat's transcript both behave so.

The page is a daemon's own, in a desktop window (the remote desktop
page) with 40 chats in its list.  The scrollers that are not laid out,
or hold too little to scroll, are shown and overfilled by the test.

The page's canvas is a soft glow (main.css, ``#app::before``) that
shows through the sidebar's glass and behind the transcript, so a bare
gutter is not one colour: it is flat across its six pixels (``_bare``),
where a thumb stands out from the gaps beside it.
"""

from __future__ import annotations

import io
import re
from collections.abc import Iterator

import pytest
from PIL import Image
from playwright.sync_api import Page, expect, sync_playwright

from kiss.tests.conftest import wait_two_frames
from kiss.tests.webapp.test_history_failed_red_cross import PAGE_MS
from kiss.tests.webapp.test_history_panel_tints import (
    _open_remote_desktop_page,
)

_GUTTER = 6
_THUMB = 4

# Elements that scroll their own content.  The promptlets list is
# hidden until its panel opens, so each is shown (with whatever of the
# page around it is not laid out) and overfilled.
_SCROLLERS = ["#history-list", "#tricks-list"]

# The scrollers whose bars the user meets most: the sidebar's list and
# the chat's transcript.
_LIST = "#history-list"
_CHAT = "#output"

Pixel = tuple[int, int, int]

# The class of ``<body>`` on the light palette.
_LIGHT = re.compile(r"\blight-theme\b")

# A press on the theme button changes the palette as a view transition
# (main.js revealRemoteTheme): a picture of the old look lies over the
# page until the new one has opened from the button.  The gutters are
# read from pictures of the page, so a press waits for this.
_REVEAL_OVER_JS = "() => !document.documentElement.matches(':active-view-transition')"

# The canvas is a glow (see the module docstring), drawn a level off in
# places while a part of the page moves: the row the closed tips give
# back, a panel that comes into sight.  The gutters are compared from
# one picture to the next, so the page is handed out at rest, with no
# animation running (the glow's own is paused while no task runs).
_AT_REST_JS = "() => !document.getAnimations().some(a => a.playState === 'running')"


@pytest.fixture(scope="module")
def _page(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Page]:
    """A daemon's remote desktop page, on its dark palette, in a Chromium drawing real scrollbars.

    The daemon's certificate is self-signed; its page opens on the
    light palette (the system's, as Playwright's window reports it) and
    the "Dark mode" button of its side panel chooses the dark one.  A
    fresh window shows the Tips panel over the chat's transcript: it is
    closed as a reader closes it.  The page comes settled (its daemon
    has answered it) with the tips to show in the served page itself:
    showing them is the page's part (``PAGE_MS``).
    """
    with sync_playwright() as p:
        browser = p.chromium.launch(
            args=["--ignore-certificate-errors"], ignore_default_args=["--hide-scrollbars"],
        )
        try:
            with _open_remote_desktop_page(browser, tmp_path_factory.mktemp("daemon")) as page:
                page.click("#theme-btn")
                expect(page.locator("body")).not_to_have_class(_LIGHT)
                page.wait_for_function(_REVEAL_OVER_JS)
                tips = page.locator("kiss-tips-panel")
                expect(tips).to_be_visible(timeout=PAGE_MS)
                tips.locator(".tips-close").click()
                expect(tips).to_have_count(0, timeout=PAGE_MS)
                page.evaluate(
                    """([sels, chat]) => {
                      const tall = () => {
                        const d = document.createElement('div');
                        d.style.height = '3000px';
                        return d;
                      };
                      for (const s of sels.slice(1)) {
                        const el = document.querySelector(s);
                        for (let up = el.parentElement; up; up = up.parentElement) {
                          if (getComputedStyle(up).display === 'none') up.style.display = 'block';
                        }
                        el.style.cssText = 'display:block;height:100px;width:200px';
                        el.appendChild(tall());
                      }
                      const t = document.createElement('div');
                      t.className = 'task-panel-text';
                      t.id = 'probe-task-text';
                      t.style.cssText = 'width:200px;max-height:100px';
                      t.appendChild(tall());
                      document.body.appendChild(t);
                      document.querySelector(chat).appendChild(tall());
                    }""",
                    [_SCROLLERS, _CHAT],
                )
                # The promptlets panel shown above takes its room from the
                # transcript in steps (main.js moveRow) and fades in
                # meanwhile, once the page has seen it: two frames later.
                wait_two_frames(page)
                page.wait_for_function(_AT_REST_JS)
                yield page
        finally:
            browser.close()


def _gutter(page: Page, selector: str) -> int:
    """Width the vertical scrollbar takes from ``selector``."""
    return int(
        page.evaluate(
            "(s) => { const el = document.querySelector(s);"
            " return el.offsetWidth - el.clientWidth; }",
            selector,
        )
    )


def _gutter_rows(page: Page, selector: str) -> list[list[Pixel]]:
    """The gutter of ``selector`` in one picture: a row of pixels per
    pixel of its height, each from the content edge outwards."""
    box = page.evaluate(
        "(s) => { const el = document.querySelector(s);"
        " const r = el.getBoundingClientRect();"
        " return {right: r.right, top: r.top, height: Math.floor(r.height),"
        " bw: parseFloat(getComputedStyle(el).borderRightWidth) || 0}; }",
        selector,
    )
    png = page.screenshot(
        clip={
            "x": box["right"] - box["bw"] - _GUTTER,
            "y": box["top"],
            "width": _GUTTER,
            "height": box["height"],
        }
    )
    image = Image.open(io.BytesIO(png)).convert("RGB")
    assert image.size == (_GUTTER, box["height"]), image.size
    # Three bytes a pixel, row after row.
    rgb = image.tobytes()
    row_bytes = 3 * _GUTTER
    return [
        [(rgb[at], rgb[at + 1], rgb[at + 2]) for at in range(start, start + row_bytes, 3)]
        for start in range(0, len(rgb), row_bytes)
    ]


def _shows_bar(page: Page, selector: str) -> bool:
    """Whether ``selector`` is marked as being scrolled by the user."""
    return bool(
        page.evaluate("(s) => document.querySelector(s).classList.contains('scrolling')", selector)
    )


# Scroll an element from the page's own script to `top` (null: until its
# last child covers its whole box) and return where it was and went;
# `window.__scriptedScroll` turns true once its scroll event came.  A
# scroll that did not move it gets no event: its listener goes at once.
_SCRIPTED_SCROLL_JS = """([s, top]) => {
  const el = document.querySelector(s);
  const from = el.scrollTop;
  if (top === null) {
    const y = e => e.getBoundingClientRect().top;
    top = from + y(el.lastElementChild) - y(el) + 500;
  }
  window.__scriptedScroll = false;
  const seen = () => { window.__scriptedScroll = true; };
  el.addEventListener('scroll', seen, {once: true});
  el.scrollTop = top;
  if (el.scrollTop === from) el.removeEventListener('scroll', seen);
  return {from, to: el.scrollTop};
}"""


def _scripted_scroll(page: Page, selector: str, top: float | None = None) -> float:
    """Scroll ``selector`` from the page's own script to ``top`` (``None``:
    until its last child covers its whole box), wait for the scroll
    event of a scroll that moved it and return its new ``scrollTop``.
    A scroll that cannot reach ``top`` (or, for ``None``, does not move)
    fails."""
    moved = page.evaluate(_SCRIPTED_SCROLL_JS, [selector, top])
    if top is None:
        assert moved["to"] > moved["from"], f"{selector} did not scroll: {moved}"
    else:
        assert abs(moved["to"] - top) < 1, f"{selector} cannot scroll to {top}: {moved}"
    if moved["to"] != moved["from"]:
        page.wait_for_function("window.__scriptedScroll === true", timeout=5000)
    return float(moved["to"])


def _at_rest(page: Page, selector: str) -> list[list[Pixel]]:
    """The gutter of ``selector`` with the pointer away and no scroll
    of the user's pending, after the page itself has scrolled it away
    from its top and back."""
    page.mouse.move(600, 400)
    page.wait_for_function(
        "(s) => !document.querySelector(s).classList.contains('scrolling')", arg=selector
    )
    for top in (40, 0):
        _scripted_scroll(page, selector, top)
    return _gutter_rows(page, selector)


def _scrolled_by_wheel(page: Page, selector: str) -> list[list[Pixel]]:
    """The gutter of ``selector`` right after the user wheeled it down
    and back to its top.  The bar stays for 1.2 s after a scroll: a
    picture counts only when the bar was still up once it was taken."""
    box = page.locator(selector).bounding_box()
    assert box is not None
    for _attempt in range(3):
        page.mouse.move(box["x"] + 40, box["y"] + 40)
        page.mouse.wheel(0, 120)
        page.wait_for_function("(s) => document.querySelector(s).scrollTop > 0", arg=selector)
        page.mouse.wheel(0, -1000)
        page.wait_for_function("(s) => document.querySelector(s).scrollTop === 0", arg=selector)
        rows = _gutter_rows(page, selector)
        if _shows_bar(page, selector):
            return rows
    raise AssertionError(f"{selector}: the bar went before its picture was taken, three times")


def _luma(px: Pixel) -> float:
    return 0.299 * px[0] + 0.587 * px[1] + 0.114 * px[2]


def _colours(rows: list[list[Pixel]]) -> set[Pixel]:
    return {px for row in rows for px in row}


def _bare(rows: list[list[Pixel]]) -> bool:
    """Whether nothing is drawn in the gutter: each row is the canvas
    alone, whose glow changes by no more than two levels of a channel
    across the gutter (a thumb differs from its gaps by tens)."""
    return all(
        max(px[channel] for px in row) - min(px[channel] for px in row) <= 2
        for row in rows
        for channel in range(3)
    )


@pytest.mark.parametrize("selector", [*_SCROLLERS, "#probe-task-text", _CHAT])
def test_every_scroller_has_the_slim_gutter(_page, selector: str) -> None:
    """Each scrolling element gives up exactly the 6px gutter."""
    assert _page.evaluate(
        "(s) => { const el = document.querySelector(s);"
        " return el.scrollHeight > el.clientHeight; }",
        selector,
    ), selector
    assert _gutter(_page, selector) == _GUTTER, selector


@pytest.mark.parametrize("selector", [_LIST, _CHAT])
def test_bar_is_out_of_sight_unless_the_user_scrolls(_page, selector: str) -> None:
    """The gutter of the sidebar's list and of the chat is bare at
    rest, a scroll of the page's own leaving it so; the user's wheel
    brings the thumb up and it goes again shortly after."""
    page = _page
    idle = _at_rest(page, selector)
    assert _bare(idle), sorted(_colours(idle))
    assert not _shows_bar(page, selector)

    scrolled = _scrolled_by_wheel(page, selector)
    assert not _bare(scrolled), "the user's scroll shows the thumb"

    page.wait_for_function(
        "(s) => !document.querySelector(s).classList.contains('scrolling')", arg=selector
    )
    assert _gutter_rows(page, selector) == idle, "the thumb goes after the scroll"


def test_thumb_is_a_slim_pill_that_strengthens_under_the_pointer(_page) -> None:
    """While it shows, the history list's thumb is 4px wide with a 1px
    gap on either side and has rounded ends, the track below it bare;
    under the pointer it is stronger, scrolling or not."""
    page = _page
    idle = _at_rest(page, _LIST)
    # The rows the thumb is read on, as they are with nothing drawn.
    bg, bg_end = idle[12], idle[1]
    rows = _scrolled_by_wheel(page, _LIST)
    rest, track = rows[12], rows[-12]
    # Track: every gutter pixel is as it is at rest; nothing drawn.
    assert track == idle[-12], (track, idle[-12])
    # Thumb: 1px gap, 4 thumb pixels, 1px gap.
    assert rest[0] == bg[0] and rest[-1] == bg[-1], (rest, bg)
    thumb = rest[1 : 1 + _THUMB]
    assert _bare([thumb]) and not _bare([rest]), rest
    # Rounded end: on the thumb's first row (the row after its 1px gap)
    # the outer columns are only partly covered by the arc, so they
    # sit between the bare track and the thumb's interior.
    end = rows[1]
    assert _luma(bg_end[1]) < _luma(end[1]) < _luma(end[2]), (bg_end, end)
    assert _luma(end[1]) < _luma(rest[1]), (end, rest)

    # The pointer on the thumb, the scroll long over.
    box = page.locator(_LIST).bounding_box()
    assert box is not None
    page.mouse.move(box["x"] + box["width"] - 3, box["y"] + 12)
    page.wait_for_function(
        "(s) => !document.querySelector(s).classList.contains('scrolling')", arg=_LIST
    )
    on_thumb = _gutter_rows(page, _LIST)[12]
    # The dark page: a stronger thumb is a lighter one.
    assert _luma(bg[2]) < _luma(rest[2]) < _luma(on_thumb[2]), (bg, rest, on_thumb)
    assert on_thumb[0] == bg[0] and on_thumb[-1] == bg[-1], (on_thumb, bg)


def test_press_on_the_bar_scrolls_and_shows_it(_page) -> None:
    """A press on the bar's track scrolls the list a page: the user's
    own scroll, so the list is marked as scrolled (which is what
    paints its thumb).  A press inside the list is no scroll."""
    page = _page
    _at_rest(page, _LIST)
    box = page.locator(_LIST).bounding_box()
    assert box is not None
    page.mouse.click(box["x"] + box["width"] - 3, box["y"] + box["height"] - 12)
    page.wait_for_function(
        "(s) => { const el = document.querySelector(s);"
        " return el.scrollTop > 0 && el.classList.contains('scrolling'); }",
        arg=_LIST,
        timeout=5000,
    )
    # The bar gone again, the user presses a day label of the list and
    # the page scrolls the list right after: no bar.
    page.wait_for_function(
        "(s) => !document.querySelector(s).classList.contains('scrolling')", arg=_LIST
    )
    page.locator(f"{_LIST} .history-day-sep").last.click()
    _scripted_scroll(page, _LIST, 0)
    assert not _shows_bar(page, _LIST)


# A scroller for one test, over the page: a 100px box whose content a
# press held on its bar's track takes about ten seconds to run through.
_HELD = "#probe-held"
_ADD_HELD_SCROLLER_JS = """() => {
  const el = document.createElement('div');
  el.id = 'probe-held';
  el.style.cssText = 'position:fixed;left:300px;top:100px;width:200px;height:100px;'
    + 'overflow-y:auto;z-index:2147483647;background:var(--bg)';
  const tall = document.createElement('div');
  tall.style.height = '20000px';
  el.appendChild(tall);
  document.body.appendChild(el);
}"""


def test_bar_stays_while_a_press_held_on_it_scrolls(_page) -> None:
    """A press held on the bar's track scrolls its element page after
    page: the bar shows for as long as that scroll goes on, however
    long ago the press began, and goes once the user has let go."""
    page = _page
    page.evaluate(_ADD_HELD_SCROLLER_JS)
    try:
        # A user presses a bar that is on the screen.  Chromium drops a
        # press on the bar of a scroller it has not drawn yet, so the
        # press waits for a picture of the scroller, its bar still out
        # of sight.
        page.mouse.move(600, 400)
        assert len(_colours(_gutter_rows(page, _HELD))) == 1
        box = page.locator(_HELD).bounding_box()
        assert box is not None
        page.mouse.move(box["x"] + box["width"] - 3, box["y"] + box["height"] - 6)
        page.mouse.down()
        # Longer than the second an input counts for plus the 1.2 s a
        # bar stays after a scroll.
        page.wait_for_timeout(2600)
        top = page.evaluate("(s) => document.querySelector(s).scrollTop", _HELD)
        held_rows = _gutter_rows(page, _HELD)
        marked = _shows_bar(page, _HELD)
        # The press was still scrolling when the picture was taken.
        page.wait_for_function(
            "([s, top]) => document.querySelector(s).scrollTop > top",
            arg=[_HELD, top],
            timeout=5000,
        )
        page.mouse.up()
        assert marked, "the bar went while the held press was scrolling"
        assert len(_colours(held_rows)) > 1, "no thumb is painted during the held press"
        page.wait_for_function(
            "(s) => !document.querySelector(s).classList.contains('scrolling')",
            arg=_HELD,
            timeout=5000,
        )
        assert len(_colours(_gutter_rows(page, _HELD))) == 1
        # The press is over: a scroll the page makes now shows no bar.
        _scripted_scroll(page, _HELD, 0)
        assert not _shows_bar(page, _HELD)
    finally:
        page.mouse.up()
        page.evaluate("document.getElementById('probe-held').remove()")


def test_scroll_key_with_nothing_focused_shows_the_bar(_page) -> None:
    """A click on the chat's transcript focuses nothing, and a scroll
    key pressed after it scrolls the transcript: the user's own scroll,
    so the transcript's bar shows."""
    page = _page
    _at_rest(page, _CHAT)
    top = _scripted_scroll(page, _CHAT)
    box = page.locator(_CHAT).bounding_box()
    assert box is not None
    page.mouse.click(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    assert page.evaluate("document.activeElement === document.body")
    assert not _shows_bar(page, _CHAT)
    page.keyboard.press("PageDown")
    # The transcript moved, and its scroll event marked it.
    page.wait_for_function(
        "([s, top]) => { const el = document.querySelector(s);"
        " return el.scrollTop > top && el.classList.contains('scrolling'); }",
        arg=[_CHAT, top],
        timeout=5000,
    )


def test_remote_light_theme_thumb_follows_the_light_foreground(_page) -> None:
    """On the remote page the light theme is a ``light-theme`` class on
    ``<body>`` (not ``<html>``), so the thumb colour has to be derived
    there too: on the light palette, which the "Light mode" button
    brings back, the thumb of a list being scrolled is clearly darker
    than the light background."""
    page = _page
    page.click("#theme-btn")
    try:
        expect(page.locator("body")).to_have_class(_LIGHT)
        page.wait_for_function(_REVEAL_OVER_JS)
        rest = _scrolled_by_wheel(page, _LIST)[12]
    finally:
        page.click("#theme-btn")
        page.wait_for_function(_REVEAL_OVER_JS)
    bg, thumb = rest[0], rest[2]
    assert _luma(bg) > 200, rest
    # A 20% mix of the light theme's #0b0f14 foreground into the sidebar
    # background (#f1f5f9) sits 47 luma below it; a thumb still mixed
    # from the dark foreground (#e7edf3) would come within 2.
    assert _luma(bg) - _luma(thumb) > 25, rest
