# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The served chat page carries the welcome logos and theme sheets.

``web_server._build_html`` fills ``media/chat.html``: both welcome logos
(light and dark colourings) point at content-versioned ``/media/`` URLs
of transparent RGBA PNGs. The outcome heading and task cards replace
the old suggestions. No remote URL / password block is rendered,
every template placeholder is filled, and both highlight sheets are
handed to ``main.js`` through ``window.__HLJS_THEME_CSS__`` so the code
blocks follow the page theme.  The live page half (logo survives a new
chat, the toggle swaps the sheet) is ``webapp/test/welcomeLogo.test.js``.

The size the logo is drawn at is measured in a real Chromium, on the
page a real daemon with an empty history serves (``daemon_page`` of
``test_history_failed_red_cross.py``) and in four more windows of that
daemon, each with the Tips of a first visit closed by their own button:
336px wide where the window is tall enough for that, less on a phone
and in a short window, so that the greeting and the starters under it
stay in sight and lead the eye to the composer; so is the place of the
block it heads, half way between the chat pane's top and the composer's
box.  What the block gives up, in order, when the tips open over the
chat and leave it a low transcript, the form of the starters under it
and what a key typed into a tall composer costs the page are measured
with the real stylesheets on the page ``_open_remote_page`` builds.
"""

from __future__ import annotations

import hashlib
import json
import re
import struct
import unittest
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from playwright.sync_api import Browser, CDPSession, Page, expect

from kiss.server import web_server
from kiss.server.tips import read_tips
from kiss.tests.webapp.test_history_failed_red_cross import (
    PAGE_MS,
    _open_remote_page,
    daemon_browser,  # noqa: F401  (module fixture used by param name)
    daemon_page,
    open_window,
)

# The drawn logo's box (a logo whose row has no height is not drawn), the width the
# welcome block has for it, the room the block (from its first visible item to the
# starters) has `over` it
# down from the chat pane's top and `under` it down to the composer's box, the height of
# the welcome `box`, and whether the `lede` is drawn and the greeting and every
# starter lie `whole` inside the transcript.
_LOGO_BOX_JS = """() => {
  const welcome = document.getElementById('welcome');
  const style = getComputedStyle(welcome);
  const shown = Array.from(welcome.querySelectorAll('.welcome-logo'))
    .filter(logo => logo.getBoundingClientRect().height > 0);
  const box = shown.length ? shown[0].getBoundingClientRect() : {width: 0, height: 0};
  const top = name => document.querySelector(name).getBoundingClientRect().top;
  const pane = welcome.parentElement.getBoundingClientRect();
  return {
    shown: shown.length,
    width: box.width,
    height: box.height,
    rows: style.gridTemplateRows.split(' ').map(parseFloat),
    line: Array.from(welcome.querySelectorAll(':scope > .task-info'), info => {
      const margins = getComputedStyle(info);
      return info.getBoundingClientRect().height
        + parseFloat(margins.marginTop) + parseFloat(margins.marginBottom);
    })[0],
    lede: welcome.querySelector('.welcome-lede').getBoundingClientRect().height > 0,
    whole: [welcome.querySelector('h2'), ...welcome.querySelectorAll('.welcome-chip')]
      .every(el => {
        const b = el.getBoundingClientRect();
        return b.height > 0 && b.top >= pane.top && b.bottom <= pane.bottom;
      }),
    over: (shown.length ? box.top : top('#welcome > h2')) - pane.top,
    under: top('#input-container')
      - document.getElementById('welcome-chips').getBoundingClientRect().bottom,
    room: welcome.clientWidth - parseFloat(style.paddingLeft)
      - parseFloat(style.paddingRight),
    pageOverflows: document.documentElement.scrollWidth > window.innerWidth,
    scrolls: welcome.parentElement.scrollHeight > welcome.parentElement.clientHeight,
  };
}"""


def _asset_hash(name: str) -> str:
    data = (web_server.MEDIA_DIR / name).read_bytes()
    return hashlib.sha256(data).hexdigest()[:16]


class _Tags(HTMLParser):
    """Collect ``(tag, attrs)`` for every start tag of the page."""

    def __init__(self) -> None:
        super().__init__()
        self.tags: list[tuple[str, dict[str, str | None]]] = []

    def handle_starttag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        self.tags.append((tag, dict(attrs)))


def _by_id(tags: list[tuple[str, dict[str, str | None]]], element_id: str):
    return next((t for t in tags if t[1].get("id") == element_id), None)


class TestWelcomeLogoHtml(unittest.TestCase):
    """The welcome page markup the daemon serves."""

    def setUp(self) -> None:
        self.html = web_server._build_html()
        parser = _Tags()
        parser.feed(self.html)
        self.tags = parser.tags

    def test_both_logos_are_versioned_transparent_pngs(self) -> None:
        for element_id, name in (
            ("welcome-logo", "welcome-logo.png"),
            ("welcome-logo-dark", "welcome-logo-dark.png"),
        ):
            tag = _by_id(self.tags, element_id)
            self.assertIsNotNone(tag, f"the page must show #{element_id}")
            assert tag is not None
            self.assertEqual(tag[0], "img")
            classes = (tag[1].get("class") or "").split()
            self.assertIn("welcome-logo", classes)
            self.assertEqual(tag[1].get("alt"), web_server.PRODUCT_NAME)
            url = urlparse(tag[1].get("src") or "")
            self.assertEqual(url.path, f"/media/{name}")
            self.assertEqual(
                parse_qs(url.query).get("v"), [_asset_hash(name)],
                "the logo URL carries a content-hash cache-buster",
            )
            data = (web_server.MEDIA_DIR / name).read_bytes()
            self.assertEqual(data[1:4], b"PNG", f"media/{name} is a PNG")
            # Colour type 6 in the IHDR chunk: RGBA, so the art is
            # transparent and sits directly on the theme background.
            self.assertEqual(data[25], 6, f"media/{name} is an RGBA PNG")
            png_width, png_height = struct.unpack(">II", data[16:24])
            self.assertEqual(
                (tag[1].get("width"), tag[1].get("height")),
                (str(png_width), str(png_height)),
                f"#{element_id} width/height attributes match media/{name} dimensions",
            )

    def test_outcome_heading_without_legacy_suggestions_or_remote_config(self) -> None:
        heading = re.search(
            r'<div id="welcome".*?<h2[^>]*>(.*?)</h2>', self.html, re.S
        )
        self.assertIsNotNone(heading, "the greeting heading is under the logo")
        assert heading is not None
        self.assertEqual(heading.group(1), "What would you like to accomplish?")
        self.assertIsNone(_by_id(self.tags, "suggestions"))
        self.assertIsNone(
            _by_id(self.tags, "welcome-config"),
            "the remote URL / password block is not on the welcome page",
        )
        self.assertNotIn("{{", self.html, "every template placeholder is filled")

    def test_highlight_sheets_follow_the_theme(self) -> None:
        # The light theme is the page's default: the linked sheet is
        # the light one, and both sheets are handed to main.js.
        link = _by_id(self.tags, "hljs-theme")
        self.assertIsNotNone(link)
        assert link is not None
        href = urlparse(link[1].get("href") or "")
        self.assertEqual(href.path, "/media/highlight-light.css")
        shim = re.search(
            r"window\.__HLJS_THEME_CSS__ = (\{.*?\});", self.html
        )
        self.assertIsNotNone(shim, "the page provides window.__HLJS_THEME_CSS__")
        assert shim is not None
        urls = json.loads(shim.group(1))
        for theme in ("dark", "light"):
            parsed = urlparse(urls[theme])
            self.assertEqual(parsed.path, f"/media/highlight-{theme}.css")
            self.assertEqual(
                parse_qs(parsed.query).get("v"),
                [_asset_hash(f"highlight-{theme}.css")],
            )
        self.assertNotIn("highlight-github", self.html, "the github sheets are gone")


# The chat pane is at rest once its tips have left: the row they stood in
# gives its room back in steps (main.js moveRow), and the parts of the
# welcome block glide to their places meanwhile.
_AT_REST_JS = """() => !document.getElementById('chat-panels').getAnimations().length
  && !document.getElementById('welcome').getAnimations({subtree: true}).length"""


def _logo_box(page: Page) -> dict[str, Any]:
    """Close the Tips of *page* and measure the welcome logo of its new chat.

    A daemon has every browser show its tips once per version
    (``tipsData``; ``tips.js`` keeps the version in the browser's
    storage), and a test's window is a browser that has seen none: the
    tips open at the top of the chat pane, over the welcome block, and
    the reader closes them with their own button.  The block is
    measured once the pane is at rest (``_AT_REST_JS``).  The logo's
    box comes from its ``width`` / ``height`` attributes, so the
    picture itself need not load.

    *page* is a settled window (``daemon_page``, ``open_window``): its
    daemon has answered it, and the tips to show came with the served
    page (``window.__TIPS__``).  Showing them and taking them away is
    the page's part (``PAGE_MS``).
    """
    tips = page.locator("kiss-tips-panel")
    expect(tips).to_be_visible(timeout=PAGE_MS)
    tips.locator(".tips-close").click()
    expect(tips).to_have_count(0, timeout=PAGE_MS)
    page.wait_for_function(_AT_REST_JS, timeout=PAGE_MS)
    box: dict[str, Any] = page.evaluate(_LOGO_BOX_JS)
    return box


def _logo_box_in_window(browser: Browser, url: str, width: int, height: int) -> dict[str, Any]:
    """Measure the welcome logo in one more window, *width* x *height*, of the daemon at *url*."""
    page, _sent, _received = open_window(browser, url, width, height)
    try:
        return _logo_box(page)
    finally:
        page.close()


def test_the_logo_heads_a_block_in_the_middle_of_the_room_over_the_composer(
    daemon_browser: Browser, tmp_path: Path,  # noqa: F811
) -> None:
    """A desktop chat pane draws the logo 336px wide where the window
    is tall enough for it, and never taller than 23% of the window; a
    phone, never taller than 18% of its screen.  The block it heads
    stands as far under the pane's top as over the composer's box.

    The page is a daemon's own, of a daemon that holds no task: every
    window of it shows the welcome block of a new chat.
    """
    with daemon_page(
        daemon_browser, tmp_path / "daemon", [], width=1440, height=900
    ) as (page, _sent):
        desktop = _logo_box(page)
        tall = _logo_box_in_window(daemon_browser, page.url, 1440, 1200)
        phone = _logo_box_in_window(daemon_browser, page.url, 390, 844)
        short = _logo_box_in_window(daemon_browser, page.url, 1200, 720)
        # Below the logo cutoff, but still room for both margins even
        # with the taller starter buttons of the Windows font.
        shortest = _logo_box_in_window(daemon_browser, page.url, 1200, 540)
    # One of the two colourings is on show; the art is 840 x 657.
    assert tall["shown"] == 1
    assert abs(tall["width"] - 336) < 0.01 and abs(tall["height"] - 336 * 657 / 840) < 0.01
    assert tall["width"] <= tall["room"]
    assert not tall["scrolls"]
    # A window 900px tall gives it 23% of that height, 1.28 times as wide.
    assert desktop["shown"] == 1
    assert abs(desktop["width"] - 0.23 * 900 * 1.28) < 0.5
    assert abs(desktop["height"] - 0.23 * 900) < 0.5
    assert not desktop["scrolls"]
    # A phone's logo is 18% of the screen tall, inside its pane, and
    # the page neither spills sideways nor scrolls.
    assert phone["shown"] == 1
    assert abs(phone["width"] - 0.18 * 844 * 1.28) < 0.5
    assert phone["width"] <= phone["room"]
    assert not phone["pageOverflows"] and not phone["scrolls"]
    # A short window draws it smaller: the logo's row (the third) has
    # what the others leave of the welcome box, and they keep no more
    # than they hold: the folded Task Info line at the page's head and
    # as much under the block.  The greeting and the starters under
    # it are in sight without scrolling.  A box that leaves the logo
    # some 70px at most draws none.
    assert 64 < short["height"] < 0.23 * 720 - 1, short
    assert abs(short["rows"][2] - 18 - short["height"]) < 0.5, short
    assert max(abs(short["rows"][row] - short["line"]) for row in (1, -1)) < 0.5, short
    assert not short["scrolls"]
    assert shortest["shown"] == 0 and not shortest["scrolls"]
    # In each of them the block is in the middle of its room: the eye
    # comes to rest on the starters and the composer under them.
    for seen in (tall, desktop, phone, short, shortest):
        assert seen["lede"] and seen["whole"], seen
        assert seen["over"] > 0 and abs(seen["over"] - seen["under"]) <= 1, seen


# The tests from here on measure the shipped page with no daemon behind
# it (``_open_remote_page``), in the module's own Chromium (``_browser``
# of conftest.py): a thread runs one Playwright driver at a time, and
# ``daemon_browser`` above is launched by that one.


def _under_the_tips(browser: Browser, width: int, height: int) -> dict[str, float]:
    """Measure the welcome block of a *width* x *height* window once the tips stand open.

    They open by themselves, as on a first run: the page holds the
    daemon's tips when its ``tips.js`` loads.
    """
    context, page = _open_remote_page(browser, width, height)
    try:
        page.evaluate("tips => { window.__TIPS__ = {tips, show: true}; }", read_tips())
        page.add_script_tag(content=(web_server.MEDIA_DIR / "tips.js").read_text())
        page.wait_for_selector("kiss-tips-panel")
        page.wait_for_function(
            "() => document.getAnimations().every(a => a.playState !== 'running')"
        )
        box: dict[str, float] = page.evaluate(_LOGO_BOX_JS)
        return box
    finally:
        context.close()


def test_the_block_fits_the_transcript_the_tips_leave_it(_browser: Browser) -> None:
    """On a first run the tips open over the chat: the welcome block
    gives up its logo, then its supporting line, and the greeting and the six
    starters stay whole in a transcript that does not scroll.  Over a
    desktop's taller starters the line has its room from 417px of
    welcome box on: under the tips, in a window some 1000px high."""
    low = _under_the_tips(_browser, 1440, 1020)
    lower = _under_the_tips(_browser, 1440, 870)
    assert (low["shown"], low["lede"]) == (0, True), low
    assert (lower["shown"], lower["lede"]) == (0, False), lower
    for seen in (low, lower):
        assert seen["whole"] and not seen["scrolls"], seen


# Each starter's box, how many of its lines (the title, the second line) are drawn and
# whether its icon is.
_STARTERS_JS = """() => Array.from(document.querySelectorAll('.welcome-chip'), chip => {
  const box = chip.getBoundingClientRect();
  const drawn = Array.from(chip.children).filter(part => part.getBoundingClientRect().height > 0);
  const icon = drawn.filter(part => part.classList.contains('welcome-chip-icon'));
  return {
    lines: drawn.length - icon.length, icon: icon.length === 1,
    left: box.left, width: box.width, height: box.height,
  };
})"""
_DELIVER_JS = "data => window.dispatchEvent(new MessageEvent('message', {data}))"
_FILE_OPEN_JS = "() => document.body.classList.contains('content-pane-open')"
_WINDOWS = (("phone", 390, 844), ("desk", 1280, 720), ("file", 1280, 720))


def test_a_starter_says_more_where_the_chat_has_the_room(_browser: Browser) -> None:
    """A starter is its title alone on a phone and beside an open file,
    which leaves the chat a narrow pane, and has its icon and a second
    line in a window the chat has more of.  Either way the six stand two by
    two, of one size, whole in a transcript that does not scroll."""
    note = {"type": "fileContent", "path": "/work/notes.txt", "name": "notes.txt", "content": ""}
    seen = {}
    for name, width, height in _WINDOWS:
        context, page = _open_remote_page(_browser, width, height)
        try:
            if name == "file":
                page.evaluate(_DELIVER_JS, note)
                page.wait_for_function(_FILE_OPEN_JS)
            seen[name] = (page.evaluate(_STARTERS_JS), page.evaluate(_LOGO_BOX_JS))
        finally:
            context.close()
    for name, lines, icon in (("phone", 1, False), ("desk", 2, True), ("file", 1, False)):
        starters, block = seen[name]
        assert [starter["lines"] for starter in starters] == [lines] * 6, (name, starters)
        assert [starter["icon"] for starter in starters] == [icon] * 6, (name, starters)
        assert len({starter["left"] for starter in starters}) == 2, (name, starters)
        assert len({(starter["width"], starter["height"]) for starter in starters}) == 1, starters
        assert block["whole"] and not block["scrolls"], (name, block)
    assert seen["file"][1]["room"] < 448 < seen["desk"][1]["room"], seen


def _style_passes(session: CDPSession) -> float:
    """Return Chromium's count of the page's style recalculations so far."""
    metrics = session.send("Performance.getMetrics")["metrics"]
    return float(next(m["value"] for m in metrics if m["name"] == "RecalcStyleCount"))


# A page with no frame callback makes its frames as the keys ask for them, and Chromium
# then counts one more style pass for every frame it draws while the keys arrive: 94 passes
# for 30 keys typed in 51 ms, 111 in 339 ms and 156 in 1.3 s on a busy machine, with the
# block and without it alike.  That is the time the typing took, not what a key costs.
# Under a frame callback that does nothing a key costs its 3 passes however long the
# typing takes.
_EVERY_FRAME_JS = "() => { const tick = () => requestAnimationFrame(tick); tick(); }"


def test_a_key_typed_into_a_tall_composer_does_not_style_the_block_anew(
    _browser: Browser,
) -> None:
    """``main.js`` measures the composer's text box at its natural
    height for every key, so the welcome box over a composer of forty
    lines goes from under its two steps (no logo, no supporting line) to over
    them and back with every key.  The block's rows take the steps: a
    key costs the page as many style passes with the block on show as
    with the block away, as in a chat that has a task.  The page draws
    every frame meanwhile (``_EVERY_FRAME_JS``), so that the passes
    counted are the keys' own."""
    box_height = "() => document.getElementById('welcome').getBoundingClientRect().height"
    context, page = _open_remote_page(_browser, 1200, 720)
    try:
        session = context.new_cdp_session(page)
        session.send("Performance.enable")
        empty = page.evaluate(box_height)
        page.fill("#task-input", "\n".join(["a line"] * 40))
        full = page.evaluate(box_height)
        page.evaluate(_EVERY_FRAME_JS)
        passes = []
        for display in ("", "none"):
            page.evaluate(
                "display => { document.getElementById('welcome').style.display = display; }",
                display,
            )
            page.wait_for_timeout(200)
            before = _style_passes(session)
            page.keyboard.type("x" * 30)
            passes.append(_style_passes(session) - before)
    finally:
        context.close()
    assert empty > 501 and full < 288, (empty, full)
    assert abs(passes[0] - passes[1]) <= 6, passes


if __name__ == "__main__":
    unittest.main()
