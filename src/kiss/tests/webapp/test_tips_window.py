# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (module fixtures imported from other test modules
#   are used by param name)


"""Tests that stay behind from ``kiss.tests.webapp.test_tips_window``
(now ``kiss.tests.server.test_tips_window``): they assert on assets outside
kiss.core/kiss.agents.sorcar/kiss.server (e.g. the real
chat.html/main.js media content), so they keep their original
location while the server-only majority of the file moved to
tests/server.

The last two tests drive the real page in a REAL headless Chromium
(Playwright) against a REAL :class:`RemoteAccessServer` -- no mocks.
The tips (``media/tips.js``) are a region in the flow of the page, not
a window over it: a row at the top of the chat pane when the daemon opens
them at load, a box under the row of the Tips button inside the
Settings when the button opens them.  Nothing is a dialog, nothing
covers the page, and the composer takes typing meanwhile.  In a window
too short for them they shrink with the chat pane and scroll.
"""


from __future__ import annotations

import json
import re
import unittest
from pathlib import Path

import pytest

from kiss.core.config import machine_home
from kiss.server import web_server
from kiss.server.tips import TIPS_OPT_OUT_MARKER, read_tips
from kiss.tests.server.test_explorer_scm_commands import (
    harness,  # noqa: F401  (module fixture used by param name)
)
from kiss.tests.webapp.test_workspace_sections import (
    _open_page,
    browser,  # noqa: F401  (module fixture used by param name)
)

_TIPS = "kiss-tips-panel"

_RECT_JS = "sel => document.querySelector(sel).getBoundingClientRect().toJSON()"

# What would make the tips a dialog over the page, in the page and in
# their shadow root: an element on screen that is a dialog or says it
# is modal, or a positioned box as large as the window.  The page's own
# full-window boxes are in the list with the tips closed as well, so the
# test compares the list with the tips open against the one without.
_OVER_THE_PAGE_JS = """
() => {
  const tips = document.querySelector('kiss-tips-panel');
  const all = [...document.querySelectorAll('*')];
  if (tips) all.push(...tips.shadowRoot.querySelectorAll('*'));
  const name = el => el.tagName.toLowerCase() + (el.id ? '#' + el.id : '')
    + (typeof el.className === 'string' && el.className
      ? '.' + el.className.trim().split(/\\s+/).join('.') : '');
  const found = [];
  for (const el of all) {
    if (!el.checkVisibility({checkVisibilityCSS: true})) continue;
    if (el.matches('dialog, [role="dialog"], [role="alertdialog"], [aria-modal="true"]'))
      found.push('dialog: ' + name(el));
    const position = getComputedStyle(el).position;
    const box = el.getBoundingClientRect();
    if ((position === 'fixed' || position === 'absolute')
        && box.width >= innerWidth * 0.9 && box.height >= innerHeight * 0.9)
      found.push('covers the page: ' + name(el));
  }
  return found;
}
"""

# The open tips as the test reads them: where they are, their box, what
# they say they are, the state of their button and where the focus is.
_TIPS_STATE_JS = """
() => {
  const btn = document.getElementById('tips-btn');
  const tips = document.querySelector('kiss-tips-panel');
  const expanded = btn.getAttribute('aria-expanded');
  if (!tips) return {open: false, expanded};
  const region = tips.shadowRoot.querySelector('.tips-panel');
  const focused = tips.shadowRoot.activeElement;
  const row = btn.closest('.config-update-row');
  return {
    open: true,
    expanded,
    controlled: btn.getAttribute('aria-controls') === tips.id,
    host: tips.parentElement.id,
    inSettings: document.getElementById('settings-panel').contains(tips),
    box: tips.getBoundingClientRect().toJSON(),
    row: row.getBoundingClientRect().toJSON(),
    gaps: [getComputedStyle(row).marginBottom, getComputedStyle(tips).marginBottom],
    role: region.getAttribute('role'),
    label: region.getAttribute('aria-label'),
    positions: [getComputedStyle(tips).position, getComputedStyle(region).position],
    counter: tips.shadowRoot.querySelector('.tips-counter').textContent,
    focusInside: document.activeElement === tips,
    focused: focused ? focused.className : '',
  };
}
"""


# The region of the open tips as a scroller: its box, how far it still
# scrolls, how many lines of the tip's text its body shows (its height
# without the padding) and the boxes of its header and of Next.
_TIPS_SCROLL_JS = """
() => {
  const root = document.querySelector('kiss-tips-panel').shadowRoot;
  const region = root.querySelector('.tips-panel');
  const body = root.querySelector('.tips-body');
  const style = getComputedStyle(body);
  const box = el => el.getBoundingClientRect().toJSON();
  return {
    region: box(region),
    toScroll: region.scrollHeight - region.clientHeight - region.scrollTop,
    lines: (body.clientHeight - parseFloat(style.paddingTop) - parseFloat(style.paddingBottom))
      / parseFloat(style.lineHeight),
    header: box(root.querySelector('.tips-header')),
    next: box(root.querySelector('.tips-next')),
  };
}
"""


def _open_page_once_with_tips(browser, harness):
    """``_open_page`` on a page load for which the daemon opens the tips.

    The test session opts out of the tips (``tests/conftest.py`` writes
    the marker in its ``$KISS_HOME``): the marker is lifted while the
    page loads and put back for the tests that follow.
    """
    marker = machine_home() / TIPS_OPT_OUT_MARKER
    opted_out = marker.read_text()
    marker.unlink()
    try:
        return _open_page(browser, harness)
    finally:
        marker.write_text(opted_out)


def _rect(page, selector: str) -> dict:
    """The viewport box of the first element that matches *selector*."""
    return dict(page.evaluate(_RECT_JS, selector))


def _tips_state(page) -> dict:
    """The tips of *page* as ``_TIPS_STATE_JS`` reads them (``open`` says whether they show)."""
    return dict(page.evaluate(_TIPS_STATE_JS))


def _wait_tips(page, shown: bool) -> dict:
    """Wait until the tips of *page* show (or are gone) and return their state."""
    page.wait_for_selector(_TIPS, state="attached" if shown else "detached", timeout=15000)
    return _tips_state(page)


def _wait_startup_focus(page) -> None:
    """Wait until the daemon's start-up focus of the composer has passed.

    The daemon answers the page's ``ready`` with ``focusInput``, after
    the config reply ``_open_page`` waits for, and ``main.js``
    (``focusInputWithRetry``) focuses the composer at once and again
    100 ms and 300 ms later, taking the focus from any button that holds
    it then.  Nothing else focuses the composer of an untouched page, so
    the keys the test presses inside the tips do not race with that once
    the composer has the focus and a later 400 ms timer of the page has
    fired.
    """
    page.wait_for_function(
        "document.activeElement === document.getElementById('task-input')", timeout=15000,
    )
    page.evaluate("() => new Promise(resolve => setTimeout(resolve, 400))")


def _type_in_composer(page, text: str) -> None:
    """Click the composer of *page*, type *text* over what it holds, and check it arrived."""
    composer = page.locator("#task-input")
    composer.click()
    composer.fill("")
    page.keyboard.type(text)
    assert composer.input_value() == text, "the composer must take typing beside the tips"


class TestTipsInRemoteHtml(unittest.TestCase):
    """``web_server._build_html`` wires the tips surface into the page."""

    def test_html_injects_tips_config_and_script(self) -> None:
        """The served page defines ``window.__TIPS__`` and loads
        ``tips.js`` with a content-hash cache-buster; no ``{{TIPS...}}``
        placeholder survives substitution."""
        html = web_server._build_html()  # type: ignore[attr-defined]
        m = re.search(r"window\.__TIPS__\s*=\s*(\{.*?\});</script>", html)
        self.assertIsNotNone(m, "window.__TIPS__ must be defined")
        assert m is not None
        cfg = json.loads(m.group(1).replace("<\\/", "</"))
        self.assertEqual(sorted(cfg), ["optOut", "show", "tips", "version"])
        # The test session's $KISS_HOME carries the TIPS_DISABLED opt-out
        # (conftest), so the page must not auto-open; the per-version
        # auto-open itself is covered by tests/server/test_tips_window.py.
        self.assertFalse(cfg["show"], "a persisted opt-out holds on the remote page")
        self.assertTrue(cfg["optOut"], "the page carries the persisted opt-out")
        self.assertEqual(cfg["version"], web_server._read_version())  # type: ignore[attr-defined]
        self.assertEqual(cfg["tips"], read_tips())
        self.assertRegex(html, r'src="/media/tips\.js\?v=[0-9a-f]{16}"')
        self.assertNotIn("{{TIPS", html)

    def test_media_ships_tips_component(self) -> None:
        """``media/tips.js`` defines the ``<kiss-tips-panel>`` web
        component and ``chat.html`` loads it via the placeholders."""
        media = Path(web_server.MEDIA_DIR)
        tips_js = (media / "tips.js").read_text()
        self.assertIn("kiss-tips-panel", tips_js)
        self.assertIn("customElements.define", tips_js)
        chat_html = (media / "chat.html").read_text()
        self.assertIn("{{TIPS_JSON}}", chat_html)
        self.assertIn("{{TIPS_SRC}}", chat_html)


class TestReadTips(unittest.TestCase):
    """``read_tips`` against the real bundled ``src/kiss/TIPS.md``.

    Reads the actual package data file (outside the server layer), so it
    lives here rather than in ``kiss.tests.server.test_tips_window``.
    """

    def test_bundled_tips_md_yields_tips(self) -> None:
        """The bundled ``src/kiss/TIPS.md`` produces non-empty tips."""
        tips = read_tips()
        self.assertGreater(len(tips), 0)
        for tip in tips:
            self.assertTrue(tip.strip())


def test_tips_open_in_the_flow_of_the_page_where_they_were_asked_for(browser, harness):
    """The daemon's tips are a row between the top of the chat pane and
    the transcript, the button's tips a box under its row inside the
    Settings; neither is a dialog or covers the page, the composer takes
    typing beside both, Escape and the arrows are theirs only inside
    them, and the tips unfolded in the Settings fold with them."""
    total = len(read_tips())
    assert total >= 2, "the bundled tips must page"
    context, page, _ = _open_page_once_with_tips(browser, harness)
    try:
        # ---- Opened at load by the daemon: a row at the top of the chat
        # pane, which starts under the row of the panes' grips.
        _wait_tips(page, shown=True)
        _wait_startup_focus(page)
        tips = _tips_state(page)
        box = tips["box"]
        pane_top = _rect(page, '.pane-grip[data-pane="chat"]')["bottom"]
        transcript = _rect(page, "#output")
        assert tips["host"] == "chat-panels"
        assert pane_top <= box["top"] + 1, f"under the pane's top: {pane_top} vs {box}"
        assert box["bottom"] <= transcript["top"] + 1, (
            f"above the transcript: {box} vs {transcript}"
        )
        assert transcript["left"] - 1 <= box["left"] and box["right"] <= transcript["right"] + 1, (
            f"in the chat pane's column: {box} vs {transcript}"
        )
        assert box["width"] > 300 and 100 < box["height"] <= 450, (
            f"a usable box, at most half the window: {box}"
        )
        assert transcript["height"] >= 90, f"the transcript keeps a strip of its own: {transcript}"
        # A box of its own in the pane, clear of the pane's edges and of
        # the transcript: the page's reset of every margin (main.css
        # ``*``) does not flatten the row's.  The row is the pane's first.
        pane = _rect(page, "#chat-panels")
        assert pane["top"] == pytest.approx(pane_top, abs=1), f"{pane} vs {pane_top}"
        assert box["top"] - pane_top >= 8 and transcript["top"] - box["bottom"] >= 8, (
            f"clear of the pane's top and of the transcript: {pane_top} vs {box} vs {transcript}"
        )
        assert box["left"] - pane["left"] >= 8 and pane["right"] - box["right"] >= 8, (
            f"clear of the pane's edges: {box} vs {pane}"
        )
        assert (tips["role"], tips["label"]) == ("region", "Tips")
        assert tips["positions"] == ["static", "static"], "in the flow of the page"
        assert not tips["focusInside"], "the daemon's tips leave the focus to the composer"
        assert tips["expanded"] == "true" and tips["controlled"], "the Tips button says they show"
        over_the_page = page.evaluate(_OVER_THE_PAGE_JS)
        assert not any("tips" in found for found in over_the_page), over_the_page
        # The composer takes typing, and the keys pressed there are its
        # own: the arrow moves its caret, Escape closes no tips.
        _type_in_composer(page, "helo")
        page.keyboard.press("ArrowLeft")
        page.keyboard.type("l")
        assert page.locator("#task-input").input_value() == "hello"
        page.keyboard.press("Escape")
        tips = _tips_state(page)
        assert tips["open"] and tips["counter"] == f"1 / {total}", tips
        # Inside them the arrows page and Escape closes; the transcript
        # takes the room back and the page is as it was without them.
        page.locator(f"{_TIPS} .tips-next").click()
        assert _tips_state(page)["counter"] == f"2 / {total}"
        page.keyboard.press("ArrowLeft")
        assert _tips_state(page)["counter"] == f"1 / {total}"
        page.keyboard.press("Escape")
        tips = _wait_tips(page, shown=False)
        assert tips["expanded"] == "false"
        assert _rect(page, "#chat-panels")["height"] == 0, "the empty host takes no room"
        assert _rect(page, "#output")["top"] <= transcript["top"] - box["height"]
        assert page.evaluate(_OVER_THE_PAGE_JS) == over_the_page, "the tips added no layer"

        # ---- Opened by the Tips button: a box under its row, in the Settings.
        page.locator("#settings-row").click()
        page.wait_for_selector("#settings-panel.open", state="visible", timeout=5000)
        over_the_page = page.evaluate(_OVER_THE_PAGE_JS)
        page.locator("#tips-btn").click()
        tips = _wait_tips(page, shown=True)
        box, row = tips["box"], tips["row"]
        settings = _rect(page, "#settings-panel")
        assert tips["inSettings"], "the tips are part of the Settings panel"
        assert 0 <= box["top"] - row["bottom"] <= 16, (
            f"right under the button's row: {row} vs {box}"
        )
        assert box["left"] == pytest.approx(row["left"], abs=1), f"{row} vs {box}"
        assert box["width"] == pytest.approx(row["width"], abs=1), (
            f"as wide as the row: {row} vs {box}"
        )
        # What follows them (the question a button of the row asks, the
        # divider) is as far from them as it was from the row.
        assert tips["gaps"][0] == tips["gaps"][1] != "0px", tips["gaps"]
        assert settings["top"] <= box["top"] and box["bottom"] <= settings["bottom"] + 1, (
            f"all of the tips are in view inside the Settings panel: {box} vs {settings}"
        )
        assert settings["left"] <= box["left"] and box["right"] <= settings["right"], (
            f"{box} vs {settings}"
        )
        assert tips["positions"] == ["static", "static"], "in the flow of the Settings"
        assert tips["expanded"] == "true" and tips["controlled"]
        assert tips["focusInside"] and tips["focused"] == "tips-close", (
            "the press moves the focus into the tips"
        )
        assert page.evaluate(_OVER_THE_PAGE_JS) == over_the_page, "the tips added no layer"
        # The page beside them stays in use: the composer takes typing,
        # and neither the tips nor the Settings close for it.
        _type_in_composer(page, "typed beside the tips")
        assert _tips_state(page)["open"]
        assert page.locator("#settings-panel.open").count() == 1
        # Escape inside the tips closes them and nothing else: the
        # Settings stay, and the focus is back on the button.
        page.locator(f"{_TIPS} .tips-next").click()
        page.keyboard.press("Escape")
        tips = _wait_tips(page, shown=False)
        assert tips["expanded"] == "false"
        assert page.locator("#settings-panel.open").count() == 1, "the Settings stay open"
        assert page.evaluate("document.activeElement.id") == "tips-btn"
        # The button toggles them, and they fold with the Settings: the
        # Settings reopen with no tips and a button that says so.
        page.locator("#tips-btn").click()
        assert _wait_tips(page, shown=True)["expanded"] == "true"
        page.locator("#tips-btn").click()
        assert _wait_tips(page, shown=False)["expanded"] == "false"
        page.locator("#tips-btn").click()
        _wait_tips(page, shown=True)
        page.locator("#settings-row").click()
        page.wait_for_selector("#settings-panel:not(.open)", state="attached", timeout=5000)
        _wait_tips(page, shown=False)
        page.locator("#settings-row").click()
        page.wait_for_selector("#settings-panel.open", state="visible", timeout=5000)
        assert _tips_state(page) == {"open": False, "expanded": "false"}
    finally:
        context.close()


def test_tips_squeezed_by_a_short_window_scroll_as_one(browser, harness):
    """In a window too short for the daemon's tips (a phone on its side)
    they shrink with the chat pane, which keeps its transcript and its
    composer, and scroll as one: the tip keeps a few lines of text, and
    Next is a turn of the wheel away."""
    total = len(read_tips())
    height = 390
    context, page, _ = _open_page_once_with_tips(browser, harness)
    try:
        _wait_tips(page, shown=True)
        page.set_viewport_size({"width": 1400, "height": height})
        box = _rect(page, _TIPS)
        transcript = _rect(page, "#output")
        assert box["bottom"] <= transcript["top"] + 1, f"above the transcript: {box}, {transcript}"
        assert transcript["height"] >= 40, f"the transcript keeps a strip of its own: {transcript}"
        assert _rect(page, "#task-input")["bottom"] <= height, "the composer stays in the window"
        tips = page.evaluate(_TIPS_SCROLL_JS)
        region, header = tips["region"], tips["header"]
        assert tips["lines"] >= 2.9, f"the tip keeps three lines of text: {tips}"
        assert tips["toScroll"] > 0 and tips["next"]["bottom"] > region["bottom"], (
            f"test setup: the region is squeezed under its content, Next out of sight: {tips}"
        )
        # The wheel over the tips scrolls them to their last row.
        page.mouse.move(header["x"] + header["width"] / 2, header["y"] + header["height"] / 2)
        page.mouse.wheel(0, 2 * height)
        page.wait_for_function(f"({_TIPS_SCROLL_JS})().toScroll < 1", timeout=5000)
        shown = page.evaluate(_TIPS_SCROLL_JS)["next"]
        assert region["top"] <= shown["top"] and shown["bottom"] <= region["bottom"], (
            f"Next is in view: {shown} vs {region}"
        )
        page.locator(f"{_TIPS} .tips-next").click()
        assert _tips_state(page)["counter"] == f"2 / {total}"
    finally:
        context.close()
