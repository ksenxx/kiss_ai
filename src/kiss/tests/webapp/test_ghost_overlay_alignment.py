# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (the `browser` and `harness` module fixtures are imported
#   from kiss.tests.webapp.test_history_filter_menu and used by param name)
"""E2E test: the composer's ghost suggestion starts where the typed text ends.

The ghost text is drawn by ``#ghost-overlay`` (``media/chat.html``), a
box laid over the ``#task-input`` textarea that repeats the typed text
invisibly and appends the suggestion in grey (``updateGhost`` in
``media/main.js``).  The suggestion follows the typed text only while
the overlay lays its text out exactly like the textarea.

Regression: the overlay inherited the ``letter-spacing: -0.08px``
that ``body`` carried in ``media/main.css`` at the time (the page sets
none any more) while browsers reset a textarea's to ``normal``, so the
overlay's copy of a long line was narrower than the typed line and the
suggestion was drawn over its last letters.

The production RemoteAccessServer serves the page to a real headless
Chromium.  The daemon's task history holds the typed text followed by
the suggestion, so once the test types the text into the composer the
daemon's own autocomplete sends the suggestion as the ghost.  The test
waits for it and compares where the suggestion starts with where the
textarea's caret sits after the typed text.  The caret is measured on a
hidden div given every text-layout property of the textarea (the usual
way to find a textarea's caret coordinates): on one long line at desktop
width, and on wrapped lines holding a long path at phone width.
"""

from __future__ import annotations

from typing import Any

from playwright.sync_api import Browser, expect

from kiss.tests.conftest import goto_retrying_network_change
from kiss.tests.server.test_content_tab_file_links import _ServerHarness
from kiss.tests.webapp.test_content_tab_file_links import _wait_ready
from kiss.tests.webapp.test_history_filter_menu import (
    _seed,
    browser,  # noqa: F401  (module fixture used by param name)
    harness,  # noqa: F401  (fixture used by param name)
)

_ONE_LINE = (
    "Refactor the session manager so every reconnect replays the pending "
    "events in order"
)
_WRAPPED = (
    "Look at src/kiss/webapp/media/composer_ghost_overlay_alignment_helpers.js "
    "and fix the overlap between the typed text and the ghost suggestion"
)
_SUGGESTION = " and add a regression test"
_LONG_DRAFT = "\n".join(f"line {i}" for i in range(200))

_MEASURE_JS = """
({text, suggestion}) => {
  const inp = document.getElementById('task-input');
  const ghost = document.querySelector('#ghost-overlay .ghost-text');

  // Where the textarea puts the text after the typed text: a div with
  // the textarea's text layout, laid exactly over it.
  const MIRRORED = [
    'box-sizing', 'padding-top', 'padding-right', 'padding-bottom',
    'padding-left', 'border-top-width', 'border-right-width',
    'border-bottom-width', 'border-left-width', 'border-top-style',
    'border-right-style', 'border-bottom-style', 'border-left-style',
    'font-family', 'font-size', 'font-style', 'font-variant', 'font-weight',
    'font-stretch', 'font-kerning', 'font-feature-settings',
    'font-variation-settings', 'line-height', 'letter-spacing',
    'word-spacing', 'text-transform', 'text-indent', 'text-align',
    'text-rendering', 'tab-size', 'white-space', 'overflow-wrap',
    'word-break', 'direction',
  ];
  const cs = getComputedStyle(inp);
  const mirror = document.createElement('div');
  for (const p of MIRRORED) mirror.style.setProperty(p, cs.getPropertyValue(p));
  const box = inp.getBoundingClientRect();
  const borderX = parseFloat(cs.borderLeftWidth) + parseFloat(cs.borderRightWidth);
  Object.assign(mirror.style, {
    position: 'fixed', margin: '0', visibility: 'hidden',
    left: box.left + 'px', top: box.top - inp.scrollTop + 'px',
    // The box the textarea wraps its text in: its client width (no
    // scrollbar) plus its borders.
    boxSizing: 'border-box', width: inp.clientWidth + borderX + 'px',
  });
  mirror.textContent = text;
  const end = document.createElement('span');
  end.textContent = suggestion;
  mirror.appendChild(end);
  document.body.appendChild(mirror);
  const caret = end.getClientRects()[0];
  const first = mirror.firstChild;
  const range = document.createRange();
  range.setStart(first, 0);
  range.setEnd(first, 1);
  const firstTop = range.getClientRects()[0].top;
  mirror.remove();
  const at = ghost.getClientRects()[0];
  const ghostStyle = getComputedStyle(ghost.parentElement);
  // The right edge of the box the textarea lays its text in, and what
  // a click on the last pixels of its first line hits.
  const textRight = box.right - parseFloat(cs.paddingRight)
    - parseFloat(cs.borderRightWidth);
  const lineMiddle = box.top + parseFloat(cs.borderTopWidth)
    + parseFloat(cs.paddingTop) + parseFloat(cs.lineHeight) / 2;
  const hit = document.elementFromPoint(textRight - 1, lineMiddle);
  const clear = document.getElementById('input-clear-btn').getBoundingClientRect();
  const save = document.getElementById('input-save-btn').getBoundingClientRect();
  return {
    ghost: {left: at.left, top: at.top},
    caret: {left: caret.left, top: caret.top},
    lines: Math.round((caret.top - firstTop) / parseFloat(cs.lineHeight)) + 1,
    differing: MIRRORED.filter(
      p => ghostStyle.getPropertyValue(p) !== cs.getPropertyValue(p)),
    textRight,
    clearLeft: clear.width ? clear.left : null,
    saveLeft: save.width ? save.left : null,
    saveRight: save.right,
    hitAtLineEnd: hit && hit.id,
  };
}
"""


def _type_with_ghost(
    browser: Browser, harness: _ServerHarness, size: tuple[int, int], text: str, js: str,
) -> dict[str, Any]:
    """Type *text* in the composer of a page of *size*, wait for the daemon's ghost
    suggestion and return what *js* (given the text and the suggestion) measures."""
    page = browser.new_page(
        ignore_https_errors=True, viewport={"width": size[0], "height": size[1]},
    )
    try:
        goto_retrying_network_change(page, harness.base_url + "/")
        _wait_ready(page)
        page.locator("#task-input").fill(text)
        expect(page.locator("#ghost-overlay .ghost-text")).to_have_text(
            _SUGGESTION.strip(), timeout=30000,
        )
        measured: dict[str, Any] = page.evaluate(js, {"text": text, "suggestion": _SUGGESTION})
    finally:
        page.close()
    return measured


def test_ghost_suggestion_starts_where_the_typed_text_ends(browser, harness) -> None:
    for i, text in enumerate((_ONE_LINE, _WRAPPED)):
        _seed(harness, text + _SUGGESTION, "ghost-chat", age=60 + i)
    # Wide enough for the line to stay one line in a wide system font
    # too: DejaVu Sans, which a Linux machine draws ``system-ui`` with,
    # sets it 646px wide at the composer's 15px, and the composer of a
    # window this wide (as wide as the transcript's column, 860px) has
    # 750px for text beside its save and clear buttons.
    desktop = _type_with_ghost(browser, harness, (1600, 900), _ONE_LINE, _MEASURE_JS)
    phone = _type_with_ghost(browser, harness, (390, 900), _WRAPPED, _MEASURE_JS)
    assert desktop["lines"] == 1, desktop
    assert phone["lines"] >= 3, phone
    for measured in (desktop, phone):
        assert abs(measured["ghost"]["left"] - measured["caret"]["left"]) <= 0.5, measured
        assert abs(measured["ghost"]["top"] - measured["caret"]["top"]) <= 0.5, measured
        # The save and clear buttons (shown while there is text) sit
        # over the textarea's right end, save left of clear: the text
        # is laid out short of both, so a click on the last characters
        # of a full first line moves the caret there instead of saving
        # or clearing the draft (A24).
        assert measured["clearLeft"] is not None, measured
        assert measured["saveLeft"] is not None, measured
        assert measured["saveRight"] <= measured["clearLeft"], measured
        assert measured["textRight"] <= measured["saveLeft"], measured
        assert measured["hitAtLineEnd"] == "task-input", measured


_LONG_DRAFT_JS = """
() => {
  const inp = document.getElementById('task-input');
  inp.scrollTop = inp.scrollHeight;
  inp.dispatchEvent(new Event('scroll'));
  const ghost = document.querySelector('#ghost-overlay .ghost-text');
  const box = inp.getBoundingClientRect();
  const area = document.getElementById('input-area').getBoundingClientRect();
  const g = ghost.getClientRects()[0];
  return {
    viewport: window.innerHeight,
    inputBottom: box.bottom,
    inputTop: box.top,
    areaBottom: area.bottom,
    scrollable: inp.scrollHeight > inp.clientHeight + 1,
    overflowY: getComputedStyle(inp).overflowY,
    scrollTop: inp.scrollTop,
    ghostTop: g.top,
  };
}
"""


def test_long_draft_scrolls_inside_the_composer(browser, harness) -> None:
    """A draft taller than the window scrolls inside the textarea.

    The composer used to grow with every line, pushing the box (and
    its buttons) past the bottom of the window.  Now it stops at a
    share of the window and scrolls; the ghost overlay scrolls with
    it so a suggestion still sits after the last typed line.
    """
    _seed(harness, _LONG_DRAFT + _SUGGESTION, "ghost-chat", age=60)
    measured = _type_with_ghost(browser, harness, (1000, 700), _LONG_DRAFT, _LONG_DRAFT_JS)
    assert measured["scrollable"], measured
    assert measured["overflowY"] == "auto", measured
    assert measured["scrollTop"] > 0, measured
    assert measured["areaBottom"] <= measured["viewport"] + 0.5, measured
    assert measured["inputBottom"] - measured["inputTop"] <= measured["viewport"] / 2 + 1, measured
    # The suggestion follows the last line, which is scrolled into view.
    assert measured["inputTop"] <= measured["ghostTop"] < measured["inputBottom"], measured
