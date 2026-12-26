# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E tests: the mobile model picker is fully usable.

Two regressions on the remote webapp at phone widths, driven against
the production ``RemoteAccessServer`` + a real headless Chromium:

* ``#model-dropdown`` anchors to the model button's right edge (CSS
  ``right: 0``). On a narrow phone the button sits mid-row, so a 280px+
  dropdown used to poke past the LEFT viewport edge (185px off screen
  at 320px width) and the model list was clipped.  ``positionModelDD``
  in main.js now shifts the open dropdown right just enough to keep it
  fully inside the viewport, re-fitting on every re-render (search
  filtering, ``models`` refreshes).

* ``#model-name`` used to truncate from the END, hiding exactly the
  distinctive part of a long model name (variant/size/date). The label
  now renders as an RTL line with LRM-pinned LTR text, so a truncated
  name keeps its END visible and the ellipsis sits at the START.  The
  name is all the button shows: no icon stands before it.

The rows under test are real custom models saved in the session's
isolated ``$KISS_HOME`` (``save_custom_model``): the live server lists
them in its own ``models`` reply, and every test picks and filters them
through the real button, search field and rows.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import ExitStack
from pathlib import Path

import pytest
from playwright.sync_api import sync_playwright

from kiss.core.models.model_info import delete_custom_model, save_custom_model
from kiss.tests.conftest import goto_retrying_network_change
from kiss.tests.webapp.test_codex_task_panel_style import live_remote_server

# Every test row's name starts with this prefix, which no catalog model
# name contains: searching for it lists exactly the test rows among the
# catalog's hundreds, and searching for ``_PREFIX + "claude"`` a known
# subset of them.
_PREFIX = "zq-"
_LONG_SELECTED = _PREFIX + "claude-opus-4-5-20260114-thinking"
_SHORT_DIGIT_ENDING = _PREFIX + "claude-fable-5"
_MODEL_NAMES = [
    _PREFIX + "claude-ultra-long-model-name-with-many-qualifiers-20261199-128k",
    _SHORT_DIGIT_ENDING,
    _LONG_SELECTED,
    _PREFIX + "gpt-5.6-sol",
    _PREFIX + "gemini-3.5-pro-preview-super-long-name",
    _PREFIX + "grok-4.5-fast",
    _PREFIX + "deepseek-reasoner-v4",
    _PREFIX + "o5-mini-high",
    _PREFIX + "llama-4.5-maverick",
    _PREFIX + "mistral-large-3",
]

# A press on a row selects its model in the button's label, which is
# wrapped in two U+200E marks.
_LABEL_IS_JS = """
(name) => document.getElementById('model-name').textContent
  .replace(/\\u200e/g, '') === name
"""

_ROW_COUNT_IS_JS = """
(n) => document.querySelectorAll('#model-list .model-item').length === n
"""

_DROPDOWN_GEOMETRY_JS = """
() => {
  const r = document.getElementById('model-dropdown')
    .getBoundingClientRect();
  return {
    left: r.left, right: r.right, top: r.top, bottom: r.bottom,
    vw: window.innerWidth, vh: window.innerHeight,
    items: document.querySelectorAll('#model-list .model-item').length,
    // Touch targets: the shortest model row, the search field, and the
    // height floor of the "..." menu's rows (that menu is closed here).
    rowHeight: Math.min(...Array.from(
      document.querySelectorAll('#model-list .model-item'),
      row => row.getBoundingClientRect().height)),
    searchHeight: document.getElementById('model-search')
      .getBoundingClientRect().height,
    menuRowFloor: getComputedStyle(
      document.querySelector('.more-menu-item')).minHeight,
  };
}
"""

# The price's colour on the keyboard-selected row and on a row at rest,
# next to the colour of the icon text step.
_PRICE_COLOURS_JS = """
() => {
  const colour = (sel) => getComputedStyle(document.querySelector(sel)).color;
  const probe = document.createElement('i');
  probe.style.color = 'var(--icon)';
  document.getElementById('model-list').appendChild(probe);
  const icon = getComputedStyle(probe).color;
  probe.remove();
  return {
    selected: colour('#model-list .model-item.sel .model-cost'),
    rest: colour('#model-list .model-item:not(.sel) .model-cost'),
    icon: icon,
  };
}
"""

# Horizontal-scroll geometry of the model list: with overflow-x hidden
# and every name shrinking inside its row (.model-item-name), the list
# must never be horizontally scrollable, and a long name must ellipsize
# from the START (its end character stays inside the row box).
_LIST_GEOMETRY_JS = """
() => {
  const list = document.getElementById('model-list');
  const dd = document.getElementById('model-dropdown');
  const rows = Array.from(
    document.querySelectorAll('#model-list .model-item'));
  const longRow = rows.find(r =>
    r.textContent.includes('claude-ultra-long-model-name'));
  const name = longRow.querySelector('.model-item-name');
  const tn = name.firstChild;
  const at = (i) => {
    const r = document.createRange();
    r.setStart(tn, i); r.setEnd(tn, i + 1);
    return r.getBoundingClientRect();
  };
  const nameBox = name.getBoundingClientRect();
  return {
    listClientWidth: list.clientWidth,
    listScrollWidth: list.scrollWidth,
    listOverflowX: getComputedStyle(list).overflowX,
    ddWidth: dd.getBoundingClientRect().width,
    maxRowWidth: Math.max(
      ...rows.map(r => r.getBoundingClientRect().width)),
    nameClipped: name.scrollWidth > name.clientWidth,
    nameBoxLeft: nameBox.left, nameBoxRight: nameBox.right,
    firstLeft: at(1).left,
    lastRight: at(tn.length - 2).right,
    priceVisible: longRow.querySelector('.model-cost')
      .getBoundingClientRect().right <= dd.getBoundingClientRect().right,
  };
}
"""

# Character-level geometry of the model button's label: which end of the name
# survives the truncation. The label text is wrapped in two U+200E
# marks, so the first/last name characters sit at offsets 1 and
# length-2 of the text node.  `lead` is the room between the button's
# left padding and the name: what an icon before the name would take.
_LABEL_GEOMETRY_JS = """
() => {
  const name = document.getElementById('model-name');
  const tn = name.firstChild;
  const box = name.getBoundingClientRect();
  const button = document.getElementById('model-btn');
  const bs = getComputedStyle(button);
  const contentLeft = button.getBoundingClientRect().left
    + parseFloat(bs.borderLeftWidth) + parseFloat(bs.paddingLeft);
  const at = (i) => {
    const r = document.createRange();
    r.setStart(tn, i); r.setEnd(tn, i + 1);
    return r.getBoundingClientRect();
  };
  const first = at(1);
  const last = at(tn.length - 2);
  return {
    text: tn.textContent.replace(/\\u200e/g, ''),
    lead: box.left - contentLeft,
    boxLeft: box.left, boxRight: box.right,
    firstLeft: first.left, firstRight: first.right,
    lastLeft: last.left, lastRight: last.right,
    clientWidth: name.clientWidth, scrollWidth: name.scrollWidth,
  };
}
"""


@pytest.fixture
def custom_models() -> Iterator[None]:
    """Save the test rows as real custom models of the isolated test
    home (an unroutable endpoint: no test sends them a request) and
    delete them afterwards.  Each row's delete is registered right after
    its save succeeds, so a failed save midway still removes the rows
    saved before it, a row the fixture did not create is never deleted,
    and ExitStack runs every delete even when an earlier one fails."""
    with ExitStack() as cleanups:
        for name in _MODEL_NAMES:
            assert save_custom_model(name, endpoint="http://127.0.0.1:9/v1") is None
            cleanups.callback(_delete_custom_model_checked, name)
        yield


def _delete_custom_model_checked(name: str) -> None:
    """Delete the custom model *name*, failing on an error reply."""
    assert delete_custom_model(name) is None, name


def _open_page(browser, port: int, width: int, height: int):
    """Open the served webapp in a fresh page of the given viewport."""
    page = browser.new_page(
        ignore_https_errors=True,
        viewport={"width": width, "height": height},
    )
    goto_retrying_network_change(
        page, f"https://127.0.0.1:{port}/", wait_until="domcontentloaded"
    )
    return page


def _search(page, query: str, rows: int) -> None:
    """Open the dropdown via the real button if it is closed, type
    *query* into its search field and wait until the list shows *rows*
    model rows (the daemon's ``models`` reply may land after the open:
    it re-renders the list under the same search)."""
    if not page.is_visible("#model-dropdown.open"):
        page.click("#model-btn")
        page.wait_for_selector("#model-dropdown.open", state="visible")
    page.fill("#model-search", query)
    page.wait_for_function(_ROW_COUNT_IS_JS, arg=rows)


def _pick(page, name: str) -> None:
    """Select *name* through the real dropdown and wait for the button
    to show it."""
    _search(page, name, 1)
    page.click("#model-list .model-item")
    page.wait_for_function(_LABEL_IS_JS, arg=name)


def _assert_on_screen(
    geo: dict, label: str, items: int, margin: float = 8.0
) -> None:
    assert geo["items"] == items, (
        f"{label}: expected {items} rendered model rows; got {geo!r}"
    )
    assert geo["left"] >= margin, (
        f"{label}: dropdown clipped at the left viewport edge: {geo!r}"
    )
    assert geo["right"] <= geo["vw"] - margin, (
        f"{label}: dropdown clipped at the right viewport edge: {geo!r}"
    )
    assert geo["top"] >= 0 and geo["bottom"] <= geo["vh"] - margin, (
        f"{label}: dropdown clipped vertically, or at the window's lower edge: {geo!r}"
    )


@pytest.mark.timeout(180)
def test_mobile_model_dropdown_fully_visible(
    tmp_path: Path, custom_models: None
) -> None:
    """Served page + real Chromium at phone widths: the opened model
    dropdown sits fully inside the viewport (no clipping), including
    after a search-driven re-render, at 390px and at a cramped 320px;
    its rows and search field, like the "..." menu's rows, are 40px
    touch targets (``--menu-row-h`` of main.css under a finger)."""
    geos: dict[str, dict] = {}
    claude_rows = sum("claude" in n for n in _MODEL_NAMES)
    with live_remote_server(tmp_path) as port:
        with sync_playwright() as p:
            browser = p.chromium.launch(args=["--ignore-certificate-errors"])
            try:
                for width, height in [(390, 844), (320, 700)]:
                    page = _open_page(browser, port, width, height)
                    _search(page, _PREFIX, len(_MODEL_NAMES))
                    geos[f"{width}px"] = page.evaluate(_DROPDOWN_GEOMETRY_JS)
                    # A narrower search re-renders (and re-fits) the
                    # open list.
                    _search(page, _PREFIX + "claude", claude_rows)
                    geos[f"{width}px filtered"] = page.evaluate(
                        _DROPDOWN_GEOMETRY_JS
                    )
                    page.close()
            finally:
                browser.close()

    for label in ("390px", "320px"):
        _assert_on_screen(geos[label], label, items=len(_MODEL_NAMES))
        assert geos[label]["rowHeight"] >= 40, f"{label}: {geos[label]!r}"
        assert geos[label]["searchHeight"] >= 40, f"{label}: {geos[label]!r}"
        assert geos[label]["menuRowFloor"] == "40px", f"{label}: {geos[label]!r}"
        _assert_on_screen(
            geos[f"{label} filtered"],
            f"{label} after search re-render",
            items=claude_rows,
        )


@pytest.mark.timeout(180)
def test_model_button_label_truncates_from_start(
    tmp_path: Path, custom_models: None
) -> None:
    """A label too long for the capped mobile model button keeps the END
    of the model name visible and hides the START (leading ellipsis);
    a digit-ending name keeps left-to-right character order."""
    with live_remote_server(tmp_path) as port:
        with sync_playwright() as p:
            browser = p.chromium.launch(args=["--ignore-certificate-errors"])
            try:
                page = _open_page(browser, port, 390, 844)
                _pick(page, _LONG_SELECTED)
                overflowing = page.evaluate(_LABEL_GEOMETRY_JS)

                # Pick a short, digit-ending name: no truncation, and —
                # the bidi trap of the RTL-line trick — the characters
                # must stay in left-to-right order ("zq-claude-fable-5",
                # never "5-zq-claude-fable").
                _pick(page, _SHORT_DIGIT_ENDING)
                # At 390px the button caps at ~34px of text, so even this
                # short name truncates there; widen the window until
                # the button fits it whole for the character-order check.
                page.set_viewport_size({"width": 800, "height": 844})
                page.wait_for_function("() => window.innerWidth === 800")
                digits = page.evaluate(_LABEL_GEOMETRY_JS)
            finally:
                browser.close()

    assert overflowing["text"] == _LONG_SELECTED
    assert overflowing["scrollWidth"] > overflowing["clientWidth"], (
        f"the long name must overflow the capped button: {overflowing!r}"
    )
    assert overflowing["lastRight"] <= overflowing["boxRight"] + 1, (
        f"the END of a truncated model name must stay visible: "
        f"{overflowing!r}"
    )
    assert overflowing["firstLeft"] < overflowing["boxLeft"], (
        f"the START of a truncated model name must be the clipped "
        f"part (leading ellipsis): {overflowing!r}"
    )
    for shot in (overflowing, digits):
        assert shot["lead"] == pytest.approx(0, abs=0.5), (
            f"the model name must be all the button shows: {shot!r}"
        )

    assert digits["text"] == _SHORT_DIGIT_ENDING
    assert digits["scrollWidth"] <= digits["clientWidth"] + 1, (
        f"{_SHORT_DIGIT_ENDING!r} must fit the button untruncated: {digits!r}"
    )
    assert digits["firstLeft"] < digits["lastLeft"], (
        f"bidi reorder: the trailing digit of {_SHORT_DIGIT_ENDING!r} must "
        f"render at the RIGHT end of the button: {digits!r}"
    )


@pytest.mark.timeout(180)
def test_mobile_model_list_never_scrolls_horizontally(
    tmp_path: Path, custom_models: None
) -> None:
    """At phone widths the open model list is never horizontally
    scrollable: rows shrink long names (start-ellipsis) instead of
    widening the scroller, and the price stays inside the dropdown; on
    the fill of the keyboard-selected row the price takes the icon text
    step, stronger than the faint step of a row at rest."""
    geos: dict[str, dict] = {}
    prices: dict[str, dict] = {}
    with live_remote_server(tmp_path) as port:
        with sync_playwright() as p:
            browser = p.chromium.launch(args=["--ignore-certificate-errors"])
            try:
                for width, height in [(390, 844), (320, 700)]:
                    page = _open_page(browser, port, width, height)
                    _search(page, _PREFIX, len(_MODEL_NAMES))
                    geos[f"{width}px"] = page.evaluate(_LIST_GEOMETRY_JS)
                    page.focus("#model-search")
                    page.keyboard.press("ArrowDown")
                    page.wait_for_selector("#model-list .model-item.sel")
                    prices[f"{width}px"] = page.evaluate(_PRICE_COLOURS_JS)
                    page.close()
            finally:
                browser.close()

    for label, price in prices.items():
        assert price["selected"] == price["icon"] != price["rest"], (
            f"{label}: the selected row's price is not the icon step: "
            f"{price!r}"
        )
    for label, geo in geos.items():
        assert geo["listOverflowX"] == "hidden", f"{label}: {geo!r}"
        assert geo["listScrollWidth"] <= geo["listClientWidth"], (
            f"{label}: the model list is horizontally scrollable: {geo!r}"
        )
        assert geo["maxRowWidth"] <= geo["ddWidth"] + 1, (
            f"{label}: a row is wider than the dropdown: {geo!r}"
        )
        assert geo["priceVisible"], (
            f"{label}: the price fell off the dropdown's right edge: "
            f"{geo!r}"
        )
        # The 64-char name cannot fit a phone-width row: it must be
        # clipped, keeping its END on screen (leading ellipsis).
        assert geo["nameClipped"], (
            f"{label}: the long name unexpectedly fits, so this test "
            f"no longer exercises truncation: {geo!r}"
        )
        assert geo["lastRight"] <= geo["nameBoxRight"] + 1, (
            f"{label}: the END of the long name must stay visible: "
            f"{geo!r}"
        )
        assert geo["firstLeft"] < geo["nameBoxLeft"], (
            f"{label}: the START of the long name must be the clipped "
            f"part: {geo!r}"
        )
