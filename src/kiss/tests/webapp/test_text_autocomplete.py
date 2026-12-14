# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E tests: the autocomplete of the text boxes other than the composer.

``media/textAutocomplete.js`` serves the text box that has the keyboard:
grey ghost text from the daemon's ``complete`` command, a list of the
users' e-mail addresses after ``@``, and the composer's on/off button
over the right end of the box, all in one layer that floats over the
page.

The production RemoteAccessServer serves the page to a real headless
Chromium, and the tests measure element boxes; nothing is judged from a
picture:

* typing in the Chats panel's search box asks the real daemon, whose
  answer (a task of the history) is painted where the typed text ends
  and is taken with Tab;
* the button lies inside the box, clear of the box's own button that
  clears the search, looks like the composer's button, turns the ghost
  text of that kind of box off for good (``localStorage``) and leaves
  the keyboard in the box; Ctrl+Space does the same;
* the search box of the model list, which keeps its events from the
  page and closes on a press outside it, is served all the same, and a
  press of the button leaves the list open;
* ``@`` lists the users' addresses under the box, inside the window,
  and Enter puts the marked one in place of the word;
* in a box of several lines the ghost text starts where the wrapped
  text ends, and the button moves out of the box once the text reaches
  under it;
* the layer follows a box the page moves with no scroll and no resize
  (a row put over it, a row that grows under the pointer);
* while the box is scrolled out of view the layer is gone and the keys
  are the box's own again, and the layer is gone for good once the box
  has left the page.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import pytest
from playwright.sync_api import Page, sync_playwright

from kiss.agents.sorcar import persistence
from kiss.tests.conftest import goto_retrying_network_change
from kiss.tests.webapp.test_codex_task_panel_style import _start_live_server

_TASK = "Refactor the session manager so every reconnect replays the pending events"
_TYPED = "Refactor the sess"

# Where the box `sel` is, where the copy of its text puts the ghost
# text, where a div with the box's text layout puts the text after the
# typed one (the usual way to find a caret), and where the button and
# the list are.
_MEASURE_JS = r"""
(sel) => {
  const box = document.querySelector(sel);
  const rect = el => {
    const r = el.getBoundingClientRect();
    return {left: r.left, top: r.top, right: r.right, bottom: r.bottom,
            width: r.width, height: r.height};
  };
  const layer = document.querySelector('.kiss-ta-layer');
  const ghost = layer.querySelector('.ghost-text');
  const button = layer.querySelector('.kiss-ta-btn');
  const list = layer.querySelector('.kiss-ta-list');
  const cs = getComputedStyle(box);
  const mirror = document.createElement('div');
  const MIRRORED = [
    'padding-top', 'padding-right', 'padding-bottom', 'padding-left',
    'border-top-width', 'border-right-width', 'border-bottom-width',
    'border-left-width', 'font-family', 'font-size', 'font-style',
    'font-variant', 'font-weight', 'font-stretch', 'line-height',
    'letter-spacing', 'word-spacing', 'text-transform', 'text-indent',
    'tab-size', 'direction',
  ];
  for (const p of MIRRORED) mirror.style.setProperty(p, cs.getPropertyValue(p));
  const at = box.getBoundingClientRect();
  const line = box.tagName === 'INPUT';
  const borders = parseFloat(cs.borderLeftWidth) + parseFloat(cs.borderRightWidth);
  Object.assign(mirror.style, {
    position: 'fixed', margin: '0', visibility: 'hidden', borderStyle: 'solid',
    left: at.left - box.scrollLeft + 'px', top: at.top - box.scrollTop + 'px',
    boxSizing: 'border-box',
    whiteSpace: line ? 'pre' : 'pre-wrap', overflowWrap: 'break-word',
    width: line ? 'auto' : box.clientWidth + borders + 'px',
  });
  // The typed text and a stop after it: the caret is where the text
  // ends (a letter put there instead would be kerned to the last one).
  mirror.textContent = box.value + '|';
  document.body.appendChild(mirror);
  const at_ = document.createRange();
  at_.setStart(mirror.firstChild, box.value.length);
  at_.setEnd(mirror.firstChild, box.value.length + 1);
  const caret = at_.getClientRects()[0];
  const first = document.createRange();
  first.setStart(mirror.firstChild, 0);
  first.setEnd(mirror.firstChild, 1);
  const lines = Math.round(
    (caret.top - first.getClientRects()[0].top) / parseFloat(cs.lineHeight)) + 1;
  mirror.remove();
  // How far from the layer's left end the ghost text is cut.
  const cut = /polygon\(0px 0px, ([\d.]+)px/.exec(
    getComputedStyle(layer.querySelector('.kiss-ta-ghost')).clipPath);
  const ghostAt = ghost && ghost.textContent ? ghost.getClientRects()[0] : null;
  const center = button.getBoundingClientRect();
  const hit = document.elementFromPoint(
    center.left + center.width / 2, center.top + center.height / 2);
  const clear = box.parentElement.querySelector('.search-clear-btn');
  return {
    box: rect(box),
    value: box.value,
    focused: document.activeElement === box,
    layerShown: getComputedStyle(layer).display !== 'none' && !layer.hidden,
    ghost: ghost ? ghost.textContent : '',
    ghostAt: ghostAt && {left: ghostAt.left, top: ghostAt.top, height: ghostAt.height},
    ghostColor: ghost ? getComputedStyle(ghost).color : '',
    caret: {left: caret.left, top: caret.top, height: caret.height},
    lines: lines,
    button: rect(button),
    buttonLabel: button.getAttribute('aria-label'),
    buttonOff: button.classList.contains('is-off'),
    buttonHit: hit === button || button.contains(hit),
    ghostCut: cut ? at.left + parseFloat(cut[1]) : null,
    clear: clear && getComputedStyle(clear).display !== 'none' ? rect(clear) : null,
    listShown: !list.hidden,
    list: rect(list),
    rows: Array.from(list.querySelectorAll('.ac-item')).map(
      row => row.dataset.text + (row.classList.contains('sel') ? '*' : '')),
    window: {width: innerWidth, height: innerHeight},
  };
}
"""

# How the button `sel` looks once its colours have settled: what the
# style sheet gives it, its icon, and whether the icon is struck through.
_LOOK_JS = r"""
async (sel) => {
  const button = document.querySelector(sel);
  await Promise.all(button.getAnimations().map(animation => animation.finished));
  const cs = getComputedStyle(button);
  const mark = button.querySelector('.autocomplete-off-mark');
  return {
    color: cs.color, background: cs.backgroundColor, cursor: cs.cursor,
    radius: cs.borderRadius, border: cs.borderTopWidth,
    icon: button.innerHTML.replace(/\s+/g, ' ').trim(),
    struck: getComputedStyle(mark).display !== 'none',
  };
}
"""

# Whether the app's tooltip is open and says `text`.
_TOOLTIP_JS = """
(text) => {
  const tip = document.getElementById('custom-tooltip');
  return tip.classList.contains('visible') && tip.textContent === text;
}
"""

# A box of several lines, and one of one line in a list that scrolls,
# as any script of the page may add them.
_ADD_BOXES_JS = """
() => {
  const note = document.createElement('textarea');
  note.id = 'e2e-note';
  note.rows = 3;
  Object.assign(note.style, {
    position: 'fixed', left: '500px', top: '300px', width: '260px',
    zIndex: '300', font: '14px/1.5 sans-serif', padding: '6px 8px',
  });
  document.body.appendChild(note);
  const scroller = document.createElement('div');
  scroller.id = 'e2e-scroller';
  Object.assign(scroller.style, {
    position: 'fixed', left: '800px', top: '300px', width: '240px',
    height: '120px', overflow: 'auto', zIndex: '300',
  });
  const name = document.createElement('input');
  name.id = 'e2e-name';
  name.type = 'text';
  name.style.width = '160px';
  const filler = document.createElement('div');
  filler.style.height = '600px';
  scroller.append(name, filler);
  document.body.appendChild(scroller);
}
"""


# A row of 40px put over the box of one line of _ADD_BOXES_JS; under
# the pointer it is of 60px, by a style rule alone.
_ADD_ROW_JS = """
() => {
  const style = document.createElement('style');
  style.textContent = '#e2e-row { height: 40px; } #e2e-row:hover { height: 60px; }';
  document.head.appendChild(style);
  const row = document.createElement('div');
  row.id = 'e2e-row';
  document.getElementById('e2e-scroller').prepend(row);
}
"""

# Whether the layer lies exactly over the box `sel`.
_LAYER_OVER_BOX_JS = """
(sel) => {
  const box = document.querySelector(sel).getBoundingClientRect();
  const layer = document.querySelector('.kiss-ta-layer').getBoundingClientRect();
  return ['left', 'top', 'width', 'height'].every(side => layer[side] === box[side]);
}
"""


def _open(page: Page, port: object) -> None:
    """Load the app and wait until its daemon put the keyboard into the composer.

    The daemon answers a page's ``ready`` with ``focusInput``; a box
    focused before that would lose the keyboard to the composer.
    """
    goto_retrying_network_change(page, f"https://127.0.0.1:{port}/", wait_until="load")
    page.wait_for_function("() => window.TextAutocomplete && window._testApi")
    page.wait_for_function(
        "() => document.activeElement && document.activeElement.id === 'task-input'",
        timeout=60000,
    )


def _measure(page: Page, sel: str) -> dict[str, Any]:
    """Measure the box *sel* and what the layer shows for it."""
    measured: dict[str, Any] = page.evaluate(_MEASURE_JS, sel)
    return measured


def _overlap(a: dict[str, float], b: dict[str, float]) -> bool:
    """Whether the boxes *a* and *b* share a point."""
    return (
        a["left"] < b["right"] and b["left"] < a["right"]
        and a["top"] < b["bottom"] and b["top"] < a["bottom"]
    )


def _inside(inner: dict[str, float], outer: dict[str, float]) -> bool:
    """Whether the box *inner* lies inside *outer* (half a pixel of rounding)."""
    return (
        inner["left"] >= outer["left"] - 0.5 and inner["right"] <= outer["right"] + 0.5
        and inner["top"] >= outer["top"] - 0.5 and inner["bottom"] <= outer["bottom"] + 0.5
    )


@pytest.mark.timeout(240)
def test_text_boxes_complete_from_the_daemon_and_the_users(tmp_path: Path) -> None:
    task_id, _ = persistence._add_task(_TASK)
    persistence._save_task_result("done", task_id=task_id)
    ready = threading.Event()
    done = threading.Event()
    state: dict[str, object] = {}
    thread = threading.Thread(
        target=_start_live_server, args=(tmp_path, ready, done, state), daemon=True,
    )
    thread.start()
    try:
        assert ready.wait(30), "RemoteAccessServer failed to start"
        startup_error = state.get("error")
        if isinstance(startup_error, BaseException):
            raise AssertionError("RemoteAccessServer startup failed") from startup_error
        with sync_playwright() as p:
            browser = p.chromium.launch(args=["--ignore-certificate-errors"])
            try:
                page = browser.new_page(
                    ignore_https_errors=True, viewport={"width": 1400, "height": 900},
                )
                _open(page, state["port"])
                _search_box_completes_from_the_history(page)
                _button_turns_the_ghost_text_off(page)
                _model_list_keeps_its_search_box(page)
                _at_lists_the_users(page)
                _box_of_several_lines(page)
                _layer_follows_and_leaves_with_the_box(page)
            finally:
                browser.close()
    finally:
        done.set()
        thread.join(timeout=30)
        persistence._delete_task(task_id)
    assert not thread.is_alive(), "RemoteAccessServer failed to stop"


def _search_box_completes_from_the_history(page: Page) -> None:
    """The daemon's answer is painted where the typed text ends; Tab takes it."""
    page.click("#history-search")
    page.keyboard.type(_TYPED)
    page.wait_for_function(
        "() => (document.querySelector('.kiss-ta-ghost .ghost-text') || {}).textContent"
    )
    shown = _measure(page, "#history-search")
    assert shown["value"] == _TYPED
    assert _TYPED + shown["ghost"] == _TASK, shown
    assert shown["layerShown"], shown
    assert abs(shown["ghostAt"]["left"] - shown["caret"]["left"]) <= 0.5, shown
    # A box of one line sets its text in the middle of its height.
    middle = shown["ghostAt"]["top"] + shown["ghostAt"]["height"] / 2
    assert abs(middle - (shown["box"]["top"] + shown["box"]["bottom"]) / 2) <= 1, shown
    assert shown["ghostColor"] != "rgba(0, 0, 0, 0)", shown
    page.keyboard.press("Tab")
    taken = _measure(page, "#history-search")
    assert taken["value"] == _TASK, taken
    assert taken["focused"], taken


def _button_turns_the_ghost_text_off(page: Page) -> None:
    """The button is in the box, beside the box's own, and its press sticks."""
    page.fill("#history-search", "")
    page.keyboard.type("Refactor")
    page.wait_for_function(
        "() => (document.querySelector('.kiss-ta-ghost .ghost-text') || {}).textContent"
    )
    on = _measure(page, "#history-search")
    assert on["buttonLabel"] == "Turn off autocomplete" and not on["buttonOff"], on
    assert on["buttonHit"], on
    assert abs(on["ghostAt"]["left"] - on["caret"]["left"]) <= 0.5, on
    # In the box, left of the box's own button, and the long ghost
    # text ends where the button starts.
    assert _inside(on["button"], on["box"]), on
    assert on["clear"] is not None, on
    assert on["button"]["right"] <= on["clear"]["left"], on
    assert on["ghostCut"] is not None, on
    assert abs(on["ghostCut"] - on["button"]["left"]) <= 0.5, on
    # The composer's button, in a box (the pointer is over neither).
    look = page.evaluate(_LOOK_JS, ".kiss-ta-btn")
    assert look == page.evaluate(_LOOK_JS, "#input-autocomplete-btn"), look
    assert not look["struck"] and look["color"] != "rgba(0, 0, 0, 0)", look
    box = on["button"]
    # Its tooltip is the app's, and says what a press does and which
    # keys do the same.
    page.mouse.move(box["left"] + box["width"] / 2, box["top"] + box["height"] / 2)
    page.wait_for_function(_TOOLTIP_JS, arg="Turn off autocomplete (Ctrl+Space)")
    page.mouse.click(box["left"] + box["width"] / 2, box["top"] + box["height"] / 2)
    off = _measure(page, "#history-search")
    assert off["buttonLabel"] == "Turn on autocomplete" and off["buttonOff"], off
    page.wait_for_function(_TOOLTIP_JS, arg="Turn on autocomplete (Ctrl+Space)")
    assert page.evaluate(_LOOK_JS, ".kiss-ta-btn")["struck"]
    assert off["focused"] and off["ghost"] == "", off
    assert page.evaluate("() => localStorage.getItem('kissAutocomplete:history-search')") == "off"
    page.keyboard.type(" the")
    page.wait_for_timeout(700)
    assert _measure(page, "#history-search")["ghost"] == ""
    page.mouse.click(box["left"] + box["width"] / 2, box["top"] + box["height"] / 2)
    again = _measure(page, "#history-search")
    assert again["buttonLabel"] == "Turn off autocomplete" and again["focused"], again
    assert page.evaluate("() => localStorage.getItem('kissAutocomplete:history-search')") == "on"
    # Ctrl+Space in the box does what a press of the button does, and
    # types nothing.
    page.keyboard.press("Control+Space")
    keyed = _measure(page, "#history-search")
    assert keyed["buttonOff"] and keyed["focused"], keyed
    assert keyed["value"] == again["value"], keyed
    page.keyboard.press("Control+Space")
    assert not _measure(page, "#history-search")["buttonOff"]


def _model_list_keeps_its_search_box(page: Page) -> None:
    """The model list's search box completes, and its button leaves the list open."""
    page.click("#model-btn")
    page.wait_for_function("() => document.activeElement.id === 'model-search'")
    page.keyboard.type(_TYPED)
    page.wait_for_function(
        "() => (document.querySelector('.kiss-ta-ghost .ghost-text') || {}).textContent"
    )
    shown = _measure(page, "#model-search")
    assert _TYPED + shown["ghost"] == _TASK, shown
    assert shown["buttonHit"] and _inside(shown["button"], shown["box"]), shown
    box = shown["button"]
    page.mouse.click(box["left"] + box["width"] / 2, box["top"] + box["height"] / 2)
    pressed = _measure(page, "#model-search")
    assert pressed["buttonOff"] and pressed["focused"], pressed
    assert pressed["value"] == _TYPED and pressed["ghost"] == "", pressed
    is_open = "() => document.getElementById('model-dropdown').classList.contains('open')"
    assert page.evaluate(is_open)
    # With nothing offered, Escape is the list's: it closes.
    page.keyboard.press("Escape")
    assert not page.evaluate(is_open)


def _at_lists_the_users(page: Page) -> None:
    """``@`` opens the users' addresses under the box; Enter takes the marked one."""
    page.evaluate(
        "() => window.TextAutocomplete.setPeople("
        "['bob@example.org', 'ann@example.org', 'bo@example.org'])"
    )
    page.fill("#history-search", "")
    page.keyboard.type("from @bo")
    listed = _measure(page, "#history-search")
    assert listed["listShown"], listed
    assert listed["rows"] == ["bo@example.org*", "bob@example.org"], listed
    assert listed["list"]["top"] >= listed["box"]["bottom"], listed
    assert listed["list"]["left"] >= 0, listed
    assert listed["list"]["right"] <= listed["window"]["width"], listed
    assert listed["list"]["height"] > 40, listed
    page.keyboard.press("ArrowDown")
    page.keyboard.press("Enter")
    taken = _measure(page, "#history-search")
    assert taken["value"] == "from bob@example.org", taken
    assert not taken["listShown"] and taken["focused"], taken
    page.fill("#history-search", "")


def _box_of_several_lines(page: Page) -> None:
    """Wrapped text: the ghost text follows it, the button leaves once reached."""
    page.evaluate(_ADD_BOXES_JS)
    page.click("#e2e-note")
    empty = _measure(page, "#e2e-note")
    # The top right corner of the box.
    assert _inside(empty["button"], empty["box"]), empty
    assert empty["button"]["top"] - empty["box"]["top"] < 8, empty
    assert empty["box"]["right"] - empty["button"]["right"] < 8, empty
    page.keyboard.type(_TASK[:52])
    page.wait_for_function(
        "() => (document.querySelector('.kiss-ta-ghost .ghost-text') || {}).textContent"
    )
    wrapped = _measure(page, "#e2e-note")
    assert wrapped["lines"] == 2, wrapped
    assert _TASK[:52] + wrapped["ghost"] == _TASK, wrapped
    assert abs(wrapped["ghostAt"]["left"] - wrapped["caret"]["left"]) <= 0.5, wrapped
    assert abs(wrapped["ghostAt"]["top"] - wrapped["caret"]["top"]) <= 0.5, wrapped
    assert _inside(wrapped["button"], wrapped["box"]), wrapped
    # A first line that is full reaches under the button: it moves
    # out, over the box's corner, and is pressed there as well.
    page.fill("#e2e-note", "")
    page.keyboard.type("W" * 60)
    full = _measure(page, "#e2e-note")
    assert full["lines"] >= 2, full
    assert full["button"]["bottom"] <= full["box"]["top"] + 0.5, full
    assert abs(full["button"]["right"] - full["box"]["right"]) <= 0.5, full
    assert full["buttonHit"] and full["ghostCut"] is None, full
    page.mouse.click(full["button"]["left"] + 12, full["button"]["top"] + 12)
    off = _measure(page, "#e2e-note")
    assert off["buttonOff"] and off["focused"], off
    assert page.evaluate("() => localStorage.getItem('kissAutocomplete:e2e-note')") == "off"


def _layer_follows_and_leaves_with_the_box(page: Page) -> None:
    """The layer stays over a box the page moves, and is gone with a box out of view."""
    page.click("#e2e-name")
    # The pointer rests away from the row that comes next.
    page.mouse.move(700, 700)
    before = _measure(page, "#e2e-name")
    assert before["layerShown"], before
    # A row added above the box: no scroll and no resize tells of it.
    page.evaluate(_ADD_ROW_JS)
    page.wait_for_function(_LAYER_OVER_BOX_JS, arg="#e2e-name")
    moved = _measure(page, "#e2e-name")
    assert moved["box"]["top"] == before["box"]["top"] + 40, moved
    assert _inside(moved["button"], moved["box"]), moved
    # The row grows under the pointer and shrinks when the pointer has
    # left it: no change of the page tells of either.
    page.hover("#e2e-row")
    page.wait_for_function(_LAYER_OVER_BOX_JS, arg="#e2e-name")
    grown = _measure(page, "#e2e-name")
    assert grown["box"]["top"] == before["box"]["top"] + 60, grown
    assert _inside(grown["button"], grown["box"]), grown
    page.mouse.move(700, 700)
    page.wait_for_function(_LAYER_OVER_BOX_JS, arg="#e2e-name")
    assert _measure(page, "#e2e-name")["box"]["top"] == moved["box"]["top"]

    # Scrolled out of view with its list open: nothing floats over the
    # page, and Enter is the box's own (it takes no address nobody sees).
    page.keyboard.type("@bo")
    assert _measure(page, "#e2e-name")["rows"] == ["bo@example.org*", "bob@example.org"]
    gone = "() => getComputedStyle(document.querySelector('.kiss-ta-layer')).display === 'none'"
    page.evaluate("() => { document.getElementById('e2e-scroller').scrollTop = 300; }")
    page.wait_for_function(gone)
    page.keyboard.press("Enter")
    assert page.input_value("#e2e-name") == "@bo"
    # Nor is Ctrl+Space the button's while nobody sees the button.
    page.keyboard.press("Control+Space")
    assert page.evaluate("() => localStorage.getItem('kissAutocomplete:e2e-name')") is None
    # Back in view, the list is back, and Enter takes the marked address.
    page.evaluate("() => { document.getElementById('e2e-scroller').scrollTop = 0; }")
    page.wait_for_function("() => !document.querySelector('.kiss-ta-list').hidden")
    assert _measure(page, "#e2e-name")["layerShown"]
    page.keyboard.press("Enter")
    assert page.input_value("#e2e-name") == "bo@example.org"

    page.evaluate("() => document.getElementById('e2e-name').remove()")
    page.wait_for_function(gone)
