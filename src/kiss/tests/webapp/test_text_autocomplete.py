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
  are the box's own again; it stays where the box was when the list
  around the box is not displayed any more, is closed at once (no
  press, no key) when that list leaves by the page's helper, and is
  gone for good once the box has left the page;
* the layer comes and leaves by a fade (``window.KissPresence``): it
  says "hidden" at once, a picture of it (its list of addresses
  included) fades where it left, also while the layer comes to the
  next box, and nothing fades where motion is unwanted.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from playwright.sync_api import Page, sync_playwright

from kiss.agents.sorcar import persistence
from kiss.tests.conftest import goto_retrying_network_change
from kiss.tests.webapp.test_codex_task_panel_style import live_remote_server
from kiss.tests.webapp.test_history_filter_menu import PHONE_UA

_TASK = "Refactor the session manager so every reconnect replays the pending events"
_TYPED = "Refactor the sess"

# Where the box `sel` is, where the copy of its text puts the ghost
# text, where a div with the box's text layout puts the text after the
# typed one (the usual way to find a caret), and where the button and
# the list are.  The layer is the one that is not leaving: a picture it
# left at an earlier box fades for a moment yet, and stands before the
# layer in the page once the page has added something behind it (as
# _ADD_BOXES_JS does, within that moment on a fast machine).
_MEASURE_JS = r"""
(sel) => {
  const box = document.querySelector(sel);
  const rect = el => {
    const r = el.getBoundingClientRect();
    return {left: r.left, top: r.top, right: r.right, bottom: r.bottom,
            width: r.width, height: r.height};
  };
  const layer = document.querySelector('.kiss-ta-layer:not([data-leaving])');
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

# The frames in which the layer was not over the box `sel` while a script
# glided the box to the place a taller row gave it (a transform, which
# tells of nothing: no event, no change of the page), in a list that
# keeps an animation long over in effect: how far off it was in each.
# A frame is read in a task of its own, when its callbacks have all run.
_GLIDE_JS = """
async (sel) => {
  const box = document.querySelector(sel);
  const layer = document.querySelector('.kiss-ta-layer');
  const row = document.getElementById('e2e-row');
  const kept = box.parentElement.animate({opacity: [1, 1]}, {duration: 1, fill: 'forwards'});
  await kept.finished;
  row.style.height = '80px';
  const glide = box.animate({transform: ['translateY(-40px)', 'none']}, {duration: 300});
  const off = [];
  while (glide.playState === 'running') {
    await new Promise(requestAnimationFrame);
    await new Promise(setTimeout);
    const gap = layer.getBoundingClientRect().top - box.getBoundingClientRect().top;
    if (Math.abs(gap) > 0.5) off.push(gap);
  }
  kept.cancel();
  row.style.height = '';
  return off;
}
"""

# How many frames are asked for in half a second after the page changed
# next to the box `sel`: with nothing else going on, and while an
# animation that never ends runs on what holds the box and moves nothing
# (the app's backdrop drifts so for as long as a task runs).
_ENDLESS_JS = """
async (sel) => {
  const box = document.querySelector(sel);
  const row = document.getElementById('e2e-row');
  const ask = window.requestAnimationFrame;
  let asked = 0;
  window.requestAnimationFrame = callback => {
    asked += 1;
    return ask.call(window, callback);
  };
  const counts = [];
  for (const endless of [false, true]) {
    const drift = box.parentElement.animate(
      {opacity: [1, 0.99]}, {duration: 1000, iterations: endless ? Infinity : 1});
    if (!endless) drift.finish();
    asked = 0;
    row.dataset.e2e = String(endless);
    await new Promise(resolve => setTimeout(resolve, 500));
    counts.push(asked);
    drift.cancel();
  }
  window.requestAnimationFrame = ask;
  delete row.dataset.e2e;
  return counts;
}
"""

# What is drawn of the layer (the layer, or the picture it left) in each
# of the `frames` frames after the box `sel` took or lost the keyboard
# (`act`: 'focus' or 'blur'): its opacity, null where nothing is, and how
# many lists of addresses; and whether the layer and its list said
# "hidden" in the instant of the act.
_FADE_JS = """
([sel, act, frames]) => new Promise(resolve => {
  const layer = document.querySelector('.kiss-ta-layer');
  const drawn = el => el.getClientRects().length > 0;
  const seen = [];
  const lists = [];
  const look = () => {
    const shown = Array.from(document.querySelectorAll('.kiss-ta-layer')).find(drawn);
    seen.push(shown ? Number(getComputedStyle(shown).opacity) : null);
    lists.push(Array.from(document.querySelectorAll('.kiss-ta-list')).filter(drawn).length);
    if (seen.length < frames) requestAnimationFrame(look);
    else resolve({seen, lists, hidden, listHidden});
  };
  document.querySelector(sel)[act]();
  const hidden = layer.hidden;
  const listHidden = layer.querySelector('.kiss-ta-list').hidden;
  requestAnimationFrame(look);
})
"""

# The keyboard goes from the served box to the box `sel`: where every
# layer or picture of one that is drawn stands in each of the `frames`
# frames after, how opaque it is and whether it is closed off, in the
# order the page finds them; where the two boxes are; and what the
# picture says of itself.
_MOVE_JS = """
([sel, frames]) => new Promise(resolve => {
  const left = el => Math.round(el.getBoundingClientRect().left);
  const seen = [];
  const look = () => {
    seen.push(Array.from(document.querySelectorAll('.kiss-ta-layer'))
      .filter(el => el.getClientRects().length > 0)
      .map(el => [left(el), Number(getComputedStyle(el).opacity), el.inert]));
    if (seen.length < frames) requestAnimationFrame(look);
    else resolve({seen, from, to, picture});
  };
  const from = left(document.activeElement);
  document.querySelector(sel).focus();
  const to = left(document.activeElement);
  const copy = document.querySelector('.kiss-ta-layer[data-leaving]');
  const picture = copy && {
    aria: copy.getAttribute('aria-hidden'),
    ids: copy.querySelectorAll('[id], [name]').length + copy.id.length,
  };
  requestAnimationFrame(look);
})
"""

# The served box of the list that scrolls goes under the list's edge in
# one step and then, the fade of what the layer shows held, far beyond
# it while it is locked and unlocked (which repaints the layer): how
# many fades run on what is drawn of the layer (the layer, or the
# picture it left), and how far that went on with the box after each.
# A picture the layer left at an earlier box has faded before.
_AWAY_JS = """
async () => {
  const frame = () => new Promise(requestAnimationFrame);
  const scroller = document.getElementById('e2e-scroller');
  const box = document.getElementById('e2e-name');
  const layer = document.querySelector('.kiss-ta-layer');
  const drawn = () => Array.from(document.querySelectorAll('.kiss-ta-layer'))
    .find(el => el.getClientRects().length > 0);
  const top = () => drawn().getBoundingClientRect().top;
  while (document.querySelector('.kiss-ta-layer[data-leaving]')) await frame();
  const from = top();
  let rode = 0;
  scroller.scrollTop = 60;
  while (!layer.classList.contains('kiss-ta-away')) {
    await frame();
    rode = Math.max(rode, Math.abs(top() - from));
  }
  const fades = drawn().getAnimations();
  fades.forEach(fade => fade.pause());
  const left = top();
  scroller.scrollTop = 300;
  box.readOnly = true;
  await frame();
  await frame();
  box.readOnly = false;
  await frame();
  const repainted = Math.abs(top() - left);
  fades.forEach(fade => fade.finish());
  return {fades: fades.length, rode: rode, repainted: repainted};
}
"""

# The list around the served box is not displayed any more: how far what
# is drawn of the layer went from where it stood until nothing of it was
# drawn.  The list is displayed again then, and the box has the keyboard.
_UNDRAWN_JS = """
async () => {
  const frame = () => new Promise(requestAnimationFrame);
  const scroller = document.getElementById('e2e-scroller');
  const drawn = () => Array.from(document.querySelectorAll('.kiss-ta-layer'))
    .find(el => el.getClientRects().length > 0);
  while (document.querySelector('.kiss-ta-layer[data-leaving]')) await frame();
  const from = drawn().getBoundingClientRect().top;
  let rode = 0;
  scroller.style.display = 'none';
  for (let shown = drawn(); shown; shown = drawn()) {
    rode = Math.max(rode, Math.abs(shown.getBoundingClientRect().top - from));
    await frame();
  }
  scroller.style.display = '';
  document.getElementById('e2e-name').focus();
  return rode;
}
"""

# The list around the served box leaves by the page's helper, which
# closes it off: whether the layer said "hidden" before anything else
# could be pressed, and what a press on its button and Ctrl+Space in the
# box made of the setting then.  The list is back then, and the box has
# the keyboard.
_CLOSED_OFF_JS = """
async () => {
  const frame = () => new Promise(requestAnimationFrame);
  const scroller = document.getElementById('e2e-scroller');
  const box = document.getElementById('e2e-name');
  const layer = document.querySelector('.kiss-ta-layer');
  window.KissPresence.leave(scroller, el => { el.hidden = true; });
  await Promise.resolve();
  const hidden = layer.hidden;
  layer.querySelector('.kiss-ta-btn').click();
  box.dispatchEvent(new KeyboardEvent('keydown', {key: ' ', ctrlKey: true, bubbles: true}));
  const setting = localStorage.getItem('kissAutocomplete:e2e-name');
  while (scroller.inert) await frame();
  scroller.hidden = false;
  box.focus();
  return {hidden, setting};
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


def _inside(inner: dict[str, float], outer: dict[str, float]) -> bool:
    """Whether the box *inner* lies inside *outer* (half a pixel of rounding)."""
    return (
        inner["left"] >= outer["left"] - 0.5 and inner["right"] <= outer["right"] + 0.5
        and inner["top"] >= outer["top"] - 0.5 and inner["bottom"] <= outer["bottom"] + 0.5
    )


@pytest.mark.timeout(240)
def test_text_boxes_complete_from_the_daemon_and_the_users(tmp_path: Path) -> None:
    task_id, _ = persistence._add_task(_TASK)
    try:
        persistence._save_task_result("done", task_id=task_id)
        with live_remote_server(tmp_path) as port, sync_playwright() as p:
            browser = p.chromium.launch(args=["--ignore-certificate-errors"])
            try:
                page = browser.new_page(
                    ignore_https_errors=True, viewport={"width": 1400, "height": 900},
                )
                _open(page, port)
                _search_box_completes_from_the_history(page)
                _button_turns_the_ghost_text_off(page)
                _model_list_keeps_its_search_box(page)
                _at_lists_the_users(page)
                _box_of_several_lines(page)
                _layer_follows_and_leaves_with_the_box(page)
                _layer_comes_and_leaves_by_a_fade(page)
                phone = browser.new_page(
                    ignore_https_errors=True, viewport={"width": 390, "height": 844},
                    is_mobile=True, has_touch=True, user_agent=PHONE_UA,
                )
                _button_leaves_a_finger_the_button_beside_it(phone, port)
            finally:
                browser.close()
    finally:
        persistence._delete_task(task_id)


# From now on, in every frame the ghost text is shown in: how opaque it
# is drawn, since it came.
_WATCH_GHOST_JS = """
() => {
  window.__ghostSeen = [];
  const look = () => {
    const ghost = document.querySelector('.kiss-ta-ghost .ghost-text');
    if (ghost && ghost.textContent)
      window.__ghostSeen.push(Number(getComputedStyle(ghost).opacity));
    else window.__ghostSeen = [];
    requestAnimationFrame(look);
  };
  requestAnimationFrame(look);
}
"""


def _search_box_completes_from_the_history(page: Page) -> None:
    """The daemon's answer fades in where the typed text ends; Tab takes it."""
    page.click("#history-search")
    page.evaluate(_WATCH_GHOST_JS)
    page.keyboard.type(_TYPED)
    page.wait_for_function("() => window.__ghostSeen.at(-1) === 1")
    # No keystroke brings the answer: it is not there at once.
    seen = page.evaluate("window.__ghostSeen")
    assert seen[0] < 1 and seen == sorted(seen), seen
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
    # A script glides the box to its place: the layer is over it in every frame.
    assert page.evaluate(_GLIDE_JS, "#e2e-name") == []
    page.wait_for_function(_LAYER_OVER_BOX_JS, arg="#e2e-name")
    # An animation that never ends is no glide: the layer does not look
    # again in every frame (30 more in half a second) for as long as it runs.
    at_rest, drifting = page.evaluate(_ENDLESS_JS, "#e2e-name")
    assert drifting - at_rest < 10, (at_rest, drifting)
    page.wait_for_function(_LAYER_OVER_BOX_JS, arg="#e2e-name")

    # A box that goes under the edge of its list: what the layer showed
    # fades where the box was last seen.  It does not ride on over the
    # edge with the box, not for the one frame before the browser tells
    # that the box is gone, nor when the layer is repainted meanwhile.
    assert page.evaluate(_AWAY_JS) == {"fades": 1, "rode": 0, "repainted": 0}
    page.evaluate("() => { document.getElementById('e2e-scroller').scrollTop = 0; }")
    page.wait_for_function(_LAYER_OVER_BOX_JS, arg="#e2e-name")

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

    # The list around the box is not displayed any more: what the layer
    # showed fades where the box was, not at the corner of the window,
    # where a box that is not drawn is measured.
    assert page.evaluate(_UNDRAWN_JS) == 0
    # The list leaves by the page's helper: the layer is closed with it,
    # a frame before the browser takes the keyboard from the box, and
    # takes no press and no key for a box that is on its way out.
    assert page.evaluate(_CLOSED_OFF_JS) == {"hidden": True, "setting": None}
    page.evaluate("() => document.getElementById('e2e-name').remove()")
    page.wait_for_function(gone)


# How many pixels of the row of the search of the chats, at the height
# of its middle, a finger's press goes to the button that clears the
# search and to the autocomplete button.
_PRESS_BOXES_JS = """
() => {
  const box = document.getElementById('history-search').getBoundingClientRect();
  const y = (box.top + box.bottom) / 2;
  const found = {clear: 0, complete: 0};
  for (let x = Math.round(box.left); x < window.innerWidth; x++) {
    const at = document.elementFromPoint(x, y);
    if (at && at.closest('#history-search-clear')) found.clear += 1;
    if (at && at.closest('.kiss-ta-btn')) found.complete += 1;
  }
  return found;
}
"""


def _button_leaves_a_finger_the_button_beside_it(page: Page, port: object) -> None:
    """On a phone the button stands before the press box of the button at the field's end."""
    goto_retrying_network_change(page, f"https://127.0.0.1:{port}/", wait_until="load")
    page.wait_for_function("() => window.TextAutocomplete && window._testApi")
    page.tap("#phone-nav [data-screen=chats]")
    page.tap("#history-search")
    page.keyboard.type("Ref")
    page.wait_for_selector("#history-search-clear", state="visible")
    page.wait_for_function("() => !document.querySelector('.kiss-ta-layer').getAnimations().length")
    wide = page.evaluate(_PRESS_BOXES_JS)
    # Each of the two takes a finger: 44 pixels, a pixel's rounding apart.
    assert wide["clear"] >= 43 and wide["complete"] >= 43, wide


def _layer_comes_and_leaves_by_a_fade(page: Page) -> None:
    """The layer fades in with the keyboard and out without it, hidden at once for the page."""
    came = page.evaluate(_FADE_JS, ["#history-search", "focus", 12])
    assert not came["hidden"] and came["seen"][0] < 0.5 and came["seen"][-1] == 1, came
    page.keyboard.type("@bo")
    left = page.evaluate(_FADE_JS, ["#history-search", "blur", 12])
    # Its picture is still there in the frame after it said "hidden",
    # and so is the list of addresses that was open in it.
    assert left["hidden"] and left["seen"][0] is not None and left["seen"][-1] is None, left
    assert left["listHidden"] and left["lists"][0] == 1 and left["lists"][-1] == 0, left
    # The keyboard goes on to another box: the picture fades at the box
    # it left, closed off, and the layer comes to the next from nothing;
    # the page finds the layer before its picture.
    page.focus("#history-search")
    page.wait_for_function("() => !document.querySelector('.kiss-ta-layer').getAnimations().length")
    moved = page.evaluate(_MOVE_JS, ["#e2e-note", 12])
    first = moved["seen"][0]
    assert [at for at, _, _ in first] == [moved["to"], moved["from"]], moved
    (_, coming, closed), (_, leaving, shut) = first
    assert coming < 0.5 < leaving and shut and not closed, moved
    assert moved["picture"] == {"aria": "true", "ids": 0}, moved
    assert moved["seen"][-1] == [[moved["to"], 1, False]], moved
    # Where motion is unwanted nothing fades.
    page.emulate_media(reduced_motion="reduce")
    assert page.evaluate(_FADE_JS, ["#history-search", "focus", 2])["seen"] == [1, 1]
    assert page.evaluate(_FADE_JS, ["#history-search", "blur", 2])["seen"] == [None, None]
