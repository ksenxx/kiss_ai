# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E tests: a panel that fills the whole window, and the composer's fold button.

``media/panelExpand.js`` puts an expand button into the top right corner
of the card the Recommendations of the right sidebar show (after the
button that folds the card; no sub panel has a header) and over the top
right corner of the chat view's transcript.  Neither sidebar has one: not
the Chats panel, and not the Apps.  A press fixes the panel over the whole
window under the strip along its top, which keeps its place (a class on
the element; nothing moves in the document), the button is the close
button then, as large as it was, and it or Escape puts the panel back.
A phone's chat and file screens fill the window already: there the
buttons show only on a panel that fills the window, to close it.  The
composer's fold button
(``#input-drawer-btn``) is the twin of Send at the left end of the button
row: a press folds the whole composer away and leaves the button alone to
bring it back.

The tests measure the real page in headless Chromium with element boxes
(``getBoundingClientRect``), computed styles and
``document.elementFromPoint``; nothing is judged from a picture:

* the buttons' size and place in their rows, in the docked desktop
  layout, on a phone and in a narrow mouse window (24px, 28px under a
  finger, in the Recommendations' card in a 44px square of its own
  there, clear of the card's fold button), and the close button a
  panel has while it fills the window: as large as the expand button
  it was, around the same 14px drawing, with a frame and an opaque
  ground;
* no sub panel has a header or a title; the Apps have nothing that
  folds them (the fold an older page stored for them is not made) and,
  like the Chats panel, no expand button; the Recommendations' fold
  button and expand button stand side by side inside the corner of
  their card, over nothing it shows;
* the row of the Apps ends with the "_" that collapses the docked side
  panel, and holds in the place of the search box the back button of
  an app that is open in them; the Apps icon the "_" leaves in the
  strip gives the window back;
* a phone's Chats screen has no close button, its chat no expand
  button and no room kept for one over the transcript; a panel that
  fills the window on the device's wide side keeps the window and its
  close button on the phone;
* an expanded panel covers the window under the strip along its top
  (machine, working directory, project: in sight and in reach over
  every panel) with an opaque ground and its content fills it; a close
  leaves every box, scroll position and fold
  state where it was (a list that was at its top is at its top again)
  and the focus on the expand button;
* Escape belongs to a popover that is open over the panel first, and
  to the panel before the drawer the panel lies in;
* a press and Escape show the window's change as a blend of its two
  pictures (a view transition of 120ms); the page's own calls, a hidden
  page and a user who wants less motion get the change at once;
* a change that waits a frame for that blend is made before the key
  or the page's call that comes next, and never after it; a panel that
  is leaving the page is not put over the window;
* ``PanelExpand.expand`` takes a panel out of a closed drawer, takes
  the window over from the panel that fills it, and given a sidebar,
  which has no button, fills the window with the chat view that holds
  it;
* the content pane (the files, the browser and the terminal, each in a
  tab) has its button at the end of its row of tabs beside the chat,
  and over the end of the tab strip where a file stands in the chat's
  place (a phone's strip ends with the pane's close button instead);
  filling the window it is that row, with every tab, over the
  view on show, beside the docked side panel, which keeps its column
  (``test_pane_layout.py`` has what the panel does there), and the
  chat view that fills the window keeps the strip of its sub-agents'
  tabs;
* the fold button has Send's size, shape and colours in both themes,
  folds the composer down to itself without moving, gives the room to the
  transcript, and the fold survives a reload;
* the fold a phone makes by itself while a task runs leaves the fold
  button alone, floating over the transcript's lower right corner, and
  the composer takes no room.

Real ``RemoteAccessServer`` (the ``harness`` fixture), real clicks and
keys, and real fingers for the phone's swipes (CDP touch events).
"""

from __future__ import annotations

import contextlib
import itertools
import json
from functools import partial

import pytest
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from kiss.agents.seas.recommendations.recommendations_sea import recommendations_file
from kiss.agents.sorcar import persistence
from kiss.tests.conftest import (
    goto_retrying_network_change,
    mark_version_seen,
    reload_retrying_network_change,
    wait_two_frames,
)
from kiss.tests.server.test_explorer_scm_commands import (
    harness,  # noqa: F401  (module fixture used by param name)
)
from kiss.tests.webapp.test_content_tab_editing import _dismiss_toasts
from kiss.tests.webapp.test_iphone_display_corners import _COMPOSER_AT_REST_JS
from kiss.tests.webapp.test_meta_panel_sections import _open_app
from kiss.tests.webapp.test_mobile_swipe_screens import (
    _VIEW,
    _drag,
    _open_file_from_drawer,
    _swipe_left,
    _swipe_right,
    _touch_session,
    _wait_screen,
)
from kiss.tests.webapp.test_phone_machine_dropdown import _IPHONE_UA
from kiss.tests.webapp.test_tips_window import _wait_startup_focus
from kiss.tests.webapp.test_workspace_sections import (
    _explorer_row,
    _show_view,
    browser,  # noqa: F401  (module fixture used by param name)
)

# Enough finished chats for the Chats list to scroll in a 900px window,
# and enough files for the Explorer's tree to scroll in its sub panel.
_CHAT_ROWS = 40
_FILES = 60
# The chat whose transcript is longer than any window.
_LONG_CHAT = "expand-long-chat"
_LONG_ROW = f"#history-list .history-chat-group[data-chat-id='{_LONG_CHAT}'] .history-chat-header"

_SECTIONS = "#meta-panel > .meta-section:not([hidden])"
_CHAT_BTN = "#app > .kiss-expand-btn"

# What "exactly where it was" allows: the noise of float arithmetic.
_SAME = 0.01
# How far from the window's top right corner the close button may be.
_CORNER = 24
# No sub panel of the right sidebar has a header.  The search box of
# the Apps heads them, in a row of one height (--meta-hdr-h; taller
# under a finger) that a docked panel ends with the "_" that
# collapses it, as large as an expand button (24px; 28px under a
# finger).  The Recommendations' expand button stands after the
# button that folds their card, inside the card's top right corner.
# The back button of an app that is open in the Apps stands in the
# place of the search box, 28px high.
_HEADER_BAR = 36
_FINGER_BAR = 44
_APP_BACK = 28
# The task the daemon suggests to this module's pages (`suggested`).
_SUGGESTED = "Summarize the last commit"
_SECTION_IDS = ["meta-launcher-section", "meta-recommendations"]
# Where the page keeps the fold of a sub panel: this and the panel's id.
_FOLD_KEY = "kiss-meta-section-collapsed:"

# Every box a close must put back, as [left, top, width, height], the
# scroll position of everything that scrolls, and the folded sub panels.
# The rows of a sub panel that hold buttons are named for their class:
# its search row (`meta-section-top`) and the two buttons of the
# Recommendations' card (`recommendation-tools`).
_LAYOUT_JS = (
    """() => {
  const box = el => {
    const r = el.getBoundingClientRect();
    return [r.left, r.top, r.width, r.height];
  };
  const boxes = {};
  const scroll = {};
  for (const sel of ['#app', '#sidebar', '#meta-panel', '#output', '#input-area',
                     '#top-strip', '#new-chat-row', '#history-list',
                     '#meta-footer']) {
    boxes[sel] = box(document.querySelector(sel));
  }
  for (const sel of ['#output', '#history-list']) {
    scroll[sel] = document.querySelector(sel).scrollTop;
  }
  const folded = [];
  for (const section of document.querySelectorAll('%s')) {
    for (const row of section.querySelectorAll('.meta-section-top, .recommendation-tools')) {
      boxes[section.id + ' ' + row.className] = box(row);
    }
    if (section.classList.contains('collapsed')) folded.push(section.id);
    section.querySelectorAll('.meta-section-body').forEach((body, i) => {
      boxes[section.id + ' body ' + i] = box(body);
      scroll[section.id + ' body ' + i] = body.scrollTop;
    });
  }
  return {boxes, scroll, folded};
}"""
    .replace("%s", _SECTIONS)
)

# How the panel `panelSel` lies over the window, and its button: the
# button's box, and its frame (the line and the colour of each side),
# ground and opacity once its colours have stopped changing (the ground
# of a close button fades in for 150ms, and is see-through in part
# meanwhile).  The strip along the window's top keeps its place over
# every panel: `top` is where it ends, `strip` whether a press at its
# left end, its middle and its right end reaches it, and `holdsStrip`
# whether the panel is the one the strip is part of (the chat view).
_COVER_JS = """async ([panelSel, buttonSel]) => {
  const panel = document.querySelector(panelSel);
  const button = document.querySelector(buttonSel);
  const blending = () => document.documentElement.matches(':active-view-transition');
  for (let frame = 0; frame < 120 && (button.getAnimations().length || blending()); frame++) {
    await new Promise(requestAnimationFrame);
  }
  const sides = ['Top', 'Right', 'Bottom', 'Left'];
  const r = panel.getBoundingClientRect();
  const b = button.getBoundingClientRect();
  const style = getComputedStyle(panel);
  const look = getComputedStyle(button);
  const w = innerWidth, h = innerHeight;
  const hit = (x, y) => panel.contains(document.elementFromPoint(x, y));
  const strip = document.getElementById('top-strip');
  const s = strip.getBoundingClientRect();
  const top = s.bottom;
  const onStrip = x => strip.contains(document.elementFromPoint(x, (s.top + s.bottom) / 2));
  // What the panel holds in the window: its children, and theirs where
  // a child has no box of its own (the pane of a tab is `display:
  // contents`).  A drawer slid away or a sheet under the window's edge
  // is a child of #app too, and is not in the window.
  const boxes = el => Array.from(el.children).flatMap(
    child => getComputedStyle(child).display === 'contents'
      ? boxes(child) : [child.getBoundingClientRect()]);
  const bottoms = boxes(panel)
    .filter(c => c.height && c.left < w && c.right > 0 && c.top < h)
    .map(c => c.bottom);
  // Which way each arrow of the drawing the button shows points: 'in'
  // where the tip of the arrow's head (the middle of its three points)
  // is nearer to the middle of the drawing than the head's two ends.
  const reach = point => Math.hypot(point.x - 12, point.y - 12);
  const arrows = Array.from(button.querySelectorAll('svg polyline'))
    .filter(head => head.getBoundingClientRect().width)
    .map(head => [0, 1, 2].map(at => reach(head.points.getItem(at))))
    .map(([a, tip, b]) => tip < Math.min(a, b) ? 'in' : 'out');
  // The drawing on show (none while the button is not), and the box
  // that takes the button's presses: its ::before under a finger, else
  // the button's own.
  const glyph = Array.from(button.querySelectorAll('svg'))
    .map(svg => svg.getBoundingClientRect()).find(g => g.width);
  const finger = getComputedStyle(button, '::before');
  const press = side =>
    Math.max(b[side], finger.content === 'none' ? 0 : parseFloat(finger[side]));
  return {
    window: [w, h],
    top,
    strip: [s.left, s.top, s.width, onStrip(2), onStrip(w / 2), onStrip(w - 3)],
    holdsStrip: panel.contains(strip),
    expanded: panel.classList.contains('kiss-expanded'),
    box: [r.left, r.top, r.width, r.height],
    hits: [
      hit((r.left + r.right) / 2, (top + h) / 2), hit(r.left + 2, top + 2),
      hit(r.right - 3, top + 2), hit(r.left + 2, h - 3), hit(r.right - 3, h - 3),
    ],
    background: style.backgroundColor,
    padBottom: parseFloat(style.paddingBottom),
    contentBottom: Math.max(...bottoms),
    button: [b.left, b.top, b.width, b.height],
    buttonOnTop: button.contains(
      document.elementFromPoint(b.left + b.width / 2, b.top + b.height / 2)),
    buttonFrame: sides.map(
      side => look['border' + side + 'Width'] + ' ' + look['border' + side + 'Style']),
    buttonFrameColours: sides.map(side => look['border' + side + 'Color']),
    buttonGround: look.backgroundColor,
    buttonOpacity: look.opacity,
    arrows,
    glyph: glyph ? [glyph.width, glyph.height] : null,
    press: [press('width'), press('height')],
    label: button.getAttribute('aria-label'),
    pressed: button.getAttribute('aria-expanded'),
    focused: document.activeElement === button,
    overflow: document.documentElement.scrollWidth - w,
  };
}"""

# The row of buttons of every shown sub panel of the right sidebar,
# neither of which has a header: the search row that heads the Apps
# (`heads` if it is the section's first child), which a docked panel
# ends with its "_", and the two buttons over the corner of the
# Recommendations' card, the expand button the last.  What the row
# lays out and shows (its children, and theirs where a child has no
# box of its own: the tools of a tab's pane are `display: contents`;
# `holds` has their ids), the button it ends with among them (the "_"
# has no box where the page shows none); of the Recommendations
# also the button that folds the card (`fold`, named `foldLabel`), the
# card on show, its icon, how many pixels of its kind's name are cut
# off (`kindCut`), and what the card shows under the two
# buttons (`covered`: every element of it that holds no other and has
# a box there).  `press` is
# the box of the area the button takes a press in (its ::before under
# a finger, else the button's own),
# `pressIsButtons` whether a press just inside each corner of that area
# is the button's, and `takes` what else of the sidebar takes a press
# (a separator, a drag handle; the row's other buttons; the tabs, rows
# and buttons around it; "card" for the card the buttons stand on) and
# loses one to the
# button: a press inside its own box, where it shows (a scrolled list
# is cut off at its sub panel's end), tried every half pixel within
# 2px of the press area (Chromium gives a press between two pixel
# rows also to what begins less than 1px under it, so whole pixels
# would not show a press area that touches the separator).
_SECTION_HEADERS_JS = (
    """() => Array.from(document.querySelectorAll('%s'), section => {
  const box = el => {
    const r = el.getBoundingClientRect();
    return [r.left, r.top, r.right, r.bottom];
  };
  const button = section.querySelector('.kiss-expand-btn:not([aria-hidden]), #meta-collapse-btn');
  const header = button.parentElement;
  const fold = header.querySelector(':scope > .meta-section-toggle');
  const card = fold && section.querySelector('.recommendation-row:not([inert])');
  const items = el => Array.from(el.children).flatMap(
    child => getComputedStyle(child).display === 'contents' ? items(child) : [child]);
  const shown = items(header).filter(el => el.getClientRects().length);
  const style = getComputedStyle(header);
  const b = button.getBoundingClientRect();
  const reach = ['::after', '::before'].map(part => getComputedStyle(button, part))
    .find(part => part.content !== 'none');
  // (`auto` in a sub panel that is not displayed.)
  const past = side => reach && parseFloat(reach[side]) || 0;
  const area = {
    left: b.left + past('left'), right: b.right - past('right'),
    top: b.top + past('top'), bottom: b.bottom - past('bottom'),
  };
  const corners = [area.left + 1.5, area.right - 1.5].flatMap(
    x => [area.top + 1.5, area.bottom - 1.5].map(y => [x, y]));
  const loses = el => {
    const r = el.getBoundingClientRect();
    const [left, right] = [Math.max(r.left, area.left - 2), Math.min(r.right, area.right + 2)];
    const [top, bottom] = [Math.max(r.top, area.top - 2), Math.min(r.bottom, area.bottom + 2)];
    for (let y = top; y < bottom; y += 0.5) {
      for (let x = left; x < right; x += 0.5) {
        const hits = document.elementsFromPoint(x, y);
        if (button.contains(hits[0]) && hits.some(hit => el.contains(hit))) return true;
      }
    }
    return false;
  };
  const h = header.getBoundingClientRect();
  const under = el => {
    const r = el.getBoundingClientRect();
    return r.left < h.right && h.left < r.right && r.top < h.bottom && h.top < r.bottom;
  };
  return {
    id: section.id,
    heads: section.firstElementChild === header,
    header: box(header),
    innerRight: header.getBoundingClientRect().right - parseFloat(style.paddingRight),
    button: box(button),
    glyph: box(button.querySelector('svg')),
    isLast: shown[shown.length - 1] === button,
    others: shown.filter(el => el !== button).map(box),
    holds: shown.map(el => el.id),
    fold: fold && box(fold),
    foldLabel: fold && fold.getAttribute('aria-label'),
    card: card && box(card),
    icon: card && box(card.querySelector('.recommendation-icon')),
    text: card && box(card.querySelector('.sidebar-panel-name')),
    kindCut: card && (kind => kind.scrollWidth - kind.clientWidth)(
      card.querySelector('.recommendation-kind')),
    covered: card ? Array.from(card.querySelectorAll('*'))
      .filter(el => !el.childElementCount && el.getClientRects().length && under(el))
      .map(el => el.getAttribute('class') || el.localName) : [],
    onTop: button.contains(
      document.elementFromPoint((b.left + b.right) / 2, (b.top + b.bottom) / 2)),
    press: [area.left, area.top, area.right, area.bottom],
    pressIsButtons: corners.every(([x, y]) => button.contains(document.elementFromPoint(x, y))),
    takes: Array.from(document.querySelectorAll(
      '#meta-panel :is(button, [role="tab"], [role="separator"], [tabindex])'))
      .filter(el => !el.contains(button) && loses(el))
      .map(el => el === card ? 'card' : el.id || el.className),
    label: button.getAttribute('aria-label'),
  };
})"""
    .replace("%s", _SECTIONS)
)

# Keeps what every press from now on goes to: the class of the button,
# or else of the element, that takes it.
_PRESSES_JS = """() => {
  window.pressed = [];
  document.addEventListener('pointerdown', event => {
    window.pressed.push((event.target.closest('button') || event.target).className);
  }, true);
}"""

# The chat view's button over the transcript's top right corner, with
# what the transcript shows and how far it is scrolled: [left, top,
# right, bottom] boxes.  Whether the button is on show, and the room
# the transcript keeps for it: its top padding and what that is made of.
_CHAT_BUTTON_JS = """() => {
  const box = el => {
    const r = el.getBoundingClientRect();
    return [r.left, r.top, r.right, r.bottom];
  };
  const chat = document.querySelector('#app > .kiss-expand-btn');
  const [left, top, right, bottom] = box(chat);
  const output = document.getElementById('output');
  const held = document.querySelector('.sticky-task');
  const task = output.querySelector('.task-panel');
  return {
    button: box(chat), label: chat.getAttribute('aria-label'),
    onTop: chat.contains(document.elementFromPoint((left + right) / 2, (top + bottom) / 2)),
    shown: chat.getClientRects().length > 0,
    padTop: getComputedStyle(output).paddingTop,
    cornerRoom: getComputedStyle(chat.parentElement).getPropertyValue('--corner-room'),
    transcript: box(output), scrolled: output.scrollTop,
    others: Array.from(output.children).filter(c => c.getClientRects().length).map(box),
    room: parseFloat(getComputedStyle(output).scrollPaddingTop),
    held: held.hidden ? null : box(held), task: task && box(task),
  };
}"""

# What scrolls passes under the chat view's button: each Copy button of
# the transcript is brought to the button's line, where the two boxes
# share ground, and the middle of that ground is read.  The Copy
# buttons brought there (a panel near either end of the transcript
# does not scroll that far), and the panels of those that lie over the
# chat's button there.  The transcript is put back where it was.
_COPIES_UNDER_CHAT_BUTTON_JS = """() => {
  const chat = document.querySelector('#app > .kiss-expand-btn');
  const output = document.getElementById('output');
  const b = chat.getBoundingClientRect();
  const was = output.scrollTop, over = [];
  let brought = 0;
  for (const copy of output.querySelectorAll('.panel-copy-btn')) {
    if (!copy.checkVisibility({visibilityProperty: true})) continue;
    output.scrollTop += copy.getBoundingClientRect().top - b.top;
    const c = copy.getBoundingClientRect();
    if (Math.abs(c.top - b.top) > 0.5 || c.right <= b.left || c.left >= b.right) continue;
    brought += 1;
    const x = (Math.max(b.left, c.left) + Math.min(b.right, c.right)) / 2;
    const y = (c.top + Math.min(b.bottom, c.bottom)) / 2;
    if (!chat.contains(document.elementFromPoint(x, y))) over.push(copy.parentElement.className);
  }
  output.scrollTop = was;
  return {brought, over};
}"""

# The expand buttons without a whole keyboard-focus ring: each button on
# show is focused, and its box grown by the ring (the outline's offset
# and width) is held against the window and against the padding box of
# every ancestor that clips it (one that holds the button's own box: the
# docked side panels are fixed beside #app, which clips the chat only).
_BAD_RINGS_JS = """() => {
  const bad = [];
  const inside = (box, clip, grow) =>
    box.top - grow > clip.top - 0.05 && box.bottom + grow < clip.bottom + 0.05 &&
    box.left - grow > clip.left - 0.05 && box.right + grow < clip.right + 0.05;
  for (const button of document.querySelectorAll('.kiss-expand-btn')) {
    const box = button.getBoundingClientRect();
    if (!box.width) continue;
    button.focus({preventScroll: true});
    const style = getComputedStyle(button);
    const ring = parseFloat(style.outlineOffset) + parseFloat(style.outlineWidth);
    const clips = [{top: 0, left: 0, bottom: innerHeight, right: innerWidth}];
    for (let el = button.parentElement; el; el = el.parentElement) {
      if (getComputedStyle(el).overflowY === 'visible') continue;
      const r = el.getBoundingClientRect();
      const top = r.top + el.clientTop, left = r.left + el.clientLeft;
      const clip = {top, left, bottom: top + el.clientHeight, right: left + el.clientWidth};
      if (inside(box, clip, 0)) clips.push(clip);
    }
    const whole = button.matches(':focus-visible') && style.outlineStyle === 'solid'
      && clips.every(clip => inside(box, clip, ring));
    if (!whole) bad.push(button.getAttribute('aria-label'));
  }
  return bad;
}"""

# The chat view's rows and what must go while it fills the window.
_CHAT_VIEW_JS = """() => {
  const box = sel => {
    const r = document.querySelector(sel).getBoundingClientRect();
    return [r.left, r.top, r.right, r.bottom];
  };
  const shown = sel => document.querySelector(sel).getClientRects().length > 0;
  const app = getComputedStyle(document.getElementById('app'));
  const out = document.getElementById('output');
  return {
    window: [innerWidth, innerHeight],
    output: box('#output'), composer: box('#input-area'), strip: box('#top-strip'),
    shown: {tabBar: shown('#tab-bar'), sidebar: shown('#sidebar'), meta: shown('#meta-panel')},
    margins: [app.marginTop, app.marginRight, app.marginBottom, app.marginLeft],
    gap: parseFloat(getComputedStyle(document.getElementById('top-strip')).marginBottom),
    fromEnd: out.scrollHeight - out.scrollTop - out.clientHeight,
  };
}"""

# The controls of the composer a user can see and press, by id, with
# their boxes; the composer's box and the transcript's; the fold button.
_COMPOSER_JS = """() => {
  const box = el => {
    const r = el.getBoundingClientRect();
    return [r.left, r.top, r.width, r.height];
  };
  const controls = {};
  for (const el of document.querySelectorAll('#input-area :is(button, textarea, select, input)')) {
    if (!el.checkVisibility({checkVisibilityCSS: true, checkOpacity: true})) continue;
    const [left, top, width, height] = box(el);
    if (width && height) controls[el.id || el.className] = [left, top, width, height];
  }
  const fold = document.getElementById('input-drawer-btn');
  return {
    window: [innerWidth, innerHeight],
    controls,
    area: box(document.getElementById('input-area')),
    output: box(document.getElementById('output')),
    classes: Array.from(document.getElementById('input-area').classList).sort(),
    pressed: fold.getAttribute('aria-expanded'),
    overflow: document.documentElement.scrollWidth - innerWidth,
  };
}"""

# What the fold button and Send look like once their transitions have
# run out, the shadow of each (the glow under the pointer), and the
# fold button's box for a finger.
_TWINS_JS = """async () => {
  const look = async id => {
    const el = document.getElementById(id);
    // A tap moves the handle and may cancel its hover transition.
    await Promise.allSettled(el.getAnimations().map(a => a.finished));
    const s = getComputedStyle(el);
    return {
      width: s.width, height: s.height,
      radius: [s.borderTopLeftRadius, s.borderTopRightRadius,
               s.borderBottomRightRadius, s.borderBottomLeftRadius],
      backgroundColor: s.backgroundColor, color: s.color,
    };
  };
  const glow = id => getComputedStyle(document.getElementById(id)).boxShadow;
  const finger = getComputedStyle(document.getElementById('input-drawer-btn'), '::after');
  return {
    light: document.body.classList.contains('light-theme'),
    sendDisabled: document.getElementById('send-btn').disabled,
    fold: await look('input-drawer-btn'),
    send: await look('send-btn'),
    glow: { fold: glow('input-drawer-btn'), send: glow('send-btn') },
    finger: [parseFloat(finger.width), parseFloat(finger.height)],
  };
}"""

# Whether a sub panel on show still waits for what the daemon sends
# after the page loaded ("Loading…", "Checking…").
_PANELS_WAIT_JS = """() => Array.from(document.querySelectorAll('#meta-panel *')).some(
  el => !el.childElementCount && el.getClientRects().length
    && /^(Loading|Checking)\\u2026$/.test(el.textContent.trim()))"""

# A press on the fold button glides the card and its buttons to where
# they stand next. Wait for that motion before measuring the card and
# checking the focus.
_CARD_AT_REST_JS = """id => !document.getElementById(id).getAnimations({subtree: true}).some(
  animation => !(animation instanceof CSSTransition) && !(animation instanceof CSSAnimation))"""

# The side panel's drawer of a narrow window: whether it takes no press
# (closed, it is inert), whether it is open, and the panel that fills
# the window (its id; null when none does).
_DRAWER_JS = """() => {
  const drawer = document.getElementById('meta-panel');
  const filling = window.PanelExpand.expanded();
  return {
    inert: drawer.inert,
    open: drawer.classList.contains('open'),
    filling: filling && filling.id,
  };
}"""

# The closed drawer of the side panel while the panel the API took out of it
# gives the window back: the drawer's left edge at the close and on
# every frame of the 300ms after it, and the window's width (where
# that edge is while the drawer is slid away).
_DRAWER_AFTER_CLOSE_JS = """async () => {
  const drawer = document.getElementById('meta-panel');
  window.PanelExpand.close();
  const lefts = [drawer.getBoundingClientRect().left];
  const end = performance.now() + 300;
  while (performance.now() < end) {
    await new Promise(requestAnimationFrame);
    lefts.push(drawer.getBoundingClientRect().left);
  }
  return {lefts, width: innerWidth};
}"""

# The form of the settings made to hold one pixel more than it shows,
# and put at its top: how much more it holds than it shows, and where
# it stands.
_ONE_PIXEL_MORE_JS = """() => {
  const list = document.querySelector('#settings-panel > .sidebar-section');
  const held = list.scrollHeight;
  list.style.flex = 'none';
  list.style.height = held + 'px';
  list.style.height = held - (list.clientHeight - held) - 1 + 'px';
  list.scrollTop = 0;
  return [list.scrollHeight - list.clientHeight, list.scrollTop];
}"""
# The same two numbers of that form, after it is made to show `less`
# pixels less (as in a lower window) and put at `top`, where given.
_LIST_STANDS_JS = """change => {
  const list = document.querySelector('#settings-panel > .sidebar-section');
  const {less, top} = change || {};
  if (less) list.style.height = parseFloat(list.style.height) - less + 'px';
  if (top !== undefined) list.scrollTop = top;
  return [list.scrollHeight - list.clientHeight, list.scrollTop];
}"""

# A task that runs in the chat on screen, as the daemon tells of one.
_RUN_TASK_JS = """() => {
  const tabId = window._testApi.getActiveTabId();
  const send = data => window.dispatchEvent(new MessageEvent('message', {data}));
  send({type: 'status', running: true, tabId, startTs: Date.now()});
  send({type: 'setTaskText', text: 'Convert the files', tabId});
  send({type: 'clear', tabId, chat_id: 'chat-' + tabId});
  send({type: 'prompt', text: 'Convert the files', tabId});
}"""


@pytest.fixture(scope="module", autouse=True)
def suggested():
    """A task the daemon suggests to every page of this module, on each
    load: the Recommendations show its card, which holds their two
    buttons (neither shows while there is no card)."""
    stored = recommendations_file()
    stored.write_text(json.dumps({"generatedAt": 5.0, "tasks": [_SUGGESTED]}), encoding="utf-8")
    yield
    stored.unlink(missing_ok=True)


@pytest.fixture(scope="module")
def chats(harness):  # noqa: F811
    """Content that scrolls: finished chats in the server's history
    (enough rows for the Chats list, and one whose transcript is longer
    than any window) and files in the workspace for the Explorer's tree.
    The session's tests share the history, so the chats go with the
    module."""
    # Every file and row is undone, each from the moment it exists:
    # a setup that fails halfway leaves nothing behind either.
    with contextlib.ExitStack() as undo:
        for n in range(_FILES):
            file = harness.work_dir / f"expand-{n:02d}.txt"
            undo.callback(file.unlink, missing_ok=True)
            file.write_text("x\n")
        for n in range(_CHAT_ROWS):
            task_id, _ = persistence._add_task(
                f"Seeded task {n}", f"expand-chat-{n}", {"work_dir": str(harness.work_dir)},
            )
            undo.callback(persistence._delete_task, task_id)
            persistence._save_task_result("done", task_id=task_id)
        task_id, _ = persistence._add_task(
            "Long task", _LONG_CHAT, {"work_dir": str(harness.work_dir)},
        )
        undo.callback(persistence._delete_task, task_id)
        summary = "".join(f"<p>line {i} of the result</p>" for i in range(200))
        persistence._queue_chat_event(
            {"type": "result", "text": "success: true", "summary": summary, "success": True},
            task_id=task_id,
        )
        persistence._flush_chat_events()
        persistence._save_task_result("long result", task_id=task_id)
        yield


def _open(browser, harness, width=1400, height=900, phone=False, storage=None):  # noqa: F811
    """The page in a window of that size; returns ``(context, page)``.

    From 900px of width on the page is the docked desktop layout; under
    it the side panels are drawers.  *phone* makes Chromium a touch phone
    (``body.remote-mobile``).  The profile has seen the running version,
    so every sub panel of the right sidebar starts unfolded, and holds
    *storage* (localStorage keys and values: a sidebar dragged narrow).
    """
    options: dict = {"ignore_https_errors": True, "viewport": {"width": width, "height": height}}
    if phone:
        options.update(is_mobile=True, has_touch=True, user_agent=_IPHONE_UA)
    context = browser.new_context(**options)
    try:
        page = _open_in(context, harness, storage)
    except BaseException:
        context.close()
        raise
    return context, page


def _open_in(context, harness, storage):  # noqa: F811
    """Open the page in the new browser *context* (see :func:`_open`) and return it."""
    mark_version_seen(context)
    for key, value in (storage or {}).items():
        context.add_init_script(f"localStorage.setItem({json.dumps(key)}, {json.dumps(value)})")
    page = context.new_page()
    for attempt in range(3):
        goto_retrying_network_change(page, harness.base_url + "/")
        try:
            page.wait_for_selector("#input-drawer-btn", state="visible", timeout=30000)
            break
        except PlaywrightTimeoutError:
            # Under load the page's first WebSocket round trip can stall
            # past the wait; a fresh navigation opens a new socket.
            if attempt == 2:
                raise
    page.wait_for_function(
        "document.getElementById('meta-workdir').textContent.length > 1", timeout=30000,
    )
    page.wait_for_selector(_section_btn("meta-recommendations"), state="attached")
    if page.evaluate("document.body.classList.contains('remote-desktop')"):
        _wait_for_sub_panels(page)
    # A notification over the top of the page would take the presses
    # meant for the buttons under it.
    _dismiss_toasts(page)
    _settle(page)
    return page


def _wait_for_sub_panels(page) -> None:
    """Wait until no sub panel on show waits for the daemon, and for
    the card of the task the daemon suggests (the ``suggested``
    fixture of this module; another module's daemon suggests none)."""
    page.wait_for_function(f"() => !({_PANELS_WAIT_JS})()", timeout=60000)
    if recommendations_file().exists():
        card = "#meta-recommendations .recommendation-row"
        page.wait_for_selector(card, state="attached", timeout=30000)


def _show_explorer(page) -> None:
    """Open Explorer from Apps and wait for the workspace tree."""
    _show_view(page, "explorer")
    page.wait_for_selector(".explorer-row.is-file", state="attached", timeout=30000)


def _blended(page) -> None:
    """Wait until the two pictures of the window have blended.  A press
    on an expand button, and Escape, change the page a frame later
    (``blended`` of panelExpand.js), and while the pictures blend the
    browser sends a press anywhere to the root element."""
    page.wait_for_function("() => !document.documentElement.matches(':active-view-transition')")


def _settle(page) -> None:
    """The end of a blend that is under way (``_blended``), then two
    frames: the right sidebar sizes its sub panels in the frame after
    one of them changed."""
    _blended(page)
    wait_two_frames(page)


def _section_btn(section_id: str) -> str:
    """The selector of the expand button of a sub panel of the right
    sidebar, which has no header: in the corner of the Recommendations'
    card, and in their search row while they fill the window (not the
    picture of it that fades in the row it left)."""
    return (
        f"#{section_id} :is(.meta-section-top, .recommendation-tools)"
        " > .kiss-expand-btn:not([aria-hidden])"
    )


# No task of the chat is on its way into the transcript.  One is fetched
# when the transcript rests near an edge (prefetchNeighbourTask in
# main.js), and a row at that edge says so until the daemon answers:
# the row then goes, and with it its height from the scroll range.
_NO_FETCH_JS = "() => !document.getElementById('adjacent-loader')"


def _layout(page) -> dict:
    """The page's boxes, scroll positions and folded sub panels, once
    they have stopped moving: the same over two frames, with no task on
    its way into the transcript (``_NO_FETCH_JS``)."""
    seen = None
    for _ in range(50):
        page.wait_for_function(_NO_FETCH_JS, timeout=30000)
        _settle(page)
        last, seen = seen, dict(page.evaluate(_LAYOUT_JS))
        if seen == last:
            return seen
    raise AssertionError(f"the layout never came to rest: {seen}")


def _assert_same_layout(after: dict, before: dict) -> None:
    """Every box, scroll position and fold of *before* is in *after*."""
    assert after["folded"] == before["folded"]
    assert after["boxes"].keys() == before["boxes"].keys()
    for name, box in before["boxes"].items():
        assert after["boxes"][name] == pytest.approx(box, abs=_SAME), name
    for name, top in before["scroll"].items():
        assert after["scroll"][name] == pytest.approx(top, abs=_SAME), name


def _alpha(colour: str) -> float:
    """How much a computed colour hides of what lies under it, from 0
    (nothing) to 1 (all): the number after the slash of
    ``color(display-p3 0 0 1 / 0.5)``, the fourth of
    ``rgba(1, 2, 3, 0.5)``, and 1 for a colour that has neither
    (``rgb(1, 2, 3)``, ``color(srgb 0.1 0.2 0.3)``)."""
    values = colour[colour.index("(") + 1 : colour.rindex(")")]
    if "/" in values:
        return float(values.rsplit("/", 1)[1])
    parts = values.split(",")
    return float(parts[3]) if len(parts) == 4 else 1.0


def _is_opaque(colour: str) -> bool:
    """Whether a computed colour lets nothing shine through."""
    return colour.startswith("rgb") and _alpha(colour) == 1


def _cover(page, panel: str, button: str) -> dict:
    """How *panel* lies over the window, and its *button* (selectors)."""
    _settle(page)
    return dict(page.evaluate(_COVER_JS, [panel, button]))


def _assert_fills_window(
    seen: dict, size: int = 24, corner: int = _CORNER, to_bottom: bool = True, drop: int = 0,
    span: tuple[float, float] | None = None,
) -> None:
    """The panel of *seen* is the whole window under the strip along
    its top, which spans the window's width from its top edge and takes
    every press on it: the panel's box (the chat view holds the strip,
    so its box is the window), what a press in each corner of that box
    and in its middle would hit, an opaque ground, content down to its
    bottom
    (not *to_bottom*: a call without pictures shows its bar in the
    window's middle), and its button, the close button now, in the top
    right corner (within *corner* px of the panel's right edge, and
    of the strip's lower edge but for a row *drop* px taller): *size*
    px wide and high, as large as the expand button it was
    (24, and 28 under a finger, where it takes a press in the 44px
    square around it), with a 1px frame that shows and an
    opaque ground of its own, and not see-through itself.  It shows
    two arrows that meet (the expand button's, turned round, in a
    drawing as large as the expand button's, 14px), not a
    cross.  *span* is the part of the window's width the panel has,
    from its left edge to its right edge, where that is not all of it:
    the docked side panel stays beside the content pane
    (``_span_beside_side_panel``)."""
    width, height = seen["window"]
    start, end = span or (0, width)
    room = seen["top"]
    assert room > 0 and seen["strip"] == [0, 0, width, True, True, True], seen
    assert seen["expanded"], seen
    above = 0 if seen["holdsStrip"] else room
    assert seen["box"] == pytest.approx([start, above, end - start, height - above], abs=1), seen
    assert all(seen["hits"]), seen
    assert _is_opaque(seen["background"]), seen
    if to_bottom:
        assert height - seen["padBottom"] - 1 <= seen["contentBottom"] <= height + 1, seen
    left, top, wide, high = seen["button"]
    assert [wide, high] == pytest.approx([size, size], abs=0.5), seen
    assert seen["buttonFrame"] == ["1px solid"] * 4, seen
    assert all(_alpha(colour) > 0 for colour in seen["buttonFrameColours"]), seen
    assert _is_opaque(seen["buttonGround"]) and seen["buttonOpacity"] == "1", seen
    assert seen["buttonOnTop"], seen
    assert seen["arrows"] == ["in", "in"], seen
    assert seen["glyph"] == pytest.approx([14, 14], abs=0.5), seen
    press = _FINGER_BAR if size == 28 else size
    assert seen["press"] == pytest.approx([press, press], abs=0.5), seen
    assert seen["pressed"] == "true", seen
    assert seen["label"].startswith("Close expanded "), seen
    assert 0 <= top - room <= corner + drop, seen
    assert 0 <= end - (left + wide) <= corner, seen
    assert seen["overflow"] <= 0, seen


def _span_beside_side_panel(page, rest: dict) -> tuple[float, float]:
    """What the docked side panel, the last pane of the layout *rest*
    (``_layout``, of the page before a panel filled the window),
    leaves of the window's width to the content pane that fills the
    window: all of it up to the handle on the panel's left edge."""
    handle = page.locator("#meta-resizer").bounding_box()
    return 0, rest["boxes"]["#meta-panel"][0] - handle["width"]


def _overlap(a: list[float], b: list[float]) -> bool:
    """Whether two ``[left, top, right, bottom]`` boxes share an area."""
    return min(a[2], b[2]) - max(a[0], b[0]) > 0.5 and min(a[3], b[3]) - max(a[1], b[1]) > 0.5


def _chat_button_at_rest(page) -> dict:
    """The chat view's button (``_CHAT_BUTTON_JS``) while the transcript
    rests at its top, where it keeps the button's room: what scrolls
    passes under the button.  The transcript is put back where it was."""
    was = page.evaluate(
        "() => { const o = document.getElementById('output');"
        " const top = o.scrollTop; o.scrollTop = 0; return top; }"
    )
    _settle(page)
    chat = dict(page.evaluate(_CHAT_BUTTON_JS))
    page.evaluate("top => { document.getElementById('output').scrollTop = top; }", was)
    _settle(page)
    assert chat["scrolled"] == 0 and chat["others"], chat
    return chat


def _assert_chat_button_clear_of_the_task(page, button: bool = True) -> None:
    """The long chat rests at its end: its task's text is held at the
    chat's top, under the room the transcript keeps for the chat view's
    button (``_CHAT_BUTTON_JS``), and a press on it lands the task's
    own panel on that line.  The button is on top and covers neither,
    and a Copy button that scrolls by passes under it
    (``_COPIES_UNDER_CHAT_BUTTON_JS``).
    A phone's chat shows no *button* and keeps no room for one: the
    task rests at the transcript's top edge.
    The transcript is put back at its end."""
    if button:
        copies = page.evaluate(_COPIES_UNDER_CHAT_BUTTON_JS)
        assert copies["brought"] and not copies["over"], copies
    for held in (True, False):
        chat = page.evaluate(_CHAT_BUTTON_JS)
        task = chat["held"] if held else chat["task"]
        assert bool(chat["held"]) == held and chat["onTop"] == chat["shown"] == button, chat
        assert task[1] == pytest.approx(chat["transcript"][1] + chat["room"], abs=0.5), chat
        if button:
            assert chat["button"][3] <= task[1] and not _overlap(chat["button"], task), chat
        else:
            assert chat["room"] == 0, chat
        if held:
            page.click(".sticky-task")
            _settle(page)
    page.evaluate(
        "() => { const o = document.getElementById('output'); o.scrollTop = o.scrollHeight; }"
    )
    _settle(page)


def _assert_chat_button_over_what_scrolls(page) -> None:
    """What the transcript scrolls passes under the chat view's button:
    the Copy button of the long chat's result, scrolled level with it,
    reaches into its 44px square, and each of the nine points
    ``_touch_target`` probes there is still the chat view's button's.
    The transcript is put back where it was."""
    was, copy = page.evaluate(
        """button => {
          const output = document.getElementById('output');
          const copy = output.querySelector('.rc > .panel-copy-btn');
          const middle = el => el.getBoundingClientRect().top + el.offsetHeight / 2;
          const was = output.scrollTop;
          output.scrollTop += middle(copy) - middle(document.querySelector(button));
          const r = copy.getBoundingClientRect();
          return [was, [r.left, r.top, r.right, r.bottom]];
        }""",
        _CHAT_BTN,
    )
    _settle(page)
    assert _overlap(_touch_target(page, _CHAT_BTN), copy), copy
    page.evaluate("top => { document.getElementById('output').scrollTop = top; }", was)
    _settle(page)


def _assert_header_button(
    row: dict, size: int, finger: bool = False, label: str = "Expand ",
) -> None:
    """The expand button of a header *row*: the last and rightmost thing
    of the row, *size* px wide and high, on top, clear of the row's
    other children and level with them (their middles on one line).
    Under a *finger* it is the middle of a column of the row 44px
    wide, the row's last, which ends past the row's text and inside
    its box.  The name of a button that ends its row as an expand
    button would, and is none, begins with another *label*."""
    left, top, right, bottom = row["button"]
    assert row["isLast"], row
    assert [right - left, bottom - top] == pytest.approx([size, size], abs=0.5), row
    if finger:
        column_end = right + (_FINGER_BAR - size) / 2
        assert row["innerRight"] - 1 <= column_end <= row["header"][2] + 0.5, row
    else:
        assert right == pytest.approx(row["innerRight"], abs=1), row
    assert row["onTop"], row
    assert row["label"].startswith(label), row
    for other in row["others"]:
        assert not _overlap(row["button"], other), row
        assert other[2] <= left + 0.5, row
        assert (other[1] + other[3]) / 2 == pytest.approx((top + bottom) / 2, abs=0.5), row


def _assert_card_buttons(row: dict, finger: bool = False, narrow: bool = False) -> None:
    """The *row* of the two buttons of the Recommendations, which have
    no header: the button that folds their card to one line, then the
    expand button, the row's last.  Both are 24px (28px under a
    *finger*), the expand button around its 14px arrows; they stand
    2px apart, level with the card's icon, on top of the card and
    inside its top right corner, 6px from the inside of its border,
    over nothing the card shows.  A *narrow* card, whose top line
    cannot hold the whole name of its kind beside the two, leaves
    them its first line: the icon begins under it.  A card that is
    not narrow shows that name whole.  The card's sentence ends
    inside the card either way.
    A press is a button's inside its box, and under a *finger* in the
    44px square around it: the buttons are 16px apart there, so their
    squares meet, and 8px inside the card's border, so the squares
    end in the card.  All of the expand button's square is its own
    (the corners of a box a mouse presses are rounded off), and none
    of its area inside anything else that takes a press but the card
    the two stand on."""
    size = 28 if finger else 24
    reach = (_FINGER_BAR - size) / 2 if finger else 0
    left, top, right, bottom = row["button"]
    assert row["isLast"] and row["onTop"] and not row["heads"], row
    assert row["label"] == "Expand Recommendations", row
    assert [right - left, bottom - top] == pytest.approx([size, size], abs=0.5), row
    glyph = row["glyph"]
    assert [glyph[2] - glyph[0], glyph[3] - glyph[1]] == pytest.approx([14, 14], abs=0.5), row
    fold, card, icon = row["fold"], row["card"], row["icon"]
    assert row["others"] == [fold], row
    assert [fold[2] - fold[0], fold[1], fold[3]] == pytest.approx([size, top, bottom], abs=0.5), row
    assert left - fold[2] == pytest.approx(max(2, 2 * reach), abs=_SAME), row
    assert card[2] - right == pytest.approx(1 + max(6, reach), abs=0.5), row
    if narrow:
        assert icon[1] >= bottom, row
    else:
        assert (top + bottom) / 2 == pytest.approx((icon[1] + icon[3]) / 2, abs=1), row
        assert row["kindCut"] == 0, row
    assert card[0] <= row["text"][0] and row["text"][2] <= card[2], row
    assert row["covered"] == [], row
    area = [left - reach, top - reach, right + reach, bottom + reach]
    assert row["press"] == pytest.approx(area, abs=_SAME), row
    assert row["pressIsButtons"] or not finger, row
    assert card[0] - 0.5 <= fold[0] - reach and card[1] - 0.5 <= area[1], row
    assert area[2] <= card[2] + 0.5 and area[3] <= card[3] + 0.5, row
    assert row["takes"] == ["card"], row


def _assert_search_row(
    row: dict, finger: bool = False, short: bool = False, docked: bool = False, app: bool = False,
) -> None:
    """The *row* that heads the Apps, which have no header: no title,
    nothing that folds them and no expand button, the section's first
    row, with their search box.  The row is a bar 36px high, and
    the search box is lower; under a *finger* both are
    44px; a *short* window, which has no bars, leaves the row as high
    as the search box.  The box fills the row, up to the row's gap (4px,
    and 8px under a finger) before what stands after it.
    While an *app* is open its back button begins the row in the
    place of the search box, 28px high, and ends the gap before what
    stands after it, or sooner; the row is the bar it was, a finger's
    44px in a short window too, where a mouse's is as high as the
    button.
    The *docked* panel of the desktop page ends the row with the "_"
    that collapses it: 24px like an expand button (28px under a
    *finger*) around its 14px drawing (:func:`_assert_header_button`).
    A press is the button's inside its box, and under a *finger* in
    the 44px square around it, which is as high as the row.  All of
    that square is the button's, and none of it inside anything else
    that takes a press: the search box, with the buttons a finger
    finds at its end, ends where the square begins."""
    assert row["heads"] and row["fold"] is None, row
    first = "meta-app-back" if app else "meta-launcher-search"
    assert row["holds"] == [first, *(["meta-collapse-btn"] if docked else [])], row
    lead, end = row["others"][0], row["innerRight"]
    high, field = row["header"][3] - row["header"][1], lead[3] - lead[1]
    if app:
        assert field == pytest.approx(_APP_BACK, abs=_SAME), row
    elif finger:
        assert field == pytest.approx(_FINGER_BAR, abs=_SAME), row
    else:
        assert field < _HEADER_BAR, row
    bar = _FINGER_BAR if finger else field if short else _HEADER_BAR
    assert high == pytest.approx(bar, abs=_SAME), row
    assert lead[0] == pytest.approx(row["header"][0], abs=_SAME), row
    if docked:
        _assert_header_button(row, 28 if finger else 24, label="Collapse ")
        left, top, right, bottom = row["glyph"]
        assert [right - left, bottom - top] == pytest.approx([14, 14], abs=0.5), row
        left, top, right, bottom = row["button"]
        side = (_FINGER_BAR - (right - left)) / 2 if finger else 0
        area = [left - side, top - side, right + side, bottom + side]
        assert row["press"] == pytest.approx(area, abs=_SAME), row
        if finger:
            assert row["pressIsButtons"], row
            assert area[1::2] == pytest.approx(row["header"][1::2], abs=_SAME), row
        assert row["takes"] == [], row
        # The row's gap is as wide, under a finger, as the square reaches
        # past its button: a square that began inside the search box
        # would take the presses on the box's last pixels, and lose its
        # own to the buttons there.
        end = left - (side or 4)
    if app:
        assert lead[2] <= end + _SAME, row
    else:
        assert lead[2] == pytest.approx(end, abs=_SAME), row


def _assert_section_row(
    row: dict, finger: bool = False, short: bool = False, docked: bool = False,
) -> None:
    """The *row* of buttons of a sub panel of the right sidebar: the
    search row of the Apps (with the "_" of a *docked* panel), the two
    buttons of the Recommendations' card, which are the same in a
    *short* window."""
    if row["id"] == "meta-launcher-section":
        _assert_search_row(row, finger, short, docked)
    else:
        _assert_card_buttons(row, finger)


def _expand(page, panel: str, button: str, press=None) -> None:
    """Press the expand *button* of *panel* and wait for the class."""
    (press or page.click)(button)
    page.wait_for_selector(f"{panel}.kiss-expanded", state="attached")
    _blended(page)


def _touch_target(page, button: str) -> list[float]:
    """The full 44px square a finger can press, centred on *button*.
    Probe just inside each edge and corner: a clipped box or a control
    over it can miss a press even when its computed size is right.
    A point that misses is named with what a press finds there (its
    tag, id and classes)."""
    box, misses = page.locator(button).evaluate(
        """(el, half) => {
          const r = el.getBoundingClientRect();
          const x = Math.round(r.left + r.width / 2), y = Math.round(r.top + r.height / 2);
          // First and last pixels: a fraction past the last can hit the next column.
          const steps = [-half, 0, half - 1];
          const points = steps.flatMap(dx => steps.map(dy => [x + dx, y + dy]));
          const found = ([a, b]) => document.elementFromPoint(a, b);
          const name = hit => hit && [hit.localName, hit.id, hit.getAttribute('class')].join(' ');
          return [[x - half, y - half, x + half, y + half],
            points.filter(point => !el.contains(found(point)))
              .map(point => [...point, name(found(point))])];
        }""",
        _FINGER_BAR / 2,
    )
    assert not misses, (button, box, misses)
    return list(box)


def _expand_on_the_wide_side(page, panel: str, button: str) -> dict:
    """Fill a phone's window with *panel*, whose *button* a phone does
    not show: the window grows as wide as the desktop page's (a tablet
    turned on its long side), where the button shows and takes a tap,
    and is the phone's again.  The panel keeps the window.  Returns the
    chat's button as the wide window shows it while the transcript
    rests at its top (``_chat_button_at_rest``), and the row that
    heads the Apps (``_SECTION_HEADERS_JS``)."""
    narrow = page.viewport_size
    assert not page.locator(button).is_visible()
    page.set_viewport_size({"width": 1000, "height": 800})
    page.wait_for_selector("body.remote-desktop", state="attached")
    _settle(page)
    wide = {
        "chat": _chat_button_at_rest(page),
        "apps": page.evaluate(_SECTION_HEADERS_JS)[0],
    }
    _touch_target(page, button)
    _expand(page, panel, button, press=page.tap)
    page.set_viewport_size(narrow)
    page.wait_for_selector("body:not(.remote-desktop)", state="attached")
    return wide


def _expand_by_api(page, panel: str, button: str) -> None:
    """Fill the window with *panel* through the page's API: the way to
    it on a phone for a panel that leaves the page when the window
    turns narrow, where its *button* is not on show."""
    assert not page.locator(button).is_visible()
    page.evaluate("panel => PanelExpand.expand(document.querySelector(panel))", panel)
    page.wait_for_selector(f"{panel}.kiss-expanded", state="attached")


def _wait_closed(page) -> None:
    """Wait until no panel fills the window and the page takes a press."""
    page.wait_for_function(
        "() => !document.querySelector('.kiss-expanded, .kiss-expand-path')"
        " && !document.body.classList.contains('kiss-panel-expanded')"
    )
    _blended(page)


def _close(page, how: str, button: str) -> None:
    """Close the panel that fills the window, with Escape or its *button*."""
    if how == "Escape":
        page.keyboard.press("Escape")
    else:
        page.click(button)
    _wait_closed(page)


def _open_long_chat(page) -> None:
    """Show the chat with the long transcript, scrolled to its end, once
    the composer has stopped asking for the keyboard: a chat that opens
    focuses the composer, and again 100 and 300ms later
    (``focusInputWithRetry``), which would take the keyboard from the
    expand button a close has just put it on."""
    page.locator(_LONG_ROW).click(timeout=30000)
    page.wait_for_function(
        "() => document.getElementById('output').scrollHeight > 3 * innerHeight", timeout=30000,
    )
    page.wait_for_timeout(400)
    page.evaluate(
        "() => { const o = document.getElementById('output'); o.scrollTop = o.scrollHeight; }"
    )
    _settle(page)
    # At its end the transcript asks for the chat's next task: the end
    # is past the row that says so until the daemon has answered.
    page.wait_for_function(_NO_FETCH_JS, timeout=30000)


@pytest.mark.parametrize(
    ("width", "dragged", "narrow"),
    [(1024, None, True), (1400, None, False), (1600, None, False), (1400, 120, True)],
    ids=["panel-205px", "panel-280px", "panel-320px", "panel-dragged-to-120px"],
)
def test_expand_buttons_end_their_rows_and_neither_sidebar_has_one(
    browser, harness, chats, width, dragged, narrow  # noqa: F811
):
    """Docked layout: the sub panels, neither with a header or a title
    (the Apps, which nothing folds and whose search row the "_" ends;
    the Recommendations, whose card holds the expand button after the
    button that folds the card) and the chat view; neither sidebar
    holds an expand button, not the Chats panel and not the Apps; the
    right sidebar as wide as the window makes it, and *dragged* down
    to its narrowest.  A
    *narrow* card's own lines begin under the line of its two
    buttons, and the kind's name is whole in every sidebar that was
    not dragged; the card of the narrowest folds to two lines.
    The row of the Apps has the back button of an app that is open
    in the place of the search box."""
    storage = {"kiss-meta-w": str(dragged)} if dragged else None
    context, page = _open(browser, harness, width=width, storage=storage)
    try:
        if dragged:
            assert page.locator("#meta-panel").bounding_box()["width"] == dragged
        page.wait_for_selector("#meta-recommendations", state="visible", timeout=30000)
        _settle(page)
        rows = page.evaluate(_SECTION_HEADERS_JS)
        assert [row["id"] for row in rows] == _SECTION_IDS
        _assert_search_row(rows[0], docked=True)
        _assert_card_buttons(rows[1], narrow=narrow)
        assert bool(rows[1]["kindCut"]) == bool(dragged), rows[1]
        assert rows[1]["foldLabel"] == "Collapse the recommendation", rows[1]
        headers = "#meta-panel > .meta-section :is(.meta-section-hdr, .sidebar-hdr)"
        assert page.locator(headers).count() == 0
        assert page.locator("#meta-launcher-section .meta-section-toggle").count() == 0

        assert page.locator(":is(#sidebar, #meta-launcher-section) .kiss-expand-btn").count() == 0
        chat = _chat_button_at_rest(page)
        left, top, right, bottom = chat["button"]
        out_left, out_top, out_right, out_bottom = chat["transcript"]
        assert [right - left, bottom - top] == pytest.approx([24, 24], abs=0.5), chat
        assert chat["onTop"] and chat["label"] == "Expand chat", chat
        # In the top right corner of the transcript, clear of what the
        # transcript holds while it rests at its top.
        assert 0 <= top - out_top <= _CORNER, chat
        assert 0 <= out_right - right <= _CORNER, chat
        for other in chat["others"]:
            assert not _overlap(chat["button"], other), chat

        # A real key press leaves the page in keyboard modality: every
        # button focused next shows its ring, and none is cut by the
        # edge its button lies against.
        page.keyboard.press("Tab")
        assert page.evaluate(_BAD_RINGS_JS) == []

        if dragged:
            # A card that narrow folds to two lines: the buttons keep
            # the first, the icon and the cut sentence have the second.
            page.click("#meta-recommendations .recommendation-tools > .meta-section-toggle")
            page.wait_for_selector("#meta-recommendations.collapsed", state="attached")
            page.wait_for_function(_CARD_AT_REST_JS, arg="meta-recommendations")
            _settle(page)
            folded = page.evaluate(_SECTION_HEADERS_JS)[1]
            _assert_card_buttons(folded, narrow=True)
            assert folded["foldLabel"] == "Show the whole recommendation", folded
            was, now = rows[1]["card"], folded["card"]
            assert now[3] - now[1] < was[3] - was[1], (was, now)

        # A press just over the expand button is the card's, which
        # the button stands on: the card's task is ready in the
        # composer, and no panel fills the window.
        box = page.locator(_section_btn("meta-recommendations")).bounding_box()
        page.mouse.click(box["x"] + box["width"] / 2, box["y"] - 1.25)
        page.wait_for_function(
            "task => document.getElementById('task-input').value === task", arg=_SUGGESTED,
        )
        assert page.locator(".kiss-expanded").count() == 0

        # An app that is open: its back button begins the row of the
        # Apps, and the "_" ends it as before.
        _open_app(page, "explorer")
        _assert_search_row(page.evaluate(_SECTION_HEADERS_JS)[0], docked=True, app=True)
    finally:
        context.close()


def test_sub_panel_fills_the_window_and_goes_back_where_it_was(
    browser, harness, chats  # noqa: F811
):
    """The Apps never fold: the fold an older page stored for them is
    not made.  Recommendations can fill the window while the Apps are
    scrolled, which stay where they were, from behind another expanded
    panel, and while their card is folded to one line.  Neither
    sidebar can: the page's API, given the Chats panel or the Apps,
    fills the window with the chat view that holds them.  The Apps
    icon, all the "_" leaves of the side panel, takes the window back
    from the panel that fills it.

    The buttons of a sub panel name it as its own label does."""
    # A narrow sidebar makes the grid scroll even in a tall window.  An
    # older page, whose Apps had a header that folded them, left them
    # folded.
    storage = {"kiss-meta-w": "205", _FOLD_KEY + "meta-launcher-section": "1"}
    context, page = _open(browser, harness, storage=storage)
    try:
        page.evaluate("() => { document.getElementById('meta-launcher').scrollTop = 40; }")
        before = _layout(page)
        assert before["scroll"]["meta-launcher-section body 0"] == 40, before["scroll"]
        assert before["folded"] == []
        shown = page.locator("#meta-launcher-section .meta-section-body >> visible=true")
        assert shown.count() == 1, "the Apps are folded"

        # Expanding Recommendations must leave the Apps scroll position
        # intact.  Their button leaves the card for the row of the
        # search box that heads them in the window, and is back in
        # the card afterwards, with the keyboard, an expand button
        # again: closed by Escape, then by the button.
        button = _section_btn("meta-recommendations")
        named = page.get_attribute("#meta-recommendations", "aria-label")
        assert named == "Recommendations", named
        rows = "el => el.parentElement.className"
        for close in ("Escape", "button"):
            assert page.locator(button).evaluate(rows) == "recommendation-tools"
            _expand(page, "#meta-recommendations", button)
            seen = _cover(page, "#meta-recommendations", button)
            _assert_fills_window(seen)
            assert seen["label"] == f"Close expanded {named}", seen
            # The body takes all the header leaves, down to the padding.
            assert seen["contentBottom"] == pytest.approx(900 - seen["padBottom"], abs=1), seen
            assert page.locator(button).evaluate(rows) == "meta-section-top"
            _close(page, close, button)
            _assert_same_layout(_layout(page), before)
            after = _cover(page, "#meta-recommendations", button)
            assert after["focused"] and after["pressed"] == "false", after
            assert after["label"] == f"Expand {named}", after
            assert after["arrows"] == ["out", "out"], after
            assert after["button"][2:] == pytest.approx([24] * 2, abs=0.5), after

        # The API is given a sub panel while the chat view fills the
        # window (which shows no sidebar then): the sub panel takes the
        # window over, and its close leaves no panel over the page.
        _expand(page, "#app", _CHAT_BTN)
        page.evaluate("() => PanelExpand.expand(document.querySelector('#meta-recommendations'))")
        page.wait_for_selector("#meta-recommendations.kiss-expanded", state="attached")
        assert page.locator("#app.kiss-expanded").count() == 0
        seen = _cover(page, "#meta-recommendations", button)
        _assert_fills_window(seen)
        assert seen["label"] == f"Close expanded {named}", seen
        _close(page, "Escape", button)
        _assert_same_layout(_layout(page), before)

        # Given a sidebar, neither of which has a button, the API
        # fills the window with the nearest panel that holds it and
        # has one: the chat view.
        for sidebar in ("#sidebar", "#meta-launcher-section"):
            page.evaluate("panel => PanelExpand.expand(document.querySelector(panel))", sidebar)
            assert page.evaluate("() => PanelExpand.expanded().id") == "app", sidebar
            _assert_fills_window(_cover(page, "#app", _CHAT_BTN))
            _close(page, "Escape", _CHAT_BTN)
            _assert_same_layout(_layout(page), before)

        # A folded sub panel shows what it holds while it fills the
        # window, and is folded again afterwards: Recommendations,
        # whose card the button beside the expand button folds to one
        # line (the card's icon and its task; the name of its kind
        # goes), which gives the Apps the room the card's other lines
        # had.
        whole = page.locator("#meta-recommendations .recommendation-kind >> visible=true")
        assert whole.count() == 1
        toggle = "#meta-recommendations .recommendation-tools > .meta-section-toggle"
        page.click(toggle)
        page.wait_for_selector("#meta-recommendations.collapsed", state="attached")
        # The card changes where it stands (main.js settleSidePanel).
        page.wait_for_function(_CARD_AT_REST_JS, arg="meta-recommendations")
        assert whole.count() == 0
        folded = _layout(page)
        assert folded["folded"] == ["meta-recommendations"]
        card, apps_body = "meta-recommendations body 0", "meta-launcher-section body 0"
        gave = before["boxes"][card][3] - folded["boxes"][card][3]
        took = folded["boxes"][apps_body][3] - before["boxes"][apps_body][3]
        assert gave > 10 and took == pytest.approx(gave, abs=0.5), (before, folded)
        # Kept where the older page kept the fold of the Apps.
        kept = page.evaluate("key => localStorage.getItem(key)", _FOLD_KEY + "meta-recommendations")
        assert kept == "1", kept
        # The folded card keeps the two buttons in its corner, the
        # fold button named for what it does now: the press area of
        # each is all its own there too.
        rows = page.evaluate(_SECTION_HEADERS_JS)
        for row in rows:
            _assert_section_row(row, docked=True)
        assert rows[1]["foldLabel"] == "Show the whole recommendation", rows[1]
        _expand(page, "#meta-recommendations", button)
        seen = _cover(page, "#meta-recommendations", button)
        _assert_fills_window(seen)
        assert whole.count() == 1 and not page.locator(toggle).is_visible()
        assert seen["contentBottom"] == pytest.approx(900 - seen["padBottom"], abs=1), seen
        page.keyboard.press("Escape")
        _wait_closed(page)
        assert whole.count() == 0
        _assert_same_layout(_layout(page), folded)
        assert _cover(page, "#meta-recommendations", button)["focused"]
        # Unfolded, it is where it was, and so are the Apps.
        page.click(toggle)
        page.wait_for_selector("#meta-recommendations:not(.collapsed)", state="attached")
        page.wait_for_function(_CARD_AT_REST_JS, arg="meta-recommendations")
        assert whole.count() == 1
        _assert_same_layout(_layout(page), before)

        # The other theme: the ground of each kind of panel lets nothing
        # shine through there either.
        light = page.evaluate("document.body.classList.contains('light-theme')")
        page.click("#theme-btn")
        page.wait_for_function(
            "was => document.body.classList.contains('light-theme') !== was", arg=light,
        )
        for panel, its_button in (("#meta-recommendations", button), ("#app", _CHAT_BTN)):
            _expand(page, panel, its_button)
            _assert_fills_window(_cover(page, panel, its_button))
            page.keyboard.press("Escape")
            _wait_closed(page)

        # The "_" collapses the side panel to the Apps icon of the
        # strip, which a panel that fills the window leaves in reach:
        # pressed there, the icon gives the window back first, and the
        # side panel is as it was, an app still open in the Apps.
        _open_app(page, "explorer")
        opened = _layout(page)
        page.click("#meta-collapse-btn")
        page.wait_for_selector("#meta-apps-btn", state="visible")
        _expand(page, "#app", _CHAT_BTN)
        page.click("#meta-apps-btn")
        _wait_closed(page)
        _assert_same_layout(_layout(page), opened)
        assert page.evaluate("document.activeElement.id") == "meta-collapse-btn"

        # The separator over the card is a drag handle and keeps all of
        # its band: a press on its lowest pixel row, straight above the
        # card's expand button, is neither the button's nor the card's.
        # (Last: the press of a drag pins the heights of the sub panels
        # above the separator.)
        box = page.locator(button).bounding_box()
        band = page.locator("#meta-launcher-section + .meta-section-resizer").bounding_box()
        assert band["y"] + band["height"] <= box["y"], (band, box)
        page.mouse.click(box["x"] + box["width"] / 2, band["y"] + band["height"] - 0.5)
        assert page.locator(".kiss-expanded").count() == 0
        assert page.get_attribute(button, "aria-expanded") == "false"
        assert page.input_value("#task-input") == ""
    finally:
        context.close()


def test_chat_view_fills_the_window_and_what_was_scrolled_goes_back(
    browser, harness, chats  # noqa: F811
):
    """The chat view with a long transcript at its end, beside a Chats
    list that is scrolled; and the form of the settings at its top, a
    pixel from its end and at its end, scrolled while the settings
    fill the window."""
    context, page = _open(browser, harness)
    try:
        _open_long_chat(page)
        _assert_chat_button_clear_of_the_task(page)
        page.wait_for_function(
            "() => { const l = document.getElementById('history-list');"
            " return l.scrollHeight > l.clientHeight + 200; }", timeout=30000,
        )
        page.evaluate("() => { document.getElementById('history-list').scrollTop = 120; }")
        before = _layout(page)
        assert before["scroll"]["#history-list"] == 120
        view = page.evaluate(_CHAT_VIEW_JS)
        assert view["fromEnd"] <= 1, view
        assert view["shown"]["sidebar"] and view["shown"]["meta"], view

        for close in ("button", "Escape"):
            _expand(page, "#app", _CHAT_BTN)
            seen = _cover(page, "#app", _CHAT_BTN)
            _assert_fills_window(seen)
            assert seen["label"] == "Close expanded chat", seen
            # The strip on top, then the transcript and the composer,
            # edge to edge, down to the window's bottom; both side
            # panels are gone, a chat without sub-agents has no tab
            # bar, and #app has no margin of the docked layout left.
            view = page.evaluate(_CHAT_VIEW_JS)
            width, height = view["window"]
            assert view["strip"][3] > 20 and view["gap"] == 0, view
            assert view["strip"] == pytest.approx(
                [0, 0, width, view["output"][1]], abs=1), view
            assert view["output"] == pytest.approx(
                [0, view["strip"][3], width, view["composer"][1]], abs=1), view
            assert view["composer"] == pytest.approx(
                [0, view["output"][3], width, height], abs=1), view
            assert view["shown"] == {"tabBar": False, "sidebar": False, "meta": False}, view
            assert view["margins"] == ["0px"] * 4, view
            _close(page, close, _CHAT_BTN)
            _assert_same_layout(_layout(page), before)
            assert _cover(page, "#app", _CHAT_BTN)["focused"]
            # The transcript was at its end and is there again.
            assert page.evaluate(_CHAT_VIEW_JS)["fromEnd"] <= 1

        # A list at its top is at its top again, however far it was
        # scrolled while its panel filled the window, also when it
        # holds a single pixel more than it shows: that is not a list
        # that follows its end, whatever it shows and wherever it
        # stands by the time the panel is back.
        settings = ("#settings-panel", "#settings-panel > .kiss-expand-btn")
        page.evaluate(_CLICK_JS, "#settings-row")
        page.wait_for_selector(settings[1], state="visible")
        assert page.evaluate(_ONE_PIXEL_MORE_JS) == [1, 0]
        _expand(page, *settings)
        _close(page, "Escape", settings[1])
        assert page.evaluate(_LIST_STANDS_JS) == [1, 0]
        _expand(page, *settings)
        assert page.evaluate(_LIST_STANDS_JS, {"less": 300, "top": 150}) == [301, 150]
        _close(page, "Escape", settings[1])
        assert page.evaluate(_LIST_STANDS_JS) == [301, 0]

        # One pixel from its end it is there again, to the pixel.
        assert page.evaluate(_LIST_STANDS_JS, {"top": 300}) == [301, 300]
        _expand(page, *settings)
        assert page.evaluate(_LIST_STANDS_JS, {"top": 20}) == [301, 20]
        _close(page, "Escape", settings[1])
        assert page.evaluate(_LIST_STANDS_JS) == [301, 300]

        # Scrolled to its end, it shows its end again where that went
        # on while the panel filled the window.
        assert page.evaluate(_LIST_STANDS_JS, {"top": 301}) == [301, 301]
        _expand(page, *settings)
        assert page.evaluate(_LIST_STANDS_JS, {"less": 100, "top": 20}) == [401, 20]
        _close(page, "Escape", settings[1])
        assert page.evaluate(_LIST_STANDS_JS) == [401, 401]
    finally:
        context.close()


_DELIVER_JS = "data => window.dispatchEvent(new MessageEvent('message', {data}))"
_CLICK_JS = "selector => document.querySelector(selector).click()"

# The panels that open in the flow of the page: the panel, its expand
# button, its name, what opens it (a control, clicked by a script in
# the page, which reaches the Settings row a phone keeps on its Chats
# screen; or a message of the daemon), what closes it, its own "x" (or
# None), and whether what it holds reaches the window's bottom while
# it fills the window (the box of the sign-in panel stands in the
# middle; the tips are measured in their shadow tree).
_INLINE_PANELS = (
    ("#settings-panel", "#settings-panel > .kiss-expand-btn", "settings",
     "#settings-row", "#settings-panel-close", "#settings-panel-close", True),
    ("#tricks-panel", "#tricks-panel > .kiss-expand-btn", "promptlets",
     "#tricks-btn", "#tricks-panel-close", "#tricks-panel-close", True),
    ("#folder-picker", "#folder-picker .folder-picker-hdr > .kiss-expand-btn", "folder picker",
     "#input-save-btn", "#folder-picker .folder-picker-cancel",
     "#folder-picker .folder-picker-close", True),
    ("#signin-modal", "#signin-modal > .kiss-expand-btn", "sign-in",
     {"type": "signin", "title": "Sign in", "providers": [{"id": "google", "label": "Google"}]},
     "#signin-modal-later", None, False),
    ("kiss-tips-panel", "kiss-tips-panel > .kiss-expand-btn", "tips",
     {"type": "tipsData", "tips": ["One.", "Two."], "show": True}, None, None, False),
)

# The boxes of the expand button, of the drawing it shows and of the
# panel's own "x" (null without one or while it is not displayed),
# whether the button is what a press on its middle hits, the controls
# of the panel that the box of the button's presses lies over (the
# panel's "x" is one of them; under a finger that box is the 44px one
# around the button, its ::before), and the region of the tips in
# their shadow tree.
_INLINE_BUTTONS_JS = """([panelSel, buttonSel, ownSel]) => {
  const box = el => {
    const r = el.getBoundingClientRect();
    return r.width ? [r.left, r.top, r.width, r.height] : null;
  };
  const panel = document.querySelector(panelSel);
  const button = document.querySelector(buttonSel);
  const root = panel.shadowRoot || panel;
  const own = panel.shadowRoot
    ? root.querySelector('.tips-close')
    : ownSel && document.querySelector(ownSel);
  const b = button.getBoundingClientRect();
  const finger = getComputedStyle(button, '::before');
  const half = side =>
    Math.max(b[side], finger.content === 'none' ? 0 : parseFloat(finger[side])) / 2;
  const x = b.left + b.width / 2, y = b.top + b.height / 2;
  const under = el => {
    const r = el.getBoundingClientRect();
    return el !== button
      && Math.min(r.right, x + half('width')) - Math.max(r.left, x - half('width')) > 0.5
      && Math.min(r.bottom, y + half('height')) - Math.max(r.top, y - half('height')) > 0.5;
  };
  const region = root.querySelector('.tips-panel');
  return {
    button: box(button),
    glyph: Array.from(button.querySelectorAll('svg')).map(box).find(Boolean),
    own: own ? box(own) : null,
    onTop: button.contains(document.elementFromPoint(x, y)),
    press: [2 * half('width'), 2 * half('height')],
    over: Array.from(root.querySelectorAll('button, input, select, textarea, a[href]'))
      .filter(under).map(el => el.id || el.className),
    label: button.getAttribute('aria-label'),
    region: region ? box(region) : null,
    panel: box(panel),
  };
}"""


@pytest.mark.parametrize(
    ("width", "height", "phone", "size"),
    [(1400, 900, False, 24), (390, 844, True, 28)],
    ids=["desktop", "phone"],
)
def test_panels_in_the_flow_of_the_page_fill_the_window_and_go_back(
    browser, harness, chats, width, height, phone, size  # noqa: F811
):
    """The settings, the promptlets, the folder picker, the sign-in
    panel and the tips each have a compact button in their top right
    corner, clear of the panel's own "x" and of every other control of
    the panel; a press makes the panel fill the window with the close
    button in that corner, as large as the expand button was, drawing
    and all, over none of the panel's controls (under a finger the
    44px box of its presses is over none either, in both states), and
    Escape or the button brings the panel back as it was, open: the
    key gives the window back before it is the panel's own again
    (Cancel of the folder picker, "Not now" of the sign-in panel)."""
    context, page = _open(browser, harness, width=width, height=height, phone=phone)
    try:
        if phone:
            page.tap("#input-drawer-btn[aria-expanded=false]")
        page.fill("#task-input", "a prompt to save")
        for panel, button, name, opener, closer, own, to_bottom in _INLINE_PANELS:
            if isinstance(opener, str):
                page.evaluate(_CLICK_JS, opener)
            else:
                page.evaluate(_DELIVER_JS, opener)
            page.wait_for_selector(button, state="visible")
            _settle(page)
            before = _layout(page)
            at_rest = page.evaluate(_INLINE_BUTTONS_JS, [panel, button, own])
            box, top_right = at_rest["button"], at_rest["panel"]
            assert at_rest["label"] == f"Expand {name}" and at_rest["onTop"], (name, at_rest)
            assert box[2:] == pytest.approx([size, size], abs=0.5), (name, at_rest)
            assert at_rest["glyph"][2:] == pytest.approx([14, 14], abs=0.5), (name, at_rest)
            # In the panel's top right corner.
            assert box[1] - top_right[1] <= _CORNER, (name, at_rest)
            assert top_right[0] + top_right[2] - (box[0] + box[2]) <= _CORNER, (name, at_rest)
            press = [_FINGER_BAR, _FINGER_BAR] if phone else box[2:]
            assert at_rest["press"] == pytest.approx(press, abs=0.5), (name, at_rest)
            assert at_rest["over"] == [], (name, at_rest)
            assert bool(at_rest["own"]) == (name != "sign-in"), (name, at_rest)
            if phone:
                target = _touch_target(page, button)
                if own:
                    assert not _overlap(target, _touch_target(page, own)), name
            _expand(page, panel, button)
            seen = _cover(page, panel, button)
            _assert_fills_window(seen, size=size, to_bottom=to_bottom)
            assert seen["label"] == f"Close expanded {name}", seen
            filling = page.evaluate(_INLINE_BUTTONS_JS, [panel, button, own])
            assert filling["own"] is None and filling["over"] == [], (name, filling)
            assert [filling["button"][2:], filling["glyph"][2:], filling["press"]] == [
                pytest.approx(box[2:], abs=_SAME), pytest.approx(at_rest["glyph"][2:], abs=_SAME),
                pytest.approx(press, abs=0.5),
            ], (name, at_rest, filling)
            if filling["region"]:
                room = seen["top"]
                assert filling["region"] == pytest.approx(
                    [0, room, width, height - room], abs=1), filling
            for how in ("Escape", "button"):
                _close(page, how, button)
                _assert_same_layout(_layout(page), before)
                back = page.evaluate(_INLINE_BUTTONS_JS, [panel, button, own])
                assert back["button"] == pytest.approx(box, abs=0.5), (name, how, back)
                if how == "Escape":
                    _expand(page, panel, button)
            if closer:
                page.evaluate(_CLICK_JS, closer)
            else:
                page.evaluate("() => document.querySelector('kiss-tips-panel').close()")
            page.wait_for_selector(button, state="hidden")
    finally:
        context.close()


def test_escape_closes_an_open_popover_before_the_panel(
    browser, harness, chats  # noqa: F811
):
    """A Chats row's menu and the History filter menu, open while the
    Recommendations fill the window (at Enter on their button: a press
    beside the menu would close it): the first Escape is the menu's,
    the next gives the window back."""
    context, page = _open(browser, harness)
    try:
        panel, button = "#meta-recommendations", _section_btn("meta-recommendations")
        row = page.locator("#history-list .history-chat-header").first
        row.hover()
        row.locator(":scope > .sidebar-item-more").click()
        for menu in (
            "#sidebar .sidebar-item-actions:popover-open", "#history-filter-menu:popover-open",
        ):
            page.wait_for_selector(menu, state="visible")
            page.press(button, "Enter")
            page.wait_for_selector(f"{panel}.kiss-expanded")
            assert page.is_visible(menu), menu
            page.keyboard.press("Escape")
            page.wait_for_function("() => !document.querySelector('#sidebar :popover-open')")
            _assert_fills_window(_cover(page, panel, button))
            page.keyboard.press("Escape")
            _wait_closed(page)
            assert not _cover(page, panel, button)["expanded"]
            if "history-filter" not in menu:
                page.click("#history-filter-btn")
    finally:
        context.close()


# Whether a panel fills the window, and whether the browser shows the
# page as a blend of two pictures of it (a view transition is under way).
# The document tells the first: `PanelExpand.expanded()` would make a
# change that waits for its frame.
_FILLS_AND_BLENDS_JS = (
    "[!!document.querySelector('.kiss-expanded'),"
    " document.documentElement.matches(':active-view-transition')]"
)
# What every frame from now on shows of that (`window.__frames`), and how
# long the animations of the two pictures take.
_WATCH_BLEND_JS = f"""() => {{
  const frames = window.__frames = [];
  const sample = () => {{
    const parts = document.getAnimations().map(a => a.effect).filter(
      e => e.pseudoElement && e.pseudoElement.startsWith('::view-transition'));
    const [fills, blends] = {_FILLS_AND_BLENDS_JS};
    frames.push({{
      fills, blends, ms: [...new Set(parts.map(e => e.getComputedTiming().duration))]}});
    requestAnimationFrame(sample);
  }};
  requestAnimationFrame(sample);
}}"""
_PRESS_JS = f"""button => {{
  document.querySelector(button).click();
  return {_FILLS_AND_BLENDS_JS};
}}"""


def _frames_until(page, act, fills: bool) -> list[dict]:
    """Do *act* (a press, a key) and return what every frame showed from
    then until the window is at rest, a panel filling it or not (*fills*)."""
    page.evaluate("() => { window.__frames.length = 0; }")
    act()
    page.wait_for_function(
        "fills => window.__frames.some(f => f.fills === fills) && !window.__frames.at(-1).blends",
        arg=fills,
    )
    return list(page.evaluate("() => window.__frames"))


def test_a_press_and_escape_blend_the_two_pictures_of_the_window(browser, harness):  # noqa: F811
    """A panel takes the window, and gives it back, in one step.  The
    user's press and Escape show that step as a blend of the window
    before it into the window after it, 120ms long: nothing comes or
    leaves at once.  The page's own calls change the window at once, and
    so does a press on a hidden page or of a user who wants less motion."""
    context, page = _open(browser, harness)
    thrown: list = []
    page.on("pageerror", partial(thrown.append))
    try:
        button = _section_btn("meta-recommendations")
        page.evaluate(_WATCH_BLEND_JS)
        press, escape = partial(page.click, button), partial(page.keyboard.press, "Escape")
        for act, fills in ((press, True), (press, False), (press, True), (escape, False)):
            frames = _frames_until(page, act, fills)
            changed = next(frame for frame in frames if frame["fills"] is fills)
            assert changed["blends"], frames
            assert {tuple(frame["ms"]) for frame in frames if frame["ms"]} == {(120,)}, frames

        # The page's own calls: there and back at once, with no blend.
        assert page.evaluate(
            "() => { PanelExpand.expand(document.getElementById('meta-recommendations'));"
            f" const there = {_FILLS_AND_BLENDS_JS}; PanelExpand.close();"
            f" return [there, {_FILLS_AND_BLENDS_JS}]; }}"
        ) == [[True, False], [False, False]]

        # Less motion wanted: the press is the change.
        page.emulate_media(reduced_motion="reduce")
        assert page.evaluate(_PRESS_JS, button) == [True, False]
        assert page.evaluate(_PRESS_JS, button) == [False, False]
        page.emulate_media(reduced_motion="no-preference")

        # A page is hidden while it is being left (headless Chromium calls
        # it visible in every other state): a press that arrives then.
        page.evaluate(
            f"""button => document.addEventListener('visibilitychange', () => {{
              const seen = ({_PRESS_JS})(button);
              sessionStorage.setItem('hidden press', JSON.stringify([document.hidden, ...seen]));
            }})""",
            button,
        )
        reload_retrying_network_change(page)
        left = json.loads(page.evaluate("() => sessionStorage.getItem('hidden press')"))
        assert left == [True, True, False]
        assert thrown == []
    finally:
        context.close()


# What fills the window (its id, null when nothing does) and what has
# the keyboard: "button" for the element *button* finds, else its id.
_FILLS_AND_KEYBOARD_JS = """button => {
  const filling = document.querySelector('.kiss-expanded');
  const at = document.activeElement;
  return [filling && filling.id, at === document.querySelector(button) ? 'button' : at.id];
}"""
# How wide and how high the tips are; null when the page has none.
_TIPS_SIZE_JS = """() => {
  const tips = document.querySelector('kiss-tips-panel');
  return tips && [tips.offsetWidth, tips.offsetHeight];
}"""


def _keys(page, *keys: str) -> None:
    """Press *keys*, one right after the other, and wait out the blend."""
    for key in keys:
        page.keyboard.press(key)
    _blended(page)


def test_a_key_right_after_a_key_finds_the_window_as_that_key_left_it(browser, harness):  # noqa: F811
    """A press and Escape change the window a frame or two later, when
    the browser has the first picture of the blend.  A key that comes
    before that frame finds the change made: Enter and then Escape, or
    Enter twice, on a sub panel's expand button leave the panel in its
    place and the keyboard on the button; Escape and then Tab leave the
    keyboard one stop past the button, where they leave it for a user
    who wants less motion; and Enter and then Escape on the expand
    button of the tips, unfolded in the Settings, leave the tips open
    and as large as they were (the tips' own handler of Escape closes
    tips that do not fill the window)."""
    context, page = _open(browser, harness)
    try:
        cards, tips = _section_btn("meta-recommendations"), "kiss-tips-panel > .kiss-expand-btn"
        # The page's start-up focus of the composer would take the
        # keyboard from the button between two of the keys.
        _wait_startup_focus(page)
        page.focus(cards)
        for second in ("Escape", "Enter"):
            _keys(page, "Enter", second)
            assert page.evaluate(_FILLS_AND_KEYBOARD_JS, cards) == [None, "button"], second
        ends = []
        for motion in ("reduce", "no-preference"):
            page.emulate_media(reduced_motion=motion)
            _expand(page, "#meta-recommendations", cards)
            _keys(page, "Escape", "Tab")
            ends.append(page.evaluate(_FILLS_AND_KEYBOARD_JS, cards))
        assert ends[0][0] is None and ends[0][1] != "button" and ends[1] == ends[0], ends

        page.evaluate(_CLICK_JS, "#settings-row")
        page.click("#tips-btn")
        page.focus(tips)
        _settle(page)
        size = page.evaluate(_TIPS_SIZE_JS)
        _keys(page, "Enter", "Escape")
        assert page.evaluate(_FILLS_AND_KEYBOARD_JS, tips) == [None, "button"]
        assert page.evaluate(_TIPS_SIZE_JS) == size and size[0] < page.viewport_size["width"]
    finally:
        context.close()


# What the Recommendations hear from now on (whether they fill the
# window), and every error of the page that nothing handled:
# `window.__told`.
_TELL_JS = """() => {
  window.__told = [];
  document.getElementById('meta-recommendations').addEventListener(
    'kiss-panel-expand', event => window.__told.push(event.detail.expanded));
  window.addEventListener('unhandledrejection', event => window.__told.push(String(event.reason)));
}"""
# What the page does in one task: `A` and `B` are the expand buttons
# of the Recommendations (`cards`) and of the chat view (`chat`),
# and `hide` is how the page hides what it lets leave.
_ONE_TASK_JS = """([a, b]) => {{
  const [A, B] = [a, b].map(button => document.querySelector(button));
  const [cards, chat] = ['meta-recommendations', 'app'].map(id => document.getElementById(id));
  const hide = el => {{ el.hidden = true; }};
  {steps}
}}"""
# What fills the window, and what `window.__told` holds since it was
# last read.
_FILLS_AND_TOLD_JS = """() => {
  const filling = document.querySelector('.kiss-expanded');
  return [filling && filling.id, window.__told.splice(0)];
}"""
# A press whose change waits for its frame and what the page does
# before that frame; what fills the window in the end; and what the
# sub panel heard on the way.
_BEFORE_THE_FRAME: tuple[tuple[str, str | None, list[bool]], ...] = (
    ("A.click(); PanelExpand.expand(chat); cards.hidden = true;", "app", [True, False]),
    ("cards.hidden = false; PanelExpand.expand(cards); A.click(); PanelExpand.close();"
     " PanelExpand.expand(cards);", "meta-recommendations", [True, False, True]),
    ("A.click(); PanelExpand.close(); PanelExpand.expand(chat);", "app", [False]),
    ("B.click(); PanelExpand.close();", None, []),
    ("A.click(); KissPresence.leave(cards, hide);", None, []),
)


def test_a_change_that_waits_for_its_frame_is_made_before_what_the_page_does_next(
    browser, harness  # noqa: F811
):
    """A press asks for a panel over the window, or for the window
    back, and the change waits a frame or two for the first picture of
    the blend.  What the page does before that frame (it gives the
    window to a panel, or takes it back) finds the change made, and
    nothing more is changed when the frame comes: the page's call has
    the last word.  A panel the page lets leave before the frame
    (KissPresence) is not put over the window, which the sub panel
    would hear, and neither are tips on their way out.  A change that
    throws is told once."""
    context, page = _open(browser, harness)
    try:
        page.evaluate(_TELL_JS)
        buttons = [_section_btn("meta-recommendations"), _CHAT_BTN]
        for steps, fills, told in _BEFORE_THE_FRAME:
            page.evaluate(_ONE_TASK_JS.format(steps=steps), buttons)
            _blended(page)
            assert page.evaluate(_FILLS_AND_TOLD_JS) == [fills, told], steps

        page.evaluate(_DELIVER_JS, {"type": "tipsData", "tips": ["One."], "show": True})
        page.wait_for_selector("kiss-tips-panel > .kiss-expand-btn", state="visible")
        assert page.evaluate(
            "() => { const tips = document.querySelector('kiss-tips-panel'); tips.close();"
            " PanelExpand.expand(tips);"
            " return ['leaving' in tips.dataset, !!PanelExpand.expanded()]; }"
        ) == [True, False]

        # A form whose field is named like the method that finds a
        # panel's boxes: the change throws.  The page's observer has
        # seen the form before the field is there.
        page.evaluate(
            "() => { const form = document.body.appendChild(document.createElement('form'));"
            " form.id = 'named'; PanelExpand.attach(form); }"
        )
        page.evaluate(
            "() => { const form = document.getElementById('named');"
            " form.appendChild(document.createElement('input')).name = 'querySelectorAll';"
            " PanelExpand.attach(form).click(); }"
        )
        page.wait_for_function("() => window.__told.length")
        _settle(page)
        told = page.evaluate(_FILLS_AND_TOLD_JS)[1]
        assert len(told) == 1 and "querySelectorAll" in told[0], told
    finally:
        context.close()


# A panel of two rows, one under the other, each with a button of its
# own at its end: the rows that are not hidden head the panel.
_TWO_ROWS_JS = """() => {
  const panel = document.body.appendChild(document.createElement('div'));
  panel.id = 'two-rows';
  panel.style.cssText =
    'position: fixed; z-index: 99999; top: 80px; left: 80px; width: 320px; text-align: right';
  for (const id of ['row-a', 'row-b']) {
    const row = panel.appendChild(document.createElement('div'));
    row.id = id;
    row.className = 'row';
    row.appendChild(document.createElement('button')).textContent = id;
  }
  panel.lastElementChild.hidden = true;
  return PanelExpand.attach(panel, {label: 'two rows', header: '.row:not([hidden])'}).offsetWidth;
}"""
# The second row of that panel comes (`show`) or leaves, as the page
# shows and hides (KissPresence).  Told: the picture of the panel's
# button in the frame of the change (the row it is in, whether it is
# for the eye alone, how far its box is from the button's); how far
# to the right the own button of each row went in that frame; for
# every frame of the next 300ms how much of the button is seen where
# it stands, itself and its picture (the opacities of each and of all
# that holds it); and how many buttons the panel has in the end.
_SWITCH_ROWS_JS = """async show => {
  const panel = document.getElementById('two-rows');
  const rows = [...panel.querySelectorAll('.row')];
  const button = PanelExpand.attach(panel);
  const pictureOf = () => panel.querySelector('.kiss-expand-btn[aria-hidden="true"]');
  const leftOf = node => node.getBoundingClientRect().left;
  const seenOf = node => {
    let seen = 1;
    for (let up = node; up; up = up.parentElement) seen *= Number(getComputedStyle(up).opacity);
    return seen;
  };
  const before = rows.map(row => leftOf(row.firstElementChild));
  if (show) {
    rows[1].hidden = false;
    KissPresence.come(rows[1]);
  } else {
    KissPresence.leave(rows[1], row => { row.hidden = true; });
  }
  await null;
  const picture = pictureOf();
  const [at, of] = [picture, button].map(node => node && node.getBoundingClientRect());
  const told = {
    picture: picture && {
      row: picture.parentElement.id,
      eye: picture.getAttribute('aria-hidden') === 'true' && picture.inert && !picture.id,
      off: Math.max(Math.abs(at.left - of.left), Math.abs(at.top - of.top)),
    },
    moved: rows.map((row, i) => leftOf(row.firstElementChild) - before[i]),
    frames: [],
  };
  for (const until = performance.now() + 300; performance.now() < until;) {
    await new Promise(requestAnimationFrame);
    const left = pictureOf();
    told.frames.push(1 - (1 - seenOf(button)) * (1 - (left ? seenOf(left) : 0)));
  }
  told.buttons = panel.querySelectorAll('.kiss-expand-btn').length;
  return told;
}"""


def test_a_button_moved_to_another_row_is_seen_in_its_place_at_once(browser, harness):  # noqa: F811
    """The row that heads a panel may change, and the button goes to
    the new one: the thread of a chat between apps opens, and its
    header comes in from nothing, or closes, and lies over the
    conversation while it fades out (KissPresence).  A picture of the
    button fades out over the button's new place meanwhile: at least
    four fifths of the button are seen there in every frame.  The
    picture is for the eye alone and stands in the row the button
    left: out of the flow of a row that stays, whose own button takes
    the room at once, and in the button's room in a row that leaves,
    where nothing moves (the own button of the row the button comes
    back to makes room for it).  It is gone when it has faded, and
    none is made for a user who wants less motion."""
    context, page = _open(browser, harness)
    try:
        wide = page.evaluate(_TWO_ROWS_JS)
        _settle(page)
        for show, left, moved in ((True, "row-a", [wide]), (False, "row-b", [-wide, 0])):
            told = page.evaluate(_SWITCH_ROWS_JS, show)
            picture = told["picture"]
            assert picture and picture["row"] == left and picture["eye"], told
            assert picture["off"] < 0.5, told
            assert told["moved"][: len(moved)] == pytest.approx(moved, abs=0.5), told
            assert min(told["frames"]) >= 0.8 and told["frames"][-1] == 1, told
            assert told["buttons"] == 1, told
        page.emulate_media(reduced_motion="reduce")
        told = page.evaluate(_SWITCH_ROWS_JS, True)
        assert told["picture"] is None and told["buttons"] == 1, told
    finally:
        context.close()


def test_fold_button_is_the_twin_of_send_and_folds_the_composer_to_itself(
    browser, harness, chats  # noqa: F811
):
    """Looks in both themes, place, the fold and its way back, a reload.
    Send is 34px across for a mouse, and so is its twin."""
    context, page = _open(browser, harness)
    try:
        _open_long_chat(page)
        page.fill("#task-input", "a prompt to send")
        grounds = []
        for _ in range(2):
            # The pointer is over neither button: no hover colours.
            page.mouse.move(700, 300)
            looks = page.evaluate(_TWINS_JS)
            assert not looks["sendDisabled"], looks
            assert looks["fold"] != looks["send"], looks
            assert looks["send"]["width"] == looks["send"]["height"] == "34px", looks
            page.hover("#send-btn")
            hovered = page.evaluate(_TWINS_JS)
            # Under the pointer Send glows; its fill stays the brand's.
            assert hovered["glow"]["send"] != looks["glow"]["send"], hovered
            # Folded, the button in the bar is Send's twin, at rest and
            # under the pointer.
            page.click("#input-drawer-btn")
            page.wait_for_selector("#input-area.drawer-folded", state="attached")
            page.hover("#input-drawer-btn")
            twin = page.evaluate(_TWINS_JS)
            assert [twin["fold"], twin["glow"]["fold"]] == [
                hovered["send"], hovered["glow"]["send"],
            ], twin
            page.mouse.move(700, 300)
            twin = page.evaluate(_TWINS_JS)
            assert [twin["fold"], twin["glow"]["fold"]] == [
                looks["send"], looks["glow"]["send"],
            ], twin
            page.click("#input-drawer-btn")
            page.wait_for_selector("#input-area:not(.drawer-collapsed)", state="attached")
            grounds.append(looks["send"]["backgroundColor"])
            page.click("#theme-btn")
            page.wait_for_function(
                "was => document.body.classList.contains('light-theme') !== was",
                arg=looks["light"],
            )
        assert grounds[0] != grounds[1], grounds

        # Over the open composer: a handle on the top edge of the text
        # box, above every other control.  (The composer folds and
        # unfolds in steps: it is read once it is at rest.)
        page.wait_for_function(_COMPOSER_AT_REST_JS)
        before = page.evaluate(_COMPOSER_JS)
        controls = before["controls"]
        fold, text = controls["input-drawer-btn"], controls["task-input"]
        assert fold[0] + fold[2] / 2 == pytest.approx(text[0] + text[2] / 2, abs=12), controls
        others = [box for name, box in controls.items() if name != "input-drawer-btn"]
        assert fold[1] + fold[3] <= min(box[1] for box in others) + fold[3] / 2, controls
        assert len(controls) > 4 and before["pressed"] == "true", before

        # Folded: the button alone, where the button row starts; the
        # transcript takes the height the composer gave up.
        page.click("#input-drawer-btn")
        page.wait_for_selector("#input-area.drawer-folded", state="attached")
        page.wait_for_function(_COMPOSER_AT_REST_JS)
        folded = page.evaluate(_COMPOSER_JS)
        assert list(folded["controls"]) == ["input-drawer-btn"], folded
        assert folded["pressed"] == "false", folded
        stays = folded["controls"]["input-drawer-btn"]
        send = controls["send-btn"]
        first = min(box[0] for name, box in controls.items()
                    if name not in ("task-input", "input-drawer-btn"))
        assert stays[0] == pytest.approx(first, abs=1), (stays, controls)
        assert stays[1] + stays[3] == pytest.approx(send[1] + send[3], abs=1), (stays, send)
        assert stays[2:] == [34, 34], stays
        given_up = before["area"][3] - folded["area"][3]
        assert given_up > 20, (before, folded)
        assert folded["output"][3] - before["output"][3] == pytest.approx(given_up, abs=1), folded
        assert folded["overflow"] <= 0, folded

        # The fold is the tab's state: a reload keeps it.
        reload_retrying_network_change(page)
        page.wait_for_selector("#input-area.drawer-folded", state="attached", timeout=30000)
        page.wait_for_function(
            "() => document.getElementById('output').scrollHeight > 3 * innerHeight", timeout=30000,
        )
        _dismiss_toasts(page)
        again = page.evaluate(_COMPOSER_JS)
        assert list(again["controls"]) == ["input-drawer-btn"], again
        assert again["controls"]["input-drawer-btn"] == pytest.approx(stays, abs=1), again

        # It is this browser tab's (the page keeps it in the tab's
        # session storage): a second tab of the browser opens with the
        # whole composer and leaves this one folded.
        other = context.new_page()
        goto_retrying_network_change(other, harness.base_url + "/")
        other.wait_for_selector("#task-input", state="visible", timeout=30000)
        assert other.evaluate(_COMPOSER_JS)["classes"] == []
        other.close()
        assert page.evaluate(_COMPOSER_JS)["classes"] == ["drawer-collapsed", "drawer-folded"]

        # A second press brings every control back to its box.
        page.click("#input-drawer-btn")
        page.wait_for_selector("#input-area:not(.drawer-collapsed)", state="attached")
        page.wait_for_function(_COMPOSER_AT_REST_JS)
        back = page.evaluate(_COMPOSER_JS)
        assert back["controls"].keys() == controls.keys(), back
        for name, box in controls.items():
            assert back["controls"][name] == pytest.approx(box, abs=1), name
        assert back["area"] == pytest.approx(before["area"], abs=1), back
        assert back["output"] == pytest.approx(before["output"], abs=1), back
        assert back["pressed"] == "true", back
    finally:
        context.close()


def test_tablet_chat_grip_keeps_the_presses_above_expand(browser, harness):  # noqa: F811
    """A tap and a drag on the lower half of Move chat, directly above
    the expand button, belong to the grip. The entire 44px
    expand target fits between the grip and the transcript's text."""
    context, page = _open(browser, harness, width=1000, height=800, phone=True)
    try:
        grip = page.get_by_role("button", name="Move chat", exact=True).bounding_box()
        bottom = grip["y"] + grip["height"]
        target = _touch_target(page, _CHAT_BTN)
        x = (target[0] + target[2]) / 2
        page.evaluate(_PRESSES_JS)
        page.touchscreen.tap(x, bottom - 4)
        assert page.evaluate("window.pressed") == ["pane-grip"]
        _drag(
            _touch_session(page), (x, bottom - 6), (x - 50, bottom - 6),
            between=partial(page.wait_for_selector, ".pane-grip[data-pane=chat].dragging",
                            timeout=2000),
        )
        chat = page.evaluate(_CHAT_BUTTON_JS)
        assert target[1] >= bottom and target[3] <= chat["transcript"][1] + chat["room"], chat
    finally:
        context.close()


@pytest.mark.parametrize(
    ("width", "height"), [(1000, 800), (844, 390), (375, 553)],
    ids=["tablet", "phone-on-its-side", "small-phone"],
)
def test_apps_row_of_an_open_app_takes_a_finger(
    browser, harness, width, height  # noqa: F811
):
    """Under a finger the row of the Apps is a 44px bar while an app is
    open too: on a tablet, whose docked panel has the "_", and on a
    phone too short for the bars of the headers.  The back button
    takes a finger as high as the bar, and the "_" at the row's end
    in a 44px square: the two side by side, and neither inside the
    window of the app under the row."""
    context, page = _open(browser, harness, width=width, height=height, phone=True)
    try:
        docked = width >= 900
        _open_app(page, "explorer")
        buttons = ["#meta-app-back", *(["#meta-collapse-btn"] if docked else [])]
        squares = [_touch_target(page, button) for button in buttons]
        for square, following in zip(squares, squares[1:]):
            assert not _overlap(square, following), squares
        row = page.evaluate(_SECTION_HEADERS_JS)[0]
        _assert_search_row(row, finger=True, short=height < 600, docked=docked, app=True)
    finally:
        context.close()


# The first row of the Apps of the docked panel: the panel's box, the
# row's, the box of what begins the row (the search box, or the back
# button of an open app), and each button the row shows from its first
# to its last (that back button, the "_"): its selector, its box and
# whether a press in its middle is its own.
_APPS_ROW_JS = """() => {
  const box = el => {
    const r = el.getBoundingClientRect();
    return [r.left, r.top, r.right, r.bottom];
  };
  const row = document.querySelector('#meta-launcher-section > .meta-section-top');
  const shown = Array.from(row.children).filter(el => el.getClientRects().length);
  return {
    panel: box(document.getElementById('meta-panel')),
    row: box(row),
    first: box(shown[0]),
    buttons: shown.filter(el => el.tagName === 'BUTTON').map(el => {
      const [left, top, right, bottom] = box(el);
      const at = document.elementFromPoint((left + right) / 2, (top + bottom) / 2);
      return {selector: '#' + el.id, box: [left, top, right, bottom], onTop: el.contains(at)};
    }),
  };
}"""


@pytest.mark.parametrize(
    ("finger", "widths", "one_line_from"),
    [
        (False, (55, 56, 83, 84, 100, 220), {False: 56, True: 84}),
        (True, (56, 67, 68, 107, 111, 112, 220), {False: 68, True: 112}),
    ],
    ids=["mouse", "finger"],
)
def test_docked_panel_narrower_than_the_apps_row_keeps_its_buttons_whole(
    browser, harness, finger, widths, one_line_from  # noqa: F811
):
    """A docked panel narrower than the first row of its Apps (dragged
    so, or squeezed by a narrow window beside a wide file), with a
    mouse and under a *finger*, with the grid and with an app open:
    the row takes another line for what does not fit beside what is
    before it.  Each button is whole inside the row, which is inside
    the panel, and on top; the back button is 24px wide at least; the
    "_" ends the row, beside what begins it from the width that has
    the room for the two (*one_line_from*, with the grid and with an
    app: *widths* has that width and the pixel under it) and under it
    in a narrower panel; no two take a press in the same place, the
    44px squares of a finger neither; a press on the back button
    brings the grid back; and a search box that has the keyboard and
    a text, which the text autocomplete lays its button over, leaves
    the buttons on top and their squares for a finger whole (at
    100px, and at 107px under a finger, the box is a little narrower
    than its field, which the autocomplete still serves)."""
    for width in widths:
        storage = {"kiss-meta-w": str(width)}
        context, page = _open(
            browser, harness, width=1000, height=800, phone=finger, storage=storage,
        )
        try:
            for app in (False, True):
                if app:
                    _open_app(page, "explorer")
                    _settle(page)
                row = page.evaluate(_APPS_ROW_JS)
                seen = (width, app, row)
                left, top, right, bottom = row["row"]
                assert row["panel"][2] - row["panel"][0] == width, seen
                assert row["panel"][0] <= left and right <= row["panel"][2], seen
                selectors = [button["selector"] for button in row["buttons"]]
                assert selectors == [
                    *(["#meta-app-back"] if app else []), "#meta-collapse-btn",
                ], seen
                boxes = [button["box"] for button in row["buttons"]]
                for button, box in zip(row["buttons"], boxes):
                    assert left - _SAME <= box[0] and box[2] <= right + _SAME, seen
                    assert top - _SAME <= box[1] and box[3] <= bottom + _SAME, seen
                    assert button["onTop"], seen
                if app:
                    assert boxes[0][2] - boxes[0][0] >= 24, seen
                collapse = boxes[-1]
                assert collapse[2] == pytest.approx(right, abs=_SAME), seen
                beside = collapse[1] < row["first"][3]
                assert beside == (width >= one_line_from[app]), seen
                if beside:
                    assert row["first"][2] <= collapse[0], seen
                areas = [_touch_target(page, button) for button in selectors] if finger else boxes
                for area, following in itertools.combinations(areas, 2):
                    assert not _overlap(area, following), (seen, areas)
            (page.tap if finger else page.click)("#meta-app-back")
            page.wait_for_selector("#meta-launcher", state="visible")
            page.fill("#meta-launcher-query", "ex")
            _settle(page)
            row = page.evaluate(_APPS_ROW_JS)
            assert all(button["onTop"] for button in row["buttons"]), (width, row)
            if finger:
                for button in row["buttons"]:
                    _touch_target(page, button["selector"])
        finally:
            context.close()


def test_phone_buttons_are_finger_sized_and_a_drawer_panel_fills_the_window(
    browser, harness, chats  # noqa: F811
):
    """An iPhone: the composer's row on one line; no expand button on
    the screens that fill the window already (the chat and the Chats
    screen, which has no close button either) and no room kept for
    one; the chat view that fills the window from the device's wide
    side, where its button shows (28px) and the "_" ends the row of
    the Apps in a square of its own, under its close button, as
    large; in the side panel drawer a search box that ends the row of
    the Apps and a 28px button in a 44px square in the corner of the
    Recommendations' card, beside the square of the card's fold
    button; the Recommendations of that drawer over the whole window,
    an app that opens in the drawer, a finger's press on a
    separator's end that is the separator's, and the fold the phone
    makes while a task runs."""
    context, page = _open(browser, harness, width=390, height=844, phone=True)
    try:
        page.wait_for_selector("body.remote-mobile", state="attached")
        cdp = _touch_session(page)
        page.tap("#input-drawer-btn[aria-expanded=false]")
        page.wait_for_function(_COMPOSER_AT_REST_JS)
        # The open composer: the fold button is a handle above the
        # button row with a 40px target, and the row keeps one line.
        idle = page.evaluate(_COMPOSER_JS)
        assert min(page.evaluate(_TWINS_JS)["finger"]) >= 40
        # The target stays in the composer's area, clear of the
        # transcript above it and of the text below: the text box is
        # a row a finger presses, and begins above its first line.
        target, area_top, text_top = page.evaluate("""() => {
          const btn = document.getElementById('input-drawer-btn');
          const after = getComputedStyle(btn, '::after');
          const top = btn.getBoundingClientRect().top + 1 + parseFloat(after.top);
          const text = document.getElementById('task-input');
          return [[top, top + parseFloat(after.height)],
                  document.getElementById('input-area').getBoundingClientRect().top,
                  text.getBoundingClientRect().top + parseFloat(getComputedStyle(text).paddingTop)];
        }""")
        assert area_top - 0.5 <= target[0], (target, area_top)
        assert target[1] <= text_top + 0.5, (target, text_top)
        controls = idle["controls"]
        fold = controls["input-drawer-btn"]
        row = [box for name, box in controls.items()
               if name not in ("task-input", "input-drawer-btn")]
        assert len(row) >= 4, controls
        assert fold[1] >= 0 and fold[1] + fold[3] <= min(box[1] for box in row), controls
        for box in row:
            assert box[1] + box[3] / 2 == pytest.approx(row[0][1] + row[0][3] / 2, abs=1), controls
        assert idle["overflow"] <= 0, idle

        # The chat fills the phone already: it shows no button that
        # makes it do so, and its transcript keeps no room for one:
        # 12px of padding over what it holds, and none where a task
        # that scrolls to its top comes to rest.
        chat = _chat_button_at_rest(page)
        assert not chat["shown"], chat
        assert [chat["cornerRoom"], chat["padTop"], chat["room"]] == ["0px", "12px", 0], chat

        # A panel that fills the window keeps its button on a phone,
        # to close it: the chat view, made to fill the window on the
        # device's wide side.  There the chat's button shows, 28px
        # under a finger, in the transcript's top right corner, clear
        # of what the transcript holds, and the "_" ends the row of
        # the Apps.  The close button is as large; a tap on it gives
        # the window back to the phone's chat, with no button on show.
        before = _layout(page)
        wide = _expand_on_the_wide_side(page, "#app", _CHAT_BTN)
        _assert_search_row(wide["apps"], finger=True, docked=True)
        chat = wide["chat"]
        left, top, right, bottom = chat["button"]
        assert [right - left, bottom - top] == pytest.approx([28, 28], abs=0.5), chat
        assert chat["onTop"] and right <= 1000, chat
        assert chat["transcript"][1] <= top and right <= chat["transcript"][2], chat
        for other in chat["others"]:
            assert not _overlap(chat["button"], other), chat
        _assert_fills_window(_cover(page, "#app", _CHAT_BTN), size=28)
        page.tap(_CHAT_BTN)
        _wait_closed(page)
        _assert_same_layout(_layout(page), before)
        assert not page.locator(_CHAT_BTN).is_visible()

        # The side panel's drawer: the search row that heads the Apps
        # is a bar a finger takes (44px), each of the two buttons of
        # the Recommendations' card takes a press 8px past its box,
        # and the search box ends the first row: a phone's drawer
        # shows no close button to keep clear of, and its Apps no
        # button.  The first row lies 16px under the strip along the
        # window's top: the card's padding (the screen switcher is at
        # the bottom of the screen).
        _swipe_left(cdp, rest=True)
        _wait_screen(page, "info")
        _wait_for_sub_panels(page)
        page.wait_for_selector("#meta-recommendations", state="visible", timeout=30000)
        rows = page.evaluate(_SECTION_HEADERS_JS)
        assert [row["id"] for row in rows] == _SECTION_IDS, rows
        strip_end = page.locator("#top-strip").bounding_box()
        assert strip_end["y"] == 0 and strip_end["height"] > 40, strip_end
        assert rows[0]["header"][1] - strip_end["height"] == pytest.approx(16, abs=0.5), rows[0]
        for row in rows:
            _assert_section_row(row, finger=True)
        # A phone on its side and a small upright phone: the search
        # row is a finger's bar there too, and the card's buttons keep
        # their squares.
        # The full 44px width is still the button's, without taking
        # presses from the tabs and separators above or below the row.
        cards = _section_btn("meta-recommendations")
        for width, height in ((844, 390), (375, 553)):
            page.set_viewport_size({"width": width, "height": height})
            _settle(page)
            for index, end in enumerate(("#meta-launcher-search", cards)):
                page.locator(end).scroll_into_view_if_needed()
                short = page.evaluate(_SECTION_HEADERS_JS)[index]
                assert short["id"] == _SECTION_IDS[index], short
                _assert_section_row(short, finger=True, short=True)
        page.set_viewport_size({"width": 390, "height": 844})
        _settle(page)
        _touch_target(page, cards)
        assert page.get_by_role("button", name="Close side panel").count() == 0
        first = rows[0]
        assert first["others"][0][2] == pytest.approx(first["header"][2], abs=_SAME), first

        # The drawer is a card as wide as the window, slid in by a
        # transform; the panel in it fills the window all the same.
        before = _layout(page)
        assert before["boxes"]["#meta-panel"][2] == pytest.approx(390, abs=0.5), before["boxes"]
        _expand(page, "#meta-recommendations", cards, press=page.tap)
        seen = _cover(page, "#meta-recommendations", cards)
        _assert_fills_window(seen, size=28)
        _touch_target(page, cards)
        page.tap(cards)
        _wait_closed(page)
        _assert_same_layout(_layout(page), before)
        after = _cover(page, "#meta-recommendations", cards)
        assert after["button"][2:] == pytest.approx([28] * 2, abs=0.5), after
        assert page.evaluate(
            "() => document.getElementById('meta-panel').classList.contains('open')"
        )

        # An app opens in the drawer, which stays, in the place of the
        # grid: its back button begins the row, a bar a finger takes,
        # and brings the grid back, which leaves the drawer as it was.
        _open_app(page, "explorer")
        _assert_search_row(page.evaluate(_SECTION_HEADERS_JS)[0], finger=True, app=True)
        _touch_target(page, "#meta-app-back")
        assert page.locator("#meta-app-host #explorer-app").is_visible()
        page.tap("#meta-app-back")
        page.wait_for_selector("#meta-launcher", state="visible")
        _assert_same_layout(_layout(page), before)

        # A finger on the end of a separator, over the buttons of the
        # card under it, presses the separator: a fingertip on
        # its lower rows and a broad thumb on its line.  (Chromium gives
        # a finger's press to what holds most of the finger; the line's
        # box holds as much of one at the column's end as anywhere.
        # Last on this screen: the press of a drag pins the heights of
        # the sub panels above the separator.)
        band = page.locator("#meta-panel > .meta-section-resizer").first.bounding_box()
        end = band["x"] + band["width"] - 4
        page.evaluate(_PRESSES_JS)
        page.touchscreen.tap(end, band["y"] + band["height"] - 1.5)
        thumb = {"x": end, "y": band["y"] + 4.5, "radiusX": 20, "radiusY": 20, "force": 1}
        cdp.send("Input.dispatchTouchEvent", {"type": "touchStart", "touchPoints": [thumb]})
        cdp.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
        assert page.evaluate("() => window.pressed") == ["meta-section-resizer"] * 2
        assert page.locator(".kiss-expanded").count() == 0

        # The Chats screen: a phone swipes to it and away, so it has no
        # close button.
        _swipe_right(cdp, rest=True)
        _wait_screen(page, "chat")
        _swipe_right(cdp, rest=True)
        _wait_screen(page, "chats")
        assert not page.locator("#sidebar-close").is_visible()
        # The long chat, picked on that screen, which gives way to it:
        # what is held or landed at its top rests at the transcript's
        # top edge, where no button is.
        _open_long_chat(page)
        _wait_screen(page, "chat")
        _assert_chat_button_clear_of_the_task(page, button=False)
        # That chat, made to fill the window, has its button over the
        # transcript's corner: what scrolls there takes none of the
        # button's presses.
        _expand_on_the_wide_side(page, "#app", _CHAT_BTN)
        _assert_chat_button_over_what_scrolls(page)
        page.tap(_CHAT_BTN)
        _wait_closed(page)

        page.tap("#input-drawer-btn[aria-expanded=false]")
        # A task runs: the phone folds the composer by itself, down to
        # the fold button, and the composer takes no room: the
        # transcript reaches the top of the switcher.
        _dismiss_toasts(page)
        page.evaluate(_RUN_TASK_JS)
        page.wait_for_selector("#input-area.drawer-collapsed", state="attached")
        # The composer leaves in steps: it is read once it has gone.
        page.wait_for_function(_COMPOSER_AT_REST_JS)
        running = page.evaluate(_COMPOSER_JS)
        assert running["classes"] == ["drawer-collapsed"], running
        assert list(running["controls"]) == ["input-drawer-btn"], running
        assert running["pressed"] == "false", running
        assert running["area"][3] == 0, running
        nav_top = 844 - 44
        output = running["output"]
        assert output[1] + output[3] == pytest.approx(nav_top, abs=0.5), running
        # The button is Send's twin (36px under a finger), with a 40px
        # target, inside the display: it floats over the transcript's
        # lower right corner, 16px from the window's right edge and
        # 8px over the switcher. Its colour
        # is read once its fade into the folded look has ended: a loaded
        # machine reads it mid-transition otherwise.
        page.wait_for_function(
            "() => document.getElementById('input-drawer-btn').getAnimations().length === 0"
        )
        looks = page.evaluate(_TWINS_JS)
        assert looks["fold"] == looks["send"], looks
        assert min(looks["finger"]) >= 40, looks
        kept = running["controls"]["input-drawer-btn"]
        assert kept == pytest.approx([390 - 16 - 36, nav_top - 8 - 36, 36, 36], abs=0.5), running
        assert kept[0] >= 2 and kept[1] + kept[3] <= nav_top - 2, kept
        # The button says "show": the user's press brings the composer
        # back, and the next one, the user's own fold, leaves the
        # button alone where the phone's fold did.
        page.tap("#input-drawer-btn")
        page.wait_for_selector("#input-area:not(.drawer-collapsed)", state="attached")
        assert "task-input" in page.evaluate(_COMPOSER_JS)["controls"]
        page.tap("#input-drawer-btn")
        page.wait_for_selector("#input-area.drawer-folded", state="attached")
        page.wait_for_function(_COMPOSER_AT_REST_JS)
        folded = page.evaluate(_COMPOSER_JS)
        assert list(folded["controls"]) == ["input-drawer-btn"], folded
        stays = folded["controls"]["input-drawer-btn"]
        assert stays == pytest.approx(kept, abs=1), (stays, kept)
        assert stays[0] >= 2 and stays[1] + stays[3] <= nav_top - 2, stays
        assert folded["overflow"] <= 0, folded
    finally:
        context.close()


def test_narrow_window_expands_the_drawers_panels_and_the_chat_without_overflow(
    browser, harness, chats  # noqa: F811
):
    """A 700px mouse window: the side panels are drawers opened by the
    composer's buttons, the page never grows wider than the window."""
    context, page = _open(browser, harness, width=700, height=800)
    try:
        assert not page.evaluate("document.body.classList.contains('remote-desktop')")
        _open_long_chat_from_drawer(page)
        _assert_chat_button_clear_of_the_task(page)
        before = _layout(page)
        assert page.evaluate(_COMPOSER_JS)["overflow"] <= 0
        chat = _chat_button_at_rest(page)
        for other in chat["others"]:
            assert not _overlap(chat["button"], other), chat

        # A sub panel in the side panel's drawer: Escape is the panel's
        # before it is the drawer's, so either way of closing the panel
        # leaves the drawer open.
        page.click("#meta-drawer-btn")
        _wait_screen(page, "info")
        _wait_for_sub_panels(page)
        in_drawer = _layout(page)
        for row in page.evaluate(_SECTION_HEADERS_JS):
            _assert_section_row(row)
        panel, cards = "#meta-recommendations", _section_btn("meta-recommendations")
        for close in ("Escape", "button"):
            _expand(page, panel, cards)
            _assert_fills_window(_cover(page, panel, cards))
            _close(page, close, cards)
            _assert_same_layout(_layout(page), in_drawer)
            assert _cover(page, panel, cards)["focused"]

        # A short window (480px and less: a phone held sideways): the
        # search row is a bare row there, as tall as its search box,
        # and leaves the sub panels room; the card's buttons are what
        # they were.  The panel still fills the window, under its
        # close button.
        page.set_viewport_size({"width": 700, "height": 480})
        _layout(page)
        for row in page.evaluate(_SECTION_HEADERS_JS):
            _assert_section_row(row, short=True)
        _expand(page, panel, cards)
        _assert_fills_window(_cover(page, panel, cards))
        _close(page, "button", cards)
        page.set_viewport_size({"width": 700, "height": 800})
        _assert_same_layout(_layout(page), in_drawer)

        # An app opens in the drawer, which stays open, in the place of
        # the grid: its back button begins the row of the Apps, a bar
        # in the tall window and as high as the button in the short one.
        _open_app(page, "explorer")
        for height in (800, 480):
            page.set_viewport_size({"width": 700, "height": height})
            _layout(page)
            row = page.evaluate(_SECTION_HEADERS_JS)[0]
            _assert_search_row(row, short=height < 600, app=True)
        page.click("#meta-app-back")
        page.set_viewport_size({"width": 700, "height": 800})
        _assert_same_layout(_layout(page), in_drawer)
        page.click("#meta-close")
        _wait_screen(page, "chat")

        # The API takes a sub panel out of the closed drawer, which is
        # slid away and inert: the panel covers the window and takes
        # presses there (a hit test finds nothing that is inert, and the
        # real click on its close button closes it), and the drawer is
        # closed and inert afterwards as it was.
        closed = _layout(page)
        assert page.evaluate(_DRAWER_JS) == {"inert": True, "open": False, "filling": None}
        page.evaluate("() => PanelExpand.expand(document.querySelector('#meta-recommendations'))")
        page.wait_for_selector("#meta-recommendations.kiss-expanded", state="attached")
        _assert_fills_window(_cover(page, panel, cards))
        assert page.evaluate(_DRAWER_JS) == {
            "inert": False, "open": False, "filling": "meta-recommendations",
        }
        _close(page, "button", cards)
        assert page.evaluate(_DRAWER_JS) == {"inert": True, "open": False, "filling": None}
        _assert_same_layout(_layout(page), closed)
        # The drawer was never open: it is slid away again at once, not
        # seen sliding out of the window.
        page.evaluate("() => PanelExpand.expand(document.querySelector('#meta-recommendations'))")
        page.wait_for_selector("#meta-recommendations.kiss-expanded", state="attached")
        after = page.evaluate(_DRAWER_AFTER_CLOSE_JS)
        assert min(after["lefts"]) >= after["width"] - 0.5, after
        _assert_same_layout(_layout(page), closed)

        # The chat view: already as wide as the window, it takes the
        # whole of it; the strip begins the window, the transcript
        # starts the page's distance (12px) under it and the composer
        # ends the window.
        for close in ("button", "Escape"):
            _expand(page, "#app", _CHAT_BTN)
            _assert_fills_window(_cover(page, "#app", _CHAT_BTN))
            view = page.evaluate(_CHAT_VIEW_JS)
            width, height = view["window"]
            assert view["strip"][3] > 20 and view["gap"] == 12, view
            assert view["strip"][:3] == pytest.approx([0, 0, width], abs=1), view
            assert view["output"] == pytest.approx(
                [0, view["strip"][3] + view["gap"], width, view["composer"][1]], abs=1), view
            assert view["composer"] == pytest.approx(
                [0, view["output"][3], width, height], abs=1), view
            assert view["margins"] == ["0px"] * 4, view
            _close(page, close, _CHAT_BTN)
            _assert_same_layout(_layout(page), before)
            assert _cover(page, "#app", _CHAT_BTN)["focused"]
            assert page.evaluate(_CHAT_VIEW_JS)["fromEnd"] <= 1
    finally:
        context.close()


def _open_long_chat_from_drawer(page) -> None:
    """In the drawer layout: pick the long chat in the Chats drawer, which
    closes over the chat, and scroll the transcript to its end."""
    page.click("#menu-btn")
    _wait_screen(page, "chats")
    _open_long_chat(page)
    _wait_screen(page, "chat")


_PANE_BTN = "#content-tab-bar > .kiss-expand-btn"

# The content pane: its own row of tabs with the pane's button in it
# (whether that is on show) after the pane's close button,
# the strip a stacked surface lists the tabs in, the area under them
# and the view on show in it, as [left, top, right, bottom] boxes; the
# names on the tabs of either row and the tabs' boxes; the tab the
# pane's own row has picked.  `rowFrame` and `stripFrame` are what
# either row adds to the height of its tabs (its paddings, its
# hairline and what its list, the box a finger scrolls, keeps around
# the tabs).
_CONTENT_PANE_JS = (
    """() => {
  const box = el => {
    const r = el.getBoundingClientRect();
    return [r.left, r.top, r.right, r.bottom];
  };
  const q = sel => document.querySelector(sel);
  const all = sel => Array.from(document.querySelectorAll(sel));
  const names = sel => all(sel + ' .chat-tab-label').map(label => label.textContent);
  const px = (el, ...lengths) =>
    lengths.reduce((sum, length) => sum + parseFloat(getComputedStyle(el)[length]), 0);
  const frame = el => px(el, 'paddingTop', 'paddingBottom', 'borderBottomWidth')
    + px(el.firstElementChild, 'paddingTop', 'paddingBottom', 'marginTop', 'marginBottom');
  const row = q('#content-tab-bar');
  const button = row.querySelector(':scope > .kiss-expand-btn');
  const r = button.getBoundingClientRect();
  const filling = window.PanelExpand.expanded();
  return {
    window: [innerWidth, innerHeight],
    row: box(row), strip: box(q('#tab-bar')), area: box(q('#content-tab-area')),
    view: box(q("%s")),
    rowFrame: frame(row), stripFrame: frame(q('#tab-bar')),
    button: box(button), isLast: row.lastElementChild === button,
    shown: button.getClientRects().length > 0,
    close: box(row.querySelector(':scope > .content-pane-close')),
    onTop: button.contains(
      document.elementFromPoint((r.left + r.right) / 2, (r.top + r.bottom) / 2)),
    label: button.getAttribute('aria-label'),
    own: names('#content-tab-list'), ownTabs: all('#content-tab-list .chat-tab').map(box),
    picked: names('#content-tab-list .chat-tab.active')[0] ?? null,
    listed: names('#tab-list'), listedTabs: all('#tab-list .chat-tab').map(box),
    filling: filling && filling.id,
    overflow: document.documentElement.scrollWidth - innerWidth,
  };
}"""
    .replace("%s", _VIEW.strip())
)

# The card of the phone layout that a finger in the middle of the
# window is on.
_CARD_AT_MIDDLE_JS = """() => document
  .elementFromPoint(innerWidth / 2, innerHeight / 2)
  .closest('#sidebar, #meta-panel, #content-pane, #output').id"""


@pytest.mark.parametrize(
    ("width", "phone"), [(1400, False), (700, False), (390, True)],
    ids=["beside-the-chat", "narrow-window", "phone"],
)
def test_content_pane_fills_the_window_with_its_tabs_and_goes_back(
    browser, harness, width, phone  # noqa: F811
):
    """The content pane, with two files open.  Beside the chat of the
    docked layout its button ends the pane's own row of tabs; where a
    file stands in the chat's place (a narrow window, a phone) the strip
    lists the tabs and the button lies over the strip's end.  A phone,
    whose file screen fills the window already, does not show the
    button: the pane's close button ends the strip there, and the
    page's API fills the window with the pane.  Filling
    the window, the pane is its row with every tab over the view on
    show; the tabs switch and close there, and the last one that closes
    gives the window back.  So does a phone's swipe, to the card it
    turns to.  The docked side panel stays beside the pane that fills
    the window, which has the rest of it."""
    context, page = _open(browser, harness, width=width, height=844 if phone else 900, phone=phone)
    press = page.tap if phone else page.click
    expand = _expand_by_api if phone else _expand
    # On a phone the tab row ends in Close alone, a full touch target;
    # the button that gives the window back is an expand button's size.
    size, close_size = (44, 28) if phone else (24, 24)
    names = ["feature.txt", "main-only.txt"]
    try:
        split = page.evaluate("document.body.classList.contains('remote-desktop')")
        assert split == (width >= 900)
        # No pane, and no button of one, before a tab is open.
        assert not page.locator(_PANE_BTN).is_visible()
        cdp = _touch_session(page) if phone else None
        for name in names:
            if split:
                _show_explorer(page)
                _explorer_row(page, name).click()
            else:
                if phone:
                    _swipe_left(cdp, rest=True)
                    _wait_screen(page, "info")
                _open_file_from_drawer(page, name)
            row = "#content-tab-list" if split else "#tab-list"
            page.wait_for_selector(f"{row} .chat-tab.active:has-text('{name}')")
        page.wait_for_selector(
            _VIEW + ".monaco-editor, " + _VIEW + ".content-code-fallback", timeout=30000,
        )
        if split:
            # After a real key press every button focused shows its
            # ring, and the pane's row, which cuts what leaves it, cuts
            # none of this one's.
            page.keyboard.press("Tab")
            assert page.evaluate(_BAD_RINGS_JS) == []

        if phone:
            # In the docked layout both buttons end the clipped tab
            # row. Their full hit boxes fit there, side by side.
            page.set_viewport_size({"width": 1000, "height": 800})
            page.wait_for_selector(_PANE_BTN, state="visible")
            _settle(page)
            target = _touch_target(page, _PANE_BTN)
            assert not _overlap(target, _touch_target(page, ".content-pane-close"))
            page.set_viewport_size({"width": width, "height": 844})
            page.tap("#phone-nav [data-screen=file]")
            _wait_screen(page, "file")

        before = _layout(page)
        rest = page.evaluate(_CONTENT_PANE_JS)
        # What ends the row of the tabs: the pane's button or, on a
        # phone, which does not show it, the pane's close button.
        left, top, right, bottom = rest["close"] if phone else rest["button"]
        assert rest["isLast"] and rest["label"] == "Expand contents", rest
        assert rest["shown"] == rest["onTop"] == (not phone), rest
        assert [right - left, bottom - top] == pytest.approx([size, size], abs=0.5), rest
        assert rest["filling"] is None and rest["overflow"] <= 0, rest
        if split:
            # The pane's own row lists the tabs.
            bar, tabs, frame = rest["row"], rest["ownTabs"], rest["rowFrame"]
            assert rest["own"] == names, rest
        else:
            # The strip lists the tabs; the pane's own row lists none
            # and has no height: what ends it hangs over the strip.
            bar, tabs, frame = rest["strip"], rest["listedTabs"], rest["stripFrame"]
            assert rest["own"] == [] and rest["listed"] == names, rest
            assert rest["row"][3] == rest["row"][1], rest
        # The row of the tabs is as tall as they make it: none of its
        # height is the button's.
        height = bar[3] - bar[1]
        assert height == pytest.approx(frame + tabs[0][3] - tabs[0][1], abs=0.5), rest
        # It ends that row, level with the tabs and clear of them,
        # inside the row: a button taller than its row would reach as
        # far over the row as under it.
        assert 0 <= bar[2] - right <= _CORNER, rest
        assert max(bar[1] - top, bottom - bar[3]) <= max(0, (size - height) / 2 + 1), rest
        for tab in tabs:
            assert tab[2] <= left + 0.5, rest
            assert (tab[1] + tab[3]) / 2 == pytest.approx((top + bottom) / 2, abs=0.5), rest

        # The docked side panel keeps its column beside the pane.
        span = _span_beside_side_panel(page, before) if split else None
        for close in ("Escape", "button"):
            expand(page, "#content-pane", _PANE_BTN)
            cover = _cover(page, "#content-pane", _PANE_BTN)
            _assert_fills_window(cover, size=close_size, span=span)
            assert cover["label"] == "Close expanded contents", cover
            # The row under the strip along the window's top, with
            # every tab on every layout; the view on show has the rest
            # of the window.
            seen = page.evaluate(_CONTENT_PANE_JS)
            wide, high = seen["window"]
            start, end = span or (0, wide)
            assert seen["own"] == names and seen["picked"] == names[-1], seen
            assert seen["row"] == pytest.approx(
                [start, cover["top"], end, seen["area"][1]], abs=1), seen
            assert seen["area"] == pytest.approx([start, seen["row"][3], end, high], abs=1), seen
            assert seen["view"] == pytest.approx(seen["area"], abs=1), seen
            if close == "button":
                press(_PANE_BTN)
            else:
                page.keyboard.press("Escape")
            _wait_closed(page)
            _assert_same_layout(_layout(page), before)
            after = page.evaluate(_CONTENT_PANE_JS)
            for part in ("row", "strip", "area", "view", "button"):
                assert after[part] == pytest.approx(rest[part], abs=_SAME), part
            assert [after["own"], after["listed"]] == [rest["own"], rest["listed"]], after
            # The keyboard is on the button again, where it is on show.
            assert _cover(page, "#content-pane", _PANE_BTN)["focused"] == (not phone)

        if phone:
            # A swipe turns the card as ever: the pane gives the window
            # back to the card that comes, the task info on its right
            # and the chat on its left, and is as it was when a swipe
            # brings the file back.
            turns = (
                (_swipe_left, "info", "meta-panel", _swipe_right),
                (_swipe_right, "chat", "output", _swipe_left),
            )
            for swipe, screen, card, swipe_back in turns:
                expand(page, "#content-pane", _PANE_BTN)
                swipe(cdp, rest=True)
                _wait_screen(page, screen)
                assert page.evaluate(_CONTENT_PANE_JS)["filling"] is None
                assert page.evaluate(_CARD_AT_MIDDLE_JS) == card
                swipe_back(cdp, rest=True)
                _wait_screen(page, "file")
                after = page.evaluate(_CONTENT_PANE_JS)
                for part in ("row", "strip", "area", "view", "button"):
                    assert after[part] == pytest.approx(rest[part], abs=_SAME), part

        # The tabs switch in the window the pane fills, and close
        # there: the pane goes with the last of them.
        expand(page, "#content-pane", _PANE_BTN)
        press(f"#content-tab-list .chat-tab:has-text('{names[0]}')")
        page.wait_for_selector(f"#content-tab-list .chat-tab.active:has-text('{names[0]}')")
        assert page.evaluate(_CONTENT_PANE_JS)["filling"] == "content-pane"
        for _ in range(page.locator("#content-tab-list .chat-tab").count()):
            press("#content-tab-list .chat-tab.active .chat-tab-close")
            _settle(page)
        _wait_closed(page)
        if not split:
            _wait_screen(page, "chat")
        assert not page.locator(_PANE_BTN).is_visible()
    finally:
        context.close()


def test_escape_typed_into_the_terminal_leaves_the_window_to_the_content_pane(
    browser, harness  # noqa: F811
):
    """Escape is a key of the shell (it leaves vi's insert mode): typed
    into the terminal of the content pane that fills the window it goes
    to the shell, and the pane keeps the window.  On the pane's button
    the key is the pane's again."""
    context, page = _open(browser, harness)
    try:
        _show_view(page, "launcher")
        page.click("#terminal-btn")
        # The first terminal of a page downloads xterm.js from a CDN.
        keys = _VIEW + ".terminal-view .xterm-helper-textarea"
        page.wait_for_selector(
            keys + ", .terminal-load-error", state="attached", timeout=60000,
        )
        if page.locator(".terminal-load-error").count():
            pytest.skip("xterm.js CDN unreachable: no terminal to type into")
        _expand(page, "#content-pane", _PANE_BTN)
        page.click(_VIEW + ".terminal-view")
        page.wait_for_function("sel => document.activeElement.matches(sel)", arg=keys)
        page.keyboard.press("Escape")
        _settle(page)
        assert page.evaluate(_CONTENT_PANE_JS)["filling"] == "content-pane"
        page.focus(_PANE_BTN)
        page.keyboard.press("Escape")
        _wait_closed(page)
    finally:
        context.close()


# The strip of the chat's tabs (the chat and its sub-agents), the
# transcript under it and the chat view's button, as [left, top, right,
# bottom] boxes; the names on the tabs, which one is picked, and
# whether a press on the middle of each tab is that tab's.
_CHAT_TABS_JS = """() => {
  const box = el => {
    const r = el.getBoundingClientRect();
    return [r.left, r.top, r.right, r.bottom];
  };
  const onTop = el => {
    const r = el.getBoundingClientRect();
    return el.contains(document.elementFromPoint((r.left + r.right) / 2, (r.top + r.bottom) / 2));
  };
  const tabs = Array.from(document.querySelectorAll('#tab-list .chat-tab'));
  const filling = window.PanelExpand.expanded();
  return {
    window: [innerWidth, innerHeight],
    strip: box(document.getElementById('tab-bar')),
    output: box(document.getElementById('output')),
    button: box(document.querySelector('#app > .kiss-expand-btn')),
    top: document.getElementById('top-strip').getBoundingClientRect().bottom,
    gap: parseFloat(getComputedStyle(document.getElementById('top-strip')).marginBottom),
    names: tabs.map(tab => tab.querySelector('.chat-tab-label').textContent),
    picked: tabs.findIndex(tab => tab.getAttribute('aria-selected') === 'true'),
    onTop: tabs.every(onTop),
    filling: filling && filling.id,
  };
}"""


@pytest.mark.parametrize(("width", "phone"), [(1400, False), (390, True)], ids=["desktop", "phone"])
def test_chat_that_fills_the_window_keeps_the_tabs_of_its_sub_agents(
    browser, harness, width, phone  # noqa: F811
):
    """A chat that runs sub-agents has a strip of tabs over its
    transcript: the chat and each sub-agent.  The strip is part of the
    chat view that fills the window, under the strip along the
    window's top (machine, working directory, project), and its
    tabs switch there.  A phone's chat fills the window on the device's
    wide side, where its button shows, and keeps the window and the
    button, which closes it, when the device is a phone's width again;
    the chat that gave the window back shows no button."""
    context, page = _open(browser, harness, width=width, height=844 if phone else 900, phone=phone)
    press = page.tap if phone else page.click
    expand = _expand_on_the_wide_side if phone else _expand
    try:
        chat = page.evaluate("() => window._testApi.getActiveTabId()")
        page.evaluate(_DELIVER_JS, {
            "type": "status", "running": True, "tabId": chat, "startTs": 1700000000000,
            "taskId": "parent-task",
        })
        for n in (1, 2):
            page.evaluate(_DELIVER_JS, {
                "type": "openSubagentTab", "tab_id": f"{chat}__sub{n}", "parent_tab_id": chat,
                "description": f"child {n}", "task_id": f"task-sub{n}", "isSubagentTab": True,
            })
        page.wait_for_selector("#tab-bar", state="visible")
        before = _layout(page)

        expand(page, "#app", _CHAT_BTN)
        # The strip of tabs comes first under the window's strip: the
        # close button keeps the transcript's corner, under the tabs (a
        # phone's strip of tabs is a finger tall: the page's 12px, 44px
        # and its hairline, 57px, and the button's 44px square for a
        # finger begins under it, 8px over the button).
        size, drop = (28, 9) if phone else (24, 0)
        _assert_fills_window(_cover(page, "#app", _CHAT_BTN), size=size, corner=56, drop=drop)
        seen = page.evaluate(_CHAT_TABS_JS)
        wide = seen["window"][0]
        assert seen["names"][1:] == ["child 1", "child 2"] and seen["picked"] == 0, seen
        assert seen["onTop"], seen
        # A phone's strip of tabs begins at the lower edge of the
        # window's strip: the page's distance under that one is the
        # tabs' there, for a finger to scroll them.
        assert seen["top"] > 20, seen
        top = seen["top"] + (0 if phone else seen["gap"])
        assert seen["strip"] == pytest.approx([0, top, wide, seen["output"][1]], abs=1), seen
        assert seen["button"][1] >= seen["strip"][3] - 0.5, seen
        if phone:
            square = _touch_target(page, _CHAT_BTN)
            assert square[1] == pytest.approx(seen["strip"][3], abs=0.5), (square, seen)
        press(_CHAT_BTN)
        _wait_closed(page)
        _assert_same_layout(_layout(page), before)
        assert page.locator(_CHAT_BTN).is_visible() == (not phone)

        # A tab of the strip switches to its sub-agent in the window
        # the chat fills.
        expand(page, "#app", _CHAT_BTN)
        press("#tab-list .chat-tab:nth-child(2)")
        page.wait_for_function(
            "id => window._testApi.getActiveTabId() === id", arg=f"{chat}__sub1",
        )
        seen = page.evaluate(_CHAT_TABS_JS)
        assert seen["filling"] == "app" and seen["picked"] == 1 and seen["onTop"], seen
    finally:
        context.close()
