# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E tests: a panel that fills the whole window, and the composer's fold button.

``media/panelExpand.js`` puts an expand button into the header of every
sub panel of the right sidebar (one of the row's small icon buttons there,
which leaves the header as short as it was without it), and a big one into
the head row of the left sidebar and over the right end of the chat view's
header.  A press fixes the panel over the whole window (a class on the
element; nothing moves in the document), the button is the close button
then, and it or Escape puts the panel back.  The composer's fold button
(``#input-drawer-btn``) is the twin of Send at the left end of the button
row: a press folds the whole composer away and leaves the button alone to
bring it back.

The tests measure the real page in headless Chromium with element boxes
(``getBoundingClientRect``), computed styles and
``document.elementFromPoint``; nothing is judged from a picture:

* the buttons' size and place in their headers, in the docked desktop
  layout, on a phone and in a narrow mouse window (32px, 40px under a
  finger; 14px in a sub panel's header, which stays 12px or 14px high,
  with a press area of 24px, 32px across under a finger), and the close
  button a panel has while it fills the window: bigger (40px, 44px under
  a finger), with a frame and an opaque ground;
* an expanded panel covers the window with an opaque ground and its
  content fills it; a close leaves every box, scroll position and fold
  state where it was (a list that was at its top is at its top again)
  and the focus on the expand button;
* Escape belongs to a popover that is open inside the panel first, and
  to the panel before the drawer the panel lies in;
* ``PanelExpand.expand`` takes a panel out of a closed drawer, takes
  the window over from the panel that fills it, and chooses the tab of
  a pane that is not on show;
* the fold button has Send's size, shape and colours in both themes,
  folds the composer down to itself without moving, gives the room to the
  transcript, and the fold survives a reload;
* the fold a phone makes by itself while a task runs keeps the button row.

Real ``RemoteAccessServer`` (the ``harness`` fixture), real clicks and
keys, and real fingers for the phone's swipes (CDP touch events).
"""

from __future__ import annotations

import json

import pytest
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from kiss.agents.seas.recommendations.recommendations_sea import recommendations_file
from kiss.agents.sorcar import persistence
from kiss.tests.conftest import (
    goto_retrying_network_change,
    mark_version_seen,
    reload_retrying_network_change,
)
from kiss.tests.server.test_explorer_scm_commands import (
    harness,  # noqa: F401  (module fixture used by param name)
)
from kiss.tests.webapp.test_content_tab_editing import _dismiss_toasts
from kiss.tests.webapp.test_mobile_swipe_screens import (
    _swipe_left,
    _swipe_right,
    _touch_session,
    _wait_screen,
)
from kiss.tests.webapp.test_phone_machine_dropdown import _IPHONE_UA
from kiss.tests.webapp.test_workspace_sections import (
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
_SIDEBAR_BTN = "#sidebar .sidebar-refresh-row > .kiss-expand-btn"
_CHAT_BTN = "#app > .kiss-expand-btn"

# What "exactly where it was" allows: the noise of float arithmetic.
_SAME = 0.01
# How far from the window's top right corner the close button may be.
_CORNER = 24
# The header of a sub panel of the right sidebar: its icon buttons, the
# expand button among them (--meta-hdr-row), and its title's one line,
# which is the whole row while it holds no other button (Task Info
# without a running task, Recommendations; Machines, #meta-users, where
# its header shows none).  The heights the rows had before they held an
# expand button.
_HEADER_ICON = 14
_TITLE_ROW = 12
_TITLE_ONLY = ("meta-section-info", "meta-recommendations")
_TITLE_ONLY_OR_NOT = ("meta-users",)

# Every box a close must put back, as [left, top, width, height], the
# scroll position of everything that scrolls, and the folded sub panels.
_LAYOUT_JS = (
    """() => {
  const box = el => {
    const r = el.getBoundingClientRect();
    return [r.left, r.top, r.width, r.height];
  };
  const boxes = {};
  const scroll = {};
  for (const sel of ['#app', '#sidebar', '#meta-panel', '#chat-header', '#output',
                     '#input-area', '.sidebar-refresh-row', '#history-list',
                     '#sidebar-footer', '#meta-footer']) {
    boxes[sel] = box(document.querySelector(sel));
  }
  for (const sel of ['#output', '#history-list']) {
    scroll[sel] = document.querySelector(sel).scrollTop;
  }
  const folded = [];
  for (const section of document.querySelectorAll('%s')) {
    boxes[section.id + ' header'] = box(section.querySelector(':scope > .meta-section-hdr'));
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
# meanwhile).
_COVER_JS = """async ([panelSel, buttonSel]) => {
  const panel = document.querySelector(panelSel);
  const button = document.querySelector(buttonSel);
  for (let frame = 0; frame < 120 && button.getAnimations().length; frame++) {
    await new Promise(requestAnimationFrame);
  }
  const sides = ['Top', 'Right', 'Bottom', 'Left'];
  const r = panel.getBoundingClientRect();
  const b = button.getBoundingClientRect();
  const style = getComputedStyle(panel);
  const look = getComputedStyle(button);
  const w = innerWidth, h = innerHeight;
  const hit = (x, y) => panel.contains(document.elementFromPoint(x, y));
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
  return {
    window: [w, h],
    expanded: panel.classList.contains('kiss-expanded'),
    box: [r.left, r.top, r.width, r.height],
    hits: [hit(w / 2, h / 2), hit(2, 2), hit(w - 3, 2), hit(2, h - 3), hit(w - 3, h - 3)],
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
    label: button.getAttribute('aria-label'),
    pressed: button.getAttribute('aria-expanded'),
    focused: document.activeElement === button,
    overflow: document.documentElement.scrollWidth - w,
  };
}"""

# The header row of every shown sub panel of the right sidebar: what
# it lays out in a row and shows (its children, and theirs where a
# child has no box of its own: the tools of a tab's pane are `display:
# contents`), the expand button among them, and its title.  `press` is
# the box of the area the button takes a press in (its ::after),
# `pressIsButtons` whether a press just inside each corner of that area
# is the button's, and `takes` what else of the sidebar takes a press
# (the separator over the header, a drag handle; the header's other
# buttons; the tabs, rows and buttons under it) and loses one to the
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
  const header = section.querySelector(':scope > .meta-section-hdr');
  const button = header.querySelector(':scope > .kiss-expand-btn');
  const toggle = header.querySelector(':scope > .meta-section-toggle');
  const items = el => Array.from(el.children).flatMap(
    child => getComputedStyle(child).display === 'contents' ? items(child) : [child]);
  const shown = items(header).filter(el => el.getClientRects().length);
  const style = getComputedStyle(header);
  const b = button.getBoundingClientRect();
  const after = getComputedStyle(button, '::after');
  const area = {
    left: b.left + parseFloat(after.left), right: b.right - parseFloat(after.right),
    top: b.top + parseFloat(after.top), bottom: b.bottom - parseFloat(after.bottom),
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
  const lineHeights = [toggle, ...toggle.querySelectorAll('span')]
    .filter(el => el.textContent.trim())
    .map(el => parseFloat(getComputedStyle(el).lineHeight));
  return {
    id: section.id,
    header: box(header),
    innerRight: header.getBoundingClientRect().right - parseFloat(style.paddingRight),
    button: box(button),
    isLast: shown[shown.length - 1] === button,
    others: shown.filter(el => el !== button).map(box),
    titleOnly: !shown.some(el => el !== button && el !== toggle && el.matches('button')),
    onTop: button.contains(
      document.elementFromPoint((b.left + b.right) / 2, (b.top + b.bottom) / 2)),
    press: [area.left, area.top, area.right, area.bottom],
    pressIsButtons: corners.every(([x, y]) => button.contains(document.elementFromPoint(x, y))),
    takes: Array.from(document.querySelectorAll(
      '#meta-panel :is(button, [role="tab"], [role="separator"], [tabindex])'))
      .filter(el => !el.contains(button) && loses(el)).map(el => el.id || el.className),
    label: button.getAttribute('aria-label'),
    title: box(toggle),
    titleIsCut: [toggle, ...toggle.querySelectorAll('span')]
      .some(el => el.scrollWidth > el.clientWidth + 1),
    titleLines: toggle.getBoundingClientRect().height / Math.max(...lineHeights),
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

# The button of the left sidebar in its head row, and the chat view's
# over the chat's header: [left, top, right, bottom] boxes.
_OTHER_BUTTONS_JS = """() => {
  const box = el => {
    const r = el.getBoundingClientRect();
    return [r.left, r.top, r.right, r.bottom];
  };
  const onTop = el => {
    const r = el.getBoundingClientRect();
    return el.contains(document.elementFromPoint((r.left + r.right) / 2, (r.top + r.bottom) / 2));
  };
  const shownChildren = el => Array.from(el.children).filter(c => c.getClientRects().length);
  const row = document.querySelector('.sidebar-refresh-row');
  const side = row.querySelector(':scope > .kiss-expand-btn');
  const chat = document.querySelector('#app > .kiss-expand-btn');
  const header = document.getElementById('chat-header');
  return {
    side: {
      button: box(side), onTop: onTop(side), label: side.getAttribute('aria-label'),
      isLast: shownChildren(row).pop() === side,
      innerRight:
        row.getBoundingClientRect().right - parseFloat(getComputedStyle(row).paddingRight),
      others: shownChildren(row).filter(el => el !== side).map(box),
    },
    chat: {
      button: box(chat), onTop: onTop(chat), label: chat.getAttribute('aria-label'),
      header: box(header),
      others: shownChildren(header).map(box),
    },
  };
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
    header: box('#chat-header'), output: box('#output'), composer: box('#input-area'),
    shown: {tabBar: shown('#tab-bar'), sidebar: shown('#sidebar'), meta: shown('#meta-panel')},
    margins: [app.marginTop, app.marginRight, app.marginBottom, app.marginLeft],
    padTop: parseFloat(app.paddingTop),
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

# What the fold button and Send look like once their colour transitions
# have run out, and the fold button's box for a finger.
_TWINS_JS = """async () => {
  const look = async id => {
    const el = document.getElementById(id);
    await Promise.all(el.getAnimations().map(a => a.finished));
    const s = getComputedStyle(el);
    return {
      width: s.width, height: s.height,
      radius: [s.borderTopLeftRadius, s.borderTopRightRadius,
               s.borderBottomRightRadius, s.borderBottomLeftRadius],
      backgroundColor: s.backgroundColor, color: s.color,
    };
  };
  const finger = getComputedStyle(document.getElementById('input-drawer-btn'), '::after');
  return {
    light: document.body.classList.contains('light-theme'),
    sendDisabled: document.getElementById('send-btn').disabled,
    fold: await look('input-drawer-btn'),
    send: await look('send-btn'),
    finger: [parseFloat(finger.width), parseFloat(finger.height)],
  };
}"""

# Whether a sub panel on show still waits for what the daemon sends
# after the page loaded ("Loading…", "Checking…").
_PANELS_WAIT_JS = """() => Array.from(document.querySelectorAll('#meta-panel *')).some(
  el => !el.childElementCount && el.getClientRects().length
    && /^(Loading|Checking)\\u2026$/.test(el.textContent.trim()))"""

# Whether the pane of a tab is on show.  A pane has no box of its own
# (`display: contents`), and an empty list in it has no height.
_PANE_SHOWS_JS = "id => getComputedStyle(document.getElementById(id)).display !== 'none'"

# The task-info drawer of a narrow window: whether it takes no press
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

# The closed task-info drawer while the panel the API took out of it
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

# The Chats list made to hold one pixel more than it shows, and put at
# its top: how much more it holds than it shows, and where it stands.
_ONE_PIXEL_MORE_JS = """() => {
  const list = document.getElementById('history-list');
  const held = list.scrollHeight;
  list.style.flex = 'none';
  list.style.height = held + 'px';
  list.style.height = held - (list.clientHeight - held) - 1 + 'px';
  list.scrollTop = 0;
  return [list.scrollHeight - list.clientHeight, list.scrollTop];
}"""
# The same two numbers of that list, after it is made to show `less`
# pixels less (as in a lower window) and put at `top`, where given.
_LIST_STANDS_JS = """change => {
  const list = document.getElementById('history-list');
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


@pytest.fixture(scope="module")
def chats(harness):  # noqa: F811
    """Content that scrolls: finished chats in the server's history
    (enough rows for the Chats list, and one whose transcript is longer
    than any window) and files in the workspace for the Explorer's tree.
    The session's tests share the history, so the chats go with the
    module."""
    files = [harness.work_dir / f"expand-{n:02d}.txt" for n in range(_FILES)]
    for file in files:
        file.write_text("x\n")
    task_ids = []
    for n in range(_CHAT_ROWS):
        task_id, _ = persistence._add_task(
            f"Seeded task {n}", f"expand-chat-{n}", {"work_dir": str(harness.work_dir)},
        )
        persistence._save_task_result("done", task_id=task_id)
        task_ids.append(task_id)
    task_id, _ = persistence._add_task(
        "Long task", _LONG_CHAT, {"work_dir": str(harness.work_dir)},
    )
    summary = "".join(f"<p>line {i} of the result</p>" for i in range(200))
    persistence._queue_chat_event(
        {"type": "result", "text": "success: true", "summary": summary, "success": True},
        task_id=task_id,
    )
    persistence._flush_chat_events()
    persistence._save_task_result("long result", task_id=task_id)
    task_ids.append(task_id)
    yield
    for task_id in task_ids:
        persistence._delete_task(task_id)
    for file in files:
        file.unlink()


@pytest.fixture
def recommendations(harness):  # noqa: F811
    """Suggested tasks in the daemon's store: the Recommendations sub
    panel, hidden while there are none, is on show.  Its header is a
    title alone, under a separator."""
    file = recommendations_file()
    was = file.read_bytes() if file.exists() else None
    file.write_text(json.dumps({"generatedAt": 1.0, "tasks": ["Fix the parser", "Run the tests"]}))
    yield
    if was is None:
        file.unlink()
    else:
        file.write_bytes(was)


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
    mark_version_seen(context)
    for key, value in (storage or {}).items():
        context.add_init_script(f"localStorage.setItem({json.dumps(key)}, {json.dumps(value)})")
    page = context.new_page()
    for attempt in range(3):
        goto_retrying_network_change(page, harness.base_url + "/")
        try:
            page.wait_for_selector("#task-input", state="visible", timeout=30000)
            break
        except PlaywrightTimeoutError:
            # Under load the page's first WebSocket round trip can stall
            # past the wait; a fresh navigation opens a new socket.
            if attempt == 2:
                raise
    page.wait_for_function(
        "document.getElementById('meta-workdir').textContent.length > 1", timeout=30000,
    )
    page.wait_for_selector(_section_btn("meta-users"), state="attached")
    if page.evaluate("document.body.classList.contains('remote-desktop')"):
        _wait_for_sub_panels(page)
    # A notification over the top of the page would take the presses
    # meant for the buttons under it.
    _dismiss_toasts(page)
    _settle(page)
    return context, page


def _wait_for_sub_panels(page) -> None:
    """Wait until the sub panels of the right sidebar hold what the daemon
    sends them (the skills, the connectors' sign-in state).  The sidebar
    shares its height among the sub panels by what they hold, so an
    answer that came during a measurement would move the boxes under
    it.  The workspace panel waits for nothing: it shows its Apps tab,
    whose tiles are in the page from the start, and asks for the
    Explorer's tree when that tab is picked (:func:`_show_explorer`)."""
    page.wait_for_function(f"() => !({_PANELS_WAIT_JS})()", timeout=60000)


def _show_explorer(page) -> None:
    """Pick the Explorer tab of the workspace panel and wait for the
    tree of the workspace's files, which the daemon sends then."""
    _show_view(page, "explorer")
    page.wait_for_selector(".explorer-row.is-file", state="attached", timeout=30000)


def _settle(page) -> None:
    """Two frames: the right sidebar sizes its sub panels in the frame
    after one of them changed."""
    page.evaluate(
        "() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)))"
    )


def _section_btn(section_id: str) -> str:
    """The selector of the expand button of a sub panel of the right sidebar."""
    return f"#{section_id} > .meta-section-hdr > .kiss-expand-btn"


def _layout(page) -> dict:
    """The page's boxes, scroll positions and folded sub panels, once
    they have stopped moving (the same over two frames)."""
    seen = None
    for _ in range(50):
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
    seen: dict, size: int = 40, corner: int = _CORNER, to_bottom: bool = True,
) -> None:
    """The panel of *seen* is the whole window: its box, what a press
    anywhere would hit, an opaque ground, content down to its bottom
    (not *to_bottom*: a call without pictures shows its bar in the
    window's middle), and its button, the close button now, in the top
    right corner: *size* px wide and high (40, and 44 under a finger),
    with a 1px frame that shows and an opaque ground of its own, and
    not see-through itself."""
    width, height = seen["window"]
    assert seen["expanded"], seen
    assert seen["box"] == pytest.approx([0, 0, width, height], abs=1), seen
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
    assert seen["pressed"] == "true", seen
    assert seen["label"].startswith("Close expanded "), seen
    assert 0 <= top <= corner, seen
    assert 0 <= width - (left + wide) <= corner, seen
    assert seen["overflow"] <= 0, seen


def _overlap(a: list[float], b: list[float]) -> bool:
    """Whether two ``[left, top, right, bottom]`` boxes share an area."""
    return min(a[2], b[2]) - max(a[0], b[0]) > 0.5 and min(a[3], b[3]) - max(a[1], b[1]) > 0.5


def _assert_header_button(row: dict, size: int) -> None:
    """The expand button of a header *row*: the last and rightmost thing
    of the row, *size* px wide and high, on top, clear of the row's
    other children and level with them (their middles on one line)."""
    left, top, right, bottom = row["button"]
    assert row["isLast"], row
    assert [right - left, bottom - top] == pytest.approx([size, size], abs=0.5), row
    assert right == pytest.approx(row["innerRight"], abs=1), row
    assert row["onTop"], row
    assert row["label"].startswith("Expand "), row
    for other in row["others"]:
        assert not _overlap(row["button"], other), row
        assert other[2] <= left + 0.5, row
        assert (other[1] + other[3]) / 2 == pytest.approx((top + bottom) / 2, abs=0.5), row


def _assert_sub_panel_header(row: dict, finger: bool = False) -> None:
    """The header *row* of a sub panel of the right sidebar, open or
    folded: its expand button is one of the row's 14px icon
    buttons (:func:`_assert_header_button`) and none of the row's
    height, which is that of the tallest of the row's other children:
    exactly what it was before the row held the button, 12px a title
    alone (Task Info without a running task, Recommendations; Machines
    where its header shows no other button) and 14px a title with icon
    buttons; the title is one line.  A press is the
    button's 5px past its box to each side (9px under a *finger*),
    neither over nor under it: in an area 24px across (32px) and as
    high as the button, all of it the button's, and none of it inside
    anything else that takes a press."""
    _assert_header_button(row, _HEADER_ICON)
    high = row["header"][3] - row["header"][1]
    tallest = max(other[3] - other[1] for other in row["others"])
    if row["id"] not in _TITLE_ONLY_OR_NOT:
        assert row["titleOnly"] == (row["id"] in _TITLE_ONLY), row
    was = _TITLE_ROW if row["titleOnly"] else _HEADER_ICON
    assert [high, tallest] == pytest.approx([was, was], abs=_SAME), row
    assert row["titleLines"] == pytest.approx(1, abs=0.1), row
    side = 9 if finger else 5
    left, top, right, bottom = row["button"]
    area = [left - side, top, right + side, bottom]
    assert row["press"] == pytest.approx(area, abs=_SAME) and row["pressIsButtons"], row
    assert row["takes"] == [], row


def _press_beside(page, button: str) -> None:
    """Press 3px left of the box of *button*, level with its middle:
    beside what the button shows, inside the area it takes a press in."""
    box = page.locator(button).bounding_box()
    page.mouse.click(box["x"] - 3, box["y"] + box["height"] / 2)


def _expand(page, panel: str, button: str, press=None) -> None:
    """Press the expand *button* of *panel* and wait for the class."""
    (press or page.click)(button)
    page.wait_for_selector(f"{panel}.kiss-expanded", state="attached")


def _wait_closed(page) -> None:
    """Wait until no panel fills the window."""
    page.wait_for_function(
        "() => !document.querySelector('.kiss-expanded, .kiss-expand-path')"
        " && !document.body.classList.contains('kiss-panel-expanded')"
    )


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


@pytest.mark.parametrize(
    ("width", "dragged"), [(1400, None), (1600, None), (1400, 120)],
    ids=["panel-280px", "panel-320px", "panel-dragged-to-120px"],
)
def test_every_panel_has_an_expand_button_at_the_end_of_its_header(
    browser, harness, chats, recommendations, width, dragged  # noqa: F811
):
    """Docked layout: the sub panels, whose headers are as short as
    they were without the button, the left sidebar and the chat view;
    the right sidebar as wide as the window makes it, and *dragged* down
    to its narrowest."""
    storage = {"kiss-meta-w": str(dragged)} if dragged else None
    context, page = _open(browser, harness, width=width, storage=storage)
    try:
        if dragged:
            assert page.locator("#meta-panel").bounding_box()["width"] == dragged
        page.wait_for_selector("#meta-recommendations", state="visible", timeout=30000)
        _settle(page)
        rows = page.evaluate(_SECTION_HEADERS_JS)
        assert [row["id"] for row in rows] == [
            "meta-section-info", "meta-users", "meta-explorer", "meta-skills", "meta-apps",
            "meta-recommendations",
        ]
        for row in rows:
            # The header is exactly as high as it was before it held
            # the button, in the narrowest sidebar too: a title is one
            # line, all of it where its row has the room and its end
            # cut off where not, as in a sidebar dragged narrow.  The
            # default panel (280px) has the room for every title but
            # the longest, the workspace panel's (Apps · Explorer ·
            # Source Control); the 320px panel for that one too.
            _assert_sub_panel_header(row)
            head_left, head_top, head_right, head_bottom = row["header"]
            assert head_top - 0.5 <= row["title"][1] and row["title"][3] <= head_bottom + 0.5, row
            if not dragged:
                assert row["title"][2] - row["title"][0] >= 100, row
                cut = row["id"] == "meta-explorer" and width == 1400
                assert row["titleIsCut"] == cut, row

        seen = page.evaluate(_OTHER_BUTTONS_JS)
        _assert_header_button(seen["side"], 32)
        chat = seen["chat"]
        left, top, right, bottom = chat["button"]
        head_left, head_top, head_right, head_bottom = chat["header"]
        assert [right - left, bottom - top] == pytest.approx([32, 32], abs=0.5), chat
        assert chat["onTop"] and chat["label"] == "Expand chat", chat
        # Over the right end of the chat's header row, clear of what the
        # row holds (its drop-downs).
        assert head_top - 1 <= top and bottom <= head_bottom + 1, chat
        assert 0 <= head_right - right <= _CORNER, chat
        for other in chat["others"]:
            assert not _overlap(chat["button"], other), chat

        # A real key press leaves the page in keyboard modality: every
        # button focused next shows its ring, and none is cut by the
        # edge its button lies against.
        page.keyboard.press("Tab")
        assert page.evaluate(_BAD_RINGS_JS) == []

        # The separator over a title's row ends 1px over the expand
        # button: a press between the pixels of its lowest row is not
        # the button's.
        box = page.locator(_section_btn("meta-recommendations")).bounding_box()
        page.mouse.click(box["x"] + box["width"] / 2, box["y"] - 1.25)
        assert page.locator(".kiss-expanded").count() == 0
    finally:
        context.close()


def test_sub_panel_fills_the_window_and_goes_back_where_it_was(
    browser, harness, chats  # noqa: F811
):
    """The sub panel under Task Info, which lists the machines; the
    tabbed sub panels (Apps · Explorer · Source Control, whose tree
    scrolls; Skills · Extensions · Plugins); the panels
    ``PanelExpand.expand`` is given (the pane of a tab that is not on
    show, a sub panel while the chat view fills the window) and one the
    sidebar keeps folded.

    The buttons of a sub panel name it as its own label does."""
    context, page = _open(browser, harness)
    try:
        # A list that scrolls, scrolled: the close must put it back.
        # The Explorer's tree is the second of the workspace panel's
        # three bodies, on show once its tab is picked.
        _show_explorer(page)
        page.evaluate("() => { document.getElementById('explorer-tree').scrollTop = 40; }")
        before = _layout(page)
        assert before["scroll"]["meta-explorer body 1"] == 40, before["scroll"]
        assert before["folded"] == []

        # The sub panel under Task Info: closed by Escape, then by the button.
        users = _section_btn("meta-users")
        named = page.get_attribute("#meta-users", "aria-label")
        assert named, "the sub panel has no label"
        for close in ("Escape", "button"):
            _expand(page, "#meta-users", users)
            seen = _cover(page, "#meta-users", users)
            _assert_fills_window(seen)
            assert seen["label"] == f"Close expanded {named}", seen
            # The body takes all the header leaves, down to the padding.
            assert seen["contentBottom"] == pytest.approx(900 - seen["padBottom"], abs=1), seen
            _close(page, close, users)
            _assert_same_layout(_layout(page), before)
            after = _cover(page, "#meta-users", users)
            assert after["focused"] and after["pressed"] == "false", after
            assert after["label"] == f"Expand {named}", after
            # The close button was bigger: the expand button is 14px again.
            assert after["button"][2:] == pytest.approx([_HEADER_ICON] * 2, abs=0.5), after

        # A press beside the 14px the button shows, inside its press
        # area, is the button's too.
        _press_beside(page, users)
        page.wait_for_selector("#meta-users.kiss-expanded", state="attached")
        _close(page, "Escape", users)
        _assert_same_layout(_layout(page), before)

        # The tabbed panels: the pane on show (the first of the tabs
        # listed) fills the window, and the tabs go on working there,
        # each in turn and the one that was on show again.
        for section, title, tabs in (
            ("meta-explorer", "Apps · Explorer · Source Control",
             ("meta-explorer", "meta-scm", "meta-launcher")),
            ("meta-skills", "Skills · Extensions · Plugins", ("meta-skills", "meta-extensions")),
        ):
            button = _section_btn(section)
            _expand(page, f"#{section}", button)
            seen = _cover(page, f"#{section}", button)
            _assert_fills_window(seen)
            assert seen["label"] == f"Close expanded {title}", seen
            assert seen["contentBottom"] == pytest.approx(900 - seen["padBottom"], abs=1), seen
            for shown in (*tabs[1:], tabs[0]):
                page.click(f"#{shown}-tab")
                page.wait_for_function(_PANE_SHOWS_JS, arg=f"{shown}-pane")
                for gone in tabs:
                    assert gone == shown or not page.evaluate(_PANE_SHOWS_JS, f"{gone}-pane")
                seen = _cover(page, f"#{section}", button)
                _assert_fills_window(seen)
                assert seen["contentBottom"] == pytest.approx(900 - seen["padBottom"], abs=1), seen
            page.click(button)
            _wait_closed(page)
            _assert_same_layout(_layout(page), before)
            assert _cover(page, f"#{section}", button)["focused"]

        # The API is given the pane of a tab that is not on show (Source
        # Control, then Apps): its sub panel fills the window with that
        # tab chosen, and the tab stays chosen after the close.
        explorer = _section_btn("meta-explorer")
        for chosen in ("meta-scm", "meta-launcher"):
            page.evaluate(
                "pane => PanelExpand.expand(document.getElementById(pane))", f"{chosen}-pane",
            )
            page.wait_for_selector("#meta-explorer.kiss-expanded", state="attached")
            seen = _cover(page, "#meta-explorer", explorer)
            _assert_fills_window(seen)
            assert seen["label"] == "Close expanded Apps · Explorer · Source Control", seen
            assert seen["contentBottom"] == pytest.approx(900 - seen["padBottom"], abs=1), seen
            assert page.get_attribute(f"#{chosen}-tab", "aria-selected") == "true"
            assert page.evaluate(_PANE_SHOWS_JS, f"{chosen}-pane")
            assert not page.evaluate(_PANE_SHOWS_JS, "meta-explorer-pane")
            _close(page, "Escape", explorer)
            assert page.get_attribute(f"#{chosen}-tab", "aria-selected") == "true"
            page.click("#meta-explorer-tab")
            page.wait_for_function(_PANE_SHOWS_JS, arg="meta-explorer-pane")
            _assert_same_layout(_layout(page), before)

        # The API is given a sub panel while the chat view fills the
        # window (which shows no sidebar then): the sub panel takes the
        # window over, and its close leaves no panel over the page.
        _expand(page, "#app", _CHAT_BTN)
        page.evaluate("() => PanelExpand.expand(document.querySelector('#meta-users'))")
        page.wait_for_selector("#meta-users.kiss-expanded", state="attached")
        assert page.locator("#app.kiss-expanded").count() == 0
        seen = _cover(page, "#meta-users", users)
        _assert_fills_window(seen)
        assert seen["label"] == f"Close expanded {named}", seen
        _close(page, "Escape", users)
        _assert_same_layout(_layout(page), before)

        # A folded sub panel shows what it holds while it fills the
        # window, and is folded again afterwards.
        held = page.locator("#meta-users .meta-section-body >> visible=true")
        assert held.count() == 1
        page.click("#meta-users > .meta-section-hdr > .meta-section-toggle")
        page.wait_for_selector("#meta-users.collapsed", state="attached")
        assert held.count() == 0
        folded = _layout(page)
        assert folded["folded"] == ["meta-users"]
        # The next separator lies 2px under the folded header: the
        # button's press area is all its own there too.
        for row in page.evaluate(_SECTION_HEADERS_JS):
            _assert_sub_panel_header(row)
        _expand(page, "#meta-users", users)
        seen = _cover(page, "#meta-users", users)
        _assert_fills_window(seen)
        assert held.count() == 1
        assert seen["contentBottom"] == pytest.approx(900 - seen["padBottom"], abs=1), seen
        page.keyboard.press("Escape")
        _wait_closed(page)
        assert held.count() == 0
        _assert_same_layout(_layout(page), folded)
        assert _cover(page, "#meta-users", users)["focused"]

        # The other theme: the ground of each kind of panel lets nothing
        # shine through there either.
        light = page.evaluate("document.body.classList.contains('light-theme')")
        page.click("#theme-btn")
        page.wait_for_function(
            "was => document.body.classList.contains('light-theme') !== was", arg=light,
        )
        panels = (("#meta-users", users), ("#sidebar", _SIDEBAR_BTN), ("#app", _CHAT_BTN))
        for panel, button in panels:
            _expand(page, panel, button)
            _assert_fills_window(_cover(page, panel, button))
            page.keyboard.press("Escape")
            _wait_closed(page)

        # The separator over a header is a drag handle and keeps all of
        # its band: a press on its lowest pixel row, straight above the
        # expand button of the header under it, is not the button's.
        # (Last: the press of a drag pins the heights of the sub panels
        # above the separator.)
        box = page.locator(users).bounding_box()
        page.mouse.click(box["x"] + box["width"] / 2, box["y"] - 2.5)
        assert page.locator(".kiss-expanded").count() == 0
        assert page.get_attribute(users, "aria-expanded") == "false"
    finally:
        context.close()


def test_left_sidebar_and_chat_view_fill_the_window_and_go_back(
    browser, harness, chats  # noqa: F811
):
    """The Chats panel with its list scrolled, the chat view with a long
    transcript at its end, and the Chats panel with its list at its
    top, scrolled while the panel fills the window."""
    context, page = _open(browser, harness)
    try:
        _open_long_chat(page)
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

        for close in ("Escape", "button"):
            _expand(page, "#sidebar", _SIDEBAR_BTN)
            seen = _cover(page, "#sidebar", _SIDEBAR_BTN)
            _assert_fills_window(seen)
            assert seen["label"] == "Close expanded chats", seen
            _close(page, close, _SIDEBAR_BTN)
            _assert_same_layout(_layout(page), before)
            assert _cover(page, "#sidebar", _SIDEBAR_BTN)["focused"]

        for close in ("button", "Escape"):
            _expand(page, "#app", _CHAT_BTN)
            seen = _cover(page, "#app", _CHAT_BTN)
            _assert_fills_window(seen)
            assert seen["label"] == "Close expanded chat", seen
            # The header's row on top, then the transcript and the
            # composer, edge to edge, down to the window's bottom; the
            # tab bar and both side panels are gone, and #app has no
            # margin of the docked layout left.
            view = page.evaluate(_CHAT_VIEW_JS)
            width, height = view["window"]
            assert view["header"][:3] == pytest.approx([0, 0, width], abs=1), view
            assert view["output"] == pytest.approx(
                [0, view["header"][3], width, view["composer"][1]], abs=1), view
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
        # scrolled while its panel filled the window.
        page.evaluate("() => { document.getElementById('history-list').scrollTop = 0; }")
        at_top = _layout(page)
        assert at_top["scroll"]["#history-list"] == 0
        _expand(page, "#sidebar", _SIDEBAR_BTN)
        page.evaluate("() => { document.getElementById('history-list').scrollTop = 150; }")
        assert page.evaluate("document.getElementById('history-list').scrollTop") == 150
        _close(page, "Escape", _SIDEBAR_BTN)
        _assert_same_layout(_layout(page), at_top)

        # At its top also when it holds a single pixel more than it
        # shows: that is not a list that follows its end, whatever it
        # shows and wherever it stands by the time the panel is back.
        assert page.evaluate(_ONE_PIXEL_MORE_JS) == [1, 0]
        _expand(page, "#sidebar", _SIDEBAR_BTN)
        _close(page, "Escape", _SIDEBAR_BTN)
        assert page.evaluate(_LIST_STANDS_JS) == [1, 0]
        _expand(page, "#sidebar", _SIDEBAR_BTN)
        assert page.evaluate(_LIST_STANDS_JS, {"less": 600, "top": 150}) == [601, 150]
        _close(page, "Escape", _SIDEBAR_BTN)
        assert page.evaluate(_LIST_STANDS_JS) == [601, 0]

        # One pixel from its end it is there again, to the pixel.
        assert page.evaluate(_LIST_STANDS_JS, {"top": 600}) == [601, 600]
        _expand(page, "#sidebar", _SIDEBAR_BTN)
        assert page.evaluate(_LIST_STANDS_JS, {"top": 20}) == [601, 20]
        _close(page, "Escape", _SIDEBAR_BTN)
        assert page.evaluate(_LIST_STANDS_JS) == [601, 600]

        # Scrolled to its end, it shows its end again where that went
        # on while the panel filled the window.
        assert page.evaluate(_LIST_STANDS_JS, {"top": 601}) == [601, 601]
        _expand(page, "#sidebar", _SIDEBAR_BTN)
        assert page.evaluate(_LIST_STANDS_JS, {"less": 100, "top": 20}) == [701, 20]
        _close(page, "Escape", _SIDEBAR_BTN)
        assert page.evaluate(_LIST_STANDS_JS) == [701, 701]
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

# The boxes of the expand button and of the panel's own "x" (null
# without one or while it is not displayed), whether the button is what
# a press on its middle hits, the controls of the panel the button lies
# over (the panel's "x" is one of them), and the region of the tips in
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
  const under = el => {
    const r = el.getBoundingClientRect();
    return el !== button
      && Math.min(r.right, b.right) - Math.max(r.left, b.left) > 0.5
      && Math.min(r.bottom, b.bottom) - Math.max(r.top, b.top) > 0.5;
  };
  const region = root.querySelector('.tips-panel');
  return {
    button: box(button),
    own: own ? box(own) : null,
    onTop: button.contains(document.elementFromPoint(b.left + b.width / 2, b.top + b.height / 2)),
    over: Array.from(root.querySelectorAll('button, input, select, textarea, a[href]'))
      .filter(under).map(el => el.id || el.className),
    label: button.getAttribute('aria-label'),
    region: region ? box(region) : null,
    panel: box(panel),
  };
}"""


@pytest.mark.parametrize(
    ("width", "height", "phone", "size", "close_size"),
    [(1400, 900, False, 32, 40), (390, 844, True, 40, 44)],
    ids=["desktop", "phone"],
)
def test_panels_in_the_flow_of_the_page_fill_the_window_and_go_back(
    browser, harness, chats, width, height, phone, size, close_size  # noqa: F811
):
    """The settings, the promptlets, the folder picker, the sign-in
    panel and the tips each have the big button in their top right
    corner, clear of the panel's own "x" and of every other control of
    the panel; a press makes the panel fill the window with the big
    close button in that corner, over none of the panel's controls,
    and Escape or the button brings the panel back as it was, open:
    the key gives the window back before it is the panel's own again
    (Cancel of the folder picker, "Not now" of the sign-in panel)."""
    context, page = _open(browser, harness, width=width, height=height, phone=phone)
    try:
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
            # In the panel's top right corner.
            assert box[1] - top_right[1] <= _CORNER, (name, at_rest)
            assert top_right[0] + top_right[2] - (box[0] + box[2]) <= _CORNER, (name, at_rest)
            assert at_rest["over"] == [], (name, at_rest)
            assert bool(at_rest["own"]) == (name != "sign-in"), (name, at_rest)
            _expand(page, panel, button)
            seen = _cover(page, panel, button)
            _assert_fills_window(seen, size=close_size, to_bottom=to_bottom)
            assert seen["label"] == f"Close expanded {name}", seen
            filling = page.evaluate(_INLINE_BUTTONS_JS, [panel, button, own])
            assert filling["own"] is None and filling["over"] == [], (name, filling)
            if filling["region"]:
                assert filling["region"] == pytest.approx([0, 0, width, height], abs=1), filling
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


def test_escape_closes_a_popover_of_the_panel_before_the_panel(
    browser, harness, chats  # noqa: F811
):
    """A Chats row's menu and the History filter menu, inside the Chats
    panel that fills the window: the first Escape is theirs."""
    context, page = _open(browser, harness)
    try:
        _expand(page, "#sidebar", _SIDEBAR_BTN)
        row = page.locator("#history-list .history-chat-header").first
        row.hover()
        row.locator(":scope > .sidebar-item-more").click()
        for menu in (
            "#sidebar .sidebar-item-actions:popover-open", "#history-filter-menu:popover-open",
        ):
            page.wait_for_selector(menu, state="visible")
            page.keyboard.press("Escape")
            page.wait_for_function("() => !document.querySelector('#sidebar :popover-open')")
            _assert_fills_window(_cover(page, "#sidebar", _SIDEBAR_BTN))
            if "history-filter" not in menu:
                page.click("#history-filter-btn")
        page.keyboard.press("Escape")
        _wait_closed(page)
        assert not _cover(page, "#sidebar", _SIDEBAR_BTN)["expanded"]
    finally:
        context.close()


def test_fold_button_is_the_twin_of_send_and_folds_the_composer_to_itself(
    browser, harness, chats  # noqa: F811
):
    """Looks in both themes, place, the fold and its way back, a reload."""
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
            assert looks["send"]["width"] == looks["send"]["height"] == "36px", looks
            page.hover("#send-btn")
            hovered = page.evaluate(_TWINS_JS)
            # Folded, the button in the bar is Send's twin, at rest and
            # under the pointer.
            page.click("#input-drawer-btn")
            page.wait_for_selector("#input-area.drawer-folded", state="attached")
            page.hover("#input-drawer-btn")
            assert page.evaluate(_TWINS_JS)["fold"] == hovered["send"] != looks["send"], hovered
            page.mouse.move(700, 300)
            assert page.evaluate(_TWINS_JS)["fold"] == looks["send"], looks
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
        # box, above every other control.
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
        folded = page.evaluate(_COMPOSER_JS)
        assert list(folded["controls"]) == ["input-drawer-btn"], folded
        assert folded["pressed"] == "false", folded
        stays = folded["controls"]["input-drawer-btn"]
        send = controls["send-btn"]
        first = min(box[0] for name, box in controls.items()
                    if name not in ("task-input", "input-drawer-btn"))
        assert stays[0] == pytest.approx(first, abs=1), (stays, controls)
        assert stays[1] + stays[3] == pytest.approx(send[1] + send[3], abs=1), (stays, send)
        assert stays[2:] == [36, 36], stays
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
        back = page.evaluate(_COMPOSER_JS)
        assert back["controls"].keys() == controls.keys(), back
        for name, box in controls.items():
            assert back["controls"][name] == pytest.approx(box, abs=1), name
        assert back["area"] == pytest.approx(before["area"], abs=1), back
        assert back["output"] == pytest.approx(before["output"], abs=1), back
        assert back["pressed"] == "true", back
    finally:
        context.close()


def test_phone_buttons_are_finger_sized_and_a_drawer_panel_fills_the_window(
    browser, harness, chats  # noqa: F811
):
    """An iPhone: 40px buttons (44px the close button of a panel that
    fills the window; in the short headers of the task-info drawer's
    sub panels 14px icon buttons with a press area 32px across), the
    composer's row on one line, a sub panel of the task-info drawer
    over the whole window, a finger's press on a separator's end that
    is the separator's, and the fold the phone makes while a task
    runs."""
    context, page = _open(browser, harness, width=390, height=844, phone=True)
    try:
        page.wait_for_selector("body.remote-mobile", state="attached")
        cdp = _touch_session(page)
        # The composer at rest: the fold button is a handle above the
        # button row with a 40px target, and the row keeps one line.
        idle = page.evaluate(_COMPOSER_JS)
        assert min(page.evaluate(_TWINS_JS)["finger"]) >= 40
        # The target stays in the composer's area, clear of the
        # transcript above it and of the text box below.
        target, area_top, text_top = page.evaluate("""() => {
          const btn = document.getElementById('input-drawer-btn');
          const after = getComputedStyle(btn, '::after');
          const top = btn.getBoundingClientRect().top + 1 + parseFloat(after.top);
          return [[top, top + parseFloat(after.height)],
                  document.getElementById('input-area').getBoundingClientRect().top,
                  document.getElementById('task-input').getBoundingClientRect().top];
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

        # The chat view's button over the header, clear of its drop-downs.
        chat = page.evaluate(_OTHER_BUTTONS_JS)["chat"]
        left, top, right, bottom = chat["button"]
        assert [right - left, bottom - top] == pytest.approx([40, 40], abs=0.5), chat
        assert chat["onTop"] and right <= 390, chat
        for other in chat["others"]:
            assert not _overlap(chat["button"], other), chat

        # The task-info drawer: its headers are as short as on a desk
        # (the title's line, or the icon buttons), every header's
        # button takes a finger 9px to each side of what it shows, and
        # the press area of the first one keeps clear of the drawer's
        # own close button.
        _swipe_left(cdp, rest=True)
        _wait_screen(page, "info")
        _wait_for_sub_panels(page)
        rows = page.evaluate(_SECTION_HEADERS_JS)
        assert len(rows) == 5, rows
        for row in rows:
            _assert_sub_panel_header(row, finger=True)
            assert not row["titleIsCut"], row
        close = page.locator("#meta-close").bounding_box()
        close_box = [
            close["x"], close["y"], close["x"] + close["width"], close["y"] + close["height"],
        ]
        assert close_box[2] <= 390, close_box
        assert not _overlap(rows[0]["press"], close_box), (rows[0], close_box)

        # The drawer is narrower than the window and slid in by a
        # transform; the panel in it still fills the window.
        before = _layout(page)
        assert before["boxes"]["#meta-panel"][2] < 390 - 40, before["boxes"]
        users = _section_btn("meta-users")
        _expand(page, "#meta-users", users, press=page.tap)
        seen = _cover(page, "#meta-users", users)
        _assert_fills_window(seen, size=44)
        page.tap(users)
        _wait_closed(page)
        _assert_same_layout(_layout(page), before)
        after = _cover(page, "#meta-users", users)
        assert after["button"][2:] == pytest.approx([_HEADER_ICON] * 2, abs=0.5), after
        assert page.evaluate(
            "() => document.getElementById('meta-panel').classList.contains('open')"
        )

        # A finger on the end of a separator, over the small buttons of
        # the header under it, presses the separator: a fingertip on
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

        # The Chats drawer: its own close button keeps the corner, the
        # panel's button sits beside it.
        _swipe_right(cdp, rest=True)
        _wait_screen(page, "chat")
        _swipe_right(cdp, rest=True)
        _wait_screen(page, "chats")
        side = page.evaluate(_OTHER_BUTTONS_JS)["side"]
        _assert_header_button(side, 40)
        _expand(page, "#sidebar", _SIDEBAR_BTN, press=page.tap)
        seen = _cover(page, "#sidebar", _SIDEBAR_BTN)
        _assert_fills_window(seen, size=44, corner=56)
        drawer_close = page.locator("#sidebar-close").bounding_box()
        assert seen["button"][0] + seen["button"][2] <= drawer_close["x"] + 0.5, (
            seen, drawer_close,
        )
        assert drawer_close["x"] + drawer_close["width"] <= 390, drawer_close
        page.tap(_SIDEBAR_BTN)
        _wait_closed(page)
        _swipe_left(cdp, rest=True)
        _wait_screen(page, "chat")

        # A task runs: the phone folds the text box by itself and keeps
        # the button row.
        _dismiss_toasts(page)
        page.evaluate(_RUN_TASK_JS)
        page.wait_for_selector("#input-area.drawer-collapsed", state="attached")
        running = page.evaluate(_COMPOSER_JS)
        assert running["classes"] == ["drawer-collapsed"], running
        assert "task-input" not in running["controls"], running
        assert {"input-drawer-btn", "new-chat-btn", "more-btn", "stop-btn"} <= set(
            running["controls"]), running
        assert running["pressed"] == "false", running
        # In the row it is Send's twin, with a 40px target, where the
        # row starts, inside the display.
        looks = page.evaluate(_TWINS_JS)
        assert looks["fold"] == looks["send"], looks
        assert min(looks["finger"]) >= 40, looks
        kept = running["controls"]["input-drawer-btn"]
        assert kept[0] == min(box[0] for box in running["controls"].values()), running
        assert kept[0] >= 2 and kept[1] + kept[3] <= 844 - 2, kept
        # The button says "show": the user's press brings the text box
        # back, and the next one, the user's own fold, takes the row too.
        page.tap("#input-drawer-btn")
        page.wait_for_selector("#input-area:not(.drawer-collapsed)", state="attached")
        assert "task-input" in page.evaluate(_COMPOSER_JS)["controls"]
        page.tap("#input-drawer-btn")
        page.wait_for_selector("#input-area.drawer-folded", state="attached")
        folded = page.evaluate(_COMPOSER_JS)
        assert list(folded["controls"]) == ["input-drawer-btn"], folded
        stays = folded["controls"]["input-drawer-btn"]
        assert stays == pytest.approx(kept, abs=1), (stays, kept)
        assert stays[0] >= 2 and stays[1] + stays[3] <= 844 - 2, stays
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
        before = _layout(page)
        assert page.evaluate(_COMPOSER_JS)["overflow"] <= 0
        chat = page.evaluate(_OTHER_BUTTONS_JS)["chat"]
        for other in chat["others"]:
            assert not _overlap(chat["button"], other), chat

        # A sub panel in the task-info drawer: Escape is the panel's
        # before it is the drawer's, so either way of closing the panel
        # leaves the drawer open.
        page.click("#meta-drawer-btn")
        _wait_screen(page, "info")
        _wait_for_sub_panels(page)
        in_drawer = _layout(page)
        for row in page.evaluate(_SECTION_HEADERS_JS):
            _assert_sub_panel_header(row)
        users = _section_btn("meta-users")
        for close in ("Escape", "button"):
            _expand(page, "#meta-users", users)
            _assert_fills_window(_cover(page, "#meta-users", users))
            _close(page, close, users)
            _assert_same_layout(_layout(page), in_drawer)
            assert _cover(page, "#meta-users", users)["focused"]

        # A short window (480px and less: a phone held sideways): each
        # row is as tall as it was without the button there too, so the
        # rows leave the sub panels room.  The panel still fills the
        # window, under the close button of full size.
        page.set_viewport_size({"width": 700, "height": 480})
        _layout(page)
        for row in page.evaluate(_SECTION_HEADERS_JS):
            _assert_sub_panel_header(row)
        _expand(page, "#meta-users", users)
        _assert_fills_window(_cover(page, "#meta-users", users))
        _close(page, "button", users)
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
        page.evaluate("() => PanelExpand.expand(document.querySelector('#meta-users'))")
        page.wait_for_selector("#meta-users.kiss-expanded", state="attached")
        _assert_fills_window(_cover(page, "#meta-users", users))
        assert page.evaluate(_DRAWER_JS) == {
            "inert": False, "open": False, "filling": "meta-users",
        }
        _close(page, "button", users)
        assert page.evaluate(_DRAWER_JS) == {"inert": True, "open": False, "filling": None}
        _assert_same_layout(_layout(page), closed)
        # The drawer was never open: it is slid away again at once, not
        # seen sliding out of the window.
        page.evaluate("() => PanelExpand.expand(document.querySelector('#meta-users'))")
        page.wait_for_selector("#meta-users.kiss-expanded", state="attached")
        after = page.evaluate(_DRAWER_AFTER_CLOSE_JS)
        assert min(after["lefts"]) >= after["width"] - 0.5, after
        _assert_same_layout(_layout(page), closed)

        # The Chats drawer.
        page.click("#menu-btn")
        _wait_screen(page, "chats")
        in_drawer = _layout(page)
        for close in ("Escape", "button"):
            _expand(page, "#sidebar", _SIDEBAR_BTN)
            _assert_fills_window(_cover(page, "#sidebar", _SIDEBAR_BTN), corner=56)
            _close(page, close, _SIDEBAR_BTN)
            _assert_same_layout(_layout(page), in_drawer)
            assert _cover(page, "#sidebar", _SIDEBAR_BTN)["focused"]
        page.click("#sidebar-close")
        _wait_screen(page, "chat")

        # The chat view: already as wide as the window, it takes the
        # whole of it; the header row sits under #app's top padding.
        for close in ("button", "Escape"):
            _expand(page, "#app", _CHAT_BTN)
            _assert_fills_window(_cover(page, "#app", _CHAT_BTN))
            view = page.evaluate(_CHAT_VIEW_JS)
            width, height = view["window"]
            assert view["header"][:3] == pytest.approx([0, view["padTop"], width], abs=1), view
            assert view["output"] == pytest.approx(
                [0, view["header"][3], width, view["composer"][1]], abs=1), view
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
