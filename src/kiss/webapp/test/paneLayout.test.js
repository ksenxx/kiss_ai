// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// JSDOM end-to-end tests for the desktop page's pane layout
// (media/main.js, "Desktop pane layout"): the Chats panel, the chat,
// the content pane and the side panel stand side by side in #app's
// grid, each in a column of its own, so that none ever lies over
// another.  The suite reads the grid the page writes on #app:
//
//   * the content pane has a column only while a content tab is open;
//   * the strip along the bottom of the window (#bottom-strip, the
//     area `bottom`) has the grid's last row, under every pane and
//     handle;
//   * the chat takes the room the others leave; when the window is too
//     narrow the others give room back, the widest first, down to
//     their minimums;
//   * a handle, dragged or moved with the arrow keys, moves only the
//     boundary under it, and a double click gives its pane the share
//     of the window back;
//   * a grip, dragged or moved with the arrow keys, moves its pane
//     among the others; Escape or a lost pointer gives a drag up, and
//     a double click restores the first order; every pane keeps the
//     width it has through each of them;
//   * the order and the widths are the user's across reloads;
//   * off the desktop layout #app keeps its stylesheet layout.
//
// jsdom lays nothing out: the widths are the ones the page works out
// from the window's width.  That the panes really are disjoint boxes
// in a browser is shown by src/kiss/tests/webapp/test_pane_layout.py.

'use strict';

const assert = require('assert');
const {makePage, send, click, byId, stubDesktop} = require('./simplify2_harness');
const {pointer, drag} = require('./panel_resize_helpers');
const {makeRunner} = require('./ui_antipattern_harness');
const {trackWindow, closeWindows} = require('./workdir_helpers');

const ORDER_KEY = 'kiss-pane-order';

/**
 * A remote page in a window `width` px wide.  `stored` is what
 * localStorage holds before the page loads; `url: null` opens an
 * opaque origin, whose localStorage throws; `capture: false` leaves
 * jsdom without pointer capture, as for a press made by a script.
 */
function makePanePage(opts) {
  const {
    width = 1400,
    desktop = true,
    stored = {},
    url = 'https://localhost/',
    capture = true,
  } = opts || {};
  let stubs;
  const page = makePage({
    bodyClass: 'remote-chat',
    url,
    sourceUrl: 'panelayout-main.js',
    beforeScripts: win => {
      win.innerWidth = width;
      for (const [key, value] of Object.entries(stored))
        win.localStorage.setItem(key, value);
      stubs = stubDesktop(win, desktop);
      if (!capture) delete win.Element.prototype.setPointerCapture;
    },
  });
  trackWindow(page.win);
  return Object.assign(page, stubs);
}

function setWindowWidth(win, width) {
  win.innerWidth = width;
  win.dispatchEvent(new win.Event('resize'));
}

/** Open a file in the content pane. */
function openFile(win, name = 'notes.md') {
  send(win, {
    type: 'fileContent',
    path: '/ws/' + name,
    name,
    content: '# ' + name,
    version: 'v1',
  });
}

/** Close the content tab on show. */
function closeFile(win) {
  click(
    win,
    win.document.querySelector('#content-tab-list .chat-tab.active .chat-tab-close'),
  );
}

/** The rows of #app's grid as the page wrote them, each a list of areas. */
function areaRows(win) {
  const areas = byId(win, 'app').style.getPropertyValue('grid-template-areas');
  return Array.from(areas.matchAll(/"([^"]*)"/g), m => m[1].split(' '));
}

/**
 * The columns of #app's grid, left to right: 'sidebar:280' for a
 * sized pane and its width, 'chat' for the chat, which takes the
 * rest, and '|' for a handle (5px, always).
 */
function layout(win) {
  const columns = byId(win, 'app')
    .style.getPropertyValue('grid-template-columns')
    .replace('minmax(0, 1fr)', 'rest')
    .split(' ');
  return areaRows(win)[0]
    .map((area, i) => {
      if (area[0] === 'h') {
        assert.strictEqual(columns[i], '5px', area + ' is 5px wide');
        return '|';
      }
      assert.strictEqual(area[0], 'g', 'the top row holds the grips');
      const name = area.slice(1);
      return columns[i] === 'rest' ? name : name + ':' + parseInt(columns[i], 10);
    })
    .join(' ');
}

function handle(win, name) {
  return win.document.querySelector('.pane-handle[data-pane="' + name + '"]');
}

function grip(win, name) {
  return win.document.querySelector('.pane-grip[data-pane="' + name + '"]');
}

/** A handle's width, least width and greatest width, as it tells them. */
function range(win, name) {
  return ['aria-valuemin', 'aria-valuenow', 'aria-valuemax'].map(attr =>
    Number(handle(win, name).getAttribute(attr)),
  );
}

function key(win, el, name) {
  const ev = new win.KeyboardEvent('keydown', {
    key: name,
    bubbles: true,
    cancelable: true,
  });
  el.dispatchEvent(ev);
  return ev;
}

function dblclick(win, el) {
  el.dispatchEvent(new win.MouseEvent('dblclick', {bubbles: true}));
}

function stored(win, name) {
  return win.localStorage.getItem(name);
}

/** What the page last told a screen reader. */
function announced(win) {
  const region = win.document.getElementById('kiss-notification-live-region');
  return region ? region.textContent : '';
}

const {test, report} = makeRunner();

async function main() {
  await test('the panes stand side by side, the content pane only while a tab is open', () => {
    const {win} = makePanePage();
    const app = byId(win, 'app');
    // A side panel takes a fifth of the window, the chat the rest.
    assert.strictEqual(layout(win), 'sidebar:280 | chat | meta:280');
    assert.strictEqual(app.style.getPropertyValue('--sidebar-w'), '280px');
    assert.strictEqual(app.style.getPropertyValue('--meta-w'), '280px');
    // The strip along the bottom of the window has the last row, under
    // the three panes and the two handles.
    assert.deepStrictEqual(areaRows(win).pop(), Array(5).fill('bottom'));

    // The content pane takes half of what the side panels leave.  Its
    // row of tabs stands beside the chat's (`strip`), and the bottom
    // strip runs under its column and its handle too.
    openFile(win);
    assert.strictEqual(layout(win), 'sidebar:280 | chat | content:413 | meta:280');
    const side = ['sidebar', 'hsidebar'];
    const rest = ['hcontent', 'content', 'hmeta', 'meta'];
    assert.deepStrictEqual(areaRows(win), [
      ['gsidebar', 'hsidebar', 'gchat', 'hcontent', 'gcontent', 'hmeta', 'gmeta'],
      [...side, 'strip', 'hcontent', 'ctabs', 'hmeta', 'meta'],
      [...side, 'panels', ...rest],
      [...side, 'settings', ...rest],
      [...side, 'chat', ...rest],
      [...side, 'sheet', ...rest],
      [...side, 'composer', ...rest],
      Array(7).fill('bottom'),
    ]);
    // Each handle is on the edge of its pane that faces the chat, and
    // can go as far as the pane across it has room to give: the chat
    // down to 360px, the content pane down to 280px.
    assert.deepStrictEqual(
      ['sidebar', 'content', 'meta'].map(name =>
        handle(win, name).classList.contains('pane-handle-after'),
      ),
      [true, false, false],
    );
    assert.deepStrictEqual(range(win, 'sidebar'), [10, 280, 280 + 52]);
    assert.deepStrictEqual(range(win, 'content'), [280, 413, 413 + 52]);
    assert.deepStrictEqual(range(win, 'meta'), [10, 280, 280 + 133]);

    // A second file is a tab of the same pane; the last one closed
    // takes the pane's column with it.
    openFile(win, 'more.md');
    assert.strictEqual(layout(win), 'sidebar:280 | chat | content:413 | meta:280');
    closeFile(win);
    assert.strictEqual(layout(win), 'sidebar:280 | chat | content:413 | meta:280');
    closeFile(win);
    assert.strictEqual(layout(win), 'sidebar:280 | chat | meta:280');
  });

  await test('a narrow window: the panes give room back, the widest first, and the chat keeps its least width', () => {
    const {win} = makePanePage({width: 1000});
    openFile(win);
    // 985px for the panes: the chat keeps 360px, the content pane the
    // 293px it wants, and the two side panels share what is left.
    assert.strictEqual(layout(win), 'sidebar:166 | chat | content:293 | meta:166');
    // A window with no room at all leaves each pane its least width.
    setWindowWidth(win, 600);
    assert.strictEqual(layout(win), 'sidebar:10 | chat | content:280 | meta:10');
    // The widths follow the window back.
    setWindowWidth(win, 1400);
    assert.strictEqual(layout(win), 'sidebar:280 | chat | content:413 | meta:280');
  });

  await test('a handle moves only the boundary under it, as far as its neighbour has room', () => {
    const {win, captured} = makePanePage();
    const body = win.document.body;
    openFile(win);

    // The Chats panel's handle: the panel takes the room from the chat.
    const sidebar = handle(win, 'sidebar');
    pointer(win, sidebar, 'pointerdown', {clientX: 282, pointerId: 7});
    assert.ok(body.classList.contains('sidebar-resizing'));
    assert.deepStrictEqual(captured, [7], 'the handle keeps the pointer');
    pointer(win, sidebar, 'pointermove', {clientX: 322, pointerId: 7});
    assert.strictEqual(layout(win), 'sidebar:320 | chat | content:413 | meta:280');
    assert.strictEqual(byId(win, 'app').style.getPropertyValue('--sidebar-w'), '320px');
    // ... and no more than the chat can give.
    pointer(win, sidebar, 'pointermove', {clientX: 500, pointerId: 7});
    assert.strictEqual(layout(win), 'sidebar:332 | chat | content:413 | meta:280');
    assert.strictEqual(stored(win, 'kiss-sidebar-w'), null, 'kept when let go');
    pointer(win, sidebar, 'pointerup', {clientX: 500, pointerId: 7});
    assert.ok(!body.classList.contains('sidebar-resizing'));
    assert.strictEqual(stored(win, 'kiss-sidebar-w'), '332');
    assert.strictEqual(stored(win, 'kiss-content-w'), null);
    assert.strictEqual(stored(win, 'kiss-meta-w'), null);

    // The side panel's handle stands between it and the content pane:
    // what one takes the other gives, and both widths are the user's.
    const meta = handle(win, 'meta');
    drag(win, meta, 1117, 1067);
    assert.strictEqual(layout(win), 'sidebar:332 | chat | content:363 | meta:330');
    assert.strictEqual(stored(win, 'kiss-meta-w'), '330');
    assert.strictEqual(stored(win, 'kiss-content-w'), '363');
    drag(win, meta, 1067, 0);
    assert.strictEqual(layout(win), 'sidebar:332 | chat | content:280 | meta:413');
    drag(win, meta, 984, 3000);
    assert.strictEqual(layout(win), 'sidebar:332 | chat | content:683 | meta:10');

    // The content pane's handle is the one it shares with the chat.
    setWindowWidth(win, 1600);
    drag(win, handle(win, 'content'), 899, 869);
    assert.strictEqual(layout(win), 'sidebar:332 | chat | content:713 | meta:10');

    // A press of another button drags nothing, nor does a pointer that
    // moves or is let go with no press before it; a lost pointer ends
    // a drag as letting go does.
    pointer(win, sidebar, 'pointerdown', {clientX: 334, pointerId: 8, button: 2});
    assert.ok(!body.classList.contains('sidebar-resizing'));
    pointer(win, sidebar, 'pointermove', {clientX: 100, pointerId: 8});
    pointer(win, sidebar, 'pointerup', {clientX: 100, pointerId: 8});
    assert.strictEqual(layout(win), 'sidebar:332 | chat | content:713 | meta:10');
    pointer(win, sidebar, 'pointerdown', {clientX: 334, pointerId: 9});
    pointer(win, sidebar, 'pointermove', {clientX: 302, pointerId: 9});
    pointer(win, sidebar, 'pointercancel', {pointerId: 9});
    assert.ok(!body.classList.contains('sidebar-resizing'));
    assert.strictEqual(layout(win), 'sidebar:300 | chat | content:713 | meta:10');
    assert.strictEqual(stored(win, 'kiss-sidebar-w'), '300');

    // A width the user chose is kept while the window has room for
    // it: a window too narrow leaves the two wide panes as much each
    // above their least widths, and a wide one gives the widths back.
    setWindowWidth(win, 900);
    assert.strictEqual(layout(win), 'sidebar:122 | chat | content:393 | meta:10');
    setWindowWidth(win, 1600);
    assert.strictEqual(layout(win), 'sidebar:300 | chat | content:713 | meta:10');
  });

  await test('the arrow keys move a focused handle 16px; a double click gives its pane the share back', () => {
    const {win} = makePanePage();
    const sidebar = handle(win, 'sidebar');
    const meta = handle(win, 'meta');
    // The handle goes the way of the arrow: right widens a pane left
    // of the chat and narrows one right of it.
    assert.ok(key(win, sidebar, 'ArrowRight').defaultPrevented);
    assert.strictEqual(layout(win), 'sidebar:296 | chat | meta:280');
    assert.strictEqual(stored(win, 'kiss-sidebar-w'), '296');
    key(win, sidebar, 'ArrowLeft');
    key(win, sidebar, 'ArrowLeft');
    assert.strictEqual(layout(win), 'sidebar:264 | chat | meta:280');
    key(win, meta, 'ArrowLeft');
    assert.strictEqual(layout(win), 'sidebar:264 | chat | meta:296');
    key(win, meta, 'ArrowRight');
    assert.strictEqual(layout(win), 'sidebar:264 | chat | meta:280');
    assert.strictEqual(stored(win, 'kiss-meta-w'), '280');
    // Any other key is the browser's.
    assert.ok(!key(win, sidebar, 'Tab').defaultPrevented);
    assert.strictEqual(layout(win), 'sidebar:264 | chat | meta:280');

    // The user's width does not follow the window; the share does.
    setWindowWidth(win, 1600);
    assert.strictEqual(layout(win), 'sidebar:264 | chat | meta:280');
    dblclick(win, sidebar);
    dblclick(win, meta);
    assert.strictEqual(layout(win), 'sidebar:320 | chat | meta:320');
    assert.strictEqual(stored(win, 'kiss-sidebar-w'), null);
    assert.strictEqual(stored(win, 'kiss-meta-w'), null);
  });

  await test("a grip's arrow keys move its pane one place and say where it stands", () => {
    const {win} = makePanePage();
    const chat = grip(win, 'chat');
    assert.ok(key(win, chat, 'ArrowLeft').defaultPrevented);
    // The handle of the Chats panel is now on its left, facing the chat.
    assert.strictEqual(layout(win), 'chat | sidebar:280 | meta:280');
    assert.ok(!handle(win, 'sidebar').classList.contains('pane-handle-after'));
    assert.strictEqual(announced(win), 'Chat: place 1 of 3');
    assert.strictEqual(stored(win, ORDER_KEY), 'chat,content,sidebar,meta');
    // There is no place left of the first one.
    assert.ok(key(win, chat, 'ArrowLeft').defaultPrevented);
    assert.strictEqual(layout(win), 'chat | sidebar:280 | meta:280');
    // The content pane, with nothing open, went with the chat: it
    // opens right behind it.
    openFile(win);
    assert.strictEqual(layout(win), 'chat | content:413 | sidebar:280 | meta:280');
    key(win, grip(win, 'content'), 'ArrowRight');
    assert.strictEqual(layout(win), 'chat | sidebar:280 | content:413 | meta:280');
    assert.strictEqual(announced(win), 'Editor: place 3 of 4');
    // A pane that moves keeps its width, and so does every other.  The
    // Chats panel gives the chat 16px by its handle; the content pane,
    // which had half of what the side panels left before that, is as
    // wide in its next place.
    key(win, handle(win, 'sidebar'), 'ArrowRight');
    assert.strictEqual(layout(win), 'chat | sidebar:264 | content:413 | meta:280');
    key(win, grip(win, 'meta'), 'ArrowLeft');
    assert.strictEqual(layout(win), 'chat | sidebar:264 | meta:280 | content:413');
    assert.strictEqual(announced(win), 'Side panel: place 3 of 4');
    // The pane's grip and its handle name it the same way.
    assert.strictEqual(
      grip(win, 'meta').getAttribute('aria-label'),
      'Move side panel',
    );
    assert.strictEqual(
      handle(win, 'meta').getAttribute('aria-label'),
      'Resize side panel',
    );
    assert.strictEqual(stored(win, ORDER_KEY), 'chat,sidebar,meta,content');
    // Any other key is the browser's.
    assert.ok(!key(win, chat, 'Enter').defaultPrevented);
    assert.strictEqual(layout(win), 'chat | sidebar:264 | meta:280 | content:413');
  });

  await test("a grip's drag moves its pane past each neighbour whose middle the pointer crosses", () => {
    const {win, captured} = makePanePage();
    const body = win.document.body;
    openFile(win);
    assert.strictEqual(layout(win), 'sidebar:280 | chat | content:413 | meta:280');
    // The Chats panel gives the chat 200px by its handle.  The content
    // pane had half of what the side panels left before that: a pane
    // that moves keeps its width, and so does every other, so the
    // moves below find and leave it 413px wide.
    drag(win, handle(win, 'sidebar'), 282, 82);
    assert.strictEqual(layout(win), 'sidebar:80 | chat | content:413 | meta:280');

    // The side panel, taken by its grip, passes the content pane once
    // the pointer is left of that pane's middle (908px).
    const meta = grip(win, 'meta');
    pointer(win, meta, 'pointerdown', {clientX: 1260, pointerId: 3});
    assert.ok(meta.classList.contains('dragging'));
    assert.ok(body.classList.contains('pane-moving'));
    assert.strictEqual(win.document.activeElement, meta);
    assert.deepStrictEqual(captured, [1, 3], 'the grip keeps the pointer');
    pointer(win, meta, 'pointermove', {clientX: 910, pointerId: 3});
    assert.strictEqual(layout(win), 'sidebar:80 | chat | content:413 | meta:280');
    pointer(win, meta, 'pointermove', {clientX: 900, pointerId: 3});
    assert.strictEqual(layout(win), 'sidebar:80 | chat | meta:280 | content:413');
    assert.strictEqual(stored(win, ORDER_KEY), null, 'kept when let go');
    // A key that is not Escape is the browser's, drag or no drag.
    assert.ok(!key(win, meta, 'a').defaultPrevented);
    pointer(win, meta, 'pointerup', {clientX: 900, pointerId: 3});
    assert.ok(!meta.classList.contains('dragging'));
    assert.ok(!body.classList.contains('pane-moving'));
    assert.strictEqual(stored(win, ORDER_KEY), 'sidebar,chat,meta,content');
    assert.strictEqual(announced(win), 'Side panel: place 3 of 4');

    // A fast pointer may pass every pane in one move.
    const sidebar = grip(win, 'sidebar');
    drag(win, sidebar, 40, 1390);
    assert.strictEqual(layout(win), 'chat | meta:280 | content:413 | sidebar:80');
    assert.strictEqual(announced(win), 'History panel: place 4 of 4');

    // Escape gives the drag up: the panes go back, and letting the
    // grip go afterwards changes nothing.
    pointer(win, sidebar, 'pointerdown', {clientX: 1300, pointerId: 4});
    pointer(win, sidebar, 'pointermove', {clientX: 10, pointerId: 4});
    assert.strictEqual(layout(win), 'sidebar:80 | chat | meta:280 | content:413');
    assert.ok(key(win, sidebar, 'Escape').defaultPrevented);
    assert.ok(!sidebar.classList.contains('dragging'));
    assert.ok(!body.classList.contains('pane-moving'));
    assert.strictEqual(layout(win), 'chat | meta:280 | content:413 | sidebar:80');
    pointer(win, sidebar, 'pointermove', {clientX: 10, pointerId: 4});
    pointer(win, sidebar, 'pointerup', {clientX: 10, pointerId: 4});
    assert.strictEqual(layout(win), 'chat | meta:280 | content:413 | sidebar:80');
    assert.strictEqual(stored(win, ORDER_KEY), 'chat,meta,content,sidebar');
    // Escape with no drag in progress is not the layout's key.
    assert.ok(!key(win, sidebar, 'Escape').defaultPrevented);

    // So does a pointer the browser takes away.
    pointer(win, sidebar, 'pointerdown', {clientX: 1300, pointerId: 5});
    pointer(win, sidebar, 'pointermove', {clientX: 10, pointerId: 5});
    pointer(win, sidebar, 'pointercancel', {pointerId: 5});
    assert.strictEqual(layout(win), 'chat | meta:280 | content:413 | sidebar:80');
    assert.strictEqual(stored(win, ORDER_KEY), 'chat,meta,content,sidebar');

    // A press let go where it was made moves nothing and says nothing;
    // a press of another button takes hold of nothing.
    const said = announced(win);
    drag(win, sidebar, 1300, 1300);
    assert.strictEqual(announced(win), said);
    pointer(win, sidebar, 'pointerdown', {clientX: 1300, pointerId: 6, button: 2});
    assert.ok(!sidebar.classList.contains('dragging'));
    assert.strictEqual(layout(win), 'chat | meta:280 | content:413 | sidebar:80');

    // A double click on any grip restores the first order.
    dblclick(win, grip(win, 'chat'));
    assert.strictEqual(layout(win), 'sidebar:80 | chat | content:413 | meta:280');
    assert.strictEqual(stored(win, ORDER_KEY), 'sidebar,chat,content,meta');
    // The moves stored no width: the content pane's is still the
    // page's to work out.
    assert.strictEqual(stored(win, 'kiss-content-w'), null);
  });

  await test('a pane that leaves the screen ends the drag of its handle or of its grip', () => {
    const {win, fireChange} = makePanePage();
    const body = win.document.body;
    openFile(win);

    // The content pane's last tab closes while the pointer is down on
    // the pane's handle (an agent closes the browser it showed): the
    // drag ends with the width it reached, and the pointer sizes
    // nothing after that.
    const edge = handle(win, 'content');
    pointer(win, edge, 'pointerdown', {clientX: 699, pointerId: 11});
    pointer(win, edge, 'pointermove', {clientX: 659, pointerId: 11});
    assert.strictEqual(layout(win), 'sidebar:280 | chat | content:453 | meta:280');
    closeFile(win);
    assert.ok(!body.classList.contains('sidebar-resizing'));
    assert.strictEqual(stored(win, 'kiss-content-w'), '453');
    pointer(win, edge, 'pointermove', {clientX: 500, pointerId: 11});
    pointer(win, edge, 'pointerup', {clientX: 500, pointerId: 11});
    assert.strictEqual(layout(win), 'sidebar:280 | chat | meta:280');
    assert.strictEqual(stored(win, 'kiss-sidebar-w'), null);
    openFile(win);
    assert.strictEqual(layout(win), 'sidebar:280 | chat | content:453 | meta:280');

    // Under its grip the drag is given up: the panes have the order
    // they had, and nothing is said of a pane that is gone.
    const top = grip(win, 'content');
    pointer(win, top, 'pointerdown', {clientX: 900, pointerId: 12});
    pointer(win, top, 'pointermove', {clientX: 400, pointerId: 12});
    assert.strictEqual(layout(win), 'sidebar:280 | content:453 | chat | meta:280');
    closeFile(win);
    assert.ok(!top.classList.contains('dragging'));
    assert.ok(!body.classList.contains('pane-moving'));
    pointer(win, top, 'pointermove', {clientX: 100, pointerId: 12});
    pointer(win, top, 'pointerup', {clientX: 100, pointerId: 12});
    assert.strictEqual(layout(win), 'sidebar:280 | chat | meta:280');
    assert.strictEqual(stored(win, ORDER_KEY), null);
    assert.strictEqual(announced(win), '');
    openFile(win);
    assert.strictEqual(layout(win), 'sidebar:280 | chat | content:453 | meta:280');

    // A window that leaves the desktop layout takes every pane off the
    // grid: a handle held then writes nothing on #app.
    const side = handle(win, 'sidebar');
    pointer(win, side, 'pointerdown', {clientX: 282, pointerId: 13});
    fireChange(false);
    assert.ok(!body.classList.contains('sidebar-resizing'));
    pointer(win, side, 'pointermove', {clientX: 322, pointerId: 13});
    assert.strictEqual(byId(win, 'app').style.getPropertyValue('grid-template-columns'), '');
    // Nor does a grip held then, whose pane had passed its neighbour:
    // the drag is given up, and the window wide again has the panes
    // in the order they had.
    fireChange(true);
    pointer(win, top, 'pointerdown', {clientX: 900, pointerId: 14});
    pointer(win, top, 'pointermove', {clientX: 400, pointerId: 14});
    assert.strictEqual(layout(win), 'sidebar:280 | content:453 | chat | meta:280');
    fireChange(false);
    assert.ok(!body.classList.contains('pane-moving'));
    assert.strictEqual(byId(win, 'app').style.getPropertyValue('grid-template-columns'), '');
    fireChange(true);
    assert.strictEqual(layout(win), 'sidebar:280 | chat | content:453 | meta:280');
  });

  await test("the order and the widths are the user's across reloads; a store that makes no sense is ignored", () => {
    const kept = makePanePage({
      stored: {
        [ORDER_KEY]: 'meta,content,chat,sidebar',
        'kiss-sidebar-w': '300',
        'kiss-content-w': '350',
        'kiss-meta-w': 'wide',
      },
    }).win;
    assert.strictEqual(layout(kept), 'meta:280 | chat | sidebar:300');
    openFile(kept);
    assert.strictEqual(layout(kept), 'meta:280 | content:350 | chat | sidebar:300');
    // Both handles left of the chat follow their panes.
    assert.deepStrictEqual(
      ['meta', 'content', 'sidebar'].map(name =>
        handle(kept, name).classList.contains('pane-handle-after'),
      ),
      [true, true, false],
    );
    // The content pane, first in the order and closed, is no place to
    // move to: the side panel is already the first pane on screen.
    const first = makePanePage({
      stored: {[ORDER_KEY]: 'content,meta,chat,sidebar'},
    }).win;
    key(first, grip(first, 'meta'), 'ArrowLeft');
    assert.strictEqual(layout(first), 'meta:280 | chat | sidebar:280');
    assert.strictEqual(announced(first), '');
    key(first, grip(first, 'meta'), 'ArrowRight');
    assert.strictEqual(layout(first), 'chat | meta:280 | sidebar:280');
    assert.strictEqual(stored(first, ORDER_KEY), 'content,chat,meta,sidebar');

    for (const order of ['chat,meta', 'chat,chat,meta,sidebar', 'a,b,c,d']) {
      const {win} = makePanePage({stored: {[ORDER_KEY]: order}});
      assert.strictEqual(layout(win), 'sidebar:280 | chat | meta:280', order);
    }
  });

  await test('a page that can store nothing, or capture no pointer, still moves and sizes its panes', () => {
    // An opaque origin: localStorage throws on every use.
    const {win} = makePanePage({url: null, capture: false});
    assert.strictEqual(layout(win), 'sidebar:280 | chat | meta:280');
    drag(win, handle(win, 'sidebar'), 282, 302);
    assert.strictEqual(layout(win), 'sidebar:300 | chat | meta:280');
    drag(win, grip(win, 'meta'), 1260, 100);
    assert.strictEqual(layout(win), 'meta:280 | sidebar:300 | chat');
    key(win, grip(win, 'meta'), 'ArrowRight');
    assert.strictEqual(layout(win), 'sidebar:300 | meta:280 | chat');
  });

  await test('off the desktop layout #app keeps its stylesheet layout', () => {
    const {win, fireChange} = makePanePage();
    const style = byId(win, 'app').style;
    const written = () =>
      ['grid-template-columns', 'grid-template-areas', '--sidebar-w', '--meta-w'].map(
        name => style.getPropertyValue(name) !== '',
      );
    assert.deepStrictEqual(written(), [true, true, true, true]);
    // The window narrows under 900px: the panes are drawers and screens.
    fireChange(false);
    assert.deepStrictEqual(written(), [false, false, false, false]);
    setWindowWidth(win, 700);
    assert.deepStrictEqual(written(), [false, false, false, false]);
    setWindowWidth(win, 1400);
    fireChange(true);
    assert.strictEqual(layout(win), 'sidebar:280 | chat | meta:280');

    const phone = makePanePage({desktop: false, width: 400}).win;
    assert.strictEqual(byId(phone, 'app').style.getPropertyValue('grid-template-columns'), '');
  });

  // The pages' timers would keep the process alive.
  closeWindows();
  report('paneLayout');
}

main();
