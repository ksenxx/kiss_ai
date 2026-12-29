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
//   * the strip along the top of the window (#top-strip, the
//     area `top`) has the grid's first row, over every pane and
//     handle;
//   * the chat takes the room the others leave; when the window is too
//     narrow the others give room back, the widest first, down to
//     their minimums;
//   * a handle, dragged or moved with the arrow keys, moves only the
//     boundary under it, and a double click gives its pane the share
//     of the window back;
//   * a dragged handle writes the grid once per animation frame, for
//     the pointer's last place, and at once when it is let go; each
//     side panel's width is written on the panel, not on the grid;
//   * a handle is told its pane's width when that changes, and how far
//     it can go when that changes: at once after a key's step, and
//     when the dragged handle is let go after a drag;
//   * a grip, dragged or moved with the arrow keys, moves its pane
//     among the others; Escape or a lost pointer gives a drag up, and
//     a double click restores the first order; every pane keeps the
//     width it has through each of them;
//   * the order and the widths are the user's across reloads;
//   * the "_" of the side panel collapses it to the Apps icon of the
//     top strip, which brings it back: the content pane has the
//     panel's column meanwhile, the chat while no content tab is open,
//     and the choice is the user's across reloads;
//   * the side panel stays beside the content pane that fills the
//     window (media/panelExpand.js), at the window's end on its side
//     of the pane, and collapses and comes back there; a panel that
//     takes the window or gives it back ends a drag that is held;
//   * off the desktop layout #app keeps its stylesheet layout.
//
// jsdom lays nothing out: the widths are the ones the page works out
// from the window's width.  That the panes really are disjoint boxes
// in a browser is shown by src/kiss/tests/webapp/test_pane_layout.py.

'use strict';

const assert = require('assert');
const {
  makePage,
  send,
  click,
  byId,
  openChat,
  stubDesktop,
  queueRaf,
} = require('./simplify2_harness');
const {pointer, drag} = require('./panel_resize_helpers');
const {makeRunner} = require('./ui_antipattern_harness');

// Every page made; the runner closes them as each test ends.
const windows = [];

const ORDER_KEY = 'kiss-pane-order';
const COLLAPSED_KEY = 'kiss-meta-collapsed';

/**
 * A remote page in a window `width` px wide.  `stored` is what
 * localStorage holds before the page loads; `url: null` opens an
 * opaque origin, whose localStorage throws; `capture: false` leaves
 * jsdom without pointer capture, as for a press made by a script;
 * `extraScripts` names further scripts of the page (panelExpand.js).
 * The page's animation frames wait for `raf.run()` (queueRaf).
 */
function makePanePage(opts) {
  const {
    width = 1400,
    desktop = true,
    stored = {},
    url = 'https://localhost/',
    capture = true,
    extraScripts = [],
  } = opts || {};
  let stubs;
  let raf;
  const page = makePage({
    bodyClass: 'remote-chat',
    url,
    extraScripts,
    sourceUrl: 'panelayout-main.js',
    beforeScripts: win => {
      win.innerWidth = width;
      for (const [key, value] of Object.entries(stored))
        win.localStorage.setItem(key, value);
      stubs = stubDesktop(win, desktop);
      raf = queueRaf(win);
      if (!capture) delete win.Element.prototype.setPointerCapture;
    },
  });
  windows.push(page.win);
  return Object.assign(page, stubs, {raf});
}

/**
 * A desktop page whose panels can fill the window
 * (media/panelExpand.js), with a chat and a file of it open beside
 * the chat; `stored` is what localStorage holds before the page loads.
 */
function makeExpandPage(stored) {
  const page = makePanePage({extraScripts: ['panelExpand.js'], stored});
  send(page.win, {type: 'daemonStatus', connected: true});
  openChat(page.win);
  openFile(page.win);
  return page;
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
  return areaRows(win)[1]
    .map((area, i) => {
      if (area[0] === 'h') {
        assert.strictEqual(columns[i], '5px', area + ' is 5px wide');
        return '|';
      }
      assert.strictEqual(area[0], 'g', 'the row under the strip holds the grips');
      const name = area.slice(1);
      return columns[i] === 'rest' ? name : name + ':' + parseInt(columns[i], 10);
    })
    .join(' ');
}

function handle(win, name) {
  return win.document.querySelector('.pane-handle[data-pane="' + name + '"]');
}

/** The value of `property` as the page wrote it on the element `id` ('' if it did not). */
function inlineStyle(win, id, property) {
  return byId(win, id).style.getPropertyValue(property);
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

const {test, report} = makeRunner({windows});

async function main() {
  await test('the panes stand side by side, the content pane only while a tab is open', () => {
    const {win} = makePanePage();
    // A side panel takes a fifth of the window, the chat the rest.
    // Each side panel is told its width itself: a width written on
    // the grid would be handed down to every element of the page.
    assert.strictEqual(layout(win), 'sidebar:280 | chat | meta:280');
    assert.strictEqual(inlineStyle(win, 'sidebar', '--sidebar-w'), '280px');
    assert.strictEqual(inlineStyle(win, 'meta-panel', '--meta-w'), '280px');
    assert.strictEqual(inlineStyle(win, 'app', '--sidebar-w'), '');
    assert.strictEqual(inlineStyle(win, 'app', '--meta-w'), '');
    // The strip along the top of the window has the first row, over
    // the three panes and the two handles.
    assert.deepStrictEqual(areaRows(win)[0], Array(5).fill('top'));

    // The content pane takes half of what the side panels leave.  Its
    // row of tabs stands beside the chat's (`strip`), and the strip
    // along the top of the window runs over its column and its handle
    // too.
    openFile(win);
    assert.strictEqual(layout(win), 'sidebar:280 | chat | content:413 | meta:280');
    const side = ['sidebar', 'hsidebar'];
    const rest = ['hcontent', 'content', 'hmeta', 'meta'];
    assert.deepStrictEqual(areaRows(win), [
      Array(7).fill('top'),
      ['gsidebar', 'hsidebar', 'gchat', 'hcontent', 'gcontent', 'hmeta', 'gmeta'],
      [...side, 'strip', 'hcontent', 'ctabs', 'hmeta', 'meta'],
      [...side, 'panels', ...rest],
      [...side, 'settings', ...rest],
      [...side, 'chat', ...rest],
      [...side, 'sheet', ...rest],
      [...side, 'composer', ...rest],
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

    // A chat that rests at its end, where its reader scrolled it, is
    // put back there when the window changes: the browser lays the
    // wider window out in the columns of the one before first, where
    // the transcript may fit, and scrolls the chat to its top.
    const out = byId(win, 'output');
    Object.defineProperty(out, 'clientHeight', {value: 500, configurable: true});
    Object.defineProperty(out, 'scrollHeight', {value: 2000, configurable: true});
    out.scrollTop = 1500;
    out.dispatchEvent(new win.Event('scroll'));
    out.scrollTop = 0;
    setWindowWidth(win, 1600);
    assert.strictEqual(out.scrollTop, 1500);
    // A chat with no box (the app is hidden) is left where it is.
    Object.defineProperty(out, 'clientHeight', {value: 0, configurable: true});
    Object.defineProperty(out, 'scrollHeight', {value: 0, configurable: true});
    out.scrollTop = 7;
    setWindowWidth(win, 1400);
    assert.strictEqual(out.scrollTop, 7);
  });

  await test('a handle moves only the boundary under it, as far as its neighbour has room', () => {
    const {win, captured, raf} = makePanePage();
    const body = win.document.body;
    openFile(win);

    // What is written on the handles from here on, as `pane attribute`.
    const told = new win.MutationObserver(() => {});
    for (const name of ['sidebar', 'content', 'meta']) {
      told.observe(handle(win, name), {
        attributeFilter: ['aria-valuemin', 'aria-valuenow', 'aria-valuemax'],
      });
    }
    const tellings = () =>
      told
        .takeRecords()
        .map(record => record.target.dataset.pane + ' ' + record.attributeName);

    // The Chats panel's handle: the panel takes the room from the
    // chat, in the frame that follows the pointer's move.
    const sidebar = handle(win, 'sidebar');
    pointer(win, sidebar, 'pointerdown', {clientX: 282, pointerId: 7});
    assert.ok(body.classList.contains('sidebar-resizing'));
    assert.deepStrictEqual(captured, [7], 'the handle keeps the pointer');
    pointer(win, sidebar, 'pointermove', {clientX: 322, pointerId: 7});
    assert.strictEqual(layout(win), 'sidebar:280 | chat | content:413 | meta:280');
    raf.run();
    assert.strictEqual(layout(win), 'sidebar:320 | chat | content:413 | meta:280');
    assert.strictEqual(inlineStyle(win, 'sidebar', '--sidebar-w'), '320px');
    // The frame tells the handle its pane's width, and nothing else.
    assert.deepStrictEqual(tellings(), ['sidebar aria-valuenow']);
    // However many moves a frame brings, it writes the grid once, for
    // the last of them ... and no more than the chat can give.
    pointer(win, sidebar, 'pointermove', {clientX: 300, pointerId: 7});
    pointer(win, sidebar, 'pointermove', {clientX: 400, pointerId: 7});
    pointer(win, sidebar, 'pointermove', {clientX: 500, pointerId: 7});
    assert.strictEqual(raf.frames.length, 1, 'one frame for the three moves');
    assert.strictEqual(layout(win), 'sidebar:320 | chat | content:413 | meta:280');
    raf.run();
    assert.strictEqual(layout(win), 'sidebar:332 | chat | content:413 | meta:280');
    assert.strictEqual(stored(win, 'kiss-sidebar-w'), null, 'kept when let go');
    pointer(win, sidebar, 'pointerup', {clientX: 500, pointerId: 7});
    assert.ok(!body.classList.contains('sidebar-resizing'));
    // The handle let go, the content pane's handle is told that the
    // chat has no room left to give it; no other limit has changed.
    assert.deepStrictEqual(tellings(), [
      'sidebar aria-valuenow',
      'content aria-valuemax',
    ]);
    assert.deepStrictEqual(range(win, 'sidebar'), [10, 332, 332]);
    assert.deepStrictEqual(range(win, 'content'), [280, 413, 413]);
    assert.deepStrictEqual(range(win, 'meta'), [10, 280, 280 + 133]);
    assert.strictEqual(stored(win, 'kiss-sidebar-w'), '332');
    assert.strictEqual(stored(win, 'kiss-content-w'), null);
    assert.strictEqual(stored(win, 'kiss-meta-w'), null);

    // The side panel's handle stands between it and the content pane:
    // what one takes the other gives, and both widths are the user's.
    // A handle let go before the frame of its last move takes the
    // pointer's place at once, and that frame then finds nothing to do.
    const meta = handle(win, 'meta');
    drag(win, meta, 1117, 1067);
    assert.strictEqual(layout(win), 'sidebar:332 | chat | content:363 | meta:330');
    assert.strictEqual(inlineStyle(win, 'meta-panel', '--meta-w'), '330px');
    assert.strictEqual(stored(win, 'kiss-meta-w'), '330');
    assert.strictEqual(stored(win, 'kiss-content-w'), '363');
    assert.strictEqual(raf.frames.length, 1, 'the frame of the last move');
    raf.run();
    assert.strictEqual(layout(win), 'sidebar:332 | chat | content:363 | meta:330');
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
    assert.deepStrictEqual(range(win, 'content'), [280, 713, 713 + 202]);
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
    // of the chat and narrows one right of it.  Only that pane's width
    // is stored: what another window stored for the others stays.
    win.localStorage.setItem('kiss-meta-w', '333');
    assert.ok(key(win, sidebar, 'ArrowRight').defaultPrevented);
    assert.strictEqual(layout(win), 'sidebar:296 | chat | meta:280');
    // A key's step is no drag: both handles tell at once how far they
    // can go now that the chat has 16px less to give.
    assert.deepStrictEqual(range(win, 'sidebar'), [10, 296, 296 + 454]);
    assert.deepStrictEqual(range(win, 'meta'), [10, 280, 280 + 454]);
    assert.strictEqual(stored(win, 'kiss-sidebar-w'), '296');
    assert.strictEqual(stored(win, 'kiss-meta-w'), '333');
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
    assert.strictEqual(stored(win, 'kiss-meta-w'), '280');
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
    // An arrow on a grip during the drag moves nothing and stores no
    // order that Escape could no longer give up.
    assert.ok(key(win, sidebar, 'ArrowRight').defaultPrevented);
    assert.strictEqual(layout(win), 'sidebar:80 | chat | meta:280 | content:413');
    assert.strictEqual(stored(win, ORDER_KEY), 'chat,meta,content,sidebar');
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

  await test('the first pointer pressed owns the drag; a lost pointer ends it', () => {
    const {win, raf} = makePanePage();
    const body = win.document.body;
    // A second finger on another handle neither sizes its pane nor
    // ends the first finger's drag: the frame after its move finds
    // nothing to size, the frame after the first finger's sizes.
    const sidebar = handle(win, 'sidebar');
    const meta = handle(win, 'meta');
    win.localStorage.setItem('kiss-content-w', '500');
    pointer(win, sidebar, 'pointerdown', {clientX: 282, pointerId: 1});
    pointer(win, meta, 'pointerdown', {clientX: 1117, pointerId: 2});
    pointer(win, meta, 'pointermove', {clientX: 900, pointerId: 2});
    raf.run();
    assert.strictEqual(layout(win), 'sidebar:280 | chat | meta:280');
    pointer(win, sidebar, 'pointermove', {clientX: 322, pointerId: 1});
    raf.run();
    assert.strictEqual(layout(win), 'sidebar:320 | chat | meta:280');
    pointer(win, meta, 'pointerup', {clientX: 900, pointerId: 2});
    assert.ok(body.classList.contains('sidebar-resizing'));
    pointer(win, sidebar, 'pointerup', {clientX: 322, pointerId: 1});
    assert.ok(!body.classList.contains('sidebar-resizing'));
    assert.strictEqual(stored(win, 'kiss-sidebar-w'), '320');
    assert.strictEqual(stored(win, 'kiss-meta-w'), null);
    assert.strictEqual(stored(win, 'kiss-content-w'), '500', "another window's");

    // Likewise for grips: only the grip pressed first is dragged.
    const chat = grip(win, 'chat');
    const side = grip(win, 'sidebar');
    pointer(win, chat, 'pointerdown', {clientX: 700, pointerId: 1});
    pointer(win, side, 'pointerdown', {clientX: 140, pointerId: 2});
    assert.ok(!side.classList.contains('dragging'));
    pointer(win, side, 'pointerup', {clientX: 140, pointerId: 2});
    assert.ok(chat.classList.contains('dragging'));
    pointer(win, chat, 'pointerup', {clientX: 700, pointerId: 1});
    assert.ok(!chat.classList.contains('dragging'));
    assert.ok(!body.classList.contains('pane-moving'));

    // The browser taking the pointer away ends a handle's drag with the
    // width reached, and gives a grip's up.
    pointer(win, sidebar, 'pointerdown', {clientX: 322, pointerId: 3});
    pointer(win, sidebar, 'pointermove', {clientX: 302, pointerId: 3});
    pointer(win, sidebar, 'lostpointercapture', {pointerId: 3});
    assert.ok(!body.classList.contains('sidebar-resizing'));
    assert.strictEqual(stored(win, 'kiss-sidebar-w'), '300');
    pointer(win, side, 'pointerdown', {clientX: 140, pointerId: 4});
    pointer(win, side, 'pointermove', {clientX: 1390, pointerId: 4});
    assert.strictEqual(layout(win), 'chat | meta:280 | sidebar:300');
    pointer(win, side, 'lostpointercapture', {pointerId: 4});
    assert.ok(!side.classList.contains('dragging'));
    assert.strictEqual(layout(win), 'sidebar:300 | chat | meta:280');
    assert.strictEqual(stored(win, ORDER_KEY), null);

    // A move that leaves the boundary where it was stores nothing: the
    // width another window stored stays.
    win.localStorage.setItem('kiss-sidebar-w', '310');
    pointer(win, sidebar, 'pointerdown', {clientX: 302, pointerId: 5});
    pointer(win, sidebar, 'pointermove', {clientX: 302, pointerId: 5});
    pointer(win, sidebar, 'pointerup', {clientX: 302, pointerId: 5});
    assert.strictEqual(stored(win, 'kiss-sidebar-w'), '310');

    // A double click of another pointer while a drag owns the panes
    // gives no width back and resets no order.
    pointer(win, sidebar, 'pointerdown', {clientX: 302, pointerId: 6});
    dblclick(win, sidebar);
    dblclick(win, chat);
    pointer(win, sidebar, 'pointerup', {clientX: 302, pointerId: 6});
    pointer(win, chat, 'pointerdown', {clientX: 700, pointerId: 7});
    dblclick(win, sidebar);
    dblclick(win, side);
    pointer(win, chat, 'pointerup', {clientX: 700, pointerId: 7});
    assert.strictEqual(layout(win), 'sidebar:300 | chat | meta:280');
    assert.strictEqual(stored(win, 'kiss-sidebar-w'), '310');
    assert.strictEqual(stored(win, ORDER_KEY), null);
  });

  await test('a pane that leaves the screen ends the drag of its handle or of its grip', () => {
    const {win, fireChange, raf} = makePanePage();
    const body = win.document.body;
    openFile(win);

    // The content pane's last tab closes while the pointer is down on
    // the pane's handle (an agent closes the browser it showed): the
    // drag ends with the width it reached on screen (a move whose
    // frame had not come is dropped: the pane has no column to size),
    // and the pointer sizes nothing after that.
    const edge = handle(win, 'content');
    pointer(win, edge, 'pointerdown', {clientX: 699, pointerId: 11});
    pointer(win, edge, 'pointermove', {clientX: 659, pointerId: 11});
    raf.run();
    assert.strictEqual(layout(win), 'sidebar:280 | chat | content:453 | meta:280');
    pointer(win, edge, 'pointermove', {clientX: 600, pointerId: 11});
    closeFile(win);
    assert.ok(!body.classList.contains('sidebar-resizing'));
    assert.strictEqual(stored(win, 'kiss-content-w'), '453');
    // The drag over, the handles left say how far they can go.
    assert.deepStrictEqual(range(win, 'sidebar'), [10, 280, 280 + 470]);
    raf.run();
    pointer(win, edge, 'pointermove', {clientX: 500, pointerId: 11});
    pointer(win, edge, 'pointerup', {clientX: 500, pointerId: 11});
    assert.strictEqual(raf.frames.length, 0, 'no drag, no frame');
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
    // grid: a handle held then writes nothing on #app, neither for a
    // move made before the window narrowed nor for one made after.
    const side = handle(win, 'sidebar');
    pointer(win, side, 'pointerdown', {clientX: 282, pointerId: 13});
    pointer(win, side, 'pointermove', {clientX: 302, pointerId: 13});
    fireChange(false);
    assert.ok(!body.classList.contains('sidebar-resizing'));
    pointer(win, side, 'pointermove', {clientX: 322, pointerId: 13});
    raf.run();
    assert.strictEqual(byId(win, 'app').style.getPropertyValue('grid-template-columns'), '');
    assert.strictEqual(inlineStyle(win, 'sidebar', '--sidebar-w'), '');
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

  await test('the "_" collapses the side panel to the Apps icon, which brings it back: the content pane has its column, the chat while no tab is open', () => {
    const {win} = makePanePage();
    const body = win.document.body;
    const collapse = byId(win, 'meta-collapse-btn');
    const apps = byId(win, 'meta-apps-btn');
    assert.ok(!body.classList.contains('meta-collapsed'));
    // No content tab is open: the chat has the panel's column and its
    // handle's, and the strip runs over the two panes that are left.
    click(win, collapse);
    assert.ok(body.classList.contains('meta-collapsed'));
    assert.strictEqual(layout(win), 'sidebar:280 | chat');
    assert.deepStrictEqual(areaRows(win)[0], Array(3).fill('top'));
    assert.strictEqual(stored(win, COLLAPSED_KEY), '1');
    // The keyboard is on the button that undoes the press.
    assert.strictEqual(win.document.activeElement, apps);
    // A content tab opened now has the panel's column and its
    // handle's, 285px, on top of the 413px it has beside the panel:
    // the chat is as wide as it is with the panel on screen, and gives
    // the pane's handle the same 52px.
    openFile(win);
    assert.strictEqual(layout(win), 'sidebar:280 | chat | content:698');
    assert.deepStrictEqual(range(win, 'content'), [280, 698, 698 + 52]);
    click(win, apps);
    assert.ok(!body.classList.contains('meta-collapsed'));
    assert.strictEqual(layout(win), 'sidebar:280 | chat | content:413 | meta:280');
    assert.strictEqual(stored(win, COLLAPSED_KEY), null);
    assert.strictEqual(win.document.activeElement, collapse);
    // With a tab open the content pane takes the room at once, and
    // the chat has it when the last tab closes.
    click(win, collapse);
    assert.strictEqual(layout(win), 'sidebar:280 | chat | content:698');
    closeFile(win);
    assert.strictEqual(layout(win), 'sidebar:280 | chat');

    // A collapsed panel is no place to move to: it stays right behind
    // the pane before it, the chat here, and is there when it is back.
    const chat = grip(win, 'chat');
    key(win, chat, 'ArrowRight');
    assert.strictEqual(layout(win), 'sidebar:280 | chat');
    assert.strictEqual(announced(win), '');
    key(win, chat, 'ArrowLeft');
    assert.strictEqual(layout(win), 'chat | sidebar:280');
    assert.strictEqual(announced(win), 'Chat: place 1 of 2');
    assert.strictEqual(stored(win, ORDER_KEY), 'chat,content,meta,sidebar');
    click(win, apps);
    assert.strictEqual(layout(win), 'chat | meta:280 | sidebar:280');

    // A pane widened beside the collapsed panel may leave the panel
    // no room: the panel that comes back has its width, and the pane
    // gives back what the chat cannot.
    click(win, collapse);
    drag(win, handle(win, 'sidebar'), 1118, 498);
    assert.strictEqual(layout(win), 'chat | sidebar:900');
    click(win, apps);
    assert.strictEqual(layout(win), 'chat | meta:280 | sidebar:750');
  });

  await test("a width given to the content pane beside a collapsed side panel leaves the panel its column; the collapsed panel is the user's across reloads", () => {
    const {win} = makePanePage();
    const collapse = byId(win, 'meta-collapse-btn');
    const apps = byId(win, 'meta-apps-btn');
    const content = handle(win, 'content');
    openFile(win);
    click(win, collapse);
    assert.strictEqual(layout(win), 'sidebar:280 | chat | content:698');
    // The handle is on the pane's left edge: the left arrow widens
    // the pane.  What is kept is its width beside the panel, without
    // the 285px the panel lends it.
    key(win, content, 'ArrowLeft');
    assert.strictEqual(layout(win), 'sidebar:280 | chat | content:714');
    assert.strictEqual(stored(win, 'kiss-content-w'), '429');
    click(win, apps);
    assert.strictEqual(layout(win), 'sidebar:280 | chat | content:429 | meta:280');
    click(win, collapse);
    assert.strictEqual(layout(win), 'sidebar:280 | chat | content:714');
    // A pane dragged narrower than the panel's column has less than
    // nothing beside the panel: it keeps its least width there, and
    // is as narrow again once the panel is collapsed.
    drag(win, content, 400, 834);
    assert.strictEqual(layout(win), 'sidebar:280 | chat | content:280');
    assert.strictEqual(stored(win, 'kiss-content-w'), '-5');
    click(win, apps);
    assert.strictEqual(layout(win), 'sidebar:280 | chat | content:280 | meta:280');
    click(win, collapse);
    assert.strictEqual(layout(win), 'sidebar:280 | chat | content:280');

    // A reloaded page finds the panel collapsed: no column, and no
    // width written on a panel that has no box.
    const reloaded = makePanePage({
      stored: {[COLLAPSED_KEY]: '1', 'kiss-content-w': '-5'},
    });
    const kept = reloaded.win;
    assert.ok(kept.document.body.classList.contains('meta-collapsed'));
    assert.strictEqual(layout(kept), 'sidebar:280 | chat');
    assert.strictEqual(inlineStyle(kept, 'meta-panel', '--meta-w'), '');
    openFile(kept);
    assert.strictEqual(layout(kept), 'sidebar:280 | chat | content:280');
    // A double click gives the pane its share back, with the loan.
    dblclick(kept, handle(kept, 'content'));
    assert.strictEqual(layout(kept), 'sidebar:280 | chat | content:698');
    assert.strictEqual(stored(kept, 'kiss-content-w'), null);
    // The window narrows under 900px, where the panel is a drawer as
    // ever; the wide window finds it collapsed again.
    reloaded.fireChange(false);
    assert.strictEqual(inlineStyle(kept, 'app', 'grid-template-columns'), '');
    reloaded.fireChange(true);
    assert.strictEqual(layout(kept), 'sidebar:280 | chat | content:698');
    // The Apps icon brings the panel back, its width written on it.
    click(kept, byId(kept, 'meta-apps-btn'));
    assert.strictEqual(stored(kept, COLLAPSED_KEY), null);
    assert.strictEqual(layout(kept), 'sidebar:280 | chat | content:413 | meta:280');
    assert.strictEqual(inlineStyle(kept, 'meta-panel', '--meta-w'), '280px');

    // A window too narrow for what its panes ask for (1100px) gives
    // each side panel 201px of the 220px it wants.  The collapsed
    // panel lends the column it had and its handle's, 206px: the chat
    // and the history panel are as wide as they were, and a width
    // given by hand is kept without that loan.  A press on the Apps
    // icon or on the "_" moves the panel's column and its handle's
    // and no other: every pane keeps the width it has, where a fit
    // from the preferences, as the window's next size makes, gives
    // each side panel 209px.
    const narrow = makePanePage({width: 1100}).win;
    openFile(narrow);
    assert.strictEqual(layout(narrow), 'sidebar:201 | chat | content:323 | meta:201');
    click(narrow, byId(narrow, 'meta-collapse-btn'));
    assert.strictEqual(layout(narrow), 'sidebar:201 | chat | content:529');
    key(narrow, handle(narrow, 'content'), 'ArrowRight');
    assert.strictEqual(layout(narrow), 'sidebar:201 | chat | content:513');
    assert.strictEqual(stored(narrow, 'kiss-content-w'), '307');
    click(narrow, byId(narrow, 'meta-apps-btn'));
    assert.strictEqual(layout(narrow), 'sidebar:201 | chat | content:307 | meta:201');
    click(narrow, byId(narrow, 'meta-collapse-btn'));
    assert.strictEqual(layout(narrow), 'sidebar:201 | chat | content:513');
    setWindowWidth(narrow, 1100);
    assert.strictEqual(layout(narrow), 'sidebar:209 | chat | content:521');
    // The same for a tab opened beside a panel that is collapsed.
    const late = makePanePage({width: 1100, stored: {[COLLAPSED_KEY]: '1'}}).win;
    openFile(late);
    assert.strictEqual(layout(late), 'sidebar:201 | chat | content:529');
    // The panes are fitted as beside the open panel, the collapsed
    // one at its place among them: of two side panels that tie for
    // the last px of a 900px window, each has the px it has there.
    const tied = makePanePage({
      width: 900,
      stored: {[ORDER_KEY]: 'meta,sidebar,chat,content', [COLLAPSED_KEY]: '1'},
    }).win;
    openFile(tied);
    assert.strictEqual(layout(tied), 'sidebar:123 | chat | content:407');
    click(tied, byId(tied, 'meta-apps-btn'));
    assert.strictEqual(layout(tied), 'meta:122 | sidebar:123 | chat | content:280');
  });

  await test('the side panel stays beside the content pane that fills the window: the "_" collapses it there and the Apps icon brings it back', () => {
    const {win} = makeExpandPage();
    const pane = byId(win, 'content-pane');
    const chat = byId(win, 'app');
    const collapse = byId(win, 'meta-collapse-btn');
    const apps = byId(win, 'meta-apps-btn');
    // The panel is the last pane: its column and its handle's are the
    // ones the pane leaves (remote-codex.css), and no column moves.
    click(win, pane.querySelector('#content-tab-bar .kiss-expand-btn'));
    assert.strictEqual(win.PanelExpand.expanded(), pane);
    assert.strictEqual(layout(win), 'sidebar:280 | chat | content:413 | meta:280');
    // Collapsed there, the panel lends its column as ever and the pane
    // keeps the window; so it does when the Apps icon, which the strip
    // over the pane shows, brings the panel back.
    click(win, collapse);
    assert.strictEqual(win.PanelExpand.expanded(), pane);
    assert.strictEqual(layout(win), 'sidebar:280 | chat | content:698');
    assert.strictEqual(win.document.activeElement, apps);
    click(win, apps);
    assert.strictEqual(win.PanelExpand.expanded(), pane);
    assert.strictEqual(layout(win), 'sidebar:280 | chat | content:413 | meta:280');
    assert.strictEqual(win.document.activeElement, collapse);
    // The panel's handle, on its edge that faces the pane, sizes it
    // there: the left arrow widens the panel.
    key(win, handle(win, 'meta'), 'ArrowLeft');
    assert.strictEqual(layout(win), 'sidebar:280 | chat | content:397 | meta:296');

    // Any other panel that fills the window gives it back at a press
    // on the icon: the side panel would stand under it.
    click(win, collapse);
    win.PanelExpand.expand(chat);
    assert.strictEqual(win.PanelExpand.expanded(), chat);
    click(win, apps);
    assert.strictEqual(win.PanelExpand.expanded(), null);
    assert.strictEqual(layout(win), 'sidebar:280 | chat | content:397 | meta:296');
  });

  await test("beside the content pane that fills the window the side panel is at the window's end on its side of the pane", () => {
    // The panel stands left of the pane, between two others: it is
    // the first pane meanwhile, its handle on its right edge, and
    // back in its place when the pane gives the window back.
    const left = makeExpandPage({[ORDER_KEY]: 'sidebar,meta,chat,content'}).win;
    const leftPane = byId(left, 'content-pane');
    assert.strictEqual(layout(left), 'sidebar:280 | meta:280 | chat | content:413');
    left.PanelExpand.expand(leftPane);
    assert.strictEqual(layout(left), 'meta:280 | sidebar:280 | chat | content:413');
    assert.ok(handle(left, 'meta').classList.contains('pane-handle-after'));
    // A panel that is collapsed has no column there either.
    click(left, byId(left, 'meta-collapse-btn'));
    assert.strictEqual(layout(left), 'sidebar:280 | chat | content:698');
    click(left, byId(left, 'meta-apps-btn'));
    assert.strictEqual(layout(left), 'meta:280 | sidebar:280 | chat | content:413');
    // The pane that fills the window is what stands across the
    // panel's handle: it gives the room the panel takes, as far as it
    // has any, and not the Chats panel, whose column is the next.
    key(left, handle(left, 'meta'), 'ArrowRight');
    assert.strictEqual(layout(left), 'meta:296 | sidebar:280 | chat | content:397');
    assert.strictEqual(handle(left, 'meta').getAttribute('aria-valuemax'), '413');
    left.PanelExpand.close();
    assert.strictEqual(layout(left), 'sidebar:280 | meta:296 | chat | content:397');

    // Right of the pane it is the last one, its handle on its left
    // edge, though it stands left of the chat among the panes.
    const right = makeExpandPage({[ORDER_KEY]: 'content,meta,chat,sidebar'}).win;
    const rightPane = byId(right, 'content-pane');
    assert.strictEqual(layout(right), 'content:413 | meta:280 | chat | sidebar:280');
    assert.ok(handle(right, 'meta').classList.contains('pane-handle-after'));
    right.PanelExpand.expand(rightPane);
    assert.strictEqual(layout(right), 'content:413 | chat | sidebar:280 | meta:280');
    assert.ok(!handle(right, 'meta').classList.contains('pane-handle-after'));
    right.PanelExpand.close();
    assert.strictEqual(layout(right), 'content:413 | meta:280 | chat | sidebar:280');
  });

  await test('a panel that takes the window or gives it back ends the drag of a handle or of a grip; off the desktop layout it writes no grid', () => {
    const {win, raf, fireChange} = makeExpandPage();
    const body = win.document.body;
    const pane = byId(win, 'content-pane');
    // The pane takes the window while a grip is held, whose pane had
    // passed its neighbour (the Meetings tab is given the window back
    // when a call ends): the move is given up.
    const top = grip(win, 'chat');
    pointer(win, top, 'pointerdown', {clientX: 500, pointerId: 22});
    pointer(win, top, 'pointermove', {clientX: 100, pointerId: 22});
    assert.strictEqual(layout(win), 'chat | sidebar:280 | content:413 | meta:280');
    win.PanelExpand.expand(pane);
    assert.ok(!top.classList.contains('dragging'));
    assert.ok(!body.classList.contains('pane-moving'));
    assert.strictEqual(layout(win), 'sidebar:280 | chat | content:413 | meta:280');
    assert.strictEqual(stored(win, ORDER_KEY), null);

    // The pane gives the window back (Escape) while the pointer is
    // down on the side panel's handle beside it: the drag ends with
    // the widths it reached, and the pointer sizes nothing after that.
    const edge = handle(win, 'meta');
    pointer(win, edge, 'pointerdown', {clientX: 1118, pointerId: 21});
    pointer(win, edge, 'pointermove', {clientX: 1098, pointerId: 21});
    raf.run();
    assert.strictEqual(layout(win), 'sidebar:280 | chat | content:393 | meta:300');
    win.PanelExpand.close();
    assert.ok(!body.classList.contains('sidebar-resizing'));
    assert.strictEqual(stored(win, 'kiss-meta-w'), '300');
    pointer(win, edge, 'pointermove', {clientX: 1000, pointerId: 21});
    pointer(win, edge, 'pointerup', {clientX: 1000, pointerId: 21});
    assert.strictEqual(raf.frames.length, 0, 'no drag, no frame');
    assert.strictEqual(layout(win), 'sidebar:280 | chat | content:393 | meta:300');

    // Under 900px the panes are drawers and screens: the pane that
    // fills the window there writes nothing on #app.
    fireChange(false);
    win.PanelExpand.expand(pane);
    assert.strictEqual(win.PanelExpand.expanded(), pane);
    assert.strictEqual(inlineStyle(win, 'app', 'grid-template-columns'), '');
    win.PanelExpand.close();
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
    // So does the side panel collapse and come back.
    click(win, byId(win, 'meta-collapse-btn'));
    assert.strictEqual(layout(win), 'sidebar:300 | chat');
    click(win, byId(win, 'meta-apps-btn'));
    assert.strictEqual(layout(win), 'sidebar:300 | meta:280 | chat');
  });

  await test('off the desktop layout #app keeps its stylesheet layout', () => {
    const {win, fireChange} = makePanePage();
    const written = () =>
      [
        ['app', 'grid-template-columns'],
        ['app', 'grid-template-areas'],
        ['sidebar', '--sidebar-w'],
        ['meta-panel', '--meta-w'],
      ].map(([id, property]) => inlineStyle(win, id, property) !== '');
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

  report('paneLayout');
}

main();
