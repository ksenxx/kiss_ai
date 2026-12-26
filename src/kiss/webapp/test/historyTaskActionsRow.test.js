// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// End-to-end (jsdom) tests for the actions of a task panel inside the
// task-history panel.
//
// A task panel (``.sidebar-item.running-item`` inside ``#history-list``)
// has a title line (status mark, text and a "…" button) and a smaller
// line for the time and machine.  It has no fold button.  The
// favourite / pin / copy / delete buttons, the "... ago" label and the
// machine the task ran on are the lines of the menu that button opens
// (the panel's ``.sidebar-item-actions`` strip, a popover).
//
// jsdom has no Popover API, so the menu cannot be opened here: these
// tests cover what the page builds and what the menu's buttons do, and
// ``tests/webapp/test_history_row_menu.py`` covers the open menu in a
// real browser.
//
// The page is booted the way ``web_server.py`` serves ``chat.html``
// (``<body class="remote-chat">`` plus ``remote-codex.css``).

'use strict';

const assert = require('assert');
const {
  makePage: makeChatPage,
  loadRemoteCss,
  stubClipboard,
  ofType,
  plain,
} = require('./simplify2_harness');
const {
  loadHistory,
  makeSession,
  historyRow,
  rowByTitle,
  freezeClock,
} = require('./history_helpers');

const ICON_PX = 12;
// The page's clock, frozen: a time left reads the same however long
// the host takes between dating a fixture and rendering it.
const NOW = 1_700_000_000_000;

function makePage() {
  return makeChatPage({
    beforeScripts: win => {
      loadRemoteCss(win, true);
      freezeClock(win, NOW);
    },
  });
}

function px(value) {
  const n = parseFloat(String(value));
  return isNaN(n) ? 0 : n;
}

/** The class that names each child of *el*, in DOM order. */
function childKinds(el, kinds) {
  return Array.from(el.children).map(
    child =>
      kinds.find(kind => child.classList.contains(kind)) || child.tagName,
  );
}

// ---------------------------------------------------------------------------
// 1. The title ends in the "…" button above the subtitle; the other
//    buttons are the menu's.  (Tests 1-2 read and then click the same
//    rendered row, so they share one page.)
// ---------------------------------------------------------------------------

function testPanelHasSubtitleAndMenu(win) {
  const row = historyRow(win);
  assert.ok(row, 'history row rendered');
  const kinds = [
    'sidebar-item-completed',
    'sidebar-item-text',
    'sidebar-item-sub',
    'sidebar-item-more',
    'sidebar-item-actions',
  ];
  assert.deepStrictEqual(
    childKinds(row, kinds),
    kinds,
    'the panel holds its mark, title, subtitle, "…" button and menu',
  );
  const text = row.querySelector('.sidebar-item-text');
  const more = row.querySelector('.sidebar-item-more');
  const actions = row.querySelector('.sidebar-item-actions');

  // One line: the text takes the room the button leaves and is cut
  // with an ellipsis (it was clamped to three lines once).
  const textStyle = win.getComputedStyle(text);
  assert.ok(px(textStyle.flexGrow) >= 1, 'the task text fills its line');
  assert.notStrictEqual(
    textStyle.flexBasis,
    '100%',
    'the task text shares its line with the "…" button',
  );
  assert.deepStrictEqual(
    [textStyle.whiteSpace, textStyle.overflow, textStyle.textOverflow],
    ['nowrap', 'hidden', 'ellipsis'],
    'the task text keeps to one line, cut with an ellipsis',
  );
  assert.strictEqual(
    textStyle.getPropertyValue('-webkit-line-clamp'),
    '',
    'the task text is not clamped to several lines',
  );

  // The strip is the menu of the "…" button: a popover (closed, so not
  // displayed) that the button targets, both named for a screen reader.
  assert.strictEqual(more.tagName, 'BUTTON');
  assert.strictEqual(more.type, 'button');
  assert.strictEqual(more.getAttribute('aria-label'), 'Task actions');
  assert.strictEqual(more.popoverTargetElement, actions);
  assert.strictEqual(actions.getAttribute('popover'), 'auto');
  assert.strictEqual(actions.getAttribute('role'), 'group');
  assert.strictEqual(actions.getAttribute('aria-label'), 'Task actions');
  assert.strictEqual(
    win.getComputedStyle(actions).display,
    'none',
    'the menu is not part of the row until the "…" button opens it',
  );

  // The menu's lines, top to bottom: the buttons (the destructive one
  // last), then when the task was launched and on which machine.  Each
  // button carries the name its line shows (main.css draws it from the
  // aria-label).
  const lines = [
    'sidebar-item-favorite',
    'sidebar-item-pin',
    'sidebar-item-copy',
    'sidebar-item-delete',
    'sidebar-item-confirm',
    'sidebar-item-launched',
    'sidebar-item-machine',
  ];
  assert.deepStrictEqual(childKinds(actions, lines), lines);
  assert.deepStrictEqual(
    Array.from(actions.querySelectorAll(':scope > button')).map(btn =>
      btn.getAttribute('aria-label'),
    ),
    ['Favourite task', 'Pin task', 'Copy task to clipboard', 'Delete task'],
  );
  assert.match(
    actions.querySelector('.sidebar-item-launched').textContent,
    / ago$|^just now$/,
    'the menu says when the task was launched',
  );
  assert.strictEqual(
    actions.querySelector('.sidebar-item-machine').textContent,
    'this machine',
    'and where it ran: here, on a daemon that has not said its name yet',
  );
  // The delete line is drawn as the menu's other buttons are.
  const copyStyle = win.getComputedStyle(
    actions.querySelector('.sidebar-item-copy'),
  );
  const delStyle = win.getComputedStyle(
    actions.querySelector('.sidebar-item-delete'),
  );
  for (const prop of ['cursor', 'border-radius', 'background-image']) {
    assert.strictEqual(
      delStyle.getPropertyValue(prop),
      copyStyle.getPropertyValue(prop),
      `the delete button's ${prop} matches the other row buttons'`,
    );
  }
  assert.strictEqual(
    row.querySelector('.sidebar-item-sub').textContent,
    'done',
    'an imported row without a finish time does not invent one',
  );
  console.log('  ok - a task panel shows its subtitle and a "…" menu');
}

// ---------------------------------------------------------------------------
// 2. The menu's buttons act on the task, never on the row under them,
//    and rename themselves with their state.
// ---------------------------------------------------------------------------

function testMenuButtonsAct(win, posted) {
  const row = historyRow(win);
  const actions = row.querySelector('.sidebar-item-actions');
  const opened = () =>
    posted.filter(m => m.type === 'resumeSession' || m.type === 'openTab');
  const before = opened().length;

  const fav = actions.querySelector('.sidebar-item-favorite');
  fav.click();
  assert.ok(fav.classList.contains('favorited'), 'the star favourites');
  assert.strictEqual(fav.getAttribute('aria-label'), 'Unfavourite task');
  fav.click();
  assert.ok(!fav.classList.contains('favorited'), 'and unfavourites');
  assert.strictEqual(fav.getAttribute('aria-label'), 'Favourite task');
  assert.deepStrictEqual(
    plain(ofType(posted, 'setFavorite')),
    [
      {type: 'setFavorite', taskId: 'task-1', isFavorite: true},
      {type: 'setFavorite', taskId: 'task-1', isFavorite: false},
    ],
    'each press writes the star of the task to the daemon',
  );
  assert.strictEqual(opened().length, before, 'and opens nothing');

  // A click on a line that is no button (the age) does nothing either.
  actions
    .querySelector('.sidebar-item-launched')
    .dispatchEvent(new win.MouseEvent('click', {bubbles: true}));
  assert.strictEqual(
    opened().length,
    before,
    'nothing clicked in the menu opens the chat of the row',
  );

  // The copy button swaps in a check mark after a successful copy.
  const copy = actions.querySelector('.sidebar-item-copy');
  const clip = stubClipboard(win);
  copy.click();
  // The flash follows PanelCopy.copyText's promise chain: wait a macrotask.
  return new Promise(r => setTimeout(r, 0)).then(() => {
    assert.strictEqual(clip.last(), 'refactor the parser');
    assert.ok(copy.classList.contains('copied'), 'the copy line shows it');
    assert.strictEqual(opened().length, before);
    win.close();
    console.log('  ok - the menu buttons act on the task only');
  });
}

// ---------------------------------------------------------------------------
// 3. A running panel shows the expected time left and machine, not
//    the full contents of Task Info.
// ---------------------------------------------------------------------------

function testRunningTimeAndMachine() {
  const {win} = makePage();
  loadHistory(win, [
    makeSession({
      is_running: true,
      parent_task_id: 'task-0',
      max_budget: 12.5,
      sea: 'write_paper',
      etaAt: NOW + 90 * 1000,
      machine: 'worker',
    }),
  ]);
  const row = historyRow(win);
  assert.strictEqual(
    row.querySelector('.sidebar-item-collapse'),
    null,
    'a task panel has no fold button',
  );
  const kinds = [
    'sidebar-item-running',
    'sidebar-item-text',
    'sidebar-item-sub',
    'sidebar-item-more',
    'sidebar-item-actions',
  ];
  assert.deepStrictEqual(
    childKinds(row, kinds),
    kinds,
    'the only detail outside the menu is the subtitle',
  );
  assert.strictEqual(
    win.getComputedStyle(row.lastElementChild).display,
    'none',
    'the closed menu takes no room',
  );
  const subtitle = row.querySelector('.sidebar-item-sub');
  assert.strictEqual(subtitle.textContent, '2m left · worker');
  assert.strictEqual(win.getComputedStyle(subtitle).whiteSpace, 'nowrap');
  win.close();
  console.log('  ok - a running task has a one-line time and machine');
}

// ---------------------------------------------------------------------------
// 4. Rows without a task id keep a menu that says when and where the
//    task ran, and the keyboard when the list is rebuilt.
// ---------------------------------------------------------------------------

function testRowWithoutTaskIdKeepsMenu() {
  const {win} = makePage();
  // Three tasks without a task id: one names no chat either, two are
  // of one chat and only their time tells them apart.
  const stray = {
    title: 'stray imported task',
    preview: 'stray imported task',
    has_events: false,
    timestamp: 1700000100,
  };
  const newer = {
    id: 'chat-2',
    title: 'old imported chat',
    preview: 'old imported chat',
    has_events: false,
    timestamp: 1700000000,
  };
  const older = {
    ...newer,
    title: 'older imported chat',
    preview: 'older imported chat',
    timestamp: 1699990000,
  };
  loadHistory(win, [stray, newer, older]);
  const row = rowByTitle(win, newer.title);
  const actions = row.querySelector('.sidebar-item-actions');
  assert.strictEqual(
    row.querySelector('.sidebar-item-more').popoverTargetElement,
    actions,
    'a row without a task id has its "…" menu too',
  );
  assert.deepStrictEqual(
    childKinds(actions, ['sidebar-item-launched', 'sidebar-item-machine']),
    ['sidebar-item-launched', 'sidebar-item-machine'],
    'with no favourite, pin, copy or delete line',
  );

  // Such a row is known by its chat and time: a refresh that rebuilds
  // the rows leaves the keyboard on the "…" button of the same one.
  const moreBefore = rowByTitle(win, older.title).querySelector(
    '.sidebar-item-more',
  );
  moreBefore.focus();
  loadHistory(win, [
    stray,
    {...newer, preview: 'old imported chat, edited'},
    older,
  ]);
  const moreAfter = rowByTitle(win, older.title).querySelector(
    '.sidebar-item-more',
  );
  assert.notStrictEqual(moreAfter, moreBefore, 'the rows were rebuilt');
  assert.strictEqual(
    win.document.activeElement,
    moreAfter,
    'the keyboard stays on the "…" button of the same row',
  );
  win.close();
  console.log('  ok - task-id-less rows keep the menu and the keyboard');
}

// ---------------------------------------------------------------------------
// 5. Only the *history* panels have a menu - the promptlets list keeps
//    its compact inline buttons (a 12px icon in a "2px 0" padded box).
// ---------------------------------------------------------------------------

function testTricksListUnaffected() {
  const {win} = makePage();
  win.__TRICKS__ = ['run the tests'];
  win.document.getElementById('tricks-btn').click();
  const item = win.document.querySelector('#tricks-list .sidebar-item');
  assert.ok(item, 'promptlet row rendered');
  assert.ok(
    !item.classList.contains('running-item'),
    'promptlet rows are not history task panels',
  );
  assert.strictEqual(
    item.querySelector('.sidebar-item-more, [popover]'),
    null,
    'promptlet rows have no "…" menu',
  );
  const copy = item.querySelector('.sidebar-item-copy');
  assert.ok(copy, 'promptlet row has a copy button');
  const svg = copy.querySelector('svg');
  const width = win.getComputedStyle(svg).width;
  assert.ok(
    width === '' || width === 'auto',
    `no CSS rule resizes a promptlet icon; got width=${width}`,
  );
  assert.strictEqual(px(svg.getAttribute('width')), ICON_PX);
  const btnStyle = win.getComputedStyle(copy);
  assert.strictEqual(
    px(btnStyle.minWidth),
    0,
    'promptlet buttons keep their compact intrinsic box',
  );
  assert.strictEqual(
    px(btnStyle.paddingLeft),
    0,
    'promptlet buttons keep the compact "2px 0" padding',
  );
  win.close();
  console.log('  ok - promptlet rows keep their compact buttons');
}

async function main() {
  const {win, posted} = makePage();
  loadHistory(win, [makeSession()]);
  testPanelHasSubtitleAndMenu(win);
  await testMenuButtonsAct(win, posted);
  testRunningTimeAndMachine();
  testRowWithoutTaskIdKeepsMenu();
  testTricksListUnaffected();
  console.log('All historyTaskActionsRow tests passed');
}

main().catch(err => {
  console.error(err);
  process.exit(1);
});
