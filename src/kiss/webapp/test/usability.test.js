// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// What the chat page tells its user, and what a key or a press does
// where a usability review found it silent or surprising:
//
// * With no theme stored the page wears the palette the system asks
//   for and follows the system when it switches; a theme the user
//   chose stays.
// * The composer's "..." menu is grouped by intent, and its arrow keys
//   step over the separators and over an item that is disabled.
// * A control that shows a glyph alone says in a tooltip what a press
//   does.
// * A chat's row shows its title in full as its tooltip.
// * The empty Chats list names the next step; one that a search
//   emptied says that instead.
// * A chat's row says when its task ended, and names the machine of a
//   task that ran on another one only.
// * "Suggested next" is a button that says what a press does; the
//   page a chat is exported to, which has no composer, holds it as a
//   plain box.
//
// The real chat.html + main.js run in jsdom.

'use strict';

const assert = require('assert');
const harness = require('./simplify2_harness');
const {click, send, byId, typeInto} = harness;
const {
  answerHistory,
  chatHeader,
  groupedSession,
  loadHistory,
} = require('./history_helpers');
const {
  PAPER,
  T,
  openList,
  press,
  sendProjectPage,
} = require('./historyProjects_helpers');
const {shareWithTasks} = require('./share_helpers');

// The pages' main.js as the coverage gate knows it.
const MAIN_JS = 'usability-main.js';

/**
 * A chat page; its main.js is named for the coverage gate
 * (usability.coverage.js).
 *
 * @param {function(object)} [beforeScripts] Called with the window
 *   before any page script runs.
 * @returns {{win: object, posted: Array<object>}}
 */
function makePage(beforeScripts) {
  return harness.makePage({
    bodyClass: 'remote-chat',
    sourceUrl: MAIN_JS,
    beforeScripts,
    // The keyboard model of the page's menus (menuKeyNav).
    extraScripts: ['contentContextMenu.js'],
  });
}

/**
 * Press *key* on the element of *win* that has the keyboard.
 *
 * @returns {string} The id of the element that has it after the key.
 */
function pressKey(win, key) {
  win.document.activeElement.dispatchEvent(
    new win.KeyboardEvent('keydown', {key, bubbles: true, cancelable: true}),
  );
  return win.document.activeElement.id;
}

/** What the page's tooltip says, null when none shows. */
function tooltipText(win) {
  const tip = byId(win, 'custom-tooltip');
  return tip.classList.contains('visible') ? tip.textContent : null;
}

/**
 * Give the focus to *el*, as Tab does and as a script does.
 *
 * @returns {?string} What the page's tooltip says then.
 */
function tooltipOn(win, el) {
  el.blur();
  el.focus();
  return tooltipText(win);
}

/** A pointer of *kind* does *type* (`pointerover`, `pointerdown`) on *el*. */
function pointer(win, el, type, kind) {
  el.dispatchEvent(
    new win.PointerEvent(type, {pointerType: kind, bubbles: true}),
  );
}

/**
 * The mouse comes over *el* from *from*, and the 400 ms of a hover
 * recorded in *hovers* pass.
 *
 * @returns {?string} What the page's tooltip says then.
 */
function tooltipOver(win, el, hovers, from = null) {
  el.dispatchEvent(
    new win.MouseEvent('mouseover', {bubbles: true, relatedTarget: from}),
  );
  harness.fireTimers(hovers);
  return tooltipText(win);
}

/** The second lines of the task rows of chat *chatId*, newest first. */
function taskLines(win, chatId) {
  return Array.from(
    chatHeader(win, chatId).parentElement.querySelectorAll(
      '.sidebar-item > .sidebar-item-sub',
    ),
    line => line.textContent,
  );
}

/** The second line of the header of chat *chatId*. */
function headerLine(win, chatId) {
  return chatHeader(win, chatId).querySelector('.sidebar-item-sub').textContent;
}

/** The hour and minute of the instant *sec*, as a row shows them. */
function clock(sec) {
  return new Intl.DateTimeFormat([], {
    hour: '2-digit',
    minute: '2-digit',
  }).format(sec * 1000);
}

/** A row of chat *chat* whose task *task* ended at *sec*; *extra* on top. */
function ended(chat, task, sec, extra) {
  return groupedSession(
    chat,
    task,
    sec,
    Object.assign({endTs: sec * 1000}, extra),
  );
}

/**
 * Give *win* a system with a colour scheme, which jsdom has none of:
 * its matchMedia answers `(prefers-color-scheme: dark)` with *dark*
 * and every other query with no.
 *
 * @param {object} win The window, before its page scripts run.
 * @param {boolean} dark Whether the system asks for the dark palette.
 * @returns {function(boolean)} Switches the system's scheme and tells
 *   the page, as a browser does.
 */
function systemScheme(win, dark) {
  const hearers = [];
  const scheme = {
    matches: dark,
    addEventListener: (_type, hear) => hearers.push(hear),
  };
  const other = {matches: false, addEventListener() {}, addListener() {}};
  win.matchMedia = query =>
    query === '(prefers-color-scheme: dark)' ? scheme : other;
  return function switchScheme(toDark) {
    scheme.matches = toDark;
    for (const hear of hearers) hear(scheme);
  };
}

/** Whether the page of *win* wears the light palette. */
function isLight(win) {
  return win.document.body.classList.contains('light-theme');
}

function testThePageFollowsTheSystemUntilAThemeIsChosen() {
  let switchScheme;
  const {win} = makePage(w => {
    switchScheme = systemScheme(w, true);
  });
  assert.ok(!isLight(win), 'a dark system, nothing stored: the page is dark');
  switchScheme(false);
  assert.ok(isLight(win), 'the page follows the system to light');
  switchScheme(true);
  assert.ok(!isLight(win), 'and back to dark');
  // The theme button pins the palette opposite to the one on screen.
  click(win, win.document.getElementById('theme-btn'));
  assert.ok(isLight(win), 'the theme button switches to light');
  assert.strictEqual(win.localStorage.getItem('kissRemoteTheme'), 'light');
  switchScheme(false);
  switchScheme(true);
  assert.ok(isLight(win), 'a stored theme stays when the system switches');
  // So do the dark theme and the theme by the hour.
  click(win, win.document.getElementById('theme-btn'));
  assert.ok(!isLight(win), 'the theme button switches to dark');
  switchScheme(false);
  assert.ok(!isLight(win), 'the dark theme stays under a light system');
  click(win, win.document.getElementById('theme-auto-btn'));
  const byTheHour = isLight(win);
  switchScheme(true);
  switchScheme(false);
  assert.strictEqual(isLight(win), byTheHour, 'the theme by the hour stays');
  assert.strictEqual(win.localStorage.getItem('kissRemoteTheme'), 'auto');
  win.close();

  // A browser that cannot say what its system asks for shows light.
  const plain = makePage().win;
  assert.ok(isLight(plain), 'no matchMedia, nothing stored: the page is light');
  plain.close();
  console.log('  ok - the page follows the system until a theme is chosen');
}

function testTheMoreMenuIsGroupedAndItsKeysStepOverTheSeparators() {
  const {win} = makePage();
  const menu = byId(win, 'more-menu');
  const groups = [[]];
  for (const el of menu.children) {
    if (el.getAttribute('role') === 'separator') groups.push([]);
    else groups[groups.length - 1].push(el.id);
  }
  assert.deepStrictEqual(groups, [
    ['tricks-btn', 'voice-btn'],
    ['share-btn', 'upload-btn'],
    ['autocommit-btn', 'create-pr-btn'],
    ['webclip-btn', 'compact-btn'],
  ]);
  click(win, byId(win, 'more-btn'));
  assert.ok(menu.classList.contains('open'));
  byId(win, 'voice-btn').focus();
  assert.strictEqual(
    pressKey(win, 'ArrowDown'),
    'share-btn',
    'over a separator',
  );
  assert.strictEqual(pressKey(win, 'ArrowUp'), 'voice-btn', 'and back over it');
  assert.strictEqual(pressKey(win, 'End'), 'compact-btn');
  assert.strictEqual(
    pressKey(win, 'ArrowDown'),
    'tricks-btn',
    'round to the top',
  );
  assert.strictEqual(pressKey(win, 'Home'), 'tricks-btn');
  // Git commit is disabled while its request runs: the keys step over
  // it as well.
  click(win, byId(win, 'autocommit-btn'));
  assert.ok(byId(win, 'autocommit-btn').disabled, 'the commit is in flight');
  if (!menu.classList.contains('open')) click(win, byId(win, 'more-btn'));
  byId(win, 'upload-btn').focus();
  assert.strictEqual(pressKey(win, 'ArrowDown'), 'create-pr-btn');
  win.close();
  console.log(
    '  ok - the More menu is grouped and its keys step over the separators',
  );
}

function testAGlyphOnlyControlSaysWhatAPressDoes() {
  const {win} = makePage();
  const doc = win.document;
  const tab = win._testApi.getActiveTabId();
  loadHistory(win, [groupedSession('A', 'a1', T)]);
  // The clear buttons show once their boxes hold text.
  typeInto(win, byId(win, 'task-input'), 'a task');
  typeInto(win, byId(win, 'history-search'), 'needle');
  click(win, byId(win, 'model-btn'));
  typeInto(win, byId(win, 'model-search'), 'x');
  for (const id of [
    'input-clear-btn',
    'history-search-clear',
    'model-search-clear',
  ]) {
    assert.notStrictEqual(byId(win, id).style.display, 'none', id + ' shows');
  }
  send(win, {
    type: 'fileContent',
    tabId: tab,
    path: '/ws/notes.txt',
    name: 'notes.txt',
    content: 'notes',
  });
  const header = chatHeader(win, 'A');
  const toggle = doc.querySelector('.sticky-task-toggle');
  const says = [
    [byId(win, 'input-clear-btn'), 'Clear input'],
    [byId(win, 'history-search-clear'), 'Clear search'],
    [byId(win, 'model-search-clear'), 'Clear search'],
    [byId(win, 'settings-panel-close'), 'Close settings'],
    [doc.querySelector('#tab-list .chat-tab-close'), 'Close tab'],
    [header.querySelector('.sidebar-item-more'), 'Chat actions'],
    [
      header.parentElement.querySelector('.sidebar-item > .sidebar-item-more'),
      'Task actions',
    ],
    [toggle, 'Show the whole task'],
  ];
  for (const [el, text] of says) {
    assert.strictEqual(tooltipOn(win, el), text, text);
  }
  // The pinned prompt's button says what its next press does.
  click(win, toggle);
  assert.strictEqual(tooltipOn(win, toggle), 'Show less of the task');
  win.close();
  console.log('  ok - a glyph-only control says what a press does');
}

function testATooltipOpensForAKeyAndAMouseAndNotForAFinger() {
  let hovers;
  const {win} = makePage(w => {
    hovers = harness.recordTimers(w, 400);
  });
  const btn = byId(win, 'new-chat-btn');
  const field = byId(win, 'task-input');
  // A page nobody has pressed: a focus is the keyboard's.
  assert.strictEqual(tooltipOn(win, btn), 'New chat');
  assert.strictEqual(tooltipOn(win, field), null, 'the field has none');
  // A finger's tap: neither the focus it gives, or a script gives
  // after it, nor the mouse events the browser makes of it open one.
  pointer(win, btn, 'pointerover', 'touch');
  pointer(win, btn, 'pointerdown', 'touch');
  assert.strictEqual(tooltipOver(win, btn, hovers), null);
  assert.strictEqual(tooltipOn(win, btn), null);
  // A mouse that rests on the button opens it; from a part of the
  // button, and over a thing with no tooltip, nothing is new.
  pointer(win, btn, 'pointerover', 'mouse');
  assert.strictEqual(tooltipOver(win, btn, hovers), 'New chat');
  btn.dispatchEvent(new win.MouseEvent('mouseout', {bubbles: true}));
  const part = btn.firstElementChild;
  assert.strictEqual(tooltipOver(win, btn, hovers, part), null);
  assert.strictEqual(tooltipOver(win, field, hovers), null);
  // The focus its press gives opens none; the next key's does.
  pointer(win, btn, 'pointerdown', 'mouse');
  assert.strictEqual(tooltipOn(win, btn), null);
  pressKey(win, 'Tab');
  assert.strictEqual(tooltipOn(win, btn), 'New chat');
  win.close();
  console.log('  ok - a tooltip opens for a key and a mouse, not a finger');
}

function testAChatRowShowsItsTitleInFullAsItsTooltip() {
  const {win} = makePage();
  const title =
    'Compare the three caching designs and write down which one to keep';
  loadHistory(win, [
    Object.assign(groupedSession('A', 'a1', T), {chat_summary: title}),
  ]);
  const header = chatHeader(win, 'A');
  assert.strictEqual(tooltipOn(win, header), title);
  assert.strictEqual(header.getAttribute('aria-label'), title);
  // No tooltip stands under the title while it is retyped; the new
  // title is the tooltip from then on.
  click(win, header.querySelector('.history-chat-rename'));
  const box = header.querySelector('.history-chat-title-input');
  assert.strictEqual(header.dataset.tooltip, undefined);
  assert.ok(!byId(win, 'custom-tooltip').classList.contains('visible'));
  box.value = 'Caching designs';
  pressKey(win, 'Enter');
  assert.strictEqual(tooltipOn(win, header), 'Caching designs');
  assert.strictEqual(header.getAttribute('aria-label'), 'Caching designs');
  // A retyping that is given up leaves the title and its tooltip.
  click(win, header.querySelector('.history-chat-rename'));
  header.querySelector('.history-chat-title-input').value = 'Something else';
  pressKey(win, 'Escape');
  assert.strictEqual(tooltipOn(win, header), 'Caching designs');
  win.close();
  console.log('  ok - a chat row shows its title in full as its tooltip');
}

function testTheEmptyChatsListNamesTheNextStep() {
  const {win, posted} = makePage();
  const list = byId(win, 'history-list');
  assert.strictEqual(
    list.textContent.trim(),
    '',
    'nothing before the daemon answers',
  );
  loadHistory(win, []);
  assert.deepStrictEqual(
    Array.from(list.querySelectorAll('.sidebar-empty > div'), el => [
      el.className,
      el.textContent,
    ]),
    [
      ['sidebar-empty-head', 'No chats yet'],
      ['sidebar-empty-hint', 'Press New and type a task.'],
    ],
  );
  // A search that finds nothing says that, not that there is no chat.
  typeInto(win, byId(win, 'history-search'), 'needle');
  answerHistory(win, posted, []);
  assert.strictEqual(list.textContent, 'No tasks match the filter');
  win.close();
  console.log('  ok - the empty Chats list names the next step');
}

function testAChatRowSaysWhenItsTaskEnded() {
  const HOUR = 3600;
  const DAY = 24 * HOUR;
  const {win, posted} = openList(
    [PAPER],
    {inPaper: 'p1'},
    [
      groupedSession('running', 1, T - 60, {is_running: true}),
      ended('today', 2, T - HOUR / 2),
      ended('two', 4, T - HOUR),
      groupedSession('unknown', 5, T - 2 * HOUR),
      ended('pinned', 6, T - 3 * HOUR, {chat_is_pinned: true}),
      ended('remote', 7, T - DAY, {failed: true, machine: 'worker'}),
      ended('two', 3, T - 2 * DAY),
    ],
    {sourceUrl: {'main.js': MAIN_JS, 'projects.js': 'projects-page.js'}},
  );
  press(win, 'p1', 'history-project-collapse');
  sendProjectPage(win, posted, 'p1', [ended('inPaper', 8, T - 90 * 60)]);
  // Under the separator of the day it ended on: the hour and minute.
  assert.strictEqual(
    headerLine(win, 'today'),
    'done \u00b7 ' + clock(T - HOUR / 2),
  );
  // A task of another machine names the machine, the time after it.
  assert.strictEqual(
    headerLine(win, 'remote'),
    'failed \u00b7 worker \u00b7 ' + clock(T - DAY),
  );
  // A chat stands under the day of its newest task: an older task of
  // it, and whatever stands under no day, says how long ago.
  assert.strictEqual(headerLine(win, 'two'), 'done \u00b7 ' + clock(T - HOUR));
  assert.deepStrictEqual(taskLines(win, 'two'), [
    'done \u00b7 ' + clock(T - HOUR),
    'done \u00b7 2 days ago',
  ]);
  assert.strictEqual(headerLine(win, 'pinned'), 'done \u00b7 3 hours ago');
  assert.strictEqual(headerLine(win, 'inPaper'), 'done \u00b7 1 hour ago');
  // No finish time is made up, and a running task has none.
  assert.strictEqual(headerLine(win, 'unknown'), 'done');
  assert.strictEqual(headerLine(win, 'running'), 'running');
  win.close();
  console.log('  ok - a chat row says when its task ended');
}

/** What *bar* is: its element, type, name, text, and whether it has an arrow. */
function barShape(bar) {
  return [
    bar.tagName,
    bar.getAttribute('type'),
    bar.getAttribute('aria-label'),
    bar.querySelector('.fu-text').textContent,
    !!bar.querySelector('.fu-arrow[aria-hidden="true"] > svg'),
  ];
}

function testSuggestedNextIsAButtonAndAPlainBoxOnAnExportedPage() {
  const wv = makePage();
  const {win} = wv;
  const tabId = harness.readyTabId(wv.posted);
  win._testApi.hideWelcome();
  send(win, {type: 'setTaskText', text: 'the task on screen', tabId});
  send(win, {type: 'clear', chat_id: 'chat-1', tabId});
  send(win, {type: 'system_output', text: 'done\n', tabId, taskId: 't2'});
  send(win, {type: 'followup_suggestion', text: 'next <b>on screen', tabId});
  const bar = win.document.querySelector('#output .followup-bar');
  assert.deepStrictEqual(barShape(bar), [
    'BUTTON',
    'button',
    'Use the suggested next task: next <b>on screen',
    'next <b>on screen',
    true,
  ]);
  // The export replays a task that is not on screen and copies the
  // transcript of the one that is: neither leaves a button.
  const shared = shareWithTasks(wv, [
    {
      task: 'an older task',
      task_id: 't1',
      events: [
        {type: 'system_output', text: 'older output\n'},
        {type: 'followup_suggestion', text: 'next of the older task'},
      ],
    },
    {task: 'the task on screen', task_id: 't2', events: []},
  ]);
  const page = new win.DOMParser().parseFromString(shared.html, 'text/html');
  assert.deepStrictEqual(
    Array.from(page.querySelectorAll('.followup-bar'), barShape),
    [
      ['DIV', null, null, 'next of the older task', true],
      ['DIV', null, null, 'next <b>on screen', true],
    ],
  );
  assert.strictEqual(page.querySelector('button.followup-bar'), null);
  // The screen keeps its button, and a press uses the text.
  click(win, bar);
  assert.strictEqual(byId(win, 'task-input').value, 'next <b>on screen');
  win.close();
  console.log('  ok - Suggested next is a button, a plain box when exported');
}

function main() {
  console.log('usability.test.js');
  testThePageFollowsTheSystemUntilAThemeIsChosen();
  testTheMoreMenuIsGroupedAndItsKeysStepOverTheSeparators();
  testAGlyphOnlyControlSaysWhatAPressDoes();
  testATooltipOpensForAKeyAndAMouseAndNotForAFinger();
  testAChatRowShowsItsTitleInFullAsItsTooltip();
  testTheEmptyChatsListNamesTheNextStep();
  testAChatRowSaysWhenItsTaskEnded();
  testSuggestedNextIsAButtonAndAPlainBoxOnAnExportedPage();
  console.log('all ok');
}

main();
