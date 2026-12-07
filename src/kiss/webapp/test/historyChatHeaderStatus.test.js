// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

'use strict';

// The collapsible chat panel's header shows the status icon of the
// chat's LAST task: the same "?", spinner, cross or tick that task's
// own row shows, and nothing when that task settled before the page
// loaded.  Runs with: node test/historyChatHeaderStatus.test.js

const assert = require('assert');
const {
  makePage: makeChatPage,
  send,
  ofType,
  sendEmptyWorkDir,
} = require('./simplify2_harness');
const {installTokenisedCss} = require('./designTokens');
const {key: keyIn} = require('./ui_antipattern_harness');
const {
  makeRow: helperMakeRow,
  sendHistory,
  sendHistoryPage,
  lastGetHistory,
  chatHeader: header,
  chatTabs,
  pressFilterOption,
} = require('./history_helpers');

function makePage() {
  return makeChatPage({
    bodyClass: 'remote-chat',
    beforeScripts: win => installTokenisedCss(win, 'main.css'),
  });
}

function openSidebar(win) {
  win.document.getElementById('sidebar').classList.add('open');
}

/** A row titled after its task id that is still open (`endTs: 0`). */
function makeRow(overrides) {
  return helperMakeRow({
    title: 'task ' + overrides.task_id,
    endTs: 0,
    ...overrides,
  });
}

function group(win, chatId) {
  const g = win.document.querySelector(
    '#history-list .history-chat-group[data-chat-id="' + chatId + '"]',
  );
  assert.ok(g, 'chat panel for ' + chatId);
  return g;
}

function headerMark(win, chatId) {
  return header(win, chatId).querySelector(':scope > .history-chat-status');
}

function rowByTask(win, taskId) {
  const rows = win.document.querySelectorAll('#history-list .sidebar-item');
  for (const r of rows) {
    const t = r.querySelector('.sidebar-item-text');
    if (t && t.textContent === 'task ' + taskId) return r;
  }
  assert.fail('no row for task ' + taskId);
}

function rowMark(win, taskId) {
  return rowByTask(win, taskId).querySelector(
    '.sidebar-item-running, .sidebar-item-failed, .sidebar-item-completed',
  );
}

/** The header icon mirrors the row icon of task *taskId* class for class. */
function assertMirrors(win, chatId, taskId, where) {
  const h = headerMark(win, chatId);
  const r = rowMark(win, taskId);
  assert.ok(r, 'the row of task ' + taskId + ' shows an icon ' + where);
  assert.ok(h, 'the header of ' + chatId + ' shows an icon ' + where);
  const rowClasses = Array.from(r.classList).sort();
  const headerClasses = Array.from(h.classList)
    .filter(c => c !== 'history-chat-status')
    .sort();
  assert.deepStrictEqual(headerClasses, rowClasses, 'same icon ' + where);
  assert.strictEqual(h.textContent, r.textContent, 'same glyph ' + where);
  assert.strictEqual(
    h.dataset.tooltip,
    r.dataset.tooltip,
    'same tooltip ' + where,
  );
  assert.strictEqual(
    h.getAttribute('aria-label'),
    r.getAttribute('aria-label'),
    'same label ' + where,
  );
  // Before the title; then the mark of a shared chat (hidden: these
  // chats are not shared), the fold button, the "…" button and the menu
  // it opens (the action strip).
  const btn = header(win, chatId);
  assert.strictEqual(btn.children[0], h, 'icon first ' + where);
  assert.deepStrictEqual(
    Array.from(btn.children)
      .slice(1)
      .map(el => el.classList[el.classList.length - 1]),
    [
      'history-chat-title',
      'sidebar-item-shared',
      'history-chat-collapse',
      'sidebar-item-more',
      'history-chat-actions',
    ],
    'title, shared mark, fold button, "…" button and its menu ' + where,
  );
  assert.strictEqual(
    btn.querySelector(':scope > .sidebar-item-shared').hidden,
    true,
    'a chat that is not shared shows no mark ' + where,
  );
  assert.strictEqual(
    win.getComputedStyle(h).marginRight,
    '6px',
    'the icon is spaced by its own header margin, not the row margin ' + where,
  );
}

function testHeaderShowsLastTaskIcon() {
  const {win, posted} = makePage();
  openSidebar(win);
  sendEmptyWorkDir(win);
  // Newest first, as the daemon sends them.  Each chat's newest task
  // decides its header's icon regardless of its older tasks.
  sendHistory(win, posted, [
    // chat A: last task running, older one failed.
    makeRow({
      id: 'A',
      task_id: 1,
      is_running: true,
      startTs: 1_700_000_900_000,
    }),
    makeRow({id: 'A', task_id: 2, failed: true, startTs: 1_700_000_800_000}),
    // chat B: last task waiting for an answer.
    makeRow({
      id: 'B',
      task_id: 3,
      is_running: true,
      awaiting_answer: true,
      startTs: 1_700_000_700_000,
    }),
    // chat C: last task failed, older one running.
    makeRow({id: 'C', task_id: 4, failed: true, startTs: 1_700_000_600_000}),
    makeRow({
      id: 'C',
      task_id: 5,
      is_running: true,
      startTs: 1_700_000_500_000,
    }),
    // chat D: last task succeeded before the page loaded.
    makeRow({id: 'D', task_id: 6, startTs: 1_700_000_400_000}),
    makeRow({id: 'D', task_id: 7, failed: true, startTs: 1_700_000_300_000}),
  ]);
  assertMirrors(win, 'A', 1, 'chat A (running)');
  assertMirrors(win, 'B', 3, 'chat B (asking)');
  assertMirrors(win, 'C', 4, 'chat C (failed)');
  assertMirrors(win, 'D', 6, 'chat D (succeeded)');
  assert.ok(headerMark(win, 'D').classList.contains('status-tick'), 'a tick');
  assert.ok(
    rowMark(win, 7).classList.contains('status-cross'),
    'the older failed row keeps its cross',
  );
  // Clicking the icon (part of the header) opens the chat, as the rest
  // of the header does; only the fold button folds the panel.
  const a = group(win, 'A');
  const before = a.classList.contains('collapsed');
  posted.length = 0;
  headerMark(win, 'A').click();
  assert.strictEqual(
    a.classList.contains('collapsed'),
    before,
    'the icon never folds the panel',
  );
  const resumes = ofType(posted, 'resumeSession');
  assert.strictEqual(resumes.length, 1, 'the icon opens the chat');
  assert.strictEqual(resumes[0].chatId, 'A');
  win.close();
  console.log("  ok - the chat header shows its last task's icon");
}

function testHeaderFollowsTaskStatus() {
  const {win, posted} = makePage();
  openSidebar(win);
  sendEmptyWorkDir(win);
  sendHistory(win, posted, [
    makeRow({
      id: 'A',
      task_id: 1,
      is_running: true,
      startTs: 1_700_000_900_000,
    }),
  ]);
  assertMirrors(win, 'A', 1, 'while running');

  // The task asks a question: the header shows the "?" too.
  posted.length = 0;
  send(win, {type: 'tasks_updated'});
  sendHistory(win, posted, [
    makeRow({
      id: 'A',
      task_id: 1,
      is_running: true,
      awaiting_answer: true,
      startTs: 1_700_000_900_000,
    }),
  ]);
  assertMirrors(win, 'A', 1, 'while asking');

  // Answered and finished: the tick, on both.
  posted.length = 0;
  send(win, {type: 'tasks_updated'});
  sendHistory(win, posted, [
    makeRow({id: 'A', task_id: 1, startTs: 1_700_000_900_000, endTs: 1}),
  ]);
  assertMirrors(win, 'A', 1, 'once completed');
  assert.ok(headerMark(win, 'A').classList.contains('status-tick'), 'a tick');

  // A newer task launched in the same chat fails: the header follows
  // the new last task, not the completed older one.
  posted.length = 0;
  send(win, {type: 'tasks_updated'});
  sendHistory(win, posted, [
    makeRow({id: 'A', task_id: 2, failed: true, startTs: 1_700_000_950_000}),
    makeRow({id: 'A', task_id: 1, startTs: 1_700_000_900_000, endTs: 1}),
  ]);
  assertMirrors(win, 'A', 2, 'after a newer task failed');
  assert.ok(headerMark(win, 'A').classList.contains('status-cross'), 'a cross');
  win.close();
  console.log(
    '  ok - the header icon follows the last task through its states',
  );
}

function testNewestLaunchWinsAcrossPagesAndOrder() {
  const {win, posted} = makePage();
  openSidebar(win);
  sendEmptyWorkDir(win);
  // A full first page (50 rows) whose chat A's newest task is running.
  const page = [
    makeRow({
      id: 'A',
      task_id: 1,
      is_running: true,
      startTs: 1_700_000_900_000,
    }),
  ];
  for (let i = 2; i <= 50; i++) {
    page.push(
      makeRow({id: 'X' + i, task_id: i, startTs: 1_700_000_900_000 - i * 1000}),
    );
  }
  sendHistory(win, posted, page);
  assertMirrors(win, 'A', 1, 'from the first page');

  // The second page brings an OLDER failed task of chat A: the header
  // keeps the newer task's spinner.
  const list = win.document.getElementById('history-list');
  Object.defineProperty(list, 'scrollHeight', {
    value: 1000,
    configurable: true,
  });
  Object.defineProperty(list, 'clientHeight', {value: 100, configurable: true});
  list.scrollTop = 900;
  list.dispatchEvent(new win.Event('scroll'));
  const req = lastGetHistory(posted);
  assert.ok(req && req.offset === 50, 'the scroll asked for the next page');
  sendHistoryPage(win, posted, 50, [
    makeRow({id: 'A', task_id: 60, failed: true, startTs: 1_700_000_100_000}),
  ]);
  assert.ok(
    rowMark(win, 60).classList.contains('status-cross'),
    'the older row shows its cross',
  );
  assertMirrors(win, 'A', 1, 'after the older page arrived');

  // Rows out of order (an older row first): the newer launch still
  // decides the header, and an undated row never displaces a dated one.
  posted.length = 0;
  send(win, {type: 'tasks_updated'});
  sendHistory(win, posted, [
    makeRow({id: 'B', task_id: 70, failed: true, startTs: 1_700_000_100_000}),
    makeRow({
      id: 'B',
      task_id: 71,
      is_running: true,
      startTs: 1_700_000_200_000,
    }),
    makeRow({id: 'B', task_id: 72, failed: true, startTs: 0, timestamp: null}),
    makeRow({id: 'C', task_id: 80, failed: true, startTs: 0, timestamp: null}),
    makeRow({
      id: 'C',
      task_id: 81,
      is_running: true,
      startTs: 1_700_000_200_000,
    }),
    // Same launch instant: the row seen first keeps the header.
    makeRow({
      id: 'D',
      task_id: 90,
      is_running: true,
      startTs: 1_700_000_200_000,
    }),
    makeRow({id: 'D', task_id: 91, failed: true, startTs: 1_700_000_200_000}),
    // An older failed row first, then the newer succeeded last task:
    // the cross put up for the older row gives way to the tick.
    makeRow({id: 'E', task_id: 95, failed: true, startTs: 1_700_000_100_000}),
    makeRow({id: 'E', task_id: 96, startTs: 1_700_000_200_000}),
  ]);
  assertMirrors(win, 'B', 71, 'the newer launch wins out of order');
  assertMirrors(win, 'C', 81, 'a dated row displaces an undated one');
  assertMirrors(win, 'D', 90, 'the first row wins a tie');
  assertMirrors(win, 'E', 96, 'a succeeded newer task replaces the cross');
  assert.ok(headerMark(win, 'E').classList.contains('status-tick'), 'a tick');
  assert.ok(
    rowMark(win, 95).classList.contains('status-cross'),
    'the older row keeps its cross',
  );
  win.close();
  console.log(
    '  ok - the newest launch decides the header across pages and order',
  );
}

function testLegacyFlatViewHasNoHeaders() {
  const {win, posted} = makePage();
  openSidebar(win);
  sendEmptyWorkDir(win);
  pressFilterOption(win, 'group', 'None');
  sendHistory(win, posted, [makeRow({id: 'A', task_id: 1, is_running: true})]);
  assert.strictEqual(
    win.document.querySelector('#history-list .history-chat-status'),
    null,
    'the flat list has no chat headers to carry an icon',
  );
  assert.ok(
    rowMark(win, 1).classList.contains('status-spinner'),
    'the row keeps its spinner',
  );
  win.close();
  console.log('  ok - the flat view is unchanged');
}

function hasTab(win, tabId) {
  return win._testApi.openTabs().some(t => t.id === tabId);
}

/** The chat panel's fold button, on the header's line. */
function chevron(win, chatId) {
  const btn = header(win, chatId).querySelector(
    ':scope > .history-chat-collapse',
  );
  assert.ok(btn, 'fold button for ' + chatId);
  return btn;
}

function testChevronFoldsAndHeaderOpensLastTask() {
  const {win, posted} = makePage();
  openSidebar(win);
  sendEmptyWorkDir(win);
  const sidebar = win.document.getElementById('sidebar');
  // Settled chats: their panels start collapsed.  Chat A's last task
  // (newest launch) is task 2, listed after an older row to prove the
  // header opens the LAST task, not the first row.
  sendHistory(win, posted, [
    makeRow({
      id: 'A',
      task_id: 1,
      has_events: true,
      startTs: 1_700_000_800_000,
      endTs: 1,
    }),
    makeRow({
      id: 'A',
      task_id: 2,
      has_events: true,
      startTs: 1_700_000_900_000,
      endTs: 1,
    }),
    makeRow({
      id: 'B',
      task_id: 3,
      has_events: true,
      startTs: 1_700_000_700_000,
      endTs: 1,
    }),
  ]);
  const a = group(win, 'A');
  assert.ok(
    a.classList.contains('collapsed'),
    'a settled chat starts collapsed',
  );
  const tabsBefore = chatTabs(win).length;
  const idleTab = win._testApi.getActiveTabId();
  posted.length = 0;

  // The chevron only shows / hides the chat's task panels and opens
  // nothing.
  const chev = chevron(win, 'A');
  assert.strictEqual(
    chev.dataset.tooltip,
    'Show details',
    'folded: Show details',
  );
  assert.strictEqual(chev.getAttribute('aria-expanded'), 'false');
  chev.click();
  assert.ok(
    !a.classList.contains('collapsed'),
    'the chevron unfolds the panel',
  );
  assert.strictEqual(
    chev.dataset.tooltip,
    'Hide details',
    'unfolded: Hide details',
  );
  assert.strictEqual(chev.getAttribute('aria-expanded'), 'true');
  assert.ok(sidebar.classList.contains('open'), 'the tasks stay in view');
  assert.strictEqual(
    win._testApi.getActiveTabId(),
    idleTab,
    'the chevron opens no tab',
  );
  assert.strictEqual(
    ofType(posted, 'resumeSession').length,
    0,
    'and resumes nothing',
  );
  chev.click();
  assert.ok(a.classList.contains('collapsed'), 'folded again');
  assert.strictEqual(
    ofType(posted, 'resumeSession').length,
    0,
    'no resume on fold',
  );

  // The header itself never folds the panel: it brings the chat on
  // screen, as a task row click does.  A fresh tab shows the chat;
  // the idle chat left behind is retired, so the count does not grow.
  posted.length = 0;
  header(win, 'A').click();
  assert.ok(
    a.classList.contains('collapsed'),
    'the header click leaves the panel folded',
  );
  assert.ok(
    !sidebar.classList.contains('open'),
    'the sidebar closes as for a row click',
  );
  assert.notStrictEqual(win._testApi.getActiveTabId(), idleTab, 'a new tab is active');
  assert.ok(!hasTab(win, idleTab), 'the idle chat left behind is retired');
  assert.strictEqual(chatTabs(win).length, tabsBefore, 'one tab for the chat');
  const resumes = ofType(posted, 'resumeSession');
  assert.strictEqual(resumes.length, 1, 'the chat is resumed once');
  assert.strictEqual(resumes[0].chatId, 'A', 'at chat A');
  assert.strictEqual(resumes[0].taskId, 2, 'at its last task');
  assert.strictEqual(
    resumes[0].tabId,
    win._testApi.getActiveTabId(),
    'in the fresh, now active, tab',
  );

  // The daemon binds the new tab to chat A; a second header click
  // finds that tab showing the chat and switches to it.
  const chatATab = win._testApi.getActiveTabId();
  send(win, {
    type: 'task_events',
    tabId: chatATab,
    chat_id: 'A',
    task_id: 2,
    task: 'task 2',
    events: [],
    extra: JSON.stringify({
      startTs: 1_700_000_900_000,
      endTs: 1_700_000_900_001,
    }),
  });
  // Moving to the chat highlights its panel (setHistoryActiveTask)
  // but does not unfold it: only the user folds or unfolds.
  assert.ok(
    a.classList.contains('history-active-chat'),
    'the chat on screen is highlighted',
  );
  assert.ok(
    a.classList.contains('collapsed'),
    'the chat on screen stays folded',
  );
  // Chat A starts a new task so "+" keeps its tab open while moving
  // to a fresh chat.
  send(win, {
    type: 'status',
    running: true,
    tabId: chatATab,
    startTs: 1_700_000_950_000,
  });
  win.document.getElementById('new-chat-btn').click();
  const freshTab = win._testApi.getActiveTabId();
  assert.notStrictEqual(freshTab, chatATab, 'a fresh chat is active');
  assert.ok(hasTab(win, chatATab), 'the running chat A stays open');
  openSidebar(win);
  posted.length = 0;
  header(win, 'A').click();
  assert.strictEqual(
    win._testApi.getActiveTabId(),
    chatATab,
    'the header switches to chat A',
  );
  assert.ok(
    !hasTab(win, freshTab),
    'the idle fresh chat left behind is retired',
  );
  assert.strictEqual(
    ofType(posted, 'resumeSession').length,
    0,
    'chat A is already on screen',
  );
  assert.ok(
    a.classList.contains('collapsed'),
    'and leaves the panel as it was',
  );
  // (The icon in the header behaving like the header is pinned by
  // testHeaderShowsLastTaskIcon.)
  win.close();
  console.log(
    '  ok - the chevron folds the chat panel; the header opens its last task',
  );
}

function testEventlessLastTaskResumesByChatId() {
  const {win, posted} = makePage();
  openSidebar(win);
  sendEmptyWorkDir(win);
  sendHistory(win, posted, [
    makeRow({
      id: 'E',
      task_id: 5,
      has_events: false,
      startTs: 1_700_000_900_000,
      endTs: 1,
    }),
  ]);
  const tabsBefore = chatTabs(win).length;
  const idleTab = win._testApi.getActiveTabId();
  posted.length = 0;
  header(win, 'E').click();
  // The idle chat left behind is retired, so the count does not grow.
  assert.notStrictEqual(win._testApi.getActiveTabId(), idleTab, 'a new tab is active');
  assert.ok(!hasTab(win, idleTab), 'the idle chat left behind is retired');
  assert.strictEqual(chatTabs(win).length, tabsBefore, 'one tab for chat E');
  const resumes = ofType(posted, 'resumeSession');
  assert.strictEqual(
    resumes.length,
    1,
    'resumed by chat id, not shown read-only',
  );
  assert.strictEqual(resumes[0].chatId, 'E');
  assert.strictEqual(resumes[0].taskId, 5);
  // The daemon binds the tab to the chat on replay: a second header
  // click finds it and opens nothing more.
  send(win, {
    type: 'task_events',
    tabId: resumes[0].tabId,
    chat_id: 'E',
    task_id: 5,
    task: 'task 5',
    events: [],
    extra: JSON.stringify({
      startTs: 1_700_000_900_000,
      endTs: 1_700_000_900_001,
    }),
  });
  openSidebar(win);
  posted.length = 0;
  header(win, 'E').click();
  assert.strictEqual(
    chatTabs(win).length,
    tabsBefore,
    'no second tab for chat E',
  );
  assert.strictEqual(
    ofType(posted, 'resumeSession').length,
    0,
    'no second resume',
  );
  // A row click on the same task still shows it read-only in a fresh
  // tab when no tab is bound to the chat; the settled chat E left
  // behind is retired.
  const chatETab = win._testApi.getActiveTabId();
  send(win, {type: 'tasks_updated'});
  sendHistory(win, posted, [
    makeRow({
      id: 'F',
      task_id: 6,
      has_events: false,
      startTs: 1_700_000_900_000,
      endTs: 1,
    }),
  ]);
  posted.length = 0;
  rowByTask(win, 6).click();
  assert.notStrictEqual(
    win._testApi.getActiveTabId(),
    chatETab,
    'a fresh read-only tab',
  );
  assert.ok(!hasTab(win, chatETab), 'chat E is retired');
  assert.strictEqual(
    chatTabs(win).length,
    tabsBefore,
    'only the read-only tab',
  );
  assert.strictEqual(
    ofType(posted, 'resumeSession').length,
    0,
    'nothing to resume',
  );
  win.close();
  console.log(
    '  ok - an eventless last task is resumed by chat id from the chat header',
  );
}

function headerTitle(win, chatId) {
  return header(win, chatId).querySelector(':scope > .history-chat-title');
}

/**
 * The pencil on a chat panel's header (and a double-click on its
 * title) turns the summary into a text box: Enter saves the new text
 * through setChatSummary and shows it at once, Escape cancels, and the
 * box's own clicks never open the chat.  Until the daemon echoes the
 * new summary, history rows still carrying the old one do not paint
 * over it; once echoed, the daemon's copy is what shows.
 */
function testPencilEditsTheChatSummary() {
  const {win, posted} = makePage();
  openSidebar(win);
  sendEmptyWorkDir(win);
  sendHistory(win, posted, [
    makeRow({id: 'A', task_id: 1, chat_summary: 'Fix the login bug'}),
    makeRow({id: 'A', task_id: 2, chat_summary: 'Fix the login bug'}),
  ]);
  assert.strictEqual(headerTitle(win, 'A').textContent, 'Fix the login bug');
  const pencil = header(win, 'A').querySelector('.history-chat-rename');
  assert.ok(pencil, 'the header carries a pencil');
  assert.strictEqual(
    pencil.getAttribute('aria-label'),
    'Edit the chat summary',
  );
  // The pencil is a line of the header's "…" menu, on show there
  // without the pointer over it (a touch screen never hovers), its icon
  // in the secondary text step of every menu line.
  assert.strictEqual(
    pencil.parentElement,
    header(win, 'A').querySelector(':scope > .sidebar-item-actions[popover]'),
    'the pencil is in the menu of the header',
  );
  assert.strictEqual(
    win.getComputedStyle(pencil).opacity,
    '1',
    'the pencil is visible in the menu while it is not hovered',
  );
  assert.strictEqual(
    win.getComputedStyle(pencil).color,
    'var(--dim)',
    'the pencil is as dim as every menu icon at rest',
  );

  const activeBefore = win._testApi.getActiveTabId();
  pencil.dispatchEvent(new win.MouseEvent('click', {bubbles: true}));
  let input = headerTitle(win, 'A').querySelector('input');
  assert.ok(input, 'the pencil opens a text box in the title');
  assert.strictEqual(input.value, 'Fix the login bug');
  assert.ok(group(win, 'A').classList.contains('renaming'));
  // A click inside the box is not a click on the header, which would
  // open the chat in a fresh tab.
  input.dispatchEvent(new win.MouseEvent('click', {bubbles: true}));
  assert.strictEqual(
    win._testApi.getActiveTabId(),
    activeBefore,
    'the chat did not open',
  );
  // Escape: nothing saved, the old title is back.
  input.value = 'typo';
  keyIn(win, input, 'Escape');
  assert.strictEqual(headerTitle(win, 'A').querySelector('input'), null);
  assert.strictEqual(headerTitle(win, 'A').textContent, 'Fix the login bug');
  assert.strictEqual(ofType(posted, 'setChatSummary').length, 0);

  // Double-clicking the title edits too; Enter saves.
  headerTitle(win, 'A').dispatchEvent(
    new win.MouseEvent('dblclick', {bubbles: true}),
  );
  input = headerTitle(win, 'A').querySelector('input');
  assert.ok(input, 'double-click opens the text box');
  input.value = '  Login fix, round two  ';
  keyIn(win, input, 'Enter');
  assert.deepStrictEqual(
    JSON.parse(JSON.stringify(ofType(posted, 'setChatSummary'))),
    [{type: 'setChatSummary', chatId: 'A', summary: 'Login fix, round two'}],
  );
  assert.strictEqual(headerTitle(win, 'A').textContent, 'Login fix, round two');
  assert.strictEqual(
    header(win, 'A').getAttribute('aria-label'),
    'Login fix, round two',
  );
  assert.ok(!group(win, 'A').classList.contains('renaming'));

  // A refresh whose rows still carry the old summary leaves the new
  // title alone ...
  sendHistory(win, posted, [
    makeRow({id: 'A', task_id: 1, chat_summary: 'Fix the login bug'}),
  ]);
  assert.strictEqual(headerTitle(win, 'A').textContent, 'Login fix, round two');
  // ... and once the daemon echoes it, its copy is followed again.
  sendHistory(win, posted, [
    makeRow({id: 'A', task_id: 1, chat_summary: 'Login fix, round two'}),
  ]);
  sendHistory(win, posted, [
    makeRow({id: 'A', task_id: 1, chat_summary: 'Login fix (daemon)'}),
  ]);
  assert.strictEqual(headerTitle(win, 'A').textContent, 'Login fix (daemon)');

  // Saving the same text again sends nothing (the refreshes rebuilt
  // the panel: its pencil is a new one).
  const pencilNow = () =>
    header(win, 'A').querySelector('.history-chat-rename');
  pencilNow().dispatchEvent(new win.MouseEvent('click', {bubbles: true}));
  input = headerTitle(win, 'A').querySelector('input');
  keyIn(win, input, 'Enter');
  assert.strictEqual(ofType(posted, 'setChatSummary').length, 1);
  // Leaving the box (blur) saves like Enter does.
  pencilNow().dispatchEvent(new win.MouseEvent('click', {bubbles: true}));
  input = headerTitle(win, 'A').querySelector('input');
  input.value = 'Blurred title';
  input.dispatchEvent(new win.Event('blur'));
  assert.strictEqual(ofType(posted, 'setChatSummary').length, 2);
  assert.strictEqual(headerTitle(win, 'A').textContent, 'Blurred title');
  win.close();
  console.log('  ok - the pencil edits the chat summary');
}

function main() {
  testHeaderShowsLastTaskIcon();
  testHeaderFollowsTaskStatus();
  testNewestLaunchWinsAcrossPagesAndOrder();
  testLegacyFlatViewHasNoHeaders();
  testChevronFoldsAndHeaderOpensLastTask();
  testEventlessLastTaskResumesByChatId();
  testPencilEditsTheChatSummary();
  console.log('\n7 passed, 0 failed');
}

try {
  main();
} catch (e) {
  console.error(e);
  process.exit(1);
}
