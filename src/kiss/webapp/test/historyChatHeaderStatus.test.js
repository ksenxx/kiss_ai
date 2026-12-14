// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

'use strict';

// The collapsible chat panel's header: the flat list has none, its
// fold button folds the panel while the rest of it opens the chat's
// last task, and its pencil edits the chat's summary.
// historyChatHeaderStatusIcon.test.js covers the status icon the
// header shows.  Runs with: node test/historyChatHeaderStatus.test.js

const assert = require('assert');
const {send, ofType, sendEmptyWorkDir} = require('./simplify2_harness');
const {key: keyIn} = require('./ui_antipattern_harness');
const {
  sendHistory,
  chatHeader: header,
  chatTabs,
  pressFilterOption,
} = require('./history_helpers');
const {
  makePage,
  openSidebar,
  makeRow,
  group,
  rowByTask,
  rowMark,
} = require('./historyChatHeaderStatus_helpers');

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
  // The click folds nothing; the task that runs in the chat on screen
  // holds its panel unfolded, so that it is found in the list
  // (historyActiveTaskHighlight.test.js).
  assert.ok(
    !a.classList.contains('collapsed'),
    'and the panel of the running chat is unfolded',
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
  testLegacyFlatViewHasNoHeaders();
  testChevronFoldsAndHeaderOpensLastTask();
  testEventlessLastTaskResumesByChatId();
  testPencilEditsTheChatSummary();
  console.log('\n4 passed, 0 failed');
}

try {
  main();
} catch (e) {
  console.error(e);
  process.exit(1);
}
