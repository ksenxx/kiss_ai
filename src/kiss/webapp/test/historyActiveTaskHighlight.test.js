// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// End-to-end (JSDOM) tests for the history list's ACTIVE-TASK
// highlight in media/main.js: the row of the task the visible tab
// shows carries `.history-active-task`, its chat panel carries
// `.history-active-chat`, and the row (or, while the panel is folded,
// the chat's header) is scrolled into view.  One panel unfolds on its
// own: that of the chat on screen while its tab runs a task, which
// carries `.history-active-running` with the row of the task that
// runs; every other fold is the user's alone.  The task the page shows
// is read from the visible tab itself: its task_settings event, its
// chat binding (tabs_state) and whether it runs (status), re-read on
// every tab switch.
//
// Covered behavior:
//  - the visible tab's task highlights the row of that very task and
//    its chat panel, leaves every panel folded, and scrolls the chat's
//    header into view once;
//  - a tab bound to a chat that names no task yet falls back to the
//    chat's newest row;
//  - a task shown BEFORE the history lands is applied (and scrolled
//    to) when the rows arrive;
//  - the identical-refresh fast path and a changed-data rebuild both
//    keep the highlight and scroll nothing (the list stays where the
//    user left it); rows asked with another search are another view,
//    which goes to the row of the task on screen;
//  - another view (another search, though it finds the rows on
//    screen, or another grouping) starts at the list's top, and goes
//    to the row of the task on screen unless the user is at the list;
//    the list built again while a search is on its way shows the view
//    it showed, and the search's answer is another;
//  - while the user is at the list (their last key, press, turn of the
//    wheel or touch was in it) a task that comes on screen is marked
//    and nothing scrolls, and a scroll that was still to come is
//    dropped; a key, press, wheel or touch elsewhere gives the list
//    back;
//  - a named task without a loaded row highlights no row (another
//    task must not pass for it) but still highlights its chat;
//  - a panel the user unfolded stays unfolded across moves away and
//    back and across rebuilds (the row is the scroll target); a panel
//    the user folded stays folded (the header stands in);
//  - a task that runs in no tab on screen does not unfold its chat's
//    panel;
//  - the task the tab on screen runs unfolds its chat's panel and
//    marks the chat and its own row as running, until the user folds
//    the panel or another chat comes on screen; its end takes the
//    marks away and scrolls nothing;
//  - a row the filters hide is marked but its scroll waits for the
//    filter change that shows it;
//  - a fresh tab (no chat, no task) clears both highlights;
//  - the page paints its in-page list from its own tabs (task_settings,
//    tab switches).

'use strict';

const assert = require('assert');
const {
  makePage: makeChatPage,
  send,
  stubRaf,
  fakeMatchMedia,
  ofType,
  sendEmptyWorkDir,
} = require('./simplify2_harness');
const {
  gatewaySession,
  answerHistory: sendHistory,
  chatHeader: header,
  pressFilterOption,
  rowByTitle,
} = require('./history_helpers');

function makePage() {
  // jsdom has no scrollIntoView: record every call and its target.
  const scrolled = [];
  const {win, posted} = makeChatPage({
    bodyClass: 'remote-chat',
    extraScripts: ['marked.min.js'],
    beforeScripts(win) {
      win.Element.prototype.scrollIntoView = function () {
        scrolled.push(this);
      };
      stubRaf(win);
      fakeMatchMedia(win, false);
    },
  });
  return {win, posted, scrolled};
}

/** A booted page with the Chats drawer open (which asks for history). */
function boot() {
  const made = makePage();
  sendEmptyWorkDir(made.win);
  made.win.document.getElementById('menu-btn').click();
  return made;
}

/**
 * The visible tab shows task *taskId* of chat *chatId*: the daemon's
 * task_settings event for the tab, as a replay or a live task sends it.
 */
function showTask(win, chatId, taskId) {
  send(win, {
    type: 'task_settings',
    tabId: win._testApi.getActiveTabId(),
    taskId: String(taskId),
    settings: {model: 'm', chat_id: chatId, task_id: taskId, start_ts: 1},
  });
}

/**
 * Bring a tab bound to *chatId* that names no task yet on screen: the
 * daemon's tabs_state binds a second tab to the chat, and the Chats
 * panel's pick switches to it.
 */
function showChatWithoutTask(win, chatId) {
  const tabId = 'bound-' + chatId;
  const tabs = Array.from(win._testApi.openTabs(), t => ({
    tabId: t.id,
    chatId: t.backendChatId || '',
    title: t.title || '',
    workDir: '',
  }));
  tabs.push({tabId, chatId, title: chatId, workDir: ''});
  send(win, {type: 'tabs_state', tabs});
  win._testApi.switchToTab(tabId);
  assert.strictEqual(win._testApi.getActiveTabId(), tabId);
}

// Two chats, three tasks, newest first as the daemon sends them.
function threeSessions() {
  return [
    gatewaySession({
      id: 'chat-2',
      task_id: 3,
      title: 'chat two',
      preview: 'chat two',
      timestamp: 1_700_000_300,
    }),
    gatewaySession({
      id: 'chat-1',
      task_id: 2,
      title: 'chat one, second',
      preview: 'chat one, second',
      timestamp: 1_700_000_200,
    }),
    gatewaySession({
      id: 'chat-1',
      task_id: 1,
      title: 'chat one, first',
      preview: 'chat one, first',
      timestamp: 1_700_000_100,
    }),
  ];
}

function rows(win) {
  return Array.from(
    win.document.querySelectorAll('#history-list .running-item'),
  );
}

// Rows carry no ids of their own: they sit under their chat's group in
// the daemon's order (newest first), the same order as threeSessions().
function rowFor(win, chatId, taskId) {
  const ownTasks = threeSessions()
    .filter(s => s.id === chatId)
    .map(s => s.task_id);
  const idx = ownTasks.indexOf(taskId);
  const row = group(win, chatId).querySelectorAll('.running-item')[idx];
  assert.ok(idx >= 0 && row, `row for ${chatId}/${taskId} must exist`);
  return row;
}

function highlighted(win) {
  return rows(win).filter(r => r.classList.contains('history-active-task'));
}

function group(win, chatId) {
  const g = win.document.querySelector(
    `#history-list .history-chat-group[data-chat-id="${chatId}"]`,
  );
  assert.ok(g, `group for ${chatId} must exist`);
  return g;
}

function collapsed(win, chatId) {
  return group(win, chatId).classList.contains('collapsed');
}

function activeChat(win, chatId) {
  return group(win, chatId).classList.contains('history-active-chat');
}

function chevron(win, chatId) {
  return header(win, chatId).querySelector('.history-chat-collapse');
}

function clickChevron(win, chatId) {
  chevron(win, chatId).dispatchEvent(
    new win.MouseEvent('click', {bubbles: true, cancelable: true}),
  );
}

function testVisibleTaskHighlightsAndScrolls() {
  const {win, posted, scrolled} = boot();
  sendHistory(win, posted, threeSessions());
  assert.strictEqual(highlighted(win).length, 0, 'nothing highlighted yet');
  assert.ok(
    !activeChat(win, 'chat-1') && !activeChat(win, 'chat-2'),
    'no chat highlighted yet',
  );
  assert.ok(
    collapsed(win, 'chat-1') && collapsed(win, 'chat-2'),
    'idle chats start collapsed',
  );
  scrolled.length = 0;

  showTask(win, 'chat-1', 2);
  const row = rowFor(win, 'chat-1', 2);
  assert.deepStrictEqual(
    highlighted(win),
    [row],
    'only the shown task is highlighted',
  );
  assert.ok(activeChat(win, 'chat-1'), 'the shown chat is highlighted');
  assert.ok(!activeChat(win, 'chat-2'), 'the other chat is not');
  assert.ok(
    collapsed(win, 'chat-1') && collapsed(win, 'chat-2'),
    'the shown chat does not unfold on its own',
  );
  assert.deepStrictEqual(
    scrolled,
    [header(win, 'chat-1')],
    'the folded chat\u2019s header is scrolled into view once',
  );

  // The same settings again change nothing and scroll nothing.
  showTask(win, 'chat-1', 2);
  assert.strictEqual(
    scrolled.length,
    1,
    'a repeated repaint does not scroll again',
  );

  // A named task without a loaded row: no other row passes for it,
  // but its chat is highlighted and the previous chat is not.
  showTask(win, 'chat-2', 999);
  assert.strictEqual(
    highlighted(win).length,
    0,
    'no stand-in for a named task',
  );
  assert.ok(activeChat(win, 'chat-2'), 'the shown chat is highlighted');
  assert.ok(!activeChat(win, 'chat-1'), 'the previous chat no longer');
  assert.ok(
    collapsed(win, 'chat-1') && collapsed(win, 'chat-2'),
    'both chats stay collapsed',
  );
  assert.strictEqual(scrolled.length, 1, 'nothing to scroll to');

  // A chat that names no task yet: its newest row stands in.
  showChatWithoutTask(win, 'chat-2');
  const newest = rowFor(win, 'chat-2', 3);
  assert.deepStrictEqual(highlighted(win), [newest]);
  assert.strictEqual(scrolled.length, 2);
  assert.strictEqual(scrolled[1], header(win, 'chat-2'));

  // A fresh tab (no chat, no task) clears both highlights.
  win._testApi.createNewTab();
  assert.strictEqual(highlighted(win).length, 0);
  assert.ok(!activeChat(win, 'chat-1') && !activeChat(win, 'chat-2'));
  assert.ok(collapsed(win, 'chat-2'), 'still collapsed');
  assert.strictEqual(scrolled.length, 2, 'nothing to scroll to');
  win.close();
  console.log(
    'PASS the visible task highlights its row and chat and scrolls once',
  );
}

function testTaskBeforeHistoryAppliesOnRender() {
  const {win, posted, scrolled} = boot();
  showTask(win, 'chat-1', 1);
  assert.strictEqual(rows(win).length, 0, 'no rows yet');
  scrolled.length = 0;
  sendHistory(win, posted, threeSessions());
  const row = rowFor(win, 'chat-1', 1);
  assert.deepStrictEqual(highlighted(win), [row]);
  assert.ok(activeChat(win, 'chat-1') && !activeChat(win, 'chat-2'));
  assert.ok(collapsed(win, 'chat-1'), 'the panel is still folded');
  assert.deepStrictEqual(
    scrolled,
    [header(win, 'chat-1')],
    'the pending scroll lands with the rows, on the folded chat\u2019s header',
  );
  win.close();
  console.log('PASS a task shown ahead of the history is applied on render');
}

function testRefreshAndRebuildKeepHighlight() {
  const {win, posted, scrolled} = boot();
  sendHistory(win, posted, threeSessions());
  showTask(win, 'chat-1', 1);
  // The user unfolds the chat: the row itself becomes the scroll
  // target from here on.
  clickChevron(win, 'chat-1');
  assert.ok(!collapsed(win, 'chat-1'));
  const before = rowFor(win, 'chat-1', 1);
  scrolled.length = 0;

  // Identical data: the fast path keeps the very same row elements.
  send(win, {type: 'tasks_updated'});
  sendHistory(win, posted, threeSessions());
  assert.strictEqual(
    rowFor(win, 'chat-1', 1),
    before,
    'fast path kept the row',
  );
  assert.deepStrictEqual(highlighted(win), [before]);
  assert.ok(activeChat(win, 'chat-1'), 'the chat highlight is kept');
  assert.strictEqual(
    scrolled.length,
    0,
    'an identical refresh does not scroll',
  );

  // Changed data: the list is rebuilt for the view it showed.  The
  // fresh row is highlighted and nothing is scrolled into view: the
  // list stays where the user left it.
  const changed = threeSessions();
  changed[0].tokens = 4242;
  send(win, {type: 'tasks_updated'});
  sendHistory(win, posted, changed);
  const after = rowFor(win, 'chat-1', 1);
  assert.notStrictEqual(after, before, 'the row was rebuilt');
  assert.deepStrictEqual(highlighted(win), [after]);
  assert.ok(activeChat(win, 'chat-1') && !activeChat(win, 'chat-2'));
  assert.ok(!collapsed(win, 'chat-1'), 'the user\u2019s unfold survives');
  assert.deepStrictEqual(
    scrolled,
    [],
    'a rebuild of the same view scrolls nothing',
  );

  // Rows asked with another search are another view of the list: it
  // starts at its top and goes to the row of the task on screen.
  const search = win.document.getElementById('history-search');
  search.value = 'chat one';
  search.dispatchEvent(new win.Event('input', {bubbles: true}));
  sendHistory(win, posted, threeSessions().slice(1));
  const found = rowFor(win, 'chat-1', 1);
  assert.notStrictEqual(found, after, 'the search built its own rows');
  assert.deepStrictEqual(highlighted(win), [found]);
  assert.deepStrictEqual(scrolled, [found], 'a new view goes to the row');
  win.close();
  console.log('PASS refreshes and rebuilds keep the highlight');
}

function testTheListIsTheUsersWhileTheyAreAtIt() {
  const {win, posted, scrolled} = boot();
  sendHistory(win, posted, threeSessions());
  // The user unfolds the chat so the row (not the header) is the
  // scroll target.
  clickChevron(win, 'chat-1');
  showTask(win, 'chat-1', 1);
  scrolled.length = 0;
  const box = win.document.getElementById('task-input');
  const events = {
    keydown: () => new win.KeyboardEvent('keydown', {bubbles: true, key: 'Shift'}),
    mousedown: () => new win.MouseEvent('mousedown', {bubbles: true}),
    wheel: () => new win.WheelEvent('wheel', {bubbles: true}),
    touchstart: () => new win.TouchEvent('touchstart', {bubbles: true}),
  };
  const gesture = (target, type) => target.dispatchEvent(events[type]());
  let task = 1;
  for (const type of Object.keys(events)) {
    // At the list: the task that comes on screen is marked, and the
    // list stays where the user has it.
    gesture(rowFor(win, 'chat-1', task), type);
    task = 3 - task;
    showTask(win, 'chat-1', task);
    assert.deepStrictEqual(highlighted(win), [rowFor(win, 'chat-1', task)]);
    assert.deepStrictEqual(scrolled, [], type + ' in the list keeps it');
    // A task that begins to run there asks for no scroll either.
    tabRuns(win, true);
    tabRuns(win, false);
    assert.deepStrictEqual(scrolled, [], type + ': a run scrolls nothing');
    // Away from the list: the next task is scrolled to again.
    gesture(box, type);
    task = 3 - task;
    showTask(win, 'chat-1', task);
    assert.deepStrictEqual(
      scrolled,
      [rowFor(win, 'chat-1', task)],
      type + ' elsewhere gives the list back',
    );
    scrolled.length = 0;
  }

  // A scroll that waits (its row is hidden by a filter) is dropped
  // once the user is at the list: the filter that shows the row again
  // moves nothing.
  const completedBox = win.document.getElementById('hf-completed');
  completedBox.checked = false;
  completedBox.dispatchEvent(new win.Event('change', {bubbles: true}));
  task = 3 - task;
  showTask(win, 'chat-1', task);
  assert.deepStrictEqual(scrolled, [], 'the hidden row waits');
  gesture(group(win, 'chat-2'), 'wheel');
  completedBox.checked = true;
  completedBox.dispatchEvent(new win.Event('change', {bubbles: true}));
  assert.strictEqual(rowFor(win, 'chat-1', task).style.display, '');
  assert.deepStrictEqual(scrolled, [], 'the wait ended with the user\u2019s wheel');
  win.close();
  console.log('PASS the list is the user\u2019s to place while they are at it');
}

function testAnotherViewStartsAtItsTop() {
  const {win, posted, scrolled} = boot();
  sendHistory(win, posted, threeSessions());
  // The user unfolds the chat so the row (not the header) is the
  // scroll target.
  clickChevron(win, 'chat-1');
  showTask(win, 'chat-1', 1);
  const list = win.document.getElementById('history-list');
  const search = win.document.getElementById('history-search');
  const type = text => {
    search.value = text;
    search.dispatchEvent(new win.Event('input', {bubbles: true}));
  };
  // jsdom lays nothing out: the list is where the test leaves it.
  const leaveListAt = top => {
    list.scrollTop = top;
    scrolled.length = 0;
  };
  const found = threeSessions().slice(1);

  // The answer to a search lands when the user has turned to the
  // list: its rows start at the list's top, and nothing goes to the
  // row of the task on screen.
  leaveListAt(300);
  type('chat one');
  list.dispatchEvent(new win.WheelEvent('wheel', {bubbles: true}));
  sendHistory(win, posted, found);
  assert.strictEqual(list.scrollTop, 0, 'another view starts at its top');
  assert.deepStrictEqual(scrolled, [], 'the list is the user\u2019s');

  // A search that finds the very rows on screen keeps them, and is
  // another view all the same: the user elsewhere, it goes to the row.
  search.dispatchEvent(new win.MouseEvent('mousedown', {bubbles: true}));
  leaveListAt(300);
  const kept = rowFor(win, 'chat-1', 1);
  type('chat o');
  sendHistory(win, posted, found);
  assert.strictEqual(rowFor(win, 'chat-1', 1), kept, 'the rows are kept');
  assert.strictEqual(list.scrollTop, 0);
  assert.deepStrictEqual(scrolled, [kept]);

  // So is another grouping of the rows the list holds.
  leaveListAt(300);
  pressFilterOption(win, 'group', 'None');
  assert.strictEqual(list.scrollTop, 0);
  assert.deepStrictEqual(scrolled, [rowByTitle(win, 'chat one, first')]);

  // The list built again while a search is on its way shows the rows
  // of the search before it: the answer, when it lands, is another
  // view.
  type('chat one');
  pressFilterOption(win, 'group', 'Chat');
  leaveListAt(300);
  found[0].tokens = 7;
  sendHistory(win, posted, found);
  assert.strictEqual(list.scrollTop, 0);
  assert.deepStrictEqual(scrolled, [rowFor(win, 'chat-1', 1)]);
  win.close();
  console.log('PASS another view starts at the top of the list');
}

function testFoldIsTheUsersAlone() {
  const {win, posted, scrolled} = boot();
  sendHistory(win, posted, threeSessions());
  showTask(win, 'chat-1', 2);
  assert.ok(collapsed(win, 'chat-1'), 'folded while on screen');

  // The user unfolds the chat they look at.
  clickChevron(win, 'chat-1');
  assert.ok(!collapsed(win, 'chat-1'), 'the user unfolded the chat');

  // Moving to another chat and back leaves the unfold alone; the
  // row itself is the scroll target.
  showTask(win, 'chat-2', 3);
  assert.ok(!collapsed(win, 'chat-1'), 'moving away keeps the unfold');
  assert.ok(collapsed(win, 'chat-2'), 'the chat moved to stays folded');
  assert.ok(activeChat(win, 'chat-2') && !activeChat(win, 'chat-1'));
  scrolled.length = 0;
  showTask(win, 'chat-1', 1);
  assert.ok(!collapsed(win, 'chat-1'), 'moving back keeps the unfold');
  const row = rowFor(win, 'chat-1', 1);
  assert.deepStrictEqual(highlighted(win), [row]);
  assert.ok(activeChat(win, 'chat-1') && !activeChat(win, 'chat-2'));
  assert.strictEqual(scrolled.length, 1);
  assert.strictEqual(scrolled[0], row, 'the row itself is scrolled to');

  // The user folds it again while looking at it: a rebuild keeps the
  // fold and, the view being the same, scrolls nothing.
  clickChevron(win, 'chat-1');
  assert.ok(collapsed(win, 'chat-1'), 'the user folded the chat');
  scrolled.length = 0;
  const changed = threeSessions();
  changed[2].cost = 1.5;
  send(win, {type: 'tasks_updated'});
  sendHistory(win, posted, changed);
  assert.ok(collapsed(win, 'chat-1'), 'the fold survives a rebuild');
  assert.deepStrictEqual(highlighted(win), [rowFor(win, 'chat-1', 1)]);
  assert.ok(activeChat(win, 'chat-1'));
  assert.deepStrictEqual(scrolled, [], 'the same view built again scrolls nothing');

  // Moving away and back no longer unfolds it either: the header is
  // scrolled to, the highlighted row being hidden inside.
  showTask(win, 'chat-2', 3);
  scrolled.length = 0;
  showTask(win, 'chat-1', 2);
  assert.ok(collapsed(win, 'chat-1'), 'moving back keeps the fold');
  assert.deepStrictEqual(highlighted(win), [rowFor(win, 'chat-1', 2)]);
  assert.deepStrictEqual(
    scrolled,
    [header(win, 'chat-1')],
    'the header stands in for the hidden row',
  );
  win.close();
  console.log('PASS folding and unfolding a chat is the user\u2019s alone');
}

function testRunningTaskDoesNotUnfold() {
  const {win, posted} = boot();
  showTask(win, 'chat-1', 2);
  const running = threeSessions();
  running[1].is_running = true;
  sendHistory(win, posted, running);
  assert.strictEqual(
    group(win, 'chat-1').dataset.hasRunning,
    '1',
    'the chat is marked running for the Running section',
  );
  assert.ok(collapsed(win, 'chat-1'), 'a task of no tab on screen does not unfold');
  assert.ok(activeChat(win, 'chat-1'), 'the chat is highlighted');
  assert.ok(
    !group(win, 'chat-1').classList.contains('history-active-running'),
    'the tab on screen runs nothing: no running mark',
  );
  assert.deepStrictEqual(highlighted(win), [rowFor(win, 'chat-1', 2)]);

  // The user unfolds it; the task finishing (a rebuild) keeps that.
  clickChevron(win, 'chat-1');
  assert.ok(!collapsed(win, 'chat-1'));
  send(win, {type: 'tasks_updated'});
  sendHistory(win, posted, threeSessions());
  assert.ok(!collapsed(win, 'chat-1'), 'the user\u2019s unfold stands');
  assert.ok(collapsed(win, 'chat-2'), 'the other chat is folded');
  win.close();
  console.log('PASS a task that runs in no tab on screen leaves the fold to the user');
}

/** The tab on screen begins (true) or ceases to run a task. */
function tabRuns(win, running) {
  send(win, {type: 'status', running, tabId: win._testApi.getActiveTabId()});
}

function testRunningTabUnfoldsItsChat() {
  const {win, posted, scrolled} = boot();
  const running = threeSessions();
  running[1].is_running = true;
  sendHistory(win, posted, running);
  /** Which of chat-1's panel and the rows of its tasks 2 and 1 carry the running mark. */
  const marks = () =>
    [group(win, 'chat-1'), rowFor(win, 'chat-1', 2), rowFor(win, 'chat-1', 1)].map(el =>
      el.classList.contains('history-active-running'),
    );

  // A task starts in a tab that names no chat yet: nothing unfolds.
  // The daemon then names the chat and the task: the chat's panel
  // unfolds, the chat and the row of the task that runs carry the
  // running mark, and the row comes into view.
  tabRuns(win, true);
  sendHistory(win, posted, running);
  assert.ok(collapsed(win, 'chat-1') && collapsed(win, 'chat-2'));
  scrolled.length = 0;
  showTask(win, 'chat-1', 2);
  assert.ok(!collapsed(win, 'chat-1'), 'the running task unfolds its chat');
  assert.ok(collapsed(win, 'chat-2'), 'no other chat unfolds');
  assert.deepStrictEqual(marks(), [true, true, false]);
  assert.deepStrictEqual(scrolled, [rowFor(win, 'chat-1', 2)]);
  // Another task of the chat on screen, which does not run: the chat
  // keeps the mark, the row shown has none.
  showTask(win, 'chat-1', 1);
  assert.deepStrictEqual(highlighted(win), [rowFor(win, 'chat-1', 1)]);
  assert.deepStrictEqual(marks(), [true, false, false]);
  showTask(win, 'chat-1', 2);

  // The user folds another chat's panel, then this one: this fold is
  // theirs from then on, through the list's refreshes, and the folded
  // header keeps the mark.
  clickChevron(win, 'chat-2');
  clickChevron(win, 'chat-2');
  assert.ok(!collapsed(win, 'chat-1'), 'folding another chat releases nothing');
  clickChevron(win, 'chat-1');
  send(win, {type: 'tasks_updated'});
  running[2].cost = 1.5;
  sendHistory(win, posted, running);
  assert.ok(collapsed(win, 'chat-1'), 'the user\u2019s fold stands while the task runs');
  assert.deepStrictEqual(marks(), [true, true, false]);

  // The task ends: the marks go, and the list stays where the user
  // scrolled it.
  scrolled.length = 0;
  tabRuns(win, false);
  assert.deepStrictEqual(marks(), [false, false, false]);
  assert.deepStrictEqual(scrolled, [], 'the end of a task scrolls nothing');
  assert.ok(activeChat(win, 'chat-1'), 'the chat is still the one on screen');
  win.close();

  // A panel the running task unfolded stays so when the task ends,
  // and folds again when another chat comes on screen: one whose tab
  // runs nothing, which stays folded.
  const next = boot();
  sendHistory(next.win, next.posted, running);
  showTask(next.win, 'chat-1', 2);
  tabRuns(next.win, true);
  assert.ok(!collapsed(next.win, 'chat-1'));
  tabRuns(next.win, false);
  assert.ok(!collapsed(next.win, 'chat-1'), 'the end of the task folds nothing');
  showTask(next.win, 'chat-2', 3);
  assert.ok(collapsed(next.win, 'chat-1'), 'the unfold was the task\u2019s, not the user\u2019s');
  assert.ok(collapsed(next.win, 'chat-2'));
  next.win.close();
  console.log('PASS the task the tab on screen runs unfolds and marks its chat');
}

function testFilteredRowWaitsForTheFilter() {
  const {win, posted, scrolled} = boot();
  sendHistory(win, posted, threeSessions());
  // The user unfolds the chat so the row (not the header) is the
  // scroll target.
  clickChevron(win, 'chat-1');
  const completedBox = win.document.getElementById('hf-completed');
  completedBox.checked = false;
  completedBox.dispatchEvent(new win.Event('change', {bubbles: true}));
  const row = rowFor(win, 'chat-1', 1);
  assert.strictEqual(
    row.style.display,
    'none',
    'the filter hides completed tasks',
  );

  scrolled.length = 0;
  showTask(win, 'chat-1', 1);
  assert.deepStrictEqual(highlighted(win), [row], 'the hidden row is marked');
  assert.strictEqual(scrolled.length, 0, 'a hidden row is not scrolled to');

  // Showing completed tasks again lands the pending scroll.
  completedBox.checked = true;
  completedBox.dispatchEvent(new win.Event('change', {bubbles: true}));
  assert.strictEqual(row.style.display, '');
  assert.strictEqual(scrolled.length, 1);
  assert.strictEqual(scrolled[0], row, 'the scroll waited for the filter');
  win.close();
  console.log(
    'PASS a filtered-out row is scrolled to once the filter shows it',
  );
}

function testPagePaintsFromOwnTabs() {
  const {win, posted, scrolled} = makePage();
  sendEmptyWorkDir(win);
  const mine = ofType(posted, 'ready')[0].tabId;
  send(win, {
    type: 'tabs_state',
    tabs: [
      {tabId: mine, chatId: 'chat-1', title: 'one', workDir: ''},
      {tabId: 'other-1', chatId: 'chat-2', title: 'two', workDir: ''},
    ],
  });
  win.document.getElementById('menu-btn').click();
  sendHistory(win, posted, threeSessions());
  // The visible tab is bound to chat-1 but names no task yet: the
  // chat's newest row stands in.
  assert.deepStrictEqual(highlighted(win), [rowFor(win, 'chat-1', 2)]);

  send(win, {
    type: 'task_settings',
    tabId: mine,
    taskId: '1',
    settings: {model: 'm', chat_id: 'chat-1', task_id: 1, start_ts: 1},
  });
  const own = rowFor(win, 'chat-1', 1);
  assert.deepStrictEqual(
    highlighted(win),
    [own],
    'the tab\u2019s own task takes over',
  );
  assert.ok(
    scrolled.includes(header(win, 'chat-1')),
    'the folded chat\u2019s header is scrolled into view',
  );
  assert.ok(activeChat(win, 'chat-1') && !activeChat(win, 'chat-2'));
  assert.ok(collapsed(win, 'chat-1') && collapsed(win, 'chat-2'));

  // Switching to the other chat (the Chats panel's pick) follows it.
  win._testApi.switchToTab('other-1');
  assert.deepStrictEqual(highlighted(win), [rowFor(win, 'chat-2', 3)]);
  assert.ok(activeChat(win, 'chat-2') && !activeChat(win, 'chat-1'));
  assert.ok(collapsed(win, 'chat-1') && collapsed(win, 'chat-2'));
  win.close();
  console.log('PASS the page paints its in-page list from its own tabs');
}

function main() {
  testVisibleTaskHighlightsAndScrolls();
  testTaskBeforeHistoryAppliesOnRender();
  testRefreshAndRebuildKeepHighlight();
  testTheListIsTheUsersWhileTheyAreAtIt();
  testAnotherViewStartsAtItsTop();
  testFoldIsTheUsersAlone();
  testRunningTaskDoesNotUnfold();
  testRunningTabUnfoldsItsChat();
  testFilteredRowWaitsForTheFilter();
  testPagePaintsFromOwnTabs();
  console.log('historyActiveTaskHighlight: all tests passed');
}

try {
  main();
} catch (err) {
  console.error(err && err.stack ? err.stack : err);
  process.exit(1);
}
