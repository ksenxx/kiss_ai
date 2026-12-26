// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

'use strict';

// The daemon broadcasts the followup_suggestion ("Suggested next") event
// only after the whole task lifecycle -- auto-commit and worktree merge --
// has finished (server/task_runner.py), which in production arrived 18 s
// after task_done.  When the task wrote a reports/**.html file, task_done
// asks the daemon for that report and the reply opens it in a content tab
// that takes focus, so by the time the bar arrives the task's own chat
// tab is in the background.  The page used to keep the bar only when the
// task tab was the active tab, so the live bar was silently lost.
//
// These end-to-end jsdom tests replay that sequence (the page parks the
// bar by tab, not by time, so no clock is involved) and check that the
// bar is parked in the task tab's own transcript and shown when the user
// returns to it, without leaking into any other tab and without being
// shown twice.  (A live bar on the still-active task tab is pinned by
// followupSuggestionClickCopies.test.js.)

const assert = require('assert');
const {makePage, send, click, clickTab} = require('./simplify2_harness');
const {
  writeReport,
  reportRequests,
  answerReport,
} = require('./subagent_tab_helpers');

function outputBars(win) {
  return Array.from(win.document.querySelectorAll('#output .followup-bar'));
}

function activeContentTab(win) {
  return win.document.querySelector('#tab-list .chat-tab.content-tab.active');
}

// A task in tab *tabId* writes an HTML report and finishes; the daemon
// answers the request task_done makes for the report, which opens as a
// content tab that takes focus.
function runTaskWithReport(win, posted, tabId, taskId) {
  send(win, {type: 'clear', chat_id: 'chat-' + taskId, tabId});
  send(win, {type: 'task_events', tabId, task_id: taskId});
  const file = 'reports/' + taskId + '/index.html';
  const body =
    '<!DOCTYPE html><html><body><h1>' + taskId + '</h1></body></html>';
  writeReport(win, file, body, {tabId, taskId});
  send(win, {type: 'task_done', success: true, tabId, taskId});
  answerReport(win, reportRequests(posted).pop(), body);
}

function lateFollowup(win, tabId, text) {
  send(win, {type: 'followup_suggestion', tabId, text});
}

const {test, report} = require('./ui_antipattern_harness').makeRunner();

test('a bar arriving after task_done survives the report tab taking focus', () => {
  const {win, posted} = makePage();
  const api = win._testApi;
  const taskTab = api.getActiveTabId();

  runTaskWithReport(win, posted, taskTab, 'task-late-QX01');
  assert.ok(
    activeContentTab(win),
    'task_done must have opened the report tab and made it active',
  );
  assert.notStrictEqual(
    api.getActiveTabId(),
    taskTab,
    'the task tab is now in the background',
  );

  lateFollowup(win, taskTab, 'late_next_step_QX01');
  assert.strictEqual(
    outputBars(win).length,
    0,
    'the bar must not be painted on the report surface',
  );

  clickTab(win, taskTab);
  const bars = outputBars(win);
  assert.strictEqual(
    bars.length,
    1,
    'BUG: the Suggested next bar that arrived while the report tab had ' +
      'focus was dropped instead of appended to the task tab transcript',
  );
  assert.ok(bars[0].textContent.includes('late_next_step_QX01'));
  // The bar follows the task's panels (the welcome screen div that
  // #output always keeps at its end is not a transcript entry).
  const panels = win.document.querySelectorAll('#output .collapsible');
  assert.ok(panels.length > 0, 'the transcript panels were restored too');
  assert.ok(
    panels[panels.length - 1].compareDocumentPosition(bars[0]) &
      win.Node.DOCUMENT_POSITION_FOLLOWING,
    'the bar must come after the last transcript panel',
  );

  // The bar keeps its click behaviour after being parked and restored.
  bars[0].dispatchEvent(new win.MouseEvent('click', {bubbles: true}));
  assert.strictEqual(
    win.document.getElementById('task-input').value,
    'late_next_step_QX01',
    'clicking the restored bar must copy the suggestion into the input',
  );
  win.close();
});

test('a late bar never leaks into an unrelated chat tab', () => {
  const {win, posted} = makePage();
  const api = win._testApi;
  const taskTab = api.getActiveTabId();
  runTaskWithReport(win, posted, taskTab, 'task-QX03');

  api.createNewTab();
  const otherTab = api.getActiveTabId();
  assert.notStrictEqual(otherTab, taskTab);
  send(win, {type: 'clear', chat_id: 'chat-other-QX03', tabId: otherTab});

  lateFollowup(win, taskTab, 'owner_only_QX03');
  assert.strictEqual(
    outputBars(win).length,
    0,
    'the other chat tab must not show the bar of a task it never ran',
  );

  clickTab(win, taskTab);
  assert.strictEqual(outputBars(win).length, 1, 'the owner tab shows its bar');
  assert.ok(outputBars(win)[0].textContent.includes('owner_only_QX03'));

  clickTab(win, otherTab);
  assert.strictEqual(
    outputBars(win).length,
    0,
    'switching back must not carry the bar into the other tab',
  );
  win.close();
});

test('a late bar for a closed tab is dropped without error', () => {
  const {win, posted} = makePage();
  const api = win._testApi;
  const taskTab = api.getActiveTabId();
  runTaskWithReport(win, posted, taskTab, 'task-QX04');
  api.createNewTab();
  const survivor = api.getActiveTabId();
  send(win, {type: 'clear', chat_id: 'chat-survivor-QX04', tabId: survivor});

  // The user leaves the task's idle chat for a new one ("+"), which
  // closes its tab, then goes on reading in the survivor.
  clickTab(win, taskTab);
  click(win, win.document.getElementById('new-chat-btn'));
  assert.ok(
    !api.openTabs().some(t => t.id === taskTab),
    'the task tab is closed',
  );
  clickTab(win, survivor);
  const open = api.openTabs().map(t => t.id);
  // jsdom reports a throwing message handler on the window, not to send().
  const errors = [];
  win.addEventListener('error', e => errors.push(e.message));

  lateFollowup(win, taskTab, 'orphan_QX04');
  assert.deepStrictEqual(errors, [], 'the late bar is dropped without error');
  assert.strictEqual(outputBars(win).length, 0, 'no tab owns the bar');
  assert.deepStrictEqual(
    api.openTabs().map(t => t.id),
    open,
    'the closed tab is not resurrected for its late bar',
  );
  assert.strictEqual(api.getActiveTabId(), survivor, 'the user stays put');
  assert.ok(
    !win.document.getElementById('output').textContent.includes('orphan_QX04'),
    'the bar text never reaches the survivor',
  );

  // An id no tab ever had is dropped the same way.
  lateFollowup(win, 'tab-that-never-was-QX04', 'unknown_QX04');
  assert.deepStrictEqual(errors, [], 'the unknown bar is dropped quietly');
  assert.strictEqual(outputBars(win).length, 0, 'no tab owns the bar');
  win.close();
});

report('followupLateAfterReportFocus');
