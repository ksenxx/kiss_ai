// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// End-to-end (JSDOM) tests for the chat tab's status dot after a task
// whose Result panel says "Status: FAILED".
//
// The daemon's terminal `task_done` event used to carry no `success`
// field (server/task_runner.py broadcast `{type, tabId, startTs,
// endTs}`); the verdict lived only on the `result` event that precedes
// it.  main.js recorded that verdict (`tab.lastTaskFailed = true` in
// streamEnd) and then, one event later, `markTabDone(tabId,
// ev.success === false)` overwrote it with `false` -- so a live failed
// task ended with a green dot while the same task reopened from history
// (a `task_events` replay, which no `task_done` follows) showed a red
// one.  These tests pin the live sequence, the replay, and the reset of
// the flag when a tab replays a DIFFERENT task than the one it last
// flagged.  Since 2026-09-19 task_done also carries the agent's own
// `success` verdict; both spellings of the sequence must agree.

'use strict';

const assert = require('assert');
const harness = require('./simplify2_harness');
const {tabEl} = require('./subagent_tab_helpers');

const {send} = harness;

// The sourceURL is what audit0902_main_tab_fail_dot.coverage.js keys on.
function makePage() {
  return harness.makePage({sourceUrl: 'audit0902-faildot-main.js'});
}

// The chat's entry on the group strip (#tab-list). Only the chat on
// screen is rendered there: a background chat has no entry anywhere, so
// a test reads its dot by bringing it on screen first (switchToTab is the
// Chats-panel pick and retires nothing).
function tabStrip(win, tabId) {
  const el = tabEl(win, tabId);
  assert.ok(el, `tab ${tabId} must be the chat on screen`);
  return el;
}

function dotOf(win, tabId) {
  const strip = tabStrip(win, tabId);
  if (strip.querySelector('.chat-tab-fail')) return 'fail';
  if (strip.querySelector('.chat-tab-stopped')) return 'stopped';
  if (strip.querySelector('.chat-tab-ok')) return 'ok';
  if (strip.querySelector('.chat-tab-spinner')) return 'running';
  return 'none';
}

// Whether *tabId* is running, on screen (spinner on the strip) or not
// (the tab record, the only view of a background chat).
function isRunning(win, tabId) {
  if (tabEl(win, tabId)) return dotOf(win, tabId) === 'running';
  const rec = win._testApi.openTabs().find(t => t.id === tabId);
  assert.ok(rec, `tab ${tabId} must be open`);
  return rec.isRunning;
}

// The daemon's live sequence for one task in *tabId*, exactly as
// commands.py / task_runner.py / json_printer.py broadcast it.
function runTask(win, tabId, taskId, success, doneVerdict = false) {
  send(win, {type: 'setTaskText', text: 'do the thing', tabId});
  send(win, {type: 'clear', chat_id: 'chat-' + tabId, tabId});
  send(win, {
    type: 'status',
    running: true,
    tabId,
    startTs: Date.now() - 1000,
    taskId,
  });
  assert.ok(isRunning(win, tabId), 'the tab is running');
  send(win, {type: 'text_delta', text: 'working', tabId, taskId});
  send(win, {type: 'text_end', tabId, taskId});
  send(win, {
    type: 'result',
    text: success ? 'done' : 'it broke',
    summary: success ? '<p>done</p>' : '<p>it broke</p>',
    success,
    is_continue: false,
    total_tokens: 10,
    cost: '$0.0001',
    step_count: 1,
    tabId,
    taskId,
  });
  // Older daemons send task_done with NO success field; current ones
  // stamp the agent's verdict on it.
  const done = {
    type: 'task_done',
    tabId,
    startTs: Date.now() - 1000,
    endTs: Date.now(),
  };
  if (doneVerdict) done.success = success;
  send(win, done);
  send(win, {type: 'status', running: false, tabId, taskId});
}

function testLiveFailedTaskShowsRedDot() {
  const {win} = makePage();
  const tabId = win._testApi.getActiveTabId();
  runTask(win, tabId, 'task-1', false);
  const status = win.document.querySelector('#output .rc-status-fail');
  assert.ok(status, 'precondition: the Result panel says FAILED');
  // The status line is styled by its classes alone: an inline style
  // would beat every stylesheet.
  assert.strictEqual(status.className, 'rc-status rc-status-fail');
  assert.strictEqual(status.getAttribute('style'), null);
  assert.strictEqual(
    dotOf(win, tabId),
    'fail',
    'a task whose result reports success:false ends with the red dot',
  );
  win.close();
  console.log('  ok - live failed task shows the red dot');
}

function testTaskDoneVerdictAgreesWithResult() {
  const {win} = makePage();
  const tabId = win._testApi.getActiveTabId();
  runTask(win, tabId, 'task-1v', false, true);
  assert.strictEqual(
    dotOf(win, tabId),
    'fail',
    'task_done{success:false} after a failed result keeps the red dot',
  );
  runTask(win, tabId, 'task-2v', true, true);
  assert.strictEqual(
    dotOf(win, tabId),
    'ok',
    'task_done{success:true} after a successful result shows the green dot',
  );
  win.close();
  console.log('  ok - task_done verdict agrees with the result');
}

function testLiveSuccessfulTaskShowsGreenDot() {
  const {win} = makePage();
  const tabId = win._testApi.getActiveTabId();
  runTask(win, tabId, 'task-2', true);
  assert.strictEqual(dotOf(win, tabId), 'ok');
  // A later failed task in the same tab flips it; a later success
  // flips it back (the `clear` of each new task resets the flag).
  runTask(win, tabId, 'task-3', false);
  assert.strictEqual(dotOf(win, tabId), 'fail');
  runTask(win, tabId, 'task-4', true);
  assert.strictEqual(dotOf(win, tabId), 'ok');
  win.close();
  console.log('  ok - live successful task shows the green dot');
}

function testBackgroundFailedTaskShowsRedDot() {
  const {win} = makePage();
  const tabA = win._testApi.getActiveTabId();
  win._testApi.createNewTab();
  const tabB = win._testApi.getActiveTabId();
  // Tab A runs and fails while the user reads tab B. A background chat is
  // rendered nowhere, so its dot is read once the user picks it again.
  assert.strictEqual(win._testApi.getActiveTabId(), tabB);
  runTask(win, tabA, 'task-5', false);
  win._testApi.switchToTab(tabA);
  assert.strictEqual(
    dotOf(win, tabA),
    'fail',
    'a background tab keeps its failed verdict too',
  );
  win._testApi.switchToTab(tabB);
  assert.strictEqual(dotOf(win, tabB), 'none', 'tab B never ran a task');
  win.close();
  console.log('  ok - background failed task shows the red dot');
}

function testTerminalErrorStillWins() {
  const {win} = makePage();
  const tabId = win._testApi.getActiveTabId();
  send(win, {type: 'setTaskText', text: 'x', tabId});
  send(win, {type: 'clear', chat_id: 'chat-x', tabId});
  send(win, {type: 'status', running: true, tabId, startTs: Date.now()});
  send(win, {
    type: 'task_error',
    tabId,
    startTs: Date.now(),
    endTs: Date.now(),
  });
  send(win, {type: 'status', running: false, tabId});
  assert.strictEqual(
    dotOf(win, tabId),
    'fail',
    'task_error flags the tab without any result event',
  );
  win.close();
  console.log('  ok - task_error still flags the tab');
}

// The user's Stop ends a task with `task_stopped`: that task has not
// failed (it wore the red dot until 2026-12-23), and its dot is its
// own: the next task that fails wears the red one.
function testStoppedTaskIsNotAFailure() {
  const {win} = makePage();
  const tabId = win._testApi.getActiveTabId();
  send(win, {type: 'setTaskText', text: 'x', tabId});
  send(win, {type: 'clear', chat_id: 'chat-x', tabId});
  send(win, {type: 'status', running: true, tabId, startTs: Date.now()});
  // An end that names no tab is the end of the chat on screen.
  send(win, {type: 'task_stopped', startTs: Date.now(), endTs: Date.now()});
  send(win, {type: 'status', running: false, tabId});
  assert.strictEqual(dotOf(win, tabId), 'stopped');
  runTask(win, tabId, 'task-after-stop', false);
  assert.strictEqual(dotOf(win, tabId), 'fail');
  win.close();
  console.log('  ok - a stopped task is not flagged as failed');
}

function testReplayMirrorsTheReplayedTask() {
  const {win} = makePage();
  const tabId = win._testApi.getActiveTabId();
  runTask(win, tabId, 'task-6', false);
  assert.strictEqual(dotOf(win, tabId), 'fail');

  // The user reopens an OLDER, successful task of the chat in this
  // tab: the dot must describe what the tab now shows.
  send(win, {
    type: 'task_events',
    tabId,
    chat_id: 'chat-' + tabId,
    task_id: 'task-0',
    task: 'older task',
    events: [
      {type: 'text_delta', text: 'fine'},
      {type: 'text_end'},
      {type: 'result', text: 'done', success: true},
    ],
  });
  send(win, {type: 'status', running: false, tabId});
  assert.strictEqual(
    dotOf(win, tabId),
    'ok',
    'replaying a successful task clears the previous failure flag',
  );

  // And replaying a failed one flags it.
  send(win, {
    type: 'task_events',
    tabId,
    chat_id: 'chat-' + tabId,
    task_id: 'task-6',
    task: 'do the thing',
    events: [{type: 'result', text: 'it broke', success: false}],
  });
  send(win, {type: 'status', running: false, tabId});
  assert.strictEqual(dotOf(win, tabId), 'fail');

  // Background twin: a hidden tab replays a successful task.
  win._testApi.createNewTab();
  const tabB = win._testApi.getActiveTabId();
  send(win, {
    type: 'task_events',
    tabId,
    chat_id: 'chat-' + tabId,
    task_id: 'task-0',
    task: 'older task',
    events: [{type: 'result', text: 'done', success: true}],
  });
  send(win, {type: 'status', running: false, tabId});
  assert.strictEqual(win._testApi.getActiveTabId(), tabB);
  win._testApi.switchToTab(tabId);
  assert.strictEqual(
    dotOf(win, tabId),
    'ok',
    'a background replay of a successful task clears the flag too',
  );
  win.close();
  console.log('  ok - a replay mirrors the replayed task');
}

function main() {
  testLiveFailedTaskShowsRedDot();
  testTaskDoneVerdictAgreesWithResult();
  testLiveSuccessfulTaskShowsGreenDot();
  testBackgroundFailedTaskShowsRedDot();
  testTerminalErrorStillWins();
  testStoppedTaskIsNotAFailure();
  testReplayMirrorsTheReplayedTask();
  console.log('all audit0902 tab-fail-dot tests passed');
}

main();
