// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

'use strict';

const assert = require('assert');
const {makePage, send} = require('./simplify2_harness');

const TASK_ID = 'stopped-task-1';

/** The events of a task the user stopped: the daemon's failed `result`
 * precedes `task_stopped`. */
function stoppedTaskEvents() {
  return [
    {type: 'prompt', text: 'review the repo', ts: 1000, taskId: TASK_ID},
    {type: 'text_delta', delta: 'Looking at the repo…', ts: 1500, taskId: TASK_ID},
    {
      type: 'tool_call',
      name: 'run_parallel',
      extras: {tasks: '["review A", "review B"]'},
      ts: 2000,
      taskId: TASK_ID,
    },
    {
      type: 'result',
      text: 'Task stopped by user',
      success: false,
      total_tokens: 0,
      cost: '$0.0000',
      step_count: 0,
      ts: 2500,
      taskId: TASK_ID,
    },
    {type: 'task_stopped', ts: 3000},
    {type: 'followup_suggestion', text: 'Resume the stopped task.', ts: 3001},
  ];
}

function resultPanels(win) {
  return Array.from(win.document.querySelectorAll('.ev.rc'));
}

/** The card of a task the user stopped says so: a stop is not a
 * failure (the card read "Status: FAILED" until 2026-12-23, F06). */
function assertSaysStopped(panel) {
  const status = panel.querySelector('.rc-status');
  assert.strictEqual(status.textContent, 'Status: Stopped');
  assert.ok(
    !status.classList.contains('rc-status-fail'),
    'not the failure look',
  );
  assert.ok(
    panel.textContent.includes('Task stopped by user'),
    'the stop summary',
  );
}

function testHistoryReplayShowsStoppedResultPanel() {
  const {win} = makePage();
  send(win, {
    type: 'task_events',
    task: 'review the repo',
    task_id: TASK_ID,
    events: stoppedTaskEvents(),
  });
  const panels = resultPanels(win);
  assert.strictEqual(panels.length, 1, 'history replay must render 1 Result panel');
  assertSaysStopped(panels[0]);
  console.log('  ok - history replay renders the stopped-task Result panel');
}

function testLiveStopShowsResultPanel() {
  const {win} = makePage();
  // Live, the daemon stamps every copy of a task's events with the tab
  // it is for; a tab that owns no task takes nothing addressed by task
  // id alone (A32-1).
  const tabId = win._testApi.getActiveTabId();
  for (const ev of stoppedTaskEvents()) {
    send(win, Object.assign({tabId}, ev));
  }
  const panels = resultPanels(win);
  assert.strictEqual(panels.length, 1, 'live stop must render 1 Result panel');
  assertSaysStopped(panels[0]);
  console.log('  ok - live stop renders the stopped-task Result panel');
}

function testAdjacentTaskReplayShowsStoppedResultPanel() {
  const {win} = makePage();
  send(win, {
    type: 'task_events',
    task: 'current task',
    task_id: 'current-1',
    events: [
      {type: 'prompt', text: 'current task', ts: 5000, taskId: 'current-1'},
      {
        type: 'result',
        summary: 'done',
        success: true,
        total_tokens: 1,
        cost: '$0.01',
        ts: 5001,
        taskId: 'current-1',
      },
    ],
  });
  send(win, {
    type: 'adjacent_task_events',
    direction: 'prev',
    task: 'review the repo',
    task_id: TASK_ID,
    events: stoppedTaskEvents(),
  });
  const adjacent = win.document.querySelector('.adjacent-task');
  assert.ok(adjacent, 'adjacent task block rendered');
  const panels = adjacent.querySelectorAll('.ev.rc');
  assert.strictEqual(
    panels.length,
    1,
    'adjacent-task replay must render the stopped-task Result panel',
  );
  assertSaysStopped(panels[0]);
  console.log('  ok - adjacent-task replay renders the stopped-task Result panel');
}

function main() {
  testHistoryReplayShowsStoppedResultPanel();
  testLiveStopShowsResultPanel();
  testAdjacentTaskReplayShowsStoppedResultPanel();
  console.log('stoppedTaskResultPanelReplay.test.js: all assertions passed.');
}

try {
  main();
  process.exit(0);
} catch (err) {
  console.error(err);
  process.exit(1);
}
