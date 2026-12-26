// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

'use strict';

const assert = require('assert');
const {
  makePage,
  send,
  clickTab,
  readyTabId,
  fakeGeometry,
  wheel,
  getAdjacent,
  historyTaskPage,
} = require('./simplify2_harness');

// A page past the welcome screen whose transcript is scrollable (the
// edge-overscroll logic reads scrollHeight/clientHeight only).
function setupPage() {
  const {win, posted} = makePage();
  const tabId = readyTabId(posted);
  win._testApi.hideWelcome();
  const O = win.document.getElementById('output');
  fakeGeometry(O, {sh: 3000, ch: 500});
  return {win, posted, tabId, O};
}

function testEarlyPromptPoisoning() {
  const {win, posted, tabId, O} = setupPage();
  // The daemon's run path: the prompt echo, then the 'clear' that
  // opens the new transcript, then the live stream.
  send(win, {type: 'setTaskText', text: 'My new task', tabId});
  send(win, {type: 'clear', tabId});
  send(win, {type: 'status', running: true, tabId});
  send(win, {type: 'system_prompt', text: 'sys', tabId, taskId: '', early: true});
  send(win, {type: 'prompt', text: 'My new task', tabId, taskId: '', early: true});
  send(win, {type: 'system_prompt', text: 'sys-real', tabId, taskId: '123'});
  send(win, {type: 'prompt', text: 'My new task', tabId, taskId: '123'});
  send(win, {type: 'system_output', text: 'working\n', tabId, taskId: '123'});
  send(win, {type: 'task_done', tabId, taskId: '123'});
  send(win, {type: 'status', running: false, tabId});
  O.scrollTop = 0;
  wheel(win, O, -50, 10);
  const adj = getAdjacent(posted);
  assert.ok(
    adj.length > 0,
    'overscroll after a live task with early taskId:"" prompts must still ' +
      'request the previous task (anchors were poisoned to "")',
  );
  assert.strictEqual(
    adj[0].taskId,
    '123',
    `getAdjacentTask must carry the REAL task id, got ${JSON.stringify(adj[0])}`,
  );
  assert.strictEqual(adj[0].direction, 'prev');
  win.close();
  console.log('PASS early-prompt taskId:"" does not poison adjacent anchors');
}

function testNoEmptyTaskIdRequest() {
  const {win, posted, tabId, O} = setupPage();
  // The daemon's run path: the prompt echo, then the 'clear' that
  // opens the new transcript, then the live stream.
  send(win, {type: 'setTaskText', text: 'My new task', tabId});
  send(win, {type: 'clear', tabId});
  send(win, {type: 'status', running: true, tabId});
  send(win, {type: 'system_prompt', text: 'sys', tabId, taskId: '', early: true});
  send(win, {type: 'prompt', text: 'My new task', tabId, taskId: '', early: true});
  O.scrollTop = 0;
  wheel(win, O, -50, 10);
  const bad = getAdjacent(posted).filter(
    (m) => m.taskId === '' || m.taskId === null || m.taskId === undefined,
  );
  assert.strictEqual(
    bad.length,
    0,
    'getAdjacentTask must never be posted with an empty/unknown taskId: ' +
      JSON.stringify(bad),
  );
  win.close();
  console.log('PASS no getAdjacentTask posted with empty taskId');
}

function testTaskEventsWithoutTitle() {
  const {win, posted, tabId, O} = setupPage();
  send(win, {
    type: 'task_events',
    tabId,
    chat_id: 'chat-1',
    task_id: '42',
    events: [{type: 'system_output', text: 'b\n'}],
  });
  O.scrollTop = 0;
  wheel(win, O, -50, 10);
  const adj = getAdjacent(posted);
  assert.ok(
    adj.length > 0 && adj[0].taskId === '42',
    'task_events with task_id but no task title must still allow ' +
      'adjacent overscroll; got ' + JSON.stringify(adj),
  );
  win.close();
  console.log('PASS task_events without task title still enables overscroll');
}

function testPrevRequestRenderAndChain() {
  const {win, posted, tabId, O} = historyTaskPage();
  O.scrollTop = 0;
  wheel(win, O, -50, 10);
  let adj = getAdjacent(posted);
  assert.ok(adj.length >= 1, 'wheel overscroll at top must request prev task');
  assert.strictEqual(adj[0].taskId, '42');
  assert.strictEqual(adj[0].direction, 'prev');
  send(win, {
    type: 'adjacent_task_events',
    tabId,
    direction: 'prev',
    task: 'Older task',
    task_id: '41',
    events: [
      {type: 'system_output', text: 'older\n'},
    ],
  });
  const cont = O.querySelector('.adjacent-task[data-task]');
  assert.ok(cont, 'adjacent task container must render after reply');
  O.scrollTop = 0;
  wheel(win, O, -50, 10);
  adj = getAdjacent(posted);
  assert.ok(adj.length >= 2, 'second overscroll must post another request');
  assert.strictEqual(
    adj[adj.length - 1].taskId,
    '41',
    'chained overscroll must use the newly loaded oldest task id',
  );
  win.close();
  console.log('PASS prev request + render + chained prev');
}

function testNextAtBottom() {
  const {win, posted, O} = historyTaskPage();
  O.scrollTop = O.scrollHeight - O.clientHeight;
  wheel(win, O, 50, 10);
  const adj = getAdjacent(posted);
  assert.ok(adj.length >= 1, 'overscroll at bottom must request next task');
  assert.strictEqual(adj[0].direction, 'next');
  assert.strictEqual(adj[0].taskId, '42');
  win.close();
  console.log('PASS next request at bottom');
}

function testShortPrevTaskDoesNotBlockChaining() {
  const {win, posted, tabId, O} = historyTaskPage();
  O.scrollTop = 0;
  wheel(win, O, -50, 10);
  let adj = getAdjacent(posted);
  assert.ok(adj.length >= 1, 'wheel overscroll at top must request prev task');
  assert.strictEqual(adj[0].taskId, '42');
  send(win, {
    type: 'adjacent_task_events',
    tabId,
    direction: 'prev',
    task: 'Short task',
    task_id: '41',
    events: [],
  });
  const cont = O.querySelector('.adjacent-task[data-task-id="41"]');
  assert.ok(
    cont,
    'an adjacent task with an empty trajectory must still render a ' +
      'container (placeholder), not be silently dropped',
  );
  assert.ok(
    cont.querySelector('.adjacent-task-placeholder'),
    'empty-trajectory adjacent task must render a visible placeholder',
  );
  O.scrollTop = 0;
  wheel(win, O, -50, 10);
  adj = getAdjacent(posted);
  assert.ok(
    adj.length >= 2,
    'overscroll after a short-trajectory prev task must request the ' +
      'task before it (noPrevTask must NOT be latched); got ' +
      JSON.stringify(adj),
  );
  assert.strictEqual(
    adj[adj.length - 1].taskId,
    '41',
    'chained overscroll must key off the short task id',
  );
  assert.strictEqual(adj[adj.length - 1].direction, 'prev');
  win.close();
  console.log('PASS short-trajectory prev task does not block chaining');
}

function testShortNextTaskDoesNotBlockChaining() {
  const {win, posted, tabId, O} = historyTaskPage();
  O.scrollTop = O.scrollHeight - O.clientHeight;
  wheel(win, O, 50, 10);
  let adj = getAdjacent(posted);
  assert.ok(adj.length >= 1, 'overscroll at bottom must request next task');
  assert.strictEqual(adj[0].taskId, '42');
  send(win, {
    type: 'adjacent_task_events',
    tabId,
    direction: 'next',
    task: 'Short next task',
    task_id: '43',
    events: [],
  });
  assert.ok(
    O.querySelector('.adjacent-task[data-task-id="43"]'),
    'empty-trajectory next task must still render a container',
  );
  O.scrollTop = O.scrollHeight - O.clientHeight;
  wheel(win, O, 50, 10);
  adj = getAdjacent(posted);
  assert.ok(
    adj.length >= 2,
    'overscroll after a short-trajectory next task must request the ' +
      'task after it (noNextTask must NOT be latched); got ' +
      JSON.stringify(adj),
  );
  assert.strictEqual(adj[adj.length - 1].taskId, '43');
  assert.strictEqual(adj[adj.length - 1].direction, 'next');
  win.close();
  console.log('PASS short-trajectory next task does not block chaining');
}

function testGenuineEndOfChatStillLatches() {
  const {win, posted, tabId, O} = historyTaskPage();
  O.scrollTop = 0;
  wheel(win, O, -50, 10);
  let adj = getAdjacent(posted);
  assert.strictEqual(adj.length, 1);
  send(win, {
    type: 'adjacent_task_events',
    tabId,
    direction: 'prev',
    task: '',
    task_id: null,
    events: [],
  });
  assert.strictEqual(
    O.querySelector('.adjacent-task'),
    null,
    'a genuine no-more-tasks reply must not render a container',
  );
  O.scrollTop = 0;
  wheel(win, O, -50, 10);
  adj = getAdjacent(posted);
  assert.strictEqual(
    adj.length,
    1,
    'after a genuine end-of-chat reply, further overscroll must NOT ' +
      'post more getAdjacentTask requests',
  );
  win.close();
  console.log('PASS genuine end-of-chat still latches noPrevTask');
}

function testEmptyTitleTaskStillChains() {
  const {win, posted, tabId, O} = historyTaskPage();
  O.scrollTop = 0;
  wheel(win, O, -50, 10);
  send(win, {
    type: 'adjacent_task_events',
    tabId,
    direction: 'prev',
    task: '',
    task_id: '41',
    events: [],
  });
  const cont = O.querySelector('.adjacent-task[data-task-id="41"]');
  assert.ok(
    cont,
    'a real adjacent row with an empty title must still render a container',
  );
  assert.strictEqual(
    cont.dataset.task,
    '(untitled task)',
    'empty-title adjacent task must get a non-empty display label',
  );
  O.scrollTop = 0;
  wheel(win, O, -50, 10);
  const adj = getAdjacent(posted);
  assert.ok(
    adj.length >= 2 && adj[adj.length - 1].taskId === '41',
    'empty-title real task must not latch noPrevTask; got ' +
      JSON.stringify(adj),
  );
  win.close();
  console.log('PASS empty-title adjacent task still chains');
}

function testTerminalOnlyTrajectoryRendersPlaceholder() {
  const {win, posted, tabId, O} = historyTaskPage();
  O.scrollTop = 0;
  wheel(win, O, -50, 10);
  send(win, {
    type: 'adjacent_task_events',
    tabId,
    direction: 'prev',
    task: 'Terminal-only task',
    task_id: '41',
    events: [{type: 'task_done'}],
  });
  const cont = O.querySelector('.adjacent-task[data-task-id="41"]');
  assert.ok(cont, 'terminal-only trajectory must still render a container');
  assert.ok(
    cont.querySelector('.adjacent-task-placeholder'),
    'terminal-only trajectory must render the placeholder (replay ' +
      'produced no visible content)',
  );
  O.scrollTop = 0;
  wheel(win, O, -50, 10);
  const adj = getAdjacent(posted);
  assert.ok(
    adj.length >= 2 && adj[adj.length - 1].taskId === '41',
    'terminal-only trajectory must not block chaining; got ' +
      JSON.stringify(adj),
  );
  win.close();
  console.log('PASS terminal-only trajectory renders placeholder + chains');
}

// The thread's edges are the first and the last task whose events are
// in the transcript, whichever tab is on screen as they arrive.
function testThreadEdgesFollowTheRun() {
  const asked = posted => getAdjacent(posted).map(m => [m.direction, m.taskId]);
  // A run that replaces a task starts a new thread: a tab switch before
  // its first id-bearing event must not leave the thread on the
  // replaced task (the reader would skip it, and never reach the run).
  let {win, posted, tabId, O} = historyTaskPage();
  send(win, {type: 'setTaskText', text: 'My new task', tabId});
  send(win, {type: 'clear', tabId});
  send(win, {type: 'status', running: true, tabId});
  win._testApi.createNewTab();
  clickTab(win, tabId);
  send(win, {type: 'system_output', text: 'working\n', tabId, taskId: '43'});
  O.scrollTop = 0;
  wheel(win, O, -50, 10);
  assert.deepStrictEqual(
    asked(posted),
    [['prev', '43']],
    'the thread starts in the run on screen, not in the task it replaced',
  );
  // The run's snapshot, taken before its row existed, names no task:
  // the transcript it replays is still the tab's task after a switch.
  send(win, {type: 'task_events', tabId, task: 'My new task', task_id: null});
  win._testApi.createNewTab();
  clickTab(win, tabId);
  O.scrollTop = 0;
  wheel(win, O, -50, 10);
  assert.deepStrictEqual(
    asked(posted)[1],
    ['prev', '43'],
    'a transcript that names no task is read on from its tab\u2019s task',
  );
  win.close();

  // A run of several <task> blocks streams on from row to row with no
  // `clear`: the thread starts in its first row and ends in its last
  // (fetching on from the first would splice the later rows again).
  const row = (tab, id) => ({
    type: 'task_settings',
    tabId: tab,
    taskId: id,
    settings: {task_id: id},
  });
  for (const away of ['never', 'as the run moves on', 'the whole run']) {
    ({win, posted, tabId, O} = setupPage());
    if (away === 'the whole run') win._testApi.createNewTab();
    send(win, {type: 'setTaskText', text: 'two tasks', tabId});
    send(win, {type: 'clear', tabId});
    send(win, {type: 'status', running: true, tabId});
    send(win, row(tabId, '51'));
    if (away === 'as the run moves on') win._testApi.createNewTab();
    send(win, row(tabId, '52'));
    if (away !== 'never') clickTab(win, tabId);
    send(win, {type: 'task_done', tabId, taskId: '52'});
    send(win, {type: 'status', running: false, tabId});
    O.scrollTop = O.scrollHeight - O.clientHeight;
    wheel(win, O, 50, 10);
    // The chat ends there: the daemon's answer names no task.
    send(win, {
      type: 'adjacent_task_events',
      tabId,
      direction: 'next',
      adjacent_to: '52',
      task: '',
      task_id: null,
      events: [],
    });
    O.scrollTop = 0;
    wheel(win, O, -50, 10);
    assert.deepStrictEqual(
      asked(posted),
      [
        ['next', '52'],
        ['prev', '51'],
      ],
      'the thread of a run of two tasks, its tab away ' + away,
    );
    win.close();
  }
  console.log('PASS the thread edges follow the run on screen');
}

// A running task is the last of its thread: a scroll past the bottom
// asks for no next task until the run ends.
function testNoNextTaskWhileRunning() {
  const {win, posted, tabId, O} = setupPage();
  const asked = () => getAdjacent(posted).map(m => [m.direction, m.taskId]);
  send(win, {type: 'setTaskText', text: 'My new task', tabId});
  send(win, {type: 'clear', tabId});
  send(win, {type: 'status', running: true, tabId});
  send(win, {type: 'system_output', text: 'working\n', tabId, taskId: '43'});
  O.scrollTop = O.scrollHeight - O.clientHeight;
  wheel(win, O, 50, 10);
  assert.deepStrictEqual(asked(), [], 'a running task has no next task');
  send(win, {type: 'task_done', tabId, taskId: '43'});
  send(win, {type: 'status', running: false, tabId});
  O.scrollTop = O.scrollHeight - O.clientHeight;
  wheel(win, O, 50, 10);
  assert.deepStrictEqual(asked(), [['next', '43']], 'the finished task reads on');
  win.close();
  console.log('PASS no next task is asked for while the task runs');
}

testEarlyPromptPoisoning();
testNoNextTaskWhileRunning();
testNoEmptyTaskIdRequest();
testTaskEventsWithoutTitle();
testPrevRequestRenderAndChain();
testNextAtBottom();
testShortPrevTaskDoesNotBlockChaining();
testShortNextTaskDoesNotBlockChaining();
testGenuineEndOfChatStillLatches();
testEmptyTitleTaskStillChains();
testTerminalOnlyTrajectoryRendersPlaceholder();
testThreadEdgesFollowTheRun();
console.log('All adjacentTaskScroll tests passed');
