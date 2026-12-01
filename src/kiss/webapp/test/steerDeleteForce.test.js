// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

'use strict';

// A message typed into a RUNNING task waits in the daemon's queue until
// the agent's next model step reads it.  The daemon flags the echo of
// such a message `queued`, and its "Message" panel then carries two
// buttons: Delete (`deleteSteerMessage`: take it out of the queue) and
// Force (`forceSteerMessage`: stop what the agent is doing and hand it
// the message now).  A `steer_settled` event ends the wait: the agent
// read the message (the buttons go) or the user deleted it (`deleted`:
// the panel goes).  The end of the task takes away any buttons left.

const assert = require('assert');
const harness = require('./simplify2_harness');
const {readyTabId, output, send, click, ofType} = harness;
const {shareWithTasks, makeSharePage} = require('./share_helpers');

/** A chat page; its main.js is named for the coverage gate (steerDeleteForce.coverage.js). */
function makePage() {
  return harness.makePage({
    beforeScripts: harness.loadMainCss,
    sourceUrl: 'steer-main.js',
  });
}

function startedPage(task) {
  const {win, posted} = makePage();
  harness.startTask(win, posted, task);
  return {win, posted, tabId: readyTabId(posted)};
}

function steer(win, text, ids, queued) {
  const ev = {type: 'prompt', text, steer: true};
  if (ids) ev.promptIds = ids;
  if (queued) ev.queued = true;
  send(win, ev);
}

function messages(root) {
  return Array.from(root.querySelectorAll('.ev.user-msg'));
}

function buttons(panel) {
  return Array.from(panel.querySelectorAll('.steer-actions button'));
}

function testWaitingMessageHasButtons() {
  const {win} = startedPage('Fix the login bug');
  steer(win, 'waiting', ['p-1'], true);
  steer(win, 'read already', ['p-2'], false);
  steer(win, 'sent without an id', null, true);
  const [waiting, read, anonymous] = messages(output(win));
  assert.ok(waiting.classList.contains('steer-waiting'));
  assert.deepStrictEqual(
    buttons(waiting).map(b => b.textContent),
    ['Force', 'Delete'],
  );
  for (const b of buttons(waiting)) {
    assert.strictEqual(b.type, 'button');
    assert.ok(b.title, 'each button says what it does');
  }
  for (const panel of [read, anonymous]) {
    assert.ok(!panel.classList.contains('steer-waiting'));
    assert.strictEqual(buttons(panel).length, 0);
  }
  // The buttons are not part of the message: its text and its folded
  // header read as before.
  assert.strictEqual(waiting.dataset.rawText, 'waiting');
  assert.strictEqual(
    waiting.querySelector('.task-panel-text').textContent,
    'waiting',
  );
  win.close();
  console.log('  ok - a waiting message carries Force and Delete');
}

function testDeletePostsAndTheDaemonRemovesThePanel() {
  const {win, posted, tabId} = startedPage('Fix the login bug');
  steer(win, 'drop me', ['p-1'], true);
  steer(win, 'keep me', ['p-2'], true);
  const [drop, keep] = messages(output(win));
  const del = buttons(drop)[1];
  click(win, del);
  click(win, del);
  assert.deepStrictEqual(
    ofType(posted, 'deleteSteerMessage').map(m => [m.tabId, m.promptIds]),
    [[tabId, ['p-1']]],
    'one command, for the clicked message',
  );
  assert.ok(buttons(drop).every(b => b.disabled), 'no second click meanwhile');
  assert.ok(drop.isConnected, 'the panel stays until the daemon has deleted');
  send(win, {type: 'steer_settled', steer: true, promptIds: ['p-1'], deleted: true});
  assert.deepStrictEqual(messages(output(win)), [keep]);
  assert.strictEqual(buttons(keep).length, 2, 'the other message still waits');
  win.close();
  console.log('  ok - Delete asks the daemon, whose answer removes the panel');
}

function testForcePostsAndReadingRemovesTheButtons() {
  const {win, posted, tabId} = startedPage('Fix the login bug');
  steer(win, 'now please', ['p-1'], true);
  const [msg] = messages(output(win));
  click(win, buttons(msg)[0]);
  assert.deepStrictEqual(
    ofType(posted, 'forceSteerMessage').map(m => [m.tabId, m.promptIds]),
    [[tabId, ['p-1']]],
  );
  assert.ok(buttons(msg).every(b => b.disabled));
  // The agent read it: the message stays, its buttons go.
  send(win, {type: 'steer_settled', steer: true, promptIds: ['p-1']});
  assert.ok(msg.isConnected);
  assert.ok(!msg.classList.contains('steer-waiting'));
  assert.strictEqual(msg.querySelector('.steer-actions'), null);
  // A settle that names nothing on the page changes nothing.
  send(win, {type: 'steer_settled', steer: true, promptIds: ['p-9'], deleted: true});
  send(win, {type: 'steer_settled', steer: true});
  assert.deepStrictEqual(messages(output(win)), [msg]);
  win.close();
  console.log('  ok - Force asks the daemon; a read message loses its buttons');
}

function testTaskEndRemovesLeftoverButtons() {
  const {win, tabId} = startedPage('Fix the login bug');
  steer(win, 'too late', ['p-1'], true);
  send(win, {type: 'task_done', tabId});
  const [msg] = messages(output(win));
  assert.ok(msg.closest('.trajectory'), 'the ended task is folded');
  assert.strictEqual(buttons(msg).length, 0);
  assert.ok(!msg.classList.contains('steer-waiting'));
  win.close();
  console.log('  ok - the end of the task takes the buttons away');
}

function replay(win, tabId, running, events) {
  if (running) send(win, {type: 'status', running: true, tabId, startTs: Date.now()});
  send(win, {type: 'task_events', tabId, task: 'replayed', task_id: 't-1', events});
}

function testReplay() {
  const queued = id => ({
    type: 'prompt', text: 'msg ' + id, steer: true, promptIds: [id], queued: true,
  });
  // A running task: what still waits has its buttons back after a reload.
  let page = makePage();
  replay(page.win, readyTabId(page.posted), true, [
    {type: 'prompt', text: 'the task'},
    queued('p-1'),
    queued('p-2'),
    queued('p-3'),
    {type: 'steer_settled', steer: true, promptIds: ['p-1']},
    {type: 'steer_settled', steer: true, promptIds: ['p-2'], deleted: true},
  ]);
  let shown = messages(output(page.win));
  assert.deepStrictEqual(
    shown.map(m => [m.dataset.rawText, buttons(m).length]),
    [['msg p-1', 0], ['msg p-3', 2]],
  );
  page.win.close();
  // A finished task: nothing waits (p-1 was never read: the task ended
  // first), and a deleted message is not shown.
  page = makePage();
  replay(page.win, readyTabId(page.posted), false, [
    {type: 'prompt', text: 'the task'},
    queued('p-1'),
    queued('p-2'),
    {type: 'steer_settled', steer: true, promptIds: ['p-2'], deleted: true},
    {type: 'result', text: 'done'},
  ]);
  shown = messages(output(page.win));
  assert.deepStrictEqual(
    shown.map(m => [m.dataset.rawText, buttons(m).length]),
    [['msg p-1', 0]],
  );
  page.win.close();
  console.log('  ok - a replay shows what waits, and no deleted message');
}

// The export of the task on screen is a copy of its panels; the export
// of any other task is a replay of its events.  Neither has buttons.
function testSharedPageHasNoButtons() {
  const {win, posted} = startedPage('Fix the login bug');
  steer(win, 'still waiting', ['p-1'], true);
  const waiting = {
    type: 'prompt', text: 'waits elsewhere', steer: true, promptIds: ['p-7'], queued: true,
  };
  const msg = shareWithTasks({win, posted}, [
    {task: 'another task', task_id: 'task-other', events: [waiting]},
  ]);
  assert.ok(msg, 'the chat is exported');
  const sw = makeSharePage(msg.html);
  const shared = messages(sw.document);
  assert.deepStrictEqual(
    shared.map(m => m.querySelector('.task-panel-text').textContent).sort(),
    ['still waiting', 'waits elsewhere'],
  );
  for (const m of shared) {
    assert.strictEqual(m.querySelector('.steer-actions'), null);
    assert.ok(!m.classList.contains('steer-waiting'));
  }
  assert.strictEqual(buttons(messages(output(win))[0]).length, 2, 'the page keeps its own');
  sw.close();
  win.close();
  console.log('  ok - a shared page shows the messages without buttons');
}

function main() {
  testWaitingMessageHasButtons();
  testDeletePostsAndTheDaemonRemovesThePanel();
  testForcePostsAndReadingRemovesTheButtons();
  testTaskEndRemovesLeftoverButtons();
  testReplay();
  testSharedPageHasNoButtons();
  console.log('steerDeleteForce: all tests passed');
}

main();
