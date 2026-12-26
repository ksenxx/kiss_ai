// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// End-to-end page tests for the Stop button's pending state.
//
// Post-mortem reports/stop_button_delay_2026-08-05.html: the button only
// toggled its own visibility, so a stop the agent had not reached yet (it
// was inside a model request that produced nothing for 178 seconds) looked
// exactly like a stop the daemon never received -- and clicking again was
// the only sensible reaction. A stop the daemon could not route to any
// running task was discarded without a word too.
//
// The button must therefore say "Stopping" from the moment it is clicked,
// go back to normal when the daemon reports it found nothing to stop, and
// never carry that state into the next task.

'use strict';

const assert = require('assert');
const harness = require('./simplify2_harness');

const {makePage, send, click, startRunningTask, lastMsg} = harness;

function stopBtn(win) {
  return win.document.getElementById('stop-btn');
}

function clickTab(win, tabId) {
  // Once the chat is picked, the group strip must list it on screen.
  harness.clickTab(win, tabId);
  assert.strictEqual(
    win.document.querySelector('#tab-list .chat-tab.active').dataset.tabId,
    tabId,
    'the group strip must show tab ' + tabId + ' as the one on screen',
  );
}

function testClickShowsPendingState() {
  const {win, posted} = makePage();
  const tabId = startRunningTask(win, posted);
  const btn = stopBtn(win);
  assert.ok(!btn.classList.contains('stopping'), 'button starts idle');

  click(win, btn);

  assert.ok(
    posted.some(m => m.type === 'stop' && m.tabId === tabId),
    'the click must still send the stop command',
  );
  assert.ok(
    btn.classList.contains('stopping'),
    'a clicked Stop must show that the stop is pending, not sit there ' +
      'looking identical to a button that did nothing',
  );
  assert.match(btn.getAttribute('data-tooltip'), /Stopping/);
  win.close();
  console.log('PASS clicking Stop shows a pending state');
}

function testUnroutableStopClearsPendingState() {
  const {win, posted} = makePage();
  const tabId = startRunningTask(win, posted);
  const btn = stopBtn(win);
  click(win, btn);
  assert.ok(btn.classList.contains('stopping'));

  send(win, {type: 'stop_ack', accepted: false, tabId});

  assert.ok(
    !btn.classList.contains('stopping'),
    'a stop the daemon could not route must not leave the button pending',
  );
  assert.strictEqual(
    win.document.getElementById('status-text').textContent,
    'No running task to stop',
  );
  assert.strictEqual(
    btn.style.display,
    'none',
    'no running task owns the tab, so it must stop looking like it is ' +
      'running instead of contradicting the message',
  );
  win.close();
  console.log('PASS an unroutable stop is reported instead of discarded');
}

function testAcceptedStopKeepsPendingState() {
  const {win, posted} = makePage();
  const tabId = startRunningTask(win, posted);
  const btn = stopBtn(win);
  click(win, btn);

  send(win, {type: 'stop_ack', accepted: true, tabId});

  assert.ok(
    btn.classList.contains('stopping'),
    'an accepted stop stays pending until the task actually ends',
  );
  win.close();
  console.log('PASS an accepted stop stays pending until the task ends');
}

function testPendingStateEndsWithTheTask() {
  const {win, posted} = makePage();
  const tabId = startRunningTask(win, posted);
  const btn = stopBtn(win);
  click(win, btn);
  assert.ok(btn.classList.contains('stopping'));

  send(win, {type: 'status', running: false, tabId});
  send(win, {type: 'status', running: true, tabId});

  assert.ok(
    !btn.classList.contains('stopping'),
    'the pending state must not survive into the next task',
  );
  assert.strictEqual(btn.getAttribute('data-tooltip'), 'Stop agent');
  win.close();
  console.log('PASS the pending state does not survive the task');
}

function testBackgroundTabPendingStateEndsWithItsTask() {
  const {win, posted} = makePage();
  const tabId = startRunningTask(win, posted);
  const btn = stopBtn(win);
  click(win, btn);
  assert.ok(btn.classList.contains('stopping'));

  // The tab is no longer the one on screen when its task finishes.
  win._testApi.endLaunch();
  win._testApi.createNewTab();
  send(win, {type: 'status', running: false, tabId});
  send(win, {type: 'status', running: true, tabId});
  clickTab(win, tabId);

  assert.ok(
    !btn.classList.contains('stopping'),
    'a background tab that finished while stopping must not open its ' +
      'next task with the Stop button already pulsing',
  );
  win.close();
  console.log('PASS a background tab drops its pending stop when it ends');
}

function testStopNamesTheRunTheTabShows() {
  const {win, posted} = makePage();
  const tabId = startRunningTask(win, posted);
  const btn = stopBtn(win);
  const lastStop = () => lastMsg(posted, 'stop');

  // The daemon's status names the run by its start: the click is for it.
  send(win, {type: 'status', running: true, tabId, startTs: 1700000000123});
  click(win, btn);
  assert.strictEqual(lastStop().tabId, tabId);
  assert.strictEqual(
    lastStop().runStartTs,
    1700000000123,
    'a Stop held back by a dropped connection must not reach the task ' +
      'that runs in the tab by the time it is delivered',
  );

  // It did wait, and another task runs in the tab now: nothing was
  // stopped, the daemon says so and names the run the tab shows.
  send(win, {type: 'stop_ack', accepted: false, stale: true, tabId});
  send(win, {type: 'status', running: true, tabId, startTs: 1700000009999});
  assert.ok(!btn.classList.contains('stopping'), 'that Stop is over');
  assert.notStrictEqual(
    btn.style.display,
    'none',
    'the task that runs in the tab keeps its Stop button',
  );
  assert.notStrictEqual(
    win.document.getElementById('status-text').textContent,
    'No running task to stop',
  );
  // A second submit, queued as a message to that run, is announced
  // with a status that names no start (P261-2): the run is the same.
  send(win, {type: 'status', running: true, tabId});
  click(win, btn);
  assert.strictEqual(
    lastStop().runStartTs,
    1700000009999,
    'a message queued to the run must not leave its Stop naming no run',
  );

  // A run whose status names no start is stopped as before.
  send(win, {type: 'status', running: false, tabId});
  send(win, {type: 'status', running: true, tabId});
  click(win, btn);
  assert.ok(!('runStartTs' in lastStop()), 'the run that is over is not named');
  win.close();
  console.log('PASS a Stop names the run the tab shows');
}

// The chat on screen changes its running state once per event: its
// Stop button is painted once (P261-7).
function testOneEventPaintsTheButtonOnce() {
  const {win, posted} = makePage();
  const tabId = startRunningTask(win, posted);
  const paints = new win.MutationObserver(() => {});
  paints.observe(stopBtn(win), {attributes: true, attributeFilter: ['data-tooltip']});
  const painted = () => paints.takeRecords().length;
  send(win, {type: 'status', running: false, tabId});
  assert.strictEqual(painted(), 1, 'a status of the chat on screen');
  send(win, {type: 'status', running: true, tabId, startTs: 1700000000000});
  assert.strictEqual(painted(), 1, 'a status of the chat on screen');
  send(win, {type: 'task_done', tabId});
  assert.strictEqual(painted(), 1, 'the end of the task on screen');
  assert.strictEqual(stopBtn(win).style.display, 'none');
  win.close();
  console.log('PASS one event paints the Stop button once');
}

testClickShowsPendingState();
testOneEventPaintsTheButtonOnce();
testStopNamesTheRunTheTabShows();
testUnroutableStopClearsPendingState();
testAcceptedStopKeepsPendingState();
testPendingStateEndsWithTheTask();
testBackgroundTabPendingStateEndsWithItsTask();
