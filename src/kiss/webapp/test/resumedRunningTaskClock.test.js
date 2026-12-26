// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// A running task loaded into a fresh tab (a history pick, a reload)
// shows the same composer row as a fresh run of it, at once: the Stop
// button beside Send and a "Running …" label timed from the agent's
// own start (`startTs` on the daemon's `status`), in the running
// colour, before the timer's first one-second tick.  A replayed row
// whose recorded end (`extra.endTs`) is still ahead keeps running and
// turns into the time the task took once the clock passes that end.

/* global require, console, process */

'use strict';

const assert = require('assert');
const harness = require('./simplify2_harness');

const {makePage, send, sleep} = harness;

const NOW = 1_700_000_000_000;
const clock = {now: NOW};

// Past one tick of startTimer()'s one-second interval.
const TICK_MS = 1_300;

function openPage() {
  clock.now = NOW;
  return makePage({
    beforeScripts(win) {
      win.Date.now = () => clock.now;
    },
  });
}

function composerRow(win) {
  const doc = win.document;
  const status = doc.getElementById('status-text');
  return {
    label: status.textContent,
    colour: status.style.color,
    send: doc.getElementById('send-btn').style.display,
    stop: doc.getElementById('stop-btn').style.display,
  };
}

function resumeRunning(win, tabId, extra) {
  send(win, {
    type: 'status',
    running: true,
    attached: true,
    tabId,
    startTs: extra.startTs,
  });
  send(win, {
    type: 'task_events',
    tabId,
    chat_id: 'chat-' + tabId,
    task_id: 1,
    task: 'long task',
    events: [{type: 'system_output', text: 'working\n'}],
    extra: JSON.stringify(extra),
  });
}

function testResumedRunningTaskShowsItsRowAtOnce() {
  const {win} = openPage();
  win._testApi.createNewTab();
  const tabId = win._testApi.getActiveTabId();
  assert.deepStrictEqual(
    composerRow(win),
    {
      label: 'Ready',
      colour: 'var(--dim)',
      send: 'flex',
      stop: 'none',
    },
    'a fresh tab is ready',
  );
  resumeRunning(win, tabId, {startTs: NOW - 3_665_000});
  assert.deepStrictEqual(
    composerRow(win),
    {
      label: 'Running 1h 1m 5s',
      colour: 'var(--running-fg)',
      send: 'flex',
      stop: 'flex',
    },
    'no tick has run yet: the row is already the running one',
  );
  send(win, {type: 'task_done', tabId, startTs: NOW - 3_665_000, endTs: NOW});
  assert.deepStrictEqual(
    composerRow(win),
    {
      label: '1h 1m 5s',
      colour: 'var(--dim)',
      send: 'flex',
      stop: 'none',
    },
    'the end restores Send alone and shows the time taken',
  );
  win.close();
  console.log('  ok - a resumed running task shows its composer row at once');
}

async function testRecordedEndAheadFinishesTheClock() {
  const {win} = openPage();
  const tabId = win._testApi.getActiveTabId();
  resumeRunning(win, tabId, {startTs: NOW - 65_000, endTs: NOW + 500});
  assert.strictEqual(composerRow(win).label, 'Running 1m 5s');
  assert.strictEqual(composerRow(win).stop, 'flex');
  clock.now = NOW + 2_000;
  await sleep(TICK_MS);
  assert.deepStrictEqual(
    composerRow(win),
    {
      label: '1m 5s',
      colour: 'var(--dim)',
      send: 'flex',
      stop: 'none',
    },
    'past the recorded end the label is the span start..end',
  );
  win.close();
  console.log('  ok - a recorded end ahead finishes the clock when it passes');
}

async function main() {
  testResumedRunningTaskShowsItsRowAtOnce();
  await testRecordedEndAheadFinishesTheClock();
  console.log('resumedRunningTaskClock: all tests passed');
}

main().catch(err => {
  console.error(err);
  process.exit(1);
});
