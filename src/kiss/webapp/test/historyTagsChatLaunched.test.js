// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// The "... ago" labels of the task-history list, tested against the
// real chat.html + main.js + panelCopy.js in JSDOM:
//
//  * the "…" menu of every task panel ends with the task's "... ago"
//    age label and its machine: the classification tags and the SEA the
//    row carries for the Tag and SEA filters are not listed there;
//  * every collapsible chat panel carries a "... ago" line under its
//    header counting from the chat's newest instant, fed by the daemon's
//    `chat_last_launched` / `chat_last_finished` stamps (falling back to
//    the newest row loaded) and kept current by the same 30 s sweep as
//    the task labels; its tooltip says "Finished <date>" once the newest
//    task is done, "Started <date>" while it runs, and the bare date
//    when only a launch stamp is known.
// (The thoughts panel's llm_call cost is panelCost.test.js; where the
// line of a chat panel stands in the menu of its header, and what it
// reads from which stamp, is historyTagsChatLaunchedLine.test.js.)

'use strict';

const assert = require('assert');
const {
  historyRows: rows,
  loadHistory,
  makeSession: session,
} = require('./history_helpers');
const {HOUR_MS, makePage, groups} = require('./historyTagsChatLaunched_helpers');
const {fireTimers} = require('./simplify2_harness');

/** The recorded sweeps that are still due: neither cleared nor fired. */
function liveSweeps(sweeps) {
  return sweeps.filter(t => !t.cleared && !t.fired);
}

/** The class names of what follows the age label *launched* in its menu. */
function following(launched) {
  return Array.from(
    launched.parentElement.querySelectorAll('.sidebar-item-launched ~ *'),
  ).map(el => el.className);
}

// A row that ran on this daemon names this machine.
const MACHINE_ONLY = ['sidebar-item-machine sidebar-item-machine-local'];

function testStripEndsWithTheAgeLabel() {
  const {win} = makePage();
  const now = win.Date.now();
  loadHistory(win, [
    session({
      id: 'chat-a',
      task_id: 'task-a',
      startTs: now - 2 * HOUR_MS,
      tags: 'work,coding',
      sea: 'write_paper_sea',
    }),
    session({id: 'chat-b', task_id: 'task-b', startTs: now - HOUR_MS}),
  ]);
  const list = rows(win);
  assert.strictEqual(list.length, 2, 'one row per session');
  const strip = list[0].querySelector('.sidebar-item-actions');
  const launched = strip.querySelector('.sidebar-item-launched');
  assert.strictEqual(
    strip.querySelector('.sidebar-item-launched ~ button'),
    null,
    'the age label follows the last button of the strip',
  );
  assert.strictEqual(
    launched.previousElementSibling.className,
    'sidebar-item-confirm',
    'which is the delete button, with its question',
  );
  assert.strictEqual(launched.textContent, '2 hours ago');
  assert.ok(
    launched.title.indexOf('Launched ') === 0,
    'the tooltip still spells out the launch instant',
  );
  assert.deepStrictEqual(
    following(launched),
    MACHINE_ONLY,
    'only the machine follows the age label: no tags, no SEA name',
  );
  assert.ok(
    !/work|coding|write_paper_sea/.test(strip.textContent),
    strip.textContent,
  );
  // The Tag and SEA filters still find the row by both.
  assert.strictEqual(list[0].dataset.tags, 'work,coding');
  assert.strictEqual(list[0].dataset.sea, 'write_paper_sea');
  const plain = list[1].querySelector('.sidebar-item-launched');
  assert.strictEqual(plain.textContent, '1 hour ago');
  assert.deepStrictEqual(following(plain), MACHINE_ONLY);
  win.close();
  console.log('  ok - the menu of a task row ends with its age and machine');
}

function testChatLineFollowsTheNewestTaskState() {
  const {win} = makePage();
  const now = win.Date.now();
  loadHistory(win, [
    // chat-run: its newest task is still running.  The stamps are
    // from the previous task's finish (the row is recomputed when a
    // task finishes); the running row's launch is newer and wins with
    // a "Started" tooltip.
    session({
      id: 'chat-run',
      task_id: 'task-r2',
      is_running: true,
      startTs: now - 10 * 60 * 1000,
      timestamp: Math.floor((now - 10 * 60 * 1000) / 1000),
      chat_last_launched: now - 3 * HOUR_MS,
      chat_last_finished: now - 2 * HOUR_MS,
    }),
    session({
      id: 'chat-run',
      task_id: 'task-r1',
      startTs: now - 3 * HOUR_MS,
      endTs: now - 2 * HOUR_MS,
      timestamp: Math.floor((now - 3 * HOUR_MS) / 1000),
      chat_last_launched: now - 3 * HOUR_MS,
      chat_last_finished: now - 2 * HOUR_MS,
    }),
    // chat-off: only an old finished task is on the page; the stamps
    // say the (unloaded) newest task finished later.
    session({
      id: 'chat-off',
      task_id: 'task-o1',
      startTs: now - 30 * HOUR_MS,
      endTs: now - 29 * HOUR_MS,
      timestamp: Math.floor((now - 30 * HOUR_MS) / 1000),
      chat_last_launched: now - 6 * HOUR_MS,
      chat_last_finished: now - 5 * HOUR_MS,
    }),
    // chat-old: a finished row with a completion time and no stamps
    // (an older daemon): the row's completion, "Finished".
    session({
      id: 'chat-old',
      task_id: 'task-x1',
      startTs: now - 9 * HOUR_MS,
      endTs: now - 8 * HOUR_MS,
      timestamp: Math.floor((now - 9 * HOUR_MS) / 1000),
    }),
  ]);
  const byChat = {};
  groups(win).forEach(g => {
    byChat[g.dataset.chatId] = g;
  });
  const label = id =>
    byChat[id].querySelector('.history-chat-launched .sidebar-item-launched');
  assert.strictEqual(label('chat-run').textContent, '10 minutes ago');
  assert.strictEqual(
    label('chat-run').title,
    'Started ' + new Date(now - 10 * 60 * 1000).toLocaleString(),
    'a running newest task: tooltip says Started',
  );
  assert.strictEqual(label('chat-off').textContent, '5 hours ago');
  assert.strictEqual(
    label('chat-off').title,
    'Finished ' + new Date(now - 5 * HOUR_MS).toLocaleString(),
    'the stamped completion beats an older row on the page',
  );
  assert.strictEqual(label('chat-old').textContent, '8 hours ago');
  assert.strictEqual(
    label('chat-old').title,
    'Finished ' + new Date(now - 8 * HOUR_MS).toLocaleString(),
    'without stamps a finished row counts from its completion',
  );
  win.close();
  console.log(
    '  ok - the chat line says Started while running and Finished once done',
  );
}

function testRefreshSweepRepaintsBothLabels() {
  const {win, sweeps} = makePage();
  const now = win.Date.now();
  loadHistory(win, [
    session({
      id: 'chat-a',
      task_id: 'task-a',
      startTs: now - 2 * HOUR_MS,
      tags: 'work',
      chat_last_launched: now - 2 * HOUR_MS,
    }),
  ]);
  const labels = Array.from(
    win.document.querySelectorAll('#history-list .sidebar-item-launched'),
  );
  assert.strictEqual(labels.length, 2, 'the chat line and the task row');
  // Age both labels by five hours, then fire the 30 s sweep timer.
  labels.forEach(el => {
    el.dataset.launchTs = String(now - 7 * HOUR_MS);
  });
  const armed = liveSweeps(sweeps);
  assert.strictEqual(armed.length, 1, 'one live sweep timer is armed');
  fireTimers(armed);
  const after = Array.from(
    win.document.querySelectorAll('#history-list .sidebar-item-launched'),
  ).map(el => el.textContent);
  assert.deepStrictEqual(
    after.sort(),
    ['7 hours ago', '7 hours ago'],
    'the sweep repaints the chat line and the task row alike',
  );
  assert.strictEqual(liveSweeps(sweeps).length, 1, 'the sweep re-arms');
  win.close();
  console.log('  ok - the 30 s sweep repaints the chat line and the task row');
}

try {
  testStripEndsWithTheAgeLabel();
  testChatLineFollowsTheNewestTaskState();
  testRefreshSweepRepaintsBothLabels();
  console.log('All historyTagsChatLaunched tests passed.');
} catch (e) {
  console.error(e);
  process.exit(1);
}
