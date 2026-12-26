// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// End-to-end (jsdom) tests for the "N units ago" launch-age label that
// every task panel in the task-history panel shows in its "…" menu
// (``.sidebar-item-actions``).
//
// The label reports how long ago the task was launched using the unit
// ladder minutes -> hours -> days -> weeks -> months -> years (and
// "just now" under a minute).  It prefers the session's ``startTs``
// (epoch ms) and falls back to the row's insertion ``timestamp``
// (epoch seconds); a session with neither renders no label.  A 30 s
// sweep keeps on-screen labels current between history refreshes.
//
// The page is booted the way ``web_server.py`` serves ``chat.html``
// (``<body class="remote-chat">`` plus ``remote-codex.css``).

'use strict';

const assert = require('assert');
const path = require('path');
const {
  makePage: makeChatPage,
  recordTimers,
  fireTimers,
  loadRemoteCss,
} = require('./simplify2_harness');
const {
  loadHistory,
  makeSession,
  historyRows,
  freezeClock,
  // The pages' clock stays at this instant, and the tests date their
  // sessions from it (`win.Date.now()`): a label's age is then the
  // fixture's, however long after it the page renders.
  FROZEN_NOW_MS,
} = require('./history_helpers');

const MINUTE_MS = 60 * 1000;
const HOUR_MS = 60 * MINUTE_MS;
const DAY_MS = 24 * HOUR_MS;

/**
 * Build a chat page under jsdom.  When *recordSweeps* is set, every 30 s
 * `setTimeout` the page arms (the launched-ago sweep) is recorded in
 * `sweeps` (simplify2_harness.recordTimers) instead of scheduled, so a
 * test fires it on demand instead of waiting for it.
 */
function makePage(recordSweeps) {
  let sweeps;
  const {win} = makeChatPage({
    beforeScripts(win) {
      loadRemoteCss(win);
      freezeClock(win, FROZEN_NOW_MS);
      if (recordSweeps) sweeps = recordTimers(win, 30000);
    },
  });
  return {win, sweeps};
}

/** The recorded sweeps that are still due: neither cleared nor fired. */
function liveSweeps(sweeps) {
  return sweeps.filter(t => !t.cleared && !t.fired);
}

// ---------------------------------------------------------------------------
// 1. Every unit of the ladder renders, in the row's "…" menu.
// ---------------------------------------------------------------------------

function testUnitLadder() {
  const {win} = makePage();
  const now = win.Date.now();
  // One session per rung. Identify each row by chat, independent of
  // the history renderer's running-first/chronological section order.
  const cases = [
    {ago: 30 * 1000, text: 'just now'},
    {ago: 5 * MINUTE_MS, text: '5 minutes ago'},
    {ago: 1 * MINUTE_MS, text: '1 minute ago'},
    {ago: 3 * HOUR_MS, text: '3 hours ago'},
    {ago: 1 * HOUR_MS, text: '1 hour ago'},
    {ago: 2 * DAY_MS, text: '2 days ago'},
    {ago: 1 * DAY_MS, text: '1 day ago'},
    {ago: 8 * DAY_MS, text: '1 week ago'},
    {ago: 22 * DAY_MS, text: '3 weeks ago'},
    {ago: 45 * DAY_MS, text: '1 month ago'},
    {ago: 200 * DAY_MS, text: '6 months ago'},
    {ago: 400 * DAY_MS, text: '1 year ago'},
    {ago: 800 * DAY_MS, text: '2 years ago'},
  ];
  const sessions = cases.map((c, i) =>
    makeSession({
      id: 'chat-' + i,
      task_id: 'task-' + i,
      startTs: now - c.ago,
      timestamp: Math.floor((now - c.ago) / 1000),
    }),
  );
  loadHistory(win, sessions);

  const rows = historyRows(win);
  assert.strictEqual(
    rows.length,
    cases.length,
    'one history row per session',
  );
  cases.forEach((testCase, i) => {
    const row = win.document.querySelector(
      '[data-chat-id="chat-' + i + '"] .sidebar-item',
    );
    const ago = row.querySelector('.sidebar-item-launched');
    assert.ok(ago, `row ${i} renders the launched-ago label`);
    assert.strictEqual(
      ago.textContent,
      testCase.text,
      `row ${i} (${testCase.ago} ms old)`,
    );
    // The label lives in the row's "…" menu (the action strip), under
    // its buttons.
    const actions = row.querySelector('.sidebar-item-actions');
    assert.strictEqual(
      ago.parentElement,
      actions,
      `row ${i} label sits in the action strip`,
    );
    assert.ok(
      actions.querySelector('button ~ .sidebar-item-launched'),
      `row ${i} label comes after the menu's buttons`,
    );
    assert.strictEqual(
      actions.querySelector('.sidebar-item-launched ~ button'),
      null,
      `row ${i} label comes after every button of the menu`,
    );
    // The tooltip carries the absolute launch time.
    assert.ok(
      ago.title.indexOf('Launched ') === 0,
      `row ${i} tooltip shows the absolute launch time`,
    );
  });
  win.close();
  console.log('  ok - full unit ladder renders in the "…" menu');
}

// ---------------------------------------------------------------------------
// 2. startTs (ms) wins; timestamp (s) is the fallback; neither -> no label.
// ---------------------------------------------------------------------------

function testTimestampSources() {
  const {win} = makePage();
  const now = win.Date.now();
  loadHistory(win, [
    makeSession({
      id: 'chat-a',
      task_id: 'task-a',
      startTs: now - 2 * HOUR_MS,
      // A deliberately different (much older) row timestamp: startTs
      // must win.
      timestamp: Math.floor(now / 1000) - 10 * 24 * 3600,
    }),
    makeSession({
      id: 'chat-b',
      task_id: 'task-b',
      startTs: 0,
      timestamp: Math.floor((now - 3 * DAY_MS) / 1000),
    }),
    // Absent timestamp: no launch instant, so no label.
    makeSession({id: 'chat-c', task_id: 'task-c', startTs: 0, timestamp: null}),
    // Epoch zero is a VALID launch instant (imported databases carry
    // it; see explorerRootsHistoryGroups: "epoch-zero timestamps remain
    // valid task dates") — it must render as N years ago, not vanish.
    makeSession({id: 'chat-d', task_id: 'task-d', startTs: 0, timestamp: 0}),
    // Corrupt timestamps beyond the JavaScript Date range must render
    // no label (the date renderer files such rows under "Undated"),
    // instead of a bogus "just now" with an Invalid Date tooltip.
    makeSession({
      id: 'chat-e',
      task_id: 'task-e',
      startTs: 0,
      timestamp: Infinity,
    }),
    makeSession({id: 'chat-f', task_id: 'task-f', startTs: 0, timestamp: 1e20}),
  ]);
  const rows = ['a', 'b', 'c', 'd', 'e', 'f'].map(id =>
    win.document.querySelector(
      '[data-chat-id="chat-' + id + '"] .sidebar-item',
    ),
  );
  assert.strictEqual(
    rows[0].querySelector('.sidebar-item-launched').textContent,
    '2 hours ago',
    'startTs (ms) takes precedence over the row timestamp',
  );
  assert.strictEqual(
    rows[1].querySelector('.sidebar-item-launched').textContent,
    '3 days ago',
    'timestamp (epoch seconds) is the fallback launch instant',
  );
  assert.strictEqual(
    rows[2].querySelector('.sidebar-item-launched'),
    null,
    'a session with no usable launch instant renders no label',
  );
  const epochYears = Math.floor(Math.floor(now / DAY_MS) / 365);
  assert.strictEqual(
    rows[3].querySelector('.sidebar-item-launched').textContent,
    String(epochYears) + ' years ago',
    'an epoch-zero launch instant is valid and renders in years',
  );
  [4, 5].forEach(i => {
    assert.strictEqual(
      rows[i].querySelector('.sidebar-item-launched'),
      null,
      'a timestamp outside the Date range renders no label (row ' + i + ')',
    );
  });
  win.close();
  console.log(
    '  ok - startTs wins, timestamp falls back, epoch zero valid, ' +
      'corrupt/missing -> none',
  );
}

// ---------------------------------------------------------------------------
// 3. A future launch instant (clock skew) clamps to "just now".
// ---------------------------------------------------------------------------

function testFutureClockSkew() {
  const {win} = makePage();
  loadHistory(win, [
    makeSession({startTs: win.Date.now() + 5 * MINUTE_MS}),
  ]);
  assert.strictEqual(
    historyRows(win)[0].querySelector('.sidebar-item-launched').textContent,
    'just now',
    'a launch instant in the future must clamp, not go negative',
  );
  win.close();
  console.log('  ok - future launch instants clamp to "just now"');
}

// ---------------------------------------------------------------------------
// 4. The 30 s sweep keeps a quiet panel's labels ticking.
// ---------------------------------------------------------------------------

function testPeriodicRefresh() {
  const {win, sweeps} = makePage(true);
  const now = win.Date.now();
  loadHistory(win, [
    makeSession({startTs: now - 45 * 1000}), // "just now" at render time
  ]);
  const ago = historyRows(win)[0].querySelector('.sidebar-item-launched');
  assert.strictEqual(ago.textContent, 'just now');
  const armed = liveSweeps(sweeps);
  assert.strictEqual(
    armed.length,
    1,
    'rendering a label arms exactly one live 30 s sweep',
  );
  // Age the label past the minute boundary by rewinding its stored
  // launch instant, then fire the armed sweep on demand instead of
  // waiting 30 s of wall-clock time for it.
  ago.dataset.launchTs = String(now - 120 * 1000);
  fireTimers(armed);
  assert.strictEqual(
    ago.textContent,
    '2 minutes ago',
    'the periodic sweep must refresh on-screen labels in place',
  );
  assert.strictEqual(
    liveSweeps(sweeps).length,
    1,
    'the sweep re-arms itself while a label is still on screen',
  );
  win.close();
  console.log('  ok - the 30s sweep keeps labels current');
}

// ---------------------------------------------------------------------------
// 5. A window that never renders history must not keep the host process
//    alive: the refresh sweep is an on-demand timeout chain, not a
//    permanent interval. Regression: a plain setInterval(…, 30000) at
//    load time made every jsdom suite that leaves a window open hang
//    (node kept alive forever; the test runner waits on the process).
// ---------------------------------------------------------------------------

function testNoTimerWithoutLabels() {
  const {execFileSync} = require('child_process');
  // The page is built the way every suite builds it; deliberately NO
  // win.close(): the process must exit by itself.  The runner's V8 flags
  // (process.execArgv) are passed on, since they are what keeps a node
  // process from hanging at exit.
  const script =
    "require('./test/simplify2_harness').makePage(); console.log('loaded');";
  const out = execFileSync(
    process.execPath,
    [...process.execArgv, '-e', script],
    {
      cwd: path.join(__dirname, '..'),
      timeout: 20000,
      encoding: 'utf8',
    },
  );
  assert.ok(
    out.indexOf('loaded') !== -1,
    'the probe process ran main.js to completion',
  );
  console.log('  ok - no history rendered -> no timer keeps node alive');
}

testUnitLadder();
testTimestampSources();
testFutureClockSkew();
testNoTimerWithoutLabels();
testPeriodicRefresh();
console.log('All historyTaskLaunchedAgo tests passed');
