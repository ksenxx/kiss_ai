// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// End-to-end tests for the time-remaining line of the task's progress
// in the Task Info line of the chat (#meta-info-eta in media/chat.html,
// the tasketa block of media/main.js).  A `taskUpdate` reply carries
// the update agent's estimate of when the task finishes (etaAt,
// etaLowAt, etaHighAt, epoch ms; zeros without one; etaAskedAt, the
// instant they count from, kiss.server.task_update):
//
// * the line words it as the time left, with the plausible range and
//   the clock time of the finish, under the status line;
// * the page rewrites it between updates, every 15 s: an estimate
//   that says when it was asked for ages (the time left among the
//   finishes still possible, kiss.agents.sorcar.eta_aging), one that
//   does not (a daemon of an earlier release) is counted down;
// * under a minute it reads "Less than a minute left"; counted down
//   past the latest plausible finish, "Taking longer than estimated";
// * without an estimate there is no line and no timer, and the timer
//   stops when the task ends, the tab changes or the next task starts.
//
// setInterval and Date.now are the page's own, driven by hand: the
// tests advance virtual time instead of sleeping.

'use strict';

const assert = require('assert');
const {
  makePage: makeChatPage,
  click,
  send,
  stubRaf,
  fakeIntervals,
  fakeMatchMedia,
  readyTabId,
} = require('./simplify2_harness');
const {makeRunner} = require('./ui_antipattern_harness');
const {polls, lastPoll, replyToPoll} = require('./remote_drawer_helpers');
const {sendHistory, makeSession} = require('./history_helpers');

// Every page a test built: the runner closes them when it has ended.
const openWindows = [];
const {test, report} = makeRunner({windows: openWindows});

const MIN = 60000;
const TICK_MS = 15000;
// Local noon, so a finish minutes away is on the same day in every
// time zone and one 14 hours away is on the next.
const NOON = new Date(2026, 0, 15, 12, 0, 0).getTime();

/**
 * A task starts in the visible tab as the daemon announces it: the
 * running status, the task's text and the `clear` that opens its
 * transcript, where its Task Info line stands folded.
 */
function startTask(win, text) {
  send(win, {type: 'status', running: true});
  send(win, {type: 'setTaskText', text});
  send(win, {type: 'clear', chat_id: 'chat-1'});
}

/** Open the Task Info line of the task on screen: a click on its header. */
function openTaskInfo(win) {
  click(win, win.document.querySelector('#output > #task-info > .tc-h'));
}

/**
 * Boot a remote page whose visible tab runs a task, at NOON on the
 * page's clock, with the Task Info line of the task open in the chat:
 * the task's progress shows there, and its update is polled.
 * `desktop` (default true) is the (min-width: 900px) media query:
 * false boots the phone layout with its task out of compact mode, in
 * which a phone-sized window starts one (the Live card of the
 * transcript then tells the progress, compactMode.test.js).
 * `page.now` is what the page's Date.now() returns.
 */
function runningPage(opts) {
  const {desktop = true} = opts || {};
  let clock;
  const {win, posted} = makeChatPage({
    bodyClass: 'remote-chat',
    sourceUrl: 'tasketa-main.js',
    extraScripts: ['marked.min.js'],
    beforeScripts(win) {
      clock = fakeIntervals(win);
      stubRaf(win);
      fakeMatchMedia(win, desktop);
    },
  });
  openWindows.push(win);
  const page = {win, posted, clock, now: NOON};
  win.Date.now = () => page.now;
  send(win, {type: 'configData', config: {work_dir: '/cfg/dir'}, apiKeys: {}});
  startTask(win, 'convert the files');
  if (!desktop) click(win, win.document.getElementById('compact-btn'));
  openTaskInfo(win);
  return page;
}

/** Let *ms* (whole seconds) pass on the page's clock, timers included. */
function advance(page, ms) {
  for (let t = 0; t < ms; t += 1000) {
    page.now += 1000;
    page.clock.tick(1000);
  }
}

let sigs = 0;

/**
 * Answer the page's last poll with a task update; *fields* are the
 * reply's own (the estimate among them).
 */
function update(page, fields) {
  replyToPoll(
    page.win,
    lastPoll(page),
    Object.assign(
      {
        sig: 'sig-' + ++sigs,
        content: 'Half of the files are converted.',
        updatedAt: page.now,
      },
      fields,
    ),
  );
}

/** An update estimating the finish *at* minutes from now (*low* to *high*). */
function estimate(page, at, low, high) {
  update(page, {
    etaAt: page.now + at * MIN,
    etaLowAt: page.now + low * MIN,
    etaHighAt: page.now + high * MIN,
  });
}

function etaLine(page) {
  return page.win.document.getElementById('meta-info-eta').textContent;
}

/** Assert that the Chats list says *time* under the chat and under its task. */
function assertHistoryLines(page, time) {
  const lines = Array.from(
    page.win.document.querySelectorAll('#history-list .sidebar-item-sub'),
    line => line.textContent,
  );
  assert.deepStrictEqual(lines, [time, time]);
}

/** How many countdown timers the page keeps. */
function etaTimers(page) {
  return page.clock.intervals.filter(iv => iv.ms === TICK_MS).length;
}

/** The HH:MM clock time main.js renders for an epoch-ms stamp. */
function clockLabel(page, epochMs) {
  return new page.win.Date(epochMs).toLocaleTimeString([], {
    hour: '2-digit',
    minute: '2-digit',
  });
}

async function main() {
  await test('an estimate shows the time left under the status line and is counted down every 15 s', () => {
    const page = runningPage();
    const line = page.win.document.getElementById('meta-info-eta');
    assert.strictEqual(etaLine(page), '');
    assert.strictEqual(etaTimers(page), 0, 'no estimate, no timer');
    estimate(page, 12, 8, 20);
    const done = clockLabel(page, NOON + 12 * MIN);
    assert.strictEqual(
      etaLine(page),
      `About 12 min left (8 to 20 min), done around ${done}`,
    );
    // One line of the progress block, between the status and the
    // report.
    assert.strictEqual(line.previousElementSibling.id, 'meta-info-status');
    assert.strictEqual(line.nextElementSibling.id, 'meta-info-content');
    assert.strictEqual(line.parentElement.id, 'meta-info');
    assert.ok(
      page.win.document.querySelector('#output > #task-info').contains(line),
      'the block is part of the Task Info line of the chat',
    );
    assert.strictEqual(line.getAttribute('role'), 'timer');
    assert.strictEqual(etaTimers(page), 1);
    // 30 s on, the rounded minutes are the same; at 45 s they drop.
    // The finish time does not move.
    advance(page, 30000);
    assert.strictEqual(
      etaLine(page),
      `About 12 min left (8 to 20 min), done around ${done}`,
    );
    advance(page, 15000);
    assert.strictEqual(
      etaLine(page),
      `About 11 min left (7 to 19 min), done around ${done}`,
    );
    // A poll answered "unchanged" leaves the countdown alone.
    const poll = lastPoll(page);
    send(page.win, {
      type: 'taskUpdate',
      tabId: poll.tabId,
      token: poll.token,
      exists: true,
      sig: 'sig-' + sigs,
      unchanged: true,
    });
    advance(page, 60000);
    assert.strictEqual(
      etaLine(page),
      `About 10 min left (6 to 18 min), done around ${done}`,
    );
    // The next update's estimate replaces it, on the same single timer.
    estimate(page, 30, 20, 45);
    assert.strictEqual(
      etaLine(page),
      'About 30 min left (20 to 45 min), done around ' +
        clockLabel(page, page.now + 30 * MIN),
    );
    assert.strictEqual(etaTimers(page), 1);
  });

  await test('the line words hours, a point estimate, an open lower bound and a finish on another day', () => {
    const page = runningPage();
    const around = minutes =>
      ', done around ' + clockLabel(page, NOON + minutes * MIN);
    estimate(page, 80, 50, 120);
    assert.strictEqual(
      etaLine(page),
      'About 1 h 20 min left (50 min to 2 h)' + around(80),
    );
    // The three times agree: no range to give.
    estimate(page, 180, 180, 180);
    assert.strictEqual(etaLine(page), 'About 3 h left' + around(180));
    // The likely time alone is a point estimate too.
    update(page, {etaAt: NOON + 25 * MIN});
    assert.strictEqual(etaLine(page), 'About 25 min left' + around(25));
    // It may be over within the minute, or take up to ten.
    estimate(page, 5, 0.5, 10);
    assert.strictEqual(
      etaLine(page),
      'About 5 min left (up to 10 min)' + around(5),
    );
    // "up to 5 min" would say nothing "About 5 min" does not.
    estimate(page, 5, 0.5, 5);
    assert.strictEqual(etaLine(page), 'About 5 min left' + around(5));
    // 59.6 minutes round to the hour.
    estimate(page, 59.6, 59.6, 59.6);
    assert.strictEqual(etaLine(page), 'About 1 h left' + around(59.6));
    // Tomorrow's 02:00 is named with its day.
    estimate(page, 14 * 60, 13 * 60, 15.5 * 60);
    const finish = NOON + 14 * 60 * MIN;
    assert.strictEqual(
      etaLine(page),
      'About 14 h left (13 h to 15 h 30 min), done around ' +
        new page.win.Date(finish).toLocaleDateString([], {weekday: 'short'}) +
        ' ' +
        clockLabel(page, finish),
    );
    // A task of days is told in days and hours, not in a hundred hours.
    const days = 4 * 1440 + 14 * 60 + 20;
    estimate(page, days, 4 * 1440, 5 * 1440 + 30);
    assert.strictEqual(
      etaLine(page),
      'About 4 d 14 h left (4 d to 5 d), done around ' +
        new page.win.Date(NOON + days * MIN).toLocaleDateString([], {
          weekday: 'short',
        }) +
        ' ' +
        clockLabel(page, NOON + days * MIN),
    );
    // Two days out, a range within one hour would read "2 d to 2 d".
    estimate(page, 2 * 1440 + 20, 2 * 1440 + 5, 2 * 1440 + 45);
    assert.ok(etaLine(page).startsWith('About 2 d left, done around '));
  });

  await test('under a minute the line says so; past the latest finish the task is taking longer than estimated', () => {
    const page = runningPage();
    estimate(page, 1.5, 1, 3);
    assert.strictEqual(
      etaLine(page),
      'About 2 min left (1 to 3 min), done around ' +
        clockLabel(page, NOON + 1.5 * MIN),
    );
    // 45 s left by the likely time, 2 min 15 s at the latest.
    advance(page, 45000);
    assert.strictEqual(etaLine(page), 'Less than a minute left (up to 2 min)');
    // 30 s before the latest finish.
    advance(page, 105000);
    assert.strictEqual(etaLine(page), 'Less than a minute left');
    // At the latest finish itself, still.
    advance(page, 30000);
    assert.strictEqual(etaLine(page), 'Less than a minute left');
    advance(page, 15000);
    assert.strictEqual(etaLine(page), 'Taking longer than estimated');
    assert.strictEqual(etaTimers(page), 1, 'the task still runs');
    // The next update brings a new estimate.
    estimate(page, 4, 2, 6);
    assert.strictEqual(
      etaLine(page),
      'About 4 min left (2 to 6 min), done around ' +
        clockLabel(page, page.now + 4 * MIN),
    );
  });

  await test('an update without an estimate shows no line and keeps no timer', () => {
    const page = runningPage();
    const report = page.win.document.getElementById('meta-info-content');
    // The agent could not tell (the task waits for the user): zeros.
    update(page, {
      content: 'Waiting for your answer.',
      etaAt: 0,
      etaLowAt: 0,
      etaHighAt: 0,
    });
    assert.ok(report.textContent.includes('Waiting for your answer.'));
    assert.strictEqual(etaLine(page), '');
    assert.strictEqual(etaTimers(page), 0);
    // An estimate, then an update that has none (no fields at all).
    estimate(page, 12, 8, 20);
    assert.notStrictEqual(etaLine(page), '');
    update(page, {content: 'Waiting again.'});
    assert.strictEqual(etaLine(page), '');
    assert.strictEqual(etaTimers(page), 0);
    // An estimate, then the daemon has no update any more.
    estimate(page, 12, 8, 20);
    assert.strictEqual(etaTimers(page), 1);
    update(page, {exists: false, sig: ''});
    assert.strictEqual(etaLine(page), '');
    assert.strictEqual(etaTimers(page), 0);
  });

  await test('the countdown ends with the task; the next task starts without the old estimate', () => {
    const page = runningPage();
    estimate(page, 12, 8, 20);
    assert.strictEqual(etaTimers(page), 1);
    send(page.win, {type: 'status', running: false});
    assert.strictEqual(etaLine(page), '');
    assert.strictEqual(etaTimers(page), 0);
    advance(page, 30000);
    assert.strictEqual(etaLine(page), '', 'nothing counts on');
    // The next task has no estimate until its own update brings one:
    // its line comes folded, and is asked for once the reader opens it.
    startTask(page.win, 'convert the rest');
    assert.strictEqual(etaLine(page), '');
    assert.strictEqual(etaTimers(page), 0);
    const asked = polls(page).length;
    openTaskInfo(page.win);
    assert.strictEqual(polls(page).length, asked + 1, 'asked when opened');
    assert.strictEqual(etaLine(page), '');
    estimate(page, 3, 2, 5);
    assert.strictEqual(
      etaLine(page),
      'About 3 min left (2 to 5 min), done around ' +
        clockLabel(page, page.now + 3 * MIN),
    );
  });

  await test('a tab switch drops the estimate of the tab left behind', () => {
    const page = runningPage();
    const {win} = page;
    const first = readyTabId(page.posted);
    estimate(page, 12, 8, 20);
    // A second, idle tab takes the screen.
    click(win, win.document.querySelector('#new-chat-btn'));
    assert.notStrictEqual(win._testApi.getActiveTabId(), first);
    assert.strictEqual(etaLine(page), '');
    assert.strictEqual(etaTimers(page), 0);
    // Back on the running tab the line waits for that tab's update.
    win._testApi.switchToTab(first);
    assert.strictEqual(etaLine(page), '');
    assert.strictEqual(lastPoll(page).tabId, first);
    estimate(page, 9, 6, 15);
    assert.strictEqual(
      etaLine(page),
      'About 9 min left (6 to 15 min), done around ' +
        clockLabel(page, page.now + 9 * MIN),
    );
    assert.strictEqual(etaTimers(page), 1);
  });

  await test('the Task Info line of a phone counts down too, also behind a file view, and a task that ends there stops the countdown', () => {
    const page = runningPage({desktop: false});
    const {win} = page;
    const chat = readyTabId(page.posted);
    const taskInfo = win.document.getElementById('task-info');
    estimate(page, 12, 8, 20);
    const done = clockLabel(page, NOON + 12 * MIN);
    assert.strictEqual(
      etaLine(page),
      `About 12 min left (8 to 20 min), done around ${done}`,
    );
    // A file view takes the screen in the chat's place, and the Task
    // Info line leaves it with the chat.
    send(win, {
      type: 'fileContent',
      name: 'report.html',
      path: '/cfg/dir/reports/report.html',
      content: '<h1>report</h1>',
    });
    const file = win._testApi.getActiveTabId();
    assert.notStrictEqual(file, chat);
    assert.notStrictEqual(taskInfo.parentNode.id, 'output');
    advance(page, 45000);
    // Back on the chat the line stands open as it was left, and its
    // estimate was counted down meanwhile.
    win._testApi.switchToTab(chat);
    assert.strictEqual(taskInfo.parentNode.id, 'output');
    assert.ok(!taskInfo.classList.contains('collapsed'));
    assert.strictEqual(
      etaLine(page),
      `About 11 min left (7 to 19 min), done around ${done}`,
    );
    // The task ends while the file view is shown.
    win._testApi.switchToTab(file);
    send(win, {type: 'task_done', tabId: chat});
    assert.strictEqual(etaLine(page), '');
    assert.strictEqual(etaTimers(page), 0);
  });

  await test('a Chats row whose daemon sent no estimate counts down to the one Task Progress shows', () => {
    const page = runningPage();
    // A daemon of an earlier release lists its running task with no
    // etaAt for as long as the task runs (an install leaves such a
    // daemon running until its tasks end; an older registered machine
    // is one too).  The row promises no estimate.
    const row = makeSession({is_running: true});
    sendHistory(page.win, page.posted, [row]);
    assertHistoryLines(page, 'running');
    // That daemon does answer Task Progress: its estimate of the task
    // (replyToPoll names task-1, the row's) is the row's too.
    estimate(page, 12, 8, 20);
    assert.strictEqual(
      etaLine(page),
      'About 12 min left (8 to 20 min), done around ' +
        clockLabel(page, NOON + 12 * MIN),
    );
    assertHistoryLines(page, '12m left');
    // A daemon that sends its estimate with the row is believed first;
    // rows rebuilt without one count down to the panel's again.
    sendHistory(page.win, page.posted, [
      Object.assign({}, row, {etaAt: page.now + 3 * MIN}),
    ]);
    assertHistoryLines(page, '3m left');
    sendHistory(page.win, page.posted, [row]);
    assertHistoryLines(page, '12m left');
    // An update that answers without an estimate leaves the panel and
    // the row with none.
    update(page, {});
    assert.strictEqual(etaLine(page), '');
    assertHistoryLines(page, 'running');
    // An estimate counts without a report too (the run that follows an
    // answer of nothing but the estimate), until the daemon has no
    // update of the task (its machine cannot be reached).
    update(page, {content: '', running: true, etaAt: page.now + 9 * MIN});
    assert.strictEqual(
      etaLine(page),
      'About 9 min left, done around ' + clockLabel(page, NOON + 9 * MIN),
    );
    assertHistoryLines(page, '9m left');
    update(page, {exists: false});
    assert.strictEqual(etaLine(page), '');
    assertHistoryLines(page, 'running');
  });

  await test('an estimate that says when it was asked for ages while the task keeps running', () => {
    const page = runningPage();
    const row = makeSession({is_running: true});
    sendHistory(page.win, page.posted, [row]);
    const around = seconds =>
      ', done around ' + clockLabel(page, NOON + seconds * 1000);
    // 10 min left (5 to 20) as of noon.  The times below are those of
    // kiss.agents.sorcar.eta_aging.aged, the same arithmetic
    // (test_eta_aging.py states them in seconds).
    const asked = {
      etaAt: NOON + 10 * MIN,
      etaLowAt: NOON + 5 * MIN,
      etaHighAt: NOON + 20 * MIN,
      etaAskedAt: NOON,
    };
    update(page, asked);
    assert.strictEqual(
      etaLine(page),
      'About 10 min left (5 to 20 min)' + around(600),
    );
    assertHistoryLines(page, '10m left');
    // A minute on, next to no finish is ruled out: a minute less.
    advance(page, 60000);
    assert.strictEqual(
      etaLine(page),
      'About 9 min left (4 to 19 min)' + around(600),
    );
    // At the likely time the task still runs: the time left has
    // stopped falling.
    advance(page, 540000);
    assert.strictEqual(
      etaLine(page),
      'About 4 min left (up to 14 min)' + around(600 + 264),
    );
    // Two hours on, long past the range, the task has the more left
    // the longer it has run.  Counted down, the line would have read
    // "Taking longer than estimated" for 100 minutes by now.
    advance(page, 6600000);
    assert.strictEqual(
      etaLine(page),
      'About 10 min left (1 to 34 min)' + around(7200 + 577),
    );
    assertHistoryLines(page, '10m left');
    // The Chats row ages the estimate its daemon sent with it too.
    sendHistory(page.win, page.posted, [Object.assign({}, row, asked)]);
    assertHistoryLines(page, '10m left');
  });

  await test('a point estimate ages too, and one asked for after the present is shown as it is', () => {
    const page = runningPage();
    const around = seconds =>
      ', done around ' + clockLabel(page, NOON + seconds * 1000);
    update(page, {etaAt: NOON + 10 * MIN, etaAskedAt: NOON});
    assert.strictEqual(etaLine(page), 'About 10 min left' + around(600));
    // An estimate without a range has a small spread of its own.
    advance(page, 540000);
    assert.strictEqual(
      etaLine(page),
      'About 1 min left (up to 2 min)' + around(540 + 71),
    );
    advance(page, 120000);
    assert.strictEqual(
      etaLine(page),
      'Less than a minute left (up to 1 min)',
    );
    // A daemon whose clock runs ahead of the page's asked "later than
    // now": nothing has aged, the estimate is counted down.
    update(page, {
      etaAt: page.now + 10 * MIN,
      etaAskedAt: page.now + 2 * MIN,
    });
    assert.strictEqual(etaLine(page), 'About 10 min left' + around(660 + 600));
    advance(page, 60000);
    assert.strictEqual(etaLine(page), 'About 9 min left' + around(660 + 600));
  });

  report('taskProgressEta');
}

main().catch(e => {
  console.error(e);
  process.exit(1);
});
