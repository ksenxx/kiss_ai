// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

'use strict';

// The collapsible chat panel's header shows the status icon of the
// chat's LAST task: the same "?", spinner, cross or tick that task's
// own row shows, and nothing when that task settled before the page
// loaded.  Runs with: node test/historyChatHeaderStatusIcon.test.js

const assert = require('assert');
const {send, ofType, sendEmptyWorkDir} = require('./simplify2_harness');
const {
  sendHistory,
  sendHistoryPage,
  lastGetHistory,
  chatHeader: header,
} = require('./history_helpers');
const {
  makePage,
  openSidebar,
  makeRow,
  group,
  headerMark,
  rowMark,
} = require('./historyChatHeaderStatus_helpers');
const {HEADER_MARKS} = require('./pageVariant_helpers');

/** The header icon mirrors the row icon of task *taskId* class for class. */
function assertMirrors(win, chatId, taskId, where) {
  const h = headerMark(win, chatId);
  const r = rowMark(win, taskId);
  assert.ok(r, 'the row of task ' + taskId + ' shows an icon ' + where);
  assert.ok(h, 'the header of ' + chatId + ' shows an icon ' + where);
  const rowClasses = Array.from(r.classList).sort();
  const headerClasses = Array.from(h.classList)
    .filter(c => c !== 'history-chat-status')
    .sort();
  assert.deepStrictEqual(headerClasses, rowClasses, 'same icon ' + where);
  assert.strictEqual(h.textContent, r.textContent, 'same glyph ' + where);
  assert.strictEqual(
    h.dataset.tooltip,
    r.dataset.tooltip,
    'same tooltip ' + where,
  );
  assert.strictEqual(
    h.getAttribute('aria-label'),
    r.getAttribute('aria-label'),
    'same label ' + where,
  );
  // Before the title; then the marks a build of the page shows after
  // the title (pageVariant_helpers.js; hidden: these chats have nothing
  // for them to show), the fold button, the "…" button and the menu it
  // opens (the action strip).
  const btn = header(win, chatId);
  assert.strictEqual(btn.children[0], h, 'icon first ' + where);
  assert.deepStrictEqual(
    Array.from(btn.children)
      .slice(1)
      .map(el => el.classList[el.classList.length - 1]),
    [
      'history-chat-title',
      ...HEADER_MARKS,
      'history-chat-collapse',
      'sidebar-item-more',
      'history-chat-actions',
      'sidebar-item-sub',
    ],
    'title, fold button, "…" button, menu and subtitle ' + where,
  );
  assert.strictEqual(
    btn.querySelector('.sidebar-item-sub').textContent,
    r.parentElement.querySelector('.sidebar-item-sub').textContent,
    'the time and machine follow the same task as the icon ' + where,
  );
  for (const mark of HEADER_MARKS) {
    assert.strictEqual(
      btn.querySelector(':scope > .' + mark).hidden,
      true,
      mark + ' has nothing to show ' + where,
    );
  }
  assert.strictEqual(
    win.getComputedStyle(h).marginRight,
    '6px',
    'the icon is spaced by its own header margin, not the row margin ' + where,
  );
}

function testHeaderShowsLastTaskIcon() {
  const {win, posted} = makePage();
  openSidebar(win);
  sendEmptyWorkDir(win);
  // Newest first, as the daemon sends them.  Each chat's newest task
  // decides its header's icon regardless of its older tasks.
  sendHistory(win, posted, [
    // chat A: last task running, older one failed.
    makeRow({
      id: 'A',
      task_id: 1,
      is_running: true,
      startTs: 1_700_000_900_000,
    }),
    makeRow({id: 'A', task_id: 2, failed: true, startTs: 1_700_000_800_000}),
    // chat B: last task waiting for an answer.
    makeRow({
      id: 'B',
      task_id: 3,
      is_running: true,
      awaiting_answer: true,
      startTs: 1_700_000_700_000,
    }),
    // chat C: last task failed, older one running.
    makeRow({
      id: 'C',
      task_id: 4,
      failed: true,
      startTs: 1_700_000_600_000,
      endTs: win.Date.now() - 90_000,
      machine: 'worker',
    }),
    makeRow({
      id: 'C',
      task_id: 5,
      is_running: true,
      startTs: 1_700_000_500_000,
    }),
    // chat D: last task succeeded before the page loaded.
    makeRow({id: 'D', task_id: 6, startTs: 1_700_000_400_000}),
    makeRow({id: 'D', task_id: 7, failed: true, startTs: 1_700_000_300_000}),
  ]);
  assertMirrors(win, 'A', 1, 'chat A (running)');
  assertMirrors(win, 'B', 3, 'chat B (asking)');
  assertMirrors(win, 'C', 4, 'chat C (failed)');
  assert.strictEqual(
    header(win, 'C').querySelector('.sidebar-item-sub').textContent,
    'failed · worker · 1 minute ago',
    'an older local row cannot relabel a newer remote task',
  );
  assertMirrors(win, 'D', 6, 'chat D (succeeded)');
  assert.ok(headerMark(win, 'D').classList.contains('status-tick'), 'a tick');
  assert.ok(
    rowMark(win, 7).classList.contains('status-cross'),
    'the older failed row keeps its cross',
  );
  // Clicking the icon (part of the header) opens the chat, as the rest
  // of the header does; only the fold button folds the panel.
  const a = group(win, 'A');
  const before = a.classList.contains('collapsed');
  posted.length = 0;
  headerMark(win, 'A').click();
  assert.strictEqual(
    a.classList.contains('collapsed'),
    before,
    'the icon never folds the panel',
  );
  const resumes = ofType(posted, 'resumeSession');
  assert.strictEqual(resumes.length, 1, 'the icon opens the chat');
  assert.strictEqual(resumes[0].chatId, 'A');
  win.close();
  console.log("  ok - the chat header shows its last task's icon");
}

function testHeaderFollowsTaskStatus() {
  const {win, posted} = makePage();
  openSidebar(win);
  sendEmptyWorkDir(win);
  sendHistory(win, posted, [
    makeRow({
      id: 'A',
      task_id: 1,
      is_running: true,
      startTs: 1_700_000_900_000,
    }),
  ]);
  assertMirrors(win, 'A', 1, 'while running');

  // A new estimate alone changes the title's second line, not its icon.
  for (const [etaAt, status] of [
    [win.Date.now() + 3_930_000, '1h 6m left'],
    [win.Date.now() - 60_000, 'past estimate'],
    [0, 'time left unknown'],
  ]) {
    posted.length = 0;
    send(win, {type: 'tasks_updated'});
    sendHistory(win, posted, [
      makeRow({id: 'A', task_id: 1, is_running: true, etaAt}),
    ]);
    assertMirrors(win, 'A', 1, status);
    assert.strictEqual(
      header(win, 'A').querySelector('.sidebar-item-sub').textContent,
      status,
    );
  }

  // The task asks a question: the header shows the "?" too.
  posted.length = 0;
  send(win, {type: 'tasks_updated'});
  sendHistory(win, posted, [
    makeRow({
      id: 'A',
      task_id: 1,
      is_running: true,
      awaiting_answer: true,
      startTs: 1_700_000_900_000,
    }),
  ]);
  assertMirrors(win, 'A', 1, 'while asking');

  // Answered and finished: the tick, on both.
  posted.length = 0;
  send(win, {type: 'tasks_updated'});
  sendHistory(win, posted, [
    makeRow({id: 'A', task_id: 1, startTs: 1_700_000_900_000, endTs: 1}),
  ]);
  assertMirrors(win, 'A', 1, 'once completed');
  assert.ok(headerMark(win, 'A').classList.contains('status-tick'), 'a tick');

  // A newer task launched in the same chat fails: the header follows
  // the new last task, not the completed older one.
  posted.length = 0;
  send(win, {type: 'tasks_updated'});
  sendHistory(win, posted, [
    makeRow({id: 'A', task_id: 2, failed: true, startTs: 1_700_000_950_000}),
    makeRow({id: 'A', task_id: 1, startTs: 1_700_000_900_000, endTs: 1}),
  ]);
  assertMirrors(win, 'A', 2, 'after a newer task failed');
  assert.ok(headerMark(win, 'A').classList.contains('status-cross'), 'a cross');
  win.close();
  console.log(
    '  ok - the header icon follows the last task through its states',
  );
}

function testNewestLaunchWinsAcrossPagesAndOrder() {
  const {win, posted} = makePage();
  openSidebar(win);
  sendEmptyWorkDir(win);
  // A full first page (50 rows) whose chat A's newest task is running.
  const page = [
    makeRow({
      id: 'A',
      task_id: 1,
      is_running: true,
      startTs: 1_700_000_900_000,
    }),
  ];
  for (let i = 2; i <= 50; i++) {
    page.push(
      makeRow({id: 'X' + i, task_id: i, startTs: 1_700_000_900_000 - i * 1000}),
    );
  }
  sendHistory(win, posted, page);
  assertMirrors(win, 'A', 1, 'from the first page');

  // The second page brings an OLDER failed task of chat A: the header
  // keeps the newer task's spinner.
  const list = win.document.getElementById('history-list');
  Object.defineProperty(list, 'scrollHeight', {
    value: 1000,
    configurable: true,
  });
  Object.defineProperty(list, 'clientHeight', {value: 100, configurable: true});
  list.scrollTop = 900;
  list.dispatchEvent(new win.Event('scroll'));
  const req = lastGetHistory(posted);
  assert.ok(req && req.offset === 50, 'the scroll asked for the next page');
  sendHistoryPage(win, posted, 50, [
    makeRow({id: 'A', task_id: 60, failed: true, startTs: 1_700_000_100_000}),
  ]);
  assert.ok(
    rowMark(win, 60).classList.contains('status-cross'),
    'the older row shows its cross',
  );
  assertMirrors(win, 'A', 1, 'after the older page arrived');

  // Rows out of order (an older row first): the newer launch still
  // decides the header, and an undated row never displaces a dated one.
  posted.length = 0;
  send(win, {type: 'tasks_updated'});
  sendHistory(win, posted, [
    makeRow({id: 'B', task_id: 70, failed: true, startTs: 1_700_000_100_000}),
    makeRow({
      id: 'B',
      task_id: 71,
      is_running: true,
      startTs: 1_700_000_200_000,
    }),
    makeRow({id: 'B', task_id: 72, failed: true, startTs: 0, timestamp: null}),
    makeRow({id: 'C', task_id: 80, failed: true, startTs: 0, timestamp: null}),
    makeRow({
      id: 'C',
      task_id: 81,
      is_running: true,
      startTs: 1_700_000_200_000,
    }),
    // Same launch instant: the row seen first keeps the header.
    makeRow({
      id: 'D',
      task_id: 90,
      is_running: true,
      startTs: 1_700_000_200_000,
    }),
    makeRow({id: 'D', task_id: 91, failed: true, startTs: 1_700_000_200_000}),
    // An older failed row first, then the newer succeeded last task:
    // the cross put up for the older row gives way to the tick.
    makeRow({id: 'E', task_id: 95, failed: true, startTs: 1_700_000_100_000}),
    makeRow({id: 'E', task_id: 96, startTs: 1_700_000_200_000}),
  ]);
  assertMirrors(win, 'B', 71, 'the newer launch wins out of order');
  assertMirrors(win, 'C', 81, 'a dated row displaces an undated one');
  assertMirrors(win, 'D', 90, 'the first row wins a tie');
  assertMirrors(win, 'E', 96, 'a succeeded newer task replaces the cross');
  assert.ok(headerMark(win, 'E').classList.contains('status-tick'), 'a tick');
  assert.ok(
    rowMark(win, 95).classList.contains('status-cross'),
    'the older row keeps its cross',
  );
  win.close();
  console.log(
    '  ok - the newest launch decides the header across pages and order',
  );
}

function main() {
  testHeaderShowsLastTaskIcon();
  testHeaderFollowsTaskStatus();
  testNewestLaunchWinsAcrossPagesAndOrder();
  console.log('\n3 passed, 0 failed');
}

try {
  main();
} catch (e) {
  console.error(e);
  process.exit(1);
}
