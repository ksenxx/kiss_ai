// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// End-to-end (JSDOM) tests for the lifetime of the file-link bookkeeping.
//
// A candidate file path is registered in two module-level sets while its
// `checkPaths` -> `pathsExist` round trip is in flight:
//   _pendingFileLinkSpans  the DOM nodes waiting to be promoted
//   _pendingPathChecks     the "tabId\0workDir\0path" triples in flight
//
// Entries used to leave those sets ONLY when a matching reply arrived, so
//   * a closed or cleared transcript kept its detached spans alive for
//     the rest of the session, and every later reply had to walk them;
//   * a reply that could never arrive (the daemon died between request
//     and reply) permanently suppressed re-checks of that triple, so
//     those paths stayed grey forever even though the file existed.

'use strict';

const assert = require('assert');
const {send} = require('./simplify2_harness');
const links = require('./file_link_helpers');
const {makeWorkDirPage, pendingCounts, checkPathCommands} = links;
const {findLinks, findMissing, twoTabsWithPendingLinks, sendToolResult} = links;

const WORK_DIR = '/tmp/kiss-link-cleanup';

function isOpen(win, tabId) {
  return win._testApi.openTabs().some(t => t.id === tabId);
}

// Without a row of chat tabs there is no close button for a chat; an
// idle chat is closed by leaving it. Pressing "+" moves to a fresh chat and
// retires the one on screen (no task running, no question, no draft);
// "+" on a chat that is still new only focuses the composer, so the
// daemon's task-text echo makes the chat "used" first.
function leaveAndRetire(win, tabId) {
  assert.strictEqual(win._testApi.getActiveTabId(), tabId);
  send(win, {type: 'setTaskText', text: 'first task', tabId});
  win.document.getElementById('new-chat-btn').click();
  assert.notStrictEqual(win._testApi.getActiveTabId(), tabId);
  assert.ok(!isOpen(win, tabId), `tab ${tabId} must have been retired`);
}

// A dropped connection is the one case where the reply can never come.
// Until it was handled, the in-flight key survived the outage and every
// later panel mentioning that path sent nothing at all.
function testLostReplyDoesNotWedgeThePathForEver() {
  const {win, posted} = makeWorkDirPage(WORK_DIR);
  const tabId = win._testApi.getActiveTabId();

  sendToolResult(win, tabId, 'wrote ./src/foo.py', WORK_DIR);
  assert.deepStrictEqual(
    checkPathCommands(posted).map(c => c.paths),
    [['./src/foo.py']],
    'the first panel must ask whether the path exists',
  );

  // While the check is in flight a second panel mentions the same path.
  // No second request is needed -- the one reply resolves both spans --
  // so this must stay deduped.
  posted.length = 0;
  sendToolResult(win, tabId, 'read ./src/foo.py again', WORK_DIR);
  assert.deepStrictEqual(
    checkPathCommands(posted),
    [],
    'a check already in flight must not be sent twice',
  );

  // The daemon dies before answering, then comes back: the reconnect
  // re-asks about the path (fileLinkReissueOnReconnect pins the reissue).
  send(win, {type: 'daemonStatus', connected: false});
  posted.length = 0;
  send(win, {type: 'daemonStatus', connected: true});
  assert.strictEqual(
    checkPathCommands(posted).length,
    1,
    'precondition: reissued',
  );

  // That reissue is itself in flight now, so a later panel mentioning
  // the same path is deduped against it rather than asking a third time.
  posted.length = 0;
  sendToolResult(win, tabId, 'and ./src/foo.py once more', WORK_DIR);
  assert.deepStrictEqual(
    checkPathCommands(posted),
    [],
    'the reissued check is in flight, so a later panel must not ask again',
  );

  // ...and the eventual reply still resolves every span of that path,
  // including the ones rendered before the outage.
  send(win, {
    type: 'pathsExist',
    tabId,
    workDir: WORK_DIR,
    results: {'./src/foo.py': true},
  });
  assert.strictEqual(
    win.document.querySelectorAll('#output [data-path="./src/foo.py"]').length,
    3,
    'every span of that path must become a link',
  );
  win.close();
  console.log('  ok - a lost reply does not wedge the path for ever');
}

function testClosingATabReleasesItsPendingSpans() {
  const {win} = makeWorkDirPage(WORK_DIR);
  win._testApi.createNewTab();
  const tabB = win._testApi.getActiveTabId();

  // Twenty panels in the tab, none of them ever answered.
  for (let i = 0; i < 20; i += 1) {
    sendToolResult(win, tabB, `touched ./src/gen${i}.py`, WORK_DIR);
  }
  const before = pendingCounts(win);
  assert.strictEqual(before.spans, 20, 'twenty spans must be waiting');
  assert.strictEqual(before.checks, 20, 'twenty checks must be in flight');

  // "+" moves the user to a fresh chat (the transcript of B detaches
  // into its fragment) and closes the idle chat B behind them.
  leaveAndRetire(win, tabB);
  const after = pendingCounts(win);
  assert.strictEqual(
    after.spans,
    0,
    'a closed tab must release its detached spans — they are unreachable ' +
      'DOM that every later reply would still have to walk',
  );
  assert.strictEqual(
    after.checks,
    0,
    'a closed tab must release its in-flight check keys',
  );
  win.close();
  console.log('  ok - closing a tab releases its pending file links');
}

// A transcript reset by `clear` (a new task starts in the tab) or by
// `showWelcome` (the tab goes back to the welcome screen) discards its
// spans, in a background tab and in the one on screen alike.
function testResettingATranscriptReleasesItsPendingSpans(type) {
  const {win} = makeWorkDirPage(WORK_DIR);
  const {first, second} = twoTabsWithPendingLinks(win, WORK_DIR);
  assert.deepStrictEqual(
    pendingCounts(win),
    {spans: 2, checks: 2},
    'both tabs must have a span waiting',
  );

  send(win, {type, tabId: second});
  assert.deepStrictEqual(
    pendingCounts(win),
    {spans: 1, checks: 1},
    `${type} of a background tab must release exactly that tab's spans`,
  );

  send(win, {type, tabId: first});
  assert.deepStrictEqual(
    pendingCounts(win),
    {spans: 0, checks: 0},
    `${type} of the visible tab must release its spans too`,
  );
  win.close();
  console.log(`  ok - ${type} releases the pending file links of its tab`);
}

// Audit 2026-12-21 (P260-13): a panel the transcript loses for good
// (an early prompt the authoritative one rewrites, a session's result
// the merged one replaces) takes its spans out of the registry: no
// reply could promote them, and a reconnect must not ask about them
// again.
function testPanelsRemovedForGoodReleaseTheirSpans() {
  const {win, posted} = makeWorkDirPage(WORK_DIR);
  const tabId = win._testApi.getActiveTabId();
  send(win, {type: 'prompt', text: 'see ./src/early.py', early: true, tabId});
  send(win, {type: 'prompt', text: 'see ./src/final.py', tabId});
  send(win, {
    type: 'result',
    success: true,
    is_continue: true,
    summary: 'handoff ./src/handoff.py',
    tabId,
  });
  send(win, {
    type: 'result',
    success: true,
    summary:
      '<h3>Previous Session 1</h3><p>handoff</p>\n\n---\n\n' +
      '<p>done ./src/done.py</p>',
    tabId,
  });
  assert.strictEqual(
    pendingCounts(win).spans,
    2,
    'only the spans still in the transcript wait for a reply',
  );
  const before = checkPathCommands(posted).length;
  send(win, {type: 'daemonStatus', connected: false});
  send(win, {type: 'daemonStatus', connected: true});
  const reissued = checkPathCommands(posted)
    .slice(before)
    .flatMap(c => c.paths)
    .sort();
  assert.deepStrictEqual(
    reissued,
    ['./src/done.py', './src/final.py'],
    'a reconnect asks only about the paths still on screen',
  );
  win.close();
  console.log('  ok - panels removed for good release their file links');
}

// An ordinary answered round trip emptying both sets is the tail of
// fileLinkReissueOnReconnect.testReconnectReissuesTheLostCheck.

// Audit 2026-11-08 (W6 F1): a transcript replaced (task_events) while a
// path check of it is still unanswered.  The replacement asks about
// the same path afresh, and the daemon answers both in order: the old
// reply must not settle the new transcript's span (the newer check
// read the disk later), whichever way the two answers go.
function testAReplacedTranscriptIgnoresTheOldCheckReply(oldExists) {
  const {win, posted} = makeWorkDirPage(WORK_DIR);
  const tabId = win._testApi.getActiveTabId();
  const file = WORK_DIR + '/report.txt';
  send(win, {type: 'prompt', text: file, tabId});
  const asks = () =>
    checkPathCommands(posted).filter(c => c.paths.includes(file));
  assert.strictEqual(asks().length, 1);
  send(win, {
    type: 'task_events',
    tabId,
    task_id: 'task-w6',
    task: 'Task',
    events: [{type: 'prompt', text: file}],
  });
  assert.strictEqual(asks().length, 2, 'the replacement asks afresh');
  assert.deepStrictEqual(pendingCounts(win), {spans: 1, checks: 1});
  const reply = (cmd, exists) =>
    send(win, {
      type: 'pathsExist',
      tabId: cmd.tabId,
      workDir: cmd.workDir,
      results: {[file]: exists},
    });
  reply(asks()[0], oldExists);
  assert.deepStrictEqual(
    pendingCounts(win),
    {spans: 1, checks: 1},
    "BUG - the old check's reply settled the replacement's span",
  );
  reply(asks()[1], !oldExists);
  assert.deepStrictEqual(pendingCounts(win), {spans: 0, checks: 0});
  assert.strictEqual(findLinks(win, file).length, oldExists ? 0 : 1);
  assert.strictEqual(findMissing(win, file).length, oldExists ? 1 : 0);
  // The replacement's own reply was the last word: a later check of
  // the path (another panel) is answered normally.
  sendToolResult(win, tabId, 'again ' + file, WORK_DIR);
  assert.strictEqual(asks().length, 3);
  reply(asks()[2], true);
  assert.deepStrictEqual(pendingCounts(win), {spans: 0, checks: 0});
  assert.strictEqual(findLinks(win, file).length, oldExists ? 1 : 2);
  win.close();
  console.log(
    "  ok - a replaced transcript ignores the old check's reply (old " +
      (oldExists ? 'positive' : 'negative') +
      ')',
  );
}

function main() {
  testLostReplyDoesNotWedgeThePathForEver();
  testClosingATabReleasesItsPendingSpans();
  testResettingATranscriptReleasesItsPendingSpans('clear');
  testResettingATranscriptReleasesItsPendingSpans('showWelcome');
  testPanelsRemovedForGoodReleaseTheirSpans();
  testAReplacedTranscriptIgnoresTheOldCheckReply(true);
  testAReplacedTranscriptIgnoresTheOldCheckReply(false);
  console.log('fileLinkPendingCleanup.test.js: all tests passed');
}

main();
