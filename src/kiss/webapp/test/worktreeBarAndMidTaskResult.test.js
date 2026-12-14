// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// End-to-end (JSDOM) tests for the post-task worktree bar and for the
// worktree events the agent's own tools raise MID-task:
//
//   * the worktree bar's third button, "Do nothing", must send
//     ``worktreeAction`` with ``action: 'nothing'`` (the daemon then
//     detaches from the worktree, leaving it on disk as it is);
//   * an ``autocommit_done`` (the manual Git Commit button) must never
//     dismiss a pending worktree bar, whose branch it says nothing
//     about, and ``clear`` must not retire it either;
//   * ``worktree_created`` (the agent called ``create_worktree``) and
//     ``worktree_result`` with ``action: 'merge'`` (the agent called
//     ``commit_and_merge``) arrive while the task is still running:
//     no bar is up, nothing throws, the merge outcome lands in the
//     transcript and the composer stays usable.

'use strict';

const assert = require('assert');
const {makePage, send, click, plain} = require('./simplify2_harness');
const {bar, barButtons} = require('./worktree_bar_helpers');

function clickBarButton(win, text) {
  const btn = barButtons(win).find(b => b.textContent === text);
  assert.ok(btn, `the bar must have a "${text}" button`);
  click(win, btn);
  return btn;
}

function inputHidden(win) {
  return (
    win.document.getElementById('input-container').style.display === 'none'
  );
}

function outputText(win) {
  return win.document.getElementById('output').textContent;
}

function sendWorktreeDone(win, tabId) {
  send(win, {
    type: 'worktree_done',
    branch: 'kiss/wt-1',
    worktreeDir: '/repo/.kiss-worktrees/kiss_wt-1',
    originalBranch: 'main',
    changedFiles: ['a.txt'],
    tabId,
  });
}

function testWorktreeBarHasDoNothing() {
  const {win, posted} = makePage();
  const tabId = win._testApi.getActiveTabId();

  sendWorktreeDone(win, tabId);
  assert.ok(bar(win), 'worktree_done must show the action bar');
  // The three buttons and their order: ui_antipattern_destructive_confirm.

  const btn = clickBarButton(win, 'Do nothing');
  assert.deepStrictEqual(
    plain(posted[posted.length - 1]),
    {type: 'worktreeAction', action: 'nothing', tabId},
    '"Do nothing" must send worktreeAction/nothing for the owner tab',
  );
  assert.ok(btn.disabled, 'the clicked bar must disarm while in flight');

  // The daemon detached and answered success (kept: the worktree
  // stays on disk); the bar must go and the input must come back.
  send(win, {
    type: 'worktree_result',
    success: true,
    kept: true,
    message: "Left branch 'kiss/wt-1' and its worktree as they are.",
    tabId,
  });
  assert.strictEqual(bar(win), null, 'the result must dismiss the bar');
  assert.ok(!inputHidden(win), 'the input box must be restored');
  assert.ok(
    outputText(win).includes('Left branch'),
    'the outcome must be reported in the transcript',
  );
  win.close();
  console.log('  ok - worktree bar offers Do nothing and wires it up');
}

function testAutocommitDoneAndClearLeaveWorktreeBarAlone() {
  const {win} = makePage();
  const tabId = win._testApi.getActiveTabId();

  sendWorktreeDone(win, tabId);
  assert.ok(bar(win), 'the worktree bar must be up');

  // A settings-drawer Git Commit on the MAIN tree finishing says
  // nothing about the still-undecided worktree branch.
  send(win, {
    type: 'autocommit_done',
    success: true,
    committed: true,
    manual: true,
    message: 'chore: main tree commit',
    tabId,
  });
  assert.ok(
    bar(win),
    'autocommit_done must NOT dismiss a pending worktree bar',
  );

  // A new task starting in the tab does not retire it either: the
  // pending branch outlives the transcript and has its own
  // daemon-side lifecycle.
  send(win, {type: 'clear', tabId});
  assert.ok(bar(win), 'clear must NOT retire a pending worktree bar');
  win.close();
  console.log('  ok - autocommit_done and clear leave a worktree bar alone');
}

function testMidTaskWorktreeEventsRenderWithoutBar() {
  const {win, posted} = makePage();
  const tabId = win._testApi.getActiveTabId();

  send(win, {type: 'clear', tabId});
  send(win, {type: 'status', running: true, tabId});

  // The agent called create_worktree: the daemon records the
  // worktree and tells the client, which has nothing to show yet.
  send(win, {
    type: 'worktree_created',
    branch: 'kiss/wt-7',
    worktreeDir: '/repo/.kiss-worktrees/kiss_wt-7',
    worktreeWorkDir: '/repo/.kiss-worktrees/kiss_wt-7',
    tabId,
  });
  assert.strictEqual(bar(win), null, 'worktree_created must show no bar');
  assert.ok(!inputHidden(win), 'the composer must stay usable');

  // The agent called commit_and_merge: a merge progress line, then
  // the terminal result, both while the task is still running.
  send(win, {type: 'worktree_progress', message: 'Merging…', tabId});
  assert.ok(
    win.document.querySelector('#output .ev.wt-progress'),
    'worktree_progress must render its live line',
  );
  const before = posted.length;
  send(win, {
    type: 'worktree_result',
    action: 'merge',
    branch: 'kiss/wt-7',
    success: true,
    message: "Merged branch 'kiss/wt-7' into main.",
    tabId,
  });
  assert.strictEqual(
    win.document.querySelector('#output .ev.wt-progress'),
    null,
    'the result must clear the progress line',
  );
  assert.ok(
    win.document.querySelector('#output .ev.wt-result-ok'),
    'a successful mid-task merge must render a success line',
  );
  assert.ok(
    outputText(win).includes("Merged branch 'kiss/wt-7' into main."),
    'the merge outcome must be in the transcript',
  );
  assert.strictEqual(bar(win), null, 'no bar is pending for it to dismiss');
  assert.ok(!inputHidden(win), 'the composer must stay usable');
  assert.strictEqual(
    posted.length,
    before,
    'a mid-task worktree_result must send nothing back to the host',
  );

  // A failed merge reports in the error style.
  send(win, {
    type: 'worktree_result',
    action: 'merge',
    branch: 'kiss/wt-7',
    success: false,
    message: 'Merge conflict in a.txt.',
    tabId,
  });
  assert.ok(
    win.document.querySelector('#output .ev.wt-result-err'),
    'a failed mid-task merge must render an error line',
  );
  assert.ok(
    outputText(win).includes('Merge conflict in a.txt.'),
    'the failure must be in the transcript',
  );
  win.close();
  console.log(
    '  ok - mid-task worktree_created / worktree_result render inline',
  );
}

function testMidTaskWorktreeResultOnBackgroundTab() {
  const {win} = makePage();
  const tabA = win._testApi.getActiveTabId();
  send(win, {type: 'clear', tabId: tabA});
  send(win, {type: 'status', running: true, tabId: tabA});

  // Open and switch to a second tab so tab A's events are deferred
  // into its hidden fragment.
  win._testApi.createNewTab();
  const tabB = win._testApi.getActiveTabId();
  assert.notStrictEqual(tabA, tabB, 'a second tab must be active');

  send(win, {
    type: 'worktree_created',
    branch: 'kiss/wt-8',
    worktreeDir: '/repo/.kiss-worktrees/kiss_wt-8',
    tabId: tabA,
  });
  send(win, {
    type: 'worktree_result',
    action: 'merge',
    branch: 'kiss/wt-8',
    success: true,
    message: "Merged branch 'kiss/wt-8' into main.",
    tabId: tabA,
  });
  assert.strictEqual(bar(win), null, 'the visible tab must show no bar');
  assert.ok(
    !outputText(win).includes('kiss/wt-8'),
    "tab A's merge outcome must not paint the visible tab",
  );

  win._testApi.switchToTab(tabA);
  assert.ok(
    outputText(win).includes("Merged branch 'kiss/wt-8' into main."),
    "switching back must show tab A's merge outcome",
  );
  assert.strictEqual(bar(win), null, 'tab A holds no pending bar');
  win.close();
  console.log('  ok - a hidden tab keeps its mid-task merge outcome');
}

// 2026-11-04 W5 F4: the result of a worktree action is a one-off
// broadcast to this connection.  Dropped with the connection, it never
// comes (the replay carries no decision that is over), so the outage
// re-arms the bar: a retry gets the daemon's "no pending worktree"
// answer and the bar goes, visible or parked on a background tab.
function testLostWorktreeResultRearmsTheBar() {
  for (const background of [false, true]) {
    const {win, posted} = makePage();
    const tabId = win._testApi.getActiveTabId();
    send(win, {type: 'daemonStatus', connected: true});
    send(win, {type: 'clear', tabId});
    send(win, {type: 'status', running: false, tabId});
    sendWorktreeDone(win, tabId);
    clickBarButton(win, 'Do nothing');
    assert.strictEqual(posted.filter(m => m.type === 'worktreeAction').length, 1);
    assert.ok(barButtons(win).every(b => b.disabled), 'disarmed while in flight');
    if (background) win._testApi.createNewTab();
    send(win, {type: 'daemonStatus', connected: false, reconnecting: true});
    send(win, {type: 'daemonStatus', connected: true, reconnecting: true});
    if (background) win._testApi.switchToTab(tabId);
    assert.ok(bar(win), 'the bar is still up after the outage');
    assert.ok(inputHidden(win));
    assert.ok(
      barButtons(win).every(b => !b.disabled),
      'the outage re-arms the bar (' + (background ? 'parked' : 'visible') + ')',
    );
    clickBarButton(win, 'Do nothing');
    assert.strictEqual(posted.filter(m => m.type === 'worktreeAction').length, 2);
    send(win, {
      type: 'worktree_result',
      tabId,
      success: false,
      message: 'No pending worktree changes to act on',
    });
    assert.strictEqual(bar(win), null, 'the stale bar is dismissed');
    assert.ok(!inputHidden(win), 'the composer is back');
    win.close();
  }
  console.log('  ok - an outage re-arms a worktree bar whose result it swallowed');
}

// Audit 2026-12 (W6-1): a press named the tab only.  Delivered late
// (the transport holds a press made while the socket closes for the
// next connection), after another surface settled the bar's worktrees
// and a later task of the tab left its own, it merged or deleted that
// task's work.  A press now says which worktrees its bar was shown
// for, and the daemon refuses one shown for others.
function testBarButtonsNameTheWorktreesOfTheirBar() {
  const {win, posted} = makePage();
  const tabId = win._testApi.getActiveTabId();
  const done = name => ({
    type: 'worktree_done',
    branch: name,
    worktreeDir: '/repo/.kiss-worktrees/' + name,
    worktrees: [{branch: name, worktreeDir: '/repo/.kiss-worktrees/' + name}],
    tabId,
  });
  const pressed = () =>
    plain(posted.filter(m => m.type === 'worktreeAction').pop());
  send(win, done('task-a'));
  clickBarButton(win, 'Auto-commit and merge');
  assert.deepStrictEqual(pressed(), {
    type: 'worktreeAction',
    action: 'merge',
    tabId,
    worktrees: done('task-a').worktrees,
  });
  // The bar of a later task, built while its tab is in the background,
  // names that task's worktrees.
  win._testApi.createNewTab();
  send(win, done('task-b'));
  win._testApi.switchToTab(tabId);
  clickBarButton(win, 'Do nothing');
  assert.deepStrictEqual(
    [pressed().action, pressed().worktrees],
    ['nothing', done('task-b').worktrees],
  );
  // So does Discard, sent by its confirmation.
  send(win, {type: 'worktree_result', tabId, success: false, retryable: true});
  clickBarButton(win, 'Discard');
  click(win, win.document.querySelector('.wt-bar .wt-confirm-yes'));
  assert.deepStrictEqual(
    [pressed().action, pressed().worktrees],
    ['discard', done('task-b').worktrees],
  );
  win.close();
  console.log('  ok - a bar button names the worktrees its bar was shown for');
}

function main() {
  testWorktreeBarHasDoNothing();
  testBarButtonsNameTheWorktreesOfTheirBar();
  testAutocommitDoneAndClearLeaveWorktreeBarAlone();
  testMidTaskWorktreeEventsRenderWithoutBar();
  testMidTaskWorktreeResultOnBackgroundTab();
  testLostWorktreeResultRearmsTheBar();
  console.log('worktreeBarAndMidTaskResult.test.js: all tests passed');
}

main();
