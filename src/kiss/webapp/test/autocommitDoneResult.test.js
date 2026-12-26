// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// The daemon broadcasts ONE `autocommit_done` per Git Commit, stamped
// with the owning tab id (src/kiss/tests/server/test_single_owner_ui_broadcast.py:
// no per-viewer fan-out, no `mirrorOf`).  The page owning that tab
// appends the outcome as a result panel and shows no blocking action
// bar for it.

'use strict';

const assert = require('assert');
const {makePage, send, stubRaf} = require('./simplify2_harness');

function testAutocommitDoneAppendsResultPanel() {
  const {win} = makePage({beforeScripts: stubRaf});
  send(win, {
    type: 'autocommit_done',
    tabId: win._testApi.getActiveTabId(),
    success: true,
    committed: true,
    message: 'Committed: chore',
  });
  assert.strictEqual(
    win.document.querySelector('#input-area .wt-bar'),
    null,
    'a finished commit must not show a blocking action bar',
  );
  const results = Array.from(win.document.querySelectorAll('.wt-result-ok'));
  assert.ok(
    results.some(el => (el.textContent || '').includes('Committed: chore')),
    'the commit outcome must be appended as a result panel',
  );
  win.close();
  console.log('  ok - autocommit_done appends its result panel');
}

// A session replayed from the task history renders its saved commit
// outcome the same way: the result panel, and no progress line left.
function testReplayedAutocommitDoneRendersItsResult() {
  const {win} = makePage({beforeScripts: stubRaf});
  send(win, {
    type: 'task_events',
    tabId: win._testApi.getActiveTabId(),
    task_id: '7',
    task: 'commit it',
    events: [
      {type: 'prompt', text: 'commit it'},
      {type: 'worktree_progress', message: 'Committing\u2026'},
      {type: 'autocommit_done', success: true, committed: true, message: 'Committed: replayed'},
    ],
  });
  const results = Array.from(win.document.querySelectorAll('#output .wt-result-ok'));
  assert.ok(
    results.some(el => (el.textContent || '').includes('Committed: replayed')),
    'the replayed commit outcome must render as a result panel',
  );
  assert.strictEqual(
    win.document.querySelector('#output .wt-progress'),
    null,
    'the replayed outcome must remove the progress line',
  );
  win.close();
  console.log('  ok - a replayed autocommit_done renders its result panel');
}

try {
  testAutocommitDoneAppendsResultPanel();
  testReplayedAutocommitDoneRendersItsResult();
  console.log('2 passed, 0 failed');
} catch (err) {
  console.error(err && err.stack ? err.stack : String(err));
  process.exit(1);
}
