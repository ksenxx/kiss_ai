// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// End-to-end (JSDOM) tests for the Source Control tile's badge. Once the
// daemon is connected, main.js asks git for the workspace's status every
// 5 s (gitStatus only, under the current token), even with the app closed.
// The poll pauses while the page is hidden, the daemon is away or both
// the panel and app are off screen. An unloaded workspace loads whole.

'use strict';

const assert = require('assert');
const {send, ofType, lastMsg, byId} = require('./simplify2_harness');
const {showApp, scmBadge} = require('./ui_antipattern_harness');
const {WD, makePage, statusReply} = require('./scm_badge_helpers');

function setHidden(win, hidden) {
  Object.defineProperty(win.document, 'hidden', {
    configurable: true,
    get: () => hidden,
  });
}

/** The subjects of the commits in the graph, top to bottom. */
function subjects(win) {
  return Array.from(
    win.document.querySelectorAll('#scm-graph .scm-commit-subject'),
    el => el.textContent,
  );
}

function testBadgeFollowsTheWorkingTree() {
  const {win, posted, clock} = makePage();
  // The app has not opened: only the tile and its badge are on screen.
  assert.ok(byId(win, 'source-control-app').hidden);
  assert.ok(scmBadge(win).hidden);
  send(win, {type: 'daemonStatus', connected: true});
  send(win, {type: 'configData', config: {work_dir: WD}});
  const before = ofType(posted, 'gitStatus').length;
  const logsBefore = ofType(posted, 'gitLog').length;

  clock.tick(5000);
  const st = ofType(posted, 'gitStatus');
  assert.ok(st.length > before, 'the 5 s poll asks for the git status');
  assert.strictEqual(st[st.length - 1].workDir, WD);
  assert.strictEqual(
    ofType(posted, 'gitLog').length,
    logsBefore + 1,
    'the first tick loads the unloaded workspace whole (status + log)',
  );
  send(win, statusReply(st[st.length - 1].token, 3));
  assert.ok(!scmBadge(win).hidden);
  assert.strictEqual(
    scmBadge(win).textContent,
    '3',
    'the badge shows the number of modified files',
  );

  // Files changed on disk: the next tick asks again (status only, the
  // log moves on a commit) and the badge follows.
  const logsAfterLoad = ofType(posted, 'gitLog').length;
  clock.tick(5000);
  const again = ofType(posted, 'gitStatus');
  assert.strictEqual(again.length, st.length + 1, 'one gitStatus per tick');
  assert.strictEqual(
    ofType(posted, 'gitLog').length,
    logsAfterLoad,
    'a same-workspace tick does not re-ask for the log',
  );
  send(win, statusReply(again[again.length - 1].token, 1));
  assert.strictEqual(scmBadge(win).textContent, '1');
  send(win, statusReply(again[again.length - 1].token, 0));
  assert.strictEqual(scmBadge(win).textContent, '');
  assert.ok(scmBadge(win).hidden, 'a clean tree hides the badge');
  win.close();
  console.log('  ok - the badge follows the working tree every 5 s');
}

function testPollPausesWhenHiddenOrDisconnected() {
  const {win, posted, clock} = makePage();
  send(win, {type: 'daemonStatus', connected: true});
  send(win, {type: 'configData', config: {work_dir: WD}});
  clock.tick(5000);
  const n = ofType(posted, 'gitStatus').length;
  assert.ok(n > 0, 'the first tick asks for the git status');
  // Answer the outstanding request: an unanswered one would suppress
  // every later tick on its own (one request at a time) and hide a
  // missing hidden-page guard.
  send(win, statusReply(lastToken(posted), 0));

  setHidden(win, true);
  clock.tick(15000);
  assert.strictEqual(
    ofType(posted, 'gitStatus').length,
    n,
    'a hidden page asks git for nothing',
  );
  setHidden(win, false);

  send(win, {type: 'daemonStatus', connected: false});
  clock.tick(15000);
  assert.strictEqual(
    ofType(posted, 'gitStatus').length,
    n,
    'no poll while the daemon is away',
  );
  send(win, {type: 'daemonStatus', connected: true});
  clock.tick(5000);
  assert.ok(
    ofType(posted, 'gitStatus').length > n,
    'the poll resumes with the daemon',
  );
  win.close();
  console.log('  ok - the poll pauses while hidden or disconnected');
}

function testNoWorkspaceNoPoll() {
  const {win, posted, clock} = makePage();
  send(win, {type: 'daemonStatus', connected: true});
  send(win, {type: 'configData', config: {work_dir: ''}});
  const n = ofType(posted, 'gitStatus').length;
  clock.tick(20000);
  assert.strictEqual(
    ofType(posted, 'gitStatus').length,
    n,
    'without a workspace there is nothing to count',
  );
  // Count a changed file, then open Explorer. Leaving the workspace
  // clears the count without opening Source Control.
  send(win, {type: 'configData', config: {work_dir: WD}});
  clock.tick(5000);
  send(win, statusReply(lastToken(posted), 1));
  assert.strictEqual(scmBadge(win).textContent, '1');
  showApp(win, 'explorer');
  const asked = ofType(posted, 'gitStatus').length;
  send(win, {type: 'configData', config: {work_dir: ''}});
  assert.strictEqual(
    scmBadge(win).textContent,
    '',
    'the count goes with the workspace, whichever app is open',
  );
  clock.tick(20000);
  assert.strictEqual(ofType(posted, 'gitStatus').length, asked);
  win.close();
  console.log('  ok - no workspace, no poll');
}

function logReply(token) {
  return {
    type: 'gitLog',
    token,
    workDir: WD,
    repo: WD,
    head: 'a1b2c3d',
    commits: [
      {
        sha: 'a1b2c3d',
        shortSha: 'a1b2c3d',
        parents: [],
        author: 'a',
        date: '2026-10-16T00:00:00Z',
        refs: [],
        subject: 'first',
        files: [],
      },
    ],
  };
}

function lastToken(posted) {
  return lastMsg(posted, 'gitStatus').token;
}

// Audit 2026-10-16 (mainjs-2 F2): a poll reply that repeats the status
// on screen must not rebuild the Changes list and the commit graph --
// that detached the focused row every 5 s, breaking keyboard
// navigation and the context menu's focus hand-back.  A changed reply
// still updates the list.
function testUnchangedPollReplyKeepsFocus() {
  const {win, posted, clock} = makePage();
  const doc = win.document;
  showApp(win, 'source-control');
  send(win, {type: 'daemonStatus', connected: true});
  send(win, {type: 'configData', config: {work_dir: WD}});
  const tok = lastToken(posted);
  send(win, statusReply(tok, 3));
  send(win, logReply(tok));
  const rows = doc.querySelectorAll('#scm-changes .scm-row');
  assert.strictEqual(rows.length, 3, 'the Changes list shows the 3 files');
  const commit = doc.querySelector('#scm-graph .scm-commit');
  assert.ok(commit, 'the graph shows the commit');
  rows[1].focus();
  assert.strictEqual(doc.activeElement, rows[1]);

  clock.tick(5000);
  send(win, statusReply(lastToken(posted), 3));
  assert.strictEqual(
    doc.activeElement,
    rows[1],
    'an unchanged poll reply leaves the focused row in place',
  );
  assert.ok(rows[1].isConnected, 'the row was not rebuilt');
  assert.ok(commit.isConnected, 'the graph was not rebuilt');
  assert.strictEqual(scmBadge(win).textContent, '3');

  // The graph row keeps its focus too.
  commit.focus();
  clock.tick(5000);
  send(win, statusReply(lastToken(posted), 3));
  assert.strictEqual(doc.activeElement, commit, 'the commit row kept focus');

  // The tree changed: the list follows (and the badge).
  clock.tick(5000);
  send(win, statusReply(lastToken(posted), 1));
  assert.strictEqual(
    doc.querySelectorAll('#scm-changes .scm-row').length,
    1,
    'a changed reply rebuilds the list',
  );
  assert.strictEqual(scmBadge(win).textContent, '1');
  win.close();
  console.log(
    '  ok - an unchanged poll reply keeps focus; a changed one updates',
  );
}

function testPollWhilePanelOrAppIsOnScreen() {
  // Phone: the task-info panel is a drawer that starts closed.
  {
    const {win, posted, clock} = makePage(true);
    send(win, {type: 'daemonStatus', connected: true});
    send(win, {type: 'configData', config: {work_dir: WD}});
    const n = ofType(posted, 'gitStatus').length;
    clock.tick(15000);
    assert.strictEqual(
      ofType(posted, 'gitStatus').length,
      n,
      'the closed drawer shows no badge: nothing to poll for',
    );
    byId(win, 'meta-drawer-btn').dispatchEvent(
      new win.MouseEvent('click', {bubbles: true}),
    );
    clock.tick(5000);
    assert.ok(
      ofType(posted, 'gitStatus').length > n,
      'the open drawer polls again',
    );
    send(win, statusReply(lastToken(posted), 0));
    // The app opens in the drawer, which stays open.
    showApp(win, 'source-control');
    assert.ok(byId(win, 'meta-panel').classList.contains('open'));
    const opened = ofType(posted, 'gitStatus').length;
    clock.tick(5000);
    assert.strictEqual(
      ofType(posted, 'gitStatus').length,
      opened + 1,
      'the app that is open in the drawer keeps polling',
    );
    send(win, statusReply(lastToken(posted), 0));
    byId(win, 'meta-close').dispatchEvent(
      new win.MouseEvent('click', {bubbles: true}),
    );
    assert.ok(!byId(win, 'meta-panel').classList.contains('open'));
    const shut = ofType(posted, 'gitStatus').length;
    clock.tick(15000);
    assert.strictEqual(
      ofType(posted, 'gitStatus').length,
      shut,
      'the drawer shut over the open app shows nothing to poll for',
    );
    win.close();
  }
  // Desktop: the docked panel stands beside the content pane, so a
  // content tab leaves the badge on screen and its poll running.
  {
    const {win, posted, clock} = makePage();
    send(win, {type: 'daemonStatus', connected: true});
    send(win, {type: 'configData', config: {work_dir: WD}});
    clock.tick(5000);
    // The daemon answers (an unanswered status is not asked again).
    send(win, statusReply(lastToken(posted), 0));
    send(win, {
      type: 'fileContent',
      path: WD + '/a.txt',
      name: 'a.txt',
      content: 'x',
      version: 'v1',
    });
    assert.ok(
      win.document.body.classList.contains('content-pane-open'),
      'the file is shown in the content pane',
    );
    const n = ofType(posted, 'gitStatus').length;
    clock.tick(5000);
    assert.ok(
      ofType(posted, 'gitStatus').length > n,
      'the panel beside the content pane still polls',
    );
    send(win, statusReply(lastToken(posted), 0));
    // The panel collapsed to its Apps icon shows no badge; the icon
    // brings the panel, and with it the poll, back.
    byId(win, 'meta-collapse-btn').click();
    const collapsed = ofType(posted, 'gitStatus').length;
    clock.tick(15000);
    assert.strictEqual(
      ofType(posted, 'gitStatus').length,
      collapsed,
      'the collapsed panel shows no badge: nothing to poll for',
    );
    byId(win, 'meta-apps-btn').click();
    clock.tick(5000);
    assert.strictEqual(
      ofType(posted, 'gitStatus').length,
      collapsed + 1,
      'the panel that is back polls again',
    );
    send(win, statusReply(lastToken(posted), 0));
    // Another app's window takes the place of the icons, the badge's
    // too: nothing to poll for until the back button brings them back.
    showApp(win, 'machines');
    const covered = ofType(posted, 'gitStatus').length;
    clock.tick(15000);
    assert.strictEqual(
      ofType(posted, 'gitStatus').length,
      covered,
      'another open app hides the badge: nothing to poll for',
    );
    byId(win, 'meta-app-back').click();
    clock.tick(5000);
    assert.strictEqual(
      ofType(posted, 'gitStatus').length,
      covered + 1,
      'the icons that are back poll again',
    );
    win.close();
  }
  console.log('  ok - poll while the panel or Source Control is on screen');
}

// A26_fable-1: the tick must not queue a new gitStatus behind one the
// daemon has not answered yet.  The daemon serves a connection's
// commands one after another, so with a slow git (a large repository,
// a slow disk) every unanswered tick would add a status request to
// the backlog a later Stop or submit waits behind.
function testOneOutstandingStatusRequest() {
  const {win, posted, clock} = makePage();
  send(win, {type: 'daemonStatus', connected: true});
  send(win, {type: 'configData', config: {work_dir: WD}});
  clock.tick(5000);
  const sent = ofType(posted, 'gitStatus');
  assert.ok(sent.length > 0, 'the workspace is asked for its status');
  const n = sent.length;

  // Twenty ticks with no reply: the request on its way is the one
  // outstanding, nothing is queued behind it.
  clock.tick(20 * 5000);
  assert.strictEqual(
    ofType(posted, 'gitStatus').length,
    n,
    'BUG - the ticks queued gitStatus requests behind the unanswered one',
  );

  // The reply lands: the next tick asks again.
  send(win, statusReply(lastToken(posted), 2));
  assert.strictEqual(scmBadge(win).textContent, '2');
  clock.tick(5000);
  assert.strictEqual(
    ofType(posted, 'gitStatus').length,
    n + 1,
    'the tick after the reply polls again',
  );

  // A reply of a stale token (the request of a workspace left behind)
  // is not the answer to the outstanding one: still one in flight.
  send(win, statusReply('0', 9));
  clock.tick(5000);
  assert.strictEqual(
    ofType(posted, 'gitStatus').length,
    n + 1,
    'a stale reply does not release the poll',
  );

  // The daemon drops: its answer is not coming; the reconnected poll
  // asks afresh.
  send(win, {type: 'daemonStatus', connected: false});
  send(win, {type: 'daemonStatus', connected: true});
  clock.tick(5000);
  assert.ok(
    ofType(posted, 'gitStatus').length > n + 1,
    'the poll resumes after a reconnect',
  );
  win.close();
  console.log('  ok - one status request outstanding at a time');
}

// A26_claude-2: the badge poll asks for the status alone (the log moves
// on a commit), but a commit, checkout or reset made outside a task (a
// terminal) moves HEAD under the log on hand: a status reply whose
// heads differ from the log's re-asks the log under the same token, and
// the graph is rebuilt from the fresh pair, not from the old log.
function testAMovedHeadReloadsTheLog() {
  const {win, posted, clock} = makePage();
  showApp(win, 'source-control');
  const worktree = (reply, head) =>
    Object.assign(reply, {
      worktrees: [
        {
          path: WD,
          name: 'repo',
          head,
          branch: 'main',
          detached: false,
          current: true,
          changes: reply.changes || [],
        },
      ],
    });
  send(win, {type: 'daemonStatus', connected: true});
  send(win, {type: 'configData', config: {work_dir: WD}});
  const tok = lastToken(posted);
  send(win, worktree(statusReply(tok, 1), 'a1b2c3d'));
  send(win, worktree(logReply(tok), 'a1b2c3d'));
  assert.deepStrictEqual(subjects(win), ['Uncommitted changes', 'first']);
  const logs = ofType(posted, 'gitLog').length;

  // The tree alone changed: the log stands, nothing is re-asked.
  clock.tick(5000);
  send(win, worktree(statusReply(lastToken(posted), 2), 'a1b2c3d'));
  assert.strictEqual(ofType(posted, 'gitLog').length, logs, 'same head: no log');

  // `git commit` in a terminal: the poll sees the new HEAD and a clean
  // tree.
  clock.tick(5000);
  send(win, worktree(statusReply(lastToken(posted), 0), 'e5f6a7b'));
  assert.strictEqual(
    ofType(posted, 'gitLog').length,
    logs + 1,
    'BUG - the moved HEAD did not re-ask the log',
  );
  const req = lastMsg(posted, 'gitLog');
  assert.strictEqual(req.token, lastToken(posted), 'same generation');
  assert.strictEqual(req.workDir, WD);
  assert.deepStrictEqual(
    subjects(win),
    ['Uncommitted changes', 'first'],
    'the graph waits for the fresh log instead of showing the old one',
  );
  const fresh = worktree(logReply(req.token), 'e5f6a7b');
  fresh.head = 'e5f6a7b';
  fresh.commits.unshift({
    sha: 'e5f6a7b',
    shortSha: 'e5f6a7b',
    parents: ['a1b2c3d'],
    author: 'a',
    date: '2026-10-16T00:01:00Z',
    refs: ['HEAD -> main'],
    subject: 'second',
    files: [],
  });
  send(win, fresh);
  assert.deepStrictEqual(subjects(win), ['second', 'first'], 'the new commit shows');

  // The next poll agrees with the fresh log: nothing more is asked.
  clock.tick(5000);
  send(win, worktree(statusReply(lastToken(posted), 1), 'e5f6a7b'));
  assert.strictEqual(ofType(posted, 'gitLog').length, logs + 1);
  assert.deepStrictEqual(subjects(win), ['Uncommitted changes', 'second', 'first']);
  win.close();
  console.log('  ok - a HEAD moved outside a task reloads the log');
}

function worktreeEntry(path, name, head, current, branch) {
  return {
    path,
    name,
    head,
    branch: branch || name,
    detached: false,
    current: !!current,
    changes: [],
  };
}

function commitEntry(sha, parents, subject) {
  return {
    sha,
    shortSha: sha.slice(0, 7),
    parents,
    author: 'a',
    date: '2026-10-16T00:00:00Z',
    refs: [],
    subject,
    files: [],
  };
}

// Audit 2026-11-11 (W1): the graph's HEAD and branch labels come from
// the log's refs, so the log is also behind when a worktree's BRANCH
// moved under an unchanged commit (`git switch -c feature` in a
// terminal): the header named the new branch while the graph kept
// `HEAD -> main` until the next full refresh.
function testACheckoutAtTheSameCommitReloadsTheLog() {
  const {win, posted, clock} = makePage();
  showApp(win, 'source-control');
  const doc = win.document;
  const A = 'a1b2c3d';
  const head = () => doc.querySelector('#scm-graph .scm-ref.is-head');
  const onBranch = (reply, branch) => {
    reply.branch = branch;
    reply.worktrees = [worktreeEntry(WD, 'repo', A, true, branch)];
    return reply;
  };
  const logOn = (token, branch) => {
    const log = onBranch(logReply(token), branch);
    log.commits[0].refs = ['HEAD -> ' + branch];
    return log;
  };
  send(win, {type: 'daemonStatus', connected: true});
  send(win, {type: 'configData', config: {work_dir: WD}});
  const tok = lastToken(posted);
  send(win, onBranch(statusReply(tok, 0), 'main'));
  send(win, logOn(tok, 'main'));
  assert.strictEqual(head().textContent, 'main', 'setup: HEAD -> main');
  const logs = ofType(posted, 'gitLog').length;

  clock.tick(5000);
  send(win, onBranch(statusReply(lastToken(posted), 0), 'feature'));
  assert.strictEqual(byId(win, 'scm-branch').textContent, 'feature');
  assert.strictEqual(
    ofType(posted, 'gitLog').length,
    logs + 1,
    'BUG - the checkout at the same commit did not re-ask the log',
  );
  send(win, logOn(lastMsg(posted, 'gitLog').token, 'feature'));
  assert.strictEqual(
    head().textContent,
    'feature',
    'the graph names the branch checked out now',
  );

  // The next poll agrees with the fresh log: nothing more is asked.
  clock.tick(5000);
  send(win, onBranch(statusReply(lastToken(posted), 1), 'feature'));
  assert.strictEqual(ofType(posted, 'gitLog').length, logs + 1);

  // Audit 2026-12-13 (W4-7): the log is read by a git call of its own.
  // One that ran during a temporary checkout (a script on `scratch`
  // for a moment) names a branch no status reports: the status that
  // repeats asks it again, once, and leaves the unchanged rows alone.
  const dirtyMain = () => {
    const reply = onBranch(statusReply(lastToken(posted), 1), 'main');
    reply.worktrees[0].changes = reply.changes;
    return reply;
  };
  clock.tick(5000);
  send(win, dirtyMain());
  send(win, logOn(lastMsg(posted, 'gitLog').token, 'scratch'));
  assert.strictEqual(head().textContent, 'scratch', 'setup: the odd log shows');
  const row = doc.querySelector('#scm-changes .scm-row');
  for (let tick = 0; tick < 2; tick += 1) {
    clock.tick(5000);
    send(win, dirtyMain());
    assert.strictEqual(
      ofType(posted, 'gitLog').length,
      logs + 3,
      'BUG - a repeated status left the log of the temporary checkout',
    );
  }
  send(win, logOn(lastMsg(posted, 'gitLog').token, 'main'));
  assert.strictEqual(head().textContent, 'main', 'the graph is repaired');
  assert.ok(row.isConnected, 'the unchanged file row was not rebuilt');
  win.close();
  console.log('  ok - a checkout at the same commit reloads the log');
}

// Audit 2026-11-11 (W1): a log that FAILED (a transient git error, a
// forwarded machine that did not answer) is asked again by every status
// that succeeds, at the poll's pace: an unchanged tree repeats its
// status for ever, and the error stayed in the graph until a manual
// refresh.
function testAFailedLogIsAskedAgain() {
  const {win, posted, clock} = makePage();
  showApp(win, 'source-control');
  const doc = win.document;
  const graph = () => byId(win, 'scm-graph').textContent;
  const withTree = reply =>
    Object.assign(reply, {
      worktrees: [worktreeEntry(WD, 'repo', 'a1b2c3d', true, 'main')],
    });
  send(win, {type: 'daemonStatus', connected: true});
  send(win, {type: 'configData', config: {work_dir: WD}});
  const tok = lastToken(posted);
  send(win, withTree(statusReply(tok, 0)));
  send(win, {type: 'gitLog', token: tok, error: 'git log failed'});
  assert.ok(graph().includes('git log failed'), 'setup: the error shows');
  const logs = ofType(posted, 'gitLog').length;

  // The same status again: the failed log is retried, once.
  clock.tick(5000);
  send(win, withTree(statusReply(lastToken(posted), 0)));
  assert.strictEqual(
    ofType(posted, 'gitLog').length,
    logs + 1,
    'BUG - a failed log was never asked again',
  );
  clock.tick(5000);
  send(win, withTree(statusReply(lastToken(posted), 0)));
  assert.strictEqual(
    ofType(posted, 'gitLog').length,
    logs + 1,
    'one retry outstanding at a time',
  );
  send(win, withTree(logReply(lastMsg(posted, 'gitLog').token)));
  assert.ok(!graph().includes('git log failed'), 'the error left the graph');
  assert.strictEqual(
    doc.querySelector('#scm-graph .scm-commit-subject').textContent,
    'first',
  );

  // A healthy log is not asked for by a repeated status.
  clock.tick(5000);
  send(win, withTree(statusReply(lastToken(posted), 0)));
  assert.strictEqual(ofType(posted, 'gitLog').length, logs + 1);
  win.close();
  console.log('  ok - a failed log is asked again by the status poll');
}

// Audit 2026-11-08 (W5 F2): the graph's "worktree" badges follow the
// status replies, which the badge poll keeps fresh, not the worktree
// list of the log on hand: a worktree moved (`git worktree move`) or
// two worktrees that swapped branches keep the same HEADs and branches,
// so the log is rightly not re-asked -- and the badges must still move.
function testStatusOnlyWorktreeChangesRepaintTheBadges() {
  const {win, posted, clock} = makePage();
  showApp(win, 'source-control');
  const doc = win.document;
  const A = 'a'.repeat(40);
  const B = 'b'.repeat(40);
  const C = 'c'.repeat(40);
  const badge = sha => {
    const ref = doc.querySelector(
      '.scm-commit[data-scm-sha="' + sha + '"] .scm-ref.is-worktree',
    );
    return ref ? ref.textContent + ' ' + ref.title : null;
  };
  const withTrees = (reply, trees) => Object.assign(reply, {worktrees: trees});
  send(win, {type: 'daemonStatus', connected: true});
  send(win, {type: 'configData', config: {work_dir: WD}});
  const tok = lastToken(posted);
  const trees = [
    worktreeEntry(WD, 'repo', A, true),
    worktreeEntry(WD + '-left', 'left', B),
    worktreeEntry(WD + '-right', 'right', C),
  ];
  send(win, withTrees(statusReply(tok, 0), trees));
  const log = withTrees(logReply(tok), trees);
  log.head = A;
  log.commits = [
    commitEntry(A, [B], 'A'),
    commitEntry(B, [C], 'B'),
    commitEntry(C, [], 'C'),
  ];
  send(win, log);
  assert.strictEqual(badge(B), 'left Worktree ' + WD + '-left');
  assert.strictEqual(badge(C), 'right Worktree ' + WD + '-right');
  const logs = ofType(posted, 'gitLog').length;

  // The two worktrees swapped branches (a checkout in each): every
  // branch still points at its commit, so the log's refs stand.
  clock.tick(5000);
  send(
    win,
    withTrees(statusReply(lastToken(posted), 0), [
      trees[0],
      worktreeEntry(WD + '-left', 'left', C, false, 'right'),
      worktreeEntry(WD + '-right', 'right', B, false, 'left'),
    ]),
  );
  assert.strictEqual(ofType(posted, 'gitLog').length, logs, 'same HEADs: no log');
  assert.strictEqual(
    badge(B),
    'right Worktree ' + WD + '-right',
    'BUG - the badge stayed on the worktree list of the old log',
  );
  assert.strictEqual(badge(C), 'left Worktree ' + WD + '-left');

  // `git worktree move repo-left repo-moved`: same HEAD, new folder.
  clock.tick(5000);
  send(
    win,
    withTrees(statusReply(lastToken(posted), 0), [
      trees[0],
      worktreeEntry(WD + '-moved', 'moved', C, false, 'right'),
      worktreeEntry(WD + '-right', 'right', B, false, 'left'),
    ]),
  );
  assert.strictEqual(ofType(posted, 'gitLog').length, logs, 'same HEADs: no log');
  assert.strictEqual(badge(C), 'moved Worktree ' + WD + '-moved');
  assert.strictEqual(badge(B), 'right Worktree ' + WD + '-right');
  win.close();
  console.log('  ok - a status-only worktree move or HEAD swap moves the badges');
}

// Audit 2026-11-08 (W5 F3): a full refresh asks for the status and the
// log together; its status, answered first, must not ask for the log
// a second time because the log still on hand (the previous
// generation's) walks from the old HEAD.  The moved-HEAD re-ask stays
// for the status-only poll (testAMovedHeadReloadsTheLog).
function testAFullRefreshAsksTheLogOnce() {
  const {win, posted} = makePage();
  showApp(win, 'source-control');
  const withTree = (reply, head) => {
    const tree = worktreeEntry(WD, 'repo', head, true);
    tree.changes = reply.changes || [];
    return Object.assign(reply, {worktrees: [tree]});
  };
  send(win, {type: 'daemonStatus', connected: true});
  send(win, {type: 'configData', config: {work_dir: WD}});
  const tok = lastToken(posted);
  send(win, withTree(statusReply(tok, 1), 'a1b2c3d'));
  send(win, withTree(logReply(tok), 'a1b2c3d'));
  assert.deepStrictEqual(subjects(win), ['Uncommitted changes', 'first']);

  // The user committed and pressed Refresh: one status + one log.
  byId(win, 'scm-refresh').click();
  const tok2 = lastToken(posted);
  assert.notStrictEqual(tok2, tok, 'a refresh is a new generation');
  const logsOf = t => ofType(posted, 'gitLog').filter(m => m.token === t);
  assert.strictEqual(logsOf(tok2).length, 1);
  send(win, withTree(statusReply(tok2, 0), 'e5f6a7b'));
  assert.strictEqual(
    logsOf(tok2).length,
    1,
    'BUG - the refresh status re-asked the log its refresh already asked',
  );
  const fresh = withTree(logReply(tok2), 'e5f6a7b');
  fresh.head = 'e5f6a7b';
  fresh.commits.unshift(commitEntry('e5f6a7b', ['a1b2c3d'], 'second'));
  send(win, fresh);
  assert.deepStrictEqual(subjects(win), ['second', 'first']);
  win.close();
  console.log('  ok - a full refresh asks the log once');
}

function main() {
  testBadgeFollowsTheWorkingTree();
  testPollPausesWhenHiddenOrDisconnected();
  testNoWorkspaceNoPoll();
  testUnchangedPollReplyKeepsFocus();
  testPollWhilePanelOrAppIsOnScreen();
  testOneOutstandingStatusRequest();
  testAMovedHeadReloadsTheLog();
  testACheckoutAtTheSameCommitReloadsTheLog();
  testAFailedLogIsAskedAgain();
  testStatusOnlyWorktreeChangesRepaintTheBadges();
  testAFullRefreshAsksTheLogOnce();
  console.log('scmBadgePoll.test.js: all tests passed');
}

main();
