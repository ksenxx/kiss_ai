// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// End-to-end tests for the getTaskUpdate poll of the Task Info line of
// the chat (media/chat.html + media/main.js, the desktop page without
// compact mode), which runs while the line of the tab's own task
// stands open:
//
// * the side panel docked beside the chat keeps no poll timer; opening
//   the line of a running task fires exactly one immediate poll (the
//   poll timer's own first request), and so does a run the page
//   catches up on under an open line (syncMetaInfoRunning's, which
//   must not add a second one); a task that starts there folds the
//   line of the task before, whose timer goes, and asks nothing;
// * the poll goes quiet when the owner chat's task ends while a content
//   tab is shown: on the desktop split layout the listing goes to the
//   content pane and the chat stays on screen with its open line,
//   which polls the owner chat's running task until the owner's
//   `status running:false` clears the shared surface (clock, progress
//   block) and quiets the still live poll timer;
// * a switch from a running chat to an idle one whose line stands
//   open fires no poll for the idle tab: restoreTab retargets the
//   poll before it applies the destination's running state, so the
//   poll must consult the POLLED tab's own running flag rather than
//   the lagging module-level one;
// * the poll of a tab bound to a remote machine (the daemon's
//   `tabMachine` binding) is stamped with that machine, so the daemon
//   forwards it to the machine's daemon, which runs the task and owns
//   its update; the drop-down's unsent pick does not count, a tab of
//   this machine polls with an empty `machine`, and the machine's
//   reply (stamped `machine`) renders like a local one;
// * the page keeps the last update of each running task: the tab of a
//   running task shows it the moment it is on screen again or its
//   task is replayed into it, before the daemon answers; never the
//   update of another task, of an earlier run, or one the daemon has
//   said is gone;
// * the daemon's `tasks_updated` (it sends one when a task update
//   has ended) makes the open line ask for the update at once, not at
//   its next poll up to 5 s later; a folded line and an idle tab ask
//   nothing;
// * the page tells the daemon, in a getTaskUpdate that carries
//   `visible`, that the chat of a running task is on its screen (at
//   once for a run it joins, a minute in for a task that starts, and
//   every minute from then on, whether or not the line is open) and
//   that it has left (another tab, a hidden page), so that the daemon
//   writes the progress of a task somebody looks at every five
//   minutes; it says nothing of a sub-agent's tab, whose progress the
//   daemon writes for the page that shows it only; and it asks for a
//   report written now, once, when the
//   user puts the chat of a running task on screen in the place of
//   another, not for the chat already on screen (a page load, a
//   reconnect), for a task that starts, or on a page nobody sees.
//
// The rest of the protocol (reply matching, rendering, refresh) is
// test/remoteMetaPanelInfo.test.js.  The old editor-panel / Task Info
// view relays (`metaUpdate`, `metaState`, `metaRefresh`) were the VS
// Code host's and have no subject any more.

'use strict';

const assert = require('assert');
const {
  makePage,
  send,
  stubRaf,
  fakeIntervals,
  fakeMatchMedia,
  setPageVisibility,
} = require('./simplify2_harness.js');
const {POLL_MS, polls, clickTaskInfo} = require('./remote_drawer_helpers');

// How often the page says again what is on its screen (TASK_SEEN_MS).
const SEEN_MS = 60000;

/**
 * The poll timers (the 5 s intervals) and the timers of the page's
 * word about its screen (the one-minute intervals) among the page's
 * live intervals as `fakeIntervals` records them, listed and fired on
 * demand.
 */
function pollControls(intervals) {
  const pollTimers = () => intervals.filter(iv => iv.ms === POLL_MS);
  const seenTimers = () => intervals.filter(iv => iv.ms === SEEN_MS);
  return {
    pollTimers,
    seenTimers,
    tickPolls() {
      for (const iv of pollTimers()) iv.cb(...iv.args);
    },
    tickSeen() {
      for (const iv of seenTimers()) iv.cb(...iv.args);
    },
  };
}

function desktopPage() {
  let timers;
  const page = makePage({
    beforeScripts: win => {
      timers = pollControls(fakeIntervals(win).intervals);
      stubRaf(win);
      fakeMatchMedia(win, true);
    },
  });
  assert.ok(
    page.win.document.body.classList.contains('remote-desktop'),
    'the desktop remote page carries remote-desktop',
  );
  send(page.win, {
    type: 'configData',
    config: {work_dir: '/cfg/dir', max_budget: 42},
    apiKeys: {},
  });
  return Object.assign(page, timers);
}

/** The page's getTaskUpdate messages about its screen (`visible`). */
function wordMsgs(page) {
  return page.posted.filter(
    m => m.type === 'getTaskUpdate' && m.visible !== undefined,
  );
}

/** Those words, oldest first, as [tab, on screen, report asked for now]. */
function words(page) {
  return wordMsgs(page).map(m => [m.tabId, m.visible, !!m.refresh]);
}

/** The words the page said since the last look, as `words` lists them. */
function said(page) {
  const fresh = words(page).slice(page.heard || 0);
  page.heard = (page.heard || 0) + fresh.length;
  return fresh;
}

/**
 * A task starts in the tab *tabId* as the daemon announces it: the
 * running status (which names the run's start *startTs*, where one
 * is given), the task's text and the `clear` that opens its
 * transcript, where its Task Info line stands folded.
 */
function startTask(win, tabId, startTs) {
  const status = {type: 'status', running: true, tabId};
  if (startTs) status.startTs = startTs;
  send(win, status);
  send(win, {type: 'setTaskText', text: 'do it', tabId});
  send(win, {type: 'clear', chat_id: 'chat-' + tabId, tabId});
}

/**
 * Open the folded Task Info line of the running task on screen: the
 * poll starts with one request of its own.
 */
function openTaskInfo(page) {
  const asked = polls(page).length;
  clickTaskInfo(page.win);
  assert.strictEqual(polls(page).length, asked + 1, 'the open line asks once');
}

function testOpenLineFiresOneImmediatePoll() {
  const page = desktopPage();
  const win = page.win;
  const root = win._testApi.getActiveTabId();
  const line = win.document.getElementById('task-info');
  assert.strictEqual(polls(page).length, 0, 'an idle page must not poll');
  // The docked side panel keeps no poll timer, nor does the folded
  // line of a running task.
  assert.strictEqual(page.pollTimers().length, 0, 'no poll timer');
  startTask(win, root);
  assert.strictEqual(page.pollTimers().length, 0, 'folded: no poll timer');
  assert.strictEqual(polls(page).length, 0, 'a folded line asks nothing');
  assert.deepStrictEqual(words(page), [], 'nor is a start told of');
  clickTaskInfo(win);
  assert.strictEqual(page.pollTimers().length, 1, 'one poll timer');
  // The 5 s interval has not ticked: only the immediate poll can exist.
  assert.strictEqual(
    polls(page).length,
    1,
    'opening the line must fire exactly one immediate poll',
  );
  send(win, {type: 'status', running: false});
  page.tickPolls();
  assert.strictEqual(polls(page).length, 1, 'the end quiets the poll');
  // The line stays open when its task is over, with its poll timer,
  // which only asks while a task runs.
  assert.strictEqual(page.pollTimers().length, 1, 'the timer is still live');
  // A run the page catches up on in that transcript (the daemon marks
  // its status `attached`, and names the run's start) is asked for at
  // once, and once.
  send(win, {
    type: 'status',
    running: true,
    startTs: 1700000030000,
    attached: true,
  });
  assert.ok(!line.classList.contains('collapsed'), 'the line stays open');
  assert.strictEqual(
    polls(page).length,
    2,
    'a run joined under the open line fires exactly one immediate poll',
  );
  // The daemon is told at once that the chat of that run is on
  // screen: its progress may be due.  The chat was on screen before:
  // no report is asked for.
  assert.deepStrictEqual(words(page), [[root, true, false]]);
  // A task that STARTS there brings a transcript of its own, where
  // its line comes folded: the line of the task before folds at the
  // start and gives up its timer, so the start asks for nothing.
  send(win, {type: 'status', running: false});
  send(win, {type: 'status', running: true});
  assert.ok(line.classList.contains('collapsed'), 'a start folds the line');
  assert.strictEqual(page.pollTimers().length, 0, 'its timer goes');
  assert.strictEqual(polls(page).length, 2, 'the start asks for nothing');
  assert.strictEqual(words(page).length, 1, 'and says nothing');
  win.close();
  console.log('  ok - an open line fires one immediate poll, a start none');
}

function testPollGoesQuietWhenOwnerStopsBehindContentTab() {
  const page = desktopPage();
  const win = page.win;
  const root = win._testApi.getActiveTabId();
  startTask(win, root);
  clickTaskInfo(win);
  const firstPolls = polls(page);
  assert.ok(
    firstPolls.length >= 1,
    'the running task must be polling before the content tab opens',
  );
  send(win, {
    type: 'taskUpdate',
    tabId: root,
    token: firstPolls[firstPolls.length - 1].token,
    exists: true,
    sig: '9:9',
    content: '<p>live progress</p>',
    error: '',
    running: false,
    cost: 0.01,
    updatedAt: Date.UTC(2026, 8, 22, 12, 0),
  });
  const content = win.document.getElementById('meta-info-content');
  assert.ok(content.textContent.includes('live progress'));

  // A directory listing opens a content tab (the content pane on the
  // desktop split layout); the chat's task-update target is kept.
  send(win, {
    type: 'fileContent',
    path: '/cfg/dir/sub',
    name: 'sub',
    isDirectory: true,
    content: 'a.txt\nb.txt\n',
  });
  assert.ok(
    win._testApi.openTabs().some(t => t.isContentTab),
    'the listing opened a content tab',
  );
  // The open Task Info line stands in the chat, beside the listing:
  // its one poll timer is still live, for the owner chat, and a tick
  // asks again while its task runs.
  assert.strictEqual(
    win.document.getElementById('task-info').parentNode.id,
    'output',
    'the line stays in the chat beside the listing',
  );
  assert.strictEqual(
    page.pollTimers().length,
    1,
    'the line beside the listing keeps its poll timer',
  );
  let count = polls(page).length;
  page.tickPolls();
  assert.strictEqual(
    polls(page).length,
    count + 1,
    'a live tick polls the running owner chat',
  );
  assert.strictEqual(polls(page)[count].tabId, root, 'for the owner chat');
  // The owner chat's task ends while the content tab is shown.  On the
  // desktop split layout the chat stays the active tab (the listing
  // went to the content pane), so this is the active tab's own status;
  // what matters is that the progress block of the line clears and
  // its still live timer stops polling with it.
  send(win, {type: 'status', running: false, tabId: root});
  assert.ok(
    !win.document.getElementById('meta-info').classList.contains('visible'),
    'the progress block clears with the owner task',
  );
  assert.ok(
    !win.document
      .getElementById('status-text')
      .textContent.startsWith('Running'),
    'the clock must stop with the owner task',
  );
  count = polls(page).length;
  assert.strictEqual(page.pollTimers().length, 1, 'the timer is still live');
  page.tickPolls();
  page.tickPolls();
  assert.strictEqual(
    polls(page).length,
    count,
    'no further polls once the polled tab itself stopped running',
  );
  win.close();
  console.log('  ok - the poll goes quiet when the owner chat stops');
}

function testSwitchToIdleTabFiresNoPoll() {
  const page = desktopPage();
  const win = page.win;
  const pollsFor = id => polls(page).filter(m => m.tabId === id);
  const a = win._testApi.getActiveTabId();
  win._testApi.endLaunch();
  win._testApi.createNewTab();
  const b = win._testApi.getActiveTabId();
  assert.notStrictEqual(a, b, 'the second chat is a new tab');
  // The second chat shows a task that is over, whose Task Info line
  // its reader opened: the update is wanted there, of no running task.
  send(win, {
    type: 'task_events',
    tabId: b,
    chat_id: 'chat-' + b,
    task_id: 'task-b',
    task: 'a task that is over',
    events: [{type: 'system_output', text: 'done\n'}],
  });
  clickTaskInfo(win);
  win._testApi.switchToTab(a);
  startTask(win, a);
  clickTaskInfo(win);
  assert.strictEqual(pollsFor(a).length, 1, 'the running chat polls once');
  assert.strictEqual(pollsFor(b).length, 0, 'the idle chat is never asked');

  // restoreTab retargets the poll before it applies B's running
  // state: a poll that went by the module-level flag, still A's
  // `true`, would go out under B's id for a task B does not have.
  win._testApi.switchToTab(b);
  assert.strictEqual(
    win._testApi.openTabs().find(t => t.id === b).isRunning,
    false,
    'tab B is idle',
  );
  const line = win.document.querySelector('#output > #task-info');
  assert.ok(
    line && !line.classList.contains('collapsed'),
    "tab B's line is open, as its reader left it",
  );
  assert.strictEqual(
    pollsFor(b).length,
    0,
    'switching to an idle chat must not poll for it',
  );
  page.tickPolls();
  assert.strictEqual(pollsFor(b).length, 0, 'nor on the next tick');

  // Back on the running chat its open line repolls right away, once.
  win._testApi.switchToTab(a);
  assert.strictEqual(
    pollsFor(a).length,
    2,
    'returning to the running chat repolls it, once',
  );
  assert.strictEqual(pollsFor(b).length, 0, 'still nothing for B');
  win.close();
  console.log('  ok - a switch to an idle chat fires no poll');
}

function testRemoteBoundTabPollsItsMachine() {
  const page = desktopPage();
  const win = page.win;
  const root = win._testApi.getActiveTabId();
  send(win, {
    type: 'machines',
    machines: [
      {name: 'laptop', local: true, status: 'reachable', address: 'x'},
      {name: 'gpu-box', status: 'reachable', address: 'ssh me@gpu'},
    ],
  });
  // The drop-down's unsent pick is not a binding: the task of a tab
  // that has not been submitted anywhere runs here when it starts.
  const select = win.document.getElementById('chat-machine');
  select.value = 'gpu-box';
  select.dispatchEvent(new win.Event('change', {bubbles: true}));
  startTask(win, root);
  clickTaskInfo(win);
  let last = polls(page)[polls(page).length - 1];
  assert.strictEqual(last.tabId, root);
  assert.strictEqual(
    last.machine,
    '',
    'an unsent drop-down pick must not redirect the poll',
  );

  // The daemon binds the tab to the machine its task runs on.
  send(win, {type: 'tabMachine', tabId: root, machine: 'gpu-box'});
  page.tickPolls();
  last = polls(page)[polls(page).length - 1];
  assert.strictEqual(last.tabId, root);
  assert.strictEqual(
    last.machine,
    'gpu-box',
    'a bound tab polls the machine that runs its task',
  );
  assert.strictEqual(typeof last.token, 'string');

  // The machine's reply, relayed by the daemon stamped `machine`,
  // shows the progress block like a local one.
  send(win, {
    type: 'taskUpdate',
    tabId: root,
    token: last.token,
    machine: 'gpu-box',
    exists: true,
    sig: '3:1',
    content: '<p>remote progress</p>',
    error: '',
    running: false,
    cost: 0.02,
    updatedAt: Date.UTC(2026, 9, 24, 17, 0),
  });
  assert.ok(
    win.document.getElementById('meta-info').classList.contains('visible'),
    'the task progress shows for a task running on a machine',
  );
  assert.ok(
    win.document
      .getElementById('meta-info-content')
      .textContent.includes('remote progress'),
  );
  page.tickPolls();
  last = polls(page)[polls(page).length - 1];
  assert.strictEqual(last.knownSig, '3:1', 'the next poll names the sig');
  assert.strictEqual(last.machine, 'gpu-box');

  // The binding is the daemon's: unbound again, the poll stays home.
  send(win, {type: 'tabMachine', tabId: root, machine: ''});
  page.tickPolls();
  last = polls(page)[polls(page).length - 1];
  assert.strictEqual(last.machine, '', 'an unbound tab polls this machine');
  win.close();
  console.log('  ok - a remote-bound tab polls its machine for the update');
}

/**
 * Answer the page's newest poll, or its word *asked*, as the daemon
 * does: *taskId* reports *text*, and a new report is being written
 * where *running*.
 */
function report(page, tabId, taskId, text, asked, running) {
  send(page.win, {
    type: 'taskUpdate',
    tabId,
    token: (asked || polls(page).pop()).token,
    taskId,
    exists: true,
    sig: 'sig ' + text + (running ? ' running' : ''),
    content: '<p>' + text + '</p>',
    error: '',
    running: !!running,
    cost: 0.01,
    updatedAt: Date.UTC(2026, 8, 22, 12, 0),
    dueAt: 0,
    etaAt: 0,
    etaLowAt: 0,
    etaHighAt: 0,
  });
}

/** What the progress block reads, '' while it is hidden. */
function shown(page) {
  const doc = page.win.document;
  return doc.getElementById('meta-info').classList.contains('visible')
    ? doc.getElementById('meta-info-content').textContent.trim()
    : '';
}

/** The daemon replays the running task *taskId* into tab *tabId*. */
function replay(page, tabId, taskId) {
  send(page.win, {
    type: 'task_events',
    tabId,
    task: 'task ' + taskId,
    task_id: taskId,
    events: [],
  });
}

function testKeptUpdateShowsAtOnce() {
  const page = desktopPage();
  const win = page.win;
  const api = win._testApi;
  const read = (tabId, taskId) =>
    send(win, {type: 'tool_call', name: 'Read', path: 'x.txt', tabId, taskId});
  const a = api.getActiveTabId();
  api.endLaunch();
  // Two chats, each with a running task that has reported into its
  // open Task Info line.
  startTask(win, a, 1000);
  read(a, 't-a');
  openTaskInfo(page);
  report(page, a, 't-a', 'A is halfway');
  assert.strictEqual(shown(page), 'A is halfway');
  api.createNewTab();
  const b = api.getActiveTabId();
  assert.strictEqual(shown(page), '', 'an idle chat shows no update');
  startTask(win, b, 2000);
  read(b, 't-b');
  openTaskInfo(page);
  report(page, b, 't-b', 'B has started');

  // Back on the first chat its last report is there at once, before
  // the daemon answers the poll of the switch, which asks for the
  // update whole.  Each chat shows its own.
  const before = polls(page).length;
  api.switchToTab(a);
  assert.strictEqual(shown(page), 'A is halfway');
  assert.strictEqual(polls(page).length, before + 1);
  assert.strictEqual(polls(page)[before].knownSig, '');
  // The switch asks for a report written now: while the daemon
  // writes it, the kept one stands under "Updating…".
  assert.deepStrictEqual(words(page).pop(), [a, true, true]);
  report(page, a, 't-a', 'A is halfway', wordMsgs(page).pop(), true);
  assert.strictEqual(shown(page), 'A is halfway');
  assert.strictEqual(
    win.document.getElementById('meta-info-status').textContent,
    'Updating\u2026',
  );
  api.switchToTab(b);
  assert.strictEqual(shown(page), 'B has started');

  // Another running task replayed into the chat, with no `clear`: the
  // report on show is not that task's and goes at once, and so does
  // the answer still on its way for the task before.  The line comes
  // folded with the transcript of that task: opened, it asks for the
  // update whole.
  const late = polls(page)[polls(page).length - 1].token;
  replay(page, b, 't-c');
  assert.strictEqual(shown(page), '');
  send(win, {
    type: 'taskUpdate',
    tabId: b,
    token: late,
    taskId: 't-b',
    exists: true,
    sig: 'late',
    content: '<p>B is late</p>',
  });
  assert.strictEqual(shown(page), '');
  openTaskInfo(page);
  assert.strictEqual(polls(page)[polls(page).length - 1].knownSig, '');
  report(page, b, 't-c', 'C runs');
  assert.strictEqual(shown(page), 'C runs');
  // The first task replayed again brings its kept report with it.
  replay(page, b, 't-b');
  assert.strictEqual(shown(page), 'B has started');

  // A task that has not reported, replaced likewise while the poll
  // of its tab is on its way: the answer is of the task before.  It
  // shows nothing, and the next poll asks for the update whole.
  api.createNewTab();
  const e = api.getActiveTabId();
  startTask(win, e, 2500);
  read(e, 't-e');
  openTaskInfo(page);
  const early = polls(page)[polls(page).length - 1].token;
  replay(page, e, 't-f');
  send(win, {
    type: 'taskUpdate',
    tabId: e,
    token: early,
    taskId: 't-e',
    exists: true,
    sig: 'early',
    content: '<p>Only E</p>',
  });
  assert.strictEqual(shown(page), '');
  openTaskInfo(page);
  assert.strictEqual(polls(page)[polls(page).length - 1].knownSig, '');

  // A report that named its task before the transcript did, then the
  // daemon's word that the tab has no update: the report is not kept,
  // and does not come back when the transcript names the task.
  api.createNewTab();
  const d = api.getActiveTabId();
  startTask(win, d, 3000);
  openTaskInfo(page);
  report(page, d, 't-d', 'D reports');
  assert.strictEqual(shown(page), 'D reports');
  page.tickPolls();
  send(win, {
    type: 'taskUpdate',
    tabId: d,
    token: polls(page)[polls(page).length - 1].token,
    taskId: '',
    exists: false,
    sig: '',
    content: '',
    etaAt: 0,
    etaLowAt: 0,
    etaHighAt: 0,
  });
  assert.strictEqual(shown(page), '');
  read(d, 't-d');
  assert.strictEqual(shown(page), '');

  // The task of the first chat ends.  The next run of the chat is
  // announced before its transcript opens, while the tab still names
  // the task that ended: its report is of an earlier run.
  api.switchToTab(a);
  assert.strictEqual(shown(page), 'A is halfway');
  send(win, {type: 'status', running: false, tabId: a});
  assert.strictEqual(shown(page), '');
  send(win, {type: 'status', running: true, tabId: a, startTs: 4000});
  assert.strictEqual(shown(page), '');

  // The page keeps the reports of the last fifty tasks.
  for (let i = 0; i <= 50; i++) {
    replay(page, a, 'k' + i);
    openTaskInfo(page);
    report(page, a, 'k' + i, 'report ' + i);
  }
  replay(page, a, 'k0');
  assert.strictEqual(shown(page), '', 'the oldest is forgotten');
  replay(page, a, 'k1');
  assert.strictEqual(shown(page), 'report 1');
  win.close();
  console.log('  ok - the last update of a running task shows at once');
}

function testEndedUpdateIsAskedForAtOnce() {
  const page = desktopPage();
  const win = page.win;
  const root = win._testApi.getActiveTabId();
  // The folded line of a running task keeps no poll: news of the
  // daemon's tasks asks for no update.
  startTask(win, root, 1000);
  send(win, {type: 'tasks_updated'});
  assert.strictEqual(polls(page).length, 0, 'a folded line asks nothing');
  // The open line shows "updating" while the daemon's run is on its
  // way.  The daemon says when the run has ended: the page asks for
  // the answer then, with the signature it holds, and shows it.
  openTaskInfo(page);
  report(page, root, 't-1', 'First report');
  const before = polls(page).length;
  send(win, {type: 'tasks_updated'});
  assert.strictEqual(polls(page).length, before + 1, 'asked at once');
  const asked = polls(page)[before];
  assert.strictEqual(asked.tabId, root);
  assert.strictEqual(asked.knownSig, 'sig First report');
  assert.strictEqual(asked.refresh, false, 'the daemon is not made to run again');
  report(page, root, 't-1', 'Second report');
  assert.strictEqual(shown(page), 'Second report');
  // The task has ended: its line stands open, and nothing is asked.
  send(win, {type: 'status', running: false, tabId: root});
  const after = polls(page).length;
  send(win, {type: 'tasks_updated'});
  assert.strictEqual(polls(page).length, after, 'an idle tab asks nothing');
  win.close();
  console.log('  ok - an ended update is asked for at once');
}

function testPageTellsTheDaemonWhatIsOnScreen() {
  const page = desktopPage();
  const win = page.win;
  const api = win._testApi;
  const a = api.getActiveTabId();
  api.endLaunch();
  assert.strictEqual(page.seenTimers().length, 0, 'an idle page says nothing');
  // A task that starts is told of a minute in and every minute from
  // then on, under its folded line, which asks nothing itself.
  startTask(win, a);
  page.tickSeen();
  page.tickSeen();
  assert.deepStrictEqual(said(page), [
    [a, true, false],
    [a, true, false],
  ]);
  assert.strictEqual(polls(page).length, 0, 'the folded line asks nothing');
  // The daemon answers the word as it answers a poll: the report is
  // there when the line opens.
  report(page, a, 't-a', 'told', wordMsgs(page).pop());
  clickTaskInfo(win);
  assert.strictEqual(shown(page), 'told');

  // Another chat comes on screen: the daemon is told that this one
  // left, and nothing of a chat that runs no task.
  api.createNewTab();
  assert.deepStrictEqual(said(page), [[a, false, false]]);
  assert.strictEqual(page.seenTimers().length, 0, 'no word of an idle chat');
  // Back on the running chat it is told at once (and asked for the
  // report of a switch), then every minute.
  api.switchToTab(a);
  page.tickSeen();
  assert.deepStrictEqual(said(page), [
    [a, true, true],
    [a, true, false],
  ]);
  // The user looks at a sub-agent of the task in its own tab.  The
  // daemon writes the progress of no sub-agent by itself: it is told
  // that the task's chat left the screen, and nothing of the tab that
  // came.  The task's chat is one switched to when it is back.
  const sub = a + '__sub_s1';
  send(win, {
    type: 'openSubagentTab',
    tab_id: sub,
    parent_tab_id: a,
    description: 'sub 1',
    task_id: 's1',
    taskIndex: 0,
  });
  send(win, {type: 'status', running: true, tabId: sub});
  api.switchToTab(sub);
  assert.deepStrictEqual(said(page), [[a, false, false]]);
  assert.strictEqual(page.seenTimers().length, 0, 'no word of a sub-agent');
  api.switchToTab(a);
  assert.deepStrictEqual(said(page), [[a, true, true]]);

  // The task runs on a machine the tab is bound to: its daemon is the
  // one to tell, and the one told hears that the chat left.  A page
  // nobody sees shows nothing, and says so; seen again, it says that
  // at once.
  send(win, {type: 'tabMachine', tabId: a, machine: 'gpu-box'});
  page.tickSeen();
  assert.deepStrictEqual(said(page), [[a, true, false]]);
  assert.strictEqual(wordMsgs(page).pop().machine, 'gpu-box');
  // Task news on a hidden page fetches nothing for the panels either
  // (that code reads `document.hidden`, the code above
  // `visibilityState`: the two agree).
  const recommendations = () =>
    page.posted.filter(m => m.type === 'getRecommendations').length;
  setPageVisibility(win, 'hidden');
  assert.deepStrictEqual(said(page), [[a, false, false]]);
  assert.strictEqual(wordMsgs(page).pop().machine, 'gpu-box');
  assert.strictEqual(page.seenTimers().length, 0, 'a hidden page is quiet');
  const asked = recommendations();
  send(win, {type: 'tasks_updated'});
  assert.strictEqual(recommendations(), asked, 'a hidden page asks nothing');
  setPageVisibility(win, 'visible');
  assert.deepStrictEqual(said(page), [[a, true, false]]);
  assert.strictEqual(wordMsgs(page).pop().machine, 'gpu-box');
  send(win, {type: 'tasks_updated'});
  assert.strictEqual(recommendations(), asked + 1, 'seen again, it asks');

  // Nothing is said of a task that is over.
  send(win, {type: 'status', running: false, tabId: a});
  page.tickSeen();
  assert.deepStrictEqual(said(page), []);
  assert.strictEqual(page.seenTimers().length, 0, 'the end ends the word');
  win.close();
  console.log('  ok - the page tells the daemon what is on its screen');
}

function testOnlyASwitchToARunningTaskRefreshes() {
  const page = desktopPage();
  const win = page.win;
  const api = win._testApi;
  const joins = (tabId, startTs) =>
    send(win, {type: 'status', running: true, attached: true, startTs, tabId});
  const chat = id => ({tabId: id, chatId: 'c-' + id, title: id, workDir: ''});
  // A page load: the daemon's snapshot puts the saved chat on screen
  // in the place of the page's placeholder, and its run is joined.
  // The daemon is told of it; no report is asked for.
  send(win, {type: 'tabs_state', tabs: [chat('a'), chat('b')]});
  assert.strictEqual(api.getActiveTabId(), 'a');
  joins('a', 1000);
  assert.deepStrictEqual(said(page), [['a', true, false]]);
  api.switchToTab('a');
  assert.deepStrictEqual(said(page), [], 'the chat on screen is no switch');
  // An outage: nothing can be said.  Nor is anything asked for when
  // the daemon is back and announces the run again.
  send(win, {type: 'daemonStatus', connected: false});
  page.tickSeen();
  send(win, {type: 'daemonStatus', connected: true});
  joins('a', 1000);
  assert.deepStrictEqual(said(page), []);
  page.tickSeen();
  assert.deepStrictEqual(said(page), [['a', true, false]]);
  // The page that just came up moves by itself to the task that
  // started last: the daemon is told what left the screen and what
  // came, and no report is asked for.
  joins('b', 2000);
  assert.strictEqual(api.getActiveTabId(), 'b');
  assert.deepStrictEqual(said(page), [
    ['a', false, false],
    ['b', true, false],
  ]);

  // The user opens a chat from the Chats list in a new tab: the run
  // it joins is the task switched to, and its report is asked for,
  // once.
  api.createNewTab();
  const c = api.getActiveTabId();
  assert.deepStrictEqual(said(page), [['b', false, false]]);
  joins(c, 3000);
  page.tickSeen();
  assert.deepStrictEqual(said(page), [
    [c, true, true],
    [c, true, false],
  ]);
  // A task that starts in a new chat is none the user switched to.
  api.createNewTab();
  const d = api.getActiveTabId();
  send(win, {type: 'tabMachine', tabId: d, machine: 'gpu-box'});
  startTask(win, d, 4000);
  page.tickSeen();
  assert.deepStrictEqual(said(page), [
    [c, false, false],
    [d, true, false],
  ]);
  // The chat on screen is closed (here on another device) while its
  // task goes on: the daemon that was told of it is told that it left
  // the screen, and the running chat that takes the screen is one
  // switched to.
  const open = [chat('a'), chat('b'), chat(c), chat(d)];
  send(win, {type: 'tabs_state', tabs: open});
  send(win, {type: 'tabs_state', tabs: open.slice(0, 3)});
  assert.strictEqual(api.getActiveTabId(), 'a');
  assert.deepStrictEqual(said(page), [
    [d, false, false],
    ['a', true, true],
  ]);
  assert.strictEqual(wordMsgs(page).at(-2).machine, 'gpu-box');

  // A change of tab on a page nobody sees is no switch.
  setPageVisibility(win, 'hidden');
  api.switchToTab('b');
  setPageVisibility(win, 'visible');
  assert.deepStrictEqual(said(page), [
    ['a', false, false],
    ['b', true, false],
  ]);
  // A switch made during an outage is said, with nothing else, once
  // the daemon can be told.
  send(win, {type: 'daemonStatus', connected: false});
  api.switchToTab(c);
  send(win, {type: 'daemonStatus', connected: true});
  assert.deepStrictEqual(said(page), []);
  page.tickSeen();
  assert.deepStrictEqual(said(page), [[c, true, true]]);
  // A switch to a chat whose task is over asks for nothing.
  send(win, {type: 'status', running: false, tabId: 'b'});
  api.switchToTab('b');
  assert.deepStrictEqual(said(page), [[c, false, false]]);
  // That chat's next task starts with the chat on screen, and the
  // page hears of the run only later (it was cut off at the start):
  // nobody switched to it.
  joins('b', Date.now() + 60000);
  assert.deepStrictEqual(said(page), [['b', true, false]]);
  win.close();
  console.log('  ok - only a switch to a running task asks for its report');
}

function main() {
  testOpenLineFiresOneImmediatePoll();
  testPollGoesQuietWhenOwnerStopsBehindContentTab();
  testSwitchToIdleTabFiresNoPoll();
  testRemoteBoundTabPollsItsMachine();
  testKeptUpdateShowsAtOnce();
  testEndedUpdateIsAskedForAtOnce();
  testPageTellsTheDaemonWhatIsOnScreen();
  testOnlyASwitchToARunningTaskRefreshes();
  console.log('taskUpdatePolling: all passed.');
}

try {
  main();
} catch (err) {
  console.error(err);
  process.exit(1);
}
