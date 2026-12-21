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
//   said is gone.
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
  click,
} = require('./simplify2_harness.js');

const POLL_MS = 5000;

/**
 * The poll timers (the 5 s intervals) among the page's live intervals
 * as `fakeIntervals` records them, listed and fired on demand.
 */
function pollControls(intervals) {
  const pollTimers = () => intervals.filter(iv => iv.ms === POLL_MS);
  return {
    pollTimers,
    tickPolls() {
      for (const iv of pollTimers()) iv.cb(...iv.args);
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

function polls(page) {
  return page.posted.filter(m => m.type === 'getTaskUpdate');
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

/** Open the Task Info line of the task on screen, or fold it: a click. */
function clickTaskInfo(win) {
  const hdr = win.document.querySelector('#output > #task-info > .tc-h');
  assert.ok(hdr, 'the Task Info line stands in the chat');
  click(win, hdr);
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
  // A task that STARTS there brings a transcript of its own, where
  // its line comes folded: the line of the task before folds at the
  // start and gives up its timer, so the start asks for nothing.
  send(win, {type: 'status', running: false});
  send(win, {type: 'status', running: true});
  assert.ok(line.classList.contains('collapsed'), 'a start folds the line');
  assert.strictEqual(page.pollTimers().length, 0, 'its timer goes');
  assert.strictEqual(polls(page).length, 2, 'the start asks for nothing');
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

/** Answer the page's newest poll as the daemon does: *taskId* reports *text*. */
function report(page, tabId, taskId, text) {
  const asked = polls(page);
  send(page.win, {
    type: 'taskUpdate',
    tabId,
    token: asked[asked.length - 1].token,
    taskId,
    exists: true,
    sig: 'sig ' + text,
    content: '<p>' + text + '</p>',
    error: '',
    running: false,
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

function main() {
  testOpenLineFiresOneImmediatePoll();
  testPollGoesQuietWhenOwnerStopsBehindContentTab();
  testSwitchToIdleTabFiresNoPoll();
  testRemoteBoundTabPollsItsMachine();
  testKeptUpdateShowsAtOnce();
  console.log('taskUpdatePolling: all passed.');
}

try {
  main();
} catch (err) {
  console.error(err);
  process.exit(1);
}
