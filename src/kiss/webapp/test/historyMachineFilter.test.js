// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

'use strict';

// End-to-end test of the History panel's machine filter: the daemon's
// `history` reply names the registered remote machines, every row
// carries its machine as data-machine ('' for the local daemon) with a
// chip naming the machine, the <select id="hf-machine"> lists All /
// this machine / each remote machine (its row of the Filter and group
// menu stays hidden while none is registered), choosing one hides the
// other rows, and a remote row's
// click resumes the chat HERE, in a tab the daemon binds to that
// machine (`resumeSession` carries the machine and the task title):
// the machine's own web UI is never opened, so every remote machine is
// managed from this webapp.

const assert = require('assert');
const {
  makeRemoteChatPage: makePage,
  send,
  ofType,
  plain,
} = require('./simplify2_harness');
const {
  historyRows,
  rowByTitle,
  visibleTitles,
  lastGetHistory,
  selectFilter,
  finishedSession,
  filterRow,
  filterOptions,
} = require('./history_helpers');

/** A finished row, of the registered `machine` when one is given; `extra` on top. */
function session(id, title, machine, extra) {
  return finishedSession(
    id,
    title,
    Object.assign(
      machine
        ? {machine, machine_url: 'https://' + machine.trim() + ':8787'}
        : {},
      extra || {},
    ),
  );
}

const SESSIONS = [
  session(1, 'local one', ''),
  session(2, 'box task', 'box'),
  session(3, 'local two', ''),
  session(4, 'lab task', 'lab'),
  session(5, 'box task two', ' box '),
];
const MACHINES = ['box', 'lab'];

// The reply to the page's latest getHistory request: it must echo
// that request's generation (a filter change bumps it and refetches).
function historyReply(posted, sessions, machines, machineLabels) {
  const last = lastGetHistory(posted);
  return {
    type: 'history',
    sessions,
    offset: 0,
    generation: last ? last.generation : 0,
    machines,
    machineLabels,
    localMachine: 'myhost',
  };
}

function options(win) {
  return Array.from(win.document.getElementById('hf-machine').options).map(
    o => [o.value, o.textContent],
  );
}

function testHiddenUntilAMachineIsRegistered() {
  const {win, posted} = makePage();
  const sel = win.document.getElementById('hf-machine');
  assert.ok(sel && sel.tagName === 'SELECT', 'hf-machine select must exist');
  const row = filterRow(win, 'machine');
  assert.ok(row.hidden, 'hidden before any history reply');
  send(win, historyReply(posted, SESSIONS.slice(0, 1), []));
  assert.ok(row.hidden, 'hidden while no machine is registered');
  assert.deepStrictEqual(options(win), [
    ['', 'All'],
    ['__local__', 'myhost (this machine)'],
  ]);
  send(win, historyReply(posted, SESSIONS, MACHINES));
  assert.ok(!row.hidden, 'shown once a machine is registered');
  assert.deepStrictEqual(options(win), [
    ['', 'All'],
    ['__local__', 'myhost (this machine)'],
    ['box', 'box'],
    ['lab', 'lab'],
  ]);
  assert.deepStrictEqual(
    filterOptions(win, 'machine'),
    ['All', 'myhost (this machine)', 'box', 'lab'],
    'the submenu offers them',
  );
  // A reply without the fields (an older daemon) hides the filter again.
  send(win, {type: 'history', sessions: SESSIONS.slice(0, 1), offset: 0});
  assert.ok(row.hidden);
  assert.deepStrictEqual(options(win), [
    ['', 'All'],
    ['__local__', 'local (this machine)'],
  ]);
  win.close();
  console.log('  ok - machine filter hidden until a machine is registered');
}

function testRowsCarryTheirMachineAndChip() {
  const {win, posted} = makePage();
  send(win, historyReply(posted, SESSIONS, MACHINES));
  const seen = {};
  historyRows(win).forEach(r => {
    const chip = r.querySelector('.sidebar-item-machine');
    seen[r.querySelector('.sidebar-item-text').textContent] = {
      machine: r.dataset.machine,
      chip: chip ? chip.textContent : null,
      // A label, never a link: nothing in the row leaves this webapp.
      tag: chip ? chip.tagName : null,
      favourite: !!r.querySelector('.sidebar-item-favorite'),
      copy: !!r.querySelector('.sidebar-item-copy'),
    };
  });
  // A row that ran here names this daemon's machine, as the reply did.
  assert.deepStrictEqual(seen['local one'], {
    machine: '',
    chip: 'myhost',
    tag: 'SPAN',
    favourite: true,
    copy: true,
  });
  assert.deepStrictEqual(seen['box task'], {
    machine: 'box',
    chip: 'box',
    tag: 'SPAN',
    favourite: true,
    copy: true,
  });
  // The star of a remote row is toggled on its machine; a local
  // row's names no machine.
  historyRows(win).forEach(r => {
    const fav = r.querySelector('.sidebar-item-favorite');
    if (fav) fav.click();
  });
  const favs = ofType(posted, 'setFavorite');
  assert.deepStrictEqual(
    favs.map(f => f.machine),
    historyRows(win).map(r => r.dataset.machine || undefined),
  );
  assert.ok(
    historyRows(win).every(r => r.dataset.favorite === '1'),
    'every star is on at once',
  );
  assert.deepStrictEqual(seen['box task two'].machine, 'box');
  assert.deepStrictEqual(seen['lab task'].chip, 'lab');
  assert.strictEqual(
    win.document.querySelector('#history-list a[target="_blank"]'),
    null,
    'no history row links out of this webapp',
  );
  win.close();
  console.log('  ok - rows carry data-machine and a machine label');
}

// The chips and the filter call a machine by the `label` of the
// daemon's `machines` reply (its own host name when it was registered
// by its address) while the rows' data-machine and the filter's values
// stay the registered name.  A label learnt after the list was drawn
// refetches it (the sidebar is open), so the chips repaint.
function testAMachinesReplyRelabelsTheChipsAndTheFilter() {
  const {win, posted} = makePage();
  win.document.getElementById('menu-btn').click();
  send(win, historyReply(posted, SESSIONS, MACHINES));
  const sidebar = win.document.getElementById('sidebar');
  assert.ok(sidebar.classList.contains('open'), 'the history panel is open');
  const before = posted.filter(m => m && m.type === 'getHistory').length;
  const machines = [
    {name: 'myhost', label: 'myhost', local: true, status: 'reachable'},
    {
      name: 'box',
      label: 'box-host',
      status: 'reachable',
      address: 'ssh me@box',
    },
    {name: 'lab', label: 'lab', status: 'unreachable', address: 'ssh me@lab'},
  ];
  send(win, {type: 'machines', machines, checkedAt: 1});
  assert.strictEqual(
    posted.filter(m => m && m.type === 'getHistory').length,
    before + 1,
    'a new label refetches the list',
  );
  send(win, historyReply(posted, SESSIONS, MACHINES));
  const chips = {};
  historyRows(win).forEach(r => {
    const chip = r.querySelector('.sidebar-item-machine');
    chips[r.querySelector('.sidebar-item-text').textContent] = chip
      ? [r.dataset.machine, chip.textContent, chip.title]
      : null;
  });
  assert.deepStrictEqual(chips['box task'], [
    'box',
    'box-host',
    'On machine box-host',
  ]);
  assert.deepStrictEqual(chips['lab task'], ['lab', 'lab', 'On machine lab']);
  // The reply named this daemon's machine too.
  assert.deepStrictEqual(chips['local one'], ['', 'myhost', 'On this machine']);
  assert.deepStrictEqual(options(win), [
    ['', 'All'],
    ['__local__', 'myhost (this machine)'],
    ['box', 'box-host'],
    ['lab', 'lab'],
  ]);
  selectFilter(win, 'hf-machine', 'box');
  assert.strictEqual(lastGetHistory(posted).machine, 'box');
  // The same labels again: nothing to repaint.
  const again = posted.filter(m => m && m.type === 'getHistory').length;
  send(win, {type: 'machines', machines, checkedAt: 2});
  assert.strictEqual(
    posted.filter(m => m && m.type === 'getHistory').length,
    again,
    'unchanged labels do not refetch',
  );
  win.close();
  console.log('  ok - a machines reply relabels the chips and the filter');
}

// The daemon's `history` reply itself names the labels (`machineLabels`,
// the host names its history fetches learnt), so the filter and the
// chips read `box-host` on the very reply that draws them, with no
// `machines` reply (a history panel does not ask for the machines), and
// the chat header's drop-down follows.
function testTheHistoryReplysLabelsNameTheFilterAndTheChips() {
  const {win, posted} = makePage();
  send(win, {type: 'configData', config: {}, machine: 'myhost'});
  // An older daemon's `machines` rows carry no label: they say nothing
  // about it, so the chat header's drop-down shows the registered
  // name ...
  send(win, {
    type: 'machines',
    machines: [
      {name: 'myhost', local: true, status: 'reachable'},
      {name: 'box', status: 'reachable', address: 'ssh me@box'},
    ],
    checkedAt: 1,
  });
  const dropDownNames = () =>
    Array.from(win.document.getElementById('chat-machine').options).map(
      o => o.textContent,
    );
  assert.deepStrictEqual(dropDownNames(), ['myhost', 'box']);
  send(
    win,
    historyReply(posted, SESSIONS, MACHINES, {box: 'box-host', lab: 'lab'}),
  );
  // ... until the history reply names it, which repaints the drop-down.
  assert.deepStrictEqual(dropDownNames(), ['myhost', 'box-host']);
  assert.deepStrictEqual(options(win), [
    ['', 'All'],
    ['__local__', 'myhost (this machine)'],
    ['box', 'box-host'],
    ['lab', 'lab'],
  ]);
  const chips = {};
  historyRows(win).forEach(r => {
    chips[r.dataset.machine] = r.querySelector(
      '.sidebar-item-machine',
    ).textContent;
  });
  assert.deepStrictEqual(chips, {'': 'myhost', box: 'box-host', lab: 'lab'});
  selectFilter(win, 'hf-machine', 'box');
  assert.strictEqual(
    lastGetHistory(posted).machine,
    'box',
    'the filter sends the registered name',
  );
  // The drop-down at the top of the chat shows the label too.
  assert.deepStrictEqual(
    Array.from(win.document.getElementById('chat-machine').options).map(o => [
      o.value,
      o.textContent,
    ]),
    [
      ['', 'myhost'],
      ['box', 'box-host'],
    ],
  );
  win.close();
  console.log(
    "  ok - the history reply's labels name the filter and the chips",
  );
}

function testSelectingAMachineFiltersRows() {
  const {win, posted} = makePage();
  send(win, historyReply(posted, SESSIONS, MACHINES));
  assert.strictEqual(visibleTitles(win).length, 5, 'All shows every row');

  selectFilter(win, 'hf-machine', 'box');
  assert.deepStrictEqual(visibleTitles(win), ['box task', 'box task two']);
  // The daemon applies the machine too (its rows may live beyond the
  // loaded page): the change refetches page one with the machine.
  const request = lastGetHistory(posted);
  assert.strictEqual(request.machine, 'box');
  assert.strictEqual(request.offset, 0);

  selectFilter(win, 'hf-machine', 'lab');
  assert.deepStrictEqual(visibleTitles(win), ['lab task']);

  selectFilter(win, 'hf-machine', '__local__');
  assert.deepStrictEqual(visibleTitles(win), ['local one', 'local two']);

  selectFilter(win, 'hf-machine', '');
  assert.strictEqual(visibleTitles(win).length, 5, 'All restores every row');

  // The machine filter combines with the SEA filter.
  const fixture = [
    session(1, 'box paper', 'box', {sea: 'write_paper_sea'}),
    session(2, 'local paper', '', {sea: 'write_paper_sea'}),
    session(3, 'box plain', 'box'),
  ];
  send(win, historyReply(posted, fixture, ['box']));
  selectFilter(win, 'hf-machine', 'box');
  const sea = win.document.getElementById('hf-sea');
  sea.value = 'write_paper_sea';
  sea.dispatchEvent(new win.Event('change', {bubbles: true}));
  assert.deepStrictEqual(visibleTitles(win), ['box paper']);
  win.close();
  console.log('  ok - selecting a machine / this machine / All filters rows');
}

function testSelectionSurvivesRefreshesAndRemoval() {
  const {win, posted} = makePage();
  send(win, historyReply(posted, SESSIONS, MACHINES));
  selectFilter(win, 'hf-machine', 'lab');
  // A refresh with the same registry keeps the selection and the filter.
  send(win, historyReply(posted, SESSIONS, MACHINES));
  assert.strictEqual(win.document.getElementById('hf-machine').value, 'lab');
  assert.deepStrictEqual(visibleTitles(win), ['lab task']);
  // The local option survives too.
  selectFilter(win, 'hf-machine', '__local__');
  send(win, historyReply(posted, SESSIONS, MACHINES));
  assert.strictEqual(
    win.document.getElementById('hf-machine').value,
    '__local__',
  );
  assert.deepStrictEqual(visibleTitles(win), ['local one', 'local two']);
  // Removing the selected machine falls back to All and re-applies.
  selectFilter(win, 'hf-machine', 'lab');
  const withoutLab = SESSIONS.filter(s => s.machine !== 'lab');
  send(win, historyReply(posted, withoutLab, ['box']));
  assert.strictEqual(win.document.getElementById('hf-machine').value, '');
  assert.strictEqual(visibleTitles(win).length, 4, 'All rows after fallback');
  assert.strictEqual(
    lastGetHistory(posted).machine,
    '',
    'refetched for All',
  );
  win.close();
  console.log('  ok - selection survives refreshes; a removed machine resets');
}

function testStaleReplyLeavesTheSelectionAlone() {
  const {win, posted} = makePage();
  send(win, historyReply(posted, SESSIONS, MACHINES));
  selectFilter(win, 'hf-machine', 'lab');
  const current = lastGetHistory(posted);
  assert.strictEqual(current.machine, 'lab');
  const requestsBefore = posted.filter(m => m.type === 'getHistory').length;
  // A late reply of the previous view (an older generation) whose
  // machine list lacks the chosen one: renderHistory drops its rows,
  // and the options must stay as they are too, or the selection would
  // fall back to All and the pending current reply be dropped.
  send(win, {
    type: 'history',
    sessions: SESSIONS,
    offset: 0,
    generation: current.generation - 1,
    machines: ['box'],
    localMachine: 'myhost',
  });
  const sel = win.document.getElementById('hf-machine');
  assert.strictEqual(sel.value, 'lab', 'selection survives a stale reply');
  assert.deepStrictEqual(
    Array.from(sel.options).map(o => o.value),
    ['', '__local__', 'box', 'lab'],
    'options survive a stale reply',
  );
  assert.strictEqual(
    posted.filter(m => m.type === 'getHistory').length,
    requestsBefore,
    'no refetch from a stale reply',
  );
  // The current reply then renders: its own row, not the old one.
  send(win, historyReply(posted, [session(40, 'fresh lab', 'lab')], MACHINES));
  assert.deepStrictEqual(visibleTitles(win), ['fresh lab']);
  win.close();
  console.log('  ok - a stale-generation reply leaves the selection alone');
}

// The daemon's replay of a chat into a tab, after its announcement of
// the tab's binding to *machine* ('' for a local chat): it binds the
// tab to the chat client-side.
function replay(win, tabId, chatId, taskId, task, machine) {
  send(win, {type: 'tabMachine', tabId, machine: machine || ''});
  send(win, {
    type: 'task_events',
    tabId,
    chat_id: chatId,
    task_id: taskId,
    task,
    events: [],
    extra: {},
  });
}

/** Record every URL the page opens (JSDOM navigates nowhere): a link it
 *  clicks or a window it opens. */
function recordOpened(win) {
  const opened = [];
  win.HTMLAnchorElement.prototype.click = function () {
    opened.push(this.href);
  };
  win.open = url => {
    opened.push(String(url));
    return null;
  };
  return opened;
}

function testClickingARemoteRowResumesTheChatHere() {
  const {win, posted} = makePage();
  send(win, historyReply(posted, SESSIONS, MACHINES));
  const opened = recordOpened(win);
  const remoteRow = rowByTitle(win, 'box task');
  posted.length = 0;
  remoteRow.click();
  assert.deepStrictEqual(opened, [], "nothing opens the machine's web UI");
  // The chat is resumed in a fresh tab here; the resume names the
  // machine (the daemon binds the tab to it) and the task (the tab's
  // title until the replay arrives).  The row has no persisted events
  // and is not running: a remote row is resumed by chat id regardless.
  // The transcript is asked for in pieces (`lazy`).
  const first = ofType(posted, 'resumeSession');
  assert.strictEqual(first.length, 1, 'one resume per click');
  const tabId = first[0].tabId;
  assert.ok(tabId, 'the resume names the fresh tab');
  assert.deepStrictEqual(plain(first[0]), {
    type: 'resumeSession',
    chatId: 'chat-2',
    taskId: 'task-2',
    tabId,
    machine: 'box',
    title: 'box task',
    lazy: true,
    // The page shows the chat without compact mode.
    compact: false,
  });
  assert.ok(
    posted.some(m => m && m.type === 'openTab' && m.tabId === tabId),
    'the fresh tab is announced to the daemon',
  );
  // The machine's replay binds the tab to the chat.  The machine's name
  // is a line of the row's "…" menu, and nothing clicked in a menu
  // opens the row under it.
  replay(win, tabId, 'chat-2', 'task-0', 'earlier box task', 'box');
  posted.length = 0;
  remoteRow
    .querySelector('.sidebar-item-actions > .sidebar-item-machine')
    .dispatchEvent(new win.MouseEvent('click', {bubbles: true}));
  assert.deepStrictEqual(ofType(posted, 'resumeSession'), []);
  // A second click on the chat (here on its text) reveals that tab
  // and, the clicked task not being in the transcript (the replay
  // showed an earlier task of the chat), replays it at the task, still
  // naming the machine: without it the daemon would unbind the tab and
  // look the chat up here.
  remoteRow
    .querySelector('.sidebar-item-text')
    .dispatchEvent(new win.MouseEvent('click', {bubbles: true}));
  const again = ofType(posted, 'resumeSession');
  assert.strictEqual(again.length, 1);
  assert.deepStrictEqual(plain(again[0]), {
    type: 'resumeSession',
    chatId: 'chat-2',
    taskId: 'task-2',
    tabId,
    machine: 'box',
    // The tab keeps its title across the replay (the replay sets it).
    title: 'earlier box task',
    lazy: true,
    compact: false,
  });
  assert.ok(
    !posted.some(m => m && m.type === 'openTab'),
    'the open tab is reused',
  );
  // The machine name is trimmed as the filter trims it.
  const padded = rowByTitle(win, 'box task two');
  posted.length = 0;
  padded.click();
  assert.strictEqual(ofType(posted, 'resumeSession')[0].machine, 'box');
  // A local row's resume names no machine (nothing to bind).
  const localRow = historyRows(win).find(r => r.dataset.machine === '');
  posted.length = 0;
  localRow.click();
  assert.deepStrictEqual(opened, []);
  assert.ok(posted.length > 0, 'a local row talks to the daemon');
  assert.ok(
    posted.every(m => !m || !('machine' in m)),
    'a local row names no machine',
  );
  win.close();
  console.log(
    '  ok - a remote row resumes its chat here, bound to the machine',
  );
}

function testChatHeaderOfARemoteChatResumesItHere() {
  const {win, posted} = makePage();
  // Chat "chat-r" exists only on box; chat "chat-m" has a local task
  // and a newer remote copy of the chat (a database copied over),
  // whose row reaches the chat's header first.
  const fixture = [
    session(1, 'remote chat task', 'box', {id: 'chat-r'}),
    session(3, 'mixed chat, remote task', 'lab', {id: 'chat-m'}),
    session(2, 'mixed chat, local task', '', {id: 'chat-m'}),
  ];
  send(win, historyReply(posted, fixture, MACHINES));
  const opened = recordOpened(win);
  const groupWithTitle = title =>
    rowByTitle(win, title).closest('.history-chat-group');
  const remoteGroup = groupWithTitle('remote chat task');
  const mixedGroup = groupWithTitle('mixed chat, local task');
  assert.ok(remoteGroup && mixedGroup, 'both chat groups are rendered');
  // A header's menu names the machine the header opens the chat on:
  // the remote-only chat's box, and this one for the chat with a task
  // here, whatever its newer remote copy.
  const headerChips = group =>
    Array.from(
      group.querySelectorAll('.history-chat-header .history-chat-machine'),
    ).map(chip => [chip.tagName, chip.textContent]);
  assert.deepStrictEqual(
    headerChips(remoteGroup),
    [['SPAN', 'box']],
    'a remote-only chat header names its machine: a label, not a link',
  );
  assert.deepStrictEqual(
    headerChips(mixedGroup),
    [['SPAN', 'myhost']],
    'the header of a chat with a local task names this machine, once',
  );

  posted.length = 0;
  remoteGroup.querySelector('.history-chat-header').click();
  assert.deepStrictEqual(opened, [], "the machine's web UI is not opened");
  const remote = ofType(posted, 'resumeSession');
  assert.strictEqual(remote.length, 1, 'the remote-only chat is resumed here');
  assert.strictEqual(remote[0].chatId, 'chat-r');
  assert.strictEqual(remote[0].machine, 'box');
  assert.strictEqual(remote[0].title, 'remote chat task');

  posted.length = 0;
  mixedGroup.querySelector('.history-chat-header').click();
  assert.deepStrictEqual(opened, []);
  const local = ofType(posted, 'resumeSession');
  assert.strictEqual(local.length, 1, 'the local copy of the chat is resumed');
  assert.strictEqual(local[0].chatId, 'chat-m');
  assert.ok(!('machine' in local[0]), 'a chat present here opens here');
  win.close();
  console.log(
    '  ok - a chat header resumes the remote-only chat here, bound to its machine',
  );
}

function testACopyOfTheChatOnAnotherMachineGetsItsOwnTab() {
  // Chat "chat-m" exists here and, copied, on lab: each copy is shown
  // in its own tab, bound to its machine; a click finds the right one.
  const {win, posted} = makePage();
  const fixture = [
    session(2, 'mixed chat, local task', '', {id: 'chat-m', has_events: true}),
    session(3, 'mixed chat, remote task', 'lab', {id: 'chat-m'}),
  ];
  send(win, historyReply(posted, fixture, MACHINES));
  const localRow = historyRows(win).find(r => r.dataset.machine === '');
  const remoteRow = historyRows(win).find(r => r.dataset.machine === 'lab');
  posted.length = 0;
  localRow.click();
  const local = ofType(posted, 'resumeSession');
  assert.strictEqual(local.length, 1);
  const localTab = local[0].tabId;
  assert.ok(!('machine' in local[0]));
  replay(win, localTab, 'chat-m', 'task-2', 'mixed chat, local task', '');
  // The remote copy, same chat id: not the local tab.
  posted.length = 0;
  remoteRow.click();
  const remote = ofType(posted, 'resumeSession');
  assert.strictEqual(remote.length, 1);
  const remoteTab = remote[0].tabId;
  assert.notStrictEqual(remoteTab, localTab, 'the copy gets its own tab');
  assert.strictEqual(remote[0].machine, 'lab');
  assert.ok(
    posted.some(m => m && m.type === 'openTab' && m.tabId === remoteTab),
  );
  // Leaving the local copy's idle tab retires it, as leaving any idle
  // chat for a history row does.
  assert.ok(
    posted.some(m => m && m.type === 'closeTab' && m.tabId === localTab),
    'the idle tab left behind is retired',
  );
  replay(win, remoteTab, 'chat-m', 'task-0', 'earlier lab task', 'lab');
  // The remote row finds its own tab again.
  posted.length = 0;
  remoteRow.click();
  const again = ofType(posted, 'resumeSession');
  assert.strictEqual(again.length, 1);
  assert.strictEqual(again[0].tabId, remoteTab);
  assert.strictEqual(again[0].machine, 'lab');
  assert.ok(!posted.some(m => m && m.type === 'openTab'), 'no new tab');
  // The local row does not take the remote copy's tab: the local copy
  // opens in a fresh tab of its own, bound to no machine.
  posted.length = 0;
  localRow.click();
  const local2 = ofType(posted, 'resumeSession');
  assert.strictEqual(local2.length, 1);
  assert.notStrictEqual(local2[0].tabId, remoteTab);
  assert.ok(!('machine' in local2[0]));
  win.close();
  console.log('  ok - a chat copied to another machine has one tab per copy');
}

function testACopyOfATaskOnAnotherMachineIsItsOwnRow() {
  // The same chat and task here and, copied, on lab (W3 audit
  // 2026-11-12): what the page keeps for a row, it keeps for that copy.
  const {win, posted} = makePage();
  const copy = {id: 'chat-m', has_events: true};
  const fixture = (local, remote) => [
    session(2, 'copied task', '', Object.assign({}, copy, local)),
    session(2, 'copied task', 'lab', Object.assign({}, copy, remote)),
  ];
  const rowOf = machine =>
    historyRows(win).find(r => r.dataset.machine === machine);
  const machinesOf = selector =>
    historyRows(win)
      .filter(r => r.matches(selector) || r.querySelector(selector))
      .map(r => r.dataset.machine);
  send(win, historyReply(posted, fixture({is_running: true}), MACHINES));
  // Each copy shows the state of its own task: the local one runs,
  // the remote one finished.
  assert.deepStrictEqual(machinesOf('.sidebar-item-running'), ['']);
  assert.deepStrictEqual(machinesOf('.sidebar-item-completed'), ['lab']);
  // The remote copy's star has the keyboard; a refresh that rebuilds
  // the rows leaves it there.
  const starBefore = rowOf('lab').querySelector('.sidebar-item-favorite');
  starBefore.focus();
  send(win, historyReply(posted, fixture({}, {steps: 9}), MACHINES));
  const starAfter = rowOf('lab').querySelector('.sidebar-item-favorite');
  assert.notStrictEqual(starAfter, starBefore, 'the rows were rebuilt');
  assert.strictEqual(
    win.document.activeElement,
    starAfter,
    "the keyboard stays on the remote copy's star",
  );
  // The local copy finished between the two replies: it shows the
  // tick now, as the remote one still does.
  assert.deepStrictEqual(machinesOf('.sidebar-item-running'), []);
  assert.deepStrictEqual(machinesOf('.sidebar-item-completed').sort(), [
    '',
    'lab',
  ]);
  // A tab marks the row of the copy it shows, whichever comes first.
  for (const machine of ['lab', '']) {
    posted.length = 0;
    rowOf(machine).click();
    const resumes = ofType(posted, 'resumeSession');
    assert.strictEqual(resumes.length, 1, machine + ': one resume');
    assert.strictEqual(resumes[0].machine, machine || undefined);
    const tabId = resumes[0].tabId;
    replay(win, tabId, 'chat-m', 'task-2', 'copied task', machine);
    send(win, historyReply(posted, fixture({}, {steps: 9}), MACHINES));
    assert.deepStrictEqual(machinesOf('.history-active-task'), [machine]);
  }
  win.close();
  console.log('  ok - a task copied to another machine is a row of its own');
}

function testAMachinePickDoesNotHideTheChatsTab() {
  // The chat header's drop-down picks where new chats run and opens
  // one; it says nothing about the chat left behind, so that chat's
  // row still finds its tab.
  const {win, posted} = makePage();
  send(win, {
    type: 'machines',
    machines: [
      {name: 'myhost', local: true, status: 'reachable'},
      {name: 'box', local: false, status: 'reachable'},
    ],
  });
  send(win, historyReply(posted, SESSIONS, MACHINES));
  const remoteRow = rowByTitle(win, 'box task');
  // The remote chat shown, bound to box by the daemon.
  posted.length = 0;
  remoteRow.click();
  const remoteTab = ofType(posted, 'resumeSession')[0].tabId;
  replay(win, remoteTab, 'chat-2', 'task-0', 'earlier box task', 'box');
  // The local chat shown in its own tab (resumable: it has events).
  send(
    win,
    historyReply(
      posted,
      [session(1, 'local one', '', {has_events: true}), SESSIONS[1]],
      MACHINES,
    ),
  );
  posted.length = 0;
  rowByTitle(win, 'local one').click();
  const localTab = ofType(posted, 'resumeSession')[0].tabId;
  replay(win, localTab, 'chat-1', 'task-0', 'earlier local task', '');
  // The local chat runs a task (a busy chat stays open behind a new
  // one); the user picks box, which opens a new chat for box.
  send(win, {type: 'status', running: true, tabId: localTab});
  const select = win.document.getElementById('chat-machine');
  select.value = 'box';
  select.dispatchEvent(new win.Event('change', {bubbles: true}));
  assert.strictEqual(select.value, 'box', 'the pick is shown');
  assert.notStrictEqual(
    win._testApi.getActiveTabId(),
    localTab,
    'the pick opened a new chat',
  );
  posted.length = 0;
  rowByTitle(win, 'local one').click();
  assert.strictEqual(
    win._testApi.getActiveTabId(),
    localTab,
    'the local chat keeps its tab',
  );
  assert.strictEqual(select.value, '', "the chat is still this machine's");
  assert.ok(
    ofType(posted, 'resumeSession').every(
      m => m.tabId === localTab && !('machine' in m),
    ),
    'a local chat: no other tab, no machine',
  );
  assert.ok(!posted.some(m => m && m.type === 'openTab'), 'no new tab');
  win.close();
  console.log("  ok - a machine pick does not hide the chat's tab");
}

function groups(win) {
  return Array.from(
    win.document
      .getElementById('history-list')
      .querySelectorAll(':scope > .history-chat-group'),
  );
}

function testSelectingAMachineKeepsChatsCollapsed() {
  const {win, posted} = makePage();
  send(win, historyReply(posted, SESSIONS, MACHINES));
  assert.strictEqual(groups(win).length, 5, 'one group per chat');
  assert.ok(
    groups(win).every(g => g.classList.contains('collapsed')),
    'every chat starts collapsed',
  );
  // A machine scopes the list; it is not a search: nothing unfolds.
  selectFilter(win, 'hf-machine', 'box');
  send(win, historyReply(posted, SESSIONS, MACHINES));
  assert.deepStrictEqual(visibleTitles(win), ['box task', 'box task two']);
  assert.ok(
    groups(win).every(g => g.classList.contains('collapsed')),
    'the machine filter keeps every chat collapsed',
  );
  // A chat the user unfolded stays unfolded across the filter change.
  const open = groups(win).find(
    g => !g.querySelector('.sidebar-item').style.display,
  );
  open.querySelector('.history-chat-collapse').click();
  assert.ok(!open.classList.contains('collapsed'));
  selectFilter(win, 'hf-machine', '');
  send(win, historyReply(posted, SESSIONS, MACHINES));
  const same = groups(win).find(g => g.dataset.chatId === open.dataset.chatId);
  assert.ok(
    !same.classList.contains('collapsed'),
    'the unfolded chat stays open',
  );
  assert.strictEqual(
    groups(win).filter(g => !g.classList.contains('collapsed')).length,
    1,
    'the rest stay collapsed',
  );
  // (A search text unfolding its matches is historyGroups' subject.)
  win.close();
  console.log('  ok - selecting a machine keeps the chats collapsed');
}

function runTests() {
  testHiddenUntilAMachineIsRegistered();
  testRowsCarryTheirMachineAndChip();
  testAMachinesReplyRelabelsTheChipsAndTheFilter();
  testTheHistoryReplysLabelsNameTheFilterAndTheChips();
  testSelectingAMachineFiltersRows();
  testSelectingAMachineKeepsChatsCollapsed();
  testSelectionSurvivesRefreshesAndRemoval();
  testStaleReplyLeavesTheSelectionAlone();
  testClickingARemoteRowResumesTheChatHere();
  testChatHeaderOfARemoteChatResumesItHere();
  testACopyOfTheChatOnAnotherMachineGetsItsOwnTab();
  testACopyOfATaskOnAnotherMachineIsItsOwnRow();
  testAMachinePickDoesNotHideTheChatsTab();
}

runTests();
console.log('\nhistoryMachineFilter: all tests passed');
