// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// End-to-end (jsdom) tests of the projects of a registered machine in
// the Chats list: the real chat.html, main.js and projects.js over a
// recording transport.  A project is on one machine, the one whose
// daemon holds it: this daemon's, or a registered machine's that this
// daemon asks for the page.
//
// * The first page of the list names the registered machines, and each
//   is asked for its projects: their panels are listed with those of
//   this machine, each saying its machine under its name and in its
//   menu.  The chats of such a project are asked of its machine, the
//   Machine filter lists the projects of the machine it shows, and a
//   click on the project's header starts a chat in it on that machine.
// * A chat moves among the projects of its own machine and out of
//   them, by a drag with the mouse or a finger and from its menu: the
//   daemon is told which machine, and the panel of another machine's
//   project takes no drop.
// * What a machine says of its projects replaces that machine's alone.
// * A chat that several machines hold is one panel, which stands for
//   the copy of one of them: it is under that machine's project, its
//   header opens that copy, and its moves and its buttons are those
//   the user has for that copy.
//
// historyProjects.test.js covers the panels and the moves on this
// machine; projectsPageMachine.test.js the Projects page and the chat
// header's drop-down.

'use strict';

const assert = require('assert');
const {send, click, byId, ofType, captureTimers} = require('./simplify2_harness');
const {makeRunner} = require('./ui_antipattern_harness');
const {MACHINES} = require('./settings_helpers');
const {
  groupedSession,
  selectFilter,
  pressFilterOption,
  chatHeader,
} = require('./history_helpers');
const {submitPrompt} = require('./workdir_helpers');
const {
  answerMove,
  windows,
  T,
  PAGE,
  project,
  PAPER,
  SITE,
  CHAT_PROJECTS,
  STREAM,
  PAPER_ROWS,
  plain,
  openList,
  projectRequests,
  projectGeneration,
  sendStream,
  sendProjectPage,
  panelOf,
  press,
  shape,
  drag,
  startDrag,
  dropTargets,
  menuToggles,
  fingerOn,
  touch,
  holdFinger,
} = require('./historyProjects_helpers');

const {test, report} = makeRunner({windows});

// The projects of gpu-box, a registered machine (MACHINES), and its
// chats: r1 is in Training, r3 in Datasets and r2 in no project.  So
// is r4 in Training, a chat the list's pages do not reach: only the
// page of Training's own rows lists it.
const TRAIN = project('g1', 'Training');
const DATA = project('g2', 'Datasets', {isPinned: true});
const GPU_CHATS = {r1: 'g1', r3: 'g2', r4: 'g1'};
const GPU_ROWS = [
  groupedSession('r1', 31, T - 5, {machine: 'gpu-box'}),
  groupedSession('r2', 32, T - 15, {machine: 'gpu-box'}),
  groupedSession('r3', 33, T - 25, {machine: 'gpu-box'}),
];
const TRAIN_ROWS = [GPU_ROWS[0], groupedSession('r4', 34, T - 3000, {machine: 'gpu-box'})];
// The list of every machine's chats, and what its first page says of
// the registry.
const ALL = GPU_ROWS.concat(STREAM);
const REGISTERED = {machines: ['gpu-box']};
// The list once gpu-box has said what its projects are: the newest
// chat of a project says where its panel is.
const LISTED = [
  'sep:Pinned',
  'project:g2',
  'project:p2',
  'sep:Projects',
  'project:g1',
  'project:p1',
  'sep:Today',
  'chat:c4[task 14]',
  'chat:r2[task 32]',
];

/** gpu-box's answer to getProjects, as this daemon relays it. */
function gpuProjects(projects, chatProjects) {
  return {type: 'projects', machine: 'gpu-box', forwarded: true, projects, chatProjects};
}

/**
 * A page whose Chats list shows the chats and the projects of this
 * machine (PAPER, SITE) and of gpu-box (TRAIN, DATA).
 */
function openMachineList(pageOpts) {
  const page = openList([PAPER, SITE], CHAT_PROJECTS, STREAM, pageOpts);
  send(page.win, {type: 'machines', machines: MACHINES});
  sendStream(page.win, page.posted, ALL, REGISTERED);
  send(page.win, gpuProjects([TRAIN, DATA], GPU_CHATS));
  assert.deepStrictEqual(shape(page.win), LISTED);
  return page;
}

/** The header of project `id`'s panel. */
function headerOf(win, id) {
  return panelOf(win, id).querySelector('.history-project-header');
}

/**
 * What project `id`'s panel says of the project's machine: the
 * panel's own word, the header's label, the line under the name (null:
 * none) and the chip that ends the menu, with its tooltip.
 */
function machineOf(win, id) {
  const header = headerOf(win, id);
  const line = header.querySelector(':scope > .history-project-machine');
  const chip = header.querySelector('.history-project-actions').lastElementChild;
  assert.ok(chip.classList.contains('sidebar-item-machine'), 'the menu ends with the machine');
  return [
    panelOf(win, id).dataset.machine,
    header.getAttribute('aria-label'),
    line && line.textContent,
    chip.textContent,
    chip.title,
  ];
}

/** The moves the page asked for from `posted[from]` on: [chat, project, machine]. */
function movesOn(posted, from) {
  return ofType(posted.slice(from), 'setChatProject').map(m => [m.chatId, m.projectId, m.machine]);
}

/**
 * gpu-box's answer, which this daemon relays, to the newest move of
 * chat `chatId` the page asked for: the chatProject that echoes it.
 */
function gpuAnswersMove(win, posted, chatId) {
  const move = ofType(posted, 'setChatProject')
    .filter(m => m.chatId === chatId)
    .pop();
  send(win, {
    type: 'chatProject',
    chatId,
    projectId: move.projectId,
    moveId: move.moveId,
    machine: 'gpu-box',
    forwarded: true,
  });
}

/** The lines "Move to project" of chat `chatId`'s menu lists once pressed. */
function places(win, chatId) {
  const menu = chatHeader(win, chatId).querySelector('.sidebar-item-actions');
  menuToggles(win, menu, 'open');
  click(win, menu.querySelector('.history-chat-move'));
  return Array.from(menu.querySelectorAll('.history-chat-move-target'));
}

/** What those lines say. */
function labels(win, chatId) {
  return places(win, chatId).map(line => line.getAttribute('aria-label'));
}

/** lab, a second registered machine, and its answer to getProjects. */
const LAB = {name: 'lab', status: 'reachable'};
const RUNS = project('l1', 'Runs');
const SWEEPS = project('l2', 'Sweeps');
function labProjects(projects, chatProjects) {
  return {...gpuProjects(projects, chatProjects), machine: 'lab'};
}

/**
 * What chat `chatId`'s panel says of the copy of the chat it stands
 * for: the project it is listed under, the machine the line under
 * its title and its menu name, the places its menu moves the chat to,
 * and the machine and the task that a click on its header opens.
 */
function copyOf(win, posted, chatId) {
  const header = chatHeader(win, chatId);
  const moves = labels(win, chatId);
  const from = posted.length;
  click(win, header);
  const [opened] = ofType(posted.slice(from), 'resumeSession');
  return [
    header.closest('.history-project').dataset.projectId,
    header.querySelector(':scope > .sidebar-item-sub').dataset.machineName,
    header.querySelector('.history-chat-machine').textContent,
    moves,
    opened.machine,
    opened.taskId,
  ];
}

test('the projects of a registered machine are listed with this machine\u2019s, each under its machine\u2019s name: its chats are asked of that machine, the Machine filter lists the projects of the machine it shows, and its header starts a chat there', () => {
  const {win, posted} = openList([PAPER, SITE], CHAT_PROJECTS, STREAM);
  send(win, {type: 'machines', machines: MACHINES});
  // The first page of the list names the registered machines: each is
  // asked for its projects.  Until gpu-box answers, its chats are
  // listed as the chats of no project.
  let from = posted.length;
  sendStream(win, posted, ALL, REGISTERED);
  assert.deepStrictEqual(plain(ofType(posted.slice(from), 'getProjects')), [
    {type: 'getProjects', machine: 'gpu-box'},
  ]);
  assert.deepStrictEqual(shape(win), [
    'sep:Pinned',
    'project:p2',
    'sep:Projects',
    'project:p1',
    'sep:Today',
    'chat:r1[task 31]',
    'chat:c4[task 14]',
    'chat:r2[task 32]',
    'chat:r3[task 33]',
  ]);
  send(win, gpuProjects([TRAIN, DATA], GPU_CHATS));
  assert.deepStrictEqual(shape(win), LISTED);

  // A project of gpu-box says so under its name, in the label of its
  // header and at the end of its menu; one of this machine names its
  // machine in the menu alone, as a chat does.
  assert.deepStrictEqual(machineOf(win, 'g1'), [
    'gpu-box',
    'New chat in project Training on gpu-box',
    'gpu-box',
    'gpu-box',
    'On machine gpu-box',
  ]);
  assert.deepStrictEqual(machineOf(win, 'p1'), [
    '',
    'New chat in project Paper',
    null,
    'laptop',
    'On this machine',
  ]);
  // The line follows the name: main.css puts it under it.
  assert.deepStrictEqual(
    Array.from(headerOf(win, 'g1').children, c => c.className.split(' ').pop()),
    [
      'history-project-icon',
      'history-project-title',
      'history-project-machine',
      'history-project-collapse',
      'history-project-more',
      'history-project-actions',
    ],
  );

  // Unfolded, the panel asks gpu-box for the project's chats.
  from = posted.length;
  press(win, 'g1', 'history-project-collapse');
  assert.deepStrictEqual(projectRequests(posted, from), [
    {
      type: 'getHistory',
      project: 'g1',
      machine: 'gpu-box',
      workDir: '',
      scope: '',
      offset: 0,
      limit: PAGE,
      generation: 1,
    },
  ]);
  sendProjectPage(win, posted, 'g1', TRAIN_ROWS);
  const training = 'project:g1{chat:r1[task 31] chat:r4[task 34]}';
  const unfolded = LISTED.map(line => (line === 'project:g1' ? training : line));
  assert.deepStrictEqual(shape(win), unfolded);
  // gpu-box cannot be asked right now: the panel keeps its rows.
  send(win, {
    type: 'history',
    project: 'g1',
    offset: 0,
    limit: PAGE,
    generation: projectGeneration(posted, 'g1', 0, PAGE),
    sessions: [],
    error: 'gpu-box is unreachable',
  });
  assert.deepStrictEqual(shape(win), unfolded);

  // The Machine filter lists the chats of one machine, and with them
  // the projects of that machine alone.
  selectFilter(win, 'hf-machine', 'gpu-box');
  sendStream(win, posted, GPU_ROWS, REGISTERED);
  assert.deepStrictEqual(shape(win), [
    'sep:Pinned',
    'project:g2',
    'sep:Projects',
    training,
    'sep:Today',
    'chat:r2[task 32]',
  ]);
  selectFilter(win, 'hf-machine', '__local__');
  sendStream(win, posted, STREAM, REGISTERED);
  assert.deepStrictEqual(shape(win), [
    'sep:Pinned',
    'project:p2',
    'sep:Projects',
    'project:p1',
    'sep:Today',
    'chat:c4[task 14]',
  ]);
  selectFilter(win, 'hf-machine', '');
  sendStream(win, posted, ALL, REGISTERED);
  assert.deepStrictEqual(shape(win), unfolded);

  // A click on the header of a project of gpu-box starts a chat in the
  // project, on gpu-box: the strip offers that machine's projects, the
  // list marks the project, and the chat's first task tells gpu-box
  // which project the chat is in.
  click(win, headerOf(win, 'g2'));
  assert.strictEqual(byId(win, 'chat-machine').value, 'gpu-box');
  const strip = byId(win, 'chat-project');
  assert.deepStrictEqual(
    Array.from(strip.options, o => [o.value, o.textContent]),
    [
      ['', 'Default'],
      ['g1', 'Training'],
      ['g2', 'Datasets'],
    ],
  );
  assert.strictEqual(strip.value, 'g2');
  assert.deepStrictEqual(
    ['p1', 'p2', 'g1', 'g2'].filter(id =>
      panelOf(win, id).classList.contains('history-active-project'),
    ),
    ['g2'],
  );
  const sent = submitPrompt(win, posted, 'train it');
  assert.deepStrictEqual([sent.machine, sent.projectId], ['gpu-box', 'g2']);
});

test('a chat of a registered machine is dragged among that machine\u2019s projects and out of them, and its menu moves it there too: the daemon is told which machine, and no panel takes a chat of another machine', () => {
  const {win, posted} = openMachineList();
  const bar = win.document.querySelector('.history-drop-bar');
  /** The projects, of all four, whose panel shows that it takes the chat dragged with `carried`. */
  const takers = carried =>
    ['g1', 'g2', 'p1', 'p2'].filter(id => {
      const allowed = drag(win, headerOf(win, id), 'dragover', carried).defaultPrevented;
      assert.deepStrictEqual(dropTargets(win), allowed ? [panelOf(win, id)] : [], id);
      return allowed;
    });

  // r2, a chat of gpu-box in no project: the panels of gpu-box's
  // projects take it, those of this machine's do not, and a drop on
  // one of them moves nothing.
  let from = posted.length;
  let carried = startDrag(win, 'r2');
  assert.ok(bar.hidden, 'r2 is in no project');
  assert.deepStrictEqual(takers(carried), ['g1', 'g2']);
  assert.ok(!drag(win, panelOf(win, 'p1'), 'drop', carried).defaultPrevented);
  assert.deepStrictEqual(movesOn(posted, from), []);
  // A chat of this machine: the other way round.
  carried = startDrag(win, 'c4');
  assert.deepStrictEqual(takers(carried), ['p1', 'p2']);
  drag(win, chatHeader(win, 'c4'), 'dragend', carried);

  // Dropped on Training, r2 moves there: gpu-box is told.
  assert.ok(drag(win, panelOf(win, 'g1'), 'drop', startDrag(win, 'r2')).defaultPrevented);
  assert.deepStrictEqual(movesOn(posted, from), [['r2', 'g1', 'gpu-box']]);
  assert.deepStrictEqual(
    shape(win),
    LISTED.filter(line => line !== 'chat:r2[task 32]'),
  );
  gpuAnswersMove(win, posted, 'r2');
  // Out again: the bar under the list takes a chat out of its project.
  press(win, 'g1', 'history-project-collapse');
  sendProjectPage(win, posted, 'g1', [GPU_ROWS[0], GPU_ROWS[1]]);
  from = posted.length;
  carried = startDrag(win, 'r2');
  assert.ok(!bar.hidden);
  assert.ok(drag(win, bar, 'dragover', carried).defaultPrevented);
  drag(win, bar, 'drop', carried);
  assert.deepStrictEqual(movesOn(posted, from), [['r2', '', 'gpu-box']]);
  const unfolded = LISTED.map(line => (line === 'project:g1' ? 'project:g1{chat:r1[task 31]}' : line));
  assert.deepStrictEqual(shape(win), unfolded);
  gpuAnswersMove(win, posted, 'r2');

  // "Move to project" of a chat's menu lists the projects of the
  // chat's machine but the one the chat is in, and the way out of it.
  assert.deepStrictEqual(labels(win, 'r1'), ['Move to Datasets', 'Remove from project']);
  assert.deepStrictEqual(labels(win, 'c4'), ['Move to Paper', 'Move to Site']);
  assert.deepStrictEqual(labels(win, 'r2'), ['Move to Training', 'Move to Datasets']);
  // A line moves the chat: a move on this machine names no machine.
  from = posted.length;
  click(win, places(win, 'c4')[0]);
  click(win, places(win, 'r2')[1]);
  assert.deepStrictEqual(movesOn(posted, from), [
    ['c4', 'p1', undefined],
    ['r2', 'g2', 'gpu-box'],
  ]);
  assert.deepStrictEqual(
    shape(win),
    unfolded.filter(line => !line.startsWith('chat:') && line !== 'sep:Today'),
  );

  // gpu-box refuses the move (Datasets was deleted there meanwhile): a
  // notification says why, and gpu-box, not this machine, is asked
  // what its projects are now.  Its answer lists the chat where it is.
  from = posted.length;
  send(win, {
    type: 'error',
    code: 'chat_project_refused',
    chatId: 'r2',
    moveId: ofType(posted, 'setChatProject').pop().moveId,
    text: 'This project no longer exists.',
    machine: 'gpu-box',
    forwarded: true,
  });
  assert.deepStrictEqual(
    Array.from(
      win.document.querySelectorAll('.kiss-notification-error .kiss-notification-message'),
      el => el.textContent,
    ),
    ['The chat was not moved: This project no longer exists.'],
  );
  assert.deepStrictEqual(plain(ofType(posted.slice(from), 'getProjects')), [
    {type: 'getProjects', machine: 'gpu-box'},
  ]);
  send(win, gpuProjects([TRAIN], {r1: 'g1'}));
  const settled = [
    'sep:Pinned',
    'project:p2',
    'sep:Projects',
    'project:g1{chat:r1[task 31]}',
    'project:p1',
    'sep:Today',
    'chat:r2[task 32]',
    'chat:r3[task 33]',
  ];
  assert.deepStrictEqual(shape(win), settled);

  // A project deleted on gpu-box under a drag: the list is not built
  // again under a dragged chat, so the project's panel is still there
  // to take the drop.  gpu-box is told all the same, and the list,
  // built again once the drag is over, has neither the panel nor the
  // chat in a project.  The rows that the panel, unfolded, asked for
  // come to a project that is listed no longer: nothing shows them.
  send(win, gpuProjects([TRAIN, DATA], {r1: 'g1'}));
  press(win, 'g2', 'history-project-collapse');
  carried = startDrag(win, 'r2');
  send(win, gpuProjects([TRAIN], {r1: 'g1'}));
  sendProjectPage(win, posted, 'g2', [GPU_ROWS[2]]);
  from = posted.length;
  assert.ok(drag(win, panelOf(win, 'g2'), 'drop', carried).defaultPrevented);
  assert.deepStrictEqual(movesOn(posted, from), [['r2', 'g2', 'gpu-box']]);
  assert.deepStrictEqual(shape(win), settled);
});

test('a finger moves a chat of a registered machine as the mouse does: only the panels of that machine\u2019s projects show the drop', () => {
  const timers = [];
  const {win, posted} = openMachineList({beforeScripts: w => captureTimers(w, timers)});
  const title = chatHeader(win, 'r2').querySelector('.history-chat-title');
  const armed = timers.length;
  fingerOn(win, title, 30, 60);
  assert.ok(holdFinger(win, timers, armed));
  touch(win, title, 'touchmove', 40, 300, headerOf(win, 'p1'));
  assert.deepStrictEqual(dropTargets(win), []);
  touch(win, title, 'touchmove', 40, 200, headerOf(win, 'g1'));
  assert.deepStrictEqual(dropTargets(win), [panelOf(win, 'g1')]);
  const from = posted.length;
  assert.ok(touch(win, title, 'touchend', 40, 200, headerOf(win, 'g1')).defaultPrevented);
  assert.deepStrictEqual(movesOn(posted, from), [['r2', 'g1', 'gpu-box']]);
});

test('what a registered machine says of its projects replaces that machine\u2019s alone: an answer that failed or changed nothing repaints nothing, a project both machines list is this machine\u2019s, and a machine registered no longer takes its projects with it', () => {
  const {win, posted} = openMachineList();
  press(win, 'g1', 'history-project-collapse');
  sendProjectPage(win, posted, 'g1', [GPU_ROWS[0]]);
  const unfolded = LISTED.map(line => (line === 'project:g1' ? 'project:g1{chat:r1[task 31]}' : line));
  assert.deepStrictEqual(shape(win), unfolded);

  // gpu-box could not be asked, or says what the page holds already
  // (in whatever order): the list stays as it is and no project's
  // chats are asked for again.
  let from = posted.length;
  send(win, {type: 'projects', machine: 'gpu-box', forwarded: true, error: 'gpu-box is unreachable'});
  send(win, gpuProjects([TRAIN, DATA], {r4: 'g1', r3: 'g2', r1: 'g1'}));
  assert.deepStrictEqual(shape(win), unfolded);
  assert.deepStrictEqual(posted.slice(from), []);
  // A project renamed on gpu-box: its panel says so, and the chats of
  // the unfolded project are asked of gpu-box again.
  send(win, gpuProjects([Object.assign({}, TRAIN, {name: 'Runs'}), DATA], GPU_CHATS));
  assert.strictEqual(
    panelOf(win, 'g1').querySelector('.history-project-title').textContent,
    'Runs',
  );
  assert.deepStrictEqual(
    projectRequests(posted, from).map(m => [m.project, m.machine]),
    [['g1', 'gpu-box']],
  );
  sendProjectPage(win, posted, 'g1', [GPU_ROWS[0]]);

  // This daemon's list (Site was deleted here) leaves gpu-box's
  // projects and the chats in them where they are.
  send(win, {type: 'projects', projects: [PAPER]});
  assert.deepStrictEqual(shape(win), [
    'sep:Pinned',
    'project:g2',
    'sep:Projects',
    'project:g1{chat:r1[task 31]}',
    'project:p1',
    'sep:Today',
    'chat:c4[task 14]',
    'chat:r2[task 32]',
    'chat:c3[task 13]',
  ]);

  // An id both machines list (a history.db copied from one to the
  // other) is this machine's project: gpu-box's copy is not listed,
  // so r1, which gpu-box has in it, is in no project.  What gpu-box
  // says of c1, which this machine has in Paper, changes nothing:
  // Paper stays ahead of Training, whose newest chat is r3 now.
  send(win, gpuProjects([project('p1', 'Copy'), TRAIN], {r1: 'p1', r3: 'g1', c1: 'g1'}));
  sendProjectPage(win, posted, 'g1', [GPU_ROWS[2]]);
  assert.deepStrictEqual(shape(win), [
    'sep:Projects',
    'project:p1',
    'project:g1{chat:r3[task 33]}',
    'sep:Today',
    'chat:r1[task 31]',
    'chat:c4[task 14]',
    'chat:r2[task 32]',
    'chat:c3[task 13]',
  ]);
  assert.deepStrictEqual(
    [panelOf(win, 'p1').dataset.machine, panelOf(win, 'p1').querySelector('.history-project-title').textContent],
    ['', 'Paper'],
  );

  // gpu-box is registered no longer: the first page of the list names
  // no machine, nothing is asked of gpu-box, and its projects go.
  from = posted.length;
  sendStream(win, posted, ALL, {machines: []});
  assert.deepStrictEqual(ofType(posted.slice(from), 'getProjects'), []);
  const gone = [
    'sep:Projects',
    'project:p1',
    'sep:Today',
    'chat:r1[task 31]',
    'chat:c4[task 14]',
    'chat:r2[task 32]',
    'chat:r3[task 33]',
    'chat:c3[task 13]',
  ];
  assert.deepStrictEqual(shape(win), gone);
  // What gpu-box said on its way out brings nothing back: neither its
  // list nor its word on a chat.
  send(win, gpuProjects([TRAIN, DATA], GPU_CHATS));
  send(win, {type: 'chatProject', chatId: 'r2', projectId: 'g1', machine: 'gpu-box', forwarded: true});
  assert.deepStrictEqual(shape(win), gone);
});

test('a chat that this machine holds too is this machine\u2019s chat: it is listed where this machine has it, with the tasks of gpu-box\u2019s copy, and each machine\u2019s word on the chat is about its own copy', () => {
  // r1, which gpu-box has in Training, is on this machine too (a
  // history.db copied from one to the other): task 30 ran here, and
  // this machine has the chat in no project.
  const HERE = groupedSession('r1', 30, T - 12);
  const BOTH = ALL.concat(HERE);
  const {win, posted} = openMachineList();
  const bar = win.document.querySelector('.history-drop-bar');
  // While the list holds no task of r1 that ran here, r1 is gpu-box's
  // chat, in Training.
  press(win, 'g1', 'history-project-collapse');
  sendProjectPage(win, posted, 'g1', [GPU_ROWS[0]]);
  assert.strictEqual(shape(win)[4], 'project:g1{chat:r1[task 31]}');
  // A later page of the list brings that task, and an older one of r2:
  // r1's panel leaves Training, with the task it holds, for where
  // this machine has the chat, and Training counts no row of it any
  // more: the list is as the same tasks build it when one page brings
  // them all (below).
  sendStream(win, posted, [HERE, groupedSession('r2', 29, T - 120, {machine: 'gpu-box'})], {
    offset: ALL.length,
  });
  assert.deepStrictEqual(shape(win), [
    'sep:Pinned',
    'project:g2',
    'project:p2',
    'sep:Projects',
    'project:p1',
    'project:g1{No chats yet}',
    'sep:Today',
    'chat:r1[task 31,task 30]',
    'chat:c4[task 14]',
    'chat:r2[task 32,task 29]',
  ]);
  // The list built anew says the same: the chat's panel is this
  // machine's copy, under its day, with the task that ran on gpu-box.
  // Training lists what gpu-box says its chats are but that one, and
  // counts no row of it.
  sendStream(win, posted, BOTH, REGISTERED);
  const here = [
    'sep:Pinned',
    'project:g2',
    'project:p2',
    'sep:Projects',
    'project:p1',
    'project:g1{No chats yet}',
    'sep:Today',
    'chat:r1[task 31,task 30]',
    'chat:c4[task 14]',
    'chat:r2[task 32]',
  ];
  assert.deepStrictEqual(shape(win), here);
  // The chat's menu and a drag move this machine's copy: among this
  // machine's projects, and there is no project to take it out of.
  assert.deepStrictEqual(labels(win, 'r1'), ['Move to Paper', 'Move to Site']);
  let from = posted.length;
  const carried = startDrag(win, 'r1');
  assert.ok(bar.hidden, 'this machine has r1 in no project');
  assert.ok(!drag(win, headerOf(win, 'g2'), 'dragover', carried).defaultPrevented);
  assert.ok(drag(win, panelOf(win, 'p1'), 'drop', carried).defaultPrevented);
  assert.deepStrictEqual(movesOn(posted, from), [['r1', 'p1', undefined]]);
  // While this daemon has not answered, gpu-box says that its copy
  // moved to Datasets (another page moved it): that is taken, as the
  // list of gpu-box alone shows below, and this machine's copy stays
  // in Paper, whose folded panel holds the chat.
  send(win, {type: 'chatProject', chatId: 'r1', projectId: 'g2', machine: 'gpu-box', forwarded: true});
  answerMove(win, posted, 'r1', 'p1');
  assert.deepStrictEqual(
    shape(win),
    here.filter(line => !line.startsWith('chat:r1')),
  );

  // The list of gpu-box alone shows gpu-box's copy, where gpu-box has
  // it: in Datasets, which its menu takes it out of, on gpu-box.
  selectFilter(win, 'hf-machine', 'gpu-box');
  sendStream(win, posted, GPU_ROWS, REGISTERED);
  press(win, 'g2', 'history-project-collapse');
  sendProjectPage(win, posted, 'g2', [GPU_ROWS[0], GPU_ROWS[2]]);
  assert.deepStrictEqual(shape(win), [
    'sep:Pinned',
    'project:g2{chat:r1[task 31] chat:r3[task 33]}',
    'sep:Projects',
    'project:g1{No chats yet}',
    'sep:Today',
    'chat:r2[task 32]',
  ]);
  assert.deepStrictEqual(labels(win, 'r1'), ['Move to Training', 'Remove from project']);
  from = posted.length;
  click(win, places(win, 'r1')[1]);
  assert.deepStrictEqual(movesOn(posted, from), [['r1', '', 'gpu-box']]);
  gpuAnswersMove(win, posted, 'r1');
  assert.deepStrictEqual(shape(win), [
    'sep:Pinned',
    'project:g2{chat:r3[task 33]}',
    'sep:Projects',
    'project:g1{No chats yet}',
    'sep:Today',
    'chat:r1[task 31]',
    'chat:r2[task 32]',
  ]);

  // What gpu-box did with its copy left this machine's in Paper.
  // Grouped by chat, the list of every machine shows no panel and has
  // r1 as this machine's chat all the same: its menu moves that copy.
  pressFilterOption(win, 'group', 'Chat');
  selectFilter(win, 'hf-machine', '');
  sendStream(win, posted, BOTH, REGISTERED);
  assert.deepStrictEqual(labels(win, 'r1'), ['Move to Site', 'Remove from project']);
  // There too a later page of the list can say whose a chat is: r2,
  // gpu-box's so far, is this machine's once a task of it that ran
  // here is listed.
  const machineOfChat = id => chatHeader(win, id).querySelector('.history-chat-machine').textContent;
  assert.deepStrictEqual(
    [machineOfChat('r2'), labels(win, 'r2')],
    ['gpu-box', ['Move to Training', 'Move to Datasets']],
  );
  sendStream(win, posted, [groupedSession('r2', 28, T - 130)], {offset: BOTH.length});
  assert.deepStrictEqual(
    [machineOfChat('r2'), labels(win, 'r2')],
    ['laptop', ['Move to Paper', 'Move to Site']],
  );
  // Grouped by project again, the chat is listed in Paper.  Until
  // Paper's page brings the task that ran here, the chat's panel holds
  // the task of gpu-box's copy alone, and it is this machine's copy:
  // its menu and a drag move it among this machine's projects.
  pressFilterOption(win, 'group', 'Project');
  press(win, 'p1', 'history-project-collapse');
  assert.strictEqual(shape(win)[4], 'project:p1{chat:r1[task 31]}');
  assert.deepStrictEqual(labels(win, 'r1'), ['Move to Site', 'Remove from project']);
  from = posted.length;
  const waiting = startDrag(win, 'r1');
  assert.ok(!bar.hidden, 'this machine has r1 in Paper');
  assert.ok(!drag(win, headerOf(win, 'g2'), 'dragover', waiting).defaultPrevented);
  assert.ok(drag(win, panelOf(win, 'p2'), 'drop', waiting).defaultPrevented);
  assert.deepStrictEqual(movesOn(posted, from), [['r1', 'p2', undefined]]);
  // Site, unfolded, lists the chat with both tasks.
  answerMove(win, posted, 'r1', 'p2');
  press(win, 'p2', 'history-project-collapse');
  sendProjectPage(win, posted, 'p2', [HERE, STREAM[2]]);
  assert.strictEqual(shape(win)[1], 'project:p2{chat:r1[task 31,task 30] chat:c3[task 13]}');
});

test('a chat that two registered machines hold, and this one does not, is the chat of the machine its newest task ran on, whatever the order the list has its tasks in and whichever page brings them', () => {
  // r1 is on gpu-box, in Training, and on lab, in Runs.  gpu-box's
  // task of it still runs, so the list has it first (a daemon lists
  // the running tasks before the others); lab's is the newer one, and
  // a task of gpu-box's copy that has no launch time the oldest.
  const OLD = groupedSession('r1', 31, T - 600, {machine: 'gpu-box', is_running: true});
  const NEW = groupedSession('r1', 32, T - 20, {machine: 'lab'});
  const first = [OLD, groupedSession('r1', 30, undefined, {machine: 'gpu-box'})];
  const {win, posted} = openList([], {}, first);
  send(win, {type: 'machines', machines: MACHINES.concat(LAB)});
  sendStream(win, posted, first, {machines: ['gpu-box', 'lab']});
  send(win, gpuProjects([TRAIN, DATA], {r1: 'g1'}));
  send(win, labProjects([RUNS, SWEEPS], {r1: 'l1'}));
  // While the list holds gpu-box's tasks of r1 alone, the chat is
  // gpu-box's, in Training.  Runs has lab's task on its page: it
  // waits there for the list to say whose the chat is.
  press(win, 'g1', 'history-project-collapse');
  sendProjectPage(win, posted, 'g1', first);
  press(win, 'l1', 'history-project-collapse');
  sendProjectPage(win, posted, 'l1', [NEW]);
  assert.deepStrictEqual(shape(win), [
    'sep:Running',
    'project:g1{chat:r1[task 31,task 30]}',
    'sep:Pinned',
    'project:g2',
    'sep:Projects',
    'project:l1{No chats yet}',
    'project:l2',
  ]);
  // A later page of the list brings lab's task, the newest: the chat
  // is lab's.  Runs lists it, with gpu-box's tasks, and counts the task
  // that runs; its header opens lab's copy, and its menu and a drag
  // move that copy, among lab's projects.
  sendStream(win, posted, [NEW], {offset: first.length});
  assert.deepStrictEqual(shape(win), [
    'sep:Running',
    'project:l1{chat:r1[task 32,task 31,task 30]}',
    'sep:Pinned',
    'project:g2',
    'sep:Projects',
    'project:g1{No chats yet}',
    'project:l2',
  ]);
  assert.deepStrictEqual(copyOf(win, posted, 'r1'), [
    'l1',
    'lab',
    'lab',
    ['Move to Sweeps', 'Remove from project'],
    'lab',
    32,
  ]);
  const carried = startDrag(win, 'r1');
  assert.ok(!drag(win, panelOf(win, 'g2'), 'dragover', carried).defaultPrevented);
  assert.ok(drag(win, panelOf(win, 'l2'), 'dragover', carried).defaultPrevented);
  const from = posted.length;
  drag(win, win.document.querySelector('.history-drop-bar'), 'drop', carried);
  assert.deepStrictEqual(movesOn(posted, from), [['r1', '', 'lab']]);
});

test('a chat copied from one registered machine to another, whose tasks were launched at once, is the chat of the machine the list has first: its project, its header, the task it opens and its moves are that machine\u2019s', () => {
  // r1 is on gpu-box, in Training, and on lab, in Runs: a history.db
  // copied from one to the other, so each has the chat's task as
  // launched when the other's was, or with no launch time at all.
  for (const [launched, owner, home, task, moves] of [
    [T - 20, 'gpu-box', 'g1', 31, 'Move to Datasets'],
    [T - 20, 'lab', 'l1', 32, 'Move to Sweeps'],
    [undefined, 'gpu-box', 'g1', 31, 'Move to Datasets'],
  ]) {
    const GPU = groupedSession('r1', 31, launched, {machine: 'gpu-box'});
    const COPY = groupedSession('r1', 32, launched, {machine: 'lab'});
    const tasks = owner === 'lab' ? [COPY, GPU] : [GPU, COPY];
    const {win, posted} = openList([], {}, tasks);
    send(win, {type: 'machines', machines: MACHINES.concat(LAB)});
    sendStream(win, posted, tasks, {machines: ['gpu-box', 'lab']});
    send(win, gpuProjects([TRAIN, DATA], {r1: 'g1'}));
    send(win, labProjects([RUNS, SWEEPS], {r1: 'l1'}));
    // Both projects are unfolded: the page of the chat's project
    // brings the task of the copy the panel stands for after the
    // list brought the other's.
    press(win, 'g1', 'history-project-collapse');
    sendProjectPage(win, posted, 'g1', [GPU]);
    press(win, 'l1', 'history-project-collapse');
    sendProjectPage(win, posted, 'l1', [COPY]);
    assert.deepStrictEqual(
      copyOf(win, posted, 'r1'),
      [home, owner, owner, [moves, 'Remove from project'], owner, task],
      'the tasks of ' + owner + ' first, launched at ' + launched,
    );
    const from = posted.length;
    click(win, places(win, 'r1').pop());
    assert.deepStrictEqual(movesOn(posted, from), [['r1', '', owner]]);
  }
});

/** The buttons of a chat's menu that are the chat owner's, by class. */
const OWNERS = ['favorite', 'pin', 'rename', 'move']
  .map(name => 'history-chat-' + name)
  .concat('sidebar-item-delete');

/**
 * What the user may do with chat `chatId`, as its panel says, and
 * which of the owner's buttons its menu holds once it is open.
 */
function ownerButtons(win, chatId) {
  const header = chatHeader(win, chatId);
  const menu = header.querySelector('.sidebar-item-actions');
  menuToggles(win, menu, 'open');
  return [
    header.parentElement.dataset.access,
    OWNERS.filter(cls => menu.querySelector(':scope > .' + cls)),
  ];
}

test('a chat that is the user\u2019s on one registered machine and another user\u2019s on the other has the buttons of the copy its panel stands for, whichever copy\u2019s task the list has first', () => {
  // r1 is on gpu-box and on lab, in no project.  gpu-box's task of it
  // still runs, so the list has it first; lab's is the newer one, so
  // the chat is lab's: its menu holds the owner's buttons where lab
  // says the chat is the user's, and none where lab says another
  // user shared it, whatever gpu-box says of its copy.
  for (const [gpu, lab, buttons] of [
    ['read', 'owner', OWNERS],
    ['owner', 'read', []],
  ]) {
    const GPU = groupedSession('r1', 31, T - 600, {
      machine: 'gpu-box',
      is_running: true,
      access: gpu,
    });
    const COPY = groupedSession('r1', 32, T - 20, {machine: 'lab', access: lab});
    const {win, posted} = openList([], {}, [GPU, COPY]);
    send(win, {type: 'machines', machines: MACHINES.concat(LAB)});
    sendStream(win, posted, [GPU, COPY], {machines: ['gpu-box', 'lab']});
    send(win, gpuProjects([TRAIN, DATA], {}));
    send(win, labProjects([RUNS, SWEEPS], {}));
    assert.deepStrictEqual(ownerButtons(win, 'r1'), [lab, buttons], 'lab: ' + lab);
    const header = chatHeader(win, 'r1');
    const from = posted.length;
    if (lab === 'owner') {
      // The star and the moves are lab's.
      click(win, header.querySelector('.history-chat-favorite'));
      assert.deepStrictEqual(labels(win, 'r1'), ['Move to Runs', 'Move to Sweeps']);
    }
    assert.deepStrictEqual(
      ofType(posted.slice(from), 'setChatFavorite').map(m => [m.chatId, m.machine]),
      lab === 'owner' ? [['r1', 'lab']] : [],
    );
    // A double click on the title retypes the summary of a chat of
    // the user's own alone.
    header
      .querySelector('.history-chat-title')
      .dispatchEvent(new win.MouseEvent('dblclick', {bubbles: true}));
    assert.strictEqual(
      !!header.querySelector('.history-chat-title-input'),
      lab === 'owner',
      'lab: ' + lab,
    );
  }

  // lab has the chat, the user's own there, in Runs; gpu-box's copy
  // is one another user shared.  While the page of Runs is on its way
  // the panel holds gpu-box's task alone and its header follows that
  // task: no button of an owner.  With the page, the header is that
  // of lab's copy, although the panel was built for gpu-box's task.
  const GPU = groupedSession('r1', 31, T - 600, {machine: 'gpu-box', access: 'read'});
  const COPY = groupedSession('r1', 32, T - 20, {machine: 'lab', access: 'owner'});
  const {win, posted} = openList([], {}, [COPY, GPU]);
  send(win, {type: 'machines', machines: MACHINES.concat(LAB)});
  sendStream(win, posted, [COPY, GPU], {machines: ['gpu-box', 'lab']});
  send(win, gpuProjects([TRAIN, DATA], {}));
  send(win, labProjects([RUNS, SWEEPS], {r1: 'l1'}));
  const runs = () => shape(win).find(line => line.startsWith('project:l1'));
  press(win, 'l1', 'history-project-collapse');
  assert.strictEqual(runs(), 'project:l1{chat:r1[task 31]}');
  assert.deepStrictEqual(ownerButtons(win, 'r1'), ['read', []]);
  sendProjectPage(win, posted, 'l1', [COPY]);
  assert.strictEqual(runs(), 'project:l1{chat:r1[task 32,task 31]}');
  assert.deepStrictEqual(ownerButtons(win, 'r1'), ['owner', OWNERS]);
  assert.deepStrictEqual(copyOf(win, posted, 'r1'), [
    'l1',
    'lab',
    'lab',
    ['Move to Sweeps', 'Remove from project'],
    'lab',
    32,
  ]);
  const carried = startDrag(win, 'r1');
  assert.ok(drag(win, panelOf(win, 'l2'), 'dragover', carried).defaultPrevented);
  drag(win, chatHeader(win, 'r1'), 'dragend', carried);
});

report('historyMachineProjects');
