// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// End-to-end (jsdom) tests of Projects outside the Chats list for the
// projects of a registered machine (media/projects.js, media/main.js
// "Projects"): a project lives on one machine, the daemon whose
// history.db holds it, and the page reaches a registered machine's
// through this daemon (`machine` on a command, `machine` and
// `forwarded` on its answer).
//
// * "New project" is for the machine the top strip's drop-down shows:
//   its panel names that machine, shows that machine's settings as the
//   defaults, lists that machine's models and folders, and Save
//   creates the project there; the panel follows the drop-down, a
//   create that is out stays with the machine it was sent to;
// * the panel of a project is of the project's machine: its pin, its
//   save and its delete go there;
// * in the stacked layout the Projects page stands in the chat's place
//   and the strip keeps the chat's machine;
// * a chat of a registered machine is offered that machine's projects
//   in the strip, runs under their settings and moves among them and
//   out of them;
// * while the Chats list is shut the page asks the registered machines
//   for their projects itself: when a machine comes within reach, at
//   task news and when the connection is back.
//
// historyMachineProjects.test.js covers the same projects in the Chats
// list; projectsPage.test.js and projectsPageNewProject.test.js cover
// the projects of this machine.

'use strict';

const assert = require('assert');
const {
  makePage,
  send,
  click,
  byId,
  lastMsg,
  ofType,
  pickMachine,
  stripLabel,
} = require('./simplify2_harness');
const {makeRunner} = require('./ui_antipattern_harness');
const {currentDir, submitPrompt: submit} = require('./workdir_helpers');
const {MACHINES} = require('./settings_helpers');
const {sendStream} = require('./historyProjects_helpers');
const {
  windows,
  CONFIG,
  MODELS,
  project,
  SOURCE_URLS,
  openPage,
  projectsTabs,
  openProjects,
  newPanel,
  panelOf,
  press,
  fill,
  pickOption,
  optionLabels,
  boxes,
  plain,
  CHOOSE_ROW,
  NEW_FOLDER_ROW,
  modelButton,
  folderButton,
  modelListLines,
  listRows,
  rowName,
  pressRow,
  listOpenUnder,
} = require('./projectsPage_helpers');

const {test, report} = makeRunner({windows});

// gpu-box's settings, where they differ from this machine's (CONFIG),
// and its models.
const GPU_CONFIG = Object.assign({}, CONFIG, {
  work_dir: '/gpu/ws',
  recent_work_dirs: [
    {path: '/gpu/ws', ts: 2},
    {path: '/gpu/old', ts: 1},
  ],
  max_budget: 7,
  use_memory: true,
});
const GPU_MODELS = [
  {name: 'gpu-model', inp: 1, out: 2, uses: 3, last: 5, vendor: 'openai'},
  {name: 'gpu-other', inp: 1, out: 2, uses: 0, last: 0, vendor: 'openai'},
];

// What a panel shows of the settings of this machine, of gpu-box, and
// of a machine that has sent none yet.
const LAPTOP = {budget: '25', model: 'base', folder: '/work/ws', memory: false, key: 'sk-product'};
const GPU = {budget: '7', model: 'gpu-model', folder: '/gpu/ws', memory: true, key: 'sk-gpu'};
const BLANK = {budget: '', model: '', folder: '', memory: false, key: ''};

/** gpu-box's answers to the page's getConfig and getModels. */
function sendGpuSettings(win) {
  send(win, {
    type: 'configData',
    machine: 'gpu-box',
    forwarded: true,
    config: GPU_CONFIG,
    apiKeys: {ANTHROPIC_API_KEY: 'sk-gpu'},
  });
  send(win, {
    type: 'models',
    machine: 'gpu-box',
    forwarded: true,
    models: GPU_MODELS,
    selected: 'gpu-model',
  });
}

/** gpu-box's `projects` event, as this daemon passes it on. */
function sendGpuProjects(win, projects, chatProjects) {
  send(win, {
    type: 'projects',
    machine: 'gpu-box',
    forwarded: true,
    projects,
    chatProjects,
  });
}

/**
 * The machine `panel` is of (`line`: as its line over the name reads,
 * null while the line is hidden) and what it shows of the settings.
 */
function shows(panel) {
  const line = panel.querySelector('.project-machine');
  return {
    machine: panel.dataset.machine,
    line: line.hidden ? null : line.textContent,
    budget: panel.querySelector('.project-max-budget').value,
    model: modelButton(panel).dataset.value,
    folder: folderButton(panel).dataset.value,
    memory: boxes(panel).use_memory,
    key: panel.querySelector('input[data-key="ANTHROPIC_API_KEY"]').value,
  };
}

/** The commands of type `type` the page has sent, as plain objects. */
function sent(posted, type) {
  return plain(ofType(posted, type));
}

test('"New project" is for the machine the top strip shows: its panel names that machine, shows that machine\u2019s settings and lists as the defaults, and Save creates the project there', () => {
  const {win, posted} = openPage(['projects.js'], true);
  send(win, {type: 'models', models: MODELS, selected: 'base'});
  let host = openProjects(win);
  click(win, host.querySelector('.projects-new-btn'));
  let panel = newPanel(host);
  // A page with one machine has none to tell apart: the panel names
  // none.  Beside a registered machine it names this one, as the
  // strip's drop-down does: by its name once the daemon has told it.
  assert.deepStrictEqual(shows(panel), {machine: '', line: null, ...LAPTOP});
  send(win, {
    type: 'machines',
    machines: [{name: '', status: 'reachable', local: true}, MACHINES[1]],
  });
  assert.deepStrictEqual(shows(panel), {machine: '', line: 'this machine', ...LAPTOP});
  send(win, {type: 'machines', machines: MACHINES});
  assert.deepStrictEqual(shows(panel), {machine: '', line: 'laptop', ...LAPTOP});
  assert.deepStrictEqual(sent(posted, 'getConfig'), [], 'no panel of gpu-box yet');

  // The user moves the strip's drop-down: the panel is gpu-box's, and
  // blank until gpu-box has sent its settings, which are asked for once.
  pickMachine(win, 'gpu-box');
  assert.deepStrictEqual(shows(panel), {machine: 'gpu-box', line: 'gpu-box', ...BLANK});
  assert.deepStrictEqual(sent(posted, 'getConfig'), [
    {type: 'getConfig', machine: 'gpu-box'},
  ]);
  assert.ok(
    sent(posted, 'getModels').some(m => m.machine === 'gpu-box'),
    'and so are its models',
  );
  sendGpuSettings(win);
  assert.deepStrictEqual(shows(panel), {machine: 'gpu-box', line: 'gpu-box', ...GPU});
  assert.strictEqual(sent(posted, 'getConfig').length, 1, 'a repaint asks nothing');
  // gpu-box's default folder and budget are what it said last,
  // whichever answer said it: its answer about its folders (another
  // surface moved them), one that names no budget, its settings again.
  const dirs = {
    type: 'machineWorkDirs',
    machine: 'gpu-box',
    recentWorkDirs: GPU_CONFIG.recent_work_dirs,
  };
  send(win, {...dirs, workDir: '/gpu/old', maxBudget: 13});
  assert.deepStrictEqual(shows(panel), {
    machine: 'gpu-box',
    line: 'gpu-box',
    ...GPU,
    folder: '/gpu/old',
    budget: '13',
  });
  send(win, {...dirs, workDir: '/gpu/ws', maxBudget: null});
  assert.deepStrictEqual(shows(panel), {machine: 'gpu-box', line: 'gpu-box', ...GPU, budget: ''});
  sendGpuSettings(win);
  assert.deepStrictEqual(shows(panel), {machine: 'gpu-box', line: 'gpu-box', ...GPU});

  // The lists of the panel are gpu-box's.
  click(win, modelButton(panel));
  assert.ok(listOpenUnder(win, modelButton(panel)));
  assert.deepStrictEqual(modelListLines(win), [
    'Recently Used',
    'gpu-model$1.00 / $2.00',
    'openai',
    'gpu-other$1.00 / $2.00',
  ]);
  pressRow(win, 'gpu-other');
  click(win, folderButton(panel));
  assert.ok(listOpenUnder(win, folderButton(panel)));
  assert.deepStrictEqual(listRows(win).map(rowName), [
    '/gpu/ws',
    '/gpu/old',
    CHOOSE_ROW,
    NEW_FOLDER_ROW,
  ]);
  pressRow(win, '/gpu/old');
  fill(win, panel, '.project-name', 'Training');
  fill(win, panel, '.project-max-budget', '25');
  const picked = {...GPU, budget: '25', model: 'gpu-other', folder: '/gpu/old'};
  assert.deepStrictEqual(shows(panel), {machine: 'gpu-box', line: 'gpu-box', ...picked});

  // The panel follows the drop-down.  A model and a folder picked from
  // gpu-box's lists are none of this machine's: they give way to its
  // own, and to gpu-box's own once the panel is back there.  What the
  // user typed stays.
  pickMachine(win, '');
  assert.deepStrictEqual(shows(panel), {machine: '', line: 'laptop', ...LAPTOP});
  pickMachine(win, 'gpu-box');
  assert.deepStrictEqual(shows(panel), {
    machine: 'gpu-box',
    line: 'gpu-box',
    ...GPU,
    budget: '25',
  });
  assert.strictEqual(panel.querySelector('.project-name').value, 'Training');

  // Save: the project is created on gpu-box, with what the user set
  // over gpu-box's settings, and the answer closes the page.
  press(win, panel, 'project-save');
  const save = sent(posted, 'saveProject')[0];
  assert.deepStrictEqual(save, {
    type: 'saveProject',
    machine: 'gpu-box',
    requestId: save.requestId,
    project: {
      name: 'Training',
      description: '',
      settings: {api_keys: {}, max_budget: 25},
      isPinned: false,
    },
  });
  send(win, {
    type: 'projectSaved',
    id: 'g1',
    requestId: save.requestId,
    machine: 'gpu-box',
    forwarded: true,
  });
  assert.strictEqual(projectsTabs(win).length, 0);
  assert.strictEqual(byId(win, 'chat-machine').value, 'gpu-box');

  // The page opened again asks gpu-box for its settings again and
  // shows the ones it has meanwhile.  A create that is out stays with
  // the machine it was sent to while the user moves the drop-down; one
  // that machine did not make leaves a panel for the machine the strip
  // shows by then, where the next Save creates the project.
  host = openProjects(win);
  assert.strictEqual(sent(posted, 'getConfig').length, 2);
  click(win, host.querySelector('.projects-new-btn'));
  panel = newPanel(host);
  assert.deepStrictEqual(shows(panel), {machine: 'gpu-box', line: 'gpu-box', ...GPU});
  fill(win, panel, '.project-name', 'Eval');
  press(win, panel, 'project-save');
  const refused = sent(posted, 'saveProject')[1];
  assert.strictEqual(refused.machine, 'gpu-box');
  pickMachine(win, '');
  assert.deepStrictEqual(shows(panel), {machine: 'gpu-box', line: 'gpu-box', ...GPU});
  send(win, {
    type: 'projectError',
    id: '',
    requestId: refused.requestId,
    text: 'gpu-box cannot be reached',
    machine: 'gpu-box',
  });
  assert.deepStrictEqual(shows(panel), {machine: '', line: 'laptop', ...LAPTOP});
  assert.strictEqual(
    panel.querySelector('.project-error').textContent,
    'gpu-box cannot be reached',
  );
  assert.strictEqual(panel.querySelector('.project-name').value, 'Eval');
  press(win, panel, 'project-save');
  const local = sent(posted, 'saveProject')[2];
  assert.deepStrictEqual(local, {
    type: 'saveProject',
    requestId: local.requestId,
    project: {name: 'Eval', description: '', settings: {api_keys: {}}, isPinned: false},
  });
});

test('a project\u2019s panel is of its machine: it names it, shows that machine\u2019s settings where the project has none of its own, and its pin, its save and its delete go to that machine', () => {
  const {win, posted} = openPage(['projects.js'], true);
  send(win, {type: 'models', models: MODELS, selected: 'base'});
  send(win, {type: 'machines', machines: MACHINES});
  send(win, {type: 'projects', projects: [project('p1', 'Paper')], chatProjects: {}});
  // The first page of the Chats list, which the split layout shows,
  // names gpu-box: the page asks gpu-box for its projects.
  sendStream(win, posted, [], {machines: ['gpu-box']});
  assert.deepStrictEqual(sent(posted, 'getProjects').slice(-1), [
    {type: 'getProjects', machine: 'gpu-box'},
  ]);
  sendGpuProjects(win, [project('g1', 'Training', {settings: {max_budget: 3}})], {});
  const host = openProjects(win);
  // This machine's projects come first.
  assert.deepStrictEqual(
    Array.from(host.querySelectorAll('.projects-list > .project-panel'), p => [
      p.dataset.projectId,
      p.dataset.machine,
    ]),
    [
      ['p1', ''],
      ['g1', 'gpu-box'],
    ],
  );
  const paper = panelOf(host, 'p1');
  const training = panelOf(host, 'g1');
  assert.deepStrictEqual(shows(paper), {machine: '', line: 'laptop', ...LAPTOP});
  // gpu-box has sent no settings yet: its panel shows the project's own.
  assert.deepStrictEqual(shows(training), {
    machine: 'gpu-box',
    line: 'gpu-box',
    ...BLANK,
    budget: '3',
  });
  assert.deepStrictEqual(sent(posted, 'getConfig'), [
    {type: 'getConfig', machine: 'gpu-box'},
  ]);
  sendGpuSettings(win);
  assert.deepStrictEqual(shows(training), {
    machine: 'gpu-box',
    line: 'gpu-box',
    ...GPU,
    budget: '3',
  });
  assert.deepStrictEqual(shows(paper), {machine: '', line: 'laptop', ...LAPTOP});

  // The pin of each goes to its machine.
  press(win, training, 'project-pin-btn');
  press(win, paper, 'project-pin-btn');
  assert.deepStrictEqual(sent(posted, 'setProjectPinned'), [
    {type: 'setProjectPinned', projectId: 'g1', pinned: true, machine: 'gpu-box'},
    {type: 'setProjectPinned', projectId: 'p1', pinned: true},
  ]);
  // So does a save: the panel stays, with what was saved.
  fill(win, training, '.project-name', 'Training 2');
  press(win, training, 'project-save');
  const save = sent(posted, 'saveProject')[0];
  assert.deepStrictEqual(save, {
    type: 'saveProject',
    machine: 'gpu-box',
    requestId: save.requestId,
    changed: ['name'],
    project: {
      id: 'g1',
      name: 'Training 2',
      description: '',
      settings: {max_budget: 3, api_keys: {}},
    },
  });
  send(win, {
    type: 'projectSaved',
    id: 'g1',
    requestId: save.requestId,
    machine: 'gpu-box',
    forwarded: true,
  });
  assert.strictEqual(projectsTabs(win).length, 1);
  // What gpu-box took is its panel's project until gpu-box lists its
  // projects otherwise: an answer of gpu-box's that is the list the
  // page holds, and the list of another machine, say nothing of it.
  sendGpuProjects(win, [project('g1', 'Training', {settings: {max_budget: 3}})], {});
  send(win, {
    type: 'projects',
    projects: [project('p1', 'Paper', {isPinned: true})],
    chatProjects: {},
  });
  assert.strictEqual(training.querySelector('.project-name').value, 'Training 2');
  fill(win, paper, '.project-name', 'Paper 2');
  press(win, paper, 'project-save');
  const local = sent(posted, 'saveProject')[1];
  assert.ok(!('machine' in local));
  send(win, {type: 'projectSaved', id: 'p1', requestId: local.requestId});
  // And so does a delete, once it is confirmed: the panel leaves when
  // gpu-box lists the project no longer.
  press(win, training, 'project-delete');
  press(win, training, 'project-delete-yes');
  press(win, paper, 'project-delete');
  press(win, paper, 'project-delete-yes');
  assert.deepStrictEqual(sent(posted, 'deleteProject'), [
    {type: 'deleteProject', projectId: 'g1', machine: 'gpu-box'},
    {type: 'deleteProject', projectId: 'p1'},
  ]);
  sendGpuProjects(win, [], {});
  assert.strictEqual(panelOf(host, 'g1'), null);
  assert.strictEqual(
    panelOf(host, 'p1').querySelector('.project-name').value,
    'Paper 2',
    'this machine\u2019s list is as it was, with what this machine took',
  );
});

test('in the stacked layout the Projects page stands in the chat\u2019s place and the strip keeps the chat\u2019s machine; a chat of a registered machine is offered that machine\u2019s projects, runs under their settings and moves among them; with the Chats list shut the page asks the machines for their projects itself', () => {
  const {win, posted} = openPage(['projects.js']);
  send(win, {type: 'daemonStatus', connected: true});
  send(win, {type: 'models', models: MODELS, selected: 'base'});
  // The Chats list is shut and asks for no page, whose reply would ask
  // the machines for their projects: a machine that comes within reach
  // is asked here, once.
  assert.ok(!byId(win, 'sidebar').classList.contains('open'));
  send(win, {type: 'machines', machines: MACHINES});
  assert.deepStrictEqual(sent(posted, 'getProjects'), [
    {type: 'getProjects'},
    {type: 'getProjects', machine: 'gpu-box'},
  ]);
  send(win, {type: 'machines', machines: MACHINES});
  assert.strictEqual(sent(posted, 'getProjects').length, 2, 'the registry is as it was');
  const training = project('g1', 'Training', {
    settings: {
      max_budget: 3,
      default_model: 'gpu-other',
      default_work_dir: '/gpu/train',
    },
  });
  send(win, {type: 'projects', projects: [project('p1', 'Paper')], chatProjects: {}});
  sendGpuProjects(win, [training, project('g2', 'Eval')], {});

  // The strip offers a chat the projects of its machine.
  const select = byId(win, 'chat-project');
  const budget = byId(win, 'meta-max-budget');
  assert.deepStrictEqual(optionLabels(select), ['Default', 'Paper']);
  pickMachine(win, 'gpu-box');
  sendGpuSettings(win);
  assert.deepStrictEqual(optionLabels(select), ['Default', 'Training', 'Eval']);
  assert.strictEqual(select.value, '');
  assert.strictEqual(budget.textContent, '$7.00', 'gpu-box\u2019s budget');
  assert.strictEqual(currentDir(win), '/gpu/ws');
  // A new chat: the page keeps the pick, and shows the project's
  // budget for the chat's next task.
  pickOption(win, select, 'g1');
  assert.strictEqual(lastMsg(posted, 'setChatProject'), null);
  assert.strictEqual(stripLabel(win, 'chat-project'), 'Training');
  assert.strictEqual(budget.textContent, '$3.00', 'the budget of Training');
  // The project's default folder is a path of gpu-box, where gpu-box's
  // daemon puts the chat's tasks whatever folder a submit names: the
  // strip, locked on it, and Task Info name that folder.
  assert.strictEqual(currentDir(win), '/gpu/train');
  assert.ok(byId(win, 'chat-workdir').disabled);
  assert.strictEqual(byId(win, 'meta-workdir').textContent, '/gpu/train');

  // The Projects page takes the chat's place: the strip still shows
  // the chat's machine, whatever repaints it, and New project is for
  // that machine.
  const host = openProjects(win);
  const machines = byId(win, 'chat-machine');
  assert.strictEqual(machines.value, 'gpu-box');
  send(win, {type: 'machines', machines: MACHINES});
  assert.strictEqual(machines.value, 'gpu-box');
  click(win, host.querySelector('.projects-new-btn'));
  const panel = newPanel(host);
  assert.deepStrictEqual(shows(panel), {machine: 'gpu-box', line: 'gpu-box', ...GPU});
  // The drop-down moved there moves the panel, and the chat with it;
  // the page stays.
  pickMachine(win, '');
  assert.strictEqual(machines.value, '');
  assert.deepStrictEqual(shows(panel), {machine: '', line: 'laptop', ...LAPTOP});
  assert.strictEqual(projectsTabs(win).length, 1);
  pickMachine(win, 'gpu-box');
  assert.deepStrictEqual(shows(panel), {machine: 'gpu-box', line: 'gpu-box', ...GPU});
  press(win, panel, 'project-cancel');
  assert.strictEqual(projectsTabs(win).length, 0);
  assert.strictEqual(machines.value, 'gpu-box');
  assert.strictEqual(select.value, 'g1', 'the chat is back, with its pick');

  // The chat's first task goes to gpu-box with the project, under the
  // project's default model, and names the project's folder there.
  const first = submit(win, posted, 'train it');
  assert.deepStrictEqual(
    [first.machine, first.projectId, first.model, first.machineWorkDir, first.workDir],
    ['gpu-box', 'g1', 'gpu-other', '/gpu/train', undefined],
  );
  const tabId = win._testApi.getActiveTabId();
  send(win, {type: 'task_events', events: [], task: 'train it', tabId, chat_id: 'r9'});
  send(win, {
    type: 'chatProject',
    chatId: 'r9',
    projectId: 'g1',
    machine: 'gpu-box',
    forwarded: true,
  });
  const ts = Date.now();
  send(win, {type: 'tool_call', name: 'Bash', command: 'ls', tabId, taskId: 't1', ts});
  send(win, {type: 'tool_result', content: 'run.py', tool_name: 'Bash', tabId, taskId: 't1', ts});
  send(win, {type: 'task_done', tabId});
  assert.strictEqual(select.value, 'g1');
  // The chat's page is exported into the folder of this machine: the
  // project's folder names nothing here.
  click(win, byId(win, 'share-btn'));
  const asking = lastMsg(posted, 'shareChatTasks');
  send(win, {
    type: 'share_tasks',
    tabId: asking.tabId,
    chatId: asking.chatId,
    token: asking.token,
    tasks: [],
    truncated: false,
  });
  assert.strictEqual(lastMsg(posted, 'shareChat').workDir, '/work/ws');

  // A chat gpu-box has: a pick is gpu-box's to store.  A move it
  // refuses puts the chat back where it was at once, and has the page
  // ask gpu-box, and not this daemon, where its chats are: the chat
  // stays there when gpu-box cannot be asked.
  pickOption(win, select, 'g2');
  const move = plain(lastMsg(posted, 'setChatProject'));
  assert.deepStrictEqual(move, {
    type: 'setChatProject',
    chatId: 'r9',
    projectId: 'g2',
    moveId: move.moveId,
    machine: 'gpu-box',
  });
  let asked = sent(posted, 'getProjects').length;
  send(win, {
    type: 'error',
    code: 'chat_project_refused',
    chatId: 'r9',
    moveId: move.moveId,
    machine: 'gpu-box',
    text: 'This project no longer exists.',
  });
  assert.deepStrictEqual(sent(posted, 'getProjects').slice(asked), [
    {type: 'getProjects', machine: 'gpu-box'},
  ]);
  assert.strictEqual(select.value, 'g1');
  send(win, {
    type: 'projects',
    machine: 'gpu-box',
    forwarded: true,
    error: 'gpu-box is unreachable',
  });
  assert.strictEqual(select.value, 'g1');
  sendGpuProjects(win, [training], {r9: 'g1'});
  assert.deepStrictEqual(optionLabels(select), ['Default', 'Training']);
  assert.strictEqual(select.value, 'g1');
  // Out of its project, the chat runs under gpu-box's settings again.
  pickOption(win, select, '');
  const out = plain(lastMsg(posted, 'setChatProject'));
  assert.deepStrictEqual(out, {
    type: 'setChatProject',
    chatId: 'r9',
    projectId: '',
    moveId: out.moveId,
    machine: 'gpu-box',
  });
  send(win, {
    type: 'chatProject',
    chatId: 'r9',
    projectId: '',
    moveId: out.moveId,
    machine: 'gpu-box',
    forwarded: true,
  });
  assert.strictEqual(select.value, '');
  assert.strictEqual(budget.textContent, '$7.00');
  assert.strictEqual(currentDir(win), '/gpu/ws');
  assert.ok(!byId(win, 'chat-workdir').disabled);

  // Task news (this daemon tells it after every change it made on a
  // machine) and a connection that is back: gpu-box is asked for its
  // projects, which the strip then offers.
  asked = sent(posted, 'getProjects').length;
  send(win, {type: 'tasks_updated'});
  assert.deepStrictEqual(sent(posted, 'getProjects').slice(asked), [
    {type: 'getProjects', machine: 'gpu-box'},
  ]);
  sendGpuProjects(win, [training, project('g3', 'Sweep')], {});
  assert.deepStrictEqual(optionLabels(select), ['Default', 'Training', 'Sweep']);
  asked = sent(posted, 'getProjects').length;
  send(win, {type: 'daemonStatus', connected: false, reconnecting: true});
  send(win, {type: 'daemonStatus', connected: true});
  assert.deepStrictEqual(sent(posted, 'getProjects').slice(asked), [
    {type: 'getProjects'},
    {type: 'getProjects', machine: 'gpu-box'},
  ]);
});

test('a new chat\u2019s pick among the projects of a registered machine outlives a reload, though this daemon lists its projects first, and leaves when that machine lists the project no longer', () => {
  const paper = project('p1', 'Paper');
  const training = project('g1', 'Training');
  const before = openPage([]);
  send(before.win, {type: 'daemonStatus', connected: true});
  send(before.win, {type: 'machines', machines: MACHINES});
  send(before.win, {type: 'projects', projects: [paper], chatProjects: {}});
  sendGpuProjects(before.win, [training], {});
  pickMachine(before.win, 'gpu-box');
  pickOption(before.win, byId(before.win, 'chat-project'), 'g1');
  const tabId = before.win._testApi.getActiveTabId();

  // The page loaded again: this daemon answers first, and its list
  // says nothing of a project of gpu-box.
  const {win, posted} = makePage({
    bodyClass: 'remote-chat',
    initialState: plain(before.getState()),
    sourceUrl: SOURCE_URLS,
  });
  windows.push(win);
  send(win, {type: 'daemonStatus', connected: true});
  send(win, {
    type: 'configData',
    config: Object.assign({}, CONFIG, {last_machine: 'gpu-box'}),
    apiKeys: {},
  });
  send(win, {
    type: 'tabs_state',
    tabs: [{tabId, chatId: '', title: 'new chat', workDir: ''}],
  });
  send(win, {type: 'projects', projects: [paper], chatProjects: {}});
  send(win, {type: 'machines', machines: MACHINES});
  sendGpuProjects(win, [training], {});
  assert.strictEqual(byId(win, 'chat-project').value, 'g1', 'the pick is back');
  const first = submit(win, posted, 'train it');
  assert.deepStrictEqual([first.machine, first.projectId], ['gpu-box', 'g1']);

  // The pick stands whatever this daemon lists, and leaves when
  // gpu-box lists the project no longer.
  send(before.win, {type: 'projects', projects: [], chatProjects: {}});
  assert.strictEqual(byId(before.win, 'chat-project').value, 'g1');
  sendGpuProjects(before.win, [], {});
  const unassigned = submit(before.win, before.posted, 'train it');
  assert.strictEqual(unassigned.machine, 'gpu-box');
  assert.ok(!('projectId' in unassigned));
});

report('projectsPageMachine');
