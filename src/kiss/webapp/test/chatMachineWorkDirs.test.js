// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// End-to-end (JSDOM) tests: the working directory drop-down of the
// top strip follows the MACHINE the active tab runs its tasks on.
//
// * a tab bound to a registered machine lists THAT machine's working
//   directory and the directories selected there so far (the daemon's
//   machineWorkDirs reply to getMachineWorkDirs), not this daemon's;
//   this machine's list is back once the tab is brought home;
// * a pick of one of the machine's directories is checked by a listDir
//   carrying `machine` and then sent as setWorkDir with `machine`: this
//   client's own working directory is untouched and the drop-down
//   follows the daemon's `set` reply (or reports its error); a task
//   sent meanwhile waits for that reply, and goes to the folder the
//   machine took;
// * "Choose ..." for a machine opens the in-page folder picker on the
//   machine's folders; the pick goes to the machine;
// * the daemon's tabMachine binding (a chat of the machine opened from
//   CHATS) asks for the machine's directories and repaints;
// * opening the drop-down's list asks for the folders again: this
//   daemon's (getConfig) or, for a chat of a registered machine, that
//   machine's (getMachineWorkDirs); a page without its daemon opens
//   the list it has and asks nothing;
// * a task's end asks for the machines again, and a `machines` reply
//   naming a new one adds it to the strip's machine drop-down.

/* global require */

'use strict';

const assert = require('assert');
const {
  makePage,
  runTests,
  send,
  byId,
  msgs,
  assertJsonEqual,
  CHOOSE,
  optionLabels,
  currentDir,
  pick,
  errorNotifications,
  pickProject,
  pressSend,
} = require('./workdir_helpers');
const {
  pickMachine,
  stripButton,
  click,
  recordTimers,
  fireTimers,
} = require('./simplify2_harness');

const NOW = Date.now() / 1000;
const LOCAL_RECENTS = [
  {path: '/work/ws', ts: NOW},
  {path: '/home/u/older', ts: NOW - 100},
];
const MACHINES = [
  {
    name: 'laptop',
    local: true,
    status: 'reachable',
    address: 'https://10.0.0.5:8787',
  },
  {
    name: 'gpu-box',
    label: 'gpu.lab',
    status: 'reachable',
    address: 'https://gpu:8787',
  },
];
const BOX_DIRS = {
  type: 'machineWorkDirs',
  machine: 'gpu-box',
  workDir: '/srv/proj',
  recentWorkDirs: [
    {path: '/srv/other', ts: NOW - 50},
    {path: '/srv/proj', ts: NOW},
  ],
  error: '',
};

/**
 * A page whose daemon knows its own directories and the machines;
 * *opts* are makePage's (`lists` for a page whose drop-downs open).
 */
function boot(opts) {
  const made = makePage(opts);
  send(made.win, {
    type: 'configData',
    config: {work_dir: '/work/ws', recent_work_dirs: LOCAL_RECENTS},
    machine: 'laptop',
  });
  send(made.win, {type: 'machines', machines: MACHINES, checkedAt: 1});
  made.posted.length = 0;
  return made;
}

/** Where each task sent so far runs: its machine and its folder there. */
function submits(posted) {
  return msgs(posted, 'submit').map(m => [m.machine, m.machineWorkDir]);
}

/**
 * The daemon's answer to the last setWorkDir sent: gpu-box works in
 * *dir* now (the folder it was asked to take, or the one it kept).
 */
function answerSet(win, posted, dir) {
  send(win, {
    ...BOX_DIRS,
    workDir: dir,
    set: true,
    token: msgs(posted, 'setWorkDir').pop().token,
  });
}

function testAMachinePickListsTheMachinesDirectories() {
  const {win, posted} = boot();
  assert.deepStrictEqual(optionLabels(win), [
    '/work/ws',
    '/home/u/older',
    'Choose ...',
  ]);
  pickMachine(win, 'gpu-box');
  assertJsonEqual(msgs(posted, 'getMachineWorkDirs'), [
    {machine: 'gpu-box', type: 'getMachineWorkDirs'},
  ]);
  assert.deepStrictEqual(
    optionLabels(win),
    ['No working directory', 'Choose ...'],
    "nothing of the machine's is known until its reply",
  );
  assert.strictEqual(currentDir(win), '');
  send(win, BOX_DIRS);
  assert.deepStrictEqual(
    optionLabels(win),
    ['/srv/proj', '/srv/other', 'Choose ...'],
    "the machine's current directory first, then its recents",
  );
  assert.strictEqual(currentDir(win), '/srv/proj');
  assert.strictEqual(
    stripButton(win, 'chat-workdir').title,
    'The next task runs in /srv/proj on gpu.lab',
    'the tooltip of the button names the machine by its label',
  );
  // Home again: this daemon's own list, nothing asked of the daemon.
  posted.length = 0;
  pickMachine(win, '');
  assert.deepStrictEqual(optionLabels(win), [
    '/work/ws',
    '/home/u/older',
    'Choose ...',
  ]);
  assert.strictEqual(currentDir(win), '/work/ws');
  assert.strictEqual(msgs(posted, 'getMachineWorkDirs').length, 0);
  assert.strictEqual(msgs(posted, 'getConfig').length, 0);
  // Back on the machine: the kept list shows at once, asked again.
  pickMachine(win, 'gpu-box');
  assert.deepStrictEqual(optionLabels(win), [
    '/srv/proj',
    '/srv/other',
    'Choose ...',
  ]);
  assert.strictEqual(msgs(posted, 'getMachineWorkDirs').length, 1);
  // A reply for a machine that is not the active tab's is kept quietly.
  send(win, {
    ...BOX_DIRS,
    machine: 'office',
    workDir: '/o',
    recentWorkDirs: [],
  });
  assert.strictEqual(currentDir(win), '/srv/proj');
  // A read that failed leaves the list as it was.
  send(win, {
    ...BOX_DIRS,
    workDir: '',
    recentWorkDirs: [],
    error: 'gpu-box: down',
  });
  assert.strictEqual(currentDir(win), '/srv/proj');
  assert.deepStrictEqual(errorNotifications(win), []);
}

function testAPickOnTheMachineGoesToTheMachine() {
  const {win, posted, setLive} = boot();
  pickMachine(win, 'gpu-box');
  send(win, BOX_DIRS);
  posted.length = 0;
  pick(win, '/srv/other');
  const listDirs = msgs(posted, 'listDir');
  assert.strictEqual(listDirs.length, 1, 'the pick is checked on the machine');
  assert.strictEqual(listDirs[0].machine, 'gpu-box');
  assert.strictEqual(listDirs[0].path, '/srv/other');
  assert.strictEqual(listDirs[0].token, 'workdir:1');
  assert.strictEqual(msgs(posted, 'openWorkDir').length, 0);
  assert.strictEqual(
    currentDir(win),
    '/srv/proj',
    'springs back until the daemon answers',
  );
  send(win, {
    type: 'dirListing',
    token: 'workdir:1',
    path: '/srv/other',
    machine: 'gpu-box',
    entries: [],
  });
  assertJsonEqual(msgs(posted, 'setWorkDir'), [
    {
      workDir: '/srv/other',
      machine: 'gpu-box',
      token: 'workdir:2',
      type: 'setWorkDir',
    },
  ]);
  assert.strictEqual(
    currentDir(win),
    '/srv/proj',
    "the drop-down follows the machine's answer, not the wish",
  );
  send(win, {
    ...BOX_DIRS,
    workDir: '/srv/other',
    recentWorkDirs: [
      {path: '/srv/other', ts: NOW + 1},
      {path: '/srv/proj', ts: NOW},
    ],
    set: true,
    token: 'workdir:2',
  });
  assert.deepStrictEqual(optionLabels(win), [
    '/srv/other',
    '/srv/proj',
    'Choose ...',
  ]);
  assert.strictEqual(currentDir(win), '/srv/other');
  // This daemon's own directory and list are untouched.
  pickMachine(win, '');
  assert.deepStrictEqual(optionLabels(win), [
    '/work/ws',
    '/home/u/older',
    'Choose ...',
  ]);
  assert.strictEqual(currentDir(win), '/work/ws');
  // A refused pick is reported; a refused check too.
  pickMachine(win, 'gpu-box');
  posted.length = 0;
  pick(win, '/srv/proj');
  let token = msgs(posted, 'listDir')[0].token;
  send(win, {
    type: 'dirListing',
    token: token,
    path: '/srv/proj',
    machine: 'gpu-box',
  });
  assert.strictEqual(msgs(posted, 'setWorkDir').length, 1);
  send(win, {
    ...BOX_DIRS,
    workDir: '',
    recentWorkDirs: [],
    set: true,
    error: 'gpu-box: down',
  });
  assert.deepStrictEqual(
    errorNotifications(win).map(t => t.includes('gpu-box: down')),
    [true],
  );
  assert.strictEqual(currentDir(win), '/srv/other');
  pick(win, '/srv/proj');
  token = msgs(posted, 'listDir')[1].token;
  send(win, {
    type: 'dirListing',
    token: token,
    machine: 'gpu-box',
    error: 'Not a directory',
  });
  assert.strictEqual(
    msgs(posted, 'setWorkDir').length,
    1,
    'a refused check sends nothing',
  );
  assert.strictEqual(errorNotifications(win).length, 2);
  // A pick checked just as the connection goes is not queued for a
  // later one, where it would land after its check gave it up: it is
  // refused at once, and its check is over (no timeout report later).
  const timers = recordTimers(win, 10000);
  pick(win, '/srv/proj');
  token = msgs(posted, 'listDir')[2].token;
  setLive(false);
  send(win, {
    type: 'dirListing',
    token: token,
    path: '/srv/proj',
    machine: 'gpu-box',
    entries: [],
  });
  assert.strictEqual(msgs(posted, 'setWorkDir').length, 1, 'nothing queued');
  assert.ok(errorNotifications(win)[0].includes('unreachable'));
  fireTimers(timers);
  assert.strictEqual(errorNotifications(win).length, 3, 'no late timeout');
}

function testChooseOnTheMachineBrowsesItsFolders() {
  const {win, posted} = boot();
  pickMachine(win, 'gpu-box');
  send(win, BOX_DIRS);
  posted.length = 0;
  pick(win, CHOOSE);
  const picker = byId(win, 'folder-picker');
  assert.ok(!picker.hidden, 'the in-page picker opened');
  assert.strictEqual(
    byId(win, 'folder-picker-title').textContent,
    'Open Folder as Working Directory on gpu.lab',
  );
  let listDirs = msgs(posted, 'listDir');
  assert.strictEqual(listDirs.length, 1);
  assert.strictEqual(listDirs[0].machine, 'gpu-box');
  assert.strictEqual(
    listDirs[0].path,
    '/srv/proj',
    "starts at the machine's working directory",
  );
  assert.strictEqual(listDirs[0].token, 'picker:1');
  send(win, {
    type: 'dirListing',
    token: 'picker:1',
    path: '/srv/proj',
    machine: 'gpu-box',
    entries: [{name: 'sub', path: '/srv/proj/sub', isDir: true}],
  });
  const item = picker.querySelector(
    '.folder-picker-item[data-path="/srv/proj/sub"]',
  );
  assert.ok(item, "the machine's subfolder is listed");
  item.dispatchEvent(new win.MouseEvent('click', {bubbles: true}));
  picker
    .querySelector('.folder-picker-select')
    .dispatchEvent(new win.MouseEvent('click', {bubbles: true}));
  // A listed folder needs no second check: the pick goes to the machine.
  assertJsonEqual(msgs(posted, 'setWorkDir'), [
    {
      workDir: '/srv/proj/sub',
      machine: 'gpu-box',
      token: 'workdir:1',
      type: 'setWorkDir',
    },
  ]);
  assert.ok(picker.hidden, 'the picker closed on the pick');
  // Audit 2026-12-13 (W4-1): a task sent now waits for the machine's
  // word on the folder, as one sent behind a pick of the drop-down.
  pressSend(win, 'train');
  assert.deepStrictEqual(
    submits(posted),
    [],
    'BUG - the task left for the folder the machine is leaving',
  );
  answerSet(win, posted, '/srv/proj/sub');
  assert.deepStrictEqual(submits(posted), [['gpu-box', '/srv/proj/sub']]);
  send(win, {type: 'task_done', tabId: win._testApi.getActiveTabId()});
  // A typed folder is listed on the machine first, then picked.
  pick(win, CHOOSE);
  const input = picker.querySelector('.folder-picker-input');
  input.value = '/srv/typed';
  picker
    .querySelector('.folder-picker-select')
    .dispatchEvent(new win.MouseEvent('click', {bubbles: true}));
  listDirs = msgs(posted, 'listDir');
  const check = listDirs[listDirs.length - 1];
  assert.strictEqual(check.machine, 'gpu-box');
  assert.strictEqual(check.path, '/srv/typed');
  send(win, {
    type: 'dirListing',
    token: check.token,
    path: '/srv/typed',
    machine: 'gpu-box',
    entries: [],
  });
  assert.strictEqual(msgs(posted, 'setWorkDir').length, 2);
  assert.strictEqual(msgs(posted, 'setWorkDir')[1].workDir, '/srv/typed');
  assert.strictEqual(msgs(posted, 'setWorkDir')[1].machine, 'gpu-box');
  assert.ok(picker.hidden);
  // This machine's "Choose ..." is as before: the in-page picker on
  // this daemon's folders.
  pickMachine(win, '');
  posted.length = 0;
  pick(win, CHOOSE);
  assert.ok(!picker.hidden);
  assert.strictEqual(
    byId(win, 'folder-picker-title').textContent,
    'Open Folder as Working Directory',
  );
  assert.strictEqual(msgs(posted, 'listDir')[0].machine, undefined);
}

function testTheDaemonsBindingAsksTheMachine() {
  const {win, posted} = boot();
  const api = win._testApi;
  const tab = api.getActiveTabId();
  // A chat of the machine opened from CHATS: the daemon binds the tab.
  send(win, {type: 'tabMachine', tabId: tab, machine: 'gpu-box'});
  assert.strictEqual(byId(win, 'chat-machine').value, 'gpu-box');
  assertJsonEqual(msgs(posted, 'getMachineWorkDirs'), [
    {machine: 'gpu-box', type: 'getMachineWorkDirs'},
  ]);
  assert.deepStrictEqual(optionLabels(win), [
    'No working directory',
    'Choose ...',
  ]);
  send(win, BOX_DIRS);
  assert.strictEqual(currentDir(win), '/srv/proj');
  // A binding of a background tab asks nothing; the list is at hand
  // when the tab comes on screen.
  api.createNewTab();
  posted.length = 0;
  send(win, {type: 'tabMachine', tabId: tab, machine: 'gpu-box'});
  assert.strictEqual(msgs(posted, 'getMachineWorkDirs').length, 0);
  assert.strictEqual(currentDir(win), '/work/ws');
  api.switchToTab(tab);
  assert.strictEqual(currentDir(win), '/srv/proj');
  assert.strictEqual(msgs(posted, 'getMachineWorkDirs').length, 0);
  // Brought home by the daemon: this daemon's list.
  send(win, {type: 'tabMachine', tabId: tab, machine: ''});
  assert.strictEqual(currentDir(win), '/work/ws');
}

// The list is as fresh as the daemon's last word: opening it (a press
// on the drop-down's button, on a page with media/searchSelect.js)
// asks for the folders again, this daemon's or the machine's.
function testOpeningTheListAsksForTheFolders() {
  const {win, posted} = boot({lists: true});
  const button = stripButton(win, 'chat-workdir');
  const open = () => button.getAttribute('aria-expanded') === 'true';
  const entries = () =>
    Array.from(
      win.document.querySelectorAll('#chat-workdir-list > .search-select-item'),
      item => item.textContent,
    );
  const LRM = '\u200e';
  assert.ok(!open(), 'closed until it is pressed');
  click(win, button);
  assert.ok(open(), 'a press on the button opens the list');
  assert.deepStrictEqual(
    posted.map(m => m.type),
    ['getConfig'],
  );
  assert.deepStrictEqual(
    entries(),
    ['/work/ws', '/home/u/older', 'Choose ...'].map(dir => LRM + dir + LRM),
    'the list has the entries of the select, as the select words them',
  );
  click(win, button);
  assert.ok(!open(), 'a second press closes it');
  pickMachine(win, 'gpu-box');
  send(win, BOX_DIRS);
  posted.length = 0;
  click(win, button);
  assertJsonEqual(posted, [{machine: 'gpu-box', type: 'getMachineWorkDirs'}]);
  assert.deepStrictEqual(
    entries(),
    ['/srv/proj', '/srv/other', 'Choose ...'].map(dir => LRM + dir + LRM),
  );
  click(win, button);
  // Without its daemon the page opens the list it has and asks nothing.
  send(win, {type: 'daemonStatus', connected: false});
  posted.length = 0;
  click(win, button);
  assert.ok(open());
  assert.deepStrictEqual(posted, [], 'no daemon to ask');
  click(win, button);
  assert.ok(!open(), 'left closed: nothing to repaint once the test is over');
}

function testATasksEndAsksForTheMachinesAgain() {
  const {win, posted} = boot();
  const machineOptions = () =>
    Array.from(byId(win, 'chat-machine').options).map(o => o.value);
  assert.deepStrictEqual(machineOptions(), ['', 'gpu-box']);
  // A task ended: the daemon is asked for the machines (a `/machine
  // add` task may have registered one).
  posted.length = 0;
  send(win, {
    type: 'task_done',
    tabId: win._testApi.getActiveTabId(),
    success: true,
  });
  assertJsonEqual(msgs(posted, 'getMachines'), [{type: 'getMachines'}]);
  send(win, {
    type: 'machines',
    machines: MACHINES.concat([
      {name: 'office', status: 'reachable', address: 'https://o:8787'},
    ]),
    checkedAt: 3,
  });
  assert.deepStrictEqual(
    machineOptions(),
    ['', 'gpu-box', 'office'],
    'the drop-down offers the new machine',
  );
}

function testAMachineDirectoryNobodySelectedIsNotListed() {
  const {win} = boot();
  pickMachine(win, 'gpu-box');
  // The machine's daemon runs in /opt/boot (its start-up folder), but
  // only /srv/other was ever selected there: the drop-down offers the
  // selected folders and "Choose ...", nothing else, and the
  // placeholder stays selected while the title still says where the
  // next task runs.
  send(win, {
    ...BOX_DIRS,
    workDir: '/opt/boot',
    recentWorkDirs: [{path: '/srv/other', ts: NOW - 50}],
  });
  assert.deepStrictEqual(optionLabels(win), [
    'No working directory',
    '/srv/other',
    'Choose ...',
  ]);
  assert.strictEqual(currentDir(win), '');
  assert.strictEqual(
    stripButton(win, 'chat-workdir').title,
    'The next task runs in /opt/boot on gpu.lab',
  );
  // A machine with no selected folder at all: just "Choose ...".
  send(win, {...BOX_DIRS, workDir: '/opt/boot', recentWorkDirs: []});
  assert.deepStrictEqual(optionLabels(win), [
    'No working directory',
    'Choose ...',
  ]);
  // This daemon's own drop-down still offers its current directory
  // even when it was never selected.
  pickMachine(win, '');
  send(win, {
    type: 'configData',
    config: {work_dir: '/work/boot', recent_work_dirs: LOCAL_RECENTS},
    machine: 'laptop',
  });
  assert.strictEqual(optionLabels(win)[0], '/work/boot');
  assert.strictEqual(currentDir(win), '/work/boot');
}

/** Pick /srv/other on gpu-box; returns the check sent there, unanswered. */
function pickOnTheBox(win, posted) {
  pickMachine(win, 'gpu-box');
  send(win, BOX_DIRS);
  pick(win, '/srv/other');
  return msgs(posted, 'listDir').pop();
}

/**
 * The daemon's answer to *check*: the folder exists, spelled *path*
 * (none: the listing names no folder, so it is the one asked for).
 */
function listed(win, check, path) {
  send(win, {
    type: 'dirListing',
    token: check.token,
    path,
    machine: check.machine,
    entries: [],
  });
}

function testAFolderCheckInFlightIsItsMachinesOwn() {
  const {win, posted} = boot();
  // A project with a default folder of its own.
  send(win, {
    type: 'projects',
    projects: [
      {
        id: 'there',
        name: 'there',
        description: '',
        settings: {default_work_dir: '/home/u/proj'},
        isPinned: false,
      },
    ],
    chatProjects: {},
  });
  // What the machine's daemon was told to adopt, and the folders
  // picked for the chat of this machine (this daemon records them).
  const adopted = () =>
    msgs(posted, 'setWorkDir').map(m => [m.machine || '', m.workDir]);
  const recorded = () => msgs(posted, 'pickWorkDir').map(m => m.workDir);

  // The machine is checking a pick when the chat, back on this machine,
  // is put in the project: the project's folder is the chat's at once,
  // nothing is asked of this daemon, and the machine's answer still
  // counts.
  let box = pickOnTheBox(win, posted);
  pickMachine(win, '');
  pickProject(win, 'there');
  assert.strictEqual(currentDir(win), '/home/u/proj');
  assert.strictEqual(msgs(posted, 'listDir').length, 1);
  listed(win, box, '/srv/other');
  assert.deepStrictEqual(adopted(), [['gpu-box', '/srv/other']]);

  // In its project the chat still picks on the machine, whose folders
  // are not the project's.  Here it runs in the project's folder
  // whatever is picked, so it leaves the project first: a folder
  // picked for it then asks this daemon, beside the machine's check,
  // and each answer is taken, the machine's first here.
  box = pickOnTheBox(win, posted);
  pickMachine(win, '');
  pickProject(win, '');
  pick(win, '/home/u/older');
  let here = msgs(posted, 'listDir').pop();
  assert.deepStrictEqual(
    [here.machine, here.path],
    [undefined, '/home/u/older'],
  );
  listed(win, box, '/srv/other');
  listed(win, here, '/home/u/older');
  assert.deepStrictEqual(adopted().slice(1), [['gpu-box', '/srv/other']]);
  assert.deepStrictEqual(recorded(), ['/home/u/older']);
  assert.strictEqual(currentDir(win), '/home/u/older');

  // The other way round: this daemon is checking a folder picked for
  // the chat when a folder is picked on the machine.  This daemon's
  // answer first, naming no folder: the chat's folder is the one asked
  // of this daemon, not the machine's, and the machine adopts its own.
  pick(win, '/work/ws');
  here = msgs(posted, 'listDir').pop();
  box = pickOnTheBox(win, posted);
  listed(win, here);
  listed(win, box, '/srv/other');
  assert.deepStrictEqual(recorded(), ['/home/u/older', '/work/ws']);
  assert.deepStrictEqual(adopted().slice(2), [['gpu-box', '/srv/other']]);
  assert.ok(
    adopted().every(a => a[0] === 'gpu-box'),
    'no pick changed the default folder of this daemon',
  );
  pickMachine(win, '');
  assert.strictEqual(currentDir(win), '/work/ws');
}

// Audit 2026-12-13 (W4-1): a folder picked on a machine is the
// machine's once its daemon says so (the `set` answer to the
// setWorkDir).  A task sent before that went out when the folder was
// listed, naming the folder the machine was leaving.
function testATaskWaitsForTheMachineToTakeTheFolder() {
  const left = 'BUG - the task left for the folder the machine is leaving';
  // Sent while the machine lists the folder.
  let {win, posted} = boot();
  const check = pickOnTheBox(win, posted);
  pressSend(win, 'train');
  listed(win, check, '/srv/other');
  assert.deepStrictEqual(submits(posted), [], left);
  // What the machine says of its folders when asked is not its word
  // on the pick.
  send(win, BOX_DIRS);
  assert.deepStrictEqual(submits(posted), []);
  answerSet(win, posted, '/srv/other');
  assert.deepStrictEqual(submits(posted), [['gpu-box', '/srv/other']]);
  assert.strictEqual(byId(win, 'task-input').value, '');

  // Sent once the folder is listed, before the machine took it.
  ({win, posted} = boot());
  listed(win, pickOnTheBox(win, posted), '/srv/other');
  pressSend(win, 'train');
  assert.deepStrictEqual(submits(posted), [], left);
  answerSet(win, posted, '/srv/other');
  assert.deepStrictEqual(submits(posted), [['gpu-box', '/srv/other']]);

  // The machine kept its folder (it could not record the new one):
  // that is said, and the prompt stays in the box, the user's to send.
  ({win, posted} = boot());
  listed(win, pickOnTheBox(win, posted), '/srv/other');
  pressSend(win, 'train');
  answerSet(win, posted, '/srv/proj');
  assert.deepStrictEqual(submits(posted), [], left);
  assert.deepStrictEqual(
    errorNotifications(win).map(t =>
      t.includes(
        "gpu-box did not take the folder '/srv/other': the working directory is unchanged.",
      ),
    ),
    [true],
  );
  assert.strictEqual(byId(win, 'task-input').value, 'train');
  click(win, byId(win, 'send-btn'));
  assert.deepStrictEqual(submits(posted), [['gpu-box', '/srv/proj']]);

  // So it does when the machine could not be asked.
  ({win, posted} = boot());
  listed(win, pickOnTheBox(win, posted), '/srv/other');
  pressSend(win, 'train');
  send(win, {
    ...BOX_DIRS,
    workDir: '',
    recentWorkDirs: [],
    set: true,
    token: msgs(posted, 'setWorkDir').pop().token,
    error: 'gpu-box: down',
  });
  assert.deepStrictEqual(submits(posted), [], left);
  assert.strictEqual(errorNotifications(win).length, 1);
  assert.strictEqual(byId(win, 'task-input').value, 'train');

  // A newer pick supersedes the one the machine is taking: the answer
  // to the older one sends nothing, the answer to the newer one does.
  ({win, posted} = boot());
  pickMachine(win, 'gpu-box');
  send(win, {
    ...BOX_DIRS,
    recentWorkDirs: BOX_DIRS.recentWorkDirs.concat([
      {path: '/srv/third', ts: NOW - 80},
    ]),
  });
  pick(win, '/srv/other');
  listed(win, msgs(posted, 'listDir').pop(), '/srv/other');
  const older = msgs(posted, 'setWorkDir').pop().token;
  pick(win, '/srv/third');
  pressSend(win, 'train');
  send(win, {...BOX_DIRS, workDir: '/srv/other', set: true, token: older});
  listed(win, msgs(posted, 'listDir').pop(), '/srv/third');
  assert.deepStrictEqual(submits(posted), [], left);
  answerSet(win, posted, '/srv/third');
  assert.deepStrictEqual(submits(posted), [['gpu-box', '/srv/third']]);

  // The machine's word does not come: the wait is given up after ten
  // seconds, which is said; the answer that comes late moves the
  // drop-down and sends nothing.
  ({win, posted} = boot());
  const timers = recordTimers(win, 10000);
  listed(win, pickOnTheBox(win, posted), '/srv/other');
  pressSend(win, 'train');
  fireTimers(timers);
  assert.deepStrictEqual(
    errorNotifications(win).map(t =>
      t.includes(
        "No answer about the folder '/srv/other': the working directory is unchanged.",
      ),
    ),
    [true],
  );
  answerSet(win, posted, '/srv/other');
  assert.strictEqual(currentDir(win), '/srv/other');
  assert.deepStrictEqual(submits(posted), [], left);
  assert.strictEqual(byId(win, 'task-input').value, 'train');
}

const tests = [
  [
    "a machine pick lists the machine's directories",
    testAMachinePickListsTheMachinesDirectories,
  ],
  [
    'a machine directory nobody selected is not listed',
    testAMachineDirectoryNobodySelectedIsNotListed,
  ],
  [
    'a pick on the machine goes to the machine',
    testAPickOnTheMachineGoesToTheMachine,
  ],
  [
    '"Choose ..." on the machine browses its folders',
    testChooseOnTheMachineBrowsesItsFolders,
  ],
  [
    "the daemon's binding asks the machine",
    testTheDaemonsBindingAsksTheMachine,
  ],
  [
    'opening the list of the drop-down asks for the folders, the machine\u2019s for a chat of a machine; without its daemon the page asks nothing',
    testOpeningTheListAsksForTheFolders,
  ],
  [
    "a task's end asks for the machines again; the drop-down offers a new one",
    testATasksEndAsksForTheMachinesAgain,
  ],
  [
    "a folder check in flight is its machine's own: a project the chat joins, and a pick for the chat here once it has left that project, leave the machine's pick alone, and a pick there this chat's",
    testAFolderCheckInFlightIsItsMachinesOwn,
  ],
  [
    'a task sent while a machine takes a folder waits for its word, and goes to that folder',
    testATaskWaitsForTheMachineToTakeTheFolder,
  ],
];

runTests(tests);
