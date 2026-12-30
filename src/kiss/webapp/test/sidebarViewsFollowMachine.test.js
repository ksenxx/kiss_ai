// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// End-to-end (JSDOM) tests, remote webapp: the Explorer and Source
// Control views follow the MACHINE the active chat runs its tasks on.
//
// * a chat bound to a registered machine browses that machine's
//   working directory (the daemon's machineWorkDirs reply): the tree
//   is rebuilt on the machine's folder and every request of the views
//   (listDir, gitStatus, gitLog, openFile, fsAction, gitShow, ...) is
//   stamped `machine`, so the daemon forwards it there; this daemon's
//   added folders (Add Folder to Explorer) are left out and "Add
//   Folder" is withdrawn;
// * the views are back on this daemon's folders, unstamped, once the
//   chat is brought home, and follow a pick of another directory on
//   the machine (the `set` reply) and the daemon's tabMachine binding;
// * a file opened from the machine's Explorer is saved and reloaded on
//   the machine, and the Explorer still browses it when reopened;
// * a chat in a project of the machine that has a folder of its own
//   browses that folder, and a file opened for it is saved under it.

/* global require */

'use strict';

const assert = require('assert');
const {
  makePage: buildPage,
  send,
  click,
  byId,
  waitFor,
  stubRaf,
  stubMonaco,
  fakeMatchMedia,
  pickMachine,
  ofType: msgs,
} = require('./simplify2_harness');
const {
  all,
  showApp,
  scmBadge,
  fileTabs,
  menuItem,
  rightClick,
  toast: toastById,
  question,
  questionButton,
  overwriteId,
  makeRunner,
} = require('./ui_antipattern_harness');
const {
  answerListing,
  rootRows,
  project,
  pickProject,
} = require('./workdir_helpers');

// Every page a test builds; the runner closes them once it has ended.
const windows = [];

// `created` is the harness's recording Monaco's list of the editors in
// creation order (`created[i].editor`: a suite types into them and reads
// their models).
function makePage() {
  let created;
  const {win, posted} = buildPage({
    bodyClass: 'remote-chat',
    extraScripts: ['contentContextMenu.js', 'treeContextMenu.js'],
    beforeScripts: w => {
      stubRaf(w);
      // Desktop: the Apps grid stays beside the content pane.
      fakeMatchMedia(w, true);
      created = stubMonaco(w);
      // A folder added to this daemon's Explorer earlier (Add Folder to
      // Explorer...), remembered across reloads.
      w.localStorage.setItem('kiss-explorer-roots', JSON.stringify(['/extra']));
    },
  });
  windows.push(win);
  return {win, posted, created};
}

function rootPaths(win) {
  return rootRows(win).map(r => r.dataset.explorerPath);
}

const NOW = Date.now() / 1000;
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
    {path: '/srv/proj', ts: NOW},
    {path: '/srv/other', ts: NOW - 50},
  ],
  error: '',
};
const FILE = {name: 'main.py', path: '/srv/proj/main.py', isDir: false};
const DIR = {name: 'pkg', path: '/srv/proj/pkg', isDir: true};

/**
 * A page on this daemon's /work/ws (with /extra added to the Explorer
 * earlier), both apps loaded and Explorer left on screen.  `listed`
 * is the Chats list's first request, left unanswered.
 */
function boot() {
  const made = makePage();
  const {win, posted} = made;
  send(win, {
    type: 'configData',
    config: {
      work_dir: '/work/ws',
      recent_work_dirs: [{path: '/work/ws', ts: NOW}],
    },
    machine: 'laptop',
  });
  send(win, {type: 'machines', machines: MACHINES, checkedAt: 1});
  showApp(win, 'explorer');
  answerListing(win, posted, '/work/ws', '', [
    {name: 'home.txt', path: '/work/ws/home.txt', isDir: false},
  ]);
  assert.deepStrictEqual(rootPaths(win), ['/work/ws', '/extra']);
  showApp(win, 'source-control');
  assert.strictEqual(msgs(posted, 'gitStatus')[0].machine, undefined);
  showApp(win, 'explorer');
  made.listed = msgs(posted, 'getHistory')[0];
  posted.length = 0;
  return made;
}

/** Bind the active chat to gpu-box and let its directories arrive. */
function goToBox(win) {
  pickMachine(win, 'gpu-box');
  send(win, BOX_DIRS);
}

function rowFor(win, p) {
  return all(win, '.explorer-row[data-explorer-path]').find(
    r => r.dataset.explorerPath === p,
  );
}

/**
 * Whether the view *id* keeps the rows of the machine or folder the
 * chat left, out of reach, while the next one answers.
 */
function held(win, id) {
  const view = byId(win, id);
  return view.hasAttribute('inert') && view.classList.contains('is-held');
}

/**
 * The texts under *scope* (the whole task-info panel by default) that
 * say a view is waiting for its data.
 */
function waitingTexts(win, scope = '#meta-panel') {
  return all(win, `${scope} .sidebar-empty, ${scope} .explorer-note`)
    .map(el => el.textContent)
    .filter(text => /Loading|Checking/.test(text));
}

/** Answer the Source Control requests in *posted* for *branch*. */
function answerScm(win, posted, machine, branch, subject) {
  const status = msgs(posted, 'gitStatus').pop();
  const log = msgs(posted, 'gitLog').pop();
  const stamp = machine ? {machine: machine} : {};
  send(win, {
    type: 'gitStatus',
    token: status.token,
    branch: branch,
    repo: status.workDir,
    changes: [
      {
        path: branch + '.txt',
        absPath: status.workDir + '/' + branch + '.txt',
        status: 'M',
        group: 'changes',
      },
    ],
    ...stamp,
  });
  send(win, {
    type: 'gitLog',
    token: log.token,
    commits: [
      {
        sha: 'c0ffee1',
        subject: subject,
        author: 'a',
        date: 1,
        parents: [],
        refs: [],
      },
    ],
    ...stamp,
  });
}

/** The Save button of the content tab on screen (each tab's view has its own). */
function saveButton(win) {
  const view = all(win, '.content-tab-view').find(
    v => v.style.display !== 'none',
  );
  assert.ok(view, 'a content tab view is shown');
  return view.querySelector('.content-save-btn');
}

function testTheExplorerShowsTheMachinesFolder() {
  const {win, posted} = boot();
  pickMachine(win, 'gpu-box');
  // Until the machine has answered, this daemon's tree stays on
  // screen, out of reach: nothing of it can be clicked for the
  // machine, and the panel does not blink to "Loading...".
  assert.deepStrictEqual(rootPaths(win), ['/work/ws', '/extra']);
  assert.ok(held(win, 'explorer-tree'), 'the tree is kept, out of reach');
  assert.deepStrictEqual(waitingTexts(win, '#explorer-tree'), []);
  assert.strictEqual(msgs(posted, 'listDir').length, 0);
  // The machine's folder is listed ahead of the tree that shows it.
  send(win, BOX_DIRS);
  assert.deepStrictEqual(rootPaths(win), ['/work/ws', '/extra']);
  assert.ok(held(win, 'explorer-tree'));
  const req = answerListing(win, posted, '/srv/proj', 'gpu-box', [DIR, FILE]);
  assert.deepStrictEqual(
    rootPaths(win),
    ['/srv/proj'],
    "the machine's working directory alone",
  );
  assert.ok(!held(win, 'explorer-tree'), 'the tree is back in reach');
  assert.deepStrictEqual(waitingTexts(win, '#explorer-tree'), []);
  assert.strictEqual(
    msgs(posted, 'listDir').length,
    1,
    'the folder is listed once, not again by the rebuilt tree',
  );
  assert.strictEqual(
    req.workDir,
    '/srv/proj',
    "confined to the machine's folder",
  );
  assert.ok(rowFor(win, '/srv/proj/main.py'), 'the listing rendered');
  // Expanding a folder and opening a file ask the machine.
  posted.length = 0;
  click(win, rowFor(win, '/srv/proj/pkg'));
  assert.strictEqual(msgs(posted, 'listDir')[0].machine, 'gpu-box');
  assert.strictEqual(msgs(posted, 'listDir')[0].path, '/srv/proj/pkg');
  click(win, rowFor(win, '/srv/proj/main.py'));
  const opens = msgs(posted, 'openFile');
  assert.strictEqual(opens.length, 1);
  assert.strictEqual(opens[0].machine, 'gpu-box');
  assert.strictEqual(opens[0].workDir, '/srv/proj');
  // The top-level folder's menu offers no "Add Folder"; "New File..."
  // on a folder makes the file on the machine.
  rightClick(win, rootRows(win)[0]);
  assert.ok(
    menuItem(win, 'Add Folder to Explorer...').classList.contains('disabled'),
  );
  win.document.dispatchEvent(
    new win.KeyboardEvent('keydown', {key: 'Escape', bubbles: true}),
  );
  rightClick(win, rowFor(win, '/srv/proj/pkg'));
  click(win, menuItem(win, 'New File...'));
  const input = win.document.querySelector('input.explorer-input');
  assert.ok(input, 'the name box');
  input.value = 'new.py';
  input.dispatchEvent(
    new win.KeyboardEvent('keydown', {
      key: 'Enter',
      bubbles: true,
      cancelable: true,
    }),
  );
  const fs = msgs(posted, 'fsAction');
  assert.strictEqual(fs.length, 1);
  assert.strictEqual(fs[0].machine, 'gpu-box');
  assert.strictEqual(fs[0].action, 'newFile');
  assert.strictEqual(fs[0].path, '/srv/proj/pkg');
  posted.length = 0;
  send(win, {
    type: 'fsResult',
    token: fs[0].token,
    action: 'newFile',
    path: '/srv/proj/pkg/new.py',
    machine: 'gpu-box',
  });
  const reopened = msgs(posted, 'openFile');
  assert.strictEqual(reopened.length, 1, 'the new file opens at once');
  assert.strictEqual(reopened[0].machine, 'gpu-box');
  assert.strictEqual(reopened[0].path, '/srv/proj/pkg/new.py');
  // Home again: this daemon's folders, unstamped, "Add Folder" back.
  posted.length = 0;
  pickMachine(win, '');
  assert.deepStrictEqual(rootPaths(win), ['/srv/proj'], 'kept until home answers');
  assert.ok(held(win, 'explorer-tree'));
  const home = answerListing(win, posted, '/work/ws', '', []);
  assert.deepStrictEqual(rootPaths(win), ['/work/ws', '/extra']);
  assert.strictEqual(home.machine, undefined);
  rightClick(win, rootRows(win)[0]);
  assert.ok(
    !menuItem(win, 'Add Folder to Explorer...').classList.contains('disabled'),
    '"Add Folder" is offered again',
  );
}

function testSourceControlShowsTheMachinesRepository() {
  const {win, posted} = boot();
  showApp(win, 'source-control');
  goToBox(win);
  const status = msgs(posted, 'gitStatus');
  const log = msgs(posted, 'gitLog');
  assert.strictEqual(status.length, 1);
  assert.strictEqual(log.length, 1);
  assert.strictEqual(status[0].machine, 'gpu-box');
  assert.strictEqual(status[0].workDir, '/srv/proj');
  assert.strictEqual(log[0].machine, 'gpu-box');
  assert.strictEqual(log[0].token, status[0].token);
  send(win, {
    type: 'gitStatus',
    token: status[0].token,
    machine: 'gpu-box',
    branch: 'box-main',
    repo: '/srv/proj',
    changes: [],
  });
  send(win, {
    type: 'gitLog',
    token: log[0].token,
    machine: 'gpu-box',
    commits: [],
  });
  assert.strictEqual(byId(win, 'scm-branch').textContent, 'box-main');
  // The refresh button asks the machine again.
  posted.length = 0;
  click(win, byId(win, 'scm-refresh'));
  assert.strictEqual(msgs(posted, 'gitStatus')[0].machine, 'gpu-box');
  // A pick of another directory on the machine (the daemon's `set`
  // reply) moves both views there: Source Control, on show, at once
  // and the Explorer when its tab is picked.
  posted.length = 0;
  send(win, {...BOX_DIRS, workDir: '/srv/other', set: true});
  assert.strictEqual(msgs(posted, 'gitStatus')[0].workDir, '/srv/other');
  assert.strictEqual(msgs(posted, 'gitStatus')[0].machine, 'gpu-box');
  assert.strictEqual(msgs(posted, 'listDir').length, 0);
  showApp(win, 'explorer');
  answerListing(win, posted, '/srv/other', 'gpu-box', []);
  assert.deepStrictEqual(rootPaths(win), ['/srv/other']);
  assert.strictEqual(msgs(posted, 'listDir')[0].machine, 'gpu-box');
  // Home: this daemon's repository, unstamped.
  showApp(win, 'source-control');
  posted.length = 0;
  pickMachine(win, '');
  assert.strictEqual(msgs(posted, 'gitStatus')[0].machine, undefined);
  assert.strictEqual(msgs(posted, 'gitStatus')[0].workDir, '/work/ws');
}

function testTheDaemonsBindingMovesTheViews() {
  const {win, posted} = boot();
  const tab = win._testApi.getActiveTabId();
  send(win, {type: 'tabMachine', tabId: tab, machine: 'gpu-box'});
  assert.strictEqual(msgs(posted, 'getMachineWorkDirs').length, 1);
  assert.ok(held(win, 'explorer-tree'), 'kept until the machine answers');
  send(win, BOX_DIRS);
  answerListing(win, posted, '/srv/proj', 'gpu-box', []);
  assert.deepStrictEqual(rootPaths(win), ['/srv/proj']);
  assert.strictEqual(msgs(posted, 'listDir')[0].machine, 'gpu-box');
  showApp(win, 'source-control');
  assert.strictEqual(msgs(posted, 'gitStatus')[0].machine, 'gpu-box');
  answerScm(win, posted, 'gpu-box', 'box-main', 'first');
  assert.strictEqual(scmBadge(win).textContent, '1');
  // A machine that cannot be asked leaves the views empty, not on
  // this daemon's folders, and not waiting on gpu-box's for ever.
  showApp(win, 'explorer');
  posted.length = 0;
  send(win, {type: 'tabMachine', tabId: tab, machine: 'office'});
  assert.ok(held(win, 'explorer-tree'), 'kept while office is asked');
  send(win, {
    type: 'machineWorkDirs',
    machine: 'office',
    workDir: '',
    recentWorkDirs: [],
    error: 'office: down',
  });
  assert.deepStrictEqual(rootPaths(win), []);
  assert.ok(!held(win, 'explorer-tree'), 'nothing left to wait for');
  // The tile's count went with gpu-box's repository, even with
  // Explorer showing instead of Source Control.
  assert.strictEqual(scmBadge(win).textContent, '');
  showApp(win, 'source-control');
  assert.deepStrictEqual(waitingTexts(win, '#scm-body'), []);
  assert.strictEqual(msgs(posted, 'listDir').length, 0);
  assert.strictEqual(msgs(posted, 'gitStatus').length, 0);
  showApp(win, 'explorer');
  send(win, {type: 'tabMachine', tabId: tab, machine: ''});
  assert.deepStrictEqual(rootPaths(win), ['/work/ws', '/extra']);
}

/**
 * The reported flicker: the views of a chat on a machine blinked to
 * "Loading..." whenever something made them look again -- a folder
 * picked for this machine on any surface, the chat's binding dropping
 * out and coming back with the machine's connection, a reconnect.
 * None of these changes what the views show: the Explorer is on show
 * while they happen first, then Source Control.
 */
function testAnUnchangedWorkspaceIsNeverBlanked() {
  const {win, posted} = boot();
  const tab = win._testApi.getActiveTabId();
  send(win, {type: 'tabMachine', tabId: tab, machine: 'gpu-box'});
  send(win, BOX_DIRS);
  answerListing(win, posted, '/srv/proj', 'gpu-box', [DIR, FILE]);
  const fileRow = rowFor(win, '/srv/proj/main.py');
  assert.ok(fileRow, 'the Explorer shows the machine');

  // Another surface picks a folder for THIS machine: the chat browses
  // gpu-box, whose folder did not change.
  posted.length = 0;
  send(win, {type: 'workDirChanged', workDir: '/work/elsewhere'});
  assert.strictEqual(rowFor(win, '/srv/proj/main.py'), fileRow, 'same row');
  assert.ok(!held(win, 'explorer-tree'));
  assert.deepStrictEqual(waitingTexts(win, '#explorer-tree'), []);
  assert.strictEqual(
    msgs(posted, 'listDir')[0].path,
    '/srv/proj',
    'refreshed in place, on the machine',
  );

  // The binding drops out (the machine's connection was lost) and is
  // announced again: the rows wait, out of reach, and are the same
  // rows afterwards -- nothing was fetched or rebuilt for the gap.
  answerListing(win, posted, '/srv/proj', 'gpu-box', [DIR, FILE]);
  posted.length = 0;
  send(win, {type: 'tabMachines', machines: {}});
  assert.strictEqual(rowFor(win, '/srv/proj/main.py'), fileRow, 'kept');
  assert.ok(held(win, 'explorer-tree'), 'the tree is out of reach');
  assert.deepStrictEqual(waitingTexts(win, '#explorer-tree'), []);
  send(win, {type: 'tabMachines', machines: {[tab]: 'gpu-box'}});
  assert.strictEqual(rowFor(win, '/srv/proj/main.py'), fileRow, 'same row');
  assert.ok(!held(win, 'explorer-tree'), 'back in reach');

  // The same two with Source Control on show.
  showApp(win, 'source-control');
  answerScm(win, posted, 'gpu-box', 'box-main', 'box commit');
  const commitRow = byId(win, 'scm-graph').firstElementChild;
  assert.ok(commitRow, 'Source Control shows the machine');
  send(win, {type: 'workDirChanged', workDir: '/work/further'});
  assert.strictEqual(byId(win, 'scm-graph').firstElementChild, commitRow);
  assert.ok(!held(win, 'scm-graph') && !held(win, 'scm-changes'));
  assert.deepStrictEqual(waitingTexts(win), []);
  send(win, {type: 'tabMachines', machines: {}});
  assert.strictEqual(byId(win, 'scm-graph').firstElementChild, commitRow);
  assert.ok(held(win, 'scm-graph') && held(win, 'scm-changes'));
  assert.deepStrictEqual(waitingTexts(win), []);
  send(win, {type: 'tabMachines', machines: {[tab]: 'gpu-box'}});
  answerScm(win, posted, 'gpu-box', 'box-main', 'box commit');
  assert.ok(!held(win, 'scm-graph') && !held(win, 'scm-changes'));
  assert.deepStrictEqual(waitingTexts(win), []);
  assert.strictEqual(byId(win, 'scm-branch').textContent, 'box-main');
  // The Explorer, behind its tab meanwhile, comes back as it was.
  showApp(win, 'explorer');
  assert.strictEqual(rowFor(win, '/srv/proj/main.py'), fileRow, 'same row');
  assert.ok(!held(win, 'explorer-tree'));
}

function testAListingAskedAheadIsNotShownOnceTheChatMovedOn() {
  const {win, posted} = boot();
  const tab = win._testApi.getActiveTabId();
  send(win, {type: 'tabMachine', tabId: tab, machine: 'gpu-box'});
  send(win, BOX_DIRS);
  assert.ok(held(win, 'explorer-tree'), "waiting for the machine's folder");
  // Switch away while the listing is in flight. The hidden Explorer
  // does not follow the chat back to this daemon until shown again.
  showApp(win, 'source-control');
  send(win, {type: 'tabMachine', tabId: tab, machine: ''});
  answerListing(win, posted, '/srv/proj', 'gpu-box', [DIR, FILE]);
  showApp(win, 'explorer');
  assert.deepStrictEqual(rootPaths(win), ['/work/ws', '/extra']);
  assert.strictEqual(rowFor(win, '/srv/proj/main.py'), undefined);
  assert.ok(!held(win, 'explorer-tree'), 'the tree is back in reach');
}

function testSourceControlKeepsItsRowsUntilTheNextWorkspaceAnswers() {
  const {win, posted} = boot();
  showApp(win, 'source-control');
  // A list that has shown nothing yet has nothing to keep: it says
  // it is loading.
  assert.deepStrictEqual(waitingTexts(win, '#scm-graph'), ['Loading...']);
  click(win, byId(win, 'scm-refresh'));
  answerScm(win, posted, '', 'home-main', 'home commit');
  assert.ok(byId(win, 'scm-graph').textContent.includes('home commit'));
  posted.length = 0;
  goToBox(win);
  // gpu-box has not answered: this daemon's commits stay, out of reach.
  assert.ok(byId(win, 'scm-graph').textContent.includes('home commit'));
  assert.ok(held(win, 'scm-graph') && held(win, 'scm-changes'));
  assert.deepStrictEqual(waitingTexts(win), []);
  answerScm(win, posted, 'gpu-box', 'box-main', 'box commit');
  assert.ok(!held(win, 'scm-graph') && !held(win, 'scm-changes'));
  assert.ok(byId(win, 'scm-graph').textContent.includes('box commit'));
  assert.ok(!byId(win, 'scm-graph').textContent.includes('home commit'));
  assert.ok(byId(win, 'scm-changes').textContent.includes('box-main.txt'));
  // A repository that fails to answer says so instead of keeping the
  // previous one's rows.
  posted.length = 0;
  send(win, {...BOX_DIRS, workDir: '/srv/other', set: true});
  assert.ok(held(win, 'scm-graph') && held(win, 'scm-changes'));
  for (const type of ['gitStatus', 'gitLog']) {
    send(win, {
      type: type,
      token: msgs(posted, type)[0].token,
      machine: 'gpu-box',
      error: 'not a git repository',
    });
  }
  for (const id of ['scm-graph', 'scm-changes']) {
    assert.ok(!held(win, id), id + ' is back in reach');
    assert.ok(byId(win, id).textContent.includes('not a git repository'));
    assert.ok(!byId(win, id).textContent.includes('box'));
  }
}

async function testAFileOfTheMachineIsSavedAndReloadedThere() {
  const {win, posted, created} = boot();
  goToBox(win);
  answerListing(win, posted, '/srv/proj', 'gpu-box', [FILE]);
  const chat = win._testApi.getActiveTabId();
  send(win, {
    type: 'fileContent',
    tabId: chat,
    machine: 'gpu-box',
    path: '/srv/proj/main.py',
    name: 'main.py',
    content: 'print(1)\n',
    version: 'v1',
  });
  await waitFor(() => created.length === 1, 'the file opened as a content tab');
  const [content] = fileTabs(win);
  assert.strictEqual(content.contentPath, '/srv/proj/main.py');
  // Switching from the file back to Explorer keeps the same machine.
  showApp(win, 'explorer');
  posted.length = 0;
  click(win, byId(win, 'explorer-refresh'));
  assert.strictEqual(msgs(posted, 'listDir')[0].machine, 'gpu-box');
  assert.strictEqual(msgs(posted, 'listDir')[0].path, '/srv/proj');
  win._testApi.switchToTab(content.id);
  created[0].editor._type('print(2)\n');
  posted.length = 0;
  click(win, win.document.querySelector('.content-save-btn'));
  const saves = msgs(posted, 'saveFile');
  assert.strictEqual(saves.length, 1);
  assert.strictEqual(saves[0].machine, 'gpu-box');
  assert.strictEqual(saves[0].workDir, '/srv/proj');
  assert.strictEqual(saves[0].path, '/srv/proj/main.py');
  // The machine refuses the save (the file changed there): "Reload
  // from disk" reads the file from the machine again.
  send(win, {
    type: 'fileSaved',
    ok: false,
    conflict: true,
    error: 'changed on disk',
    token: saves[0].token,
    tabId: chat,
    path: '/srv/proj/main.py',
    name: 'main.py',
    machine: 'gpu-box',
  });
  posted.length = 0;
  const conflict = win.document.querySelector(
    '.inline-question[data-question-id^="file-save-conflict-"]',
  );
  assert.ok(conflict, 'the conflict question');
  assert.ok(
    conflict.previousElementSibling.classList.contains('content-save-bar') &&
      conflict.parentNode.classList.contains('content-tab-view'),
    "it is asked in the file's own view, under its Save bar",
  );
  assert.strictEqual(
    all(win, '.kiss-notification').length,
    0,
    'and not in the notification area',
  );
  click(win, questionButton(conflict, 'Reload from disk'));
  const reloads = msgs(posted, 'openFile');
  assert.strictEqual(reloads.length, 1);
  assert.strictEqual(reloads[0].machine, 'gpu-box');
  assert.strictEqual(reloads[0].path, '/srv/proj/main.py');
  assert.strictEqual(reloads[0].workDir, '/srv/proj');
  // The machine's daemon echoes the request's token on its reply.
  send(win, {
    type: 'fileContent',
    tabId: chat,
    token: reloads[0].token,
    machine: 'gpu-box',
    path: '/srv/proj/main.py',
    name: 'main.py',
    content: 'print(9)\n',
    version: 'v3',
  });
  await waitFor(() => created.length === 2, 'the reload rebuilt the editor');
  assert.strictEqual(created[1].editor.getModel().getValue(), 'print(9)\n');
  // Even once the chat is brought home, the file stays the machine's.
  win._testApi.switchToTab(chat);
  pickMachine(win, '');
  win._testApi.switchToTab(content.id);
  posted.length = 0;
  created[1].editor._type('print(3)\n');
  click(win, win.document.querySelector('.content-save-btn'));
  assert.strictEqual(msgs(posted, 'saveFile')[0].machine, 'gpu-box');
}

/**
 * A chat of gpu-box that is in a project there runs in the project's
 * folder when it has one: the Explorer browses that folder from the
 * moment the chat joins the project, and a file opened for the chat
 * then is saved under it.  A file whose chat is gone when gpu-box
 * answers, and one that another machine answers for the chat, are
 * saved under that machine's own folder.
 */
async function testTheViewsBrowseTheFolderOfTheChatsProject() {
  const {win, posted, created, listed} = boot();
  // The first page of the Chats list names the registered machines:
  // the page keeps the projects of those from then on.
  send(win, {
    type: 'history',
    offset: 0,
    generation: listed.generation,
    sessions: [],
    machines: ['gpu-box'],
  });
  goToBox(win);
  answerListing(win, posted, '/srv/proj', 'gpu-box', []);
  send(win, {
    type: 'projects',
    machine: 'gpu-box',
    forwarded: true,
    projects: [
      project('g1', 'Training', {default_work_dir: '/srv/train'}, NOW),
    ],
    chatProjects: {},
  });
  pickProject(win, 'g1');
  assert.deepStrictEqual(rootPaths(win), ['/srv/proj'], 'kept meanwhile');
  const req = answerListing(win, posted, '/srv/train', 'gpu-box', []);
  assert.strictEqual(req.workDir, '/srv/train');
  assert.deepStrictEqual(rootPaths(win), ['/srv/train']);
  const mine = {
    type: 'fileContent',
    tabId: win._testApi.getActiveTabId(),
    machine: 'gpu-box',
    path: '/srv/train/run.py',
    name: 'run.py',
    content: 'print(1)\n',
    version: 'v1',
  };
  send(win, {type: 'machineWorkDirs', machine: 'old-box', workDir: '/old'});
  const others = [
    {},
    {tabId: 'closed', path: '/srv/proj/b.py', name: 'b.py'},
    {machine: 'old-box', path: '/old/c.py', name: 'c.py'},
  ];
  for (const [n, other] of others.entries()) {
    send(win, Object.assign({}, mine, other));
    await waitFor(() => fileTabs(win).length === n + 1, 'the file has a tab');
    win._testApi.switchToTab(fileTabs(win)[n].id);
    await waitFor(() => created.length === n + 1, 'and its editor');
    created[n].editor._type('print(2)\n');
    click(win, saveButton(win));
  }
  assert.deepStrictEqual(
    msgs(posted, 'saveFile').map(m => m.workDir),
    ['/srv/train', '/srv/proj', '/old'],
  );
}

async function testTheSamePathOnTwoMachinesIsTwoFiles() {
  const {win, posted, created} = boot();
  const chat = win._testApi.getActiveTabId();
  // This daemon's /work/ws/notes.txt, then gpu-box's: the reply's
  // machine stamp tells them apart, whatever the chat's machine is
  // when it lands (the pick was made before the machine's reply came).
  send(win, {
    type: 'fileContent',
    tabId: chat,
    path: '/work/ws/notes.txt',
    name: 'notes.txt',
    content: 'home\n',
    version: 'h1',
  });
  await waitFor(() => created.length === 1, 'the home file opened');
  goToBox(win);
  win._testApi.switchToTab(chat);
  pickMachine(win, '');
  send(win, {
    type: 'fileContent',
    tabId: chat,
    machine: 'gpu-box',
    path: '/work/ws/notes.txt',
    name: 'notes.txt',
    content: 'box\n',
    version: 'b1',
  });
  await waitFor(
    () => created.length === 2,
    "the machine's file opened as its own tab",
  );
  const contentTabs = fileTabs(win);
  assert.strictEqual(contentTabs.length, 2, 'two tabs for the two files');
  assert.strictEqual(created[0].editor.getModel().getValue(), 'home\n');
  assert.strictEqual(created[1].editor.getModel().getValue(), 'box\n');
  // Each saves where it came from.
  win._testApi.switchToTab(contentTabs[1].id);
  posted.length = 0;
  created[1].editor._type('box 2\n');
  click(win, saveButton(win));
  assert.strictEqual(msgs(posted, 'saveFile')[0].machine, 'gpu-box');
  assert.strictEqual(msgs(posted, 'saveFile')[0].workDir, '/srv/proj');
  win._testApi.switchToTab(contentTabs[0].id);
  posted.length = 0;
  created[0].editor._type('home 2\n');
  click(win, saveButton(win));
  assert.strictEqual(msgs(posted, 'saveFile')[0].machine, undefined);
  assert.strictEqual(msgs(posted, 'saveFile')[0].workDir, '/work/ws');
  // A reply without a stamp is this daemon's own file even for a chat
  // bound (and picked) to a machine: the daemon stamps every reply a
  // machine answers (sidebar_panels.machine_workspace_reply), and a
  // transcript link of an earlier local task opens unstamped.  Its
  // save goes here, not to the machine (audit 2026-10-16, mainjs-1 F1).
  win._testApi.switchToTab(chat);
  pickMachine(win, 'gpu-box');
  send(win, {
    type: 'fileContent',
    tabId: chat,
    path: '/srv/proj/out.txt',
    name: 'out.txt',
    content: 'out\n',
    version: 'o1',
  });
  await waitFor(() => created.length === 3, 'the local file opened');
  const local = fileTabs(win)[2];
  win._testApi.switchToTab(local.id);
  posted.length = 0;
  created[2].editor._type('out 2\n');
  click(win, saveButton(win));
  assert.strictEqual(msgs(posted, 'saveFile')[0].machine, undefined);
}

function testAnActionKeepsTheMachineItWasPickedOn() {
  const {win, posted} = boot();
  goToBox(win);
  answerListing(win, posted, '/srv/proj', 'gpu-box', [DIR, FILE]);
  // Delete asks first, in the row of the machine's file.
  posted.length = 0;
  rightClick(win, rowFor(win, '/srv/proj/main.py'));
  click(win, menuItem(win, 'Delete'));
  assert.strictEqual(
    question(win, 'fs-delete').parentNode,
    rowFor(win, '/srv/proj/main.py'),
    'the question is in the row of the file it is about',
  );
  assert.strictEqual(all(win, '.kiss-notification').length, 0);
  click(win, questionButton(question(win, 'fs-delete'), 'Delete'));
  const deletes = msgs(posted, 'fsAction');
  assert.strictEqual(deletes.length, 1);
  assert.strictEqual(
    deletes[0].machine,
    'gpu-box',
    'deleted where it was picked',
  );
  assert.strictEqual(deletes[0].path, '/srv/proj/main.py');
  // Asked again, and the chat comes home while the question is up: the
  // question leaves with the machine's tree, so it cannot be answered
  // over this machine's files, and nothing more is deleted.
  rightClick(win, rowFor(win, '/srv/proj/main.py'));
  click(win, menuItem(win, 'Delete'));
  assert.ok(question(win, 'fs-delete'), 'asked again');
  pickMachine(win, '');
  answerListing(win, posted, '/work/ws', '', [
    {name: 'home.txt', path: '/work/ws/home.txt', isDir: false},
  ]);
  assert.strictEqual(
    all(win, '.inline-question').length,
    0,
    'no question is left once the tree shows this machine',
  );
  assert.strictEqual(all(win, '.kiss-notification').length, 0);
  assert.strictEqual(msgs(posted, 'fsAction').length, 1, 'nothing more sent');
  posted.length = 0;
  // Cut on this machine, pasted on the machine: refused.
  rightClick(win, rowFor(win, '/work/ws/home.txt'));
  click(win, menuItem(win, 'Cut'));
  pickMachine(win, 'gpu-box');
  answerListing(win, posted, '/srv/proj', 'gpu-box', [DIR, FILE]);
  posted.length = 0;
  rightClick(win, rowFor(win, '/srv/proj/pkg'));
  click(win, menuItem(win, 'Paste'));
  assert.strictEqual(msgs(posted, 'fsAction').length, 0, 'nothing moved');
  assert.ok(
    Array.from(win.document.querySelectorAll('.kiss-notification-error')).some(
      el => el.textContent.includes('another machine'),
    ),
    'the refusal is reported',
  );
  // Cut and pasted on the machine: moved there.
  rightClick(win, rowFor(win, '/srv/proj/main.py'));
  click(win, menuItem(win, 'Cut'));
  posted.length = 0;
  rightClick(win, rowFor(win, '/srv/proj/pkg'));
  click(win, menuItem(win, 'Paste'));
  const moves = msgs(posted, 'fsAction');
  assert.strictEqual(moves.length, 1);
  assert.strictEqual(moves[0].action, 'move');
  assert.strictEqual(moves[0].machine, 'gpu-box');
  assert.strictEqual(moves[0].dest, '/srv/proj/pkg');
  // pkg already holds a main.py.  The question is asked in the row of
  // pkg (the folder is collapsed, so the main.py in the way has no row
  // of its own); Replace retries the move on gpu-box.
  send(win, {
    type: 'fsResult',
    token: moves[0].token,
    machine: 'gpu-box',
    error: 'exists',
    exists: true,
  });
  posted.length = 0;
  // Keyed by the machine too: the same path on this machine is
  // another file, with a question of its own.
  const clashId = overwriteId('gpu-box', '/srv/proj/pkg', 'main.py');
  const clash = question(win, clashId);
  assert.ok(clash, 'the overwrite question is up');
  assert.strictEqual(clash.parentNode, rowFor(win, '/srv/proj/pkg'));
  assert.strictEqual(toastById(win, clashId), null, 'not a notification');
  click(win, questionButton(clash, 'Replace'));
  const retries = msgs(posted, 'fsAction');
  assert.strictEqual(retries.length, 1, 'Replace retries the move');
  assert.strictEqual(retries[0].action, 'move');
  assert.strictEqual(retries[0].overwrite, true);
  assert.strictEqual(
    retries[0].machine,
    'gpu-box',
    'retried where it was picked',
  );
  // Pasted once more, and the chat comes home before the machine
  // answers: its tree is not on screen to ask in, so nothing is asked
  // and nothing replaced, and a notice says so.
  posted.length = 0;
  rightClick(win, rowFor(win, '/srv/proj/pkg'));
  click(win, menuItem(win, 'Paste'));
  const again = msgs(posted, 'fsAction');
  assert.strictEqual(again.length, 1);
  assert.strictEqual(again[0].overwrite, false);
  pickMachine(win, '');
  answerListing(win, posted, '/work/ws', '', [
    {name: 'home.txt', path: '/work/ws/home.txt', isDir: false},
  ]);
  posted.length = 0;
  send(win, {
    type: 'fsResult',
    token: again[0].token,
    machine: 'gpu-box',
    error: 'exists',
    exists: true,
  });
  assert.strictEqual(all(win, '.inline-question').length, 0, 'not asked');
  assert.strictEqual(
    toastById(win, 'sidebar-action-error').querySelector(
      '.kiss-notification-message',
    ).textContent,
    "A file or folder named 'main.py' already exists in the destination " +
      'folder. Nothing was replaced.',
  );
  assert.strictEqual(msgs(posted, 'fsAction').length, 0, 'nothing retried');
}

function testAHomeChatSendsNothingStamped() {
  const {win, posted} = boot();
  click(win, byId(win, 'explorer-refresh'));
  showApp(win, 'source-control');
  click(win, byId(win, 'scm-refresh'));
  const stamped = posted.filter(m => m && m.machine !== undefined);
  assert.deepStrictEqual(stamped, []);
  assert.strictEqual(msgs(posted, 'listDir')[0].workDir, '/work/ws');
  assert.strictEqual(msgs(posted, 'gitStatus')[0].workDir, '/work/ws');
}

const tests = [
  [
    "the Explorer shows the machine's folder",
    testTheExplorerShowsTheMachinesFolder,
  ],
  [
    "Source Control shows the machine's repository",
    testSourceControlShowsTheMachinesRepository,
  ],
  ["the daemon's binding moves the views", testTheDaemonsBindingMovesTheViews],
  [
    'an unchanged workspace is never blanked',
    testAnUnchangedWorkspaceIsNeverBlanked,
  ],
  [
    'a listing asked ahead is not shown once the chat moved on',
    testAListingAskedAheadIsNotShownOnceTheChatMovedOn,
  ],
  [
    'Source Control keeps its rows until the next workspace answers',
    testSourceControlKeepsItsRowsUntilTheNextWorkspaceAnswers,
  ],
  [
    'a file of the machine is saved and reloaded there',
    testAFileOfTheMachineIsSavedAndReloadedThere,
  ],
  [
    "the views browse the folder of the chat's project on the machine",
    testTheViewsBrowseTheFolderOfTheChatsProject,
  ],
  [
    'the same path on two machines is two files',
    testTheSamePathOnTwoMachinesIsTwoFiles,
  ],
  [
    'an action keeps the machine it was picked on',
    testAnActionKeepsTheMachineItWasPickedOn,
  ],
  ['a home chat sends nothing stamped', testAHomeChatSendsNothingStamped],
];

const {test, report} = makeRunner({windows});

(async () => {
  for (const [name, fn] of tests) await test(name, fn);
  report('sidebarViewsFollowMachine');
})();
