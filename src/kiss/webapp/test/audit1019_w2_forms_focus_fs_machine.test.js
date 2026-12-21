// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// End-to-end (JSDOM) tests, remote webapp (main.js audit W2, 2026-10-19):
//
// * W2-1: a Schedule row's in-place editor is rebuilt on every
//   `cronJobs` reply (the 30 s poll, another row's action).
//   The rebuild must not steal the keyboard: a field the user is typing
//   in keeps focus and its caret, and focus elsewhere (the chat
//   composer) stays there.  Only the user's click on Edit focuses
//   the form's first field.
// * W2-2: an fsResult rename / delete follows only the content tabs of
//   the machine the action ran on (the same path on two machines is two
//   files), and a rename repaints the editor's save-bar path.
// * W2-7: "Compare with Selected" follows a rename of the selected file,
//   is withdrawn when the file is deleted, and is not offered on another
//   machine's tree.

/* global require */

'use strict';

const assert = require('assert');
const path = require('path');
const {
  makePage: makeChatPage,
  send,
  byId,
  waitFor,
  stubRaf,
  fakeMatchMedia,
  stubMonaco,
  pickMachine,
  click: harnessClick,
  ofType,
  fakeIntervals,
} = require('./simplify2_harness');
const {
  all,
  key,
  showPane,
  menuItem,
  rightClick,
  explorerRow,
  question,
  questionButton,
  makeRunner,
} = require('./ui_antipattern_harness');
const {answerListing} = require('./workdir_helpers');

const openWindows = [];

function makePage() {
  let editors;
  const {win, posted} = makeChatPage({
    bodyClass: 'remote-chat',
    extraScripts: ['contentContextMenu.js', 'treeContextMenu.js'],
    beforeScripts(win) {
      openWindows.push(win);
      stubRaf(win);
      // The polls are recorded, not run: a test delivers replies by hand.
      fakeIntervals(win);
      fakeMatchMedia(win, true);
      editors = stubMonaco(win);
    },
  });
  return {win, posted, editors};
}

function click(win, el) {
  assert.ok(el, 'the element to click exists');
  harnessClick(win, el);
}

function closeMenu(win) {
  key(win, win.document, 'Escape');
}

/** The Explorer row for path *p*, which must be listed. */
function rowFor(win, p) {
  const row = explorerRow(win, p);
  assert.ok(row, 'the row for ' + p + ' exists');
  return row;
}

/** Rename *p* through the Explorer's inline box; returns the fsAction sent. */
function renameInExplorer(win, posted, p, newName) {
  rightClick(win, rowFor(win, p));
  click(win, menuItem(win, 'Rename...'));
  const input = win.document.querySelector('input.explorer-input');
  assert.ok(input, 'the rename box');
  input.value = newName;
  posted.length = 0;
  key(win, input, 'Enter');
  const sent = ofType(posted, 'fsAction');
  assert.strictEqual(sent.length, 1, 'one rename sent');
  assert.strictEqual(sent[0].action, 'rename');
  return sent[0];
}

/**
 * Delete *p* through the Explorer's menu and the question asked in the
 * entry's row; returns the fsAction sent.
 */
function deleteInExplorer(win, posted, p) {
  const row = rowFor(win, p);
  rightClick(win, row);
  click(win, menuItem(win, 'Delete'));
  posted.length = 0;
  const asked = question(win, 'fs-delete');
  assert.ok(asked, 'the delete confirmation');
  assert.strictEqual(asked.parentNode, row, 'asked in the row of ' + p);
  assert.strictEqual(
    all(win, '[data-notification-id="fs-delete"]').length,
    0,
    'and not in the notification area',
  );
  click(win, questionButton(asked, 'Delete'));
  assert.strictEqual(question(win, 'fs-delete'), null, 'the answer closes it');
  const sent = ofType(posted, 'fsAction');
  assert.strictEqual(sent.length, 1, 'one delete sent');
  assert.strictEqual(sent[0].action, 'delete');
  return sent[0];
}

const NOW = Date.now() / 1000;
const MACHINES = [
  {
    name: 'laptop',
    local: true,
    status: 'reachable',
    address: 'https://10.0.0.5:8787',
    ip: '10.0.0.5',
    port: 8787,
  },
  {
    name: 'gpu-box',
    label: 'gpu.lab',
    status: 'reachable',
    address: 'https://gpu:8787',
    ip: '10.0.0.9',
    port: 8787,
  },
];
const BOX_DIRS = {
  type: 'machineWorkDirs',
  machine: 'gpu-box',
  workDir: '/srv/proj',
  recentWorkDirs: [{path: '/srv/proj', ts: NOW}],
  error: '',
};
const HOME_FILES = [
  {name: 'a.py', path: '/work/ws/a.py', isDir: false},
  {name: 'b.py', path: '/work/ws/b.py', isDir: false},
];
const BOX_FILES = [
  {name: 'a.py', path: '/srv/proj/a.py', isDir: false},
  {name: 'b.py', path: '/srv/proj/b.py', isDir: false},
];

function job(fields) {
  return Object.assign(
    {
      id: 'a',
      name: 'Nightly',
      schedule: 'every 1h',
      kind: 'prompt',
      what: 'summarize',
      enabled: true,
      running: false,
      nextRunAt: '',
      lastRunAt: '',
      lastStatus: '',
    },
    fields,
  );
}

/** A page on this daemon's /work/ws with the Explorer expanded and loaded. */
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
  showPane(win, 'meta-explorer-tab');
  answerListing(win, posted, '/work/ws', '', HOME_FILES);
  posted.length = 0;
  return made;
}

/** Bind the active chat to gpu-box and list its folder. */
function goToBox(win, posted) {
  pickMachine(win, 'gpu-box');
  send(win, BOX_DIRS);
  answerListing(win, posted, '/srv/proj', 'gpu-box', BOX_FILES);
  posted.length = 0;
}

function focusWithCaret(win, field, at) {
  field.focus();
  field.setSelectionRange(at, at);
  assert.strictEqual(win.document.activeElement, field);
}

function assertCaret(win, field, at, why) {
  assert.strictEqual(win.document.activeElement, field, why + ': focus');
  assert.strictEqual(field.selectionStart, at, why + ': selectionStart');
  assert.strictEqual(field.selectionEnd, at, why + ': selectionEnd');
}

function testScheduleEditorKeepsTheKeyboardAcrossAPoll() {
  const {win} = boot();
  showPane(win, 'meta-schedule-tab');
  const jobs = [job({id: 'a'}), job({id: 'b', name: 'Weekly'})];
  send(win, {type: 'cronJobs', jobs});
  const list = byId(win, 'meta-schedule-list');
  // The user's click on Edit focuses the first field.
  click(win, list.children[0].querySelector('.sidebar-item-edit'));
  let form = list.children[0].querySelector('form');
  assert.strictEqual(
    win.document.activeElement,
    form.elements.name,
    'Edit focuses Name',
  );
  // Typing in Task when the poll lands: the caret stays in Task.
  form.elements.what.value = 'summarize my email';
  focusWithCaret(win, form.elements.what, 2);
  send(win, {type: 'cronJobs', jobs});
  form = list.children[0].querySelector('form');
  assert.ok(form, 'the editor survived the poll');
  assert.strictEqual(
    form.elements.what.value,
    'summarize my email',
    'with the draft',
  );
  assertCaret(win, form.elements.what, 2, 'the poll');
  // Another row's action reply lands the same way.
  focusWithCaret(win, form.elements.schedule, 3);
  send(win, {type: 'cronJobs', jobs, action: 'pause', error: ''});
  form = list.children[0].querySelector('form');
  assertCaret(win, form.elements.schedule, 3, "another row's action");
  // Focus in the chat composer (the editor left open) stays there.
  const composer = byId(win, 'task-input');
  composer.focus();
  send(win, {type: 'cronJobs', jobs});
  assert.ok(list.children[0].querySelector('form'), 'the editor is still open');
  assert.strictEqual(
    win.document.activeElement,
    composer,
    'the composer kept focus',
  );
  // A refused update re-opens the editor; the user was in Task.
  form = list.children[0].querySelector('form');
  focusWithCaret(win, form.elements.what, 5);
  click(win, form.querySelector('.sidebar-inline-form-save'));
  send(win, {type: 'cronJobs', jobs, action: 'update', error: 'never fires'});
  form = list.children[0].querySelector('form');
  assertCaret(win, form.elements.what, 5, 'a refusal');
}

/** Open the same path as a file of this machine and of gpu-box. */
async function openOnBothMachines(win, editors, p) {
  const chat = win._testApi.getActiveTabId();
  const before = editors.length;
  send(win, {
    type: 'fileContent',
    tabId: chat,
    path: p,
    name: path.basename(p),
    content: 'home\n',
    version: 'h1',
  });
  await waitFor(() => editors.length === before + 1, 'the home file opened');
  send(win, {
    type: 'fileContent',
    tabId: chat,
    machine: 'gpu-box',
    path: p,
    name: path.basename(p),
    content: 'box\n',
    version: 'b1',
  });
  await waitFor(
    () => editors.length === before + 2,
    "the machine's file opened",
  );
  const tabs = win._testApi
    .openTabs()
    .filter(t => t.isContentTab && t.contentPath === p);
  const home = tabs.find(t => t.ownerBrowseMachine === '');
  const box = tabs.find(t => t.ownerBrowseMachine === 'gpu-box');
  assert.ok(home && box, 'one tab per machine');
  return {home, box};
}

function savePathOf(win, tabId) {
  const view = win.document.querySelector(
    '.content-tab-view[data-tab-id="' + tabId + '"] .content-save-path',
  );
  assert.ok(view, 'the save bar of ' + tabId);
  return view.title;
}

async function testRenameFollowsOnlyTheMachinesTabs() {
  const {win, posted, editors} = boot();
  goToBox(win, posted);
  const {home, box} = await openOnBothMachines(win, editors, '/srv/proj/a.py');
  // The chat still browses gpu-box: rename a.py there.
  win._testApi.switchToTab(win._testApi.openTabs()[0].id);
  const req = renameInExplorer(win, posted, '/srv/proj/a.py', 'c.py');
  assert.strictEqual(req.machine, 'gpu-box');
  send(win, {
    type: 'fsResult',
    token: req.token,
    action: 'rename',
    path: '/srv/proj/c.py',
    machine: 'gpu-box',
  });
  const after = win._testApi.openTabs();
  const homeAfter = after.find(t => t.id === home.id);
  const boxAfter = after.find(t => t.id === box.id);
  assert.strictEqual(
    boxAfter.contentPath,
    '/srv/proj/c.py',
    "the machine's editor follows",
  );
  assert.strictEqual(boxAfter.title, 'c.py');
  assert.strictEqual(
    homeAfter.contentPath,
    '/srv/proj/a.py',
    "this machine's editor stays",
  );
  assert.strictEqual(homeAfter.title, 'a.py');
  assert.strictEqual(
    savePathOf(win, box.id),
    '/srv/proj/c.py',
    'the save bar repainted',
  );
  assert.strictEqual(savePathOf(win, home.id), '/srv/proj/a.py');
}

async function testDeleteClosesOnlyTheMachinesTabs() {
  const {win, posted, editors} = boot();
  goToBox(win, posted);
  const {home, box} = await openOnBothMachines(win, editors, '/srv/proj/a.py');
  win._testApi.switchToTab(win._testApi.openTabs()[0].id);
  const req = deleteInExplorer(win, posted, '/srv/proj/a.py');
  assert.strictEqual(req.machine, 'gpu-box');
  send(win, {
    type: 'fsResult',
    token: req.token,
    action: 'delete',
    path: '/srv/proj/a.py',
    machine: 'gpu-box',
  });
  const ids = win._testApi.openTabs().map(t => t.id);
  assert.ok(!ids.includes(box.id), "the machine's editor closed");
  assert.ok(ids.includes(home.id), "this machine's editor stays open");
}

function testCompareWithSelectedFollowsRenameAndDelete() {
  const {win, posted} = boot();
  rightClick(win, rowFor(win, '/work/ws/a.py'));
  click(win, menuItem(win, 'Select for Compare'));
  rightClick(win, rowFor(win, '/work/ws/b.py'));
  assert.ok(
    menuItem(win, 'Compare with Selected'),
    'offered after a selection',
  );
  closeMenu(win);
  // Renamed: the item compares against the new path.
  let req = renameInExplorer(win, posted, '/work/ws/a.py', 'c.py');
  send(win, {
    type: 'fsResult',
    token: req.token,
    action: 'rename',
    path: '/work/ws/c.py',
  });
  answerListing(win, posted, '/work/ws', '', [
    {name: 'c.py', path: '/work/ws/c.py', isDir: false},
    HOME_FILES[1],
  ]);
  rightClick(win, rowFor(win, '/work/ws/b.py'));
  posted.length = 0;
  click(win, menuItem(win, 'Compare with Selected'));
  const compare = ofType(posted, 'fsAction');
  assert.strictEqual(compare.length, 1);
  assert.strictEqual(compare[0].action, 'compare');
  assert.strictEqual(compare[0].path, '/work/ws/c.py', 'the renamed path');
  assert.strictEqual(compare[0].dest, '/work/ws/b.py');
  // Deleted: the item is withdrawn.
  req = deleteInExplorer(win, posted, '/work/ws/c.py');
  send(win, {
    type: 'fsResult',
    token: req.token,
    action: 'delete',
    path: '/work/ws/c.py',
  });
  answerListing(win, posted, '/work/ws', '', [HOME_FILES[1]]);
  rightClick(win, rowFor(win, '/work/ws/b.py'));
  assert.ok(
    !menuItem(win, 'Compare with Selected'),
    'withdrawn after the delete',
  );
  assert.ok(menuItem(win, 'Select for Compare'));
  closeMenu(win);
}

function testCompareWithSelectedStaysOnItsMachine() {
  const {win, posted} = boot();
  rightClick(win, rowFor(win, '/work/ws/a.py'));
  click(win, menuItem(win, 'Select for Compare'));
  goToBox(win, posted);
  rightClick(win, rowFor(win, '/srv/proj/b.py'));
  assert.ok(
    !menuItem(win, 'Compare with Selected'),
    "not offered on another machine's tree",
  );
  closeMenu(win);
  // Back home, the selection is still good.
  pickMachine(win, '');
  answerListing(win, posted, '/work/ws', '', HOME_FILES);
  rightClick(win, rowFor(win, '/work/ws/b.py'));
  assert.ok(menuItem(win, 'Compare with Selected'), 'offered again at home');
  closeMenu(win);
  // gpu-box has a workspace at the same path: its a.py is another file,
  // so renaming it, and deleting the a.py written there later, leave
  // this machine's pick alone.
  pickMachine(win, 'gpu-box');
  send(win, Object.assign({}, BOX_DIRS, {workDir: '/work/ws'}));
  answerListing(win, posted, '/work/ws', 'gpu-box', HOME_FILES);
  let req = renameInExplorer(win, posted, '/work/ws/a.py', 'c.py');
  assert.strictEqual(req.machine, 'gpu-box');
  send(win, {
    type: 'fsResult',
    token: req.token,
    action: 'rename',
    path: '/work/ws/c.py',
    machine: 'gpu-box',
  });
  answerListing(win, posted, '/work/ws', 'gpu-box', [
    ...HOME_FILES,
    {name: 'c.py', path: '/work/ws/c.py', isDir: false},
  ]);
  req = deleteInExplorer(win, posted, '/work/ws/a.py');
  assert.strictEqual(req.machine, 'gpu-box');
  send(win, {
    type: 'fsResult',
    token: req.token,
    action: 'delete',
    path: '/work/ws/a.py',
    machine: 'gpu-box',
  });
  pickMachine(win, '');
  answerListing(win, posted, '/work/ws', '', HOME_FILES);
  rightClick(win, rowFor(win, '/work/ws/b.py'));
  const item = menuItem(win, 'Compare with Selected');
  assert.ok(item, 'still offered at home');
  posted.length = 0;
  click(win, item);
  const compare = ofType(posted, 'fsAction');
  assert.strictEqual(compare.length, 1, 'one compare sent');
  assert.strictEqual(
    compare[0].path,
    '/work/ws/a.py',
    "this machine's pick keeps its path",
  );
  // A pick made on gpu-box is withdrawn when it is deleted there.
  goToBox(win, posted);
  rightClick(win, rowFor(win, '/srv/proj/a.py'));
  click(win, menuItem(win, 'Select for Compare'));
  req = deleteInExplorer(win, posted, '/srv/proj/a.py');
  send(win, {
    type: 'fsResult',
    token: req.token,
    action: 'delete',
    path: '/srv/proj/a.py',
    machine: 'gpu-box',
  });
  answerListing(win, posted, '/srv/proj', 'gpu-box', [BOX_FILES[1]]);
  rightClick(win, rowFor(win, '/srv/proj/b.py'));
  assert.ok(
    !menuItem(win, 'Compare with Selected'),
    'withdrawn on the machine',
  );
  closeMenu(win);
}

function testCompareWithSelectedReadsTheSelectionWhenClicked() {
  const {win, posted} = boot();
  const errors = [];
  win.addEventListener('error', e => {
    errors.push(e.message);
    e.preventDefault();
  });
  rightClick(win, rowFor(win, '/work/ws/a.py'));
  click(win, menuItem(win, 'Select for Compare'));
  // The delete of the selected file is in flight when b.py's menu
  // opens, so the item is still offered...
  const req = deleteInExplorer(win, posted, '/work/ws/a.py');
  rightClick(win, rowFor(win, '/work/ws/b.py'));
  const compare = menuItem(win, 'Compare with Selected');
  assert.ok(compare, 'offered while the delete is pending');
  // ...and the reply withdraws the selection under the open menu.
  send(win, {
    type: 'fsResult',
    token: req.token,
    action: 'delete',
    path: '/work/ws/a.py',
  });
  assert.ok(compare.isConnected, 'the menu stayed open');
  posted.length = 0;
  click(win, compare);
  assert.deepStrictEqual(errors, [], 'the click must not throw');
  assert.deepStrictEqual(
    ofType(posted, 'fsAction'),
    [],
    'nothing is compared against a deleted file',
  );
  // A rename landing under the open menu is followed the same way.
  rightClick(win, rowFor(win, '/work/ws/a.py'));
  click(win, menuItem(win, 'Select for Compare'));
  const rename = renameInExplorer(win, posted, '/work/ws/a.py', 'c.py');
  rightClick(win, rowFor(win, '/work/ws/b.py'));
  const compareRenamed = menuItem(win, 'Compare with Selected');
  assert.ok(compareRenamed, 'offered while the rename is pending');
  send(win, {
    type: 'fsResult',
    token: rename.token,
    action: 'rename',
    path: '/work/ws/c.py',
  });
  posted.length = 0;
  click(win, compareRenamed);
  const sent = ofType(posted, 'fsAction');
  assert.strictEqual(sent.length, 1, 'one compare sent');
  assert.strictEqual(sent[0].path, '/work/ws/c.py', 'against the new path');
  assert.strictEqual(sent[0].dest, '/work/ws/b.py');
  assert.deepStrictEqual(errors, []);
}

const tests = [
  [
    'Schedule: the editor keeps the keyboard across a poll',
    testScheduleEditorKeepsTheKeyboardAcrossAPoll,
  ],
  [
    'Compare with Selected reads the selection when clicked',
    testCompareWithSelectedReadsTheSelectionWhenClicked,
  ],
  [
    "a rename follows only the machine's editors",
    testRenameFollowsOnlyTheMachinesTabs,
  ],
  [
    "a delete closes only the machine's editors",
    testDeleteClosesOnlyTheMachinesTabs,
  ],
  [
    'Compare with Selected follows a rename and a delete',
    testCompareWithSelectedFollowsRenameAndDelete,
  ],
  [
    'Compare with Selected stays on its machine',
    testCompareWithSelectedStaysOnItsMachine,
  ],
];

// The runner closes the pages a test built when it has ended.
const {test, report} = makeRunner({windows: openWindows});

(async () => {
  for (const [name, fn] of tests) await test(name, fn);
  report('audit1019_w2_forms_focus_fs_machine');
})();
