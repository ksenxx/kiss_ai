// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// End-to-end (jsdom) tests of where a chat's folder pick and model pick
// live: with the chat's tab in the daemon's tab registry.  The real
// media/chat.html + media/main.js, fed the events the daemon emits.
//
// * The rows of `tabs_state` name every tab's picks (`pickedWorkDir`,
//   `pickedModel`, `pickedModelMachine`): the page shows them and its
//   next submit carries them, wherever they were made, and a pick that
//   is gone from a row is gone here.  The page keeps none of its own: a
//   reloaded page has the picks the daemon lists.  A chat in a project
//   runs in its project's folder, whatever folder its row names.
// * A pick made here is shown at once and told to the daemon with the
//   tab and a token (`pickWorkDir`, `selectModel`).  It stands until the
//   snapshot that echoes the token, whatever older snapshots say, and
//   that snapshot decides: a pick the daemon refused is taken back.
// * The first pick in a chat the daemon does not list yet announces the
//   tab first (`openTab`).  A sub-agent's tab and a file's are no chats
//   of the registry: they are never announced.
// * After a reconnect a pick that went out on the connection that died
//   is the daemon's to confirm; one the transport still owes stands.
// * A folder picked on another surface joins the folder lists at once
//   (`recentWorkDirs`).

'use strict';

const assert = require('assert');
const {
  makePage,
  send,
  click,
  byId,
  ofType,
  lastMsg,
  typeInto,
  pickMachine,
  stubRaf,
} = require('./simplify2_harness');
const {makeRunner} = require('./ui_antipattern_harness');
const {
  currentDir,
  optionLabels,
  pick,
  errorNotifications,
  answerWorkDirCheck,
  assertJsonEqual,
} = require('./workdir_helpers');
const {MACHINES} = require('./settings_helpers');

const windows = [];
const {test, report} = makeRunner({windows});

const NOW = Date.now() / 1000;
const RECENT = [
  {path: '/home/u', ts: NOW},
  {path: '/work/other', ts: NOW - 60},
  {path: '/work/third', ts: NOW - 120},
];
const MODELS = ['base', 'other', 'fresh'].map(name => ({
  name,
  inp: 1,
  out: 2,
  uses: 0,
  last: 0,
  vendor: 'openai',
}));

/**
 * A page that has the daemon's settings (its folder is /home/u) and
 * its model list (its default model is `base`); `initialState` is
 * what a page left behind (a reload).
 */
function openPage(initialState) {
  const page = makePage({
    bodyClass: 'remote-chat',
    modelName: 'base',
    initialState,
    beforeScripts: stubRaf,
    sourceUrl: 'chatdefaults-main.js',
  });
  windows.push(page.win);
  send(page.win, {
    type: 'configData',
    config: {work_dir: '/home/u', recent_work_dirs: RECENT},
    apiKeys: {},
  });
  send(page.win, {type: 'models', models: MODELS, selected: 'base'});
  return page;
}

/** The row of tab `tabId` in the daemon's registry, with its `picks`. */
function row(tabId, picks) {
  return Object.assign({tabId, chatId: '', title: tabId, workDir: ''}, picks);
}

/** The daemon's `tabs_state`: its `rows`, answering the tokens `acks`. */
function snapshot(win, rows, acks) {
  send(win, {type: 'tabs_state', tabs: rows, acks: acks || []});
}

/** The model the pill under the text box shows. */
function pill(win) {
  return byId(win, 'model-name').textContent.replace(/\u200e/g, '');
}

/** The folder the header shows and the model the pill shows. */
function shown(win) {
  return [currentDir(win), pill(win)];
}

/** Pick `dir` in the header and have the daemon list it. */
function pickFolder(win, posted, dir) {
  pick(win, dir);
  answerWorkDirCheck(win, posted, dir);
  return lastMsg(posted, 'pickWorkDir');
}

/** Pick `name` in the picker under the text box. */
function pickModel(win, posted, name) {
  click(win, byId(win, 'model-btn'));
  const rows = win.document.querySelectorAll('#model-list .model-item');
  const wanted = Array.from(rows).find(r =>
    r.textContent.replace(/\u200e/g, '').includes(name),
  );
  assert.ok(wanted, 'the list offers ' + name);
  click(win, wanted);
  return lastMsg(posted, 'selectModel');
}

/** Pick project `id` ('' for none) in the chat header's project drop-down. */
function pickProject(win, id) {
  const select = byId(win, 'chat-project');
  select.value = id;
  select.dispatchEvent(new win.Event('change', {bubbles: true}));
}

/** Send `text` and return the folder and the model its `submit` names. */
function submitted(win, posted, text) {
  const before = ofType(posted, 'submit').length;
  typeInto(win, byId(win, 'task-input'), text);
  click(win, byId(win, 'send-btn'));
  const sent = ofType(posted, 'submit');
  assert.strictEqual(sent.length, before + 1, 'one submit is posted');
  send(win, {type: 'task_done', tabId: sent[before].tabId});
  return [sent[before].workDir, sent[before].model];
}

test('the picks the daemon lists for a tab are shown and run with, wherever they were made, but for the folder of a chat in a project; a reloaded page has them from the daemon alone', () => {
  const before = openPage();
  const {win, posted} = before;
  snapshot(win, [row('t1'), row('t2')]);
  assert.strictEqual(win._testApi.getActiveTabId(), 't1');
  assert.deepStrictEqual(shown(win), ['/home/u', 'base']);

  // Another surface picks a folder and a model for the chat on screen.
  const picked = {pickedWorkDir: '/work/other', pickedModel: 'other'};
  snapshot(win, [row('t1', picked), row('t2')]);
  assert.deepStrictEqual(shown(win), ['/work/other', 'other']);
  assert.deepStrictEqual(submitted(win, posted, 'go'), [
    '/work/other',
    'other',
  ]);
  // In a project that has a folder and a model of its own the chat
  // runs in the project's folder, and on the model picked for it still.
  const settings = {default_work_dir: '/work/paper', default_model: 'fresh'};
  const paper = {id: 'p1', name: 'Paper', description: '', settings};
  send(win, {type: 'projects', projects: [paper], chatProjects: {}});
  pickProject(win, 'p1');
  assert.deepStrictEqual(shown(win), ['/work/paper', 'other']);
  assert.deepStrictEqual(submitted(win, posted, 'write'), [
    '/work/paper',
    'other',
  ]);
  pickProject(win, '');
  assert.deepStrictEqual(shown(win), ['/work/other', 'other']);
  // And for a chat in the background: the chat on screen stays as it
  // is, the other one shows its picks when it comes on screen.
  const others = {pickedWorkDir: '/work/third', pickedModel: 'fresh'};
  snapshot(win, [row('t1', picked), row('t2', others)]);
  assert.deepStrictEqual(shown(win), ['/work/other', 'other']);
  win._testApi.switchToTab('t2');
  assert.deepStrictEqual(shown(win), ['/work/third', 'fresh']);

  // The page is reloaded: it has the picks the daemon lists, and none
  // where the daemon lists none (it kept no copy of its own).
  const state = JSON.parse(JSON.stringify(before.getState()));
  const after = openPage(state);
  snapshot(after.win, [row('t1', picked), row('t2')]);
  assert.strictEqual(after.win._testApi.getActiveTabId(), 't2');
  assert.deepStrictEqual(shown(after.win), ['/home/u', 'base']);
  after.win._testApi.switchToTab('t1');
  assert.deepStrictEqual(shown(after.win), ['/work/other', 'other']);

  // The picks are taken back on another surface (the default was
  // picked there, or the tab came to show another chat).
  snapshot(win, [row('t1'), row('t2')]);
  assert.deepStrictEqual(shown(win), ['/home/u', 'base']);
  win._testApi.switchToTab('t1');
  assert.deepStrictEqual(shown(win), ['/home/u', 'base']);
  assert.deepStrictEqual(submitted(win, posted, 'again'), ['/home/u', 'base']);

  // A model picked for a registered machine counts for the tasks that
  // go to that machine.
  send(win, {type: 'machines', machines: MACHINES, checkedAt: 1});
  const gpu = {pickedModel: 'gpu-b', pickedModelMachine: 'gpu-box'};
  snapshot(win, [row('t1'), row('t2', gpu)]);
  win._testApi.switchToTab('t2');
  assert.deepStrictEqual(shown(win), ['/home/u', 'base']);
  pickMachine(win, 'gpu-box');
  assert.strictEqual(pill(win), 'gpu-b');

  // Showing a pick is no pick: the daemon was told nothing.
  assert.deepStrictEqual(ofType(posted, 'pickWorkDir'), []);
  assert.deepStrictEqual(ofType(posted, 'selectModel'), []);
  assert.deepStrictEqual(ofType(after.posted, 'selectModel'), []);

  // A folder picked on another surface is on offer here at once.
  pickMachine(win, '');
  send(win, {
    type: 'recentWorkDirs',
    dirs: [{path: '/work/new', ts: NOW + 1}].concat(RECENT),
  });
  assert.deepStrictEqual(optionLabels(win), [
    '/work/new',
    '/home/u',
    '/work/other',
    '/work/third',
    'Choose ...',
  ]);
  assert.strictEqual(currentDir(win), '/home/u', 'the chat stays where it is');
});

test('a pick made here is told to the daemon with its tab, stands until the daemon answers it, and follows the answer: a refused pick is taken back', () => {
  const {win, posted} = openPage();
  snapshot(win, [row('t1')]);
  const folder = pickFolder(win, posted, '/work/other');
  assertJsonEqual(folder, {
    tabId: 't1',
    workDir: '/work/other',
    isDefault: false,
    ack: folder.ack,
    type: 'pickWorkDir',
  });
  const model = pickModel(win, posted, 'other');
  assertJsonEqual(model, {
    model: 'other',
    tabId: 't1',
    isDefault: false,
    ack: model.ack,
    type: 'selectModel',
  });
  assert.ok(folder.ack && model.ack && folder.ack !== model.ack);
  assert.deepStrictEqual(ofType(posted, 'openTab'), [], 'the tab is listed');
  assert.deepStrictEqual(shown(win), ['/work/other', 'other']);

  // A snapshot the daemon made before it heard of the picks (it
  // answers another command, or echoes no tokens at all as an older
  // daemon's does) does not undo them.
  snapshot(win, [row('t1')], ['another-surface:1']);
  send(win, {type: 'tabs_state', tabs: [row('t1')]});
  assert.deepStrictEqual(shown(win), ['/work/other', 'other']);
  // The folder is answered; the model's answer is still on its way.
  snapshot(win, [row('t1', {pickedWorkDir: '/work/other'})], [folder.ack]);
  assert.deepStrictEqual(shown(win), ['/work/other', 'other']);
  const both = {pickedWorkDir: '/work/other', pickedModel: 'other'};
  snapshot(win, [row('t1', both)], [model.ack]);
  assert.deepStrictEqual(submitted(win, posted, 'go'), [
    '/work/other',
    'other',
  ]);

  // A folder the daemon refuses (gone since the page had it listed):
  // the reason is shown, and the chat is back in the folder the daemon
  // keeps for it.
  const refused = pickFolder(win, posted, '/work/third');
  assert.strictEqual(currentDir(win), '/work/third');
  send(win, {
    type: 'notification',
    severity: 'error',
    message:
      '/work/third is not a folder of this machine: the chat keeps the folder it had.',
  });
  snapshot(win, [row('t1', both)], [refused.ack]);
  assert.deepStrictEqual(shown(win), ['/work/other', 'other']);
  assert.strictEqual(errorNotifications(win).length, 1);
  assert.ok(errorNotifications(win)[0].includes('/work/third is not a folder'));

  // Picking what the defaults give says so: the daemon drops the pick.
  assert.strictEqual(pickFolder(win, posted, '/home/u').isDefault, true);
  assert.strictEqual(pickModel(win, posted, 'base').isDefault, true);
  assert.deepStrictEqual(shown(win), ['/home/u', 'base']);
});

test('the first pick in a chat the daemon does not list yet announces its tab first; a sub-agent\u2019s tab and a file\u2019s are never announced', () => {
  const {win, posted} = openPage();
  const tabId = win._testApi.getActiveTabId();
  const model = pickModel(win, posted, 'other');
  const opened = ofType(posted, 'openTab');
  assert.deepStrictEqual(
    opened.map(m => m.tabId),
    [tabId],
  );
  assert.ok(posted.indexOf(opened[0]) < posted.indexOf(model), 'tab first');
  const folder = pickFolder(win, posted, '/work/other');
  assert.strictEqual(ofType(posted, 'openTab').length, 1, 'announced once');
  // The registry was empty before the announcement: that snapshot
  // takes neither the chat nor its picks.
  snapshot(win, []);
  assert.strictEqual(win._testApi.getActiveTabId(), tabId);
  assert.deepStrictEqual(shown(win), ['/work/other', 'other']);
  const both = {pickedWorkDir: '/work/other', pickedModel: 'other'};
  snapshot(win, [row(tabId, both)], [opened[0].ack, model.ack, folder.ack]);
  assert.deepStrictEqual(shown(win), ['/work/other', 'other']);

  send(win, {
    type: 'openSubagentTab',
    tab_id: 'sub-1',
    parent_tab_id: tabId,
    description: 'sub work',
    task_id: 'task-9',
    isSubagentTab: true,
  });
  win._testApi.switchToTab('sub-1');
  assert.strictEqual(pickModel(win, posted, 'fresh').tabId, 'sub-1');
  send(win, {
    type: 'fileContent',
    path: '/w/a.txt',
    name: 'a.txt',
    content: 'x',
    tabId,
  });
  const file = win._testApi.openTabs().find(t => t.isContentTab).id;
  win._testApi.switchToTab(file);
  assert.strictEqual(pickModel(win, posted, 'fresh').tabId, file);
  assert.strictEqual(ofType(posted, 'openTab').length, 1, 'only the chat');
  // The chat keeps the picks the daemon lists for it.
  win._testApi.switchToTab(tabId);
  assert.deepStrictEqual(shown(win), ['/work/other', 'other']);
});

test('after a reconnect a pick that went out on the connection that died is the daemon\u2019s to confirm, and one the transport still owes stands', () => {
  const {win, posted} = openPage();
  snapshot(win, [row('t1')]);
  send(win, {type: 'daemonStatus', connected: true});
  // Sent, and never answered: the connection dies.
  pickFolder(win, posted, '/work/other');
  send(win, {type: 'daemonStatus', connected: false});
  // Picked under the reconnect banner: the transport holds it back.
  const model = pickModel(win, posted, 'other');
  assert.deepStrictEqual(shown(win), ['/work/other', 'other']);
  send(win, {type: 'daemonStatus', connected: true, unconfirmed: [model]});
  // The daemon's word after the reconnect: it never got the folder,
  // and the model is still on its way.
  snapshot(win, [row('t1')]);
  assert.deepStrictEqual(shown(win), ['/home/u', 'other']);
  snapshot(win, [row('t1', {pickedModel: 'other'})], [model.ack]);
  assert.deepStrictEqual(submitted(win, posted, 'go'), ['/home/u', 'other']);
});

report('chatSharedPicks');
