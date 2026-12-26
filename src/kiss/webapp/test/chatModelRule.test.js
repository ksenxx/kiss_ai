// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// End-to-end (jsdom) tests of the model a chat's tasks run on: the real
// media/chat.html and media/main.js, fed the events the daemon emits.
//
// The rule, most specific first:
//
//   1. the model the user picked for the chat in the picker under its
//      text box;
//   2. else the default model of the chat's project;
//   3. else the default model of the Settings sheet (the daemon's, as
//      its `models` reply names it).
//
// The picker's pill shows that model and the `submit` carries it.  A
// pick is the chat's alone: it changes no default, so the other chats,
// a new chat and the Settings sheet keep theirs.  A chat without a
// pick follows a default that changes.  The daemon is told every pick
// with its tab (`selectModel`) and keeps it there: the picks outlive a
// reload through its `tabs_state` rows (chatSharedPicks.test.js).
//
// "Default model" of the Settings sheet opens the same list as the
// pill (search box, Recently Used / Frequently Used / vendor groups,
// prices) under itself; its pick is saved with the sheet.  "Default
// working directory" beside it is the same widget: the one list moves
// under the button pressed and its search box says what it lists (the
// folders it lists and their pick: settingsWorkDirField.test.js).
// "Fallback model on a content-policy refusal" under them is that
// widget too: its list is the models without the routers, and its
// pick, the model a task continues on when its own refuses a request,
// is saved with the sheet and changes no chat's model.

'use strict';

const assert = require('assert');
const {
  makePage,
  send: sendRaw,
  stubRaf,
  click,
  byId,
  ofType,
  lastMsg,
  typeInto,
  pickMachine,
} = require('./simplify2_harness');
const {makeRunner} = require('./ui_antipattern_harness');
const {openSettings, closeSettings, MACHINES} = require('./settings_helpers');
const {
  assertJsonEqual,
  project,
  pickProject,
  submitPrompt,
} = require('./workdir_helpers');

const windows = [];
const {test, report} = makeRunner({windows});

/**
 * Deliver *msg* as the wire does: the page gets its own copy, so what
 * it counts in a model list it was sent (a pick) stays out of the
 * fixtures the tests share.
 */
function send(win, msg) {
  sendRaw(win, JSON.parse(JSON.stringify(msg)));
}

const NOW = Date.now() / 1000;
// This daemon's models: one picked lately, one picked often, two never.
const MODELS = [
  {name: 'base', inp: 1, out: 2, uses: 9, last: NOW - 60, vendor: 'anthropic'},
  {name: 'steady', inp: 3, out: 4, uses: 4, last: 0, vendor: 'openai'},
  {name: 'other', inp: 5, out: 6, uses: 0, last: 0, vendor: 'openai'},
  {name: 'fresh', inp: 0.5, out: 1, uses: 0, last: 0, vendor: 'google'},
];
const GPU_MODELS = [
  {name: 'gpu-a', inp: 0, out: 0, uses: 0, last: 0, vendor: 'Custom'},
  {name: 'gpu-b', inp: 0, out: 0, uses: 0, last: 0, vendor: 'Custom'},
];
// This daemon's default folder and the folders selected so far.
const FOLDERS = {
  work_dir: '/home/u',
  recent_work_dirs: [
    {path: '/home/u', ts: NOW},
    {path: '/work/other', ts: NOW - 60},
  ],
};

const PAPER = project('p1', 'Paper', {default_model: 'steady'}, NOW);
const SITE = project('p2', 'Site', {}, NOW);

/** This daemon's `models` reply, with `selected` as its default model. */
function sendModels(win, selected) {
  send(win, {type: 'models', models: MODELS, selected});
}

/**
 * A page that has the daemon's settings, its projects and its model
 * list, whose default model is `base`; `initialState` is what a page
 * left behind (a reload).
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
  send(page.win, {type: 'configData', config: {}, apiKeys: {}});
  send(page.win, {type: 'projects', projects: [PAPER, SITE]});
  sendModels(page.win, 'base');
  return page;
}

/** The text of `el` without the marks that pin a model name's direction. */
function plain(el) {
  return el.textContent.replace(/[\u200e]/g, '');
}

/** The model the pill under the text box shows. */
function pill(win) {
  return plain(byId(win, 'model-name'));
}

/** The rows of the open model list. */
function rows(win) {
  return Array.from(win.document.querySelectorAll('#model-list .model-item'));
}

/** The name a row of the model list shows. */
function rowName(row) {
  return plain(row.querySelector('.model-item-name') || row);
}

/** Press the row of the open model list that shows `name`. */
function pressRow(win, name) {
  const row = rows(win).find(r => rowName(r) === name);
  assert.ok(row, 'the list offers ' + name);
  click(win, row);
}

/** Pick `name` for the chat on screen in the picker under its text box. */
function pickModel(win, name) {
  click(win, byId(win, 'model-btn'));
  pressRow(win, name);
  assert.ok(!listOpen(win), 'a pick closes the list');
}

/** Whether the model list is open. */
function listOpen(win) {
  return byId(win, 'model-dropdown').classList.contains('open');
}

/** The row the open list marks as the model in use. */
function markedRow(win) {
  const marked = rows(win).filter(r => r.classList.contains('active'));
  assert.strictEqual(marked.length, 1, 'one row is marked');
  return rowName(marked[0]);
}

/** The model the list of the pill marks; the list is closed again. */
function markedInPill(win) {
  click(win, byId(win, 'model-btn'));
  const name = markedRow(win);
  click(win, byId(win, 'model-btn'));
  return name;
}

/**
 * The model pick of every tab as the page told it to the daemon, which
 * keeps it with the tab: the model (and its machine, '' for this one)
 * of the tab's last `selectModel`, unless that one said the model is
 * what the defaults give.
 */
function toldPicks(posted) {
  const picks = {};
  for (const m of ofType(posted, 'selectModel')) {
    if (m.isDefault) delete picks[m.tabId];
    else picks[m.tabId] = {model: m.model, machine: m.machine || ''};
  }
  return picks;
}

/** The row of tab `tabId` in the daemon's registry, with its `picks`. */
function row(tabId, title, picks) {
  return Object.assign({tabId, chatId: '', title, workDir: ''}, picks);
}

test('a chat runs on its own pick, else its project\u2019s default model, else the default of Settings; the pill shows it and the submit carries it', () => {
  const {win, posted} = openPage();
  const tabId = win._testApi.getActiveTabId();
  // 3. Nothing picked, no project: the default of Settings.
  assert.strictEqual(pill(win), 'base');
  assert.strictEqual(markedInPill(win), 'base');
  assert.strictEqual(submitPrompt(win, posted, 'one').model, 'base');
  send(win, {type: 'task_done', tabId});

  // 2. The chat's project names a model.
  pickProject(win, 'p1');
  assert.strictEqual(pill(win), 'steady');
  assert.strictEqual(markedInPill(win), 'steady');
  assert.strictEqual(submitPrompt(win, posted, 'two').model, 'steady');
  send(win, {type: 'task_done', tabId});
  assert.deepStrictEqual(ofType(posted, 'selectModel'), [], 'no pick was made');

  // 1. The user picks one for the chat: the daemon is told the tab's
  // model, and nothing else.
  pickModel(win, 'other');
  assert.strictEqual(pill(win), 'other');
  assert.strictEqual(markedInPill(win), 'other');
  const told = ofType(posted, 'selectModel');
  assertJsonEqual(told, [
    {
      model: 'other',
      tabId,
      isDefault: false,
      ack: told[0].ack,
      type: 'selectModel',
    },
  ]);
  assert.ok(told[0].ack, 'the daemon answers the pick by its token');
  assert.strictEqual(submitPrompt(win, posted, 'three').model, 'other');
  send(win, {type: 'task_done', tabId});
  assert.deepStrictEqual(
    ofType(posted, 'saveConfig'),
    [],
    'no setting changed',
  );

  // The pick wins over the project the chat is moved to, and stays
  // when the chat leaves its project.
  pickProject(win, 'p2');
  assert.strictEqual(pill(win), 'other');
  pickProject(win, '');
  assert.strictEqual(pill(win), 'other');

  // Picking what the defaults give puts the chat back on its defaults:
  // it follows its project again.
  pickModel(win, 'base');
  assert.deepStrictEqual(toldPicks(posted), {}, 'the daemon is told so');
  assert.strictEqual(lastMsg(posted, 'selectModel').model, 'base');
  pickProject(win, 'p1');
  assert.strictEqual(pill(win), 'steady');
  pickProject(win, 'p2');
  assert.strictEqual(pill(win), 'base', 'a project that names none');
});

test('a pick is the chat\u2019s alone: the other chats, a new chat and the Settings sheet keep the default; picks outlive tab switches and, through the daemon, a reload', () => {
  const before = openPage();
  const {win, posted} = before;
  const one = win._testApi.getActiveTabId();
  pickModel(win, 'other');
  assert.strictEqual(byId(win, 'cfg-default-model').textContent, 'base');

  win._testApi.createNewTab();
  const two = win._testApi.getActiveTabId();
  assert.strictEqual(pill(win), 'base', 'a new chat starts on the default');
  assert.strictEqual(markedInPill(win), 'base');
  pickModel(win, 'fresh');
  assert.strictEqual(submitPrompt(win, posted, 'in two').model, 'fresh');

  win._testApi.switchToTab(one);
  assert.strictEqual(pill(win), 'other');
  assert.strictEqual(markedInPill(win), 'other');
  assert.strictEqual(submitPrompt(win, posted, 'in one').model, 'other');
  // The daemon was told each tab's model, and keeps them with the tabs.
  assert.deepStrictEqual(toldPicks(posted), {
    [one]: {model: 'other', machine: ''},
    [two]: {model: 'fresh', machine: ''},
  });

  // The page is reloaded: the daemon lists the tabs with their models,
  // and each comes back on its own.
  const state = JSON.parse(JSON.stringify(before.getState()));
  const after = openPage(state);
  const first = row(one, 'in one', {pickedModel: 'other'});
  send(after.win, {
    type: 'tabs_state',
    tabs: [first, row(two, 'in two', {pickedModel: 'fresh'})],
  });
  assert.strictEqual(after.win._testApi.getActiveTabId(), one);
  assert.strictEqual(pill(after.win), 'other');
  after.win._testApi.switchToTab(two);
  assert.strictEqual(pill(after.win), 'fresh');
  assert.strictEqual(submitPrompt(after.win, after.posted, 'back').model, 'fresh');
  assert.deepStrictEqual(ofType(after.posted, 'selectModel'), []);

  // The chat the tab's own task made keeps the pick: the daemon binds
  // the tab to it and lists the pick as before.  A chat of the Chats
  // list loaded into the tab starts on its defaults: the daemon drops
  // the pick with the chat it was made for.
  after.win._testApi.switchToTab(one);
  send(after.win, {type: 'tabs_state', tabs: [{...first, chatId: 'c1'}]});
  send(after.win, {
    type: 'task_events',
    events: [],
    task: 'in one',
    tabId: one,
    chat_id: 'c1',
  });
  send(after.win, {type: 'task_done', tabId: one});
  assert.strictEqual(pill(after.win), 'other');
  send(after.win, {
    type: 'tabs_state',
    tabs: [{...row(one, 'an older task'), chatId: 'c-older'}],
  });
  send(after.win, {
    type: 'task_events',
    events: [],
    task: 'an older task',
    tabId: one,
    chat_id: 'c-older',
  });
  assert.strictEqual(pill(after.win), 'base');
});

test('a chat without a pick follows a default that changes; a chat with a pick does not', () => {
  const {win, posted} = openPage();
  const follower = win._testApi.getActiveTabId();
  win._testApi.createNewTab();
  const picked = win._testApi.getActiveTabId();
  pickModel(win, 'other');
  win._testApi.createNewTab();
  const inPaper = win._testApi.getActiveTabId();
  pickProject(win, 'p1');
  assert.strictEqual(pill(win), 'steady');

  // Settings (here or on another surface) names another default: the
  // daemon's model list says so.
  sendModels(win, 'fresh');
  assert.strictEqual(pill(win), 'steady', 'the project still names its own');
  win._testApi.switchToTab(follower);
  assert.strictEqual(pill(win), 'fresh');
  assert.strictEqual(submitPrompt(win, posted, 'follow').model, 'fresh');
  win._testApi.switchToTab(picked);
  assert.strictEqual(pill(win), 'other');
  assert.strictEqual(submitPrompt(win, posted, 'stay').model, 'other');

  // The chat on screen follows at once, and a list that names no
  // default leaves it where it was.
  win._testApi.switchToTab(follower);
  sendModels(win, 'base');
  assert.strictEqual(pill(win), 'base');
  send(win, {type: 'models', models: MODELS});
  assert.strictEqual(pill(win), 'base');

  // A project's own default changes, here or on another surface, and
  // a chat is put in a project on another surface.
  win._testApi.switchToTab(inPaper);
  const moved = project('p1', 'Paper', {default_model: 'fresh'}, NOW);
  send(win, {type: 'projects', projects: [moved, SITE]});
  assert.strictEqual(pill(win), 'fresh');
  win._testApi.switchToTab(follower);
  send(win, {
    type: 'task_events',
    events: [],
    task: 'follow',
    tabId: follower,
    chat_id: 'c1',
  });
  send(win, {type: 'task_done', tabId: follower});
  assert.strictEqual(pill(win), 'base');
  send(win, {type: 'chatProject', chatId: 'c1', projectId: 'p1'});
  assert.strictEqual(pill(win), 'fresh');
  assert.strictEqual(submitPrompt(win, posted, 'in paper').model, 'fresh');
  assert.deepStrictEqual(
    ofType(posted, 'selectModel').map(m => m.model),
    ['other'],
    'following a default is no pick',
  );
});

test('the end of a task and a new chat\u2019s welcome leave a chat on its defaults', () => {
  const {win, posted} = openPage();
  const tabId = win._testApi.getActiveTabId();
  submitPrompt(win, posted, 'go');
  // The running agent switches models on itself: shown while it lasts.
  send(win, {type: 'modelPick', tabId, model: 'steady', source: 'agent'});
  assert.strictEqual(pill(win), 'steady');
  // The task ends: the daemon names the model the task started on.
  send(win, {type: 'modelPick', tabId, model: 'base', source: 'restore'});
  send(win, {type: 'task_done', tabId});
  assert.strictEqual(pill(win), 'base');
  // That was no pick: the chat follows the default that changes next.
  sendModels(win, 'fresh');
  assert.strictEqual(pill(win), 'fresh');
  // Nor is the model a new chat's welcome names.
  win._testApi.createNewTab();
  const fresh = win._testApi.getActiveTabId();
  send(win, {type: 'showWelcome', tabId: fresh, model: 'fresh'});
  sendModels(win, 'base');
  assert.strictEqual(pill(win), 'base');
  assert.strictEqual(submitPrompt(win, posted, 'next').model, 'base');
});

test('a model picked for one machine does not count on another, and a project\u2019s default model is a model of this machine', () => {
  const {win, posted} = openPage();
  send(win, {type: 'machines', machines: MACHINES, checkedAt: 1});
  const tabId = win._testApi.getActiveTabId();
  pickProject(win, 'p1');
  assert.strictEqual(pill(win), 'steady');
  // The chat's tasks go to gpu-box: that machine's default model, once
  // its list has come.
  pickMachine(win, 'gpu-box');
  assert.strictEqual(pill(win), '', 'nothing is known of gpu-box yet');
  send(win, {
    type: 'models',
    forwarded: true,
    machine: 'gpu-box',
    models: GPU_MODELS,
    selected: 'gpu-a',
  });
  assert.strictEqual(pill(win), 'gpu-a');
  pickMachine(win, '');
  assert.strictEqual(pill(win), 'steady');

  // A model picked here does not follow the chat to gpu-box, and
  // counts again when the chat is back.
  pickModel(win, 'other');
  pickMachine(win, 'gpu-box');
  assert.strictEqual(pill(win), 'gpu-a');
  pickMachine(win, '');
  assert.strictEqual(pill(win), 'other');

  // A pick on gpu-box is a model of gpu-box, told to gpu-box.  It is
  // the chat's one pick: on this machine the chat is on its defaults.
  pickMachine(win, 'gpu-box');
  pickModel(win, 'gpu-b');
  assertJsonEqual(lastMsg(posted, 'selectModel'), {
    model: 'gpu-b',
    tabId,
    isDefault: false,
    ack: lastMsg(posted, 'selectModel').ack,
    machine: 'gpu-box',
    type: 'selectModel',
  });
  assert.deepStrictEqual(toldPicks(posted), {
    [tabId]: {model: 'gpu-b', machine: 'gpu-box'},
  });
  pickMachine(win, '');
  assert.strictEqual(pill(win), 'steady');
  pickMachine(win, 'gpu-box');
  assert.strictEqual(pill(win), 'gpu-b');
  const sent = submitPrompt(win, posted, 'train');
  assert.deepStrictEqual([sent.model, sent.machine], ['gpu-b', 'gpu-box']);
});

/** The headers of the groups the open model list shows, in order. */
function groups(win) {
  return Array.from(
    win.document.querySelectorAll('#model-list .model-group-hdr'),
  ).map(h => h.textContent);
}

/** The names and prices of the rows of the open model list. */
function priced(win) {
  return rows(win).map(r => [
    rowName(r),
    r.querySelector('.model-cost').textContent,
  ]);
}

/** What the open list's search box says it searches: hint and name. */
function searches(win) {
  const box = byId(win, 'model-search');
  return [box.placeholder, box.getAttribute('aria-label')];
}

/** The caption above the open list's rows, '' while it shows none. */
function caption(win) {
  const line = byId(win, 'model-dropdown').querySelector('.model-list-caption');
  return line.hidden ? '' : line.textContent;
}

// What the two numbers of a model's row are.
const PRICES = 'Input / output, $ per 1M tokens';

test('"Default model" of the Settings sheet opens the picker\u2019s own list under itself, as "Default working directory" beside it does with the folders; its pick is saved with the sheet and moves the chats that follow the default', () => {
  const {win, posted} = openPage();
  const follower = win._testApi.getActiveTabId();
  win._testApi.createNewTab();
  const picked = win._testApi.getActiveTabId();
  // Enter picks the first row the search box found, and the keyboard
  // goes back to the pill as on Escape, not left in a closed list.
  click(win, byId(win, 'model-btn'));
  typeInto(win, byId(win, 'model-search'), 'stea');
  byId(win, 'model-search').dispatchEvent(
    new win.KeyboardEvent('keydown', {
      key: 'Enter',
      bubbles: true,
      cancelable: true,
    }),
  );
  assert.ok(!listOpen(win), 'a pick closes the list');
  assert.strictEqual(win.document.activeElement, byId(win, 'model-btn'));

  // What the pill's list shows for this daemon's models.
  click(win, byId(win, 'model-btn'));
  const pillGroups = groups(win);
  const pillRows = priced(win);
  assert.strictEqual(caption(win), PRICES);
  click(win, byId(win, 'model-btn'));
  // steady, picked a moment ago, has joined base under Recently Used.
  assert.deepStrictEqual(pillGroups, ['Recently Used', 'openai', 'google']);
  // Escape closes the pill's list and hands the keyboard back to the
  // pill, as in every menu of the page.
  click(win, byId(win, 'model-btn'));
  byId(win, 'model-search').dispatchEvent(
    new win.KeyboardEvent('keydown', {
      key: 'Escape',
      bubbles: true,
      cancelable: true,
    }),
  );
  assert.ok(!listOpen(win));
  assert.strictEqual(win.document.activeElement, byId(win, 'model-btn'));

  openSettings(win);
  const field = byId(win, 'cfg-default-model');
  const list = byId(win, 'model-dropdown');
  assert.strictEqual(field.textContent, 'base');
  click(win, field);
  assert.ok(listOpen(win));
  assert.strictEqual(list.parentNode, field.parentNode, 'under the button');
  assert.strictEqual(win.document.activeElement, byId(win, 'model-search'));
  assert.deepStrictEqual(groups(win), pillGroups);
  assert.deepStrictEqual(priced(win), pillRows);
  assert.strictEqual(
    markedRow(win),
    'base',
    'the default, not the chat\u2019s',
  );

  // The search box narrows the list and is no edit of the sheet.
  typeInto(win, byId(win, 'model-search'), 'oth');
  assert.deepStrictEqual(rows(win).map(rowName), ['other']);
  // Escape closes the list alone, and hands the keyboard to the button.
  const escape = new win.KeyboardEvent('keydown', {
    key: 'Escape',
    bubbles: true,
    cancelable: true,
  });
  byId(win, 'model-search').dispatchEvent(escape);
  assert.ok(!listOpen(win));
  assert.strictEqual(list.parentNode, byId(win, 'model-picker'));
  assert.ok(byId(win, 'settings-panel').classList.contains('open'));
  assert.strictEqual(win.document.activeElement, field);
  assert.strictEqual(field.textContent, 'base');
  // Wherever the keyboard is in the list: from the search box's clear
  // button too.
  click(win, field);
  typeInto(win, byId(win, 'model-search'), 'oth');
  const clear = byId(win, 'model-search-clear');
  clear.focus();
  clear.dispatchEvent(
    new win.KeyboardEvent('keydown', {
      key: 'Escape',
      bubbles: true,
      cancelable: true,
    }),
  );
  assert.ok(!listOpen(win));
  assert.strictEqual(list.parentNode, byId(win, 'model-picker'));
  assert.ok(byId(win, 'settings-panel').classList.contains('open'));
  assert.strictEqual(win.document.activeElement, field);
  // A second press on the button closes the list it opened.
  click(win, field);
  assert.ok(listOpen(win));
  assert.deepStrictEqual(searches(win), ['Search models...', 'Search models']);
  click(win, field);
  assert.ok(!listOpen(win));
  // "Default working directory" beside it is the same widget: a press
  // opens the one list under it, where the box searches the folders it
  // lists; a press on "Default model" brings the models back.
  send(win, {type: 'configData', config: FOLDERS, apiKeys: {}});
  const dirField = byId(win, 'cfg-default-work-dir');
  click(win, dirField);
  assert.ok(listOpen(win));
  assert.strictEqual(list.parentNode, dirField.parentNode);
  assert.deepStrictEqual(searches(win), [
    'Search folders...',
    'Search folders',
  ]);
  assert.strictEqual(caption(win), '', 'folders have no prices');
  const FOLDER_ROWS = [
    '/home/u',
    '/work/other',
    'Choose ...',
    'New folder ...',
  ];
  assert.deepStrictEqual(rows(win).map(rowName), FOLDER_ROWS);
  typeInto(win, byId(win, 'model-search'), 'OTH');
  assert.deepStrictEqual(rows(win).map(rowName), FOLDER_ROWS.slice(1));
  click(win, field);
  assert.strictEqual(list.parentNode, field.parentNode);
  assert.deepStrictEqual(searches(win), ['Search models...', 'Search models']);
  assert.strictEqual(caption(win), PRICES);
  assert.deepStrictEqual(priced(win), pillRows, 'the box is empty again');
  click(win, field);
  closeSettings(win);
  assert.deepStrictEqual(
    ofType(posted, 'saveConfig'),
    [],
    'nothing was edited',
  );

  // A pick shows in the button and is saved when the sheet closes.
  openSettings(win);
  click(win, field);
  pressRow(win, 'other');
  assert.ok(!listOpen(win));
  assert.strictEqual(list.parentNode, byId(win, 'model-picker'));
  assert.strictEqual(field.textContent, 'other');
  assert.strictEqual(win.document.activeElement, field);
  assert.strictEqual(pill(win), 'steady', 'no chat moved yet');
  // The daemon's settings arriving meanwhile do not undo the pick.
  send(win, {type: 'configData', config: {}, apiKeys: {}});
  sendModels(win, 'base');
  assert.strictEqual(field.textContent, 'other');
  click(win, field);
  assert.strictEqual(markedRow(win), 'other');
  // A press elsewhere in the sheet closes the list.
  click(win, byId(win, 'cfg-max-budget'));
  assert.ok(!listOpen(win));
  closeSettings(win);
  const saves = ofType(posted, 'saveConfig');
  assert.strictEqual(saves.length, 1);
  assertJsonEqual(saves[0].config, {default_model: 'other'});
  assert.deepStrictEqual(
    ofType(posted, 'selectModel').map(m => m.model),
    ['steady'],
  );

  // The daemon stored it: its list names the new default.
  sendModels(win, 'other');
  send(win, {type: 'configData', config: {}, apiKeys: {}});
  assert.strictEqual(field.textContent, 'other');
  assert.strictEqual(pill(win), 'steady', 'the chat with a pick keeps it');
  win._testApi.switchToTab(follower);
  assert.strictEqual(pill(win), 'other');
  win._testApi.switchToTab(picked);

  // A model the daemon does not store: the sheet shows the stored one.
  openSettings(win);
  click(win, field);
  pressRow(win, 'fresh');
  closeSettings(win);
  assertJsonEqual(lastMsg(posted, 'saveConfig').config, {
    default_model: 'fresh',
  });
  sendModels(win, 'other');
  send(win, {type: 'configData', config: {}, apiKeys: {}});
  assert.strictEqual(field.textContent, 'other');

  // The sheet closed with the list open: the list is the pill's again.
  const saved = ofType(posted, 'saveConfig').length;
  openSettings(win);
  click(win, field);
  assert.strictEqual(list.parentNode, field.parentNode);
  closeSettings(win);
  assert.ok(!byId(win, 'settings-panel').classList.contains('open'));
  assert.ok(!listOpen(win));
  assert.strictEqual(list.parentNode, byId(win, 'model-picker'));
  assert.strictEqual(ofType(posted, 'saveConfig').length, saved);
  pickModel(win, 'base');
  assert.strictEqual(pill(win), 'base');
});

test('"Fallback model on a content-policy refusal" of the Settings sheet shows the daemon\u2019s, lists the models without the routers under itself and saves its pick alone; a machine\u2019s sheet shows and saves that machine\u2019s', () => {
  const {win, posted} = openPage();
  // A SEA the daemon offers as a model picks a model for each task; it
  // was picked a moment ago, as a model is.
  const router = {
    name: 'orbestrouter',
    inp: 0,
    out: 0,
    uses: 2,
    last: NOW - 30,
    vendor: 'Router',
  };
  /** This daemon's settings with `model` as their fallback model. */
  const sendFallback = model =>
    send(win, {
      type: 'configData',
      config: {refusal_fallback_model: model},
      apiKeys: {},
    });
  send(win, {
    type: 'models',
    models: MODELS.concat([router]),
    selected: 'base',
  });
  sendFallback('steady');

  openSettings(win);
  const field = byId(win, 'cfg-refusal-fallback-model');
  const list = byId(win, 'model-dropdown');
  const search = byId(win, 'model-search');
  assert.strictEqual(field.textContent, 'steady');
  // "Default model" offers the router.  The list under the fallback's
  // button does not, whatever is searched: a refused request needs a
  // model.  It marks the fallback model, not the default one.
  click(win, byId(win, 'cfg-default-model'));
  assert.deepStrictEqual(rows(win).map(rowName), [
    'orbestrouter',
    'base',
    'steady',
    'other',
    'fresh',
  ]);
  click(win, field);
  assert.ok(listOpen(win));
  assert.strictEqual(list.parentNode, field.parentNode, 'under the button');
  assert.deepStrictEqual(searches(win), ['Search models...', 'Search models']);
  const offered = ['base', 'steady', 'other', 'fresh'];
  assert.deepStrictEqual(rows(win).map(rowName), offered);
  assert.strictEqual(markedRow(win), 'steady');
  typeInto(win, search, 'rout');
  assert.deepStrictEqual(rows(win), []);
  typeInto(win, search, '');
  assert.deepStrictEqual(rows(win).map(rowName), offered);

  // A pick shows in the button and is the user's: the daemon's
  // settings arriving meanwhile do not undo it.  It is saved alone
  // when the sheet closes, and no chat changes its model.
  pressRow(win, 'other');
  assert.ok(!listOpen(win));
  assert.strictEqual(field.textContent, 'other');
  assert.strictEqual(win.document.activeElement, field);
  sendFallback('steady');
  assert.strictEqual(field.textContent, 'other');
  closeSettings(win);
  const saves = ofType(posted, 'saveConfig');
  assert.strictEqual(saves.length, 1);
  assertJsonEqual(saves[0].config, {refusal_fallback_model: 'other'});
  assert.strictEqual(saves[0].machine, undefined);
  assert.deepStrictEqual(ofType(posted, 'selectModel'), []);
  assert.strictEqual(pill(win), 'base');
  // The daemon stored it.  One older than the setting names none: the
  // button is empty.
  sendFallback('other');
  assert.strictEqual(field.textContent, 'other');
  send(win, {type: 'configData', config: {}, apiKeys: {}});
  assert.strictEqual(field.textContent, '');
  sendFallback('other');

  // The sheet turns to another machine: this machine's fallback model
  // is off the screen until that machine answers with its own, and
  // the list holds that machine's models.  A pick there is saved there.
  send(win, {type: 'machines', machines: MACHINES});
  openSettings(win);
  pickMachine(win, 'gpu-box');
  assert.strictEqual(field.textContent, '');
  send(win, {
    type: 'models',
    forwarded: true,
    machine: 'gpu-box',
    models: GPU_MODELS.concat([router]),
    selected: 'gpu-a',
  });
  /** gpu-box's settings with `model` as their fallback model. */
  const sendGpuFallback = model =>
    send(win, {
      type: 'configData',
      forwarded: true,
      machine: 'gpu-box',
      config: {refusal_fallback_model: model},
      apiKeys: {},
    });
  sendGpuFallback('gpu-a');
  assert.strictEqual(field.textContent, 'gpu-a');
  click(win, field);
  assert.deepStrictEqual(rows(win).map(rowName), ['gpu-a', 'gpu-b']);
  assert.strictEqual(markedRow(win), 'gpu-a');
  pressRow(win, 'gpu-b');
  closeSettings(win);
  const save = lastMsg(posted, 'saveConfig');
  assert.strictEqual(save.machine, 'gpu-box');
  assertJsonEqual(save.config, {refusal_fallback_model: 'gpu-b'});
  // Closed, the sheet is this machine's again: gpu-box's answer to the
  // save paints nothing in it, this daemon's settings do.
  assert.strictEqual(field.textContent, '');
  sendGpuFallback('gpu-b');
  assert.strictEqual(field.textContent, '');
  sendFallback('other');
  assert.strictEqual(field.textContent, 'other');
});

test('until the daemon names its models the "Default model" button is empty, as the pill is; its reply fills both; the fallback model\u2019s button opens its list before the settings that name the model come', () => {
  const page = makePage({
    bodyClass: 'remote-chat',
    modelName: '',
    beforeScripts: stubRaf,
    sourceUrl: 'chatdefaults-main.js',
  });
  windows.push(page.win);
  const {win} = page;
  openSettings(win);
  const fallback = byId(win, 'cfg-refusal-fallback-model');
  assert.strictEqual(fallback.textContent, '');
  click(win, fallback);
  assert.ok(listOpen(win));
  assert.strictEqual(
    byId(win, 'model-dropdown').parentNode,
    fallback.parentNode,
  );
  click(win, fallback);
  assert.ok(!listOpen(win));
  send(win, {type: 'configData', config: {}, apiKeys: {}});
  const field = byId(win, 'cfg-default-model');
  assert.strictEqual(field.textContent, '');
  assert.strictEqual(pill(win), '');
  click(win, field);
  assert.ok(listOpen(win));
  assert.deepStrictEqual(rows(win), [], 'no model to offer yet');
  click(win, field);

  sendModels(win, 'base');
  assert.strictEqual(field.textContent, 'base');
  assert.strictEqual(pill(win), 'base');
  click(win, field);
  assert.strictEqual(markedRow(win), 'base');
  closeSettings(win);
  assert.strictEqual(
    lastMsg(page.posted, 'saveConfig'),
    null,
    'nothing was edited',
  );
});

report('chatModelRule');
