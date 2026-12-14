// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// End-to-end (JSDOM) tests for the Settings sheet's "Default working
// directory:" and for how the config reply carries that folder.
//
// The default working directory is one daemon-wide value (config.json
// work_dir): the folder the tasks of a chat run in unless its project
// names another one or a folder was picked for the chat at the top of
// it (chatFolderRule.test.js covers the three levels).  The web client
// treats `configData.config.work_dir` this way:
//
//   * it is adopted as-is -- no `setWorkDir` echo back to the daemon;
//   * the sheet shows it, written out, in a button that opens the
//     chat header's folders under itself (no entry for none: there
//     always is one) and sends it as `saveConfig {config: {work_dir}}`
//     only when the user picked another folder there; the daemon checks
//     the folder, stores it and broadcasts `workDirChanged`, or refuses
//     it with a `notice`;
//   * the chats that follow the default move when the daemon's word
//     comes, the others stay where they are;
//   * the list's rows "Choose ..." and "New folder ..." pick through
//     the folder dialog, which opens in the sheet, under the row of
//     the button, and closes on an Escape before the sheet does;
//   * a registered machine's sheet shows that machine's default among
//     that machine's folders (its forwarded `configData`), browses
//     them in the dialog and saves the pick there (`saveConfig`
//     stamped `machine`);
//   * the button shares one row with "Max budget" and "Default model",
//     whose button is the same widget, and the list opens inside that
//     row; the sheet's check boxes stand two to a row.
//
// The sheet has no "Memory directory" field.

'use strict';

const assert = require('assert');
const {
  openSettings,
  closeSettings,
  typeInto,
  MACHINES,
} = require('./settings_helpers');
const {chatTabs} = require('./history_helpers');
const {
  makePage: makeSharedPage,
  send,
  click,
  byId,
  lastMsg,
  ofType,
  pickMachine,
  twoTabs,
} = require('./simplify2_harness');
const {installTokenisedCss} = require('./designTokens');
const {key} = require('./ui_antipattern_harness');
const {
  currentDir,
  pick: pickHeaderDir,
  answerWorkDirCheck,
} = require('./workdir_helpers');

// The served web page carries body.remote-chat (web_server.py injects the
// class).  The page script is named for projects.coverage.js, which
// measures the default-working-directory code this suite runs.
function makePage() {
  return makeSharedPage({
    bodyClass: 'remote-chat',
    sourceUrl: 'projects-main.js',
  });
}

/** The texts the rows of the Settings sheet start with. */
function settingsLabels(win) {
  return Array.from(
    win.document.querySelectorAll('#settings-panel .config-label'),
    l => l.textContent.trim(),
  );
}

function tabEntry(tabId, workDir) {
  return {tabId, chatId: '', title: tabId, workDir};
}

function setWorkDirs(posted) {
  return posted.filter(m => m && m.type === 'setWorkDir').map(m => m.workDir);
}

// The directory the active tab's daemon-bound commands actually carry:
// typing an @-mention posts getFiles stamped with workDirForTab().
function mentionWorkDir(win, posted) {
  const before = posted.length;
  typeInto(win, 'task-input', '@readm');
  const msg = lastMsg(posted.slice(before), 'getFiles');
  assert.ok(msg, 'typing an @-mention must post a getFiles command');
  typeInto(win, 'task-input', '');
  return msg.workDir;
}

// The directory the chat header's working directory drop-down shows.
function headerWorkDir(win) {
  return win.document.getElementById('chat-workdir').value;
}

/** Type `text` into the composer and send it; returns the submit posted. */
function submitPrompt(win, posted, text) {
  const before = ofType(posted, 'submit').length;
  byId(win, 'task-input').value = text;
  click(win, byId(win, 'send-btn'));
  const sent = ofType(posted, 'submit');
  assert.strictEqual(sent.length, before + 1, 'one submit is posted');
  return sent[sent.length - 1];
}

function testAnEditOfAnotherFieldSavesNoDirectory() {
  const {win, posted} = makePage();
  openSettings(win);
  send(win, {type: 'configData', config: {work_dir: '/srv/project'}});
  const labels = settingsLabels(win);
  assert.strictEqual(
    labels.filter(t => /^Default working directory/.test(t)).length,
    1,
    'the sheet has one field for the default working directory',
  );
  assert.ok(
    !labels.some(t => /^(Working|Memory) directory/.test(t)),
    'and none that reads "Working directory" or "Memory directory"',
  );

  typeInto(win, 'cfg-max-budget', '77');
  closeSettings(win);

  const saved = lastMsg(posted, 'saveConfig');
  assert.ok(saved, 'closing the settings panel must save the form');
  assert.strictEqual(saved.config.max_budget, 77, 'the edit is saved');
  assert.ok(
    !('work_dir' in saved.config) && !('memory_dir' in saved.config),
    'the folder was not touched, so it is not sent ' +
      '(the daemon merges the payload and would check the folder again)',
  );
  win.close();
  console.log('  ok - an edit of another field saves no directory');
}

function testRemoteBlankWhenNothingIsStored() {
  const {win, posted} = makePage();
  openSettings(win);
  send(win, {type: 'configData', config: {}});
  closeSettings(win);

  assert.strictEqual(
    lastMsg(posted, 'saveConfig'),
    null,
    'closing an untouched settings panel saves nothing (so no work_dir)',
  );
  assert.deepStrictEqual(setWorkDirs(posted), [], 'nothing to announce');
  assert.strictEqual(
    mentionWorkDir(win, posted),
    '',
    'with no global directory yet, commands carry none and the daemon ' +
      'resolves its own fallback',
  );
  win.close();
  console.log('  ok - a blank stored working directory announces nothing');
}

function testRemoteAdoptsGlobalWorkDirWithoutEcho() {
  const {win, posted} = makePage();
  send(win, {type: 'configData', config: {work_dir: '/srv/project'}});
  assert.deepStrictEqual(
    setWorkDirs(posted),
    [],
    'the config reply reports the global value; echoing it back as ' +
      'setWorkDir would persist and re-broadcast what the daemon just said',
  );
  assert.strictEqual(
    mentionWorkDir(win, posted),
    '/srv/project',
    'commands from this page run in the global working directory',
  );
  assert.strictEqual(headerWorkDir(win), '/srv/project');
  send(win, {
    type: 'tabs_state',
    tabs: [tabEntry('p-1', '/srv/project'), tabEntry('q-1', '/srv/other')],
  });
  // There is no row of chat tabs any more (the Chats panel lists them),
  // so the internal tab list is the subject.  Array.from: the list comes
  // from the JSDOM realm, and deepStrictEqual compares prototypes too.
  assert.deepStrictEqual(
    Array.from(chatTabs(win), t => t.id),
    ['p-1', 'q-1'],
    'the tab bar still shows every registry tab: the directory is where ' +
      'tasks run, not a filter',
  );
  win.close();
  console.log('  ok - the web client adopts the global directory without echo');
}

// A folder picked for one chat in its header (listDir check, then
// pickWorkDir, never setWorkDir or saveConfig) is pinned by
// chatWorkDirSelect.test.js.

// ---- "Default working directory" ---------------------------------------

// The folders selected so far on the daemon, as configData lists them.
const FOLDERS = [
  {path: '/srv/project', ts: 3},
  {path: '/srv/other', ts: 2},
  {path: '/srv/third', ts: 1},
];

/** A page of a daemon whose default working directory is `workDir`. */
function makeFolderPage(workDir) {
  const page = makePage();
  sendConfig(page.win, workDir);
  return page;
}

/** The daemon's configData: its default working directory is `workDir`. */
function sendConfig(win, workDir) {
  send(win, {
    type: 'configData',
    config: {work_dir: workDir, recent_work_dirs: FOLDERS},
  });
}

/** The daemon stored `workDir` as its default: its broadcast, then its reply. */
function daemonAdopts(win, workDir) {
  send(win, {type: 'workDirChanged', workDir});
  sendConfig(win, workDir);
}

// The rows of the list that open the folder dialog, the second with
// its New Folder row unfolded.
const CHOOSE = 'Choose ...';
const NEW_FOLDER = 'New folder ...';

/** The Settings sheet's "Default working directory" button. */
function folderField(win) {
  return byId(win, 'cfg-default-work-dir');
}

/**
 * The folder the button shows: its value, written out as the button's
 * one line and whole in that line's tooltip.
 */
function shownDir(win) {
  const button = folderField(win);
  const line = button.querySelector('.pick-field-value');
  assert.deepStrictEqual(Array.from(button.children), [line]);
  assert.strictEqual(line.textContent, button.dataset.value);
  assert.strictEqual(line.title, button.dataset.value);
  return button.dataset.value;
}

/** Whether the shared list is open. */
function listOpen(win) {
  return byId(win, 'model-dropdown').classList.contains('open');
}

/** The rows of the open list. */
function listRows(win) {
  return Array.from(win.document.querySelectorAll('#model-list .model-item'));
}

/** What a row names, without the marks that pin a path's direction. */
function rowName(row) {
  return row.textContent.replace(/\u200e/g, '');
}

/** Press the button: its list opens under it; what the rows name, in order. */
function openDefaultDirs(win) {
  const button = folderField(win);
  assert.ok(!listOpen(win));
  click(win, button);
  assert.ok(listOpen(win));
  assert.strictEqual(
    byId(win, 'model-dropdown').parentNode,
    button.parentNode,
    'the list is under the button',
  );
  assert.strictEqual(
    byId(win, 'model-search').placeholder,
    'Search folders...',
  );
  return listRows(win).map(rowName);
}

/** Pick the row that names `name` in the button's list, as the user does. */
function pickDefaultDir(win, name) {
  assert.ok(openDefaultDirs(win).includes(name), 'the list offers ' + name);
  click(
    win,
    listRows(win).find(r => rowName(r) === name),
  );
  assert.ok(!listOpen(win), 'a pick closes the list');
}

/** The words the <label> around `control` says, beside the control. */
function labelText(control) {
  return Array.from(control.closest('label').childNodes)
    .filter(node => node.nodeType === 3)
    .map(node => node.textContent.trim())
    .join('');
}

/** How many cells the grid `grid` sets side by side, by main.css. */
function gridColumns(win, grid) {
  const style = win.getComputedStyle(grid);
  assert.strictEqual(style.display, 'grid');
  return style.gridTemplateColumns.match(/[\w-]+\([^)]*\)/g).length;
}

/** The `config` of every saveConfig the page posted, as plain objects. */
function savedConfigs(posted) {
  return ofType(posted, 'saveConfig').map(m => JSON.parse(JSON.stringify(m.config)));
}

function testDefaultWorkDirIsSavedWithTheSheetAndFollowedByTheChatsWithoutAFolderOfTheirOwn() {
  const {win, posted} = makeFolderPage('/srv/project');
  // Two chats: the first follows the default, the second is given a
  // folder of its own in its header.
  const follower = win._testApi.getActiveTabId();
  win._testApi.createNewTab();
  const own = win._testApi.getActiveTabId();
  pickHeaderDir(win, '/srv/third');
  answerWorkDirCheck(win, posted, '/srv/third');
  assert.strictEqual(currentDir(win), '/srv/third');

  openSettings(win);
  // The button shows the default, written out -- not the folder of the
  // chat on screen -- and lists the folders of the chat header's
  // drop-down (the ones selected so far, the latest first), the
  // default marked, with no entry for none; then the two rows that
  // open the folder dialog.
  assert.strictEqual(shownDir(win), '/srv/project');
  assert.deepStrictEqual(openDefaultDirs(win), [
    '/srv/third',
    '/srv/project',
    '/srv/other',
    CHOOSE,
    NEW_FOLDER,
  ]);
  assert.deepStrictEqual(
    listRows(win)
      .filter(r => r.classList.contains('active'))
      .map(rowName),
    ['/srv/project'],
  );
  click(win, folderField(win));

  // The pick shows in the button and is saved with the sheet, alone
  // (the form reads the button's value): it moves nothing before the
  // daemon has stored it.
  pickDefaultDir(win, '/srv/other');
  assert.strictEqual(shownDir(win), '/srv/other');
  closeSettings(win);
  assert.deepStrictEqual(savedConfigs(posted), [{work_dir: '/srv/other'}]);
  assert.deepStrictEqual(setWorkDirs(posted), [], 'a default is a setting, not a pick');
  assert.strictEqual(currentDir(win), '/srv/third');
  win._testApi.switchToTab(follower);
  assert.strictEqual(currentDir(win), '/srv/project');

  // The daemon's word: the chat that follows the default is in the new
  // one at once, and its next task runs there; the chat with a folder
  // of its own stays in it.
  daemonAdopts(win, '/srv/other');
  assert.strictEqual(currentDir(win), '/srv/other');
  assert.strictEqual(mentionWorkDir(win, posted), '/srv/other');
  assert.strictEqual(submitPrompt(win, posted, 'go').workDir, '/srv/other');
  send(win, {type: 'status', running: false, tabId: follower});
  win._testApi.switchToTab(own);
  assert.strictEqual(currentDir(win), '/srv/third');

  // The sheet shows the default, whatever the chat on screen runs in,
  // and saves nothing when it is closed untouched.
  openSettings(win);
  assert.strictEqual(shownDir(win), '/srv/other');
  // Another surface saves another default while the sheet is open: an
  // untouched button follows.
  daemonAdopts(win, '/srv/project');
  assert.strictEqual(shownDir(win), '/srv/project');
  closeSettings(win);
  assert.strictEqual(savedConfigs(posted).length, 1);
  assert.deepStrictEqual(setWorkDirs(posted), []);
  win.close();
  console.log('  ok - a default working directory is saved with the sheet and followed by the chats without a folder of their own');
}

function testADefaultTheDaemonRefusesIsNotAdopted() {
  // A default the header's list does not have (selected before the
  // list was kept, say) is listed, first.
  const {win, posted} = makeFolderPage('/srv/elsewhere');
  openSettings(win);
  assert.strictEqual(shownDir(win), '/srv/elsewhere');
  assert.deepStrictEqual(openDefaultDirs(win), [
    '/srv/elsewhere',
    '/srv/project',
    '/srv/other',
    '/srv/third',
    CHOOSE,
    NEW_FOLDER,
  ]);
  click(win, folderField(win));

  // The folder picked was deleted meanwhile: the daemon says so and
  // names the folder it keeps.
  pickDefaultDir(win, '/srv/other');
  closeSettings(win);
  assert.deepStrictEqual(savedConfigs(posted), [{work_dir: '/srv/other'}]);
  const refusal =
    'That folder cannot be used as the working directory; keeping /srv/elsewhere.';
  send(win, {type: 'notice', text: refusal});
  sendConfig(win, '/srv/elsewhere');
  assert.strictEqual(currentDir(win), '/srv/elsewhere', 'the chat never moved');
  assert.ok(
    win.document.getElementById('output').textContent.includes(refusal),
    'the refusal is shown',
  );
  // The sheet shows the folder the daemon kept: the refused pick is no
  // unsaved edit, and closing the sheet does not send it again.
  openSettings(win);
  assert.strictEqual(shownDir(win), '/srv/elsewhere');
  closeSettings(win);
  assert.strictEqual(savedConfigs(posted).length, 1);
  assert.strictEqual(submitPrompt(win, posted, 'go').workDir, '/srv/elsewhere');
  win.close();
  console.log('  ok - a default the daemon refuses is not adopted');
}

function testChooseOpensTheFolderDialog() {
  const {win, posted} = makeFolderPage('/srv/other');
  installTokenisedCss(win, 'main.css');
  openSettings(win);
  const cell = byId(win, 'cfg-default-work-dir-row');
  assert.notStrictEqual(win.getComputedStyle(cell).display, 'none');

  // "Choose ..." is no folder: the button shows what it showed, the
  // sheet hears of no edit, and the folder dialog opens at the default.
  pickDefaultDir(win, CHOOSE);
  assert.strictEqual(shownDir(win), '/srv/other');
  const dialog = byId(win, 'folder-picker');
  assert.ok(!dialog.hidden);
  assert.strictEqual(
    byId(win, 'folder-picker-title').textContent,
    'Choose the Default Working Directory',
  );
  const listing = ofType(posted, 'listDir').pop();
  assert.strictEqual(listing.path, '/srv/other');
  // It opens in the flow of the sheet, right under the row of its
  // button: a region named by its title, with nothing modal about it.
  const sheet = byId(win, 'settings-panel');
  const budget = byId(win, 'cfg-max-budget');
  assert.deepStrictEqual(
    [
      dialog.getAttribute('role'),
      dialog.getAttribute('aria-labelledby'),
      dialog.previousElementSibling,
      sheet.contains(dialog),
    ],
    ['region', 'folder-picker-title', cell.closest('.config-defaults-row'), true],
  );
  assert.strictEqual(win.document.querySelector('[aria-modal]'), null);
  // It is the sheet's, not the chat's: another chat that takes the
  // pane leaves it open (the header's "Open Folder" goes with its chat).
  twoTabs(win);
  assert.ok(!dialog.hidden);
  // A file-system root is no folder to run in: the dialog says so and
  // stays open.
  const typed = dialog.querySelector('.folder-picker-input');
  typed.value = '/';
  click(win, dialog.querySelector('.folder-picker-select'));
  assert.ok(!dialog.hidden);
  assert.strictEqual(
    dialog.querySelector('.folder-picker-note').textContent,
    'A file-system root cannot be the working directory; pick a folder.',
  );
  assert.strictEqual(shownDir(win), '/srv/other');
  // The sheet beside it stays in use: a press on another box, or
  // outside the sheet, leaves it open, and a path typed into it is no
  // edit of the sheet.
  typed.dispatchEvent(new win.Event('input', {bubbles: true}));
  for (const el of [budget, byId(win, 'output')]) {
    for (const type of ['pointerdown', 'mousedown', 'click'])
      el.dispatchEvent(new win.MouseEvent(type, {bubbles: true}));
  }
  assert.ok(!dialog.hidden && sheet.classList.contains('open'));
  // An Escape in the dialog closes the dialog alone and hands the
  // keyboard back to the button; one in another box of the sheet
  // closes the dialog first too, and the next one the sheet.
  typed.focus();
  assert.strictEqual(key(win, typed, 'Escape'), false, 'the Escape is taken');
  assert.ok(dialog.hidden && sheet.classList.contains('open'), 'the dialog alone');
  assert.strictEqual(win.document.activeElement, folderField(win));
  pickDefaultDir(win, CHOOSE);
  budget.focus();
  key(win, budget, 'Escape');
  assert.ok(dialog.hidden && sheet.classList.contains('open'), 'the dialog first');
  assert.strictEqual(win.document.activeElement, budget, 'the keyboard stays');
  key(win, budget, 'Escape');
  assert.ok(!sheet.classList.contains('open'), 'then the sheet');
  openSettings(win);
  // "New folder ..." opens the same dialog, its New Folder row unfolded;
  // the sheet takes the dialog along when it closes.
  const newRow = dialog.querySelector('.folder-picker-new');
  assert.ok(newRow.hidden);
  pickDefaultDir(win, NEW_FOLDER);
  assert.ok(!dialog.hidden && !newRow.hidden);
  closeSettings(win);
  assert.ok(dialog.hidden, 'closed with the sheet');
  assert.strictEqual(lastMsg(posted, 'saveConfig'), null, 'nothing was edited');

  // The folder picked in the dialog shows in the button and heads its
  // list, as an edit of the sheet: a repaint by the daemon's
  // configData keeps it, and closing the sheet saves it.
  openSettings(win);
  pickDefaultDir(win, CHOOSE);
  typed.value = '/srv/new';
  click(win, dialog.querySelector('.folder-picker-select'));
  send(win, {
    type: 'dirListing',
    token: ofType(posted, 'listDir').pop().token,
    path: '/srv/new',
    entries: [],
  });
  assert.ok(dialog.hidden);
  assert.strictEqual(shownDir(win), '/srv/new');
  assert.deepStrictEqual(openDefaultDirs(win), [
    '/srv/new',
    '/srv/project',
    '/srv/other',
    '/srv/third',
    CHOOSE,
    NEW_FOLDER,
  ]);
  click(win, folderField(win));
  sendConfig(win, '/srv/other');
  assert.strictEqual(shownDir(win), '/srv/new', 'the unsaved pick is kept');
  assert.strictEqual(currentDir(win), '/srv/other', 'and is no folder of any chat yet');
  closeSettings(win);
  assert.deepStrictEqual(savedConfigs(posted), [{work_dir: '/srv/new'}]);
  assert.strictEqual(
    lastMsg(posted, 'pickWorkDir'),
    null,
    'the daemon records its default among the folders itself',
  );
  win.close();
  console.log('  ok - Choose ... picks a default through the folder dialog');
}

// The folders selected so far on the registered machine gpu-box.
const GPU_FOLDERS = [
  {path: '/gpu/work', ts: 2},
  {path: '/gpu/other', ts: 1},
];

/** gpu-box's configData, as this daemon forwards it: its default is `workDir`. */
function sendGpuConfig(win, workDir) {
  send(win, {
    type: 'configData',
    forwarded: true,
    machine: 'gpu-box',
    config: {work_dir: workDir, recent_work_dirs: GPU_FOLDERS, max_budget: 42},
    apiKeys: {},
  });
}

function testAMachinesSheetShowsAndSavesThatMachinesDefaultFolder() {
  const {win, posted} = makeFolderPage('/srv/project');
  installTokenisedCss(win, 'main.css');
  send(win, {type: 'machines', machines: MACHINES});
  pickMachine(win, 'gpu-box');
  openSettings(win);
  // The sheet of a registered machine has the defaults too, that
  // machine's: none is on show until gpu-box has answered.
  assert.ok(byId(win, 'settings-panel').classList.contains('for-machine'));
  for (const id of ['cfg-default-work-dir-row', 'cfg-default-model-row']) {
    assert.notStrictEqual(win.getComputedStyle(byId(win, id)).display, 'none');
  }
  assert.strictEqual(shownDir(win), '');
  sendGpuConfig(win, '/gpu/work');
  assert.strictEqual(shownDir(win), '/gpu/work');
  assert.strictEqual(byId(win, 'cfg-max-budget').value, '42');
  assert.strictEqual(currentDir(win), '/gpu/work', 'the chat headed there shows it too');
  // This machine's configData (which names the drop-down's machine,
  // the daemon's too) is not this sheet's.
  send(win, {
    type: 'configData',
    config: {
      work_dir: '/srv/other',
      recent_work_dirs: FOLDERS,
      last_machine: 'gpu-box',
    },
  });
  assert.strictEqual(shownDir(win), '/gpu/work');
  // The list offers gpu-box's folders, and "Choose ..." browses them.
  pickDefaultDir(win, CHOOSE);
  const dialog = byId(win, 'folder-picker');
  assert.strictEqual(
    byId(win, 'folder-picker-title').textContent,
    'Choose the Default Working Directory on gpu-box',
  );
  const listing = ofType(posted, 'listDir').pop();
  assert.deepStrictEqual([listing.machine, listing.path], ['gpu-box', '/gpu/work']);
  // The sheet that turns to another machine with the chat header closes
  // the dialog, whose folders are gpu-box's: a pick among them would be
  // saved as the other machine's default.
  pickMachine(win, '');
  assert.deepStrictEqual(
    [dialog.hidden, byId(win, 'settings-panel').classList.contains('for-machine')],
    [true, false],
  );
  pickMachine(win, 'gpu-box');
  sendGpuConfig(win, '/gpu/work');
  assert.deepStrictEqual(openDefaultDirs(win), [
    '/gpu/work',
    '/gpu/other',
    CHOOSE,
    NEW_FOLDER,
  ]);
  click(win, folderField(win));

  // A pick is an edit of gpu-box's sheet, which no configData repaints
  // and closing the sheet saves on gpu-box.
  pickDefaultDir(win, '/gpu/other');
  sendGpuConfig(win, '/gpu/work');
  assert.strictEqual(shownDir(win), '/gpu/other');
  closeSettings(win);
  assert.strictEqual(lastMsg(posted, 'saveConfig').machine, 'gpu-box');
  assert.deepStrictEqual(savedConfigs(posted), [{work_dir: '/gpu/other'}]);
  // Closed, the sheet is this machine's again.  gpu-box's answer to the
  // save moves the chats headed there and paints nothing in the sheet.
  assert.strictEqual(shownDir(win), '/srv/other');
  assert.strictEqual(currentDir(win), '/gpu/work');
  sendGpuConfig(win, '/gpu/other');
  assert.strictEqual(currentDir(win), '/gpu/other');
  assert.strictEqual(shownDir(win), '/srv/other');
  assert.strictEqual(byId(win, 'cfg-max-budget').value, '');
  win.close();
  console.log('  ok - a machine\u2019s sheet shows and saves that machine\u2019s default folder');
}

function testTheSheetSetsItsDefaultsInOneRowAndItsCheckBoxesTwoToARow() {
  const {win} = makeFolderPage('/srv/project');
  installTokenisedCss(win, 'main.css');
  openSettings(win);
  const sheet = byId(win, 'settings-panel');
  // One row: the budget, the model, the folder.
  const [row, fallbackRow] = sheet.querySelectorAll('.config-defaults-row');
  assert.deepStrictEqual(
    Array.from(row.children, cell => [
      cell.firstChild.textContent.trim(),
      cell.querySelector('input, button').id,
    ]),
    [
      ['Max budget per task ($)', 'cfg-max-budget'],
      ['Default model', 'cfg-default-model'],
      ['Default working directory', 'cfg-default-work-dir'],
    ],
  );
  assert.strictEqual(gridColumns(win, row), 3);
  // The fallback model of a refused request has the row under it to
  // itself, as wide as the three: a list hangs from the row of its
  // button, and this one is not to cover the row above.
  assert.strictEqual(fallbackRow.previousElementSibling, row);
  assert.strictEqual(fallbackRow.children.length, 1);
  const fallbackCell = fallbackRow.firstElementChild;
  assert.strictEqual(
    fallbackCell.firstChild.textContent.trim(),
    'Fallback model on a content-policy refusal',
  );
  assert.strictEqual(win.getComputedStyle(fallbackCell).gridColumn, '1 / -1');
  // The model, the fallback model and the folder are one widget: a
  // button, alone in the wrapper its list moves into, that says what
  // its list holds.  Its cell is no <label>: a press on a row of the
  // list would press the button again.
  for (const [id, kind] of [
    ['cfg-default-model', 'model'],
    ['cfg-refusal-fallback-model', 'fallback'],
    ['cfg-default-work-dir', 'folder'],
  ]) {
    const button = byId(win, id);
    assert.strictEqual(button.className, 'pick-field-btn');
    assert.strictEqual(button.dataset.kind, kind);
    assert.strictEqual(button.getAttribute('aria-haspopup'), 'true');
    assert.strictEqual(button.parentNode.className, 'pick-field');
    assert.deepStrictEqual(Array.from(button.parentNode.children), [button]);
    assert.strictEqual(button.parentNode.parentNode.tagName, 'DIV');
  }
  // The check boxes, two to a row.  Those of the sounds are not among
  // them: each is on the row of its sound, in the "Sounds" subpanel.
  const grid = sheet.querySelector('.config-toggles');
  assert.deepStrictEqual(
    Array.from(grid.children, cell => {
      const control = cell.querySelector('input, select');
      return [control.id, control.type, labelText(control)];
    }),
    [
      ['cfg-use-web-tools', 'checkbox', 'Use web tools'],
      ['cfg-use-memory', 'checkbox', 'Use persistent memory'],
      ['cfg-compaction', 'checkbox', 'Compaction'],
      ['cfg-summaries', 'checkbox', 'Show/hide summaries'],
      ['cfg-chrome-bridge', 'checkbox', 'Drive my Chrome'],
    ],
  );
  assert.ok(byId(win, 'cfg-summaries').checked, 'on until the user says no');
  assert.strictEqual(gridColumns(win, grid), 2);
  win.close();
  console.log(
    '  ok - the sheet sets its three defaults in one row and its check boxes two to a row',
  );
}

function testTheOpenListStaysInsideTheRowOfItsButton() {
  const {win} = makeFolderPage('/srv/project');
  openSettings(win);
  const field = folderField(win);
  const modelField = byId(win, 'cfg-default-model');
  const row = field.closest('.config-defaults-row');
  const dropdown = byId(win, 'model-dropdown');
  /**
   * jsdom lays nothing out: the widths a browser would measure, of the
   * row and of the list, and how far from the row's left edge `button`
   * starts.
   */
  const layOut = (rowWidth, button, left, listWidth) => {
    const set = (el, name, value) =>
      Object.defineProperty(el, name, {configurable: true, value});
    set(row, 'clientWidth', rowWidth);
    set(button, 'offsetLeft', left);
    set(dropdown, 'offsetWidth', listWidth);
  };
  assert.strictEqual(row, modelField.closest('.config-defaults-row'));

  // A list that fits hangs from its button's left edge.
  layOut(900, modelField, 300, 280);
  click(win, modelField);
  assert.strictEqual(dropdown.parentNode, modelField.parentNode);
  assert.strictEqual(dropdown.style.left, '300px');
  // The last button of the row is narrower than the list, which moves
  // under it and is pulled left until its right edge is in the row.
  layOut(900, field, 700, 280);
  click(win, field);
  assert.ok(listOpen(win));
  assert.strictEqual(dropdown.parentNode, field.parentNode);
  assert.strictEqual(dropdown.style.left, '620px');
  // The window narrows to less than the list (a phone turned upright):
  // the list starts at the row's left edge, never left of it.
  layOut(240, field, 0, 280);
  win.dispatchEvent(new win.Event('resize'));
  assert.strictEqual(dropdown.style.left, '0px');
  // Closed, the list is the composer's again, placed by its own rule.
  click(win, field);
  assert.ok(!listOpen(win));
  assert.strictEqual(dropdown.style.left, '');
  assert.strictEqual(dropdown.parentNode, byId(win, 'model-btn').parentNode);
  win.close();
  console.log('  ok - the open list stays inside the row of its button');
}

function main() {
  testAnEditOfAnotherFieldSavesNoDirectory();
  testRemoteBlankWhenNothingIsStored();
  testRemoteAdoptsGlobalWorkDirWithoutEcho();
  testDefaultWorkDirIsSavedWithTheSheetAndFollowedByTheChatsWithoutAFolderOfTheirOwn();
  testADefaultTheDaemonRefusesIsNotAdopted();
  testChooseOpensTheFolderDialog();
  testAMachinesSheetShowsAndSavesThatMachinesDefaultFolder();
  testTheSheetSetsItsDefaultsInOneRowAndItsCheckBoxesTwoToARow();
  testTheOpenListStaysInsideTheRowOfItsButton();
  console.log('settingsWorkDirField.test.js: all tests passed');
}

main();
