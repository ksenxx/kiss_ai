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
//   * the sheet shows it in a drop-down of the chat header's folders
//     (no entry for none: there always is one) and sends it as
//     `saveConfig {config: {work_dir}}` only when the user picked
//     another folder there; the daemon checks the folder, stores it and
//     broadcasts `workDirChanged`, or refuses it with a `notice`;
//   * the chats that follow the default move when the daemon's word
//     comes, the others stay where they are;
//   * "Choose ..." picks through the folder dialog, and a registered
//     machine's sheet has no such row: the default is a folder of this
//     machine.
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
} = require('./simplify2_harness');
const {installTokenisedCss} = require('./designTokens');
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
    labels.filter(t => /^Default working directory:/.test(t)).length,
    1,
    'the sheet has one row for the default working directory',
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

/** The texts of the Settings drop-down's entries, in order. */
function defaultDirEntries(win) {
  return Array.from(byId(win, 'cfg-default-work-dir').options, o => o.textContent);
}

/** What a browser fires at a drop-down the user picked an entry of. */
function firePick(win, select) {
  select.dispatchEvent(new win.Event('input', {bubbles: true}));
  select.dispatchEvent(new win.Event('change', {bubbles: true}));
}

/** Pick the entry valued `value` in the Settings drop-down, as the user does. */
function pickDefaultDir(win, value) {
  const select = byId(win, 'cfg-default-work-dir');
  select.value = value;
  firePick(win, select);
}

/** Pick "Choose ..." in the Settings drop-down, as the user does. */
function pickChoose(win) {
  const select = byId(win, 'cfg-default-work-dir');
  Array.from(select.options).find(o => o.dataset.choose).selected = true;
  firePick(win, select);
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
  const row = byId(win, 'cfg-default-work-dir-row');
  const select = byId(win, 'cfg-default-work-dir');
  assert.ok(row.textContent.trim().startsWith('Default working directory:'));
  assert.strictEqual(select.parentNode, row, 'the label is followed by the drop-down');
  const following = win.Node.DOCUMENT_POSITION_FOLLOWING;
  const modelRow = byId(win, 'cfg-default-model-row');
  assert.ok(row.compareDocumentPosition(modelRow) & following, 'ahead of Default model');
  assert.ok(
    modelRow.compareDocumentPosition(byId(win, 'cfg-max-budget')) & following,
    'which is ahead of Max budget',
  );
  // The folders of the chat header's drop-down, with no entry for
  // none, and the default selected -- not the folder of the chat on
  // screen.
  assert.deepStrictEqual(defaultDirEntries(win), [
    '/srv/project',
    '/srv/other',
    '/srv/third',
    'Choose ...',
  ]);
  assert.strictEqual(select.value, '/srv/project');

  // The pick is saved with the sheet, alone, and moves nothing before
  // the daemon has stored it.
  pickDefaultDir(win, '/srv/other');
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
  assert.strictEqual(select.value, '/srv/other');
  // Another surface saves another default while the sheet is open: an
  // untouched drop-down follows.
  daemonAdopts(win, '/srv/project');
  assert.strictEqual(select.value, '/srv/project');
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
  const select = byId(win, 'cfg-default-work-dir');
  assert.deepStrictEqual(defaultDirEntries(win), [
    '/srv/elsewhere',
    '/srv/project',
    '/srv/other',
    '/srv/third',
    'Choose ...',
  ]);
  assert.strictEqual(select.value, '/srv/elsewhere');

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
  assert.strictEqual(select.value, '/srv/elsewhere');
  closeSettings(win);
  assert.strictEqual(savedConfigs(posted).length, 1);
  assert.strictEqual(submitPrompt(win, posted, 'go').workDir, '/srv/elsewhere');
  win.close();
  console.log('  ok - a default the daemon refuses is not adopted');
}

function testChooseOpensTheFolderDialogAndAMachinesSheetHasNoDefault() {
  const {win, posted} = makeFolderPage('/srv/other');
  installTokenisedCss(win, 'main.css');
  openSettings(win);
  const row = byId(win, 'cfg-default-work-dir-row');
  const select = byId(win, 'cfg-default-work-dir');
  assert.notStrictEqual(win.getComputedStyle(row).display, 'none');

  // "Choose ..." is not a value: the drop-down springs back, the sheet
  // hears of no edit, and the folder dialog opens at the default.
  pickChoose(win);
  assert.strictEqual(select.value, '/srv/other');
  const dialog = byId(win, 'folder-picker');
  assert.ok(!dialog.hidden);
  assert.strictEqual(
    byId(win, 'folder-picker-title').textContent,
    'Choose the Default Working Directory',
  );
  const listing = ofType(posted, 'listDir').pop();
  assert.strictEqual(listing.path, '/srv/other');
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
  assert.strictEqual(select.value, '/srv/other');
  click(win, dialog.querySelector('.folder-picker-cancel'));
  closeSettings(win);
  assert.strictEqual(lastMsg(posted, 'saveConfig'), null, 'nothing was edited');

  // The folder picked in the dialog is selected, as an edit of the
  // sheet: a repaint by the daemon's configData keeps it, and closing
  // the sheet saves it.
  openSettings(win);
  pickChoose(win);
  typed.value = '/srv/new';
  click(win, dialog.querySelector('.folder-picker-select'));
  send(win, {
    type: 'dirListing',
    token: ofType(posted, 'listDir').pop().token,
    path: '/srv/new',
    entries: [],
  });
  assert.ok(dialog.hidden);
  assert.strictEqual(select.value, '/srv/new');
  assert.strictEqual(defaultDirEntries(win)[0], '/srv/new');
  sendConfig(win, '/srv/other');
  assert.strictEqual(select.value, '/srv/new', 'the unsaved pick is kept');
  assert.strictEqual(currentDir(win), '/srv/other', 'and is no folder of any chat yet');
  closeSettings(win);
  assert.deepStrictEqual(savedConfigs(posted), [{work_dir: '/srv/new'}]);
  assert.strictEqual(
    lastMsg(posted, 'pickWorkDir'),
    null,
    'the daemon records its default among the folders itself',
  );

  // The sheet of a registered machine has no such row, nor one for the
  // default model: both are settings of this machine.
  send(win, {type: 'machines', machines: MACHINES});
  pickMachine(win, 'gpu-box');
  openSettings(win);
  assert.ok(byId(win, 'settings-panel').classList.contains('for-machine'));
  assert.strictEqual(win.getComputedStyle(row).display, 'none');
  assert.strictEqual(
    win.getComputedStyle(byId(win, 'cfg-default-model-row')).display,
    'none',
  );
  win.close();
  console.log('  ok - Choose ... picks a default through the folder dialog; a machine\u2019s sheet has no default');
}

function main() {
  testAnEditOfAnotherFieldSavesNoDirectory();
  testRemoteBlankWhenNothingIsStored();
  testRemoteAdoptsGlobalWorkDirWithoutEcho();
  testDefaultWorkDirIsSavedWithTheSheetAndFollowedByTheChatsWithoutAFolderOfTheirOwn();
  testADefaultTheDaemonRefusesIsNotAdopted();
  testChooseOpensTheFolderDialogAndAMachinesSheetHasNoDefault();
  console.log('settingsWorkDirField.test.js: all tests passed');
}

main();
