// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// End-to-end (jsdom) tests of the folder a chat's tasks run in: the real
// media/chat.html + media/main.js, fed the events the daemon emits.
//
// * The folder is the chat's own pick in the header's drop-down, else the
//   default folder of the chat's project, else the "Default working
//   directory" of Settings (the daemon's `work_dir`).  The header shows it
//   selected and a submit carries it as `workDir`.
// * A pick is checked with the daemon (`listDir`, token `workdir:<n>`) and
//   is that chat's alone: the daemon is told the tab's folder
//   (`pickWorkDir`), never `setWorkDir`.  Picking the folder the defaults
//   give says so (`isDefault`): the chat has no pick then.
// * Every chat keeps its own folder across tab switches, and across a
//   reload through the daemon, which keeps the picks with the tabs
//   (chatSharedPicks.test.js); the Explorer, Task Info and the `@` picker
//   browse the folder of the chat on screen; a terminal opened from a
//   chat starts in it, and the paths of its transcript are looked up in
//   it.
// * A chat without a pick follows a default that changes; a chat with a
//   pick does not.
// * A prompt sent while a pick is being checked goes out behind the check,
//   in the picked folder; a folder the daemon cannot list changes nothing.
// * A tab that comes to show another chat is on that chat's defaults once
//   the daemon lists the tab without the pick.
// * A chat of a registered machine runs in that machine's folder, which a
//   pick there changes on that machine.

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
  fakeMatchMedia,
  recordTimers,
  fireTimers,
  installXtermStub,
  settle,
} = require('./simplify2_harness');
const {makeRunner, showSection} = require('./ui_antipattern_harness');
const {
  CHOOSE,
  currentDir,
  optionLabels,
  pick,
  errorNotifications,
  rootRows,
  answerWorkDirCheck,
  answerListing,
} = require('./workdir_helpers');
const {MACHINES} = require('./settings_helpers');

const windows = [];
const {test, report} = makeRunner({windows});

const NOW = Date.now() / 1000;
// The daemon's settings on a first installation: its folder is the
// user's home directory, the only folder selected so far.
const HOME = {
  work_dir: '/home/u',
  recent_work_dirs: [{path: '/home/u', ts: NOW}],
};
const CONFIG = {
  work_dir: '/home/u',
  recent_work_dirs: [
    {path: '/home/u', ts: NOW},
    {path: '/work/other', ts: NOW - 60},
    {path: '/work/third', ts: NOW - 120},
  ],
};

/** A project as the daemon's `projects` event lists it. */
function project(id, name, settings) {
  return {
    id,
    name,
    description: '',
    settings: settings || {},
    isPinned: false,
    createdAt: NOW - 1000,
    updatedAt: NOW - 1000,
  };
}
const PAPER = project('p1', 'Paper', {default_work_dir: '/work/paper'});
const SITE = project('p2', 'Site');

/**
 * A remote-chat page that has the daemon's settings; `desktop` gives it
 * the layout with the Explorer, `terminal` the terminal tabs (over a
 * stubbed xterm), `initialState` what a page left behind (a reload).
 */
function openPage(opts) {
  const {
    desktop = false,
    terminal = false,
    initialState,
    config = CONFIG,
  } = opts || {};
  const page = makePage({
    bodyClass: 'remote-chat',
    initialState,
    sourceUrl: 'chatdefaults-main.js',
    extraScripts: terminal ? ['terminalTab.js'] : [],
    beforeScripts(win) {
      stubRaf(win);
      if (desktop) fakeMatchMedia(win, true);
      if (terminal) installXtermStub(win);
    },
  });
  windows.push(page.win);
  send(page.win, {type: 'configData', config, apiKeys: {}});
  return page;
}

/** Type `text` in the composer and press Send. */
function pressSend(win, text) {
  typeInto(win, byId(win, 'task-input'), text);
  click(win, byId(win, 'send-btn'));
}

/** Send `text` and return the `submit` the page posted for it. */
function submit(win, posted, text) {
  const before = ofType(posted, 'submit').length;
  pressSend(win, text);
  const sent = ofType(posted, 'submit');
  assert.strictEqual(sent.length, before + 1, 'one submit is posted');
  assert.strictEqual(sent[before].prompt, text);
  return sent[before];
}

/** The folder whose files the composer's `@` picker asks the daemon for. */
function mentionFolder(win, posted) {
  typeInto(win, byId(win, 'task-input'), '@');
  const folder = lastMsg(posted, 'getFiles').workDir;
  typeInto(win, byId(win, 'task-input'), '');
  return folder;
}

/** The daemon ran the task of `tabId` in chat `chatId` to its end. */
function finishTask(win, tabId, chatId, task) {
  send(win, {type: 'task_events', events: [], task, tabId, chat_id: chatId});
  send(win, {type: 'task_done', tabId});
}

/** Pick project `id` in the chat header's project drop-down. */
function pickProject(win, id) {
  const select = byId(win, 'chat-project');
  select.value = id;
  select.dispatchEvent(new win.Event('change', {bubbles: true}));
}

/** The folder checks (`listDir` with a `workdir:` token) posted so far. */
function folderChecks(posted) {
  return ofType(posted, 'listDir').filter(m =>
    String(m.token).startsWith('workdir:'),
  );
}

/** Pick `dir` in the header and have the daemon list it. */
function pickFolder(win, posted, dir) {
  pick(win, dir);
  answerWorkDirCheck(win, posted, dir);
}

/**
 * The folder pick of every tab as the page told it to the daemon, which
 * keeps it with the tab: the folder of the tab's last `pickWorkDir`,
 * unless that one said the folder is what the defaults give.
 */
function toldPicks(posted) {
  const picks = {};
  for (const m of ofType(posted, 'pickWorkDir')) {
    if (m.isDefault) delete picks[m.tabId];
    else picks[m.tabId] = m.workDir;
  }
  return picks;
}

/** The top-level folders of the Explorer's tree. */
function explorerShows(win) {
  return rootRows(win).map(r => r.dataset.explorerPath);
}

/**
 * The Explorer keeps the tree it shows until the folder it is to show
 * next answers: have the daemon list `dir`, which the Explorer must
 * have asked for, and return the top-level folders it shows then.
 */
function explorerAfterListing(win, posted, dir) {
  answerListing(win, posted, dir, '', []);
  return explorerShows(win);
}

test('on a first installation the home directory is the folder selected in the header, and tasks run in it', () => {
  const {win, posted} = openPage({config: HOME});
  assert.strictEqual(currentDir(win), '/home/u');
  assert.deepStrictEqual(optionLabels(win), ['/home/u', 'Choose ...']);
  assert.strictEqual(
    byId(win, 'chat-workdir').title,
    'The next task runs in /home/u',
  );
  assert.strictEqual(submit(win, posted, 'hello').workDir, '/home/u');
});

test('a chat runs in its own pick, else its project\u2019s default folder, else the default of Settings; the header shows it and the submit carries it', () => {
  const {win, posted} = openPage();
  send(win, {type: 'projects', projects: [PAPER, SITE], chatProjects: {}});

  // No pick and no project: the default of Settings.
  const first = win._testApi.getActiveTabId();
  assert.strictEqual(currentDir(win), '/home/u');
  assert.strictEqual(submit(win, posted, 'one').workDir, '/home/u');
  finishTask(win, first, 'c1', 'one');

  // A new chat put in Paper: the project's folder, at once and without
  // a word to the daemon; the list offers it though nobody selected it.
  win._testApi.createNewTab();
  const tabId = win._testApi.getActiveTabId();
  pickProject(win, 'p1');
  assert.strictEqual(currentDir(win), '/work/paper');
  assert.deepStrictEqual(optionLabels(win), [
    '/work/paper',
    '/home/u',
    '/work/other',
    '/work/third',
    'Choose ...',
  ]);
  assert.deepStrictEqual(folderChecks(posted), []);
  const second = submit(win, posted, 'two');
  assert.deepStrictEqual(
    [second.workDir, second.projectId],
    ['/work/paper', 'p1'],
  );
  finishTask(win, tabId, 'c2', 'two');
  send(win, {type: 'chatProject', chatId: 'c2', projectId: 'p1'});
  assert.strictEqual(currentDir(win), '/work/paper');

  // A pick in the header is the chat's own folder once the daemon has
  // listed it: the daemon is told the tab's folder, its own stays.
  pick(win, '/work/other');
  assert.strictEqual(currentDir(win), '/work/paper', 'not before the answer');
  answerWorkDirCheck(win, posted, '/work/other');
  assert.strictEqual(currentDir(win), '/work/other');
  assert.deepStrictEqual(
    ofType(posted, 'pickWorkDir').map(m => [m.tabId, m.workDir, m.isDefault]),
    [[tabId, '/work/other', false]],
  );
  assert.deepStrictEqual(ofType(posted, 'setWorkDir'), []);
  assert.deepStrictEqual(ofType(posted, 'saveConfig'), []);
  // The default the chat left is still on offer.
  assert.ok(optionLabels(win).includes('/work/paper'));
  const third = submit(win, posted, 'three');
  assert.strictEqual(third.workDir, '/work/other');
  assert.ok(!('projectId' in third), 'the daemon has the chat\u2019s project');
  finishTask(win, tabId, 'c2', 'three');

  // The chat left on the default of Settings never moved.
  win._testApi.switchToTab(first);
  assert.strictEqual(currentDir(win), '/home/u');
  win._testApi.switchToTab(tabId);

  // Picking the folder the defaults give drops the pick: the chat
  // follows its project again.
  pickFolder(win, posted, '/work/paper');
  assert.strictEqual(currentDir(win), '/work/paper');
  assert.deepStrictEqual(toldPicks(posted), {}, 'the daemon is told so');
  const moved = project('p1', 'Paper', {default_work_dir: '/work/third'});
  send(win, {type: 'projects', projects: [moved, SITE]});
  assert.strictEqual(currentDir(win), '/work/third');
  assert.strictEqual(submit(win, posted, 'four').workDir, '/work/third');
});

test('"Choose ..." picks a folder for the chat on screen through the folder dialog', () => {
  const {win, posted} = openPage();
  const tabId = win._testApi.getActiveTabId();
  pick(win, CHOOSE);
  const dialog = byId(win, 'folder-picker');
  assert.ok(!dialog.hidden, 'the folder dialog is open');
  assert.strictEqual(currentDir(win), '/home/u', '"Choose ..." is no folder');
  // The dialog browses through the daemon, from the chat's folder.
  const listing = lastMsg(posted, 'listDir');
  assert.strictEqual(listing.path, '/home/u');
  send(win, {
    type: 'dirListing',
    token: listing.token,
    path: listing.path,
    entries: [{name: 'chosen', isDir: true}],
  });
  click(win, dialog.querySelector('.folder-picker-item'));
  click(win, dialog.querySelector('.folder-picker-select'));
  assert.ok(dialog.hidden, 'the dialog closed');
  assert.strictEqual(currentDir(win), '/home/u/chosen');
  assert.deepStrictEqual(toldPicks(posted), {[tabId]: '/home/u/chosen'});
  assert.deepStrictEqual(ofType(posted, 'setWorkDir'), []);
  assert.strictEqual(submit(win, posted, 'go').workDir, '/home/u/chosen');
});

test('two chats keep their own folders across tab switches and, through the daemon, a reload; the Explorer, Task Info and the @ picker browse the folder of the chat on screen', () => {
  const before = openPage({desktop: true});
  const {win, posted} = before;
  showSection(win, 'meta-explorer');
  const one = win._testApi.getActiveTabId();
  assert.deepStrictEqual(explorerShows(win), ['/home/u']);
  pickFolder(win, posted, '/work/other');
  assert.deepStrictEqual(explorerAfterListing(win, posted, '/work/other'), [
    '/work/other',
  ]);

  // A new chat starts on the default, whatever the chat left runs in.
  win._testApi.createNewTab();
  const two = win._testApi.getActiveTabId();
  assert.strictEqual(currentDir(win), '/home/u');
  assert.deepStrictEqual(explorerAfterListing(win, posted, '/home/u'), [
    '/home/u',
  ]);
  pickFolder(win, posted, '/work/third');
  assert.deepStrictEqual(explorerAfterListing(win, posted, '/work/third'), [
    '/work/third',
  ]);
  assert.strictEqual(byId(win, 'meta-workdir').textContent, '/work/third');

  win._testApi.switchToTab(one);
  assert.strictEqual(currentDir(win), '/work/other');
  assert.deepStrictEqual(explorerAfterListing(win, posted, '/work/other'), [
    '/work/other',
  ]);
  assert.strictEqual(byId(win, 'meta-workdir').textContent, '/work/other');
  assert.strictEqual(mentionFolder(win, posted), '/work/other');
  assert.strictEqual(submit(win, posted, 'in one').workDir, '/work/other');
  win._testApi.switchToTab(two);
  assert.strictEqual(currentDir(win), '/work/third');
  assert.strictEqual(mentionFolder(win, posted), '/work/third');
  assert.strictEqual(submit(win, posted, 'in two').workDir, '/work/third');
  // The daemon was told each tab's folder, and keeps them with the tabs.
  assert.deepStrictEqual(toldPicks(posted), {
    [one]: '/work/other',
    [two]: '/work/third',
  });

  // The page is reloaded: the daemon lists the tabs with their folders,
  // and each comes back in its own.
  const state = JSON.parse(JSON.stringify(before.getState()));
  const after = openPage({initialState: state});
  const row = (tabId, title, pickedWorkDir) => ({
    tabId,
    chatId: '',
    title,
    workDir: '',
    pickedWorkDir,
  });
  send(after.win, {
    type: 'tabs_state',
    tabs: [
      row(one, 'in one', '/work/other'),
      row(two, 'in two', '/work/third'),
    ],
  });
  assert.strictEqual(after.win._testApi.getActiveTabId(), two);
  assert.strictEqual(currentDir(after.win), '/work/third');
  after.win._testApi.switchToTab(one);
  assert.strictEqual(currentDir(after.win), '/work/other');
  assert.strictEqual(
    submit(after.win, after.posted, 'back in one').workDir,
    '/work/other',
  );
  assert.deepStrictEqual(folderChecks(after.posted), [], 'nothing is asked');
  assert.deepStrictEqual(ofType(after.posted, 'pickWorkDir'), [], 'nor told');
});

test('a chat without a pick follows a default that changes; a chat with a pick does not', () => {
  const {win, posted} = openPage({desktop: true});
  showSection(win, 'meta-explorer');
  send(win, {type: 'projects', projects: [PAPER, SITE], chatProjects: {}});
  const follower = win._testApi.getActiveTabId();
  win._testApi.createNewTab();
  const picked = win._testApi.getActiveTabId();
  pickFolder(win, posted, '/work/other');
  win._testApi.createNewTab();
  const inPaper = win._testApi.getActiveTabId();
  pickProject(win, 'p1');
  assert.strictEqual(currentDir(win), '/work/paper');

  // Settings (here or on another surface) names another default.
  win._testApi.switchToTab(follower);
  send(win, {type: 'workDirChanged', workDir: '/work/third'});
  assert.strictEqual(currentDir(win), '/work/third');
  assert.deepStrictEqual(explorerAfterListing(win, posted, '/work/third'), [
    '/work/third',
  ]);
  assert.strictEqual(submit(win, posted, 'follow').workDir, '/work/third');
  win._testApi.switchToTab(picked);
  assert.strictEqual(currentDir(win), '/work/other');
  win._testApi.switchToTab(inPaper);
  assert.strictEqual(currentDir(win), '/work/paper', 'its project decides');

  // The same through the daemon's settings, with the chat on screen
  // being one that keeps its folder: nothing moves under it.
  win._testApi.switchToTab(picked);
  assert.deepStrictEqual(explorerAfterListing(win, posted, '/work/other'), [
    '/work/other',
  ]);
  const asked = ofType(posted, 'listDir').length;
  send(win, {
    type: 'configData',
    config: Object.assign({}, CONFIG, {work_dir: '/work/fourth'}),
    apiKeys: {},
  });
  assert.strictEqual(currentDir(win), '/work/other');
  assert.deepStrictEqual(explorerShows(win), ['/work/other']);
  assert.strictEqual(ofType(posted, 'listDir').length, asked, 'nothing moves');
  assert.strictEqual(submit(win, posted, 'stay').workDir, '/work/other');
  win._testApi.switchToTab(follower);
  assert.strictEqual(currentDir(win), '/work/fourth');

  // A project's default changes: its chats without a pick follow, and
  // a chat taken out of the project is back on the default of Settings.
  win._testApi.switchToTab(inPaper);
  const moved = project('p1', 'Paper', {default_work_dir: '/work/moved'});
  send(win, {type: 'projects', projects: [moved, SITE]});
  assert.strictEqual(currentDir(win), '/work/moved');
  assert.deepStrictEqual(explorerAfterListing(win, posted, '/work/moved'), [
    '/work/moved',
  ]);
  pickProject(win, '');
  assert.strictEqual(currentDir(win), '/work/fourth');
  assert.deepStrictEqual(explorerAfterListing(win, posted, '/work/fourth'), [
    '/work/fourth',
  ]);
  assert.deepStrictEqual(ofType(posted, 'setWorkDir'), []);
});

test('a prompt sent while a pick is being checked goes out behind the check, in the picked folder; a folder the daemon cannot list changes nothing', () => {
  const {win, posted} = openPage();
  const box = byId(win, 'task-input');
  const tabId = win._testApi.getActiveTabId();

  pick(win, '/work/other');
  pressSend(win, 'write it');
  assert.strictEqual(lastMsg(posted, 'submit'), null, 'the prompt waits');
  assert.strictEqual(box.value, 'write it');
  answerWorkDirCheck(win, posted, '/work/other');
  assert.strictEqual(lastMsg(posted, 'submit').workDir, '/work/other');
  assert.strictEqual(lastMsg(posted, 'submit').prompt, 'write it');
  assert.strictEqual(box.value, '');
  finishTask(win, tabId, 'c1', 'write it');

  // A folder that is gone: said, and the chat stays where it was; the
  // prompt that waited for it stays in the box.
  pick(win, '/work/third');
  pressSend(win, 'and again');
  answerWorkDirCheck(win, posted, '/work/third', 'No such directory');
  assert.deepStrictEqual(errorNotifications(win).length, 1);
  assert.ok(errorNotifications(win)[0].includes('No such directory'));
  assert.strictEqual(currentDir(win), '/work/other');
  assert.strictEqual(ofType(posted, 'submit').length, 1);
  assert.strictEqual(box.value, 'and again');
  assert.deepStrictEqual(toldPicks(posted), {[tabId]: '/work/other'});

  // A pick in another chat neither supersedes this chat's check nor
  // takes its answer: each chat gets the folder picked in it.
  typeInto(win, box, '');
  pick(win, '/work/third');
  win._testApi.createNewTab();
  const other = win._testApi.getActiveTabId();
  pick(win, '/work/other');
  answerWorkDirCheck(win, posted, '/work/third');
  assert.strictEqual(
    currentDir(win),
    '/home/u',
    'the other chat\u2019s answer',
  );
  answerWorkDirCheck(win, posted, '/work/other');
  assert.strictEqual(currentDir(win), '/work/other');
  assert.deepStrictEqual(toldPicks(posted), {
    [tabId]: '/work/third',
    [other]: '/work/other',
  });
});

test('a folder check the daemon does not answer is given up after ten seconds: it is said, the chat stays where it was with its prompt in the box, and the late answer is dropped', () => {
  const {win, posted} = openPage();
  // The timers that give an unanswered check up, fired by hand.
  const timers = recordTimers(win, 10000);
  const box = byId(win, 'task-input');

  pick(win, '/work/other');
  pressSend(win, 'write it');
  assert.strictEqual(lastMsg(posted, 'submit'), null, 'the prompt waits');
  fireTimers(timers);
  assert.strictEqual(errorNotifications(win).length, 1);
  assert.ok(
    errorNotifications(win)[0].includes(
      "No answer about the folder '/work/other': the working directory is unchanged.",
    ),
  );
  assert.strictEqual(currentDir(win), '/home/u');
  assert.strictEqual(box.value, 'write it');
  // The answer comes after all: it is nobody's.
  answerWorkDirCheck(win, posted, '/work/other');
  assert.strictEqual(currentDir(win), '/home/u');
  assert.strictEqual(lastMsg(posted, 'submit'), null);
  assert.strictEqual(lastMsg(posted, 'pickWorkDir'), null);
  // The prompt is the user's to send, to the folder shown.
  click(win, byId(win, 'send-btn'));
  assert.strictEqual(lastMsg(posted, 'submit').workDir, '/home/u');

  // A check that was answered is over: its timer gives nothing up.
  send(win, {type: 'task_done', tabId: win._testApi.getActiveTabId()});
  pickFolder(win, posted, '/work/third');
  fireTimers(timers);
  assert.strictEqual(errorNotifications(win).length, 1);
  assert.strictEqual(currentDir(win), '/work/third');
});

test('a tab that comes to show another chat is on that chat\u2019s defaults once the daemon, which keeps the picks with the tabs, lists it without the pick', () => {
  const {win, posted} = openPage();
  const tabId = win._testApi.getActiveTabId();
  pickFolder(win, posted, '/work/other');
  const told = lastMsg(posted, 'pickWorkDir');
  assert.strictEqual(submit(win, posted, 'mine').workDir, '/work/other');
  // The chat the tab's own task made keeps the pick: the daemon binds
  // the tab to it and lists the pick as before.
  const row = {tabId, title: 'mine', workDir: '/work/other'};
  send(win, {
    type: 'tabs_state',
    tabs: [{...row, chatId: 'c1', pickedWorkDir: '/work/other'}],
    acks: [told.ack],
  });
  finishTask(win, tabId, 'c1', 'mine');
  assert.strictEqual(currentDir(win), '/work/other');
  // A chat of the Chats list is loaded into the tab: the daemon drops
  // the pick with the chat it was made for, and the chat's folder is
  // its own to decide.
  send(win, {
    type: 'tabs_state',
    tabs: [{...row, chatId: 'c-older'}],
    acks: [],
  });
  send(win, {
    type: 'task_events',
    events: [],
    task: 'an older task',
    tabId,
    chat_id: 'c-older',
  });
  assert.strictEqual(currentDir(win), '/home/u');
  assert.strictEqual(submit(win, posted, 'next').workDir, '/home/u');
});

test('a chat of a registered machine runs in that machine\u2019s folder: a pick there is that machine\u2019s, and the submit names none', () => {
  const {win, posted} = openPage();
  send(win, {type: 'machines', machines: MACHINES, checkedAt: 1});
  pickFolder(win, posted, '/work/other');
  const tabId = win._testApi.getActiveTabId();
  pickMachine(win, 'gpu-box');
  send(win, {
    type: 'machineWorkDirs',
    machine: 'gpu-box',
    workDir: '/gpu/ws',
    recentWorkDirs: [
      {path: '/gpu/ws', ts: NOW},
      {path: '/gpu/data', ts: NOW - 60},
    ],
  });
  assert.strictEqual(currentDir(win), '/gpu/ws');
  pick(win, '/gpu/data');
  const check = folderChecks(posted).pop();
  assert.deepStrictEqual([check.path, check.machine], ['/gpu/data', 'gpu-box']);
  send(win, {
    type: 'dirListing',
    token: check.token,
    machine: 'gpu-box',
    path: '/gpu/data',
    entries: [],
  });
  assert.deepStrictEqual(
    ofType(posted, 'setWorkDir').map(m => [m.workDir, m.machine]),
    [['/gpu/data', 'gpu-box']],
  );
  assert.strictEqual(ofType(posted, 'pickWorkDir').length, 1, 'the local one');
  const sent = submit(win, posted, 'train');
  assert.strictEqual(sent.machine, 'gpu-box');
  assert.ok(!('workDir' in sent), 'gpu-box runs it in its own folder');
  // Back on this machine the chat is in the folder picked for it here.
  assert.deepStrictEqual(toldPicks(posted), {[tabId]: '/work/other'});
});

test('a terminal opened from a chat starts in that chat\u2019s folder, and the paths of its transcript are looked up there', async () => {
  const {win, posted} = openPage({terminal: true});
  win._testApi.endLaunch();
  const one = win._testApi.getActiveTabId();
  pickFolder(win, posted, '/work/other');
  win._testApi.createNewTab();
  const two = win._testApi.getActiveTabId();

  // The chat without a pick, then the chat with one.
  send(win, {type: 'tool_call', name: 'Read', path: 'src/a.py', tabId: two});
  click(win, byId(win, 'terminal-btn'));
  await settle();
  win._testApi.switchToTab(one);
  send(win, {type: 'tool_call', name: 'Read', path: 'src/b.py', tabId: one});
  click(win, byId(win, 'terminal-btn'));
  await settle();

  assert.deepStrictEqual(
    ofType(posted, 'terminalOpen').map(m => m.workDir),
    ['/home/u', '/work/other'],
  );
  assert.deepStrictEqual(
    ofType(posted, 'checkPaths').map(m => `${m.paths.join()} in ${m.workDir}`),
    ['src/a.py in /home/u', 'src/b.py in /work/other'],
  );
}).then(() => report('chatFolderRule'));
