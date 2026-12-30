// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// End-to-end (jsdom) tests of the folder a chat's tasks run in: the real
// media/chat.html + media/main.js, fed the events the daemon emits.
//
// * A chat in no project runs in its own pick in the drop-down of the
//   top strip, else in the "Default working directory" of Settings
//   (the daemon's `work_dir`).  A chat in a project runs in the
//   project's default folder, its own or else the one of Settings: a
//   folder picked in the strip has no say there.  The strip shows the
//   folder selected and a submit carries it as `workDir`, with the
//   machine the strip shows.
// * The drop-down is its button (the select that holds the folders is
//   never shown): the button reads the folder in use, its tooltip says
//   where the next task runs, a press opens the list of the folders, in
//   which a pick is the chat's, and the button is locked while the chat
//   is in a project.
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
//   pick there changes on that machine; in a project of that machine
//   that has a folder of its own it runs in that folder, and the button
//   is locked on it.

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
  stripButton,
  stripLabel,
  flushMicrotasks,
  stubRaf,
  fakeMatchMedia,
  recordTimers,
  fireTimers,
  installXtermStub,
  settle,
  twoTabs,
  sendTabsState,
} = require('./simplify2_harness');
const {makeRunner, showPane} = require('./ui_antipattern_harness');
const {
  CHOOSE,
  currentDir,
  optionLabels,
  pick,
  errorNotifications,
  rootRows,
  answerWorkDirCheck,
  answerListing,
  workDirChecks,
  project,
  pickProject,
  pressSend,
  submitPrompt,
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

const PAPER = project('p1', 'Paper', {default_work_dir: '/work/paper'}, NOW);
const SITE = project('p2', 'Site', {}, NOW);

/**
 * A remote-chat page that has the daemon's settings; `desktop` gives it
 * the layout with the Explorer, `terminal` the terminal tabs (over a
 * stubbed xterm), `lists` the lists of the strip's drop-downs
 * (media/searchSelect.js: a press on a drop-down's button opens its
 * list), `initialState` what a page left behind (a reload).
 */
function openPage(opts) {
  const {
    desktop = false,
    terminal = false,
    lists = false,
    initialState,
    config = CONFIG,
  } = opts || {};
  const page = makePage({
    bodyClass: 'remote-chat',
    initialState,
    sourceUrl: 'chatdefaults-main.js',
    extraScripts: [
      ...(terminal ? ['terminalTab.js'] : []),
      ...(lists ? ['searchSelect.js'] : []),
    ],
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

/** Pick `dir` in the strip and have the daemon list it. */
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

/** The machine ('' for this one) and the folder the strip's two drop-downs show. */
function stripShows(win) {
  return [byId(win, 'chat-machine').value, currentDir(win)];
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

/**
 * gpu-box's `projects` event, as this daemon passes it on: Training,
 * whose default folder is `folder`, and Eval, which has none, with
 * gpu-box's chat c9 in project `of`.
 */
function sendGpuProjects(win, folder, of) {
  send(win, {
    type: 'projects',
    machine: 'gpu-box',
    forwarded: true,
    projects: [
      project('g1', 'Training', {default_work_dir: folder}, NOW),
      project('g2', 'Eval', {}, NOW),
    ],
    chatProjects: {c9: of},
  });
}

test('on a first installation the home directory is the folder selected in the strip, and tasks run in it', () => {
  const {win, posted} = openPage({config: HOME});
  assert.strictEqual(currentDir(win), '/home/u');
  assert.deepStrictEqual(optionLabels(win), ['/home/u', 'Choose ...']);
  assert.strictEqual(
    stripButton(win, 'chat-workdir').title,
    'The next task runs in /home/u',
  );
  assert.strictEqual(submitPrompt(win, posted, 'hello').workDir, '/home/u');
});

test('a chat in no project runs in its own pick, else the default of Settings; a chat in a project runs in its project\u2019s folder, its own or else the default of Settings, whatever was picked in the strip; the strip shows it and the submit carries it', () => {
  const {win, posted} = openPage();
  send(win, {type: 'machines', machines: MACHINES, checkedAt: 1});
  send(win, {type: 'projects', projects: [PAPER, SITE], chatProjects: {}});

  // No pick and no project: the default of Settings, on this machine.
  const first = win._testApi.getActiveTabId();
  assert.deepStrictEqual(stripShows(win), ['', '/home/u']);
  const one = submitPrompt(win, posted, 'one');
  assert.deepStrictEqual([one.machine, one.workDir], ['', '/home/u']);
  finishTask(win, first, 'c1', 'one');

  // A pick in the strip is the chat's own folder once the daemon has
  // listed it: the daemon is told the tab's folder, its own stays.
  pick(win, '/work/other');
  assert.strictEqual(currentDir(win), '/home/u', 'not before the answer');
  answerWorkDirCheck(win, posted, '/work/other');
  assert.strictEqual(currentDir(win), '/work/other');
  assert.deepStrictEqual(
    ofType(posted, 'pickWorkDir').map(m => [m.tabId, m.workDir, m.isDefault]),
    [[first, '/work/other', false]],
  );
  assert.deepStrictEqual(ofType(posted, 'setWorkDir'), []);
  assert.deepStrictEqual(ofType(posted, 'saveConfig'), []);
  // The default the chat left is still on offer.
  assert.ok(optionLabels(win).includes('/home/u'));
  assert.strictEqual(submitPrompt(win, posted, 'two').workDir, '/work/other');
  finishTask(win, first, 'c1', 'two');

  // A new chat put in Paper: the project's folder, at once and without
  // a word to the daemon; the list offers it though nobody selected it.
  win._testApi.createNewTab();
  const tabId = win._testApi.getActiveTabId();
  assert.strictEqual(currentDir(win), '/home/u');
  const asked = workDirChecks(posted).length;
  pickProject(win, 'p1');
  assert.strictEqual(currentDir(win), '/work/paper');
  assert.deepStrictEqual(optionLabels(win), [
    '/work/paper',
    '/work/other',
    '/home/u',
    '/work/third',
    'Choose ...',
  ]);
  assert.strictEqual(workDirChecks(posted).length, asked, 'nothing is asked');
  const third = submitPrompt(win, posted, 'three');
  assert.deepStrictEqual(
    [third.workDir, third.projectId],
    ['/work/paper', 'p1'],
  );
  finishTask(win, tabId, 'c2', 'three');
  send(win, {type: 'chatProject', chatId: 'c2', projectId: 'p1'});
  assert.strictEqual(currentDir(win), '/work/paper');
  const fourth = submitPrompt(win, posted, 'four');
  assert.strictEqual(fourth.workDir, '/work/paper');
  assert.ok(!('projectId' in fourth), 'the daemon has the chat\u2019s project');
  finishTask(win, tabId, 'c2', 'four');
  // Moved to a project that has no folder of its own, it runs in the
  // default of Settings.
  pickProject(win, 'p2');
  assert.strictEqual(currentDir(win), '/home/u');
  assert.strictEqual(submitPrompt(win, posted, 'five').workDir, '/home/u');

  // The chat that has a pick is put in Paper: the pick has no say
  // there, and the daemon, which keeps it with the tab, is told nothing.
  win._testApi.switchToTab(first);
  assert.strictEqual(currentDir(win), '/work/other');
  pickProject(win, 'p1');
  assert.strictEqual(currentDir(win), '/work/paper');
  assert.strictEqual(submitPrompt(win, posted, 'six').workDir, '/work/paper');
  finishTask(win, first, 'c1', 'six');
  const moved = project('p1', 'Paper', {default_work_dir: '/work/third'}, NOW);
  send(win, {type: 'projects', projects: [moved, SITE]});
  assert.strictEqual(currentDir(win), '/work/third');
  assert.strictEqual(submitPrompt(win, posted, 'seven').workDir, '/work/third');
  finishTask(win, first, 'c1', 'seven');
  assert.deepStrictEqual(toldPicks(posted), {[first]: '/work/other'});
  // Taken out of the project, the chat is in its own pick again.
  pickProject(win, '');
  assert.strictEqual(currentDir(win), '/work/other');
  assert.strictEqual(submitPrompt(win, posted, 'eight').workDir, '/work/other');
  finishTask(win, first, 'c1', 'eight');

  // Picking the folder the defaults give drops the pick: the chat
  // follows the default of Settings again.
  pickFolder(win, posted, '/home/u');
  assert.strictEqual(currentDir(win), '/home/u');
  assert.deepStrictEqual(toldPicks(posted), {}, 'the daemon is told so');
  assert.strictEqual(submitPrompt(win, posted, 'nine').workDir, '/home/u');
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
  assert.strictEqual(submitPrompt(win, posted, 'go').workDir, '/home/u/chosen');
});

// The page with media/searchSelect.js, as chat.html loads it.  A list
// follows its select through a MutationObserver, whose records a
// browser delivers once the code that changed the select has returned:
// `await flushMicrotasks()` is that moment here.  The case is async: it
// runs in the chain at the end of the file, after the synchronous ones.
const DROP_DOWN_CASE =
  'the folder drop-down is its button, the select is never shown: the button reads the folder in use and says where the next task runs, a press opens the list of the folders and asks the daemon for them again, a pick in the list is the chat\u2019s, and the button is locked with the select while the chat is in a project, the open list closing with the lock';
async function dropDownCase() {
  const {win, posted} = openPage({lists: true});
  send(win, {type: 'machines', machines: MACHINES, checkedAt: 1});
  send(win, {type: 'projects', projects: [PAPER, SITE], chatProjects: {}});
  await flushMicrotasks();
  const tabId = win._testApi.getActiveTabId();
  const select = byId(win, 'chat-workdir');
  const button = stripButton(win, 'chat-workdir');
  const LRM = '\u200e';
  const LOCKED =
    'This chat runs in the default working directory of its project';
  const open = () => button.getAttribute('aria-expanded') === 'true';
  const entries = () =>
    Array.from(
      win.document.querySelectorAll('#chat-workdir-list > .search-select-item'),
    );
  /** What the drop-down shows of itself: its lock, its folder, its tooltip. */
  const shows = () => [
    select.disabled,
    button.disabled,
    currentDir(win),
    button.title,
  ];

  assert.ok(select.hidden, 'the select is never shown');
  assert.strictEqual(select.title, '', 'the tooltip is the button\u2019s');
  assert.strictEqual(
    button.textContent,
    'Working directory: ' + LRM + '/home/u' + LRM,
    'the button names the drop-down, then the folder in use',
  );
  assert.strictEqual(stripLabel(win, 'chat-workdir'), LRM + '/home/u' + LRM);
  assert.deepStrictEqual(shows(), [
    false,
    false,
    '/home/u',
    'The next task runs in /home/u',
  ]);

  // A press opens the list: an entry for every folder, the one in use
  // marked as such, and the daemon is asked for the folders again.
  posted.length = 0;
  click(win, button);
  assert.ok(open(), 'the list is open');
  assert.deepStrictEqual(
    posted.map(m => m.type),
    ['getConfig'],
  );
  assert.deepStrictEqual(
    entries().map(e => [e.textContent, e.getAttribute('aria-selected')]),
    [
      [LRM + '/home/u' + LRM, 'true'],
      [LRM + '/work/other' + LRM, 'false'],
      [LRM + '/work/third' + LRM, 'false'],
      [LRM + 'Choose ...' + LRM, 'false'],
    ],
  );

  // A pick in the list is a pick in the select: the list closes, the
  // daemon checks the folder, and it is the chat's then.
  click(win, entries()[1]);
  assert.ok(!open(), 'a pick closes the list');
  assert.strictEqual(currentDir(win), '/home/u', 'not before the answer');
  answerWorkDirCheck(win, posted, '/work/other');
  await flushMicrotasks();
  assert.deepStrictEqual(shows(), [
    false,
    false,
    '/work/other',
    'The next task runs in /work/other',
  ]);
  assert.deepStrictEqual(toldPicks(posted), {[tabId]: '/work/other'});

  // "Choose ..." is something to do, no folder to search for: it stays
  // listed whatever is typed, and opens the folder dialog.
  click(win, button);
  typeInto(
    win,
    win.document.querySelector('#chat-workdir-wrap .search-select-search'),
    'third',
  );
  assert.deepStrictEqual(
    entries().map(e => e.textContent),
    [LRM + '/work/third' + LRM, LRM + 'Choose ...' + LRM],
  );
  click(win, entries()[1]);
  const dialog = byId(win, 'folder-picker');
  assert.ok(!dialog.hidden, 'the folder dialog is open');
  assert.ok(!open());
  assert.strictEqual(currentDir(win), '/work/other', '"Choose ..." is no folder');
  click(win, dialog.querySelector('.folder-picker-cancel'));
  assert.ok(dialog.hidden);

  // In a project the chat runs in its project's folder: the drop-down
  // is locked on it, the button with the select, and says why.  A
  // press opens nothing.
  pickProject(win, 'p1');
  await flushMicrotasks();
  assert.deepStrictEqual(shows(), [
    true,
    true,
    '/work/paper',
    LOCKED + ': /work/paper',
  ]);
  button.click();
  assert.ok(!open(), 'a locked drop-down opens no list');

  // Out of its project the chat picks again, in its own pick.
  pickProject(win, '');
  await flushMicrotasks();
  assert.deepStrictEqual(shows(), [
    false,
    false,
    '/work/other',
    'The next task runs in /work/other',
  ]);

  // The daemon puts the chat in a project while its list is open: the
  // list closes with the lock.
  finishTask(win, tabId, 'c1', 'one');
  click(win, button);
  assert.ok(open());
  send(win, {type: 'chatProject', chatId: 'c1', projectId: 'p2'});
  await flushMicrotasks();
  assert.ok(!open(), 'the lock closed the list');
  assert.deepStrictEqual(shows(), [true, true, '/home/u', LOCKED + ': /home/u']);
}

/**
 * Resolve once *win* shows an error notification, or after *ms* of the
 * real clock.  The watchdog is armed after the page's own timers, so a
 * page timer due earlier always fires before it: no earlier poll of
 * ours can read the deadline as passed while the page's is still due.
 */
function errorNotificationOrTimeout(win, ms) {
  return new Promise(resolve => {
    const observer = new win.MutationObserver(check);
    const watchdog = setTimeout(done, ms);
    observer.observe(win.document.body, {childList: true, subtree: true});
    function check() {
      if (errorNotifications(win).length) done();
    }
    function done() {
      clearTimeout(watchdog);
      observer.disconnect();
      resolve();
    }
  });
}

test('two chats keep their own folders across tab switches and, through the daemon, a reload; the Explorer, Task Info and the @ picker browse the folder of the chat on screen', () => {
  const before = openPage({desktop: true});
  const {win, posted} = before;
  showPane(win, 'meta-explorer-tab');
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
  assert.strictEqual(submitPrompt(win, posted, 'in one').workDir, '/work/other');
  win._testApi.switchToTab(two);
  assert.strictEqual(currentDir(win), '/work/third');
  assert.strictEqual(mentionFolder(win, posted), '/work/third');
  assert.strictEqual(submitPrompt(win, posted, 'in two').workDir, '/work/third');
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
    submitPrompt(after.win, after.posted, 'back in one').workDir,
    '/work/other',
  );
  assert.deepStrictEqual(workDirChecks(after.posted), [], 'nothing is asked');
  assert.deepStrictEqual(ofType(after.posted, 'pickWorkDir'), [], 'nor told');
});

test('a chat without a pick follows a default that changes; a chat with a pick does not', () => {
  const {win, posted} = openPage({desktop: true});
  showPane(win, 'meta-explorer-tab');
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
  assert.strictEqual(submitPrompt(win, posted, 'follow').workDir, '/work/third');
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
  assert.strictEqual(submitPrompt(win, posted, 'stay').workDir, '/work/other');
  win._testApi.switchToTab(follower);
  assert.strictEqual(currentDir(win), '/work/fourth');

  // A project's default changes: its chats without a pick follow, and
  // a chat taken out of the project is back on the default of Settings.
  win._testApi.switchToTab(inPaper);
  const moved = project('p1', 'Paper', {default_work_dir: '/work/moved'}, NOW);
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

// Audit 2026-12 (W6-5): a question parks the chat's prompt and makes the
// composer its answer box.  The check's answer still sent "the prompt
// that waited" when the box read the same: the answer being typed went
// out as the question's answer, without an Enter.
test('a question that reaches the chat while its prompt waits for the folder ends that send; the prompt another chat of the machine holds keeps waiting', () => {
  const {win, posted} = openPage();
  const box = byId(win, 'task-input');
  const tabId = win._testApi.getActiveTabId();
  pick(win, '/work/other');
  pressSend(win, 'yes');
  // The question of a run the page has not been told of: the daemon
  // announces a pending question again after every replay.
  send(win, {type: 'askUser', question: 'Approve?', tabId});
  typeInto(win, box, 'yes');
  answerWorkDirCheck(win, posted, '/work/other');
  assert.deepStrictEqual(ofType(posted, 'userAnswer'), []);
  assert.strictEqual(box.value, 'yes', 'the answer waits for its Enter');
  send(win, {type: 'askUserDone', tabId});
  assert.strictEqual(box.value, 'yes\nyes', 'the prompt is a draft again');
  assert.deepStrictEqual(ofType(posted, 'appendUserMessage'), []);
  assert.strictEqual(lastMsg(posted, 'submit'), null);

  // A registered machine has one folder, and one check, for all its
  // chats: a question of another chat there is not this chat's.
  send(win, {type: 'machines', machines: MACHINES, checkedAt: 1});
  win._testApi.createNewTab();
  const asked = win._testApi.getActiveTabId();
  pickMachine(win, 'gpu-box');
  win._testApi.createNewTab();
  const holder = win._testApi.getActiveTabId();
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
  pick(win, '/gpu/data');
  pressSend(win, 'train');
  // The question brings its chat on screen; the user comes back.
  send(win, {type: 'askUser', question: 'Approve?', tabId: asked});
  win._testApi.switchToTab(holder);
  const check = workDirChecks(posted).pop();
  send(win, {
    type: 'dirListing',
    token: check.token,
    machine: 'gpu-box',
    path: '/gpu/data',
    entries: [],
  });
  // The prompt goes out once gpu-box works in the folder (W4-1).
  send(win, {
    type: 'machineWorkDirs',
    machine: 'gpu-box',
    workDir: '/gpu/data',
    recentWorkDirs: [{path: '/gpu/data', ts: NOW}],
    set: true,
    token: lastMsg(posted, 'setWorkDir').token,
  });
  assert.strictEqual(lastMsg(posted, 'submit').prompt, 'train');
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

// Audit 2026-12-13 (W4-2): a prompt that waits for a folder check was
// tied to its tab's id and its text alone: it went out wherever its
// chat was headed when the check was answered.
test('a prompt that waits for a folder check goes out where it was sent, or stays in the box: a chat headed for another machine, or in a project, by the time the check is answered keeps it', () => {
  const {win, posted} = openPage();
  send(win, {type: 'machines', machines: MACHINES, checkedAt: 1});
  send(win, {type: 'projects', projects: [PAPER, SITE], chatProjects: {}});
  const box = byId(win, 'task-input');

  // Another surface moves the machine of the new chats (the daemon's
  // `machineChanged`), which this chat, a new one, follows.
  pick(win, '/work/other');
  pressSend(win, 'write it');
  send(win, {type: 'machineChanged', machine: 'gpu-box'});
  send(win, {
    type: 'machineWorkDirs',
    machine: 'gpu-box',
    workDir: '/gpu/ws',
    recentWorkDirs: [{path: '/gpu/ws', ts: NOW}],
  });
  answerWorkDirCheck(win, posted, '/work/other');
  assert.strictEqual(
    lastMsg(posted, 'submit'),
    null,
    'BUG - the prompt went to a machine it was not sent to',
  );
  assert.strictEqual(box.value, 'write it');
  send(win, {type: 'machineChanged', machine: ''});
  assert.deepStrictEqual(stripShows(win), ['', '/work/other']);

  // The chat joins a project while its prompt waits: the folder that
  // was picked is not the chat's, and the prompt was not sent there.
  pick(win, '/work/third');
  click(win, byId(win, 'send-btn'));
  pickProject(win, 'p1');
  answerWorkDirCheck(win, posted, '/work/third');
  assert.strictEqual(
    lastMsg(posted, 'submit'),
    null,
    'BUG - the prompt went to a project it was not sent in',
  );
  assert.strictEqual(box.value, 'write it');
  assert.strictEqual(currentDir(win), '/work/paper');
});

// Audit 2026-12-13 (W4-6): the folder check of a chat outlived the
// chat's tab: its answer recorded a pick for the closed tab with the
// daemon, and without an answer it was given up aloud.
test('a chat that is closed takes its folder check with it: the answer records no pick for its tab, and an answer that does not come is not missed', () => {
  const {win, posted} = openPage();
  const timers = recordTimers(win, 10000);
  const {api, first, second} = twoTabs(win);
  sendTabsState(win, [{tabId: first}, {tabId: second}]);

  // Closed in another window: the daemon lists the tab no more.
  pick(win, '/work/other');
  sendTabsState(win, [{tabId: first}]);
  assert.strictEqual(api.getActiveTabId(), first);
  answerWorkDirCheck(win, posted, '/work/other');
  assert.strictEqual(
    lastMsg(posted, 'pickWorkDir'),
    null,
    'BUG - a folder was picked for a tab that is closed',
  );

  // The same, and the daemon does not answer the check.
  api.createNewTab();
  sendTabsState(win, [{tabId: first}, {tabId: api.getActiveTabId()}]);
  pick(win, '/work/third');
  sendTabsState(win, [{tabId: first}]);
  assert.strictEqual(api.getActiveTabId(), first);
  // A check of the chat that is left runs out with it, as a control:
  // the ten seconds do pass for both, and only that one is told.
  pick(win, '/work/other');
  fireTimers(timers);
  assert.deepStrictEqual(
    errorNotifications(win).map(t => /'(\/work\/\w+)'/.exec(t)[1]),
    ['/work/other'],
    'BUG - the check of a closed chat was given up aloud',
  );
});

test('a tab that comes to show another chat is on that chat\u2019s defaults once the daemon, which keeps the picks with the tabs, lists it without the pick', () => {
  const {win, posted} = openPage();
  const tabId = win._testApi.getActiveTabId();
  pickFolder(win, posted, '/work/other');
  const told = lastMsg(posted, 'pickWorkDir');
  assert.strictEqual(submitPrompt(win, posted, 'mine').workDir, '/work/other');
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
  assert.strictEqual(submitPrompt(win, posted, 'next').workDir, '/home/u');
});

test('a chat of a registered machine runs on that machine, in the folder the strip shows for it: a pick there is that machine\u2019s, and the submit names the machine and that folder as the machine\u2019s; in a project of the machine that has a folder of its own the chat runs in that folder, the strip locked on it', () => {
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
  const check = workDirChecks(posted).pop();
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
  // Back on this machine the chat is in the folder picked for it here.
  pickMachine(win, '');
  assert.deepStrictEqual(stripShows(win), ['', '/work/other']);
  assert.deepStrictEqual(toldPicks(posted), {[tabId]: '/work/other'});
  // gpu-box has adopted its pick: the strip shows that folder there.
  pickMachine(win, 'gpu-box');
  send(win, {
    type: 'machineWorkDirs',
    machine: 'gpu-box',
    workDir: '/gpu/data',
    recentWorkDirs: [{path: '/gpu/data', ts: NOW}],
    set: true,
    token: lastMsg(posted, 'setWorkDir').token,
  });
  assert.deepStrictEqual(stripShows(win), ['gpu-box', '/gpu/data']);
  const sent = submitPrompt(win, posted, 'train');
  // `workDir` would be a path of this machine: the folder on gpu-box
  // goes as `machineWorkDir`, which the daemon forwards as the task's.
  assert.deepStrictEqual(
    [sent.machine, sent.machineWorkDir, 'workDir' in sent],
    ['gpu-box', '/gpu/data', false],
  );
  finishTask(win, tabId, 'c9', 'train');

  // Another surface puts the chat in Training, a project of gpu-box
  // that has a folder of its own: gpu-box's daemon starts the chat's
  // tasks there whatever a submit names.  The strip is locked on that
  // folder, which nobody selected on gpu-box, and the submit names it.
  sendGpuProjects(win, '/gpu/train', 'g1');
  assert.deepStrictEqual(stripShows(win), ['gpu-box', '/gpu/train']);
  assert.deepStrictEqual(optionLabels(win), [
    '/gpu/train',
    '/gpu/data',
    'Choose ...',
  ]);
  assert.ok(byId(win, 'chat-workdir').disabled);
  assert.strictEqual(
    stripButton(win, 'chat-workdir').title,
    'This chat runs in the default working directory of its project: /gpu/train on gpu-box',
  );
  const more = submitPrompt(win, posted, 'more');
  assert.strictEqual(more.machineWorkDir, '/gpu/train');
  finishTask(win, tabId, 'c9', 'more');
  // It is locked as well on a project's folder that is the one gpu-box
  // is in: a pick would move gpu-box's folder, not the chat's.
  sendGpuProjects(win, '/gpu/data', 'g1');
  assert.deepStrictEqual(optionLabels(win), ['/gpu/data', 'Choose ...']);
  assert.ok(byId(win, 'chat-workdir').disabled);
  // In Eval, which has no folder, the chat runs in gpu-box's own again,
  // which is the user's to change.
  sendGpuProjects(win, '/gpu/train', 'g2');
  assert.deepStrictEqual(stripShows(win), ['gpu-box', '/gpu/data']);
  assert.ok(!byId(win, 'chat-workdir').disabled);
  const last = submitPrompt(win, posted, 'eval');
  assert.strictEqual(last.machineWorkDir, '/gpu/data');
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
  // Then a chat of gpu-box, in a project there that has a folder.
  win._testApi.createNewTab();
  const three = win._testApi.getActiveTabId();
  send(win, {type: 'machines', machines: MACHINES, checkedAt: 1});
  send(win, {type: 'tabMachine', tabId: three, machine: 'gpu-box'});
  send(win, {type: 'machineWorkDirs', machine: 'gpu-box', workDir: '/gpu/ws'});
  sendGpuProjects(win, '/gpu/train', '');
  pickProject(win, 'g1');
  send(win, {type: 'tool_call', name: 'Read', path: 'src/c.py', tabId: three});
  click(win, byId(win, 'terminal-btn'));
  await settle();

  assert.deepStrictEqual(
    ofType(posted, 'terminalOpen').map(m => m.workDir),
    ['/home/u', '/work/other', '/gpu/train'],
  );
  assert.deepStrictEqual(
    ofType(posted, 'checkPaths').map(m => `${m.paths.join()} in ${m.workDir}`),
    [
      'src/a.py in /home/u',
      'src/b.py in /work/other',
      'src/c.py in /gpu/train',
    ],
  );
})
  .then(() => test(DROP_DOWN_CASE, dropDownCase))
  // Review of W4-6 (W4-R3): the closed chat's check once more on the
  // page's own clock, no timer fired by hand.  The check of the chat
  // that is left, started after it, is the control: once its ten
  // seconds have passed and it is given up aloud, the closed chat's
  // have passed too, unmissed.
  .then(() =>
    test('the ten seconds of a closed chat\u2019s folder check pass unnoticed on the real clock', async () => {
      const {win} = openPage();
      const {api, first, second} = twoTabs(win);
      sendTabsState(win, [{tabId: first}, {tabId: second}]);
      pick(win, '/work/third');
      sendTabsState(win, [{tabId: first}]);
      assert.strictEqual(api.getActiveTabId(), first);
      pick(win, '/work/other');
      await errorNotificationOrTimeout(win, 15000);
      assert.deepStrictEqual(
        errorNotifications(win).map(t => /'(\/work\/\w+)'/.exec(t)[1]),
        ['/work/other'],
      );
    }),
  )
  .then(() => report('chatFolderRule'));
