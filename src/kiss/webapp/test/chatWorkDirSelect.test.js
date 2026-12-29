// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// End-to-end (JSDOM) tests for the working directory drop-down of the
// top strip ("machine > directory" along the top of the window): it
// lists the directory the next task runs in (selected), every other
// directory selected so far (configData.recent_work_dirs, most recent
// first) and a final "Choose ..." entry that opens a folder picker.
//
// A chat of this machine that is in no project runs in its own pick,
// else in the daemon's default (config.json work_dir, the Settings
// sheet's "Default working directory"); a pick changes the folder of
// the chat on screen and of no other.  A chat in a project runs in its
// project's default folder, on which its drop-down is locked.  A listed
// directory is checked through the daemon's listDir ('workdir:<n>'
// token), becomes the chat's folder and is told to the daemon as the
// tab's (pickWorkDir, which keeps it with the tab and among the
// folders on offer; never setWorkDir or saveConfig: no default is
// written from the strip); "Choose ..." opens the in-page folder
// browser.  `submit`
// carries the chat's folder as workDir, a running task never blocks a
// pick (it keeps the folder it started in), a refusal is an error
// notification, and the daemon's workDirChanged broadcast (a default
// saved in Settings, here or in another browser) moves the chats that
// follow the default.  chatFolderRule.test.js covers the rule itself.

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
  LRM,
  optionLabels,
  currentDir,
  pick,
  errorNotifications,
  rootRows,
  answerListing,
  answerWorkDirCheck,
  pickProject,
  submitPrompt,
} = require('./workdir_helpers');
const {
  click,
  loadMainCss,
  tabIds: openTabIds,
  pickMachine,
  stripButton,
} = require('./simplify2_harness');
const {MACHINES} = require('./settings_helpers');
const {showPane, key} = require('./ui_antipattern_harness');
const {installTokenisedCss} = require('./designTokens');

const NOW = Date.now() / 1000;
const RECENTS = [
  {path: '/home/u/older', ts: NOW - 3 * 3600},
  {path: '/home/u/newest', ts: NOW - 30},
  {path: '/home/u/middle', ts: NOW - 2 * 86400},
];

/** The folders the Explorer asked the daemon to list, in order. */
function explorerLists(posted) {
  return msgs(posted, 'listDir')
    .filter(m => !String(m.token).startsWith('workdir:'))
    .map(m => m.path);
}

/** The top-level folders of the Explorer's tree on screen. */
function explorerShows(win) {
  return rootRows(win).map(r => r.dataset.explorerPath);
}

/** Whether the Explorer's tree is kept out of reach, awaiting a folder. */
function explorerHeld(win) {
  const tree = byId(win, 'explorer-tree');
  return tree.hasAttribute('inert') && tree.classList.contains('is-held');
}

// A pick is the page's own (the daemon only records it among the
// recent folders), so nothing can refuse it once its listing came: the
// drop-down shows it at once.  The Explorer asks for the picked folder
// ahead and keeps the tree it shows, out of reach, until that folder
// answers, so a user who picks the earlier folder back meanwhile finds
// it still on screen: the tree is put back in reach as it is and
// nothing is listed again.  (A default folder the daemon refuses is
// the Settings sheet's: settingsWorkDirField.test.js.)
function testPickTakenBackBeforeTheExplorerMoved() {
  const {win, posted} = makePage({desktop: true});
  send(win, {
    type: 'configData',
    config: {work_dir: '/work/ws', recent_work_dirs: RECENTS},
  });
  showPane(win, 'meta-explorer-tab');
  assert.deepStrictEqual(explorerLists(posted), ['/work/ws'], 'precondition');
  assert.deepStrictEqual(explorerShows(win), ['/work/ws'], 'precondition');
  assert.ok(!explorerHeld(win), 'precondition');
  pick(win, '/home/u/middle');
  const check = msgs(posted, 'listDir').find(m =>
    String(m.token).startsWith('workdir:'),
  );
  send(win, {
    type: 'dirListing',
    token: check.token,
    path: '/home/u/middle',
    entries: [],
  });
  assert.strictEqual(msgs(posted, 'setWorkDir').length, 0);
  assert.strictEqual(msgs(posted, 'pickWorkDir').length, 1);
  assert.strictEqual(currentDir(win), '/home/u/middle', 'adopted at once');
  assert.deepStrictEqual(explorerLists(posted), ['/work/ws', '/home/u/middle']);
  assert.deepStrictEqual(
    explorerShows(win),
    ['/work/ws'],
    'the tree on screen is kept until the picked folder answers',
  );
  assert.ok(explorerHeld(win), 'the kept tree is out of reach meanwhile');

  // The user picks the default folder back before the picked one
  // answered: the chat follows its default again.
  pick(win, '/work/ws');
  answerWorkDirCheck(win, posted, '/work/ws');
  assert.strictEqual(currentDir(win), '/work/ws', 'the pick is taken back');
  assert.deepStrictEqual(
    explorerShows(win),
    ['/work/ws'],
    'the Explorer browses the default directory again',
  );
  assert.ok(!explorerHeld(win), 'the tree is back in reach');
  assert.deepStrictEqual(
    explorerLists(posted),
    ['/work/ws', '/home/u/middle'],
    'the tree never left the directory: nothing is listed again',
  );
  // The abandoned folder answers late: its listing is nobody's.
  const ahead = msgs(posted, 'listDir').filter(
    m => m.path === '/home/u/middle' && !String(m.token).startsWith('workdir:'),
  );
  assert.strictEqual(ahead.length, 1);
  send(win, {
    type: 'dirListing',
    token: ahead[0].token,
    path: '/home/u/middle',
    root: '/home/u/middle',
    entries: [],
  });
  assert.deepStrictEqual(
    explorerShows(win),
    ['/work/ws'],
    'the late listing of the abandoned folder does not take the tree over',
  );
  assert.ok(!explorerHeld(win));
  assert.deepStrictEqual(explorerLists(posted), ['/work/ws', '/home/u/middle']);
  const sub = submitPrompt(win, posted, 'list the files');
  assert.strictEqual(
    sub.workDir,
    '/work/ws',
    'the next task runs in the folder the strip shows',
  );

  // The daemon's next configuration, naming the same default and the
  // folders recorded meanwhile, changes nothing for the chat.
  pick(win, '/home/u/newest');
  answerWorkDirCheck(win, posted, '/home/u/newest');
  send(win, {
    type: 'configData',
    config: {
      work_dir: '/work/ws',
      recent_work_dirs: [{path: '/home/u/newest', ts: NOW}].concat(RECENTS),
    },
  });
  assert.strictEqual(currentDir(win), '/home/u/newest');
}

// The same change of mind when the picked folder answered first: the
// Explorer had moved to it, so the pick back keeps that tree, out of
// reach, while the default directory is asked again, and shows the
// directory once it answers.
function testPickTakenBackAfterTheExplorerMoved() {
  const {win, posted} = makePage({desktop: true});
  send(win, {
    type: 'configData',
    config: {work_dir: '/work/ws', recent_work_dirs: RECENTS},
  });
  showPane(win, 'meta-explorer-tab');
  pick(win, '/home/u/middle');
  answerWorkDirCheck(win, posted, '/home/u/middle');
  assert.strictEqual(msgs(posted, 'pickWorkDir').length, 1);
  assert.deepStrictEqual(explorerShows(win), ['/work/ws'], 'kept meanwhile');
  answerListing(win, posted, '/home/u/middle', '', []);
  assert.deepStrictEqual(
    explorerShows(win),
    ['/home/u/middle'],
    'the Explorer moved to the picked folder when it answered',
  );
  assert.ok(!explorerHeld(win), 'the rebuilt tree is in reach');

  // The user picks the default folder back.
  pick(win, '/work/ws');
  answerWorkDirCheck(win, posted, '/work/ws');
  assert.strictEqual(currentDir(win), '/work/ws', 'the pick is taken back');
  assert.deepStrictEqual(
    explorerLists(posted),
    ['/work/ws', '/home/u/middle', '/work/ws'],
    'the default directory is asked again',
  );
  assert.deepStrictEqual(
    explorerShows(win),
    ['/home/u/middle'],
    'kept until the default directory answers',
  );
  assert.ok(explorerHeld(win), 'the left folder is out of reach meanwhile');
  answerListing(win, posted, '/work/ws', '', []);
  assert.deepStrictEqual(
    explorerShows(win),
    ['/work/ws'],
    'the Explorer browses the default directory again',
  );
  assert.ok(!explorerHeld(win), 'the tree is back in reach');
  assert.deepStrictEqual(
    explorerLists(posted),
    ['/work/ws', '/home/u/middle', '/work/ws'],
    'nothing else is listed',
  );
}

/** Bring a background chat on screen the way the Chats panel's pick does. */
function switchToChat(win, tabId) {
  assert.ok(openTabIds(win).includes(tabId), 'tab ' + tabId + ' is open');
  win._testApi.switchToTab(tabId);
}

// ---------------------------------------------------------------------------

function testStripShowsMachineThenDirectory() {
  const {win} = makePage();
  loadMainCss(win);
  const strip = byId(win, 'top-strip');
  const sep = byId(win, 'top-strip-sep');
  assert.strictEqual(
    Array.from(strip.children, el => el.id).join(','),
    'top-strip-icon,chat-machine-wrap,top-strip-sep,chat-workdir-wrap,chat-project-sep,chat-project-wrap,meta-apps-btn',
    'the app\'s icon, machine, ">", directory -- in that order -- then the project, and the Apps icon of a collapsed side panel',
  );
  // The Apps icon is no part of the line: it takes no room in the
  // strip while the side panel is on screen (paneLayout.test.js
  // covers the collapsed panel).
  assert.strictEqual(
    win.getComputedStyle(byId(win, 'meta-apps-btn')).display,
    'none',
  );
  // The strip is the first thing in the window, over everything else
  // the app shows.  The slot of the Stop of a phone's folded composer,
  // which follows the composer, takes no room in the flow (it is off
  // here, and floats over the transcript on a phone).
  assert.strictEqual(strip.parentElement, byId(win, 'app'));
  assert.strictEqual(strip.previousElementSibling, null);
  const stopSlot = byId(win, 'drawer-stop-slot');
  assert.strictEqual(win.getComputedStyle(stopSlot).display, 'none');
  assert.strictEqual(stopSlot.previousElementSibling, byId(win, 'input-area'));
  // The project's drop-down is off the row while no project exists
  // (projectsPage.test.js covers it).
  for (const id of ['chat-project-sep', 'chat-project-wrap']) {
    assert.strictEqual(win.getComputedStyle(byId(win, id)).display, 'none', id);
  }
  assert.strictEqual(sep.textContent, '>');
  // Each drop-down is a .strip-select span: the button, which shows
  // the selected entry in its label after a name that only a screen
  // reader says, then the select, which holds the entries and is
  // never shown.  The button's ::after is the down chevron that
  // follows the label (a bordered square turned 45deg).
  ['chat-machine', 'chat-workdir'].forEach(id => {
    const wrap = byId(win, id + '-wrap');
    assert.ok(wrap.classList.contains('strip-select'), id + ' wrapped');
    assert.deepStrictEqual(
      Array.from(wrap.children, el => el.id || el.className),
      ['strip-select-btn', id],
    );
    assert.deepStrictEqual(
      Array.from(stripButton(win, id).children, el => el.className),
      ['kiss-sr-only', 'strip-select-label'],
    );
  });
  // That a click on the chevron presses the button is measured in a
  // real browser: test_pane_layout.py, _assert_chevrons_follow_the_names.
  for (const id of ['chat-machine', 'chat-workdir']) {
    const select = byId(win, id);
    assert.ok(select.hidden, id + ': the select is never shown');
    assert.strictEqual(
      win.getComputedStyle(select).display,
      'none',
      id + ': the select takes no room and no focus',
    );
    const style = win.getComputedStyle(stripButton(win, id));
    assert.strictEqual(style.display, 'flex', id + ': the button is shown');
    assert.strictEqual(style.cursor, 'pointer', id + ': the button opens');
    assert.strictEqual(style.borderTopWidth, '0px', id + ': plain text');
  }
  // A remote pick colours the name and its chevron green (red once
  // the daemon reports the machine down); an empty machine list hides
  // the span, chevron included.
  const machine = byId(win, 'chat-machine');
  const wrapStyle = () => win.getComputedStyle(byId(win, 'chat-machine-wrap'));
  assert.strictEqual(machine.options.length, 0);
  assert.strictEqual(wrapStyle().display, 'none', 'no machines: no span');
  machine.appendChild(win.document.createElement('option'));
  assert.notStrictEqual(wrapStyle().display, 'none');
  machine.classList.add('remote');
  assert.strictEqual(wrapStyle().color, 'var(--status-ok)');
  machine.classList.add('down');
  assert.strictEqual(wrapStyle().color, 'var(--status-fail)');
  machine.classList.remove('remote', 'down');
  machine.textContent = '';
  // Nothing known yet: no machine name, no ">", the placeholder
  // selected and "Choose ..." a pick away.
  assert.strictEqual(byId(win, 'chat-machine').options.length, 0);
  assert.ok(sep.hidden, 'no machine name yet: no ">"');
  assert.deepStrictEqual(optionLabels(win), [
    'No working directory',
    'Choose ...',
  ]);
  assert.strictEqual(currentDir(win), '');
  assert.ok(byId(win, 'chat-workdir-none').selected);
  assert.ok(
    byId(win, 'chat-workdir-none').disabled,
    'the placeholder is no pick',
  );

  // The directory alone, still without the ">".
  send(win, {type: 'configData', config: {work_dir: '/work/ws'}});
  assert.ok(sep.hidden, 'no machine name yet: no ">"');
  assert.deepStrictEqual(optionLabels(win), ['/work/ws', 'Choose ...']);
  assert.strictEqual(currentDir(win), '/work/ws');
  assert.strictEqual(
    stripButton(win, 'chat-workdir').title,
    'The next task runs in /work/ws',
  );

  // The machine name joins it, separated by the ">".
  send(win, {
    type: 'configData',
    machine: 'box',
    config: {work_dir: '/work/ws'},
  });
  assert.strictEqual(byId(win, 'chat-machine').value, '');
  assert.strictEqual(byId(win, 'chat-machine').options[0].textContent, 'box');
  assert.ok(!sep.hidden, 'both known: "box > /work/ws"');
}

function testMachineAloneOffersChoose() {
  const {win} = makePage();
  send(win, {type: 'configData', machine: 'box', config: {}});
  assert.ok(
    !byId(win, 'top-strip-sep').hidden,
    '"box: No working directory"',
  );
  assert.deepStrictEqual(optionLabels(win), [
    'No working directory',
    'Choose ...',
  ]);
  assert.strictEqual(currentDir(win), '');
  assert.strictEqual(
    stripButton(win, 'chat-workdir').title,
    'Choose the working directory the next task runs in',
  );
  // With nothing known "Choose ..." is still a different entry from
  // the selected one, so picking it fires change and opens the picker.
  pick(win, CHOOSE);
  assert.ok(!byId(win, 'folder-picker').hidden, 'the folder browser opens');
  assert.ok(byId(win, 'chat-workdir-none').selected, 'the placeholder is back');
}

function testRecentsListNewestFirstAfterTheCurrentOne() {
  const {win} = makePage();
  send(win, {type: 'configData', config: {recent_work_dirs: RECENTS}});
  assert.deepStrictEqual(optionLabels(win), [
    'No working directory',
    '/home/u/newest',
    '/home/u/older',
    '/home/u/middle',
    'Choose ...',
  ]);
  assert.strictEqual(currentDir(win), '', 'no global directory yet');
  assert.ok(byId(win, 'chat-workdir-none').selected);

  // The current directory is always listed, first when the daemon's
  // list does not carry it, selected when it does.
  send(win, {
    type: 'configData',
    config: {work_dir: '/work/ws', recent_work_dirs: RECENTS},
  });
  assert.deepStrictEqual(optionLabels(win), [
    '/work/ws',
    '/home/u/newest',
    '/home/u/older',
    '/home/u/middle',
    'Choose ...',
  ]);
  assert.strictEqual(currentDir(win), '/work/ws');
  send(win, {
    type: 'configData',
    config: {work_dir: '/home/u/older/', recent_work_dirs: RECENTS},
  });
  assert.deepStrictEqual(optionLabels(win), [
    '/home/u/newest',
    '/home/u/older',
    '/home/u/middle',
    'Choose ...',
  ]);
  assert.strictEqual(currentDir(win), '/home/u/older');

  // A later configData (another surface selected a folder) repaints
  // the list; junk rows are dropped.
  send(win, {
    type: 'configData',
    config: {
      work_dir: '/home/u/brand-new',
      recent_work_dirs: [
        {path: '/home/u/brand-new', ts: NOW},
        {path: '', ts: NOW},
        {path: '/home/u/no-ts'},
        'junk',
        RECENTS[1],
      ],
    },
  });
  assert.deepStrictEqual(optionLabels(win), [
    '/home/u/brand-new',
    '/home/u/newest',
    'Choose ...',
  ]);

  // A configData without the list leaves the rows alone.
  send(win, {type: 'configData', config: {work_dir: '/home/u/brand-new'}});
  assert.deepStrictEqual(optionLabels(win), [
    '/home/u/brand-new',
    '/home/u/newest',
    'Choose ...',
  ]);
}

function testRemotePickIsCheckedThenAdopted() {
  const {win, posted} = makePage();
  send(win, {
    type: 'configData',
    config: {work_dir: '/work/ws', recent_work_dirs: RECENTS},
  });
  pick(win, '/home/u/older');
  let listDirs = msgs(posted, 'listDir');
  assert.strictEqual(listDirs.length, 1, 'the pick asks the daemon to list it');
  assert.strictEqual(listDirs[0].path, '/home/u/older');
  assert.strictEqual(listDirs[0].workDir, '/home/u/older');
  assert.strictEqual(listDirs[0].token, 'workdir:1');
  assert.strictEqual(
    currentDir(win),
    '/work/ws',
    'the drop-down springs back until the daemon answers',
  );

  // A stale token (some other listing) is ignored.
  send(win, {type: 'dirListing', token: 'workdir:0', error: 'nope'});
  assert.deepStrictEqual(errorNotifications(win), []);

  // Not a folder: an error notification, nothing is sent.
  send(win, {
    type: 'dirListing',
    token: 'workdir:1',
    error: 'Not a directory: /home/u/older',
  });
  assert.deepStrictEqual(
    errorNotifications(win).map(t =>
      t.includes('Not a directory: /home/u/older'),
    ),
    [true],
  );
  assert.strictEqual(msgs(posted, 'pickWorkDir').length, 0);
  assert.strictEqual(currentDir(win), '/work/ws');

  // Second try: the daemon lists it (with its canonical spelling), so
  // it becomes the folder of this chat, which the daemon is told to
  // keep with the chat's tab (pickWorkDir, answered by its token) --
  // neither its default (setWorkDir) nor the settings file is written
  // from here.
  pick(win, '/home/u/middle');
  listDirs = msgs(posted, 'listDir');
  assert.strictEqual(listDirs.length, 2);
  assert.strictEqual(listDirs[1].token, 'workdir:2');
  send(win, {
    type: 'dirListing',
    token: 'workdir:2',
    path: '/home/u/middle',
    entries: [],
  });
  // api.js spreads the fields before `type`, hence the key order.
  const told = msgs(posted, 'pickWorkDir');
  assertJsonEqual(told, [
    {
      tabId: win._testApi.getActiveTabId(),
      workDir: '/home/u/middle',
      isDefault: false,
      ack: told[0].ack,
      type: 'pickWorkDir',
    },
  ]);
  assert.ok(told[0].ack, 'the daemon answers the pick by its token');
  assert.strictEqual(msgs(posted, 'setWorkDir').length, 0);
  assert.strictEqual(msgs(posted, 'saveConfig').length, 0);
  assert.strictEqual(currentDir(win), '/home/u/middle');

  // The chat re-scopes at once and its next task names the folder.
  const sub = submitPrompt(win, posted, 'list the files');
  assert.strictEqual(sub.workDir, '/home/u/middle');

  // The reply to a superseded pick is ignored; the latest one's adopts.
  pick(win, '/home/u/older');
  pick(win, '/home/u/newest');
  listDirs = msgs(posted, 'listDir');
  assert.strictEqual(listDirs.length, 4);
  send(win, {
    type: 'dirListing',
    token: listDirs[2].token,
    path: '/home/u/older',
  });
  assert.strictEqual(msgs(posted, 'pickWorkDir').length, 1);
  assert.strictEqual(currentDir(win), '/home/u/middle');
  send(win, {
    type: 'dirListing',
    token: listDirs[3].token,
    path: '/home/u/newest',
  });
  assert.strictEqual(msgs(posted, 'pickWorkDir').length, 2);
  assert.strictEqual(currentDir(win), '/home/u/newest');
  // A listing that names no folder is of the folder asked for.
  pick(win, '/home/u/older');
  listDirs = msgs(posted, 'listDir');
  send(win, {type: 'dirListing', token: listDirs[4].token, entries: []});
  assert.strictEqual(currentDir(win), '/home/u/older');
  assert.strictEqual(msgs(posted, 'pickWorkDir')[2].workDir, '/home/u/older');
  assert.strictEqual(msgs(posted, 'setWorkDir').length, 0);
}

// 2026-11-04 W3 F2: a recorded directory is picked as it is named, a
// trailing space included: the pick is a path, not free-form input.
function testPickedDirectoryKeepsItsTrailingSpace() {
  const {win, posted} = makePage();
  send(win, {
    type: 'configData',
    config: {
      work_dir: '/work/ws',
      recent_work_dirs: [
        {path: '/home/u/project', ts: NOW - 30},
        {path: '/home/u/project ', ts: NOW - 60},
      ],
    },
  });
  pick(win, '/home/u/project ');
  const listDirs = msgs(posted, 'listDir');
  assert.strictEqual(listDirs.length, 1);
  assert.strictEqual(listDirs[0].path, '/home/u/project ', 'checked as named');
  send(win, {
    type: 'dirListing',
    token: listDirs[0].token,
    path: '/home/u/project ',
    root: '/home/u/project ',
    entries: [],
  });
  const recorded = msgs(posted, 'pickWorkDir');
  assert.strictEqual(recorded.length, 1);
  assert.strictEqual(
    recorded[0].workDir,
    '/home/u/project ',
    'adopted as named',
  );
  assert.strictEqual(currentDir(win), '/home/u/project ');
  assert.strictEqual(
    submitPrompt(win, posted, 'go').workDir,
    '/home/u/project ',
    'and named so to the daemon',
  );
}

function testRemoteRootIsRefused() {
  const {win, posted} = makePage();
  send(win, {
    type: 'configData',
    config: {
      recent_work_dirs: [
        {path: '/', ts: NOW},
        {path: '/tmp/..', ts: NOW - 1},
      ],
    },
  });
  // A file-system root is refused before asking the daemon.
  pick(win, '/');
  assert.strictEqual(msgs(posted, 'listDir').length, 0);
  assert.ok(/root/.test(errorNotifications(win).join(' ')));

  // "/tmp/.." passes the lexical root check; the daemon's canonical
  // spelling of it is "/", which must not be adopted.
  pick(win, '/tmp/..');
  const check = msgs(posted, 'listDir').pop();
  assert.strictEqual(check.path, '/tmp/..');
  send(win, {type: 'dirListing', token: check.token, path: '/', entries: []});
  assert.strictEqual(msgs(posted, 'saveConfig').length, 0);
  assert.strictEqual(msgs(posted, 'setWorkDir').length, 0);
  assert.strictEqual(errorNotifications(win).length, 2);
  assert.strictEqual(currentDir(win), '');
}

function testTwoRefusalsInOneMillisecondAreTwoToasts() {
  // Both refusals raise an error toast without an id of its own.  Two
  // of them within one millisecond (the clock is frozen so the second
  // pick cannot land in the next one) must be two toasts, not one toast
  // rewritten.
  const {win, posted} = makePage();
  const now = win.Date.now();
  win.Date.now = () => now;
  send(win, {
    type: 'configData',
    config: {
      recent_work_dirs: [
        {path: '/', ts: NOW},
        {path: '/tmp/..', ts: NOW - 1},
      ],
    },
  });
  pick(win, '/tmp/..');
  const check = msgs(posted, 'listDir').pop();
  send(win, {type: 'dirListing', token: check.token, path: '/', entries: []});
  pick(win, '/');
  const toasts = Array.from(
    win.document.querySelectorAll('.kiss-notification-error'),
    el => el.dataset.notificationId,
  );
  assert.strictEqual(toasts.length, 2);
  assert.notStrictEqual(toasts[0], toasts[1]);
}

function testRemoteChooseOpensThePicker() {
  const {win, posted} = makePage();
  send(win, {type: 'configData', config: {work_dir: '/work/ws'}});
  assert.strictEqual(win.document.getElementById('folder-picker'), null);
  const button = stripButton(win, 'chat-workdir');
  pick(win, CHOOSE);
  assert.strictEqual(
    currentDir(win),
    '/work/ws',
    '"Choose ..." is never the shown value',
  );
  const picker = byId(win, 'folder-picker');
  assert.ok(!picker.hidden, 'the folder browser opens');
  assert.strictEqual(
    picker.querySelector('#folder-picker-title').textContent,
    'Open Folder as Working Directory',
  );
  // It opens in the flow of the page, at the top of the chat right
  // under the rows of tabs: a region named by its title, with nothing
  // modal about it.
  const host = byId(win, 'chat-panels');
  assert.deepStrictEqual(
    [
      picker.getAttribute('role'),
      picker.getAttribute('aria-labelledby'),
      picker.parentNode,
      picker.previousElementSibling,
      host.previousElementSibling,
    ],
    ['region', 'folder-picker-title', host, null, byId(win, 'pane-resizer')],
  );
  assert.strictEqual(win.document.querySelector('[aria-modal]'), null);
  // The page beside it stays in use: a press outside it leaves it open
  // and so does an Escape outside it; an Escape in it closes it and
  // hands the keyboard to the drop-down's button, which a pick need
  // not have left it on.
  for (const type of ['pointerdown', 'mousedown', 'click'])
    byId(win, 'output').dispatchEvent(
      new win.MouseEvent(type, {bubbles: true}),
    );
  assert.ok(key(win, win.document.body, 'Escape'), 'nothing takes the key');
  assert.ok(!picker.hidden, 'still open');
  const pathBox = picker.querySelector('.folder-picker-input');
  pathBox.focus();
  assert.strictEqual(key(win, pathBox, 'Escape'), false, 'the Escape is taken');
  assert.ok(picker.hidden, 'closed');
  assert.strictEqual(win.document.activeElement, button);
  pick(win, CHOOSE);
  assert.ok(!picker.hidden, 'and opens again');
  // The browser lists through the daemon.
  const listing = msgs(posted, 'listDir').pop();
  assert.ok(/^picker:/.test(listing.token));

  // A pick made in the browser closes it and is the directory shown.
  send(win, {
    type: 'dirListing',
    token: listing.token,
    path: listing.path,
    entries: [{name: 'app', isDir: true}],
  });
  click(win, picker.querySelector('.folder-picker-item'));
  click(win, picker.querySelector('.folder-picker-select'));
  assert.ok(picker.hidden, 'the folder browser closes on a pick');
  const recorded = msgs(posted, 'pickWorkDir');
  assert.strictEqual(recorded.length, 1);
  assert.ok(/\/app$/.test(recorded[0].workDir));
  assert.strictEqual(msgs(posted, 'setWorkDir').length, 0);
  assert.strictEqual(msgs(posted, 'saveConfig').length, 0);
  assert.ok(/\/app$/.test(currentDir(win)));
  // The picked folder is the newest of the recorded ones; the default,
  // which nobody selected here, stays a pick away in front of them.
  assert.deepStrictEqual(optionLabels(win), [
    '/work/ws',
    currentDir(win),
    'Choose ...',
  ]);
}

function testRemotePickerChoiceSupersedesAPendingCheck() {
  // A listed directory is picked and the daemon is slow to list it;
  // meanwhile "Choose ..." picks another folder in the browser.  The
  // late reply to the first pick belongs to a superseded request and
  // must not undo the newer choice.
  const {win, posted} = makePage();
  send(win, {
    type: 'configData',
    config: {work_dir: '/work/ws', recent_work_dirs: RECENTS},
  });
  pick(win, '/home/u/older');
  const held = msgs(posted, 'listDir').pop();
  assert.strictEqual(held.token, 'workdir:1');

  pick(win, CHOOSE);
  const picker = byId(win, 'folder-picker');
  const listing = msgs(posted, 'listDir').pop();
  send(win, {
    type: 'dirListing',
    token: listing.token,
    path: listing.path,
    entries: [{name: 'new-choice', isDir: true}],
  });
  click(win, picker.querySelector('.folder-picker-item'));
  click(win, picker.querySelector('.folder-picker-select'));
  assert.ok(picker.hidden);
  assert.ok(/\/new-choice$/.test(currentDir(win)));
  assert.strictEqual(msgs(posted, 'pickWorkDir').length, 1);

  send(win, {type: 'dirListing', token: held.token, path: '/home/u/older'});
  assert.strictEqual(
    msgs(posted, 'pickWorkDir').length,
    1,
    'the superseded reply adopts nothing',
  );
  assert.ok(/\/new-choice$/.test(currentDir(win)), 'the newer choice stays');
}

/** Open "Choose ...", type *dir* into its path box and press "Select
 *  Folder": the dialog asks the daemon to list *dir* first. */
function selectTypedFolder(win, posted, dir) {
  pick(win, CHOOSE);
  const picker = byId(win, 'folder-picker');
  const opened = msgs(posted, 'listDir').pop();
  send(win, {type: 'dirListing', token: opened.token, path: opened.path});
  picker.querySelector('.folder-picker-input').value = dir;
  click(win, picker.querySelector('.folder-picker-select'));
  const listing = msgs(posted, 'listDir').pop();
  assert.strictEqual(listing.path, dir);
  assert.ok(/^picker:/.test(listing.token));
  return listing;
}

function testTypedSelectIsTheChatsFolderCheck() {
  // A "Select Folder" of a typed path waits for the daemon to list it,
  // as a drop-down pick does: a prompt sent meanwhile waits for the
  // folder instead of starting in the one being left, and a newer
  // drop-down pick for the chat supersedes it in either reply order.
  const {win, posted} = makePage();
  send(win, {
    type: 'configData',
    config: {work_dir: '/work/ws', recent_work_dirs: RECENTS},
  });
  const picker = () => byId(win, 'folder-picker');
  let listing = selectTypedFolder(win, posted, '/typed');
  byId(win, 'task-input').value = 'list the files';
  click(win, byId(win, 'send-btn'));
  assert.strictEqual(msgs(posted, 'submit').length, 0, 'the prompt waits');
  send(win, {type: 'dirListing', token: listing.token, path: '/typed'});
  assert.ok(picker().hidden);
  assert.strictEqual(currentDir(win), '/typed');
  assert.deepStrictEqual(
    msgs(posted, 'submit').map(m => m.workDir),
    ['/typed'],
    'the prompt goes out in the folder picked',
  );

  // Closed before its listing came, the Select takes nothing and the
  // prompt stays in the box.
  listing = selectTypedFolder(win, posted, '/closed');
  byId(win, 'task-input').value = 'again';
  click(win, byId(win, 'send-btn'));
  click(win, picker().querySelector('.folder-picker-cancel'));
  send(win, {type: 'dirListing', token: listing.token, path: '/closed'});
  assert.strictEqual(msgs(posted, 'submit').length, 1);
  assert.strictEqual(byId(win, 'task-input').value, 'again');
  assert.strictEqual(currentDir(win), '/typed');

  // A drop-down pick made while the Select waits is the newer gesture,
  // whether its reply comes first or last.
  for (const dropDownFirst of [false, true]) {
    const picks = msgs(posted, 'pickWorkDir').length;
    const dir = dropDownFirst ? '/home/u/middle' : '/home/u/newest';
    listing = selectTypedFolder(win, posted, '/stale');
    pick(win, dir);
    if (dropDownFirst) answerWorkDirCheck(win, posted, dir);
    send(win, {type: 'dirListing', token: listing.token, path: '/stale'});
    if (!dropDownFirst) answerWorkDirCheck(win, posted, dir);
    assert.deepStrictEqual(
      msgs(posted, 'pickWorkDir')
        .slice(picks)
        .map(m => m.workDir),
      [dir],
      'the older Select takes nothing',
    );
    assert.strictEqual(currentDir(win), dir);
    closeFolderPickerIfOpen(win);
  }
}

/** Press Cancel on the folder picker when it is open. */
function closeFolderPickerIfOpen(win) {
  const picker = byId(win, 'folder-picker');
  if (picker && !picker.hidden)
    click(win, picker.querySelector('.folder-picker-cancel'));
}

/** Pick *dir* through the daemon round trip (drop-down -> listDir ->
 *  dirListing -> the chat's folder, told to the daemon as the tab's
 *  with pickWorkDir). */
function pickViaDaemon(win, posted, dir) {
  const asked = msgs(posted, 'listDir').length;
  pick(win, dir);
  const checks = msgs(posted, 'listDir');
  assert.strictEqual(checks.length, asked + 1);
  assert.strictEqual(checks[asked].path, dir);
  send(win, {
    type: 'dirListing',
    token: checks[asked].token,
    path: dir,
    entries: [],
  });
  const recorded = msgs(posted, 'pickWorkDir');
  const last = recorded[recorded.length - 1];
  assertJsonEqual(last, {
    tabId: win._testApi.getActiveTabId(),
    workDir: dir,
    isDefault: false,
    ack: last.ack,
    type: 'pickWorkDir',
  });
  assert.strictEqual(currentDir(win), dir, 'the verified pick is shown');
}

function testPickIsTheChatsOwn() {
  const {win, posted} = makePage();

  // The daemon's default directory arrives untouched in configData.
  send(win, {
    type: 'configData',
    config: {
      work_dir: '/work/ws',
      recent_work_dirs: RECENTS.concat([
        {path: '/elsewhere/repo', ts: NOW - 5},
        {path: '/elsewhere/other', ts: NOW - 6},
      ]),
    },
  });
  assert.strictEqual(
    currentDir(win),
    '/work/ws',
    'the drop-down names the directory the next task would run in',
  );
  const firstTab = win._testApi.getActiveTabId();

  // The daemon listed the picked folder: it is this chat's folder
  // now.  Neither the daemon's default (setWorkDir) nor the settings
  // file is written.
  pickViaDaemon(win, posted, '/elsewhere/repo');
  assert.strictEqual(msgs(posted, 'saveConfig').length, 0);
  assert.strictEqual(msgs(posted, 'setWorkDir').length, 0);

  // The chat's next task names its folder.  No workspace scope
  // travels with it.
  let sub = submitPrompt(win, posted, 'list the files');
  assert.strictEqual(sub.tabId, firstTab);
  assert.strictEqual(sub.workDir, '/elsewhere/repo');
  assert.strictEqual(sub.tabScopeWorkDir, undefined);

  // Another chat is on the default still: the pick was the first
  // chat's alone.
  win._testApi.createNewTab();
  const secondTab = win._testApi.getActiveTabId();
  assert.notStrictEqual(secondTab, firstTab);
  assert.deepStrictEqual(openTabIds(win).sort(), [firstTab, secondTab].sort());
  assert.strictEqual(currentDir(win), '/work/ws');
  sub = submitPrompt(win, posted, 'third');
  assert.strictEqual(sub.tabId, secondTab);
  assert.strictEqual(sub.workDir, '/work/ws');

  // A running task does not block a pick: it keeps the folder it
  // started in, the next task runs in the new one.
  send(win, {type: 'status', running: true, tabId: secondTab});
  assert.ok(!byId(win, 'chat-workdir').disabled, 'a running chat can pick');
  pick(win, '/elsewhere/other');
  const checks = msgs(posted, 'listDir');
  assert.strictEqual(checks[checks.length - 1].path, '/elsewhere/other');
  assert.deepStrictEqual(errorNotifications(win), [], 'no refusal');
  pick(win, CHOOSE);
  assert.ok(
    !byId(win, 'folder-picker').hidden,
    'the browser opens while running',
  );
  click(win, byId(win, 'folder-picker').querySelector('.folder-picker-close'));
  send(win, {
    type: 'dirListing',
    token: checks[checks.length - 1].token,
    path: '/elsewhere/other',
    entries: [],
  });
  assert.strictEqual(
    currentDir(win),
    '/elsewhere/other',
    'lands while running',
  );
  send(win, {type: 'status', running: false, tabId: secondTab});
  assert.strictEqual(currentDir(win), '/elsewhere/other');
  switchToChat(win, firstTab);
  assert.strictEqual(win._testApi.getActiveTabId(), firstTab);
  assert.strictEqual(
    currentDir(win),
    '/elsewhere/repo',
    'the first chat kept its own folder',
  );
  switchToChat(win, secondTab);
  assert.strictEqual(currentDir(win), '/elsewhere/other');
  assert.strictEqual(
    msgs(posted, 'setWorkDir').length,
    0,
    'no pick ever changed the default',
  );
}

// A chat in a project runs in its project's default folder, whatever
// is picked in the strip: on this machine its drop-down is locked on
// that folder and its button says why (the tooltip is the button's:
// the select is never shown).
function testProjectChatIsLockedOnItsProjectsFolder() {
  const {win, posted} = makePage();
  const select = byId(win, 'chat-workdir');
  const button = stripButton(win, 'chat-workdir');
  const LOCKED =
    'This chat runs in the default working directory of its project';
  const projects = [
    {id: 'p1', name: 'Paper', settings: {default_work_dir: '/work/paper'}},
    {id: 'p2', name: 'Site', settings: {}},
  ].map(p => Object.assign({description: '', isPinned: false}, p));
  send(win, {type: 'machines', machines: MACHINES, checkedAt: 1});
  send(win, {type: 'projects', projects, chatProjects: {}});

  // A project that leaves the folder to Settings, before the daemon
  // has named one, then with it.
  pickProject(win, 'p2');
  assert.deepStrictEqual(
    [select.disabled, currentDir(win), button.title, select.title],
    [true, '', LOCKED, ''],
  );
  send(win, {
    type: 'configData',
    config: {work_dir: '/work/ws', recent_work_dirs: RECENTS},
  });
  assert.deepStrictEqual(
    [select.disabled, currentDir(win), button.title],
    [true, '/work/ws', LOCKED + ': /work/ws'],
  );

  // Out of the project the drop-down is the chat's to pick in.  A pick
  // whose folder the daemon lists only after the chat joined a project
  // is dropped: the chat is in the project's own folder.
  pickProject(win, '');
  assert.deepStrictEqual(
    [select.disabled, button.title],
    [false, 'The next task runs in /work/ws'],
  );
  pick(win, '/home/u/middle');
  pickProject(win, 'p1');
  answerWorkDirCheck(win, posted, '/home/u/middle');
  assert.deepStrictEqual(
    [select.disabled, currentDir(win), button.title],
    [true, '/work/paper', LOCKED + ': /work/paper'],
  );
  assert.deepStrictEqual(msgs(posted, 'pickWorkDir'), []);

  // The project's folder is a path of this machine: bound to a
  // registered machine, the chat picks among that machine's folders.
  pickMachine(win, 'gpu-box');
  send(win, {
    type: 'machineWorkDirs',
    machine: 'gpu-box',
    workDir: '/gpu/ws',
    recentWorkDirs: [{path: '/gpu/ws', ts: NOW}],
  });
  assert.deepStrictEqual(
    [select.disabled, currentDir(win), button.title],
    [false, '/gpu/ws', 'The next task runs in /gpu/ws on gpu-box'],
  );
  pickMachine(win, '');
  assert.deepStrictEqual(
    [select.disabled, currentDir(win)],
    [true, '/work/paper'],
  );

  // Out of its project the chat follows the default of Settings: the
  // dropped pick left nothing behind.
  pickProject(win, '');
  assert.deepStrictEqual(
    [select.disabled, currentDir(win), button.title],
    [false, '/work/ws', 'The next task runs in /work/ws'],
  );
}

function testDefaultDirWinsOverReplayedTaskDir() {
  const {win, posted} = makePage();
  send(win, {type: 'configData', config: {work_dir: '/work/ws'}});
  const tabA = win._testApi.getActiveTabId();

  // A replay of the chat's previous task (its own work dir in `extra`)
  // reaches the tab: the default directory still wins for the next run.
  send(win, {
    type: 'task_events',
    tabId: tabA,
    chat_id: 'chat-a',
    task_id: 41,
    task: 'the earlier task',
    events: [],
    extra: JSON.stringify({work_dir: '/old/task/dir', startTs: 1, endTs: 2}),
  });
  assert.strictEqual(currentDir(win), '/work/ws');
  let sub = submitPrompt(win, posted, 'run it');
  assert.strictEqual(sub.workDir, '/work/ws');

  // Only while the daemon reports no default directory does the
  // drop-down fall back to the tab's last task directory.
  send(win, {type: 'status', running: false, tabId: tabA});
  send(win, {type: 'configData', config: {}});
  assert.strictEqual(
    currentDir(win),
    '/old/task/dir',
    'without a default directory the tab shows its last task directory',
  );
  // A root as the default is no directory to run in either.
  send(win, {type: 'configData', config: {work_dir: '/'}});
  assert.strictEqual(
    currentDir(win),
    '/old/task/dir',
    'a root-valued default directory falls back the same way',
  );
  // A fresh tab has no last task: nothing is current.
  win._testApi.createNewTab();
  assert.strictEqual(currentDir(win), '');
  switchToChat(win, tabA);
  assert.strictEqual(currentDir(win), '/old/task/dir');

  // A default saved in another browser arrives as the daemon's
  // broadcast and moves the chats that follow the default here too.
  send(win, {type: 'workDirChanged', workDir: '/picked/elsewhere'});
  assert.strictEqual(currentDir(win), '/picked/elsewhere');
  sub = submitPrompt(win, posted, 'once more');
  assert.strictEqual(sub.workDir, '/picked/elsewhere');
  assert.strictEqual(msgs(posted, 'setWorkDir').length, 0);
  assert.strictEqual(msgs(posted, 'pickWorkDir').length, 0);
  assert.strictEqual(msgs(posted, 'saveConfig').length, 0);
}

function testRemoteWorkDirChangedRescopes() {
  const {win, posted} = makePage();
  // configData is not echoed back as setWorkDir.
  send(win, {type: 'configData', config: {work_dir: '/work/ws'}});
  assert.strictEqual(msgs(posted, 'setWorkDir').length, 0, 'no echo');
  assert.strictEqual(currentDir(win), '/work/ws');
  pick(win, CHOOSE);
  const picker = byId(win, 'folder-picker');
  assert.ok(!picker.hidden);

  // Another browser saved a default folder: the daemon's broadcast
  // re-scopes this client -- the drop-down of a chat that follows the
  // default shows it (the folder browser this user is in staying open
  // is audit1020_workdir_picker's).  Nothing is echoed back to the
  // daemon (no setWorkDir loop, no saveConfig).
  send(win, {type: 'workDirChanged', workDir: '/picked/elsewhere'});
  assert.strictEqual(currentDir(win), '/picked/elsewhere');
  assert.strictEqual(msgs(posted, 'setWorkDir').length, 0);
  assert.strictEqual(msgs(posted, 'saveConfig').length, 0);

  // The same value again, or a non-string, changes nothing.
  send(win, {type: 'workDirChanged', workDir: '/picked/elsewhere'});
  send(win, {type: 'workDirChanged', workDir: 42});
  assert.ok(!picker.hidden, 'an unchanged value leaves the browser alone');
  assert.strictEqual(currentDir(win), '/picked/elsewhere');
  click(win, picker.querySelector('.folder-picker-close'));
  assert.ok(picker.hidden);
  const sub = submitPrompt(win, posted, 'go');
  assert.strictEqual(sub.workDir, '/picked/elsewhere');
}

function testConfigDataRepaintsTheDropDown() {
  // A configData that carries a new work_dir (a reconnect, a settings
  // save) repaints the drop-down, exactly like the workDirChanged
  // broadcast does; the task-info panel's Workdir item follows too.
  const {win} = makePage();
  send(win, {type: 'configData', config: {work_dir: '/old'}});
  assert.strictEqual(currentDir(win), '/old');
  send(win, {type: 'configData', config: {work_dir: '/new'}});
  assert.strictEqual(currentDir(win), '/new');
  assert.strictEqual(byId(win, 'meta-workdir').textContent, '/new');
  // One that changes nothing leaves the options as they are: the list
  // that mirrors them is not repainted under a press on an entry.
  const select = byId(win, 'chat-workdir');
  const options = Array.from(select.options);
  send(win, {type: 'configData', config: {work_dir: '/new'}});
  assert.strictEqual(select.options.length, options.length);
  options.forEach((option, i) =>
    assert.strictEqual(select.options[i], option, 'option ' + i + ' is kept'),
  );
}

function testLongPathLosesItsBeginning() {
  // A path too long for the strip loses its beginning, not its last
  // folder, on a phone and on a wide window alike (the strip gives a
  // path the same room at every width): the label of the button, which
  // shows the selected entry, is laid out right to left (the ellipsis
  // lands on the left) and stays against the left edge, and every
  // shown label is fenced by left-to-right marks so "/" and "..." keep
  // their places.  The option values and texts stay the bare paths.
  const dir = '/home/u/projects/some/deeply/nested/repo-name';
  const shownLabel = (win, id) =>
    stripButton(win, id).querySelector('.strip-select-label');
  const layout = (win, id) => {
    const style = win.getComputedStyle(shownLabel(win, id));
    return [style.direction, style.textAlign, style.textOverflow];
  };
  const phone = makePage().win;
  installTokenisedCss(phone, 'main.css', {applyMedia: /\(width < 900px\)/});
  const desktop = makePage().win;
  installTokenisedCss(desktop, 'main.css');
  for (const win of [phone, desktop]) {
    send(win, {type: 'configData', config: {work_dir: dir}});
    const select = byId(win, 'chat-workdir');
    assert.deepStrictEqual(layout(win, 'chat-workdir'), [
      'rtl',
      'left',
      'ellipsis',
    ]);
    assert.strictEqual(
      shownLabel(win, 'chat-workdir').textContent,
      LRM + dir + LRM,
    );
    assert.notStrictEqual(
      layout(win, 'chat-machine')[0],
      'rtl',
      'a long machine name still loses its end',
    );
    assert.strictEqual(layout(win, 'chat-machine')[2], 'ellipsis');
    assert.deepStrictEqual(
      Array.from(select.options, o => o.label),
      [LRM + dir + LRM, LRM + 'Choose ...' + LRM],
    );
    assert.deepStrictEqual(optionLabels(win), [dir, 'Choose ...']);
    assert.strictEqual(currentDir(win), dir);
  }
}

function testOrphanedFileTabBrowsesTheGlobalDir() {
  // A file tab remembers the folder of the chat it was opened from so
  // the views keep browsing it after that chat closes -- but only as a
  // fallback: once the daemon reports a global directory, the Explorer
  // and Source Control views of the orphaned file tab browse THAT.
  const {win, posted} = makePage({desktop: true});
  send(win, {type: 'configData', config: {work_dir: '/old'}});
  const owner = win._testApi.getActiveTabId();
  send(win, {
    type: 'fileContent',
    path: '/old/a.txt',
    name: 'a.txt',
    content: 'x',
    tabId: owner,
  });
  // The split layout lists content tabs on the content pane's own row.
  const fileTab = win.document.querySelector(
    '#content-tab-list .chat-tab.content-tab',
  );
  assert.ok(fileTab, 'the file opened as a content tab');
  click(win, fileTab);
  // The chat closes on another surface: the registry drops its tab.
  send(win, {type: 'tabs_state', tabs: [{tabId: owner, chatId: 'chat-1'}]});
  send(win, {type: 'tabs_state', tabs: []});
  assert.ok(!openTabIds(win).includes(owner), 'the owning chat is closed');
  // The Explorer and Source Control apps follow the new workspace on
  // their own: the app on show at once, the other one, only marked
  // stale meanwhile, when it is opened.
  showPane(win, 'meta-scm-tab');
  const before = msgs(posted, 'listDir').length;
  send(win, {type: 'workDirChanged', workDir: '/new'});
  assert.strictEqual(
    msgs(posted, 'listDir').length,
    before,
    'an Explorer that is not on show is only marked stale',
  );
  const status = msgs(posted, 'gitStatus').pop();
  assert.strictEqual(status.workDir, '/new');
  showPane(win, 'meta-explorer-tab');
  const listing = msgs(posted, 'listDir').pop();
  assert.strictEqual(listing.path, '/new');
  assert.strictEqual(listing.workDir, '/new');
}

/**
 * Whether the strip shows its line (the machine, the folder, the
 * project): main.css hides its parts until the body is
 * `settings-known`.
 */
function stripShown(win) {
  return win.document.body.classList.contains('settings-known');
}

// The daemon's list of its projects, which it sends before its
// settings: it has none.
const NO_PROJECTS = {type: 'projects', projects: [], chatProjects: {}};

function testFirstMessageThatNamesTheFolderShowsIt() {
  // Told its projects alone, the strip shows nothing, and a snapshot
  // whose tabs have no folder names none.  (What a page that is told
  // nothing shows after two seconds is test_chat_smoothness.py's.)
  const tabs = makePage().win;
  const tabId = tabs._testApi.getActiveTabId();
  send(tabs, NO_PROJECTS);
  send(tabs, {type: 'tabs_state', tabs: [{tabId, chatId: 'chat-1'}]});
  assert.ok(!stripShown(tabs));
  // The folder of the chat's tab: shown, in place of "No working
  // directory".
  send(tabs, {
    type: 'tabs_state',
    tabs: [{tabId, chatId: 'chat-1', workDir: '/tab/dir'}],
  });
  assert.deepStrictEqual(
    [stripShown(tabs), currentDir(tabs)],
    [true, '/tab/dir'],
  );

  // The daemon's default folder.
  const changed = makePage().win;
  send(changed, NO_PROJECTS);
  send(changed, {type: 'workDirChanged', workDir: '/default/dir'});
  assert.deepStrictEqual(
    [stripShown(changed), currentDir(changed)],
    [true, '/default/dir'],
  );

  // A folder told before the projects waits for them: the line is in
  // the middle of the strip, where a project that came later would
  // move it.
  const early = makePage().win;
  send(early, {type: 'workDirChanged', workDir: '/default/dir'});
  assert.ok(!stripShown(early));
  send(early, NO_PROJECTS);
  assert.deepStrictEqual(
    [stripShown(early), currentDir(early)],
    [true, '/default/dir'],
  );

  // The daemon's settings, whether or not they name a folder.
  const settings = makePage().win;
  send(settings, NO_PROJECTS);
  send(settings, {type: 'configData', config: {}});
  assert.deepStrictEqual(
    [stripShown(settings), currentDir(settings)],
    [true, ''],
  );

  // The folder of the machine the chat runs on, and of no other.
  const remote = makePage().win;
  const reply = {
    type: 'machineWorkDirs',
    machine: 'gpu-box',
    workDir: '/gpu/ws',
    recentWorkDirs: [{path: '/gpu/ws', ts: NOW}],
  };
  send(remote, NO_PROJECTS);
  send(remote, {type: 'machines', machines: MACHINES, checkedAt: 1});
  send(remote, reply);
  assert.ok(!stripShown(remote));
  pickMachine(remote, 'gpu-box');
  send(remote, reply);
  assert.deepStrictEqual(
    [stripShown(remote), currentDir(remote)],
    [true, '/gpu/ws'],
  );
}

const tests = [
  ['strip: machine, ">", directory', testStripShowsMachineThenDirectory],
  ['strip: nothing known offers "Choose ..."', testMachineAloneOffersChoose],
  [
    'the strip shows its line once the page is told the folder of the chat and the projects',
    testFirstMessageThatNamesTheFolderShowsIt,
  ],
  [
    'recents newest first after the current one',
    testRecentsListNewestFirstAfterTheCurrentOne,
  ],
  [
    'a pick is checked by the daemon, then is the folder of its chat',
    testRemotePickIsCheckedThenAdopted,
  ],
  ['a root is refused', testRemoteRootIsRefused],
  ['"Choose ..." opens the in-page browser', testRemoteChooseOpensThePicker],
  [
    'a browser choice supersedes a pending check',
    testRemotePickerChoiceSupersedesAPendingCheck,
  ],
  [
    'a pick is the folder of its chat alone; the other chats keep the default',
    testPickIsTheChatsOwn,
  ],
  [
    'the drop-down of a chat in a project is locked on the project’s default folder, its own or else the one of Settings, and says so; a pick whose folder is listed after the chat joined the project is dropped; bound to a registered machine or out of its project the chat picks again',
    testProjectChatIsLockedOnItsProjectsFolder,
  ],
  [
    'the default directory wins over a replayed task directory',
    testDefaultDirWinsOverReplayedTaskDir,
  ],
  [
    'workDirChanged from the daemon re-scopes the client',
    testRemoteWorkDirChangedRescopes,
  ],
  ['configData repaints the drop-down', testConfigDataRepaintsTheDropDown],
  [
    'a long path loses its beginning, on a phone and on a wide window',
    testLongPathLosesItsBeginning,
  ],
  [
    'an orphaned file tab browses the global directory',
    testOrphanedFileTabBrowsesTheGlobalDir,
  ],
  [
    'a typed Select Folder holds a prompt sent meanwhile and yields to a newer drop-down pick',
    testTypedSelectIsTheChatsFolderCheck,
  ],
  [
    'two refusals in one millisecond are two toasts',
    testTwoRefusalsInOneMillisecondAreTwoToasts,
  ],
  [
    'a picked directory keeps its trailing space',
    testPickedDirectoryKeepsItsTrailingSpace,
  ],
  [
    'a pick taken back before its folder answered leaves the Explorer’s tree as it is',
    testPickTakenBackBeforeTheExplorerMoved,
  ],
  [
    'a pick taken back after the Explorer moved to it brings the default folder’s tree back',
    testPickTakenBackAfterTheExplorerMoved,
  ],
];

runTests(tests);
