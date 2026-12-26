// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

'use strict';

// End-to-end (jsdom) tests of the composer's Save button
// (#input-save-btn) and of the "Save Prompt" dialog it opens (the
// `promptsave-coverage` regions of media/main.js): the folder dialog in
// its 'save' mode, which names a file, has the daemon create it
// (fsAction newFile, which refuses a name that is taken) and then write
// the composer's text into it (saveFile).  The dialog is a panel in the
// flow of the page, right above the composer, which the Save button
// folds again; the page beside it stays in use.  The real main.js runs
// over a recording transport.  The daemon's answers are played as
// tests/server/test_save_file_command.py pins them on a live daemon
// (TestSavePromptCommands).
//
// One arm of the changed code is outside the fences because no caller
// reaches it: the `'workdir'` of openFolderPicker's
// `FOLDER_PICKER_LABELS.has(mode) ? mode : 'workdir'` (every caller
// passes a mode the map has).

const assert = require('assert');
const {
  makePage: makeChatPage,
  send,
  byId,
  typeInto,
  ofType,
  plain,
  sleep,
  loadMainCss,
  readyTabId,
  stubRaf,
  fakeMatchMedia,
  twoTabs,
  clickTab,
  sendTabsState,
} = require('./simplify2_harness');
const {
  WD,
  makeRunner,
  forbidNativeDialogs,
  click,
  key,
  IME_FORMS,
  toast,
  openExplorer,
} = require('./ui_antipattern_harness');
const {
  answerListing,
  answerWorkDirCheck,
  pick,
  CHOOSE,
} = require('./workdir_helpers');

const PROMPT = 'Fix the flaky test\n  then run the suite ';
const BOX = 'gpu-box';
const MACHINES = [
  {name: 'laptop', local: true, status: 'reachable'},
  {name: BOX, label: 'gpu.lab', status: 'reachable'},
];
// The daemon's refusals, as it words them.
const TAKEN = {
  error: 'A file or folder prompt.md already exists',
  exists: true,
};
const READ_ONLY =
  "newFile failed: [Errno 13] Permission denied: '/elsewhere/prompt.md'";
const DISK_FULL = `Failed to save ${WD}/prompt.md: [Errno 28] No space left on device`;
const CHANGED = 'prompt.md changed on disk since it was opened';
// The version the daemon gives a file that holds nothing (the SHA-256
// of no bytes; tests/server/test_save_file_command.py pins it): the
// file a save created, before its prompt is written.
const EMPTY_FILE =
  'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855';

// The runner closes a test's pages when it has ended.
const windows = [];
const pageErrors = [];
const {test, report} = makeRunner({windows});

/**
 * A chat page whose chat runs in WD, with *text* in the composer: the
 * desktop's, or with *wide* false a phone's, where a file takes the
 * chat's place.
 */
function makePage(text, wide = true) {
  const page = makeChatPage({
    bodyClass: 'remote-chat',
    sourceUrl: 'promptsave-main.js',
    beforeScripts(w) {
      stubRaf(w);
      fakeMatchMedia(w, wide);
      forbidNativeDialogs(w);
      w.addEventListener('error', e => pageErrors.push(e.message));
    },
  });
  windows.push(page.win);
  send(page.win, {type: 'configData', config: {work_dir: WD}});
  typeInto(page.win, byId(page.win, 'task-input'), text);
  return page;
}

/** The part `.folder-picker-<name>` of the folder dialog of *win*. */
function part(win, name) {
  return byId(win, 'folder-picker').querySelector('.folder-picker-' + name);
}

/** Click the dialog's button `.folder-picker-<name>`. */
function press(win, name) {
  click(win, part(win, name));
}

/** Click the composer's Save button and answer the dialog's listing of WD. */
function openDialog({win, posted}) {
  click(win, byId(win, 'input-save-btn'));
  answerListing(win, posted, WD, '', [{name: 'notes', isDir: true}]);
}

/** A page whose "Save Prompt" dialog is open on WD for the text PROMPT. */
function saveDialog() {
  const page = makePage(PROMPT);
  openDialog(page);
  return page;
}

/**
 * What the dialog of *win* shows: whether it is open, its note, and the
 * question of its Replace row ('' while that row is hidden).
 */
function shows(win) {
  const asks = !part(win, 'replace').hidden;
  const question = asks ? part(win, 'replace-text').textContent : '';
  const open = !byId(win, 'folder-picker').hidden;
  return [open, part(win, 'note').textContent, question];
}

/** The dialog's listing requests the page has sent, in order. */
function listings(posted) {
  return ofType(posted, 'listDir').filter(m => /^picker:/.test(m.token));
}

/** The file commands (fsAction, saveFile) the page has sent, in order. */
function fileCommands(posted) {
  return plain(posted.filter(m => /^(fsAction|saveFile)$/.test(m.type)));
}

/**
 * The daemon's answer to the newest fsAction: the file is created, or
 * with *refusal* (`{error, exists?}`) it is not.  Returns the command.
 */
function answerCreate({win, posted}, refusal) {
  const cmd = ofType(posted, 'fsAction').pop();
  const made = {path: cmd.path + '/' + cmd.name, ok: true};
  const {tabId, token, workDir, action, path} = cmd;
  const reply = {type: 'fsResult', workDir, tabId, token, action, path};
  send(win, Object.assign(reply, refusal || made));
  return plain(cmd);
}

/**
 * The daemon's answer to the newest saveFile: the text is written, or
 * with *error* it is not -- with *conflict* because the file is not
 * the version the command names.  Returns the command.
 */
function answerWrite({win, posted}, error, conflict) {
  const cmd = ofType(posted, 'saveFile').pop();
  const {tabId, token, path} = cmd;
  const reply = {type: 'fileSaved', ok: !error, path, tabId, token};
  if (error) Object.assign(reply, {error}, conflict ? {conflict} : {});
  send(win, reply);
  return plain(cmd);
}

async function main() {
  await test('the Save button shows while the box has text and opens "Save Prompt" on the chat\'s folder, with prompt.md named and its stem selected', async () => {
    const {win, posted} = makePage('');
    loadMainCss(win);
    const shown = el => win.getComputedStyle(el).display !== 'none';
    const dialog = () => win.document.getElementById('folder-picker');
    const focused = () => win.document.activeElement;
    const inp = byId(win, 'task-input');
    const saveBtn = byId(win, 'input-save-btn');
    assert.deepStrictEqual(
      [saveBtn.dataset.tooltip, saveBtn.getAttribute('aria-label')],
      ['Save this prompt to a file', 'Save prompt to a file'],
    );
    typeInto(win, inp, PROMPT);
    assert.ok(shown(saveBtn), 'shown while the box has text');
    typeInto(win, inp, '');
    assert.ok(!shown(saveBtn), 'hidden with an empty box');
    click(win, saveBtn);
    assert.strictEqual(dialog(), null, 'where its click opens nothing');

    typeInto(win, inp, PROMPT);
    saveBtn.focus();
    click(win, saveBtn);
    assert.notStrictEqual(focused(), saveBtn, 'a mouse click leaves no ring');
    const name = part(win, 'file-name');
    assert.deepStrictEqual(
      [
        byId(win, 'folder-picker-title').textContent,
        part(win, 'select').textContent,
        part(win, 'file').textContent,
        name.value,
        name.value.slice(name.selectionStart, name.selectionEnd),
      ],
      ['Save Prompt', 'Save', 'File name', 'prompt.md', 'prompt'],
    );
    assert.ok(shown(dialog()) && shown(part(win, 'file')), 'with its name row');
    assert.ok(!shown(part(win, 'replace')), 'and no question');
    // It opens in the flow of the page, the last panel above the
    // composer: a region named by its title, with nothing modal about
    // it and no backdrop, which the Save button says it shows.
    assert.deepStrictEqual(
      [
        dialog().getAttribute('role'),
        dialog().getAttribute('aria-labelledby'),
        dialog().parentNode,
        dialog().nextElementSibling,
      ],
      ['region', 'folder-picker-title', byId(win, 'composer-panels'), null],
    );
    assert.strictEqual(win.document.querySelector('[aria-modal]'), null);
    assert.ok(
      !/fixed|absolute/.test(win.getComputedStyle(dialog()).position),
      'it lies over nothing',
    );
    assert.deepStrictEqual(
      [saveBtn.getAttribute('aria-expanded'), saveBtn.getAttribute('aria-controls')],
      ['true', 'folder-picker'],
    );
    const listed = {type: 'listDir', path: WD, workDir: WD};
    assert.deepStrictEqual(plain(listings(posted)), [
      {...listed, tabId: readyTabId(posted), token: 'picker:1'},
    ]);
    await sleep(0);
    assert.strictEqual(focused(), name, 'the keyboard is in the name box');
  });

  test('for a chat bound to a registered machine the dialog is titled with its label and lists, creates and writes on that machine', () => {
    const page = makePage(PROMPT);
    const {win, posted} = page;
    send(win, {type: 'machines', machines: MACHINES, checkedAt: 1});
    send(win, {type: 'tabMachine', tabId: readyTabId(posted), machine: BOX});
    send(win, {type: 'machineWorkDirs', machine: BOX, workDir: '/srv/proj'});
    click(win, byId(win, 'input-save-btn'));
    const title = byId(win, 'folder-picker-title').textContent;
    assert.strictEqual(title, 'Save Prompt on gpu.lab');
    answerListing(win, posted, '/srv/proj', BOX, []);
    press(win, 'select');
    const create = answerCreate(page);
    const write = answerWrite(page);
    assert.deepStrictEqual(
      [create.machine, create.path, write.machine, write.path],
      [BOX, '/srv/proj', BOX, '/srv/proj/prompt.md'],
    );
    assert.strictEqual(shows(win)[0], false, 'saved, and closed');
  });

  test('Save creates the named file in the folder on screen, writes the text the composer held when its Save button was clicked, and closes with a notification', () => {
    const page = makePage(PROMPT);
    const {win, posted} = page;
    const inp = byId(win, 'task-input');
    const tabId = readyTabId(posted);
    const file = WD + '/notes/plan one.md';
    openExplorer(win, posted, []);
    openDialog(page);
    typeInto(win, inp, 'typed later');
    typeInto(win, part(win, 'file-name'), 'notes/plan one.md');
    press(win, 'select');
    assert.deepStrictEqual(fileCommands(posted), [
      {
        type: 'fsAction',
        action: 'newFile',
        path: WD,
        name: 'notes/plan one.md',
        workDir: WD,
        tabId,
        token: 'prompt:1',
      },
    ]);
    answerCreate(page);
    assert.deepStrictEqual(
      fileCommands(posted)[1],
      {
        type: 'saveFile',
        path: file,
        content: PROMPT,
        version: EMPTY_FILE,
        tabId,
        token: 'prompt:1',
      },
      'BUG - the prompt is written over whatever the new file holds by now',
    );
    assert.deepStrictEqual(shows(win), [true, '', ''], 'open until written');
    const listed = ofType(posted, 'listDir').length;
    answerWrite(page);
    const said = toast(win, 'prompt-saved').querySelector(
      '.kiss-notification-message',
    );
    assert.deepStrictEqual(
      [shows(win)[0], said.textContent, inp.value],
      [false, 'Prompt saved to ' + file, 'typed later'],
      'closed, said, and the composer keeps its text',
    );
    assert.deepStrictEqual(
      ofType(posted, 'listDir')
        .slice(listed)
        .map(m => m.path),
      [WD],
      'the Explorer lists its folder again',
    );
    // The crash-safe draft this dialog replaced is gone.
    const drafts = posted.filter(m => /InputDraft$/.test(m.type));
    assert.strictEqual(drafts.length, 0);
    assert.strictEqual(win.localStorage.getItem('kiss-saved-input'), null);
  });

  test('Enter in the name box saves; an Enter that commits an IME candidate, or another key, does not', () => {
    const {win, posted} = saveDialog();
    const name = part(win, 'file-name');
    for (const ime of IME_FORMS)
      assert.ok(key(win, name, 'Enter', ime), 'left to the input method');
    assert.ok(key(win, name, 'a'));
    assert.deepStrictEqual(fileCommands(posted), []);
    assert.strictEqual(key(win, name, 'Enter'), false, 'the Enter is taken');
    assert.strictEqual(fileCommands(posted).length, 1);
  });

  test('a folder typed in the path box is listed before the file is created in it; another refusal than a taken name is shown, and Save works again', () => {
    const page = saveDialog();
    const {win, posted} = page;
    typeInto(win, part(win, 'input'), '/elsewhere');
    press(win, 'select');
    assert.deepStrictEqual(fileCommands(posted), [], 'not before it is listed');
    answerListing(win, posted, '/elsewhere', '', []);
    const first = answerCreate(page, {error: READ_ONLY});
    assert.deepStrictEqual(
      [first.path, first.workDir, first.token],
      ['/elsewhere', '/elsewhere', 'prompt:1'],
    );
    assert.deepStrictEqual(shows(win), [true, READ_ONLY, '']);
    // A blank path box means the folder on screen.
    typeInto(win, part(win, 'input'), '  ');
    press(win, 'select');
    const second = fileCommands(posted).pop();
    assert.deepStrictEqual(
      [second.path, second.token, shows(win)[1]],
      ['/elsewhere', 'prompt:2', ''],
    );
  });

  test('a file-system root is refused as the folder of a prompt, as "Open Folder" refuses one as the working directory, which names no file', () => {
    const {win, posted} = saveDialog();
    typeInto(win, part(win, 'input'), '/');
    press(win, 'select');
    // The daemon creates no file in a root: the dialog says so itself.
    assert.deepStrictEqual(shows(win), [
      true,
      'A prompt cannot be saved in a file-system root; pick a folder.',
      '',
    ]);
    press(win, 'cancel');

    pick(win, CHOOSE);
    assert.deepStrictEqual(
      [
        byId(win, 'folder-picker-title').textContent,
        part(win, 'select').textContent,
        part(win, 'file').hidden,
      ],
      ['Open Folder as Working Directory', 'Select Folder', true],
    );
    typeInto(win, part(win, 'input'), '/');
    press(win, 'select');
    const refused = 'A file-system root cannot be the working directory; ';
    assert.strictEqual(shows(win)[1], refused + 'pick a folder.');
    assert.deepStrictEqual(fileCommands(posted), [], 'neither sends a thing');
  });

  test('a blank name and an unreachable daemon are said in the note and send nothing; after the reconnect the dialog lists its folder again and Save starts afresh', () => {
    const page = makePage(PROMPT);
    const {win, posted} = page;
    const connected = up => send(win, {type: 'daemonStatus', connected: up});
    [false, true].forEach(connected);
    assert.deepStrictEqual(listings(posted), [], 'no dialog, nothing to list');
    openDialog(page);
    typeInto(win, part(win, 'file-name'), '  ');
    press(win, 'select');
    assert.strictEqual(shows(win)[1], 'Enter the name of the file.');
    typeInto(win, part(win, 'file-name'), 'plan.md');
    press(win, 'select');
    assert.strictEqual(shows(win)[1], '');

    connected(false);
    press(win, 'select');
    assert.deepStrictEqual(
      [shows(win)[1], fileCommands(posted).length],
      ['Not connected: try again when reconnected.', 1],
    );
    connected(true);
    assert.deepStrictEqual(
      [listings(posted).length, listings(posted).pop().path, shows(win)[1]],
      [2, WD, ''],
    );
    // The answer the outage swallowed, were it to come, is nobody's.
    answerCreate(page);
    assert.strictEqual(fileCommands(posted).length, 1);
    answerListing(win, posted, WD, '', []);
    press(win, 'select');
    assert.strictEqual(fileCommands(posted).pop().token, 'prompt:2');

    press(win, 'cancel');
    [false, true].forEach(connected);
    assert.strictEqual(
      listings(posted).length,
      2,
      'a closed dialog lists none',
    );

    // A form's "Select Folder" that waits for the listing of a typed
    // folder asks for it again, the form's folder button still busy,
    // and picks the folder once it is listed.
    click(win, byId(win, 'settings-row'));
    const field = byId(win, 'cfg-default-work-dir');
    click(win, field);
    const rows = Array.from(
      win.document.querySelectorAll('#model-list .model-item'),
    );
    const choose = rows.find(row => /Choose \.\.\./.test(row.textContent));
    click(win, choose);
    typeInto(win, part(win, 'input'), '/srv/new');
    press(win, 'select');
    [false, true].forEach(connected);
    const asked = listings(posted).slice(-2);
    assert.deepStrictEqual(
      [asked.map(m => m.path), field.getAttribute('aria-busy')],
      [['/srv/new', '/srv/new'], 'true'],
    );
    answerListing(win, posted, '/srv/new', '', []);
    assert.deepStrictEqual(
      [shows(win)[0], field.dataset.value, field.hasAttribute('aria-busy')],
      [false, '/srv/new', false],
    );
  });

  test('a taken name asks before replacing, and Replace writes over that file, named as the daemon reads the name, under a new token; while an answer is awaited neither Save nor Replace sends another; a refused write is shown and Save works again', () => {
    const page = saveDialog();
    const {win, posted} = page;
    // The daemon reads a "\" in a name as "/": the file it found taken
    // is the one Replace must name.
    const file = WD + '/notes/plan.md';
    typeInto(win, part(win, 'file-name'), 'notes\\plan.md');
    press(win, 'select');
    press(win, 'select');
    assert.deepStrictEqual(
      fileCommands(posted).map(m => m.name),
      ['notes/plan.md'],
      'one creation is asked',
    );
    answerCreate(page, TAKEN);
    assert.deepStrictEqual(shows(win), [true, '', file + ' already exists.']);
    press(win, 'replace-btn');
    press(win, 'replace-btn');
    press(win, 'select');
    const write = fileCommands(posted).slice(1);
    assert.deepStrictEqual(
      write.map(m => [m.type, m.path, m.content, m.force, m.token]),
      [['saveFile', file, PROMPT, true, 'prompt:2']],
    );
    assert.deepStrictEqual(shows(win), [true, '', ''], 'the question is gone');

    answerWrite(page, DISK_FULL);
    assert.deepStrictEqual(shows(win), [true, DISK_FULL, '']);
    assert.strictEqual(toast(win, 'prompt-saved'), null);
    press(win, 'select');
    assert.strictEqual(answerCreate(page).token, 'prompt:3');
    answerWrite(page);
    assert.strictEqual(shows(win)[0], false);
    assert.ok(toast(win, 'prompt-saved'));
  });

  // Audit 2026-12-13 (W4-3): the file a save creates is empty until the
  // prompt is written into it, a round trip later.  That write was
  // forced, as Replace's is: what another editor had saved in the file
  // by then was lost, and nobody had been asked.
  test('the prompt is written into the file the save created only while that file is empty: what was saved there meanwhile stays, the dialog asks before it replaces it, and a save that went on without the dialog says how it ended', () => {
    const page = saveDialog();
    const {win, posted} = page;
    const file = WD + '/prompt.md';
    const guards = () =>
      ofType(posted, 'saveFile').map(m => [m.version, m.force, m.token]);
    press(win, 'select');
    answerCreate(page);
    answerWrite(page, CHANGED, true);
    assert.deepStrictEqual(shows(win), [true, '', file + ' already exists.']);
    press(win, 'replace-btn');
    assert.deepStrictEqual(guards(), [
      [EMPTY_FILE, undefined, 'prompt:1'],
      [undefined, true, 'prompt:2'],
    ]);
    answerWrite(page);
    assert.strictEqual(shows(win)[0], false);

    click(win, byId(win, 'input-save-btn'));
    answerListing(win, posted, WD, '', []);
    press(win, 'select');
    pick(win, CHOOSE);
    answerCreate(page);
    assert.deepStrictEqual(guards()[2], [EMPTY_FILE, undefined, 'prompt:3']);
    answerWrite(page, CHANGED, true);
    assert.strictEqual(
      toast(win, 'prompt-saved').querySelector('.kiss-notification-message')
        .textContent,
      'Prompt not saved: ' + CHANGED,
    );
  });

  // Audit 2026-12-13 (W4-5): a Save for a folder typed in the path box
  // waits for that folder's listing, and then created the file under
  // whatever the name box read by then, were it half typed.
  test('a name edited while the folder typed for a Save is being listed takes that Save back: the listing creates nothing, and the next Save creates the file as it is named then', () => {
    const {win, posted} = saveDialog();
    typeInto(win, part(win, 'input'), '/elsewhere');
    typeInto(win, part(win, 'file-name'), 'requested.md');
    press(win, 'select');
    typeInto(win, part(win, 'file-name'), 'not-yet-done');
    answerListing(win, posted, '/elsewhere', '', []);
    assert.deepStrictEqual(
      fileCommands(posted),
      [],
      'BUG - a file was created under a name that was still being typed',
    );
    typeInto(win, part(win, 'file-name'), 'done.md');
    press(win, 'select');
    assert.deepStrictEqual(
      fileCommands(posted).map(m => [m.path, m.name]),
      [['/elsewhere', 'done.md']],
    );
  });

  // Audit 2026-12-13 (W4-4): a folder picked in the chat header's
  // drop-down closed whatever the one folder dialog was open for, when
  // the daemon had listed the folder: "Save Prompt" went away, and the
  // file a save of it had created stayed empty.
  test('a folder picked in the chat header\'s drop-down leaves "Save Prompt" open beside it, and a save that is out goes on in the dialog', () => {
    const page = makePage(PROMPT);
    const {win, posted} = page;
    const recent = ['/work/other', '/work/third'].map(path => ({path, ts: 1}));
    send(win, {
      type: 'configData',
      config: {work_dir: WD, recent_work_dirs: recent},
    });
    const open = () => [
      shows(win)[0],
      byId(win, 'input-save-btn').getAttribute('aria-expanded'),
    ];
    // The folder is picked, then the dialog opens, then the daemon
    // lists the folder.
    pick(win, '/work/other');
    openDialog(page);
    answerWorkDirCheck(win, posted, '/work/other');
    assert.deepStrictEqual(
      open(),
      [true, 'true'],
      'BUG - the folder picked in the header closed "Save Prompt"',
    );
    // The folder is picked beside the open dialog, and listed while
    // the dialog's save is out.
    pick(win, '/work/third');
    press(win, 'select');
    answerWorkDirCheck(win, posted, '/work/third');
    answerCreate(page);
    assert.strictEqual(
      ofType(posted, 'saveFile').length,
      1,
      'BUG - the file the save created is left empty',
    );
    assert.deepStrictEqual(open(), [true, 'true']);
    answerWrite(page);
    assert.deepStrictEqual(open(), [false, 'false']);
    assert.ok(toast(win, 'prompt-saved'));
  });

  test('an answer under another token is not the dialog\'s, and its "New Folder" still steps into the folder it made', () => {
    const page = saveDialog();
    const {win, posted} = page;
    const drafts = WD + '/drafts';
    const answer = (type, token) =>
      send(win, {type, token, path: drafts + '/x.md', ok: true});
    press(win, 'new-btn');
    typeInto(win, part(win, 'new-name'), 'drafts');
    press(win, 'new-create');
    const {token} = ofType(posted, 'fsAction').pop();
    send(win, {type: 'fsResult', token, path: drafts, ok: true});
    answerListing(win, posted, drafts, '', []);
    press(win, 'select');
    assert.strictEqual(fileCommands(posted).pop().path, drafts);

    const others = ['prompt:0', 'picker-new:9', 'f1', ''];
    others.forEach(other => answer('fsResult', other));
    assert.deepStrictEqual(ofType(posted, 'saveFile'), [], 'none is written');
    answerCreate(page);
    others.forEach(other => answer('fileSaved', other));
    assert.strictEqual(shows(win)[0], true, 'none closes the dialog');
    assert.strictEqual(toast(win, 'prompt-saved'), null);
    answerWrite(page);
    assert.strictEqual(shows(win)[0], false);
  });

  test('Cancel, the X, Escape in the dialog and a second press of the Save button close the dialog and hand the keyboard to that button, and an answer that arrives later does nothing', () => {
    const page = makePage(PROMPT);
    const {win, posted} = page;
    const saveBtn = byId(win, 'input-save-btn');
    const closers = [
      () => press(win, 'cancel'),
      () => press(win, 'close'),
      () => key(win, part(win, 'file-name'), 'Escape'),
      () => click(win, saveBtn),
    ];
    for (const close of closers) {
      openDialog(page);
      press(win, 'select');
      part(win, 'file-name').focus();
      close();
      assert.strictEqual(shows(win)[0], false);
      assert.deepStrictEqual(
        [saveBtn.getAttribute('aria-expanded'), win.document.activeElement],
        ['false', saveBtn],
        'the button says so and has the keyboard',
      );
      answerCreate(page);
      assert.deepStrictEqual(ofType(posted, 'saveFile'), [], 'none is written');
    }
    // A dialog closed over its question opens without it, on prompt.md.
    openDialog(page);
    typeInto(win, part(win, 'file-name'), 'plan.md');
    press(win, 'select');
    answerCreate(page, TAKEN);
    assert.notStrictEqual(shows(win)[2], '');
    press(win, 'cancel');
    openDialog(page);
    assert.deepStrictEqual(
      [shows(win)[2], part(win, 'file-name').value],
      ['', 'prompt.md'],
    );
    press(win, 'select');
    answerCreate(page);
    press(win, 'cancel');
    answerWrite(page);
    assert.strictEqual(shows(win)[0], false);
    assert.strictEqual(toast(win, 'prompt-saved'), null);
    // The Save button is on show only while the composer has text: a
    // dialog closed after the text went (the prompt was sent) hands the
    // keyboard to the composer.
    const inp = byId(win, 'task-input');
    openDialog(page);
    typeInto(win, inp, '');
    part(win, 'file-name').focus();
    press(win, 'cancel');
    assert.deepStrictEqual(
      [shows(win)[0], saveBtn.style.display, win.document.activeElement],
      [false, 'none', inp],
    );
  });

  test('the page beside the dialog stays in use: a press or an Escape outside it leaves it open, and an Escape in it closes it alone, not the promptlets panel open with it', () => {
    const {win} = saveDialog();
    const dialog = byId(win, 'folder-picker');
    const tricks = byId(win, 'tricks-panel');
    // The dialog's own edge was its backdrop once.
    for (const el of [byId(win, 'output'), byId(win, 'task-input'), dialog]) {
      for (const type of ['pointerdown', 'mousedown', 'click'])
        el.dispatchEvent(new win.MouseEvent(type, {bubbles: true}));
      assert.strictEqual(shows(win)[0], true, 'open after a press on ' + el.id);
    }
    assert.ok(key(win, win.document.body, 'Escape'), 'nothing takes the key');
    assert.strictEqual(shows(win)[0], true);

    click(win, byId(win, 'tricks-btn'));
    assert.ok(tricks.classList.contains('open'), 'the promptlets panel opens');
    part(win, 'file-name').focus();
    assert.strictEqual(key(win, part(win, 'file-name'), 'Escape'), false);
    assert.deepStrictEqual(
      [shows(win)[0], tricks.classList.contains('open')],
      [false, true],
      'one Escape, one panel',
    );
    key(win, win.document.body, 'Escape');
    assert.ok(!tricks.classList.contains('open'), 'the next closes the other');
  });

  test('there is one folder dialog: "Choose ..." of the chat header takes the open "Save Prompt" under the header, for the working directory; the save that was out goes on without the dialog, and a notification says how it ended', () => {
    const page = saveDialog();
    const {win, posted} = page;
    const dialog = byId(win, 'folder-picker');
    const saveBtn = byId(win, 'input-save-btn');
    const file = WD + '/prompt.md';
    const said = () =>
      toast(win, 'prompt-saved').querySelector('.kiss-notification-message')
        .textContent;
    press(win, 'select');
    pick(win, CHOOSE);
    assert.deepStrictEqual(
      [
        shows(win)[0],
        dialog.parentNode.id,
        byId(win, 'folder-picker-title').textContent,
        part(win, 'file').hidden,
        saveBtn.getAttribute('aria-expanded'),
      ],
      [true, 'chat-panels', 'Open Folder as Working Directory', true, 'false'],
    );
    // Nobody cancelled the save: the file the daemon creates gets the
    // prompt, under the save's token.  The dialog, the working
    // directory's now, says nothing of it and stays.
    answerCreate(page);
    assert.deepStrictEqual(
      ofType(posted, 'saveFile').map(m => [m.path, m.content, m.token]),
      [[file, PROMPT, 'prompt:1']],
    );
    answerWrite(page);
    assert.deepStrictEqual(
      [said(), shows(win)],
      ['Prompt saved to ' + file, [true, '', '']],
    );
    // And the Save button takes it back.
    click(win, saveBtn);
    assert.deepStrictEqual(
      [shows(win)[0], dialog.parentNode.id, saveBtn.getAttribute('aria-expanded')],
      [true, 'composer-panels', 'true'],
    );
    // A refusal that ends such a save is said too: no dialog is left to
    // ask in whether to replace the file, or to show the refusal in.
    const refusals = [
      [() => answerCreate(page, TAKEN), TAKEN.error],
      [() => (answerCreate(page), answerWrite(page, DISK_FULL)), DISK_FULL],
    ];
    for (const [refuse, error] of refusals) {
      answerListing(win, posted, WD, '', []);
      press(win, 'select');
      pick(win, CHOOSE);
      refuse();
      assert.deepStrictEqual(
        [said(), shows(win)],
        ['Prompt not saved: ' + error, [true, '', '']],
      );
      click(win, saveBtn);
    }
    assert.strictEqual(
      ofType(posted, 'saveFile').length,
      2,
      'a creation that is refused writes nothing',
    );
    // So is the connection that drops with the answer: the save ends,
    // and the answer, were it to come, is nobody's.
    answerListing(win, posted, WD, '', []);
    press(win, 'select');
    pick(win, CHOOSE);
    for (const connected of [false, true])
      send(win, {type: 'daemonStatus', connected});
    assert.strictEqual(
      said(),
      'Prompt not saved: the connection to the server dropped. Save it again.',
    );
    answerCreate(page);
    assert.strictEqual(ofType(posted, 'saveFile').length, 2);
  });

  test('a dialog open in the chat pane goes with its chat: another chat that takes the pane closes "Open Folder" and "Save Prompt", a save that was out is still written, on its machine, and a chat that comes back from a file keeps its dialog', () => {
    const page = makePage(PROMPT, false);
    const {win, posted} = page;
    const tabId = readyTabId(posted);
    const saveBtn = byId(win, 'input-save-btn');
    pick(win, CHOOSE);
    assert.strictEqual(shows(win)[0], true);
    // A file takes the chat's place on a phone, and the chat comes back.
    send(win, {
      type: 'fileContent',
      name: 'a.md',
      path: WD + '/a.md',
      content: '# a',
      tabId,
    });
    assert.notStrictEqual(win._testApi.getActiveTabId(), tabId);
    clickTab(win, tabId);
    assert.strictEqual(shows(win)[0], true, 'the same chat: its dialog stays');
    // Another chat: "Select Folder" there would give IT the folder.
    const {second} = twoTabs(win);
    assert.strictEqual(shows(win)[0], false, 'closed with the chat that asked');
    assert.deepStrictEqual(ofType(posted, 'pickWorkDir'), []);

    // "Save Prompt" of a chat whose tasks run on gpu-box, its save out.
    clickTab(win, tabId);
    send(win, {type: 'machines', machines: MACHINES, checkedAt: 1});
    send(win, {type: 'tabMachine', tabId, machine: BOX});
    send(win, {type: 'machineWorkDirs', machine: BOX, workDir: '/srv/proj'});
    click(win, saveBtn);
    answerListing(win, posted, '/srv/proj', BOX, []);
    press(win, 'select');
    clickTab(win, second);
    assert.deepStrictEqual(
      [shows(win)[0], saveBtn.getAttribute('aria-expanded')],
      [false, 'false'],
    );
    // The other chat is this machine's, and so is its "Open Folder".
    pick(win, CHOOSE);
    assert.strictEqual(
      byId(win, 'folder-picker-title').textContent,
      'Open Folder as Working Directory',
    );
    answerCreate(page);
    const write = answerWrite(page);
    assert.deepStrictEqual(
      [write.machine, write.path, write.content, write.tabId],
      [BOX, '/srv/proj/prompt.md', PROMPT, tabId],
      'written for the chat that saved it, not the one on screen',
    );
    assert.deepStrictEqual(
      [
        toast(win, 'prompt-saved').querySelector('.kiss-notification-message')
          .textContent,
        shows(win)[0],
      ],
      ['Prompt saved to /srv/proj/prompt.md', true],
      'said, and the dialog of the chat on screen stays',
    );
  });

  test('on a phone the dialog stays its chat\'s under a file that takes the chat\'s place: "Save" and "Select Folder" pressed there, and a save that goes on without the dialog, name that chat, not the file; a chat closed in another window takes its dialog with it', () => {
    const page = makePage(PROMPT, false);
    const {win, posted} = page;
    const tabId = readyTabId(posted);
    const {second} = twoTabs(win);
    // The daemon lists both chats: one it lists no more is closed.
    sendTabsState(win, [{tabId}, {tabId: second}]);
    clickTab(win, tabId);
    // "Save Prompt" of the chat, and a file in the chat's place.
    openDialog(page);
    send(win, {
      type: 'fileContent',
      name: 'a.md',
      path: WD + '/a.md',
      content: '# a',
      tabId,
    });
    const fileTab = win._testApi.getActiveTabId();
    assert.notStrictEqual(fileTab, tabId);
    press(win, 'select');
    const created = answerCreate(page);
    const written = answerWrite(page);
    assert.deepStrictEqual(
      [created.tabId, written.tabId, shows(win)[0]],
      [tabId, tabId, false],
      'created and written for the chat that saves it',
    );
    // Its save out, the file, then the other chat: the save goes on
    // without the dialog, still the first chat's.
    clickTab(win, tabId);
    openDialog(page);
    press(win, 'select');
    clickTab(win, fileTab);
    clickTab(win, second);
    assert.strictEqual(shows(win)[0], false);
    answerCreate(page);
    assert.strictEqual(answerWrite(page).tabId, tabId);
    // "Open Folder" of the chat, accepted under the file.
    clickTab(win, tabId);
    pick(win, CHOOSE);
    answerListing(win, posted, WD, '', []);
    clickTab(win, fileTab);
    press(win, 'select');
    assert.deepStrictEqual(
      plain(ofType(posted, 'pickWorkDir').map(m => [m.tabId, m.workDir])),
      [[tabId, WD]],
      'the folder of the chat that asked',
    );
    // The chat is closed in another window while the file is in its
    // place: its dialog goes with it, and the chat that comes back
    // finds none to give it a folder.
    clickTab(win, tabId);
    pick(win, CHOOSE);
    answerListing(win, posted, WD, '', []);
    clickTab(win, fileTab);
    sendTabsState(win, [{tabId: second}]);
    assert.strictEqual(shows(win)[0], false, 'closed with its chat');
    clickTab(win, second);
    assert.deepStrictEqual(
      [shows(win)[0], ofType(posted, 'pickWorkDir').length],
      [false, 1],
    );
    // So does the last chat, its save out: the prompt is still written.
    openDialog(page);
    typeInto(win, part(win, 'file-name'), 'last.md');
    press(win, 'select');
    clickTab(win, fileTab);
    sendTabsState(win, []);
    assert.strictEqual(shows(win)[0], false);
    answerCreate(page);
    assert.deepStrictEqual(
      [
        answerWrite(page).tabId,
        toast(win, 'prompt-saved').querySelector('.kiss-notification-message')
          .textContent,
      ],
      [second, 'Prompt saved to ' + WD + '/last.md'],
    );
  });

  test('no page left an exception uncaught', () => {
    assert.deepStrictEqual(pageErrors, []);
  });

  report('composerSavePrompt');
}

main().catch(err => {
  console.error(err);
  process.exit(1);
});
