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
// the composer's text into it (saveFile).  The real main.js runs over a
// recording transport.  The daemon's answers are played as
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
const {answerListing, pick, CHOOSE} = require('./workdir_helpers');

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

// The runner closes a test's pages when it has ended.
const windows = [];
const pageErrors = [];
const {test, report} = makeRunner({windows});

/** A desktop chat page whose chat runs in WD, with *text* in the composer. */
function makePage(text) {
  const page = makeChatPage({
    bodyClass: 'remote-chat',
    sourceUrl: 'promptsave-main.js',
    beforeScripts(w) {
      stubRaf(w);
      fakeMatchMedia(w, true);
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
 * with *error* it is not.  Returns the command.
 */
function answerWrite({win, posted}, error) {
  const cmd = ofType(posted, 'saveFile').pop();
  const {tabId, token, path} = cmd;
  const reply = {type: 'fileSaved', ok: !error, path, tabId, token};
  send(win, error ? Object.assign(reply, {error}) : reply);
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
    assert.deepStrictEqual(fileCommands(posted)[1], {
      type: 'saveFile',
      path: file,
      content: PROMPT,
      force: true,
      tabId,
      token: 'prompt:1',
    });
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

  test('Cancel, the X, Escape and a press on the backdrop close the dialog, and an answer that arrives later does nothing', () => {
    const page = makePage(PROMPT);
    const {win, posted} = page;
    const backdrop = new win.MouseEvent('mousedown', {bubbles: true});
    const closers = [
      () => press(win, 'cancel'),
      () => press(win, 'close'),
      () => key(win, win.document.body, 'Escape'),
      () => byId(win, 'folder-picker').dispatchEvent(backdrop),
    ];
    for (const close of closers) {
      openDialog(page);
      press(win, 'select');
      close();
      assert.strictEqual(shows(win)[0], false);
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
