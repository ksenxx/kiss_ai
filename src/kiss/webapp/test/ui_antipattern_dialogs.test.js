// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// End-to-end (jsdom) tests for anti-pattern fixes A1/A2 in media/main.js:
// every native window.confirm / window.prompt (dirty-tab close, overwrite
// on move/rename, Find in Folder, Delete, Create Branch, Create Tag,
// Compare with) is replaced by a question asked in place, with
// verb-labelled buttons or a text input: in the row of the entry, under
// the commit, under the file tab's Save bar -- never in the notification
// area.  The harness makes window.prompt and window.confirm throw, so
// each test fails on the old code.
'use strict';

/* global require, console, process */

const assert = require('assert');
const {spawnSync} = require('child_process');
const h = require('./ui_antipattern_harness');

const {test, report} = h.makeRunner();

const {FILE_ENTRIES} = h;

/**
 * Run *body* in a child node process that has a runner's `test` and
 * `report` (and the harness as `h`) in scope: the runner sets the exit
 * status of its process.  With this process's V8 flags (run-all.js's):
 * they are what keeps a jsdom node process from hanging at exit.
 */
function runProbe(body) {
  const probe =
    `const h = require(${JSON.stringify(require.resolve('./ui_antipattern_harness'))});` +
    'const {test, report} = h.makeRunner();' +
    body;
  return spawnSync(process.execPath, [...process.execArgv, '-e', probe], {
    encoding: 'utf8',
    timeout: 60000,
  });
}

const {fileTab} = h;

/** The names of the open files, in the strip's order. */
function openFileNames(win) {
  return Array.from(h.contentTabStrips(win), el =>
    el.getAttribute('aria-label'),
  );
}

/**
 * The one open question of file *name* whose id starts with *prefix*
 * ('close-dirty-', 'file-save-conflict-'), checked to be where it is
 * seen: in the file's own view, right under its Save bar, with the file
 * on screen and nothing in the notification area.
 */
function fileQuestion(win, prefix, name) {
  const asked = h
    .all(win, '.inline-question')
    .filter(el => el.dataset.questionId.startsWith(prefix));
  assert.strictEqual(asked.length, 1, 'one question, not a stack of them');
  const tab = fileTab(win, name);
  const view = asked[0].parentNode;
  assert.strictEqual(asked[0].dataset.questionId, prefix + tab.dataset.tabId);
  assert.ok(
    asked[0].previousElementSibling.classList.contains('content-save-bar') &&
      view.classList.contains('content-tab-view') &&
      view.dataset.tabId === tab.dataset.tabId,
    "the question is in the file's own view, under its Save bar",
  );
  assert.ok(
    tab.getAttribute('aria-selected') === 'true' &&
      view.style.display !== 'none',
    name + ' is on screen',
  );
  assert.strictEqual(h.all(win, '.kiss-notification').length, 0);
  return asked[0];
}

/**
 * A page on chat a1 (the mobile page when *narrow*) with one editor tab
 * per name in *files*, the last of them on screen.  *scripts* names
 * further page scripts to load.
 */
async function openFiles(narrow, files, scripts) {
  const ctx = h.makePage({narrow, scripts});
  await h.openFileTabs(ctx, files);
  h.click(ctx.win, fileTab(ctx.win, files[files.length - 1]));
  return ctx;
}

/**
 * Press Save in notes.txt (the first file opened, so the first Save bar
 * of the page) and have the daemon refuse it: the file changed on disk.
 */
function saveIntoConflict(win, posted) {
  h.click(win, win.document.querySelector('.content-save-btn'));
  h.send(win, {
    type: 'fileSaved',
    token: h.ofType(posted, 'saveFile').pop().token,
    ok: false,
    conflict: true,
    error: 'notes.txt changed on disk',
  });
}

async function main() {
  await test('Delete asks in-page with Delete / Keep, safe button focused', () => {
    const {win, posted} = h.makePage();
    h.openExplorer(win, posted, FILE_ENTRIES);
    h.runMenuItem(win, h.explorerRow(win, h.WD + '/foo.py'), 'Delete');
    const t = h.question(win, 'fs-delete');
    assert.ok(t, 'the Delete question is asked in the page, not natively');
    assert.strictEqual(
      t.parentNode,
      h.explorerRow(win, h.WD + '/foo.py'),
      'in the row of the entry it is about',
    );
    assert.strictEqual(
      h.all(win, '.kiss-notification').length,
      0,
      'and not in the notification area',
    );
    assert.strictEqual(
      t.querySelector('.inline-question-text').textContent,
      "Delete 'foo.py'? The server has no trash, so it cannot be restored.",
    );
    const del = h.questionButton(t, 'Delete');
    const keep = h.questionButton(t, 'Keep');
    assert.ok(del && keep, 'buttons are labelled with the verbs');
    assert.ok(
      del.classList.contains('inline-question-btn-danger'),
      'the destructive button is marked danger',
    );
    assert.strictEqual(win.document.activeElement, keep, 'Keep has focus');
    assert.strictEqual(
      h.ofType(posted, 'fsAction').length,
      0,
      'nothing is deleted before the answer',
    );
    h.click(win, keep);
    assert.strictEqual(h.question(win, 'fs-delete'), null, 'Keep closes it');
    assert.strictEqual(h.ofType(posted, 'fsAction').length, 0);
    assert.strictEqual(
      win.document.activeElement,
      h.explorerRow(win, h.WD + '/foo.py'),
      'the focus is back on the row that had it',
    );

    h.runMenuItem(win, h.explorerRow(win, h.WD + '/foo.py'), 'Delete');
    h.click(win, h.questionButton(h.question(win, 'fs-delete'), 'Delete'));
    const actions = h.ofType(posted, 'fsAction');
    assert.strictEqual(actions.length, 1, 'Delete sends the fsAction');
    assert.strictEqual(actions[0].action, 'delete');
    assert.strictEqual(actions[0].path, h.WD + '/foo.py');
    assert.strictEqual(h.question(win, 'fs-delete'), null);
    win.close();
  });

  await test('Escape on the Delete question cancels it', () => {
    const {win, posted} = h.makePage();
    h.openExplorer(win, posted, FILE_ENTRIES);
    h.runMenuItem(win, h.explorerRow(win, h.WD + '/foo.py'), 'Delete');
    const t = h.question(win, 'fs-delete');
    h.key(win, win.document.activeElement, 'Escape');
    assert.strictEqual(h.question(win, 'fs-delete'), null, 'Escape closed it');
    assert.strictEqual(h.ofType(posted, 'fsAction').length, 0);
    assert.ok(t, 'the toast existed before Escape');
    win.close();
  });

  await test('Find in Folder is a text prompt: Enter searches, empty stays open', () => {
    const {win, posted} = h.makePage();
    h.openExplorer(win, posted, FILE_ENTRIES);
    h.runMenuItem(win, h.explorerRow(win, h.WD + '/src'), 'Find in Folder...');
    const t = h.question(win, 'find-in-folder');
    assert.strictEqual(
      t.parentNode,
      h.explorerRow(win, h.WD + '/src'),
      'the prompt is in the row of the folder to search',
    );
    assert.strictEqual(h.all(win, '.kiss-notification').length, 0);
    assert.strictEqual(
      t.querySelector('.inline-question-text').textContent,
      "Find in 'src'",
    );
    const input = h.questionInput(t);
    assert.ok(input, 'it carries a text input');
    assert.strictEqual(win.document.activeElement, input, 'input focused');
    assert.strictEqual(input.getAttribute('aria-label'), "Find in 'src'");
    assert.ok(h.questionButton(t, 'Find'), 'submit is labelled Find');
    // Enter with nothing typed: refused, the box stays.
    h.key(win, input, 'Enter');
    assert.ok(h.question(win, 'find-in-folder'), 'empty query keeps the box');
    assert.strictEqual(h.ofType(posted, 'fsAction').length, 0);
    input.value = 'TODO';
    h.key(win, input, 'Enter');
    const actions = h.ofType(posted, 'fsAction');
    assert.strictEqual(actions.length, 1, 'Enter submits');
    assert.strictEqual(actions[0].action, 'findInFolder');
    assert.strictEqual(actions[0].query, 'TODO');
    assert.strictEqual(actions[0].path, h.WD + '/src');
    assert.strictEqual(
      h.question(win, 'find-in-folder'),
      null,
      'submit closes',
    );
    win.close();
  });

  await test('Escape in the prompt input cancels without searching', () => {
    const {win, posted} = h.makePage();
    h.openExplorer(win, posted, FILE_ENTRIES);
    h.runMenuItem(win, h.explorerRow(win, h.WD + '/src'), 'Find in Folder...');
    const input = h.questionInput(h.question(win, 'find-in-folder'));
    input.value = 'abc';
    h.key(win, input, 'Escape');
    assert.strictEqual(h.question(win, 'find-in-folder'), null);
    assert.strictEqual(h.ofType(posted, 'fsAction').length, 0);
    win.close();
  });

  await test('overwrite on rename asks Replace / Keep existing and resends with overwrite', () => {
    const {win, posted} = h.makePage();
    h.openExplorer(win, posted, FILE_ENTRIES);
    const row = h.explorerRow(win, h.WD + '/foo.py');
    h.runMenuItem(win, row, 'Rename...');
    const box = win.document.querySelector('.explorer-input');
    assert.ok(box, 'the inline rename box opens');
    box.value = 'bar.py';
    h.key(win, box, 'Enter');
    let actions = h.ofType(posted, 'fsAction');
    assert.strictEqual(actions.length, 1);
    assert.strictEqual(actions[0].action, 'rename');
    assert.strictEqual(actions[0].overwrite, false);
    h.send(win, {
      type: 'fsResult',
      token: actions[0].token,
      error: 'bar.py exists',
      exists: true,
    });
    const t = h.question(
      win,
      h.overwriteId('', actions[0].dest, actions[0].dest.split('/').pop()),
    );
    // No row lists bar.py here: the folder it is in asks.
    assert.strictEqual(
      t.parentNode,
      h.explorerRow(win, h.WD),
      'the exists reply asks in the tree',
    );
    assert.strictEqual(h.all(win, '.kiss-notification').length, 0);
    assert.strictEqual(
      t.querySelector('.inline-question-text').textContent,
      "A file or folder named 'bar.py' already exists in the destination " +
        'folder. Replace it?',
    );
    const keep = h.questionButton(t, 'Keep existing');
    assert.strictEqual(win.document.activeElement, keep, 'safe button focused');
    h.click(win, h.questionButton(t, 'Replace'));
    actions = h.ofType(posted, 'fsAction');
    assert.strictEqual(actions.length, 2, 'Replace resends the rename');
    assert.strictEqual(actions[1].action, 'rename');
    assert.strictEqual(actions[1].overwrite, true);
    assert.strictEqual(actions[1].dest, h.WD + '/bar.py');
    win.close();
  });

  await test('Keep existing on the overwrite question sends nothing', () => {
    const {win, posted} = h.makePage();
    h.openExplorer(win, posted, FILE_ENTRIES);
    h.runMenuItem(win, h.explorerRow(win, h.WD + '/foo.py'), 'Rename...');
    const box = win.document.querySelector('.explorer-input');
    box.value = 'bar.py';
    h.key(win, box, 'Enter');
    const first = h.ofType(posted, 'fsAction')[0];
    h.send(win, {
      type: 'fsResult',
      token: first.token,
      error: 'x',
      exists: true,
    });
    const id = h.overwriteId('', first.dest, first.dest.split('/').pop());
    h.click(win, h.questionButton(h.question(win, id), 'Keep existing'));
    assert.strictEqual(h.question(win, id), null);
    assert.strictEqual(h.ofType(posted, 'fsAction').length, 1);
    win.close();
  });

  await test('Create Branch prompts for a name; Create branch submits it', () => {
    const {win, posted} = h.makePage();
    const row = h.openScm(win, posted);
    assert.ok(row, 'the commit row renders');
    h.runMenuItem(win, row, 'Create Branch...');
    const t = h.question(win, 'git-create-branch');
    assert.strictEqual(
      t.previousElementSibling,
      row,
      'the branch name prompt is under its commit',
    );
    assert.strictEqual(h.all(win, '.kiss-notification').length, 0);
    assert.strictEqual(
      t.querySelector('.inline-question-text').textContent,
      'New branch from ' + h.SHA_A.slice(0, 7),
    );
    const input = h.questionInput(t);
    assert.strictEqual(input.placeholder, 'Branch name');
    // A blank name is refused and the typed whitespace kept.
    input.value = '   ';
    h.click(win, h.questionButton(t, 'Create branch'));
    assert.ok(h.question(win, 'git-create-branch'), 'blank name keeps the box');
    assert.strictEqual(h.ofType(posted, 'gitAction').length, 0);
    input.value = ' feature/x ';
    h.click(win, h.questionButton(t, 'Create branch'));
    const acts = h.ofType(posted, 'gitAction');
    assert.strictEqual(acts.length, 1);
    assert.strictEqual(acts[0].action, 'createBranch');
    assert.strictEqual(acts[0].name, 'feature/x');
    assert.strictEqual(acts[0].sha, h.SHA_A);
    assert.strictEqual(h.question(win, 'git-create-branch'), null);
    win.close();
  });

  await test('Create Tag: name, then optional message; empty message = lightweight tag', () => {
    const {win, posted} = h.makePage();
    const row = h.openScm(win, posted);
    h.runMenuItem(win, row, 'Create Tag...');
    const t1 = h.question(win, 'git-create-tag');
    assert.ok(t1, 'step 1 asks for the tag name');
    const name = h.questionInput(t1);
    name.value = 'v9';
    h.key(win, name, 'Enter');
    assert.strictEqual(
      h.question(win, 'git-create-tag'),
      null,
      'step 1 closed',
    );
    const t2 = h.question(win, 'git-create-tag-message');
    assert.strictEqual(
      t2.previousElementSibling,
      row,
      'step 2 asks for the message, under the same commit',
    );
    assert.strictEqual(
      t2.querySelector('.inline-question-text').textContent,
      "Message for tag 'v9' (leave empty for a lightweight tag)",
    );
    const msg = h.questionInput(t2);
    assert.strictEqual(
      win.document.activeElement,
      msg,
      'focus moves into the second prompt, not back to the opener',
    );
    assert.strictEqual(h.ofType(posted, 'gitAction').length, 0, 'not yet');
    h.click(win, h.questionButton(t2, 'Create tag'));
    const acts = h.ofType(posted, 'gitAction');
    assert.strictEqual(acts.length, 1);
    assert.strictEqual(acts[0].action, 'createTag');
    assert.strictEqual(acts[0].name, 'v9');
    assert.strictEqual(acts[0].message, '', 'lightweight tag');
    win.close();
  });

  // Cancelling step 2 creating no tag: ui_antipattern_review_fixes R1-4.
  await test('Create Tag: an annotation message is passed', () => {
    const {win, posted} = h.makePage();
    const row = h.openScm(win, posted);
    h.runMenuItem(win, row, 'Create Tag...');
    const name = h.questionInput(h.question(win, 'git-create-tag'));
    name.value = 'v10';
    h.key(win, name, 'Enter');
    const t2 = h.question(win, 'git-create-tag-message');
    h.questionInput(t2).value = ' release ten ';
    h.key(win, h.questionInput(t2), 'Enter');
    const acts = h.ofType(posted, 'gitAction');
    assert.strictEqual(acts.length, 1);
    assert.strictEqual(acts[0].message, 'release ten');
    win.close();
  });

  await test('Compare with prompts with HEAD prefilled and sends gitShow', () => {
    const {win, posted} = h.makePage();
    const row = h.openScm(win, posted);
    h.runMenuItem(win, row, 'Compare with...');
    const t = h.question(win, 'git-compare-with');
    assert.strictEqual(t.previousElementSibling, row, 'under its commit');
    const input = h.questionInput(t);
    assert.strictEqual(input.value, 'HEAD', 'HEAD is prefilled');
    assert.strictEqual(win.document.activeElement, input);
    input.value = 'main~3';
    h.click(win, h.questionButton(t, 'Compare'));
    const shows = h.ofType(posted, 'gitShow');
    assert.strictEqual(shows.length, 1);
    assert.strictEqual(shows[0].sha, h.SHA_A);
    assert.strictEqual(shows[0].base, 'main~3');
    win.close();
  });

  await test("closing a dirty tab offers Save and close / Don't save / Keep editing", async () => {
    const ctx = h.makePage();
    const {win} = ctx;
    await h.openDirtyContentTab(ctx);
    const strip = win.document.querySelector('.chat-tab.content-tab');
    assert.ok(strip, 'the content tab is in the tab bar');
    h.click(win, strip.querySelector('.chat-tab-close'));
    assert.strictEqual(h.contentTabStrips(win).length, 1, 'still open');
    const t = win.document.querySelector(
      '.inline-question[data-question-id^="close-dirty-"]',
    );
    assert.ok(
      t.previousElementSibling.classList.contains('content-save-bar') &&
        t.parentNode.classList.contains('content-tab-view'),
      "the question is in the file's own view, under its Save bar",
    );
    assert.strictEqual(h.all(win, '.kiss-notification').length, 0);
    assert.strictEqual(
      t.querySelector('.inline-question-text').textContent,
      "'notes.txt' has unsaved changes.",
    );
    const save = h.questionButton(t, 'Save and close');
    const dont = h.questionButton(t, "Don't save");
    const keep = h.questionButton(t, 'Keep editing');
    assert.ok(save && dont && keep, 'three verb-labelled choices');
    assert.ok(dont.classList.contains('inline-question-btn-danger'));
    assert.strictEqual(
      win.document.activeElement,
      keep,
      'Keep editing focused',
    );
    // The close button pressed again asks once, not twice.
    h.click(win, win.document.querySelector('.content-tab .chat-tab-close'));
    const again = fileQuestion(win, 'close-dirty-', 'notes.txt');
    assert.strictEqual(
      win.document.activeElement,
      h.questionButton(again, 'Keep editing'),
      'Keep editing focused',
    );
    h.click(win, h.questionButton(again, 'Keep editing'));
    assert.strictEqual(h.contentTabStrips(win).length, 1, 'kept open');
    assert.strictEqual(
      win.document.querySelector(
        '.inline-question[data-question-id^="close-dirty-"]',
      ),
      null,
    );
    win.close();
  });

  await test("Don't save closes the dirty tab without saving", async () => {
    const ctx = h.makePage();
    const {win, posted} = ctx;
    await h.openDirtyContentTab(ctx);
    // Closed from the keyboard: the close control has the focus when the
    // question opens, and leaves the page with its tab.
    const close = win.document.querySelector('.content-tab .chat-tab-close');
    close.focus();
    h.key(win, close, 'Enter');
    const t = fileQuestion(win, 'close-dirty-', 'notes.txt');
    h.click(win, h.questionButton(t, "Don't save"));
    assert.strictEqual(h.contentTabStrips(win).length, 0, 'closed');
    assert.strictEqual(h.ofType(posted, 'saveFile').length, 0, 'not saved');
    assert.strictEqual(
      win.document.activeElement,
      h.byId(win, 'task-input'),
      'no file is left: the composer has the focus, not BODY',
    );
    win.close();
  });

  // Save and close on a real file (saved to disk, then the tab closes)
  // is checked in Chromium: tests/webapp/test_content_tab_editing.py.

  await test('Save and close keeps the tab (and edits) when the save fails', async () => {
    const ctx = h.makePage();
    const {win, posted, created} = ctx;
    await h.openDirtyContentTab(ctx);
    const strip = win.document.querySelector('.chat-tab.content-tab');
    h.click(win, strip.querySelector('.chat-tab-close'));
    const t = win.document.querySelector(
      '.inline-question[data-question-id^="close-dirty-"]',
    );
    h.click(win, h.questionButton(t, 'Save and close'));
    const saves = h.ofType(posted, 'saveFile');
    h.send(win, {
      type: 'fileSaved',
      token: saves[0].token,
      ok: false,
      error: 'read-only',
    });
    assert.strictEqual(h.contentTabStrips(win).length, 1, 'tab stays');
    assert.strictEqual(created[0].editor.getModel().getValue(), 'v1 edited');
    assert.ok(
      win.document
        .querySelector('.content-save-status')
        .textContent.includes('read-only'),
      'the failure is shown in the Save bar',
    );
    // A later plain Save must not close the tab: the close request died
    // with the failed save.
    h.click(win, win.document.querySelector('.content-save-btn'));
    const saves2 = h.ofType(posted, 'saveFile');
    assert.strictEqual(saves2.length, 2);
    h.send(win, {
      type: 'fileSaved',
      token: saves2[1].token,
      ok: true,
      version: 'v3',
    });
    assert.strictEqual(
      h.contentTabStrips(win).length,
      1,
      'a plain save keeps the tab',
    );
    win.close();
  });

  await test('Escape on the unsaved-changes question keeps editing', async () => {
    const ctx = h.makePage();
    const {win} = ctx;
    await h.openDirtyContentTab(ctx);
    const strip = win.document.querySelector('.chat-tab.content-tab');
    h.click(win, strip.querySelector('.chat-tab-close'));
    const t = win.document.querySelector(
      '.inline-question[data-question-id^="close-dirty-"]',
    );
    assert.ok(t);
    h.key(win, win.document.activeElement, 'Escape');
    assert.strictEqual(
      win.document.querySelector(
        '.inline-question[data-question-id^="close-dirty-"]',
      ),
      null,
      'Escape dismissed the question',
    );
    assert.strictEqual(h.contentTabStrips(win).length, 1, 'the tab stays open');
    win.close();
  });

  for (const narrow of [false, true]) {
    const page = narrow ? 'narrow' : 'wide';

    await test(`closing a dirty tab that is not on screen brings it on screen to ask (${page} page)`, async () => {
      const ctx = await openFiles(narrow, ['notes.txt', 'other.txt']);
      const {win, posted, created} = ctx;
      created[0].editor._type('edited');
      assert.strictEqual(
        fileTab(win, 'notes.txt').getAttribute('aria-selected'),
        'false',
        'notes.txt is behind other.txt',
      );
      // Closed from the keyboard: the close control has the focus when
      // the question opens, and leaves the page with its tab.
      const close = fileTab(win, 'notes.txt').querySelector('.chat-tab-close');
      close.focus();
      h.key(win, close, 'Enter');
      const t = fileQuestion(win, 'close-dirty-', 'notes.txt');
      assert.strictEqual(
        fileTab(win, 'other.txt').getAttribute('aria-selected'),
        'false',
        'other.txt gave the screen up',
      );
      assert.strictEqual(
        win.document.activeElement,
        h.questionButton(t, 'Keep editing'),
      );
      h.click(win, h.questionButton(t, "Don't save"));
      assert.deepStrictEqual(openFileNames(win), ['other.txt']);
      assert.strictEqual(h.ofType(posted, 'saveFile').length, 0, 'not saved');
      const next = fileTab(win, 'other.txt');
      assert.ok(next.classList.contains('active'), 'other.txt is on screen');
      assert.strictEqual(
        win.document.activeElement,
        next,
        'its entry has the focus, not BODY',
      );
      win.close();
    });

    for (const item of ['Close All', 'Close Others']) {
      await test(`${item} asks about a dirty tab on screen, the tabs after it wait (${page} page)`, async () => {
        const ctx = await openFiles(narrow, [
          'first.txt',
          'kept.txt',
          'notes.txt',
          'other.txt',
        ]);
        const {win, posted, created} = ctx;
        created[2].editor._type('edited');
        // Close All from the menu of the tab on screen, Close Others
        // from that of kept.txt, which stays.
        const menuOf = item === 'Close All' ? 'other.txt' : 'kept.txt';
        const kept = item === 'Close All' ? [] : ['kept.txt'];
        const waiting = [...kept, 'notes.txt', 'other.txt'];
        h.pickTabMenuItem(win, fileTab(win, menuOf), item);
        // The clean tabs ahead of the dirty one are closed.  It came on
        // screen with its question, and other.txt, which was on screen,
        // waits for the answer.
        const t = fileQuestion(win, 'close-dirty-', 'notes.txt');
        assert.deepStrictEqual(openFileNames(win), waiting);
        assert.strictEqual(
          win.document.activeElement,
          h.questionButton(t, 'Keep editing'),
        );
        // Keep editing keeps the tab that waited open too.
        h.click(win, h.questionButton(t, 'Keep editing'));
        assert.deepStrictEqual(openFileNames(win), waiting);
        assert.strictEqual(h.all(win, '.inline-question').length, 0);
        assert.notStrictEqual(win.document.activeElement, win.document.body);
        // Asked again, Don't save goes on with the rest: every tab the
        // item names is closed, the one that was on screen included.
        h.pickTabMenuItem(win, fileTab(win, menuOf), item);
        h.click(
          win,
          h.questionButton(
            fileQuestion(win, 'close-dirty-', 'notes.txt'),
            "Don't save",
          ),
        );
        assert.deepStrictEqual(openFileNames(win), kept);
        for (const name of kept)
          assert.ok(fileTab(win, name).classList.contains('active'), name);
        assert.strictEqual(h.all(win, '.inline-question').length, 0);
        assert.strictEqual(h.ofType(posted, 'saveFile').length, 0, 'not saved');
        assert.notStrictEqual(win.document.activeElement, win.document.body);
        win.close();
      });
    }

    await test(`a save conflict of a tab that is not on screen brings it on screen; closing the tab takes the question along (${page} page)`, async () => {
      const ctx = await openFiles(narrow, ['notes.txt', 'other.txt']);
      const {win, posted, created} = ctx;
      created[0].editor._type('edited');
      // The refusal arrives after the user moved on to other.txt.
      h.click(win, fileTab(win, 'notes.txt'));
      h.click(win, win.document.querySelector('.content-save-btn'));
      h.click(win, fileTab(win, 'other.txt'));
      assert.strictEqual(
        fileTab(win, 'notes.txt').getAttribute('aria-selected'),
        'false',
        'notes.txt is behind other.txt',
      );
      h.send(win, {
        type: 'fileSaved',
        token: h.ofType(posted, 'saveFile')[0].token,
        ok: false,
        conflict: true,
        error: 'notes.txt changed on disk',
      });
      const t = fileQuestion(win, 'file-save-conflict-', 'notes.txt');
      assert.strictEqual(
        win.document.activeElement,
        h.questionButton(t, 'Keep editing'),
      );
      // The tab is closed with the question open: the close asks in its
      // place, one question at a time.
      h.click(win, fileTab(win, 'notes.txt').querySelector('.chat-tab-close'));
      const closing = fileQuestion(win, 'close-dirty-', 'notes.txt');
      assert.strictEqual(h.all(win, '.inline-question').length, 1);
      h.click(win, h.questionButton(closing, "Don't save"));
      assert.deepStrictEqual(openFileNames(win), ['other.txt']);
      assert.strictEqual(h.all(win, '.inline-question').length, 0);
      assert.strictEqual(h.all(win, '.kiss-notification').length, 0);
      assert.strictEqual(h.ofType(posted, 'saveFile').length, 1);
      assert.strictEqual(h.ofType(posted, 'openFile').length, 0);
      win.close();
    });

    await test(`Close All goes on past a tab closed while it asks, and a late save conflict takes the place of the next question (${page} page)`, async () => {
      const open = ['notes.txt', 'gone.txt', 'more.txt', 'other.txt'];
      const {win, posted, created} = await openFiles(narrow, open);
      created[0].editor._type('edited');
      created[2].editor._type('edited');
      h.pickTabMenuItem(win, fileTab(win, 'other.txt'), 'Close All');
      const first = fileQuestion(win, 'close-dirty-', 'notes.txt');
      // gone.txt waits its turn; its own button closes it meanwhile.
      h.click(win, fileTab(win, 'gone.txt').querySelector('.chat-tab-close'));
      h.click(win, h.questionButton(first, 'Save and close'));
      const left = open.filter(name => name !== 'gone.txt');
      fileQuestion(win, 'close-dirty-', 'more.txt');
      assert.deepStrictEqual(openFileNames(win), left);
      // The save of notes.txt is refused only now: its question comes
      // on screen, and the one of more.txt, hidden behind it, is gone.
      h.send(win, {
        type: 'fileSaved',
        token: h.ofType(posted, 'saveFile').pop().token,
        ok: false,
        conflict: true,
        error: 'notes.txt changed on disk',
      });
      const conflict = fileQuestion(win, 'file-save-conflict-', 'notes.txt');
      assert.strictEqual(h.all(win, '.inline-question').length, 1);
      assert.strictEqual(
        win.document.activeElement,
        h.questionButton(conflict, 'Keep editing'),
      );
      assert.deepStrictEqual(openFileNames(win), left, 'the rest stays open');
      win.close();
    });

    await test(`a save conflict of a tab that a panel covers gives the window back to ask; a panel that holds the file keeps it (${page} page)`, async () => {
      const {win, posted, created} = await openFiles(
        narrow,
        ['notes.txt'],
        ['panelExpand.js'],
      );
      // Connected, the page shows #app, which a panel can then fill.
      h.send(win, {type: 'daemonStatus', connected: true});
      created[0].editor._type('edited');
      const drawer = h.byId(win, 'meta-panel');
      const covers = {
        'the chat view': () => win.PanelExpand.expand(h.byId(win, 'app')),
        'the Chats panel': () => win.PanelExpand.expand(h.byId(win, 'sidebar')),
      };
      if (narrow)
        covers["the side panel's drawer"] = () =>
          h.click(win, h.byId(win, 'meta-drawer-btn'));
      // The docked panel is no drawer to close: its section gives the
      // window back as a panel that does not hold the file.
      else
        covers['the Apps section of the side panel'] = () =>
          win.PanelExpand.expand(h.byId(win, 'meta-launcher-section'));
      for (const [name, cover] of Object.entries(covers)) {
        h.click(win, win.document.querySelector('.content-save-btn'));
        cover();
        assert.ok(
          win.PanelExpand.expanded() || drawer.classList.contains('open'),
          'precondition: ' + name + ' covers the file',
        );
        h.send(win, {
          type: 'fileSaved',
          token: h.ofType(posted, 'saveFile').pop().token,
          ok: false,
          conflict: true,
          error: 'notes.txt changed on disk',
        });
        const t = fileQuestion(win, 'file-save-conflict-', 'notes.txt');
        assert.strictEqual(win.PanelExpand.expanded(), null, name);
        assert.ok(!drawer.classList.contains('open'), name);
        assert.strictEqual(
          win.document.activeElement,
          h.questionButton(t, 'Keep editing'),
        );
        h.key(win, win.document.activeElement, 'Escape');
        assert.strictEqual(h.all(win, '.inline-question').length, 0);
        assert.notStrictEqual(win.document.activeElement, win.document.body);
      }
      // A panel that holds the file shows the question: it keeps the
      // window.  The content pane holds the file tabs.  The question
      // answered, the keyboard stays in the pane, on the tab on show
      // in its row: the composer and the strip lie under the pane.
      const pane = h.byId(win, 'content-pane');
      win.PanelExpand.expand(pane);
      assert.strictEqual(win.PanelExpand.expanded(), pane, 'precondition');
      saveIntoConflict(win, posted);
      fileQuestion(win, 'file-save-conflict-', 'notes.txt');
      assert.strictEqual(win.PanelExpand.expanded(), pane, 'still fills it');
      h.key(win, win.document.activeElement, 'Escape');
      assert.strictEqual(h.all(win, '.inline-question').length, 0);
      assert.strictEqual(
        win.PanelExpand.expanded(),
        pane,
        "the key was the question's",
      );
      assert.strictEqual(
        win.document.activeElement,
        pane.querySelector('.chat-tab.active'),
      );
      win.close();
    });
  }

  await test('a save conflict asks under the Save bar: Overwrite / Reload from disk / Keep editing', async () => {
    const ctx = h.makePage();
    const {win, posted, created} = ctx;
    await h.openDirtyContentTab(ctx);
    const conflict = () => {
      saveIntoConflict(win, posted);
      return fileQuestion(win, 'file-save-conflict-', 'notes.txt');
    };
    const sent = () => [
      h.ofType(posted, 'saveFile').length,
      h.ofType(posted, 'openFile').length,
    ];
    const t = conflict();
    assert.strictEqual(
      t.querySelector('.inline-question-text').textContent,
      'notes.txt changed on disk. Overwrite it with your edits, or reload it and lose them?',
    );
    assert.deepStrictEqual(
      Array.from(
        t.querySelectorAll('.inline-question-btn'),
        b => b.textContent,
      ),
      ['Overwrite', 'Reload from disk', 'Keep editing'],
    );
    const keep = h.questionButton(t, 'Keep editing');
    assert.strictEqual(
      win.document.activeElement,
      keep,
      'Keep editing focused',
    );

    // Keep editing and Escape answer neither: no save, no reload, and
    // the edits and the reason in the Save bar stay.
    h.click(win, keep);
    assert.strictEqual(h.all(win, '.inline-question').length, 0, 'closed');
    assert.deepStrictEqual(sent(), [1, 0], 'no save, no reload');
    conflict();
    h.key(win, win.document.activeElement, 'Escape');
    assert.strictEqual(h.all(win, '.inline-question').length, 0, 'closed');
    assert.deepStrictEqual(sent(), [2, 0], 'no save, no reload');
    assert.strictEqual(created[0].editor.getModel().getValue(), 'v1 edited');
    assert.strictEqual(
      win.document.querySelector('.content-save-status').textContent,
      'notes.txt changed on disk',
    );

    // Overwrite saves again, forced this time.
    h.click(win, h.questionButton(conflict(), 'Overwrite'));
    const forced = h.ofType(posted, 'saveFile').pop();
    assert.deepStrictEqual(sent(), [4, 0]);
    assert.deepStrictEqual([forced.force, forced.content], [true, 'v1 edited']);
    h.send(win, {
      type: 'fileSaved',
      token: forced.token,
      ok: true,
      version: 'ver-2',
    });
    assert.strictEqual(win.document.querySelector('.chat-tab-dirty'), null);

    // Reload from disk fetches the file; its reply replaces the edits.
    created[0].editor._type('v2 edited');
    h.click(win, h.questionButton(conflict(), 'Reload from disk'));
    assert.deepStrictEqual(sent(), [5, 1]);
    const [reload] = h.ofType(posted, 'openFile');
    assert.strictEqual(reload.path, '/shared/notes.txt');
    h.send(win, {
      type: 'fileContent',
      tabId: 'a1',
      token: reload.token,
      path: reload.path,
      name: 'notes.txt',
      content: 'disk v2',
      version: 'ver-3',
    });
    await h.sleep(0);
    assert.strictEqual(created[1].editor.getModel().getValue(), 'disk v2');
    assert.strictEqual(h.all(win, '.inline-question').length, 0);
    assert.strictEqual(h.all(win, '.kiss-notification').length, 0);
    win.close();
  });

  await test('Escape in a question beside the open Settings sheet closes the question only', () => {
    const {win, posted} = h.makePage();
    h.openExplorer(win, posted, FILE_ENTRIES);
    const sheet = h.byId(win, 'settings-panel');
    h.click(win, h.byId(win, 'settings-row'));
    h.runMenuItem(win, h.explorerRow(win, h.WD + '/foo.py'), 'Delete');
    const keep = h.questionButton(h.question(win, 'fs-delete'), 'Keep');
    assert.ok(sheet.classList.contains('open'), 'the sheet is open');
    assert.strictEqual(win.document.activeElement, keep);
    h.key(win, keep, 'Escape');
    assert.strictEqual(
      h.question(win, 'fs-delete'),
      null,
      'the question is closed',
    );
    assert.strictEqual(h.ofType(posted, 'fsAction').length, 0);
    assert.ok(sheet.classList.contains('open'), 'the sheet stays open');
    // Outside a question, the key is the sheet's again.
    h.key(win, win.document.activeElement, 'Escape');
    assert.ok(!sheet.classList.contains('open'), 'the next Escape closes it');
    win.close();
  });

  await test('a question is scrolled into view where the page can scroll to it', () => {
    const {win, posted} = h.makePage();
    // jsdom has no scrollIntoView (main.js skips the call there), so the
    // page gets one that records its receiver, as a browser's would
    // scroll to it.
    const scrolledTo = [];
    win.Element.prototype.scrollIntoView = function () {
      scrolledTo.push(this);
    };
    h.openExplorer(win, posted, FILE_ENTRIES);
    h.runMenuItem(win, h.explorerRow(win, h.WD + '/foo.py'), 'Delete');
    assert.ok(scrolledTo.includes(h.question(win, 'fs-delete')), 'buttons');
    h.click(win, h.questionButton(h.question(win, 'fs-delete'), 'Keep'));
    h.runMenuItem(win, h.explorerRow(win, h.WD + '/src'), 'Find in Folder...');
    assert.ok(scrolledTo.includes(h.question(win, 'find-in-folder')), 'text');
    win.close();
  });

  // The guard's throw from inside a click listener never reaches the test
  // (jsdom reports it and the dispatch returns), so the runner must fail
  // the test from the harness's call ledger instead.
  await test('a native dialog called from a DOM listener fails the test', () => {
    const {win} = h.makePage();
    const btn = win.document.getElementById('send-btn');
    const asksNatively = () => win.confirm('really?');
    btn.addEventListener('click', asksNatively);
    const inner = h.makeRunner();
    inner.test('(expected to fail) a listener calls window.confirm', () => {
      h.click(win, btn);
    });
    assert.strictEqual(inner.failed(), 1, 'the forbidden call failed the test');
    btn.removeEventListener('click', asksNatively);
    inner.test('(expected to pass) a plain click', () => h.click(win, btn));
    assert.strictEqual(inner.failed(), 1, 'the ledger was cleared per test');
    win.close();
  });

  // Any other exception a page listener leaves uncaught never reaches
  // the test either: the runner used to count the test as passed and the
  // suite ended with status 0.  The error is the failure of the test it
  // was thrown in, also when that test fails on its own, and one the
  // test handles itself (it provokes it on purpose) is not uncaught.
  await test('an exception a page leaves uncaught fails the test', () => {
    const res = runProbe(
      'const {win} = h.makePage();' +
        "const btn = win.document.getElementById('send-btn');" +
        "btn.addEventListener('click', () => { throw new Error('boom'); });" +
        "test('throws', () => h.click(win, btn));" +
        "test('fails', () => { h.click(win, btn); throw new Error('own'); });" +
        "test('quiet', () => {});" +
        "win.addEventListener('error', e => e.preventDefault());" +
        "test('handled', () => h.click(win, btn));" +
        'win.close();' +
        "report('probe');",
    );
    assert.strictEqual(res.status, 1, res.stdout + res.stderr);
    assert.match(
      res.stdout,
      /\u2717 throws\n {6}Error: uncaught page error:\nError: boom\n/,
    );
    assert.match(res.stdout, /\u2717 fails\n {6}Error: own\n/);
    assert.match(res.stdout, /\u2713 quiet\n/, 'the ledger is per test');
    assert.match(res.stdout, /\u2713 handled\n/);
    assert.match(res.stdout, /\nprobe: 2 passed, 2 failed\n$/);

    // Tests overlap: the error a timer of async test 'a' throws, while
    // 'a' is held and 'b' runs to its end, is a's, not b's.  One thrown
    // after its test ended, before report() or after it, used to leave
    // the exit status 0 behind '1 passed, 0 failed'.
    const overlap = runProbe(
      'const {win} = h.makePage();' +
        "const btn = win.document.getElementById('send-btn');" +
        "btn.addEventListener('click', () => { throw new Error('boom'); });" +
        '(async () => {' +
        ' let release;' +
        " const a = test('a', () => new Promise(done => { release = done;" +
        '  win.setTimeout(() => h.click(win, btn), 0); }));' +
        ' await h.sleep(5);' +
        " test('b', () => {});" +
        ' release(); await a;' +
        " report('probe'); })();",
    );
    assert.strictEqual(overlap.status, 1, overlap.stdout + overlap.stderr);
    assert.match(overlap.stdout, /\u2717 a\n {6}Error: uncaught page error:\nError: boom\n/);
    assert.match(overlap.stdout, /\u2713 b\n/, "a's error is not b's");
    const late = runProbe(
      'const {win} = h.makePage();' +
        "const btn = win.document.getElementById('send-btn');" +
        "btn.addEventListener('click', () => { throw new Error('boom'); });" +
        "test('arms', () => { win.setTimeout(() => h.click(win, btn), 0); });" +
        "report('probe');",
    );
    assert.strictEqual(late.status, 1, late.stdout + late.stderr);
    assert.match(
      late.stdout,
      /probe: 1 passed, 0 failed\n\nafter its test had ended, a page raised:\nError: boom\n/,
    );
    const beforeReport = runProbe(
      'const {win} = h.makePage();' +
        "const btn = win.document.getElementById('send-btn');" +
        "btn.addEventListener('click', () => { throw new Error('boom'); });" +
        "test('arms', () => { win.setTimeout(() => h.click(win, btn), 0); });" +
        // report() itself must fail the run: were it to return, the
        // probe would end with status 2.
        "h.sleep(5).then(() => { report('probe'); process.exit(2); });",
    );
    assert.strictEqual(beforeReport.status, 1, beforeReport.stdout + beforeReport.stderr);
    assert.match(
      beforeReport.stdout,
      /probe: 1 passed, 0 failed\n\nafter its test had ended, a page raised:\nError: boom\n/,
    );
  });

  // An async test still running when report() is called is not in the
  // totals yet: the failure it reports afterwards used to leave the exit
  // status 0.  report() exits the process, so the probe is a child.
  await test('report() fails while an async test is still running', () => {
    const res = runProbe(
      "test('late', () => h.sleep(20).then(() => { throw new Error('late'); }));" +
        "report('probe');",
    );
    assert.strictEqual(res.status, 1, res.stdout + res.stderr);
    assert.match(res.stdout, /probe: 1 async test\(s\) still running/);
    assert.doesNotMatch(res.stdout, /at exit/, 'report() said so already');
  });

  // A test whose promise never settles leaves the event loop empty, so
  // the suite awaiting it never reaches report(): the process used to end
  // with status 0 and no totals.  A test that settled, here by a
  // rejection, is not one of the running ones.
  await test('a test still running when the process ends fails it', () => {
    const res = runProbe(
      '(async () => {' +
        " await test('rejected', () => Promise.reject(new Error('no')));" +
        " await test('pending', () => new Promise(() => {}));" +
        " report('probe'); })();",
    );
    assert.strictEqual(res.status, 1, res.stdout + res.stderr);
    assert.match(
      res.stdout,
      /\n1 async test\(s\) still running at exit: pending\n$/,
    );
  });

  // The pages a suite records in `windows` are the runner's to close: a
  // failed test must not leave its page (and what it armed) behind, and
  // an async test keeps its page until its promise has settled, also
  // when another test ends meanwhile.
  await test('the runner closes the recorded pages after a test, pass or fail, never under a running one', () => {
    const res = runProbe(
      'const closed = [];' +
        'const pages = [];' +
        'const page = name => pages.push({close: () => closed.push(name)});' +
        'const r = h.makeRunner({windows: pages});' +
        "r.test('passes', () => { page('a'); });" +
        "r.test('fails', () => { page('b'); throw new Error('boom'); });" +
        "const pending = r.test('async', () => { page('c'); return Promise.resolve(); });" +
        "r.test('overlaps', () => { page('d'); });" +
        "console.log('early: ' + closed.join(','));" +
        "pending.then(() => console.log('late: ' + closed.join(',') + '; left: ' + pages.length));",
    );
    assert.match(res.stdout, /^early: a,b$/m, res.stdout + res.stderr);
    assert.match(
      res.stdout,
      /^late: a,b,d,c; left: 0$/m,
      res.stdout + res.stderr,
    );
  });

  report('ui_antipattern_dialogs');
}

main().catch(err => {
  console.error(err);
  process.exit(1);
});
