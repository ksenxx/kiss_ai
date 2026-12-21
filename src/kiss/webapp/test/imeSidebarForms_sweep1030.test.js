// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// End-to-end (jsdom) tests for Enter / Escape inside an IME composition
// in the side panel's text boxes (media/main.js).  The key that picks or
// drops a Japanese / Chinese / Korean candidate arrives as a keydown with
// `isComposing` or with keyCode 229 (Safari sends only the latter); it
// must neither submit nor cancel:
// * the Explorer's inline Rename / New File box;
// * a question that asks for text in place ("Find in Folder...", in the
//   folder's row: Enter submits, Escape cancels).
// The Schedule row editor's case is in sidebarPanels.test.js, whose
// coverage gate needs it.

'use strict';

const assert = require('assert');
const h = require('./ui_antipattern_harness');

const {test, report} = h.makeRunner();
const {IME_FORMS} = h;

function explorerPage() {
  const page = h.makePage();
  h.openExplorer(page.win, page.posted, [
    {name: 'a.txt', path: h.WD + '/a.txt', isDir: false},
    {name: 'dir', path: h.WD + '/dir', isDir: true},
  ]);
  return page;
}

function fsActions(posted, action) {
  return h.ofType(posted, 'fsAction').filter(m => m.action === action);
}

async function main() {
  await test('an IME Enter or Escape neither commits nor drops a rename', () => {
    const {win, posted} = explorerPage();
    h.runMenuItem(win, h.explorerRow(win, h.WD + '/a.txt'), 'Rename...');
    const input = win.document.querySelector('.explorer-row .explorer-input');
    assert.ok(input, 'the rename box is open');
    input.value = 'にほんご';
    for (const form of IME_FORMS) {
      h.key(win, input, 'Enter', form);
      h.key(win, input, 'Escape', form);
    }
    assert.strictEqual(fsActions(posted, 'rename').length, 0);
    assert.ok(input.isConnected, 'the box is still open');
    h.key(win, input, 'Enter');
    const renames = fsActions(posted, 'rename');
    assert.strictEqual(renames.length, 1, 'a plain Enter commits');
    assert.strictEqual(renames[0].dest, h.WD + '/にほんご');
    win.close();
  });

  await test('an IME Enter or Escape neither submits nor cancels a prompt', () => {
    const {win, posted} = explorerPage();
    const dir = h.explorerRow(win, h.WD + '/dir');
    h.runMenuItem(win, dir, 'Find in Folder...');
    const asked = h.question(win, 'find-in-folder');
    assert.ok(asked, 'the prompt is open');
    assert.strictEqual(asked.parentNode, dir, "in the folder's row");
    assert.strictEqual(
      h.all(win, '.kiss-notification').length,
      0,
      'not in the notification area',
    );
    const input = h.questionInput(asked);
    input.value = 'けんさく';
    for (const ime of IME_FORMS) {
      h.key(win, input, 'Enter', ime);
      h.key(win, input, 'Escape', ime);
    }
    assert.strictEqual(fsActions(posted, 'findInFolder').length, 0);
    assert.ok(asked.isConnected, 'the prompt is still open');
    assert.strictEqual(input.value, 'けんさく', 'with the text typed so far');
    h.key(win, input, 'Enter');
    const finds = fsActions(posted, 'findInFolder');
    assert.strictEqual(finds.length, 1, 'a plain Enter submits');
    assert.strictEqual(finds[0].query, 'けんさく');
    assert.strictEqual(h.question(win, 'find-in-folder'), null);
    win.close();
  });

  report('imeSidebarForms_sweep1030');
}

main().catch(err => {
  console.error(err);
  process.exit(1);
});
