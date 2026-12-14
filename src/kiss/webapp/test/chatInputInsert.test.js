// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

/* global require */

'use strict';

// End-to-end (jsdom) tests of window.KissChatInput.insertAtCursor
// (media/main.js): another script of the page puts a text into the
// text box of the agent's chat where its caret stands, or stood when
// the box last had the focus.  The real main.js runs over a recording
// transport.

const assert = require('assert');
const {
  makePage,
  byId,
  typeInto,
  stubRaf,
  stubMonaco,
  send,
} = require('./simplify2_harness');
const {makeRunner} = require('./ui_antipattern_harness');

const TASK = 'Fix the build';
// The runner closes a test's pages when it has ended.
const windows = [];
const {test, report} = makeRunner({windows});

/**
 * A chat page with *text* in the text box and what is typed from
 * *start* to *end* selected (the caret at *start* when they are one).
 */
function pageWith(text, start, end = start) {
  const {win} = makePage({beforeScripts: stubRaf});
  windows.push(win);
  const box = byId(win, 'task-input');
  typeInto(win, box, text);
  box.setSelectionRange(start, end);
  return {win, box};
}

/** What the box holds once TASK is inserted, with `|` where its caret stands. */
function inserted({win, box}) {
  win.KissChatInput.insertAtCursor(TASK);
  assert.strictEqual(box.selectionStart, box.selectionEnd);
  assert.strictEqual(win.document.activeElement, box);
  const caret = box.selectionStart;
  return box.value.slice(0, caret) + '|' + box.value.slice(caret);
}

test('a text goes where the caret stands, a space apart from the words it would touch', () => {
  assert.strictEqual(inserted(pageWith('', 0)), TASK + '|');
  assert.strictEqual(inserted(pageWith('alpha', 5)), 'alpha ' + TASK + '|');
  assert.strictEqual(inserted(pageWith('beta', 0)), TASK + ' |beta');
  assert.strictEqual(
    inserted(pageWith('alpha beta', 5)),
    'alpha ' + TASK + '| beta',
  );
  assert.strictEqual(inserted(pageWith('one\n', 4)), 'one\n' + TASK + '|');
});

test('what is selected stays: the text goes in after it', () => {
  assert.strictEqual(
    inserted(pageWith('alpha beta gamma', 6, 10)),
    'alpha beta ' + TASK + '| gamma',
  );
});

test('a box that is folded away unfolds for the text', () => {
  const page = pageWith('alpha', 5);
  const area = byId(page.win, 'input-area');
  byId(page.win, 'input-drawer-btn').click();
  assert.ok(area.classList.contains('drawer-collapsed'));
  assert.strictEqual(inserted(page), 'alpha ' + TASK + '|');
  assert.ok(!area.classList.contains('drawer-collapsed'));
});

test('a box that lost the focus takes the text where its caret stood, and is told as of typing', () => {
  const page = pageWith('alpha beta', 5);
  page.box.focus();
  page.box.blur();
  assert.notStrictEqual(page.win.document.activeElement, page.box);
  assert.strictEqual(inserted(page), 'alpha ' + TASK + '| beta');
  // An empty box shows its Clear button once it holds the text: the
  // box heard an `input` event, as it does of a key.
  const empty = pageWith('', 0);
  const clear = byId(empty.win, 'input-clear-btn');
  assert.strictEqual(clear.style.display, 'none');
  inserted(empty);
  assert.strictEqual(clear.style.display, '');
});

test('with a file on screen in place of the chat, the chat comes back and takes the text', () => {
  // A phone shows a file of the chat in its place: the box is hidden
  // then.
  const {win} = makePage({
    bodyClass: 'remote-chat',
    extraScripts: ['contentContextMenu.js'],
    beforeScripts: w => {
      stubRaf(w);
      stubMonaco(w);
    },
  });
  windows.push(win);
  const box = byId(win, 'task-input');
  const chat = win._testApi.getActiveTabId();
  typeInto(win, box, 'alpha');
  box.setSelectionRange(2, 2);
  send(win, {
    type: 'fileContent',
    tabId: chat,
    path: '/w/a.txt',
    name: 'a.txt',
    content: 'text',
    version: 'v1',
  });
  const file = win._testApi.openTabs().find(t => t.contentPath === '/w/a.txt');
  win._testApi.switchToTab(file.id);
  assert.ok(win.document.body.classList.contains('content-tab-open'));

  // The chat the file belongs to is on screen again, and the text
  // stands where the caret stood in what was typed there.
  win.KissChatInput.insertAtCursor(TASK);
  assert.strictEqual(win._testApi.getActiveTabId(), chat);
  assert.ok(!win.document.body.classList.contains('content-tab-open'));
  assert.strictEqual(box.value, 'al ' + TASK + ' pha');
  assert.strictEqual(box.selectionStart, 4 + TASK.length);
  assert.strictEqual(win.document.activeElement, box);
});

report('chatInputInsert');
