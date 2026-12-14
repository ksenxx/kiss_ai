// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// End-to-end (jsdom) tests of what the page does with the chats, tasks
// and projects a daemon lists as its user's own (media/main.js, the
// item code inside the "sharing-coverage" fences): the real chat.html,
// main.js and projects.js over a recording transport.
//
// * A daemon states on each item it lists what its user may do with
//   it (`access`: "owner" for the user's own); an older one states
//   nothing, and its items are its user's own too.  Either way the
//   header of a chat has the pencil and the delete, a task that ended
//   has its delete, a project has its pin, every project is listed, a
//   click on a project's header starts a chat in it, and the tags of
//   the task on screen are edited.
// * jsdom has no popovers, so no menu of the Chats panel is open here:
//   a window that changes size finds none to close and leaves the
//   panel as it is.  That an open row menu closes then is tested in a
//   browser (src/kiss/tests/webapp/test_history_row_menu.py).

'use strict';

const assert = require('assert');
const {send, click, byId, ofType} = require('./simplify2_harness');
const {makeRunner} = require('./ui_antipattern_harness');
const {chatHeader} = require('./history_helpers');
const {
  windows,
  project,
  STREAM,
  openList,
  showTask,
  panelOf,
  shape,
} = require('./historyProjects_helpers');

const {test, report} = makeRunner({windows});

// The pages of this suite count for the gate of the "sharing-coverage"
// fences (sharing.coverage.js).
const PAGE_OPTS = {sourceUrl: {'main.js': 'sharing-main.js'}};

/**
 * What the panel of chat `chatId` offers the chat's owner: the pencil
 * and the delete of its header, and the delete of each of its tasks;
 * `access` is what the page noted of the chat.
 */
function ownerButtons(win, chatId) {
  const header = chatHeader(win, chatId);
  const group = header.parentElement;
  return {
    access: group.dataset.access,
    rename: !!header.querySelector('.history-chat-rename'),
    remove: !!header.querySelector('.sidebar-item-delete'),
    tasks: Array.from(
      group.querySelectorAll('.sidebar-item'),
      row => !!row.querySelector('.sidebar-item-delete'),
    ),
  };
}

/** The Tags row of the Task Info panel: its chips and its controls, by name. */
function tagsRow(win) {
  const row = byId(win, 'meta-tags');
  return {
    chips: Array.from(row.querySelectorAll('.meta-tag'), c => c.firstChild.data),
    controls: Array.from(row.querySelectorAll('button, select'), c =>
      c.getAttribute('aria-label'),
    ),
  };
}

test('what a daemon lists is its user\u2019s own, whether it says so or says nothing', () => {
  // Chat c1 and project p1 come with the `access` a daemon states for
  // its user's own; chat c4 and project p2 come without any.
  const stated = s => (s.id === 'c1' ? Object.assign({}, s, {access: 'owner'}) : s);
  const {win} = openList(
    [project('p1', 'Paper', {access: 'owner'}), project('p2', 'Site')],
    {},
    STREAM.map(stated),
    PAGE_OPTS,
  );
  assert.deepStrictEqual(ownerButtons(win, 'c1'), {
    access: 'owner',
    rename: true,
    remove: true,
    tasks: [true, true],
  });
  assert.deepStrictEqual(ownerButtons(win, 'c4'), {
    access: '',
    rename: true,
    remove: true,
    tasks: [true],
  });
  // Both projects are listed, each with its pin.
  for (const [id, access] of [
    ['p1', 'owner'],
    ['p2', ''],
  ]) {
    const panel = panelOf(win, id);
    assert.ok(panel, 'project ' + id + ' is listed');
    assert.strictEqual(panel.dataset.access, access);
    assert.ok(panel.querySelector('.history-project-pin'), id + ' has its pin');
  }
  // A click on the header of either starts a chat in the project.
  for (const id of ['p1', 'p2']) {
    click(win, panelOf(win, id).querySelector('.history-project-header'));
    assert.strictEqual(byId(win, 'chat-project').value, id);
  }
});

test('the tags of the task on screen are its user\u2019s to edit', () => {
  const {win, posted} = openList([], {}, STREAM, PAGE_OPTS);
  showTask(win, 'c4', 14);
  send(win, {
    type: 'taskTags',
    taskId: '14',
    tags: ['work', 'coding'],
    allTags: ['work', 'coding', 'review'],
    editable: true,
  });
  assert.deepStrictEqual(tagsRow(win), {
    chips: ['work', 'coding'],
    controls: ['Remove tag work', 'Remove tag coding', 'Add a tag'],
  });
  click(win, byId(win, 'meta-tags').querySelector('.meta-tag-remove[data-tag="work"]'));
  assert.deepStrictEqual(
    ofType(posted, 'setTaskTags').map(m => m.tags),
    [['coding']],
  );
});

test('a window that changes size finds no menu of the Chats panel to close, and the panel stays as it is', () => {
  const {win, posted} = openList([project('p1', 'Paper')], {}, STREAM, PAGE_OPTS);
  const before = shape(win);
  const from = posted.length;
  win.dispatchEvent(new win.Event('resize'));
  assert.deepStrictEqual(shape(win), before);
  assert.strictEqual(posted.length, from, 'nothing was asked of the daemon');
  assert.ok(byId(win, 'sidebar').classList.contains('open'), 'the panel stays');
});

report('historyOwnItems');
