// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// End-to-end (jsdom) tests of sharing in the Chats list (media/main.js,
// "sharing-coverage"): the real chat.html, main.js and projects.js over
// a recording transport.
//
// * The menu of a task, of a chat and of a project the daemon says is
//   the user's (`access: "owner"`) has a Share line.  It opens a
//   dialog inside the menu: a box for the address of a user over the
//   list of the users the item can be shared with, the access to give
//   (Read-only or Full), Share and Close, and the users the item is
//   shared with, each with its access and a cross.
// * Opening the dialog asks the daemon who the item is shared with
//   (`getShares`); Share, another access for a user and a cross send
//   `setShare` (`mode: ""` ends the share).  Every command names the
//   item (`kind`, `id`), goes to the item's machine and carries the
//   dialog's `token`; the daemon's `shares` answer paints the dialog,
//   and an answer to another dialog is ignored.
// * A shared row carries a mark that says with how many users the
//   user shares it, or who shared it with the user and how; the last
//   line of its menu says the same.  An item another user shared has
//   none of the owner's lines (star, pin, rename, delete, Share).
//
// jsdom has no popovers: the open menu around the dialog (typing in
// it, and its closing with the dialog on Close, Escape and a click
// outside) is tested in real Chromium
// (src/kiss/tests/webapp/test_sharing.py).  The project panels are
// part of the projects gate (historyProjects.test.js), the Sharing
// filter has historySharingFilter.test.js and the read-only tab
// sharedTab.test.js.

'use strict';

const assert = require('assert');
const {
  makePage,
  send,
  click,
  typeInto,
  plain,
} = require('./simplify2_harness');
const {makeRunner, key} = require('./ui_antipattern_harness');
const {
  finishedSession,
  machineSession,
  sendHistory,
  rowByTitle,
  chatHeader,
} = require('./history_helpers');

const windows = [];
const {test, report} = makeRunner({windows});

const ALICE = 'alice@example.com';
const BOB = 'bob@example.com';
const CAROL = 'carol@example.com';
const DAVE = 'dave@example.org';
const USERS = [ALICE, BOB, CAROL, DAVE];

/** A finished row of the user's own: the daemon says so. */
function own(id, title, extra) {
  return finishedSession(
    id,
    title,
    Object.assign({access: 'owner', shared_by: '', shared_with: 0}, extra),
  );
}

/** A page with the Chats panel open that lists `sessions`. */
function openList(sessions, opts) {
  const page = makePage(
    Object.assign(
      {
        bodyClass: 'remote-chat',
        extraScripts: ['projects.js'],
        sourceUrl: 'sharing-main.js',
      },
      opts,
    ),
  );
  windows.push(page.win);
  page.win.document.getElementById('sidebar').classList.add('open');
  send(page.win, {type: 'configData', config: {work_dir: '/w'}, apiKeys: {}});
  sendHistory(page.win, page.posted, sessions);
  return page;
}

/** The menu of a task row, a chat header or a project header. */
function menuOf(el) {
  return el.querySelector(':scope > .sidebar-item-actions');
}

/** The names of the lines a menu's buttons draw, top to bottom. */
function lines(menu) {
  return Array.from(menu.querySelectorAll(':scope > button'), b =>
    b.getAttribute('aria-label'),
  );
}

/** The Share line of a menu, or null. */
function shareLine(menu) {
  return menu.querySelector(':scope > .sidebar-item-share');
}

/** The share dialog on the page, or null. */
function dialog(win) {
  return win.document.querySelector('.sidebar-share-form');
}

/** Press the Share line of `menu`; the dialog it opens. */
function openDialog(win, menu) {
  click(win, shareLine(menu));
  const form = dialog(win);
  assert.strictEqual(form.parentElement, menu, 'the dialog is in its menu');
  return form;
}

/** The page's share commands, as plain objects. */
function commands(posted, from) {
  return plain(
    posted
      .slice(from || 0)
      .filter(m => m && (m.type === 'getShares' || m.type === 'setShare')),
  );
}

/**
 * The daemon's answer to the share command `req`: `shares` and the
 * users the item can be shared with, plus `extra` (an `error`, say).
 */
function answerTo(win, req, shares, extra) {
  send(
    win,
    Object.assign(
      {
        type: 'shares',
        kind: req.kind,
        id: req.id,
        token: req.token,
        shares: shares,
        users: USERS,
      },
      extra,
    ),
  );
}

/** The daemon's answer to the page's last share command (answerTo). */
function answer(win, posted, shares, extra) {
  answerTo(win, commands(posted).pop(), shares, extra);
}

/** The dialog's box. */
function box(form) {
  return form.elements.grantee;
}

/** The users listed under the box. */
function listed(form) {
  return Array.from(form.querySelectorAll('.sidebar-share-user'), o => o.textContent);
}

/** The listed user Enter would choose, or null. */
function marked(form) {
  const option = form.querySelector('.sidebar-share-user[aria-selected="true"]');
  return option ? option.textContent : null;
}

/** What the list of users says while it lists none ('' while it lists some). */
function listNote(form) {
  const note = form.querySelector('.sidebar-share-users > .sidebar-share-note');
  return note.hidden ? '' : note.textContent;
}

/** The users the dialog says the item is shared with: [address, access]. */
function granted(form) {
  return Array.from(form.querySelectorAll('.sidebar-share-row'), row => [
    row.querySelector('.sidebar-share-grantee').textContent,
    row.querySelector('.sidebar-share-row-mode').value,
  ]);
}

/** The heading of the dialog's list of shares. */
function grantedNote(form) {
  return form.querySelector('.sidebar-share-list > .sidebar-inline-form-label')
    .textContent;
}

/** The dialog's error line ('' while it says nothing). */
function errorOf(form) {
  const line = form.querySelector('.sidebar-share-error');
  assert.strictEqual(line.getAttribute('role'), 'alert');
  return line.hidden ? '' : line.textContent;
}

/** The dialog's Share and Close buttons. */
function shareButton(form) {
  return form.querySelector('.sidebar-inline-form-save');
}

function closeButton(form) {
  return form.querySelector('[data-inline-cancel]');
}

/** The accesses the dialog offers: [value, chosen, name, what it gives]. */
function modeLines(form) {
  return Array.from(form.querySelectorAll('.sidebar-share-mode'), line => [
    line.querySelector('input').value,
    line.querySelector('input').checked,
    line.querySelector('.sidebar-share-mode-name').textContent,
    line.querySelector('.sidebar-share-mode-note').textContent,
  ]);
}

// What the dialog says under each access, in full: what they add up to
// is what the daemon lets the other user do.
const READ_GIVES = 'They can open and follow it.';
const FILES = ' The programs their messages start can change the files in its folder.';
const FULL_GIVES = 'They can also send messages to it and stop a running task.' + FILES;
const FULL_GIVES_PROJECT =
  'They can also send messages to it, start new chats in it and stop a running task.' +
  FILES;

/** The radio button of the access `mode` ('read' or 'full'). */
function modeRadio(form, mode) {
  return form.querySelector('input[name="mode"][value="' + mode + '"]');
}

/** The select (`cls` 'sidebar-share-row-mode') or cross ('sidebar-share-remove') of `user`. */
function rowControl(form, cls, user) {
  return Array.from(form.getElementsByClassName(cls)).find(
    el => el.dataset.grantee === user,
  );
}

/** The mark of a shared row, chat or project: its text, or '' without one on show. */
function markOf(el) {
  const mark = el.querySelector(':scope > .sidebar-item-shared');
  if (!mark || mark.hidden) return '';
  assert.strictEqual(mark.getAttribute('role'), 'img');
  assert.strictEqual(mark.dataset.tooltip, mark.getAttribute('aria-label'));
  return mark.getAttribute('aria-label');
}

/** The last line of a menu, which says who the item is shared with ('' without one on show). */
function sharingLine(menu) {
  const line = menu.querySelector(':scope > .sidebar-item-sharing');
  return !line || line.hidden ? '' : line.textContent;
}

test('Share is offered on the user’s own task, chat and project, and its dialog asks the daemon who the item is shared with', () => {
  const {win, posted} = openList([own(1, 'my task')]);
  const doc = win.document;
  const row = rowByTitle(win, 'my task');
  const rowMenu = menuOf(row);
  assert.deepStrictEqual(lines(rowMenu), [
    'Favourite task',
    'Pin task',
    'Copy task to clipboard',
    'Share',
    'Delete task',
  ]);
  assert.strictEqual(row.dataset.access, 'owner');

  // The task: the dialog takes the menu's place.
  let form = openDialog(win, rowMenu);
  assert.ok(rowMenu.classList.contains('sharing'));
  assert.deepStrictEqual(commands(posted), [
    {type: 'getShares', kind: 'task', id: 'task-1', token: 'share-1'},
  ]);
  const title = form.querySelector('.sidebar-share-title');
  assert.strictEqual(title.textContent, 'Share task');
  assert.strictEqual(form.getAttribute('aria-labelledby'), title.id);
  assert.strictEqual(doc.activeElement, box(form), 'the keyboard is in the box');
  assert.strictEqual(box(form).getAttribute('aria-label'), 'Share with (e-mail address)');
  assert.strictEqual(box(form).getAttribute('role'), 'combobox');
  assert.strictEqual(
    doc.getElementById(box(form).getAttribute('aria-controls')).getAttribute('role'),
    'listbox',
  );
  assert.deepStrictEqual(
    [listNote(form), grantedNote(form), errorOf(form)],
    ['Loading...', 'Loading...', ''],
  );
  // Read-only is the access a share gives unless the user says more,
  // and each access says all that it gives.
  assert.deepStrictEqual(modeLines(form), [
    ['read', true, 'Read-only', READ_GIVES],
    ['full', false, 'Full', FULL_GIVES],
  ]);
  assert.strictEqual(shareButton(form).textContent, 'Share');
  assert.strictEqual(shareButton(form).type, 'submit');

  answer(win, posted, []);
  assert.deepStrictEqual(listed(form), USERS);
  assert.strictEqual(box(form).getAttribute('aria-expanded'), 'true');
  assert.strictEqual(form.querySelector('.sidebar-share-users').dataset.rows, '3');
  assert.deepStrictEqual(
    [listNote(form), grantedNote(form), marked(form)],
    ['', 'Not shared with anyone yet', null],
  );

  // Close takes the dialog out of the menu, which has its lines for
  // the next time it opens: it closes with its dialog (the browser's
  // doing: test_sharing.py), so no line of it is given the keyboard.
  click(win, closeButton(form));
  assert.strictEqual(dialog(win), null);
  assert.ok(!rowMenu.classList.contains('sharing'));
  assert.notStrictEqual(doc.activeElement, shareLine(rowMenu));

  // The chat, from its header's menu.
  const header = chatHeader(win, 'chat-1');
  assert.deepStrictEqual(lines(menuOf(header)), [
    'Favourite chat',
    'Pin chat',
    'Edit the chat summary',
    'Share',
    'Delete chat',
  ]);
  let from = posted.length;
  form = openDialog(win, menuOf(header));
  assert.strictEqual(form.querySelector('.sidebar-share-title').textContent, 'Share chat');
  assert.strictEqual(modeLines(form)[1][3], FULL_GIVES);
  assert.deepStrictEqual(commands(posted, from), [
    {type: 'getShares', kind: 'chat', id: 'chat-1', token: 'share-2'},
  ]);
  click(win, closeButton(form));

  // The project, from its panel's menu: a project is this daemon's.
  send(win, {
    type: 'projects',
    projects: [
      {
        id: 'p1',
        name: 'Paper',
        description: '',
        settings: {},
        isPinned: false,
        createdAt: 1,
        updatedAt: 1,
        access: 'owner',
        sharedBy: '',
        sharedWith: 0,
      },
    ],
    chatProjects: {},
  });
  sendHistory(win, posted, [own(1, 'my task')]);
  const panelMenu = menuOf(doc.querySelector('.history-project > .history-project-header'));
  assert.deepStrictEqual(lines(panelMenu), ['Pin project', 'Project settings', 'Share']);
  from = posted.length;
  form = openDialog(win, panelMenu);
  assert.strictEqual(form.querySelector('.sidebar-share-title').textContent, 'Share project');
  // Full access to a project also lets the other user start chats in it.
  assert.deepStrictEqual(modeLines(form), [
    ['read', true, 'Read-only', READ_GIVES],
    ['full', false, 'Full', FULL_GIVES_PROJECT],
  ]);
  assert.deepStrictEqual(commands(posted, from), [
    {type: 'getShares', kind: 'project', id: 'p1', token: 'share-3'},
  ]);
});

test('the commands of a task and a chat of another machine go to that machine', () => {
  const remote = Object.assign(machineSession(7, 'far task', 'lab'), {access: 'owner'});
  const {win, posted} = openList([remote]);
  let form = openDialog(win, menuOf(rowByTitle(win, 'far task')));
  answer(win, posted, []);
  typeInto(win, box(form), BOB);
  click(win, shareButton(form));
  assert.deepStrictEqual(commands(posted), [
    {type: 'getShares', kind: 'task', id: 'task-7', token: 'share-1', machine: 'lab'},
    {
      type: 'setShare',
      kind: 'task',
      id: 'task-7',
      token: 'share-1-add',
      grantee: BOB,
      mode: 'read',
      machine: 'lab',
    },
  ]);
  const from = posted.length;
  form = openDialog(win, menuOf(chatHeader(win, 'chat-7')));
  assert.deepStrictEqual(commands(posted, from), [
    {type: 'getShares', kind: 'chat', id: 'chat-7', token: 'share-2', machine: 'lab'},
  ]);
});

test('typing filters the users; Enter or a click takes one into the box, and an address typed in full is shared with as it is', () => {
  const {win, posted} = openList([own(1, 'my task')]);
  const form = openDialog(win, menuOf(rowByTitle(win, 'my task')));
  answer(win, posted, []);
  const from = posted.length;

  // A part of an address: its matches, the first at hand for Enter.
  typeInto(win, box(form), ' EXAMPLE.com ');
  assert.deepStrictEqual(listed(form), [ALICE, BOB, CAROL]);
  assert.strictEqual(marked(form), ALICE);
  assert.strictEqual(
    box(form).getAttribute('aria-activedescendant'),
    form.querySelector('.sidebar-share-user[aria-selected="true"]').id,
  );
  // The list keeps its height whatever the box filters out.
  assert.strictEqual(form.querySelector('.sidebar-share-users').dataset.rows, '3');

  // Down and Up walk the list; Up from the first user leaves it.
  assert.strictEqual(key(win, box(form), 'ArrowDown'), false);
  assert.strictEqual(marked(form), BOB);
  key(win, box(form), 'ArrowDown');
  key(win, box(form), 'ArrowDown');
  assert.strictEqual(marked(form), CAROL, 'Down stops at the last user');
  key(win, box(form), 'ArrowUp');
  key(win, box(form), 'ArrowUp');
  assert.strictEqual(marked(form), ALICE);
  assert.strictEqual(key(win, box(form), 'ArrowUp'), false);
  assert.strictEqual(marked(form), null);
  assert.strictEqual(box(form).hasAttribute('aria-activedescendant'), false);
  key(win, box(form), 'ArrowUp');
  assert.strictEqual(marked(form), null, 'Up stops at the box');

  // Enter takes the marked user into the box and shares nothing yet:
  // a whole address is the user's word, and no user is marked under it.
  key(win, box(form), 'ArrowDown');
  key(win, box(form), 'ArrowDown');
  assert.strictEqual(key(win, box(form), 'Enter'), false);
  assert.strictEqual(box(form).value, BOB);
  assert.deepStrictEqual([listed(form), marked(form)], [[BOB], null]);
  assert.deepStrictEqual(commands(posted, from), []);
  // Any other key is the box's own.
  assert.strictEqual(key(win, box(form), 'a'), true);

  // A click takes a user into the box too, and the box keeps the keyboard.
  typeInto(win, box(form), 'dave');
  assert.deepStrictEqual([listed(form), marked(form)], [[DAVE], DAVE]);
  const option = form.querySelector('.sidebar-share-user');
  const press = new win.MouseEvent('mousedown', {bubbles: true, cancelable: true});
  option.dispatchEvent(press);
  assert.ok(press.defaultPrevented, 'a press in the list leaves the focus in the box');
  click(win, option);
  assert.strictEqual(box(form).value, DAVE);
  // A click between the users takes nothing.
  click(win, form.querySelector('.sidebar-share-user-list'));
  assert.strictEqual(box(form).value, DAVE);

  // Nobody matches: the list says so, in the room it had.
  typeInto(win, box(form), 'zed');
  assert.deepStrictEqual(
    [listed(form), listNote(form), box(form).getAttribute('aria-expanded')],
    [[], 'No matching user', 'false'],
  );
  assert.strictEqual(form.querySelector('.sidebar-share-users').dataset.rows, '3');
  key(win, box(form), 'ArrowDown');
  assert.strictEqual(marked(form), null);

  // An address the list does not hold is still the user's to share
  // with, in the access chosen: the daemon decides.
  typeInto(win, box(form), 'Zed@Example.com');
  click(win, modeRadio(form, 'full'));
  assert.strictEqual(key(win, box(form), 'Enter'), false);
  assert.deepStrictEqual(commands(posted, from), [
    {
      type: 'setShare',
      kind: 'task',
      id: 'task-1',
      token: 'share-1-add',
      grantee: 'zed@example.com',
      mode: 'full',
    },
  ]);
});

test('Share is spent until the daemon answers; the answer lists the share and frees the box, a refusal says why', () => {
  const {win, posted} = openList([own(1, 'my task')]);
  const form = openDialog(win, menuOf(rowByTitle(win, 'my task')));
  answer(win, posted, []);
  let from = posted.length;

  typeInto(win, box(form), BOB);
  click(win, shareButton(form));
  assert.strictEqual(commands(posted, from).length, 1);
  assert.strictEqual(shareButton(form).disabled, true);
  // Neither Enter nor a second submit sends the share again.
  key(win, box(form), 'Enter');
  form.dispatchEvent(new win.Event('submit', {cancelable: true}));
  assert.strictEqual(commands(posted, from).length, 1);

  answer(win, posted, [{grantee: BOB, mode: 'read'}]);
  assert.strictEqual(shareButton(form).disabled, false);
  assert.strictEqual(box(form).value, '', 'the box is free for the next address');
  assert.deepStrictEqual(
    [granted(form), grantedNote(form), errorOf(form)],
    [[[BOB, 'read']], 'Shared with', ''],
  );
  assert.deepStrictEqual(listed(form), USERS);
  const select = rowControl(form, 'sidebar-share-row-mode', BOB);
  assert.strictEqual(select.getAttribute('aria-label'), 'Access of ' + BOB);
  assert.deepStrictEqual(
    Array.from(select.options, o => [o.value, o.textContent]),
    [
      ['read', 'Read-only'],
      ['full', 'Full'],
    ],
  );
  assert.strictEqual(
    rowControl(form, 'sidebar-share-remove', BOB).getAttribute('aria-label'),
    'Stop sharing with ' + BOB,
  );

  // A refusal: the address stays in the box, the reason under it.
  from = posted.length;
  typeInto(win, box(form), 'eve@elsewhere.net');
  form.dispatchEvent(new win.Event('submit', {cancelable: true}));
  assert.strictEqual(commands(posted, from).length, 1);
  answer(win, posted, [{grantee: BOB, mode: 'read'}], {
    error: 'eve@elsewhere.net is not a user of this machine.',
  });
  assert.strictEqual(box(form).value, 'eve@elsewhere.net');
  assert.strictEqual(errorOf(form), 'eve@elsewhere.net is not a user of this machine.');
  assert.strictEqual(shareButton(form).disabled, false);
  assert.deepStrictEqual(granted(form), [[BOB, 'read']]);

  // What the user typed while the answer was on its way stays too, and
  // the next Share takes the old reason away.
  typeInto(win, box(form), CAROL);
  click(win, shareButton(form));
  assert.strictEqual(errorOf(form), '');
  typeInto(win, box(form), 'da');
  answer(win, posted, [
    {grantee: BOB, mode: 'read'},
    {grantee: CAROL, mode: 'read'},
  ]);
  assert.strictEqual(box(form).value, 'da');
  assert.deepStrictEqual(granted(form), [
    [BOB, 'read'],
    [CAROL, 'read'],
  ]);

  // An answer that names neither users nor shares (an older daemon's
  // refusal) leaves both lists as they are.
  const req = commands(posted).pop();
  send(win, {type: 'shares', kind: req.kind, id: req.id, token: req.token, error: 'No.'});
  assert.strictEqual(errorOf(form), 'No.');
  assert.deepStrictEqual(listed(form), [DAVE]);
  assert.strictEqual(granted(form).length, 2);
});

test('only the answer to Share frees the box: the answer to another command of the dialog does not pass for it', () => {
  const {win, posted} = openList([own(1, 'my task')]);
  const form = openDialog(win, menuOf(rowByTitle(win, 'my task')));
  const eve = 'eve@elsewhere.net';
  const refusal = eve + ' is not a user of this machine.';
  const waiting = () => [shareButton(form).disabled, box(form).value];

  // Share is pressed before the daemon has said who the task is shared
  // with.  That list comes first: Share still waits, the address stays.
  typeInto(win, box(form), eve);
  click(win, shareButton(form));
  const [list, share] = commands(posted);
  assert.deepStrictEqual([list.type, share.type], ['getShares', 'setShare']);
  answerTo(win, list, [{grantee: BOB, mode: 'read'}]);
  assert.deepStrictEqual(waiting(), [true, eve]);
  assert.deepStrictEqual(granted(form), [[BOB, 'read']]);
  // The daemon then refuses the address: it is in the box still.
  answerTo(win, share, [{grantee: BOB, mode: 'read'}], {error: refusal});
  assert.deepStrictEqual(waiting(), [false, eve]);
  assert.strictEqual(errorOf(form), refusal);

  // Another access for Bob is on its way when Share is pressed: its
  // answer is not the answer to Share either.
  const from = posted.length;
  const select = rowControl(form, 'sidebar-share-row-mode', BOB);
  select.value = 'full';
  select.dispatchEvent(new win.Event('change', {bubbles: true}));
  typeInto(win, box(form), CAROL);
  click(win, shareButton(form));
  const [change, add] = commands(posted, from);
  answerTo(win, change, [{grantee: BOB, mode: 'full'}]);
  assert.deepStrictEqual(waiting(), [true, CAROL]);
  answerTo(win, add, [
    {grantee: BOB, mode: 'full'},
    {grantee: CAROL, mode: 'read'},
  ]);
  assert.deepStrictEqual(waiting(), [false, '']);
  assert.deepStrictEqual(granted(form), [
    [BOB, 'full'],
    [CAROL, 'read'],
  ]);
});

test('the access of a user the item is shared with can be changed and the share ended; the keyboard stays where it was', () => {
  const {win, posted} = openList([own(1, 'my task', {shared_with: 2})]);
  const doc = win.document;
  const form = openDialog(win, menuOf(rowByTitle(win, 'my task')));
  answer(win, posted, [
    {grantee: BOB, mode: 'read'},
    {grantee: CAROL, mode: 'full'},
  ]);
  assert.deepStrictEqual(granted(form), [
    [BOB, 'read'],
    [CAROL, 'full'],
  ]);
  let from = posted.length;

  // Another access for Carol.
  let select = rowControl(form, 'sidebar-share-row-mode', CAROL);
  select.focus();
  select.value = 'read';
  select.dispatchEvent(new win.Event('change', {bubbles: true}));
  assert.deepStrictEqual(commands(posted, from), [
    {
      type: 'setShare',
      kind: 'task',
      id: 'task-1',
      token: 'share-1',
      grantee: CAROL,
      mode: 'read',
    },
  ]);
  answer(win, posted, [
    {grantee: BOB, mode: 'read'},
    {grantee: CAROL, mode: 'read'},
  ]);
  // The list is built anew: the keyboard is on Carol's select still.
  assert.notStrictEqual(rowControl(form, 'sidebar-share-row-mode', CAROL), select);
  select = rowControl(form, 'sidebar-share-row-mode', CAROL);
  assert.strictEqual(doc.activeElement, select);
  assert.strictEqual(select.value, 'read');

  // The cross ends Bob's share; a click beside it does nothing.
  from = posted.length;
  click(win, form.querySelector('.sidebar-share-grantee'));
  assert.deepStrictEqual(commands(posted, from), []);
  const cross = rowControl(form, 'sidebar-share-remove', BOB);
  cross.focus();
  click(win, cross.querySelector('svg'));
  assert.deepStrictEqual(commands(posted, from), [
    {
      type: 'setShare',
      kind: 'task',
      id: 'task-1',
      token: 'share-1',
      grantee: BOB,
      mode: '',
    },
  ]);
  answer(win, posted, [{grantee: CAROL, mode: 'read'}]);
  assert.deepStrictEqual(granted(form), [[CAROL, 'read']]);
  // Bob's cross is gone: the keyboard goes to the box.
  assert.strictEqual(doc.activeElement, box(form));

  // The last share ended, with the keyboard elsewhere in the dialog.
  click(win, rowControl(form, 'sidebar-share-remove', CAROL));
  answer(win, posted, []);
  assert.deepStrictEqual(
    [granted(form), grantedNote(form)],
    [[], 'Not shared with anyone yet'],
  );
  assert.strictEqual(doc.activeElement, box(form));
});

test('an answer to another dialog is ignored', () => {
  const {win, posted} = openList([own(1, 'my task'), own(2, 'other task')]);
  const shares = [{grantee: BOB, mode: 'read'}];
  // No dialog is open.
  send(win, {type: 'shares', kind: 'task', id: 'task-1', token: 'share-1', shares, users: USERS});
  assert.strictEqual(dialog(win), null);

  const form = openDialog(win, menuOf(rowByTitle(win, 'my task')));
  const mine = {type: 'shares', kind: 'task', id: 'task-1', token: 'share-1', shares, users: USERS};
  for (const other of [
    {kind: 'chat'},
    {id: 'task-2'},
    {token: 'share-0'},
    {token: undefined},
  ]) {
    send(win, Object.assign({}, mine, other));
    assert.deepStrictEqual(
      [listed(form), granted(form), listNote(form)],
      [[], [], 'Loading...'],
      JSON.stringify(other),
    );
  }
  // The daemon may name a task by its number.
  send(win, mine);
  assert.deepStrictEqual(granted(form), [[BOB, 'read']]);

  // Share pressed on another row: one dialog at a time, and the answer
  // to the dialog that went is not the new one's.
  const second = openDialog(win, menuOf(rowByTitle(win, 'other task')));
  assert.strictEqual(win.document.querySelectorAll('.sidebar-share-form').length, 1);
  assert.ok(!menuOf(rowByTitle(win, 'my task')).classList.contains('sharing'));
  assert.deepStrictEqual(commands(posted).pop(), {
    type: 'getShares',
    kind: 'task',
    id: 'task-2',
    token: 'share-2',
  });
  send(win, mine);
  assert.deepStrictEqual([granted(second), listNote(second)], [[], 'Loading...']);
  send(win, {type: 'shares', kind: 'task', id: 'task-2', token: 'share-2', shares: [], users: []});
  // The owner of a machine nobody else may sign in to.
  assert.deepStrictEqual(
    [listed(second), listNote(second), second.querySelector('.sidebar-share-users').dataset.rows],
    [[], 'No other users yet', '1'],
  );
});

test('what is no address is not sent, and nothing is sent while the daemon is away', () => {
  const {win, posted} = openList([own(1, 'my task')]);
  const form = openDialog(win, menuOf(rowByTitle(win, 'my task')));
  answer(win, posted, [{grantee: BOB, mode: 'read'}]);
  const from = posted.length;

  for (const text of ['', 'carol', 'carol@', 'a b@example.com']) {
    typeInto(win, box(form), text);
    // Under a part of an address Enter takes the first match instead.
    click(win, shareButton(form));
    assert.strictEqual(errorOf(form), 'That is not an e-mail address.', text);
  }
  assert.deepStrictEqual(commands(posted, from), []);

  // The daemon away: neither Share nor a change of the list is sent,
  // and the list shows what the daemon holds.
  send(win, {type: 'daemonStatus', connected: false});
  typeInto(win, box(form), CAROL);
  click(win, shareButton(form));
  assert.strictEqual(errorOf(form), 'Not connected. Try again when the connection is back.');
  assert.strictEqual(shareButton(form).disabled, false);
  const select = rowControl(form, 'sidebar-share-row-mode', BOB);
  select.value = 'full';
  select.dispatchEvent(new win.Event('change', {bubbles: true}));
  assert.deepStrictEqual(granted(form), [[BOB, 'read']]);
  click(win, rowControl(form, 'sidebar-share-remove', BOB));
  assert.deepStrictEqual(commands(posted, from), []);

  // Back: Share goes out, and takes the note away.
  send(win, {type: 'daemonStatus', connected: true});
  click(win, shareButton(form));
  assert.strictEqual(errorOf(form), '');
  assert.strictEqual(commands(posted, from).length, 1);
  assert.strictEqual(shareButton(form).disabled, true);
  // The connection drops with the share in flight: its answer may never
  // come, and Share works again.
  send(win, {type: 'daemonStatus', connected: false});
  assert.strictEqual(shareButton(form).disabled, false);
  // With no dialog open a drop has nothing to free.
  click(win, closeButton(form));
  send(win, {type: 'daemonStatus', connected: false});
  assert.strictEqual(dialog(win), null);
});

test('the keys typed in the dialog are its own: Escape closes it, Tab goes round it, and the menu hears none', () => {
  const {win, posted} = openList([own(1, 'my task')]);
  const doc = win.document;
  const menu = menuOf(rowByTitle(win, 'my task'));
  let heard = 0;
  menu.addEventListener('keydown', () => heard++);
  let form = openDialog(win, menu);
  answer(win, posted, [{grantee: BOB, mode: 'read'}]);
  const from = posted.length;

  for (const name of ['ArrowDown', 'ArrowUp', 'Home', 'End', 'a', ' ', 'Enter']) {
    key(win, box(form), name);
  }
  // Enter on a mode shares, as Share does (the browser submits the form).
  typeInto(win, box(form), 'car');
  // The Enter that picks an IME candidate is neither a choice nor a share.
  key(win, box(form), 'Enter', {isComposing: true});
  key(win, box(form), 'Enter', {keyCode: 229});
  assert.strictEqual(box(form).value, 'car');
  assert.deepStrictEqual(commands(posted, from), []);

  // Tab goes round: from the last control to the box and back.
  const cross = rowControl(form, 'sidebar-share-remove', BOB);
  cross.focus();
  assert.strictEqual(key(win, cross, 'Tab'), false);
  assert.strictEqual(doc.activeElement, box(form));
  assert.strictEqual(key(win, box(form), 'Tab', {shiftKey: true}), false);
  assert.strictEqual(doc.activeElement, cross);
  // Between the two it is the browser's.
  closeButton(form).focus();
  assert.strictEqual(key(win, closeButton(form), 'Tab'), true);
  assert.strictEqual(key(win, closeButton(form), 'Tab', {shiftKey: true}), true);
  assert.strictEqual(doc.activeElement, closeButton(form));
  // A spent Share is no stop: with it last, the round ends before it.
  typeInto(win, box(form), CAROL);
  click(win, shareButton(form));
  assert.strictEqual(shareButton(form).disabled, true);
  cross.focus();
  assert.strictEqual(key(win, cross, 'Tab'), false);
  assert.strictEqual(doc.activeElement, box(form));

  // Escape is Close: the dialog goes, and no line of the menu, which
  // closes with it, is given the keyboard.
  const escape = new win.KeyboardEvent('keydown', {
    key: 'Escape',
    bubbles: true,
    cancelable: true,
  });
  box(form).dispatchEvent(escape);
  assert.ok(escape.defaultPrevented, 'the key was the dialog’s');
  assert.strictEqual(dialog(win), null);
  assert.notStrictEqual(doc.activeElement, shareLine(menu));
  assert.strictEqual(heard, 0, 'the menu heard no key of the dialog');

  // The window changing its size (a phone's keyboard opening for the
  // box) leaves the dialog where it is.
  form = openDialog(win, menu);
  win.dispatchEvent(new win.Event('resize'));
  assert.strictEqual(dialog(win), form);
  click(win, closeButton(form));
  win.dispatchEvent(new win.Event('resize'));
  assert.strictEqual(dialog(win), null);
});

test('a shared row says with how many users, or by whom; an item another user shared has none of its owner’s lines', () => {
  const {win} = openList([
    own(1, 'shared with two', {shared_with: 2}),
    own(2, 'shared with one', {shared_with: 1}),
    own(3, 'kept to myself'),
    finishedSession(4, 'hers to read', {access: 'read', shared_by: ALICE, shared_with: 0}),
    finishedSession(5, 'hers to write', {access: 'full', shared_by: ALICE}),
    finishedSession(6, 'from nobody', {access: 'read'}),
    // A daemon that knows no sharing says nothing of the access.
    finishedSession(7, 'as before', {}),
  ]);
  const seen = {};
  for (const title of [
    'shared with two',
    'shared with one',
    'kept to myself',
    'hers to read',
    'hers to write',
    'from nobody',
    'as before',
  ]) {
    const row = rowByTitle(win, title);
    const header = row.closest('.history-chat-group').querySelector('.history-chat-header');
    seen[title] = {
      access: row.dataset.access,
      mark: markOf(row),
      line: sharingLine(menuOf(row)),
      lines: lines(menuOf(row)),
      chatMark: markOf(header),
      chatLine: sharingLine(menuOf(header)),
      chatLines: lines(menuOf(header)),
      chatAccess: header.parentElement.dataset.access,
    };
  }
  const ownTask = ['Favourite task', 'Pin task', 'Copy task to clipboard', 'Share', 'Delete task'];
  const ownChat = ['Favourite chat', 'Pin chat', 'Edit the chat summary', 'Share', 'Delete chat'];
  const shared = text => ({mark: text, line: text, chatMark: text, chatLine: text});
  assert.deepStrictEqual(seen, {
    'shared with two': {
      access: 'owner',
      chatAccess: 'owner',
      lines: ownTask,
      chatLines: ownChat,
      ...shared('Shared with 2 users'),
    },
    'shared with one': {
      access: 'owner',
      chatAccess: 'owner',
      lines: ownTask,
      chatLines: ownChat,
      ...shared('Shared with 1 user'),
    },
    'kept to myself': {
      access: 'owner',
      chatAccess: 'owner',
      lines: ownTask,
      chatLines: ownChat,
      ...shared(''),
    },
    'hers to read': {
      access: 'read',
      chatAccess: 'read',
      lines: ['Copy task to clipboard'],
      chatLines: [],
      ...shared('Shared by alice@example.com, read-only'),
    },
    'hers to write': {
      access: 'full',
      chatAccess: 'full',
      lines: ['Copy task to clipboard'],
      chatLines: [],
      ...shared('Shared by alice@example.com, full access'),
    },
    'from nobody': {
      access: 'read',
      chatAccess: 'read',
      lines: ['Copy task to clipboard'],
      chatLines: [],
      ...shared('Shared by another user, read-only'),
    },
    'as before': {
      access: '',
      chatAccess: '',
      lines: ['Favourite task', 'Pin task', 'Copy task to clipboard', 'Delete task'],
      chatLines: ['Favourite chat', 'Pin chat', 'Edit the chat summary', 'Delete chat'],
      ...shared(''),
    },
  });

  // The menu of a shared chat ends with the sharing line, after the machine.
  const strip = menuOf(chatHeader(win, 'chat-4'));
  assert.deepStrictEqual(
    Array.from(strip.children, el => el.className.split(' ')[0]),
    ['history-chat-launched', 'sidebar-item-machine', 'sidebar-item-sharing'],
  );
  // A double click on the title of another user's chat renames nothing,
  // as one on the user's own chat does.
  const dbl = chatId => {
    const title = chatHeader(win, chatId).querySelector('.history-chat-title');
    title.dispatchEvent(new win.MouseEvent('dblclick', {bubbles: true, cancelable: true}));
    return !!title.querySelector('input');
  };
  assert.deepStrictEqual([dbl('chat-4'), dbl('chat-5'), dbl('chat-3')], [false, false, true]);
});

test('where the owner lets somebody sign in, the page says what that person gets: a space of their own, and nothing of the owner’s unless shared', () => {
  const {win} = openList([]);
  const doc = win.document;
  // Settings, under "People who can sign in" of its Internet access
  // part: on show to the owner of a machine that is signed in to the
  // tunnel server.
  click(win, doc.getElementById('settings-btn'));
  click(win, doc.getElementById('internet-access-toggle'));
  send(win, {
    type: 'tunnelStatus',
    modes: [{id: 'kiss-relay', label: 'KISS tunnel server', server: true}],
    mode: 'kiss-relay',
    locked: '',
    url: 'https://laptop.tunnel.example.com',
    server: 'https://tunnel.example.com',
    name: 'laptop',
    providers: ['google', 'okta'],
    account: ALICE,
    provider: 'google',
    signInRequired: false,
    tokenSet: false,
    tunnelUrl: '',
    login: '',
    loginError: '',
    isOwner: true,
    allowedUsers: [BOB],
  });
  const note = doc.getElementById('allowed-users-note');
  assert.strictEqual(note.closest('[hidden]'), null, 'the note is on show');
  assert.strictEqual(
    note.textContent,
    'They sign in with their own Google or Okta account. Each of them gets their own ' +
      'chats, settings, keys and connected apps and sees nothing of yours unless you share ' +
      'it. The programs they start run confined to their own folders. Removing someone ' +
      'ends their sessions.',
  );
  // The form the + of the Users panel opens says the same of the new user.
  send(win, {
    type: 'users',
    me: ALICE,
    isOwner: true,
    chat: true,
    users: [{email: ALICE, owner: true, online: true, lastLogin: 1764800000}],
  });
  click(win, doc.getElementById('meta-users-add'));
  const form = doc.getElementById('meta-users-add-form');
  assert.strictEqual(
    form.querySelector('.sidebar-panel-sub').textContent,
    'They sign in with their own Google or Okta account and get their own chats, ' +
      'settings, keys and connected apps on this machine. They see nothing of yours unless ' +
      'you share it, and the programs they start run confined to their own folders.',
  );
});

report('sharing');
