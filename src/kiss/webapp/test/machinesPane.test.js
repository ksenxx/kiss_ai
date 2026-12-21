// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// The Machines pane (media/machinesPane.js, window.MachinesPane): the
// real module in a jsdom page, driven as its host drives it (the
// `machines` events of the daemon, `disconnected`) and as its user
// does (the buttons, the rename box, the add form, the keyboard).
//
// * the list: this machine first, then every registered machine, each
//   on one line (its name, its state, the fold button, its Delete
//   button); the fold button unfolds its address, its key behind a
//   disclosure and its Rename and Reboot buttons under the line; a row
//   stays the same element for as long as its machine is listed, so a
//   list that comes while a name is typed takes nothing away;
// * the load of an unfolded machine: asked at once and every three
//   seconds while the pane is on screen, drawn as three lines with
//   the latest figures under them;
// * Rename (an edit box in place of the name; Enter renames, Escape
//   takes it back), Reboot and Delete (an inline question each), the
//   row busy until the answer, whose error or note it then shows; a
//   machine renamed meanwhile keeps its row, and another machine
//   registered under the name gets one of its own, which asks nothing;
//   a key of the input method that composes a name is no key of the row;
// * "Add a machine": an SSH login, or a URL with the password;
// * nothing is sent while the daemon is away, and the row says so;
// * a guest sees the list and the examples and no button that
//   changes anything;
// * the forms of /machine, each put into the chat's text box.
//
// test/machinesPane.coverage.js requires that this suite runs every
// byte of the module.

/* global require, console, process, __dirname, setTimeout */

'use strict';

const assert = require('assert');
const fs = require('fs');
const path = require('path');
const {JSDOM} = require('jsdom');

const SOURCE =
  fs.readFileSync(
    path.join(__dirname, '..', 'media', 'machinesPane.js'),
    'utf8',
  ) + '\n//# sourceURL=machines-pane.js';

const HERE = {
  name: 'here',
  label: 'here',
  address: 'https://10.0.0.1:8787',
  fingerprint: 'aaaa-bbbb',
  local: true,
  status: 'reachable',
  error: '',
};

/** The row the daemon lists for the registered machine `name`. */
function machine(name, fields) {
  return Object.assign(
    {
      name,
      label: name,
      address: 'https://' + name + ':8787',
      fingerprint: 'cccc-dddd',
      local: false,
      status: 'reachable',
      error: '',
    },
    fields,
  );
}

/** A `machines` event: this machine, then `rows`; `fields` on top. */
function listing(rows, fields) {
  return Object.assign(
    {
      type: 'machines',
      machines: [HERE, ...rows],
      action: '',
      name: '',
      error: '',
    },
    fields,
  );
}

/**
 * A page with the pane in it.
 *
 * @param {boolean} [manage] Whether the page's user is the owner.
 * @returns {object} The window, the pane's element and handle, the
 *     `machineAction`s it sent (`sent`), the loads it asked for
 *     (`loads`), what it put into the chat box, what a test sets
 *     (`manage`; `onScreen`, whether the pane has a box; `hidden`,
 *     whether the page is in the background) and how often the pane
 *     looked whether the page is in the background (`looks`: once
 *     each time it is about to ask for the loads).
 */
function makePane(manage = true) {
  const dom = new JSDOM('<!DOCTYPE html><body><div id="pane"></div></body>', {
    runScripts: 'outside-only',
    pretendToBeVisual: true,
  });
  const win = dom.window;
  win.eval(SOURCE);
  const page = {win, sent: [], loads: [], prompts: [], manage};
  page.el = win.document.getElementById('pane');
  // jsdom lays nothing out and shows no page: the test says whether
  // the pane has a box and whether the page is in the background, as
  // the suites of the other polls do (pdfViewRenderFailure.test.js,
  // scmBadgePoll.test.js).  A browser's own layout is what
  // src/kiss/tests/webapp/test_machines_pane.py runs the pane on.
  page.onScreen = true;
  page.hidden = false;
  page.looks = 0;
  page.el.getClientRects = () => (page.onScreen ? [{}] : []);
  Object.defineProperty(win.document, 'hidden', {
    get: () => {
      page.looks += 1;
      return page.hidden;
    },
  });
  page.pane = win.MachinesPane.create({
    el: page.el,
    // A copy of this realm: what the page makes is of the window's.
    send: msg =>
      (msg.type === 'getMachineLoad' ? page.loads : page.sent).push(
        JSON.parse(JSON.stringify(msg)),
      ),
    canManage: () => page.manage,
    insertPrompt: text => page.prompts.push(text),
  });
  return page;
}

/** The row of the machine filed under `key` ('' is this machine). */
function row(page, key) {
  return page.el.querySelector('.machines-row[data-machine="' + key + '"]');
}

/** The button `act` (more, rename, reboot, remove, yes, no) of a row. */
function act(page, key, name) {
  return row(page, key).querySelector('[data-act="' + name + '"]');
}

/** Click the fold button of a row: it unfolds, or folds again. */
function fold(page, key) {
  act(page, key, 'more').click();
}

/**
 * The text of the part `cls` of a row, '' while it, or what it is
 * in, is hidden.
 */
function shown(page, key, cls) {
  const part = row(page, key).querySelector('.' + cls);
  return part.closest('[hidden]') ? '' : part.textContent;
}

/** Wait until `done()` holds, for ten seconds at most. */
async function until(done) {
  const deadline = Date.now() + 10000;
  while (!done()) {
    assert.ok(Date.now() < deadline, 'waited ten seconds for ' + done);
    await new Promise(resolve => setTimeout(resolve, 20));
  }
}

/**
 * Press `key` on `target`; whether the page let the key through.
 * `more` is what else the event says (a key of the input method).
 */
function press(page, target, key, more) {
  return target.dispatchEvent(
    new page.win.KeyboardEvent('keydown', {
      key,
      bubbles: true,
      cancelable: true,
      ...more,
    }),
  );
}

/** The names the list shows, in order. */
function names(page) {
  return Array.from(
    page.el.querySelectorAll('.machines-name'),
    n => n.textContent,
  );
}

function testTheListShowsEveryMachineThisOneFirst() {
  const page = makePane();
  const doc = page.win.document;
  assert.deepStrictEqual(names(page), [], 'nothing before the first list');
  page.pane.machines(
    listing([
      machine('box', {label: 'boxhost'}),
      machine('dead', {
        status: 'unreachable',
        error: 'timed out',
        fingerprint: '',
      }),
      // A row without a label is called by its name.
      machine('new', {status: 'checking', label: undefined}),
    ]),
  );
  assert.deepStrictEqual(names(page), ['here', 'box (boxhost)', 'dead', 'new']);
  assert.deepStrictEqual(
    ['', 'box', 'dead', 'new'].map(key => shown(page, key, 'machines-state')),
    ['this machine', 'reachable', 'not reachable', 'checking\u2026'],
  );
  assert.ok(row(page, 'dead').classList.contains('down'));
  assert.ok(!row(page, 'box').classList.contains('down'));
  // A row is its line: the rest is folded away under the fold button
  // (the Chats sidebar's), which is before the Delete button.
  const more = act(page, 'box', 'more');
  assert.strictEqual(more.className, 'sidebar-item-collapse');
  assert.strictEqual(more.nextElementSibling, act(page, 'box', 'remove'));
  assert.strictEqual(more.getAttribute('aria-label'), 'Details of box');
  assert.strictEqual(more.getAttribute('aria-expanded'), 'false');
  // The labels name the two buttons: their pictures are none to a
  // screen reader.
  assert.strictEqual(
    row(page, 'box').querySelectorAll('button > svg:not([aria-hidden="true"])').length,
    0,
  );
  assert.strictEqual(shown(page, 'box', 'machines-address'), '');
  assert.strictEqual(shown(page, 'dead', 'machines-reason'), '');
  // A registered machine is deleted from its line; this machine is not.
  assert.ok(!act(page, 'box', 'remove').hidden && act(page, '', 'remove').hidden);
  assert.strictEqual(
    act(page, 'box', 'remove').getAttribute('aria-label'),
    'Delete box',
  );
  // Unfolded, a row shows the rest; folded again, it does not.
  for (const key of ['', 'box', 'dead', 'new']) fold(page, key);
  assert.strictEqual(more.getAttribute('aria-expanded'), 'true');
  assert.strictEqual(
    shown(page, 'box', 'machines-address'),
    'https://box:8787',
  );
  assert.strictEqual(shown(page, 'dead', 'machines-reason'), 'timed out');
  assert.strictEqual(shown(page, 'box', 'machines-reason'), '');
  fold(page, 'new');
  assert.strictEqual(
    act(page, 'new', 'more').getAttribute('aria-expanded'),
    'false',
  );
  assert.strictEqual(shown(page, 'new', 'machines-address'), '');
  // The key's fingerprint is behind a disclosure, for a machine that has one.
  const key = row(page, 'box').querySelector('details.machines-key');
  assert.ok(!key.hidden && !key.open);
  assert.strictEqual(key.querySelector('code').textContent, 'cccc-dddd');
  assert.ok(row(page, 'dead').querySelector('.machines-key').hidden);
  // This machine is not renamed here; its buttons name it.
  assert.ok(act(page, '', 'rename').hidden && !act(page, '', 'reboot').hidden);
  assert.strictEqual(
    act(page, 'box', 'rename').getAttribute('aria-label'),
    'Rename box',
  );
  assert.strictEqual(
    act(page, '', 'reboot').getAttribute('aria-label'),
    'Reboot here',
  );

  // A list that comes while a name is typed takes neither the row,
  // nor the name, nor the keyboard.
  const kept = row(page, 'box');
  act(page, 'box', 'rename').click();
  const input = kept.querySelector('.machines-rename-input');
  input.value = 'la';
  page.pane.machines(
    listing([machine('box'), machine('dead'), machine('new')]),
  );
  assert.strictEqual(row(page, 'box'), kept);
  assert.strictEqual(input.value, 'la');
  assert.strictEqual(doc.activeElement, input);
  assert.deepStrictEqual(names(page), ['here', 'box', 'dead', 'new']);
  // Nor does one that lists another machine before it.
  page.pane.machines(
    listing([machine('ahead'), machine('box'), machine('new')]),
  );
  assert.deepStrictEqual(names(page), ['here', 'ahead', 'box', 'new']);
  assert.strictEqual(doc.activeElement, input);
  assert.strictEqual(input.value, 'la');
  // A machine that is listed no more is gone, and one listed in its
  // place is there, wherever the keyboard is.
  press(page, input, 'Escape');
  doc.activeElement.blur();
  page.pane.machines(
    listing([machine('ahead'), machine('other'), machine('new')]),
  );
  assert.deepStrictEqual(names(page), ['here', 'ahead', 'other', 'new']);
  assert.strictEqual(row(page, 'box'), null);
  page.win.close();
  console.log('  ok - the list shows every machine, this one first');
}

function testRenameIsAnEditBoxInPlaceOfTheName() {
  const page = makePane();
  const doc = page.win.document;
  page.pane.machines(listing([machine('box')]));
  const box = row(page, 'box');
  const input = box.querySelector('.machines-rename-input');
  const name = box.querySelector('.machines-name');
  assert.ok(input.hidden && !name.hidden);
  fold(page, 'box');
  // A key in a row that asks nothing is left alone.
  assert.ok(press(page, act(page, 'box', 'rename'), 'Escape'));
  act(page, 'box', 'rename').click();
  assert.ok(!input.hidden && name.hidden);
  assert.strictEqual(input.value, 'box');
  assert.strictEqual(doc.activeElement, input);
  assert.strictEqual(input.getAttribute('aria-label'), 'New name for box');
  assert.strictEqual(act(page, 'box', 'yes').textContent, 'Rename');
  // A rename destroys nothing: its button is a form's Save, not red.
  assert.ok(
    act(page, 'box', 'yes').classList.contains('sidebar-inline-form-save'),
  );
  assert.strictEqual(shown(page, 'box', 'machines-question-text'), '');
  assert.ok(box.querySelector('.machines-actions').hidden);
  // Typing is the box's; Escape takes the name back.
  assert.ok(press(page, input, 'l'));
  input.value = 'lab';
  assert.ok(!press(page, input, 'Escape'), 'Escape is the row\u2019s');
  assert.ok(input.hidden && !name.hidden);
  assert.strictEqual(doc.activeElement, act(page, 'box', 'rename'));
  // Folded while its name is typed, the row keeps the box on its
  // line, and gives the keyboard back to the fold button: Rename is
  // folded away.
  act(page, 'box', 'rename').click();
  fold(page, 'box');
  assert.ok(!input.hidden);
  press(page, input, 'Escape');
  assert.strictEqual(doc.activeElement, act(page, 'box', 'more'));
  fold(page, 'box');
  // The same name and no name are no rename.
  for (const typed of [' box ', '  ']) {
    act(page, 'box', 'rename').click();
    input.value = typed;
    press(page, input, 'Enter');
    assert.ok(input.hidden);
  }
  // Enter on Cancel is that button's, not the box's.
  act(page, 'box', 'rename').click();
  assert.ok(press(page, act(page, 'box', 'no'), 'Enter'));
  assert.deepStrictEqual(page.sent, []);
  // While the input method composes the name, Enter chooses its
  // candidate and Escape leaves the composition: neither is the
  // row's (Chromium names such a key by the code 229).
  input.value = ' lab ';
  for (const ime of [{isComposing: true}, {keyCode: 229}]) {
    assert.ok(press(page, input, 'Enter', ime));
    assert.ok(press(page, input, 'Escape', ime));
  }
  assert.deepStrictEqual(page.sent, []);
  assert.ok(!input.hidden, 'still renaming');
  // Enter renames: the row is busy until the daemon answers.
  assert.ok(!press(page, input, 'Enter'));
  assert.deepStrictEqual(page.sent, [
    {
      type: 'machineAction',
      action: 'rename',
      name: 'box',
      fingerprint: 'cccc-dddd',
      address: 'https://box:8787',
      newName: 'lab',
      generation: 1,
    },
  ]);
  assert.ok(box.classList.contains('busy'));
  assert.strictEqual(box.getAttribute('aria-busy'), 'true');
  assert.ok(
    act(page, 'box', 'rename').disabled && act(page, 'box', 'reboot').disabled,
  );
  assert.strictEqual(shown(page, 'box', 'machines-note'), 'Renaming\u2026');
  assert.strictEqual(doc.activeElement, box);
  // Every page is told of the rename first: the row is the machine's
  // under its new name, and the answer is shown there.
  page.pane.machines(
    listing([machine('lab')], {renamed: {name: 'box', newName: 'lab'}}),
  );
  assert.strictEqual(row(page, 'lab'), box);
  assert.deepStrictEqual(names(page), ['here', 'lab']);
  assert.ok(box.classList.contains('busy'));
  page.pane.machines(
    listing([machine('lab')], {
      action: 'rename',
      name: 'box',
      generation: 1,
      info: 'box is now called lab.',
    }),
  );
  assert.ok(!box.classList.contains('busy'));
  assert.strictEqual(box.getAttribute('aria-busy'), 'false');
  assert.strictEqual(
    shown(page, 'lab', 'machines-note'),
    'box is now called lab.',
  );
  assert.strictEqual(shown(page, 'lab', 'machines-error'), '');
  assert.ok(!act(page, 'lab', 'rename').disabled);
  // A name the daemon refuses is said in the row, which keeps its name.
  act(page, 'lab', 'rename').click();
  assert.strictEqual(
    shown(page, 'lab', 'machines-note'),
    '',
    'a new edit starts clean',
  );
  input.value = 'not a name';
  act(page, 'lab', 'yes').click();
  page.pane.machines(
    listing([machine('lab')], {
      action: 'rename',
      name: 'lab',
      generation: 2,
      error: "Invalid machine name 'not a name'",
    }),
  );
  assert.strictEqual(
    shown(page, 'lab', 'machines-error'),
    "Invalid machine name 'not a name'",
  );
  assert.strictEqual(shown(page, 'lab', 'machines-note'), '');
  assert.deepStrictEqual(names(page), ['here', 'lab']);
  // A rename of a machine this pane does not list moves nothing.
  page.pane.machines(
    listing([machine('lab')], {renamed: {name: 'elsewhere', newName: 'there'}}),
  );
  assert.strictEqual(row(page, 'lab'), box);
  page.win.close();
  console.log('  ok - Rename is an edit box in place of the name');
}

function testRebootAndDeleteAskInTheRow() {
  const page = makePane();
  const doc = page.win.document;
  page.pane.machines(listing([machine('box')]));
  // A click on the row itself is no button's.
  row(page, 'box').querySelector('.machines-name').click();
  fold(page, 'box');
  act(page, 'box', 'reboot').click();
  assert.strictEqual(
    shown(page, 'box', 'machines-question-text'),
    'Reboot box? Tasks running there are interrupted.',
  );
  assert.strictEqual(act(page, 'box', 'yes').textContent, 'Reboot');
  assert.ok(
    !act(page, 'box', 'yes').classList.contains('sidebar-inline-form-save'),
    'a reboot interrupts: its button keeps the red of a confirmation',
  );
  assert.strictEqual(doc.activeElement, act(page, 'box', 'no'));
  act(page, 'box', 'no').click();
  assert.ok(row(page, 'box').querySelector('.machines-question').hidden);
  assert.strictEqual(doc.activeElement, act(page, 'box', 'reboot'));
  assert.deepStrictEqual(page.sent, []);
  act(page, 'box', 'reboot').click();
  act(page, 'box', 'yes').click();
  assert.deepStrictEqual(page.sent.pop(), {
    type: 'machineAction',
    action: 'reboot',
    name: 'box',
    fingerprint: 'cccc-dddd',
    address: 'https://box:8787',
    generation: 1,
  });
  assert.strictEqual(
    shown(page, 'box', 'machines-note'),
    'Asking for the reboot\u2026',
  );
  // The machine answers before it restarts, and again when its
  // command failed.
  const rebooting = {
    action: 'reboot',
    name: 'box',
    generation: 1,
    info: 'box is rebooting.',
  };
  page.pane.machines(listing([machine('box')], rebooting));
  assert.strictEqual(shown(page, 'box', 'machines-note'), 'box is rebooting.');
  assert.ok(!row(page, 'box').classList.contains('busy'));
  const failed = {
    action: 'reboot',
    name: 'box',
    generation: 1,
    error: 'box: no permission',
  };
  page.pane.machines(listing([machine('box')], failed));
  assert.strictEqual(
    shown(page, 'box', 'machines-error'),
    'box: no permission',
  );
  assert.strictEqual(shown(page, 'box', 'machines-note'), '');
  // There is no third: the command is forgotten with its last answer,
  // and what is said of it then is said under the list.
  const notice = page.el.querySelector('.machines-notice');
  act(page, 'box', 'rename').click();
  act(page, 'box', 'no').click();
  page.pane.machines(listing([machine('box')], failed));
  assert.strictEqual(shown(page, 'box', 'machines-error'), '');
  assert.strictEqual(notice.textContent, 'box: no permission');
  // The second answer ends no wait: the row may be busy with
  // something asked since the first.
  act(page, 'box', 'reboot').click();
  act(page, 'box', 'yes').click();
  assert.strictEqual(page.sent.pop().generation, 2);
  page.pane.machines(
    listing([machine('box')], {...rebooting, generation: 2}),
  );
  act(page, 'box', 'remove').click();
  act(page, 'box', 'yes').click();
  assert.strictEqual(page.sent.pop().generation, 3);
  page.pane.machines(
    listing([machine('box')], {...failed, generation: 2}),
  );
  assert.ok(row(page, 'box').classList.contains('busy'), 'still deleting');
  assert.strictEqual(
    shown(page, 'box', 'machines-error'),
    'box: no permission',
  );
  page.pane.machines(
    listing([machine('box')], {
      action: 'remove',
      name: 'box',
      generation: 3,
      error: 'the registry is busy',
    }),
  );
  assert.ok(!row(page, 'box').classList.contains('busy'));
  // Nor the wait of a second reboot of the machine: each answer is
  // its own command's, told by the number the command was sent with.
  // A reboot refused at once has no second answer.
  act(page, 'box', 'reboot').click();
  act(page, 'box', 'yes').click();
  assert.strictEqual(page.sent.pop().generation, 4);
  page.pane.machines(
    listing([machine('box')], {...rebooting, generation: 4}),
  );
  act(page, 'box', 'reboot').click();
  act(page, 'box', 'yes').click();
  assert.strictEqual(page.sent.pop().generation, 5);
  page.pane.machines(
    listing([machine('box')], {...failed, generation: 4}),
  );
  assert.ok(row(page, 'box').classList.contains('busy'), 'still asking');
  assert.strictEqual(
    shown(page, 'box', 'machines-error'),
    'box: no permission',
  );
  page.pane.machines(
    listing([machine('box')], {
      ...failed,
      generation: 5,
      error: 'box: it did not answer',
    }),
  );
  assert.ok(!row(page, 'box').classList.contains('busy'));
  page.pane.machines(
    listing([machine('box')], {...failed, generation: 5}),
  );
  assert.strictEqual(
    shown(page, 'box', 'machines-error'),
    'box: it did not answer',
    'the refusal was the last answer of that reboot',
  );
  // This machine is named '' to the daemon, which reads it as itself.
  fold(page, '');
  act(page, '', 'reboot').click();
  assert.strictEqual(
    shown(page, '', 'machines-question-text'),
    'Reboot here? Tasks running there are interrupted.',
  );
  act(page, '', 'yes').click();
  assert.deepStrictEqual(page.sent.pop(), {
    type: 'machineAction',
    action: 'reboot',
    name: '',
    fingerprint: 'aaaa-bbbb',
    address: 'https://10.0.0.1:8787',
    generation: 6,
  });
  const down = {
    action: 'reboot',
    name: '',
    generation: 6,
    info: 'here is rebooting.',
  };
  page.pane.machines(listing([machine('box')], down));
  page.pane.disconnected();
  assert.strictEqual(shown(page, '', 'machines-note'), 'here is rebooting.');
  assert.strictEqual(shown(page, '', 'machines-error'), '');
  // No answer comes over the connection that is gone: what the next
  // one says of that reboot is no answer to this row.
  page.pane.machines(
    listing([machine('box')], {...down, info: '', error: 'no permission'}),
  );
  assert.strictEqual(shown(page, '', 'machines-error'), '');
  assert.strictEqual(notice.textContent, 'no permission');

  // Delete, on the line of a row that is folded or not: Escape takes
  // the question back, Delete removes.  While the row asks, its
  // Delete button keeps its place on the line (main.css takes it off
  // show there, which test_machines_pane.py sees in a browser).
  page.pane.machines(listing([machine('box'), machine('far')]));
  act(page, 'box', 'remove').click();
  assert.strictEqual(
    shown(page, 'box', 'machines-question-text'),
    'Delete box? This machine forgets it and asks it to forget this machine.',
  );
  assert.strictEqual(act(page, 'box', 'yes').textContent, 'Delete');
  assert.ok(!act(page, 'box', 'remove').hidden);
  assert.ok(!press(page, act(page, 'box', 'no'), 'Escape'));
  assert.strictEqual(doc.activeElement, act(page, 'box', 'remove'));
  act(page, 'box', 'remove').click();
  act(page, 'box', 'yes').click();
  assert.deepStrictEqual(page.sent.pop(), {
    type: 'machineAction',
    action: 'remove',
    name: 'box',
    fingerprint: 'cccc-dddd',
    address: 'https://box:8787',
    generation: 7,
  });
  assert.strictEqual(shown(page, 'box', 'machines-note'), 'Deleting\u2026');
  assert.ok(act(page, 'box', 'remove').disabled);
  // A refusal is said in the row, which stays.
  page.pane.machines(
    listing([machine('box'), machine('far')], {
      action: 'remove',
      name: 'box',
      generation: 7,
      error: 'the registry is busy',
    }),
  );
  assert.strictEqual(
    shown(page, 'box', 'machines-error'),
    'the registry is busy',
  );
  // What the daemon says of a machine that is gone is said under the list.
  act(page, 'box', 'remove').click();
  act(page, 'box', 'yes').click();
  const untold = "Removed machine 'box' from this machine only.";
  page.pane.machines(
    listing([machine('far')], {
      action: 'remove',
      name: 'box',
      generation: 8,
      info: untold,
    }),
  );
  assert.strictEqual(row(page, 'box'), null);
  assert.ok(!notice.hidden);
  assert.strictEqual(notice.textContent, untold);
  // The next thing asked for takes it away; a removal with nothing
  // to say says nothing.
  act(page, 'far', 'remove').click();
  act(page, 'far', 'yes').click();
  assert.ok(notice.hidden);
  page.pane.machines(
    listing([], {action: 'remove', name: 'far', generation: 9}),
  );
  assert.ok(notice.hidden);
  assert.deepStrictEqual(names(page), ['here']);
  // So is the answer about a machine that is neither listed nor waited for.
  page.pane.machines(
    listing([], {
      action: 'reboot',
      name: 'ghost',
      error: 'ghost: it did not answer',
    }),
  );
  assert.strictEqual(notice.textContent, 'ghost: it did not answer');
  // Nor is the late failure of a reboot said in the row of another
  // machine that has the name by then: the row that asked is gone.
  page.pane.machines(listing([machine('box')]));
  page.pane.machines(listing([machine('box')], failed));
  assert.strictEqual(shown(page, 'box', 'machines-error'), '');
  assert.strictEqual(notice.textContent, 'box: no permission');
  page.win.close();
  console.log('  ok - Reboot and Delete ask in the row');
}

function testAnotherMachineUnderTheNameGetsARowOfItsOwn() {
  const page = makePane();
  const notice = page.el.querySelector('.machines-notice');
  const other = {fingerprint: 'eeee-ffff', address: 'https://other:8787'};
  page.pane.machines(listing([machine('box'), machine('old')]));
  // Reboot is asked of box, and a removal of old is under way, when
  // the daemon goes away.  Meanwhile both are removed and two other
  // machines registered under their names: the first list of the
  // daemon that is back has them, with no list without the names
  // before it.
  fold(page, 'box');
  act(page, 'box', 'reboot').click();
  const asking = row(page, 'box');
  const yes = act(page, 'box', 'yes');
  act(page, 'old', 'remove').click();
  act(page, 'old', 'yes').click();
  assert.strictEqual(page.sent.length, 1);
  page.pane.disconnected();
  page.pane.machines(listing([machine('box', other), machine('old', other)]));
  // The question was of the machine that is gone: the row of the new
  // one asks nothing, and the old Yes reboots nothing.
  assert.notStrictEqual(row(page, 'box'), asking);
  assert.ok(!asking.isConnected);
  assert.ok(row(page, 'box').querySelector('.machines-question').hidden);
  assert.strictEqual(shown(page, 'old', 'machines-error'), '');
  yes.click();
  assert.strictEqual(page.sent.length, 1);
  // Nor is its row unfolded because the other one's was.
  assert.strictEqual(
    act(page, 'box', 'more').getAttribute('aria-expanded'),
    'false',
  );
  // A question asked of the new machine names that one.
  fold(page, 'box');
  act(page, 'box', 'reboot').click();
  act(page, 'box', 'yes').click();
  assert.deepStrictEqual(page.sent.pop(), {
    type: 'machineAction',
    action: 'reboot',
    name: 'box',
    fingerprint: 'eeee-ffff',
    address: 'https://other:8787',
    generation: 2,
  });
  // So it is without the daemon going away, for a row that awaits an
  // answer too: the late answer is no word of the new machine's row.
  page.pane.machines(listing([machine('box'), machine('old', other)]));
  assert.ok(!row(page, 'box').classList.contains('busy'));
  page.pane.machines(
    listing([machine('box'), machine('old', other)], {
      action: 'reboot',
      name: 'box',
      generation: 2,
      info: 'box is rebooting.',
    }),
  );
  assert.strictEqual(shown(page, 'box', 'machines-note'), '');
  assert.strictEqual(notice.textContent, 'box is rebooting.');
  // A machine listed without a key is told by its address: the same
  // one keeps its row when its key is learnt, and another address is
  // another machine.
  page.pane.machines(listing([machine('box', {fingerprint: ''})]));
  fold(page, 'box');
  act(page, 'box', 'rename').click();
  const renaming = row(page, 'box');
  page.pane.machines(listing([machine('box', {fingerprint: 'eeee-ffff'})]));
  assert.strictEqual(row(page, 'box'), renaming);
  assert.ok(!renaming.querySelector('.machines-rename-input').hidden);
  page.pane.machines(listing([machine('box', {...other, fingerprint: ''})]));
  assert.notStrictEqual(row(page, 'box'), renaming);
  assert.ok(row(page, 'box').querySelector('.machines-rename-input').hidden);
  page.win.close();
  console.log('  ok - another machine under the name gets a row of its own');
}

function testAddAMachine() {
  const page = makePane();
  const doc = page.win.document;
  page.pane.machines(listing([]));
  const open = page.el.querySelector('.machines-add-open');
  const form = page.el.querySelector('.machines-add-form');
  const field = name => form.querySelector('[name="' + name + '"]');
  const way = value =>
    form.querySelector('[name="way"][value="' + value + '"]');
  const error = page.el.querySelector('.machines-add-error');
  const note = page.el.querySelector('.machines-add-note');
  const submit = form.querySelector('button[type="submit"]');
  assert.ok(form.hidden && !open.hidden);
  open.click();
  assert.ok(!form.hidden && open.hidden);
  assert.strictEqual(doc.activeElement, way('ssh'));
  assert.ok(!field('login').closest('label').hidden);
  assert.ok(field('url').closest('label').hidden);
  assert.ok(field('password').closest('label').hidden);
  // An SSH login: the address alone, no password.
  submit.click();
  assert.strictEqual(
    error.textContent,
    'Type the SSH login of the machine (user@host).',
  );
  assert.deepStrictEqual(page.sent, []);
  field('login').value = ' ksen@10.0.0.5 ';
  submit.click();
  assert.deepStrictEqual(page.sent.pop(), {
    type: 'machineAction',
    action: 'add',
    name: '',
    address: 'ksen@10.0.0.5',
    machinePassword: '',
    generation: 1,
  });
  assert.ok(error.hidden);
  assert.strictEqual(note.textContent, 'Adding\u2026');
  assert.ok(field('login').disabled && submit.disabled);
  page.pane.machines(
    listing([], {
      action: 'add',
      name: '',
      generation: 1,
      error: 'ssh failed',
    }),
  );
  assert.strictEqual(error.textContent, 'ssh failed');
  assert.ok(note.hidden && !form.hidden && !field('login').disabled);
  assert.strictEqual(
    field('login').value,
    ' ksen@10.0.0.5 ',
    'the form keeps what was typed',
  );
  // A URL, with the machine's password and a name.  A key that is
  // not Escape is the form's own.
  way('url').click();
  assert.ok(field('login').closest('label').hidden);
  assert.ok(!field('url').closest('label').hidden);
  assert.ok(!field('password').closest('label').hidden);
  assert.ok(press(page, field('url'), 'h'));
  submit.click();
  assert.strictEqual(
    error.textContent,
    'Type the URL of the machine (https://\u2026).',
  );
  field('name').value = ' box ';
  field('url').value = 'https://box:8787';
  field('password').value = ' pw ';
  submit.click();
  assert.deepStrictEqual(page.sent.pop(), {
    type: 'machineAction',
    action: 'add',
    name: 'box',
    address: 'https://box:8787',
    machinePassword: ' pw ',
    generation: 2,
  });
  const added = 'Added box: dialled at https://box:8787, key cccc-dddd.';
  page.pane.machines(
    listing([machine('box')], {
      action: 'add',
      name: 'box',
      generation: 2,
      info: added,
    }),
  );
  assert.ok(form.hidden && !open.hidden);
  assert.strictEqual(note.textContent, added);
  assert.strictEqual(field('url').value, '', 'the form is empty again');
  assert.deepStrictEqual(names(page), ['here', 'box']);
  // Opened again it says nothing; Cancel and Escape close it.
  open.click();
  assert.ok(note.hidden);
  assert.strictEqual(doc.activeElement, way('ssh'));
  form.querySelector('.machines-add-cancel').click();
  assert.ok(form.hidden);
  assert.strictEqual(doc.activeElement, open);
  open.click();
  submit.click();
  // Escape leaves a composition of the input method, not the form.
  assert.ok(press(page, field('login'), 'Escape', {isComposing: true}));
  assert.ok(!form.hidden);
  assert.ok(!press(page, field('login'), 'Escape'));
  assert.ok(form.hidden && error.hidden);
  // What the daemon said of an add goes with the next thing asked
  // for: it is of the registry before it.
  open.click();
  field('login').value = 'ksen@10.0.0.6';
  submit.click();
  page.pane.machines(
    listing([machine('box'), machine('far')], {
      action: 'add',
      name: '',
      generation: page.sent[page.sent.length - 1].generation,
      info: 'Added far.',
    }),
  );
  assert.strictEqual(note.textContent, 'Added far.');
  act(page, 'far', 'remove').click();
  assert.strictEqual(note.textContent, 'Added far.', 'nothing is asked yet');
  act(page, 'far', 'yes').click();
  assert.ok(note.hidden);
  console.log(
    '  ok - "Add a machine" takes an SSH login or a URL and password',
  );
}

function testNothingIsSentWhileTheDaemonIsAway() {
  const page = makePane();
  page.pane.machines(listing([machine('box')]));
  fold(page, 'box');
  // The daemon goes away under a rename: the row stops waiting and says so.
  act(page, 'box', 'rename').click();
  row(page, 'box').querySelector('.machines-rename-input').value = 'lab';
  act(page, 'box', 'yes').click();
  assert.strictEqual(page.sent.length, 1);
  page.pane.disconnected();
  assert.ok(!row(page, 'box').classList.contains('busy'));
  assert.strictEqual(
    shown(page, 'box', 'machines-error'),
    'The daemon of this machine went away before it answered.',
  );
  // While it is away nothing is sent; the row and the form say so.
  act(page, 'box', 'reboot').click();
  act(page, 'box', 'yes').click();
  assert.strictEqual(page.sent.length, 1);
  assert.strictEqual(
    shown(page, 'box', 'machines-error'),
    'Not sent: the daemon of this machine is away.',
  );
  assert.ok(!row(page, 'box').classList.contains('busy'));
  page.el.querySelector('.machines-add-open').click();
  page.el.querySelector('.machines-add-form [name="login"]').value = 'a@b';
  page.el.querySelector('.machines-add-form button[type="submit"]').click();
  assert.strictEqual(page.sent.length, 1);
  assert.strictEqual(
    page.el.querySelector('.machines-add-error').textContent,
    'Not sent: the daemon of this machine is away.',
  );
  // Its next list says that it is back.
  page.pane.machines(listing([machine('box')]));
  act(page, 'box', 'reboot').click();
  act(page, 'box', 'yes').click();
  assert.strictEqual(page.sent.length, 2);
  assert.strictEqual(shown(page, 'box', 'machines-error'), '');
  page.win.close();
  console.log('  ok - nothing is sent while the daemon is away');
}

function testAGuestSeesTheListAndTheExamples() {
  const page = makePane(false);
  const listError = page.el.querySelector('.machines-list-error');
  const add = page.el.querySelector('.machines-add');
  assert.ok(add.hidden && listError.hidden);
  // The daemon lists its machines for the owner alone and says so.
  page.pane.machines({type: 'machines', error: 'Only the owner can do that.'});
  assert.strictEqual(listError.textContent, 'Only the owner can do that.');
  assert.ok(!listError.hidden && add.hidden);
  assert.deepStrictEqual(names(page), []);
  // A list a guest is given has no button that changes anything.
  page.pane.machines(listing([machine('box')]));
  assert.ok(listError.hidden);
  assert.deepStrictEqual(names(page), ['here', 'box']);
  assert.ok(row(page, 'box').querySelector('.machines-actions').hidden);
  assert.ok(act(page, 'box', 'remove').hidden);
  assert.ok(add.hidden);
  assert.strictEqual(page.el.querySelectorAll('.machines-example').length, 5);
  // Unfolded, its row shows what is known of the machine, but not
  // its load, which the daemon tells the owner alone: none is asked.
  fold(page, 'box');
  assert.strictEqual(
    shown(page, 'box', 'machines-address'),
    'https://box:8787',
  );
  assert.ok(row(page, 'box').querySelector('.machines-load').hidden);
  assert.deepStrictEqual(page.loads, []);
  // The owner's page has them.
  page.manage = true;
  page.pane.machines(listing([machine('box')]));
  assert.ok(!row(page, 'box').querySelector('.machines-actions').hidden);
  assert.ok(!act(page, 'box', 'remove').hidden);
  assert.ok(!row(page, 'box').querySelector('.machines-load').hidden);
  assert.ok(!add.hidden);
  // A row that was asking when the page stopped being the owner's
  // asks no more: nothing is left to confirm.
  act(page, 'box', 'rename').click();
  page.manage = false;
  page.pane.machines(listing([machine('box')]));
  assert.ok(row(page, 'box').querySelector('.machines-question').hidden);
  assert.ok(row(page, 'box').querySelector('.machines-rename-input').hidden);
  assert.deepStrictEqual(page.sent, []);
  page.win.close();
  console.log('  ok - a guest sees the list and the examples');
}

async function testAnUnfoldedRowShowsTheLoadOfItsMachine() {
  const page = makePane();
  const load = key => row(page, key).querySelector('.machines-load');
  const points = (key, series) =>
    load(key)
      .querySelector('polyline[data-series="' + series + '"]')
      .getAttribute('points');
  const legend = key =>
    Array.from(
      load(key).querySelectorAll('.machines-load-legend span'),
      span => span.textContent,
    );
  page.pane.machines(
    listing([machine('box'), machine('dead', {status: 'unreachable'})]),
  );
  // A folded row asks for nothing.
  assert.deepStrictEqual(page.loads, []);
  // Unfolded, it asks for the load of its machine at once (the daemon
  // itself for this machine) and says that it waits for the answer,
  fold(page, '');
  assert.deepStrictEqual(page.loads, [{type: 'getMachineLoad'}]);
  assert.ok(!load('').hidden);
  assert.strictEqual(shown(page, '', 'machines-load-note'), 'Measuring\u2026');
  assert.strictEqual(shown(page, '', 'machines-load-legend'), '');
  // and asks again every three seconds.
  const asked = Date.now();
  await until(() => page.loads.length === 2);
  assert.ok(Date.now() - asked >= 2500, 'no sooner than its period');
  // A registered machine is asked for by its name, with every other
  // unfolded one; a machine that is not reached shows no load and is
  // asked for none.
  fold(page, 'box');
  fold(page, 'dead');
  assert.deepStrictEqual(page.loads, [
    {type: 'getMachineLoad'},
    {type: 'getMachineLoad'},
    {type: 'getMachineLoad'},
    {type: 'getMachineLoad', machine: 'box'},
    {type: 'getMachineLoad'},
    {type: 'getMachineLoad', machine: 'box'},
  ]);
  assert.ok(load('dead').hidden && !load('box').hidden);

  // The machine's answer is drawn: a line per figure, the newest
  // sample at the right edge and one five minutes older at the left;
  // a sample older than that and a figure the machine does not have
  // are left out.  Under the lines are the latest figures.
  page.pane.load({
    type: 'machineLoad',
    machine: 'box',
    window: 300,
    error: '',
    samples: [
      [1000, 50, 40, 0],
      [1100, 10, 40.4, null],
      [1250, 20, 41, 5],
      [1400, 37.6, 42.5, null],
    ],
  });
  assert.strictEqual(shown(page, 'box', 'machines-load-note'), '');
  assert.strictEqual(points('box', 'cpu'), '0.0,90.0 50.0,80.0 100.0,62.4');
  assert.strictEqual(points('box', 'memory'), '0.0,59.6 50.0,59.0 100.0,57.5');
  assert.strictEqual(points('box', 'io'), '50.0,95.0');
  assert.deepStrictEqual(legend('box'), [
    'CPU 38%',
    'Memory 43%',
    'I/O n/a',
    'last 5 min',
  ]);
  // An answer that names no machine is this machine's.
  page.pane.load({
    type: 'machineLoad',
    window: 300,
    error: '',
    samples: [[1400, 1, 2, 3]],
  });
  assert.deepStrictEqual(legend(''), [
    'CPU 1%',
    'Memory 2%',
    'I/O 3%',
    'last 5 min',
  ]);
  assert.strictEqual(points('', 'io'), '100.0,97.0');
  // A machine that cannot tell its load says why, in the graph's
  // place; what is said of a machine that is not listed is dropped.
  const refused = {type: 'machineLoad', samples: [], error: 'It is busy.'};
  page.pane.load({...refused, machine: 'box'});
  assert.strictEqual(shown(page, 'box', 'machines-load-note'), 'It is busy.');
  assert.strictEqual(shown(page, 'box', 'machines-load-legend'), '');
  page.pane.load({...refused, machine: 'gone'});
  assert.strictEqual(shown(page, '', 'machines-load-note'), '');

  // Nothing is asked while the daemon is away, while the page is in
  // the background, while the pane has no box or while it is out of
  // reach (the closed drawer of a narrow page, which keeps its box).
  const sent = page.loads.length;
  page.pane.disconnected();
  fold(page, 'dead');
  page.pane.machines(listing([machine('box'), machine('dead')]));
  page.hidden = true;
  fold(page, 'dead');
  page.hidden = false;
  page.onScreen = false;
  fold(page, 'dead');
  page.onScreen = true;
  page.win.document.body.setAttribute('inert', '');
  fold(page, 'dead');
  fold(page, 'dead');
  page.win.document.body.removeAttribute('inert');
  assert.strictEqual(page.loads.length, sent);
  // A machine that is reached again shows its load and is asked for it.
  fold(page, 'dead');
  assert.ok(!load('dead').hidden);
  assert.deepStrictEqual(page.loads.slice(sent), [
    {type: 'getMachineLoad'},
    {type: 'getMachineLoad', machine: 'box'},
    {type: 'getMachineLoad', machine: 'dead'},
  ]);
  // A machine that is renamed keeps its row unfolded and its load,
  // and is asked for by its new name.
  page.pane.load({
    type: 'machineLoad',
    machine: 'box',
    window: 120,
    error: '',
    samples: [[1400, 4, 5, 6]],
  });
  page.pane.machines(
    listing([machine('lab'), machine('dead')], {
      renamed: {name: 'box', newName: 'lab'},
    }),
  );
  assert.deepStrictEqual(legend('lab'), [
    'CPU 4%',
    'Memory 5%',
    'I/O 6%',
    'last 2 min',
  ]);
  fold(page, 'dead');
  assert.deepStrictEqual(page.loads.slice(-2), [
    {type: 'getMachineLoad'},
    {type: 'getMachineLoad', machine: 'lab'},
  ]);
  // The last row folded, the asking ends: no timer is left that would
  // look, three seconds on, whether to ask.
  fold(page, '');
  fold(page, 'lab');
  const looks = page.looks;
  await new Promise(resolve => setTimeout(resolve, 3500));
  assert.strictEqual(page.looks, looks);
  page.win.close();
  console.log('  ok - an unfolded row shows the load of its machine');
}

function testTheExamplesGoIntoTheChatBox() {
  const page = makePane();
  const usage = page.el.querySelector('.machines-usage');
  assert.strictEqual(usage.getAttribute('aria-label'), 'Using /machine');
  assert.match(
    usage.querySelector('.machines-usage-about').textContent,
    /^The \/machine command /,
  );
  const examples = Array.from(usage.querySelectorAll('.machines-example'));
  assert.deepStrictEqual(
    examples.map(example => example.querySelector('code').textContent),
    [
      '/machine add user@host',
      '/machine add <name> <https://url> <password>',
      '/machine rename <name> <new name>',
      '/machine remove <name>',
      '/machine list',
    ],
  );
  const use = examples[4].querySelector('button');
  assert.strictEqual(
    use.getAttribute('aria-label'),
    'Put /machine list into the chat box',
  );
  examples[4].querySelector('code').click();
  assert.deepStrictEqual(page.prompts, []);
  use.click();
  examples[0].querySelector('button').click();
  assert.deepStrictEqual(page.prompts, [
    '/machine list',
    '/machine add user@host',
  ]);
  console.log('  ok - an example goes into the chat box');
}

async function main() {
  testTheListShowsEveryMachineThisOneFirst();
  testRenameIsAnEditBoxInPlaceOfTheName();
  testRebootAndDeleteAskInTheRow();
  testAnotherMachineUnderTheNameGetsARowOfItsOwn();
  testAddAMachine();
  testNothingIsSentWhileTheDaemonIsAway();
  testAGuestSeesTheListAndTheExamples();
  await testAnUnfoldedRowShowsTheLoadOfItsMachine();
  testTheExamplesGoIntoTheChatBox();
  console.log('machinesPane: all tests passed');
}

main().catch(err => {
  console.error('FAIL:', err && err.stack ? err.stack : err);
  process.exit(1);
});
