// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

'use strict';

// A message typed into a RUNNING task waits in the daemon's queue until
// the agent's next model step reads it.  The daemon flags the echo of
// such a message `queued`, and its "Message" panel then carries three
// buttons: Edit (the text becomes an editor in place, whose Save sends
// `editSteerMessage`; the daemon's `steer_edited` gives every page the
// new text), Force (`forceSteerMessage`: stop what the agent is doing
// and hand it the message now) and Delete (`deleteSteerMessage`: take
// it out of the queue).  A `steer_settled` event ends the wait: the
// agent read the message (the buttons go) or the user deleted it
// (`deleted`: the panel goes).  The end of the task takes away any
// buttons left.  An editor that either closes says that the message
// was not edited; so does the daemon's refusal of an edit, to the
// editor that waits for its answer.

const assert = require('assert');
const harness = require('./simplify2_harness');
const {readyTabId, output, send, click, ofType} = harness;
const {shareWithTasks, makeSharePage} = require('./share_helpers');

/** A chat page; its main.js is named for the coverage gate (steerDeleteForce.coverage.js). */
function makePage() {
  return harness.makePage({
    beforeScripts: harness.loadMainCss,
    sourceUrl: 'steer-main.js',
  });
}

function startedPage(task) {
  const {win, posted} = makePage();
  harness.startTask(win, posted, task);
  return {win, posted, tabId: readyTabId(posted)};
}

function steer(win, text, ids, queued) {
  const ev = {type: 'prompt', text, steer: true};
  if (ids) ev.promptIds = ids;
  if (queued) ev.queued = true;
  send(win, ev);
}

function messages(root) {
  return Array.from(root.querySelectorAll('.ev.user-msg'));
}

function buttons(panel) {
  return Array.from(panel.querySelectorAll('.steer-actions button'));
}

function button(panel, label) {
  return buttons(panel).find(b => b.textContent === label);
}

/** Assert *panel* still shows Edit, Force and Delete, each disabled. */
function assertAllDisabled(panel, why) {
  assert.deepStrictEqual(
    buttons(panel).map(b => [b.textContent, b.disabled]),
    [
      ['Edit', true],
      ['Force', true],
      ['Delete', true],
    ],
    why,
  );
}

function shownText(panel) {
  return panel.querySelector('.task-panel-text').textContent;
}

/** Whether a message's text is in sight: under its editor it only keeps the bubble's width. */
function textInSight(win, panel) {
  const style = win.getComputedStyle(panel.querySelector('.task-panel-text'));
  return style.visibility !== 'hidden' && style.height !== '0px';
}

/** The open editor of a message: its box, text box and two buttons; null when closed. */
function editor(panel) {
  const box = panel.querySelector(':scope > .steer-edit-box');
  if (!box) return null;
  return {
    box,
    input: box.querySelector('textarea'),
    cancel: box.querySelector('.steer-edit-cancel'),
    save: box.querySelector('.steer-edit-save'),
  };
}

/** Open the editor of a waiting message and type *text* into it. */
function edit(win, panel, text) {
  click(win, button(panel, 'Edit'));
  harness.typeInto(win, editor(panel).input, text);
  return editor(panel);
}

function key(win, el, init) {
  const ev = new win.KeyboardEvent(
    'keydown',
    Object.assign({bubbles: true, cancelable: true}, init),
  );
  el.dispatchEvent(ev);
  return ev;
}

function edits(posted) {
  return ofType(posted, 'editSteerMessage').map(m => [m.tabId, m.promptIds, m.text]);
}

/** The name the page gave the last edit it sent, which the daemon's answer carries. */
function lastEditId(posted) {
  const id = ofType(posted, 'editSteerMessage').pop().editId;
  assert.ok(id, 'an edit goes out under a name of its own');
  return id;
}

/** The daemon's `steer_edited` event for the edit *editId* (none: another page's). */
function edited(ids, text, editId) {
  return {type: 'steer_edited', steer: true, promptIds: ids, text, editId: editId || 'theirs'};
}

function notes(panel) {
  return Array.from(panel.querySelectorAll('.steer-edit-note')).map(n => n.textContent);
}

function errorBanners(win) {
  return Array.from(output(win).querySelectorAll('.ev.err')).map(b => b.textContent);
}

function testWaitingMessageHasButtons() {
  const {win} = startedPage('Fix the login bug');
  steer(win, 'waiting', ['p-1'], true);
  steer(win, 'read already', ['p-2'], false);
  steer(win, 'sent without an id', null, true);
  const [waiting, read, anonymous] = messages(output(win));
  assert.ok(waiting.classList.contains('steer-waiting'));
  assert.deepStrictEqual(
    buttons(waiting).map(b => b.textContent),
    ['Edit', 'Force', 'Delete'],
  );
  for (const b of buttons(waiting)) {
    assert.strictEqual(b.type, 'button');
    assert.ok(b.title, 'each button says what it does');
  }
  for (const panel of [read, anonymous]) {
    assert.ok(!panel.classList.contains('steer-waiting'));
    assert.strictEqual(buttons(panel).length, 0);
  }
  // The buttons are not part of the message: its text and its folded
  // header read as before.
  assert.strictEqual(waiting.dataset.rawText, 'waiting');
  assert.strictEqual(
    waiting.querySelector('.task-panel-text').textContent,
    'waiting',
  );
  win.close();
  console.log('  ok - a waiting message carries Edit, Force and Delete');
}

function testDeletePostsAndTheDaemonRemovesThePanel() {
  const {win, posted, tabId} = startedPage('Fix the login bug');
  steer(win, 'drop me', ['p-1'], true);
  steer(win, 'keep me', ['p-2'], true);
  const [drop, keep] = messages(output(win));
  const del = button(drop, 'Delete');
  click(win, del);
  click(win, del);
  click(win, button(drop, 'Edit'));
  assert.strictEqual(editor(drop), null, 'nor an edit of what is being deleted');
  assert.deepStrictEqual(
    ofType(posted, 'deleteSteerMessage').map(m => [m.tabId, m.promptIds]),
    [[tabId, ['p-1']]],
    'one command, for the clicked message',
  );
  assertAllDisabled(drop, 'no second click meanwhile');
  assert.ok(drop.isConnected, 'the panel stays until the daemon has deleted');
  send(win, {type: 'steer_settled', steer: true, promptIds: ['p-1'], deleted: true});
  assert.deepStrictEqual(messages(output(win)), [keep]);
  assert.strictEqual(buttons(keep).length, 3, 'the other message still waits');
  win.close();
  console.log('  ok - Delete asks the daemon, whose answer removes the panel');
}

function testForcePostsAndReadingRemovesTheButtons() {
  const {win, posted, tabId} = startedPage('Fix the login bug');
  steer(win, 'now please', ['p-1'], true);
  const [msg] = messages(output(win));
  click(win, button(msg, 'Force'));
  assert.deepStrictEqual(
    ofType(posted, 'forceSteerMessage').map(m => [m.tabId, m.promptIds]),
    [[tabId, ['p-1']]],
  );
  assertAllDisabled(msg, 'no second click before the daemon answers');
  // The agent read it: the message stays, its buttons go.
  send(win, {type: 'steer_settled', steer: true, promptIds: ['p-1']});
  assert.ok(msg.isConnected);
  assert.ok(!msg.classList.contains('steer-waiting'));
  assert.strictEqual(msg.querySelector('.steer-actions'), null);
  // A settle that names nothing on the page changes nothing.
  send(win, {type: 'steer_settled', steer: true, promptIds: ['p-9'], deleted: true});
  send(win, {type: 'steer_settled', steer: true});
  assert.deepStrictEqual(messages(output(win)), [msg]);
  win.close();
  console.log('  ok - Force asks the daemon; a read message loses its buttons');
}

function testTaskEndRemovesLeftoverButtons() {
  const {win, tabId} = startedPage('Fix the login bug');
  steer(win, 'too late', ['p-1'], true);
  edit(win, messages(output(win))[0], 'too late, reworded');
  send(win, {type: 'task_done', tabId});
  const [msg] = messages(output(win));
  assert.ok(msg.closest('.trajectory'), 'the ended task is folded');
  assert.strictEqual(buttons(msg).length, 0);
  assert.ok(!msg.classList.contains('steer-waiting'));
  // The editor goes with the buttons: the message runs as it reads,
  // and says so.
  assert.strictEqual(editor(msg), null);
  assert.ok(!msg.classList.contains('steer-editing'));
  assert.strictEqual(shownText(msg), 'too late');
  assert.deepStrictEqual(notes(msg), [
    'This message waits no longer: it was not edited.',
  ]);
  win.close();
  console.log('  ok - the end of the task takes the buttons and the editor away');
}

function testEditOpensAnEditorInPlace() {
  const {win, posted} = startedPage('Fix the login bug');
  const words = 'first line\nsecond line\nthird line';
  steer(win, words, ['p-1'], true);
  const [msg] = messages(output(win));
  click(win, button(msg, 'Edit'));
  const ed = editor(msg);
  assert.ok(msg.classList.contains('steer-editing'));
  assert.strictEqual(ed.input.value, words, 'the editor holds the message');
  assert.strictEqual(ed.input.rows, 3, 'on as many rows as it has lines');
  assert.strictEqual(win.document.activeElement, ed.input);
  assert.strictEqual(ed.box.previousElementSibling, msg.querySelector('.task-panel-text'));
  assert.deepStrictEqual([ed.cancel.textContent, ed.save.textContent], ['Cancel', 'Save']);
  // The editor stands in for the text and for the message's buttons.
  assert.ok(!textInSight(win, msg));
  assert.ok(!harness.isDisplayed(win, msg.querySelector('.steer-actions')));
  assert.ok(harness.isDisplayed(win, ed.input));
  harness.typeInto(win, ed.input, 'one\ntwo\nthree\nfour\nfive');
  assert.strictEqual(ed.input.rows, 5, 'the box grows with the text');
  // Shift+Enter breaks the line, an input method's Enter is its own,
  // and any other key is typed.
  for (const init of [
    {key: 'Enter', shiftKey: true},
    {key: 'Enter', isComposing: true},
    {key: 'Escape', keyCode: 229},
    {key: 'a'},
  ]) {
    assert.ok(!key(win, ed.input, init).defaultPrevented, JSON.stringify(init));
    assert.ok(editor(msg), 'the editor stays open');
  }
  // Escape cancels: the message reads as before, and the keyboard is
  // back on the button that opened the editor.
  assert.ok(key(win, ed.input, {key: 'Escape'}).defaultPrevented);
  assert.strictEqual(editor(msg), null);
  assert.ok(!msg.classList.contains('steer-editing'));
  assert.ok(textInSight(win, msg));
  assert.strictEqual(shownText(msg), words);
  assert.strictEqual(win.document.activeElement, button(msg, 'Edit'));
  // So does Cancel, and Save on a text left as it was.  Nothing is sent.
  click(win, edit(win, msg, 'never mind').cancel);
  assert.strictEqual(editor(msg), null);
  click(win, button(msg, 'Edit'));
  click(win, editor(msg).save);
  assert.strictEqual(editor(msg), null);
  assert.strictEqual(win.document.activeElement, button(msg, 'Edit'));
  assert.deepStrictEqual(edits(posted), []);
  assert.strictEqual(msg.dataset.rawText, words);
  win.close();
  console.log('  ok - Edit opens an editor in place; Escape and Cancel close it');
}

function testSaveAsksTheDaemonWhoseAnswerShowsTheText() {
  const {win, posted, tabId} = startedPage('Fix the login bug');
  steer(win, 'old words', ['p-1'], true);
  steer(win, 'another message', ['p-2'], true);
  const [msg, other] = messages(output(win));
  const ed = edit(win, msg, 'new words');
  assert.ok(key(win, ed.input, {key: 'Enter'}).defaultPrevented, 'Enter saves');
  assert.deepStrictEqual(edits(posted), [[tabId, ['p-1'], 'new words']]);
  // The editor is locked until the daemon answers, but for Cancel.
  assert.ok(ed.input.readOnly);
  assert.ok(ed.save.disabled);
  assert.ok(!ed.cancel.disabled);
  key(win, ed.input, {key: 'Enter'});
  click(win, ed.save);
  assert.strictEqual(edits(posted).length, 1, 'one edit is one command');
  assert.strictEqual(shownText(msg), 'old words', 'the daemon has the say');
  send(win, edited(['p-1'], 'new words', lastEditId(posted)));
  assert.strictEqual(editor(msg), null, 'the answer closes the editor');
  assert.strictEqual(win.document.activeElement, button(msg, 'Edit'));
  assert.strictEqual(shownText(msg), 'new words');
  assert.strictEqual(msg.dataset.rawText, 'new words');
  assert.deepStrictEqual(
    buttons(msg).map(b => [b.textContent, b.disabled]),
    [['Edit', false], ['Force', false], ['Delete', false]],
    'the message still waits',
  );
  assert.strictEqual(shownText(other), 'another message');
  // An edit made on another page reaches a message being edited here:
  // the text under the editor is the daemon's, the draft is the user's.
  edit(win, msg, 'my draft');
  send(win, edited(['p-1'], 'theirs'));
  assert.strictEqual(editor(msg).input.value, 'my draft');
  assert.strictEqual(msg.dataset.rawText, 'theirs');
  // So it does while this page's edit waits for its answer, which
  // alone closes the editor.  Save pressed as a button leaves the
  // keyboard in the editor: a disabled button would drop it.
  editor(msg).save.focus();
  click(win, editor(msg).save);
  assert.strictEqual(win.document.activeElement, editor(msg).input);
  send(win, edited(['p-1'], 'theirs again'));
  assert.ok(editor(msg).input.readOnly, 'still waiting');
  assert.strictEqual(msg.dataset.rawText, 'theirs again');
  send(win, edited(['p-1'], 'my draft', lastEditId(posted)));
  assert.strictEqual(editor(msg), null);
  assert.strictEqual(win.document.activeElement, button(msg, 'Edit'));
  // Cancel while the daemon has not answered closes the editor, and
  // the message may be edited again.  Each answer is its own edit's:
  // the first edit, which the daemon makes all the same, shows; the
  // second editor closes on the second.
  click(win, edit(win, msg, 'first try').save);
  const first = lastEditId(posted);
  click(win, editor(msg).cancel);
  assert.strictEqual(editor(msg), null);
  click(win, edit(win, msg, 'second try').save);
  send(win, edited(['p-1'], 'first try', first));
  assert.strictEqual(shownText(msg), 'first try');
  assert.ok(editor(msg).input.readOnly, 'the second edit still waits');
  send(win, edited(['p-1'], 'second try', lastEditId(posted)));
  assert.strictEqual(editor(msg), null);
  assert.strictEqual(shownText(msg), 'second try');
  // A folded message previews its new text, without the editor's chrome.
  click(win, other.querySelector('.task-panel-h'));
  send(win, edited(['p-2'], 'reworded'));
  assert.strictEqual(harness.collapsedHeaderText(other), 'Message reworded');
  // An edit that names no message of the page changes nothing.
  send(win, edited(['p-9'], 'nobody'));
  send(win, {type: 'steer_edited', steer: true});
  assert.deepStrictEqual(
    messages(output(win)).map(m => m.dataset.rawText),
    ['second try', 'reworded'],
  );
  win.close();
  console.log('  ok - Save asks the daemon, whose answer gives every page the text');
}

function testRefusedEditSaysWhy() {
  const {win, posted, tabId} = startedPage('Fix the login bug');
  const gone = 'This message waits no longer: it was not edited.';
  steer(win, 'too slow', ['p-1'], true);
  steer(win, 'not mine', ['p-2'], true);
  const [slow, theirs] = messages(output(win));
  // The agent read the message while its editor was open: the message
  // says that the edit was not saved.  The daemon's refusal of the edit
  // that crossed the read finds no editor waiting and adds nothing.
  click(win, edit(win, slow, 'too slow, corrected').save);
  send(win, {type: 'steer_settled', steer: true, promptIds: ['p-1']});
  assert.strictEqual(editor(slow), null);
  assert.strictEqual(buttons(slow).length, 0);
  assert.strictEqual(shownText(slow), 'too slow');
  assert.deepStrictEqual(notes(slow), [gone]);
  // The daemon's refusal of the page's last edit (of another page's: `theirs`).
  const refused = (ids, text, theirs) => ({
    type: 'error', code: 'steer_edit_refused', tabId, promptIds: ids, text,
    editId: theirs || lastEditId(posted),
  });
  send(win, refused(['p-1'], gone));
  assert.deepStrictEqual(notes(slow), [gone], 'one note');
  assert.strictEqual(slow.querySelector('.steer-edit-note').getAttribute('role'), 'status');
  // A refusal that leaves the message waiting (somebody else's): the
  // editor closes, the note says why and the keyboard is back on Edit.
  click(win, edit(win, theirs, 'mine now').save);
  const reason = 'Only who wrote a message can edit it.';
  send(win, refused(['p-2'], reason));
  assert.strictEqual(editor(theirs), null);
  assert.strictEqual(shownText(theirs), 'not mine');
  assert.deepStrictEqual(notes(theirs), [reason]);
  assert.strictEqual(buttons(theirs).length, 3, 'it still waits');
  assert.strictEqual(win.document.activeElement, button(theirs, 'Edit'));
  // The note is no part of the message: a copy of it is its text.
  assert.strictEqual(win.PanelCopy.getRawText(theirs), 'not mine');
  // The next edit takes the note away.  The refusal of an edit another
  // page sent (a machine the tab is bound to tells every page that
  // shows the tab) leaves its editor as it is, before it is saved and
  // while it waits for its own answer.
  click(win, button(theirs, 'Edit'));
  assert.deepStrictEqual(notes(theirs), []);
  send(win, refused(['p-2'], reason, 'another-page'));
  assert.strictEqual(editor(theirs).input.value, 'not mine');
  assert.deepStrictEqual(notes(theirs), []);
  // An empty text is the daemon's to refuse, as any other.
  const empty = 'A message cannot be empty: delete it instead.';
  harness.typeInto(win, editor(theirs).input, '  \n ');
  click(win, editor(theirs).save);
  assert.deepStrictEqual(edits(posted).pop(), [tabId, ['p-2'], '  \n ']);
  send(win, refused(['p-2'], reason, 'another-page'));
  assert.ok(editor(theirs).input.readOnly, 'still waiting');
  assert.deepStrictEqual(notes(theirs), []);
  send(win, refused(['p-2'], empty));
  assert.deepStrictEqual(notes(theirs), [empty]);
  // The transcript of a tab off screen is told there.
  click(win, edit(win, theirs, 'once more').save);
  const {first} = harness.twoTabs(win);
  send(win, refused(['p-2'], 'Refused off screen.'));
  harness.clickTab(win, first);
  assert.deepStrictEqual(notes(messages(output(win))[1]), ['Refused off screen.']);
  // A refusal that names no message of the page, or a tab it has not,
  // changes nothing.  None is an error of the transcript.
  send(win, refused(['p-404'], 'Nothing to edit.'));
  send(win, Object.assign(refused(['p-2'], 'x'), {tabId: 'no-such-tab'}));
  assert.deepStrictEqual(notes(messages(output(win))[1]), ['Refused off screen.']);
  assert.deepStrictEqual(errorBanners(win), []);
  assert.strictEqual(edits(posted).length, 4);
  win.close();
  console.log('  ok - an edit the daemon refuses says why under the message');
}

function replay(win, tabId, running, events) {
  if (running) send(win, {type: 'status', running: true, tabId, startTs: Date.now()});
  send(win, {type: 'task_events', tabId, task: 'replayed', task_id: 't-1', events});
}

function testReplay() {
  const queued = id => ({
    type: 'prompt', text: 'msg ' + id, steer: true, promptIds: [id], queued: true,
  });
  // A running task: what still waits has its buttons back after a reload.
  let page = makePage();
  replay(page.win, readyTabId(page.posted), true, [
    {type: 'prompt', text: 'the task'},
    queued('p-1'),
    queued('p-2'),
    queued('p-3'),
    {type: 'steer_edited', steer: true, promptIds: ['p-1'], text: 'msg p-1, edited'},
    {type: 'steer_settled', steer: true, promptIds: ['p-1']},
    {type: 'steer_settled', steer: true, promptIds: ['p-2'], deleted: true},
  ]);
  let shown = messages(output(page.win));
  assert.deepStrictEqual(
    shown.map(m => [m.dataset.rawText, shownText(m), buttons(m).length]),
    [['msg p-1, edited', 'msg p-1, edited', 0], ['msg p-3', 'msg p-3', 3]],
    'an edited message reads as the agent read it',
  );
  page.win.close();
  // A finished task: nothing waits (p-1 was never read: the task ended
  // first), and a deleted message is not shown.
  page = makePage();
  replay(page.win, readyTabId(page.posted), false, [
    {type: 'prompt', text: 'the task'},
    queued('p-1'),
    queued('p-2'),
    {type: 'steer_settled', steer: true, promptIds: ['p-2'], deleted: true},
    {type: 'result', text: 'done'},
  ]);
  shown = messages(output(page.win));
  assert.deepStrictEqual(
    shown.map(m => [m.dataset.rawText, buttons(m).length]),
    [['msg p-1', 0]],
  );
  page.win.close();
  console.log('  ok - a replay shows what waits, and no deleted message');
}

// The export of the task on screen is a copy of its panels; the export
// of any other task is a replay of its events.  Neither has buttons.
function testSharedPageHasNoButtons() {
  const {win, posted} = startedPage('Fix the login bug');
  steer(win, 'still waiting', ['p-1'], true);
  edit(win, messages(output(win))[0], 'being reworded');
  const waiting = {
    type: 'prompt', text: 'waits elsewhere', steer: true, promptIds: ['p-7'], queued: true,
  };
  const msg = shareWithTasks({win, posted}, [
    {task: 'another task', task_id: 'task-other', events: [waiting]},
  ]);
  assert.ok(msg, 'the chat is exported');
  const sw = makeSharePage(msg.html);
  const shared = messages(sw.document);
  assert.deepStrictEqual(
    shared.map(m => m.querySelector('.task-panel-text').textContent).sort(),
    ['still waiting', 'waits elsewhere'],
  );
  for (const m of shared) {
    assert.strictEqual(m.querySelector('.steer-actions'), null);
    assert.ok(!m.classList.contains('steer-waiting'));
    assert.strictEqual(editor(m), null, 'nor an editor');
    assert.ok(!m.classList.contains('steer-editing'));
    assert.deepStrictEqual(notes(m), [], 'nor a word about an edit');
  }
  const own = messages(output(win))[0];
  assert.strictEqual(buttons(own).length, 3, 'the page keeps its own');
  assert.strictEqual(editor(own).input.value, 'being reworded', 'and its editor');
  sw.close();
  win.close();
  console.log('  ok - a shared page shows the messages without buttons');
}

function main() {
  testWaitingMessageHasButtons();
  testDeletePostsAndTheDaemonRemovesThePanel();
  testForcePostsAndReadingRemovesTheButtons();
  testTaskEndRemovesLeftoverButtons();
  testEditOpensAnEditorInPlace();
  testSaveAsksTheDaemonWhoseAnswerShowsTheText();
  testRefusedEditSaysWhy();
  testReplay();
  testSharedPageHasNoButtons();
  console.log('steerDeleteForce: all tests passed');
}

main();
