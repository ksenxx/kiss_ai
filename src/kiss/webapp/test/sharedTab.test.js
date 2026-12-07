// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// End-to-end (jsdom) tests of the tab of a chat another user shared
// (media/main.js, "sharing-coverage"): the real chat.html, main.js and
// voice.js over a recording transport.
//
// * The daemon says on the `task_events` replay frame and on the
//   `status` frames of a tab what its user may do in the chat shown
//   there: `access` ("owner", "full" or "read") and `sharedBy`.
// * A chat shared read-only says so above the text box ("Shared by
//   alice@example.com: read-only") and takes nothing: the text box,
//   Send, Stop, Attach files, Inject promptlet and the mic are
//   disabled, a mic that is on
//   is turned off, words dictated meanwhile are dropped, a file dragged
//   over the composer is shown as refused and not attached when it is
//   dropped, and sendMessage posts nothing.  Its transcript shows no
//   Stop on a running tool's panel and no Force or Delete under a
//   waiting message.
// * A task of the user's own that runs in a chat made read-only stays
//   theirs to stop and to answer: Stop is not disabled while the
//   task's settings name them (`task_settings`: `user`, judged by the
//   `users` event of the machine the chat lives on), and the text box
//   and Send are not while the box is the answer box of a question the
//   daemon asks of them by name.  No message is sent all the same.
//   The owner of the machine owns every task that is no guest's,
//   whatever address it was sent under.  The promptlet picker closes
//   when the chat is made read-only: no promptlet becomes an answer.
//   A task that ends with nothing but its `status` (one of its tab,
//   or one that names no tab, for the chat on screen) takes its
//   question along, unless its machine is lost.
// * A chat shared in full says who shared it ("Shared by
//   alice@example.com") and works like the user's own.
// * The agent of a running task hears the user it runs for and nobody
//   else, and the daemon says on every `askUser` who that is
//   (`answerer`: an address, '' for the owner of the machine).  The
//   question of a task that runs for another user is that user's to
//   answer, in a shared chat and in the user's own: the text box does
//   not become its answer box, what is typed there goes out as a
//   message (which the daemon keeps until the task has ended), and the
//   Question panel says who can answer while the question is open: the
//   line goes when the question is answered or closed, when its task
//   ends and when the daemon asks the next one, and no refusal writes
//   it under a question that is over.  The user's own task in a shared
//   chat asks them as ever.
//   A question that comes before the daemon said who the
//   page's user is waits for that, in a message box, whatever box the
//   page gave it before; only what is about that question ends its
//   wait.  An open question is judged again whenever the machine says
//   who the user is, also between a replay of the chat and the daemon
//   asking the question again: its answer box closes or opens with
//   that.  Not once the page has sent its answer or closed its answer
//   box with that of another tab that shows it (the daemon alone says
//   what becomes of the question then), nor once the daemon closed
//   the question in a tab that shows it (it is over in all of them).
//   What the page was told of its user
//   may be out of date when the answer is sent, so the page guesses
//   nothing about a sent answer: it goes out under an id of the page
//   (`answerId`), and the one the daemon refuses (`error` with the
//   code `answer_refused`, that id and the `questionId`) comes back to
//   the text box.  Unless no question takes the answer any more
//   (`closed`), that question is the asked user's from then on, in
//   every tab of the page that shows it, and no other question is
//   touched: until the machine, which named a user who is not asked,
//   names the asked one (the user signed in again).  The text comes
//   back in the tab that sent it, also when
//   that tab is not back yet after a reload, or has another id by
//   then (a sub-agent's).  A question asked again gets back the
//   answers the page holds for it (sent, or kept across a reload), and
//   a kept answer whose question is over comes back as a message.
// * A chat of the user's own ("owner", or no field at all from a daemon
//   that does not share) is as it was before sharing.
// * The state is the tab's: another tab does not show it, and it holds
//   while another tab is on screen and across an outage.  The replay is
//   the last word (one without the field is the user's own chat); a
//   `status` frame without the field changes nothing.
// * A file on screen keeps the composer's buttons of the chat it stands
//   for; when that chat closes, they become those of the chat the file
//   stands for next, and nothing is disabled once no chat is left.
// * The daemon's refusals (`error` with one of the access texts) are
//   shown, and a refused prompt comes back to the text box.
//
// * Only its owner edits the tags of a task: the Tags row of the Task
//   Info panel shows the tags of a shared chat's task without controls.
//
// The chat header's project drop-down, which a shared chat does not
// have, is part of the projects gate (projectsPage.test.js).

'use strict';

const assert = require('assert');
const {
  makePage,
  send,
  clickTab,
  readyTabId,
  twoTabs,
  ofType,
  output,
  settle,
  waitFor,
  answering,
  pickMachine,
} = require('./simplify2_harness');
const {makeRunner, key} = require('./ui_antipattern_harness');
const {finishedSession, sendHistory, rowByTitle} = require('./history_helpers');
const {makeVoicePage, feed, lastProcessor} = require('./voice_page_helpers');
const {announceRetaggedSubagent} = require('./subagent_tab_helpers');
const {installTokenisedCss} = require('./designTokens');

const windows = [];
const {test, report} = makeRunner({windows});

const ALICE = 'alice@example.com';
const BOB = 'bob@example.com';
const SOURCE_URL = 'sharing-main.js';
const READ_ONLY = 'This is shared with you read-only.';
const OWNER_ONLY = 'Only its owner can do this.';
const QUESTION_CLOSED = 'That question is open no longer.';

// What the composer looks like for each access.
const OWN = {notice: null, readOnly: false, disabled: []};
const FULL = {notice: 'Shared by ' + ALICE, readOnly: false, disabled: []};
const READ = {
  notice: 'Shared by ' + ALICE + ': read-only',
  readOnly: true,
  disabled: [
    'task-input',
    'send-btn',
    'stop-btn',
    'upload-btn',
    'tricks-btn',
    'dictate-btn',
  ],
};

/** A page whose daemon is connected; `tab` is its first tab. */
function openPage(opts) {
  const page = makePage(
    Object.assign({bodyClass: 'remote-chat', sourceUrl: SOURCE_URL}, opts),
  );
  windows.push(page.win);
  send(page.win, {type: 'daemonStatus', connected: true});
  return Object.assign(page, {tab: readyTabId(page.posted)});
}

function byId(win, id) {
  return win.document.getElementById(id);
}

/** The daemon's replay of a chat into tab `tabId`, with `extra` fields. */
function replay(win, tabId, extra) {
  send(
    win,
    Object.assign(
      {
        type: 'task_events',
        tabId,
        events: [],
        task: 'the task',
        chat_id: 'chat-' + tabId,
      },
      extra,
    ),
  );
}

/** A `status` frame of tab `tabId`, with `extra` fields. */
function status(win, tabId, extra) {
  send(win, Object.assign({type: 'status', tabId, running: false}, extra));
}

/**
 * What the composer shows: the notice above the text box (null while it
 * is hidden), whether the page is marked read-only, and the controls
 * that are disabled, of those that write to the chat or type for it
 * (the voice trigger included, which never is).
 */
function composer(win) {
  const notice = byId(win, 'share-notice');
  return {
    notice: notice.hidden ? null : notice.textContent,
    readOnly: win.document.body.classList.contains('shared-read-only'),
    disabled: [
      'task-input',
      'send-btn',
      'stop-btn',
      'upload-btn',
      'tricks-btn',
      'dictate-btn',
      'voice-btn',
    ].filter(id => byId(win, id).disabled),
  };
}

/** Put `text` in the text box and press Enter there. */
function typeAndEnter(win, text) {
  const inp = byId(win, 'task-input');
  inp.value = text;
  key(win, inp, 'Enter');
}

/** The messages of `types` the page posted since index `from`. */
function sentSince(posted, from, types) {
  return posted.slice(from).filter(m => types.includes(m.type));
}

const WRITES = ['submit', 'appendUserMessage', 'userAnswer', 'stop'];

/** The page's user is `me`, one of the users who may sign in. */
function signedInAs(win, me) {
  send(win, {type: 'users', me, isOwner: false, chat: false, users: []});
}

/** The row of a `users` event for the user `email`, the machine's owner or a guest. */
function listedUser(email, owner) {
  return {email, owner, online: false, lastLogin: 0};
}

/**
 * The page's user is the owner of the machine, signed in as `me`
 * (nowhere without it); the users `guests` may sign in there too.
 */
function ownsTheMachine(win, me = '', guests = []) {
  const users = guests.map(email => listedUser(email, false));
  if (me) users.unshift(listedUser(me, true));
  send(win, {type: 'users', me, isOwner: true, chat: false, users});
}

/** Registered machine `machine` says who the page's user is there: `me`, its owner or not. */
function machineSays(win, machine, me, isOwner) {
  send(win, {
    type: 'users',
    forwarded: true,
    machine,
    me,
    isOwner,
    chat: false,
    users: [],
  });
}

/** The daemon's machines: this one and the registered vm, which answers it or not. */
function vmAnswers(win, answers) {
  send(win, {
    type: 'machines',
    machines: [
      {name: 'laptop', local: true, status: 'reachable'},
      {name: 'vm', local: false, status: answers ? 'reachable' : 'down'},
    ],
  });
}

/**
 * A page whose first tab shows a chat of the registered machine vm,
 * where a task runs; vm said that the page's user is its owner.
 */
function openOnVm() {
  const page = openPage();
  ownsTheMachine(page.win);
  vmAnswers(page.win, true);
  send(page.win, {type: 'tabMachines', machines: {[page.tab]: 'vm'}});
  machineSays(page.win, 'vm', '', true);
  status(page.win, page.tab, {running: true});
  return page;
}

/**
 * The daemon's `askUser` of `question` in tab `tabId`.  It says who
 * alone can answer (`answerer`: an address, '' for the owner of the
 * machine); a daemon that does not share says nothing.
 */
function askUser(tabId, question, answerer) {
  const ev = {type: 'askUser', question, questionId: 'q-' + question, tabId};
  if (answerer !== undefined) ev.answerer = answerer;
  return ev;
}

/** The agent's call of the tool that asks `question`, as a transcript has it. */
function questionCall(question) {
  return {
    type: 'tool_call',
    name: 'ask_user_question',
    extras: {question},
    callId: 41,
    ts: Date.now(),
  };
}

/** The agent of tab `tabId` asks `question`: its Question panel, then the ask. */
function ask(win, tabId, question, answerer) {
  send(win, Object.assign(questionCall(question), {tabId}));
  send(win, askUser(tabId, question, answerer));
}

/** What the Question panels on screen say about who can answer, in order. */
function questionNotes(win) {
  return Array.from(
    output(win).querySelectorAll('.tc-question > .tc-question-note'),
    note => note.textContent,
  );
}

/** What the page wrote to the daemon since index `from`: [type, text, tab]. */
function written(posted, from) {
  return sentSince(posted, from, WRITES).map(m => [
    m.type,
    m.prompt || m.answer || '',
    m.tabId,
  ]);
}

/** The daemon's tab registry now lists the chat tabs `ids`. */
function registryLists(win, ids) {
  send(win, {
    type: 'tabs_state',
    tabs: ids.map(id => ({tabId: id, chatId: '', title: 'new chat'})),
  });
}

/** The names on the chips of the files attached to the chat on screen. */
function chips(win) {
  return Array.from(
    win.document.querySelectorAll('#file-chips .file-chip'),
    chip => chip.querySelector('span:not(.fc-icon)').textContent,
  );
}

/**
 * Drag a PDF named `name` over the composer and drop it there.  Returns
 * whether the composer lit up under it and the drop effect the page
 * left on the drag (the browser starts a file's as 'copy').
 */
function dragAndDrop(win, name) {
  const box = byId(win, 'input-container');
  const dataTransfer = {
    dropEffect: 'copy',
    files: [new win.File(['bytes'], name, {type: 'application/pdf'})],
  };
  const over = new win.Event('dragover', {bubbles: true, cancelable: true});
  over.dataTransfer = dataTransfer;
  box.dispatchEvent(over);
  const lit = box.classList.contains('drag-over');
  const drop = new win.Event('drop', {bubbles: true, cancelable: true});
  drop.dataTransfer = dataTransfer;
  box.dispatchEvent(drop);
  return {lit, effect: dataTransfer.dropEffect};
}

test('a chat shared read-only says so and takes no message', () => {
  const {win, posted, tab} = openPage();
  signedInAs(win, BOB);
  assert.deepStrictEqual(composer(win), OWN, 'a new chat is the user\u2019s own');
  replay(win, tab, {access: 'read', sharedBy: ALICE});
  assert.deepStrictEqual(composer(win), READ);
  const notice = byId(win, 'share-notice');
  assert.strictEqual(notice.getAttribute('role'), 'status');
  assert.strictEqual(
    notice.parentElement,
    byId(win, 'input-container'),
    'the notice is part of the composer',
  );
  assert.ok(
    notice.compareDocumentPosition(byId(win, 'task-input')) &
      win.Node.DOCUMENT_POSITION_FOLLOWING,
    'the notice comes before the text box',
  );

  // Whatever gets past the disabled controls is stopped by sendMessage:
  // Enter in the box and a press of Send post nothing, and the text
  // stays where it is.
  const from = posted.length;
  typeAndEnter(win, 'hello');
  byId(win, 'send-btn').click();
  assert.deepStrictEqual(sentSince(posted, from, WRITES), []);
  assert.strictEqual(byId(win, 'task-input').value, 'hello');

  // A running task of that chat is followed, not stopped or steered.
  status(win, tab, {running: true, access: 'read', sharedBy: ALICE});
  assert.deepStrictEqual(composer(win), READ);
  byId(win, 'stop-btn').click();
  typeAndEnter(win, 'do it otherwise');
  // Its question is not the reader's to answer: the text box does not
  // become an answer box.
  send(win, askUser(tab, 'Which branch?', ALICE));
  assert.strictEqual(answering(win), false);
  assert.deepStrictEqual(composer(win), READ);
  typeAndEnter(win, 'main');
  // Nor is one that names nobody (the daemon found no task waiting on
  // it) known to be theirs: nothing can be typed under it.
  send(win, {type: 'askUserDone', tabId: tab});
  send(win, askUser(tab, 'Which tag?'));
  assert.strictEqual(answering(win), true);
  assert.deepStrictEqual(composer(win), READ);
  typeAndEnter(win, 'v1');
  assert.deepStrictEqual(sentSince(posted, from, WRITES), []);
});

test('a chat shared in full says who shared it and works as before', () => {
  const {win, posted, tab} = openPage();
  signedInAs(win, BOB);
  replay(win, tab, {access: 'full', sharedBy: ALICE});
  assert.deepStrictEqual(composer(win), FULL);

  let from = posted.length;
  typeAndEnter(win, 'hello');
  assert.deepStrictEqual(written(posted, from), [['submit', 'hello', tab]]);
  // The task runs, for the user who sent it: a message steers it, Stop
  // stops it, its question is answered.
  status(win, tab, {running: true, access: 'full', sharedBy: ALICE});
  assert.deepStrictEqual(composer(win), FULL);
  from = posted.length;
  typeAndEnter(win, 'and then this');
  ask(win, tab, 'Which branch?', BOB);
  assert.strictEqual(answering(win), true);
  assert.deepStrictEqual(questionNotes(win), []);
  typeAndEnter(win, 'main');
  byId(win, 'stop-btn').click();
  assert.deepStrictEqual(written(posted, from), [
    ['appendUserMessage', 'and then this', tab],
    ['userAnswer', 'main', tab],
    ['stop', '', tab],
  ]);
});

/**
 * The `task_settings` event of a task: its settings say whom it runs
 * for, `user`, or nobody for a task that nobody signed in sent, which
 * is the machine owner's.
 */
function taskSettings(user) {
  const settings = {task_id: 'task-1'};
  if (user) settings.user = user;
  return {type: 'task_settings', settings};
}

/** A read-only chat's composer in which the controls `ids` are not disabled. */
function readBut(...ids) {
  const disabled = READ.disabled.filter(id => !ids.includes(id));
  return Object.assign({}, READ, {disabled});
}

/**
 * The daemon replays the read-only chat in the tab of `page`, where
 * Bob's task runs still and its `question` is not answered yet.
 */
function replayAsking(page, question) {
  const read = {access: 'read', sharedBy: ALICE};
  const events = [taskSettings(BOB), questionCall(question)];
  replay(page.win, page.tab, Object.assign({task_id: 'task-1', events}, read));
  const running = Object.assign({running: true, attached: true}, read);
  status(page.win, page.tab, running);
}

test('a chat made read-only leaves its user the task of their own that runs there: they stop it and answer its question', () => {
  const {win, posted, tab} = openPage();
  const inp = byId(win, 'task-input');
  const noStop = () => win.document.body.classList.contains('shared-no-stop');
  signedInAs(win, BOB);
  // Bob's task runs in the chat Alice shared with him in full, and she
  // makes the chat read-only meanwhile.  The task works with Bob's
  // keys: Stop stays his.  A message is not sent.
  replay(win, tab, {access: 'full', sharedBy: ALICE});
  status(win, tab, {running: true, access: 'full', sharedBy: ALICE});
  send(win, Object.assign(taskSettings(BOB), {tabId: tab}));
  status(win, tab, {running: true, access: 'read', sharedBy: ALICE});
  assert.deepStrictEqual(composer(win), readBut('stop-btn'));
  assert.strictEqual(noStop(), false);
  let from = posted.length;
  typeAndEnter(win, 'and then this');
  byId(win, 'send-btn').click();
  byId(win, 'stop-btn').click();
  assert.deepStrictEqual(written(posted, from), [['stop', '', tab]]);

  // Its question is his to answer: the text box is the answer box
  // while the question is open, and takes no message once it is closed.
  ask(win, tab, 'Which branch?', BOB);
  assert.strictEqual(answering(win), true);
  assert.deepStrictEqual(
    composer(win),
    readBut('stop-btn', 'task-input', 'send-btn'),
  );
  from = posted.length;
  typeAndEnter(win, 'main');
  assert.deepStrictEqual(written(posted, from), [['userAnswer', 'main', tab]]);
  send(win, {type: 'askUserDone', tabId: tab});
  assert.deepStrictEqual(composer(win), readBut('stop-btn'));
  assert.strictEqual(inp.value, 'and then this', 'the message is back');
  key(win, inp, 'Enter');
  assert.deepStrictEqual(written(posted, from), [['userAnswer', 'main', tab]]);
  // So it is for a question that is open when the chat is made read-only.
  status(win, tab, {running: true, access: 'full', sharedBy: ALICE});
  ask(win, tab, 'Which tag?', BOB);
  status(win, tab, {running: true, access: 'read', sharedBy: ALICE});
  assert.deepStrictEqual(
    composer(win),
    readBut('stop-btn', 'task-input', 'send-btn'),
  );
  from = posted.length;
  typeAndEnter(win, 'v1');
  assert.deepStrictEqual(written(posted, from), [['userAnswer', 'v1', tab]]);
  assert.deepStrictEqual(composer(win), readBut('stop-btn'));

  // A task that runs there for somebody else is followed, not stopped:
  // Alice's, and one that nobody signed in sent, which is the machine
  // owner's and so this page's user's once the machine says that.
  for (const user of [ALICE, '']) {
    send(win, Object.assign(taskSettings(user), {tabId: tab}));
    assert.deepStrictEqual(composer(win), READ);
    assert.strictEqual(noStop(), true);
  }
  ownsTheMachine(win);
  assert.deepStrictEqual(composer(win), readBut('stop-btn'));
  signedInAs(win, BOB);
  assert.deepStrictEqual(composer(win), READ);

  // Who the user is, the machine the chat lives on says: on vm this
  // page's user is Bob and not its owner, whatever they are here.
  const far = openOnVm();
  machineSays(far.win, 'vm', BOB, false);
  status(far.win, far.tab, {running: true, access: 'read', sharedBy: ALICE});
  send(far.win, Object.assign(taskSettings(''), {tabId: far.tab}));
  assert.deepStrictEqual(composer(far.win), READ);
  send(far.win, Object.assign(taskSettings(BOB), {tabId: far.tab}));
  assert.deepStrictEqual(composer(far.win), readBut('stop-btn'));

  // A page that is loaded while the task runs is told that it runs
  // before the task's settings come with the transcript, and who its
  // user is at any time: the task is nobody's until both are known.
  const late = openPage();
  const transcript = user => ({
    access: 'read',
    sharedBy: ALICE,
    task_id: 'task-1',
    events: [taskSettings(user)],
  });
  status(late.win, late.tab, {
    running: true,
    attached: true,
    access: 'read',
    sharedBy: ALICE,
  });
  replay(late.win, late.tab, transcript(BOB));
  assert.deepStrictEqual(composer(late.win), READ);
  signedInAs(late.win, BOB);
  assert.deepStrictEqual(composer(late.win), readBut('stop-btn'));
  replay(late.win, late.tab, transcript(ALICE));
  assert.deepStrictEqual(composer(late.win), READ);
  replay(late.win, late.tab, transcript(BOB));
  assert.deepStrictEqual(composer(late.win), readBut('stop-btn'));
  // The next task there is nobody's until its settings have come.
  send(late.win, {type: 'clear', tabId: late.tab});
  status(late.win, late.tab, {running: true, access: 'read', sharedBy: ALICE});
  assert.deepStrictEqual(composer(late.win), READ);
});

test('the owner of a machine keeps the task they sent when they sign out: every task that is no guest\u2019s is theirs', () => {
  const {win, posted, tab} = openPage();
  const noStop = () => win.document.body.classList.contains('shared-no-stop');
  // The owner, signed in as Bob, sent a task into the chat of Alice,
  // a guest, who has made the chat read-only for him since.
  ownsTheMachine(win, BOB, [ALICE]);
  status(win, tab, {running: true, access: 'read', sharedBy: ALICE});
  send(win, Object.assign(taskSettings(BOB), {tabId: tab}));
  assert.deepStrictEqual(composer(win), readBut('stop-btn'));
  // Signed out, or in under another address, they are the owner
  // still, and the task is no guest's: the daemon takes their Stop.
  for (const me of ['', 'carol@example.com']) {
    ownsTheMachine(win, me, [ALICE]);
    assert.deepStrictEqual(composer(win), readBut('stop-btn'), me);
    assert.strictEqual(noStop(), false);
  }
  const from = posted.length;
  byId(win, 'stop-btn').click();
  assert.deepStrictEqual(written(posted, from), [['stop', '', tab]]);
  // A guest's task is that guest's.
  send(win, Object.assign(taskSettings(ALICE), {tabId: tab}));
  assert.deepStrictEqual(composer(win), READ);
  assert.strictEqual(noStop(), true);
});

test('a chat made read-only closes the promptlet picker: no promptlet becomes the answer to a question', () => {
  const {win, posted, tab} = openPage();
  win.__TRICKS__ = ['fixture promptlet'];
  signedInAs(win, BOB);
  replay(win, tab, {access: 'full', sharedBy: ALICE});
  status(win, tab, {running: true, access: 'full', sharedBy: ALICE});
  ask(win, tab, 'Which branch?', BOB);
  byId(win, 'more-btn').click();
  byId(win, 'tricks-btn').click();
  const picker = byId(win, 'tricks-panel');
  const promptlet = picker.querySelector('.tricks-item');
  assert.ok(picker.classList.contains('open'), 'the picker is open');
  // Alice makes the chat read-only: the picker closes with its
  // button, and a click that lands on a promptlet while the sheet
  // slides away inserts nothing.  The question is Bob's to answer,
  // with what he types.
  status(win, tab, {running: true, access: 'read', sharedBy: ALICE});
  assert.ok(!picker.classList.contains('open'), 'the picker closed');
  assert.strictEqual(
    byId(win, 'tricks-btn').getAttribute('aria-expanded'),
    'false',
  );
  const from = posted.length;
  promptlet.click();
  assert.strictEqual(byId(win, 'task-input').value, '');
  byId(win, 'send-btn').click();
  assert.deepStrictEqual(written(posted, from), []);
  typeAndEnter(win, 'main');
  assert.deepStrictEqual(written(posted, from), [['userAnswer', 'main', tab]]);
});

test('who answers an open question follows what the machine says of the page\u2019s user', () => {
  const {win, posted, tab} = openPage();
  const own = readBut('stop-btn', 'task-input', 'send-btn');
  signedInAs(win, BOB);
  status(win, tab, {running: true, access: 'read', sharedBy: ALICE});
  send(win, Object.assign(taskSettings(BOB), {tabId: tab}));
  ask(win, tab, 'Which branch?', BOB);
  assert.deepStrictEqual(composer(win), own);
  // The browser signs in as Alice: the question is Bob's, and so is
  // the task.  Nothing of it is hers to send.
  signedInAs(win, ALICE);
  assert.strictEqual(answering(win), false);
  assert.deepStrictEqual(composer(win), READ);
  assert.deepStrictEqual(questionNotes(win), [
    'Only ' + BOB + ' can answer this question.',
  ]);
  const from = posted.length;
  typeAndEnter(win, 'main');
  byId(win, 'send-btn').click();
  assert.deepStrictEqual(written(posted, from), []);
  // Hearing the same again changes nothing; as Bob again, the
  // question is the user's to answer.
  signedInAs(win, ALICE);
  assert.deepStrictEqual(composer(win), READ);
  signedInAs(win, BOB);
  assert.strictEqual(answering(win), true);
  assert.deepStrictEqual(composer(win), own);
  assert.deepStrictEqual(questionNotes(win), []);
  typeAndEnter(win, 'main');
  assert.deepStrictEqual(written(posted, from), [['userAnswer', 'main', tab]]);
  // The answer is with the daemon, which alone says what becomes of
  // it: the page does not ask the question again on its own.
  signedInAs(win, ALICE);
  signedInAs(win, BOB);
  assert.strictEqual(answering(win), false);
  assert.deepStrictEqual(questionNotes(win), []);
  assert.deepStrictEqual(composer(win), readBut('stop-btn'));
  // Nor does it ask a question again that was answered elsewhere,
  // when it missed the close and saw the tool return alone.
  ask(win, tab, 'Which tag?', ALICE);
  send(win, {
    type: 'tool_result',
    tool_name: 'ask_user_question',
    content: 'v1',
    tabId: tab,
    ts: Date.now(),
  });
  signedInAs(win, ALICE);
  assert.strictEqual(answering(win), false);

  // A replay of the chat leaves the answer box of a question that is
  // open still, and the daemon asks that question again after it.
  // Until it does, too, the box follows what the machine says.
  const shown = openPage();
  signedInAs(shown.win, BOB);
  status(shown.win, shown.tab, {
    running: true,
    access: 'read',
    sharedBy: ALICE,
  });
  send(shown.win, Object.assign(taskSettings(BOB), {tabId: shown.tab}));
  ask(shown.win, shown.tab, 'Which branch?', BOB);
  replayAsking(shown, 'Which branch?');
  assert.deepStrictEqual(composer(shown.win), own);
  signedInAs(shown.win, ALICE);
  assert.deepStrictEqual(composer(shown.win), READ);
  typeAndEnter(shown.win, 'main');
  byId(shown.win, 'send-btn').click();
  assert.deepStrictEqual(written(shown.posted, 0), []);
  send(shown.win, askUser(shown.tab, 'Which branch?', BOB));
  assert.deepStrictEqual(composer(shown.win), READ);
  signedInAs(shown.win, BOB);
  assert.deepStrictEqual(composer(shown.win), own);

  // Nor does another tab of the page that shows the question: its
  // answer box closed with the one the answer went out of, and the
  // question is over there when the daemon closes it in one of them,
  // whatever the tabs took it for (the user's, Bob's while the
  // machine named Alice, or nobody's before it named anybody).
  for (const [me, closedBy] of [
    [BOB, 'an answer'],
    [BOB, 'the daemon'],
    [ALICE, 'the daemon'],
    ['', 'the daemon'],
  ]) {
    const pair = openPage();
    if (me) signedInAs(pair.win, me);
    const {first, second} = twoTabs(pair.win);
    for (const mirror of [first, second]) {
      send(pair.win, {type: 'clear', chat_id: 'one-chat', tabId: mirror});
      status(pair.win, mirror, {running: true});
      ask(pair.win, mirror, 'Which branch?', BOB);
    }
    if (closedBy === 'an answer') typeAndEnter(pair.win, 'main');
    else send(pair.win, {type: 'askUserDone', tabId: second});
    signedInAs(pair.win, ALICE);
    signedInAs(pair.win, BOB);
    for (const mirror of [second, first]) {
      clickTab(pair.win, mirror);
      assert.strictEqual(answering(pair.win), false, me + closedBy);
      assert.deepStrictEqual(questionNotes(pair.win), [], me + closedBy);
    }
    // The daemon's refusal of the answer says that the question is
    // open still, in both tabs, and both follow the machine again.
    if (closedBy === 'the daemon') continue;
    send(pair.win, answerRefused(lastAnswer(pair.posted)));
    signedInAs(pair.win, ALICE);
    signedInAs(pair.win, BOB);
    for (const mirror of [second, first]) {
      clickTab(pair.win, mirror);
      assert.strictEqual(answering(pair.win), true, mirror);
    }
  }

  // The daemon refuses an answer that came when the page's user was
  // not the one asked: the question is the asked user's whatever the
  // machine said, and the text is back.  It stays so while the machine
  // names users who are not asked; when it names the asked one after
  // such a one, the user has signed in again and the question is
  // theirs to answer, in its answer box: at once, or, when the chat
  // was replayed meanwhile, when the daemon asks the question again.
  for (const replayed of [false, true]) {
    const back = openPage();
    const typed = byId(back.win, 'task-input');
    const read = {running: true, access: 'read', sharedBy: ALICE};
    signedInAs(back.win, BOB);
    status(back.win, back.tab, read);
    send(back.win, Object.assign(taskSettings(BOB), {tabId: back.tab}));
    ask(back.win, back.tab, 'Which branch?', BOB);
    typeAndEnter(back.win, 'main');
    signedInAs(back.win, ALICE);
    send(back.win, answerRefused(lastAnswer(back.posted)));
    for (const me of [ALICE, 'carol@example.com']) {
      signedInAs(back.win, me);
      assert.deepStrictEqual(composer(back.win), READ, me);
      assert.deepStrictEqual(
        questionNotes(back.win),
        ['Only ' + BOB + ' can answer this question.'],
        me,
      );
      assert.strictEqual(typed.value, 'main', me);
    }
    if (replayed) replayAsking(back, 'Which branch?');
    signedInAs(back.win, BOB);
    if (replayed) send(back.win, askUser(back.tab, 'Which branch?', BOB));
    assert.strictEqual(answering(back.win), true, replayed);
    assert.deepStrictEqual(composer(back.win), own, replayed);
    assert.deepStrictEqual(questionNotes(back.win), [], replayed);
    assert.strictEqual(typed.value, '', 'the refused text is no answer');
    const again = back.posted.length;
    typeAndEnter(back.win, 'dev');
    assert.deepStrictEqual(written(back.posted, again), [
      ['userAnswer', 'dev', back.tab],
    ]);
  }

  // A machine that names its owner still (signed out, or in under
  // another address) says what the daemon refused: the owner's
  // question stays the asked user's, until the machine has named a
  // user who is not its owner and names its owner then.
  const stale = openPage();
  ownsTheMachine(stale.win, BOB);
  status(stale.win, stale.tab, {running: true});
  ask(stale.win, stale.tab, 'Which tag?', '');
  typeAndEnter(stale.win, 'v1');
  send(stale.win, answerRefused(lastAnswer(stale.posted)));
  for (const me of ['', BOB]) {
    ownsTheMachine(stale.win, me);
    assert.strictEqual(answering(stale.win), false, me);
  }
  signedInAs(stale.win, BOB);
  assert.strictEqual(answering(stale.win), false);
  ownsTheMachine(stale.win, BOB);
  assert.strictEqual(answering(stale.win), true);
  assert.deepStrictEqual(questionNotes(stale.win), []);
});

test('a task that ends with no word but its status takes its question along', () => {
  const {win, posted, tab} = openPage();
  signedInAs(win, BOB);
  status(win, tab, {running: true, access: 'read', sharedBy: ALICE});
  send(win, Object.assign(taskSettings(BOB), {tabId: tab}));
  ask(win, tab, 'Which branch?', BOB);
  assert.strictEqual(answering(win), true);
  // No task_done came and no askUserDone: the status alone says that
  // the task is over.  Its answer box closes, and nothing is sent.
  status(win, tab, {running: false});
  assert.strictEqual(answering(win), false);
  assert.deepStrictEqual(composer(win), readBut('stop-btn'));
  const from = posted.length;
  typeAndEnter(win, 'main');
  byId(win, 'send-btn').click();
  assert.deepStrictEqual(written(posted, from), []);
  // The question is over: the machine saying who the user is does
  // not bring it back.
  signedInAs(win, ALICE);
  signedInAs(win, BOB);
  assert.strictEqual(answering(win), false);
  // So ends a question that was another user's to answer.
  status(win, tab, {running: true, access: 'read', sharedBy: ALICE});
  ask(win, tab, 'Which tag?', ALICE);
  assert.deepStrictEqual(questionNotes(win), [
    'Only ' + ALICE + ' can answer this question.',
  ]);
  status(win, tab, {running: false});
  assert.deepStrictEqual(questionNotes(win), []);
  // A status that names no tab is of the chat on screen (a daemon
  // that shows one chat sends such): its question ends likewise.
  status(win, tab, {running: true, access: 'read', sharedBy: ALICE});
  ask(win, tab, 'Sign it?', BOB);
  assert.strictEqual(answering(win), true);
  send(win, {type: 'status', running: false});
  assert.strictEqual(answering(win), false);
  assert.deepStrictEqual(composer(win), readBut('stop-btn'));

  // The task of a machine that is lost may run there still, and asks
  // again once its stream is back: its question stays, the user's own
  // and a guest's, until the machine says that nothing runs.
  const far = openOnVm();
  const open = () => answering(far.win) || questionNotes(far.win).length > 0;
  for (const answerer of ['', ALICE]) {
    status(far.win, far.tab, {running: true});
    ask(far.win, far.tab, 'Which branch?', answerer);
    status(far.win, far.tab, {running: false, lost: 'vm'});
    assert.strictEqual(open(), true, answerer);
    status(far.win, far.tab, {running: false});
    assert.strictEqual(open(), false, answerer);
  }
});

test('the question of another user\u2019s task is theirs to answer: a reply goes out as a message', () => {
  const {win, posted, tab} = openPage();
  signedInAs(win, BOB);
  replay(win, tab, {access: 'full', sharedBy: ALICE});
  status(win, tab, {running: true, access: 'full', sharedBy: ALICE});
  ask(win, tab, 'Which branch?', ALICE);
  const onlyAlice = 'Only ' + ALICE + ' can answer this question.';
  assert.strictEqual(answering(win), false, 'the text box stays a message box');
  assert.deepStrictEqual(questionNotes(win), [onlyAlice]);
  const panel = output(win).querySelector('.tc-question');
  assert.ok(
    !panel.classList.contains('tc-question-pending') &&
      !panel.querySelector('.tc-question-hint'),
    'the panel does not ask this user to act',
  );
  assert.strictEqual(
    panel.querySelector('.tc-question-note').dataset.rawText,
    '',
    'the line is not part of what Copy takes',
  );

  // What is typed is a message, which the daemon keeps until the task
  // has ended.  The question stays open, also when the daemon sends it
  // again.
  const from = posted.length;
  typeAndEnter(win, 'main');
  send(win, askUser(tab, 'Which branch?', ALICE));
  assert.deepStrictEqual(written(posted, from), [['appendUserMessage', 'main', tab]]);
  assert.strictEqual(byId(win, 'task-input').value, '');
  assert.deepStrictEqual(questionNotes(win), [onlyAlice]);

  // Alice answers: the line goes with the question.
  send(win, {
    type: 'tool_result',
    tool_name: 'ask_user_question',
    content: 'main',
    user: ALICE,
    tabId: tab,
    ts: Date.now(),
  });
  send(win, {type: 'askUserDone', tabId: tab});
  assert.deepStrictEqual(questionNotes(win), []);

  // Her next question is open still when the task is stopped: nobody
  // can answer it any more.
  ask(win, tab, 'Force push?', ALICE);
  assert.deepStrictEqual(questionNotes(win), [onlyAlice]);
  send(win, {type: 'task_stopped', tabId: tab});
  assert.deepStrictEqual(questionNotes(win), []);

  // So it is with one the daemon closes without an answer (it was
  // interrupted, and its task goes on).
  status(win, tab, {running: true, access: 'full', sharedBy: ALICE});
  ask(win, tab, 'Squash?', ALICE);
  assert.deepStrictEqual(questionNotes(win), [onlyAlice]);
  send(win, {type: 'askUserDone', tabId: tab});
  assert.deepStrictEqual(questionNotes(win), []);
});

test('who is asked is the user the task runs for, whatever the share and whoever owns the chat', () => {
  const {win, posted} = openPage();
  signedInAs(win, BOB);
  const {first, second} = twoTabs(win);
  const onlyAlice = 'Only ' + ALICE + ' can answer this question.';
  const onlyOwner = 'Only the owner of this machine can answer this question.';
  // A chat shared read-only that is not on screen asks its sender.
  // Nothing brings it forward.
  replay(win, first, {access: 'read', sharedBy: ALICE});
  status(win, first, {running: true, access: 'read', sharedBy: ALICE});
  ask(win, first, 'Which branch?', ALICE);
  assert.strictEqual(win._testApi.getActiveTabId(), second);
  clickTab(win, first);
  assert.strictEqual(answering(win), false);
  assert.deepStrictEqual(questionNotes(win), [onlyAlice]);

  // The share becomes a full one while the question is open: what is
  // typed now is a message, not an answer the daemon would refuse.
  status(win, first, {running: true, access: 'full', sharedBy: ALICE});
  let from = posted.length;
  typeAndEnter(win, 'main');
  assert.deepStrictEqual(written(posted, from), [['appendUserMessage', 'main', first]]);

  // A task of the machine's owner names nobody.
  send(win, {type: 'task_done', tabId: first, success: true});
  status(win, first, {running: true, access: 'full', sharedBy: ALICE});
  ask(win, first, 'Rebase?', '');
  assert.strictEqual(answering(win), false);
  assert.deepStrictEqual(questionNotes(win), [onlyOwner]);

  // In a chat of the user's own, the question of a task that somebody
  // it is shared with sent is theirs: what its owner types is a
  // message, not an answer the daemon would refuse.
  clickTab(win, second);
  status(win, second, {running: true});
  ask(win, second, 'Deploy?', ALICE);
  assert.strictEqual(answering(win), false);
  assert.deepStrictEqual(questionNotes(win), [onlyAlice]);
  from = posted.length;
  typeAndEnter(win, 'not yet');
  assert.deepStrictEqual(written(posted, from), [['appendUserMessage', 'not yet', second]]);

  // The user's own task there asks them.
  send(win, {type: 'task_done', tabId: second, success: true});
  status(win, second, {running: true});
  ask(win, second, 'Tag it?', BOB);
  assert.strictEqual(answering(win), true);
  assert.deepStrictEqual(questionNotes(win), [], 'the line of the ended task is gone');
  from = posted.length;
  typeAndEnter(win, 'yes');
  assert.deepStrictEqual(written(posted, from), [['userAnswer', 'yes', second]]);
});

/**
 * The question in the tab on screen of `page` is the owner of vm's to
 * answer: a message box with `text` in it, and the line that says so.
 */
function askedOfVmOwner(page, text) {
  assert.strictEqual(answering(page.win), false);
  assert.strictEqual(byId(page.win, 'task-input').value, text);
  assert.deepStrictEqual(questionNotes(page.win), [
    'Only the owner of vm can answer this question.',
  ]);
}

test('a question that comes before the daemon said who the user is waits for that', () => {
  // A page that was just loaded replays its tabs before it is told who
  // its user is.  Somebody a chat is shared with in full: the question
  // of the owner's task there is not theirs, and what they type
  // meanwhile is a message.
  const guest = openPage();
  replay(guest.win, guest.tab, {access: 'full', sharedBy: ALICE});
  status(guest.win, guest.tab, {running: true, access: 'full', sharedBy: ALICE});
  ask(guest.win, guest.tab, 'Which branch?', '');
  assert.strictEqual(answering(guest.win), false, 'nobody is somebody yet');
  assert.deepStrictEqual(questionNotes(guest.win), []);
  const from = guest.posted.length;
  typeAndEnter(guest.win, 'main');
  assert.deepStrictEqual(written(guest.posted, from), [
    ['appendUserMessage', 'main', guest.tab],
  ]);
  signedInAs(guest.win, BOB);
  assert.strictEqual(answering(guest.win), false);
  assert.deepStrictEqual(questionNotes(guest.win), [
    'Only the owner of this machine can answer this question.',
  ]);

  // The owner of the machine: the question of their own task becomes
  // theirs to answer once the daemon said so.
  const owner = openPage();
  status(owner.win, owner.tab, {running: true});
  ask(owner.win, owner.tab, 'Which branch?', '');
  assert.strictEqual(answering(owner.win), false);
  ownsTheMachine(owner.win);
  assert.strictEqual(answering(owner.win), true);
  assert.deepStrictEqual(questionNotes(owner.win), []);
  typeAndEnter(owner.win, 'main');
  assert.deepStrictEqual(sentSince(owner.posted, 0, ['userAnswer']).length, 1);

  // A question that was answered elsewhere meanwhile, and one whose
  // task ended, are not asked when the daemon says who the user is.
  for (const closing of ['askUserDone', 'task_done']) {
    const late = openPage();
    status(late.win, late.tab, {running: true});
    ask(late.win, late.tab, 'Which branch?', '');
    send(late.win, {type: closing, tabId: late.tab, success: true});
    ownsTheMachine(late.win);
    assert.strictEqual(answering(late.win), false, closing);
  }

  // A daemon that does not share says nothing of who can answer: its
  // question is the user's, as it always was.
  const old = openPage();
  status(old.win, old.tab, {running: true});
  ask(old.win, old.tab, 'Which branch?');
  assert.strictEqual(answering(old.win), true);

  // A chat that lives on a registered machine: that machine's daemon
  // says who the user is there, whatever this one said and whichever
  // machine the next task of the tab is picked to run on.
  const far = openPage();
  ownsTheMachine(far.win);
  send(far.win, {
    type: 'machines',
    machines: [
      {name: 'laptop', local: true, status: 'reachable'},
      {name: 'vm', local: false, status: 'reachable'},
    ],
  });
  send(far.win, {type: 'tabMachines', machines: {[far.tab]: 'vm'}});
  pickMachine(far.win, '');
  status(far.win, far.tab, {running: true});
  ask(far.win, far.tab, 'Which branch?', '');
  assert.strictEqual(answering(far.win), false);
  assert.deepStrictEqual(questionNotes(far.win), []);
  machineSays(far.win, 'vm', BOB, false);
  assert.strictEqual(answering(far.win), false);
  assert.deepStrictEqual(questionNotes(far.win), [
    'Only the owner of vm can answer this question.',
  ]);
  // On vm the user is Bob, whoever they are here: his task there asks
  // him.
  send(far.win, {type: 'task_done', tabId: far.tab, success: true});
  status(far.win, far.tab, {running: true});
  ask(far.win, far.tab, 'Tag it?', BOB);
  assert.strictEqual(answering(far.win), true);
  // And who is Bob here is not the Bob that vm lets in while vm takes
  // the user for its owner: vm would refuse the answer.
  signedInAs(far.win, BOB);
  machineSays(far.win, 'vm', '', true);
  send(far.win, {type: 'task_done', tabId: far.tab, success: true});
  status(far.win, far.tab, {running: true});
  ask(far.win, far.tab, 'Push it?', BOB);
  assert.strictEqual(answering(far.win), false);
  assert.deepStrictEqual(questionNotes(far.win), [
    'Only ' + BOB + ' can answer this question.',
  ]);
  // Each time the daemon asks, the question is judged anew, and the
  // line under it says what the page knows now: nothing, once vm says
  // that the user is Bob there after all.
  machineSays(far.win, 'vm', BOB, false);
  send(far.win, askUser(far.tab, 'Push it?', BOB));
  assert.strictEqual(answering(far.win), true);
  assert.deepStrictEqual(questionNotes(far.win), []);

  // The daemon asks one question at a time in a tab: when it asks the
  // next one, the one before is over, also when the page missed its
  // close, and the line under it goes.
  const missed = openPage();
  signedInAs(missed.win, BOB);
  status(missed.win, missed.tab, {running: true});
  ask(missed.win, missed.tab, 'Tag it?', '');
  assert.deepStrictEqual(questionNotes(missed.win), [
    'Only the owner of this machine can answer this question.',
  ]);
  ask(missed.win, missed.tab, 'Sign it?', BOB);
  assert.strictEqual(answering(missed.win), true);
  assert.deepStrictEqual(questionNotes(missed.win), []);

  // A machine that was out of reach has to say again who the user is.
  // The question the user is answering there is asked again before it
  // has: the question waits, so the text box is a message box, and
  // what was typed under the question is kept for it, as for a reload,
  // and is back in its answer box when vm says that the user is who
  // they were.
  const blip = openOnVm();
  const box = byId(blip.win, 'task-input');
  box.value = 'a prompt';
  ask(blip.win, blip.tab, 'Which branch?', '');
  box.value = 'ma';
  vmAnswers(blip.win, false);
  vmAnswers(blip.win, true);
  send(blip.win, askUser(blip.tab, 'Which branch?', ''));
  assert.strictEqual(answering(blip.win), false, 'vm has not said it again');
  assert.strictEqual(box.value, 'a prompt');
  assert.deepStrictEqual(keptDrafts(blip), {
    inputDrafts: {[blip.tab]: 'a prompt'},
    askDrafts: {
      [blip.tab]: {
        question: 'Which branch?',
        answer: 'ma',
        questionId: 'q-Which branch?',
        sent: false,
      },
    },
  });
  let since = blip.posted.length;
  typeAndEnter(blip.win, 'a message');
  assert.deepStrictEqual(written(blip.posted, since), [
    ['appendUserMessage', 'a message', blip.tab],
  ]);
  machineSays(blip.win, 'vm', '', true);
  assert.strictEqual(answering(blip.win), true);
  assert.strictEqual(box.value, 'ma');

  // The agent asks its next question while the page waits for vm's
  // word (the close of the first was missed): the answer box of the
  // first closes, with what is typed there as a message, and the next
  // question waits.  Only what is about that question ends its wait:
  // not the late refusal of an answer to the first one, closed since.
  const next = openOnVm();
  ask(next.win, next.tab, 'Which branch?', '');
  typeAndEnter(next.win, 'main');
  const main = lastAnswer(next.posted);
  send(next.win, askUser(next.tab, 'Which branch?', ''));
  vmAnswers(next.win, false);
  vmAnswers(next.win, true);
  ask(next.win, next.tab, 'Tag it?', '');
  assert.strictEqual(answering(next.win), false);
  assert.strictEqual(byId(next.win, 'task-input').value, 'main');
  send(next.win, answerRefused(main, true));
  machineSays(next.win, 'vm', '', true);
  assert.strictEqual(answering(next.win), true);
  since = next.posted.length;
  typeAndEnter(next.win, 'v1');
  assert.deepStrictEqual(written(next.posted, since), [
    ['userAnswer', 'v1', next.tab],
  ]);
  assert.strictEqual(lastAnswer(next.posted).questionId, 'q-Tag it?');

  // Nor the close of the question of another tab that shows a task of
  // the same chat (two sub-agents ask one question each).
  const pair = openPage();
  const tabs = twoTabs(pair.win);
  for (const [tab, question] of [
    [tabs.first, 'Tag it?'],
    [tabs.second, 'Sign it?'],
  ]) {
    send(pair.win, {type: 'clear', chat_id: 'one-chat', tabId: tab});
    status(pair.win, tab, {running: true});
    ask(pair.win, tab, question, '');
  }
  send(pair.win, {type: 'askUserDone', tabId: tabs.first});
  ownsTheMachine(pair.win);
  assert.strictEqual(answering(pair.win), true, 'the second waits on');

  // The daemon's refusal of an answer to a question that waits says
  // whose the question is before vm does: it waits no longer, what
  // the page kept for it is back as a message, above the prompt, and
  // the line stands under it; also when the daemon asks again before
  // vm has said who the user is, and when vm says, on its old word,
  // that the user is its owner.
  const told = openOnVm();
  byId(told.win, 'task-input').value = 'a prompt';
  ask(told.win, told.tab, 'Which branch?', '');
  typeAndEnter(told.win, 'main');
  const refused = lastAnswer(told.posted);
  send(told.win, askUser(told.tab, 'Which branch?', ''));
  byId(told.win, 'task-input').value = 'main, or dev';
  vmAnswers(told.win, false);
  vmAnswers(told.win, true);
  send(told.win, askUser(told.tab, 'Which branch?', ''));
  assert.strictEqual(byId(told.win, 'task-input').value, 'a prompt');
  send(told.win, answerRefused(refused));
  askedOfVmOwner(told, 'main, or dev\na prompt');
  send(told.win, askUser(told.tab, 'Which branch?', ''));
  askedOfVmOwner(told, 'main, or dev\na prompt');
  machineSays(told.win, 'vm', '', true);
  askedOfVmOwner(told, 'main, or dev\na prompt');
});

/**
 * The drafts `page` keeps for a reload, as it leaves: the messages and
 * the answers of its tabs, by tab.
 */
function keptDrafts(page) {
  page.win.dispatchEvent(new page.win.Event('pagehide'));
  const {inputDrafts, askDrafts} = page.getState();
  return JSON.parse(JSON.stringify({inputDrafts, askDrafts}));
}

/** The answer a page sent last, as its `userAnswer` went out. */
function lastAnswer(posted) {
  const answers = sentSince(posted, 0, ['userAnswer']);
  return answers[answers.length - 1];
}

/**
 * The daemon's refusal of `answer`, a `userAnswer` a page sent: an
 * `error` that names it.  `closed`: no question takes it any more;
 * else its sender is not the user who is asked.
 */
function answerRefused(answer, closed) {
  const ev = {
    type: 'error',
    code: 'answer_refused',
    text: closed ? QUESTION_CLOSED : OWNER_ONLY,
    tabId: answer.tabId,
    answerId: answer.answerId,
    questionId: answer.questionId,
  };
  if (closed) ev.closed = true;
  return ev;
}

test('an answer the daemon refuses comes back to the text box, and its question is the asked user\u2019s', () => {
  // What machine vm said of the page's user is out of date (vm has
  // since signed in to an account of its owner's): the page offers the
  // answer box of the owner's question there, and vm, which hears the
  // sender of the task alone, refuses the answer.
  const {win, posted, tab} = openPage();
  ownsTheMachine(win);
  send(win, {
    type: 'machines',
    machines: [
      {name: 'laptop', local: true, status: 'reachable'},
      {name: 'vm', local: false, status: 'reachable'},
    ],
  });
  send(win, {type: 'tabMachines', machines: {[tab]: 'vm'}});
  machineSays(win, 'vm', '', true);
  status(win, tab, {running: true});
  ask(win, tab, 'Which branch?', '');
  assert.strictEqual(answering(win), true);
  const inp = byId(win, 'task-input');
  let from = posted.length;
  typeAndEnter(win, 'main');
  assert.deepStrictEqual(written(posted, from), [['userAnswer', 'main', tab]]);
  assert.strictEqual(inp.value, '', 'the answer left the box');
  const main = lastAnswer(posted);
  assert.ok(main.answerId, 'it went out under an id of the page');

  // Another page of the user answered that question too, and vm's
  // refusal of that answer reaches every page that shows the tab: the
  // question is the asked user's here as well, and nothing comes back.
  const vmOwner = ['Only the owner of vm can answer this question.'];
  send(win, answerRefused(Object.assign({}, main, {answerId: 'a-page-2'})));
  assert.strictEqual(inp.value, '');
  assert.deepStrictEqual(questionNotes(win), vmOwner);

  // The refusal of its own answer brings the text, above what was
  // typed since.
  inp.value = 'or dev';
  send(win, answerRefused(main));
  assert.strictEqual(inp.value, 'main\nor dev');
  assert.ok(output(win).textContent.includes(OWNER_ONLY), 'the reason is shown');
  assert.strictEqual(answering(win), false);
  // Said twice, the refusal gives the text back once.
  send(win, answerRefused(main));
  assert.strictEqual(inp.value, 'main\nor dev');
  // The daemon asks again (another page of the user opened the chat):
  // the question stays the asked user's here, whatever vm said, and
  // the text stays in the box.
  send(win, askUser(tab, 'Which branch?', ''));
  assert.strictEqual(answering(win), false);
  assert.strictEqual(inp.value, 'main\nor dev');
  assert.deepStrictEqual(questionNotes(win), vmOwner);
  // What is sent now is a message, which waits for the end of the task.
  from = posted.length;
  key(win, inp, 'Enter');
  assert.deepStrictEqual(written(posted, from), [
    ['appendUserMessage', 'main\nor dev', tab],
  ]);

  // The asked user answered while the refused answer was on its way,
  // in a tab that is not on screen: the text comes back there all the
  // same, and the question, answered, gets no line.  A refusal that
  // names a tab the page has no longer gives nothing to anybody.
  const late = openPage();
  ownsTheMachine(late.win);
  const {first, second} = twoTabs(late.win);
  status(late.win, second, {running: true});
  ask(late.win, second, 'Tag it?', '');
  typeAndEnter(late.win, 'yes');
  clickTab(late.win, first);
  send(late.win, {
    type: 'tool_result',
    tool_name: 'ask_user_question',
    content: 'no',
    user: ALICE,
    tabId: second,
    ts: Date.now(),
  });
  send(late.win, {type: 'askUserDone', tabId: second});
  const yes = lastAnswer(late.posted);
  send(late.win, answerRefused(Object.assign({}, yes, {tabId: 'gone'})));
  send(late.win, answerRefused(yes));
  assert.strictEqual(byId(late.win, 'task-input').value, '');
  clickTab(late.win, second);
  assert.strictEqual(byId(late.win, 'task-input').value, 'yes');
  assert.deepStrictEqual(questionNotes(late.win), []);

  // The daemon asked again before its refusal came (another page of
  // the user opened the chat), and the page, which still took the
  // question for its user's, offered the answer box again, with the
  // answer it had sent: the daemon had not taken it.  The user sends
  // it again, with more.  Both are refused: the first refusal finds
  // nothing to give back, the second gives back what was sent last,
  // so no word is lost and none is doubled.
  const again = openPage();
  ownsTheMachine(again.win);
  status(again.win, again.tab, {running: true});
  const box = byId(again.win, 'task-input');
  box.value = 'a prompt';
  ask(again.win, again.tab, 'Push it?', '');
  typeAndEnter(again.win, 'yes');
  const once = lastAnswer(again.posted);
  send(again.win, askUser(again.tab, 'Push it?', ''));
  assert.strictEqual(answering(again.win), true);
  assert.strictEqual(box.value, 'yes');
  typeAndEnter(again.win, 'yes, to main');
  const twice = lastAnswer(again.posted);
  assert.notStrictEqual(twice.answerId, once.answerId);
  send(again.win, answerRefused(once));
  assert.strictEqual(box.value, 'a prompt');
  send(again.win, answerRefused(twice));
  assert.strictEqual(box.value, 'yes, to main\na prompt');
  assert.deepStrictEqual(questionNotes(again.win), [
    'Only the owner of this machine can answer this question.',
  ]);
  // The text is a message draft from here on, kept as one alone: a
  // reload does not bring it back a second time as an answer.
  assert.deepStrictEqual(keptDrafts(again), {
    inputDrafts: {[again.tab]: 'yes, to main\na prompt'},
    askDrafts: {},
  });

  // The refusal comes while the answer box of that very question is
  // open again: the box closes, also when the question is closed (the
  // page missed that), and what is typed there stays, as a message.
  for (const closed of [false, true]) {
    const open = openPage();
    signedInAs(open.win, BOB);
    status(open.win, open.tab, {running: true});
    ask(open.win, open.tab, 'Deploy?', BOB);
    typeAndEnter(open.win, 'not yet');
    send(open.win, askUser(open.tab, 'Deploy?', BOB));
    byId(open.win, 'task-input').value = 'not yet, wait';
    send(open.win, answerRefused(lastAnswer(open.posted), closed));
    assert.strictEqual(answering(open.win), false);
    assert.deepStrictEqual(
      questionNotes(open.win),
      closed ? [] : ['Only ' + BOB + ' can answer this question.'],
    );
    from = open.posted.length;
    key(open.win, byId(open.win, 'task-input'), 'Enter');
    assert.deepStrictEqual(written(open.posted, from), [
      ['appendUserMessage', 'not yet, wait', open.tab],
    ]);
  }

  // The asked user answered between two answers of this page to the
  // question: the refusal of the first says whose it is, that of the
  // second that it is closed, and the line under it goes.
  const shut = openPage();
  signedInAs(shut.win, BOB);
  status(shut.win, shut.tab, {running: true});
  ask(shut.win, shut.tab, 'Deploy?', BOB);
  typeAndEnter(shut.win, 'no');
  const no = lastAnswer(shut.posted);
  send(shut.win, askUser(shut.tab, 'Deploy?', BOB));
  typeAndEnter(shut.win, 'no, wait');
  send(shut.win, answerRefused(no));
  assert.deepStrictEqual(questionNotes(shut.win), [
    'Only ' + BOB + ' can answer this question.',
  ]);
  send(shut.win, answerRefused(lastAnswer(shut.posted), true));
  assert.deepStrictEqual(questionNotes(shut.win), []);

  // Two tabs of the page show the chat, and so the question.  The
  // refusal names the tab the answer went out of; the answer box that
  // the daemon had opened again in the other tab alone closes as well,
  // with what is typed there, and the line is under the question in
  // both.  The text comes back where it was sent from.
  for (const closed of [false, true]) {
    const two = openPage();
    signedInAs(two.win, BOB);
    const {first, second} = twoTabs(two.win);
    for (const tab of [first, second]) {
      send(two.win, {type: 'clear', chat_id: 'one-chat', tabId: tab});
      status(two.win, tab, {running: true});
      ask(two.win, tab, 'Deploy?', BOB);
    }
    typeAndEnter(two.win, 'not yet');
    const sent = lastAnswer(two.posted);
    assert.strictEqual(sent.tabId, second);
    send(two.win, askUser(first, 'Deploy?', BOB));
    assert.strictEqual(answering(two.win), true, 'asked again in the first');
    byId(two.win, 'task-input').value = 'wait';
    send(two.win, answerRefused(sent, closed));
    const theirs = closed ? [] : ['Only ' + BOB + ' can answer this question.'];
    assert.strictEqual(answering(two.win), false);
    assert.deepStrictEqual(questionNotes(two.win), theirs);
    from = two.posted.length;
    key(two.win, byId(two.win, 'task-input'), 'Enter');
    assert.deepStrictEqual(written(two.posted, from), [
      ['appendUserMessage', 'wait', first],
    ]);
    clickTab(two.win, second);
    assert.strictEqual(byId(two.win, 'task-input').value, 'not yet');
    assert.deepStrictEqual(questionNotes(two.win), theirs);
  }

  // A refusal that names no question (its answer named none) touches
  // none: the question of a machine that gives no ids, open in the
  // tab, stays the user's, with what is typed under it.
  const unnamed = openPage();
  status(unnamed.win, unnamed.tab, {running: true});
  send(unnamed.win, {type: 'askUser', question: 'Deploy?', tabId: unnamed.tab});
  byId(unnamed.win, 'task-input').value = 'ye';
  send(
    unnamed.win,
    answerRefused({tabId: unnamed.tab, answerId: '', questionId: ''}),
  );
  assert.strictEqual(answering(unnamed.win), true);
  assert.strictEqual(byId(unnamed.win, 'task-input').value, 'ye');

  // Every question the daemon refused an answer to is the asked
  // user's, whichever refusal came last: the late one of an earlier
  // question does not give a later question back to the page's user.
  const both = openPage();
  ownsTheMachine(both.win);
  status(both.win, both.tab, {running: true});
  ask(both.win, both.tab, 'Tag it?', '');
  typeAndEnter(both.win, 'v1');
  const tagged = lastAnswer(both.posted);
  send(both.win, {type: 'askUserDone', tabId: both.tab});
  ask(both.win, both.tab, 'Sign it?', '');
  typeAndEnter(both.win, 'yes');
  send(both.win, answerRefused(lastAnswer(both.posted)));
  send(both.win, answerRefused(tagged));
  send(both.win, askUser(both.tab, 'Sign it?', ''));
  assert.strictEqual(answering(both.win), false);
  assert.strictEqual(byId(both.win, 'task-input').value, 'v1\nyes');

  // A refusal is about the question it names and no other.  The owner's
  // task asked, the page answered on an old word of its user, and the
  // asked user answered first.  The machine has said since that the
  // user is Bob, whose own task asks him now: the late refusals of the
  // earlier answers give their texts back as a message (the prompt
  // that is parked while Bob answers, each above what came back
  // before), and Bob's question stays his.
  const next = openPage();
  ownsTheMachine(next.win);
  status(next.win, next.tab, {running: true});
  const earlier = [];
  for (const [question, answer] of [
    ['Tag it?', 'v2'],
    ['Sign it?', 'with my key'],
  ]) {
    ask(next.win, next.tab, question, '');
    typeAndEnter(next.win, answer);
    earlier.push(lastAnswer(next.posted));
    send(next.win, {type: 'askUserDone', tabId: next.tab});
  }
  send(next.win, {type: 'task_done', tabId: next.tab, success: true});
  signedInAs(next.win, BOB);
  status(next.win, next.tab, {running: true});
  ask(next.win, next.tab, 'Push it?', BOB);
  assert.strictEqual(answering(next.win), true);
  byId(next.win, 'task-input').value = 'not ye';
  send(next.win, answerRefused(earlier[1]));
  send(next.win, answerRefused(earlier[0], true));
  assert.strictEqual(answering(next.win), true);
  assert.strictEqual(byId(next.win, 'task-input').value, 'not ye');
  assert.deepStrictEqual(questionNotes(next.win), []);
  assert.deepStrictEqual(keptDrafts(next), {
    inputDrafts: {[next.tab]: 'v2\nwith my key'},
    askDrafts: {
      [next.tab]: {
        question: 'Push it?',
        answer: 'not ye',
        questionId: 'q-Push it?',
      },
    },
  });

  // The daemon takes an answer or refuses it by name, so the page
  // guesses nothing: not from a close (an interrupted question sends
  // one too), not from the end of the task, not from an answer shown
  // in the transcript.  An answer that no question takes any more (it
  // was on its way when the task ended, or the question was closed)
  // comes back with the refusal that says so, and the question, which
  // is nobody's to answer, gets no line.
  for (const closing of [[], ['askUserDone']]) {
    const ended = openPage();
    ownsTheMachine(ended.win);
    status(ended.win, ended.tab, {running: true});
    ask(ended.win, ended.tab, 'Rebase?', '');
    typeAndEnter(ended.win, 'onto main');
    for (const type of closing.concat('task_done'))
      send(ended.win, {type, tabId: ended.tab, success: true});
    assert.strictEqual(byId(ended.win, 'task-input').value, '');
    send(ended.win, answerRefused(lastAnswer(ended.posted), true));
    assert.strictEqual(byId(ended.win, 'task-input').value, 'onto main');
    assert.ok(output(ended.win).textContent.includes(QUESTION_CLOSED));
    assert.deepStrictEqual(questionNotes(ended.win), []);
  }

  // A refusal that is not closed says whose a question is, not that it
  // is open (the daemon turned the answer down before it looked at the
  // question): one that is over in the tab, interrupted or with its
  // task ended, gets its text back and no line.
  for (const closing of ['askUserDone', 'task_done']) {
    const over = openPage();
    ownsTheMachine(over.win);
    status(over.win, over.tab, {running: true});
    ask(over.win, over.tab, 'Rebase?', '');
    typeAndEnter(over.win, 'onto main');
    send(over.win, {type: closing, tabId: over.tab, success: true});
    send(over.win, answerRefused(lastAnswer(over.posted)));
    assert.strictEqual(byId(over.win, 'task-input').value, 'onto main');
    assert.deepStrictEqual(questionNotes(over.win), [], closing);
  }
});

/**
 * The answers `page` sent that it holds still under their ids, as it
 * leaves for a reload: [tab, question id, text] of each.
 */
function sentKept(page) {
  page.win.dispatchEvent(new page.win.Event('pagehide'));
  return Object.values(page.getState().sentAnswers).map(sent => [
    sent.tabId,
    sent.questionId,
    sent.text,
  ]);
}

// The answer 'main' to tab t1's 'Which branch?', as a page keeps it
// for the tab (typed) and as it holds it under its id (sent).
const KEPT = {
  question: 'Which branch?',
  answer: 'main',
  questionId: 'q-Which branch?',
};
const SENT = ['t1', 'q-Which branch?', 'main'];

/**
 * A page that leaves for a reload while tab t1 holds the answer 'main'
 * to 'Which branch?', which its user typed over the prompt 'a prompt':
 * only typed, or sent (`sent`).  The daemon said who is asked
 * (`answerer` '': the owner of the machine, who the page's user was),
 * or it is one that does not (undefined).  `answer`: the `userAnswer`
 * that went out, if any.
 */
function leftWithAnswer(sent, answerer) {
  const before = openPage();
  registryLists(before.win, ['t1']);
  ownsTheMachine(before.win);
  status(before.win, 't1', {running: true});
  byId(before.win, 'task-input').value = 'a prompt';
  ask(before.win, 't1', 'Which branch?', answerer);
  assert.strictEqual(answering(before.win), true);
  if (sent) typeAndEnter(before.win, 'main');
  else byId(before.win, 'task-input').value = 'main';
  // A typed answer is kept for its tab.  A sent one is held under its
  // id when the daemon refuses by name; else it is kept for the tab as
  // one the daemon may have taken (`sent`).
  const named = sent && answerer !== undefined;
  assert.deepStrictEqual(keptDrafts(before), {
    inputDrafts: {t1: 'a prompt'},
    askDrafts: named ? {} : {t1: sent ? {...KEPT, sent} : KEPT},
  });
  assert.deepStrictEqual(sentKept(before), named ? [SENT] : []);
  return Object.assign(before, {answer: lastAnswer(before.posted)});
}

/**
 * The page that `page` is after a reload, once the daemon listed tab
 * t1, whose task runs.
 */
function reopened(page) {
  const after = openPage({initialState: page.getState()});
  registryLists(after.win, ['t1']);
  status(after.win, 't1', {running: true});
  return Object.assign(after, {answer: page.answer});
}

/** The page of leftWithAnswer after its reload. */
function reloadedWithAnswer(sent, answerer) {
  return reopened(leftWithAnswer(sent, answerer));
}

test('a question asked again gets back the answer the page holds for it, and a kept answer whose question is over is a message', () => {
  // The page was reloaded while its user typed an answer, and the
  // machine has signed in to an account since: its user is one of the
  // machine's guests now, and the question is the owner's.  The answer
  // that was kept for the question is a message draft.
  const theirs = ['Only the owner of this machine can answer this question.'];
  const after = reloadedWithAnswer(false, '');
  signedInAs(after.win, BOB);
  ask(after.win, 't1', 'Which branch?', '');
  assert.strictEqual(answering(after.win), false);
  assert.strictEqual(byId(after.win, 'task-input').value, 'main\na prompt');
  assert.deepStrictEqual(questionNotes(after.win), theirs);
  // Once: the daemon asks again, and the text is not doubled.
  send(after.win, askUser('t1', 'Which branch?', ''));
  assert.strictEqual(byId(after.win, 'task-input').value, 'main\na prompt');
  assert.deepStrictEqual(keptDrafts(after), {
    inputDrafts: {t1: 'main\na prompt'},
    askDrafts: {},
  });

  // The question the answer was kept for is over when the daemon asks
  // another one, or when the task ends.  An answer that was only typed
  // comes back as a message then; one that was sent to a daemon that
  // names no refusal, and that it did not ask for again, had been
  // taken.
  const other = reloadedWithAnswer(false, '');
  signedInAs(other.win, BOB);
  ask(other.win, 't1', 'Tag it?', '');
  assert.strictEqual(byId(other.win, 'task-input').value, 'main\na prompt');
  for (const [sent, answerer, back] of [
    [false, '', 'main\na prompt'],
    [true, undefined, 'a prompt'],
  ]) {
    const over = reloadedWithAnswer(sent, answerer);
    ownsTheMachine(over.win);
    send(over.win, {type: 'task_done', tabId: 't1', success: true});
    assert.strictEqual(byId(over.win, 'task-input').value, back);
    assert.deepStrictEqual(keptDrafts(over).askDrafts, {});
  }

  // The daemon asks the question again while the page waits to learn
  // who its user is, and the task ends before the machine says so:
  // what the page holds for the question, which the daemon had not
  // taken (it asked again), comes back as a message.  That is the
  // answer kept for the tab (typed, or sent to a daemon that named no
  // refusal then) or the one held under its id.
  for (const [sent, answerer] of [
    [false, ''],
    [true, ''],
    [true, undefined],
  ]) {
    const held = reloadedWithAnswer(sent, answerer);
    ask(held.win, 't1', 'Which branch?', '');
    assert.strictEqual(answering(held.win), false);
    assert.strictEqual(byId(held.win, 'task-input').value, 'a prompt');
    // It waits with the question as the tab's kept answer, also across
    // another reload.
    assert.deepStrictEqual(keptDrafts(held), {
      inputDrafts: {t1: 'a prompt'},
      askDrafts: {t1: {...KEPT, sent: false}},
    });
    assert.deepStrictEqual(sentKept(held), []);
    send(held.win, {type: 'task_done', tabId: 't1', success: true});
    ownsTheMachine(held.win);
    assert.strictEqual(byId(held.win, 'task-input').value, 'main\na prompt');
  }

  // Likewise when the daemon closes the question meanwhile (somebody
  // answered it, or it was interrupted), or calls it closed in the
  // refusal of an answer to it (the one this tab sent, or one of
  // another page of the user): the answer comes back as a message at
  // once, and no answer box opens for the question when the machine
  // says who the user is.
  const elsewhere = {tabId: 't1', answerId: 'a-page-2', questionId: KEPT.questionId};
  for (const sent of [false, true]) {
    for (const done of [true, false]) {
      const over = reloadedWithAnswer(sent, '');
      ask(over.win, 't1', 'Which branch?', '');
      send(
        over.win,
        done
          ? {type: 'askUserDone', tabId: 't1'}
          : answerRefused(over.answer || elsewhere, true),
      );
      assert.strictEqual(byId(over.win, 'task-input').value, 'main\na prompt');
      assert.deepStrictEqual(keptDrafts(over).askDrafts, {});
      ownsTheMachine(over.win);
      assert.strictEqual(answering(over.win), false);
    }
  }
  // So it does when that refusal comes before the daemon asked again.
  const unasked = reloadedWithAnswer(false, '');
  ownsTheMachine(unasked.win);
  send(unasked.win, answerRefused(elsewhere, true));
  assert.strictEqual(byId(unasked.win, 'task-input').value, 'main\na prompt');
  assert.deepStrictEqual(keptDrafts(unasked).askDrafts, {});

  // The answer was sent, and the page was away when the daemon refused
  // it (the connection broke).  Back, it is told who its user is now,
  // and the daemon asks again: the answer comes back, and a refusal
  // that comes after all adds nothing.
  const away = openPage();
  ownsTheMachine(away.win);
  status(away.win, away.tab, {running: true});
  ask(away.win, away.tab, 'Deploy?', '');
  let from = away.posted.length;
  typeAndEnter(away.win, 'yes');
  assert.deepStrictEqual(written(away.posted, from), [
    ['userAnswer', 'yes', away.tab],
  ]);
  signedInAs(away.win, BOB);
  send(away.win, askUser(away.tab, 'Deploy?', ''));
  assert.strictEqual(answering(away.win), false);
  assert.strictEqual(byId(away.win, 'task-input').value, 'yes');
  assert.deepStrictEqual(questionNotes(away.win), theirs);
  send(away.win, answerRefused(lastAnswer(away.posted)));
  assert.strictEqual(byId(away.win, 'task-input').value, 'yes');

  // The question is still the user's when the daemon asks it again:
  // the answer that was sent is back in the answer box, and what the
  // user adds there is kept with it for a reload.
  const mine = openPage();
  ownsTheMachine(mine.win);
  status(mine.win, mine.tab, {running: true});
  ask(mine.win, mine.tab, 'Merge?', '');
  typeAndEnter(mine.win, 'sent text');
  send(mine.win, askUser(mine.tab, 'Merge?', ''));
  assert.strictEqual(answering(mine.win), true);
  assert.strictEqual(byId(mine.win, 'task-input').value, 'sent text');
  byId(mine.win, 'task-input').value = 'sent text, open text';
  assert.deepStrictEqual(keptDrafts(mine).askDrafts, {
    [mine.tab]: {
      question: 'Merge?',
      answer: 'sent text, open text',
      questionId: 'q-Merge?',
    },
  });
  // A daemon that does not say who is asked refuses no answer by name:
  // an answer to its question goes out as ever, under no id, and the
  // page keeps nothing to bring back when the question is asked again.
  const silent = openPage();
  status(silent.win, silent.tab, {running: true});
  ask(silent.win, silent.tab, 'Deploy?');
  typeAndEnter(silent.win, 'yes');
  const plain = JSON.parse(JSON.stringify(lastAnswer(silent.posted)));
  assert.deepStrictEqual(plain, {
    type: 'userAnswer',
    answer: 'yes',
    question: 'Deploy?',
    questionId: 'q-Deploy?',
    tabId: silent.tab,
  });
  send(silent.win, askUser(silent.tab, 'Deploy?'));
  assert.strictEqual(answering(silent.win), true);
  assert.strictEqual(byId(silent.win, 'task-input').value, '');

  // The user is typing an answer when the machine says that they are
  // somebody else there: the answer box is a message box at once,
  // with what was typed and the prompt that was parked, and stays as
  // it is when the daemon asks again.
  const typing = openPage();
  ownsTheMachine(typing.win);
  status(typing.win, typing.tab, {running: true});
  byId(typing.win, 'task-input').value = 'a prompt';
  ask(typing.win, typing.tab, 'Squash?', '');
  byId(typing.win, 'task-input').value = 'ye';
  signedInAs(typing.win, BOB);
  assert.strictEqual(answering(typing.win), false);
  assert.strictEqual(byId(typing.win, 'task-input').value, 'ye\na prompt');
  send(typing.win, askUser(typing.tab, 'Squash?', ''));
  assert.strictEqual(answering(typing.win), false);
  assert.strictEqual(byId(typing.win, 'task-input').value, 'ye\na prompt');
  from = typing.posted.length;
  key(typing.win, byId(typing.win, 'task-input'), 'Enter');
  assert.deepStrictEqual(written(typing.posted, from), [
    ['appendUserMessage', 'ye\na prompt', typing.tab],
  ]);
});

test('what a page holds for a question outlives its reloads, whichever tabs are back, until its tab closes', () => {
  // The page is reloaded again before the daemon listed its tabs: the
  // answer typed under t1's question, or sent from there, is kept on
  // as it was, and is back in the answer box when the daemon asks the
  // question again.
  for (const sent of [false, true]) {
    const early = openPage({
      initialState: leftWithAnswer(sent, '').getState(),
    });
    assert.deepStrictEqual(
      keptDrafts(early).askDrafts,
      sent ? {} : {t1: {...KEPT, sent: false}},
    );
    assert.deepStrictEqual(sentKept(early), sent ? [SENT] : []);
    const back = reopened(early);
    ownsTheMachine(back.win);
    ask(back.win, 't1', 'Which branch?', '');
    assert.strictEqual(answering(back.win), true);
    assert.strictEqual(byId(back.win, 'task-input').value, 'main');
  }

  // The answer was sent before the reload and is refused after it (the
  // refusal of a registered machine reaches every page that shows the
  // tab): its text comes back.  The end of the task says nothing about
  // a sent answer, so nothing is dropped then, and the refusal that
  // comes after it brings the text all the same.
  for (const ended of [false, true]) {
    const page = reloadedWithAnswer(true, '');
    ownsTheMachine(page.win);
    if (ended) send(page.win, {type: 'task_done', tabId: 't1', success: true});
    assert.strictEqual(byId(page.win, 'task-input').value, 'a prompt');
    assert.deepStrictEqual(sentKept(page), [SENT]);
    send(page.win, answerRefused(page.answer, ended));
    assert.strictEqual(byId(page.win, 'task-input').value, 'main\na prompt');
    assert.deepStrictEqual(sentKept(page), []);
  }

  // The refusal comes after the reload, before the daemon listed the
  // tabs (a registered machine's reaches a page as soon as it is
  // connected).  The verdict is kept with the answer, across another
  // reload too, and the text comes back when its tab does: once.
  for (const closed of [false, true]) {
    const left = leftWithAnswer(true, '');
    const early = openPage({initialState: left.getState()});
    send(early.win, answerRefused(left.answer, closed));
    assert.deepStrictEqual(sentKept(early), [SENT]);
    const state = JSON.parse(JSON.stringify(early.getState()));
    for (const page of [early, openPage({initialState: state})]) {
      registryLists(page.win, ['t1']);
      registryLists(page.win, ['t1']);
      assert.strictEqual(byId(page.win, 'task-input').value, 'main\na prompt');
      assert.deepStrictEqual(sentKept(page), []);
    }
  }

  // A replay names the tab of a running sub-agent by another id, and
  // the page's tab takes that id.  What the page holds for the tab
  // goes with it: the answer kept for it is in the answer box when the
  // daemon asks under the new id (one that an earlier page kept under
  // that id gives way, as a message), and the refusal of an answer
  // that went out under the id before brings the text back to the tab.
  const rebase = {question: 'Rebase?', questionId: 'q-Rebase?'};
  const sub = openPage({
    initialState: {
      askDrafts: {
        'sa-1': {...rebase, answer: 'onto ma'},
        'sa-2': {...rebase, answer: 'older'},
      },
    },
  });
  const subBox = byId(sub.win, 'task-input');
  ownsTheMachine(sub.win);
  status(sub.win, sub.tab, {running: true});
  announceRetaggedSubagent(sub.win, sub.tab, 'sa-1');
  announceRetaggedSubagent(sub.win, sub.tab, 'sa-2');
  status(sub.win, 'sa-2', {running: true});
  clickTab(sub.win, 'sa-2');
  assert.strictEqual(subBox.value, 'older');
  ask(sub.win, 'sa-2', 'Rebase?', '');
  assert.strictEqual(answering(sub.win), true);
  assert.strictEqual(subBox.value, 'onto ma');
  typeAndEnter(sub.win, 'onto main');
  announceRetaggedSubagent(sub.win, sub.tab, 'sa-3');
  send(sub.win, answerRefused(lastAnswer(sub.posted)));
  assert.strictEqual(lastAnswer(sub.posted).tabId, 'sa-2');
  assert.strictEqual(subBox.value, 'onto main\nolder');
  // A refusal that comes after a reload, before the sub-agent's tab is
  // announced again, brings its text when the tab is back.
  subBox.value = '';
  ask(sub.win, 'sa-3', 'Squash?', '');
  typeAndEnter(sub.win, 'yes');
  sub.win.dispatchEvent(new sub.win.Event('pagehide'));
  const back = openPage({
    initialState: JSON.parse(JSON.stringify(sub.getState())),
  });
  send(back.win, answerRefused(lastAnswer(sub.posted), true));
  registryLists(back.win, [sub.tab]);
  status(back.win, sub.tab, {running: true});
  announceRetaggedSubagent(back.win, sub.tab, 'sa-3');
  clickTab(back.win, 'sa-3');
  assert.strictEqual(byId(back.win, 'task-input').value, 'yes');

  // A tab has one answer of its own at a time, and another one the
  // page comes to hold for it never takes its place.  The answer box
  // of a sub-agent's tab is open when a replay names the tab by an id
  // under which an earlier page left answers, one kept and one sent:
  // what is typed stays the tab's answer, at a reload too, and the
  // earlier ones come back as messages, the sent one when the daemon
  // asks the question again.
  const busy = openPage({
    initialState: {
      askDrafts: {'sa-2': {...rebase, answer: 'older'}},
      sentAnswers: {
        early: {
          tabId: 'sa-2',
          questionId: rebase.questionId,
          text: 'older still',
        },
      },
    },
  });
  const busyBox = byId(busy.win, 'task-input');
  const typed = {'sa-2': {...rebase, answer: 'onto main'}};
  ownsTheMachine(busy.win);
  status(busy.win, busy.tab, {running: true});
  announceRetaggedSubagent(busy.win, busy.tab, 'sa-1');
  status(busy.win, 'sa-1', {running: true});
  clickTab(busy.win, 'sa-1');
  ask(busy.win, 'sa-1', 'Rebase?', '');
  busyBox.value = 'onto main';
  announceRetaggedSubagent(busy.win, busy.tab, 'sa-2');
  assert.deepStrictEqual(keptDrafts(busy), {
    inputDrafts: {'sa-2': 'older'},
    askDrafts: typed,
  });
  send(busy.win, askUser('sa-2', 'Rebase?', ''));
  assert.strictEqual(answering(busy.win), true);
  assert.strictEqual(busyBox.value, 'onto main');
  assert.deepStrictEqual(keptDrafts(busy), {
    inputDrafts: {'sa-2': 'older still\nolder'},
    askDrafts: typed,
  });
  assert.deepStrictEqual(sentKept(busy), []);
  send(busy.win, {type: 'askUserDone', tabId: 'sa-2'});
  assert.strictEqual(busyBox.value, 'onto main\nolder still\nolder');

  // The last answer sent to a daemon that names no refusal, which no
  // close confirmed, may have been taken.  The answer the page keeps
  // for a later question of the tab was not: it is the one that
  // outlives a reload.
  const mixed = openOnVm();
  ask(mixed.win, mixed.tab, 'Deploy?');
  typeAndEnter(mixed.win, 'yes');
  ask(mixed.win, mixed.tab, 'Tag it?', '');
  typeAndEnter(mixed.win, 'v2');
  vmAnswers(mixed.win, false);
  vmAnswers(mixed.win, true);
  send(mixed.win, askUser(mixed.tab, 'Tag it?', ''));
  assert.deepStrictEqual(keptDrafts(mixed).askDrafts, {
    [mixed.tab]: {
      question: 'Tag it?',
      questionId: 'q-Tag it?',
      answer: 'v2',
      sent: false,
    },
  });

  // A tab that closes (here on another page: the daemon lists it no
  // longer) takes with it what the page held for it, which has no
  // text box to come back to, and nothing of another tab.
  const closing = reloadedWithAnswer(true, '');
  ownsTheMachine(closing.win);
  registryLists(closing.win, ['t1', 't2']);
  status(closing.win, 't2', {running: true});
  ask(closing.win, 't2', 'Tag it?', '');
  typeAndEnter(closing.win, 'v2');
  const tagged = ['t2', 'q-Tag it?', 'v2'];
  assert.deepStrictEqual(sentKept(closing), [SENT, tagged]);
  registryLists(closing.win, ['t2']);
  assert.deepStrictEqual(sentKept(closing), [tagged]);
  const dropped = reloadedWithAnswer(false, '');
  registryLists(dropped.win, []);
  assert.deepStrictEqual(keptDrafts(dropped).askDrafts, {});
});

test('the access is the tab\u2019s: it holds across tabs and an outage', () => {
  const {win} = openPage();
  const {first, second} = twoTabs(win);
  // The replay of a tab that is not on screen paints nothing here.
  replay(win, first, {access: 'read', sharedBy: ALICE});
  assert.deepStrictEqual(composer(win), OWN, 'the other tab is the user\u2019s own');
  clickTab(win, first);
  assert.deepStrictEqual(composer(win), READ);
  clickTab(win, second);
  assert.deepStrictEqual(composer(win), OWN, 'nothing leaks into another tab');

  // The share became a full one while the tab was away.
  status(win, first, {access: 'full', sharedBy: ALICE});
  assert.deepStrictEqual(composer(win), OWN);
  clickTab(win, first);
  assert.deepStrictEqual(composer(win), FULL);

  // An outage and the reconnect leave the tab as it is.
  send(win, {type: 'daemonStatus', connected: false});
  assert.deepStrictEqual(composer(win), FULL);
  send(win, {type: 'daemonStatus', connected: true});
  assert.deepStrictEqual(composer(win), FULL);

  // A status frame that does not say changes nothing; one that says
  // the chat is the user's own ends the notice.
  status(win, first, {});
  assert.deepStrictEqual(composer(win), FULL);
  status(win, first, {access: 'read', sharedBy: ALICE});
  assert.deepStrictEqual(composer(win), READ);
  status(win, first, {access: 'owner'});
  assert.deepStrictEqual(composer(win), OWN);

  // The replay is the last word: one that does not say (a daemon that
  // does not share) shows a chat of the user's own.
  status(win, first, {access: 'read', sharedBy: ALICE});
  assert.deepStrictEqual(composer(win), READ);
  replay(win, first, {});
  assert.deepStrictEqual(composer(win), OWN);
  replay(win, first, {access: 'read', sharedBy: ALICE});
  replay(win, first, {access: 'owner', sharedBy: ''});
  assert.deepStrictEqual(composer(win), OWN);

  // A frame of a tab this page does not have is nobody's.
  status(win, 'no-such-tab', {access: 'read', sharedBy: ALICE});
  assert.deepStrictEqual(composer(win), OWN);
});

test('a frame that names no sharer still says the chat is shared', () => {
  const {win, tab} = openPage();
  replay(win, tab, {access: 'read'});
  assert.strictEqual(composer(win).notice, 'Shared with you: read-only');
  status(win, tab, {access: 'full', sharedBy: ''});
  assert.strictEqual(composer(win).notice, 'Shared with you');
  // Only the two modes of a share count: anything else is the user's own.
  status(win, tab, {access: 'admin', sharedBy: ALICE});
  assert.deepStrictEqual(composer(win), OWN);
});

/**
 * What the Chats panel says of the chat `chatId` and of its task titled
 * `title`: the access the daemon listed them with, and who shared them
 * and how (the mark on the chat's header and on the task's row); null
 * for a chat that is not listed.
 */
function listed(win, chatId, title) {
  const group = win.document.querySelector(
    '#history-list .history-chat-group[data-chat-id="' + chatId + '"]',
  );
  if (!group) return null;
  const row = rowByTitle(win, title);
  const mark = el =>
    el.querySelector(':scope > .sidebar-item-shared').getAttribute('aria-label');
  return {
    access: [group.dataset.access, row.dataset.access],
    chat: mark(group.querySelector(':scope > .history-chat-header')),
    task: mark(row),
  };
}

test('a share lowered, raised or taken back while its chat is open: the text box, the notice and the Chats panel follow, and the page does not start over', () => {
  const {win, posted, tab} = openPage();
  byId(win, 'sidebar').classList.add('open');
  // The chat Alice shared in full is listed in the Chats panel and open
  // in the tab, which the daemon's registry lists.
  const hers = access =>
    finishedSession(1, 'her chat', {access, shared_by: ALICE, shared_with: 0});
  const inPanel = (access, how) => ({
    access: [access, access],
    chat: 'Shared by ' + ALICE + ', ' + how,
    task: 'Shared by ' + ALICE + ', ' + how,
  });
  const shown = () => [composer(win), listed(win, 'chat-1', 'her chat')];
  sendHistory(win, posted, [hers('full')]);
  replay(win, tab, {chat_id: 'chat-1', access: 'full', sharedBy: ALICE});
  registryLists(win, [tab]);
  assert.deepStrictEqual(shown(), [FULL, inPanel('full', 'full access')]);

  // Alice changes the share.  The daemon says on the status of the tab
  // what its user may do now: the composer follows at once, and the
  // page asks for its chats again, whose list says the same of the row.
  const shareBecomes = access => {
    const asked = ofType(posted, 'getHistory').length;
    status(win, tab, {access, sharedBy: ALICE});
    assert.strictEqual(
      ofType(posted, 'getHistory').length,
      asked + 1,
      'the page asks for its chats again',
    );
    sendHistory(win, posted, [hers(access)]);
  };
  shareBecomes('read');
  assert.deepStrictEqual(shown(), [READ, inPanel('read', 'read-only')]);
  shareBecomes('full');
  assert.deepStrictEqual(shown(), [FULL, inPanel('full', 'full access')]);

  // Alice takes the share back: the daemon closes the tab, nudges the
  // page to list its chats again, and lists the chat no more.  A chat
  // of the user's own is on screen, and the row is gone.
  shareBecomes('read');
  send(win, {type: 'tasks_updated'});
  registryLists(win, []);
  sendHistory(win, posted, []);
  assert.deepStrictEqual(shown(), [OWN, null]);
  assert.notStrictEqual(win._testApi.getActiveTabId(), tab, 'the tab closed');
  assert.strictEqual(ofType(posted, 'ready').length, 1, 'the page did not start over');
});

test('the refusals of the daemon are shown, and a refused prompt comes back', () => {
  const {win, posted, tab} = openPage();
  replay(win, tab, {access: 'full', sharedBy: ALICE});
  typeAndEnter(win, 'hello');
  const sent = ofType(posted, 'submit');
  assert.strictEqual(sent.length, 1);
  assert.strictEqual(byId(win, 'task-input').value, '', 'the prompt left');
  // The share became read-only on the way: the daemon turns the prompt
  // away with the reason, and says so on the tab's status.
  send(win, {
    type: 'error',
    code: 'prompt_refused',
    text: READ_ONLY,
    tabId: tab,
    promptIds: [sent[0].promptId],
  });
  status(win, tab, {access: 'read', sharedBy: ALICE});
  assert.ok(output(win).textContent.includes(READ_ONLY), 'the reason is shown');
  assert.strictEqual(byId(win, 'task-input').value, 'hello', 'the text is back');
  assert.deepStrictEqual(composer(win), READ);

  // Any other refused command answers with an error of its own.
  send(win, {type: 'error', text: OWNER_ONLY});
  assert.ok(output(win).textContent.includes(OWNER_ONLY));
});

test('a file on screen follows the chat it stands for, also when that chat changes', () => {
  const {win, posted, tab: reader} = openPage();
  const api = win._testApi;
  // Past the launch, a running status no longer moves the screen.
  api.endLaunch();
  // A chat shared read-only, then two of the user's own; all three run.
  api.createNewTab();
  const spare = api.getActiveTabId();
  api.createNewTab();
  const own = api.getActiveTabId();
  replay(win, reader, {access: 'read', sharedBy: ALICE});
  for (const id of [reader, spare, own]) status(win, id, {running: true});
  const stop = byId(win, 'stop-btn');
  const stopped = () => ofType(posted, 'stop').map(m => m.tabId);

  // The chat on screen opens a file, which takes the screen in its place.
  send(win, {
    type: 'fileContent',
    tabId: own,
    name: 'notes.txt',
    path: '/tmp/notes.txt',
    content: 'notes',
  });
  const file = api.getActiveTabId();
  assert.notStrictEqual(file, own, 'setup: the file is in front');
  assert.deepStrictEqual(composer(win), OWN);

  // That chat closes on another surface.  The file stays and now stands
  // for the chat shared read-only: its run shows Stop, which stops
  // nothing, and a file dropped on the buttons is not attached to it.
  registryLists(win, [reader, spare, own]);
  registryLists(win, [reader, spare]);
  assert.strictEqual(api.getActiveTabId(), file, 'the file stays');
  assert.deepStrictEqual(composer(win), READ);
  assert.strictEqual(stop.style.display, 'flex');
  stop.click();
  assert.deepStrictEqual(stopped(), []);
  assert.deepStrictEqual(dragAndDrop(win, 'refused.pdf'), {
    lit: false,
    effect: 'none',
  });
  api.switchToTab(reader);
  assert.deepStrictEqual(chips(win), [], 'the chat got no file');
  api.switchToTab(file);
  assert.deepStrictEqual(composer(win), READ);

  // The share becomes a full one under the file: Stop stops that run.
  status(win, reader, {running: true, access: 'full', sharedBy: ALICE});
  assert.deepStrictEqual(composer(win), FULL);
  stop.click();
  assert.deepStrictEqual(stopped(), [reader]);
  status(win, reader, {running: true, access: 'read', sharedBy: ALICE});
  assert.deepStrictEqual(composer(win), READ);
  // Read-only again, the run is the user's to stop under the file too
  // once its settings say that it is their own.
  signedInAs(win, BOB);
  send(win, Object.assign(taskSettings(BOB), {tabId: reader}));
  assert.deepStrictEqual(composer(win), readBut('stop-btn'));
  stop.click();
  assert.deepStrictEqual(stopped(), [reader, reader]);
  send(win, Object.assign(taskSettings(ALICE), {tabId: reader}));
  assert.deepStrictEqual(composer(win), READ);

  // The shared chat closes too: the file stands for the user's own chat
  // that is left, whose run Stop stops; with no chat left behind the
  // file nothing is disabled and there is nothing to stop.
  registryLists(win, [spare]);
  assert.strictEqual(api.getActiveTabId(), file, 'the file stays');
  assert.deepStrictEqual(composer(win), OWN);
  stop.click();
  assert.deepStrictEqual(stopped(), [reader, reader, spare]);
  status(win, spare, {running: true, access: 'read', sharedBy: ALICE});
  assert.deepStrictEqual(composer(win), READ);
  registryLists(win, []);
  assert.deepStrictEqual(composer(win), OWN);
  assert.strictEqual(stop.style.display, 'none');

  // A read-only chat on screen closes on another surface and the file
  // it opened takes the screen in its place: nothing is disabled.
  const closing = openPage();
  replay(closing.win, closing.tab, {access: 'read', sharedBy: ALICE});
  send(closing.win, {
    type: 'fileContent',
    tabId: closing.tab,
    name: 'notes.txt',
    path: '/tmp/notes.txt',
    content: 'notes',
  });
  const itsFile = closing.win._testApi.getActiveTabId();
  closing.win._testApi.switchToTab(closing.tab);
  assert.deepStrictEqual(composer(closing.win), READ);
  registryLists(closing.win, [closing.tab]);
  registryLists(closing.win, []);
  assert.strictEqual(closing.win._testApi.getActiveTabId(), itsFile);
  assert.deepStrictEqual(composer(closing.win), OWN);
});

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

test('only its owner edits the tags of a task: a shared chat shows chips alone', () => {
  const {win, posted, tab} = openPage();
  send(win, {
    type: 'task_settings',
    settings: {task_id: 'task-1', chat_id: 'chat-' + tab},
    tabId: tab,
  });
  const tags = {
    type: 'taskTags',
    taskId: 'task-1',
    tags: ['work', 'coding'],
    allTags: ['work', 'coding', 'review'],
    editable: true,
  };
  send(win, tags);
  const controls = ['Remove tag work', 'Remove tag coding', 'Add a tag'];
  assert.deepStrictEqual(tagsRow(win), {chips: tags.tags, controls});

  // The chat turns out to be another user's, in either mode: the tags
  // stay, their controls go, and nothing is there to send an edit.
  for (const access of ['read', 'full']) {
    status(win, tab, {access, sharedBy: ALICE});
    assert.deepStrictEqual(tagsRow(win), {chips: tags.tags, controls: []});
  }
  // Tags that arrive for it are painted the same way.
  send(win, Object.assign({}, tags, {tags: ['review']}));
  assert.deepStrictEqual(tagsRow(win), {chips: ['review'], controls: []});
  assert.deepStrictEqual(ofType(posted, 'setTaskTags'), []);

  // The user's own chat again: the controls are back.
  send(win, tags);
  status(win, tab, {access: 'owner'});
  assert.deepStrictEqual(tagsRow(win), {chips: tags.tags, controls});
});

test('a read-only chat shows no Stop on a running tool and no Force or Delete', () => {
  // With the real stylesheet: the cascade hides the buttons.
  const {win, tab} = openPage({
    beforeScripts: w => installTokenisedCss(w, 'main.css'),
  });
  status(win, tab, {running: true, startTs: Date.now(), access: 'full'});
  send(win, {
    type: 'tool_call',
    name: 'Bash',
    command: 'sleep 30',
    callId: 17,
    tabId: tab,
    ts: Date.now(),
  });
  send(win, {
    type: 'prompt',
    text: 'and then this',
    steer: true,
    promptIds: ['p-1'],
    queued: true,
    tabId: tab,
  });
  const shown = () =>
    ['.ev.tc > .panel-stop-btn', '.ev.user-msg .steer-actions'].map(
      selector =>
        win.getComputedStyle(output(win).querySelector(selector)).display,
    );
  assert.deepStrictEqual(shown(), ['flex', 'flex'], 'shared in full');
  status(win, tab, {running: true, access: 'read', sharedBy: ALICE});
  assert.deepStrictEqual(shown(), ['none', 'none'], 'shared read-only');
  // A task of the user's own keeps the Stop of its running tool; the
  // message that waits is not theirs to force.  The text box offers
  // nothing to type until it is the answer box of the task's question.
  const cursor = () => win.getComputedStyle(byId(win, 'task-input')).cursor;
  signedInAs(win, BOB);
  send(win, Object.assign(taskSettings(BOB), {tabId: tab}));
  assert.deepStrictEqual(shown(), ['flex', 'none'], 'the user\u2019s own task');
  assert.strictEqual(cursor(), 'not-allowed');
  ask(win, tab, 'Which branch?', BOB);
  assert.notStrictEqual(cursor(), 'not-allowed', 'the answer box');
  send(win, {type: 'askUserDone', tabId: tab});
  assert.strictEqual(cursor(), 'not-allowed');
  send(win, Object.assign(taskSettings(ALICE), {tabId: tab}));
  assert.deepStrictEqual(shown(), ['none', 'none'], 'another user\u2019s task');
  status(win, tab, {running: true, access: 'owner'});
  assert.deepStrictEqual(shown(), ['flex', 'flex'], 'the user\u2019s own');
});

/** Turn the mic on with its button and grant it the microphone. */
async function micOn(page) {
  const btn = byId(page.win, 'dictate-btn');
  btn.click();
  await settle();
  page.mic.calls[page.mic.calls.length - 1].grant();
  await settle();
  assert.ok(btn.classList.contains('active'), 'the mic is listening');
}

/**
 * Speak for half a second and fall silent for two: the utterance is
 * sent for its transcript.  Returns the tag the daemon echoes on it.
 */
function say(page) {
  const sent = () => page.posted.filter(m => m.type === 'voiceTranscribe');
  const before = sent().length;
  const proc = lastProcessor(page);
  feed(proc, true, 2);
  feed(proc, false, 8);
  assert.strictEqual(sent().length, before + 1, 'the utterance is sent');
  return sent()[before].round;
}

async function main() {
  await test(
    'a read-only chat takes no dictation: the mic goes off and what was ' +
      'said is dropped',
    async () => {
      const page = makeVoicePage({sourceUrl: SOURCE_URL});
      const {win, posted} = page;
      windows.push(win);
      send(win, {type: 'daemonStatus', connected: true});
      const tab = readyTabId(posted);
      const inp = byId(win, 'task-input');
      const mic = byId(win, 'dictate-btn');
      replay(win, tab, {access: 'full', sharedBy: ALICE});

      // In a chat shared in full the words are typed as in any chat.
      await micOn(page);
      send(win, {type: 'voiceSpeech', text: 'typed here', round: say(page)});
      assert.strictEqual(inp.value, 'typed here');

      // Words are on their way when the chat turns read-only: the mic is
      // turned off (never left on behind a disabled button) and the
      // words, which the daemon still transcribes, are not typed.
      inp.value = '';
      const round = say(page);
      assert.strictEqual(mic.getAttribute('aria-pressed'), 'true');
      status(win, tab, {access: 'read', sharedBy: ALICE});
      assert.strictEqual(mic.getAttribute('aria-pressed'), 'false');
      assert.ok(!mic.classList.contains('active'));
      assert.strictEqual(mic.disabled, true);
      send(win, {type: 'voiceSpeech', text: 'not for this chat', round});
      assert.strictEqual(inp.value, '');
      assert.strictEqual(byId(win, 'voice-btn').disabled, false);

      // Back in full the mic can be turned on again, and types.
      status(win, tab, {access: 'full', sharedBy: ALICE});
      assert.strictEqual(mic.disabled, false);
      await micOn(page);
      send(win, {type: 'voiceSpeech', text: 'again', round: say(page)});
      assert.strictEqual(inp.value, 'again');
    },
  );

  await test(
    'a read-only chat takes no dropped file and shows the drop as refused',
    async () => {
      const {win, tab} = openPage();
      const box = byId(win, 'input-container');
      // Shared in full: the composer lights up under the file and takes it.
      replay(win, tab, {access: 'full', sharedBy: ALICE});
      assert.deepStrictEqual(dragAndDrop(win, 'taken.pdf'), {
        lit: true,
        effect: 'copy',
      });
      assert.deepStrictEqual(chips(win), ['taken.pdf']);
      await waitFor(
        () => !win.document.querySelector('#file-chips .file-chip.pending'),
        'the dropped file is read',
      );

      // Read-only: nothing lights up, the pointer shows the drop as
      // refused, and a file dropped all the same is not attached.
      status(win, tab, {access: 'read', sharedBy: ALICE});
      assert.deepStrictEqual(dragAndDrop(win, 'refused.pdf'), {
        lit: false,
        effect: 'none',
      });
      assert.deepStrictEqual(chips(win), ['taken.pdf']);
      // A drag event a script dispatches carries no data to mark.
      box.dispatchEvent(new win.Event('dragover', {bubbles: true}));
      assert.ok(!box.classList.contains('drag-over'));
    },
  );

  await test(
    'a message that waits for its file is not sent once the chat is read-only',
    async () => {
      const {win, posted, tab} = openPage();
      const inp = byId(win, 'task-input');
      const beingRead = () =>
        win.document.querySelector('#file-chips .file-chip.pending');
      replay(win, tab, {access: 'full', sharedBy: ALICE});
      // Enter while the dropped file is being read: the send waits for
      // it, and the share is lowered meanwhile.
      dragAndDrop(win, 'notes.pdf');
      const from = posted.length;
      typeAndEnter(win, 'see the file');
      assert.ok(beingRead(), 'setup: the file is still being read');
      status(win, tab, {access: 'read', sharedBy: ALICE});
      await waitFor(() => !beingRead(), 'the dropped file is read');
      await settle();
      assert.deepStrictEqual(written(posted, from), []);
      assert.strictEqual(inp.value, 'see the file', 'the text stays');
      assert.deepStrictEqual(chips(win), ['notes.pdf'], 'and so does the file');

      // Shared in full again, the message goes out with its file.
      status(win, tab, {access: 'full', sharedBy: ALICE});
      key(win, inp, 'Enter');
      const sent = sentSince(posted, from, WRITES);
      assert.deepStrictEqual(
        sent.map(m => [m.type, m.prompt, Array.from(m.attachments, a => a.name)]),
        [['submit', 'see the file', ['notes.pdf']]],
      );
    },
  );

  report('sharedTab');
}

main().catch(e => {
  console.error(e);
  process.exit(1);
});
