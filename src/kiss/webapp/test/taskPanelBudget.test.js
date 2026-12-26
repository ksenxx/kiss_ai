// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// End-to-end (jsdom) tests of the Max budget row of the Task Info
// line (media/main.js, "taskinfo-coverage"): the real chat.html,
// api.js and main.js over a recording transport.
//
// * The value is a button named for what a press does; a press turns
//   it into a box holding the plain number.  Enter or leaving the box
//   takes the amount, Escape drops it, and what is no amount of
//   dollars above zero stays in the box with the reason in the row.
//   The box holds the amount itself, not the rounded text of the
//   value, and an edit is what the user typed, the amount shown
//   included.
// * An amount taken is the tab's: every task the tab starts carries it
//   (`maxBudget` on `submit` and on a `<task>` message queued behind a
//   running task), on this machine or a registered one, until an empty
//   box clears it.  It is saved with the page state and goes with the
//   tab.
// * The row shows the running task's own budget while that task is the
//   one shown, else the tab's amount, else what it showed before (the
//   shown task's budget, or the default of the next task).
// * An amount taken while the tab's task runs is also sent for that
//   task (`setTaskBudget`, to the machine the task runs on); the value
//   is busy until the daemon's `taskBudget`, which settles it or says
//   why nothing changed.  The daemon then publishes the task's
//   `task_settings` again: the row and a saved page follow the last
//   one, and the transcript is left as it is.
// * The task is the one the tab runs now: the one its frames name, on
//   screen or not, in the frame or, when the frame names none, in the
//   settings it carries (new ones and ones sent again alike).  A
//   refusal that comes before that task's settings shows the budget
//   it names, while the row stands as it was painted and until those
//   settings come: with an open box and with the run away from the
//   page too.  Behind a file the row follows what becomes of its
//   chat: its transcript read again, a new run.
// * A change that awaits its answer is the task's on its machine, not
//   the row's: one at a time for a task, it waits on while another
//   chat is on screen, while the tab is bound elsewhere or on another
//   task, when the tab that asked closes and when its machine is lost
//   (this daemon answers for a machine that does not).  It is given
//   up only when this daemon's connection drops: no answer comes
//   then.
// * Settings are the task's that they name: those of a sub-agent in a
//   replay or in a saved page's section are not the tab's or the
//   section's (settings that name no task are the first of an older
//   daemon's stream).  The row is the tab's own task's whichever task
//   of the thread the reader is on: an older task tells its budget, as
//   text, in the Task Info line of its own region.
// * An amount typed while the tab's run has not named its task yet is
//   kept for that task and sent when the task states its settings,
//   wherever the tab is then, whichever task of the thread the reader
//   is on and after a change of the task that is under way.  It is
//   given up, staying the tab's alone, when the page loses sight of
//   the run: the run ends or its machine is lost, it goes on from a
//   task that named itself, its transcript is read again, the
//   connection drops, the tab closes.
// * A sub-agent's tab takes an amount for its task while it runs and
//   keeps none; behind a file on screen the row is the chat's.
//
// Who may change a budget in a chat another user shared is tested in
// the private suite sharedTab.test.js.
//
// Run with: node src/kiss/webapp/test/taskPanelBudget.test.js

'use strict';

const assert = require('assert');
const {JSDOM} = require('jsdom');
const {makeRunner, key} = require('./ui_antipattern_harness');
const {
  makePage: makeHarnessPage,
  send,
  click,
  clickTab,
  byId,
  commandsOf: commands,
  lastMsg,
  typeInto,
  stubRaf,
  readyTabId,
  pickMachine,
} = require('./simplify2_harness');

// Every page a test built: the runner closes them when it has ended.
const openWindows = [];
const {test, report} = makeRunner({windows: openWindows});

const REFUSED =
  'A budget is an amount of dollars above zero, such as 25 or 2.50.';

/**
 * A page of one idle chat on machine box-a whose Settings sheet names
 * a budget of $10, what the chat's next task would run under.  `tab`
 * is the chat's tab id; `options` go to the harness page.
 */
function makePage(options) {
  const wv = makeHarnessPage(
    Object.assign(
      {sourceUrl: 'taskinfo-main.js', beforeScripts: stubRaf},
      options,
    ),
  );
  openWindows.push(wv.win);
  send(wv.win, {
    type: 'configData',
    config: {max_budget: 10},
    apiKeys: {},
    machine: 'box-a',
  });
  return Object.assign(wv, {tab: readyTabId(wv.posted)});
}

/**
 * The Max budget row: its text, its button or its box (null without),
 * whether the button awaits the daemon, and what the row says under it
 * (a note that follows the value while it says something).
 */
function row(win) {
  const value = byId(win, 'meta-max-budget');
  const button = value.querySelector('button.meta-budget-value');
  const note = value.nextElementSibling;
  return {
    text: value.textContent,
    button: button,
    box: value.querySelector('input.meta-budget-box'),
    busy: !!button && button.getAttribute('aria-busy') === 'true',
    note: note ? note.textContent : '',
  };
}

/** Press the value of the row and return the box that opens. */
function openBox(win) {
  click(win, row(win).button);
  const box = row(win).box;
  assert.ok(box, 'a press of the value opens the box');
  return box;
}

/** Type `text` into the row's box and press Enter. */
function setBudget(win, text) {
  const box = openBox(win);
  typeInto(win, box, text);
  key(win, box, 'Enter');
}

/**
 * The Max budget value in the Task Info line of task `taskId`, another
 * task of the thread: the line stands folded in that task's own region
 * and a click on its header opens it.
 */
function neighbourBudget(win, taskId) {
  const line = win.document.querySelector(
    `#output > .adjacent-task[data-task-id="${taskId}"] > .chat-line.task-info`,
  );
  assert.ok(line, `task ${taskId} has a Task Info line of its own`);
  click(win, line.firstElementChild);
  const item = Array.from(line.querySelectorAll('.meta-item')).find(
    li => li.querySelector('.meta-label').textContent === 'Max budget:',
  );
  return item.querySelector('.meta-value');
}

/** The settings a daemon states for task `taskId`, which may spend `budget`. */
function settingsOf(taskId, budget) {
  return {
    model: 'model-x',
    work_dir: '/repo',
    max_budget: budget,
    chat_id: 'chat-1',
    task_id: taskId,
  };
}

/** The daemon publishes the settings of task `taskId` of `tabId`, first or again. */
function publish(win, tabId, taskId, budget) {
  send(win, {
    type: 'task_settings',
    settings: settingsOf(taskId, budget),
    tabId: tabId,
    taskId: taskId,
  });
}

/** The daemon's frames of a task that `tabId` starts, up to its settings. */
function runTask(win, tabId, taskId, budget) {
  send(win, {type: 'clear', chat_id: 'chat-1', tabId: tabId});
  send(win, {type: 'status', running: true, tabId: tabId, startTs: Date.now()});
  send(win, {type: 'setTaskText', text: 'a task', tabId: tabId});
  publish(win, tabId, taskId, budget);
}

/**
 * The daemon is back.  It serves one user.  A page that asks it over
 * the connection who uses the machine (`getUsers`: the page of the
 * private build does, the released page does not) is answered as the
 * daemon answers what it has no command for.  Such a page holds the
 * amount of a running task back until that answer: the task may run
 * for another user (the private suite sharedTab.test.js).
 */
function reconnect(win, posted) {
  send(win, {type: 'daemonStatus', connected: true});
  if (commands(posted, 'getUsers').length > 0)
    send(win, {type: 'error', text: 'Unknown command: getUsers'});
}

/** Type `text` into the message box and press Send. */
function sendPrompt(win, text) {
  typeInto(win, byId(win, 'task-input'), text);
  click(win, byId(win, 'send-btn'));
}

/**
 * Press Save chat; the daemon lists `tasks` as the chat's.  Returns
 * the Task id and Max budget lines of the page the chat is saved as,
 * section by section.  The daemon then says it wrote no page, which
 * ends the export and leaves the transcript as it was.
 */
function savedLines(win, posted, tasks) {
  // Only the frames this press produced count: an earlier export is
  // never read back for a press that sent none.
  const from = posted.length;
  click(win, byId(win, 'share-btn'));
  const asked = lastMsg(posted.slice(from), 'shareChatTasks');
  assert.ok(asked, 'Save chat asks the daemon for the chat tasks');
  send(win, {
    type: 'share_tasks',
    tabId: asked.tabId,
    chatId: asked.chatId,
    token: asked.token,
    truncated: false,
    tasks: tasks,
  });
  const write = lastMsg(posted.slice(from), 'shareChat');
  assert.ok(write, 'the answered request writes the page');
  send(win, {
    type: 'share_done',
    ok: false,
    error: 'disk full',
    tabId: write.tabId,
    token: write.token,
  });
  const page = new JSDOM('<div>' + write.html + '</div>');
  openWindows.push(page.window);
  return Array.from(
    page.window.document.querySelectorAll('.task-panel-info-line'),
    line => line.textContent,
  ).filter(text => /^(Task id|Max budget):/.test(text));
}

/**
 * The amounts the page saved with its state, by tab id: none for a page
 * that has saved no state yet.
 */
function savedAmounts(getState) {
  const saved = getState();
  return saved ? JSON.parse(JSON.stringify(saved.tabBudgetPicks)) : {};
}

test('the Max budget is a button that opens a box: Enter or leaving the box takes the amount, Escape drops it', () => {
  const {win, getState, tab} = makePage();
  const doc = win.document;
  const {button} = row(win);
  assert.deepStrictEqual(
    [
      row(win).text,
      button.type,
      button.getAttribute('aria-label'),
      button.dataset.tooltip,
      row(win).busy,
    ],
    ['$10.00', 'button', 'Change the max budget, $10.00', 'Change the max budget', false],
  );
  const box = openBox(win);
  assert.deepStrictEqual(
    [
      box.value,
      box.type,
      box.getAttribute('inputmode'),
      box.getAttribute('aria-label'),
      doc.activeElement === box,
      box.selectionEnd - box.selectionStart,
    ],
    ['10', 'text', 'decimal', 'Max budget in dollars', true, 2],
    'the box holds the plain number, selected, with the keyboard in it',
  );
  // Escape drops what was typed.  The key is the box's: it closes no
  // drawer behind it.  Other keys, and the Enter that picks a candidate
  // of an input method (in either form browsers send it), are not the
  // row's.
  let heard = 0;
  doc.addEventListener('keydown', () => {
    heard += 1;
  });
  typeInto(win, box, '99');
  for (const ime of [{isComposing: true}, {keyCode: 229}]) {
    key(win, box, 'Enter', ime);
  }
  key(win, box, '9');
  assert.deepStrictEqual([row(win).box === box, heard], [true, 3]);
  key(win, box, 'Escape');
  // A browser tells a box taken out of the page that it lost the
  // keyboard: what the box held is not taken for that.
  box.dispatchEvent(new win.FocusEvent('blur'));
  assert.deepStrictEqual(
    [
      row(win).text,
      row(win).box,
      heard,
      doc.activeElement === row(win).button,
      savedAmounts(getState),
    ],
    ['$10.00', null, 3, true, {}],
    'the value is back as it was, with the keyboard on it',
  );
  // A box left as it was opened sets nothing.
  openBox(win).blur();
  assert.deepStrictEqual(
    [row(win).text, row(win).box, savedAmounts(getState)],
    ['$10.00', null, {}],
  );
  // Enter takes an amount, written as people write money.
  setBudget(win, ' $1,250.50 ');
  assert.deepStrictEqual(
    [row(win).text, row(win).box, row(win).note, doc.activeElement === row(win).button],
    ['$1250.50', null, '', true],
  );
  assert.deepStrictEqual(savedAmounts(getState), {[tab]: 1250.5});
  assert.strictEqual(
    row(win).button.getAttribute('aria-label'),
    'Change the max budget, $1250.50',
  );
  // Leaving the box takes the amount as Enter does.
  const left = openBox(win);
  assert.strictEqual(left.value, '1250.5');
  typeInto(win, left, '25');
  left.blur();
  assert.deepStrictEqual([row(win).text, row(win).box], ['$25.00', null]);
  assert.deepStrictEqual(savedAmounts(getState), {[tab]: 25});
});

test('what is no amount of dollars above zero is not taken: the box stays and the row says why', () => {
  const {win, getState, tab} = makePage();
  const doc = win.document;
  const box = openBox(win);
  for (const text of ['abc', '0', '-5', '2,5', '1e3', '.', '1.2.3', 'Infinity']) {
    typeInto(win, box, text);
    key(win, box, 'Enter');
    assert.deepStrictEqual(
      [
        row(win).box === box,
        row(win).box.value,
        row(win).note,
        doc.activeElement === box,
      ],
      [true, text, REFUSED, true],
      text,
    );
  }
  assert.strictEqual(
    doc.querySelector('#meta-list .meta-budget-note').getAttribute('role'),
    'alert',
  );
  // Leaving the box with such a text keeps both; an amount then goes in.
  box.blur();
  assert.deepStrictEqual(
    [row(win).box === box, row(win).note, savedAmounts(getState)],
    [true, REFUSED, {}],
  );
  typeInto(win, box, '2.5');
  key(win, box, 'Enter');
  assert.deepStrictEqual([row(win).text, row(win).note], ['$2.50', '']);
  // Escape drops a refused text with what was said about it.
  const again = openBox(win);
  typeInto(win, again, 'much');
  key(win, again, 'Enter');
  key(win, again, 'Escape');
  assert.deepStrictEqual([row(win).text, row(win).box, row(win).note], ['$2.50', null, '']);
  // The box and its note are of the chat they were opened for.
  typeInto(win, openBox(win), 'much');
  key(win, row(win).box, 'Enter');
  win._testApi.createNewTab();
  assert.deepStrictEqual(
    [row(win).text, row(win).box, row(win).note],
    ['$10.00', null, ''],
    'another chat on screen shows its own row',
  );
  // Nor do they outlast a line the page folds: a run that starts in
  // the chat on screen takes the box away with what it holds and what
  // the row says of it.  A browser tells a box that is hidden that it
  // lost the keyboard: the 7 typed so far is not taken for that.
  const held = openBox(win);
  typeInto(win, held, 'much');
  key(win, held, 'Enter');
  typeInto(win, held, '7');
  assert.deepStrictEqual(
    [row(win).box === held, row(win).note],
    [true, REFUSED],
  );
  send(win, {
    type: 'status',
    running: true,
    tabId: win._testApi.getActiveTabId(),
    startTs: Date.now(),
  });
  held.dispatchEvent(new win.FocusEvent('blur'));
  assert.deepStrictEqual(
    [row(win).text, row(win).box, row(win).note, savedAmounts(getState)],
    ['$10.00', null, '', {[tab]: 2.5}],
    'the row says what it said before the box, and the chat has no amount',
  );
});

test('the box holds the amount itself, not the text of the value; an amount typed into it is taken, the one shown included', () => {
  const {win, posted, getState, tab} = makePage();
  // An amount under half a cent: the value says it in full, and the
  // box opens with it.  Left as it was opened, the box changes nothing
  // and says nothing.
  setBudget(win, '0.001');
  assert.deepStrictEqual(
    [row(win).text, savedAmounts(getState)],
    ['$0.0010', {[tab]: 0.001}],
  );
  const small = openBox(win);
  assert.strictEqual(small.value, '0.001');
  small.blur();
  assert.deepStrictEqual(
    [row(win).text, row(win).box, row(win).note, savedAmounts(getState)],
    ['$0.0010', null, '', {[tab]: 0.001}],
  );
  // An amount a number is not printed plainly for opens in plain
  // digits all the same: what the box holds is an amount it takes.
  for (const digits of [
    '0.0000001',
    '0.00000012345',
    '1' + '0'.repeat(21),
    '12345' + '0'.repeat(18),
  ]) {
    setBudget(win, digits);
    const box = openBox(win);
    assert.strictEqual(box.value, digits);
    typeInto(win, box, digits + ' ');
    key(win, box, 'Enter');
    assert.deepStrictEqual([row(win).box, row(win).note], [null, ''], digits);
  }
  // A task runs at $5 and its daemon refuses $1: the value shows the
  // $5 the task keeps, and the box opens with it.  The amount of the
  // tab is the $1 still.  Typing 5 over the 5 is an edit: the tab's
  // amount follows it, and so does the task.
  runTask(win, tab, 'task-1', 5);
  setBudget(win, '1');
  send(win, {type: 'taskBudget', taskId: 'task-1', maxBudget: 5, error: 'spent'});
  assert.deepStrictEqual(
    [row(win).text, row(win).note, savedAmounts(getState)],
    ['$5.00', 'spent', {[tab]: 1}],
  );
  const box = openBox(win);
  assert.strictEqual(box.value, '5');
  typeInto(win, box, '');
  typeInto(win, box, '5');
  key(win, box, 'Enter');
  assert.deepStrictEqual(
    [row(win).note, savedAmounts(getState), commands(posted, 'setTaskBudget').pop()],
    ['', {[tab]: 5}, {taskId: 'task-1', maxBudget: 5}],
  );
  send(win, {type: 'taskBudget', taskId: 'task-1', maxBudget: 5});
  send(win, {type: 'status', running: false, tabId: tab});
  sendPrompt(win, 'next');
  assert.strictEqual(lastMsg(posted, 'submit').maxBudget, 5);
});

test('every task the tab starts carries its amount, until an empty box clears it', () => {
  const {win, posted, tab} = makePage();
  setBudget(win, '30');
  sendPrompt(win, 'first');
  assert.strictEqual(lastMsg(posted, 'submit').maxBudget, 30);
  runTask(win, tab, 'task-1', 30);
  // A word for the running task starts none; a <task> message does.
  sendPrompt(win, 'and mind the tests');
  assert.strictEqual('maxBudget' in lastMsg(posted, 'appendUserMessage'), false);
  sendPrompt(win, '<task>second</task>');
  assert.strictEqual(lastMsg(posted, 'appendUserMessage').maxBudget, 30);
  // An empty box clears the amount.  The running task keeps its budget:
  // nothing is sent for it.
  setBudget(win, '');
  assert.deepStrictEqual(
    [row(win).text, row(win).note, commands(posted, 'setTaskBudget')],
    ['$30.00', '', []],
  );
  sendPrompt(win, '<task>third</task>');
  assert.strictEqual('maxBudget' in lastMsg(posted, 'appendUserMessage'), false);
  send(win, {type: 'status', running: false, tabId: tab});
  sendPrompt(win, 'fourth');
  assert.strictEqual('maxBudget' in lastMsg(posted, 'submit'), false);
});

test('the row shows the running task\u2019s own budget, else the amount of the tab, else what it showed before', () => {
  const {win, tab} = makePage();
  assert.strictEqual(row(win).text, '$10.00', 'the default of the next task');
  setBudget(win, '30');
  assert.strictEqual(row(win).text, '$30.00', 'the amount set for the tab');
  // The task starts.  Until its settings come the amount stands; then
  // the task's own budget does, whatever the amount.
  send(win, {type: 'clear', chat_id: 'chat-1', tabId: tab});
  send(win, {type: 'status', running: true, tabId: tab, startTs: Date.now()});
  assert.strictEqual(row(win).text, '$30.00');
  publish(win, tab, 'task-1', 20);
  assert.strictEqual(row(win).text, '$20.00', 'the running task\u2019s own');
  // Over: the amount of the tab again, which its next task gets.
  send(win, {type: 'status', running: false, tabId: tab});
  assert.strictEqual(row(win).text, '$30.00');
  // Cleared: the budget of the task shown, as before.
  setBudget(win, '');
  assert.strictEqual(row(win).text, '$20.00');
});

test('an amount taken while the task runs is sent for that task: the value is busy until the daemon answers', () => {
  const {win, posted, tab} = makePage();
  runTask(win, tab, 'task-1', 5);
  // What the daemon publishes under an open box leaves the box as the
  // user has it.
  const box = openBox(win);
  typeInto(win, box, '50');
  publish(win, tab, 'task-1', 6);
  assert.deepStrictEqual(
    [
      row(win).box === box,
      row(win).box.value,
      win.document.activeElement === box,
    ],
    [true, '50', true],
  );
  key(win, box, 'Enter');
  assert.deepStrictEqual(commands(posted, 'setTaskBudget'), [
    {taskId: 'task-1', maxBudget: 50},
  ]);
  const {button} = row(win);
  assert.deepStrictEqual(
    [row(win).text, row(win).busy, button.getAttribute('aria-disabled')],
    ['$50.00', true, 'true'],
    'what was typed, until the answer',
  );
  click(win, button);
  assert.strictEqual(row(win).box, null, 'not editable twice');
  send(win, {type: 'taskBudget', taskId: 'task-1', maxBudget: 50});
  assert.deepStrictEqual(
    [row(win).text, row(win).busy, button.getAttribute('aria-disabled'), row(win).note],
    ['$50.00', false, 'false', ''],
  );
  // The amount is the tab's as well: its next task gets it.
  send(win, {type: 'status', running: false, tabId: tab});
  sendPrompt(win, 'next');
  assert.strictEqual(lastMsg(posted, 'submit').maxBudget, 50);
});

test('a change waits for its own answer while another chat is on screen: each answer ends the change it is of', () => {
  const {win, posted, tab} = makePage();
  runTask(win, tab, 'task-1', 5);
  setBudget(win, '7');
  // Another chat comes on screen and goes: its row is its own, and the
  // first chat's value waits on, not to be pressed a second time.
  win._testApi.createNewTab();
  assert.deepStrictEqual([row(win).text, row(win).busy], ['$10.00', false]);
  clickTab(win, tab);
  assert.deepStrictEqual([row(win).text, row(win).busy], ['$7.00', true]);
  click(win, row(win).button);
  assert.strictEqual(row(win).box, null, 'not editable twice');
  // The answer, a refusal, is of that one change; the next change has
  // an answer of its own, which takes the refusal out of the row.
  send(win, {type: 'taskBudget', taskId: 'task-1', maxBudget: 5, error: 'too little'});
  assert.deepStrictEqual(
    [row(win).text, row(win).busy, row(win).note],
    ['$5.00', false, 'too little'],
  );
  setBudget(win, '9');
  assert.deepStrictEqual([row(win).text, row(win).busy], ['$9.00', true]);
  send(win, {type: 'taskBudget', taskId: 'task-1', maxBudget: 9});
  publish(win, tab, 'task-1', 9);
  assert.deepStrictEqual(
    [row(win).text, row(win).busy, row(win).note],
    ['$9.00', false, ''],
  );
  // An answer that comes while a chat of another task is on screen
  // ends the wait and leaves that chat's row alone.
  setBudget(win, '13');
  win._testApi.createNewTab();
  send(win, {type: 'taskBudget', taskId: 'task-1', maxBudget: 13});
  assert.deepStrictEqual(
    [row(win).text, row(win).busy, row(win).note],
    ['$10.00', false, ''],
  );
  publish(win, tab, 'task-1', 13);
  clickTab(win, tab);
  assert.deepStrictEqual([row(win).text, row(win).busy], ['$13.00', false]);
  assert.deepStrictEqual(commands(posted, 'setTaskBudget'), [
    {taskId: 'task-1', maxBudget: 7},
    {taskId: 'task-1', maxBudget: 9},
    {taskId: 'task-1', maxBudget: 13},
  ]);
});

test('a task has one change in flight, whichever tab asked for it: a tab that shows or comes to run that task waits with it', () => {
  const {win, posted, tab} = makePage();
  /** The daemon's frames of a tab that opens on task `taskId` as it runs. */
  const attach = (tabId, taskId, budget) => {
    send(win, {
      type: 'task_events',
      tabId: tabId,
      chat_id: 'chat-1',
      task_id: taskId,
      task: 'a task',
      events: [{type: 'task_settings', settings: settingsOf(taskId, budget)}],
    });
    send(win, {type: 'status', running: true, attached: true, tabId: tabId});
  };
  runTask(win, tab, 'task-1', 9);
  setBudget(win, '12');
  // Another tab shows the same task: its value waits as well, and the
  // answer is told where the task is on screen.
  win._testApi.createNewTab();
  const other = win._testApi.getActiveTabId();
  attach(other, 'task-1', 9);
  assert.deepStrictEqual([row(win).text, row(win).busy], ['$12.00', true]);
  click(win, row(win).button);
  assert.strictEqual(row(win).box, null);
  send(win, {type: 'taskBudget', taskId: 'task-1', maxBudget: 9, error: 'too little'});
  assert.deepStrictEqual(
    [row(win).text, row(win).busy, row(win).note],
    ['$9.00', false, 'too little'],
  );
  clickTab(win, tab);
  assert.deepStrictEqual(
    [row(win).text, row(win).busy, row(win).note],
    ['$9.00', false, ''],
    'the tab that asked is told nothing when it is back: its task shows the budget it has',
  );
  // The first tab goes on to its next task and asks $14 for it.  The
  // other tab, an amount half typed for the task it shows, comes to run
  // that next task too: the change under way is its task's now, so the
  // box is gone, nothing more is sent and the value waits.
  publish(win, tab, 'task-2', 9);
  setBudget(win, '14');
  clickTab(win, other);
  typeInto(win, openBox(win), '20');
  send(win, {type: 'system_output', text: 'next\n', tabId: other, taskId: 'task-2'});
  assert.deepStrictEqual(
    [row(win).text, row(win).box, row(win).busy],
    ['$14.00', null, true],
  );
  assert.deepStrictEqual(commands(posted, 'setTaskBudget'), [
    {taskId: 'task-1', maxBudget: 12},
    {taskId: 'task-2', maxBudget: 14},
  ]);
  send(win, {type: 'taskBudget', taskId: 'task-2', maxBudget: 14});
  assert.strictEqual(row(win).busy, false);
  publish(win, other, 'task-2', 14);
  assert.deepStrictEqual([row(win).text, row(win).busy], ['$14.00', false]);
});

test('the task is the one the tab runs now: an amount typed before its settings come is sent for it, and a late answer for the task before is not its', () => {
  const {win, posted, getState, tab} = makePage();
  runTask(win, tab, 'task-1', 5);
  setBudget(win, '7');
  assert.deepStrictEqual([row(win).text, row(win).busy], ['$7.00', true]);
  // The run moves on to its next task with no `clear`, under a change
  // asked for the task before it.  That change is not this task's: the
  // value can be pressed, and shows the amount the tab's tasks get.
  send(win, {type: 'system_output', text: 'next\n', tabId: tab, taskId: 'task-2'});
  assert.deepStrictEqual(
    [byId(win, 'meta-task-id').textContent, row(win).text, row(win).busy],
    ['task-1', '$7.00', false],
  );
  // An amount typed before the task states its settings is sent for
  // it, not for the one whose settings the rows still show.
  setBudget(win, '8');
  assert.deepStrictEqual(commands(posted, 'setTaskBudget'), [
    {taskId: 'task-1', maxBudget: 7},
    {taskId: 'task-2', maxBudget: 8},
  ]);
  assert.deepStrictEqual([row(win).text, row(win).busy], ['$8.00', true]);
  // The answer for the task before comes late: this task's change
  // waits on, and the refusal is not said in its row.
  send(win, {type: 'taskBudget', taskId: 'task-1', maxBudget: 5, error: 'over'});
  assert.deepStrictEqual(
    [row(win).text, row(win).busy, row(win).note],
    ['$8.00', true, ''],
  );
  // Its own answer is a refusal, which names the budget the task runs
  // under: the row shows that one, with the reason, before any
  // settings of the task say so.  What was typed stays the tab's.
  send(win, {type: 'taskBudget', taskId: 'task-2', maxBudget: 6, error: 'spent'});
  assert.deepStrictEqual(
    [row(win).text, row(win).busy, row(win).note],
    ['$6.00', false, 'spent'],
  );
  assert.deepStrictEqual(savedAmounts(getState), {[tab]: 8});
  // Another chat comes on screen and goes.  What the answer said was
  // the row's as it stood: the reason is not said again, and until the
  // task states its settings the row shows the amount of the tab.
  win._testApi.createNewTab();
  clickTab(win, tab);
  assert.deepStrictEqual(
    [row(win).text, row(win).busy, row(win).note],
    ['$8.00', false, ''],
  );
  // The next change is taken: the row shows what its answer names.
  setBudget(win, '9');
  assert.deepStrictEqual([row(win).text, row(win).busy], ['$9.00', true]);
  send(win, {type: 'taskBudget', taskId: 'task-2', maxBudget: 9});
  assert.deepStrictEqual(
    [row(win).text, row(win).busy, row(win).note],
    ['$9.00', false, ''],
  );
  // The task's settings are the last word.
  publish(win, tab, 'task-2', 9.5);
  assert.deepStrictEqual(
    [byId(win, 'meta-task-id').textContent, row(win).text],
    ['task-2', '$9.50'],
  );
});

test('a task that has not named itself yet takes the amount typed meanwhile once it states its settings; a run that ends unnamed takes none', () => {
  const {win, posted, getState, tab} = makePage();
  // The run is on; the daemon has yet to say which task it is (it
  // picks the model and makes the worktree first).
  const start = () => {
    send(win, {type: 'clear', chat_id: 'chat-1', tabId: tab});
    send(win, {type: 'status', running: true, tabId: tab, startTs: Date.now()});
  };
  start();
  setBudget(win, '7');
  setBudget(win, '8');
  // No task to send it for yet: the amount is the tab's, and shown.
  assert.deepStrictEqual(commands(posted, 'setTaskBudget'), []);
  assert.deepStrictEqual([row(win).text, row(win).busy], ['$8.00', false]);
  // Settings that name no task say nothing of the one that runs.
  send(win, {type: 'task_settings', settings: settingsOf('', 5), tabId: tab});
  // The task names itself.  A daemon takes a change of a task's
  // budget from the first publication of its settings on: not yet,
  // nor with the settings of another task (a sub-agent's) on hand.
  send(win, {type: 'system_output', text: 'go\n', tabId: tab, taskId: 'task-1'});
  send(win, {
    type: 'task_settings',
    settings: settingsOf('task-sub', 1),
    tabId: tab,
    taskId: 'task-1',
  });
  assert.deepStrictEqual(commands(posted, 'setTaskBudget'), []);
  // It states its settings, with the budget it was started under: the
  // last amount typed is sent for it, and the value awaits the answer.
  publish(win, tab, 'task-1', 5);
  assert.deepStrictEqual(commands(posted, 'setTaskBudget'), [
    {taskId: 'task-1', maxBudget: 8},
  ]);
  assert.deepStrictEqual([row(win).text, row(win).busy], ['$8.00', true]);
  send(win, {type: 'taskBudget', taskId: 'task-1', maxBudget: 8});
  publish(win, tab, 'task-1', 8);
  assert.deepStrictEqual([row(win).text, row(win).busy], ['$8.00', false]);
  assert.strictEqual(commands(posted, 'setTaskBudget').length, 1);

  // An amount typed in a run that ends before it names a task, and one
  // taken back with an empty box, are no change of the next run's task.
  const stop = () => send(win, {type: 'status', running: false, tabId: tab});
  stop();
  start();
  setBudget(win, '9');
  stop();
  runTask(win, tab, 'task-2', 9);
  stop();
  start();
  setBudget(win, '6');
  setBudget(win, '');
  publish(win, tab, 'task-3', 4);
  assert.strictEqual(commands(posted, 'setTaskBudget').length, 1);
  assert.deepStrictEqual(savedAmounts(getState), {});
  assert.deepStrictEqual([row(win).text, row(win).busy], ['$4.00', false]);
});

test('an amount kept for a starting task is sent wherever its tab is, and after a change of that task that is under way', () => {
  const {win, posted, tab} = makePage();
  const sent = () => commands(posted, 'setTaskBudget');
  // The run is on and has not named its task; another chat comes on
  // screen before it does.  The task states its settings behind that
  // chat: the amount is sent for it, and its value waits when the tab
  // is back.
  send(win, {type: 'clear', chat_id: 'chat-1', tabId: tab});
  send(win, {type: 'status', running: true, tabId: tab, startTs: Date.now()});
  setBudget(win, '8');
  win._testApi.createNewTab();
  const other = win._testApi.getActiveTabId();
  publish(win, tab, 'task-1', 5);
  assert.deepStrictEqual(sent(), [{taskId: 'task-1', maxBudget: 8}]);
  clickTab(win, tab);
  assert.deepStrictEqual([row(win).text, row(win).busy], ['$8.00', true]);
  send(win, {type: 'taskBudget', taskId: 'task-1', maxBudget: 8});
  publish(win, tab, 'task-1', 8);
  assert.deepStrictEqual([row(win).text, row(win).busy], ['$8.00', false]);
  // A change of the task is under way when the other tab, which has
  // come to show the same run and holds an amount typed before it
  // knew the task, learns it.  A task has one change at a time: the
  // amount waits with that one, and is sent when it has its answer.
  setBudget(win, '12');
  clickTab(win, other);
  send(win, {type: 'status', running: true, attached: true, tabId: other});
  setBudget(win, '9');
  publish(win, other, 'task-1', 8);
  assert.deepStrictEqual(sent().slice(1), [{taskId: 'task-1', maxBudget: 12}]);
  assert.deepStrictEqual([row(win).text, row(win).busy], ['$12.00', true]);
  send(win, {type: 'taskBudget', taskId: 'task-1', maxBudget: 12});
  assert.deepStrictEqual(sent().slice(1), [
    {taskId: 'task-1', maxBudget: 12},
    {taskId: 'task-1', maxBudget: 9},
  ]);
  assert.deepStrictEqual([row(win).text, row(win).busy], ['$9.00', true]);
  send(win, {type: 'taskBudget', taskId: 'task-1', maxBudget: 9});
  publish(win, other, 'task-1', 9);
  assert.deepStrictEqual([row(win).text, row(win).busy], ['$9.00', false]);
  assert.strictEqual(sent().length, 3);
});

test('an amount kept for a starting task is given up when the page loses sight of the run: it stays the tab\u2019s, and no other task gets it', () => {
  const {win, posted, getState, tab} = makePage({bodyClass: 'remote-chat'});
  const sent = () => commands(posted, 'setTaskBudget');
  /** The tab's last run ends; its next one is on, unnamed, and `amount` is typed. */
  const startAndType = amount => {
    send(win, {type: 'status', running: false, tabId: tab});
    send(win, {type: 'clear', chat_id: 'chat-1', tabId: tab});
    send(win, {type: 'status', running: true, tabId: tab, startTs: Date.now()});
    setBudget(win, amount);
  };
  const replayOf = taskId => ({
    type: 'task_events',
    tabId: tab,
    chat_id: 'chat-1',
    task_id: taskId,
    task: 'a task',
    events: [{type: 'task_settings', settings: settingsOf(taskId, 5)}],
  });
  const listed = ids => ({
    type: 'tabs_state',
    tabs: ids.map(id => ({tabId: id, title: id})),
  });
  // The run goes on from a task that named itself and stated no
  // settings: its next task is not the one the amount was typed for.
  startAndType('8');
  send(win, {type: 'system_output', text: 'go\n', tabId: tab, taskId: 'task-1'});
  send(win, {type: 'system_output', text: 'next\n', tabId: tab, taskId: 'task-2'});
  publish(win, tab, 'task-2', 5);
  assert.deepStrictEqual(sent(), []);
  assert.deepStrictEqual(
    [row(win).text, row(win).busy, savedAmounts(getState)],
    ['$5.00', false, {[tab]: 8}],
    'the row shows what the task runs under; the amount is the tab\u2019s',
  );
  // The tab's transcript is read again, on screen and behind another
  // chat: the task it brings is not known to be of the run the amount
  // was typed in.  Its settings, replayed or published again, take
  // nothing.
  startAndType('9');
  send(win, replayOf('task-3'));
  publish(win, tab, 'task-3', 5);
  assert.deepStrictEqual(sent(), []);
  startAndType('7');
  win._testApi.createNewTab();
  send(win, replayOf('task-4'));
  assert.deepStrictEqual(sent(), []);
  clickTab(win, tab);
  // The connection drops and is back: what became of the run meanwhile
  // is not known either.
  startAndType('6');
  send(win, {type: 'daemonStatus', connected: false});
  reconnect(win, posted);
  publish(win, tab, 'task-5', 5);
  assert.deepStrictEqual(sent(), []);
  // A tab closes, on another surface, with an amount kept.  The answer
  // to a change of another chat's task, after which the amounts kept
  // are looked through, finds nothing of it: that chat's value is
  // told the answer and waits no more.
  setBudget(win, '12');
  win._testApi.createNewTab();
  const closing = win._testApi.getActiveTabId();
  send(win, {type: 'status', running: true, tabId: closing, startTs: Date.now()});
  setBudget(win, '3');
  send(win, listed([tab, closing]));
  send(win, listed([tab]));
  assert.ok(!win._testApi.openTabs().some(t => t.id === closing), 'the tab is gone');
  send(win, {type: 'taskBudget', taskId: 'task-5', maxBudget: 12});
  assert.deepStrictEqual(sent(), [{taskId: 'task-5', maxBudget: 12}]);
  assert.strictEqual(win._testApi.getActiveTabId(), tab, 'the other chat is on screen');
  assert.deepStrictEqual([row(win).text, row(win).busy], ['$12.00', false]);
  // The tab's machine is lost while its task starts there, and is back
  // with a task running: the row shows what that task runs under.
  send(win, {
    type: 'machines',
    machines: [
      {name: 'box-a', local: true, status: 'reachable'},
      {name: 'remote-1', status: 'reachable'},
    ],
    checkedAt: 1,
  });
  send(win, {type: 'tabMachine', tabId: tab, machine: 'remote-1'});
  startAndType('4');
  send(win, {type: 'status', running: false, lost: 'remote-1', tabId: tab});
  send(win, {type: 'status', running: true, attached: true, tabId: tab});
  publish(win, tab, 'task-6', 5);
  assert.strictEqual(sent().length, 1);
  assert.deepStrictEqual(
    [row(win).text, row(win).busy, savedAmounts(getState)],
    ['$5.00', false, {[tab]: 4}],
  );
});

test('settings that name their task say which task the tab runs: the row and an amount are that task\u2019s', () => {
  const {win, posted, tab} = makePage();
  setBudget(win, '12');
  // The frames of the tab's first task name no task; its settings do.
  // The row shows that task's budget, not the amount of the tab, and
  // an amount typed goes to the task.
  send(win, {type: 'clear', chat_id: 'chat-1', tabId: tab});
  send(win, {type: 'status', running: true, tabId: tab, startTs: Date.now()});
  send(win, {type: 'task_settings', settings: settingsOf('task-1', 5), tabId: tab});
  assert.strictEqual(row(win).text, '$5.00');
  setBudget(win, '6');
  send(win, {type: 'taskBudget', taskId: 'task-1', maxBudget: 6});
  // The run moves on to its next task, which its settings alone name.
  send(win, {type: 'task_settings', settings: settingsOf('task-2', 7), tabId: tab});
  assert.strictEqual(row(win).text, '$7.00');
  setBudget(win, '8');
  send(win, {type: 'taskBudget', taskId: 'task-2', maxBudget: 8});
  // A frame that names its task says which task the tab runs, whatever
  // settings it carries.  (No daemon stamps a frame with one task and
  // fills it with another's settings: this is the rule where its two
  // halves disagree, as is the frame sent again below.)
  send(win, {
    type: 'task_settings',
    settings: settingsOf('task-sub', 1),
    tabId: tab,
    taskId: 'task-2',
  });
  setBudget(win, '9');
  send(win, {type: 'taskBudget', taskId: 'task-2', maxBudget: 9});
  // Settings the tab has already, sent again, say it as the first ones
  // did: the run had gone on to another task, and is on theirs again.
  publish(win, tab, 'task-2', 9);
  send(win, {type: 'system_output', text: 'next\n', tabId: tab, taskId: 'task-3'});
  send(win, {type: 'task_settings', settings: settingsOf('task-2', 10), tabId: tab});
  assert.strictEqual(row(win).text, '$10.00');
  setBudget(win, '11');
  send(win, {type: 'taskBudget', taskId: 'task-2', maxBudget: 11});
  // Settings that reach the page without the name of a tab are shown
  // and say nothing of the task a tab runs; the same ones, addressed
  // to the tab, do.
  send(win, {type: 'task_settings', settings: settingsOf('task-4', 5)});
  assert.strictEqual(byId(win, 'meta-task-id').textContent, 'task-4');
  setBudget(win, '12');
  send(win, {type: 'taskBudget', taskId: 'task-2', maxBudget: 12});
  send(win, {type: 'task_settings', settings: settingsOf('task-4', 5), tabId: tab});
  assert.strictEqual(row(win).text, '$5.00');
  setBudget(win, '13');
  assert.deepStrictEqual(commands(posted, 'setTaskBudget'), [
    {taskId: 'task-1', maxBudget: 6},
    {taskId: 'task-2', maxBudget: 8},
    {taskId: 'task-2', maxBudget: 9},
    {taskId: 'task-2', maxBudget: 11},
    {taskId: 'task-2', maxBudget: 12},
    {taskId: 'task-4', maxBudget: 13},
  ]);
});

test('a chat that is not on screen moves on to its next task as one on screen does: an amount set when it is back, or over the file that hides it, is that task\u2019s', () => {
  const {win, posted, tab} = makePage({bodyClass: 'remote-chat'});
  runTask(win, tab, 'task-1', 5);
  // Another chat is on screen while the run moves on with no `clear`,
  // by a frame that comes before the next task's settings.
  win._testApi.createNewTab();
  send(win, {type: 'system_output', text: 'next\n', tabId: tab, taskId: 'task-2'});
  clickTab(win, tab);
  assert.strictEqual(byId(win, 'meta-task-id').textContent, 'task-1');
  setBudget(win, '8');
  send(win, {type: 'taskBudget', taskId: 'task-2', maxBudget: 8});
  // A file is on screen while it moves on again: the row over the file
  // is the chat's, and of the task the chat runs now.
  send(win, {
    type: 'fileContent',
    tabId: tab,
    path: '/repo/notes.md',
    name: 'notes.md',
    content: '# Notes',
    version: 'v1',
  });
  assert.notStrictEqual(win._testApi.getActiveTabId(), tab, 'the file is on screen');
  send(win, {type: 'system_output', text: 'next\n', tabId: tab, taskId: 'task-3'});
  setBudget(win, '9');
  assert.deepStrictEqual(commands(posted, 'setTaskBudget'), [
    {taskId: 'task-2', maxBudget: 8},
    {taskId: 'task-3', maxBudget: 9},
  ]);
  // The answer names the budget the task runs under, before the task
  // states its settings.  Those are the last word when they come (the
  // rows over the file stay the first task's), and what the answer
  // named is past with them: when the chat's transcript is read again
  // and carries no settings, the row shows the amount of the tab.
  // (The daemon says that the task runs, then sends the transcript.)
  const readAgain = () => {
    send(win, {
      type: 'status',
      running: true,
      attached: true,
      startTs: Date.now(),
      tabId: tab,
    });
    send(win, {
      type: 'task_events',
      tabId: tab,
      chat_id: 'chat-1',
      task_id: 'task-3',
      task: 'a task',
      events: [],
    });
  };
  send(win, {type: 'taskBudget', taskId: 'task-3', maxBudget: 6, error: 'spent'});
  assert.strictEqual(row(win).text, '$6.00');
  publish(win, tab, 'task-3', 7);
  assert.deepStrictEqual(
    [byId(win, 'meta-task-id').textContent, row(win).text],
    ['task-1', '$7.00'],
  );
  readAgain();
  assert.notStrictEqual(win._testApi.getActiveTabId(), tab, 'the file stays');
  assert.strictEqual(row(win).text, '$9.00');
  // The same while the box is open: the settings that come under it
  // are the last word all the same.
  setBudget(win, '9.5');
  send(win, {type: 'taskBudget', taskId: 'task-3', maxBudget: 6, error: 'spent'});
  assert.strictEqual(row(win).text, '$6.00');
  const open = openBox(win);
  publish(win, tab, 'task-3', 7);
  readAgain();
  key(win, open, 'Escape');
  assert.strictEqual(row(win).text, '$9.50');
  // And while the run is away from the page: the settings come, and
  // are gone again before the run is back.
  setBudget(win, '9.75');
  send(win, {type: 'taskBudget', taskId: 'task-3', maxBudget: 6, error: 'spent'});
  send(win, {type: 'status', running: false, tabId: tab});
  publish(win, tab, 'task-3', 7);
  send(win, {
    type: 'task_events',
    tabId: tab,
    chat_id: 'chat-1',
    task_id: 'task-3',
    task: 'a task',
    events: [],
  });
  readAgain();
  assert.strictEqual(row(win).text, '$9.75');
  // A frame that only counts what a task used moves the chat nowhere,
  // as on screen.
  send(win, {
    type: 'usage_info',
    total_tokens: 9,
    cost_usd: 0.5,
    total_steps: 1,
    tabId: tab,
    taskId: 'task-4',
  });
  setBudget(win, '10');
  assert.strictEqual(lastMsg(posted, 'setTaskBudget').taskId, 'task-3');
  // What its answer names is that task's budget: the task the run
  // moves on to next starts under the amount of the tab.
  send(win, {type: 'taskBudget', taskId: 'task-3', maxBudget: 6, error: 'spent'});
  assert.strictEqual(row(win).text, '$6.00');
  send(win, {type: 'system_output', text: 'next\n', tabId: tab, taskId: 'task-4'});
  assert.strictEqual(row(win).text, '$10.00');
  // A new run takes the chat's transcript: the row is of no task until
  // that run names its own, and shows the amount of the tab.
  publish(win, tab, 'task-4', 3);
  assert.strictEqual(row(win).text, '$3.00');
  send(win, {type: 'clear', chat_id: 'chat-1', tabId: tab});
  assert.strictEqual(row(win).text, '$10.00');
});

test('a refusal is told in the row; an answer that is not the awaited one is dropped; an outage frees the value', () => {
  const {win, posted, tab} = makePage();
  runTask(win, tab, 'task-1', 5);
  setBudget(win, '50');
  // Not this task's, not this machine's: the value waits on.
  send(win, {type: 'taskBudget', taskId: 'task-9', maxBudget: 50});
  send(win, {type: 'taskBudget', taskId: 'task-1', maxBudget: 50, machine: 'remote-1'});
  assert.deepStrictEqual([row(win).text, row(win).busy], ['$50.00', true]);
  // The daemon changed nothing and says why: the row says it, and shows
  // the budget the task runs under.
  const spent = 'The task has already spent more than $50.00.';
  send(win, {type: 'taskBudget', taskId: 'task-1', maxBudget: 5, error: spent});
  assert.deepStrictEqual(
    [row(win).text, row(win).busy, row(win).note],
    ['$5.00', false, spent],
  );
  // So it is for a task that runs nowhere on that daemon (no budget named).
  setBudget(win, '60');
  assert.strictEqual(row(win).note, '', 'a new amount starts without the old word');
  const gone = 'The task is not running.';
  send(win, {type: 'taskBudget', taskId: 'task-1', maxBudget: null, error: gone});
  assert.deepStrictEqual(
    [row(win).text, row(win).busy, row(win).note],
    ['$5.00', false, gone],
  );
  // The connection drops under an edit: no answer will come.
  setBudget(win, '70');
  assert.strictEqual(row(win).busy, true);
  send(win, {type: 'daemonStatus', connected: false});
  assert.deepStrictEqual([row(win).text, row(win).busy], ['$5.00', false]);
  reconnect(win, posted);
  send(win, {type: 'taskBudget', taskId: 'task-1', maxBudget: 70, error: 'late'});
  assert.deepStrictEqual([row(win).text, row(win).note], ['$5.00', '']);
  // An answer for a task that is no longer the one shown is dropped.
  setBudget(win, '80');
  runTask(win, tab, 'task-2', 81);
  assert.deepStrictEqual([row(win).text, row(win).busy], ['$81.00', false]);
  send(win, {type: 'taskBudget', taskId: 'task-1', maxBudget: 5, error: 'too late'});
  assert.deepStrictEqual([row(win).text, row(win).note], ['$81.00', '']);
  // Refused or not, the amount stayed the tab's: its next task gets it.
  send(win, {type: 'status', running: false, tabId: tab});
  assert.strictEqual(row(win).text, '$80.00');
});

test('a chat on a registered machine: the amount goes over that machine\u2019s default, and to that machine', () => {
  const {win, posted, tab} = makePage({bodyClass: 'remote-chat'});
  send(win, {
    type: 'machines',
    machines: [
      {name: 'box-a', local: true, status: 'reachable'},
      {name: 'remote-1', status: 'reachable'},
    ],
    checkedAt: 1,
  });
  pickMachine(win, 'remote-1');
  send(win, {
    type: 'machineWorkDirs',
    machine: 'remote-1',
    workDir: '/box/dir',
    recentWorkDirs: [],
    maxBudget: 100,
    error: '',
  });
  assert.strictEqual(row(win).text, '$100.00', 'the default of that machine');
  setBudget(win, '7');
  assert.strictEqual(row(win).text, '$7.00');
  sendPrompt(win, 'go');
  const sent = lastMsg(posted, 'submit');
  assert.deepStrictEqual([sent.machine, sent.maxBudget], ['remote-1', 7]);
  send(win, {type: 'tabMachine', tabId: tab, machine: 'remote-1'});
  runTask(win, tab, 'task-1', 7);
  setBudget(win, '9');
  assert.deepStrictEqual(commands(posted, 'setTaskBudget'), [
    {taskId: 'task-1', maxBudget: 9, machine: 'remote-1'},
  ]);
  send(win, {type: 'taskBudget', taskId: 'task-1', maxBudget: 9});
  assert.strictEqual(row(win).busy, true, 'this daemon runs no such task');
  send(win, {type: 'taskBudget', taskId: 'task-1', maxBudget: 9, machine: 'remote-1'});
  assert.deepStrictEqual([row(win).text, row(win).busy], ['$9.00', false]);
  // The machine's answer and the settings it publishes come by two
  // ways.  Settings that came since the change was sent are the last
  // word: here those of a change another window made after this one,
  // which the answer to this one, coming last, does not undo.
  setBudget(win, '12');
  publish(win, tab, 'task-1', 12);
  publish(win, tab, 'task-1', 15);
  assert.deepStrictEqual([row(win).text, row(win).busy], ['$12.00', true]);
  send(win, {type: 'taskBudget', taskId: 'task-1', maxBudget: 12, machine: 'remote-1'});
  assert.deepStrictEqual([row(win).text, row(win).busy], ['$15.00', false]);
});

test('a change sent to a machine awaits the answer for that machine: when the machine is lost this daemon answers for it; on another machine the row is that machine\u2019s', () => {
  const {win, posted, tab} = makePage({bodyClass: 'remote-chat'});
  send(win, {
    type: 'machines',
    machines: [
      {name: 'box-a', local: true, status: 'reachable'},
      {name: 'remote-1', status: 'reachable'},
      {name: 'remote-2', status: 'reachable'},
    ],
    checkedAt: 1,
  });
  const taskOn = (tabId, machine) => {
    send(win, {type: 'tabMachine', tabId: tabId, machine: machine});
    send(win, {
      type: 'task_events',
      tabId: tabId,
      chat_id: 'chat-1',
      task_id: 'task-1',
      task: 'a task',
      events: [{type: 'task_settings', settings: settingsOf('task-1', 5)}],
    });
    send(win, {type: 'status', running: true, attached: true, tabId: tabId});
  };
  taskOn(tab, 'remote-1');
  setBudget(win, '11');
  assert.deepStrictEqual([row(win).text, row(win).busy], ['$11.00', true]);
  // The machine is lost while this daemon stays.  The tab's run is
  // over on this page, and no row waits for a task its tab does not
  // run: the value can be pressed, for the amount of the tab's tasks.
  send(win, {type: 'status', running: false, lost: 'remote-1', tabId: tab});
  assert.deepStrictEqual([row(win).text, row(win).busy], ['$11.00', false]);
  key(win, openBox(win), 'Escape');
  // The machine is back and the task runs still.  The answer to the
  // change is owed still (this daemon answers for a machine that does
  // not), and the task takes no second change before it.
  send(win, {type: 'status', running: true, attached: true, tabId: tab});
  assert.deepStrictEqual([row(win).text, row(win).busy], ['$11.00', true]);
  click(win, row(win).button);
  assert.strictEqual(row(win).box, null);
  send(win, {
    type: 'taskBudget',
    taskId: 'task-1',
    maxBudget: null,
    error: 'remote-1 does not answer',
    machine: 'remote-1',
  });
  assert.deepStrictEqual(
    [row(win).text, row(win).busy, row(win).note],
    ['$5.00', false, 'remote-1 does not answer'],
  );
  // The tab is bound to another machine under a change.  The row is of
  // the task on that machine now: the first machine's late refusal is
  // not its to show.
  setBudget(win, '12');
  assert.strictEqual(row(win).busy, true);
  send(win, {type: 'tabMachine', tabId: tab, machine: 'remote-2'});
  assert.deepStrictEqual(
    [byId(win, 'meta-machine').textContent, row(win).text, row(win).busy],
    ['remote-2', '$5.00', false],
  );
  send(win, {
    type: 'taskBudget',
    taskId: 'task-1',
    maxBudget: 4,
    error: 'remote-1 says no',
    machine: 'remote-1',
  });
  assert.deepStrictEqual([row(win).text, row(win).note], ['$5.00', '']);
  // Bound away under a change and back before its answer: the change
  // is awaited still, so no second one is made, and its answer, which
  // no other change can be taken for, ends it.
  setBudget(win, '13');
  assert.strictEqual(row(win).busy, true);
  send(win, {type: 'tabMachine', tabId: tab, machine: 'remote-1'});
  assert.deepStrictEqual([row(win).text, row(win).busy], ['$5.00', false]);
  send(win, {type: 'tabMachine', tabId: tab, machine: 'remote-2'});
  assert.deepStrictEqual([row(win).text, row(win).busy], ['$13.00', true]);
  click(win, row(win).button);
  assert.strictEqual(row(win).box, null);
  send(win, {
    type: 'taskBudget',
    taskId: 'task-1',
    maxBudget: 5,
    error: 'remote-2 says no',
    machine: 'remote-2',
  });
  assert.deepStrictEqual(
    [row(win).text, row(win).busy, row(win).note],
    ['$5.00', false, 'remote-2 says no'],
  );
  assert.deepStrictEqual(commands(posted, 'setTaskBudget'), [
    {taskId: 'task-1', maxBudget: 11, machine: 'remote-1'},
    {taskId: 'task-1', maxBudget: 12, machine: 'remote-1'},
    {taskId: 'task-1', maxBudget: 13, machine: 'remote-2'},
  ]);
});

test('a change awaits its answer whatever becomes of the tabs: the tabs listed again, its task left and taken up again, the tab that asked closed', () => {
  const {win, posted, tab} = makePage();
  const listed = ids => ({
    type: 'tabs_state',
    tabs: ids.map(id => ({tabId: id, title: id})),
  });
  const replayOf = (tabId, taskId) => ({
    type: 'task_events',
    tabId: tabId,
    chat_id: 'chat-1',
    task_id: taskId,
    task: 'a task',
    events: [{type: 'task_settings', settings: settingsOf(taskId, 5)}],
  });
  // Another chat runs a task of its own all the while.
  runTask(win, tab, 'task-9', 5);
  win._testApi.createNewTab();
  const asked = win._testApi.getActiveTabId();
  runTask(win, asked, 'task-1', 5);
  setBudget(win, '14');
  assert.deepStrictEqual([row(win).text, row(win).busy], ['$14.00', true]);
  // The run moves on to its next task, the daemon lists the tabs as
  // they are, and the tab is on the task under the change again: its
  // value waits as before, not to be pressed a second time.
  send(win, {type: 'system_output', text: 'next\n', tabId: asked, taskId: 'task-2'});
  assert.strictEqual(row(win).busy, false);
  send(win, listed([tab, asked]));
  send(win, replayOf(asked, 'task-1'));
  assert.deepStrictEqual([row(win).text, row(win).busy], ['$14.00', true]);
  // The tab closes on another surface, where the chat is then opened
  // again in a tab of its own: that tab waits for the answer too, and
  // is told it.
  send(win, listed([tab]));
  assert.strictEqual(win._testApi.getActiveTabId(), tab, 'the other chat is on screen');
  send(win, listed([tab, 'again']));
  send(win, {type: 'status', running: true, attached: true, tabId: 'again'});
  send(win, replayOf('again', 'task-1'));
  clickTab(win, 'again');
  assert.deepStrictEqual([row(win).text, row(win).busy], ['$14.00', true]);
  click(win, row(win).button);
  assert.strictEqual(row(win).box, null);
  send(win, {type: 'taskBudget', taskId: 'task-1', maxBudget: 14});
  assert.deepStrictEqual([row(win).text, row(win).busy], ['$14.00', false]);
  assert.deepStrictEqual(commands(posted, 'setTaskBudget'), [
    {taskId: 'task-1', maxBudget: 14},
  ]);
});

test('settings published again are the task\u2019s newest: the row and a saved page follow them, the transcript stays as it is', () => {
  const {win, posted, tab} = makePage();
  runTask(win, tab, 'task-1', 5);
  send(win, {type: 'system_output', text: 'working\n', tabId: tab, taskId: 'task-1'});
  // The reader holds the chat away from its end.
  const out = byId(win, 'output');
  let top = 0;
  Object.defineProperty(out, 'scrollHeight', {value: 1000, configurable: true});
  Object.defineProperty(out, 'clientHeight', {value: 200, configurable: true});
  Object.defineProperty(out, 'scrollTop', {
    get: () => top,
    set: value => {
      top = value;
    },
    configurable: true,
  });
  out.scrollTop = 100;
  out.dispatchEvent(new win.Event('scroll'));
  const transcript = out.innerHTML;
  publish(win, tab, 'task-1', 50);
  assert.strictEqual(row(win).text, '$50.00');
  assert.deepStrictEqual(
    [out.innerHTML === transcript, out.scrollTop, out.nextElementSibling.hidden],
    [true, 100, true],
    'nothing arrived in the transcript: no panel, no scroll, no "New output"',
  );

  // A replay holds every one of them: the last is the task's.
  send(win, {type: 'status', running: false, tabId: tab});
  const own = budget => ({type: 'task_settings', settings: settingsOf('task-1', budget)});
  const child = {type: 'task_settings', settings: settingsOf('task-sub', 1)};
  const twice = [own(5), {type: 'system_output', text: 'working\n'}, child, own(60)];
  send(win, {
    type: 'task_events',
    tabId: tab,
    chat_id: 'chat-1',
    task_id: 'task-1',
    task: 'a task',
    events: twice,
  });
  assert.strictEqual(row(win).text, '$60.00');

  // So does a saved page, for each task of the chat; the settings of a
  // sub-agent in a task's stream are not that task's, wherever they
  // stand in it, and a task listed without its stream states none.
  const saved = savedLines(win, posted, [
    {task: 'changed', task_id: 'task-1', events: twice},
    {task: 'as started', task_id: 'task-0', events: [
      {type: 'task_settings', settings: settingsOf('task-0', 5)},
      child,
    ]},
    {task: 'sub-agent first', task_id: 'task-2', events: [
      child,
      {type: 'task_settings', settings: settingsOf('task-2', 5)},
      {type: 'task_settings', settings: settingsOf('task-2', 9)},
    ]},
    {task: 'sub-agent alone', task_id: 'task-3', events: [child]},
    {task: 'unread', task_id: 'task-00'},
    // An older daemon's settings name no task: the first of a stream
    // are its task's.
    {task: 'unnamed', task_id: 'task-4', events: [
      {type: 'task_settings', settings: {model: 'model-x', max_budget: 4}},
      {type: 'task_settings', settings: {model: 'model-x', max_budget: 1}},
      child,
    ]},
    // Not the ones that follow a sub-agent's: this task states none.
    {task: 'unnamed, not first', task_id: 'task-5', events: [
      child,
      {type: 'task_settings', settings: {model: 'model-x', max_budget: 34}},
    ]},
  ]);
  assert.deepStrictEqual(saved, [
    'Max budget:$60.00',
    'Task id:task-1',
    'Max budget:$5.00',
    'Task id:task-0',
    'Max budget:$9.00',
    'Task id:task-2',
    'Max budget:$4.00',
    'Task id:\u2014',
  ]);
});

test('a saved page gives the task on screen the settings on hand only while they can be its own', () => {
  const {win, posted, tab} = makePage();
  runTask(win, tab, 'task-1', 5);
  send(win, {type: 'system_output', text: 'working\n', tabId: tab, taskId: 'task-1'});
  const first = {
    task: 'first',
    task_id: 'task-1',
    events: [{type: 'task_settings', settings: settingsOf('task-1', 5)}],
  };
  const next = {task: 'next', task_id: 'task-2'};
  const firstLines = ['Max budget:$5.00', 'Task id:task-1'];
  const unknown = ['Max budget:\u2014', 'Task id:\u2014'];
  // The run moves on to its next task, whose settings have not come:
  // the ones on hand name the task before.  The section of the task on
  // screen states none of them, whether the daemon lists that task yet
  // or not.
  send(win, {type: 'system_output', text: 'next\n', tabId: tab, taskId: 'task-2'});
  assert.deepStrictEqual(
    savedLines(win, posted, [first, next]),
    firstLines.concat(unknown),
  );
  assert.deepStrictEqual(
    savedLines(win, posted, [first]),
    firstLines.concat(unknown),
  );
  // Settings that name no task (an older daemon states them so) are
  // the ones of the task on screen, as they always were.
  send(win, {
    type: 'task_settings',
    settings: {model: 'model-x', max_budget: 3},
    tabId: tab,
    taskId: 'task-2',
  });
  assert.deepStrictEqual(
    savedLines(win, posted, [first, next]),
    firstLines.concat(['Max budget:$3.00', 'Task id:\u2014']),
  );
  // Its own settings come: its section states them.
  publish(win, tab, 'task-2', 8);
  assert.deepStrictEqual(
    savedLines(win, posted, [first, next]),
    firstLines.concat(['Max budget:$8.00', 'Task id:task-2']),
  );
});

test('a replay into a tab that is not on screen takes the settings that name its task, as one on screen does', () => {
  const {win, posted, tab} = makePage();
  runTask(win, tab, 'task-1', 5);
  win._testApi.createNewTab();
  const own = budget => ({type: 'task_settings', settings: settingsOf('task-1', budget)});
  send(win, {
    type: 'task_events',
    tabId: tab,
    chat_id: 'chat-1',
    task_id: 'task-1',
    task: 'a task',
    events: [
      own(5),
      own(9),
      {type: 'task_settings', settings: settingsOf('task-sub', 1)},
    ],
  });
  // Back on screen the tab shows its task, at its newest budget, and
  // an amount typed there is that task's: the settings of a sub-agent
  // at the end of the replay were neither the tab's nor its task.
  clickTab(win, tab);
  assert.deepStrictEqual(
    [byId(win, 'meta-task-id').textContent, row(win).text],
    ['task-1', '$9.00'],
  );
  setBudget(win, '8');
  assert.deepStrictEqual(commands(posted, 'setTaskBudget'), [
    {taskId: 'task-1', maxBudget: 8},
  ]);
});

test('the rows are the tab\u2019s own task\u2019s whichever task of the thread the reader is on: an older task tells its budget in its own line, and an amount typed is for the task the tab runs or starts', () => {
  const {win, posted, getState, tab} = makePage();
  runTask(win, tab, 'task-1', 5);
  send(win, {type: 'system_output', text: 'working\n', tabId: tab, taskId: 'task-1'});
  // The reader is on the task before this one, fetched into the thread.
  // Its tags are not asked for, and an answer that names it (one for
  // another surface) is not the row's.
  const older = tabId => ({
    type: 'adjacent_task_events',
    tabId: tabId,
    direction: 'prev',
    task: 'older task',
    task_id: 'task-0',
    events: [
      {type: 'task_settings', settings: settingsOf('task-0', 3)},
      {type: 'system_output', text: 'older\n'},
    ],
  });
  send(win, older(tab));
  const tagsOf = (taskId, tags) =>
    send(win, {type: 'taskTags', taskId: taskId, tags: tags, allTags: tags, editable: false});
  tagsOf('task-0', ['red', 'blue']);
  tagsOf('task-1', ['green']);
  const rows = () => ({
    task: byId(win, 'meta-task-id').textContent,
    tags: Array.from(
      byId(win, 'meta-tags').querySelectorAll('.meta-tag'),
      chip => chip.textContent,
    ),
    asked: commands(posted, 'getTaskTags'),
  });
  const before = rows();
  assert.deepStrictEqual(
    [before, row(win).text],
    [{task: 'task-1', tags: ['green'], asked: [{taskId: 'task-1'}]}, '$5.00'],
    'the rows of the task the tab runs',
  );
  // The older task tells the budget it ran under in its own line: as
  // text, which no press changes.
  const past = neighbourBudget(win, 'task-0');
  assert.deepStrictEqual(
    [past.textContent, past.querySelector('button, input')],
    ['$3.00', null],
  );
  // The running task's settings come again (its budget was changed on
  // another surface) under an open box: the box stays, with what was
  // typed, and the amount entered is sent for that task.
  const box = openBox(win);
  typeInto(win, box, '19');
  publish(win, tab, 'task-1', 9);
  assert.deepStrictEqual(
    [rows(), row(win).box === box, box.value],
    [before, true, '19'],
  );
  key(win, box, 'Enter');
  assert.deepStrictEqual(
    [row(win).text, row(win).busy, savedAmounts(getState), commands(posted, 'setTaskBudget')],
    ['$19.00', true, {[tab]: 19}, [{taskId: 'task-1', maxBudget: 19}]],
  );
  assert.strictEqual(past.textContent, '$3.00', 'the older task keeps its own');

  // A run that has not named its task yet, the reader on the older
  // task: the rows name no task, and an amount typed there is kept for
  // the starting task and sent when it states its settings.
  const starting = makePage();
  send(starting.win, {type: 'clear', chat_id: 'chat-1', tabId: starting.tab});
  send(starting.win, {type: 'status', running: true, tabId: starting.tab, startTs: Date.now()});
  send(starting.win, older(starting.tab));
  assert.deepStrictEqual(
    [byId(starting.win, 'meta-task-id').textContent, row(starting.win).text],
    ['\u2014', '$10.00'],
    'not the older task: the budget of the tab\u2019s next task',
  );
  setBudget(starting.win, '6');
  publish(starting.win, starting.tab, 'task-1', 5);
  assert.deepStrictEqual(
    [commands(starting.posted, 'setTaskBudget'), savedAmounts(starting.getState)],
    [[{taskId: 'task-1', maxBudget: 6}], {[starting.tab]: 6}],
  );
});

test('a sub-agent\u2019s tab takes an amount for its task while that runs, and keeps none', () => {
  const {win, posted, getState, tab} = makePage();
  runTask(win, tab, 'task-1', 5);
  send(win, {
    type: 'openSubagentTab',
    tab_id: 'sub-1',
    parent_tab_id: tab,
    description: 'child',
    task_id: 'task-sub',
    taskIndex: 0,
  });
  clickTab(win, 'sub-1');
  publish(win, 'sub-1', 'task-sub', 2);
  assert.deepStrictEqual([row(win).text, !!row(win).button], ['$2.00', true]);
  setBudget(win, '4');
  assert.deepStrictEqual(commands(posted, 'setTaskBudget'), [
    {taskId: 'task-sub', maxBudget: 4},
  ]);
  send(win, {type: 'taskBudget', taskId: 'task-sub', maxBudget: 4});
  assert.deepStrictEqual([row(win).text, row(win).busy], ['$4.00', false]);
  // Its task ends under an open box.  The tab starts no task: it has no
  // amount to keep, and the row is text as before.
  openBox(win);
  send(win, {type: 'status', running: false, tabId: 'sub-1'});
  assert.deepStrictEqual(
    [row(win).text, row(win).button, row(win).box, savedAmounts(getState)],
    ['$4.00', null, null, {}],
  );
});

test('the amount is the tab\u2019s: it comes back with the saved page state and goes with the tab', () => {
  const {win, posted, getState} = makePage({
    bodyClass: 'remote-chat',
    initialState: {tabBudgetPicks: {kept: 30, gone: 5, odd: 'much', none: 0}},
  });
  const listed = id => ({tabId: id, title: id});
  send(win, {type: 'tabs_state', tabs: ['kept', 'odd', 'none'].map(listed)});
  assert.deepStrictEqual(
    savedAmounts(getState),
    {kept: 30},
    'the amount of a tab that is still open, and nothing that is no amount',
  );
  clickTab(win, 'kept');
  assert.strictEqual(row(win).text, '$30.00');
  sendPrompt(win, 'go');
  assert.strictEqual(lastMsg(posted, 'submit').maxBudget, 30);
  // The tab is closed, here or on another surface.
  send(win, {type: 'status', running: false, tabId: 'kept'});
  send(win, {type: 'tabs_state', tabs: ['odd', 'none'].map(listed)});
  assert.ok(!win._testApi.openTabs().some(t => t.id === 'kept'), 'the tab is gone');
  assert.deepStrictEqual(savedAmounts(getState), {});
});

test('behind a file on screen the row is the chat\u2019s: its running task takes the amount', () => {
  const {win, posted, getState, tab} = makePage({bodyClass: 'remote-chat'});
  runTask(win, tab, 'task-1', 5);
  send(win, {
    type: 'fileContent',
    tabId: tab,
    path: '/repo/notes.md',
    name: 'notes.md',
    content: '# Notes',
    version: 'v1',
  });
  assert.notStrictEqual(win._testApi.getActiveTabId(), tab, 'the file is on screen');
  assert.deepStrictEqual([row(win).text, !!row(win).button], ['$5.00', true]);
  setBudget(win, '8');
  assert.deepStrictEqual(commands(posted, 'setTaskBudget'), [
    {taskId: 'task-1', maxBudget: 8},
  ]);
  assert.deepStrictEqual(savedAmounts(getState), {[tab]: 8});
  send(win, {type: 'taskBudget', taskId: 'task-1', maxBudget: 8});
  assert.deepStrictEqual([row(win).text, row(win).busy], ['$8.00', false]);
  // The settings published again reach the chat behind the file, and
  // the row; so does the end of the task, which leaves the row to the
  // amount of the tab.  The settings of another task leave the rows to
  // the task they show, as before.
  publish(win, tab, 'task-1', 9);
  assert.strictEqual(row(win).text, '$9.00');
  send(win, {type: 'status', running: false, tabId: tab});
  assert.strictEqual(row(win).text, '$8.00');
  publish(win, tab, 'task-2', 1);
  assert.deepStrictEqual(
    [byId(win, 'meta-task-id').textContent, row(win).text],
    ['task-1', '$8.00'],
  );
  // The chat closes on another surface.  With no chat behind the file
  // there is nothing to set an amount for: the row is text.
  send(win, {type: 'tabs_state', tabs: [{tabId: tab, title: 'chat'}]});
  send(win, {type: 'tabs_state', tabs: []});
  assert.ok(!win._testApi.openTabs().some(t => t.id === tab), 'the chat is gone');
  assert.deepStrictEqual([row(win).text, row(win).button], ['$10.00', null]);
});

report('taskPanelBudget');
