// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// Compact mode of the chat transcript (media/main.js, compactSweep)
// and the questions the agent asks: a question is read whole while it
// waits for its answer, and one the user answered stays in sight until
// the daemon closes it.
//
// The tests drive the real page (chat.html + main.js) through window
// messages, as the daemon does; the other cases of compact mode are in
// compactMode.test.js.

'use strict';

const assert = require('assert');
const {click, send, ofType} = require('./simplify2_harness');
const {makeRunner} = require('./ui_antipattern_harness');
const {
  openWindows,
  makePage,
  startTask,
  tool,
  askCall,
  ask,
  askDone,
  answer,
  shape,
  inside,
} = require('./compactMode_helpers');

const {test, report} = makeRunner({windows: openWindows});

test('a question that waits for its answer is read whole', () => {
  const page = makePage({stored: 'on'});
  startTask(page);
  tool(page, 1);
  askCall(page, 41);
  // The call is the current event, one line, until the daemon asks.
  assert.deepStrictEqual(shape(page), [
    'Trajectory 2 events',
    'Question Which branch?',
    '#compact-live',
  ]);
  ask(page, 'q1');
  assert.deepStrictEqual(shape(page), [
    'Trajectory 2 events',
    'open: Question (answer in the chat box below)',
    '#compact-live',
  ]);
  askDone(page);
  answer(page);
  assert.deepStrictEqual(shape(page), [
    'Trajectory 4 events',
    'Thinking',
    '#compact-live',
  ]);
  assert.deepStrictEqual(inside(page).slice(2), ['open: Question', 'open: Response']);

  // A question whose call another event folded before the daemon asked
  // comes back out to be read as soon as the daemon asks, and folds
  // where it stood.
  const late = makePage({stored: 'on'});
  startTask(late);
  askCall(late, 42);
  send(late.win, {type: 'warning', message: 'slow network', tabId: late.tabId});
  const closed = ['Trajectory 2 events', 'Warning: slow network', '#compact-live'];
  assert.deepStrictEqual(shape(late), closed);
  ask(late, 'q2');
  assert.deepStrictEqual(shape(late), [
    'Trajectory 1 event',
    'open: Question (answer in the chat box below)',
    'Warning: slow network',
    '#compact-live',
  ]);
  // The daemon closes the question: its panel folds at once.
  askDone(late);
  assert.deepStrictEqual(shape(late), closed);
  answer(late);
  assert.deepStrictEqual(inside(late), [
    'Prompt do something',
    'open: Question',
    'Warning: slow network',
    'open: Response',
  ]);
});

test('an answered question stays in sight until the daemon closes it', () => {
  const page = makePage({stored: 'on'});
  const {win, tabId} = page;
  startTask(page);
  tool(page, 1);
  askCall(page, 43);
  // The daemon says who is asked ('': the owner of the machine), so the
  // question is open in the tab until the daemon closes it.
  send(win, {type: 'askUser', question: 'Which branch?', questionId: 'q3', answerer: '', tabId});
  win.document.getElementById('task-input').value = 'main';
  click(win, win.document.getElementById('send-btn'));
  assert.strictEqual(ofType(page.posted, 'userAnswer').length, 1, 'setup: the answer went out');
  // The answer is on its way: the panel stays where it stands, without
  // the hint of the answer box, also when the next event comes.
  assert.deepStrictEqual(shape(page), [
    'Trajectory 2 events',
    'open: Question',
    '#compact-live',
  ]);
  tool(page, 2);
  assert.deepStrictEqual(shape(page), [
    'Trajectory 3 events',
    'open: Question',
    'Thinking',
    '#compact-live',
  ]);
  // The daemon closes the question: its panel folds with the others.
  askDone(page);
  assert.deepStrictEqual(shape(page), [
    'Trajectory 4 events',
    'Thinking',
    '#compact-live',
  ]);
});

test('a question that waits stays whole on the page; the letter of an answered one closes its box', () => {
  const page = makePage({stored: 'on'});
  const {win, tabId} = page;
  const send1 = ev => send(win, Object.assign({tabId}, ev));
  startTask(page);
  // The task has its id: what its Trajectory line stands for leaves
  // the page.  Not the call of a question no result has answered,
  // though other calls followed it: the daemon asks, and it is read.
  send1({type: 'tool_call', name: 'Read', path: 'named.txt', taskId: 't1'});
  send1({type: 'tool_result', name: 'Read', content: 'data'});
  askCall(page, 44);
  tool(page, 1);
  assert.deepStrictEqual(shape(page), ['Trajectory 4 events', 'Thinking', '#compact-live']);
  assert.strictEqual(page.O.querySelectorAll(':scope > [data-gone]').length, 2);
  ask(page, 'q4');
  assert.deepStrictEqual(shape(page), [
    'Trajectory 3 events',
    'open: Question (answer in the chat box below)',
    'Thinking',
    '#compact-live',
  ]);

  // The page missed the answer.  The daemon's replay for a page in
  // the mode has a letter for the question, answered since: the
  // answer box closes, and what is typed next is no answer.
  send1({
    type: 'task_events',
    task: 'do something',
    task_id: 't1',
    events: [
      {type: 'lazy_gone', kinds: 'ppqp', steers: []},
      {type: 'tool_call', name: 'Read', path: 'f2.txt'},
    ],
  });
  assert.deepStrictEqual(shape(page), ['Trajectory 4 events', 'Read f2.txt', '#compact-live']);
  win.document.getElementById('task-input').value = 'and the tests';
  click(win, win.document.getElementById('send-btn'));
  assert.strictEqual(ofType(page.posted, 'userAnswer').length, 0);

  // A question the replay brings unanswered, two calls behind, ticks
  // no more (its event has no time) and is not the last call either:
  // it stays whole all the same, for the daemon to ask it again.
  send1({
    type: 'task_events',
    task: 'do something',
    task_id: 't1',
    events: [
      {type: 'lazy_gone', kinds: 'pp', steers: []},
      {type: 'tool_call', name: 'ask_user_question', extras: {question: 'Which branch?'}},
      {type: 'tool_call', name: 'Read', path: 'f3.txt'},
      {type: 'tool_call', name: 'Read', path: 'f4.txt'},
    ],
  });
  assert.deepStrictEqual(shape(page), ['Trajectory 4 events', 'Read f4.txt', '#compact-live']);
  assert.strictEqual(page.O.querySelectorAll(':scope > [data-gone]').length, 3);
  ask(page, 'q5');
  assert.deepStrictEqual(shape(page), [
    'Trajectory 3 events',
    'open: Question (answer in the chat box below)',
    'Read f4.txt',
    '#compact-live',
  ]);
});

report('compactModeQuestions');
