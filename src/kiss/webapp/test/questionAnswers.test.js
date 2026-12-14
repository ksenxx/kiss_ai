// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// End-to-end (jsdom) tests of the answers a page sends to the question
// of a running task and holds for it (media/main.js, the question code
// inside the "sharing-coverage" fences): the real chat.html, main.js
// and voice.js over a recording transport.
//
// * The daemon says on every `askUser` who is asked (`answerer`: ''
//   for the owner of the machine) and takes one answer to a question.
//   The user may answer on two devices, so the page guesses nothing
//   about an answer it sent: the answer goes out under an id of the
//   page (`answerId`), and the one that no question takes any more is
//   refused by that name (`error` with the code `answer_refused`, that
//   id, the `questionId` and `closed`).  Its text comes back to the
//   text box of the tab that sent it, once, as a message: above what
//   was typed since, also when that tab is not on screen, is not back
//   yet after a reload, or has another id by then (a sub-agent's).
//   The question the refusal names is over in every tab of the page
//   that shows it, and no other question is touched.
// * A question that is asked again gets back, in its answer box, the
//   answers the page holds for it (sent, or kept across a reload).  A
//   kept answer whose question is over (the daemon closed it or asks
//   another one, or the task ended) comes back as a message; one that
//   went to a daemon that names no refusal, and was not asked for
//   again, had been taken.
// * A task that ends with nothing but its `status` (one of its tab,
//   or one that names no tab, for the chat on screen) takes its
//   question along, unless its machine is lost.  A question the daemon
//   closed in one tab is over in every tab of the page that shows it.
// * What a page holds for a question outlives its reloads, whichever
//   tabs are back, until its tab closes.

'use strict';

const assert = require('assert');
const {
  send,
  clickTab,
  twoTabs,
  output,
  answering,
} = require('./simplify2_harness');
const {makeRunner, key} = require('./ui_antipattern_harness');
const {announceRetaggedSubagent} = require('./subagent_tab_helpers');
const {
  windows,
  QUESTION_CLOSED,
  openPage,
  byId,
  replay,
  status,
  typeAndEnter,
  askUser,
  questionCall,
  ask,
  written,
  registryLists,
  keptDrafts,
  lastAnswer,
  sentKept,
  KEPT,
  SENT,
  reopened,
} = require('./questionAnswers_helpers');

const {test, report} = makeRunner({windows});

/**
 * The daemon's refusal of `answer`, a `userAnswer` a page sent that no
 * question takes any more: an `error` that names it.
 */
function answerRefused(answer) {
  return {
    type: 'error',
    code: 'answer_refused',
    text: QUESTION_CLOSED,
    tabId: answer.tabId,
    answerId: answer.answerId,
    questionId: answer.questionId,
    closed: true,
  };
}

/** The ids the Question panels of the chat on screen answer to, in order. */
function askedIds(win) {
  return Array.from(
    output(win).querySelectorAll('.tc-question'),
    panel => panel.dataset.askId || '',
  );
}

test('an answer goes out under an id of the page, and one that no question takes any more comes back to the text box', () => {
  // The user has the chat open on two devices and answered on the
  // other one first: the daemon, which hears one answer, refuses the
  // answer of this page by name.
  const {win, posted, tab} = openPage();
  status(win, tab, {running: true});
  ask(win, tab, 'Which branch?', '');
  assert.strictEqual(answering(win), true);
  assert.deepStrictEqual(askedIds(win), ['q-Which branch?']);
  const inp = byId(win, 'task-input');
  let from = posted.length;
  typeAndEnter(win, 'main');
  assert.deepStrictEqual(written(posted, from), [['userAnswer', 'main', tab]]);
  assert.strictEqual(inp.value, '', 'the answer left the box');
  const main = lastAnswer(posted);
  assert.ok(main.answerId, 'it went out under an id of the page');
  // The refusal brings the text, above what was typed since, and says
  // why; the question is over.
  inp.value = 'or dev';
  send(win, answerRefused(main));
  assert.strictEqual(inp.value, 'main\nor dev');
  assert.ok(output(win).textContent.includes(QUESTION_CLOSED), 'the reason is shown');
  assert.strictEqual(answering(win), false);
  assert.deepStrictEqual(askedIds(win), ['']);
  // Said twice, the refusal gives the text back once.
  send(win, answerRefused(main));
  assert.strictEqual(inp.value, 'main\nor dev');
  // What is sent now is a message, which waits for the end of the task.
  from = posted.length;
  key(win, inp, 'Enter');
  assert.deepStrictEqual(written(posted, from), [
    ['appendUserMessage', 'main\nor dev', tab],
  ]);

  // The answer of the other device arrives while the refused answer
  // is on its way, in a tab that is not on screen: the text comes back
  // there all the same, and the tab on screen gets none of it.
  const late = openPage();
  const {first, second} = twoTabs(late.win);
  status(late.win, second, {running: true});
  ask(late.win, second, 'Tag it?', '');
  typeAndEnter(late.win, 'yes');
  clickTab(late.win, first);
  send(late.win, {
    type: 'tool_result',
    tool_name: 'ask_user_question',
    content: 'no',
    tabId: second,
    ts: Date.now(),
  });
  send(late.win, {type: 'askUserDone', tabId: second});
  assert.deepStrictEqual(sentKept(late), [[second, 'q-Tag it?', 'yes']]);
  assert.strictEqual(keptDrafts(late).inputDrafts[second], undefined);
  send(late.win, answerRefused(lastAnswer(late.posted)));
  assert.deepStrictEqual(sentKept(late), []);
  assert.strictEqual(byId(late.win, 'task-input').value, '');
  clickTab(late.win, second);
  assert.strictEqual(byId(late.win, 'task-input').value, 'yes');

  // The daemon asked again before its refusal came (the other device
  // opened the chat), and the page offered the answer box again, with
  // the answer it had sent: the daemon had not taken it.  The user
  // sends it again, with more.  Both are refused: the first refusal
  // finds nothing to give back, the second gives back what was sent
  // last, so no word is lost and none is doubled.
  const again = openPage();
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
  // The text is a message draft from here on, kept as one alone: a
  // reload does not bring it back a second time as an answer.
  assert.deepStrictEqual(keptDrafts(again), {
    inputDrafts: {[again.tab]: 'yes, to main\na prompt'},
    askDrafts: {},
  });

  // The daemon takes an answer or refuses it by name, so the page
  // guesses nothing: not from a close (an interrupted question sends
  // one too), not from the end of the task.  An answer that was on its
  // way when the task ended, or when the question was closed, comes
  // back with the refusal that says so.
  for (const closing of [[], ['askUserDone']]) {
    const ended = openPage();
    status(ended.win, ended.tab, {running: true});
    ask(ended.win, ended.tab, 'Rebase?', '');
    typeAndEnter(ended.win, 'onto main');
    for (const type of closing.concat('task_done'))
      send(ended.win, {type, tabId: ended.tab, success: true});
    assert.strictEqual(byId(ended.win, 'task-input').value, '');
    send(ended.win, answerRefused(lastAnswer(ended.posted)));
    assert.strictEqual(byId(ended.win, 'task-input').value, 'onto main');
    assert.ok(output(ended.win).textContent.includes(QUESTION_CLOSED));
  }
});

test('the question a refusal names is over in every tab of the page that shows it, and no other question is touched', () => {
  // The refusal comes while the answer box of that very question is
  // open again (the daemon asked again, and the page missed that the
  // question was closed since): the box closes, and what is typed
  // there stays, as a message.
  const open = openPage();
  status(open.win, open.tab, {running: true});
  ask(open.win, open.tab, 'Deploy?', '');
  typeAndEnter(open.win, 'not yet');
  send(open.win, askUser(open.tab, 'Deploy?', ''));
  byId(open.win, 'task-input').value = 'not yet, wait';
  send(open.win, answerRefused(lastAnswer(open.posted)));
  assert.strictEqual(answering(open.win), false);
  let from = open.posted.length;
  key(open.win, byId(open.win, 'task-input'), 'Enter');
  assert.deepStrictEqual(written(open.posted, from), [
    ['appendUserMessage', 'not yet, wait', open.tab],
  ]);

  // Two tabs of the page show the chat, and so the question.  The
  // refusal names the tab the answer went out of; the answer box that
  // the daemon had opened again in the other tab alone closes as well,
  // with what is typed there.  The text comes back where it was sent
  // from.
  const two = openPage();
  const {first, second} = twoTabs(two.win);
  for (const tab of [first, second]) {
    send(two.win, {type: 'clear', chat_id: 'one-chat', tabId: tab});
    status(two.win, tab, {running: true});
    ask(two.win, tab, 'Deploy?', '');
  }
  typeAndEnter(two.win, 'not yet');
  const sent = lastAnswer(two.posted);
  assert.strictEqual(sent.tabId, second);
  send(two.win, askUser(first, 'Deploy?', ''));
  assert.strictEqual(answering(two.win), true, 'asked again in the first');
  byId(two.win, 'task-input').value = 'wait';
  send(two.win, answerRefused(sent));
  assert.strictEqual(answering(two.win), false);
  from = two.posted.length;
  key(two.win, byId(two.win, 'task-input'), 'Enter');
  assert.deepStrictEqual(written(two.posted, from), [
    ['appendUserMessage', 'wait', first],
  ]);
  clickTab(two.win, second);
  assert.strictEqual(byId(two.win, 'task-input').value, 'not yet');

  // A refusal is about the question it names and no other.  The user
  // answered two questions here after the other device had, and the
  // task asks the next one now: the late refusals of the earlier
  // answers give their texts back as a message (the prompt that is
  // parked while the user answers, each above what came back before),
  // and the open question stays as it is.
  const next = openPage();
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
  ask(next.win, next.tab, 'Push it?', '');
  assert.strictEqual(answering(next.win), true);
  byId(next.win, 'task-input').value = 'not ye';
  send(next.win, answerRefused(earlier[1]));
  send(next.win, answerRefused(earlier[0]));
  assert.strictEqual(answering(next.win), true);
  assert.strictEqual(byId(next.win, 'task-input').value, 'not ye');
  assert.deepStrictEqual(askedIds(next.win), ['', '', 'q-Push it?']);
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
});

/**
 * A page that leaves for a reload while tab t1 holds the answer 'main'
 * to 'Which branch?', which its user typed over the prompt 'a prompt':
 * only typed, or sent (`sent`).  The daemon said who is asked
 * (`answerer` ''), or it is one that does not (undefined).  `answer`:
 * the `userAnswer` that went out, if any.
 */
function leftWithAnswer(sent, answerer) {
  const before = openPage();
  registryLists(before.win, ['t1']);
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

/** The page of leftWithAnswer after its reload. */
function reloadedWithAnswer(sent, answerer) {
  return reopened(leftWithAnswer(sent, answerer));
}

test('a question asked again gets back the answer the page holds for it, and a kept answer whose question is over is a message', () => {
  // The daemon asks the question again (the other device opened the
  // chat): the answer that was sent is back in the answer box, and
  // what the user adds there is kept with it for a reload.
  const mine = openPage();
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

  // The page was reloaded while its user typed an answer: the daemon
  // asks the question again, and the answer is back in its box, over
  // the prompt that is parked.  Once: asked once more, the text is not
  // doubled.
  const after = reloadedWithAnswer(false, '');
  assert.strictEqual(byId(after.win, 'task-input').value, 'a prompt');
  ask(after.win, 't1', 'Which branch?', '');
  assert.strictEqual(answering(after.win), true);
  assert.strictEqual(byId(after.win, 'task-input').value, 'main');
  send(after.win, askUser('t1', 'Which branch?', ''));
  assert.strictEqual(byId(after.win, 'task-input').value, 'main');
  assert.deepStrictEqual(keptDrafts(after), {
    inputDrafts: {t1: 'a prompt'},
    askDrafts: {t1: KEPT},
  });

  // The question the answer was kept for is over when the daemon asks
  // another one, or when the task ends.  An answer that was only typed
  // comes back as a message then; one that was sent to a daemon that
  // names no refusal, and that it did not ask for again, had been
  // taken.
  const other = reloadedWithAnswer(false, '');
  ask(other.win, 't1', 'Tag it?', '');
  assert.strictEqual(answering(other.win), true);
  assert.strictEqual(byId(other.win, 'task-input').value, '');
  assert.deepStrictEqual(keptDrafts(other).inputDrafts, {t1: 'main\na prompt'});
  for (const [sent, answerer, back] of [
    [false, '', 'main\na prompt'],
    [true, undefined, 'a prompt'],
  ]) {
    const over = reloadedWithAnswer(sent, answerer);
    send(over.win, {type: 'task_done', tabId: 't1', success: true});
    assert.strictEqual(byId(over.win, 'task-input').value, back);
    assert.deepStrictEqual(keptDrafts(over).askDrafts, {});
  }
  // Nothing was typed under the question when the page was reloaded:
  // the page keeps the question all the same, and the end of the task
  // brings nothing back.
  const blank = openPage();
  registryLists(blank.win, ['t1']);
  status(blank.win, 't1', {running: true});
  byId(blank.win, 'task-input').value = 'a prompt';
  ask(blank.win, 't1', 'Which branch?', '');
  assert.deepStrictEqual(keptDrafts(blank), {
    inputDrafts: {t1: 'a prompt'},
    askDrafts: {t1: {...KEPT, answer: ''}},
  });
  const empty = reopened(blank);
  send(empty.win, {type: 'task_done', tabId: 't1', success: true});
  assert.strictEqual(byId(empty.win, 'task-input').value, 'a prompt');
  assert.deepStrictEqual(keptDrafts(empty).askDrafts, {});

  // Likewise when the daemon closes the question that it asked again
  // (somebody answered it on the other device, or it was interrupted):
  // the answer comes back as a message at once.
  for (const sent of [false, true]) {
    const over = reloadedWithAnswer(sent, '');
    ask(over.win, 't1', 'Which branch?', '');
    assert.strictEqual(byId(over.win, 'task-input').value, 'main');
    send(over.win, {type: 'askUserDone', tabId: 't1'});
    assert.strictEqual(answering(over.win), false);
    assert.strictEqual(byId(over.win, 'task-input').value, 'main\na prompt');
    assert.deepStrictEqual(keptDrafts(over).askDrafts, {});
  }
  // So it does when the close comes before the daemon asked again.
  const unasked = reloadedWithAnswer(false, '');
  send(unasked.win, {type: 'askUserDone', tabId: 't1'});
  assert.strictEqual(byId(unasked.win, 'task-input').value, 'main\na prompt');
  assert.deepStrictEqual(keptDrafts(unasked).askDrafts, {});
  // And when the daemon closes the question in another tab of the page
  // that shows it: the answer kept for this tab has none to wait for.
  const twice = reloadedWithAnswer(false, '');
  registryLists(twice.win, ['t1', 't2']);
  status(twice.win, 't2', {running: true});
  ask(twice.win, 't2', 'Which branch?', '');
  assert.strictEqual(keptDrafts(twice).askDrafts.t1.answer, 'main');
  send(twice.win, {type: 'askUserDone', tabId: 't2'});
  assert.deepStrictEqual(keptDrafts(twice), {
    inputDrafts: {t1: 'main\na prompt'},
    askDrafts: {},
  });
});

test('a task that ends with no word but its status takes its question along', () => {
  const {win, tab} = openPage();
  status(win, tab, {running: true});
  ask(win, tab, 'Which branch?', '');
  assert.strictEqual(answering(win), true);
  byId(win, 'task-input').value = 'mai';
  // No task_done came and no askUserDone: the status alone says that
  // the task is over.  Its answer box closes, what was typed there is
  // a message, and its panel answers to the question no longer.
  status(win, tab, {running: false});
  assert.strictEqual(answering(win), false);
  assert.strictEqual(byId(win, 'task-input').value, 'mai');
  assert.deepStrictEqual(askedIds(win), ['']);
  // Said again, the status finds nothing to end.
  status(win, tab, {running: false});
  assert.strictEqual(byId(win, 'task-input').value, 'mai');
  // A status that names no tab is of the chat on screen (a daemon
  // that shows one chat sends such): its question ends likewise.
  status(win, tab, {running: true});
  ask(win, tab, 'Sign it?', '');
  assert.strictEqual(answering(win), true);
  send(win, {type: 'status', running: false});
  assert.strictEqual(answering(win), false);
  // So ends the question the user answered, when no close said that
  // the daemon took the answer.
  status(win, tab, {running: true});
  ask(win, tab, 'Push it?', '');
  byId(win, 'task-input').value = '';
  typeAndEnter(win, 'yes');
  assert.deepStrictEqual(askedIds(win), ['', '', 'q-Push it?']);
  status(win, tab, {running: false});
  assert.deepStrictEqual(askedIds(win), ['', '', '']);

  // The task of a machine that is lost may run there still, and asks
  // again once its stream is back: its question stays until the
  // machine says that nothing runs.
  const far = openPage();
  send(far.win, {
    type: 'machines',
    machines: [
      {name: 'laptop', local: true, status: 'reachable'},
      {name: 'vm', local: false, status: 'reachable'},
    ],
  });
  send(far.win, {type: 'tabMachines', machines: {[far.tab]: 'vm'}});
  status(far.win, far.tab, {running: true});
  ask(far.win, far.tab, 'Which branch?', '');
  status(far.win, far.tab, {running: false, lost: 'vm'});
  assert.strictEqual(answering(far.win), true);
  status(far.win, far.tab, {running: false});
  assert.strictEqual(answering(far.win), false);
});

/**
 * A page with two tabs that show the question 'Deploy?', the second
 * one on screen; the daemon has not said which chat either shows.
 */
function askedInTwoTabs() {
  const page = openPage();
  const {first, second} = twoTabs(page.win);
  for (const tab of [first, second]) {
    status(page.win, tab, {running: true});
    ask(page.win, tab, 'Deploy?', '');
  }
  assert.strictEqual(answering(page.win), true);
  byId(page.win, 'task-input').value = 'ye';
  return Object.assign(page, {first, second});
}

/** The question is over in both tabs of `page`; what was typed in the second stays. */
function assertOverInBoth(page) {
  assert.strictEqual(answering(page.win), false, 'the second tab');
  assert.strictEqual(byId(page.win, 'task-input').value, 'ye');
  clickTab(page.win, page.first);
  assert.strictEqual(answering(page.win), false, 'the first tab');
}

test('a question the daemon closed in one tab is over in every tab of the page that shows it', () => {
  // The user answered on another device, and the close reaches the
  // first tab alone: the answer box of the second tab closes as well,
  // and what is typed there stays, as a message.
  const closed = askedInTwoTabs();
  send(closed.win, {type: 'askUserDone', tabId: closed.first});
  assertOverInBoth(closed);

  // So it is when the answer arrives in the transcript of the first
  // tab, before any close.
  const shown = askedInTwoTabs();
  send(shown.win, {
    type: 'tool_result',
    tool_name: 'ask_user_question',
    content: 'yes',
    tabId: shown.first,
    ts: Date.now(),
  });
  assertOverInBoth(shown);

  // A replay of the first tab's chat that shows the question open
  // still leaves its answer box as it is, and the tab knows the
  // question by its id still: its close ends it in both tabs.
  const replayed = askedInTwoTabs();
  replay(replayed.win, replayed.first, {events: [questionCall('Deploy?')]});
  clickTab(replayed.win, replayed.first);
  assert.strictEqual(answering(replayed.win), true);
  clickTab(replayed.win, replayed.second);
  send(replayed.win, {type: 'askUserDone', tabId: replayed.first});
  assertOverInBoth(replayed);

  // The page missed the close of a question (it was away), and the
  // task asks the next one: the answer box is that of the new
  // question, what was typed for the old one is a message, and the
  // panel of the old one answers to its id no longer.
  const missed = openPage();
  status(missed.win, missed.tab, {running: true});
  ask(missed.win, missed.tab, 'Tag it?', '');
  byId(missed.win, 'task-input').value = 'v';
  ask(missed.win, missed.tab, 'Sign it?', '');
  assert.strictEqual(answering(missed.win), true);
  assert.deepStrictEqual(askedIds(missed.win), ['', 'q-Sign it?']);
  assert.strictEqual(byId(missed.win, 'task-input').value, '');
  assert.deepStrictEqual(keptDrafts(missed), {
    inputDrafts: {[missed.tab]: 'v'},
    askDrafts: {
      [missed.tab]: {
        question: 'Sign it?',
        answer: '',
        questionId: 'q-Sign it?',
      },
    },
  });

  // A question of a daemon that gives no ids is the tab's alone: its
  // close in one tab leaves the answer box of the other.
  const unnamed = openPage();
  const {first, second} = twoTabs(unnamed.win);
  for (const tab of [first, second]) {
    status(unnamed.win, tab, {running: true});
    send(unnamed.win, {type: 'askUser', question: 'Deploy?', tabId: tab});
  }
  send(unnamed.win, {type: 'askUserDone', tabId: first});
  assert.strictEqual(answering(unnamed.win), true);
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
    ask(back.win, 't1', 'Which branch?', '');
    assert.strictEqual(answering(back.win), true);
    assert.strictEqual(byId(back.win, 'task-input').value, 'main');
  }

  // The answer was sent before the reload and is refused after it: its
  // text comes back.  The end of the task says nothing about a sent
  // answer, so nothing is dropped then, and the refusal that comes
  // after it brings the text all the same.
  for (const ended of [false, true]) {
    const page = reloadedWithAnswer(true, '');
    if (ended) send(page.win, {type: 'task_done', tabId: 't1', success: true});
    assert.strictEqual(byId(page.win, 'task-input').value, 'a prompt');
    assert.deepStrictEqual(sentKept(page), [SENT]);
    send(page.win, answerRefused(page.answer));
    assert.strictEqual(byId(page.win, 'task-input').value, 'main\na prompt');
    assert.deepStrictEqual(sentKept(page), []);
  }

  // The refusal comes after the reload, before the daemon listed the
  // tabs (a registered machine's reaches a page as soon as it is
  // connected).  The verdict is kept with the answer, across another
  // reload too, and the text comes back when its tab does: once.
  const left = leftWithAnswer(true, '');
  const early = openPage({initialState: left.getState()});
  send(early.win, answerRefused(left.answer));
  assert.deepStrictEqual(sentKept(early), [SENT]);
  const state = JSON.parse(JSON.stringify(early.getState()));
  for (const page of [early, openPage({initialState: state})]) {
    registryLists(page.win, ['t1']);
    registryLists(page.win, ['t1']);
    assert.strictEqual(byId(page.win, 'task-input').value, 'main\na prompt');
    assert.deepStrictEqual(sentKept(page), []);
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
  send(back.win, answerRefused(lastAnswer(sub.posted)));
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

  // A tab that closes (here on another page: the daemon lists it no
  // longer) takes with it what the page held for it, which has no
  // text box to come back to, and nothing of another tab.
  const closing = reloadedWithAnswer(true, '');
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

report('questionAnswers');
