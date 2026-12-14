// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// What the suites of the question a running task asks have in common
// (questionAnswers.test.js and the suites that build on its page): the
// page with its daemon connected, the frames a daemon sends to it,
// what the page wrote to the daemon and what it keeps for a reload.

'use strict';

const {makePage, send, readyTabId} = require('./simplify2_harness');
const {key} = require('./ui_antipattern_harness');

// The windows of the pages opened here, which the runner of a suite
// closes (makeRunner({windows})).
const windows = [];

const SOURCE_URL = 'sharing-main.js';
const QUESTION_CLOSED = 'That question is open no longer.';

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

/**
 * The daemon's `askUser` of `question` in tab `tabId`.  It says who is
 * asked (`answerer`: '' for the owner of the machine, else an
 * address); an older daemon says nothing.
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
 * The page that `page` is after a reload, once the daemon listed tab
 * t1, whose task runs.
 */
function reopened(page) {
  const after = openPage({initialState: page.getState()});
  registryLists(after.win, ['t1']);
  status(after.win, 't1', {running: true});
  return Object.assign(after, {answer: page.answer});
}

module.exports = {
  windows,
  SOURCE_URL,
  QUESTION_CLOSED,
  openPage,
  byId,
  replay,
  status,
  typeAndEnter,
  sentSince,
  WRITES,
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
};
