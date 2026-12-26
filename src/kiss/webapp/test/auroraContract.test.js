// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// The names main.js gives the stylesheets to hang a look on:
//
// * body.task-running is on the page exactly while the chat on screen
//   runs a task, which is while Stop shows: the comet around the
//   composer and the drift of the backdrop go by it.
// * The header of a tool call wears the tool's name (data-tool), live
//   and on a replay, and the Question panel of a question no call
//   asks wears ask_user_question: the glyph before the name goes by
//   it.
// * A result card that arrives live wears rc-live for two seconds, a
//   failed one as well (the stylesheet tells them apart), and holds
//   the band of light that crosses it (.rc-sheen) for as long; one
//   that a replay rebuilds never does.
// * The user's bubble that arrives live (the task that starts, a
//   message typed into the running task, an answer to its question)
//   wears arriving for two seconds: what it says rises into it.  One
//   that a replay rebuilds never does.
//
// The real chat.html + main.js run in jsdom.

'use strict';

const assert = require('assert');
const harness = require('./simplify2_harness');
const {send, click, sleep, readyTabId, snapshotEntry} = harness;

// RESULT_LIVE_MS of main.js.
const RESULT_LIVE_MS = 1000;
// BUBBLE_ARRIVAL_MS of main.js.
const BUBBLE_ARRIVAL_MS = 2000;
const TASK = 'Fix the login bug';

/**
 * A chat page; its main.js is named for the coverage gate
 * (auroraContract.coverage.js).
 *
 * @returns {{win: object, posted: Array<object>, tabId: string}}
 */
function makePage() {
  const made = harness.makePage({
    bodyClass: 'remote-chat',
    sourceUrl: 'auroracontract-main.js',
  });
  return {...made, tabId: readyTabId(made.posted)};
}

/** The daemon starts a task in the chat of tab *tabId*. */
function startTask(win, tabId) {
  send(win, {type: 'setTaskText', text: TASK, tabId});
  send(win, {type: 'clear', chat_id: 'chat-1', tabId});
  send(win, {type: 'status', running: true, tabId, taskId: 'task-1'});
}

/** What the page says of a running task: the body's class, and Stop. */
function runningLook(win) {
  return {
    body: win.document.body.classList.contains('task-running'),
    stop: win.document.getElementById('stop-btn').style.display !== 'none',
  };
}

/** The tool names the headers of the transcript's tool calls wear. */
function toolsWorn(win) {
  return Array.from(win.document.querySelectorAll('#output .tc > .tc-h')).map(
    hdr => hdr.dataset.tool,
  );
}

/**
 * The result cards of the transcript: does each wear rc-live?  A card
 * holds one band of light, as a child, exactly while it does.
 */
function liveCards(win) {
  return Array.from(win.document.querySelectorAll('#output .rc')).map(rc => {
    const live = rc.classList.contains('rc-live');
    assert.strictEqual(rc.querySelectorAll(':scope > .rc-sheen').length, live ? 1 : 0);
    return live;
  });
}

function testTheBodySaysWhileTheChatOnScreenRuns() {
  const {win, tabId} = makePage();
  // The daemon has the page's tab in its list.
  send(win, {type: 'tabs_state', tabs: [snapshotEntry(tabId, 'new chat')]});
  assert.deepStrictEqual(runningLook(win), {body: false, stop: false});
  startTask(win, tabId);
  assert.deepStrictEqual(runningLook(win), {body: true, stop: true});
  // Another chat, which runs nothing, takes the screen...
  click(win, win.document.getElementById('new-chat-btn'));
  assert.notStrictEqual(win._testApi.getActiveTabId(), tabId);
  assert.deepStrictEqual(runningLook(win), {body: false, stop: false});
  // ...and the running one comes back.
  win._testApi.switchToTab(tabId);
  assert.deepStrictEqual(runningLook(win), {body: true, stop: true});
  // Its task ends.
  send(win, {type: 'status', running: false, tabId});
  assert.deepStrictEqual(runningLook(win), {body: false, stop: false});
  win.close();
  console.log('  ok - the body says so while the chat on screen runs a task');
}

function testAToolCallWearsItsToolsName() {
  const calls = [
    {type: 'tool_call', name: 'Bash', command: 'ls'},
    {type: 'tool_call', name: 'Read', path: '/tmp/notes.txt'},
    {type: 'tool_call', name: 'ask_user_question', extras: {question: 'Which?'}},
    // A call that names no tool.
    {type: 'tool_call'},
  ];
  const worn = ['Bash', 'Read', 'ask_user_question', 'Tool'];

  // Live.
  const live = makePage();
  startTask(live.win, live.tabId);
  for (const call of calls) {
    send(live.win, {...call, tabId: live.tabId, taskId: 'task-1'});
  }
  assert.deepStrictEqual(toolsWorn(live.win), worn);
  // A question that no ask_user_question call asks has a Question
  // panel of the page's own, which wears that tool's name too.
  send(live.win, {type: 'askUser', question: 'Which branch?', tabId: live.tabId});
  const asked = live.win.document.querySelector('#output .tc-question-asked .tc-h');
  assert.strictEqual(asked.dataset.tool, 'ask_user_question');
  live.win.close();

  // On a replay.
  const replayed = makePage();
  send(replayed.win, {
    type: 'task_events',
    tabId: replayed.tabId,
    chat_id: 'chat-1',
    task: TASK,
    events: calls,
  });
  assert.deepStrictEqual(toolsWorn(replayed.win), worn);
  replayed.win.close();
  console.log("  ok - a tool call wears its tool's name, live and on a replay");
}

async function testAResultThatArrivesLiveIsMarkedForAWhile() {
  const results = [
    {type: 'result', text: 'done', summary: 'All done', success: true},
    {type: 'result', text: 'no', summary: 'It broke', success: false},
  ];

  // A replay rebuilds the cards: none just arrived.
  const replayed = makePage();
  send(replayed.win, {
    type: 'task_events',
    tabId: replayed.tabId,
    chat_id: 'chat-1',
    task: TASK,
    events: results,
  });
  assert.deepStrictEqual(liveCards(replayed.win), [false, false]);
  replayed.win.close();

  // Live: each is marked as it arrives, the failed one too...
  const {win, tabId} = makePage();
  startTask(win, tabId);
  for (const result of results) {
    send(win, {...result, tabId, taskId: 'task-1'});
  }
  assert.deepStrictEqual(liveCards(win), [true, true]);
  // ...and for no longer than the mark's time.
  await sleep(RESULT_LIVE_MS - 500);
  assert.deepStrictEqual(liveCards(win), [true, true]);
  await sleep(600);
  assert.deepStrictEqual(liveCards(win), [false, false]);
  win.close();
  console.log('  ok - a result that arrives live is marked for a while, a replayed one never');
}

/** The user's bubbles of the transcript: does each wear arriving? */
function arrivingBubbles(win) {
  return Array.from(
    win.document.querySelectorAll('#output .task-panel, #output .user-msg'),
  ).map(bubble => bubble.classList.contains('arriving'));
}

async function testABubbleThatArrivesLiveIsMarkedForAWhile() {
  // A message typed into the running task, and the answer to its
  // question.
  const said = [
    {type: 'prompt', steer: true, text: 'And the tests', promptIds: ['m-1']},
    {type: 'tool_call', name: 'ask_user_question', extras: {question: 'Which?'}},
    {type: 'tool_result', tool_name: 'ask_user_question', content: 'The first'},
  ];

  // A replay rebuilds the task's bubble and theirs: none just arrived.
  const replayed = makePage();
  send(replayed.win, {
    type: 'task_events',
    tabId: replayed.tabId,
    chat_id: 'chat-1',
    task: TASK,
    events: said,
  });
  assert.deepStrictEqual(arrivingBubbles(replayed.win), [false, false, false]);
  replayed.win.close();

  const {win, tabId} = makePage();
  // A task that starts with no text to show has no bubble.
  send(win, {type: 'clear', chat_id: 'chat-1', tabId});
  assert.deepStrictEqual(arrivingBubbles(win), []);
  // Live: each is marked as it arrives...
  startTask(win, tabId);
  for (const event of said) {
    send(win, {...event, tabId, taskId: 'task-1'});
  }
  assert.deepStrictEqual(arrivingBubbles(win), [true, true, true]);
  // ...and for no longer than the mark's time.
  await sleep(BUBBLE_ARRIVAL_MS - 500);
  assert.deepStrictEqual(arrivingBubbles(win), [true, true, true]);
  await sleep(600);
  assert.deepStrictEqual(arrivingBubbles(win), [false, false, false]);
  win.close();
  console.log('  ok - a bubble that arrives live is marked for a while, a replayed one never');
}

async function main() {
  testTheBodySaysWhileTheChatOnScreenRuns();
  testAToolCallWearsItsToolsName();
  await testAResultThatArrivesLiveIsMarkedForAWhile();
  await testABubbleThatArrivesLiveIsMarkedForAWhile();
  console.log('auroraContract: all tests passed');
}

main().catch(err => {
  console.error(err);
  process.exit(1);
});
