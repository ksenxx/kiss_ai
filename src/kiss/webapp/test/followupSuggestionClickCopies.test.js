// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

'use strict';

// Clicking a "Suggested next" bar must copy the suggested prompt into
// the chat input box — on EVERY surface the bar is rendered on:
//
//  * the live stream (followup_suggestion event of the running task);
//  * the active tab's transcript replay (task_events) after a page
//    reload;
//  * a background tab's transcript replay after a reload, once the user
//    switches to that tab;
//  * an earlier task of the chat spliced in by overscrolling to the top
//    (adjacent_task_events -> replayDetachedTranscript).
//
// The reported bug: after a chat page reload, bars of earlier tasks
// (the adjacent-transcript surface) were rendered without a click
// handler, so clicking them silently did nothing.
//
// On each of those surfaces the bar is a button that says what a
// press does (a browser presses a button on Enter and on Space:
// test_chat_smoothness.py; the plain box of an exported page:
// usability.test.js).

const assert = require('assert');
const {makePage, send, click} = require('./simplify2_harness');

function inputBox(win) {
  return win.document.getElementById('task-input');
}

/** Click *bar*, a button, and assert the input box now holds *text*. */
function assertClickCopies(win, bar, text, surface) {
  assert.ok(bar, surface + ': the "Suggested next" bar must be rendered');
  assert.deepStrictEqual(
    [
      bar.tagName,
      bar.type,
      bar.getAttribute('aria-label'),
      bar.querySelector('.fu-text').textContent,
    ],
    ['BUTTON', 'button', 'Use the suggested next task: ' + text, text],
    surface + ': the bar must be a button that shows the suggested prompt',
  );
  inputBox(win).value = '';
  click(win, bar);
  assert.strictEqual(
    inputBox(win).value,
    text,
    surface + ': clicking the bar must copy the prompt into the input box',
  );
}

function testLiveFollowupClickCopies() {
  const {win, posted} = makePage();
  const tabId = posted.find(m => m.type === 'ready').tabId;
  win._testApi.hideWelcome();
  send(win, {type: 'followup_suggestion', text: 'live next step', tabId});
  const bars = win.document.querySelectorAll('#output .followup-bar');
  assert.strictEqual(
    bars.length,
    1,
    'live stream: exactly one bar on the active tab (not parked and ' +
      'painted both)',
  );
  assertClickCopies(win, bars[0], 'live next step', 'live stream');
  win.close();
  console.log('PASS live followup bar click copies to input');
}

function testActiveTabReplayFollowupClickCopies() {
  const {win, posted} = makePage();
  const tabId = posted.find(m => m.type === 'ready').tabId;
  win._testApi.hideWelcome();
  // A page reload replays the newest task through task_events.
  send(win, {
    type: 'task_events',
    tabId,
    chat_id: 'chat-1',
    task_id: '42',
    task: 'My reloaded task',
    events: [
      {type: 'system_output', text: 'did things\n'},
      {type: 'followup_suggestion', text: 'replayed next step'},
      {type: 'task_done'},
    ],
  });
  const bar = win.document.querySelector('#output .followup-bar');
  assertClickCopies(win, bar, 'replayed next step', 'active-tab replay');
  win.close();
  console.log('PASS active-tab replay followup bar click copies to input');
}

function testAdjacentTaskFollowupClickCopies() {
  const {win, posted} = makePage();
  const tabId = posted.find(m => m.type === 'ready').tabId;
  win._testApi.hideWelcome();
  // The reload scenario of the bug report: the newest task is replayed,
  // then the user scrolls up and an EARLIER task of the chat is spliced
  // in as a detached adjacent transcript.
  send(win, {
    type: 'task_events',
    tabId,
    chat_id: 'chat-1',
    task_id: '42',
    task: 'Newest task',
    events: [{type: 'system_output', text: 'newest output\n'}],
  });
  send(win, {
    type: 'adjacent_task_events',
    tabId,
    direction: 'prev',
    task: 'Older task',
    task_id: '41',
    events: [
      {type: 'system_output', text: 'older output\n'},
      {type: 'followup_suggestion', text: 'older suggested step'},
      {type: 'task_done'},
    ],
  });
  const cont = win.document.querySelector(
    '#output .adjacent-task[data-task-id="41"]',
  );
  assert.ok(cont, 'the earlier task must be spliced into the chat');
  const bar = cont.querySelector('.followup-bar');
  assertClickCopies(
    win,
    bar,
    'older suggested step',
    'adjacent transcript (earlier task after reload)',
  );
  win.close();
  console.log('PASS adjacent-task followup bar click copies to input');
}

function testBackgroundTabReplayFollowupClickCopies() {
  const {win, posted} = makePage();
  const firstTabId = posted.find(m => m.type === 'ready').tabId;
  win._testApi.hideWelcome();
  win._testApi.endLaunch();
  // Open a second tab; the first becomes a background tab whose
  // transcript then arrives (as after a reload of a multi-tab page).
  win._testApi.createNewTab();
  assert.notStrictEqual(win._testApi.getActiveTabId(), firstTabId);
  send(win, {
    type: 'task_events',
    tabId: firstTabId,
    chat_id: 'chat-1',
    task_id: '42',
    task: 'Background task',
    events: [
      {type: 'system_output', text: 'bg output\n'},
      {type: 'followup_suggestion', text: 'bg next step'},
      {type: 'task_done'},
    ],
  });
  // Switch back to the first chat, as a pick in the Chats panel would
  // (chats have no tab row of their own any more).
  assert.ok(
    win._testApi.openTabs().some(t => t.id === firstTabId),
    'the background chat must still be open',
  );
  win._testApi.switchToTab(firstTabId);
  assert.strictEqual(win._testApi.getActiveTabId(), firstTabId);
  const bar = win.document.querySelector('#output .followup-bar');
  assertClickCopies(win, bar, 'bg next step', 'background-tab replay');
  win.close();
  console.log('PASS background-tab replay followup bar click copies to input');
}

// A click inserts the suggestion at the caret of the input box and
// keeps the draft the box already holds: it used to replace the whole
// box.  A space separates the suggestion from text it would touch, a
// selection is kept (the suggestion goes in after it), and the caret
// ends after the inserted text with the box focused.
function testFollowupClickInsertsIntoDraft() {
  const {win, posted} = makePage();
  const tabId = posted.find(m => m.type === 'ready').tabId;
  win._testApi.hideWelcome();
  send(win, {type: 'followup_suggestion', text: 'run the tests', tabId});
  const bar = win.document.querySelector('#output .followup-bar');
  const box = inputBox(win);

  // Caret at the end of a draft: appended after a space.
  box.value = 'First fix the lint errors, then';
  box.setSelectionRange(box.value.length, box.value.length);
  click(win, bar);
  assert.strictEqual(box.value, 'First fix the lint errors, then run the tests');
  assert.strictEqual(box.selectionStart, box.value.length);
  assert.strictEqual(win.document.activeElement, box, 'the box is focused');

  // Caret inside the draft, between two words: a space on each side
  // that has none.
  box.value = 'Please now';
  box.setSelectionRange(6, 6);
  click(win, bar);
  assert.strictEqual(box.value, 'Please run the tests now');
  assert.strictEqual(box.selectionStart, 'Please run the tests'.length);
  assert.strictEqual(box.selectionEnd, box.selectionStart);

  // White space already on both sides: none is added.
  box.value = 'A\n\nB';
  box.setSelectionRange(2, 2);
  click(win, bar);
  assert.strictEqual(box.value, 'A\nrun the tests\nB');

  // A selection is not replaced: the suggestion follows it.
  box.value = 'keep this';
  box.setSelectionRange(0, 4);
  click(win, bar);
  assert.strictEqual(box.value, 'keep run the tests this');
  win.close();
  console.log('PASS followup bar click inserts at the caret, keeping the draft');
}

testLiveFollowupClickCopies();
testFollowupClickInsertsIntoDraft();
testActiveTabReplayFollowupClickCopies();
testAdjacentTaskFollowupClickCopies();
testBackgroundTabReplayFollowupClickCopies();
console.log('All tests passed');
