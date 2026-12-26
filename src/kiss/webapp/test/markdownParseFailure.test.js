// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
'use strict';

// End-to-end jsdom tests: Markdown that marked cannot parse (thousands
// of nested quotes overflow its stack) is shown as plain text by every
// renderer -- the streamed answer, the prompt panel, the result card --
// instead of throwing out of the message handler and losing the event.
// A hidden tab's render or a neighbour's replay that throws all the same
// gives the visible tab its status row back.
// Runs with: node test/markdownParseFailure.test.js

const assert = require('assert');
const {makePage, send} = require('./simplify2_harness');

const DEEP = '>'.repeat(5000) + ' deep quote';
const TS = Date.now();

function boot() {
  const {win} = makePage({extraScripts: ['marked.min.js']});
  const tabId = win._testApi.getActiveTabId();
  send(win, {type: 'daemonStatus', connected: true});
  win._testApi.hideWelcome();
  send(win, {type: 'status', running: true, tabId, startTs: TS});
  return {win, tabId};
}

/** Send *ev* to the page; a handler that throws fails the test. */
function deliver(win, ev) {
  const errors = [];
  win.addEventListener('error', e => errors.push(e.error || e.message));
  send(win, ev);
  assert.deepStrictEqual(errors, [], ev.type + ': the handler throws');
}

function testUnparsableTextIsShownAsText() {
  const {win, tabId} = boot();
  const doc = win.document;
  assert.throws(() => win.eval('marked').parse(DEEP), /call stack/);

  deliver(win, {type: 'prompt', text: DEEP, tabId, ts: TS});
  const prompt = doc.querySelector('#output .prompt');
  assert.ok(prompt, 'the prompt panel is appended');
  assert.ok(prompt.textContent.includes('deep quote'), 'as plain text');

  deliver(win, {type: 'text_delta', text: DEEP, tabId, ts: TS});
  deliver(win, {type: 'text_end', tabId, ts: TS});
  const txt = doc.querySelector('#output .txt');
  assert.ok(txt.textContent.includes('deep quote'), 'the answer is kept');
  assert.ok(!txt.classList.contains('md-body'), 'and not rendered');

  deliver(win, {type: 'result', summary: DEEP, success: true, tabId, ts: TS});
  const card = doc.querySelector('#output .rc');
  assert.ok(card, 'the result card is appended');
  assert.ok(card.textContent.includes('deep quote'), 'with its summary');
  win.close();
  console.log('  ok - text marked cannot parse is shown as plain text');
}

/** Send *ev* to the page and return the errors its handler threw. */
function deliverThrowing(win, ev) {
  const errors = [];
  const onError = e => {
    errors.push(e.error || e.message);
    e.preventDefault();
  };
  win.addEventListener('error', onError);
  send(win, ev);
  win.removeEventListener('error', onError);
  return errors;
}

// A hidden tab's event and a neighbour's replay render with the
// window's one status row lent to them; one that throws (a malformed
// Edit call whose strings are numbers, which the line diff cannot
// split; a delta's text is drawn in a later frame) must still give the
// row back.
function testThrowingRenderGivesTheStatusRowBack() {
  const {win, tabId} = boot();
  const row = () => win.document.getElementById('status-tokens').textContent;
  send(win, {type: 'task_events', tabId, task_id: '42', task: 'Old', events: []});
  send(win, {
    type: 'usage_info',
    total_tokens: 1234,
    cost: '$1.0000',
    total_steps: 3,
    tabId,
    ts: TS,
  });
  const before = row();
  assert.ok(before.startsWith('Tokens:'), 'setup: the live row is painted');
  win._testApi.createNewTab();
  const hidden = win._testApi.getActiveTabId();
  win._testApi.switchToTab(tabId);
  const bad = {type: 'tool_call', name: 'Edit', path: 7, old_string: 7, new_string: 7, ts: TS};
  let errors = deliverThrowing(win, Object.assign({tabId: hidden}, bad));
  assert.strictEqual(errors.length, 1, 'the hidden tab render threw');
  assert.strictEqual(row(), before, 'the visible tab keeps its numbers');

  errors = deliverThrowing(win, {
    type: 'adjacent_task_events',
    tabId,
    direction: 'prev',
    adjacent_to: '42',
    task: 'Older',
    task_id: '41',
    events: [bad],
  });
  assert.strictEqual(errors.length, 1, 'the neighbour replay threw');
  assert.strictEqual(row(), before, 'and the row is given back');
  win.close();
  console.log('  ok - a render that throws gives the status row back');
}

testUnparsableTextIsShownAsText();
testThrowingRenderGivesTheStatusRowBack();
console.log('markdownParseFailure: all passed');
