// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// End-to-end (jsdom) test for anti-pattern A7 (audit-main-2 M4) in
// media/main.js: while the user has scrolled up (scroll lock) and new
// output arrives below, a "New output ↓" button appears; it jumps to the
// bottom and releases the lock, and it hides once the user scrolls to
// the bottom themselves.  It reads "New input ↓" when the newest
// arrival is what a user entered: a message typed into the running
// task or its new text, the task's prompt, the answer to a question
// of the agent.  What brings nothing new (a message the agent read,
// the frame that shows a chunk of text that came before) leaves the
// button its name.
// jsdom has no layout, so the transcript's scroll geometry is given
// fixed values here.  Fails on the old code.
'use strict';

const assert = require('assert');
const h = require('./ui_antipattern_harness');
const {queueRaf} = require('./simplify2_harness');

const {test, report} = h.makeRunner();

/** Give #output a 1000 px tall content in a 200 px viewport; the test
 *  grows the content through the returned `sh`. */
function giveScrollGeometry(out) {
  const geo = {sh: 1000};
  Object.defineProperty(out, 'scrollHeight', {
    get: () => geo.sh,
    configurable: true,
  });
  Object.defineProperty(out, 'clientHeight', {value: 200, configurable: true});
  let top = 0;
  Object.defineProperty(out, 'scrollTop', {
    get: () => top,
    set: v => {
      top = v;
    },
    configurable: true,
  });
  return geo;
}

function userScrollTo(win, out, top) {
  out.scrollTop = top;
  out.dispatchEvent(new win.Event('scroll'));
}

function newOutput(win, tabId, text) {
  h.send(win, {type: 'result', summary: text, success: true, tabId});
}

async function main() {
  await test('"New output ↓" appears under the lock, jumps to the bottom, hides at the bottom', () => {
    const {win} = h.makePage();
    const tabId = win._testApi.getActiveTabId();
    const out = h.byId(win, 'output');
    const geo = giveScrollGeometry(out);
    const btn = out.nextElementSibling;
    assert.ok(
      btn && btn.classList.contains('new-output-btn'),
      'the button sits right after the transcript, outside its scroller',
    );
    assert.strictEqual(btn.textContent, 'New output ↓');
    assert.ok(btn.hidden, 'hidden while nothing is pending');

    // The user scrolls up to read; output keeps arriving below.
    userScrollTo(win, out, 100);
    newOutput(win, tabId, '<p>more</p>');
    assert.ok(
      !btn.hidden,
      'the button appears when an auto-scroll is suppressed',
    );
    assert.strictEqual(out.scrollTop, 100, 'the lock still holds the view');

    h.click(win, btn);
    assert.strictEqual(out.scrollTop, 800, 'the click jumps to the bottom');
    assert.ok(btn.hidden, 'and hides the button');
    // The content grows: only a view that follows it ends up lower.
    geo.sh = 1200;
    newOutput(win, tabId, '<p>even more</p>');
    assert.strictEqual(out.scrollTop, 1000, 'auto-scroll follows again');
    assert.ok(btn.hidden);

    // Scroll up again, then back down by hand: the button goes away.
    userScrollTo(win, out, 300);
    newOutput(win, tabId, '<p>later</p>');
    assert.ok(!btn.hidden);
    userScrollTo(win, out, 1000);
    assert.ok(btn.hidden, 'reaching the bottom hides it');
    win.close();
  });

  await test('the button reads "New input ↓" when the newest arrival is what a user entered', () => {
    const {win} = h.makePage();
    const tabId = win._testApi.getActiveTabId();
    const out = h.byId(win, 'output');
    giveScrollGeometry(out);
    const btn = out.nextElementSibling;
    const typed = {type: 'prompt', steer: true, queued: true, tabId};
    const label = () => (btn.hidden ? '' : btn.textContent);

    // A message typed into the running task while its reader is higher up.
    userScrollTo(win, out, 100);
    h.send(win, {...typed, text: 'and mind the tests', promptIds: ['p-1']});
    assert.strictEqual(label(), 'New input ↓');
    assert.strictEqual(out.scrollTop, 100, 'the lock still holds the view');
    // The newest kind wins: the agent's output, streamed or not, then a
    // second message.
    newOutput(win, tabId, '<p>more</p>');
    assert.strictEqual(label(), 'New output ↓');
    h.send(win, {...typed, text: 'and the docs', promptIds: ['p-2']});
    assert.strictEqual(label(), 'New input ↓');
    h.send(win, {type: 'text_delta', text: 'On it.', tabId});
    assert.strictEqual(label(), 'New output ↓');
    // The click does what it did, whatever the button reads.
    h.send(win, {...typed, text: 'thanks', promptIds: ['p-3']});
    assert.strictEqual(label(), 'New input ↓');
    h.click(win, btn);
    assert.deepStrictEqual([out.scrollTop, btn.hidden], [800, true]);

    // The task's prompt as the agent got it, and the answer to a question
    // of the agent, are a user's too; the question itself and the system
    // prompt are not.
    userScrollTo(win, out, 100);
    h.send(win, {type: 'system_prompt', text: 'You are an agent.', tabId});
    assert.strictEqual(label(), 'New output ↓');
    h.send(win, {type: 'prompt', text: 'Sort the files.', tabId});
    assert.strictEqual(label(), 'New input ↓');
    const ask = {name: 'ask_user_question', extras: {question: 'By date?'}};
    h.send(win, {type: 'tool_call', ...ask, tabId});
    assert.strictEqual(label(), 'New output ↓');
    h.send(win, {type: 'tool_result', content: 'yes', tabId});
    assert.strictEqual(label(), 'New input ↓');
    assert.strictEqual(
      out.querySelector('.tc-question-answer .task-panel-text').textContent,
      'yes',
    );
    // A result that is no answer is the agent's output.
    h.send(win, {type: 'tool_call', name: 'Bash', extras: {command: 'ls'}, tabId});
    h.send(win, {type: 'tool_result', content: 'a.txt', tabId});
    assert.strictEqual(label(), 'New output ↓');

    // A message the agent read brought nothing new: the button keeps
    // its name, whichever it is.  The new text of one that waits is a
    // user's.
    const about = ids => ({steer: true, promptIds: ids, tabId});
    h.send(win, {type: 'steer_settled', ...about(['p-1'])});
    assert.strictEqual(label(), 'New output ↓');
    h.send(win, {type: 'steer_edited', text: 'and all the docs', ...about(['p-2'])});
    assert.strictEqual(label(), 'New input ↓');
    h.send(win, {type: 'steer_settled', ...about(['p-2'])});
    assert.strictEqual(label(), 'New input ↓');
    // A chunk of the agent's text shows a frame after it came.  A
    // message typed in between is the newer arrival, and stays so when
    // the frame comes; the chunk after it is the newest again.
    const frames = queueRaf(win);
    h.send(win, {type: 'text_delta', text: 'On it. ', tabId});
    h.send(win, {type: 'text_delta', text: 'Reading. ', tabId});
    h.send(win, {...typed, text: 'one more thing', promptIds: ['p-4']});
    assert.strictEqual(label(), 'New input ↓');
    frames.run();
    assert.strictEqual(label(), 'New input ↓');
    h.send(win, {type: 'text_delta', text: 'Noted.', tabId});
    frames.run();
    assert.strictEqual(label(), 'New output ↓');
    // A message read while the button does not show brings it up, as
    // any event does, under its first name: nothing a user entered
    // came since the reader was at the end.
    h.send(win, {...typed, text: 'last thing', promptIds: ['p-5']});
    assert.strictEqual(label(), 'New input ↓');
    h.click(win, btn);
    userScrollTo(win, out, 100);
    assert.strictEqual(label(), '');
    h.send(win, {type: 'steer_settled', ...about(['p-5'])});
    assert.strictEqual(label(), 'New output ↓');
    win.close();
  });

  report('ui_antipattern_scroll_lock');
}

main().catch(err => {
  console.error(err);
  process.exit(1);
});
