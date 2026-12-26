// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// JSDOM end-to-end tests for the transcript panels of a running task
// on the desktop remote page (media/main.js, main.css,
// remote-codex.css): a tool-call panel (a fan-out's too) starts folded
// and is active (panel.panel-active, main.css pulses its header text)
// until its tool_result, the Thoughts panel while the model thinks and
// writes, a Question panel starts open, and the end of the task or the
// replay of a finished one leaves nothing pulsing.  The panes those
// panels stand beside are covered by paneLayout.test.js.

'use strict';

const assert = require('assert');
const fs = require('fs');
const path = require('path');
const {
  makePage: makeHarnessPage,
  send,
  click,
  byId,
  stubDesktop,
  loadMainCss,
  MEDIA,
} = require('./simplify2_harness');
const {installTokenisedCss, cssRule} = require('./designTokens');

// Every page made; the runner closes them as each test ends.
const windows = [];
const {test, report} = require('./ui_antipattern_harness').makeRunner({windows});

/** A fresh desktop remote page. */
function makePage() {
  const {win} = makeHarnessPage({
    bodyClass: 'remote-chat',
    beforeScripts: win => stubDesktop(win, true),
  });
  windows.push(win);
  return {win};
}

/**
 * The computed `animation` of the header of an active Thoughts panel
 * and of the name on an active tool call's line (the first part of the
 * line the sheen passes over), both rendered by the page on *win*.
 */
function activeHeaderAnimations(win) {
  const tab = win._testApi.getActiveTabId();
  const out = byId(win, 'output');
  send(win, {type: 'status', running: true, tabId: tab, startTs: 1000});
  send(win, {type: 'thinking_start', tabId: tab, ts: 1000});
  send(win, {type: 'thinking_delta', text: 'hmm', tabId: tab});
  const thoughts = out.querySelector('.llm-panel.panel-active > .llm-panel-hdr');
  assert.ok(thoughts, 'the Thoughts panel is active while the model thinks');
  const animations = [win.getComputedStyle(thoughts).animation];
  send(win, {type: 'thinking_end', tabId: tab});
  send(win, {type: 'tool_call', name: 'Bash', command: 'sleep 1', tabId: tab, ts: 1000});
  const call = out.querySelector('.tc.panel-active > .tc-h > .tc-h-name');
  assert.ok(call, 'the call is active until its result');
  animations.push(win.getComputedStyle(call).animation);
  return animations;
}

/** Whether a stylesheet of *win* defines the keyframes *name*. */
function hasKeyframes(win, name) {
  return [...win.document.styleSheets].some(sheet =>
    [...sheet.cssRules].some(rule => rule.type === win.CSSRule.KEYFRAMES_RULE && rule.name === name),
  );
}

test('a tool-call panel starts folded and pulses until its result', () => {
  const {win} = makePage();
  const tab = win._testApi.getActiveTabId();
  send(win, {type: 'status', running: true, tabId: tab, startTs: 1000});
  send(win, {
    type: 'tool_call',
    name: 'Bash',
    command: 'ls -la',
    description: 'list files',
    tabId: tab,
    ts: 1000,
  });
  const O = byId(win, 'output');
  const tc = O.querySelector('.ev.tc');
  assert.ok(tc.classList.contains('collapsed'), 'folded at birth');
  assert.ok(tc.classList.contains('panel-active'), 'active until the result');
  const hdr = tc.querySelector(':scope > .tc-h');
  const name = hdr.querySelector('.tc-h-name');
  const prev = hdr.querySelector('.collapse-preview');
  assert.strictEqual(name.textContent, 'Bash');
  assert.strictEqual(name.children.length, 0, 'the name is plain text');
  assert.strictEqual(prev.textContent, 'list files', 'the folded preview');
  assert.strictEqual(prev.children.length, 0, 'the preview is plain text');
  assert.strictEqual(hdr.getAttribute('aria-expanded'), 'false');
  // The user may unfold it; the preview empties, the header keeps pulsing.
  click(win, hdr);
  assert.ok(!tc.classList.contains('collapsed'));
  assert.strictEqual(prev.textContent, '');
  assert.ok(tc.classList.contains('panel-active'));
  click(win, hdr);
  assert.strictEqual(prev.textContent, 'list files');

  send(win, {
    type: 'tool_result',
    name: 'Bash',
    content: 'ok',
    tabId: tab,
    ts: 2000,
  });
  assert.ok(
    !tc.classList.contains('panel-active'),
    'the result ends the pulse',
  );
  assert.strictEqual(name.textContent, 'Bash');
  assert.strictEqual(prev.textContent, 'list files');
});

test('the Thoughts panel pulses while the model thinks and writes', () => {
  const {win} = makePage();
  const tab = win._testApi.getActiveTabId();
  send(win, {type: 'status', running: true, tabId: tab, startTs: 1000});
  send(win, {type: 'thinking_start', tabId: tab, ts: 1000});
  send(win, {type: 'thinking_delta', text: 'hmm', tabId: tab});
  const panel = byId(win, 'output').querySelector('.llm-panel');
  assert.ok(
    panel.classList.contains('panel-active'),
    'active from the first token',
  );
  assert.ok(
    panel.querySelector(':scope > .llm-panel-hdr'),
    'the pulsing header',
  );
  send(win, {type: 'thinking_end', tabId: tab});
  send(win, {type: 'text_delta', text: 'Done.', tabId: tab});
  send(win, {type: 'text_end', tabId: tab, ts: 1500});
  send(win, {
    type: 'tool_call',
    name: 'Bash',
    command: 'ls',
    tabId: tab,
    ts: 2000,
  });
  assert.ok(
    !panel.classList.contains('panel-active'),
    'the next event ends it',
  );
});

test('a Question panel starts open, a fan-out panel folded; the task end stops every pulse', () => {
  const {win} = makePage();
  const tab = win._testApi.getActiveTabId();
  send(win, {type: 'status', running: true, tabId: tab, startTs: 1000});
  send(win, {
    type: 'tool_call',
    name: 'ask_user_question',
    question: 'Proceed?',
    tabId: tab,
    ts: 1000,
  });
  send(win, {
    type: 'tool_result',
    name: 'ask_user_question',
    content: 'yes',
    tabId: tab,
    ts: 1100,
  });
  send(win, {
    type: 'tool_call',
    name: 'run_parallel',
    tasks: ['one', 'two'],
    tabId: tab,
    ts: 1200,
  });
  const O = byId(win, 'output');
  const q = O.querySelector('.tc-question');
  const rp = O.querySelector('.tc-run-parallel');
  assert.ok(
    q && !q.classList.contains('collapsed'),
    'a Question is read, not folded',
  );
  assert.ok(
    rp && rp.classList.contains('collapsed'),
    'a fan-out is folded like every tool call',
  );
  assert.ok(rp.classList.contains('panel-active'));
  assert.ok(
    !q.classList.contains('panel-active'),
    'the answered Question is done',
  );
  // The task stops without a tool_result (or task_done) for the
  // fan-out: the bare status flip ends the pulse.
  send(win, {type: 'status', running: false, tabId: tab});
  assert.strictEqual(O.querySelectorAll('.panel-active').length, 0);
  // Not sealed, though: a refused submit on a busy tab sends the same
  // status while the task runs on, so a late tool_result still times it.
  assert.ok(!rp.dataset.timeDone, 'paused, not sealed');
  send(win, {
    type: 'tool_result',
    name: 'run_parallel',
    content: 'ok',
    tabId: tab,
    ts: 9000,
  });
  assert.strictEqual(rp.dataset.timeDone, '1', 'the result seals it');
  assert.ok(rp.querySelector('.panel-elapsed'), 'with its duration');
});

test('a copied running panel reads the tool name as one word', () => {
  const {win} = makePage();
  const tab = win._testApi.getActiveTabId();
  send(win, {type: 'status', running: true, tabId: tab, startTs: 1000});
  send(win, {
    type: 'tool_call',
    name: 'Bash',
    command: 'ls',
    tabId: tab,
    ts: 1000,
  });
  const tc = byId(win, 'output').querySelector('.ev.tc');
  assert.ok(win.PanelCopy, 'panelCopy.js loaded');
  const copied = win.PanelCopy.getRawText(tc.querySelector(':scope > .tc-h'));
  assert.strictEqual(copied.split('\n')[0], 'Bash', 'copied as a word');
});

test('replaying a finished task leaves no header pulsing', () => {
  const {win} = makePage();
  const tab = win._testApi.getActiveTabId();
  send(win, {type: 'status', running: false, tabId: tab});
  // A call that never got its result (the task was stopped); replay
  // skips the terminal event that would have closed it.
  send(win, {
    type: 'task_events',
    tabId: tab,
    task: 'the task',
    events: [
      {type: 'tool_call', name: 'Bash', command: 'sleep 99', ts: 1000},
      {type: 'task_stopped', ts: 2000},
    ],
  });
  const O = byId(win, 'output');
  assert.ok(O.querySelector('.tc'), 'the call replayed');
  assert.strictEqual(O.querySelectorAll('.panel-active').length, 0);
});

function computedOf(win, id) {
  return win.getComputedStyle(byId(win, id));
}

test('the stylesheets carry the pulse and the machine strip', () => {
  // Everything is read as computed style on the live page.  jsdom never
  // matches a width media feature, so remote-codex.css's desktop block
  // (`@media (width >= 900px)`) is installed as `@media screen`.
  const {win} = makePage();
  loadMainCss(win);
  installTokenisedCss(win, 'remote-codex.css', {
    applyMedia: /\(width >= 900px\)/,
  });
  const body = win.document.body;
  assert.ok(body.classList.contains('remote-desktop'));
  // The strip along the top of the window ("machine > directory"):
  // a breadcrumb in the middle of the window, in the body colour at the
  // medium weight, on the first row of the panes' grid.
  const strip = computedOf(win, 'top-strip');
  assert.strictEqual(strip.justifyContent, 'center');
  assert.strictEqual(strip.fontWeight, '500');
  assert.strictEqual(strip.color, 'var(--fg)');
  assert.strictEqual(strip.gridArea, 'top');
  // The pulse: a sheen passes over an active panel's header line, tool
  // call and Thoughts alike (the parts of a tool call's line dip one
  // after the other, its name first).
  for (const animation of activeHeaderAnimations(win)) {
    assert.ok(/^line-sheen\b/.test(animation), 'the header pulses: ' + animation);
  }
  assert.ok(hasKeyframes(win, 'line-sheen'), 'the sheen it names is defined');
  // The machine drop-down is gone while empty: its span takes no room
  // (the select in it is never shown; the button beside it is what a
  // known name is read on).
  assert.strictEqual(byId(win, 'chat-machine').options.length, 0);
  assert.strictEqual(computedOf(win, 'chat-machine-wrap').display, 'none');
  send(win, {type: 'configData', config: {}, machine: 'laptop'});
  assert.strictEqual(byId(win, 'chat-machine').options.length, 1);
  assert.strictEqual(computedOf(win, 'chat-machine-wrap').display, 'flex');
  assert.strictEqual(computedOf(win, 'chat-machine').display, 'none');
});

test('the pulse holds still under prefers-reduced-motion', () => {
  // The rule that stills the sheen also stills the node on the rail, a
  // pseudo-element, and jsdom applies no rule whose selector list names
  // one: that rule is read from the text, for the line of a tool call
  // and for the Thoughts header.  That nothing moves in a browser is
  // shown by src/kiss/tests/webapp/test_reduced_motion.py.
  const main = fs.readFileSync(path.join(MEDIA, 'main.css'), 'utf8');
  for (const selector of [
    '.panel-active > .tc-h > :is(.tc-h-name, .collapse-preview, .tc-summary-hint, .tc-question-hint)',
    '.panel-active > .llm-panel-hdr',
  ]) {
    assert.ok(/animation:\s*none/.test(cssRule(main, selector)), selector);
  }
});

report('panelPulse');
