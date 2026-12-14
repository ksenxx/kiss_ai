// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

'use strict';

const assert = require('assert');
const {
  makePage: makeHarnessPage,
  send,
  loadMainCss,
  output,
  sendToolPanels,
  summaryPanels,
} = require('./simplify2_harness');

const HINT = '(click to expand)';

const DESC =
  'The agent read the panel-rendering code, wrote a failing test for ' +
  'the missing header affordance, and then implemented the hint span.';

function makePage() {
  return makeHarnessPage({sourceUrl: 'summaryhint-main.js'}).win;
}

function clickHeader(win, panel) {
  panel
    .querySelector(':scope > .tc-h')
    .dispatchEvent(
      new win.MouseEvent('click', {bubbles: true, cancelable: true}),
    );
}

function testHintRenderedNextToSummaryLabel() {
  const win = makePage();
  send(win, {type: 'prompt', text: 'go'});
  sendToolPanels(win, 2);
  send(win, {type: 'tool_call', name: 'summary', description: DESC});
  const p = summaryPanels(win)[0];
  assert.ok(p.classList.contains('collapsed'), 'panel auto-collapses');
  const hdr = p.querySelector(':scope > .tc-h');
  const hint = hdr.querySelector(':scope > .tc-summary-hint');
  assert.ok(
    hint,
    'the header must contain a .tc-summary-hint span next to the label',
  );
  assert.strictEqual(
    (hint.textContent || '').trim(),
    HINT,
    'the hint must read exactly "(click to expand)"',
  );
  const flat = (hdr.textContent || '').replace(/\s+/g, ' ');
  assert.ok(
    /summary \(click to expand\)/.test(flat),
    'header text must read "summary (click to expand)" — got: ' + flat,
  );
  win.close();
  console.log('  ok - header renders "summary (click to expand)"');
}

function testHintHiddenWhenExpandedRestoredOnRecollapse() {
  const win = makePage();
  loadMainCss(win);
  send(win, {type: 'prompt', text: 'go'});
  sendToolPanels(win, 3);
  send(win, {type: 'tool_call', name: 'summary', description: DESC});
  const p = summaryPanels(win)[0];
  const hint = p.querySelector(':scope > .tc-h > .tc-summary-hint');
  assert.ok(hint, 'hint span exists');
  assert.notStrictEqual(
    win.getComputedStyle(hint).getPropertyValue('display').trim(),
    'none',
    'the hint must be VISIBLE while the summary panel is collapsed',
  );
  clickHeader(win, p);
  assert.ok(!p.classList.contains('collapsed'), 'header click expands');
  assert.strictEqual(
    win.getComputedStyle(hint).getPropertyValue('display').trim(),
    'none',
    'the hint must HIDE once the panel is expanded (it would lie)',
  );
  clickHeader(win, p);
  assert.ok(p.classList.contains('collapsed'), 'second click re-collapses');
  assert.notStrictEqual(
    win.getComputedStyle(hint).getPropertyValue('display').trim(),
    'none',
    'the hint must come back when the panel re-collapses',
  );
  assert.strictEqual(
    p.querySelectorAll(':scope > .tc-h > .tc-summary-hint').length,
    1,
    'toggling must never duplicate the hint span',
  );
  win.close();
  console.log('  ok - hint hides on expand, returns on re-collapse');
}

function testNonSummaryToolPanelsHaveNoHint() {
  const win = makePage();
  send(win, {type: 'prompt', text: 'go'});
  sendToolPanels(win, 2);
  send(win, {
    type: 'tool_call',
    name: 'Bash',
    command: 'ls',
    description: 'list',
  });
  send(win, {type: 'tool_result', name: 'Bash', content: 'f0.txt'});
  assert.strictEqual(
    output(win).querySelectorAll('.tc-summary-hint').length,
    0,
    'no non-summary tool panel may carry the expand hint',
  );
  win.close();
  console.log('  ok - non-summary tool panels carry no hint');
}

function testReplayPathRendersHint() {
  const win = makePage();
  const events = [{type: 'prompt', text: 'replayed task'}];
  for (let i = 0; i < 3; i++) {
    events.push({type: 'tool_call', name: 'Read', path: '/tmp/r' + i});
    events.push({type: 'tool_result', name: 'Read', content: 'x' + i});
  }
  events.push({type: 'tool_call', name: 'summary', description: DESC});
  events.push({
    type: 'tool_result',
    name: 'summary',
    content: 'Summary recorded.',
  });
  events.push({type: 'result', text: 'done', summary: 'done', success: true});
  send(win, {
    type: 'task_events',
    task: 'replayed task',
    task_id: 7,
    events: events,
  });
  const p = summaryPanels(win)[0];
  assert.ok(p, 'summary panel replays');
  const hint = p.querySelector(':scope > .tc-h > .tc-summary-hint');
  assert.ok(hint, 'the replayed summary panel header must carry the hint');
  assert.strictEqual((hint.textContent || '').trim(), HINT);
  win.close();
  console.log('  ok - history replay (task_events) renders the hint');
}

function testEverySummaryPanelGetsItsOwnHint() {
  const win = makePage();
  send(win, {type: 'prompt', text: 'go'});
  sendToolPanels(win, 2);
  send(win, {type: 'tool_call', name: 'summary', description: 'first'});
  send(win, {
    type: 'tool_result',
    name: 'summary',
    content: 'Summary recorded.',
  });
  sendToolPanels(win, 2);
  send(win, {type: 'tool_call', name: 'summary', description: 'second'});
  const panels = summaryPanels(win);
  assert.strictEqual(panels.length, 2);
  for (const p of panels) {
    const hints = p.querySelectorAll(':scope > .tc-h > .tc-summary-hint');
    assert.strictEqual(
      hints.length,
      1,
      'each summary panel header carries exactly one hint',
    );
    assert.strictEqual((hints[0].textContent || '').trim(), HINT);
  }
  win.close();
  console.log('  ok - every summary panel gets exactly one hint');
}

function testHintExcludedFromCopyPayload() {
  const win = makePage();
  send(win, {type: 'prompt', text: 'go'});
  sendToolPanels(win, 1);
  send(win, {type: 'tool_call', name: 'summary', description: DESC});
  const p = summaryPanels(win)[0];
  const raw = win.PanelCopy.getRawText(p);
  assert.ok(
    raw.indexOf(HINT) === -1,
    'the Copy button payload must not contain the UI-only hint — got: ' + raw,
  );
  assert.ok(
    raw.indexOf(DESC) !== -1,
    'the Copy button payload must still contain the description',
  );
  win.close();
  console.log('  ok - hint never leaks into the Copy payload');
}

function testHintStyledDimmerThanLabel() {
  const win = makePage();
  loadMainCss(win);
  sendToolPanels(win, 1);
  send(win, {type: 'tool_call', name: 'summary', description: DESC});
  const p = summaryPanels(win)[0];
  const hdr = p.querySelector(':scope > .tc-h');
  const hint = hdr.querySelector(':scope > .tc-summary-hint');
  // The label is the tool's name; the hint stands where the argument
  // of a tool call does and reads as one (the header's own colour).
  const label = hdr.querySelector(':scope > .tc-h-name');
  const labelColor = win.getComputedStyle(label).getPropertyValue('color');
  const hdrColor = win.getComputedStyle(hdr).getPropertyValue('color');
  const hintColor = win.getComputedStyle(hint).getPropertyValue('color');
  assert.notStrictEqual(
    hintColor.trim(),
    labelColor.trim(),
    'the hint must not take the color of the header label',
  );
  assert.strictEqual(
    hintColor.trim(),
    hdrColor.trim(),
    'the hint reads as the argument after a tool name',
  );
  assert.strictEqual(
    win.getComputedStyle(hint).getPropertyValue('text-transform').trim(),
    'none',
    'the hint must not be uppercased by the header text-transform',
  );
  win.close();
  console.log('  ok - hint is styled distinctly from the header label');
}

const TESTS = [
  testHintRenderedNextToSummaryLabel,
  testHintHiddenWhenExpandedRestoredOnRecollapse,
  testNonSummaryToolPanelsHaveNoHint,
  testReplayPathRendersHint,
  testEverySummaryPanelGetsItsOwnHint,
  testHintExcludedFromCopyPayload,
  testHintStyledDimmerThanLabel,
];

try {
  for (const t of TESTS) t();
  console.log(`\n${TESTS.length} passed, 0 failed`);
  process.exit(0);
} catch (err) {
  console.error('FAIL:', err && err.stack ? err.stack : err);
  process.exit(1);
}
