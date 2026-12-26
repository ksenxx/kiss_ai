// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

'use strict';

const assert = require('assert');
const {
  makePage,
  send,
  stubRaf,
  clickTab,
  rowText: headerText,
} = require('./simplify2_harness');

function testParentHeaderTracksLiveAggregateUsage() {
  const {win} = makePage({beforeScripts: stubRaf});
  const api = win._testApi;
  assert.ok(api, '_testApi must be exposed by main.js');
  const parentTab = api.getActiveTabId();

  // Every copy of a task's counters the daemon sends names the tab it
  // is for; a tab that owns no task takes none addressed by task id
  // alone (A32-1).
  send(win, {
    type: 'usage_info',
    text: 'Steps: 2/100, Tokens: 1,000/400,000, Budget: $0.1000/$10.00, ',
    total_tokens: 1000,
    cost: '$0.1000',
    total_steps: 2,
    taskId: 'parent-task',
    tabId: parentTab,
  });
  assert.strictEqual(headerText(win, 'status-tokens'), 'Tokens: 1.00K');
  assert.strictEqual(headerText(win, 'status-budget'), 'Cost: $0.10');
  assert.strictEqual(headerText(win, 'status-steps'), 'Steps: 2');

  api.createNewTab();
  const subTab = api.getActiveTabId();
  assert.ok(subTab !== parentTab);
  clickTab(win, parentTab);

  send(win, {
    type: 'usage_info',
    text: 'Steps: 5/100, Tokens: 30,000/400,000, Budget: $0.3000/$5.00, ',
    total_tokens: 30000,
    cost: '$0.3000',
    total_steps: 5,
    taskId: 'sub-task',
    tabId: subTab,
  });
  assert.strictEqual(
    headerText(win, 'status-budget'),
    'Cost: $0.10',
    'a sub-agent usage_info must never clobber the parent header',
  );

  send(win, {
    type: 'usage_info',
    text: 'Tokens: 31,000, Budget: $0.4000 (live, incl. parallel sub-agents), ',
    total_tokens: 31000,
    cost: '$0.4000',
    total_steps: 7,
    taskId: 'parent-task',
    tabId: parentTab,
  });
  assert.strictEqual(headerText(win, 'status-tokens'), 'Tokens: 31.0K');
  assert.strictEqual(
    headerText(win, 'status-budget'),
    'Cost: $0.40',
    'the parent header must reflect agent + all sub-agents cost',
  );
  assert.strictEqual(headerText(win, 'status-steps'), 'Steps: 7');

  clickTab(win, subTab);
  assert.strictEqual(headerText(win, 'status-tokens'), 'Tokens: 30.0K');
  assert.strictEqual(headerText(win, 'status-budget'), 'Cost: $0.30');
  assert.strictEqual(headerText(win, 'status-steps'), 'Steps: 5');
  clickTab(win, parentTab);
  assert.strictEqual(headerText(win, 'status-tokens'), 'Tokens: 31.0K');
  assert.strictEqual(headerText(win, 'status-budget'), 'Cost: $0.40');
  assert.strictEqual(headerText(win, 'status-steps'), 'Steps: 7');

  win.close();
  console.log('  ok - parent header tracks live aggregate (agent + subs)');
}

function testMisroutedParentUsageForOtherTaskDropped() {
  const {win} = makePage({beforeScripts: stubRaf});
  send(win, {type: 'task_events', task: '', events: [], task_id: 'task-A'});
  send(win, {
    type: 'usage_info',
    text: '',
    total_tokens: 111,
    cost: '$0.1110',
    total_steps: 1,
    taskId: 'task-A',
  });
  assert.strictEqual(headerText(win, 'status-budget'), 'Cost: $0.11');
  send(win, {
    type: 'usage_info',
    text: '',
    total_tokens: 999,
    cost: '$9.9990',
    total_steps: 9,
    taskId: 'task-B',
  });
  assert.strictEqual(
    headerText(win, 'status-budget'),
    'Cost: $0.11',
    "another task's usage_info must not update this tab's header",
  );
  win.close();
  console.log('  ok - misrouted usage_info for another task is dropped');
}

/** The texts of the Result panels on screen. */
function resultPanelTexts(win) {
  return Array.from(win.document.querySelectorAll('.ev.rc')).map(
    panel => panel.textContent,
  );
}

// A sub-agent's `result` that reaches the parent tab's stream (addressed
// to the parent tab, stamped with the sub-agent's task id) paints no
// Result panel there; the parent's own result does.
function testMisroutedSubagentResultPaintsNoPanel() {
  const {win} = makePage({beforeScripts: stubRaf});
  const tabId = win._testApi.getActiveTabId();
  send(win, {
    type: 'task_events',
    task: 'parent task',
    events: [],
    task_id: 9001,
    tabId,
  });
  const result = (taskId, summary, cost) => ({
    type: 'result',
    text: `success: true\nsummary: ${summary}`,
    summary,
    success: true,
    total_tokens: 1000,
    cost,
    step_count: 1,
    taskId,
    tabId,
  });
  send(win, result('9002', 'SUB-RESULT-LEAK', '$0.0497'));
  assert.deepStrictEqual(resultPanelTexts(win), []);
  send(win, result('9001', 'PARENT-RESULT', '$0.2148'));
  const texts = resultPanelTexts(win);
  assert.strictEqual(texts.length, 1, texts.join(' | '));
  assert.ok(texts[0].includes('PARENT-RESULT'), texts[0]);
  assert.strictEqual(headerText(win, 'status-budget'), 'Cost: $0.21');
  win.close();
  console.log('  ok - a misrouted sub-agent result paints no panel');
}

// The number formats themselves (text fallback, `N/A` cost, result
// events) are metricFormatting.testHeaderCostTwoDecimalsOnAllPaths; this
// pins what a frame WITHOUT a field leaves on the header.
function testMissingFieldsKeepThePreviousNumbers() {
  const {win} = makePage({beforeScripts: stubRaf});
  const tabId = win._testApi.getActiveTabId();
  send(win, {
    type: 'usage_info',
    text: 'Steps: 3/100, Tokens: 1,234/400,000, Budget: $0.5000/$10.00, ',
    taskId: 'parent-task',
    tabId,
  });
  assert.strictEqual(headerText(win, 'status-steps'), 'Steps: 3');

  send(win, {
    type: 'usage_info',
    text: 'no metrics here',
    taskId: 'parent-task',
    tabId,
  });
  assert.strictEqual(headerText(win, 'status-tokens'), 'Tokens: 1.23K');
  assert.strictEqual(headerText(win, 'status-budget'), 'Cost: $0.50');
  assert.strictEqual(headerText(win, 'status-steps'), 'Steps: 3');

  send(win, {
    type: 'usage_info',
    text: '',
    total_tokens: 2500,
    cost: '$0.6000',
    taskId: 'parent-task',
    tabId,
  });
  assert.strictEqual(headerText(win, 'status-steps'), 'Steps: 3');
  assert.strictEqual(headerText(win, 'status-budget'), 'Cost: $0.60');

  // A result that ran nothing keeps the numbers already on the header.
  send(win, {
    type: 'result',
    text: 'success: true\nsummary: noop',
    summary: 'noop',
    success: true,
    total_tokens: 0,
    cost: 'N/A',
    step_count: 0,
    taskId: 'parent-task',
    tabId,
  });
  assert.strictEqual(headerText(win, 'status-tokens'), 'Tokens: 2.50K');
  assert.strictEqual(headerText(win, 'status-budget'), 'Cost: $0.60');
  assert.strictEqual(headerText(win, 'status-steps'), 'Steps: 3');

  win.close();
  console.log('  ok - frames without a field keep the previous header numbers');
}

function runTests() {
  testParentHeaderTracksLiveAggregateUsage();
  testMisroutedParentUsageForOtherTaskDropped();
  testMisroutedSubagentResultPaintsNoPanel();
  testMissingFieldsKeepThePreviousNumbers();
  console.log('liveParentCostHeader.test.js: all tests passed');
}

runTests();
