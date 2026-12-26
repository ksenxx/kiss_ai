// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

'use strict';

// The "System Prompt" and "Prompt" panels of a running task start
// collapsed: their header is all the transcript shows until the user
// unfolds one.  The first `summary` tool call of the run then folds
// them under the summary digest together with the step panels it
// recounts, so the transcript above the digest holds nothing but the
// task panel and the task's Task Info line, a line of the chat that
// is no event of the task: neither a summary nor the Trajectory panel
// of the finished task adopts it.  A later summary stops at the
// earlier one, as before (summaryToolCollapse.test.js).

const assert = require('assert');
const {
  makePage: buildPage,
  loadMainCss,
  send,
  readyTabId,
  output,
  // The running task without its prompt echo: the tests here send their
  // own prompts.
  openRunningTask,
  answerCheckPaths,
} = require('./simplify2_harness');
const {sendStep, topLevel} = require('./prompt_step_helpers');

function makePage(beforeScripts) {
  // Markdown rendering is loaded, as in the served page.
  const {win, posted} = buildPage({
    extraScripts: ['marked.min.js'],
    beforeScripts,
  });
  loadMainCss(win);
  return {win, posted};
}

/** What each of *els* is: its first two class names. */
function kinds(els) {
  return els.map(el => el.className.split(' ').slice(0, 2).join(' '));
}

function header(panel, cls) {
  return panel.querySelector(':scope > .' + cls + '-h');
}

function testPromptPanelsStartCollapsed() {
  const {win, posted} = makePage();
  openRunningTask(win, posted, 'Fold the prompts');
  send(win, {type: 'system_prompt', text: 'You are a careful assistant.'});
  send(win, {type: 'prompt', text: 'Fold the prompts'});
  const sys = output(win).querySelector('.ev.system-prompt');
  const pr = output(win).querySelector('.ev.prompt');
  assert.ok(sys && pr, 'both panels render');
  for (const [panel, cls] of [
    [sys, 'system-prompt'],
    [pr, 'prompt'],
  ]) {
    assert.ok(
      panel.classList.contains('collapsed'),
      'the ' + cls + ' panel starts collapsed while the task runs',
    );
    const hdr = header(panel, cls);
    assert.strictEqual(hdr.getAttribute('aria-expanded'), 'false');
    const body = panel.querySelector(':scope > .' + cls + '-body');
    assert.strictEqual(
      win.getComputedStyle(body).display,
      'none',
      'the collapsed ' + cls + ' body is hidden by the stylesheet',
    );
    const preview = hdr.querySelector('.collapse-preview');
    assert.ok(
      preview && preview.textContent.length > 0,
      'the folded header carries a one-line preview of the text',
    );
  }
  win.close();
  console.log('  ok - System Prompt and Prompt panels start collapsed');
}

function testEarlyPromptPanelsStartCollapsedAndStayCollapsedWhenReplaced() {
  const {win, posted} = makePage();
  openRunningTask(win, posted, 'Early prompts');
  send(win, {type: 'system_prompt', text: 'early system', early: true});
  send(win, {type: 'prompt', text: 'early prompt', early: true});
  let sys = output(win).querySelector('.ev.system-prompt');
  let pr = output(win).querySelector('.ev.prompt');
  assert.ok(sys.classList.contains('collapsed'), 'early system prompt folded');
  assert.ok(pr.classList.contains('collapsed'), 'early prompt folded');
  send(win, {type: 'system_prompt', text: 'authoritative system'});
  send(win, {type: 'prompt', text: 'authoritative prompt'});
  // The in-place replacement itself (one panel, the authoritative
  // text) is pinned by promptPanelEarlyReplace.test.js.
  sys = output(win).querySelector('.ev.system-prompt');
  pr = output(win).querySelector('.ev.prompt');
  assert.ok(
    sys.classList.contains('collapsed'),
    'replaced system prompt folded',
  );
  assert.ok(pr.classList.contains('collapsed'), 'replaced prompt folded');
  assert.strictEqual(
    header(pr, 'prompt').getAttribute('aria-expanded'),
    'false',
  );
  win.close();
  console.log('  ok - early placeholders and their replacements are collapsed');
}

function testUserUnfoldSurvivesEarlyReplace() {
  const {win, posted} = makePage();
  openRunningTask(win, posted, 'Unfold early');
  send(win, {type: 'prompt', text: 'early prompt', early: true});
  const pr = output(win).querySelector('.ev.prompt');
  header(pr, 'prompt').dispatchEvent(
    new win.MouseEvent('click', {bubbles: true, cancelable: true}),
  );
  assert.ok(!pr.classList.contains('collapsed'), 'the click unfolds it');
  send(win, {type: 'prompt', text: 'authoritative prompt'});
  assert.strictEqual(output(win).querySelector('.ev.prompt'), pr);
  assert.ok(
    !pr.classList.contains('collapsed'),
    'the authoritative text lands in the panel the user unfolded, still open',
  );
  assert.strictEqual(
    header(pr, 'prompt').getAttribute('aria-expanded'),
    'true',
  );
  win.close();
  console.log(
    '  ok - a prompt the user unfolded stays open when its text arrives',
  );
}

function testUserCanUnfoldAndRefold() {
  const {win, posted} = makePage();
  openRunningTask(win, posted, 'Toggle');
  send(win, {type: 'system_prompt', text: 'system text'});
  const sys = output(win).querySelector('.ev.system-prompt');
  const hdr = header(sys, 'system-prompt');
  hdr.dispatchEvent(
    new win.MouseEvent('click', {bubbles: true, cancelable: true}),
  );
  assert.ok(!sys.classList.contains('collapsed'), 'a click opens the panel');
  assert.ok(sys.classList.contains('user-pinned'), 'and pins it open');
  assert.strictEqual(hdr.getAttribute('aria-expanded'), 'true');
  const body = sys.querySelector(':scope > .system-prompt-body');
  assert.notStrictEqual(win.getComputedStyle(body).display, 'none');
  for (let i = 1; i <= 4; i++) sendStep(win, i);
  assert.ok(
    !sys.classList.contains('collapsed'),
    'the streaming sweep leaves a pinned panel open',
  );
  hdr.dispatchEvent(
    new win.MouseEvent('click', {bubbles: true, cancelable: true}),
  );
  assert.ok(
    sys.classList.contains('collapsed'),
    'a second click folds it again',
  );
  win.close();
  console.log('  ok - the user can unfold and refold a prompt panel');
}

function testFirstSummaryFoldsPromptsUnderIt() {
  const {win, posted} = makePage();
  openRunningTask(win, posted, 'Summarize');
  send(win, {type: 'system_prompt', text: 'system text'});
  send(win, {type: 'prompt', text: 'Summarize'});
  for (let i = 1; i <= 3; i++) sendStep(win, i);
  const sys = output(win).querySelector('.ev.system-prompt');
  const pr = output(win).querySelector('.ev.prompt');
  // The transcript opens with the task panel and the task's Task Info
  // line.  The panels the summary recounts: everything after those
  // two except the empty provisional Thoughts panel the next tool
  // call discards.
  const before = topLevel(win);
  assert.deepStrictEqual(
    kinds(before.slice(0, 2)),
    ['ev task-panel', 'chat-line task-info'],
    'the Task Info line follows the task panel',
  );
  const expectNested = before
    .slice(2)
    .filter(el => !el.classList.contains('panel-active'));
  send(win, {type: 'tool_call', name: 'summary', description: 'three steps'});
  const summary = output(win).querySelector('.tc-summary');
  assert.ok(summary, 'the summary panel renders');
  assert.ok(summary.classList.contains('collapsed'), 'the summary folds');
  const sub = summary.querySelector(':scope > .summary-sub');
  const nested = Array.from(sub.children);
  assert.strictEqual(
    nested[0],
    sys,
    'the System Prompt is the first panel in the digest',
  );
  assert.strictEqual(nested[1], pr, 'the Prompt follows it');
  assert.strictEqual(
    nested.length,
    8,
    '2 prompts + 3 Thoughts + 3 tool panels',
  );
  assert.deepStrictEqual(
    nested,
    expectNested,
    'every step panel follows the prompts, in order',
  );
  const top = topLevel(win);
  assert.deepStrictEqual(
    kinds(top),
    ['ev task-panel', 'chat-line task-info', 'ev tc'],
    'above the digest only the task panel and its Task Info line remain',
  );
  assert.strictEqual(top[1], before[1], 'the line the summary left alone');
  assert.ok(
    sys.classList.contains('collapsed'),
    'the adopted System Prompt stays folded',
  );
  assert.ok(
    pr.classList.contains('collapsed'),
    'the adopted Prompt stays folded',
  );
  win.close();
  console.log('  ok - the first summary folds the prompts under itself');
}

function testFirstSummaryFoldsPromptsEvenWhenUserUnfoldedThem() {
  const {win, posted} = makePage();
  openRunningTask(win, posted, 'Pinned prompt');
  send(win, {type: 'prompt', text: 'Pinned prompt'});
  const pr = output(win).querySelector('.ev.prompt');
  header(pr, 'prompt').dispatchEvent(
    new win.MouseEvent('click', {bubbles: true, cancelable: true}),
  );
  assert.ok(pr.classList.contains('user-pinned'));
  sendStep(win, 1);
  send(win, {type: 'tool_call', name: 'summary', description: 'one step'});
  const summary = output(win).querySelector('.tc-summary');
  assert.strictEqual(
    pr.parentElement,
    summary.querySelector(':scope > .summary-sub'),
    'the summary digest recounts the prompt too, pinned or not',
  );
  win.close();
  console.log(
    '  ok - a pinned prompt is folded under the first summary as well',
  );
}

// What a prompt may hold that Markdown would read as markup: tags it
// names, a list, a fence, underscores, a picture, an entity.
const ODD_TEXT = [
  'Keep notes in <scratch dir>, not in <pre><code> or my_own_file.',
  '- first',
  '- second',
  '```',
  'mv /tmp/a.txt  /tmp/b.txt',
  '```',
  '    indented &amp; ![shot](data:image/png;base64,iVBORw0KGgo=)',
].join('\n');

function testPromptPanelsShowTheirTextAsItWasSent() {
  // The daemon says that the files a prompt names exist.
  const {win, posted} = makePage(answerCheckPaths);
  openRunningTask(win, posted, 'Odd prompt');
  // The early text of a prompt is replaced by the one that was sent.
  send(win, {type: 'prompt', text: '**early**', early: true});
  send(win, {type: 'system_prompt', text: ODD_TEXT});
  send(win, {type: 'prompt', text: ODD_TEXT});
  const pr = output(win).querySelector('.ev.prompt');
  for (const cls of ['system-prompt', 'prompt']) {
    const body = output(win).querySelector('.' + cls + '-body');
    assert.strictEqual(body.textContent, ODD_TEXT, cls + ': every character');
    // Its file names open their files; nothing else is an element.
    assert.deepStrictEqual(
      Array.from(body.querySelectorAll('*'), el => el.textContent),
      ['/tmp/a.txt', '/tmp/b.txt'],
    );
    assert.ok(!body.classList.contains('md-body'), cls + ': no Markdown');
  }
  assert.strictEqual(output(win).querySelectorAll('.ev.prompt').length, 1);
  assert.ok(pr.classList.contains('collapsed'), 'and still starts folded');
  sendStep(win, 1);
  send(win, {type: 'tool_call', name: 'summary', description: 'one step'});
  const summary = output(win).querySelector('.tc-summary');
  assert.strictEqual(
    pr.parentElement,
    summary.querySelector(':scope > .summary-sub'),
    'the prompt is adopted by the summary',
  );
  assert.strictEqual(
    summary.nextElementSibling,
    null,
    'nothing is moved after the summary',
  );
  win.close();
  console.log('  ok - the prompt panels show their text as it was sent');
}

function testSteerMessageStaysOutsideWhilePromptEchoFolds() {
  const {win, posted} = makePage();
  openRunningTask(win, posted, 'Steered');
  send(win, {type: 'prompt', text: 'Steered'});
  sendStep(win, 1);
  send(win, {type: 'prompt', text: 'also do this', steer: true});
  sendStep(win, 2);
  send(win, {type: 'tool_call', name: 'summary', description: 'two steps'});
  const summary = output(win).querySelector('.tc-summary');
  const msg = output(win).querySelector('.ev.user-msg');
  assert.strictEqual(
    msg.parentElement,
    output(win),
    'the steer message stays top-level',
  );
  assert.strictEqual(
    msg.previousElementSibling,
    summary,
    'right after the summary',
  );
  assert.ok(
    summary.querySelector(':scope > .summary-sub > .ev.prompt'),
    'while the Prompt panel folds under the summary',
  );
  win.close();
  console.log('  ok - a steer message is preserved; the prompt is folded');
}

function testReplayOfRunningTaskFoldsPromptsUnderSummary() {
  const {win, posted} = makePage();
  const events = [
    {type: 'system_prompt', text: 'system text'},
    {type: 'prompt', text: 'replayed'},
    {type: 'tool_call', name: 'Read', path: '/tmp/a'},
    {type: 'tool_result', name: 'Read', content: 'a'},
    {type: 'tool_call', name: 'summary', description: 'so far'},
    {type: 'tool_result', name: 'summary', content: 'ok'},
    {type: 'tool_call', name: 'Read', path: '/tmp/b'},
    {type: 'tool_result', name: 'Read', content: 'b'},
  ];
  send(win, {
    type: 'task_events',
    events,
    task: 'replayed',
    tabId: readyTabId(posted),
    chat_id: 'chat-replay',
  });
  send(win, {type: 'status', running: true});
  const summary = output(win).querySelector('.tc-summary');
  assert.ok(summary, 'the replayed summary renders');
  const sys = output(win).querySelector('.ev.system-prompt');
  const pr = output(win).querySelector('.ev.prompt');
  const sub = summary.querySelector(':scope > .summary-sub');
  assert.strictEqual(
    sys.parentElement,
    sub,
    'replayed System Prompt under the summary',
  );
  assert.strictEqual(
    pr.parentElement,
    sub,
    'replayed Prompt under the summary',
  );
  assert.ok(
    sys.classList.contains('collapsed') && pr.classList.contains('collapsed'),
  );
  win.close();
  console.log(
    '  ok - a replayed running task folds the prompts under its summary',
  );
}

function testFinishedTaskFoldsEverythingIntoTrajectory() {
  const {win, posted} = makePage();
  openRunningTask(win, posted, 'Finished');
  send(win, {type: 'system_prompt', text: 'system text'});
  send(win, {type: 'prompt', text: 'Finished'});
  sendStep(win, 1);
  send(win, {type: 'tool_call', name: 'summary', description: 'one step'});
  send(win, {type: 'tool_result', name: 'summary', content: 'ok'});
  send(win, {type: 'result', text: 'done', success: true});
  send(win, {type: 'task_done'});
  send(win, {type: 'status', running: false});
  const traj = output(win).querySelector('.ev.trajectory');
  assert.ok(traj, 'the finished task folds into a Trajectory panel');
  const summary = traj.querySelector(':scope > .trajectory-sub > .tc-summary');
  assert.ok(summary, 'the summary sits in the trajectory');
  assert.ok(
    summary.querySelector(':scope > .summary-sub > .ev.system-prompt') &&
      summary.querySelector(':scope > .summary-sub > .ev.prompt'),
    'with the prompts still under it',
  );
  assert.strictEqual(
    traj.nextElementSibling,
    win.document.getElementById('task-info'),
    'the Task Info line, no event of the task, follows the Trajectory',
  );
  win.close();
  console.log('  ok - a finished task keeps the prompts under its summary');
}

const TESTS = [
  testPromptPanelsStartCollapsed,
  testEarlyPromptPanelsStartCollapsedAndStayCollapsedWhenReplaced,
  testUserUnfoldSurvivesEarlyReplace,
  testUserCanUnfoldAndRefold,
  testFirstSummaryFoldsPromptsUnderIt,
  testFirstSummaryFoldsPromptsEvenWhenUserUnfoldedThem,
  testPromptPanelsShowTheirTextAsItWasSent,
  testSteerMessageStaysOutsideWhilePromptEchoFolds,
  testReplayOfRunningTaskFoldsPromptsUnderSummary,
  testFinishedTaskFoldsEverythingIntoTrajectory,
];

try {
  for (const t of TESTS) t();
  console.log(`\n${TESTS.length} passed, 0 failed`);
  process.exit(0);
} catch (err) {
  console.error('FAIL:', err && err.stack ? err.stack : err);
  process.exit(1);
}
