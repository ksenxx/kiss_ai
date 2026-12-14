// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// Compact mode of the chat transcript (media/main.js, compactSweep).
// With the mode on, a running task reads, under its text, as four
// things: the one line of its Trajectory panel ("Trajectory 41
// events"), the one line of its current event, the Timeline line and
// the Live card, which says of a running task the time it has run and
// has left, with a bar, its model, steps and cost, and its progress
// report.  The Timeline line opens to the chart of the task's
// sub-agents, which the daemon draws anew every half minute.
// Each new event folds the one before it into the Trajectory.  The
// "Compact mode" line of the "..." menu under the chat textbox turns
// the mode on and off.  A task that ends reads as it does without the
// mode: its text, its Trajectory and its result.
//
// A task starts in the mode in the mobile layout (a window under 900px
// wide), and anywhere once the menu line has turned it on; elsewhere a
// complex task goes into it with its first progress report.  A picture
// the current event shows stays under its line until the next event,
// the answer to the last `/ask` reads whole between that line and the
// card, and the card's refresh button has the progress report written
// anew.
//
// The tests drive the real page (chat.html + main.js) through window
// messages, as the daemon does; setInterval and Date.now are the
// page's own, driven by hand.  The questions the agent asks are in
// compactModeQuestions.test.js.

'use strict';

const assert = require('assert');
const {
  click,
  send,
  loadMainCss,
  isDisplayed,
  ofType,
  plain,
  PNG_B64,
} = require('./simplify2_harness');
const {makeRunner} = require('./ui_antipattern_harness');
const {lastPoll, replyToPoll, pollCount, drawerOpen} = require('./remote_drawer_helpers');
const {shareWithTasks} = require('./share_helpers');
const {
  openWindows,
  KEY,
  MIN,
  makePage,
  startTask,
  tool,
  askCall,
  ask,
  askDone,
  answer,
  row,
  outOfSight,
  timeline,
  inSight,
  sight,
  shape,
  trajectory,
  folded,
  inside,
} = require('./compactMode_helpers');

const {test, report} = makeRunner({windows: openWindows});

const NO_REPORT =
  'The first progress report shows up shortly after a task starts.';
// The card of a task of which only its start, two minutes ago, is known.
const NEW_CARD = {when: 'Running for 2 min', bar: null, chips: [], report: NO_REPORT};
// How often the page asks for the task update (META_INFO_POLL_MS).
const POLL_MS = 5000;

/** Let *ms* (whole seconds) pass on the page's clock, timers included. */
function advance(page, ms) {
  for (let t = 0; t < ms; t += 1000) {
    page.now += 1000;
    page.clock.tick(1000);
  }
}

/**
 * Another task takes the page's first tab while the task there still
 * counts as running: its text, the `clear` that opens its transcript,
 * and the prompt echo.
 */
function replaceTask(page) {
  const id = page.tabId;
  send(page.win, {type: 'setTaskText', text: 'another task', tabId: id});
  send(page.win, {type: 'clear', tabId: id, chat_id: 'chat-' + id});
  send(page.win, {type: 'prompt', text: 'another task', tabId: id});
}

/** A `summary` call recounting the steps before it, and its result. */
function summary(page, tabId) {
  const id = tabId || page.tabId;
  send(page.win, {
    type: 'tool_call',
    name: 'summary',
    description: 'What was done so far.',
    tabId: id,
  });
  send(page.win, {type: 'tool_result', name: 'summary', content: 'ok', tabId: id});
}

/** A screenshot call and its result, which shows the picture taken. */
function screenshot(page) {
  const {win, tabId} = page;
  send(win, {type: 'tool_call', name: 'screenshot', path: 'shot.png', tabId});
  send(win, {
    type: 'tool_result',
    name: 'screenshot',
    content: 'saved',
    images: [{path: '/w/shot.png', mime: 'image/png', b64: PNG_B64}],
    tabId,
  });
}

/** The answer *text* to the reader's `/ask` *question*. */
function askAnswer(page, question, text) {
  send(page.win, {
    type: 'ask_answer',
    question,
    text: '<p>' + text + '</p>',
    success: true,
    tabId: page.tabId,
  });
}

/**
 * A session of the task ends for the task to continue in the next
 * one: its result ("Status: Continue", the notes it hands on), then
 * the prompt the next session starts from.
 */
function nextSession(page, notes) {
  const {win, tabId} = page;
  send(win, {
    type: 'result',
    success: false,
    is_continue: true,
    summary: '<p>' + notes + '</p>',
    tabId,
  });
  send(win, {type: 'prompt', text: 'Continue the task', tabId});
}

/** The settings of the task that runs: `{}` for a complex one. */
function settings(page, fields) {
  send(page.win, {
    type: 'task_settings',
    tabId: page.tabId,
    settings: Object.assign({task_id: 't1'}, fields),
  });
}

/** The agent says *text* (a Thinking panel that holds words). */
function say(page, text) {
  send(page.win, {type: 'text_delta', text, tabId: page.tabId});
  send(page.win, {type: 'text_end', tabId: page.tabId});
}

/** A message typed into the running task; *queued* waits for the agent. */
function steer(page, text, id, queued) {
  send(page.win, {
    type: 'prompt',
    text,
    steer: true,
    promptIds: [id],
    queued,
    tabId: page.tabId,
  });
}

/** The agent took the waiting message *id*. */
function settle(page, id) {
  send(page.win, {
    type: 'steer_settled',
    steer: true,
    promptIds: [id],
    tabId: page.tabId,
  });
}

/** End the task: its result and the terminal event. */
function finishTask(page) {
  send(page.win, {
    type: 'result',
    summary: '<p>done</p>',
    success: true,
    tabId: page.tabId,
  });
  send(page.win, {type: 'task_done', tabId: page.tabId});
  send(page.win, {type: 'status', running: false, tabId: page.tabId});
}

function rows(root) {
  return Array.from(root.children, row);
}

/**
 * What is in sight under the task's text in the order the style sheet
 * (loadMainCss) shows it: the transcript is a column, and a part with
 * a higher `order` stands after the others.
 */
function seen(page) {
  const order = el => Number(page.win.getComputedStyle(el).order);
  return inSight(page)
    .sort((a, b) => order(a) - order(b))
    .map(row)
    .slice(1);
}

/**
 * The whole transcript on screen as it reads with every panel in
 * sight: each panel's row, and under a Trajectory panel or a digest
 * the rows it holds.  The Timeline line and the Live card are no part
 * of it.
 */
function outline(root) {
  return Array.from(root.children)
    .filter(el => !el.matches('.compact-timeline, #compact-live'))
    .map(el => {
      const sub = el.querySelector(':scope > .trajectory-sub, :scope > .summary-sub');
      return sub ? [row(el), outline(sub)] : row(el);
    });
}

/** What a summary panel's digest holds, panel by panel. */
function digest(panel) {
  return rows(panel.querySelector(':scope > .summary-sub'));
}

/** The event panel of the transcript on screen whose header reads *title*. */
function panelTitled(page, title) {
  const found = Array.from(page.O.children).filter(
    el =>
      !el.id &&
      !outOfSight(page, el) &&
      row(el).replace(/^open: /, '').startsWith(title),
  );
  assert.strictEqual(found.length, 1, 'one panel titled ' + title);
  return found[0];
}

/** What the Live card shows, or null when it is not on screen. */
function card(page) {
  const cards = page.win.document.querySelectorAll('#compact-live');
  assert.ok(cards.length <= 1, 'the page has one Live card');
  if (!cards.length) return null;
  assert.strictEqual(cards[0].parentNode, page.O, 'the card is in the transcript');
  const bar = cards[0].querySelector('.compact-live-bar');
  return {
    when: cards[0].querySelector('.compact-live-when').textContent,
    bar: bar.hidden ? null : bar.firstElementChild.style.width,
    chips: Array.from(
      cards[0].querySelectorAll('.compact-live-chips > span'),
      s => s.textContent,
    ),
    report: cards[0].querySelector('.compact-live-report').textContent.trim(),
  };
}

/** Answer the page's last poll with a task update of *fields*. */
function update(page, fields) {
  replyToPoll(
    page.win,
    lastPoll(page),
    Object.assign({sig: 'sig-' + page.now, updatedAt: page.now}, fields),
  );
}

test('the "..." menu ends in a Compact mode line that turns the mode on and off', () => {
  const page = makePage();
  const {btn, win} = page;
  assert.strictEqual(win.document.getElementById('more-menu').lastElementChild, btn);
  assert.strictEqual(btn.getAttribute('role'), 'menuitemcheckbox');
  assert.strictEqual(
    btn.querySelector('.more-item-label').textContent,
    'Compact mode',
  );
  assert.strictEqual(btn.getAttribute('aria-checked'), 'false', 'off at first');
  assert.strictEqual(win.localStorage.getItem(KEY), null);
  click(win, btn);
  assert.strictEqual(btn.getAttribute('aria-checked'), 'true');
  assert.strictEqual(win.localStorage.getItem(KEY), 'on');
  click(win, btn);
  assert.strictEqual(btn.getAttribute('aria-checked'), 'false');
  assert.strictEqual(win.localStorage.getItem(KEY), 'off');
});

test("the choice is the browser's: a later page starts with it, other windows follow", () => {
  const page = makePage({stored: 'on'});
  const {btn, win} = page;
  assert.strictEqual(btn.getAttribute('aria-checked'), 'true', 'on at load');
  // Another window turns the mode off: its write reaches this page as
  // a storage event.  The change of another setting is not ours.
  win.localStorage.setItem(KEY, 'off');
  win.dispatchEvent(new win.StorageEvent('storage', {key: 'kissOther'}));
  assert.strictEqual(btn.getAttribute('aria-checked'), 'true');
  win.dispatchEvent(new win.StorageEvent('storage', {key: KEY}));
  assert.strictEqual(btn.getAttribute('aria-checked'), 'false');
});

test('a browser that keeps no setting holds the choice for the page', () => {
  const page = makePage({url: null});
  const {btn, win} = page;
  assert.throws(() => win.localStorage.getItem(KEY), 'setup: no storage');
  assert.strictEqual(btn.getAttribute('aria-checked'), 'false');
  click(win, btn);
  assert.strictEqual(btn.getAttribute('aria-checked'), 'true');
  startTask(page);
  tool(page, 1);
  assert.deepStrictEqual(shape(page), [
    'Trajectory 2 events',
    'Thinking',
    '#compact-live',
  ]);
  click(win, btn);
  assert.strictEqual(btn.getAttribute('aria-checked'), 'false');
  assert.strictEqual(card(page), null);
});

test('a running task reads as its Trajectory line, its current event and the Live card', () => {
  const page = makePage({stored: 'on'});
  const {win, tabId} = page;
  startTask(page);
  // The first event: nothing is folded yet, the card stands under it.
  assert.deepStrictEqual(shape(page), ['Prompt do something', '#compact-live']);
  assert.strictEqual(pollCount(page), 1, 'the card asks once as it comes');
  send(win, {type: 'thinking_start', tabId});
  send(win, {type: 'thinking_delta', text: 'planning the work', tabId});
  // The line of the current event follows the words streamed into it.
  assert.deepStrictEqual(shape(page), [
    'Trajectory 1 event',
    'Thinking planning the work',
    '#compact-live',
  ]);
  send(win, {
    type: 'tool_call',
    name: 'Bash',
    command: 'ls',
    description: 'list files',
    tabId,
  });
  assert.deepStrictEqual(shape(page), [
    'Trajectory 2 events',
    'Bash list files',
    '#compact-live',
  ]);
  // In the Trajectory the Thinking panel is open again, as it is
  // without the mode: only its time as the current event folded it.
  assert.deepStrictEqual(inside(page), ['Prompt do something', 'open: Thinking']);
  send(win, {type: 'tool_result', name: 'Bash', content: 'a.txt', tabId});
  assert.deepStrictEqual(shape(page), [
    'Trajectory 3 events',
    'Thinking',
    '#compact-live',
  ]);
  say(page, 'Now the second file.');
  tool(page, 1);
  assert.deepStrictEqual(shape(page), [
    'Trajectory 5 events',
    'Thinking',
    '#compact-live',
  ]);
  assert.deepStrictEqual(inside(page), [
    'Prompt do something',
    'open: Thinking',
    'Bash list files',
    'open: Thinking',
    'Read f1.txt',
  ]);
  assert.ok(page.O.classList.contains('compact-mode'));
  const traj = trajectory(page);
  assert.ok(traj.classList.contains('collapsed'), 'the Trajectory is one line');
  assert.strictEqual(
    traj.previousElementSibling,
    page.O.querySelector(':scope > .task-panel'),
    "the Trajectory stands under the task's text",
  );

  // The end of the task: its text, its Trajectory and its result, as
  // without the mode.
  finishTask(page);
  const all = rows(page.O);
  assert.strictEqual(all.length, 3);
  assert.strictEqual(all[1], 'Trajectory 5 events');
  assert.ok(page.O.children[2].classList.contains('rc'), 'the result follows');
  assert.strictEqual(trajectory(page), traj, 'the same Trajectory panel');
  assert.strictEqual(card(page), null, 'the card goes with the run');
  assert.ok(!page.O.classList.contains('compact-mode'));
});

test('the Live card tells the time, the estimate, the figures and the progress report', () => {
  const page = makePage({stored: 'on'});
  const {win, tabId} = page;
  startTask(page);
  // All that is known of the task is its start, two minutes ago.
  assert.deepStrictEqual(card(page), NEW_CARD);
  send(win, {
    type: 'task_settings',
    tabId,
    settings: {model: 'test-model', max_budget: 5, task_id: 't1'},
  });
  send(win, {type: 'usage_info', tabId, total_tokens: 9, cost_usd: 0.5, total_steps: 1});
  // The card is painted with the run clock, every second.
  advance(page, 1000);
  assert.deepStrictEqual(card(page).chips, ['test-model', '1 step', '$0.50 of $5']);
  send(win, {type: 'task_settings', tabId, settings: {task_id: 't1'}});
  send(win, {type: 'usage_info', tabId, total_tokens: 9, cost_usd: 1.25, total_steps: 3});
  advance(page, 1000);
  assert.deepStrictEqual(
    card(page).chips,
    ['3 steps', '$1.25'],
    'no model named, no budget set',
  );

  // The card on screen keeps the task update polled, though the Task
  // Info panel is closed: its report and its estimate are the card's.
  assert.ok(pollCount(page) > 0, 'the card polls the task update');
  update(page, {
    content: 'Half of the files are **converted**.',
    etaAt: page.now + 6 * MIN,
    etaLowAt: page.now + 4 * MIN,
    etaHighAt: page.now + 9 * MIN,
  });
  assert.deepStrictEqual(card(page), {
    when: 'Running for 2 min \u00b7 about 6 min left',
    bar: '25%',
    chips: ['3 steps', '$1.25'],
    report: 'Half of the files are converted.',
  });
  assert.ok(
    win.document.querySelector('#compact-live .compact-live-report strong'),
    'the report is rendered',
  );
  advance(page, MIN);
  assert.strictEqual(card(page).when, 'Running for 3 min \u00b7 about 5 min left');
  assert.strictEqual(card(page).bar, '38%');
  // Past the estimate nothing is left to tell, and the bar is never full.
  advance(page, 6 * MIN);
  assert.strictEqual(card(page).when, 'Running for 9 min');
  assert.strictEqual(card(page).bar, '97%');
  // A far finish: hours, and a bar that is never empty.
  update(page, {
    content: 'A long way to go.',
    etaAt: page.now + 600 * MIN,
    etaLowAt: page.now + 500 * MIN,
    etaHighAt: page.now + 700 * MIN,
  });
  assert.deepStrictEqual(card(page), {
    when: 'Running for 9 min \u00b7 about 10 h left',
    bar: '3%',
    chips: ['3 steps', '$1.25'],
    report: 'A long way to go.',
  });
  // An update without an estimate, then one that says nothing.
  update(page, {content: 'No idea how long.'});
  assert.strictEqual(card(page).when, 'Running for 9 min');
  assert.strictEqual(card(page).bar, null);
  assert.strictEqual(card(page).report, 'No idea how long.');
  update(page, {content: ''});
  assert.strictEqual(card(page).report, NO_REPORT);
});

test('without the mode a running task reads as before and polls nothing', () => {
  const page = makePage();
  startTask(page);
  tool(page, 1);
  tool(page, 2);
  advance(page, 6000);
  assert.deepStrictEqual(shape(page), [
    'Prompt do something',
    'Read f1.txt',
    'Read f2.txt',
    'open: Thinking',
  ]);
  assert.strictEqual(card(page), null);
  assert.strictEqual(pollCount(page), 0, 'the closed Task Info panel polls nothing');
  assert.ok(!page.O.classList.contains('compact-mode'));
  // A summary call finds no Trajectory panel to settle.
  summary(page);
  const all = shape(page);
  assert.deepStrictEqual(all, ['summary (click to expand)', 'open: Thinking']);
  finishTask(page);
  assert.deepStrictEqual(rows(page.O).slice(0, 2), ['open: Task', 'Trajectory 1 event']);

  // With the Task Info panel open, a task that starts is asked for its
  // update once.
  const open = makePage();
  click(open.win, open.win.document.getElementById('meta-drawer-btn'));
  startTask(open);
  assert.strictEqual(pollCount(open), 1);
  // So is the task that starts in the tab after it.
  finishTask(open);
  startTask(open);
  assert.strictEqual(pollCount(open), 2);
});

test('the mode switched mid-run folds what is there, and unfolds it when it goes', () => {
  const page = makePage();
  const {win, btn} = page;
  startTask(page);
  say(page, 'First the plan.');
  tool(page, 1);
  tool(page, 2);
  const plain = outline(page.O);
  click(win, btn);
  assert.deepStrictEqual(shape(page), [
    'Trajectory 4 events',
    'Thinking',
    '#compact-live',
  ]);
  assert.ok(pollCount(page) > 0, 'the card that came on screen polls');
  // Off again at once: the transcript is the one the mode found.
  click(win, btn);
  assert.deepStrictEqual(outline(page.O), plain);
  click(win, btn);
  say(page, 'Next the third file.');
  assert.deepStrictEqual(shape(page).slice(1), [
    'Thinking Next the third file.',
    '#compact-live',
  ]);

  // Off: the card and the Trajectory line go, and every event is in
  // the open again, as it reads without the mode.
  click(win, btn);
  assert.deepStrictEqual(shape(page), [
    'Prompt do something',
    'open: Thinking',
    'Read f1.txt',
    'Read f2.txt',
    'open: Thinking',
  ]);
  assert.ok(!page.O.classList.contains('compact-mode'));
  assert.strictEqual(trajectory(page), null, 'no Trajectory panel is left');
  const polled = pollCount(page);
  advance(page, MIN);
  assert.strictEqual(pollCount(page), polled, 'no card, no poll');
  tool(page, 3);
  assert.deepStrictEqual(shape(page).slice(-3), [
    'open: Thinking',
    'Read f3.txt',
    'open: Thinking',
  ]);
  // A summary call recounts every step back to the task's start, as if
  // the mode had never been on.
  summary(page);
  assert.deepStrictEqual(shape(page), ['summary (click to expand)', 'open: Thinking']);
  assert.deepStrictEqual(digest(panelTitled(page, 'summary')), [
    'Prompt do something',
    'open: Thinking',
    'Read f1.txt',
    'Read f2.txt',
    'open: Thinking',
    'Read f3.txt',
  ]);

  // On again, to the end of the task.
  click(win, btn);
  assert.deepStrictEqual(shape(page), [
    'Trajectory 1 event',
    'Thinking',
    '#compact-live',
  ]);
  finishTask(page);
  assert.strictEqual(rows(page.O)[1], 'Trajectory 1 event');
  assert.strictEqual(card(page), null);
});

/** The texts of the messages the Trajectory line stands for, in order. */
function foldedMessages(page) {
  return folded(page)
    .filter(el => el.classList.contains('user-msg'))
    .map(m => m.textContent.match(/first|second/)[0]);
}

test('a message that waits for the agent stays in sight and folds where it stood', () => {
  const page = makePage({stored: 'on'});
  startTask(page);
  tool(page, 1);
  steer(page, 'first', 'p-1', true);
  steer(page, 'second', 'p-2', true);
  // The waiting messages stand whole under the line of the current
  // event, with their Force and Delete buttons.
  assert.deepStrictEqual(shape(page), [
    'Trajectory 2 events',
    'Thinking',
    'open: Message',
    'open: Message',
    '#compact-live',
  ]);
  assert.strictEqual(
    page.O.querySelectorAll(':scope > .steer-waiting .steer-actions').length,
    2,
  );
  tool(page, 2);
  assert.deepStrictEqual(shape(page), [
    'Trajectory 3 events',
    'open: Message',
    'open: Message',
    'Thinking',
    '#compact-live',
  ]);
  // The agent takes the second one first: each folds where it was
  // typed, before the events that passed it.
  settle(page, 'p-2');
  assert.deepStrictEqual(inside(page), [
    'Prompt do something',
    'Read f1.txt',
    'open: Message',
    'Read f2.txt',
  ]);
  tool(page, 3);
  settle(page, 'p-1');
  assert.deepStrictEqual(shape(page), [
    'Trajectory 6 events',
    'Thinking',
    '#compact-live',
  ]);
  assert.deepStrictEqual(inside(page), [
    'Prompt do something',
    'Read f1.txt',
    'open: Message',
    'open: Message',
    'Read f2.txt',
    'Read f3.txt',
  ]);
  assert.deepStrictEqual(foldedMessages(page), ['first', 'second']);
});

test('an open /ask answer and a panel the user opened stay until they are folded', () => {
  const page = makePage({stored: 'on'});
  const {win, tabId} = page;
  startTask(page);
  tool(page, 1);
  send(win, {type: 'ask_answer', question: 'why?', text: '<p>because</p>', success: true, tabId});
  assert.deepStrictEqual(shape(page), [
    'Trajectory 2 events',
    'Thinking',
    'open: Answer why?',
    '#compact-live',
  ]);
  tool(page, 2);
  // The user opens the line of a tool that runs, to watch it.
  send(win, {type: 'tool_call', name: 'Bash', command: 'make', description: 'build', tabId});
  const bash = panelTitled(page, 'Bash');
  click(win, bash.querySelector('.collapse-header'));
  send(win, {type: 'tool_result', name: 'Bash', content: 'built', tabId});
  tool(page, 3);
  assert.deepStrictEqual(shape(page), [
    'Trajectory 4 events',
    'open: Answer why?',
    'open: Bash',
    'Thinking',
    '#compact-live',
  ]);
  // Folded by their headers, they go with the next event, each to
  // where it stood.
  click(win, panelTitled(page, 'Answer').querySelector('.collapse-header'));
  click(win, bash.querySelector('.collapse-header'));
  tool(page, 4);
  assert.deepStrictEqual(shape(page), [
    'Trajectory 7 events',
    'Thinking',
    '#compact-live',
  ]);
  assert.deepStrictEqual(inside(page), [
    'Prompt do something',
    'Read f1.txt',
    'Answer why? because',
    'Read f2.txt',
    'Bash build',
    'Read f3.txt',
    'Read f4.txt',
  ]);
});

test('the events the Trajectory line stands for read as without the mode, one click away', () => {
  const page = makePage({stored: 'on'});
  const {win, tabId} = page;
  loadMainCss(win);
  startTask(page);
  // A failed result with no call of its own is a panel of the
  // transcript, open when it comes.  Under the line it stays open, as
  // without the mode, until the fold of the older panels reaches it.
  send(win, {type: 'tool_result', is_error: true, content: 'boom', tabId});
  assert.deepStrictEqual(shape(page), [
    'Trajectory 2 events',
    'Thinking',
    '#compact-live',
  ]);
  assert.deepStrictEqual(inside(page), ['Prompt do something', 'open: Failed']);
  tool(page, 1);
  tool(page, 2);
  assert.deepStrictEqual(inside(page), [
    'Prompt do something',
    'Failed boom',
    'Read f1.txt',
    'Read f2.txt',
  ]);

  // The style sheet keeps them out of sight while the line is folded;
  // a click on the line shows them in place, under it.
  const traj = trajectory(page);
  const failed = folded(page)[1];
  assert.ok(!isDisplayed(win, failed));
  click(win, traj.querySelector('.collapse-header'));
  assert.ok(isDisplayed(win, failed), 'the opened Trajectory shows its events');
  assert.ok(!isDisplayed(win, traj.querySelector('.trajectory-sub')), 'and no empty body');
  // One of them opened there is a panel the user reads: it stays in
  // sight when the line is folded again.
  click(win, failed.querySelector('.collapse-header'));
  click(win, traj.querySelector('.collapse-header'));
  assert.deepStrictEqual(shape(page), [
    'Trajectory 3 events',
    'open: Failed',
    'Thinking',
    '#compact-live',
  ]);
  assert.ok(isDisplayed(win, failed));
  assert.ok(!isDisplayed(win, folded(page)[1]), 'the others are folded');
});

test('a summary call folds the steps it recounts, as without the mode', () => {
  const page = makePage({stored: 'on'});
  const {win, tabId, btn} = page;
  loadMainCss(win);
  startTask(page);
  say(page, 'First the plan.');
  tool(page, 1);
  tool(page, 2);
  send(win, {type: 'tool_call', name: 'summary', description: 'Two files read.', tabId});
  // The summary is the current event.  Its digest took every step the
  // Trajectory line stood for: the line is back with the next event.
  assert.deepStrictEqual(shape(page), ['summary (click to expand)', '#compact-live']);
  assert.strictEqual(trajectory(page), null);
  const first = panelTitled(page, 'summary');
  assert.deepStrictEqual(digest(first), [
    'Prompt do something',
    'open: Thinking',
    'Read f1.txt',
    'Read f2.txt',
  ]);
  // One line: the summary's text is folded with it while the mode is on.
  const text = first.querySelector('.tc-summary-desc');
  assert.ok(!isDisplayed(win, text));
  click(win, btn);
  assert.ok(isDisplayed(win, text), 'without the mode the text shows');
  click(win, btn);
  send(win, {type: 'tool_result', name: 'summary', content: 'ok', tabId});
  assert.deepStrictEqual(shape(page), [
    'Trajectory 1 event',
    'Thinking',
    '#compact-live',
  ]);
  // The next summary reaches back to the first, which the line stands for.
  tool(page, 3);
  summary(page);
  assert.deepStrictEqual(shape(page), [
    'Trajectory 2 events',
    'Thinking',
    '#compact-live',
  ]);
  const both = folded(page);
  assert.strictEqual(both.length, 2);
  assert.strictEqual(both[0], first);
  assert.deepStrictEqual(digest(first).length, 4, 'the first digest is as it was');
  assert.deepStrictEqual(digest(both[1]), ['Read f3.txt']);

  // A line the reader had open is open again when it is back.
  const open = makePage({stored: 'on'});
  startTask(open);
  tool(open, 1);
  click(open.win, trajectory(open).querySelector('.collapse-header'));
  send(open.win, {
    type: 'tool_call',
    name: 'summary',
    description: 'One file read.',
    tabId: open.tabId,
  });
  assert.strictEqual(trajectory(open), null);
  send(open.win, {type: 'tool_result', name: 'summary', content: 'ok', tabId: open.tabId});
  assert.deepStrictEqual(shape(open), [
    'open: Trajectory',
    'summary (click to expand)',
    'Thinking',
    '#compact-live',
  ]);
  // It says nothing of the task that takes the tab next, even one that
  // starts while the mode is off: that task's line is folded.
  click(open.win, open.btn);
  replaceTask(open);
  click(open.win, open.btn);
  tool(open, 2);
  assert.deepStrictEqual(shape(open), [
    'Trajectory 2 events',
    'Thinking',
    '#compact-live',
  ]);
});

test('the digest takes a panel the user kept open to its place and leaves waiting messages', () => {
  const page = makePage({stored: 'on'});
  const {win, tabId} = page;
  startTask(page);
  send(win, {type: 'tool_call', name: 'Bash', command: 'make', description: 'build', tabId});
  click(win, panelTitled(page, 'Bash').querySelector('.collapse-header'));
  send(win, {type: 'tool_result', name: 'Bash', content: 'built', tabId});
  tool(page, 1);
  steer(page, 'first', 'p-1', true);
  steer(page, 'second', 'p-2', true);
  tool(page, 2);
  summary(page);
  // The opened panel is in the digest where it stood, before the step
  // that passed it; the messages still wait, after the summary.
  assert.deepStrictEqual(shape(page), [
    'Trajectory 1 event',
    'open: Message',
    'open: Message',
    'Thinking',
    '#compact-live',
  ]);
  assert.deepStrictEqual(digest(folded(page)[0]), [
    'Prompt do something',
    'open: Bash',
    'Read f1.txt',
    'Read f2.txt',
  ]);
  // The step that passed the messages is in the digest now: both fold
  // where the digest left them, before the step that passes them next.
  settle(page, 'p-1');
  tool(page, 3);
  settle(page, 'p-2');
  assert.deepStrictEqual(inside(page), [
    'summary (click to expand)',
    'open: Message',
    'open: Message',
    'Read f3.txt',
  ]);
  assert.deepStrictEqual(foldedMessages(page), ['first', 'second']);
});

test('the card goes with the tab on screen; a tab in the background is folded on its return', () => {
  const page = makePage({stored: 'on'});
  const {win, tabId} = page;
  const api = win._testApi;
  startTask(page);
  tool(page, 1);
  tool(page, 2);
  update(page, {content: 'The report of the first tab.'});
  assert.strictEqual(card(page).report, 'The report of the first tab.');
  // The reader opens the Trajectory line before looking elsewhere.
  click(win, trajectory(page).querySelector('.collapse-header'));
  const opened = shape(page);
  assert.strictEqual(opened[0], 'open: Trajectory');

  // A second tab, three minutes later: no task runs there, no card,
  // and nothing asks for a task update.
  advance(page, 3 * MIN);
  api.createNewTab();
  const second = api.getActiveTabId();
  assert.strictEqual(card(page), null);
  assert.ok(!page.O.classList.contains('compact-mode'));
  const idle = pollCount(page);
  advance(page, MIN);
  assert.strictEqual(pollCount(page), idle);
  // Back in the first tab the line is open as the reader left it, and
  // the card asks for its task's update at once.
  api.switchToTab(tabId);
  assert.deepStrictEqual(shape(page), opened);
  assert.strictEqual(pollCount(page), idle + 1);
  api.switchToTab(second);
  // Its own task starts: the card tells of that task, not of the first.
  startTask(page, second);
  assert.deepStrictEqual(card(page), NEW_CARD);
  // Its Trajectory line is folded, though the first tab's is open.
  tool(page, 5, second);
  assert.deepStrictEqual(shape(page), ['Trajectory 2 events', 'Thinking', '#compact-live']);

  // Meanwhile the first tab's task goes on, off screen: its events are
  // rendered but not folded, and a summary recounts its steps.
  tool(page, 3, tabId);
  summary(page, tabId);
  tool(page, 4, tabId);
  const asked = pollCount(page);
  api.switchToTab(tabId);
  assert.strictEqual(pollCount(page), asked + 1, 'the card that comes asks at once');
  // The line is open still, though the digest took the event it stood
  // before when the tab left the screen.
  assert.deepStrictEqual(shape(page), [
    'open: Trajectory',
    'summary (click to expand)',
    'Read f4.txt',
    'Thinking',
    '#compact-live',
  ]);
  assert.deepStrictEqual(inside(page), ['summary (click to expand)', 'Read f4.txt']);
  assert.deepStrictEqual(digest(folded(page)[0]), [
    'Prompt do something',
    'Read f1.txt',
    'Read f2.txt',
    'Read f3.txt',
  ]);
  assert.strictEqual(card(page).when, 'Running for 6 min');

  // The first tab's task ends while the second is on screen: shown
  // again, its transcript has nothing of compact mode left.
  api.switchToTab(second);
  assert.strictEqual(card(page).when, 'Running for 2 min');
  finishTask(page);
  api.switchToTab(tabId);
  assert.strictEqual(rows(page.O)[1], 'Trajectory 2 events');
  assert.ok(page.O.children[2].classList.contains('rc'), 'the result follows');
  assert.strictEqual(card(page), null);
  api.switchToTab(second);
  assert.strictEqual(card(page).when, 'Running for 2 min', 'the second runs on');
});

test('a task that runs on after an end folds into the Trajectory it has', () => {
  const page = makePage({stored: 'on'});
  const {win, tabId} = page;
  startTask(page);
  tool(page, 1);
  // An end the page learns from the status alone folds the task; then
  // the task runs on.
  send(win, {type: 'status', running: false, tabId});
  assert.deepStrictEqual(shape(page), ['Trajectory 3 events']);
  send(win, {type: 'status', running: true, tabId, startTs: page.now - 2 * MIN});
  // No event stands outside the Trajectory: the card is under its line.
  assert.deepStrictEqual(shape(page), ['Trajectory 3 events', '#compact-live']);
  tool(page, 2);
  assert.deepStrictEqual(shape(page), [
    'Trajectory 3 events',
    'Thinking',
    '#compact-live',
  ]);
  assert.deepStrictEqual(inside(page), [
    'Prompt do something',
    'Read f1.txt',
    'Read f2.txt',
  ]);

  // Without the mode such a Trajectory is no running task's: a summary
  // call recounts the steps after it and leaves it alone, as before.
  const plain = makePage();
  startTask(plain);
  tool(plain, 1);
  send(plain.win, {type: 'status', running: false, tabId: plain.tabId});
  send(plain.win, {type: 'status', running: true, tabId: plain.tabId});
  tool(plain, 2);
  summary(plain);
  assert.deepStrictEqual(shape(plain), [
    'Trajectory 3 events',
    'summary (click to expand)',
    'open: Thinking',
  ]);
  assert.deepStrictEqual(digest(panelTitled(plain, 'summary')), ['Read f2.txt']);
});

test('a Trajectory the daemon still holds keeps its count when a digest empties it', () => {
  const page = makePage({stored: 'on'});
  const {win, tabId} = page;
  // A task that was stopped, opened lazily: its three events are with
  // the daemon.  Then it runs on.
  send(win, {
    type: 'task_events',
    tabId,
    task: 'a long one',
    task_id: 't-lazy',
    events: [{type: 'trajectory', count: 3, lazy: {taskId: 't-lazy', upto: 9}}],
  });
  send(win, {type: 'status', running: true, tabId, startTs: page.now - 2 * MIN});
  tool(page, 1);
  tool(page, 2);
  assert.deepStrictEqual(shape(page), [
    'Trajectory 5 events',
    'Thinking',
    '#compact-live',
  ]);
  send(win, {type: 'tool_call', name: 'summary', description: 'Two files.', tabId});
  assert.deepStrictEqual(shape(page), [
    'Trajectory 3 events',
    'summary (click to expand)',
    '#compact-live',
  ]);
  assert.deepStrictEqual(digest(panelTitled(page, 'summary')), [
    'Read f1.txt',
    'Read f2.txt',
  ]);
});

test('a running task opened from its stored events is folded the same way', () => {
  const page = makePage({stored: 'on'});
  const {win, tabId} = page;
  // A tab that runs has no card before it has a transcript.
  send(win, {type: 'status', running: true, tabId, startTs: page.now - 2 * MIN});
  assert.strictEqual(card(page), null);
  send(win, {
    type: 'task_events',
    tabId,
    task: 'do something',
    task_id: 'running-1',
    events: [
      {type: 'prompt', text: 'do something'},
      {type: 'tool_call', name: 'Read', path: 'f1.txt'},
      {type: 'tool_result', name: 'Read', content: 'data'},
      {type: 'tool_call', name: 'Read', path: 'f2.txt'},
    ],
  });
  assert.deepStrictEqual(shape(page), [
    'Trajectory 2 events',
    'Read f2.txt',
    '#compact-live',
  ]);
  // The live stream goes on where the stored events ended.
  send(win, {type: 'tool_result', name: 'Read', content: 'data', tabId});
  assert.deepStrictEqual(shape(page), [
    'Trajectory 3 events',
    'Thinking',
    '#compact-live',
  ]);
});

test('Save chat leaves the card out, and its banner is the current event', () => {
  const page = makePage({stored: 'on'});
  startTask(page);
  // The transcript opens with the card under the task's text.
  tool(page, 1);
  assert.ok(card(page), 'setup: the card is on screen');
  // The reader has the Trajectory line open, and so it stays.
  click(page.win, trajectory(page).querySelector('.collapse-header'));
  const view = shape(page);
  assert.deepStrictEqual(view.slice(0, 2), ['open: Trajectory', 'Prompt do something']);
  const msg = shareWithTasks(page, []);
  assert.ok(msg.html.includes('f1.txt'), 'the transcript on screen is exported');
  // The copy is of the transcript as it reads without the mode: no
  // card, no Trajectory line of a task that still runs, no mark.
  assert.deepStrictEqual(msg.html.match(/compact-[a-z]+|class="ev trajectory/g), null);
  assert.deepStrictEqual(shape(page), view, 'the view on screen is as it was');
  click(page.win, trajectory(page).querySelector('.collapse-header'));
  send(page.win, {
    type: 'share_done',
    tabId: msg.tabId,
    ok: true,
    path: '/w/reports/chat-a.html',
  });
  // The banner is the current event.  The Thinking panel the model
  // still writes into keeps its line above it, and tells its words.
  const all = shape(page);
  assert.strictEqual(all.length, 4);
  assert.strictEqual(all[1], 'Thinking');
  assert.ok(all[2].includes('chat-a.html'), 'the banner is the current event');
  assert.strictEqual(all[3], '#compact-live');
  send(page.win, {type: 'text_delta', text: 'Next, the tests.', tabId: page.tabId});
  assert.strictEqual(shape(page)[1], 'Thinking Next, the tests.');
  // Both fold in the order they came in once the model calls a tool.
  tool(page, 2);
  const folded = inside(page);
  assert.strictEqual(folded[2], 'open: Thinking');
  assert.ok(folded[3].includes('chat-a.html'));
  assert.strictEqual(folded[4], 'Read f2.txt');
});

test('a summary call stays the current event and reaches past a message that still waits', () => {
  const page = makePage({stored: 'on'});
  const {win, tabId} = page;
  startTask(page);
  tool(page, 1);
  steer(page, 'first', 'p-1', false);
  steer(page, 'second', 'p-2', true);
  tool(page, 2);
  send(win, {type: 'tool_call', name: 'summary', description: 'Two files read.', tabId});
  // The digest leaves both messages after the call, as without the
  // mode.  The call is the current event, not the message the agent
  // has read, which folds past it.
  assert.deepStrictEqual(shape(page), [
    'Trajectory 1 event',
    'summary (click to expand)',
    'open: Message',
    '#compact-live',
  ]);
  send(win, {type: 'tool_result', name: 'summary', content: 'ok', tabId});
  assert.deepStrictEqual(inside(page), ['summary (click to expand)', 'open: Message']);
  // The next summary recounts the step that passed the waiting message.
  tool(page, 3);
  send(win, {type: 'tool_call', name: 'summary', description: 'One more.', tabId});
  assert.deepStrictEqual(digest(panelTitled(page, 'summary')), ['Read f3.txt']);
  send(win, {type: 'tool_result', name: 'summary', content: 'ok', tabId});
  finishTask(page);
  assert.deepStrictEqual(inside(page), [
    'summary (click to expand)',
    'open: Message',
    'open: Message',
    'summary (click to expand)',
  ]);
  assert.deepStrictEqual(foldedMessages(page), ['first', 'second']);
});

test('a Trajectory the user opened during the run is one line again at the end', () => {
  const page = makePage({stored: 'on'});
  startTask(page);
  tool(page, 1);
  const traj = trajectory(page);
  click(page.win, traj.querySelector('.collapse-header'));
  assert.ok(!traj.classList.contains('collapsed'), 'setup: the user opened it');
  // Nothing is left to fold at the end: the Thinking panel the agent
  // wrote nothing into is withdrawn.
  finishTask(page);
  assert.strictEqual(rows(page.O)[1], 'Trajectory 2 events');
  assert.ok(page.O.children[2].classList.contains('rc'), 'the result follows');
});

test('an event with no header is one line, and the result of a commit stands above the card', () => {
  const page = makePage({stored: 'on'});
  const {win, tabId} = page;
  loadMainCss(win);
  startTask(page);
  // The line of a launch phase is the current event while it shows.
  send(win, {type: 'launch_phase', text: 'Preparing worktree', tabId});
  assert.deepStrictEqual(shape(page), [
    'Trajectory 1 event',
    'Preparing worktree',
    '#compact-live',
  ]);
  send(win, {type: 'launch_phase', text: '', tabId});
  assert.deepStrictEqual(shape(page), ['Prompt do something', '#compact-live']);
  assert.strictEqual(trajectory(page), null);

  const wraps = el => win.getComputedStyle(el).whiteSpace;
  send(win, {type: 'warning', message: 'one\ntwo\nthree', tabId});
  const warn = page.O.querySelector(':scope > .tr.warn');
  assert.strictEqual(wraps(warn), 'nowrap');
  // So is a line of output; the warning it folded reads whole again.
  send(win, {type: 'system_output', text: 'one\ntwo\n', tabId});
  const out = page.O.querySelector(':scope > .sys');
  assert.strictEqual(wraps(out), 'nowrap');
  assert.strictEqual(wraps(warn), 'pre-wrap', 'in the Trajectory it reads whole');
  tool(page, 1);
  assert.strictEqual(wraps(out), 'pre-wrap');
  // The line of a commit in progress is an event like any other: the
  // next one folds it.  The commit's result is the transcript's last
  // panel when it comes: the current event, above the card.
  send(win, {type: 'worktree_progress', message: 'Committing', tabId});
  assert.deepStrictEqual(shape(page).slice(-2), ['Committing', '#compact-live']);
  tool(page, 2);
  assert.deepStrictEqual(shape(page), [
    'Trajectory 6 events',
    'Thinking',
    '#compact-live',
  ]);
  send(win, {type: 'worktree_result', success: true, message: 'Saved changes', tabId});
  assert.deepStrictEqual(shape(page).slice(-2), ['Saved changes', '#compact-live']);
  send(win, {type: 'autocommit_done', success: false, message: 'Commit failed', tabId});
  assert.deepStrictEqual(shape(page).slice(-2), ['Commit failed', '#compact-live']);
});

test('the line of the current event follows words written a frame later', () => {
  const page = makePage({stored: 'on', frames: 'queued'});
  startTask(page);
  send(page.win, {type: 'text_delta', text: 'First words', tabId: page.tabId});
  page.frames.run();
  page.frames.run();
  assert.deepStrictEqual(shape(page), [
    'Trajectory 1 event',
    'Thinking First words',
    '#compact-live',
  ]);
});

test('a task that replaces a running one starts with its own progress', () => {
  const page = makePage({stored: 'on'});
  const {win, tabId} = page;
  startTask(page);
  const old = lastPoll(page);
  update(page, {
    content: 'The old task is half done.',
    etaAt: page.now + 6 * MIN,
    etaLowAt: page.now + 4 * MIN,
    etaHighAt: page.now + 9 * MIN,
  });
  assert.strictEqual(card(page).report, 'The old task is half done.');
  // The next task starts in the tab while it still counts as running.
  send(win, {type: 'setTaskText', text: 'another task', tabId});
  send(win, {type: 'clear', tabId, chat_id: 'chat-' + tabId});
  assert.deepStrictEqual(card(page), NEW_CARD);
  assert.notStrictEqual(lastPoll(page).token, old.token, 'the new task is polled anew');
  replyToPoll(win, old, {content: 'A late reply for the old task.', sig: 'late'});
  assert.strictEqual(card(page).report, NO_REPORT, 'the late reply is dropped');

  // So it does when the first reply for the replaced task was still on
  // its way: one request asks for the new task, and that reply is
  // dropped.
  const early = makePage({stored: 'on'});
  startTask(early);
  assert.strictEqual(pollCount(early), 1);
  const held = lastPoll(early);
  replaceTask(early);
  assert.strictEqual(pollCount(early), 2, 'one request for the new task');
  assert.notStrictEqual(lastPoll(early).token, held.token);
  replyToPoll(early.win, held, {content: 'A late reply for the old task.'});
  assert.strictEqual(card(early).report, NO_REPORT);
  update(early, {content: 'The new task has begun.'});
  assert.strictEqual(card(early).report, 'The new task has begun.');

  // The Task Info panel, without the mode, tells of the new task alike.
  const plain = makePage();
  const info = plain.win.document.getElementById('meta-info-content');
  click(plain.win, plain.win.document.getElementById('meta-drawer-btn'));
  startTask(plain);
  const first = lastPoll(plain);
  replaceTask(plain);
  assert.strictEqual(pollCount(plain), 2);
  replyToPoll(plain.win, first, {content: 'A late reply for the old task.'});
  assert.strictEqual(info.textContent.trim(), '');
  update(plain, {content: 'The new task has begun.'});
  assert.strictEqual(info.textContent.trim(), 'The new task has begun.');

  // A page that caught up on a task already running (a reload: the
  // status says `attached`) saw no `clear` of it; the task that
  // replaces it is asked for anew all the same.  Its transcript has no
  // task text.
  const caught = makePage({stored: 'on'});
  send(caught.win, {
    type: 'status',
    running: true,
    attached: true,
    tabId: caught.tabId,
    startTs: caught.now - 2 * MIN,
  });
  send(caught.win, {type: 'prompt', text: 'do something', tabId: caught.tabId});
  tool(caught, 1);
  assert.deepStrictEqual(sight(caught), [
    '#welcome',
    'Trajectory 2 events',
    'Thinking',
    '#compact-live',
  ]);
  // The line the reader opened there is open again when the mode is back,
  click(caught.win, trajectory(caught).querySelector('.collapse-header'));
  click(caught.win, caught.btn);
  assert.strictEqual(trajectory(caught), null);
  click(caught.win, caught.btn);
  assert.strictEqual(sight(caught)[1], 'open: Trajectory');
  // and when its tab is, though a summary took its first event meanwhile.
  caught.win._testApi.createNewTab();
  summary(caught);
  caught.win._testApi.switchToTab(caught.tabId);
  assert.deepStrictEqual(sight(caught), [
    'open: Trajectory',
    'summary (click to expand)',
    'Thinking',
    '#compact-live',
  ]);
  const before = lastPoll(caught);
  replaceTask(caught);
  assert.notStrictEqual(lastPoll(caught).token, before.token);
  replyToPoll(caught.win, before, {content: 'A late reply for the old task.'});
  assert.strictEqual(card(caught).report, NO_REPORT);

  // The daemon opens a task's transcript before it says that the task
  // runs: that task is asked for once, and so is the next in the tab.
  const real = makePage({stored: 'on'});
  for (let n = 1; n <= 2; n++) {
    send(real.win, {type: 'setTaskText', text: 'task ' + n, tabId: real.tabId});
    send(real.win, {type: 'clear', tabId: real.tabId, chat_id: 'chat-' + real.tabId});
    assert.strictEqual(card(real), null, 'no task runs yet');
    send(real.win, {type: 'status', running: true, tabId: real.tabId, startTs: real.now});
    send(real.win, {type: 'prompt', text: 'task ' + n, tabId: real.tabId});
    assert.strictEqual(card(real).report, NO_REPORT);
    assert.strictEqual(pollCount(real), n);
    finishTask(real);
  }
  // Told first that the next task runs, the page asks once as well.
  startTask(real);
  assert.strictEqual(pollCount(real), 3);
});

test('a file shown in place of the chat takes the view and its poll with it', () => {
  const page = makePage({stored: 'on'});
  const {win, tabId} = page;
  startTask(page);
  tool(page, 1);
  const view = shape(page);
  send(win, {
    type: 'fileContent',
    name: 'a.md',
    path: '/w/a.md',
    content: '<h1>a</h1>',
    tabId,
  });
  assert.notStrictEqual(win._testApi.getActiveTabId(), tabId, 'setup: the file is shown');
  assert.strictEqual(page.O.style.display, 'none', 'setup: in place of the chat');
  // An event that names no tab lands in the hidden transcript: it gets
  // no view, and no card that would ask for a task update.
  send(win, {type: 'warning', message: 'slow network'});
  assert.strictEqual(marks(page), 0);
  const asked = pollCount(page);
  advance(page, MIN);
  assert.strictEqual(pollCount(page), asked);
  // The chat is back: so are its view and the poll of its card.
  win._testApi.switchToTab(tabId);
  assert.deepStrictEqual(shape(page).slice(0, view.length - 1), view.slice(0, -1));
  assert.strictEqual(shape(page).pop(), '#compact-live');
  assert.strictEqual(pollCount(page), asked + 1);

  // A task that replaces the chat's while a file is shown takes none
  // of that task's progress over: back in the chat the card tells of
  // the new task alone.
  update(page, {content: 'Half of the files are read.'});
  assert.strictEqual(card(page).report, 'Half of the files are read.');
  advance(page, 5000);
  const held = lastPoll(page);
  send(win, {
    type: 'fileContent',
    name: 'b.md',
    path: '/w/b.md',
    content: '<h1>b</h1>',
    tabId,
  });
  replaceTask(page);
  win._testApi.switchToTab(tabId);
  assert.deepStrictEqual(shape(page), ['Prompt another task', '#compact-live']);
  assert.strictEqual(card(page).report, NO_REPORT);
  assert.notStrictEqual(lastPoll(page).token, held.token);
  replyToPoll(win, held, {content: 'A late reply for the old task.'});
  assert.strictEqual(card(page).report, NO_REPORT);
});

/** A run with each kind of event the mode treats in a way of its own. */
function variedRun(page) {
  const {win, tabId} = page;
  startTask(page);
  say(page, 'First, the files.');
  tool(page, 1);
  steer(page, 'also the tests', 'p-1', true);
  tool(page, 2);
  send(win, {type: 'warning', message: 'slow network', tabId});
  settle(page, 'p-1');
  askCall(page, 7);
  ask(page, 'q1');
  askDone(page);
  answer(page);
  askAnswer(page, 'why?', 'because');
  tool(page, 3);
  steer(page, 'and the docs', 'p-2', true);
  summary(page);
  screenshot(page);
  askAnswer(page, 'how far?', 'halfway');
  tool(page, 4);
  settle(page, 'p-2');
  say(page, 'Almost there.');
  summary(page);
  nextSession(page, 'Four files are read.');
  send(win, {type: 'worktree_progress', message: 'Committing', tabId});
  send(win, {type: 'worktree_result', success: true, message: 'Saved changes', tabId});
  tool(page, 5);
}

/** How many marks of compact mode's view the transcript on screen carries. */
function marks(page) {
  return (
    page.O.querySelectorAll(
      '.compact-folded, .compact-line, .compact-answer, .compact-trajectory, #compact-live',
    ).length + (page.O.className.match(/compact-/g) || []).length
  );
}

test('with its marks off, the transcript is the one the page has without the mode', () => {
  const plain = makePage();
  const compact = makePage({stored: 'on'});
  variedRun(plain);
  variedRun(compact);
  assert.ok(marks(compact) > 0, 'setup: the view is on the transcript');
  assert.deepStrictEqual(shape(compact).slice(-2), ['Thinking', '#compact-live']);
  // The mode switched off mid-run leaves the plain transcript.
  click(compact.win, compact.btn);
  assert.strictEqual(marks(compact), 0);
  assert.deepStrictEqual(outline(compact.O), outline(plain.O));
  // Switched on again, the run goes on to its end, which reads the same.
  click(compact.win, compact.btn);
  tool(plain, 6);
  tool(compact, 6);
  finishTask(plain);
  finishTask(compact);
  assert.strictEqual(marks(compact), 0);
  assert.deepStrictEqual(outline(compact.O), outline(plain.O));
});

test('in compact mode the Task Info panel leaves the progress to the Live card', () => {
  const page = makePage({stored: 'on'});
  const {win} = page;
  loadMainCss(win);
  const info = win.document.getElementById('meta-info');
  const refresh = win.document.getElementById('meta-info-refresh');
  // Whether the style sheet leaves *el* its box (the panel around it
  // is a closed drawer here).
  const boxed = el => win.getComputedStyle(el).display !== 'none';
  assert.ok(win.document.body.classList.contains('compact-mode-on'));
  startTask(page);
  update(page, {content: 'Half of the files are read.'});
  assert.strictEqual(card(page).report, 'Half of the files are read.');
  // The panel holds the same report, and the style sheet keeps it and
  // its refresh button out.
  assert.ok(info.classList.contains('visible'));
  assert.ok(!refresh.hidden);
  assert.ok(!boxed(info));
  assert.ok(!boxed(refresh));
  // Without the mode the panel tells the progress again.
  click(win, page.btn);
  assert.ok(!win.document.body.classList.contains('compact-mode-on'));
  assert.ok(boxed(info));
  assert.ok(boxed(refresh));
  // With the mode it is the card that keeps the update polled: once
  // the task is over nothing asks for one, though the panel is open.
  click(win, page.btn);
  click(win, win.document.getElementById('meta-drawer-btn'));
  assert.ok(drawerOpen(win), 'setup: the Task Info panel is open');
  finishTask(page);
  const polled = pollCount(page);
  advance(page, MIN);
  assert.strictEqual(pollCount(page), polled);
});

test('a picture the current event shows stays in sight until the next event', () => {
  const page = makePage({stored: 'on'});
  const {win, tabId} = page;
  loadMainCss(win);
  startTask(page);
  tool(page, 1);
  screenshot(page);
  // The call that took the picture is still a row, above the Thinking
  // panel the page opened for the words to come: no event has arrived
  // since.
  const line = 'screenshot path: shot.png saved /w/shot.png';
  assert.deepStrictEqual(shape(page), [
    'Trajectory 2 events',
    line,
    'Thinking',
    '#compact-live',
  ]);
  const shot = panelTitled(page, 'screenshot');
  const strip = shot.querySelector(':scope > .tr-images');
  assert.ok(strip.querySelector('img'), 'setup: the result shows its picture');
  // Its line is folded: the style sheet leaves the picture under it,
  // and the rest of the call out.
  assert.ok(shot.classList.contains('collapsed'));
  assert.ok(isDisplayed(win, strip));
  assert.ok(!isDisplayed(win, shot.querySelector(':scope > .tc-b')));
  // The words that come are the next event: it folds the call into the
  // Trajectory line, picture and all.  There the call is open, as one
  // that shows a picture is without the mode.
  send(win, {type: 'text_delta', text: 'The page looks right.', tabId});
  assert.deepStrictEqual(shape(page), [
    'Trajectory 3 events',
    'Thinking The page looks right.',
    '#compact-live',
  ]);
  assert.ok(!isDisplayed(win, strip));
  assert.deepStrictEqual(inside(page).slice(-1), ['open: screenshot']);

  // A picture the agent's words show reads under the line of those
  // words, until the next event folds them.
  send(win, {type: 'text_delta', text: '\n\n![plot](https://example.org/plot.png)', tabId});
  send(win, {type: 'text_end', tabId});
  const words = panelTitled(page, 'Thinking');
  const plot = words.querySelector('img');
  assert.ok(plot, 'setup: the words show a picture');
  assert.ok(words.classList.contains('collapsed'), 'the words are one line');
  assert.ok(isDisplayed(win, plot));
  // Of the words, only the paragraph that holds the picture is under
  // the line: the others are read in the line itself.
  const said = Array.from(words.querySelectorAll('p')).find(p => !p.contains(plot));
  assert.strictEqual(said.textContent, 'The page looks right.');
  assert.ok(!isDisplayed(win, said));
  // A call that shows no picture is a line and no more.
  send(win, {type: 'tool_call', name: 'Read', path: 'f2.txt', tabId});
  assert.ok(!isDisplayed(win, plot));
  const read = panelTitled(page, 'Read');
  assert.ok(!isDisplayed(win, read.querySelector(':scope > .tc-b')));

  // The answer to an /ask is no event of the task: the picture stays
  // under its line, above the answer, until the task's next event.
  const asked = makePage({stored: 'on'});
  loadMainCss(asked.win);
  startTask(asked);
  screenshot(asked);
  askAnswer(asked, 'why?', 'because');
  const kept = panelTitled(asked, 'screenshot').querySelector(':scope > .tr-images');
  assert.ok(isDisplayed(asked.win, kept));
  assert.deepStrictEqual(seen(asked), [
    'Trajectory 1 event',
    line,
    'Thinking',
    'open: Answer why?',
    '#compact-live',
  ]);
  tool(asked, 1);
  assert.ok(!isDisplayed(asked.win, kept));
});

test("the answer to the reader's last /ask reads whole under the current event, until the next answer", () => {
  const page = makePage({stored: 'on'});
  const {win} = page;
  loadMainCss(win);
  const laidOut = () => win.getComputedStyle(page.O).display;
  startTask(page);
  tool(page, 1);
  assert.strictEqual(laidOut(), 'block', 'no answer to show: a block, as without the mode');
  askAnswer(page, 'why?', 'because');
  tool(page, 2);
  tool(page, 3);
  // The events that came after the answer stand after it in the
  // transcript; the style sheet makes the transcript a column and
  // shows the answer between the line of the current event and the
  // card.
  assert.strictEqual(laidOut(), 'flex');
  assert.deepStrictEqual(shape(page), [
    'Trajectory 4 events',
    'open: Answer why?',
    'Thinking',
    '#compact-live',
  ]);
  assert.deepStrictEqual(seen(page), [
    'Trajectory 4 events',
    'Thinking',
    'open: Answer why?',
    '#compact-live',
  ]);
  const first = panelTitled(page, 'Answer');
  assert.ok(isDisplayed(win, first.querySelector('.ask-answer-body')));
  assert.strictEqual(first.querySelector('.ask-answer-body').textContent, 'because');

  // The next answer takes its place: the one before goes under the
  // Trajectory line, where it stood among the events, open as it is
  // without the mode.
  askAnswer(page, 'how far?', 'halfway');
  assert.deepStrictEqual(seen(page), [
    'Trajectory 5 events',
    'Thinking',
    'open: Answer how far?',
    '#compact-live',
  ]);
  assert.ok(!isDisplayed(win, first));
  assert.deepStrictEqual(inside(page), [
    'Prompt do something',
    'Read f1.txt',
    'open: Answer why?',
    'Read f2.txt',
    'Read f3.txt',
  ]);
  // A message that waits for the agent stands in sight too, among the
  // events; the answer stays under them.
  steer(page, 'also the tests', 'p-1', true);
  assert.deepStrictEqual(seen(page), [
    'Trajectory 5 events',
    'Thinking',
    'open: Message',
    'open: Answer how far?',
    '#compact-live',
  ]);
  // An answer that follows another with no event between them takes
  // its place the same way: the line of the current event stays the
  // task's, and the Trajectory line stands for the answer before.
  askAnswer(page, 'and then?', 'the tests');
  assert.deepStrictEqual(seen(page), [
    'Trajectory 6 events',
    'Thinking',
    'open: Message',
    'open: Answer and then?',
    '#compact-live',
  ]);
  // Folded by its header, the answer is the Trajectory line's at once;
  // opened again there, it reads whole in its place until the next
  // answer arrives, like one the reader never folded.
  const then = panelTitled(page, 'Answer');
  click(win, then.querySelector('.collapse-header'));
  assert.deepStrictEqual(seen(page), [
    'Trajectory 7 events',
    'Thinking',
    'open: Message',
    '#compact-live',
  ]);
  click(win, then.querySelector('.collapse-header'));
  assert.deepStrictEqual(seen(page), [
    'Trajectory 6 events',
    'Thinking',
    'open: Message',
    'open: Answer and then?',
    '#compact-live',
  ]);
  askAnswer(page, 'what else?', 'nothing');
  assert.deepStrictEqual(seen(page), [
    'Trajectory 7 events',
    'Thinking',
    'open: Message',
    'open: Answer what else?',
    '#compact-live',
  ]);
  assert.ok(!isDisplayed(win, then));
  // The task ends: every answer is where it was given.
  finishTask(page);
  assert.strictEqual(marks(page), 0);
  assert.strictEqual(laidOut(), 'block');
});

test('the result of a session that ended to continue is under the Trajectory line', () => {
  const page = makePage({stored: 'on'});
  const {win} = page;
  loadMainCss(win);
  startTask(page);
  tool(page, 1);
  assert.deepStrictEqual(shape(page), ['Trajectory 2 events', 'Thinking', '#compact-live']);
  // The session hands the task on to the next one.  Its result is no
  // result of the task, which runs on: the Trajectory line stands for
  // it like the events before it (the Thinking panel no words came
  // into is gone), and for the prompt of the next session once an
  // event follows that.
  nextSession(page, 'One file is read.');
  assert.deepStrictEqual(shape(page), [
    'Trajectory 3 events',
    'Prompt Continue the task',
    '#compact-live',
  ]);
  const handed = page.O.querySelector(':scope > .rc');
  assert.ok(handed.textContent.includes('Status: Continue'), 'setup: the result of the session');
  assert.ok(!isDisplayed(win, handed));
  assert.strictEqual(folded(page).indexOf(handed), 2, 'where it was given, after the events');
  tool(page, 2);
  assert.deepStrictEqual(shape(page), ['Trajectory 5 events', 'Thinking', '#compact-live']);

  // Opened, the line shows it whole, where it was given.
  const line = trajectory(page).querySelector('.collapse-header');
  click(win, line);
  assert.ok(isDisplayed(win, handed));
  assert.strictEqual(handed.querySelector('.rc-body').textContent, 'Status: ContinueOne file is read.');
  click(win, line);
  assert.ok(!isDisplayed(win, handed));

  // A second session that ends so joins the first.  The result that
  // ends the task is the task's: it is in sight when it comes.
  nextSession(page, 'Two files are read.');
  tool(page, 3);
  assert.deepStrictEqual(shape(page), ['Trajectory 8 events', 'Thinking', '#compact-live']);
  send(win, {type: 'result', summary: '<p>All read.</p>', success: true, tabId: page.tabId});
  const results = page.O.querySelectorAll(':scope > .rc');
  assert.strictEqual(results.length, 3);
  assert.ok(!isDisplayed(win, results[0]) && !isDisplayed(win, results[1]));
  assert.ok(isDisplayed(win, results[2]));
  assert.ok(!results[2].classList.contains('compact-folded'));

  // The merged result of the sessions takes the place of every
  // session's own, the ones under the line too.
  send(win, {
    type: 'result',
    summary:
      '<h3>Previous Session 1</h3>\n<p>One file is read.</p>' +
      '\n\n---\n\n<h3>Final Session</h3>\n<p>All read.</p>',
    success: true,
    tabId: page.tabId,
  });
  assert.strictEqual(page.O.querySelectorAll(':scope > .rc').length, 1);
  assert.deepStrictEqual(shape(page).slice(0, 2), ['Trajectory 5 events', 'Read f3.txt']);

  // A task stopped in a later session reads as it does without the
  // mode: its Trajectory holds the events, and the result of the
  // session that ended stands after it.
  const stopped = makePage({stored: 'on'});
  startTask(stopped);
  tool(stopped, 1);
  nextSession(stopped, 'One file is read.');
  tool(stopped, 2);
  send(stopped.win, {type: 'task_stopped', tabId: stopped.tabId});
  send(stopped.win, {type: 'status', running: false, tabId: stopped.tabId});
  assert.strictEqual(marks(stopped), 0);
  assert.deepStrictEqual(outline(stopped.O), [
    'open: Task',
    [
      'Trajectory 4 events',
      ['Prompt do something', 'Read f1.txt', 'Prompt Continue the task', 'Read f2.txt'],
    ],
    'ResultStatus: ContinueOne file is read.',
  ]);
});

test('a complex task goes into the mode with its first progress report, and the menu line follows', () => {
  const page = makePage();
  const {win, tabId, btn} = page;
  startTask(page);
  tool(page, 1);
  // Until its settings arrive a task is not known to be complex: with
  // the Task Info panel closed nothing asks for its update.
  assert.strictEqual(pollCount(page), 0);
  settings(page, {model: 'test-model'});
  // Its settings do not call it simple: its update is asked for,
  // though nothing shows it yet.
  assert.strictEqual(pollCount(page), 1);
  // A reply that holds no report changes nothing, and the page asks on.
  update(page, {content: '', dueAt: page.now + MIN});
  assert.strictEqual(btn.getAttribute('aria-checked'), 'false');
  assert.strictEqual(card(page), null);
  advance(page, POLL_MS);
  assert.strictEqual(pollCount(page), 2);
  // The first report: the task reads in the mode from here, the card
  // tells the report, and the menu line says the mode is on.
  update(page, {content: 'Half of the files are **read**.'});
  assert.strictEqual(btn.getAttribute('aria-checked'), 'true');
  assert.deepStrictEqual(shape(page), [
    'Trajectory 2 events',
    'Thinking',
    '#compact-live',
  ]);
  assert.strictEqual(card(page).report, 'Half of the files are read.');
  assert.deepStrictEqual(card(page).chips, ['test-model']);
  // The switch is this task's: the browser's setting is as it was, and
  // a tab opened beside it reads without the mode.
  assert.strictEqual(win.localStorage.getItem(KEY), null);
  win._testApi.createNewTab();
  assert.strictEqual(btn.getAttribute('aria-checked'), 'false');
  win._testApi.switchToTab(tabId);
  assert.strictEqual(btn.getAttribute('aria-checked'), 'true');
  assert.strictEqual(shape(page).pop(), '#compact-live');

  // The menu line turns the mode off again for this task: a later
  // report leaves it as the reader has it, and nothing asks for one.
  click(win, btn);
  assert.strictEqual(btn.getAttribute('aria-checked'), 'false');
  assert.strictEqual(marks(page), 0);
  update(page, {content: 'Most of the files are read.'});
  assert.strictEqual(btn.getAttribute('aria-checked'), 'false');
  assert.strictEqual(card(page), null);
  const asked = pollCount(page);
  advance(page, MIN);
  assert.strictEqual(pollCount(page), asked);
  // The next task of the tab starts as tasks start, and goes into the
  // mode with its own first report.
  finishTask(page);
  startTask(page);
  assert.strictEqual(card(page), null);
  settings(page, {task_id: 't2'});
  update(page, {content: 'The second task has started.'});
  assert.strictEqual(btn.getAttribute('aria-checked'), 'true');
  assert.strictEqual(card(page).report, 'The second task has started.');
});

test('a simple task, and one the reader took out of the mode, stay as they are', () => {
  // A task the classifier called simple reads without the mode and
  // asks for nothing; with the Task Info panel open its report is
  // that panel's alone.
  const simple = makePage();
  startTask(simple);
  settings(simple, {simple: true});
  assert.strictEqual(pollCount(simple), 0);
  click(simple.win, simple.win.document.getElementById('meta-drawer-btn'));
  assert.strictEqual(pollCount(simple), 1);
  update(simple, {content: 'Nearly done.'});
  assert.strictEqual(simple.btn.getAttribute('aria-checked'), 'false');
  assert.strictEqual(card(simple), null);
  assert.strictEqual(
    simple.win.document.getElementById('meta-info-content').textContent.trim(),
    'Nearly done.',
  );

  // The reader turned the mode on and off again before the first
  // report: the task is theirs to read, and its report changes nothing.
  const own = makePage();
  startTask(own);
  click(own.win, own.btn);
  click(own.win, own.btn);
  const asked = pollCount(own);
  settings(own, {});
  assert.strictEqual(pollCount(own), asked);
  update(own, {content: 'Half of the files are read.'});
  assert.strictEqual(own.btn.getAttribute('aria-checked'), 'false');
  assert.strictEqual(card(own), null);

  // With the mode on from the start there is nothing to switch.
  const on = makePage({stored: 'on'});
  startTask(on);
  settings(on, {});
  update(on, {content: 'Half of the files are read.'});
  assert.strictEqual(on.btn.getAttribute('aria-checked'), 'true');
  assert.strictEqual(card(on).report, 'Half of the files are read.');

  // A simple task that takes the tab over from a complex one still
  // waiting for its first report asks for nothing: the settings of
  // the task it replaced do not speak for it.
  const taken = makePage();
  startTask(taken);
  settings(taken, {});
  assert.strictEqual(pollCount(taken), 1);
  replaceTask(taken);
  assert.strictEqual(pollCount(taken), 1);
  settings(taken, {task_id: 't2', simple: true});
  advance(taken, MIN);
  assert.strictEqual(pollCount(taken), 1);
});

test('a report that came before the settings takes a complex task into the mode with them', () => {
  // A page that joins a running task with the Task Info panel open
  // has its first poll answered before the transcript is replayed:
  // the report is on hand when the settings say the task is complex.
  const page = makePage();
  const {win, btn} = page;
  startTask(page);
  click(win, win.document.getElementById('meta-drawer-btn'));
  update(page, {content: 'Half of the files are read.'});
  assert.strictEqual(btn.getAttribute('aria-checked'), 'false');
  assert.strictEqual(card(page), null);
  settings(page, {});
  assert.strictEqual(btn.getAttribute('aria-checked'), 'true');
  assert.strictEqual(card(page).report, 'Half of the files are read.');

  // Settings that call the task simple leave it as it is.
  const simple = makePage();
  startTask(simple);
  click(simple.win, simple.win.document.getElementById('meta-drawer-btn'));
  update(simple, {content: 'Nearly done.'});
  settings(simple, {simple: true});
  assert.strictEqual(simple.btn.getAttribute('aria-checked'), 'false');
  assert.strictEqual(card(simple), null);
});

test('a report that arrives while a file is shown takes the chat into the mode', () => {
  const page = makePage();
  const {win, tabId, btn} = page;
  startTask(page);
  tool(page, 1);
  send(win, {
    type: 'fileContent',
    name: 'a.md',
    path: '/w/a.md',
    content: '<h1>a</h1>',
    tabId,
  });
  assert.notStrictEqual(win._testApi.getActiveTabId(), tabId, 'setup: the file is shown');
  // The settings of the chat's task arrive behind the file: its update
  // is asked for all the same.
  settings(page, {});
  assert.strictEqual(pollCount(page), 1);
  update(page, {content: 'Half of the files are read.'});
  assert.strictEqual(btn.getAttribute('aria-checked'), 'true');
  assert.strictEqual(marks(page), 0, 'no view while the file is shown');
  // Back in the chat the task reads in the mode.
  win._testApi.switchToTab(tabId);
  assert.deepStrictEqual(shape(page), [
    'Trajectory 2 events',
    'Thinking',
    '#compact-live',
  ]);
  assert.strictEqual(card(page).report, 'Half of the files are read.');
});

test('in the mobile layout every task starts in the mode', () => {
  // Whatever the browser kept: the setting is for the wider layout.
  for (const stored of [undefined, 'off']) {
    const page = makePage({layout: 'mobile', stored});
    const {win, btn} = page;
    assert.ok(!win.document.body.classList.contains('remote-desktop'), 'setup: a narrow window');
    assert.strictEqual(btn.getAttribute('aria-checked'), 'true');
    startTask(page);
    assert.deepStrictEqual(shape(page), ['Prompt do something', '#compact-live']);
    tool(page, 1);
    assert.deepStrictEqual(shape(page), [
      'Trajectory 2 events',
      'Thinking',
      '#compact-live',
    ]);
    // The menu line turns it off for the task on screen.
    click(win, btn);
    assert.strictEqual(btn.getAttribute('aria-checked'), 'false');
    assert.strictEqual(marks(page), 0);
    // The next task starts in the mode again, and so does a new tab.
    finishTask(page);
    startTask(page);
    assert.strictEqual(btn.getAttribute('aria-checked'), 'true');
    assert.deepStrictEqual(shape(page), ['Prompt do something', '#compact-live']);
    click(win, btn);
    win._testApi.createNewTab();
    assert.strictEqual(btn.getAttribute('aria-checked'), 'true');
  }

  // A window made wide reads as the browser's setting has it, and in
  // the mode again once it is narrow.
  const page = makePage({layout: 'mobile'});
  const {win, btn} = page;
  startTask(page);
  tool(page, 1);
  const compact = ['Trajectory 2 events', 'Thinking', '#compact-live'];
  assert.deepStrictEqual(shape(page), compact);
  page.widen(true);
  assert.ok(win.document.body.classList.contains('remote-desktop'), 'setup: a wide window');
  assert.strictEqual(btn.getAttribute('aria-checked'), 'false');
  assert.strictEqual(marks(page), 0);
  page.widen(false);
  assert.strictEqual(btn.getAttribute('aria-checked'), 'true');
  assert.deepStrictEqual(shape(page), compact);
  // A task the reader took out of the mode stays out, whatever the
  // width of the window.
  click(win, btn);
  page.widen(true);
  page.widen(false);
  assert.strictEqual(btn.getAttribute('aria-checked'), 'false');
  assert.strictEqual(marks(page), 0);

  // A window that starts wide starts its tasks as the setting has it.
  const wide = makePage({layout: 'desktop'});
  assert.strictEqual(wide.btn.getAttribute('aria-checked'), 'false');
  startTask(wide);
  assert.strictEqual(marks(wide), 0);
});

test("the card's refresh button has the progress report written anew", () => {
  const page = makePage({stored: 'on'});
  const {win} = page;
  loadMainCss(win);
  startTask(page);
  const live = win.document.getElementById('compact-live');
  const refresh = live.querySelector('.compact-live-refresh');
  // The button ends the head of the card, with Task Info's refresh
  // icon.
  assert.strictEqual(refresh.parentNode, live.firstElementChild);
  assert.strictEqual(refresh, live.firstElementChild.lastElementChild);
  assert.strictEqual(refresh.getAttribute('aria-label'), 'Refresh task progress');
  assert.strictEqual(
    refresh.innerHTML,
    win.document.getElementById('meta-info-refresh').innerHTML,
  );
  assert.strictEqual(win.getComputedStyle(refresh).marginLeft, 'auto');
  assert.strictEqual(lastPoll(page).refresh, false, 'the card asks for the report on hand');
  // A click has the daemon write the report now.
  click(win, refresh);
  assert.strictEqual(pollCount(page), 2);
  assert.strictEqual(lastPoll(page).refresh, true);
  // While it is written the button turns and takes no click.
  update(page, {content: 'Half of the files are read.', running: true});
  assert.ok(refresh.disabled);
  assert.ok(refresh.classList.contains('spinning'));
  assert.strictEqual(card(page).report, 'Half of the files are read.');
  update(page, {content: 'All of the files are read.'});
  assert.ok(!refresh.disabled);
  assert.ok(!refresh.classList.contains('spinning'));
  assert.strictEqual(card(page).report, 'All of the files are read.');
});

// How often the open Timeline line asks for its chart (COMPACT_TIMELINE_MS).
const TIMELINE_MS = 30000;
const LOADING = 'Loading\u2026';
const NO_TIMELINE =
  'This task has started no sub-agents yet. The timeline shows one bar for ' +
  'each of them.';

/** The header of the Timeline line on screen. */
function timelineHeader(page) {
  return timeline(page).querySelector('.collapse-header');
}

/** The requests for a task's timeline the page has posted, oldest first. */
function timelineAsks(page) {
  return ofType(page.posted, 'getTaskTimeline');
}

/** Hide the page (its browser tab is in the background), or show it again. */
function setHidden(page, hidden) {
  Object.defineProperty(page.win.document, 'hidden', {
    configurable: true,
    get: () => hidden,
  });
}

/** The page's last request for a timeline. */
function lastTimelineAsk(page) {
  const asks = timelineAsks(page);
  assert.ok(asks.length, 'a timeline was asked for');
  return asks[asks.length - 1];
}

/** The daemon's answer to the timeline request *ask*: *fields* (`svg`, `error`). */
function drawn(page, ask, fields) {
  send(
    page.win,
    Object.assign({type: 'taskTimeline', taskId: ask.taskId, token: ask.token}, fields),
  );
}

/**
 * What the Timeline line holds: the SVG of the chart its picture
 * shows, or the words of its note.
 */
function chart(page) {
  const body = timeline(page).querySelector('.compact-timeline-b');
  const img = body.querySelector('img');
  if (!img) return body.textContent;
  const [scheme, b64] = img.getAttribute('src').split(',');
  assert.strictEqual(scheme, 'data:image/svg+xml;base64');
  return Buffer.from(b64, 'base64').toString('utf8');
}

/** An event of the running task that tells its id, as the daemon's do. */
function named(page, taskId, tabId) {
  send(page.win, {
    type: 'tool_call',
    name: 'Read',
    path: 'named.txt',
    tabId: tabId || page.tabId,
    taskId,
  });
}

test("the Timeline line opens to the chart of the task's sub-agents, drawn anew every half minute", () => {
  const page = makePage({stored: 'on'});
  const {win} = page;
  loadMainCss(win);
  startTask(page);
  tool(page, 1);
  const line = timeline(page);
  const hdr = timelineHeader(page);
  const body = line.querySelector('.compact-timeline-b');
  // Folded, it is the line of a tool call after the current event's:
  // no panel of the task, so no pass over the panels folds or copies it.
  assert.strictEqual(row(line), 'Timeline');
  assert.strictEqual(line.previousElementSibling, panelTitled(page, 'Thinking'));
  assert.strictEqual(hdr.className, 'tc-h collapse-header');
  assert.strictEqual(hdr.firstElementChild.className, 'tc-h-name');
  assert.strictEqual(line.className, 'compact-timeline collapsed');
  assert.strictEqual(hdr.getAttribute('role'), 'button');
  assert.strictEqual(hdr.getAttribute('aria-expanded'), 'false');
  assert.ok(!isDisplayed(win, body), 'folded: no chart in sight');
  assert.deepStrictEqual(timelineAsks(page), [], 'and none asked for');

  // Opened before the task has told its id, it waits for the id.
  click(win, hdr);
  assert.strictEqual(row(line), 'open: Timeline');
  assert.strictEqual(hdr.getAttribute('aria-expanded'), 'true');
  assert.ok(isDisplayed(win, body));
  assert.strictEqual(chart(page), LOADING);
  assert.deepStrictEqual(timelineAsks(page), []);
  named(page, 't1');
  const first = lastTimelineAsk(page);
  assert.deepStrictEqual(plain(timelineAsks(page)), [
    {type: 'getTaskTimeline', taskId: 't1', token: first.token},
  ]);
  assert.strictEqual(chart(page), LOADING);

  // The chart is a picture of the SVG the daemon drew.  An answer to
  // no request of the line's is dropped.
  drawn(page, {taskId: 't1', token: 'timeline-0'}, {svg: '<svg>stale</svg>'});
  assert.strictEqual(chart(page), LOADING);
  drawn(page, first, {svg: '<svg><title>r\u00e9sum\u00e9</title></svg>'});
  assert.strictEqual(chart(page), '<svg><title>r\u00e9sum\u00e9</title></svg>');
  const img = body.querySelector('img');
  assert.strictEqual(img.className, 'compact-timeline-img');
  assert.strictEqual(img.alt, 'Timeline of the sub-agents of the task');

  // Half a minute later it is asked for anew; the chart on hand stays
  // until the answer is in, which the same picture then shows.
  advance(page, TIMELINE_MS - 1000);
  assert.strictEqual(timelineAsks(page).length, 1);
  advance(page, 1000);
  const second = lastTimelineAsk(page);
  assert.strictEqual(timelineAsks(page).length, 2);
  assert.notStrictEqual(second.token, first.token);
  assert.strictEqual(second.taskId, 't1');
  drawn(page, first, {svg: '<svg>late</svg>'});
  assert.strictEqual(chart(page), '<svg><title>r\u00e9sum\u00e9</title></svg>');
  drawn(page, second, {svg: '<svg>two bars</svg>'});
  assert.strictEqual(chart(page), '<svg>two bars</svg>');
  assert.strictEqual(body.querySelector('img'), img);

  // A task with no sub-agent, and a chart that could not be drawn,
  // are told in words; the next chart is a picture again.
  advance(page, TIMELINE_MS);
  drawn(page, lastTimelineAsk(page), {svg: ''});
  assert.strictEqual(chart(page), NO_TIMELINE);
  assert.strictEqual(body.firstElementChild.className, 'lazy-note');
  advance(page, TIMELINE_MS);
  drawn(page, lastTimelineAsk(page), {error: 'Failed to draw the timeline: no disk'});
  assert.strictEqual(chart(page), 'Failed to draw the timeline: no disk');
  advance(page, TIMELINE_MS);
  drawn(page, lastTimelineAsk(page), {svg: '<svg>three bars</svg>'});
  assert.strictEqual(chart(page), '<svg>three bars</svg>');
  assert.strictEqual(timelineAsks(page).length, 5);

  // Folded from the keyboard, it asks no more, and an answer still on
  // its way is dropped.  The line stays where it is as events come.
  const last = lastTimelineAsk(page);
  hdr.dispatchEvent(new win.KeyboardEvent('keydown', {key: 'Enter', bubbles: true}));
  assert.strictEqual(row(line), 'Timeline');
  assert.strictEqual(hdr.getAttribute('aria-expanded'), 'false');
  assert.ok(!isDisplayed(win, body));
  drawn(page, last, {svg: '<svg>unseen</svg>'});
  tool(page, 2);
  advance(page, 2 * TIMELINE_MS);
  assert.strictEqual(timelineAsks(page).length, 5);
  assert.deepStrictEqual(shape(page), ['Trajectory 4 events', 'Thinking', '#compact-live']);

  // Opened again it shows the chart it had of the task and asks for
  // the one of now at once.
  click(win, hdr);
  assert.strictEqual(chart(page), '<svg>three bars</svg>');
  assert.strictEqual(timelineAsks(page).length, 6);
  assert.strictEqual(lastTimelineAsk(page).taskId, 't1');
});

// W2 audit 2026-12-13: only the answer to the last request was shown,
// so a chart that took longer to draw than the half minute between two
// requests was dropped every time and the line said "Loading" for as
// long as the task ran.
test('a chart that takes longer than half a minute to draw is shown; one older than the chart on screen is not', () => {
  const page = makePage({stored: 'on'});
  const {win} = page;
  startTask(page);
  named(page, 't1');
  const hdr = timelineHeader(page);
  click(win, hdr);
  // Each answer comes after the next request went out.
  const first = lastTimelineAsk(page);
  advance(page, TIMELINE_MS + 1000);
  const second = lastTimelineAsk(page);
  // A token the page did not write is no answer, even one that ends
  // in the count of a request that is out: it took that request's
  // turn, and the answer to it was dropped.
  const count = first.token.slice('timeline-'.length);
  for (const token of ['unasked!-' + count, 'timeline-0' + count, 'timeline-' + count + '.5'])
    drawn(page, {taskId: 't1', token}, {error: 'unasked'});
  drawn(page, first, {svg: '<svg>one bar</svg>'});
  assert.strictEqual(chart(page), '<svg>one bar</svg>', 'BUG - the slow chart was dropped');
  advance(page, TIMELINE_MS);
  const third = lastTimelineAsk(page);
  drawn(page, second, {svg: '<svg>two bars</svg>'});
  assert.strictEqual(chart(page), '<svg>two bars</svg>');

  // An answer a later one overtook does not take the chart back in
  // time, and an answer to no request of the page is no chart of it.
  advance(page, TIMELINE_MS);
  drawn(page, lastTimelineAsk(page), {svg: '<svg>four bars</svg>'});
  for (const ask of [third, {token: 'timeline-999'}, {}])
    drawn(page, ask, {svg: '<svg>not the newest</svg>'});
  assert.strictEqual(chart(page), '<svg>four bars</svg>');

  // Nor is the answer to a request from before the line was folded
  // shown, or one for the task before once another took the tab.
  advance(page, TIMELINE_MS);
  const beforeFold = lastTimelineAsk(page);
  click(win, hdr);
  click(win, hdr);
  drawn(page, beforeFold, {svg: '<svg>before the fold</svg>'});
  assert.strictEqual(chart(page), '<svg>four bars</svg>');
  const taskBefore = lastTimelineAsk(page);
  replaceTask(page);
  named(page, 't2');
  click(win, timelineHeader(page));
  drawn(page, taskBefore, {svg: '<svg>the task before</svg>'});
  assert.strictEqual(chart(page), LOADING);
  drawn(page, lastTimelineAsk(page), {svg: '<svg>the new task</svg>'});
  assert.strictEqual(chart(page), '<svg>the new task</svg>');
});

test('the Timeline line is the transcript on screen\'s: it goes with the tab, the mode and the task', () => {
  const page = makePage({stored: 'on'});
  const {win, tabId, btn} = page;
  const api = win._testApi;
  startTask(page);
  named(page, 't1');
  click(win, timelineHeader(page));
  drawn(page, lastTimelineAsk(page), {svg: '<svg>first tab</svg>'});
  assert.strictEqual(timelineAsks(page).length, 1);

  // Another tab: no task runs there, so no line, and the chart of the
  // tab that left is asked for no more.
  api.createNewTab();
  const second = api.getActiveTabId();
  assert.strictEqual(timeline(page), null);
  advance(page, TIMELINE_MS);
  assert.strictEqual(timelineAsks(page).length, 1);
  // Its own task has the line folded, though the first tab's is open.
  startTask(page, second);
  named(page, 't2', second);
  assert.strictEqual(row(timeline(page)), 'Timeline');
  advance(page, TIMELINE_MS);
  assert.strictEqual(timelineAsks(page).length, 1);
  // Opened there, it holds nothing of the first tab's task.
  click(win, timelineHeader(page));
  assert.strictEqual(chart(page), LOADING);
  assert.strictEqual(lastTimelineAsk(page).taskId, 't2');
  drawn(page, lastTimelineAsk(page), {svg: '<svg>second tab</svg>'});

  // Back in the first tab the line is open as the reader left it, and
  // asks for that task's chart at once.
  api.switchToTab(tabId);
  assert.strictEqual(row(timeline(page)), 'open: Timeline');
  assert.strictEqual(chart(page), LOADING);
  assert.strictEqual(timelineAsks(page).length, 3);
  const back = lastTimelineAsk(page);
  assert.strictEqual(back.taskId, 't1');
  assert.ok(!('machine' in back), 'a task of this machine is asked of this daemon');
  drawn(page, back, {svg: '<svg>first tab</svg>'});

  // The mode turned off takes the line away; turned on again the line
  // is open as it was, with the chart it had, and asks at once.
  click(win, btn);
  assert.strictEqual(timeline(page), null);
  advance(page, TIMELINE_MS);
  assert.strictEqual(timelineAsks(page).length, 3);
  click(win, btn);
  assert.strictEqual(row(timeline(page)), 'open: Timeline');
  assert.strictEqual(chart(page), '<svg>first tab</svg>');
  assert.strictEqual(timelineAsks(page).length, 4);

  // So it is after Save chat's copy, which holds nothing of the line,
  // and after a file was shown in the chat's place.
  const msg = shareWithTasks(page, []);
  assert.ok(!msg.html.includes('Timeline'));
  assert.strictEqual(chart(page), '<svg>first tab</svg>');
  assert.strictEqual(timelineAsks(page).length, 5);
  send(win, {type: 'fileContent', name: 'a.md', path: '/w/a.md', content: '<h1>a</h1>', tabId});
  assert.strictEqual(timeline(page), null);
  advance(page, TIMELINE_MS);
  assert.strictEqual(timelineAsks(page).length, 5);
  api.switchToTab(tabId);
  assert.strictEqual(chart(page), '<svg>first tab</svg>');
  assert.strictEqual(timelineAsks(page).length, 6);

  // A task that runs on another machine is asked of that machine.
  send(win, {type: 'tabMachine', tabId, machine: 'gpu-box'});
  advance(page, TIMELINE_MS);
  assert.strictEqual(lastTimelineAsk(page).machine, 'gpu-box');
  assert.strictEqual(timelineAsks(page).length, 7);

  // While the daemon is away nothing is asked, nor while nobody looks
  // at the page: the first request after that asks again.
  send(win, {type: 'daemonStatus', connected: false});
  advance(page, 2 * TIMELINE_MS);
  assert.strictEqual(timelineAsks(page).length, 7);
  send(win, {type: 'daemonStatus', connected: true});
  advance(page, TIMELINE_MS);
  assert.strictEqual(timelineAsks(page).length, 8);
  setHidden(page, true);
  advance(page, 2 * TIMELINE_MS);
  assert.strictEqual(timelineAsks(page).length, 8);
  setHidden(page, false);
  advance(page, TIMELINE_MS);
  assert.strictEqual(timelineAsks(page).length, 9);

  // A task that takes the tab starts with the line folded, and the
  // end of a task takes the line with the card.
  replaceTask(page);
  assert.strictEqual(row(timeline(page)), 'Timeline');
  named(page, 't3');
  click(win, timelineHeader(page));
  assert.strictEqual(chart(page), LOADING);
  assert.strictEqual(lastTimelineAsk(page).taskId, 't3');
  assert.strictEqual(timelineAsks(page).length, 10);
  finishTask(page);
  assert.strictEqual(timeline(page), null);
  assert.strictEqual(card(page), null);
  advance(page, 2 * TIMELINE_MS);
  assert.strictEqual(timelineAsks(page).length, 10);
});

report('compactMode');
