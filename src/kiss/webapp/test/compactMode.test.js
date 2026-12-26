// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// Compact mode of the chat transcript (media/main.js, compactSweep).
// With the mode on, a running task reads, under its text, as four
// things: the Timeline line, the Live card, which says of a running
// task the time it has run and has left, with a bar, its model, steps
// and cost, and its progress report, then the one line of its
// Trajectory panel ("Trajectory 41 events") and the one line of its
// current event.  The Timeline line opens to the chart of the task's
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
// the answer to the last `/ask` reads whole above the card, and the
// card's refresh button has the progress report written anew.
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
  recordTimers,
  fireTimers,
} = require('./simplify2_harness');
const {makeRunner} = require('./ui_antipattern_harness');
const {lastPoll, replyToPoll, pollCount} = require('./remote_drawer_helpers');
const {shareWithTasks} = require('./share_helpers');
const {
  openWindows,
  KEY,
  MIN,
  makePage,
  startTask,
  finishTask,
  advance,
  tool,
  named,
  setHidden,
  askCall,
  ask,
  askDone,
  answer,
  row,
  outOfSight,
  timeline,
  taskInfo,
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

function rows(root) {
  return Array.from(root.children, row);
}

/** A click on the header of the Task Info line on screen: it opens, or folds. */
function toggleInfo(page) {
  click(page.win, taskInfo(page).querySelector(':scope > .collapse-header'));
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
 * the rows it holds.  The lines of the chat (Task Info, Timeline,
 * Artifacts) and the Live card are no part of it: where they stand
 * is checked by `inSight`.
 */
function outline(root) {
  return Array.from(root.children)
    .filter(el => !el.matches('.chat-line, #compact-live'))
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

/**
 * Answer the page's last poll with a task update of *fields*.  The
 * daemon names the task the update is of: `t1`, the one `settings`
 * names, unless *fields* names another.
 */
function update(page, fields) {
  replyToPoll(
    page.win,
    lastPoll(page),
    Object.assign(
      {sig: 'sig-' + page.now, updatedAt: page.now, taskId: 't1'},
      fields,
    ),
  );
}

test('the "..." menu ends in a Compact mode line that turns the mode on and off', () => {
  // A new browser: the mode is on by default.
  const page = makePage({stored: null});
  const {btn, win} = page;
  assert.strictEqual(win.document.getElementById('more-menu').lastElementChild, btn);
  assert.strictEqual(btn.getAttribute('role'), 'menuitemcheckbox');
  assert.strictEqual(
    btn.querySelector('.more-item-label').textContent,
    'Compact mode',
  );
  assert.strictEqual(btn.getAttribute('aria-checked'), 'true', 'on at first');
  assert.strictEqual(win.localStorage.getItem(KEY), null);
  click(win, btn);
  assert.strictEqual(btn.getAttribute('aria-checked'), 'false');
  assert.strictEqual(win.localStorage.getItem(KEY), 'off');
  click(win, btn);
  assert.strictEqual(btn.getAttribute('aria-checked'), 'true');
  assert.strictEqual(win.localStorage.getItem(KEY), 'on');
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
  assert.strictEqual(btn.getAttribute('aria-checked'), 'true', 'on by default');
  click(win, btn);
  assert.strictEqual(btn.getAttribute('aria-checked'), 'false');
  click(win, btn);
  assert.strictEqual(btn.getAttribute('aria-checked'), 'true');
  startTask(page);
  tool(page, 1);
  assert.deepStrictEqual(shape(page), [
    '#compact-live',
    'Trajectory 2 events',
    'Thinking',
  ]);
  click(win, btn);
  assert.strictEqual(btn.getAttribute('aria-checked'), 'false');
  assert.strictEqual(card(page), null);
});

test('a running task reads as the Live card, its Trajectory line and its current event', () => {
  const page = makePage({stored: 'on'});
  const {win, tabId} = page;
  startTask(page);
  // The first event: nothing is folded yet, the card stands above it.
  assert.deepStrictEqual(shape(page), ['#compact-live', 'Prompt do something']);
  assert.strictEqual(pollCount(page), 1, 'the card asks once as it comes');
  send(win, {type: 'thinking_start', tabId});
  send(win, {type: 'thinking_delta', text: 'planning the work', tabId});
  // The line of the current event follows the words streamed into it.
  assert.deepStrictEqual(shape(page), [
    '#compact-live',
    'Trajectory 1 event',
    'Thinking planning the work',
  ]);
  send(win, {
    type: 'tool_call',
    name: 'Bash',
    command: 'ls',
    description: 'list files',
    tabId,
  });
  assert.deepStrictEqual(shape(page), [
    '#compact-live',
    'Trajectory 2 events',
    'Bash list files',
  ]);
  // In the Trajectory the Thinking panel is open again, as it is
  // without the mode: only its time as the current event folded it.
  assert.deepStrictEqual(inside(page), ['Prompt do something', 'open: Thinking']);
  send(win, {type: 'tool_result', name: 'Bash', content: 'a.txt', tabId});
  assert.deepStrictEqual(shape(page), [
    '#compact-live',
    'Trajectory 3 events',
    'Thinking',
  ]);
  say(page, 'Now the second file.');
  tool(page, 1);
  assert.deepStrictEqual(shape(page), [
    '#compact-live',
    'Trajectory 5 events',
    'Thinking',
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
    page.O.querySelector(':scope > #compact-live'),
    'the Trajectory line stands right after the Live card',
  );

  // The result of the task ends the view: its text, its Trajectory
  // and its result, as without the mode.  The Task Info line stays,
  // under the Trajectory, with the lines of a task that is over.
  send(win, {type: 'result', summary: '<p>done</p>', success: true, tabId});
  const over = () => {
    const all = inSight(page);
    assert.strictEqual(all.length, 3);
    assert.strictEqual(row(all[1]), 'Trajectory 5 events');
    assert.ok(all[2].classList.contains('rc'), 'the result follows');
    assert.strictEqual(taskInfo(page).previousElementSibling, traj);
    assert.strictEqual(timeline(page).previousElementSibling, taskInfo(page));
    assert.strictEqual(trajectory(page), traj, 'the same Trajectory panel');
    assert.strictEqual(card(page), null, 'the card goes with the view');
    assert.ok(!page.O.classList.contains('compact-mode'));
    return page.O.innerHTML;
  };
  const answered = over();
  assert.ok(win.document.body.classList.contains('task-running'), 'the task runs on');
  // What the daemon says before the task ends does not bring the view
  // back, and the end of the task changes nothing in the transcript.
  send(win, {type: 'usage_info', total_tokens: 10, cost: '$0.0100', tabId});
  assert.strictEqual(over(), answered);
  // Nor does a look at another chat: the tab comes back with the
  // same rows (its Time row is the restore's own).
  win._testApi.createNewTab();
  win._testApi.switchToTab(tabId);
  over();
  send(win, {type: 'task_done', tabId});
  send(win, {type: 'status', running: false, tabId});
  over();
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
  // The budget is changed while the task runs: the daemon publishes
  // the task's settings again, and the card follows at once.
  send(win, {
    type: 'task_settings',
    tabId,
    settings: {model: 'test-model', max_budget: 50, task_id: 't1'},
  });
  assert.deepStrictEqual(card(page).chips, ['test-model', '1 step', '$0.50 of $50']);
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

/** The picture requests the page has posted, oldest first. */
function pictureAsks(page) {
  return ofType(page.posted, 'openFile').filter(m => /^img-\d+$/.test(m.token));
}

/** The daemon's answer to the picture request *ask*: a PNG of *base64*. */
function pictureSent(page, ask, base64) {
  send(page.win, {
    type: 'fileContent',
    path: '/w/' + ask.path,
    name: ask.path,
    tabId: ask.tabId,
    token: ask.token,
    binary: true,
    mime: 'image/png',
    base64,
  });
}

// P256-5 / P256-8 audit 2026-12-21: the card kept the picture of the
// tab before when the next tab's report had the same markup, and every
// report's pictures were read twice, for the card and for Task Info.
test("the report's pictures are read once for the card and Task Info, and anew for each tab", () => {
  const page = makePage({stored: 'on'});
  const {win, tabId} = page;
  const plot = '<p><img src="plot.png" alt="Plot"></p>';
  const cardImg = () => win.document.querySelector('#compact-live img');
  startTask(page);
  send(win, {type: 'task_settings', tabId, settings: {task_id: 't1'}});
  advance(page, 1000);
  update(page, {content: plot});
  const asks = pictureAsks(page);
  assert.strictEqual(asks.length, 1, 'BUG - each view read the picture');
  assert.deepStrictEqual([asks[0].path, asks[0].tabId], ['plot.png', tabId]);
  pictureSent(page, asks[0], 'AAAA');
  const views = Array.from(win.document.querySelectorAll('img[alt="Plot"]'));
  assert.strictEqual(views.length, 2);
  for (const img of views)
    assert.strictEqual(img.getAttribute('src'), 'data:image/png;base64,AAAA');

  // Another tab's report of the same markup names that task's file:
  // the card shows no picture of the first tab's while it is read.
  win._testApi.createNewTab();
  const second = win._testApi.getActiveTabId();
  startTask(page, second);
  send(win, {type: 'task_settings', tabId: second, settings: {task_id: 't2'}});
  advance(page, 1000);
  update(page, {content: plot, taskId: 't2'});
  const ask = pictureAsks(page)[1];
  assert.strictEqual(pictureAsks(page).length, 2);
  assert.strictEqual(ask.tabId, second);
  assert.strictEqual(cardImg().getAttribute('src'), null, "BUG - the first tab's picture");
  pictureSent(page, ask, 'BBBB');
  assert.strictEqual(cardImg().getAttribute('src'), 'data:image/png;base64,BBBB');

  // Back on the first tab its kept report, of the same markup, shows
  // its own picture in both views, never the second tab's.
  win._testApi.switchToTab(tabId);
  assert.notStrictEqual(
    cardImg().getAttribute('src'),
    'data:image/png;base64,BBBB',
    "BUG - the card kept the second tab's picture",
  );
  const back = pictureAsks(page).slice(-1)[0];
  assert.strictEqual(pictureAsks(page).length, 3);
  assert.strictEqual(back.tabId, tabId);
  pictureSent(page, back, 'CCCC');
  for (const img of win.document.querySelectorAll('img[alt="Plot"]'))
    assert.strictEqual(img.getAttribute('src'), 'data:image/png;base64,CCCC');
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
  assert.strictEqual(pollCount(page), 0, 'the folded Task Info line polls nothing');
  assert.ok(!page.O.classList.contains('compact-mode'));
  // A summary call finds no Trajectory panel to settle.
  summary(page);
  const all = shape(page);
  assert.deepStrictEqual(all, ['summary (click to expand)', 'open: Thinking']);
  finishTask(page);
  assert.deepStrictEqual(rows(page.O).slice(0, 2), ['open: Task', 'Trajectory 1 event']);

  // The Task Info line the reader opens asks for the running task's
  // update once (how the line polls is in chatLines.test.js).
  const open = makePage();
  startTask(open);
  toggleInfo(open);
  assert.strictEqual(pollCount(open), 1);
  toggleInfo(open);
  // The task that starts in the tab after it has a line of its own,
  // folded: its update is asked for once the reader opens that line.
  finishTask(open);
  startTask(open);
  assert.ok(taskInfo(open).classList.contains('collapsed'));
  advance(open, MIN);
  assert.strictEqual(pollCount(open), 1);
  toggleInfo(open);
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
    '#compact-live',
    'Trajectory 4 events',
    'Thinking',
  ]);
  assert.ok(pollCount(page) > 0, 'the card that came on screen polls');
  // Off again at once: the transcript is the one the mode found.
  click(win, btn);
  assert.deepStrictEqual(outline(page.O), plain);
  click(win, btn);
  say(page, 'Next the third file.');
  assert.deepStrictEqual(shape(page), [
    '#compact-live',
    'Trajectory 4 events',
    'Thinking Next the third file.',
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
    '#compact-live',
    'Trajectory 1 event',
    'Thinking',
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
    '#compact-live',
    'Trajectory 2 events',
    'Thinking',
    'open: Message',
    'open: Message',
  ]);
  assert.strictEqual(
    page.O.querySelectorAll(':scope > .steer-waiting .steer-actions').length,
    2,
  );
  tool(page, 2);
  assert.deepStrictEqual(shape(page), [
    '#compact-live',
    'Trajectory 3 events',
    'open: Message',
    'open: Message',
    'Thinking',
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
    '#compact-live',
    'Trajectory 6 events',
    'Thinking',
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
    '#compact-live',
    'Trajectory 2 events',
    'Thinking',
    'open: Answer why?',
  ]);
  tool(page, 2);
  // The user opens the line of a tool that runs, to watch it.
  send(win, {type: 'tool_call', name: 'Bash', command: 'make', description: 'build', tabId});
  const bash = panelTitled(page, 'Bash');
  click(win, bash.querySelector('.collapse-header'));
  send(win, {type: 'tool_result', name: 'Bash', content: 'built', tabId});
  tool(page, 3);
  assert.deepStrictEqual(shape(page), [
    '#compact-live',
    'Trajectory 4 events',
    'open: Answer why?',
    'open: Bash',
    'Thinking',
  ]);
  // Folded by their headers, they go with the next event, each to
  // where it stood.
  click(win, panelTitled(page, 'Answer').querySelector('.collapse-header'));
  click(win, bash.querySelector('.collapse-header'));
  tool(page, 4);
  assert.deepStrictEqual(shape(page), [
    '#compact-live',
    'Trajectory 7 events',
    'Thinking',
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
    '#compact-live',
    'Trajectory 2 events',
    'Thinking',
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
    '#compact-live',
    'Trajectory 3 events',
    'open: Failed',
    'Thinking',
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
  assert.deepStrictEqual(shape(page), ['#compact-live', 'summary (click to expand)']);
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
    '#compact-live',
    'Trajectory 1 event',
    'Thinking',
  ]);
  // The next summary reaches back to the first, which the line stands for.
  tool(page, 3);
  summary(page);
  assert.deepStrictEqual(shape(page), [
    '#compact-live',
    'Trajectory 2 events',
    'Thinking',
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
    '#compact-live',
    'open: Trajectory',
    'summary (click to expand)',
    'Thinking',
  ]);
  // It says nothing of the task that takes the tab next, even one that
  // starts while the mode is off: that task's line is folded.
  click(open.win, open.btn);
  replaceTask(open);
  click(open.win, open.btn);
  tool(open, 2);
  assert.deepStrictEqual(shape(open), [
    '#compact-live',
    'Trajectory 2 events',
    'Thinking',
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
    '#compact-live',
    'Trajectory 1 event',
    'open: Message',
    'open: Message',
    'Thinking',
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
  assert.strictEqual(opened[1], 'open: Trajectory');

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
  assert.deepStrictEqual(shape(page), ['#compact-live', 'Trajectory 2 events', 'Thinking']);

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
    '#compact-live',
    'open: Trajectory',
    'summary (click to expand)',
    'Read f4.txt',
    'Thinking',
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
  const ended = inSight(page);
  assert.strictEqual(row(ended[1]), 'Trajectory 2 events');
  assert.ok(ended[2].classList.contains('rc'), 'the result follows');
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
  // No event stands outside the Trajectory: its line follows the card.
  assert.deepStrictEqual(shape(page), ['#compact-live', 'Trajectory 3 events']);
  tool(page, 2);
  assert.deepStrictEqual(shape(page), [
    '#compact-live',
    'Trajectory 3 events',
    'Thinking',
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
    '#compact-live',
    'Trajectory 5 events',
    'Thinking',
  ]);
  send(win, {type: 'tool_call', name: 'summary', description: 'Two files.', tabId});
  assert.deepStrictEqual(shape(page), [
    '#compact-live',
    'Trajectory 3 events',
    'summary (click to expand)',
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
    '#compact-live',
    'Trajectory 2 events',
    'Read f2.txt',
  ]);
  // The live stream goes on where the stored events ended.
  send(win, {type: 'tool_result', name: 'Read', content: 'data', tabId});
  assert.deepStrictEqual(shape(page), [
    '#compact-live',
    'Trajectory 3 events',
    'Thinking',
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
  assert.deepStrictEqual(view.slice(0, 3), [
    '#compact-live',
    'open: Trajectory',
    'Prompt do something',
  ]);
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
  assert.strictEqual(all[0], '#compact-live');
  assert.strictEqual(all[2], 'Thinking');
  assert.ok(all[3].includes('chat-a.html'), 'the banner is the current event');
  send(page.win, {type: 'text_delta', text: 'Next, the tests.', tabId: page.tabId});
  assert.strictEqual(shape(page)[2], 'Thinking Next, the tests.');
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
    '#compact-live',
    'Trajectory 1 event',
    'summary (click to expand)',
    'open: Message',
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
  const ended = inSight(page);
  assert.strictEqual(row(ended[1]), 'Trajectory 2 events');
  assert.ok(ended[2].classList.contains('rc'), 'the result follows');
});

test('an event with no header is one line, and the result of a commit is the current event', () => {
  const page = makePage({stored: 'on'});
  const {win, tabId} = page;
  loadMainCss(win);
  startTask(page);
  // The line of a launch phase is the current event while it shows.
  send(win, {type: 'launch_phase', text: 'Preparing worktree', tabId});
  assert.deepStrictEqual(shape(page), [
    '#compact-live',
    'Trajectory 1 event',
    'Preparing worktree',
  ]);
  send(win, {type: 'launch_phase', text: '', tabId});
  assert.deepStrictEqual(shape(page), ['#compact-live', 'Prompt do something']);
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
  // panel when it comes: the current event, at the end of the chat.
  send(win, {type: 'worktree_progress', message: 'Committing', tabId});
  assert.strictEqual(shape(page).pop(), 'Committing');
  tool(page, 2);
  assert.deepStrictEqual(shape(page), [
    '#compact-live',
    'Trajectory 6 events',
    'Thinking',
  ]);
  send(win, {type: 'worktree_result', success: true, message: 'Saved changes', tabId});
  assert.strictEqual(shape(page).pop(), 'Saved changes');
  send(win, {type: 'autocommit_done', success: false, message: 'Commit failed', tabId});
  assert.strictEqual(shape(page).pop(), 'Commit failed');
  assert.strictEqual(shape(page)[0], '#compact-live', 'under the card, as every event');
});

test('the line of the current event follows words written a frame later', () => {
  const page = makePage({stored: 'on', frames: 'queued'});
  startTask(page);
  send(page.win, {type: 'text_delta', text: 'First words', tabId: page.tabId});
  page.frames.run();
  page.frames.run();
  assert.deepStrictEqual(shape(page), [
    '#compact-live',
    'Trajectory 1 event',
    'Thinking First words',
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
  // No event of the new task yet: the lines of the chat and the card
  // stand under its text.
  assert.deepStrictEqual(shape(page), ['#compact-live']);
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
    '#compact-live',
    'Trajectory 2 events',
    'Thinking',
  ]);
  // The line the reader opened there is open again when the mode is back,
  click(caught.win, trajectory(caught).querySelector('.collapse-header'));
  click(caught.win, caught.btn);
  assert.strictEqual(trajectory(caught), null);
  click(caught.win, caught.btn);
  assert.strictEqual(sight(caught)[2], 'open: Trajectory');
  // and when its tab is, though a summary took its first event meanwhile.
  caught.win._testApi.createNewTab();
  summary(caught);
  caught.win._testApi.switchToTab(caught.tabId);
  assert.deepStrictEqual(sight(caught), [
    '#compact-live',
    'open: Trajectory',
    'summary (click to expand)',
    'Thinking',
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

test('without the mode the Task Info line tells of a task that replaces a running one alike', () => {
  const plain = makePage();
  const info = plain.win.document.getElementById('meta-info-content');
  startTask(plain);
  toggleInfo(plain);
  const first = lastPoll(plain);
  // The task that takes the tab has a line of its own, folded: the
  // reader opens it, and the one request it makes is for that task.
  replaceTask(plain);
  assert.ok(taskInfo(plain).classList.contains('collapsed'));
  const asked = pollCount(plain);
  advance(plain, MIN);
  assert.strictEqual(pollCount(plain), asked, 'folded, the line asks nothing');
  toggleInfo(plain);
  assert.strictEqual(pollCount(plain), asked + 1);
  assert.notStrictEqual(lastPoll(plain).token, first.token);
  replyToPoll(plain.win, first, {content: 'A late reply for the old task.'});
  assert.strictEqual(info.textContent.trim(), '');
  update(plain, {content: 'The new task has begun.'});
  assert.strictEqual(info.textContent.trim(), 'The new task has begun.');
  // Two requests in all: the one the first task's line made as it
  // opened, and this one.  The `clear` that folded the line asked for
  // nothing: no line was open to show the answer.
  assert.strictEqual(pollCount(plain), 2);
});

test('without the mode the open Task Info line asks once for its task when its tab is back', () => {
  const page = makePage();
  const {win, tabId} = page;
  startTask(page);
  tool(page, 1);
  toggleInfo(page);
  // Another chat tab takes the screen: the line leaves with its tab,
  // and nothing asks for the update of a task that is out of sight.
  win._testApi.createNewTab();
  const asked = pollCount(page);
  advance(page, MIN);
  assert.strictEqual(pollCount(page), asked);
  // Back in the tab the line stands open, as the reader left it, and
  // asks for its task's update once, as the Live card does.
  win._testApi.switchToTab(tabId);
  assert.ok(!taskInfo(page).classList.contains('collapsed'));
  assert.strictEqual(pollCount(page), asked + 1);
  assert.strictEqual(lastPoll(page).tabId, tabId);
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
  assert.deepStrictEqual(shape(page).slice(0, view.length), view);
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
  assert.deepStrictEqual(shape(page), ['#compact-live', 'Prompt another task']);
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
  assert.strictEqual(shape(compact)[0], '#compact-live');
  assert.strictEqual(shape(compact).pop(), 'Thinking');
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

test('in compact mode the Task Info line leaves the progress to the Live card', () => {
  const page = makePage({stored: 'on'});
  const {win} = page;
  loadMainCss(win);
  const info = win.document.getElementById('meta-info');
  const refresh = win.document.getElementById('meta-info-refresh');
  const list = win.document.getElementById('meta-list');
  assert.ok(win.document.body.classList.contains('compact-mode-on'));
  startTask(page);
  update(page, {content: 'Half of the files are read.'});
  assert.strictEqual(card(page).report, 'Half of the files are read.');
  // The line the reader opens holds the same report, and the style
  // sheet keeps it and its refresh button out: the line opens to the
  // list of the task's figures alone.
  toggleInfo(page);
  assert.ok(info.classList.contains('visible'));
  assert.ok(!refresh.hidden);
  assert.ok(isDisplayed(win, list));
  assert.ok(!isDisplayed(win, info));
  assert.ok(!isDisplayed(win, refresh));
  // Without the mode the line tells the progress again.
  click(win, page.btn);
  assert.ok(!win.document.body.classList.contains('compact-mode-on'));
  assert.ok(isDisplayed(win, info));
  assert.ok(isDisplayed(win, refresh));
  assert.ok(isDisplayed(win, list));
  // With the mode it is the card that keeps the update polled: once
  // the task is over nothing asks for one, though the line is open.
  click(win, page.btn);
  finishTask(page);
  assert.ok(!taskInfo(page).classList.contains('collapsed'), 'setup: the line is open');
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
    '#compact-live',
    'Trajectory 2 events',
    line,
    'Thinking',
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
    '#compact-live',
    'Trajectory 3 events',
    'Thinking The page looks right.',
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
  // under its line until the task's next event.  The answer reads
  // above the card, the task's events under it.
  const asked = makePage({stored: 'on'});
  loadMainCss(asked.win);
  startTask(asked);
  screenshot(asked);
  askAnswer(asked, 'why?', 'because');
  const kept = panelTitled(asked, 'screenshot').querySelector(':scope > .tr-images');
  assert.ok(isDisplayed(asked.win, kept));
  assert.deepStrictEqual(seen(asked), [
    'open: Answer why?',
    '#compact-live',
    'Trajectory 1 event',
    line,
    'Thinking',
  ]);
  tool(asked, 1);
  assert.ok(!isDisplayed(asked.win, kept));
});

test("the answer to the reader's last /ask reads whole above the Live card, until the next answer", () => {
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
  // transcript, which the card heads; the style sheet makes the
  // transcript a column and shows the answer between the lines of
  // the chat and the card.
  assert.strictEqual(laidOut(), 'flex');
  assert.deepStrictEqual(shape(page), [
    '#compact-live',
    'Trajectory 4 events',
    'open: Answer why?',
    'Thinking',
  ]);
  assert.deepStrictEqual(seen(page), [
    'open: Answer why?',
    '#compact-live',
    'Trajectory 4 events',
    'Thinking',
  ]);
  const first = panelTitled(page, 'Answer');
  const order = el => Number(win.getComputedStyle(el).order);
  const column = Array.from(page.O.children).sort((a, b) => order(a) - order(b));
  assert.deepStrictEqual(
    [taskInfo(page), timeline(page), first].map(el => column.indexOf(el)),
    [1, 2, 3],
    "the lines of the chat stand under the task's text, the answer after them",
  );
  assert.ok(isDisplayed(win, first.querySelector('.ask-answer-body')));
  assert.strictEqual(first.querySelector('.ask-answer-body').textContent, 'because');

  // The next answer takes its place: the one before goes under the
  // Trajectory line, where it stood among the events, open as it is
  // without the mode.
  askAnswer(page, 'how far?', 'halfway');
  assert.deepStrictEqual(seen(page), [
    'open: Answer how far?',
    '#compact-live',
    'Trajectory 5 events',
    'Thinking',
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
  // events; the answer stays above the card.
  steer(page, 'also the tests', 'p-1', true);
  assert.deepStrictEqual(seen(page), [
    'open: Answer how far?',
    '#compact-live',
    'Trajectory 5 events',
    'Thinking',
    'open: Message',
  ]);
  // An answer that follows another with no event between them takes
  // its place the same way: the line of the current event stays the
  // task's, and the Trajectory line stands for the answer before.
  askAnswer(page, 'and then?', 'the tests');
  assert.deepStrictEqual(seen(page), [
    'open: Answer and then?',
    '#compact-live',
    'Trajectory 6 events',
    'Thinking',
    'open: Message',
  ]);
  // Folded by its header, the answer is the Trajectory line's at once;
  // opened again there, it reads whole in its place until the next
  // answer arrives, like one the reader never folded.
  const then = panelTitled(page, 'Answer');
  click(win, then.querySelector('.collapse-header'));
  assert.deepStrictEqual(seen(page), [
    '#compact-live',
    'Trajectory 7 events',
    'Thinking',
    'open: Message',
  ]);
  click(win, then.querySelector('.collapse-header'));
  assert.deepStrictEqual(seen(page), [
    'open: Answer and then?',
    '#compact-live',
    'Trajectory 6 events',
    'Thinking',
    'open: Message',
  ]);
  askAnswer(page, 'what else?', 'nothing');
  assert.deepStrictEqual(seen(page), [
    'open: Answer what else?',
    '#compact-live',
    'Trajectory 7 events',
    'Thinking',
    'open: Message',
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
  assert.deepStrictEqual(shape(page), ['#compact-live', 'Trajectory 2 events', 'Thinking']);
  // The session hands the task on to the next one.  Its result is no
  // result of the task, which runs on: the Trajectory line stands for
  // it like the events before it (the Thinking panel no words came
  // into is gone), and for the prompt of the next session once an
  // event follows that.
  nextSession(page, 'One file is read.');
  assert.deepStrictEqual(shape(page), [
    '#compact-live',
    'Trajectory 3 events',
    'Prompt Continue the task',
  ]);
  const handed = page.O.querySelector(':scope > .rc');
  assert.ok(handed.textContent.includes('Status: Continue'), 'setup: the result of the session');
  assert.ok(!isDisplayed(win, handed));
  assert.strictEqual(folded(page).indexOf(handed), 2, 'where it was given, after the events');
  tool(page, 2);
  assert.deepStrictEqual(shape(page), ['#compact-live', 'Trajectory 5 events', 'Thinking']);

  // Opened, the line shows it whole, where it was given.
  const line = trajectory(page).querySelector('.collapse-header');
  click(win, line);
  assert.ok(isDisplayed(win, handed));
  assert.strictEqual(handed.querySelector('.rc-body').textContent, 'Status: ContinueOne file is read.');
  click(win, line);
  assert.ok(!isDisplayed(win, handed));

  // A second session that ends so joins the first.  The result that
  // ends the task is the task's: it is in sight when it comes, in the
  // place of the results of the sessions before it, and the view ends
  // with it.
  nextSession(page, 'Two files are read.');
  tool(page, 3);
  assert.deepStrictEqual(shape(page), ['#compact-live', 'Trajectory 8 events', 'Thinking']);
  send(win, {type: 'result', summary: '<p>All read.</p>', success: true, tabId: page.tabId});
  const last = () => {
    const results = page.O.querySelectorAll(':scope > .rc');
    assert.strictEqual(results.length, 1);
    assert.ok(isDisplayed(win, results[0]));
    assert.strictEqual(results[0].querySelector('.rc-body').textContent, 'All read.');
    assert.ok(!page.O.classList.contains('compact-mode'));
    return inSight(page).map(row);
  };
  const answered = last();
  assert.strictEqual(answered[1], 'Trajectory 6 events');

  // The merged result of the sessions takes that result's place: the
  // transcript reads as before.
  send(win, {
    type: 'result',
    summary:
      '<h3>Previous Session 1</h3>\n<p>One file is read.</p>' +
      '\n\n---\n\n<h3>Final Session</h3>\n<p>All read.</p>',
    success: true,
    tabId: page.tabId,
  });
  assert.deepStrictEqual(last(), answered);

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
  assert.strictEqual(taskInfo(stopped).previousElementSibling, trajectory(stopped));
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
  // the Task Info line folded nothing asks for its update.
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
    '#compact-live',
    'Trajectory 2 events',
    'Thinking',
  ]);
  assert.strictEqual(card(page).report, 'Half of the files are read.');
  assert.deepStrictEqual(card(page).chips, ['test-model']);
  // The switch is this task's: the browser's setting is as it was, and
  // a tab opened beside it reads without the mode.
  assert.strictEqual(win.localStorage.getItem(KEY), 'off');
  win._testApi.createNewTab();
  assert.strictEqual(btn.getAttribute('aria-checked'), 'false');
  win._testApi.switchToTab(tabId);
  assert.strictEqual(btn.getAttribute('aria-checked'), 'true');
  assert.strictEqual(shape(page)[0], '#compact-live');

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
  // The reader's word holds for the next task of the tab: nothing
  // asks for its progress, and its first report, which the open Task
  // Info line asked for, leaves it as the reader has it.
  finishTask(page);
  startTask(page);
  settings(page, {task_id: 't2'});
  assert.strictEqual(pollCount(page), asked);
  toggleInfo(page);
  update(page, {content: 'The second task has started.', taskId: 't2'});
  assert.strictEqual(btn.getAttribute('aria-checked'), 'false');
  assert.strictEqual(card(page), null);

  // The switch a report made is its task's alone: the next task of
  // the tab starts as tasks start, and goes into the mode with its
  // own first report.
  const next = makePage();
  startTask(next);
  settings(next, {});
  update(next, {content: 'Half of the files are read.'});
  assert.strictEqual(next.btn.getAttribute('aria-checked'), 'true');
  finishTask(next);
  startTask(next);
  assert.strictEqual(card(next), null);
  settings(next, {task_id: 't2'});
  update(next, {content: 'The second task has started.', taskId: 't2'});
  assert.strictEqual(next.btn.getAttribute('aria-checked'), 'true');
  assert.strictEqual(card(next).report, 'The second task has started.');
});

test('a simple task, and one the reader took out of the mode, stay as they are', () => {
  // A task the classifier called simple reads without the mode and
  // asks for nothing; with the Task Info line open its report is
  // that line's alone.
  const simple = makePage();
  startTask(simple);
  settings(simple, {simple: true});
  assert.strictEqual(pollCount(simple), 0);
  toggleInfo(simple);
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
  // The reader of a running task opens its Task Info line, and the
  // poll that makes is answered before the task's settings are in:
  // the report is on hand when the settings say the task is complex.
  const page = makePage();
  const {btn} = page;
  startTask(page);
  toggleInfo(page);
  update(page, {content: 'Half of the files are read.'});
  assert.strictEqual(btn.getAttribute('aria-checked'), 'false');
  assert.strictEqual(card(page), null);
  settings(page, {});
  assert.strictEqual(btn.getAttribute('aria-checked'), 'true');
  assert.strictEqual(card(page).report, 'Half of the files are read.');

  // Settings that call the task simple leave it as it is.
  const simple = makePage();
  startTask(simple);
  toggleInfo(simple);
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
    '#compact-live',
    'Trajectory 2 events',
    'Thinking',
  ]);
  assert.strictEqual(card(page).report, 'Half of the files are read.');
});

test('in the mobile layout every task starts in the mode', () => {
  // Whatever the browser kept: the setting is for the wider layout.
  for (const stored of [null, 'off']) {
    const page = makePage({layout: 'mobile', stored});
    const {win, btn} = page;
    assert.ok(!win.document.body.classList.contains('remote-desktop'), 'setup: a narrow window');
    assert.strictEqual(btn.getAttribute('aria-checked'), 'true');
    startTask(page);
    assert.deepStrictEqual(shape(page), ['#compact-live', 'Prompt do something']);
    tool(page, 1);
    assert.deepStrictEqual(shape(page), [
      '#compact-live',
      'Trajectory 2 events',
      'Thinking',
    ]);
    // The menu line turns it off for the task on screen.
    click(win, btn);
    assert.strictEqual(btn.getAttribute('aria-checked'), 'false');
    assert.strictEqual(marks(page), 0);
    // The next task starts in the mode again, and so does a new tab.
    finishTask(page);
    startTask(page);
    assert.strictEqual(btn.getAttribute('aria-checked'), 'true');
    assert.deepStrictEqual(shape(page), ['#compact-live', 'Prompt do something']);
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
  const compact = ['#compact-live', 'Trajectory 2 events', 'Thinking'];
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

test("the Timeline line opens to the chart of the task's sub-agents, drawn anew every half minute", () => {
  const page = makePage({stored: 'on'});
  const {win} = page;
  loadMainCss(win);
  startTask(page);
  tool(page, 1);
  const line = timeline(page);
  const hdr = timelineHeader(page);
  const body = line.querySelector('.compact-timeline-b');
  // Folded, it is the line of a tool call after the Task Info line,
  // which follows the task's text: no panel of the task, so no pass
  // over the panels folds or copies it.
  assert.strictEqual(row(line), 'Timeline');
  assert.strictEqual(line.previousElementSibling, taskInfo(page));
  assert.strictEqual(
    taskInfo(page).previousElementSibling,
    page.O.querySelector(':scope > .task-panel'),
  );
  assert.strictEqual(hdr.className, 'tc-h collapse-header');
  assert.strictEqual(hdr.firstElementChild.className, 'tc-h-name');
  assert.strictEqual(line.className, 'chat-line compact-timeline collapsed');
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
  assert.deepStrictEqual(shape(page), ['#compact-live', 'Trajectory 4 events', 'Thinking']);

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
  // and after a file was shown in the chat's place.  What the folded
  // prompt held left the page: the copy waits for the task, which the
  // daemon sends again, and the line is open in that transcript too.
  clickShare(page);
  replayed(page, [
    {type: 'prompt', text: 'do something'},
    {type: 'tool_call', name: 'Read', path: 'named.txt'},
  ]);
  listed(page, [{task: 'do something', task_id: 't1', events: []}]);
  const msg = shares(page)[0];
  assert.ok(msg.html.includes('named.txt'));
  assert.ok(!msg.html.includes('Timeline'));
  assert.strictEqual(row(timeline(page)), 'open: Timeline');
  assert.strictEqual(chart(page), '<svg>first tab</svg>');
  // The line was stood twice, in the task's transcript and after the
  // copy: its chart was asked for each time.
  assert.strictEqual(timelineAsks(page).length, 6);
  send(win, {type: 'fileContent', name: 'a.md', path: '/w/a.md', content: '<h1>a</h1>', tabId});
  assert.strictEqual(timeline(page), null);
  advance(page, TIMELINE_MS);
  assert.strictEqual(timelineAsks(page).length, 6);
  api.switchToTab(tabId);
  assert.strictEqual(chart(page), '<svg>first tab</svg>');
  assert.strictEqual(timelineAsks(page).length, 7);

  // A task that runs on another machine is asked of that machine, at
  // once.  A task id names a task of one machine: the chart of this
  // machine's task t1 is not the other's, nor is a late answer to it.
  const local = lastTimelineAsk(page);
  send(win, {type: 'tabMachine', tabId, machine: 'gpu-box'});
  assert.strictEqual(chart(page), LOADING, 'BUG - the other machine\'s chart');
  assert.strictEqual(lastTimelineAsk(page).machine, 'gpu-box');
  assert.strictEqual(lastTimelineAsk(page).taskId, 't1');
  assert.strictEqual(timelineAsks(page).length, 8);
  drawn(page, local, {svg: '<svg>this machine</svg>'});
  assert.strictEqual(chart(page), LOADING);
  advance(page, TIMELINE_MS);
  assert.strictEqual(lastTimelineAsk(page).machine, 'gpu-box');
  assert.strictEqual(timelineAsks(page).length, 9);

  // While the daemon is away nothing is asked, nor while nobody looks
  // at the page: the first request after that asks again.
  send(win, {type: 'daemonStatus', connected: false});
  advance(page, 2 * TIMELINE_MS);
  assert.strictEqual(timelineAsks(page).length, 9);
  send(win, {type: 'daemonStatus', connected: true});
  advance(page, TIMELINE_MS);
  assert.strictEqual(timelineAsks(page).length, 10);
  setHidden(page, true);
  advance(page, 2 * TIMELINE_MS);
  assert.strictEqual(timelineAsks(page).length, 10);
  setHidden(page, false);
  advance(page, TIMELINE_MS);
  assert.strictEqual(timelineAsks(page).length, 11);

  // A task that takes the tab starts with the line folded.
  replaceTask(page);
  assert.strictEqual(row(timeline(page)), 'Timeline');
  named(page, 't3');
  click(win, timelineHeader(page));
  assert.strictEqual(chart(page), LOADING);
  assert.strictEqual(lastTimelineAsk(page).taskId, 't3');
  assert.strictEqual(timelineAsks(page).length, 12);
  drawn(page, lastTimelineAsk(page), {svg: '<svg>as it ran</svg>'});

  // The end of the task takes the card and leaves the line, open as
  // it was, after the Task Info line of the task that is over.  It
  // keeps the chart it had and asks for the last one at once.
  finishTask(page);
  assert.strictEqual(card(page), null);
  assert.deepStrictEqual(shape(page), ['Trajectory 2 events', 'Resultdone']);
  assert.strictEqual(row(timeline(page)), 'open: Timeline');
  assert.strictEqual(chart(page), '<svg>as it ran</svg>');
  assert.strictEqual(timelineAsks(page).length, 13);
  assert.strictEqual(lastTimelineAsk(page).taskId, 't3');
});

test('the chart of a task that is over is asked for when its line is opened, and no more once it is in', () => {
  const page = makePage({stored: 'on'});
  const {win} = page;
  startTask(page);
  named(page, 't1');
  finishTask(page);
  // Folded, the line of the task that is over asks for nothing.
  assert.strictEqual(row(timeline(page)), 'Timeline');
  advance(page, 2 * TIMELINE_MS);
  assert.deepStrictEqual(timelineAsks(page), []);

  // Opened, it asks once.  An answer that does not come is asked for
  // again half a minute later; the one that is in is the last chart
  // of the task, and nothing is asked from then on.
  click(win, timelineHeader(page));
  assert.strictEqual(chart(page), LOADING);
  assert.strictEqual(timelineAsks(page).length, 1);
  advance(page, TIMELINE_MS);
  assert.strictEqual(timelineAsks(page).length, 2);
  drawn(page, lastTimelineAsk(page), {svg: '<svg>the whole task</svg>'});
  assert.strictEqual(chart(page), '<svg>the whole task</svg>');
  advance(page, 3 * TIMELINE_MS);
  assert.strictEqual(timelineAsks(page).length, 2);

  // The reader asks again by folding the line and opening it.  A
  // chart that could not be drawn is asked for again half a minute
  // later, as that of a task that runs is, until the daemon draws it.
  click(win, timelineHeader(page));
  click(win, timelineHeader(page));
  assert.strictEqual(chart(page), '<svg>the whole task</svg>');
  assert.strictEqual(timelineAsks(page).length, 3);
  drawn(page, lastTimelineAsk(page), {error: 'Failed to draw the timeline: no disk'});
  assert.strictEqual(chart(page), 'Failed to draw the timeline: no disk');
  advance(page, TIMELINE_MS);
  assert.strictEqual(timelineAsks(page).length, 4);
  drawn(page, lastTimelineAsk(page), {svg: '<svg>drawn after all</svg>'});
  assert.strictEqual(chart(page), '<svg>drawn after all</svg>');
  advance(page, 2 * TIMELINE_MS);
  assert.strictEqual(timelineAsks(page).length, 4);

  // A line opened on a page nobody looks at asks once somebody does.
  click(win, timelineHeader(page));
  setHidden(page, true);
  click(win, timelineHeader(page));
  advance(page, TIMELINE_MS);
  assert.strictEqual(timelineAsks(page).length, 4);
  setHidden(page, false);
  advance(page, TIMELINE_MS);
  assert.strictEqual(timelineAsks(page).length, 5);
  drawn(page, lastTimelineAsk(page), {svg: '<svg>seen at last</svg>'});
  advance(page, 2 * TIMELINE_MS);
  assert.strictEqual(timelineAsks(page).length, 5);

  // The chart is drawn anew every half minute only while a task runs
  // in the tab: the status of the next one comes before its transcript.
  send(win, {type: 'status', running: true, tabId: page.tabId, startTs: page.now});
  advance(page, TIMELINE_MS);
  assert.strictEqual(timelineAsks(page).length, 6);
});

// ---- What the Trajectory line stands for leaves the page ----

/**
 * The gone panels among *root*'s children, each as what a `summary`
 * call does with it: `fold` or `keep`, `moved` once a call moved it,
 * `summary` for the panel of such a call, `answer` for the answer to
 * an `/ask`, `asked` for an answered question and, for a message
 * typed into the run, its text.  Each is empty and out of sight.
 */
function gone(page, root) {
  return Array.from((root || page.O).querySelectorAll(':scope > [data-gone]'), el => {
    assert.strictEqual(el.childNodes.length, 0, 'a gone panel holds nothing');
    assert.ok(!isDisplayed(page.win, el), 'a gone panel is never shown');
    return [
      el.classList.contains('tc-summary') ? 'summary' : '',
      el.classList.contains('ask-answer') ? 'answer' : '',
      el.matches('.tc-question.tc-question-answered') ? 'asked' : '',
      el.dataset.gone,
      el.dataset.summaryPreserved ? 'moved' : '',
      el.classList.contains('user-msg') ? JSON.stringify(el.dataset.rawText) : '',
    ]
      .filter(Boolean)
      .join(' ');
  });
}

/** The requests for a transcript (`resumeSession`) the page posted so far. */
function resumes(page) {
  return ofType(page.posted, 'resumeSession').map(plain);
}

/** The `getTaskEvents` requests the page posted so far. */
function pieceAsks(page) {
  return ofType(page.posted, 'getTaskEvents').map(plain);
}

/** What *panel* says while its events are away, or null. */
function lazyNote(panel) {
  const note = panel.querySelector(':scope > .lazy-note');
  return note ? note.textContent : null;
}

/** Click the header of the Trajectory line of the transcript on screen. */
function toggleTrajectory(page) {
  click(page.win, trajectory(page).querySelector(':scope > .collapse-header'));
}

/** The daemon's replay of the task `t1` into the page's tab: *events*. */
function replayed(page, events) {
  send(page.win, {
    type: 'task_events',
    tabId: page.tabId,
    task: 'do something',
    task_id: 't1',
    events,
  });
}

// The events of the task `t1` so far, as the daemon recorded them.
const T1_EVENTS = [
  {type: 'prompt', text: 'do something'},
  {type: 'tool_call', name: 'Read', path: 'named.txt'},
  {type: 'tool_result', name: 'Read', content: 'data'},
  {type: 'prompt', text: 'use tabs', steer: true, promptIds: ['s1']},
  {type: 'tool_call', name: 'Read', path: 'f1.txt'},
  {type: 'tool_result', name: 'Read', content: 'data'},
  {type: 'tool_call', name: 'Read', path: 'f2.txt'},
];

test('what the Trajectory line stands for leaves the page; opening the line has the daemon send it', () => {
  const page = makePage({stored: 'on'});
  const {win, tabId, btn} = page;
  loadMainCss(win);
  startTask(page);
  named(page, 't1');
  send(win, {type: 'tool_result', name: 'Read', content: 'data', tabId});
  steer(page, 'use tabs', 's1');
  tool(page, 1);
  send(win, {type: 'tool_call', name: 'Read', path: 'f2.txt', tabId});
  // The line counts what it counts for a task whose events all stay,
  // and holds none of them: an empty panel keeps the place of each.
  assert.deepStrictEqual(shape(page), [
    '#compact-live',
    'Trajectory 4 events',
    'Read f2.txt',
  ]);
  assert.deepStrictEqual(gone(page), ['fold', 'fold', 'keep "use tabs"', 'fold']);
  assert.deepStrictEqual(resumes(page), []);

  // Opened, the line asks for the task of the tab again, whole, for
  // this page alone, and says so until the answer is in.
  toggleTrajectory(page);
  assert.strictEqual(lazyNote(trajectory(page)), 'Loading\u2026');
  assert.deepStrictEqual(resumes(page), [
    {
      type: 'resumeSession',
      taskId: 't1',
      tabId,
      scoped: true,
      lazy: true,
      chatId: 'chat-' + tabId,
    },
  ]);
  replayed(page, T1_EVENTS);
  assert.deepStrictEqual(shape(page), [
    '#compact-live',
    'open: Trajectory',
    'Prompt do something',
    'Read named.txt',
    'open: Message',
    'Read f1.txt',
    'Read f2.txt',
  ]);
  assert.strictEqual(lazyNote(trajectory(page)), null);
  // While the line is open nothing leaves the page.
  send(win, {type: 'tool_result', name: 'Read', content: 'data', tabId});
  tool(page, 3);
  assert.deepStrictEqual(gone(page), []);
  // A summary call then folds the steps as ever, the message below it.
  summary(page);
  assert.deepStrictEqual(gone(page), []);
  // Folded again, it all does, and no request is made.
  toggleTrajectory(page);
  assert.deepStrictEqual(shape(page), [
    '#compact-live',
    'Trajectory 2 events',
    'Thinking',
  ]);
  // The panel of the last tool call stays whole: a result still to
  // come is written into it.
  assert.deepStrictEqual(gone(page), ['keep moved "use tabs"']);
  assert.strictEqual(resumes(page).length, 1);

  // A line folded again before the answer is in stays folded.
  toggleTrajectory(page);
  toggleTrajectory(page);
  assert.strictEqual(resumes(page).length, 2);
  replayed(page, T1_EVENTS);
  assert.deepStrictEqual(shape(page), [
    '#compact-live',
    'Trajectory 4 events',
    'Read f2.txt',
  ]);

  // Without the mode the transcript shows every event: the page asks
  // for them, once.
  click(win, btn);
  assert.strictEqual(resumes(page).length, 3);
  assert.deepStrictEqual(resumes(page)[2], resumes(page)[0]);
  tool(page, 4);
  assert.strictEqual(resumes(page).length, 3);
  replayed(page, T1_EVENTS);
  assert.deepStrictEqual(gone(page), []);
  assert.deepStrictEqual(shape(page), [
    'Prompt do something',
    'Read named.txt',
    'open: Message',
    'Read f1.txt',
    'Read f2.txt',
  ]);
  // Nor does a task that takes the tab open its line for a request
  // made of the one before it.
  click(win, btn);
  toggleTrajectory(page);
  assert.strictEqual(resumes(page).length, 4);
  replaceTask(page);
  named(page, 't2');
  send(win, {type: 'tool_result', name: 'Read', content: 'data', tabId});
  tool(page, 1);
  assert.deepStrictEqual(shape(page), [
    '#compact-live',
    'Trajectory 3 events',
    'Thinking',
  ]);
});

test('a summary call whose steps left the page reads them from the daemon by its place among the calls', () => {
  const page = makePage({stored: 'on'});
  const {win, tabId} = page;
  loadMainCss(win);
  send(win, {type: 'status', running: true, tabId, startTs: page.now - 2 * MIN});
  // What the daemon sends a page in the mode: a letter for each panel
  // the line stands for (a step, a picture, an earlier summary call,
  // what that call moved below itself, the messages typed since).
  replayed(page, [
    {
      type: 'lazy_gone',
      kinds: 'pksmUup',
      steers: [
        {type: 'prompt', steer: true, promptIds: ['s0']},
        {type: 'prompt', steer: true, text: 'use tabs', promptIds: ['s1']},
      ],
    },
    {type: 'tool_call', name: 'Read', path: 'f9.txt'},
  ]);
  assert.deepStrictEqual(shape(page), [
    '#compact-live',
    'Trajectory 7 events',
    'Read f9.txt',
  ]);
  assert.deepStrictEqual(gone(page), [
    'fold',
    'keep',
    'summary fold',
    'keep moved',
    'keep moved ""',
    'keep "use tabs"',
    'fold',
  ]);
  send(win, {type: 'tool_result', name: 'Read', content: 'data', tabId});

  // The call folds the steps since the one before it, which are with
  // the daemon: its digest holds none, and is the second of the task.
  send(win, {type: 'tool_call', name: 'summary', description: 'One file.', tabId});
  assert.deepStrictEqual(shape(page), [
    '#compact-live',
    'Trajectory 6 events',
    'summary (click to expand)',
  ]);
  // The message typed since stands below the call, as one in sight does.
  assert.deepStrictEqual(gone(page), [
    'fold',
    'keep',
    'summary fold',
    'keep moved',
    'keep moved ""',
    'keep moved "use tabs"',
  ]);
  const call = panelTitled(page, 'summary');
  assert.deepStrictEqual(digest(call), []);
  click(win, call.querySelector(':scope > .collapse-header'));
  const ask = pieceAsks(page)[0];
  assert.deepStrictEqual(pieceAsks(page), [
    {type: 'getTaskEvents', taskId: 't1', tabId, token: ask.token, seg: 1},
  ]);
  send(win, {
    type: 'taskEventsPiece',
    taskId: 't1',
    seg: 1,
    token: ask.token,
    events: [
      {type: 'tool_call', name: 'Read', path: 'f8.txt'},
      {type: 'tool_result', name: 'Read', content: 'data'},
      {type: 'tool_call', name: 'Read', path: 'f9.txt'},
    ],
  });
  assert.deepStrictEqual(digest(call), ['Read f8.txt', 'Read f9.txt']);

  // The task ends: its Trajectory panel counts the same events and
  // holds what the line stood for, which is nothing.  Opened, it asks
  // for the task; a task that ended comes as its Trajectory panel,
  // which is then open and reads its events from the daemon.
  finishTask(page);
  assert.deepStrictEqual(shape(page), ['Trajectory 7 events', 'Resultdone']);
  assert.strictEqual(
    gone(page, trajectory(page).querySelector('.trajectory-sub')).length,
    6,
  );
  toggleTrajectory(page);
  assert.strictEqual(resumes(page).length, 1);
  replayed(page, [
    {type: 'trajectory', count: 7, lazy: {taskId: 't1', upto: 40}},
    {type: 'result', summary: '<p>done</p>', success: true},
  ]);
  assert.deepStrictEqual(shape(page), ['open: Trajectory', 'Resultdone']);
  assert.strictEqual(lazyNote(trajectory(page)), 'Loading\u2026');
  assert.deepStrictEqual(plain(pieceAsks(page)[1]), {
    type: 'getTaskEvents',
    taskId: 't1',
    tabId,
    token: pieceAsks(page)[1].token,
    upto: 40,
  });
});

/**
 * Play *events* of a running task into two pages in the mode: one
 * whose task has its id, so that what its Trajectory line stands for
 * leaves the page, and one whose task has none yet, which keeps every
 * panel.  Both read the same after each event.
 *
 * @returns {Array<object>} The two pages, the one with the id first.
 */
function playedBothWays(events) {
  const pages = [makePage({stored: 'on'}), makePage({stored: 'on'})];
  for (const page of pages) {
    loadMainCss(page.win);
    startTask(page);
  }
  events.forEach((ev, i) => {
    send(pages[0].win, Object.assign({tabId: pages[0].tabId, taskId: 't1'}, ev));
    send(pages[1].win, Object.assign({tabId: pages[1].tabId}, ev));
    assert.deepStrictEqual(seen(pages[0]), seen(pages[1]), 'after event ' + i);
  });
  return pages;
}

test('a task whose folded events left the page reads as one that keeps them all', () => {
  // Two answers to the reader while a command runs: the first is the
  // Trajectory line's and no step of the task, gone or not, so the
  // command stays the current event when its output comes.
  const asked = playedBothWays([
    {type: 'tool_call', name: 'Bash', command: 'ls'},
    {type: 'ask_answer', question: 'why?', text: '<p>because</p>', success: true},
    {type: 'ask_answer', question: 'how far?', text: '<p>halfway</p>', success: true},
    {type: 'system_output', text: 'one\ntwo\n'},
  ]);
  assert.deepStrictEqual(gone(asked[0]), ['fold', 'answer keep']);
  assert.deepStrictEqual(seen(asked[0]).slice(0, 3), [
    'open: Answer how far?',
    '#compact-live',
    'Trajectory 2 events',
  ]);

  // Two calls made at once: both results are written into the panel
  // of the last call, the second, a picture, after the first came:
  // that panel stays whole, and so does the first call's, which
  // counts as running until the task ends.
  const twice = playedBothWays([
    {type: 'tool_call', name: 'Read', path: 'a.txt'},
    {type: 'tool_call', name: 'Read', path: 'b.txt'},
    {type: 'tool_result', name: 'Read', content: 'data'},
    {
      type: 'tool_result',
      name: 'Read',
      content: 'saved',
      images: [{path: '/w/shot.png', mime: 'image/png', b64: PNG_B64}],
    },
  ]);
  assert.deepStrictEqual(gone(twice[0]), ['fold']);
  twice.forEach(finishTask);
  assert.deepStrictEqual(shape(twice[0]), shape(twice[1]));
  assert.deepStrictEqual(shape(twice[0]), ['Trajectory 3 events', 'Resultdone']);
});

test('the letter of an answer or of an answered question stands for a panel that reads as one', () => {
  const page = makePage({stored: 'on'});
  const {win, tabId} = page;
  loadMainCss(win);
  send(win, {type: 'status', running: true, tabId, startTs: page.now - 2 * MIN});
  // An answer and an answered question before a summary call, the
  // ones that call moved below itself, and an answer since: the
  // newest answer comes whole.
  replayed(page, [
    {type: 'lazy_gone', kinds: 'pqsAQa', steers: []},
    {type: 'ask_answer', question: 'how far?', text: '<p>halfway</p>', success: true},
    {type: 'tool_call', name: 'Bash', command: 'ls'},
  ]);
  assert.deepStrictEqual(gone(page), [
    'fold',
    'asked keep',
    'summary fold',
    'answer keep moved',
    'asked keep moved',
    'answer keep',
  ]);
  const view = ['open: Answer how far?', '#compact-live', 'Trajectory 6 events', 'Bash ls'];
  assert.deepStrictEqual(seen(page), view);
  // The answers are no steps of the task: the command is its current
  // event, and stays so when its output comes, which its line tells.
  send(win, {type: 'system_output', text: 'one\ntwo\n', tabId});
  view[3] = 'Bash ls one two';
  assert.deepStrictEqual(seen(page), view);
  // The next summary call leaves the answer since the last one out of
  // its digest, as it leaves one in sight.
  send(win, {type: 'tool_result', name: 'Bash', content: 'done', tabId});
  summary(page);
  assert.deepStrictEqual(gone(page).slice(3), [
    'answer keep moved',
    'asked keep moved',
    'answer keep moved',
  ]);
});

// What the daemon sends a page in the mode of the task `t1` after its
// first two events: a letter for each, and the last file read.
const T1_COMPACT = [
  {type: 'lazy_gone', kinds: 'pp', steers: []},
  {type: 'tool_call', name: 'Read', path: 'f1.txt'},
  {type: 'tool_result', name: 'Read', content: 'data'},
];

test('the line the reader opened is open in every replay of its task, until they fold it', () => {
  const page = makePage({stored: 'on'});
  const {win, tabId} = page;
  const api = win._testApi;
  const open = [
    '#compact-live',
    'open: Trajectory',
    'Prompt do something',
    'Read named.txt',
    'open: Message',
    'Read f1.txt',
    'Read f2.txt',
  ];
  const shut = ['#compact-live', 'Trajectory 4 events', 'Read f2.txt'];
  startTask(page);
  named(page, 't1');
  send(win, {type: 'tool_result', name: 'Read', content: 'data', tabId});
  tool(page, 1);
  toggleTrajectory(page);
  assert.strictEqual(resumes(page).length, 1);
  // A replay that comes first without what the line stands for (the
  // one a reconnect asks for, or another page of the tab) does not
  // take the reader's click: the task is asked for again, whole.
  replayed(page, T1_COMPACT);
  assert.deepStrictEqual(shape(page), [
    '#compact-live',
    'Trajectory 3 events',
    'Thinking',
  ]);
  assert.strictEqual(resumes(page).length, 2);
  // Each of the two answers finds the line open.
  replayed(page, T1_EVENTS);
  assert.deepStrictEqual(shape(page), open);
  replayed(page, T1_EVENTS);
  assert.deepStrictEqual(shape(page), open);
  // A replay addressed to a tab this page has not changes nothing.
  send(win, {type: 'task_events', tabId: 'no-such-tab', task_id: 't1', events: []});
  assert.deepStrictEqual(shape(page), open);
  assert.strictEqual(resumes(page).length, 2);

  // Folded, with every event on the page: a later replay opens
  // nothing and asks for nothing.
  toggleTrajectory(page);
  replayed(page, T1_COMPACT);
  assert.deepStrictEqual(shape(page), [
    '#compact-live',
    'Trajectory 3 events',
    'Thinking',
  ]);
  assert.strictEqual(resumes(page).length, 2);

  // The replay of another task into the tab opens no line, and the
  // click is spent: nor does a later replay of the first task.
  toggleTrajectory(page);
  assert.strictEqual(resumes(page).length, 3);
  send(win, {
    type: 'task_events',
    tabId,
    task: 'another task',
    task_id: 't2',
    events: T1_EVENTS,
  });
  assert.deepStrictEqual(shape(page), shut);
  replayed(page, T1_EVENTS);
  assert.deepStrictEqual(shape(page), shut);

  // An answer that finds the tab off screen opens nothing: the tab
  // comes back with its line folded, and stays so.
  toggleTrajectory(page);
  assert.strictEqual(resumes(page).length, 4);
  api.createNewTab();
  replayed(page, T1_EVENTS);
  api.switchToTab(tabId);
  assert.deepStrictEqual(shape(page), shut);
  replayed(page, T1_EVENTS);
  assert.deepStrictEqual(shape(page), shut);
  assert.strictEqual(resumes(page).length, 4);
});

/** The exports (`shareChat`) the page posted so far. */
function shares(page) {
  return ofType(page.posted, 'shareChat');
}

/** Click the Share button of *page*. */
function clickShare(page) {
  click(page.win, page.win.document.getElementById('share-btn'));
}

/** The requests for the chat's tasks (`shareChatTasks`) the page posted so far. */
function taskAsks(page) {
  return ofType(page.posted, 'shareChatTasks');
}

/** The daemon's answer to the page's last request for the chat's tasks: *rows*. */
function listed(page, rows) {
  const req = taskAsks(page).pop();
  send(page.win, {
    type: 'share_tasks',
    tabId: req.tabId,
    chatId: req.chatId,
    token: req.token,
    tasks: rows,
    truncated: false,
  });
}

/** The daemon wrote the page of the export *page* sent last. */
function saved(page) {
  send(page.win, {
    type: 'share_done',
    tabId: page.tabId,
    token: shares(page).pop().token,
    ok: true,
    path: '/w/reports/chat-a.html',
  });
}

// What the daemon lists of the task `t1` to an export: here a row it
// wrote before the task read its files.
const T1_ROWS = [
  {
    task: 'do something',
    task_id: 't1',
    events: [{type: 'prompt', text: 'do something'}],
  },
];

test('Save chat of a transcript whose events left the page copies the task the daemon sends again', () => {
  const page = makePage({stored: 'on'});
  const {win, tabId} = page;
  const api = win._testApi;
  loadMainCss(win);
  startTask(page);
  named(page, 't1');
  send(win, {type: 'tool_result', name: 'Read', content: 'data', tabId});
  tool(page, 1);
  // The panel of the last tool call stays whole.
  assert.deepStrictEqual(gone(page), ['fold', 'fold']);
  // The copy is of the screen, so the screen is whole first: the page
  // asks for the task again, and for the chat's tasks only once the
  // task is there.
  clickShare(page);
  assert.strictEqual(resumes(page).length, 1);
  assert.strictEqual(taskAsks(page).length, 0);
  // An answer without what the line stands for leaves the copy
  // waiting: the task is asked for once more.
  replayed(page, T1_COMPACT);
  assert.strictEqual(resumes(page).length, 2);
  assert.strictEqual(taskAsks(page).length, 0);
  // The task is on the page: the chat's tasks are asked for.  Until
  // the copy is made nothing leaves the page, whatever the task does.
  replayed(page, T1_EVENTS.slice(0, 6));
  assert.strictEqual(taskAsks(page).length, 1);
  tool(page, 3);
  assert.deepStrictEqual(gone(page), []);
  assert.strictEqual(shares(page).length, 0);
  // The copy is of the screen, not of the row, which the daemon wrote
  // before the files were read.
  listed(page, T1_ROWS);
  assert.strictEqual(shares(page).length, 1);
  const html = shares(page)[0].html;
  assert.ok(['named.txt', 'f1.txt', 'f3.txt'].every(name => html.includes(name)));
  assert.deepStrictEqual(html.match(/data-gone|compact-[a-z]+/g), null);
  assert.strictEqual(resumes(page).length, 2);
  // Once the daemon wrote the page, the screen reads as before: its
  // line folded, and what the line stands for gone.
  assert.deepStrictEqual(gone(page), []);
  saved(page);
  assert.deepStrictEqual(shape(page), [
    '#compact-live',
    'Trajectory 5 events',
    'Thinking',
    'Note: Chat page saved to /w/reports/chat-a.html',
  ]);
  assert.deepStrictEqual(gone(page), ['fold', 'fold', 'keep "use tabs"', 'fold']);

  // An answer that finds the tab off screen ends the wait: the copy
  // would be of a screen the reader left.  The button works again.
  clickShare(page);
  assert.strictEqual(resumes(page).length, 3);
  api.createNewTab();
  replayed(page, T1_EVENTS.slice(0, 6));
  api.switchToTab(tabId);
  assert.strictEqual(taskAsks(page).length, 1);
  clickShare(page);
  assert.strictEqual(resumes(page).length, 4);
  replayed(page, T1_EVENTS.slice(0, 6));
  listed(page, T1_ROWS);
  assert.strictEqual(shares(page).length, 2);
});

test('Save chat that waits for the task asks for it once after a replay, whoever else asks', () => {
  const page = makePage({stored: 'on'});
  const {win, tabId} = page;
  loadMainCss(win);
  startTask(page);
  named(page, 't1');
  send(win, {type: 'tool_result', name: 'Read', content: 'data', tabId});
  tool(page, 1);
  // The copy waits for the task; the reader opens the line, which
  // asks on their click.
  clickShare(page);
  toggleTrajectory(page);
  assert.strictEqual(resumes(page).length, 2);
  // A replay without what the line stands for: the open line asks for
  // the task, and the copy, which waits for the same answer, does not.
  replayed(page, T1_COMPACT);
  assert.strictEqual(resumes(page).length, 3);
  replayed(page, T1_EVENTS.slice(0, 6));
  listed(page, T1_ROWS);
  assert.strictEqual(shares(page).length, 1);
  saved(page);
  // A click asks whatever was asked before it, whose answer may never
  // come: so does the one on the button while the line's request is
  // on its way.  The second answer changes nothing.
  toggleTrajectory(page);
  toggleTrajectory(page);
  assert.strictEqual(resumes(page).length, 4);
  clickShare(page);
  assert.strictEqual(resumes(page).length, 5);
  replayed(page, T1_EVENTS.slice(0, 6));
  assert.strictEqual(taskAsks(page).length, 2);
  replayed(page, T1_EVENTS.slice(0, 6));
  assert.strictEqual(taskAsks(page).length, 2);
  listed(page, T1_ROWS);
  assert.strictEqual(shares(page).length, 2);
});

test('a copy starts over when the screen is not whole by the time the tasks are listed', () => {
  const page = makePage({stored: 'on'});
  const {win, tabId} = page;
  loadMainCss(win);
  // The two minutes an export waits for its answers (setShareInFlight).
  const waits = recordTimers(win, 2 * MIN);
  startTask(page);
  named(page, 't1');
  send(win, {type: 'tool_result', name: 'Read', content: 'data', tabId});
  tool(page, 1);
  clickShare(page);
  replayed(page, T1_EVENTS.slice(0, 6));
  assert.strictEqual(taskAsks(page).length, 1);
  // A replay without what the line stands for lands before the tasks
  // are listed (a reconnect's).  No copy is made of that screen: the
  // task is asked for, then the chat's tasks, anew.
  replayed(page, T1_COMPACT);
  assert.strictEqual(resumes(page).length, 1);
  listed(page, T1_ROWS);
  assert.strictEqual(shares(page).length, 0);
  assert.strictEqual(resumes(page).length, 2);
  replayed(page, T1_EVENTS.slice(0, 6));
  assert.strictEqual(taskAsks(page).length, 2);
  assert.deepStrictEqual(gone(page), []);
  // Nobody answers: the copy is given up.  What it kept on the page
  // leaves it, and the button works again.
  fireTimers(waits);
  assert.deepStrictEqual(gone(page), ['fold', 'fold', 'keep "use tabs"']);
  // The answer that comes after all finds a screen that is not whole
  // either: the copy starts over, and is under way again, so that a
  // click starts no second one.
  listed(page, T1_ROWS);
  assert.strictEqual(shares(page).length, 0);
  assert.strictEqual(resumes(page).length, 3);
  clickShare(page);
  assert.strictEqual(resumes(page).length, 3);
  replayed(page, T1_EVENTS.slice(0, 6));
  assert.strictEqual(taskAsks(page).length, 3);
  listed(page, T1_ROWS);
  assert.strictEqual(shares(page).length, 1);
});

// The events of the task `t1` whose `summary` call recounted its first
// file, as the daemon recorded them, and what it sends of them: the
// call without the steps it folded, which a page reads from the daemon
// by the call's place among the task's (`seg`).
const T1_SUMMED = [
  {type: 'prompt', text: 'do something'},
  {type: 'tool_call', name: 'Read', path: 'early.txt'},
  {type: 'tool_result', name: 'Read', content: 'early data'},
  {type: 'tool_call', name: 'summary', description: 'One file.'},
  {type: 'tool_result', name: 'summary', content: 'ok'},
  {type: 'tool_call', name: 'Read', path: 'f1.txt'},
];
const T1_SUMMED_OUTLINE = [
  Object.assign({lazy: {taskId: 't1', seg: 0}}, T1_SUMMED[3]),
  T1_SUMMED[4],
  T1_SUMMED[5],
];

// buildShareableHtml sends a task back to the daemon's panels once
// (`!t.behind`).  The second time has no test: the task is built again
// only when the screen has no panel left with the daemon, so its copy
// has none that could miss its twin.
test('Save chat reads from the daemon the steps of a summary that the listed task ends before', () => {
  const page = makePage({stored: 'on'});
  const {win, tabId} = page;
  loadMainCss(win);
  send(win, {type: 'status', running: true, tabId, startTs: page.now - 2 * MIN});
  replayed(page, T1_SUMMED_OUTLINE);
  assert.deepStrictEqual(gone(page), ['summary fold']);
  // The listed task holds the call: its steps are taken from there,
  // and the page asks the daemon for none.
  clickShare(page);
  replayed(page, T1_SUMMED_OUTLINE);
  listed(page, [{task: 'do something', task_id: 't1', events: T1_SUMMED}]);
  assert.strictEqual(shares(page).length, 1);
  assert.ok(shares(page)[0].html.includes('early data'));
  assert.deepStrictEqual(pieceAsks(page), []);
  saved(page);
  // A listed task that ends before the call (a row an older daemon
  // writes behind its task) has none of them: they are asked of the
  // daemon, as on a click on the call's panel, and the copy waits.
  clickShare(page);
  replayed(page, T1_SUMMED_OUTLINE);
  listed(page, T1_ROWS);
  assert.strictEqual(shares(page).length, 1);
  const ask = pieceAsks(page)[0];
  assert.deepStrictEqual(pieceAsks(page), [
    {type: 'getTaskEvents', taskId: 't1', tabId, token: ask.token, seg: 0},
  ]);
  send(win, {
    type: 'taskEventsPiece',
    taskId: 't1',
    seg: 0,
    token: ask.token,
    events: T1_SUMMED.slice(0, 3),
  });
  assert.strictEqual(shares(page).length, 2);
  assert.ok(shares(page)[1].html.includes('early data'));
});

report('compactMode');
