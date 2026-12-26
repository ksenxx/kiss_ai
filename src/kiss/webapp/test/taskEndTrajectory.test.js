// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// When a task ends, the chat page folds every event panel of the
// task into one collapsible panel called "Trajectory": the transcript
// then reads as the task's text, the Trajectory, the task's Task Info
// line (a line of the chat, no event panel) and the result.  The
// terminal events (task_done, task_error, task_stopped,
// task_interrupted) fold the tab the event names, a status-only end
// folds too, and a transcript REBUILT from stored events (a reload or
// reattach replay, a neighbouring task spliced in) is folded by its
// replay when the task has ended.  A running task's panels stay in the
// open.  The fold of the transcript on screen is one step.  A browser
// that lays the page out and animates shows that step to a reader who
// follows the chat's end as a move: the rows glide, the panels that
// folded fade where they stood (the tests of the chat's smoothness,
// tests/webapp/test_chat_smoothness.py).  This DOM does neither, so
// here the folded transcript is there at once, with no panel kept
// drawn as one that leaves.  Under a reader who scrolled up the fold
// waits until the transcript has left the screen, so that nothing
// they read moves.  These tests drive the real page end to end
// through window messages, exactly as the daemon does.

'use strict';

const assert = require('assert');
const {
  makePage: makeChatPage,
  send,
  loadMainCss: injectCss,
  readyTabId,
  isDisplayed,
} = require('./simplify2_harness');

function makePage() {
  return makeChatPage({sourceUrl: 'trajectory-main.js'});
}

/** The direct children of *root* that are event panels. */
function eventPanels(root) {
  return Array.from(root.children).filter(
    el => el.classList.contains('ev') || el.classList.contains('llm-panel'),
  );
}

/**
 * Check that *root* holds exactly one Trajectory panel standing
 * between the task's text and its result, collapsed, with every other
 * event panel of the task nested in it, and that the task's one Task
 * Info line stands right after it, before the result.  Returns the
 * panel.
 */
function assertFolded(root, why) {
  const trajectories = Array.from(root.children).filter(el =>
    el.classList.contains('trajectory'),
  );
  assert.strictEqual(trajectories.length, 1, why + ': one Trajectory panel');
  const traj = trajectories[0];
  assert.ok(traj.classList.contains('collapsed'), why + ': collapsed');
  assert.ok(
    traj.classList.contains('collapsible') &&
      traj.classList.contains('ev') &&
      !traj.classList.contains('tc'),
    why + ': a collapsible event panel, not a tool-call panel',
  );
  const hdr = traj.querySelector(':scope > .trajectory-h.collapse-header');
  assert.ok(hdr, why + ': header is the collapse header');
  assert.ok(
    hdr.textContent.startsWith('Trajectory'),
    why + ': header reads Trajectory, got ' + JSON.stringify(hdr.textContent),
  );
  const sub = traj.querySelector(':scope > .trajectory-sub');
  assert.ok(sub && sub.children.length > 0, why + ': holds the event panels');
  const n = sub.children.length;
  assert.strictEqual(
    hdr.querySelector('.collapse-preview').textContent,
    n + (n === 1 ? ' event' : ' events'),
    why + ': preview counts the events',
  );
  for (const el of eventPanels(root)) {
    assert.ok(
      el === traj ||
        el.classList.contains('task-panel') ||
        el.classList.contains('rc'),
      why + ': outside the Trajectory only the task text and the result',
    );
  }
  for (const el of Array.from(sub.children)) {
    assert.ok(
      !el.classList.contains('rc') && !el.classList.contains('task-panel'),
      why + ': neither the result nor the task text is folded',
    );
  }
  // The Task Info line is no event panel, so the fold leaves it out:
  // the page's one line (#task-info) for the tab's own task, a line
  // of its own for a neighbouring task.
  const lines = Array.from(root.children).filter(el =>
    el.classList.contains('task-info'),
  );
  assert.strictEqual(lines.length, 1, why + ': one Task Info line');
  const info = lines[0];
  assert.ok(
    info.matches('.chat-line:not(.ev):not(.llm-panel)'),
    why + ': a line of the chat, not an event panel',
  );
  assert.strictEqual(
    traj.nextElementSibling,
    info,
    why + ': the Task Info line follows the Trajectory',
  );
  assert.strictEqual(
    info.id,
    root.id === 'output' ? 'task-info' : '',
    why + ": the tab's own line on its transcript, a neighbour's on its own",
  );
  const after = [];
  for (let el = info.nextElementSibling; el; el = el.nextElementSibling) {
    after.push(el);
  }
  assert.ok(
    after.every(
      el => !el.classList.contains('ev') || el.classList.contains('rc'),
    ),
    why + ': the result follows the Task Info line',
  );
  return traj;
}

/**
 * Stream a small real task: prompt, thoughts, three tools, finish. The
 * prompt and every tool panel start folded; the Thoughts panels never
 * fold.
 */
function streamTask(win, tabId) {
  send(win, {type: 'status', running: true, tabId, startTs: Date.now()});
  send(win, {type: 'setTaskText', text: 'do something', tabId});
  send(win, {type: 'clear', tabId});
  send(win, {type: 'prompt', text: 'do something', tabId});
  send(win, {type: 'thinking_start', tabId});
  send(win, {type: 'thinking_delta', text: 'planning', tabId});
  send(win, {type: 'tool_call', name: 'Bash', command: 'ls', tabId});
  send(win, {type: 'tool_result', name: 'Bash', content: 'ok', tabId});
  send(win, {type: 'thinking_delta', text: 'checking', tabId});
  send(win, {type: 'tool_call', name: 'Read', path: 'a.txt', tabId});
  send(win, {type: 'tool_result', name: 'Read', content: 'aaa', tabId});
  send(win, {type: 'thinking_delta', text: 'wrapping up', tabId});
  send(win, {
    type: 'tool_call',
    name: 'finish',
    tabId,
    extras: {summary: 'done'},
  });
}

function finishTask(win, tabId) {
  send(win, {type: 'result', summary: '<p>done</p>', success: true, tabId});
  send(win, {
    type: 'task_done',
    tabId,
    startTs: Date.now() - 5000,
    endTs: Date.now(),
  });
  send(win, {type: 'status', running: false, tabId});
}

function clickHeader(win, panel) {
  panel
    .querySelector(':scope > .collapse-header')
    .dispatchEvent(new win.MouseEvent('click', {bubbles: true}));
}

/** The event panels of the task's steps that stand on *root* itself. */
function stepPanels(root) {
  return eventPanels(root).filter(
    el => !el.classList.contains('task-panel') && !el.classList.contains('rc'),
  );
}

/**
 * Make *O* a window of 200px on 1000px of transcript and scroll it
 * to *top* as its reader would: off its end, the chat is held there.
 */
function readerScrollsTo(win, O, top) {
  let scrollTop = 0;
  Object.defineProperty(O, 'scrollHeight', {value: 1000, configurable: true});
  Object.defineProperty(O, 'clientHeight', {value: 200, configurable: true});
  Object.defineProperty(O, 'scrollTop', {
    get: () => scrollTop,
    set: value => {
      scrollTop = value;
    },
    configurable: true,
  });
  O.scrollTop = top;
  O.dispatchEvent(new win.Event('scroll'));
}

// A task finishing on the visible tab folds every event panel into one
// collapsed Trajectory panel between the task's text and its result;
// a click on its header opens it and shows the panels it holds, a
// second click folds it again.  A trailing event (usage_info) leaves
// the fold alone.
function testVisibleFinishFoldsTrajectory() {
  const {win, posted} = makePage();
  injectCss(win);
  const tabId = readyTabId(posted);
  const O = win.document.getElementById('output');
  streamTask(win, tabId);
  const streamed = eventPanels(O).filter(
    el => !el.classList.contains('task-panel'),
  );
  assert.ok(streamed.length >= 4, 'precondition: the stream rendered panels');
  assert.ok(
    !O.querySelector('.trajectory'),
    'a running task has no Trajectory panel',
  );

  finishTask(win, tabId);
  send(win, {type: 'usage_info', tabId, total_tokens: 9, cost: '$0.01'});

  const traj = assertFolded(O, 'visible finish');
  const sub = traj.querySelector(':scope > .trajectory-sub');
  assert.deepStrictEqual(
    Array.from(sub.children),
    streamed,
    'every streamed panel moved into the Trajectory, in order',
  );
  assert.ok(
    O.querySelector(':scope > .task-panel') &&
      O.querySelector(':scope > .task-panel').nextElementSibling === traj,
    'the Trajectory follows the task text',
  );
  const info = win.document.getElementById('task-info');
  assert.strictEqual(
    traj.nextElementSibling,
    info,
    'the Task Info line follows the Trajectory',
  );
  const timeline = info.nextElementSibling;
  assert.ok(
    timeline.matches('.chat-line.compact-timeline.collapsed'),
    'the Timeline line of the task that is over follows it, folded',
  );
  assert.ok(
    timeline.nextElementSibling.classList.contains('rc'),
    'the result follows the lines of the chat',
  );
  const bash = sub.querySelector('.tc-bash');
  assert.ok(!isDisplayed(win, bash), 'a folded Trajectory hides its panels');
  assert.ok(isDisplayed(win, O.querySelector(':scope > .rc')), 'result shown');

  clickHeader(win, traj);
  assert.ok(!traj.classList.contains('collapsed'), 'the header click opens it');
  assert.ok(isDisplayed(win, bash), 'an open Trajectory shows its panels');
  assert.strictEqual(
    traj.querySelector('.collapse-preview').textContent,
    '',
    'an open Trajectory shows no preview',
  );
  send(win, {type: 'usage_info', tabId, total_tokens: 9, cost: '$0.01'});
  assert.ok(
    !traj.classList.contains('collapsed'),
    'a trailing event must not re-fold a Trajectory the user opened',
  );
  clickHeader(win, traj);
  assert.ok(traj.classList.contains('collapsed'), 'the second click folds it');
  assert.ok(!isDisplayed(win, bash), 'folded again: panels hidden');
  win.close();
  console.log('  ok - a visible finish folds the panels into a Trajectory');
}

// A terminal event without a tabId (an old daemon) folds the visible
// transcript.
function testUntaggedFinishFoldsVisibleTab() {
  const {win, posted} = makePage();
  const tabId = readyTabId(posted);
  const O = win.document.getElementById('output');
  streamTask(win, tabId);
  send(win, {type: 'result', summary: 'd', success: true, tabId});
  send(win, {type: 'task_done'});
  assertFolded(O, 'untagged task_done');
  send(win, {type: 'status', running: false, tabId});
  send(win, {type: 'usage_info', tabId, total_tokens: 9, cost: '$0.01'});
  assertFolded(O, 'untagged task_done, after status and usage_info');
  win.close();
  console.log('  ok - an untagged finish folds the visible transcript');
}

// A task that ends in error on a BACKGROUND tab folds that tab's
// detached fragment, so the error's switch onto it shows the Trajectory.
function testBackgroundErrorFinishFoldsFragment() {
  const {win, posted} = makePage();
  const rootId = readyTabId(posted);
  const O = win.document.getElementById('output');

  send(win, {type: 'new_tab', task_id: 'bg-task', taskId: ''});
  const resume = posted.find(
    m => m.type === 'resumeSession' && m.taskId === 'bg-task',
  );
  assert.ok(resume, 'new_tab must open a background tab');
  const bgId = resume.tabId;
  assert.notStrictEqual(bgId, rootId, 'the new tab is a background tab');

  streamTask(win, bgId);
  assert.ok(
    !O.querySelector('.trajectory'),
    'the background stream leaves the visible tab alone',
  );
  send(win, {type: 'task_error', tabId: bgId, text: 'boom'});
  send(win, {type: 'status', running: false, tabId: bgId});

  // The error pulled the user onto the finished tab (focusFinishedTab).
  const traj = assertFolded(O, 'background task_error');
  assert.ok(
    traj.querySelector('.trajectory-sub .tc-bash'),
    'the fragment folded the Bash panel',
  );
  win.close();
  console.log('  ok - a background task_error folds its fragment');
}

// A task that ends without a terminal event this client saw (the
// daemon's status-only end) folds on the status; a late event panel
// joins the existing Trajectory at the next end instead of opening a
// second one.
function testStatusOnlyEndFoldsAndRefolds() {
  const {win, posted} = makePage();
  const tabId = readyTabId(posted);
  const O = win.document.getElementById('output');
  streamTask(win, tabId);
  send(win, {type: 'result', summary: 'd', success: true, tabId});
  send(win, {type: 'status', running: false, tabId});
  const traj = assertFolded(O, 'status-only end');
  const sub = traj.querySelector('.trajectory-sub');
  assert.strictEqual(sub.querySelectorAll('.tc-bash').length, 1);

  send(win, {type: 'tool_call', name: 'Bash', command: 'late', tabId});
  send(win, {type: 'tool_result', name: 'Bash', content: 'late', tabId});
  assert.ok(
    eventPanels(O).some(el => el.classList.contains('tc-bash')),
    'the late panel lands on the transcript',
  );
  send(win, {type: 'task_done', tabId});
  const again = assertFolded(O, 'terminal event after a status-only end');
  assert.strictEqual(again, traj, 'the same Trajectory panel adopts');
  assert.strictEqual(
    sub.querySelectorAll('.tc-bash').length,
    2,
    'the late panel joined the Trajectory',
  );
  const count = sub.children.length;
  send(win, {type: 'status', running: false, tabId});
  assert.strictEqual(
    sub.children.length,
    count,
    'an end with nothing new to fold changes nothing',
  );
  win.close();
  console.log('  ok - a status-only end folds; a later end reuses the panel');
}

// A transcript rebuilt from stored events (reload / reattach replay) of
// a task that has ended is folded by the replay itself, before any
// status event: the panels keep their collapsed digest inside the
// Trajectory, and the result stays outside.
function testReplayOfFinishedTaskFolds() {
  const {win, posted} = makePage();
  injectCss(win);
  const tabId = readyTabId(posted);
  const O = win.document.getElementById('output');
  send(win, {
    type: 'task_events',
    tabId,
    task: 'replayed task',
    task_id: 'replayed-1',
    events: [
      {type: 'prompt', text: 'do something'},
      {type: 'tool_call', name: 'Bash', command: 'ls'},
      {type: 'tool_result', name: 'Bash', content: 'ok'},
      {type: 'result', summary: '<p>done</p>', success: true},
      {type: 'task_done'},
    ],
  });
  const traj = assertFolded(O, 'replayed finished task');
  const bash = traj.querySelector('.trajectory-sub .tc-bash');
  assert.ok(bash, 'the replay folded the tool panel into the Trajectory');
  assert.ok(bash.classList.contains('collapsed'), 'digest kept inside');
  assert.ok(!isDisplayed(win, bash), 'hidden until the Trajectory opens');
  clickHeader(win, traj);
  assert.ok(isDisplayed(win, bash), 'one click away');
  send(win, {type: 'status', running: false, tabId});
  assert.ok(
    !traj.classList.contains('collapsed'),
    'the status that follows the replay must not re-fold an opened panel',
  );
  win.close();
  console.log('  ok - a replayed finished task is folded by the replay');
}

// The replay of a RUNNING task (a reload mid-run: the daemon's
// status running:true precedes task_events) keeps its panels in the
// open; the terminal event folds them when the task ends.
function testRunningReplayStaysOpenUntilTheEnd() {
  const {win, posted} = makePage();
  const tabId = readyTabId(posted);
  const O = win.document.getElementById('output');
  send(win, {type: 'status', running: true, tabId, startTs: Date.now()});
  send(win, {
    type: 'task_events',
    tabId,
    task: 'running task',
    task_id: 'running-1',
    events: [
      {type: 'prompt', text: 'do something'},
      {type: 'tool_call', name: 'Bash', command: 'ls'},
      {type: 'tool_result', name: 'Bash', content: 'ok'},
    ],
  });
  assert.ok(
    !O.querySelector('.trajectory'),
    'a running task replays without a Trajectory panel',
  );
  send(win, {type: 'tool_call', name: 'Read', path: 'b.txt', tabId});
  send(win, {type: 'tool_result', name: 'Read', content: 'bbb', tabId});
  finishTask(win, tabId);
  const traj = assertFolded(O, 'running replay, then finish');
  assert.ok(
    traj.querySelector('.trajectory-sub .tc-bash') &&
      traj.querySelector('.trajectory-sub .tc-path'),
    'the replayed and the live panels fold together',
  );
  win.close();
  console.log('  ok - a running replay folds only when the task ends');
}

// A neighbouring task's replayed transcript, spliced in while the live
// task runs, gets its own Trajectory in its own container; the live
// task's panels stay open until its finish, which folds only them.
function testAdjacentReplayFoldsItsOwnContainer() {
  const {win, posted} = makePage();
  const tabId = readyTabId(posted);
  const O = win.document.getElementById('output');
  send(win, {type: 'status', running: true, tabId, startTs: Date.now()});
  send(win, {type: 'setTaskText', text: 'do something', tabId});
  send(win, {type: 'tool_call', name: 'Bash', command: 'ls', tabId});
  send(win, {type: 'tool_result', name: 'Bash', content: 'ok', tabId});
  send(win, {
    type: 'adjacent_task_events',
    direction: 'prev',
    task: 'do something',
    task_id: 'earlier-run',
    events: [
      {type: 'tool_call', name: 'Bash', command: 'echo old'},
      {type: 'tool_result', name: 'Bash', content: 'old'},
      {type: 'result', summary: 'old done', success: true},
      {type: 'task_done'},
    ],
  });
  const adjacent = O.querySelector('.adjacent-task[data-task="do something"]');
  assert.ok(adjacent, 'the adjacent task container must render');
  assertFolded(adjacent, 'adjacent replay');
  assert.ok(
    !Array.from(O.children).some(el => el.classList.contains('trajectory')),
    'the live task has no Trajectory while it runs',
  );
  assert.ok(
    O.querySelector(':scope > .tc-bash'),
    'the live Bash panel is still on the transcript',
  );

  send(win, {type: 'result', summary: 'new done', success: true, tabId});
  send(win, {type: 'task_done', tabId});
  const live = assertFolded(O, 'live finish beside an adjacent task');
  assert.ok(
    !live.querySelector('.adjacent-task'),
    'the neighbour is not folded into the live Trajectory',
  );
  assert.strictEqual(
    adjacent.querySelectorAll('.trajectory').length,
    1,
    'the neighbour keeps its own single Trajectory',
  );
  win.close();
  console.log('  ok - an adjacent replay folds its own container');
}

// A terminal event for a tab this client no longer has, or for a
// background tab with nothing streamed, is a no-op; the visible tab
// folds only on its own end.
function testTerminalEventsForOtherTabsAreNoOps() {
  const {win, posted} = makePage();
  const tabId = readyTabId(posted);
  const O = win.document.getElementById('output');
  streamTask(win, tabId);

  send(win, {type: 'task_stopped', tabId: 'no-such-tab'});
  send(win, {type: 'status', running: false, tabId: 'no-such-tab'});
  send(win, {type: 'new_tab', task_id: 'idle-task', taskId: ''});
  const resume = posted.find(
    m => m.type === 'resumeSession' && m.taskId === 'idle-task',
  );
  // The stop names a background tab with no streamed fragment; its
  // focusFinishedTab switch is undone by picking home again in the
  // Chats panel (switchToTab), which retires nothing.
  send(win, {type: 'task_stopped', tabId: resume.tabId});
  assert.ok(
    win._testApi.openTabs().some(t => t.id === tabId),
    'the original tab is still open',
  );
  win._testApi.switchToTab(tabId);
  assert.strictEqual(win._testApi.getActiveTabId(), tabId, 'home is on screen');
  assert.ok(
    !O.querySelector('.trajectory'),
    "other tabs' terminal events must not fold the visible transcript",
  );
  finishTask(win, tabId);
  assertFolded(O, 'own finish after other tabs ended');
  win.close();
  console.log('  ok - terminal events for other tabs are no-ops');
}

/**
 * Check that no panel of *root* is kept drawn as one that leaves: the
 * page shows no picture of one, and no panel of a Trajectory has a
 * place or a width of its own.
 */
function assertNothingLeaving(root, why) {
  assert.strictEqual(
    root.ownerDocument.querySelectorAll('.rows-left').length,
    0,
    why + ': no picture of a panel',
  );
  const placed = Array.from(
    root.querySelectorAll('.trajectory-sub > *'),
  ).filter(el => el.style.top || el.style.left || el.style.width);
  assert.deepStrictEqual(placed, [], why + ': no panel placed');
}

// The fold of the transcript on screen, under a reader who follows
// the chat's end, where the page cannot show the change as a move (no
// layout, no Element.animate): the folded transcript is there in the
// task that ends the run, and no panel is kept drawn as one that
// leaves.  A fold that follows (a late panel, then the terminal
// event) is there the same way.
function testVisibleFoldIsThereAtOnce() {
  const {win, posted} = makePage();
  injectCss(win);
  const tabId = readyTabId(posted);
  const O = win.document.getElementById('output');
  streamTask(win, tabId);
  send(win, {type: 'result', summary: 'd', success: true, tabId});
  send(win, {type: 'status', running: false, tabId});
  assertFolded(O, 'a fold with no move');
  assertNothingLeaving(O, 'after the fold');

  send(win, {type: 'tool_call', name: 'Bash', command: 'late', tabId});
  send(win, {type: 'task_done', tabId});
  assertFolded(O, 'a second fold');
  assertNothingLeaving(O, 'after the second fold');
  win.close();
  console.log('  ok - the fold of the transcript on screen is there at once');
}

// Under a reader who scrolled up, the end of the task leaves the
// panels of the transcript on screen where they stand: no Trajectory
// panel, and none of the lines a finished task has after its Task
// Info line.  The fold is due: it is done once the transcript has
// left the screen, and the transcript comes back folded.  A task with
// no panel to fold leaves nothing due.
function testHeldReaderFoldsOffScreen() {
  const {win, posted} = makePage();
  const tabId = readyTabId(posted);
  const O = win.document.getElementById('output');
  streamTask(win, tabId);
  const streamed = stepPanels(O);
  readerScrollsTo(win, O, 100);
  finishTask(win, tabId);
  assert.ok(
    !O.querySelector('.trajectory'),
    'no fold under a reader who scrolled up',
  );
  assert.deepStrictEqual(
    stepPanels(O),
    streamed,
    'the panels stand where they stood',
  );
  assert.ok(
    streamed[0].classList.contains('fold-due'),
    'the fold is due on the first of them',
  );
  assert.ok(
    !O.querySelector('.compact-timeline'),
    'the Timeline line waits with the fold',
  );

  send(win, {type: 'new_tab', task_id: 'other-task', taskId: ''});
  const other = posted.find(
    m => m.type === 'resumeSession' && m.taskId === 'other-task',
  );
  win._testApi.switchToTab(other.tabId);
  win._testApi.switchToTab(tabId);
  assertFolded(O, 'back on screen');
  assert.ok(!O.querySelector('.fold-due'), 'the fold is no longer due');
  win.close();

  const bare = makePage();
  const bareTab = readyTabId(bare.posted);
  const bareO = bare.win.document.getElementById('output');
  send(bare.win, {type: 'status', running: true, tabId: bareTab});
  send(bare.win, {type: 'setTaskText', text: 'do nothing', tabId: bareTab});
  send(bare.win, {type: 'clear', tabId: bareTab});
  readerScrollsTo(bare.win, bareO, 100);
  send(bare.win, {type: 'task_done', tabId: bareTab});
  assert.ok(
    !bareO.querySelector('.fold-due, .trajectory'),
    'a task with no panel to fold leaves nothing due',
  );
  bare.win.close();
  console.log('  ok - under a reader who scrolled up the fold waits');
}

function main() {
  testVisibleFinishFoldsTrajectory();
  testUntaggedFinishFoldsVisibleTab();
  testBackgroundErrorFinishFoldsFragment();
  testStatusOnlyEndFoldsAndRefolds();
  testReplayOfFinishedTaskFolds();
  testRunningReplayStaysOpenUntilTheEnd();
  testAdjacentReplayFoldsItsOwnContainer();
  testTerminalEventsForOtherTabsAreNoOps();
  testVisibleFoldIsThereAtOnce();
  testHeldReaderFoldsOffScreen();
  console.log('taskEndTrajectory: all tests passed');
}

main();
