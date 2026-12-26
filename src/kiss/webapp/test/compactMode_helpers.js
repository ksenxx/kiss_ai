// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// Helpers shared by the compact mode suites (compactMode*.test.js) and
// the suite of the lines of the chat (chatLines.test.js): a chat page
// booted on its own clock, the events of a running task and of a
// question the agent asks, and how the transcript on screen reads.

'use strict';

const assert = require('assert');
const {
  makePage: makeChatPage,
  send,
  stubRaf,
  queueRaf,
  fakeIntervals,
  readyTabId,
  headerText,
  fakeMatchMedia,
} = require('./simplify2_harness');

// Every page a test built: the runner closes them when it has ended.
const openWindows = [];

const KEY = 'kissCompactMode';
const MIN = 60000;
// Local noon, so every time of a test is on the same day in any zone.
const NOON = new Date(2026, 0, 15, 12, 0, 0).getTime();

/**
 * Boot the chat page at NOON on its own clock.  `opts.stored` is the
 * setting this browser kept ('on' / 'off'; `null`: none, a new
 * browser; left out: 'off'); `opts.url: null` opens a
 * browser whose localStorage throws; `opts.layout` is the layout the
 * window's width gives the page ('mobile': under 900px wide, or
 * 'desktop'), which `page.widen(desktop)` changes; a page given none
 * cannot tell its width.  `page.now` is what the page's
 * Date.now() returns; `page.clock.tick(ms)` fires its intervals.
 * Animation frames run at once, unless `opts.frames` is 'queued':
 * then `page.frames.run()` runs the ones pending, as a browser does
 * before its next paint.  `opts.sourceUrl` names the page script for
 * the coverage gate of the suite (default: the compact mode gate's);
 * `opts.before(win)` runs before the page scripts, for a browser API
 * the suite stands in for.
 */
function makePage(opts) {
  const {
    stored,
    url,
    frames,
    layout,
    sourceUrl = 'compactmode-main.js',
    before,
  } = opts || {};
  let clock;
  let raf;
  let widen;
  const {win, posted} = makeChatPage({
    url,
    // A suite reads without the mode unless it says what was stored;
    // `stored: null` is a new browser, which has the mode on.
    compactMode: stored === undefined ? 'off' : null,
    sourceUrl,
    extraScripts: ['marked.min.js'],
    beforeScripts(w) {
      if (before) before(w);
      clock = fakeIntervals(w);
      if (frames === 'queued') raf = queueRaf(w);
      else stubRaf(w);
      if (stored) w.localStorage.setItem(KEY, stored);
      if (layout) widen = fakeMatchMedia(w, layout === 'desktop');
    },
  });
  openWindows.push(win);
  const page = {
    win,
    posted,
    clock,
    frames: raf,
    widen,
    now: NOON,
    tabId: readyTabId(posted),
    O: win.document.getElementById('output'),
    btn: win.document.getElementById('compact-btn'),
  };
  win.Date.now = () => page.now;
  return page;
}

/**
 * Start a task in tab *tabId* (default: the page's first) the way the
 * daemon does: the running status (started two minutes ago), the task
 * text, the `clear` that opens the transcript, and the prompt echo.
 */
function startTask(page, tabId) {
  const id = tabId || page.tabId;
  send(page.win, {
    type: 'status',
    running: true,
    tabId: id,
    startTs: page.now - 2 * MIN,
  });
  send(page.win, {type: 'setTaskText', text: 'do something', tabId: id});
  send(page.win, {type: 'clear', tabId: id, chat_id: 'chat-' + id});
  send(page.win, {type: 'prompt', text: 'do something', tabId: id});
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

/** Let *ms* (whole seconds) pass on the page's clock, timers included. */
function advance(page, ms) {
  for (let t = 0; t < ms; t += 1000) {
    page.now += 1000;
    page.clock.tick(1000);
  }
}

/** One complete Read tool call of `f<n>.txt` (its call and its result). */
function tool(page, n, tabId) {
  const id = tabId || page.tabId;
  send(page.win, {type: 'tool_call', name: 'Read', path: `f${n}.txt`, tabId: id});
  send(page.win, {type: 'tool_result', name: 'Read', content: 'data', tabId: id});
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

/** Hide the page (its browser tab is in the background), or show it again. */
function setHidden(page, hidden) {
  Object.defineProperty(page.win.document, 'hidden', {
    configurable: true,
    get: () => hidden,
  });
}

/** The agent's `ask_user_question` call *callId*: "Which branch?". */
function askCall(page, callId) {
  send(page.win, {
    type: 'tool_call',
    name: 'ask_user_question',
    extras: {question: 'Which branch?'},
    callId,
    tabId: page.tabId,
  });
}

/** The daemon puts that question to the user, or to *answerer* alone. */
function ask(page, questionId, answerer) {
  const ev = {type: 'askUser', question: 'Which branch?', questionId, tabId: page.tabId};
  if (answerer) ev.answerer = answerer;
  send(page.win, ev);
}

/** The daemon closes the question. */
function askDone(page) {
  send(page.win, {type: 'askUserDone', tabId: page.tabId});
}

/** The result of the question's call: the answer. */
function answer(page) {
  const {win, tabId} = page;
  send(win, {type: 'tool_result', tool_name: 'ask_user_question', content: 'main', tabId});
}

/**
 * How *el*, a child of a transcript, reads: the Live card as its id, a
 * panel as its header (its title and its folded line), with "open: "
 * before one that is not folded, anything else as its text.
 */
function row(el) {
  if (el.id) return '#' + el.id;
  const hdr = el.querySelector('.collapse-header');
  if (!hdr) return el.textContent.trim();
  return (el.classList.contains('collapsed') ? '' : 'open: ') + headerText(hdr);
}

/**
 * Whether main.css keeps *el*, a child of the transcript on screen, out
 * of sight: an event compact mode marked as folded, unless the task's
 * Trajectory line is open (the rule itself is checked with the style
 * sheet loaded, in the test of what that line stands for).
 */
function outOfSight(page, el) {
  return (
    page.O.classList.contains('compact-mode') &&
    !page.O.classList.contains('compact-open') &&
    el.classList.contains('compact-folded')
  );
}

/** The Timeline line of the transcript on screen, or null. */
function timeline(page) {
  return page.O.querySelector(':scope > .compact-timeline');
}

/** The Artifacts line of the transcript on screen, or null. */
function artifacts(page) {
  return page.O.querySelector(':scope > .compact-artifacts');
}

/**
 * The Task Info line of the tab's own task where the transcript on
 * screen shows it, or null.
 */
function taskInfo(page) {
  return page.O.querySelector(':scope > #task-info');
}

/** What a line of the chat is: its id, else its own class. */
function lineName(el) {
  return el.id ? '#' + el.id : '.' + el.classList[1];
}

/**
 * The pictures the tool calls of the tab's own task made, as the
 * transcript on screen holds them, oldest first: the pictures of a
 * tool result, not the ones a message was sent with nor those of
 * another task of the thread.
 */
function pictures(page) {
  return Array.from(
    page.O.querySelectorAll('.tr-images > .tr-img-box > .tr-img'),
  ).filter(img => !img.closest('.sent-files, .adjacent-task'));
}

/** Whether the task of the chat tab on screen runs. */
function running(page) {
  const api = page.win._testApi;
  return api.openTabs().find(t => t.id === api.getActiveTabId()).isRunning;
}

/**
 * Whether the task of the transcript on screen gave its result with
 * compact mode on: the transcript reads as over from there.
 */
function answered(page) {
  return (
    page.win.document.body.classList.contains('compact-mode-on') &&
    !!page.O.querySelector(':scope > .rc:not(.rc-continue)')
  );
}

/**
 * The parts of the transcript on screen that are in sight, but the
 * lines of the chat.  Where those stand is checked here.  With the
 * Live card: the Task Info line, the Timeline line and, only in a
 * transcript whose task has made a picture, the Artifacts line, in
 * that order, right after the task's text and right before the card,
 * which the task's Trajectory line and its events follow (so they
 * do in a transcript without the task's text, where no event stands
 * before the lines).  Without the card: the Task
 * Info line right after the task's Trajectory panel, or after the
 * task's text in a transcript without one (none while a file is
 * shown in the place of the chat); a task that is over, or that gave
 * its result with the mode on, has the Timeline line after it and,
 * if it made a picture, the Artifacts line, and a task that runs has
 * neither.  The tests of the lines
 * themselves are in chatLines.test.js and at the end of
 * compactMode.test.js.
 */
function inSight(page) {
  const kids = Array.from(page.O.children);
  const lines = kids.filter(el => el.classList.contains('chat-line'));
  const card = kids.indexOf(page.O.querySelector(':scope > #compact-live'));
  const want = ['#task-info', '.compact-timeline'];
  if (pictures(page).length) want.push('.compact-artifacts');
  if (card >= 0) {
    assert.deepStrictEqual(
      lines.map(lineName),
      want,
      'the Task Info and Timeline lines stand with the Live card, and ' +
        'the Artifacts line once the task has made a picture',
    );
    assert.deepStrictEqual(
      lines.map(el => kids.indexOf(el)),
      want.map((_, i) => card - want.length + i),
      'the lines stand right before the Live card, in that order',
    );
    const head = kids.slice(0, card - want.length);
    const text = page.O.querySelector(':scope > .task-panel');
    if (text) {
      assert.strictEqual(
        head[head.length - 1],
        text,
        "the lines stand right after the task's text",
      );
    } else {
      assert.ok(
        !head.some(el => el.matches('.ev, .llm-panel')),
        "without the task's text the lines stand before the task's events",
      );
    }
  } else {
    const anchor =
      page.O.querySelector(':scope > .trajectory') ||
      page.O.querySelector(':scope > .task-panel');
    const shown =
      !!anchor &&
      !page.win.document.body.classList.contains('content-tab-open');
    let stand = [];
    if (shown) stand = running(page) && !answered(page) ? ['#task-info'] : want;
    assert.deepStrictEqual(
      lines.map(lineName),
      stand,
      'without the Live card the Task Info line stands alone while the ' +
        'task runs, and before the other lines once it is over',
    );
    assert.deepStrictEqual(
      lines.map(el => kids.indexOf(el)),
      stand.map((_, i) => kids.indexOf(anchor) + 1 + i),
      "the lines follow the task's Trajectory panel or its text, in that order",
    );
  }
  return kids.filter(el => !lines.includes(el) && !outOfSight(page, el));
}

/** What is in sight of the transcript on screen, row by row. */
function sight(page) {
  return inSight(page).map(row);
}

/** What the transcript on screen reads as under the task's text. */
function shape(page) {
  const all = sight(page);
  assert.strictEqual(all[0], 'open: Task', "the task's text heads the transcript");
  return all.slice(1);
}

/** The Trajectory panel of the transcript on screen, or null. */
function trajectory(page) {
  return page.O.querySelector(':scope > .ev.trajectory');
}

/**
 * The event panels the Trajectory line on screen stands for: the ones
 * its panel holds, and those compact mode marked as folded, which
 * stand after it.
 */
function folded(page) {
  const own = trajectory(page).querySelector(':scope > .trajectory-sub').children;
  const marked = page.O.querySelectorAll(':scope > .compact-folded');
  return Array.from(own).concat(Array.from(marked));
}

/** How the events the Trajectory line stands for read, panel by panel. */
function inside(page) {
  return folded(page).map(row);
}

module.exports = {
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
  artifacts,
  taskInfo,
  pictures,
  inSight,
  sight,
  shape,
  trajectory,
  folded,
  inside,
};
