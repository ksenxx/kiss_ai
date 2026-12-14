// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// Helpers shared by the compact mode suites (compactMode*.test.js): a
// chat page booted on its own clock, the events of a running task and
// of a question the agent asks, and how the transcript on screen reads.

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
 * setting this browser kept ('on' / 'off'); `opts.url: null` opens a
 * browser whose localStorage throws; `opts.layout` is the layout the
 * window's width gives the page ('mobile': under 900px wide, or
 * 'desktop'), which `page.widen(desktop)` changes; a page given none
 * cannot tell its width.  `page.now` is what the page's
 * Date.now() returns; `page.clock.tick(ms)` fires its intervals.
 * Animation frames run at once, unless `opts.frames` is 'queued':
 * then `page.frames.run()` runs the ones pending, as a browser does
 * before its next paint.
 */
function makePage(opts) {
  const {stored, url, frames, layout} = opts || {};
  let clock;
  let raf;
  let widen;
  const {win, posted} = makeChatPage({
    url,
    sourceUrl: 'compactmode-main.js',
    extraScripts: ['marked.min.js'],
    beforeScripts(w) {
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

/** One complete Read tool call of `f<n>.txt` (its call and its result). */
function tool(page, n, tabId) {
  const id = tabId || page.tabId;
  send(page.win, {type: 'tool_call', name: 'Read', path: `f${n}.txt`, tabId: id});
  send(page.win, {type: 'tool_result', name: 'Read', content: 'data', tabId: id});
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

/**
 * The parts of the transcript on screen that are in sight, but the
 * Timeline line: it stands right before the Live card whenever the
 * card is there, and only then, which is checked here.  The tests of
 * the line itself end compactMode.test.js.
 */
function inSight(page) {
  const line = timeline(page);
  assert.strictEqual(
    line ? line.nextElementSibling : null,
    page.O.querySelector(':scope > #compact-live'),
    'the Timeline line stands right before the Live card, and only with it',
  );
  return Array.from(page.O.children).filter(
    el => el !== line && !outOfSight(page, el),
  );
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
};
