// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// What the suites of the "... ago" labels of the task-history list
// share (historyTagsChatLaunched.test.js,
// historyTagsChatLaunchedLine.test.js): the page with its clock frozen
// and its timers captured, and the chat panels of its list.

'use strict';

const {
  makePage: makeChatPage,
  stubRaf,
  loadMainCss,
  captureTimers,
} = require('./simplify2_harness');
const {freezeClock} = require('./history_helpers');

const HOUR_MS = 3600 * 1000;
// The pages' clock stays at this instant, and the tests date their sessions
// from it (`win.Date.now()`): a label's age is then the fixture's, however
// long after it the page renders.
const FROZEN_NOW_MS = 1_700_500_000_000;

function makePage() {
  // Every setTimeout the page arms, so a test can fire a long timer
  // (the 30 s "launched ... ago" sweep) without waiting for it.
  let timers;
  const {win, posted} = makeChatPage({
    beforeScripts(win) {
      stubRaf(win);
      loadMainCss(win);
      freezeClock(win, FROZEN_NOW_MS);
      timers = captureTimers(win);
    },
  });
  return {win, posted, timers};
}

function groups(win) {
  return Array.from(
    win.document.querySelectorAll('#history-list > .history-chat-group'),
  );
}

module.exports = {HOUR_MS, makePage, groups};
