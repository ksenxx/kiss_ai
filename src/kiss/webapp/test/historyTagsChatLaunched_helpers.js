// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// What the suites of the "... ago" labels of the task-history list
// share (historyTagsChatLaunched.test.js,
// historyTagsChatLaunchedLine.test.js): the page with its clock frozen
// and its 30 s sweeps recorded, and the chat panels of its list.

'use strict';

const {
  makePage: makeChatPage,
  stubRaf,
  loadMainCss,
  recordTimers,
} = require('./simplify2_harness');
// The pages' clock stays at FROZEN_NOW_MS, and the tests date their
// sessions from it (`win.Date.now()`): a label's age is then the
// fixture's, however long after it the page renders.
const {freezeClock, FROZEN_NOW_MS} = require('./history_helpers');

const HOUR_MS = 3600 * 1000;

function makePage() {
  // Every 30 s setTimeout the page arms (the "launched ... ago"
  // sweep) is recorded instead of scheduled, so a test fires it with
  // simplify2_harness.fireTimers without waiting for it.
  let sweeps;
  const {win} = makeChatPage({
    beforeScripts(win) {
      stubRaf(win);
      loadMainCss(win);
      freezeClock(win, FROZEN_NOW_MS);
      sweeps = recordTimers(win, 30000);
    },
  });
  return {win, sweeps};
}

function groups(win) {
  return Array.from(
    win.document.querySelectorAll('#history-list > .history-chat-group'),
  );
}

module.exports = {HOUR_MS, makePage, groups};
