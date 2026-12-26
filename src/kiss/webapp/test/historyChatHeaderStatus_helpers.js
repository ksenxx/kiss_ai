// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

'use strict';

// What the suites of the collapsible chat panel's header share
// (historyChatHeaderStatus.test.js, historyChatHeaderStatusIcon.test.js):
// the page, its rows, and where a chat's header and a task's row carry
// their status icon.

const assert = require('assert');
const {makePage: makeChatPage} = require('./simplify2_harness');
const {
  makeRow: helperMakeRow,
  chatHeader: header,
  freezeClockAndStyle,
} = require('./history_helpers');

// The page clock, frozen so "ago" / "left" labels and the bounded
// optimistic rename do not depend on how long the host takes.
const FROZEN_NOW_MS = 1_700_500_000_000;

function makePage() {
  return makeChatPage({
    bodyClass: 'remote-chat',
    beforeScripts: win => freezeClockAndStyle(win, FROZEN_NOW_MS),
  });
}

function openSidebar(win) {
  win.document.getElementById('sidebar').classList.add('open');
}

/** A row titled after its task id that is still open (`endTs: 0`). */
function makeRow(overrides) {
  return helperMakeRow({
    title: 'task ' + overrides.task_id,
    endTs: 0,
    ...overrides,
  });
}

function group(win, chatId) {
  const g = win.document.querySelector(
    '#history-list .history-chat-group[data-chat-id="' + chatId + '"]',
  );
  assert.ok(g, 'chat panel for ' + chatId);
  return g;
}

function headerMark(win, chatId) {
  return header(win, chatId).querySelector(':scope > .history-chat-status');
}

function rowByTask(win, taskId) {
  const rows = win.document.querySelectorAll('#history-list .sidebar-item');
  for (const r of rows) {
    const t = r.querySelector('.sidebar-item-text');
    if (t && t.textContent === 'task ' + taskId) return r;
  }
  assert.fail('no row for task ' + taskId);
}

function rowMark(win, taskId) {
  return rowByTask(win, taskId).querySelector(
    '.sidebar-item-running, .sidebar-item-failed, .sidebar-item-completed',
  );
}

module.exports = {
  makePage,
  openSidebar,
  makeRow,
  group,
  headerMark,
  rowByTask,
  rowMark,
};
