// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
'use strict';

// Helpers shared by the suites of the side panel's phone drawer and of the
// task update (remoteMetaMobileDrawer, remoteMetaPanelInfo,
// sidebarChatModeDrawerAndComposer, compactMode): the drawer's open
// state, the getTaskUpdate polls the page posts and the daemon's reply
// to one, the page they boot and the click on its Task Info line.

const assert = require('assert');
const {
  makePage,
  click,
  send,
  ofType,
  stubRaf,
  fakeIntervals,
  fakeMatchMedia,
} = require('./simplify2_harness');

// How often main.js polls for the task update while it is on screen.
const POLL_MS = 5000;

/**
 * A remote-chat page on a fake clock (`clock.tick`) whose media query
 * for a desktop width answers `desktopMatches` until `setDesktop` turns
 * it; its window goes into `windows`, the windows a suite's runner
 * closes (makeRunner({windows})).
 */
function makeDrawerPage(windows, desktopMatches) {
  let setDesktop;
  let clock;
  const {win, posted} = makePage({
    bodyClass: 'remote-chat',
    extraScripts: ['marked.min.js'],
    beforeScripts(w) {
      stubRaf(w);
      setDesktop = fakeMatchMedia(w, desktopMatches);
      clock = fakeIntervals(w);
    },
  });
  windows.push(win);
  return {win, posted, setDesktop, clock};
}

/** Open the Task Info line of the task on screen, or fold it: a click. */
function clickTaskInfo(win) {
  const hdr = win.document.querySelector('#output > #task-info > .tc-h');
  assert.ok(hdr, 'the Task Info line stands in the chat');
  click(win, hdr);
}

/** Whether the meta drawer is open. */
function drawerOpen(win) {
  return win.document.getElementById('meta-panel').classList.contains('open');
}

/**
 * Every getTaskUpdate poll posted so far, oldest first: what the
 * progress on screen asks.  The page's word that the chat of a running
 * task is on its screen or has left it is a getTaskUpdate too, told
 * by its `visible`, and no poll (taskUpdatePolling.test.js covers it).
 */
function polls(wv) {
  return ofType(wv.posted, 'getTaskUpdate').filter(
    m => m.visible === undefined,
  );
}

/** How many getTaskUpdate polls the page has posted. */
function pollCount(wv) {
  return polls(wv).length;
}

/** The newest getTaskUpdate poll (asserting one has fired). */
function lastPoll(wv) {
  const poll = polls(wv).pop();
  assert.ok(poll, 'a getTaskUpdate poll must have fired');
  return poll;
}

/** A complete taskUpdate reply to *poll*; *fields* override the defaults. */
function replyToPoll(win, poll, fields) {
  send(
    win,
    Object.assign(
      {
        type: 'taskUpdate',
        tabId: poll.tabId,
        token: poll.token,
        taskId: 'task-1',
        exists: true,
        sig: 'sig-1',
        content: '',
        error: '',
        running: false,
        cost: 0,
        updatedAt: 0,
        dueAt: 0,
      },
      fields,
    ),
  );
}

module.exports = {
  POLL_MS,
  makeDrawerPage,
  clickTaskInfo,
  drawerOpen,
  polls,
  pollCount,
  lastPoll,
  replyToPoll,
};
