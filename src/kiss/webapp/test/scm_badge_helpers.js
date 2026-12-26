// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// The page and the gitStatus replies shared by the Source Control badge
// suites (scmBadgePoll.test.js, scmBadgeTaskWorktree.test.js).

'use strict';

const {
  makePage: makeChatPage,
  stubRaf,
  fakeMatchMedia,
  fakeIntervals,
} = require('./simplify2_harness');

const WD = '/ws/repo';

/**
 * A remote chat page with a hand-driven interval clock and synchronous
 * animation frames; *narrow* makes the window phone-sized.
 */
function makePage(narrow) {
  let clock;
  const {win, posted} = makeChatPage({
    bodyClass: 'remote-chat',
    extraScripts: ['marked.min.js'],
    beforeScripts(win) {
      clock = fakeIntervals(win);
      stubRaf(win);
      fakeMatchMedia(win, !narrow);
    },
  });
  return {win, posted, clock};
}

/** `n` modified files f0.py, f1.py, ... in the folder `root`. */
function changes(root, n) {
  const rows = [];
  for (let i = 0; i < n; i += 1) {
    rows.push({
      path: 'f' + i + '.py',
      absPath: root + '/f' + i + '.py',
      status: 'M',
      group: 'changes',
    });
  }
  return rows;
}

/** The daemon's gitStatus answer to `token`: `n` files modified in WD. */
function statusReply(token, n) {
  return {
    type: 'gitStatus',
    token,
    workDir: WD,
    repo: WD,
    branch: 'main',
    changes: changes(WD, n),
  };
}

module.exports = {WD, makePage, changes, statusReply};
