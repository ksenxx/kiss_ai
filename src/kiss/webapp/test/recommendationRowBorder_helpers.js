// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// What the suites of the boxes of the RECOMMENDATIONS subpanel share
// (recommendationRowBorder*.test.js): the suggestions and the page.

'use strict';

const {
  makePage: makeSharedPage,
  stubRaf,
  fakeIntervals,
  fakeMatchMedia,
  loadRemoteCss,
} = require('./simplify2_harness');

const TASKS = [
  'Add a changelog entry for /recommendations',
  'Write an end-to-end test for the Spend heatmap',
  'Fix the flaky terminal tab test',
];

/** Boot a chat page with the remote webapp's real CSS. */
function makePage() {
  const {win} = makeSharedPage({
    extraScripts: ['marked.min.js'],
    beforeScripts: win => {
      stubRaf(win);
      fakeIntervals(win);
      win.ResizeObserver = class {
        observe() {}
      };
      fakeMatchMedia(win, true);
      loadRemoteCss(win);
    },
  });
  return win;
}

module.exports = {TASKS, makePage};
