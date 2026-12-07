// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// Coverage gate of sharing: every byte of every code line of the
// regions of media/main.js fenced by `// sharing-coverage:start` /
// `// sharing-coverage:end` (the Share line of a row menu and its
// dialog, the mark of a shared row, the projects the Sharing filter
// lists, and the tab of a chat another user shared) must have run, so
// an untaken arm of a `?:`, `||` or `&&` fails the gate as an untested
// line does.
//
// The functional jsdom suites are run in turn and their coverage is
// added up: test/sharing.test.js (the menus, the dialog and the
// marks), test/sharedTab.test.js (the tab) and
// test/historySharingFilter.test.js (the filter).

'use strict';

const {gateRegions} = require('./coverage_gate');

gateRegions({
  testFile: [
    'sharing.test.js',
    'sharedTab.test.js',
    'historySharingFilter.test.js',
  ],
  mark: 'sharing',
  label: 'sharing',
  everyByte: true,
  targets: [{file: 'main.js', sourceUrl: 'sharing-main.js', regions: 32}],
});
