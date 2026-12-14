// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// Coverage gate of the regions of media/main.js fenced by
// `// sharing-coverage:start` / `// sharing-coverage:end`: the answers
// a page sends to the question of a running task and holds for it,
// what the page does with the `access` a daemon states for the chats,
// tasks and projects it lists, and the two menus of the Chats panel
// under a window that changes size.  Every byte of every code line of
// the 24 regions must have run, so an untaken arm of a `?:`, `||` or
// `&&` fails the gate as an untested line does.
//
// The functional jsdom suites are run in turn and their coverage is
// added up: test/questionAnswers.test.js (the answers to a question)
// and test/historyOwnItems.test.js (the items a daemon lists and the
// menus).

'use strict';

const {gateRegions} = require('./coverage_gate');

gateRegions({
  testFile: ['questionAnswers.test.js', 'historyOwnItems.test.js'],
  mark: 'sharing',
  label: 'sharing',
  everyByte: true,
  targets: [{file: 'main.js', sourceUrl: 'sharing-main.js', regions: 24}],
});
