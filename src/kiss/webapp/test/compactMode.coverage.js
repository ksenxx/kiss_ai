// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// Coverage gate: requires 100% line coverage of the compact mode of the
// chat transcript in media/main.js (the regions fenced by
// `// compactmode-coverage:start` / `// compactmode-coverage:end`: the
// mode itself and its branches in the restore of a tab, the streaming
// fold, the flush of streamed text, the head and the tail of a live
// event and the question panel) when running the functional jsdom
// suites test/compactMode.test.js and test/compactModeQuestions.test.js
// (the questions the agent asks).  A line counts as covered only
// when every byte of its code ran, so an untaken `return`, `||` operand
// or `?:` arm on a line that otherwise ran fails the gate too: full
// line coverage here is full branch coverage.

'use strict';

const {gateRegions} = require('./coverage_gate');

gateRegions({
  testFile: ['compactMode.test.js', 'compactModeQuestions.test.js'],
  mark: 'compactmode',
  label: 'compact mode',
  everyByte: true,
  targets: [{file: 'main.js', sourceUrl: 'compactmode-main.js', regions: 8}],
});
