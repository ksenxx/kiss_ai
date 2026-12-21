// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// Coverage gate: requires 100% line coverage of the lines of the chat
// in media/main.js (the region fenced by `// chatlines-coverage:start`
// / `// chatlines-coverage:end`: the Task Info line of a task and
// compact mode's Artifacts line) when running the functional jsdom
// suite test/chatLines.test.js.  A line counts as covered only when
// every byte of its code ran, so an untaken `return`, `||` operand or
// `?:` arm on a line that otherwise ran fails the gate too: full line
// coverage here is full branch coverage.

'use strict';

const {gateRegions} = require('./coverage_gate');

gateRegions({
  testFile: 'chatLines.test.js',
  mark: 'chatlines',
  label: 'chat lines',
  everyByte: true,
  targets: [{file: 'main.js', sourceUrl: 'chatlines-main.js', regions: 1}],
});
