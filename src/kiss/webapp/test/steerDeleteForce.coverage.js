// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// Coverage gate: requires 100% line coverage of the code in media/main.js
// that gives a message waiting in a running task's queue its Edit, Force
// and Delete buttons, edits it in place and takes the buttons away
// again (the region fenced by
// `// steer-coverage:start` / `// steer-coverage:end`) when running the
// functional jsdom suite in test/steerDeleteForce.test.js.
//
// A button left on a message the agent has read, or missing from one it
// has not, misleads the user about what a click still does, so an
// unexecuted line there is an untested claim about the queue.

'use strict';

const {gateRegions} = require('./coverage_gate');

gateRegions({
  testFile: 'steerDeleteForce.test.js',
  mark: 'steer',
  label: 'steer message buttons',
  targets: [{file: 'main.js', sourceUrl: 'steer-main.js', regions: 1}],
});
