// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// Coverage gate: requires 100% line coverage of the composer's Save
// button and its "Save Prompt" dialog in media/main.js (the regions
// fenced by `// promptsave-coverage:start` / `// promptsave-coverage:end`:
// the dialog's save code, and the lines its 'save' mode added to the
// folder dialog and to the routing of the daemon's answers) when running
// the jsdom suite in test/composerSavePrompt.test.js.  A line counts as
// covered only when every byte of its code ran, so an untaken `return`,
// `||` operand or `?:` arm on a line that otherwise ran fails the gate
// too: full line coverage here is full branch coverage.

'use strict';

const {gateRegions} = require('./coverage_gate');

gateRegions({
  testFile: 'composerSavePrompt.test.js',
  mark: 'promptsave',
  label: 'composer save prompt dialog',
  everyByte: true,
  targets: [{file: 'main.js', sourceUrl: 'promptsave-main.js', regions: 9}],
});
