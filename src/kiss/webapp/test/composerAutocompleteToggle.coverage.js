// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// Coverage gate: requires 100% line coverage of the code of the
// composer's "Turn off autocomplete" button in media/main.js (the region
// fenced by `// autocomplete-coverage:start` / `// autocomplete-coverage:end`)
// when running the jsdom suite in test/composerAutocompleteToggle.test.js.
// A line counts as covered only when every byte of its code ran, so an
// untaken `return`, `&&` operand or `?:` arm on a line that otherwise ran
// fails the gate too: full line coverage here is full branch coverage.

'use strict';

const {gateRegions} = require('./coverage_gate');

gateRegions({
  testFile: 'composerAutocompleteToggle.test.js',
  mark: 'autocomplete',
  label: 'composer autocomplete button',
  everyByte: true,
  targets: [{file: 'main.js', sourceUrl: 'autocomplete-main.js', regions: 1}],
});
