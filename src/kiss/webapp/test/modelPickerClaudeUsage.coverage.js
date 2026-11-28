// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// Coverage gate: requires 100% line coverage of the code in media/main.js
// that makes the model picker's tooltip the Claude plan usage of a cc/
// model (the region fenced by `// ccusage-coverage:start` /
// `// ccusage-coverage:end`) when running the functional jsdom suite in
// test/modelPickerClaudeUsage.test.js.
//
// That code words how much of a plan's limits is used and when they
// reset, so an unexecuted line there is a number the user may read that
// no test has looked at.

'use strict';

const {gateRegions} = require('./coverage_gate');

gateRegions({
  testFile: 'modelPickerClaudeUsage.test.js',
  mark: 'ccusage',
  label: 'model picker Claude plan usage tooltip',
  targets: [{file: 'main.js', sourceUrl: 'ccusage-main.js', regions: 1}],
});
