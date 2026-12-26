// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// Coverage gate for the mark of a result card that arrives live in
// media/main.js: every branch between the `auroracontract-coverage:start`
// / `:end` marks (the card marked when it arrives, not on a replay,
// and the mark taken off) must be executed by auroraContract.test.js.

'use strict';

const {gateRegions} = require('./coverage_gate');

gateRegions({
  testFile: 'auroraContract.test.js',
  mark: 'auroracontract',
  label: 'aurora contract',
  everyByte: true,
  targets: [{file: 'main.js', sourceUrl: 'auroracontract-main.js', regions: 2}],
});
