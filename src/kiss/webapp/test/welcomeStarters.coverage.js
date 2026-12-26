// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// Coverage gate for the welcome screen's starters and its leave in
// media/main.js: every branch between the `welcomestarters-coverage:start`
// / `:end` marks (the leave that is seen and the one that is not, the
// welcome screen held out of sight at a reload, the starters, the
// welcome screen of a chat the daemon says has no task, in an offer
// of its transcript or in the answer to a request for one) must be
// executed by welcomeStarters.test.js.

'use strict';

const {gateRegions} = require('./coverage_gate');

gateRegions({
  testFile: 'welcomeStarters.test.js',
  mark: 'welcomestarters',
  label: 'welcome starters',
  everyByte: true,
  targets: [{file: 'main.js', sourceUrl: 'welcomestarters-main.js', regions: 7}],
});
