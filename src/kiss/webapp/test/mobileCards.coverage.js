// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// Coverage gate for the phone layout's cards of media/main.js: every
// branch between the `mobilecards-coverage:start` / `:end` marks (the
// screen switcher, the cards that follow a finger and turn, and the
// preview iframe's reports) must be executed by mobileCards.test.js.

'use strict';

const {gateRegions} = require('./coverage_gate');

gateRegions({
  testFile: 'mobileCards.test.js',
  mark: 'mobilecards',
  label: 'mobile cards',
  everyByte: true,
  targets: [{file: 'main.js', sourceUrl: 'mobilecards-main.js', regions: 3}],
});
