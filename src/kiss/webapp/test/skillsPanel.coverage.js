// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// The Skills, Extensions and Plugins apps share their search and
// installation code in the skillspanel region of media/main.js.
// The functional jsdom suite must cover every code byte, including
// both arms of a conditional and every short-circuit operand.

'use strict';

const {gateRegions} = require('./coverage_gate');

gateRegions({
  testFile: 'skillsPanel.test.js',
  mark: 'skillspanel',
  label: 'skills panel',
  everyByte: true,
  targets: [{file: 'main.js', sourceUrl: 'skillspanel-main.js', regions: 1}],
});
