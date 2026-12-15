// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// Coverage gate for the desktop pane layout of media/main.js: every
// branch between the `panelayout-coverage:start` / `:end` marks (the
// panes' columns, their handles and their grips) must be executed by
// paneLayout.test.js.

'use strict';

const {gateRegions} = require('./coverage_gate');

gateRegions({
  testFile: 'paneLayout.test.js',
  mark: 'panelayout',
  label: 'pane layout',
  everyByte: true,
  targets: [{file: 'main.js', sourceUrl: 'panelayout-main.js', regions: 1}],
});
