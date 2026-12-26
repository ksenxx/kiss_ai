// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// The Schedule, Connectors and Spend apps, the Recommendations section
// and the chat's machine selector share the sidebarpanels regions of
// media/main.js. The functional jsdom suite must cover every code byte:
// an untaken `return` or `||` operand fails the gate too.

'use strict';

const {gateRegions} = require('./coverage_gate');

gateRegions({
  testFile: 'sidebarPanels.test.js',
  mark: 'sidebarpanels',
  label: 'sidebar panels',
  everyByte: true,
  targets: [
    {file: 'main.js', sourceUrl: 'sidebarpanels-main.js'},
  ],
});
