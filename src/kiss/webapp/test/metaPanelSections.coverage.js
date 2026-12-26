// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// Coverage gate: requires 100% line coverage of the side panel's
// SECTIONS code in media/main.js (the region fenced by
// `// metasections-coverage:start` / `// metasections-coverage:end`)
// when running the functional jsdom suites
// test/metaPanelSections.test.js and
// test/metaPanelSectionsStack.test.js.  They drive every branch --
// independent toggles, weighted shares, saved and reset layouts,
// hidden, static and draggable separators, keyboard, double-click
// and pointer resizing, and a window without localStorage.

'use strict';

const {gateRegions} = require('./coverage_gate');

gateRegions({
  testFile: ['metaPanelSections.test.js', 'metaPanelSectionsStack.test.js'],
  mark: 'metasections',
  label: 'side panel sections',
  everyByte: true,
  targets: [{file: 'main.js', sourceUrl: 'metasections-main.js', regions: 1}],
});
