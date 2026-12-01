// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// Coverage gate: requires 100% line coverage of the code in media/main.js
// that paints the welcome screen with the brand installed on the machine
// the chat's tasks run on (the region fenced by
// `// welcomebrand-coverage:start` / `// welcomebrand-coverage:end`) when
// running the functional jsdom suite in test/welcomeBrand.test.js.
//
// That code decides whose name and logos greet the user and when a
// megabyte of pictures is fetched from another machine, so an unexecuted
// line there is an untested claim about either.

'use strict';

const {gateRegions} = require('./coverage_gate');

gateRegions({
  testFile: 'welcomeBrand.test.js',
  mark: 'welcomebrand',
  label: 'welcome brand',
  targets: [
    {file: 'main.js', sourceUrl: 'welcomebrand-main.js', regions: 1},
  ],
});
