// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// Every code byte of the app kit and the chat's app tab handling must run.
'use strict';

const {gateRegions} = require('./coverage_gate');

gateRegions({
  testFile: 'apps.test.js',
  mark: 'apps',
  label: 'Apps',
  everyByte: true,
  targets: [
    {file: 'kit/appKit.js', app: true, sourceUrl: 'apps-kit.js', wholeFile: true},
    {file: 'main.js', sourceUrl: 'apps-main.js', regions: 1},
  ],
});
