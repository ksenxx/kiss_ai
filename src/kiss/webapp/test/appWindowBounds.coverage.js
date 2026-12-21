// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// Coverage gate: requires every byte of every line of
// media/appWindow.js (the bounds of the macOS app's popup window, and
// the popup that moves itself to where the window server has it) to
// run in the functional jsdom suite test/appWindowBounds.test.js,
// which is 100% branch coverage: each side of every `if`, `?:`, `&&`
// and `||`, every function and every callback.
//
// The script moves the user's window: a branch of it that never ran
// is an untested claim about when it does.

/* global require */

'use strict';

const {gateRegions} = require('./coverage_gate');

gateRegions({
  testFile: 'appWindowBounds.test.js',
  mark: 'appWindow',
  label: 'app window',
  everyByte: true,
  targets: [
    {file: 'appWindow.js', sourceUrl: 'app-window.js', wholeFile: true},
  ],
});
