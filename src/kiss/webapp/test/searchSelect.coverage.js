// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// Coverage gate of the list of a drop-down with its search box: every
// byte of every code line of media/searchSelect.js (the entries and
// the search that narrows them, the mark and the keys that move it,
// a pick, what closes the list, how it follows its select and where
// it is put) must have run in test/searchSelect.test.js, so an untaken
// arm of a `?:`, `||` or `&&` and an early return never taken fail the
// gate as an untested line does.
//
// jsdom has no visualViewport: the suite runs the arms that read the
// window in its place, and src/kiss/tests/webapp/test_bottom_strip.py
// measures the list in Chromium, which has one.

/* global require */

'use strict';

const {gateRegions} = require('./coverage_gate');

gateRegions({
  testFile: 'searchSelect.test.js',
  mark: 'searchSelect',
  label: 'search select',
  everyByte: true,
  targets: [
    {file: 'searchSelect.js', sourceUrl: 'search-select.js', wholeFile: true},
  ],
});
