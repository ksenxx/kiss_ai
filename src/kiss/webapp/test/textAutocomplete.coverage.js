// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// Coverage gate of the autocomplete of the text boxes other than the
// composer: every byte of every code line between the
// `// textAutocomplete-coverage:start` / `:end` marks must have run in
// test/textAutocomplete.test.js, so an untaken arm of a `?:`, `||` or
// `&&` and an early return never taken fail the gate as an untested
// line does.  The marks fence
//
// - media/textAutocomplete.js but for what needs the layout of a real
//   browser (where the button goes, what is in view), which
//   src/kiss/tests/webapp/test_text_autocomplete.py measures in Chromium;
// - in media/main.js, what hands the module the page's connection and
//   the users' addresses, and what offers those addresses in the
//   composer's list of files.

/* global require */

'use strict';

const {gateRegions} = require('./coverage_gate');

gateRegions({
  testFile: 'textAutocomplete.test.js',
  mark: 'textAutocomplete',
  label: 'text box autocomplete',
  everyByte: true,
  targets: [
    {
      file: 'textAutocomplete.js',
      sourceUrl: 'text-autocomplete-module.js',
      regions: 1,
    },
    {file: 'main.js', sourceUrl: 'text-autocomplete-page.js', regions: 4},
  ],
});
