// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// Coverage gate: requires 100% line coverage of the code that makes a
// plain web address in a Result panel or an /ask answer a link, in
// media/main.js (the region fenced by `// weblink-coverage:start` /
// `// weblink-coverage:end`: trimWebUrl and linkifyWebUrls), when
// running the functional jsdom suite in test/resultPanelHtml.test.js.
// That suite covers an address followed by a full stop, a comma, a
// semicolon, an exclamation mark and a closing bracket with and without
// its opening partner, one that starts and one that ends its text, one
// that names no host, text with "://" that is no web address, text that
// is already a link and a code block.  A line counts as covered only
// when every byte of its code ran, so an untaken `continue`, `break` or
// `?:` arm on a line that otherwise ran fails the gate too: full line
// coverage here is full branch coverage.

'use strict';

const {gateRegions} = require('./coverage_gate');

gateRegions({
  testFile: 'resultPanelHtml.test.js',
  mark: 'weblink',
  label: 'web links',
  everyByte: true,
  targets: [{file: 'main.js', sourceUrl: 'weblink-main.js', regions: 1}],
});
