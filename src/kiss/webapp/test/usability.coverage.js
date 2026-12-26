// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// Coverage gate for what the chat page tells its user in
// media/main.js: every branch between the `usability-coverage:start`
// / `:end` marks (the palette of a page with no theme stored, the keys
// of the "..." menu, what opens a tooltip, a chat row's tooltip and
// second line, the empty Chats list, the "Suggested next" bar) must
// be executed by usability.test.js.

'use strict';

const {gateRegions} = require('./coverage_gate');

gateRegions({
  testFile: 'usability.test.js',
  mark: 'usability',
  label: 'usability',
  everyByte: true,
  targets: [{file: 'main.js', sourceUrl: 'usability-main.js', regions: 8}],
});
