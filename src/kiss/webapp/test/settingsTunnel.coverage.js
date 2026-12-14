// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// Coverage gate: requires every byte of every line of the code in
// media/main.js behind the Settings subpanel "Access my machine from the
// Internet" (the region fenced by `// tunnelsettings-coverage:start` /
// `// tunnelsettings-coverage:end`) to run in the functional jsdom
// suites test/settingsTunnel.test.js and
// test/settingsTunnelSubpanel.test.js.
//
// That code decides whether a machine is published to the Internet and
// under whose sign-in, so an unexecuted branch there is an untested claim
// about who can reach the user's machine.

'use strict';

const {gateRegions} = require('./coverage_gate');

gateRegions({
  testFile: ['settingsTunnel.test.js', 'settingsTunnelSubpanel.test.js'],
  mark: 'tunnelsettings',
  label: 'tunnel settings',
  everyByte: true,
  targets: [{file: 'main.js', sourceUrl: 'tunnelsettings-main.js', regions: 1}],
});
