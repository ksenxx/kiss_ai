// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// Coverage gate: requires 100% line coverage of the code in media/main.js
// that shows, in the user's own Task or Message panel, the files a
// message was sent with (the five regions fenced by
// `// sentfiles-coverage:start` / `// sentfiles-coverage:end`: the
// block's builders, the live `attachments` event, a neighbouring task's
// panel, an exported task's panel and the export of a task that just
// started) when running the functional jsdom suite in
// test/sentFilePreviews.test.js.
//
// A panel that shows no file, another task's files or the same files
// twice misleads the user about what the agent was given, so an
// unexecuted line there is an untested claim about what was sent.

'use strict';

const {gateRegions} = require('./coverage_gate');

gateRegions({
  testFile: 'sentFilePreviews.test.js',
  mark: 'sentfiles',
  label: 'sent file previews',
  targets: [{file: 'main.js', sourceUrl: 'sentfiles-main.js', regions: 5}],
});
