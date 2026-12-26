// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// Coverage gate: requires that every line of the code that draws a
// message as Markdown while it is written ran, and every byte of it
// (each arm of a `?:`, each operand of `&&` and `||`), in media/main.js
// (the region fenced by `// streammd-coverage:start` /
// `// streammd-coverage:end`), when running the functional jsdom suite
// in test/streamedMarkdown.test.js.

'use strict';

const {gateRegions} = require('./coverage_gate');

gateRegions({
  testFile: 'streamedMarkdown.test.js',
  mark: 'streammd',
  label: 'streamed Markdown',
  everyByte: true,
  targets: [{file: 'main.js', sourceUrl: 'streammd-main.js', regions: 1}],
});
