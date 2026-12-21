// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// Coverage gate: requires 100% line coverage of the drag-and-drop code
// when running the functional jsdom suite in test/dragDrop.test.js:
// all of media/dragDrop.js (what a drag carries, read as the browser
// gives it) and the regions of media/main.js fenced by
// `// dragdrop-coverage:start` / `// dragdrop-coverage:end` (what can
// be dragged, what the chat does with a drop, where else a drop
// lands, and the "Add to Chat" item that does the same without a
// drag).
//
// A drop that attaches the wrong file, puts a path into the wrong
// chat or moves an entry the user did not mean to move is silent
// damage, so an unexecuted line there is an untested claim about what
// a drop does.

'use strict';

const {gateRegions} = require('./coverage_gate');

gateRegions({
  testFile: 'dragDrop.test.js',
  mark: 'dragdrop',
  label: 'drag and drop',
  targets: [
    {file: 'dragDrop.js', sourceUrl: 'dragdrop-module.js', wholeFile: true},
    {file: 'main.js', sourceUrl: 'dragdrop-main.js', regions: 2},
  ],
});
