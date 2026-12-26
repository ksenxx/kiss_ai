// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// Coverage gate of the folder and the model a chat's tasks run in and
// on: every byte of every code line of the regions of media/main.js
// fenced by `// chatdefaults-coverage:start` /
// `// chatdefaults-coverage:end` must have run, so an untaken arm of a
// `?:`, `||` or `&&` fails the gate as an untested line does.
//
// That code is the rule itself -- the model is the chat's own pick,
// else its project's default, else the default of the Settings sheet;
// the folder is the default folder of the chat's project, its own or
// else the one of the Settings sheet, and for a chat in no project the
// chat's own pick, else that default -- with where a pick is kept
// (with the chat's tab in the daemon's registry, which every surface
// follows), what a submit names and the button that the Settings
// sheet's "Default model" and "Default working directory" share.  An
// unexecuted byte there is an untested claim about where a task runs.
// (What only a project's panel runs of it is fenced for
// projects.coverage.js.)
//
// The five functional jsdom suites are run in turn and their coverage
// is added up: test/chatFolderRule.test.js (the folder),
// test/chatWorkDirSelect.test.js (the top strip's folder drop-down),
// test/chatMachineWorkDirs.test.js (that drop-down for a chat of a
// registered machine), test/chatModelRule.test.js (the model) and
// test/chatSharedPicks.test.js (the picks as the daemon keeps them).

'use strict';

const {gateRegions} = require('./coverage_gate');

gateRegions({
  testFile: [
    'chatFolderRule.test.js',
    'chatWorkDirSelect.test.js',
    'chatMachineWorkDirs.test.js',
    'chatModelRule.test.js',
    'chatSharedPicks.test.js',
  ],
  mark: 'chatdefaults',
  label: 'chat defaults',
  everyByte: true,
  targets: [{file: 'main.js', sourceUrl: 'chatdefaults-main.js', regions: 25}],
});
