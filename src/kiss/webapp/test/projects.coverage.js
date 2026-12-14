// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// Coverage gate of Projects and of the default working directory: every
// byte of every code line of media/projects.js (the Projects page) and
// of the regions of media/main.js fenced by `// projects-coverage:start`
// / `// projects-coverage:end` (the folder list of the "Default working
// directory" buttons, the shared list's way back to the composer once
// its button is gone, the chat header's project drop-down, the Projects
// tab, the project panels of the Chats list, and where the list puts a
// pinned chat or task) must have run, so an untaken arm of a `?:`, `||`
// or `&&` fails the gate as an untested line does.
//
// The functional jsdom suites are run in turn and their coverage is
// added up: test/projectsPage.test.js and
// test/projectsPageNewProject.test.js (the page and the header),
// test/historyProjects.test.js and test/historyProjectsMoreRows.test.js
// (the Chats list) and test/settingsWorkDirField.test.js (the Settings
// sheet's button).

'use strict';

const {gateRegions} = require('./coverage_gate');

gateRegions({
  testFile: [
    'projectsPage.test.js',
    'projectsPageNewProject.test.js',
    'historyProjects.test.js',
    'historyProjectsMoreRows.test.js',
    'settingsWorkDirField.test.js',
  ],
  mark: 'projects',
  label: 'projects',
  everyByte: true,
  targets: [
    {file: 'main.js', sourceUrl: 'projects-main.js', regions: 5},
    {file: 'projects.js', sourceUrl: 'projects-page.js', wholeFile: true},
  ],
});
