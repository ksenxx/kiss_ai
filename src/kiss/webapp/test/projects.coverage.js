// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// Coverage gate of Projects and of the default working directory: every
// byte of every code line of the regions fenced by
// `// projects-coverage:start` / `// projects-coverage:end` must have
// run, so an untaken arm of a `?:`, `||` or `&&` fails the gate as an
// untested line does.  In media/projects.js (the Projects page) the
// regions are all of the page but how its blocks glide and what leaves
// is parked (seen, settle, park, leavePicture): that takes a layout and
// Web Animations, which jsdom has not, and Chromium runs it in
// tests/webapp/test_projects_page.py.  In media/main.js they are the
// folder list of the "Default working directory" buttons, the shared
// list's way back to the composer once its button is gone, the bottom
// strip's project drop-down, the Projects tab, the project panels of
// the Chats list, where the list puts a pinned chat or task, and the
// view that the rows a visit kept are painted as once the projects are
// known, their page still awaited.
//
// The functional jsdom suites are run in turn and their coverage is
// added up: test/projectsPage.test.js,
// test/projectsPageNewProject.test.js and
// test/projectsPageMachine.test.js (the page and the strip),
// test/historyProjects.test.js, test/historyProjectsMoreRows.test.js
// and test/historyMachineProjects.test.js (the Chats list) and
// test/settingsWorkDirField.test.js (the Settings sheet's button).

'use strict';

const {gateRegions} = require('./coverage_gate');

gateRegions({
  testFile: [
    'projectsPage.test.js',
    'projectsPageNewProject.test.js',
    'projectsPageMachine.test.js',
    'historyProjects.test.js',
    'historyProjectsMoreRows.test.js',
    'historyMachineProjects.test.js',
    'settingsWorkDirField.test.js',
  ],
  mark: 'projects',
  label: 'projects',
  everyByte: true,
  targets: [
    {file: 'main.js', sourceUrl: 'projects-main.js', regions: 6},
    {file: 'projects.js', sourceUrl: 'projects-page.js', regions: 2},
  ],
});
