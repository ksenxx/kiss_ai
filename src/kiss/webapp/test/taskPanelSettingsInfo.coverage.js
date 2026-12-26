// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// Coverage gate: requires 100% line coverage of the task-settings info code
// fenced by `// taskinfo-coverage:start` / `:end` in media/*.js when
// running test/taskPanelSettingsInfo.test.js (the rows and the Tags
// row) and test/taskPanelBudget.test.js (the Max budget row, the
// budget a tab's tasks are sent with), whose coverage is added up.

'use strict';

const {gateRegions} = require('./coverage_gate');

gateRegions({
  testFile: ['taskPanelSettingsInfo.test.js', 'taskPanelBudget.test.js'],
  mark: 'taskinfo',
  label: 'task-settings info',
  targets: [{file: 'main.js', sourceUrl: 'taskinfo-main.js', regions: 9}],
});
