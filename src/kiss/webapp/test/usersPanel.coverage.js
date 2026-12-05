// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// Coverage gate: requires 100% line coverage of the code of the right
// sidebar's Users subpanel in media/main.js -- the subpanel and its
// unread counts, the editor tabs of the chats between users and the
// user a prompt names; the regions fenced by
// `// userspanel-coverage:start` / `// userspanel-coverage:end` -- when
// running the functional jsdom suite in test/usersPanel.test.js.  A
// line counts as covered only when every byte of its code ran, so an
// untaken `return` or `||` operand on a line that otherwise ran fails
// the gate too.

'use strict';

const {gateRegions} = require('./coverage_gate');

gateRegions({
  testFile: 'usersPanel.test.js',
  mark: 'userspanel',
  label: 'users panel',
  everyByte: true,
  targets: [
    {file: 'main.js', sourceUrl: 'userspanel-main.js'},
  ],
});
