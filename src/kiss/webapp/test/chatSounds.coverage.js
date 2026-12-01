// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// Coverage gate: requires 100% line coverage of the chat-sound code in
// media/main.js (the regions fenced by `// chatsound-coverage:start` /
// `// chatsound-coverage:end`: a project's own setting, the Settings
// checkbox, playSendSound, playReceiveSound and its deferred queue,
// isUsersTaskTab, the askUser hook and the task_done hook) when running
// the functional jsdom suite in test/chatSounds.test.js.  That suite
// covers a visible, a background, a sub-agent, an unknown and an unnamed
// tab, the copy of an end sent to a tab viewing the task, a new question
// and one sent again, each kind of message the composer sends, the muted
// and the storage-less page, a missing Audio constructor or clip URL, a
// play() that rejects, returns nothing or throws, and a player whose
// clip fails to load once and twice, so full line coverage of the
// fenced regions is full branch coverage.

'use strict';

const {gateRegions} = require('./coverage_gate');

gateRegions({
  testFile: 'chatSounds.test.js',
  mark: 'chatsound',
  label: 'chat sounds',
  targets: [{file: 'main.js', sourceUrl: 'chatsound-main.js', regions: 4}],
});
