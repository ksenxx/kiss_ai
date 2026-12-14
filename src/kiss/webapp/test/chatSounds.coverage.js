// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// Coverage gate: requires 100% line coverage of the chat-sound code in
// media/main.js (the regions fenced by `// chatsound-coverage:start` /
// `// chatsound-coverage:end`: a project's own setting for each sound,
// playSendSound and playReceiveSound, which hand the sound to
// media/kissSounds.js, isUsersTaskTab, the askUser hook and the
// task_done hook) when running the functional jsdom suite
// test/chatSounds.test.js, which covers a visible, a background, a
// sub-agent, an unknown and an unnamed tab, the copy of an end sent to
// a tab viewing the task, a new question and one sent again, each kind
// of message the composer sends, each sound muted alone and both, the
// mute kept from the one box there was, the storage-less page, and a
// project with a box of its own for one sound, for both and from
// before the two.  The players themselves (a clip that is missing,
// refused or fails to load, the queue of the "received" clips) are
// media/kissSounds.js, under the gate test/kissSounds.coverage.js.

'use strict';

const {gateRegions} = require('./coverage_gate');

gateRegions({
  testFile: 'chatSounds.test.js',
  mark: 'chatsound',
  label: 'chat sounds',
  targets: [{file: 'main.js', sourceUrl: 'chatsound-main.js', regions: 5}],
});
