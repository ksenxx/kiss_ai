// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// Coverage gate: requires 100% line coverage of the chat-sound code in
// media/main.js (the regions fenced by `// chatsound-coverage:start` /
// `// chatsound-coverage:end`: a project's own say on each sound,
// playSendSound and playReceiveSound, which hand the sound to
// media/kissSounds.js, isUsersTaskTab, the notices of the chats with
// the boxes of the Settings sheet's "Notifications", what a project's
// panel is given of this browser's choices, and the hooks of askUser,
// task_done and task_error) when running the functional jsdom suite
// test/chatSounds.test.js, which covers a visible, a background, a
// sub-agent, an unknown and an unnamed tab, the copy of an end sent to
// a tab viewing the task, a new question and one sent again, each kind
// of message the composer sends, each sound muted alone and both, the
// mute kept from the one box there was, the storage-less page, a
// project with a box of its own for one sound, for both and from
// before the two, one with a sound and a volume of its own, and the
// notice of a chat that finished, failed or asks a question as its
// boxes and its project have it.  The players themselves (a clip that
// is missing, refused or fails to load, the queue of the "received"
// clips) are media/kissSounds.js, under the gate
// test/kissSounds.coverage.js.  The notification of the system is
// outside the fences: it needs a browser's own Notification and Web
// Locks, and tests/webapp/test_chat_sounds_live.py runs it in one.

'use strict';

const {gateRegions} = require('./coverage_gate');

gateRegions({
  testFile: 'chatSounds.test.js',
  mark: 'chatsound',
  label: 'chat sounds',
  targets: [{file: 'main.js', sourceUrl: 'chatsound-main.js', regions: 8}],
});
