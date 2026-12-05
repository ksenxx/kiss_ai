// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// Coverage gate of the user chat: every byte of every code line of
// media/userChatEmoji.js (the emoji table and its lookups), of
// media/userChatFormat.js (a message's text as DOM nodes, the edits of
// the composer's buttons and keys, how names, times and sizes are
// written) and of media/userChat.js (the chat view) must have run, so
// an untaken arm of a `?:`, `||` or `&&`, a `case` no message reached
// and an early return never taken fail the gate as an untested line
// does.
//
// The seven functional jsdom suites are run in turn and their coverage
// is added up: test/userChatEmoji.test.js and
// test/userChatFormat.test.js for the two helper modules, and for the
// view test/userChatView.test.js (what the daemon says, read state,
// the header, dispose), test/userChatList.test.js (rows, lists,
// scrolling, the keys of a row), test/userChatFiles.test.js (showing,
// downloading, attaching and uploading files),
// test/userChatCompose.test.js (the composer, suggestions, editing,
// reactions, recording) and test/userChatPopups.test.js (the emoji
// picker, menus, dialogs, the thread pane).  The view's suites share
// the page and the stand-ins of test/userChat_helpers.js.

'use strict';

const {gateRegions} = require('./coverage_gate');

gateRegions({
  testFile: [
    'userChatEmoji.test.js',
    'userChatFormat.test.js',
    'userChatView.test.js',
    'userChatList.test.js',
    'userChatFiles.test.js',
    'userChatCompose.test.js',
    'userChatPopups.test.js',
  ],
  mark: 'userChat',
  label: 'user chat',
  everyByte: true,
  targets: [
    {file: 'userChatEmoji.js', sourceUrl: 'userchat-emoji.js', wholeFile: true},
    {
      file: 'userChatFormat.js',
      sourceUrl: 'userchat-format.js',
      wholeFile: true,
    },
    {file: 'userChat.js', sourceUrl: 'userchat-view.js', wholeFile: true},
  ],
});
