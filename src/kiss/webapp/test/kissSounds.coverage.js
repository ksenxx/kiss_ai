// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// Coverage gate: requires every byte of media/kissSounds.js (the
// sounds of the page, window.KissSounds, and the controls of the
// Settings sheet's "Sounds" subpanel) to run, which is 100% branch
// coverage: each side of every `if`, `?:`, `&&` and `||`, every
// function and every callback.  Two suites cover it, and their
// coverage is added up: test/kissSounds.test.js drives the subpanel
// and the script's own interface (the choice of a sound, the previews,
// the volume, a project's own sound and volume, the mute of the page,
// the other pages of the browser, a page without storage, without
// `Audio` or without a clip); test/chatSounds.test.js drives the
// events of the chat, and with them the queue of the "received" clips
// a browser would not sound yet, a clip that fails to load once and
// twice, the mute of the page and a project's say on a sound.

'use strict';

const {gateRegions} = require('./coverage_gate');

gateRegions({
  testFile: ['kissSounds.test.js', 'chatSounds.test.js'],
  mark: 'kisssounds',
  label: 'page sounds',
  everyByte: true,
  targets: [{file: 'kissSounds.js', sourceUrl: 'kiss-sounds.js', wholeFile: true}],
});
