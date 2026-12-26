// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// The talk queue when the browser fails the page in a way a real
// browser cannot be made to here: the clip's load is aborted, the
// autoplay policy refuses `play()` (headless Chromium resolves it on
// an untouched page whatever its policy flag says), the refused clip's
// element reports its error only while the next clip is sounding, the
// browser has no `Audio`, or its constructor throws.  Each must end in
// silence and leave the queue usable.  JSDOM has no media pipeline, so
// the players are the stand-ins of speech_helpers.js, which fire the
// failure.
//
// What a real browser does produce (clips sounding one after another
// in the order sent, each to its end; an event without a clip; a clip
// that cannot be decoded, whose error and rejected `play()` move the
// queue on once) is played by Chromium with real clips in
// src/kiss/tests/webapp/test_talk_audio_queue_live.py.

'use strict';

const assert = require('assert');
const {makePage, send, stubRaf} = require('./simplify2_harness');
const {
  installSpeech,
  assertNoSpeech,
  installAudio,
} = require('./speech_helpers');

const B64 = 'SUQzBAAAAAAAAA==';

function talkEv(id, text, extra) {
  return Object.assign(
    {type: 'talk', language: 'en-US', text, talkId: id},
    extra || {},
  );
}

/** An `abort` of the playing clip advances to the next one. */
function testAbortedClipAdvancesQueue() {
  const {win} = makePage({beforeScripts: stubRaf});
  const spoken = installSpeech(win);
  const players = installAudio(win, Promise.resolve());

  send(win, talkEv('e1', 'broken clip', {audioB64: B64}));
  send(win, talkEv('e2', 'next clip', {audioB64: B64}));

  players[0].fire('abort');
  assert.strictEqual(
    players.length,
    2,
    'a media abort must advance to the next clip',
  );
  assert.strictEqual(players[1].playCalls, 1);
  assertNoSpeech(spoken, 'audio abort event');
  win.close();
  console.log('PASS: audio abort event advances the talk queue');
}

async function testRejectedPlayDegradesSilentlyThenAdvances() {
  const {win} = makePage({beforeScripts: stubRaf});
  try {
    const spoken = installSpeech(win);
    const players = installAudio(win, () =>
      Promise.reject(new Error('autoplay blocked')),
    );

    send(win, talkEv('r1', 'blocked clip', {audioB64: B64}));
    send(win, talkEv('r2', 'queued clip', {audioB64: B64}));

    assert.strictEqual(
      players.length,
      1,
      'the queued clip must wait for the blocked clip to settle',
    );

    await new Promise(resolve => setTimeout(resolve, 0));
    assert.strictEqual(
      players.length,
      2,
      'a rejected play() must complete silently and advance the queue',
    );
    assert.strictEqual(players[1].playCalls, 1);
    assert.strictEqual(players[1].src, 'data:audio/mpeg;base64,' + B64);
    assertNoSpeech(spoken, 'rejected play()');
    console.log('PASS: rejected play() degrades to silence, queue advances');
  } finally {
    win.close();
  }
}

/**
 * The element of a clip whose `play()` was refused reports its error
 * late, while the next clip sounds: the queue moved on at the refusal
 * and must not move on again.
 */
async function testLateErrorAfterRejectedPlayDoesNotDoubleAdvance() {
  const {win} = makePage({beforeScripts: stubRaf});
  try {
    const spoken = installSpeech(win);
    const players = installAudio(win, player =>
      players.indexOf(player) === 0
        ? Promise.reject(new Error('decode failed'))
        : Promise.resolve(),
    );

    send(win, talkEv('L1', 'undecodable clip', {audioB64: B64}));
    send(win, talkEv('L2', 'queued clip', {audioB64: B64}));
    send(win, talkEv('L3', 'third clip', {audioB64: B64}));

    await new Promise(resolve => setTimeout(resolve, 0));
    assert.strictEqual(
      players.length,
      2,
      'the rejection advanced the queue to the second clip',
    );

    players[0].fire('error');
    assert.strictEqual(
      players.length,
      2,
      "the element's late error must not advance the queue again while " +
        'the second clip is still playing',
    );

    players[1].fire('ended');
    assert.strictEqual(
      players.length,
      3,
      'queue advances once the playing clip actually finishes',
    );
    assertNoSpeech(spoken, 'late error after rejected play()');
    console.log('PASS: late media error never double-advances the queue');
  } finally {
    win.close();
  }
}

function testMissingAudioApiDegradesToSilence() {
  const {win} = makePage({beforeScripts: stubRaf});
  const spoken = installSpeech(win);
  win.Audio = undefined;

  send(win, talkEv('n1', 'cannot play me', {audioB64: B64}));
  send(win, talkEv('n2', 'me neither', {audioB64: B64}));

  const players = installAudio(win, Promise.resolve());
  send(win, talkEv('n3', 'now playable', {audioB64: B64}));
  assert.strictEqual(
    players.length,
    1,
    'the queue must stay usable after silent degradation',
  );
  assert.strictEqual(players[0].playCalls, 1);
  assertNoSpeech(spoken, 'missing Audio API');
  win.close();
  console.log('PASS: missing Audio API degrades to silence, no deadlock');
}

function testThrowingAudioConstructorDegradesToSilence() {
  const {win} = makePage({beforeScripts: stubRaf});
  const spoken = installSpeech(win);
  win.Audio = function Audio() {
    throw new Error('data URLs forbidden');
  };

  send(win, talkEv('a5', 'never spoken', {audioB64: B64}));

  assertNoSpeech(spoken, 'throwing Audio constructor');
  const players = installAudio(win, Promise.resolve());
  send(win, talkEv('a5b', 'plays fine', {audioB64: B64}));
  assert.strictEqual(players.length, 1, 'queue advanced past the failure');
  win.close();
  console.log('PASS: throwing Audio constructor degrades to silence');
}

async function main() {
  testAbortedClipAdvancesQueue();
  await testRejectedPlayDegradesSilentlyThenAdvances();
  await testLateErrorAfterRejectedPlayDoesNotDoubleAdvance();
  testMissingAudioApiDegradesToSilence();
  testThrowingAudioConstructorDegradesToSilence();
  console.log('All talkAudioOverlap tests passed.');
}

main().catch(err => {
  console.error(err);
  process.exit(1);
});
