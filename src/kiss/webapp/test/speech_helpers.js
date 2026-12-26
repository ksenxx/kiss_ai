// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

'use strict';

const assert = require('assert');

/**
 * Install a recording Web Speech stub on a jsdom window.
 *
 * media/ never references speechSynthesis; the talk/voice suites install the
 * stub anyway so that a guarded browser-speech fallback added to any audio
 * failure path (missing Audio API, throwing constructor, rejected play(),
 * error/abort events) would run and be caught by assertNoSpeech.
 *
 * @returns {Array} every utterance handed to speechSynthesis.speak().
 */
function installSpeech(win) {
  const spoken = [];
  win.SpeechSynthesisUtterance = function SpeechSynthesisUtterance(text) {
    this.text = text;
    this.lang = '';
  };
  win.speechSynthesis = {
    speak: u => spoken.push(u),
    cancel: () => {},
    resume: () => {},
    getVoices: () => [],
  };
  return spoken;
}

/** Assert that the robotic Web Speech voice was never used. */
function assertNoSpeech(spoken, scenario) {
  assert.strictEqual(
    spoken.length,
    0,
    `${scenario}: Web Speech must never speak, spoke ` +
      JSON.stringify(spoken.map(u => u.text)),
  );
}

/**
 * Install a recording `Audio` constructor on a jsdom window.  Every
 * player built is returned with its `src`, `playCalls` / `pauseCalls`
 * counters, a `currentTime` that only moves when a test calls
 * `advance(seconds)` (so a stalled clip is one the test stops advancing),
 * and `fire(type)`, which invokes the `on<type>` handler the page set
 * (`fire('ended')`, `fire('error')`).  `paused` and `error` are what a
 * browser's player shows: paused until `play()` and after `pause()`
 * or the end of the clip, an error after `fire('error')`.  `pause()`
 * fires nothing: a test says what the browser reports (`fire('pause')`).
 * It stands in for the browser's player because JSDOM has no media
 * pipeline (`HTMLMediaElement.play` is not implemented and nothing
 * decodes or ends); real playback needs a browser runner these suites
 * do not have.
 *
 * @param {*} [playResult] What `play()` returns: a promise, or a function
 *   of the player returning one; `undefined` resolves at once.
 * @returns {Array<object>} Every player the page constructed, in order.
 */
function installAudio(win, playResult) {
  const players = [];
  win.Audio = function Audio(src) {
    this.src = src;
    this.currentTime = 0;
    this.playCalls = 0;
    this.pauseCalls = 0;
    this.paused = true;
    this.pause = () => {
      this.pauseCalls++;
      this.paused = true;
    };
    this.advance = seconds => {
      this.currentTime += seconds;
    };
    this.play = () => {
      this.playCalls++;
      this.paused = false;
      const result =
        typeof playResult === 'function' ? playResult(this) : playResult;
      return result === undefined ? Promise.resolve() : result;
    };
    this.fire = type => {
      if (type === 'ended' || type === 'pause') this.paused = true;
      if (type === 'error') this.error = {code: 4};
      const handler = this['on' + type];
      if (typeof handler === 'function') handler({type});
    };
    players.push(this);
  };
  return players;
}

/**
 * Install a recording `Audio` whose players can be routed to a speaker,
 * as a browser with `setSinkId` has them: the players of installAudio,
 * each with its `sinkId` (the speaker it is routed to, `''` for the
 * default one) and `calls`, what the page asked of it, in order, as
 * `'sink:<id>'` and `'play'`.
 *
 * @param {function(string): Promise} [route] What the browser answers
 *   when a player is sent to the speaker `id`: a promise that resolves
 *   once it is routed there, or rejects (the speaker is unplugged) and
 *   leaves the player on the speaker it had.  Without it every speaker
 *   is accepted at once.
 * @param {*} [playResult] As for installAudio.
 * @returns {Array<object>} Every player the page constructed, in order.
 */
function installRoutedAudio(win, route, playResult) {
  const players = installAudio(win, playResult);
  const Plain = win.Audio;
  win.Audio = function Audio(src) {
    Plain.call(this, src);
    this.sinkId = '';
    this.calls = [];
    const play = this.play;
    this.play = () => {
      this.calls.push('play');
      return play();
    };
    this.setSinkId = id => {
      this.calls.push('sink:' + id);
      return Promise.resolve(route && route(id)).then(() => {
        this.sinkId = id;
      });
    };
  };
  // What tells a page that this browser routes sound.
  win.HTMLMediaElement.prototype.setSinkId = function setSinkId() {};
  return players;
}

module.exports = {
  installSpeech,
  assertNoSpeech,
  installAudio,
  installRoutedAudio,
};
