// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// What the suites of the page's sounds (kissSounds.test.js and, in the
// product, kissSoundsUserChat.test.js) have in common: the clips of
// media/ as the daemon's voice config names them, a chat page with
// kissSounds.js and the recording `Audio` of speech_helpers, and what
// the "Sounds" subpanel shows.

'use strict';

const fs = require('fs');
const harness = require('./simplify2_harness');
const {installAudio, installRoutedAudio} = require('./speech_helpers');

const {MEDIA, byId, stubRaf} = harness;

const SEND_URL = '/media/chat-send.mp3?v=abc123';
const RECEIVE_URL = '/media/chat-receive.mp3?v=abc123';

/**
 * The names of the clips in media/: `<name>` of each sound-<name>.mp3
 * whose `<name>` matches *pattern*, sorted.
 *
 * @param {RegExp} pattern Matches the whole `<name>` of a clip to keep.
 * @returns {string[]} The names.
 */
function clipsOnDisk(pattern) {
  return fs
    .readdirSync(MEDIA)
    .map(file => /^sound-(.+)\.mp3$/.exec(file))
    .filter(named => named && pattern.test(named[1]))
    .map(named => named[1])
    .sort();
}

/**
 * The URL the voice config gives the clip *name*.
 *
 * @param {string} name The `<name>` of sound-<name>.mp3.
 * @returns {string} Its URL.
 */
function clipUrl(name) {
  return '/media/sound-' + name + '.mp3?v=abc123';
}

/**
 * The page's voice config as the daemon writes it: the two clips there
 * were before there was a choice, and every clip of media/ that
 * *pattern* names, by its name.
 *
 * @param {RegExp} pattern As for clipsOnDisk.
 * @returns {object} The config.
 */
function voiceConfig(pattern) {
  const soundUrls = {};
  for (const name of clipsOnDisk(pattern)) soundUrls[name] = clipUrl(name);
  return {chatSendAudioUrl: SEND_URL, chatReceiveAudioUrl: RECEIVE_URL, soundUrls};
}

/**
 * The URL of the clip of sound *id* of *kind*.
 *
 * @param {string} kind The kind ('send', 'receive', ...).
 * @param {string} id The sound's id.
 * @returns {string} Its URL.
 */
function soundUrl(kind, id) {
  if (kind === 'send' && id === 'classic') return SEND_URL;
  if (kind === 'receive' && id === 'classic') return RECEIVE_URL;
  return clipUrl(kind + '-' + id);
}

/**
 * A chat page with kissSounds.js and the recording `Audio`.  `voice` is
 * the page's voice config; `stored` is what the browser's localStorage
 * holds from an earlier visit; `url: null` opens the page on an opaque
 * origin, whose localStorage throws; `audio: false` is a browser
 * without the `Audio` constructor; `playResult` is what a player's
 * play() returns (speech_helpers).  `audioPrefs` runs audioPrefs.js
 * too, in a browser that can play on a speaker of the page's choice:
 * the players log what they are asked (`calls`), and `route` is what
 * the browser answers when one is sent to a speaker.
 *
 * @param {Window[]} windows The suite's windows; the page's is added.
 * @param {object} opts The options above; `voice` is required.
 * @returns {object} The page of simplify2_harness.makePage, with its
 *   `players` (the recording stubs) and `sounds` (window.KissSounds).
 */
function makeSoundsPage(windows, opts) {
  const {voice, stored, url, audio = true, playResult, audioPrefs = false, route} = opts;
  let players = [];
  const page = harness.makePage({
    bodyClass: 'remote-chat',
    url,
    extraScripts: (audioPrefs ? ['audioPrefs.js'] : []).concat('kissSounds.js'),
    // Names the script for the coverage gate.
    sourceUrl: {'kissSounds.js': 'kiss-sounds.js'},
    beforeScripts(w) {
      stubRaf(w);
      w.__VOICE__ = voice;
      if (!audio) w.Audio = undefined;
      else if (audioPrefs) players = installRoutedAudio(w, route, playResult);
      else players = installAudio(w, playResult);
      for (const key of Object.keys(stored || {})) {
        w.localStorage.setItem(key, stored[key]);
      }
    },
  });
  windows.push(page.win);
  return Object.assign(page, {players, sounds: page.win.KissSounds});
}

/**
 * Pick `value` in the list `#id`, as the user does.
 *
 * @param {Window} win The page.
 * @param {string} id The list's id.
 * @param {string} value The option to pick.
 */
function choose(win, id, value) {
  const list = byId(win, id);
  list.value = value;
  list.dispatchEvent(new win.Event('change', {bubbles: true}));
}

/**
 * What the "Sounds" subpanel shows of the volume.
 *
 * @param {Window} win The page.
 * @returns {string[]} [slider value, text].
 */
function volumeShown(win) {
  return [
    byId(win, 'cfg-sounds-volume').value,
    byId(win, 'cfg-sounds-volume-value').textContent,
  ];
}

/**
 * The words the label of the list *list* names it with, its own
 * sounds left out.
 *
 * @param {HTMLSelectElement} list The list.
 * @returns {string} The name.
 */
function labelOf(list) {
  return Array.from(list.closest('label').childNodes)
    .filter(node => node !== list)
    .map(node => node.textContent)
    .join('')
    .trim();
}

/**
 * The player the page built last.
 *
 * @param {object[]} players The page's players.
 * @returns {object} The last one.
 */
function last(players) {
  return players[players.length - 1];
}

/**
 * Whether *player* was stopped for good: paused, its source dropped.
 *
 * @param {object} player A recording player.
 * @returns {boolean} Whether it was.
 */
function retired(player) {
  return player.pauseCalls === 1 && player.src === '';
}

/**
 * The state of the box of each kind, in the order of *kinds*.
 *
 * @param {Window} win The page.
 * @param {object} kinds The suite's kinds of sound ({box, key, ...} each).
 * @returns {boolean[]} Whether each box is ticked.
 */
function boxes(win, kinds) {
  return Object.values(kinds).map(kind => byId(win, kind.box).checked);
}

/**
 * The sound the list of each kind shows, in the order of *kinds*.
 *
 * @param {Window} win The page.
 * @param {object} kinds The suite's kinds of sound.
 * @returns {string[]} The id listed for each.
 */
function listed(win, kinds) {
  return Object.values(kinds).map(kind => byId(win, kind.box + '-choice').value);
}

/**
 * What the browser keeps for each kind: [its box, its sound].
 *
 * @param {Window} win The page.
 * @param {object} kinds The suite's kinds of sound.
 * @returns {Array<Array<string|null>>} The stored pair of each.
 */
function kept(win, kinds) {
  return Object.values(kinds).map(kind => [
    win.localStorage.getItem(kind.key),
    win.localStorage.getItem(kind.key + 'Choice'),
  ]);
}

module.exports = {
  SEND_URL,
  RECEIVE_URL,
  clipsOnDisk,
  clipUrl,
  voiceConfig,
  soundUrl,
  makeSoundsPage,
  choose,
  volumeShown,
  labelOf,
  last,
  retired,
  boxes,
  listed,
  kept,
};
