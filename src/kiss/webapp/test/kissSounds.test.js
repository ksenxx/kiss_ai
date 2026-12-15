// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// The sounds of the page (media/kissSounds.js, window.KissSounds) and
// the Settings sheet's "Sounds" subpanel, which edits them: for each
// kind of sound ("Message sent", "Chat finished") a box that turns it
// off, the list of its sounds and a button that plays the one listed;
// one volume for all of them.  The choices are kept per browser and
// follow the other pages of the profile.
//
// What other suites cover is not repeated here: when a message, a
// finish or a question sounds, a project's say on it and the queue of
// the "received" clips a browser would not play yet
// (chatSounds.test.js, whose coverage of kissSounds.js is added to
// this suite's by the gate, kissSounds.coverage.js); the list of the
// output devices (audioPrefs.test.js).
//
// The real chat.html and page scripts run in jsdom; `Audio` is the
// recording stub of speech_helpers.  The voice config names the clips
// of the two kinds that are in media/, as the daemon does.

'use strict';

const assert = require('assert');
const fs = require('fs');
const path = require('path');
const harness = require('./simplify2_harness');
const {makeRunner} = require('./ui_antipattern_harness');
const {installAudio, installRoutedAudio} = require('./speech_helpers');

const {click, settle, stubRaf} = harness;

const MEDIA = path.join(__dirname, '..', 'media');
const SEND_URL = '/media/chat-send.mp3?v=abc123';
const RECEIVE_URL = '/media/chat-receive.mp3?v=abc123';

// Each kind of sound: the id of its box in the sheet, what the box is
// called, where the browser keeps the box, and its sounds as the list
// shows them, [id, name].
const KINDS = {
  send: {
    box: 'cfg-send-sound',
    label: 'Message sent',
    key: 'kissSendSound',
    sounds: [
      ['classic', 'Classic'],
      ['pop', 'Pop'],
      ['drop', 'Drop'],
      ['tap', 'Tap'],
      ['step', 'Step'],
    ],
  },
  receive: {
    box: 'cfg-finish-sound',
    label: 'Chat finished',
    key: 'kissFinishSound',
    sounds: [
      ['classic', 'Classic'],
      ['chime', 'Chime'],
      ['bell', 'Bell'],
      ['marimba', 'Marimba'],
      ['glass', 'Glass'],
    ],
  },
};
const VOLUME_KEY = 'kissSoundsVolume';

const windows = [];
const {test, report} = makeRunner({windows});

/**
 * The names of the clips of the two kinds in media/: `<name>` of each
 * sound-<name>.mp3 that is named for one of them.
 */
function clipsOnDisk() {
  return fs
    .readdirSync(MEDIA)
    .map(file => /^sound-((?:send|receive)-.+)\.mp3$/.exec(file))
    .filter(Boolean)
    .map(named => named[1])
    .sort();
}

/** The URL the voice config gives the clip *name*. */
function clipUrl(name) {
  return '/media/sound-' + name + '.mp3?v=abc123';
}

/**
 * The page's voice config as the daemon writes it: the two clips there
 * were before there was a choice, and every clip of the two kinds in
 * media/ by its name.
 */
function voiceConfig() {
  const soundUrls = {};
  for (const name of clipsOnDisk()) soundUrls[name] = clipUrl(name);
  return {chatSendAudioUrl: SEND_URL, chatReceiveAudioUrl: RECEIVE_URL, soundUrls};
}

/** The URL of the clip of sound *id* of *kind*. */
function soundUrl(kind, id) {
  if (kind === 'send' && id === 'classic') return SEND_URL;
  if (kind === 'receive' && id === 'classic') return RECEIVE_URL;
  return clipUrl(kind + '-' + id);
}

/**
 * A chat page with kissSounds.js and the recording `Audio`.  `stored`
 * is what the browser's localStorage holds from an earlier visit;
 * `url: null` opens the page on an opaque origin, whose localStorage
 * throws; `voice` is the page's voice config (every clip of the two
 * kinds in media/); `audio: false` is a browser without the `Audio`
 * constructor; `playResult` is what a player's play() returns
 * (speech_helpers).  `audioPrefs` runs audioPrefs.js too, in a browser
 * that can play on a speaker of the page's choice: the players log
 * what they are asked (`calls`), and `route` is what the browser
 * answers when one is sent to a speaker.
 */
function makePage(opts) {
  const {stored, url, voice = voiceConfig(), audio = true, playResult} = opts || {};
  const {audioPrefs = false, route} = opts || {};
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

function byId(win, id) {
  return win.document.getElementById(id);
}

/** Pick `value` in the list `#id`, as the user does. */
function choose(win, id, value) {
  const list = byId(win, id);
  list.value = value;
  list.dispatchEvent(new win.Event('change', {bubbles: true}));
}

/** Tick or untick the box `#id`, as the user does. */
function setBox(win, id, checked) {
  const box = byId(win, id);
  box.checked = checked;
  box.dispatchEvent(new win.Event('change', {bubbles: true}));
}

/** Drag the volume slider to *percent*. */
function slide(win, percent) {
  const slider = byId(win, 'cfg-sounds-volume');
  slider.value = String(percent);
  slider.dispatchEvent(new win.Event('input', {bubbles: true}));
}

/** What the "Sounds" subpanel shows of the volume: [slider, text]. */
function volumeShown(win) {
  return [
    byId(win, 'cfg-sounds-volume').value,
    byId(win, 'cfg-sounds-volume-value').textContent,
  ];
}

/** The state of the two boxes: [sent, finished]. */
function boxes(win) {
  return Object.values(KINDS).map(kind => byId(win, kind.box).checked);
}

/** The sound each of the two lists shows: [sent, finished]. */
function listed(win) {
  return Object.values(KINDS).map(kind => byId(win, kind.box + '-choice').value);
}

/** What the browser keeps for each kind: [its box, its sound]. */
function kept(win) {
  return Object.values(KINDS).map(kind => [
    win.localStorage.getItem(kind.key),
    win.localStorage.getItem(kind.key + 'Choice'),
  ]);
}

/** The player the page built last. */
function last(players) {
  return players[players.length - 1];
}

/** The words the label of the list *list* names it with: its own sounds left out. */
function labelOf(list) {
  return Array.from(list.closest('label').childNodes)
    .filter(node => node !== list)
    .map(node => node.textContent)
    .join('')
    .trim();
}

/** Whether media/ has the file that the clip URL *url* names. */
function onDisk(url) {
  return fs.existsSync(path.join(MEDIA, path.basename(url.split('?')[0])));
}

/** Whether *player* was stopped for good: paused, its source dropped. */
function retired(player) {
  return player.pauseCalls === 1 && player.src === '';
}

/**
 * Another page of the browser profile stores *value* under *key*: this
 * page hears of it through the `storage` event, as in a browser.
 */
function otherPageStores(win, key, value) {
  win.localStorage.setItem(key, value);
  win.dispatchEvent(new win.StorageEvent('storage', {key, newValue: value}));
}

async function main() {
  test('"Sounds" has a row for a message sent and one for a chat finished: its box, its sounds with the classic one first, and a button that plays the one listed; every sound has its clip', () => {
    const {win, players, sounds} = makePage();
    // Folded away until it is asked for, like the subpanels beside it.
    const toggle = byId(win, 'sounds-toggle');
    const body = byId(win, 'sounds-body');
    assert.ok(body.hidden);
    click(win, toggle);
    assert.ok(!body.hidden);
    assert.strictEqual(toggle.getAttribute('aria-expanded'), 'true');
    assert.deepStrictEqual(volumeShown(win), ['100', '100%']);
    assert.deepStrictEqual(boxes(win), [true, true]);
    const needed = [];
    for (const [name, kind] of Object.entries(KINDS)) {
      const box = byId(win, kind.box);
      const list = byId(win, kind.box + '-choice');
      const play = byId(win, kind.box + '-preview');
      assert.strictEqual(box.closest('label').textContent.trim(), kind.label);
      assert.deepStrictEqual(
        Array.from(list.options, o => [o.value, o.textContent]),
        kind.sounds,
      );
      assert.strictEqual(list.value, kind.sounds[0][0], 'the first until the user chooses');
      // A control without a visible label still has a name.
      assert.ok(labelOf(list), 'the list is named');
      assert.ok(play.getAttribute('aria-label'), 'the button is named');
      for (const [id] of kind.sounds) {
        choose(win, kind.box + '-choice', id);
        click(win, play);
        assert.strictEqual(last(players).src, soundUrl(name, id), name + ' ' + id);
        assert.strictEqual(last(players).playCalls, 1);
        assert.ok(onDisk(last(players).src), name + ' ' + id + ': its clip is in media/');
        if (soundUrl(name, id) === clipUrl(name + '-' + id)) needed.push(name + '-' + id);
      }
    }
    assert.deepStrictEqual(
      clipsOnDisk(),
      needed.sort(),
      'the clips of the two kinds in media/ are their sounds',
    );
  });

  test('the sound chosen for a message sent or a chat finished is what its next event plays; the choice is kept per browser and is there at the next visit', () => {
    const {win, players, sounds} = makePage();
    for (const kind of ['send', 'receive']) sounds.play(kind);
    assert.deepStrictEqual(
      players.map(p => [p.src, p.playCalls]),
      [
        [SEND_URL, 1],
        [RECEIVE_URL, 1],
      ],
    );
    choose(win, 'cfg-send-sound-choice', 'pop');
    choose(win, 'cfg-finish-sound-choice', 'bell');
    // A choice holds at once, and says nothing of the box.
    assert.deepStrictEqual(kept(win), [
      [null, 'pop'],
      [null, 'bell'],
    ]);
    assert.deepStrictEqual(listed(win), ['pop', 'bell']);
    for (const kind of ['send', 'receive']) sounds.play(kind);
    assert.deepStrictEqual(
      players.slice(2).map(p => p.src),
      [clipUrl('send-pop'), clipUrl('receive-bell')],
    );
    // Chosen by a script: the list shows it.  What is no sound of the
    // kind is no choice.
    sounds.setChoice('send', 'tap');
    sounds.setChoice('send', 'gong');
    assert.deepStrictEqual(listed(win), ['tap', 'bell']);
    assert.strictEqual(win.localStorage.getItem('kissSendSoundChoice'), 'tap');

    const later = makePage({
      stored: {kissSendSoundChoice: 'tap', kissFinishSoundChoice: 'glass'},
    });
    assert.deepStrictEqual(listed(later.win), ['tap', 'glass']);
    later.sounds.play('send');
    later.sounds.play('receive');
    assert.deepStrictEqual(
      later.players.map(p => p.src),
      [clipUrl('send-tap'), clipUrl('receive-glass')],
    );
    // A sound this page has not, kept by one that has more: the first.
    const older = makePage({stored: {kissSendSoundChoice: 'gong'}});
    assert.strictEqual(listed(older.win)[0], 'classic');
    older.sounds.play('send');
    assert.strictEqual(older.players[0].src, SEND_URL);
    // A daemon that has not the clip of the chosen sound, and a page
    // without a voice config: silence, and no error.
    const bare = makePage({
      voice: {chatSendAudioUrl: SEND_URL},
      stored: {kissSendSoundChoice: 'pop'},
    });
    bare.sounds.play('send');
    bare.sounds.play('receive');
    bare.sounds.preview('receive', 'chime');
    assert.strictEqual(bare.players.length, 0);
    const none = makePage({voice: null});
    none.sounds.play('send');
    none.sounds.preview('receive', 'bell');
    assert.strictEqual(none.players.length, 0);
  });

  await test('a preview of a chat sound plays the listed sound once, whatever its box says, and stops the preview before it; "Test" plays the sound of a chat that finished', async () => {
    const {win, players, sounds} = makePage();
    setBox(win, 'cfg-send-sound', false);
    sounds.play('send');
    assert.strictEqual(players.length, 0, 'the box is clear: a message sent makes no sound');
    click(win, byId(win, 'cfg-send-sound-preview'));
    assert.deepStrictEqual(
      players.map(p => [p.src, p.playCalls]),
      [[SEND_URL, 1]],
    );
    // The next one is not heard over it.
    choose(win, 'cfg-send-sound-choice', 'step');
    click(win, byId(win, 'cfg-send-sound-preview'));
    assert.strictEqual(players[1].src, clipUrl('send-step'));
    assert.ok(retired(players[0]), 'the first preview goes on');
    // The sound of a chat that finished, by the button of its row.
    click(win, byId(win, 'cfg-finish-sound-preview'));
    assert.strictEqual(players[2].src, RECEIVE_URL);
    assert.ok(retired(players[1]));
    // "Test": what the volume and the device are tried with.
    choose(win, 'cfg-finish-sound-choice', 'glass');
    click(win, byId(win, 'cfg-sounds-test'));
    assert.strictEqual(players[3].src, clipUrl('receive-glass'));
    assert.strictEqual(players[3].playCalls, 1);
    assert.ok(retired(players[2]));
    // A sound that has no clip stops the one before it and plays
    // nothing; the next preview has nothing to stop.
    sounds.preview('receive', 'gong');
    assert.strictEqual(players.length, 4);
    assert.ok(retired(players[3]));
    sounds.preview('send', 'classic');
    assert.strictEqual(players[4].src, SEND_URL);

    // A browser that refuses the sound (no gesture yet), one whose
    // play() answers nothing and one where it throws: silence, no
    // error.
    const refusal = Object.assign(new Error('no gesture yet'), {name: 'NotAllowedError'});
    const answers = [
      () => Promise.reject(refusal),
      () => null,
      () => {
        throw new Error('play() is broken');
      },
    ];
    for (const playResult of answers) {
      const page = makePage({playResult});
      page.sounds.play('send');
      page.sounds.preview('receive', 'chime');
      await settle();
      assert.deepStrictEqual(
        page.players.map(p => p.playCalls),
        [1, 1],
      );
    }
  });

  test('the volume slider sets how loud a chat sound plays, from silent to as loud as the clips are; speech keeps its own', () => {
    const {win, players, sounds} = makePage();
    sounds.play('send');
    assert.strictEqual(players[0].volume, 1);
    slide(win, 35);
    assert.deepStrictEqual(volumeShown(win), ['35', '35%']);
    assert.strictEqual(win.localStorage.getItem(VOLUME_KEY), '35');
    // Every way the page sounds takes it.
    sounds.play('send');
    sounds.play('receive');
    click(win, byId(win, 'cfg-send-sound-preview'));
    click(win, byId(win, 'cfg-sounds-test'));
    assert.deepStrictEqual(
      players.slice(1).map(p => p.volume),
      [0.35, 0.35, 0.35, 0.35],
    );
    // Silent: the clip is started all the same, and nothing is heard.
    slide(win, 0);
    assert.deepStrictEqual(volumeShown(win), ['0', '0%']);
    sounds.play('send');
    assert.deepStrictEqual([last(players).volume, last(players).playCalls], [0, 1]);
    // Set by a script: the slider shows it.  A level beyond the two
    // ends is the nearest end; what is no number is ignored.
    sounds.setVolume(0.5);
    assert.deepStrictEqual(volumeShown(win), ['50', '50%']);
    assert.strictEqual(win.localStorage.getItem(VOLUME_KEY), '50');
    sounds.setVolume(7);
    assert.deepStrictEqual(volumeShown(win), ['100', '100%']);
    sounds.setVolume(-1);
    assert.deepStrictEqual(volumeShown(win), ['0', '0%']);
    sounds.setVolume('loud');
    assert.deepStrictEqual(volumeShown(win), ['0', '0%']);
    assert.strictEqual(win.localStorage.getItem(VOLUME_KEY), '0');
    // The daemon speaks: speech is no sound of this list, and is not
    // turned down with them.
    const before = players.length;
    harness.send(win, {type: 'talk', text: 'hello', audioB64: 'AAAA', talkId: 'talk-1'});
    assert.strictEqual(players.length, before + 1, 'the speech has its player');
    assert.strictEqual(last(players).volume, undefined);

    // The next visit starts with the volume kept; what is no
    // percentage is the full volume.
    const visits = [
      ['40', 0.4, '40%'],
      ['0', 0, '0%'],
      ['100', 1, '100%'],
      ['loud', 1, '100%'],
      ['250', 1, '100%'],
      ['-5', 1, '100%'],
      ['', 1, '100%'],
    ];
    for (const [text, level, shown] of visits) {
      const page = makePage({stored: {[VOLUME_KEY]: text}});
      page.sounds.play('send');
      assert.strictEqual(page.players[0].volume, level, 'kept: ' + JSON.stringify(text));
      assert.strictEqual(volumeShown(page.win)[1], shown);
    }
  });

  test('while "Mute sounds and speech" is pressed no chat sound plays and a preview stays silent; pressed again, they sound', () => {
    const {win, players, sounds} = makePage({audioPrefs: true});
    sounds.play('send');
    assert.deepStrictEqual(
      players.map(p => [p.src, p.playCalls]),
      [[SEND_URL, 1]],
    );
    click(win, byId(win, 'cfg-audio-mute'));
    sounds.play('send');
    sounds.play('receive');
    assert.strictEqual(players.length, 1, 'muted');
    click(win, byId(win, 'cfg-send-sound-preview'));
    assert.strictEqual(last(players).playCalls, 0, 'a preview is muted too');
    // Pressed again: it sounds.
    click(win, byId(win, 'cfg-audio-mute'));
    sounds.play('send');
    assert.strictEqual(last(players).playCalls, 1);
  });

  test('each chat sound has its box, kept under its own key; the boxes, the lists and the volume follow the other pages of the browser', () => {
    const {win, players, sounds} = makePage();
    assert.deepStrictEqual(
      Object.keys(KINDS).map(kind => sounds.enabled(kind)),
      [true, true],
    );
    // The box of a chat that finished is cleared: that sound alone is
    // off.
    setBox(win, 'cfg-finish-sound', false);
    assert.deepStrictEqual(kept(win), [
      [null, null],
      ['off', null],
    ]);
    assert.strictEqual(sounds.enabled('receive'), false);
    sounds.play('receive');
    sounds.play('send');
    assert.deepStrictEqual(
      players.map(p => p.src),
      [SEND_URL],
    );
    // Set by a script: the box shows it.
    sounds.setEnabled('receive', true);
    sounds.setEnabled('send', false);
    assert.deepStrictEqual(boxes(win), [false, true]);
    assert.strictEqual(win.localStorage.getItem('kissFinishSound'), 'on');
    assert.strictEqual(win.localStorage.getItem('kissSendSound'), 'off');
    // The one box an older page had stood for the two chat sounds: a
    // mute kept from it holds for both.
    const old = makePage({stored: {kissVictorySound: 'off'}});
    assert.deepStrictEqual(boxes(old.win), [false, false]);

    // Another page of the profile chooses a sound, turns the volume
    // down, ticks a box and clears the other: this page shows it and
    // plays by it.
    otherPageStores(win, 'kissSendSoundChoice', 'drop');
    otherPageStores(win, VOLUME_KEY, '20');
    otherPageStores(win, 'kissSendSound', 'on');
    otherPageStores(win, 'kissFinishSound', 'off');
    assert.deepStrictEqual(listed(win), ['drop', 'classic']);
    assert.deepStrictEqual(volumeShown(win), ['20', '20%']);
    assert.deepStrictEqual(boxes(win), [true, false]);
    sounds.play('send');
    assert.deepStrictEqual(
      [last(players).src, last(players).volume],
      [clipUrl('send-drop'), 0.2],
    );
    const sounded = players.length;
    sounds.play('receive');
    assert.strictEqual(players.length, sounded);
    // It forgets everything the browser kept: all is as at first.
    win.localStorage.clear();
    win.dispatchEvent(new win.StorageEvent('storage', {key: null}));
    assert.deepStrictEqual(boxes(win), [true, true]);
    assert.deepStrictEqual(listed(win), ['classic', 'classic']);
    assert.deepStrictEqual(volumeShown(win), ['100', '100%']);
  });

  test('a page without storage keeps what its user chooses for the chat sounds for as long as it lives; a browser without Audio makes no sound and no error', () => {
    const {win, players, sounds} = makePage({url: null});
    assert.throws(() => win.localStorage.getItem(VOLUME_KEY), 'the fixture origin has no storage');
    assert.deepStrictEqual(boxes(win), [true, true]);
    assert.deepStrictEqual(volumeShown(win), ['100', '100%']);
    choose(win, 'cfg-send-sound-choice', 'drop');
    slide(win, 60);
    setBox(win, 'cfg-finish-sound', false);
    sounds.play('send');
    sounds.play('receive');
    assert.deepStrictEqual(
      players.map(p => [p.src, p.volume]),
      [[clipUrl('send-drop'), 0.6]],
    );
    assert.deepStrictEqual(listed(win), ['drop', 'classic']);
    assert.deepStrictEqual(boxes(win), [true, false]);

    const silent = makePage({audio: false});
    for (const kind of ['send', 'receive']) silent.sounds.play(kind);
    click(silent.win, byId(silent.win, 'cfg-send-sound-preview'));
    click(silent.win, byId(silent.win, 'cfg-sounds-test'));
  });

  await test('the project of a chat has its say on a sound: which one plays and how loud; a sound is tried at a volume of its own', async () => {
    let allowed = true;
    const refusal = Object.assign(new Error('no gesture yet'), {name: 'NotAllowedError'});
    const {win, players, sounds} = makePage({
      playResult: () => (allowed ? Promise.resolve() : Promise.reject(refusal)),
    });
    // What a project's panel has to choose from, and what this browser
    // plays where the project has no say.
    for (const kind of Object.keys(KINDS))
      assert.deepStrictEqual(harness.plain(sounds.sounds(kind)), KINDS[kind].sounds);
    choose(win, 'cfg-finish-sound-choice', 'bell');
    slide(win, 40);
    assert.deepStrictEqual(
      [sounds.choice('send'), sounds.choice('receive'), sounds.level()],
      ['classic', 'bell', 0.4],
    );
    // A project with no say on the sound; one that names the sound,
    // the volume, both (silent is a volume); one that names a sound
    // this page has not got, which is no say on the sound.
    sounds.play('receive', {});
    sounds.play('receive', {id: 'glass'});
    sounds.play('receive', {volume: 0.9});
    sounds.play('send', {id: 'tap', volume: 0});
    sounds.play('send', {id: 'gong', volume: 0.25});
    assert.deepStrictEqual(
      players.map(p => [p.src, p.volume, p.playCalls]),
      [
        [clipUrl('receive-bell'), 0.4, 1],
        [clipUrl('receive-glass'), 0.4, 1],
        [clipUrl('receive-bell'), 0.9, 1],
        [clipUrl('send-tap'), 0, 1],
        [SEND_URL, 0.25, 1],
      ],
    );
    // A project's "received" clip the browser would not sound yet is
    // the project's at the gesture too, though this browser has
    // changed its sound and its volume meanwhile.
    allowed = false;
    sounds.play('receive', {id: 'marimba', volume: 0.7});
    await settle();
    choose(win, 'cfg-finish-sound-choice', 'chime');
    slide(win, 10);
    allowed = true;
    win.document.body.dispatchEvent(new win.Event('pointerdown', {bubbles: true}));
    await settle();
    assert.deepStrictEqual(
      [last(players).src, last(players).volume, last(players).playCalls],
      [clipUrl('receive-marimba'), 0.7, 2],
    );
    // A sound tried from a project's panel: the one listed there, at
    // the project's volume; without one, at this browser's.
    sounds.preview('send', 'drop', 0.55);
    assert.deepStrictEqual(
      [last(players).src, last(players).volume],
      [clipUrl('send-drop'), 0.55],
    );
    sounds.preview('send', 'drop', 0);
    assert.strictEqual(last(players).volume, 0, 'silent is a volume');
    sounds.preview('send', 'drop');
    assert.strictEqual(last(players).volume, 0.1);
  });

  await test('the "received" clips a browser will not sound yet wait for a gesture, in order, however often it refuses them', async () => {
    let allowed = false;
    const refusal = Object.assign(new Error('no gesture yet'), {name: 'NotAllowedError'});
    const {win, players, sounds} = makePage({
      playResult: () => (allowed ? undefined : Promise.reject(refusal)),
    });
    const gesture = type => win.document.dispatchEvent(new win.Event(type, {bubbles: true}));
    sounds.play('receive');
    sounds.play('receive');
    await settle();
    assert.deepStrictEqual(
      players.map(p => p.playCalls),
      [1, 1],
    );
    // A key the browser does not take for the user's leave (Escape):
    // the first is refused again, and both wait on.
    gesture('keydown');
    await settle();
    assert.deepStrictEqual(
      players.map(p => p.playCalls),
      [2, 1],
    );
    allowed = true;
    gesture('pointerdown');
    await settle();
    assert.deepStrictEqual(
      players.map(p => p.playCalls),
      [3, 1],
      'the first sounds, the second waits for it',
    );
    players[0].fire('ended');
    await settle();
    assert.deepStrictEqual(
      players.map(p => p.playCalls),
      [3, 2],
      'BUG - a clip refused twice lost the one behind it',
    );
  });

  await test('the output device of the chat sounds is the speaker of "Voice and Speech": each plays there, and on the default one when it is gone', async () => {
    const gone = Object.assign(new Error('no such device'), {name: 'NotFoundError'});
    const {win, players, sounds} = makePage({
      audioPrefs: true,
      route: id => (id === 'spk-gone' ? Promise.reject(gone) : undefined),
    });
    assert.strictEqual(win.KissAudio.speaker(), '', 'the default one until the user chooses');
    win.KissAudio.setSpeaker('spk-headset');
    assert.strictEqual(win.localStorage.getItem('kissAudioSpeaker'), 'spk-headset');
    assert.strictEqual(byId(win, 'cfg-sounds-device').value, 'spk-headset');
    assert.strictEqual(byId(win, 'cfg-audio-speaker').value, 'spk-headset');
    sounds.play('send');
    sounds.play('receive');
    click(win, byId(win, 'cfg-send-sound-preview'));
    await settle();
    assert.deepStrictEqual(
      players.map(p => [p.sinkId, p.calls]),
      Array(3).fill(['spk-headset', ['sink:spk-headset', 'play']]),
    );
    // The device is unplugged: the browser refuses it, and the sound
    // is sent to the default one instead.
    win.KissAudio.setSpeaker('spk-gone');
    sounds.play('send');
    click(win, byId(win, 'cfg-sounds-test'));
    await settle();
    assert.deepStrictEqual(
      players.slice(3).map(p => [p.sinkId, p.calls]),
      Array(2).fill(['', ['sink:spk-gone', 'sink:', 'play']]),
    );
    // A page without audioPrefs.js plays on the default device.
    const plain = makePage();
    plain.sounds.play('send');
    assert.strictEqual(plain.players[0].playCalls, 1);
  });

  report('kissSounds');
}

main().catch(e => {
  console.error(e);
  process.exit(1);
});
