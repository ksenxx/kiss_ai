// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// The Settings sheet's "Voice and Speech" subpanel and the audio choices
// it edits (media/audioPrefs.js), kept per browser profile: the
// microphone the voice trigger and dictation open, the speaker the
// page's speech and its "working on it" ack play on, and the mute of
// both.  (The chat sounds follow the same choices: chatSounds.test.js.)
//
// The real chat.html + main.js + audioPrefs.js + voice.js run in jsdom
// over the scripted microphone of voice_page_helpers; `Audio` is the
// recording stub of speech_helpers, whose players log `sink:<id>` and
// `play` in the order the page asked for them.

'use strict';

const assert = require('assert');
const {send, byId, settle} = require('./simplify2_harness');
const {openSettings, closeSettings} = require('./settings_helpers');
const {
  makeVoicePage,
  startPipeline,
  micBtn,
  speakRound,
  dictate,
} = require('./voice_page_helpers');
const {installAudio, installRoutedAudio} = require('./speech_helpers');
const {makeRunner} = require('./ui_antipattern_harness');

// Every page built; the runner closes them when the test has ended.
const windows = [];
const {test, report} = makeRunner({windows});

const MIC_KEY = 'kissAudioMic';
const SPEAKER_KEY = 'kissAudioSpeaker';
const MUTED_KEY = 'kissAudioMuted';
const ACK = '/media/working-on-it.mp3';
// What the voice pipeline asks of a microphone, whichever it is.
const MIC_QUALITY = {
  echoCancellation: true,
  noiseSuppression: true,
  channelCount: 1,
};
// What Chrome lists once the page may use the microphone: its two
// aliases of the system's devices, the devices, one of them unnamed.
const DEVICES = [
  {kind: 'audioinput', deviceId: 'default', label: 'Default - Built-in'},
  {kind: 'audioinput', deviceId: 'communications', label: 'Communications'},
  {kind: 'audioinput', deviceId: 'mic-builtin', label: 'Built-in Microphone'},
  {kind: 'audioinput', deviceId: 'mic-usb', label: ''},
  {kind: 'videoinput', deviceId: 'cam', label: 'Camera'},
  {kind: 'audiooutput', deviceId: 'default', label: 'Default - Speakers'},
  {kind: 'audiooutput', deviceId: 'spk-headset', label: 'Headset'},
];
// What a browser lists before the page may use the microphone.
const UNNAMED = [
  {kind: 'audioinput', deviceId: '', label: ''},
  {kind: 'audiooutput', deviceId: '', label: ''},
];

/**
 * A chat page with audioPrefs.js, whose microphone requests are granted
 * at once.  `stored` is the localStorage of an earlier visit, `devices`
 * what the browser lists (DEVICES), `routing: false` a browser without
 * `setSinkId`, `route` what the browser answers when a clip is sent to
 * a speaker (installRoutedAudio).
 */
function makeAudioPage(options) {
  const opts = options || {};
  let players;
  const page = makeVoicePage({
    autoGrant: true,
    devices: opts.devices || DEVICES,
    extraScripts: ['audioPrefs.js'],
    beforeScripts(win) {
      for (const [key, value] of Object.entries(opts.stored || {})) {
        win.localStorage.setItem(key, value);
      }
      players =
        opts.routing === false
          ? installAudio(win)
          : installRoutedAudio(win, opts.route);
    },
  });
  windows.push(page.win);
  return Object.assign(page, {players});
}

/** Pick `value` in the select `#id`, as the user does. */
function choose(win, id, value) {
  const select = byId(win, id);
  select.value = value;
  select.dispatchEvent(new win.Event('change', {bubbles: true}));
}

/** The entries of the select `#id`, as [value, text]. */
function entries(win, id) {
  return Array.from(byId(win, id).options, o => [o.value, o.textContent]);
}

/**
 * What the page asked of the microphone, request by request: plain
 * copies, since an object made by the page belongs to the page's realm
 * and is never deepStrictEqual to one written here.
 */
function micRequests(page) {
  return page.mic.calls.map(call =>
    JSON.parse(JSON.stringify(call.constraints.audio)),
  );
}

/** The daemon speaks: one `talk` event with a synthesized clip. */
function speak(win, talkId) {
  send(win, {type: 'talk', text: 'hello', audioB64: 'AAAA', talkId});
}

/** Another page of the profile stored `value` under `key`. */
function storedElsewhere(win, key, value) {
  win.localStorage.setItem(key, value);
  const event = new win.Event('storage');
  event.key = key;
  event.newValue = value;
  event.storageArea = win.localStorage;
  win.dispatchEvent(event);
}

async function main() {
  await test('"Voice and Speech" folds the voice and audio controls, closed whenever the sheet opens', async () => {
    const {win} = makeAudioPage();
    await settle();
    openSettings(win);
    const toggle = byId(win, 'voice-speech-toggle');
    const body = byId(win, 'voice-speech-body');
    assert.strictEqual(toggle.textContent.trim(), 'Voice and Speech');
    assert.strictEqual(toggle.getAttribute('aria-controls'), body.id);
    assert.ok(body.hidden, 'folded when the sheet opens');
    assert.strictEqual(toggle.getAttribute('aria-expanded'), 'false');
    toggle.click();
    assert.ok(!body.hidden, 'a press on its header unfolds it');
    assert.strictEqual(toggle.getAttribute('aria-expanded'), 'true');
    // Its controls, each under the text that names it.
    assert.deepStrictEqual(
      Array.from(body.querySelectorAll('select, input, button'), control => [
        control.id,
        (control.closest('label') || control).textContent
          .trim()
          .split('\n')[0]
          .trim(),
      ]),
      [
        ['cfg-voice-auto-submit', 'Auto submit spoken task'],
        ['cfg-voice-sensitivity', 'Wake phrase ("Hey Sorcar") sensitivity'],
        ['cfg-audio-mic', 'Microphone'],
        ['cfg-audio-speaker', 'Speaker'],
        ['cfg-audio-devices', 'List devices'],
        ['cfg-audio-mute', 'Mute sounds and speech'],
      ],
    );
    closeSettings(win);
    openSettings(win);
    assert.ok(body.hidden, 'folded again by the next opening');
  });

  await test('the lists name the devices after "System default" and keep the choice', async () => {
    const page = makeAudioPage();
    const {win} = page;
    await settle();
    // Chrome's aliases of the system's devices are our first entry; a
    // device the browser does not name is numbered.
    assert.deepStrictEqual(entries(win, 'cfg-audio-mic'), [
      ['', 'System default'],
      ['mic-builtin', 'Built-in Microphone'],
      ['mic-usb', 'Microphone 2'],
    ]);
    assert.deepStrictEqual(entries(win, 'cfg-audio-speaker'), [
      ['', 'System default'],
      ['spk-headset', 'Headset'],
    ]);
    assert.strictEqual(byId(win, 'cfg-audio-mic').value, '');
    assert.strictEqual(byId(win, 'cfg-audio-speaker').value, '');
    assert.ok(byId(win, 'cfg-audio-devices').hidden, 'nothing left to list');
    choose(win, 'cfg-audio-mic', 'mic-usb');
    choose(win, 'cfg-audio-speaker', 'spk-headset');
    assert.strictEqual(win.localStorage.getItem(MIC_KEY), 'mic-usb');
    assert.strictEqual(win.localStorage.getItem(SPEAKER_KEY), 'spk-headset');

    // The next visit shows the choice.
    const later = makeAudioPage({
      stored: {[MIC_KEY]: 'mic-usb', [SPEAKER_KEY]: 'spk-headset'},
    });
    await settle();
    assert.strictEqual(byId(later.win, 'cfg-audio-mic').value, 'mic-usb');
    assert.strictEqual(
      byId(later.win, 'cfg-audio-speaker').value,
      'spk-headset',
    );
    // The headset is unplugged: the choice stays, shown as not there.
    later.devices.splice(0, later.devices.length, ...DEVICES.slice(0, 5));
    later.win.navigator.mediaDevices.dispatchEvent(
      new later.win.Event('devicechange'),
    );
    await settle();
    assert.deepStrictEqual(entries(later.win, 'cfg-audio-speaker'), [
      ['', 'System default'],
      ['spk-headset', 'Previously chosen speaker (not listed)'],
    ]);
    assert.strictEqual(
      byId(later.win, 'cfg-audio-speaker').value,
      'spk-headset',
    );
    // Another page of the profile goes back to the default microphone.
    storedElsewhere(later.win, MIC_KEY, '');
    assert.strictEqual(byId(later.win, 'cfg-audio-mic').value, '');
  });

  await test('the voice trigger opens the chosen microphone, at once when it is listening', async () => {
    const page = makeAudioPage();
    const {win} = page;
    await startPipeline(page);
    assert.deepStrictEqual(micRequests(page), [MIC_QUALITY]);
    // A task spoken into the old microphone is still being transcribed.
    const round = speakRound(page);
    choose(win, 'cfg-audio-mic', 'mic-usb');
    await settle();
    assert.deepStrictEqual(micRequests(page), [
      MIC_QUALITY,
      Object.assign({deviceId: {exact: 'mic-usb'}}, MIC_QUALITY),
    ]);
    assert.strictEqual(
      page.state.tracks[0].readyState,
      'ended',
      'the microphone it listened on is released',
    );
    assert.strictEqual(page.state.tracks[1].readyState, 'live');
    assert.ok(micBtn(win).classList.contains('voice-listening'));
    send(win, {type: 'voiceSpeech', text: 'run the tests', round});
    assert.deepStrictEqual(
      page.posted.filter(m => m.type === 'submit').map(m => m.prompt),
      ['run the tests'],
      'the task spoken before the change is not lost',
    );
    // A trigger that is off stays off: the choice waits for its click.
    micBtn(win).click();
    choose(win, 'cfg-audio-mic', 'mic-builtin');
    await settle();
    assert.strictEqual(page.mic.calls.length, 2);
    assert.ok(!micBtn(win).classList.contains('voice-listening'));

    // Chosen while the trigger still asks for the old microphone: that
    // one is released as soon as the browser hands it over.
    const starting = makeVoicePage({
      devices: DEVICES,
      extraScripts: ['audioPrefs.js'],
    });
    windows.push(starting.win);
    micBtn(starting.win).click();
    await settle();
    choose(starting.win, 'cfg-audio-mic', 'mic-usb');
    assert.ok(micBtn(starting.win).classList.contains('voice-loading'));
    starting.mic.calls[0].grant();
    await settle();
    assert.deepStrictEqual(micRequests(starting), [
      MIC_QUALITY,
      Object.assign({deviceId: {exact: 'mic-usb'}}, MIC_QUALITY),
    ]);
    assert.strictEqual(starting.state.tracks[0].readyState, 'ended');
    starting.mic.calls[1].grant();
    await settle();
    assert.ok(micBtn(starting.win).classList.contains('voice-listening'));
  });

  await test('dictation moves to a newly chosen microphone too', async () => {
    const page = makeAudioPage();
    const {win} = page;
    const dictateBtn = byId(win, 'dictate-btn');
    dictateBtn.click();
    await settle();
    assert.ok(dictateBtn.classList.contains('active'), 'dictating');
    // Another page of the profile picks the microphone.
    storedElsewhere(win, MIC_KEY, 'mic-builtin');
    await settle();
    assert.deepStrictEqual(micRequests(page), [
      MIC_QUALITY,
      Object.assign({deviceId: {exact: 'mic-builtin'}}, MIC_QUALITY),
    ]);
    assert.strictEqual(page.state.tracks[0].readyState, 'ended');
    assert.ok(dictateBtn.classList.contains('active'), 'still dictating');
  });

  await test('a chosen microphone that is gone gives way to the default one; a refusal is not asked twice', async () => {
    // (A page whose microphone requests wait for the test's answer.)
    const page = makeVoicePage({
      devices: DEVICES,
      extraScripts: ['audioPrefs.js'],
      beforeScripts: win => win.localStorage.setItem(MIC_KEY, 'mic-gone'),
    });
    windows.push(page.win);
    const {win} = page;
    micBtn(win).click();
    await settle();
    assert.deepStrictEqual(micRequests(page), [
      Object.assign({deviceId: {exact: 'mic-gone'}}, MIC_QUALITY),
    ]);
    page.mic.calls[0].refuse('no such device', 'OverconstrainedError');
    await settle();
    assert.deepStrictEqual(micRequests(page)[1], MIC_QUALITY);
    page.mic.calls[1].grant();
    await settle();
    assert.ok(micBtn(win).classList.contains('voice-listening'));
    // Safari says NotFoundError for the same thing.
    micBtn(win).click();
    micBtn(win).click();
    await settle();
    page.mic.calls[2].refuse('no such device', 'NotFoundError');
    await settle();
    assert.deepStrictEqual(micRequests(page)[3], MIC_QUALITY);
    page.mic.calls[3].grant();
    await settle();
    assert.ok(micBtn(win).classList.contains('voice-listening'));
    // The user says no: that is an answer, not a missing device.
    micBtn(win).click();
    micBtn(win).click();
    await settle();
    page.mic.calls[4].refuse();
    await settle();
    assert.strictEqual(page.mic.calls.length, 5, 'asked once');
    assert.ok(micBtn(win).classList.contains('voice-error'));
  });

  await test('speech and the ack play on the chosen speaker, and on the default one when the browser refuses it', async () => {
    const page = makeAudioPage({stored: {[SPEAKER_KEY]: 'spk-headset'}});
    const {win, players} = page;
    await startPipeline(page);
    speak(win, 'talk-1');
    dictate(page, 'run the tests');
    await settle();
    // Routed before it starts: nothing is heard on the default speaker.
    assert.deepStrictEqual(
      players.map(p => [p.src, p.calls]),
      [
        ['data:audio/mpeg;base64,AAAA', ['sink:spk-headset', 'play']],
        [ACK, ['sink:spk-headset', 'play']],
      ],
    );
    // Back to the default speaker: the next clip needs no routing.
    choose(win, 'cfg-audio-speaker', '');
    players[0].onended();
    speak(win, 'talk-2');
    await settle();
    assert.deepStrictEqual(players[2].calls, ['play']);

    const unplugged = makeAudioPage({
      stored: {[SPEAKER_KEY]: 'spk-gone'},
      // (A browser that refuses the default speaker too still plays.)
      route: () => Promise.reject(new Error('no such speaker')),
    });
    speak(unplugged.win, 'talk-1');
    await settle();
    assert.deepStrictEqual(unplugged.players[0].calls, [
      'sink:spk-gone',
      'sink:',
      'play',
    ]);
    assert.strictEqual(unplugged.players[0].sinkId, '', 'the default one');
  });

  await test('a browser that cannot route sound offers no speaker and plays on its own', async () => {
    const {win, players} = makeAudioPage({
      routing: false,
      stored: {[SPEAKER_KEY]: 'spk-headset'},
    });
    await settle();
    const speaker = byId(win, 'cfg-audio-speaker');
    assert.ok(speaker.disabled);
    assert.ok(/cannot/.test(speaker.title), speaker.title);
    assert.ok(!byId(win, 'cfg-audio-mic').disabled);
    speak(win, 'talk-1');
    assert.strictEqual(players[0].playCalls, 1);
  });

  await test('the mute button silences speech and the ack at once, in every page of the profile, until it is pressed again', async () => {
    const page = makeAudioPage();
    const {win, players} = page;
    await startPipeline(page);
    const mute = byId(win, 'cfg-audio-mute');
    assert.strictEqual(mute.getAttribute('aria-pressed'), 'false');
    speak(win, 'talk-1');
    speak(win, 'talk-2');
    assert.strictEqual(players.length, 1, 'one clip at a time');
    mute.click();
    assert.strictEqual(mute.getAttribute('aria-pressed'), 'true');
    assert.strictEqual(win.localStorage.getItem(MUTED_KEY), '1');
    // The clip being spoken stops, and the one waiting is not started
    // when the browser reports the pause.
    assert.strictEqual(players[0].pauseCalls, 1);
    players[0].fire('pause');
    assert.strictEqual(players[0].src, '');
    speak(win, 'talk-3');
    dictate(page, 'run the tests');
    await settle();
    assert.strictEqual(players.length, 1, 'neither speech nor the ack');
    mute.click();
    assert.strictEqual(mute.getAttribute('aria-pressed'), 'false');
    assert.strictEqual(win.localStorage.getItem(MUTED_KEY), '0');
    speak(win, 'talk-4');
    assert.deepStrictEqual(players[1].calls, ['play']);
    // Muted in another page of the profile: this one falls silent too.
    // What sounds is stopped, the speech and the ack; a clip that has
    // ended or failed is left alone.
    players[1].fire('ended');
    speak(win, 'talk-5');
    players[2].fire('error');
    speak(win, 'talk-6');
    dictate(page, 'run the tests');
    await settle();
    storedElsewhere(win, MUTED_KEY, '1');
    assert.strictEqual(mute.getAttribute('aria-pressed'), 'true');
    assert.deepStrictEqual(
      players
        .slice(1)
        .map(p => [p.src === ACK ? 'ack' : 'speech', p.pauseCalls]),
      [
        ['speech', 0],
        ['speech', 0],
        ['speech', 1],
        ['ack', 1],
      ],
    );
    // The next visit is still muted.
    const later = makeAudioPage({stored: {[MUTED_KEY]: '1'}});
    assert.strictEqual(
      byId(later.win, 'cfg-audio-mute').getAttribute('aria-pressed'),
      'true',
    );
    speak(later.win, 'talk-1');
    assert.strictEqual(later.players.length, 0);

    // Muted while clips wait for their speaker: they never start, and
    // the speech after them is not held up.
    const routing = [];
    const slow = makeAudioPage({
      stored: {[SPEAKER_KEY]: 'spk-headset'},
      route: () => new Promise(resolve => routing.push(resolve)),
    });
    await startPipeline(slow);
    speak(slow.win, 'talk-1');
    dictate(slow, 'run the tests');
    await settle();
    byId(slow.win, 'cfg-audio-mute').click();
    routing.forEach(routed => routed());
    await settle();
    assert.deepStrictEqual(
      slow.players.map(p => p.calls),
      [['sink:spk-headset'], ['sink:spk-headset']],
    );
    byId(slow.win, 'cfg-audio-mute').click();
    speak(slow.win, 'talk-2');
    routing.forEach(routed => routed());
    await settle();
    assert.deepStrictEqual(slow.players[2].calls, ['sink:spk-headset', 'play']);
  });

  await test('"List devices" asks for the microphone once and names the devices; a refusal is said', async () => {
    const page = makeVoicePage({
      devices: UNNAMED,
      extraScripts: ['audioPrefs.js'],
    });
    windows.push(page.win);
    const {win} = page;
    await settle();
    const list = byId(win, 'cfg-audio-devices');
    const note = byId(win, 'cfg-audio-note');
    assert.ok(!list.hidden, 'the browser names no device yet');
    assert.ok(note.hidden);
    assert.deepStrictEqual(entries(win, 'cfg-audio-mic'), [
      ['', 'System default'],
    ]);
    list.click();
    assert.deepStrictEqual(micRequests(page), [true]);
    page.mic.calls[0].refuse('Permission denied');
    await settle();
    assert.ok(!note.hidden);
    assert.ok(/Permission denied/.test(note.textContent), note.textContent);
    // Allowed this time: the browser names its devices from then on.
    list.click();
    page.devices.splice(0, page.devices.length, ...DEVICES);
    page.mic.calls[1].grant();
    await settle();
    assert.strictEqual(
      page.state.tracks[0].readyState,
      'ended',
      'the microphone was opened only to be allowed',
    );
    assert.strictEqual(entries(win, 'cfg-audio-mic').length, 3);
    assert.strictEqual(entries(win, 'cfg-audio-speaker').length, 2);
    assert.ok(list.hidden);
    assert.ok(note.hidden);
  });

  await test('"Sounds" offers the same speaker as its output device, has the devices named too and says when the page is muted; a browser that cannot route sound says so instead of the list', async () => {
    const page = makeVoicePage({
      devices: UNNAMED,
      extraScripts: ['audioPrefs.js'],
      beforeScripts: win => installRoutedAudio(win),
    });
    windows.push(page.win);
    const {win} = page;
    await settle();
    const list = byId(win, 'cfg-sounds-devices');
    const note = byId(win, 'cfg-sounds-device-note');
    assert.ok(!byId(win, 'cfg-sounds-device-field').hidden);
    assert.ok(byId(win, 'cfg-sounds-device-fixed').hidden);
    assert.deepStrictEqual(entries(win, 'cfg-sounds-device'), [['', 'System default']]);
    // The browser names no device yet: the button of "Sounds" asks
    // for the microphone as the one of "Voice and Speech" does, and
    // both subpanels say what the browser answered.
    assert.ok(!list.hidden);
    list.click();
    page.mic.calls[0].refuse('Permission denied');
    await settle();
    for (const said of [note, byId(win, 'cfg-audio-note')]) {
      assert.ok(!said.hidden);
      assert.ok(/Permission denied/.test(said.textContent), said.textContent);
    }
    list.click();
    page.devices.splice(0, page.devices.length, ...DEVICES);
    page.mic.calls[1].grant();
    await settle();
    assert.ok(list.hidden, 'nothing left to list');
    assert.ok(note.hidden);
    // The speakers alone, as "Voice and Speech" lists them.
    assert.deepStrictEqual(entries(win, 'cfg-sounds-device'), [
      ['', 'System default'],
      ['spk-headset', 'Headset'],
    ]);
    assert.deepStrictEqual(
      entries(win, 'cfg-sounds-device'),
      entries(win, 'cfg-audio-speaker'),
    );
    // One choice, shown in both subpanels, whichever it is made in.
    choose(win, 'cfg-sounds-device', 'spk-headset');
    assert.strictEqual(win.localStorage.getItem(SPEAKER_KEY), 'spk-headset');
    assert.strictEqual(byId(win, 'cfg-audio-speaker').value, 'spk-headset');
    choose(win, 'cfg-audio-speaker', '');
    assert.strictEqual(byId(win, 'cfg-sounds-device').value, '');
    // Another page of the profile chooses the headset.
    storedElsewhere(win, SPEAKER_KEY, 'spk-headset');
    assert.strictEqual(byId(win, 'cfg-sounds-device').value, 'spk-headset');
    // The headset is unplugged: the list is read again when "Sounds"
    // is unfolded, and the choice stays, shown as not there.
    page.devices.splice(0, page.devices.length, ...DEVICES.slice(0, 6));
    byId(win, 'sounds-toggle').click();
    await settle();
    assert.deepStrictEqual(entries(win, 'cfg-sounds-device'), [
      ['', 'System default'],
      ['spk-headset', 'Previously chosen speaker (not listed)'],
    ]);
    // The note of the mute shows while the page is muted.
    const muted = byId(win, 'cfg-sounds-muted');
    assert.ok(muted.hidden);
    byId(win, 'cfg-audio-mute').click();
    assert.ok(!muted.hidden);
    assert.ok(/Mute sounds and speech/.test(muted.textContent), muted.textContent);
    storedElsewhere(win, MUTED_KEY, '0');
    assert.ok(muted.hidden, 'unmuted by another page');
    // Another page clears everything the browser kept: the default
    // speaker and microphone again, and no mute.
    choose(win, 'cfg-audio-mic', 'mic-usb');
    byId(win, 'cfg-audio-mute').click();
    win.localStorage.clear();
    const cleared = storageArea =>
      win.dispatchEvent(new win.StorageEvent('storage', {key: null, storageArea}));
    cleared(win.localStorage);
    assert.deepStrictEqual(
      [byId(win, 'cfg-audio-speaker').value, win.KissAudio.micId(), win.KissAudio.muted()],
      ['', '', false],
      'BUG - a choice outlived the storage it was kept in',
    );
    assert.strictEqual(byId(win, 'cfg-sounds-device').value, '');
    assert.ok(muted.hidden);
    // Review W1-RR4: a frame that clears its session storage clears
    // no choice, not even one the full storage had no room to keep.
    win.localStorage.setItem('filler', 'x'.repeat(4999000));
    assert.throws(() => {
      for (let n = 0; ; n++) win.localStorage.setItem('f' + n, 'x'.repeat(10));
    });
    choose(win, 'cfg-audio-mic', 'mic-usb');
    assert.strictEqual(win.localStorage.getItem(MIC_KEY), null);
    cleared(win.sessionStorage);
    assert.strictEqual(win.KissAudio.micId(), 'mic-usb');
    win.localStorage.clear();

    // A browser that plays on the system's speaker only: "Sounds" says
    // so where the list would be, and has no devices to have named.
    const fixed = makeVoicePage({devices: UNNAMED, extraScripts: ['audioPrefs.js']});
    windows.push(fixed.win);
    await settle();
    assert.ok(byId(fixed.win, 'cfg-sounds-device-field').hidden);
    const says = byId(fixed.win, 'cfg-sounds-device-fixed');
    assert.ok(!says.hidden);
    assert.ok(/cannot play on an output device of your choice/.test(says.textContent));
    assert.ok(byId(fixed.win, 'cfg-sounds-devices').hidden);
    assert.ok(!byId(fixed.win, 'cfg-audio-devices').hidden, 'the microphones can be named');
  });

  // Audit 2026-12-13 (W1-8): a clip on its way to a speaker started
  // there whatever the user did meanwhile.
  await test('a clip waiting for its speaker follows a new choice of speaker, and a mute since lifted keeps it from starting', async () => {
    const routing = [];
    const {win} = makeAudioPage({
      stored: {[SPEAKER_KEY]: 'spk-headset'},
      route: () => new Promise((resolve, reject) => routing.push({resolve, reject})),
    });
    await settle();
    const clip = () => {
      const player = new win.Audio('clip');
      const outcome = [];
      win.KissAudio.play(player).then(
        () => outcome.push('played'),
        err => outcome.push(err.name),
      );
      return {player, outcome};
    };
    // Another speaker chosen while the first answers: the clip goes there.
    const moved = clip();
    storedElsewhere(win, SPEAKER_KEY, 'spk-other');
    routing.shift().resolve();
    await settle();
    assert.deepStrictEqual(moved.player.calls, ['sink:spk-headset', 'sink:spk-other']);
    routing.shift().resolve();
    await settle();
    assert.deepStrictEqual([moved.player.calls.slice(2), moved.outcome], [['play'], ['played']]);
    // The first refuses meanwhile: the default speaker is not where it
    // stays either.
    const refused = clip();
    storedElsewhere(win, SPEAKER_KEY, 'spk-headset');
    routing.shift().reject(new Error('unplugged'));
    await settle();
    routing.shift().resolve();
    await settle();
    assert.deepStrictEqual(refused.player.calls, ['sink:spk-other', 'sink:', 'sink:spk-headset']);
    routing.shift().resolve();
    await settle();
    assert.deepStrictEqual(refused.outcome, ['played']);
    // Muted and unmuted while it waits: it was asked for before the mute.
    const hushed = clip();
    byId(win, 'cfg-audio-mute').click();
    byId(win, 'cfg-audio-mute').click();
    routing.shift().resolve();
    await settle();
    assert.deepStrictEqual(
      [hushed.player.calls, hushed.outcome],
      [['sink:spk-headset'], ['AbortError']],
    );
    // Asked for while muted (a preview), unmuted before its speaker
    // answers: it is refused at once and never waits for the speaker.
    byId(win, 'cfg-audio-mute').click();
    const preview = clip();
    byId(win, 'cfg-audio-mute').click();
    await settle();
    assert.deepStrictEqual(
      [preview.player.calls, preview.outcome, routing.length],
      [[], ['AbortError'], 0],
    );
  });

  // Audit 2026-12-13 (W1-9): a storage event waits in the queue of the
  // page it is for, and what it carries can be older than a choice
  // made on that page since.
  await test('a choice of another page that comes after a newer one made here does not undo it', async () => {
    const page = makeAudioPage();
    const {win} = page;
    await startPipeline(page);
    // What another page stored under *key*, come late.
    const late = (key, newValue) => {
      const event = new win.Event('storage');
      Object.assign(event, {key, newValue, storageArea: win.localStorage});
      win.dispatchEvent(event);
    };
    // The microphone requests so far, and the state of each one's track.
    const listening = () => [
      page.mic.calls.length,
      page.state.tracks.map(track => track.readyState),
    ];
    choose(win, 'cfg-audio-speaker', 'spk-headset');
    late(SPEAKER_KEY, '');
    choose(win, 'cfg-audio-mic', 'mic-usb');
    await settle();
    late(MIC_KEY, 'mic-builtin');
    byId(win, 'cfg-audio-mute').click();
    late(MUTED_KEY, '0');
    await settle();
    assert.deepStrictEqual(
      [byId(win, 'cfg-audio-speaker').value, win.KissAudio.micId(), win.KissAudio.muted()],
      ['spk-headset', 'mic-usb', true],
    );
    assert.deepStrictEqual(
      [byId(win, 'cfg-sounds-device').value, byId(win, 'cfg-audio-mic').value],
      ['spk-headset', 'mic-usb'],
    );
    // The trigger did not start over on the microphone it listens on.
    assert.deepStrictEqual(listening(), [2, ['ended', 'live']]);
    // Another page stores a speaker, then a microphone.  The speaker's
    // event finds that microphone in the storage already; the trigger
    // moves to it at its own event, which is the one that tells of it.
    win.localStorage.setItem(MIC_KEY, 'mic-builtin');
    late(SPEAKER_KEY, 'spk-headset');
    await settle();
    assert.deepStrictEqual([win.KissAudio.micId(), listening()], ['mic-usb', [2, ['ended', 'live']]]);
    late(MIC_KEY, 'mic-builtin');
    await settle();
    assert.deepStrictEqual(
      [win.KissAudio.micId(), listening()],
      ['mic-builtin', [3, ['ended', 'ended', 'live']]],
    );
  });

  // Audit 2026-12-13 (W1-10): two readings of the devices, or two
  // requests for the microphone, can be answered in the other order.
  await test('an earlier reading of the devices or request for the microphone answered late changes nothing', async () => {
    const page = makeVoicePage({devices: UNNAMED, extraScripts: ['audioPrefs.js']});
    windows.push(page.win);
    const {win} = page;
    await settle();
    const list = byId(win, 'cfg-audio-devices');
    const note = byId(win, 'cfg-audio-note');
    // The later request is granted, then the earlier one refused.
    list.click();
    list.click();
    page.devices.splice(0, page.devices.length, ...DEVICES);
    page.mic.calls[1].grant();
    await settle();
    page.mic.calls[0].refuse('Permission denied');
    await settle();
    assert.ok(note.hidden, note.textContent);
    // The later is refused, then the earlier granted: its microphone
    // is released all the same.
    list.click();
    list.click();
    page.mic.calls[3].refuse('Permission denied');
    await settle();
    page.mic.calls[2].grant();
    await settle();
    assert.ok(/Permission denied/.test(note.textContent), note.textContent);
    assert.deepStrictEqual(
      page.state.tracks.map(track => track.readyState),
      ['ended', 'ended'],
    );
    // Two readings, the later answered first.
    const readings = [];
    win.navigator.mediaDevices.enumerateDevices = () =>
      new Promise(resolve => readings.push(resolve));
    byId(win, 'sounds-toggle').click();
    byId(win, 'sounds-toggle').click();
    readings[1](DEVICES);
    await settle();
    readings[0]([]);
    await settle();
    assert.strictEqual(entries(win, 'cfg-audio-speaker').length, 2);
  });

  report('audioPrefs');
}

main().catch(e => {
  console.error(e);
  process.exit(1);
});
