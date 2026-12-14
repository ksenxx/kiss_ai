// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// The user's audio choices, kept per browser profile (localStorage,
// like the other voice settings): the microphone the voice trigger and
// dictation listen on, the speaker the page's speech and sounds play
// on, and a mute of all of them.  The Settings sheet's "Voice and
// Speech" subpanel edits them (chat.html #cfg-audio-*); its "Sounds"
// subpanel shows the speaker again, as the "Output device" of the
// sounds (#cfg-sounds-device*), and says when the page is muted.
// main.js, kissSounds.js and voice.js ask `window.KissAudio` before
// they open the microphone or start a clip, and start every clip
// through its `play`, which is what lets a mute stop the ones that
// sound.  voice.js hears of another microphone through the window
// event `kiss-audio-mic`, which also fires when another page of the
// profile chose it (its `storage` event).
//
// A browser names its devices only to a page that may use the
// microphone, so the lists hold "System default" alone until then:
// "List devices" asks for the microphone once.  A device id is the
// browser's own for this site, so none of this is the daemon's.

(function (global) {
  'use strict';

  const MIC_KEY = 'kissAudioMic';
  const SPEAKER_KEY = 'kissAudioSpeaker';
  const MUTED_KEY = 'kissAudioMuted';
  // Chrome lists the system's devices a second time under these ids;
  // "System default" stands for them.
  const ALIAS_IDS = ['default', 'communications'];

  const micSelect = document.getElementById('cfg-audio-mic');
  const speakerSelect = document.getElementById('cfg-audio-speaker');
  const devicesBtn = document.getElementById('cfg-audio-devices');
  const note = document.getElementById('cfg-audio-note');
  const muteBtn = document.getElementById('cfg-audio-mute');
  // The speaker again, in the "Sounds" subpanel: one choice, shown in
  // both, with the button that has the devices named and the note of
  // a browser that will not name them.
  const soundsSelect = document.getElementById('cfg-sounds-device');
  const soundsDevicesBtn = document.getElementById('cfg-sounds-devices');
  const soundsNote = document.getElementById('cfg-sounds-device-note');
  // Whether this browser plays a clip on a speaker of the page's
  // choice (the Android browsers do not).
  const routesSound = 'setSinkId' in global.HTMLMediaElement.prototype;
  // Undefined where the page is not served securely: no device can be
  // listed there, and none opened.
  const media = global.navigator.mediaDevices;

  function stored(key) {
    try {
      return global.localStorage.getItem(key) || '';
    } catch (_e) {
      return '';
    }
  }

  function store(key, value) {
    try {
      global.localStorage.setItem(key, value);
    } catch (_e) {}
  }

  /** The storage the choices are kept in, or null where the page has none. */
  function choicesArea() {
    try {
      return global.localStorage;
    } catch (_e) {
      return null;
    }
  }

  // The choices: device ids ('' is the browser's default device).
  let mic = stored(MIC_KEY);
  let speaker = stored(SPEAKER_KEY);
  let muted = stored(MUTED_KEY) === '1';
  // What the browser listed last.
  let devices = [];
  // The clips play() started, less the ones seen to be over.
  const started = new Set();
  // How often the page was muted: a clip asked for before a mute does
  // not start after it, lifted or not.
  let mutes = 0;
  // The latest reading of the devices and the latest request for the
  // microphone: an earlier one answered late is not what the lists and
  // the note show.
  let readings = 0;
  let requests = 0;

  function announceMic() {
    global.dispatchEvent(new global.CustomEvent('kiss-audio-mic'));
  }

  /**
   * Fill *select* with "System default", the devices of *kind* and,
   * when the choice is not one of them (unplugged, or not named to
   * the page yet), an entry that keeps it.
   */
  function fillSelect(select, kind, name, chosen) {
    const listed = devices.filter(
      d => d.kind === kind && d.deviceId && !ALIAS_IDS.includes(d.deviceId),
    );
    const entries = [['', 'System default']].concat(
      listed.map((d, i) => [d.deviceId, d.label || name + ' ' + (i + 1)]),
    );
    if (chosen && !listed.some(d => d.deviceId === chosen)) {
      entries.push([
        chosen,
        'Previously chosen ' + name.toLowerCase() + ' (not listed)',
      ]);
    }
    select.replaceChildren(
      ...entries.map(entry => new global.Option(entry[1], entry[0])),
    );
    select.value = chosen;
  }

  function renderDevices() {
    fillSelect(micSelect, 'audioinput', 'Microphone', mic);
    fillSelect(speakerSelect, 'audiooutput', 'Speaker', speaker);
    fillSelect(soundsSelect, 'audiooutput', 'Speaker', speaker);
    // A browser that identifies no device is waiting for the page to
    // be allowed the microphone.
    devicesBtn.hidden = !media || devices.some(d => d.deviceId);
    // "Sounds" lists speakers only: where the browser cannot play on
    // one of them there is nothing to have named.
    soundsDevicesBtn.hidden = devicesBtn.hidden || !routesSound;
  }

  function renderMute() {
    muteBtn.setAttribute('aria-pressed', muted ? 'true' : 'false');
    document.getElementById('cfg-sounds-muted').hidden = !muted;
  }

  /**
   * Mute or unmute the page.  A mute stops the clips that sound: the
   * browser tells their owners with a `pause`, as it does when it
   * pauses a clip itself.
   */
  function setMuted(next) {
    muted = next;
    renderMute();
    if (!muted) return;
    mutes++;
    started.forEach(player => player.pause());
    started.clear();
  }

  function refreshDevices() {
    const reading = ++readings;
    media.enumerateDevices().then(
      found => {
        if (reading !== readings) return;
        devices = found;
        renderDevices();
      },
      () => {},
    );
  }

  function showNote(text) {
    for (const el of [note, soundsNote]) {
      el.textContent = text;
      el.hidden = !text;
    }
  }

  /**
   * Ask for the microphone once, which is what makes a browser name
   * its devices, and list them.  The microphone is released at once.
   */
  function listDevices() {
    const request = ++requests;
    media.getUserMedia({audio: true}).then(
      stream => {
        stream.getTracks().forEach(track => track.stop());
        if (request !== requests) return;
        showNote('');
        refreshDevices();
      },
      err => {
        if (request !== requests) return;
        showNote(
          'The browser names no device while this page may not use the ' +
            'microphone: ' +
            (err.message || err.name),
        );
      },
    );
  }

  /**
   * The microphone the user chose.
   *
   * @returns {string} Its device id; '' for the browser's default one.
   */
  function micId() {
    return mic;
  }

  /**
   * The speaker the user chose.
   *
   * @returns {string} Its device id; '' for the browser's default one.
   */
  function speakerId() {
    return speaker;
  }

  /**
   * Choose the speaker the page's speech and sounds play on, for this
   * browser.  The next clip to start plays there, and both lists of
   * the Settings sheet show it.
   *
   * @param {string} id Its device id; '' for the browser's default one.
   */
  function setSpeaker(id) {
    speaker = id;
    store(SPEAKER_KEY, speaker);
    renderDevices();
  }

  /**
   * Whether the user muted the page's sounds and speech.
   *
   * @returns {boolean} True when nothing may sound.
   */
  function isMuted() {
    return muted;
  }

  /**
   * Whether a clip asked for at the count of mutes *asked* may not
   * sound any more: the page is muted, or was since.
   */
  function silenced(asked) {
    return muted || asked !== mutes;
  }

  /**
   * Start *player* now, unless the user muted the page while the clip
   * waited for its speaker: since *asked*, the count of mutes when the
   * clip was asked for.
   */
  function start(player, asked) {
    if (silenced(asked)) {
      return Promise.reject(
        new global.DOMException('Sounds and speech are muted', 'AbortError'),
      );
    }
    // The clips that are over (ended, stopped, failed) are forgotten.
    started.forEach(other => {
      if (other.paused || other.error) started.delete(other);
    });
    started.add(player);
    return player.play();
  }

  /**
   * The browser refused *player* the default speaker too.  A player
   * that names no speaker is on the default one, and starts there.
   * One that an earlier start left on another speaker must not sound
   * there: it fails as a player that cannot play its clip does, and
   * its owner fetches the clip on a fresh player, which is on the
   * default speaker (main.js receivePlayerFailed).
   */
  function refusedDefaultSpeaker(player) {
    if (!player.sinkId) return;
    throw new global.DOMException(
      'The player is on a speaker that is not the chosen one',
      'NotSupportedError',
    );
  }

  /**
   * Start *player* on the speaker the user chose: on the browser's
   * default one when they chose none, when the browser cannot route
   * sound (no `setSinkId`: the Android browsers) or when it refuses
   * the chosen one (unplugged, not permitted).  The speaker is set before
   * the clip starts, so nothing of it is heard on another one.  A mute
   * stops the clip, and one that comes while the clip waits for its
   * speaker keeps it from starting.
   *
   * @param {HTMLAudioElement} player The clip to start.
   * @returns {Promise|undefined} What `player.play()` returns; a
   *     promise rejected with an AbortError for a clip that a mute
   *     kept from starting, with a NotSupportedError for a player
   *     that the browser keeps on the speaker of an earlier start.
   */
  function play(player) {
    return route(player, mutes);
  }

  // play() for a clip asked for at the count of mutes *asked*.
  function route(player, asked) {
    if (typeof player.setSinkId !== 'function' || player.sinkId === speaker) {
      return start(player, asked);
    }
    // A refused speaker gives way to the default one, not to the one
    // an earlier start left the player on.  A speaker the user chose
    // while this one answered is where the clip goes instead.  A clip
    // muted meanwhile sounds on no speaker: it ends as a muted one
    // (start), not as one that its owner fetches again.
    const chosen = speaker;
    return player
      .setSinkId(chosen)
      .catch(() => player.setSinkId(''))
      .catch(() => silenced(asked) || refusedDefaultSpeaker(player))
      .then(() =>
        speaker === chosen ? start(player, asked) : route(player, asked),
      );
  }

  micSelect.addEventListener('change', () => {
    mic = micSelect.value;
    store(MIC_KEY, mic);
    announceMic();
  });
  speakerSelect.addEventListener('change', () =>
    setSpeaker(speakerSelect.value),
  );
  soundsSelect.addEventListener('change', () => setSpeaker(soundsSelect.value));
  muteBtn.addEventListener('click', () => {
    setMuted(!muted);
    store(MUTED_KEY, muted ? '1' : '0');
  });
  // Same-origin pages of the profile follow each other.  The event
  // waits its turn on this page, and what it carries can be older than
  // a choice made here since: the storage holds the latest.  With no
  // key, the other page cleared the storage: every choice is gone.
  // Only the choice the event tells of is read (another one that the
  // storage holds by then has an event of its own to come), and what
  // listens starts over (voice.js) for another microphone only, not
  // for the one it has.  An event of another storage (a frame that
  // cleared its session storage) tells of no choice: one the browser
  // had no room to keep is not undone by it.
  global.addEventListener('storage', event => {
    const area = choicesArea();
    if (!event || !area || event.storageArea !== area) return;
    const all = event.key === null;
    if (all || event.key === MIC_KEY) {
      const had = mic;
      mic = stored(MIC_KEY);
      renderDevices();
      if (mic !== had) announceMic();
    }
    if (all || event.key === SPEAKER_KEY) {
      speaker = stored(SPEAKER_KEY);
      renderDevices();
    }
    if (all || event.key === MUTED_KEY) setMuted(stored(MUTED_KEY) === '1');
  });

  if (!routesSound) {
    speakerSelect.disabled = true;
    speakerSelect.title =
      'This browser cannot play on a speaker of your choice: it uses the ' +
      "system's.";
    // "Sounds" says so where its list would be: a list that does
    // nothing is not offered.
    document.getElementById('cfg-sounds-device-field').hidden = true;
    document.getElementById('cfg-sounds-device-fixed').hidden = false;
  }
  renderDevices();
  renderMute();
  if (media) {
    refreshDevices();
    // The list is read again when a device comes or goes, and whenever
    // one of the two subpanels is unfolded: the page may have been
    // allowed the microphone since (the voice trigger, dictation).
    media.addEventListener('devicechange', refreshDevices);
    for (const id of ['voice-speech-toggle', 'sounds-toggle']) {
      document.getElementById(id).addEventListener('click', refreshDevices);
    }
    devicesBtn.addEventListener('click', listDevices);
    soundsDevicesBtn.addEventListener('click', listDevices);
  }

  global.KissAudio = {
    micId,
    muted: isMuted,
    play,
    speaker: speakerId,
    setSpeaker,
  };
})(window);
