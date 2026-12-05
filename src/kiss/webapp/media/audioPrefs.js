// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// The user's audio choices, kept per browser profile (localStorage,
// like the other voice settings): the microphone the voice trigger and
// dictation listen on, the speaker the page's speech and sounds play
// on, and a mute of all of them.  The Settings sheet's "Voice and
// Speech" subpanel edits them (chat.html #cfg-audio-*).  main.js and
// voice.js ask `window.KissAudio` before they open the microphone or
// start a clip, and start every clip through its `play`, which is
// what lets a mute stop the ones that sound.  voice.js hears of
// another microphone through the window event `kiss-audio-mic`, which
// also fires when another page of the profile chose it (its `storage`
// event).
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

  // The choices: device ids ('' is the browser's default device).
  let mic = stored(MIC_KEY);
  let speaker = stored(SPEAKER_KEY);
  let muted = stored(MUTED_KEY) === '1';
  // What the browser listed last.
  let devices = [];
  // The clips play() started, less the ones seen to be over.
  const started = new Set();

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
    // A browser that identifies no device is waiting for the page to
    // be allowed the microphone.
    devicesBtn.hidden = !media || devices.some(d => d.deviceId);
  }

  function renderMute() {
    muteBtn.setAttribute('aria-pressed', muted ? 'true' : 'false');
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
    started.forEach(player => player.pause());
    started.clear();
  }

  function refreshDevices() {
    media.enumerateDevices().then(
      found => {
        devices = found;
        renderDevices();
      },
      () => {},
    );
  }

  function showNote(text) {
    note.textContent = text;
    note.hidden = !text;
  }

  /**
   * Ask for the microphone once, which is what makes a browser name
   * its devices, and list them.  The microphone is released at once.
   */
  function listDevices() {
    media.getUserMedia({audio: true}).then(
      stream => {
        stream.getTracks().forEach(track => track.stop());
        showNote('');
        refreshDevices();
      },
      err =>
        showNote(
          'The browser names no device while this page may not use the ' +
            'microphone: ' +
            (err.message || err.name),
        ),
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
   * Whether the user muted the page's sounds and speech.
   *
   * @returns {boolean} True when nothing may sound.
   */
  function isMuted() {
    return muted;
  }

  /**
   * Start *player* now, unless the user muted the page while the clip
   * waited for its speaker.
   */
  function start(player) {
    if (muted) {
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
    if (typeof player.setSinkId !== 'function' || player.sinkId === speaker) {
      return start(player);
    }
    // A refused speaker gives way to the default one, not to the one
    // an earlier start left the player on.
    return player
      .setSinkId(speaker)
      .catch(() => player.setSinkId(''))
      .catch(() => refusedDefaultSpeaker(player))
      .then(() => start(player));
  }

  micSelect.addEventListener('change', () => {
    mic = micSelect.value;
    store(MIC_KEY, mic);
    announceMic();
  });
  speakerSelect.addEventListener('change', () => {
    speaker = speakerSelect.value;
    store(SPEAKER_KEY, speaker);
  });
  muteBtn.addEventListener('click', () => {
    setMuted(!muted);
    store(MUTED_KEY, muted ? '1' : '0');
  });
  // Same-origin pages of the profile follow each other.
  global.addEventListener('storage', event => {
    if (!event) return;
    if (event.key === MIC_KEY) {
      mic = event.newValue || '';
      renderDevices();
      announceMic();
    } else if (event.key === SPEAKER_KEY) {
      speaker = event.newValue || '';
      renderDevices();
    } else if (event.key === MUTED_KEY) {
      setMuted(event.newValue === '1');
    }
  });

  if (!('setSinkId' in global.HTMLMediaElement.prototype)) {
    speakerSelect.disabled = true;
    speakerSelect.title =
      'This browser cannot play on a speaker of your choice: it uses the ' +
      "system's.";
  }
  renderDevices();
  renderMute();
  if (media) {
    refreshDevices();
    // The list is read again when a device comes or goes, and whenever
    // the subpanel is unfolded: the page may have been allowed the
    // microphone since (the voice trigger, dictation).
    media.addEventListener('devicechange', refreshDevices);
    document
      .getElementById('voice-speech-toggle')
      .addEventListener('click', refreshDevices);
    devicesBtn.addEventListener('click', listDevices);
  }

  global.KissAudio = {micId, muted: isMuted, play};
})(window);
