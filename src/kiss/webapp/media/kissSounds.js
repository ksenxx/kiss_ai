// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// Every sound the page makes, the way a phone makes them: one when the
// user sends a message from the composer (`send`) and one when a task
// of a chat finishes or asks a question (`receive`).
// @@singularity:kinds-note@@
// Each kind has several sounds to choose from and a box that turns it
// off, and all of them have one volume, which is the page's own: it
// scales these clips and nothing else.  The Settings sheet's "Sounds"
// subpanel edits the choices (chat.html #cfg-sounds-volume and the
// #cfg-*-sound rows); they are kept per browser profile (localStorage)
// and same-origin pages follow each other through the `storage` event.
// The project of a chat may have a say of its own on the chat's
// sounds (whether one sounds, which, how loud: the "Sounds" of its
// panel, media/projects.js), which stands in for this browser's.
// main.js, and whoever else has something to sound, asks
// `window.KissSounds`.
//
// The clips are media/*.mp3 files, rendered by
// kiss.scripts.make_chat_sounds.  Their URLs ride in the page's voice
// config (window.__VOICE__), which the page sets after this script
// has run: it is read when a sound plays.  Every clip starts through
// media/audioPrefs.js (window.KissAudio), which silences it under
// "Mute sounds and speech" and puts it on the speaker the user chose;
// a page without that script is never muted and plays on the
// browser's default speaker.

(function (global) {
  'use strict';

  // What a browser stored for the one box there was for the two chat
  // sounds, named for the one sound there was at first.  This page no
  // longer writes it: a chat sound the user has made no choice for
  // follows it, so that a mute set then still holds.
  const OLD_KEY = 'kissVictorySound';
  // Where the volume is kept, as a percentage.
  const VOLUME_KEY = 'kissSoundsVolume';

  // The kinds of sound.  `key` is where the browser keeps whether the
  // kind sounds ('on' or 'off'; the sound chosen is under key +
  // 'Choice'), `oldKey` what stands in for it while the user has made
  // no choice, `box` the id of the kind's box in the Settings sheet
  // (the list of its sounds is box + '-choice', the button that plays
  // the one listed is box + '-preview'), and `sounds` what there is
  // to choose from, as [id, name]: the first is the sound of a
  // browser that has made no choice.  The clip of a sound is named
  // <kind>-<id>.
  const KINDS = {
    send: {
      key: 'kissSendSound',
      oldKey: OLD_KEY,
      box: 'cfg-send-sound',
      sounds: [
        ['classic', 'Classic'],
        ['pop', 'Pop'],
        ['drop', 'Drop'],
        ['tap', 'Tap'],
        ['step', 'Step'],
      ],
    },
    receive: {
      key: 'kissFinishSound',
      oldKey: OLD_KEY,
      box: 'cfg-finish-sound',
      sounds: [
        ['classic', 'Classic'],
        ['chime', 'Chime'],
        ['bell', 'Bell'],
        ['marimba', 'Marimba'],
        ['glass', 'Glass'],
      ],
    },
    // @@singularity:kinds-userchat@@
  };

  // The two clips there were before there was a choice have entries
  // of their own in the voice config; the others are in its
  // `soundUrls`, by clip name.
  const CLASSIC_URLS = {
    'send-classic': 'chatSendAudioUrl',
    'receive-classic': 'chatReceiveAudioUrl',
  };

  const volumeSlider = document.getElementById('cfg-sounds-volume');
  const volumeValue = document.getElementById('cfg-sounds-volume-value');

  // What this browser plays: for each kind whether it sounds (`on`)
  // and the sound chosen (`id`), and how loud, from 0 to 1.  Kept
  // here, not read from the storage at every sound, so that a page
  // that cannot use its storage still plays what its user chose.
  const chosen = {};
  let volume = 1;
  // @@singularity:ringing-set@@

  function stored(key) {
    try {
      return global.localStorage.getItem(key);
    } catch (_e) {
      return null;
    }
  }

  function store(key, value) {
    try {
      global.localStorage.setItem(key, value);
    } catch (_e) {}
  }

  /** Whether *id* is one of the sounds of *kind*. */
  function known(kind, id) {
    return KINDS[kind].sounds.some(sound => sound[0] === id);
  }

  /**
   * The sounds of a kind there are to choose from.
   *
   * @param {string} kind A kind of sound: a key of KINDS.
   * @returns {Array<Array<string>>} Each sound as [id, name]; the
   *     first is the one of a browser that has made no choice.
   */
  function sounds(kind) {
    return KINDS[kind].sounds;
  }

  /**
   * The sound this browser plays for a kind: the one its row of the
   * Settings sheet lists.
   *
   * @param {string} kind A kind of sound: a key of KINDS.
   * @returns {string} The sound's id.
   */
  function choice(kind) {
    return chosen[kind].id;
  }

  /**
   * How loud the sounds of this page are in this browser.
   *
   * @returns {number} From 0 to 1.
   */
  function level() {
    return volume;
  }

  /** Show in the "Sounds" subpanel what this browser plays. */
  function render() {
    const percent = String(Math.round(volume * 100));
    volumeSlider.value = percent;
    volumeValue.textContent = percent + '%';
    for (const kind of Object.keys(KINDS)) {
      const box = KINDS[kind].box;
      document.getElementById(box).checked = chosen[kind].on;
      document.getElementById(box + '-choice').value = chosen[kind].id;
    }
  }

  /** Whether *kind* sounds in this browser, as the storage has it. */
  function storedOn(kind) {
    const own = stored(KINDS[kind].key);
    const on =
      own === null && KINDS[kind].oldKey ? stored(KINDS[kind].oldKey) : own;
    return on !== 'off';
  }

  /**
   * The sound the storage has this browser play for *kind*.  A sound
   * stored by a page that knows more sounds than this one is no
   * choice here.
   */
  function storedChoice(kind) {
    const id = stored(KINDS[kind].key + 'Choice');
    return known(kind, id) ? id : KINDS[kind].sounds[0][0];
  }

  /** Read the volume from the storage: one that is no percentage is full. */
  function readVolume() {
    const text = stored(VOLUME_KEY);
    const percent = text ? Number(text) : NaN;
    volume = percent >= 0 && percent <= 100 ? percent / 100 : 1;
  }

  /** Show what this browser plays, and play it so where it sounds now. */
  function show() {
    render();
    // @@singularity:tune-rings-load@@
  }

  /** Read what this browser plays from its storage, and show it. */
  function load() {
    for (const kind of Object.keys(KINDS)) {
      chosen[kind] = {on: storedOn(kind), id: storedChoice(kind)};
    }
    readVolume();
    show();
  }

  /**
   * The page's `storage` listener: another page of the profile changed
   * *event*.key, or cleared the storage (no key): every choice is read
   * again.  Only a choice the key holds is read otherwise (whether a
   * kind sounds, or which sound it plays), so that a choice the
   * browser had no room to keep (a full storage) is not undone by a
   * change of another key; an event of another storage (a frame's
   * session storage) tells of no choice.  A choice read again is told
   * to the page (`kiss-sounds-change` on the window: main.js paints
   * the Projects page, which shows what a project inherits).
   */
  function follow(event) {
    let area = null;
    try {
      area = global.localStorage;
    } catch (_e) {}
    if (!area || event.storageArea !== area) return;
    if (event.key === null) {
      load();
    } else {
      let read = event.key === VOLUME_KEY;
      for (const kind of Object.keys(KINDS)) {
        const {key, oldKey} = KINDS[kind];
        // The older page's key holds a kind's box only while its own
        // key holds nothing.
        const held = event.key === oldKey && stored(key) === null;
        if (event.key === key || held) {
          chosen[kind].on = storedOn(kind);
          read = true;
        }
        if (event.key === key + 'Choice') {
          chosen[kind].id = storedChoice(kind);
          read = true;
        }
      }
      if (!read) return;
      if (event.key === VOLUME_KEY) readVolume();
      show();
    }
    global.dispatchEvent(new global.CustomEvent('kiss-sounds-change'));
  }

  // @@singularity:tune-rings@@

  /**
   * Choose the sound of a kind, for this browser.
   *
   * @param {string} kind A kind of sound: a key of KINDS.
   * @param {string} id One of the kind's sounds (its list offers no
   *     other).
   */
  function setChoice(kind, id) {
    chosen[kind].id = id;
    store(KINDS[kind].key + 'Choice', id);
    render();
  }

  /**
   * Whether a kind of sound is on in this browser: its box in the
   * Settings sheet.
   *
   * @param {string} kind A kind of sound: a key of KINDS.
   * @returns {boolean} True when it sounds.
   */
  function enabled(kind) {
    return chosen[kind].on;
  }

  /**
   * Turn a kind of sound on or off, for this browser.
   *
   * @param {string} kind A kind of sound: a key of KINDS.
   * @param {boolean} on True to sound it.
   */
  function setEnabled(kind, on) {
    chosen[kind].on = !!on;
    store(KINDS[kind].key, on ? 'on' : 'off');
    show();
  }

  /**
   * Set how loud the sounds of this page are, for this browser.  The
   * next sound to start takes it.
   *
   * @param {number} level From 0 to 1 (the slider's percent).
   */
  function setVolume(level) {
    volume = level;
    store(VOLUME_KEY, String(Math.round(volume * 100)));
    show();
  }

  /**
   * A player for the clip *name*, or null on a page that has no such
   * clip (no voice config, a daemon that does not know the sound) or
   * that cannot play one.
   */
  function newPlayer(name) {
    const voice = global.__VOICE__ || {};
    const url = CLASSIC_URLS[name]
      ? voice[CLASSIC_URLS[name]]
      : (voice.soundUrls || {})[name];
    if (!url || typeof global.Audio !== 'function') return null;
    return new global.Audio(url);
  }

  /** Whether the user muted the page's sounds and speech. */
  function muted() {
    return !!global.KissAudio && global.KissAudio.muted();
  }

  // What was said about the sound of a player beside this browser's
  // choices: the say of the chat's project (play's `ofProject`), or
  // the volume a sound is tried at (preview).
  const said = new WeakMap();

  /**
   * Start *player* on the speaker the user chose, at the volume said
   * for it (`said`), else at the one the user set for this browser.
   *
   * @param {HTMLAudioElement} player The clip to start.
   * @returns {Promise|undefined} What `player.play()` returns.
   */
  function start(player) {
    const own = said.get(player);
    player.volume = own && own.volume !== undefined ? own.volume : volume;
    return global.KissAudio ? global.KissAudio.play(player) : player.play();
  }

  /**
   * Start *player* and leave it at that.  A clip that does not play
   * (the autoplay policy refuses it on a page that has had no gesture,
   * it does not load, the page is muted meanwhile) is dropped: what
   * it is for (a message that is on its way) is there either way,
   * and a sound heard later would be about nothing.
   */
  function startOnce(player) {
    try {
      const played = start(player);
      if (played && typeof played.catch === 'function') played.catch(() => {});
    } catch (_e) {}
  }

  function unhook(player) {
    player.ontimeupdate = null;
    player.onended = null;
    player.onerror = null;
    player.onabort = null;
    player.onpause = null;
  }

  // Stop a player for good: handlers off, playback paused, source
  // dropped, so that neither a late resume nor a late `ended` is heard
  // of.
  function retire(player) {
    unhook(player);
    player.pause();
    player.src = '';
  }

  // The finishes and questions the browser would not sound: their
  // players, kept in order for the next user gesture.  The autoplay
  // policy refuses a `play()` on a page that has had no gesture yet (a
  // reload, a second device opened to watch), and the gesture that
  // would have allowed it is the one the user makes when they come
  // back -- so the clip sounds then, once per finish or question
  // missed, one after the other.
  let deferred = [];
  // The list a player waits in: `deferred`, or the `next` of the
  // player sounding ahead of it.  A player that fails while it waits is
  // replaced there, so the turn still comes to the ones after it.
  const waitingIn = new WeakMap();
  // The players that already are the second fetch of a clip.
  const retried = new WeakSet();

  // How long a clip in its turn may go without an outcome or a step of
  // its playback (`timeupdate` comes several times a second).
  const STALL_MS = 10000;

  /**
   * Start *player*, a "received" clip, then the deferred players
   * *next* in turn (each when the one before ends or fails).  A
   * refusal by the autoplay policy puts *player* and *next* back in
   * the deferred queue, in order, for the next gesture; any other
   * failure of *player* goes to playerFailed.
   *
   * @param {HTMLAudioElement} player The clip to sound now.
   * @param {Array<HTMLAudioElement>} next The ones to sound after it.
   */
  function startInTurn(player, next) {
    waitingIn.delete(player);
    // Muted since this one was queued (the sound's Settings box here,
    // or on another page of the profile): its turn sounds nothing, and
    // nothing more is heard from it.  The turn goes to the ones after
    // it, each on its own terms: a project's own "Chat finished" is
    // not that box, and the player it asked for sounds.  The mute of
    // the whole page silences that one too.
    if (muted() || (!chosen.receive.on && !said.get(player).on)) {
      unhook(player);
      soundNext(next);
      return;
    }
    next.forEach(waiting => waitingIn.set(waiting, next));
    // One outcome per start.  The clip ended, or was interrupted: the
    // user agent paused it (tab backgrounded, audio focus lost) and
    // `ended` never follows -- so `pause` passes the turn too, else
    // the ones after it would wait for ever.  The player is retired
    // first (handlers off, source dropped): a resume cannot play it
    // over the next clip, and a natural end, which fires `pause` just
    // before `ended`, passes the turn once.  A play() whose clip has
    // not loaded yet is still pending then, and the pause rejects it
    // (AbortError): that is the same outcome reported again, not a
    // failure of the retired player, which would fetch its emptied
    // source and pass the turn a second time.  A load that fails
    // reports twice too (the `error` event and the rejected play()).
    // A refusal by the autoplay policy is no outcome: the player waits
    // for the next gesture, which starts it afresh, and a load that
    // fails meanwhile is still heard (it is replaced where it waits).
    let settled = false;
    // A start nothing more is heard of (a speaker that never answers,
    // a clip whose bytes stop coming) would keep the ones after it
    // waiting for ever: STALL_MS without an outcome or a step of the
    // playback, and the turn passes as for a clip that ended.
    let stalled = null;
    const watch = () => {
      clearTimeout(stalled);
      stalled = setTimeout(over, STALL_MS);
    };
    // Runs once: retiring the player takes its handlers off.
    const over = () => {
      settled = true;
      clearTimeout(stalled);
      retire(player);
      soundNext(next);
    };
    const failed = err => {
      if (settled) return;
      clearTimeout(stalled);
      // Aborted: the user muted the page while the clip waited for its
      // speaker (audioPrefs.js).  Its turn is over, as for one muted
      // before its start; there is nothing to fetch again.
      if (err && err.name === 'AbortError') {
        over();
        return;
      }
      if (err && err.name === 'NotAllowedError') {
        defer(player, next);
        return;
      }
      settled = true;
      playerFailed(player, next);
    };
    player.onended = over;
    player.onpause = over;
    player.onabort = over;
    player.onerror = () => failed(null);
    player.ontimeupdate = watch;
    watch();
    try {
      const played = start(player);
      if (played && typeof played.catch === 'function') played.catch(failed);
    } catch (_e) {
      // An engine whose play() throws sounds nothing: that was its turn.
      clearTimeout(stalled);
      unhook(player);
      soundNext(next);
    }
  }

  function defer(player, next) {
    deferred.push(player, ...next);
    waitingIn.set(player, deferred);
    next.forEach(waiting => waitingIn.set(waiting, deferred));
  }

  /**
   * *player*'s clip did not load or play (Chromium drops every request
   * in flight when an interface of the host appears or goes away, as
   * when a container starts beside the daemon), or the browser keeps
   * *player* on the speaker of an earlier start, where it must not
   * sound (audioPrefs.js refusedDefaultSpeaker): the clip is fetched
   * once more on a fresh player, which takes *player*'s place -- in
   * the list *player* waits in (the deferred queue, or the `next` of
   * the player sounding ahead of it) when its turn is still to come,
   * else sounding now, ahead of *next*.  A player that is that second
   * fetch is dropped instead, and the turn goes on without it.
   *
   * @param {HTMLAudioElement} player The player that failed.
   * @param {Array<HTMLAudioElement>} next The ones to sound after it.
   */
  function playerFailed(player, next) {
    // Dealt with: nothing more is heard from it (a waiting player's
    // `onerror` included).
    unhook(player);
    let fresh = null;
    if (!retried.has(player)) {
      fresh = new global.Audio(player.src);
      retried.add(fresh);
      // The second fetch sounds for the same finish, as its project said.
      said.set(fresh, said.get(player));
    }
    const list = waitingIn.get(player);
    const at = list ? list.indexOf(player) : -1;
    if (at >= 0) {
      if (fresh) {
        list[at] = fresh;
        waitingIn.set(fresh, list);
        // A failure while it waits, which nothing else would hear,
        // takes it out of the list (its turn re-sets the handler).
        fresh.onerror = () => playerFailed(fresh, []);
      } else {
        list.splice(at, 1);
      }
      waitingIn.delete(player);
    } else if (fresh) {
      startInTurn(fresh, next);
    } else {
      soundNext(next);
    }
  }

  function soundNext(players) {
    const player = players.shift();
    if (player) startInTurn(player, players);
  }

  function soundDeferred() {
    const players = deferred;
    deferred = [];
    soundNext(players);
  }

  /**
   * Play the user's sound for a kind, once, unless the page has no
   * such clip or the sound is off: never while the user has muted the
   * page; else the project of the chat decides when it has a say on
   * that sound, else the kind's box in this browser.  The sound and
   * its volume are the project's too where it names them.  A "received"
   * clip that the autoplay policy refuses is kept for the next gesture
   * (`deferred`), and one whose download or decoding fails is fetched
   * once more on a fresh player (playerFailed): the finish or the
   * question it is for is still there to be heard of.  Any other clip
   * that does not play is dropped (startOnce).
   *
   * @param {string} kind 'send', 'receive' or another kind whose
   *     sound is heard once.
   * @param {{on: (boolean|undefined), id: (string|undefined),
   *     volume: (number|undefined)}} [ofProject] What the project of
   *     the chat says about that sound, each where it has a say: `on`
   *     true plays it though the box of this browser is clear, false
   *     keeps it silent; `id` is the sound to play, one of the kind's
   *     (any other is no say); `volume`, from 0 to 1, is how loud.
   */
  function play(kind, ofProject = {}) {
    if (muted()) return;
    if (!(ofProject.on === undefined ? chosen[kind].on : ofProject.on)) return;
    const id = known(kind, ofProject.id) ? ofProject.id : chosen[kind].id;
    const player = newPlayer(kind + '-' + id);
    if (!player) return;
    said.set(player, ofProject);
    if (kind !== 'receive') startOnce(player);
    else startInTurn(player, []);
  }

  // The player of the last preview.  The next one stops it, so that
  // two sounds tried one after the other are not heard on top of each
  // other.
  let previewing = null;

  /**
   * Play a sound of a kind once, whether or not the kind is on: what
   * the buttons of the "Sounds" subpanel do, and those of a project's
   * panel.  A muted page stays silent.
   *
   * @param {string} kind A kind of sound: a key of KINDS (a sound
   *     that is played in a loop is heard for one turn of it).
   * @param {string} id The sound, one of the kind's.
   * @param {number} [loudness] How loud, from 0 to 1, when that is
   *     not the volume of this browser: a project's own.
   */
  function preview(kind, id, loudness) {
    if (previewing) retire(previewing);
    previewing = newPlayer(kind + '-' + id);
    if (!previewing) return;
    if (loudness !== undefined) said.set(previewing, {volume: loudness});
    startOnce(previewing);
  }

  // @@singularity:ring@@

  for (const kind of Object.keys(KINDS)) {
    const box = document.getElementById(KINDS[kind].box);
    const list = document.getElementById(KINDS[kind].box + '-choice');
    list.replaceChildren(
      ...KINDS[kind].sounds.map(sound => new global.Option(sound[1], sound[0])),
    );
    // A choice holds at once: the sheet has nothing to save for it.
    box.addEventListener('change', () => setEnabled(kind, box.checked));
    list.addEventListener('change', () => setChoice(kind, list.value));
    document
      .getElementById(KINDS[kind].box + '-preview')
      .addEventListener('click', () => preview(kind, list.value));
  }
  volumeSlider.addEventListener('input', () =>
    setVolume(volumeSlider.value / 100),
  );
  document
    .getElementById('cfg-sounds-test')
    .addEventListener('click', () => preview('receive', chosen.receive.id));
  global.addEventListener('storage', follow);
  document.addEventListener('pointerdown', soundDeferred, true);
  document.addEventListener('keydown', soundDeferred, true);
  load();

  global.KissSounds = {
    play,
    preview,
    // @@singularity:ring-export@@
    sounds,
    choice,
    enabled,
    level,
  };
})(window);
