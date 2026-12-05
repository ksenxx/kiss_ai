// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// The chat sounds, the two a phone makes for a text message (their
// URLs are the ones the daemon puts in window.__VOICE__).  The page
// plays media/chat-receive.mp3 (chatReceiveAudioUrl) once when a task
// of its own finishes -- a live `task_done` for a tab it shows, the
// visible one or a background one, local or relayed from a registered
// machine -- or asks a question (a new `askUser`), and stays quiet for
// a sub-agent child's end, for an error or a stop, for a replayed
// transcript, for a tab it does not have and for a question sent
// again.  It plays media/chat-send.mp3 (chatSendAudioUrl) once for
// each message the composer sends: a task, a message for a running
// task, an /ask, an answer.  The Settings checkbox mutes both
// (localStorage `kissVictorySound`, the name of the one sound there
// was at first), and a project's own "Play chat send/receive sounds"
// overrides that checkbox for the chats of the project.  The Settings
// sheet's "Mute sounds and speech" button silences them all, a
// project's included, and its "Speaker" is where they play
// (media/audioPrefs.js; speech and the ack are in audioPrefs.test.js).
//
// The real chat.html + panelCopy.js + api.js + main.js run in jsdom;
// `Audio` is the recording stub of speech_helpers (jsdom's own play()
// is unimplemented).

'use strict';

const assert = require('assert');
const harness = require('./simplify2_harness');
const {makeRunner} = require('./ui_antipattern_harness');
const {installAudio, installRoutedAudio} = require('./speech_helpers');
const {spawnSubagent} = require('./subagent_tab_helpers');

const {send, readyTabId, stubRaf, ofType, plain, flushMicrotasks: settle} = harness;
// Every page a test builds; the runner closes them when the test has ended.
const openWindows = [];
const {test, report} = makeRunner({windows: openWindows});

const URL = '/media/chat-receive.mp3?v=abc123';
const SEND_URL = '/media/chat-send.mp3?v=abc123';
const KEY = 'kissVictorySound';

/**
 * A chat page with the chat clips configured and the Audio stub
 * installed, a task running in its tab unless `running: false`.
 * `voice: false` leaves __VOICE__ unset, `audio: false` removes the
 * Audio constructor, `playResult` is what the stub's play() returns,
 * `url: null` opens the page on an opaque origin whose localStorage
 * throws, `state` is the session state an earlier page persisted.
 * `audioPrefs` runs audioPrefs.js too, the script of the Settings
 * sheet's "Voice and Speech"; `speaker` (which implies it) is the
 * speaker an earlier visit chose there, and makes `played` the routed
 * players of speech_helpers, which log the speaker they are sent to;
 * `route` is what the browser answers when one is sent to a speaker.
 */
function makePage(opts) {
  const {voice = true, audio = true, playResult, url, stored, state, running = true} =
    opts || {};
  const {audioPrefs = false, speaker, route} = opts || {};
  let played = [];
  const {win, posted, getState} = harness.makePage({
    bodyClass: 'remote-chat',
    url,
    initialState: state,
    extraScripts: audioPrefs || speaker ? ['audioPrefs.js'] : [],
    // Names the main.js instance for the coverage gate.
    sourceUrl: 'chatsound-main.js',
    beforeScripts: w => {
      stubRaf(w);
      if (voice) w.__VOICE__ = {chatReceiveAudioUrl: URL, chatSendAudioUrl: SEND_URL};
      if (speaker) {
        w.localStorage.setItem('kissAudioSpeaker', speaker);
        played = installRoutedAudio(w, route, playResult);
      } else if (audio) played = installAudio(w, playResult);
      else w.Audio = undefined;
      if (stored !== undefined) w.localStorage.setItem(KEY, stored);
    },
  });
  openWindows.push(win);
  const tabId = readyTabId(posted);
  if (running) send(win, {type: 'status', running: true, tabId, taskId: 'task-1'});
  return {win, posted, played, tabId, getState};
}

function playedOnce(played, what) {
  assert.strictEqual(played.length, 1, what + ': ' + JSON.stringify(played));
  assert.strictEqual(played[0].src, URL, what + ': src');
  assert.strictEqual(played[0].playCalls, 1, what + ': play() calls');
}

test('task_done of the visible tab plays the clip once', () => {
  const {win, played, tabId} = makePage();
  send(win, {type: 'task_done', success: true, tabId});
  playedOnce(played, 'visible tab');
});

test('task_done without a tab id (the visible tab) plays', () => {
  const {win, played} = makePage();
  send(win, {type: 'task_done'});
  playedOnce(played, 'no tabId');
});

test('a failed finish (success false) is still a finish: it plays', () => {
  const {win, played, tabId} = makePage();
  send(win, {type: 'task_done', success: false, tabId});
  playedOnce(played, 'success false');
});

test('task_done of a BACKGROUND tab of this page plays', () => {
  const {win, posted, played, tabId} = makePage();
  win._testApi.createNewTab();
  const newChat = posted.filter(m => m.type === 'newChat').pop();
  assert.ok(newChat && newChat.tabId !== tabId, 'a second tab opened');
  send(win, {type: 'task_done', success: true, tabId});
  playedOnce(played, 'background tab');
});

test('a sub-agent child\'s own task_done is silent; the parent\'s plays', () => {
  const page = makePage();
  const {win, played, tabId} = page;
  const subTabId = spawnSubagent(page, tabId, 'child-task', 'sub 1', 0);
  send(win, {type: 'status', running: true, tabId: subTabId, taskId: 'child-task'});
  send(win, {type: 'task_done', success: true, tabId: subTabId});
  assert.strictEqual(played.length, 0, 'child: ' + JSON.stringify(played));
  // The user's task has not finished: its tab is still running.
  const parent = win._testApi.openTabs().find(t => t.id === tabId);
  assert.strictEqual(parent.isRunning, true, 'the parent still runs');
  send(win, {type: 'task_done', success: true, tabId});
  playedOnce(played, 'parent after child');
});

test('task_error, task_stopped and task_interrupted are silent', () => {
  const {win, played, tabId} = makePage();
  send(win, {type: 'task_error', tabId});
  send(win, {type: 'task_stopped', tabId});
  send(win, {type: 'task_interrupted', tabId});
  assert.strictEqual(played.length, 0, JSON.stringify(played));
});

test('a replayed transcript ending in task_done is silent', () => {
  const {win, played, tabId} = makePage();
  send(win, {
    type: 'task_events',
    tabId,
    chat_id: 'chat-1',
    task_id: '42',
    task: 'an old task',
    events: [
      {type: 'prompt', text: 'an old task'},
      {type: 'system_output', text: 'hello\n'},
      {type: 'result', text: 'done', success: true},
      {type: 'task_done', success: true},
    ],
  });
  assert.strictEqual(played.length, 0, JSON.stringify(played));
});

test('a tab this page does not show (closed by the user) still plays; an unknown sub-agent tab does not', () => {
  const {win, played} = makePage();
  // Closing a chat tab does not stop its task: its finish is one the
  // user is not looking at, the one worth hearing.
  send(win, {type: 'task_done', success: true, tabId: 'tab-closed-earlier'});
  playedOnce(played, 'closed tab');
  // A sub-agent tab of a closed parent is known by the daemon's id
  // convention <parent>__sub_<task>.
  send(win, {type: 'task_done', success: true, tabId: 'tab-closed-earlier__sub_42'});
  assert.strictEqual(played.length, 1, 'sub-agent id: ' + JSON.stringify(played));
  // A run_agent dispatch runs under a synthetic `api-…` tab no page
  // shows; the daemon marks its end `subagent: true`.
  send(win, {type: 'task_done', success: true, tabId: 'api-0f3a', subagent: true});
  assert.strictEqual(played.length, 1, 'dispatched sub-agent: ' + JSON.stringify(played));
  // A run the cron scheduler launched ends marked `cron: true`.
  send(win, {type: 'task_done', success: true, tabId: 'tab-of-a-cron-job', cron: true});
  assert.strictEqual(played.length, 1, 'cron run: ' + JSON.stringify(played));
});

test('the copy of a task end sent to a tab viewing the task ends that tab in silence', () => {
  const {win, played, tabId} = makePage();
  const viewing = () => win._testApi.openTabs().find(t => t.id === tabId);
  // The task was launched in a tab closed since: its end reaches every
  // page and sounds.  This page shows the task in another tab, which
  // the daemon sends a copy of the end, marked `viewer`.
  send(win, {type: 'task_done', success: true, tabId: 'tab-that-launched-it'});
  playedOnce(played, 'the end of the task');
  assert.strictEqual(viewing().isRunning, true, 'the viewing tab is not told yet');
  send(win, {type: 'task_done', success: true, tabId, viewer: true});
  playedOnce(played, 'BUG - a second clip for one task end');
  assert.strictEqual(viewing().isRunning, false, 'BUG - the copy does not end the viewing tab');
});

test('the Settings checkbox mutes and unmutes, and persists', () => {
  const {win, played, tabId} = makePage({stored: 'off'});
  const box = win.document.getElementById('cfg-chat-sounds');
  assert.ok(box, 'chat.html has the checkbox');
  assert.strictEqual(box.checked, false, 'a stored "off" unchecks the box');
  send(win, {type: 'task_done', success: true, tabId});
  assert.strictEqual(played.length, 0, 'muted: ' + JSON.stringify(played));

  box.checked = true;
  box.dispatchEvent(new win.Event('change', {bubbles: true}));
  assert.strictEqual(win.localStorage.getItem(KEY), 'on');
  send(win, {type: 'status', running: true, tabId, taskId: 'task-2'});
  send(win, {type: 'task_done', success: true, tabId});
  playedOnce(played, 'unmuted');

  box.checked = false;
  box.dispatchEvent(new win.Event('change', {bubbles: true}));
  assert.strictEqual(win.localStorage.getItem(KEY), 'off');
});

test('the checkbox starts checked by default and follows other pages', () => {
  const {win} = makePage();
  const box = win.document.getElementById('cfg-chat-sounds');
  assert.strictEqual(box.checked, true, 'default on');
  // Another same-origin page unchecked its box.
  win.localStorage.setItem(KEY, 'off');
  win.dispatchEvent(new win.StorageEvent('storage', {key: KEY, newValue: 'off'}));
  assert.strictEqual(box.checked, false, 'follows the storage event');
  win.dispatchEvent(new win.StorageEvent('storage', {key: 'other', newValue: 'x'}));
  assert.strictEqual(box.checked, false, 'ignores other keys');
});

test('an opaque origin (localStorage throws) plays and keeps the box usable', () => {
  const {win, played, tabId} = makePage({url: null});
  assert.throws(() => win.localStorage.getItem(KEY), 'the fixture origin has no storage');
  const box = win.document.getElementById('cfg-chat-sounds');
  assert.strictEqual(box.checked, true, 'default on without storage');
  box.checked = false;
  box.dispatchEvent(new win.Event('change', {bubbles: true}));
  send(win, {type: 'task_done', success: true, tabId});
  playedOnce(played, 'no storage');
});

test('no Audio constructor, or no clip configured: nothing to play, no error', () => {
  const noAudio = makePage({audio: false});
  const errors = [];
  noAudio.win.addEventListener('error', e => {
    errors.push(String(e.error));
    e.preventDefault();
  });
  send(noAudio.win, {type: 'task_done', success: true, tabId: noAudio.tabId});
  assert.deepStrictEqual(errors, [], 'no Audio constructor: no error');
  const noVoice = makePage({voice: false});
  send(noVoice.win, {type: 'task_done', success: true, tabId: noVoice.tabId});
  assert.strictEqual(noVoice.played.length, 0, JSON.stringify(noVoice.played));
});

function domError(name) {
  const err = new Error(name);
  err.name = name;
  return err;
}

function gesture(win, type) {
  win.document.dispatchEvent(new win.Event(type, {bubbles: true}));
}

const last = test('every play() the autoplay policy refuses sounds at the next gesture, in turn', async () => {
  const rejections = [];
  const onRejection = e => rejections.push(e);
  process.on('unhandledRejection', onRejection);
  try {
    // Refused until the page has had a gesture, then allowed; `broken`
    // is a player whose clip the browser cannot play.
    let allowed = false;
    let broken = null;
    const page = makePage({
      playResult: player => {
        if (player === broken) return Promise.reject(domError('NotSupportedError'));
        return allowed ? Promise.resolve() : Promise.reject(domError('NotAllowedError'));
      },
    });
    const {win, played, tabId} = page;
    send(win, {type: 'task_done', success: true, tabId});
    send(win, {type: 'status', running: true, tabId, taskId: 'task-2'});
    send(win, {type: 'task_done', success: true, tabId});
    await settle();
    assert.strictEqual(played.length, 2, JSON.stringify(played));
    assert.deepStrictEqual(played.map(p => p.playCalls), [1, 1]);
    allowed = true;
    gesture(win, 'pointerdown');
    await settle();
    // The first refused finish sounds; the second waits for it to end.
    assert.deepStrictEqual(played.map(p => p.playCalls), [2, 1], 'first replay');
    played[0].fire('ended');
    await settle();
    assert.deepStrictEqual(played.map(p => p.playCalls), [2, 2], 'second in turn');
    gesture(win, 'keydown');
    gesture(win, 'pointerdown');
    await settle();
    assert.deepStrictEqual(played.map(p => p.playCalls), [2, 2], 'nothing left');
    // A refusal at the gesture too (still no activation) keeps it for the next one.
    allowed = false;
    send(win, {type: 'status', running: true, tabId, taskId: 'task-3'});
    send(win, {type: 'task_done', success: true, tabId});
    await settle();
    gesture(win, 'keydown');
    await settle();
    allowed = true;
    gesture(win, 'keydown');
    await settle();
    assert.deepStrictEqual(played.map(p => p.playCalls), [2, 2, 3], 'kept until allowed');
    // A queued player whose clip fails to load (an error) is fetched
    // once more on a fresh player for the same clip, which the next
    // one waits for; a second failure gives up and the next follows.
    allowed = false;
    send(win, {type: 'status', running: true, tabId, taskId: 'task-4'});
    send(win, {type: 'task_done', success: true, tabId});
    send(win, {type: 'status', running: true, tabId, taskId: 'task-5'});
    send(win, {type: 'task_done', success: true, tabId});
    await settle();
    allowed = true;
    gesture(win, 'pointerdown');
    await settle();
    assert.deepStrictEqual(played.map(p => p.playCalls), [2, 2, 3, 2, 1], 'fourth plays');
    played[3].fire('error');
    await settle();
    assert.strictEqual(played.length, 6, 'the failed clip is fetched again');
    assert.strictEqual(played[5].src, URL, 'retry: same clip');
    assert.deepStrictEqual(
      played.map(p => p.playCalls), [2, 2, 3, 2, 1, 1], 'retry plays, fifth waits',
    );
    played[5].fire('error');
    await settle();
    assert.strictEqual(played.length, 6, 'a second failure is not retried');
    assert.deepStrictEqual(played.map(p => p.playCalls), [2, 2, 3, 2, 2, 1], 'fifth follows');
    // A retry that plays to its end is that finish's one clip.
    send(win, {type: 'status', running: true, tabId, taskId: 'task-6'});
    send(win, {type: 'task_done', success: true, tabId});
    send(win, {type: 'status', running: true, tabId, taskId: 'task-7'});
    send(win, {type: 'task_done', success: true, tabId});
    await settle();
    assert.strictEqual(played.length, 8, 'sixth and seventh');
    assert.deepStrictEqual(played.slice(6).map(p => p.playCalls), [1, 1], 'both played at once');
    played[6].fire('error');
    await settle();
    assert.strictEqual(played.length, 9, 'the sixth is retried');
    // A failed load reports twice (the error event and the rejected
    // play()): the second report changes nothing.
    played[6].fire('error');
    await settle();
    assert.strictEqual(played.length, 9, 'one retry per failure');
    played[8].fire('ended');
    await settle();
    assert.deepStrictEqual(played.slice(6).map(p => p.playCalls), [1, 1, 1], 'nothing queued');

    // A refused player whose clip then fails to load is replaced in the
    // deferred queue, in its place, by the second fetch, which the
    // gesture starts; one that cannot play then (a rejection other than
    // the policy's) is dropped and the finish after it sounds.
    allowed = false;
    send(win, {type: 'status', running: true, tabId, taskId: 'task-8'});
    send(win, {type: 'task_done', success: true, tabId});
    await settle();
    played[9].fire('error');
    await settle();
    assert.strictEqual(played.length, 11, 'the refused player is fetched again');
    assert.strictEqual(played[10].playCalls, 0, 'the second fetch waits for the gesture');
    send(win, {type: 'status', running: true, tabId, taskId: 'task-9'});
    send(win, {type: 'task_done', success: true, tabId});
    await settle();
    allowed = true;
    broken = played[10];
    gesture(win, 'pointerdown');
    await settle();
    assert.strictEqual(played.length, 12, 'a second fetch that fails is not fetched again');
    assert.deepStrictEqual(played.slice(9).map(p => p.playCalls), [1, 1, 2], 'ninth in turn');
    // A second fetch that is refused by the policy and then fails to
    // load leaves the queue without a player for that finish.
    allowed = false;
    broken = null;
    send(win, {type: 'status', running: true, tabId, taskId: 'task-10'});
    send(win, {type: 'task_done', success: true, tabId});
    await settle();
    played[12].fire('error');
    gesture(win, 'keydown');
    await settle();
    assert.strictEqual(played.length, 14, 'second fetch, refused');
    assert.strictEqual(played[13].playCalls, 1, 'refused at the gesture');
    played[13].fire('error');
    allowed = true;
    gesture(win, 'keydown');
    await settle();
    assert.strictEqual(played.length, 14, 'dropped: nothing fetched again');
    assert.deepStrictEqual(played.slice(12).map(p => p.playCalls), [1, 1], 'nothing to sound');
    // One waiting its turn behind the player the gesture started (the
    // deferred queue drained into that player's `next`) whose clip
    // fails to load meanwhile is replaced there too, so the second
    // fetch sounds in its turn and the one after it still follows.
    allowed = false;
    for (const task of ['task-11', 'task-12', 'task-13']) {
      send(win, {type: 'status', running: true, tabId, taskId: task});
      send(win, {type: 'task_done', success: true, tabId});
    }
    await settle();
    allowed = true;
    gesture(win, 'pointerdown');
    await settle();
    assert.deepStrictEqual(played.slice(14).map(p => p.playCalls), [2, 1, 1], 'first of three');
    played[15].fire('error');
    await settle();
    assert.strictEqual(played.length, 18, 'the waiting one is fetched again');
    assert.strictEqual(played[17].playCalls, 0, 'and waits its turn');
    played[14].fire('ended');
    await settle();
    assert.deepStrictEqual(
      played.slice(14).map(p => p.playCalls), [2, 1, 1, 1], 'the second fetch in its turn',
    );
    played[17].fire('ended');
    await settle();
    assert.deepStrictEqual(played.slice(14).map(p => p.playCalls), [2, 1, 2, 1], 'the third follows');
    // A second fetch that fails while it waits its turn is taken out of
    // the list, and the one after it follows when its turn comes.
    allowed = false;
    for (const task of ['task-14', 'task-15', 'task-16']) {
      send(win, {type: 'status', running: true, tabId, taskId: task});
      send(win, {type: 'task_done', success: true, tabId});
    }
    await settle();
    allowed = true;
    gesture(win, 'pointerdown');
    await settle();
    played[19].fire('error');
    await settle();
    assert.strictEqual(played.length, 22, 'the waiting one is fetched again');
    played[21].fire('error');
    await settle();
    assert.strictEqual(played.length, 22, 'a second fetch that fails is dropped');
    played[18].fire('ended');
    await settle();
    assert.deepStrictEqual(played.slice(18).map(p => p.playCalls), [2, 1, 2, 0], 'the third follows');

    // A clip the browser cannot play at all (play() rejects with another
    // error, no load error) is fetched once more, then dropped.
    const unplayable = makePage({
      playResult: () => Promise.reject(domError('NotSupportedError')),
    });
    send(unplayable.win, {type: 'task_done', success: true, tabId: unplayable.tabId});
    await settle();
    gesture(unplayable.win, 'pointerdown');
    await settle();
    assert.deepStrictEqual(
      unplayable.played.map(p => [p.src, p.playCalls]), [[URL, 1], [URL, 1]], 'unplayable clip',
    );
    // A play() that returns nothing (an old engine) is fine too.
    const bare = makePage({playResult: () => null});
    send(bare.win, {type: 'task_done', success: true, tabId: bare.tabId});
    playedOnce(bare.played, 'bare play');
    // And one that throws.
    const throwing = makePage({
      playResult: () => {
        throw new Error('boom');
      },
    });
    send(throwing.win, {type: 'task_done', success: true, tabId: throwing.tabId});
    gesture(throwing.win, 'pointerdown');
    playedOnce(throwing.played, 'throwing play');
    await settle();
    assert.deepStrictEqual(rejections, [], 'no unhandled rejection');
  } finally {
    process.off('unhandledRejection', onRejection);
  }
});

// A27_fable-4: a finish refused by the autoplay policy waits for the
// next gesture, but the user may mute the clip meanwhile (the box
// here, or on another same-origin page): the deferred queue sounds
// nothing then, and is dropped with the ones queued after it, so an
// old finish never plays against the current setting.
const mutedLate = test('a deferred clip muted before the gesture stays silent', async () => {
  await last;
  let allowed = false;
  const page = makePage({
    playResult: () =>
      allowed ? Promise.resolve() : Promise.reject(domError('NotAllowedError')),
  });
  const {win, played, tabId} = page;
  send(win, {type: 'task_done', success: true, tabId});
  send(win, {type: 'status', running: true, tabId, taskId: 'task-2'});
  send(win, {type: 'task_done', success: true, tabId});
  await settle();
  assert.deepStrictEqual(played.map(p => p.playCalls), [1, 1], 'both refused');
  // Muted on another page of this browser profile.
  win.localStorage.setItem(KEY, 'off');
  win.dispatchEvent(new win.StorageEvent('storage', {key: KEY, newValue: 'off'}));
  assert.strictEqual(win.document.getElementById('cfg-chat-sounds').checked, false);
  allowed = true;
  gesture(win, 'pointerdown');
  await settle();
  assert.deepStrictEqual(
    played.map(p => p.playCalls),
    [1, 1],
    'BUG - the gesture sounded a clip the user had muted',
  );
  // Unmuted again: the old finishes are gone, a new one plays.
  win.localStorage.setItem(KEY, 'on');
  gesture(win, 'pointerdown');
  await settle();
  assert.deepStrictEqual(played.map(p => p.playCalls), [1, 1], 'dropped for good');
  send(win, {type: 'status', running: true, tabId, taskId: 'task-3'});
  send(win, {type: 'task_done', success: true, tabId});
  await settle();
  assert.deepStrictEqual(played.map(p => p.playCalls), [1, 1, 1], 'a new finish plays');
  // Muted while a sequence sounds: the ones queued after it stay silent.
  win.localStorage.setItem(KEY, 'off');
  send(win, {type: 'status', running: true, tabId, taskId: 'task-4'});
  send(win, {type: 'task_done', success: true, tabId});
  await settle();
  assert.strictEqual(played.length, 3, 'a muted finish queues nothing');
  win.localStorage.setItem(KEY, 'on');
  allowed = false;
  send(win, {type: 'status', running: true, tabId, taskId: 'task-5'});
  send(win, {type: 'task_done', success: true, tabId});
  send(win, {type: 'status', running: true, tabId, taskId: 'task-6'});
  send(win, {type: 'task_done', success: true, tabId});
  await settle();
  allowed = true;
  gesture(win, 'pointerdown');
  await settle();
  assert.deepStrictEqual(played.map(p => p.playCalls), [1, 1, 1, 2, 1], 'the first sounds');
  win.localStorage.setItem(KEY, 'off');
  played[3].fire('ended');
  await settle();
  assert.deepStrictEqual(
    played.map(p => p.playCalls),
    [1, 1, 1, 2, 1],
    'the one after it is not sounded once muted',
  );
});

// Audit 2026-11-08 (W6 F3): the user agent paused the clip sounding
// (tab backgrounded, audio focus lost) and no `ended` follows -- the
// ones queued after it must still sound, as for playTalkAudio.
const interrupted = test('an interrupted clip passes its turn; a natural end passes it once', async () => {
  await mutedLate;
  let allowed = false;
  const page = makePage({
    playResult: () =>
      allowed ? Promise.resolve() : Promise.reject(domError('NotAllowedError')),
  });
  const {win, played, tabId} = page;
  send(win, {type: 'task_done', success: true, tabId});
  send(win, {type: 'status', running: true, tabId, taskId: 'task-2'});
  send(win, {type: 'task_done', success: true, tabId});
  send(win, {type: 'status', running: true, tabId, taskId: 'task-3'});
  send(win, {type: 'task_done', success: true, tabId});
  await settle();
  allowed = true;
  gesture(win, 'pointerdown');
  await settle();
  assert.deepStrictEqual(played.map(p => p.playCalls), [2, 1, 1], 'the first sounds');
  // Interrupted: `pause` with no `ended` to come.
  played[0].fire('pause');
  await settle();
  assert.deepStrictEqual(
    played.map(p => p.playCalls),
    [2, 2, 1],
    'BUG - the finishes queued behind an interrupted clip never sound',
  );
  assert.strictEqual(played[0].src, '', 'the interrupted player is retired');
  // A resume of the interrupted clip, or its late `ended`, is nothing.
  played[0].fire('ended');
  await settle();
  assert.deepStrictEqual(played.map(p => p.playCalls), [2, 2, 1], 'retired for good');
  // A natural end fires `pause` just before `ended`: one turn passes.
  played[1].fire('pause');
  played[1].fire('ended');
  await settle();
  assert.deepStrictEqual(played.map(p => p.playCalls), [2, 2, 2], 'the third sounds once');
  played[2].fire('abort');
  gesture(win, 'pointerdown');
  await settle();
  assert.deepStrictEqual(played.map(p => p.playCalls), [2, 2, 2], 'nothing left');
});

// Review 2026-11-08 (R11 W6/F3): in Chromium a play() whose clip has
// not loaded yet is a pending promise, and pausing the player (the
// user agent, or the retirement itself) fires `pause` and then rejects
// that promise with AbortError.  The `pause` passed the turn already:
// the rejection must not fail the retired player a second time, which
// fetched its emptied source again and passed the turn once more --
// the third clip sounding over the second.  A rejection of an
// attempt that is still sounding is a failure as before.
const pendingPlay = test('the rejection of a retired player\'s pending play() changes nothing', async () => {
  await interrupted;
  let allowed = false;
  const page = makePage({
    playResult: player => {
      if (!allowed) return Promise.reject(domError('NotAllowedError'));
      return new Promise((resolve, reject) => {
        player.playPending = {resolve, reject};
      });
    },
  });
  const {win, played, tabId} = page;
  for (const task of ['task-1', 'task-2', 'task-3']) {
    send(win, {type: 'status', running: true, tabId, taskId: task});
    send(win, {type: 'task_done', success: true, tabId});
  }
  await settle();
  allowed = true;
  gesture(win, 'pointerdown');
  await settle();
  assert.deepStrictEqual(played.map(p => p.playCalls), [2, 1, 1], 'the first sounds');
  assert.ok(played[0].playPending, 'its play() is still pending');
  // Paused before the clip loaded: `pause` passes the turn, then the
  // pending play() rejects.
  played[0].fire('pause');
  await settle();
  assert.deepStrictEqual(played.map(p => p.playCalls), [2, 2, 1], 'the second sounds');
  assert.strictEqual(played[0].src, '', 'the interrupted player is retired');
  played[0].playPending.reject(domError('AbortError'));
  await settle();
  assert.strictEqual(
    played.length,
    3,
    'BUG - the rejection of the retired player\'s play() fetched its ' +
      'emptied source again: ' + JSON.stringify(played.map(p => p.src)),
  );
  assert.deepStrictEqual(
    played.map(p => p.playCalls),
    [2, 2, 1],
    'BUG - the rejection passed the turn a second time',
  );
  // The second plays on and ends: the third follows, once.
  played[1].playPending.resolve();
  played[1].fire('pause');
  played[1].fire('ended');
  await settle();
  assert.deepStrictEqual(played.map(p => p.playCalls), [2, 2, 2], 'the third in its turn');
  // A clip that cannot play (its pending play() rejects while it is
  // the one sounding) is still fetched once more.
  played[2].playPending.reject(domError('NotSupportedError'));
  await settle();
  assert.strictEqual(played.length, 4, 'the unplayable clip is fetched again');
  assert.strictEqual(played[3].src, URL, 'retry: same clip');
  assert.deepStrictEqual(played.map(p => p.playCalls), [2, 2, 2, 1], 'the retry sounds');
});

// ---- A project's own "Play chat send/receive sounds" ---------------------

/** A project of the daemon's list whose own settings are `settings`. */
function project(id, settings) {
  return {
    id,
    name: id,
    description: '',
    settings,
    isPinned: false,
    createdAt: 1,
    updatedAt: 1,
  };
}

/** The daemon's word that chat "c1" is in project `id` ('' for none). */
function putChatInProject(win, id) {
  send(win, {
    type: 'projects',
    projects: [
      project('loud', {victory_sound: true}),
      project('quiet', {victory_sound: false}),
      project('plain', {}),
    ],
    chatProjects: id ? {c1: id} : {},
  });
}

/** Task `n` of chat "c1" starts in the tab and finishes: the daemon's end names the chat. */
function finishTask(win, tabId, n) {
  send(win, {type: 'status', running: true, tabId, taskId: 'task-' + n});
  send(win, {type: 'task_done', success: true, tabId, chatId: 'c1'});
}

const ofProject = test('a project\u2019s own setting overrides this browser\u2019s for the finishes of its chats', async () => {
  await pendingPlay;
  let allowed = true;
  let breakNext = false;
  const page = makePage({
    stored: 'off',
    playResult: () => {
      if (breakNext) {
        breakNext = false;
        return Promise.reject(domError('NotSupportedError'));
      }
      return allowed ? Promise.resolve() : Promise.reject(domError('NotAllowedError'));
    },
  });
  const {win, played, tabId} = page;
  // This browser is muted; the chat's project asks for the sound.
  putChatInProject(win, 'loud');
  finishTask(win, tabId, 2);
  await settle();
  assert.deepStrictEqual(played.map(p => p.playCalls), [1], 'the project asks for it');
  // A project that leaves the setting alone, and no project: this
  // browser's choice.
  putChatInProject(win, 'plain');
  finishTask(win, tabId, 3);
  putChatInProject(win, '');
  finishTask(win, tabId, 4);
  assert.strictEqual(played.length, 1, 'muted here, and no project has a say');
  // Unmuted here: a project that turns the sound off keeps its chats
  // silent.
  win.localStorage.setItem(KEY, 'on');
  putChatInProject(win, 'quiet');
  finishTask(win, tabId, 5);
  assert.strictEqual(played.length, 1, 'the project turned it off');
  // Also for a task whose tab this page does not have: closed since,
  // or launched on another device.
  send(win, {type: 'task_done', success: true, tabId: 'not-a-tab-here', chatId: 'c1'});
  assert.strictEqual(played.length, 1, 'the project of the chat the end names');
  putChatInProject(win, 'plain');
  finishTask(win, tabId, 6);
  await settle();
  assert.deepStrictEqual(played.map(p => p.playCalls), [1, 1], 'this browser\u2019s choice');

  // Muted here again.  A project's clip the autoplay policy refused
  // sounds at the next gesture all the same...
  win.localStorage.setItem(KEY, 'off');
  putChatInProject(win, 'loud');
  allowed = false;
  finishTask(win, tabId, 7);
  await settle();
  allowed = true;
  gesture(win, 'pointerdown');
  await settle();
  assert.deepStrictEqual(
    played.map(p => p.playCalls),
    [1, 1, 2],
    'the mute here is not the project\u2019s',
  );
  played[2].fire('ended');
  // ...and so does the second fetch of one whose clip failed to load.
  breakNext = true;
  finishTask(win, tabId, 8);
  await settle();
  assert.deepStrictEqual(
    played.map(p => p.playCalls),
    [1, 1, 2, 1, 1],
    'fetched again, and sounded',
  );
});

// Audit 2026-11-21 (W10 F1): the deferred queue holds the finishes of
// every chat in order, so one that this browser's mute silences can
// wait ahead of one a project asked for.  The mute takes that player's
// own turn only: the project's finishes behind it sound, each once.
const mixedQueue = test('a muted deferred finish does not silence a project\u2019s behind it', async () => {
  await ofProject;
  let allowed = false;
  const page = makePage({
    playResult: () =>
      allowed ? Promise.resolve() : Promise.reject(domError('NotAllowedError')),
  });
  const {win, played, tabId} = page;
  putChatInProject(win, 'loud');
  // Refused by the autoplay policy, in this order: the finish of a
  // chat in no project, one of the project's chat, and both once more.
  for (const chatId of ['c2', 'c1', 'c2', 'c1']) {
    send(win, {type: 'status', running: true, tabId, taskId: 'task-of-' + chatId});
    send(win, {type: 'task_done', success: true, tabId, chatId});
  }
  await settle();
  assert.deepStrictEqual(played.map(p => p.playCalls), [1, 1, 1, 1], 'all four refused');
  // Muted on another page of this browser profile.
  win.localStorage.setItem(KEY, 'off');
  win.dispatchEvent(new win.StorageEvent('storage', {key: KEY, newValue: 'off'}));
  allowed = true;
  gesture(win, 'pointerdown');
  await settle();
  assert.deepStrictEqual(
    played.map(p => p.playCalls),
    [1, 2, 1, 1],
    'BUG - the muted finish ahead of it took the project\u2019s clip with it',
  );
  played[1].fire('ended');
  await settle();
  assert.deepStrictEqual(
    played.map(p => p.playCalls),
    [1, 2, 1, 2],
    'BUG - the muted finish between them took the project\u2019s second clip',
  );
  played[3].fire('ended');
  // The muted ones are gone for good: neither an unmute nor a failed
  // load heard late sounds them.
  win.localStorage.setItem(KEY, 'on');
  played[0].fire('error');
  played[2].fire('error');
  gesture(win, 'pointerdown');
  await settle();
  assert.strictEqual(played.length, 4, 'a dropped finish is not fetched again');
  assert.deepStrictEqual(played.map(p => p.playCalls), [1, 2, 1, 2], 'each forced finish once');
});

// ---- A question: the "received" clip --------------------------------------

/** The daemon's word that the tab's task asks *question* under *id*. */
function ask(win, tabId, question, id) {
  send(win, {type: 'askUser', question, questionId: id, tabId});
}

test('a new question sounds the "received" clip once; sent again it is silent', () => {
  const page = makePage();
  const {win, posted, played, tabId} = page;
  ask(win, tabId, 'Which branch?', 'q-1');
  playedOnce(played, 'a new question');
  // The daemon sends a pending question again on every replay.
  ask(win, tabId, 'Which branch?', 'q-1');
  playedOnce(played, 'BUG - the same question sounded twice');
  // The same words under another id are the next question.
  send(win, {type: 'askUserDone', tabId});
  ask(win, tabId, 'Which branch?', 'q-2');
  assert.deepStrictEqual(played.map(p => p.src), [URL, URL], 'the next question');
  // A sub-agent's question waits for the user like any other.
  const subTabId = spawnSubagent(page, tabId, 'child-task', 'sub 1', 0);
  ask(win, subTabId, 'Overwrite?', 'q-3');
  assert.strictEqual(played.length, 3, 'a sub-agent\u2019s question: ' + JSON.stringify(played));
  // A question for a tab this page does not show has no panel here.
  ask(win, 'not-a-tab-here', 'Elsewhere?', 'q-4');
  assert.strictEqual(played.length, 3, 'a tab not shown: ' + JSON.stringify(played));
  // The daemon sends a question to every tab that shows the task
  // asking it: two tabs of this page do, and it is asked once.
  win._testApi.createNewTab();
  const alsoShowing = posted.filter(m => m.type === 'newChat').pop().tabId;
  ask(win, tabId, 'Deploy now?', 'q-5');
  ask(win, alsoShowing, 'Deploy now?', 'q-5');
  assert.strictEqual(
    played.length,
    4,
    'BUG - one question sounded once per tab showing it: ' + JSON.stringify(played),
  );
  // A question without an id is told from no other: it sounds.
  send(win, {type: 'askUserDone', tabId});
  send(win, {type: 'askUserDone', tabId: alsoShowing});
  send(win, {type: 'askUser', question: 'Really?', tabId});
  send(win, {type: 'askUser', question: 'Really?', tabId: alsoShowing});
  assert.strictEqual(played.length, 6, 'no id: ' + JSON.stringify(played));
});

test('a question this client was answering before a reload, and a muted one, are silent', () => {
  const first = makePage();
  ask(first.win, first.tabId, 'Go on?', 'q-1');
  playedOnce(first.played, 'asked');
  first.win.document.getElementById('task-input').value = 'yes';
  first.win.dispatchEvent(new first.win.Event('pagehide'));
  // The page comes back with its session state; the daemon's registry
  // names its tab, and the question that is still open is sent again.
  const again = makePage({state: plain(first.getState()), running: false});
  send(again.win, {
    type: 'tabs_state',
    tabs: [{tabId: first.tabId, chatId: 'c1', title: 'a chat', workDir: ''}],
  });
  ask(again.win, first.tabId, 'Go on?', 'q-1');
  assert.strictEqual(
    again.win.document.getElementById('task-input').value,
    'yes',
    'the answer in progress is back',
  );
  assert.strictEqual(
    again.played.length,
    0,
    'BUG - a question seen before the reload sounded again: ' + JSON.stringify(again.played),
  );
  const muted = makePage({stored: 'off'});
  ask(muted.win, muted.tabId, 'Go on?', 'q-1');
  assert.strictEqual(muted.played.length, 0, 'muted: ' + JSON.stringify(muted.played));
});

// ---- A message sent from the composer: the "sent" clip --------------------

/** Type *text* into the composer and click Send (the send itself is async). */
async function typeAndSend(win, text) {
  win.document.getElementById('task-input').value = text;
  win.document.getElementById('send-btn').click();
  await settle();
}

/** A task of chat "c1" starts in the tab. */
function startTask(win, tabId) {
  send(win, {type: 'clear', chat_id: 'c1', tabId});
  send(win, {type: 'status', running: true, tabId, taskId: 'task-1'});
}

const sent = test('each message the composer sends sounds the "sent" clip once', async () => {
  await mixedQueue;
  const {win, posted, played, tabId} = makePage({running: false});
  const srcs = () => played.map(p => p.src);
  // Nothing to send, nothing to hear.
  await typeAndSend(win, '   ');
  assert.deepStrictEqual(srcs(), [], 'an empty composer');
  await typeAndSend(win, 'fix the build');
  assert.strictEqual(ofType(posted, 'submit').length, 1, 'the task is submitted');
  assert.deepStrictEqual(srcs(), [SEND_URL], 'a task');
  startTask(win, tabId);
  await typeAndSend(win, 'and mind the tests');
  assert.strictEqual(ofType(posted, 'appendUserMessage').length, 1, 'the message is queued');
  assert.deepStrictEqual(srcs(), [SEND_URL, SEND_URL], 'a message for a running task');
  // A question sounds as a message received, its answer as one sent.
  ask(win, tabId, 'Which branch?', 'q-1');
  await typeAndSend(win, 'main');
  assert.strictEqual(ofType(posted, 'userAnswer').length, 1, 'the answer is sent');
  assert.deepStrictEqual(srcs(), [SEND_URL, SEND_URL, URL, SEND_URL], 'an answer');
  // The task ends, which sounds too; an /ask is then about that task.
  send(win, {type: 'askUserDone', tabId});
  send(win, {type: 'task_done', success: true, tabId});
  await typeAndSend(win, '/ask what changed?');
  assert.strictEqual(ofType(posted, 'appendUserMessage').length, 2, 'the /ask is sent');
  assert.deepStrictEqual(
    played.map(p => [p.src, p.playCalls]),
    [SEND_URL, SEND_URL, URL, SEND_URL, URL, SEND_URL].map(src => [src, 1]),
    'an /ask; each clip once',
  );
  // The daemon is unreachable: the prompt stays in the composer.
  send(win, {type: 'daemonStatus', connected: false});
  await typeAndSend(win, 'one more');
  assert.strictEqual(played.length, 6, 'not sent, not heard');
});

const sentMuted = test('a muted browser sends in silence unless the chat\u2019s project asks for the sounds', async () => {
  await sent;
  const {win, played, tabId} = makePage({stored: 'off', running: false});
  startTask(win, tabId);
  await typeAndSend(win, 'a message');
  assert.strictEqual(played.length, 0, 'muted here: ' + JSON.stringify(played));
  putChatInProject(win, 'loud');
  await typeAndSend(win, 'another');
  assert.deepStrictEqual(played.map(p => p.src), [SEND_URL], 'the project asks for them');
  ask(win, tabId, 'Go on?', 'q-1');
  assert.deepStrictEqual(played.map(p => p.src), [SEND_URL, URL], 'the project\u2019s question');
  // Unmuted here: a project that turns the sounds off keeps its chats silent.
  win.localStorage.setItem(KEY, 'on');
  putChatInProject(win, 'quiet');
  await typeAndSend(win, 'yes');
  send(win, {type: 'askUserDone', tabId});
  ask(win, tabId, 'And then?', 'q-2');
  assert.strictEqual(played.length, 2, 'the project turned them off: ' + JSON.stringify(played));
});

const sentUnplayable = test('a "sent" clip that cannot play is dropped, without an error', async () => {
  await sentMuted;
  const rejections = [];
  const onRejection = e => rejections.push(e);
  process.on('unhandledRejection', onRejection);
  const errors = [];
  const sendOn = async opts => {
    const page = makePage(opts);
    page.win.addEventListener('error', e => {
      errors.push(String(e.error));
      e.preventDefault();
    });
    await typeAndSend(page.win, 'a message');
    assert.strictEqual(ofType(page.posted, 'appendUserMessage').length, 1, 'the message is sent');
    return page;
  };
  try {
    // Refused by the autoplay policy: not kept for the next gesture,
    // when it would be about nothing.
    const refused = await sendOn({
      playResult: () => Promise.reject(domError('NotAllowedError')),
    });
    gesture(refused.win, 'pointerdown');
    await settle();
    assert.deepStrictEqual(
      refused.played.map(p => [p.src, p.playCalls]),
      [[SEND_URL, 1]],
      'BUG - a refused "sent" clip sounded later',
    );
    // An engine whose play() returns nothing, and one whose play() throws.
    const silent = await sendOn({playResult: null});
    const throwing = await sendOn({
      playResult: () => {
        throw domError('NotSupportedError');
      },
    });
    assert.deepStrictEqual([silent.played.length, throwing.played.length], [1, 1], 'tried once');
    // No Audio constructor, and no clip configured.
    await sendOn({audio: false});
    const noVoice = await sendOn({voice: false});
    assert.strictEqual(noVoice.played.length, 0, JSON.stringify(noVoice.played));
    assert.deepStrictEqual(errors, [], 'no error');
    assert.deepStrictEqual(rejections, [], 'no unhandled rejection');
  } finally {
    process.off('unhandledRejection', onRejection);
  }
});

const pageMuted = test('the "Mute sounds and speech" button silences the chat sounds, a project\u2019s too, until it is pressed again', async () => {
  await sentUnplayable;
  let allowed = false;
  const {win, played, tabId} = makePage({
    audioPrefs: true,
    running: false,
    playResult: () =>
      allowed ? Promise.resolve() : Promise.reject(domError('NotAllowedError')),
  });
  const mute = win.document.getElementById('cfg-audio-mute');
  // The finish of a chat whose project asks for the sounds, refused by
  // the autoplay policy, waits for a gesture.
  putChatInProject(win, 'loud');
  finishTask(win, tabId, 1);
  await settle();
  assert.deepStrictEqual(played.map(p => p.playCalls), [1], 'refused');
  mute.click();
  allowed = true;
  gesture(win, 'pointerdown');
  await settle();
  assert.deepStrictEqual(
    played.map(p => p.playCalls),
    [1],
    'BUG - the gesture sounded a clip of a muted page',
  );
  // While the button is pressed nothing sounds: neither a finish, nor
  // a question, nor a message sent.
  finishTask(win, tabId, 2);
  startTask(win, tabId);
  ask(win, tabId, 'Go on?', 'q-1');
  await typeAndSend(win, 'yes');
  assert.strictEqual(played.length, 1, 'muted: ' + JSON.stringify(played.map(p => p.src)));
  // Pressed again: the sounds are back.
  mute.click();
  send(win, {type: 'askUserDone', tabId});
  await typeAndSend(win, 'and mind the tests');
  finishTask(win, tabId, 3);
  await settle();
  assert.deepStrictEqual(
    played.slice(1).map(p => [p.src, p.playCalls]),
    [
      [SEND_URL, 1],
      [URL, 1],
    ],
    'unmuted',
  );
  // Pressed while they sound: both stop.
  mute.click();
  assert.deepStrictEqual(
    played.slice(1).map(p => p.pauseCalls),
    [1, 1],
    'BUG - the clips sounding went on on a muted page',
  );
});

const routed = test('the chat sounds play on the speaker chosen in "Voice and Speech"', async () => {
  await pageMuted;
  const {win, played, tabId} = makePage({speaker: 'spk-headset', running: false});
  startTask(win, tabId);
  await typeAndSend(win, 'a message');
  finishTask(win, tabId, 2);
  await settle();
  // Routed before it starts: nothing is heard on the default speaker.
  assert.deepStrictEqual(
    played.map(p => [p.src, p.calls]),
    [
      [SEND_URL, ['sink:spk-headset', 'play']],
      [URL, ['sink:spk-headset', 'play']],
    ],
  );

  // A finish the autoplay policy refused waits for a gesture, routed
  // to the speaker of that time.  When the browser refuses the one
  // chosen since (unplugged), the finish sounds on the default speaker,
  // not on the one it was left on.
  let allowed = false;
  let defaultRefused = false;
  const late = makePage({
    speaker: 'spk-headset',
    running: false,
    playResult: () =>
      allowed ? Promise.resolve() : Promise.reject(domError('NotAllowedError')),
    route: id => {
      if (id === 'spk-gone') return Promise.reject(domError('NotFoundError'));
      return id === '' && defaultRefused ? Promise.reject(domError('AbortError')) : null;
    },
  });
  finishTask(late.win, late.tabId, 1);
  finishTask(late.win, late.tabId, 2);
  await settle();
  late.win.dispatchEvent(
    new late.win.StorageEvent('storage', {key: 'kissAudioSpeaker', newValue: 'spk-gone'}),
  );
  allowed = true;
  gesture(late.win, 'pointerdown');
  await settle();
  assert.deepStrictEqual(
    late.played.map(p => [p.calls, p.sinkId]),
    [
      [['sink:spk-headset', 'play', 'sink:spk-gone', 'sink:', 'play'], ''],
      [['sink:spk-headset', 'play'], 'spk-headset'],
    ],
    'BUG - a refused speaker left the clip on the speaker it had',
  );
  // The turn of the second finish: the browser now refuses the default
  // speaker too, and its player stays on the headset.  It does not
  // sound there: the finish sounds on a fresh player, which is on the
  // default speaker.
  defaultRefused = true;
  late.played[0].fire('ended');
  await settle();
  assert.deepStrictEqual(
    late.played.slice(1).map(p => [p.calls, p.sinkId]),
    [
      [['sink:spk-headset', 'play', 'sink:spk-gone', 'sink:'], 'spk-headset'],
      [['sink:spk-gone', 'sink:', 'play'], ''],
    ],
    'BUG - a clip sounded on a speaker that is neither the chosen one nor the default',
  );

  // Muted while a finish waits for its speaker: it never sounds, and
  // its clip is not fetched a second time.
  const routing = [];
  const slow = makePage({
    speaker: 'spk-headset',
    running: false,
    route: () => new Promise(resolve => routing.push(resolve)),
  });
  finishTask(slow.win, slow.tabId, 1);
  slow.win.document.getElementById('cfg-audio-mute').click();
  routing.forEach(routedNow => routedNow());
  await settle();
  assert.deepStrictEqual(
    slow.played.map(p => p.calls),
    [['sink:spk-headset']],
    'BUG - a clip started on a muted page',
  );
});

Promise.all([
  last,
  mutedLate,
  interrupted,
  pendingPlay,
  ofProject,
  mixedQueue,
  sent,
  sentMuted,
  sentUnplayable,
  pageMuted,
  routed,
]).then(() => {
  report('chatSounds');
});
