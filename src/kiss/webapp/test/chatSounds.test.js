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
// task, an /ask, an answer.  Each sound has its Settings checkbox,
// "Message sent" (localStorage `kissSendSound`) and "Chat finished"
// (`kissFinishSound`, the box of the question too); a browser that
// has made no choice for a sound follows the one box there was for
// both (`kissVictorySound`, the name of the one sound there was at
// first).  A project's own box of either name overrides the
// browser's for the chats of the project, and one saved with the one
// box (`victory_sound`) keeps that choice for both; a project may
// also name the sound itself (`send_sound_choice`,
// `finish_sound_choice`) and how loud its chats play
// (`sound_volume`).  A sub-agent's tab sounds as the chat it works
// for does, and a chat whose tasks go to a registered machine is in
// no project.  The Settings sheet's "Mute sounds and speech" button
// silences them all, a project's included, and its "Speaker" is
// where they play (media/audioPrefs.js; speech and the ack are in
// audioPrefs.test.js).
//
// The page also tells of a chat that is not the one on screen: a
// notice in the window when the chat finishes or fails ("Notify when
// a chat finishes", localStorage `kissNotifyFinished`) and when it
// asks a question ("Notify when a chat asks a question",
// `kissNotifyQuestion`), each with a "Show chat" button, and none
// for a stop, an interruption, a sub-agent, a viewer's copy or a cron
// run.  The boxes are in the Settings sheet's "Notifications", with
// "Also notify on the desktop" (`kissDesktopNotices`); a project's
// own choice (`notify_finished`, `notify_question`, `notify_desktop`)
// overrides them for its chats, what their sub-agents ask included;
// a chat of a registered machine is in no project there either.
//
// A phone also gives a short buzz (navigator.vibrate) with a message
// sent and with a task of the user's that finished, where that sound
// is on for the chat; a question gives none.  jsdom has no
// navigator.vibrate: the page is given one that records its calls.
//
// The real chat.html + panelCopy.js + api.js + main.js run in jsdom;
// `Audio` is the recording stub of speech_helpers (jsdom's own play()
// is unimplemented).  What a browser's own players do with the clips
// is in tests/webapp/test_chat_sounds_live.py; a refusal by the
// autoplay policy, and so the clips kept for a gesture, headless
// Chromium does not give (see there), and the stub answers for it.
// jsdom has no `Notification`: the notification of the system is
// tested in a real browser, there too.  Two tests here give the page
// a recording one (goAway), for the project a question's goes by.

'use strict';

const assert = require('assert');
const harness = require('./simplify2_harness');
const {makeRunner, toast, toastButton} = require('./ui_antipattern_harness');
const {installAudio, installRoutedAudio} = require('./speech_helpers');
const {MACHINES, setBox, otherPageStores} = require('./settings_helpers');
const {spawnSubagent} = require('./subagent_tab_helpers');
const {pickProject} = require('./workdir_helpers');

const {send, readyTabId, stubRaf, ofType, plain, flushMicrotasks: settle} = harness;
// Every page a test builds; the runner closes them when the test has ended.
const openWindows = [];
const {test, report} = makeRunner({windows: openWindows});
// The async tests run one at a time, in the order of the file, after the
// others: each listens to the rejections of the whole process, and the
// runner keeps every page open while one runs.
let inTurn = Promise.resolve();
function testInTurn(name, fn) {
  inTurn = inTurn.then(() => test(name, fn));
}

const URL = '/media/chat-receive.mp3?v=abc123';
const SEND_URL = '/media/chat-send.mp3?v=abc123';
// Two of the sounds there are to choose from beside those: "Bell" for
// a chat that finished, "Pop" for a message sent.
const BELL_URL = '/media/sound-receive-bell.mp3?v=abc123';
const POP_URL = '/media/sound-send-pop.mp3?v=abc123';
const SEND_KEY = 'kissSendSound';
const FINISH_KEY = 'kissFinishSound';
// What a browser stored for the one box there was for both sounds.
const OLD_KEY = 'kissVictorySound';
// What the browser of a phone says it is.
const PHONE_UA =
  'Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) AppleWebKit/605.1.15 Mobile/15E148 Safari/604.1';

/**
 * A chat page with the chat clips configured and the Audio stub
 * installed, a task running in its tab unless `running: false`.
 * `voice: false` leaves __VOICE__ unset, `audio: false` removes the
 * Audio constructor, `playResult` is what the stub's play() returns,
 * `url: null` opens the page on an opaque origin whose localStorage
 * throws, `stored` is what the browser's localStorage holds (key to
 * value), `state` is the session state an earlier page persisted.
 * `audioPrefs` runs audioPrefs.js too, the script of the Settings
 * sheet's "Voice and Speech"; `speaker` (which implies it) is the
 * speaker an earlier visit chose there, and makes `played` the routed
 * players of speech_helpers, which log the speaker they are sent to;
 * `route` is what the browser answers when one is sent to a speaker.
 * `scripts` are the other page scripts it runs: kissSounds.js, which
 * plays the sounds, unless told otherwise.  `phone` makes the browser
 * say it is a phone's; `buzzes` is what the page called
 * navigator.vibrate with, which `vibrate: false` leaves the browser
 * without.
 */
function makePage(opts) {
  const {voice = true, audio = true, playResult, url, stored, state, running = true} =
    opts || {};
  const {audioPrefs = false, speaker, route, scripts = ['kissSounds.js']} = opts || {};
  const {phone = false, vibrate = true} = opts || {};
  let played = [];
  const buzzes = [];
  const {win, posted, getState} = harness.makePage({
    bodyClass: 'remote-chat',
    url,
    userAgent: phone ? PHONE_UA : undefined,
    initialState: state,
    extraScripts: (audioPrefs || speaker ? ['audioPrefs.js'] : []).concat(scripts),
    // Names the two scripts for the coverage gates.
    sourceUrl: {'main.js': 'chatsound-main.js', 'kissSounds.js': 'kiss-sounds.js'},
    beforeScripts: w => {
      stubRaf(w);
      if (vibrate) w.navigator.vibrate = pattern => buzzes.push(pattern);
      if (voice)
        w.__VOICE__ = {
          chatReceiveAudioUrl: URL,
          chatSendAudioUrl: SEND_URL,
          soundUrls: {'receive-bell': BELL_URL, 'send-pop': POP_URL},
        };
      if (speaker) {
        w.localStorage.setItem('kissAudioSpeaker', speaker);
        played = installRoutedAudio(w, route, playResult);
      } else if (audio) played = installAudio(w, playResult);
      else w.Audio = undefined;
      for (const key of Object.keys(stored || {})) {
        w.localStorage.setItem(key, stored[key]);
      }
    },
  });
  openWindows.push(win);
  const tabId = readyTabId(posted);
  if (running) send(win, {type: 'status', running: true, tabId, taskId: 'task-1'});
  return {win, posted, played, tabId, getState, buzzes};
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

/** Whether the two Settings boxes are ticked: ["sent", "finished"]. */
function boxes(win) {
  return ['cfg-send-sound', 'cfg-finish-sound'].map(
    id => win.document.getElementById(id).checked,
  );
}

/** What the browser keeps: for "sent", for "finished", for the one box there was. */
function kept(win) {
  return [SEND_KEY, FINISH_KEY, OLD_KEY].map(key => win.localStorage.getItem(key));
}

test('the "finished" box mutes and unmutes the finish, and persists', () => {
  const {win, played, tabId} = makePage({stored: {[FINISH_KEY]: 'off'}});
  assert.deepStrictEqual(boxes(win), [true, false], 'a stored "off" unticks its box alone');
  send(win, {type: 'task_done', success: true, tabId});
  assert.strictEqual(played.length, 0, 'muted: ' + JSON.stringify(played));

  setBox(win, 'cfg-finish-sound', true);
  assert.deepStrictEqual(kept(win), [null, 'on', null], 'the choice for that sound alone');
  send(win, {type: 'status', running: true, tabId, taskId: 'task-2'});
  send(win, {type: 'task_done', success: true, tabId});
  playedOnce(played, 'unmuted');

  setBox(win, 'cfg-finish-sound', false);
  assert.deepStrictEqual(kept(win), [null, 'off', null]);
});

test('the boxes start ticked and follow other pages', () => {
  const {win} = makePage();
  assert.deepStrictEqual(boxes(win), [true, true], 'default on');
  // Another same-origin page unticked "Message sent"...
  otherPageStores(win, SEND_KEY, 'off');
  assert.deepStrictEqual(boxes(win), [false, true], 'follows the storage event');
  // ...then "Chat finished".
  otherPageStores(win, FINISH_KEY, 'off');
  assert.deepStrictEqual(boxes(win), [false, false], 'each box follows its own key');
  otherPageStores(win, 'other', 'x');
  assert.deepStrictEqual(boxes(win), [false, false], 'another key changes nothing');
  // It cleared the site's storage: both sounds are back on.
  win.localStorage.clear();
  win.dispatchEvent(
    new win.StorageEvent('storage', {key: null, storageArea: win.localStorage}),
  );
  assert.deepStrictEqual(boxes(win), [true, true], 'follows a clear');
  // A page that still has the one box for both, open since before the
  // update, unticks it: no choice was made here for either sound.
  otherPageStores(win, OLD_KEY, 'off');
  assert.deepStrictEqual(boxes(win), [false, false], 'follows the one box of an older page');
});

test('an opaque origin (localStorage throws) plays, and its boxes hold for as long as the page lives', () => {
  const {win, played, tabId} = makePage({url: null});
  assert.throws(() => win.localStorage.getItem(FINISH_KEY), 'the fixture origin has no storage');
  assert.deepStrictEqual(boxes(win), [true, true], 'default on without storage');
  send(win, {type: 'task_done', success: true, tabId});
  playedOnce(played, 'no storage');
  // Nothing can be kept, but the page knows what its user chose.
  setBox(win, 'cfg-send-sound', false);
  setBox(win, 'cfg-finish-sound', false);
  assert.deepStrictEqual(boxes(win), [false, false]);
  send(win, {type: 'status', running: true, tabId, taskId: 'task-2'});
  send(win, {type: 'task_done', success: true, tabId});
  playedOnce(played, 'BUG - a box of a page without storage does nothing');
  setBox(win, 'cfg-finish-sound', true);
  send(win, {type: 'status', running: true, tabId, taskId: 'task-3'});
  send(win, {type: 'task_done', success: true, tabId});
  assert.strictEqual(played.length, 2, 'ticked again: ' + JSON.stringify(played));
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

testInTurn('every play() the autoplay policy refuses sounds at the next gesture, in turn', async () => {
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
testInTurn('a deferred clip muted before the gesture stays silent', async () => {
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
  otherPageStores(win, FINISH_KEY, 'off');
  assert.deepStrictEqual(boxes(win), [true, false]);
  allowed = true;
  gesture(win, 'pointerdown');
  await settle();
  assert.deepStrictEqual(
    played.map(p => p.playCalls),
    [1, 1],
    'BUG - the gesture sounded a clip the user had muted',
  );
  // Unmuted again: the old finishes are gone, a new one plays.
  otherPageStores(win, FINISH_KEY, 'on');
  gesture(win, 'pointerdown');
  await settle();
  assert.deepStrictEqual(played.map(p => p.playCalls), [1, 1], 'dropped for good');
  send(win, {type: 'status', running: true, tabId, taskId: 'task-3'});
  send(win, {type: 'task_done', success: true, tabId});
  await settle();
  assert.deepStrictEqual(played.map(p => p.playCalls), [1, 1, 1], 'a new finish plays');
  // Muted while a sequence sounds: the ones queued after it stay silent.
  otherPageStores(win, FINISH_KEY, 'off');
  send(win, {type: 'status', running: true, tabId, taskId: 'task-4'});
  send(win, {type: 'task_done', success: true, tabId});
  await settle();
  assert.strictEqual(played.length, 3, 'a muted finish queues nothing');
  otherPageStores(win, FINISH_KEY, 'on');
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
  otherPageStores(win, FINISH_KEY, 'off');
  played[3].fire('ended');
  await settle();
  assert.deepStrictEqual(
    played.map(p => p.playCalls),
    [1, 1, 1, 2, 1],
    'the one after it is not sounded once muted',
  );
  // The other box is not this sound's: a finish that waits for a
  // gesture sounds though "Message sent" was unticked since.
  otherPageStores(win, FINISH_KEY, 'on');
  allowed = false;
  send(win, {type: 'status', running: true, tabId, taskId: 'task-7'});
  send(win, {type: 'task_done', success: true, tabId});
  await settle();
  otherPageStores(win, SEND_KEY, 'off');
  assert.deepStrictEqual(boxes(win), [false, true]);
  allowed = true;
  gesture(win, 'pointerdown');
  await settle();
  assert.deepStrictEqual(
    played.map(p => p.playCalls),
    [1, 1, 1, 2, 1, 2],
    'BUG - the mute of the "sent" sound dropped a finish',
  );
});

// Audit 2026-11-08 (W6 F3): the user agent paused the clip sounding
// (tab backgrounded, audio focus lost) and no `ended` follows -- the
// ones queued after it must still sound, as for playTalkAudio.
testInTurn('an interrupted clip passes its turn; a natural end passes it once', async () => {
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
testInTurn('the rejection of a retired player\'s pending play() changes nothing', async () => {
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

// ---- A project's own box for a sound --------------------------------------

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
      project('loud', {send_sound: true, finish_sound: true}),
      project('quiet', {send_sound: false, finish_sound: false}),
      project('plain', {}),
      // A say on one sound only.
      project('no-tone', {send_sound: false}),
      project('no-chime', {finish_sound: false}),
      project('tone', {send_sound: true}),
      project('chime', {finish_sound: true}),
      // Saved when one box stood for both sounds, and one of them
      // given a box of its own since.
      project('old-loud', {victory_sound: true}),
      project('old-quiet', {victory_sound: false}),
      project('old-quiet-tone', {victory_sound: false, send_sound: true}),
      // Its own sound for each, at its own volume; and one that names
      // a sound this page has not got.
      project('bell', {
        finish_sound_choice: 'bell',
        send_sound_choice: 'pop',
        sound_volume: 30,
      }),
      project('gong', {finish_sound_choice: 'gong', sound_volume: 0}),
      // A say on what its chats tell of.
      project('told', {notify_finished: true, notify_question: true, notify_desktop: true}),
      project('untold', {notify_finished: false, notify_question: false}),
      // Neither a sound nor a question told.
      project('hush', {send_sound: false, finish_sound: false, notify_question: false}),
    ],
    chatProjects: id ? {c1: id} : {},
  });
}

/** Task `n` of chat "c1" starts in the tab and finishes: the daemon's end names the chat. */
function finishTask(win, tabId, n) {
  send(win, {type: 'status', running: true, tabId, taskId: 'task-' + n});
  send(win, {type: 'task_done', success: true, tabId, chatId: 'c1'});
}

testInTurn('a project\u2019s own setting overrides this browser\u2019s for the finishes of its chats', async () => {
  let allowed = true;
  let breakNext = false;
  const page = makePage({
    stored: {[FINISH_KEY]: 'off'},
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
  otherPageStores(win, FINISH_KEY, 'on');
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
  otherPageStores(win, FINISH_KEY, 'off');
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
testInTurn('a muted deferred finish does not silence a project\u2019s behind it', async () => {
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
  otherPageStores(win, FINISH_KEY, 'off');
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
  otherPageStores(win, FINISH_KEY, 'on');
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
  // The question goes by "Chat finished", whose clip it is.
  const muted = makePage({stored: {[FINISH_KEY]: 'off'}});
  ask(muted.win, muted.tabId, 'Go on?', 'q-1');
  assert.strictEqual(muted.played.length, 0, 'muted: ' + JSON.stringify(muted.played));
  const sentMutedOnly = makePage({stored: {[SEND_KEY]: 'off'}});
  ask(sentMutedOnly.win, sentMutedOnly.tabId, 'Go on?', 'q-1');
  playedOnce(sentMutedOnly.played, 'the "sent" box is not the question\u2019s');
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

testInTurn('each message the composer sends sounds the "sent" clip once', async () => {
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

testInTurn('a muted browser sends in silence unless the chat\u2019s project asks for the sounds', async () => {
  const {win, played, tabId} = makePage({
    stored: {[SEND_KEY]: 'off', [FINISH_KEY]: 'off'},
    running: false,
  });
  startTask(win, tabId);
  await typeAndSend(win, 'a message');
  assert.strictEqual(played.length, 0, 'muted here: ' + JSON.stringify(played));
  putChatInProject(win, 'loud');
  await typeAndSend(win, 'another');
  assert.deepStrictEqual(played.map(p => p.src), [SEND_URL], 'the project asks for them');
  ask(win, tabId, 'Go on?', 'q-1');
  assert.deepStrictEqual(played.map(p => p.src), [SEND_URL, URL], 'the project\u2019s question');
  // Unmuted here: a project that turns the sounds off keeps its chats silent.
  otherPageStores(win, SEND_KEY, 'on');
  otherPageStores(win, FINISH_KEY, 'on');
  putChatInProject(win, 'quiet');
  await typeAndSend(win, 'yes');
  send(win, {type: 'askUserDone', tabId});
  ask(win, tabId, 'And then?', 'q-2');
  assert.strictEqual(played.length, 2, 'the project turned them off: ' + JSON.stringify(played));
});

testInTurn('a "sent" clip that cannot play is dropped, without an error', async () => {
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

// ---- The buzz a phone gives with a chat sound ------------------------------

testInTurn('a phone gives a short buzz with a message sent and with a task of the user\u2019s that finished, where that sound is on for the chat; a question, a replay, a computer and a browser that cannot buzz give none', async () => {
  // Both sounds on, as a browser starts: felt where they are heard.
  const {win, tabId, buzzes} = makePage({phone: true, running: false});
  await typeAndSend(win, 'fix the build');
  assert.deepStrictEqual(buzzes, [8], 'a task sent');
  startTask(win, tabId);
  // A question is heard and is no result: no buzz.  Its answer is a
  // message sent.
  ask(win, tabId, 'Which branch?', 'q-1');
  assert.deepStrictEqual(buzzes, [8], 'a question');
  await typeAndSend(win, 'main');
  assert.deepStrictEqual(buzzes, [8, 8], 'an answer');
  send(win, {type: 'askUserDone', tabId});
  send(win, {type: 'task_done', success: true, tabId, chatId: 'c1'});
  assert.deepStrictEqual(buzzes, [8, 8, 8], 'the task finished');
  // A transcript that is replayed tells nothing new.
  send(win, {
    type: 'task_events',
    tabId,
    chat_id: 'c1',
    task_id: '42',
    task: 'an old task',
    events: [
      {type: 'prompt', text: 'an old task'},
      {type: 'result', text: 'done', success: true},
      {type: 'task_done', success: true},
    ],
  });
  assert.deepStrictEqual(buzzes, [8, 8, 8], 'a replay');
  // The chat's project turns its sounds off: neither is felt.
  putChatInProject(win, 'quiet');
  await typeAndSend(win, 'one more');
  finishTask(win, tabId, 2);
  assert.deepStrictEqual(buzzes, [8, 8, 8], 'the project turned them off');

  // Muted in this browser: no buzz, unless the chat's project asks
  // for the sounds.
  const muted = makePage({
    phone: true,
    running: false,
    stored: {[SEND_KEY]: 'off', [FINISH_KEY]: 'off'},
  });
  startTask(muted.win, muted.tabId);
  await typeAndSend(muted.win, 'a message');
  finishTask(muted.win, muted.tabId, 2);
  assert.deepStrictEqual(muted.buzzes, [], 'muted here');
  putChatInProject(muted.win, 'loud');
  await typeAndSend(muted.win, 'another');
  finishTask(muted.win, muted.tabId, 3);
  assert.deepStrictEqual(muted.buzzes, [8, 8], 'the project asks for them');

  // A computer does not buzz, whatever its browser can do; and a
  // phone whose browser cannot (an iPhone's) sounds as before.
  const computer = makePage({running: false});
  const iphone = makePage({phone: true, vibrate: false, running: false});
  for (const page of [computer, iphone]) {
    await typeAndSend(page.win, 'a task');
    finishTask(page.win, page.tabId, 2);
    assert.deepStrictEqual(page.buzzes, []);
    assert.deepStrictEqual(page.played.map(p => p.src), [SEND_URL, URL]);
  }
});

testInTurn('the "Mute sounds and speech" button silences the chat sounds, a project\u2019s too, until it is pressed again', async () => {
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

testInTurn('the chat sounds play on the speaker chosen in "Voice and Speech"', async () => {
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
  // Another page chose it: the storage holds what its event tells of.
  otherPageStores(late.win, 'kissAudioSpeaker', 'spk-gone');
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

  // Muted, and unmuted again, while a finish waits for the default
  // speaker, which the browser then refuses as the chosen one before
  // it.  Its player is still on the headset of the start that the
  // autoplay policy refused, where it must not sound; nor is the
  // finish, asked for before the mute, fetched on a fresh player.
  let unlocked = false;
  const fallbacks = [];
  const twice = makePage({
    speaker: 'spk-headset',
    running: false,
    playResult: () =>
      unlocked ? Promise.resolve() : Promise.reject(domError('NotAllowedError')),
    route: id => {
      if (id === 'spk-gone') return Promise.reject(domError('NotFoundError'));
      return id === '' ? new Promise((_routed, refuse) => fallbacks.push(refuse)) : null;
    },
  });
  finishTask(twice.win, twice.tabId, 1);
  await settle();
  otherPageStores(twice.win, 'kissAudioSpeaker', 'spk-gone');
  unlocked = true;
  gesture(twice.win, 'pointerdown');
  await settle();
  const mute = twice.win.document.getElementById('cfg-audio-mute');
  mute.click();
  mute.click();
  fallbacks.forEach(refuse => refuse(domError('AbortError')));
  await settle();
  assert.deepStrictEqual(
    twice.played.map(p => p.calls),
    [['sink:spk-headset', 'play', 'sink:spk-gone', 'sink:']],
    'BUG - a finish asked for before a mute sounded after it',
  );
});

// ---- A box for each sound ---------------------------------------------------

// What sounds for everySoundEvent: with both sounds on, with "sent"
// alone, with "received" alone.
const BOTH = [SEND_URL, URL, SEND_URL, URL];
const ONLY_SENT = [SEND_URL, SEND_URL];
const ONLY_RECEIVED = [URL, URL];

/**
 * One of each sound event in chat "c1" of *page*: a message sent to
 * its running task, a question the task asks, the answer sent, and
 * the task's end.
 *
 * @returns {Promise<Array<string>>} The clips that sounded for them, in order.
 */
async function everySoundEvent(page, n) {
  const {win, played, tabId} = page;
  played.length = 0;
  startTask(win, tabId);
  await typeAndSend(win, 'message ' + n);
  ask(win, tabId, 'Go on?', 'q-' + n);
  await typeAndSend(win, 'yes');
  send(win, {type: 'askUserDone', tabId});
  send(win, {type: 'task_done', success: true, tabId, chatId: 'c1'});
  await settle();
  return played.map(p => p.src);
}

/** everySoundEvent once chat "c1" is in project *id*. */
function soundsInProject(page, id, n) {
  putChatInProject(page.win, id);
  return everySoundEvent(page, n);
}

testInTurn('each Settings box mutes its own sound only; both unticked mute all', async () => {
  const page = makePage({running: false});
  const {win} = page;
  assert.deepStrictEqual(await everySoundEvent(page, 1), BOTH, 'both boxes ticked');
  // "Message sent" unticked: a finish and a question still sound.
  setBox(win, 'cfg-send-sound', false);
  assert.deepStrictEqual(kept(win), ['off', null, null], 'the choice for that sound alone');
  assert.deepStrictEqual(await everySoundEvent(page, 2), ONLY_RECEIVED, '"sent" muted');
  // "Chat finished" unticked instead: the question, which goes by
  // that box, is silent with the finish; the messages sound.
  setBox(win, 'cfg-send-sound', true);
  setBox(win, 'cfg-finish-sound', false);
  assert.deepStrictEqual(kept(win), ['on', 'off', null]);
  assert.deepStrictEqual(await everySoundEvent(page, 3), ONLY_SENT, '"finished" muted');
  // Both unticked: nothing sounds.
  setBox(win, 'cfg-send-sound', false);
  assert.deepStrictEqual(await everySoundEvent(page, 4), [], 'both muted');
  setBox(win, 'cfg-send-sound', true);
  setBox(win, 'cfg-finish-sound', true);
  assert.deepStrictEqual(await everySoundEvent(page, 5), BOTH, 'both ticked again');
});

testInTurn('a browser that muted the one box there was starts with both sounds muted', async () => {
  const page = makePage({stored: {[OLD_KEY]: 'off'}, running: false});
  const {win} = page;
  assert.deepStrictEqual(boxes(win), [false, false], 'both boxes start unticked');
  assert.deepStrictEqual(
    await everySoundEvent(page, 1),
    [],
    'BUG - a sound muted before the update is heard again',
  );
  // Ticking one box brings back that sound alone: the other stays
  // muted by the choice made with the one box, which is left as it was.
  setBox(win, 'cfg-finish-sound', true);
  assert.deepStrictEqual(kept(win), [null, 'on', 'off']);
  assert.deepStrictEqual(boxes(win), [false, true]);
  assert.deepStrictEqual(await everySoundEvent(page, 2), ONLY_RECEIVED, 'the finish alone is back');
  setBox(win, 'cfg-send-sound', true);
  assert.deepStrictEqual(await everySoundEvent(page, 3), BOTH, 'both are back');
  // A browser that kept "on" for the one box has both sounds, like
  // one that kept nothing.
  const on = makePage({stored: {[OLD_KEY]: 'on'}, running: false});
  assert.deepStrictEqual(boxes(on.win), [true, true]);
  assert.deepStrictEqual(await everySoundEvent(on, 1), BOTH, 'an old "on"');
  // A choice made for a sound since holds over the one box.
  const tone = makePage({stored: {[OLD_KEY]: 'off', [SEND_KEY]: 'on'}, running: false});
  assert.deepStrictEqual(boxes(tone.win), [true, false]);
  assert.deepStrictEqual(await everySoundEvent(tone, 1), ONLY_SENT);
  const noChime = makePage({stored: {[OLD_KEY]: 'on', [FINISH_KEY]: 'off'}, running: false});
  assert.deepStrictEqual(boxes(noChime.win), [true, false]);
});

testInTurn('a project has its say on each sound apart; one saved with the one box keeps it for both', async () => {
  const page = makePage({running: false});
  const {win} = page;
  // This browser plays both sounds.  A project that turns one off
  // leaves the other to the browser.
  assert.deepStrictEqual(await soundsInProject(page, 'no-tone', 1), ONLY_RECEIVED);
  assert.deepStrictEqual(await soundsInProject(page, 'no-chime', 2), ONLY_SENT);
  assert.deepStrictEqual(await soundsInProject(page, 'quiet', 3), []);
  assert.deepStrictEqual(
    await soundsInProject(page, 'old-quiet', 4),
    [],
    'BUG - a project silenced with the one box sounds again',
  );
  assert.deepStrictEqual(
    await soundsInProject(page, 'old-quiet-tone', 5),
    ONLY_SENT,
    'a box of its own, set since, holds over the one box',
  );
  // "Message sent" unticked here: a project that says nothing about
  // that sound does not bring it back.
  setBox(win, 'cfg-send-sound', false);
  assert.deepStrictEqual(await soundsInProject(page, 'plain', 6), ONLY_RECEIVED);
  assert.deepStrictEqual(
    await soundsInProject(page, 'chime', 7),
    ONLY_RECEIVED,
    'BUG - a project\u2019s box for the finish defeated the mute of "sent"',
  );
  assert.deepStrictEqual(await soundsInProject(page, 'no-chime', 8), []);
  // Both unticked here: a project's own box asks for its sound alone,
  // and one given the sounds with the one box keeps both.
  setBox(win, 'cfg-finish-sound', false);
  assert.deepStrictEqual(await soundsInProject(page, 'plain', 9), []);
  assert.deepStrictEqual(await soundsInProject(page, 'tone', 10), ONLY_SENT);
  assert.deepStrictEqual(await soundsInProject(page, 'chime', 11), ONLY_RECEIVED);
  assert.deepStrictEqual(await soundsInProject(page, 'loud', 12), BOTH);
  assert.deepStrictEqual(
    await soundsInProject(page, 'old-loud', 13),
    BOTH,
    'a project given the sounds with the one box keeps both',
  );
});

testInTurn('a project\u2019s own sound for each, at its own volume, is what its chats play; a sound this page has not got is this browser\u2019s', async () => {
  const page = makePage({running: false});
  const {played} = page;
  const volumes = () => played.map(p => p.volume);
  // This browser plays the classic sounds, as loud as the clips are.
  assert.deepStrictEqual(await everySoundEvent(page, 1), BOTH);
  assert.deepStrictEqual(volumes(), [1, 1, 1, 1]);
  // A project that names a sound for each, and a volume.
  assert.deepStrictEqual(
    await soundsInProject(page, 'bell', 2),
    [POP_URL, BELL_URL, POP_URL, BELL_URL],
  );
  assert.deepStrictEqual(volumes(), [0.3, 0.3, 0.3, 0.3]);
  // A sound a newer page offers is no say on the sound; the volume,
  // silent here, is the project's all the same.
  assert.deepStrictEqual(await soundsInProject(page, 'gong', 3), BOTH);
  assert.deepStrictEqual(volumes(), [0, 0, 0, 0]);
  // No project: this browser's again.
  assert.deepStrictEqual(await soundsInProject(page, '', 4), BOTH);
  assert.deepStrictEqual(volumes(), [1, 1, 1, 1]);
});

/** The clips *played* sounded: [its URL, how loud] of each. */
function sounded(played) {
  return played.map(p => [p.src, p.volume]);
}

/**
 * The user of `win` is away from its window, which has not the focus,
 * in a browser that lets this site notify them.  jsdom has no
 * `Notification`: this one records what the system is given to show.
 *
 * @returns {Array<Array<string>>} [title, text, tag] of each notification, as the page raises them.
 */
function goAway(win) {
  const raised = [];
  win.Notification = function Notification(title, options) {
    raised.push([title, options.body, options.tag]);
  };
  win.Notification.permission = 'granted';
  win.document.hasFocus = () => false;
  return raised;
}

testInTurn('a new chat sounds as the project picked for it has it, unless its first task goes to a registered machine: that chat is in no project, for its sounds and for what the system tells of it', async () => {
  // The project picked in the header is the one the first task names.
  const local = makePage({running: false});
  putChatInProject(local.win, '');
  pickProject(local.win, 'bell');
  await typeAndSend(local.win, 'fix the build');
  assert.strictEqual(ofType(local.posted, 'submit')[0].projectId, 'bell');
  assert.deepStrictEqual(sounded(local.played), [[POP_URL, 0.3]]);
  // A registered machine picked after a project that has neither a
  // sound nor a question told: the tab keeps the pick for a task of
  // this machine, and the task sent names none.  This browser has the
  // sounds, and a question told on the desktop too.
  const {win, posted, played, tabId} = makePage({
    stored: {kissDesktopNotices: 'on'},
    running: false,
  });
  putChatInProject(win, '');
  send(win, {type: 'machines', machines: MACHINES, checkedAt: 1});
  pickProject(win, 'hush');
  harness.pickMachine(win, 'gpu-box');
  await typeAndSend(win, 'fix the build');
  const submit = ofType(posted, 'submit')[0];
  assert.deepStrictEqual([submit.machine, 'projectId' in submit], ['gpu-box', false]);
  assert.deepStrictEqual(
    sounded(played),
    [[SEND_URL, 1]],
    'BUG - a task that names no project was sent as the project picked before its machine has it',
  );
  // What that task asks is no question of the project either: it
  // sounds, and the system tells a user who is away of it.
  const raised = goAway(win);
  ask(win, tabId, 'Which branch?', 'q-1');
  assert.deepStrictEqual(sounded(played), [[SEND_URL, 1], [URL, 1]]);
  assert.deepStrictEqual(raised, [
    ['Chat asks a question', 'new chat: Which branch?', 'kiss-chat-' + tabId],
  ]);
  // Where the pages of the browser agree by Web Locks (which jsdom
  // has not got: this one answers when the test says), the browser
  // tells of the other pages later.  A user back at the window by then
  // is told nothing; one still away is (P261-4).
  const answers = [];
  Object.defineProperty(win.navigator, 'locks', {
    configurable: true,
    value: {
      query: () => new Promise(resolve => answers.push(resolve)),
      request: (name, options, granted) => Promise.resolve(granted({name})),
    },
  });
  const askLate = async (id, back) => {
    send(win, {type: 'askUserDone', tabId});
    ask(win, tabId, 'And the tests?', id);
    win.document.hasFocus = () => back;
    answers.pop()({held: []});
    await new Promise(resolve => setTimeout(resolve, 0));
    win.document.hasFocus = () => false;
  };
  await askLate('q-2', true);
  assert.strictEqual(raised.length, 1, 'BUG - a user back at the window was told on the desktop');
  await askLate('q-3', false);
  assert.strictEqual(raised.length, 2, 'a user still away is told');
});

testInTurn('what a sub-agent asks, and the answer to it, sound as the project of the chat it works for has them, and the system tells a user who is away of the question as that project has it', async () => {
  // This browser has a question told on the desktop too, and its user
  // is away from the window whenever the sub-agent asks.
  const page = makePage({stored: {kissDesktopNotices: 'on'}, running: false});
  const {win, posted, played, tabId} = page;
  const raised = goAway(win);
  startTask(win, tabId);
  putChatInProject(win, 'bell');
  // The question reaches the page before the daemon has said which
  // chat the sub-agent's tab shows: its parent's.
  const subTabId = spawnSubagent(page, tabId, 'child-task', 'sub 1', 0);
  ask(win, subTabId, 'Overwrite?', 'q-1');
  await typeAndSend(win, 'yes');
  assert.strictEqual(ofType(posted, 'userAnswer')[0].tabId, subTabId);
  assert.deepStrictEqual(
    sounded(played),
    [[BELL_URL, 0.3], [POP_URL, 0.3]],
    'BUG - a sub-agent\u2019s question sounded as one of a chat in no project',
  );
  // That project has no say on what is told: the browser's choice.
  const once = [['Chat asks a question', '1. sub 1: Overwrite?', 'kiss-chat-' + subTabId]];
  assert.deepStrictEqual(raised, once);
  // A project that has neither a sound nor a question told keeps its
  // sub-agents silent, and what they ask from the system.
  send(win, {type: 'askUserDone', tabId: subTabId});
  putChatInProject(win, 'hush');
  ask(win, subTabId, 'And the tests?', 'q-2');
  await typeAndSend(win, 'those too');
  assert.strictEqual(ofType(posted, 'userAnswer').length, 2, 'the answer is sent');
  assert.strictEqual(played.length, 2, 'the project turned them off: ' + JSON.stringify(played));
  assert.deepStrictEqual(
    raised,
    once,
    'BUG - a sub-agent\u2019s question was told as one of a chat in no project',
  );
});

// ---- The notices of the chats ---------------------------------------------
// A chat that finishes or fails while the user looks at another one is
// told in a notice of the page: which chats tell what is the browser's
// choice (the Settings sheet's "Notifications"), and their project's
// where it has a say.  A chat that asks a question takes the screen,
// and its Question panel is its notice there: the box of the question
// is about the notification of the system, which "Also notify on the
// desktop" adds to whatever is told.  That one needs a browser's own
// Notification, which jsdom has not got: here the two boxes change
// nothing but what is kept, and tests/webapp/test_chat_sounds_live.py
// sees the notification in Chromium.  Which project has its say on
// the one of a question needs no browser: the tests of the registered
// machine and of the sub-agent, above, give the page a recording
// Notification (goAway).

const NOTICE_KEYS = ['kissNotifyFinished', 'kissNotifyQuestion', 'kissDesktopNotices'];
const NOTICE_BOXES = ['cfg-notify-finished', 'cfg-notify-question', 'cfg-notify-desktop'];

/**
 * A page with two chats: a task named "fix the build" of chat "c1"
 * runs in the tab `tabId`, and the user is at work in the other one,
 * `shown`, which is on screen.  `opts` are makePage's.
 */
function twoChats(opts) {
  const page = makePage(Object.assign({running: false}, opts));
  const {win, posted, tabId} = page;
  startTask(win, tabId);
  send(win, {type: 'setTaskText', text: 'fix the build', tabId});
  win._testApi.createNewTab();
  page.shown = posted.filter(m => m.type === 'newChat').pop().tabId;
  // A key pressed there: the end of a task in the first chat does not
  // pull the user over to it.
  gesture(win, 'keydown');
  return page;
}

/** Another task of chat "c1" starts in its tab, which the user is not looking at. */
function nextTask(page) {
  page.win._testApi.switchToTab(page.shown);
  send(page.win, {type: 'status', running: true, tabId: page.tabId, taskId: 'task-next'});
}

/**
 * The notice `win` shows for the chat of tab *tabId*: [its title, its
 * text, its severity, whether it goes away by itself]; null for none.
 */
function chatNotice(win, tabId) {
  const el = toast(win, 'chat-notice-' + tabId);
  return (
    el && [
      el.querySelector('.kiss-notification-title').textContent,
      el.querySelector('.kiss-notification-message').textContent,
      el.className.replace('kiss-notification kiss-notification-', ''),
      el.dataset.notificationSticky === 'false',
    ]
  );
}

/** The tabs whose chats `win` shows a notice for. */
function noticedChats(win) {
  return Array.from(win.document.querySelectorAll('[data-notification-id]'))
    .map(el => el.dataset.notificationId)
    .filter(id => id.startsWith('chat-notice-'))
    .map(id => id.slice('chat-notice-'.length));
}

/** Dismiss the notice `win` shows for the chat of tab *tabId*. */
function dismissNotice(win, tabId) {
  harness.click(
    win,
    toast(win, 'chat-notice-' + tabId).querySelector('.kiss-notification-close'),
  );
}

testInTurn('a chat that finishes or fails behind the one on screen is told in a notice that shows it; the one on screen is not', async () => {
  const page = twoChats();
  const {win, played, tabId, shown} = page;
  const onScreen = () => win._testApi.getActiveTabId();
  // The chat on screen finishes: that is seen, and heard.
  send(win, {type: 'status', running: true, tabId: shown, taskId: 'task-2'});
  send(win, {type: 'task_done', success: true, tabId: shown});
  assert.deepStrictEqual([noticedChats(win), played.length], [[], 1]);
  // The one behind it finishes: a notice names it, which goes away by
  // itself, and the user stays where they are.
  send(win, {type: 'task_done', success: true, tabId, chatId: 'c1'});
  assert.deepStrictEqual(chatNotice(win, tabId), ['Chat finished', 'fix the build', 'info', true]);
  assert.deepStrictEqual([onScreen(), played.length], [shown, 2]);
  // A chat has one notice, its latest: its next task fails, by its own
  // word (`success: false`)...
  nextTask(page);
  send(win, {type: 'task_done', success: false, tabId, chatId: 'c1'});
  assert.deepStrictEqual(chatNotice(win, tabId), ['Chat failed', 'fix the build', 'warning', true]);
  assert.deepStrictEqual(noticedChats(win), [tabId]);
  // The button of the notice shows the chat, and the notice goes.
  harness.click(win, toastButton(toast(win, 'chat-notice-' + tabId), 'Show chat'));
  assert.deepStrictEqual([onScreen(), noticedChats(win)], [tabId, []]);
  // ...or with an error, which is told in silence: the sound is for a
  // task that finished.
  nextTask(page);
  send(win, {type: 'task_error', tabId, chatId: 'c1'});
  assert.deepStrictEqual(chatNotice(win, tabId), ['Chat failed', 'fix the build', 'warning', true]);
  assert.strictEqual(played.length, 3, 'the finishes sounded: ' + JSON.stringify(played));
  // A task the user did not look at since they sent it takes the
  // screen when it ends: there is nothing left to tell.
  dismissNotice(win, tabId);
  win._testApi.switchToTab(tabId);
  await typeAndSend(win, 'and mind the tests');
  nextTask(page);
  send(win, {type: 'task_done', success: true, tabId, chatId: 'c1'});
  assert.deepStrictEqual([onScreen(), noticedChats(win)], [tabId, []]);
});

test('a task the user stopped, one a shutdown interrupted, and an end that is not the user\u2019s own task\u2019s are not told; neither is a chat this page has no tab for', () => {
  const page = twoChats();
  const {win, played, tabId} = page;
  for (const type of ['task_stopped', 'task_interrupted']) {
    send(win, {type, tabId, chatId: 'c1'});
    nextTask(page);
  }
  // The end of a sub-agent's task (the daemon's word, or the tab's
  // own), the copy of an end sent to a tab that views the task, and
  // the end of a run that cron started: each ends in silence, and
  // untold, also when it fails.
  for (const mark of ['subagent', 'viewer', 'cron']) {
    send(win, {type: 'task_done', success: true, tabId, chatId: 'c1', [mark]: true});
    nextTask(page);
    send(win, {type: 'task_error', tabId, chatId: 'c1', [mark]: true});
    nextTask(page);
  }
  win._testApi.switchToTab(tabId);
  const subTabId = spawnSubagent(page, tabId, 'child-task', 'sub 1', 0);
  win._testApi.switchToTab(page.shown);
  send(win, {type: 'status', running: true, tabId: subTabId, taskId: 'child-task'});
  send(win, {type: 'task_error', tabId: subTabId});
  assert.deepStrictEqual([noticedChats(win), played.length], [[], 0]);
  // The end of a task whose tab was closed, or that was launched on
  // another device, sounds; a notice would name a tab, and has none.
  send(win, {type: 'task_done', success: true, tabId: 'not-a-tab-here', chatId: 'c1'});
  send(win, {type: 'task_error', tabId: 'not-a-tab-here', chatId: 'c1'});
  assert.deepStrictEqual([noticedChats(win), played.length], [[], 1]);
  // The user's own task, the one of the sub-agent's parent, is told.
  send(win, {type: 'task_done', success: true, tabId, chatId: 'c1'});
  assert.deepStrictEqual(noticedChats(win), [tabId]);
});

/**
 * Chat "c1" asks *question* behind the chat on screen, and is answered.
 *
 * @returns {Array} [the chat on screen once it is asked, the chats the window shows a notice for].
 */
function askBehind(page, question, id) {
  const {win, tabId} = page;
  win._testApi.switchToTab(page.shown);
  ask(win, tabId, question, id);
  const shows = [win._testApi.getActiveTabId(), noticedChats(win)];
  send(win, {type: 'askUserDone', tabId});
  return shows;
}

test('a question asked behind the chat on screen takes the screen, where its Question panel is the whole notice: the window stacks no notice over it, however long the question and whatever the chat\u2019s project says', () => {
  const page = twoChats();
  const {win, tabId} = page;
  const QUIET = [tabId, []];
  assert.deepStrictEqual(askBehind(page, 'Which branch?', 'q-1'), QUIET);
  // What is left to tell of a question is for a user who is away from
  // the window, by the notification of the system.  The chat's project
  // asks for it here, in a browser that has none:
  // tests/webapp/test_chat_sounds_live.py reads it in Chromium, and
  // how a long question begins there (its first 140 characters as a
  // user counts them; by code points where the browser cannot tell
  // where a character ends).
  putChatInProject(win, 'told');
  const family = '\u{1F468}\u200D\u{1F469}\u200D\u{1F467}';
  assert.deepStrictEqual(askBehind(page, family.repeat(200), 'q-2'), QUIET);
  delete win.Intl.Segmenter;
  assert.deepStrictEqual(askBehind(page, family.repeat(200), 'q-3'), QUIET);
});

/** Whether the boxes of the Settings sheet's "Notifications" are ticked: [finished, question, desktop]. */
function noticeBoxes(win) {
  return NOTICE_BOXES.map(id => win.document.getElementById(id).checked);
}

/**
 * Task *n* of chat "c1" finishes behind the chat on screen, the next
 * one fails there, and the one after it asks a question.
 *
 * @returns {Array<string>} The titles of the notices that told of them, in order.
 */
function endAndAsk(page, n) {
  const {win, tabId} = page;
  const titles = [];
  const told = () => {
    if (!chatNotice(win, tabId)) return;
    titles.push(chatNotice(win, tabId)[0]);
    dismissNotice(win, tabId);
  };
  nextTask(page);
  send(win, {type: 'task_done', success: true, tabId, chatId: 'c1'});
  told();
  nextTask(page);
  send(win, {type: 'task_error', tabId, chatId: 'c1'});
  told();
  nextTask(page);
  ask(win, tabId, 'Go on?', 'q-' + n);
  told();
  send(win, {type: 'askUserDone', tabId});
  return titles;
}

// What the window tells of the three: the question has its panel.
const ALL_TOLD = ['Chat finished', 'Chat failed'];

test('the boxes of "Notifications" say what the chats tell of in the window; a chat\u2019s project has its say; the box of the question changes nothing there', () => {
  const page = twoChats();
  const {win} = page;
  assert.deepStrictEqual(noticeBoxes(win), [true, true, false], 'a browser that has made no choice');
  assert.deepStrictEqual(endAndAsk(page, 1), ALL_TOLD);
  // "Notify when a chat finishes" is the box of one that failed too.
  setBox(win, 'cfg-notify-finished', false);
  assert.deepStrictEqual(endAndAsk(page, 2), []);
  // The project of the chat asks for them, here with the notification
  // of the system, which this browser has not got; one that says
  // nothing follows the browser.
  putChatInProject(win, 'told');
  assert.deepStrictEqual(endAndAsk(page, 3), ALL_TOLD);
  putChatInProject(win, 'plain');
  assert.deepStrictEqual(endAndAsk(page, 4), []);
  // Ticked here: a project that turns it off keeps its chats untold.
  setBox(win, 'cfg-notify-finished', true);
  assert.deepStrictEqual(endAndAsk(page, 5), ALL_TOLD);
  putChatInProject(win, 'untold');
  assert.deepStrictEqual(endAndAsk(page, 6), []);
  // "Notify when a chat asks a question" clear: the chats that end are
  // told as before.
  putChatInProject(win, 'plain');
  setBox(win, 'cfg-notify-question', false);
  assert.deepStrictEqual(endAndAsk(page, 7), ALL_TOLD);
});

test('"Notifications" in the Settings sheet: each box is kept per browser, is there at the next visit and follows the other pages; a browser without notifications of the system says so', () => {
  const {win} = makePage({running: false});
  const kept = w => NOTICE_KEYS.map(key => w.localStorage.getItem(key));
  const desktop = w => {
    const status = w.document.getElementById('cfg-notify-desktop-status');
    return [
      w.document.getElementById('cfg-notify-desktop').disabled,
      status.hidden ? '' : status.textContent,
    ];
  };
  const NONE = [true, 'This browser has no notifications of the system.'];
  assert.deepStrictEqual([noticeBoxes(win), kept(win)], [[true, true, false], [null, null, null]]);
  assert.deepStrictEqual(desktop(win), NONE);
  setBox(win, 'cfg-notify-finished', false);
  assert.deepStrictEqual(kept(win), ['off', null, null], 'the choice for that box alone');
  setBox(win, 'cfg-notify-question', false);
  setBox(win, 'cfg-notify-finished', true);
  assert.deepStrictEqual([noticeBoxes(win), kept(win)], [[true, false, false], ['on', 'off', null]]);
  // The subpanel says the same when it is unfolded.
  const toggle = win.document.getElementById('notifications-toggle');
  harness.click(win, toggle);
  assert.strictEqual(toggle.getAttribute('aria-expanded'), 'true');
  assert.deepStrictEqual([noticeBoxes(win), desktop(win)], [[true, false, false], NONE]);
  // The next visit, in a browser where "Also notify on the desktop"
  // was ticked, and another page of the browser.
  const again = makePage({
    stored: {kissNotifyFinished: 'off', kissDesktopNotices: 'on'},
    running: false,
  });
  assert.deepStrictEqual(noticeBoxes(again.win), [false, true, true]);
  otherPageStores(again.win, 'kissNotifyFinished', 'on');
  otherPageStores(again.win, 'kissNotifyQuestion', 'off');
  otherPageStores(again.win, 'kissDesktopNotices', 'off');
  assert.deepStrictEqual(noticeBoxes(again.win), [true, false, false]);
  // A page that cannot use its storage does what its user chose for
  // as long as it lives.
  const opaque = twoChats({url: null});
  assert.throws(() => opaque.win.localStorage.getItem('kissNotifyFinished'));
  assert.deepStrictEqual(noticeBoxes(opaque.win), [true, true, false]);
  assert.deepStrictEqual(endAndAsk(opaque, 1), ALL_TOLD);
  setBox(opaque.win, 'cfg-notify-finished', false);
  assert.deepStrictEqual(noticeBoxes(opaque.win), [false, true, false]);
  assert.deepStrictEqual(endAndAsk(opaque, 2), []);
});

/** Open the Projects page of `win` on the panel of a new project. */
function openNewProject(win) {
  harness.click(win, win.document.getElementById('projects-row'));
  harness.click(win, win.document.querySelector('.projects-new-btn'));
}

/** The control of the project setting *key* in the panel of the new project. */
function newProjectField(win, key) {
  return win.document.querySelector('.projects-new-slot [data-setting="' + key + '"]');
}

/**
 * What the panel of the new project shows for the chat sounds and
 * the notices of the chats: the boxes that are ticked, the sound each
 * list shows ("sent", "finished") and where the volume stands.
 */
function newProjectShows(win) {
  const boxes = ['send_sound', 'finish_sound', 'notify_finished', 'notify_question', 'notify_desktop'];
  return {
    ticked: boxes.filter(key => newProjectField(win, key).checked),
    sounds: ['send_sound_choice', 'finish_sound_choice'].map(
      key => newProjectField(win, key).value,
    ),
    volume: newProjectField(win, 'sound_volume').value,
  };
}

/** Press the button that plays the sound of "Chat finished" in the panel of the new project. */
function tryFinishSound(win) {
  harness.click(
    win,
    win.document.querySelector(
      '.projects-new-slot .project-sound-preview[data-sound="finish_sound"]',
    ),
  );
}

test('the Projects page shows a new project this browser\u2019s choices for the chat sounds and the notices, as they are now, and plays a sound of its lists as loud as its slider says', () => {
  const {win, played} = makePage({
    scripts: ['kissSounds.js', 'projects.js'],
    stored: {kissDesktopNotices: 'on'},
    running: false,
  });
  setBox(win, 'cfg-send-sound', false);
  openNewProject(win);
  assert.deepStrictEqual(newProjectShows(win), {
    ticked: ['finish_sound', 'notify_finished', 'notify_question', 'notify_desktop'],
    sounds: ['classic', 'classic'],
    volume: '100',
  });
  // What the user changes in the Settings sheet meanwhile, the panel
  // shows at once: Save tells a project's own choice from these.
  setBox(win, 'cfg-send-sound', true);
  const list = win.document.getElementById('cfg-finish-sound-choice');
  list.value = 'bell';
  list.dispatchEvent(new win.Event('change', {bubbles: true}));
  const slider = win.document.getElementById('cfg-sounds-volume');
  slider.value = '45';
  slider.dispatchEvent(new win.Event('input', {bubbles: true}));
  setBox(win, 'cfg-notify-finished', false);
  otherPageStores(win, 'kissDesktopNotices', 'off');
  assert.deepStrictEqual(newProjectShows(win), {
    ticked: ['send_sound', 'finish_sound', 'notify_question'],
    sounds: ['classic', 'bell'],
    volume: '45',
  });
  tryFinishSound(win);
  assert.deepStrictEqual(played.map(p => [p.src, p.volume, p.playCalls]), [[BELL_URL, 0.45, 1]]);
  // A page without the script of the sounds has no box to clear, no
  // sound to list and none to play.
  const bare = makePage({scripts: ['projects.js'], running: false});
  openNewProject(bare.win);
  assert.deepStrictEqual(newProjectShows(bare.win), {
    ticked: ['send_sound', 'finish_sound', 'notify_finished', 'notify_question'],
    sounds: ['', ''],
    volume: '100',
  });
  tryFinishSound(bare.win);
  assert.strictEqual(bare.played.length, 0);
});

// Audit 2026-12-13 (W1-7): the start of a deferred clip that gave no
// outcome held the ones queued behind it for ever.  A play() that
// threw was swallowed, and nothing bounded a start whose speaker never
// answers or whose clip stops loading.
testInTurn('a deferred clip whose start has no outcome passes its turn', async () => {
  // Refused until the page has had a gesture; then `first` is what
  // the play() of the first player built does.
  let allowed = false;
  let first = null;
  const twoDeferred = async () => {
    allowed = false;
    const made = makePage({
      playResult: player => {
        if (!allowed) return Promise.reject(domError('NotAllowedError'));
        return player === made.played[0] ? first() : Promise.resolve();
      },
    });
    send(made.win, {type: 'task_done', success: true, tabId: made.tabId});
    send(made.win, {type: 'status', running: true, tabId: made.tabId, taskId: 'task-2'});
    send(made.win, {type: 'task_done', success: true, tabId: made.tabId});
    await settle();
    return made;
  };
  // Its play() throws: that is its turn, and the second sounds.
  first = () => {
    throw new Error('boom');
  };
  const thrown = await twoDeferred();
  allowed = true;
  gesture(thrown.win, 'pointerdown');
  await settle();
  assert.deepStrictEqual(thrown.played.map(p => p.playCalls), [2, 2], 'the second in turn');
  // Its play() stays pending and the clip takes no step: the turn
  // passes when the wait for it (the page's 10 s timers, kept here) is
  // over; a step of the playback begins that wait again.
  first = () => new Promise(() => {});
  const {win, played} = await twoDeferred();
  const timers = harness.recordTimers(win, 10000);
  const waits = () => timers.filter(t => !t.cleared && !t.fired);
  allowed = true;
  gesture(win, 'pointerdown');
  await settle();
  const [before] = waits();
  played[0].fire('timeupdate');
  assert.deepStrictEqual([played.map(p => p.playCalls), waits().length], [[2, 1], 1]);
  assert.ok(before.cleared, 'the step of the playback ends the wait begun with the start');
  // What is heard of each player: its starts, whether it still has
  // its clip (a player that is over has none), its pauses.
  const heard = () => played.map(p => [p.playCalls, p.src !== '', p.pauseCalls]);
  // The wait of the first is over, and that one alone: the second,
  // which starts in its turn, has a wait of its own from then on.
  harness.fireTimers(timers.slice());
  await settle();
  assert.deepStrictEqual(
    [heard(), waits().length],
    [[[2, false, 1], [2, true, 0]], 1],
    'the second in turn',
  );
  // Nothing more is heard of the first, neither a step of its
  // playback nor its end: the second sounds on, its wait the only one.
  for (const late of ['timeupdate', 'ended']) {
    played[0].fire(late);
    await settle();
    assert.deepStrictEqual(
      [heard(), waits().length],
      [[[2, false, 1], [2, true, 0]], 1],
      `a late ${late} of the first`,
    );
  }
  // The second ends, and its wait.
  played[1].fire('ended');
  await settle();
  assert.deepStrictEqual([heard()[1], waits().length], [[2, false, 1], 0]);
});

inTurn.then(() => report('chatSounds'));
