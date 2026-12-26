// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

'use strict';

// End-to-end page tests for dictation, the composer's mic (#dictate-btn,
// media/voice.js): while it is on, what the user says is sent to the
// daemon for its transcript, with no wake word, and the transcript
// (the words in the language they were said in) is typed at the cursor
// of the text box.  The audio also
// goes to the daemon piece by piece while it is recorded, and the words
// the daemon has made out so far are shown dimmed in the box until the
// transcript replaces them.
//
// jsdom has no microphone and no audio graph, so voice_page_helpers
// supplies them: a microphone the test grants or refuses and processor
// nodes it feeds audio blocks to.  The daemon is the test: it reads what
// the page posts and sends the `voicePartial` and `voiceSpeech` replies.
// Everything else is the real chat.html, main.js and voice.js.
// dictation.coverage.js runs this suite and requires every line of the
// dictation code to be run.
//
// A real browser, with its own microphone and audio graph and a real
// daemon, runs the same code in src/kiss/tests/webapp/test_dictation.py.
// What a real microphone cannot be made to do on demand is tested here
// only: a prompt nobody answers, a device lost in mid-sentence, a
// transcript that never comes, audio that will not start.

const assert = require('assert');
const {
  send,
  twoTabs,
  clickTab,
  stubRaf,
  stubMonaco,
} = require('./simplify2_harness');
const {makeRunner} = require('./ui_antipattern_harness');
const {submits} = require('./attachment_helpers');
const {
  makeVoicePage,
  micBtn,
  settle,
  startMic,
  feed,
  lastProcessor,
  fireTimer,
} = require('./voice_page_helpers');

const windows = [];
const {test, report} = makeRunner({windows});

const SOURCE_URL = {'voice.js': 'dictation-voice.js'};
// One audio block of the fake microphone at its default 16 kHz.
const BLOCK_BYTES = 4096 * 2;

function makePage(opts) {
  const page = makeVoicePage(Object.assign({sourceUrl: SOURCE_URL}, opts));
  windows.push(page.win);
  return page;
}

function dictateBtn(win) {
  return win.document.getElementById('dictate-btn');
}

function taskInput(win) {
  return win.document.getElementById('task-input');
}

/** The utterances the page has sent for a transcript, in order. */
function sent(page) {
  return page.posted.filter(m => m.type === 'voiceTranscribe');
}

/** The pieces of utterances the page has streamed to the daemon, in order. */
function streamed(page) {
  return page.posted.filter(m => m.type === 'voiceStream');
}

/** The daemon's words so far of the utterance tagged `round`. */
function partial(page, round, text) {
  send(page.win, {type: 'voicePartial', round, text});
}

/**
 * The dimmed words shown in the text box, as [the text they follow, the
 * words]; null when none are shown.  The text box is the composer's,
 * or the one whose `overlay` is given.
 */
function shownPreview(
  win,
  overlay = win.document.getElementById('dictation-preview'),
) {
  const words = overlay.querySelector('.dictation-words');
  assert.strictEqual(
    overlay.parentElement.classList.contains('dictating'),
    words !== null,
    'the box is marked while words are shown, and only then',
  );
  if (!words) {
    assert.strictEqual(overlay.textContent, '');
    return null;
  }
  return [overlay.firstChild.textContent, words.textContent];
}

function lastMicCall(page) {
  return page.mic.calls[page.mic.calls.length - 1];
}

function classes(el) {
  return Array.from(el.classList).sort().join(' ');
}

function errorToast(win) {
  return win.document.querySelector(
    '.kiss-notification[data-notification-id="dictation-error"]',
  );
}

/** Turn the mic on with its button and grant it the microphone. */
async function micOn(page) {
  dictateBtn(page.win).click();
  await settle();
  lastMicCall(page).grant();
  await settle();
  assert.ok(
    dictateBtn(page.win).classList.contains('active'),
    `the mic must be listening: ${dictateBtn(page.win).className}`,
  );
}

/**
 * Speak for half a second and fall silent for two: the utterance ends
 * and its audio is sent.  Returns the tag sent with it, which the daemon
 * echoes on its transcript.
 */
function say(page) {
  const proc = lastProcessor(page);
  const before = sent(page).length;
  feed(proc, true, 2);
  feed(proc, false, 8);
  assert.strictEqual(sent(page).length, before + 1, 'the utterance is sent');
  return sent(page)[before].round;
}

/** The daemon's transcript of the utterance tagged `round`. */
function transcript(page, round, text) {
  send(page.win, {type: 'voiceSpeech', text, round});
}

/**
 * A text box of the page's own with its mic button, as the page hands
 * it to window.KissDictation: the words so far are shown in `preview`,
 * which lies with the text box in an element of their own, and the
 * text box may get 60px tall.  `showing` is what the box shows, which
 * a test changes, and `painted` counts how often the page heard that
 * the button was painted.
 */
function ownBox(win) {
  const doc = win.document;
  const wrap = doc.createElement('div');
  const box = {
    button: doc.createElement('button'),
    input: doc.createElement('textarea'),
    preview: doc.createElement('div'),
    showing: 'one',
    painted: 0,
    maxHeight: () => 60,
    owner: () => box.showing,
    place: owner => owner,
    stands: owner => owner === box.showing,
    takes: owner => owner === box.showing,
  };
  wrap.append(box.input, box.preview);
  doc.body.append(wrap, box.button);
  doc.body.addEventListener('kiss-dictation', ev => {
    if (ev.target === box.button) box.painted++;
  });
  return box;
}

/** Turn the mic of the text box `box` on and grant it the microphone. */
async function boxMicOn(page, box) {
  page.win.KissDictation.toggle(box);
  await settle();
  lastMicCall(page).grant();
  await settle();
  assert.strictEqual(classes(box.button), 'active');
}

async function main() {
  await test(
    'the mic needs no wake word: what is said goes to the daemon as plain ' +
      'audio and its transcript is typed at the cursor, unsent',
    async () => {
      const page = makePage();
      const {win} = page;
      const btn = dictateBtn(win);
      const inp = taskInput(win);
      assert.strictEqual(btn.getAttribute('aria-pressed'), 'false');

      btn.click();
      assert.strictEqual(classes(btn), 'dictate-loading toggle-btn');
      assert.strictEqual(btn.getAttribute('aria-pressed'), 'true');
      assert.strictEqual(
        btn.getAttribute('data-tooltip'),
        'Dictation: starting ...',
      );
      await settle();
      assert.strictEqual(page.mic.calls.length, 1, 'the microphone is asked');
      lastMicCall(page).grant();
      await settle();
      assert.strictEqual(classes(btn), 'active toggle-btn');
      assert.ok(/^Dictation on:/.test(btn.getAttribute('data-tooltip')));
      assert.strictEqual(
        page.state.recognizers.length,
        0,
        'no wake-word recognizer is built for dictation',
      );

      // The user has typed, and put the cursor between two words.
      inp.value = 'Hello world';
      inp.setSelectionRange(5, 5);
      // Five quiet blocks, of which the last two (0.5 s) lead the
      // utterance in; two loud ones; two seconds of silence end it.
      const proc = lastProcessor(page);
      const output = feed(proc, false, 5);
      assert.ok(output[0] > 0, 'the audio sink is kept awake');
      assert.strictEqual(sent(page).length, 0, 'silence sends nothing');
      assert.strictEqual(streamed(page).length, 0);
      feed(proc, true, 2);
      assert.strictEqual(classes(btn), 'active dictate-hearing toggle-btn');
      // The daemon gets the audio while it is spoken: the lead-in with
      // the first loud block, then each block as it comes.
      assert.deepStrictEqual(
        streamed(page).map(m => Buffer.from(m.audio, 'base64').length),
        [3 * BLOCK_BYTES, BLOCK_BYTES],
      );
      feed(proc, false, 8);
      assert.strictEqual(
        classes(btn),
        'active dictate-transcribing toggle-btn',
      );

      assert.strictEqual(sent(page).length, 1);
      const request = sent(page)[0];
      assert.deepStrictEqual(
        Object.keys(request).sort(),
        ['audio', 'dictation', 'round', 'type'],
        'no wake-word field: the daemon writes it all down',
      );
      assert.strictEqual(
        request.dictation,
        true,
        'marked as dictation, so the daemon cuts no wake word from it',
      );
      assert.strictEqual(typeof request.round, 'number');
      assert.strictEqual(
        Buffer.from(request.audio, 'base64').length,
        (2 + 2 + 8) * BLOCK_BYTES,
        'the lead-in, the speech and the closing silence',
      );
      assert.strictEqual(streamed(page).length, 10);
      assert.deepStrictEqual(
        streamed(page).map(m => Object.keys(m).sort().join() + m.round),
        Array(10).fill('audio,round,type' + request.round),
        'under the tag of the utterance they are pieces of',
      );
      assert.ok(
        Buffer.concat(
          streamed(page).map(m => Buffer.from(m.audio, 'base64')),
        ).equals(Buffer.from(request.audio, 'base64')),
        'the pieces are the utterance',
      );

      transcript(page, request.round, '  big  ');
      assert.strictEqual(inp.value, 'Hello big world');
      assert.strictEqual(inp.selectionStart, 9, 'the cursor follows the words');
      assert.strictEqual(inp.selectionEnd, 9);
      assert.strictEqual(classes(btn), 'active toggle-btn');
      assert.strictEqual(submits(page.posted).length, 0, 'nothing is sent');
    },
  );

  await test(
    'utterances are typed in the order they were spoken, over the ' +
      'selection; one with no words types nothing',
    async () => {
      const page = makePage();
      const {win} = page;
      const btn = dictateBtn(win);
      const inp = taskInput(win);
      await micOn(page);
      const first = say(page);
      const second = say(page);
      const third = say(page);
      assert.notStrictEqual(first, second);
      assert.strictEqual(classes(btn), 'active dictate-transcribing toggle-btn');

      transcript(page, first, 'Fix the bug now');
      assert.strictEqual(inp.value, 'Fix the bug now');
      transcript(page, second, '   ');
      assert.strictEqual(inp.value, 'Fix the bug now', 'no words, no typing');
      assert.ok(
        btn.classList.contains('dictate-transcribing'),
        'the third transcript is still awaited',
      );
      // The user selects "bug": the next words replace it.
      inp.setSelectionRange(8, 11);
      transcript(page, third, 'crash');
      assert.strictEqual(inp.value, 'Fix the crash now');
      assert.strictEqual(classes(btn), 'active toggle-btn');
      // A transcript that answers no utterance of this page is refused.
      transcript(page, third, 'again');
      transcript(page, undefined, 'untagged');
      assert.strictEqual(inp.value, 'Fix the crash now');
      assert.strictEqual(submits(page.posted).length, 0);
    },
  );

  await test(
    'the words made out so far are shown dimmed where the transcript will ' +
      'be typed, follow the caret, and are no part of the text',
    async () => {
      const page = makePage();
      const {win} = page;
      const inp = taskInput(win);
      await micOn(page);
      const proc = lastProcessor(page);
      inp.value = 'Hello';
      inp.setSelectionRange(5, 5);
      feed(proc, true, 2);
      const round = streamed(page)[0].round;
      assert.strictEqual(shownPreview(win), null, 'nothing is made out yet');

      partial(page, round, 'big');
      assert.deepStrictEqual(shownPreview(win), ['Hello ', 'big']);
      partial(page, round, 'big wide world');
      assert.deepStrictEqual(shownPreview(win), ['Hello ', 'big wide world']);
      assert.strictEqual(inp.value, 'Hello', 'the words are not in the text');
      assert.strictEqual(submits(page.posted).length, 0);
      // Words of no utterance of this page, or without a tag, are not shown.
      partial(page, round + 1, 'other');
      partial(page, undefined, 'untagged');
      assert.deepStrictEqual(shownPreview(win), ['Hello ', 'big wide world']);

      // The user puts the caret into the text: the words would lie over
      // what follows it.  They are back when the caret is at the end,
      // and need no blank of their own after one.
      const composer = inp.parentElement;
      inp.setSelectionRange(2, 2);
      fireTimer(page, 120);
      assert.strictEqual(shownPreview(win), null);
      assert.strictEqual(composer.style.minHeight, '', 'no room is kept');
      inp.value = 'Hello you,\n';
      fireTimer(page, 120);
      assert.deepStrictEqual(shownPreview(win), [
        'Hello you,\n',
        'big wide world',
      ]);
      assert.notStrictEqual(composer.style.minHeight, '', 'room for the words');
      assert.strictEqual(inp.style.minHeight, '', 'the text box is not resized');

      // The utterance is over; its words stay until its transcript is typed.
      feed(proc, false, 8);
      assert.strictEqual(sent(page)[0].round, round);
      partial(page, round, 'big wide world today');
      assert.deepStrictEqual(shownPreview(win), [
        'Hello you,\n',
        'big wide world today',
      ]);
      transcript(page, round, 'Big, wide world today.');
      assert.strictEqual(shownPreview(win), null);
      assert.strictEqual(composer.style.minHeight, '');
      assert.strictEqual(inp.value, 'Hello you,\nBig, wide world today.');
      // Words that come after the transcript are not shown.
      partial(page, round, 'late');
      assert.strictEqual(shownPreview(win), null);
      assert.strictEqual(
        page.timers.filter(t => t.ms === 120 && !t.cleared && !t.fired).length,
        0,
        'nothing is laid out again once no words are shown',
      );

      // In an empty box the words start the text.
      inp.value = '';
      feed(proc, true, 2);
      partial(page, streamed(page).pop().round, 'next');
      assert.deepStrictEqual(shownPreview(win), ['', 'next']);
    },
  );

  await test(
    'a knock is not sent; someone who speaks on is cut at a breath after ' +
      '20 s and at 30 s at the latest',
    async () => {
      const page = makePage();
      const btn = dictateBtn(page.win);
      await micOn(page);
      const proc = lastProcessor(page);

      // Two 85 ms blocks of noise, then silence: too short to be speech.
      feed(proc, true, 2, 48000);
      assert.ok(btn.classList.contains('dictate-hearing'));
      feed(proc, false, 24, 48000);
      assert.strictEqual(sent(page).length, 0, 'a knock is not sent');
      assert.strictEqual(streamed(page).length, 0, 'nor streamed');
      assert.strictEqual(classes(btn), 'active toggle-btn');

      // A half-second pause does not end an utterance ...
      feed(proc, true, 40);
      feed(proc, false, 2);
      feed(proc, true, 38);
      assert.strictEqual(sent(page).length, 0, 'under 20 s: no cut');
      // ... until it is 20 s long: then a breath of 0.3 s does.
      feed(proc, false, 1);
      assert.strictEqual(sent(page).length, 0, '0.26 s is no breath');
      feed(proc, false, 1);
      assert.strictEqual(sent(page).length, 1, 'cut at the breath');
      assert.strictEqual(
        Buffer.from(sent(page)[0].audio, 'base64').length,
        (40 + 2 + 38 + 2) * BLOCK_BYTES,
        'the whole utterance, its pause and the breath included',
      );

      // Without a breath the utterance ends at 30 s (118 blocks), and
      // the next block begins another.
      feed(proc, true, 117);
      assert.strictEqual(sent(page).length, 1);
      feed(proc, true, 1);
      assert.strictEqual(sent(page).length, 2, 'cut at 30 s');
      feed(proc, true, 1);
      assert.ok(btn.classList.contains('dictate-hearing'), 'a new utterance');
      assert.notStrictEqual(sent(page)[0].round, sent(page)[1].round);
    },
  );

  await test(
    'turning the mic off sends what was being said and frees the ' +
      'microphone; the transcript is still typed',
    async () => {
      const page = makePage();
      const {win, log} = page;
      const btn = dictateBtn(win);
      await micOn(page);
      feed(lastProcessor(page), true, 2);
      assert.strictEqual(sent(page).length, 0, 'still speaking');

      btn.click();
      assert.strictEqual(sent(page).length, 1, 'what was said is sent');
      assert.deepStrictEqual(log, ['ctx-open', 'track-stopped', 'ctx-closed']);
      assert.strictEqual(lastProcessor(page).onaudioprocess, null);
      assert.strictEqual(classes(btn), 'dictate-transcribing toggle-btn');
      assert.strictEqual(btn.getAttribute('aria-pressed'), 'false');
      assert.ok(/^Dictate:/.test(btn.getAttribute('data-tooltip')));

      transcript(page, sent(page)[0].round, 'last words');
      assert.strictEqual(taskInput(win).value, 'last words');
      assert.strictEqual(classes(btn), 'toggle-btn');

      // Off while silent: nothing more to send.
      await micOn(page);
      btn.click();
      assert.strictEqual(sent(page).length, 1);
      assert.strictEqual(classes(btn), 'toggle-btn');
    },
  );

  await test(
    'a mic turned off before it listens holds nothing: neither a ' +
      'microphone granted late nor an audio context that starts late, ' +
      'and asks for no microphone in place of a chosen one that is gone',
    async () => {
      // Off while the browser still asks for the microphone.
      const asking = makePage();
      const askBtn = dictateBtn(asking.win);
      askBtn.click();
      await settle();
      askBtn.click();
      assert.strictEqual(classes(askBtn), 'toggle-btn');
      lastMicCall(asking).grant();
      await settle();
      assert.deepStrictEqual(asking.log, ['track-stopped'], 'released at once');
      assert.strictEqual(asking.state.processors.length, 0);

      // Off while the browser keeps the audio suspended (a browser that
      // only has the prefixed audio context, as old Safari).
      const suspended = makePage({
        beforeScripts(win) {
          win.webkitAudioContext = class extends win.AudioContext {
            constructor() {
              super();
              this.state = 'suspended';
            }
            resume() {
              return new Promise(resolve => {
                win.resumeAudio = resolve;
              });
            }
          };
          delete win.AudioContext;
        },
      });
      const btn = dictateBtn(suspended.win);
      btn.click();
      await settle();
      lastMicCall(suspended).grant();
      await settle();
      assert.strictEqual(classes(btn), 'dictate-loading toggle-btn');
      btn.click();
      assert.deepStrictEqual(suspended.log, [
        'ctx-open',
        'track-stopped',
        'ctx-closed',
      ]);
      suspended.win.resumeAudio();
      await settle();
      assert.strictEqual(suspended.state.processors.length, 0);
      assert.strictEqual(classes(btn), 'toggle-btn');
      assert.strictEqual(errorToast(suspended.win), null);

      // Off while the browser looks for the microphone chosen in
      // Settings, which is gone: the default one is not asked for.  A
      // mic that is still on gets it.  (What a real Chromium was asked
      // for, and its own refusal, are in
      // src/kiss/tests/webapp/test_dictation.py.)
      const gone = makePage({
        extraScripts: ['audioPrefs.js'],
        beforeScripts: win =>
          win.localStorage.setItem('kissAudioMic', 'mic-gone'),
      });
      const goneBtn = dictateBtn(gone.win);
      goneBtn.click();
      await settle();
      goneBtn.click();
      lastMicCall(gone).refuse('no such device', 'NotFoundError');
      await settle();
      assert.strictEqual(gone.mic.calls.length, 1, 'asked once');
      assert.strictEqual(errorToast(gone.win), null);
      goneBtn.click();
      await settle();
      lastMicCall(gone).refuse('no such device', 'NotFoundError');
      await settle();
      assert.strictEqual(gone.mic.calls.length, 3, 'the default one');
      lastMicCall(gone).grant();
      await settle();
      assert.strictEqual(classes(goneBtn), 'active toggle-btn');
    },
  );

  await test(
    'a refused microphone turns the mic off and says why and what to do; ' +
      'the next start clears it; a browser with no microphone says so too',
    async () => {
      const page = makePage();
      const {win} = page;
      const btn = dictateBtn(win);
      const remedy =
        'Microphone access was denied. Allow the microphone for this site ' +
        'in the browser settings, then turn dictation on again.';
      btn.click();
      await settle();
      lastMicCall(page).refuse('Permission denied');
      await settle();
      assert.strictEqual(classes(btn), 'dictate-error toggle-btn');
      assert.strictEqual(btn.getAttribute('aria-pressed'), 'false');
      assert.strictEqual(
        btn.getAttribute('data-tooltip'),
        'Dictation error: ' + remedy,
      );
      assert.strictEqual(
        errorToast(win).querySelector('.kiss-notification-message').textContent,
        remedy,
      );
      assert.deepStrictEqual(page.log, [], 'nothing is held');

      // The next start takes the error off the button, and the toast
      // down once it listens.
      btn.click();
      assert.strictEqual(classes(btn), 'dictate-loading toggle-btn');
      assert.ok(errorToast(win), 'still shown while the mic starts');
      await settle();
      lastMicCall(page).grant();
      await settle();
      assert.strictEqual(classes(btn), 'active toggle-btn');
      assert.strictEqual(errorToast(win), null);

      const noMic = makePage({
        beforeScripts(w) {
          Object.defineProperty(w.navigator, 'mediaDevices', {
            configurable: true,
            value: undefined,
          });
        },
      });
      // The page's own text boxes are told so before they offer a mic.
      assert.strictEqual(win.KissDictation.available(), true);
      assert.strictEqual(noMic.win.KissDictation.available(), false);
      const noMicBtn = dictateBtn(noMic.win);
      noMicBtn.click();
      await settle();
      assert.strictEqual(classes(noMicBtn), 'dictate-error toggle-btn');
      assert.ok(
        /^Dictation error: Dictation could not start \(.*\)\. Check the microphone, then turn dictation on again\.$/.test(
          noMicBtn.getAttribute('data-tooltip'),
        ),
        noMicBtn.getAttribute('data-tooltip'),
      );
    },
  );

  await test(
    'a microphone that goes away mid-sentence: what was said is sent, ' +
      'the mic turns off and says why; one that ends later is no news',
    async () => {
      const page = makePage();
      const {win} = page;
      const btn = dictateBtn(win);
      await micOn(page);
      feed(lastProcessor(page), true, 2);
      page.state.tracks[0].end();
      assert.strictEqual(sent(page).length, 1, 'what was said is sent');
      assert.strictEqual(
        classes(btn),
        'dictate-error dictate-transcribing toggle-btn',
      );
      assert.ok(
        btn
          .getAttribute('data-tooltip')
          .includes(
            'the microphone was disconnected or taken by another application',
          ),
      );
      assert.ok(errorToast(win), 'the reason is shown');
      assert.deepStrictEqual(page.log, ['ctx-open', 'track-stopped', 'ctx-closed']);

      // The track of a mic the user turned off ends: nothing to report.
      const off = makePage();
      await micOn(off);
      dictateBtn(off.win).click();
      off.state.tracks[0].end();
      assert.strictEqual(classes(dictateBtn(off.win)), 'toggle-btn');
      assert.strictEqual(errorToast(off.win), null);
    },
  );

  await test(
    'the mic takes the microphone from a voice trigger that is on, and ' +
      'gives it back; what was dictated is typed, never sent',
    async () => {
      const page = makePage({enabled: true});
      const {win} = page;
      await startMic(page);

      dictateBtn(win).click();
      assert.ok(micBtn(win).classList.contains('voice-off'), 'trigger paused');
      assert.deepStrictEqual(
        page.log,
        ['ctx-open', 'track-stopped', 'ctx-closed'],
        'the trigger lets the microphone go',
      );
      assert.strictEqual(
        win.localStorage.getItem('kissVoiceEnabled'),
        '1',
        'the trigger is still on for the user',
      );
      await settle();
      assert.strictEqual(page.mic.calls.length, 2);
      lastMicCall(page).grant();
      await settle();
      assert.ok(dictateBtn(win).classList.contains('active'));
      const round = say(page);
      assert.deepStrictEqual(Object.keys(sent(page)[0]).sort(), [
        'audio',
        'dictation',
        'round',
        'type',
      ]);

      dictateBtn(win).click();
      assert.ok(micBtn(win).classList.contains('voice-loading'), 'trigger back');
      await startMic(page);
      assert.strictEqual(page.mic.calls.length, 3);
      // The voice trigger sends what it hears by itself; dictation does not.
      transcript(page, round, 'dictated words');
      assert.strictEqual(taskInput(win).value, 'dictated words');
      assert.strictEqual(submits(page.posted).length, 0);

      // Another recorder of the page (the red button of Baby TV) takes
      // the microphone from the trigger the same way, and gives it back.
      const hold = on =>
        win.dispatchEvent(new win.CustomEvent('kiss-voice-hold', {detail: on}));
      hold(true);
      assert.ok(micBtn(win).classList.contains('voice-off'), 'trigger paused');
      assert.strictEqual(win.localStorage.getItem('kissVoiceEnabled'), '1');
      // A click on the trigger meanwhile is the user's word for when
      // that recorder is done (on: shown as starting; off again): the
      // trigger asks for no microphone while the other one has it.
      micBtn(win).click();
      assert.ok(micBtn(win).classList.contains('voice-loading'), 'wanted on');
      micBtn(win).click();
      assert.ok(micBtn(win).classList.contains('voice-off'), 'wanted off');
      micBtn(win).click();
      assert.strictEqual(page.mic.calls.length, 3, 'no microphone asked for');
      hold(false);
      assert.ok(micBtn(win).classList.contains('voice-loading'), 'trigger back');
      await startMic(page);
      assert.strictEqual(page.mic.calls.length, 4);

      // One recorder listens at a time: the other recorder takes the
      // microphone from dictation too, live or still asking for it, and
      // the trigger dictation paused waits until it is given back.
      dictateBtn(win).click();
      await settle();
      lastMicCall(page).grant();
      await settle();
      assert.ok(dictateBtn(win).classList.contains('active'));
      hold(true);
      assert.strictEqual(dictateBtn(win).getAttribute('aria-pressed'), 'false');
      assert.ok(micBtn(win).classList.contains('voice-off'), 'still paused');
      await settle();
      assert.strictEqual(page.mic.calls.length, 5, 'no microphone asked for');
      // The mic cannot be turned on meanwhile, at the composer or at a
      // text box of the page's own, and says why.
      dictateBtn(win).click();
      const box = ownBox(win);
      win.KissDictation.toggle(box);
      await settle();
      assert.strictEqual(page.mic.calls.length, 5);
      assert.strictEqual(classes(box.button), 'dictate-error');
      assert.strictEqual(classes(dictateBtn(win)), 'toggle-btn');
      assert.ok(errorToast(win), 'the reason is shown');
      hold(false);
      assert.ok(micBtn(win).classList.contains('voice-loading'), 'trigger back');
      await startMic(page);
      // A mic still asking for the microphone is turned off as well: the
      // microphone granted late is let go.
      dictateBtn(win).click();
      await settle();
      const asked = lastMicCall(page);
      hold(true);
      asked.grant();
      await settle();
      assert.strictEqual(classes(dictateBtn(win)), 'toggle-btn');
      assert.strictEqual(page.mic.calls.length, 7);
      hold(false);
      assert.ok(micBtn(win).classList.contains('voice-loading'), 'trigger back');
    },
  );

  await test(
    'words made out late of an utterance do not take the place of those ' +
      'of the next one',
    async () => {
      const page = makePage();
      const {win} = page;
      await micOn(page);
      const first = say(page);
      feed(lastProcessor(page), true, 2);
      const second = streamed(page)[streamed(page).length - 1].round;
      assert.ok(second > first);
      partial(page, second, 'newer');
      partial(page, first, 'older');
      assert.deepStrictEqual(shownPreview(win), ['', 'newer']);
      transcript(page, first, 'one');
      assert.strictEqual(taskInput(win).value, 'one');
      assert.strictEqual(shownPreview(win)[1], 'newer');
    },
  );

  await test(
    'what is said while the daemon is unreachable is not kept for later: ' +
      'nothing is sent and no transcript is awaited',
    async () => {
      const page = makePage();
      const {win} = page;
      await micOn(page);
      page.setLive(false);
      const proc = lastProcessor(page);
      feed(proc, true, 2);
      feed(proc, false, 8);
      assert.deepStrictEqual(sent(page), []);
      assert.deepStrictEqual(streamed(page), []);
      assert.strictEqual(classes(dictateBtn(win)), 'active toggle-btn');
      assert.strictEqual(shownPreview(win), null);
      page.setLive(true);
      transcript(page, say(page), 'back');
      assert.strictEqual(taskInput(win).value, 'back');
    },
  );

  await test(
    'turning the voice trigger on ends dictation: the trigger takes the ' +
      'microphone and is the one that stays on',
    async () => {
      const page = makePage();
      const {win} = page;
      await micOn(page);
      micBtn(win).click();
      assert.strictEqual(classes(dictateBtn(win)), 'toggle-btn');
      assert.strictEqual(dictateBtn(win).getAttribute('aria-pressed'), 'false');
      assert.strictEqual(win.localStorage.getItem('kissVoiceEnabled'), '1');
      await startMic(page);
      // The trigger's button is its own toggle again.
      micBtn(win).click();
      assert.ok(micBtn(win).classList.contains('voice-off'));
      assert.strictEqual(win.localStorage.getItem('kissVoiceEnabled'), '0');
      assert.strictEqual(classes(dictateBtn(win)), 'toggle-btn');
    },
  );

  await test(
    'a transcript that takes over a minute is given up, and is not typed ' +
      'when it comes after all',
    async () => {
      const page = makePage();
      const {win} = page;
      const btn = dictateBtn(win);
      await micOn(page);
      const round = say(page);
      assert.ok(btn.classList.contains('dictate-transcribing'));
      partial(page, round, 'too');
      assert.deepStrictEqual(shownPreview(win), ['', 'too']);
      fireTimer(page, 60000);
      assert.strictEqual(classes(btn), 'active toggle-btn');
      assert.strictEqual(shownPreview(win), null, 'its words are given up too');
      transcript(page, round, 'too late');
      assert.strictEqual(taskInput(win).value, '');
    },
  );

  await test('words spoken to one chat are not typed into another', async () => {
    const page = makePage();
    const {win} = page;
    const {first, second} = twoTabs(win);
    clickTab(win, first);
    await micOn(page);
    const round = say(page);
    partial(page, round, 'for the');
    assert.deepStrictEqual(shownPreview(win), ['', 'for the']);
    // The user moves to the other chat before the transcript comes: the
    // words are gone with the chat they were said to, and back with it.
    clickTab(win, second);
    assert.strictEqual(shownPreview(win), null, 'not shown in this chat');
    clickTab(win, first);
    assert.deepStrictEqual(shownPreview(win), ['', 'for the']);
    clickTab(win, second);
    transcript(page, round, 'for the first chat');
    assert.strictEqual(taskInput(win).value, '', 'not into this chat');
    clickTab(win, first);
    assert.strictEqual(taskInput(win).value, '', 'the words are dropped');
    // What is said to the chat on screen is typed there.
    transcript(page, say(page), 'typed here');
    assert.strictEqual(taskInput(win).value, 'typed here');
    // A page that names no chat has none to tell apart: what is said
    // there is typed into its text box.
    delete win.kissVoiceOwner;
    transcript(page, say(page), 'and here');
    assert.strictEqual(taskInput(win).value, 'typed here and here');
    assert.strictEqual(submits(page.posted).length, 0);
  });

  await test(
    'the words made out while another chat is on screen are shown when ' +
      'the chat they were said to is back; the mic tells of the ' +
      'transcript it awaits whatever chat is on screen',
    async () => {
      const page = makePage();
      const {win} = page;
      const btn = dictateBtn(win);
      const {first, second} = twoTabs(win);
      clickTab(win, first);
      await micOn(page);
      const proc = lastProcessor(page);
      feed(proc, true, 2);
      const round = streamed(page).pop().round;
      partial(page, round, 'early');
      assert.deepStrictEqual(shownPreview(win), ['', 'early']);
      // The user looks at the other chat while speaking on.
      clickTab(win, second);
      partial(page, round, 'early and latest');
      assert.strictEqual(shownPreview(win), null, 'not shown in this chat');
      fireTimer(page, 120);
      assert.strictEqual(shownPreview(win), null);
      clickTab(win, first);
      assert.deepStrictEqual(shownPreview(win), ['', 'early and latest']);
      feed(proc, false, 8);
      transcript(page, round, 'early and latest words');
      assert.strictEqual(taskInput(win).value, 'early and latest words');
      // The first words of an utterance come while the user is away.
      feed(proc, true, 2);
      const next = streamed(page).pop().round;
      clickTab(win, second);
      partial(page, next, 'said while away');
      assert.strictEqual(shownPreview(win), null);
      feed(proc, false, 8);
      assert.strictEqual(classes(btn), 'active dictate-transcribing toggle-btn');
      clickTab(win, first);
      assert.deepStrictEqual(shownPreview(win), [
        'early and latest words ',
        'said while away',
      ]);
      assert.strictEqual(classes(btn), 'active dictate-transcribing toggle-btn');
    },
  );

  await test(
    'while another text box is dictated into, what was said to the ' +
      'composer is typed only if nothing on screen changes for it: a ' +
      'file shown in place of the chat stays, and the other mic on',
    async () => {
      const page = makePage({
        extraScripts: ['contentContextMenu.js'],
        beforeScripts: w => {
          stubRaf(w);
          stubMonaco(w);
        },
      });
      const {win} = page;
      const api = win._testApi;
      const box = ownBox(win);
      const chat = api.getActiveTabId();
      await micOn(page);
      const first = say(page);
      const second = say(page);
      // A file of the chat is shown in its place, and the mic of a text
      // box beside it takes the microphone.
      send(win, {
        type: 'fileContent',
        tabId: chat,
        path: '/w/a.txt',
        name: 'a.txt',
        content: 'text',
        version: 'v1',
      });
      const file = api.openTabs().find(t => t.contentPath === '/w/a.txt');
      api.switchToTab(file.id);
      assert.ok(win.document.body.classList.contains('content-tab-open'));
      await boxMicOn(page, box);
      feed(lastProcessor(page), true, 2);
      partial(page, streamed(page).pop().round, 'new words');
      const stands = () => {
        assert.strictEqual(api.getActiveTabId(), file.id, 'the file stays');
        assert.strictEqual(taskInput(win).value, '');
        assert.deepStrictEqual(shownPreview(win, box.preview), [
          '',
          'new words',
        ]);
        assert.strictEqual(classes(box.button), 'active dictate-hearing');
      };
      // What comes late for the composer: the words so far, and the
      // transcript, which is dropped rather than typed over the file.
      partial(page, first, 'late');
      stands();
      transcript(page, first, 'late words');
      stands();
      // No other text box is dictated into any more: the chat comes
      // back for the words said to it, as ever.
      win.KissDictation.toggle(box);
      transcript(page, second, 'for the chat');
      assert.strictEqual(api.getActiveTabId(), chat);
      assert.strictEqual(taskInput(win).value, 'for the chat');
    },
  );

  await test(
    "a text box of the page's own is dictated into like the composer " +
      '(window.KissDictation): its button shows the states, the words so ' +
      'far are shown in it and the transcript is typed at its cursor',
    async () => {
      const page = makePage();
      const {win} = page;
      const box = ownBox(win);
      const D = win.KissDictation;
      let typed = 0;
      box.input.addEventListener('input', () => typed++);
      assert.strictEqual(D.on(box), false);
      // The page has the button painted before it is ever pressed.
      D.paint(box);
      assert.strictEqual(classes(box.button), '');
      assert.strictEqual(box.button.getAttribute('aria-pressed'), 'false');
      assert.strictEqual(
        box.button.getAttribute('data-tooltip'),
        'Dictate: speak and your words are typed at the cursor, in the language you speak',
      );
      assert.strictEqual(box.painted, 0, 'the page that paints is told nothing');

      D.toggle(box);
      assert.strictEqual(classes(box.button), 'dictate-loading');
      assert.strictEqual(box.button.getAttribute('aria-pressed'), 'true');
      assert.strictEqual(
        box.button.getAttribute('data-tooltip'),
        'Dictation: starting ...',
      );
      assert.strictEqual(D.on(box), true);
      await settle();
      lastMicCall(page).grant();
      await settle();
      assert.strictEqual(classes(box.button), 'active');
      assert.strictEqual(classes(dictateBtn(win)), 'toggle-btn');
      assert.strictEqual(dictateBtn(win).getAttribute('aria-pressed'), 'false');

      box.input.value = 'Hello world';
      box.input.setSelectionRange(11, 11);
      const proc = lastProcessor(page);
      feed(proc, true, 2);
      assert.strictEqual(classes(box.button), 'active dictate-hearing');
      const round = streamed(page)[0].round;
      // The words need more room than the text box may have.
      Object.defineProperty(box.preview, 'scrollHeight', {value: 90});
      partial(page, round, 'out');
      assert.deepStrictEqual(shownPreview(win, box.preview), [
        'Hello world ',
        'out',
      ]);
      assert.strictEqual(box.preview.parentElement.style.minHeight, '60px');
      assert.strictEqual(shownPreview(win), null, 'not in the composer');
      feed(proc, false, 8);
      assert.strictEqual(classes(box.button), 'active dictate-transcribing');
      assert.strictEqual(sent(page)[0].round, round);
      assert.strictEqual(sent(page)[0].dictation, true);
      const painted = box.painted;
      transcript(page, round, 'out there');
      assert.strictEqual(box.input.value, 'Hello world out there');
      assert.strictEqual(box.input.selectionStart, 21);
      assert.strictEqual(typed, 1, 'the box hears of it as of typing');
      assert.strictEqual(shownPreview(win, box.preview), null);
      assert.strictEqual(taskInput(win).value, '', 'not into the composer');
      assert.strictEqual(submits(page.posted).length, 0, 'nothing is sent');
      assert.strictEqual(classes(box.button), 'active');
      assert.ok(box.painted > painted, 'the page hears of each change');

      D.toggle(box);
      assert.strictEqual(classes(box.button), '');
      assert.strictEqual(box.button.getAttribute('aria-pressed'), 'false');
      assert.strictEqual(D.on(box), false);
      assert.deepStrictEqual(page.log, [
        'ctx-open',
        'track-stopped',
        'ctx-closed',
      ]);
    },
  );

  await test(
    'one text box is dictated into at a time: the mic of another takes ' +
      'the microphone, what was said before is still typed where it was ' +
      'said, and a box turns off no mic but its own',
    async () => {
      const page = makePage();
      const {win} = page;
      const btn = dictateBtn(win);
      const box = ownBox(win);
      const D = win.KissDictation;
      await micOn(page);
      const first = say(page);
      D.stop(box);
      assert.ok(btn.classList.contains('active'), "not that box's mic");

      D.toggle(box);
      assert.strictEqual(classes(btn), 'dictate-transcribing toggle-btn');
      assert.strictEqual(btn.getAttribute('aria-pressed'), 'false');
      assert.deepStrictEqual(page.log, [
        'ctx-open',
        'track-stopped',
        'ctx-closed',
      ]);
      await settle();
      lastMicCall(page).grant();
      await settle();
      assert.strictEqual(classes(box.button), 'active');
      const second = say(page);
      assert.strictEqual(classes(box.button), 'active dictate-transcribing');
      // The words so far are shown where they were said: each text box
      // has its own, and what comes late for the one that lost the
      // microphone changes nothing in the one that has it.
      partial(page, first, 'to the');
      assert.deepStrictEqual(shownPreview(win), ['', 'to the']);
      partial(page, second, 'to the box');
      partial(page, first, 'to the composer');
      assert.deepStrictEqual(shownPreview(win), ['', 'to the composer']);
      assert.deepStrictEqual(shownPreview(win, box.preview), [
        '',
        'to the box',
      ]);
      // Nor do the words that are typed late take the focus from where
      // the user is: the caret alone is put after them.
      box.button.focus();
      transcript(page, first, 'to the composer');
      assert.strictEqual(win.document.activeElement, box.button);
      assert.strictEqual(taskInput(win).selectionStart, 15);
      fireTimer(page, 120);
      assert.strictEqual(shownPreview(win), null);
      assert.deepStrictEqual(shownPreview(win, box.preview), [
        '',
        'to the box',
      ]);
      // The box that is dictated into has the focus with its words.
      transcript(page, second, 'to the box');
      assert.strictEqual(win.document.activeElement, box.input);
      assert.strictEqual(taskInput(win).value, 'to the composer');
      assert.strictEqual(box.input.value, 'to the box');
      assert.strictEqual(classes(btn), 'toggle-btn');

      // The composer's mic takes the microphone back; the box turns its
      // own mic off.
      btn.click();
      assert.strictEqual(classes(box.button), '');
      assert.strictEqual(D.on(box), false);
      await settle();
      lastMicCall(page).grant();
      await settle();
      assert.strictEqual(classes(btn), 'active toggle-btn');
      await boxMicOn(page, box);
      assert.strictEqual(classes(btn), 'toggle-btn');
      D.stop(box);
      assert.strictEqual(classes(box.button), '');
      assert.strictEqual(page.mic.calls.length, 4);
    },
  );

  await test(
    "words said to a text box of the page's own are not typed once it " +
      'shows something else, nor shown meanwhile, from the moment the ' +
      'page says so; what comes late for them changes no other text box',
    async () => {
      const page = makePage();
      const {win} = page;
      const box = ownBox(win);
      await boxMicOn(page, box);
      const round = say(page);
      partial(page, round, 'for one');
      assert.deepStrictEqual(shownPreview(win, box.preview), ['', 'for one']);
      box.showing = 'two';
      fireTimer(page, 120);
      assert.strictEqual(shownPreview(win, box.preview), null);
      box.showing = 'one';
      fireTimer(page, 120);
      assert.deepStrictEqual(shownPreview(win, box.preview), ['', 'for one']);
      // The page says that the box shows something else: no look is
      // waited for, and its mic tells of no transcript that is not for
      // what it shows.  Both are back with what the words were said to.
      assert.strictEqual(classes(box.button), 'active dictate-transcribing');
      const told = box.painted;
      box.showing = 'two';
      win.KissDictation.paint(box);
      assert.strictEqual(shownPreview(win, box.preview), null);
      assert.strictEqual(classes(box.button), 'active');
      box.showing = 'one';
      win.KissDictation.paint(box);
      assert.deepStrictEqual(shownPreview(win, box.preview), ['', 'for one']);
      assert.strictEqual(classes(box.button), 'active dictate-transcribing');
      box.showing = 'two';
      win.KissDictation.paint(box);
      assert.strictEqual(box.painted, told, 'the page that paints is told nothing');
      transcript(page, round, 'for one only');
      assert.strictEqual(classes(box.button), 'active');
      assert.strictEqual(box.input.value, '', 'the words are dropped');
      // What is said to what the box shows now is typed.
      transcript(page, say(page), 'for two');
      assert.strictEqual(box.input.value, 'for two');
      // The box shows something else and is dictated into on.  What
      // comes late for what it showed before takes nothing from the
      // words shown now, and is back with what it was said to.
      const old = say(page);
      partial(page, old, 'old words');
      box.showing = 'three';
      win.KissDictation.paint(box);
      feed(lastProcessor(page), true, 2);
      const live = streamed(page).pop().round;
      partial(page, live, 'live words');
      partial(page, old, 'old words, late');
      const liveWords = ['for two ', 'live words'];
      assert.deepStrictEqual(shownPreview(win, box.preview), liveWords);
      box.showing = 'two';
      win.KissDictation.paint(box);
      assert.deepStrictEqual(shownPreview(win, box.preview), [
        'for two ',
        'old words, late',
      ]);
      box.showing = 'three';
      win.KissDictation.paint(box);
      transcript(page, old, 'for two again');
      assert.deepStrictEqual(shownPreview(win, box.preview), liveWords);
      assert.strictEqual(classes(box.button), 'active dictate-hearing');
      feed(lastProcessor(page), false, 8);
      transcript(page, live, 'for three');
      assert.strictEqual(box.input.value, 'for two for three');
      // The composer is dictated into by now.  What comes late for the
      // box, which shows something else again, takes nothing from the
      // words shown there: neither the words so far nor their transcript.
      const late = say(page);
      box.showing = 'four';
      await micOn(page);
      feed(lastProcessor(page), true, 2);
      partial(page, streamed(page).pop().round, 'current words');
      partial(page, late, 'late words');
      assert.deepStrictEqual(shownPreview(win), ['', 'current words']);
      transcript(page, late, 'late words');
      fireTimer(page, 120);
      assert.deepStrictEqual(shownPreview(win), ['', 'current words']);
      assert.strictEqual(box.input.value, 'for two for three');
    },
  );

  await test(
    "a microphone refused to a text box of the page's own is told at its " +
      'button until dictation is turned on again, wherever; the box that ' +
      'dictates is the one that starts over on another microphone',
    async () => {
      const page = makePage();
      const {win} = page;
      const btn = dictateBtn(win);
      const box = ownBox(win);
      win.KissDictation.toggle(box);
      await settle();
      lastMicCall(page).refuse('Permission denied');
      await settle();
      assert.strictEqual(classes(box.button), 'dictate-error');
      assert.ok(
        /^Dictation error: Microphone access was denied\./.test(
          box.button.getAttribute('data-tooltip'),
        ),
      );
      assert.strictEqual(win.KissDictation.on(box), false);
      assert.strictEqual(classes(btn), 'toggle-btn', 'not at the composer');
      assert.ok(errorToast(win), 'the reason is shown');

      await micOn(page);
      assert.strictEqual(classes(box.button), '');
      assert.strictEqual(
        box.button.getAttribute('data-tooltip'),
        'Dictate: speak and your words are typed at the cursor, in the language you speak',
      );
      assert.strictEqual(errorToast(win), null);

      // The user chooses another microphone in Settings (audioPrefs.js).
      await boxMicOn(page, box);
      win.dispatchEvent(new win.Event('kiss-audio-mic'));
      assert.strictEqual(classes(box.button), 'dictate-loading');
      assert.strictEqual(classes(btn), 'toggle-btn');
      await settle();
      lastMicCall(page).grant();
      await settle();
      assert.strictEqual(classes(box.button), 'active');
      assert.strictEqual(page.mic.calls.length, 4);
    },
  );

  report('dictation');
}

main().catch(e => {
  console.error(e);
  process.exit(1);
});
