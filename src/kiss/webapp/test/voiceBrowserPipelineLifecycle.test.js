// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

'use strict';

// E2E page tests for the async lifecycle of the in-page (browser-mic)
// voice pipeline in voice.js: cancellation while a start is in flight and
// toggle bursts around the microphone request.
//
// Defects being reproduced (each test failed against the pre-fix code):
//  1. Toggling OFF while the pipeline was starting (engine/model still
//     loading) left the button stuck in the loading state, and a pending
//     getUserMedia could still open the microphone.
//  2. A pipeline failure that settled AFTER the user toggled off painted
//     a stale red error over the user's explicit "off".
//  3. ON→OFF→ON bursts weren't tied to the start they began: a stale
//     microphone grant could leave two capture paths running.
//  4. A backgrounded browser tab must keep its microphone: the wake word
//     is listened for even when the tab is not the one on screen.
//
// jsdom provides no speech engine, audio graph, or microphone, so
// voice_page_helpers supplies the window.Vosk / AudioContext /
// mediaDevices the page expects from its embedder (the microphone grant
// and the model load are settled by the test).  Everything else (the
// real voice.js, main.js, DOM, message plumbing) is exercised for real.

const assert = require('assert');
const {makeRunner} = require('./ui_antipattern_harness');
const {setPageVisibility} = require('./simplify2_harness');
const {
  makeVoicePage,
  micBtn,
  settle,
  startPipeline,
  fireTimer,
  VOICE_CFG,
} = require('./voice_page_helpers');

// Every page built; the runner closes them when each test has ended,
// pass or fail, so no armed timer keeps node alive.
const windows = [];
const {test, report} = makeRunner({windows});

/** A chat page with the mic off; see voice_page_helpers.makeVoicePage. */
function makePage(opts) {
  const page = makeVoicePage(opts);
  windows.push(page.win);
  return page;
}

/**
 * Make the page's audio contexts start suspended, as a browser does
 * before a user gesture.  Returns them as they are created, each with the
 * `resolve` / `reject` of its pending resume().
 */
function suspendAudio(win) {
  const Base = win.AudioContext;
  const contexts = [];
  win.AudioContext = class extends Base {
    constructor() {
      super();
      this.state = 'suspended';
      contexts.push(this);
    }
    resume() {
      return new Promise((resolve, reject) =>
        Object.assign(this, {resolve, reject}),
      );
    }
  };
  return contexts;
}

async function main() {
  await test('the mic button injects the vosk bundle and starts the pipeline directly', async () => {
    const {win, mic, model} = makePage({noVosk: true});
    micBtn(win).click();
    assert.ok(
      micBtn(win).classList.contains('voice-loading'),
      `the click must paint loading: ${micBtn(win).className}`,
    );
    const script = win.document.querySelector(
      `script[src=${JSON.stringify(VOICE_CFG.voskSrc)}]`,
    );
    assert.ok(script, 'the vosk bundle must be injected for in-page capture');
    assert.strictEqual(
      mic.calls.length,
      0,
      'no microphone is requested before the engine has loaded',
    );
    // The bundle arrives: the engine loads, then the microphone is asked.
    win.Vosk = {createModel: () => Promise.resolve(model)};
    script.onload();
    await settle();
    assert.strictEqual(mic.calls.length, 1, 'pipeline must request the mic');
    mic.calls[0].grant();
    await settle();
    assert.ok(
      micBtn(win).classList.contains('voice-listening'),
      `pipeline must be live: ${micBtn(win).className}`,
    );
    assert.strictEqual(win.localStorage.getItem('kissVoiceEnabled'), '1');
  });

  await test('a vosk bundle that fails to load leaves no dead script tag behind', async () => {
    const {win, mic, model} = makePage({noVosk: true});
    const selector = `script[src=${JSON.stringify(VOICE_CFG.voskSrc)}]`;
    micBtn(win).click();
    const first = win.document.querySelector(selector);
    assert.ok(first, 'the vosk bundle must be injected');
    first.onerror();
    await settle();
    assert.strictEqual(
      win.document.querySelectorAll(selector).length,
      0,
      'the failed script tag must be removed from the document',
    );
    // The failure turned the mic off: one click is the retry.
    micBtn(win).click();
    assert.ok(
      micBtn(win).classList.contains('voice-loading'),
      `the retry must paint loading: ${micBtn(win).className}`,
    );
    const scripts = win.document.querySelectorAll(selector);
    assert.strictEqual(scripts.length, 1, 'the retry injects exactly one tag');
    assert.notStrictEqual(scripts[0], first, 'the retry uses a fresh tag');
    win.Vosk = {createModel: () => Promise.resolve(model)};
    scripts[0].onload();
    await settle();
    assert.strictEqual(mic.calls.length, 1, 'the retry must request the mic');
  });

  await test('a bundle that runs without giving the page the engine fails the load', async () => {
    // It threw, or a proxy answered with a page: `load` fires all the
    // same, and the load fails like a fetch that failed.
    const {win} = makePage({noVosk: true});
    const selector = `script[src=${JSON.stringify(VOICE_CFG.voskSrc)}]`;
    micBtn(win).click();
    win.Vosk = {};
    win.document.querySelector(selector).onload();
    await settle();
    assert.ok(
      micBtn(win).classList.contains('voice-error'),
      `a bundle without the engine fails the load: ${micBtn(win).className}`,
    );
    assert.strictEqual(win.document.querySelectorAll(selector).length, 0);
    micBtn(win).click(); // retry
    assert.strictEqual(
      win.document.querySelectorAll(selector).length,
      1,
      'the retry injects the bundle again',
    );
  });

  await test('turned off while the bundle loads: the model is never downloaded', async () => {
    const {win, mic, model} = makePage({noVosk: true});
    const selector = `script[src=${JSON.stringify(VOICE_CFG.voskSrc)}]`;
    micBtn(win).click(); // on
    micBtn(win).click(); // off while the bundle is fetched
    let downloads = 0;
    win.Vosk = {
      createModel: () => {
        downloads++;
        return Promise.resolve(model);
      },
    };
    win.document.querySelector(selector).onload();
    await settle();
    assert.strictEqual(downloads, 0, 'no model download after the off click');
    assert.strictEqual(mic.calls.length, 0);
    assert.ok(micBtn(win).classList.contains('voice-off'));
  });

  await test('toggling off while the engine loads settles at off, never stuck loading, mic never opened', async () => {
    const page = makePage({pendingModel: true});
    const {win, mic, log} = page;
    micBtn(win).click(); // on: model pending
    await settle();
    assert.ok(
      micBtn(win).classList.contains('voice-loading'),
      `pipeline should be loading: ${micBtn(win).className}`,
    );
    micBtn(win).click(); // off while the model is still loading
    assert.ok(
      micBtn(win).classList.contains('voice-off'),
      `off click must paint off immediately: ${micBtn(win).className}`,
    );
    page.resolveModel(); // the superseded start now settles
    await settle();
    assert.ok(
      micBtn(win).classList.contains('voice-off'),
      `must stay off after the stale start settles: ${micBtn(win).className}`,
    );
    assert.strictEqual(
      mic.calls.length,
      0,
      'the superseded pipeline must never request the microphone',
    );
    assert.strictEqual(log.filter(e => e === 'ctx-open').length, 0);
  });

  await test('a microphone granted after the off click is released immediately', async () => {
    const {win, mic, log} = makePage();
    micBtn(win).click();
    await settle(); // model resolves, getUserMedia pending
    assert.strictEqual(mic.calls.length, 1, 'pipeline must request the mic');
    micBtn(win).click(); // off while getUserMedia is pending
    mic.calls[0].grant(); // the embedder grants it anyway
    await settle();
    assert.ok(
      log.includes('track-stopped'),
      `the late-granted stream must be stopped: ${JSON.stringify(log)}`,
    );
    assert.strictEqual(log.filter(e => e === 'ctx-open').length, 0);
    assert.ok(micBtn(win).classList.contains('voice-off'));
  });

  await test('a failure settling after the off click paints off, not a stale red error', async () => {
    const {win, mic} = makePage();
    micBtn(win).click();
    await settle();
    micBtn(win).click(); // off while getUserMedia is pending
    mic.calls[0].refuse('Requested device not found');
    await settle();
    const btn = micBtn(win);
    assert.ok(
      !btn.classList.contains('voice-error'),
      `a superseded failure must not paint an error: ${btn.className}`,
    );
    assert.ok(btn.classList.contains('voice-off'));
  });

  await test('a failure of an attempt the user still wants keeps the red error', async () => {
    const {win, mic} = makePage();
    micBtn(win).click();
    await settle();
    mic.calls[0].refuse('Requested device not found');
    await settle();
    const btn = micBtn(win);
    assert.ok(
      btn.classList.contains('voice-error'),
      `a real, current failure must stay visible: ${btn.className}`,
    );
    assert.strictEqual(
      win.localStorage.getItem('kissVoiceEnabled'),
      '0',
      'the failed attempt must clear the persisted intent',
    );
  });

  await test('ON-OFF-ON around a pending microphone: the stale grant is released and exactly one pipeline runs', async () => {
    const {win, mic, log} = makePage();
    micBtn(win).click(); // on: getUserMedia 1 pending after the load
    await settle();
    assert.strictEqual(mic.calls.length, 1);
    micBtn(win).click(); // off
    micBtn(win).click(); // on again: deferred behind the in-flight start
    assert.ok(micBtn(win).classList.contains('voice-loading'));
    mic.calls[0].grant(); // the stale request is granted
    await settle();
    assert.ok(
      log.includes('track-stopped'),
      `the stale stream must be released: ${JSON.stringify(log)}`,
    );
    assert.strictEqual(
      log.filter(e => e === 'ctx-open').length,
      0,
      'the stale grant must not open an audio graph',
    );
    assert.strictEqual(
      mic.calls.length,
      2,
      'exactly one restarted pipeline may request the mic',
    );
    mic.calls[1].grant();
    await settle();
    assert.ok(
      micBtn(win).classList.contains('voice-listening'),
      `the re-enabled pipeline must end live: ${micBtn(win).className}`,
    );
    assert.strictEqual(log.filter(e => e === 'ctx-open').length, 1);
  });

  await test('W10/F2: a microphone request nobody answers times out into the error state; the retry asks again and a late grant to the expired request is released', async () => {
    const page = makePage();
    const {win, mic, log} = page;
    micBtn(win).click(); // on: getUserMedia 1 pending after the load
    await settle();
    assert.strictEqual(mic.calls.length, 1);
    fireTimer(page, 30000); // the permission prompt is never answered
    await settle();
    const btn = micBtn(win);
    assert.ok(
      btn.classList.contains('voice-error'),
      `the stalled request must settle into the error state: ${btn.className}`,
    );
    assert.match(
      btn.getAttribute('data-tooltip') || '',
      /microphone request timed out/,
    );
    assert.strictEqual(win.localStorage.getItem('kissVoiceEnabled'), '0');
    micBtn(win).click(); // the user tries again: busy was cleared
    await settle();
    assert.strictEqual(mic.calls.length, 2, 'the retry must ask for the mic');
    mic.calls[1].grant();
    await settle();
    assert.ok(
      micBtn(win).classList.contains('voice-listening'),
      `the retry must end live: ${micBtn(win).className}`,
    );
    assert.strictEqual(log.filter(e => e === 'track-stopped').length, 0);
    mic.calls[0].grant(); // the browser answers the expired request late
    await settle();
    assert.strictEqual(
      log.filter(e => e === 'track-stopped').length,
      1,
      `the late stream must be released: ${JSON.stringify(log)}`,
    );
    assert.ok(
      micBtn(win).classList.contains('voice-listening'),
      `the live pipeline must be untouched: ${micBtn(win).className}`,
    );
    assert.strictEqual(log.filter(e => e === 'ctx-open').length, 1);
    assert.strictEqual(log.filter(e => e === 'ctx-closed').length, 0);
  });

  await test('W10/F2: OFF then ON around a microphone request nobody answers restarts the pipeline once the request times out', async () => {
    const page = makePage();
    const {win, mic} = page;
    micBtn(win).click(); // on: getUserMedia 1 pending after the load
    await settle();
    micBtn(win).click(); // off: the start stays busy behind the request
    micBtn(win).click(); // on again: deferred behind it
    await settle();
    assert.strictEqual(mic.calls.length, 1, 'the toggle waits for the start');
    assert.ok(micBtn(win).classList.contains('voice-loading'));
    fireTimer(page, 30000); // the stale request is given up
    await settle();
    assert.strictEqual(mic.calls.length, 2, 'the newer toggle must run now');
    assert.ok(
      !micBtn(win).classList.contains('voice-error'),
      `a superseded timeout must not paint an error: ${micBtn(win).className}`,
    );
    mic.calls[1].grant();
    await settle();
    assert.ok(
      micBtn(win).classList.contains('voice-listening'),
      `the re-enabled pipeline must end live: ${micBtn(win).className}`,
    );
  });

  // The scripted microphone (voice_page_helpers.js) stands for what no
  // real browser does on demand: an answer that comes after the 30 s
  // deadline (it refuses a missing microphone at once).  What a real
  // Chromium is asked for when the chosen microphone is gone, with the
  // dictation mic turned off meanwhile and left on, is in
  // src/kiss/tests/webapp/test_dictation.py.
  await test('a start that is over (turned off, or timed out) asks for no default microphone when the chosen one turns out to be gone', async () => {
    const page = makePage({
      extraScripts: ['audioPrefs.js'],
      beforeScripts: win =>
        win.localStorage.setItem('kissAudioMic', 'mic-gone'),
    });
    const {win, mic} = page;
    const gone = call => call.refuse('no such device', 'OverconstrainedError');
    micBtn(win).click();
    await settle();
    micBtn(win).click(); // off while the browser looks for the microphone
    gone(mic.calls[0]);
    await settle();
    assert.strictEqual(mic.calls.length, 1, 'nothing is asked after off');
    assert.ok(micBtn(win).classList.contains('voice-off'));
    micBtn(win).click();
    await settle();
    // The next start's request times out, and the browser answers it
    // before the start has failed for that.
    fireTimer(page, 30000);
    gone(mic.calls[1]);
    await settle();
    assert.strictEqual(mic.calls.length, 2, 'nor after the deadline');
    assert.match(
      micBtn(win).getAttribute('data-tooltip'),
      /microphone request timed out/,
    );
    // (A start that still stands gets the default microphone:
    // audioPrefs.test.js.)
  });

  await test('B/W11-F4: a suspended audio context that never resumes times out into the error state; a refused resume fails at once', async () => {
    const page = makePage();
    const {win, mic, log} = page;
    const contexts = suspendAudio(win);
    const btn = micBtn(win);
    btn.click();
    await settle();
    mic.calls[0].grant();
    await settle();
    assert.ok(
      !btn.classList.contains('voice-listening'),
      `a pipeline whose audio is suspended is not listening: ${btn.className}`,
    );
    fireTimer(page, 30000); // the browser never resumes the context
    await settle();
    assert.ok(btn.classList.contains('voice-error'), btn.className);
    assert.match(
      btn.getAttribute('data-tooltip') || '',
      /kept the audio suspended/,
    );
    assert.deepStrictEqual(
      log,
      ['ctx-open', 'track-stopped', 'ctx-closed'],
      'the microphone and the audio graph are released',
    );
    assert.strictEqual(win.localStorage.getItem('kissVoiceEnabled'), '0');
    btn.click(); // the retry's resume is refused
    await settle();
    mic.calls[1].grant();
    await settle();
    contexts[1].reject(new Error('resume refused'));
    await settle();
    assert.ok(btn.classList.contains('voice-error'), btn.className);
    assert.match(btn.getAttribute('data-tooltip') || '', /resume refused/);
    assert.strictEqual(
      page.timers.filter(t => t.ms === 30000 && !t.cleared && !t.fired).length,
      0,
      'the refused resume disarms its deadline',
    );
  });

  await test('B/W11-F4: OFF during a suspended start releases the microphone at once; the old resume, arriving late, starts nothing', async () => {
    const page = makePage();
    const {win, mic, log, state} = page;
    const contexts = suspendAudio(win);
    const btn = micBtn(win);
    btn.click();
    await settle();
    mic.calls[0].grant();
    await settle(); // start 1 waits for its context to resume
    btn.click(); // off
    assert.deepStrictEqual(
      log,
      ['ctx-open', 'track-stopped', 'ctx-closed'],
      'off releases the microphone at once, not when the start settles',
    );
    btn.click(); // on again: deferred to the start still in flight
    await settle();
    assert.strictEqual(mic.calls.length, 1, 'the new start waits its turn');
    contexts[0].resolve(); // the superseded start's resume arrives late
    await settle();
    assert.strictEqual(
      state.recognizers.length,
      0,
      'the superseded start builds nothing on its closed context',
    );
    assert.strictEqual(mic.calls.length, 2, 'the new start asks for the mic');
    mic.calls[1].grant();
    await settle();
    contexts[1].resolve();
    await settle();
    assert.ok(btn.classList.contains('voice-listening'), btn.className);
    assert.strictEqual(state.recognizers.length, 2, 'exactly one pipeline');
  });

  await test('OFF then ON during an in-flight start restarts the pipeline exactly once', async () => {
    const page = makePage({pendingModel: true});
    const {win, mic} = page;
    micBtn(win).click(); // on: model pending
    await settle();
    micBtn(win).click(); // off during the load
    micBtn(win).click(); // on again during the same load
    assert.ok(micBtn(win).classList.contains('voice-loading'));
    page.resolveModel(); // the stale start settles and hands over
    await settle();
    assert.strictEqual(
      mic.calls.length,
      1,
      'exactly one restarted pipeline may request the mic',
    );
    mic.calls[0].grant();
    await settle();
    assert.ok(
      micBtn(win).classList.contains('voice-listening'),
      `the re-enabled pipeline must end live: ${micBtn(win).className}`,
    );
  });

  await test('turning the mic off releases the microphone and closes the audio graph', async () => {
    const page = makePage();
    const {win, log} = page;
    await startPipeline(page);
    micBtn(win).click(); // off
    assert.ok(
      log.includes('track-stopped'),
      `turning off must stop the microphone: ${JSON.stringify(log)}`,
    );
    assert.ok(log.includes('ctx-closed'), 'turning off closes the graph');
    assert.ok(micBtn(win).classList.contains('voice-off'));
    assert.strictEqual(win.localStorage.getItem('kissVoiceEnabled'), '0');
  });

  await test('a hidden tab keeps listening for its wake word', async () => {
    const page = makePage();
    const {win, mic, log} = page;
    await startPipeline(page);
    setPageVisibility(win, 'hidden');
    assert.ok(
      !log.includes('track-stopped'),
      'a backgrounded tab must keep its microphone',
    );
    assert.ok(micBtn(win).classList.contains('voice-listening'));
    setPageVisibility(win, 'visible');
    await settle();
    assert.strictEqual(
      mic.calls.length,
      1,
      'showing the tab again must not open a second microphone',
    );
  });

  report('voiceBrowserPipelineLifecycle');
}

main().catch(err => {
  console.error(err);
  process.exit(1);
});
