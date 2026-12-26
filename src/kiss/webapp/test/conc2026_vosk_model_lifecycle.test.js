// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

'use strict';

// E2E tests for the speech-model load lifecycle: voice.js must survive a
// model load that never settles, and vosk.js must not leak the Web Worker
// of a model that failed to load.
//
// What a real browser can be made to do is tested there, with nothing
// replaced: src/kiss/tests/webapp/test_vosk_model_load_chromium.py runs
// the real voice.js and vosk.js (and its real Worker) in Chromium against
// a loopback model URL that stalls or answers 404, and checks the model
// requests, the Workers constructed and terminated and the mic button:
// the 30 s timeout paints the error, a re-enable shares the download in
// flight, the second timeout gives it up and terminates its Worker, and a
// 404 (the worker's {event:'error'} load failure) paints its reason,
// terminates the Worker and lets every retry download again.
//
// This suite keeps only the faults Chromium cannot be made to produce on
// demand, so each one needs a stand-in, and says which:
//
//  * A model that loads.  The real one is a 50 MB download, so the
//    voice.js scenarios that need one (a slow download arriving after
//    its attempt timed out, then shared or kept) play the engine with a
//    window.Vosk.createModel whose promises the test settles by hand.
//    The same stub plays a bare rejection with no error, which the real
//    createModel never makes (voice.js still guards against it).  A load
//    that fails after its attempt timed out is driven in Chromium
//    (src/kiss/tests/webapp/test_vosk_model_load_chromium.py).  With
//    the stub, the test fires voice.js's 30 s model-load timers by hand
//    (captureLoadTimeouts) rather than sleeping past real ones.
//  * A Worker that never boots (its blob: URL blocked by CSP, a crash of
//    its top-level script or WASM) and a worker that reports load:false
//    or a later error after its model loaded.  jsdom has no Worker, so
//    the real vosk.js runs over fakeWorkerClass, which plays the
//    worker's side of the protocol and records terminate(); jsdom has no
//    URL.createObjectURL either, so the blob: URL is a fixed string.
//
// Defects being reproduced (each test failed against the pre-fix code):
//
//  CAND-4  A model load that never settles left `busy` true for the page
//          lifetime; voice.js bounds every attempt with a timeout, keeps
//          a download that is still running for the next attempt, and
//          forgets one that failed.
//
//  CAND-5  When the worker reported load:false, createModel rejected and
//          dropped the Model instance without terminate(): the live Web
//          Worker leaked, one more per retry.
//
//  CAND-6  A Worker that fails to boot fires only a Worker 'error' event,
//          which nobody listened for, so createModel never settled.
//
//  W5 F1   The worker's {event:'error'} load failure must not kill a
//          model that loaded: its listener is one-shot.

const assert = require('assert');
const fs = require('fs');
const path = require('path');
const {
  makePage: makeChatPage,
  stubRaf,
  settle,
  waitFor,
  MEDIA,
} = require('./simplify2_harness');
const {makeRunner} = require('./ui_antipattern_harness');
const {
  micBtn,
  makeVoskWindow,
  FakeWorkerBase,
  VOICE_CFG,
} = require('./voice_page_helpers');

const {test, report} = makeRunner();

const MODEL_URL = 'https://models.example.com/m.tar.gz';

/** A loaded model.  No test grants the microphone, so the pipeline
 *  never builds a recognizer from it. */
function fakeModel() {
  return {};
}

// voice.js bounds every model load with setTimeout(MODEL_LOAD_TIMEOUT_MS).
// The tests fire that timer by hand (page.fireLoadTimeout) instead of
// sleeping past a real one, so the "still loading" and "timed out"
// assertions cannot race the wall clock when run-all.js runs suites
// concurrently.  Any other delay (the fake worker's own failure, the
// pipeline's own timers) keeps the real setTimeout.  Between two steps a
// test waits one timer turn (settle): the pipeline and createModel move
// on promise chains alone.  main.js arms timers of the same length of
// its own: a load timer is one set while voice.js (named VOICE_URL for
// V8) is on the stack.
const LOAD_TIMEOUT_MS = 30000;
const VOICE_URL = 'model-lifecycle-voice.js';

/**
 * A Worker stand-in for jsdom (which has none): records postMessage
 * traffic and terminate() calls and lets the test play the worker's side
 * of the vosk protocol.  With `bootError` every instance raises the
 * standard asynchronous `error` event shortly after construction without
 * ever posting a load message (a script/WASM that fails to boot).
 */
function fakeWorkerClass(workers, bootError) {
  return class FakeWorker extends FakeWorkerBase {
    constructor() {
      super(workers);
      if (bootError) setTimeout(() => this.emitError({message: bootError}), 5);
    }
    /** Play the worker: deliver `data` to the page-side Model. */
    emit(data) {
      this.dispatch('message', {data});
    }
    /** Boot failure: the standard asynchronous Worker `error` event. */
    emitError(err) {
      this.dispatch('error', err);
    }
    errorListenerCount() {
      return (this.listeners.get('error') || []).length;
    }
  };
}

/**
 * A browser-mode page whose window.Vosk.createModel returns promises the
 * test settles (or never settles) by hand, counting every call.  With
 * `bootError` the real vendored vosk.js supplies window.Vosk instead,
 * over fake Workers (`bootWorkers`) that fail to boot with that message.
 */
function makePage(opts) {
  const options = opts || {};
  const mic = {calls: []};
  const vosk = {createModelCalls: 0, settlers: []};
  const bootWorkers = [];
  const loadTimers = [];
  const {win} = makeChatPage({
    beforeScripts: win =>
      installVoiceStubs(win, options, mic, vosk, bootWorkers, loadTimers),
    extraScripts: ['voice.js'],
    sourceUrl: {'voice.js': VOICE_URL},
  });
  // voice.js only reads window.Vosk lazily (loadVosk at mic click), so
  // the real bundle may follow it.
  if (options.bootError) {
    win.eval(fs.readFileSync(path.join(MEDIA, 'vosk.js'), 'utf8'));
  }
  /** Fire every armed, uncleared model-load timeout, as the clock would. */
  function fireLoadTimeout() {
    const due = loadTimers.splice(0);
    assert.ok(due.length > 0, 'a model-load timeout must be armed');
    for (const t of due) t.cb();
  }
  return {win, mic, vosk, bootWorkers, fireLoadTimeout};
}

function captureLoadTimeouts(win, loadTimers) {
  const realSetTimeout = win.setTimeout;
  const realClearTimeout = win.clearTimeout;
  win.setTimeout = function (cb, ms, ...args) {
    if (ms !== LOAD_TIMEOUT_MS || !new Error().stack.includes(VOICE_URL)) {
      return realSetTimeout.call(win, cb, ms, ...args);
    }
    const timer = {cb};
    loadTimers.push(timer);
    return timer;
  };
  win.clearTimeout = function (id) {
    const i = loadTimers.indexOf(id);
    if (i >= 0) loadTimers.splice(i, 1);
    else realClearTimeout.call(win, id);
  };
}

function installVoiceStubs(win, options, mic, vosk, bootWorkers, loadTimers) {
  stubRaf(win);
  captureLoadTimeouts(win, loadTimers);

  Object.defineProperty(win.navigator, 'mediaDevices', {
    configurable: true,
    value: {
      // Counted, never granted: the request stays pending.
      getUserMedia: () => {
        mic.calls.push('getUserMedia');
        return new Promise(() => {});
      },
      enumerateDevices: () => Promise.resolve([]),
    },
  });

  if (options.bootError) {
    // The REAL vendored vosk.js is loaded after the page and window.Vosk
    // comes from it; its Workers fail to boot.
    win.Worker = fakeWorkerClass(bootWorkers, options.bootError);
    if (typeof win.URL.createObjectURL !== 'function') {
      win.URL.createObjectURL = () => 'blob:fake-vosk-worker';
    }
  } else {
    win.Vosk = {
      createModel: () => {
        vosk.createModelCalls++;
        const settler = {};
        vosk.settlers.push(settler);
        return new Promise((resolve, reject) => {
          settler.resolve = resolve;
          settler.reject = reject;
        });
      },
    };
  }

  win.__VOICE__ = Object.assign({}, VOICE_CFG);
  win.localStorage.setItem('kissVoiceEnabled', '0');
}

async function main() {
  await test(
    'CAND-4: a retry made after the timeout shares the download in flight ' +
      'and goes on to the microphone when it arrives',
    async () => {
      const page = makePage();
      const {win, mic, vosk, fireLoadTimeout} = page;
      micBtn(win).click();
      await settle();
      fireLoadTimeout(); // load timed out; the error turned the mic off
      await settle();
      assert.ok(micBtn(win).classList.contains('voice-error'));
      micBtn(win).click(); // the user tries again
      await settle();
      assert.strictEqual(
        vosk.createModelCalls,
        1,
        'a model download that is still running is shared by the retry, ' +
          'not duplicated',
      );
      assert.ok(
        micBtn(win).classList.contains('voice-loading'),
        `the retry must be visibly loading: ${micBtn(win).className}`,
      );
      // The slow download completes: the retry goes on to the microphone.
      vosk.settlers[0].resolve(fakeModel());
      await settle();
      assert.strictEqual(
        mic.calls.length,
        1,
        'the retry must open the microphone once the shared load arrives',
      );
      win.close();
    },
  );

  await test(
    'CAND-4: a model that arrives after its timeout is kept for the next ' +
      'enable, which uses it without another download',
    async () => {
      const page = makePage();
      const {win, mic, vosk, fireLoadTimeout} = page;
      micBtn(win).click();
      await settle();
      fireLoadTimeout();
      await settle();
      assert.ok(micBtn(win).classList.contains('voice-error'));
      vosk.settlers[0].resolve(fakeModel());
      await settle();
      assert.strictEqual(
        mic.calls.length,
        0,
        'a timed-out attempt must never go on to open the microphone',
      );
      assert.ok(
        micBtn(win).classList.contains('voice-error'),
        `the late arrival must not repaint the UI: ${micBtn(win).className}`,
      );
      micBtn(win).click();
      await settle();
      assert.strictEqual(vosk.createModelCalls, 1, 'no second download');
      assert.strictEqual(mic.calls.length, 1, 'the kept model is used');
      win.close();
    },
  );

  await test(
    'CAND-4: a bare rejection (the vendored reject() carries no error) ' +
      'still paints a readable reason',
    async () => {
      const page = makePage();
      const {win, vosk} = page;
      micBtn(win).click();
      await settle();
      vosk.settlers[0].reject(undefined);
      await settle();
      const btn = micBtn(win);
      assert.ok(
        btn.classList.contains('voice-error'),
        `the failure must be visible: ${btn.className}`,
      );
      assert.ok(
        btn
          .getAttribute('data-tooltip')
          .includes('failed to load speech model'),
        `a message must be supplied: ${btn.getAttribute('data-tooltip')}`,
      );
      win.close();
    },
  );

  await test('CAND-5: a model that fails to load terminates its spawned worker', async () => {
    const {win, workers} = makeVoskWindow(fakeWorkerClass);
    let rejected = 0;
    const p = win.Vosk.createModel(MODEL_URL);
    p.catch(() => {
      rejected++;
    });
    assert.strictEqual(workers.length, 1, 'the model must spawn a worker');
    const worker = workers[0];
    assert.ok(
      worker.posted.some(m => m && m.action === 'load'),
      'the model must have asked its worker to load: ' +
        JSON.stringify(worker.posted),
    );
    // The worker booted, but the model failed to load (bad modelUrl).
    worker.emit({event: 'load', result: false});
    await settle();
    assert.strictEqual(rejected, 1, 'createModel must reject');
    // Hard-terminated: the worker has no command that ends it.
    assert.ok(
      worker.terminated,
      'the failed model must hard-terminate its worker: ' +
        JSON.stringify(worker.posted),
    );
    win.close();
  });

  await test('W10/F1: createModel(...).cancel() terminates a worker that never reports and rejects once; after the load it is a no-op', async () => {
    const {win, workers} = makeVoskWindow(fakeWorkerClass);
    let rejection = null;
    const load = win.Vosk.createModel(MODEL_URL);
    load.catch(e => {
      rejection = e;
    });
    load.cancel();
    load.cancel();
    await settle();
    assert.ok(workers[0].terminated, 'the silent worker is hard-terminated');
    assert.match(
      rejection && rejection.message,
      /Gave up loading the speech model/,
    );
    const loaded = win.Vosk.createModel(MODEL_URL);
    let model = null;
    loaded.then(m => {
      model = m;
    });
    workers[1].emit({event: 'load', result: true});
    // Not awaited: a load that never settled holds no handle, so a bare
    // await of it would let node exit 0 with the later tests unrun.
    await settle();
    assert.ok(model, 'createModel must resolve once its worker reports');
    loaded.cancel();
    await settle();
    assert.ok(!workers[1].terminated, 'cancel after the load leaves it alone');
    assert.ok(model.ready, 'the loaded model stays ready');
    win.close();
  });

  await test('CAND-5: every retry frees its own worker — no leak per attempt', async () => {
    const {win, workers} = makeVoskWindow(fakeWorkerClass);
    for (let attempt = 0; attempt < 3; attempt++) {
      let rejected = 0;
      const p = win.Vosk.createModel(MODEL_URL);
      p.catch(() => {
        rejected++;
      });
      assert.strictEqual(workers.length, attempt + 1);
      workers[attempt].emit({event: 'load', result: false});
      await settle();
      assert.strictEqual(rejected, 1, `attempt ${attempt} must reject`);
    }
    const leaked = workers.filter(w => !w.terminated);
    assert.strictEqual(
      leaked.length,
      0,
      `${leaked.length} of ${workers.length} workers leaked`,
    );
    win.close();
  });

  await test(
    'CAND-6: a Worker that errors before ever posting load is hard-' +
      'terminated and createModel rejects',
    async () => {
      const {win, workers} = makeVoskWindow(fakeWorkerClass);
      let rejection = null;
      const p = win.Vosk.createModel(MODEL_URL);
      p.catch(e => {
        rejection = e;
      });
      assert.strictEqual(workers.length, 1, 'the model must spawn a worker');
      const worker = workers[0];
      assert.ok(
        worker.errorListenerCount() > 0,
        'createModel must listen for Worker boot errors',
      );
      // The Worker constructed, then its script failed to boot: it
      // emits `error` and never posts a load message.  Only the real
      // Worker.terminate() can reclaim it.
      worker.emitError({message: 'worker boot failed'});
      await settle();
      assert.ok(rejection, 'createModel must reject on a Worker boot error');
      assert.ok(
        String(rejection.message).includes('worker boot failed'),
        'the rejection carries the boot error detail: ' + rejection.message,
      );
      assert.strictEqual(
        worker.terminated,
        true,
        'the boot-failed Worker must be reclaimed with Worker.terminate()',
      );
      assert.strictEqual(
        worker.errorListenerCount(),
        0,
        'the one-shot boot-error listener is removed on settlement',
      );
      win.close();
    },
  );

  await test('CAND-6: every boot-failure retry frees its own worker — no leak', async () => {
    const {win, workers} = makeVoskWindow(fakeWorkerClass);
    for (let attempt = 0; attempt < 3; attempt++) {
      let rejected = 0;
      const p = win.Vosk.createModel(MODEL_URL);
      p.catch(() => {
        rejected++;
      });
      assert.strictEqual(workers.length, attempt + 1);
      workers[attempt].emitError({message: 'boot failed'});
      await settle();
      assert.strictEqual(rejected, 1, `attempt ${attempt} must reject`);
    }
    const leaked = workers.filter(w => !w.terminated);
    assert.strictEqual(
      leaked.length,
      0,
      `${leaked.length} of ${workers.length} boot-failed workers leaked`,
    );
    win.close();
  });

  await test(
    'CAND-6: a Worker error AFTER a successful load does not kill the ' +
      'live model (the boot listener is one-shot)',
    async () => {
      const {win, workers} = makeVoskWindow(fakeWorkerClass);
      let model = null;
      win.Vosk.createModel(MODEL_URL).then(m => {
        model = m;
      });
      workers[0].emit({event: 'load', result: true});
      await settle();
      assert.ok(model, 'createModel must resolve');
      workers[0].emitError({message: 'late runtime error'});
      await settle();
      assert.ok(
        !workers[0].terminated,
        'a runtime error after load must not terminate the live worker',
      );
      assert.ok(model.ready, 'the model stays ready');
      win.close();
    },
  );

  await test(
    'CAND-5: a successful load resolves with a live model and does not ' +
      'terminate its worker (regression guard)',
    async () => {
      const {win, workers} = makeVoskWindow(fakeWorkerClass);
      let model = null;
      const p = win.Vosk.createModel(MODEL_URL);
      p.then(m => {
        model = m;
      });
      workers[0].emit({event: 'load', result: true});
      await settle();
      assert.ok(model, 'createModel must resolve with the model');
      assert.ok(model.ready, 'the resolved model must be ready');
      assert.ok(
        !workers[0].terminated,
        'a healthy worker must not be terminated: ' +
          JSON.stringify(workers[0].posted),
      );
      win.close();
    },
  );

  await test("W5 F1: a model that loaded keeps its Worker through a later {event:'error'}", async () => {
    const {win, workers} = makeVoskWindow(fakeWorkerClass);
    let model = null;
    win.Vosk.createModel(MODEL_URL).then(m => {
      model = m;
    });
    const live = workers[0];
    live.emit({event: 'load', result: true});
    await settle();
    assert.ok(model, 'createModel must resolve');
    // A runtime error (an unknown message, a recognizer the worker no
    // longer knows) is not a load failure: the one-shot load-error
    // listener went away with the load.
    live.emit({event: 'error', error: 'Unknown message {}'});
    live.emit({event: 'error', recognizerId: 'gone', error: 'no such'});
    await settle();
    assert.ok(!live.terminated, 'a late error must not kill the live model');
    assert.ok(model.ready, 'the model stays ready');
    win.close();
  });

  await test(
    'CAND-6 integrated: real main.js+vosk.js+voice.js — a Worker boot ' +
      'error recovers the mic UI AND terminates the Worker before retry',
    async () => {
      const page = makePage({bootError: 'worker boot failed'});
      const {win, bootWorkers} = page;
      micBtn(win).click();
      await waitFor(
        () => micBtn(win).classList.contains('voice-error'),
        'the mic button must recover to the error state',
      );
      assert.strictEqual(
        bootWorkers.length,
        1,
        'the first model attempt created one Worker',
      );
      assert.strictEqual(
        bootWorkers[0].terminated,
        true,
        'the boot-failed Worker is terminated, not leaked',
      );
      // Retry: a fresh Worker is created and reclaimed in turn.
      micBtn(win).click();
      await waitFor(
        () => bootWorkers.length === 2 && bootWorkers[1].terminated,
        'the retry must create a second Worker and reclaim it',
      );
      const leaked = bootWorkers.filter(w => !w.terminated);
      assert.strictEqual(
        leaked.length,
        0,
        `${leaked.length} boot-failed Workers leaked across retries`,
      );
      win.close();
    },
  );

  report('conc2026_vosk_model_lifecycle');
}

main().then(
  () => process.exit(0),
  err => {
    console.error(err);
    process.exit(1);
  },
);
