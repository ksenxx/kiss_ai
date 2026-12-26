// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

/* global require, __dirname, console, process, setImmediate, fetch, AbortController */

'use strict';

// media/appWindow.js keeps the bounds of the macOS standalone window
// (the popup media/appWindow.html opens, named "kiss-app-window") in
// localStorage for the next launch.  Driven here in jsdom windows:
//
//   * in the popup the bounds (screen position, outer size) are saved
//     at once, on resize, on pagehide, and by a look four times a
//     second after a move (the look is captured and fired by hand);
//   * unchanged bounds are not written again, and a window with no
//     size (hidden) is not recorded;
//   * the popup that closes takes back the note that it is being
//     opened (kissAppWindowOpening, which appWindow.html wrote), and
//     one that reloads notes it anew;
//   * storage that throws is tolerated;
//   * any other window (no name: a tab, the Linux app window) is left
//     alone: nothing saved, nothing listened to.
//
// The same look hands a window back to a browser that lost it (Chrome
// 159, a window the window server moved to another display): the
// popup asks the daemon where the window server has its window and
// moves there.  The daemon is a real loopback HTTP server reached
// with Node's fetch; the window surface the script touches (the
// permission, the screen, full screen, focus, moveTo, its look and
// the deadline of a question) is a recording stand-in, so every step
// is the test's and none depends on the clock.  That a real browser
// loses its window, and that moveTo gets it back, was established by
// hand on two displays (the module doc of kiss.server.standalone_app
// tells the fault); no test here can move a window across displays.
//
// The companion page's own behaviour (opening the popup, closing
// itself) needs a real browser and is covered by
// test_standalone_app.py's macOS test.

const assert = require('assert');
const fs = require('fs');
const http = require('http');
const path = require('path');
const {JSDOM} = require('jsdom');
const {makeRunner} = require('./ui_antipattern_harness');
const {waitFor} = require('./simplify2_harness');

const {test, report} = makeRunner();

// Named for appWindowBounds.coverage.js, which finds the script's
// coverage by this name.
const SOURCE =
  fs.readFileSync(path.join(__dirname, '..', 'media', 'appWindow.js'), 'utf8') +
  '\n//# sourceURL=app-window.js';
const KEY = 'kissAppWindowBounds';
const OPENING = 'kissAppWindowOpening';
/** The question the popup asks the daemon, before the bounds it names. */
const ASK = '/api/app-window-position?bounds=';

/**
 * A jsdom window named `name` with `bounds` and `storage` as its
 * localStorage.  With `polls`, every `setInterval` a script arms is
 * recorded there as `{fn, ms}` instead of running, so a test fires
 * the look itself.  jsdom has no Navigation API: `navigation` is an
 * EventTarget that navigate() fires the browser's event on.
 */
function newWindow(name, bounds, storage, polls) {
  const dom = new JSDOM('<!DOCTYPE html><body></body>', {
    url: 'http://localhost/',
    runScripts: 'outside-only',
    pretendToBeVisual: true,
  });
  const win = dom.window;
  win.name = name;
  win.navigation = new win.EventTarget();
  setBounds(win, bounds);
  if (storage) {
    Object.defineProperty(win, 'localStorage', {value: storage});
  }
  if (polls) {
    win.setInterval = function (fn, ms) {
      polls.push({fn, ms});
      return polls.length;
    };
  }
  return win;
}

/** newWindow() running media/appWindow.js. */
function makeWindow(name, bounds, storage, polls) {
  const win = newWindow(name, bounds, storage, polls);
  win.eval(SOURCE);
  return win;
}

/**
 * The browser starts a navigation of `win` of `navigationType` (a
 * 'reload', a 'push'), or calls the one under way off (`type`
 * 'navigateerror').
 */
function navigate(win, navigationType, type = 'navigate') {
  const event = new win.Event(type);
  event.navigationType = navigationType;
  win.navigation.dispatchEvent(event);
}

function setBounds(win, bounds) {
  win.screenX = bounds[0];
  win.screenY = bounds[1];
  win.outerWidth = bounds[2];
  win.outerHeight = bounds[3];
}

function saved(win) {
  return JSON.parse(win.localStorage.getItem(KEY));
}

function countingStorage() {
  const store = {writes: 0, values: {}};
  store.getItem = key => (key in store.values ? store.values[key] : null);
  store.setItem = (key, value) => {
    store.writes += 1;
    store.values[key] = value;
  };
  store.removeItem = key => {
    delete store.values[key];
  };
  return store;
}

/** One turn of the event loop: every promise reaction queued before it has run. */
function turn() {
  return new Promise(resolve => setImmediate(resolve));
}

/**
 * A loopback daemon stand-in.  The URL of every request is recorded
 * in `requests` and its response handed to `answer`, which the test
 * sets: says(), or a function that keeps the response for later.
 */
async function startDaemon() {
  const daemon = {requests: [], answer: says({position: null, fit: false})};
  const sockets = new Set();
  const server = http.createServer((req, res) => {
    daemon.requests.push(req.url);
    daemon.answer(res);
  });
  server.on('connection', socket => {
    sockets.add(socket);
    socket.on('close', () => sockets.delete(socket));
  });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  daemon.base = 'http://127.0.0.1:' + server.address().port;
  daemon.close = async () => {
    for (const socket of sockets) socket.destroy();
    await new Promise(resolve => server.close(resolve));
  };
  return daemon;
}

/** An answer of the daemon: `body` as JSON (a string as it is) under `status`. */
function says(body, status = 200) {
  return res => {
    res.writeHead(status, {'Content-Type': 'application/json'});
    res.end(typeof body === 'string' ? body : JSON.stringify(body));
  };
}

/**
 * The popup in a browser whose window-management permission is in the
 * state `permission` (null: a browser that knows no such permission),
 * on `screen`, asking the daemon at `base`.  The test fires the
 * page's looks (look()) itself, and may change the state of the
 * `permission` the page was given.
 * `asked` are the URLs the page fetched and `dealt[i]` resolves once
 * the page has dealt with the answer to `asked[i]`; `moves` are its
 * window.moveTo calls, `deadlines` and `caching` what it gave each
 * question, and abort() runs the last question's deadline out.
 * `fullScreen`, `visibility` and `focused` are the window's state,
 * for the test to set.
 */
async function makePopup(base, bounds, permission, screen) {
  const polls = [];
  const win = newWindow('kiss-app-window', bounds, null, polls);
  let deadline = null;
  const popup = {
    win,
    permission: {state: permission},
    queried: [],
    asked: [],
    dealt: [],
    moves: [],
    deadlines: [],
    caching: [],
    fullScreen: false,
    visibility: 'visible',
    focused: true,
    look: () => polls[0].fn(),
    abort: () => deadline.abort(),
  };
  Object.defineProperty(win.navigator, 'permissions', {
    value: {
      query: descriptor => {
        popup.queried.push(descriptor.name);
        return permission
          ? Promise.resolve(popup.permission)
          : Promise.reject(new TypeError('no such permission'));
      },
    },
  });
  Object.defineProperty(win, 'screen', {
    value: {width: 1920, height: 1243, isExtended: false, ...screen},
  });
  Object.defineProperty(win.document, 'visibilityState', {
    get: () => popup.visibility,
  });
  win.document.hasFocus = () => popup.focused;
  win.matchMedia = query => ({
    matches: query === '(display-mode: fullscreen)' && popup.fullScreen,
  });
  win.moveTo = (x, y) => popup.moves.push([x, y]);
  win.AbortSignal = {
    timeout: ms => {
      popup.deadlines.push(ms);
      deadline = new AbortController();
      return deadline.signal;
    },
  };
  win.fetch = (url, options) => {
    popup.asked.push(url);
    popup.caching.push(options.cache);
    // The body the page reads, once it does.
    let body = null;
    const answer = fetch(base + url, options).then(response => {
      const json = response.json.bind(response);
      response.json = () => (body = json());
      return response;
    });
    // The page's handlers of the answer have run a turn after it came,
    // those of the body a turn after that was read.
    popup.dealt.push(
      answer
        .then(turn, turn)
        .then(() => body)
        .then(turn, turn),
    );
    return answer;
  };
  win.eval(SOURCE);
  await turn(); // the permission's state has reached the page
  return popup;
}

/** Run `body(popup, daemon)` with a popup of makePopup() and the daemon it asks. */
async function withPopup(bounds, body, permission = 'granted', screen = {}) {
  const daemon = await startDaemon();
  const popup = await makePopup(daemon.base, bounds, permission, screen);
  try {
    await body(popup, daemon);
  } finally {
    popup.win.close();
    await daemon.close();
  }
}

/** The page's `type` event on `target`: its window, or its document. */
function fire(popup, type, target = popup.win) {
  target.dispatchEvent(new popup.win.Event(type));
}

/**
 * Two looks, the first of which finds the bounds changed (or found
 * wrong by the last answer) and the second at rest, and the page's
 * dealing with the answer to the question the second one asked (if
 * it asked).
 */
async function lookAtRest(popup) {
  popup.look();
  popup.look();
  await popup.dealt[popup.dealt.length - 1];
}

function testPopupBoundsAreKept() {
  const storage = countingStorage();
  storage.values[OPENING] = '1';
  const polls = [];
  const win = makeWindow(
    'kiss-app-window',
    [100, 50, 800, 600],
    storage,
    polls,
  );
  assert.deepStrictEqual(JSON.parse(storage.values[KEY]), {
    left: 100,
    top: 50,
    width: 800,
    height: 600,
  });
  assert.strictEqual(storage.writes, 1, 'saved once at load');

  win.dispatchEvent(new win.Event('resize'));
  assert.strictEqual(storage.writes, 1, 'unchanged bounds are not rewritten');

  setBounds(win, [100, 50, 640, 480]);
  win.dispatchEvent(new win.Event('resize'));
  assert.deepStrictEqual(JSON.parse(storage.values[KEY]), {
    left: 100,
    top: 50,
    width: 640,
    height: 480,
  });
  assert.strictEqual(storage.writes, 2, 'a resize is saved');
  assert.strictEqual(storage.values[OPENING], '1', 'the popup may connect yet');

  // A reload that is called off, and a navigation within the page,
  // leave nothing: hidden then, the window is closing.
  navigate(win, 'reload');
  navigate(win, undefined, 'navigateerror');
  navigate(win, 'push');
  setBounds(win, [10, 20, 640, 480]);
  win.dispatchEvent(new win.Event('pagehide'));
  assert.deepStrictEqual(JSON.parse(storage.values[KEY]).left, 10);
  assert.strictEqual(
    storage.writes,
    3,
    'the window closing saves its last bounds',
  );
  assert.ok(
    !(OPENING in storage.values),
    'the window closing takes back the note that it is being opened',
  );

  // A move raises no event: the look, four times a second, catches it.
  assert.deepStrictEqual(
    polls.map(p => p.ms),
    [250],
    'one look is armed, four times a second',
  );
  setBounds(win, [300, 200, 640, 480]);
  polls[0].fn();
  assert.deepStrictEqual(JSON.parse(storage.values[KEY]), {
    left: 300,
    top: 200,
    width: 640,
    height: 480,
  });
  assert.strictEqual(storage.writes, 4, 'a move is saved by the poll');

  // A window without a size (hidden) is not recorded.
  setBounds(win, [0, 0, 0, 0]);
  win.dispatchEvent(new win.Event('resize'));
  assert.strictEqual(storage.writes, 4, 'zero bounds are ignored');
  setBounds(win, [0, 0, 640, 0]);
  win.dispatchEvent(new win.Event('resize'));
  assert.strictEqual(storage.writes, 4, 'as are bounds without a height');
  win.close();

  // A reload (of a failed asset, of the offline shell) leaves for
  // another page of the window, which is to connect: the popup notes
  // anew that it is being opened.
  const reloading = makeWindow('kiss-app-window', [10, 20, 640, 480], storage);
  const before = Date.now();
  navigate(reloading, 'reload');
  reloading.dispatchEvent(new reloading.Event('pagehide'));
  assert.ok(Number(storage.values[OPENING]) >= before, 'a reload notes anew');
  reloading.close();
}

function testStorageThatThrowsIsTolerated() {
  const storage = {
    getItem: () => null,
    setItem: () => {
      throw new Error('QuotaExceededError');
    },
    removeItem: () => {
      throw new Error('SecurityError');
    },
  };
  const win = makeWindow('kiss-app-window', [1, 2, 300, 400], storage);
  // jsdom reports an exception thrown by a listener to the window's
  // `error` event instead of the dispatcher, so "dispatch did not throw"
  // proves nothing: the event is what the resize path is checked on.
  const errors = [];
  win.addEventListener('error', e => errors.push(e.message));
  setBounds(win, [1, 2, 301, 400]);
  win.dispatchEvent(new win.Event('resize'));
  win.dispatchEvent(new win.Event('pagehide'));
  assert.deepStrictEqual(
    errors,
    [],
    'a failing write and a failing removal are swallowed',
  );
  win.close();
}

function testOtherWindowsAreLeftAlone() {
  for (const name of ['', 'something-else']) {
    const storage = countingStorage();
    storage.values[OPENING] = '1';
    const win = makeWindow(name, [100, 50, 800, 600], storage);
    setBounds(win, [100, 50, 640, 480]);
    win.dispatchEvent(new win.Event('resize'));
    win.dispatchEvent(new win.Event('pagehide'));
    assert.strictEqual(
      storage.writes,
      0,
      `nothing saved for window name ${name}`,
    );
    assert.strictEqual(
      storage.values[OPENING],
      '1',
      `the note of the popup is not window ${name}'s to take back`,
    );
    win.close();
  }
}

function testRealLocalStorage() {
  const win = makeWindow('kiss-app-window', [5, 6, 700, 500]);
  assert.deepStrictEqual(saved(win), {
    left: 5,
    top: 6,
    width: 700,
    height: 500,
  });
  win.close();
}

async function testNothingIsAskedWithoutThePermission() {
  for (const permission of ['prompt', 'denied', null]) {
    await withPopup(
      [100, 50, 800, 600],
      async popup => {
        await lookAtRest(popup);
        fire(popup, 'focus');
        popup.look();
        assert.deepStrictEqual(popup.queried, ['window-management']);
        assert.deepStrictEqual(popup.asked, [], `asked with ${permission}`);
        assert.deepStrictEqual(saved(popup.win), {
          left: 100,
          top: 50,
          width: 800,
          height: 600,
        });
      },
      permission,
    );
  }
  // A permission the user takes back: the page follows its state.
  await withPopup([1447, 188, 800, 600], async (popup, daemon) => {
    daemon.answer = says({position: [2414, 235], fit: true});
    await lookAtRest(popup);
    popup.permission.state = 'denied';
    await lookAtRest(popup);
    fire(popup, 'focus');
    popup.look();
    assert.strictEqual(popup.asked.length, 1, 'not asked once more');
    assert.deepStrictEqual(popup.moves, []);
  });
}

async function testBoundsAtRestAreAskedAbout() {
  await withPopup([100, 50, 800, 600], async (popup, daemon) => {
    daemon.answer = says({position: [100, 50], fit: true});
    popup.look();
    assert.deepStrictEqual(popup.asked, [], 'the bounds changed at the load');
    popup.look();
    assert.deepStrictEqual(popup.asked, [ASK + '100,50,800,600']);
    assert.deepStrictEqual(
      popup.deadlines,
      [2000],
      'two seconds for an answer',
    );
    assert.deepStrictEqual(popup.caching, ['no-store']);
    await popup.dealt[0];
    assert.deepStrictEqual(daemon.requests, popup.asked);
    for (let i = 0; i < 40; i++) popup.look();
    assert.strictEqual(popup.asked.length, 1, 'one display: not asked again');
    // A resize is saved by its event; the look after it finds the bounds changed.
    setBounds(popup.win, [100, 50, 640, 480]);
    fire(popup, 'resize');
    popup.look();
    assert.strictEqual(popup.asked.length, 1, 'the bounds are not at rest yet');
    popup.look();
    await popup.dealt[1];
    assert.strictEqual(popup.asked[1], ASK + '100,50,640,480');
    assert.deepStrictEqual(popup.moves, [], 'the browser has the window');
    for (let i = 0; i < 40; i++) popup.look();
    assert.strictEqual(popup.asked.length, 2, 'bounds that agree are settled');
  });
}

async function testALostWindowIsMovedToWhereItIs() {
  await withPopup([1447, 188, 800, 600], async (popup, daemon) => {
    daemon.answer = says({position: [2414, 235], fit: true});
    await lookAtRest(popup);
    assert.deepStrictEqual(popup.moves, [], 'one answer moves nothing');
    popup.look();
    assert.strictEqual(popup.asked.length, 1, 'the bounds rest for a look');
    const kept = [];
    daemon.answer = res => kept.push(res);
    popup.look();
    await waitFor(() => kept.length, 'the daemon is asked once more');
    fire(popup, 'focus');
    popup.look();
    assert.strictEqual(popup.asked.length, 2, 'one question at a time');
    daemon.answer = says({position: [2414, 235], fit: true});
    daemon.answer(kept[0]);
    await popup.dealt[1];
    assert.deepStrictEqual(popup.asked, [
      ASK + '1447,188,800,600',
      ASK + '1447,188,800,600',
    ]);
    assert.deepStrictEqual(popup.moves, [[2414, 235]]);
    // The browser has its window again: the page reads where it is.
    setBounds(popup.win, [2414, 235, 800, 600]);
    await lookAtRest(popup);
    assert.strictEqual(popup.asked[2], ASK + '2414,235,800,600');
    assert.deepStrictEqual(popup.moves, [[2414, 235]], 'moved once');
    for (let i = 0; i < 40; i++) popup.look();
    assert.strictEqual(popup.asked.length, 3, 'nothing left to ask');
  });
}

async function testAnAnswerCountsForTheBoundsItWasAskedAbout() {
  await withPopup([1447, 188, 800, 600], async (popup, daemon) => {
    // A window dragged the ordinary way: the window server is a step
    // ahead of the page, which follows it.
    daemon.answer = says({position: [1500, 200], fit: true});
    await lookAtRest(popup);
    setBounds(popup.win, [1500, 200, 800, 600]);
    daemon.answer = says({position: [1560, 215], fit: true});
    await lookAtRest(popup);
    assert.strictEqual(popup.asked[1], ASK + '1500,200,800,600');
    assert.deepStrictEqual(popup.moves, [], 'other bounds: a first doubt');
    // The page follows while the daemon is still answering.
    const kept = [];
    daemon.answer = res => kept.push(res);
    popup.look();
    popup.look();
    await waitFor(() => kept.length, 'the daemon is asked once more');
    setBounds(popup.win, [1560, 215, 800, 600]);
    says({position: [1600, 230], fit: true})(kept[0]);
    await popup.dealt[2];
    assert.strictEqual(popup.asked[2], ASK + '1500,200,800,600');
    assert.deepStrictEqual(popup.moves, [], 'the bounds asked about are gone');
    // The drag is over: the window server's answer is the page's.
    daemon.answer = says({position: [1600, 230], fit: true});
    await lookAtRest(popup);
    assert.strictEqual(popup.asked[3], ASK + '1560,215,800,600');
    setBounds(popup.win, [1600, 230, 800, 600]);
    await lookAtRest(popup);
    assert.strictEqual(popup.asked[4], ASK + '1600,230,800,600');
    assert.deepStrictEqual(popup.moves, [], 'the page caught up: no move');
    for (let i = 0; i < 40; i++) popup.look();
    assert.strictEqual(popup.asked.length, 5, 'and no doubt left');
    // Bounds that changed and came back are not the bounds an answer
    // found wrong: the next answer is the first again.
    daemon.answer = says({position: [1700, 300], fit: true});
    fire(popup, 'focus');
    popup.look();
    await popup.dealt[5];
    setBounds(popup.win, [1600, 230, 801, 600]);
    fire(popup, 'resize');
    setBounds(popup.win, [1600, 230, 800, 600]);
    fire(popup, 'resize');
    await lookAtRest(popup);
    assert.strictEqual(popup.asked[6], popup.asked[5]);
    assert.deepStrictEqual(popup.moves, [], 'a doubt ends with its bounds');
    // As it does when the window read no size for a while (hidden).
    setBounds(popup.win, [1600, 230, 800, 0]);
    fire(popup, 'resize');
    setBounds(popup.win, [1600, 230, 800, 600]);
    await lookAtRest(popup);
    assert.strictEqual(popup.asked[7], popup.asked[5]);
    assert.deepStrictEqual(popup.moves, [], 'no size is other bounds too');
  });
}

async function testWhatTheDaemonCannotTellMovesNothing() {
  await withPopup([100, 50, 800, 600], async (popup, daemon) => {
    const nowhere = says({position: null, fit: false});
    const gone = res => res.destroy();
    const answers = [
      nowhere, // no window, or several, of that size
      says({position: [2414, 235], fit: true}, 403), // a refusal, whatever it says
      says({}), // a daemon of an older release
      says('null'),
      says('<html>'), // not the daemon
      gone, // the daemon went away
      () => popup.abort(), // no answer within the deadline
    ];
    popup.look();
    for (const [index, answer] of answers.entries()) {
      daemon.answer = answer;
      fire(popup, 'focus');
      popup.look();
      assert.strictEqual(popup.asked.length, index + 1, `question ${index}`);
      await popup.dealt[index];
    }
    // Nor does it, or an answer that agrees with the page, leave the
    // bounds an answer found wrong before it in doubt: the answer
    // after it is the first again.
    const here = says({position: [100, 50], fit: true});
    for (const answer of [nowhere, gone, here, null]) {
      daemon.answer = says({position: [2414, 235], fit: true});
      fire(popup, 'focus');
      popup.look();
      await popup.dealt[popup.dealt.length - 1];
      if (!answer) break;
      daemon.answer = answer;
      await lookAtRest(popup);
    }
    assert.strictEqual(popup.asked.length, answers.length + 7);
    assert.deepStrictEqual(popup.moves, []);
  });
}

async function testFullScreenAndAPageOutOfViewAreLeftAlone() {
  await withPopup([0, 0, 1920, 1243], async (popup, daemon) => {
    popup.fullScreen = true;
    await lookAtRest(popup);
    assert.deepStrictEqual(popup.asked, [], 'full screen: moveTo would end it');
    // Full screen entered while the daemon answers.
    const kept = [];
    daemon.answer = res => kept.push(res);
    popup.fullScreen = false;
    popup.look();
    await waitFor(() => kept.length, 'the daemon is asked');
    popup.fullScreen = true;
    says({position: [2414, 235], fit: true})(kept[0]);
    // A question asked from here on is answered, so one too many fails
    // the count below instead of waiting on a held response.
    daemon.answer = says({position: [0, 0], fit: true});
    await popup.dealt[0];
    popup.fullScreen = false;
    await lookAtRest(popup);
    assert.strictEqual(popup.asked.length, 1, 'nothing wrong in full screen');
    // A page out of view (minimized, on another desktop) asks when it is back.
    popup.visibility = 'hidden';
    fire(popup, 'focus');
    popup.look();
    assert.strictEqual(popup.asked.length, 1, 'out of view');
    popup.visibility = 'visible';
    popup.look();
    await popup.dealt[1];
    popup.look();
    assert.strictEqual(popup.asked.length, 2, 'asked, and at rest');
    fire(popup, 'visibilitychange', popup.win.document);
    popup.look();
    assert.strictEqual(popup.asked.length, 3, 'back in view');
    await popup.dealt[2];
    // Bounds found wrong once wait while the page is out of view, and
    // an answer that comes for a page out of view moves nothing.
    daemon.answer = says({position: [2414, 235], fit: true});
    fire(popup, 'focus');
    popup.look();
    await popup.dealt[3];
    popup.visibility = 'hidden';
    popup.look();
    popup.look();
    assert.strictEqual(popup.asked.length, 4, 'not asked out of view');
    popup.visibility = 'visible';
    daemon.answer = res => kept.push(res);
    popup.look();
    await waitFor(() => kept.length === 2, 'the daemon is asked once more');
    popup.visibility = 'hidden';
    says({position: [2414, 235], fit: true})(kept[1]);
    await popup.dealt[4];
    assert.deepStrictEqual(popup.moves, []);
  });
}

async function testSeveralDisplaysAreLookedAtAgain() {
  await withPopup(
    [100, 50, 800, 600],
    async (popup, daemon) => {
      daemon.answer = says({position: [100, 50], fit: true});
      await lookAtRest(popup);
      for (let i = 0; i < 19; i++) popup.look();
      assert.strictEqual(popup.asked.length, 1, 'not for five seconds');
      popup.look();
      assert.strictEqual(popup.asked.length, 2, 'the twentieth look asks');
      await popup.dealt[1];
      popup.focused = false;
      for (let i = 0; i < 40; i++) popup.look();
      assert.strictEqual(popup.asked.length, 2, 'not a window in the back');
      popup.focused = true;
      popup.look();
      assert.strictEqual(popup.asked.length, 3, 'in front again');
      await popup.dealt[2];
    },
    'granted',
    {isExtended: true},
  );
}

async function testAWindowLargerThanItsScreenIsFitted() {
  // The stand-in screen is 1920 by 1243 points.
  await withPopup([100, 50, 2560, 1000], async (popup, daemon) => {
    // Displays that share their desktops: the window may lie across two.
    daemon.answer = says({position: [100, 50], fit: false});
    await lookAtRest(popup);
    await lookAtRest(popup);
    assert.strictEqual(popup.asked.length, 1, 'left as the user laid it');
    daemon.answer = says({position: [100, 50], fit: true});
    fire(popup, 'focus');
    popup.look();
    await popup.dealt[1];
    assert.deepStrictEqual(popup.moves, [], 'one answer moves nothing');
    await lookAtRest(popup);
    assert.deepStrictEqual(popup.moves, [[100, 50]], 'too wide: fitted');
    // As tall as the display it came from.
    setBounds(popup.win, [100, 50, 800, 1410]);
    await lookAtRest(popup);
    await lookAtRest(popup);
    assert.strictEqual(popup.asked[4], ASK + '100,50,800,1410');
    assert.strictEqual(popup.moves.length, 2, 'too tall: fitted');
    // Fitted, it is asked about and left alone.
    setBounds(popup.win, [55, 38, 1865, 1205]);
    daemon.answer = says({position: [55, 38], fit: true});
    await lookAtRest(popup);
    assert.strictEqual(popup.asked[5], ASK + '55,38,1865,1205');
    for (let i = 0; i < 40; i++) popup.look();
    assert.strictEqual(popup.asked.length, 6);
    assert.strictEqual(popup.moves.length, 2);
  });
}

async function main() {
  test('the popup keeps its bounds', testPopupBoundsAreKept);
  test('storage that throws is tolerated', testStorageThatThrowsIsTolerated);
  test('other windows are left alone', testOtherWindowsAreLeftAlone);
  test('the bounds go into the real localStorage', testRealLocalStorage);
  await test(
    'without the window-management permission nothing is asked',
    testNothingIsAskedWithoutThePermission,
  );
  await test(
    'bounds at rest are asked about, and left when the daemon agrees',
    testBoundsAtRestAreAskedAbout,
  );
  await test(
    'a window the browser lost is moved to where the window server has it',
    testALostWindowIsMovedToWhereItIs,
  );
  await test(
    'an answer counts for the bounds it was asked about',
    testAnAnswerCountsForTheBoundsItWasAskedAbout,
  );
  await test(
    'what the daemon cannot tell moves nothing',
    testWhatTheDaemonCannotTellMovesNothing,
  );
  await test(
    'full screen and a page out of view are left alone',
    testFullScreenAndAPageOutOfViewAreLeftAlone,
  );
  await test(
    'on several displays a window in front is looked at every five seconds',
    testSeveralDisplaysAreLookedAtAgain,
  );
  await test(
    'a window larger than its screen is fitted where displays have their own desktops',
    testAWindowLargerThanItsScreenIsFitted,
  );
  report('appWindowBounds');
}

main().then(
  () => process.exit(0),
  err => {
    console.error(err);
    process.exit(1);
  },
);
