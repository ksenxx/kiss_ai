// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
'use strict';

const assert = require('assert');
const fs = require('fs');
const path = require('path');
const {JSDOM, VirtualConsole} = require('jsdom');
const {installTokenisedCss} = require('./designTokens');
const {MEDIA, APP_SCRIPTS, APP_STYLES, mediaPath} = require('./mediaFiles');

// The page scripts in the order chat.html loads them.  makePage evals the
// four the chat always needs plus whatever `extraScripts` names, in this
// order, so a suite gets the same globals the browser page has.  A suite
// of a part of the page that not every installation has names the
// scripts of that part with addPageScripts.
const PAGE_SCRIPTS = [
  'panelCopy.js',
  'signInCard.js',
  'highlight.min.js',
  'marked.min.js',
  'tips.js',
  'api.js',
  'contentContextMenu.js',
  'treeContextMenu.js',
  'browserTab.js',
  'terminalTab.js',
  'pdfView.js',
  'projects.js',
  'connectorLogos.js',
  'mobileSwipe.js',
  'appWindow.js',
  'audioPrefs.js',
  'kissSounds.js',
  ...APP_SCRIPTS,
  'textAutocomplete.js',
  'searchSelect.js',
  'dragDrop.js',
  'main.js',
  'panelExpand.js',
  'voice.js',
];
// The scripts every page gets: the chat's, and the apps' but the
// Machines list (machinesPane.js), which a suite names when it wants
// the list in its window.
const DEFAULT_SCRIPTS = [
  'panelCopy.js',
  'api.js',
  ...APP_SCRIPTS.filter(name => name !== 'machinesPane.js'),
  'dragDrop.js',
  'main.js',
];

/**
 * Name further page scripts, which chat.html loads in this order right
 * after the script `after`, so that makePage takes them in
 * `extraScripts`.
 *
 * @param {string} after A page script makePage knows.
 * @param {Array<string>} names The scripts chat.html loads after it.
 */
function addPageScripts(after, names) {
  const at = PAGE_SCRIPTS.indexOf(after);
  assert.ok(at >= 0, after + ' is not a chat.html page script');
  PAGE_SCRIPTS.splice(at + 1, 0, ...names);
}

/**
 * chat.html with its placeholders filled and its script tags stripped.
 *
 * @param {{bodyClass?: string, modelName?: string,
 *   placeholders?: Object<string, string>}} [opts] `bodyClass` fills the
 *   `<body {{BODY_CLASS_ATTR}}>` placeholder (`'remote-chat'` builds the
 *   remote webapp page); `modelName` fills `{{MODEL_NAME}}` (default
 *   `'test-model'`); `placeholders` fills further `{{NAME}}` slots
 *   (`{PRODUCT_NAME: 'KISS Sorcar'}`).  Every other placeholder is
 *   blanked.
 */
function chatHtml(opts) {
  const {bodyClass = '', modelName = 'test-model', placeholders} = opts || {};
  const fills = Object.assign(
    {
      MODEL_NAME: modelName,
      BODY_CLASS_ATTR: bodyClass ? ' class="' + bodyClass + '"' : '',
    },
    placeholders,
  );
  const html = fs
    .readFileSync(path.join(MEDIA, 'chat.html'), 'utf8')
    .replace(/\{\{([A-Z_]+)\}\}/g, (m, name) => fills[name] || '');
  return html.replace(/<script[^>]*>[\s\S]*?<\/script>/g, '');
}

/**
 * A fresh jsdom window on chat.html with no page script loaded yet and
 * the scroll methods jsdom lacks stubbed out.
 *
 * @param {string|{runScripts?: string, url?: string|null,
 *   userAgent?: string, bodyClass?: string, modelName?: string,
 *   placeholders?: object, virtualConsole?: object}} [opts] The jsdom
 *   `runScripts` mode (default `'dangerously'`), either alone or in an
 *   options bag with the `chatHtml` options, the page `url` (default
 *   `https://localhost/`; `null` opens an opaque `about:blank` origin
 *   whose `localStorage` throws), the `navigator.userAgent` to report
 *   (jsdom ignores its own `userAgent` option, so it is defined on the
 *   navigator) and a jsdom `VirtualConsole` to receive the page's
 *   console output and jsdom errors (a `location.reload()` surfaces
 *   there as a "Not implemented: navigation" error).  `compactMode`
 *   is the Compact mode setting the browser kept (default `'off'`:
 *   the suites read the transcript without the mode, which is on by
 *   default; `null` keeps nothing, as a new browser does).
 * @returns {object} The window.
 */
function newDom(opts) {
  if (typeof opts === 'string') opts = {runScripts: opts};
  const {
    runScripts = 'dangerously',
    url = 'https://localhost/',
    userAgent,
    virtualConsole,
    compactMode = 'off',
  } = opts || {};
  const domOpts = {runScripts, pretendToBeVisual: true};
  if (url) domOpts.url = url;
  if (virtualConsole) domOpts.virtualConsole = virtualConsole;
  const dom = new JSDOM(chatHtml(opts), domOpts);
  const win = dom.window;
  if (url && compactMode !== null) {
    win.localStorage.setItem('kissCompactMode', compactMode);
  }
  if (userAgent) {
    Object.defineProperty(win.navigator, 'userAgent', {
      value: userAgent,
      configurable: true,
    });
  }
  win.Element.prototype.scrollIntoView = function () {};
  win.Element.prototype.scrollTo = function () {};
  win.HTMLElement.prototype.scrollTo = function () {};
  return win;
}

/**
 * Install a recording transport on *win*: `posted` collects every
 * message the page posts (queued, or live while the connection is up:
 * `setLive(false)` takes it down for `postLive`, which then refuses)
 * and the persisted state starts as *initialState*.
 *
 * @returns {{posted: Array<object>, getState: Function,
 *   setLive: Function}} The message ledger, a reader of the state the
 *   page last persisted, and the switch of the connection.
 */
function installRecordingTransport(win, initialState) {
  const posted = [];
  let state = initialState;
  let live = true;
  win.acquireTransport = function () {
    return {
      postMessage: msg => posted.push(msg),
      postLive: msg => live && posted.push(msg) > 0,
      getState: () => state,
      setState: s => {
        state = s;
      },
    };
  };
  return {
    posted,
    getState: () => state,
    setLive: value => {
      live = value;
    },
  };
}

/**
 * Build a jsdom chat page running the real panelCopy.js + api.js +
 * dragDrop.js + main.js over a recording transport.
 *
 * @param {{bodyClass?: string, modelName?: string, placeholders?: object,
 *   url?: string|null, userAgent?: string, initialState?: object,
 *   beforeScripts?: Function, extraScripts?: Array<string>,
 *   mainSource?: Function, sourceUrl?: string|Object<string, string>}}
 *   [opts]
 *   `bodyClass`, `modelName`, `placeholders`, `url` and `userAgent` go to
 *   `newDom`;
 *   `initialState` is what the transport's `getState()` returns before
 *   the page saves anything (a reload of an open chat);
 *   `beforeScripts(win)` runs after the transport is installed and
 *   before the scripts are eval'd (stub browser APIs there);
 *   `extraScripts` names further media scripts (`'marked.min.js'`,
 *   `'voice.js'`, …), eval'd with the defaults in chat.html order;
 *   `mainSource(src)` returns the main.js text to eval given the real
 *   one (a suite patching a constant);
 *   `sourceUrl` names the eval'd main.js for V8 (`//# sourceURL=…`), which
 *   the `*.coverage.js` gates use to find its coverage entries; an object
 *   names several scripts (`{'main.js': 'x-main.js', 'voice.js': …}`).
 * @returns {{win: object, posted: Array<object>, getState: Function,
 *   setLive: Function}} The window, every message the page posted in
 *   order, a reader of the state the page last persisted through the
 *   transport, and the switch of its connection (`postLive`).
 */
function makePage(opts) {
  const {
    initialState,
    beforeScripts,
    extraScripts = [],
    mainSource,
    sourceUrl,
  } = opts || {};
  const win = newDom(opts);
  const {posted, getState, setLive} = installRecordingTransport(
    win,
    initialState,
  );

  if (beforeScripts) beforeScripts(win);

  const unknown = extraScripts.find(name => !PAGE_SCRIPTS.includes(name));
  assert.ok(!unknown, unknown + ' is not a chat.html page script');
  const wanted = DEFAULT_SCRIPTS.concat(extraScripts);
  const sourceUrls =
    typeof sourceUrl === 'string' ? {'main.js': sourceUrl} : sourceUrl || {};
  for (const name of PAGE_SCRIPTS.filter(n => wanted.includes(n))) {
    let src = fs.readFileSync(mediaPath(name), 'utf8');
    if (name === 'main.js' && mainSource) src = mainSource(src);
    if (sourceUrls[name]) src += '\n//# sourceURL=' + sourceUrls[name];
    win.eval(src);
  }

  return {win, posted, getState, setLive};
}

/** Eval the scripts every page gets (DEFAULT_SCRIPTS) into *win*, in their order. */
function loadPageScripts(win) {
  for (const name of PAGE_SCRIPTS.filter(n => DEFAULT_SCRIPTS.includes(n))) {
    win.eval(fs.readFileSync(mediaPath(name), 'utf8'));
  }
}

/**
 * Build a chat page whose transport already holds one persisted tab
 * *tabId* (selected) and that has received the daemon's matching
 * `tabs_state` snapshot, as a reload of an open chat sees (an
 * `outside-only` jsdom: nothing but the test runs scripts in it).
 *
 * @param {string} tabId The persisted tab's id.
 * @returns {{win: object, posted: Array<object>, close: Function}} The
 *   window, every message it posted, and a closer for it.
 */
function makePreloadedPage(tabId) {
  const win = newDom('outside-only');
  const {posted} = installRecordingTransport(win, {
    tabs: [
      {title: 'new chat', chatId: tabId, backendChatId: '', parentTabId: ''},
    ],
    activeTabIndex: 0,
    chatId: tabId,
  });
  loadPageScripts(win);
  send(win, {
    type: 'tabs_state',
    tabs: [{tabId, chatId: '', title: 'new chat', workDir: ''}],
  });
  return {win, posted, close: () => win.close()};
}

/** Append media/`name` to *win*'s <head> as a <style>, as written. */
function appendCss(win, name) {
  const styleEl = win.document.createElement('style');
  styleEl.textContent = fs.readFileSync(mediaPath(name), 'utf8');
  win.document.head.appendChild(styleEl);
}

/**
 * Append media/main.css to *win*'s document as written, so a computed
 * style reads back a token as `var(--x)` and a suite can pin that a rule
 * uses the token.  For the concrete values use
 * designTokens.installTokenisedCss (or `loadRemoteCss(win, true)`).
 */
function loadMainCss(win) {
  appendCss(win, 'main.css');
}

/** Dispatch a bubbling click on `el` in `win`. */
function click(win, el) {
  const ev = new win.MouseEvent('click', {bubbles: true, cancelable: true});
  el.dispatchEvent(ev);
  return ev;
}

/**
 * Click the strip entry of an open tab, falling back to the page's
 * `switchToTab` when the strip does not list it (chat tabs have no
 * entry while the strip is hidden).
 */
function clickTab(win, tabId) {
  assert.ok(
    win._testApi.openTabs().some(t => t.id === tabId),
    `tab ${tabId} must be open`,
  );
  const el = win.document.querySelector(
    `#tab-list .chat-tab[data-tab-id=${JSON.stringify(tabId)}]`,
  );
  if (el) click(win, el);
  else win._testApi.switchToTab(tabId);
  assert.strictEqual(
    win._testApi.getActiveTabId(),
    tabId,
    `tab ${tabId} is on screen`,
  );
}

/** The element with `id`, asserting it exists. */
function byId(win, id) {
  const node = win.document.getElementById(id);
  assert.ok(node, `#${id} must exist`);
  return node;
}

/**
 * A `beforeScripts` hook: stand a recording `window.monaco` in for the
 * CDN build jsdom never fetches, so `ensureMonaco()` resolves at once.
 * Each `editor.create` is recorded as `{holder, editor, value, language,
 * opts, revealed}` (`revealed` lists the line numbers `setPosition` was
 * asked for; `opts` takes what `editor.updateOptions` is given, as the
 * options of a Monaco editor do); `editor._type(text)` edits the model
 * and fires its content listeners, and `editor._undo()` takes the last
 * edit back: the text and, as in Monaco, the model's alternative version
 * id are the earlier ones.
 *
 * @param {boolean} [install=true] `false` builds the stub without
 *   setting `win.monaco` (the CDN loader path runs); the returned array's
 *   `monaco` property is the stub, for the test to install later.
 * @returns {Array<object>} The record of every editor created.
 */
function stubMonaco(win, install = true) {
  const created = [];
  const monaco = {
    editor: {
      // main.js defines a kiss-light/kiss-dark theme from the page palette
      // before every create(); real Monaco always exposes both calls.
      defineTheme: () => {},
      setTheme: () => {},
      // Monaco's default font size off a Mac.
      EditorOptions: {fontSize: {defaultValue: 14}},
      create: (holder, opts) => {
        let value = String(opts.value === undefined ? '' : opts.value);
        let version = 1;
        let edits = 1;
        const undone = [];
        const listeners = [];
        const revealed = [];
        const model = {
          getAlternativeVersionId: () => version,
          onDidChangeContent: cb => listeners.push(cb),
          getValue: () => value,
          getLineCount: () => value.split('\n').length,
        };
        const editor = {
          getModel: () => model,
          setPosition: pos => revealed.push(pos.lineNumber),
          revealLineInCenter: () => {},
          getDomNode: () => holder,
          dispose: () => {},
          layout: () => {},
          focus: () => {},
          updateOptions: changed => Object.assign(opts, changed),
          _type: text => {
            undone.push({value, version});
            value = String(text);
            version = ++edits;
            listeners.slice().forEach(cb => cb());
          },
          _undo: () => {
            ({value, version} = undone.pop());
            listeners.slice().forEach(cb => cb());
          },
        };
        created.push({
          holder,
          editor,
          value: opts.value,
          language: opts.language,
          opts,
          revealed,
        });
        return editor;
      },
    },
  };
  created.monaco = monaco;
  if (install) win.monaco = monaco;
  return created;
}

/**
 * A `beforeScripts` hook: answer every `checkPaths` command the page
 * posts with the `pathsExist` reply the host would send, so file-path
 * links get linkified.  The command is still recorded in `posted`.
 *
 * @param {Function} [results] `results(msg)` returns the
 *   `{path: boolean}` map for one `checkPaths` message; by default every
 *   path exists.
 */
function answerCheckPaths(win, results) {
  const acquire = win.acquireTransport;
  win.acquireTransport = function () {
    const transport = acquire();
    const record = transport.postMessage;
    transport.postMessage = msg => {
      record(msg);
      if (msg.type !== 'checkPaths') return;
      send(win, {
        type: 'pathsExist',
        results: results
          ? results(msg)
          : Object.fromEntries(msg.paths.map(p => [p, true])),
        workDir: msg.workDir,
        tabId: msg.tabId,
      });
    };
    return transport;
  };
}

/**
 * A `beforeScripts` hook: record every `setTimeout` the page arms as
 * `{cb, ms, id, cleared, fired}` while still arming it for real, so a
 * suite can see which delays main.js chose, or fire one early with
 * fireCapturedTimers.  `clearTimeout` marks the entry `cleared`; a timer
 * that reaches its due time is marked `fired`, so a later drain does not
 * run it a second time.
 *
 * @param {Array} [timers=[]] The ledger to append to, for a caller that
 *   hands its own array out before the page boots.
 * @returns {Array<{cb: Function, ms: number, id: *, cleared: boolean,
 *   fired: boolean}>} The timers, in order.
 */
function captureTimers(win, timers = []) {
  const realSetTimeout = win.setTimeout;
  const realClearTimeout = win.clearTimeout;
  win.setTimeout = function (cb, ms, ...args) {
    const timer = {cb, ms, id: null, cleared: false, fired: false, args};
    timer.id = realSetTimeout.call(
      win,
      () => {
        timer.fired = true;
        cb(...args);
      },
      ms,
    );
    timers.push(timer);
    return timer.id;
  };
  win.clearTimeout = function (id) {
    for (const t of timers) if (t.id === id) t.cleared = true;
    realClearTimeout.call(win, id);
  };
  return timers;
}

/**
 * Cancel and run now every captureTimers timer armed since index *from*
 * (removing them from *timers*), instead of waiting for its due time.
 * A timer the page already cancelled, or that already fired, stays
 * quiet, as in a browser; so does one an earlier callback of the same
 * drain cancels, which is why each record leaves the ledger only when
 * its turn comes (the page's clearTimeout marks records it finds there).
 * A timer armed by a callback is not part of the batch.
 */
function fireCapturedTimers(win, timers, from = 0) {
  for (const t of timers.slice(from)) {
    const i = timers.indexOf(t);
    if (i >= 0) timers.splice(i, 1);
    if (t.cleared || t.fired) continue;
    win.clearTimeout(t.id);
    t.fired = true;
    t.cb(...t.args);
  }
}

function send(win, data) {
  win.dispatchEvent(new win.MessageEvent('message', {data}));
}

function sleep(ms) {
  return new Promise(r => setTimeout(r, ms));
}

/**
 * One timer turn of Node's own loop: every promise chain queued so far
 * (a page's `then` handlers, an end-of-tick coalescing timer of 0 ms)
 * has settled.
 */
function settle() {
  return sleep(0);
}

/**
 * A `beforeScripts` hook that runs animation frames synchronously, for
 * suites that assert right after a DOM update main.js defers to a frame.
 */
function stubRaf(win) {
  win.requestAnimationFrame = function (cb) {
    cb();
    return 0;
  };
  win.cancelAnimationFrame = function () {};
}

/**
 * Queue animation frames instead of running them, for suites that
 * assert on what main.js leaves pending or run frames at a chosen
 * moment.  Install it before main.js (a `beforeScripts` hook) or on a
 * page already made.
 *
 * @param {object} win The jsdom window.
 * @returns {{frames: Array<{id: number, cb: Function}>, run: Function}}
 *   `frames` is the pending queue in order (a cancelled frame leaves
 *   it); `run()` runs the frames queued so far, and the frames they
 *   queue in turn wait for the next `run()`.
 */
function queueRaf(win) {
  const frames = [];
  // The ids of the frames not yet run nor cancelled, queued or in a
  // batch some run() (nested or not) is dispatching: a frame cancelled
  // by an earlier frame must not run, as in a browser.
  const pending = new Set();
  let nextId = 0;
  win.requestAnimationFrame = function (cb) {
    const id = ++nextId;
    frames.push({id, cb});
    pending.add(id);
    return id;
  };
  win.cancelAnimationFrame = function (id) {
    const i = frames.findIndex(f => f.id === id);
    if (i >= 0) frames.splice(i, 1);
    pending.delete(id);
  };
  function run() {
    for (const f of frames.splice(0)) if (pending.delete(f.id)) f.cb();
  }
  return {frames, run};
}

/**
 * Load browserTab.js into the jsdom window `win` and mount a view of tab
 * `tab-1` in its body.  Install the window's stubs (frames, timers,
 * clock, screen) first.
 *
 * @param {object} win The jsdom window.
 * @returns {{view: object, sent: Array<object>, screen: Element}} the
 *   view, the messages it has sent so far (copies) and its screen.
 */
function mountBrowserTab(win) {
  win.eval(fs.readFileSync(path.join(MEDIA, 'browserTab.js'), 'utf8'));
  const sent = [];
  const view = win.BrowserTabView.create('tab-1', {
    send: msg => sent.push(JSON.parse(JSON.stringify(msg))),
  });
  win.document.body.appendChild(view.el);
  return {view, sent, screen: view.el.querySelector('.browser-screen')};
}

/**
 * The page is hidden, or seen again (*state*: 'hidden' or 'visible'),
 * as the browser says it: `visibilityState` and `hidden` agree, then
 * `visibilitychange` fires.
 */
function setPageVisibility(win, state) {
  Object.defineProperty(win.document, 'visibilityState', {
    configurable: true,
    get: () => state,
  });
  Object.defineProperty(win.document, 'hidden', {
    configurable: true,
    get: () => state === 'hidden',
  });
  win.document.dispatchEvent(new win.Event('visibilitychange'));
}

const DESKTOP_QUERY = '(min-width: 900px)';

/**
 * Install a fake window.matchMedia on which the desktop breakpoint
 * '(min-width: 900px)' reports `desktop` and every other query never
 * matches.  Install it before main.js is evaluated.
 *
 * @param {Window} win The jsdom window.
 * @param {boolean} desktop Whether the breakpoint matches at boot.
 * @returns {function(boolean)} `fire(matches)`: flip the breakpoint and
 *   notify the change listeners main.js registered on it.
 */
function fakeMatchMedia(win, desktop) {
  const listeners = [];
  const mql = {
    matches: desktop,
    media: DESKTOP_QUERY,
    addEventListener: (type, fn) => {
      if (type === 'change') listeners.push(fn);
    },
    removeEventListener: () => {},
    addListener: fn => listeners.push(fn),
    removeListener: () => {},
  };
  win.matchMedia = function (query) {
    if (query === DESKTOP_QUERY) return mql;
    return {
      matches: false,
      media: query,
      addEventListener: () => {},
      removeEventListener: () => {},
      addListener: () => {},
      removeListener: () => {},
    };
  };
  return function fire(matches) {
    mql.matches = matches;
    for (const fn of listeners.slice()) fn(mql);
  };
}

/**
 * Replace the window's setInterval/clearInterval with a virtual clock so
 * a periodic poll (the 5 s task-update poll) is fired deterministically
 * instead of waited out.  setTimeout stays real (message handlers
 * debounce with it).  Install it before main.js is evaluated.
 *
 * @param {Window} win The jsdom window.
 * @returns {{tick: function(number), intervals: Array}} `tick(ms)`
 *   advances the clock and runs every due interval callback in time
 *   order; `intervals` lists the live intervals as {id, cb, ms, next}.
 */
function fakeIntervals(win) {
  let now = 0;
  let nextId = 1;
  const intervals = [];
  win.setInterval = function (cb, ms, ...args) {
    // Clamped to 1 ms as browsers do: a 0 ms period would stay due
    // forever and `tick` would never return.
    const period = Math.max(1, Number(ms) || 0);
    const iv = {id: nextId++, cb, args, ms: period, next: now + period};
    intervals.push(iv);
    return iv.id;
  };
  win.clearInterval = function (id) {
    const i = intervals.findIndex(iv => iv.id === id);
    if (i >= 0) intervals.splice(i, 1);
  };
  function tick(ms) {
    const target = now + ms;
    for (;;) {
      const due = intervals.filter(iv => iv.next <= target);
      if (due.length === 0) break;
      due.sort((a, b) => a.next - b.next);
      const iv = due[0];
      now = iv.next;
      iv.next += iv.ms;
      iv.cb(...iv.args);
    }
    now = target;
  }
  return {tick, intervals};
}

/**
 * Poll `predicate` every 20 ms until it returns a truthy value (returned)
 * or `timeoutMs` pass (throws `message`).  The predicate is tested before
 * the deadline: a poll that resumes late still returns a met condition.
 */
async function waitFor(predicate, message, timeoutMs = 3000) {
  const deadline = Date.now() + timeoutMs;
  for (;;) {
    const value = predicate();
    if (value) return value;
    if (Date.now() < deadline) await sleep(20);
    else throw new Error(message || 'waitFor timed out');
  }
}

/**
 * A runner's `test(name, fn)` followed by `teardown()` once the test has
 * settled (e.g. workdir_helpers' closeWindows).  Await every call: the
 * teardown of a call that is not awaited runs under the tests after it.
 */
function withTeardown(test, teardown) {
  return async function testThenTeardown(name, fn) {
    await test(name, fn);
    teardown();
  };
}

/** The messages of `type` the page posted. */
function ofType(posted, type) {
  return posted.filter(m => m && m.type === type);
}

/** The messages of `type` the page posted, as plain objects without the type. */
function commandsOf(posted, type) {
  return ofType(posted, type).map(m => {
    const command = plain(m);
    delete command.type;
    return command;
  });
}

/** The last message of `type` the page posted, or null. */
function lastMsg(posted, type) {
  for (let i = posted.length - 1; i >= 0; i -= 1) {
    if (posted[i] && posted[i].type === type) return posted[i];
  }
  return null;
}

/** A `tabs_state` entry as the daemon's registry snapshot carries it. */
function snapshotEntry(tabId, title, chatId, workDir) {
  return {
    tabId: tabId,
    chatId: chatId || '',
    title: title || 'new chat',
    workDir: workDir || '',
  };
}

/** Resolve after `n` of the window's animation frames have run. */
function nextFrames(win, n = 3) {
  return new Promise(resolve => {
    let left = n;
    function step() {
      if (--left <= 0) return resolve();
      win.requestAnimationFrame(step);
    }
    win.requestAnimationFrame(step);
  });
}

/** Set `el.value` and dispatch the bubbling `input` event a keystroke would. */
function typeInto(win, el, value) {
  el.value = value;
  el.dispatchEvent(new win.Event('input', {bubbles: true}));
}

/**
 * Whether `el` is in the page and it and every ancestor up to #output
 * is displayed; a detached element is not.  `el` must be an element: a
 * missing one throws rather than passing either way.
 */
function isDisplayed(win, el) {
  assert.ok(el && el.nodeType === 1, 'isDisplayed needs an element');
  if (!win.document.contains(el)) return false;
  for (let n = el; n && n.nodeType === 1; n = n.parentElement) {
    if (win.getComputedStyle(n).getPropertyValue('display').trim() === 'none')
      return false;
    if (n.id === 'output') break;
  }
  return true;
}

/** The tabId main.js posted in its `ready` message. */
function readyTabId(posted) {
  const ready = posted.find(m => m.type === 'ready');
  assert.ok(ready && ready.tabId, 'the page posts ready with a tabId');
  return ready.tabId;
}

/** Send the configData that makes `dir` the global working directory. */
function sendWorkDir(win, dir) {
  send(win, {type: 'configData', config: {work_dir: dir}, apiKeys: {}});
}

/** Send the configData of a chat with no working directory. */
function sendEmptyWorkDir(win) {
  sendWorkDir(win, '');
}

/** The transcript element. */
function output(win) {
  return win.document.getElementById('output');
}

/** The history-list rows keyed by their title text. */
function rowsByTitle(win) {
  const list = win.document.getElementById('history-list');
  const map = {};
  list.querySelectorAll('.sidebar-item').forEach(r => {
    const t = r.querySelector('.sidebar-item-text');
    if (t) map[t.textContent] = r;
  });
  return map;
}

/** Whether the page is answering an ask_user_question. */
function answering(win) {
  return win.document.body.classList.contains('ask-answering');
}

/** Pick `value` in the chat's machine drop-down. */
function pickMachine(win, value) {
  const select = byId(win, 'chat-machine');
  select.value = value;
  select.dispatchEvent(new win.Event('change', {bubbles: true}));
}

/**
 * The model the picker's pill shows, without the U+200E marks
 * refreshModelLabel adds for its leading truncation.
 */
function modelLabel(win) {
  return byId(win, 'model-name').textContent.replace(/\u200e/g, '');
}

/** Open the model picker and click the row named exactly *model*. */
function pickModel(win, model) {
  click(win, byId(win, 'model-btn'));
  const item = Array.from(
    win.document.querySelectorAll('#model-list .model-item'),
  ).find(
    el =>
      el.querySelector('.model-item-name').textContent.replace(/\u200e/g, '') ===
      model,
  );
  assert.ok(item, 'the picker offers ' + model);
  click(win, item);
}

/**
 * The button of a drop-down of the top strip: what the user sees
 * and presses in place of the select `#selectId`, which is never shown
 * (`chat-machine`, `chat-workdir` or `chat-project`).
 */
function stripButton(win, selectId) {
  const button = byId(win, selectId + '-wrap').querySelector(
    '.strip-select-btn',
  );
  assert.ok(button, `#${selectId} has a button`);
  return button;
}

/** The entry that button shows: the text of its `.strip-select-label`. */
function stripLabel(win, selectId) {
  const label = stripButton(win, selectId).querySelector('.strip-select-label');
  assert.ok(label, `the button of #${selectId} has a label`);
  return label.textContent;
}

/**
 * Open a chat on a running `task` the way the daemon does when the user
 * submits a prompt, up to the prompt echo: an empty `task_events` for the
 * chat, then `status running`.  `posted` is the page's ledger (for its
 * ready tabId).
 */
function openRunningTask(win, posted, task) {
  send(win, {
    type: 'task_events',
    events: [],
    task,
    tabId: readyTabId(posted),
    chat_id: 'chat-' + task.replace(/\W+/g, '-'),
  });
  send(win, {type: 'status', running: true});
}

/** openRunningTask, then the daemon's prompt echo. */
function startTask(win, posted, task) {
  openRunningTask(win, posted, task);
  send(win, {type: 'prompt', text: task});
}

/**
 * Mirror one registry chat (tab `a1`, chat `chat-1`, in `/ws`) and replay
 * its empty transcript: a page showing one idle chat.
 */
function openChat(win) {
  send(win, {
    type: 'tabs_state',
    tabs: [{tabId: 'a1', chatId: 'chat-1', title: 'a1', workDir: '/ws'}],
  });
  send(win, {type: 'task_events', tabId: 'a1', task: 'the task', events: []});
}

/**
 * What a collapse header reads as: its title and its preview span, which
 * the stylesheet sets apart with a margin, joined by one space.
 */
function headerText(hdr) {
  return Array.from(hdr.childNodes)
    .map(n => n.textContent.replace(/\s+/g, ' ').trim())
    .filter(Boolean)
    .join(' ');
}

/** Fold `panel` (the streaming sweep may have already) and read its header. */
function collapsedHeaderText(panel) {
  const hdr = panel.querySelector('.collapse-header');
  if (!panel.classList.contains('collapsed')) hdr.click();
  assert.ok(panel.classList.contains('collapsed'));
  return headerText(hdr);
}

/**
 * The transcript of `win` serialized the way a shared page is and
 * re-driven by media/share.js in a fresh window, which is returned
 * (close it when done).  `win` is closed.
 */
function shareTranscript(win) {
  const html =
    '<!doctype html><html><body><div id="output">' +
    output(win).innerHTML +
    '</div></body></html>';
  win.close();
  const dom = new JSDOM(html, {
    runScripts: 'dangerously',
    url: 'https://localhost/',
  });
  dom.window.eval(fs.readFileSync(path.join(MEDIA, 'share.js'), 'utf8'));
  return dom.window;
}

/**
 * The header text of every `.tc` panel on a shared page, each folded by
 * share.js itself: a panel the live sweep had folded is opened first and
 * its serialized preview overwritten, so the text is share.js's own.
 */
function foldedShareHeaders(sw) {
  return Array.from(sw.document.querySelectorAll('.tc')).map(p => {
    const hdr = p.querySelector('.collapse-header');
    if (p.classList.contains('collapsed')) hdr.click();
    hdr.querySelector('.collapse-preview').textContent = 'stale';
    hdr.click();
    assert.ok(p.classList.contains('collapsed'), 'share.js folds the panel');
    return headerText(hdr);
  });
}

/**
 * The html frames of the content views on screen (a background content
 * tab keeps its view in the DOM, hidden).
 */
function htmlFrames(win) {
  return Array.from(
    win.document.querySelectorAll('.content-html-frame'),
  ).filter(f => f.closest('.content-tab-view').style.display !== 'none');
}

/** The srcdoc of the one html frame on screen. */
function activeFrameDoc(win) {
  const fr = htmlFrames(win);
  assert.strictEqual(fr.length, 1, 'exactly one html frame on screen');
  return fr[0].srcdoc;
}

/** A panel's time-spent label ("1m 2.5s", "2.5s", "40ms") in ms, else NaN. */
function parsePanelTimeMs(text) {
  const t = String(text || '').trim();
  let m = t.match(/^(\d+)m\s+(\d+(?:\.\d+)?)s$/);
  if (m) return (parseInt(m[1], 10) * 60 + parseFloat(m[2])) * 1000;
  m = t.match(/^(\d+(?:\.\d+)?)s$/);
  if (m) return parseFloat(m[1]) * 1000;
  m = t.match(/^(\d+)ms$/);
  if (m) return parseInt(m[1], 10);
  return NaN;
}

/** Open a second chat tab; `{api, first, second}` with `second` active. */
function twoTabs(win) {
  const api = win._testApi;
  assert.ok(api, '_testApi must be exposed by main.js');
  const first = api.getActiveTabId();
  api.createNewTab();
  const second = api.getActiveTabId();
  assert.ok(second && second !== first, 'a fresh second tab must be active');
  return {api, first, second};
}

/**
 * Mount a tips sheet showing `tips` (markdown strings) the way tips.js
 * does for the Tips button, and return its `<kiss-tips-panel>`.
 */
function showTips(win, tips) {
  const el = win.document.createElement('kiss-tips-panel');
  el.tips = tips;
  win.document.body.appendChild(el);
  return el;
}

/**
 * Record every `win.setTimeout(fn, ms)` armed with exactly *ms* instead
 * of scheduling it, honouring `clearTimeout`; other delays run for real.
 * Unlike captureTimers the recorded timers never fire on their own: the
 * test fires the surviving ones with fireTimers, so no wall-clock sleep
 * decides whether a stale timer lands before or after a later click.
 *
 * @returns {Array<{fn: Function, cleared: boolean, fired: boolean}>} The
 *   timers, in order; a fired one is marked `fired` and never runs again.
 */
function recordTimers(win, ms) {
  const timers = [];
  const realSetTimeout = win.setTimeout;
  const realClearTimeout = win.clearTimeout;
  win.setTimeout = function (fn, delay, ...args) {
    if (delay !== ms) return realSetTimeout.call(win, fn, delay, ...args);
    const timer = {fn, cleared: false, fired: false, args};
    timers.push(timer);
    return timer;
  };
  win.clearTimeout = function (handle) {
    if (handle && typeof handle === 'object') handle.cleared = true;
    else realClearTimeout.call(win, handle);
  };
  return timers;
}

/**
 * Run every timer of recordTimers in *timers* that was neither cleared
 * nor fired yet, once: draining the same ledger again runs nothing.  A
 * timer armed by a callback is not part of the batch (it waits for the
 * next drain), and one cancelled by an earlier callback stays quiet.
 */
function fireTimers(timers) {
  for (const timer of timers.slice()) {
    if (timer.cleared || timer.fired) continue;
    timer.fired = true;
    timer.fn(...timer.args);
  }
}

/**
 * Style *win* the way web_server.py serves chat.html: main.css plus
 * remote-codex.css in <head> and `remote-chat` on <body>.  With `tokens`
 * the design tokens are inlined (see designTokens.js), so computed
 * spacing/font/colour values come back concrete; without it `var(--x)`
 * values are left as written.
 */
function loadRemoteCss(win, tokens) {
  for (const name of ['main.css', ...APP_STYLES, 'remote-codex.css']) {
    if (tokens) installTokenisedCss(win, name);
    else appendCss(win, name);
  }
  win.document.body.classList.add('remote-chat');
}

/**
 * Make the page persist its state (a `pagehide`) and return the drafts
 * it saved, `{tabId: text}` (`{}` when none).
 */
function persistedDrafts(win, getState) {
  win.dispatchEvent(new win.Event('pagehide'));
  return (getState() || {}).inputDrafts || {};
}

/**
 * Give the page what the split layout's resizer needs and jsdom lacks:
 * recording pointer capture and a `matchMedia` answering `desktop` for
 * the desktop query.  Usable as a `beforeScripts` hook.
 *
 * @returns {{fireChange: Function, captured: Array, released: Array}}
 *   fakeMatchMedia's `fireChange(matches)` and the pointer ids
 *   `setPointerCapture` / `releasePointerCapture` were called with.
 */
function stubDesktop(win, desktop = true) {
  const captured = [];
  const released = [];
  win.Element.prototype.setPointerCapture = function (id) {
    captured.push(id);
  };
  win.Element.prototype.releasePointerCapture = function (id) {
    released.push(id);
  };
  return {fireChange: fakeMatchMedia(win, desktop), captured, released};
}

/**
 * Class-keyed fake scroll geometry (`win._geoByClass[className] =
 * {sh, ch}`) for panels created *during* event handling; a per-element
 * `fakeGeometry` own property still takes precedence.  Install from
 * `beforeScripts`.
 */
function stubGeometry(win) {
  const geoByClass = {};
  win._geoByClass = geoByClass;
  Object.defineProperty(win.Element.prototype, 'scrollHeight', {
    configurable: true,
    get() {
      for (const k in geoByClass)
        if (this.classList && this.classList.contains(k))
          return geoByClass[k].sh;
      return 0;
    },
  });
  Object.defineProperty(win.Element.prototype, 'clientHeight', {
    configurable: true,
    get() {
      for (const k in geoByClass)
        if (this.classList && this.classList.contains(k))
          return geoByClass[k].ch;
      return 0;
    },
  });
}

/** Make `el` report the live `geo.sh` / `geo.ch` as scroll geometry. */
function fakeGeometry(el, geo) {
  Object.defineProperty(el, 'scrollHeight', {
    get: () => geo.sh,
    configurable: true,
  });
  Object.defineProperty(el, 'clientHeight', {
    get: () => geo.ch,
    configurable: true,
  });
}

/** The scrollTop at the bottom of an element with geometry `geo`. */
function bottom(geo) {
  return Math.max(0, geo.sh - geo.ch);
}

/**
 * Hide the welcome card and mark the ready tab's task as running (a
 * `status` only, no prompt echo: see `startTask` for the full open).
 * Returns the tabId.
 */
function startRunningTask(win, posted) {
  const tabId = readyTabId(posted);
  win._testApi.hideWelcome();
  send(win, {
    type: 'status',
    running: true,
    tabId,
    startTs: Date.now() - 2000,
  });
  return tabId;
}

/**
 * Stream `n` complete Read tool panels (call + result) into `win`,
 * numbered from `offset` (default 0).
 */
function sendToolPanels(win, n, offset = 0) {
  for (let i = offset; i < offset + n; i++) {
    send(win, {type: 'tool_call', name: 'Read', path: '/tmp/f' + i + '.txt'});
    send(win, {type: 'tool_result', name: 'Read', content: 'data ' + i});
  }
}

/** Every summary tool panel in the output, in document order. */
function summaryPanels(win) {
  return Array.from(output(win).querySelectorAll('.tc.tc-summary'));
}

/**
 * Dispatch `n` bubbling, cancelable wheel events of `deltaY` on `el`
 * (negative scrolls up), the way a reader overscrolls the transcript.
 */
function wheel(win, el, deltaY, n = 1) {
  for (let i = 0; i < n; i++) {
    el.dispatchEvent(
      new win.WheelEvent('wheel', {deltaY, bubbles: true, cancelable: true}),
    );
  }
}

/** The `getAdjacentTask` commands the page posted so far, in order. */
function getAdjacent(posted) {
  return ofType(posted, 'getAdjacentTask');
}

/**
 * Show the finished history task '42' ("My old task") on the page's ready
 * tab, with #output's geometry faked (3000 tall, 500 visible) so that an
 * edge overscroll can fire.
 *
 * @returns {{tabId: string, O: Element}} The tab and its #output.
 */
function showHistoryTask(win, posted) {
  const tabId = readyTabId(posted);
  const O = win.document.getElementById('output');
  fakeGeometry(O, {sh: 3000, ch: 500});
  send(win, {
    type: 'task_events',
    tabId,
    chat_id: 'chat-abc',
    task_id: '42',
    task: 'My old task',
    events: [{type: 'system_output', text: 'hello\n'}],
  });
  return {tabId, O};
}

/** A page past the welcome screen showing showHistoryTask's task. */
function historyTaskPage() {
  const {win, posted} = makePage();
  win._testApi.hideWelcome();
  return {win, posted, ...showHistoryTask(win, posted)};
}

/**
 * A jsdom VirtualConsole that counts the page's reloads into *reloads*:
 * jsdom cannot navigate, so every `window.location.reload()` surfaces
 * there as a "Not implemented: navigation" jsdomError.  Any other
 * jsdomError is printed, not dropped.
 */
function reloadCountingConsole(reloads) {
  const virtualConsole = new VirtualConsole();
  virtualConsole.on('jsdomError', err => {
    if (/navigation/.test(String(err && err.message))) reloads.push(1);
    else console.error(err);
  });
  return virtualConsole;
}

/**
 * Replace `win.navigator.clipboard` with a recorder whose `writeText`
 * resolves at once.  Usable from `beforeScripts`.
 *
 * @returns {{writes: string[], last: Function}} Every text written, in
 *   order, and `last()` = the latest one (null before any write).
 */
function stubClipboard(win) {
  const writes = [];
  Object.defineProperty(win.navigator, 'clipboard', {
    configurable: true,
    value: {
      writeText: text => {
        writes.push(String(text));
        return Promise.resolve();
      },
    },
  });
  return {writes, last: () => (writes.length ? writes[writes.length - 1] : null)};
}

/**
 * A remote-chat page (the surface with the #chat-machine drop-down),
 * restored from the webview *state* it persisted when one is given.
 *
 * @returns {{win: object, posted: Array<object>, state: Function}}
 *   `state()` is what the page persists now.
 */
function makeRemoteChatPage(state) {
  const {win, posted, getState} = makePage({
    bodyClass: 'remote-chat',
    initialState: state || undefined,
  });
  return {win, posted, state: getState};
}

/**
 * The per-chat machine picks a makeRemoteChatPage page persists, as a
 * plain object of this realm (the page's objects have the page's
 * prototypes, which deepStrictEqual compares).
 */
function persistedPicks(state) {
  return JSON.parse(JSON.stringify(state().tabMachinePicks));
}

/**
 * Deliver the daemon's `tabs_state` registry snapshot of `entries`, each
 * `{tabId, title, chatId, workDir, scopeWorkDir}` built by snapshotEntry
 * (every field but `tabId` optional; `scopeWorkDir` is sent when given).
 */
function sendTabsState(win, entries) {
  const tabs = entries.map(e => {
    const tab = snapshotEntry(e.tabId, e.title, e.chatId, e.workDir);
    if (e.scopeWorkDir) tab.scopeWorkDir = e.scopeWorkDir;
    return tab;
  });
  send(win, {type: 'tabs_state', tabs});
}

/**
 * Give `win` the xterm.js stand-ins terminalTab.js drives (jsdom has
 * neither xterm nor ResizeObserver): a `Terminal` that keeps the options
 * it was made with, what it is written and pasted, its focus count, its
 * key / data / resize callbacks and its disposal; a `FitAddon` that counts its
 * fits; a `ResizeObserver` that keeps its callback and its
 * disconnection.
 *
 * @returns {{terminals: Array<object>, fits: Array<number>,
 *   observers: Array<object>}} every terminal, fit and observer made.
 */
function installXtermStub(win) {
  const terminals = [];
  const fits = [];
  const observers = [];
  win.Terminal = class {
    constructor(options) {
      this.cols = 80;
      this.rows = 24;
      this.options = Object.assign({}, options);
      this.written = '';
      this.pasted = [];
      this.focused = 0;
      this.disposed = false;
      terminals.push(this);
    }
    open() {}
    loadAddon() {}
    attachCustomKeyEventHandler(handler) {
      this.keyHandler = handler;
    }
    write(text) {
      this.written += text;
    }
    paste(text) {
      this.pasted.push(text);
    }
    onData(cb) {
      this.dataCb = cb;
    }
    onResize(cb) {
      this.resizeCb = cb;
    }
    focus() {
      this.focused++;
    }
    getSelection() {
      return '';
    }
    dispose() {
      this.disposed = true;
    }
  };
  win.FitAddon = {
    FitAddon: class {
      fit() {
        fits.push(1);
      }
    },
  };
  win.ResizeObserver = class {
    constructor(cb) {
      this.cb = cb;
      this.disconnected = false;
      observers.push(this);
    }
    observe() {}
    disconnect() {
      this.disconnected = true;
    }
  };
  return {terminals, fits, observers};
}

/**
 * Lay out #output, which jsdom does not: a `viewH` px tall, 400 px wide
 * scroller whose element children stack from its top, `heightOf(child)`
 * px each, shifted up by its scrollTop.  The task panel that opens a
 * neighbour's container (`.adjacent-task`: its first child) starts
 * 20 px under the container's top, as in the app (the container's
 * border and padding, the panel's margin), and is 40 px tall.  It is
 * installed on the element prototype, so it works before or after the
 * page scripts run; every other element keeps jsdom's empty geometry.
 */
function stackOutputLayout(win, heightOf, viewH) {
  const proto = win.Element.prototype;
  const jsdomRect = proto.getBoundingClientRect;
  function isOutput(el) {
    return el.id === 'output';
  }
  function rect(top, height) {
    return {top, bottom: top + height, height, left: 0, right: 400, width: 400};
  }
  Object.defineProperty(proto, 'scrollHeight', {
    configurable: true,
    get() {
      if (!isOutput(this)) return 0;
      let total = 0;
      for (const row of this.children) total += heightOf(row);
      return total;
    },
  });
  Object.defineProperty(proto, 'clientHeight', {
    configurable: true,
    get() {
      return isOutput(this) ? viewH : 0;
    },
  });
  proto.getBoundingClientRect = function () {
    if (isOutput(this)) return rect(0, viewH);
    const parent = this.parentElement;
    const opensNeighbour =
      !!parent &&
      parent.classList.contains('adjacent-task') &&
      parent.firstElementChild === this;
    const own = opensNeighbour ? parent : this;
    const O = own.parentElement;
    if (!O || !isOutput(O)) return jsdomRect.call(this);
    let top = 0;
    for (const row of O.children) {
      if (row === own) break;
      top += heightOf(row);
    }
    return opensNeighbour
      ? rect(top - O.scrollTop + 20, 40)
      : rect(top - O.scrollTop, heightOf(own));
  };
}

/** A real, valid 1x1 transparent PNG, base64-encoded. */
const PNG_B64 =
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGNg' +
  'YGBgAAAABQABh6FO1AAAAABJRU5ErkJggg==';

/** Every open tab ID in tab order, copied into Node's Array realm. */
function tabIds(win) {
  return Array.from(win._testApi.openTabs(), t => t.id);
}

/** The open tab `tabId`'s record, or null when no such tab is open. */
function tabRecord(win, tabId) {
  return win._testApi.openTabs().find(t => t.id === tabId) || null;
}

/** Assert that no toast (`.kiss-notification`) is on screen `where`. */
function assertNoToast(win, where) {
  assert.strictEqual(
    win.document.querySelectorAll('.kiss-notification').length,
    0,
    'no toast ' + where,
  );
}

/** The text of the notice `id` of the page; '' when it shows none. */
function noticeText(win, id) {
  const notice = win.document.querySelector(
    '.kiss-notification[data-notification-id="' + id + '"]',
  );
  return notice ? notice.textContent : '';
}

/** The ids on the tab strip (`#tab-list .chat-tab`), in strip order. */
function stripIds(win) {
  return Array.from(win.document.querySelectorAll('#tab-list .chat-tab'))
    .filter(el => !!el.dataset.tabId)
    .map(el => el.dataset.tabId);
}

/** The untrimmed text of the element with `id`. */
function rowText(win, id) {
  return win.document.getElementById(id).textContent;
}

/** Wait for Node's check phase, preserving setImmediate scheduling. */
function flushMicrotasks() {
  return new Promise(resolve => setImmediate(resolve));
}

/** Normalize JSON values from another JavaScript realm for strict comparison. */
function plain(value) {
  return JSON.parse(JSON.stringify(value));
}

/** deepStrictEqual of *actual*, taken through plain, and *expected*. */
function assertPlainEqual(actual, expected, message) {
  assert.deepStrictEqual(plain(actual), expected, message);
}

/** The promptlet panel's rows in display order. */
function promptletRows(doc) {
  return Array.from(doc.getElementById('tricks-list').children);
}

/** makePage(opts), past the launch state and the welcome screen. */
function makeLaunchedPage(opts) {
  const page = makePage(opts);
  page.win._testApi.endLaunch();
  page.win._testApi.hideWelcome();
  return page;
}

/** Every key and value of the page's localStorage, as a plain object. */
function storageSnapshot(win) {
  const items = {};
  for (let i = 0; i < win.localStorage.length; i++) {
    const k = win.localStorage.key(i);
    items[k] = win.localStorage.getItem(k);
  }
  return items;
}

/** The inline ghost suggestion's text, '' when none is painted. */
function ghostText(win) {
  const el = win.document
    .getElementById('ghost-overlay')
    .querySelector('.ghost-text');
  return el ? el.textContent : '';
}

/** The section labels of the completions picker, top to bottom. */
function pickerSections(win) {
  return Array.from(
    win.document.querySelectorAll('#autocomplete .ac-section'),
    e => e.textContent,
  );
}

/** The three texts of the status row. */
function statusMetrics(win) {
  const doc = win.document;
  return {
    tokens: doc.getElementById('status-tokens').textContent,
    budget: doc.getElementById('status-budget').textContent,
    steps: doc.getElementById('status-steps').textContent,
  };
}

module.exports = {
  plain,
  assertPlainEqual,
  promptletRows,
  tabIds,
  tabRecord,
  assertNoToast,
  noticeText,
  stripIds,
  makeLaunchedPage,
  storageSnapshot,
  ghostText,
  pickerSections,
  statusMetrics,
  showHistoryTask,
  historyTaskPage,
  reloadCountingConsole,
  rowText,
  flushMicrotasks,
  queueRaf,
  mountBrowserTab,
  showTips,
  MEDIA,
  newDom,
  addPageScripts,
  makePage,
  loadPageScripts,
  makePreloadedPage,
  loadMainCss,
  loadRemoteCss,
  click,
  clickTab,
  byId,
  send,
  sleep,
  settle,
  stubRaf,
  stubMonaco,
  answerCheckPaths,
  captureTimers,
  fireCapturedTimers,
  fakeMatchMedia,
  setPageVisibility,
  fakeIntervals,
  waitFor,
  withTeardown,
  ofType,
  commandsOf,
  readyTabId,
  sendWorkDir,
  sendEmptyWorkDir,
  output,
  rowsByTitle,
  answering,
  pickMachine,
  modelLabel,
  pickModel,
  stripButton,
  stripLabel,
  lastMsg,
  snapshotEntry,
  nextFrames,
  isDisplayed,
  openRunningTask,
  startTask,
  openChat,
  headerText,
  collapsedHeaderText,
  shareTranscript,
  foldedShareHeaders,
  htmlFrames,
  activeFrameDoc,
  parsePanelTimeMs,
  twoTabs,
  typeInto,
  recordTimers,
  fireTimers,
  persistedDrafts,
  stubDesktop,
  stubGeometry,
  fakeGeometry,
  bottom,
  startRunningTask,
  sendToolPanels,
  summaryPanels,
  wheel,
  getAdjacent,
  stubClipboard,
  makeRemoteChatPage,
  persistedPicks,
  sendTabsState,
  installXtermStub,
  stackOutputLayout,
  PNG_B64,
};
