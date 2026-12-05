// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

'use strict';

const assert = require('assert');
const fs = require('fs');
const path = require('path');
const {JSDOM, VirtualConsole} = require('jsdom');
const {fakeIntervals, sleep} = require('./simplify2_harness');
const {
  installFakeWebSocket,
  installFakeTimers,
  readShimJs,
  bootShim,
  ok,
  fail,
} = require('./transport_page_helpers');
const {freezeClock} = require('./history_helpers');

const FROZEN_NOW_MS = 1_700_000_000_000;

const MEDIA = path.resolve(__dirname, '..', 'media');

// The asset-load guard is the page's first <head> script (_build_html
// inlines it into chat.html's HEAD_SCRIPT placeholder), installed before
// any stylesheet or script.
function readAssetGuardJs() {
  return fs.readFileSync(path.join(MEDIA, 'assetLoadGuard.js'), 'utf-8');
}

function buildDom(opts) {
  opts = opts || {};
  const modal = opts.noModal
    ? ''
    : `
      <div id="auth-modal" style="display:none;">
        <input id="auth-modal-input" type="password">
        <div id="auth-modal-error" role="alert"></div>
        <button id="auth-modal-ok"></button>
        <button id="auth-modal-cancel"></button>
      </div>`;
  const msgNode = opts.noModal
    ? ''
    : '<div id="kiss-server-loading-msg" class="kiss-server-loading-msg">' +
      'KISS Sorcar Server is starting ...</div>';
  const head = opts.offlineShell
    ? '<meta name="kiss-offline-shell" content="1">'
    : '';
  const html = `<!DOCTYPE html><html><head>${head}</head><body>
    <div id="kiss-server-loading" role="status">${msgNode}</div>
    <div id="app" style="display:none;">${modal}
    </div>
  </body></html>`;
  const jsdomOpts = {
    runScripts: 'outside-only',
    pretendToBeVisual: true,
  };
  if (!opts.opaqueOrigin) jsdomOpts.url = 'https://example.test/';
  if (opts.silent) jsdomOpts.virtualConsole = new VirtualConsole();
  if (opts.reloads) {
    // jsdom cannot navigate: every window.location.reload() surfaces
    // as a "Not implemented: navigation" jsdomError, which is how the
    // tests count reload requests.
    const vc = new VirtualConsole();
    vc.on('jsdomError', err => {
      if (/navigation/.test(String(err && err.message))) opts.reloads.push(1);
    });
    jsdomOpts.virtualConsole = vc;
  }
  const dom = new JSDOM(html, jsdomOpts);
  // The shim's overlay escalation, lockout and reload budgets are windows
  // of the page's clock: every page reads a frozen one (a scenario that
  // needs time to pass moves it itself), and fixtures date from it.
  freezeClock(dom.window, FROZEN_NOW_MS);
  return dom;
}

function wireOverlayContract(window) {
  function setServerLoading(loading) {
    const overlay = window.document.getElementById('kiss-server-loading');
    const app = window.document.getElementById('app');
    if (overlay) overlay.style.display = loading ? '' : 'none';
    if (app) app.style.display = loading ? 'none' : '';
  }
  window.addEventListener('message', ev => {
    const d = ev.data;
    if (d && d.type === 'daemonStatus') setServerLoading(!d.connected);
  });
}

/**
 * Wrap `window.setTimeout` / `clearTimeout` so every timer still runs
 * for real but is also recorded as `{id, fn, ms, ran, cleared}`, which
 * lets `fireReconnect` fire the shim's jittered (0.5-60 s) reconnect
 * backoff at once instead of sleeping across it.
 */
function recordTimers(window) {
  const timers = [];
  const realSetTimeout = window.setTimeout;
  const realClearTimeout = window.clearTimeout;
  window.setTimeout = function (fn, ms, ...args) {
    const timer = {fn, ms, ran: false, cleared: false};
    timer.id = realSetTimeout.call(
      window,
      () => {
        timer.ran = true;
        fn(...args);
      },
      ms,
    );
    timers.push(timer);
    return timer.id;
  };
  window.clearTimeout = function (id) {
    const timer = timers.find(t => t.id === id);
    if (timer) timer.cleared = true;
    return realClearTimeout.call(window, id);
  };
  // For fireReconnect: some blocks later replace window.clearTimeout
  // with one that throws, to pin the shim's tolerance of that.
  timers.cancel = id => realClearTimeout.call(window, id);
  return timers;
}

/**
 * Fire the shim's pending reconnect backoff (the last recorded timer of
 * 500 ms or more that neither ran nor was cleared) now, cancelling its
 * real timer, and return the socket it opened.
 */
function fireReconnect(pg) {
  const {sockets, timers} = pg;
  const pending = timers.filter(t => !t.ran && !t.cleared && t.ms >= 500);
  assert.ok(
    pending.length > 0,
    'the shim must have a reconnect backoff pending',
  );
  const timer = pending[pending.length - 1];
  const before = sockets.length;
  timers.cancel(timer.id);
  timer.ran = true;
  timer.fn();
  assert.strictEqual(
    sockets.length,
    before + 1,
    'firing the backoff timer must open the next socket',
  );
  return sockets[before];
}

/**
 * A page with the overlay contract, a fake WebSocket and the timer
 * recorder wired, ready for `bootShim`; *opts* are `buildDom`'s
 * switches, plus `noOverlay` to leave the overlay contract out.  The
 * `statuses` / `appFrames` arrays collect the `daemonStatus` frames,
 * respectively every other frame, the shim posts to the app.
 */
function page(opts) {
  opts = opts || {};
  const {window} = buildDom(opts);
  const sockets = [];
  installFakeWebSocket(window, sockets, {connecting: true});
  const timers = recordTimers(window);
  if (!opts.noOverlay) wireOverlayContract(window);
  const statuses = [];
  const appFrames = [];
  window.addEventListener('message', ev => {
    if (!ev.data) return;
    if (ev.data.type === 'daemonStatus') statuses.push(ev.data);
    else appFrames.push(ev.data);
  });
  return {window, sockets, timers, statuses, appFrames, reloads: opts.reloads};
}

function isVisible(el) {
  return el.style.display !== 'none';
}

function tick() {
  return sleep(5);
}

// Frames dispatched into the page arrive as jsdom objects whose
// prototype differs from a literal's; compare them as plain data.
function plain(x) {
  return JSON.parse(JSON.stringify(x));
}

// The offline app-shell service worker is registered best-effort: a
// rejected registration (self-signed certificate) and a throwing one
// (no secure context) must both leave the shim running.
function installFakeServiceWorker(window, mode, calls) {
  Object.defineProperty(window.navigator, 'serviceWorker', {
    configurable: true,
    value: {
      register(url, opts) {
        calls.push({url, opts});
        if (mode === 'throw') throw new Error('SecurityError');
        return Promise.reject(new Error('SSL certificate error'));
      },
    },
  });
}

/**
 * Give `window` a `fetch` that plays the daemon's two sign-in routes:
 * every request to them is recorded with the means to answer it
 * (`answer(json)`, `fail()` for a dead link, `answerHtml()` for a
 * proxy's error page).  The shim's other request, GET /api/daemon after
 * `auth_ok`, gets a 404, which it ignores.
 */
function installSignInFetch(window) {
  const requests = [];
  window.fetch = function (path, opts) {
    if (!path.startsWith('/api/sign-in/')) {
      return Promise.resolve({ok: false, status: 404});
    }
    return new Promise((resolve, reject) => {
      const request = {
        path,
        opts,
        answer: body => resolve({json: () => Promise.resolve(body)}),
        fail: () => reject(new TypeError('Failed to fetch')),
        answerHtml: () =>
          resolve({json: () => Promise.reject(new SyntaxError('not JSON'))}),
      };
      requests.push(request);
      if (opts.signal) {
        const abort = () => reject(new window.DOMException('Aborted', 'AbortError'));
        if (opts.signal.aborted) abort();
        else opts.signal.addEventListener('abort', abort, {once: true});
      }
    });
  };
  return requests;
}

/**
 * A page whose daemon asked for the password and named `provider` as
 * its sign-in (none when undefined), with the sign-in routes played by
 * `requests`.  `el(id)` is the page's element of that id.  A daemon
 * that also lists the providers a visitor may pick is one of
 * `providers` (absent: an older daemon, which names the one alone).
 */
function signInPage(provider, providers) {
  const pg = page();
  pg.requests = installSignInFetch(pg.window);
  bootShim(pg.window);
  pg.sock = pg.sockets[0];
  pg.sock.fireOpen();
  pg.sock.fireMessage(authRequired(provider, providers));
  pg.sock.sent.length = 0;
  pg.el = id => pg.window.document.getElementById(id);
  return pg;
}

/** The `auth_required` of a daemon that names `provider`, and `providers` when given. */
function authRequired(provider, providers) {
  const frame = {type: 'auth_required', signIn: provider};
  if (providers) frame.signInProviders = providers;
  return frame;
}

/** The dialog's sign-in buttons of `pg`, in their order. */
function signInButtons(pg) {
  return Array.from(pg.window.document.querySelectorAll('.auth-modal-sign-in'));
}

// The poll intervals of these tests: the daemon's 5 s, and the 1 s floor.
// No other timer of the shim is armed for either.
const POLL_INTERVALS_MS = [1000, 5000];

/** The sign-in's poll timers of `pg` that are still to fire. */
function pollTimers(pg) {
  return pg.timers.filter(
    t => !t.ran && !t.cleared && POLL_INTERVALS_MS.includes(t.ms),
  );
}

/** Fire the one pending poll timer of `pg`, armed for `ms`, now. */
function firePoll(pg, ms) {
  const pending = pollTimers(pg);
  assert.deepStrictEqual(
    pending.map(t => t.ms),
    [ms],
    'one poll is armed',
  );
  pg.timers.cancel(pending[0].id);
  pending[0].ran = true;
  pending[0].fn();
}

/**
 * Press the first sign-in button of `pg` and answer the start request
 * with `reply` (a ticket, page and code by default, with `reply` on
 * top).
 */
async function startSignIn(pg, reply) {
  const btn = signInButtons(pg)[0];
  btn.click();
  const request = pg.requests[pg.requests.length - 1];
  assert.strictEqual(
    request.path,
    '/api/sign-in/start?provider=' + btn.dataset.provider,
  );
  request.answer({
    ticket: 'T-1',
    url: 'https://tunnel.example.com/device',
    code: 'ABCD-EFGH',
    ...reply,
  });
  await tick();
}

/** Fire the poll armed for `ms` and answer it with `reply`. */
async function answerPoll(pg, ms, reply) {
  firePoll(pg, ms);
  pg.requests[pg.requests.length - 1].answer(reply);
  await tick();
}

/** The `auth` frames `pg`'s socket was sent, as passwords. */
function authPasswords(pg) {
  return pg.sock.sent
    .map(d => JSON.parse(d))
    .filter(f => f.type === 'auth')
    .map(f => f.password);
}

/**
 * The password dialog of a daemon that names a sign-in provider: the
 * button with the provider's logo beside the password box, the code
 * to enter, the polls, and the password of an approved sign-in sent as
 * a typed one and stored only after `auth_ok`.
 */
async function testDialogSignInApproved() {
  const pg = signInPage('google');
  const {window, sock, requests, el} = pg;
  const btn = el('auth-modal-sign-in-google');
  const note = el('auth-modal-sign-in-note');
  const input = el('auth-modal-input');
  assert.deepStrictEqual(signInButtons(pg), [btn], 'the one provider has the one button');
  assert.strictEqual(btn.textContent, 'Sign in with Google');
  assert.strictEqual(btn.type, 'button', 'the button submits nothing');
  const logo = btn.querySelector('svg.brand-logo');
  assert.strictEqual(logo.getAttribute('aria-hidden'), 'true');
  assert.strictEqual(
    logo.querySelector('use').getAttribute('href'),
    '#brand-logo-google',
  );
  assert.ok(
    btn.compareDocumentPosition(input) &
      window.Node.DOCUMENT_POSITION_FOLLOWING,
    'the button stands above the password box, which stays',
  );
  assert.ok(isVisible(el('auth-modal')));
  assert.strictEqual(note.getAttribute('aria-live'), 'polite');

  // The auth_required of a quiet reconnect leaves the button alone.
  sock.fireMessage({type: 'auth_required', signIn: 'google'});
  assert.strictEqual(el('auth-modal-sign-in-google'), btn);

  // The button asks the daemon to start a sign-in with its provider,
  // with the header a cross-site page cannot send.
  btn.click();
  assert.strictEqual(requests[0].path, '/api/sign-in/start?provider=google');
  assert.strictEqual(requests[0].opts.cache, 'no-store');
  assert.deepStrictEqual(plain(requests[0].opts.headers), {'X-Kiss-Sign-In': 'start'});
  assert.ok(requests[0].opts.signal instanceof window.AbortSignal);
  assert.deepStrictEqual(
    [btn.disabled, note.textContent],
    [true, 'Starting the sign-in ...'],
  );
  requests[0].answer({
    ticket: 'T-1',
    url: 'https://tunnel.example.com/device',
    completeUrl: 'https://tunnel.example.com/device?user_code=ABCD-EFGH',
    code: 'ABCD-EFGH',
    provider: 'google',
    interval: 5,
    expiresIn: 600,
  });
  await tick();
  const link = note.querySelector('a');
  assert.deepStrictEqual(
    [link.href, link.textContent, link.target, link.rel],
    [
      'https://tunnel.example.com/device?user_code=ABCD-EFGH',
      'https://tunnel.example.com/device',
      '_blank',
      'noopener noreferrer',
    ],
  );
  assert.strictEqual(
    note.textContent,
    'Open https://tunnel.example.com/device and enter the code ABCD-EFGH',
  );
  assert.strictEqual(note.querySelector('code').textContent, 'ABCD-EFGH');
  assert.strictEqual(btn.disabled, false);

  // The poll names the ticket.  Told to wait, or left without an
  // answer (a dead link, a proxy's error page), it asks again.
  await answerPoll(pg, 5000, {status: 'pending'});
  assert.strictEqual(requests[1].path, '/api/sign-in/poll');
  assert.strictEqual(requests[1].opts.cache, 'no-store');
  assert.deepStrictEqual(plain(requests[1].opts.headers), {'X-Kiss-Sign-In': 'T-1'});
  assert.ok(requests[1].opts.signal instanceof window.AbortSignal);
  firePoll(pg, 5000);
  requests[2].fail();
  await tick();
  firePoll(pg, 5000);
  requests[3].answerHtml();
  await tick();
  assert.strictEqual(el('auth-modal-error').textContent, '');

  // Approved by the owner's account: the password goes out as a typed
  // one and is stored only once the server has accepted it.
  await answerPoll(pg, 5000, {status: 'ok', password: 's3cret'});
  assert.deepStrictEqual(
    sock.sent.map(d => JSON.parse(d)),
    [{type: 'auth', password: 's3cret', parts: true}],
  );
  assert.strictEqual(window.localStorage.getItem('sorcar-remote-pwd'), null);
  assert.deepStrictEqual([note.textContent, pollTimers(pg).length], ['', 0]);
  sock.fireMessage({type: 'auth_ok'});
  assert.strictEqual(
    window.localStorage.getItem('sorcar-remote-pwd'),
    's3cret',
  );
  assert.ok(!isVisible(el('auth-modal')));
  const stored =
    JSON.stringify(window.localStorage) + JSON.stringify(window.sessionStorage);
  assert.ok(
    !/T-1|ABCD-EFGH/.test(stored),
    'neither the ticket nor the code is stored',
  );
  window.close();
}

/**
 * The ways a dialog sign-in ends without a password: the daemon's
 * refusal, a dead link, a denial, an expiry; and the answers that
 * arrive for a sign-in that is no longer the running one.
 */
async function testDialogSignInRefused() {
  const pg = signInPage('okta');
  const {window, sock, requests, el} = pg;
  const btn = el('auth-modal-sign-in-okta');
  const note = el('auth-modal-sign-in-note');
  const error = el('auth-modal-error');
  assert.strictEqual(btn.textContent, 'Sign in with Okta');
  assert.strictEqual(
    btn.querySelector('use').getAttribute('href'),
    '#brand-logo-okta',
  );

  // The daemon's refusal (403, 429, 502) is shown in its words.
  btn.click();
  requests[0].answer({
    error: 'Too many sign-in attempts. Try again in a minute.',
  });
  await tick();
  assert.deepStrictEqual(
    [error.textContent, note.textContent, btn.disabled, pollTimers(pg).length],
    ['Too many sign-in attempts. Try again in a minute.', '', false, 0],
  );

  // A new try clears the line; a dead link and an answer without a
  // ticket have their own words.
  btn.click();
  assert.strictEqual(error.textContent, '');
  requests[1].fail();
  await tick();
  assert.strictEqual(
    error.textContent,
    'The server did not answer. Try again.',
  );
  await startSignIn(pg, {ticket: ''});
  assert.strictEqual(error.textContent, 'The sign-in failed. Try again.');

  // A page that is no https one is text, not a link; the polls come no
  // faster than one a second.  Another account than the owner's is
  // denied, and nothing was sent as a password.
  await startSignIn(pg, {url: 'http://tunnel.test/device', interval: 0.2});
  assert.strictEqual(note.querySelector('a'), null);
  assert.strictEqual(
    note.textContent,
    'Open http://tunnel.test/device and enter the code ABCD-EFGH',
  );
  await answerPoll(pg, 1000, {
    status: 'denied',
    error: 'This account is not the owner of this machine.',
  });
  assert.deepStrictEqual(
    [error.textContent, note.textContent, pollTimers(pg).length],
    ['This account is not the owner of this machine.', '', 0],
  );

  // An approval that carries no password is a failed sign-in.
  await startSignIn(pg, {});
  await answerPoll(pg, 5000, {status: 'ok'});
  assert.strictEqual(error.textContent, 'The sign-in failed. Try again.');

  // Past the time the daemon gave it, the sign-in ends without
  // another request.
  await startSignIn(pg, {expiresIn: 10});
  freezeClock(window, FROZEN_NOW_MS + 11_000);
  const asked = requests.length;
  firePoll(pg, 5000);
  assert.deepStrictEqual(
    [error.textContent, requests.length, pollTimers(pg).length],
    ['The sign-in expired. Try again.', asked, 0],
  );
  freezeClock(window, FROZEN_NOW_MS);

  // A second press replaces the running sign-in: the answer to the
  // first one's poll is dropped, whatever it says.
  await startSignIn(pg, {});
  firePoll(pg, 5000);
  const stalePoll = requests[requests.length - 1];
  btn.click();
  const staleStart = requests[requests.length - 1];
  stalePoll.answer({status: 'ok', password: 'stale'});
  await tick();
  assert.deepStrictEqual(authPasswords(pg), []);

  // A daemon that names no provider any more (its owner signed out),
  // or one this page does not know, has the password box alone; the
  // answer to the start then arms nothing.
  sock.fireMessage({type: 'auth_required'});
  assert.strictEqual(el('auth-modal-sign-in-block'), null);
  staleStart.answer({ticket: 'T-2', url: 'https://t.test/device', code: 'X'});
  await tick();
  assert.strictEqual(pollTimers(pg).length, 0);
  sock.fireMessage({type: 'auth_required', signIn: 'evil'});
  assert.strictEqual(el('auth-modal-sign-in-block'), null);
  sock.fireMessage({type: 'auth_required', signIn: 'okta'});
  sock.fireMessage({type: 'auth_required', signIn: 'google'});
  assert.deepStrictEqual(
    signInButtons(pg).map(b => b.textContent),
    ['Sign in with Google'],
    'the button of the provider named last, alone',
  );

  // A wrong password typed while the sign-in runs: the approved
  // sign-in's password waits for the server's answer to it, then goes.
  await startSignIn(pg, {});
  await unlockWith(pg, 'typo');
  await answerPoll(pg, 5000, {status: 'ok', password: 'right'});
  assert.deepStrictEqual(authPasswords(pg), ['typo']);
  sock.fireMessage({type: 'auth_required', signIn: 'google'});
  assert.deepStrictEqual(authPasswords(pg), ['typo', 'right']);

  // A password the owner changed meanwhile is refused like a typed
  // one: the dialog asks again.  Cancel then ends the running sign-in
  // with the dialog.
  sock.fireMessage({type: 'auth_required', signIn: 'google'});
  await startSignIn(pg, {});
  assert.strictEqual(pollTimers(pg).length, 1);
  el('auth-modal-cancel').click();
  await tick();
  assert.deepStrictEqual(
    [pollTimers(pg).length, isVisible(el('auth-modal'))],
    [0, false],
  );
  window.close();

  // A page without the dialog (the prompt() fallback) gets no button.
  const bare = page({noModal: true});
  bare.window.prompt = () => null;
  bootShim(bare.window);
  bare.sockets[0].fireOpen();
  bare.sockets[0].fireMessage({type: 'auth_required', signIn: 'google'});
  await tick();
  assert.deepStrictEqual(signInButtons(bare), []);
  bare.window.close();
}

/**
 * A daemon whose owner let other people sign in lists every provider
 * (`signInProviders`): the dialog has a button for each, in the
 * daemon's order, and each starts a sign-in with its own provider.  The
 * approval of a user the owner allowed carries a session token, which
 * is sent and stored as a typed password is.
 */
async function testDialogSignInProviders() {
  const pg = signInPage('google', ['google', 'okta']);
  const {window, sock, requests, el} = pg;
  const [google, okta] = signInButtons(pg);
  const note = el('auth-modal-sign-in-note');
  const input = el('auth-modal-input');
  assert.strictEqual(signInButtons(pg).length, 2);
  assert.deepStrictEqual(
    [google.id, google.textContent, google.dataset.provider, google.type],
    ['auth-modal-sign-in-google', 'Sign in with Google', 'google', 'button'],
  );
  assert.deepStrictEqual(
    [okta.id, okta.textContent, okta.dataset.provider, okta.type],
    ['auth-modal-sign-in-okta', 'Sign in with Okta', 'okta', 'button'],
  );
  assert.deepStrictEqual(
    [google, okta].map(b => b.querySelector('use').getAttribute('href')),
    ['#brand-logo-google', '#brand-logo-okta'],
  );
  const FOLLOWING = window.Node.DOCUMENT_POSITION_FOLLOWING;
  assert.ok(google.compareDocumentPosition(okta) & FOLLOWING, 'the owner\u2019s provider is first');
  assert.ok(okta.compareDocumentPosition(note) & FOLLOWING, 'one note under the buttons');
  assert.ok(note.compareDocumentPosition(input) & FOLLOWING, 'the password box stays, below');

  // Okta's button starts a sign-in with Okta; neither button can be
  // pressed until the daemon has answered.
  okta.click();
  assert.strictEqual(requests[0].path, '/api/sign-in/start?provider=okta');
  assert.deepStrictEqual(plain(requests[0].opts.headers), {'X-Kiss-Sign-In': 'start'});
  assert.deepStrictEqual(
    [google.disabled, okta.disabled, note.textContent],
    [true, true, 'Starting the sign-in ...'],
  );
  requests[0].answer({ticket: 'T-okta', url: 'https://tunnel.example.com/device', code: 'OKTA-CODE'});
  await tick();
  assert.deepStrictEqual([google.disabled, okta.disabled], [false, false]);
  assert.strictEqual(note.querySelector('code').textContent, 'OKTA-CODE');

  // The auth_required of a quiet reconnect names the same providers:
  // the buttons and the code on show stay.
  sock.fireMessage(authRequired('google', ['google', 'okta']));
  assert.deepStrictEqual(signInButtons(pg), [google, okta]);
  assert.strictEqual(note.querySelector('code').textContent, 'OKTA-CODE');

  // The other button replaces the running sign-in with one of its
  // provider: the first one's poll answer is dropped.
  firePoll(pg, 5000);
  const stalePoll = requests[1];
  google.click();
  assert.strictEqual(requests[2].path, '/api/sign-in/start?provider=google');
  assert.ok(stalePoll.opts.signal.aborted);
  stalePoll.answer({status: 'ok', password: 'stale'});
  requests[2].answer({ticket: 'T-google', url: 'https://tunnel.example.com/device', code: 'GOOG-CODE'});
  await tick();
  assert.deepStrictEqual(authPasswords(pg), []);
  assert.strictEqual(note.querySelector('code').textContent, 'GOOG-CODE');

  // Approved by a user the owner allowed: the session token of the
  // answer goes out as a typed password and is stored after auth_ok.
  await answerPoll(pg, 5000, {status: 'ok', password: 'token-of-b', user: 'b@y.org'});
  assert.deepStrictEqual(plain(requests[3].opts.headers), {'X-Kiss-Sign-In': 'T-google'});
  assert.deepStrictEqual(authPasswords(pg), ['token-of-b']);
  assert.strictEqual(window.localStorage.getItem('sorcar-remote-pwd'), null);
  sock.fireMessage({type: 'auth_ok'});
  assert.strictEqual(window.localStorage.getItem('sorcar-remote-pwd'), 'token-of-b');
  assert.ok(!isVisible(el('auth-modal')));

  // The list is what counts once the daemon sends one: each provider
  // once, those this page knows only, none for an empty list whatever
  // `signIn` says.  A changed list replaces the buttons and ends the
  // sign-in whose code was under them.
  sock.fireMessage(authRequired('google', ['google', 'okta']));
  await startSignIn(pg, {});
  assert.strictEqual(pollTimers(pg).length, 1);
  sock.fireMessage(authRequired('okta', ['okta', 'evil', 'okta', 7]));
  assert.deepStrictEqual(signInButtons(pg).map(b => b.id), ['auth-modal-sign-in-okta']);
  assert.deepStrictEqual(
    [pollTimers(pg).length, el('auth-modal-sign-in-note').textContent],
    [0, ''],
  );
  sock.fireMessage(authRequired('google', []));
  assert.strictEqual(el('auth-modal-sign-in-block'), null);
  window.close();
}

/** Fire the outstanding sign-in request's real watchdog now. */
function fireRequestTimeout(pg) {
  const pending = pg.timers.filter(t => !t.ran && !t.cleared && t.ms === 20_000);
  assert.strictEqual(pending.length, 1, 'one request watchdog is armed');
  pg.timers.cancel(pending[0].id);
  pending[0].ran = true;
  pending[0].fn();
}

/** A hung start or poll is aborted by its deadline, Cancel, or a new run. */
async function testDialogSignInHungRequest() {
  const pg = signInPage('google');
  const {window, sock, requests, el} = pg;
  const btn = el('auth-modal-sign-in-google');

  btn.click();
  fireRequestTimeout(pg);
  await tick();
  assert.ok(requests[0].opts.signal.aborted);
  assert.strictEqual(el('auth-modal-error').textContent, 'The server did not answer. Try again.');
  assert.strictEqual(btn.disabled, false);

  await startSignIn(pg, {});
  firePoll(pg, 5000);
  fireRequestTimeout(pg);
  await tick();
  assert.ok(requests[2].opts.signal.aborted);
  assert.strictEqual(el('auth-modal-error').textContent, '');
  assert.strictEqual(pollTimers(pg).length, 1, 'a timed-out poll is retried');

  firePoll(pg, 5000);
  el('auth-modal-cancel').click();
  assert.ok(requests[3].opts.signal.aborted, 'Cancel aborts its outstanding poll');
  assert.ok(!isVisible(el('auth-modal')));

  sock.fireMessage({type: 'auth_required', signIn: 'google'});
  await startSignIn(pg, {});
  firePoll(pg, 5000);
  btn.click();
  assert.ok(requests[5].opts.signal.aborted, 'a new run aborts the old poll');
  assert.strictEqual(requests[6].path, '/api/sign-in/start?provider=google');
  requests[6].answer({error: 'stopped'});
  await tick();
  window.close();
}

/** Type `text` into the dialog of `pg` and press Unlock. */
async function unlockWith(pg, text) {
  pg.el('auth-modal-input').value = text;
  pg.el('auth-modal-ok').click();
  await tick();
}

async function run() {
  const shimJs = readShimJs();

  try {
    await testDialogSignInApproved();
    ok('the dialog signs in with the provider the daemon names');
  } catch (err) {
    fail('dialog sign-in (approved)', err);
  }
  try {
    await testDialogSignInRefused();
    ok('a refused, denied, expired or replaced dialog sign-in sends nothing');
  } catch (err) {
    fail('dialog sign-in (refused)', err);
  }
  try {
    await testDialogSignInProviders();
    ok('the dialog has a sign-in button for each provider the daemon lists');
  } catch (err) {
    fail('dialog sign-in (several providers)', err);
  }
  try {
    await testDialogSignInHungRequest();
    ok('a hung dialog request is aborted by its deadline, Cancel or replacement');
  } catch (err) {
    fail('dialog sign-in (hung request)', err);
  }

  for (const mode of ['reject', 'throw']) {
    const {window, sockets} = page();
    const swCalls = [];
    installFakeServiceWorker(window, mode, swCalls);
    bootShim(window);
    await tick();
    try {
      // (objects cross the jsdom realm boundary: compare fields, not
      // prototypes)
      assert.strictEqual(swCalls.length, 1, 'exactly one registration');
      assert.strictEqual(swCalls[0].url, '/sw.js', 'root-scope worker URL');
      assert.strictEqual(
        swCalls[0].opts.updateViaCache,
        'none',
        'update checks must bypass the HTTP cache',
      );
      assert.strictEqual(
        sockets.length,
        1,
        'a failed registration must not stop the shim from connecting',
      );
      ok(`service worker registration failure (${mode}) is tolerated`);
    } catch (err) {
      fail(`service worker registration (${mode})`, err);
    }
    window.close();
  }

  {
    // The post-auth drop is flagged `reconnecting` so main.js keeps the
    // app on screen; a drop before any auth_ok is not.
    const {window, sockets, statuses} = page({noOverlay: true});
    bootShim(window);
    sockets[0].fireOpen();
    sockets[0].fireClose();
    sockets[0].fireOpen();
    sockets[0].fireMessage({type: 'auth_ok'});
    sockets[0].fireClose();
    try {
      assert.deepStrictEqual(
        statuses.map(s => [s.connected, s.reconnecting]),
        [
          [false, false],
          [true, undefined],
          [false, true],
        ],
        'reconnecting is true only for a drop after auth_ok',
      );
      ok('post-auth drop posts daemonStatus reconnecting:true');
    } catch (err) {
      fail('daemonStatus reconnecting flag', err);
    }
    window.close();
  }

  {
    const {window, sockets} = page();
    bootShim(window);
    const sock = sockets[0];
    sock.fireOpen();
    sock.fireMessage({type: 'auth_required'});
    sock.sent.length = 0;
    window.acquireTransport().postMessage({type: 'runTask', prompt: 'x'});
    try {
      assert.deepStrictEqual(
        sock.sent,
        [],
        'commands must NOT reach the socket before authentication',
      );
      ok('unauthenticated commands are queued, never sent to the socket');
    } catch (err) {
      fail('SEND-path password gate is broken', err);
    }
    window.close();
  }

  {
    const {window, sockets} = page();
    bootShim(window);
    const sock = sockets[0];
    sock.fireOpen();
    sock.fireMessage({type: 'auth_required'});

    const app = window.document.getElementById('app');
    const overlay = window.document.getElementById('kiss-server-loading');
    const input = window.document.getElementById('auth-modal-input');

    const ev = new window.KeyboardEvent('keydown', {
      key: 'Escape',
      bubbles: true,
    });
    input.dispatchEvent(ev);
    await tick();

    try {
      assert.ok(!isVisible(app), 'Escape must re-hide #app');
      assert.ok(isVisible(overlay), 'Escape must re-show the loading overlay');
      ok('pressing Escape on the password prompt re-gates the webapp');
    } catch (err) {
      fail('Escape-dismissing the modal bypasses the password check', err);
    }
    window.close();
  }

  {
    const {window, sockets} = page();
    bootShim(window);
    const sock = sockets[0];
    sock.fireOpen();
    sock.fireMessage({type: 'auth_required'});

    window.acquireTransport().postMessage({type: 'runTask', prompt: 'hi'});

    const input = window.document.getElementById('auth-modal-input');
    input.value = 'hunter2';
    sock.sent.length = 0;
    window.document.getElementById('auth-modal-ok').click();
    await tick();

    try {
      assert.ok(
        sock.sent.some(d => /"type":"auth"/.test(d) && /hunter2/.test(d)),
        'OK must send the typed password as an auth frame',
      );
      ok('submitting the modal sends the auth frame with the typed password');
    } catch (err) {
      fail('modal OK did not send the auth frame', err);
    }

    sock.sent.length = 0;
    sock.fireMessage({type: 'auth_ok'});
    await tick();

    const app = window.document.getElementById('app');
    const overlay = window.document.getElementById('kiss-server-loading');
    try {
      assert.ok(isVisible(app), 'app stays revealed after auth_ok');
      assert.ok(!isVisible(overlay), 'overlay hidden after auth_ok');
      assert.ok(
        sock.sent.some(d => /"type":"runTask"/.test(d)),
        'queued command must flush to the socket after auth_ok',
      );
      ok('auth_ok reveals the app and flushes the queued command');
    } catch (err) {
      fail('auth_ok did not complete the authenticated handshake', err);
    }
    window.close();
  }

  {
    const {window, sockets, appFrames} = page();

    bootShim(window);
    const sock = sockets[0];
    sock.fireOpen();
    sock.fireMessage({type: 'history', items: [{secret: 'leak'}]});
    await tick();
    try {
      assert.deepStrictEqual(
        appFrames,
        [],
        'data frames must not reach the app before authentication',
      );
      ok('pre-auth server data frames are dropped, not forwarded to the app');
    } catch (err) {
      fail('unauthenticated data frame was forwarded to the app', err);
    }

    sock.fireMessage({type: 'auth_ok'});
    await tick();
    sock.fireMessage({type: 'history', items: [{ok: 1}]});
    await tick();
    try {
      assert.ok(
        appFrames.some(d => d.type === 'history'),
        'post-auth data frames must be forwarded to the app',
      );
      ok('post-auth server data frames are forwarded to the app');
    } catch (err) {
      fail('post-auth data frame was not forwarded', err);
    }
    window.close();
  }

  {
    const reloads = [];
    const pg = page({reloads});
    const {window, sockets, appFrames, statuses: statusFrames} = pg;
    window.sessionStorage.setItem('sorcar-state', '{"foo":1}');
    window.localStorage.setItem('sorcar-remote-pwd', 'savedpw');
    bootShim(window);

    const msgEl = window.document.getElementById('kiss-server-loading-msg');
    try {
      assert.strictEqual(
        msgEl.textContent,
        'KISS Sorcar Server is starting ...',
        'a fresh page starts with the cold-start label',
      );
      ok('a fresh page shows the cold-start overlay label');
    } catch (err) {
      fail('cold-start overlay label wrong on load', err);
    }

    const api = window.acquireTransport();
    try {
      assert.strictEqual(JSON.stringify(api.getState()), '{"foo":1}');
      api.setState({bar: 2});
      assert.strictEqual(
        window.sessionStorage.getItem('sorcar-state'),
        '{"bar":2}',
      );
      ok('getState/setState round-trip through sessionStorage');
    } catch (err) {
      fail('transport state persistence broken', err);
    }

    // The working directory is the daemon's one global value: the shim
    // queues a pre-auth setWorkDir like any other frame and remembers
    // nothing about it in sessionStorage.
    api.postMessage({type: 'setWorkDir', workDir: '/w'});
    assert.strictEqual(
      window.sessionStorage.getItem('sorcar-work-dir'),
      null,
      'the shim keeps no per-browser-tab work dir',
    );

    const s0 = sockets[0];
    window.dispatchEvent(new window.Event('focus'));
    assert.strictEqual(sockets.length, 1, 'no reconnect while CONNECTING');

    s0.fireOpen();
    try {
      assert.ok(
        s0.sent.some(d => /"type":"auth"/.test(d) && /savedpw/.test(d)),
        'saved password must be replayed on open',
      );
      ok('saved password from localStorage is replayed on connect');
    } catch (err) {
      fail('saved password not replayed', err);
    }

    s0.sent.length = 0;
    s0.fireMessage({type: 'auth_ok'});
    try {
      assert.deepStrictEqual(
        s0.sent.map(d => JSON.parse(d).type),
        ['setWorkDir', 'ping'],
        'the queued frame once, then the probe: no work-dir replay',
      );
      assert.ok(
        /"workDir":"\/w"/.test(s0.sent[0]),
        'the queued setWorkDir goes out as posted',
      );
      ok('auth_ok flushes the queue once, with no work-dir replay of its own');
    } catch (err) {
      fail('auth_ok flush broken', err);
    }
    // The server took the boot batch: nothing is owed to a later socket.
    s0.fireMessage({type: 'pong'});

    api.postMessage({type: 'setWorkDir'});
    assert.strictEqual(
      window.sessionStorage.getItem('sorcar-work-dir'),
      null,
      'a bare setWorkDir leaves sessionStorage alone too',
    );
    assert.deepStrictEqual(
      s0.sent.map(d => JSON.parse(d).type),
      ['setWorkDir', 'ping', 'setWorkDir'],
      'an authenticated frame goes straight to the socket',
    );

    window.dispatchEvent(new window.Event('pageshow'));
    window.dispatchEvent(new window.Event('online'));
    window.document.dispatchEvent(new window.Event('visibilitychange'));
    assert.strictEqual(sockets.length, 1, 'no reconnect while OPEN');

    const overlay = window.document.getElementById('kiss-server-loading');
    s0.fireClose();
    try {
      assert.ok(isVisible(overlay), 'overlay re-shown on disconnect');
      assert.strictEqual(
        msgEl.textContent,
        'Reconnecting to KISS Sorcar Server ...',
      );
      assert.deepStrictEqual(
        plain(statusFrames[statusFrames.length - 1]),
        {type: 'daemonStatus', connected: false, reconnecting: true},
        'the app is told the socket dropped after it was authenticated',
      );
      ok('authenticated disconnect re-gates the app and labels a reconnect');
    } catch (err) {
      fail('disconnect handling broken', err);
    }

    s0.fireClose();
    assert.strictEqual(sockets.length, 1, 'no eager reconnect');

    const s1 = fireReconnect(pg);
    assert.strictEqual(sockets.length, 2, 'backoff timer reconnects');

    window.dispatchEvent(new window.Event('online'));
    assert.strictEqual(sockets.length, 2);

    s1.fireOpen();
    s1.fireClose();
    Object.defineProperty(s1, 'onopen', {
      set() {
        throw new Error('handler nulling blocked');
      },
    });
    s1.close = function () {
      throw new Error('close blocked');
    };
    window.clearTimeout = function () {
      throw new Error('clearTimeout blocked');
    };
    window.dispatchEvent(new window.Event('focus'));
    assert.strictEqual(sockets.length, 3, 'wake-up short-circuits backoff');
    ok('backoff timer and wake-up listeners drive reconnects');

    const s2 = sockets[2];
    s2.fireOpen();
    s2.onerror();
    s2.sent.length = 0;
    // Posted while the connection was down (a settings save, say): it
    // goes out on the new connection, not into the void.
    api.postMessage({
      type: 'saveConfig',
      config: {edited: 'during the outage'},
    });
    statusFrames.length = 0;
    s2.fireMessage({type: 'auth_ok'});
    try {
      // The page keeps its state: no reload.  main.js hears
      // `connected: true` and re-sends `ready` itself, which is what
      // resyncs it with the server.  The flushed batch is followed by
      // a `ping` whose `pong` confirms the server took it; until then
      // the status names the batch as unconfirmed.
      assert.strictEqual(reloads.length, 0, 'a re-auth never reloads the page');
      const types = s2.sent.map(d => JSON.parse(d).type);
      assert.deepStrictEqual(
        types,
        ['saveConfig', 'ping'],
        'the outage-queued command is flushed, then the server is probed: ' +
          types,
      );
      assert.deepStrictEqual(
        plain(statusFrames),
        [
          {
            type: 'daemonStatus',
            connected: true,
            unconfirmed: [
              {type: 'saveConfig', config: {edited: 'during the outage'}},
            ],
          },
        ],
        'the app is told the socket is back, after the flush, and which ' +
          'commands the server has not confirmed yet',
      );
      s2.fireMessage({type: 'pong'});
      assert.ok(
        !appFrames.some(d => d.type === 'pong'),
        'pong never reaches the app',
      );
      api.postMessage({type: 'runTask', prompt: 'after re-auth'});
      assert.ok(
        s2.sent.some(d => /after re-auth/.test(d)),
        'the page stays usable after the re-auth',
      );
      assert.ok(
        isVisible(window.document.getElementById('app')),
        'the app is revealed again after the re-auth',
      );
      s2.fireMessage({type: 'jobs', jobs: []});
      assert.ok(
        appFrames.some(d => d.type === 'jobs'),
        'server frames reach the app',
      );
      // A later drop of this (still authenticated) socket is again a
      // reconnect, and its re-auth again keeps the page.
      statusFrames.length = 0;
      s2.fireClose();
      assert.deepStrictEqual(plain(statusFrames), [
        {type: 'daemonStatus', connected: false, reconnecting: true},
      ]);
      const s3 = fireReconnect(pg);
      s3.fireOpen();
      s3.fireMessage({type: 'auth_ok'});
      assert.strictEqual(
        reloads.length,
        0,
        'the next lost session does not reload either',
      );
      assert.deepStrictEqual(
        s3.sent.map(d => JSON.parse(d).type),
        ['auth'],
        'a confirmed batch is not sent again, and an empty flush is not probed',
      );
      assert.deepStrictEqual(plain(statusFrames[statusFrames.length - 1]), {
        type: 'daemonStatus',
        connected: true,
        unconfirmed: [],
      });
      ok('re-auth after a lost session resyncs in place, never reloads');
    } catch (err) {
      fail('re-auth path broken', err);
    }
    window.close();
  }

  {
    // Mobile-Safari ordering: the authenticated socket is already dead
    // (CLOSING) but its queued ``onclose`` has not run yet when a wake-up
    // listener fires.  connect() must record "had a session and lost it"
    // itself, otherwise a replacement socket that fails would show the
    // cold-start overlay label for a server that was merely dropped.
    const reloads = [];
    const pg = page({reloads});
    const {window, sockets, statuses: statusFrames} = pg;
    const FakeWebSocket = window.WebSocket;
    bootShim(window);
    const msgEl = window.document.getElementById('kiss-server-loading-msg');
    const s0 = sockets[0];
    s0.fireOpen();
    s0.fireMessage({type: 'auth_ok'});
    s0.readyState = FakeWebSocket.CLOSING;
    statusFrames.length = 0;
    window.dispatchEvent(new window.Event('focus'));
    try {
      assert.strictEqual(sockets.length, 2, 'CLOSING socket is replaced');
      // The replacement itself tells the app the session dropped (the
      // dead socket's onclose was discarded): without this the app
      // would never re-send `ready` on the replacement's auth_ok.
      assert.deepStrictEqual(
        plain(statusFrames),
        [{type: 'daemonStatus', connected: false, reconnecting: true}],
        'replacing an authenticated socket reports the drop to the app',
      );
      assert.strictEqual(
        msgEl.textContent,
        'Reconnecting to KISS Sorcar Server ...',
        'the latch taken by connect() labels the overlay',
      );
      const s1 = sockets[1];
      // The replacement dies before it authenticates: still a reconnect.
      statusFrames.length = 0;
      s1.fireClose();
      assert.deepStrictEqual(
        plain(statusFrames),
        [{type: 'daemonStatus', connected: false, reconnecting: true}],
        'the app keeps its banner mode after a wake-up replacement',
      );
      window
        .acquireTransport()
        .postMessage({type: 'runTask', prompt: 'queued'});
      const s2 = fireReconnect(pg);
      s2.fireOpen();
      s2.fireMessage({type: 'auth_ok'});
      assert.deepStrictEqual(
        s2.sent.map(d => JSON.parse(d).type),
        ['auth', 'runTask', 'ping'],
        'the command queued during the outage goes out on the new socket',
      );
      // The OS kills this socket too before the pong; the wake-up
      // replacement carries the unconfirmed batch over as well.
      s2.readyState = FakeWebSocket.CLOSING;
      window.dispatchEvent(new window.Event('focus'));
      const s3 = sockets[3];
      s3.fireOpen();
      s3.fireMessage({type: 'auth_ok'});
      assert.deepStrictEqual(
        s3.sent.map(d => JSON.parse(d).type),
        ['auth', 'runTask', 'ping'],
        'a batch unconfirmed when the wake-up replaced its socket is re-sent',
      );
      assert.strictEqual(
        reloads.length,
        0,
        'no reload after a wake-up replacement',
      );
      ok('wake-up replacing a CLOSING authenticated socket keeps the page');
    } catch (err) {
      fail('CLOSING-socket replacement lost the had-auth latch', err);
    }
    window.close();
  }

  {
    // Also an offline-cached page here: with sessionStorage unreadable
    // the reload-once guard cannot be recorded, so no reload is risked.
    const reloads = [];
    const {window, sockets} = page({
      opaqueOrigin: true,
      noModal: true,
      offlineShell: true,
      reloads,
    });
    window.prompt = function () {
      return 'promptpwd';
    };
    bootShim(window);
    const sock = sockets[0];

    sock.fireOpen();
    try {
      assert.ok(
        sock.sent.some(d => /"type":"auth"/.test(d) && /""/.test(d)),
        'unreadable localStorage must fall back to an empty password',
      );
      ok('SecurityError on localStorage falls back to empty password');
    } catch (err) {
      fail('opaque-origin open handshake broken', err);
    }

    sock.sent.length = 0;
    sock.fireMessage({type: 'auth_required'});
    await tick();
    try {
      assert.ok(
        sock.sent.some(d => /"type":"auth"/.test(d) && /promptpwd/.test(d)),
        'missing modal nodes must fall back to prompt()',
      );
      ok('missing auth-modal nodes fall back to prompt()');
    } catch (err) {
      fail('prompt() fallback broken', err);
    }

    sock.sent.length = 0;
    sock.fireMessage({type: 'auth_ok'});
    assert.strictEqual(
      reloads.length,
      0,
      'no offline reload when sessionStorage cannot record the guard',
    );
    const api = window.acquireTransport();
    assert.strictEqual(api.getState(), null, 'state starts null');
    api.postMessage({type: 'setWorkDir', workDir: '/x'});
    api.postMessage({type: 'setWorkDir'});
    api.setState({x: 1});
    try {
      assert.ok(
        sock.sent.some(d => /"type":"setWorkDir"/.test(d)),
        'authenticated sends must survive throwing storage',
      );
      ok('throwing sessionStorage never breaks the message path');
    } catch (err) {
      fail('opaque-origin storage handling broken', err);
    }

    sock.fireClose();
    ok('disconnect with missing overlay message node is harmless');
    window.close();
  }

  {
    const {window, sockets} = page();
    bootShim(window);
    const sock = sockets[0];
    sock.fireOpen();
    const focusInput = window.document.getElementById('auth-modal-input');
    focusInput.focus = function () {
      throw new Error('focus blocked');
    };
    sock.fireMessage({type: 'auth_required'});

    sock.fireClose();
    const msgEl = window.document.getElementById('kiss-server-loading-msg');
    try {
      assert.strictEqual(
        msgEl.textContent,
        'KISS Sorcar Server is starting ...',
        'never-authenticated disconnect keeps the cold-start label',
      );
      ok('unauthenticated disconnect keeps the cold-start overlay label');
    } catch (err) {
      fail('overlay label wrong on unauthenticated disconnect', err);
    }

    const input = window.document.getElementById('auth-modal-input');
    const modal = window.document.getElementById('auth-modal');
    input.value = 'pw2';
    sock.sent.length = 0;
    input.dispatchEvent(
      new window.KeyboardEvent('keydown', {key: 'Enter', bubbles: true}),
    );
    await tick();
    try {
      assert.ok(
        isVisible(modal),
        'Enter keeps the modal open until the server answers',
      );
      // Not stored until the server accepts it (other tabs probe with
      // the stored value, and a wrong guess per tab is counted).
      assert.strictEqual(
        window.localStorage.getItem('sorcar-remote-pwd'),
        null,
        'Enter must not store the typed password before auth_ok',
      );
      assert.deepStrictEqual(
        sock.sent,
        [],
        'nothing must be sent on a closed socket',
      );
      assert.strictEqual(sockets.length, 2, 'Enter reconnects at once');
      sockets[1].fireOpen();
      assert.deepStrictEqual(
        JSON.parse(sockets[1].sent[0]),
        {type: 'auth', password: 'pw2', parts: true},
        'the reconnect carries the typed password',
      );
      ok(
        'Enter keeps the password for the reconnect; a dead socket gets nothing',
      );
    } catch (err) {
      fail('Enter-key submit path broken', err);
    }
    window.close();
  }

  {
    const {window, sockets} = page();
    // Record the shim's timers instead of sleeping across the 1 s
    // lockout: the reconnect it arms is fired by hand below, so the
    // check does not depend on the wall clock under a loaded runner.
    const timers = installFakeTimers(window);
    bootShim(window);
    const sock = sockets[0];
    sock.fireOpen();

    const overlay = window.document.getElementById('kiss-server-loading');
    const app = window.document.getElementById('app');
    const msgEl = window.document.getElementById('kiss-server-loading-msg');

    sock.fireMessage({type: 'auth_locked', retry_after: 1});
    try {
      assert.strictEqual(
        msgEl.textContent,
        'Too many wrong passwords from this network. ' +
          'You can try again in 1 s.',
        'auth_locked must explain the lockout on the overlay',
      );
      assert.ok(isVisible(overlay), 'overlay shown while locked');
      assert.ok(!isVisible(app), 'app stays gated while locked');
      ok('auth_locked relabels the overlay with the lockout explanation');
    } catch (err) {
      fail('auth_locked overlay explanation missing', err);
    }

    window.clearTimeout = function () {
      throw new Error('clearTimeout blocked');
    };
    const armedBeforeClose = timers.length;
    sock.fireClose();
    try {
      assert.strictEqual(
        msgEl.textContent,
        'Too many wrong passwords from this network. ' +
          'You can try again in 1 s.',
        'the close after auth_locked must not overwrite the explanation',
      );
      assert.ok(isVisible(overlay), 'overlay stays shown after the close');
      ok('the lockout label survives the server closing the socket');
    } catch (err) {
      fail('lockout label overwritten by the close handler', err);
    }

    const armedByClose = timers.slice(armedBeforeClose);
    try {
      assert.strictEqual(sockets.length, 1, 'no reconnect before the timer');
      assert.deepStrictEqual(
        armedByClose.map(t => t.ms),
        [1000],
        'the close must arm exactly one reconnect, delayed by retry_after ' +
          '(the fast backoff is 500-999 ms)',
      );
      ok('locked shim skips the fast reconnect backoff');
    } catch (err) {
      fail('locked shim reconnected too early', err);
    }
    armedByClose[0].fn();
    try {
      assert.strictEqual(
        sockets.length,
        2,
        'shim must reconnect once retry_after has elapsed',
      );
      ok('shim reconnects after the lockout expires');
    } catch (err) {
      fail('post-lockout reconnect missing', err);
    }

    const s1 = sockets[1];
    s1.fireOpen();
    s1.fireMessage({type: 'auth_required'});
    const modal = window.document.getElementById('auth-modal');
    try {
      assert.ok(isVisible(modal), 'password modal opens after the lockout');
      ok('the password prompt appears on the post-lockout reconnect');
    } catch (err) {
      fail('no password prompt after the lockout expired', err);
    }
    window.close();
  }

  {
    const {window, sockets} = page({noModal: true});
    const timers = installFakeTimers(window);
    bootShim(window);
    const sock = sockets[0];
    sock.fireOpen();
    sock.fireMessage({type: 'auth_locked'});
    const armedBeforeClose = timers.length;
    sock.fireClose();
    try {
      assert.strictEqual(sockets.length, 1, 'no instant retry');
      assert.deepStrictEqual(
        timers.slice(armedBeforeClose).map(t => t.ms),
        [60000],
        'invalid retry_after must default to 60s, not instant retry',
      );
      ok('missing retry_after defaults to a 60s wait; no msg node is fine');
    } catch (err) {
      fail('invalid retry_after handling broken', err);
    }
    window.close();
  }

  {
    // App-bound events produced while the document is still parsing
    // (before main.js's message listener exists) must be queued and
    // flushed at DOMContentLoaded, not lost.  The lost dispatch left
    // the "KISS Sorcar Server is starting ..." overlay up forever
    // whenever auth_ok beat the main.js fetch.
    const {window, sockets} = page();
    // Eval the shim WITHOUT the parser-finished simulation: jsdom
    // keeps readyState 'loading' here, exactly like a real page whose
    // later body scripts are still being fetched.
    window.eval(shimJs + '\n//# sourceURL=ws-shim.js');
    const sock = sockets[0];
    sock.fireOpen();
    sock.fireMessage({type: 'auth_ok'});

    const overlay = window.document.getElementById('kiss-server-loading');
    const app = window.document.getElementById('app');
    try {
      assert.ok(
        isVisible(overlay),
        'pre-DOMContentLoaded daemonStatus must be queued, not dispatched',
      );
      window.document.dispatchEvent(
        new window.Event('DOMContentLoaded', {bubbles: true}),
      );
      assert.ok(
        !isVisible(overlay),
        'DOMContentLoaded must flush the queued daemonStatus (overlay off)',
      );
      assert.ok(isVisible(app), '#app revealed by the flushed daemonStatus');
      // After the flush the queue is retired: later events dispatch
      // directly (and a second DOMContentLoaded is a no-op).
      window.document.dispatchEvent(
        new window.Event('DOMContentLoaded', {bubbles: true}),
      );
      sock.fireClose();
      assert.ok(
        isVisible(overlay),
        'post-flush events must dispatch immediately (overlay re-shown)',
      );
      ok('parse-time events are queued and flushed at DOMContentLoaded');
    } catch (err) {
      fail('pre-parse event queueing broken', err);
    }
    window.close();
  }

  {
    // The browser sets readyState 'interactive' and fires
    // DOMContentLoaded from a LATER task (HTML "the end", step 4), so a
    // frame can arrive between the two.  It must queue behind the
    // frames already waiting, never jump ahead of them: an app-bound
    // frame dispatched before the queued ``daemonStatus connected``
    // reached main.js out of order.  jsdom flips readyState and fires
    // DOMContentLoaded in one step, so the gap is reproduced by
    // reporting 'interactive' before the event is dispatched.
    const {window, sockets} = page();
    const seen = [];
    window.addEventListener('message', ev => seen.push(ev.data.type));
    window.eval(shimJs + '\n//# sourceURL=ws-shim.js');
    const sock = sockets[0];
    sock.fireOpen();
    sock.fireMessage({type: 'auth_ok'});
    Object.defineProperty(window.document, 'readyState', {
      configurable: true,
      get: () => 'interactive',
    });
    sock.fireMessage({type: 'tabsState', tabs: []});
    try {
      assert.deepStrictEqual(
        seen,
        [],
        'nothing reaches the app before DOMContentLoaded',
      );
      window.document.dispatchEvent(
        new window.Event('DOMContentLoaded', {bubbles: true}),
      );
      assert.deepStrictEqual(
        seen,
        ['daemonStatus', 'tabsState'],
        'a frame from the interactive gap flushes AFTER the earlier queued frames',
      );
      ok(
        'frames arriving between readyState interactive and DOMContentLoaded keep their order',
      );
    } catch (err) {
      fail('pre-parse ordering broken', err);
    }
    window.close();
  }

  {
    // A copy of the shim evaluated in a document that already finished
    // parsing never gets a DOMContentLoaded, so it must dispatch
    // directly from the start instead of queueing forever.
    const {window, sockets} = page();
    await tick();
    try {
      assert.strictEqual(
        window.document.readyState,
        'complete',
        'jsdom finished parsing',
      );
      window.eval(shimJs + '\n//# sourceURL=ws-shim.js');
      const sock = sockets[0];
      sock.fireOpen();
      sock.fireMessage({type: 'auth_ok'});
      assert.ok(
        isVisible(window.document.getElementById('app')),
        'auth_ok in a finished document reveals #app at once',
      );
      ok('a shim loaded into a finished document dispatches directly');
    } catch (err) {
      fail('late-loaded shim dispatch broken', err);
    }
    window.close();
  }

  {
    // Commands posted across several outages go out in the order they
    // were posted on whichever connection first authenticates, stay in
    // flight until the server's pong confirms them (a connection that
    // dies first re-sends them), and a confirmed batch is never sent
    // again; the page itself is never reloaded along the way.
    const reloads = [];
    const pg = page({reloads});
    const {window, sockets} = pg;
    bootShim(window);
    const api = window.acquireTransport();
    const types = sock => sock.sent.map(d => JSON.parse(d).type);
    sockets[0].fireOpen();
    sockets[0].fireMessage({type: 'auth_ok'});
    sockets[0].fireClose();
    api.postMessage({type: 'saveConfig', config: {edited: 'first outage'}});
    const s1 = fireReconnect(pg);
    s1.fireOpen();
    // Dies before it authenticates; the user keeps working meanwhile.
    s1.fireClose();
    // A replayable command: once-only ones (saveMyModel among them) are
    // held for the pong instead of joining a re-sent batch.
    api.postMessage({type: 'closeTab', tabId: 'second outage'});
    // The backoff grows with every failed attempt; a wake-up listener
    // short-circuits it.
    window.dispatchEvent(new window.Event('focus'));
    const s2 = sockets[2];
    s2.fireOpen();
    s2.fireMessage({type: 'auth_ok'});
    try {
      assert.deepStrictEqual(
        types(s1),
        ['auth'],
        'nothing goes out before auth_ok',
      );
      assert.deepStrictEqual(
        types(s2),
        ['auth', 'saveConfig', 'closeTab', 'ping'],
        'every command queued during the outages goes out in order, then the probe',
      );
      // Dies before the pong: the batch is owed to the next connection.
      s2.fireClose();
      window.dispatchEvent(new window.Event('focus'));
      const s3 = sockets[3];
      s3.fireOpen();
      s3.fireMessage({type: 'auth_ok'});
      assert.deepStrictEqual(
        types(s3),
        ['auth', 'saveConfig', 'closeTab', 'ping'],
        'an unconfirmed batch is sent again',
      );
      s3.fireMessage({type: 'pong'});
      s3.fireClose();
      window.dispatchEvent(new window.Event('focus'));
      const s4 = sockets[4];
      s4.fireOpen();
      s4.fireMessage({type: 'auth_ok'});
      assert.deepStrictEqual(
        types(s4),
        ['auth'],
        'a confirmed batch is not sent again',
      );
      assert.strictEqual(reloads.length, 0, 'no outage reloads the page');
      ok('outage-queued commands stay in flight until the pong, never reload');
    } catch (err) {
      fail('in-flight batch handling broken', err);
    }
    window.close();
  }

  {
    // A page the service worker served from its offline cache (marked
    // with <meta name="kiss-offline-shell">) reloads on its FIRST
    // auth_ok — its code may predate the server's — but only once per
    // browsing session: when the page fetch keeps timing out while the
    // WebSocket works, the second cached load must not loop.
    const reloads = [];
    // What the first page leaves in sessionStorage for the next cached
    // load of the same tab (jsdom gives every window a storage of its own).
    let persisted = null;
    const {
      window,
      sockets,
      statuses: statusFrames,
    } = page({
      offlineShell: true,
      reloads,
    });
    bootShim(window);
    const msgEl = window.document.getElementById('kiss-server-loading-msg');
    try {
      // The worker's copy exists because the server was reachable
      // before: the overlay is a reconnect, before and after a failed
      // attempt.
      assert.strictEqual(
        msgEl.textContent,
        'Reconnecting to KISS Sorcar Server ...',
      );
      sockets[0].fireClose();
      assert.strictEqual(
        msgEl.textContent,
        'Reconnecting to KISS Sorcar Server ...',
      );
      ok('an offline-cached page labels its overlay as a reconnect');
    } catch (err) {
      fail('offline-cached page overlay label wrong', err);
    }
    window.dispatchEvent(new window.Event('focus'));
    statusFrames.length = 0;
    const s0 = sockets[1];
    s0.fireOpen();
    assert.strictEqual(
      window.sessionStorage.getItem('sorcar-offline-reloaded'),
      null,
      'the one reload is not used up before it happens (a page that ' +
        'never gets this far leaves it to the next one)',
    );
    window.acquireTransport().postMessage({type: 'ready'});
    s0.fireMessage({type: 'auth_ok'});
    try {
      assert.strictEqual(
        reloads.length,
        1,
        'offline-cached page reloads on first auth_ok',
      );
      assert.strictEqual(
        window.sessionStorage.getItem('sorcar-offline-reloaded'),
        '1',
        'the reload is recorded for the next page instance',
      );
      persisted = window.sessionStorage.getItem('sorcar-offline-reloaded');
      assert.deepStrictEqual(
        s0.sent.map(d => JSON.parse(d).type),
        ['auth'],
        'the boot queue is left to the fresh page, not flushed to a client about to go',
      );
      assert.deepStrictEqual(
        statusFrames,
        [],
        'the app is not revealed on a page that is going away',
      );
      ok('offline-cached page reloads on its first auth_ok');
    } catch (err) {
      fail('offline shell reload broken', err);
    }
    window.close();

    // Storage that cannot take the guard (quota): no reload.  The next
    // cached load would find no guard and reload again, and so on for as
    // long as the page fetch fails; the page runs its cached code instead,
    // as a second cached load does, and authenticates.
    const {window: wq, sockets: socketsQ} = page({offlineShell: true, reloads});
    bootShim(wq);
    socketsQ[0].fireOpen();
    Object.defineProperty(wq.Storage.prototype, 'setItem', {
      configurable: true,
      value() {
        throw new Error('QuotaExceededError');
      },
    });
    socketsQ[0].fireMessage({type: 'auth_ok'});
    try {
      assert.strictEqual(
        reloads.length,
        1,
        'a page that cannot record its reload does not reload',
      );
      assert.strictEqual(
        wq.sessionStorage.getItem('sorcar-offline-reloaded'),
        null,
        'nothing is left for the next load to go on',
      );
      assert.ok(
        isVisible(wq.document.getElementById('app')),
        'the page authenticates and is revealed',
      );
      ok('an unwritable guard means no offline-shell reload');
    } catch (err) {
      fail('offline shell reload with failing storage broken', err);
    }
    wq.close();

    // Second cached load in the same session, with what the first page
    // persisted: the guard holds, and the page is a normal live page from
    // here on (a later drop resyncs it in place like any other).
    const pg2 = page({offlineShell: true, reloads});
    const {window: w2, sockets: sockets2} = pg2;
    w2.sessionStorage.setItem('sorcar-offline-reloaded', persisted);
    bootShim(w2);
    sockets2[0].fireOpen();
    sockets2[0].fireMessage({type: 'auth_ok'});
    try {
      assert.strictEqual(
        reloads.length,
        1,
        'no second reload: the cached page is kept',
      );
      assert.ok(
        isVisible(w2.document.getElementById('app')),
        'the kept page is revealed',
      );
      assert.strictEqual(
        w2.sessionStorage.getItem('sorcar-offline-reloaded'),
        '1',
      );
      sockets2[0].fireClose();
      fireReconnect(pg2);
      sockets2[1].fireOpen();
      sockets2[1].fireMessage({type: 'auth_ok'});
      assert.strictEqual(
        reloads.length,
        1,
        'a kept cached page reconnects without reloading',
      );
      ok('a repeated offline-cached load does not reload again');
    } catch (err) {
      fail('offline shell reload loop guard broken', err);
    }
    w2.close();

    // A page the server itself served clears the guard.
    const {window: w3} = page({reloads, noOverlay: true});
    w3.sessionStorage.setItem('sorcar-offline-reloaded', '1');
    bootShim(w3);
    try {
      assert.strictEqual(
        w3.sessionStorage.getItem('sorcar-offline-reloaded'),
        null,
        'a server-served page clears the offline-reload guard',
      );
      ok('a server-served page clears the offline-reload guard');
    } catch (err) {
      fail('offline-reload guard not cleared', err);
    }
    w3.close();
  }

  {
    // Half-open socket: no onclose ever fires, so the shim's stale check
    // (every 15 s; the server sends a heartbeat frame every 15 s) must
    // drop a socket that has been silent for 45 s and reconnect.
    const {window, sockets, statuses, appFrames} = page({noOverlay: true});
    const timers = installFakeTimers(window);
    let now = 1000000;
    window.Date.now = () => now;
    bootShim(window);
    const s0 = sockets[0];
    s0.fireOpen();
    s0.fireMessage({type: 'auth_ok'});
    try {
      const armed = timers.filter(t => t.ms === 15000);
      assert.strictEqual(armed.length, 1, 'auth_ok arms the stale check');
      // Heartbeats keep the socket alive and never reach the app.
      now += 14000;
      s0.fireMessage({type: 'heartbeat'});
      assert.strictEqual(
        appFrames.filter(f => f.type === 'heartbeat').length,
        0,
        'heartbeat frames are swallowed',
      );
      now += 15000;
      armed[0].fn();
      assert.strictEqual(
        sockets.length,
        1,
        'a socket heard from recently is kept',
      );
      const rearmed = timers.filter(t => t.ms === 15000);
      assert.strictEqual(rearmed.length, 2, 'the stale check re-arms itself');
      // Silence for 45 s: the socket is half-open.
      now += 45000;
      s0.close = function () {
        this.closed = true;
      };
      rearmed[1].fn();
      assert.ok(s0.closed, 'the stale socket is closed');
      assert.strictEqual(s0.onclose, null, 'its late events are neutralised');
      const last = statuses[statuses.length - 1];
      assert.deepStrictEqual(
        [last.connected, last.reconnecting],
        [false, true],
        'the app is told the connection is down (reconnecting banner)',
      );
      const backoff = timers[timers.length - 1];
      assert.notStrictEqual(backoff.ms, 15000, 'a reconnect is scheduled');
      backoff.fn();
      assert.strictEqual(sockets.length, 2, 'the backoff opens a new socket');
      // A stale-check callback that outlives its socket is a no-op.
      const stale = timers.filter(t => t.ms === 15000);
      stale[stale.length - 1].fn();
      assert.strictEqual(sockets.length, 2);
      ok('a half-open socket is dropped by the stale check and reconnected');
    } catch (err) {
      fail('stale-socket detection broken', err);
    }
    try {
      // The backoff is forgiven only by a session that stays up 30 s:
      // a socket that dies right after auth_ok (a daemon that accepts
      // the connection and then drops it during the replay) escalates
      // the next delay instead of retrying every half second.
      const first = timers[timers.length - 1];
      assert.ok(first.ms >= 500 && first.ms < 1000, `first retry: ${first.ms}`);
      const s1 = sockets[1];
      s1.fireOpen();
      s1.fireMessage({type: 'auth_ok'});
      s1.fireClose();
      const second = timers[timers.length - 1];
      assert.ok(
        second.ms >= 1000 && second.ms < 2000,
        `escalated: ${second.ms}`,
      );
      second.fn();
      const s2 = sockets[2];
      s2.fireOpen();
      s2.fireMessage({type: 'auth_ok'});
      const stable = timers.filter(t => t.ms === 30000);
      assert.strictEqual(
        stable.length,
        3,
        'every auth_ok arms the stable timer',
      );
      stable[stable.length - 1].fn();
      s2.fireClose();
      const third = timers[timers.length - 1];
      assert.ok(third.ms >= 500 && third.ms < 1000, `forgiven: ${third.ms}`);
      ok(
        'the backoff escalates across short-lived sessions and resets after a stable one',
      );
    } catch (err) {
      fail('backoff escalation broken', err);
    }
    window.close();
  }

  {
    // A page script or stylesheet that fails to load while the document
    // is parsing (a server restart mid-load, a network change aborting
    // the fetch) reloads the page, up to three times per 30 s; any
    // other error event is ignored.  jsdom keeps readyState 'loading'
    // until a later macrotask, so the synchronous part below runs
    // while the document still counts as parsing.  Each reload starts
    // a fresh document with a fresh guard instance, which re-evaluating
    // the guard script stands in for (the sessionStorage of the tab,
    // where the reload stamps live, survives a reload).
    const reloads = [];
    const dom = buildDom({reloads});
    const {window} = dom;
    const doc = window.document;
    installFakeWebSocket(window, [], {connecting: true});
    const STAMPS = 'sorcar-asset-reloads';
    // A document has one guard: the previous instance's capture-phase
    // error listener goes before the next instance is installed.
    let guardListener = null;
    const realAddEventListener = window.addEventListener.bind(window);
    function newDocumentGuard() {
      if (guardListener)
        window.removeEventListener('error', guardListener, true);
      window.addEventListener = function (type, fn, opts) {
        guardListener = fn;
        return realAddEventListener(type, fn, opts);
      };
      window.eval(readAssetGuardJs() + '\n//# sourceURL=asset-guard.js');
      window.addEventListener = realAddEventListener;
    }
    newDocumentGuard();
    bootShim(window);
    function failLoad(tag, attrs) {
      const el = doc.createElement(tag);
      for (const [k, v] of Object.entries(attrs || {})) el.setAttribute(k, v);
      doc.head.appendChild(el);
      el.dispatchEvent(new window.Event('error'));
    }
    function stamps() {
      return JSON.parse(window.sessionStorage.getItem(STAMPS)) || [];
    }
    try {
      assert.strictEqual(doc.readyState, 'loading');
      window.dispatchEvent(new window.Event('error'));
      failLoad('img', {src: '/logo.png'});
      failLoad('script', {});
      failLoad('script', {src: 'https://cdn.other.test/monaco.js'});
      failLoad('link', {rel: 'icon', href: '/media/favicon.ico'});
      failLoad('link', {rel: 'stylesheet'});
      failLoad('link', {
        rel: 'stylesheet',
        href: 'https://cdn.other.test/x.css',
      });
      assert.strictEqual(
        reloads.length,
        0,
        'non-asset, inline and cross-origin failures never reload',
      );
      failLoad('script', {src: '/media/main.js'});
      assert.strictEqual(reloads.length, 1, 'a failed page script reloads');
      assert.strictEqual(stamps().length, 1, 'the reload is time-stamped');
      failLoad('link', {rel: 'stylesheet', href: '/media/remote-codex.css'});
      assert.strictEqual(
        reloads.length,
        1,
        'a second asset of the same document failing does not reload again',
      );
      assert.strictEqual(stamps().length, 1, '... nor takes a second stamp');
      // The reloaded document's remote-codex.css fails too (the network
      // change outlasted the first reload).
      newDocumentGuard();
      failLoad('link', {rel: 'stylesheet', href: '/media/remote-codex.css'});
      assert.strictEqual(
        reloads.length,
        2,
        'a failed page stylesheet of the reloaded document reloads again',
      );
      newDocumentGuard();
      failLoad('script', {src: '/media/api.js'});
      assert.strictEqual(reloads.length, 3, 'a third reload within 30 s');
      assert.strictEqual(stamps().length, 3);
      newDocumentGuard();
      failLoad('script', {src: '/media/main.js'});
      assert.strictEqual(
        reloads.length,
        3,
        'a fourth failure within 30 s does not reload: the failure stays visible',
      );
      window.sessionStorage.setItem(
        STAMPS,
        JSON.stringify([
          FROZEN_NOW_MS - 31000,
          FROZEN_NOW_MS - 31000,
          FROZEN_NOW_MS - 31000,
        ]),
      );
      newDocumentGuard();
      failLoad('link', {rel: 'stylesheet', href: '/media/remote-codex.css'});
      assert.strictEqual(
        reloads.length,
        4,
        'the reload budget is back once the 30 s window has passed',
      );
      assert.strictEqual(
        stamps().length,
        1,
        'the stamps older than 30 s are dropped',
      );
      const realGetItem = window.Storage.prototype.getItem;
      window.Storage.prototype.getItem = function () {
        throw new Error('SecurityError');
      };
      newDocumentGuard();
      failLoad('script', {src: '/media/main.js'});
      window.Storage.prototype.getItem = realGetItem;
      assert.strictEqual(
        reloads.length,
        4,
        'without storage there is no loop guard, so no reload',
      );
      await tick();
      assert.notStrictEqual(doc.readyState, 'loading');
      window.sessionStorage.removeItem(STAMPS);
      newDocumentGuard();
      failLoad('script', {src: '/media/main.js'});
      failLoad('link', {rel: 'stylesheet', href: '/media/highlight-dark.css'});
      assert.strictEqual(
        reloads.length,
        4,
        'assets failing after parsing (on-demand script, swapped theme ' +
          'sheet) never reload',
      );
      ok(
        'a page asset failing to load mid-parse reloads up to three times per 30 s',
      );
    } catch (err) {
      fail('asset load-error recovery broken', err);
    }
    window.close();
  }

  // A bare spinner for a long outage leaves the user guessing whether
  // waiting helps.  After OVERLAY_ESCALATE_MS the overlay must say how
  // long it has been trying, hint at the fix and offer "Retry now",
  // which reconnects immediately; a server answer removes the button.
  {
    const pg = page();
    const {window, sockets} = pg;
    // The setTimeout wrappers record which ids the shim arms and clears
    // around real timers, so the backoff cancellation below is checked
    // by id instead of by sleeping shorter than the (1 s or longer)
    // backoff it would have to catch; the 1 s overlay tick runs on the
    // fake interval clock (`clock.tick`).
    const armed = [];
    const cleared = [];
    const realSetTimeout = window.setTimeout;
    const realClearTimeout = window.clearTimeout;
    window.setTimeout = function (fn, ms) {
      const id = realSetTimeout(fn, ms);
      armed.push(id);
      return id;
    };
    window.clearTimeout = function (id) {
      cleared.push(id);
      return realClearTimeout(id);
    };
    const clock = fakeIntervals(window);
    bootShim(window);
    const doc = window.document;
    const msg = doc.getElementById('kiss-server-loading-msg');
    try {
      sockets[0].fireClose();
      clock.tick(1000);
      assert.strictEqual(
        doc.getElementById('kiss-server-loading-action'),
        null,
        'no Retry button during the first seconds of an outage',
      );
      const realNow = window.Date.now;
      window.Date.now = function () {
        return realNow() + 9000;
      };
      clock.tick(1000);
      fireReconnect(pg);
      assert.match(
        msg.textContent,
        /^Still trying to reach the KISS Sorcar server \(\d+ s\)\. Check that it is running on this machine\.$/,
        'escalated overlay text names the elapsed time and a remedy',
      );
      const retry = doc.getElementById('kiss-server-loading-action');
      assert.ok(retry, 'the escalated overlay offers a button');
      assert.strictEqual(retry.textContent, 'Retry now');
      // Close the in-flight attempt so a backoff timer is pending when
      // the user clicks: Retry now must drop that timer and connect.
      const armedBefore = armed.length;
      sockets[sockets.length - 1].fireClose();
      assert.strictEqual(
        armed.length,
        armedBefore + 1,
        'closing the in-flight attempt arms exactly one backoff timer',
      );
      const backoffId = armed[armed.length - 1];
      const before = sockets.length;
      retry.click();
      assert.strictEqual(
        sockets.length,
        before + 1,
        'Retry now opens a new socket at once instead of waiting for the backoff',
      );
      assert.ok(
        cleared.includes(backoffId),
        'the pending backoff timer was cancelled, so no second attempt follows',
      );
      const sock = sockets[sockets.length - 1];
      sock.fireOpen();
      retry.click();
      assert.strictEqual(
        sockets.length,
        before + 1,
        'Retry now is a no-op while the socket is open',
      );
      sock.fireMessage({type: 'auth_required'});
      assert.strictEqual(
        doc.getElementById('kiss-server-loading-action'),
        null,
        'the server answering removes the Retry button',
      );
      window.Date.now = realNow;
      ok('a long outage escalates the overlay text and offers Retry now');
    } catch (err) {
      fail('overlay escalation broken', err);
    }
    window.close();
  }

  // A page without the overlay message node (older cached shell) must
  // survive the escalation tick without a script error.
  {
    const {window, sockets} = page({
      noModal: true,
      silent: true,
      noOverlay: true,
    });
    const clock = fakeIntervals(window);
    bootShim(window);
    try {
      sockets[0].fireClose();
      const realNow = window.Date.now;
      window.Date.now = function () {
        return realNow() + 9000;
      };
      clock.tick(1000);
      window.Date.now = realNow;
      assert.strictEqual(
        window.document.getElementById('kiss-server-loading-action'),
        null,
        'no button without a message node to attach it to',
      );
      ok('the escalation tick tolerates a page without the overlay message');
    } catch (err) {
      fail('escalation without message node broken', err);
    }
    window.close();
  }

  // Cancelling the password dialog must not strand the user behind a
  // spinner that pretends the server is starting: the overlay says a
  // password is needed and "Enter password" re-opens the dialog.
  {
    const pg = page();
    const {window, sockets} = pg;
    bootShim(window);
    const doc = window.document;
    const sock = sockets[0];
    sock.fireOpen();
    sock.fireMessage({type: 'auth_required'});
    const overlay = doc.getElementById('kiss-server-loading');
    const app = doc.getElementById('app');
    const modal = doc.getElementById('auth-modal');
    assert.ok(isVisible(app), 'app revealed while auth modal is open');
    assert.ok(isVisible(modal), 'auth modal is open on auth_required');
    ok('auth_required opens the modal over a revealed #app');
    doc.getElementById('auth-modal-cancel').click();
    await tick();
    try {
      assert.ok(
        !isVisible(app),
        'BYPASS: #app must be re-hidden after the password prompt is ' +
          'cancelled (unauthenticated visitor must not keep the app)',
      );
      assert.ok(
        isVisible(overlay),
        'the loading overlay must reappear after a cancelled password prompt',
      );
      assert.ok(!isVisible(modal), 'the modal is closed after cancel');
      assert.strictEqual(
        doc.getElementById('kiss-server-loading-msg').textContent,
        'A password is needed to use this server.',
      );
      const enter = doc.getElementById('kiss-server-loading-action');
      assert.ok(enter, 'the overlay offers a way back into the dialog');
      assert.strictEqual(enter.textContent, 'Enter password');
      // The server drops the idle unauthenticated socket after 60 s and
      // the reconnect gets auth_required again: the cancelled dialog
      // must stay closed and the overlay must keep its explanation.
      sock.fireClose();
      fireReconnect(pg);
      const msgEl = doc.getElementById('kiss-server-loading-msg');
      assert.strictEqual(
        msgEl.textContent,
        'A password is needed to use this server.',
        'the quiet reconnect does not flip the text back to "starting"',
      );
      const sock2 = sockets[sockets.length - 1];
      assert.notStrictEqual(sock2, sock, 'the shim reconnected underneath');
      sock2.fireOpen();
      sock2.fireMessage({type: 'auth_required'});
      assert.ok(
        !isVisible(doc.getElementById('auth-modal')),
        'a declined dialog is not popped back up by the reconnect',
      );
      assert.ok(!isVisible(doc.getElementById('app')), 'the app stays gated');
      assert.strictEqual(
        msgEl.textContent,
        'A password is needed to use this server.',
      );
      const enter2 = doc.getElementById('kiss-server-loading-action');
      assert.strictEqual(enter2.textContent, 'Enter password');
      // Click while the socket is down: the dialog opens and the shim
      // reconnects at once instead of waiting for the backoff.
      sock2.fireClose();
      const before = sockets.length;
      enter2.click();
      await tick();
      assert.ok(
        isVisible(doc.getElementById('auth-modal')),
        'Enter password re-opens the dialog',
      );
      assert.ok(
        isVisible(doc.getElementById('app')),
        'the app is revealed under the dialog again',
      );
      assert.strictEqual(
        doc.getElementById('kiss-server-loading-action'),
        null,
        'the button is gone once the dialog is open',
      );
      assert.strictEqual(
        sockets.length,
        before + 1,
        'Enter password on a closed socket reconnects immediately',
      );
      const sock3 = sockets[sockets.length - 1];
      sock3.fireOpen();
      sock3.fireMessage({type: 'auth_required'});
      assert.ok(
        isVisible(doc.getElementById('auth-modal')),
        'auth_required while the dialog is pending leaves it as it is',
      );
      // Another tab's stored password may win the race: auth_ok closes
      // the pending dialog without leaving a stale prompt behind.
      sock3.fireMessage({type: 'auth_ok'});
      assert.ok(
        !isVisible(doc.getElementById('auth-modal')),
        'auth_ok closes a pending dialog',
      );
      sock3.fireClose();
      const sock4 = fireReconnect(pg);
      sock4.fireOpen();
      sock4.fireMessage({type: 'auth_required'});
      assert.ok(
        isVisible(doc.getElementById('auth-modal')),
        'the next auth_required can open the dialog again (no stale prompt)',
      );
      ok(
        'a cancelled password prompt stays closed until Enter password is clicked',
      );
    } catch (err) {
      fail('Enter password re-open broken', err);
    }
    window.close();
  }

  // A wrong password is reported inside the still-open dialog, keeping
  // the typed text so the user can retype at once, and the socket close
  // that follows keeps the dialog as it is.
  {
    const {window, sockets} = page();
    bootShim(window);
    const doc = window.document;
    const sock = sockets[0];
    sock.fireOpen();
    sock.fireMessage({type: 'auth_required'});
    const input = doc.getElementById('auth-modal-input');
    input.value = 'wrong';
    doc.getElementById('auth-modal-ok').click();
    await tick();
    try {
      assert.deepStrictEqual(JSON.parse(sock.sent[sock.sent.length - 1]), {
        type: 'auth',
        password: 'wrong',
        parts: true,
      });
      // The typed guess is not stored until the server accepts it.
      assert.strictEqual(
        window.localStorage.getItem('sorcar-remote-pwd'),
        null,
        'a pending guess is not stored',
      );
      // A browser that forbids storage (private mode) must not turn the
      // wrong-password report into a script error (a stale stored
      // password stands in for what the refusal must forget).
      window.localStorage.setItem('sorcar-remote-pwd', 'stale');
      const realRemoveItem = window.Storage.prototype.removeItem;
      window.Storage.prototype.removeItem = function () {
        throw new Error('SecurityError');
      };
      sock.fireMessage({
        type: 'error',
        code: 'auth_failed',
        text: 'That password is not correct. Try again.',
      });
      window.Storage.prototype.removeItem = realRemoveItem;
      await tick();
      assert.ok(
        isVisible(doc.getElementById('auth-modal')),
        'the dialog stays open after a wrong password',
      );
      assert.strictEqual(
        doc.getElementById('auth-modal-error').textContent,
        'That password is not correct. Try again.',
      );
      assert.strictEqual(input.value, 'wrong', 'the typed text is kept');
      assert.strictEqual(
        window.localStorage.getItem('sorcar-remote-pwd'),
        'stale',
        'storage that throws is tolerated',
      );
      sock.fireMessage({
        type: 'error',
        code: 'auth_failed',
        text: 'That password is not correct. Try again.',
      });
      await tick();
      assert.strictEqual(
        window.localStorage.getItem('sorcar-remote-pwd'),
        null,
        'the rejected password is not stored for the reconnect',
      );
      assert.strictEqual(
        doc.getElementById('kiss-server-loading-msg').textContent,
        'KISS Sorcar Server is starting ...',
        'a wrong password never touches the overlay text',
      );
      ok('a wrong password is reported inside the dialog with the text kept');
    } catch (err) {
      fail('wrong-password feedback broken', err);
    }
    window.close();
  }

  // Any other pre-auth error (e.g. remote access disabled) replaces the
  // overlay text so the user learns why, and the close that follows
  // keeps that explanation instead of a spinner label.
  {
    const {window, sockets} = page();
    bootShim(window);
    const doc = window.document;
    const sock = sockets[0];
    sock.fireOpen();
    try {
      sock.fireMessage({
        type: 'error',
        text: 'Remote access is disabled on this server.',
      });
      const msg = doc.getElementById('kiss-server-loading-msg');
      assert.strictEqual(
        msg.textContent,
        'Remote access is disabled on this server.',
      );
      assert.ok(!isVisible(doc.getElementById('app')), 'the app stays gated');
      sock.fireClose();
      assert.strictEqual(
        msg.textContent,
        'Remote access is disabled on this server.',
        'the close after a pre-auth error keeps the explanation',
      );
      sockets[sockets.length - 1].fireOpen();
      sockets[sockets.length - 1].fireMessage({type: 'error'});
      assert.strictEqual(
        msg.textContent,
        'Something went wrong.',
        'an error frame without text still replaces the spinner label',
      );
      ok(
        'a pre-auth server error is explained on the overlay and survives the close',
      );
    } catch (err) {
      fail('pre-auth error overlay broken', err);
    }
    window.close();
  }

  // SECURITY (R4-1): without the dialog markup the shim falls back to
  // window.prompt(), which answers synchronously.  A wrong password
  // there, the auth_failed that follows, the reconnect and the next
  // auth_required must prompt AGAIN: the resolved fallback promise
  // must not linger as "a prompt is pending", which made every later
  // _promptForPassword a no-op and left the revealed app without any
  // way to log in.
  {
    const pg = page({noModal: true});
    const {window, sockets} = pg;
    const answers = ['wrong', 'right'];
    const prompts = [];
    window.prompt = function (label) {
      prompts.push(label);
      return answers.shift();
    };
    bootShim(window);
    const doc = window.document;
    const app = doc.getElementById('app');
    try {
      const s0 = sockets[0];
      s0.fireOpen();
      s0.fireMessage({type: 'auth_required'});
      await tick();
      assert.strictEqual(prompts.length, 1, 'the native prompt asked once');
      assert.deepStrictEqual(JSON.parse(s0.sent[s0.sent.length - 1]), {
        type: 'auth',
        password: 'wrong',
        parts: true,
      });
      s0.fireMessage({
        type: 'error',
        code: 'auth_failed',
        text: 'That password is not correct.',
      });
      assert.ok(!isVisible(app), 'auth_failed re-gates the app');
      s0.fireClose();
      const s1 = fireReconnect(pg);
      s1.fireOpen();
      s1.fireMessage({type: 'auth_required'});
      assert.strictEqual(
        prompts.length,
        2,
        'the next auth_required prompts again instead of being swallowed by a stale pending prompt',
      );
      await tick();
      assert.deepStrictEqual(JSON.parse(s1.sent[s1.sent.length - 1]), {
        type: 'auth',
        password: 'right',
        parts: true,
      });
      s1.fireMessage({type: 'auth_ok'});
      assert.ok(isVisible(app), 'the right password reveals the app');
      ok(
        'the native-prompt fallback re-prompts after a wrong password (no stale pending prompt)',
      );
    } catch (err) {
      fail('native-prompt fallback re-prompt broken', err);
    }
    window.close();
  }

  // R4-4: a lockout whose deadline has passed with the server still
  // unreachable must not count "0 s" forever.  Offline (fake sockets
  // never open): the overlay first returns to the plain label, then
  // escalates to "Still trying ..." + "Retry now" like any outage.
  {
    const pg = page();
    const {window, sockets} = pg;
    const clock = fakeIntervals(window);
    bootShim(window);
    const doc = window.document;
    const msg = doc.getElementById('kiss-server-loading-msg');
    const realNow = window.Date.now;
    // The lockout deadline is read off Date.now() as auth_locked arrives
    // and the overlay tick runs on the fake interval clock, so the clock
    // is frozen at `base` before the frame and moved by hand: on the
    // real clock, 400 ms spent between the frame and the first tick
    // (a scheduling or GC pause) would have run the lockout out before
    // the tick looked at it.
    const base = realNow();
    let now = base;
    window.Date.now = () => now;
    try {
      sockets[0].fireOpen();
      sockets[0].fireMessage({type: 'auth_locked', retry_after: 2});
      assert.strictEqual(
        msg.textContent,
        'Too many wrong passwords from this network. You can try again in 2 s.',
      );
      sockets[0].fireClose();
      // 1.6 s puts the tick mid-band (400 ms left), clear of the edge
      // where ceil() flips from 2 to 1.
      now = base + 1600;
      clock.tick(1000);
      assert.strictEqual(
        msg.textContent,
        'Too many wrong passwords from this network. You can try again in 1 s.',
        'the countdown ticks down while the lockout is still in force',
      );
      now = base + 2000;
      clock.tick(1000);
      fireReconnect(pg);
      assert.ok(
        sockets.length >= 2,
        'the reconnect scheduled for the lockout end was attempted',
      );
      assert.strictEqual(
        msg.textContent,
        'KISS Sorcar Server is starting ...',
        'an expired lockout gives the overlay back to the outage wording, not "0 s"',
      );
      assert.strictEqual(
        doc.getElementById('kiss-server-loading-action'),
        null,
        'no action button within the first seconds after the lockout ended',
      );
      now = base + 10000;
      clock.tick(1000);
      assert.match(
        msg.textContent,
        /^Still trying to reach the KISS Sorcar server \(\d+ s\)\. Check that it is running on this machine\.$/,
        'the outage clock started at the lockout end, so the overlay escalates',
      );
      const retry = doc.getElementById('kiss-server-loading-action');
      assert.ok(retry, 'the escalated overlay offers a button');
      assert.strictEqual(retry.textContent, 'Retry now');
      // The reconnect scheduled for the lockout end is still shaking
      // hands (the fake socket never opens): the button leaves it alone
      // rather than restart it (transportRetryNowConnecting.test.js);
      // once that attempt fails too, the button reconnects at once.
      const before = sockets.length;
      const inFlight = sockets[before - 1];
      assert.strictEqual(inFlight.readyState, window.WebSocket.CONNECTING);
      retry.click();
      assert.strictEqual(
        sockets.length,
        before,
        'Retry now leaves an in-flight handshake alone',
      );
      inFlight.fireClose();
      doc.getElementById('kiss-server-loading-action').click();
      assert.strictEqual(
        sockets.length,
        before + 1,
        'Retry now reconnects at once',
      );
      ok(
        'an expired lockout while offline escalates to Still trying + Retry now',
      );
    } catch (err) {
      fail('expired lockout offline handling broken', err);
    }
    window.Date.now = realNow;
    window.close();
  }

  // R4-4, dialog cancelled before the lockout: once the lockout runs
  // out offline the overlay returns to "A password is needed" with the
  // "Enter password" button (the state the cancel had set up), instead
  // of "0 s" forever.
  {
    const {window, sockets} = page();
    const clock = fakeIntervals(window);
    bootShim(window);
    const doc = window.document;
    const msg = doc.getElementById('kiss-server-loading-msg');
    const realNow = window.Date.now;
    try {
      sockets[0].fireOpen();
      sockets[0].fireMessage({type: 'auth_required'});
      doc.getElementById('auth-modal-cancel').click();
      await tick();
      assert.strictEqual(
        msg.textContent,
        'A password is needed to use this server.',
      );
      sockets[0].fireMessage({type: 'auth_locked', retry_after: 1});
      assert.match(msg.textContent, /try again in 1 s/);
      assert.strictEqual(
        doc.getElementById('kiss-server-loading-action'),
        null,
        'the lockout text replaces the Enter password button',
      );
      sockets[0].fireClose();
      window.Date.now = function () {
        return realNow() + 10000;
      };
      clock.tick(1000);
      assert.strictEqual(
        msg.textContent,
        'A password is needed to use this server.',
        'the expired lockout hands back to the cancelled-dialog explanation',
      );
      const enter = doc.getElementById('kiss-server-loading-action');
      assert.ok(enter, 'the Enter password button is back');
      assert.strictEqual(enter.textContent, 'Enter password');
      clock.tick(1000);
      assert.strictEqual(
        msg.textContent,
        'A password is needed to use this server.',
        'the overlay tick stopped: no escalation overwrites the explanation',
      );
      enter.click();
      assert.ok(
        isVisible(doc.getElementById('auth-modal')),
        'Enter password reopens the dialog',
      );
      ok('an expired lockout after a cancelled dialog restores Enter password');
    } catch (err) {
      fail('expired lockout after cancel broken', err);
    }
    window.Date.now = realNow;
    window.close();
  }

  // R4-4, the lockout runs out while a socket is open (the server is
  // about to answer): only the countdown ends; nothing is relabelled
  // and the server's auth_required opens the dialog as usual.
  {
    const {window, sockets} = page();
    const clock = fakeIntervals(window);
    bootShim(window);
    const doc = window.document;
    const msg = doc.getElementById('kiss-server-loading-msg');
    const realNow = window.Date.now;
    try {
      sockets[0].fireOpen();
      sockets[0].fireMessage({type: 'auth_locked', retry_after: 1});
      window.Date.now = function () {
        return realNow() + 2000;
      };
      clock.tick(1000);
      assert.match(
        msg.textContent,
        /try again in 1 s/,
        'an open socket at the lockout end leaves the text to the server answer',
      );
      assert.strictEqual(
        doc.getElementById('kiss-server-loading-action'),
        null,
      );
      sockets[0].fireMessage({type: 'auth_required'});
      assert.ok(
        isVisible(doc.getElementById('auth-modal')),
        'auth_required opens the dialog',
      );
      ok('an expired lockout with the socket open only ends the countdown');
    } catch (err) {
      fail('expired lockout with open socket broken', err);
    }
    window.Date.now = realNow;
    window.close();
  }

  // R4-4, a lockout announced during an outage that is already being
  // counted: when it expires offline the earlier outage clock is kept,
  // so the escalation follows from the original outage start.
  {
    const pg = page();
    const {window, sockets} = pg;
    const clock = fakeIntervals(window);
    bootShim(window);
    const doc = window.document;
    const msg = doc.getElementById('kiss-server-loading-msg');
    const realNow = window.Date.now;
    try {
      sockets[0].fireClose();
      const s1 = fireReconnect(pg);
      s1.fireOpen();
      s1.fireMessage({type: 'auth_locked', retry_after: 1});
      assert.match(msg.textContent, /try again in 1 s/);
      s1.fireClose();
      window.Date.now = function () {
        return realNow() + 10000;
      };
      clock.tick(1000);
      assert.match(
        msg.textContent,
        /^Still trying to reach the KISS Sorcar server \(\d+ s\)/,
        'the outage counted before the lockout resumes when the lockout expires',
      );
      assert.ok(
        doc.getElementById('kiss-server-loading-action'),
        'Retry now is offered',
      );
      ok('a lockout inside a counted outage keeps that outage clock on expiry');
    } catch (err) {
      fail('lockout inside outage broken', err);
    }
    window.Date.now = realNow;
    window.close();
  }

  // WebSocket auth is invisible to the browser's login heuristics, so an
  // interactive login is completed explicitly through the Credential
  // Management API on auth_ok (otherwise Terminal's later fetch opened a
  // "Save password?" prompt).  jsdom has no PasswordCredential: provide
  // one that records what was stored, and make store() resolve, reject
  // and throw, then the constructor throw (the API exists but is
  // disabled), in turn; none of these may block the login.  A silent
  // reconnect with the cached password never re-offers a save (nor does
  // a reload that reuses the stored password, next block).
  {
    const pg = page();
    const {window, sockets} = pg;
    const stored = [];
    let storeMode = 'resolve';
    window.PasswordCredential = function PasswordCredential(init) {
      if (storeMode === 'ctor-throw')
        throw new TypeError('PasswordCredential disabled');
      this.id = init.id;
      this.password = init.password;
    };
    Object.defineProperty(window.navigator, 'credentials', {
      configurable: true,
      value: {
        store(cred) {
          stored.push(cred);
          if (storeMode === 'throw')
            throw new Error('store is not allowed here');
          if (storeMode === 'reject')
            return Promise.reject(new Error('user declined'));
          return Promise.resolve(cred);
        },
      },
    });
    bootShim(window);
    const doc = window.document;
    const sock = sockets[0];
    const modal = doc.getElementById('auth-modal');
    const input = doc.getElementById('auth-modal-input');
    try {
      sock.fireOpen();
      for (const [mode, pwd] of [
        ['resolve', 'pw1'],
        ['reject', 'pw2'],
        ['throw', 'pw3'],
        ['ctor-throw', 'pw4'],
      ]) {
        storeMode = mode;
        sock.fireMessage({type: 'auth_required'});
        assert.ok(isVisible(modal), `the dialog opens (${mode})`);
        input.value = pwd;
        doc.getElementById('auth-modal-ok').click();
        await tick();
        assert.deepStrictEqual(JSON.parse(sock.sent[sock.sent.length - 1]), {
          type: 'auth',
          password: pwd,
          parts: true,
        });
        sock.fireMessage({type: 'auth_ok'});
        await tick();
        assert.ok(!isVisible(modal), `the dialog closes on auth_ok (${mode})`);
        assert.strictEqual(
          input.value,
          '',
          `the dialog input is cleared once the login completes (${mode})`,
        );
        if (mode === 'ctor-throw') continue;
        const last = stored[stored.length - 1];
        assert.ok(
          last instanceof window.PasswordCredential,
          `a PasswordCredential is offered to the browser (${mode})`,
        );
        assert.deepStrictEqual(
          {id: last.id, password: last.password},
          {id: 'remote', password: pwd},
          `the typed password is what the browser is asked to save (${mode})`,
        );
      }
      assert.strictEqual(
        stored.length,
        3,
        'every interactive login offers the password to the browser exactly ' +
          'once; a throwing constructor stores nothing',
      );
      // Silent reconnect: the cached password goes out from onopen and
      // must not be offered to the credential store again.
      storeMode = 'resolve';
      sock.fireClose();
      const s1 = fireReconnect(pg);
      s1.fireOpen();
      assert.deepStrictEqual(
        JSON.parse(s1.sent[0]),
        {type: 'auth', password: 'pw4', parts: true},
        'the cached password reconnects',
      );
      s1.fireMessage({type: 'auth_ok'});
      await tick();
      assert.strictEqual(
        stored.length,
        3,
        'a silent reconnect never re-offers a save',
      );
      ok(
        'an interactive login offers the password to the browser; store rejecting or throwing is harmless',
      );
    } catch (err) {
      fail('credential store on auth_ok broken', err);
    }
    window.close();
  }
  {
    const {window, sockets} = page();
    window.localStorage.setItem('sorcar-remote-pwd', 'saved');
    const stored = [];
    window.PasswordCredential = function PasswordCredential() {};
    Object.defineProperty(window.navigator, 'credentials', {
      configurable: true,
      value: {
        store(cred) {
          stored.push(cred);
          return Promise.resolve(cred);
        },
      },
    });
    bootShim(window);
    const sock = sockets[0];
    try {
      sock.fireOpen();
      assert.deepStrictEqual(JSON.parse(sock.sent[sock.sent.length - 1]), {
        type: 'auth',
        password: 'saved',
        parts: true,
      });
      sock.fireMessage({type: 'auth_ok'});
      await tick();
      assert.deepStrictEqual(
        stored,
        [],
        'a silent login with the stored password never re-offers it to the browser',
      );
      ok(
        'a silent login with the stored password is not offered to the browser',
      );
    } catch (err) {
      fail('silent login credential handling broken', err);
    }
    window.close();
  }

  // When install.sh rotates the password under an authenticated socket,
  // the server answers a frame with ``auth_failed`` and closes (the
  // per-frame password, the forgotten password and the reconnect's
  // empty probe are transportFramePassword.test.js's).  Here: a browser
  // that forbids storage (private mode) must not turn the refusal into a
  // script error, and the refusal opens no dialog until the reconnect's
  // ``auth_required`` asks for the new password.
  {
    const pg = page();
    const {window, sockets} = pg;
    window.localStorage.setItem('sorcar-remote-pwd', 'rotated-away');
    bootShim(window);
    const doc = window.document;
    const sock = sockets[0];
    try {
      sock.fireOpen();
      sock.fireMessage({type: 'auth_ok'});
      await tick();
      const realRemoveItem = window.Storage.prototype.removeItem;
      window.Storage.prototype.removeItem = function () {
        throw new Error('SecurityError');
      };
      sock.fireMessage({
        type: 'error',
        code: 'auth_failed',
        text: 'That password is not correct. Try again.',
      });
      window.Storage.prototype.removeItem = realRemoveItem;
      await tick();
      assert.strictEqual(
        window.localStorage.getItem('sorcar-remote-pwd'),
        'rotated-away',
        'storage that throws is tolerated',
      );
      assert.ok(
        !isVisible(doc.getElementById('auth-modal')),
        'a post-auth refusal opens no dialog by itself: the server closes the socket',
      );
      // With working storage the stale password is forgotten, so the
      // reconnect probes with the uncounted empty one.
      sock.fireMessage({
        type: 'error',
        code: 'auth_failed',
        text: 'That password is not correct. Try again.',
      });
      await tick();
      sock.fireClose();
      const s1 = fireReconnect(pg);
      s1.fireOpen();
      s1.fireMessage({type: 'auth_required'});
      await tick();
      assert.ok(
        isVisible(doc.getElementById('auth-modal')),
        'the user is asked for the new password',
      );
      ok(
        'a post-auth refusal tolerates throwing storage; the reconnect asks',
      );
    } catch (err) {
      fail('post-auth auth_failed handling broken', err);
    }
    window.close();
  }

  // Settings > Remote password saved: the daemon tells the saving page
  // the new password with ``remotePasswordChanged`` (the frames that
  // carry it, its stored copy, malformed notices, an empty password and
  // a loopback page are transportFramePassword.test.js's).  A storage
  // that throws must not stop a page that holds a password adopting a
  // new one, nor dropping a cleared one (remote access turned off).
  {
    const {window, sockets} = page();
    window.localStorage.setItem('sorcar-remote-pwd', 'old-pw');
    bootShim(window);
    const sock = sockets[0];
    try {
      sock.fireOpen();
      sock.fireMessage({type: 'auth_ok'});
      await tick();
      const realSetItem = window.Storage.prototype.setItem;
      window.Storage.prototype.setItem = function () {
        throw new Error('SecurityError');
      };
      sock.fireMessage({type: 'remotePasswordChanged', password: 'new-pw'});
      window.Storage.prototype.setItem = realSetItem;
      await tick();
      window.acquireTransport().postMessage({type: 'runTask', prompt: 'x'});
      assert.deepStrictEqual(
        JSON.parse(sock.sent[sock.sent.length - 1]),
        {password: 'new-pw', type: 'runTask', prompt: 'x'},
        'the next frame carries the rotated password even when storage throws',
      );
      assert.strictEqual(
        window.localStorage.getItem('sorcar-remote-pwd'),
        'old-pw',
        'storage that throws is tolerated',
      );
      const realRemoveItem = window.Storage.prototype.removeItem;
      window.Storage.prototype.removeItem = function () {
        throw new Error('SecurityError');
      };
      sock.fireMessage({type: 'remotePasswordChanged', password: ''});
      window.Storage.prototype.removeItem = realRemoveItem;
      await tick();
      window.acquireTransport().postMessage({type: 'runTask', prompt: 'w'});
      assert.deepStrictEqual(
        JSON.parse(sock.sent[sock.sent.length - 1]),
        {type: 'runTask', prompt: 'w'},
        'an empty password makes the next frame bare even when storage throws',
      );
      ok('a changed or cleared password is adopted even when storage throws');
    } catch (err) {
      fail('remotePasswordChanged adoption broken', err);
    }
    window.close();
  }
  {
    // The macOS standalone app's popup window (named by
    // media/appWindow.html) marks its connection so the daemon can
    // tell whether the window is open; any other page connects bare.
    const {window, sockets} = page({noOverlay: true});
    window.name = 'kiss-app-window';
    bootShim(window);
    try {
      assert.strictEqual(
        sockets[0].url,
        'wss://example.test/ws?appWindow=1',
        'the popup marks its connection',
      );
      ok('the standalone app window connects as /ws?appWindow=1');
    } catch (err) {
      fail('standalone app window connection broken', err);
    }
    window.close();
    const bare = page({noOverlay: true});
    bootShim(bare.window);
    try {
      assert.strictEqual(
        bare.sockets[0].url,
        'wss://example.test/ws',
        'other pages connect bare',
      );
      ok('a page that is not the standalone app window connects as /ws');
    } catch (err) {
      fail('plain page connection broken', err);
    }
    bare.window.close();
  }
  {
    // The popup's reconnect backoff is capped at 5-10 s (the daemon
    // takes it for closed while it is not connected); other pages back
    // off to 30-60 s.  Every socket dies at once, so each close
    // schedules the next, longer, attempt.
    function reconnectDelays(name) {
      const dom = buildDom();
      const {window} = dom;
      const sockets = [];
      installFakeWebSocket(window, sockets, {connecting: true});
      window.name = name;
      const timers = installFakeTimers(window);
      bootShim(window);
      const delays = [];
      for (let i = 0; i < 10; i++) {
        sockets[sockets.length - 1].fireClose();
        const reconnect = timers[timers.length - 1];
        delays.push(reconnect.ms);
        reconnect.fn();
      }
      window.close();
      return delays;
    }
    try {
      const popup = reconnectDelays('kiss-app-window');
      const plainDelays = reconnectDelays('');
      assert.ok(
        popup.every(ms => ms <= 10000),
        `the popup never waits longer than 10 s: ${popup}`,
      );
      assert.ok(
        popup.slice(-3).every(ms => ms >= 5000),
        `the popup's backoff settles at 5-10 s: ${popup}`,
      );
      assert.ok(
        plainDelays.some(ms => ms > 10000),
        `other pages back off beyond 10 s: ${plainDelays}`,
      );
      ok(
        'the standalone app window reconnects within 10 s, other pages back off further',
      );
    } catch (err) {
      fail('standalone app window reconnect cap broken', err);
    }
  }

  console.log('\nAll remotePasswordBypass tests passed.');
}

run().catch(err => fail('unexpected error', err));
