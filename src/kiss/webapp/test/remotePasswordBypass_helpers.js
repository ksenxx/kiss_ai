// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// What the suites of the password view of media/transport.js share
// (remotePasswordBypass.test.js and the suites that open the same
// page): the page with its overlay, its fake WebSocket and its recorded
// timers, and how a reconnect backoff is fired at once.

'use strict';

const assert = require('assert');
const fs = require('fs');
const path = require('path');
const {JSDOM, VirtualConsole} = require('jsdom');
const {sleep} = require('./simplify2_harness');
const {installFakeWebSocket} = require('./transport_page_helpers');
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
  // A page of the tunnel (https), unless `url` names another address
  // the daemon serves it at.
  if (!opts.opaqueOrigin) jsdomOpts.url = opts.url || 'https://example.test/';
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

module.exports = {
  FROZEN_NOW_MS,
  readAssetGuardJs,
  buildDom,
  fireReconnect,
  page,
  isVisible,
  tick,
  plain,
};
