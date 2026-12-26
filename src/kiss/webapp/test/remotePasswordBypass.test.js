// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

'use strict';

const assert = require('assert');
const {fakeIntervals} = require('./simplify2_harness');
const {
  installFakeWebSocket,
  installFakeTimers,
  readShimJs,
  bootShim,
  ok,
  fail,
} = require('./transport_page_helpers');
const {
  FROZEN_NOW_MS,
  readAssetGuardJs,
  buildDom,
  fireReconnect,
  page,
  isVisible,
  tick,
  plain,
} = require('./remotePasswordBypass_helpers');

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

async function run() {
  const shimJs = readShimJs();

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
    // holds a pre-auth setWorkDir (once-only: sent once, after the boot
    // batch is confirmed) and remembers nothing about it in
    // sessionStorage.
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

    // A frame for the connection that is up alone (a terminal's
    // keystrokes) is refused while none is, and waits in no queue (the
    // frames that follow `auth_ok` below are without it); on the
    // connection that is up it goes out at once.
    assert.strictEqual(api.postLive({type: 'terminalInput', data: 'a'}), false);
    s0.sent.length = 0;
    s0.fireMessage({type: 'auth_ok'});
    assert.strictEqual(api.postLive({type: 'terminalInput', data: 'b'}), true);
    const live = JSON.parse(s0.sent.pop());
    assert.deepStrictEqual([live.type, live.data], ['terminalInput', 'b']);
    try {
      assert.deepStrictEqual(
        s0.sent.map(d => JSON.parse(d).type),
        ['ping'],
        'the probe of the empty batch: the held frame waits for its pong',
      );
      // The server took the boot batch: nothing is owed to a later
      // socket, and the held setWorkDir goes out once, as posted.
      s0.fireMessage({type: 'pong'});
      assert.ok(
        /"workDir":"\/w"/.test(s0.sent[1]),
        'the held setWorkDir goes out as posted',
      );
      ok('auth_ok flushes the queue once, with no work-dir replay of its own');
    } catch (err) {
      fail('auth_ok flush broken', err);
    }

    api.postMessage({type: 'setWorkDir'});
    assert.strictEqual(
      window.sessionStorage.getItem('sorcar-work-dir'),
      null,
      'a bare setWorkDir leaves sessionStorage alone too',
    );
    assert.deepStrictEqual(
      s0.sent.map(d => JSON.parse(d).type),
      ['ping', 'setWorkDir', 'setWorkDir'],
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
    const nativePrompts = [];
    window.prompt = function (label) {
      nativePrompts.push(label);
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

    // This page has no password view to ask in: the browser's own
    // prompt is not asked in its place, and no guess is sent.
    sock.sent.length = 0;
    sock.fireMessage({type: 'auth_required'});
    await tick();
    try {
      assert.deepStrictEqual(
        nativePrompts,
        [],
        'missing password-view nodes must not fall back to window.prompt()',
      );
      assert.deepStrictEqual(sock.sent, [], 'no guess is sent');
      ok('missing password-view nodes never fall back to window.prompt()');
    } catch (err) {
      fail('a page without the password view used window.prompt()', err);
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
        {type: 'auth', password: 'pw2', parts: true, bundle: true, slices: true},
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
    const pg = page();
    const {window, sockets} = pg;
    // Eval the shim WITHOUT the parser-finished simulation: jsdom
    // keeps readyState 'loading' here, exactly like a real page whose
    // later body scripts are still being fetched.
    window.eval(shimJs + '\n//# sourceURL=ws-shim.js');
    // The first connection fails during the parse: all that the shim
    // said about the connection is flushed, not its first word alone.
    sockets[0].fireClose();
    const sock = fireReconnect(pg);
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
    const {window, sockets, timers} = page();
    const waiting = ms =>
      timers.find(t => t.fn.name === '_deliverWaiting' && t.ms === ms);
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
      // The app is drawn before it is filled: DOMContentLoaded hands
      // out the connection's state (it uncovers the app); the daemon's
      // frames, and one that arrives meanwhile, wait for the frame that
      // draws it, or for a second in a page that draws none (the
      // timer run here by hand).
      sock.fireMessage({type: 'models', models: []});
      assert.deepStrictEqual(
        seen,
        ['daemonStatus'],
        'only the connection state is handed out at DOMContentLoaded',
      );
      waiting(1000).fn();
      assert.deepStrictEqual(
        seen,
        ['daemonStatus', 'tabsState', 'models'],
        'a frame from the interactive gap flushes AFTER the earlier queued frames',
      );
      for (let i = 0; i < 400 && !(waiting(0) || {}).ran; i++) await tick();
      assert.ok(waiting(0).ran, 'the frame that draws the app came');
      sock.fireMessage({type: 'tabsState', tabs: []});
      assert.strictEqual(
        seen.length,
        4,
        'that frame hands out nothing twice, and nothing waits after it',
      );
      ok(
        'frames arriving between readyState interactive and DOMContentLoaded keep their order',
      );
    } catch (err) {
      fail('pre-parse ordering broken', err);
    }
    window.close();
  }

  for (const hidden of [false, true]) {
    // The Chats list of a long history takes the page longer to handle
    // than all the frames behind it: a page that draws gets those from
    // a further timer, behind the picture of the list, and a frame
    // that arrives meanwhile waits behind them.  A hidden page draws
    // nothing and runs its timers once a second: it gets all in one go.
    const {window, sockets, timers} = page();
    const waiting = ms =>
      timers.find(
        t => t.fn.name === '_deliverWaiting' && t.ms === ms && !t.ran,
      );
    Object.defineProperty(window.document, 'hidden', {get: () => hidden});
    const seen = [];
    // What handling each frame costs the app, in ms of the page's clock.
    const cost = {tabsState: 7, history: 8};
    let now = FROZEN_NOW_MS;
    window.Date.now = () => now;
    window.addEventListener('message', ev => {
      seen.push(ev.data.type);
      now += cost[ev.data.type] || 0;
    });
    window.eval(shimJs + '\n//# sourceURL=ws-shim.js');
    const sock = sockets[0];
    sock.fireOpen();
    sock.fireMessage({type: 'auth_ok'});
    for (const type of ['tabsState', 'history', 'models', 'configData']) {
      sock.fireMessage({type});
    }
    const first = ['daemonStatus', 'tabsState', 'history'];
    const rest = ['models', 'configData', 'focusInput'];
    try {
      window.document.dispatchEvent(
        new window.Event('DOMContentLoaded', {bubbles: true}),
      );
      waiting(1000).fn();
      if (hidden) {
        assert.deepStrictEqual(
          seen,
          first.concat(rest.slice(0, 2)),
          'a hidden page is handed everything at once',
        );
        assert.strictEqual(waiting(0), undefined, 'and no further timer');
      } else {
        assert.deepStrictEqual(
          seen,
          first,
          'the frames behind one that took long wait; a shorter one holds nothing up',
        );
        sock.fireMessage({type: 'focusInput'});
        assert.deepStrictEqual(
          seen,
          first,
          'a frame that arrives meanwhile waits',
        );
        waiting(0).fn();
        assert.deepStrictEqual(
          seen,
          first.concat(rest),
          'a further timer hands out the rest, in the order of arrival',
        );
      }
      sock.fireMessage({type: 'tabsState'});
      waiting(1000).fn();
      assert.strictEqual(
        seen.filter(type => type === 'tabsState').length,
        2,
        'a frame that arrives afterwards is handed out at once, nothing twice',
      );
      ok(`a long frame among those that waited (hidden page: ${hidden})`);
    } catch (err) {
      fail(`frames behind a long one (hidden page: ${hidden})`, err);
    }
    window.close();
  }

  {
    // A password asked for while the page is still parsing opens the
    // password view inside a hidden #app: the ``daemonStatus`` that
    // puts #app on screen waits in the queue, and a browser gives the
    // keyboard to no field of a hidden box, so the view's own focus()
    // comes to nothing there.  The flush hands the keyboard to the
    // password field once #app is shown.  (No task may pass before
    // the flush here: jsdom ends its parse on the next one.)
    const {window, sockets} = page();
    window.eval(shimJs + '\n//# sourceURL=ws-shim.js');
    const doc = window.document;
    const sock = sockets[0];
    sock.fireOpen();
    sock.fireMessage({type: 'auth_required'});
    const app = doc.getElementById('app');
    const field = doc.getElementById('auth-modal-input');
    try {
      assert.ok(
        isVisible(doc.getElementById('auth-modal')),
        'the password view opened while the page parsed',
      );
      assert.ok(!isVisible(app), '#app waits for the queued daemonStatus');
      assert.strictEqual(doc.activeElement, doc.body);
      doc.dispatchEvent(new window.Event('DOMContentLoaded', {bubbles: true}));
      assert.ok(isVisible(app), 'the flush puts #app on screen');
      assert.strictEqual(
        doc.activeElement,
        field,
        'the password field has the keyboard once #app is shown',
      );
      ok(
        'a password view opened while the page parsed takes the keyboard at the flush',
      );
    } catch (err) {
      fail(
        'password view opened while parsing: the keyboard is not handed over',
        err,
      );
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
      assert.ok(
        backoff.ms >= 500 && backoff.ms < 1000,
        `first retry: ${backoff.ms}`,
      );
      backoff.fn();
      assert.strictEqual(sockets.length, 2, 'the backoff opens a new socket');
      ok('a half-open socket is dropped by the stale check and reconnected');
    } catch (err) {
      fail('stale-socket detection broken', err);
    }
    try {
      // The backoff is forgiven only by a session that stays up 30 s:
      // a socket that dies right after auth_ok (a daemon that accepts
      // the connection and then drops it during the replay) escalates
      // the next delay instead of retrying every half second.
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
      // A socket that is closing is left to its ``onclose``: the check
      // armed when it was created neither drops it nor runs again.
      third.fn();
      const check = timers[timers.length - 1];
      assert.strictEqual(check.ms, 15000, 'a new socket arms the stale check');
      sockets[3].readyState = window.WebSocket.CLOSING;
      now += 45000;
      check.fn();
      assert.strictEqual(sockets[3].closed, false, 'not dropped');
      assert.strictEqual(timers[timers.length - 1], check, 'not re-armed');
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
    // the fetch) reloads the page, up to three times in a row; any
    // other error event is ignored.  jsdom keeps readyState 'loading'
    // until a later macrotask, so the synchronous part below runs
    // while the document still counts as parsing.  Each reload starts
    // a fresh document with a fresh guard instance, which re-evaluating
    // the guard script stands in for (the sessionStorage of the tab,
    // where the reload count lives, survives a reload).
    const reloads = [];
    const dom = buildDom({reloads});
    const {window} = dom;
    const doc = window.document;
    installFakeWebSocket(window, [], {connecting: true});
    const COUNT = 'sorcar-asset-reloads';
    const abandoned = [];
    window.addEventListener('kiss-load-abandoned', e => abandoned.push(e));
    const overlayWords = () =>
      [...doc.getElementById('kiss-server-loading').children].map(
        el => el.textContent,
      );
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
    function count() {
      return window.sessionStorage.getItem(COUNT);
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
      assert.strictEqual(count(), '1', 'the reload is counted');
      failLoad('link', {rel: 'stylesheet', href: '/media/remote-codex.css'});
      assert.strictEqual(
        reloads.length,
        1,
        'a second asset of the same document failing does not reload again',
      );
      assert.strictEqual(count(), '1', '... nor counts a second one');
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
      assert.strictEqual(reloads.length, 3, 'a third reload in a row');
      assert.strictEqual(count(), '3');
      // However long each asset took to fail (no time window): the
      // fourth document in a row is not reloaded.  Its stylesheet's
      // failure stays visible; its script's document, which cannot
      // boot, is given up with the Reload button.
      const frozenNow = window.Date.now;
      window.Date.now = () => FROZEN_NOW_MS + 3600000;
      newDocumentGuard();
      failLoad('link', {rel: 'stylesheet', href: '/media/main.css'});
      assert.deepStrictEqual([reloads.length, abandoned.length], [3, 0]);
      failLoad('script', {src: '/media/main.js'});
      window.Date.now = frozenNow;
      assert.deepStrictEqual(
        [reloads.length, abandoned.length, overlayWords()],
        [3, 1, ['The page did not finish loading.', 'Reload']],
        'a fourth script failure in a row gives the document up',
      );
      // A document that parses with an asset failed gives no reload
      // back; one that parses cleanly does.
      doc.dispatchEvent(new window.Event('DOMContentLoaded'));
      assert.strictEqual(count(), '3');
      newDocumentGuard();
      doc.dispatchEvent(new window.Event('DOMContentLoaded'));
      assert.strictEqual(count(), null, 'a clean parse resets the count');
      newDocumentGuard();
      failLoad('link', {rel: 'stylesheet', href: '/media/remote-codex.css'});
      assert.strictEqual(reloads.length, 4, 'the reload budget is back');
      const realGetItem = window.Storage.prototype.getItem;
      window.Storage.prototype.getItem = function () {
        throw new Error('SecurityError');
      };
      newDocumentGuard();
      failLoad('link', {rel: 'stylesheet', href: '/media/remote-codex.css'});
      assert.deepStrictEqual([reloads.length, abandoned.length], [4, 1]);
      failLoad('script', {src: '/media/main.js'});
      window.Storage.prototype.getItem = realGetItem;
      assert.deepStrictEqual(
        [reloads.length, abandoned.length],
        [4, 2],
        'without storage there is no loop guard: no reload, and a ' +
          'failed script gives the document up',
      );
      await tick();
      assert.notStrictEqual(doc.readyState, 'loading');
      window.sessionStorage.removeItem(COUNT);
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
        'a page asset failing to load mid-parse reloads up to three times in a row',
      );
    } catch (err) {
      fail('asset load-error recovery broken', err);
    }
    window.close();
  }

  // Audit 2026-12-13 (W1-14): a page script whose response neither
  // ends nor fails fires no event, and the parser waited for it for
  // good.  The guard's minute is the window's 60 s timer, kept here
  // and run by hand; re-evaluating the guard stands for the reloaded
  // document, as above.
  {
    const STALLS = 'sorcar-asset-stalls';
    const opened = [];
    // A parsing document whose 60 s timers `minute()` runs; `opts` are
    // buildDom's.
    const parsing = opts => {
      const reloads = [];
      const {window} = buildDom({...opts, reloads});
      opened.push(window);
      const sockets = [];
      installFakeWebSocket(window, sockets, {connecting: true});
      const abandoned = [];
      window.addEventListener('kiss-load-abandoned', e => abandoned.push(e));
      const waits = new Set();
      let armed = 0;
      const {setTimeout: set, clearTimeout: clear} = window;
      window.setTimeout = (fn, ms) => {
        if (ms !== 60000) return set.call(window, fn, ms);
        armed++;
        waits.add(fn);
        return fn;
      };
      window.clearTimeout = id => {
        if (!waits.delete(id)) clear.call(window, id);
      };
      const escaped = [];
      window.addEventListener('error', e => escaped.push(e.message));
      return {
        window,
        reloads,
        sockets,
        abandoned,
        waits,
        escaped,
        armed: () => armed,
        stalls: () => window.sessionStorage.getItem(STALLS),
        guard: () =>
          window.eval(readAssetGuardJs() + '\n//# sourceURL=asset-guard.js'),
        arrive: () => {
          const script = window.document.createElement('script');
          window.document.head.appendChild(script);
          script.dispatchEvent(new window.Event('load'));
        },
        minute: () => {
          const due = [...waits];
          waits.clear();
          due.forEach(fn => fn());
        },
      };
    };
    try {
      const page = parsing();
      page.guard();
      assert.strictEqual(page.window.document.readyState, 'loading');
      page.arrive();
      assert.deepStrictEqual(
        [page.armed(), page.waits.size, page.reloads.length],
        [2, 1, 0],
        'an asset that arrives begins the wait again',
      );
      page.minute();
      assert.deepStrictEqual([page.reloads.length, page.stalls()], [1, '1']);
      // An asset that arrives while the reload is on its way.
      page.arrive();
      page.minute();
      assert.deepStrictEqual([page.reloads.length, page.stalls()], [1, '1']);
      page.guard();
      page.minute();
      assert.deepStrictEqual([page.reloads.length, page.stalls()], [2, '2']);
      // The third document in a row is given up.  Its transport, there
      // since before the script that stalls, keeps a frame for the end
      // of the parse: that frame goes, and no later one is handed out,
      // a frame of the daemon's or word of the connection (a main.js
      // that ran before the script that stalls would uncover the page
      // at the `daemonStatus` of the next connection).
      page.guard();
      const seen = [];
      page.window.addEventListener('message', ev => seen.push(ev.data.type));
      page.window.eval(shimJs + '\n//# sourceURL=ws-shim.js');
      page.sockets[0].fireOpen();
      page.sockets[0].fireMessage({type: 'auth_ok'});
      assert.deepStrictEqual([seen, page.abandoned.length], [[], 0]);
      page.minute();
      page.sockets[0].fireMessage({type: 'tabsState', tabs: []});
      page.sockets[0].fireClose();
      assert.deepStrictEqual(
        [page.reloads.length, page.stalls(), page.abandoned.length, seen],
        [2, '2', 1, []],
      );
      // It says so where the spinner was, in a node the transport does
      // not write to, and reloads at the user's word.
      const overlay = page.window.document.getElementById('kiss-server-loading');
      assert.deepStrictEqual(
        [...overlay.children].map(el => [el.tagName, el.className, el.id, el.textContent]),
        [
          ['DIV', 'kiss-server-loading-msg', '', 'The page did not finish loading.'],
          ['BUTTON', 'auth-modal-btn auth-modal-ok', '', 'Reload'],
        ],
      );
      overlay.querySelector('button').click();
      assert.strictEqual(page.reloads.length, 3);
      // It parses after all: both reloads are back, and an asset
      // added later is not waited for.
      page.guard();
      await tick();
      assert.deepStrictEqual([page.waits.size, page.stalls()], [0, null]);
      const before = page.armed();
      page.arrive();
      assert.strictEqual(page.armed(), before);

      // Without storage there is no loop guard, so no reload: the first
      // document is given up, here one with no overlay to say it in.
      // The end of the parse is no error either.
      const bare = parsing({noModal: true});
      const refuse = () => {
        throw new Error('SecurityError');
      };
      bare.window.Storage.prototype.getItem = refuse;
      bare.window.Storage.prototype.removeItem = refuse;
      bare.guard();
      bare.minute();
      bare.arrive();
      bare.minute();
      await tick();
      assert.deepStrictEqual(
        [bare.reloads, bare.abandoned.length, bare.waits.size, bare.escaped],
        [[], 1, 0, []],
      );
      ok(
        'a page asset that never arrives reloads twice in a row at most, ' +
          'then the document is given up',
      );
    } catch (err) {
      fail('stalled asset recovery broken', err);
    }
    opened.forEach(window => window.close());
  }

  // A bare spinner for a long outage leaves the user guessing whether
  // waiting helps.  After OVERLAY_ESCALATE_MS the overlay must say how
  // long it has been trying, hint at the fix and offer "Retry now",
  // which reconnects immediately; a server answer removes the button.
  {
    const pg = page();
    const {window, sockets} = pg;
    // The page's timer record (pg.timers) tells which timers the shim
    // arms and clears around real ones, so the backoff cancellation
    // below is checked on its record instead of by sleeping shorter than
    // the (1 s or longer) backoff it would have to catch; the 1 s overlay
    // tick runs on the fake interval clock (`clock.tick`).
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
      const armedBefore = pg.timers.length;
      sockets[sockets.length - 1].fireClose();
      assert.strictEqual(
        pg.timers.length,
        armedBefore + 1,
        'closing the in-flight attempt arms exactly one backoff timer',
      );
      const backoff = pg.timers[pg.timers.length - 1];
      const before = sockets.length;
      retry.click();
      assert.strictEqual(
        sockets.length,
        before + 1,
        'Retry now opens a new socket at once instead of waiting for the backoff',
      );
      assert.ok(
        backoff.cleared,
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
    // The password view is the page while it is open: #app is on
    // screen for it, and body.auth-view-open (main.css) lays nothing
    // of the app out with it.
    const asksAlone = () => doc.body.classList.contains('auth-view-open');
    assert.ok(isVisible(app), '#app is on screen for the password view');
    assert.ok(isVisible(modal), 'the password view is open on auth_required');
    assert.ok(asksAlone(), 'the open password view is the page');
    ok('auth_required shows the password view as the page, with no app under it');
    doc.getElementById('auth-modal-cancel').click();
    await tick();
    try {
      assert.ok(!asksAlone(), 'a cancelled view no longer stands for the page');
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
        '#app is on screen for the password view again',
      );
      assert.ok(asksAlone(), 'the re-opened password view is the page again');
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
      assert.ok(!asksAlone(), 'auth_ok gives the page to the app');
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
        bundle: true,
        slices: true,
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

  // SECURITY (R4-1): a page without the password view's markup has
  // nowhere to ask.  It never asks through window.prompt() (the app
  // opens no native dialog), and it never keeps the app that
  // auth_required revealed: it is gated as after a Cancel, at every
  // auth_required.  The answer that settled at once must not linger as
  // "a prompt is pending" either: the page a later auth_ok admits
  // (another tab stored the password) is revealed.
  {
    const pg = page({noModal: true});
    const {window, sockets} = pg;
    const prompts = [];
    window.prompt = function (label) {
      prompts.push(label);
      return 'guess';
    };
    bootShim(window);
    const doc = window.document;
    const app = doc.getElementById('app');
    const gated = {type: 'daemonStatus', connected: false, reconnecting: false};
    try {
      const s0 = sockets[0];
      s0.fireOpen();
      const sentAtOpen = s0.sent.length;
      s0.fireMessage({type: 'auth_required'});
      await tick();
      assert.deepStrictEqual(prompts, [], 'the native prompt is never asked');
      assert.strictEqual(s0.sent.length, sentAtOpen, 'no guess is sent');
      assert.ok(!isVisible(app), 'a page that cannot ask is gated');
      assert.deepStrictEqual(plain(pg.statuses[pg.statuses.length - 1]), gated);
      s0.fireClose();
      const s1 = fireReconnect(pg);
      s1.fireOpen();
      const sentAtReopen = s1.sent.length;
      s1.fireMessage({type: 'auth_required'});
      await tick();
      assert.deepStrictEqual(prompts, [], 'nor at the next auth_required');
      assert.strictEqual(s1.sent.length, sentAtReopen);
      assert.ok(!isVisible(app), 'the page stays gated');
      s1.fireMessage({type: 'auth_ok'});
      assert.ok(isVisible(app), 'the page the server admits is revealed');
      ok(
        'a page without the password view is gated and never asks through window.prompt()',
      );
    } catch (err) {
      fail('a page without the password view is not gated', err);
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
          bundle: true,
          slices: true,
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
        {type: 'auth', password: 'pw4', parts: true, bundle: true, slices: true},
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
        bundle: true,
        slices: true,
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
    // tell whether the window is open, and names its window's bounds,
    // by which the daemon finds the window; any other page connects
    // bare.
    const {window, sockets} = page({noOverlay: true});
    window.name = 'kiss-app-window';
    const bounds = {screenX: 123, screenY: 77, outerWidth: 640, outerHeight: 480};
    for (const [name, value] of Object.entries(bounds)) {
      Object.defineProperty(window, name, {value, configurable: true});
    }
    bootShim(window);
    try {
      assert.strictEqual(
        sockets[0].url,
        'wss://example.test/ws?appWindow=1&bounds=123,77,640,480',
        'the popup marks its connection and names its bounds',
      );
      ok('the standalone app window connects as /ws?appWindow=1&bounds=...');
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
