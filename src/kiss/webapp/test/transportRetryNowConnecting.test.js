// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// transport.js: the overlay's "Retry now" button must not throw away a
// reconnect attempt whose WebSocket handshake is still in flight.  The
// button is on screen after 8 s of outage, exactly when handshakes are
// slow, and connect() closes the current socket before opening a new
// one; a second click on a slow link used to restart the handshake
// every time, so none could ever finish.  The wake-up path
// (visibilitychange / online) already leaves a CONNECTING socket alone;
// the button now takes the same path.

'use strict';

const assert = require('assert');
const {
  installFakeWebSocket,
  installFakeTimers,
  pendingTimers,
  fireTimer,
  openNextSocket,
  runTicks,
  retryButton,
  newAuthDom,
  bootShim,
} = require('./transport_page_helpers');

// A page with fake timers, fake intervals and a fake clock, so the
// outage can be aged past the escalation threshold without waiting.
// Every socket stays CONNECTING until the test opens or closes it.
function page() {
  const {window} = newAuthDom();
  const sockets = [];
  const intervals = [];
  const clock = {now: 1000000};
  installFakeWebSocket(window, sockets, {connecting: true});
  const timers = installFakeTimers(window, {intervals, clock});
  bootShim(window);
  return {window, sockets, timers, intervals, clock};
}

function main() {
  const {window, sockets, timers, intervals, clock} = page();
  // The first socket opened and the session was authenticated, then
  // the server went away: an outage with a reconnect timer pending.
  sockets[0].fireOpen();
  sockets[0].fireMessage({type: 'auth_ok'});
  sockets[0].fireClose();
  const pending = pendingTimers(timers).filter(t => t.ms >= 500);
  assert.strictEqual(pending.length, 1, 'one reconnect timer is pending');
  clock.now += 9000;
  runTicks(intervals);
  const button = retryButton(window);
  assert.ok(button, 'Retry now shown after 8 s of outage');

  // First click: the backoff is dropped and a handshake starts.
  button.click();
  assert.ok(pending[0].cleared, 'the pending reconnect timer is cancelled');
  assert.strictEqual(sockets.length, 2, 'one socket opened by the click');
  const inFlight = sockets[1];
  assert.strictEqual(inFlight.readyState, window.WebSocket.CONNECTING);

  // Second click while that handshake is still running: nothing new.
  retryButton(window).click();
  retryButton(window).click();
  assert.strictEqual(
    sockets.length,
    2,
    'no socket is opened while the handshake is in flight',
  );
  assert.strictEqual(
    inFlight.closed,
    false,
    'the in-flight handshake is not thrown away',
  );

  // The handshake completes on the socket the first click opened.
  inFlight.fireOpen();
  inFlight.fireMessage({type: 'auth_ok'});
  assert.strictEqual(retryButton(window), null, 'auth_ok clears the button');

  // The button still works once the socket is closed again.
  inFlight.fireClose();
  clock.now += 9000;
  runTicks(intervals);
  retryButton(window).click();
  assert.strictEqual(sockets.length, 3, 'a closed socket is retried');
  assert.strictEqual(sockets[2].readyState, window.WebSocket.CONNECTING);
}

// A WebSocket upgrade that stalls fires no `open` and no `close`, and
// the wake-up listeners and "Retry now" leave a CONNECTING socket
// alone: nothing ever retried it.  The stale check runs from the
// socket's creation, so 45 s without an `open` drop it and the regular
// backoff reconnects; a handshake younger than that is still kept.
function stalledUpgrade() {
  const {window, sockets, timers, clock} = page();
  const staleCheck = () => {
    const pending = pendingTimers(timers);
    assert.deepStrictEqual(
      pending.map(t => t.ms),
      [15000],
      'only the stale check is pending',
    );
    return pending[0];
  };
  clock.now += 30000;
  window.dispatchEvent(new window.Event('online'));
  fireTimer(staleCheck());
  assert.strictEqual(sockets.length, 1, 'a wake-up starts no second socket');
  assert.strictEqual(sockets[0].closed, false, 'a young handshake is kept');

  clock.now += 15000;
  fireTimer(staleCheck());
  assert.strictEqual(sockets[0].closed, true, 'the stalled upgrade is dropped');
  const next = openNextSocket(sockets, timers, 0);

  // An `open` in time is a sign of life: the 45 s count from it.
  clock.now += 44000;
  next.fireOpen();
  clock.now += 44000;
  fireTimer(staleCheck());
  assert.strictEqual(next.closed, false, 'an opened socket is kept');
  assert.strictEqual(sockets.length, 2);
}

main();
stalledUpgrade();
console.log('transportRetryNowConnecting: ok');
