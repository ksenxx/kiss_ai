// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// transport.js: the server's answer ends what the PREVIOUS answer left
// for the close that was to follow it (the refusal flag, the lockout
// delay).  A close that never consumed them used to hand them to the
// next session, whose first drop was then taken for the refusal's or
// the lockout's.
//
// One way a close never consumes them: the server sends `auth_locked`
// and closes, and a wake-up (`online`) replaces the socket after it is
// CLOSED but before its close event has run.  A browser gives a test no
// hold on that moment, so it is staged here on a socket whose events
// the test fires.  The rest of this fix (a refusal after a long outage
// stays on the overlay, a wrong password is told in the password view,
// the session after a refusal reports its first drop) is tested in
// Chromium over a real WebSocket:
// src/kiss/tests/webapp/test_transport_refusal_live.py.

'use strict';

const assert = require('assert');
const {
  newAuthDom,
  bootShim,
  installFakeWebSocket,
  installFakeTimers,
} = require('./transport_page_helpers');

function main() {
  const {window} = newAuthDom();
  const sockets = [];
  installFakeWebSocket(window, sockets, {halfOpen: true});
  installFakeTimers(window, {intervals: [], clock: {now: 1000000}});
  bootShim(window);
  // The daemonStatus messages the shim dispatches to the app.
  const statuses = [];
  window.addEventListener('message', ev => {
    if (ev.data && ev.data.type === 'daemonStatus') statuses.push(ev.data);
  });

  // auth_locked, then a wake-up listener replaces the socket before
  // its onclose runs.  The new socket is admitted: its drop is an
  // ordinary reconnect, not the lockout's.
  sockets[0].fireOpen();
  sockets[0].fireMessage({type: 'auth_locked', retry_after: 120});
  sockets[0].readyState = window.WebSocket.CLOSED;
  window.dispatchEvent(new window.Event('online'));
  assert.strictEqual(sockets.length, 2, 'the wake-up opened a new socket');
  sockets[1].fireOpen();
  sockets[1].fireMessage({type: 'auth_ok'});
  statuses.length = 0;
  sockets[1].fireClose();
  assert.deepStrictEqual(
    statuses.map(s => [s.connected, s.reconnecting]),
    [[false, true]],
    'the drop is a reconnect, not a lockout',
  );
  console.log('conc1018_l1_transport_error_tick: ok');
}

main();
