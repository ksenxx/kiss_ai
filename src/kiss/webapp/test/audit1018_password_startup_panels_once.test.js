// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
'use strict';

// Review 2026-10-18: on the real transport (media/transport.js) a
// password-protected daemon announces `daemonStatus connected` twice
// per connection, on `auth_required` (to reveal the page) and on
// `auth_ok`.  main.js requested every subpanel on each announcement, so
// a password-required startup sent two of each.  The subpanels are now
// asked once per connection; a reconnect still asks again.

const assert = require('assert');
const {sleep} = require('./simplify2_harness');
const {
  AUTH_MODAL,
  newDom,
  loadPageScripts,
  readShimJs,
  installFakeWebSocket,
  waitForSocket,
  unlock,
} = require('./transport_page_helpers');

// How many frames of each subpanel command one connection carries:
// one each, and one getPackages for the extensions and one for the
// plugins of the Skills · Extensions · Plugins subpanel.
const ONCE = {
  getCronJobs: 1,
  getMachines: 1,
  getAppsStatus: 1,
  getSkills: 1,
  getPackages: 2,
  getSpendReport: 1,
  getRecommendations: 1,
};

/** How many frames of each subpanel command *socket* carried. */
function panelCounts(socket) {
  const frames = socket.sent.map(s => JSON.parse(s));
  const counts = {};
  for (const type of Object.keys(ONCE))
    counts[type] = frames.filter(m => m.type === type).length;
  return counts;
}

async function main() {
  const win = newDom({placeholders: {AUTH_MODAL}});
  const sockets = [];
  installFakeWebSocket(win, sockets);
  win.eval(readShimJs());
  loadPageScripts(win);
  await waitForSocket(sockets, 1);
  const first = sockets[0];
  first.onopen();
  // The shim's auth frames and main.js's daemonStatus dispatch are
  // synchronous apart from the password modal's setTimeout(…, 0) focus:
  // one macrotask turn is the exact wait.
  first.onmessage({data: JSON.stringify({type: 'auth_required'})});
  await sleep(0);
  const modal = win.document.getElementById('auth-modal');
  assert.strictEqual(modal.style.display, 'flex', 'the password view opens');
  await unlock(win.document, 'test-password');
  const auths = first.sent
    .map(s => JSON.parse(s))
    .filter(m => m.type === 'auth');
  assert.strictEqual(
    auths[auths.length - 1].password,
    'test-password',
    'the typed password goes out as the auth frame',
  );
  first.onmessage({data: JSON.stringify({type: 'auth_ok'})});
  await sleep(0);
  assert.deepStrictEqual(
    panelCounts(first),
    ONCE,
    'REGRESSION: a password-required startup asked for the subpanels twice',
  );

  // The server confirms the batch flushed on `auth_ok` (otherwise the
  // transport re-sends it on the next socket, at-least-once).  Then the
  // socket drops; the reconnect re-authenticates and asks once more.
  first.onmessage({data: JSON.stringify({type: 'pong'})});
  first.close();
  await waitForSocket(sockets, 2);
  const second = sockets[1];
  second.onopen();
  second.onmessage({data: JSON.stringify({type: 'auth_ok'})});
  await sleep(0);
  assert.deepStrictEqual(panelCounts(second), ONCE, 'the reconnect asks once');
  win.close();
  console.log('  ok - a password-required startup asks for each subpanel once');
}

// The shim's reconnect and stale-check timers outlive the window: exit
// explicitly, like the other real-transport suites.
main().then(
  () => process.exit(0),
  error => {
    console.error(error);
    process.exit(1);
  },
);
