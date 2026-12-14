/**
 * JSDOM test for the settings sheet's "Access my machine from the
 * Internet" subpanel (settingsTunnel.test.js): where it sits among the
 * subpanels, how its header folds it, the order of what it holds, the
 * remote password and the URL block.
 */

'use strict';

const assert = require('assert');
const {send, click, byId} = require('./simplify2_harness');
const {openSettings, closeSettings, typeInto} = require('./settings_helpers');
const {last, newPage} = require('./settingsTunnel_helpers');

const FOLLOWING = 4; // Node.DOCUMENT_POSITION_FOLLOWING

function testSubpanelHoldsThePasswordAndTheUrls() {
  const {win, posted} = newPage();
  openSettings(win);
  const toggle = byId(win, 'internet-access-toggle');
  const body = byId(win, 'internet-access-body');
  assert.strictEqual(toggle.textContent.trim(), 'Access my machine from the Internet');
  assert.strictEqual(toggle.getAttribute('aria-controls'), 'internet-access-body');
  // It sits with the other subpanels, under the form's fields and
  // buttons, right before Voice and Speech.
  assert.ok(
    byId(win, 'cfg-update-models-btn').compareDocumentPosition(toggle) & FOLLOWING,
    "the subpanel follows the form's fields and buttons",
  );
  assert.strictEqual(
    toggle.parentElement.nextElementSibling,
    byId(win, 'voice-speech-toggle').parentElement,
    'Voice and Speech is the subpanel right after it',
  );

  // Collapsed on every open; its header folds and unfolds it.
  const folded = () => [body.hidden, toggle.getAttribute('aria-expanded'),
    toggle.classList.contains('expanded')];
  assert.deepStrictEqual(folded(), [true, 'false', false]);
  click(win, toggle);
  assert.deepStrictEqual(folded(), [false, 'true', true]);
  click(win, toggle);
  assert.deepStrictEqual(folded(), [true, 'false', false]);
  click(win, toggle);
  closeSettings(win);
  openSettings(win);
  assert.deepStrictEqual(folded(), [true, 'false', false], 'a reopened sheet starts collapsed');

  // The sign-in note, the account, mode + note, the fields of a mode
  // (the server's end with the button for the boxes above it), the
  // sign-in buttons, the URLs, then the password: in that order.
  const ids = ['tunnel-sign-in-note', 'tunnel-account-row', 'cfg-tunnel-mode',
    'tunnel-mode-note', 'tunnel-token-fields', 'tunnel-server-fields', 'cfg-tunnel-name',
    'tunnel-server-apply', 'tunnel-login-row', 'tunnel-login-status', 'remote-url',
    'tunnel-machine-url', 'cfg-remote-password', 'cfg-remote-password-note'];
  ids.forEach((id, i) => {
    assert.ok(body.contains(byId(win, id)), id + ' is in the subpanel');
    if (i > 0) {
      assert.ok(
        byId(win, ids[i - 1]).compareDocumentPosition(byId(win, id)) & FOLLOWING,
        id + ' follows ' + ids[i - 1],
      );
    }
  });

  // The moved password box loads, reveals and saves as before.
  send(win, {type: 'configData', config: {remote_password: 'pw-1'}});
  assert.strictEqual(byId(win, 'cfg-remote-password').value, 'pw-1');
  assert.ok(body.contains(byId(win, 'cfg-remote-password-toggle')));
  // Its note says what a change ends: the devices that got in with
  // the password.
  assert.strictEqual(
    byId(win, 'cfg-remote-password-note').textContent,
    'Changing it signs out every device that got in with it.',
  );
  typeInto(win, 'cfg-remote-password', 'pw-2');
  closeSettings(win);
  assert.deepStrictEqual(last(posted, 'saveConfig').config, {remote_password: 'pw-2'});

  // The moved URL block follows the daemon's remote_url events: the
  // URL of the mode switched to replaces the one before.
  const urls = () => Array.from(body.querySelectorAll('#remote-url .remote-url-link'), a => a.href);
  send(win, {type: 'remote_url', url: 'https://abc.trycloudflare.com',
    loopbackUrl: 'https://127.0.0.1:8787'});
  assert.deepStrictEqual(urls(), ['https://abc.trycloudflare.com/', 'https://127.0.0.1:8787/']);
  send(win, {type: 'remote_url', url: 'https://laptop.tunnel.example.com',
    loopbackUrl: 'https://127.0.0.1:8787'});
  assert.deepStrictEqual(urls(), ['https://laptop.tunnel.example.com/', 'https://127.0.0.1:8787/']);
  win.close();
  console.log('  ok - the subpanel: title, toggle, the password box and the URL block');
}

testSubpanelHoldsThePasswordAndTheUrls();
console.log('settingsTunnelSubpanel: all tests passed');
