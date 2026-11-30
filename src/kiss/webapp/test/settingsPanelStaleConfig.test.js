// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// End-to-end (JSDOM) tests for the Settings panel vs. an incoming
// ``configData``.
//
// openSettingsPanel() makes the form editable immediately and only THEN
// asks for the config, and ``configData`` is not a one-shot reply: the
// daemon pushes a fresh copy after every save and the page
// re-requests the config on every daemon reconnect, so an unsolicited
// copy can land at any moment -- including one triggered by ANOTHER
// window saving its own settings.
//
// populateConfigForm() used to repaint every field unconditionally, so
//   A) a key pasted before the reply arrived was silently replaced by
//      the stored value, and the stale value was then saved on close;
//   B) closing the panel before the reply arrived dropped the edit
//      entirely, because the form did not count as populated yet.
//
// Every other async reply in main.js is checked against what the user is
// doing (files vs. the typed prefix, ghost/completions vs. the input
// value, history vs. its generation). This makes the config form
// consistent with them.

'use strict';

const assert = require('assert');
const {makePage, send, lastMsg} = require('./simplify2_harness');
const {openSettings, closeSettings, typeInto} = require('./settings_helpers');

const STORED = {
  max_budget: 100,
  remote_password: 'pw-from-install',
  custom_endpoint: 'https://old.example/v1',
  custom_api_key: 'old-custom',
  custom_headers: 'X-Old: 1',
};

function testLateConfigDataDoesNotClobberTypedKey() {
  const {win, posted} = makePage();
  openSettings(win);
  assert.ok(
    lastMsg(posted, 'getConfig'),
    'opening the settings panel must request the config',
  );

  // The user pastes a key before the reply comes back.
  typeInto(win, 'cfg-key-ANTHROPIC_API_KEY', 'sk-user-typed');
  typeInto(win, 'cfg-custom-endpoint', 'https://new.example/v1');

  send(win, {
    type: 'configData',
    config: STORED,
    apiKeys: {ANTHROPIC_API_KEY: 'sk-old', OPENAI_API_KEY: 'sk-openai'},
  });

  assert.strictEqual(
    win.document.getElementById('cfg-key-ANTHROPIC_API_KEY').value,
    'sk-user-typed',
    'a configData arriving after the user typed must not paint over the ' +
      'field being edited',
  );
  assert.strictEqual(
    win.document.getElementById('cfg-custom-endpoint').value,
    'https://new.example/v1',
    'the same holds for every field the user touched',
  );
  // Untouched fields must still be filled in from the reply.
  assert.strictEqual(
    win.document.getElementById('cfg-key-OPENAI_API_KEY').value,
    'sk-openai',
    'untouched fields must still be populated from configData',
  );
  assert.strictEqual(
    win.document.getElementById('cfg-custom-headers').value,
    'X-Old: 1',
    'untouched fields must still be populated from configData',
  );
  // The remote password: configData carries it and the box holds it,
  // editable, masked until its eye toggle reveals it.
  const pw = win.document.getElementById('cfg-remote-password');
  assert.strictEqual(pw.readOnly, false, 'the remote password box is editable');
  assert.strictEqual(pw.type, 'password', 'the remote password is masked');
  assert.strictEqual(
    pw.value,
    'pw-from-install',
    'the remote password box must show the password configData carries',
  );

  closeSettings(win);
  const save = lastMsg(posted, 'saveConfig');
  assert.ok(save, 'closing the panel must save the form');
  assert.strictEqual(
    save.apiKeys.ANTHROPIC_API_KEY,
    'sk-user-typed',
    'the saved key must be the one the user typed',
  );
  assert.strictEqual(
    save.config.custom_endpoint,
    'https://new.example/v1',
    'the saved endpoint must be the one the user typed',
  );
  // The daemon merges the payload: an untouched field is left out, so
  // its loaded value cannot paint over what another window saved
  // while this sheet was open.
  assert.ok(
    !('custom_headers' in save.config),
    'untouched fields must not be re-sent with their loaded values',
  );
  assert.ok(
    !('remote_password' in save.config),
    'the untouched remote password is not re-sent',
  );
  assert.ok(
    !('OPENAI_API_KEY' in save.apiKeys),
    'an untouched key is not re-sent',
  );
  win.close();
  console.log('  ok - a late configData does not clobber a typed field');
}

function testClosingBeforeTheReplyStillSavesTheEdit() {
  const {win, posted} = makePage();
  openSettings(win);
  typeInto(win, 'cfg-custom-headers', 'X-New: 1');
  // No configData ever arrives (slow link) -- the user closes the panel.
  closeSettings(win);

  const save = lastMsg(posted, 'saveConfig');
  assert.ok(
    save,
    'an edit made before the config reply arrived must still be saved, ' +
      'not silently dropped',
  );
  assert.strictEqual(
    save.config.custom_headers,
    'X-New: 1',
    'the typed headers must be what is saved',
  );
  // Only the touched field may be sent: the rest of the form is still
  // blank, and the daemon merges what it receives, so sending blanks
  // would wipe the stored settings.
  assert.deepStrictEqual(
    Object.keys(save.config).sort(),
    ['custom_headers'],
    'a form that was never populated must send only what was touched, ' +
      `got ${JSON.stringify(save.config)}`,
  );
  win.close();
  console.log('  ok - an edit made before the reply is saved, not dropped');
}

function testUntouchedPanelStillSavesNothing() {
  const {win, posted} = makePage();
  openSettings(win);
  const before = posted.length;
  closeSettings(win);
  assert.ok(
    !posted.slice(before).some(m => m.type === 'saveConfig'),
    'closing an untouched, unpopulated panel must not save anything',
  );
  win.close();
  console.log('  ok - an untouched unpopulated panel saves nothing');
}

// The fix must key on "this field is being edited", not on suppressing
// configData: with the panel closed the reply is what seeds the run
// toggles for a fresh session.
function testClosedPanelIsStillRepainted() {
  const {win} = makePage();
  win.document.getElementById('cfg-use-web-tools').checked = true;
  win.document.getElementById('cfg-use-memory').checked = true;
  send(win, {
    type: 'configData',
    config: {...STORED, use_web_browser: false, use_memory: false},
    apiKeys: {ANTHROPIC_API_KEY: 'sk-seeded'},
  });
  assert.strictEqual(
    win.document.getElementById('cfg-use-web-tools').checked,
    false,
    'with the panel closed configData must still seed the run toggles',
  );
  assert.strictEqual(
    win.document.getElementById('cfg-use-memory').checked,
    false,
    'with the panel closed configData must still seed the run toggles',
  );
  assert.strictEqual(
    win.document.getElementById('cfg-key-ANTHROPIC_API_KEY').value,
    'sk-seeded',
    'with the panel closed configData must still fill the form',
  );
  win.close();
  console.log('  ok - a closed panel is still repainted by configData');
}

// The "Drive my Chrome" label names the folder to load in Chrome: the
// product's usual one, in the home directory, until a reply names the
// answering daemon's own ($KISS_HOME may be anywhere, and the sheet may
// show a registered machine's settings).  A daemon older than the field
// keeps the extension where every install had it then, inside its state
// directory: that folder is shown for it, not the one the reply before
// it named.
function testTheExtensionFolderIsTheAnsweringDaemons() {
  const {win} = makePage({
    placeholders: {
      HOME_DIR: '.kiss',
      CHROME_EXTENSION_DIR: 'kiss_chrome_extension',
    },
  });
  const shown = () =>
    win.document.getElementById('cfg-chrome-extension-dir').textContent;
  assert.strictEqual(shown(), '~/kiss_chrome_extension');
  send(win, {
    type: 'configData',
    config: {...STORED, chrome_extension_dir: '/srv/home/chrome_extension'},
    apiKeys: {},
  });
  assert.strictEqual(shown(), '/srv/home/chrome_extension');
  send(win, {type: 'configData', config: STORED, apiKeys: {}});
  assert.strictEqual(shown(), '~/.kiss/chrome_extension');
  win.close();
  console.log('  ok - the extension folder shown is the answering daemon\'s');
}

// Reopening the panel (a new editing session accepts the stored value
// again) is covered by settingsEditedGuardRepaint.test.js
// (testReopenedPanelShowsTheServerValueNotTheOldEdit).

function main() {
  testLateConfigDataDoesNotClobberTypedKey();
  testClosingBeforeTheReplyStillSavesTheEdit();
  testUntouchedPanelStillSavesNothing();
  testClosedPanelIsStillRepainted();
  testTheExtensionFolderIsTheAnsweringDaemons();
  console.log('settingsPanelStaleConfig.test.js: all tests passed');
}

main();
