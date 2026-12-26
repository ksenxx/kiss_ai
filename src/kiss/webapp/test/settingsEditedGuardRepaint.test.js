// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// End-to-end (JSDOM) tests for the OTHER half of the
// ``settingsEditedFields`` guard.
//
// ``settingsPanelStaleConfig.test.js`` proves the guard does its job:
// a field the user is editing is not painted over by a ``configData``
// that lands mid-edit.  A guard like that has a natural failure mode in
// the opposite direction -- marks that outlive the edit and then
// suppress a value the server legitimately changed, leaving the panel
// showing a number the daemon no longer holds and re-saving it on
// close.
//
// The marks are dropped in three places: ``closeSettingsPanel``,
// ``loadSettingsSheet`` (on open, and when the open sheet follows the
// chat header to another machine) and ``onSettingsLeft`` (the user
// turned to the rest of the page with the panel open, which saves the
// edits made so far).
//
// These tests pin the release on close and on a leave rather than the
// guard; the one in ``loadSettingsSheet`` is pinned by
// machineScopedPicker.test.js.

'use strict';

const assert = require('assert');
const {makePage, send, lastMsg} = require('./simplify2_harness');
const {openSettings, closeSettings, typeInto} = require('./settings_helpers');

function valueOf(win, id) {
  return win.document.getElementById(id).value;
}

const STORED = {
  max_budget: 100,
  custom_endpoint: 'https://one.example/v1',
  custom_api_key: '',
  custom_headers: 'X-One: 1',
  remote_password: 'pw-one',
};

// A push that arrives with the panel shut belongs to nobody's edit, so
// it must land -- otherwise the next time the panel opens it shows a
// value the daemon has not held for minutes.
function testServerChangeWhilePanelClosedRepaints() {
  const {win} = makePage();
  openSettings(win);
  send(win, {type: 'configData', config: STORED, apiKeys: {}});
  typeInto(win, 'cfg-custom-headers', 'X-Mine: 2');
  closeSettings(win);

  // Another browser window saves the same setting and the daemon
  // pushes the new configData.
  send(win, {
    type: 'configData',
    config: {...STORED, custom_headers: 'X-Other: 9'},
    apiKeys: {},
  });
  assert.strictEqual(
    valueOf(win, 'cfg-custom-headers'),
    'X-Other: 9',
    'a field edited in a FINISHED session must accept the next server ' +
      'value: closeSettingsPanel() drops the edited marks, so nothing ' +
      'may still be suppressing the repaint',
  );
  win.close();
  console.log('  ok - a server change with the panel closed repaints');
}

// Reopening asks for the config again; that reply must win even though
// the user never touched the field in the NEW session.
function testReopenedPanelShowsTheServerValueNotTheOldEdit() {
  const {win, posted} = makePage();
  openSettings(win);
  send(win, {type: 'configData', config: STORED, apiKeys: {}});
  typeInto(win, 'cfg-custom-endpoint', 'https://mine.example/v1');
  closeSettings(win);

  // Only what the reopening posts counts: the first opening asked too.
  const reopened = posted.length;
  openSettings(win);
  assert.ok(
    lastMsg(posted.slice(reopened), 'getConfig'),
    'reopening the panel must re-request the config',
  );
  // The daemon rejected/normalised the edit and reports something else.
  send(win, {
    type: 'configData',
    config: {...STORED, custom_endpoint: 'https://server.example/v1'},
    apiKeys: {},
  });
  assert.strictEqual(
    valueOf(win, 'cfg-custom-endpoint'),
    'https://server.example/v1',
    'a reopened panel must show what the daemon actually holds, not the ' +
      'value this window typed in the previous session',
  );

  // ...and closing it must not resurrect the stale edit: nothing was
  // touched in this session, so nothing is sent (the daemon keeps what
  // it holds).
  const before = posted.length;
  closeSettings(win);
  const save = posted
    .slice(before)
    .filter(m => m && m.type === 'saveConfig')
    .pop();
  assert.strictEqual(
    save,
    undefined,
    'closing an untouched reopened panel must not save the previous ' +
      "session's edit",
  );
  win.close();
  console.log('  ok - a reopened panel shows the server value and saves nothing');
}

// The run toggles are seeded by configData for every session, so a mark
// stuck on one of them would silently run tasks with the wrong flags.
function testToggleMarksAreReleasedBetweenSessions() {
  const {win} = makePage();
  const doc = win.document;
  openSettings(win);
  send(win, {type: 'configData', config: STORED, apiKeys: {}});

  const wt = doc.getElementById('cfg-use-web-tools');
  wt.checked = false;
  wt.dispatchEvent(new win.Event('change', {bubbles: true}));
  closeSettings(win);

  // The daemon reports web tools back ON (another window re-enabled it).
  send(win, {
    type: 'configData',
    config: {...STORED, use_web_browser: true},
    apiKeys: {},
  });
  assert.strictEqual(
    wt.checked,
    true,
    'a toggle edited in a finished session must accept the next server ' +
      'value; a stuck mark would run every later task with the wrong flag',
  );
  win.close();
  console.log('  ok - toggle marks are released between sessions');
}

/** Press the pointer on `el` (the page listens for pointerdown). */
function press(win, el) {
  el.dispatchEvent(new win.MouseEvent('pointerdown', {bubbles: true}));
}

// The settings cover nothing, so the user can turn to the rest of the
// page with the panel open.  What was edited until then is saved at
// that moment (the press on the backdrop that closed the sheet used to
// save it): a task sent with the panel still open must not run with
// settings the panel no longer shows.
function testEditsAreSavedWhenTheUserTurnsToThePage() {
  const {win, posted} = makePage();
  const doc = win.document;
  const saves = () => posted.filter(m => m && m.type === 'saveConfig');
  const panel = doc.getElementById('settings-panel');
  openSettings(win);
  send(win, {type: 'configData', config: STORED, apiKeys: {}});
  typeInto(win, 'cfg-custom-headers', 'X-Mine: 2');

  press(win, doc.getElementById('cfg-max-budget'));
  doc.getElementById('cfg-max-budget').focus();
  assert.strictEqual(saves().length, 0, 'inside the panel is no leave');

  press(win, doc.getElementById('output'));
  assert.strictEqual(saves().length, 1, 'a press on the page saves the edit');
  assert.strictEqual(JSON.stringify(saves()[0].config), '{"custom_headers":"X-Mine: 2"}');
  assert.ok(panel.classList.contains('open'), 'and the panel stays open');
  // The box's blur after the press fires `change`: no new edit.
  doc.getElementById('cfg-custom-headers').dispatchEvent(
    new win.Event('change', {bubbles: true}));

  // The marks went with the save: a second press sends nothing more,
  // and the daemon's next value repaints the field.
  press(win, doc.getElementById('output'));
  assert.strictEqual(saves().length, 1, 'saved once');
  send(win, {
    type: 'configData',
    config: {...STORED, custom_headers: 'X-Other: 9'},
    apiKeys: {},
  });
  assert.strictEqual(valueOf(win, 'cfg-custom-headers'), 'X-Other: 9');

  // The keyboard leaving the panel saves too, and the close has
  // nothing left to save.
  typeInto(win, 'cfg-max-budget', '7');
  doc.getElementById('task-input').focus();
  assert.strictEqual(saves().length, 2, 'the focus moving out saves');
  assert.strictEqual(JSON.stringify(saves()[1].config), '{"max_budget":7}');
  closeSettings(win);
  assert.strictEqual(saves().length, 2, 'the close saves nothing twice');

  // With the panel closed a press saves nothing.
  press(win, doc.getElementById('output'));
  assert.strictEqual(saves().length, 2);
  win.close();
  console.log('  ok - edits are saved when the user turns to the page');
}

// The boxes of an open custom-model edit hold that model's endpoint,
// key and headers, not the settings': a leave saves what else was
// edited (a task sent meanwhile must run on the budget the panel
// shows), and those three wait until the edit ends.
function testALeaveDuringACustomModelEditSavesTheOtherFields() {
  const {win, posted} = makePage();
  const doc = win.document;
  const saves = () => posted.filter(m => m && m.type === 'saveConfig');
  openSettings(win);
  send(win, {type: 'configData', config: STORED, apiKeys: {}});
  send(win, {
    type: 'myModelsData',
    models: [
      {name: 'mine', endpoint: 'https://m.example/v1', apiKey: 'k', headers: ''},
    ],
  });
  // A header typed before the edit is a setting; the edit then loads
  // the three boxes with the model's values, and the user types a draft.
  typeInto(win, 'cfg-custom-headers', 'X-Mine: 2');
  typeInto(win, 'cfg-max-budget', '7');
  doc.querySelector('.custom-model-edit-btn').click();
  typeInto(win, 'cfg-custom-endpoint', 'https://draft.example/v1');
  press(win, doc.getElementById('output'));
  assert.strictEqual(saves().length, 1, 'the budget does not wait for the edit');
  assert.strictEqual(JSON.stringify(saves()[0].config), '{"max_budget":7}');
  press(win, doc.getElementById('output'));
  assert.strictEqual(saves().length, 1, 'and is saved once');

  // Cancelled, the boxes hold the settings again: the next leave saves
  // the header typed before the edit, and not the draft.
  doc.getElementById('custom-model-cancel-btn').click();
  press(win, doc.getElementById('output'));
  assert.strictEqual(saves().length, 2);
  assert.strictEqual(
    JSON.stringify(saves()[1].config),
    '{"custom_headers":"X-Mine: 2"}',
  );
  win.close();
  console.log('  ok - a leave during a custom-model edit saves the other fields');
}

function main() {
  testEditsAreSavedWhenTheUserTurnsToThePage();
  testALeaveDuringACustomModelEditSavesTheOtherFields();
  testServerChangeWhilePanelClosedRepaints();
  testReopenedPanelShowsTheServerValueNotTheOldEdit();
  testToggleMarksAreReleasedBetweenSessions();
  console.log('settingsEditedGuardRepaint.test.js: all tests passed');
}

main();
