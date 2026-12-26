// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
'use strict';

// Helpers shared by the settings-sheet suites (settings*.test.js,
// appearanceMenuAndMachineSettings, audit0911_api_key_inventory_parity,
// audit1017SettingsSheetRemoteMachine, config*Toggle*, ...).  They only
// touch the jsdom window and the harness's `posted` array, so a suite
// with its own page bootstrap can use them too.

const {
  click,
  byId,
  send,
  typeInto: typeIntoElement,
} = require('./simplify2_harness');

/** Click the sidebar's Settings row (asserting it is rendered). */
function openSettings(win) {
  click(win, byId(win, 'settings-row'));
}

/** Click the settings sheet's close button. */
function closeSettings(win) {
  click(win, byId(win, 'settings-panel-close'));
}

/** Set the value of the input `#id` and fire its `input` event. */
function typeInto(win, id, value) {
  typeIntoElement(win, byId(win, id), value);
}

/** The status line `#cfg-<subpanel>-status` of an agent subpanel. */
function statusLine(win, subpanel) {
  return byId(win, `cfg-${subpanel}-status`);
}

/**
 * Open Settings on a harness page `wv` ({win, posted}) and answer its
 * `getConfig` with `configData` carrying `config`.
 */
function openSettingsWith(wv, config) {
  openSettings(wv.win);
  send(wv.win, {type: 'configData', config});
}

/** Tick or untick the Settings box `#id` the way the user does. */
function setBox(win, id, checked) {
  const box = byId(win, id);
  box.checked = checked;
  box.dispatchEvent(new win.Event('change', {bubbles: true}));
}

/**
 * Another page of the browser profile stores *value* under *key*: this
 * page hears of it through the `storage` event, as in a browser, which
 * names the storage it is of.
 */
function otherPageStores(win, key, value) {
  win.localStorage.setItem(key, value);
  win.dispatchEvent(
    new win.StorageEvent('storage', {
      key,
      newValue: value,
      storageArea: win.localStorage,
    }),
  );
}

/**
 * The `machines` fixture of the remote-machine settings suites: this
 * daemon (`laptop`) and one reachable SSH machine (`gpu-box`).
 */
const MACHINES = [
  {name: 'laptop', status: 'reachable', local: true},
  {name: 'gpu-box', status: 'reachable', address: 'ssh me@gpu'},
];

module.exports = {
  openSettings,
  closeSettings,
  typeInto,
  statusLine,
  openSettingsWith,
  setBox,
  otherPageStores,
  MACHINES,
};
