// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

'use strict';

// This daemon answers a settings save with its model list, like a
// getModels (new keys or endpoints change the list).  The reply's
// `selected` is the daemon's default model, which a model picked for a
// chat is not: whether the user picks before or after the save, the
// pick stands and the chats without one follow the default the reply
// names (main.js noteMachineModels).  A registered machine's save
// brings back no model list; the picker asks that machine anew.

const assert = require('assert');
const {
  makePage,
  send,
  stubRaf,
  pickMachine,
  click,
  byId,
  ofType,
} = require('./simplify2_harness');
const {
  MACHINES,
  openSettings,
  closeSettings,
  typeInto,
} = require('./settings_helpers');
const {test, report} = require('./ui_antipattern_harness').makeRunner();

const MODELS = [
  {name: 'model-a', inp: 1, out: 2, uses: 0, vendor: 'anthropic'},
  {name: 'model-b', inp: 3, out: 4, uses: 0, vendor: 'openai'},
  {name: 'model-c', inp: 5, out: 6, uses: 0, vendor: 'google'},
];

/** A connected page with this daemon's model list (default model-a). */
function pickerPage() {
  const page = makePage({modelName: 'model-a', beforeScripts: stubRaf});
  send(page.win, {type: 'daemonStatus', connected: true});
  send(page.win, {
    type: 'configData',
    config: {},
    apiKeys: {},
    machine: 'laptop',
  });
  send(page.win, {type: 'machines', machines: MACHINES, checkedAt: 1});
  send(page.win, {type: 'models', models: MODELS, selected: 'model-a'});
  return page;
}

/** The model the picker's pill shows. */
function label(win) {
  return byId(win, 'model-name').textContent.replace(/\u200e/g, '');
}

/** Open the picker and click *model*. */
function pick(win, model) {
  click(win, byId(win, 'model-btn'));
  const item = Array.from(
    win.document.querySelectorAll('#model-list .model-item'),
  ).find(
    el =>
      el
        .querySelector('.model-item-name')
        .textContent.replace(/\u200e/g, '') === model,
  );
  assert.ok(item, 'the picker offers ' + model);
  click(win, item);
}

/**
 * Open the settings sheet, change the budget and close the sheet, as
 * the user does; *config* is the sheet's configData reply.
 *
 * @returns {object} The one saveConfig the close posted.
 */
function saveSettings(win, posted, config) {
  openSettings(win);
  send(win, {apiKeys: {}, ...config});
  typeInto(win, 'cfg-max-budget', '7');
  const from = posted.length;
  closeSettings(win);
  const saves = ofType(posted.slice(from), 'saveConfig');
  assert.strictEqual(saves.length, 1, 'closing the edited sheet saves once');
  assert.strictEqual(saves[0].config.max_budget, 7);
  return saves[0];
}

const LOCAL_CONFIG = {type: 'configData', config: {max_budget: 3}};

/** This daemon's reply to a save: its model list and its default model. */
function answerSave(win, selected) {
  send(win, {type: 'models', models: MODELS, selected});
}

test("a pick made before the save's model list arrives stands", () => {
  const {win, posted} = pickerPage();
  saveSettings(win, posted, LOCAL_CONFIG);
  pick(win, 'model-b');
  assert.strictEqual(label(win), 'model-b');
  answerSave(win, 'model-a');
  assert.strictEqual(
    label(win),
    'model-b',
    "the save's reply names the default, not the chat's model",
  );
  byId(win, 'task-input').value = 'go';
  click(win, byId(win, 'send-btn'));
  const submits = ofType(posted, 'submit');
  assert.strictEqual(submits[submits.length - 1].model, 'model-b');
  win.close();
});

test('the model list of a save made after the pick moves the chats without a pick only', () => {
  const {win, posted} = pickerPage();
  const picked = win._testApi.getActiveTabId();
  win._testApi.createNewTab();
  const follower = win._testApi.getActiveTabId();
  assert.strictEqual(label(win), 'model-a');
  win._testApi.switchToTab(picked);
  pick(win, 'model-b');
  saveSettings(win, posted, LOCAL_CONFIG);
  // Another surface made model-c the default since the pick.
  answerSave(win, 'model-c');
  assert.strictEqual(label(win), 'model-b', 'the pick stands');
  win._testApi.switchToTab(follower);
  assert.strictEqual(label(win), 'model-c', 'the default is followed');
  win.close();
});

test("a registered machine's save asks for its list", () => {
  const {win, posted} = pickerPage();
  pickMachine(win, 'gpu-box');
  const from = posted.length;
  const save = saveSettings(win, posted, {
    type: 'configData',
    forwarded: true,
    machine: 'gpu-box',
    config: {max_budget: 42},
  });
  assert.strictEqual(save.machine, 'gpu-box');
  const asks = ofType(posted.slice(from), 'getModels').filter(
    m => m.machine === 'gpu-box',
  );
  assert.ok(asks.length >= 1, 'the picker asks gpu-box for its list again');
  win.close();
});

report('settingsSaveModelsGeneration_wave2');
