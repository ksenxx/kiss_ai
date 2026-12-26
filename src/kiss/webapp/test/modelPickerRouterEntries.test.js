// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// The daemon lists SEAs registered as models (`autorouter`, `bestrouter`)
// in the model picker under the `Router` vendor. They are not models, so
// each row carries a `cost_label` string instead of per-1M prices, and the
// picker shows that label where every other row shows "$in / $out".
// Picking one posts a plain `selectModel` like any other row.
//
// Driven through the real page: media/chat.html plus media/main.js in
// jsdom, fed the `models` event the daemon emits.

'use strict';

const assert = require('assert');
const {makePage: makeChatPage, send, stubRaf} = require('./simplify2_harness');

const REAL_MODEL = 'claude-opus-5';
// Priced below half a cent per million tokens, as the catalogue's
// openrouter/celeris/celeris-1.1-decision ($0.004 input) is.
const SUB_CENT_MODEL = 'openrouter/celeris/celeris-1.1-decision';
const LABEL = 'routes by its own protocol';

const MODEL_LIST = [
  {
    name: 'autorouter',
    inp: 0,
    out: 0,
    uses: 0,
    vendor: 'Router',
    cost_label: LABEL,
  },
  {
    name: 'bestrouter',
    inp: 0,
    out: 0,
    uses: 0,
    vendor: 'Router',
    cost_label: LABEL,
  },
  {name: REAL_MODEL, inp: 5, out: 25, uses: 3, vendor: 'anthropic'},
  {name: SUB_CENT_MODEL, inp: 0.004, out: 0, uses: 0, vendor: 'openrouter'},
];

function makePage() {
  return makeChatPage({modelName: REAL_MODEL, beforeScripts: stubRaf});
}

/** Open the picker and return its rows as {name, cost, el}. */
function openPicker(win) {
  win.document
    .getElementById('model-btn')
    .dispatchEvent(new win.MouseEvent('click', {bubbles: true}));
  return Array.from(
    win.document.querySelectorAll('#model-list .model-item'),
  ).map(el => ({
    name: el
      .querySelector('.model-item-name')
      .textContent.replace(/\u200e/g, ''),
    cost: el.querySelector('.model-cost').textContent,
    el,
  }));
}

const {test, report} = require('./ui_antipattern_harness').makeRunner();

test('the router rows show their cost_label in their own vendor group, priced rows show prices', () => {
  const {win} = makePage();
  send(win, {type: 'models', models: MODEL_LIST, selected: REAL_MODEL});

  const rows = openPicker(win);
  for (const name of ['autorouter', 'bestrouter']) {
    const router = rows.find(r => r.name === name);
    assert.ok(router, `the picker must list ${name}`);
    assert.strictEqual(router.cost, LABEL);
  }
  const real = rows.find(r => r.name === REAL_MODEL);
  assert.ok(real, 'the picker must list the real model');
  assert.strictEqual(real.cost, '$5.00 / $25.00');
  // A price that two decimals would round to $0.00 must not read as free.
  const subCent = rows.find(r => r.name === SUB_CENT_MODEL);
  assert.ok(subCent, 'the picker must list the sub-cent model');
  assert.strictEqual(subCent.cost, '$0.0040 / $0.00');
  const groups = Array.from(
    win.document.querySelectorAll('#model-list .model-group-hdr'),
  ).map(el => el.textContent);
  assert.ok(
    groups.indexOf('Router') >= 0,
    `expected a Router group; got ${JSON.stringify(groups)}`,
  );
  win.close();
});

test('picking autorouter posts selectModel like any other row', () => {
  const {win, posted} = makePage();
  send(win, {type: 'models', models: MODEL_LIST, selected: REAL_MODEL});

  const rows = openPicker(win);
  rows
    .find(r => r.name === 'autorouter')
    .el.dispatchEvent(new win.MouseEvent('click', {bubbles: true}));

  const picks = posted.filter(m => m && m.type === 'selectModel');
  assert.ok(picks.length > 0, 'no selectModel message was posted');
  assert.strictEqual(picks[picks.length - 1].model, 'autorouter');
  assert.strictEqual(
    win.document
      .getElementById('model-name')
      .textContent.replace(/\u200e/g, ''),
    'autorouter',
  );
  win.close();
});

report('modelPickerRouterEntries');
