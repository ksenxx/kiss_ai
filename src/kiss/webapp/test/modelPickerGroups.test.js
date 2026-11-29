// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// The groups of the model picker, top to bottom:
//
// * "Recently Used": the three models picked last, the newest pick
//   first (`last`, the date of a model's latest pick);
// * "Frequently Used": the other models ever picked, the most picked
//   first (`uses`); no model is listed twice;
// * the models never picked, under their vendors.
//
// A search hides the rows that do not match and leaves every model in
// its group.
//
// Driven through the real page: media/chat.html plus media/main.js in
// jsdom, fed the `models` event the daemon emits.

'use strict';

const assert = require('assert');
const {makePage, send, stubRaf, typeInto} = require('./simplify2_harness');

const MODELS = [
  {name: 'router-x', inp: 0, out: 0, uses: 0, last: 0, vendor: 'Router', cost_label: 'routes'},
  {name: 'a-favourite', inp: 5, out: 25, uses: 40, last: 100, vendor: 'anthropic'},
  {name: 'a-newest', inp: 5, out: 25, uses: 1, last: 500, vendor: 'anthropic'},
  {name: 'a-never', inp: 1, out: 2, uses: 0, last: 0, vendor: 'anthropic'},
  {name: 'o-second', inp: 2, out: 8, uses: 2, last: 400, vendor: 'openai'},
  {name: 'o-third', inp: 2, out: 8, uses: 7, last: 300, vendor: 'openai'},
  // Picked before the daemon kept the date of a pick.
  {name: 'o-undated', inp: 2, out: 8, uses: 9, vendor: 'openai'},
  {name: 'g-never', inp: 1, out: 4, uses: 0, last: 0, vendor: 'google'},
];

/**
 * The picker's list as it reads on screen: a group header as its text,
 * a model row as its name indented by two spaces.
 */
function listing(win) {
  return Array.from(win.document.getElementById('model-list').children, el =>
    el.classList.contains('model-group-hdr')
      ? el.textContent
      : '  ' + el.querySelector('.model-item-name').textContent.replace(/\u200e/g, ''),
  );
}

/** A page whose picker is open on *models*. */
function openPicker(models) {
  const {win} = makePage({modelName: 'a-never', beforeScripts: stubRaf});
  send(win, {type: 'models', models, selected: 'a-never'});
  win.document
    .getElementById('model-btn')
    .dispatchEvent(new win.MouseEvent('click', {bubbles: true}));
  return win;
}

/** Press the row of model *name* (the list closes), then open the picker again. */
function pickAndReopen(win, name) {
  const row = Array.from(
    win.document.querySelectorAll('#model-list .model-item'),
  ).find(
    el =>
      el.querySelector('.model-item-name').textContent.replace(/\u200e/g, '') ===
      name,
  );
  row.dispatchEvent(new win.MouseEvent('click', {bubbles: true}));
  win.document
    .getElementById('model-btn')
    .dispatchEvent(new win.MouseEvent('click', {bubbles: true}));
}

const {test, report} = require('./ui_antipattern_harness').makeRunner();

test('the three models picked last lead the list, then the other picked models by how often, then the rest by vendor', () => {
  const win = openPicker(MODELS);
  assert.deepStrictEqual(listing(win), [
    'Recently Used',
    '  a-newest',
    '  o-second',
    '  o-third',
    'Frequently Used',
    '  a-favourite',
    '  o-undated',
    'Router',
    '  router-x',
    'anthropic',
    '  a-never',
    'google',
    '  g-never',
  ]);
  win.close();
});

test('a search hides the rows that do not match and moves no model to another group', () => {
  const win = openPicker(MODELS);
  const search = win.document.getElementById('model-search');
  // a-favourite is the fourth most recent pick: it stays under
  // Frequently Used although only one recent pick matches.
  typeInto(win, search, 'A-');
  assert.deepStrictEqual(listing(win), [
    'Recently Used',
    '  a-newest',
    'Frequently Used',
    '  a-favourite',
    'anthropic',
    '  a-never',
  ]);
  typeInto(win, search, 'never');
  assert.deepStrictEqual(listing(win), ['anthropic', '  a-never', 'google', '  g-never']);
  typeInto(win, search, 'no such model');
  assert.deepStrictEqual(listing(win), []);
  win.close();
});

test('a list without pick dates (an older daemon) has no Recently Used group; a list of unpicked models has vendors only', () => {
  const undated = MODELS.map(m => Object.assign({}, m, {last: undefined}));
  let win = openPicker(undated);
  assert.deepStrictEqual(listing(win).slice(0, 6), [
    'Frequently Used',
    '  a-favourite',
    '  o-undated',
    '  o-third',
    '  o-second',
    '  a-newest',
  ]);
  win.close();

  win = openPicker(MODELS.filter(m => !m.uses));
  assert.deepStrictEqual(listing(win), [
    'Router',
    '  router-x',
    'anthropic',
    '  a-never',
    'google',
    '  g-never',
  ]);
  win.close();
});

test('a pick is counted and dated on the page at once: the model leads Recently Used when the picker opens next', () => {
  // Copies: the page keeps the entries it is sent and counts in them.
  const win = openPicker(MODELS.map(m => Object.assign({}, m)));
  pickAndReopen(win, 'g-never');
  assert.deepStrictEqual(listing(win), [
    'Recently Used',
    '  g-never',
    '  a-newest',
    '  o-second',
    'Frequently Used',
    '  a-favourite',
    '  o-undated',
    '  o-third',
    'Router',
    '  router-x',
    'anthropic',
    '  a-never',
  ]);
  win.close();

  // The pick is the newest of the list whatever the two clocks say:
  // here the daemon's is far ahead of the page's.
  const ahead = openPicker(
    MODELS.map(m =>
      Object.assign({}, m, m.name === 'a-newest' ? {last: 9e12} : {}),
    ),
  );
  pickAndReopen(ahead, 'g-never');
  assert.deepStrictEqual(listing(ahead).slice(0, 3), [
    'Recently Used',
    '  g-never',
    '  a-newest',
  ]);
  ahead.close();

  // An older daemon's list has no dates and gets none: the pick is
  // counted, and two picks lift a-newest (1) over o-second (2).
  const old = openPicker(
    MODELS.map(m => Object.assign({}, m, {last: undefined})),
  );
  pickAndReopen(old, 'a-newest');
  pickAndReopen(old, 'a-newest');
  assert.deepStrictEqual(listing(old).slice(0, 6), [
    'Frequently Used',
    '  a-favourite',
    '  o-undated',
    '  o-third',
    '  a-newest',
    '  o-second',
  ]);
  old.close();
});

report('modelPickerGroups');
