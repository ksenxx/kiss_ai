// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
'use strict';

const assert = require('assert');
const {makePage} = require('./simplify2_harness');

function isOpen(win, id) {
  return win.document.getElementById(id).classList.contains('open');
}

function run() {
  const {win, posted} = makePage();
  const doc = win.document;

  // Neither panel opens over a backdrop: both are labelled regions in
  // the flow of the chat pane, the promptlets right above the composer.
  assert.strictEqual(doc.getElementById('tricks-overlay'), null);
  assert.strictEqual(doc.getElementById('settings-overlay'), null);
  const tricksPanel = doc.getElementById('tricks-panel');
  assert.strictEqual(tricksPanel.getAttribute('role'), 'region');
  assert.strictEqual(tricksPanel.getAttribute('aria-label'), 'Inject promptlet');
  assert.strictEqual(tricksPanel.parentNode.id, 'composer-panels');
  // Only the content pane lies between the two in the document: it has
  // no box of its own, and its tabs' views stand beside the chat or in
  // its place.
  const between = tricksPanel.parentNode.nextElementSibling;
  assert.strictEqual(between.id, 'content-pane');
  assert.strictEqual(
    between.nextElementSibling.id,
    'input-area',
    'the promptlets open right above the composer',
  );

  win.__TRICKS__ = ['do the thing'];
  const tricksBtn = doc.getElementById('tricks-btn');
  assert.strictEqual(tricksBtn.getAttribute('aria-controls'), 'tricks-panel');
  assert.ok(!tricksBtn.hasAttribute('aria-haspopup'), 'it opens no dialog');
  tricksBtn.click();
  assert.ok(isOpen(win, 'tricks-panel'), 'tricks panel opens');
  assert.ok(
    doc.getElementById('tricks-list').textContent.includes('do the thing'),
    'tricks list renders window.__TRICKS__',
  );
  // A press on the page beside the panel is the page's own: the panel
  // stays until its X, its button or Escape closes it.
  doc.getElementById('output').click();
  assert.ok(isOpen(win, 'tricks-panel'), 'a click on the chat leaves it open');
  doc.getElementById('tricks-panel-close').click();
  assert.ok(!isOpen(win, 'tricks-panel'), 'X closes tricks panel');
  tricksBtn.click();
  assert.ok(isOpen(win, 'tricks-panel'), 'tricks re-opens');
  tricksBtn.click();
  assert.ok(!isOpen(win, 'tricks-panel'), 'toggle button closes tricks panel');

  const gear = doc.querySelector('#settings-row');
  assert.ok(gear, 'the sidebar renders the Settings row');
  const settingsPanel = doc.getElementById('settings-panel');
  assert.strictEqual(settingsPanel.getAttribute('role'), 'region');
  assert.strictEqual(settingsPanel.getAttribute('aria-label'), 'Settings');
  assert.strictEqual(settingsPanel.parentNode.id, 'app', 'a row of the app');
  gear.click();
  assert.ok(isOpen(win, 'settings-panel'), 'settings panel opens');
  doc.getElementById('output').click();
  assert.ok(isOpen(win, 'settings-panel'), 'a click on the chat leaves it open');
  assert.ok(
    posted.some(m => m.type === 'getConfig'),
    'opening the settings panel requests {getConfig}',
  );
  const before = posted.length;
  doc.getElementById('settings-panel-close').click();
  assert.ok(!isOpen(win, 'settings-panel'), 'X closes settings panel');
  assert.ok(
    !posted.slice(before).some(m => m.type === 'saveConfig'),
    'closing before the config form is populated must not saveConfig',
  );

  win.close();
  console.log('  ok - settings/tricks panels open and close');
}

run();
console.log('simplify2_panels.test.js: all tests passed');
