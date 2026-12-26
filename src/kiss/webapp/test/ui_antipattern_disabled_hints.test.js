// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// End-to-end (jsdom) tests for anti-patterns A4/A9 in media/main.js:
// a disabled control says why (promptlet Add, Git Commit while a
// commit runs), a Max budget the form will ignore is
// flagged under the field, Update / Update Models progress is visible
// inside the settings sheet, and a failed share is a sticky error toast
// with the reason.  Each test fails on the old code.
'use strict';

const assert = require('assert');
const h = require('./ui_antipattern_harness');
const {typeInto} = require('./simplify2_harness');

const {test, report} = h.makeRunner();

async function main() {
  await test('the disabled promptlet Add button explains itself', () => {
    const {win} = h.makePage();
    h.click(win, h.byId(win, 'tricks-btn'));
    const btn = h.byId(win, 'tricks-add-btn');
    assert.ok(btn.disabled);
    assert.strictEqual(btn.title, 'Type a name and prompt to add a promptlet');
    typeInto(win, h.byId(win, 'tricks-add-input'), 'x');
    assert.ok(!btn.disabled);
    assert.ok(!btn.hasAttribute('title'), 'no stale reason once enabled');
    win.close();
  });

  await test('Git commit says "A commit is in progress" while disabled', () => {
    const {win, posted} = h.makePage();
    win._testApi.endLaunch();
    // An icon button of the task-info strip: what it says is its
    // accessible name and its tooltip.
    const btn = h.byId(win, 'autocommit-btn');
    assert.strictEqual(btn.getAttribute('aria-label'), 'Git commit');
    h.click(win, btn);
    assert.strictEqual(h.ofType(posted, 'autocommitAction').length, 1);
    assert.ok(btn.disabled);
    assert.ok(btn.classList.contains('is-busy'), 'it shows the wait');
    assert.strictEqual(btn.getAttribute('aria-label'), 'A commit is in progress');
    assert.strictEqual(btn.title, 'A commit is in progress');
    assert.strictEqual(btn.dataset.tooltip, 'A commit is in progress');
    h.send(win, {
      type: 'autocommit_done',
      tabId: win._testApi.getActiveTabId(),
      success: true,
      manual: true,
    });
    assert.ok(!btn.disabled);
    assert.ok(!btn.classList.contains('is-busy'));
    assert.strictEqual(btn.getAttribute('aria-label'), 'Git commit');
    assert.ok(!btn.hasAttribute('title'));
    assert.strictEqual(btn.dataset.tooltip, 'Git commit');
    win.close();
  });

  await test('an ignored Max budget is flagged under the field, not dropped silently', () => {
    const {win, posted} = h.makePage();
    h.click(win, h.byId(win, 'settings-row'));
    h.send(win, {type: 'configData', config: {max_budget: 250}, apiKeys: {}});
    const box = h.byId(win, 'cfg-max-budget');
    assert.strictEqual(box.value, '250');
    // Clearing the box (what a type=number input shows for any
    // non-numeric text too) is the value the form cannot use.
    typeInto(win, box, '');
    const note = h.byId(win, 'cfg-max-budget-note');
    assert.ok(note && !note.hidden, 'a note appears under the field');
    assert.strictEqual(note.textContent, 'Empty: the saved budget is kept.');
    assert.strictEqual(
      box.getAttribute('aria-describedby'),
      'cfg-max-budget-note',
    );
    assert.ok(!win.document.querySelector('.kiss-notification'), 'no toast');
    typeInto(win, box, '300');
    assert.ok(note.hidden, 'a parseable value clears the note');
    h.click(win, h.byId(win, 'settings-panel-close'));
    const saved = h.ofType(posted, 'saveConfig').pop();
    assert.strictEqual(saved.config.max_budget, 300);
    // A note left by a cleared box goes when the daemon's budget refills it.
    h.click(win, h.byId(win, 'settings-row'));
    typeInto(win, box, '');
    assert.ok(!note.hidden);
    h.click(win, h.byId(win, 'settings-panel-close'));
    h.click(win, h.byId(win, 'settings-row'));
    h.send(win, {type: 'configData', config: {max_budget: 20}, apiKeys: {}});
    assert.strictEqual(box.value, '20');
    assert.ok(note.hidden, 'BUG: the Empty note outlives the refilled box');
    assert.strictEqual(box.getAttribute('aria-invalid'), 'false');
    win.close();
  });

  await test('Update / Update Models progress shows inside the settings sheet', () => {
    const {win, posted} = h.makePage();
    h.click(win, h.byId(win, 'settings-row'));
    h.click(win, h.byId(win, 'cfg-update-models-btn'));
    assert.strictEqual(h.ofType(posted, 'updateModels').length, 1);
    const status = h.byId(win, 'settings-update-status');
    assert.ok(status && !status.hidden, 'a status line appears in the sheet');
    assert.strictEqual(status.textContent, 'Updating the model catalog…');
    assert.strictEqual(status.getAttribute('role'), 'status');
    h.send(win, {
      type: 'notice',
      command: 'updateModels',
      text: 'Updating the model catalog /x/MODEL_INFO.json…',
    });
    assert.strictEqual(
      status.textContent,
      'Updating the model catalog /x/MODEL_INFO.json…',
      "the daemon's progress lands in the sheet",
    );

    // A model Add awaits its answer when the updater fails: the failure
    // is the update's last word, not the Add's refusal.
    const name = h.byId(win, 'cfg-custom-model-name');
    typeInto(win, name, 'new-model');
    h.click(win, h.byId(win, 'custom-model-add-btn'));
    const failure = 'Model catalog update failed (exit 1), see /x/update_models.log';
    h.send(win, {type: 'error', command: 'updateModels', done: true, text: failure});
    assert.strictEqual(status.textContent, failure);
    assert.ok(status.classList.contains('config-field-note-error'));
    assert.strictEqual(name.value, '', 'the Add was not refused');
    // Nothing more is awaited: a later notice is about something else.
    h.send(win, {type: 'notice', text: 'The default model was not changed.'});
    assert.strictEqual(status.textContent, failure, 'the failure stays on show');

    // The next update: another update's word is not this one's.
    h.click(win, h.byId(win, 'cfg-update-btn'));
    assert.strictEqual(status.textContent, 'Updating…');
    h.send(win, {type: 'notice', command: 'updateModels', done: true, text: 'late'});
    assert.strictEqual(status.textContent, 'Updating…');
    h.send(win, {
      type: 'error',
      command: 'runUpdate',
      done: true,
      text: 'Failed to start the update: no installer',
    });
    assert.strictEqual(
      status.textContent,
      'Failed to start the update: no installer',
    );
    assert.ok(status.classList.contains('config-field-note-error'));

    // A word that names no command while an update runs is about
    // something else (a refused working directory): the update's
    // progress stays on show, and its own last word still arrives.
    h.click(win, h.byId(win, 'cfg-update-models-btn'));
    const refused = 'That folder cannot be used as the working directory.';
    h.send(win, {type: 'notice', text: refused});
    h.send(win, {type: 'error', text: refused});
    assert.strictEqual(status.textContent, 'Updating the model catalog…');
    assert.ok(!status.classList.contains('config-field-note-error'));
    h.send(win, {
      type: 'notice',
      command: 'updateModels',
      done: true,
      text: 'Model catalog update complete.',
    });
    assert.strictEqual(status.textContent, 'Model catalog update complete.');

    // The last word goes to the connection that asked: a drop ends the wait.
    h.click(win, h.byId(win, 'cfg-update-btn'));
    h.send(win, {type: 'daemonStatus', connected: false, reconnecting: true});
    const lost = 'The server connection dropped; the update\'s outcome is unknown.';
    assert.strictEqual(status.textContent, lost, 'BUG: Updating… forever');
    h.send(win, {type: 'daemonStatus', connected: true});
    h.send(win, {type: 'notice', command: 'runUpdate', done: true, text: 'x'});
    assert.strictEqual(status.textContent, lost, 'nothing is awaited any more');
    h.click(win, h.byId(win, 'settings-panel-close'));
    assert.ok(status.hidden, 'closing the sheet clears the line');
    win.close();
  });

  await test('a failed share is a sticky error toast with the reason', () => {
    const {win} = h.makePage();
    h.send(win, {type: 'share_done', ok: false, error: 'disk full'});
    const t = h.toast(win, 'share-failed');
    assert.ok(t, 'a toast, not only a 2 s button flash');
    assert.strictEqual(
      t.querySelector('.kiss-notification-message').textContent,
      'Share failed: disk full',
    );
    assert.strictEqual(t.dataset.notificationSticky, 'true');
    assert.ok(
      h.byId(win, 'share-btn').classList.contains('share-err'),
      'the flash is kept',
    );
    win.close();
  });

  report('ui_antipattern_disabled_hints');
}

main().catch(err => {
  console.error(err);
  process.exit(1);
});
