// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// End-to-end (JSDOM) tests for the settings panel's collapsible
// subpanels and the Custom Models (~/.s10s/MY_MODELS.json) CRUD UI,
// driving the real chat.html + api.js + main.js:
//
// * Opening the settings panel requests the custom-model list
//   (getMyModels) and starts with BOTH subpanels (API Keys, Custom
//   Models) collapsed — every time, not just the first.
// * The header buttons expand/collapse their subpanel.
// * `myModelsData` paints one row per model with Edit / Delete buttons.
// * Add posts `saveMyModel` and clears the name box; an empty name
//   posts nothing.
// * Edit loads the model into the boxes and swaps Add for Save +
//   Cancel; Save posts `saveMyModel` with `originalName`; Cancel (and
//   Save) restore the pre-edit box values.
// * Delete posts `deleteMyModel`; deleting the model being edited
//   abandons the edit.
// * While an edit holds the boxes, a `configData` repaint must not
//   clobber them, and closing the panel mid-edit must flush the USER's
//   values (not the edited model's) into `saveConfig`.
// * A typed edit is never thrown away unasked: closing the sheet or
//   editing another model asks in the edit itself, right after its
//   Save / Cancel row with the subpanel unfolded, never in the
//   notification area.

'use strict';

/* global require, console */

const assert = require('assert');
const {
  makePage,
  send,
  loadMainCss,
  lastMsg,
  click,
} = require('./simplify2_harness');
const {openSettings, closeSettings, typeInto} = require('./settings_helpers');
const {
  toast,
  question,
  questionButton,
  key,
} = require('./ui_antipattern_harness');

/**
 * The open discard question of a custom-model edit, or null.  It is
 * asked in the Settings sheet, right after the edit's Save / Cancel
 * row, with the Custom Models subpanel unfolded, and never in the
 * notification area.
 */
function discardQuestion(win) {
  assert.strictEqual(toast(win, 'settings-discard-model-edit'), null);
  const asked = question(win, 'settings-discard-model-edit');
  if (!asked) return null;
  assert.ok(
    asked.previousElementSibling.classList.contains('custom-model-actions'),
    "the question sits right after the edit's Save / Cancel row",
  );
  assert.deepStrictEqual(
    subpanelState(win, 'custom-models-toggle', 'custom-models-body'),
    {expanded: true, hidden: false},
    'the Custom Models subpanel is unfolded for the question',
  );
  return asked;
}

function boxValues(win) {
  const el = id => win.document.getElementById(id);
  return {
    name: el('cfg-custom-model-name').value,
    endpoint: el('cfg-custom-endpoint').value,
    apiKey: el('cfg-custom-api-key').value,
    headers: el('cfg-custom-headers').value,
  };
}

const MODELS = [
  {
    name: 'my-org/model-a',
    endpoint: 'http://localhost:8080/v1',
    api_key: 'sk-a',
    headers: 'X-A: 1',
  },
  {name: 'model-b', endpoint: '', api_key: '', headers: ''},
];

function subpanelState(win, toggleId, bodyId) {
  const toggle = win.document.getElementById(toggleId);
  const body = win.document.getElementById(bodyId);
  assert.ok(toggle && body, `${toggleId}/${bodyId} must exist`);
  return {
    expanded: toggle.getAttribute('aria-expanded') === 'true',
    hidden: body.hidden,
  };
}

function testSubpanelsCollapsedByDefaultAndToggle() {
  const {win, posted} = makePage();
  openSettings(win);

  assert.ok(
    lastMsg(posted, 'getMyModels'),
    'opening the settings panel must request the custom-model list',
  );
  for (const [toggleId, bodyId] of [
    ['api-keys-toggle', 'api-keys-body'],
    ['custom-models-toggle', 'custom-models-body'],
  ]) {
    const st = subpanelState(win, toggleId, bodyId);
    assert.strictEqual(st.expanded, false, `${toggleId} starts collapsed`);
    assert.strictEqual(st.hidden, true, `${bodyId} starts hidden`);
  }

  // A click expands; a second click collapses again.
  const toggle = win.document.getElementById('api-keys-toggle');
  click(win, toggle);
  let st = subpanelState(win, 'api-keys-toggle', 'api-keys-body');
  assert.strictEqual(st.expanded, true, 'click expands the subpanel');
  assert.strictEqual(st.hidden, false, 'body shows after the click');
  assert.ok(
    toggle.classList.contains('expanded'),
    'the chevron rotation class follows the state',
  );
  click(win, toggle);
  st = subpanelState(win, 'api-keys-toggle', 'api-keys-body');
  assert.strictEqual(st.expanded, false, 'second click collapses');

  // Left expanded, the subpanel must be collapsed again on REOPEN.
  click(win, win.document.getElementById('custom-models-toggle'));
  closeSettings(win);
  openSettings(win);
  st = subpanelState(win, 'custom-models-toggle', 'custom-models-body');
  assert.strictEqual(st.expanded, false, 'reopen re-collapses the subpanel');
  assert.strictEqual(st.hidden, true, 'reopened body is hidden');

  win.close();
  console.log('  ok - subpanels start collapsed and toggle/re-collapse');
}

function testSettingsPanelOpensInTheFlowNotSlidIn() {
  const {win} = makePage({beforeScripts: loadMainCss});
  const panel = win.document.getElementById('settings-panel');
  assert.strictEqual(
    win.getComputedStyle(panel).display,
    'none',
    'the closed panel takes no room',
  );
  openSettings(win);
  const cs = win.getComputedStyle(panel);
  assert.strictEqual(cs.display, 'flex', 'the open panel is shown');
  assert.deepStrictEqual(
    [cs.position, cs.left, cs.top, cs.transform],
    ['relative', 'auto', 'auto', 'none'],
    'the settings panel lies in the flow of the page, not over it',
  );
  assert.strictEqual(
    cs.getPropertyValue('transition'),
    '',
    'the settings panel no longer slides in from the right',
  );
  win.close();
  console.log(
    '  ok - settings panel opens in the flow without entry animation',
  );
}

function testMyModelsListRenderAndAdd() {
  const {win, posted} = makePage();
  openSettings(win);
  send(win, {type: 'myModelsData', models: MODELS});

  const rows = win.document.querySelectorAll('.custom-model-row');
  assert.strictEqual(rows.length, 2, 'one row per custom model');
  assert.strictEqual(
    rows[0].querySelector('.custom-model-name').textContent,
    'my-org/model-a',
  );
  assert.ok(rows[0].querySelector('.custom-model-edit-btn'), 'edit button');
  assert.ok(rows[0].querySelector('.custom-model-delete-btn'), 'delete button');

  // Empty list paints the placeholder.
  send(win, {type: 'myModelsData', models: []});
  assert.ok(
    win.document.querySelector('.custom-models-empty'),
    'an empty list shows the placeholder',
  );
  send(win, {type: 'myModelsData', models: MODELS});

  // Add with an empty name posts nothing.
  const before = posted.length;
  click(win, win.document.getElementById('custom-model-add-btn'));
  assert.strictEqual(
    lastMsg(posted.slice(before), 'saveMyModel'),
    null,
    'an empty name must not be sent',
  );

  typeInto(win, 'cfg-custom-model-name', 'new-model');
  typeInto(win, 'cfg-custom-endpoint', 'http://h:1/v1');
  typeInto(win, 'cfg-custom-api-key', 'sk-new');
  typeInto(win, 'cfg-custom-headers', 'X-N: 2');
  click(win, win.document.getElementById('custom-model-add-btn'));
  const msg = lastMsg(posted, 'saveMyModel');
  assert.ok(msg, 'Add posts saveMyModel');
  assert.deepStrictEqual(
    {
      name: msg.name,
      endpoint: msg.endpoint,
      apiKey: msg.apiKey,
      headers: msg.headers,
    },
    {
      name: 'new-model',
      endpoint: 'http://h:1/v1',
      apiKey: 'sk-new',
      headers: 'X-N: 2',
    },
    'Add sends all four fields',
  );
  assert.strictEqual(
    msg.originalName,
    undefined,
    'Add carries no originalName',
  );
  assert.strictEqual(
    win.document.getElementById('cfg-custom-model-name').value,
    '',
    'Add clears the name box',
  );

  win.close();
  console.log('  ok - list renders and Add posts saveMyModel');
}

function testEditSaveCancelRestoreBoxes() {
  const {win, posted} = makePage();
  openSettings(win);
  send(win, {type: 'myModelsData', models: MODELS});
  typeInto(win, 'cfg-custom-endpoint', 'http://mine:9/v1');

  const addBtn = win.document.getElementById('custom-model-add-btn');
  const saveBtn = win.document.getElementById('custom-model-save-btn');
  const cancelBtn = win.document.getElementById('custom-model-cancel-btn');

  const editBtn = win.document.querySelectorAll('.custom-model-edit-btn')[0];
  click(win, editBtn);
  assert.deepStrictEqual(
    boxValues(win),
    {
      name: 'my-org/model-a',
      endpoint: 'http://localhost:8080/v1',
      apiKey: 'sk-a',
      headers: 'X-A: 1',
    },
    'Edit loads the model into the boxes',
  );
  assert.strictEqual(addBtn.style.display, 'none', 'Add hides during edit');
  assert.notStrictEqual(saveBtn.style.display, 'none', 'Save shows');
  assert.notStrictEqual(cancelBtn.style.display, 'none', 'Cancel shows');
  assert.ok(
    win.document
      .querySelectorAll('.custom-model-row')[0]
      .classList.contains('editing'),
    'the edited row is highlighted',
  );

  // A configData poll mid-edit must not clobber the loaded values.
  send(win, {
    type: 'configData',
    config: {custom_endpoint: 'http://cfg/v1', custom_api_key: 'sk-cfg'},
    apiKeys: {},
  });
  assert.strictEqual(
    boxValues(win).endpoint,
    'http://localhost:8080/v1',
    'configData must not repaint the boxes during an edit',
  );

  // Cancel restores what the user had typed and swaps the buttons back.
  click(win, cancelBtn);
  assert.strictEqual(boxValues(win).endpoint, 'http://mine:9/v1');
  assert.notStrictEqual(addBtn.style.display, 'none', 'Add shows again');
  assert.strictEqual(saveBtn.style.display, 'none', 'Save hides');
  assert.strictEqual(cancelBtn.style.display, 'none', 'Cancel hides');

  // Edit again, rename, Save: originalName identifies the old entry.
  click(win, win.document.querySelectorAll('.custom-model-edit-btn')[0]);
  typeInto(win, 'cfg-custom-model-name', 'renamed-model');
  click(win, saveBtn);
  const msg = lastMsg(posted, 'saveMyModel');
  assert.strictEqual(msg.name, 'renamed-model');
  assert.strictEqual(msg.originalName, 'my-org/model-a');
  assert.strictEqual(
    boxValues(win).endpoint,
    'http://mine:9/v1',
    'Save restores the pre-edit box values',
  );
  // The save carries the values its edit began from, so the daemon
  // can refuse it when another window changed the model meanwhile.
  const loaded = {
    endpoint: 'http://localhost:8080/v1',
    apiKey: 'sk-a',
    headers: 'X-A: 1',
  };
  assert.deepStrictEqual({...msg.original}, loaded);
  // Another window's save lands, then this one's refusal: the draft
  // that comes back is still measured against what its edit began from.
  send(win, {
    type: 'myModelsData',
    models: [{...MODELS[0], endpoint: 'http://other/v1'}, MODELS[1]],
  });
  send(win, {
    type: 'error',
    command: 'saveMyModel',
    generation: msg.generation,
    text: 'changed elsewhere',
  });
  assert.strictEqual(boxValues(win).name, 'renamed-model', 'the draft is back');
  const before = posted.length;
  click(win, saveBtn);
  const retries = posted.slice(before).filter(m => m.type === 'saveMyModel');
  assert.strictEqual(retries.length, 1, 'Save sends the retry');
  assert.ok(retries[0].generation > msg.generation, 'the retry is a new save');
  assert.deepStrictEqual(
    {...retries[0].original},
    loaded,
    'BUG - the restored draft was re-based on the newer values',
  );

  win.close();
  console.log('  ok - Edit/Save/Cancel load and restore the boxes');
}

function testDeletePostsAndAbandonsEdit() {
  const {win, posted} = makePage();
  openSettings(win);
  send(win, {type: 'myModelsData', models: MODELS});

  click(win, win.document.querySelectorAll('.custom-model-edit-btn')[1]);
  // The trash icon only reveals an inline Delete / Cancel pair (pinned
  // by ui_antipattern_destructive_confirm.test.js); Delete posts.
  click(win, win.document.querySelectorAll('.custom-model-delete-btn')[1]);
  click(
    win,
    win.document
      .querySelectorAll('.custom-model-row')[1]
      .querySelector('.sidebar-confirm-yes'),
  );
  const msg = lastMsg(posted, 'deleteMyModel');
  assert.ok(msg, 'Delete posts deleteMyModel');
  assert.strictEqual(msg.name, 'model-b');
  assert.strictEqual(
    win.document.getElementById('custom-model-save-btn').style.display,
    'none',
    'deleting the edited model abandons the edit',
  );

  // The daemon's refreshed list no longer holds an edited model that
  // another window deleted: the edit is abandoned then too.
  click(win, win.document.querySelectorAll('.custom-model-edit-btn')[0]);
  send(win, {type: 'myModelsData', models: [MODELS[1]]});
  assert.strictEqual(
    win.document.getElementById('custom-model-save-btn').style.display,
    'none',
    'a myModelsData without the edited model cancels the edit',
  );

  win.close();
  console.log('  ok - Delete posts deleteMyModel and abandons edits');
}

function testAPencilNeverReplacesATypedDraftUnasked() {
  const {win, posted} = makePage();
  openSettings(win);
  send(win, {type: 'myModelsData', models: MODELS});
  const pencils = () => win.document.querySelectorAll('.custom-model-edit-btn');
  const asked = () => discardQuestion(win);

  // The pencil of the model already in the editor keeps its draft.
  click(win, pencils()[0]);
  typeInto(win, 'cfg-custom-endpoint', 'http://new-a/v1');
  click(win, pencils()[0]);
  assert.strictEqual(boxValues(win).endpoint, 'http://new-a/v1');
  assert.strictEqual(
    win.document.activeElement,
    win.document.getElementById('cfg-custom-model-name'),
    'the editor takes the focus',
  );
  assert.ok(!asked(), 'nothing to ask: the edit goes on');

  // Another model's pencil asks first; Keep editing changes nothing.
  click(win, pencils()[1]);
  assert.strictEqual(
    asked().querySelector('.inline-question-text').textContent,
    'The custom model "my-org/model-a" has unsaved changes.',
  );
  click(win, questionButton(asked(), 'Keep editing'));
  assert.deepStrictEqual(
    [boxValues(win).name, boxValues(win).endpoint],
    ['my-org/model-a', 'http://new-a/v1'],
  );

  // Discard changes loads the other model as the list holds it now,
  // not as its row did when the question was asked.
  click(win, pencils()[1]);
  send(win, {
    type: 'myModelsData',
    models: [MODELS[0], {...MODELS[1], endpoint: 'http://b-now/v1'}],
  });
  click(win, questionButton(asked(), 'Discard changes'));
  assert.deepStrictEqual(
    [boxValues(win).name, boxValues(win).endpoint],
    ['model-b', 'http://b-now/v1'],
  );
  assert.ok(!asked());

  // An untouched edit moves to another model without a question, and
  // the first model's values are as listed: its draft was discarded.
  click(win, pencils()[0]);
  assert.strictEqual(boxValues(win).endpoint, 'http://localhost:8080/v1');
  assert.ok(!asked());

  // The model asked about left the list: Discard edits nothing.
  typeInto(win, 'cfg-custom-endpoint', 'http://newer-a/v1');
  click(win, pencils()[1]);
  send(win, {type: 'myModelsData', models: [MODELS[0]]});
  click(win, questionButton(asked(), 'Discard changes'));
  assert.strictEqual(
    win.document.getElementById('custom-model-save-btn').style.display,
    'none',
  );
  assert.strictEqual(lastMsg(posted, 'saveMyModel'), null, 'nothing was saved');

  win.close();
  console.log('  ok - a pencil never replaces a typed draft unasked');
}

function testTheDiscardQuestionIsAskedInTheEdit() {
  const {win, posted} = makePage();
  openSettings(win);
  send(win, {type: 'myModelsData', models: MODELS});
  const byId = id => win.document.getElementById(id);
  const panel = byId('settings-panel');
  const pencil = () => win.document.querySelector('.custom-model-edit-btn');

  // A typed edit, and the subpanel folded over it.
  click(win, byId('custom-models-toggle'));
  click(win, pencil());
  typeInto(win, 'cfg-custom-endpoint', 'http://new-a/v1');
  click(win, byId('custom-models-toggle'));
  assert.deepStrictEqual(
    subpanelState(win, 'custom-models-toggle', 'custom-models-body'),
    {expanded: false, hidden: true},
  );

  // Closing the sheet asks in the edit, unfolded for the question
  // (discardQuestion checks the place), with the safe answer focused.
  closeSettings(win);
  const asked = discardQuestion(win);
  assert.ok(asked, 'closing the sheet asks first');
  assert.strictEqual(
    win.document.activeElement,
    questionButton(asked, 'Keep editing'),
  );

  // Escape pressed elsewhere in the sheet cancels the question, not the
  // sheet, and the draft stays.
  const endpoint = byId('cfg-custom-endpoint');
  endpoint.focus();
  key(win, endpoint, 'Escape');
  assert.ok(!discardQuestion(win), 'Escape cancels the question');
  assert.ok(panel.classList.contains('open'), 'and leaves the sheet open');
  assert.deepStrictEqual(
    [boxValues(win).name, boxValues(win).endpoint],
    ['my-org/model-a', 'http://new-a/v1'],
  );

  // The Cancel button of the edit ends the edit: its question goes too.
  closeSettings(win);
  assert.ok(discardQuestion(win), 'asked again');
  click(win, byId('custom-model-cancel-btn'));
  assert.ok(!discardQuestion(win), 'the question left with its edit');
  assert.strictEqual(byId('custom-model-save-btn').style.display, 'none');
  assert.ok(panel.classList.contains('open'), 'the sheet stays open');

  // Discard changes carries on with what was asked: the sheet closes.
  click(win, pencil());
  typeInto(win, 'cfg-custom-endpoint', 'http://newer-a/v1');
  closeSettings(win);
  click(win, questionButton(discardQuestion(win), 'Discard changes'));
  assert.ok(!panel.classList.contains('open'), 'Discard closes the sheet');
  assert.ok(!discardQuestion(win));
  assert.strictEqual(byId('custom-model-save-btn').style.display, 'none');
  assert.strictEqual(lastMsg(posted, 'saveMyModel'), null, 'nothing was saved');

  win.close();
  console.log('  ok - the discard question is asked in the edit');
}

function testCollisionAndReservedNamesAreRejectedLocally() {
  const {win, posted} = makePage();
  openSettings(win);
  send(win, {type: 'myModelsData', models: MODELS});

  // Add with an existing name must not post (it would silently
  // overwrite that model) and must surface an error notification.
  typeInto(win, 'cfg-custom-model-name', 'model-b');
  let before = posted.length;
  click(win, win.document.getElementById('custom-model-add-btn'));
  assert.strictEqual(
    lastMsg(posted.slice(before), 'saveMyModel'),
    null,
    'a colliding Add must not be sent',
  );
  assert.ok(
    win.document.querySelector('.kiss-notification-error'),
    'a colliding Add shows an error notification',
  );

  // A reserved (underscore) name is rejected before posting too.
  typeInto(win, 'cfg-custom-model-name', '_reserved');
  before = posted.length;
  click(win, win.document.getElementById('custom-model-add-btn'));
  assert.strictEqual(lastMsg(posted.slice(before), 'saveMyModel'), null);
  assert.strictEqual(
    win.document.getElementById('cfg-custom-model-name').value,
    '_reserved',
    'a rejected Add keeps the draft in the box',
  );

  // Renaming one model onto another existing one is rejected.
  click(win, win.document.querySelectorAll('.custom-model-edit-btn')[0]);
  typeInto(win, 'cfg-custom-model-name', 'model-b');
  before = posted.length;
  click(win, win.document.getElementById('custom-model-save-btn'));
  assert.strictEqual(lastMsg(posted.slice(before), 'saveMyModel'), null);
  assert.notStrictEqual(
    win.document.getElementById('custom-model-save-btn').style.display,
    'none',
    'a rejected rename keeps the edit open',
  );

  win.close();
  console.log('  ok - collisions and reserved names are rejected locally');
}

function testCancelRestoresAuthoritativeConfigValues() {
  const {win, posted} = makePage();
  openSettings(win);
  send(win, {type: 'myModelsData', models: MODELS});

  // Edit starts BEFORE this panel open's configData reply arrived: the
  // snapshot holds stale (empty) boxes.
  click(win, win.document.querySelectorAll('.custom-model-edit-btn')[0]);
  send(win, {
    type: 'configData',
    config: {custom_endpoint: 'http://cfg/v1', custom_api_key: 'sk-cfg'},
    apiKeys: {},
  });
  click(win, win.document.getElementById('custom-model-cancel-btn'));
  assert.strictEqual(
    boxValues(win).endpoint,
    'http://cfg/v1',
    'Cancel restores the authoritative config value, not the stale snapshot',
  );
  assert.strictEqual(boxValues(win).apiKey, 'sk-cfg');

  // Typing DURING the edit must not leave a stray edited-mark behind:
  // after Cancel, a later configData still repaints the box.
  click(win, win.document.querySelectorAll('.custom-model-edit-btn')[0]);
  typeInto(win, 'cfg-custom-endpoint', 'http://model-edit/v1');
  // The name is no setting (collectConfigForm never reads it).
  typeInto(win, 'cfg-custom-model-name', 'renamed');
  click(win, win.document.getElementById('custom-model-cancel-btn'));
  send(win, {
    type: 'configData',
    config: {custom_endpoint: 'http://cfg2/v1'},
    apiKeys: {},
  });
  assert.strictEqual(
    boxValues(win).endpoint,
    'http://cfg2/v1',
    'an edit-time keystroke must not block later config repaints',
  );

  // Closing now must not flush the cancelled keystroke: with every
  // edit cancelled there is nothing to save.
  closeSettings(win);
  assert.strictEqual(
    lastMsg(posted, 'saveConfig'),
    null,
    'a cancelled edit leaves nothing to flush on close',
  );

  win.close();
  console.log('  ok - Cancel restores authoritative config values');
}

function testCloseMidEditFlushesUserValues() {
  const {win, posted} = makePage();
  openSettings(win);
  send(win, {
    type: 'configData',
    config: {custom_endpoint: 'http://cfg/v1'},
    apiKeys: {},
  });
  send(win, {type: 'myModelsData', models: MODELS});
  typeInto(win, 'cfg-custom-endpoint', 'http://typed/v1');
  click(win, win.document.querySelectorAll('.custom-model-edit-btn')[0]);
  closeSettings(win);

  const msg = lastMsg(posted, 'saveConfig');
  assert.ok(msg, 'closing the panel flushes the form');
  assert.strictEqual(
    msg.config.custom_endpoint,
    'http://typed/v1',
    "the edit's loaded endpoint must NOT leak into the saved config",
  );

  win.close();
  console.log('  ok - closing mid-edit saves the user values, not the edit');
}

// Audit 2026-11-11 (W1): a save whose answer an outage swallowed went
// on "awaiting its answer": the refusal of the NEXT save was taken for
// its own -- the form got the old draft back and the save actually
// refused waited for good.  The outage now ends the wait: the list
// that follows the reconnect tells whether the save landed, and hands
// its draft back when it did not.
function testOutageEndsThePendingSaves() {
  const open = () => {
    const page = makePage();
    send(page.win, {type: 'daemonStatus', connected: true});
    openSettings(page.win);
    send(page.win, {type: 'myModelsData', models: []});
    return page;
  };
  const add = (win, name, endpoint) => {
    typeInto(win, 'cfg-custom-model-name', name);
    typeInto(win, 'cfg-custom-endpoint', endpoint);
    click(win, win.document.getElementById('custom-model-add-btn'));
  };
  const outage = win => {
    send(win, {type: 'daemonStatus', connected: false, reconnecting: true});
    send(win, {type: 'daemonStatus', connected: true});
  };
  const saves = posted => posted.filter(m => m.type === 'saveMyModel');

  // The next save's refusal is its own.
  let {win, posted} = open();
  add(win, 'first-model', 'https://first.example/v1');
  outage(win);
  send(win, {type: 'myModelsData', models: []});
  add(win, 'second-model', 'https://second.example/v1');
  assert.strictEqual(saves(posted).length, 2, 'setup: both saves were sent');
  send(win, {
    type: 'error',
    command: 'saveMyModel',
    text: 'second-model could not be written',
  });
  assert.strictEqual(
    boxValues(win).name,
    'second-model',
    "BUG - the second save's refusal restored the first save's draft",
  );
  assert.strictEqual(boxValues(win).endpoint, 'https://second.example/v1');
  win.close();

  // The list after the reconnect tells: a save that did not land gets
  // its draft back, one that landed leaves none.
  for (const landed of [false, true]) {
    ({win, posted} = open());
    add(win, 'first-model', 'https://first.example/v1');
    assert.strictEqual(boxValues(win).name, '', 'setup: Add empties the name');
    const sent = saves(posted).pop();
    outage(win);
    assert.strictEqual(
      boxValues(win).name,
      '',
      'nothing moves before the list',
    );
    send(win, {
      type: 'myModelsData',
      models: landed
        ? [
            {
              name: sent.name,
              endpoint: sent.endpoint,
              api_key: sent.apiKey,
              headers: sent.headers,
            },
          ]
        : [],
    });
    assert.strictEqual(
      boxValues(win).name,
      landed ? '' : 'first-model',
      landed
        ? 'a save that landed leaves no draft'
        : 'BUG - the unsaved model was dropped with the connection',
    );
    win.close();
  }
}

function main() {
  testSubpanelsCollapsedByDefaultAndToggle();
  testSettingsPanelOpensInTheFlowNotSlidIn();
  testMyModelsListRenderAndAdd();
  testEditSaveCancelRestoreBoxes();
  testDeletePostsAndAbandonsEdit();
  testAPencilNeverReplacesATypedDraftUnasked();
  testTheDiscardQuestionIsAskedInTheEdit();
  testCollisionAndReservedNamesAreRejectedLocally();
  testCancelRestoresAuthoritativeConfigValues();
  testCloseMidEditFlushesUserValues();
  testOutageEndsThePendingSaves();
  console.log('settingsCustomModels: all tests passed');
}

main();
