// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// The model picker and the settings sheet belong to the machine the chat
// header's drop-down (#chat-machine) shows, like the right sidebar:
//
// * the picker lists that machine's models and shows its default: the page
//   asks for them with `getModels` stamped `machine`, the daemon forwards it
//   there and the reply comes back `forwarded`, stamped `machine`;
// * a pick is the chat's, for the machine it was made on (`selectModel`
//   stamped `machine`; unstamped for this machine): it changes no machine's
//   default and does not count once the chat's tasks go to another machine;
// * a reply of another machine, or of a machine the picker left, repaints
//   nothing; the chats of the replying machine that have no model of their
//   own follow its new default, a chat with its own pick keeps it;
// * an agent's model override belongs to the machine its task runs on;
// * a reconnect asks the picked machine's list again (the daemon's `ready`
//   fan-out brings this daemon's only);
// * the open settings sheet saves its edits and reloads for the machine the
//   drop-down moves to; its "Default model" is that machine's default, picked
//   among that machine's models and saved there (`saveConfig` stamped
//   `machine`), like its budget;
// * a task for a registered machine runs with that machine's own web-tools
//   setting, not this daemon's toggle.
//
// Real page: media/chat.html plus media/main.js in jsdom, fed the events the
// daemon emits.

'use strict';

const assert = require('assert');
const {
  makePage,
  send: sendRaw,
  stubRaf,
  pickMachine,
  click,
  byId,
  ofType,
  lastMsg,
  modelLabel: label,
  pickModel,
  plain,
} = require('./simplify2_harness');
const {MACHINES, openSettings, typeInto: edit} = require('./settings_helpers');
const {test, report} = require('./ui_antipattern_harness').makeRunner();

/**
 * Deliver *msg* as the wire does: the page gets its own copy, so what
 * it counts in a model list it was sent (a pick) stays out of the
 * fixtures the tests share.
 */
function send(win, msg) {
  sendRaw(win, plain(msg));
}

const LAPTOP_MODELS = [
  {name: 'laptop-a', inp: 1, out: 2, uses: 0, vendor: 'anthropic'},
  {name: 'laptop-b', inp: 3, out: 4, uses: 0, vendor: 'openai'},
];
const GPU_MODELS = [
  {name: 'gpu-a', inp: 0, out: 0, uses: 0, vendor: 'Custom'},
  {name: 'gpu-b', inp: 0, out: 0, uses: 0, vendor: 'Custom'},
  {name: 'gpu-c', inp: 0, out: 0, uses: 0, vendor: 'Custom'},
];

/**
 * A page whose chat header lists this daemon (`laptop`) and `gpu-box`,
 * with this daemon's model list (default `laptop-a`) delivered.
 */
function pickerPage() {
  const page = makePage({
    modelName: 'laptop-a',
    beforeScripts: stubRaf,
    sourceUrl: 'machinescope-main.js',
  });
  send(page.win, {type: 'daemonStatus', connected: true});
  send(page.win, {
    type: 'configData',
    config: {},
    apiKeys: {},
    machine: 'laptop',
  });
  send(page.win, {type: 'machines', machines: MACHINES, checkedAt: 1});
  send(page.win, {
    type: 'models',
    models: LAPTOP_MODELS,
    selected: 'laptop-a',
  });
  return page;
}

/** gpu-box's forwarded `models` reply. */
function gpuModels(win, selected, models = GPU_MODELS) {
  send(win, {
    type: 'models',
    forwarded: true,
    machine: 'gpu-box',
    models: models,
    selected: selected,
  });
}

/** The models the open picker offers, in order; the picker is closed again. */
function offered(win) {
  click(win, byId(win, 'model-btn'));
  const names = Array.from(
    win.document.querySelectorAll('#model-list .model-item-name'),
  ).map(el => el.textContent.replace(/\u200e/g, ''));
  click(win, byId(win, 'model-btn'));
  return names;
}

/** Open the picker and click *model*. */
function pick(win, model) {
  pickModel(win, model);
  assert.ok(
    !byId(win, 'model-dropdown').classList.contains('open'),
    'a pick closes the list',
  );
}

/** The `machine` field of every `type` message posted since index *from*. */
function machinesOf(posted, from, type) {
  return ofType(posted.slice(from), type).map(m =>
    'machine' in m ? m.machine : '(none)',
  );
}

/** Submit *text* and return the posted `submit` message. */
function submit(win, posted, text) {
  byId(win, 'task-input').value = text;
  click(win, byId(win, 'send-btn'));
  const sent = lastMsg(posted, 'submit');
  assert.ok(sent && sent.prompt === text, 'the page posted the submit');
  return sent;
}

test("the picker lists the picked machine's models; a pick is the chat's, for that machine", () => {
  const {win, posted} = pickerPage();
  const tabId = win._testApi.getActiveTabId();
  assert.strictEqual(label(win), 'laptop-a');
  assert.deepStrictEqual(offered(win), ['laptop-a', 'laptop-b']);

  // A move to gpu-box asks gpu-box; until it answers the picker shows
  // none of this daemon's models.
  let from = posted.length;
  pickMachine(win, 'gpu-box');
  assert.deepStrictEqual(machinesOf(posted, from, 'getModels'), ['gpu-box']);
  assert.strictEqual(label(win), '');
  assert.deepStrictEqual(offered(win), []);
  gpuModels(win, 'gpu-a');
  assert.strictEqual(label(win), 'gpu-a');
  assert.deepStrictEqual(offered(win), ['gpu-a', 'gpu-b', 'gpu-c']);

  // This daemon's own reply (its default moved on another surface) is
  // noted for later but repaints nothing while the picker shows gpu-box.
  send(win, {type: 'models', models: LAPTOP_MODELS, selected: 'laptop-b'});
  assert.strictEqual(label(win), 'gpu-a');
  assert.deepStrictEqual(offered(win), ['gpu-a', 'gpu-b', 'gpu-c']);

  // A pick is gpu-box's: the daemon forwards it there.
  from = posted.length;
  pick(win, 'gpu-b');
  assert.strictEqual(label(win), 'gpu-b');
  const gpuPick = ofType(posted.slice(from), 'selectModel');
  assert.deepStrictEqual(
    gpuPick.map(m => [m.model, m.tabId, m.machine]),
    [['gpu-b', tabId, 'gpu-box']],
  );

  // Back on this machine: its own list and its default, asked anew.
  // The model picked for gpu-box does not count here.
  from = posted.length;
  pickMachine(win, '');
  assert.deepStrictEqual(machinesOf(posted, from, 'getModels'), ['(none)']);
  assert.strictEqual(label(win), 'laptop-b');
  assert.deepStrictEqual(offered(win), ['laptop-a', 'laptop-b']);

  // gpu-box again: the pick made there is what it shows at once, and
  // gpu-box's default is the one it named (the pick did not move it).
  // The list in hand counts the pick: gpu-b leads it, as picked once.
  from = posted.length;
  pickMachine(win, 'gpu-box');
  assert.strictEqual(label(win), 'gpu-b');
  assert.deepStrictEqual(offered(win), ['gpu-b', 'gpu-a', 'gpu-c']);
  assert.deepStrictEqual(machinesOf(posted, from, 'getModels'), ['gpu-box']);
  win._testApi.createNewTab();
  assert.strictEqual(byId(win, 'chat-machine').value, 'gpu-box');
  assert.strictEqual(label(win), 'gpu-a', "a new chat there runs on gpu-box's default");
  win._testApi.switchToTab(tabId);

  // A pick made for the chat on this machine replaces the one made
  // for gpu-box: a chat has one model of its own.
  pickMachine(win, '');
  from = posted.length;
  pick(win, 'laptop-a');
  assert.deepStrictEqual(machinesOf(posted, from, 'selectModel'), ['(none)']);
  assert.strictEqual(lastMsg(posted, 'selectModel').model, 'laptop-a');
  assert.strictEqual(label(win), 'laptop-a');
  pickMachine(win, 'gpu-box');
  assert.strictEqual(label(win), 'gpu-a');

  // A task submitted now runs on gpu-box with a model of gpu-box.
  pick(win, 'gpu-c');
  const sent = submit(win, posted, 'train it');
  assert.strictEqual(sent.machine, 'gpu-box');
  assert.strictEqual(sent.model, 'gpu-c');
  win.close();
});

test('a machine that does not answer is reported; the picker keeps its list', () => {
  const {win} = pickerPage();
  pickMachine(win, 'gpu-box');
  gpuModels(win, 'gpu-a');
  send(win, {
    type: 'models',
    forwarded: true,
    machine: 'gpu-box',
    models: [],
    selected: '',
    error: 'gpu-box (ssh me@gpu) did not answer',
  });
  const notice = win.document.querySelector(
    '.kiss-notification[data-notification-id="model-machine-error"]',
  );
  assert.ok(notice, 'the error is shown as a notification');
  assert.ok(
    /gpu-box: gpu-box \(ssh me@gpu\) did not answer/.test(notice.textContent),
    notice.textContent,
  );
  assert.strictEqual(label(win), 'gpu-a');
  assert.deepStrictEqual(offered(win), ['gpu-a', 'gpu-b', 'gpu-c']);
  win.close();
});

test('an open picker follows a pick made on another surface', () => {
  const {win, posted} = pickerPage();
  pickMachine(win, 'gpu-box');
  gpuModels(win, 'gpu-a');
  pickMachine(win, '');
  click(win, byId(win, 'model-btn'));
  const listed = () =>
    Array.from(win.document.querySelectorAll('#model-list .model-item-name')).map(
      el => el.textContent.replace(/\u200e/g, ''),
    );
  assert.deepStrictEqual(listed(), ['laptop-a', 'laptop-b']);
  const from = posted.length;
  send(win, {type: 'machineChanged', machine: 'gpu-box'});
  assert.strictEqual(byId(win, 'chat-machine').value, 'gpu-box');
  assert.ok(byId(win, 'model-dropdown').classList.contains('open'));
  assert.deepStrictEqual(listed(), ['gpu-a', 'gpu-b', 'gpu-c']);
  assert.strictEqual(label(win), 'gpu-a');
  assert.deepStrictEqual(machinesOf(posted, from, 'getModels'), ['gpu-box']);
  // gpu-box's answer to that request repaints the open list; the row
  // the keyboard is on stays the one Enter picks.
  const search = byId(win, 'model-search');
  const key = k =>
    search.dispatchEvent(new win.KeyboardEvent('keydown', {key: k, bubbles: true}));
  key('ArrowDown');
  key('ArrowDown');
  gpuModels(win, 'gpu-a', GPU_MODELS.slice(0, 2));
  assert.deepStrictEqual(listed(), ['gpu-a', 'gpu-b']);
  const sel = win.document.querySelector('#model-list .model-item.sel');
  assert.strictEqual(sel.textContent.replace(/\u200e/g, '').slice(0, 5), 'gpu-b');
  key('Enter');
  assert.strictEqual(label(win), 'gpu-b');
  // A highlight the user left with Escape is gone when the list opens
  // again: Enter there does not pick it.
  click(win, byId(win, 'model-btn'));
  key('ArrowDown');
  key('ArrowDown');
  key('Escape');
  assert.ok(!byId(win, 'model-dropdown').classList.contains('open'));
  click(win, byId(win, 'model-btn'));
  assert.strictEqual(win.document.querySelector('#model-list .model-item.sel'), null);
  const first = listed()[0];
  key('Enter');
  assert.strictEqual(label(win), first);
  win.close();
});

test("a machine's new default moves its chats that have no model of their own", () => {
  // Both machines list a model of the same name.
  const both = {name: 'claude-opus-5', inp: 5, out: 25, uses: 0, vendor: 'anthropic'};
  const laptopList = LAPTOP_MODELS.concat([both]);
  const gpuList = GPU_MODELS.concat([both]);
  const {win, posted} = pickerPage();
  const api = win._testApi;
  // A chat on this machine (it shows a task) whose model, this
  // machine's default, is that name.
  const onLaptop = api.getActiveTabId();
  send(win, {type: 'models', models: laptopList, selected: both.name});
  send(win, {
    type: 'task_events',
    events: [],
    task: 'local job',
    tabId: onLaptop,
    chat_id: 'chat-local',
  });
  assert.strictEqual(label(win), both.name);

  // New chats on gpu-box: one is left on gpu-box's default (gpu-a),
  // one is given the shared name, which moves no default: one more
  // chat shows gpu-a.
  api.createNewTab();
  const follower = api.getActiveTabId();
  pickMachine(win, 'gpu-box');
  gpuModels(win, 'gpu-a', gpuList);
  api.createNewTab();
  const ownModel = api.getActiveTabId();
  pick(win, both.name);
  api.createNewTab();
  assert.strictEqual(label(win), 'gpu-a');

  // Another surface makes gpu-c gpu-box's default.
  gpuModels(win, 'gpu-c', gpuList);
  assert.strictEqual(label(win), 'gpu-c', 'the shown tab followed it');
  api.switchToTab(follower);
  assert.strictEqual(label(win), 'gpu-c', 'so did a hidden one');
  api.switchToTab(ownModel);
  assert.strictEqual(label(win), both.name, 'a chat given a model kept it');
  const from = posted.length;
  api.switchToTab(onLaptop);
  assert.strictEqual(label(win), both.name, "this machine's default did not move");
  assert.deepStrictEqual(offered(win), ['laptop-a', 'laptop-b', both.name]);
  assert.deepStrictEqual(machinesOf(posted, from, 'getModels'), ['(none)']);

  // A reply naming no default moves no tab and keeps the default known.
  api.switchToTab(follower);
  gpuModels(win, '', gpuList.slice(0, 2));
  assert.strictEqual(label(win), 'gpu-c');
  assert.deepStrictEqual(offered(win), ['gpu-a', 'gpu-b']);
  api.createNewTab();
  pickMachine(win, '');
  pickMachine(win, 'gpu-box');
  assert.strictEqual(label(win), 'gpu-c', "a chat moved to gpu-box takes its default");
  win.close();
});

test("an agent's model stays with the machine its task runs on", () => {
  const {win} = pickerPage();
  const tabId = win._testApi.getActiveTabId();
  // The daemon bound the tab to gpu-box (its task runs there).
  send(win, {type: 'tabMachine', tabId: tabId, machine: 'gpu-box'});
  assert.strictEqual(byId(win, 'chat-machine').value, 'gpu-box');
  gpuModels(win, 'gpu-a');
  assert.strictEqual(label(win), 'gpu-a');
  send(win, {type: 'modelPick', tabId: tabId, model: 'gpu-b', source: 'agent'});
  assert.strictEqual(label(win), 'gpu-b');

  // The drop-down moves to this machine (the chat's next task): the
  // picker shows this machine's default, and gpu-box's agent news no
  // longer repaints it.
  pickMachine(win, '');
  assert.strictEqual(label(win), 'laptop-a');
  send(win, {type: 'modelPick', tabId: tabId, model: 'gpu-c', source: 'agent'});
  assert.strictEqual(label(win), 'laptop-a');
  send(win, {type: 'modelPick', tabId: tabId, model: 'gpu-a', source: 'restore'});
  assert.strictEqual(label(win), 'laptop-a');

  // Back on gpu-box the agent's news counts again.
  pickMachine(win, 'gpu-box');
  assert.strictEqual(label(win), 'gpu-a');
  send(win, {type: 'modelPick', tabId: tabId, model: 'gpu-c', source: 'agent'});
  assert.strictEqual(label(win), 'gpu-c');
  win.close();
});

test("a hand pick belongs to its machine: on the next machine the chat runs on that machine's default", () => {
  const {win} = pickerPage();
  const tabId = win._testApi.getActiveTabId();
  pick(win, 'laptop-b');
  // The tab's task goes to gpu-box: the picker takes that machine's
  // default, and goes back to it when an agent's override ends there,
  // whatever model the restore names.
  send(win, {type: 'tabMachine', tabId: tabId, machine: 'gpu-box'});
  gpuModels(win, 'gpu-a');
  assert.strictEqual(label(win), 'gpu-a');
  send(win, {type: 'modelPick', tabId: tabId, model: 'gpu-b', source: 'agent'});
  assert.strictEqual(label(win), 'gpu-b');
  send(win, {type: 'modelPick', tabId: tabId, model: 'gpu-c', source: 'restore'});
  assert.strictEqual(label(win), 'gpu-a');
  win.close();
});

test("a reconnect asks the picked machine's models again", () => {
  const {win, posted} = pickerPage();
  pickMachine(win, 'gpu-box');
  gpuModels(win, 'gpu-a');
  send(win, {type: 'daemonStatus', connected: false, reconnecting: true});
  // Moves while the daemon is away ask nothing (the request would be
  // lost); the picker shows what it last knew of each machine.
  let from = posted.length;
  pickMachine(win, '');
  assert.strictEqual(label(win), 'laptop-a');
  pickMachine(win, 'gpu-box');
  assert.strictEqual(label(win), 'gpu-a');
  assert.deepStrictEqual(machinesOf(posted, from, 'getModels'), []);
  from = posted.length;
  send(win, {type: 'daemonStatus', connected: true});
  assert.deepStrictEqual(machinesOf(posted, from, 'getModels'), ['gpu-box']);

  // On this machine the daemon's `ready` fan-out brings the list.
  pickMachine(win, '');
  send(win, {type: 'daemonStatus', connected: false, reconnecting: true});
  from = posted.length;
  send(win, {type: 'daemonStatus', connected: true});
  assert.deepStrictEqual(machinesOf(posted, from, 'getModels'), []);
  win.close();
});

/** The custom-model boxes: [model name, endpoint, Save's display]. */
function boxes(win) {
  return [
    byId(win, 'cfg-custom-model-name').value,
    byId(win, 'cfg-custom-endpoint').value,
    byId(win, 'custom-model-save-btn').style.display,
  ];
}

test('the open settings sheet follows the drop-down, saving its edits where they were made', () => {
  const {win, posted} = pickerPage();
  let from = posted.length;
  openSettings(win);
  assert.deepStrictEqual(machinesOf(posted, from, 'getConfig'), ['(none)']);
  send(win, {
    type: 'configData',
    config: {max_budget: 3},
    apiKeys: {},
    machine: 'laptop',
  });
  assert.strictEqual(byId(win, 'cfg-max-budget').value, '3');
  edit(win, 'cfg-max-budget', '5');

  // The move saves this daemon's edit, then loads gpu-box's settings.
  from = posted.length;
  pickMachine(win, 'gpu-box');
  let saved = ofType(posted.slice(from), 'saveConfig');
  assert.deepStrictEqual(
    saved.map(m => [m.machine, m.config.max_budget]),
    [[undefined, 5]],
  );
  assert.deepStrictEqual(machinesOf(posted, from, 'getConfig'), ['gpu-box']);
  assert.deepStrictEqual(machinesOf(posted, from, 'getMyModels'), ['gpu-box']);
  assert.strictEqual(byId(win, 'settings-machine').textContent, 'Settings of gpu-box');
  assert.strictEqual(byId(win, 'cfg-max-budget').value, '', "no laptop value on show");
  send(win, {
    type: 'configData',
    forwarded: true,
    machine: 'gpu-box',
    config: {max_budget: 42},
    apiKeys: {},
  });
  assert.strictEqual(byId(win, 'cfg-max-budget').value, '42');

  // A repaint that leaves the machine where it is reloads nothing.
  from = posted.length;
  pickMachine(win, 'gpu-box');
  assert.deepStrictEqual(machinesOf(posted, from, 'getConfig'), []);
  assert.deepStrictEqual(ofType(posted.slice(from), 'saveConfig'), []);

  // Back to this machine: the gpu-box edit goes to gpu-box.
  edit(win, 'cfg-max-budget', '43');
  from = posted.length;
  pickMachine(win, '');
  saved = ofType(posted.slice(from), 'saveConfig');
  assert.deepStrictEqual(
    saved.map(m => [m.machine, m.config.max_budget]),
    [['gpu-box', 43]],
  );
  assert.deepStrictEqual(machinesOf(posted, from, 'getConfig'), ['(none)']);
  assert.strictEqual(byId(win, 'settings-machine').hidden, true);

  // A closed sheet follows nothing.
  click(win, byId(win, 'settings-panel-close'));
  from = posted.length;
  pickMachine(win, 'gpu-box');
  assert.deepStrictEqual(machinesOf(posted, from, 'getConfig'), []);
  win.close();
});

test('the move drops an unsaved custom-model edit and the update status first', () => {
  const {win, posted} = pickerPage();
  openSettings(win);
  send(win, {type: 'configData', config: {}, apiKeys: {}, machine: 'laptop'});
  send(win, {
    type: 'myModelsData',
    models: [{name: 'm', endpoint: 'http://model/v1', api_key: '', headers: ''}],
  });
  edit(win, 'cfg-custom-endpoint', 'http://typed/v1');
  click(win, win.document.querySelector('.custom-model-edit-btn'));
  assert.strictEqual(byId(win, 'cfg-custom-endpoint').value, 'http://model/v1');
  click(win, byId(win, 'cfg-update-btn'));
  const status = byId(win, 'settings-update-status');
  assert.strictEqual(status.textContent, 'Updating…');

  pickMachine(win, 'gpu-box');
  assert.strictEqual(
    lastMsg(posted, 'saveConfig').config.custom_endpoint,
    'http://typed/v1',
    "the edit's loaded endpoint is not saved as the user's",
  );
  assert.strictEqual(status.hidden, true, 'the status line is of the machine left');
  win.close();
});

test("the changes typed into a custom-model edit wait for their machine when another surface's pick moves the sheet", () => {
  const {win, posted} = pickerPage();
  openSettings(win);
  send(win, {type: 'configData', config: {}, apiKeys: {}, machine: 'laptop'});
  const model = endpoint => ({name: 'm', endpoint, api_key: '', headers: ''});
  const laptopList = {type: 'myModelsData', models: [model('http://old/v1')]};
  send(win, laptopList);
  click(win, win.document.querySelector('.custom-model-edit-btn'));
  edit(win, 'cfg-custom-endpoint', 'http://typed/v1');
  const from = posted.length;

  // gpu-box has a model of that name: it is not given the draft.
  send(win, {type: 'machineChanged', machine: 'gpu-box'});
  assert.deepStrictEqual(boxes(win), ['', '', 'none']);
  send(win, {
    type: 'myModelsData',
    forwarded: true,
    machine: 'gpu-box',
    models: [model('http://gpu/v1')],
  });
  assert.deepStrictEqual(boxes(win), ['', '', 'none']);

  // Back on this daemon, its list reopens the edit as it was typed:
  // also after the sheet left and came back once more before the list.
  send(win, {type: 'machineChanged', machine: ''});
  assert.deepStrictEqual(boxes(win), ['', '', 'none'], 'not before the list');
  send(win, {type: 'machineChanged', machine: 'gpu-box'});
  send(win, {type: 'machineChanged', machine: ''});
  send(win, laptopList);
  assert.deepStrictEqual(boxes(win), ['m', 'http://typed/v1', '']);
  const sent = posted.slice(from).map(m => m.type);
  assert.ok(!sent.includes('saveMyModel'), 'nothing was saved unasked');
  assert.ok(!sent.includes('saveConfig'), "nor as this daemon's endpoint");

  // Closing asks about it, as about any typed edit.
  click(win, byId(win, 'settings-panel-close'));
  assert.ok(byId(win, 'settings-panel').classList.contains('open'));

  // Moved once more and closed there, the sheet is this daemon's again
  // and its list brings the draft back unseen: a reopening for gpu-box
  // keeps it for this daemon as the move did.
  send(win, {type: 'machineChanged', machine: 'gpu-box'});
  click(win, byId(win, 'settings-panel-close'));
  assert.ok(!byId(win, 'settings-panel').classList.contains('open'));
  send(win, laptopList);
  openSettings(win);
  assert.deepStrictEqual(boxes(win), ['', '', 'none']);
  send(win, {type: 'machineChanged', machine: ''});
  send(win, laptopList);
  assert.deepStrictEqual(boxes(win), ['m', 'http://typed/v1', '']);

  // A name typed before the list came stands, so the draft waits; the
  // edit begun over it is the newer one, and the one a move keeps.
  send(win, {type: 'machineChanged', machine: 'gpu-box'});
  send(win, {type: 'machineChanged', machine: ''});
  edit(win, 'cfg-custom-model-name', 'x');
  send(win, laptopList);
  assert.deepStrictEqual(boxes(win), ['x', '', 'none']);
  click(win, win.document.querySelector('.custom-model-edit-btn'));
  edit(win, 'cfg-custom-endpoint', 'http://newer/v1');
  send(win, {type: 'machineChanged', machine: 'gpu-box'});
  send(win, {type: 'machineChanged', machine: ''});
  send(win, laptopList);
  assert.deepStrictEqual(boxes(win), ['m', 'http://newer/v1', '']);
  assert.ok(!posted.slice(from).some(m => m.type === 'saveMyModel'));

  // An Add pressed before the list came sends its own model only: no
  // list has said yet that `m` is gone, so the edit's draft still waits.
  send(win, {type: 'machineChanged', machine: 'gpu-box'});
  send(win, {type: 'machineChanged', machine: ''});
  edit(win, 'cfg-custom-model-name', 'new');
  click(win, byId(win, 'custom-model-add-btn'));
  // The Add `x` begun in the boxes before the edit (a move parked it
  // for this daemon) takes the boxes the sent one freed.
  assert.deepStrictEqual(boxes(win), ['x', '', 'none']);
  send(win, {
    type: 'myModelsData',
    models: [model('http://old/v1'), {...model(''), name: 'new'}],
  });
  assert.deepStrictEqual(boxes(win), ['m', 'http://newer/v1', '']);
  assert.deepStrictEqual(
    ofType(posted.slice(from), 'saveMyModel').map(m => m.name),
    ['new'],
  );
  win.close();
});

test("a save's refusal and an Add begun stay with their machine across a move", () => {
  const {win, posted} = pickerPage();
  openSettings(win);
  send(win, {type: 'configData', config: {}, apiKeys: {}, machine: 'laptop'});
  const mod = {name: 'mod', endpoint: 'http://old/v1', api_key: '', headers: ''};
  const laptopList = {type: 'myModelsData', models: [mod]};
  send(win, laptopList);

  // Saved, then refused after the sheet moved: the draft is back on return.
  click(win, win.document.querySelector('.custom-model-edit-btn'));
  edit(win, 'cfg-custom-endpoint', 'http://new/v1');
  click(win, byId(win, 'custom-model-save-btn'));
  const saved = lastMsg(posted, 'saveMyModel');
  send(win, {type: 'machineChanged', machine: 'gpu-box'});
  send(win, {type: 'error', command: 'saveMyModel', generation: saved.generation,
    text: 'could not write'});
  send(win, {type: 'machineChanged', machine: ''});
  send(win, laptopList);
  assert.deepStrictEqual(boxes(win), ['mod', 'http://new/v1', ''],
    'BUG: the refused draft was lost with the move');
  click(win, byId(win, 'custom-model-cancel-btn'));

  // An Add begun here is not gpu-box's: its name waits for this daemon.
  edit(win, 'cfg-custom-model-name', 'laptop-draft');
  edit(win, 'cfg-custom-endpoint', 'http://draft/v1');
  send(win, {type: 'machineChanged', machine: 'gpu-box'});
  assert.deepStrictEqual(boxes(win), ['', '', 'none'], 'BUG: the name went to gpu-box');
  send(win, {type: 'myModelsData', forwarded: true, machine: 'gpu-box', models: []});
  assert.deepStrictEqual(boxes(win), ['', '', 'none']);
  send(win, {type: 'machineChanged', machine: ''});
  send(win, laptopList);
  assert.deepStrictEqual(boxes(win), ['laptop-draft', 'http://draft/v1', 'none']);
  assert.deepStrictEqual(ofType(posted, 'saveMyModel').length, 1);
  // The Add put back holds its boxes against a repaint of the settings
  // until it is sent; then the settings repaint them again.
  send(win, {type: 'configData', config: {custom_endpoint: 'http://other/v1'}, apiKeys: {}});
  assert.deepStrictEqual(boxes(win), ['laptop-draft', 'http://draft/v1', 'none'],
    'BUG: a repaint took the restored Add\u2019s endpoint');
  // Nor does an edit of a listed model cancelled over it.
  click(win, win.document.querySelector('.custom-model-edit-btn'));
  click(win, byId(win, 'custom-model-cancel-btn'));
  assert.deepStrictEqual(boxes(win), ['laptop-draft', 'http://draft/v1', 'none'],
    'BUG: a cancelled edit gave the restored Add the settings\u2019 endpoint');
  click(win, byId(win, 'custom-model-add-btn'));
  assert.strictEqual(lastMsg(posted, 'saveMyModel').endpoint, 'http://draft/v1');
  send(win, {type: 'configData', config: {custom_endpoint: 'http://other/v1'}, apiKeys: {}});
  assert.strictEqual(byId(win, 'cfg-custom-endpoint').value, 'http://other/v1');
  win.close();
});

test("a machine's list answers the saves parked with it while the sheet shows another", () => {
  const {win, posted} = pickerPage();
  openSettings(win);
  send(win, {type: 'configData', config: {}, apiKeys: {}, machine: 'laptop'});
  const mod = endpoint => ({name: 'mod', endpoint, api_key: '', headers: ''});
  send(win, {type: 'myModelsData', models: [mod('http://old/v1')]});
  click(win, win.document.querySelector('.custom-model-edit-btn'));
  edit(win, 'cfg-custom-endpoint', 'http://a/v1');
  click(win, byId(win, 'custom-model-save-btn'));
  send(win, {type: 'machineChanged', machine: 'gpu-box'});
  // This daemon's list holds the save as sent, then another surface's
  // change of the model; the connection drops before the sheet is back.
  send(win, {type: 'myModelsData', models: [mod('http://a/v1')]});
  send(win, {type: 'myModelsData', models: [mod('http://b/v1')]});
  send(win, {type: 'daemonStatus', connected: false});
  send(win, {type: 'daemonStatus', connected: true});
  send(win, {type: 'machineChanged', machine: ''});
  send(win, {type: 'myModelsData', models: [mod('http://b/v1')]});
  assert.deepStrictEqual(
    [byId(win, 'cfg-custom-model-name').value, byId(win, 'custom-model-save-btn').style.display],
    ['', 'none'], 'BUG: the landed save came back as a refused edit');
  assert.strictEqual(ofType(posted, 'saveMyModel').length, 1);

  // An edit never sent is no save: a list that happens to hold its
  // values while the sheet is away answers nothing, and it comes back.
  click(win, win.document.querySelector('.custom-model-edit-btn'));
  edit(win, 'cfg-custom-endpoint', 'http://c/v1');
  send(win, {type: 'machineChanged', machine: 'gpu-box'});
  send(win, {type: 'myModelsData', models: [mod('http://c/v1')]});
  send(win, {type: 'myModelsData', models: [mod('http://d/v1')]});
  send(win, {type: 'machineChanged', machine: ''});
  send(win, {type: 'myModelsData', models: [mod('http://d/v1')]});
  assert.deepStrictEqual(
    [byId(win, 'cfg-custom-model-name').value, byId(win, 'cfg-custom-endpoint').value],
    ['mod', 'http://c/v1'], 'BUG: the unsent edit was taken for answered');
  assert.strictEqual(ofType(posted, 'saveMyModel').length, 1);
  win.close();
});

test("a task for a registered machine runs with that machine's web-tools setting", () => {
  const {win, posted} = pickerPage();
  // This daemon's settings came (pickerPage): the toggle is known.
  const local = submit(win, posted, 'here');
  assert.strictEqual(local.machine, '');
  assert.strictEqual(local.useWebTools, true);
  send(win, {type: 'status', running: false});
  win._testApi.createNewTab();
  pickMachine(win, 'gpu-box');
  const remote = submit(win, posted, 'there');
  assert.strictEqual(remote.machine, 'gpu-box');
  assert.ok(!('useWebTools' in remote), 'gpu-box applies its own setting');
  win.close();
});

/** A `models` reply answering the getModels *asked*. */
function answer(win, asked, selected, models) {
  const reply = {type: 'models', models, selected};
  if (asked.machine) Object.assign(reply, {forwarded: true, machine: asked.machine});
  send(win, reply);
}

test('no model list undoes a pick, whenever it was asked for', () => {
  const {win, posted} = pickerPage();
  pickMachine(win, 'gpu-box');
  answer(win, lastMsg(posted, 'getModels'), 'gpu-a', GPU_MODELS);
  assert.strictEqual(label(win), 'gpu-a');

  // Away and back: gpu-box is asked again, and the user picks before
  // that reply comes.
  pickMachine(win, '');
  pickMachine(win, 'gpu-box');
  const asked = lastMsg(posted, 'getModels');
  assert.strictEqual(asked.machine, 'gpu-box');
  pick(win, 'gpu-b');
  answer(win, asked, 'gpu-a', GPU_MODELS.slice(0, 2));
  assert.strictEqual(label(win), 'gpu-b');
  assert.deepStrictEqual(offered(win), ['gpu-a', 'gpu-b'], 'its list still counts');

  // A list asked after the pick names gpu-box's default, which another
  // surface has changed since: the chat keeps its pick, a new chat on
  // gpu-box runs on the new default.
  pickMachine(win, '');
  pickMachine(win, 'gpu-box');
  assert.strictEqual(label(win), 'gpu-b');
  answer(win, lastMsg(posted, 'getModels'), 'gpu-c', GPU_MODELS);
  assert.strictEqual(label(win), 'gpu-b');
  const picked = win._testApi.getActiveTabId();
  win._testApi.createNewTab();
  assert.strictEqual(label(win), 'gpu-c');
  win._testApi.switchToTab(picked);

  // This machine too: a pick made while its list is on the way stands,
  // and so it does when a list nobody asked for comes (this daemon's
  // own, after a settings save).
  pickMachine(win, '');
  const local = lastMsg(posted, 'getModels');
  assert.ok(!('machine' in local));
  pick(win, 'laptop-b');
  answer(win, local, 'laptop-a', LAPTOP_MODELS);
  assert.strictEqual(label(win), 'laptop-b');
  send(win, {type: 'models', models: LAPTOP_MODELS, selected: 'laptop-a'});
  assert.strictEqual(label(win), 'laptop-b');
  assert.strictEqual(submit(win, posted, 'go').model, 'laptop-b');
  win.close();
});

test("saving a machine's settings asks for its models again", () => {
  const {win, posted} = pickerPage();
  const saveAndAsk = from =>
    posted
      .slice(from)
      .filter(m => m.type === 'saveConfig' || m.type === 'getModels')
      .map(m => m.type + ':' + (m.machine || ''));
  pickMachine(win, 'gpu-box');
  openSettings(win);
  send(win, {
    type: 'configData',
    forwarded: true,
    machine: 'gpu-box',
    config: {max_budget: 42},
    apiKeys: {},
  });
  edit(win, 'cfg-max-budget', '43');
  let from = posted.length;
  click(win, byId(win, 'settings-panel-close'));
  assert.deepStrictEqual(saveAndAsk(from), ['saveConfig:gpu-box', 'getModels:gpu-box']);

  // This daemon answers its own save with its list: nothing more.
  pickMachine(win, '');
  openSettings(win);
  send(win, {type: 'configData', config: {max_budget: 3}, apiKeys: {}, machine: 'laptop'});
  edit(win, 'cfg-max-budget', '4');
  from = posted.length;
  click(win, byId(win, 'settings-panel-close'));
  assert.deepStrictEqual(saveAndAsk(from), ['saveConfig:']);

  // A move saves the edit to the machine left behind; the picker shows
  // the new machine and asks for that one's list only.
  pickMachine(win, 'gpu-box');
  openSettings(win);
  send(win, {
    type: 'configData',
    forwarded: true,
    machine: 'gpu-box',
    config: {max_budget: 43},
    apiKeys: {},
  });
  edit(win, 'cfg-max-budget', '44');
  from = posted.length;
  pickMachine(win, '');
  assert.deepStrictEqual(saveAndAsk(from), ['getModels:', 'saveConfig:gpu-box']);
  win.close();
});

test("a machine's sheet shows and saves that machine's default model, among its models", () => {
  const {win, posted} = pickerPage();
  const field = byId(win, 'cfg-default-model');
  /** The models the open list of the sheet's "Default model" offers. */
  const listed = () =>
    Array.from(
      win.document.querySelectorAll('#model-list .model-item-name'),
      el => el.textContent.replace(/\u200e/g, ''),
    );
  pickMachine(win, 'gpu-box');
  openSettings(win);
  // gpu-box has yet to tell its models: the button names none and its
  // list is empty.  The list that comes fills both.
  assert.strictEqual(field.dataset.value, '');
  click(win, field);
  assert.deepStrictEqual(listed(), []);
  gpuModels(win, 'gpu-a');
  assert.deepStrictEqual(listed(), ['gpu-a', 'gpu-b', 'gpu-c']);
  assert.strictEqual(field.dataset.value, 'gpu-a');
  // This daemon's list is not this sheet's.
  send(win, {type: 'models', models: LAPTOP_MODELS, selected: 'laptop-b'});
  assert.deepStrictEqual(listed(), ['gpu-a', 'gpu-b', 'gpu-c']);
  assert.strictEqual(field.dataset.value, 'gpu-a');

  // A pick is saved on gpu-box when the sheet closes, with the budget
  // typed there, and gpu-box's list is asked again.
  click(win, win.document.querySelectorAll('#model-list .model-item')[1]);
  assert.strictEqual(field.dataset.value, 'gpu-b');
  edit(win, 'cfg-max-budget', '9');
  const from = posted.length;
  click(win, byId(win, 'settings-panel-close'));
  assert.deepStrictEqual(
    ofType(posted.slice(from), 'saveConfig').map(m => [
      m.machine,
      JSON.stringify(m.config),
    ]),
    [['gpu-box', '{"default_model":"gpu-b","max_budget":9}']],
  );
  assert.deepStrictEqual(machinesOf(posted, from, 'getModels'), ['gpu-box']);
  // Closed, the sheet is this daemon's again.  gpu-box's new default
  // is the model of its chat, which has none of its own.
  assert.strictEqual(field.dataset.value, 'laptop-b');
  gpuModels(win, 'gpu-b');
  assert.strictEqual(label(win), 'gpu-b');
  assert.strictEqual(field.dataset.value, 'laptop-b');
  // A default gpu-box did not adopt is told, the sheet closed or not.
  const refusal = () =>
    win.document.querySelector(
      '.kiss-notification[data-notification-id="settings-machine-error"]',
    );
  assert.strictEqual(refusal(), null);
  send(win, {
    type: 'configData',
    forwarded: true,
    machine: 'gpu-box',
    config: {max_budget: 9},
    apiKeys: {},
    notice: 'No model is available under the name "gpu-z".',
  });
  assert.ok(
    refusal().textContent.includes(
      'gpu-box: No model is available under the name "gpu-z".',
    ),
    refusal().textContent,
  );
  win.close();
});

test("a hidden tab bound to a machine shows its agent's model when brought forward", () => {
  const {win} = pickerPage();
  const api = win._testApi;
  const hidden = api.getActiveTabId();
  api.createNewTab();
  // Another surface ran the hidden tab's task on gpu-box; its agent
  // switched models.
  send(win, {type: 'tabMachine', tabId: hidden, machine: 'gpu-box'});
  send(win, {type: 'modelPick', tabId: hidden, model: 'gpu-b', source: 'agent'});
  assert.strictEqual(label(win), 'laptop-a', 'the shown tab is untouched');
  api.switchToTab(hidden);
  assert.strictEqual(byId(win, 'chat-machine').value, 'gpu-box');
  assert.strictEqual(label(win), 'gpu-b');
  gpuModels(win, 'gpu-a');
  assert.strictEqual(label(win), 'gpu-b', 'the override stays on show');
  // The override ends: the chat's own model there, gpu-box's default.
  send(win, {type: 'modelPick', tabId: hidden, model: 'gpu-c', source: 'restore'});
  assert.strictEqual(label(win), 'gpu-a');
  win.close();
});

test("a file tab's settings and picker stay on the machine the file is on", () => {
  const {win, posted} = pickerPage();
  pickMachine(win, 'gpu-box');
  gpuModels(win, 'gpu-a');
  const from = posted.length;
  send(win, {
    type: 'fileContent',
    path: '/gpu/notes.txt',
    name: 'notes.txt',
    content: 'hi',
    machine: 'gpu-box',
  });
  const file = win._testApi.openTabs().find(t => t.isContentTab);
  assert.strictEqual(file.ownerBrowseMachine, 'gpu-box');
  win._testApi.switchToTab(file.id);
  assert.strictEqual(win._testApi.getActiveTabId(), file.id);
  assert.deepStrictEqual(machinesOf(posted, from, 'getModels'), [], 'no needless ask');
  openSettings(win);
  assert.deepStrictEqual(machinesOf(posted, from, 'getConfig'), ['gpu-box']);
  assert.strictEqual(byId(win, 'settings-machine').textContent, 'Settings of gpu-box');
  win.close();
});

report('machineScopedPicker');
