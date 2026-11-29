// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// The model picker belongs to the user. Each tab shows the model of its chat
// (the one the user picked for it, else the default: chatModelRule.test.js),
// and a task launched there runs with that model.
//
// The one exception is a live agent: while a task is running, an agent may
// call `set_model` on itself, and the tabs watching that task show what it is
// actually running -- but only for as long as it runs, and without ever
// overwriting the chat's own model underneath. When the task ends that model
// comes straight back, whatever model the daemon's hand-back names.
//
// This file drives those rules through the real page: media/chat.html plus
// media/main.js in jsdom, fed the same `models`, `modelPick` and `status`
// events the daemon emits.

'use strict';

const assert = require('assert');
const {
  makePage: makeChatPage,
  send,
  stubRaf,
  clickTab,
  twoTabs,
} = require('./simplify2_harness');

const USER_MODEL = 'claude-opus-5';
const AGENT_MODEL = 'gpt-5.6-sol';
const OTHER_MODEL = 'gemini-3.5-flash';

const MODEL_LIST = [
  {name: USER_MODEL, inp: 5, out: 25, uses: 3, vendor: 'anthropic'},
  {name: AGENT_MODEL, inp: 2, out: 8, uses: 0, vendor: 'openai'},
  {name: OTHER_MODEL, inp: 1, out: 4, uses: 0, vendor: 'google'},
];

function makePage() {
  return makeChatPage({
    modelName: USER_MODEL,
    beforeScripts: stubRaf,
    sourceUrl: 'modelpick-main.js',
  });
}

function label(win) {
  // Strip the U+200E marks refreshModelLabel adds for the pill's
  // leading-truncation (RTL line) rendering.
  return win.document
    .getElementById('model-name')
    .textContent.replace(/\u200e/g, '');
}

/** Deliver the daemon's model list with `selected` as its default model. */
function sendModels(win, selected) {
  send(win, {type: 'models', models: MODEL_LIST, selected: selected});
}

/** Open the picker and click *model*. */
function pickFromDropdown(win, model) {
  win.document
    .getElementById('model-btn')
    .dispatchEvent(new win.MouseEvent('click', {bubbles: true}));
  const items = Array.from(
    win.document.querySelectorAll('#model-list .model-item'),
  );
  const wanted = items.find(
    el => el.textContent.replace(/\u200e/g, '').indexOf(model) === 0,
  );
  assert.ok(wanted, 'the model list must offer ' + model);
  wanted.dispatchEvent(new win.MouseEvent('click', {bubbles: true}));
}

/** Submit a prompt and return the `submit` message the page posted. */
function submit(win, posted, text) {
  const inp = win.document.getElementById('task-input');
  inp.value = text;
  win.document
    .getElementById('send-btn')
    .dispatchEvent(new win.MouseEvent('click', {bubbles: true}));
  const sent = posted.filter(m => m && m.type === 'submit');
  assert.ok(sent.length > 0, 'no submit message was posted');
  return sent[sent.length - 1];
}

const {test, report} = require('./ui_antipattern_harness').makeRunner();

// ---------------------------------------------------------------------------
// The user's pick
// ---------------------------------------------------------------------------

test('the picker shows the default model the daemon reports', () => {
  const {win} = makePage();

  sendModels(win, OTHER_MODEL);

  assert.strictEqual(label(win), OTHER_MODEL);
  win.close();
});

test('a refresh re-sending the default keeps each tab on its model', () => {
  const {win, posted} = makePage();
  sendModels(win, USER_MODEL);
  const {first, second} = twoTabs(win);

  // The user gives the tab on screen its own model, which changes no
  // default; a reconnect re-sends the daemon's list and its default.
  pickFromDropdown(win, OTHER_MODEL);
  sendModels(win, USER_MODEL);

  assert.strictEqual(
    label(win),
    OTHER_MODEL,
    'the re-sent default does not replace the model this tab was given',
  );
  const msg = submit(win, posted, 'go');
  assert.strictEqual(
    msg.model,
    OTHER_MODEL,
    'and the task must still run with it',
  );
  clickTab(win, first);
  assert.strictEqual(
    label(win),
    USER_MODEL,
    'the other tab keeps the model it already had',
  );
  clickTab(win, second);
  win.close();
});

test('picking a model from the dropdown tells the daemon and shows it', () => {
  const {win, posted} = makePage();
  sendModels(win, USER_MODEL);

  pickFromDropdown(win, OTHER_MODEL);

  assert.strictEqual(label(win), OTHER_MODEL);
  const sel = posted.filter(m => m && m.type === 'selectModel');
  assert.strictEqual(sel.length, 1, 'exactly one selectModel must be sent');
  assert.strictEqual(sel[0].model, OTHER_MODEL);
  win.close();
});

// ---------------------------------------------------------------------------
// The agent's override
// ---------------------------------------------------------------------------

test('a running agent model is shown in the tab running it', () => {
  const {win} = makePage();
  sendModels(win, USER_MODEL);
  const tabId = win._testApi.getActiveTabId();

  send(win, {type: 'status', running: true, tabId: tabId});
  send(win, {
    type: 'modelPick',
    model: AGENT_MODEL,
    source: 'agent',
    tabId: tabId,
  });

  assert.strictEqual(label(win), AGENT_MODEL);
  // The daemon repeats the running status on a replay: the override stays.
  send(win, {type: 'status', running: true, tabId: tabId});
  assert.strictEqual(label(win), AGENT_MODEL);
  win.close();
});

test('an agent override never leaks into another tab', () => {
  const {win} = makePage();
  sendModels(win, USER_MODEL);
  const {first, second} = twoTabs(win);

  send(win, {
    type: 'modelPick',
    model: AGENT_MODEL,
    source: 'agent',
    tabId: first,
  });

  assert.strictEqual(
    label(win),
    USER_MODEL,
    'the tab on screen is not the one running the agent',
  );
  clickTab(win, first);
  assert.strictEqual(
    label(win),
    AGENT_MODEL,
    'switching to the running tab must show what its agent is running',
  );
  clickTab(win, second);
  assert.strictEqual(label(win), USER_MODEL, 'and switching back undoes it');
  win.close();
});

test('the agent override is display only: a submit still uses the user model', () => {
  const {win, posted} = makePage();
  sendModels(win, USER_MODEL);
  const tabId = win._testApi.getActiveTabId();

  send(win, {
    type: 'modelPick',
    model: AGENT_MODEL,
    source: 'agent',
    tabId: tabId,
  });
  send(win, {type: 'status', running: false, tabId: tabId});
  const msg = submit(win, posted, 'do a thing');

  assert.strictEqual(
    msg.model,
    USER_MODEL,
    'the next task must run with the model the USER picked',
  );
  win.close();
});

test('a model list refresh does not blank a live agent override', () => {
  const {win} = makePage();
  sendModels(win, USER_MODEL);
  const tabId = win._testApi.getActiveTabId();
  send(win, {
    type: 'modelPick',
    model: AGENT_MODEL,
    source: 'agent',
    tabId: tabId,
  });

  // Any window reconnecting re-requests the list; the reply must not
  // yank the label away from the agent that is still running.
  sendModels(win, USER_MODEL);

  assert.strictEqual(label(win), AGENT_MODEL);
  win.close();
});

test('picking a model by hand beats a live agent override', () => {
  const {win} = makePage();
  sendModels(win, USER_MODEL);
  const tabId = win._testApi.getActiveTabId();
  send(win, {
    type: 'modelPick',
    model: AGENT_MODEL,
    source: 'agent',
    tabId: tabId,
  });

  pickFromDropdown(win, OTHER_MODEL);

  assert.strictEqual(label(win), OTHER_MODEL);
  win.close();
});

// ---------------------------------------------------------------------------
// Handing the picker back
// ---------------------------------------------------------------------------

test('the finished task hands the picker back to the user', () => {
  const {win} = makePage();
  sendModels(win, USER_MODEL);
  const tabId = win._testApi.getActiveTabId();
  send(win, {type: 'status', running: true, tabId: tabId});
  send(win, {
    type: 'modelPick',
    model: AGENT_MODEL,
    source: 'agent',
    tabId: tabId,
  });

  send(win, {
    type: 'modelPick',
    model: USER_MODEL,
    source: 'restore',
    tabId: tabId,
  });

  assert.strictEqual(label(win), USER_MODEL);
  win.close();
});

test('a task that dies without a restore still hands the picker back', () => {
  const {win} = makePage();
  sendModels(win, USER_MODEL);
  const tabId = win._testApi.getActiveTabId();
  send(win, {type: 'status', running: true, tabId: tabId});
  send(win, {
    type: 'modelPick',
    model: AGENT_MODEL,
    source: 'agent',
    tabId: tabId,
  });

  // A killed daemon sends the stop but never the restore.
  send(win, {type: 'status', running: false, tabId: tabId});

  assert.strictEqual(label(win), USER_MODEL);
  win.close();
});

test('a background tab whose task dies gets the user model back too', () => {
  const {win} = makePage();
  sendModels(win, USER_MODEL);
  const {first} = twoTabs(win);
  send(win, {
    type: 'modelPick',
    model: AGENT_MODEL,
    source: 'agent',
    tabId: first,
  });

  send(win, {type: 'status', running: false, tabId: first});

  clickTab(win, first);
  assert.strictEqual(label(win), USER_MODEL);
  win.close();
});

test('a task ending in a background tab leaves the override on screen', () => {
  const {win} = makePage();
  sendModels(win, USER_MODEL);
  const {first, second} = twoTabs(win);
  send(win, {
    type: 'modelPick',
    model: AGENT_MODEL,
    source: 'agent',
    tabId: second,
  });

  send(win, {type: 'status', running: false, tabId: first});

  assert.strictEqual(label(win), AGENT_MODEL);
  win.close();
});

// A restore ends the override; the model it names is not taken for a
// pick.  The picker goes back to the chat's own model as this window
// knows it, and a chat nobody picked a model for keeps following the
// default.
test("a restore hands back the chat's own model, whatever model it names", () => {
  const {win, posted} = makePage();
  sendModels(win, USER_MODEL);
  const tabId = win._testApi.getActiveTabId();
  send(win, {
    type: 'modelPick',
    model: AGENT_MODEL,
    source: 'agent',
    tabId: tabId,
  });

  send(win, {
    type: 'modelPick',
    model: AGENT_MODEL,
    source: 'restore',
    tabId: tabId,
  });

  assert.strictEqual(label(win), USER_MODEL);
  assert.strictEqual(submit(win, posted, 'next task').model, USER_MODEL);
  sendModels(win, OTHER_MODEL);
  assert.strictEqual(label(win), OTHER_MODEL, 'the default is still followed');
  win.close();
});

test('a background tab whose task ends is restored too', () => {
  const {win} = makePage();
  sendModels(win, USER_MODEL);
  const {first, second} = twoTabs(win);
  send(win, {
    type: 'modelPick',
    model: AGENT_MODEL,
    source: 'agent',
    tabId: first,
  });

  send(win, {
    type: 'modelPick',
    model: USER_MODEL,
    source: 'restore',
    tabId: first,
  });

  clickTab(win, first);
  assert.strictEqual(label(win), USER_MODEL);
  clickTab(win, second);
  win.close();
});

test('a restore older than a hand pick hands back the pick', () => {
  const {win, posted} = makePage();
  sendModels(win, USER_MODEL);
  const tabId = win._testApi.getActiveTabId();
  send(win, {type: 'status', running: true, tabId: tabId});

  // The user picks while the task runs; the agent then switches again
  // and the task ends with a restore computed before the pick arrived.
  pickFromDropdown(win, OTHER_MODEL);
  send(win, {
    type: 'modelPick',
    model: AGENT_MODEL,
    source: 'agent',
    tabId: tabId,
  });
  assert.strictEqual(label(win), AGENT_MODEL);
  send(win, {type: 'status', running: false, tabId: tabId});
  send(win, {
    type: 'modelPick',
    model: USER_MODEL,
    source: 'restore',
    tabId: tabId,
  });

  assert.strictEqual(label(win), OTHER_MODEL, 'the pick is shown again');
  assert.strictEqual(
    submit(win, posted, 'next task').model,
    OTHER_MODEL,
    'the next task runs with the pick',
  );
  win.close();
});

test('a background tab keeps its hand pick over an older restore', () => {
  const {win} = makePage();
  sendModels(win, USER_MODEL);
  const {first, second} = twoTabs(win);
  clickTab(win, first);
  pickFromDropdown(win, OTHER_MODEL);
  clickTab(win, second);

  send(win, {
    type: 'modelPick',
    model: USER_MODEL,
    source: 'restore',
    tabId: first,
  });

  assert.strictEqual(label(win), USER_MODEL, 'the other tab is untouched');
  clickTab(win, first);
  assert.strictEqual(label(win), OTHER_MODEL);
  win.close();
});

test('an open dropdown keeps its filter and its tick when the agent switches', () => {
  const {win} = makePage();
  sendModels(win, USER_MODEL);
  const tabId = win._testApi.getActiveTabId();

  // The user is browsing the picker, filtered, when the agent switches.
  win.document
    .getElementById('model-btn')
    .dispatchEvent(new win.MouseEvent('click', {bubbles: true}));
  // 'o' keeps the user's and the agent's model and hides OTHER_MODEL.
  const search = win.document.getElementById('model-search');
  search.value = 'o';
  search.dispatchEvent(new win.Event('input', {bubbles: true}));
  send(win, {
    type: 'modelPick',
    model: AGENT_MODEL,
    source: 'agent',
    tabId: tabId,
  });

  assert.strictEqual(label(win), AGENT_MODEL);
  const items = Array.from(
    win.document.querySelectorAll('#model-list .model-item'),
  );
  const shown = items.map(el =>
    el.firstChild.textContent.replace(/\u200e/g, ''),
  );
  assert.deepStrictEqual(
    shown,
    [USER_MODEL, AGENT_MODEL],
    `the typed filter must survive the switch; got ${JSON.stringify(shown)}`,
  );
  // The tick marks the user's own pick (what a click sets and the next
  // submit runs with); only the pill shows the agent's override.
  assert.deepStrictEqual(
    items.map(el => el.classList.contains('active')),
    [true, false],
    'the tick must stay on the model the user picked',
  );
  // The hand-back names the other listed model: the pill shows the
  // chat's own model again and the list stays as the user left it, the
  // tick included.
  send(win, {
    type: 'modelPick',
    model: AGENT_MODEL,
    source: 'restore',
    tabId: tabId,
  });
  assert.strictEqual(label(win), USER_MODEL);
  const after = Array.from(
    win.document.querySelectorAll('#model-list .model-item'),
  );
  assert.deepStrictEqual(
    after.map(el => [
      el.firstChild.textContent.replace(/\u200e/g, ''),
      el.classList.contains('active'),
    ]),
    [
      [USER_MODEL, true],
      [AGENT_MODEL, false],
    ],
    'the model a restore names is not the chat’s model',
  );
  win.close();
});

test('a reconnect drops an override that may already be stale', () => {
  const {win} = makePage();
  sendModels(win, USER_MODEL);
  const tabId = win._testApi.getActiveTabId();
  send(win, {type: 'status', running: true, tabId: tabId});
  send(win, {
    type: 'modelPick',
    model: AGENT_MODEL,
    source: 'agent',
    tabId: tabId,
  });

  // The daemon went away and came back; the hand-back may have been
  // sent while this window was not listening.
  send(win, {type: 'daemonStatus', connected: false});
  send(win, {type: 'daemonStatus', connected: true});

  assert.strictEqual(label(win), USER_MODEL);
  win.close();
});

test('a modelPick with no model is ignored', () => {
  const {win} = makePage();
  sendModels(win, USER_MODEL);
  const tabId = win._testApi.getActiveTabId();
  send(win, {
    type: 'modelPick',
    model: AGENT_MODEL,
    source: 'agent',
    tabId: tabId,
  });

  // Neither kind touches the live override it names no model for.
  send(win, {type: 'modelPick', model: '', source: 'agent', tabId: tabId});
  assert.strictEqual(label(win), AGENT_MODEL);
  send(win, {type: 'modelPick', model: '', source: 'restore', tabId: tabId});
  assert.strictEqual(label(win), AGENT_MODEL);
  win.close();
});

report('modelPickerAgentOverride');
