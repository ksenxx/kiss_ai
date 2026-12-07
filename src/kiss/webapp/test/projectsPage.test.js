// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// End-to-end (jsdom) tests of Projects outside the Chats list
// (media/projects.js, media/main.js "Projects", media/chat.html):
//
// * the sidebar's Projects row, under the refresh button, opens the
//   Projects page as a tab of the chat window;
// * "New project" shows a settings panel pre-filled with the product's
//   settings: the name first, then the description, one row with the
//   max budget, the default model and the default working directory
//   (the last two one widget, the Settings sheet's), the check boxes
//   two to a row, the keys with the two subscription boxes in their
//   groups, then Cancel and Save, and a pin button in the corner;
// * Save sends what the user set, and what the project overrides
//   already; the daemon's answer closes the page, as Cancel does, and
//   takes the content window off the screen; the saved project is
//   listed under New project with its own settings over the product's;
// * a save that is out when the connection drops, or that an older
//   daemon does not know, is over, and the form of a new project takes
//   edits again;
// * a project's panel: its pin, its unsaved edits, Cancel, a refused
//   save, Delete;
// * an older daemon's refusal of the page's own getProjects is no error
//   to show;
// * "Default working directory" opens the folders under itself: the
//   panel's, the Settings sheet's and the ones selected so far, then
//   "Choose ..." and "New folder ...", which pick a folder through the
//   folder dialog, which can create one;
// * "Default model" opens the model list of the composer's picker under
//   itself; its pick travels with Save;
// * a panel that names no model or folder of its own shows the ones of
//   the Settings sheet, written out, and follows them: nothing on the
//   page says "Same as";
// * the chat header's project drop-down puts a chat in a project, and a
//   chat in a project runs in the project's default working directory,
//   whatever folder was picked for it in the header.
//
// chatFolderRule.test.js and chatModelRule.test.js cover what a
// project's default folder and default model mean for its chats.
//
// historyProjects.test.js covers the project panels of the Chats list.

'use strict';

const assert = require('assert');
const {
  makePage,
  send,
  click,
  byId,
  lastMsg,
  ofType,
  typeInto,
  sleep,
  pickMachine,
  stubDesktop,
} = require('./simplify2_harness');
const {makeRunner, all, key} = require('./ui_antipattern_harness');
const {currentDir, pick: pickWorkDir} = require('./workdir_helpers');
const {MACHINES} = require('./settings_helpers');
const {installTokenisedCss} = require('./designTokens');

const windows = [];
const {test, report} = makeRunner({windows});

const NOW = Date.now() / 1000;
// The product's settings, as the daemon's configData carries them.
const CONFIG = {
  work_dir: '/work/ws',
  recent_work_dirs: [
    {path: '/work/ws', ts: NOW},
    {path: '/work/other', ts: NOW - 60},
  ],
  max_budget: 25,
  use_web_browser: true,
  use_memory: false,
  compaction: true,
  summaries: true,
  chrome_bridge: false,
  claude_code_use_subscription: true,
  codex_use_subscription: false,
};
const KEYS = {ANTHROPIC_API_KEY: 'sk-product', GEMINI_API_KEY: ''};
// What a panel says when its save was out as the connection dropped.
const UNCONFIRMED =
  'The server connection dropped before this save was confirmed. ' +
  'Once it is back, save again if the project is not listed as you saved it.';

// This daemon's models: one picked lately, one picked often, one never.
const MODELS = [
  {name: 'base', inp: 1, out: 2, uses: 9, last: NOW - 60, vendor: 'anthropic'},
  {name: 'steady', inp: 3, out: 4, uses: 4, last: 0, vendor: 'openai'},
  {name: 'other', inp: 5, out: 6, uses: 0, last: 0, vendor: 'openai'},
];

/** A project as the daemon's `projects` event lists it. */
function project(id, name, extra) {
  return Object.assign(
    {
      id,
      name,
      description: '',
      settings: {},
      isPinned: false,
      createdAt: NOW - 1000,
      updatedAt: NOW - 1000,
    },
    extra,
  );
}

// Names the page scripts for the coverage gate (projects.coverage.js).
const SOURCE_URLS = {'main.js': 'projects-main.js', 'projects.js': 'projects-page.js'};

/**
 * A page that has the product's settings; `scripts` adds page scripts,
 * `desktop` gives it the split layout (the content pane beside the chat).
 */
function openPage(scripts = ['projects.js'], desktop = false) {
  const page = makePage({
    bodyClass: 'remote-chat',
    extraScripts: scripts,
    sourceUrl: SOURCE_URLS,
    beforeScripts: desktop ? stubDesktop : undefined,
  });
  windows.push(page.win);
  send(page.win, {type: 'configData', config: CONFIG, apiKeys: KEYS});
  return page;
}

/** The open tabs that are the Projects page. */
function projectsTabs(win) {
  return win._testApi
    .openTabs()
    .filter(t => t.isContentTab && t.title === 'Projects');
}

/** Click the sidebar's Projects row; the page's host element. */
function openProjects(win) {
  click(win, byId(win, 'projects-row'));
  return win.document.querySelector('.projects-tab-view');
}

/** The New project panel of the page in `host`. */
function newPanel(host) {
  return host.querySelector('.projects-new-slot > .project-panel');
}

/** The panel of project `id` in the list of the page in `host`. */
function panelOf(host, id) {
  return host.querySelector(
    '.projects-list > .project-panel[data-project-id="' + id + '"]',
  );
}

/** Press the button `.cls` of `panel`. */
function press(win, panel, cls) {
  click(win, panel.querySelector('.' + cls));
}

/** Type `value` into the field `selector` of `panel`. */
function fill(win, panel, selector, value) {
  typeInto(win, panel.querySelector(selector), value);
}

/** What a browser fires at a drop-down the user picked an entry of. */
function firePick(win, select) {
  select.dispatchEvent(new win.Event('input', {bubbles: true}));
  select.dispatchEvent(new win.Event('change', {bubbles: true}));
}

/** Pick the option valued `value` in `select`, as the user does. */
function pickOption(win, select, value) {
  select.value = value;
  firePick(win, select);
}

/** The labels of `select`'s options. */
function optionLabels(select) {
  return Array.from(select.options, o => o.textContent);
}

/** Tick or untick the check box of setting `key` in `panel`. */
function setBox(win, panel, key, on) {
  const box = panel.querySelector('input[data-setting="' + key + '"]');
  box.checked = on;
  box.dispatchEvent(new win.Event('change', {bubbles: true}));
}

/** The state of every check box of `panel`, by its setting. */
function boxes(panel) {
  const state = {};
  for (const box of panel.querySelectorAll('input[data-setting]')) {
    state[box.dataset.setting] = box.checked;
  }
  return state;
}

/** Plain copy of a value made in the page's realm. */
function plain(value) {
  return JSON.parse(JSON.stringify(value));
}

// The rows of a "Default working directory" list that open the folder
// dialog, the second with its New Folder row unfolded.
const CHOOSE_ROW = 'Choose ...';
const NEW_FOLDER_ROW = 'New folder ...';

/** The "Default model" button of `panel`. */
function modelButton(panel) {
  return panel.querySelector('.project-model');
}

/** The "Default working directory" button of `panel`. */
function folderButton(panel) {
  return panel.querySelector('.project-workdir');
}

/**
 * The model or the folder a "Default model" / "Default working
 * directory" button shows: its value, written out as the button's one
 * line and whole in that line's tooltip.
 */
function shown(button) {
  const line = button.querySelector('.pick-field-value');
  assert.deepStrictEqual(Array.from(button.children), [line]);
  assert.strictEqual(line.textContent, button.dataset.value);
  assert.strictEqual(line.title, button.dataset.value);
  return button.dataset.value;
}

/**
 * What the defaults row `row` of a settings form is made of, a cell at
 * a time: its label and its control -- a text box by its type, a
 * button of the shared widget by what it picks.  Such a button is
 * alone in its wrapper, which the list moves into, announces that it
 * opens one, and its cell is no <label>: a press on a row of the list
 * would press the button again.
 */
function defaultsRow(row) {
  return Array.from(row.querySelectorAll(':scope > .config-label'), cell => {
    const control = cell.querySelector('input, button');
    const label = cell.firstChild.textContent.trim();
    if (control.tagName === 'INPUT') return [label, control.type];
    assert.strictEqual(control.className.split(' ')[0], 'pick-field-btn');
    assert.strictEqual(control.parentNode.className, 'pick-field');
    assert.strictEqual(control.parentNode.parentNode, cell);
    assert.strictEqual(cell.tagName, 'DIV', label + ' is no <label>');
    assert.strictEqual(control.getAttribute('aria-haspopup'), 'true');
    assert.strictEqual(control.getAttribute('aria-label'), label);
    return [label, 'list of ' + control.dataset.kind + 's'];
  });
}

/**
 * How many cells the grid `grid` of a settings form sets side by side,
 * by the product's stylesheet (installTokenisedCss).
 */
function gridColumns(win, grid) {
  const style = win.getComputedStyle(grid);
  assert.strictEqual(style.display, 'grid');
  return style.gridTemplateColumns.match(/[\w-]+\([^)]*\)/g).length;
}

/** The labels of the check boxes of the grid `grid`, a cell at a time. */
function toggleLabels(grid) {
  return Array.from(grid.children, cell => {
    const box = cell.querySelector('input[type="checkbox"]');
    return box ? box.closest('label').textContent.trim() : '';
  });
}

/** The text of `el` without the marks that pin a model name's direction. */
function unmarked(el) {
  return el.textContent.replace(/\u200e/g, '');
}

/** The lines of the open model list: group headers, and rows with prices. */
function modelListLines(win) {
  return Array.from(byId(win, 'model-list').children, unmarked);
}

/** The rows of the open list, of models or of folders. */
function listRows(win) {
  return all(win, '#model-list .model-item');
}

/** What a row of the open list names: a model, a folder, or what it opens. */
function rowName(row) {
  return unmarked(row.querySelector('.model-item-name') || row);
}

/** Press the row of the open list that names `name`. */
function pressRow(win, name) {
  const row = listRows(win).find(r => rowName(r) === name);
  assert.ok(row, 'the list offers ' + name);
  click(win, row);
}

/** Whether the list is open under the button `under`. */
function listOpenUnder(win, under) {
  const dropdown = byId(win, 'model-dropdown');
  return (
    dropdown.classList.contains('open') && dropdown.parentNode === under.parentNode
  );
}

/** Open the list of the button `button` and press its row `name`. */
function pickIn(win, button, name) {
  click(win, button);
  assert.ok(listOpenUnder(win, button));
  pressRow(win, name);
}

test('the Projects row, under the refresh button, opens the Projects page in a tab; New project shows a panel pre-filled with the product\u2019s settings', () => {
  const {win} = openPage();
  const chatTabId = win._testApi.getActiveTabId();
  const row = byId(win, 'projects-row');
  assert.strictEqual(row.textContent, 'Projects');
  assert.ok(row.querySelector('svg'), 'the row carries its icon');
  assert.ok(
    row.previousElementSibling.contains(byId(win, 'chats-refresh-btn')),
    'the refresh button sits in the row over it',
  );
  assert.ok(
    row.nextElementSibling.classList.contains('history-search-row'),
    'the search box follows: there is no Chats row',
  );
  assert.strictEqual(projectsTabs(win).length, 0);

  const host = openProjects(win);
  assert.strictEqual(projectsTabs(win).length, 1);
  assert.strictEqual(win._testApi.getActiveTabId(), projectsTabs(win)[0].id);
  assert.notStrictEqual(host.style.display, 'none', 'the page is on screen');
  assert.ok(
    win.document.querySelector('.chat-tab.content-tab .content-tab-icon svg'),
    'the tab wears the Projects icon',
  );
  openProjects(win);
  assert.strictEqual(projectsTabs(win).length, 1, 'one Projects tab a window');

  const panel = newPanel(host);
  assert.strictEqual(
    host.querySelector('.projects-new-btn').textContent,
    'New project',
  );
  assert.ok(panel.hidden, 'no panel until New project is pressed');
  assert.ok(!host.querySelector('.projects-empty').hidden);
  const newButton = host.querySelector('.projects-new-btn');
  assert.ok(!newButton.hidden, 'the button shows while its panel is closed');
  click(win, newButton);
  assert.ok(!panel.hidden);
  assert.ok(newButton.hidden, 'the button gives way to the panel it opened');
  assert.strictEqual(
    win.document.activeElement,
    panel.querySelector('.project-name'),
    'the keyboard is in the name box',
  );

  // The rows, in order: the line that says a project is shared (a new
  // one is not: hidden), the pin (set in the corner by main.css), the
  // name, the description, the budget with the model and the folder,
  // the check boxes, the keys, then Cancel and Save.
  installTokenisedCss(win, 'main.css');
  assert.strictEqual(
    win.getComputedStyle(newButton).display,
    'none',
    'main.css takes the hidden button off the page',
  );
  const sheet = byId(win, 'settings-panel');
  const rows = Array.from(panel.children);
  const sharing = rows.shift();
  assert.ok(sharing.classList.contains('project-sharing') && sharing.hidden);
  assert.ok(rows[0].classList.contains('project-pin-btn'));
  assert.strictEqual(rows[0].getAttribute('aria-pressed'), 'false');
  assert.ok(rows[1].querySelector('input.project-name'));
  assert.ok(rows[2].querySelector('textarea.project-description'));
  // The three defaults share a row, the Settings sheet's: the model
  // and the folder are one widget.
  assert.ok(rows[3].classList.contains('config-defaults-row'));
  assert.deepStrictEqual(defaultsRow(rows[3]), [
    ['Max budget per task ($)', 'number'],
    ['Default model', 'list of models'],
    ['Default working directory', 'list of folders'],
  ]);
  const sheetRow = sheet.querySelector('.config-defaults-row');
  assert.deepStrictEqual(defaultsRow(sheetRow), defaultsRow(rows[3]));
  assert.strictEqual(gridColumns(win, rows[3]), 3, 'one row for the three');
  assert.strictEqual(gridColumns(win, sheetRow), 3);
  // The check boxes of the Settings sheet's grid, in its order, two
  // to a row: three rows.
  const sheetGrid = sheet.querySelector('.config-toggles');
  assert.ok(rows[4].classList.contains('config-toggles'));
  assert.deepStrictEqual(toggleLabels(rows[4]), [
    'Use web tools',
    'Use persistent memory',
    'Compaction',
    'Show/hide summaries',
    'Drive my Chrome',
    'Play chat send/receive sounds',
  ]);
  assert.deepStrictEqual(toggleLabels(sheetGrid), toggleLabels(rows[4]));
  assert.strictEqual(gridColumns(win, rows[4]), 2);
  assert.strictEqual(gridColumns(win, sheetGrid), 2);
  // The keys follow, in the groups of the Settings sheet; "Claude
  // Code" and "Codex" start with the box that bills a subscription.
  const keyRows = rows.filter(r => r.classList.contains('config-subpanel'));
  assert.deepStrictEqual(
    keyRows.map(r => rows.indexOf(r)),
    [6, 7, 8, 9],
    'the keys follow the check boxes',
  );
  for (const [title, setting, sheetId] of [
    [
      'Claude Code',
      'claude_code_use_subscription',
      'cfg-claude-code-use-subscription',
    ],
    ['Codex', 'codex_use_subscription', 'cfg-codex-use-subscription'],
  ]) {
    const group = keyRows.find(
      r => r.querySelector('.config-subpanel-toggle').textContent === title,
    );
    const box = group.querySelector('.config-subpanel-body').firstElementChild;
    assert.strictEqual(box.querySelector('input').dataset.setting, setting);
    const sheetBox = byId(win, sheetId);
    assert.strictEqual(
      box.textContent.trim(),
      sheetBox.closest('label').textContent.trim(),
    );
    assert.strictEqual(
      sheetBox
        .closest('.config-subpanel')
        .querySelector('.config-subpanel-toggle')
        .textContent.trim(),
      title,
      'the group the Settings sheet has the box in',
    );
  }
  assert.deepStrictEqual(
    Array.from(panel.querySelectorAll('input[data-key]'), i => i.dataset.key),
    all(win, '#settings-panel input[id^="cfg-key-"]').map(i =>
      i.id.slice('cfg-key-'.length),
    ),
    'every key field of the Settings sheet',
  );
  const actions = rows[rows.length - 1];
  assert.ok(actions.classList.contains('project-actions'));
  assert.deepStrictEqual(
    Array.from(actions.querySelectorAll('button:not([hidden])'), b =>
      b.textContent,
    ),
    ['Cancel', 'Save'],
  );

  // Pre-filled with the product's settings.
  assert.strictEqual(panel.querySelector('.project-name').value, '');
  assert.strictEqual(panel.querySelector('.project-max-budget').value, '25');
  assert.deepStrictEqual(boxes(panel), {
    use_web_browser: true,
    use_memory: false,
    compaction: true,
    summaries: true,
    chrome_bridge: false,
    victory_sound: true,
    claude_code_use_subscription: true,
    codex_use_subscription: false,
  });
  // The model and the folder are the Settings sheet's, written out.
  assert.strictEqual(shown(modelButton(panel)), 'test-model');
  assert.strictEqual(shown(byId(win, 'cfg-default-model')), 'test-model');
  assert.strictEqual(shown(folderButton(panel)), '/work/ws');
  assert.strictEqual(shown(byId(win, 'cfg-default-work-dir')), '/work/ws');
  assert.ok(!/same as/i.test(host.textContent + sheet.textContent));
  const keyBox = panel.querySelector('input[data-key="ANTHROPIC_API_KEY"]');
  assert.strictEqual(keyBox.value, 'sk-product');

  // A key box is masked and has the eye toggle of the Settings sheet's,
  // named as there; the region is plain text and has none.
  for (const input of panel.querySelectorAll('input[data-key]')) {
    const sheetId = 'cfg-key-' + input.dataset.key;
    const eye = input.parentNode.querySelector('.config-password-toggle');
    const sheetEye = win.document.getElementById(sheetId + '-toggle');
    assert.strictEqual(input.type, byId(win, sheetId).type, sheetId);
    assert.strictEqual(
      eye && eye.getAttribute('aria-label'),
      sheetEye && sheetEye.getAttribute('aria-label'),
      sheetId,
    );
  }
  // Showing a key is no edit: the panel keeps following the product.
  const eye = keyBox.nextElementSibling;
  click(win, eye);
  assert.strictEqual(keyBox.type, 'text');
  assert.strictEqual(eye.getAttribute('aria-label'), 'Hide API key');
  send(win, {
    type: 'configData',
    config: CONFIG,
    apiKeys: {ANTHROPIC_API_KEY: 'sk-product-2'},
  });
  assert.strictEqual(keyBox.value, 'sk-product-2');
  click(win, eye);
  assert.strictEqual(keyBox.type, 'password');
  send(win, {type: 'configData', config: CONFIG, apiKeys: KEYS});

  // Cancel closes the page (its tab goes, the chat is back on screen)
  // and drops what was typed.
  fill(win, panel, '.project-name', 'Draft');
  press(win, panel, 'project-cancel');
  assert.strictEqual(projectsTabs(win).length, 0, 'the Projects tab closes');
  assert.strictEqual(win._testApi.getActiveTabId(), chatTabId);
  const fresh = newPanel(openProjects(win));
  assert.ok(fresh.hidden);
  assert.strictEqual(fresh.querySelector('.project-name').value, '');
});

test('Save sends what the user set with the pin and the daemon\u2019s answer closes the page; the saved project is listed under New project with its settings over the product\u2019s', () => {
  const {win, posted} = openPage();
  send(win, {type: 'models', models: MODELS, selected: 'base'});
  const chatTabId = win._testApi.getActiveTabId();
  const host = openProjects(win);
  click(win, host.querySelector('.projects-new-btn'));
  const panel = newPanel(host);

  // A project needs a name: nothing is sent without one.
  press(win, panel, 'project-save');
  assert.strictEqual(lastMsg(posted, 'saveProject'), null);
  const error = panel.querySelector('.project-error');
  assert.strictEqual(error.textContent, 'A project needs a name.');
  assert.ok(!error.hidden);

  fill(win, panel, '.project-name', '  Paper ');
  fill(win, panel, '.project-description', ' The draft ');
  pickIn(win, folderButton(panel), '/work/other');
  assert.strictEqual(shown(folderButton(panel)), '/work/other');
  pickIn(win, modelButton(panel), 'steady');
  assert.strictEqual(shown(modelButton(panel)), 'steady');
  fill(win, panel, '.project-max-budget', '7');
  setBox(win, panel, 'use_web_browser', false);
  setBox(win, panel, 'victory_sound', false);
  fill(win, panel, 'input[data-key="GEMINI_API_KEY"]', ' g-proj ');
  press(win, panel, 'project-pin-btn');
  assert.strictEqual(
    panel.querySelector('.project-pin-btn').getAttribute('aria-pressed'),
    'true',
  );
  assert.strictEqual(lastMsg(posted, 'setProjectPinned'), null, 'not stored yet');
  // The product's settings change while the form is being filled: it
  // keeps what the user typed.
  send(win, {
    type: 'configData',
    config: Object.assign({}, CONFIG, {max_budget: 99}),
    apiKeys: KEYS,
  });
  assert.strictEqual(panel.querySelector('.project-max-budget').value, '7');

  press(win, panel, 'project-save');
  assert.ok(error.hidden);
  // What the user set is sent.  The five check boxes and eleven keys
  // left as they are, are not: they follow the product's settings.
  assert.deepStrictEqual(plain(lastMsg(posted, 'saveProject')), {
    type: 'saveProject',
    project: {
      name: 'Paper',
      description: 'The draft',
      settings: {
        default_work_dir: '/work/other',
        default_model: 'steady',
        max_budget: 7,
        use_web_browser: false,
        // Unlike this browser's own choice (on), so the project keeps it.
        victory_sound: false,
        api_keys: {GEMINI_API_KEY: 'g-proj'},
      },
      isPinned: true,
    },
    requestId: 'project-save-1',
  });
  assert.strictEqual(lastMsg(posted, 'selectModel'), null, 'no chat was given a model');

  // A broadcast that comes before the daemon's answer leaves the form
  // as it was sent.
  send(win, {type: 'projects', projects: []});
  assert.strictEqual(panel.querySelector('.project-max-budget').value, '7');
  assert.strictEqual(projectsTabs(win).length, 1, 'open until the answer');
  // The daemon's answer closes the page: its tab goes and the chat is
  // back on screen.  Then comes its broadcast of the new list.
  send(win, {type: 'projectSaved', id: 'p1', requestId: 'project-save-1'});
  assert.strictEqual(projectsTabs(win).length, 0, 'the Projects tab closes');
  assert.strictEqual(win._testApi.getActiveTabId(), chatTabId);
  send(win, {
    type: 'projects',
    projects: [
      project('p1', 'Paper', {
        description: 'The draft',
        isPinned: true,
        settings: {
          default_work_dir: '/work/other',
          default_model: 'steady',
          max_budget: 7,
          use_web_browser: false,
          victory_sound: false,
          api_keys: {GEMINI_API_KEY: 'g-proj'},
        },
      }),
    ],
  });
  // The page, opened again, lists the project, and has its New
  // project button back: the panel that hid it went with the save.
  const reopened = openProjects(win);
  assert.ok(newPanel(reopened).hidden);
  assert.ok(!reopened.querySelector('.projects-new-btn').hidden);
  assert.ok(reopened.querySelector('.projects-empty').hidden);
  const saved = panelOf(reopened, 'p1');
  assert.ok(
    reopened.querySelector('.projects-new-slot').compareDocumentPosition(saved) &
      win.Node.DOCUMENT_POSITION_FOLLOWING,
    'the projects are listed after New project',
  );
  assert.strictEqual(saved.querySelector('.project-name').value, 'Paper');
  assert.strictEqual(
    saved.querySelector('.project-description').value,
    'The draft',
  );
  assert.strictEqual(shown(folderButton(saved)), '/work/other');
  assert.strictEqual(shown(modelButton(saved)), 'steady');
  assert.strictEqual(saved.querySelector('.project-max-budget').value, '7');
  assert.deepStrictEqual(boxes(saved), {
    use_web_browser: false,
    use_memory: false,
    compaction: true,
    summaries: true,
    chrome_bridge: false,
    victory_sound: false,
    claude_code_use_subscription: true,
    codex_use_subscription: false,
  });
  assert.deepStrictEqual(
    ['GEMINI_API_KEY', 'ANTHROPIC_API_KEY'].map(
      k => saved.querySelector('input[data-key="' + k + '"]').value,
    ),
    ['g-proj', 'sk-product'],
    'its own key, and the product\u2019s for the one it leaves alone',
  );
  assert.strictEqual(
    saved.querySelector('.project-pin-btn').getAttribute('aria-pressed'),
    'true',
  );
  assert.ok(!saved.querySelector('.project-delete').hidden);
  // The new panel opens again pre-filled with the product's settings
  // (the newer ones), not with the last project's.
  const second = newPanel(reopened);
  click(win, reopened.querySelector('.projects-new-btn'));
  assert.strictEqual(second.querySelector('.project-name').value, '');
  assert.strictEqual(second.querySelector('.project-max-budget').value, '99');
  assert.strictEqual(shown(modelButton(second)), 'base');
  assert.strictEqual(shown(folderButton(second)), '/work/ws');
  const newPin = second.querySelector('.project-pin-btn');
  assert.strictEqual(newPin.getAttribute('aria-pressed'), 'false');

  // A pin and nothing else is a draft too: a broadcast leaves it, and
  // Cancel drops it with the page.
  press(win, second, 'project-pin-btn');
  send(win, {type: 'configData', config: CONFIG, apiKeys: KEYS});
  assert.strictEqual(newPin.getAttribute('aria-pressed'), 'true');
  assert.ok(reopened.querySelector('.projects-new-btn').hidden);
  press(win, second, 'project-cancel');
  assert.strictEqual(projectsTabs(win).length, 0);
  const thirdHost = openProjects(win);
  const third = newPanel(thirdHost);
  assert.ok(third.hidden, 'the cancelled panel is closed');
  assert.ok(
    !thirdHost.querySelector('.projects-new-btn').hidden,
    'and the button that opens it is back',
  );
  assert.strictEqual(
    third.querySelector('.project-pin-btn').getAttribute('aria-pressed'),
    'false',
  );

  // Cancel does not wait for a save that is on its way, and lets go of
  // it: its answer, coming late, neither closes nor empties the draft
  // begun since.
  click(win, thirdHost.querySelector('.projects-new-btn'));
  fill(win, third, '.project-name', 'Thesis');
  press(win, third, 'project-save');
  const letGo = lastMsg(posted, 'saveProject').requestId;
  press(win, third, 'project-cancel');
  assert.strictEqual(projectsTabs(win).length, 0);
  const last = openProjects(win);
  click(win, last.querySelector('.projects-new-btn'));
  fill(win, newPanel(last), '.project-name', 'Site');
  send(win, {type: 'projectSaved', id: 'p2', requestId: letGo});
  assert.strictEqual(projectsTabs(win).length, 1, 'the page stays open');
  assert.ok(!newPanel(last).hidden);
  assert.strictEqual(newPanel(last).querySelector('.project-name').value, 'Site');
});

test('in the split layout, a new project saved or cancelled closes the Projects tab and takes the content window off the screen', () => {
  const {win, posted} = openPage(['projects.js'], true);
  const body = win.document.body;
  assert.ok(body.classList.contains('remote-desktop'));

  // The page alone in the content pane: the pane goes with its tab.
  let host = openProjects(win);
  assert.ok(body.classList.contains('content-pane-open'));
  click(win, host.querySelector('.projects-new-btn'));
  press(win, newPanel(host), 'project-cancel');
  assert.strictEqual(projectsTabs(win).length, 0);
  assert.ok(!body.classList.contains('content-pane-open'));
  assert.ok(!body.classList.contains('content-pane-folded'), 'nothing to fold');

  // The same after the panel's model and folder were set, Cancel
  // pressed with the list of folders still open: the list does not go
  // with the page, and the composer's pill opens it again, on models.
  send(win, {type: 'models', models: MODELS, selected: 'base'});
  host = openProjects(win);
  click(win, host.querySelector('.projects-new-btn'));
  const draft = newPanel(host);
  pickIn(win, modelButton(draft), 'steady');
  pickIn(win, folderButton(draft), '/work/other');
  click(win, folderButton(draft));
  assert.ok(listOpenUnder(win, folderButton(draft)));
  press(win, draft, 'project-cancel');
  assert.strictEqual(projectsTabs(win).length, 0, 'the Projects tab closes');
  assert.ok(!body.classList.contains('content-pane-open'), 'the pane too');
  assert.ok(!byId(win, 'model-dropdown').classList.contains('open'));
  click(win, byId(win, 'model-btn'));
  assert.ok(listOpenUnder(win, byId(win, 'model-btn')));
  assert.deepStrictEqual(listRows(win).map(rowName), [
    'base',
    'steady',
    'other',
  ]);
  assert.strictEqual(byId(win, 'model-search').placeholder, 'Search models...');
  click(win, byId(win, 'model-btn'));
  // What was set went with the page.
  host = openProjects(win);
  click(win, host.querySelector('.projects-new-btn'));
  assert.strictEqual(shown(modelButton(newPanel(host))), 'base');
  assert.strictEqual(shown(folderButton(newPanel(host))), '/work/ws');
  press(win, newPanel(host), 'project-cancel');

  // Beside a file: the file stays open in the pane, which is folded
  // away once the daemon has answered the save.
  send(win, {
    type: 'fileContent',
    tabId: win._testApi.getActiveTabId(),
    path: '/work/ws/notes.md',
    name: 'notes.md',
    content: '# Notes',
    version: 'v1',
  });
  host = openProjects(win);
  click(win, host.querySelector('.projects-new-btn'));
  fill(win, newPanel(host), '.project-name', 'Paper');
  press(win, newPanel(host), 'project-save');
  assert.ok(body.classList.contains('content-pane-open'), 'until the answer');
  send(win, {
    type: 'projectSaved',
    id: 'p1',
    requestId: lastMsg(posted, 'saveProject').requestId,
  });
  assert.strictEqual(projectsTabs(win).length, 0);
  assert.ok(body.classList.contains('content-pane-folded'));
  assert.ok(!body.classList.contains('content-pane-open'));
  assert.deepStrictEqual(
    Array.from(win._testApi.openTabs().filter(t => t.isContentTab), t => t.title),
    ['notes.md'],
    'the file is still open',
  );
  // The pane's own button brings the file back.
  click(win, byId(win, 'content-pane-show'));
  assert.ok(body.classList.contains('content-pane-open'));
});

test('a panel\u2019s "Default model" opens the model list of the composer\u2019s picker under itself; a panel that names no model shows the Settings sheet\u2019s, written out, and follows it; searching is no edit, a pick is sent with Save and dropped by Cancel, and the list stays with the page when its panel goes', () => {
  const {win, posted} = openPage();
  send(win, {type: 'models', models: MODELS, selected: 'base'});
  const paper = project('p1', 'Paper', {settings: {default_model: 'steady'}});
  const site = project('p2', 'Site');
  send(win, {type: 'projects', projects: [paper, site]});
  // What the composer's picker lists: its groups, and a price a row.
  const pill = byId(win, 'model-btn');
  click(win, pill);
  const composerLines = modelListLines(win);
  click(win, pill);
  assert.deepStrictEqual(
    composerLines.filter(line => !/\$/.test(line)),
    ['Recently Used', 'Frequently Used', 'openai'],
  );
  assert.strictEqual(composerLines.length, 6);

  const host = openProjects(win);
  const paperBtn = modelButton(panelOf(host, 'p1'));
  const sitePanel = panelOf(host, 'p2');
  const siteBtn = modelButton(sitePanel);
  assert.strictEqual(shown(paperBtn), 'steady');
  // Site names no model: its button shows the Settings sheet's, and
  // follows it, as the sheet's own button does; Paper keeps its own.
  assert.strictEqual(shown(siteBtn), 'base');
  send(win, {type: 'models', models: MODELS, selected: 'other'});
  assert.strictEqual(shown(byId(win, 'cfg-default-model')), 'other');
  assert.strictEqual(shown(siteBtn), 'other');
  assert.strictEqual(shown(paperBtn), 'steady');
  send(win, {type: 'models', models: MODELS, selected: 'base'});
  assert.strictEqual(shown(siteBtn), 'base');

  // The list opens under the button pressed and is the composer's, row
  // for row: no entry stands for "the model of the Settings sheet".
  // The row of the model the button shows is the one marked.
  click(win, siteBtn);
  assert.ok(listOpenUnder(win, siteBtn));
  assert.deepStrictEqual(modelListLines(win), composerLines);
  assert.strictEqual(byId(win, 'model-search').placeholder, 'Search models...');
  const marked = () =>
    listRows(win)
      .filter(r => r.classList.contains('active'))
      .map(rowName);
  assert.deepStrictEqual(marked(), ['base']);
  // Searching hides rows and is no edit of the panel: the name follows
  // another page's rename.
  typeInto(win, byId(win, 'model-search'), 'ste');
  assert.deepStrictEqual(listRows(win).map(rowName), ['steady']);
  typeInto(win, byId(win, 'model-search'), 'same');
  assert.deepStrictEqual(listRows(win).map(rowName), []);
  const renamed = Object.assign({}, site, {name: 'Site v2'});
  send(win, {type: 'projects', projects: [paper, renamed]});
  assert.strictEqual(sitePanel.querySelector('.project-name').value, 'Site v2');
  assert.ok(listOpenUnder(win, siteBtn), 'a repaint leaves the list open');
  // Escape closes the list and nothing else.
  key(win, byId(win, 'model-search'), 'Escape');
  assert.ok(!byId(win, 'model-dropdown').classList.contains('open'));
  assert.strictEqual(win.document.activeElement, siteBtn);
  assert.strictEqual(projectsTabs(win).length, 1);

  // A pick closes the list, shows in the button and is sent with Save;
  // no chat is given a model.
  click(win, siteBtn);
  pressRow(win, 'other');
  assert.ok(!byId(win, 'model-dropdown').classList.contains('open'));
  assert.strictEqual(shown(siteBtn), 'other');
  assert.strictEqual(win.document.activeElement, siteBtn);
  // The pick is the user's: the sheet's model no longer has a say.
  send(win, {type: 'models', models: MODELS, selected: 'steady'});
  assert.strictEqual(shown(siteBtn), 'other');
  send(win, {type: 'models', models: MODELS, selected: 'base'});
  click(win, siteBtn);
  assert.deepStrictEqual(marked(), ['other']);
  // A press elsewhere in the panel closes the list first.
  press(win, sitePanel, 'project-save');
  assert.ok(!byId(win, 'model-dropdown').classList.contains('open'));
  assert.deepStrictEqual(plain(lastMsg(posted, 'saveProject').project), {
    name: 'Site v2',
    description: '',
    settings: {api_keys: {}, default_model: 'other'},
    id: 'p2',
  });
  assert.strictEqual(lastMsg(posted, 'selectModel'), null);

  // Cancel drops a pick that was not saved.  The model of the Settings
  // sheet is picked and sent like any other; the daemon stores none
  // for it (settings_overrides drops a value equal to the product's),
  // and the panel, with no model of its own left, follows the sheet.
  click(win, paperBtn);
  assert.deepStrictEqual(marked(), ['steady']);
  pressRow(win, 'base');
  assert.strictEqual(shown(paperBtn), 'base');
  press(win, panelOf(host, 'p1'), 'project-cancel');
  assert.strictEqual(shown(paperBtn), 'steady');
  pickIn(win, paperBtn, 'base');
  press(win, panelOf(host, 'p1'), 'project-save');
  const paperSave = lastMsg(posted, 'saveProject');
  assert.deepStrictEqual(plain(paperSave.project.settings), {
    api_keys: {},
    default_model: 'base',
  });
  const paperNow = project('p1', 'Paper');
  send(win, {type: 'projectSaved', id: 'p1', requestId: paperSave.requestId});
  send(win, {type: 'projects', projects: [paperNow, renamed]});
  assert.strictEqual(shown(paperBtn), 'base');
  send(win, {type: 'models', models: MODELS, selected: 'other'});
  assert.strictEqual(shown(paperBtn), 'other');
  send(win, {type: 'models', models: MODELS, selected: 'base'});
  assert.ok(!/same as/i.test(host.textContent));

  // The list is open under Site's button when another page deletes
  // Site: it closes and is the composer's again.
  click(win, siteBtn);
  assert.ok(listOpenUnder(win, siteBtn));
  send(win, {type: 'projects', projects: [paperNow]});
  assert.strictEqual(panelOf(host, 'p2'), null);
  assert.ok(!byId(win, 'model-dropdown').classList.contains('open'));
  click(win, pill);
  assert.ok(listOpenUnder(win, pill));
  assert.deepStrictEqual(modelListLines(win), composerLines);
});

test('a project\u2019s panel: the pin is stored at once, unsaved edits outlive a broadcast, Cancel drops them, a refused save says why and so does one the connection dropped under, Delete asks first', () => {
  const {win, posted} = openPage();
  const first = project('p1', 'Paper', {settings: {max_budget: 7}});
  const second = project('p2', 'Site');
  send(win, {type: 'projects', projects: [first, second]});
  const host = openProjects(win);
  assert.deepStrictEqual(
    all(win, '.projects-list > .project-panel').map(p => p.dataset.projectId),
    ['p1', 'p2'],
  );
  const panel = panelOf(host, 'p1');
  const pin = panel.querySelector('.project-pin-btn');
  // The pin is named as Claude Code Desktop names its own, and holds
  // the pushpin's two drawings: main.css shows the outline while the
  // project is not pinned and the solid one while it is.
  assert.deepStrictEqual(
    [pin.title, pin.getAttribute('aria-label')],
    ['Pin project', 'Pin project'],
  );
  assert.deepStrictEqual(
    Array.from(pin.querySelectorAll('svg > path'), p => p.getAttribute('class')),
    ['project-pin-outline', 'project-pin-solid'],
  );

  press(win, panel, 'project-pin-btn');
  assert.deepStrictEqual(plain(lastMsg(posted, 'setProjectPinned')), {
    type: 'setProjectPinned',
    projectId: 'p1',
    pinned: true,
  });
  assert.strictEqual(pin.getAttribute('aria-pressed'), 'false', 'the daemon\u2019s word');

  // "Choose ..." with its dialog cancelled is no edit: the panel still
  // shows what the daemon says, here the folder another page gave the
  // project.
  const folder = folderButton(panel);
  pickIn(win, folder, CHOOSE_ROW);
  click(win, byId(win, 'folder-picker').querySelector('.folder-picker-cancel'));
  const moved = Object.assign({}, first, {
    settings: {max_budget: 7, default_work_dir: '/work/other'},
  });
  send(win, {type: 'projects', projects: [moved, second]});
  assert.strictEqual(shown(folder), '/work/other');

  // An edit, then a broadcast (the pin's, and another page's rename):
  // the edit stays, the pin follows.
  fill(win, panel, '.project-description', 'typed here');
  const pinned = Object.assign({}, first, {isPinned: true, name: 'Paper v2'});
  send(win, {type: 'projects', projects: [second, pinned]});
  assert.strictEqual(pin.getAttribute('aria-pressed'), 'true');
  assert.deepStrictEqual(
    [pin.title, pin.getAttribute('aria-label')],
    ['Unpin project', 'Unpin project'],
  );
  assert.strictEqual(panel.querySelector('.project-description').value, 'typed here');
  assert.strictEqual(panel.querySelector('.project-name').value, 'Paper');
  assert.deepStrictEqual(
    all(win, '.projects-list > .project-panel').map(p => p.dataset.projectId),
    ['p2', 'p1'],
    'the panels follow the daemon\u2019s order',
  );
  press(win, panel, 'project-pin-btn');
  assert.strictEqual(lastMsg(posted, 'setProjectPinned').pinned, false);

  press(win, panel, 'project-cancel');
  assert.ok(!panel.hidden, 'a project\u2019s panel stays');
  assert.strictEqual(panel.querySelector('.project-description').value, '');
  assert.strictEqual(panel.querySelector('.project-name').value, 'Paper v2');

  // A save the daemon refuses: its text is shown, the edit kept.
  fill(win, panel, '.project-name', 'Paper v3');
  press(win, panel, 'project-save');
  const save = lastMsg(posted, 'saveProject');
  assert.strictEqual(save.project.id, 'p1');
  assert.ok(!('isPinned' in save.project), 'the pin is not part of an update');
  assert.strictEqual(save.project.settings.max_budget, 7);
  const error = panel.querySelector('.project-error');
  for (const type of ['projectError', 'projectSaved']) {
    send(win, {type, requestId: 'not-a-request', text: 'someone else\u2019s'});
  }
  assert.ok(error.hidden, 'a reply to another request changes nothing');
  send(win, {
    type: 'projectError',
    requestId: save.requestId,
    projectId: 'p1',
    text: 'This project no longer exists.',
  });
  assert.strictEqual(error.textContent, 'This project no longer exists.');
  // What was not stored is an unsaved edit still: a broadcast keeps it.
  send(win, {type: 'projects', projects: [second, pinned]});
  assert.strictEqual(panel.querySelector('.project-name').value, 'Paper v3');

  // A save that is out when the connection drops is never answered:
  // its panel says so and keeps the edit, through the list the page is
  // sent once it is connected again.  A panel with no save out says
  // nothing.
  press(win, panel, 'project-save');
  assert.ok(error.hidden);
  send(win, {type: 'daemonStatus', connected: false, reconnecting: true});
  assert.strictEqual(error.textContent, UNCONFIRMED);
  assert.ok(panelOf(host, 'p2').querySelector('.project-error').hidden);
  send(win, {type: 'daemonStatus', connected: true});
  send(win, {type: 'projects', projects: [second, pinned]});
  assert.strictEqual(panel.querySelector('.project-name').value, 'Paper v3');
  assert.ok(!error.hidden);

  // A save it takes.  A broadcast that comes before its answer (another
  // page's change) leaves the form as it was sent; the one that
  // follows the answer repaints the panel from what is stored.
  fill(win, panel, '.project-name', ' Paper v3 ');
  press(win, panel, 'project-save');
  assert.ok(error.hidden);
  send(win, {type: 'projects', projects: [second, pinned]});
  assert.strictEqual(panel.querySelector('.project-name').value, ' Paper v3 ');
  send(win, {
    type: 'projectSaved',
    id: 'p1',
    requestId: lastMsg(posted, 'saveProject').requestId,
  });
  const renamed = Object.assign({}, pinned, {name: 'Paper v3', isPinned: false});
  send(win, {type: 'projects', projects: [second, renamed]});
  assert.strictEqual(panel.querySelector('.project-name').value, 'Paper v3');
  assert.strictEqual(pin.getAttribute('aria-pressed'), 'false');

  // What is typed while a save is on its way is an edit of its own:
  // the save's answer and broadcast leave it in the form.
  fill(win, panel, '.project-name', 'Paper v4');
  press(win, panel, 'project-save');
  fill(win, panel, '.project-description', 'typed after Save');
  send(win, {
    type: 'projectSaved',
    id: 'p1',
    requestId: lastMsg(posted, 'saveProject').requestId,
  });
  const again = Object.assign({}, renamed, {name: 'Paper v4'});
  send(win, {type: 'projects', projects: [second, again]});
  assert.strictEqual(
    panel.querySelector('.project-description').value,
    'typed after Save',
  );
  press(win, panel, 'project-cancel');
  assert.strictEqual(panel.querySelector('.project-description').value, '');
  assert.strictEqual(panel.querySelector('.project-name').value, 'Paper v4');

  // A key group unfolds and folds.
  const toggle = panel.querySelector('.config-subpanel-toggle');
  click(win, toggle.querySelector('span'));
  assert.ok(!toggle.nextElementSibling.hidden);
  assert.strictEqual(toggle.getAttribute('aria-expanded'), 'true');
  click(win, toggle);
  assert.ok(toggle.nextElementSibling.hidden);

  // Delete asks first.
  const confirm = panel.querySelector('.project-confirm');
  press(win, panel, 'project-delete');
  assert.ok(!confirm.hidden);
  press(win, panel, 'project-delete-no');
  assert.ok(confirm.hidden);
  assert.strictEqual(lastMsg(posted, 'deleteProject'), null);
  press(win, panel, 'project-delete');
  press(win, panel, 'project-delete-yes');
  assert.deepStrictEqual(plain(lastMsg(posted, 'deleteProject')), {
    type: 'deleteProject',
    projectId: 'p1',
  });
  send(win, {type: 'projects', projects: [second]});
  assert.strictEqual(panelOf(host, 'p1'), null);
  assert.ok(panelOf(host, 'p2'));
  // A click that is on no button does nothing.
  click(win, host.querySelector('.projects-title'));
  click(win, panelOf(host, 'p2').querySelector('.project-name'));

  // Closing the tab takes the page down with it: a later broadcast
  // finds no page, and the row opens a fresh one.
  click(win, win.document.querySelector('.chat-tab.content-tab .chat-tab-close'));
  assert.strictEqual(projectsTabs(win).length, 0);
  send(win, {type: 'projects', projects: [second]});
  send(win, {type: 'projectSaved', id: 'p2', requestId: 'project-save-9'});
  send(win, {type: 'projectError', requestId: 'project-save-9', text: 'late'});
  const reopened = openProjects(win);
  assert.ok(panelOf(reopened, 'p2'));
  // The fresh page numbers its saves on from the closed one's, so an
  // answer still on its way to that one is not taken for its own.
  click(win, reopened.querySelector('.projects-new-btn'));
  const draft = newPanel(reopened);
  fill(win, draft, '.project-name', 'Later');
  press(win, draft, 'project-save');
  send(win, {type: 'projectSaved', id: 'p1', requestId: save.requestId});
  assert.strictEqual(projectsTabs(win).length, 1, 'the page stays open');
  assert.ok(!draft.hidden);
});

test('a new project\u2019s form is locked while its create is on its way: a second Save sends nothing and no field takes an edit, Cancel stays; a refusal opens it for another try, and so do an older daemon\u2019s \u201cunknown command\u201d and a dropped connection', () => {
  const {win, posted} = openPage();
  const host = openProjects(win);
  click(win, host.querySelector('.projects-new-btn'));
  const panel = newPanel(host);
  const controls = Array.from(
    panel.querySelectorAll('input, textarea, select, button'),
  );
  /** The class of every control of the form the browser lets the user work. */
  const open = () => controls.filter(c => !c.disabled).map(c => c.className);
  fill(win, panel, '.project-name', 'Paper');
  assert.strictEqual(open().length, controls.length);

  // A double click on Save: one create, not two projects.
  press(win, panel, 'project-save');
  press(win, panel, 'project-save');
  assert.strictEqual(ofType(posted, 'saveProject').length, 1);
  // The answer closes the page with what the form shows, so nothing is
  // let into it meanwhile: every control but Cancel is disabled, and a
  // click that reaches a disabled button all the same runs nothing.
  assert.deepStrictEqual(open(), ['config-update-btn project-cancel']);
  const pin = panel.querySelector('.project-pin-btn');
  press(win, panel, 'project-pin-btn');
  assert.strictEqual(pin.getAttribute('aria-pressed'), 'false');

  // The daemon refuses the create: the form is open again, and Save
  // sends it once more.
  send(win, {
    type: 'projectError',
    requestId: lastMsg(posted, 'saveProject').requestId,
    text: 'The disk is full.',
  });
  assert.strictEqual(
    panel.querySelector('.project-error').textContent,
    'The disk is full.',
  );
  assert.strictEqual(open().length, controls.length);
  fill(win, panel, '.project-description', 'Second try');
  press(win, panel, 'project-save');
  const retry = lastMsg(posted, 'saveProject');
  assert.deepStrictEqual(
    [ofType(posted, 'saveProject').length, retry.project.description, 'id' in retry.project],
    [2, 'Second try', false],
  );
  assert.deepStrictEqual(open(), ['config-update-btn project-cancel']);

  // A daemon that predates projects (one updated on disk and not yet
  // restarted serves this page) does not know the command.  Its answer
  // names no panel: the one that awaits an answer gets it, and the form
  // is open again.
  send(win, {type: 'error', text: 'Unknown command: saveProject'});
  assert.strictEqual(
    panel.querySelector('.project-error').textContent,
    'Unknown command: saveProject',
  );
  assert.strictEqual(open().length, controls.length);
  press(win, panel, 'project-save');
  assert.strictEqual(ofType(posted, 'saveProject').length, 3);
  assert.deepStrictEqual(open(), ['config-update-btn project-cancel']);
  // Any other error leaves the create on its way.
  send(win, {type: 'error', text: 'The update failed.'});
  assert.deepStrictEqual(open(), ['config-update-btn project-cancel']);

  // The connection drops before the daemon's answer, which comes on no
  // other: the form says so and is open again, as it was sent.  The
  // daemon made the project all the same: the list the page is sent
  // once it is connected again has it, under the form.
  send(win, {type: 'daemonStatus', connected: false, reconnecting: true});
  assert.strictEqual(panel.querySelector('.project-error').textContent, UNCONFIRMED);
  assert.strictEqual(open().length, controls.length);
  send(win, {type: 'daemonStatus', connected: true});
  send(win, {
    type: 'projects',
    projects: [project('p1', 'Paper', {description: 'Second try'})],
  });
  assert.ok(panelOf(host, 'p1'));
  assert.ok(!panel.querySelector('.project-error').hidden);
  assert.strictEqual(panel.querySelector('.project-description').value, 'Second try');
  // The form makes another project when the user says so, and the
  // answer to that one create closes the page.
  fill(win, panel, '.project-name', 'Paper 2');
  press(win, panel, 'project-save');
  const last = lastMsg(posted, 'saveProject');
  assert.deepStrictEqual(
    [ofType(posted, 'saveProject').length, last.project.name],
    [4, 'Paper 2'],
  );
  send(win, {type: 'projectSaved', id: 'p2', requestId: last.requestId});
  assert.strictEqual(projectsTabs(win).length, 0);
});

test('a setting left as it is follows the product\u2019s settings while the panel has unsaved edits, and Save does not send it; one the user set is kept and sent', () => {
  // The page is opened, and a name typed, before the daemon has sent
  // its settings: the form is blank until they come.
  const {win, posted} = makePage({
    bodyClass: 'remote-chat',
    extraScripts: ['projects.js'],
    sourceUrl: SOURCE_URLS,
  });
  windows.push(win);
  const host = openProjects(win);
  click(win, host.querySelector('.projects-new-btn'));
  const panel = newPanel(host);
  const budget = panel.querySelector('.project-max-budget');
  const anthropic = panel.querySelector('input[data-key="ANTHROPIC_API_KEY"]');
  fill(win, panel, '.project-name', 'Paper');
  const folder = folderButton(panel);
  assert.deepStrictEqual(
    [budget.value, boxes(panel).compaction, shown(folder)],
    ['', false, ''],
  );
  send(win, {type: 'configData', config: CONFIG, apiKeys: KEYS});
  assert.strictEqual(panel.querySelector('.project-name').value, 'Paper');
  assert.deepStrictEqual(
    [budget.value, boxes(panel).compaction, anthropic.value, shown(folder)],
    ['25', true, 'sk-product', '/work/ws'],
  );

  // The user sets the folder, the budget, a check box and a key, and
  // switches the sound off and on again; then the product's settings
  // change, a key rotated and the default folder moved among them:
  // what the user set stays and the rest follows.
  const changed = {
    type: 'configData',
    config: Object.assign({}, CONFIG, {max_budget: 99, compaction: false}),
    apiKeys: {ANTHROPIC_API_KEY: 'sk-rotated', GEMINI_API_KEY: 'g-product'},
  };
  const movedTo = {type: 'workDirChanged', workDir: '/work/moved'};
  pickIn(win, folder, '/work/other');
  fill(win, panel, '.project-max-budget', '7');
  setBox(win, panel, 'use_memory', true);
  setBox(win, panel, 'victory_sound', false);
  setBox(win, panel, 'victory_sound', true);
  fill(win, panel, 'input[data-key="GEMINI_API_KEY"]', 'g-proj');
  send(win, changed);
  send(win, movedTo);
  assert.deepStrictEqual(
    [
      budget.value,
      boxes(panel).use_memory,
      boxes(panel).compaction,
      anthropic.value,
      shown(folder),
    ],
    ['7', true, false, 'sk-rotated', '/work/other'],
  );
  // Save sends what the user set.  A setting left alone is not sent,
  // as the page has it or otherwise (the model the panel shows is the
  // Settings sheet's, and stays the sheet's): the page hears of no
  // change made elsewhere, and the daemon would keep the older value as
  // the project's own.  Nor is the sound, this browser's choice again.
  press(win, panel, 'project-save');
  const create = lastMsg(posted, 'saveProject');
  assert.deepStrictEqual(plain(create.project.settings), {
    default_work_dir: '/work/other',
    max_budget: 7,
    use_memory: true,
    api_keys: {GEMINI_API_KEY: 'g-proj'},
  });
  // The settings change while the save is out, and the daemon refuses
  // it: the form is an edit again, in which what was left alone
  // follows them.
  send(win, {type: 'configData', config: CONFIG, apiKeys: KEYS});
  assert.strictEqual(boxes(panel).compaction, false, 'as it was sent');
  send(win, {type: 'projectError', requestId: create.requestId, text: 'The disk is full.'});
  assert.deepStrictEqual(
    [budget.value, boxes(panel).use_memory, boxes(panel).compaction, anthropic.value],
    ['7', true, true, 'sk-product'],
  );

  // A project's panel: what the project overrides is sent as it is
  // stored, what it leaves to the product follows while its description
  // is edited and is not sent: the model and the folder it shows are
  // the Settings sheet's, written out, and no settings of the project.
  // A budget box the user empties gives the budget back to the product.
  const other = openPage();
  const settings = {max_budget: 7, api_keys: {GEMINI_API_KEY: 'g-own'}};
  send(other.win, {type: 'projects', projects: [project('p1', 'Paper', {settings})]});
  const own = panelOf(openProjects(other.win), 'p1');
  fill(other.win, own, '.project-description', 'typed here');
  send(other.win, changed);
  send(other.win, movedTo);
  send(other.win, {type: 'models', models: MODELS, selected: 'steady'});
  assert.deepStrictEqual(
    [
      boxes(own).compaction,
      own.querySelector('input[data-key="ANTHROPIC_API_KEY"]').value,
      shown(folderButton(own)),
      shown(modelButton(own)),
    ],
    [false, 'sk-rotated', '/work/moved', 'steady'],
  );
  press(other.win, own, 'project-save');
  assert.deepStrictEqual(plain(lastMsg(other.posted, 'saveProject').project), {
    id: 'p1',
    name: 'Paper',
    description: 'typed here',
    settings,
  });
  fill(other.win, own, '.project-max-budget', '');
  press(other.win, own, 'project-save');
  assert.deepStrictEqual(plain(lastMsg(other.posted, 'saveProject').project.settings), {
    api_keys: {GEMINI_API_KEY: 'g-own'},
  });
});

test('an older daemon\u2019s refusal of a read the page issues on its own is not shown as an error, nor taken for the answer to something else; the refusal of a read the user asked for is', () => {
  const {win, posted} = openPage([]);
  assert.strictEqual(ofType(posted, 'getProjects').length, 1, 'asked at start');
  const errors = () =>
    all(win, '#output div.ev.tr.err').map(banner => banner.textContent);
  // A promptlet add awaits the daemon's answer: an error that names no
  // command is taken for its refusal.
  click(win, byId(win, 'tricks-btn'));
  typeInto(win, byId(win, 'tricks-add-input'), 'Be brief');
  click(win, byId(win, 'tricks-add-btn'));
  const addError = byId(win, 'tricks-add-error');

  // A daemon that predates Projects (one updated on disk and not yet
  // restarted serves this page) does not know the reads the page issues
  // on its own: the projects at start, the tags of the task on show.
  for (const read of ['getProjects', 'getTaskTags']) {
    send(win, {type: 'error', text: 'Unknown command: ' + read});
  }
  assert.deepStrictEqual(errors(), []);
  assert.ok(addError.hidden, 'the add is still awaiting its own answer');
  assert.ok(byId(win, 'chat-project-wrap').hidden, 'no project to offer');

  // The refusal of a read the user asked for (the task before the one
  // on show, by scrolling up) is shown in the chat that asked.
  send(win, {
    type: 'error',
    tabId: win._testApi.getActiveTabId(),
    text: 'Unknown command: getAdjacentTask',
  });
  assert.deepStrictEqual(errors(), ['Error: Unknown command: getAdjacentTask']);
  assert.ok(addError.hidden, 'an error of a chat answers no sheet');

  // The refusal of a command that is no read, and any other error, are
  // shown as before.
  send(win, {type: 'error', text: 'Unknown command: saveProject'});
  assert.strictEqual(errors()[1], 'Error: Unknown command: saveProject');
  assert.strictEqual(addError.textContent, 'Unknown command: saveProject');
  assert.ok(!addError.hidden);
  send(win, {type: 'error', text: 'getProjects: the disk is full'});
  assert.strictEqual(errors().length, 3);
});

test('a panel\u2019s "Default working directory" opens the folders under itself: the one it shows, the Settings sheet\u2019s and the ones selected so far, each once; a panel that names no folder shows the Settings sheet\u2019s, written out, and follows it; a pick is sent with Save and dropped by Cancel', () => {
  const {win, posted} = openPage();
  const paper = project('p1', 'Paper', {
    settings: {default_work_dir: '/work/paper'},
  });
  const site = project('p2', 'Site');
  send(win, {type: 'projects', projects: [paper, site]});
  const host = openProjects(win);
  const paperPanel = panelOf(host, 'p1');
  const paperBtn = folderButton(paperPanel);
  const siteBtn = folderButton(panelOf(host, 'p2'));
  const sheetBtn = byId(win, 'cfg-default-work-dir');
  const search = byId(win, 'model-search');
  const folders = () => listRows(win).map(rowName);
  const marked = () =>
    listRows(win)
      .filter(r => r.classList.contains('active'))
      .map(rowName);

  // Paper shows its own folder.  Site names none: its button shows the
  // Settings sheet's, as the sheet's own button does.
  assert.strictEqual(shown(paperBtn), '/work/paper');
  assert.strictEqual(shown(siteBtn), '/work/ws');
  assert.strictEqual(shown(sheetBtn), '/work/ws');

  // Paper's list, under its button: its folder first, marked, then the
  // sheet's and the ones selected so far, each once and whole in its
  // tooltip; then the two rows that open the folder dialog.
  click(win, paperBtn);
  assert.ok(listOpenUnder(win, paperBtn));
  assert.strictEqual(search.placeholder, 'Search folders...');
  assert.deepStrictEqual(folders(), [
    '/work/paper',
    '/work/ws',
    '/work/other',
    CHOOSE_ROW,
    NEW_FOLDER_ROW,
  ]);
  assert.deepStrictEqual(marked(), ['/work/paper']);
  assert.deepStrictEqual(
    listRows(win).map(r => r.title),
    ['/work/paper', '/work/ws', '/work/other', '', ''],
  );
  // Searching narrows the folders, in any case of letters, and leaves
  // the two rows; Escape closes the list and nothing else.
  typeInto(win, search, 'OTH');
  assert.deepStrictEqual(folders(), [
    '/work/other',
    CHOOSE_ROW,
    NEW_FOLDER_ROW,
  ]);
  typeInto(win, search, 'same');
  assert.deepStrictEqual(folders(), [CHOOSE_ROW, NEW_FOLDER_ROW]);
  key(win, search, 'Escape');
  assert.ok(!byId(win, 'model-dropdown').classList.contains('open'));
  assert.strictEqual(win.document.activeElement, paperBtn);
  assert.strictEqual(projectsTabs(win).length, 1);
  // Site's list starts with the sheet's folder, the one it shows.
  click(win, siteBtn);
  assert.ok(listOpenUnder(win, siteBtn));
  assert.deepStrictEqual(folders(), [
    '/work/ws',
    '/work/other',
    CHOOSE_ROW,
    NEW_FOLDER_ROW,
  ]);
  assert.deepStrictEqual(marked(), ['/work/ws']);
  click(win, siteBtn);
  assert.ok(!byId(win, 'model-dropdown').classList.contains('open'));

  // The sheet's folder moves (a Settings save, on any surface): Site
  // follows, Paper keeps its own and lists the sheet's after it.
  send(win, {type: 'workDirChanged', workDir: '/work/moved'});
  assert.strictEqual(shown(sheetBtn), '/work/moved');
  assert.strictEqual(shown(siteBtn), '/work/moved');
  assert.strictEqual(shown(paperBtn), '/work/paper');
  click(win, paperBtn);
  assert.deepStrictEqual(folders(), [
    '/work/paper',
    '/work/moved',
    '/work/ws',
    '/work/other',
    CHOOSE_ROW,
    NEW_FOLDER_ROW,
  ]);

  // A pick closes the list, shows in the button and is the user's: the
  // sheet's folder has no say over it, and Cancel drops it.
  pressRow(win, '/work/other');
  assert.ok(!byId(win, 'model-dropdown').classList.contains('open'));
  assert.strictEqual(shown(paperBtn), '/work/other');
  assert.strictEqual(win.document.activeElement, paperBtn);
  send(win, {type: 'workDirChanged', workDir: '/work/ws'});
  assert.strictEqual(shown(paperBtn), '/work/other');
  assert.strictEqual(shown(siteBtn), '/work/ws');
  press(win, paperPanel, 'project-cancel');
  assert.strictEqual(shown(paperBtn), '/work/paper');

  // The folder of the Settings sheet is picked and sent like any
  // other; no chat and no default is given a folder.  The daemon
  // stores none for it (settings_overrides drops a value equal to the
  // product's), and the panel, with no folder of its own left, follows
  // the sheet.
  pickIn(win, paperBtn, '/work/ws');
  press(win, paperPanel, 'project-save');
  const save = lastMsg(posted, 'saveProject');
  assert.deepStrictEqual(plain(save.project.settings), {
    api_keys: {},
    default_work_dir: '/work/ws',
  });
  assert.strictEqual(lastMsg(posted, 'pickWorkDir'), null);
  assert.strictEqual(lastMsg(posted, 'setWorkDir'), null);
  send(win, {type: 'projectSaved', id: 'p1', requestId: save.requestId});
  send(win, {type: 'projects', projects: [project('p1', 'Paper'), site]});
  assert.strictEqual(shown(paperBtn), '/work/ws');
  send(win, {type: 'workDirChanged', workDir: '/work/moved'});
  assert.strictEqual(shown(paperBtn), '/work/moved');
  assert.ok(!/same as/i.test(host.textContent));
});

/** The folder dialog's last listing request. */
function dialogListing(posted) {
  const listings = ofType(posted, 'listDir').filter(m =>
    String(m.token).startsWith('picker:'),
  );
  return listings[listings.length - 1];
}

const folderDialogTest = test('the rows "New folder ..." and "Choose ..." of a panel\u2019s folder list pick its folder through the folder dialog, which can create one', async () => {
  const {win, posted} = openPage();
  const host = openProjects(win);
  click(win, host.querySelector('.projects-new-btn'));
  const panel = newPanel(host);
  const folder = folderButton(panel);
  fill(win, panel, '.project-name', 'Paper');

  // "New folder ..." closes the list and opens the dialog.
  pickIn(win, folder, NEW_FOLDER_ROW);
  assert.ok(!byId(win, 'model-dropdown').classList.contains('open'));
  const dialog = byId(win, 'folder-picker');
  const newRow = dialog.querySelector('.folder-picker-new');
  const nameBox = dialog.querySelector('.folder-picker-new-name');
  const pathBox = dialog.querySelector('.folder-picker-input');
  const note = dialog.querySelector('.folder-picker-note');
  /** The daemon lists `path`, the folder the dialog asked for last. */
  const listed = path =>
    send(win, {
      type: 'dirListing',
      token: dialogListing(posted).token,
      path,
      entries: [],
    });
  assert.ok(!dialog.hidden);
  assert.strictEqual(
    byId(win, 'folder-picker-title').textContent,
    'Choose the Default Working Directory',
  );
  assert.ok(!newRow.hidden, 'the New Folder row is open');
  await sleep(0);
  assert.strictEqual(win.document.activeElement, nameBox, 'and keeps the keyboard');
  // The dialog starts in the folder the button shows.
  assert.strictEqual(dialogListing(posted).path, '/work/ws');

  // Nothing is created before the folder is listed, or without a name.
  typeInto(win, nameBox, 'drafts');
  click(win, dialog.querySelector('.folder-picker-new-create'));
  listed('/work/ws');
  typeInto(win, nameBox, '  ');
  click(win, dialog.querySelector('.folder-picker-new-create'));
  assert.strictEqual(lastMsg(posted, 'fsAction'), null);

  typeInto(win, nameBox, 'drafts');
  click(win, dialog.querySelector('.folder-picker-new-create'));
  const create = plain(lastMsg(posted, 'fsAction'));
  assert.deepStrictEqual(create, {
    type: 'fsAction',
    action: 'newFolder',
    path: '/work/ws',
    name: 'drafts',
    workDir: '/work/ws',
    tabId: win._testApi.getActiveTabId(),
    token: 'picker-new:2',
  });
  // A refusal is shown in the dialog, also when the folder was listed
  // again meanwhile; Enter in the box creates too.
  key(win, pathBox, 'Enter');
  send(win, {type: 'fsResult', token: create.token, error: 'drafts exists'});
  assert.strictEqual(note.textContent, 'drafts exists');
  assert.ok(!newRow.hidden);
  listed('/work/ws');
  typeInto(win, nameBox, 'drafts2');
  key(win, nameBox, 'a');
  key(win, nameBox, 'Enter');
  const retry = lastMsg(posted, 'fsAction');
  assert.deepStrictEqual([retry.name, retry.token], ['drafts2', 'picker-new:3']);
  // The answer to the earlier request is dropped; the one awaited steps
  // into the new folder, which Select Folder then picks.
  send(win, {type: 'fsResult', token: create.token, path: '/work/ws/drafts'});
  assert.strictEqual(dialogListing(posted).path, '/work/ws');
  send(win, {type: 'fsResult', token: retry.token, path: '/work/ws/drafts2'});
  assert.ok(newRow.hidden);
  assert.strictEqual(nameBox.value, '');
  assert.strictEqual(dialogListing(posted).path, '/work/ws/drafts2');
  // Nothing is created in the folder listed before while this one is
  // being listed, nor once its listing has failed.
  click(win, dialog.querySelector('.folder-picker-new-btn'));
  typeInto(win, nameBox, 'inside');
  click(win, dialog.querySelector('.folder-picker-new-create'));
  send(win, {
    type: 'dirListing',
    token: dialogListing(posted).token,
    error: 'Permission denied',
  });
  click(win, dialog.querySelector('.folder-picker-new-create'));
  assert.strictEqual(lastMsg(posted, 'fsAction'), retry);
  key(win, pathBox, 'Enter');
  listed('/work/ws/drafts2');
  click(win, dialog.querySelector('.folder-picker-select'));
  assert.ok(dialog.hidden);
  assert.strictEqual(shown(folder), '/work/ws/drafts2');
  // The folder picked heads the button's list from now on.
  click(win, folder);
  assert.deepStrictEqual(listRows(win).map(rowName), [
    '/work/ws/drafts2',
    '/work/ws',
    '/work/other',
    CHOOSE_ROW,
    NEW_FOLDER_ROW,
  ]);

  // "Choose ..." is no folder: the button shows what it showed, and
  // the dialog opens at that folder, its New Folder row folded.
  pressRow(win, CHOOSE_ROW);
  assert.ok(!byId(win, 'model-dropdown').classList.contains('open'));
  assert.ok(!dialog.hidden);
  assert.strictEqual(shown(folder), '/work/ws/drafts2');
  assert.ok(newRow.hidden);
  assert.strictEqual(dialogListing(posted).path, '/work/ws/drafts2');
  await sleep(0);
  assert.strictEqual(
    win.document.activeElement,
    dialog.querySelector('.folder-picker-input'),
  );
  // The dialog's own New Folder button opens the row.  The user moves
  // on to another folder before the answer: neither a refusal nor the
  // folder made takes that folder's place.
  listed('/work/ws/drafts2');
  click(win, dialog.querySelector('.folder-picker-new-btn'));
  assert.ok(!newRow.hidden);
  typeInto(win, nameBox, 'late');
  click(win, dialog.querySelector('.folder-picker-new-create'));
  const moved = lastMsg(posted, 'fsAction');
  click(win, dialog.querySelector('.folder-picker-up'));
  send(win, {type: 'fsResult', token: moved.token, error: 'late exists'});
  assert.strictEqual(note.textContent, '');
  const made = '/work/ws/drafts2/late';
  send(win, {type: 'fsResult', token: moved.token, path: made});
  assert.strictEqual(dialogListing(posted).path, '/work/ws');
  // Nor is a folder asked for and answered after the dialog closed
  // stepped into.
  listed('/work/ws');
  click(win, dialog.querySelector('.folder-picker-new-create'));
  const late = lastMsg(posted, 'fsAction');
  assert.strictEqual(late.path, '/work/ws');
  const listings = ofType(posted, 'listDir').length;
  click(win, dialog.querySelector('.folder-picker-cancel'));
  send(win, {type: 'fsResult', token: late.token, path: '/work/ws/late'});
  assert.ok(dialog.hidden);
  assert.strictEqual(ofType(posted, 'listDir').length, listings);
  assert.strictEqual(shown(folder), '/work/ws/drafts2', 'Cancel picks nothing');

  // The folder picked is an edit of the form: a broadcast keeps it, and
  // Save sends it.
  send(win, {type: 'projects', projects: []});
  press(win, panel, 'project-save');
  assert.strictEqual(
    lastMsg(posted, 'saveProject').project.settings.default_work_dir,
    '/work/ws/drafts2',
  );
});

/** The folders the page asked the daemon to check before taking them. */
function workDirChecks(posted) {
  return ofType(posted, 'listDir').filter(m =>
    String(m.token).startsWith('workdir:'),
  );
}

/** Answer the page's last working-directory check: the folder exists. */
function confirmWorkDir(win, posted) {
  const check = workDirChecks(posted).pop();
  send(win, {type: 'dirListing', token: check.token, path: check.path, entries: []});
}

/** Send `prompt` from the input box. */
function submit(win, posted, prompt) {
  typeInto(win, byId(win, 'task-input'), prompt);
  click(win, byId(win, 'send-btn'));
  return lastMsg(posted, 'submit');
}

test('the chat header\u2019s project drop-down puts the chat in a project; the chat then runs in the project\u2019s default folder, on which the header\u2019s folder drop-down is locked: a folder picked there has no say', () => {
  // No page script: the sidebar's row opens nothing, the rest works.
  const {win, posted, getState} = openPage([]);
  click(win, byId(win, 'projects-row'));
  assert.strictEqual(projectsTabs(win).length, 0);
  const wrap = byId(win, 'chat-project-wrap');
  const select = byId(win, 'chat-project');
  const folders = byId(win, 'chat-workdir');
  /** The header's folder drop-down shows `dir`, takes no pick and says why. */
  const locked = dir => {
    assert.strictEqual(currentDir(win), dir);
    assert.ok(folders.disabled);
    assert.strictEqual(
      folders.title,
      'This chat runs in the default working directory of its project: ' + dir,
    );
  };
  assert.ok(wrap.hidden && byId(win, 'chat-project-sep').hidden, 'no project');
  assert.strictEqual(ofType(posted, 'getProjects').length, 1, 'asked at start');

  const paper = project('p1', 'Paper', {
    settings: {default_work_dir: '/work/paper', use_web_browser: false, max_budget: 7},
  });
  const site = project('p2', 'Site');
  send(win, {type: 'projects', projects: [paper, site], chatProjects: {}});
  assert.ok(!wrap.hidden && !byId(win, 'chat-project-sep').hidden);
  assert.deepStrictEqual(optionLabels(select), ['Default', 'Paper', 'Site']);
  assert.strictEqual(select.value, '');
  assert.strictEqual(wrap.querySelector('.chat-header-select-label').textContent, 'Default');
  // Task Info names the budget the chat's next task runs under: the
  // Settings sheet's for a chat in no project.
  const budget = byId(win, 'meta-max-budget');
  assert.strictEqual(budget.textContent, '$25.00');
  // In no project the chat runs in the folder picked in the header.
  pickWorkDir(win, '/work/other');
  confirmWorkDir(win, posted);
  assert.strictEqual(lastMsg(posted, 'pickWorkDir').workDir, '/work/other');
  assert.strictEqual(currentDir(win), '/work/other');
  assert.ok(!folders.disabled);

  // A chat the daemon has not created yet: the page keeps the pick and
  // sends it with the chat's first task.
  pickOption(win, select, 'p1');
  assert.strictEqual(lastMsg(posted, 'setChatProject'), null);
  assert.strictEqual(wrap.querySelector('.chat-header-select-label').textContent, 'Paper');
  const tabId = win._testApi.getActiveTabId();
  assert.deepStrictEqual(plain(getState().tabProjectPicks), {[tabId]: 'p1'});
  assert.strictEqual(budget.textContent, '$7.00', 'the budget of Paper');
  // The chat runs in the project's folder from now on, whatever was
  // picked for it in the header, whose drop-down is locked on that
  // folder.  Nothing is asked of the daemon, whose default folder
  // stays as it is; a repaint of the projects changes nothing.
  locked('/work/paper');
  const checks = workDirChecks(posted).length;
  send(win, {type: 'projects', projects: [paper, site]});
  assert.strictEqual(workDirChecks(posted).length, checks);
  locked('/work/paper');
  assert.strictEqual(select.value, 'p1', 'the pick outlives a repaint');

  // The task is sent with the project's folder.  Paper has a "Use web
  // tools" of its own, which the daemon applies to the run: the
  // Settings sheet's is not sent over it.
  const first = submit(win, posted, 'write it');
  assert.strictEqual(first.projectId, 'p1');
  assert.strictEqual(first.workDir, '/work/paper');
  assert.ok(!('useWebTools' in first));
  send(win, {type: 'task_events', events: [], task: 'write it', tabId, chat_id: 'c9'});
  send(win, {type: 'chatProject', chatId: 'c9', projectId: 'p1'});
  assert.strictEqual(select.value, 'p1');
  assert.strictEqual(budget.textContent, '$7.00', 'the daemon\u2019s word for the chat');
  send(win, {type: 'task_done', tabId});
  locked('/work/paper');

  // A chat the daemon has: the pick is the daemon's to store, and the
  // chat runs in the new project's folder (Site has none: the default
  // folder of the Settings sheet).
  pickOption(win, select, 'p2');
  assert.deepStrictEqual(plain(lastMsg(posted, 'setChatProject')), {
    type: 'setChatProject',
    chatId: 'c9',
    projectId: 'p2',
  });
  assert.strictEqual(select.value, 'p2');
  locked('/work/ws');
  assert.strictEqual(budget.textContent, '$25.00', 'Site has no budget of its own');
  send(win, {type: 'chatProject', chatId: 'c9', projectId: 'p2'});
  // Site leaves "Use web tools" to the product: the chat's next task
  // is sent with the Settings sheet's.
  const next = submit(win, posted, 'and publish it');
  assert.deepStrictEqual(
    [next.prompt, next.useWebTools, 'projectId' in next, next.workDir],
    ['and publish it', true, false, '/work/ws'],
  );
  // Another page puts the chat back in Paper, then takes it out of its
  // project: its folder follows.  In no project the chat is back in
  // the folder picked for it in the header, which takes picks again.
  send(win, {type: 'chatProject', chatId: 'c9', projectId: 'p1'});
  locked('/work/paper');
  send(win, {type: 'chatProject', chatId: 'c9', projectId: ''});
  assert.strictEqual(select.value, '');
  assert.strictEqual(currentDir(win), '/work/other');
  assert.ok(!folders.disabled);
  assert.ok(!folders.title.includes('project'));
  assert.strictEqual(lastMsg(posted, 'setWorkDir'), null, 'no default was written');
  // A deleted project is no pick any more.
  send(win, {type: 'chatProject', chatId: 'c9', projectId: 'p2'});
  send(win, {type: 'projects', projects: [paper]});
  assert.deepStrictEqual(optionLabels(select), ['Default', 'Paper']);
  assert.strictEqual(select.value, '');
  send(win, {type: 'projects', projects: []});
  assert.ok(wrap.hidden);
});

test('a prompt sent right after a project is picked goes out at once, in the project\u2019s folder; a task for another machine names neither', () => {
  const {win, posted} = openPage([]);
  const select = byId(win, 'chat-project');
  const box = byId(win, 'task-input');
  const inFolder = dir => ({settings: {default_work_dir: dir}});
  const paper = project('p1', 'Paper', inFolder('/work/paper'));
  const blog = project('p3', 'Blog', inFolder('/work/other'));
  send(win, {type: 'projects', projects: [paper, blog], chatProjects: {}});
  send(win, {type: 'machines', machines: MACHINES});

  // Nothing is checked first: the daemon looks at the folder when the
  // task starts.
  pickOption(win, select, 'p1');
  const sent = submit(win, posted, 'write it');
  assert.deepStrictEqual(
    [sent.prompt, sent.projectId, sent.workDir],
    ['write it', 'p1', '/work/paper'],
  );
  assert.strictEqual(box.value, '');
  assert.deepStrictEqual(workDirChecks(posted), []);
  assert.strictEqual(lastMsg(posted, 'setWorkDir'), null);
  // Blog's folder is this machine's: a task for another one runs in
  // that machine's folder and in no project.
  click(win, byId(win, 'new-chat-btn'));
  pickOption(win, select, 'p3');
  assert.ok(byId(win, 'chat-workdir').disabled, 'locked on Blog\u2019s folder');
  pickMachine(win, 'gpu-box');
  assert.ok(!byId(win, 'chat-workdir').disabled, 'that machine\u2019s folders');
  const there = submit(win, posted, 'run there');
  assert.strictEqual(there.machine, 'gpu-box');
  assert.ok(!('workDir' in there) && !('projectId' in there));
});

test('a new chat\u2019s project pick outlives a reload and goes with its tab; a chat of another machine is offered no project', () => {
  const paper = project('p1', 'Paper', {
    settings: {default_work_dir: '/work/paper'},
  });
  const before = openPage([]);
  send(before.win, {type: 'projects', projects: [paper], chatProjects: {}});
  pickOption(before.win, byId(before.win, 'chat-project'), 'p1');
  const tabId = before.win._testApi.getActiveTabId();
  const state = plain(before.getState());
  // What a page that had more tabs left behind, and a damaged entry.
  state.tabProjectPicks['closed-tab'] = 'p1';
  state.tabProjectPicks.damaged = 7;

  const {win, posted, getState} = makePage({
    bodyClass: 'remote-chat',
    initialState: state,
    sourceUrl: SOURCE_URLS,
  });
  windows.push(win);
  send(win, {type: 'configData', config: CONFIG, apiKeys: KEYS});
  send(win, {
    type: 'tabs_state',
    tabs: [{tabId, chatId: '', title: 'new chat', workDir: ''}],
  });
  send(win, {type: 'projects', projects: [paper], chatProjects: {c1: 'p1'}});
  const select = byId(win, 'chat-project');
  assert.strictEqual(select.value, 'p1', 'the pick is back');
  assert.strictEqual(currentDir(win), '/work/paper', 'and so is its folder');
  pickOption(win, select, '');
  assert.strictEqual(currentDir(win), '/work/ws');
  assert.deepStrictEqual(
    plain(getState().tabProjectPicks),
    {},
    'the picks of tabs that are gone went with them',
  );
  const unassigned = submit(win, posted, 'no project');
  assert.ok(!('projectId' in unassigned));
  assert.strictEqual(unassigned.workDir, '/work/ws');
  assert.strictEqual(unassigned.useWebTools, true, 'the Settings sheet\u2019s');

  // Nothing of it asked the daemon for a folder or moved its default.
  assert.deepStrictEqual(workDirChecks(posted), []);
  assert.strictEqual(lastMsg(posted, 'setWorkDir'), null);

  // A chat of a registered machine: the projects are this daemon's.
  const remote = openPage([]);
  send(remote.win, {type: 'projects', projects: [paper], chatProjects: {}});
  send(remote.win, {type: 'machines', machines: MACHINES});
  pickOption(remote.win, byId(remote.win, 'chat-project'), 'p1');
  pickMachine(remote.win, 'gpu-box');
  assert.ok(byId(remote.win, 'chat-project-wrap').hidden);
  const sent = submit(remote.win, remote.posted, 'run there');
  assert.strictEqual(sent.machine, 'gpu-box');
  assert.ok(!('projectId' in sent), 'a task for another machine names none');
});

test('a shared project says so on its panel; one another user shared is shown, not edited: no pin, no API keys, no Delete, Cancel and Save', () => {
  const {win, posted} = openPage();
  const host = openProjects(win);
  const ALICE = 'alice@example.com';
  const projects = [
    project('p1', 'Paper', {access: 'owner', sharedBy: '', sharedWith: 2}),
    project('p2', 'Site', {access: 'owner', sharedBy: '', sharedWith: 0}),
    project('p3', 'Archive', {
      access: 'read',
      sharedBy: ALICE,
      sharedWith: 0,
      settings: {max_budget: 3},
    }),
    project('p4', 'Lab', {access: 'full', sharedBy: ALICE, sharedWith: 0}),
    // A daemon that does not share says nothing: the user's own.
    project('p5', 'Old'),
  ];
  send(win, {type: 'projects', projects, chatProjects: {}});
  /** The line at the top of project `id`'s panel, null while hidden. */
  const line = id => {
    const el = panelOf(host, id).querySelector('.project-sharing');
    assert.strictEqual(el, panelOf(host, id).firstElementChild, 'at the top');
    return el.hidden ? null : el.textContent;
  };
  // The line of a panel that takes no edit says why.
  const OWNERS = '. Only its owner can change its settings.';
  assert.deepStrictEqual(['p1', 'p2', 'p3', 'p4', 'p5'].map(line), [
    'Shared with 2 users',
    null,
    'Shared by ' + ALICE + ', read-only' + OWNERS,
    'Shared by ' + ALICE + ', full access' + OWNERS,
    null,
  ]);
  /** What the panel of project `id` offers its user. */
  const offers = id => {
    const panel = panelOf(host, id);
    const shown = selector =>
      Array.from(panel.querySelectorAll(selector)).filter(
        el => !el.closest('[hidden]'),
      );
    return {
      editable: shown('input, textarea, button').some(c => !c.disabled),
      pin: shown('.project-pin-btn').length,
      keyGroups: shown('.config-subpanel-toggle').length,
      buttons: shown('.project-actions button').map(b => b.textContent),
    };
  };
  const OWNER = {
    editable: true,
    pin: 1,
    keyGroups: 4,
    buttons: ['Delete', 'Cancel', 'Save'],
  };
  const GUEST = {editable: false, pin: 0, keyGroups: 0, buttons: []};
  assert.deepStrictEqual(
    ['p1', 'p2', 'p3', 'p4', 'p5'].map(offers),
    [OWNER, OWNER, GUEST, GUEST, OWNER],
  );
  // The shared panel shows the project's settings, and every control of
  // it is dead: a press that reaches a button sends nothing.
  const archive = panelOf(host, 'p3');
  assert.strictEqual(archive.querySelector('.project-name').value, 'Archive');
  assert.strictEqual(archive.querySelector('.project-max-budget').value, '3');
  assert.ok(archive.classList.contains('project-shared'));
  const from = posted.length;
  for (const cls of ['project-save', 'project-pin-btn', 'project-delete'])
    press(win, archive, cls);
  assert.deepStrictEqual(plain(posted.slice(from)), []);
  assert.ok(archive.querySelector('.project-confirm').hidden);

  // The lock follows the daemon: the panel of a project that is the
  // user's own takes edits again.
  projects[2] = project('p3', 'Archive', {access: 'owner', sharedWith: 1});
  send(win, {type: 'projects', projects, chatProjects: {}});
  assert.strictEqual(line('p3'), 'Shared with 1 user');
  assert.deepStrictEqual(offers('p3'), OWNER);
  assert.ok(!archive.classList.contains('project-shared'));
  press(win, archive, 'project-pin-btn');
  assert.deepStrictEqual(plain(lastMsg(posted, 'setProjectPinned')), {
    type: 'setProjectPinned',
    projectId: 'p3',
    pinned: true,
  });
});

test('the chat header\u2019s drop-down offers no project shared read-only, and the chat another user shared has none: only its owner moves a chat', () => {
  const {win, posted} = openPage([]);
  const tab = posted.find(m => m.type === 'ready').tabId;
  const wrap = byId(win, 'chat-project-wrap');
  const select = byId(win, 'chat-project');
  const projects = [
    project('p1', 'Paper', {access: 'owner'}),
    project('p2', 'Lab', {access: 'full', sharedBy: 'alice@example.com'}),
    project('p3', 'Archive', {access: 'read', sharedBy: 'alice@example.com'}),
  ];
  send(win, {type: 'projects', projects, chatProjects: {}});
  assert.ok(!wrap.hidden);
  assert.deepStrictEqual(optionLabels(select), ['Default', 'Paper', 'Lab']);
  // A chat that is in a project now shared read-only still names it.
  send(win, {type: 'task_events', tabId: tab, events: [], task: 't', chat_id: 'c1'});
  send(win, {type: 'projects', projects, chatProjects: {c1: 'p3'}});
  assert.deepStrictEqual(optionLabels(select), ['Default', 'Paper', 'Lab', 'Archive']);
  assert.strictEqual(select.value, 'p3');
  // The daemon says the chat is another user's: no drop-down, until it
  // says the chat is the user's own.
  send(win, {
    type: 'status',
    tabId: tab,
    running: false,
    access: 'full',
    sharedBy: 'alice@example.com',
  });
  assert.ok(wrap.hidden && byId(win, 'chat-project-sep').hidden);
  send(win, {type: 'status', tabId: tab, running: false, access: 'owner'});
  assert.ok(!wrap.hidden && !byId(win, 'chat-project-sep').hidden);
});

test('the page names the product by its brand, and a panel is blank while the daemon has sent no settings: no folder and no model is shown, and the folder list offers the ways to pick one', () => {
  // The page is served without a model name ({{MODEL_NAME}} blank).
  const {win} = makePage({
    bodyClass: 'remote-chat',
    extraScripts: ['projects.js'],
    sourceUrl: SOURCE_URLS,
    modelName: '',
    beforeScripts: w => {
      w.__BRAND__ = {productName: 'Acme Agent'};
    },
  });
  windows.push(win);
  send(win, {type: 'configData'});
  const host = openProjects(win);
  assert.ok(host.querySelector('.projects-intro').textContent.includes('Acme Agent'));
  click(win, host.querySelector('.projects-new-btn'));
  const panel = newPanel(host);
  const folder = folderButton(panel);
  assert.strictEqual(shown(folder), '');
  click(win, folder);
  assert.deepStrictEqual(listRows(win).map(rowName), [
    CHOOSE_ROW,
    NEW_FOLDER_ROW,
  ]);
  click(win, folder);
  assert.ok(!byId(win, 'model-dropdown').classList.contains('open'));
  assert.strictEqual(shown(modelButton(panel)), '');
  assert.ok(!/same as/i.test(host.textContent));
  assert.strictEqual(panel.querySelector('.project-max-budget').value, '');
  assert.ok(
    all(win, '.project-panel input[type="password"], .project-panel input[type="text"]').every(
      i => i.value === '',
    ),
    'no key and no name',
  );
  // The daemon names its default model: the button shows it.
  send(win, {type: 'models', models: MODELS, selected: 'base'});
  assert.strictEqual(shown(modelButton(panel)), 'base');
});

folderDialogTest.then(() => report('projectsPage'));
