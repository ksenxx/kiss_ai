// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// What the suites of Projects outside the Chats list share
// (projectsPage.test.js and the suites it names): the product's
// settings and models, a page that has them (openPage), the Projects
// page and its panels, and the controls of a panel: its fields, its
// check boxes, its groups that fold with the sounds and the volume of
// "Sounds", and the lists of its "Default model", "Default working
// directory" and fallback model buttons.
'use strict';

const assert = require('assert');
const {
  makePage,
  send,
  click,
  byId,
  typeInto,
  stubDesktop,
} = require('./simplify2_harness');
const {all} = require('./ui_antipattern_harness');

// The pages openPage made: a suite hands them to its runner, which
// closes them when a test has ended.
const windows = [];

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
 * `desktop` gives it the split layout (the content pane beside the
 * chat), and `prepare` is given the window before its scripts run.
 */
function openPage(scripts = ['projects.js'], desktop = false, prepare) {
  const page = makePage({
    bodyClass: 'remote-chat',
    extraScripts: scripts,
    sourceUrl: SOURCE_URLS,
    beforeScripts(win) {
      if (desktop) stubDesktop(win);
      if (prepare) prepare(win);
    },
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
  for (const box of panel.querySelectorAll('input[type="checkbox"][data-setting]')) {
    state[box.dataset.setting] = box.checked;
  }
  return state;
}

/**
 * The group of `panel` titled `title` ("Sounds", "Notifications",
 * "API Keys", ...): its header button and what it folds.
 */
function subpanel(panel, title) {
  const toggle = Array.from(panel.querySelectorAll('.config-subpanel-toggle')).find(
    button => button.textContent === title,
  );
  return {toggle, body: toggle.nextElementSibling};
}

/** The list of the sounds of the chat sound `sound` in `panel`'s "Sounds". */
function soundList(panel, sound) {
  return panel.querySelector('select[data-setting="' + sound + '_choice"]');
}

/** The volume slider of `panel`'s "Sounds". */
function volumeSlider(panel) {
  return panel.querySelector('input[data-setting="sound_volume"]');
}

/** Drag the volume slider of `panel` to `percent`, as the user does. */
function setVolume(win, panel, percent) {
  volumeSlider(panel).value = String(percent);
  firePick(win, volumeSlider(panel));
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

/** The "Fallback model on a content-policy refusal" button of `panel`. */
function fallbackButton(panel) {
  return panel.querySelector('.project-fallback-model');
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

module.exports = {
  windows,
  CONFIG,
  KEYS,
  UNCONFIRMED,
  MODELS,
  project,
  SOURCE_URLS,
  openPage,
  projectsTabs,
  openProjects,
  newPanel,
  panelOf,
  press,
  fill,
  pickOption,
  optionLabels,
  setBox,
  boxes,
  subpanel,
  soundList,
  volumeSlider,
  setVolume,
  plain,
  CHOOSE_ROW,
  NEW_FOLDER_ROW,
  modelButton,
  folderButton,
  fallbackButton,
  shown,
  defaultsRow,
  gridColumns,
  toggleLabels,
  modelListLines,
  listRows,
  rowName,
  pressRow,
  listOpenUnder,
  pickIn,
};
