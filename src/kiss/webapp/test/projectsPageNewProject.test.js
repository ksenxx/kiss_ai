// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// End-to-end (jsdom) test of Projects outside the Chats list
// (projectsPage.test.js) for the panel of a new project:
//
// * the sidebar's Projects row, between the "+ New" row and the
//   Settings row, opens the Projects page as a tab of the chat window;
// * "New project" shows a settings panel pre-filled with the product's
//   settings: the name first, then the description, one row with the
//   max budget, the default model and the default working directory
//   (the last two one widget, the Settings sheet's), a row with the
//   fallback model of a refused request (that widget again), the check
//   boxes two to a row, the groups that fold ("Sounds" and
//   "Notifications", then the keys with the two subscription boxes in
//   their groups), then Cancel and Save, and a pin button in the corner.

'use strict';

const assert = require('assert');
const {send, click, byId} = require('./simplify2_harness');
const {makeRunner, all} = require('./ui_antipattern_harness');
const {installTokenisedCss} = require('./designTokens');
const {LEADING_PROJECT_ROWS} = require('./pageVariant_helpers');
const {
  windows,
  CONFIG,
  KEYS,
  openPage,
  projectsTabs,
  openProjects,
  newPanel,
  press,
  fill,
  boxes,
  modelButton,
  folderButton,
  shown,
  defaultsRow,
  gridColumns,
  toggleLabels,
} = require('./projectsPage_helpers');

const {test, report} = makeRunner({windows});

test('the Projects row, between the "+ New" and Settings rows, opens the Projects page in a tab; New project shows a panel pre-filled with the product\u2019s settings', () => {
  const {win} = openPage();
  const chatTabId = win._testApi.getActiveTabId();
  const row = byId(win, 'projects-row');
  assert.strictEqual(row.textContent, 'Projects');
  assert.ok(row.querySelector('svg'), 'the row carries its icon');
  assert.deepStrictEqual(
    [row.previousElementSibling.id, row.nextElementSibling.id],
    ['new-chat-row', 'settings-row'],
    'the row sits between "+ New" and Settings',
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

  // The rows, in order: the ones a build of the page puts first
  // (pageVariant_helpers.js; hidden for a new project), the machine
  // the project is on (hidden while the page knows of one machine
  // only), the pin (set in the corner by main.css), the name, the
  // description, the budget
  // with the model and the folder, the fallback model of a refused
  // request, the check boxes, the groups that fold, then Cancel and
  // Save.
  installTokenisedCss(win, 'main.css');
  assert.strictEqual(
    win.getComputedStyle(newButton).display,
    'none',
    'main.css takes the hidden button off the page',
  );
  const sheet = byId(win, 'settings-panel');
  const rows = Array.from(panel.children);
  for (const leading of LEADING_PROJECT_ROWS) {
    const row = rows.shift();
    assert.ok(row.classList.contains(leading) && row.hidden, leading);
  }
  const machineLine = rows.shift();
  assert.ok(machineLine.classList.contains('project-machine') && machineLine.hidden);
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
  const [sheetRow, sheetFallbackRow] = sheet.querySelectorAll(
    '.config-defaults-row',
  );
  assert.deepStrictEqual(defaultsRow(sheetRow), defaultsRow(rows[3]));
  assert.strictEqual(gridColumns(win, rows[3]), 3, 'one row for the three');
  assert.strictEqual(gridColumns(win, sheetRow), 3);
  // The fallback model of a refused request has the next row to
  // itself, the Settings sheet's: the same widget, as wide as the row.
  assert.ok(rows[4].classList.contains('config-defaults-row'));
  assert.deepStrictEqual(defaultsRow(rows[4]), [
    ['Fallback model on a content-policy refusal', 'list of fallbacks'],
  ]);
  assert.deepStrictEqual(defaultsRow(sheetFallbackRow), defaultsRow(rows[4]));
  for (const row of [rows[4], sheetFallbackRow]) {
    const cell = row.firstElementChild;
    assert.strictEqual(win.getComputedStyle(cell).gridColumn, '1 / -1');
  }
  // The check boxes of the Settings sheet's grid, in its order, two
  // to a row.
  const sheetGrid = sheet.querySelector('.config-toggles');
  assert.ok(rows[5].classList.contains('config-toggles'));
  assert.deepStrictEqual(toggleLabels(rows[5]), [
    'Use web tools',
    'Use persistent memory',
    'Compaction',
    'Show/hide summaries',
    'Drive my Chrome',
  ]);
  assert.deepStrictEqual(toggleLabels(sheetGrid), toggleLabels(rows[5]));
  assert.strictEqual(gridColumns(win, rows[5]), 2);
  assert.strictEqual(gridColumns(win, sheetGrid), 2);
  // The groups that fold follow, each folded, in the order of the
  // Settings sheet's: "Sounds" and "Notifications" for the chats of
  // the project, then the keys; "Claude Code" and "Codex" start with
  // the box that bills a subscription.
  const keyRows = rows.filter(r => r.classList.contains('config-subpanel'));
  assert.deepStrictEqual(
    keyRows.map(r => rows.indexOf(r)),
    [7, 8, 9, 10, 11, 12],
    'the groups follow the check boxes',
  );
  assert.deepStrictEqual(
    keyRows.map(r => r.querySelector('.config-subpanel-toggle').textContent),
    ['Sounds', 'Notifications', 'API Keys', 'Amazon Bedrock', 'Claude Code', 'Codex'],
  );
  for (const group of keyRows) {
    const toggle = group.firstElementChild;
    assert.strictEqual(toggle.getAttribute('aria-expanded'), 'false');
    assert.ok(toggle.nextElementSibling.hidden, toggle.textContent + ' is folded');
  }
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
    // What this browser plays and is notified of.
    send_sound: true,
    finish_sound: true,
    notify_finished: true,
    notify_question: true,
    notify_desktop: false,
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

report('projectsPageNewProject');
