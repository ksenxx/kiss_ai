// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// End-to-end (jsdom) test of the rows of the Chats panel's Filter and
// group menu (media/chat.html, media/main.js "The Filter and group
// menu"): one row per filter and a Group by row, each with a submenu.
// What a row does is in historyFilterMenu.test.js.

'use strict';

const assert = require('assert');
const {makePage} = require('./simplify2_harness');
const {test, report} = require('./ui_antipattern_harness').makeRunner();
const {
  filterSubmenu,
  filterOptions,
  filterRow,
  filterRowValue,
} = require('./history_helpers');

const KEYS = [
  'status',
  'favorites',
  'cron',
  'date',
  'sea',
  'tag',
  'machine',
  'workdir',
  'group',
];

/** The Filter and group button. */
function button(win) {
  return win.document.getElementById('history-filter-btn');
}

test('the menu has a row and a submenu per filter, then Group by; the Filters panel is gone', () => {
  const {win} = makePage();
  const doc = win.document;
  const menu = doc.getElementById('history-filter-menu');
  assert.strictEqual(button(win).getAttribute('popovertarget'), menu.id);
  assert.strictEqual(menu.getAttribute('popover'), 'auto');
  const rows = Array.from(menu.querySelectorAll(':scope > .fg-row'));
  assert.deepStrictEqual(
    rows.map(r => [r.dataset.fg, r.querySelector('.fg-row-name').textContent]),
    [
      ['status', 'Status'],
      ['favorites', 'Favorites'],
      ['cron', 'Cron tasks'],
      ['date', 'Date'],
      ['sea', 'SEA'],
      ['tag', 'Tag'],
      ['machine', 'Machine'],
      ['workdir', 'Work dir'],
      ['group', 'Group by'],
    ],
  );
  for (const row of rows) {
    const sub = filterSubmenu(win, row.dataset.fg);
    assert.strictEqual(row.nextElementSibling, sub, row.dataset.fg);
    assert.strictEqual(row.getAttribute('popovertarget'), sub.id);
    assert.strictEqual(row.getAttribute('popovertargetaction'), 'show');
    assert.strictEqual(sub.getAttribute('popover'), 'auto');
    assert.strictEqual(row.getAttribute('aria-expanded'), 'false');
  }
  // A hairline parts Group by from the filters.
  assert.ok(filterRow(win, 'group').previousElementSibling.classList.contains('fg-sep'));
  assert.deepStrictEqual(
    KEYS.map(key => filterRowValue(win, key)),
    ['All', 'All', 'Hidden', 'All', 'All', 'All', 'All', 'All', 'Project'],
  );
  assert.deepStrictEqual(filterOptions(win, 'group'), ['Project', 'Chat', 'None']);
  assert.strictEqual(button(win).getAttribute('aria-label'), 'Filter and group');
  assert.strictEqual(button(win).dataset.tooltip, 'Filter and group');
  assert.ok(!button(win).classList.contains('is-filtered'));
  for (const gone of [
    '#history-view-toggle',
    '#history-filters-panel',
    '#history-filters-toggle',
    '.hf-chip',
  ]) {
    assert.strictEqual(doc.querySelector(gone), null, gone);
  }
  win.close();
});

report('historyFilterMenuRows');
