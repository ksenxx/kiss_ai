// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// End-to-end test: every suggestion the daemon's `recommendations`
// reply paints in the RECOMMENDATIONS subpanel sits in its own bordered
// box (1px solid, rounded).
// The page is booted with the real chat.html, main.css and main.js;
// jsdom cannot resolve var() colours, so the test checks the border's
// style and width (literal values) and the rounded corners.

'use strict';

const assert = require('assert');
const {send} = require('./simplify2_harness');
const {TASKS, makePage} = require('./recommendationRowBorder_helpers');

function checkSurface() {
  const win = makePage();
  send(win, {type: 'recommendations', generatedAt: Date.now(), tasks: TASKS});
  const rows = Array.from(
    win.document.querySelectorAll(
      '#meta-recommendations-list .recommendation-row',
    ),
  );
  assert.strictEqual(rows.length, TASKS.length, 'one row per suggestion');
  for (const row of rows) {
    const cs = win.getComputedStyle(row);
    assert.strictEqual(cs.borderTopStyle, 'solid', 'top border');
    assert.strictEqual(cs.borderRightStyle, 'solid', 'right border');
    assert.strictEqual(cs.borderBottomStyle, 'solid', 'bottom border');
    assert.strictEqual(cs.borderLeftStyle, 'solid', 'left border');
    assert.strictEqual(cs.borderTopWidth, '1px', '1px border');
    assert.strictEqual(cs.borderLeftWidth, '1px', '1px border');
    assert.notStrictEqual(cs.borderRadius, '0px', 'rounded corners');
    assert.notStrictEqual(cs.borderRadius, '', 'rounded corners');
    assert.strictEqual(cs.marginBottom, '0px', 'a card has no bottom margin');
  }
  // The card ends where its sub panel does: nothing between the box
  // and the strip under the section (the section's lower boundary).
  const body = win.document.getElementById('meta-recommendations-body');
  for (const el of [body, body.querySelector('#meta-recommendations-list')]) {
    const cs = win.getComputedStyle(el);
    assert.strictEqual(cs.marginBottom, '0px', el.id + ' bottom margin');
    assert.strictEqual(cs.paddingBottom, '0px', el.id + ' bottom padding');
  }
  // An empty reply leaves nothing bordered behind.
  send(win, {type: 'recommendations', generatedAt: 0, tasks: []});
  assert.strictEqual(
    win.document.querySelectorAll(
      '#meta-recommendations-list .recommendation-row',
    ).length,
    0,
    'an empty reply clears the rows',
  );
  win.close();
}

checkSurface();
console.log('all recommendationRowBorder tests passed');
