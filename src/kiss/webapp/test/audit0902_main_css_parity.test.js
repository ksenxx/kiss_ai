// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// End-to-end (JSDOM cascade) parity tests for the sibling side panels
// of media/main.css: the three panel close buttons (their grouped
// `:hover` rule is not checked: jsdom's cascade cannot evaluate
// `:hover`).  main.css used to spell each of them out as its own copy
// of the same declarations; they are grouped now, and this test pins
// that every sibling still computes to the same look, and the two in
// their panel's corner (the settings' and the promptlets') to the
// same place -- so a future edit to one panel's look must be a
// deliberate un-grouping, not an accidental drift.  The "x" of the
// Chats drawer ends a row of its own.  The rules are applied through
// jsdom's real stylesheet cascade on the real chat.html markup, not by
// reading the source text.  No panel has a dimming backdrop: the chats
// and the task info are cards that fill a phone's screen, and the
// settings and the promptlets open in the flow of the page.

'use strict';

const assert = require('assert');
const {newDom} = require('./simplify2_harness');
const {installTokenisedCss} = require('./designTokens');

// No page script runs: only main.css (its design tokens inlined, as
// jsdom resolves no var()) is applied to the real chat.html markup.
function makeDom() {
  const win = newDom('outside-only');
  installTokenisedCss(win, 'main.css');
  return win;
}

function styleOf(win, el, props) {
  const cs = win.getComputedStyle(el);
  const out = {};
  for (const p of props) out[p] = cs.getPropertyValue(p);
  return out;
}

function assertSiblingsAgree(win, ids, props, label) {
  const els = ids.map(id => {
    const el = win.document.getElementById(id);
    assert.ok(el, `#${id} must exist in chat.html`);
    return el;
  });
  const first = styleOf(win, els[0], props);
  for (const p of props) {
    assert.notStrictEqual(
      first[p],
      '',
      `${label}: #${ids[0]} must declare ${p} (the rule must match)`,
    );
  }
  for (let i = 1; i < els.length; i++) {
    assert.deepStrictEqual(
      styleOf(win, els[i], props),
      first,
      `${label}: #${ids[i]} must compute the same style as #${ids[0]}`,
    );
  }
}

const CLOSE_BTNS = [
  'sidebar-close',
  'settings-panel-close',
  'tricks-panel-close',
];

function testNoPanelHasABackdrop() {
  const win = makeDom();
  for (const id of [
    'sidebar-overlay',
    'meta-overlay',
    'settings-overlay',
    'tricks-overlay',
  ])
    assert.strictEqual(
      win.document.getElementById(id),
      null,
      `#${id}: the panel has no backdrop`,
    );
  win.close();
  console.log('  ok - no panel has a backdrop');
}

function testCloseButtonsAgree() {
  const win = makeDom();
  const look = [
    'background',
    'border',
    'color',
    'font-size',
    'cursor',
    'padding',
    'border-radius',
  ];
  assertSiblingsAgree(win, CLOSE_BTNS, look, 'panel close buttons');
  // The two sheets have their "x" in their corner; that of the Chats
  // drawer is in the flow, at the right end of a row of its own.
  const corner = ['position', 'top', 'right'];
  assertSiblingsAgree(win, CLOSE_BTNS.slice(1), corner, 'corner buttons');
  assert.deepStrictEqual(
    styleOf(win, win.document.getElementById('sidebar-close'), [
      'position',
      'align-self',
    ]),
    {position: 'static', 'align-self': 'flex-end'},
  );
  // The bottom sheet's close button sits above its own list pane.
  assert.strictEqual(
    styleOf(win, win.document.getElementById('tricks-panel-close'), [
      'z-index',
    ])['z-index'],
    '1',
    '#tricks-panel-close stacks above its list',
  );
  win.close();
  console.log('  ok - the three panel close buttons compute the same look');
}

function main() {
  testNoPanelHasABackdrop();
  testCloseButtonsAgree();
  console.log('all audit0902 css-parity tests passed');
}

main();
