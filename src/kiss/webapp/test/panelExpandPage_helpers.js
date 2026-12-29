// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// What the suites of the panels that fill the window on the real page
// share (test/panelExpandPage.test.js and the suites that show more
// panels on that page): the page itself, styled as served, where a
// panel keeps its button, and what is true of a panel that has its
// button, fills the window or gave the window back.

/* global require, module */

'use strict';

const assert = require('assert');
const {
  makePage: makeChatPage,
  send,
  click,
  stubRaf,
  stubDesktop,
} = require('./simplify2_harness');
const {key} = require('./ui_antipattern_harness');
const {installTokenisedCss} = require('./designTokens');

// Where a panel of each kind keeps its button: the rows whose last
// button it may be (it is in the last of them), or null for a button
// over the panel's own corner.  A sub panel of the right sidebar
// that has one keeps it in the row of its search box; the
// Recommendations, whose search row heads them only while they fill
// the window, keep it at their size in the sidebar in the group of
// buttons over their card's corner.  A suite whose page has more
// panels adds their rows.
const ROWS = [
  [
    '.meta-section',
    ':scope > .meta-section-top, ' +
      ':scope:not(.kiss-expanded) > .meta-section-body > .recommendation-tools',
  ],
  ['#app', null],
  ['#content-pane', ':scope > #content-tab-bar'],
  ['#settings-panel', null],
  ['#tricks-panel', null],
  ['#folder-picker', '.folder-picker-hdr'],
  ['#signin-modal', null],
  ['kiss-tips-panel', null],
];

/**
 * Lay out the section bodies of the right sidebar, which jsdom does
 * not: each is `height` px tall, as in a sidebar whose expanded
 * bodies share it equally (test/metaPanelSections.test.js), in a
 * sidebar tall enough for them all, so that nothing of it is cut off.
 * Every other element keeps jsdom's empty geometry.
 */
function layOutSectionBodies(win, height) {
  const proto = win.Element.prototype;
  const jsdomRect = proto.getBoundingClientRect;
  proto.getBoundingClientRect = function () {
    if (this.id === 'meta-panel')
      return {top: 0, bottom: 10000, height: 10000, left: 0, right: 300, width: 300};
    if (!this.classList.contains('meta-section-body'))
      return jsdomRect.call(this);
    return {top: 0, bottom: height, height, left: 0, right: 300, width: 300};
  };
}

/**
 * Boot a connected page with every script the panels of a suite
 * need.  `desktop` (default true) is the docked layout, false the
 * narrow one, whose side panels are drawers; the stylesheets are
 * installed with the width-gated blocks of that layout applied.
 * `bodyHeight` lays the section bodies of the right sidebar out that
 * tall.  `extraScripts` names the page scripts of the suite's own
 * panels, and `beforeScripts(win)` gives the window what those need
 * before they load.  The exceptions the page leaves uncaught are kept
 * for `closePage`.
 */
function makePage(opts) {
  const {
    desktop = true,
    bodyHeight = 0,
    extraScripts = [],
    beforeScripts,
  } = opts || {};
  const errors = [];
  const {win, posted} = makeChatPage({
    bodyClass: 'remote-chat',
    extraScripts: [
      'marked.min.js',
      'projects.js',
      'tips.js',
      'panelExpand.js',
    ].concat(extraScripts),
    // The name the coverage gate finds panelExpand.js by.
    sourceUrl: {'panelExpand.js': 'panel-expand.js'},
    beforeScripts(w) {
      const applyMedia = desktop ? /\(width >= 900px\)/ : /\(width < 900px\)/;
      stubRaf(w);
      stubDesktop(w, desktop);
      if (beforeScripts) beforeScripts(w);
      for (const name of ['main.css', 'remote-codex.css'])
        installTokenisedCss(w, name, {applyMedia});
      if (bodyHeight) layOutSectionBodies(w, bodyHeight);
      w.addEventListener('error', e => errors.push(e.message));
    },
  });
  send(win, {type: 'daemonStatus', connected: true});
  return {win, doc: win.document, posted, PE: win.PanelExpand, errors};
}

/** End a test: the page left no exception uncaught, and its timers go. */
function closePage(page) {
  assert.deepStrictEqual(page.errors, [], 'an exception was left uncaught');
  page.win.close();
}

function el(page, id) {
  return page.doc.getElementById(id);
}

/** The sub panels of the right sidebar, in order. */
function sections(page) {
  return Array.from(page.doc.querySelectorAll('#meta-panel > .meta-section'));
}

/** The name of a sub panel of the right sidebar: what it is labelled with. */
function sectionName(section) {
  return section.getAttribute('aria-label');
}

/** What `panel` keeps its button in: the last of its header rows, or itself. */
function rowOf(panel) {
  const [, row] = ROWS.find(([selector]) => panel.matches(selector));
  return row ? Array.from(panel.querySelectorAll(row)).pop() : panel;
}

/** The expand button of `panel`. */
function buttonOf(panel) {
  return rowOf(panel).querySelector(':scope > .kiss-expand-btn');
}

/** An element in a few characters, for the messages of the assertions. */
function describe(node) {
  return node.id ? '#' + node.id : '.' + node.classList[0];
}

function computedDisplay(page, node) {
  return page.win.getComputedStyle(node).display;
}

/**
 * Whether the page displays `node`: neither it nor anything that
 * holds it is `display: none`.  (The body of a tabbed sub panel is
 * in the pane of its tab, and a fold takes the panes away, so the
 * body's own display says nothing of a fold.)
 */
function displayed(page, node) {
  for (let up = node; up; up = up.parentElement)
    if (computedDisplay(page, up) === 'none') return false;
  return true;
}

/**
 * `panel` has its one button, named for `name` and ready to expand:
 * the last child of the panel's header row, or over the corner of a
 * panel without one.
 */
function assertButton(panel, name) {
  const row = rowOf(panel);
  const button = row.lastElementChild;
  const corner = row === panel;
  const why = describe(panel);
  assert.ok(button.matches('button.kiss-expand-btn'), why + ': last in row');
  assert.strictEqual(
    row.querySelectorAll(':scope > .kiss-expand-btn').length,
    1,
    why + ': one button',
  );
  assert.strictEqual(button.getAttribute('aria-label'), 'Expand ' + name);
  assert.strictEqual(button.dataset.tooltip, 'Expand ' + name);
  assert.strictEqual(button.getAttribute('aria-expanded'), 'false', why);
  assert.strictEqual(button.classList.contains('kiss-expand-corner'), corner);
  assert.strictEqual(panel.classList.contains('kiss-expand-host'), corner);
}

/**
 * `panel`, whose name is `name`, fills the window, alone: it wears
 * the class, <body> says so, every element between the two is on the
 * path and nothing else is, and the button closes.
 */
function assertFills(page, panel, name) {
  const {doc, PE} = page;
  const path = [];
  for (let up = panel.parentElement; up !== doc.body; up = up.parentElement)
    path.unshift(describe(up));
  const button = buttonOf(panel);
  assert.strictEqual(PE.expanded(), panel, name + ' fills the window');
  assert.deepStrictEqual(
    Array.from(doc.querySelectorAll('.kiss-expanded'), describe),
    [describe(panel)],
  );
  assert.ok(doc.body.classList.contains('kiss-panel-expanded'), name);
  assert.deepStrictEqual(
    Array.from(doc.querySelectorAll('.kiss-expand-path'), describe),
    path,
    'the path of ' + name,
  );
  assert.strictEqual(button.getAttribute('aria-expanded'), 'true', name);
  assert.strictEqual(
    button.getAttribute('aria-label'),
    'Close expanded ' + name,
  );
}

/** No panel fills the window, and nothing of one that did is left. */
function assertBack(page, why) {
  const {doc, PE} = page;
  assert.strictEqual(PE.expanded(), null, why);
  assert.strictEqual(doc.querySelector('.kiss-expanded'), null, why);
  assert.strictEqual(doc.querySelector('.kiss-expand-path'), null, why);
  assert.ok(!doc.body.classList.contains('kiss-panel-expanded'), why);
  assert.strictEqual(
    doc.querySelector('.kiss-expand-btn[aria-expanded="true"]'),
    null,
    why,
  );
}

/**
 * `panel`, whose name is `name`, fills the window at a press of its
 * button and gives it back each way there is: the same button,
 * Escape (pressed where the keyboard is after the press, on the
 * button) and PanelExpand.close().
 */
function assertFillsAndComesBack(page, panel, name) {
  const {win, PE} = page;
  const button = buttonOf(panel);
  click(win, button);
  assertFills(page, panel, name);
  click(win, button);
  assertBack(page, name + ': its button');
  assert.strictEqual(button.getAttribute('aria-label'), 'Expand ' + name);
  click(win, button);
  key(win, button, 'Escape');
  assertBack(page, name + ': Escape');
  click(win, button);
  PE.close();
  assertBack(page, name + ': PanelExpand.close()');
}

module.exports = {
  ROWS,
  makePage,
  closePage,
  el,
  sections,
  sectionName,
  rowOf,
  buttonOf,
  describe,
  computedDisplay,
  displayed,
  assertButton,
  assertFills,
  assertBack,
  assertFillsAndComesBack,
};
