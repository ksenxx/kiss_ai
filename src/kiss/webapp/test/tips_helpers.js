// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// Helpers shared by the tips suites (tipsWindow, tipsSettingsButton,
// ui_antipattern_tips_dialog, tipsOptOutDaemon_sweep1030,
// tipsDaemonOptOutNoAutoOpen_wave3): the parts of the mounted
// <kiss-tips-panel>, the checks that it is a region in the flow of the
// page and no dialog over it, the opt-out box behind the Tips button
// and a three-tip Markdown fixture.

'use strict';

const assert = require('assert');
const fs = require('fs');
const path = require('path');
const {newDom, MEDIA} = require('./simplify2_harness');

/** The bare chat page running only tips.js with cfg and optional stored values. */
function loadTipsPage(cfg, storage) {
  const win = newDom('outside-only');
  win.localStorage.clear();
  for (const k of Object.keys(storage || {})) {
    win.localStorage.setItem(k, storage[k]);
  }
  win.eval(`window.__TIPS__ = ${JSON.stringify(cfg)};`);
  win.eval(fs.readFileSync(path.join(MEDIA, 'tips.js'), 'utf8'));
  return win;
}

/** The mounted tips host, or null when closed. */
function tipsHost(win) {
  return win.document.body.querySelector('kiss-tips-panel');
}

/**
 * The mounted tips and their controls: `{host, root, body, counter,
 * prev, next, close}`, `root` the shadow root.  Fails when no panel is
 * mounted in the page or it has no shadow root.
 */
function panelParts(win) {
  const host = tipsHost(win);
  assert.ok(host, 'kiss-tips-panel must be mounted in the page');
  const root = host.shadowRoot;
  assert.ok(root, 'kiss-tips-panel must use shadow DOM');
  return {
    host,
    root,
    body: root.querySelector('.tips-body'),
    counter: root.querySelector('.tips-counter'),
    prev: root.querySelector('.tips-prev'),
    next: root.querySelector('.tips-next'),
    close: root.querySelector('.tips-close'),
  };
}

// What makes an element a dialog: the tips are none and bring none.
const DIALOG_SELECTOR =
  'dialog, [role="dialog"], [role="alertdialog"], [aria-modal]';

/**
 * The page's own elements that are, or claim to be, a dialog, by id
 * (chat.html ships a few, the date popover of the Filter menu among
 * them): what a tips test compares before and after the tips open.
 * The tips' shadow root is searched by assertTipsInline.
 */
function pageDialogs(win) {
  return Array.from(
    win.document.querySelectorAll(DIALOG_SELECTOR),
    el => el.id || el.tagName,
  );
}

/**
 * The open tips are a region named "Tips" in the flow of the page, and
 * nothing is a dialog or lies over the page on their account: the page
 * has the dialogs it had before they opened (`dialogsBefore`, from
 * pageDialogs), the tips sit inside none of them, and their shadow
 * root holds no dialog, no overlay element and no rule that lays a box
 * over the page or dims it.  jsdom lays nothing out, so the rules are
 * read from the stylesheet the component embeds; the boxes themselves
 * are measured in Chromium (tests/webapp/test_tips_window.py).
 */
function assertTipsInline(win, dialogsBefore) {
  const {host, root} = panelParts(win);
  assert.deepStrictEqual(
    pageDialogs(win),
    dialogsBefore,
    'opening the tips adds no dialog to the page',
  );
  assert.strictEqual(
    host.closest(DIALOG_SELECTOR),
    null,
    'the tips are not inside a dialog',
  );
  assert.strictEqual(
    root.querySelector(DIALOG_SELECTOR),
    null,
    'nothing in the shadow root is a dialog',
  );
  assert.strictEqual(
    root.querySelector('.tips-overlay'),
    null,
    'no overlay element',
  );
  const region = root.querySelector('.tips-panel');
  assert.strictEqual(region.getAttribute('role'), 'region');
  assert.strictEqual(region.getAttribute('aria-label'), 'Tips');
  assert.strictEqual(region.parentNode, root, 'nothing wraps the region');
  const css = root.querySelector('style').textContent;
  // The one positioned box is the Copy button of a code block, in the
  // corner of its own block.
  const positioned = {};
  for (const [, selector, decls] of css.matchAll(/([^{}]+)\{([^{}]*)\}/g)) {
    const position = /(?:^|[;\s])position:\s*([a-z-]+)/.exec(decls);
    if (position) positioned[selector.trim()] = position[1];
  }
  assert.deepStrictEqual(
    positioned,
    {'.tips-code': 'relative', '.tips-copy': 'absolute'},
    'no box of the tips is laid over the page',
  );
  for (const layer of [/\binset\s*:/, /z-index/, /scrim/, /backdrop/]) {
    assert.doesNotMatch(css, layer, 'no layer over the page, no dimming');
  }
}

/**
 * A click on `target`, a control of the page outside the tips, reaches
 * it and leaves the tips open: they cover nothing, and no click outside
 * closes them.
 */
function assertPageTakesClick(win, target) {
  const host = tipsHost(win);
  assert.ok(host, 'the tips are open');
  assert.ok(!host.contains(target), 'test setup: a target outside the tips');
  let reached = 0;
  const onClick = () => reached++;
  target.addEventListener('click', onClick);
  const notCancelled = target.dispatchEvent(
    new win.MouseEvent('click', {bubbles: true, cancelable: true}),
  );
  target.removeEventListener('click', onClick);
  assert.strictEqual(reached, 1, 'the click reaches its target');
  assert.strictEqual(notCancelled, true, 'the tips cancel no click outside');
  assert.strictEqual(tipsHost(win), host, 'a click outside leaves them open');
}

/** Open the tips from the Tips button and return the opt-out checkbox. */
function openOptOutBox(win) {
  win.document.getElementById('tips-btn').click();
  const host = tipsHost(win);
  assert.ok(host, 'the Tips button opens the tips');
  return host.shadowRoot.querySelector('.tips-optout-input');
}

/** Close the open tips with their close button. */
function closeTips(win) {
  tipsHost(win).shadowRoot.querySelector('.tips-close').click();
  assert.strictEqual(tipsHost(win), null);
}

const THREE_TIPS = [
  '## First tip\n\n- alpha\n- beta',
  'Second tip with **bold** text.',
  '### Third tip\n\n`code` here.',
];

module.exports = {
  loadTipsPage,
  tipsHost,
  panelParts,
  pageDialogs,
  assertTipsInline,
  assertPageTakesClick,
  openOptOutBox,
  closeTips,
  THREE_TIPS,
};
