// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

'use strict';

const assert = require('assert');
const {installTokenisedCss} = require('./designTokens');
const {
  makePage: makeChatPage,
  send: deliver,
  showTips,
  loadRemoteCss,
} = require('./simplify2_harness');

function installTokenCss(win) {
  installTokenisedCss(win, 'main.css');
  win.__TIPS__ = {tips: [], show: false};
}

// The send and stop buttons take their size from remote-codex.css: the
// chat page is always served with both sheets and `remote-chat` on body.
function installRemoteTokenCss(win) {
  loadRemoteCss(win, true);
  win.__TIPS__ = {tips: [], show: false};
}

// What an iPhone's browser says it is: main.js then lays the page out
// for a finger (body.remote-mobile).
const UA_IPHONE =
  'Mozilla/5.0 (iPhone; CPU iPhone OS 17_5 like Mac OS X) ' +
  'AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.5 ' +
  'Mobile/15E148 Safari/604.1';

function makePage(beforeScripts = installTokenCss, userAgent = '') {
  return makeChatPage({beforeScripts, userAgent, extraScripts: ['tips.js']});
}

// The daemon opens a file in a tab and shows it: the tab bar's X button
// is a content tab's (a chat tab has none).
function openFileTab(win) {
  deliver(win, {
    type: 'fileContent',
    name: 'a.md',
    path: '/w/a.md',
    content: '# a',
    tabId: win._testApi.getActiveTabId(),
  });
}

/** The computed styles of every element of *win* that *selector* matches. */
function rendered(win, selector) {
  const els = Array.from(win.document.querySelectorAll(selector));
  assert.ok(els.length, 'the page must render ' + selector);
  return els.map(el => win.getComputedStyle(el));
}

// The page's root font size (--theme-font-size), so a --fs-* token
// (rem) converts to the px size the user actually sees.
const ROOT_FONT_PX = 13;

function px(value) {
  const text = String(value);
  const n = parseFloat(text);
  return text.endsWith('rem') ? n * ROOT_FONT_PX : n;
}

function assertAtLeast(actual, min, what) {
  assert.ok(
    px(actual) >= min,
    what + ' must be at least ' + min + 'px, got "' + actual + '"',
  );
}

// Send and Stop are the composer's two round buttons, one size: 34px
// for a mouse, 36px for a finger.
function assertSendAndStopAre(win, size) {
  for (const id of ['send-btn', 'stop-btn']) {
    const button = win.getComputedStyle(win.document.getElementById(id));
    assert.strictEqual(button.width, size + 'px', '#' + id + ' width');
    assert.strictEqual(button.height, size + 'px', '#' + id + ' height');
  }
}

function testInputFooterButtonsHaveTheirSizes() {
  const phone = makePage(installRemoteTokenCss, UA_IPHONE).win;
  assert.ok(phone.document.body.classList.contains('remote-mobile'));
  assertSendAndStopAre(phone, 36);
  phone.close();

  const {win} = makePage(installRemoteTokenCss);
  const doc = win.document;

  assertSendAndStopAre(win, 34);
  for (const sel of ['#send-btn svg', '#stop-btn svg']) {
    for (const svg of rendered(win, sel))
      assertAtLeast(svg.width, 15, sel + ' width');
  }

  for (const id of ['menu-btn', 'upload-btn', 'tricks-btn', 'voice-btn']) {
    const svg = doc.querySelector('#' + id + ' svg');
    assert.ok(svg, '#' + id + ' must contain an svg icon');
    assertAtLeast(svg.getAttribute('width'), 16, '#' + id + ' svg width');
    assertAtLeast(svg.getAttribute('height'), 16, '#' + id + ' svg height');
  }
  // The model button is a text pill: the model's name and no icon.
  assert.deepStrictEqual(
    Array.from(doc.getElementById('model-btn').children, el => el.id),
    ['model-name'],
  );
  // The upload icon sits in the "..." menu: whichever rule sizes it there
  // (`.more-item-icon svg` today) must keep it at 16px or more.
  const uploadSvg = win.getComputedStyle(doc.querySelector('#upload-btn svg'));
  assertAtLeast(uploadSvg.width, 16, '#upload-btn svg CSS width');
  win.close();
  console.log('  ok - input-footer buttons have their sizes');
}

function testNewChatAndMoreButtonsAreBigger() {
  const {win} = makePage();
  const doc = win.document;

  const addBtn = doc.getElementById('new-chat-btn');
  assert.ok(addBtn, 'input footer must render the new-chat button');
  const bubble = addBtn.querySelector('svg');
  assert.ok(bubble, 'new-chat button must contain its chat-bubble svg');
  assertAtLeast(bubble.getAttribute('width'), 16, 'new-chat svg width');
  assertAtLeast(bubble.getAttribute('height'), 16, 'new-chat svg height');

  const moreBtn = doc.getElementById('more-btn');
  assert.ok(moreBtn, 'input footer must render the "..." button');
  const dots = moreBtn.querySelector('svg');
  assert.ok(dots, 'the "..." button must contain the ellipsis svg');
  assertAtLeast(dots.getAttribute('width'), 16, 'more-btn svg width');
  win.close();
  console.log('  ok - footer new-chat and "..." buttons are sized');
}

function testCloseButtonsAreBigger() {
  // Both stylesheets and the remote-chat body class, as the server
  // serves the page, so a remote-codex.css override is measured too.
  const {win} = makePage(installRemoteTokenCss);
  const doc = win.document;

  openFileTab(win);
  assert.ok(
    doc.querySelector('.chat-tab-close'),
    'tab bar must render a tab-header X button',
  );
  for (const [sel, min] of [
    ['.chat-tab-close', 20],
    ['#input-clear-btn', 16],
    ['#input-autocomplete-btn', 16],
    ['.search-clear-btn', 18],
  ]) {
    for (const style of rendered(win, sel)) {
      assertAtLeast(style.width, min, sel + ' width');
      assertAtLeast(style.height, min, sel + ' height');
      assertAtLeast(style.fontSize, 16, sel + ' font-size');
    }
  }

  showTips(win, ['# Tip 1\nHello']);
  const panel = doc.querySelector('kiss-tips-panel');
  assert.ok(panel && panel.shadowRoot, 'tips panel must mount a shadow root');
  // jsdom neither cascades a shadow root's <style> into getComputedStyle
  // (the close button reads `font-size: medium`) nor exposes it as a
  // CSSStyleSheet (`style.sheet` is null), so the declaration is read
  // from the stylesheet text the component embeds.
  const shadowCss = panel.shadowRoot.querySelector('style').textContent;
  const m = shadowCss.match(/\.tips-close\s*\{[^}]*font-size:\s*([0-9.]+)px/);
  assert.ok(m, 'tips.js must give .tips-close an explicit px font-size');
  assertAtLeast(m[1], 26, '.tips-close font-size');
  win.close();
  console.log('  ok - all X buttons are bigger');
}

function clickAndAssertBlurred(win, el, what) {
  el.focus();
  assert.strictEqual(
    win.document.activeElement,
    el,
    what + ' must be focusable in this harness (test setup)',
  );
  // A pointer click (detail 1).  A keyboard-originated click carries
  // detail 0 and deliberately keeps focus (see
  // ui_antipattern_keyboard.test.js), so this contract is mouse-only.
  el.dispatchEvent(
    new win.MouseEvent('click', {bubbles: true, cancelable: true, detail: 1}),
  );
  assert.notStrictEqual(
    win.document.activeElement,
    el,
    what + ' must not keep focus after being clicked',
  );
}

function testButtonsLoseFocusAfterClick() {
  const {win} = makePage();
  const doc = win.document;

  for (const id of [
    'send-btn',
    'stop-btn',
    'menu-btn',
    'model-btn',
    'upload-btn',
    'tricks-btn',
    'voice-btn',
    'input-clear-btn',
    'input-save-btn',
    'input-autocomplete-btn',
    'model-search-clear',
    'history-search-clear',
  ]) {
    const el = doc.getElementById(id);
    assert.ok(el, '#' + id + ' must exist');
    el.disabled = false;
    clickAndAssertBlurred(win, el, '#' + id);
  }

  // The X goes first: the new-chat button leaves the file tab it is on.
  openFileTab(win);
  for (const sel of ['.chat-tab-close', '#new-chat-btn', '#more-btn']) {
    const el = doc.querySelector(sel);
    assert.ok(el, sel + ' must exist');
    clickAndAssertBlurred(win, el, sel);
  }
  win.close();
  console.log('  ok - buttons lose focus after click');
}

function main() {
  console.log('buttonSizeAndBlur.test.js');
  testInputFooterButtonsHaveTheirSizes();
  testNewChatAndMoreButtonsAreBigger();
  testCloseButtonsAreBigger();
  testButtonsLoseFocusAfterClick();
  console.log('all ok');
}

main();
