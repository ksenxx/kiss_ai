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

function makePage(beforeScripts = installTokenCss) {
  return makeChatPage({beforeScripts, extraScripts: ['tips.js']});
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

function cssRule(win, selector) {
  for (const sheet of win.document.styleSheets) {
    for (const rule of sheet.cssRules) {
      if (!rule.selectorText) continue;
      const parts = rule.selectorText.split(',').map(s => s.trim());
      if (parts.includes(selector)) return rule.style;
    }
  }
  return null;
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

function testInputFooterButtonsAreBigger() {
  const {win} = makePage(installRemoteTokenCss);
  const doc = win.document;

  const send = win.getComputedStyle(doc.getElementById('send-btn'));
  assertAtLeast(send.width, 32, '#send-btn width');
  assertAtLeast(send.height, 32, '#send-btn height');
  const sendSvg = cssRule(win, '#send-btn svg');
  assert.ok(sendSvg, 'main.css must size #send-btn svg');
  assertAtLeast(sendSvg.width, 15, '#send-btn svg width');

  const stop = win.getComputedStyle(doc.getElementById('stop-btn'));
  assertAtLeast(stop.width, 32, '#stop-btn width');
  assertAtLeast(stop.height, 32, '#stop-btn height');
  const stopSvg = cssRule(win, '#stop-btn svg');
  assert.ok(stopSvg, 'main.css must size #stop-btn svg');
  assertAtLeast(stopSvg.width, 15, '#stop-btn svg width');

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
  console.log('  ok - input-footer buttons are bigger');
}

function testTabBarPlusAndSettingsAreBigger() {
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

  const settingsBtn = doc.getElementById('settings-btn');
  assert.ok(settingsBtn, 'the "..." menu must render the settings button');
  const gear = settingsBtn.querySelector('svg');
  assert.ok(gear, 'settings button must contain the gear svg');
  assertAtLeast(gear.getAttribute('width'), 16, 'settings gear svg width');
  assertAtLeast(gear.getAttribute('height'), 16, 'settings gear svg height');
  win.close();
  console.log('  ok - footer new-chat, "..." and settings buttons are sized');
}

function testCloseButtonsAreBigger() {
  const {win} = makePage();
  const doc = win.document;

  openFileTab(win);
  assert.ok(
    doc.querySelector('.chat-tab-close'),
    'tab bar must render a tab-header X button',
  );
  const tabClose = cssRule(win, '.chat-tab-close');
  assert.ok(tabClose, 'main.css must style .chat-tab-close');
  assertAtLeast(tabClose.width, 20, '.chat-tab-close width');
  assertAtLeast(tabClose.height, 20, '.chat-tab-close height');
  assertAtLeast(tabClose.fontSize, 16, '.chat-tab-close font-size');

  for (const sel of ['#input-clear-btn', '#input-autocomplete-btn']) {
    const rule = cssRule(win, sel);
    assert.ok(rule, 'main.css must style ' + sel);
    assertAtLeast(rule.width, 16, sel + ' width');
    assertAtLeast(rule.height, 16, sel + ' height');
    assertAtLeast(rule.fontSize, 16, sel + ' font-size');
  }

  const searchClear = cssRule(win, '.search-clear-btn');
  assert.ok(searchClear, 'main.css must style .search-clear-btn');
  assertAtLeast(searchClear.width, 18, '.search-clear-btn width');
  assertAtLeast(searchClear.height, 18, '.search-clear-btn height');
  assertAtLeast(searchClear.fontSize, 16, '.search-clear-btn font-size');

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
  for (const sel of [
    '.chat-tab-close',
    '#new-chat-btn',
    '#more-btn',
    '#settings-btn',
  ]) {
    const el = doc.querySelector(sel);
    assert.ok(el, sel + ' must exist');
    clickAndAssertBlurred(win, el, sel);
  }
  win.close();
  console.log('  ok - buttons lose focus after click');
}

function main() {
  console.log('buttonSizeAndBlur.test.js');
  testInputFooterButtonsAreBigger();
  testTabBarPlusAndSettingsAreBigger();
  testCloseButtonsAreBigger();
  testButtonsLoseFocusAfterClick();
  console.log('all ok');
}

main();
