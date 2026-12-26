// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

'use strict';

// UI anti-pattern fix A12 / A7 for the tips (media/tips.js), once a
// dialog over the page and now a region in its flow.  Opened from the
// Tips button they take the focus and hand it back to the button when
// they close; Escape closes them when it is pressed inside them and is
// the page's anywhere else; nothing covers the page, so a click beside
// them reaches its target and leaves them open; Tab is not held; the
// tips the daemon opens take no focus; the tips unfolded in the
// Settings fold with them; and the persisted "Don't show tips
// automatically" choice is relayed to the host through the
// `kiss-tips-opt-out` window event.

const assert = require('assert');
const fs = require('fs');
const path = require('path');
const {
  loadTipsPage,
  tipsHost: panel,
  pageDialogs,
  assertTipsInline,
  assertPageTakesClick,
} = require('./tips_helpers');
const {makeRunner, makePage, click, key} = require('./ui_antipattern_harness');
const {settle} = require('./simplify2_harness');

// Every page built; the runner closes them when each test has ended,
// pass or fail.
const windows = [];
const {test, report} = makeRunner({windows});

/** The bare chat page running tips.js (tips_helpers.loadTipsPage). */
function loadChatDom(cfg, storage) {
  const win = loadTipsPage(cfg, storage);
  windows.push(win);
  return win;
}

const TIPS_JS = path.join(__dirname, '..', 'media', 'tips.js');

// A keydown fired inside the tips' shadow root reaches the page only
// when it is composed (`extra` for `key`).
const COMPOSED = {composed: true};

function part(win, selector) {
  const host = panel(win);
  assert.ok(host, 'tips panel must be mounted');
  return host.shadowRoot.querySelector(selector);
}

const TIPS = {tips: ['# One\n\nfirst', '# Two\n\nsecond'], show: false};

test('opening from the button moves focus into the tips and closing returns it to the button', () => {
  const win = loadChatDom(TIPS);
  const opener = win.document.getElementById('tips-btn');
  assert.ok(opener, '#tips-btn must exist in chat.html');
  opener.focus();
  assert.strictEqual(win.document.activeElement, opener);
  opener.click();
  const host = panel(win);
  assert.ok(host, 'clicking #tips-btn opens the tips');
  assert.strictEqual(
    win.document.activeElement,
    host,
    'focus is inside the tips host',
  );
  assert.strictEqual(
    host.shadowRoot.activeElement,
    part(win, '.tips-close'),
    'the close button receives focus',
  );
  part(win, '.tips-close').click();
  assert.strictEqual(panel(win), null, 'the tips are removed');
  assert.strictEqual(
    win.document.activeElement,
    opener,
    'focus returns to #tips-btn',
  );
  // A focus that has moved on to the page is left where it is: only a
  // focus the close would strand goes back to the button.
  opener.click();
  const composer = win.document.getElementById('task-input');
  composer.focus();
  part(win, '.tips-close').click();
  assert.strictEqual(panel(win), null);
  assert.strictEqual(win.document.activeElement, composer);
  // A focus on a child of the tips that the page shows through their
  // slot (the button that makes them fill the window: panelExpand.js)
  // is inside them too, though in no shadow tree: it goes back as well.
  opener.focus();
  opener.click();
  const slotted = panel(win).appendChild(win.document.createElement('button'));
  slotted.focus();
  assert.strictEqual(win.document.activeElement, slotted);
  assert.strictEqual(key(win, slotted, 'Escape'), false, 'consumed');
  assert.strictEqual(panel(win), null);
  assert.strictEqual(win.document.activeElement, opener);
});

test("Escape closes the tips when pressed inside them and is the page's elsewhere", () => {
  const win = loadChatDom(TIPS);
  const opener = win.document.getElementById('tips-btn');
  opener.focus();
  opener.click();
  assert.ok(panel(win));
  // Pressed in the page beside the tips (the composer has the focus),
  // Escape is not theirs: nothing consumes it on this page and they stay.
  const composer = win.document.getElementById('task-input');
  composer.focus();
  assert.strictEqual(key(win, composer, 'Escape'), true, 'not consumed');
  assert.ok(panel(win), 'Escape beside the tips leaves them open');
  const close = part(win, '.tips-close');
  close.focus();
  assert.strictEqual(key(win, close, 'Escape', COMPOSED), false, 'consumed');
  assert.strictEqual(panel(win), null, 'Escape inside removes the tips');
  assert.strictEqual(win.document.activeElement, opener);
  // The listener is gone with the tips: a second Escape is harmless.
  assert.strictEqual(key(win, win.document.body, 'Escape'), true);
  assert.strictEqual(panel(win), null);
});

test('nothing covers the page: a click beside the tips reaches its target and leaves them open', () => {
  const win = loadChatDom(TIPS);
  const doc = win.document;
  const dialogsBefore = pageDialogs(win);
  doc.getElementById('tips-btn').click();
  assertTipsInline(win, dialogsBefore);
  part(win, '.tips-panel').dispatchEvent(
    new win.MouseEvent('click', {bubbles: true, composed: true}),
  );
  assert.ok(panel(win), 'a click inside the tips keeps them open');
  // There is no backdrop to click: the transcript, the composer and
  // the page itself take their clicks, and the tips stay.
  assertPageTakesClick(win, doc.getElementById('output'));
  assertPageTakesClick(win, doc.getElementById('task-input'));
  assertPageTakesClick(win, doc.body);
});

test('Tab is not held inside the tips', () => {
  const win = loadChatDom(TIPS);
  win.document.getElementById('tips-btn').click();
  const host = panel(win);
  const close = part(win, '.tips-close');
  const next = part(win, '.tips-next');
  // The tips are part of the page's Tab order: Tab from their last
  // control and Shift+Tab from their first are left to the browser,
  // which moves on to the page (jsdom itself moves no focus).
  assert.ok(part(win, '.tips-prev').disabled);
  next.focus();
  assert.strictEqual(key(win, next, 'Tab', COMPOSED), true, 'not consumed');
  assert.strictEqual(
    host.shadowRoot.activeElement,
    next,
    'Tab from the last control is not wrapped to the first',
  );
  close.focus();
  assert.strictEqual(
    key(win, close, 'Tab', {composed: true, shiftKey: true}),
    true,
    'not consumed',
  );
  assert.strictEqual(
    host.shadowRoot.activeElement,
    close,
    'Shift+Tab from the first control is not wrapped to the last',
  );
  // Paging to an end disables the button that got there.  With the
  // focus on it, the keyboard would be left on a control that takes no
  // key: the other paging button takes the focus.
  const prev = part(win, '.tips-prev');
  next.focus();
  next.click();
  assert.ok(next.disabled, 'the last tip');
  assert.strictEqual(host.shadowRoot.activeElement, prev);
  prev.click();
  assert.ok(prev.disabled, 'the first tip');
  assert.strictEqual(host.shadowRoot.activeElement, next);
});

test('opt-out checkbox persists locally and posts a tipsOptOut message for the host', () => {
  const win = loadChatDom(TIPS);
  const relayed = [];
  // Objects cross the jsdom realm boundary, so compare by value.
  win.addEventListener('kiss-tips-opt-out', e =>
    relayed.push(JSON.parse(JSON.stringify(e.detail))),
  );
  win.document.getElementById('tips-btn').click();
  const box = part(win, '.tips-optout-input');
  assert.ok(box, 'the footer has the opt-out checkbox');
  assert.strictEqual(box.checked, false);
  assert.ok(/don't show tips/i.test(part(win, '.tips-optout').textContent));
  box.checked = true;
  box.dispatchEvent(new win.Event('change', {bubbles: true}));
  assert.strictEqual(win.localStorage.getItem('kissTipsOptOut'), '1');
  assert.deepStrictEqual(relayed, [{type: 'tipsOptOut', optOut: true}]);
  box.checked = false;
  box.dispatchEvent(new win.Event('change', {bubbles: true}));
  assert.strictEqual(win.localStorage.getItem('kissTipsOptOut'), null);
  assert.deepStrictEqual(relayed[1], {type: 'tipsOptOut', optOut: false});
  // The open tips show the choice the daemon sends since (another
  // device made it): they stay on their tip and relay nothing.
  part(win, '.tips-next').click();
  const shown = () => [
    box.checked,
    part(win, '.tips-counter').textContent.trim(),
    relayed.length,
  ];
  win.__kissApplyTipsConfig({...TIPS, optOut: true});
  assert.deepStrictEqual(shown(), [true, '2 / 2', 2]);
  win.__kissApplyTipsConfig(TIPS);
  assert.deepStrictEqual(shown(), [false, '2 / 2', 2]);
});

test('auto-show on first run is skipped once the user opted out', () => {
  const shown = loadChatDom({tips: TIPS.tips, show: true});
  assert.ok(panel(shown), 'without an opt-out the first-run tips open');
  const optedOut = loadChatDom(
    {tips: TIPS.tips, show: true},
    {kissTipsOptOut: '1'},
  );
  assert.strictEqual(panel(optedOut), null, 'with the opt-out it stays closed');
  // The user can still open tips on purpose, and sees the choice as checked.
  optedOut.document.getElementById('tips-btn').click();
  assert.ok(panel(optedOut));
  assert.strictEqual(part(optedOut, '.tips-optout-input').checked, true);
});

test("the daemon's tips take no focus; closing them returns the one they hold", () => {
  const win = loadChatDom(TIPS);
  const doc = win.document;
  const composer = doc.getElementById('task-input');
  const config = {tips: TIPS.tips, show: true};
  composer.focus();
  win.__kissApplyTipsConfig(config);
  assert.strictEqual(panel(win).parentElement.id, 'chat-panels');
  assert.strictEqual(
    doc.activeElement,
    composer,
    'typing goes on in the composer while the tips come up',
  );
  // Closed while the focus is on the page, they leave it there.
  const elsewhere = doc.getElementById('tips-btn');
  elsewhere.focus();
  part(win, '.tips-close').click();
  assert.strictEqual(panel(win), null);
  assert.strictEqual(doc.activeElement, elsewhere);
  // Closed with the focus inside them, they hand it to what had it
  // when they came up.
  composer.focus();
  win.__kissApplyTipsConfig(config);
  const next = part(win, '.tips-next');
  next.focus();
  key(win, next, 'Escape', COMPOSED);
  assert.strictEqual(panel(win), null);
  assert.strictEqual(doc.activeElement, composer);
});

(async () => {
  // The real page (main.js opens and closes the Settings) with tips.js.
  await test('the tips unfolded in the Settings fold with them', async () => {
    const {win} = makePage();
    windows.push(win);
    win.__TIPS__ = TIPS;
    win.eval(fs.readFileSync(TIPS_JS, 'utf8'));
    const doc = win.document;
    const settings = doc.getElementById('settings-panel');
    const settingsBtn = doc.getElementById('settings-row');
    const tipsBtn = doc.getElementById('tips-btn');
    const settingsOpen = () => settings.classList.contains('open');
    settingsBtn.focus();
    click(win, settingsBtn);
    assert.ok(settingsOpen(), 'precondition: settings open');
    click(win, tipsBtn);
    assert.ok(settings.contains(panel(win)), 'the tips unfold in the settings');
    assert.strictEqual(tipsBtn.getAttribute('aria-expanded'), 'true');
    // Escape pressed in the settings beside the tips is the page's: it
    // closes the settings (main.js onSheetEscape), and the tips, part
    // of them, fold too.  The settings never reopen on tips left
    // unfolded, nor on a button that says they show while none do.
    const beside = doc.getElementById('settings-panel-close');
    beside.focus();
    key(win, beside, 'Escape');
    assert.ok(!settingsOpen(), 'Escape beside the tips closes the settings');
    await settle(); // the settings' MutationObserver has reported
    assert.strictEqual(panel(win), null, 'the tips fold with the settings');
    assert.strictEqual(tipsBtn.getAttribute('aria-expanded'), 'false');
    assert.strictEqual(
      doc.activeElement,
      settingsBtn,
      'the focus stays where closing the settings put it',
    );
    click(win, settingsBtn);
    assert.ok(settingsOpen(), 'the settings reopen');
    await settle();
    assert.strictEqual(panel(win), null, 'with no tips unfolded');
    assert.strictEqual(tipsBtn.getAttribute('aria-expanded'), 'false');
    click(win, tipsBtn);
    assert.ok(settings.contains(panel(win)), 'the button unfolds them again');
    assert.strictEqual(tipsBtn.getAttribute('aria-expanded'), 'true');
    // The settings' own button closes them the same way.
    click(win, settingsBtn);
    assert.ok(!settingsOpen());
    await settle();
    assert.strictEqual(panel(win), null);
    assert.strictEqual(tipsBtn.getAttribute('aria-expanded'), 'false');
    // The daemon's tips, under the chat header, are no part of the
    // settings: they stay when the settings open and close.
    win.__kissApplyTipsConfig({tips: TIPS.tips, show: true});
    const ownRow = panel(win);
    assert.strictEqual(ownRow.parentElement.id, 'chat-panels');
    click(win, settingsBtn);
    await settle();
    click(win, settingsBtn);
    assert.ok(!settingsOpen());
    await settle();
    assert.strictEqual(panel(win), ownRow, 'the tips of the page stay');
    assert.strictEqual(tipsBtn.getAttribute('aria-expanded'), 'true');
  });

  report('ui_antipattern_tips_dialog');
})();
