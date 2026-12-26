// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// The Tips button in the settings panel of chat.html: placement,
// icon/label, and the tips it unfolds through tips.js: a region right
// under the button's row, which the button toggles and says so
// (aria-expanded), where the daemon's tips open at the top of the chat
// instead (navigation, single panel, empty state, Markdown fallback).

'use strict';

const assert = require('assert');
const fs = require('fs');
const path = require('path');
const {VirtualConsole} = require('jsdom');
const {newDom, MEDIA} = require('./simplify2_harness');
const {makeRunner, guardPage} = require('./ui_antipattern_harness');
const {
  panelParts,
  pageDialogs,
  assertTipsInline,
  assertPageTakesClick,
  THREE_TIPS,
  tipsHost: panel,
} = require('./tips_helpers');
const {test, report} = makeRunner();

// The real chat.html markup with its placeholders blanked and its script
// tags removed; tips.js (and marked) are then evaluated in the page the
// way web_server._build_html serves them (main.js is never loaded).
// `virtualConsole` hears what the page leaves uncaught.
function loadChatDom(cfg, {withConfig = true, virtualConsole} = {}) {
  const win = newDom({
    runScripts: 'outside-only',
    bodyClass: 'remote-chat',
    virtualConsole,
  });
  // An exception a listener throws fails the test (makeRunner).
  guardPage(win);
  const run = file =>
    win.eval(fs.readFileSync(path.join(MEDIA, file), 'utf-8'));
  run('marked.min.js');
  if (withConfig) win.eval(`window.__TIPS__ = ${JSON.stringify(cfg)};`);
  run('panelCopy.js');
  run('tips.js');
  return win;
}

test('Tips button sits in the settings row', () => {
  const win = loadChatDom({tips: ['Hello.'], show: false});
  const doc = win.document;
  const tips = doc.getElementById('tips-btn');
  assert.ok(tips, '#tips-btn must exist in the chat HTML');
  assert.ok(
    tips.closest('#settings-panel'),
    'Tips button must live inside the settings panel',
  );
  assert.ok(
    tips.parentElement.classList.contains('config-update-row'),
    'Tips button must live in the .config-update-row button row',
  );
  assert.strictEqual(
    tips.nextElementSibling && tips.nextElementSibling.id,
    'cfg-update-btn',
    'Tips button must sit directly left of the Update button',
  );
  const commit = doc.getElementById('autocommit-btn');
  assert.ok(commit, 'the Git Commit button must exist');
  assert.ok(
    !commit.closest('#settings-panel'),
    'Git Commit lives in the composer "..." menu, not in the settings panel',
  );
});

test('Tips button carries a lightbulb icon, "Tips" label, tooltip, and aria-label', () => {
  const win = loadChatDom({tips: ['Hello.'], show: false});
  const btn = win.document.getElementById('tips-btn');
  assert.ok(btn, '#tips-btn must exist');
  assert.strictEqual(btn.tagName, 'BUTTON');
  assert.ok(btn.querySelector('svg'), 'bulb button must contain an SVG');
  const tooltip = btn.getAttribute('data-tooltip') || '';
  assert.ok(/tip/i.test(tooltip), `tooltip must mention tips: "${tooltip}"`);
  const label = btn.getAttribute('aria-label') || '';
  assert.ok(/tip/i.test(label), `aria-label must mention tips: "${label}"`);
  const span = btn.querySelector('span');
  assert.ok(span, 'Tips button must carry a visible text label');
  assert.strictEqual(span.textContent.trim(), 'Tips');
  assert.ok(
    btn.classList.contains('config-update-btn'),
    'Tips button must share the settings-row button styling',
  );
});

test('rendered HTML contains exactly one #tips-btn', () => {
  const win = loadChatDom({tips: ['Hello.'], show: false});
  assert.strictEqual(
    win.document.querySelectorAll('#tips-btn').length,
    1,
    'the bulb button id must be unique',
  );
});

test('clicking the bulb unfolds the tips right under its row, in the settings', () => {
  const win = loadChatDom({tips: THREE_TIPS, show: false});
  assert.strictEqual(panel(win), null, 'no panel before the click');
  const btn = win.document.getElementById('tips-btn');
  const dialogsBefore = pageDialogs(win);
  btn.click();
  const {host, body, counter, prev, next} = panelParts(win);
  assert.strictEqual(
    host.previousElementSibling,
    btn.closest('.config-update-row'),
    'the tips follow the row of their button',
  );
  assert.ok(
    win.document.getElementById('settings-panel').contains(host),
    'the tips are part of the settings panel',
  );
  assertTipsInline(win, dialogsBefore);
  // The rest of the page stays in use: the button's neighbour in the
  // row, and the composer.
  assertPageTakesClick(win, win.document.getElementById('cfg-update-btn'));
  assertPageTakesClick(win, win.document.getElementById('task-input'));
  assert.strictEqual(counter.textContent, '1 / 3');
  assert.ok(
    body.innerHTML.includes('<h2') && body.innerHTML.includes('<li>'),
    `first tip markdown must render to HTML, got: ${body.innerHTML}`,
  );
  assert.strictEqual(prev.disabled, true, 'Previous disabled on first tip');
  assert.strictEqual(next.disabled, false, 'Next enabled on first tip');
});

test('the bulb toggles the tips and says whether they show', () => {
  const win = loadChatDom({tips: THREE_TIPS, show: false});
  const btn = win.document.getElementById('tips-btn');
  const panels = () => win.document.querySelectorAll('kiss-tips-panel');
  // tips.js names what the button controls and that it is folded
  // (chat.html ships neither attribute).
  assert.strictEqual(btn.getAttribute('aria-expanded'), 'false');
  const controlled = btn.getAttribute('aria-controls');
  assert.ok(controlled, 'the button names the region it toggles');
  btn.click();
  assert.strictEqual(panels().length, 1);
  assert.strictEqual(btn.getAttribute('aria-expanded'), 'true');
  assert.strictEqual(panel(win).id, controlled, 'aria-controls is the tips');
  btn.click();
  assert.strictEqual(panels().length, 0, 'a second press folds the tips');
  assert.strictEqual(btn.getAttribute('aria-expanded'), 'false');
  btn.click();
  assert.strictEqual(
    panels().length,
    1,
    'only one tips panel instance may exist at a time',
  );
  assert.strictEqual(btn.getAttribute('aria-expanded'), 'true');
  // Their own close button folds them too, and the button follows.
  panelParts(win).close.click();
  assert.strictEqual(btn.getAttribute('aria-expanded'), 'false');
});

test('after Close the bulb reopens the tips window from the first tip', () => {
  const win = loadChatDom({tips: THREE_TIPS, show: false});
  const btn = win.document.getElementById('tips-btn');
  btn.click();
  const first = panelParts(win);
  first.next.click();
  assert.strictEqual(first.counter.textContent, '2 / 3');
  first.close.click();
  assert.strictEqual(panel(win), null);
  btn.click();
  const second = panelParts(win);
  assert.strictEqual(second.counter.textContent, '1 / 3');
});

test("the daemon's tips open at the top of the chat; the bulb folds and reopens them", () => {
  const pristine = pageDialogs(loadChatDom({tips: [], show: false}));
  const win = loadChatDom({tips: THREE_TIPS, show: true});
  const doc = win.document;
  const btn = doc.getElementById('tips-btn');
  // A fresh install's tips: a row of the host at the top of the chat,
  // right after the rows of tabs and above the transcript (chat.html
  // #chat-panels), not of the settings.
  const host = panelParts(win).host;
  const chatPanels = doc.getElementById('chat-panels');
  assert.strictEqual(host.parentElement, chatPanels);
  // (The host is the sign-in panel's too: chat.html.)
  const others = [...chatPanels.children].filter(el => el !== host);
  assert.strictEqual(chatPanels.previousElementSibling.id, 'pane-resizer');
  assert.ok(
    chatPanels.compareDocumentPosition(doc.getElementById('output')) &
      win.Node.DOCUMENT_POSITION_FOLLOWING,
    'the transcript follows the tips',
  );
  assertTipsInline(win, pristine);
  assertPageTakesClick(win, doc.getElementById('task-input'));
  // There is one set of tips and the bulb toggles it, wherever it is.
  assert.strictEqual(btn.getAttribute('aria-expanded'), 'true');
  assert.strictEqual(host.id, btn.getAttribute('aria-controls'));
  btn.click();
  assert.strictEqual(doc.querySelectorAll('kiss-tips-panel').length, 0);
  assert.strictEqual(btn.getAttribute('aria-expanded'), 'false');
  assert.deepStrictEqual(
    [...chatPanels.children],
    others,
    'the tips leave nothing behind in the host',
  );
  // Pressed again, it unfolds them where it is: under its own row.
  btn.click();
  const reopened = panelParts(win);
  assert.strictEqual(reopened.counter.textContent, '1 / 3');
  assert.strictEqual(
    reopened.host.previousElementSibling,
    btn.closest('.config-update-row'),
  );
  assert.strictEqual(doc.querySelectorAll('kiss-tips-panel').length, 1);
});

test('bulb opens an empty, closeable panel when there are no tips', () => {
  const win = loadChatDom({tips: [], show: false});
  win.document.getElementById('tips-btn').click();
  const {counter, prev, next, close} = panelParts(win);
  assert.strictEqual(counter.textContent, '');
  assert.strictEqual(prev.disabled, true);
  assert.strictEqual(next.disabled, true);
  close.click();
  assert.strictEqual(panel(win), null);
});

test('bulb click does not throw when window.__TIPS__ is missing', () => {
  const win = loadChatDom(null, {withConfig: false});
  win.document.getElementById('tips-btn').click();
  const {counter} = panelParts(win);
  assert.strictEqual(counter.textContent, '');
});

test('tips unfolded in the Settings fold with them; a close heard after the window is gone throws nothing', async () => {
  const uncaught = [];
  const virtualConsole = new VirtualConsole();
  virtualConsole.on('jsdomError', error => uncaught.push(error.cause || error));
  const win = loadChatDom({tips: THREE_TIPS, show: false}, {virtualConsole});
  const settings = win.document.getElementById('settings-panel');
  const btn = win.document.getElementById('tips-btn');
  // The page hears that the Settings closed (main.js drops their `open`
  // class) once the script that closed them has ended.
  const closeSettingsUnderTips = () => {
    settings.classList.add('open');
    btn.click();
    assert.ok(settings.contains(panel(win)), 'the tips are unfolded');
    settings.classList.remove('open');
    return new Promise(resolve => setTimeout(resolve));
  };
  await closeSettingsUnderTips();
  assert.strictEqual(panel(win), null, 'the tips fold with the Settings');
  assert.strictEqual(btn.getAttribute('aria-expanded'), 'false');
  // A suite closes the window of a test that has passed, right after
  // its last change: the global `document` is gone when the page hears.
  const heard = closeSettingsUnderTips();
  win.close();
  await heard;
  assert.deepStrictEqual(uncaught, [], 'the page leaves nothing uncaught');
}).then(() => report('tipsSettingsButton'));
