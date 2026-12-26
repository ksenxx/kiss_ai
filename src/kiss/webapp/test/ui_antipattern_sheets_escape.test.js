// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// End-to-end (jsdom) tests for anti-patterns A12/A13 in media/main.js:
// the Settings and Promptlets sheets close on Escape like every other
// popup and hand focus back to the control that opened them (the "..."
// button for Promptlets, whose own item is hidden with its menu); an inner
// popup (promptlet editor, server-reset confirm) consumes Escape first,
// and so do the composer's autocomplete, the list of a drop-down of
// the top strip and the Connectors search box that holds a text,
// which the sheets no longer cover; both toggles expose their state
// through aria-expanded.  Each test fails on the old code.
'use strict';

const assert = require('assert');
const fs = require('fs');
const path = require('path');
const h = require('./ui_antipattern_harness');
const harness = require('./simplify2_harness');

const {test, report} = h.makeRunner();

const TIPS_JS = path.join(__dirname, '..', 'media', 'tips.js');

function isOpen(win, id) {
  return h.byId(win, id).classList.contains('open');
}

function escape(win) {
  h.key(win, win.document.activeElement || win.document.body, 'Escape');
}

async function main() {
  await test('Escape closes the settings sheet and returns focus to its row', () => {
    const {win} = h.makePage();
    // Settings is a row of the Chats panel, docked on this wide page
    // (a drawer its click closes hands the focus to its toggle:
    // sidebarFooterStrip.test.js).
    assert.ok(isOpen(win, 'sidebar'), 'precondition: panel docked');
    const settingsRow = h.byId(win, 'settings-row');
    assert.strictEqual(
      settingsRow.getAttribute('aria-controls'),
      'settings-panel',
    );
    assert.strictEqual(settingsRow.getAttribute('aria-expanded'), 'false');
    settingsRow.focus();
    h.click(win, settingsRow);
    assert.ok(isOpen(win, 'settings-panel'), 'precondition: sheet open');
    assert.ok(isOpen(win, 'sidebar'), 'the docked panel stays');
    assert.strictEqual(settingsRow.getAttribute('aria-expanded'), 'true');
    h.byId(win, 'settings-panel-close').focus();
    escape(win);
    assert.ok(!isOpen(win, 'settings-panel'), 'Escape closes the sheet');
    assert.strictEqual(settingsRow.getAttribute('aria-expanded'), 'false');
    assert.strictEqual(win.document.activeElement, settingsRow);
    // Nothing covers the row while the settings are open: a second
    // click closes them again.
    h.click(win, settingsRow);
    assert.ok(isOpen(win, 'settings-panel'));
    h.click(win, settingsRow);
    assert.ok(!isOpen(win, 'settings-panel'), 'the row toggles');
    assert.strictEqual(settingsRow.getAttribute('aria-expanded'), 'false');
    win.close();
  });

  await test('Escape closes the promptlets sheet and returns focus to the "..." button', () => {
    const {win} = h.makePage();
    win.__TRICKS__ = ['do the thing'];
    const moreBtn = h.byId(win, 'more-btn');
    const tricksBtn = h.byId(win, 'tricks-btn');
    h.click(win, moreBtn);
    assert.ok(isOpen(win, 'more-menu'), 'precondition: menu open');
    tricksBtn.focus();
    h.click(win, tricksBtn);
    assert.ok(!isOpen(win, 'more-menu'), 'the item closes its menu');
    assert.ok(isOpen(win, 'tricks-panel'));
    assert.strictEqual(tricksBtn.getAttribute('aria-expanded'), 'true');
    h.byId(win, 'tricks-search').focus();
    escape(win);
    assert.ok(!isOpen(win, 'tricks-panel'), 'Escape closes the sheet');
    assert.strictEqual(tricksBtn.getAttribute('aria-expanded'), 'false');
    assert.strictEqual(win.document.activeElement, moreBtn);
    win.close();
  });

  await test('an open promptlet editor consumes Escape; the sheet stays', () => {
    const {win} = h.makePage();
    win.__TRICKS__ = ['mine'];
    win.__MY_TRICKS_COUNT__ = 1;
    h.click(win, h.byId(win, 'tricks-btn'));
    h.click(win, win.document.querySelector('#tricks-list .sidebar-item-edit'));
    const editor = win.document.querySelector('#tricks-list textarea');
    assert.ok(editor, 'precondition: the in-place editor is open');
    editor.focus();
    escape(win);
    assert.ok(
      !win.document.querySelector('#tricks-list textarea'),
      'the editor closed',
    );
    assert.ok(isOpen(win, 'tricks-panel'), 'the sheet under it stays open');
    escape(win);
    assert.ok(!isOpen(win, 'tricks-panel'), 'a second Escape closes the sheet');
    win.close();
  });

  await test("the composer's open autocomplete consumes Escape; the sheet stays", () => {
    const {win} = h.makePage();
    const tabId = win._testApi.getActiveTabId();
    h.click(win, h.byId(win, 'settings-row'));
    // The settings block nothing: the composer beside them takes the
    // typing, and its picker opens.
    const inp = h.byId(win, 'task-input');
    inp.focus();
    inp.value = 'look at @sr';
    inp.setSelectionRange(inp.value.length, inp.value.length);
    inp.dispatchEvent(new win.Event('input', {bubbles: true}));
    h.send(win, {
      type: 'files',
      files: [{type: 'file', text: './src/main.py'}],
      prefix: 'sr',
      tabId,
    });
    const picker = h.byId(win, 'autocomplete');
    assert.strictEqual(picker.style.display, 'block', 'precondition: open');
    escape(win);
    assert.strictEqual(picker.style.display, 'none', 'Escape closes the picker');
    assert.ok(isOpen(win, 'settings-panel'), 'the settings stay open');
    escape(win);
    assert.ok(!isOpen(win, 'settings-panel'), 'the next Escape closes them');
    win.close();
  });

  await test('the composer\'s open "..." menu consumes Escape; the settings stay open', () => {
    const {win} = h.makePage();
    h.click(win, h.byId(win, 'settings-row'));
    // The settings block nothing: the "..." button beside them takes
    // the press, and its menu opens after them.
    const moreBtn = h.byId(win, 'more-btn');
    h.click(win, moreBtn);
    assert.ok(isOpen(win, 'more-menu'), 'precondition: menu open');
    assert.ok(isOpen(win, 'settings-panel'), 'precondition: sheet open');
    win.document.querySelector('#more-menu .more-menu-item').focus();
    escape(win);
    assert.ok(!isOpen(win, 'more-menu'), 'Escape closes the menu');
    assert.strictEqual(win.document.activeElement, moreBtn);
    assert.ok(isOpen(win, 'settings-panel'), 'the settings stay open');
    escape(win);
    assert.ok(!isOpen(win, 'settings-panel'), 'the next Escape closes them');
    win.close();
  });

  await test('the search box of the Connectors app or of the Apps subpanel that holds a text consumes Escape; the settings stay open', () => {
    const {win} = h.makePage();
    const settingsRow = h.byId(win, 'settings-row');
    // The settings cover nothing: the Connectors tab and the side
    // panel beside them take the typing.
    for (const id of ['meta-apps-query', 'meta-launcher-query']) {
      h.click(win, settingsRow);
      const box = h.byId(win, id);
      const type = text => {
        box.focus();
        box.value = text;
        box.dispatchEvent(new win.Event('input', {bubbles: true}));
      };
      type('sl');
      escape(win);
      assert.strictEqual(box.value, '', 'Escape empties the box');
      assert.strictEqual(win.document.activeElement, box);
      assert.ok(isOpen(win, 'settings-panel'), 'the settings stay open');
      escape(win);
      assert.ok(!isOpen(win, 'settings-panel'), 'the next Escape closes them');
      // Pressed elsewhere, the key is not the box's: the text stays.
      h.click(win, settingsRow);
      type('sl');
      h.byId(win, 'settings-panel-close').focus();
      escape(win);
      assert.ok(!isOpen(win, 'settings-panel'), 'Escape closes the settings');
      assert.strictEqual(box.value, 'sl');
    }
    win.close();
  });

  await test('the open list of a drop-down of the top strip consumes Escape; the settings stay open', async () => {
    // The wide page with the lists of the strip's drop-downs
    // (media/searchSelect.js, as chat.html loads it).
    const {win} = harness.makePage({
      bodyClass: 'remote-chat',
      extraScripts: ['searchSelect.js'],
      sourceUrl: 'ui-antipattern-main.js',
      beforeScripts(w) {
        harness.stubRaf(w);
        harness.fakeMatchMedia(w, true);
      },
    });
    h.send(win, {
      type: 'configData',
      config: {work_dir: '/work/ws'},
      machine: 'laptop',
    });
    // A list follows its select through a MutationObserver: the
    // records of the options just painted are delivered here, as a
    // browser delivers them before the user's next press.
    await harness.flushMicrotasks();
    h.click(win, h.byId(win, 'settings-row'));
    assert.ok(isOpen(win, 'settings-panel'), 'precondition: sheet open');
    // The settings cover nothing: the strip along the top of the window is in
    // reach, and the list of each of its drop-downs opens.
    for (const id of ['chat-workdir', 'chat-machine']) {
      const button = harness.stripButton(win, id);
      const list = button.nextElementSibling;
      assert.ok(list.classList.contains('search-select') && list.hidden);
      h.click(win, button);
      assert.ok(!list.hidden, 'precondition: the list of #' + id + ' is open');
      assert.strictEqual(
        win.document.activeElement,
        list.querySelector('.search-select-search'),
        'the keyboard is in its search box',
      );
      escape(win);
      assert.ok(list.hidden, 'Escape closes the list');
      assert.strictEqual(button.getAttribute('aria-expanded'), 'false');
      assert.strictEqual(
        win.document.activeElement,
        button,
        'and gives the keyboard back to its button',
      );
      assert.ok(isOpen(win, 'settings-panel'), 'the settings stay open');
    }
    escape(win);
    assert.ok(!isOpen(win, 'settings-panel'), 'the next Escape closes them');
    await harness.flushMicrotasks();
    win.close();
  });

  await test('the server-reset question consumes Escape; settings stays open', () => {
    const {win, posted} = h.makePage();
    const tabId = win._testApi.getActiveTabId();
    h.send(win, {type: 'status', running: true, tabId, startTs: Date.now()});
    h.click(win, h.byId(win, 'settings-row'));
    h.click(win, h.byId(win, 'cfg-server-reset-btn'));
    const question = h.byId(win, 'server-reset-confirm-modal');
    assert.ok(!question.hidden, 'precondition: question open');
    escape(win);
    assert.ok(question.hidden, 'Escape took the question back');
    assert.ok(isOpen(win, 'settings-panel'), 'the sheet it sits in stays open');
    assert.strictEqual(h.ofType(posted, 'serverReset').length, 0);
    // With the focus elsewhere in the sheet the question still goes
    // first, and only the next Escape closes the sheet.
    h.click(win, h.byId(win, 'cfg-server-reset-btn'));
    h.byId(win, 'settings-panel-close').focus();
    escape(win);
    assert.ok(question.hidden, 'Escape beside the question takes it back');
    assert.ok(isOpen(win, 'settings-panel'), 'and the sheet stays open');
    escape(win);
    assert.ok(!isOpen(win, 'settings-panel'), 'the next Escape closes it');
    assert.strictEqual(h.ofType(posted, 'serverReset').length, 0);
    win.close();
  });

  await test('with both sheets open Escape goes to the one it is pressed in: one Escape closes one thing', () => {
    const {win, posted} = h.makePage();
    const tabId = win._testApi.getActiveTabId();
    const open = () => [isOpen(win, 'settings-panel'), isOpen(win, 'tricks-panel')];
    h.send(win, {type: 'status', running: true, tabId, startTs: Date.now()});
    h.click(win, h.byId(win, 'settings-row'));
    h.click(win, h.byId(win, 'cfg-server-reset-btn'));
    const question = h.byId(win, 'server-reset-confirm-modal');
    // The promptlets open last; the keyboard is in the settings' question.
    h.click(win, h.byId(win, 'tricks-btn'));
    assert.deepStrictEqual([question.hidden, ...open()], [false, true, true]);
    h.byId(win, 'server-reset-confirm-cancel').focus();
    escape(win);
    assert.deepStrictEqual(
      [question.hidden, ...open()],
      [true, true, true],
      'the question alone, not the promptlets with it',
    );
    escape(win);
    assert.deepStrictEqual(open(), [false, true], 'then the settings it is pressed in');
    // Pressed in the promptlets, the settings that opened after them stay.
    h.click(win, h.byId(win, 'settings-row'));
    h.byId(win, 'tricks-search').focus();
    escape(win);
    assert.deepStrictEqual(open(), [true, false]);
    // Pressed in neither, it closes the sheet that opened last.
    h.click(win, h.byId(win, 'tricks-btn'));
    win.document.activeElement.blur();
    escape(win);
    assert.deepStrictEqual(open(), [true, false]);
    assert.strictEqual(h.ofType(posted, 'serverReset').length, 0);
    win.close();
  });

  await test('the "?" of a settings box unfolds its help in place; Escape folds it first', () => {
    const {win} = h.makePage();
    h.click(win, h.byId(win, 'settings-row'));
    const help = h.byId(win, 'cfg-chrome-bridge-help');
    const btn = win.document.querySelector('.config-help-btn');
    const close = help.querySelector('button');
    assert.strictEqual(btn.getAttribute('aria-controls'), help.id);
    assert.strictEqual(btn.getAttribute('aria-expanded'), 'false');
    assert.ok(help.hidden, 'folded until asked for');
    assert.ok(!help.hasAttribute('popover'), 'not a popover over the page');
    assert.strictEqual(help.getAttribute('role'), 'group');
    assert.strictEqual(
      h.byId(win, help.getAttribute('aria-labelledby')).textContent,
      'Drive my Chrome',
    );
    assert.ok(h.byId(win, 'settings-panel').contains(help), 'in the sheet');
    btn.focus();
    h.click(win, btn);
    assert.ok(!help.hidden, 'the "?" unfolds the help');
    assert.strictEqual(btn.getAttribute('aria-expanded'), 'true');
    assert.strictEqual(win.document.activeElement, btn, 'focus stays put');
    // Escape on the "?" folds the help, not the sheet.
    escape(win);
    assert.ok(help.hidden, 'Escape folds the help');
    assert.strictEqual(btn.getAttribute('aria-expanded'), 'false');
    assert.ok(isOpen(win, 'settings-panel'), 'the sheet stays open');
    // Its Close button folds it and hands the focus back to the "?".
    h.click(win, btn);
    close.focus();
    h.click(win, close);
    assert.ok(help.hidden, 'Close folds the help');
    assert.strictEqual(win.document.activeElement, btn);
    // Escape inside the help is its Close.
    h.click(win, btn);
    close.focus();
    escape(win);
    assert.ok(help.hidden, 'Escape inside the help folds it');
    assert.ok(isOpen(win, 'settings-panel'), 'the sheet stays open');
    assert.strictEqual(win.document.activeElement, btn);
    // A second click on the "?" folds it again.
    h.click(win, btn);
    h.click(win, btn);
    assert.ok(help.hidden, 'the "?" toggles');
    // A help left open is folded when the sheet closes.
    h.click(win, btn);
    h.click(win, h.byId(win, 'settings-panel-close'));
    assert.ok(help.hidden, 'closing the sheet folds the help');
    assert.strictEqual(btn.getAttribute('aria-expanded'), 'false');
    win.close();
  });

  await test('the tips consume Escape pressed inside them; the settings they unfold in stay open', () => {
    const {win} = h.makePage();
    win.__TIPS__ = {tips: ['One', 'Two'], show: false};
    win.eval(fs.readFileSync(TIPS_JS, 'utf8'));
    h.click(win, h.byId(win, 'settings-row'));
    assert.ok(isOpen(win, 'settings-panel'), 'precondition: sheet open');
    const tipsBtn = h.byId(win, 'tips-btn');
    h.click(win, tipsBtn);
    const host = win.document.querySelector('kiss-tips-panel');
    assert.ok(host, 'precondition: tips open');
    // The tips are a region of the sheet, under the row of their
    // button, and no dialog over it.
    assert.strictEqual(
      host.previousElementSibling,
      tipsBtn.closest('.config-update-row'),
    );
    assert.strictEqual(
      host.shadowRoot.querySelector('[role="dialog"], [aria-modal]'),
      null,
    );
    assert.strictEqual(tipsBtn.getAttribute('aria-expanded'), 'true');
    // Escape pressed with focus inside the tips, as a keyboard event
    // crosses the shadow boundary.
    const close = host.shadowRoot.querySelector('.tips-close');
    close.focus();
    h.key(win, close, 'Escape', {composed: true});
    assert.ok(!win.document.querySelector('kiss-tips-panel'), 'tips closed');
    assert.ok(isOpen(win, 'settings-panel'), 'the sheet around them stays');
    assert.strictEqual(tipsBtn.getAttribute('aria-expanded'), 'false');
    assert.strictEqual(win.document.activeElement, tipsBtn);
    escape(win);
    assert.ok(
      !isOpen(win, 'settings-panel'),
      'a second Escape closes the sheet',
    );
    win.close();
  });

  report('ui_antipattern_sheets_escape');
}

main().catch(err => {
  console.error(err);
  process.exit(1);
});
