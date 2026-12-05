// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

'use strict';

// End-to-end (jsdom) tests of the composer's "Turn off autocomplete"
// button (#input-autocomplete-btn): the `autocomplete-coverage` region
// of media/main.js, the guard of requestGhost, the late `ghost` and
// `completions` replies of handleEvent, syncClearBtn and the wiring of
// the button's press.  The real chat.html, main.css and main.js run
// over a recording transport.

const assert = require('assert');
const harness = require('./simplify2_harness');
const {installTokenisedCss} = require('./designTokens');
const {makeRunner} = require('./ui_antipattern_harness');

const {send, byId, ofType, typeInto} = harness;
const KEY = 'kissAutocomplete';
// What the button shows (`shows`) while the autocomplete is on, and off.
const WHILE_ON = ['Turn off autocomplete', false, false];
const WHILE_OFF = ['Turn on autocomplete', true, true];
// What the draft is offered (`offered`) once the daemon replied, and nothing.
const SUGGESTED = [' the bug', ['fix the bug']];
const NOTHING = ['', []];

// The runner closes a test's pages when it has ended.
const windows = [];
const {test, report} = makeRunner({windows});

/**
 * A chat page with the keyboard in its composer.  `stored` is what an
 * earlier page left under the setting's key; `url: null` opens a page
 * whose localStorage throws.  `timers` records the 300 ms waits before
 * suggestions are asked for; `errors` is what the page left uncaught.
 */
function makePage({stored, url} = {}) {
  const page = {errors: []};
  const beforeScripts = win => {
    installTokenisedCss(win, 'main.css');
    page.timers = harness.recordTimers(win, 300);
    win.addEventListener('error', e => page.errors.push(e));
    if (stored) win.localStorage.setItem(KEY, stored);
  };
  const sourceUrl = 'autocomplete-main.js';
  Object.assign(page, harness.makePage({sourceUrl, url, beforeScripts}));
  windows.push(page.win);
  page.tabId = page.win._testApi.getActiveTabId();
  page.inp = byId(page.win, 'task-input');
  page.btn = byId(page.win, 'input-autocomplete-btn');
  page.inp.focus();
  return page;
}

/** The drafts suggestions are asked for once the 300 ms wait is over. */
function asked(page) {
  page.posted.length = 0;
  harness.fireTimers(page.timers);
  return ofType(page.posted, 'complete').map(m => m.query);
}

/** The daemon's replies to a request for the draft: a suggestion and a list. */
function reply(page) {
  const to = {query: page.inp.value, tabId: page.tabId};
  send(page.win, {type: 'ghost', suggestion: ' the bug', ...to});
  const completions = [{type: 'task', text: 'fix the bug'}];
  send(page.win, {type: 'completions', completions, ...to});
}

/** The suggestion painted after the draft, and the entries of the open list. */
function offered(page) {
  const list = byId(page.win, 'autocomplete');
  const open = list.style.display === 'block';
  const items = open ? Array.from(list.querySelectorAll('.ac-item')) : [];
  return [harness.ghostText(page.win), items.map(el => el.dataset.text)];
}

/** The button's label (and tooltip), `is-off`, and whether it is struck out. */
function shows(page) {
  const {win, btn} = page;
  const label = btn.getAttribute('aria-label');
  assert.strictEqual(btn.dataset.tooltip, label, 'the tooltip is the label');
  const mark = btn.querySelector('.autocomplete-off-mark');
  const struck = win.getComputedStyle(mark).display !== 'none';
  return [label, btn.classList.contains('is-off'), struck];
}

/**
 * How far the autocomplete, save and clear buttons are from the box's
 * right end, in px (jsdom writes a product as `calc(48px)`); null: hidden.
 */
function places(page) {
  const ids = ['input-autocomplete-btn', 'input-save-btn', 'input-clear-btn'];
  return ids.map(id => {
    const style = page.win.getComputedStyle(byId(page.win, id));
    if (style.display === 'none') return null;
    return parseFloat(style.right.replace('calc(', ''));
  });
}

/**
 * A press of the button as a browser delivers it.  By keyboard (`keys`)
 * the focus is on the button first (Tab); a mouse press moves it there
 * unless the page cancels the press (jsdom moves none by itself).
 */
function press(page, keys) {
  const {win, btn} = page;
  const init = {bubbles: true, cancelable: true, detail: keys ? 0 : 1};
  const down = new win.MouseEvent('mousedown', init);
  if (keys || btn.dispatchEvent(down)) btn.focus();
  btn.dispatchEvent(new win.MouseEvent('click', init));
}

test('the three buttons show while the box has text, the autocomplete one left of Save, or in its place in the answer box', () => {
  const page = makePage();
  const {win, inp, tabId} = page;
  assert.deepStrictEqual(places(page), [null, null, null], 'an empty box');
  typeInto(win, inp, 'fix');
  assert.deepStrictEqual(places(page), [48, 24, 0], 'side by side, 24 px each');
  typeInto(win, inp, '');
  assert.deepStrictEqual(places(page), [null, null, null], 'the text is gone');
  // An answer to an agent's question is no prompt to save.
  send(win, {type: 'askUser', question: 'Deploy?', tabId});
  typeInto(win, inp, 'yes');
  assert.deepStrictEqual(places(page), [24, null, 0], 'no Save: in its place');
});

test('a press turns the autocomplete off (the suggestion and the list go, late replies are dropped, typing asks for nothing) and the next press on again', () => {
  const page = makePage();
  const {win, inp} = page;
  assert.deepStrictEqual(shows(page), WHILE_ON, 'on until it is turned off');
  typeInto(win, inp, 'fix');
  assert.deepStrictEqual(asked(page), ['fix']);
  reply(page);
  assert.deepStrictEqual(offered(page), SUGGESTED);
  press(page);
  assert.strictEqual(win.localStorage.getItem(KEY), 'off');
  assert.deepStrictEqual(shows(page), WHILE_OFF);
  assert.deepStrictEqual(offered(page), NOTHING, 'both go at once');
  assert.strictEqual(win.document.activeElement, inp, 'the keyboard stays');
  reply(page);
  assert.deepStrictEqual(offered(page), NOTHING, 'late replies are dropped');
  typeInto(win, inp, 'fixe');
  assert.deepStrictEqual(asked(page), [], 'off: a keystroke asks for nothing');
  press(page, true);
  assert.strictEqual(win.localStorage.getItem(KEY), 'on');
  assert.deepStrictEqual(shows(page), WHILE_ON);
  assert.strictEqual(win.document.activeElement, inp, 'the keyboard is back');
  typeInto(win, inp, 'fixed');
  assert.deepStrictEqual(asked(page), ['fixed'], 'on: the next keystroke asks');
});

test('the lists of files ("@") and of commands ("/") keep working while it is off, and a press leaves an open one open', () => {
  const page = makePage({stored: 'off'});
  const {win, inp, tabId} = page;
  assert.deepStrictEqual(shows(page), WHILE_OFF, 'as stored, at page start');
  const file = {type: 'file', text: './a.py'};
  const files = {type: 'files', files: [file], prefix: 'a', tabId};
  const commands = {type: 'seaCommands', commands: ['gmail']};
  const lists = [
    ['see @a', 'getFiles', files, file.text],
    ['/g', 'getSeaCommands', commands, 'gmail'],
  ];
  for (const [text, request, listing, entry] of lists) {
    typeInto(win, inp, text);
    assert.strictEqual(ofType(page.posted, request).length, 1, text);
    send(win, listing);
    assert.deepStrictEqual(offered(page), ['', [entry]], text + ': listed');
    press(page);
    assert.deepStrictEqual(shows(page), WHILE_ON, text + ': turned on');
    press(page);
    assert.deepStrictEqual(shows(page), WHILE_OFF, text + ': and off again');
    assert.deepStrictEqual(offered(page), ['', [entry]], text + ': still open');
  }
  win.document.body.click();
  assert.deepStrictEqual(offered(page), NOTHING, 'a press elsewhere closes it');
});

test("another window's press is followed through the storage event of the key; other keys are ignored", () => {
  const page = makePage();
  const {win, inp} = page;
  typeInto(win, inp, 'fix');
  reply(page);
  // The other window stored 'off'; the event of another key comes first.
  win.localStorage.setItem(KEY, 'off');
  win.dispatchEvent(new win.StorageEvent('storage', {key: 'kissVictorySound'}));
  assert.deepStrictEqual([shows(page), offered(page)], [WHILE_ON, SUGGESTED]);
  win.dispatchEvent(new win.StorageEvent('storage', {key: KEY}));
  assert.deepStrictEqual([shows(page), offered(page)], [WHILE_OFF, NOTHING]);
  win.localStorage.setItem(KEY, 'on');
  win.dispatchEvent(new win.StorageEvent('storage', {key: KEY}));
  assert.deepStrictEqual(shows(page), WHILE_ON);
});

test('a browser whose localStorage throws keeps the autocomplete on: a press changes nothing and raises nothing', () => {
  const page = makePage({url: null});
  const {win, inp} = page;
  assert.throws(() => win.localStorage, 'no localStorage on this page');
  typeInto(win, inp, 'fix');
  press(page);
  assert.deepStrictEqual(shows(page), WHILE_ON, 'the press changes nothing');
  assert.deepStrictEqual(page.errors, [], 'and raises nothing');
  assert.deepStrictEqual(asked(page), ['fix'], 'suggestions are asked for');
});

report('composerAutocompleteToggle');
