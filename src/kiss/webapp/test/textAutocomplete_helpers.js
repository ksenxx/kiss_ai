// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

/* global require, module, setImmediate */

'use strict';

// What the suites of the autocomplete of the text boxes share
// (textAutocomplete.test.js and the suites that test it with what
// another part of the page says): the page of boxes of every sort and
// the real chat page, each with what it records, how its user types,
// presses and swipes there, and what the module then shows.

const assert = require('assert');
const fs = require('fs');
const path = require('path');
const {JSDOM} = require('jsdom');
const harness = require('./simplify2_harness');
const {installTokenisedCss} = require('./designTokens');
const {makeRunner} = require('./ui_antipattern_harness');

const {send, byId, ofType, typeInto} = harness;
const MODULE =
  fs.readFileSync(path.join(harness.MEDIA, 'textAutocomplete.js'), 'utf8') +
  '\n//# sourceURL=text-autocomplete-module.js';
// What the eval'd scripts of the real page are called for the gate.
const SOURCE_URLS = {
  'main.js': 'text-autocomplete-page.js',
  'textAutocomplete.js': 'text-autocomplete-module.js',
};
const KEY = 'kissAutocomplete:';
const ANN = 'ann@example.com';
const BOB = 'bob@example.com';
// Whom the first part's page knows, as the page of a machine says it:
// in no order, one twice, and two that are no addresses.
const PEOPLE = [
  'zed@x.io',
  BOB,
  'bo.li@corp.org',
  ' ' + ANN + ' ',
  'abo@site.net',
  BOB,
  'nobody',
  '@nowhere',
  'cy@a.org',
  'di@a.org',
  'ed@a.org',
  'flo@a.org',
];
// The first eight of them, as "@" alone lists them.
const FIRST_EIGHT = [
  'abo@site.net',
  ANN,
  'bo.li@corp.org',
  BOB,
  'cy@a.org',
  'di@a.org',
  'ed@a.org',
  'flo@a.org',
];
// What the button shows (`shows`) while the ghost text is on, and off.
const WHILE_ON = ['Turn off autocomplete', false];
const WHILE_OFF = ['Turn on autocomplete', true];
// The keys that do what a press of the button does: Ctrl+Space.
const CTRL_SPACE = {ctrlKey: true};

// The boxes of the first part.  In <main>: the ones that are served.
// After it: one per rule that leaves a box alone.
const BOXES = `<!DOCTYPE html><body>
<main>
  <input id="search" type="search" placeholder="Search by keyword" style="font-size: 17px">
  <input class="title wide" maxlength="14" aria-label="Title">
  <input name="nick">
  <input>
  <textarea id="note" rows="3"></textarea>
  <input id="monkey-name">
  <input id="key-notes" data-autocomplete="notes">
  <input name="filter" placeholder="Type to filter" autocapitalize="off" aria-label="Add to Key people">
  <input id="lookup" type="search" autocapitalize="none">
  <button id="go" type="button">Go</button>
</main>
<input id="pw" type="password">
<input id="amount" type="number">
<input id="mail" inputmode="email">
<input id="digits" inputmode="numeric">
<input id="host" autocapitalize="off">
<input id="code" autocapitalize="none">
<input id="bar" placeholder="Search or enter address" autocapitalize="off">
<input id="keyed" data-key="OPENAI">
<input id="keyed-named" data-key="OPENAI" data-autocomplete="notes">
<input id="api-token">
<input name="password">
<input id="site" placeholder="https://example.com">
<input id="folder" aria-label="Folder path">
<input id="locked" readonly>
<input id="marked" data-autocomplete="off">
<form data-autocomplete="off"><input id="inside"><input id="inside-named" data-autocomplete="notes"></form>
<div popover><input id="popped"></div>
<dialog open><input id="asked"></dialog>
<textarea id="task-input"></textarea>
<iframe id="frame"></iframe>
</body>`;
const SERVED = [
  '#search',
  '.title',
  '[name="nick"]',
  'main > input:nth-of-type(4)',
  '#note',
  '#monkey-name',
  '#key-notes',
  '[name="filter"]',
  '#lookup',
];
const NOT_SERVED = [
  '#go',
  '#pw',
  '#amount',
  '#mail',
  '#digits',
  '#host',
  '#code',
  '#bar',
  '#keyed',
  '#keyed-named',
  '#api-token',
  '[name="password"]',
  '#site',
  '#folder',
  '#locked',
  '#marked',
  '#inside',
  '#inside-named',
  '#popped',
  '#asked',
  '#task-input',
];

// The runner closes a test's pages when it has ended.
const windows = [];
const {test, report} = makeRunner({windows});
// The tests of this file (onPage), run one after the other at its end
// (main): one that waits for its page has ended before the next starts.
const tests = [];
// What a press is made of, in the order a browser delivers it, and how
// a page hears one: each part by its window, then by its document.
const PRESS = ['pointerdown', 'mousedown', 'click'];
const HEARD = PRESS.flatMap(name => [name, name]);

/**
 * What every page of this suite records: the messages its module asks
 * the daemon with (`asked`), the 300 ms waits before it asks
 * (`timers`), the keys, the `input` events, the presses and the lifted
 * fingers that reached the page's own listeners (`keys`, `inputs`,
 * `presses`, `touches`: a lift whose default the module prevented is
 * none of the page's) and what the page left uncaught (`errors`).
 */
function watch(win) {
  const page = {
    win,
    doc: win.document,
    asked: [],
    keys: [],
    inputs: 0,
    presses: [],
    touches: 0,
    errors: [],
  };
  page.timers = harness.recordTimers(win, 300);
  win.addEventListener('error', e => page.errors.push(e.message));
  win.document.addEventListener('keydown', e => page.keys.push(e.key));
  win.document.addEventListener('input', () => {
    page.inputs += 1;
  });
  // As the page hears a press outside what it has open (a list, a menu).
  for (const name of PRESS) {
    win.document.addEventListener(name, () => page.presses.push(name), true);
  }
  // As the page hears a swipe between a phone's screens (mobileSwipe.js).
  const lifted = e => {
    if (!e.defaultPrevented) page.touches += 1;
  };
  win.document.addEventListener('touchend', lifted, true);
  windows.push(win);
  return page;
}

/**
 * The page of the first part: the boxes, the module, and the daemon the
 * module is connected to (`connected: false`: to none).  `url: null`
 * opens a page whose localStorage throws.
 */
function boxesPage({url = 'https://localhost/', connected = true} = {}) {
  const options = {runScripts: 'outside-only', pretendToBeVisual: true};
  if (url) options.url = url;
  const win = new JSDOM(BOXES, options).window;
  // jsdom lays nothing out and has no scrollIntoView of its own.
  win.Element.prototype.scrollIntoView = function () {};
  const page = watch(win);
  win.eval(MODULE);
  // As a script that loads after the module hears every press in the
  // window, before any of the page's elements does.
  for (const name of PRESS) {
    win.addEventListener(name, () => page.presses.push(name), true);
  }
  if (connected) win.TextAutocomplete.connect(msg => page.asked.push(msg));
  win.TextAutocomplete.setPeople(PEOPLE);
  return page;
}

/** A test: *body* on a page of *makePage*, run in its turn (main). */
function onPage(name, makePage, body) {
  tests.push({name, makePage, body});
}

/** Run a test of onPage; whatever its page left uncaught fails it. */
async function run({makePage, body}) {
  const page = makePage();
  await body(page);
  assert.deepStrictEqual(page.errors, [], 'nothing is left uncaught');
}

/** Give the box at *selector* the keyboard. */
function focus(page, selector) {
  const box = page.doc.querySelector(selector);
  box.focus();
  assert.strictEqual(
    page.doc.activeElement,
    box,
    selector + ' has the keyboard',
  );
  return box;
}

/** Whether a box is served: the module's layer shows, last of the page. */
function served(page) {
  const layer = page.doc.querySelector('.kiss-ta-layer');
  if (!layer || layer.hidden) return false;
  assert.strictEqual(page.doc.body.lastElementChild, layer, 'over everything');
  return true;
}

/** Type *text* into *box*, the caret at its end or at *caret*. */
function type(page, box, text, caret = text.length) {
  box.value = text;
  box.setSelectionRange(caret, caret);
  box.dispatchEvent(new page.win.Event('input', {bubbles: true}));
}

/** Move the caret of *box* without a keystroke, as a click does. */
function moveCaret(page, box, caret) {
  box.setSelectionRange(caret, caret);
  page.doc.dispatchEvent(new page.win.Event('selectionchange'));
}

/** Press a key in *target*; the event tells whether the module took it. */
function key(page, target, name, init) {
  const down = {key: name, bubbles: true, cancelable: true, ...init};
  const e = new page.win.KeyboardEvent('keydown', down);
  target.dispatchEvent(e);
  return e;
}

/** The typing rests: the texts the daemon is asked to continue. */
function rest(page) {
  page.asked.length = 0;
  harness.fireTimers(page.timers);
  return page.asked.map(msg => msg.query);
}

/**
 * The daemon's answer to the last request: *suggestion* for the text
 * of the box that has the keyboard, to the asker of that request;
 * *over* changes what the answer says.
 */
function reply(page, suggestion, over) {
  const last = page.asked[page.asked.length - 1];
  const data = {
    type: 'ghost',
    suggestion,
    query: page.doc.activeElement.value,
    tabId: last.tabId,
    ...over,
  };
  page.win.dispatchEvent(new page.win.MessageEvent('message', {data}));
}

/** Type *text* into *box* and let the daemon offer *suggestion* for it. */
function offer(page, box, text, suggestion) {
  type(page, box, text);
  assert.deepStrictEqual(rest(page), [text]);
  reply(page, suggestion);
}

/** The ghost text painted after the box's text; '' when there is none. */
function ghost(page) {
  const el = page.doc.querySelector('.kiss-ta-ghost .ghost-text');
  return el ? el.textContent : '';
}

/** The addresses of the open list, the marked one in brackets; [] while closed. */
function listed(page) {
  const list = page.doc.querySelector('.kiss-ta-list');
  if (!list || list.hidden) return [];
  return Array.from(list.querySelectorAll('.ac-item'), row => {
    const marked = row.classList.contains('sel');
    assert.strictEqual(row.getAttribute('aria-selected'), String(marked));
    return marked ? '[' + row.dataset.text + ']' : row.dataset.text;
  });
}

/**
 * The button's label and whether it is struck through; its tooltip is
 * the label and the keys that do the same.
 */
function shows(page) {
  const btn = page.doc.querySelector('.kiss-ta-btn');
  const label = btn.getAttribute('aria-label');
  assert.deepStrictEqual(
    [btn.dataset.tooltip, btn.getAttribute('aria-keyshortcuts')],
    [label + ' (Ctrl+Space)', 'Control+Space'],
  );
  return [label, btn.classList.contains('is-off')];
}

/**
 * A press of *el* (the button, a row of the list) as a browser delivers
 * it: the keyboard moves to what is pressed unless the page cancels
 * the press (jsdom moves none by itself).
 */
function press(page, el) {
  const init = {bubbles: true, cancelable: true};
  el.dispatchEvent(new page.win.MouseEvent('pointerdown', init));
  if (el.dispatchEvent(new page.win.MouseEvent('mousedown', init))) el.focus();
  el.dispatchEvent(new page.win.MouseEvent('click', init));
}

/**
 * A finger went down on *target* or left it (*name*: `touchstart`,
 * `touchend`): *touches* are the fingers on the screen after it, each
 * where it is ([x, y]), and *changed* is the one it is about.
 */
function touch(page, target, name, touches, changed) {
  const at = ([x, y]) => ({clientX: x, clientY: y});
  const e = new page.win.Event(name, {bubbles: true, cancelable: true});
  Object.defineProperty(e, 'touches', {value: touches.map(at)});
  Object.defineProperty(e, 'changedTouches', {value: [at(changed)]});
  target.dispatchEvent(e);
  return e;
}

/** One finger down on *target* at (x0, y0) and up at (x1, y1). */
function swipe(page, target, x0, y0, x1, y1) {
  touch(page, target, 'touchstart', [[x0, y0]], [x0, y0]);
  return touch(page, target, 'touchend', [], [x1, y1]);
}

/**
 * The chat page with the module (`module: false`: without it, as a
 * page that does not load it), the keyboard in its composer.
 */
function chatPage({module = true} = {}) {
  let page;
  const beforeScripts = win => {
    installTokenisedCss(win, 'main.css');
    page = watch(win);
  };
  const extraScripts = module ? ['machinesPane.js', 'textAutocomplete.js'] : [];
  const made = harness.makePage({
    sourceUrl: SOURCE_URLS,
    extraScripts,
    beforeScripts,
  });
  page.posted = made.posted;
  page.tabId = page.win._testApi.getActiveTabId();
  page.inp = byId(page.win, 'task-input');
  page.inp.focus();
  return page;
}

/** The daemon's `machines` event: this machine and one it reaches. */
function machinesEvent() {
  const machine = (name, local) => ({
    name,
    label: name,
    address: 'https://' + name + ':8787',
    fingerprint: 'aaaa-bbbb',
    local,
    status: 'reachable',
    error: '',
  });
  return {
    type: 'machines',
    machines: [machine('here', true), machine('lab', false)],
    action: '',
    name: '',
    error: '',
  };
}

/** The rows of the composer's open list as [section or type, text]; [] while closed. */
function composerList(page) {
  const list = byId(page.win, 'autocomplete');
  if (list.style.display !== 'block') return [];
  return Array.from(list.querySelectorAll('.ac-section, .ac-item'), row =>
    row.classList.contains('ac-section') ? row.textContent : row.dataset.text,
  );
}

/**
 * Type *draft* into the composer and let the daemon list *files* for
 * its mention; the typing must have asked for them, once.
 */
function mention(page, draft, files) {
  const before = page.posted.length;
  typeInto(page.win, page.inp, draft);
  const asked = ofType(page.posted.slice(before), 'getFiles');
  assert.strictEqual(asked.length, 1, 'one getFiles for ' + draft);
  send(page.win, {type: 'files', prefix: asked[0].prefix, files});
}

/** Run the tests of onPage in turn, then tell how they went, as suite *name*. */
async function main(name) {
  for (const each of tests) await test(each.name, () => run(each));
  report(name);
}

module.exports = {
  ANN,
  BOB,
  KEY,
  PEOPLE,
  FIRST_EIGHT,
  WHILE_ON,
  WHILE_OFF,
  CTRL_SPACE,
  SERVED,
  NOT_SERVED,
  HEARD,
  boxesPage,
  chatPage,
  onPage,
  main,
  // The page's next turn: what it had queued has run (a box that opened
  // a list of its own, or was locked, is told of to the module so).
  turn: harness.flushMicrotasks,
  focus,
  served,
  type,
  moveCaret,
  key,
  rest,
  reply,
  offer,
  ghost,
  listed,
  shows,
  press,
  touch,
  swipe,
  machinesEvent,
  composerList,
  mention,
};
