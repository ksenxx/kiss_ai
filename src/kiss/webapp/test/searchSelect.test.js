// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// The list of a drop-down with its search box (media/searchSelect.js,
// window.SearchSelect): the real module in a jsdom page of two
// drop-downs, each a select that is never shown and its button, used
// as their user does (the button, the search box, the keyboard, a
// press on an entry) and as their page does (it changes the options
// and locks the select).
//
// * the button opens the list under itself and closes it; the list
//   has an entry for every option, the entry in use marked;
// * typing narrows the entries whatever the case, the first match is
//   marked, an action stays listed, "No match" says that nothing
//   matches;
// * Up and Down move the mark past what cannot be picked, Enter and a
//   press pick: the select is set and says `change`, once;
// * Escape closes and gives the keyboard back, Tab and a press outside
//   close, a window that loses the keyboard (a press in an app's
//   frame) closes, a second list closes the first, and a drop-down
//   that the page hides closes its list;
// * the list follows its select: new options are painted under the
//   search that is typed, a pick the page makes moves the entry in
//   use, a locked select locks the button;
// * the list hangs under the button, inside what of the window is in
//   sight.
//
// jsdom lays nothing out (every box is 0 by 0 at the window's corner)
// and has no visualViewport: the places asserted here are what the
// module's sums give for such a page, and
// src/kiss/tests/webapp/test_top_strip.py measures the list in
// Chromium, where `window.visualViewport` is what the module reads.
// Two things only a browser that lays out can show are asserted there
// and not here: that the list scrolls until the marked entry is in
// it, and that a list whose box changes while it is still on the page
// stays open (here a list never has a box).
//
// jsdom has no IntersectionObserver either, by which the module
// learns that an open list is not on the page.  The page is given one
// that keeps what the module hands it and says nothing by itself, so
// that a test can see whether a list is watched and give the
// browser's word on it (`watch`): those lines of the module cannot
// run here without it.  test_top_strip.py hides a drop-down under
// Chromium's own, also in the instant its list opens.
//
// test/searchSelect.coverage.js requires that this suite runs every
// byte of the module.

/* global require, console, process, __dirname, setTimeout */

'use strict';

const assert = require('assert');
const fs = require('fs');
const path = require('path');
const {JSDOM} = require('jsdom');

const SOURCE =
  fs.readFileSync(
    path.join(__dirname, '..', 'media', 'searchSelect.js'),
    'utf8',
  ) + '\n//# sourceURL=search-select.js';

const PAGE =
  '<!DOCTYPE html><body>' +
  '<span id="fruit-wrap"><button type="button" id="fruit-btn">fruit</button>' +
  '<select id="fruit" hidden>' +
  '<option value="a">Apple</option>' +
  '<option value="b" selected>Banana</option>' +
  '<option value="" disabled>Blackberry (sold out)</option>' +
  '<option value="d">Date</option>' +
  '<option value="" data-action="choose">Choose ...</option>' +
  '</select></span>' +
  '<span id="size-wrap"><button type="button" id="size-btn">size</button>' +
  '<select id="size" hidden><option>Small</option><option>Large</option></select></span>' +
  '<p id="elsewhere">elsewhere</p>' +
  '</body>';

/**
 * A page with the two drop-downs, the list of each attached.
 *
 * @returns {object} The window; `fruit` and `size`, each with its
 *     select, button, list parts, the number of times it opened and
 *     `watch()`: whether the module has the browser watch its list
 *     (`on`) and what the browser's word on it comes through (`told`);
 *     and `changes`, the value every `change` that reached the
 *     document carried.
 */
function makePage() {
  const dom = new JSDOM(PAGE, {
    runScripts: 'outside-only',
    pretendToBeVisual: true,
  });
  const win = dom.window;
  // jsdom has no IntersectionObserver: this one keeps, for each list
  // the module has it watch, whether it still does and what the
  // module is to be told with.  It tells nothing by itself.
  const watches = new Map();
  win.IntersectionObserver = class {
    constructor(told) {
      this.told = told;
    }
    observe(target) {
      watches.set(target, {on: true, told: this.told});
    }
    unobserve(target) {
      watches.get(target).on = false;
    }
  };
  win.eval(SOURCE);
  const page = {win, changes: []};
  win.document.addEventListener('change', e =>
    page.changes.push(e.target.id + '=' + e.target.selectedIndex),
  );
  for (const [id, name] of [
    ['fruit', 'Fruit'],
    ['size', 'Size'],
  ]) {
    const part = {opened: 0};
    part.select = win.document.getElementById(id);
    part.button = win.document.getElementById(id + '-btn');
    win.SearchSelect.attach(
      part.select,
      part.button,
      name,
      id === 'fruit' ? () => part.opened++ : undefined,
    );
    part.popup = part.button.nextElementSibling;
    part.search = part.popup.querySelector('.search-select-search');
    part.list = part.popup.querySelector('.search-select-list');
    part.none = part.popup.querySelector('.search-select-none');
    part.watch = () => watches.get(part.popup);
    page[id] = part;
  }
  return page;
}

/** The entries a list shows, each as its text, in order. */
function entries(part) {
  return Array.from(part.list.children, item => item.textContent);
}

/** The entry of a list that reads `text`. */
function entry(part, text) {
  return Array.from(part.list.children).find(i => i.textContent === text);
}

/** The text of the entry the keyboard is on, null for none. */
function marked(part) {
  const item = part.list.querySelector('.marked');
  const id = part.search.getAttribute('aria-activedescendant');
  assert.strictEqual(id, item ? item.id : null, 'the box points at the mark');
  return item ? item.textContent : null;
}

/** Type `text` into the search box of a list, in place of what it holds. */
function type(page, part, text) {
  part.search.value = text;
  part.search.dispatchEvent(new page.win.Event('input', {bubbles: true}));
}

/**
 * Press `key` in the search box of a list; the event, for what the
 * list did with it.  `more` is what else the event says (a key of the
 * input method).
 */
function press(page, part, key, more) {
  const event = new page.win.KeyboardEvent('keydown', {
    key,
    bubbles: true,
    cancelable: true,
    ...more,
  });
  part.search.dispatchEvent(event);
  return event;
}

/** Whether a list is open, as its three tellers agree. */
function isOpen(part) {
  const open = !part.popup.hidden;
  assert.strictEqual(part.button.getAttribute('aria-expanded'), String(open));
  return open;
}

/** Let the page's observers run. */
function settle() {
  return new Promise(resolve => setTimeout(resolve, 0));
}

function testTheButtonOpensAListOfEveryOption() {
  const page = makePage();
  const {fruit, win} = page;
  // What the page is told of the two before any press.
  assert.strictEqual(fruit.button.getAttribute('aria-haspopup'), 'listbox');
  assert.strictEqual(fruit.button.getAttribute('aria-controls'), 'fruit-list');
  assert.strictEqual(fruit.list.id, 'fruit-list');
  assert.strictEqual(fruit.list.getAttribute('role'), 'listbox');
  assert.strictEqual(fruit.list.getAttribute('aria-label'), 'Fruit');
  assert.strictEqual(fruit.search.getAttribute('role'), 'combobox');
  assert.strictEqual(fruit.search.getAttribute('aria-autocomplete'), 'list');
  assert.strictEqual(fruit.search.getAttribute('aria-controls'), 'fruit-list');
  assert.strictEqual(fruit.search.getAttribute('aria-label'), 'Fruit');
  assert.strictEqual(fruit.search.dataset.autocomplete, 'off');
  assert.strictEqual(fruit.popup.previousElementSibling, fruit.button);
  assert.strictEqual(isOpen(fruit), false);
  assert.strictEqual(fruit.button.disabled, false);

  fruit.button.click();
  assert.strictEqual(isOpen(fruit), true);
  assert.strictEqual(fruit.opened, 1, 'the page is told that it opened');
  assert.strictEqual(win.document.activeElement, fruit.search);
  assert.deepStrictEqual(entries(fruit), [
    'Apple',
    'Banana',
    'Blackberry (sold out)',
    'Date',
    'Choose ...',
  ]);
  const items = Array.from(fruit.list.children);
  assert.ok(items.every(item => item.getAttribute('role') === 'option'));
  assert.deepStrictEqual(
    items.map(item => item.getAttribute('aria-selected')),
    ['false', 'true', 'false', 'false', 'false'],
  );
  assert.deepStrictEqual(
    items.map(item => item.getAttribute('aria-disabled')),
    [null, null, 'true', null, null],
  );
  assert.strictEqual(marked(fruit), 'Banana', 'the entry in use is marked');
  assert.strictEqual(fruit.none.hidden, true);
  // Under the button, in a page that jsdom lays out as boxes of
  // nothing in a window 768px high: 4px under the button, down to
  // 16px over the window's lower edge.
  assert.strictEqual(fruit.popup.style.top, '4px');
  assert.strictEqual(fruit.popup.style.maxHeight, '748px');
  assert.strictEqual(fruit.popup.style.left, '8px');

  fruit.button.click();
  assert.strictEqual(isOpen(fruit), false, 'a second press closes it');
  assert.strictEqual(fruit.opened, 1);
  // The list of a drop-down that tells nobody opens as well.  With
  // no entry left, Down has nothing to go to.
  page.size.button.click();
  assert.strictEqual(isOpen(page.size), true);
  assert.strictEqual(marked(page.size), 'Small');
  type(page, page.size, 'zz');
  press(page, page.size, 'ArrowDown');
  assert.strictEqual(marked(page.size), null);
  console.log('  ok - the button opens a list of every option and closes it');
}

function testTypingNarrowsTheEntries() {
  const page = makePage();
  const {fruit} = page;
  fruit.button.click();
  type(page, fruit, ' B ');
  assert.deepStrictEqual(
    entries(fruit),
    ['Banana', 'Blackberry (sold out)', 'Choose ...'],
    'what contains the text, whatever its case, and the action',
  );
  assert.strictEqual(marked(fruit), 'Banana', 'the first match');
  type(page, fruit, 'black');
  assert.deepStrictEqual(entries(fruit), [
    'Blackberry (sold out)',
    'Choose ...',
  ]);
  assert.strictEqual(marked(fruit), null, 'a match that cannot be picked');
  assert.strictEqual(fruit.none.hidden, true);
  type(page, fruit, 'DATE');
  assert.deepStrictEqual(entries(fruit), ['Date', 'Choose ...']);
  assert.strictEqual(marked(fruit), 'Date');

  type(page, fruit, 'zz');
  assert.deepStrictEqual(entries(fruit), ['Choose ...'], 'the action stays');
  assert.strictEqual(fruit.none.hidden, false);
  assert.strictEqual(fruit.none.textContent, 'No match');
  assert.strictEqual(marked(fruit), null);
  press(page, fruit, 'Enter');
  assert.strictEqual(isOpen(fruit), true, 'Enter picks nothing unmarked');
  assert.deepStrictEqual(page.changes, []);
  press(page, fruit, 'ArrowDown');
  assert.strictEqual(marked(fruit), 'Choose ...');

  type(page, fruit, '');
  assert.strictEqual(entries(fruit).length, 5, 'an empty box shows all');
  assert.strictEqual(fruit.none.hidden, true);
  assert.strictEqual(marked(fruit), 'Banana', 'the entry in use again');
  // An opening starts with an empty box.
  type(page, fruit, 'date');
  fruit.button.click();
  fruit.button.click();
  assert.strictEqual(fruit.search.value, '');
  assert.strictEqual(entries(fruit).length, 5);
  console.log('  ok - typing narrows the entries and marks the first match');
}

function testTheKeyboardMovesTheMarkAndPicks() {
  const page = makePage();
  const {fruit, win} = page;
  fruit.button.click();
  const down = press(page, fruit, 'ArrowDown');
  assert.strictEqual(down.defaultPrevented, true, 'the caret stays put');
  assert.strictEqual(marked(fruit), 'Date', 'past what cannot be picked');
  press(page, fruit, 'ArrowDown');
  press(page, fruit, 'ArrowDown');
  assert.strictEqual(marked(fruit), 'Choose ...', 'the last one holds');
  for (let i = 0; i < 5; i++) press(page, fruit, 'ArrowUp');
  assert.strictEqual(marked(fruit), 'Apple', 'the first one holds');
  // A key of an input method that composes text is none of the list's.
  press(page, fruit, 'ArrowDown', {isComposing: true});
  press(page, fruit, 'Enter', {keyCode: 229});
  assert.strictEqual(marked(fruit), 'Apple');
  assert.strictEqual(isOpen(fruit), true);
  // Nor is a key that types.
  assert.strictEqual(press(page, fruit, 'a').defaultPrevented, false);

  const enter = press(page, fruit, 'Enter');
  assert.strictEqual(enter.defaultPrevented, true);
  assert.strictEqual(isOpen(fruit), false);
  assert.strictEqual(fruit.select.selectedIndex, 0);
  assert.deepStrictEqual(page.changes, ['fruit=0'], 'one change, bubbling');
  assert.strictEqual(win.document.activeElement, fruit.button);
  console.log('  ok - Up and Down move the mark, Enter picks it');
}

function testAPressPicks() {
  const page = makePage();
  const {fruit, win} = page;
  fruit.button.click();
  const hold = new win.MouseEvent('mousedown', {
    bubbles: true,
    cancelable: true,
  });
  entry(fruit, 'Date').dispatchEvent(hold);
  assert.strictEqual(hold.defaultPrevented, true, 'the box keeps the keyboard');
  entry(fruit, 'Blackberry (sold out)').click();
  fruit.list.click();
  assert.strictEqual(isOpen(fruit), true, 'neither is a pick');
  assert.deepStrictEqual(page.changes, []);

  entry(fruit, 'Choose ...').click();
  assert.strictEqual(isOpen(fruit), false);
  assert.strictEqual(
    fruit.select.selectedIndex,
    4,
    'by its place, not its value',
  );
  assert.deepStrictEqual(page.changes, ['fruit=4']);
  assert.strictEqual(win.document.activeElement, fruit.button);

  // The entry in use: the list closes and nothing changed.
  fruit.button.click();
  assert.strictEqual(marked(fruit), 'Choose ...');
  entry(fruit, 'Choose ...').click();
  assert.strictEqual(isOpen(fruit), false);
  assert.deepStrictEqual(page.changes, ['fruit=4']);
  console.log('  ok - a press picks, but for what cannot be picked');
}

function testEscapeTabAndAPressOutsideClose() {
  const page = makePage();
  const {fruit, size, win} = page;
  fruit.button.click();
  const escape = press(page, fruit, 'Escape');
  assert.strictEqual(escape.defaultPrevented, true, 'the key is used up');
  assert.strictEqual(isOpen(fruit), false);
  assert.strictEqual(win.document.activeElement, fruit.button);

  fruit.button.click();
  const tab = press(page, fruit, 'Tab');
  assert.strictEqual(tab.defaultPrevented, false, 'the keyboard moves on');
  assert.strictEqual(isOpen(fruit), false);

  fruit.button.click();
  fruit.search.click();
  assert.strictEqual(isOpen(fruit), true, 'a press in the list is inside');
  win.document.getElementById('elsewhere').click();
  assert.strictEqual(isOpen(fruit), false);
  // Closed, it hears no press: the next one is not its business.
  win.document.getElementById('elsewhere').click();
  assert.strictEqual(isOpen(fruit), false);

  // A press in the frame of an app is no click of this page: the
  // window loses the keyboard to the frame, and says so.  The list
  // closes on that word, and a closed one does not hear it (its
  // button, pressed since, is not undone by a second word).
  fruit.button.click();
  win.dispatchEvent(new win.Event('blur'));
  assert.strictEqual(isOpen(fruit), false, 'the window lost the keyboard');
  fruit.button.click();
  size.button.click();
  win.dispatchEvent(new win.Event('blur'));
  assert.strictEqual(isOpen(size), false);
  size.button.click();
  assert.strictEqual(isOpen(size), true);
  size.button.click();

  fruit.button.click();
  size.button.click();
  assert.strictEqual(isOpen(fruit), false, 'one list at a time');
  assert.strictEqual(isOpen(size), true);

  // The page hides the drop-down under its open list, which has no
  // box then: on the browser's word the list closes, and is closed
  // when the drop-down shows again.  The keyboard was not in its
  // search box.  A word that comes late, for a list that closed
  // meanwhile, changes nothing.
  const wrap = win.document.getElementById('size-wrap');
  size.button.focus();
  assert.strictEqual(size.watch().on, true, 'an open list is watched');
  wrap.hidden = true;
  size.watch().told();
  assert.strictEqual(isOpen(size), false);
  assert.strictEqual(size.watch().on, false, 'a closed one is not');
  wrap.hidden = false;
  size.watch().told();
  assert.strictEqual(isOpen(size), false);
  assert.deepStrictEqual(page.changes, []);
  console.log(
    '  ok - the keys, a press outside, a window that loses the keyboard ' +
      'and a hidden drop-down close it',
  );
}

async function testTheListFollowsItsSelect() {
  const page = makePage();
  const {fruit, win} = page;
  const option = (text, action) => {
    const el = win.document.createElement('option');
    el.textContent = text;
    if (action) el.dataset.action = action;
    return el;
  };
  // Options that change while the list is closed are the next list.
  fruit.select.appendChild(option('Elderberry'));
  await settle();
  assert.deepStrictEqual(entries(fruit), []);
  fruit.button.click();
  assert.strictEqual(entries(fruit).length, 6);

  // Under an open list: what is typed and the mark stay.
  type(page, fruit, 'e');
  press(page, fruit, 'ArrowDown');
  assert.strictEqual(marked(fruit), 'Date');
  fruit.select.insertBefore(option('Cherry'), fruit.select.firstChild);
  await settle();
  assert.strictEqual(fruit.search.value, 'e');
  assert.deepStrictEqual(entries(fruit), [
    'Cherry',
    'Apple',
    'Blackberry (sold out)',
    'Date',
    'Choose ...',
    'Elderberry',
  ]);
  assert.strictEqual(marked(fruit), 'Date', 'the mark stays on its entry');
  // The entry of the mark is gone: the first match takes it.
  fruit.select.options[4].remove();
  await settle();
  assert.strictEqual(marked(fruit), 'Cherry');
  // An action that the mark is on keeps it, though it is no match.
  type(page, fruit, 'zz');
  press(page, fruit, 'ArrowDown');
  assert.strictEqual(marked(fruit), 'Choose ...');
  fruit.select.options[0].remove();
  await settle();
  assert.strictEqual(marked(fruit), 'Choose ...');
  // Nothing marked, nothing to keep.
  type(page, fruit, 'zz');
  fruit.select.appendChild(option('Fig'));
  await settle();
  assert.strictEqual(marked(fruit), null);
  // Two options of one text: the mark stays on its option, not on the
  // first entry that reads the same.
  const twin = option('Twin');
  twin.value = 'second';
  fruit.select.append(option('Twin'), twin);
  type(page, fruit, 'twin');
  press(page, fruit, 'ArrowDown');
  fruit.select.appendChild(option('Twine'));
  await settle();
  const item = fruit.list.querySelector('.marked');
  assert.strictEqual(fruit.select.options[item.dataset.index], twin);
  twin.remove();
  // Deliver the removal now, so only the button's change repaints below.
  await settle();

  // The page picks under the open list: it sets the select, which
  // changes nothing of its markup, and paints the button, which shows
  // the pick.  The entry in use follows, the mark stays, and the list
  // is hung under the button again.
  type(page, fruit, '');
  assert.strictEqual(marked(fruit), 'Banana');
  win.innerHeight = 100;
  fruit.select.selectedIndex = 0;
  fruit.button.textContent = 'Apple';
  await settle();
  assert.deepStrictEqual(
    Array.from(fruit.list.children)
      .filter(item => item.getAttribute('aria-selected') === 'true')
      .map(item => item.textContent),
    ['Apple'],
  );
  assert.strictEqual(marked(fruit), 'Banana');
  assert.strictEqual(fruit.popup.style.maxHeight, '80px');

  // A locked select locks the button and closes the list.
  fruit.select.disabled = true;
  await settle();
  assert.strictEqual(fruit.button.disabled, true);
  assert.strictEqual(isOpen(fruit), false);
  fruit.select.disabled = false;
  await settle();
  assert.strictEqual(fruit.button.disabled, false);
  assert.strictEqual(isOpen(fruit), false);

  // The entry in use cannot be picked, or there is none: the first
  // one that can be is marked.
  fruit.select.selectedIndex = 2;
  fruit.button.click();
  assert.strictEqual(marked(fruit), 'Apple');
  fruit.button.click();
  fruit.select.selectedIndex = -1;
  fruit.button.click();
  assert.strictEqual(marked(fruit), 'Apple');
  assert.ok(
    Array.from(fruit.list.children).every(
      item => item.getAttribute('aria-selected') === 'false',
    ),
  );
  console.log('  ok - the list follows the options and the lock of its select');
}

function testASelectLockedFromTheStartLocksTheButton() {
  const locked = PAGE.replace('id="size" hidden', 'id="size" hidden disabled');
  const win = new JSDOM(locked, {runScripts: 'outside-only'}).window;
  win.eval(SOURCE);
  const button = win.document.getElementById('size-btn');
  win.SearchSelect.attach(win.document.getElementById('size'), button, 'Size');
  assert.strictEqual(button.disabled, true);
  button.click();
  assert.strictEqual(button.getAttribute('aria-expanded'), 'false');
  console.log('  ok - a select locked from the start locks its button');
}

function testTheListIsPutAgainWhenTheWindowChanges() {
  const page = makePage();
  const {fruit, win} = page;
  fruit.button.click();
  assert.strictEqual(fruit.popup.style.maxHeight, '748px');
  // A lower window: the list ends 16px over its lower edge.
  win.innerHeight = 100;
  win.dispatchEvent(new win.Event('resize'));
  assert.strictEqual(fruit.popup.style.maxHeight, '80px');
  win.innerHeight = 50;
  win.dispatchEvent(new win.Event('scroll'));
  assert.strictEqual(fruit.popup.style.maxHeight, '30px');
  // So is a list with no entry marked, which has none to bring back
  // into it.
  type(page, fruit, 'zz');
  assert.strictEqual(marked(fruit), null);
  win.innerHeight = 70;
  win.dispatchEvent(new win.Event('resize'));
  assert.strictEqual(fruit.popup.style.maxHeight, '50px');
  // A window too low for a list under the button leaves it no height.
  win.innerHeight = 10;
  win.dispatchEvent(new win.Event('resize'));
  assert.strictEqual(fruit.popup.style.maxHeight, '0px');
  assert.strictEqual(fruit.popup.style.top, '4px');
  // Closed, it is left where it was.
  fruit.button.click();
  win.innerHeight = 300;
  win.dispatchEvent(new win.Event('resize'));
  win.dispatchEvent(new win.Event('scroll'));
  assert.strictEqual(fruit.popup.style.maxHeight, '0px');
  console.log('  ok - the list is put again when the window changes');
}

async function main() {
  testTheButtonOpensAListOfEveryOption();
  testTypingNarrowsTheEntries();
  testTheKeyboardMovesTheMarkAndPicks();
  testAPressPicks();
  testEscapeTabAndAPressOutsideClose();
  await testTheListFollowsItsSelect();
  testASelectLockedFromTheStartLocksTheButton();
  testTheListIsPutAgainWhenTheWindowChanges();
  console.log('searchSelect: all tests passed');
}

main().catch(err => {
  console.error('FAIL:', err && err.stack ? err.stack : err);
  process.exit(1);
});
