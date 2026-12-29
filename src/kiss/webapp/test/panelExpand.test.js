// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// E2E tests for the panels that fill the window (media/panelExpand.js)
// on a small page of their own: a drawer that is slid away with two
// panels in it, a panel beside it that takes the place of the right
// sidebar while it fills the window (as the chat view does), and two
// sub panels of that sidebar, one with a tab strip under its search
// row and one that is a card in the sidebar and has a search row only
// while it fills the window, for the rules the file follows the app
// with.  The real page's panels are in test/panelExpandPage.test.js.
//
// jsdom lays nothing out, so the tests check what the file does (the
// classes, the button, the events, the scroll offsets and the focus);
// what the classes look like is main.css, measured in a real browser
// by src/kiss/tests/webapp/test_panel_expand.py.  Not reached here:
// the query for an open popover in `onKey`, which jsdom has none of
// (that test presses Escape over an open popover).

/* global require, __dirname, process, console */

'use strict';

const assert = require('assert');
const fs = require('fs');
const path = require('path');
const {JSDOM} = require('jsdom');
const {settle} = require('./simplify2_harness');

// panelExpand.js, named for the coverage gate.
const SOURCE =
  fs.readFileSync(
    path.join(__dirname, '..', 'media', 'panelExpand.js'),
    'utf8',
  ) + '\n//# sourceURL=panel-expand.js';

const PAGE = `<!DOCTYPE html>
<style>#other.kiss-expanded + #meta-panel { display: none; }</style>
<body>
  <div id="drawer" style="transform: translateX(100%)">
    <section id="users" aria-label="Users">
      <div class="hdr"><button id="refresh" type="button">Refresh</button></div>
      <div id="users-body"><input id="users-filter"><ul id="users-list"></ul></div>
    </section>
    <section id="plain">Plain</section>
  </div>
  <div id="other" aria-label="Other"><input id="other-input"></div>
  <div id="meta-panel">
    <section class="meta-section" id="machines" aria-label="Machines">
      <div class="meta-section-top" id="machines-row" hidden><input></div>
      <div class="meta-section-body">
        <div class="recommendation-tools"><button type="button" id="machines-fold">Fold</button></div>
      </div>
    </section>
    <section class="meta-section" id="named" aria-label="Skills">
      <div class="meta-section-top" id="named-row"><input></div>
      <div id="tabs" role="tablist">
        <button type="button" role="tab" aria-controls="pane-one">One</button>
        <button type="button" role="tab" aria-controls="pane-two">Two</button>
        <button type="button" role="tab">A tab of no pane</button>
      </div>
      <div id="pane-one" role="tabpanel">
        <p id="in-one">One</p>
        <div class="meta-section-top" id="inner-row"></div>
      </div>
      <div id="pane-two" role="tabpanel" hidden>Two</div>
    </section>
  </div>
</body>`;

/** A page with panelExpand.js on it: its window, document and API. */
function makePage() {
  const win = new JSDOM(PAGE, {
    runScripts: 'outside-only',
    pretendToBeVisual: true,
  }).window;
  win.eval(SOURCE);
  return {win, doc: win.document, PE: win.PanelExpand};
}

/** Press a key on `target`; returns the event. */
function press(win, target, init) {
  const e = new win.KeyboardEvent(
    'keydown',
    Object.assign({key: 'Escape', bubbles: true, cancelable: true}, init),
  );
  target.dispatchEvent(e);
  return e;
}

/** The `kiss-panel-expand` events the document hears: [id, expanded]. */
function hearEvents(doc) {
  const heard = [];
  doc.addEventListener('kiss-panel-expand', e =>
    heard.push([e.target.id, e.detail.expanded]),
  );
  return heard;
}

function assertExpanded(doc, el, button, why) {
  assert.ok(el.classList.contains('kiss-expanded'), why);
  assert.ok(doc.body.classList.contains('kiss-panel-expanded'), why);
  assert.strictEqual(button.getAttribute('aria-expanded'), 'true', why);
}

function assertBack(doc, el, button, why) {
  assert.ok(!el.classList.contains('kiss-expanded'), why);
  assert.strictEqual(
    doc.querySelector('.kiss-expand-path, .kiss-expand-settling'),
    null,
    why,
  );
  assert.strictEqual(button.getAttribute('aria-expanded'), 'false', why);
}

// A panel with a header row: the button is the row's last button, big
// by its class, named for the panel, and a second attach changes nothing.
// Each of its two drawings is two arrows, a head and a shaft each: the
// one of a panel that fills the window is no cross.
function testAttachPutsTheButtonLastInTheHeader() {
  const {doc, PE} = makePage();
  const users = doc.getElementById('users');
  const hdr = users.querySelector('.hdr');
  const button = PE.attach(users, {label: 'Users', header: '.hdr'});
  assert.strictEqual(hdr.lastElementChild, button);
  assert.strictEqual(button.tagName, 'BUTTON');
  assert.strictEqual(button.type, 'button');
  assert.ok(button.classList.contains('kiss-expand-btn'));
  assert.ok(!button.classList.contains('kiss-expand-corner'));
  assert.ok(!users.classList.contains('kiss-expand-host'));
  assert.strictEqual(button.getAttribute('aria-label'), 'Expand Users');
  assert.strictEqual(button.dataset.tooltip, 'Expand Users');
  assert.strictEqual(button.getAttribute('aria-expanded'), 'false');
  for (const state of ['open', 'shut']) {
    const drawing = button.querySelector('svg.kiss-expand-' + state);
    assert.strictEqual(drawing.querySelectorAll('polyline').length, 2, state);
    assert.strictEqual(drawing.querySelectorAll('line').length, 2, state);
  }
  assert.strictEqual(PE.attach(users, {label: 'Again'}), button);
  assert.strictEqual(doc.querySelectorAll('#users .kiss-expand-btn').length, 1);
  assert.strictEqual(button.getAttribute('aria-label'), 'Expand Users');
  assert.strictEqual(PE.expanded(), null);
}

// Without a header the button lies over the panel's corner; the name
// is the panel's label, or "panel"; a header selector that finds
// nothing leaves the button in the corner.
function testAttachWithoutHeaderUsesTheCorner() {
  const {doc, PE} = makePage();
  const other = doc.getElementById('other');
  const plain = doc.getElementById('plain');
  const users = doc.getElementById('users');
  const button = PE.attach(other);
  assert.strictEqual(other.lastElementChild, button);
  assert.ok(button.classList.contains('kiss-expand-corner'));
  assert.ok(other.classList.contains('kiss-expand-host'));
  assert.strictEqual(button.getAttribute('aria-label'), 'Expand Other');
  const nameless = PE.attach(plain, {header: '.no-such-row'});
  assert.strictEqual(nameless.getAttribute('aria-label'), 'Expand panel');
  assert.ok(nameless.classList.contains('kiss-expand-corner'));
  const named = PE.attach(users, {label: el => el.id + '!', header: '.hdr'});
  assert.strictEqual(named.getAttribute('aria-label'), 'Expand users!');
  assert.strictEqual(named.parentElement, users.querySelector('.hdr'));
}

// A press fills the window: the panel, <body> and every element
// between them wear their classes, the button is the close button,
// and the page hears of it.  A press on it brings all of it back.
function testPressExpandsAndPressAgainCloses() {
  const {doc, PE} = makePage();
  const users = doc.getElementById('users');
  const drawer = doc.getElementById('drawer');
  const heard = hearEvents(doc);
  const button = PE.attach(users, {label: 'Users', header: '.hdr'});
  button.focus();
  button.click();
  assertExpanded(doc, users, button, 'a press expands');
  assert.ok(drawer.classList.contains('kiss-expand-path'));
  assert.ok(!doc.body.classList.contains('kiss-expand-path'));
  assert.strictEqual(button.getAttribute('aria-label'), 'Close expanded Users');
  assert.strictEqual(button.dataset.tooltip, 'Close expanded Users');
  assert.strictEqual(PE.expanded(), users);
  assert.strictEqual(users.parentElement, drawer, 'the panel is not moved');
  assert.deepStrictEqual(heard, [['users', true]]);
  // Expanding what fills the window already tells nobody again.
  PE.expand(users);
  assert.deepStrictEqual(heard, [['users', true]]);

  doc.getElementById('refresh').focus();
  button.click();
  assertBack(doc, users, button, 'a second press closes');
  assert.ok(!doc.body.classList.contains('kiss-panel-expanded'));
  assert.strictEqual(button.getAttribute('aria-label'), 'Expand Users');
  assert.strictEqual(PE.expanded(), null);
  assert.strictEqual(doc.activeElement, button, 'focus on the button');
  assert.deepStrictEqual(heard, [
    ['users', true],
    ['users', false],
  ]);
}

/** Say how much `box` shows of what it holds (jsdom lays nothing out). */
function size(box, name, shown, held) {
  Object.defineProperty(box, 'client' + name, {value: shown});
  Object.defineProperty(box, 'scroll' + name, {value: held, writable: true});
}

// Closing puts every box that can scroll back where it was, to the
// pixel, whatever was scrolled meanwhile.  A box that was scrolled to
// its end shows its end again where more came in; one that was at its
// start is there, also when it held a single pixel more than it
// showed.  A box that held no more than it showed is left to the
// page.
function testCloseRestoresScroll() {
  const {doc, PE} = makePage();
  const users = doc.getElementById('users');
  const body = doc.getElementById('users-body');
  const list = doc.getElementById('users-list');
  const filter = doc.getElementById('users-filter');
  const hdr = users.querySelector('.hdr');
  const refresh = doc.getElementById('refresh');
  PE.attach(users, {label: 'Users', header: '.hdr'});
  // One pixel from its end: 100 of 500 shown, scrolled to 399.
  size(body, 'Height', 100, 500);
  body.scrollTop = 399;
  body.scrollLeft = 7;
  // The list follows its end: 300 of 900 shown, scrolled to 600.
  size(list, 'Height', 300, 900);
  list.scrollTop = 600;
  // A box scrolled sideways only, one that is not at its end, and one
  // at its start that holds one pixel more than it shows.
  size(filter, 'Width', 50, 200);
  filter.scrollLeft = 30;
  size(users, 'Height', 100, 500);
  users.scrollTop = 40;
  size(hdr, 'Height', 99, 100);
  PE.expand(users);
  body.scrollTop = 5;
  body.scrollLeft = 0;
  filter.scrollLeft = 0;
  users.scrollTop = 0;
  hdr.scrollTop = 50;
  hdr.scrollLeft = 3;
  refresh.scrollTop = 9;
  // More came in while the panel filled the window.
  list.scrollHeight = 1500;
  list.scrollTop = 0;
  PE.close();
  assert.strictEqual(body.scrollTop, 399, 'where it was, not at its end');
  assert.strictEqual(body.scrollLeft, 7);
  assert.strictEqual(filter.scrollLeft, 30);
  assert.strictEqual(users.scrollTop, 40);
  assert.strictEqual(list.scrollTop, 1500, 'the list shows its end again');
  assert.deepStrictEqual(
    [hdr.scrollTop, hdr.scrollLeft],
    [0, 0],
    'at its start',
  );
  assert.strictEqual(refresh.scrollTop, 9, 'it could not scroll: left alone');
}

// Escape closes and is used up; a key something inside used first, a
// key of an input method and any other key leave the panel expanded,
// and Escape is nobody's while nothing is expanded.
function testEscape() {
  const {win, doc, PE} = makePage();
  const users = doc.getElementById('users');
  const filter = doc.getElementById('users-filter');
  const button = PE.attach(users, {label: 'Users', header: '.hdr'});
  assert.strictEqual(press(win, doc.body).defaultPrevented, false);

  button.click();
  // An inline form of the panel takes the first Escape.
  let formOpen = true;
  filter.addEventListener('keydown', e => {
    if (e.key !== 'Escape' || !formOpen) return;
    formOpen = false;
    e.preventDefault();
  });
  press(win, filter);
  assertExpanded(doc, users, button, "Escape was the inner form's");
  press(win, filter, {isComposing: true});
  assertExpanded(doc, users, button, 'Escape of an input method');
  press(win, filter, {keyCode: 229});
  assertExpanded(doc, users, button, 'a key the input method processes');
  press(win, filter, {key: 'Enter'});
  assertExpanded(doc, users, button, 'another key');

  filter.focus();
  const e = press(win, filter);
  assert.strictEqual(e.defaultPrevented, true, 'Escape is used up');
  assertBack(doc, users, button, 'Escape closes');
  assert.strictEqual(doc.activeElement, button, 'focus on the button');
}

// close() closes whatever is expanded and nothing when nothing is;
// close(within) only a panel inside that element.  The keyboard goes
// to the button when it was in the panel or nowhere, and stays where
// the page has put it otherwise.
function testCloseApi() {
  const {doc, PE} = makePage();
  const users = doc.getElementById('users');
  const other = doc.getElementById('other');
  const drawer = doc.getElementById('drawer');
  const otherInput = doc.getElementById('other-input');
  const button = PE.attach(users, {label: 'Users', header: '.hdr'});
  PE.close();
  PE.close(other);

  PE.expand(users);
  PE.close(other);
  assertExpanded(doc, users, button, 'the panel is not inside #other');
  otherInput.focus();
  PE.close(drawer);
  assertBack(doc, users, button, 'the panel is inside the drawer');
  assert.strictEqual(doc.activeElement, otherInput, 'the focus stays');

  PE.expand(users);
  doc.getElementById('users-filter').focus();
  PE.close(users);
  assertBack(doc, users, button, 'the panel itself');
  assert.strictEqual(doc.activeElement, button);

  PE.expand(users);
  doc.activeElement.blur();
  PE.close();
  assert.strictEqual(doc.activeElement, button, 'the focus was nowhere');
}

// One panel at a time: expanding another closes the first, without
// taking the keyboard to the first one's button.  A panel the first
// one kept from the page while it filled the window takes over all
// the same; one the page does not show gets the first closed and
// stays as it is.
function testSecondPanelTakesOver() {
  const {win, doc, PE} = makePage();
  const users = doc.getElementById('users');
  const other = doc.getElementById('other');
  const machines = doc.getElementById('machines');
  const heard = hearEvents(doc);
  const first = PE.attach(users, {label: 'Users', header: '.hdr'});
  const second = PE.attach(other);
  first.click();
  second.focus();
  second.click();
  assertBack(doc, users, first, 'the first panel is back');
  assertExpanded(doc, other, second, 'the second fills the window');
  assert.strictEqual(PE.expanded(), other);
  assert.strictEqual(doc.activeElement, second);
  assert.deepStrictEqual(heard, [
    ['users', true],
    ['users', false],
    ['other', true],
  ]);
  assert.strictEqual(doc.querySelectorAll('.kiss-expanded').length, 1);

  // The second panel has the place of the sidebar beside it while it
  // fills the window; a sub panel of that sidebar takes the window.
  const sidebar = doc.getElementById('meta-panel');
  assert.strictEqual(win.getComputedStyle(sidebar).display, 'none');
  PE.expand(machines);
  assert.strictEqual(PE.expanded(), machines);
  assert.ok(!other.classList.contains('kiss-expanded'));
  assert.ok(sidebar.classList.contains('kiss-expand-path'));
  assert.deepStrictEqual(heard.slice(3), [
    ['other', false],
    ['machines', true],
  ]);

  // A panel the page does not show: the window is given back, to nobody.
  users.hidden = true;
  PE.expand(users);
  assert.strictEqual(PE.expanded(), null);
  assert.strictEqual(
    doc.querySelector('.kiss-expanded, .kiss-expand-path'),
    null,
  );
  assert.deepStrictEqual(heard.slice(5), [['machines', false]]);
}

// Nothing expands that has no button and is in no panel, is out of
// the document, or is not displayed (itself or what holds it).  Nor
// does what the page lets leave, which is displayed while it fades
// out (KissPresence of main.js holds its `display`): it is hidden by
// its attribute or marked as leaving, itself or what holds it, and
// stays as inert as the page made it.
function testNothingExpandsThatThePageDoesNotShow() {
  const {doc, PE} = makePage();
  const users = doc.getElementById('users');
  const drawer = doc.getElementById('drawer');
  PE.expand(users);
  assert.strictEqual(PE.expanded(), null, 'no button');
  PE.attach(users, {label: 'Users', header: '.hdr'});
  PE.expand(doc.getElementById('other-input'));
  assert.strictEqual(PE.expanded(), null, 'in no panel');
  users.hidden = true;
  PE.expand(users);
  assert.strictEqual(PE.expanded(), null, 'hidden');
  users.hidden = false;
  users.setAttribute('inert', '');
  for (const node of [users, drawer]) {
    node.style.display = 'block';
    node.hidden = true;
    PE.expand(users);
    assert.strictEqual(PE.expanded(), null, 'hidden, and seen meanwhile');
    node.hidden = false;
    node.dataset.leaving = '';
    PE.expand(users);
    assert.strictEqual(PE.expanded(), null, 'leaving');
    delete node.dataset.leaving;
    node.style.display = '';
  }
  assert.ok(users.hasAttribute('inert'), 'as inert as it was');
  users.removeAttribute('inert');
  drawer.style.display = 'none';
  PE.expand(users);
  assert.strictEqual(PE.expanded(), null, 'in a drawer that is not displayed');
  drawer.style.display = '';
  const loose = doc.createElement('div');
  PE.attach(loose);
  PE.expand(loose);
  assert.strictEqual(PE.expanded(), null, 'not in the document');
  PE.expand(users);
  assert.strictEqual(PE.expanded(), users);
}

// What holds a panel may be inert, as a drawer that is closed is, and
// so may the panel: none of it is while the panel fills the window
// (it takes the window from another panel out of that drawer), and
// all of it is again afterwards.  The page that makes it inert
// meanwhile, a drawer closed behind the panel, gets the window back.
async function testInertHoldersAreNotMeanwhile() {
  const {doc, PE} = makePage();
  const users = doc.getElementById('users');
  const drawer = doc.getElementById('drawer');
  const other = doc.getElementById('other');
  const inert = () =>
    [doc.body, drawer, users].map(node => node.hasAttribute('inert'));
  const button = PE.attach(users, {label: 'Users', header: '.hdr'});
  PE.attach(other);
  drawer.setAttribute('inert', '');
  users.setAttribute('inert', '');
  PE.expand(other);
  PE.expand(users);
  assertExpanded(doc, users, button, 'out of the closed drawer');
  assert.ok(!other.classList.contains('kiss-expanded'));
  assert.deepStrictEqual(inert(), [false, false, false]);
  await settle();
  assertExpanded(doc, users, button, 'what the file lifted closes nothing');
  PE.close();
  assertBack(doc, users, button, 'closed');
  assert.deepStrictEqual(inert(), [false, true, true]);

  // The page closes the drawer once more behind the panel.
  users.removeAttribute('inert');
  PE.expand(users);
  assert.deepStrictEqual(inert(), [false, false, false]);
  drawer.setAttribute('inert', '');
  await settle();
  assertBack(doc, users, button, 'the drawer was closed behind the panel');
  assert.deepStrictEqual(inert(), [false, true, false]);

  // A page that is inert as a whole is no different.
  doc.body.setAttribute('inert', '');
  button.click();
  assertExpanded(doc, users, button, 'in an inert page');
  assert.deepStrictEqual(inert(), [false, false, false]);
  button.click();
  assert.deepStrictEqual(inert(), [true, true, false]);
}

// While a panel fills the window the page hides or inerts what holds
// it: the window is given back, and the keyboard is left alone.  A
// change that hides nothing changes nothing.
async function testThePageHidesWhatHoldsThePanel() {
  for (const hide of [
    doc => (doc.getElementById('drawer').style.display = 'none'),
    doc => doc.getElementById('drawer').setAttribute('inert', ''),
    doc => (doc.getElementById('users').hidden = true),
    doc => doc.body.setAttribute('inert', ''),
  ]) {
    const {doc, PE} = makePage();
    const users = doc.getElementById('users');
    const otherInput = doc.getElementById('other-input');
    const button = PE.attach(users, {label: 'Users', header: '.hdr'});
    PE.expand(users);
    otherInput.focus();
    doc.getElementById('drawer').classList.add('open');
    doc.body.classList.add('busy');
    await settle();
    assertExpanded(doc, users, button, 'nothing was hidden');
    hide(doc);
    await settle();
    assertBack(doc, users, button, 'hidden by the page: ' + hide);
    assert.strictEqual(PE.expanded(), null);
    assert.strictEqual(doc.activeElement, otherInput);
    // Nothing is watched any more.
    doc.getElementById('drawer').classList.remove('open');
    await settle();
  }
}

// The button keeps its place, last in the row that heads its panel,
// whatever the page does there: adds a button to the row (the
// keyboard stays on the expand button), takes the row away and
// builds another later (the button lies over the corner meanwhile,
// where it stays among what comes to the panel), or shows a second
// row that heads the panel (a thread beside a conversation): the
// button is in the last row that shows.
async function testButtonKeepsItsPlace() {
  const {win, doc, PE} = makePage();
  PE.watch([
    {selector: '#drawer > section', header: '.hdr:not([hidden])', label: 'it'},
  ]);
  const users = doc.getElementById('users');
  const hdr = users.querySelector('.hdr');
  const button = hdr.lastElementChild;
  const inCorner = () => [
    button.parentElement === users,
    button.classList.contains('kiss-expand-corner'),
    users.classList.contains('kiss-expand-host'),
  ];
  assert.ok(button.classList.contains('kiss-expand-btn'));

  button.focus();
  hdr.appendChild(doc.createElement('button'));
  await settle();
  assert.strictEqual(hdr.lastElementChild, button, 'last again');
  assert.strictEqual(doc.activeElement, button, 'the keyboard stays');
  assert.deepStrictEqual(inCorner(), [false, false, false]);

  hdr.remove();
  await settle();
  assert.deepStrictEqual(inCorner(), [true, true, true], 'no row: the corner');
  users.appendChild(doc.createElement('p'));
  await settle();
  assert.strictEqual(button.nextElementSibling.tagName, 'P', 'not moved');
  const built = doc.createElement('div');
  built.className = 'hdr';
  built.innerHTML = '<button type="button">The row\'s own</button>';
  users.prepend(built);
  await settle();
  assert.strictEqual(built.lastElementChild, button, 'in the row built later');
  assert.deepStrictEqual(inCorner(), [false, false, false]);

  const second = doc.createElement('div');
  second.className = 'hdr';
  second.hidden = true;
  users.appendChild(second);
  await settle();
  assert.strictEqual(built.lastElementChild, button, 'a row that is hidden');
  second.hidden = false;
  await settle();
  assert.strictEqual(second.lastElementChild, button, 'the last row on show');
  second.hidden = true;
  await settle();
  assert.strictEqual(built.lastElementChild, button, 'back in the first');
  assert.strictEqual(users.querySelectorAll('.kiss-expand-btn').length, 1);
  win.close();
}

// `expand` takes an element in a panel: the panel that holds it fills
// the window.  A pane of a tab strip that is not on show is put on
// show first, by a press on its tab, also in a panel that fills the
// window already; what is hidden and no tab's pane stays hidden.
function testExpandOfWhatIsInAPanel() {
  const {doc, PE} = makePage();
  const named = doc.getElementById('named');
  const one = doc.getElementById('pane-one');
  const two = doc.getElementById('pane-two');
  const inOne = doc.getElementById('in-one');
  // The tab strip of the page: a press shows the pane of the tab.
  doc.getElementById('tabs').addEventListener('click', e => {
    const shown = e.target.getAttribute('aria-controls');
    for (const pane of [one, two]) pane.hidden = pane.id !== shown;
  });
  PE.expand(inOne);
  assert.strictEqual(PE.expanded(), named);
  assert.deepStrictEqual([one.hidden, two.hidden], [false, true], 'no press');
  PE.expand(two);
  assert.strictEqual(PE.expanded(), named);
  assert.deepStrictEqual([one.hidden, two.hidden], [true, false], 'its tab');
  PE.close();
  PE.expand(one);
  assert.strictEqual(PE.expanded(), named);
  assert.deepStrictEqual(
    [one.hidden, two.hidden],
    [false, true],
    'from closed',
  );
  PE.close();
  inOne.hidden = true;
  PE.expand(inOne);
  assert.strictEqual(PE.expanded(), named);
  assert.ok(inOne.hidden, 'no tab shows it');
}

// The page is followed: what a rule selects gets its button, now and
// when it comes later; a button the page dropped with its row is put
// back; and a panel that leaves the page while it fills the window
// gives the window back.
async function testWatchFollowsThePage() {
  const {win, doc, PE} = makePage();
  PE.watch([
    {
      selector: '#drawer > section',
      header: '.hdr',
      label: el => 'the ' + el.id,
    },
    {selector: '.late', label: 'late panel'},
  ]);
  const users = doc.getElementById('users');
  const button = users.querySelector('.hdr > .kiss-expand-btn');
  assert.strictEqual(button.getAttribute('aria-label'), 'Expand the users');
  assert.ok(doc.querySelector('#plain > .kiss-expand-btn.kiss-expand-corner'));

  // A panel that comes later, alone and inside what comes.
  const late = doc.createElement('div');
  late.className = 'late';
  const wrap = doc.createElement('div');
  wrap.innerHTML = 'text<div class="late" id="inner"></div>';
  doc.body.append(late, wrap, 'a text node');
  await settle();
  const lateButton = late.querySelector('.kiss-expand-btn');
  assert.strictEqual(
    lateButton.getAttribute('aria-label'),
    'Expand late panel',
  );
  assert.ok(doc.querySelector('#inner > .kiss-expand-btn'));

  // The page builds a header again: the same button is back in it.
  users.querySelector('.hdr').innerHTML = '<button type="button">New</button>';
  await settle();
  const hdr = users.querySelector('.hdr');
  assert.strictEqual(hdr.lastElementChild, button, 'the button is back');
  assert.strictEqual(hdr.querySelectorAll('.kiss-expand-btn').length, 1);
  // A panel that is out of the page while its header is built again
  // (nothing is seen of what happens to it there) has the button back
  // when it comes back.
  const drawer = users.parentElement;
  users.remove();
  await settle();
  hdr.innerHTML = '<button type="button">Newer</button>';
  drawer.appendChild(users);
  await settle();
  assert.strictEqual(hdr.lastElementChild, button, 'back with its panel');
  assert.strictEqual(hdr.querySelectorAll('.kiss-expand-btn').length, 1);
  // A copy of a button is nobody's: its going is no concern.
  const copy = button.cloneNode(true);
  doc.body.appendChild(copy);
  copy.remove();
  // A whole panel that goes takes its button along; nothing is put back.
  doc.getElementById('plain').remove();
  await settle();

  // The panel that fills the window leaves the page.
  lateButton.click();
  assert.strictEqual(PE.expanded(), late);
  late.remove();
  await settle();
  assert.strictEqual(PE.expanded(), null);
  assert.ok(!doc.body.classList.contains('kiss-panel-expanded'));
  assert.ok(!late.classList.contains('kiss-expanded'));
  win.close();
}

// The app's own rules: a sub panel of the right sidebar is named by
// its label and has its button at the end of the row of its search
// box, after the box, not in a row of that class further in.  One
// that is a card in the sidebar (the Recommendations) has it in the
// group of buttons over the card's corner, after the button that
// folds the card, and at the end of its search row while it fills the
// window: the button is in its other row, with the keyboard it had,
// as soon as the panel has taken the window or given it back.
function testAppRulesNameTheSidebarPanels() {
  const {doc, PE} = makePage();
  const named = doc.getElementById('named-row').lastElementChild;
  assert.strictEqual(named.getAttribute('aria-label'), 'Expand Skills');
  assert.strictEqual(doc.getElementById('inner-row').childElementCount, 0);
  assert.strictEqual(named.previousElementSibling.tagName, 'INPUT');
  assert.strictEqual(doc.querySelectorAll('#named .kiss-expand-btn').length, 1);

  const machines = doc.getElementById('machines');
  const row = doc.getElementById('machines-row');
  const tools = machines.querySelector('.recommendation-tools');
  const button = machines.querySelector('.kiss-expand-btn');
  /**
   * Where the button is: the class of its row, what stands before it
   * there (its id, else its tag) and whether the button ends the row.
   */
  const place = () => [
    button.parentElement.className,
    button.previousElementSibling.id || button.previousElementSibling.tagName,
    button === button.parentElement.lastElementChild,
  ];
  assert.strictEqual(button.getAttribute('aria-label'), 'Expand Machines');
  assert.deepStrictEqual(place(), ['recommendation-tools', 'machines-fold', true]);
  // The page shows the search row when it hears that the panel has
  // the window, as main.js does.
  doc.addEventListener('kiss-panel-expand', e => {
    row.hidden = !e.detail.expanded;
  });
  button.focus();
  button.click();
  assert.strictEqual(PE.expanded(), machines);
  assert.deepStrictEqual(place(), ['meta-section-top', 'INPUT', true]);
  assert.strictEqual(tools.childElementCount, 1, 'the fold button stays');
  assert.strictEqual(doc.activeElement, button, 'the keyboard is moved along');
  button.click();
  assert.strictEqual(PE.expanded(), null);
  assert.deepStrictEqual(place(), ['recommendation-tools', 'machines-fold', true]);
  assert.strictEqual(row.childElementCount, 1, 'the search row has its box');
  assert.strictEqual(doc.activeElement, button);
  assert.strictEqual(machines.querySelectorAll('.kiss-expand-btn').length, 1);
}

async function runTests() {
  const tests = [
    testAttachPutsTheButtonLastInTheHeader,
    testAttachWithoutHeaderUsesTheCorner,
    testPressExpandsAndPressAgainCloses,
    testCloseRestoresScroll,
    testEscape,
    testCloseApi,
    testSecondPanelTakesOver,
    testNothingExpandsThatThePageDoesNotShow,
    testInertHoldersAreNotMeanwhile,
    testThePageHidesWhatHoldsThePanel,
    testButtonKeepsItsPlace,
    testExpandOfWhatIsInAPanel,
    testWatchFollowsThePage,
    testAppRulesNameTheSidebarPanels,
  ];
  for (const t of tests) {
    await t();
    console.log('PASS', t.name);
  }
}

runTests().then(
  () => console.log('\nAll tests passed'),
  err => {
    console.error('FAIL:', err && err.stack ? err.stack : err);
    process.exit(1);
  },
);
