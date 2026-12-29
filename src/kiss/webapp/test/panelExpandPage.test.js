// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// E2E tests for the panels that fill the window (media/panelExpand.js)
// on the real page: chat.html with main.js and panelExpand.js, as the
// browser loads them.  What the file does on a small page of its own
// is in test/panelExpand.test.js; this suite shows where the app's
// panels keep the button and which have none, that each of the
// others fills the window and comes back, and what main.js does
// about a panel that fills the window: the right sidebar measures
// its sections again, a text put into the message box, a chat that
// opens and a file picked in the Explorer get the window back, the
// Chats drawer leaves the window to the chat view under it, a
// sidebar whose drawer is closed is in reach while a sub panel of it
// fills the window, and the docked sidebar stays in reach beside a
// file shown next to the chat.  The content pane fills the window
// with the row of its tabs on either layout, and the chat view keeps
// the tabs of its sub-agents.  The page and what is true of a panel
// on it are in test/panelExpandPage_helpers.js, for the suites that
// show more panels on this page.
//
// The page is styled as served (main.css and remote-codex.css, the
// design tokens inlined): a panel the page does not display is not
// expanded, and a folded section shows what it holds only while it
// fills the window.  jsdom never matches a width media feature, so
// the block of the layout a test is about is installed as
// `@media screen` (designTokens.js); without it #meta-panel is
// `display: none` (main.css) on every layout.  Where a panel is on
// the screen and how big is measured in a real browser
// (src/kiss/tests/webapp/test_panel_expand.py).

/* global require, process, console */

'use strict';

const assert = require('assert');
const {send, settle, click, openChat} = require('./simplify2_harness');
const {key, showApp} = require('./ui_antipattern_harness');
const {
  makePage,
  closePage,
  el,
  sections,
  sectionName,
  rowOf,
  buttonOf,
  describe,
  computedDisplay,
  displayed,
  assertButton,
  assertFills,
  assertBack,
  assertFillsAndComesBack,
} = require('./panelExpandPage_helpers');

// The sub panels of the right sidebar, by id.
const SECTIONS = ['meta-launcher-section', 'meta-recommendations'];

/** Give the Recommendations section a task to show. */
function recommend(page) {
  send(page.win, {
    type: 'recommendations',
    generatedAt: Date.now(),
    tasks: ['Write the release notes'],
  });
}

/** The daemon opens the file `name` of the chat in tab `tabId` in a tab. */
function showFile(page, name, tabId = 'a1') {
  send(page.win, {
    type: 'fileContent',
    tabId,
    path: '/ws/' + name,
    name,
    content: '# ' + name,
    version: 'v1',
  });
}

/** Open a chat tab on /ws and a file of it beside the chat. */
function openFile(page) {
  openChat(page.win);
  showFile(page, 'notes.md');
}

/** The names on the tabs of the tab row `list`, in order. */
function tabNames(list) {
  return Array.from(
    list.querySelectorAll('.chat-tab-label'),
    label => label.textContent,
  );
}

// At load the Recommendations have their button, named as they are
// labelled: they have no title row, so it is in the group of buttons
// over their card's corner, after the button that folds the card.
// The Apps have none: their first row ends with the "_" that
// collapses the side panel, after the back button and the search
// box.  Nor has the Chats panel.  The chat view, which has no header
// row, has it over its corner.  No other button is on the page.
function testEveryPanelOfThePageHasItsButton() {
  const page = makePage();
  const all = sections(page);
  const ids = all.map(section => section.id);
  assert.deepStrictEqual(ids, SECTIONS);
  const [apps, recommendations] = all;
  assertButton(recommendations, sectionName(recommendations));
  assert.strictEqual(sectionName(recommendations), 'Recommendations');
  assert.strictEqual(recommendations.querySelector('.sidebar-hdr'), null);
  assert.deepStrictEqual(
    [rowOf(recommendations), ...rowOf(recommendations).children].map(describe),
    ['.recommendation-tools', '.meta-section-toggle', '.kiss-expand-btn'],
  );
  assert.strictEqual(sectionName(apps), 'Apps');
  assert.strictEqual(apps.querySelector('.meta-section-toggle'), null);
  assert.deepStrictEqual(
    [apps.firstElementChild, ...apps.firstElementChild.children].map(describe),
    [
      '.meta-section-top',
      '#meta-app-back',
      '#meta-launcher-search',
      '#meta-collapse-btn',
    ],
  );
  for (const panel of [apps, el(page, 'sidebar')])
    assert.strictEqual(panel.querySelector('.kiss-expand-btn'), null);
  assertButton(el(page, 'app'), 'chat');
  // The content pane has it last in the row of its tabs.
  assertButton(el(page, 'content-pane'), 'contents');
  // What opens in the flow of the page and is in the page from the
  // start: the settings, the promptlets and the sign-in panel.
  assertButton(el(page, 'settings-panel'), 'settings');
  assertButton(el(page, 'tricks-panel'), 'promptlets');
  assertButton(el(page, 'signin-modal'), 'sign-in');
  assert.strictEqual(page.doc.querySelectorAll('.kiss-expand-btn').length, 6);
  assertBack(page, 'nothing fills the window at load');
  closePage(page);
}

// A press makes each panel fill the window; the same button, Escape
// and PanelExpand.close() bring it back.  One panel fills the window
// at a time: the button of another takes the window over.  The Chats
// panel and the Apps never fill it: what is asked of either goes to
// the nearest panel that holds it, the chat view.
function testEachPanelFillsTheWindowAndComesBack() {
  const page = makePage();
  const {win, doc, PE} = page;
  recommend(page);
  const recommendations = el(page, 'meta-recommendations');
  const app = el(page, 'app');
  assertFillsAndComesBack(page, recommendations, 'Recommendations');
  assertFillsAndComesBack(page, app, 'chat');
  // A sub panel of the right sidebar is held by the sidebar and by
  // #app: neither may hold it back or cut it.
  click(win, buttonOf(recommendations));
  assert.deepStrictEqual(
    Array.from(doc.querySelectorAll('.kiss-expand-path'), describe),
    ['#app', '#meta-panel'],
  );
  // The chat view takes the window over.
  click(win, buttonOf(app));
  assertFills(page, app, 'chat');
  assert.strictEqual(
    buttonOf(recommendations).getAttribute('aria-expanded'),
    'false',
  );
  PE.close();
  for (const id of ['sidebar', 'meta-launcher-section']) {
    PE.expand(el(page, id));
    assertFills(page, app, 'chat');
    PE.close();
  }
  closePage(page);
}

// A sub panel the sidebar keeps folded shows one line of its card,
// with the two buttons over its corner; while it fills the window it
// shows what it holds whole, under its search row and without the
// button that folds; and it is folded again afterwards: the fold
// itself is never touched.  The Recommendations are the sub panel
// that folds: the Apps have no fold button.
function testFoldedSubPanelShowsWhatItHoldsOnlyWhileItFillsTheWindow() {
  const page = makePage();
  const {win} = page;
  recommend(page);
  const panel = el(page, 'meta-recommendations');
  const toggle = panel.querySelector('.meta-section-toggle');
  const searchRow = panel.querySelector('.meta-section-top');
  const card = panel.querySelector('.recommendation-row');
  /**
   * What the page displays of the section: the search row, the card,
   * the name of the card's kind, its arrow, its sentence, the button
   * that folds it and the button that fills the window.
   */
  const shows = () =>
    [
      searchRow,
      card,
      card.querySelector('.recommendation-kind'),
      card.querySelector('.recommendation-go'),
      card.querySelector('.sidebar-panel-name'),
      toggle,
      panel.querySelector('.kiss-expand-btn'),
    ].map(part => displayed(page, part));
  const whole = [false, true, true, true, true, true, true];
  const folded = [false, true, false, false, true, true, true];
  assert.deepStrictEqual(shows(), whole, 'precondition: the card is on show');
  click(win, toggle);
  assert.ok(panel.classList.contains('collapsed'));
  assert.deepStrictEqual(shows(), folded, 'folded: one line');
  click(win, buttonOf(panel));
  assertFills(page, panel, sectionName(panel));
  assert.ok(panel.classList.contains('collapsed'), 'the fold is kept');
  assert.strictEqual(toggle.getAttribute('aria-expanded'), 'false');
  assert.deepStrictEqual(
    shows(),
    [true, true, true, true, true, false, true],
    'what the folded sub panel holds is on show, whole',
  );
  click(win, buttonOf(panel));
  assertBack(page, 'the button of the folded sub panel');
  assert.ok(panel.classList.contains('collapsed'), 'folded again');
  assert.deepStrictEqual(shows(), folded, 'folded again');
  // Without a task there is no card to fold or to fill the window
  // with: the line that says so has neither button beside it.
  send(win, {type: 'recommendations', tasks: []});
  assert.ok(displayed(page, el(page, 'meta-recommendations-empty')));
  assert.ok(!displayed(page, toggle), 'no fold button without a card');
  assert.ok(!displayed(page, buttonOf(panel)), 'no expand button either');
  closePage(page);
}

// The right sidebar sizes its sections by a share it measures
// (--meta-body-share).  A section that fills the window is out of the
// stack and back in it afterwards: the share is measured again both
// times, so a measure of another time never outlives either.
function testSidebarMeasuresItsSectionsAgain() {
  const page = makePage({bodyHeight: 120});
  const {win} = page;
  recommend(page);
  const panel = el(page, 'meta-panel');
  const section = el(page, 'meta-recommendations');
  const share = () => panel.style.getPropertyValue('--meta-body-share');
  assert.strictEqual(share(), '120.00px');
  panel.style.setProperty('--meta-body-share', '99px');
  click(win, buttonOf(section));
  assert.strictEqual(share(), '120.00px', 'measured when the section expands');
  panel.style.setProperty('--meta-body-share', '99px');
  click(win, buttonOf(section));
  assert.strictEqual(share(), '120.00px', 'measured when the section is back');
  assertBack(page, 'the button of the section');
  closePage(page);
}

// An example command should be visible in the composer after insertion.
// The Recommendations whose list turns empty while they fill the
// window give the window back at a press of their example. If the
// chat fills the window beneath the drawer, that example closes only
// the drawer.
function testTextPutIntoTheMessageBoxGetsTheWindowBack() {
  const docked = makePage();
  recommend(docked);
  const panel = el(docked, 'meta-recommendations');
  click(docked.win, buttonOf(panel));
  send(docked.win, {type: 'recommendations', tasks: []});
  const example = panel.querySelector('.meta-example-cmd');
  assertFills(docked, panel, 'Recommendations');
  assert.ok(displayed(docked, example), 'the example fills the window');
  click(docked.win, example);
  assertBack(docked, 'the message box has the window');
  assert.strictEqual(el(docked, 'task-input').value, '/recommendations now');
  closePage(docked);

  const narrow = makePage({desktop: false});
  const app = el(narrow, 'app');
  const drawer = el(narrow, 'meta-panel');
  click(narrow.win, buttonOf(app));
  click(narrow.win, el(narrow, 'meta-drawer-btn'));
  assert.ok(drawer.classList.contains('open'));
  send(narrow.win, {type: 'recommendations', tasks: []});
  const command = drawer.querySelector(
    '#meta-recommendations-empty .meta-example-cmd',
  );
  assert.ok(command && displayed(narrow, command));
  click(narrow.win, command);
  assert.ok(!drawer.classList.contains('open'), 'the drawer closed');
  assertFills(narrow, app, 'chat');
  assert.strictEqual(el(narrow, 'task-input').value, '/recommendations now');
  closePage(narrow);
}

// A recommendation picked in the sub panel that fills the window
// opens a chat with its task in the message box, which gets the
// window.  The chat view holds the box: it keeps the window when the
// recommendation is picked in the drawer of a narrow page that lies
// over it, and only the drawer goes.
function testRecommendationPickedGetsTheWindowBack() {
  const TASK = 'Write the release notes';
  const docked = makePage();
  recommend(docked);
  const panel = el(docked, 'meta-recommendations');
  click(docked.win, buttonOf(panel));
  assertFills(docked, panel, sectionName(panel));
  click(docked.win, panel.querySelector('.recommendation-row'));
  assertBack(docked, 'the chat that opened has the window');
  assert.strictEqual(el(docked, 'task-input').value, TASK);
  closePage(docked);

  const narrow = makePage({desktop: false});
  recommend(narrow);
  const app = el(narrow, 'app');
  const drawer = el(narrow, 'meta-panel');
  click(narrow.win, buttonOf(app));
  click(narrow.win, el(narrow, 'meta-drawer-btn'));
  assert.ok(drawer.classList.contains('open'));
  click(narrow.win, drawer.querySelector('.recommendation-row'));
  assert.ok(!drawer.classList.contains('open'), 'the drawer closed');
  assertFills(narrow, app, 'chat');
  assert.strictEqual(el(narrow, 'task-input').value, TASK);
  closePage(narrow);
}

// The Chats drawer of a narrow page opens and closes over the chat
// view that fills the window, which keeps the window.
function testChatViewKeepsTheWindowUnderTheChatsDrawer() {
  const narrow = makePage({desktop: false});
  const app = el(narrow, 'app');
  const chats = el(narrow, 'sidebar');
  click(narrow.win, buttonOf(app));
  click(narrow.win, el(narrow, 'menu-btn'));
  assert.ok(chats.classList.contains('open'));
  click(narrow.win, el(narrow, 'menu-btn'));
  assert.ok(!chats.classList.contains('open'), 'the drawer closed');
  assertFills(narrow, app, 'chat');
  closePage(narrow);
}

// On a narrow page the right sidebar is a drawer, out of reach
// (inert) while it is closed.  A sub panel of the closed drawer fills
// the window all the same, in reach there, and the drawer is closed
// and out of reach as before afterwards.  The page that opens or
// closes the drawer under a panel that fills the window gets the
// window back first: the drawer is then as the page says, open and
// in reach or closed and out of it, with the panel in its place.
function testDrawerAndThePanelsInIt() {
  const page = makePage({desktop: false});
  const {win, PE} = page;
  recommend(page);
  const drawer = el(page, 'meta-panel');
  const panel = el(page, 'meta-recommendations');
  const toggle = el(page, 'meta-drawer-btn');
  const state = () => [
    drawer.classList.contains('open'),
    drawer.hasAttribute('inert'),
  ];
  assert.deepStrictEqual(state(), [false, true]);
  PE.expand(panel);
  assertFills(page, panel, sectionName(panel));
  assert.deepStrictEqual(state(), [false, false], 'in reach meanwhile');
  PE.close();
  assertBack(page, 'closed');
  assert.deepStrictEqual(state(), [false, true], 'closed as before');

  PE.expand(panel);
  click(win, toggle);
  assertBack(page, 'the drawer was opened under the panel');
  assert.deepStrictEqual(state(), [true, false]);

  click(win, buttonOf(panel));
  assertFills(page, panel, sectionName(panel));
  click(win, toggle);
  assertBack(page, 'the drawer was closed behind the panel');
  assert.deepStrictEqual(state(), [false, true]);
  click(win, toggle);
  assert.strictEqual(computedDisplay(page, panel), 'contents');
  assertBack(page, 'the drawer opened again');
  closePage(page);
}

// The docked right sidebar stands beside the chat and the file shown
// next to it, in reach whatever the content pane shows.  A sub panel
// of it fills the window and gives it back, the sidebar and the
// file's pane as they were.
function testSidebarBesideTheFileAndThePanelsInIt() {
  const page = makePage();
  const {doc, PE} = page;
  const sidebar = el(page, 'meta-panel');
  const panel = el(page, 'meta-recommendations');
  const state = () => [
    doc.body.classList.contains('content-pane-open'),
    sidebar.hasAttribute('inert'),
  ];
  recommend(page);
  openFile(page);
  assert.deepStrictEqual(state(), [true, false]);
  PE.expand(panel);
  assertFills(page, panel, sectionName(panel));
  assert.deepStrictEqual(state(), [true, false], 'in reach meanwhile');
  PE.close();
  assertBack(page, 'closed');
  assert.deepStrictEqual(state(), [true, false], 'beside the file as before');
  closePage(page);
}

/** Type `text` at the end of the message box, a character at a time. */
function type(page, text) {
  const box = el(page, 'task-input');
  for (const ch of text) {
    box.value += ch;
    box.setSelectionRange(box.value.length, box.value.length);
    box.dispatchEvent(new page.win.Event('input', {bubbles: true}));
  }
  return box;
}

/** The suggestion shown after the text of the message box ('' for none). */
function suggestion(page) {
  const ghost = el(page, 'ghost-overlay').querySelector('.ghost-text');
  return ghost ? ghost.textContent : '';
}

// What opens in the flow of the page fills the window as the panels
// that are always there do: the settings, the promptlets, the folder
// picker (here the one that saves the prompt), the sign-in panel and
// the tips.  The folder picker and the tips come with what opens
// them, and get their button then; the tips show theirs through the
// slot of their header.  When the page takes such a panel away while
// it fills the window, the window is given back.
/**
 * The sign-in panel, the folder picker and the tips open, as the
 * daemon and the user open them.  The picker and the tips come to the
 * page then: the page is followed, and each has its button a moment
 * later.  Returns the three.
 */
async function openLatePanels(page) {
  const {win, doc} = page;
  send(win, {
    type: 'signin',
    title: 'Sign in',
    providers: [{id: 'google', label: 'Google'}],
  });
  type(page, 'a prompt to save');
  click(win, el(page, 'input-save-btn'));
  send(win, {type: 'tipsData', tips: ['One.', 'Two.'], show: true});
  await settle();
  return [
    el(page, 'signin-modal'),
    el(page, 'folder-picker'),
    doc.querySelector('kiss-tips-panel'),
  ];
}

async function testPanelsInTheFlowOfThePageFillTheWindow() {
  const page = makePage();
  const {win, posted, PE} = page;
  click(win, el(page, 'settings-row'));
  click(win, el(page, 'tricks-btn'));
  let [signin, picker, tips] = await openLatePanels(page);
  assertButton(picker, 'folder picker');
  assertButton(tips, 'tips');
  assert.strictEqual(picker.parentElement.id, 'composer-panels');
  assert.strictEqual(tips.parentElement.id, 'chat-panels');
  // The button of the tips is their child, shown by the slot that
  // ends the header in their shadow tree, after the tips' own "x".
  const slot = tips.shadowRoot.querySelector('.tips-header').lastElementChild;
  assert.strictEqual(slot.localName, 'slot');
  assert.strictEqual(slot.previousElementSibling.className, 'tips-close');
  assert.deepStrictEqual(slot.assignedElements(), [buttonOf(tips)]);
  const panels = [
    [el(page, 'settings-panel'), 'settings'],
    [el(page, 'tricks-panel'), 'promptlets'],
    [picker, 'folder picker'],
    [signin, 'sign-in'],
    [tips, 'tips'],
  ];
  const open = panel => panel.isConnected && displayed(page, panel);
  const declined = () => posted.filter(m => m.type === 'signinCancel').length;
  // Each way back leaves the panel open, Escape too: while a panel
  // fills the window the key gives the window back, whatever it is in
  // the panel otherwise.
  for (const [panel, name] of panels) {
    assertFillsAndComesBack(page, panel, name);
    assert.ok(open(panel), name + ' stays open');
  }
  assert.strictEqual(declined(), 0, 'the sign-in was not answered');
  // Then the key is the panel's own again: it closes the two sheets
  // and the tips, is Cancel in the folder picker and "Not now" in the
  // sign-in panel.
  for (const [panel, name] of panels) {
    key(win, buttonOf(panel), 'Escape');
    assert.ok(!open(panel), name + ' closed');
  }
  assert.strictEqual(declined(), 1, '"Not now"');
  // The page takes each away while it fills the window: "Not now" of
  // the sign-in panel, Cancel of the folder picker, the "x" of the
  // tips.
  [signin, picker, tips] = await openLatePanels(page);
  const closers = [
    [signin, el(page, 'signin-modal-later')],
    [picker, picker.querySelector('.folder-picker-cancel')],
    [tips, tips.shadowRoot.querySelector('.tips-close')],
  ];
  for (const [panel, closer] of closers) {
    click(win, buttonOf(panel));
    assert.strictEqual(PE.expanded(), panel);
    click(win, closer);
    await settle();
    assertBack(page, describe(panel) + ' went');
    assert.ok(!open(panel), describe(panel) + ' is closed');
  }
  closePage(page);
}

// The folder picker that fills the window is opened again for another
// purpose, which moves it to another place of the page at once: the
// window is given back, and no old holder keeps the classes.
async function testFolderPickerMovedWhileItFillsTheWindow() {
  const page = makePage();
  const {win, doc, PE} = page;
  type(page, 'a prompt to save');
  const select = el(page, 'chat-workdir');
  select.selectedIndex = [...select.options].findIndex(
    o => o.id === 'chat-workdir-choose',
  );
  select.dispatchEvent(new win.Event('change', {bubbles: true}));
  await settle();
  const picker = el(page, 'folder-picker');
  const before = picker.parentElement;
  click(win, buttonOf(picker));
  assert.strictEqual(PE.expanded(), picker);
  click(win, el(page, 'input-save-btn'));
  await settle();
  assert.strictEqual(picker.parentElement.id, 'composer-panels');
  assert.notStrictEqual(picker.parentElement, before, 'the picker moved');
  assert.ok(displayed(page, picker), 'the picker is open again');
  assertBack(page, 'the moved picker gave the window back');
  assert.strictEqual(doc.querySelector('.kiss-expand-path'), null);
  closePage(page);
}

// Escape over a sheet (the settings, the promptlets) while a panel
// fills the window gives the window back first, as it does over a
// drawer: when the sheet itself fills the window, and when a panel
// does that the sheet is not in, which covers the sheet.  A sheet in
// the panel that fills the window, the chat view, closes as ever.
function testEscapeGivesTheWindowBackBeforeItClosesASheet() {
  const page = makePage();
  const {win, PE} = page;
  const settings = el(page, 'settings-panel');
  const open = () => settings.classList.contains('open');
  click(win, el(page, 'settings-row'));
  assert.ok(open());
  // The settings fill the window.
  click(win, buttonOf(settings));
  key(win, buttonOf(settings), 'Escape');
  assertBack(page, 'the settings gave the window back');
  assert.ok(open(), 'and stay open');
  // A sub panel of the right sidebar fills it, over the settings.
  recommend(page);
  const section = el(page, 'meta-recommendations');
  click(win, buttonOf(section));
  key(win, buttonOf(section), 'Escape');
  assertBack(page, 'the sub panel gave the window back');
  assert.ok(open(), 'the settings under it stay open');
  // The chat view fills it, the settings in it.
  const app = el(page, 'app');
  click(win, buttonOf(app));
  key(win, settings.querySelector('input'), 'Escape');
  assert.ok(!open(), 'the settings closed');
  assert.strictEqual(PE.expanded(), app, 'in the chat view, which stays');
  key(win, el(page, 'task-input'), 'Escape');
  assertBack(page, 'the chat view gave the window back');
  closePage(page);
}

// Escape closes one thing at a time, the topmost first.  What is open
// in the chat view that fills the window (the list over the message
// box, a suggestion in the box) goes before the view; a panel that
// fills the window from a drawer of a narrow page goes before that
// drawer, which the next Escape closes.
function testEscapeClosesOneThingAtATime() {
  const docked = makePage();
  const app = el(docked, 'app');
  const list = el(docked, 'autocomplete');
  const tabId = docked.win._testApi.getActiveTabId();
  click(docked.win, buttonOf(app));
  const box = type(docked, 'fix');
  send(docked.win, {
    type: 'completions',
    completions: [{type: 'task', text: 'fix the parser'}],
    query: 'fix',
    tabId,
  });
  assert.strictEqual(list.style.display, 'block', 'the list is open');
  key(docked.win, box, 'Escape');
  assert.notStrictEqual(list.style.display, 'block', 'the list went');
  assertFills(docked, app, 'chat');
  type(docked, ' it');
  send(docked.win, {type: 'ghost', suggestion: ' now', query: 'fix it', tabId});
  assert.strictEqual(suggestion(docked), ' now');
  key(docked.win, box, 'Escape');
  assert.strictEqual(suggestion(docked), '', 'the suggestion went');
  assertFills(docked, app, 'chat');
  key(docked.win, box, 'Escape');
  assertBack(docked, 'nothing was open in the chat view');
  closePage(docked);

  const narrow = makePage({desktop: false});
  recommend(narrow);
  const drawer = el(narrow, 'meta-panel');
  const panel = el(narrow, 'meta-recommendations');
  const button = buttonOf(panel);
  click(narrow.win, el(narrow, 'meta-drawer-btn'));
  click(narrow.win, button);
  assert.strictEqual(narrow.PE.expanded(), panel);
  key(narrow.win, button, 'Escape');
  assertBack(narrow, 'the panel gave the window back');
  assert.ok(drawer.classList.contains('open'), 'the drawer stays');
  key(narrow.win, button, 'Escape');
  assert.ok(!drawer.classList.contains('open'), 'the drawer closed');
  closePage(narrow);
}

// The content pane is on the page while a file, browser or terminal
// tab is: before that it has nothing to fill the window with.  Beside
// the chat it fills the window and comes back like every panel, a
// column of its own with its tabs in its row.  A file that opens
// meanwhile shows there (the pane keeps the window: it shows the
// file), and the pane gives the window back when its last tab
// closes.
async function testContentPaneFillsTheWindowBesideTheChat() {
  const page = makePage();
  const {win, PE} = page;
  const pane = el(page, 'content-pane');
  const list = el(page, 'content-tab-list');
  assert.strictEqual(computedDisplay(page, pane), 'none');
  PE.expand(pane);
  assertBack(page, 'no tab is open');
  openFile(page);
  assert.strictEqual(computedDisplay(page, pane), 'contents');
  assertFillsAndComesBack(page, pane, 'contents');
  click(win, buttonOf(pane));
  assert.strictEqual(computedDisplay(page, pane), 'flex');
  showFile(page, 'more.md');
  assertFills(page, pane, 'contents');
  assert.deepStrictEqual(tabNames(list), ['notes.md', 'more.md']);
  for (const close of list.querySelectorAll('.chat-tab-close'))
    click(win, close);
  await settle();
  assertBack(page, 'the last tab closed');
  assert.strictEqual(computedDisplay(page, pane), 'none');
  closePage(page);
}

// A file picked in the Explorer app gets the window from a panel that
// does not show it.  The drawer of a narrow page lies over the chat
// view that fills the window: the drawer closes, and the chat view
// gives the window back to the file that takes its place.
function testFilePickedInTheExplorerGetsTheWindowBack() {
  const page = makePage({desktop: false});
  const {win, posted} = page;
  const drawer = el(page, 'meta-panel');
  openChat(win);
  click(win, buttonOf(el(page, 'app')));
  click(win, el(page, 'meta-drawer-btn'));
  showApp(win, 'explorer');
  const {token} = posted.filter(m => m.type === 'listDir').pop();
  send(win, {
    type: 'dirListing',
    token,
    path: '/ws',
    root: '/ws',
    entries: [{name: 'last.md', path: '/ws/last.md', isDir: false}],
  });
  assertFills(page, el(page, 'app'), 'chat');
  click(win, page.doc.querySelector('.explorer-row.is-file'));
  assert.strictEqual(posted.filter(m => m.type === 'openFile').length, 1);
  assert.ok(!drawer.classList.contains('open'), 'the drawer closed');
  assertBack(page, 'the file has the window');
  closePage(page);
}

// On a narrow page a file stands in the chat's place and the strip
// lists the tabs: the pane's own row holds the button alone, without
// a height, first in the page's column (the button hangs over the end
// of the strip).  While the pane fills the window, over the strip,
// its row lists the tabs, which switch there; the row is empty again
// when the pane is back.  The row lists the files of every chat, and
// one that closes while it is on show hands over to the nearest of
// them, the file of another chat too (beside the pane the chat it
// was reached from would come back): the pane gives the window back
// when its last tab closes and the chat returns.
async function testContentPaneFillsTheWindowInTheChatsPlace() {
  const page = makePage({desktop: false});
  const {win, doc} = page;
  const pane = el(page, 'content-pane');
  const own = el(page, 'content-tab-list');
  const strip = el(page, 'tab-list');
  const BOTH = ['notes.md', 'more.md'];
  const picked = () =>
    own.querySelector('.chat-tab.active .chat-tab-label')?.textContent;
  openFile(page);
  win._testApi.createNewTab();
  showFile(page, 'more.md', win._testApi.getActiveTabId());
  assert.ok(doc.body.classList.contains('content-tab-open'));
  assert.deepStrictEqual([tabNames(strip), tabNames(own)], [BOTH, []]);
  assert.strictEqual(computedDisplay(page, own), 'none', 'no empty tab list');
  const row = win.getComputedStyle(el(page, 'content-tab-bar'));
  assert.deepStrictEqual(
    [row.display, row.order, row.height],
    ['flex', '-2', '0px'],
  );
  assertButton(pane, 'contents');
  click(win, buttonOf(pane));
  assertFills(page, pane, 'contents');
  assert.deepStrictEqual(tabNames(own), BOTH);
  assert.strictEqual(picked(), 'more.md');
  click(win, own.querySelectorAll('.chat-tab')[0]);
  assert.strictEqual(picked(), 'notes.md');
  assertFills(page, pane, 'contents');
  click(win, buttonOf(pane));
  assertBack(page, 'the button of the content pane');
  assert.deepStrictEqual([tabNames(strip), tabNames(own)], [BOTH, []]);
  click(win, buttonOf(pane));
  click(win, own.querySelectorAll('.chat-tab')[1]);
  click(win, own.querySelector('.chat-tab.active .chat-tab-close'));
  await settle();
  assert.strictEqual(picked(), 'notes.md', 'the file of the other chat');
  assertFills(page, pane, 'contents');
  click(win, own.querySelector('.chat-tab-close'));
  await settle();
  assertBack(page, 'the last tab closed');
  assert.ok(!doc.body.classList.contains('content-tab-open'), 'the chat');
  closePage(page);
}

// The chat view that fills the window keeps the row of its tabs: the
// chat and its sub-agents, which switch there.  Beside the chat of
// the desktop page the content pane goes meanwhile.
function testChatThatFillsTheWindowKeepsTheTabsOfItsSubAgents() {
  for (const desktop of [true, false]) {
    const page = makePage({desktop});
    const {win} = page;
    const app = el(page, 'app');
    const strip = el(page, 'tab-bar');
    const root = win._testApi.getActiveTabId();
    if (desktop) openFile(page);
    const chat = desktop ? 'a1' : root;
    for (const n of [1, 2])
      send(win, {
        type: 'openSubagentTab',
        tab_id: chat + '-sub' + n,
        parent_tab_id: chat,
        description: 'child ' + n,
        task_id: 'task-' + n,
        isSubagentTab: true,
      });
    assert.ok(displayed(page, strip), 'precondition: the strip is on show');
    click(win, buttonOf(app));
    assertFills(page, app, 'chat');
    assert.ok(displayed(page, strip), 'the tabs of the sub-agents stay');
    assert.deepStrictEqual(tabNames(strip).slice(1), ['child 1', 'child 2']);
    click(win, strip.querySelectorAll('.chat-tab')[1]);
    assert.strictEqual(win._testApi.getActiveTabId(), chat + '-sub1');
    assertFills(page, app, 'chat');
    if (desktop)
      assert.ok(!displayed(page, el(page, 'content-tab-area')), 'no file');
    closePage(page);
  }
}

// Escape closes one thing at a time in the content pane that fills
// the window too: the menu of a tab goes before the pane, and the key
// that gives up an address typed into the browser's box is the box's.
function testEscapeInTheContentPaneClosesOneThingAtATime() {
  const page = makePage({
    extraScripts: ['contentContextMenu.js', 'browserTab.js'],
  });
  const {win, doc} = page;
  const pane = el(page, 'content-pane');
  const menu = () => el(page, 'tab-context-menu').classList.contains('open');
  openFile(page);
  click(win, buttonOf(pane));
  const tab = el(page, 'content-tab-list').querySelector('.chat-tab');
  tab.dispatchEvent(
    new win.MouseEvent('contextmenu', {bubbles: true, cancelable: true}),
  );
  assert.ok(menu(), 'precondition: the menu of the tab is open');
  key(win, doc.activeElement, 'Escape');
  assert.ok(!menu(), 'the menu went');
  assertFills(page, pane, 'contents');
  send(win, {
    type: 'openBrowserTab',
    tab_id: 'browser__1',
    url: 'https://local.test/',
    title: 'Local',
    focus: true,
  });
  const box = doc.querySelector('.browser-url');
  box.value = 'https://typed.test/';
  key(win, box, 'Escape');
  assert.strictEqual(box.value, 'https://local.test/', 'the address is back');
  assertFills(page, pane, 'contents');
  key(win, buttonOf(pane), 'Escape');
  assertBack(page, 'nothing was open in the content pane');
  closePage(page);
}

async function runTests() {
  const tests = [
    testEveryPanelOfThePageHasItsButton,
    testEachPanelFillsTheWindowAndComesBack,
    testFoldedSubPanelShowsWhatItHoldsOnlyWhileItFillsTheWindow,
    testPanelsInTheFlowOfThePageFillTheWindow,
    testFolderPickerMovedWhileItFillsTheWindow,
    testEscapeGivesTheWindowBackBeforeItClosesASheet,
    testSidebarMeasuresItsSectionsAgain,
    testTextPutIntoTheMessageBoxGetsTheWindowBack,
    testRecommendationPickedGetsTheWindowBack,
    testChatViewKeepsTheWindowUnderTheChatsDrawer,
    testDrawerAndThePanelsInIt,
    testSidebarBesideTheFileAndThePanelsInIt,
    testEscapeClosesOneThingAtATime,
    testContentPaneFillsTheWindowBesideTheChat,
    testFilePickedInTheExplorerGetsTheWindowBack,
    testContentPaneFillsTheWindowInTheChatsPlace,
    testChatThatFillsTheWindowKeepsTheTabsOfItsSubAgents,
    testEscapeInTheContentPaneClosesOneThingAtATime,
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
