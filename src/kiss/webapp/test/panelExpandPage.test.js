// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// E2E tests for the panels that fill the window (media/panelExpand.js)
// on the real page: chat.html with main.js and panelExpand.js, as the
// browser loads them.  What the file does on a small page of its own
// is in test/panelExpand.test.js; this suite shows where the app's
// panels keep the button, that each of them fills the window and
// comes back, and what main.js does about a panel that fills the
// window: the right sidebar measures its sections again, a text put
// into the message box, a chat and a tab opened from a panel get the
// window back, the Chats drawer gives back its own only, and a
// sidebar that is closed or slid off the window is in reach while a
// sub panel of it fills the window.  The page and what is true of a
// panel on it are in test/panelExpandPage_helpers.js, for the suites
// that show more panels on this page.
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
const {send, settle, click} = require('./simplify2_harness');
const {key} = require('./ui_antipattern_harness');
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
const SECTIONS = [
  'meta-section-info',
  'meta-users',
  'meta-explorer',
  'meta-skills',
  'meta-apps',
  'meta-recommendations',
];

/** Show the Recommendations sub panel, which is hidden while it has no task. */
function recommend(page) {
  send(page.win, {
    type: 'recommendations',
    generatedAt: Date.now(),
    tasks: ['Write the release notes'],
  });
}

/** Open a chat tab on /ws and a file of it beside the chat. */
function openFile(page) {
  send(page.win, {
    type: 'tabs_state',
    tabs: [{tabId: 'a1', chatId: 'chat-1', title: 'a1', workDir: '/ws'}],
  });
  send(page.win, {
    type: 'task_events',
    tabId: 'a1',
    task: 'the task',
    events: [],
  });
  send(page.win, {
    type: 'fileContent',
    tabId: 'a1',
    path: '/ws/notes.md',
    name: 'notes.md',
    content: '# Notes',
    version: 'v1',
  });
}

// At load every sub panel of the right sidebar has its button last in
// its header, named in the words of that header; the Chats panel has
// it last in the row of its refresh button, and the chat view, which
// has no header row, over its corner.  No other button is on the page.
function testEveryPanelOfThePageHasItsButton() {
  const page = makePage();
  const all = sections(page);
  const ids = all.map(section => section.id);
  for (const id of SECTIONS) assert.ok(ids.includes(id), id);
  for (const section of all) {
    assertButton(section, sectionName(section));
    assert.strictEqual(section.querySelectorAll('.kiss-expand-btn').length, 1);
  }
  assert.strictEqual(sectionName(el(page, 'meta-section-info')), 'Task Info');
  assert.strictEqual(
    sectionName(el(page, 'meta-apps')),
    'Connectors \u00b7 Schedule \u00b7 Spend',
  );
  assertButton(el(page, 'sidebar'), 'chats');
  assertButton(el(page, 'app'), 'chat');
  // What opens in the flow of the page and is in the page from the
  // start: the settings, the promptlets and the sign-in panel.
  assertButton(el(page, 'settings-panel'), 'settings');
  assertButton(el(page, 'tricks-panel'), 'promptlets');
  assertButton(el(page, 'signin-modal'), 'sign-in');
  assert.strictEqual(
    page.doc.querySelectorAll('.kiss-expand-btn').length,
    all.length + 5,
  );
  assertBack(page, 'nothing fills the window at load');
  closePage(page);
}

// A press makes each panel fill the window; the same button, Escape
// and PanelExpand.close() bring it back.  One panel fills the window
// at a time: the button of another takes the window over.
function testEachPanelFillsTheWindowAndComesBack() {
  const page = makePage();
  const {win, doc} = page;
  recommend(page);
  const panels = sections(page).map(section => [section, sectionName(section)]);
  panels.push([el(page, 'sidebar'), 'chats'], [el(page, 'app'), 'chat']);
  for (const [panel, name] of panels)
    assertFillsAndComesBack(page, panel, name);
  // A sub panel of the right sidebar is held by the sidebar and by
  // #app: neither may hold it back or cut it.
  click(win, buttonOf(el(page, 'meta-users')));
  assert.deepStrictEqual(
    Array.from(doc.querySelectorAll('.kiss-expand-path'), describe),
    ['#app', '#meta-panel'],
  );
  // The Chats panel takes the window over.
  click(win, buttonOf(el(page, 'sidebar')));
  assertFills(page, el(page, 'sidebar'), 'chats');
  assert.strictEqual(
    buttonOf(el(page, 'meta-users')).getAttribute('aria-expanded'),
    'false',
  );
  closePage(page);
}

// A tabbed sub panel has one button, which fills the window with the
// pane on show: the tabs switch there as they do in the sidebar, the
// button stays last in the header, and the pane picked is the one on
// show when the panel is back.
function testTabsSwitchWhileASubPanelFillsTheWindow() {
  const page = makePage();
  const {win} = page;
  const apps = el(page, 'meta-apps');
  const name = sectionName(apps);
  const shown = () =>
    Array.from(apps.querySelectorAll('.meta-pane'))
      .filter(pane => computedDisplay(page, pane) !== 'none')
      .map(pane => pane.id);
  click(win, buttonOf(apps));
  assert.deepStrictEqual(shown(), ['meta-apps-pane']);
  for (const tab of ['schedule', 'spend']) {
    click(win, el(page, 'meta-' + tab + '-tab'));
    assert.deepStrictEqual(shown(), ['meta-' + tab + '-pane']);
    assert.strictEqual(
      el(page, 'meta-' + tab + '-tab').getAttribute('aria-selected'),
      'true',
    );
    // The header shows the refresh button of the pane picked, before
    // the expand button.
    assert.ok(!el(page, 'meta-' + tab + '-refresh').hidden);
    assert.ok(el(page, 'meta-apps-refresh').hidden);
    assertFills(page, apps, name);
    assert.strictEqual(rowOf(apps).lastElementChild, buttonOf(apps));
  }
  click(win, buttonOf(apps));
  assertBack(page, 'the button of the tabbed sub panel');
  assert.deepStrictEqual(shown(), ['meta-spend-pane']);
  closePage(page);
}

// A pane of a tabbed sub panel is something to expand too: its sub
// panel fills the window with that pane on show, whichever pane was
// on show before, and the tab of the pane is the one picked.
function testPaneOfATabbedSubPanelFillsTheWindowInIt() {
  const page = makePage();
  const {PE} = page;
  const explorer = el(page, 'meta-explorer');
  const name = sectionName(explorer);
  const picked = () =>
    Array.from(explorer.querySelectorAll('.meta-tab'))
      .filter(tab => tab.getAttribute('aria-selected') === 'true')
      .map(tab => tab.id);
  assert.deepStrictEqual(picked(), ['meta-explorer-tab']);
  PE.expand(el(page, 'meta-scm-pane'));
  assertFills(page, explorer, name);
  assert.deepStrictEqual(picked(), ['meta-scm-tab']);
  assert.ok(!el(page, 'meta-scm-pane').hidden);
  assert.ok(el(page, 'meta-explorer-pane').hidden);
  // The other pane, in the sub panel that fills the window already.
  PE.expand(el(page, 'meta-explorer-pane'));
  assertFills(page, explorer, name);
  assert.deepStrictEqual(picked(), ['meta-explorer-tab']);
  // The pane on show: nothing is pressed.
  PE.close();
  PE.expand(el(page, 'meta-explorer-pane'));
  assertFills(page, explorer, name);
  assert.deepStrictEqual(picked(), ['meta-explorer-tab']);
  closePage(page);
}

// A sub panel the sidebar keeps folded shows what it holds while it
// fills the window, and is folded again afterwards: the fold itself
// is never touched.
function testFoldedSubPanelShowsWhatItHoldsOnlyWhileItFillsTheWindow() {
  const page = makePage();
  const {win} = page;
  const apps = el(page, 'meta-apps');
  const toggle = apps.querySelector('.meta-section-toggle');
  const body = el(page, 'meta-apps-list');
  // The bodies of the two tabs that are not picked.
  const others = [el(page, 'meta-schedule-body'), el(page, 'meta-spend-body')];
  const othersShown = () => others.filter(other => displayed(page, other));
  assert.ok(displayed(page, body));
  click(win, toggle);
  assert.ok(apps.classList.contains('collapsed'));
  assert.ok(!displayed(page, body), 'folded');
  assert.ok(!displayed(page, el(page, 'meta-apps-tabs')), 'folded: no tabs');
  click(win, buttonOf(apps));
  assertFills(page, apps, sectionName(apps));
  assert.ok(apps.classList.contains('collapsed'), 'the fold is kept');
  assert.strictEqual(toggle.getAttribute('aria-expanded'), 'false');
  assert.ok(
    displayed(page, body),
    'what the folded sub panel holds is on show',
  );
  assert.ok(displayed(page, el(page, 'meta-apps-tabs')), 'and its tabs');
  assert.deepStrictEqual(othersShown(), [], 'the picked tab only');
  click(win, buttonOf(apps));
  assertBack(page, 'the button of the folded sub panel');
  assert.ok(apps.classList.contains('collapsed'), 'folded again');
  assert.ok(!displayed(page, body), 'folded again');
  closePage(page);
}

// The right sidebar sizes its sections by a share it measures
// (--meta-body-share).  A section that fills the window is out of the
// stack and back in it afterwards: the share is measured again both
// times, so a measure of another time never outlives either.
function testSidebarMeasuresItsSectionsAgain() {
  const page = makePage({bodyHeight: 120});
  const {win} = page;
  const panel = el(page, 'meta-panel');
  const users = el(page, 'meta-users');
  const share = () => panel.style.getPropertyValue('--meta-body-share');
  assert.strictEqual(share(), '120.00px');
  panel.style.setProperty('--meta-body-share', '99px');
  click(win, buttonOf(users));
  assert.strictEqual(share(), '120.00px', 'measured when the section expands');
  panel.style.setProperty('--meta-body-share', '99px');
  click(win, buttonOf(users));
  assert.strictEqual(share(), '120.00px', 'measured when the section is back');
  assertBack(page, 'the button of the section');
  closePage(page);
}

// A text a panel puts into the message box (the example of the
// Schedule pane) is to be seen where it went: a sub panel that fills
// the window over the box gives the window back.  The chat view holds
// the box: it keeps the window when the example is tapped in the
// drawer of a narrow page that lies over it, and only the drawer goes.
function testTextPutIntoTheMessageBoxGetsTheWindowBack() {
  const docked = makePage();
  const box = el(docked, 'task-input');
  const EXAMPLE = '#meta-schedule-pane .meta-example-cmd';
  const example = docked.doc.querySelector(EXAMPLE);
  click(docked.win, buttonOf(el(docked, 'meta-apps')));
  click(docked.win, el(docked, 'meta-schedule-tab'));
  click(docked.win, example);
  assertBack(docked, 'the message box has the window');
  assert.strictEqual(box.value, example.dataset.insertId);
  closePage(docked);

  const narrow = makePage({desktop: false});
  const app = el(narrow, 'app');
  const drawer = el(narrow, 'meta-panel');
  click(narrow.win, buttonOf(app));
  click(narrow.win, el(narrow, 'meta-drawer-btn'));
  assert.ok(drawer.classList.contains('open'));
  click(narrow.win, el(narrow, 'meta-schedule-tab'));
  click(narrow.win, narrow.doc.querySelector(EXAMPLE));
  assert.ok(!drawer.classList.contains('open'), 'the drawer closed');
  assertFills(narrow, app, 'chat');
  assert.strictEqual(el(narrow, 'task-input').value, example.dataset.insertId);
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

// What is picked in the Chats panel while it fills the window gets
// the window: the Projects row opens the Projects page.  Closing the
// Chats drawer of a narrow page gives back the window of that drawer
// only: the chat view under it keeps the window.
function testChatsPanelGivesBackItsOwnWindowOnly() {
  const docked = makePage();
  const sidebar = el(docked, 'sidebar');
  click(docked.win, buttonOf(sidebar));
  assertFills(docked, sidebar, 'chats');
  click(docked.win, el(docked, 'projects-row'));
  assertBack(docked, 'the Projects page has the window');
  const titles = docked.win._testApi.openTabs().map(tab => tab.title);
  assert.ok(titles.includes('Projects'), 'the Projects page is open');
  closePage(docked);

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
  const drawer = el(page, 'meta-panel');
  const users = el(page, 'meta-users');
  const toggle = el(page, 'meta-drawer-btn');
  const state = () => [
    drawer.classList.contains('open'),
    drawer.hasAttribute('inert'),
  ];
  assert.deepStrictEqual(state(), [false, true]);
  PE.expand(users);
  assertFills(page, users, sectionName(users));
  assert.deepStrictEqual(state(), [false, false], 'in reach meanwhile');
  PE.close();
  assertBack(page, 'closed');
  assert.deepStrictEqual(state(), [false, true], 'closed as before');

  PE.expand(users);
  click(win, toggle);
  assertBack(page, 'the drawer was opened under the panel');
  assert.deepStrictEqual(state(), [true, false]);

  click(win, buttonOf(users));
  assertFills(page, users, sectionName(users));
  click(win, toggle);
  assertBack(page, 'the drawer was closed behind the panel');
  assert.deepStrictEqual(state(), [false, true]);
  click(win, toggle);
  assert.strictEqual(computedDisplay(page, users), 'contents');
  assertBack(page, 'the drawer opened again');
  closePage(page);
}

// The docked right sidebar is slid off the window, out of reach,
// while a file is shown beside the chat.  A sub panel of it fills the
// window all the same, and the sidebar is slid off as before
// afterwards; the tab that brings the sidebar back gets the window
// back first, and the sidebar is in reach.
function testSidebarSlidOffTheFileAndThePanelsInIt() {
  const page = makePage();
  const {win, doc, PE} = page;
  const sidebar = el(page, 'meta-panel');
  const users = el(page, 'meta-users');
  const state = () => [
    doc.body.classList.contains('meta-hidden'),
    sidebar.hasAttribute('inert'),
  ];
  openFile(page);
  assert.deepStrictEqual(state(), [true, true]);
  PE.expand(users);
  assertFills(page, users, sectionName(users));
  assert.deepStrictEqual(state(), [true, false], 'in reach meanwhile');
  PE.close();
  assertBack(page, 'closed');
  assert.deepStrictEqual(state(), [true, true], 'slid off as before');

  PE.expand(users);
  click(win, el(page, 'meta-drawer'));
  assertBack(page, 'the sidebar was brought back under the panel');
  assert.deepStrictEqual(state(), [false, false]);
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
  click(win, el(page, 'settings-btn'));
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
  click(win, el(page, 'settings-btn'));
  assert.ok(open());
  // The settings fill the window.
  click(win, buttonOf(settings));
  key(win, buttonOf(settings), 'Escape');
  assertBack(page, 'the settings gave the window back');
  assert.ok(open(), 'and stay open');
  // A sub panel of the right sidebar fills it, over the settings.
  const users = el(page, 'meta-users');
  click(win, buttonOf(users));
  key(win, buttonOf(users), 'Escape');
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
  const DRAWERS = [
    ['meta-panel', 'meta-drawer-btn', el(narrow, 'meta-users')],
    ['sidebar', 'menu-btn', el(narrow, 'sidebar')],
  ];
  for (const [id, toggle, panel] of DRAWERS) {
    const drawer = el(narrow, id);
    const button = buttonOf(panel);
    click(narrow.win, el(narrow, toggle));
    click(narrow.win, button);
    assert.strictEqual(narrow.PE.expanded(), panel, id);
    key(narrow.win, button, 'Escape');
    assertBack(narrow, id + ': the panel gave the window back');
    assert.ok(drawer.classList.contains('open'), id + ': the drawer stays');
    key(narrow.win, button, 'Escape');
    assert.ok(!drawer.classList.contains('open'), id + ': the drawer closed');
  }
  closePage(narrow);
}

async function runTests() {
  const tests = [
    testEveryPanelOfThePageHasItsButton,
    testEachPanelFillsTheWindowAndComesBack,
    testTabsSwitchWhileASubPanelFillsTheWindow,
    testPaneOfATabbedSubPanelFillsTheWindowInIt,
    testFoldedSubPanelShowsWhatItHoldsOnlyWhileItFillsTheWindow,
    testPanelsInTheFlowOfThePageFillTheWindow,
    testEscapeGivesTheWindowBackBeforeItClosesASheet,
    testSidebarMeasuresItsSectionsAgain,
    testTextPutIntoTheMessageBoxGetsTheWindowBack,
    testRecommendationPickedGetsTheWindowBack,
    testChatsPanelGivesBackItsOwnWindowOnly,
    testDrawerAndThePanelsInIt,
    testSidebarSlidOffTheFileAndThePanelsInIt,
    testEscapeClosesOneThingAtATime,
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
