// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// End-to-end (JSDOM) tests for keyboard and screen-reader access to
// the tab strip: the add-tab, theme, and settings controls, the tabs
// on the group strip (#tab-list: the chat on screen and its sub-agent
// tabs -- there is no row of chat tabs, the Chats panel lists those),
// and each content tab's close control must be reachable from the keyboard,
// expose an accessible role and name, and activate on Enter/Space
// exactly like a click -- exactly once, with the default Space scroll
// suppressed.  The tabs implement the WAI-ARIA tabs pattern with a
// roving tabindex: only the active tab is a Tab stop,
// ArrowLeft/ArrowRight/Home/End move focus between tabs, and each tab
// points at the shared chat surface via aria-controls.  Without this,
// keyboard-only and screen-reader users cannot switch tabs, close
// tabs, open settings, or create a new chat in the remote web app, and
// UI automation via the accessibility tree cannot reach them.

'use strict';

/* global require, console, process */

const assert = require('assert');
const harness = require('./simplify2_harness');
const {send, snapshotEntry} = harness;
const {tabEl} = require('./subagent_tab_helpers');
const ui = require('./ui_antipattern_harness');
const {makeRunner} = ui;

const openWindows = [];

// The web server injects class="remote-chat" into the body before any
// script runs (BODY_CLASS_ATTR in web_server.py): the served page.
function makePage() {
  const page = harness.makePage({bodyClass: 'remote-chat'});
  openWindows.push(page.win);
  return page;
}

// The ids on the group strip, in order: the chat on screen and its
// sub-agent tabs.
function tabBarIds(win) {
  return Array.from(win.document.querySelectorAll('#tab-list .chat-tab'))
    .filter(el => !!el.dataset.tabId)
    .map(el => el.dataset.tabId);
}

// Every open chat tab (the Chats panel's subject), in tab order.
function openChatIds(win) {
  return Array.from(win._testApi.openTabs())
    .filter(t => !t.isSubagentTab && !t.isContentTab)
    .map(t => t.id);
}

function activeTabId(win) {
  // The strip's active entry is the tab on screen.
  const el = win.document.querySelector('#tab-list .chat-tab.active');
  return el ? el.dataset.tabId : null;
}

// A chat "parent" on screen with one sub-agent tab per *subIds* entry,
// which is what fills the group strip with several keyboard-reachable
// tabs.  The chat comes from the registry and its sub-agents from the
// daemon's replay announcements; none of them is activated.
function openGroup(win, subIds) {
  send(win, {
    type: 'tabs_state',
    tabs: [snapshotEntry('parent', 'parent chat', 'chat-A')],
  });
  win._testApi.switchToTab('parent');
  subIds.forEach((id, i) => {
    send(win, {
      type: 'openSubagentTab',
      tab_id: id,
      parent_tab_id: 'parent',
      description: `sub-agent ${id}`,
      task_id: `task-${id}`,
      taskIndex: i,
      isSubagentTab: true,
    });
  });
  assert.strictEqual(activeTabId(win), 'parent', 'the chat stays on screen');
  assert.deepStrictEqual(
    tabBarIds(win),
    ['parent'].concat(subIds),
    'the strip lists the chat and its sub-agents in order',
  );
}

// Focus the control first (a real keyboard user can only send keys to
// the focused element), then dispatch a cancelable keydown.  Returns
// the event so callers can assert defaultPrevented -- Space must be
// preventDefault-ed or the page scrolls on activation.
function pressKey(win, el, key) {
  el.focus();
  assert.strictEqual(
    win.document.activeElement,
    el,
    `control must accept focus before receiving "${key}" ` +
      `(tag=${el.tagName} tabindex=${el.getAttribute('tabindex')})`,
  );
  const ev = new win.KeyboardEvent('keydown', {
    key: key,
    bubbles: true,
    cancelable: true,
  });
  el.dispatchEvent(ev);
  return ev;
}

// A control is keyboard-reachable iff it is a native button or carries
// tabindex >= 0; it is screen-reader-usable iff it also exposes a role
// and an accessible name (aria-label, or text content for tabs).
function assertFocusable(el, what) {
  const nativeButton = el.tagName === 'BUTTON';
  assert.ok(
    nativeButton || el.tabIndex >= 0,
    `${what} must be keyboard-focusable (native <button> or tabindex>=0), ` +
      `got tag=${el.tagName} tabindex=${el.getAttribute('tabindex')}`,
  );
  const role = nativeButton ? 'button' : el.getAttribute('role');
  assert.ok(role, `${what} must expose an accessible role`);
  return role;
}

// The tabs on the group strip, the row the keyboard tests drive.
function tabEls(win) {
  return Array.from(win.document.querySelectorAll('#tab-list [role="tab"]'));
}

function testAddTabControlIsAccessibleButton() {
  // The "+" (new chat) control now lives in the input footer.  It must
  // be a NATIVE <button> (native buttons activate on Enter/Space in a
  // real browser -- JSDOM does not synthesize that click, so keyboard
  // activation is guaranteed by the element type rather than emulated
  // here) named "New chat", and a click must create exactly one tab.
  const {win} = makePage();
  const addBtn = win.document.getElementById('new-chat-btn');
  assert.ok(addBtn, 'new-chat control missing from the input footer');

  assert.strictEqual(
    addBtn.tagName,
    'BUTTON',
    'the new-chat control must be a native <button> so Enter/Space ' +
      'activate it without bespoke keydown handlers',
  );
  assert.strictEqual(
    addBtn.getAttribute('aria-label'),
    'New chat',
    'new-chat control must be named "New chat" for screen readers',
  );

  // "+" on a chat that is still new only focuses the composer; the
  // daemon's task-text echo makes the boot chat "used" first.  "+" then
  // opens one fresh chat and retires the idle one it leaves (no
  // task, no question, no draft), so the count does not grow: the set
  // of open chats gains exactly one id.
  const left = win._testApi.getActiveTabId();
  const before = openChatIds(win);
  send(win, {type: 'setTaskText', text: 'first task'});
  addBtn.click();
  const after = openChatIds(win);
  const added = after.filter(id => before.indexOf(id) === -1);
  assert.strictEqual(
    added.length,
    1,
    'a click on + must create exactly one tab (no double-fire)',
  );
  assert.strictEqual(
    win._testApi.getActiveTabId(),
    added[0],
    'the new chat is the one on screen',
  );
  assert.ok(after.indexOf(left) === -1, 'the idle chat left behind is retired');
}

function testSettingsControlIsAccessibleButton() {
  // The Settings control is a row over the Chats list.  It must be a
  // real accessible NATIVE <button> (so Enter/Space activate it in a
  // real browser without bespoke keydown handlers) named "Settings",
  // and a click must open the settings panel exactly once.
  // The composer's "..." button stays an accessible menu button; a
  // click on Settings, outside its menu, closes the open menu.
  const {win, posted} = makePage();
  const panel = win.document.getElementById('settings-panel');
  assert.ok(panel, 'settings panel missing from chat.html');
  const getConfigCount = () =>
    posted.filter(m => m && m.type === 'getConfig').length;

  const moreBtn = win.document.getElementById('more-btn');
  assert.ok(moreBtn, 'the "..." button missing from the input footer');
  assert.strictEqual(
    moreBtn.tagName,
    'BUTTON',
    'the "..." control must be a native <button>',
  );
  assert.strictEqual(
    moreBtn.getAttribute('aria-haspopup'),
    'true',
    'the "..." control must announce its popup menu',
  );

  const moreMenu = win.document.getElementById('more-menu');
  assert.ok(moreMenu, 'the "..." menu missing');
  moreBtn.click();
  assert.ok(
    moreMenu.classList.contains('open'),
    'clicking "..." must open the overflow menu',
  );
  assert.strictEqual(
    moreBtn.getAttribute('aria-expanded'),
    'true',
    'the "..." control must report the open menu via aria-expanded',
  );

  const settingsBtn = win.document.getElementById('settings-row');
  assert.ok(settingsBtn, 'settings control missing');
  assert.ok(
    win.document.getElementById('sidebar').contains(settingsBtn),
    'the settings control must live in the Chats sidebar',
  );
  assert.strictEqual(
    settingsBtn.tagName,
    'BUTTON',
    'the settings control must be a native <button> so Enter/Space ' +
      'activate it without bespoke keydown handlers',
  );
  assert.strictEqual(
    settingsBtn.getAttribute('aria-label') || settingsBtn.textContent.trim(),
    'Settings',
    'settings control must be named "Settings"',
  );

  // Click: opens the panel, requests the config exactly once
  // (openSettingsPanel calls api.getConfig(), so the posted getConfig
  // count is the activation count) and closes the overflow menu.
  const base = getConfigCount();
  settingsBtn.click();
  assert.ok(
    panel.classList.contains('open'),
    'a click on the settings control must open the settings panel',
  );
  assert.strictEqual(
    getConfigCount(),
    base + 1,
    'a click must activate the settings handler exactly once',
  );
  assert.ok(
    !moreMenu.classList.contains('open'),
    'a click outside the "..." menu must close it',
  );
}

function testChatTabIsKeyboardActivatable() {
  // Each tab on the strip must expose its title as accessible name and
  // switch on Enter/Space exactly like a click.  Under the
  // roving-tabindex pattern only the ACTIVE tab is a Tab stop; other
  // tabs are reached with the arrow keys (covered separately below),
  // so activation is exercised from the roving focus position.
  const {win} = makePage();
  openGroup(win, ['sub-1']);

  const parent = tabEl(win, 'parent');
  const sub = tabEl(win, 'sub-1');
  assert.ok(parent && sub, 'both tabs must render');

  assert.strictEqual(parent.getAttribute('role'), 'tab');
  const name =
    parent.getAttribute('aria-label') ||
    (parent.querySelector('.chat-tab-label') || parent).textContent;
  assert.ok(
    name && name.indexOf('parent chat') !== -1,
    `a chat tab must expose its title as accessible name, got "${name}"`,
  );

  // Click baseline: activates the tab.
  sub.click();
  assert.strictEqual(
    activeTabId(win),
    'sub-1',
    'click must activate (baseline)',
  );

  // Arrow to the other tab, then Enter activates like the click did.
  let active = win.document.querySelector('#tab-list .chat-tab.active');
  pressKey(win, active, 'ArrowLeft');
  const focused = win.document.activeElement;
  assert.strictEqual(
    focused.dataset.tabId,
    'parent',
    'ArrowLeft must move focus to the previous tab',
  );
  pressKey(win, focused, 'Enter');
  assert.strictEqual(
    activeTabId(win),
    'parent',
    'Enter on a focused tab must activate it like a click',
  );

  // Space activates too, and must suppress the default page scroll.
  active = win.document.querySelector('#tab-list .chat-tab.active');
  pressKey(win, active, 'ArrowRight');
  const spaceEv = pressKey(win, win.document.activeElement, ' ');
  assert.strictEqual(
    activeTabId(win),
    'sub-1',
    'Space on a focused tab must activate it like a click',
  );
  assert.ok(
    spaceEv.defaultPrevented,
    'Space on a tab must preventDefault (or the page scrolls)',
  );
}

async function testRovingTabindexFollowsActiveTab() {
  // FINDING 2a: the tablist must use a roving tabindex -- exactly the
  // active tab is a Tab stop (tabindex=0), every other tab has
  // tabindex=-1, and the stop follows activation.  The close controls
  // of content tabs keep tabindex=0 so they stay directly Tab-reachable.
  const {win} = makePage();
  openGroup(win, ['sub-1', 'sub-2']);

  const stops = () =>
    tabEls(win).map(el => `${el.dataset.tabId}:${el.getAttribute('tabindex')}`);
  assert.deepStrictEqual(
    stops(),
    ['parent:0', 'sub-1:-1', 'sub-2:-1'],
    'only the active tab may be a Tab stop (roving tabindex)',
  );

  tabEl(win, 'sub-2').click();
  assert.deepStrictEqual(
    stops(),
    ['parent:-1', 'sub-1:-1', 'sub-2:0'],
    'the Tab stop must follow the active tab',
  );

  const files = await openFiles(true, ['one.txt', 'two.txt', 'three.txt']);
  const closers = files.win.document.querySelectorAll(
    '#tab-list .chat-tab-close',
  );
  assert.strictEqual(closers.length, 3, 'every file strip entry has a close');
  for (const closeEl of closers) {
    assert.strictEqual(
      closeEl.getAttribute('tabindex'),
      '0',
      'close controls must stay directly Tab-reachable (tabindex=0)',
    );
  }
}

function testArrowKeysMoveFocusBetweenTabs() {
  // FINDING 2b: ArrowLeft/ArrowRight move focus between tabs (with
  // wrap-around), Home/End jump to the first/last tab, the moves are
  // preventDefault-ed (no page scroll), and focus movement alone does
  // NOT activate (manual-activation tabs pattern).
  const {win} = makePage();
  openGroup(win, ['sub-1', 'sub-2']);
  tabEl(win, 'sub-1').click();

  const focusedTab = () => {
    const el = win.document.activeElement;
    return el && el.dataset ? el.dataset.tabId || null : null;
  };

  const el = tabEl(win, 'sub-1');
  let ev = pressKey(win, el, 'ArrowRight');
  assert.strictEqual(
    focusedTab(),
    'sub-2',
    'ArrowRight must focus the next tab',
  );
  assert.ok(ev.defaultPrevented, 'ArrowRight must preventDefault');

  pressKey(win, win.document.activeElement, 'ArrowRight');
  assert.strictEqual(
    focusedTab(),
    'parent',
    'ArrowRight on the last tab must wrap to the first',
  );

  pressKey(win, win.document.activeElement, 'ArrowLeft');
  assert.strictEqual(
    focusedTab(),
    'sub-2',
    'ArrowLeft on the first tab must wrap to the last',
  );

  ev = pressKey(win, win.document.activeElement, 'Home');
  assert.strictEqual(focusedTab(), 'parent', 'Home must focus the first tab');
  assert.ok(ev.defaultPrevented, 'Home must preventDefault');

  ev = pressKey(win, win.document.activeElement, 'End');
  assert.strictEqual(focusedTab(), 'sub-2', 'End must focus the last tab');
  assert.ok(ev.defaultPrevented, 'End must preventDefault');

  // Moving focus must not activate: sub-1 is still the active tab.
  assert.strictEqual(
    activeTabId(win),
    'sub-1',
    'arrow navigation must move focus without activating (manual activation)',
  );

  // The roving Tab stop follows the focus so the user can Tab away and
  // come back to where they were.
  assert.strictEqual(
    win.document.activeElement.getAttribute('tabindex'),
    '0',
    'the focused tab must become the Tab stop',
  );
}

async function testRoutineRepaintKeepsTheKeyboardFocus() {
  // A routine status update (a running indicator flip, the selected
  // tab unchanged) repaints the strip.  A keyboard user focused on a
  // tab must stay on that tab, Tab stop included, instead of falling to
  // the document body and having to find the strip again.
  const {win} = makePage();
  openGroup(win, ['sub-1', 'sub-2']);
  win._testApi.endLaunch();
  const focusedTab = () => {
    const el = win.document.activeElement;
    return el && el.dataset ? el.dataset.tabId || null : null;
  };
  // Focus a tab that is not the active one (manual activation).
  pressKey(win, tabEl(win, 'parent'), 'ArrowRight');
  assert.strictEqual(focusedTab(), 'sub-1');

  send(win, {type: 'status', tabId: 'parent', running: true, attached: true});

  assert.notStrictEqual(
    win.document.activeElement,
    win.document.body,
    'BUG - the status repaint dropped the keyboard focus to the body',
  );
  assert.strictEqual(focusedTab(), 'sub-1', 'the focus stays on the tab');
  assert.strictEqual(
    win.document.activeElement.getAttribute('tabindex'),
    '0',
    'the focused tab is still the Tab stop',
  );
  assert.strictEqual(activeTabId(win), 'parent', 'nothing was activated');
  // The arrow keys keep working from there.
  pressKey(win, win.document.activeElement, 'ArrowRight');
  assert.strictEqual(focusedTab(), 'sub-2');

  // A focused close control (a content tab has one) is put back too.
  const files = await openFiles(true, ['notes.txt', 'other.txt']);
  const closeEl = () =>
    fileTab(files.win, 'other.txt').querySelector('.chat-tab-close');
  closeEl().focus();
  ui.send(files.win, {type: 'status', tabId: 'a1', running: false});
  assert.strictEqual(
    files.win.document.activeElement,
    closeEl(),
    'the focus stays on the close control',
  );

  // Focus outside the strip is left where it is.
  const inp = win.document.getElementById('task-input');
  inp.focus();
  send(win, {type: 'status', tabId: 'parent', running: true, attached: true});
  assert.strictEqual(win.document.activeElement, inp);
}

function testRepaintKeepsEachTabsNode() {
  // The browser sends a click to the common ancestor of the node
  // pressed and the node released.  A tab whose node, or the part of
  // it under the pointer, was replaced between the two (a status
  // update, a new title, another tab coming or going) never got it.
  const {win} = makePage();
  openGroup(win, ['sub-1', 'sub-2']);
  win._testApi.endLaunch();
  const nodes = id => {
    const el = tabEl(win, id);
    return [
      el,
      el.querySelector('.chat-tab-label'),
      el.querySelector('.subagent-indicator'),
    ];
  };
  const pressed = {
    parent: nodes('parent'),
    'sub-1': nodes('sub-1'),
    'sub-2': nodes('sub-2'),
  };
  const assertKept = (ids, why) => {
    ids.forEach(id => {
      nodes(id).forEach((node, i) => {
        assert.strictEqual(node, pressed[id][i], `${why}: ${id} part ${i}`);
      });
    });
  };

  // The chat's task starts and ends: the tick stands where the
  // spinner stood, in the same node.
  send(win, {type: 'status', tabId: 'parent', running: true});
  const spinner = tabEl(win, 'parent').querySelector('.chat-tab-spinner');
  assert.ok(spinner, 'the running chat shows its spinner');
  send(win, {type: 'status', tabId: 'parent', running: false});
  assert.strictEqual(
    tabEl(win, 'parent').querySelector('.chat-tab-status.status-tick'),
    spinner,
  );
  assert.strictEqual(tabEl(win, 'parent').children[0], spinner);
  // Its title changes.
  send(win, {
    type: 'tabs_state',
    tabs: [snapshotEntry('parent', 'renamed chat', 'chat-A')],
  });
  assert.strictEqual(pressed.parent[1].textContent, 'renamed chat');
  assert.strictEqual(
    pressed.parent[0].getAttribute('aria-label'),
    'renamed chat',
  );
  assertKept(['parent', 'sub-1', 'sub-2'], 'status and title repaints');

  // A tab leaves and another arrives: the rest stay where they were.
  send(win, {type: 'subagentDone', tab_id: 'sub-1'});
  assert.ok(!pressed['sub-1'][0].isConnected, 'the closed tab took its node');
  send(win, {
    type: 'openSubagentTab',
    tab_id: 'sub-3',
    parent_tab_id: 'parent',
    description: 'sub-agent sub-3',
    task_id: 'task-sub-3',
    taskIndex: 2,
    isSubagentTab: true,
  });
  assert.deepStrictEqual(tabBarIds(win), ['parent', 'sub-2', 'sub-3']);
  assertKept(['parent', 'sub-2'], 'tabs coming and going');

  // The node pressed before all of that still takes the click, and
  // the selection moves between the kept nodes.
  pressed['sub-2'][0].click();
  assert.strictEqual(activeTabId(win), 'sub-2');
  assert.strictEqual(pressed['sub-2'][0].getAttribute('aria-selected'), 'true');
  assert.strictEqual(pressed.parent[0].getAttribute('aria-selected'), 'false');
  assert.ok(!pressed.parent[0].classList.contains('active'));
  assertKept(['parent', 'sub-2'], 'a selection change');
}

async function testCloseControlIsAccessibleAndDoesNotSwitchTabs() {
  // A content tab's close control must be focusable with an accessible
  // name, close exactly one tab on Enter/Space exactly like a click,
  // and must NOT also activate a tab switch.
  const {win} = await openFiles(true, ['one.txt', 'two.txt', 'three.txt']);
  const [, two, three] = tabBarIds(win);

  fileTab(win, 'three.txt').click();
  assert.strictEqual(activeTabId(win), three);

  const close1 = fileTab(win, 'one.txt').querySelector('.chat-tab-close');
  assert.ok(close1, 'close control missing');
  const role = assertFocusable(close1, 'the tab close control');
  assert.strictEqual(role, 'button', 'close control must be a button');
  assert.strictEqual(
    close1.getAttribute('aria-label'),
    'Close tab',
    'close control must be named "Close tab" for screen readers',
  );

  // Enter on a background tab's close: closes exactly that tab, does
  // NOT switch to it first (active tab must stay three.txt).
  pressKey(win, close1, 'Enter');
  assert.deepStrictEqual(
    tabBarIds(win),
    [two, three],
    'Enter on the close control must close exactly one tab like a click',
  );
  assert.strictEqual(
    activeTabId(win),
    three,
    'closing a background tab via keyboard must not switch to it',
  );

  // Space works too, and must suppress the default page scroll.
  const close2 = fileTab(win, 'two.txt').querySelector('.chat-tab-close');
  const spaceEv = pressKey(win, close2, ' ');
  assert.deepStrictEqual(
    tabBarIds(win),
    [three],
    'Space on the close control must close exactly one tab like a click',
  );
  assert.strictEqual(activeTabId(win), three);
  assert.ok(
    spaceEv.defaultPrevented,
    'Space on the close control must preventDefault (or the page scrolls)',
  );
}

// A page on chat a1 with one editor tab per name in *files*: the
// stacked (mobile) page when *narrow*, the split one otherwise.
async function openFiles(narrow, files) {
  const ctx = ui.makePage({narrow});
  openWindows.push(ctx.win);
  ui.send(ctx.win, {type: 'configData', config: {work_dir: '/ws/a'}});
  ui.send(ctx.win, {
    type: 'tabs_state',
    tabs: [{tabId: 'a1', workDir: '/ws/a', chatId: 'chat-1'}],
  });
  for (const name of files) {
    const path = '/shared/' + name;
    ui.send(ctx.win, {
      type: 'fileContent',
      tabId: 'a1',
      path,
      name,
      content: 'v1',
      version: '1',
    });
    await ui.sleep(0);
  }
  return ctx;
}

function fileTab(win, name) {
  return win.document.querySelector(`.content-tab[aria-label="${name}"]`);
}

async function testFocusSurvivesClosingTheFocusedTab() {
  // A tab closed from its own close control takes the focused node
  // with it.  What took its place gets the focus: the row's selected
  // tab (the tab, not its close control: a second Enter must not close
  // that one too), or the composer when the row is gone.
  const closeByKey = (win, tab) =>
    pressKey(win, tab.querySelector('.chat-tab-close'), 'Enter');
  const focusId = win => win.document.activeElement.id;

  // Stacked page: "Don't save" closes the file, the next one takes the screen.
  const stacked = await openFiles(true, ['notes.txt', 'other.txt']);
  stacked.created[0].editor._type('edited');
  closeByKey(stacked.win, fileTab(stacked.win, 'notes.txt'));
  // Asked in the file's own view, under its Save bar: the file, which
  // was behind other.txt, came on screen for it.
  const question = stacked.win.document.querySelector(
    '.inline-question[data-question-id^="close-dirty-"]',
  );
  assert.ok(
    question.previousElementSibling.classList.contains('content-save-bar'),
  );
  assert.strictEqual(
    fileTab(stacked.win, 'notes.txt').getAttribute('aria-selected'),
    'true',
  );
  assert.strictEqual(ui.all(stacked.win, '.kiss-notification').length, 0);
  ui.click(stacked.win, ui.questionButton(question, "Don't save"));
  const next = fileTab(stacked.win, 'other.txt');
  assert.strictEqual(stacked.win.document.activeElement, next);
  assert.strictEqual(next.getAttribute('tabindex'), '0', 'the Tab stop');

  // Split page: the next file stays in the pane; the last one leaves it.
  const split = await openFiles(false, ['notes.txt', 'other.txt']);
  closeByKey(split.win, fileTab(split.win, 'notes.txt'));
  const left = fileTab(split.win, 'other.txt');
  assert.strictEqual(split.win.document.activeElement, left);
  closeByKey(split.win, left);
  assert.strictEqual(focusId(split.win), 'task-input', 'no file left');

  // A focused sub-agent tab closed under its chat (its sub-agent
  // finished): the strip goes with it.
  const {win} = makePage();
  openGroup(win, ['sub-1']);
  win._testApi.endLaunch();
  pressKey(win, tabEl(win, 'parent'), 'ArrowRight');
  assert.strictEqual(win.document.activeElement, tabEl(win, 'sub-1'));
  send(win, {type: 'subagentDone', tab_id: 'sub-1'});
  assert.strictEqual(focusId(win), 'task-input', 'no strip left');
}

function testTabListExposesTabSemantics() {
  // The container must be a tablist, each tab must carry aria-selected
  // reflecting the active tab, and each tab must reference the shared
  // chat surface via aria-controls -> role=tabpanel so assistive tech
  // can announce "tab 2 of 3, selected" and jump to the panel.
  const {win} = makePage();
  openGroup(win, ['sub-1']);

  const tabList = win.document.getElementById('tab-list');
  assert.strictEqual(
    tabList.getAttribute('role'),
    'tablist',
    'the tab container must be a tablist',
  );
  const parent = tabEl(win, 'parent');
  const sub = tabEl(win, 'sub-1');
  assert.strictEqual(parent.getAttribute('role'), 'tab');
  assert.strictEqual(sub.getAttribute('role'), 'tab');
  assert.strictEqual(parent.getAttribute('aria-selected'), 'true');
  assert.strictEqual(sub.getAttribute('aria-selected'), 'false');
  const subName = sub.getAttribute('aria-label') || '';
  assert.ok(
    subName.indexOf('sub-agent sub-1') !== -1,
    `a sub-agent tab must expose its title as accessible name, got "${subName}"`,
  );

  sub.click();
  assert.strictEqual(
    tabEl(win, 'sub-1').getAttribute('aria-selected'),
    'true',
    'aria-selected must follow the active tab',
  );

  // FINDING 2c: tab -> tabpanel association.  All tabs swap the one
  // shared chat surface, so a single shared panel is correct.
  for (const el of tabEls(win)) {
    const controls = el.getAttribute('aria-controls');
    assert.ok(
      controls,
      'every tab must declare aria-controls pointing at its panel',
    );
    const panelEl = win.document.getElementById(controls);
    assert.ok(
      panelEl,
      `aria-controls="${controls}" must resolve to an element`,
    );
    assert.strictEqual(
      panelEl.getAttribute('role'),
      'tabpanel',
      'the surface referenced by aria-controls must be a tabpanel',
    );
  }
}

function testRenamedTabKeepsAccessibleNameInSync() {
  // When the daemon renames a tab mid-run (a tabs_state snapshot with
  // a new title), the visible label AND the accessible name must both
  // update -- otherwise screen readers keep announcing the stale name.
  const {win} = makePage();
  send(win, {
    type: 'tabs_state',
    tabs: [snapshotEntry('t1', 'new chat', 'chat-A')],
  });
  let t1 = tabEl(win, 't1');
  assert.strictEqual(t1.getAttribute('aria-label'), 'new chat');

  send(win, {
    type: 'tabs_state',
    tabs: [snapshotEntry('t1', 'fix the login bug', 'chat-A')],
  });
  t1 = tabEl(win, 't1');
  assert.strictEqual(
    t1.querySelector('.chat-tab-label').textContent,
    'fix the login bug',
    'the visible label must show the new title',
  );
  assert.strictEqual(
    t1.getAttribute('aria-label'),
    'fix the login bug',
    'the accessible name must stay in sync with the renamed title',
  );
}

function testRemoteControlOrderAndThemeAccessibility() {
  // The footer must read, in order: the button that folds the composer
  // away, burger menu, side panel drawer toggle, New chat (+), the mic,
  // then the "..." overflow control on the left; model picker,
  // spinner, send, stop on the right.  The theme toggle lives in the
  // "..." menu and must be a named, keyboard-activatable native button.
  const {win} = makePage();

  const tools = Array.from(
    win.document.getElementById('footer-tools').children,
  ).map(el => el.id);
  assert.deepStrictEqual(
    tools,
    [
      'input-drawer-btn',
      'menu-btn',
      'meta-drawer-btn',
      'new-chat-btn',
      'dictate-btn',
      'more-menu-wrap',
    ],
    'footer tools must keep the order fold, burger, side panel, +, mic, "..."',
  );
  // The drawer toggle is named for the panel it opens: the side panel,
  // which holds no Task Info any more.
  const metaBtn = win.document.getElementById('meta-drawer-btn');
  assert.strictEqual(metaBtn.getAttribute('aria-label'), 'Side panel');
  assert.strictEqual(metaBtn.dataset.tooltip, 'Side panel');

  const actions = Array.from(
    win.document.getElementById('input-actions').children,
  ).map(el => el.id);
  assert.deepStrictEqual(
    actions,
    ['model-picker', 'wait-spinner', 'send-btn', 'stop-btn'],
    'the model picker must sit right of the footer, before the ' +
      'spinner, send and stop controls',
  );

  const themeBtn = win.document.getElementById('theme-btn');
  assert.ok(themeBtn, 'theme toggle missing from the "..." menu');
  assert.strictEqual(
    themeBtn.tagName,
    'BUTTON',
    'theme toggle must be a native <button> so Enter/Space activate it',
  );
  assert.ok(
    /^(Dark|Light) mode$/.test(themeBtn.getAttribute('aria-label') || ''),
    'theme toggle must be named for screen readers',
  );

  const wasLight = win.document.body.classList.contains('light-theme');
  themeBtn.click();
  assert.notStrictEqual(
    win.document.body.classList.contains('light-theme'),
    wasLight,
    'a click on the theme toggle must switch the theme',
  );
}

// The runner closes the pages a test built when it has ended.
const {test, report} = makeRunner({windows: openWindows});

/** Run the accessibility scenarios in order. */
async function main() {
  for (const t of [
    testAddTabControlIsAccessibleButton,
    testSettingsControlIsAccessibleButton,
    testChatTabIsKeyboardActivatable,
    testRovingTabindexFollowsActiveTab,
    testArrowKeysMoveFocusBetweenTabs,
    testRoutineRepaintKeepsTheKeyboardFocus,
    testRepaintKeepsEachTabsNode,
    testCloseControlIsAccessibleAndDoesNotSwitchTabs,
    testFocusSurvivesClosingTheFocusedTab,
    testTabListExposesTabSemantics,
    testRenamedTabKeepsAccessibleNameInSync,
    testRemoteControlOrderAndThemeAccessibility,
  ]) {
    await test(t.name, t);
  }
  report('tabBarAccessibility');
}

main().catch(err => {
  console.error(err);
  process.exit(1);
});
