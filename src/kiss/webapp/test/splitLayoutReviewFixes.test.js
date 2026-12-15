// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// The desktop remote page's split layout (chat pane | content pane):
// the chat the user leaves is retired only once its state is known,
// an emptied registry never leaves a vanished chat on screen beside
// surviving files, a browser tab survives a round trip through the
// stacked layout, the composer never takes the keyboard from the
// content pane, and the grid of panes fits in the window.

'use strict';

const assert = require('assert');
const {
  makePage: makeSharedPage,
  send,
  stubDesktop,
  captureTimers,
  loadMainCss,
  click,
  byId,
} = require('./simplify2_harness');
const {installTokenisedCss} = require('./designTokens');
const {activeTabId: activeId} = require('./subagent_tab_helpers');

function makePage(opts) {
  const {desktopMatches = true} = opts || {};
  let fireChange;
  const {win, posted} = makeSharedPage({
    bodyClass: 'remote-chat',
    extraScripts: ['browserTab.js'],
    beforeScripts: win => {
      ({fireChange} = stubDesktop(win, desktopMatches));
    },
  });
  return {win, posted, fireChange};
}

function openTabs(win) {
  return Array.from(win._testApi.openTabs());
}

function chatIds(win) {
  return openTabs(win)
    .filter(t => !t.isContentTab)
    .map(t => t.id);
}

function clickNewChat(win) {
  click(win, byId(win, 'new-chat-btn'));
}

function shownContentTab(win) {
  const el = win.document.querySelector('#content-tab-list .chat-tab.active');
  return el ? el.dataset.tabId : null;
}

function twoChats(win) {
  send(win, {
    type: 'tabs_state',
    tabs: [
      {tabId: 'a1', chatId: 'chat-1', title: 'a1', workDir: '/ws'},
      {tabId: 'a2', chatId: 'chat-2', title: 'a2', workDir: '/ws'},
    ],
  });
}

function openBrowser(win) {
  send(win, {
    type: 'openBrowserTab',
    tab_id: 'browser-1',
    url: 'https://example.com',
    title: 'Example',
    focus: true,
  });
}

function testRegistryChatIsRetiredOnlyOnceItsStateIsKnown() {
  const {win} = makePage();
  twoChats(win);
  assert.strictEqual(activeId(win), 'a1', 'the first registry chat is shown');

  // Leaving a1 before its replay arrived: its task may be running on
  // another surface, so the chat stays.
  clickNewChat(win);
  assert.ok(chatIds(win).includes('a1'), 'a1 survives + before its replay');
  const fresh = activeId(win);
  assert.notStrictEqual(fresh, 'a1');

  // The replay says a1 is idle: leaving it now retires it.
  send(win, {type: 'task_events', tabId: 'a1', task: 'old task', events: []});
  win._testApi.switchToTab('a1');
  assert.strictEqual(activeId(win), 'a1');
  clickNewChat(win);
  assert.ok(!chatIds(win).includes('a1'), 'a1 retired after its replay');

  // A status event settles a chat's state as well: a2 is running, so
  // it stays; once it stops it goes.
  send(win, {type: 'status', running: true, tabId: 'a2'});
  win._testApi.switchToTab('a2');
  clickNewChat(win);
  assert.ok(chatIds(win).includes('a2'), 'a running a2 is never retired');
  send(win, {type: 'status', running: false, tabId: 'a2'});
  win._testApi.switchToTab('a2');
  clickNewChat(win);
  assert.ok(!chatIds(win).includes('a2'), 'an idle a2 is retired');
  win.close();
}

function testEmptiedRegistryKeepsAChatBesideOpenFiles() {
  const {win} = makePage();
  send(win, {
    type: 'tabs_state',
    tabs: [{tabId: 'a1', chatId: 'chat-1', title: 'a1', workDir: '/ws'}],
  });
  send(win, {type: 'task_events', tabId: 'a1', task: 'the task', events: []});
  send(win, {
    type: 'fileContent',
    tabId: 'a1',
    path: '/ws/notes.md',
    name: 'notes.md',
    content: '# Notes',
    version: 'v1',
  });
  const fileTab = openTabs(win).find(t => t.isContentTab);
  assert.ok(fileTab, 'the file opened as a content tab');
  assert.strictEqual(
    activeId(win),
    'a1',
    'split layout: the chat stays active',
  );
  assert.strictEqual(
    shownContentTab(win),
    fileTab.id,
    'the file is in the pane',
  );

  // Another surface closed the chat: the registry is empty, the file
  // is still open, and the chat pane must not keep showing a1.
  send(win, {type: 'tabs_state', tabs: []});
  assert.ok(!chatIds(win).includes('a1'), 'a1 is gone');
  assert.strictEqual(chatIds(win).length, 1, 'one placeholder chat');
  assert.strictEqual(
    activeId(win),
    chatIds(win)[0],
    'the placeholder is shown',
  );
  assert.ok(
    openTabs(win).some(t => t.id === fileTab.id),
    'the file tab survived',
  );
  assert.strictEqual(shownContentTab(win), fileTab.id, 'and is still shown');
  win.close();
}

function testBrowserTabComesBackAfterStackedRoundTrip() {
  const {win, fireChange} = makePage();
  twoChats(win);
  openBrowser(win);
  assert.strictEqual(shownContentTab(win), 'browser-1');
  assert.strictEqual(activeId(win), 'a1', 'the chat pane keeps the chat');

  fireChange(false);
  assert.ok(!win.document.body.classList.contains('remote-desktop'));
  assert.strictEqual(activeId(win), 'a1', 'stacked: the chat stays on screen');
  const area = win.document.getElementById('content-tab-area');
  assert.strictEqual(area.style.display, 'none', 'the content pane is gone');

  fireChange(true);
  assert.ok(win.document.body.classList.contains('remote-desktop'));
  assert.strictEqual(
    shownContentTab(win),
    'browser-1',
    'the browser tab is back in the content pane',
  );
  assert.notStrictEqual(area.style.display, 'none');
  win.close();
}

/**
 * Widening a stacked page puts a surviving file in the content pane
 * even when nothing remembers it: a file opened in the background
 * while stacked (no pane selection was recorded), and a browser that
 * was the pane's tab until another surface closed it while stacked.
 * Either way the row must not sit over "No open files".  A file on
 * screen while stacked moves to the pane the same way: its chat, back
 * in the chat pane with the task it got under the file, repaints the
 * row before the pane has its tab (renderStrip's fallback Tab stop).
 */
function testWideningSelectsASurvivingContentTab() {
  for (const label of [
    'background open while stacked',
    'browser closed while stacked',
    'on screen while stacked',
  ]) {
    const browserClosedWhileStacked = label.startsWith('browser');
    const onScreen = label.startsWith('on screen');
    const {win, fireChange} = makePage({desktopMatches: false});
    send(win, {
      type: 'tabs_state',
      tabs: [{tabId: 'a1', chatId: 'chat-1', title: 'a1', workDir: '/ws'}],
    });
    if (browserClosedWhileStacked) {
      fireChange(true);
      openBrowser(win);
      assert.strictEqual(shownContentTab(win), 'browser-1');
      fireChange(false);
    }
    send(win, {
      type: 'fileContent',
      tabId: 'a1',
      path: '/ws/b.txt',
      name: 'b.txt',
      content: 'B',
      version: 'v1',
      background: !onScreen,
    });
    if (browserClosedWhileStacked) {
      send(win, {type: 'closeBrowserTab', tab_id: 'browser-1'});
    }
    const fileTab = openTabs(win).find(t => t.contentPath === '/ws/b.txt');
    assert.ok(fileTab, 'the file is open');
    assert.strictEqual(
      activeId(win),
      onScreen ? fileTab.id : 'a1',
      'stacked: the chat stays on screen under a background file only',
    );
    if (onScreen) {
      send(win, {type: 'task_events', tabId: 'a1', task: 'its task', events: []});
    }

    fireChange(true);
    assert.strictEqual(
      shownContentTab(win),
      fileTab.id,
      label + ': the surviving file is selected on widening',
    );
    const view = win.document.querySelector(
      '.content-tab-view[data-tab-id="' + fileTab.id + '"]',
    );
    assert.notStrictEqual(view.style.display, 'none', label + ': its view is shown');
    assert.strictEqual(
      win.document.getElementById('content-pane-empty').style.display,
      'none',
      label + ': "No open files" is hidden',
    );
    assert.strictEqual(activeId(win), 'a1', label + ': the chat pane has the chat');
    const row = win.document.querySelectorAll('#content-tab-list .chat-tab');
    assert.deepStrictEqual(
      Array.from(row, el => [
        el.dataset.tabId,
        el.getAttribute('aria-selected'),
        el.getAttribute('tabindex'),
      ]),
      [[fileTab.id, 'true', '0']],
      label + ": the file is its row's selected tab and Tab stop",
    );
    win.close();
  }
}

function testComposerFocusRetriesLeaveTheBrowserScreen() {
  const {win} = makePage();
  twoChats(win);
  openBrowser(win);
  const screen = win.document.querySelector('.browser-screen');
  const inp = win.document.getElementById('task-input');
  screen.focus();
  assert.strictEqual(win.document.activeElement, screen);

  // The daemon's connect-time nudge: not at once...
  send(win, {type: 'focusInput'});
  assert.strictEqual(win.document.activeElement, screen, 'not at once');

  // ...nor by a deferred retry: the nudge lands while the composer has
  // the keyboard (so the 100 / 300 ms retries are scheduled), and the
  // user clicks into the browser before they fire.
  inp.focus();
  assert.strictEqual(win.document.activeElement, inp);
  const timers = captureTimers(win);
  send(win, {type: 'focusInput'});
  const retries = timers.filter(t => t.ms === 100 || t.ms === 300);
  assert.strictEqual(retries.length, 2, 'the two retries are armed');
  screen.focus();
  // The retries are fired by hand instead of waited for.
  for (const t of retries) t.cb();
  assert.strictEqual(
    win.document.activeElement,
    screen,
    'a deferred retry pulled the keyboard out of the browser',
  );
  win.close();
}

/**
 * The computed grid styles of a page with a content tab open: `#app`'s
 * columns and the "new output" button's cell.  jsdom never matches a
 * width media feature, so the `desktop` page installs
 * remote-codex.css's `@media (width >= 900px)` block as `@media screen`;
 * the stacked page (a phone's layout) leaves it unmatched.
 */
function splitGridStyles(desktop) {
  const {win} = makePage({desktopMatches: desktop});
  loadMainCss(win);
  installTokenisedCss(win, 'remote-codex.css', {
    applyMedia: desktop ? /\(width >= 900px\)/ : null,
  });
  const doc = win.document;
  send(win, {type: 'fileContent', path: '/ws/a.md', name: 'a.md', content: 'x'});
  const btn = doc.createElement('button');
  btn.className = 'new-output-btn';
  doc.getElementById('app').appendChild(btn);
  const styles = {
    columns: win.getComputedStyle(doc.getElementById('app')).gridTemplateColumns,
    button: win.getComputedStyle(btn),
  };
  win.close();
  return styles;
}

function testGridOfPanesFitsInTheWindow() {
  const {columns, button} = splitGridStyles(true);
  // Four panes and the three handles between them: the chat's is the
  // one column that stretches, and the others leave it its 360px of
  // jsdom's 1024px window (paneLayout.test.js has the widths).
  const sized = columns.replace('minmax(0, 1fr) ', '').split(' ');
  assert.strictEqual(sized.length, 6, 'one stretching column: ' + columns);
  const taken = sized.reduce((sum, width) => {
    assert.match(width, /^\d+px$/, columns);
    return sum + parseInt(width, 10);
  }, 0);
  assert.strictEqual(taken, 1024 - 360, 'the chat keeps its least width');
  assert.strictEqual(button.gridArea, 'chat', 'the button shares the chat cell');
  assert.strictEqual(button.alignSelf, 'end', 'pinned to the cell bottom');
  assert.strictEqual(button.justifySelf, 'center', 'centred in the cell');
  // The grid belongs to the desktop layout: on the stacked flex layout
  // of a narrower window neither the grid nor the cell apply.
  const stacked = splitGridStyles(false);
  assert.strictEqual(stacked.columns, 'none', 'no split grid when stacked');
  assert.notStrictEqual(stacked.button.gridArea, 'chat', 'no chat cell when stacked');
}

const tests = [
  testRegistryChatIsRetiredOnlyOnceItsStateIsKnown,
  testEmptiedRegistryKeepsAChatBesideOpenFiles,
  testBrowserTabComesBackAfterStackedRoundTrip,
  testWideningSelectsASurvivingContentTab,
  testComposerFocusRetriesLeaveTheBrowserScreen,
  testGridOfPanesFitsInTheWindow,
];
try {
  for (const t of tests) {
    t();
    console.log('ok -', t.name);
  }
} catch (e) {
  console.error(e);
  process.exit(1);
}
