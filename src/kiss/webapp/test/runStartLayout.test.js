// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// JSDOM end-to-end tests for the page side of "a task starts: the side
// panel shows the run" (media/main.js status handler,
// showMetaSectionsForRun):
//
//   * the daemon's `status running:true` for the chat tab on screen
//     arranges the side panel's sections for the run (Task Info
//     expanded, the rest folded).  On the desktop page the content pane
//     keeps its place beside the chat, with the file it shows: a start
//     hides no pane;
//   * only a task that just STARTED counts: a repeated running status,
//     a tab catching up on a run already going (the daemon's `attached`
//     status: a reload's replay, a history open), a start in a
//     background tab and a sub-agent's start leave the sections as the
//     user arranged them; the next task arranges them again;
//   * the phone layout arranges the sections of its drawer alike.

'use strict';

const assert = require('assert');
const {
  makePage: makeChatPage,
  click,
  send,
  stubDesktop,
} = require('./simplify2_harness');
const {makeRunner} = require('./ui_antipattern_harness');
const {trackWindow, closeWindows} = require('./workdir_helpers');

/**
 * A fresh remote page. `desktop` is the (min-width: 900px) media query
 * of the remote page.
 */
function makePage(opts) {
  const {desktop = true} = opts || {};
  const {win, posted} = makeChatPage({
    bodyClass: 'remote-chat',
    beforeScripts: w => stubDesktop(w, desktop),
    sourceUrl: 'runstart-main.js',
  });
  trackWindow(win);
  return {win, posted};
}

/** Register chat tabs; `task_events` marks each one's status as known. */
function openChats(win, ids) {
  send(win, {
    type: 'tabs_state',
    tabs: ids.map(id => ({
      tabId: id,
      chatId: 'chat-' + id,
      title: id,
      workDir: '/ws',
    })),
  });
  for (const id of ids)
    send(win, {type: 'task_events', tabId: id, task: 'the task', events: []});
}

/** Open a file in the content pane for chat tab `tabId`. */
function openFile(win, tabId) {
  send(win, {
    type: 'fileContent',
    tabId,
    path: '/ws/notes.md',
    name: 'notes.md',
    content: '# Notes',
    version: 'v1',
  });
  const fileTab = win._testApi.openTabs().find(t => t.isContentTab);
  assert.ok(fileTab, 'the file opened as a content tab');
  return fileTab;
}

function start(win, tabId) {
  send(win, {type: 'status', running: true, tabId, startTs: Date.now()});
}

function end(win, tabId) {
  send(win, {type: 'status', running: false, tabId});
}

/** The sections of the side panel that fold together, Task Info first. */
function stackedSections(win) {
  return Array.from(
    win.document.querySelectorAll(
      '#meta-panel > .meta-section:not(.meta-section-pinned)',
    ),
  );
}

function folded(section) {
  return section.classList.contains('collapsed');
}

/**
 * The user's own arrangement, which only a task start replaces: Task
 * Info folded away, another section open.
 */
function arrangeAsUser(win) {
  const [info, other] = stackedSections(win);
  assert.strictEqual(info.id, 'meta-section-info');
  if (!folded(info)) click(win, info.querySelector('.meta-section-toggle'));
  if (folded(other)) click(win, other.querySelector('.meta-section-toggle'));
  assertLeftAlone(win, 'arranged by the user');
}

function assertArrangedForRun(win, why) {
  const [info, ...others] = stackedSections(win);
  assert.ok(!folded(info), why + ': Task Info is open');
  for (const section of others)
    assert.ok(folded(section), why + ': ' + section.id + ' is folded');
}

function assertLeftAlone(win, why) {
  const [info, other] = stackedSections(win);
  assert.ok(folded(info), why + ': Task Info stays folded');
  assert.ok(!folded(other), why + ': ' + other.id + ' stays open');
}

/** The content pane stands beside the chat and shows `fileTab`. */
function assertPaneShows(win, fileTab, why) {
  assert.ok(
    win.document.body.classList.contains('content-pane-open'),
    why + ': the content pane is open',
  );
  const shown = win.document.querySelector(
    '#content-tab-list .chat-tab.active',
  );
  assert.ok(shown, why + ': the pane shows a tab');
  assert.strictEqual(shown.dataset.tabId, fileTab.id, why + ': the file');
}

const {test, report} = makeRunner();

async function main() {
  await test('a task starting in the chat on screen arranges the side panel and keeps the content pane', () => {
    const {win} = makePage();
    openChats(win, ['a1']);
    const fileTab = openFile(win, 'a1');
    assert.strictEqual(win._testApi.getActiveTabId(), 'a1');
    arrangeAsUser(win);

    start(win, 'a1');
    assertArrangedForRun(win, 'task started');
    assertPaneShows(win, fileTab, 'task started');

    // The user arranges the panel again while the task runs; the
    // daemon's repeated running status (a viewer attaching, a
    // reconnect) is not a new start and leaves it so.
    arrangeAsUser(win);
    start(win, 'a1');
    assertLeftAlone(win, 'repeated running status');

    // The task ends; the next task arranges the panel again.
    end(win, 'a1');
    assertLeftAlone(win, 'task ended');
    start(win, 'a1');
    assertArrangedForRun(win, 'next task started');
    assertPaneShows(win, fileTab, 'next task started');
  });

  await test('a start in a background tab or a sub-agent leaves the side panel alone', () => {
    const {win} = makePage();
    openChats(win, ['a1', 'a2']);
    win._testApi.switchToTab('a1');
    openFile(win, 'a1');
    arrangeAsUser(win);

    start(win, 'a2');
    assertLeftAlone(win, 'background tab started');
    assert.strictEqual(
      win._testApi.getActiveTabId(),
      'a1',
      'the user stays on a1',
    );

    // A sub-agent of a1 starting: the user's chat is still on screen,
    // but a child task is not the user's task starting.
    send(win, {
      type: 'openSubagentTab',
      tab_id: 'sub1',
      parent_tab_id: 'a1',
      description: 'child',
      task_id: 'child-task',
      isSubagentTab: true,
    });
    win._testApi.switchToTab('sub1');
    assert.strictEqual(win._testApi.getActiveTabId(), 'sub1');
    // An open sub-agent tab is born running: only after an end is its
    // next running status a start.
    end(win, 'sub1');
    start(win, 'sub1');
    assertLeftAlone(win, 'sub-agent started');

    // Back on a1, its own start arranges the panel.
    win._testApi.switchToTab('a1');
    start(win, 'a1');
    assertArrangedForRun(win, 'a1 started');
  });

  await test('a tab catching up on a task already running leaves the side panel alone', () => {
    const {win} = makePage();
    // A registry tab replayed after the page loaded: the daemon marks
    // the running status of a run already going `attached`
    // (server.py _broadcast_viewer_running).
    send(win, {
      type: 'tabs_state',
      tabs: [{tabId: 'a1', chatId: 'chat-a1', title: 'a1', workDir: '/ws'}],
    });
    openFile(win, 'a1');
    arrangeAsUser(win);
    send(win, {
      type: 'status',
      running: true,
      tabId: 'a1',
      startTs: Date.now() - 600000,
      attached: true,
    });
    assertLeftAlone(win, 'replayed running status');
    send(win, {type: 'task_events', tabId: 'a1', task: 'the task', events: []});
    assertLeftAlone(win, 'transcript replayed');
    // The task ends and a fresh one starts.
    end(win, 'a1');
    start(win, 'a1');
    assertArrangedForRun(win, 'fresh start after the replay');
  });

  await test("the phone layout arranges its drawer's sections alike", () => {
    const {win} = makePage({desktop: false});
    openChats(win, ['a1']);
    openFile(win, 'a1');
    win._testApi.switchToTab('a1');
    arrangeAsUser(win);
    start(win, 'a1');
    assertArrangedForRun(win, 'task started on a phone');
  });

  // The pages' timers would keep the process alive.
  closeWindows();
  report('runStartLayout');
}

main();
