// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// JSDOM end-to-end tests for the page side of "a task starts"
// (media/main.js status handler, the `justStarted` flag):
//
//   * the daemon's `status running:true` for the chat tab on screen
//     arranges nothing: the sections of the side panel stay as the user
//     left them, and the Task Info line of the transcript (the section
//     a start used to open, moved into the chat) stays folded.  On the
//     desktop page the content pane keeps its place beside the chat,
//     with the file it shows, and the textbox stays: a start hides no
//     pane;
//   * a phone folds its textbox while a task the page saw START runs
//     in the chat on screen, and its drawer's sections stay as they
//     are.  Only such a start counts: a tab catching up on a run
//     already going (the daemon's `attached` status: a reload's replay,
//     a history open), a repeated running status of that run, a start
//     in a background tab and a sub-agent's start leave an open
//     textbox alone. Neither a replay nor an end opens it.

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

const UA_IPHONE =
  'Mozilla/5.0 (iPhone; CPU iPhone OS 17_5 like Mac OS X) ' +
  'AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.5 ' +
  'Mobile/15E148 Safari/604.1';

/**
 * A fresh remote page: the desktop one, or with `phone` a phone's (its
 * user agent, which is what folds the textbox, and the narrow side of
 * the remote page's (min-width: 900px) media query).
 */
function makePage(opts) {
  const {phone = false} = opts || {};
  const {win, posted} = makeChatPage({
    bodyClass: 'remote-chat',
    userAgent: phone ? UA_IPHONE : undefined,
    beforeScripts: w => stubDesktop(w, !phone),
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

function folded(section) {
  return section.classList.contains('collapsed');
}

/** Whether each section of the side panel is folded, by its id. */
function arrangement(win) {
  const state = {};
  for (const section of win.document.querySelectorAll(
    '#meta-panel > .meta-section',
  ))
    state[section.id] = folded(section);
  return state;
}

/**
 * The user's own arrangement of the side panel, which no task start
 * replaces: Recommendations folded, to the one line of their card,
 * under the Apps, which have no fold button and never fold.
 *
 * @returns {Object<string, boolean>} The arrangement, for
 *   assertLeftAlone.
 */
function arrangeAsUser(win) {
  const doc = win.document;
  const drawer = doc.getElementById('meta-panel').hasAttribute('inert');
  if (drawer) click(win, doc.getElementById('meta-drawer-btn'));
  click(win, doc.querySelector('#meta-recommendations .meta-section-toggle'));
  if (drawer) click(win, doc.getElementById('meta-drawer-btn'));
  const arranged = arrangement(win);
  assert.deepStrictEqual(arranged, {
    'meta-launcher-section': false,
    'meta-recommendations': true,
  });
  return arranged;
}

/** The side panel is as `arranged`; the Task Info line stays folded. */
function assertLeftAlone(win, arranged, why) {
  assert.deepStrictEqual(
    arrangement(win),
    arranged,
    why + ': the side panel stays as the user arranged it',
  );
  const info = win.document.querySelector('#output > #task-info');
  assert.ok(info, why + ': the Task Info line stands in the transcript');
  assert.ok(folded(info), why + ': the Task Info line stays folded');
  assert.strictEqual(
    info.querySelector('.tc-h').getAttribute('aria-expanded'),
    'false',
    why + ': the Task Info line says it is folded',
  );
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

/**
 * How the composer stands: its textbox folded away by the phone for the
 * running task, or all of it on show.  The phone's fold keeps the
 * button bar: only the user's own fold (`drawer-folded`) takes it
 * along.
 */
function assertTextbox(win, isFolded, why) {
  const classes = win.document.getElementById('input-area').classList;
  assert.strictEqual(
    classes.contains('drawer-collapsed'),
    isFolded,
    why + ': the textbox is ' + (isFolded ? 'folded away' : 'on show'),
  );
  assert.ok(!classes.contains('drawer-folded'), why + ': the button bar stays');
  const foldBtn = win.document.getElementById('input-drawer-btn');
  assert.strictEqual(
    foldBtn.getAttribute('aria-expanded'),
    String(!isFolded),
    why + ': the fold button says how the textbox stands',
  );
}

const {test, report} = makeRunner();

async function main() {
  await test('a task starting in the chat on screen leaves the side panel as the user arranged it and keeps the content pane', () => {
    const {win} = makePage();
    openChats(win, ['a1']);
    const fileTab = openFile(win, 'a1');
    assert.strictEqual(win._testApi.getActiveTabId(), 'a1');
    const arranged = arrangeAsUser(win);

    start(win, 'a1');
    assertLeftAlone(win, arranged, 'task started');
    assertPaneShows(win, fileTab, 'task started');
    // A desktop screen fits the transcript and the textbox.
    assertTextbox(win, false, 'task started on a desktop');

    // The task ends and the next one starts: nothing moves.
    end(win, 'a1');
    assertLeftAlone(win, arranged, 'task ended');
    start(win, 'a1');
    assertLeftAlone(win, arranged, 'next task started');
    assertPaneShows(win, fileTab, 'next task started');
    assertTextbox(win, false, 'next task started on a desktop');
  });

  await test('a phone folds its textbox for a task it saw start in the chat on screen', () => {
    const {win} = makePage({phone: true});
    openChats(win, ['a1']);
    win._testApi.switchToTab('a1');
    const arranged = arrangeAsUser(win);
    assertTextbox(win, true, 'an idle phone starts folded');
    click(win, win.document.getElementById('input-drawer-btn'));
    assertTextbox(win, false, 'a user can open the textbox');

    start(win, 'a1');
    assertTextbox(win, true, 'task started');
    assertLeftAlone(win, arranged, 'task started on a phone');

    end(win, 'a1');
    assertTextbox(win, true, 'a task ending does not open the textbox');
    click(win, win.document.getElementById('input-drawer-btn'));
    start(win, 'a1');
    assertTextbox(win, true, 'next task started');
    assertLeftAlone(win, arranged, 'next task started on a phone');
  });

  await test('a start in a background tab or a sub-agent leaves the textbox of the chat on screen alone', () => {
    const {win} = makePage({phone: true});
    openChats(win, ['a1', 'a2']);
    win._testApi.switchToTab('a1');
    click(win, win.document.getElementById('input-drawer-btn'));

    start(win, 'a2');
    assertTextbox(win, false, 'background tab started');
    assert.strictEqual(
      win._testApi.getActiveTabId(),
      'a1',
      'the user stays on a1',
    );

    // A sub-agent of a1 starting: a child task is not the user's task
    // starting.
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
    click(win, win.document.getElementById('input-drawer-btn'));
    start(win, 'sub1');
    assertTextbox(win, false, 'sub-agent started');

    // Back on a1, its own start folds the textbox.
    win._testApi.switchToTab('a1');
    assertTextbox(win, true, 'back on the idle chat');
    click(win, win.document.getElementById('input-drawer-btn'));
    start(win, 'a1');
    assertTextbox(win, true, 'a1 started');
    // The page saw a2 start as well: once that chat is on screen its
    // textbox is folded too.
    win._testApi.switchToTab('a2');
    assertTextbox(win, true, 'on the chat that started in the background');
  });

  await test('a replay leaves a manually opened textbox on show', () => {
    const {win} = makePage({phone: true});
    // A registry tab replayed after the page loaded: the daemon marks
    // the running status of a run already going `attached`
    // (server.py _broadcast_viewer_running).
    send(win, {
      type: 'tabs_state',
      tabs: [{tabId: 'a1', chatId: 'chat-a1', title: 'a1', workDir: '/ws'}],
    });
    win._testApi.switchToTab('a1');
    click(win, win.document.getElementById('input-drawer-btn'));
    send(win, {
      type: 'status',
      running: true,
      tabId: 'a1',
      startTs: Date.now() - 600000,
      attached: true,
    });
    assertTextbox(win, false, 'replayed running status');
    send(win, {type: 'task_events', tabId: 'a1', task: 'the task', events: []});
    assertTextbox(win, false, 'transcript replayed');
    // The daemon's repeated running status of that run (a viewer
    // attaching, a reconnect) is not a new start either.
    start(win, 'a1');
    assertTextbox(win, false, 'repeated running status');
    // The task ends and a fresh one starts.
    end(win, 'a1');
    assertTextbox(win, false, 'task ended');
    start(win, 'a1');
    assertTextbox(win, true, 'fresh start after the replay');
  });

  // The pages' timers would keep the process alive.
  closeWindows();
  report('runStartLayout');
}

main();
