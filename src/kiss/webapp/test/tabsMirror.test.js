// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// End-to-end (JSDOM) tests for shared-tab mirroring in the chat
// page: the daemon owns the canonical tab registry and broadcasts
// full `tabs_state` snapshots; the page reconciles its local tab
// bar against them.  Tabs are NEVER persisted client-side any more —
// only the active-tab selection and drawer preferences are.

'use strict';

const assert = require('assert');
const {
  makePage: buildPage,
  send,
  clickTab,
  ofType: msgsOf,
  snapshotEntry,
  stubDesktop,
  typeInto,
  plain,
  persistedDrafts,
  tabIds: tabBarIds,
} = require('./simplify2_harness');
const {trackWindow, runTests} = require('./workdir_helpers');
const {activeTabId} = require('./subagent_tab_helpers');
const {
  pastePng,
  chipNames,
  settle,
  watchNextRead,
  chipPending,
  typeAndEnter,
} = require('./attachment_helpers');

// The runner closes every window once its test returns: a `daemonStatus
// connected:true` arms main.js's SCM badge poll (`setInterval`), which
// keeps the node process alive for ever otherwise.
function makePage(initialState) {
  return buildPage({initialState, beforeScripts: trackWindow});
}

// Every open tab in tab order (tabBarIds, tabBarTitles).  No row renders
// the chat tabs any more (the chat on screen is the one picked in the
// Chats panel; the strip under it only lists that chat's group), so the
// tab records are the mirror of the daemon registry that the tests
// compare against.
function tabBarTitles(win) {
  return plain(win._testApi.openTabs().map(t => t.title));
}

// --- ready / boot ---------------------------------------------------------

function testReadyIgnoresStaleLocalTabSet() {
  // Tabs come from the daemon's registry alone: a `tabs` key left in
  // local storage by a pre-registry client is neither restored on
  // screen nor carried into `ready`.
  const staleState = {
    tabs: [
      {
        title: 'Old task',
        chatId: 'legacy-tab-1',
        backendChatId: 'chat-1',
        workDir: '/w1',
      },
    ],
    chatId: 'legacy-tab-1',
  };
  const {win, posted} = makePage(staleState);
  const readies = msgsOf(posted, 'ready');
  assert.strictEqual(readies.length, 1, 'exactly one ready at boot');
  assert.deepStrictEqual(plain(readies[0].restoredTabs), []);
  // The placeholder tab is on screen until the daemon's snapshot arrives.
  assert.strictEqual(tabBarIds(win).length, 1);
}

function testReadyWithoutLegacyStateSendsEmptyRestoredTabs() {
  const {posted} = makePage(undefined);
  const readies = msgsOf(posted, 'ready');
  assert.strictEqual(readies.length, 1);
  assert.deepStrictEqual(plain(readies[0].restoredTabs), []);
}

function testTabsAreNoLongerPersistedLocally() {
  const {win, getState} = makePage(undefined);
  send(win, {
    type: 'tabs_state',
    tabs: [snapshotEntry('t1', 'one'), snapshotEntry('t2', 'two')],
  });
  const state = getState();
  assert.ok(state, 'client-local state is still persisted');
  assert.strictEqual(
    state.tabs,
    undefined,
    'the tab set must not be persisted client-side any more — it is ' +
      'server-canonical',
  );
  assert.ok('chatId' in state, 'active-tab selection stays client-local');
  assert.ok('drawersVersion' in state, 'drawer prefs stay client-local');
}

// --- tabs_state reconciliation --------------------------------------------

function testSnapshotAdoptsTabsAndDropsPlaceholder() {
  const {win} = makePage(undefined);
  const placeholder = activeTabId(win);
  send(win, {
    type: 'tabs_state',
    tabs: [
      snapshotEntry('t1', 'first tab', 'chat-1'),
      snapshotEntry('t2', 'second tab'),
    ],
  });
  assert.deepStrictEqual(tabBarIds(win), ['t1', 't2']);
  assert.deepStrictEqual(tabBarTitles(win), ['first tab', 'second tab']);
  assert.ok(
    !tabBarIds(win).includes(placeholder),
    'the boot placeholder is replaced by the canonical snapshot',
  );
  assert.ok(
    ['t1', 't2'].includes(activeTabId(win)),
    'a canonical tab becomes active when the placeholder goes away',
  );
}

function testSnapshotRestoresSavedSelection() {
  const {win} = makePage({chatId: 't2', drawersVersion: 3});
  send(win, {
    type: 'tabs_state',
    tabs: [snapshotEntry('t1', 'one'), snapshotEntry('t2', 'two')],
  });
  assert.strictEqual(
    activeTabId(win),
    't2',
    "this client's own saved selection is restored from the snapshot",
  );
}

function testReloadOverAFileLandsBackOnItsChat() {
  // A stacked surface: a file the user opens takes the chat's place and
  // is the active tab.  A file tab is not restored after a reload, so
  // what is persisted while one is on screen still names its chat, and
  // the composer it hides is no draft of its own.
  const stacked = w => {
    trackWindow(w);
    stubDesktop(w, false);
  };
  const snapshot = {
    type: 'tabs_state',
    tabs: [
      snapshotEntry('t1', 'one', 'chat-1'),
      snapshotEntry('t2', 'two', 'chat-2'),
    ],
  };
  const composer = win => win.document.getElementById('task-input');

  const first = buildPage({beforeScripts: stacked});
  send(first.win, snapshot);
  first.win._testApi.endLaunch();
  first.win._testApi.switchToTab('t2');
  typeInto(first.win, composer(first.win), 'draft of two');
  send(first.win, {
    type: 'fileContent',
    tabId: 't2',
    path: '/ws/notes.md',
    name: 'notes.md',
    content: '# Notes',
    version: 'v1',
  });
  const onScreen = first.win._testApi
    .openTabs()
    .find(t => t.id === activeTabId(first.win));
  assert.ok(onScreen.isContentTab, 'precondition: the file is on screen');
  first.win.dispatchEvent(new first.win.Event('pagehide'));
  const state = plain(first.getState());
  assert.strictEqual(state.chatId, 't2', "the file's chat is the selection");
  assert.deepStrictEqual(state.inputDrafts, {t2: 'draft of two'});

  const second = buildPage({initialState: state, beforeScripts: stacked});
  send(second.win, snapshot);
  assert.strictEqual(activeTabId(second.win), 't2');
  assert.strictEqual(composer(second.win).value, 'draft of two');
  second.win._testApi.endLaunch();
  second.win._testApi.switchToTab('t1');
  assert.strictEqual(
    composer(second.win).value,
    '',
    'the first chat got none of it',
  );
}

function testSnapshotFollowsTitlesOrderAndRemovals() {
  const {win} = makePage(undefined);
  send(win, {
    type: 'tabs_state',
    tabs: [
      snapshotEntry('t1', 'one'),
      snapshotEntry('t2', 'two'),
      snapshotEntry('t3', 'three'),
    ],
  });
  send(win, {
    type: 'tabs_state',
    tabs: [snapshotEntry('t3', 'three renamed'), snapshotEntry('t1', 'one')],
  });
  assert.deepStrictEqual(tabBarIds(win), ['t3', 't1']);
  assert.deepStrictEqual(tabBarTitles(win), ['three renamed', 'one']);
}

function testSnapshotClipsLongTitles() {
  const {win} = makePage(undefined);
  const long = 'x'.repeat(64);
  send(win, {type: 'tabs_state', tabs: [snapshotEntry('t1', long)]});
  const label = tabBarTitles(win)[0];
  assert.strictEqual(label, 'x'.repeat(30) + '\u2026');
}

function testActiveTabRemovalActivatesSurvivor() {
  const {win} = makePage(undefined);
  send(win, {
    type: 'tabs_state',
    tabs: [snapshotEntry('t1', 'one'), snapshotEntry('t2', 'two')],
  });
  const active = activeTabId(win);
  const survivor = active === 't1' ? 't2' : 't1';
  send(win, {
    type: 'tabs_state',
    tabs: [snapshotEntry(survivor, 'survivor')],
  });
  assert.strictEqual(activeTabId(win), survivor);
}

function testEmptySnapshotKeepsUnregisteredPlaceholder() {
  const {win, posted} = makePage(undefined);
  send(win, {
    type: 'tabs_state',
    tabs: [snapshotEntry('t1', 'one')],
  });
  posted.length = 0;
  send(win, {type: 'tabs_state', tabs: []});
  assert.strictEqual(
    tabBarIds(win).length,
    1,
    'an empty registry leaves one local placeholder so the composer ' +
      'always exists',
  );
  assert.strictEqual(
    msgsOf(posted, 'openTab').length,
    0,
    'the placeholder is NOT registered — the daemon adopts it when a ' +
      'task first runs in it',
  );
}

// --- local tab creation ----------------------------------------------------

function testCreateNewTabRegistersWithDaemon() {
  const {win, posted} = makePage(undefined);
  posted.length = 0;
  win._testApi.createNewTab();
  const opens = msgsOf(posted, 'openTab');
  assert.strictEqual(opens.length, 1, 'createNewTab announces openTab');
  assert.strictEqual(opens[0].tabId, activeTabId(win));
  const news = msgsOf(posted, 'newChat');
  assert.strictEqual(news.length, 1, 'newChat still initializes the chat');
}

function testInFlightOpenSurvivesStaleSnapshot() {
  const {win} = makePage(undefined);
  send(win, {type: 'tabs_state', tabs: [snapshotEntry('t1', 'one')]});
  win._testApi.createNewTab();
  const fresh = activeTabId(win);
  // Snapshots broadcast before the daemon processed this client's
  // openTab must not remove the brand-new local tab (a pending open
  // only expires after several unconfirming snapshots: tabsMirrorReview).
  send(win, {type: 'tabs_state', tabs: [snapshotEntry('t1', 'one')]});
  send(win, {type: 'tabs_state', tabs: [snapshotEntry('t1', 'one')]});
  assert.ok(
    tabBarIds(win).includes(fresh),
    'snapshots that predate the in-flight openTab must keep the tab',
  );
  // Once the echo lists it, the registration is complete...
  send(win, {
    type: 'tabs_state',
    tabs: [snapshotEntry('t1', 'one'), snapshotEntry(fresh, 'new chat')],
  });
  assert.deepStrictEqual(tabBarIds(win), ['t1', fresh]);
  // ...and a LATER snapshot without it (another client closed it)
  // removes it like any other tab.
  send(win, {type: 'tabs_state', tabs: [snapshotEntry('t1', 'one')]});
  assert.deepStrictEqual(tabBarIds(win), ['t1']);
}

// --- client-local tabs and per-tab state -----------------------------------

function testSubagentAndContentTabsSurviveReconcile() {
  const {win} = makePage(undefined);
  send(win, {
    type: 'tabs_state',
    tabs: [snapshotEntry('t1', 'parent', 'chat-1')],
  });
  // A live sub-agent announcement creates a derived, client-local tab.
  send(win, {
    type: 'openSubagentTab',
    tab_id: 'sub-1',
    parent_tab_id: 't1',
    description: 'sub work',
    task_id: 'task-9',
    isSubagentTab: true,
  });
  assert.deepStrictEqual(tabBarIds(win), ['t1', 'sub-1']);
  // A file opened from the chat creates a client-local content tab.
  send(win, {
    type: 'fileContent',
    path: '/w/a.txt',
    name: 'a.txt',
    content: 'x',
    tabId: 't1',
  });
  const file = win._testApi.openTabs().find(t => t.isContentTab).id;
  assert.deepStrictEqual(tabBarIds(win), ['t1', 'sub-1', file]);
  // Reconcile with a snapshot that (of course) lists neither local
  // tab: both survive, the sub-agent tab anchored after its parent.
  send(win, {
    type: 'tabs_state',
    tabs: [snapshotEntry('t2', 'other'), snapshotEntry('t1', 'parent')],
  });
  assert.deepStrictEqual(tabBarIds(win), ['t2', 't1', 'sub-1', file]);
  // Closing the parent on ANOTHER client cascades to the local
  // sub-agent tab; the file tab is no child of the chat and stays.
  send(win, {type: 'tabs_state', tabs: [snapshotEntry('t2', 'other')]});
  assert.deepStrictEqual(tabBarIds(win), ['t2', file]);
}

function testSiblingSubagentTabsKeepTheirOrderAcrossSnapshots() {
  // A run_parallel fan-out opens several sub-agent tabs behind one
  // parent.  Every tabs_state snapshot (the daemon broadcasts one on
  // any tab change on any surface) re-anchors them after the parent;
  // doing so must not shuffle siblings that are already in place.
  const {win} = makePage(undefined);
  send(win, {
    type: 'tabs_state',
    tabs: [snapshotEntry('t1', 'parent', 'chat-1')],
  });
  ['sub-1', 'sub-2', 'sub-3'].forEach((id, i) =>
    send(win, {
      type: 'openSubagentTab',
      tab_id: id,
      parent_tab_id: 't1',
      description: 'sub ' + (i + 1),
      task_id: 'task-' + (i + 1),
      isSubagentTab: true,
    }),
  );
  assert.deepStrictEqual(tabBarIds(win), ['t1', 'sub-1', 'sub-2', 'sub-3']);
  for (let i = 0; i < 2; i++) {
    send(win, {
      type: 'tabs_state',
      tabs: [snapshotEntry('t1', 'parent', 'chat-1')],
    });
    assert.deepStrictEqual(
      tabBarIds(win),
      ['t1', 'sub-1', 'sub-2', 'sub-3'],
      'snapshot ' + (i + 1) + ' must not reorder sibling sub-agent tabs',
    );
  }
}

function testPerTabComposerAndModelSurviveReconcile() {
  // Each tab keeps its own composer draft and model pick; a snapshot
  // (e.g. a rename from another client) must never clobber them.
  const {win, posted} = makePage(undefined);
  send(win, {
    type: 'tabs_state',
    tabs: [snapshotEntry('t1', 'one'), snapshotEntry('t2', 'two')],
  });
  send(win, {
    type: 'models',
    models: [
      {name: 'model-a', inp: 1, out: 1, uses: 0, vendor: 'v'},
      {name: 'model-b', inp: 1, out: 1, uses: 0, vendor: 'v'},
    ],
    selected: 'model-a',
  });
  // The user picks model-b for t2 in the picker under its text box (a
  // pick is the chat's alone; t1 keeps the default, model-a), then
  // goes back to the tab that was on screen.
  const shownFirst = activeTabId(win);
  clickTab(win, 't2');
  win.document.getElementById('model-btn').click();
  const row = Array.from(
    win.document.querySelectorAll('#model-list .model-item'),
  ).find(r => r.textContent.includes('model-b'));
  row.click();
  assert.deepStrictEqual(
    msgsOf(posted, 'selectModel').map(m => [m.tabId, m.model]),
    [['t2', 'model-b']],
  );
  clickTab(win, shownFirst);
  const inp = win.document.getElementById('task-input');
  // Type a draft into the ACTIVE tab's composer.
  const active = activeTabId(win);
  inp.value = 'my half-typed prompt';
  inp.dispatchEvent(new win.Event('input', {bubbles: true}));
  // Another client renames both tabs.
  send(win, {
    type: 'tabs_state',
    tabs: [
      snapshotEntry('t1', 'one renamed'),
      snapshotEntry('t2', 'two renamed'),
    ],
  });
  assert.strictEqual(activeTabId(win), active, 'selection is untouched');
  assert.strictEqual(
    inp.value,
    'my half-typed prompt',
    'the composer draft survives a snapshot',
  );
  assert.deepStrictEqual(tabBarTitles(win), ['one renamed', 'two renamed']);
  const modelLabel = () =>
    win.document.getElementById('model-name').textContent.replace(/\u200e/g, '');
  clickTab(win, 't2');
  assert.strictEqual(modelLabel(), 'model-b', "t2's model pick survives");
  clickTab(win, 't1');
  assert.strictEqual(modelLabel(), 'model-a', "t1 keeps the chat's model");
}

// --- daemon reconnect -------------------------------------------------------

function testReconnectResendsReadyWithCurrentTabs() {
  const {win, posted} = makePage(undefined);
  send(win, {
    type: 'tabs_state',
    tabs: [snapshotEntry('t1', 'bound tab', 'chat-7', '/w7')],
  });
  // The daemon was up (it answered the boot ready with that snapshot):
  // a later outage is a real reconnect.  A cold start -- connected:false
  // before any connected:true -- must NOT re-ready (the boot ready is
  // still queued in the host and goes out on auth).
  send(win, {type: 'daemonStatus', connected: true});
  posted.length = 0;
  send(win, {type: 'daemonStatus', connected: false});
  send(win, {type: 'daemonStatus', connected: true});
  const readies = msgsOf(posted, 'ready');
  assert.strictEqual(
    readies.length,
    1,
    'a daemon reconnect re-announces ready exactly once',
  );
  assert.deepStrictEqual(plain(readies[0].restoredTabs), [
    {tabId: 't1', chatId: 'chat-7', title: 'bound tab', workDir: '/w7'},
  ]);
  posted.length = 0;
  send(win, {type: 'daemonStatus', connected: true});
  assert.strictEqual(
    msgsOf(posted, 'ready').length,
    0,
    'a repeated connected=true without a disconnect must not re-ready',
  );
}

function testCloseTabStillAnnouncedToDaemon() {
  const {win, posted} = makePage(undefined);
  send(win, {
    type: 'tabs_state',
    tabs: [snapshotEntry('t1', 'one'), snapshotEntry('t2', 'two', 'chat-2')],
  });
  // The user leaves the idle chat t2 for a new one: "+" brings the
  // unused chat t1 on screen and retires t2, which closes its tab.
  win._testApi.switchToTab('t2');
  send(win, {type: 'status', running: false, tabId: 't2'});
  posted.length = 0;
  win.document.getElementById('new-chat-btn').click();
  const closes = msgsOf(posted, 'closeTab');
  assert.strictEqual(closes.length, 1);
  assert.strictEqual(closes[0].tabId, 't2');
  // A chat's close is not marked as the end of a sub-agent's view.
  assert.deepStrictEqual(Object.keys(closes[0]).sort(), ['ack', 'tabId', 'type']);
}

// --- the boot placeholder's live draft ------------------------------------

function testFirstSnapshotCarriesTheLiveBootDraft() {
  // The text in the composer when the first non-empty snapshot retires
  // the boot placeholder is the newest state of its draft: it follows
  // the screen to the tab taking it instead of vanishing (a fresh
  // draft) or rolling back to the copy the previous page instance
  // persisted (an edited or cleared draft).
  const fresh = makePage(undefined);
  let inp = fresh.win.document.getElementById('task-input');
  send(fresh.win, {type: 'tabs_state', tabs: []});
  typeInto(fresh.win, inp, 'my half-typed draft');
  send(fresh.win, {
    type: 'tabs_state',
    tabs: [snapshotEntry('t9', 'other chat', 'chat-9')],
  });
  assert.deepStrictEqual(tabBarIds(fresh.win), ['t9']);
  assert.strictEqual(activeTabId(fresh.win), 't9');
  assert.strictEqual(inp.value, 'my half-typed draft');

  const persisted = {chatId: 't1', inputDrafts: {t1: 'old persisted words'}};
  const edited = makePage(persisted);
  inp = edited.win.document.getElementById('task-input');
  assert.strictEqual(inp.value, 'old persisted words');
  typeInto(edited.win, inp, 'newer words');
  send(edited.win, {
    type: 'tabs_state',
    tabs: [snapshotEntry('t1', 'one', 'chat-1')],
  });
  assert.strictEqual(activeTabId(edited.win), 't1');
  assert.strictEqual(inp.value, 'newer words');

  const cleared = makePage(persisted);
  inp = cleared.win.document.getElementById('task-input');
  typeInto(cleared.win, inp, '');
  send(cleared.win, {
    type: 'tabs_state',
    tabs: [snapshotEntry('t1', 'one', 'chat-1')],
  });
  assert.strictEqual(inp.value, '', 'a deleted draft stays deleted');

  // The restored, unedited draft outlives an empty registry: the
  // placeholder keeps it, and the chat opened elsewhere later takes it.
  const late = makePage(persisted);
  inp = late.win.document.getElementById('task-input');
  send(late.win, {type: 'tabs_state', tabs: []});
  send(late.win, {
    type: 'tabs_state',
    tabs: [snapshotEntry('t9', 'other chat', 'chat-9')],
  });
  assert.strictEqual(inp.value, 'old persisted words');
  assert.deepStrictEqual(plain(persistedDrafts(late.win, late.getState)), {
    t9: 'old persisted words',
  });

  // An UNEDITED boot draft of a tab that is gone does not displace the
  // draft the surviving tab persisted for itself.
  const gone = makePage({chatId: 't1', inputDrafts: {t1: 'd1', t2: 'd2'}});
  inp = gone.win.document.getElementById('task-input');
  send(gone.win, {
    type: 'tabs_state',
    tabs: [snapshotEntry('t2', 'two', 'chat-2')],
  });
  assert.strictEqual(inp.value, 'd2');
}

function testRemoteCloseOfAnOrdinaryChatKeepsTheSuccessorsDraft() {
  // Only the boot placeholder's draft follows the screen.  An ordinary
  // registered chat closed by another surface takes its unsent draft
  // with it, as a local close does: the chat taking the screen keeps
  // its own draft, on screen and in the persisted drafts.
  const {win, getState} = makePage(undefined);
  const inp = win.document.getElementById('task-input');
  send(win, {
    type: 'tabs_state',
    tabs: [snapshotEntry('a', 'A', 'chat-a'), snapshotEntry('b', 'B', 'chat-b')],
  });
  win._testApi.switchToTab('b');
  typeInto(win, inp, 'draft belonging to B');
  win._testApi.switchToTab('a');
  typeInto(win, inp, 'draft belonging to A');
  send(win, {type: 'tabs_state', tabs: [snapshotEntry('b', 'B', 'chat-b')]});
  assert.strictEqual(activeTabId(win), 'b');
  assert.strictEqual(inp.value, 'draft belonging to B', "B keeps its own draft");
  assert.strictEqual(
    getState().inputDrafts.b,
    'draft belonging to B',
    "the persisted copy of B's draft is untouched",
  );
}

function testClosingSubagentsTextStaysOutOfTheSuccessorsDraft() {
  // A sub-agent's tab is no registry tab either, yet no placeholder:
  // closed with its parent on another surface while the user typed in
  // it (an answer to its question, or a prompt), its text replaced the
  // draft of the chat taking the screen.
  for (const asked of [true, false]) {
    const {win, getState} = makePage(undefined);
    const inp = win.document.getElementById('task-input');
    send(win, {
      type: 'tabs_state',
      tabs: [snapshotEntry('t1', 'one', 'chat-1'), snapshotEntry('t2', 'two')],
    });
    win._testApi.switchToTab('t2');
    typeInto(win, inp, 'draft of the other chat');
    send(win, {
      type: 'openSubagentTab',
      tab_id: 'sub-1',
      parent_tab_id: 't1',
      description: 'sub work',
      task_id: 'task-9',
      isSubagentTab: true,
    });
    win._testApi.switchToTab('sub-1');
    if (asked) send(win, {type: 'askUser', tabId: 'sub-1', question: 'Which?'});
    typeInto(win, inp, 'meant for the sub-agent');
    send(win, {type: 'tabs_state', tabs: [snapshotEntry('t2', 'two')]});
    assert.strictEqual(activeTabId(win), 't2');
    assert.strictEqual(inp.value, 'draft of the other chat');
    assert.deepStrictEqual(plain(persistedDrafts(win, getState)), {
      t2: 'draft of the other chat',
    });
  }
}

function testReloadBeforeTheFirstSnapshotKeepsEveryDraft() {
  // Until the daemon lists the tabs, the boot placeholder stands for
  // the chat selected before the reload.  A reload inside that window
  // persisted the placeholder alone, under an id no page sees again:
  // the other chats' drafts were gone, and the selected chat's went to
  // whichever chat the next snapshot listed first.
  const persisted = {
    chatId: 't2',
    inputDrafts: {t1: 'draft one', t2: 'draft two'},
  };
  const cases = [
    [null, persisted.inputDrafts],
    ['draft two, edited', {t1: 'draft one', t2: 'draft two, edited'}],
    ['', {t1: 'draft one'}],
  ];
  for (const [typed, drafts] of cases) {
    const first = makePage(persisted);
    const inp = first.win.document.getElementById('task-input');
    if (typed !== null) typeInto(first.win, inp, typed);
    // A sub-agent's tab persists under its own id, as ever.
    send(first.win, {
      type: 'openSubagentTab',
      tab_id: 'sub-1',
      parent_tab_id: activeTabId(first.win),
      description: 'sub work',
      task_id: 'task-9',
      isSubagentTab: true,
    });
    first.win.dispatchEvent(new first.win.Event('pagehide'));
    const state = plain(first.getState());
    assert.strictEqual(state.chatId, 't2', 'the selection is kept');
    assert.deepStrictEqual(state.inputDrafts, drafts);

    const second = makePage(state);
    send(second.win, {
      type: 'tabs_state',
      tabs: [snapshotEntry('t1', 'one', 'chat-1'), snapshotEntry('t2', 'two')],
    });
    assert.strictEqual(activeTabId(second.win), 't2');
    assert.strictEqual(
      second.win.document.getElementById('task-input').value,
      drafts.t2 || '',
    );
    assert.deepStrictEqual(
      plain(persistedDrafts(second.win, second.getState)),
      drafts,
    );
  }
}

async function testFirstSnapshotCarriesTheBootDraftsFiles() {
  // The boot draft is its text and the files attached to it.  The
  // snapshot that retired the placeholder took the text along and left
  // the files: the chips vanished, and a file still being read landed
  // in a list no composer showed.  Here the draft is files alone.
  const {win, posted} = makePage(undefined);
  pastePng(win, 'ready.png');
  await settle(() => !chipPending(win, 'ready.png'));
  pastePng(win, 'late.png');
  assert.ok(chipPending(win, 'late.png'), 'still being read');
  send(win, {type: 'tabs_state', tabs: [snapshotEntry('t9', 'other chat')]});
  assert.strictEqual(activeTabId(win), 't9');
  await settle(() => !chipPending(win, 'late.png'));
  assert.deepStrictEqual(chipNames(win), ['ready.png', 'late.png']);
  typeAndEnter(win, 'with my pictures');
  await settle(() => msgsOf(posted, 'submit').length > 0);
  const [sent] = msgsOf(posted, 'submit');
  assert.strictEqual(sent.tabId, 't9');
  assert.deepStrictEqual(
    plain(sent.attachments).map(a => a.name),
    ['ready.png', 'late.png'],
  );

  // A chat that holds files of its own keeps its whole draft: neither
  // the placeholder's files nor its text, edited since, joins them.
  const own = makePage(undefined);
  const ownInp = own.win.document.getElementById('task-input');
  const boot = activeTabId(own.win);
  own.win._testApi.createNewTab();
  const chat = activeTabId(own.win);
  typeInto(own.win, ownInp, 'own text');
  pastePng(own.win, 'own.png');
  await settle(() => !chipPending(own.win, 'own.png'));
  own.win._testApi.switchToTab(boot);
  pastePng(own.win, 'boot.png');
  await settle(() => !chipPending(own.win, 'boot.png'));
  typeInto(own.win, ownInp, 'boot text');
  send(own.win, {type: 'tabs_state', tabs: [snapshotEntry(chat, 'new chat')]});
  assert.strictEqual(activeTabId(own.win), chat);
  assert.deepStrictEqual(
    [ownInp.value, chipNames(own.win)],
    ['own text', ['own.png']],
  );
  own.win.close();
  win.close();

  // The files go where the draft's text goes.  The chat the placeholder
  // stood for is gone and the chat taking the screen keeps a draft of
  // its own: the files attached to the other text, read or still being
  // read, are no part of its prompt.  They are once the user's edit of
  // the text on screen replaces that draft, and in the chat the
  // placeholder stood for.
  const drafts = {chatId: 't1', inputDrafts: {t1: 'd1', t2: 'd2'}};
  for (const [edit, tabId, text, names] of [
    [null, 't2', 'd2', []],
    ['d1 and more', 't2', 'd1 and more', ['ready.png', 'late.png']],
    [null, 't1', 'd1', ['ready.png', 'late.png']],
  ]) {
    const page = makePage(drafts);
    const inp = page.win.document.getElementById('task-input');
    pastePng(page.win, 'ready.png');
    await settle(() => !chipPending(page.win, 'ready.png'));
    const lateRead = watchNextRead(page.win);
    pastePng(page.win, 'late.png');
    if (edit !== null) typeInto(page.win, inp, edit);
    send(page.win, {type: 'tabs_state', tabs: [snapshotEntry(tabId, 'chat')]});
    // A file left behind has no chip to wait on: the wait is its read,
    // and its file is in no prompt read or unread.
    await settle(
      () => lateRead() && (!names.length || !chipPending(page.win, 'late.png')),
    );
    assert.deepStrictEqual([inp.value, chipNames(page.win)], [text, names]);
    typeAndEnter(page.win, text);
    await settle(() => msgsOf(page.posted, 'submit').length > 0);
    const [prompt] = msgsOf(page.posted, 'submit');
    assert.deepStrictEqual(
      [prompt.tabId, plain(prompt.attachments || []).map(a => a.name)],
      [tabId, names],
    );
    page.win.close();
  }
}

// --- a chat closing under the content tab it opened --------------------------

function openRunningChatFile(win) {
  send(win, {
    type: 'tabs_state',
    tabs: [snapshotEntry('ta', 'A', 'chat-a'), snapshotEntry('tb', 'B', 'chat-b')],
  });
  win._testApi.switchToTab('ta');
  win._testApi.hideWelcome();
  send(win, {type: 'status', running: true, tabId: 'ta', attached: true});
  send(win, {
    type: 'fileContent',
    path: '/w/a.txt',
    name: 'a.txt',
    content: 'x',
    tabId: 'ta',
  });
  const file = win._testApi.openTabs().find(t => t.isContentTab);
  assert.strictEqual(activeTabId(win), file.id, 'the file took the screen');
  const stop = win.document.getElementById('stop-btn');
  assert.strictEqual(stop.style.display, 'flex', 'Stop mirrors the owner');
  return {file, stop, status: win.document.getElementById('status-text')};
}

function assertRunCleared(win, shown) {
  assert.strictEqual(activeTabId(win), shown.file.id, 'the file stays shown');
  assert.strictEqual(shown.stop.style.display, 'none', 'no Stop for a gone chat');
  assert.strictEqual(shown.status.textContent, 'Ready');
  assert.ok(!win.document.querySelector('.spinner'), 'no spinner either');
}

function testChatClosedElsewhereUnderItsFileClearsTheRun() {
  // Stacked layout: chat A runs, its file is on screen.  A closed on
  // another surface arrives as a snapshot without it; the surface
  // under the file (timer, spinner, Stop) belonged to A and is blanked,
  // as a local close of the shown chat is.
  const {win} = makePage(undefined);
  const shown = openRunningChatFile(win);
  send(win, {type: 'tabs_state', tabs: [snapshotEntry('tb', 'B', 'chat-b')]});
  assert.deepStrictEqual(tabBarIds(win), ['tb', shown.file.id]);
  assertRunCleared(win, shown);
}

function testChatClosedLocallyUnderItsFileClearsTheRun() {
  // The same for a chat the page closes itself: the daemon refused to
  // register it.
  const {win} = makePage(undefined);
  const shown = openRunningChatFile(win);
  send(win, {type: 'openTabRejected', tabId: 'ta'});
  assert.deepStrictEqual(tabBarIds(win), ['tb', shown.file.id]);
  assertRunCleared(win, shown);
}

const tests = [
  testReadyIgnoresStaleLocalTabSet,
  testReadyWithoutLegacyStateSendsEmptyRestoredTabs,
  testTabsAreNoLongerPersistedLocally,
  testSnapshotAdoptsTabsAndDropsPlaceholder,
  testSnapshotRestoresSavedSelection,
  testReloadOverAFileLandsBackOnItsChat,
  testSnapshotFollowsTitlesOrderAndRemovals,
  testSnapshotClipsLongTitles,
  testActiveTabRemovalActivatesSurvivor,
  testEmptySnapshotKeepsUnregisteredPlaceholder,
  testCreateNewTabRegistersWithDaemon,
  testInFlightOpenSurvivesStaleSnapshot,
  testSubagentAndContentTabsSurviveReconcile,
  testSiblingSubagentTabsKeepTheirOrderAcrossSnapshots,
  testPerTabComposerAndModelSurviveReconcile,
  testReconnectResendsReadyWithCurrentTabs,
  testCloseTabStillAnnouncedToDaemon,
  testFirstSnapshotCarriesTheLiveBootDraft,
  testRemoteCloseOfAnOrdinaryChatKeepsTheSuccessorsDraft,
  testClosingSubagentsTextStaysOutOfTheSuccessorsDraft,
  testReloadBeforeTheFirstSnapshotKeepsEveryDraft,
  testChatClosedElsewhereUnderItsFileClearsTheRun,
  testChatClosedLocallyUnderItsFileClearsTheRun,
];

runTests(tests.map(fn => [fn.name, fn]));

// The one test that waits for files to be read runs after the
// synchronous ones (runTests awaits nothing).
testFirstSnapshotCarriesTheBootDraftsFiles().then(
  () => console.log('ok - testFirstSnapshotCarriesTheBootDraftsFiles'),
  err => {
    console.log('not ok - testFirstSnapshotCarriesTheBootDraftsFiles');
    console.log(err && err.stack ? err.stack : String(err));
    process.exit(1);
  },
);
