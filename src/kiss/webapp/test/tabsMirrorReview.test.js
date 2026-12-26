// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// End-to-end (JSDOM) tests for the tab-mirroring review fixes:
//  [5] a cap-rejected `openTab` is answered with `openTabRejected`,
//      which drops the local pending tab, and pending ids that no
//      snapshot ever confirms expire instead of staying immune.
//
// What a reconnect does to an open the transport still owes (held
// behind a batch awaiting its `pong`, sent again after a connection
// died) is tested in Chromium over a real WebSocket:
// src/kiss/tests/webapp/test_tabs_reconnect_handshake_live.py.

'use strict';

const assert = require('assert');
const harness = require('./simplify2_harness');
const {trackWindow, runTests} = require('./workdir_helpers');
const {send, tabIds: openTabIds} = harness;
const {historyRows, makeRow} = require('./history_helpers');

/** A chat page, closed by the runner once its test ends. */
function makePage() {
  const page = harness.makePage();
  trackWindow(page.win);
  return page;
}

const {ofType: msgsOf, snapshotEntry} = harness;

// --- [5] rejected openTab + pending expiry ---------------------------------

function testOpenTabRejectedDropsLocalPendingTab() {
  const {win, posted} = makePage();
  send(win, {type: 'tabs_state', tabs: [snapshotEntry('t1', 'one')]});
  win._testApi.createNewTab();
  const opens = msgsOf(posted, 'openTab');
  assert.strictEqual(opens.length, 1);
  const newId = opens[0].tabId;
  assert.ok(openTabIds(win).includes(newId));
  const closesBefore = msgsOf(posted, 'closeTab').length;

  send(win, {type: 'openTabRejected', tabId: newId});

  assert.ok(
    !openTabIds(win).includes(newId),
    'a rejected openTab left a permanently local tab no other ' +
      'client will ever see',
  );
  assert.strictEqual(
    msgsOf(posted, 'closeTab').length,
    closesBefore,
    'dropping a rejected tab must not echo closeTab to the daemon',
  );
  assert.deepStrictEqual(openTabIds(win), ['t1']);
}

function testOpenTabRejectedForLastTabKeepsLocalPlaceholder() {
  // Rejecting the ONLY tab must not close the composer (and must not
  // re-register in a loop): the tab stays as a local placeholder.
  const {win, posted} = makePage();
  send(win, {type: 'tabs_state', tabs: [snapshotEntry('t1', 'one')]});
  win._testApi.createNewTab();
  const newId = msgsOf(posted, 'openTab')[0].tabId;
  // The registry tab disappears (another client closed it) leaving
  // only the pending local tab...
  send(win, {type: 'tabs_state', tabs: []});
  assert.deepStrictEqual(openTabIds(win), [newId]);
  const opensBefore = msgsOf(posted, 'openTab').length;

  send(win, {type: 'openTabRejected', tabId: newId});

  assert.strictEqual(
    openTabIds(win).length,
    1,
    'rejecting the last tab must keep one local placeholder',
  );
  assert.strictEqual(
    msgsOf(posted, 'openTab').length,
    opensBefore,
    'a rejection must not trigger another openTab (registration loop)',
  );
  // Later empty snapshots keep sparing it, as they spare any placeholder.
  send(win, {type: 'tabs_state', tabs: []});
  assert.deepStrictEqual(
    openTabIds(win),
    [newId],
    'the rejected sole tab is the placeholder an empty registry spares',
  );
}

function testUnconfirmedPendingOpenExpiresAfterSnapshots() {
  // Against a daemon that echoes no acknowledgments (its snapshots
  // carry no `acks`), a pending openTab the daemon never confirms must
  // stop shielding the local tab after a few snapshots, so the client
  // converges back to the canonical tab set instead of keeping a ghost
  // tab forever.  A daemon that echoes them is pinned below (A18-1).
  const {win, posted} = makePage();
  send(win, {type: 'tabs_state', tabs: [snapshotEntry('t1', 'one')]});
  win._testApi.createNewTab();
  const newId = msgsOf(posted, 'openTab')[0].tabId;

  send(win, {type: 'tabs_state', tabs: [snapshotEntry('t1', 'one')]});
  assert.ok(
    openTabIds(win).includes(newId),
    'an in-flight openTab must survive the first stale snapshot',
  );
  send(win, {type: 'tabs_state', tabs: [snapshotEntry('t1', 'one')]});
  send(win, {type: 'tabs_state', tabs: [snapshotEntry('t1', 'one')]});

  assert.ok(
    !openTabIds(win).includes(newId),
    'a pending openTab no snapshot ever confirmed must expire — the ' +
      'tab stayed snapshot-immune forever',
  );
  assert.deepStrictEqual(openTabIds(win), ['t1']);
}

// Two stale snapshots then the echo adopting the tab (expiry only
// applies to ids that never get confirmed) is pinned by
// tabsMirror.test.js::testInFlightOpenSurvivesStaleSnapshot.

// 2026-11-05 A18-1: the daemon echoes the `ack` token of an `openTab` in
// the `acks` of the first snapshot taken after it processed the command.
// Snapshots other activity publishes meanwhile (every one carrying an
// `acks` list that names no token of ours) are no acknowledgment,
// however many: the pending open keeps shielding the tab and its draft.
// The acknowledging snapshot settles it: the tab is listed (opened) or
// not (the open was rejected, dropped or the tab closed meanwhile).
function testPendingOpenWaitsForItsAcknowledgment() {
  const {win, posted} = makePage();
  const stale = () => ({
    type: 'tabs_state',
    tabs: [snapshotEntry('t1', 'one')],
    acks: ['someone-else'],
  });
  send(win, stale());
  win._testApi.createNewTab();
  const open = msgsOf(posted, 'openTab')[0];
  assert.ok(open.ack, 'openTab carries an ack token for the daemon to echo');
  const newId = open.tabId;
  win.document.getElementById('task-input').value = 'typed while opening';

  for (let i = 0; i < 5; i++) send(win, stale());
  assert.ok(
    openTabIds(win).includes(newId),
    'REGRESSION: unrelated snapshots retired the pending open and ' +
      'dropped the brand-new tab',
  );
  assert.strictEqual(
    win.document.getElementById('task-input').value,
    'typed while opening',
    'the draft typed into the new tab survives the stale snapshots',
  );

  // The acknowledging snapshot lists the tab: registered for good; a
  // later snapshot without it is another client's close, as usual.
  send(win, {
    type: 'tabs_state',
    tabs: [snapshotEntry('t1', 'one'), snapshotEntry(newId, 'new chat')],
    acks: [open.ack],
  });
  assert.deepStrictEqual(openTabIds(win), ['t1', newId]);
  send(win, {type: 'tabs_state', tabs: [snapshotEntry('t1', 'one')], acks: []});
  assert.deepStrictEqual(openTabIds(win), ['t1']);

  // A second open whose acknowledging snapshot OMITS the tab: the
  // daemon processed the open and the tab is not there (dropped, or
  // closed meanwhile), so the shield lifts and the tab goes.
  win._testApi.createNewTab();
  const open2 = msgsOf(posted, 'openTab')[1];
  assert.notStrictEqual(open2.ack, open.ack, 'tokens are unique per command');
  send(win, stale());
  assert.ok(openTabIds(win).includes(open2.tabId), 'still shielded');
  send(win, {
    type: 'tabs_state',
    tabs: [snapshotEntry('t1', 'one')],
    acks: [open2.ack],
  });
  assert.deepStrictEqual(
    openTabIds(win),
    ['t1'],
    'the acknowledging snapshot that omits the tab retires the open',
  );
}

// A tab opened and closed here before the daemon answered either: a
// snapshot taken before the open omits the tab and answers neither
// command, so it says nothing of the close, and the open's answer,
// which still lists the tab, must not bring it back.  The close's
// answer settles it.
function testCloseOfAnUnansweredOpenOutlivesAnOlderSnapshot() {
  const {win, posted} = makePage();
  const root = snapshotEntry('t1', 'one', 'chat-1');
  send(win, {type: 'tabs_state', tabs: [root], acks: []});
  win.document.getElementById('new-chat-btn').click();
  const open = msgsOf(posted, 'openTab')[0];
  // Back to chat-1 from its history row: the new chat, unused, closes.
  send(win, {
    type: 'history',
    offset: 0,
    generation: 0,
    sessions: [makeRow({id: 'chat-1', task_id: '1', title: 'one', has_events: true})],
  });
  historyRows(win)[0].click();
  const close = msgsOf(posted, 'closeTab').pop();
  assert.strictEqual(close.tabId, open.tabId);
  send(win, {type: 'tabs_state', tabs: [root], acks: []});
  send(win, {
    type: 'tabs_state',
    tabs: [root, snapshotEntry(open.tabId, 'new chat')],
    acks: [open.ack],
  });
  assert.deepStrictEqual(openTabIds(win), ['t1'], 'the closed tab stays closed');
  send(win, {type: 'tabs_state', tabs: [root], acks: [close.ack]});
  assert.deepStrictEqual(openTabIds(win), ['t1']);
}

// A18-1: an open the daemon had not acknowledged when the connection
// dropped is not announced again on reconnect.  A lost acknowledgment
// is no lost open: the daemon may have processed it, and the user may
// have closed the tab on another surface meanwhile -- a second
// `openTab` of that id is a new open to the daemon (TabRegistry.open_tab
// registers any absent id), which would bring the closed tab back on
// every surface.  The reconnect's `ready` snapshot is authoritative
// for opens as for closes: a tab it lists is kept, draft and all; one
// it omits is gone, as a lost open is in any case.  An open the
// transport still owes is different (round 3): the `daemonStatus` of
// the reconnect names the frames the transport has not had delivered
// yet (`unconfirmed`: the batch it just flushed, re-sent on the next
// connection if this one dies before its `pong`, and the frames held
// back behind it), and the shield of an open among them holds until
// the daemon answers it, through the snapshots other surfaces publish
// meanwhile and through every reconnect it is still owed at.  Here the
// recording transport plays the shim: the `daemonStatus` it sends
// carries what the real one would.
function testUnacknowledgedOpenIsNotReannouncedAfterReconnect() {
  const a = makePage();
  const b = makePage();
  const root = snapshotEntry('t1', 'one');
  for (const p of [a, b]) {
    send(p.win, {type: 'tabs_state', tabs: [root], acks: []});
    send(p.win, {type: 'daemonStatus', connected: true});
  }
  a.win._testApi.createNewTab();
  const open = msgsOf(a.posted, 'openTab')[0];
  const fresh = snapshotEntry(open.tabId, open.title);
  // The daemon processed the open: its acknowledging snapshot reaches
  // B, but A's connection drops first.  The shared tab is then closed
  // on another surface: B's next snapshot omits it.
  send(b.win, {type: 'tabs_state', tabs: [root, fresh], acks: [open.ack]});
  assert.deepStrictEqual(openTabIds(b.win), ['t1', open.tabId]);
  send(a.win, {type: 'daemonStatus', connected: false});
  send(b.win, {type: 'tabs_state', tabs: [root], acks: []});
  assert.deepStrictEqual(openTabIds(b.win), ['t1']);
  // A reconnects: `ready` goes out, the open does not.
  a.posted.length = 0;
  send(a.win, {type: 'daemonStatus', connected: true});
  assert.strictEqual(
    msgsOf(a.posted, 'ready').length,
    1,
    'reconnect re-readies',
  );
  assert.deepStrictEqual(
    msgsOf(a.posted, 'openTab'),
    [],
    'REGRESSION: the reconnect announced the open again, which brings ' +
      'back on every surface the tab the user closed on another one',
  );
  // The `ready` reply omits the tab: it is gone here too.
  send(a.win, {type: 'tabs_state', tabs: [root], acks: []});
  assert.deepStrictEqual(openTabIds(a.win), ['t1'], 'the ready snapshot rules');

  // An open the daemon processed and nobody closed: the `ready` reply
  // lists the tab, which is kept with its draft, and no `openTab` is
  // sent for it either.
  a.win._testApi.createNewTab();
  const open2 = msgsOf(a.posted, 'openTab')[0];
  a.win.document.getElementById('task-input').value = 'draft';
  a.posted.length = 0;
  send(a.win, {type: 'daemonStatus', connected: false});
  send(a.win, {type: 'daemonStatus', connected: true});
  assert.deepStrictEqual(msgsOf(a.posted, 'openTab'), []);
  send(a.win, {
    type: 'tabs_state',
    tabs: [root, snapshotEntry(open2.tabId, open2.title)],
    acks: [],
  });
  assert.deepStrictEqual(openTabIds(a.win), ['t1', open2.tabId]);
  assert.strictEqual(
    a.win.document.getElementById('task-input').value,
    'draft',
  );

  // A tab opened while the daemon was down: its `openTab` is on its
  // way once the connection is back, so the snapshots that arrive
  // before the daemon answers it (other surfaces re-readying after
  // the same outage) must not drop the tab and what was typed into it.
  send(a.win, {type: 'daemonStatus', connected: false});
  a.win._testApi.createNewTab();
  const open3 = msgsOf(a.posted, 'openTab').pop();
  a.win.document.getElementById('task-input').value = 'typed offline';
  a.posted.length = 0;
  // (An entry that is no command is skipped.)
  send(a.win, {
    type: 'daemonStatus',
    connected: true,
    unconfirmed: [null, open3],
  });
  assert.deepStrictEqual(
    msgsOf(a.posted, 'openTab'),
    [],
    'not announced twice',
  );
  const listed = [root, snapshotEntry(open2.tabId, open2.title)];
  send(a.win, {type: 'tabs_state', tabs: listed, acks: ['someone-else']});
  send(a.win, {type: 'tabs_state', tabs: listed, acks: []});
  assert.deepStrictEqual(
    openTabIds(a.win),
    ['t1', open2.tabId, open3.tabId],
    'REGRESSION: the reconnect dropped the tab opened during the outage ' +
      'before the daemon could answer its open',
  );
  assert.strictEqual(
    a.win.document.getElementById('task-input').value,
    'typed offline',
  );
  send(a.win, {
    type: 'tabs_state',
    tabs: listed.concat(snapshotEntry(open3.tabId, open3.title)),
    acks: [open3.ack],
  });
  assert.deepStrictEqual(openTabIds(a.win), ['t1', open2.tabId, open3.tabId]);

  // Opened during an outage, still owed when the next connection is
  // lost too (the transport re-sends its batch on the one after): the
  // shield holds across that reconnect as well, until the daemon's
  // answer -- which, the tab having been closed on another surface
  // meanwhile, acknowledges the open without listing it.
  const listed3 = listed.concat(snapshotEntry(open3.tabId, open3.title));
  send(a.win, {type: 'daemonStatus', connected: false});
  a.win._testApi.createNewTab();
  const open4 = msgsOf(a.posted, 'openTab').pop();
  a.win.document.getElementById('task-input').value = 'typed offline too';
  send(a.win, {type: 'daemonStatus', connected: true, unconfirmed: [open4]});
  send(a.win, {type: 'tabs_state', tabs: listed3, acks: []});
  assert.ok(openTabIds(a.win).includes(open4.tabId), 'shielded once');
  a.posted.length = 0;
  send(a.win, {type: 'daemonStatus', connected: false});
  send(a.win, {type: 'daemonStatus', connected: true, unconfirmed: [open4]});
  assert.deepStrictEqual(msgsOf(a.posted, 'openTab'), [], 'never re-sent');
  send(a.win, {type: 'tabs_state', tabs: listed3, acks: ['someone-else']});
  assert.deepStrictEqual(
    openTabIds(a.win),
    ['t1', open2.tabId, open3.tabId, open4.tabId],
    'REGRESSION: the second reconnect dropped a tab whose open the ' +
      'transport still owes, and what was typed into it',
  );
  assert.strictEqual(
    a.win.document.getElementById('task-input').value,
    'typed offline too',
  );
  send(a.win, {type: 'tabs_state', tabs: listed3, acks: [open4.ack]});
  assert.deepStrictEqual(
    openTabIds(a.win),
    ['t1', open2.tabId, open3.tabId],
    'the acknowledging snapshot rules: the tab closed elsewhere is gone',
  );

  // Opened during an outage and delivered on the reconnect (the batch
  // was confirmed; only the answer was lost with the connection): the
  // next reconnect owes nothing for it, so the `ready` reply settles
  // it like any other open, and no ghost tab is shielded for ever.
  send(a.win, {type: 'daemonStatus', connected: false});
  a.win._testApi.createNewTab();
  const open5 = msgsOf(a.posted, 'openTab').pop();
  send(a.win, {type: 'daemonStatus', connected: true, unconfirmed: [open5]});
  send(a.win, {type: 'tabs_state', tabs: listed3, acks: []});
  assert.ok(openTabIds(a.win).includes(open5.tabId), 'shielded while owed');
  send(a.win, {type: 'daemonStatus', connected: false});
  send(a.win, {type: 'daemonStatus', connected: true, unconfirmed: []});
  send(a.win, {type: 'tabs_state', tabs: listed3, acks: []});
  assert.deepStrictEqual(
    openTabIds(a.win),
    ['t1', open2.tabId, open3.tabId],
    'REGRESSION: an open the transport delivered and the daemon never ' +
      'listed keeps shielding a tab no other surface has',
  );
}

// Audit 2026-11-11 (W1): the same verdict from an EMPTY registry.  An
// empty snapshot spares the local placeholder it never listed, but a
// tab this page announced is the registry's to keep or drop: opens the
// daemon answered without listing them (every tab was closed on another
// surface during the outage) must not survive as tabs no other surface
// has.  One unannounced placeholder takes their place, and a tab the
// daemon REJECTED as the page's only chat is that placeholder again.
function testAnsweredOpensDoNotSurviveAnEmptyRegistry() {
  const {win, posted} = makePage();
  send(win, {type: 'daemonStatus', connected: true});
  send(win, {type: 'tabs_state', tabs: [snapshotEntry('t1', 'one')], acks: []});
  win._testApi.createNewTab();
  win._testApi.createNewTab();
  const opens = msgsOf(posted, 'openTab');
  assert.strictEqual(opens.length, 2, 'setup: two opens announced');
  // Both opens were delivered; their snapshots were lost with the
  // connection, and another surface closed every tab meanwhile.
  send(win, {type: 'daemonStatus', connected: false});
  send(win, {type: 'daemonStatus', connected: true, unconfirmed: []});
  send(win, {type: 'tabs_state', tabs: [], acks: opens.map(o => o.ack)});
  const ids = openTabIds(win);
  assert.strictEqual(
    ids.length,
    1,
    'BUG: tabs closed elsewhere survive an empty registry: ' + ids,
  );
  assert.ok(
    !opens.some(o => o.tabId === ids[0]),
    'the survivor is a fresh, unannounced placeholder',
  );
  assert.strictEqual(
    msgsOf(posted, 'openTab').length,
    2,
    'the placeholder is not announced',
  );
}

const tests = [
  testOpenTabRejectedDropsLocalPendingTab,
  testOpenTabRejectedForLastTabKeepsLocalPlaceholder,
  testUnconfirmedPendingOpenExpiresAfterSnapshots,
  testPendingOpenWaitsForItsAcknowledgment,
  testCloseOfAnUnansweredOpenOutlivesAnOlderSnapshot,
  testUnacknowledgedOpenIsNotReannouncedAfterReconnect,
  testAnsweredOpensDoNotSurviveAnEmptyRegistry,
];

runTests(tests.map(fn => [fn.name, fn]));
