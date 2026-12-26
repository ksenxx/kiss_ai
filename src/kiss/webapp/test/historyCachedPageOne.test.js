// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

'use strict';

// End-to-end tests of the CHATS panel's first paint over a slow link.
//
// A page used to show its placeholder until the first `history` reply,
// which on a slow connection queues behind whatever the `ready`
// fan-out sends first; and that first reply was thrown away on every
// fresh page: the `machines` reply of the fan-out relabels a machine
// the page did not know yet, and the relabel opened a new generation
// of the request.  Now the page paints the page one the previous
// visit left in localStorage before its first request goes out (the
// reply replaces or keeps it), a relabel while page one is in flight
// leaves the flight alone (its reply renders with the labels), and
// page one of the plain view is written back for the next load.
// A list that groups by project (the default) paints the kept rows
// when the daemon has listed its projects, whatever the last visit
// knew of them: painted before, the rows would be pushed down by the
// panels of the projects.
//
// The page kept is its user's own.  A browser's storage outlives a
// sign-in, and several people may sign in to one machine from one
// browser: the page one is kept with a tag of the sign-in it was
// listed for (the remote password or session token the daemon let the
// page's connection in with, never a copy of it, and not what another
// tab has stored since), painted for that sign-in alone and dropped
// when that sign-in is over.  The rows on screen are that sign-in's
// as well, painted from the kept page or listed by the daemon: they
// go when it ends, when the daemon refuses it and when the page is
// let in with another.  Those tests run on the real transport, whose
// sign-in and `daemonStatus` they depend on.

const assert = require('assert');
const {makePage, send, fakeMatchMedia, ofType} = require('./simplify2_harness');
const {
  machineSession: session,
  groupedSession,
  lastGetHistory,
  rowTitles,
  freezeClock,
} = require('./history_helpers');
const {PAPER, press} = require('./historyProjects_helpers');
const {
  AUTH_MODAL,
  newDom,
  loadPageScripts,
  readShimJs,
  installFakeWebSocket,
  waitForSocket,
  unlock,
  frames,
  settle,
} = require('./transport_page_helpers');

const CACHE_KEY = 'sorcar-history-page1';
const FROZEN_NOW_MS = 1_700_500_000_000;
// The daemon's word that it has no project, for which the kept rows
// of a list that groups by project wait.
const NO_PROJECTS = {type: 'projects', projects: [], chatProjects: {}};
// What a browser stores whose list groups by chat, and for the flat
// list: neither has a panel of a project, and both paint the kept
// rows at boot.
const BY_CHAT = {'kissSorcar.historyByProject': '0'};
const FLAT = {'kissSorcar.historyLegacyView': '1'};
// Where media/transport.js keeps what the daemon last let this browser
// in with: the owner's remote password or a user's session token.
const SIGN_IN_KEY = 'sorcar-remote-pwd';

const ALICES = [session(5, 'alice plan'), session(6, 'alice notes')];
const ALICES_ROWS = ['alice notes', 'alice plan'];
const BOBS = [session(7, 'bob draft')];
// Two tasks of one chat: the list shows them in the chat's panel,
// whose title can be retyped, or under the project the chat is in.
const ALICES_CHAT = [
  groupedSession('c1', 11, 2000),
  groupedSession('c1', 10, 1000),
];

const CACHED = [session(1, 'old local'), session(2, 'old box task', 'box')];
const FRESH = [session(3, 'new local'), session(4, 'new box task', 'box')];

/** The distinct texts of the machine chips that match *selector*. */
function chipTexts(win, selector) {
  return Array.from(
    new Set(
      Array.from(
        win.document.querySelectorAll('#history-list ' + selector),
      ).map(el => el.textContent),
    ),
  );
}

// The labels on the chips of the other machines' rows...
function chips(win) {
  return chipTexts(
    win,
    '.sidebar-item-machine:not(.sidebar-item-machine-local)',
  );
}

// ...and what the rows that ran here call this daemon's machine.
function localChips(win) {
  return chipTexts(win, '.sidebar-item-machine-local');
}

function reply(generation, sessions, extra) {
  return Object.assign(
    {type: 'history', sessions, offset: 0, generation, machineLabels: {}},
    extra || {},
  );
}

/**
 * A desktop-width page (the sidebar opens itself at boot, as on a
 * laptop) whose storage holds `cached` as the last page one, and
 * `view` (BY_CHAT, FLAT) where the list does not group by project.
 */
function openDesktopPage(cached, view) {
  return makePage({
    beforeScripts: win => {
      fakeMatchMedia(win, true);
      // Page one's 30 s stall bound must not end a flight mid-test.
      freezeClock(win, FROZEN_NOW_MS);
      if (cached) win.localStorage.setItem(CACHE_KEY, JSON.stringify(cached));
      Object.keys(view || {}).forEach(key => {
        win.localStorage.setItem(key, view[key]);
      });
    },
  });
}

function testCachedRowsPaintBeforeTheFirstReply() {
  const {win, posted} = openDesktopPage({
    sessions: CACHED,
    machineLabels: {box: 'The box'},
  });
  // The list groups by project: nothing is painted until the daemon
  // has listed its projects.
  assert.deepStrictEqual(rowTitles(win), [], 'not before the projects');
  send(win, NO_PROJECTS);
  // Painted before the daemon's first page: the rows, with the
  // machine chip labelled as the cached reply labelled it.
  assert.deepStrictEqual(rowTitles(win), ['old box task', 'old local']);
  assert.deepStrictEqual(chips(win), ['The box']);
  // One page-one request went out, and no page two from cached rows.
  const reqs = ofType(posted, 'getHistory');
  assert.strictEqual(reqs.length, 1, 'exactly one request at boot');
  assert.strictEqual(reqs[0].offset, 0);
  // The daemon's reply replaces the cached rows and is kept for the
  // next load.
  send(win, reply(reqs[0].generation, FRESH, {machineLabels: {box: 'Box'}}));
  assert.deepStrictEqual(rowTitles(win), ['new box task', 'new local']);
  assert.deepStrictEqual(chips(win), ['Box']);
  const kept = JSON.parse(win.localStorage.getItem(CACHE_KEY));
  assert.deepStrictEqual(
    kept.sessions.map(s => s.title),
    ['new local', 'new box task'],
  );
  assert.deepStrictEqual(kept.machineLabels, {box: 'Box'});
  assert.strictEqual(ofType(posted, 'getHistory').length, 1, 'no refetch');
  win.close();
  console.log('  ok - cached rows paint before the first reply');
}

function testAListWithoutProjectPanelsPaintsAtBoot() {
  for (const view of [BY_CHAT, FLAT]) {
    const {win} = openDesktopPage({sessions: CACHED, machineLabels: {}}, view);
    // Before the daemon said anything.
    assert.deepStrictEqual(
      rowTitles(win),
      ['old box task', 'old local'],
      Object.keys(view)[0],
    );
    win.close();
  }
  console.log('  ok - a list without project panels paints the cached rows at boot');
}

// A row that ran here cannot name its machine before the daemon has:
// the daemon's first word names the cached rows, whichever reply
// carries it (a history reply's own name is the next test's).
function testTheDaemonsNameReachesTheCachedRows() {
  const namings = [
    {type: 'configData', config: {}, machine: 'myhost'},
    {
      type: 'machines',
      machines: [
        {name: 'myhost', local: true, status: 'reachable'},
        {name: 'box', label: 'The box', status: 'reachable'},
      ],
    },
  ];
  for (const naming of namings) {
    const {win} = openDesktopPage({
      sessions: CACHED,
      machineLabels: {box: 'The box'},
    });
    send(win, NO_PROJECTS);
    assert.deepStrictEqual(localChips(win), ['this machine']);
    send(win, naming);
    assert.deepStrictEqual(localChips(win), ['myhost'], naming.type);
    assert.deepStrictEqual(chips(win), ['The box'], naming.type);
    win.close();
  }
  console.log("  ok - the daemon's name reaches the cached rows");
}

function testAReplyEqualToTheCacheKeepsTheRows() {
  const {win, posted} = openDesktopPage({sessions: CACHED, machineLabels: {}});
  send(win, NO_PROJECTS);
  const before = Array.from(
    win.document.querySelectorAll('#history-list .sidebar-item'),
  );
  assert.strictEqual(before.length, 2);
  send(
    win,
    reply(lastGetHistory(posted).generation, CACHED, {localMachine: 'myhost'}),
  );
  const after = Array.from(
    win.document.querySelectorAll('#history-list .sidebar-item'),
  );
  // The very same nodes, not equal-looking replacements (a deep compare
  // of jsdom elements cannot tell a rebuilt row from the kept one).
  assert.strictEqual(after.length, before.length, 'the same number of rows');
  before.forEach((row, i) => {
    assert.strictEqual(after[i], row, `row ${i} is the same node`);
    assert.ok(row.isConnected, `row ${i} is still in the document`);
  });
  // The kept rows learn the daemon's name from the reply.
  assert.deepStrictEqual(localChips(win), ['myhost']);
  win.close();
  console.log('  ok - a reply equal to the cache keeps the rows');
}

function testTheFirstRequestAsksForAsManyRowsAsTheLastVisitHeld() {
  const rows = (first, count) =>
    Array.from({length: count}, (_, i) => session(first - i, 'task ' + (first - i)));
  const {win, posted} = openDesktopPage({
    sessions: rows(900, 200),
    machineLabels: {},
  });
  // The rows that filled the panel last time are asked for at once,
  // while they wait for the daemon's projects.
  const boot = ofType(posted, 'getHistory');
  assert.deepStrictEqual(boot.map(r => [r.offset, r.limit]), [[0, 200]]);
  send(win, reply(boot[0].generation, rows(900, 200), {limit: 200}));
  // The user scrolled a page further: a refresh asks for all the rows
  // held, and the first 200 of them are kept for the next load.
  send(win, reply(boot[0].generation, rows(700, 50), {offset: 200, limit: 50}));
  send(win, {type: 'tasks_updated'});
  const refresh = lastGetHistory(posted);
  assert.deepStrictEqual([refresh.offset, refresh.limit], [0, 250]);
  send(win, reply(refresh.generation, rows(900, 250), {limit: 250}));
  const kept = JSON.parse(win.localStorage.getItem(CACHE_KEY)).sessions;
  assert.deepStrictEqual(
    [kept.length, kept[0].title, kept[199].title],
    [200, 'task 900', 'task 701'],
  );
  win.close();
  console.log('  ok - the first request asks for as many rows as the last visit held');
}

function testNothingIsPaintedWithoutACacheOrOverAFilteredView() {
  const {win, posted} = openDesktopPage(null);
  assert.deepStrictEqual(rowTitles(win), [], 'no cache, no rows');
  assert.strictEqual(ofType(posted, 'getHistory').length, 1);
  // An empty page one is remembered: a list the user emptied is not
  // painted back from an older visit.
  send(win, reply(lastGetHistory(posted).generation, []));
  assert.deepStrictEqual(JSON.parse(win.localStorage.getItem(CACHE_KEY)), {
    sessions: [],
    machineLabels: {},
  });
  // A search's reply is not the plain view: the cache keeps the empty page.
  const search = win.document.getElementById('history-search');
  search.value = 'box';
  search.dispatchEvent(new win.Event('input', {bubbles: true}));
  const searchReq = lastGetHistory(posted);
  assert.strictEqual(searchReq.query, 'box');
  send(win, reply(searchReq.generation, FRESH.slice(1)));
  assert.deepStrictEqual(rowTitles(win), ['new box task']);
  assert.deepStrictEqual(
    JSON.parse(win.localStorage.getItem(CACHE_KEY)).sessions,
    [],
  );
  win.close();
  console.log('  ok - no paint without a cache; a filtered reply is not kept');
}

/**
 * A phone-width page (the sidebar opens from the burger) whose storage
 * holds CACHED as the last page one, with `query` typed in the search.
 * The daemon has listed its projects by then: the kept rows wait for
 * nothing.
 */
function openPhonePageSearching(query) {
  const page = makePage({
    beforeScripts: win => {
      fakeMatchMedia(win, false);
      freezeClock(win, FROZEN_NOW_MS);
      win.localStorage.setItem(
        CACHE_KEY,
        JSON.stringify({sessions: CACHED, machineLabels: {}}),
      );
    },
  });
  send(page.win, NO_PROJECTS);
  typeSearch(page.win, query);
  return page;
}

function typeSearch(win, query) {
  const search = win.document.getElementById('history-search');
  search.value = query;
  search.dispatchEvent(new win.Event('input', {bubbles: true}));
}

function openDrawer(win) {
  win.document.getElementById('menu-btn').click();
  assert.ok(win.document.getElementById('sidebar').classList.contains('open'));
}

function testACacheIsNotPaintedOverRowsOrIntoAFilteredView() {
  // Opening the sidebar paints no cache into a filtered view...
  let {win, posted} = openPhonePageSearching('box');
  const asked = ofType(posted, 'getHistory').length;
  openDrawer(win);
  assert.deepStrictEqual(rowTitles(win), [], 'a filtered view paints no cache');
  assert.ok(ofType(posted, 'getHistory').length > asked, 'the drawer asks for rows');
  assert.strictEqual(
    lastGetHistory(posted).query,
    'box',
    'opening the drawer asks for the rows of the search already typed',
  );
  win.close();
  // ...nor over the rows already on screen: the search's result stays
  // while the cleared search's own request is still out.
  ({win, posted} = openPhonePageSearching('box'));
  send(win, reply(lastGetHistory(posted).generation, FRESH.slice(1)));
  const row = win.document.querySelector('#history-list .sidebar-item');
  typeSearch(win, '');
  assert.strictEqual(lastGetHistory(posted).query, '');
  assert.deepStrictEqual(rowTitles(win), ['new box task']);
  openDrawer(win);
  assert.deepStrictEqual(rowTitles(win), ['new box task'], 'no cache paint');
  assert.strictEqual(
    win.document.querySelector('#history-list .sidebar-item'),
    row,
    'the row on screen is the same node',
  );
  win.close();
  console.log(
    '  ok - the cache is not painted over rows or into a filtered view',
  );
}

function testARelabelDuringTheFlightDoesNotDiscardTheReply() {
  const {win, posted} = openDesktopPage(null);
  send(win, {type: 'daemonStatus', connected: true});
  const first = lastGetHistory(posted);
  posted.length = 0;
  // The `ready` fan-out's machines reply labels a machine the page
  // did not know: page one is in flight, so no new generation.
  send(win, {
    type: 'machines',
    machines: [
      {name: 'myhost', local: true, status: 'reachable'},
      {name: 'box', label: 'The box', status: 'reachable'},
    ],
  });
  assert.strictEqual(
    ofType(posted, 'getHistory').length,
    0,
    'a relabel while page one is in flight opens no new generation',
  );
  // The in-flight reply renders, its chips with the new label.
  send(win, reply(first.generation, FRESH));
  assert.deepStrictEqual(rowTitles(win), ['new box task', 'new local']);
  assert.deepStrictEqual(chips(win), ['The box']);
  // The connection's announcement folded no refresh into the flight.
  // Task news asks for the list again; while that request is in
  // flight a relabel still waits.
  assert.strictEqual(ofType(posted, 'getHistory').length, 0, 'the connect asks once');
  send(win, {type: 'tasks_updated'});
  const again = ofType(posted, 'getHistory');
  assert.strictEqual(again.length, 1, 'the refresh goes out once');
  assert.strictEqual(again[0].offset, 0);
  send(win, {
    type: 'machines',
    machines: [
      {name: 'myhost', local: true, status: 'reachable'},
      {name: 'box', label: 'Box again', status: 'reachable'},
    ],
  });
  assert.strictEqual(ofType(posted, 'getHistory').length, 1, 'still one request');
  send(win, reply(again[0].generation, FRESH));
  assert.deepStrictEqual(chips(win), ['Box again']);
  // Once nothing is in flight, a relabel refetches as before.
  posted.length = 0;
  send(win, {
    type: 'machines',
    machines: [
      {name: 'myhost', local: true, status: 'reachable'},
      {name: 'box', label: 'Renamed box', status: 'reachable'},
    ],
  });
  const refetch = ofType(posted, 'getHistory');
  assert.strictEqual(refetch.length, 1, 'an idle relabel refetches');
  assert.strictEqual(refetch[0].offset, 0);
  win.close();
  console.log('  ok - a relabel during the flight does not discard the reply');
}

/**
 * A desktop-width page on the real transport (media/transport.js over
 * a fake WebSocket) of a browser that keeps `stored` (leftBy): its
 * socket is open and its `auth` frame is out.
 */
async function openRemotePage(stored) {
  const win = newDom({placeholders: {AUTH_MODAL}});
  const sockets = [];
  installFakeWebSocket(win, sockets);
  fakeMatchMedia(win, true);
  Object.keys(stored).forEach(key => {
    win.localStorage.setItem(key, stored[key]);
  });
  win.eval(readShimJs());
  loadPageScripts(win);
  await waitForSocket(sockets, 1);
  sockets[0].onopen();
  return {win, sockets};
}

/** The daemon's frame `msg`, as the page's socket `sock` receives it. */
function say(sock, msg) {
  sock.onmessage({data: JSON.stringify(msg)});
}

/**
 * The daemon asks who is there, `credential` is typed (or handed in
 * by a sign-in), and the daemon lets the page in; `asked()` runs
 * while the password view waits.
 */
async function signIn(win, sock, credential, asked) {
  say(sock, {type: 'auth_required'});
  await settle();
  if (asked) asked();
  await unlock(win.document, credential);
  say(sock, {type: 'auth_ok'});
  say(sock, {type: 'pong'});
}

/**
 * The daemon answers the page's last request for the list's own rows
 * with `sessions` as page one (a project page's request names its
 * project and is numbered apart).
 */
function list(sock, sessions) {
  const asked = frames(sock).filter(f => f.type === 'getHistory' && !f.project);
  say(sock, reply(asked[asked.length - 1].generation, sessions));
}

/**
 * A page of a browser new to the machine on which `credential` signed
 * in and was listed `sessions`; `meanwhile(win)` runs between the two.
 */
async function signedInPage(credential, sessions, meanwhile) {
  const page = await openRemotePage({});
  await signIn(page.win, page.sockets[0], credential);
  if (meanwhile) meanwhile(page.win);
  list(page.sockets[0], sessions);
  return page;
}

/**
 * A page that the sign-in the browser has `stored` opens, and that
 * the daemon lets in and lists `sessions` only after another tab of
 * the browser signed `other` in: the list is the first sign-in's,
 * which its request carries.
 */
async function pageLetInAfterAnotherSignIn(stored, other, sessions) {
  const page = await openRemotePage({[SIGN_IN_KEY]: stored});
  const sock = page.sockets[0];
  page.win.localStorage.setItem(SIGN_IN_KEY, other);
  say(sock, {type: 'auth_ok'});
  say(sock, {type: 'pong'});
  const asked = frames(sock).find(f => f.type === 'getHistory');
  assert.strictEqual(asked.password, stored);
  list(sock, sessions);
  return page;
}

/**
 * The daemon ends the session of the page on `sock` (a sign-out, a
 * user taken off the list): its last frame, as for a wrong password,
 * and the socket closes.
 */
function endSession(sock) {
  say(sock, {type: 'error', code: 'auth_failed', text: 'Wrong password.'});
  sock.close();
}

/**
 * The browser is back on line: `page` opens its next socket at once,
 * whose `auth` frame is out with what the browser holds by now.
 */
function nextSocket(page) {
  const {win, sockets} = page;
  const before = sockets.length;
  win.dispatchEvent(new win.Event('online'));
  assert.strictEqual(sockets.length, before + 1, 'a new socket');
  sockets[before].onopen();
  return sockets[before];
}

/** The socket of `page` drops, and its next one is open (nextSocket). */
function reconnect(page) {
  page.sockets[page.sockets.length - 1].close();
  return nextSocket(page);
}

/** What the browser keeps of `page` for its next one; `page` is closed. */
function leftBy(page) {
  const {localStorage} = page.win;
  const left = {};
  for (let i = 0; i < localStorage.length; i++) {
    left[localStorage.key(i)] = localStorage.getItem(localStorage.key(i));
  }
  page.win.close();
  return left;
}

async function testTheCachedPageIsPaintedForItsOwnSignInAlone() {
  const left = leftBy(await signedInPage('token-alice', ALICES));
  assert.strictEqual(left[SIGN_IN_KEY], 'token-alice');
  assert.ok(
    !left[CACHE_KEY].includes('token-alice'),
    'the page one is kept without a copy of the credential',
  );
  // Her next page paints her rows before the daemon said anything
  // where its list groups by chat, and keeps them once it let her in.
  const again = await openRemotePage(Object.assign({}, left, BY_CHAT));
  assert.deepStrictEqual(rowTitles(again.win), ALICES_ROWS);
  say(again.sockets[0], {type: 'auth_ok'});
  assert.deepStrictEqual(rowTitles(again.win), ALICES_ROWS);
  again.win.close();
  // A list that groups by project paints them when the daemon, which
  // let her in, has listed its projects.
  const grouped = await openRemotePage(left);
  assert.deepStrictEqual(rowTitles(grouped.win), []);
  say(grouped.sockets[0], {type: 'auth_ok'});
  say(grouped.sockets[0], NO_PROJECTS);
  assert.deepStrictEqual(rowTitles(grouped.win), ALICES_ROWS);
  grouped.win.close();
  // A page of that browser paints none of them, and drops them, when
  // another user is signed in, or nobody; when the page one names no
  // sign-in though one is stored (an older page kept it, which did
  // not say whose it was); and when it landed on her page after
  // another tab had signed Bob in, were it before the daemon let her
  // page in: it is hers, whatever the browser holds by then.
  const signedOut = Object.assign({}, left);
  delete signedOut[SIGN_IN_KEY];
  const others = {
    'another user': Object.assign({}, left, {[SIGN_IN_KEY]: 'token-bob'}),
    nobody: signedOut,
    'an unnamed page one': {
      [SIGN_IN_KEY]: 'token-bob',
      [CACHE_KEY]: JSON.stringify({sessions: ALICES, machineLabels: {}}),
    },
    'a page one that landed late': leftBy(
      await signedInPage('token-alice', ALICES, win => {
        win.localStorage.setItem(SIGN_IN_KEY, 'token-bob');
      }),
    ),
    'a page one of a page let in late': leftBy(
      await pageLetInAfterAnotherSignIn('token-alice', 'token-bob', ALICES),
    ),
  };
  for (const who of Object.keys(others)) {
    const {win} = await openRemotePage(Object.assign({}, others[who], BY_CHAT));
    assert.deepStrictEqual(rowTitles(win), [], who);
    assert.strictEqual(win.localStorage.getItem(CACHE_KEY), null, who);
    win.close();
  }
  // Text that is no page one paints nothing either, nor does a page
  // one that holds no rows.
  for (const text of ['{', '{}']) {
    const odd = await openRemotePage(Object.assign({[CACHE_KEY]: text}, BY_CHAT));
    assert.deepStrictEqual(rowTitles(odd.win), [], text);
    odd.win.close();
  }
  console.log('  ok - the cached page one is painted for its sign-in alone');
}

async function testTheCachedPageGoesWhenItsUserSignsOut() {
  const page = await signedInPage('token-alice', ALICES);
  const {win, sockets} = page;
  assert.ok(win.localStorage.getItem(CACHE_KEY), 'kept while she is signed in');
  endSession(sockets[0]);
  assert.strictEqual(win.localStorage.getItem(SIGN_IN_KEY), null);
  assert.strictEqual(
    win.localStorage.getItem(CACHE_KEY),
    null,
    'her page one must leave the browser with her sign-in',
  );
  // And the screen, where the daemon's own list had taken the place
  // of the kept one.
  assert.deepStrictEqual(rowTitles(win), [], 'her rows must go too');
  // Bob signs in on that page: none of her rows while his are on
  // their way, and what the daemon lists for him is kept as his: his
  // next page, whose list groups by chat, paints it at boot.
  await waitForSocket(sockets, 2);
  sockets[1].onopen();
  await signIn(win, sockets[1], 'token-bob');
  assert.deepStrictEqual(rowTitles(win), [], 'Bob is in, not listed yet');
  list(sockets[1], BOBS);
  assert.deepStrictEqual(rowTitles(win), ['bob draft']);
  const next = await openRemotePage(Object.assign(leftBy(page), BY_CHAT));
  assert.deepStrictEqual(rowTitles(next.win), ['bob draft']);
  next.win.close();
  console.log('  ok - the cached page one goes when its user signs out');
}

async function testRowsPaintedForASignInThatIsOverAreTakenBack() {
  // Alice's session ended while no page of the browser was open
  // (signed out on another device, taken off the list): the browser
  // still holds her token and her page one.  A page one kept before
  // anybody signed in is nobody's either once somebody does.  Where
  // the list groups by project her rows wait for the daemon's
  // projects, and are not painted when it lists Bob's.
  const alices = leftBy(await signedInPage('token-alice', ALICES));
  const browsers = {
    'a stored sign-in the daemon refuses': Object.assign({}, alices, BY_CHAT),
    'a page one from before the sign-in': Object.assign(
      {[CACHE_KEY]: JSON.stringify({sessions: ALICES, machineLabels: {}})},
      BY_CHAT,
    ),
    'rows that wait for the projects': alices,
  };
  for (const which of Object.keys(browsers)) {
    const {win, sockets} = await openRemotePage(browsers[which]);
    // Painted at boot, behind the loading overlay, unless they wait.
    assert.deepStrictEqual(
      rowTitles(win),
      browsers[which] === alices ? [] : ALICES_ROWS,
      which,
    );
    const app = win.document.getElementById('app');
    assert.strictEqual(app.style.display, 'none', which);
    await signIn(win, sockets[0], 'token-bob', () => {
      // The daemon asks who is there: the page is shown for its
      // password view, without the rows of a sign-in it does not know.
      assert.strictEqual(app.style.display, '', which);
      assert.deepStrictEqual(rowTitles(win), [], which);
    });
    // Bob is in, and the daemon has listed his projects, not his
    // chats yet.
    say(sockets[0], NO_PROJECTS);
    assert.deepStrictEqual(rowTitles(win), [], which);
    assert.ok(
      win.document.querySelector('#history-list .sidebar-empty'),
      'the list is back on its placeholder: ' + which,
    );
    assert.strictEqual(win.localStorage.getItem(CACHE_KEY), null, which);
    list(sockets[0], BOBS);
    assert.deepStrictEqual(rowTitles(win), ['bob draft'], which);
    win.close();
  }
  console.log('  ok - rows painted for a sign-in that is over are taken back');
}

async function testRowsTheDaemonListedGoWhenThePageIsLetInAsAnother() {
  const page = await signedInPage('token-alice', ALICES);
  const {win} = page;
  const listed = Array.from(
    win.document.querySelectorAll('#history-list .sidebar-item'),
  );
  // A socket that drops is no sign-out: her rows stay under the
  // banner, and when the daemon lets her in again.
  let sock = reconnect(page);
  say(sock, {type: 'auth_ok'});
  say(sock, {type: 'pong'});
  assert.deepStrictEqual(rowTitles(win), ALICES_ROWS);
  assert.ok(listed.every(row => row.isConnected), 'the very rows');
  // Another tab of the browser signs Bob in and the socket drops
  // again: the page is hers until the daemon lets it in as him, and
  // then shows none of her rows while his are on their way.
  win.localStorage.setItem(SIGN_IN_KEY, 'token-bob');
  sock = reconnect(page);
  assert.deepStrictEqual(rowTitles(win), ALICES_ROWS);
  say(sock, {type: 'auth_ok'});
  say(sock, {type: 'pong'});
  assert.deepStrictEqual(rowTitles(win), [], 'let in as Bob');
  list(sock, BOBS);
  assert.deepStrictEqual(rowTitles(win), ['bob draft']);
  // The daemon no longer knows his sign-in when the socket is back:
  // his rows go as it asks who is there, before anybody types.
  sock = reconnect(page);
  say(sock, {type: 'auth_required'});
  assert.deepStrictEqual(rowTitles(win), [], 'the daemon asks who is there');
  win.close();
  console.log('  ok - rows the daemon listed go when the page is let in as another');
}

async function testALatePageOfARefreshIsNotJoinedToAnotherSignInsRows() {
  const page = await signedInPage('token-alice', ALICES);
  const {win, sockets} = page;
  // A refresh of her list has its first row and awaits the others;
  // the Chats panel is closed, so nothing is asked for it when the
  // page is let in as Bob, whom another tab signed in.
  say(sockets[0], {type: 'tasks_updated'});
  const refresh = frames(sockets[0]).filter(f => f.type === 'getHistory').pop();
  say(sockets[0], reply(refresh.generation, ALICES.slice(0, 1), {limit: 1}));
  win.document.getElementById('sidebar').classList.remove('open');
  win.localStorage.setItem(SIGN_IN_KEY, 'token-bob');
  const sock = reconnect(page);
  say(sock, {type: 'auth_ok'});
  say(sock, {type: 'pong'});
  // The page that follows her first row is answered on his connection.
  say(sock, reply(refresh.generation, BOBS, {offset: 1, limit: 49}));
  assert.deepStrictEqual(rowTitles(win), [], 'none of her rows, nor a mix');
  win.close();
  console.log('  ok - a late page of a refresh is not joined to another sign-in');
}

async function testNothingKeepsTheRowsOfASignInThatIsOver() {
  // What keeps a list from being built again, or brings rows back
  // into one that is: a press held on a row, a chat's title being
  // retyped, and the rows of an unfolded project, which the list
  // holds apart from the daemon's page one.
  const states = {
    'a press held on a row': win => {
      const row = win.document.querySelector('#history-list .sidebar-item');
      row.dispatchEvent(new win.MouseEvent('mousedown', {bubbles: true}));
    },
    "a chat's title being retyped": win => {
      const title = win.document.querySelector('.history-chat-title');
      title.dispatchEvent(new win.MouseEvent('dblclick', {bubbles: true}));
      win.document.querySelector('.history-chat-title-input').value = 'typed';
    },
    'an unfolded project': (win, sock) => {
      say(sock, {
        type: 'projects',
        projects: [PAPER],
        chatProjects: {c1: PAPER.id},
      });
      press(win, PAPER.id, 'history-project-collapse');
      const asked = frames(sock).filter(f => f.project === PAPER.id).pop();
      say(
        sock,
        reply(asked.generation, ALICES_CHAT, {
          project: PAPER.id,
          limit: asked.limit,
        }),
      );
    },
  };
  for (const which of Object.keys(states)) {
    const page = await signedInPage('token-alice', ALICES_CHAT);
    const {win, sockets} = page;
    states[which](win, sockets[0]);
    assert.deepStrictEqual(rowTitles(win), ['task 11', 'task 10'], which);
    endSession(sockets[0]);
    assert.deepStrictEqual(rowTitles(win), [], which);
    // Bob signs in on that page: his list is not held back either,
    // and the title she was typing is not saved in his name.
    const sock = nextSocket(page);
    await signIn(win, sock, 'token-bob');
    list(sock, BOBS);
    assert.deepStrictEqual(rowTitles(win), ['bob draft'], which);
    assert.ok(
      !sockets.flatMap(frames).some(f => f.type === 'setChatSummary'),
      which,
    );
    win.close();
  }
  console.log('  ok - nothing keeps the rows of a sign-in that is over');
}

async function main() {
  testCachedRowsPaintBeforeTheFirstReply();
  testAListWithoutProjectPanelsPaintsAtBoot();
  testTheDaemonsNameReachesTheCachedRows();
  testAReplyEqualToTheCacheKeepsTheRows();
  testTheFirstRequestAsksForAsManyRowsAsTheLastVisitHeld();
  testNothingIsPaintedWithoutACacheOrOverAFilteredView();
  testACacheIsNotPaintedOverRowsOrIntoAFilteredView();
  testARelabelDuringTheFlightDoesNotDiscardTheReply();
  await testTheCachedPageIsPaintedForItsOwnSignInAlone();
  await testTheCachedPageGoesWhenItsUserSignsOut();
  await testRowsPaintedForASignInThatIsOverAreTakenBack();
  await testRowsTheDaemonListedGoWhenThePageIsLetInAsAnother();
  await testALatePageOfARefreshIsNotJoinedToAnotherSignInsRows();
  await testNothingKeepsTheRowsOfASignInThatIsOver();
  console.log('historyCachedPageOne: all tests passed');
}

// The transport's reconnect and stale-check timers outlive the
// windows: exit explicitly, like the other real-transport suites.
main().then(
  () => process.exit(0),
  error => {
    console.error(error);
    process.exit(1);
  },
);
