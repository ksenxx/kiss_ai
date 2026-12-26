// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// The phone layout's four cards (main.js, "The cards follow the
// finger"): the chats, the chat, the open file and the task info each
// fill the screen, and a finger dragged sideways turns from one to the
// next.
//
// * The chats and the task info are layers over the chat: the one a
//   drag brings in, or takes away, moves with the finger (the class
//   `card-dragged` and an inline transform, which is where it rests
//   plus the finger's travel).
// * The chat and the file share one place in the page, so #card-cover
//   stands in for the one that is not on view: it wears that one's
//   name, comes in from its side, and the tab is switched under it.
// * The finger's lift decides.  A swipe turns the card; so does a
//   finger that lifts, however slowly, with the card past the middle
//   of the screen.  A card left short of the middle, or one whose
//   touch was taken away (touchcancel), goes back.
// * No card moves for a drag that began on an open sheet or on a
//   streamed browser page, nor on the desktop layout.
// * The file that fills the window (media/panelExpand.js) lies over
//   the other cards: a turn gives the window back to the one it
//   turns to.
// * A preview iframe reports its swipes and drags in messages; only
//   those of the iframe on screen count.
// * The screen switcher (#phone-nav) is the cards' map: its pill
//   stands under the button of the card on view (the pill's custom
//   property --nav-pos, in screens from the left), goes with a finger
//   that holds a card, and lands with that card; a press on a button
//   turns to its card as a swipe does; Left and Right move the focus
//   along the buttons.
//
// The real chat.html + main.js + mobileSwipe.js in jsdom, driven by
// touch events.  jsdom lays nothing out and runs no transitions: where
// the cards are on screen, and how they slide, is pinned in a real
// browser by tests/webapp/test_mobile_cards.py.

'use strict';

const assert = require('assert');
const {
  makePage,
  send,
  sleep,
  waitFor,
  click,
  clickTab,
  byId,
  fakeMatchMedia,
  snapshotEntry,
} = require('./simplify2_harness');
const {touch} = require('./subagent_tab_helpers');

// jsdom's window.innerWidth: the width of the screen a card crosses.
const WIDTH = 1024;
// mobileSwipe.js reports a drag from DRAG_SLOP_PX on, less that slop.
const SLOP = 10;

/**
 * A chat page on the phone layout with the chat `a` on screen.
 *
 * @param {Array<string>} [extraScripts] Further page scripts to load.
 * @returns {{win: object, setDesktop: function(boolean), clock: {ms: number}}}
 *   `setDesktop(true)` widens the window to the desktop layout;
 *   `clock.ms` is the time the page reads from Date.now().
 */
function phonePage(extraScripts = []) {
  let setDesktop;
  const clock = {ms: 1_700_000_000_000};
  const {win} = makePage({
    bodyClass: 'remote-chat',
    sourceUrl: 'mobilecards-main.js',
    extraScripts: ['browserTab.js', 'mobileSwipe.js'].concat(extraScripts),
    beforeScripts(w) {
      setDesktop = fakeMatchMedia(w, false);
      w.Date.now = () => clock.ms;
    },
  });
  assert.strictEqual(win.innerWidth, WIDTH);
  send(win, {
    type: 'tabs_state',
    tabs: [snapshotEntry('a', 'Chat A', 'chat-a')],
  });
  return {win, setDesktop, clock};
}

/** The card on view, read the way a user sees it. */
function screen(win) {
  if (byId(win, 'sidebar').classList.contains('open')) return 'chats';
  if (byId(win, 'meta-panel').classList.contains('open')) return 'info';
  return win.document.querySelector('#tab-list .chat-tab.active.content-tab')
    ? 'file'
    : 'chat';
}

/** A finger goes down on *target* at x = *from* and moves to x = *to*;
 *  it stays down.  The move is made twice: mobileSwipe.js holds the
 *  first move past its slop back, and drags from the next one on. */
function drag(win, target, from, to) {
  touch(win, 'touchstart', target, from);
  touch(win, 'touchmove', target, to);
  touch(win, 'touchmove', target, to);
}

/** A quick swipe: down at *from*, lifted at *to*, with no move between. */
function swipe(win, target, from, to) {
  touch(win, 'touchstart', target, from);
  touch(win, 'touchend', target, to);
}

/** Where the finger has the card *id*: its inline transform while the
 *  card follows a finger, else null. */
function held(win, id) {
  const el = byId(win, id);
  const dragged = el.classList.contains('card-dragged');
  assert.strictEqual(
    Boolean(el.style.transform),
    dragged,
    id + ' is held or not',
  );
  return dragged ? el.style.transform : null;
}

/** The cards that follow a finger now, with their transforms. */
function heldCards(win) {
  const out = {};
  ['sidebar', 'meta-panel', 'card-cover'].forEach(id => {
    const at = held(win, id);
    if (at !== null) out[id] = at;
  });
  return out;
}

/** Open the file *name* from the chat `a`: its tab is on screen. */
function openFile(win, name, content) {
  win._testApi.switchToTab('a');
  send(win, {
    type: 'fileContent',
    tabId: 'a',
    path: '/ws/' + name,
    name,
    content: content || 'content of ' + name,
  });
  assert.strictEqual(screen(win), 'file', name + ' is on screen');
}

/** The titles of the open chats, in tab order. */
function chatTitles(win) {
  return Array.from(win._testApi.openTabs())
    .filter(t => !t.isContentTab)
    .map(t => t.title);
}

// The cards in their order: the data-screen of the switcher's buttons.
const SCREENS = ['chats', 'chat', 'file', 'info'];

/** The buttons of the screen switcher, by the screen each turns to. */
function navButtons(win) {
  const out = {};
  win.document.querySelectorAll('#phone-nav .phone-nav-btn').forEach(btn => {
    out[btn.dataset.screen] = btn;
  });
  return out;
}

/** What the screen switcher shows: where its pill stands, in screens
 *  from the left (--nav-pos); the screen whose button is the current
 *  one; whether a finger has the pill; and whether the Content button
 *  can be pressed. */
function nav(win) {
  const bar = byId(win, 'phone-nav');
  const current = Array.from(bar.querySelectorAll('[aria-current]'));
  assert.strictEqual(current.length, 1, 'one button is the current one');
  assert.strictEqual(current[0].getAttribute('aria-current'), 'page');
  return {
    pos: Number(
      byId(win, 'phone-nav-pill').style.getPropertyValue('--nav-pos'),
    ),
    current: current[0].dataset.screen,
    dragging: bar.classList.contains('dragging'),
    file: navButtons(win).file.getAttribute('aria-disabled') !== 'true',
  };
}

/** The card *name* is on view and the switcher rests on it: the pill
 *  under its button, which is the current one.  *file*: whether the
 *  Content button can be pressed. */
function assertRestsOn(win, name, file = false) {
  assert.strictEqual(screen(win), name);
  assert.deepStrictEqual(nav(win), {
    pos: SCREENS.indexOf(name),
    current: name,
    dragging: false,
    file,
  });
}

/** A finger holds a card: the pill is at *pos*, and the button of the
 *  card on view, *current*, is still the current one. */
function assertPillFollows(win, pos, current, file = false) {
  assert.deepStrictEqual(nav(win), {pos, current, dragging: true, file});
}

/** The key *key* goes down on *target*, with the modifiers *mods*. */
function keyDown(win, target, key, mods = {}) {
  const e = new win.KeyboardEvent('keydown', {
    key,
    bubbles: true,
    cancelable: true,
    ...mods,
  });
  target.dispatchEvent(e);
  return e;
}

/** The file on screen fills the window, by the button of its pane. */
function fillWindowWithFile(win) {
  const pane = byId(win, 'content-pane');
  click(win, pane.querySelector('.kiss-expand-btn'));
  assert.strictEqual(win.PanelExpand.expanded(), pane);
}

// ---- Tests ---------------------------------------------------------

function testTheChatsAndTheTaskInfoFollowTheFinger() {
  const {win, clock} = phonePage();
  const chat = byId(win, 'output');
  const chats = byId(win, 'sidebar');
  const info = byId(win, 'meta-panel');
  assert.strictEqual(screen(win), 'chat');

  // Left of where it went down, the finger brings the task info in
  // from the right: as far as the finger is along, less the slop.
  drag(win, chat, 500, 400);
  assert.deepStrictEqual(heldCards(win), {
    'meta-panel': 'translateX(calc(100% + -90px))',
  });
  // Right of it, the chats come in from the left instead.
  touch(win, 'touchmove', chat, 600);
  assert.deepStrictEqual(heldCards(win), {
    sidebar: 'translateX(calc(-100% + 90px))',
  });
  // Back inside the slop no card is held.
  touch(win, 'touchmove', chat, 500 + SLOP - 1);
  assert.deepStrictEqual(heldCards(win), {});
  touch(win, 'touchmove', chat, 600);
  touch(win, 'touchmove', chat, 700);
  assert.deepStrictEqual(heldCards(win), {
    sidebar: 'translateX(calc(-100% + 190px))',
  });
  // The finger lifts at once, a swipe: the chats are on view.
  touch(win, 'touchend', chat, 700);
  assert.strictEqual(screen(win), 'chats');
  assert.deepStrictEqual(heldCards(win), {});

  // The card on view leaves with the finger, and is back when the
  // finger lifts, too slow for a swipe, short of the middle.
  drag(win, chats, 900, 900 - SLOP - WIDTH / 2);
  assert.deepStrictEqual(heldCards(win), {
    sidebar: `translateX(calc(0% + ${-WIDTH / 2}px))`,
  });
  clock.ms += 2000;
  touch(win, 'touchend', chats, 900 - SLOP - WIDTH / 2);
  assert.strictEqual(screen(win), 'chats');
  assert.deepStrictEqual(heldCards(win), {});

  // One px further the card is past the middle: it turns.
  drag(win, chats, 900, 900 - SLOP - WIDTH / 2 - 1);
  clock.ms += 2000;
  touch(win, 'touchend', chats, 900 - SLOP - WIDTH / 2 - 1);
  assert.strictEqual(screen(win), 'chat');
  assert.deepStrictEqual(heldCards(win), {});
  // So it does to the right.
  drag(win, chat, 100, 100 + SLOP + WIDTH / 2 + 1);
  clock.ms += 2000;
  touch(win, 'touchend', chat, 100 + SLOP + WIDTH / 2 + 1);
  assert.strictEqual(screen(win), 'chats');

  // No card lies left of the chats: none moves, and a swipe that way
  // turns nothing.
  drag(win, chats, 300, 500);
  assert.deepStrictEqual(heldCards(win), {});
  touch(win, 'touchend', chats, 500);
  assert.strictEqual(screen(win), 'chats');

  // A card goes no further than the screen is wide.
  swipe(win, chats, 500, 300);
  assert.strictEqual(screen(win), 'chat');
  drag(win, chat, 0, 3000);
  assert.deepStrictEqual(heldCards(win), {
    sidebar: `translateX(calc(-100% + ${WIDTH}px))`,
  });
  // The system takes the finger away (touchcancel): the card goes
  // back, although it was past the middle.
  touch(win, 'touchcancel', chat, 3000);
  assert.strictEqual(screen(win), 'chat');
  assert.deepStrictEqual(heldCards(win), {});
  drag(win, chat, 3000, 0);
  assert.deepStrictEqual(heldCards(win), {
    'meta-panel': `translateX(calc(100% + ${-WIDTH}px))`,
  });
  touch(win, 'touchend', chat, 0);
  assert.strictEqual(screen(win), 'info');

  // The task info is the last card: nothing comes in from the right,
  // and it leaves to the right.
  drag(win, info, 500, 300);
  assert.deepStrictEqual(heldCards(win), {});
  touch(win, 'touchmove', info, 600);
  assert.deepStrictEqual(heldCards(win), {
    'meta-panel': 'translateX(calc(0% + 90px))',
  });
  touch(win, 'touchend', info, 600);
  assert.strictEqual(screen(win), 'chat');
  assert.deepStrictEqual(heldCards(win), {});
  win.close();
  console.log('  ok - the chats and the task info follow the finger');
}

function testTheCoverStandsInForTheChatAndTheFile() {
  const {win, clock} = phonePage();
  openFile(win, 'notes.txt');
  const chat = byId(win, 'output');
  const file = byId(win, 'content-tab-area');
  const cover = byId(win, 'card-cover');
  assert.strictEqual(cover.className, '');

  // On the file a finger that moves right brings the chat's card in
  // from the left.
  drag(win, file, 300, 500);
  assert.deepStrictEqual(heldCards(win), {
    'card-cover': 'translateX(calc(-100% + 190px))',
  });
  assert.strictEqual(cover.textContent, 'Chat A');
  assert.strictEqual(cover.className, 'from-left card-dragged');
  // The swipe turns to the chat under the cover, which then leaves.
  touch(win, 'touchend', file, 500);
  assert.strictEqual(screen(win), 'chat');
  assert.strictEqual(cover.className, 'leaving');
  assert.deepStrictEqual(heldCards(win), {});

  // On the chat a finger that moves left brings the file's card in
  // from the right; lifted slowly, short of the middle, it goes back.
  drag(win, chat, 500, 300);
  assert.deepStrictEqual(heldCards(win), {
    'card-cover': 'translateX(calc(100% + -190px))',
  });
  assert.strictEqual(cover.textContent, 'notes.txt');
  assert.strictEqual(cover.className, 'card-dragged');
  clock.ms += 2000;
  touch(win, 'touchend', chat, 300);
  assert.strictEqual(screen(win), 'chat');
  assert.strictEqual(cover.className, '');

  // A swipe no move came before brings the cover in by itself.
  swipe(win, chat, 500, 300);
  assert.strictEqual(screen(win), 'file');
  assert.strictEqual(cover.textContent, 'notes.txt');
  assert.strictEqual(cover.className, 'leaving');

  // The finger moved left, holding the task info, and lifts right of
  // where it went down: the swipe turns to the chat, and the task
  // info is let go.
  drag(win, file, 500, 400);
  assert.deepStrictEqual(heldCards(win), {
    'meta-panel': 'translateX(calc(100% + -90px))',
  });
  touch(win, 'touchend', file, 700);
  assert.strictEqual(screen(win), 'chat');
  assert.strictEqual(cover.textContent, 'Chat A');
  assert.strictEqual(cover.className, 'leaving');
  assert.deepStrictEqual(heldCards(win), {});

  // The file is the card between the chat and the task info.
  swipe(win, chat, 500, 300);
  swipe(win, file, 500, 300);
  assert.strictEqual(screen(win), 'info');
  swipe(win, byId(win, 'meta-panel'), 300, 500);
  assert.strictEqual(screen(win), 'file');

  // A page whose chats are all gone has a fresh chat beside the file:
  // the cover wears its name, and the swipe turns to it.
  send(win, {type: 'tabs_state', tabs: []});
  drag(win, file, 300, 500);
  assert.strictEqual(cover.textContent, 'new chat');
  assert.strictEqual(cover.className, 'from-left card-dragged');
  touch(win, 'touchend', file, 500);
  assert.strictEqual(screen(win), 'chat');
  assert.strictEqual(cover.className, 'leaving');
  assert.deepStrictEqual(chatTitles(win), ['new chat']);
  win.close();
  console.log('  ok - the cover stands in for the chat and the file');
}

async function testTheTabChangesOnceTheCoverIsIn() {
  const {win, setDesktop} = phonePage();
  openFile(win, 'notes.txt');
  // The cover takes 20 ms to come in.  (jsdom reports the duration of
  // a transition and runs none; main.css gives the real one.)
  const style = win.document.createElement('style');
  style.textContent = '#card-cover { transition-duration: 0.02s; }';
  win.document.head.appendChild(style);
  const chat = byId(win, 'output');
  const file = byId(win, 'content-tab-area');
  const cover = byId(win, 'card-cover');

  swipe(win, file, 300, 500);
  assert.strictEqual(screen(win), 'file', 'the file stays until then');
  assert.strictEqual(cover.className, 'from-left turning');
  await waitFor(() => cover.className === 'leaving', 'the cover comes in');
  assert.strictEqual(screen(win), 'chat');

  // A finger that drags before the cover is in ends that turn first:
  // the card it moves is the one next to the file.
  swipe(win, chat, 500, 300);
  assert.strictEqual(screen(win), 'chat');
  drag(win, chat, 500, 400);
  assert.strictEqual(screen(win), 'file');
  assert.strictEqual(cover.className, 'leaving');
  assert.deepStrictEqual(heldCards(win), {
    'meta-panel': 'translateX(calc(100% + -90px))',
  });
  touch(win, 'touchcancel', chat, 400);
  await sleep(60);
  assert.strictEqual(screen(win), 'file', 'the turn ended once');

  // So does a second swipe: two swipes turn two cards.
  swipe(win, file, 300, 500);
  swipe(win, file, 300, 500);
  assert.strictEqual(screen(win), 'chats');
  swipe(win, byId(win, 'sidebar'), 500, 300);
  swipe(win, chat, 500, 300);
  await waitFor(() => screen(win) === 'file', 'the second turn ends');

  // A drag that a preview reports while the cover comes in over it
  // moves no card: it would end that turn, and with it the preview's
  // say, so the card would never be let go.
  openFile(win, 'page.html', '<p>hello</p>');
  const shown = win.document.querySelector('iframe.content-html-frame');
  const post = data =>
    win.dispatchEvent(
      new win.MessageEvent('message', {data, source: shown.contentWindow}),
    );
  post({kissMobileSwipe: 'right'});
  assert.strictEqual(cover.className, 'from-left turning');
  post({kissMobileDrag: -150});
  post({kissMobileDragEnd: true});
  assert.strictEqual(screen(win), 'file', 'the turn is still on its way');
  assert.deepStrictEqual(heldCards(win), {});
  await waitFor(() => screen(win) === 'chat', 'the turn ends');
  assert.deepStrictEqual(heldCards(win), {});
  swipe(win, chat, 500, 300);
  await waitFor(() => screen(win) === 'file', 'the turn back ends');

  // The window grows to the desktop layout while the cover comes in:
  // the panes stand side by side there, and the turn shows nothing
  // (the chats stay docked).
  swipe(win, file, 300, 500);
  assert.strictEqual(cover.className, 'from-left turning');
  setDesktop(true);
  const active = win._testApi.getActiveTabId();
  await waitFor(() => cover.className === 'leaving', 'the cover comes in');
  assert.strictEqual(win._testApi.getActiveTabId(), active);
  assert.ok(byId(win, 'sidebar').classList.contains('open'));
  win.close();
  console.log('  ok - the tab changes once the cover is in');
}

function testNoCardMovesWhereASwipeDoesNotCount() {
  const {win, setDesktop, clock} = phonePage();
  const chat = byId(win, 'output');

  // An open sheet keeps a drag that begins on it; one beside it moves
  // the card.
  click(win, byId(win, 'settings-row'));
  const sheet = byId(win, 'settings-panel');
  drag(win, sheet, 900, 300);
  assert.deepStrictEqual(heldCards(win), {});
  clock.ms += 2000;
  touch(win, 'touchend', sheet, 300);
  assert.strictEqual(screen(win), 'chat');
  drag(win, chat, 500, 400);
  assert.deepStrictEqual(heldCards(win), {
    'meta-panel': 'translateX(calc(100% + -90px))',
  });
  touch(win, 'touchcancel', chat, 400);
  click(win, byId(win, 'settings-panel-close'));

  // A streamed browser page scrolls under the finger.
  send(win, {
    type: 'openBrowserTab',
    tab_id: 'browser__1',
    url: 'https://example.com',
    title: 'Example',
  });
  clickTab(win, 'browser__1');
  assert.strictEqual(screen(win), 'file');
  const page = win.document.querySelector('.browser-screen');
  drag(win, page, 900, 300);
  assert.deepStrictEqual(heldCards(win), {});
  clock.ms += 2000;
  touch(win, 'touchend', page, 300);
  assert.strictEqual(screen(win), 'file');
  // Its buttons are not the page: the row above it moves the card.
  const bar = win.document.querySelector('.browser-url');
  assert.ok(bar && !page.contains(bar));
  drag(win, bar.parentNode, 500, 400);
  assert.deepStrictEqual(heldCards(win), {
    'meta-panel': 'translateX(calc(100% + -90px))',
  });
  touch(win, 'touchcancel', bar.parentNode, 400);

  // A page that is zoomed in pans under the finger: no card moves, and
  // lifting past the middle turns nothing.  (jsdom has no
  // visualViewport.)
  assert.strictEqual(win.visualViewport, undefined);
  win.visualViewport = {scale: 2};
  drag(win, bar.parentNode, 900, 300);
  assert.deepStrictEqual(heldCards(win), {});
  clock.ms += 2000;
  touch(win, 'touchend', bar.parentNode, 300);
  assert.strictEqual(screen(win), 'file');
  win.visualViewport.scale = 1;
  drag(win, bar.parentNode, 500, 400);
  assert.deepStrictEqual(heldCards(win), {
    'meta-panel': 'translateX(calc(100% + -90px))',
  });
  touch(win, 'touchcancel', bar.parentNode, 400);
  delete win.visualViewport;

  // The window grows while a finger holds a card past the middle: the
  // desktop has no cards, so the card is let go at once, and lifting
  // turns nothing.
  drag(win, bar.parentNode, 900, 300);
  assert.deepStrictEqual(heldCards(win), {
    'meta-panel': 'translateX(calc(100% + -590px))',
  });
  setDesktop(true);
  assert.deepStrictEqual(heldCards(win), {});
  clock.ms += 2000;
  touch(win, 'touchend', bar.parentNode, 300);
  assert.ok(!byId(win, 'meta-panel').classList.contains('open'));

  // On the desktop layout a drag moves nothing.
  drag(win, chat, 900, 300);
  assert.deepStrictEqual(heldCards(win), {});
  touch(win, 'touchend', chat, 300);
  assert.ok(!byId(win, 'meta-panel').classList.contains('open'));
  win.close();
  console.log('  ok - no card moves where a swipe does not count');
}

// A swipe that takes the ghost text of a box (textAutocomplete.js) is
// the box's: it turns no card, and the card it drew along goes back
// when the finger lifts.
async function testASwipeThatTakesGhostTextLetsTheCardGo() {
  const {win} = phonePage(['textAutocomplete.js']);
  const asked = [];
  win.TextAutocomplete.connect(msg => asked.push(msg));
  click(win, byId(win, 'model-btn'));
  const box = byId(win, 'model-search');
  box.focus();
  box.value = 'fix';
  box.setSelectionRange(3, 3);
  box.dispatchEvent(new win.Event('input', {bubbles: true}));
  const ask = await waitFor(
    () => asked.find(msg => msg.query === 'fix'),
    'the box asks for ghost text',
  );
  send(win, {type: 'ghost', tabId: ask.tabId, query: 'fix', suggestion: ' it'});
  drag(win, box, 70, 220);
  assert.deepStrictEqual(heldCards(win), {
    sidebar: 'translateX(calc(-100% + 140px))',
  });
  touch(win, 'touchend', box, 220);
  assert.deepStrictEqual([box.value, heldCards(win), screen(win)], ['fix it', {}, 'chat']);
  win.close();
  console.log('  ok - a swipe that takes ghost text lets the card go');
}

function testAPreviewFrameReportsItsSwipesAndDrags() {
  const {win} = phonePage();
  openFile(win, 'page.html', '<p>hello</p>');
  const frame = win.document.querySelector('iframe.content-html-frame');
  assert.ok(frame && frame.contentWindow, 'the file is a rendered preview');
  const stranger = win.document.createElement('iframe');
  win.document.body.appendChild(stranger);
  /** *data* arrives as a message from the window *source*. */
  const post = (data, source) =>
    win.dispatchEvent(new win.MessageEvent('message', {data, source}));
  const shown = frame.contentWindow;

  // A drag in the preview moves the card as one on the page does.
  post({kissMobileDrag: 150}, shown);
  assert.deepStrictEqual(heldCards(win), {
    'card-cover': 'translateX(calc(-100% + 150px))',
  });
  post({kissMobileDragEnd: true}, shown);
  assert.deepStrictEqual(heldCards(win), {});
  assert.strictEqual(screen(win), 'file', 'short of the middle');
  // The preview's touch was something else: the card goes back.
  post({kissMobileDrag: -600}, shown);
  assert.deepStrictEqual(heldCards(win), {
    'meta-panel': 'translateX(calc(100% + -600px))',
  });
  post({kissMobileDragEnd: false}, shown);
  assert.deepStrictEqual(heldCards(win), {});
  assert.strictEqual(screen(win), 'file');
  // A zoomed page pans under a finger on the preview as well, and the
  // preview cannot tell: its own viewport is never zoomed.
  win.visualViewport = {scale: 2};
  post({kissMobileDrag: -600}, shown);
  assert.deepStrictEqual(heldCards(win), {});
  post({kissMobileDragEnd: true}, shown);
  assert.strictEqual(screen(win), 'file');
  delete win.visualViewport;
  // Lifted past the middle, the card turns.
  post({kissMobileDrag: -600}, shown);
  post({kissMobileDragEnd: true}, shown);
  assert.strictEqual(screen(win), 'info');
  swipe(win, byId(win, 'meta-panel'), 300, 500);
  assert.strictEqual(screen(win), 'file');

  // Only the preview on screen counts, and only its reports: another
  // window turns no card, moves none, and ends no drag of the preview.
  [win, stranger.contentWindow, null].forEach(source => {
    post({kissMobileSwipe: 'right'}, source);
    assert.strictEqual(screen(win), 'file');
    post({kissMobileDrag: 150}, source);
    assert.deepStrictEqual(heldCards(win), {});
    post({kissMobileDrag: 150}, shown);
    post({kissMobileDragEnd: false}, source);
    assert.deepStrictEqual(heldCards(win), {
      'card-cover': 'translateX(calc(-100% + 150px))',
    });
    post({kissMobileDragEnd: false}, shown);
  });
  [
    null,
    'kissMobileSwipe',
    {},
    {kissMobileSwipe: 'up'},
    {kissMobileDrag: '150'},
    {kissMobileDrag: NaN},
    {kissMobileDragEnd: 'true'},
  ].forEach(data => post(data, shown));
  assert.deepStrictEqual(heldCards(win), {});
  assert.strictEqual(screen(win), 'file');

  post({kissMobileSwipe: 'left'}, shown);
  assert.strictEqual(screen(win), 'info');
  swipe(win, byId(win, 'meta-panel'), 300, 500);
  post({kissMobileSwipe: 'right'}, shown);
  assert.strictEqual(screen(win), 'chat');

  // The page takes the preview from under a finger that holds a card:
  // what that finger does no longer counts, so its drag never ends.
  // The next touch on the page lets the card go.
  swipe(win, byId(win, 'output'), 500, 300);
  assert.strictEqual(screen(win), 'file');
  post({kissMobileDrag: 150}, shown);
  win._testApi.switchToTab('a');
  post({kissMobileDragEnd: true}, shown);
  assert.deepStrictEqual(heldCards(win), {
    'card-cover': 'translateX(calc(-100% + 150px))',
  });
  touch(win, 'touchstart', byId(win, 'output'), 300);
  assert.deepStrictEqual(heldCards(win), {});
  touch(win, 'touchend', byId(win, 'output'), 300);
  assert.strictEqual(screen(win), 'chat');
  win.close();
  console.log('  ok - a preview frame reports its swipes and drags');
}

async function testATurnGivesTheWindowBackFromTheFile() {
  const {win, clock} = phonePage(['panelExpand.js']);
  // The server is up, so the app is on show: only a panel the page
  // shows can fill the window.
  send(win, {type: 'daemonStatus', connected: true});
  openFile(win, 'notes.txt');
  const style = win.document.createElement('style');
  style.textContent = '#card-cover { transition-duration: 0.02s; }';
  win.document.head.appendChild(style);
  const pane = byId(win, 'content-pane');
  const file = byId(win, 'content-tab-area');

  // A card that goes back turned nothing: the file keeps the window.
  fillWindowWithFile(win);
  drag(win, file, 500, 400);
  clock.ms += 2000;
  touch(win, 'touchend', file, 400);
  assert.strictEqual(screen(win), 'file');
  assert.strictEqual(win.PanelExpand.expanded(), pane);

  // The task info comes in over the file, not under it.
  swipe(win, file, 500, 300);
  assert.strictEqual(screen(win), 'info');
  assert.strictEqual(win.PanelExpand.expanded(), null);

  // So does the cover that brings the chat: the window is given back
  // as it sets out, before the tab changes under it.
  swipe(win, byId(win, 'meta-panel'), 300, 500);
  fillWindowWithFile(win);
  swipe(win, file, 300, 500);
  assert.strictEqual(byId(win, 'card-cover').className, 'from-left turning');
  assert.strictEqual(screen(win), 'file');
  assert.strictEqual(win.PanelExpand.expanded(), null);
  await waitFor(() => screen(win) === 'chat', 'the turn ends');
  win.close();
  console.log('  ok - a turn gives the window back from the file');
}

function testTheSwitcherShowsTheCardOnView() {
  const {win, setDesktop} = phonePage();
  const bar = byId(win, 'phone-nav');
  // The bar is the last thing in the app, over the cards: a pill no
  // reader hears of, and a button for each card, in their order.
  assert.strictEqual(byId(win, 'app').lastElementChild, bar);
  assert.strictEqual(bar.getAttribute('aria-label'), 'Screens');
  assert.deepStrictEqual(
    Array.from(bar.children).map(el => el.id || el.dataset.screen),
    ['phone-nav-pill'].concat(SCREENS),
  );
  assert.strictEqual(
    byId(win, 'phone-nav-pill').getAttribute('aria-hidden'),
    'true',
  );
  assert.deepStrictEqual(
    Object.values(navButtons(win)).map(btn => [
      btn.type,
      btn.querySelector('.phone-nav-label').textContent,
    ]),
    [
      ['button', 'Chats'],
      ['button', 'Agent'],
      ['button', 'Content'],
      ['button', 'Apps'],
    ],
  );
  // No file is open: its button keeps its place and turns no card.  A
  // press on it says how a file is opened, in one notice that leaves
  // by itself, however often the button is pressed.
  assertRestsOn(win, 'chat');
  click(win, navButtons(win).file);
  click(win, navButtons(win).file);
  assertRestsOn(win, 'chat');
  assert.deepStrictEqual(
    Array.from(win.document.querySelectorAll('.kiss-notification'), toast => [
      toast.getAttribute('aria-label'),
      toast.dataset.notificationSticky,
    ]),
    [
      [
        'No file is open: Tap a file name in a chat, or pick one in Apps under Explorer.',
        'false',
      ],
    ],
  );

  // Whatever turns the card, the switcher shows the one on view: a
  // swipe, with which the notice leaves (it would lie over the
  // controls of the screen that came)...
  swipe(win, byId(win, 'output'), 300, 500);
  assertRestsOn(win, 'chats');
  assert.strictEqual(win.document.querySelector('.kiss-notification'), null);
  swipe(win, byId(win, 'sidebar'), 500, 300);
  assertRestsOn(win, 'chat');
  swipe(win, byId(win, 'output'), 500, 300);
  assertRestsOn(win, 'info');
  // ...the drawers' own buttons and Escape...
  click(win, byId(win, 'meta-close'));
  assertRestsOn(win, 'chat');
  click(win, byId(win, 'meta-drawer-btn'));
  assertRestsOn(win, 'info');
  keyDown(win, win.document.body, 'Escape');
  assertRestsOn(win, 'chat');
  click(win, byId(win, 'menu-btn'));
  assertRestsOn(win, 'chats');
  keyDown(win, win.document.body, 'Escape');
  assertRestsOn(win, 'chat');
  // ...a file that opens, which its button can then turn to...
  openFile(win, 'notes.txt');
  assertRestsOn(win, 'file', true);
  win._testApi.switchToTab('a');
  assertRestsOn(win, 'chat', true);
  // ...and the file's tab when it is closed.
  swipe(win, byId(win, 'output'), 500, 300);
  assertRestsOn(win, 'file', true);
  click(
    win,
    win.document.querySelector('#tab-list .content-tab .chat-tab-close'),
  );
  assertRestsOn(win, 'chat');

  // The desktop has no cards (the bar is not shown there); back on
  // the phone layout the switcher is in step again.
  click(win, byId(win, 'meta-drawer-btn'));
  assertRestsOn(win, 'info');
  setDesktop(true);
  setDesktop(false);
  assertRestsOn(win, 'chat');
  win.close();
  console.log('  ok - the switcher shows the card on view');
}

function testThePillFollowsTheFingerAndLandsWithTheCard() {
  const {win, clock} = phonePage();
  const chat = byId(win, 'output');
  const chats = byId(win, 'sidebar');
  const info = byId(win, 'meta-panel');
  // The part of the screen a finger 100 px along has taken its card.
  const along = (100 - SLOP) / WIDTH;

  // With no file open the task info is the card after the chat: the
  // pill sets out for its button, two along, as the card comes in.
  drag(win, chat, 500, 400);
  assertPillFollows(win, 1 + 2 * along, 'chat');
  // The other way it goes with the chats.
  touch(win, 'touchmove', chat, 600);
  assertPillFollows(win, 1 - along, 'chat');
  // While the finger keeps its card, a move writes two styles and
  // nothing else: the card's and the pill's.
  const watcher = new win.MutationObserver(() => {});
  watcher.observe(win.document.documentElement, {
    subtree: true,
    attributes: true,
    childList: true,
    characterData: true,
  });
  touch(win, 'touchmove', chat, 700);
  assert.deepStrictEqual(
    watcher.takeRecords().map(r => `${r.target.id} ${r.attributeName}`),
    ['sidebar style', 'phone-nav-pill style'],
  );
  watcher.disconnect();
  assertPillFollows(win, 1 - 2 * along - SLOP / WIDTH, 'chat');
  // Back inside the slop no card is held: the pill is back.
  touch(win, 'touchmove', chat, 500 + SLOP - 1);
  assertRestsOn(win, 'chat');
  // A card goes no further than the screen is wide, and the pill no
  // further than the next button.
  touch(win, 'touchmove', chat, 3000);
  touch(win, 'touchmove', chat, 3000);
  assertPillFollows(win, 0, 'chat');
  // The system takes the finger away: the pill goes back with the card.
  touch(win, 'touchcancel', chat, 3000);
  assertRestsOn(win, 'chat');

  // Lifted slowly, short of the middle, both go back; past it, the
  // pill lands on the button of the card that came.
  drag(win, chat, 600, 500);
  clock.ms += 2000;
  touch(win, 'touchend', chat, 500);
  assertRestsOn(win, 'chat');
  drag(win, chat, 900, 900 - SLOP - WIDTH / 2 - 1);
  assertPillFollows(win, 1 + 2 * (WIDTH / 2 + 1) / WIDTH, 'chat');
  clock.ms += 2000;
  touch(win, 'touchend', chat, 900 - SLOP - WIDTH / 2 - 1);
  assertRestsOn(win, 'info');
  // The card on view takes the pill along as it leaves.
  drag(win, info, 500, 600);
  assertPillFollows(win, 3 - 2 * along, 'info');
  touch(win, 'touchend', info, 600);
  assertRestsOn(win, 'chat');
  swipe(win, chat, 300, 500);
  drag(win, chats, 500, 400);
  assertPillFollows(win, along, 'chats');
  touch(win, 'touchend', chats, 400);
  assertRestsOn(win, 'chat');

  // The page changes under a finger that holds a card (the agent
  // opens a file): the buttons say so at once, and the pill stays the
  // finger's until it lifts.
  drag(win, chat, 500, 400);
  openFile(win, 'notes.txt');
  assert.deepStrictEqual(nav(win), {
    pos: 1 + 2 * along,
    current: 'file',
    dragging: true,
    file: true,
  });
  touch(win, 'touchcancel', chat, 400);
  assertRestsOn(win, 'file', true);

  // An open file is the card between the chat and the task info: the
  // pill goes one button along, with the cover.
  const file = byId(win, 'content-tab-area');
  drag(win, file, 500, 400);
  assertPillFollows(win, 2 + along, 'file', true);
  touch(win, 'touchmove', file, 600);
  assertPillFollows(win, 2 - along, 'file', true);
  assert.deepStrictEqual(heldCards(win), {
    'card-cover': 'translateX(calc(-100% + 90px))',
  });
  touch(win, 'touchend', file, 600);
  assertRestsOn(win, 'chat', true);
  drag(win, chat, 500, 400);
  assertPillFollows(win, 1 + along, 'chat', true);
  touch(win, 'touchend', chat, 400);
  assertRestsOn(win, 'file', true);
  win.close();
  console.log('  ok - the pill follows the finger and lands with the card');
}

async function testAPressOnTheSwitcherTurnsToItsCard() {
  const {win} = phonePage();
  const btns = navButtons(win);
  const cover = byId(win, 'card-cover');
  const style = win.document.createElement('style');
  style.textContent = '#card-cover { transition-duration: 0.02s; }';
  win.document.head.appendChild(style);

  // A drawer's button brings that drawer in, from any card.
  click(win, btns.info);
  assertRestsOn(win, 'info');
  click(win, btns.chats);
  assertRestsOn(win, 'chats');
  click(win, btns.info.querySelector('.phone-nav-label'));
  assertRestsOn(win, 'info');
  click(win, btns.chat);
  assertRestsOn(win, 'chat');
  // The button of the card on view turns nothing, nor does the File
  // button while no file is open, nor the bar between its buttons.
  [
    btns.chat,
    btns.file,
    btns.file.querySelector('.phone-nav-label'),
    byId(win, 'phone-nav-pill'),
    byId(win, 'phone-nav'),
  ].forEach(target => {
    click(win, target);
    assertRestsOn(win, 'chat');
    assert.deepStrictEqual(heldCards(win), {});
    assert.strictEqual(cover.className, '');
  });

  // Between the chat and the file the cover comes in, as for a swipe:
  // the pill sets out with it, and the card changes once it is in.
  openFile(win, 'notes.txt');
  click(win, btns.chat);
  assert.strictEqual(cover.className, 'from-left turning');
  assert.strictEqual(cover.textContent, 'Chat A');
  assert.strictEqual(screen(win), 'file', 'the file stays until then');
  assert.deepStrictEqual(nav(win), {
    pos: 1,
    current: 'chat',
    dragging: false,
    file: true,
  });
  await sleep(60);
  assert.strictEqual(cover.className, 'leaving');
  assertRestsOn(win, 'chat', true);
  click(win, btns.file);
  assert.strictEqual(cover.className, 'turning');
  assert.strictEqual(cover.textContent, 'notes.txt');
  assert.strictEqual(screen(win), 'chat');
  assert.strictEqual(nav(win).pos, 2);
  // A press before the cover is in ends that turn first.
  click(win, btns.info);
  assert.strictEqual(cover.className, 'leaving');
  assertRestsOn(win, 'info', true);
  await sleep(60);
  assertRestsOn(win, 'info', true);
  assert.ok(
    win.document.querySelector('#tab-list .chat-tab.active.content-tab'),
    'the file came under the cover, and the task info over it',
  );

  // From a drawer the chat and the file need no cover: the drawer
  // leaves, and the one asked for is under it.
  click(win, btns.chat);
  assertRestsOn(win, 'chat', true);
  assert.strictEqual(cover.className, 'leaving');
  click(win, btns.chats);
  click(win, btns.file);
  assertRestsOn(win, 'file', true);
  assert.strictEqual(cover.className, 'leaving');

  // A button of the composer's that brings a drawer in ends a turn
  // under way as the switcher's do: its drawer is still in when the
  // cover's time is up, over the card that turn went to...
  const burger = byId(win, 'menu-btn');
  const infoBtn = byId(win, 'meta-drawer-btn');
  click(win, btns.chat);
  assert.strictEqual(cover.className, 'from-left turning');
  click(win, burger);
  assert.strictEqual(cover.className, 'leaving');
  assertRestsOn(win, 'chats', true);
  await sleep(60);
  assertRestsOn(win, 'chats', true);
  click(win, burger);
  assertRestsOn(win, 'chat', true);
  // ...and so is the drawer of a second press that comes at once.
  click(win, btns.file);
  assert.strictEqual(cover.className, 'turning');
  click(win, infoBtn);
  assert.strictEqual(cover.className, 'leaving');
  assertRestsOn(win, 'info', true);
  click(win, burger);
  await sleep(60);
  assertRestsOn(win, 'chats', true);
  click(win, burger);
  assertRestsOn(win, 'file', true);

  // The only file on show goes while the cover comes in for it (the
  // agent closes its browser tab): the chat stays, and the switcher
  // says so.
  click(
    win,
    win.document.querySelector('#tab-list .content-tab .chat-tab-close'),
  );
  assertRestsOn(win, 'chat');
  send(win, {
    type: 'openBrowserTab',
    tab_id: 'browser__1',
    url: 'https://example.com',
    title: 'Example',
  });
  assertRestsOn(win, 'chat', true);
  click(win, btns.file);
  assert.strictEqual(cover.className, 'turning');
  assert.strictEqual(nav(win).pos, 2);
  send(win, {type: 'closeBrowserTab', tab_id: 'browser__1'});
  await sleep(60);
  assert.strictEqual(cover.className, 'leaving');
  assertRestsOn(win, 'chat');

  // The last chat is closed on another surface while a file is on
  // view: the Agent button turns to a fresh chat, on its welcome
  // screen.  The cover wears its name, and the pill stays under it.
  openFile(win, 'notes.txt');
  send(win, {type: 'tabs_state', tabs: []});
  assertRestsOn(win, 'file', true);
  click(win, btns.chat);
  assert.strictEqual(cover.className, 'from-left turning');
  assert.strictEqual(cover.textContent, 'new chat');
  assert.strictEqual(screen(win), 'file', 'the file stays until then');
  assert.strictEqual(nav(win).pos, 1);
  await sleep(60);
  assert.strictEqual(cover.className, 'leaving');
  assertRestsOn(win, 'chat', true);
  assert.deepStrictEqual(chatTitles(win), ['new chat']);
  assert.notStrictEqual(byId(win, 'welcome').style.display, 'none');
  win.close();
  console.log('  ok - a press on the switcher turns to its card');
}

function testLeftAndRightMoveAlongTheSwitcher() {
  const {win} = phonePage();
  const btns = navButtons(win);
  const doc = win.document;

  /** *key* goes down on the button in focus; the screen whose button
   *  has the focus after it, and whether the key was the bar's. */
  const press = (key, mods) => {
    const e = keyDown(win, doc.activeElement, key, mods);
    return [doc.activeElement.dataset.screen, e.defaultPrevented];
  };

  // The buttons are tab stops of their own; Left and Right step along
  // them and stop at the ends.  The Content button is a stop with no file
  // open too: a press on it says how one is opened.
  btns.chat.focus();
  assert.deepStrictEqual(press('ArrowRight'), ['file', true]);
  assert.deepStrictEqual(press('ArrowRight'), ['info', true]);
  assert.deepStrictEqual(press('ArrowRight'), ['info', false]);
  assert.deepStrictEqual(press('ArrowLeft'), ['file', true]);
  assert.deepStrictEqual(press('ArrowLeft'), ['chat', true]);
  assert.deepStrictEqual(press('ArrowLeft'), ['chats', true]);
  assert.deepStrictEqual(press('ArrowLeft'), ['chats', false]);
  // Other keys and chords are not the bar's.
  assert.deepStrictEqual(press('ArrowDown'), ['chats', false]);
  assert.deepStrictEqual(press('ArrowRight', {altKey: true}), ['chats', false]);
  assert.deepStrictEqual(press('ArrowRight', {ctrlKey: true}), ['chats', false]);
  assert.deepStrictEqual(press('ArrowRight', {metaKey: true}), ['chats', false]);
  // The focus turns no card: a press does.
  assertRestsOn(win, 'chat');

  // Nor does it with a file open.
  openFile(win, 'notes.txt');
  btns.chat.focus();
  assert.deepStrictEqual(press('ArrowRight'), ['file', true]);
  assertRestsOn(win, 'file', true);
  win.close();
  console.log('  ok - Left and Right move along the switcher');
}

async function runTests() {
  testTheSwitcherShowsTheCardOnView();
  testThePillFollowsTheFingerAndLandsWithTheCard();
  await testAPressOnTheSwitcherTurnsToItsCard();
  testLeftAndRightMoveAlongTheSwitcher();
  testTheChatsAndTheTaskInfoFollowTheFinger();
  testTheCoverStandsInForTheChatAndTheFile();
  await testTheTabChangesOnceTheCoverIsIn();
  await testASwipeThatTakesGhostTextLetsTheCardGo();
  testNoCardMovesWhereASwipeDoesNotCount();
  testAPreviewFrameReportsItsSwipesAndDrags();
  await testATurnGivesTheWindowBackFromTheFile();
}

runTests()
  .then(() => console.log('mobileCards.test.js: all tests passed'))
  .catch(err => {
    console.error(err);
    process.exit(1);
  });
