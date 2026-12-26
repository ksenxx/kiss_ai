// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

'use strict';

// Audit 2026-10-12 (webapp media): mobileSwipe.js had no end-to-end
// test.  `MobileSwipe.install` is called once per page (main.js) and
// once per preview iframe (bootstrapHtml) and its listeners live as
// long as the document, so every rule the detector applies is driven
// here through real touch events on a jsdom document:
//
//   * a fast sideways drag of SWIPE_MIN_PX (60) or more is a swipe,
//     'left' when the finger moved right to left; the touch event
//     that ended it comes with it;
//   * a short, slow, or mostly vertical drag is not;
//   * a touch that starts inside an `ignore` element is not;
//   * a second finger (pinch) cancels the touch;
//   * a sideways scroller that moved, or a `scrollPositions()` entry
//     that changed, means the finger scrolled, also when it is back
//     where it started as the finger lifts; a scroller that
//     `scrollPositions()` names for the first time during the touch,
//     or no more (an editor the page made or closed under the
//     finger), did not scroll;
//   * a selection made during the touch is a selection;
//   * touchcancel forgets the touch;
//   * a finger whose target the page takes out of the document is
//     followed to its end: the rest of that touch goes to the target
//     alone, where nothing bubbles to the document.  A move the
//     document heard counts once, also when the page took the target
//     out while it was told of that move, and once the touch is over
//     nothing is heard at its target any more;
//   * a page that asks (`onDrag`, `onDragEnd`) hears the finger drag
//     sideways: from DRAG_SLOP_PX (10) on, how far past it, until the
//     finger lifts (after the swipe, when it was one) or the touch
//     turns out to be something else;
//   * a finger that moves what is under it drags nothing: the first
//     move past the slop is held back (an editor that scrolls by
//     script does so on that move), and no move counts while a
//     sideways scroller under the finger has more to show that way;
//   * bootstrapHtml() carries the detector into a preview document and
//     that copy posts {kissMobileSwipe}, {kissMobileDrag} and
//     {kissMobileDragEnd} to the parent.

const assert = require('assert');
const fs = require('fs');
const path = require('path');
const {JSDOM} = require('jsdom');

const MEDIA = path.join(__dirname, '..', 'media');
const SOURCE = fs.readFileSync(path.join(MEDIA, 'mobileSwipe.js'), 'utf8');

// The instant every page's clock stands at.
const FROZEN_NOW_MS = 1_700_000_000_000;

/**
 * Stop `win`'s clock.  The detector times a touch with the page's
 * `Date.now`: on a running clock a stall of the run between two touch
 * events turns a fast drag into a slow one.  The slow-drag cases move
 * the clock themselves.
 */
function freezeNow(win) {
  win.Date.now = () => FROZEN_NOW_MS;
}

function makePage(html) {
  const dom = new JSDOM(html || '<!DOCTYPE html><body><div id="page"></div></body>', {
    runScripts: 'outside-only',
    pretendToBeVisual: true,
  });
  freezeNow(dom.window);
  dom.window.eval(SOURCE);
  return dom.window;
}

function touchEvent(win, type, target, points, changed) {
  const e = new win.Event(type, {bubbles: true, cancelable: true});
  Object.defineProperty(e, 'touches', {value: points});
  Object.defineProperty(e, 'changedTouches', {value: changed || points});
  target.dispatchEvent(e);
}

function point(x, y) {
  return {clientX: x, clientY: y};
}

/** One finger down at (x0, y0), up at (x1, y1). */
function drag(win, target, x0, y0, x1, y1) {
  touchEvent(win, 'touchstart', target, [point(x0, y0)]);
  touchEvent(win, 'touchmove', target, [point(x1, y1)]);
  touchEvent(win, 'touchend', target, [], [point(x1, y1)]);
}

function testSwipeRules() {
  const win = makePage();
  const doc = win.document;
  const page = doc.getElementById('page');
  const swipes = [];
  let ended = null;
  win.MobileSwipe.install(doc, (dir, e) => {
    swipes.push(dir);
    ended = e;
  });

  drag(win, page, 300, 100, 100, 110);
  assert.deepStrictEqual(swipes, ['left'], 'right-to-left is left');
  // main.js reads where the finger went down from the event that ended
  // the swipe: on a streamed browser page the daemon has a say.
  assert.strictEqual(ended && ended.type, 'touchend');
  assert.strictEqual(ended.target, page, 'where the finger went down');
  drag(win, page, 100, 100, 200, 100);
  assert.strictEqual(swipes[1], 'right', 'left-to-right is right');

  drag(win, page, 100, 100, 150, 100);
  assert.strictEqual(swipes.length, 2, 'a 50px drag is too short');
  drag(win, page, 100, 100, 200, 180);
  assert.strictEqual(swipes.length, 2, 'a mostly vertical drag is a scroll');
  // A finger that lifts without a change list, or two fingers lifting.
  touchEvent(win, 'touchstart', page, [point(100, 100)]);
  touchEvent(win, 'touchend', page, [], []);
  assert.strictEqual(swipes.length, 2, 'no changed touch, no swipe');

  // A pinch cancels the touch even when one finger lifts first.
  touchEvent(win, 'touchstart', page, [point(300, 100)]);
  touchEvent(win, 'touchmove', page, [point(250, 100), point(260, 120)]);
  touchEvent(win, 'touchend', page, [], [point(100, 100)]);
  assert.strictEqual(swipes.length, 2, 'a pinch is not a swipe');
  touchEvent(win, 'touchstart', page, [point(300, 100), point(310, 100)]);
  touchEvent(win, 'touchend', page, [], [point(100, 100)]);
  assert.strictEqual(swipes.length, 2, 'a two-finger start is not a swipe');

  // touchcancel forgets the touch.
  touchEvent(win, 'touchstart', page, [point(300, 100)]);
  touchEvent(win, 'touchcancel', page, []);
  touchEvent(win, 'touchend', page, [], [point(100, 100)]);
  assert.strictEqual(swipes.length, 2, 'a cancelled touch is not a swipe');

  // A slow drag is not a swipe (the detector reads the page's own clock).
  const frozenNow = win.Date.now;
  let now = frozenNow();
  win.Date.now = () => now;
  try {
    touchEvent(win, 'touchstart', page, [point(300, 100)]);
    now += 1600;
    touchEvent(win, 'touchend', page, [], [point(100, 100)]);
    assert.strictEqual(swipes.length, 2, 'a 1.6s drag is too slow');
    touchEvent(win, 'touchstart', page, [point(300, 100)]);
    now += 1400;
    touchEvent(win, 'touchend', page, [], [point(100, 100)]);
    assert.strictEqual(swipes.length, 3, 'a 1.4s drag is in time');
  } finally {
    win.Date.now = frozenNow;
  }
}

function testIgnoreAndScrollers() {
  const win = makePage(
    '<!DOCTYPE html><body>' +
      '<textarea id="task-input"></textarea>' +
      '<div id="wide" style="overflow-x: auto"><span id="inner">x</span></div>' +
      '<div id="plain"></div>' +
      '</body>',
  );
  const doc = win.document;
  const swipes = [];
  // The offsets of the scrollers the DOM cannot report: a scroller is
  // its place in the list.
  let positions = [0];
  win.MobileSwipe.install(doc, dir => swipes.push(dir), {
    ignore: '#task-input',
    scrollPositions: () => new Map(positions.entries()),
  });

  drag(win, doc.getElementById('task-input'), 300, 100, 100, 100);
  assert.deepStrictEqual(swipes, [], 'a touch in an ignored element never swipes');

  // A sideways scroller under the finger that scrolled during the touch.
  const wide = doc.getElementById('wide');
  Object.defineProperty(wide, 'scrollWidth', {value: 1000});
  Object.defineProperty(wide, 'clientWidth', {value: 300});
  const inner = doc.getElementById('inner');
  touchEvent(win, 'touchstart', inner, [point(300, 100)]);
  wide.scrollLeft = 120;
  touchEvent(win, 'touchend', inner, [], [point(100, 100)]);
  assert.deepStrictEqual(swipes, [], 'a scrolled ancestor means scrolling');
  // The same scroller left alone: a swipe.
  touchEvent(win, 'touchstart', inner, [point(300, 100)]);
  touchEvent(win, 'touchend', inner, [], [point(100, 100)]);
  assert.deepStrictEqual(swipes, ['left'], 'an unscrolled scroller still swipes');

  // Out and back: the scroller (seen by its scroll event) or the
  // position (seen by a move) is where it started when the finger lifts.
  const plain = doc.getElementById('plain');
  touchEvent(win, 'touchstart', inner, [point(200, 100)]);
  wide.scrollLeft += 80;
  wide.dispatchEvent(new win.Event('scroll'));
  wide.scrollLeft -= 80;
  touchEvent(win, 'touchend', inner, [], [point(280, 100)]);
  wide.dispatchEvent(new win.Event('scroll')); // no finger down: nothing
  touchEvent(win, 'touchstart', plain, [point(200, 100)]);
  positions = [80];
  touchEvent(win, 'touchmove', plain, [point(120, 100)]);
  positions = [0];
  touchEvent(win, 'touchend', plain, [], [point(280, 100)]);
  assert.deepStrictEqual(swipes, ['left'], 'a scroll out and back is a scroll');

  // A scroll position the DOM cannot report (Monaco) that changed.
  touchEvent(win, 'touchstart', plain, [point(300, 100)]);
  positions = [40];
  touchEvent(win, 'touchend', plain, [], [point(100, 100)]);
  assert.deepStrictEqual(swipes, ['left'], 'a changed scrollPositions entry means scrolling');
  // A scroller that came during the touch (an editor the page made
  // under the finger) or went (one it closed) did not scroll.
  touchEvent(win, 'touchstart', plain, [point(300, 100)]);
  positions = [40, 0];
  touchEvent(win, 'touchmove', plain, [point(200, 100)]);
  touchEvent(win, 'touchend', plain, [], [point(100, 100)]);
  assert.deepStrictEqual(swipes, ['left', 'left'], 'a new scrollPositions entry is no scroll');
  touchEvent(win, 'touchstart', plain, [point(300, 100)]);
  positions = [40];
  touchEvent(win, 'touchend', plain, [], [point(100, 100)]);
  assert.deepStrictEqual(swipes.splice(1), ['left', 'left'], 'an entry that is gone is no scroll');

  // A selection made during the touch (long-press then drag).
  const sel = win.getSelection();
  touchEvent(win, 'touchstart', plain, [point(300, 100)]);
  const range = doc.createRange();
  range.selectNodeContents(inner);
  sel.removeAllRanges();
  sel.addRange(range);
  touchEvent(win, 'touchend', plain, [], [point(100, 100)]);
  assert.deepStrictEqual(swipes, ['left'], 'selecting text is not swiping');
  // A selection that already existed before the touch does not block.
  touchEvent(win, 'touchstart', plain, [point(300, 100)]);
  touchEvent(win, 'touchend', plain, [], [point(100, 100)]);
  assert.deepStrictEqual(swipes, ['left', 'left'], 'an older selection does not block');
  // Dragging a handle of that selection (its range changes during the
  // touch) is selecting, not swiping.
  touchEvent(win, 'touchstart', plain, [point(300, 100)]);
  const wider = doc.createRange();
  wider.selectNodeContents(wide);
  sel.removeAllRanges();
  sel.addRange(wider);
  touchEvent(win, 'touchend', plain, [], [point(100, 100)]);
  assert.deepStrictEqual(swipes, ['left', 'left'], 'extending a selection is not swiping');
  // A selection cleared by the touch does not block.
  touchEvent(win, 'touchstart', plain, [point(300, 100)]);
  sel.removeAllRanges();
  touchEvent(win, 'touchend', plain, [], [point(100, 100)]);
  assert.deepStrictEqual(swipes, ['left', 'left', 'left'], 'a cleared selection does not block');
}

function testDragReports() {
  const win = makePage(
    '<!DOCTYPE html><body><div id="page"><span id="text">some text</span></div>' +
      '<div id="wide" style="overflow-x: auto"><span id="inner">x</span></div>' +
      '<div id="rtl" style="overflow-x: auto; direction: rtl">' +
      '<span id="rtl-inner">x</span></div>' +
      '</body>',
  );
  const doc = win.document;
  const page = doc.getElementById('page');
  const heard = [];
  let positions = [0];
  let dragTarget = null;
  win.MobileSwipe.install(doc, dir => heard.push(dir), {
    scrollPositions: () => new Map(positions.entries()),
    onDrag: (dx, e) => {
      heard.push(dx);
      dragTarget = e.target;
    },
    onDragEnd: lifted => heard.push(lifted ? 'lifted' : 'cancelled'),
  });
  const move = (x, y) => touchEvent(win, 'touchmove', page, [point(x, y)]);
  // The finger that is down on the page drags to x: in two moves,
  // since the first move past the slop is held back.
  const dragTo = x => {
    move(x, 100);
    move(x, 100);
  };
  const said = (expected, why) => {
    assert.deepStrictEqual(heard.splice(0), expected, why);
  };

  // Within the slop nothing is said, nor on the first move past it;
  // from the next move on, how far past the slop the finger is, to
  // either side of where it went down, and 0 back inside the slop.
  touchEvent(win, 'touchstart', page, [point(100, 100)]);
  move(108, 100);
  said([], 'a finger 8px along has not dragged yet');
  move(140, 100);
  said([], 'the first move past the slop is held back');
  move(150, 100);
  move(130, 102);
  move(95, 100);
  move(60, 100);
  said([40, 20, 0, -30], 'the travel past the slop, signed');
  assert.strictEqual(dragTarget, page, 'the move event comes with it');
  // A finger that lifts short of a swipe: the drag is over, no swipe.
  touchEvent(win, 'touchend', page, [], [point(60, 100)]);
  said(['lifted'], 'a short drag ends without a swipe');

  // A swipe is said before its drag ends.
  touchEvent(win, 'touchstart', page, [point(300, 100)]);
  dragTo(200);
  touchEvent(win, 'touchend', page, [], [point(200, 100)]);
  said([-90, 'left', 'lifted'], 'the swipe, then the end of its drag');
  // A swipe of one move is a swipe with no drag to end.
  touchEvent(win, 'touchstart', page, [point(300, 100)]);
  move(200, 100);
  touchEvent(win, 'touchend', page, [], [point(200, 100)]);
  said(['left'], 'one move is no drag');

  // A finger that moves up or down more than sideways drags nothing,
  // and a finger that lifts without having dragged ends nothing...
  touchEvent(win, 'touchstart', page, [point(100, 100)]);
  move(130, 140);
  move(130, 140);
  touchEvent(win, 'touchend', page, [], [point(130, 140)]);
  said([], 'a mostly vertical move is not a drag');
  // ...but a drag that began sideways goes on wherever the finger goes.
  touchEvent(win, 'touchstart', page, [point(100, 100)]);
  dragTo(160);
  move(160, 300);
  touchEvent(win, 'touchend', page, [], [point(160, 300)]);
  said([50, 50, 'lifted'], 'a drag keeps to its finger');

  // A second finger, the system taking the finger, or a new touch
  // while the last one never ended: the drag is cancelled, once.
  touchEvent(win, 'touchstart', page, [point(100, 100)]);
  dragTo(150);
  touchEvent(win, 'touchmove', page, [point(150, 100), point(160, 120)]);
  touchEvent(win, 'touchend', page, [], [point(150, 100)]);
  said([40, 'cancelled'], 'a second finger cancels the drag');
  touchEvent(win, 'touchstart', page, [point(100, 100)]);
  dragTo(150);
  touchEvent(win, 'touchcancel', page, []);
  said([40, 'cancelled'], 'touchcancel cancels the drag');
  touchEvent(win, 'touchstart', page, [point(100, 100)]);
  dragTo(150);
  touchEvent(win, 'touchstart', page, [point(300, 100)]);
  said([40, 'cancelled'], 'a new touch cancels the drag of a lost one');
  touchEvent(win, 'touchend', page, [], [point(300, 100)]);
  said([], 'the new touch has dragged nothing');

  // A finger that scrolls something sideways is not dragging: a drag
  // under way is cancelled, and the touch reports none after it.
  touchEvent(win, 'touchstart', page, [point(300, 100)]);
  dragTo(250);
  positions = [30];
  move(200, 100);
  positions = [0];
  move(150, 100);
  touchEvent(win, 'touchend', page, [], [point(150, 100)]);
  said([-40, 'cancelled'], 'a sideways scroll cancels the drag for good');
  // An editor that scrolls by script does so in its own listener,
  // after this one has seen the move.  The first move past the slop is
  // held back for it: a touch that scrolls from the start drags nothing.
  touchEvent(win, 'touchstart', page, [point(300, 100)]);
  move(250, 100);
  positions = [30];
  move(200, 100);
  move(150, 100);
  touchEvent(win, 'touchend', page, [], [point(150, 100)]);
  said([], 'a touch that scrolls from its first move drags nothing');

  // Content that scrolls sideways under the finger takes the drag
  // while it has more to show that way; at its end the finger drags.
  // (jsdom lays nothing out: the boxes get their widths here.)
  const dragOn = (target, from, to) => {
    touchEvent(win, 'touchstart', target, [point(from, 100)]);
    touchEvent(win, 'touchmove', target, [point(to, 100)]);
    touchEvent(win, 'touchmove', target, [point(to, 100)]);
    touchEvent(win, 'touchcancel', target, []);
    return heard.splice(0);
  };
  const dragged = dx => [dx, 'cancelled'];
  const wide = doc.getElementById('wide');
  const inner = doc.getElementById('inner');
  Object.defineProperty(wide, 'scrollWidth', {value: 1000});
  Object.defineProperty(wide, 'clientWidth', {value: 300});
  assert.deepStrictEqual(dragOn(inner, 300, 250), [], 'more on the right: it scrolls');
  assert.deepStrictEqual(dragOn(inner, 100, 150), dragged(40), 'its left end: a drag');
  wide.scrollLeft = 350;
  assert.deepStrictEqual(dragOn(inner, 300, 250), [], 'part way it scrolls left');
  assert.deepStrictEqual(dragOn(inner, 100, 150), [], 'and right');
  wide.scrollLeft = 700;
  assert.deepStrictEqual(dragOn(inner, 300, 250), dragged(-40), 'its right end: a drag');
  assert.deepStrictEqual(dragOn(inner, 100, 150), [], 'more on the left: it scrolls');
  // What scrolls is under the finger, also where the browser gave the
  // touch to a control beside it (jsdom lays nothing out: the page
  // says here what is under the finger).
  doc.elementFromPoint = () => inner;
  assert.deepStrictEqual(dragOn(page, 100, 150), [], 'the block under the finger scrolls');
  doc.elementFromPoint = () => null;
  assert.deepStrictEqual(dragOn(inner, 100, 150), [], "nothing under it: the target's block");
  delete doc.elementFromPoint;
  // A right-to-left box counts scrollLeft down from 0, its right end.
  const rtl = doc.getElementById('rtl');
  const rtlInner = doc.getElementById('rtl-inner');
  Object.defineProperty(rtl, 'scrollWidth', {value: 1000});
  Object.defineProperty(rtl, 'clientWidth', {value: 300});
  assert.deepStrictEqual(dragOn(rtlInner, 300, 250), dragged(-40), 'rtl, right end');
  assert.deepStrictEqual(dragOn(rtlInner, 100, 150), [], 'rtl, more on the left');
  rtl.scrollLeft = -700;
  assert.deepStrictEqual(dragOn(rtlInner, 300, 250), [], 'rtl, more on the right');
  assert.deepStrictEqual(dragOn(rtlInner, 100, 150), dragged(40), 'rtl, left end');
  // A drag that began at the block's end is the finger's: it goes on
  // when the finger turns back past where it went down, for as long as
  // the block stays where it is, and ends the moment the block scrolls.
  wide.scrollLeft = 0;
  touchEvent(win, 'touchstart', inner, [point(100, 100)]);
  touchEvent(win, 'touchmove', inner, [point(150, 100)]);
  touchEvent(win, 'touchmove', inner, [point(150, 100)]);
  touchEvent(win, 'touchmove', inner, [point(40, 100)]);
  wide.scrollLeft = 30;
  touchEvent(win, 'touchmove', inner, [point(30, 100)]);
  touchEvent(win, 'touchend', inner, [], [point(30, 100)]);
  said([40, -50, 'cancelled'], 'the finger keeps its drag until the block scrolls');

  // A finger that selects text is not dragging either, during the
  // drag...
  const sel = win.getSelection();
  const select = node => {
    const range = doc.createRange();
    range.selectNodeContents(node);
    sel.removeAllRanges();
    sel.addRange(range);
  };
  touchEvent(win, 'touchstart', page, [point(300, 100)]);
  dragTo(250);
  select(doc.getElementById('text'));
  move(200, 100);
  said([-40, 'cancelled'], 'a selection cancels the drag');
  touchEvent(win, 'touchend', page, [], [point(200, 100)]);
  // ...or after its last move: the finger lifts from a drag that does
  // not count.
  sel.removeAllRanges();
  touchEvent(win, 'touchstart', page, [point(300, 100)]);
  dragTo(100);
  select(doc.getElementById('text'));
  touchEvent(win, 'touchend', page, [], [point(100, 100)]);
  said([-190, 'cancelled'], 'a selection made as the finger lifts');
  sel.removeAllRanges();

  // A page that asks for the drags only (no onDragEnd) is not told
  // of their end.
  const quiet = makePage();
  const drags = [];
  quiet.MobileSwipe.install(quiet.document, () => {}, {onDrag: dx => drags.push(dx)});
  const quietPage = quiet.document.getElementById('page');
  touchEvent(quiet, 'touchstart', quietPage, [point(100, 100)]);
  touchEvent(quiet, 'touchmove', quietPage, [point(150, 100)]);
  touchEvent(quiet, 'touchmove', quietPage, [point(150, 100)]);
  touchEvent(quiet, 'touchend', quietPage, [], [point(150, 100)]);
  assert.deepStrictEqual(drags, [40]);
}

function testPreviewBootstrap() {
  const win = makePage();
  const html = win.MobileSwipe.bootstrapHtml().trim();
  assert.ok(html.startsWith('<script'), 'the bootstrap is a script tag');
  // Evaluate that script in a second document whose parent is a sink.
  // Its text lies in a block that scrolls sideways and stands at its
  // right end, so the copy asks every helper it was shipped with.
  const preview = new JSDOM(
    '<!DOCTYPE html><body><div id="wide" style="overflow-x: auto">' +
      '<p id="p">text</p></div></body>',
    {runScripts: 'outside-only'},
  ).window;
  const wide = preview.document.getElementById('wide');
  Object.defineProperty(wide, 'scrollWidth', {value: 1000});
  Object.defineProperty(wide, 'clientWidth', {value: 300});
  wide.scrollLeft = 700;
  freezeNow(preview);
  const posted = [];
  Object.defineProperty(preview, 'parent', {
    value: {postMessage: (msg, origin) => posted.push([msg, origin])},
  });
  const code = html.replace(/^<script[^>]*>/, '').replace(/<\/script>$/, '');
  preview.eval(code);
  const p = preview.document.getElementById('p');
  touchEvent(preview, 'touchstart', p, [point(300, 100)]);
  touchEvent(preview, 'touchmove', p, [point(200, 100)]);
  touchEvent(preview, 'touchmove', p, [point(100, 100)]);
  touchEvent(preview, 'touchend', p, [], [point(100, 100)]);
  // The messages are built in the preview realm: compare by value.
  // The drag is posted as it goes, the swipe before the drag's end.
  assert.deepStrictEqual(JSON.parse(JSON.stringify(posted)), [
    [{kissMobileDrag: -190}, '*'],
    [{kissMobileSwipe: 'left'}, '*'],
    [{kissMobileDragEnd: true}, '*'],
  ]);
}

function testTargetThatLeavesTheDocument() {
  const win = makePage(
    '<!DOCTYPE html><body><span id="lifted">a</span><span id="taken">b</span>' +
      '<div id="outer"><span id="inner">c</span></div><span id="redrawn">d</span>' +
      '<span id="ended">e</span><span id="cancelled">f</span><span id="replaced">g</span>' +
      '<div id="page"></div></body>',
  );
  const doc = win.document;
  const heard = [];
  let redrawOnDrag = false;
  win.MobileSwipe.install(doc, dir => heard.push(dir), {
    onDrag: (dx, e) => {
      heard.push(dx);
      if (redrawOnDrag) e.target.remove();
    },
    onDragEnd: lifted => heard.push(lifted ? 'lifted' : 'cancelled'),
  });
  // The page redraws what is under the finger: the element it went
  // down on leaves the document, and gets the rest of the touch.
  const dragAfterRemoval = target => {
    heard.length = 0;
    touchEvent(win, 'touchstart', target, [point(300, 100)]);
    target.remove();
    touchEvent(win, 'touchmove', target, [point(200, 100)]);
    touchEvent(win, 'touchmove', target, [point(200, 100)]);
  };
  const lifted = doc.getElementById('lifted');
  dragAfterRemoval(lifted);
  touchEvent(win, 'touchend', lifted, [], [point(200, 100)]);
  assert.deepStrictEqual(heard, [-90, 'left', 'lifted'], 'the drag and the swipe go on');
  const taken = doc.getElementById('taken');
  dragAfterRemoval(taken);
  touchEvent(win, 'touchcancel', taken, [], [point(200, 100)]);
  assert.deepStrictEqual(heard, [-90, 'cancelled'], 'the system taking the finger ends the drag');
  // A finger on what is inside an element another finger went down on
  // before, in a part of the page that left: each of its moves counts
  // once (a drag begins with the second).
  const outer = doc.getElementById('outer');
  const inner = doc.getElementById('inner');
  drag(win, outer, 300, 100, 300, 100);
  heard.length = 0;
  touchEvent(win, 'touchstart', inner, [point(300, 100)]);
  outer.remove();
  touchEvent(win, 'touchmove', inner, [point(200, 100)]);
  assert.deepStrictEqual(heard, [], 'one move inside an earlier target is one move');
  touchEvent(win, 'touchmove', inner, [point(200, 100)]);
  touchEvent(win, 'touchend', inner, [], [point(200, 100)]);
  assert.deepStrictEqual(heard, [-90, 'left', 'lifted'], 'and that finger is followed to its end');

  // The page redraws what is under the finger when it is told of a
  // drag: the move it was told of came through the document, and is
  // not heard again at the target, which has left the document by then.
  const redrawn = doc.getElementById('redrawn');
  redrawOnDrag = true;
  heard.length = 0;
  touchEvent(win, 'touchstart', redrawn, [point(300, 100)]);
  touchEvent(win, 'touchmove', redrawn, [point(200, 100)]);
  touchEvent(win, 'touchmove', redrawn, [point(150, 100)]);
  assert.strictEqual(redrawn.isConnected, false, 'the page took the target out');
  touchEvent(win, 'touchend', redrawn, [], [point(150, 100)]);
  assert.deepStrictEqual(heard, [-140, 'left', 'lifted'], 'a move the document heard is one move');
  redrawOnDrag = false;

  // The detector listens at a target while it follows the touch that
  // went down on it, and no longer: once that touch has ended, was
  // cancelled or gave way to a new one, what the element is sent is no
  // move of the finger that is followed now.
  const page = doc.getElementById('page');
  const over = {
    ended: el => touchEvent(win, 'touchend', el, [], [point(300, 100)]),
    cancelled: el => touchEvent(win, 'touchcancel', el, []),
    replaced: () => {},
  };
  for (const [id, end] of Object.entries(over)) {
    const el = doc.getElementById(id);
    touchEvent(win, 'touchstart', el, [point(300, 100)]);
    end(el);
    touchEvent(win, 'touchstart', page, [point(300, 100)]);
    el.remove();
    heard.length = 0;
    touchEvent(win, 'touchmove', el, [point(200, 100)]);
    touchEvent(win, 'touchmove', el, [point(200, 100)]);
    touchEvent(win, 'touchend', el, [], [point(200, 100)]);
    assert.deepStrictEqual(heard, [], `nothing is heard at the target of a touch that is ${id}`);
    touchEvent(win, 'touchend', page, [], [point(300, 100)]);
  }
}

testSwipeRules();
testIgnoreAndScrollers();
testDragReports();
testPreviewBootstrap();
testTargetThatLeavesTheDocument();
console.log('audit1012_media_mobile_swipe.test.js passed');
