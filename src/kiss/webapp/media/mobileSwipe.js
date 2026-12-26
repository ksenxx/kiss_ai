// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// Horizontal swipe detection for the phone layout of the remote webapp.
// main.js turns each swipe into a step between its four full-screen
// cards (chats, chat, file, task info), and moves the card a finger is
// turning to along with the finger:
//
//   MobileSwipe.install(document, (direction, e) => {...}, {
//     ignore: '#task-input, .browser-url',    // touches here never swipe
//     scrollPositions: () => new Map(...),    // sideways scroll offsets
//                                             // the DOM cannot report
//     onDrag: (dx, e) => {...},               // the finger drags sideways
//     onDragEnd: lifted => {...},             // and that drag is over
//   });
//
// `direction` is 'left' (the finger moved right to left) or 'right';
// `e` is the touch event that ended the swipe, whose target is the
// element the finger went down on (main.js asks the daemon about a
// swipe that began on a streamed browser page).
// A touch is a swipe when one finger travels at least SWIPE_MIN_PX
// sideways, clearly more sideways than up or down, within
// SWIPE_MAX_MS, and nothing under it used the drag for itself:
//
//   * a second finger at any point (a pinch) cancels it;
//   * a touch that starts inside an `ignore` element is left to that
//     element (the composer's own swipe gestures, the text of the
//     browser tab's address field);
//   * a box that scrolls sideways (overflow-x, or the page itself)
//     with the finger in it (it holds the element under the finger,
//     which is not the touch's target where the browser gave the
//     touch to a control beside the finger: Chromium does, within
//     10px of one) and did scroll during the touch, or any
//     `scrollPositions()` entry that changed (a Monaco editor scrolls
//     sideways through transforms, not scrollLeft), means the finger
//     was scrolling, not swiping, also when the scroll is back where
//     it started by the time the finger lifts; an entry that came or
//     went during the touch (an editor the page made or closed under
//     the finger) is no scroll;
//   * a text selection made during the touch (long-press then drag)
//     is a selection, not a swipe;
//   * a lift whose default a listener before this one prevented (a
//     box that took its ghost text on it: textAutocomplete.js) was
//     that listener's.
//
// A page may take the element the finger went down on out of the
// document while the finger is down (it redraws what is under it).  The
// browser then sends the rest of that touch to the element alone, and
// nothing bubbles to the document, so the detector listens at the
// element too, for as long as it follows the touch, and hears there
// what the document did not: the finger is followed to its end, and
// each of its moves counts once.
//
// A page that passes `onDrag` also hears the finger on its way: once
// it is DRAG_SLOP_PX sideways of where it went down, and clearly more
// sideways than up or down, every move calls `onDrag(dx, e)` with the
// sideways travel past that slop (negative: to the left; 0 back inside
// it) and the move's event.  `onDragEnd(lifted)` ends the drag, once:
// with true when the finger lifted from a touch that was all its own
// (after `onSwipe`, when the touch was a swipe), with false when the
// touch turned out to be something else (a second finger, a scroll, a
// selection, the system taking the finger).
// A finger that moves what is under it drags nothing, so no move is
// reported while a sideways scroller under the finger has more to
// show that way (it scrolls; at its end the finger drags).  The first
// move that would count is held back as well: an editor that scrolls
// by script does so on that very move, after these listeners have
// seen it, and the next move finds the scroll.
//
// The listeners are capture-phase and passive: a target that stops
// propagation (Monaco's gesture handling) still lets them see the
// touch, and nothing here delays scrolling.
//
// A rendered .md / .html file is a sandboxed iframe (an opaque origin
// the page cannot script) that fills the file screen, and its touches
// never reach this document.  MobileSwipe.bootstrapHtml() is the same
// detector as a <script> for that document (built from these very
// functions, so the two cannot drift apart); it posts each swipe to
// the parent as {kissMobileSwipe: 'left' | 'right'}, each drag as
// {kissMobileDrag: dx} and its end as {kissMobileDragEnd: lifted}, and
// the parent honours only messages from the iframe it is showing.

(function (global) {
  'use strict';

  const SWIPE_MIN_PX = 60;
  const SWIPE_MAX_MS = 1500;
  // Sideways travel must exceed vertical travel by this factor.
  const SWIPE_AXIS_RATIO = 1.5;
  // A sideways drag is reported from this far on: nearer to where the
  // finger went down it may be a tap, or the start of a scroll.
  const DRAG_SLOP_PX = 10;

  /** Whether *el* can scroll sideways: content wider than its box and
   *  overflow-x auto or scroll.  The document's scrolling element
   *  scrolls the viewport, where `visible` means auto, so it scrolls
   *  unless its overflow-x is hidden or clip. */
  function scrollsSideways(el) {
    if (!el || el.nodeType !== 1) return false;
    if (el.scrollWidth <= el.clientWidth + 1) return false;
    const overflowX = global.getComputedStyle(el).overflowX;
    if (el === el.ownerDocument.scrollingElement) {
      return overflowX !== 'hidden' && overflowX !== 'clip';
    }
    return overflowX === 'auto' || overflowX === 'scroll';
  }

  /** The sideways-scrollable ancestors of *target* with their current
   *  scrollLeft, innermost first. */
  function sidewaysScrollers(target) {
    const out = [];
    for (let el = target; el; el = el.parentNode) {
      if (scrollsSideways(el)) out.push({el, left: el.scrollLeft});
    }
    return out;
  }

  /** Whether *el*, which scrolls sideways, has more to show to a
   *  finger that moves *dx* px sideways: it scrolls under that finger
   *  then.  A right-to-left box counts scrollLeft down from 0, its
   *  right end. */
  function hasRoom(el, dx) {
    const max = el.scrollWidth - el.clientWidth;
    const rtl = global.getComputedStyle(el).direction === 'rtl';
    const left = rtl ? max + el.scrollLeft : el.scrollLeft;
    return dx < 0 ? left < max - 1 : left > 1;
  }

  /**
   * The selection's end points, or null while nothing is selected: a
   * touch that leaves a selection other than the one it found (text
   * selected, or a handle of the selection dragged) is not a swipe.
   */
  function selectionEnds() {
    const sel = global.getSelection ? global.getSelection() : null;
    if (!sel || sel.isCollapsed) return null;
    return [sel.anchorNode, sel.anchorOffset, sel.focusNode, sel.focusOffset];
  }

  /** Whether the arrays *a* and *b* hold the same items (by identity). */
  function sameNumbers(a, b) {
    if (a.length !== b.length) return false;
    for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
    return true;
  }

  /** Whether a scroller of *before* (a Map of scroller to offset) has
   *  another offset in *now*: one that came or went in between did
   *  not scroll. */
  function scrolled(before, now) {
    for (const [scroller, left] of before) {
      if (now.has(scroller) && now.get(scroller) !== left) return true;
    }
    return false;
  }

  /**
   * Watch *root* for horizontal swipes and report each to *onSwipe*.
   *
   * @param {EventTarget} root Where the touch listeners go (document).
   * @param {function(string, TouchEvent): void} onSwipe Called with
   *   'left' or 'right' and the ending touch event.
   * @param {{ignore?: string,
   *   scrollPositions?: function(): Map<object, number>,
   *   onDrag?: function(number, TouchEvent): void,
   *   onDragEnd?: function(boolean): void}}
   *   [options] `ignore`: a selector; a touch that starts inside a
   *   matching element never swipes.  `scrollPositions`: returns the
   *   sideways scroll offset of each scroller the DOM cannot report;
   *   an offset that changed during the touch means it scrolled.
   *   `onDrag`: called with the sideways travel past DRAG_SLOP_PX and
   *   the move's event while the finger drags sideways.  `onDragEnd`:
   *   called when that drag is over, with whether the finger lifted
   *   from a touch that was all its own.
   *   The listeners live as long as *root* (a page installs once);
   *   those at the element a finger went down on, as long as the
   *   detector follows that touch.
   */
  function install(root, onSwipe, options) {
    const ignore = (options && options.ignore) || '';
    const scrollPositions =
      (options && options.scrollPositions) || (() => new Map());
    const onDrag = options && options.onDrag;
    const onDragEnd = (options && options.onDragEnd) || (() => {});
    const opts = {capture: true, passive: true};
    let touch = null;

    /** Forget the touch, and listen at its target no more.  Returns
     *  what was kept of it: null when no touch was followed. */
    function forget() {
      const start = touch;
      touch = null;
      if (start) {
        for (const type of Object.keys(afterRemoval)) {
          start.target.removeEventListener(type, onRemovedTarget, opts);
        }
      }
      return start;
    }

    /** Forget the touch; a drag reported for it ends here. */
    function cancel() {
      const start = forget();
      if (start && start.dragging) onDragEnd(false);
    }

    function onStart(e) {
      // A touch whose end never came (the finger lifted where this
      // document does not hear it) is over now.
      cancel();
      if (e.touches.length !== 1) return;
      const target = e.target;
      if (
        ignore &&
        target &&
        typeof target.closest === 'function' &&
        target.closest(ignore)
      ) {
        return;
      }
      const t = e.touches[0];
      // What the browser scrolls is under the finger (a document
      // without layout cannot say what is: the target stands in).
      const under = root.elementFromPoint
        ? root.elementFromPoint(t.clientX, t.clientY)
        : null;
      touch = {
        target,
        x: t.clientX,
        y: t.clientY,
        at: Date.now(),
        scrollers: sidewaysScrollers(under || target),
        positions: scrollPositions(),
        selection: selectionEnds(),
        armed: false,
        dragging: false,
      };
      // On the target until the touch is forgotten (forget).
      for (const type of Object.keys(afterRemoval)) {
        target.addEventListener(type, onRemovedTarget, opts);
      }
    }

    /** Whether the finger of the touch *start* did something else than
     *  swipe: content has scrolled sideways since it went down, or the
     *  selection is another than the one it found. */
    function used(start) {
      if (
        start.scrollers.some(s => s.el.scrollLeft !== s.left) ||
        scrolled(start.positions, scrollPositions())
      ) {
        return true;
      }
      const selection = selectionEnds();
      return Boolean(
        selection &&
        !(start.selection && sameNumbers(start.selection, selection)),
      );
    }

    /** A scroll or a selection seen while the finger is down ends the
     *  touch for good: the finger may bring the content back before
     *  it lifts. */
    function onScroll() {
      if (touch && used(touch)) cancel();
    }

    /** Report where the finger *t* of the touch *start* is to onDrag.
     *  The drag begins with the second move that has the finger
     *  DRAG_SLOP_PX sideways of where it went down, clearly more
     *  sideways than up or down, and nothing to scroll that way; the
     *  first such move leaves an editor that scrolls by script the
     *  time to do so (onScroll then ends the touch). */
    function drag(start, t, e) {
      const dx = t.clientX - start.x;
      const dy = t.clientY - start.y;
      if (!start.dragging) {
        if (
          Math.abs(dx) < DRAG_SLOP_PX ||
          Math.abs(dx) < Math.abs(dy) * SWIPE_AXIS_RATIO ||
          start.scrollers.some(s => hasRoom(s.el, dx))
        ) {
          return;
        }
        if (!start.armed) {
          start.armed = true;
          return;
        }
        start.dragging = true;
      }
      const past = Math.abs(dx) - DRAG_SLOP_PX;
      onDrag(past > 0 ? Math.sign(dx) * past : 0, e);
    }

    function onMove(e) {
      if (e.touches.length !== 1) return cancel();
      onScroll();
      if (touch && onDrag) drag(touch, e.touches[0], e);
    }

    function onEnd(e) {
      const start = forget();
      if (!start) return;
      const lifted =
        !e.defaultPrevented &&
        !e.touches.length &&
        e.changedTouches.length === 1 &&
        !used(start);
      if (lifted) {
        const t = e.changedTouches[0];
        const dx = t.clientX - start.x;
        const dy = t.clientY - start.y;
        if (
          Math.abs(dx) >= SWIPE_MIN_PX &&
          Math.abs(dx) >= Math.abs(dy) * SWIPE_AXIS_RATIO &&
          Date.now() - start.at <= SWIPE_MAX_MS
        ) {
          onSwipe(dx < 0 ? 'left' : 'right', e);
        }
      }
      if (start.dragging) onDragEnd(lifted);
    }

    // What hears the rest of a touch whose target has left the
    // document: the browser sends it to that target alone, not through
    // *root*.  An event that did come through *root* was heard there,
    // also when the page has taken the target out of the document
    // since (in its onDrag, say): it is not heard here again.
    const afterRemoval = {
      touchmove: onMove,
      touchend: onEnd,
      touchcancel: cancel,
    };
    function onRemovedTarget(e) {
      if (!e.composedPath().includes(root)) afterRemoval[e.type](e);
    }

    root.addEventListener('touchstart', onStart, opts);
    root.addEventListener('touchmove', onMove, opts);
    root.addEventListener('scroll', onScroll, opts);
    root.addEventListener('touchend', onEnd, opts);
    root.addEventListener('touchcancel', cancel, opts);
  }

  /** Report a swipe made inside a preview iframe to its parent. */
  function postSwipeToParent(direction) {
    global.parent.postMessage({kissMobileSwipe: direction}, '*');
  }

  /** Report a sideways drag inside a preview iframe to its parent. */
  function postDragToParent(dx) {
    global.parent.postMessage({kissMobileDrag: dx}, '*');
  }

  /** Report the end of that drag to the parent. */
  function postDragEndToParent(lifted) {
    global.parent.postMessage({kissMobileDragEnd: lifted}, '*');
  }

  /**
   * The detector as a `<script>` for a sandboxed preview document: it
   * installs itself on that document and posts every swipe and drag to
   * the parent window (see postSwipeToParent).
   *
   * @returns {string} HTML to append to the preview's body.
   */
  function bootstrapHtml() {
    return (
      '\n<script data-sorcar-swipe>' + BOOTSTRAP_SOURCE + '<' + '/script>\n'
    );
  }

  // The exact source shipped into the iframe: the functions above,
  // serialised, so the iframe's detector is this one.
  const BOOTSTRAP_SOURCE =
    '(function(global){"use strict";' +
    'var SWIPE_MIN_PX=' +
    SWIPE_MIN_PX +
    ';' +
    'var SWIPE_MAX_MS=' +
    SWIPE_MAX_MS +
    ';' +
    'var SWIPE_AXIS_RATIO=' +
    SWIPE_AXIS_RATIO +
    ';' +
    'var DRAG_SLOP_PX=' +
    DRAG_SLOP_PX +
    ';' +
    scrollsSideways.toString() +
    sidewaysScrollers.toString() +
    hasRoom.toString() +
    selectionEnds.toString() +
    sameNumbers.toString() +
    scrolled.toString() +
    install.toString() +
    postSwipeToParent.toString() +
    postDragToParent.toString() +
    postDragEndToParent.toString() +
    'install(document,postSwipeToParent,' +
    '{onDrag:postDragToParent,onDragEnd:postDragEndToParent});' +
    '})(window);';

  global.MobileSwipe = {install, bootstrapHtml};
})(typeof window !== 'undefined' ? window : globalThis);
