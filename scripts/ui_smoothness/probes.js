// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// In-page probes of the UI smoothness harness (scripts/ui_smoothness).
//
// session.py adds this file to the page as an init script, so the probes
// exist before the first script of the page runs.  They only read the
// page: nothing here writes to the DOM, to a style or to the storage.
//
//   __smooth.start()        begin a measurement; what was collected before is dropped
//   __smooth.mark(name, o)  begin a phase of the scenario; o.moves lists the anchors
//                           the scenario moves on purpose, or is 'pointer' in a
//                           phase in which the pointer is held down and drags,
//                           o.follow says the reader is kept at the newest line,
//                           o.reader says the reader's line must stay where it is,
//                           o.layout_width names the width of the window at which
//                           the page changes its layout, where the phase drags the
//                           window's edge over it
//   __smooth.settle()       a promise for the next frame: drawn and sampled
//   __smooth.stop()         end the measurement and return its raw records
//   __smooth.boxes()        the anchors' boxes now (the round-trip check)
//
// What is measured, per animation frame, right after the frame was
// rendered (a task posted from requestAnimationFrame runs after the
// style, layout and paint of that frame, so the boxes read there are
// the ones on screen):
//
//   * the interval since the previous frame (frame pacing);
//   * the box of every anchor: the composer, its text field and Send,
//     the panels, the phone nav, the first and last row in view of the
//     transcript, the first row in view of the Chats list, the element
//     pressed last, and the scroll position of the transcript.  An
//     anchor that is in view and moved by more than MOVE_PX is
//     "allowed" when the phase says the scenario moves it, "animated"
//     when the transitions and animations that run account for the
//     move, and "unexpected" otherwise: that is a jump, unless the
//     user cannot see it;
//   * the elements that popped in or out;
//   * for a reader who scrolled up, the text line under a fixed point
//     of the transcript.
//
// WHAT ACCOUNTS FOR A MOVE.  That an animation runs somewhere excuses
// nothing.  A move is judged along each axis of the page by itself
// (across, down) and by amount, against what the running transitions
// and animations changed since the frame before:
//
//   * What an animation can move.  A slide (transform, translate) and
//     the offset of a positioned box move that box and what is in it.
//     A length of a box that is out of the flow (absolute, fixed)
//     changes that box alone.  Any other animated property of the
//     layout (a size, a margin, a padding, the tracks of a grid) moves
//     what is laid out with its element: all that is in the element
//     around it and, as long as that box itself changed its size in
//     this frame and is in the flow (it grew or shrank with what is in
//     it), all that is in the next one out.  A fade, a clip, a
//     property that only repaints and an animation on a pseudo-element
//     move nothing.
//   * How far.  A slide, an offset and a margin: as far as they
//     changed, along the axis they lie on (a slide: on both).  Every
//     other property of the layout: as far as the box of its element
//     changed in size, measured (the lengths such properties name do
//     not add up to it: a row of a grid that opens reads 2px in a
//     frame in which its box grows by 9px).  An animation that ended
//     went on to what its last keyframe names; one that the page took
//     off before its end moved nothing.  One that is first seen under
//     way set out from what its first keyframe names if it began since
//     the frame before (after a press a busy page may draw a few
//     frames in a row before the task that samples them here gets its
//     turn); how far one came that began earlier cannot be told.
//   * The verdict.  A move along an axis is the animations' doing when
//     the amounts of those that reach the anchor, summed, cover it (to
//     MOVE_PX).  A move along an axis that nothing can move the anchor
//     along is a jump, whatever runs elsewhere or along the other
//     axis, and so is one that is larger than the amounts.  Only where
//     an amount cannot be told (an animation first seen under way that
//     began earlier, a transform that turns or scales, a setting that
//     is no length) the steadiness of the move decides: an animation
//     moves an anchor a little in every frame, so a move that stands
//     alone, far larger than what the anchor moved along that axis
//     under such an animation in the frame before and in the frame
//     after (STEADY_SHARE), is a jump.  A frame drawn at the same time
//     of the animations' clock as the one before it (a busy machine
//     draws such frames after a late one) shows every animation where
//     it stood, and is no neighbour in that sense.
//
// A view transition shows pictures of the page instead of its boxes,
// so no move is judged while one runs.  A scroll position the browser
// animates (scroll-behavior: smooth) is not known as an animation: a
// phase has to allow `output_scroll` where the page may scroll by
// itself.  A scroll position that changes while the first row in view
// stays where it is has not moved the reader: the page made up for
// content that changed above them.
//
// THE POINTER.  In a phase with moves 'pointer' the user drags
// something (a splitter, a card).  While the pointer is held down, and
// in the frame after its release, an anchor may move along each axis
// as far in total as the pointer has travelled along it since it went
// down, and no further.
//
// THE WINDOW.  In the frame in which the page heard that its window
// has another size (the user drags its edge), a fixed anchor may move
// as far as the window's edge did, and the rows as the text wraps
// again.  Where the width went over the width at which the page
// changes its layout (the phase names it), a fixed anchor may also
// move across the page as far as the other layout has it, in that
// frame alone. Vertically it may follow the edge, including the new
// lower edge of the chat where the phone switcher comes or goes and
// the upper one where the desktop file tabs come or go.
// The browser lays a page out for a new size at once and tells the
// page a frame later: what is sampled in between is a state that no
// frame shows, and is not judged.
//
// WHAT THE USER SEES.  A move is seen only where the anchor is drawn
// before and after it: one that is transparent or hidden in a frame
// (by itself or by an ancestor) appears or vanishes, and the rows at
// the edges of a list are the first and the last that are drawn.  An
// anchor that is not drawn in one frame, or for at most BLINK_MS, is
// compared with where it was drawn last: a blink does not hide a
// move.  A row of the Chats list is the chat it shows: when the list
// is rendered anew, the new row of that chat is compared with the old
// one.  A move under a cover is not seen: an element drawn in the
// window that lies over all the anchor shows there, is stacked above
// it and lets nothing through (an opaque background; nothing
// transparent, clipped to a shape, masked or filtered on it or around
// it).  That is told from boxes and styles, not by asking what the
// pointer would hit: a sheet without colour that takes the pointer
// hides nothing, and an opaque cover that lets the pointer through
// hides all that is under it.
//
// POPS.  An element that shows at least POP_PX each way in the window,
// is drawn in one frame and was not in the frame before, or the
// reverse (it came into the document or left it, or it or an element
// around it was displayed, hidden or made transparent), popped in or
// out, unless something carries it, again by amount: a fade that
// shows it below full opacity in the frame it is seen in, or had it
// transparent in the other one; a clip that leaves less than POP_PX
// of it; a slide or a change of the layout, on it or around it, that
// went as far in that frame as the element shows beyond POP_PX (it
// came out from under an edge).  Not counted: what the user's own
// input draws (all that is in the focused text field: the typed text
// and its caret; all that is in the control under the pointer while
// it is pressed and for PRESS_MS after; what a drag brings in, as far
// as the pointer went), what came or left inside an element that did,
// what came where another left in the same frame, or left where
// another came, unless it shows POP_PX or more beyond that other (an
// element drawn anew in place), what came with the very box of
// another that left in the same frame (a picture of it, whatever
// took the other away), what a cover hides, what left from under a
// cover that hid it a frame ago (the cover may be on its way off:
// it bares the place, not the element), the page as a whole, the
// frames of a view transition and the frame in which the window
// went over the layout's width.
// Not seen: a box that grows from nothing or scrolls into view (it is
// drawn all along), text that changes in an element that stays, and
// what a clip, a mask or its colours hide.  What only a rule of the
// stylesheet shows (a hover, a class of an element beside it) is
// found some frames late (roam()).
//
// The browser's own records are collected beside them: layout-shift,
// long-animation-frame and longtask entries.
(function () {
  'use strict';
  if (window.top !== window || window.__smooth) return;

  // An edge that moves by more than this many CSS pixels between two
  // frames has moved; less is sub-pixel rounding.
  const MOVE_PX = 1;
  // A move under running animations is theirs when it is no larger
  // than what those that reach the anchor changed in this frame, as
  // far as that can be told in pixels.  Where one of them changes
  // something whose effect in pixels cannot be told (the rows of a
  // grid, a slide first seen under way), the move is theirs when the
  // anchor also moved at least STEADY_SHARE of it under such an
  // animation in the frame before or in the frame after.  The share is
  // small: a frame that took several times as long as its neighbours
  // is a late frame, not a jump.
  const STEADY_SHARE = 1 / 16;
  // An anchor that is not drawn for longer than this (and for more
  // than one frame) was gone for the eye and appears anew; one that
  // comes back sooner has blinked.
  const BLINK_MS = 100;
  // Frames that go unjudged in a row, at most, while the window has a
  // size the page has not heard of (sample()); the browser tells the
  // page in the first.
  const UNHEARD_FRAMES = 3;
  // Records kept per kind; the counts go on beyond it.
  const MAX_RECORDS = 400;
  // An element that shows at least this many pixels of itself each way
  // in the window can pop in or out (pops()).
  const POP_PX = 24;
  // The control under the pointer shows that it is pressed while the
  // pointer is down and for this long after.
  const PRESS_MS = 300;
  // Elements looked at per frame, in turn, to keep up with what came
  // into view or was restyled unannounced (roam()).
  const ROAM = 12;
  // An element is at full opacity from FULL on, and transparent up to
  // CLEAR.
  const FULL = 0.99;
  const CLEAR = 0.01;
  // Animated properties that show or hide an element where it is: a
  // fade, and a clip that uncovers it.
  const VEILS = new Set(['opacity', 'clipPath']);
  const CONTROLS = 'button, a, [role="button"], input, select, textarea, summary, label';

  // Fixed anchors, compared edge by edge.  A page that lacks one (the
  // phone nav before it exists) simply has no such anchor.
  const ANCHORS = {
    composer: '#input-container',
    task_input: '#task-input',
    send: '#send-btn',
    chats_panel: '#sidebar',
    chat_column: '#output',
    file_pane: '#content-tab-area',
    info_panel: '#meta-panel',
    phone_nav: '#phone-nav',
  };
  // Anchors that are another element from time to time: the rows at the
  // edges of a list and the pressed element.  Such an anchor is compared
  // with itself one frame later (the pressed element: from the press
  // on), and by its top-left corner only: a row that grows or folds
  // under its first line has not moved.
  const CORNER = new Set(['first_row', 'last_row', 'chats_first_row', 'target']);
  const CHATS_LIST = '#history-list';

  // Animated properties that repaint an element without moving it.
  const PAINT_ONLY = new Set([
    'color', 'backgroundColor', 'backgroundImage', 'backgroundPosition',
    'backgroundPositionX', 'backgroundPositionY', 'backgroundSize', 'borderColor',
    'borderTopColor', 'borderRightColor', 'borderBottomColor', 'borderLeftColor',
    'boxShadow', 'textShadow', 'filter', 'backdropFilter', 'outlineColor',
    'outlineOffset', 'outlineWidth', 'fill', 'stroke', 'strokeDashoffset', 'visibility',
    'textDecorationColor', 'caretColor', 'webkitBackdropFilter',
  ]);
  // Animated properties that move an element and what is in it, and
  // nothing around it.
  const OWN_BOX = new Set(['transform', 'translate', 'rotate', 'scale', 'offsetDistance']);
  const KEYFRAME_META = new Set(['offset', 'computedOffset', 'easing', 'composite']);
  // Animated lengths that lie along one axis of the page (0: across,
  // 1: down).  What such a length moves, it moves along that axis and
  // no further than it changes.
  const AXIS = {
    left: 0, right: 0, width: 0, minWidth: 0, maxWidth: 0, marginLeft: 0, marginRight: 0,
    paddingLeft: 0, paddingRight: 0, borderLeftWidth: 0, borderRightWidth: 0,
    top: 1, bottom: 1, height: 1, minHeight: 1, maxHeight: 1, marginTop: 1, marginBottom: 1,
    paddingTop: 1, paddingBottom: 1, borderTopWidth: 1, borderBottomWidth: 1,
  };
  // The offsets of a positioned box: they move it and what is in it.
  const INSETS = new Set(['left', 'right', 'top', 'bottom']);
  // The margins of a box: they move it, or what is beside it, as far
  // as they change.  Every other animated property of the layout
  // changes the size of its box (resized()).
  const MARGINS = new Set(['marginTop', 'marginRight', 'marginBottom', 'marginLeft']);

  let state = null;
  // Whether a requestAnimationFrame callback is pending: one loop serves
  // every measurement, a second start() must not add a second one.
  let looping = false;
  let target = null;
  // settle(): the callers waiting for the next frame, and those of the
  // frames that were drawn and are not sampled yet (oldest first).
  let waiting = [];
  const drawn = [];
  const setsOf = new WeakMap();
  let framings = new WeakMap();
  // Pops.  `shown`: the drawn elements that show POP_PX each way in the
  // window -> the part of their box that lay in it in the last frame
  // {left, top, right, bottom}.  `hidden`: elements that were not drawn
  // when they were last looked at (what is in them is not looked at
  // until they are).  `touched`: what changed in the
  // document since the last frame, element -> whether it came into
  // the document (else an attribute of it changed).  `leftFrom`: an
  // element that was taken out of the document -> the element it was
  // in.  `roamAt`: where the rolling look at the page goes on (roam()).
  // `scrolled`: the boxes whose content was scrolled since the last
  // frame.
  const shown = new Map();
  const hidden = new Set();
  const touched = new Map();
  const scrolled = new Set();
  const leftFrom = new WeakMap();
  let roamAt = null;
  // Whether the browser has drawn content of the page (hasPainted()).
  let painted = false;
  // The pointer (a mouse button, a finger on the glass): whether it
  // is held down, when it went down or up last, where it is, and how
  // far it has travelled along each axis since it went down, [across,
  // down]; `followed` has how far each anchor has moved with it since
  // then (follows()).
  let pressing = false;
  let pressedAt = -Infinity;
  let heldAt = [0, 0];
  let travelled = [0, 0];
  let followed = new Map();
  // The size of the window that the page was last told in a resize
  // event, [width, height]; null before the first.
  let heard = null;
  const channel = new MessageChannel();
  channel.port1.onmessage = sample;

  /**
   * Have sample() run in a task of its own right after the frame that
   * is being drawn: ahead of the page's own tasks where the browser
   * can queue it so (scheduler.postTask), else as a message.  A
   * message waits its turn behind what the page has queued: on a busy
   * page (a Send, a slowed processor) several frames were then drawn
   * before the first of their samples ran, each of those samples read
   * what stood there by then, and a fade of 100 ms was not seen at
   * all, nor a row that was gone for those frames.
   */
  function sampleAfterFrame() {
    if (window.scheduler && window.scheduler.postTask)
      window.scheduler.postTask(sample, {priority: 'user-blocking'});
    else channel.port2.postMessage(0);
  }

  /** A short CSS-like path of *node*, for the report. */
  function describe(node) {
    let el = node && node.nodeType === 1 ? node : node && node.parentElement;
    if (!el) return '(gone)';
    const parts = [];
    for (let depth = 0; el && depth < 4; depth += 1, el = el.parentElement) {
      if (el.id) {
        parts.unshift('#' + el.id);
        break;
      }
      const classes = Array.from(el.classList).slice(0, 3).join('.');
      parts.unshift(el.tagName.toLowerCase() + (classes ? '.' + classes : ''));
    }
    return parts.join(' > ');
  }

  function round(value) {
    return Math.round(value * 10) / 10;
  }

  /** The setting of a length in pixels (`-12.5px`) as a number; null for any other *text*. */
  function pixels(text) {
    const length = /^(-?[\d.]+)px$/.exec(text);
    return length ? parseFloat(length[1]) : null;
  }

  /**
   * The cuts of a clip that cuts a box (`inset(0px 0px 87px)`,
   * `inset(100%)`): [top, right, bottom, left], each a length in
   * pixels or a share of the box as it is written; null for any
   * other *text* (another shape, rounded corners).
   */
  function insets(text) {
    const cut = /^inset\(([^)]*)\)$/.exec(text);
    const cuts = cut ? cut[1].trim().split(/\s+/) : [];
    if (!cuts.length || cuts.length > 4) return null;
    if (!cuts.every(part => /^-?[\d.]+(px|%)?$/.test(part))) return null;
    const [top, right = top, bottom = top, left = right] = cuts;
    return [top, right, bottom, left];
  }

  /**
   * What the *text* of a setting of *property* says: a number for an
   * opacity, the cuts for a clip (insets()), a number of pixels for
   * a length; null for anything else (`none`, `auto`, a list, a ratio).
   */
  function reading(property, text) {
    if (property === 'clipPath') return insets(text);
    if (property !== 'opacity') return pixels(text);
    const opacity = parseFloat(text);
    return Number.isNaN(opacity) ? null : opacity;
  }

  /**
   * What *animation* (a transition is one) sets through which it can
   * move something, or show and hide it where it is: `transform` for
   * all that moves its target with what is in it and nothing around it
   * (OWN_BOX), every property that changes the layout (a size, a
   * margin, a position), and the fade or the clip (VEILS) of an
   * animation that plays to an end (one that goes on for ever pulses:
   * it brings nothing in or out).  None: it only repaints.  Each comes
   * with what the animation sets out from and ends at, as settings
   * {start, end} (reading(); for `transform` the shift, shiftOf()):
   * what its first and its last keyframe name, if it plays forwards
   * (and, for the start, shows its first keyframe at time 0 of its own
   * clock, which runs as the page's does: setsOutFromFirst).
   */
  function settingsOf(animation) {
    if (setsOf.has(animation)) return setsOf.get(animation);
    const frames = animation.effect.getKeyframes();
    const first = frames[0];
    const last = frames[frames.length - 1];
    const timing = animation.effect.getComputedTiming();
    const forwards = animation.playbackRate > 0 && timing.direction === 'normal';
    const starts = forwards && setsOutFromFirst(animation, first);
    const ends = forwards && !!last && last.computedOffset === 1;
    const el = animation.effect.target;
    const sets = new Map();
    for (const property of frames.flatMap(frame => Object.keys(frame))) {
      if (KEYFRAME_META.has(property) || PAINT_ONLY.has(property)) continue;
      if (VEILS.has(property) && timing.iterations === Infinity) continue;
      if (OWN_BOX.has(property)) {
        sets.set('transform', {
          start: starts ? shiftOf(el, first) : null, end: ends ? shiftOf(el, last) : null,
        });
      } else {
        sets.set(property, {
          start: starts ? reading(property, first[property]) : null,
          end: ends ? reading(property, last[property]) : null,
        });
      }
    }
    setsOf.set(animation, sets);
    return sets;
  }

  /**
   * Whether *animation* shows what its keyframe *first* names at time
   * 0 of its own clock, and that clock runs as the page's does: the
   * keyframe is its start, nothing delays the animation or begins it
   * part of the way, and it replaces what its element is set to.
   */
  function setsOutFromFirst(animation, first) {
    const timing = animation.effect.getComputedTiming();
    return !!first && first.computedOffset === 0
      && (first.composite === 'auto' || first.composite === 'replace')
      && animation.effect.composite === 'replace' && animation.playbackRate === 1
      && timing.delay === 0 && timing.iterationStart === 0;
  }

  /** The source of *sources* (movers()) that sets *property* of *target*. */
  function sourceOf(sources, target, property) {
    return sources.find(source => source.target === target && source.property === property);
  }

  /**
   * What a change of *property* of *target* can move: 'box' for the
   * target and what is in it, 'flow' for all that is laid out with
   * the target (what is in its parent), '' for nothing; 'veil' for a
   * fade or a clip, which moves nothing and shows or hides the target
   * and what is in it.  A slide and the offset of a positioned box
   * move that box; a length of a box that is out of the flow
   * (absolute, fixed) changes that box alone; any other change of the
   * layout also moves what is laid out beside the target.  A target
   * without a box moves nothing.
   */
  function reachOf(target, property) {
    if (VEILS.has(property)) return 'veil';
    if (!target.getClientRects().length) return '';
    if (property === 'transform') return 'box';
    const position = getComputedStyle(target).position;
    if (INSETS.has(property)) return position === 'static' ? '' : 'box';
    return position === 'absolute' || position === 'fixed' ? 'box' : 'flow';
  }

  /** Whether what *source* sets can have moved *el* in this frame (reachOf, spread). */
  function reaches(source, el) {
    if (source.reach === 'box') return source.target.contains(el);
    return source.reach === 'flow' && source.within.contains(el);
  }

  /**
   * Note in *source*, which changes the layout around its target
   * (reach 'flow'), the element whose contents it can have moved in
   * this frame (`within`): the element the target is in or, as long
   * as that box itself changed size since the frame before (it grew
   * or shrank with what is in it, and so moved what is laid out
   * beside it) and is in the flow, the element around it in turn.
   * *sizes* gets the size of every element around the target now;
   * *before* has those of the frame before (one that was not measured
   * then counts as changed: how far up a change went that is first
   * seen under way is not known).  A target that left the document
   * was in `home`.
   */
  function spread(source, sizes, before) {
    source.home = source.target.parentElement || source.home;
    source.within = null;
    for (let el = source.home; el; el = el.parentElement) {
      let size = sizes.get(el);
      if (!size) {
        const rect = el.getBoundingClientRect();
        const was = before.get(el);
        size = {
          width: rect.width, height: rect.height,
          kept: !!was && rect.width === was.width && rect.height === was.height,
        };
        sizes.set(el, size);
      }
      if (source.within) continue;
      const position = size.kept ? '' : getComputedStyle(el).position;
      if (size.kept || position === 'absolute' || position === 'fixed') source.within = el;
    }
    if (!source.within) source.within = document.documentElement;
  }

  /**
   * The running transitions and animations that can move something or
   * show and hide it: {sources, morphs}.  `sources` has one entry per
   * target and property they set, {target, property, reach, sizes,
   * home, within, unmoved, start, end, age, left, value, before, after,
   * travel}: `reach` says what it can move (reachOf; `home` and
   * `within` are for spread()), `sizes` that it changes the size of
   * its target's box (resized()), `unmoved` that it has not begun to move
   * (a transition at its start shows its element where it was), `start`
   * and `end` are what it sets out from and ends at (settingsOf; no
   * start is known where two animations set one property), `age` is
   * the time on its own clock and `left` the time it has yet to run,
   * the rest is for travels().  `morphs` says that a view transition
   * shows a picture of the page.
   */
  function movers() {
    const sources = [];
    let morphs = false;
    for (const animation of document.getAnimations()) {
      const effect = animation.effect;
      if (animation.playState !== 'running' || !effect || !effect.target) continue;
      if (effect.pseudoElement) {
        morphs = morphs || effect.pseudoElement.startsWith('::view-transition');
        continue;
      }
      const unmoved = !!animation.transitionProperty && animation.currentTime === 0;
      const left = (effect.getComputedTiming().endTime - animation.currentTime)
        / animation.playbackRate;
      for (const [property, lengths] of settingsOf(animation)) {
        const source = sourceOf(sources, effect.target, property);
        if (source) {
          source.unmoved = source.unmoved && unmoved;
          source.start = null;
          source.left = Math.max(source.left, left);
        } else {
          const reach = reachOf(effect.target, property);
          sources.push({
            target: effect.target, property, reach,
            sizes: (reach === 'flow' || reach === 'box') && property !== 'transform'
              && !INSETS.has(property) && !MARGINS.has(property),
            home: null, within: null, unmoved,
            start: lengths.start, end: lengths.end, age: animation.currentTime, left,
            value: null, before: null, after: null, travel: null,
          });
        }
      }
    }
    return {sources, morphs};
  }

  /** A computed length of `translate` in pixels; a percentage is one of *size*. */
  function lengthOf(value, size) {
    if (!value) return 0;
    return value.endsWith('%') ? parseFloat(value) * size / 100 : parseFloat(value);
  }

  /**
   * The matrix of the transforms *text* names for a box of *width* by
   * *height* pixels (a shift by a percentage is one by that share of
   * the box); null where the browser cannot read it (a calculation).
   */
  function matrixOf(text, width, height) {
    const lengths = text.replace(/translate(X|Y|3d)?\(([^()]*)\)/g, (all, kind, list) => {
      const sizes = kind === 'Y' ? [height] : [width, height, 0];
      const shifts = list.split(',').map((shift, at) => lengthOf(shift.trim(), sizes[at]) + 'px');
      return `translate${kind || ''}(${shifts.join(', ')})`;
    });
    try {
      return new DOMMatrixReadOnly(lengths);
    } catch (error) {
      return null;
    }
  }

  /**
   * How far the transforms of *el* shift its box: [x, y] in pixels, or
   * null when *el* has no box, its transforms also turn or scale it or
   * it moves along a path.  With *frame*, a keyframe of an animation
   * on *el*: how far they shift it where that keyframe is shown (what
   * the keyframe does not name is as *el* has it now).
   */
  function shiftOf(el, frame) {
    if (!el.getClientRects().length) return null;
    const style = getComputedStyle(el);
    const set = Object.assign({
      transform: style.transform, translate: style.translate, rotate: style.rotate,
      scale: style.scale,
    }, frame);
    const matrix = matrixOf(set.transform, el.offsetWidth, el.offsetHeight);
    const shiftsOnly = !!matrix && matrix.is2D && matrix.a === 1 && !matrix.b && !matrix.c
      && matrix.d === 1 && set.rotate === 'none' && set.scale === 'none'
      && style.offsetPath === 'none';
    if (!shiftsOnly) return null;
    const [x, y] = set.translate === 'none' ? [] : set.translate.split(' ');
    return [matrix.e + lengthOf(x, el.offsetWidth), matrix.f + lengthOf(y, el.offsetHeight)];
  }

  /**
   * What an animated *property* of *el* is set to now: [x, y] in
   * pixels for the shift of its transforms (null for a transform that
   * turns), else what its computed text says (reading()), or that
   * text itself where it says none of that (`none`, `auto`, a list).
   */
  function settingOf(el, property) {
    if (property === 'transform') return shiftOf(el);
    const text = getComputedStyle(el)[property];
    const value = reading(property, text);
    return value === null ? text : value;
  }

  /**
   * How far the setting *now* of an animated *property* is from the
   * setting *before*, along each axis of the page: [across, down] in
   * pixels.  null: the property moves nothing along that axis.  NaN:
   * how far cannot be told (a setting is not known, or is no length
   * and no longer reads as it did; a property that lies along no one
   * axis, or moves things further than it changes, and has changed).
   */
  function distance(property, now, before) {
    if (property === 'transform') {
      if (!now || !before) return [NaN, NaN];
      return [Math.abs(now[0] - before[0]), Math.abs(now[1] - before[1])];
    }
    const lengths = typeof now === 'number' && typeof before === 'number';
    const far = now === before ? 0 : lengths ? Math.abs(now - before) : NaN;
    const axis = AXIS[property];
    if (axis === undefined) return far === 0 ? [0, 0] : [NaN, NaN];
    return axis ? [null, far] : [far, null];
  }

  /**
   * What the sources of this frame (*now*) and of the frame before
   * (*before*, both from movers()) have done since that frame,
   * *elapsed* ms ago: the sources that count for this frame, each
   * with what it set a frame ago (`before`, null if that is not
   * known), what it sets now (`after`) and how far that is
   * (`travel`, distance()).  Notes in *now* what each source is set
   * to (`value`), for the next frame.
   */
  function travels(now, before, elapsed) {
    for (const source of now) {
      source.value = settingOf(source.target, source.property);
      const was = sourceOf(before, source.target, source.property);
      source.before = was ? was.value : setOut(source, elapsed);
      source.after = source.value;
    }
    // What ended in this frame made its last step: to what it ends at,
    // if it was setting such a thing (a length, not `auto`), else to
    // what its element is set to now.  One that had more time to run
    // than has passed was cut short (the page took it off): where its
    // element is now is not its doing, and it is no source of this
    // frame.
    const ended = before.filter(source => !sourceOf(now, source.target, source.property)
      && source.left <= elapsed + 1);
    for (const source of ended) {
      source.before = source.value;
      source.after = typeof source.value !== 'string' && source.end !== null
        ? source.end : settingOf(source.target, source.property);
    }
    const counted = now.concat(ended);
    for (const source of counted) {
      source.travel = distance(source.property, source.after, source.before);
    }
    return counted;
  }

  /**
   * Tell how far the *sources* that change the size of their target's
   * box (`sizes`: a size, a padding, the tracks of a grid, a font
   * size) can have moved things in this frame: as far as that box
   * changed in size since the frame before, measured, once per target
   * however many of its properties are animated.  (The lengths such
   * properties name do not add up to it: a row of a grid that opens
   * from `0fr` reads 2px in a frame in which its box grows by 9px,
   * and a height limit goes on rising over a box that has stopped
   * growing.)  *extents* gets the size of every such target now,
   * *before* has those of the frame before.  A target that was not
   * measured then keeps what its properties tell (travels()): how far
   * a plain length changed (AXIS), and for all else that it cannot be
   * told.
   */
  function resized(sources, extents, before) {
    for (const source of sources) {
      if (!source.sizes) continue;
      const first = !extents.has(source.target);
      if (first) {
        const rect = source.target.getBoundingClientRect();
        extents.set(source.target, {width: rect.width, height: rect.height});
      }
      const now = extents.get(source.target);
      const was = before.get(source.target);
      if (!was) continue;
      source.travel = first
        ? [Math.abs(now.width - was.width), Math.abs(now.height - was.height)] : [0, 0];
    }
  }

  /**
   * What *source*, first seen in this frame, set a frame ago (*elapsed*
   * ms ago), as far as that is known: what it sets now if it has not
   * begun to move, the length it set out from if it began since that
   * frame, else null (it was under way then, or has no such length).
   */
  function setOut(source, elapsed) {
    if (source.unmoved) return source.value;
    return source.age <= elapsed ? source.start : null;
  }

  /**
   * How far the *sources* of a frame (travels()) can have moved *el*
   * along each axis: [across, down], each null (nothing that runs can
   * move it along that axis) or {known, untold}: the pixels that can
   * be told, summed, and whether something can also move it by an
   * amount that cannot be told.
   */
  function toldOf(el, sources) {
    const told = [null, null];
    for (const source of sources) {
      if (!reaches(source, el)) continue;
      for (const axis of [0, 1]) {
        const far = source.travel[axis];
        if (far === null) continue;
        if (!told[axis]) told[axis] = {known: 0, untold: false};
        if (Number.isNaN(far)) told[axis].untold = true;
        else told[axis].known += far;
      }
    }
    return told;
  }

  /**
   * Whether a move of *moved* pixels along one axis is the doing of
   * what runs, which can have moved the anchor as far along that axis
   * as *told* says (toldOf): 'no' if nothing can, 'yes' if the pixels
   * that can be told cover the move, else 'no', unless something can
   * also move the anchor by an amount that cannot be told: then 'yes'
   * if the anchor moved steadily (*eased* pixels along the axis under
   * such an animation in the frame before) and 'open' if not: the
   * next frame tells.
   */
  function verdict(moved, told, eased) {
    if (moved <= MOVE_PX) return 'yes';
    if (!told) return 'no';
    if (moved <= told.known + MOVE_PX) return 'yes';
    if (!told.untold) return 'no';
    return eased >= moved * STEADY_SHARE ? 'yes' : 'open';
  }

  /** Whether *el* is drawn: neither it nor an ancestor is hidden or transparent. */
  function isDrawn(el) {
    return el.checkVisibility({opacityProperty: true, visibilityProperty: true});
  }

  /**
   * The box of *el* now, or null if it has none: its edges, the time
   * `at` which it was read, whether *el* is `drawn`, and whether it is
   * `seen`: drawn, with a part of the box in the window.
   */
  function boxOf(el) {
    if (!el || !el.isConnected || !el.getClientRects().length) return null;
    const rect = el.getBoundingClientRect();
    const drawn = isDrawn(el);
    const seen = drawn
      && Math.min(rect.right, window.innerWidth) - Math.max(rect.left, 0) >= 1
      && Math.min(rect.bottom, window.innerHeight) - Math.max(rect.top, 0) >= 1;
    return {
      el, l: rect.left, t: rect.top, r: rect.right, b: rect.bottom,
      at: performance.now(), drawn, seen,
    };
  }

  /**
   * The first (step > 0) or last (step < 0) child of *group* that has
   * a box between the viewport lines *top* and *bottom*, is drawn and
   * scrolls with its siblings (a sticky header does not).
   */
  function edgeChild(group, step, top, bottom) {
    let child = step > 0 ? group.firstElementChild : group.lastElementChild;
    for (; child; child = step > 0 ? child.nextElementSibling : child.previousElementSibling) {
      const rect = child.getBoundingClientRect();
      if (rect.height < 1 || rect.bottom <= top + 1 || rect.top >= bottom - 1) continue;
      const position = getComputedStyle(child).position;
      if (position === 'sticky' || position === 'fixed' || position === 'absolute') continue;
      if (isDrawn(child)) return child;
    }
    return null;
  }

  /**
   * The first (step > 0) or last (step < 0) row of the list *container*
   * that is in view.  A child that is taller than the container shows
   * is a group of rows, not a row: the row is then the one in view
   * among its children, and so on down.
   */
  function edgeRow(container, step) {
    const rect = container.getBoundingClientRect();
    const top = Math.max(rect.top, 0);
    const bottom = Math.min(rect.bottom, window.innerHeight);
    let row = null;
    let group = container;
    while (group) {
      const child = edgeChild(group, step, top, bottom);
      if (!child) break;
      row = child;
      group = child.getBoundingClientRect().height > container.clientHeight ? child : null;
    }
    return row;
  }

  /**
   * Whether the row whose box one frame ago was *before* is still in
   * view at the same place.
   */
  function rowStayed(before) {
    const box = before && boxOf(before.el);
    return !!box && before.seen && box.seen
      && Math.abs(box.l - before.l) <= MOVE_PX && Math.abs(box.t - before.t) <= MOVE_PX;
  }

  /**
   * Whether a picture stands where the row whose box one frame ago was
   * *before* stood: the row has no box now, and an element that is
   * drawn has the part of that box that lay in the window, each edge
   * within MOVE_PX (as pictured() has it for pops).  The reader of
   * that row was not moved: the page drew a picture of it where it
   * stood and has the picture fade.
   */
  function pictureStands(before) {
    if (!before || !before.seen || boxOf(before.el)) return false;
    const part = [
      before.l, Math.max(before.t, 0), before.r, Math.min(before.b, window.innerHeight)];
    for (const el of document.body.querySelectorAll('*')) {
      const rect = el.getBoundingClientRect();
      const edges = [rect.left, rect.top, rect.right, rect.bottom];
      if (edges.every((edge, side) => Math.abs(edge - part[side]) <= MOVE_PX) && isDrawn(el)) {
        return true;
      }
    }
    return false;
  }

  /**
   * The first row of a chat (`data-chat-id`) that is drawn in view in
   * the Chats list *chats*; a list without such rows has its first row
   * in view.
   */
  function chatRow(chats) {
    const rect = chats.getBoundingClientRect();
    const top = Math.max(rect.top, 0);
    const bottom = Math.min(rect.bottom, window.innerHeight);
    for (const row of chats.querySelectorAll('[data-chat-id]')) {
      const box = row.getBoundingClientRect();
      if (box.height < 1 || box.bottom <= top + 1 || box.top >= bottom - 1) continue;
      if (isDrawn(row)) return row;
    }
    return edgeRow(chats, 1);
  }

  /**
   * The element that shows now what the row *el* showed one frame ago:
   * *el* itself, or, when the Chats list was rendered anew and *el* is
   * gone, the new row of the same chat (`data-chat-id`).
   */
  function sameRow(el) {
    const chat = el.isConnected ? '' : el.dataset.chatId;
    if (!chat) return el;
    return document.querySelector(`${CHATS_LIST} [data-chat-id="${CSS.escape(chat)}"]`);
  }

  /** Every anchor that has a box now: name -> {el, l, t, r, b, seen}. */
  function readBoxes() {
    const boxes = new Map();
    for (const name of Object.keys(ANCHORS)) {
      const box = boxOf(document.querySelector(ANCHORS[name]));
      if (box) boxes.set(name, box);
    }
    const transcript = boxes.get('chat_column');
    if (transcript) {
      for (const [name, step] of [['first_row', 1], ['last_row', -1]]) {
        const box = boxOf(edgeRow(transcript.el, step));
        if (box) boxes.set(name, box);
      }
      const top = transcript.el.scrollTop;
      boxes.set('output_scroll', {
        el: transcript.el, l: 0, t: top, r: 0, b: top,
        at: transcript.at, drawn: transcript.drawn, seen: transcript.seen,
      });
    }
    const chats = document.querySelector(CHATS_LIST);
    const row = chats && chats.getClientRects().length ? boxOf(chatRow(chats)) : null;
    if (row) boxes.set('chats_first_row', row);
    const pressed = boxOf(target);
    if (pressed) boxes.set('target', pressed);
    return boxes;
  }

  /**
   * The text line under a fixed point of the transcript: some of its
   * characters and the top of the line.  The text, not the node, names
   * the line: a message that is rendered again keeps its text.
   */
  function readerLine() {
    const output = document.querySelector(ANCHORS.chat_column);
    if (!output || !output.getClientRects().length) return null;
    const rect = output.getBoundingClientRect();
    const x = rect.left + rect.width * 0.3;
    const y = rect.top + rect.height * 0.35;
    const caret = document.caretPositionFromPoint(x, y);
    if (!caret || !output.contains(caret.offsetNode)) return null;
    const node = caret.offsetNode;
    if (node.nodeType !== Node.TEXT_NODE) {
      return {text: '<' + describe(node) + '>', top: round(node.getBoundingClientRect().top)};
    }
    const range = document.createRange();
    range.setStart(node, Math.min(caret.offset, Math.max(0, node.length - 1)));
    range.setEnd(node, Math.min(node.length, caret.offset + 1));
    return {
      text: node.data.slice(Math.max(0, caret.offset - 12), caret.offset + 12),
      top: round(range.getBoundingClientRect().top),
    };
  }

  /**
   * How *el* frames what is in it and where it shows itself: `clips`
   * says that its overflow is not visible (what is in it shows in its
   * box only), `fixed` that it is fixed to the window (it shows in all
   * of it, whatever boxes are around it).  Read once per element, and
   * again after an attribute of it changed or the window was resized.
   */
  function framing(el) {
    let frame = framings.get(el);
    if (!frame) {
      const style = getComputedStyle(el);
      frame = {
        clips: style.overflowX !== 'visible' || style.overflowY !== 'visible',
        fixed: style.position === 'fixed',
      };
      framings.set(el, frame);
    }
    return frame;
  }

  /** The part of the box *rect* that lies in the box *view*: {left, top, right, bottom}. */
  function partOf(rect, view) {
    return {
      left: Math.max(rect.left, view.left), top: Math.max(rect.top, view.top),
      right: Math.min(rect.right, view.right), bottom: Math.min(rect.bottom, view.bottom),
    };
  }

  /** The part of the box of *el* that lies in the window (partOf). */
  function inWindow(el) {
    return partOf(el.getBoundingClientRect(),
      {left: 0, top: 0, right: window.innerWidth, bottom: window.innerHeight});
  }

  /** Whether *part* (partOf) is POP_PX wide and high. */
  function sized(part) {
    return part.right - part.left >= POP_PX && part.bottom - part.top >= POP_PX;
  }

  /**
   * The part of the window in which *el* shows itself: all of it for
   * an element fixed to the window, else what the boxes around it
   * that clip leave of it.  *views* keeps the answers of one frame:
   * element -> the part of the window in which what is in it shows
   * (null -> the window).
   */
  function viewOf(el, views) {
    return framing(el).fixed ? views.get(null) : viewIn(el.parentElement, views);
  }

  /** The part of the window in which what is in *el* shows (viewOf). */
  function viewIn(el, views) {
    let view = views.get(el);
    if (!view) {
      view = viewOf(el, views);
      if (framing(el).clips) view = partOf(el.getBoundingClientRect(), view);
      views.set(el, view);
    }
    return view;
  }

  /**
   * Look at *el*, unless it is known to show (`shown`): note whether
   * it is drawn (`hidden`) and, if it shows POP_PX each way, what it
   * shows (`shown`).  It has come if it was not drawn when it was last
   * looked at, or if *fresh* says that it is in something that has
   * come; one that has come goes to *frame*.came if it shows POP_PX
   * each way and to *frame*.slight, with what it shows, if it shows
   * less.  Returns whether it has come, for what is in it, or
   * null where that is not to be looked at: *el* is not drawn, or is
   * out of view or clipped away with all that is in it.
   */
  function examine(el, fresh, frame) {
    if (shown.has(el)) return false;
    if (!isDrawn(el)) {
      // An element without a box whose children are laid out in its
      // place is not drawn; they may be.
      if (getComputedStyle(el).display === 'contents') return hidden.delete(el) || fresh;
      hidden.add(el);
      return null;
    }
    const came = hidden.delete(el) || fresh;
    const rect = el.getBoundingClientRect();
    const part = partOf(rect, viewOf(el, frame.views));
    if (part.right <= part.left || part.bottom <= part.top) {
      // What is in a box without area may hang out of it.
      if (!framing(el).clips && !(rect.width > 0 && rect.height > 0)) return came;
      // It has come and shows nothing, with all that is in it: what
      // was noted as hidden in there is drawn again, out of sight.
      if (came) {
        for (const inside of hidden) {
          if (el.contains(inside)) hidden.delete(inside);
        }
      }
      return null;
    }
    if (sized(part)) {
      shown.set(el, part);
      if (came) frame.came.push(el);
    } else if (came) {
      frame.slight.push({el, part});
    }
    return came;
  }

  /** look() at what is in *el*, which has come with *el* if *came* says so. */
  function lookInto(el, came, frame) {
    for (let child = el.firstElementChild; child; child = child.nextElementSibling) {
      look(child, came, frame);
    }
  }

  /** examine() *el* and what is in it; *frame*.done has what was looked at in this frame. */
  function look(el, fresh, frame) {
    if (frame.done.has(el)) return;
    frame.done.add(el);
    const came = examine(el, fresh, frame);
    if (came !== null) lookInto(el, came, frame);
  }

  /**
   * examine() *el*, and what is in it if *el* has come.  Returns what
   * examine() does, and null for an element that was looked at in this
   * frame.
   */
  function glance(el, frame) {
    if (frame.done.has(el)) return null;
    frame.done.add(el);
    const came = examine(el, false, frame);
    if (came) lookInto(el, true, frame);
    return came;
  }

  /**
   * Look at what the changed attributes of the elements *changed* may
   * have shown: these elements, and the hidden ones in them.  (An
   * attribute shows what a rule of the stylesheet ties to it: its own
   * element or elements in it.  What it shows beside its element is
   * left to roam().)  Hidden elements that left the document are
   * forgotten on the way.
   */
  function lookAtChanged(changed, frame) {
    for (const el of changed) glance(el, frame);
    const around = new Set(changed.filter(el => el.firstElementChild));
    if (!around.size) return;
    for (const el of hidden) {
      if (!el.isConnected) hidden.delete(el);
      else if (within(el, around)) glance(el, frame);
    }
  }

  /** Whether *el* is in one of the elements *around* (a Set). */
  function within(el, around) {
    for (let at = el.parentElement; at; at = at.parentElement) {
      if (around.has(at)) return true;
    }
    return false;
  }

  /** The element that follows *el* and all that is in it, in document order. */
  function following(el) {
    for (let at = el; at; at = at.parentElement) {
      if (at.nextElementSibling) return at.nextElementSibling;
    }
    return null;
  }

  /**
   * Look at up to ROAM more elements of the page, in turn, round after
   * round: the elements that are drawn in view, and those right in
   * them.  This keeps up with what no change of the document announces:
   * what came into view (a scroll, a move) or grew is followed from
   * then on without having come, and what a rule of the stylesheet
   * alone has shown (a hover, a class of an element beside it) is
   * found to have come, some frames late.
   */
  function roam(frame) {
    for (let steps = 0; steps < ROAM; steps += 1) {
      const el = roamAt && roamAt.isConnected ? roamAt : document.documentElement;
      roamAt = (glance(el, frame) === false && el.firstElementChild) || following(el);
    }
  }

  /**
   * Whether *source* moved its target's box in this frame (travels())
   * over an edge of the part of the window in which it shows (viewOf,
   * *views*): what is in that box may have come into view with it,
   * announced by no change of the document.  It is looked at in the
   * frame in which it shows, not when roam() comes by: a page that
   * draws it anew while it slides then finds what stood there noted
   * (pictured()).  A box that lay in view all the way along the axis
   * of its move has brought nothing in: looking into each of those
   * would cost a page on which many boxes glide a walk of all of them
   * in every frame.  (A move that cannot be told, NaN, counts along
   * its axis for a box that the view cuts there.  What hangs out of a
   * box that lies in view is left to roam().)
   */
  function slides(source, views) {
    if (source.reach !== 'box') return false;
    const rect = source.target.getBoundingClientRect();
    const view = viewOf(source.target, views);
    return source.travel.some((far, axis) => {
      if (!(far > 0) && !Number.isNaN(far)) return false;
      const by = far || 0;
      const [lo, hi] = axis ? ['top', 'bottom'] : ['left', 'right'];
      return rect[lo] - by < view[lo] - MOVE_PX || rect[hi] + by > view[hi] + MOVE_PX;
    });
  }

  /**
   * Bring `shown` up to this frame: every element in it has the part
   * of its box that lies in the window (*all*) now, and one of which
   * too little lies there is dropped.  One whose part is another now
   * (sameBox()) has the part it had a frame ago noted in *stood* (a
   * Map).  Returns those that are no longer drawn: element -> the
   * part it had a frame ago.
   */
  function refresh(all, stood) {
    const left = new Map();
    for (const [el, part] of shown) {
      if (!isDrawn(el)) {
        shown.delete(el);
        hidden.add(el);
        left.set(el, part);
        continue;
      }
      const now = partOf(el.getBoundingClientRect(), all);
      if (!sameBox(part, now)) stood.set(el, part);
      if (sized(now)) shown.set(el, now);
      else shown.delete(el);
    }
    return left;
  }

  /**
   * The elements around *el*, innermost first: those it is in and,
   * from where it or one of them left the document, the element that
   * one was taken out of, as far as that is known (`leftFrom`: what
   * was taken out of what), and on from there, for at most eight
   * such steps.  (What it was taken out of is where it was last, not
   * where it was last drawn: a page that moves an element into
   * another and takes both out before a frame makes the two one.)
   */
  function* enclosing(el) {
    let hops = 0;
    let at = el;
    while (at) {
      if (at.parentElement) {
        at = at.parentElement;
      } else if (!at.isConnected && hops < 8) {
        hops += 1;
        at = leftFrom.get(at) || null;
      } else {
        at = null;
      }
      if (at) yield at;
    }
  }

  /**
   * The members of *els* (an array) that are in no other member, nor
   * were when they left the document (enclosing()): a page that takes a
   * holder out, and in the same step a part out of that holder, has
   * taken one thing from its reader.
   */
  function outermost(els) {
    const all = new Set(els);
    return els.filter(el => {
      for (const at of enclosing(el)) {
        if (all.has(at)) return false;
      }
      return true;
    });
  }

  /**
   * The element that *el* is in or, if it left the document, the
   * element of the document that it was in, as far as that is known
   * (enclosing()); else null.
   */
  function homeOf(el) {
    if (el.isConnected) return el.parentElement;
    for (const at of enclosing(el)) {
      if (at.isConnected) return at;
    }
    return null;
  }

  /**
   * Whether the clip *cut* of *target* (a setting of its clip-path)
   * leaves less than *minimum* each way of *part* uncovered. Only the
   * cuts of a box (insets()) are known to: no clip, another shape and
   * a setting that is not known cut nothing away.  A target that has
   * no box now (it left with the part) had the part's.
   */
  function cutAway(part, target, cut, minimum = POP_PX) {
    if (!Array.isArray(cut)) return false;
    const box = target.getClientRects().length ? target.getBoundingClientRect() : part;
    const [top, right, bottom, left] = cut.map((length, side) => lengthOf(
      length, side % 2 ? box.right - box.left : box.bottom - box.top));
    const open = {
      left: box.left + left, top: box.top + top, right: box.right - right,
      bottom: box.bottom - bottom,
    };
    const shown = partOf(open, part);
    return shown.right - shown.left < minimum || shown.bottom - shown.top < minimum;
  }

  /**
   * Whether what runs on *el* or on an element around it (*sources*,
   * travels()) carries it in (*came*) or out, so that it does not pop.
   * *part* is what it shows, or showed, of itself; *home* is the
   * element it is in, or was in when it left the document.  It is
   * carried, by what can be told and no more, by
   * - a fade that shows it at less than full opacity in the frame in
   *   which it is seen (the first frame of one that comes, the last
   *   of one that leaves), or that had it transparent in the other
   *   frame (a late frame shows a fade at its end);
   * - a clip that leaves less than POP_PX each way of the part
   *   uncovered, in either frame;
   * - a move by at least what the part shows beyond POP_PX along one
   *   axis (it came out from under an edge, or went under it): how
   *   far the slides and the lengths of the layout that run on it or
   *   on elements around it changed in this frame, and, while the
   *   pointer is held down, how far the pointer has travelled since
   *   it went down (what a drag brings in is the user's own doing).
   * A fade or a clip that goes on for ever is no source (settingsOf),
   * and a setting or a way that is not known carries nothing.
   */
  function carried(el, home, part, came, sources) {
    const moved = pressing ? travelled.slice() : [0, 0];
    for (const source of sources) {
      if (!(source.target.contains(el) || source.target.contains(home))) continue;
      const [seen, other] = came ? [source.after, source.before] : [source.before, source.after];
      if (source.property === 'opacity') {
        if (typeof seen === 'number' && seen < FULL) return true;
        if (typeof other === 'number' && other <= CLEAR) return true;
      } else if (source.property === 'clipPath') {
        if (cutAway(part, source.target, seen) || cutAway(part, source.target, other)) return true;
      } else if (source.reach) {
        for (const axis of [0, 1]) {
          if (source.travel[axis] > 0) moved[axis] += source.travel[axis];
        }
      }
    }
    return part.right - part.left - moved[0] < POP_PX || part.bottom - part.top - moved[1] < POP_PX;
  }

  /**
   * Whether *el*, which left, was last seen at less than full
   * opacity: under a fade of the frame before (*last*, the sources of
   * that frame) on it or around it (*home*: the element it was in),
   * whatever became of that fade since.  (A page takes an element out
   * of the document a frame before its fade ends: the fade is cut
   * short and no source of this frame, and what it showed last was
   * all but clear.)
   */
  function fadedOut(el, home, last) {
    return last.some(source => source.property === 'opacity'
      && typeof source.value === 'number' && source.value < FULL
      && (source.target.contains(el) || source.target.contains(home)));
  }

  /**
   * Whether what is drawn in *el* is the user's own input: the text
   * they type and its caret (the focused text field), or the pressed
   * state of the control under the pointer, while the pointer is down
   * and for PRESS_MS after.
   */
  function ownInput(el, now) {
    const field = document.activeElement;
    const typed = !!field && (field.isContentEditable || field.matches('input, textarea'))
      && field.contains(el);
    const control = target && (pressing || now - pressedAt <= PRESS_MS)
      ? target.closest(CONTROLS) : null;
    return typed || (!!control && control.contains(el));
  }

  /**
   * How *el* is stacked among what is drawn in *root*, an element
   * around it: {level, lifted, branch}.  `level` is the z-index of the
   * outermost element from *el* up to *root* that sets one (it lifts
   * or lowers all that is in it), else 0; `lifted` says that one of
   * them is positioned (it is drawn over what is in the flow);
   * `branch` is the outermost of them.
   */
  function stackingIn(el, root) {
    const stacking = {level: 0, lifted: false, branch: el};
    for (let at = el; at !== root; at = at.parentElement) {
      const style = getComputedStyle(at);
      const level = parseInt(style.zIndex, 10);
      if (!Number.isNaN(level)) stacking.level = level;
      stacking.lifted = stacking.lifted || style.position !== 'static';
      stacking.branch = at;
    }
    return stacking;
  }

  /**
   * Whether *cover* is drawn over *el* where both are, as far as the
   * z-indexes and positions of the two and of the elements around
   * them tell (neither is in the other): the higher level is on top;
   * on one level, what is positioned is over what is in the flow, and
   * of two that are positioned the later one in the document.
   */
  function above(cover, el) {
    let root = el.parentElement;
    while (!root.contains(cover)) root = root.parentElement;
    const up = stackingIn(cover, root);
    const down = stackingIn(el, root);
    if (up.level !== down.level) return up.level > down.level;
    if (!up.lifted || !down.lifted) return up.lifted;
    return !!(down.branch.compareDocumentPosition(up.branch) & Node.DOCUMENT_POSITION_FOLLOWING);
  }

  /** Whether the box *lies* covers all of the box *part*, to MOVE_PX. */
  function covers(lies, part) {
    return lies.left <= part.left + MOVE_PX && lies.top <= part.top + MOVE_PX
      && lies.right >= part.right - MOVE_PX && lies.bottom >= part.bottom - MOVE_PX;
  }

  /**
   * Whether *cover*, which lies or lay at *lies* (the part of its box
   * in the window), lets nothing through of what lies under *part*:
   * its background colour has no transparency, neither it nor an
   * element around it is transparent, clipped to a shape, masked or
   * filtered, and what the boxes around it that clip leave of *lies*
   * still covers the part.  (How a cover was painted and clipped a
   * frame ago is not known: it is taken as it is now.)
   */
  function hides(cover, part, lies) {
    if (/rgba|\/|transparent/.test(getComputedStyle(cover).backgroundColor)) return false;
    for (let at = cover; at; at = at.parentElement) {
      const style = getComputedStyle(at);
      if (style.opacity < FULL || style.clipPath !== 'none' || style.maskImage !== 'none'
        || style.filter !== 'none') return false;
    }
    const all = {left: 0, top: 0, right: window.innerWidth, bottom: window.innerHeight};
    const view = viewOf(cover, new Map([[null, all]]));
    return covers(partOf(lies, view), part);
  }

  /**
   * Whether the user cannot see *part* of *el*, or of what was in
   * *el* a frame ago: an element that is drawn in the window lies
   * over all of it and hides it, where *lying* has it (element -> the
   * part of its box in the window: `shown` for this frame, or where
   * the elements that have moved since stood a frame ago, refresh()).
   * Such a cover is neither in *el* nor around it, is stacked above
   * it (above()) and lets nothing through (hides()).  (A picture, or
   * a cover made of several elements, is not known to hide anything;
   * nor is an element that has left the document since `shown` was
   * brought up to date.)
   */
  function unseen(el, part, lying) {
    for (const [cover, lies] of lying) {
      if (!cover.isConnected || !covers(lies, part)) continue;
      if (cover.contains(el) || el.contains(cover)) continue;
      if (above(cover, el) && hides(cover, part, lies)) return true;
    }
    return false;
  }

  /**
   * The pop of *el*, which came (*came*) or left in this frame with
   * *part* (examine(), refresh()): {el, came, part}, the part being
   * what the user saw of it; null if it did not pop for the user: it
   * showed less than POP_PX each way through the boxes around it that
   * clip, something carries it (carried()), it is their own input
   * (ownInput()), they cannot see where it is or was (unseen(): a
   * cover lies there now), one that left was not seen a frame ago (a
   * cover lay over it then, *frame*.stood, wherever that cover is
   * now: a card that slides off a row which the page took out under
   * it has shown no row), it is the page as a whole, or where it left
   * the document is not known.
   */
  function popOf(el, part, came, now, sources, frame) {
    const home = homeOf(el);
    if (!home || el.contains(document.body)) return null;
    const seen = came ? part : partOf(part, viewIn(home, frame.views));
    if (!sized(seen) || carried(el, home, seen, came, sources)) return null;
    const place = el.isConnected ? el : home;
    if (ownInput(place, now) || unseen(place, seen, shown)) return null;
    if (!came && unseen(place, seen, frame.stood)) return null;
    return {el, came, part: seen, home};
  }

  /**
   * Whether the boxes *a* and *b* (partOf()) are one: each edge within
   * MOVE_PX, and for a box that slides (*told*, toldOf()) within that
   * of how far, in pixels that can be told, what runs moved things
   * along the edge's axis in this frame.  A box that slid has moved
   * its two edges of an axis the same way, or one of them stayed (a
   * view cuts it there): one whose edges moved apart or together has
   * grown or shrunk, and is another box.
   */
  function sameBox(a, b, told = [null, null]) {
    return [['left', 'right'], ['top', 'bottom']].every((edges, axis) => {
      const most = MOVE_PX + (told[axis] ? told[axis].known : 0);
      const [lo, hi] = edges.map(edge => b[edge] - a[edge]);
      return Math.abs(lo) <= most && Math.abs(hi) <= most
        && (lo * hi >= 0 || Math.min(Math.abs(lo), Math.abs(hi)) <= MOVE_PX);
    });
  }

  /**
   * Whether an element that left in this frame (*left*: element ->
   * the part of its box that lay in the window a frame ago) had the
   * very box *part* then, or that box where the slides around what
   * came took it since (sameBox(), *told*), and was not last seen
   * under a fade (*last*: fadedOut()).  What comes with that box
   * is a picture of it: the page draws one where an element stood
   * that its state takes elsewhere in the same step, and has the
   * picture fade.  Why the other left is not asked: a press on it,
   * or a clip that the same frame put around it, took nothing from
   * what it showed a frame ago.
   */
  function pictured(part, left, last, told) {
    for (const [el, was] of left) {
      if (sameBox(was, part, told) && !fadedOut(el, homeOf(el), last)) return true;
    }
    return false;
  }

  /**
   * Whether an element that came in this frame (*arrived*: the
   * outermost of them) shows the very box *part* (sameBox()) that
   * another showed when it left, under a fade from full opacity to
   * clear (*sources*: one on it or around it that ends at CLEAR or
   * less and was at FULL or more a frame ago, or set out from there
   * since).  It is the picture of what left, on its way out: the page
   * drew it where the part stood in the step that took the part.  The
   * first frame that shows the picture may be one into its fade; the
   * fade then carries it (carried()), and it does not stand for the
   * part among what came.  A box that fades in there, or one that
   * comes into a fade that was under way, is no picture of what left.
   */
  function leavingPicture(part, arrived, sources, fresh) {
    return arrived.some(el => sameBox(shown.get(el), part)
      && sources.some(source => source.property === 'opacity' && source.end !== null
        && source.end <= CLEAR && fromFull(source, fresh) && source.target.contains(el)));
  }

  /**
   * Whether the fade *source* was at full opacity a frame ago, or set
   * out from there since.  Where neither is known (setOut(): by the
   * clock of the animations of a page that is behind, the fade began
   * before the frame before this one), a fade that names no lower
   * start, on an element that came into the document since that
   * frame (*fresh*: what was added, each with what it holds), cannot
   * have been under way before: it set out from what its element
   * shows.
   */
  function fromFull(source, fresh) {
    if (typeof source.before === 'number') return source.before >= FULL;
    return (source.start === null || source.start >= FULL)
      && fresh.some(root => root.contains(source.target));
  }

  /** Note anew what is drawn in the window (`shown`, `hidden`): a look at the whole page. */
  function census() {
    const all = {left: 0, top: 0, right: window.innerWidth, bottom: window.innerHeight};
    shown.clear();
    hidden.clear();
    touched.clear();
    scrolled.clear();
    roamAt = null;
    const frame = {views: new Map([[null, all]]), came: [], slight: [], done: new Set()};
    look(document.documentElement, false, frame);
  }

  /**
   * Whether what left with *pop* was drawn anew in place by something
   * too slight to pop itself (*slight*: what came in this frame and
   * shows less than POP_PX one way, examine()): that came at once,
   * under no fade of *sources*, and covers all of what left but less
   * than POP_PX across and less than POP_PX down (bare()).  A line
   * drawn anew a few pixels lower than the one before is that; a
   * hairline in the place of a row is not.  (Whether what came paints
   * anything is not known, as for all that comes.)
   */
  function redrawnSlighter(pop, slight, sources) {
    return slight.some(other => bare(pop.part, other.part, 'left', 'right') < POP_PX
      && bare(pop.part, other.part, 'top', 'bottom') < POP_PX
      && !sources.some(source => source.property === 'opacity'
        && source.target.contains(other.el)
        && typeof source.after === 'number' && source.after < FULL));
  }

  /** How much of the box *a*, from its edge *lo* to its edge *hi*, the box *b* does not cover. */
  function bare(a, b, lo, hi) {
    return a[hi] - a[lo] - Math.max(0, Math.min(a[hi], b[hi]) - Math.max(a[lo], b[lo]));
  }

  /**
   * Whether the browser has drawn content of the page: its first
   * contentful paint is on record (always so in a browser that
   * records none).  Until then the frames show the page's first
   * picture coming together: the document is still being read (a
   * slowed processor draws the body before it has read the loading
   * cover in it), and what is drawn has nothing before it to pop
   * from.
   */
  function hasPainted() {
    if (!painted) {
      painted = !PerformanceObserver.supportedEntryTypes.includes('paint')
        || performance.getEntriesByName('first-contentful-paint').length > 0;
    }
    return painted;
  }

  /**
   * Whether the pop *a* shows POP_PX or more beyond the pop *b* on
   * some side: enough of it to count lies where *b* is not.
   */
  function beyond(a, b) {
    return b.part.left - a.part.left >= POP_PX || a.part.right - b.part.right >= POP_PX
      || b.part.top - a.part.top >= POP_PX || a.part.bottom - b.part.bottom >= POP_PX;
  }

  /**
   * Note what popped in or out in the frame that was just drawn: an
   * element that shows POP_PX each way in the window and is drawn now
   * and was not a frame ago, or the reverse, and did so for the user
   * (popOf()); what left under a fade of the frame before did not
   * (fadedOut()).  Of elements that came or went one in another, the
   * outermost counts.  One that came where another left in the same
   * frame, or left where another came, counts only if it shows POP_PX
   * or more beyond that other (beyond()): an element drawn anew in
   * place does not, a line taller or not; a menu drawn where a button
   * was does, and the button under it does not.  Nor does one count
   * that came with the very box of another that left in this frame
   * and was not under a fade (pictured()), whether that other counts
   * or not, nor one that left where its picture came in this frame,
   * already fading from full opacity (leavingPicture()), or where
   * something too slight to pop itself came in its place
   * (redrawnSlighter()).  Nothing counts in a frame
   * that is *exempt* (a view transition shows pictures of the page;
   * the window's width went over the width at which the page changes
   * its layout), and the first frame of a measurement only notes what
   * is there.
   * So does every frame until the browser has drawn content of the
   * page (hasPainted()).
   *
   * What left is found by asking every element of `shown` in every
   * frame.  What may have come is found where the document changed
   * since the last frame (`touched`: an element that came into it,
   * with what is in it, and what a changed attribute may have shown:
   * lookAtChanged()), where an animation runs on an element that was
   * not drawn or slides one (*sources*, slides()), in a box whose
   * content was scrolled (`scrolled`), and by the rolling look of
   * roam().
   */
  function pops(st, now, phase, sources, exempt) {
    const all = {left: 0, top: 0, right: window.innerWidth, bottom: window.innerHeight};
    const frame = {
      views: new Map([[null, all]]), came: [], slight: [], done: new Set(), fresh: [],
      stood: new Map(),
    };
    // A window of another size may be laid out by other rules.
    if (all.right !== st.width || all.bottom !== st.height) framings = new WeakMap();
    if (!st.popsReady || !hasPainted()) {
      st.popsReady = true;
      census();
      return;
    }
    const left = refresh(all, frame.stood);
    const changed = [];
    for (const [el, isNew] of touched) {
      if (!el.isConnected) continue;
      if (isNew) {
        frame.fresh.push(el);
        look(el, true, frame);
      } else changed.push(el);
    }
    touched.clear();
    // Before the look at what changed, which looks at an element once
    // and not into it: a box that slides by an attribute set in every
    // frame is looked into.
    for (const source of sources) {
      if (hidden.has(source.target)) glance(source.target, frame);
      else if (slides(source, frame.views)) look(source.target, false, frame);
    }
    // What a scroll brought into view is announced by no change of
    // the document either, and is looked at in the frame that shows
    // it, as what slides in is: a page that draws a row anew where it
    // stands then finds the row that stood there noted (pictured()).
    for (const el of scrolled) {
      if (el.isConnected) look(el, false, frame);
    }
    scrolled.clear();
    if (changed.length) lookAtChanged(changed, frame);
    roam(frame);
    if (exempt) return;
    const arrived = outermost(frame.came);
    const came = arrived
      .map(el => popOf(el, shown.get(el), true, now, sources, frame)).filter(Boolean);
    const gone = outermost([...left.keys()])
      .filter(el => !fadedOut(el, homeOf(el), st.sources))
      .map(el => popOf(el, left.get(el), false, now, sources, frame)).filter(Boolean);
    for (const pop of came.concat(gone)) {
      if ((pop.came ? gone : came).some(other => !beyond(pop, other))) continue;
      if (pop.came
        ? left.size > 0 && pictured(pop.part, left, st.sources, toldOf(pop.el, sources))
        : leavingPicture(pop.part, arrived, sources, frame.fresh)
          || redrawnSlighter(pop, frame.slight, sources)) continue;
      st.popCount += 1;
      if (st.pops.length >= MAX_RECORDS) continue;
      st.pops.push({
        t: round(now), phase: phase.name, kind: pop.came ? 'appeared' : 'left',
        element: (pop.el.isConnected || pop.el.id ? '' : describe(pop.home) + ' > ')
          + describe(pop.el),
        w: round(pop.part.right - pop.part.left), h: round(pop.part.bottom - pop.part.top),
      });
    }
  }

  /**
   * Whether a move of the anchor *name* by *far* pixels ([across,
   * down]) is the doing of the pointer that is held down: with it,
   * the anchor has moved no further along either axis since the
   * pointer went down than the pointer has travelled along that axis.
   * Such a move is added to what the anchor has `followed`.  (How an
   * anchor follows is its own affair: at once or late, all the way or
   * part of it; further than the pointer went it does not follow.)
   */
  function follows(name, far) {
    const done = followed.get(name) || [0, 0];
    const next = [done[0] + far[0], done[1] + far[1]];
    if (next[0] > travelled[0] + MOVE_PX || next[1] > travelled[1] + MOVE_PX) return false;
    followed.set(name, next);
    return true;
  }

  /**
   * Count one move of the anchor *name*.  An unexpected one is the
   * *jump* that goes on record, for the frame and the phase it was
   * seen in; a frame with several jumps is one frame with jumps.
   */
  function count(st, name, kind, jump) {
    const tally = st.anchors[name] || (st.anchors[name] = {
      unexpected: 0, animated: 0, allowed: 0, max_px: 0,
    });
    tally[kind] += 1;
    if (kind !== 'unexpected') return;
    tally.max_px = Math.max(tally.max_px, jump.move.px);
    if (st.moves.length < MAX_RECORDS) st.moves.push(jump.move);
    if (st.jumpFrames.has(jump.move.t)) return;
    st.jumpFrames.add(jump.move.t);
    st.moveFrames += 1;
    jump.phase.jump_frames += 1;
  }

  /** Compare the frame that was just drawn with the one before it. */
  function judge(st, now) {
    const phase = st.phases[st.phases.length - 1];
    const {sources: running, morphs} = movers();
    const morphing = morphs || st.morphs;
    // After a late frame the browser may draw another at the same time
    // of the animations' clock: no animation has moved on in it, so it
    // says nothing about how steadily one moves an anchor.
    const clock = document.timeline.currentTime;
    const repeated = clock !== null && clock === st.clock;
    const boxes = readBoxes();
    // How far the window's edge went in this frame, the frame in which
    // the page heard of the new size (sample()) and answered it: what
    // the edge moves, it moves in this frame.
    const slack = Math.max(
      Math.abs(window.innerWidth - st.width), Math.abs(window.innerHeight - st.height));
    // Whether the window's width went over the width at which the page
    // changes its layout (the phase names it) in this frame.
    const switched = !!phase.layoutWidth
      && (st.width < phase.layoutWidth) !== (window.innerWidth < phase.layoutWidth);
    // Only at the switch: the composer moves with the chat's lower
    // edge, and so does the lower edge of a side panel, which ends at
    // the window's edge where it is docked and over the bar where it
    // is a card. Its signed step is the exact change in room for the bar.
    const foot = (boxes.get('phone_nav')?.t ?? window.innerHeight)
      - (st.boxes.get('phone_nav')?.t ?? st.height);
    // On the desktop the chat and the open file start under the same
    // tab row; with no file pane the chat starts under the strip along
    // the window's top (at the window's top in a page without one).
    const ceiling = document.getElementById('top-strip')?.getBoundingClientRect().bottom ?? 0;
    const head = (boxes.get('file_pane')?.t ?? ceiling) - (st.boxes.get('file_pane')?.t ?? ceiling);
    const sources = travels(running, st.sources, st.clock === null ? NaN : clock - st.clock);
    const extents = new Map();
    resized(sources, extents, st.extents);
    const sizes = new Map();
    for (const source of sources) {
      if (source.reach === 'flow') spread(source, sizes, st.sizes);
    }
    // The page answers a move of the pointer in its next frame: what a
    // held pointer drags may still move in the frame after its release.
    const dragging = phase.drags && (pressing || st.pressing);
    // How far each anchor moved under an animation in this frame, the
    // moves to count, and the anchors that are not drawn for a blink.
    const eased = new Map();
    const moved = [];
    const blinking = new Map();
    for (const [name, before] of st.boxes) {
      const corner = CORNER.has(name);
      let box = boxes.get(name);
      if (corner && !(box && box.el === before.el)) box = boxOf(sameRow(before.el));
      if (!box || !(corner || box.el === before.el)) continue;
      const dl = box.l - before.l;
      const dt = box.t - before.t;
      const dr = corner ? 0 : box.r - before.r;
      const db = corner ? 0 : box.b - before.b;
      const far = [Math.max(Math.abs(dl), Math.abs(dr)), Math.max(Math.abs(dt), Math.abs(db))];
      const px = Math.max(far[0], far[1]);
      // A fixed anchor may move as far as the window's edge did, the
      // rows as the text wraps again.  Where the window's width went
      // over the width at which the page changes its layout, a fixed
      // anchor may also move across the page as far as the other
      // layout has it.
      const followsFoot = switched && Math.abs(db - foot) <= MOVE_PX
        && (name === 'chat_column'
          ? Math.abs(dt) <= slack + MOVE_PX || Math.abs(dt - head) <= MOVE_PX
          : (name === 'chats_panel' || name === 'info_panel')
            ? Math.abs(dt) <= slack + MOVE_PX
            : (name === 'composer' || name === 'task_input' || name === 'send')
              && Math.abs(dt - foot) <= MOVE_PX);
      const windows = px <= slack + MOVE_PX || !(name in ANCHORS)
        || (switched && far[1] <= slack + MOVE_PX) || followsFoot;
      const allowed = phase.moves.has(name) || (slack > 0 && windows);
      if (!box.drawn) {
        // The first frame it is not drawn in may come late: the anchor
        // stood drawn on the screen until then.  It is compared next
        // with where it was drawn last, or with where the scenario or
        // the window has moved its box since.
        if (before.drawn && (!before.blinks || now - before.at <= BLINK_MS)) {
          const kept = allowed ? Object.assign(box, {at: before.at, drawn: true}) : before;
          kept.blinks = true;
          blinking.set(name, kept);
        }
        continue;
      }
      if (!before.drawn || !(box.seen || before.seen) || !px) continue;
      // A drawer may first acquire its full box behind the phone bar: not
      // even one pixel was drawn before, nor is it under the opening clip.
      if (!before.seen && sources.some(source => source.property === 'clipPath'
        && source.target.contains(box.el)
        && cutAway(inWindow(box.el), source.target, source.after, 1))) continue;
      // How far what runs can have moved the anchor along each axis,
      // and how far it moved along an axis something can move it along.
      const told = toldOf(box.el, sources);
      const animated = morphing || told[0] !== null || told[1] !== null;
      if (animated) eased.set(name, far.map((moved, axis) => (told[axis] === null ? 0 : moved)));
      if (px <= MOVE_PX) continue;
      const steadily = st.eased.get(name) || [0, 0];
      const verdicts = far.map((moved, axis) => verdict(moved, told[axis], steadily[axis]));
      let kind = 'unexpected';
      if (allowed) kind = 'allowed';
      else if (morphing || verdicts.every(answer => answer === 'yes')) kind = 'animated';
      else if (dragging && follows(name, far)) kind = 'allowed';
      else if (name === 'output_scroll' && (rowStayed(st.boxes.get('first_row'))
        || pictureStands(st.boxes.get('first_row')))) continue;
      else if (box.seen && unseen(box.el, inWindow(box.el), shown)) continue;
      // What runs can move the anchor by an amount that cannot be told,
      // and was not moving it a frame ago: the next frame tells whether
      // this move is its first.
      else if (!verdicts.includes('no')) kind = 'undecided';
      const jump = kind === 'allowed' || kind === 'animated' ? null : {
        phase, far, open: verdicts.map(answer => answer === 'open'),
        move: {
          t: round(now), phase: phase.name, anchor: name, element: describe(box.el),
          px: round(px), dl: round(dl), dt: round(dt), dr: round(dr), db: round(db),
          animation: animated,
        },
      };
      moved.push([name, kind, jump]);
    }
    for (const jump of st.undecided) {
      const next = eased.get(jump.move.anchor);
      if (repeated && next === undefined) {
        moved.push([jump.move.anchor, 'undecided', jump]);
        continue;
      }
      const steady = jump.open.every(
        (open, axis) => !open || (!!next && next[axis] >= jump.far[axis] * STEADY_SHARE));
      count(st, jump.move.anchor, steady ? 'animated' : 'unexpected', jump);
    }
    // What the frame before told of an anchor that stood still in a
    // repeated frame is what the next frame is compared with.
    if (repeated) {
      for (const [name, px] of st.eased) {
        if (!eased.has(name)) eased.set(name, px);
      }
    }
    st.undecided = [];
    for (const [name, kind, jump] of moved) {
      if (kind === 'undecided') st.undecided.push(jump);
      else count(st, name, kind, jump);
    }
    st.eased = eased;

    const scroll = boxes.get('output_scroll');
    if (scroll && phase.follow) {
      const gap = scroll.el.scrollHeight - scroll.el.clientHeight - scroll.t;
      if (gap > MOVE_PX) {
        st.follow.gap_frames += 1;
        st.follow.gap_max = Math.max(st.follow.gap_max, round(gap));
      }
      const before = st.boxes.get('output_scroll');
      if (before && before.t - scroll.t > MOVE_PX) {
        st.follow.reversals += 1;
        st.follow.reversal_max = Math.max(st.follow.reversal_max, round(before.t - scroll.t));
      }
    }

    const line = phase.reader ? readerLine() : null;
    const lost = line && st.line
      && (line.text !== st.line.text || Math.abs(line.top - st.line.top) > MOVE_PX);
    if (lost) {
      st.lineFrames += 1;
      if (st.lines.length < MAX_RECORDS) {
        st.lines.push({t: round(now), phase: phase.name, from: st.line, to: line});
      }
    }
    st.line = line;
    pops(st, now, phase, sources, morphing || switched);
    // What blinks is compared next with where it was drawn last.
    for (const [name, before] of blinking) boxes.set(name, before);
    st.boxes = boxes;
    st.sources = running;
    st.extents = extents;
    st.sizes = sizes;
    st.pressing = pressing;
    st.morphs = morphs;
    st.clock = clock;
    st.width = window.innerWidth;
    st.height = window.innerHeight;
  }

  /**
   * Whether the window has a size that the page has not heard of.  The
   * browser lays a page out for a new size of its window at once, and
   * tells the page (the resize event, the listeners of media queries)
   * in the frame that follows: what is laid out in between has the
   * new size and the page's answer to the old one, a state that no
   * frame shows.
   */
  function unheard(st) {
    const size = [window.innerWidth, window.innerHeight];
    if (size[0] === st.width && size[1] === st.height) return false;
    return !(heard && heard[0] === size[0] && heard[1] === size[1]);
  }

  /**
   * The task that follows a frame: judge it, then wake who waited for
   * it.  A frame after which the window has a size the page has not
   * heard of is not judged: the next one is, against the frame before
   * (for UNHEARD_FRAMES at most, should no resize event come).
   */
  function sample() {
    const waiters = drawn.shift() || [];
    const st = state;
    if (st && unheard(st) && st.unheard < UNHEARD_FRAMES) {
      st.unheard += 1;
    } else if (st) {
      st.unheard = 0;
      const began = performance.now();
      judge(st, began);
      const spent = performance.now() - began;
      st.probe.ms += spent;
      st.probe.max_ms = Math.max(st.probe.max_ms, spent);
    }
    for (const wake of waiters) wake();
  }

  function onFrame(timestamp) {
    const st = state;
    if (!st) {
      looping = false;
      return;
    }
    if (st.lastFrame !== null) st.intervals.push(round(timestamp - st.lastFrame));
    st.lastFrame = timestamp;
    drawn.push(waiting);
    waiting = [];
    requestAnimationFrame(onFrame);
    sampleAfterFrame();
  }

  /**
   * A promise for the next frame that begins from now on: it resolves
   * when that frame was drawn and, while a measurement runs, sampled.
   * What the page drew in answer to earlier input is then on record.
   */
  function settle() {
    return new Promise(resolve => {
      if (state) waiting.push(resolve);
      else requestAnimationFrame(() => setTimeout(resolve, 0));
    });
  }

  function onShift(entry) {
    return {
      t: round(entry.startTime),
      value: entry.value,
      input: entry.hadRecentInput,
      sources: entry.sources.map(source => ({
        element: describe(source.node),
        from: [round(source.previousRect.x), round(source.previousRect.y),
          round(source.previousRect.width), round(source.previousRect.height)],
        to: [round(source.currentRect.x), round(source.currentRect.y),
          round(source.currentRect.width), round(source.currentRect.height)],
      })),
    };
  }
  function onLongFrame(entry) {
    return {t: round(entry.startTime), ms: round(entry.duration),
      blocking_ms: round(entry.blockingDuration)};
  }
  function onLongTask(entry) {
    return {t: round(entry.startTime), ms: round(entry.duration)};
  }

  /**
   * Collect the entries of *type* from the start of the page on; the
   * records wait in `kept` until a measurement takes those of its window.
   */
  function observe(type, record) {
    const kept = [];
    const observer = new PerformanceObserver(list => {
      for (const entry of list.getEntries()) kept.push(record(entry));
    });
    observer.observe({type, buffered: true});
    return {
      /** The records that started at or after *since*. */
      since(since) {
        for (const entry of observer.takeRecords()) kept.push(record(entry));
        return kept.filter(item => item.t >= since);
      },
    };
  }

  const shifts = observe('layout-shift', onShift);
  const longFrames = observe('long-animation-frame', onLongFrame);
  const longTasks = observe('longtask', onLongTask);

  function phaseOf(options, name) {
    const moves = options && options.moves;
    return {
      name,
      t: round(performance.now()),
      moves: new Set(moves === 'pointer' ? [] : moves || []),
      drags: moves === 'pointer',
      follow: !!(options && options.follow),
      reader: !!(options && options.reader),
      layoutWidth: (options && options.layout_width) || 0,
      jump_frames: 0,
    };
  }

  /** Begin a measurement at time *since* of the page (default: now). */
  function start(since) {
    const t0 = since === undefined ? performance.now() : since;
    const first = phaseOf(null, 'start');
    first.t = round(t0);
    state = {
      t0, phases: [first], intervals: [], lastFrame: null, boxes: new Map(), sources: [],
      extents: new Map(), sizes: new Map(), pressing: false, unheard: 0,
      morphs: false, eased: new Map(), undecided: [], clock: null,
      jumpFrames: new Set(), pops: [], popCount: 0, popsReady: false,
      moves: [], moveFrames: 0, anchors: {}, line: null, lines: [], lineFrames: 0,
      follow: {gap_frames: 0, gap_max: 0, reversals: 0, reversal_max: 0},
      probe: {ms: 0, max_ms: 0}, width: window.innerWidth, height: window.innerHeight,
      resized: 0,
    };
    if (!looping) {
      looping = true;
      requestAnimationFrame(onFrame);
    }
  }

  /** Begin phase *name* of the scenario (see the head of this file). */
  function mark(name, options) {
    if (!state) return;
    const phase = phaseOf(options, name);
    state.phases.push(phase);
    // The line the reader is on when the phase begins is the one to keep.
    state.line = phase.reader ? readerLine() : null;
  }

  function phaseAt(phases, t) {
    let name = phases[0].name;
    for (const phase of phases) {
      if (phase.t <= t) name = phase.name;
    }
    return name;
  }

  /** End the measurement and return its raw records. */
  function stop() {
    const st = state;
    state = null;
    for (const wake of drawn.splice(0).flat().concat(waiting.splice(0))) wake();
    if (!st) return null;
    // No frame follows the last one: what an animation may have begun
    // in it is left to the animation.
    for (const jump of st.undecided) count(st, jump.move.anchor, 'animated', jump);
    const phases = st.phases.map(phase => ({
      name: phase.name, t: phase.t, jump_frames: phase.jump_frames,
    }));
    const shiftRecords = shifts.since(st.t0);
    for (const shift of shiftRecords) shift.phase = phaseAt(phases, shift.t);
    return {
      duration_ms: round(performance.now() - st.t0),
      phases,
      intervals: st.intervals,
      shifts: shiftRecords,
      moves: st.moves,
      move_frames: st.moveFrames,
      anchors: st.anchors,
      line_frames: st.lineFrames,
      lines: st.lines,
      follow: st.follow,
      pops: st.pops,
      pop_count: st.popCount,
      long_frames: longFrames.since(st.t0),
      long_tasks: longTasks.since(st.t0),
      probe_ms: round(st.probe.ms),
      probe_max_ms: round(st.probe.max_ms),
    };
  }

  /**
   * The anchors now, but for the pressed element:
   * name -> {element, seen, box}; seen says the user can see it (in
   * view and not covered), the box is [left, top, right, bottom], or
   * [left, top] where only the corner counts.
   */
  function boxes() {
    const result = {};
    census();
    for (const [name, box] of readBoxes()) {
      if (name === 'target') continue;
      const edges = CORNER.has(name) ? [box.l, box.t] : [box.l, box.t, box.r, box.b];
      result[name] = {
        element: describe(box.el), seen: box.seen && !unseen(box.el, inWindow(box.el), shown),
        box: edges.map(round),
      };
    }
    return result;
  }

  // The pressed element is watched from the press on: where it was
  // when the pointer went down is where the user expects it to stay.
  window.addEventListener('pointerdown', event => {
    target = event.target instanceof Element ? event.target : null;
    pressing = true;
    pressedAt = performance.now();
    heldAt = [event.clientX, event.clientY];
    travelled = [0, 0];
    followed = new Map();
    if (!state) return;
    const box = boxOf(target);
    if (box) state.boxes.set('target', box);
    else state.boxes.delete('target');
  }, true);

  // A finger that pans the page is no pointer to the page from then
  // on (`pointercancel`) and still on the glass: its touch events tell
  // where it goes and when it lifts.
  function onDrag(point) {
    if (!pressing) return;
    travelled = [
      travelled[0] + Math.abs(point.clientX - heldAt[0]),
      travelled[1] + Math.abs(point.clientY - heldAt[1]),
    ];
    heldAt = [point.clientX, point.clientY];
  }
  function onTouchMove(event) {
    onDrag(event.touches[0]);
  }
  function onRelease() {
    pressing = false;
    pressedAt = performance.now();
  }
  function onPointerCancel(event) {
    if (event.pointerType !== 'touch') onRelease();
  }
  function onTouchEnd(event) {
    if (!event.touches.length) onRelease();
  }
  function onResize() {
    heard = [window.innerWidth, window.innerHeight];
  }
  // The box whose content scrolled (`scrolled`); the window's is the
  // document's.
  function onScroll(event) {
    if (state) scrolled.add(event.target.nodeType === 1 ? event.target : document.documentElement);
  }
  window.addEventListener('scroll', onScroll, true);
  window.addEventListener('resize', onResize, true);
  window.addEventListener('pointermove', onDrag, true);
  window.addEventListener('touchmove', onTouchMove, true);
  window.addEventListener('pointerup', onRelease, true);
  window.addEventListener('pointercancel', onPointerCancel, true);
  window.addEventListener('touchend', onTouchEnd, true);
  window.addEventListener('touchcancel', onTouchEnd, true);

  // What may show or hide an element is noted as it happens (`touched`):
  // an element that comes into the document, and an attribute that is
  // set to something else (a class that is added to an element that
  // has it changes nothing).
  function onMutations(records) {
    if (!state) return;
    for (const record of records) {
      for (const node of record.addedNodes) {
        if (node.nodeType === 1) touched.set(node, true);
      }
      for (const node of record.removedNodes) leftFrom.set(node, record.target);
      const el = record.target;
      if (record.type !== 'attributes') continue;
      framings.delete(el);
      if (!touched.has(el) && el.getAttribute(record.attributeName) !== record.oldValue) {
        touched.set(el, false);
      }
    }
  }
  new MutationObserver(onMutations).observe(
    document, {subtree: true, childList: true, attributes: true, attributeOldValue: true});

  window.__smooth = {start, mark, settle, stop, boxes};
  // Load to idle is measured from the first byte: session.py sets this
  // flag in an init script that runs before this one.
  if (window.__smoothFromLoad) start(0);
})();
