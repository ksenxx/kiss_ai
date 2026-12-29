# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E tests: the UI smoothness harness measures the real chat page.

``scripts/ui_smoothness/measure.py`` serves the chat page of a source
tree, drives it in headless Chromium and reports layout shifts, jumps
of anchor elements, frame pacing and main-thread work.  These tests
run it on this checkout's page:

* the command line runs one short scenario (S9: type until the
  composer has grown, then clear) on a processor slowed twice and
  writes and prints its metrics, prints the same tables again from the
  result file, finds no change between that file and itself, says so
  when the other file was measured with another version of the
  harness or at another speed, and names a run whose page threw an
  error under the tables;
* the window dragged over the width at which the page changes its
  layout (S7) is reported with no jump, and the panels that open in
  the flow of the chat (S11) with the steps the chat makes way in;
* the long code block of an answer that gets its colours under a
  reader who looks at it (S12) is reported with no jump and no pop on
  desktop and phone, and with a jump of what the reader looks at under
  a sheet of the test that shows the code as an inline box until then,
  each line as tall as the block's own font makes it;
* of what moves while the window is dragged over that width and back,
  only the layout's switch in the frame of the crossing is the
  window's: Send, which a script of the test displaces two frames
  later, is reported both ways, and the composer as it is laid out for
  a width the page has not heard of yet, a state no frame shows, is
  not;
* a page whose composer is displaced by a style the test itself
  injects is reported with a layout shift and a jump of that size, and
  the same page left alone is reported with neither; a composer that a
  transition slides, or that an animation moves by its layout, is no
  jump, not even when a busy page shows most of the way, or all of it,
  in one late frame, nor is one that follows the pointer that drags
  it, or a transcript whose edge an animation deep in the composer
  lifts; one that is displaced in the frame a slide starts on it,
  under an animation that only rises a few pixels, beside an animation
  that cannot move it, by the page as it takes an animation off before
  its end, across the pointer's way or beyond it, or by a margin while
  the animation deep in it runs, is, also under a sheet without
  colour, under a cover that is half clear and under the corner of a
  cover; and one that is displaced under a view transition, or under
  an opaque cover, is not;
* a transcript that a script of the test scrolls away under the reader
  is reported with a jump, and one whose scroll position changes only
  to make up for content added above the reader is not;
* a Chats list that a script of the test renders anew, every row a new
  element, is reported with a jump when its chats come back lower, and
  not when they come back where they were;
* a box that a script of the test draws on the page or takes off it in
  one frame is reported as a pop, whether it comes into the document
  or a style shows it, and so is one drawn where a much smaller one
  was; one that fades in or out is not, even when the page takes it
  out before its fade has ended; nor is one that is drawn anew in
  place, a line taller, that is too small, that something covers, that
  the pressed control shows in itself, that is drawn where the pressed
  control stood when the press took it away, or that the user types
  into the focused field;
* a page that a loaded machine keeps busy at its start is called
  booted when it has had the chats it asks for a second time, not
  before;
* a phone page on a processor slowed six times, which says that it is
  ready long after it asked for its projects, hears of them once the
  fake daemon has announced itself, as from the real one, and so lists
  its chats.

The branches that need a scenario to fail (``error`` in a result, exit
status 1, the ``FAILED`` lines of the tables) are not covered: a
scenario fails only on a page that lacks an element it presses, and
this checkout's page has them all.
"""

from __future__ import annotations

import http.server
import importlib
import json
import os
import sys
import threading
import time
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[4]
SCRIPTS = REPO / "scripts"

# The injected jump: the composer leaves its place in one frame.
JUMP_CSS = "#input-container { margin-bottom: 40px !important; transition: none !important; }"

# A transition slides the composer 300px up, fast at first and slowly at the end.
SLIDE_CSS = (
    "#input-container { transition: translate 300ms ease-out !important;"
    " translate: 0 -300px !important; }"
)

# The transition slides the composer back while the page is busy for
# 250 ms from the frame in which the slide starts: the next frame shows
# most of the way at once.
LATE_SLIDE_JS = """() => {
  const style = document.createElement('style');
  style.textContent = '#input-container { translate: 0 0 !important; }';
  document.head.append(style);
  requestAnimationFrame(() => {
    const end = performance.now() + 250;
    while (performance.now() < end) {}
  });
}"""

# An animation moves the composer 120px up by its layout (the offset of
# a relatively positioned box), fast at first, while the page is busy
# for 250 ms from the frame in which the animation starts.  It also
# names a height limit that a style of the composer overrules: that
# setting stays `none`, which is no length.
LATE_LAYOUT_JS = """() => {
  const composer = document.querySelector('#input-container');
  composer.style.position = 'relative';
  composer.style.setProperty('max-height', 'none', 'important');
  composer.animate(
    {top: ['0px', '-120px'], maxHeight: ['500px', '500px']},
    {duration: 300, easing: 'ease-out', fill: 'forwards'});
  requestAnimationFrame(() => {
    const end = performance.now() + 250;
    while (performance.now() < end) {}
  });
}"""

# An animation of 200 ms moves the composer another 120px up while the
# page is busy for 350 ms from the frame in which it starts: it is over
# in the next frame.  Its offset falls back when it ends, and the page
# keeps the composer where the animation left it by other means, as a
# page does that folds a row away and then takes it out.  (The last
# phase of its test: the transform stays.)
LATE_END_JS = """() => {
  const composer = document.querySelector('#input-container');
  const animation = composer.animate({top: ['-120px', '-240px']}, {duration: 200});
  animation.onfinish = () => { composer.style.transform = 'translateY(-120px)'; };
  requestAnimationFrame(() => {
    const end = performance.now() + 350;
    while (performance.now() < end) {}
  });
}"""

# The composer stands 120px higher, and the next press anywhere starts
# an animation of 260 ms that moves it back down by its layout, fast
# at first, while each of the next six frames keeps the page busy for
# 40 ms.  After a press the browser may draw such frames in a row
# before it lets any other task run, the one that samples them for the
# harness among them: the animation is then first seen under way, when
# little of its way is left.
ARM_PRESS_JS = """() => {
  const composer = document.querySelector('#input-container');
  composer.style.position = 'relative';
  composer.style.top = '-120px';
  let frames = 0;
  function dearFrame() {
    const end = performance.now() + 40;
    while (performance.now() < end) {}
    frames += 1;
    if (frames < 6) requestAnimationFrame(dearFrame);
  }
  function onPress() {
    composer.animate(
      {top: ['-120px', '0px']},
      {duration: 260, easing: 'cubic-bezier(0, 1, 0, 1)', fill: 'forwards'});
    requestAnimationFrame(dearFrame);
  }
  window.addEventListener('click', onPress, {once: true, capture: true});
}"""

# The same way back, but no frame is dear: the animation is set 250 ms
# ahead when it is made, so the next frame shows the composer nearly
# 120px higher, and no time has passed in which it got there.
SET_AHEAD_JS = """() => {
  const composer = document.querySelector('#input-container');
  const animation = composer.animate(
    {top: ['0px', '-120px']},
    {duration: 600, easing: 'cubic-bezier(0, 1, 0, 1)', fill: 'forwards'});
  animation.currentTime = 250;
}"""

# An animation of 600 ms moves the composer 120px up at an even pace.
# After 200 ms the page takes it off and sets the composer where the
# animation would have ended: the rest of the way, some 80px, in one
# frame.
CUT_SHORT_JS = """() => {
  const composer = document.querySelector('#input-container');
  composer.style.position = 'relative';
  const animation = composer.animate({top: ['0px', '-120px']}, {duration: 600});
  setTimeout(() => {
    animation.cancel();
    composer.style.top = '-120px';
  }, 200);
}"""

# The next press anywhere displaces the composer by 40px in one frame
# and starts an animation of 260 ms beside it that cannot move it: a
# box of 1px, out of the flow, travels 300px across the page, fast at
# first, while each of the next six frames keeps the page busy for
# 40 ms.
ARM_BYSTANDER_JS = """() => {
  const composer = document.querySelector('#input-container');
  const dot = document.createElement('div');
  dot.id = 'test-dot';
  dot.style.cssText = 'position: absolute; left: 0; top: 0; width: 1px; height: 1px;';
  composer.parentElement.append(dot);
  let frames = 0;
  function dearFrame() {
    const end = performance.now() + 40;
    while (performance.now() < end) {}
    frames += 1;
    if (frames < 6) requestAnimationFrame(dearFrame);
  }
  function onPress() {
    composer.style.position = 'relative';
    composer.style.top = '-40px';
    dot.animate(
      {left: ['0px', '300px']},
      {duration: 260, easing: 'cubic-bezier(0, 1, 0, 1)', fill: 'forwards'});
    requestAnimationFrame(dearFrame);
  }
  window.addEventListener('click', onPress, {once: true, capture: true});
}"""

# The composer follows the pointer that is held down, up the page.
# When the pointer has gone 30px, the composer is also 40px across the
# page at once, where the pointer never went; when it has gone 70px,
# the composer is another 100px up at once, further than the pointer.
FOLLOW_JS = """() => {
  const composer = document.querySelector('#input-container');
  composer.style.transition = 'none';
  let from = null;
  window.testFollow = event => {
    const point = event.touches ? event.touches[0] : event;
    if (event.type === 'pointerdown') from = point.clientY;
    if (from === null) return;
    const up = from - point.clientY;
    composer.style.translate = (up >= 30 ? 40 : 0) + 'px ' + -(up + (up >= 70 ? 100 : 0)) + 'px';
  };
  for (const type of ['pointerdown', 'pointermove', 'touchmove']) {
    window.addEventListener(type, window.testFollow, true);
  }
}"""

# An animation deep in the composer makes it 60px higher in 300 ms (the
# padding of the box around its text field grows), which lifts the
# transcript's lower edge with it; after 150 ms the composer is another
# 40px higher at once, by a margin that nothing animates.  The margin
# is set right after a frame was sampled and shows in the next one,
# with what the animation added between the two, the more the later
# that frame is drawn: the promise resolves with those pixels once it
# was sampled.
DEEP_GROWTH_JS = """() => {
  const wrap = document.querySelector('#input-wrap');
  const area = document.querySelector('#input-area');
  const padding = () => parseFloat(getComputedStyle(wrap).paddingTop);
  const pad = padding();
  wrap.animate({paddingTop: [pad + 'px', pad + 60 + 'px']}, {duration: 300, fill: 'forwards'});
  return new Promise(resolve => setTimeout(async () => {
    await window.__smooth.settle();
    const before = padding();
    area.style.transition = 'none';
    area.style.marginTop = parseFloat(getComputedStyle(area).marginTop) + 40 + 'px';
    await window.__smooth.settle();
    resolve(padding() - before);
  }, 150));
}"""

# The composer is as the page made it again.
DISARM_JS = """() => {
  const composer = document.querySelector('#input-container');
  const wrap = document.querySelector('#input-wrap');
  const area = document.querySelector('#input-area');
  for (const box of [composer, wrap]) {
    for (const animation of box.getAnimations()) animation.cancel();
  }
  for (const type of ['pointerdown', 'pointermove', 'touchmove']) {
    window.removeEventListener(type, window.testFollow, true);
  }
  for (const property of ['position', 'top', 'translate', 'transition']) {
    composer.style[property] = '';
  }
  area.style.marginTop = area.style.transition = '';
  const dot = document.querySelector('#test-dot');
  if (dot) dot.remove();
}"""

# The page keeps its composer in place across a width of 1000px by a
# class that its resize listener sets; laid out for the new width with
# the old class, the composer stands 200px higher.  No frame shows
# that: the listener runs before its frame is drawn.  Every frame keeps
# the page busy for 12 ms, so that the window's next size comes while
# a frame is under way and is laid out before the page hears of it.
UNHEARD_SIZE_JS = """() => {
  const style = document.createElement('style');
  style.textContent = `
    #input-container { transition: none !important; }
    /* The field moves 10px further than the bar pushes it at 900px. */
    @media (width < 900px) { #task-input { translate: 0 -10px; } }
    @media (max-width: 1000px) { body:not(.test-narrow) #input-container { translate: 0 -200px; } }
    @media (min-width: 1001px) { body.test-narrow #input-container { translate: 0 -200px; } }
  `;
  document.head.append(style);
  window.addEventListener('resize', () => {
    document.body.classList.toggle('test-narrow', innerWidth <= 1000);
  });
  (function dearFrame() {
    const end = performance.now() + 12;
    while (performance.now() < end) {}
    requestAnimationFrame(dearFrame);
  })();
}"""

# Two frames after the window's width went over 900px, Send stands
# 120px higher than the page has it; two frames after the width came
# back over it, Send is back.
SWITCH_PLANT_JS = """() => {
  const send = document.querySelector('#send-btn');
  let narrow = innerWidth < 900;
  let due = 0;
  (function watch() {
    if ((innerWidth < 900) !== narrow) {
      narrow = !narrow;
      due = 2;
    } else if (due && --due === 0) {
      send.style.translate = narrow ? '0 -120px' : '';
    }
    requestAnimationFrame(watch);
  })();
}"""

# The composer is displaced by another 40px in the frame in which the
# transition starts to slide it 200px up.
SLIDE_START_JUMP_CSS = (
    "#input-container { translate: 0 -200px !important; margin-bottom: 80px !important; }"
)

# The composer is displaced by another 40px in the frame in which an
# animation starts on it that fades it in and lets it rise 6px.
MASKED_JUMP_CSS = """
@keyframes test-settle { from { opacity: 0.4; transform: translateY(6px); } }
#input-container { animation: test-settle 300ms !important; margin-bottom: 120px !important; }
"""

# The composer is displaced by another 40px under a view transition:
# the screen shows the old picture of the page fading into the new one.
MORPH_JS = """async () => {
  const composer = document.querySelector('#input-container');
  await document.startViewTransition(() => {
    composer.style.setProperty('margin-bottom', '160px', 'important');
  }).finished;
}"""

# A sheet of the colour *colour*, as large as the window, lies over the
# page in a box that lets the pointer through: the box is the whole
# window, or what its style *frame* makes of it.  Two frames later the
# composer under the sheet is displaced to *margin* px, 40px on.
SHEET_JS = """([colour, margin, frame]) => {
  const box = document.querySelector('#test-sheet') || document.createElement('div');
  box.id = 'test-sheet';
  box.style.cssText = 'position: fixed; inset: 0; z-index: 100000; pointer-events: none;' + frame;
  const sheet = box.firstChild || document.createElement('div');
  sheet.style.cssText = 'position: absolute; left: 0; top: 0; width: 100vw; height: 100vh;'
    + ' background: ' + colour;
  box.append(sheet);
  document.body.append(box);
  const composer = document.querySelector('#input-container');
  requestAnimationFrame(() => requestAnimationFrame(() => {
    composer.style.setProperty('margin-bottom', margin + 'px', 'important');
  }));
}"""

# What makes a corner of 30px of the box around a sheet (SHEET_JS).
CORNER_CSS = "inset: 0 auto auto 0; width: 30px; height: 30px; overflow: hidden;"

# The transcript moves 300px under the reader.
SCROLL_AWAY_JS = "() => { document.querySelector('#output').scrollTop += 300; }"

# 300px of content come in above the reader and the scroll position
# makes up for them in the same frame, whether the browser's scroll
# anchoring or this script does it; returns the change of the position.
MAKE_UP_JS = """() => {
  const output = document.querySelector('#output');
  const box = output.getBoundingClientRect();
  const row = document.elementFromPoint(box.left + box.width / 2, box.top + box.height / 2);
  const top = row.getBoundingClientRect().top;
  const before = output.scrollTop;
  const spacer = document.createElement('div');
  spacer.style.height = '300px';
  output.insertBefore(spacer, output.firstChild);
  output.scrollTop += row.getBoundingClientRect().top - top;
  return output.scrollTop - before;
}"""


# The Chats list is rendered anew: every row is a new element, and the
# rows come back *down* pixels lower than they were.
RENDER_ANEW_JS = """(down) => {
  const list = document.querySelector('#history-list');
  list.replaceChildren(...[...list.children].map(row => row.cloneNode(true)));
  list.style.paddingTop = parseFloat(getComputedStyle(list).paddingTop) + down + 'px';
}"""


# A row and a transparent one under it come in at the end of the
# transcript, the first chat of the Chats list turns transparent, and
# the composer no longer eases what is set on it.
GHOST_ROWS_JS = """() => {
  const output = document.querySelector('#output');
  for (const [id, opacity] of [['test-shown', '1'], ['test-ghost', '0']]) {
    const row = document.createElement('div');
    row.id = id;
    row.textContent = id;
    row.style.opacity = opacity;
    output.append(row);
  }
  output.scrollTop = output.scrollHeight;
  document.querySelector('#history-list [data-chat-id]').style.opacity = '0';
  document.querySelector('#input-container').style.transition = 'none';
}"""

# The last row and the first chat that are drawn move 40px in one frame.
MOVE_DRAWN_ROWS_JS = """() => {
  document.querySelector('#test-shown').style.translate = '0 -40px';
  const chats = [...document.querySelectorAll('#history-list [data-chat-id]')];
  chats.find(row => !chats[0].contains(row)).style.translate = '0 40px';
}"""

# The transparent row is shown 20px above the place it was laid out at.
SHOW_GHOST_JS = """() => {
  const ghost = document.querySelector('#test-ghost');
  ghost.style.translate = '0 -20px';
  ghost.style.opacity = '1';
}"""

HIDE_COMPOSER_JS = "() => { document.querySelector('#input-container').style.opacity = '0'; }"

# The composer, transparent for a while, is shown 40px higher.
SHOW_COMPOSER_HIGHER_JS = """() => {
  const composer = document.querySelector('#input-container');
  composer.style.translate = '0 -40px';
  composer.style.opacity = '1';
}"""

# The composer is transparent for one frame and comes back another 40px higher.
BLINK_JS = """() => {
  const composer = document.querySelector('#input-container');
  composer.style.opacity = '0';
  requestAnimationFrame(() => requestAnimationFrame(() => {
    composer.style.translate = '0 -80px';
    composer.style.opacity = '1';
  }));
}"""


# The stage of the pops test, set before the measurement begins:
# `testBox(id, css)` draws a box of 200x80px over the page; a cover
# that lets the pointer through lies over a part of the page, and a
# sheet without colour over the place of the boxes; a seed of 40x30px
# lies lower down; a button shows a mark of 60x30px in itself when it
# is pressed; a second button is gone with its press, and a picture of
# it fades out where it stood; a text field has lines of 40px.
POPS_STAGE_JS = """() => {
  const over = 'position: fixed; z-index: 99999; left: 40px; ';
  window.testBox = (id, css) => {
    const box = document.createElement('div');
    box.id = id;
    box.style.cssText = over + 'top: 140px; width: 200px; height: 80px; background: teal;' + css;
    document.body.append(box);
    return box;
  };
  window.testBox('test-cover', 'left: 300px; z-index: 100000; background: gray;'
    + ' pointer-events: none;');
  window.testBox('test-glass', 'z-index: 100000; background: none;');
  window.testBox('test-seed', 'top: 420px; width: 40px; height: 30px;');
  const button = document.createElement('button');
  button.id = 'test-button';
  button.style.cssText = over + 'top: 240px; width: 120px; height: 40px; padding: 0;';
  const mark = document.createElement('span');
  mark.style.cssText = 'display: none; width: 60px; height: 30px; background: red;';
  button.append(mark);
  button.addEventListener('pointerdown', () => { mark.style.display = 'block'; });
  const round = button.cloneNode(false);
  round.id = 'test-round';
  round.style.cssText += 'top: 360px; left: 300px; background: teal;';
  round.addEventListener('pointerdown', () => {
    const picture = round.cloneNode(false);
    picture.id = 'test-picture';
    round.style.display = 'none';
    document.body.append(picture);
    picture.animate({opacity: [1, 0]}, {duration: 150}).finished.then(() => picture.remove());
  });
  const field = document.createElement('div');
  field.id = 'test-field';
  field.contentEditable = 'true';
  field.style.cssText = over + 'top: 300px; width: 200px; min-height: 40px;'
    + ' font: 30px/40px sans-serif;';
  document.body.append(button, round, field);
}"""

# What the pops test does to the page, phase by phase.
POP_STEPS = [
    (
        "drawn at once, rising 6px",
        "() => { window.testBox('test-pop', '').animate("
        "{translate: ['0 6px', '0 0']}, {duration: 300}); }",
    ),
    ("hidden at once", "() => { document.querySelector('#test-pop').style.display = 'none'; }"),
    ("shown at once", "() => { document.querySelector('#test-pop').style.display = ''; }"),
    (
        # As a block of a stream that is followed: a line taller, its foot where it was.
        "drawn anew in place, a line taller",
        "() => { const box = document.querySelector('#test-pop'); const next = box.cloneNode(true);"
        " next.style.top = '128px'; next.style.height = '92px'; box.replaceWith(next); }",
    ),
    ("taken out at once", "() => { document.querySelector('#test-pop').remove(); }"),
    (
        "a box where a seed was",
        "() => { document.querySelector('#test-seed').remove();"
        " window.testBox('test-grown', 'top: 420px;'); }",
    ),
    (
        "fades in",
        "() => { const box = window.testBox('test-fade', 'opacity: 0; transition: opacity 150ms;');"
        " const show = () => { box.style.opacity = '1'; };"
        " requestAnimationFrame(() => requestAnimationFrame(show)); }",
    ),
    (
        # As pages do: out of the document a frame after it was drawn half clear.
        "fades out and is taken out on the way",
        "() => { const box = document.querySelector('#test-fade');"
        " box.style.transition = 'opacity 400ms'; box.style.opacity = '0'; let seen = false;"
        " const watch = () => { if (seen) { box.remove(); return; }"
        " seen = getComputedStyle(box).opacity < 0.9; requestAnimationFrame(watch); };"
        " requestAnimationFrame(watch); }",
    ),
    (
        "fades in and out",
        "() => { const box = window.testBox('test-wink', 'opacity: 0;');"
        " box.animate({opacity: [0, 1, 0]}, {duration: 300}).finished.then(() => box.remove()); }",
    ),
    ("too small", "() => { window.testBox('test-small', 'width: 20px;'); }"),
    ("covered", "() => { window.testBox('test-under', 'left: 320px; width: 100px;'); }"),
    (
        "taken out at once where another fades in",
        "() => { document.querySelector('#test-grown').remove();"
        " window.testBox('test-next', 'top: 420px;')"
        ".animate({opacity: [0, 1]}, {duration: 150}).currentTime = 40; }",
    ),
    (
        # As a page that folds a panel while it is busy: the first frame that shows the
        # picture of what left is one into the picture's fade.
        "a picture on its way out where a box stood",
        "() => { const box = document.querySelector('#test-next');"
        " const picture = box.cloneNode(false); picture.id = 'test-leaving';"
        " box.replaceWith(picture);"
        " const fade = picture.animate({opacity: [1, 0]}, {duration: 150});"
        " fade.currentTime = 10; fade.finished.then(() => picture.remove()); }",
    ),
    (
        "another box fades in",
        "() => { window.testBox('test-late', 'left: 820px;')"
        ".animate({opacity: [0, 1]}, {duration: 150, fill: 'backwards'}); }",
    ),
    (
        # As a page that is behind folds a panel: by the clock of the animations the fade
        # of the picture began before the frame before this one, and it names no start
        # (it sets out from what the picture shows), on a holder that came with it.
        "a picture in a new holder, its fade under way by the clock",
        "() => { const box = document.querySelector('#test-late');"
        " const holder = document.createElement('div');"
        " const picture = box.cloneNode(false); picture.id = 'test-late-picture';"
        " holder.append(picture); box.replaceWith(holder);"
        " const fade = holder.animate({opacity: [0]}, {duration: 150, fill: 'both'});"
        " fade.currentTime = 60; fade.finished.then(() => holder.remove()); }",
    ),
    (
        # As a list built anew in a card that a swipe brings in: what slid into view is
        # known from the frame in which it shows, and its like stands where the slide
        # took it.  One holder is first in the page and one last, each with 60 dots
        # before its box: no rolling look passes both boxes in the three frames that
        # show them.  The page marks the holders in every frame, as one that slides a
        # box by its own script does.
        "drawn anew in holders that slide in",
        "() => { const holders = ['afterbegin', 'beforeend'].map((where, at) => {"
        " const holder = document.createElement('div'); holder.className = 'test-holder';"
        " holder.style.cssText = 'position: fixed; z-index: 99999; left: -220px;'"
        " + ' width: 200px; top: ' + (520 + 100 * at) + 'px;';"
        " for (let dots = 0; dots < 60; dots += 1) { const dot = document.createElement('i');"
        " dot.style.cssText = 'position: absolute; width: 1px; height: 1px;'; holder.append(dot); }"
        " const box = document.createElement('div'); box.id = 'test-ride-' + at;"
        " box.style.cssText = 'height: 80px; background: teal;'; holder.append(box);"
        " document.body.insertAdjacentElement(where, holder);"
        " holder.animate({transform: ['none', 'translateX(420px)']},"
        " {duration: 200, fill: 'forwards'}); return holder; });"
        " let frames = 0; const anew = () => { frames += 1;"
        " for (const holder of holders) holder.dataset.frame = frames;"
        " if (frames < 4) { requestAnimationFrame(anew); return; }"
        " for (const holder of holders) {"
        " holder.lastChild.replaceWith(holder.lastChild.cloneNode(true)); } };"
        " requestAnimationFrame(anew); }",
    ),
    (
        "drawn anew, taller, in a holder that slides",
        "() => { const holder = document.querySelector('.test-holder');"
        " holder.animate({transform: ['translateX(420px)', 'translate(420px, 40px)']},"
        " {duration: 200, fill: 'forwards'});"
        " let frames = 0; const anew = () => { frames += 1;"
        " if (frames < 4) { requestAnimationFrame(anew); return; }"
        " const next = holder.lastChild.cloneNode(true); next.style.height = '140px';"
        " holder.lastChild.replaceWith(next); };"
        " requestAnimationFrame(anew); }",
    ),
    (
        # As a page that tidies up behind a fade: the holder that faded out is taken
        # out, and in the same step a part out of the holder.
        "fades in and out and is taken out, a part out of it",
        "() => { const holder = window.testBox('test-holds', 'top: 760px; opacity: 0;');"
        " holder.append(window.testBox('test-part', 'position: static; background: red;'));"
        " holder.animate({opacity: [0, 1, 0]}, {duration: 300}).finished.then(() => {"
        " holder.remove(); holder.firstChild.remove(); }); }",
    ),
    (
        "a holder fades in",
        "() => { const holder = window.testBox('test-held', 'top: 760px;');"
        " holder.append(window.testBox('test-part', 'position: static; background: red;'));"
        " holder.animate({opacity: [0, 1]}, {duration: 150, fill: 'backwards'}); }",
    ),
    (
        "taken out at once, a part out of it",
        "() => { const holder = document.querySelector('#test-held');"
        " holder.remove(); holder.firstChild.remove(); }",
    ),
    (
        "three lines fade in",
        "() => { [['test-line', 140, 30], ['test-tall', 240, 60], ['test-veiled', 340, 30]]"
        ".forEach(([id, top, height]) => window.testBox("
        "id, 'left: 560px; top: ' + top + 'px; height: ' + height + 'px;')"
        ".animate({opacity: [0, 1]}, {duration: 150, fill: 'backwards'})); }",
    ),
    (
        # As a row of a list that becomes its heading: drawn anew where it stood, a few
        # pixels lower than the least that counts as a pop.
        "drawn anew in place, too low to count",
        "() => { window.testLower = id => { const box = document.querySelector(id);"
        " const next = box.cloneNode(true); next.id = 'test-low'; next.style.height = '20px';"
        " box.replaceWith(next); return next; }; window.testLower('#test-line'); }",
    ),
    (
        # 20px over the lower line and 20px under it: 40px of the row are gone.
        "taken out at once where a far lower line came",
        "() => { window.testLower('#test-tall').style.top = '260px'; }",
    ),
    (
        "taken out at once where a lower line fades in",
        "() => { window.testLower('#test-veiled')"
        ".animate({opacity: [0, 1]}, {duration: 150}).currentTime = 40; }",
    ),
    (
        # The holder goes 40px to the right in one frame, and in that frame its box is
        # drawn anew 40px wider on either side: no box that slid.
        "drawn anew, wider on both sides, in a holder that steps",
        "() => { const holder = document.querySelectorAll('.test-holder')[1];"
        " const step = holder.animate({transform: ['translateX(420px)', 'translateX(460px)']},"
        " {duration: 100, easing: 'steps(1, end)', fill: 'forwards'});"
        " const anew = () => { if (step.playState !== 'finished') {"
        " requestAnimationFrame(anew); return; }"
        " const next = holder.lastChild.cloneNode(true); next.id = 'test-wide';"
        " next.style.cssText += 'position: relative; left: -80px; width: 280px;';"
        " holder.lastChild.replaceWith(next); };"
        " requestAnimationFrame(anew); }",
    ),
    (
        "a box fades in",
        "() => { window.testBox('test-swap', 'left: 560px; top: 440px;')"
        ".animate({opacity: [0, 1]}, {duration: 150, fill: 'backwards'}); }",
    ),
    (
        # What comes there will fade out one day and is nearly clear now.
        "taken out at once where another fades in, to fade out later",
        "() => { const box = document.querySelector('#test-swap');"
        " const next = box.cloneNode(false); next.id = 'test-swapped'; box.replaceWith(next);"
        " next.animate({opacity: [0, 1, 0]}, {duration: 10000}).currentTime = 100; }",
    ),
    (
        # As a chat that is opened from a card lying over the one on screen: the page
        # takes the rows out under the card, and the first frame without them shows the
        # card on its way off.  The card bares the place; it never showed the rows.
        "hidden under a cover that steps aside in that frame",
        "() => { document.querySelector('#test-under').style.display = 'none';"
        " document.querySelector('#test-cover').style.left = '460px'; }",
    ),
    (
        # The cover is back over the first box frames before the second is hidden: where
        # it lay over the second is as old.
        "hidden some frames after its cover stepped aside",
        "() => { const box = window.testBox('test-bared', 'left: 480px; width: 100px;');"
        " let frames = 0; const next = () => { frames += 1;"
        " if (frames === 2) document.querySelector('#test-cover').style.left = '300px';"
        " if (frames === 6) { box.style.display = 'none'; return; }"
        " requestAnimationFrame(next); };"
        " requestAnimationFrame(next); }",
    ),
]

# The mark of the button is hidden again, by the page this time.
HIDE_MARK_JS = "() => { document.querySelector('#test-button span').style.display = 'none'; }"

# A text field whose every key keeps the page busy for 40ms; with its
# first key a box of 200x80px fades in over it, in the 120ms in which
# the page's own elements come.
SLOW_FIELD_JS = """() => {
  const field = document.createElement('div');
  field.id = 'test-slow';
  field.contentEditable = 'true';
  field.style.cssText = 'position: fixed; z-index: 99999; left: 40px; top: 300px;'
    + ' width: 400px; height: 40px; font: 16px/40px sans-serif;';
  field.addEventListener('input', () => {
    if (!document.querySelector('#test-slow-fade')) {
      window.testBox('test-slow-fade', '').animate({opacity: [0, 1]}, {duration: 120});
    }
    const until = performance.now() + 40;
    while (performance.now() < until);
  });
  document.body.append(field);
}"""

# A page that has work queued: a press on its button queues sixty
# tasks of 8ms each at once, fades one box out in the 100ms in which
# the page's own elements leave (and hides it then), and takes a second
# box away for the six frames that follow.
BUSY_PAGE_JS = """() => {
  const button = window.testBox('test-busy', 'top: 300px; height: 40px;');
  const fades = window.testBox('test-busy-fade', '');
  const blinks = window.testBox('test-busy-blink', 'left: 300px; top: 260px;');
  const burn = () => {
    const until = performance.now() + 8;
    while (performance.now() < until);
  };
  button.addEventListener('pointerdown', () => {
    for (let task = 0; task < 60; task++) setTimeout(burn, 0);
    fades.animate({opacity: [1, 0]}, {duration: 100, fill: 'forwards'}).finished.then(() => {
      fades.style.display = 'none';
    });
    blinks.style.display = 'none';
    let frames = 0;
    const back = () => {
      if (++frames < 6) requestAnimationFrame(back);
      else blinks.style.display = '';
    };
    requestAnimationFrame(back);
  });
}"""


# The code of a block as an inline box until it has its colours: each
# line is as tall as the block's own, larger font makes it, and gets
# shorter when the highlight sheet makes the code a block.
INLINE_CODE_CSS = ".md-body pre code:not(.hljs) { display: inline; }"
# The composer that a phone's button brought stands where it stays:
# nothing of it is animated (main.js moveRow, main.css #input-wrap).
COMPOSER_AT_REST_JS = """() => ['input-area', 'top-strip', 'input-wrap', 'input-drawer-btn']
  .every(id => !document.getElementById(id).getAnimations().length)"""

# From the first byte of the page on.  The page is kept busy for 300ms,
# as a loaded machine keeps it: at the message of the daemon that is
# named, before the page handles it, or so many milliseconds after
# that message.  `__chats` notes, for each first page of the Chats list
# that the daemon sends, whether the daemon had called the page booted
# before the page got it.
BUSY_AT_THE_START_JS = """(([type, after]) => {
  const burn = () => {
    const until = performance.now() + 300;
    while (performance.now() < until);
  };
  let burnt = false;
  window.__chats = [];
  window.addEventListener('message', event => {
    const told = event.data && event.data.type;
    if (told === 'history') window.__chats.push(window.__daemon.booted);
    if (burnt || told !== type) return;
    burnt = true;
    if (after) setTimeout(burn, after);
    else burn();
  });
})(%s);"""
# How often the page asked for the first page of its Chats list, and
# `__chats`.
CHATS_ASKED_AND_HAD_JS = """() => [
  window.__daemon.posted.filter(command => command.type === 'getHistory').length,
  window.__chats,
]"""


def _harness(name: str) -> ModuleType:
    """Import module *name* of ``scripts/ui_smoothness`` the way ``measure.py`` finds it."""
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    return importlib.import_module(f"ui_smoothness.{name}")


@pytest.fixture(scope="module")
def sync_playwright() -> Any:
    """Playwright's ``sync_playwright``, or a skip where it or its Chromium is not installed."""
    sync_api = pytest.importorskip("playwright.sync_api")
    with sync_api.sync_playwright() as playwright:
        try:
            playwright.chromium.launch().close()
        except Exception as error:
            if "Executable doesn't exist" in str(error):
                pytest.skip("Playwright's Chromium is not installed")
            raise
    return sync_api.sync_playwright


def test_command_line_measures_a_scenario_on_the_real_page(
    sync_playwright: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``measure.py`` writes and prints the metrics; ``--show`` and ``--compare`` read them."""
    measure = _harness("measure")
    out = tmp_path / "result.json"

    measure.main([
        "--tree", str(REPO), "--out", str(out),
        "--scenario", "S9", "--profile", "desktop", "--repeat", "1", "--slowdown", "2",
    ])

    printed = capsys.readouterr().out
    written = json.loads(out.read_text())
    assert written["harness"] == measure.harness_version()
    assert written["slowdown"] == 2
    (result,) = written["results"]
    assert "error" not in result, result
    assert (result["scenario"], result["profile"]) == ("S9", "desktop")
    assert result["runs"][0]["page_errors"] == []
    numbers = result["median"]
    # Windows has no load average: the report omits it rather than claiming zero load.
    assert ("load_pct" in numbers) == hasattr(os, "getloadavg")
    # Frames were sampled for the seconds the typing takes, at the display's pace.
    assert numbers["frames"] > 60
    assert 10 < numbers["frame_p50"] < 40
    assert numbers["frame_max"] >= numbers["frame_p99"] >= numbers["frame_p95"]
    # The page worked: the composer was laid out again as it grew.
    assert numbers["layouts"] > 0 and numbers["style_recalcs"] > 0
    # The composer moved, and the scenario had said it would: no jump of it.
    composer = result["worst"]["anchors"]["composer"]
    assert composer["allowed"] > 0
    assert "S9 type 400 characters, clear" in printed
    assert "worst jumps" in printed
    # The pops have their column, and the report says what a pop is.
    assert " pops " in printed.splitlines()[0]
    assert f"a pop is {_harness('report').POPS_RULE}." in printed
    # Neither the page nor the probes in it threw an error.
    assert "PAGE ERRORS" not in printed

    measure.main(["--show", str(out)])

    assert capsys.readouterr().out == printed

    measure.main(["--compare", str(out), str(out)])

    delta = capsys.readouterr().out
    assert "S9 type 400 characters, clear" in delta
    # A result compared with itself has no change beyond its noise.
    assert delta.startswith("change from ")
    assert "*" not in delta.split("\n", 1)[1]

    other = tmp_path / "other.json"
    other.write_text(json.dumps(written | {"harness": "another"}))
    measure.main(["--compare", str(out), str(other)])

    assert capsys.readouterr().out.startswith(
        f"NOT COMPARABLE: measured with different versions of the harness ({written['harness']}"
        " before, another after)"
    )

    other.write_text(json.dumps(written | {"slowdown": 1}))
    measure.main(["--compare", str(out), str(other)])

    assert capsys.readouterr().out.startswith(
        "NOT COMPARABLE: measured on processors slowed 2 times (before) and 1 times (after)"
    )

    # A run in which the page threw an error is named under the tables: its numbers
    # are those of a page, or of probes, that did not work.
    result["runs"][0]["page_errors"] = ["TypeError: boom"]
    other.write_text(json.dumps(written))
    measure.main(["--show", str(other)])

    broken = "PAGE ERRORS S9 desktop: 1 in its repetitions, the first: TypeError: boom"
    assert broken in capsys.readouterr().out

    measure.main(["--compare", str(out), str(other)])

    assert broken.replace("ERRORS", "ERRORS after") in capsys.readouterr().out


def test_the_window_over_the_layouts_width_and_the_panels_of_the_chat_are_measured(
    sync_playwright: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """S7 takes the window over the width where the layout changes; S11 opens the chat's panels."""
    measure = _harness("measure")
    out = tmp_path / "result.json"

    measure.main([
        "--tree", str(REPO), "--out", str(out),
        "--scenario", "S7", "--scenario", "S11", "--profile", "desktop", "--repeat", "1",
    ])

    capsys.readouterr()
    panes, panels = json.loads(out.read_text())["results"]
    assert (panes["scenario"], panels["scenario"]) == ("S7", "S11")
    for result in (panes, panels):
        assert "error" not in result, result
        assert result["runs"][0]["page_errors"] == []
    # The step of the window's edge over that width put the chat where
    # the other layout has it, and the scenario had said it would: no
    # jump of anything.
    assert panes["median"]["jumps"] == 0, panes["worst"]["jumps"]
    # Every panel opened and closed, and the chat made way for it in
    # steps the harness saw.
    assert panels["worst"]["anchors"]["chat_column"]["animated"] > 0


@pytest.mark.parametrize("profile", ["desktop", "phone"])
def test_a_long_code_block_that_gets_its_colours_under_the_reader_is_measured(
    sync_playwright: Any, profile: str
) -> None:
    """S12 finds the page's block at rest, and one whose lines get shorter with the colours not."""
    session = _harness("session")
    scenarios = _harness("scenarios")
    report = _harness("report")
    (scenario,) = (entry for entry in scenarios.SCENARIOS if entry.name == "S12")
    runs = []
    server, url = session.serve_page(REPO)
    try:
        with sync_playwright() as playwright:
            for sheet in ("", INLINE_CODE_CSS):
                page = session.Session(playwright, url, profile, storage=scenario.storage)
                try:
                    if sheet:
                        page.page.add_style_tag(content=sheet)
                    scenario.run(page)
                    runs.append(report.summarize(*page.end(scenario.round_trip)))
                    assert page.errors == []
                finally:
                    page.close()
    finally:
        server.shutdown()

    own, inline = runs
    # The page's block got its colours under the reader, who was 60px above the end: the
    # line under their eye was drawn anew, in tokens, where it was, and nothing moved or
    # was there at once.
    assert (own["jumps"], own["pops"]) == ([], [])
    kept = [line["from"]["top"] == line["to"]["top"] for line in own["lines"]]
    assert kept and all(kept), own["lines"]
    # The lines of the block that was inline until then got shorter in that frame: what
    # the reader looked at went up by more than 50px.
    moved = [jump["px"] for jump in inline["jumps"] if jump["phase"] == "read the code"]
    assert moved and max(moved) > 50, inline["jumps"]


def test_only_the_layouts_switch_is_the_move_of_a_window_dragged_over_its_width(
    sync_playwright: Any,
) -> None:
    """The frame in which the window goes over the layout's width may move the panels; no other."""
    session = _harness("session")
    scenarios = _harness("scenarios")
    report = _harness("report")
    server, url = session.serve_page(REPO)
    try:
        with sync_playwright() as playwright:
            page = session.Session(playwright, url, "desktop")
            try:
                scenarios.open_chat(page, scenarios.CHAT_A)
                page.page.evaluate(SWITCH_PLANT_JS)
                page.page.evaluate(UNHEARD_SIZE_JS)
                page.begin()
                for target in (880, 1440):
                    scenarios.resize_window(page, target)
                run = report.summarize(*page.end(True))
            finally:
                page.close()
    finally:
        server.shutdown()

    assert page.errors == []
    # The chat went across the page by hundreds of pixels when the layout changed, there
    # and back: the window's move.
    assert run["anchors"]["chat_column"]["allowed"] >= 2
    # Only 44px of the field's 54px step belongs to the switcher. The extra 10px must
    # register on both crossings, as must Send's 120px two frames after each crossing.
    # And nothing else: the composer as it was laid out
    # for a width that the page had not heard of yet was in no frame.
    jumps = sorted(run["jumps"], key=lambda jump: jump["t"])
    moves = [(jump["anchor"], round(jump["dt"])) for jump in jumps]
    assert moves == [("task_input", -54), ("send", -120), ("task_input", 54), ("send", 120)]
    assert run["residue"] == []


def test_what_is_there_or_gone_at_once_is_a_pop_and_what_fades_is_not(
    sync_playwright: Any,
) -> None:
    """A box drawn or taken away in one frame pops; one that fades, or is the user's input, not."""
    session = _harness("session")
    report = _harness("report")
    server, url = session.serve_page(REPO)
    try:
        with sync_playwright() as playwright:
            page = session.Session(playwright, url, "desktop")
            try:
                page.page.evaluate(POPS_STAGE_JS)
                page.wait(300)
                page.begin()
                for phase, script in POP_STEPS:
                    page.phase(phase)
                    page.page.evaluate(script)
                    page.wait(400)
                page.phase("shown in the pressed control")
                page.press("#test-button")
                page.wait(600)
                mark = page.box("#test-button span")
                page.phase("a picture where the pressed control stood")
                page.press("#test-round")
                page.wait(400)
                page.phase("hidden in the control by the page")
                page.page.evaluate(HIDE_MARK_JS)
                page.wait(300)
                page.phase("typed")
                page.press("#test-field")
                page.key("Enter")
                page.wait(300)
                line = page.box("#test-field > div")
                raw, work, residue = page.end(False)
                run = report.summarize(raw, work, residue)
            finally:
                page.close()
    finally:
        server.shutdown()

    assert page.errors == []
    # The press showed the mark and the key made a line: each large enough to pop.
    assert mark[2:] == (60, 30) and line[2:] == (200, 40)
    pops = [(pop["phase"], pop["kind"], pop["element"], pop["w"], pop["h"]) for pop in raw["pops"]]
    assert pops == [
        ("drawn at once, rising 6px", "appeared", "#test-pop", 200, 80),
        ("hidden at once", "left", "#test-pop", 200, 80),
        ("shown at once", "appeared", "#test-pop", 200, 80),
        ("taken out at once", "left", "#test-pop", 200, 92),
        ("a box where a seed was", "appeared", "#test-grown", 200, 80),
        ("taken out at once where another fades in", "left", "#test-grown", 200, 80),
        ("drawn anew, taller, in a holder that slides", "appeared", "#test-ride-0", 200, 140),
        ("taken out at once, a part out of it", "left", "#test-held", 200, 80),
        ("taken out at once where a far lower line came", "left", "#test-tall", 200, 60),
        ("taken out at once where a lower line fades in", "left", "#test-veiled", 200, 30),
        (
            "drawn anew, wider on both sides, in a holder that steps",
            "appeared",
            "#test-wide",
            280,
            80,
        ),
        (
            "taken out at once where another fades in, to fade out later",
            "left",
            "#test-swap",
            200,
            80,
        ),
        ("hidden some frames after its cover stepped aside", "left", "#test-bared", 100, 80),
        ("hidden in the control by the page", "left", "#test-button > span", 60, 30),
    ]
    # The first came with an animation that lifts it 6px: that did not bring it in.  The
    # sheet over the boxes has no colour and hides none of this.  No other pop, of any
    # size: not the box that faded, nor the small one, the covered one, the one drawn
    # anew in place, the seed under the box that took its place, the mark under the
    # pointer, the picture of the control that its press took away or the typed line;
    # nor the box whose picture was already fading in the first frame that showed it,
    # nor the boxes drawn anew as they were in the holders that slid in (the taller
    # one that followed is a pop), nor the part taken out of a holder that had faded
    # out and left with it (out of a holder that left at once, the two are one pop),
    # nor the line drawn anew 10px lower (40px lower, or under a fade, it is one),
    # nor the box hidden under a cover that the same frame shows elsewhere (one
    # that the cover had bared frames before is a pop).
    # The report counts them all and lists the largest five.
    assert run["numbers"]["pops"] == 14
    assert sorted(pop["w"] * pop["h"] for pop in run["pops"]) == [16000] * 2 + [18400, 22400, 28000]
    assert run["numbers"]["jumps"] == 0, run["jumps"]


def test_a_text_is_typed_a_key_per_frame_so_what_fades_in_meanwhile_is_seen_to_fade(
    sync_playwright: Any,
) -> None:
    """``Session.type`` waits for each key's frame: a box that fades in under the keys is no pop.

    Keys that come faster than a busy page draws (its processor is
    slowed six times here) are served before the task that samples a
    frame, which then finds the box drawn in full.
    """
    session = _harness("session")
    text = "a text of some thirty slow keys"
    server, url = session.serve_page(REPO)
    try:
        with sync_playwright() as playwright:
            page = session.Session(playwright, url, "desktop", slowdown=6)
            try:
                page.page.evaluate(POPS_STAGE_JS)
                page.page.evaluate(SLOW_FIELD_JS)
                page.wait(300)
                page.begin()
                page.phase("typed into a slow field")
                page.press("#test-slow")
                page.type(text)
                page.wait(400)
                typed = page.page.inner_text("#test-slow")
                box = page.box("#test-slow-fade")
                raw, _, _ = page.end(False)
            finally:
                page.close()
    finally:
        server.shutdown()

    assert page.errors == []
    assert typed == text and box[2:] == (200, 80)
    assert raw["pops"] == []


def test_a_frame_is_sampled_ahead_of_the_work_that_the_page_has_queued(
    sync_playwright: Any,
) -> None:
    """On a page with a backlog of tasks a fade is seen, and a box gone for six frames is two pops.

    A sample that waited its turn behind the backlog ran when the fade
    was over and the second box was back: it took the fade for a pop
    and never saw the box gone.
    """
    session = _harness("session")
    server, url = session.serve_page(REPO)
    try:
        with sync_playwright() as playwright:
            page = session.Session(playwright, url, "desktop")
            try:
                page.page.evaluate(POPS_STAGE_JS)
                page.page.evaluate(BUSY_PAGE_JS)
                page.wait(300)
                page.begin()
                page.phase("a press on a page with work queued")
                page.press("#test-busy")
                page.wait(900)
                raw, _, _ = page.end(False)
            finally:
                page.close()
    finally:
        server.shutdown()

    assert page.errors == []
    assert [(pop["kind"], pop["element"]) for pop in raw["pops"]] == [
        ("left", "#test-busy-blink"),
        ("appeared", "#test-busy-blink"),
    ]


@pytest.mark.parametrize(
    "busy",
    [["history", 0], ["daemonStatus", 350]],
    ids=["over its first chats", "while its first chats are sent"],
)
def test_a_page_that_is_busy_at_its_start_is_booted_when_it_has_the_chats_it_asked_for(
    sync_playwright: Any, busy: list[Any]
) -> None:
    """The daemon calls the page booted when the page has had the chats it asked for again.

    With the first page of its Chats list the page asks for it once
    more (main.js, flushHistoryRefresh).  A page that was busy over
    that first page, or from before the daemon sent it (400ms after
    ``daemonStatus``) until after the time the daemon gave the page to
    have it, was booted with the second answer on its way: the answer
    came in the midst of what a test did next and drew the chats over
    the list that the test had given the page.

    Not covered: ``answers !== answersAtTurn`` with no command
    unanswered (daemon.js, ``onTurn``).  It takes a browser that runs a
    timer which came due after ``TURN`` was posted before it delivers
    ``TURN``; Chromium delivers the message that waits first.
    """
    session = _harness("session")
    server, url = session.serve_page(REPO)
    try:
        with sync_playwright() as playwright:
            page = session.Session(playwright, url, "desktop")
            try:
                page.context.add_init_script(BUSY_AT_THE_START_JS % json.dumps(busy))
                page.page.reload(wait_until="load")
                page.page.wait_for_function("() => window.__daemon && window.__daemon.booted")
                # An answer that was on its way then has come by now.
                page.wait(400)
                asked, had = page.page.evaluate(CHATS_ASKED_AND_HAD_JS)
            finally:
                page.close()
    finally:
        server.shutdown()

    assert page.errors == []
    assert asked == 2 and had == [False, False], (asked, had)


class _DocumentInTwoParts(http.server.BaseHTTPRequestHandler):
    """Serves a document whose body comes at once and whose first content 400ms later."""

    def do_GET(self) -> None:
        """Send the head and the open body, wait, then send a box of text."""
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(
            b"<!doctype html><html><head><style>body { background: #123; }</style></head><body>"
        )
        self.wfile.flush()
        time.sleep(0.4)
        self.wfile.write(
            b'<div id="test-first" style="width: 400px; height: 300px; background: teal;">'
            b"The first content of the page</div></body></html>"
        )

    def log_message(self, format: str, *args: Any) -> None:
        """Keep the test's output free of the server's request lines."""


def test_the_first_picture_of_a_page_that_loads_slowly_is_no_pop(sync_playwright: Any) -> None:
    """Until the browser has drawn content of the page, a frame has nothing before it to pop from.

    Frames are drawn while the document is still being read (the chat
    page's body without its loading cover, on a slowed processor): the
    content that then comes is the first the page shows.  A box that
    comes at once after it is a pop as ever.
    """
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _DocumentInTwoParts)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            try:
                page = browser.new_page()
                page.add_init_script("window.__smoothFromLoad = true;")
                page.add_init_script(path=str(SCRIPTS / "ui_smoothness" / "probes.js"))
                page.goto(f"http://127.0.0.1:{server.server_address[1]}/")
                page.wait_for_timeout(300)
                page.evaluate(
                    "() => { const box = document.createElement('div'); box.id = 'test-late';"
                    " box.style.cssText = 'width: 300px; height: 200px; background: red;';"
                    " document.body.append(box); }"
                )
                page.wait_for_timeout(300)
                raw = page.evaluate("() => window.__smooth.stop()")
            finally:
                browser.close()
    finally:
        server.shutdown()

    # Frames were sampled before the content came, and it is no pop.
    assert len(raw["intervals"]) > 30
    assert [(pop["kind"], pop["element"]) for pop in raw["pops"]] == [("appeared", "#test-late")]


def test_a_slow_phone_page_hears_of_its_projects_once_the_daemon_is_there_and_lists_its_chats(
    sync_playwright: Any,
) -> None:
    """The fake daemon answers no command before it has announced itself, as the real one.

    A slowed page posts ``ready`` long after its first commands.  Its
    projects, answered by then, reached an app that was still covered;
    the phone page, which asks for its chats when it hears of its
    projects with its list laid out, then never listed them.
    """
    session = _harness("session")
    server, url = session.serve_page(REPO)
    try:
        with sync_playwright() as playwright:
            page = session.Session(playwright, url, "phone", slowdown=6)
            try:
                page.page.wait_for_selector(
                    "#history-list .history-chat-group", state="attached", timeout=15000
                )
            finally:
                page.close()
    finally:
        server.shutdown()

    assert page.errors == []


@pytest.mark.parametrize("profile", ["desktop", "phone"])
def test_injected_jump_is_a_shift_and_a_jump_and_the_idle_page_has_none(
    sync_playwright: Any, profile: str
) -> None:
    """A displaced composer is reported as a layout shift and a jump; an idle page as neither."""
    session = _harness("session")
    report = _harness("report")
    server, url = session.serve_page(REPO)
    try:
        with sync_playwright() as playwright:
            page = session.Session(playwright, url, profile)
            try:
                # A phone starts without the composer that this test displaces
                # (main.js collapseMobileInputDrawer): its button brings it.
                if page.page.evaluate(_harness("scenarios").FOLDED_JS):
                    page.press("#input-drawer-btn")
                    page.page.wait_for_function(COMPOSER_AT_REST_JS)
                page.begin()
                page.phase("idle")
                page.wait(1000)
                clean = report.summarize(*page.end(False))

                page.page.evaluate(ARM_PRESS_JS)
                page.wait(300)
                page.begin()
                page.phase("animation first seen under way")
                page.press("#output")
                page.wait(900)
                under_way = report.summarize(*page.end(False))

                page.begin()
                page.phase("animation set ahead")
                page.page.evaluate(SET_AHEAD_JS)
                page.wait(900)
                ahead = report.summarize(*page.end(False))
                page.page.evaluate(DISARM_JS)
                page.wait(300)

                page.begin()
                page.phase("animation cut short")
                page.page.evaluate(CUT_SHORT_JS)
                page.wait(900)
                cut = report.summarize(*page.end(False))
                page.page.evaluate(DISARM_JS)
                page.wait(300)

                page.page.evaluate(ARM_BYSTANDER_JS)
                page.wait(300)
                page.begin()
                page.phase("animation that cannot move it")
                page.press("#output")
                page.wait(900)
                bystander = report.summarize(*page.end(False))
                page.page.evaluate(DISARM_JS)
                page.wait(300)

                page.page.evaluate(FOLLOW_JS)
                # A blank spot of the page: nothing there that a mouse would drag off.
                left, top, _, height = page.box("#output")
                x, y = left + 4, top + height / 2 + 60
                page.begin()
                page.phase("dragged with the pointer", moves="pointer")
                page.drag(x, y, x, y - 120, 400, then="released")
                page.wait(300)
                dragged = report.summarize(*page.end(False))
                page.page.evaluate(DISARM_JS)
                page.wait(300)

                page.begin()
                page.phase("animation deep in the composer")
                grown = page.page.evaluate(DEEP_GROWTH_JS)
                page.wait(450)
                deep = report.summarize(*page.end(False))
                page.page.evaluate(DISARM_JS)
                page.wait(300)

                top = page.box("#input-container")[1]
                page.begin()
                page.phase("injected jump")
                page.page.add_style_tag(content=JUMP_CSS)
                page.wait(500)
                jumped = report.summarize(*page.end(False))
                moved = page.box("#input-container")[1] - top

                page.begin()
                page.phase("slide")
                page.page.add_style_tag(content=SLIDE_CSS)
                page.wait(600)
                slid = report.summarize(*page.end(False))

                page.begin()
                page.phase("slide seen through a late frame")
                page.page.evaluate(LATE_SLIDE_JS)
                page.wait(700)
                late = report.summarize(*page.end(False))

                page.begin()
                page.phase("layout animation seen through a late frame")
                page.page.evaluate(LATE_LAYOUT_JS)
                page.wait(700)
                laid_out = report.summarize(*page.end(False))

                page.begin()
                page.phase("jump as a slide starts")
                page.page.add_style_tag(content=SLIDE_START_JUMP_CSS)
                page.wait(600)
                started = report.summarize(*page.end(False))

                page.begin()
                page.phase("jump under an animation")
                page.page.add_style_tag(content=MASKED_JUMP_CSS)
                page.wait(600)
                masked = report.summarize(*page.end(False))

                page.begin()
                page.phase("morph")
                page.page.evaluate(MORPH_JS)
                page.wait(300)
                morphed = report.summarize(*page.end(False))

                page.begin()
                page.phase("animation over within a late frame")
                page.page.evaluate(LATE_END_JS)
                page.wait(700)
                ended = report.summarize(*page.end(False))

                page.begin()
                page.phase("jump under a sheet without colour")
                page.page.evaluate(SHEET_JS, ["transparent", 200, ""])
                page.wait(400)
                glazed = report.summarize(*page.end(False))

                page.begin()
                page.phase("jump under a cover")
                page.page.evaluate(SHEET_JS, ["gray", 240, ""])
                page.wait(400)
                covered = report.summarize(*page.end(False))

                page.begin()
                page.phase("jump under a cover that is half clear")
                page.page.evaluate(SHEET_JS, ["gray", 280, "opacity: 0.5;"])
                page.wait(400)
                veiled = report.summarize(*page.end(False))

                page.begin()
                page.phase("jump under the corner of a cover")
                page.page.evaluate(SHEET_JS, ["gray", 320, CORNER_CSS])
                page.wait(400)
                cornered = report.summarize(*page.end(False))
            finally:
                page.close()
    finally:
        server.shutdown()

    assert page.errors == []
    assert clean["numbers"]["frames"] > 30
    for metric in ("cls", "shifts", "jump_frames", "jumps", "jump_max_px"):
        assert clean["numbers"][metric] == 0, (metric, clean["shifts"], clean["jumps"])

    # Frames that were drawn before the harness could sample one showed the animation on
    # its way: however far it had gone when it was first seen, it had gone there in steps.
    assert under_way["numbers"]["jumps"] == 0, under_way["jumps"]
    assert 1 <= under_way["anchors"]["composer"]["animated"] < 10
    # No frame showed the animation that was set ahead on its way: its first step is a jump.
    (jump,) = [jump for jump in ahead["jumps"] if jump["anchor"] == "composer"]
    assert jump["animation"] and jump["px"] > 100
    # The page took the animation off after a third of its way and set the composer to
    # its end: the rest of the way in one frame is the page's doing, not the animation's.
    (jump,) = [jump for jump in cut["jumps"] if jump["anchor"] == "composer"]
    assert jump["dt"] == pytest.approx(-80, abs=15)
    assert cut["anchors"]["composer"]["animated"] >= 5
    # 40px in the frame in which a box beside the composer sets out across the page: that
    # box is out of the flow and moves nothing but itself, however far it went.
    (jump,) = [jump for jump in bystander["jumps"] if jump["anchor"] == "composer"]
    assert jump["dt"] == pytest.approx(-40, abs=1) and not jump["animation"]
    # The composer went up the page with the pointer that was held down: the user's own
    # move.  The 40px across the page, where the pointer never went, and the 100px more
    # than the pointer's way are not.
    assert dragged["anchors"]["composer"]["allowed"] >= 5
    across, beyond = sorted(
        (jump for jump in dragged["jumps"] if jump["anchor"] == "composer"),
        key=lambda jump: jump["t"],
    )
    assert across["dl"] == pytest.approx(40, abs=1)
    assert beyond["dl"] == 0 and beyond["dt"] == pytest.approx(-100, abs=30)
    # The transcript's lower edge rose with the composer, which an animation two boxes
    # down in it made higher: no jump, but for the 40px that a margin added at once, on
    # top of what the animation added in that frame.
    assert deep["anchors"]["chat_column"]["animated"] >= 5
    (jump,) = [jump for jump in deep["jumps"] if jump["anchor"] == "chat_column"]
    assert jump["db"] == pytest.approx(-40 - grown, abs=1)

    # The injection did displace the composer; the harness must report that move.
    assert abs(moved) > 20
    numbers = jumped["numbers"]
    assert numbers["shifts"] >= 1 and numbers["cls"] > 0
    assert numbers["jump_frames"] >= 1
    assert numbers["jump_max_px"] == pytest.approx(abs(moved), abs=1)
    (jump,) = [jump for jump in jumped["jumps"] if jump["anchor"] == "composer"]
    assert jump["element"] == "#input-container"
    assert jump["phase"] == "injected jump" and not jump["animation"]
    assert jump["dt"] == pytest.approx(moved, abs=1)
    assert jumped["phases"] == {"injected jump": numbers["jump_frames"]}
    assert all(shift["phase"] == "injected jump" for shift in jumped["shifts"])
    displaced = [
        source["to"][1] - source["from"][1]
        for shift in jumped["shifts"]
        for source in shift["sources"]
    ]
    assert any(delta == pytest.approx(moved, abs=1) for delta in displaced), jumped["shifts"]

    # The transition moved the composer in every frame: none of them is a jump.
    assert slid["numbers"]["jumps"] == 0, slid["jumps"]
    assert slid["anchors"]["composer"]["animated"] >= 10
    # A late frame showed most of the slide back at once: as far as the slide went, no jump.
    assert late["numbers"]["frame_max"] > 200
    assert late["numbers"]["jumps"] == 0, late["jumps"]
    assert 1 <= late["anchors"]["composer"]["animated"] < 10
    # The same for an animation that moves the composer by its layout.
    assert laid_out["numbers"]["frame_max"] > 200
    assert laid_out["numbers"]["jumps"] == 0, laid_out["jumps"]
    assert 1 <= laid_out["anchors"]["composer"]["animated"] < 10
    # 40px in the frame a slide starts are not the slide's doing, however far it goes next.
    (jump,) = [jump for jump in started["jumps"] if jump["anchor"] == "composer"]
    assert jump["animation"] and jump["px"] == pytest.approx(abs(moved), abs=1)
    assert started["anchors"]["composer"]["animated"] >= 10
    # 40px in one frame are not the doing of an animation that rises 6px.
    (jump,) = [jump for jump in masked["jumps"] if jump["anchor"] == "composer"]
    assert jump["animation"] and jump["px"] == pytest.approx(34, abs=2)
    # The boxes moved at once, the picture on screen did not.
    assert morphed["numbers"]["jumps"] == 0, morphed["jumps"]
    assert morphed["anchors"]["composer"]["animated"] == 1
    # One late frame showed the whole way of an animation that left nothing set behind it.
    assert ended["numbers"]["frame_max"] > 300
    assert ended["numbers"]["jumps"] == 0, ended["jumps"]
    assert ended["anchors"]["composer"]["animated"] == 1
    # A sheet without colour over the page hides nothing: 40px under it are a jump.
    (jump,) = [jump for jump in glazed["jumps"] if jump["anchor"] == "composer"]
    assert jump["px"] == pytest.approx(40, abs=1)
    # An opaque cover hides the page, whether or not it takes the pointer: no move is seen.
    assert covered["numbers"]["jumps"] == 0, covered["jumps"]
    # A cover that the box around it makes half clear, or shows a corner of, hides nothing.
    for seen_through in (veiled, cornered):
        (jump,) = [jump for jump in seen_through["jumps"] if jump["anchor"] == "composer"]
        assert jump["px"] == pytest.approx(40, abs=1)


def test_only_what_moves_under_the_reader_is_a_jump(sync_playwright: Any) -> None:
    """A changed scroll position or a list rendered anew is a jump only if what is read moved.

    What is read is what is drawn: a transparent row is no row, and an
    anchor that is shown at another place than it was laid out at while
    transparent appears there, unless it was only gone for a blink.
    """
    session = _harness("session")
    scenarios = _harness("scenarios")
    report = _harness("report")
    server, url = session.serve_page(REPO)
    try:
        with sync_playwright() as playwright:
            page = session.Session(playwright, url, "desktop")
            try:
                scenarios.open_chat(page, scenarios.CHAT_A)
                page.press_at(*scenarios.header_point(page, scenarios.TRAJECTORY, 0, False))
                page.wait(600)
                page.begin()
                page.phase("made up for")
                made_up = page.page.evaluate(MAKE_UP_JS)
                page.wait(300)
                page.phase("scrolled away")
                page.page.evaluate(SCROLL_AWAY_JS)
                page.wait(300)
                page.phase("rendered anew in place")
                page.page.evaluate(RENDER_ANEW_JS, 0)
                page.wait(300)
                page.phase("rendered anew lower")
                page.page.evaluate(RENDER_ANEW_JS, 40)
                page.wait(300)
                page.phase("transparent rows", moves=(*scenarios.ROWS, "chats_first_row"))
                page.page.evaluate(GHOST_ROWS_JS)
                page.wait(300)
                page.phase("rows that are drawn move")
                page.page.evaluate(MOVE_DRAWN_ROWS_JS)
                page.wait(300)
                page.phase("shown elsewhere")
                page.page.evaluate(SHOW_GHOST_JS)
                page.page.evaluate(HIDE_COMPOSER_JS)
                page.wait(300)
                page.page.evaluate(SHOW_COMPOSER_HIGHER_JS)
                page.wait(300)
                page.phase("blink")
                page.page.evaluate(BLINK_JS)
                page.wait(300)
                run = report.summarize(*page.end(False))
            finally:
                page.close()
    finally:
        server.shutdown()

    assert page.errors == []
    # The position changed by the same 300px in both phases.
    assert made_up == pytest.approx(300, abs=1)
    assert run["phases"] == {
        "scrolled away": 1, "rendered anew lower": 1, "rows that are drawn move": 1, "blink": 1,
    }, run["jumps"]
    moved = {(jump["phase"], jump["anchor"]): jump for jump in run["jumps"]}
    assert moved["scrolled away", "output_scroll"]["dt"] == pytest.approx(300, abs=1)
    assert moved["scrolled away", "first_row"]["dt"] == pytest.approx(-300, abs=1)
    assert moved["rendered anew lower", "chats_first_row"]["dt"] == pytest.approx(40, abs=1)
    # The rows at the edges are the drawn ones, not the transparent ones beside them.
    last = moved["rows that are drawn move", "last_row"]
    assert last["element"] == "#test-shown" and last["dt"] == pytest.approx(-40, abs=1)
    assert moved["rows that are drawn move", "chats_first_row"]["dt"] == pytest.approx(40, abs=1)
    # One transparent frame does not hide that the composer came back 40px higher.
    assert moved["blink", "composer"]["dt"] == pytest.approx(-40, abs=1)
