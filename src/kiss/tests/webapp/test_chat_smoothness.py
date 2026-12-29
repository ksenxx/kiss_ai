# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E tests: the chat page changes without jumps.

Every test drives the real chat page in headless Chromium the way
``scripts/ui_smoothness`` does (its fake daemon, its desktop and phone
profiles, its scenarios' own steps) and asserts on what the harness's
probes saw frame by frame: an element in view that is somewhere else
in the next frame, outside an animation that can move it, is a jump; a
reader who scrolled up must find the same line of text at the same
height in every frame.

The end of a task:

* under a reader who follows the newest line, the layout changes in
  ONE frame (the steps fold into the task's Trajectory line) and the
  reader sees the change in steps: the frame of the change draws every
  row where it was, and from there a row that stays glides to its new
  place, the steps that folded away fade out where they stood and what
  is new to the view fades in.  A reader who leaves the chat meanwhile,
  or unfolds the Trajectory line, finds the steps in the line as any
  others: in the flow and opaque.  With ``prefers-reduced-motion``
  everything is in its place at once;
* under a reader who scrolled up, nothing in view moves: the steps
  stay unfolded, the result goes in below and the "New output" button
  says so; the steps fold once the chat has left the screen;
* in a chat that its reader left for another one, the steps fold
  where the chat is kept, and nothing of the chat on screen is
  measured, scrolled or moved.

The loading line of a neighbouring task ("Loading previous task…")
lies over the transcript's edge and takes no room in it: the
transcript is where it was while the line is up and after it left.
Nor does the "New output" button of a reader who scrolled up: the
transcript's bottom edge is where it was while the button is up and
after it left.

A message the model is writing: the time it has taken so far is told
at the end of its header's line, and the time line under its text
(when it began, what it cost, how long it took) is not drawn until
the message is complete, so that no line of text pushes it down; it
then fades in, in the row that was kept for it, and nothing moves.
The step that follows a message ends it, and the page then styles
the message's line (its title, its node on the rail, its time line),
not the text the message holds: the end of a long message costs the
style work of a line.

The user's bubble: what a task or a message says rises into its
bubble when it was sent a moment ago, and only then.  In a transcript
that is replayed, or put back on the screen, nothing arrives: the
text stands where it stays from the first frame on (as it does with
``prefers-reduced-motion`` when it was just sent).

The glow round the composer: the focus that leaves the text box, or
comes back to it, fades the glow out or in, and the page lays nothing
out for it.

A panel that opens in the flow of the chat column (the settings, the
promptlets, the sign-in panel, the tips, the folder dialog) pushes
the transcript in steps the eye can follow and gives the room back
the same way.  A reader at the newest line stays there in every
frame; a reader who scrolled up keeps the scroll position.  A panel
that closed is still seen while its room closes, and cannot be
reached any more.  A panel that is closed on its way open, or opened
again on its way closed, turns round where it is seen, and nothing
of it is left marked or held when it has arrived.

The load of the page: the page asks for the projects before the first
page of the Chats list, and the rows a visit kept are painted when the
daemon has listed its projects, whatever that visit knew of them, so
the first chat of the list is drawn once, under the Projects section,
and stays there (the chats of a daemon that never lists its projects
come with its first page); the line of the top strip (the machine,
the working directory, the project) stands in the middle of the strip
and is first drawn when the page knows what all of it says, where it
stays, on the desktop and on a phone.

A pane's handle, dragged on the desktop layout: a step of the drag
styles the grid and the panes it sizes, not every element of the page;
however many moves a frame brings, the grid is written once, for the
last of them; every frame draws the handle under the pointer, and the
handle let go is there at once.  A step of the window's width sizes
the panes too, and styles what the window sizes, not every element.

The window crossing the least width of the desktop layout (900px):
narrowed, it shows neither side panel in any frame (the docked panels
are gone in the frame the layout changes, they do not slide away
across the chat), and a drawer the user opens afterwards still slides
in; widened, it has both panels in their columns from the first frame
on, clear at first and faded in (there at once with
``prefers-reduced-motion``).  What moves in the frame of the change is
what the window's edge moves: the chat column, which takes or gives
the room of the panes beside it.
"""

from __future__ import annotations

import importlib
import json
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[4]
SCRIPTS = REPO / "scripts"

# An animation shorter than this is a cut to the eye.
FOLLOWABLE_MS = 120

# The harness's limits (probes.js: MOVE_PX, EASED_PX, STEADY_SHARE): a
# row drawn up to MOVE_PX from where the frame before had it stood
# still; a row that glides may go EASED_PX in a frame, and further
# where the frame before or the frame after takes it at least
# STEADY_SHARE as far (a glide speeds up and slows down, it does not
# hop).
MOVE_PX = 1
EASED_PX = 8
STEADY_SHARE = 1 / 16

# A change that takes the time of the stylesheet's slow changes
# (--dur-slow) may be seen this much longer: its clock starts with the
# frame after the one that draws its start, and a busy machine draws a
# frame late.
LATE_MS = 250

# The same in frames, for a change that is watched frame by frame: it
# is over this many frames after its time at the latest, each taken as
# long as the longest frame drawn while it ran.
LATE_FRAMES = 4

# How far apart a machine that keeps up draws its frames, in milliseconds.
FRAME_MS = 1000 / 60

# A layout shift that the browser counts (its ``layout-shift`` entries,
# the terms of the page's cumulative layout shift) is a sudden one
# above this value: text that arrives at the newest line stays under
# it in a frame that is drawn on time.
SHIFT_LIMIT = 0.005

# A warning in the transcript, as the harness names the element of a
# layout shift (probes.js, describe).
WARNING_ROW = "#output > div.ev.tr.warn"

# The layout shifts the browser may count, summed, from a task's start
# to its end in the compact view, where no text streams into the view.
SHIFTS_OF_A_TASK = 0.01

# How a recorder sees every frame ("after every frame", they say):
# ``see`` runs once in each frame from now on, when the page has laid
# the frame out and before the browser draws it, so that what it reads
# is what that frame shows.  A task queued from the frame does not do:
# a busy machine draws the next frames first, the task then reads the
# last of them, and a glide of five frames is on record as one hop.
# A resize observer is told of the element it begins to observe in the
# frame in which it begins; one that is new in every frame is told
# after the page's own, of which one keeps the reader at the newest
# line (main.js: onChatResize).
EVERY_FRAME_JS = """see => {
  const tick = () => {
    new ResizeObserver((sizes, observer) => {
      observer.disconnect();
      see();
    }).observe(document.documentElement);
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}"""

# What a frame of RECORD_ROWS_JS tells of a row of the transcript: its
# box in the layout, and how it is drawn.
LAYOUT = ("place", "height")
PICTURE = ("top", "opacity")

# Record, after every frame from now on, how the rows of the transcript
# stand.  A row is an element that was a child of the transcript in a
# frame since; a number names it in every frame.  A row with a box is
# among the ``rows`` (it is a child of the transcript) or among the
# ``steps`` (an unfolded Trajectory panel shows it); a row that is no
# longer in the page is among the ``left``.  ``top`` is where a row is
# drawn in the transcript's view, ``opacity`` how opaque, ``placed``
# whether its own style gives it a place or a width; ``place`` and
# ``height`` are the box the layout gives a child of the transcript,
# counted from the top of the view (a transform does not change them).
# A row that folded into the Trajectory panel has no box: the
# ``pictures`` are what the page draws of such rows while they fade
# (showFoldedRows in main.js: copies in a block beside the
# transcript), each with the ``top`` of the row it shows and the
# ``opacity`` of its block.  ``animations`` counts what is running in
# the transcript, ``compact`` says whether it shows the compact view
# of a running task, and ``result`` whether it holds the result of its
# task.
RECORD_ROWS_JS = """() => {
  const output = document.querySelector('#output');
  const frames = window.__rows = [];
  const names = new Map();
  const round = value => Math.round(value * 10) / 10;
  const see = () => {
    const view = output.getBoundingClientRect();
    for (const row of output.children) if (!names.has(row)) names.set(row, names.size);
    const frame = {
      t: performance.now(),
      running: document.body.classList.contains('task-running'),
      compact: output.classList.contains('compact-mode'),
      result: !!output.querySelector(':scope > .rc:not(.rc-continue)'),
      view: output.clientHeight, scroll: output.scrollTop,
      animations: output.getAnimations({subtree: true})
        .filter(animation => animation.playState === 'running').length,
      rows: {}, steps: {}, left: [],
      pictures: Array.from(
        document.querySelectorAll('.folded-home > .rows-left > div > *'),
        picture => ({
          top: round(picture.getBoundingClientRect().top - view.top),
          opacity: parseFloat(getComputedStyle(picture.closest('.rows-left')).opacity),
        })),
    };
    for (const [row, name] of names) {
      if (!row.isConnected) frame.left.push(String(name));
      if (!row.offsetHeight) continue;
      const drawn = {
        top: round(row.getBoundingClientRect().top - view.top),
        opacity: parseFloat(getComputedStyle(row).opacity),
        placed: !!(row.style.top || row.style.left || row.style.width),
      };
      if (row.parentElement === output) {
        frame.rows[name] = Object.assign(drawn, {
          place: row.offsetTop - output.scrollTop, height: row.offsetHeight,
        });
      } else {
        frame.steps[name] = drawn;
      }
    }
    frames.push(frame);
  };
  (""" + EVERY_FRAME_JS + """)(see);
}"""

# What the end of a task left behind: how many pictures of rows that
# folded away are still in the page (RECORD_ROWS_JS), and how many
# steps of a Trajectory panel are given a place or a width by their
# own style.
LEFT_BEHIND_JS = """() => {
  const steps = Array.from(document.querySelectorAll('#output .trajectory-sub > *'));
  return {
    pictures: document.querySelectorAll('.folded-home > .rows-left > div > *').length,
    placed: steps.filter(step => step.style.top || step.style.left || step.style.width).length,
  };
}"""

# How long the slow changes of the transcript take (--dur-slow), in
# milliseconds.
SLOW_MS_JS = """() => parseFloat(
  getComputedStyle(document.querySelector('#output')).getPropertyValue('--dur-slow')) * 1000"""

# How the steps that the transcript's Trajectory panels show are drawn,
# in their order: top and bottom of each, and how opaque it is.
STEPS_JS = """() => Array.from(document.querySelectorAll('#output .trajectory-sub > *'))
  .filter(step => step.getClientRects().length)
  .map(step => {
    const box = step.getBoundingClientRect();
    const opacity = parseFloat(getComputedStyle(step).opacity);
    return {top: box.top, bottom: box.bottom, opacity};
  })"""

# Log, whenever the loading line of a neighbouring task joins or leaves
# the transcript, the room the line takes and how far down the
# transcript its task's panel is laid out.
WATCH_LOADER_JS = """() => {
  const output = document.querySelector('#output');
  const log = window.__loader = [];
  const note = (kind, loader) => {
    const panel = output.querySelector(':scope > .task-panel');
    log.push({
      kind,
      room: loader.getBoundingClientRect().height,
      panel: panel.getBoundingClientRect().top + output.scrollTop,
    });
  };
  new MutationObserver(records => {
    for (const record of records) {
      for (const node of record.addedNodes) if (node.id === 'adjacent-loader') note('came', node);
      for (const node of record.removedNodes) if (node.id === 'adjacent-loader') note('left', node);
    }
  }).observe(output, {childList: true});
}"""

# Record, after every frame from now on, the box of the transcript and
# where its reader is in it (`gap`: how far from its end).  ``clock``
# is the frame's time on the clock that the page's animations run by.
RECORD_COLUMN_JS = """() => {
  const output = document.querySelector('#output');
  const frames = window.__column = [];
  const see = () => {
    const box = output.getBoundingClientRect();
    frames.push({
      clock: document.timeline.currentTime,
      top: box.top, bottom: box.bottom, scrollTop: output.scrollTop,
      gap: output.scrollHeight - output.clientHeight - output.scrollTop,
    });
  };
  (""" + EVERY_FRAME_JS + """)(see);
}"""

# The reader goes to the newest line of the transcript.
SCROLL_TO_END_JS = """() => {
  const output = document.querySelector('#output');
  output.scrollTop = output.scrollHeight;
}"""

# The user did not switch the tips off (the harness's returning user did).
TIPS_ON_JS = "() => localStorage.setItem('kissTipsOptOut', '0')"

# What the panel *selector* is to its user now: drawn or not, and
# whether the keyboard and assistive technology can reach it.
PANEL_JS = """selector => {
  const panel = document.querySelector(selector);
  const drawn = !!panel && panel.getClientRects().length > 0;
  return {drawn, reachable: drawn && !panel.inert};
}"""

# The daemon's events that open the sign-in panel and the tips.
SIGNIN_EVENT = {
    "type": "signin",
    "title": "Sign in",
    "providers": [{"id": "demo", "label": "Continue with Demo"}],
}
TIPS_EVENT = {
    "type": "tipsData",
    "show": True,
    "tips": ["**Tip one.** Type a task and press Send.", "**Tip two.** Swipe to turn the card."],
}

# The daemon answers the folder dialog, which asked it for the folders
# of the working directory as it opened (the harness's daemon keeps
# what the page asks it and does not list folders): four folders, for
# the listing the dialog asked for last.
ANSWER_FOLDERS_JS = """() => {
  const asked = window.__daemon.posted.filter(command => command.type === 'listDir').pop();
  window.postMessage({
    type: 'dirListing', token: asked.token, path: asked.path,
    entries: ['docs', 'scripts', 'src', 'tests'].map(name => ({name, isDir: true})),
  }, '*');
}"""

# The panels that open in the flow of the chat column: the panel, and
# the edge of the transcript that it pushes.
PANELS = {
    "settings": ("#settings-panel", "top"),
    "promptlets": ("#tricks-panel", "bottom"),
    "sign-in": ("#signin-modal", "top"),
    "tips": ("kiss-tips-panel", "top"),
    "folder dialog": ("#folder-picker", "top"),
}

# A press that follows another so soon finds a panel on its way: its
# room opens and closes in the time of the stylesheet's slow changes
# (--dur-slow, 260 ms).
QUICK_MS = 100

# Record, after every frame from now on, where the top of the
# transcript is, how far its reader is from its end (`gap`), and how
# the panel *selector* over it stands: how tall its box is (0 when it
# is not drawn) and whether it is marked as leaving and kept out of
# reach.
RECORD_PANEL_JS = """selector => {
  const output = document.querySelector('#output');
  const panel = document.querySelector(selector);
  const frames = window.__panel = [];
  const see = () => {
    frames.push({
      t: performance.now(), top: output.getBoundingClientRect().top,
      gap: output.scrollHeight - output.clientHeight - output.scrollTop,
      height: panel.getBoundingClientRect().height,
      leaving: 'leaving' in panel.dataset, inert: panel.inert,
    });
  };
  (""" + EVERY_FRAME_JS + """)(see);
}"""

# What the panels in the flow of the chat column left behind, now that
# they are at rest: how many of them, or of the column's rows (main.js:
# flowRows), are still marked as leaving or kept out of reach, and how
# many rows are still held at a height, a margin or a clip, by an
# animation or by their own style.
ROWS_AT_REST_JS = """() => {
  const rows = Array.from(document.querySelectorAll(
    '#chat-panels, #settings-panel, #composer-panels, #input-area, #top-strip'));
  const panels = rows.concat(
    Array.from(document.querySelectorAll('#chat-panels > *, #composer-panels > *')));
  const held = ['marginTop', 'marginBottom', 'maxHeight', 'clipPath', 'translate'];
  return {
    leaving: panels.filter(panel => 'leaving' in panel.dataset).length,
    inert: panels.filter(panel => panel.inert).length,
    held: rows.filter(
      row => row.getAnimations().length || held.some(name => row.style[name])).length,
  };
}"""

# A file named in the transcript is opened: on a phone its card takes
# the chat's place.
OPEN_FILE_JS = "() => document.querySelector('#output .kiss-filelink[data-path]').click()"

# The file is closed again: the chat is back.
CLOSE_FILE_JS = "() => document.querySelector('.chat-tab.content-tab .chat-tab-close').click()"

# Record, after every frame of a load from its first byte on, where the
# first chat of the Chats list and the working directory and the
# project of the top strip are drawn (seen, not only laid out) and
# how many project panels the list has; note when the daemon's first
# answer of each kind arrived (the page gets them as messages).
RECORD_LOAD_JS = """(() => {
  if (window.top !== window) return;
  const frames = window.__load = [];
  const arrived = window.__arrived = {};
  window.addEventListener('message', event => {
    const type = event.data && event.data.type;
    if (type && !(type in arrived)) arrived[type] = performance.now();
  }, true);
  const place = element => {
    if (!element || !element.getClientRects().length) return null;
    if (getComputedStyle(element).visibility === 'hidden') return null;
    const box = element.getBoundingClientRect();
    return [Math.round(box.left * 10) / 10, Math.round(box.top * 10) / 10];
  };
  const see = () => {
    const chats = Array.from(document.querySelectorAll('#history-list [data-chat-id]'));
    const chat = chats.find(element => element.getClientRects().length);
    frames.push({
      t: performance.now(),
      chat: chat ? [chat.dataset.chatId].concat(place(chat)) : null,
      folder: place(document.querySelector('#chat-workdir-wrap')),
      project: place(document.querySelector('#chat-project-wrap')),
      projects: document.querySelectorAll('#history-list .history-project').length,
    });
  };
  (""" + EVERY_FRAME_JS + """)(see);
})()"""

# Record, after every frame from now on, where the transcript's bottom
# edge is and whether the "New output" button is up.
RECORD_EDGE_JS = """() => {
  const frames = window.__edge = [];
  const output = document.getElementById('output');
  const button = document.querySelector('.new-output-btn');
  const see = () => frames.push({
    bottom: Math.round(output.getBoundingClientRect().bottom * 10) / 10,
    up: !button.hidden,
  });
  (""" + EVERY_FRAME_JS + """)(see);
}"""

# Record, after every frame from now on, how every message of the model
# in the transcript stands: whether the model still writes it, how tall
# it is, in which row of it its time line lies and whether that line
# is drawn, the time the line tells and what the header's line says
# after its title.  Log the messages whose time line fades in.
RECORD_TIME_LINES_JS = """() => {
  const output = document.getElementById('output');
  const frames = window.__timeLines = [];
  const fades = window.__fades = [];
  const messages = () => Array.from(output.querySelectorAll(':scope > .llm-panel'));
  const round = value => Math.round(value * 10) / 10;
  output.addEventListener('transitionrun', event => {
    if (event.propertyName === 'opacity' && event.target.matches('.llm-panel > .panel-time')) {
      fades.push(messages().indexOf(event.target.parentElement));
    }
  });
  const see = () => frames.push(messages().map(message => {
    const line = message.querySelector(':scope > .panel-time');
    const style = getComputedStyle(line);
    const box = message.getBoundingClientRect();
    return {
      writing: message.classList.contains('panel-active'),
      height: round(box.height),
      row: round(line.getBoundingClientRect().top - box.top),
      drawn: style.visibility === 'visible',
      elapsed: line.querySelector('.panel-elapsed').textContent,
      head: getComputedStyle(message, '::before').content,
    };
  }));
  (""" + EVERY_FRAME_JS + """)(see);
}"""

# The events of the harness's stream (daemon.js: transcript) at which
# its third message is half written, written (its tool call is next)
# and closed by that call, with the call's result below it.
HALF_WRITTEN, WRITTEN, CLOSED = 38, 41, 44

# How many rows the table of the long message has.
MESSAGE_ROWS = 40

# The daemon's events of a long message the model writes (its thinking,
# then its text: a table of MESSAGE_ROWS rows), and the event of the
# step that follows it and ends it, a tool call.
LONG_MESSAGE = [
    {"type": "thinking_start"},
    {"type": "thinking_delta", "text": "The modules and who reads them."},
    {"type": "thinking_end"},
    {
        "type": "text_delta",
        "text": "The modules:\n\n| File | Readers | Writers |\n|---|---|---|\n"
        + "".join(f"| module_{row}.py | {row} | {row % 3} |\n" for row in range(MESSAGE_ROWS)),
    },
    {"type": "text_end"},
]
NEXT_STEP = [{"type": "tool_call", "name": "Read", "callId": "call-read", "path": "settings.py"}]

# Have the page receive events of the task it runs, as its daemon sends
# them.
STREAM_JS = """events => {
  const tabId = window.__daemon.posted.find(command => command.type === 'submit').tabId;
  for (const event of events) {
    window.postMessage(Object.assign({tabId, ts: Date.now()}, event), '*');
  }
}"""

# How many elements with a box the message that the model is writing
# holds (0: no message is being written).
WRITING_JS = """() => {
  const message = document.querySelector('#output > .llm-panel.panel-active');
  if (!message) return 0;
  return Array.from(message.querySelectorAll('*'))
    .filter(element => element.getClientRects().length).length;
}"""

# One style update of the step that ends a message may style so many
# elements: the message's line, node and time line, and the panel of
# the new step (about 25 together).  The update used to style every
# element the message holds as well.
STYLED_AT_A_STEP = 60

# The events of the harness's stream between which the style updates
# of a stream are counted.  The transcript is some screens long at the
# first: the task's own panel is out of sight, and the sticky task
# prompt holds its text at the top of the chat.
HELD_FROM, HELD_TO = 150, 250

# The text the sticky task prompt holds ('' while it holds none).
HELD_TEXT_JS = """() => {
  const prompt = document.querySelector('.sticky-task');
  return prompt.hidden ? '' : prompt.querySelector('.sticky-task-text').textContent;
}"""

# So many style updates per event a stream may take while the task's
# text is held: one for the rows of the event and the frames drawn
# meanwhile (about 1.1 together).  A prompt measured at every event
# took two more (about 3.5 together).
UPDATES_PER_EVENT = 2

# Put an empty row before the first row of the transcript (true), as
# the row of an earlier task that loads is, or take the first row away
# (false).
FIRST_ROW_JS = """put => {
  const output = document.getElementById('output');
  if (put) output.insertBefore(document.createElement('div'), output.firstElementChild);
  else output.firstElementChild.remove();
}"""

# How often the test takes the focus from the composer's text box and
# gives it back.
FOCUS_TURNS = 3

# Give the composer's text box the focus ("focus") or take it away
# ("blur").
FOCUS_JS = "move => document.querySelector('#task-input')[move]()"

# How brightly the glow round the composer is drawn, from 0 (not at
# all) to 1; -1 when the composer has no glow to draw.
GLOW_JS = """() => {
  const glow = getComputedStyle(document.querySelector('#input-container'), '::before');
  return glow.boxShadow === 'none' ? -1 : parseFloat(glow.opacity);
}"""

# A daemon at the end of a connection: its list of the projects reaches
# the page five frames after the app is revealed, and a page of the
# Chats list that it sends after that list arrives after it.
PACE_PROJECTS_JS = """(() => {
  if (window.top !== window) return;
  const held = [];
  let revealed = 0;
  let released = false;
  window.addEventListener('message', event => {
    const type = event.data && event.data.type;
    if (released || (type !== 'projects' && !(type === 'history' && held.length))) return;
    event.stopImmediatePropagation();
    held.push(event.data);
  }, true);
  const frame = () => {
    const app = document.getElementById('app');
    if (app && app.getClientRects().length) revealed += 1;
    if (revealed < 5 || !held.length) {
      requestAnimationFrame(frame);
      return;
    }
    released = true;
    for (const answer of held) window.postMessage(answer, '*');
  };
  requestAnimationFrame(frame);
})()"""

# A daemon that never lists its projects: its `projects` answers are
# lost on their way to the page.
DROP_PROJECTS_JS = """window.addEventListener('message', event => {
  if (event.data && event.data.type === 'projects') event.stopImmediatePropagation();
}, true);"""

# The rows of the Chats list that a visit keeps for the next one.
FORGET_CHATS_JS = "() => localStorage.removeItem('sorcar-history-page1')"

# Whether the visit has kept them.
KEPT_CHATS_JS = "() => localStorage.getItem('sorcar-history-page1') !== null"

# The same rows as a page kept them before it kept anything about the
# projects: the rows and the labels of their machines, nothing else.
OLD_CHATS_JS = """() => {
  const {sessions, machineLabels} = JSON.parse(localStorage.getItem('sorcar-history-page1'));
  localStorage.setItem('sorcar-history-page1', JSON.stringify({sessions, machineLabels}));
}"""

# The daemon's word that its last project was deleted, and its news of
# a task, at which the page lists its chats again and keeps their rows.
NO_PROJECTS_JS = """() => {
  window.postMessage({type: 'projects', projects: []}, '*');
  window.postMessage({type: 'tasks_updated'}, '*');
}"""

# The handles of the panes on the desktop layout, and how far to the
# right the test drags each: the pane it sizes has that much room to
# take or to give in the 1440px window of the desktop profile.
HANDLE_DRAGS = {"#sidebar-resizer": -200, "#pane-resizer": 100, "#meta-resizer": 200}

# How many steps of a frame each the test's drag of a handle makes with
# the mouse.
DRAG_STEPS = 20

# The style updates of one step of a drag may together style so many
# elements: the grid, the panes the handle sizes and what the content
# pane's editor measures of itself as its pane changes (about 35), with
# room for one poll of the page that lists a panel again meanwhile
# (the source control changes: 142).  A pass over the whole page
# styles about 1400 here, and every step used to make one.
STYLED_PER_STEP = 100

# The widths the test gives the 1440px window of the desktop layout,
# one after another, before any handle is dragged: a side panel is a
# fifth of the window until the user sizes it, so each step sizes the
# panes anew.
WINDOW_STEPS = (1400, 1360, 1400, 1440)

# The style updates of one step of the window may together style so
# many elements: what is sized by the window itself (about 130), what
# a step of a handle styles and one poll of the page.  Every step used
# to style the whole page: the panels' widths were handed down from
# #app, and a registered property whose initial value is in viewport
# units has the browser style every element at each new window size.
STYLED_PER_WINDOW_STEP = 400

# How many elements under #app have a box: what a pass over the whole
# page styles.
DRAWN_JS = """() => Array.from(document.querySelectorAll('#app *'))
  .filter(element => element.getClientRects().length).length"""

# Whether the file that was opened is shown: by its editor or, where
# the editor could not be loaded, by the plain viewer.  The editor
# comes from the network (main.js ensureMonaco), in a time of its own:
# until then the file's place is empty, and a third of what the page
# draws is missing.
FILE_SHOWN_JS = """() => !!document.querySelector(
  '.content-monaco-holder :is(.view-line, .content-code-fallback)')"""

# Count, from now on, how often the columns of the panes' grid are
# written (a change of #app's style that leaves the columns as they
# were is not a write of them).
WATCH_GRID_JS = """() => {
  const app = document.querySelector('#app');
  const columns = style => (/grid-template-columns:([^;]*)/.exec(style || '') || [])[1];
  const grid = window.__grid = {writes: 0};
  new MutationObserver(records => {
    records.forEach((record, i) => {
      const next = i + 1 < records.length ? records[i + 1].oldValue : app.getAttribute('style');
      if (columns(record.oldValue) !== columns(next)) grid.writes++;
    });
  }).observe(app, {attributes: true, attributeFilter: ['style'], attributeOldValue: true});
}"""

# Record, from now on, every write of the style or of an ARIA value on
# the panes' grid, on a side panel and on a pane's handle, with what
# the attribute held before and holds after (window.__written): one
# written with the value it has is recorded too.  So is every layout
# the page asks of the content pane's editor, which goes through.
# Returns the number of editors on the page.
WATCH_PANES_JS = """() => {
  const written = window.__written = [];
  const editors = window.monaco ? window.monaco.editor.getEditors() : [];
  for (const editor of editors) {
    const layout = editor.layout;
    editor.layout = function (...size) {
      written.push({on: 'editor', attribute: 'layout', old: null, now: 'asked'});
      return layout.apply(this, size);
    };
  }
  const observer = new MutationObserver(records => {
    records.forEach((record, i) => {
      const later = records.slice(i + 1).find(next =>
        next.target === record.target && next.attributeName === record.attributeName);
      written.push({
        on: record.target.id, attribute: record.attributeName, old: record.oldValue,
        now: later ? later.oldValue : record.target.getAttribute(record.attributeName),
      });
    });
  });
  for (const element of document.querySelectorAll('#app, #sidebar, #meta-panel, .pane-handle')) {
    observer.observe(element, {attributeOldValue: true,
      attributeFilter: ['style', 'aria-valuemin', 'aria-valuenow', 'aria-valuemax']});
  }
  return editors.length;
}"""

# What the frame of a handle's drag writes: the columns of the grid,
# on a side panel that it sizes the panel's width and, on the handle
# of each pane that it sizes, that pane's width; the editor is laid
# out when the content pane is one of them.  How far each handle can
# go is told when the handle is let go.
FRAME_WRITES = {
    "#sidebar-resizer": [
        ("app", "style"), ("sidebar", "style"), ("sidebar-resizer", "aria-valuenow"),
    ],
    "#pane-resizer": [("app", "style"), ("pane-resizer", "aria-valuenow"), ("editor", "layout")],
    "#meta-resizer": [
        ("app", "style"), ("meta-panel", "style"), ("meta-resizer", "aria-valuenow"),
        ("pane-resizer", "aria-valuenow"), ("editor", "layout"),
    ],
}

# A pointer that reports faster than the screen draws (a gaming mouse,
# a browser that does not hold its moves back for the frame): the
# pressed handle *selector* gets a move to each x of *xs*, back to back
# inside one frame, from the pointer that pressed it (FOLLOW_JS: the
# page drags a handle with that pointer alone).  Resolves, two frames
# later, with how often the columns of the grid were written for them
# and the equal share of the space available to Apps and
# Recommendations before and after the burst: the Apps have two
# bodies, their tiles and the app that is open in the tiles' place, of
# which the one on show has the section's room.
BURST_JS = """([selector, xs]) => new Promise(resolve => {
  const handle = document.querySelector(selector);
  const share = () => {
    const bodies = [...document.querySelectorAll(
      '#meta-panel .meta-section-body:not([hidden])')];
    const room = bodies.reduce((sum, body) => sum + body.getBoundingClientRect().height, 0);
    return `--meta-body-share: ${(room / bodies.length).toFixed(2)}px`;
  };
  requestAnimationFrame(() => {
    const before = window.__grid.writes;
    const oldShare = share();
    for (const x of xs) {
      handle.dispatchEvent(new PointerEvent(
        'pointermove', {clientX: x, pointerId: window.__pointer, bubbles: true}));
    }
    requestAnimationFrame(() => requestAnimationFrame(
      () => resolve([window.__grid.writes - before, oldShare, share()])));
  });
})"""

# Record, after every frame from now on, where the middle of the pane
# handle *selector* is and where the pointer's last move before the
# frame put the pointer (a handle let go takes the pointer's place at
# once, before the next frame).  The pointer that presses is kept in
# window.__pointer.
FOLLOW_JS = """selector => {
  const handle = document.querySelector(selector);
  const frames = window.__follow = [];
  let pointer = null;
  let framed = null;
  document.addEventListener('pointerdown', event => { window.__pointer = event.pointerId; }, true);
  document.addEventListener('pointermove', event => { pointer = event.clientX; }, true);
  document.addEventListener('pointerup', () => { framed = pointer; }, true);
  const see = () => {
    const box = handle.getBoundingClientRect();
    if (framed !== null) frames.push({pointer: framed, handle: box.left + box.width / 2});
  };
  const tick = () => {
    framed = pointer;
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
  (""" + EVERY_FRAME_JS + """)(see);
}"""

# Record, after every frame from now on, the frame's time (the clock
# the transitions run on, so that a slow frame does not shorten what is
# measured), the window's width and, of each side panel, where its box
# is, how opaque it is, whether it is seen (a part of its box in the
# window, neither hidden nor clear) and whether its transform is in a
# transition (a drawer that slides).
RECORD_SIDE_PANELS_JS = """() => {
  const panels = {
    chats: document.querySelector('#sidebar'), info: document.querySelector('#meta-panel'),
  };
  const frames = window.__panels = [];
  const see = () => {
    const frame = {t: document.timeline.currentTime, width: window.innerWidth};
    for (const [name, panel] of Object.entries(panels)) {
      const box = panel.getBoundingClientRect();
      frame[name] = {
        left: box.left,
        right: box.right,
        opacity: parseFloat(getComputedStyle(panel).opacity),
        seen: box.right >= 1 && box.left <= window.innerWidth - 1
          && panel.checkVisibility({opacityProperty: true, visibilityProperty: true}),
        slides: panel.getAnimations().some(
          animation => animation.transitionProperty === 'transform'),
      };
    }
    frames.push(frame);
  };
  (""" + EVERY_FRAME_JS + """)(see);
}"""

# Record, after every frame from now on, the window's width, whether
# the content pane fills the window (panelExpand.js) and how opaque its
# two parts are, the bar of its tabs and what the tab shows.
RECORD_FILE_JS = """() => {
  const pane = document.querySelector('#content-pane');
  const parts = pane.querySelectorAll('#content-tab-bar, #content-tab-area');
  const frames = window.__file = [];
  const see = () => frames.push({
    width: window.innerWidth,
    fills: pane.classList.contains('kiss-expanded'),
    opacities: Array.from(parts, part => parseFloat(getComputedStyle(part).opacity)),
  });
  (""" + EVERY_FRAME_JS + """)(see);
}"""

# The harness's anchors (probes.js) that the window's edge moves in the
# frame the layout changes at the desktop's least width: the chat
# column takes or gives the room of the panes beside it, and the side
# panels are docked in that frame or no longer shown.
CHAT_COLUMN = {"chat_column", "composer", "task_input", "send"}
SIDE_PANELS = {"chats_panel", "info_panel"}

# What the transcript on screen reads as.
TRANSCRIPT_JS = """() => {
  const output = document.querySelector('#output');
  const steps = output.querySelectorAll(
    ':scope > .ev:not(.task-panel):not(.rc):not(.trajectory), :scope > .llm-panel');
  return {
    trajectories: output.querySelectorAll(':scope > .trajectory').length,
    folded: output.querySelectorAll(':scope > .trajectory.collapsed').length,
    steps: steps.length,
    result: !!output.querySelector(':scope > .ev.rc'),
    newOutput: !document.querySelector('.new-output-btn').hidden,
    running: document.body.classList.contains('task-running'),
    scrollTop: output.scrollTop,
  };
}"""


def _harness(name: str) -> ModuleType:
    """Import module *name* of ``scripts/ui_smoothness`` the way ``measure.py`` finds it."""
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    return importlib.import_module(f"ui_smoothness.{name}")


# The composer stands where it stays: nothing of it is animated (main.js
# moveRow, main.css #input-wrap, the button of remote-codex.css).
COMPOSER_AT_REST_JS = """() => ['input-area', 'top-strip', 'input-wrap', 'input-drawer-btn']
  .every(id => !document.getElementById(id).getAnimations().length)"""


def _bring_composer(session: Any) -> None:
    """Press the button that brings a folded composer back, and let the composer come to rest.

    A phone's page starts without its composer and folds it away again
    when a chat comes on screen (main.js collapseMobileInputDrawer); a
    desktop window keeps it, and nothing is pressed there.
    """
    if session.page.evaluate(_harness("scenarios").FOLDED_JS):
        session.press("#input-drawer-btn")
        session.page.wait_for_function(COMPOSER_AT_REST_JS)


@pytest.fixture(scope="module")
def playwright() -> Iterator[Any]:
    """A running Playwright, or a skip where it or its Chromium is not installed."""
    sync_api = pytest.importorskip("playwright.sync_api")
    with sync_api.sync_playwright() as running:
        try:
            running.chromium.launch().close()
        except Exception as error:
            if "Executable doesn't exist" in str(error):
                pytest.skip("Playwright's Chromium is not installed")
            raise
        yield running


@pytest.fixture(scope="module")
def page_url() -> Iterator[str]:
    """The chat page of this checkout, served with the harness's fake daemon."""
    server, url = _harness("session").serve_page(REPO)
    yield url
    server.shutdown()


def _end_frame(frames: list[dict[str, Any]]) -> int:
    """Return the index of the first frame that shows the task as over.

    A task read in the compact view shows as over from its result on:
    that view ends there, and the end of the task changes no row.
    """
    live = "compact" if frames[0]["compact"] else "running"
    return next(index for index, frame in enumerate(frames) if not frame[live])


def _rows(
    frame: dict[str, Any], keys: tuple[str, str], names: dict[str, Any]
) -> dict[str, tuple[float, float]]:
    """Return what *frame* tells under *keys* of those of its rows that are among *names*."""
    return {
        name: (row[keys[0]], row[keys[1]])
        for name, row in frame["rows"].items() if name in names
    }


def _settled_frame(frames: list[dict[str, Any]]) -> int:
    """Return the index of the first frame from which on the rows are drawn as in the last."""
    last = frames[-1]
    picture = _rows(last, PICTURE, last["rows"])
    unsettled = [
        index for index, frame in enumerate(frames)
        if frame["pictures"] or _rows(frame, PICTURE, last["rows"]) != picture
    ]
    return unsettled[-1] + 1


def _hops(
    tops: list[float], least: float = EASED_PX, clocks: list[float] | None = None
) -> list[int]:
    """Return the frames in which a row that is drawn at *tops*, frame after frame, hops.

    A hop is a move further than a glide takes a row in a frame, by
    the harness's limits: more than *least* (``EASED_PX``), and more
    than ``1 / STEADY_SHARE`` times the move of the frame before and
    of the frame after.

    With *clocks*, the time of each frame on the clock of the page's
    animations, a frame that a busy machine draws late counts for the
    frames of the display that it took (one such frame is the shortest
    time between two frames here, ``FRAME_MS`` at most): it shows the
    row as far as its glide went meanwhile, and its move is taken as
    the part of that way that falls to one of those frames.
    """
    moves = [abs(after - before) for before, after in zip(tops, tops[1:])]
    if clocks:
        spans = [after - before for before, after in zip(clocks, clocks[1:])]
        frame_ms = min(spans + [FRAME_MS])
        moves = [move * frame_ms / span for move, span in zip(moves, spans)]
    return [
        index + 1 for index, move in enumerate(moves)
        if move > least
        and max(moves[max(index - 1, 0) : index] + moves[index + 1 : index + 2], default=0.0)
        < move * STEADY_SHARE
    ]


def _follow(session: Any, compact: bool) -> int:
    """Run a task under a reader who follows it; record its rows from its last events on.

    Returns the event the stream waits at: its last one or, in the
    compact view, the one before (``scenarios.BEFORE_RESULT``).
    """
    scenarios = _harness("scenarios")
    held: int = scenarios.BEFORE_RESULT if compact else scenarios.STREAM_EVENTS
    session.begin()
    scenarios.start_task(session, full=not compact, hold_at=held)
    session.phase("follow the stream", moves=scenarios.ROWS, follow=True)
    session.page.wait_for_function(
        f"() => window.__daemon.sent >= {scenarios.STREAM_EVENTS - 5}", timeout=60000
    )
    session.page.evaluate(RECORD_ROWS_JS)
    return held


def _follow_to_the_end(session: Any, compact: bool) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run a task under a reader who follows it; return the frames of its end and the run."""
    held = _follow(session, compact)
    _harness("scenarios").end_task(session, reader=False, events=held)
    frames = session.page.evaluate("() => window.__rows")
    return frames, _harness("report").summarize(*session.end(False))


# Hold the fade of the pictures of the rows that folded away, once
# they are there: what the test does next, it does within the fade,
# however short that is.  Returns whether it is held.
HOLD_THE_FADE_JS = """() => {
  const block = document.querySelector('.folded-home > .rows-left');
  if (!block) return false;
  for (const fade of block.getAnimations()) fade.pause();
  return true;
}"""

# Let the fade that HOLD_THE_FADE_JS holds run on.
RUN_THE_FADE_JS = """() => {
  for (const block of document.querySelectorAll('.folded-home > .rows-left')) {
    for (const fade of block.getAnimations()) fade.play();
  }
}"""


def _follow_to_the_fade(session: Any) -> None:
    """Run a task, read as the full transcript by a reader who follows, into the fade of its steps.

    The fade is held there (``HOLD_THE_FADE_JS``) for the caller to
    let run on.
    """
    scenarios = _harness("scenarios")
    _follow(session, compact=False)
    session.page.wait_for_function(f"() => window.__daemon.sent >= {scenarios.STREAM_EVENTS}")
    session.daemon("release")
    session.page.wait_for_function(HOLD_THE_FADE_JS)


@pytest.mark.parametrize(
    ("profile", "compact"),
    [("desktop", False), ("desktop", True), ("phone", False), ("phone", True)],
)
def test_the_end_of_a_task_is_one_settled_change_for_a_reader_who_follows(
    playwright: Any, page_url: str, profile: str, compact: bool
) -> None:
    """The layout changes in one frame; what the reader saw glides or fades from where it was.

    A task read in the compact view shows as over from its result on
    (``_end_frame``).  The frame that ends it comes later and brings
    one row, the bar of the suggested next task: a second change,
    settled as the first.
    """
    scenarios = _harness("scenarios")
    storage = None if compact else scenarios.FULL_TRANSCRIPT
    session = _harness("session").Session(playwright, page_url, profile, storage=storage)
    try:
        frames, run = _follow_to_the_end(session, compact)
        transcript = session.page.evaluate(TRANSCRIPT_JS)
        behind = session.page.evaluate(LEFT_BEHIND_JS)
        slow = session.page.evaluate(SLOW_MS_JS)
    finally:
        session.close()

    assert session.errors == []
    assert (transcript["folded"], transcript["steps"], transcript["result"]) == (1, 0, True)
    end = _end_frame(frames)
    over = next(index for index, frame in enumerate(frames) if not frame["running"])
    changes = [end, over] if compact else [end]
    assert changes == sorted(set(changes)) and over == changes[-1]
    before, change, last = frames[end - 1], frames[end], frames[-1]
    # The frame that shows the task as over changes the layout, and no
    # other does: no second hop a frame or a timer later.
    layouts = [_rows(frame, LAYOUT, last["rows"]) for frame in frames]
    assert [
        index for index in range(end + 1, len(frames)) if layouts[index] != layouts[index - 1]
    ] == changes[1:]
    # That frame draws what the reader saw where it was: a row that
    # stays, at the start of its glide; a step that folded away, as
    # its picture, opaque.  Only what left the page is gone.
    seen = {
        name: row["top"] for name, row in before["rows"].items()
        if -row["height"] < row["top"] < before["view"]
    }
    drawn = {name: row["top"] for name, row in change["rows"].items()}
    assert [
        (seen[name], drawn[name]) for name in seen
        if name in drawn and abs(drawn[name] - seen[name]) > MOVE_PX
    ] == []
    folded = sorted(
        top for name, top in seen.items() if name not in drawn and name not in change["left"]
    )
    pictures = sorted(picture["top"] for picture in change["pictures"])
    assert folded and len(pictures) == len(folded), (folded, pictures)
    assert [
        (row, picture) for row, picture in zip(folded, pictures) if abs(picture - row) > MOVE_PX
    ] == []
    assert {picture["opacity"] for picture in change["pictures"]} == {1}
    # From there every row gets to its place in steps, and the
    # pictures fade where they are,
    for name in last["rows"]:
        tops = [frame["rows"][name]["top"] for frame in frames[end:] if name in frame["rows"]]
        assert _hops(tops) == [], (name, tops)
    fading = [frame["pictures"] for frame in frames[end:] if frame["pictures"]]
    assert all(
        sorted(picture["top"] for picture in shown) == pictures for shown in fading
    ), fading
    fade = [shown[0]["opacity"] for shown in fading]
    assert fade == sorted(fade, reverse=True) and fade[-1] < 1, fade
    # in a time the eye can follow, that of the page's slow changes
    # and a few frames; then nothing is left of the steps that faded.
    for start, stop in zip(changes, changes[1:] + [len(frames)]):
        settled = start + _settled_frame(frames[start:stop])
        assert settled < stop, (start, settled, stop)
        lasted = frames[settled]["t"] - frames[start]["t"]
        frame_ms = max(
            (
                after["t"] - before["t"]
                for before, after in zip(frames[start:settled], frames[start + 1 : settled + 1])
            ),
            default=0.0,
        )
        assert FOLLOWABLE_MS <= lasted <= slow + LATE_FRAMES * frame_ms, (start, lasted, frame_ms)
    assert (last["pictures"], behind) == ([], {"pictures": 0, "placed": 0})
    # No anchor of the page jumps.  The scroll position of the full
    # transcript changes with the fold, in that one frame, and the
    # first row in view folded away: its picture stands where it was
    # (probes.js, pictureStands), as asserted above for every row in
    # view, so its reader was not moved.
    assert run["numbers"]["jumps"] == 0, run["jumps"]
    assert [pop for pop in run["pops"] if pop["phase"] == "task ends"] == []
    # The browser counts no layout shift of a row either: it takes a
    # row that glides from where it was drawn as not shifted, unless
    # the row clips what it paints (the result's card must not).  One
    # count of it is no move of the page: while the stream runs, a
    # message that begins over a warning has that row scored by as far
    # as its first frame scrolled the transcript, the further the
    # later that frame came, though every frame drew the row at the
    # end (no anchor jumped, above).  A warning row is left out for
    # that while, and counts like any row once the task ends.
    assert [
        shift for shift in run["shifts"]
        if shift["value"] > SHIFT_LIMIT and not shift["input"]
        and any(
            source["element"].startswith("#output")
            and (shift["phase"] == "task ends" or source["element"] != WARNING_ROW)
            for source in shift["sources"]
        )
    ] == []


def test_the_end_of_a_task_is_there_at_once_under_reduced_motion(
    playwright: Any, page_url: str
) -> None:
    """With ``prefers-reduced-motion`` the frame of the change draws every row as it stays."""
    scenarios = _harness("scenarios")
    session = _harness("session").Session(
        playwright, page_url, "desktop", storage=scenarios.FULL_TRANSCRIPT
    )
    try:
        session.page.emulate_media(reduced_motion="reduce")
        frames, _ = _follow_to_the_end(session, compact=False)
        transcript = session.page.evaluate(TRANSCRIPT_JS)
        behind = session.page.evaluate(LEFT_BEHIND_JS)
    finally:
        session.close()

    assert session.errors == []
    assert (transcript["folded"], transcript["steps"]) == (1, 0)
    # Every row is in its place and opaque in the frame that shows the
    # task as over: nothing is animated, and no picture of a step is
    # shown to fade.
    end = _end_frame(frames)
    assert _settled_frame(frames) == end
    assert not any(frame["animations"] for frame in frames[end:])
    assert not any(frame["pictures"] for frame in frames)
    assert behind == {"pictures": 0, "placed": 0}


# Where the "Suggested next" bar of the transcript is laid out, and
# whether it is the transcript's last row.
SUGGESTED_NEXT_JS = """() => {
  const output = document.querySelector('#output');
  const bar = output.querySelector(':scope > .followup-bar');
  return {place: bar.offsetTop - output.scrollTop, last: !bar.nextElementSibling};
}"""

# What the composer holds, and whether it has the keyboard.
COMPOSER_TEXT_JS = """() => {
  const input = document.querySelector('#task-input');
  return [input.value, document.activeElement === input];
}"""


def test_the_suggested_next_task_fades_in_last_and_the_keyboard_presses_it(
    playwright: Any, page_url: str
) -> None:
    """The bar comes as the last row, from transparent; Enter and Space on it fill the composer."""
    session = _harness("session").Session(playwright, page_url, "desktop")
    try:
        frames, _ = _follow_to_the_end(session, compact=True)
        bar = session.page.evaluate(SUGGESTED_NEXT_JS)
        used = []
        for key in ("Enter", "Space"):
            session.page.fill("#task-input", "")
            session.page.focus("#output > .followup-bar")
            session.key(key)
            used.append(session.page.evaluate(COMPOSER_TEXT_JS))
    finally:
        session.close()

    assert session.errors == []
    assert used == [["Add a test for the upgrade path", True]] * 2
    # It came with the end of the task, under every row the reader saw
    # (they glide to where the end puts them, see above), and it is
    # drawn from transparent to opaque without a step back.
    assert bar["last"]
    name = next(name for name, row in frames[-1]["rows"].items() if row["place"] == bar["place"])
    assert name not in frames[_end_frame(frames) - 1]["rows"]
    fade = [frame["rows"][name]["opacity"] for frame in frames if name in frame["rows"]]
    assert fade[0] < 1 and fade[-1] == 1 and fade == sorted(fade)


@pytest.mark.parametrize("profile", ["desktop", "phone"])
def test_the_trajectory_line_unfolded_while_its_steps_are_leaving_shows_them_in_the_flow(
    playwright: Any, page_url: str, profile: str
) -> None:
    """A press on the line within the fade of its steps: they are in the flow, and opaque."""
    scenarios = _harness("scenarios")
    session = _harness("session").Session(
        playwright, page_url, profile, storage=scenarios.FULL_TRANSCRIPT
    )
    try:
        _follow_to_the_fade(session)
        session.press_at(*scenarios.header_point(session, scenarios.TRAJECTORY, 0, False))
        session.page.wait_for_function(
            "() => window.__rows.some(frame => Object.keys(frame.steps).length)"
        )
        session.page.evaluate(RUN_THE_FADE_JS)
        session.wait(1000)
        frames = session.page.evaluate("() => window.__rows")
        behind = session.page.evaluate(LEFT_BEHIND_JS)
        steps = session.page.evaluate(STEPS_JS)
    finally:
        session.close()

    assert session.errors == []
    unfolded = next(index for index, frame in enumerate(frames) if frame["steps"])
    # The press came while the steps were leaving, and what was left
    # of their pictures went on fading over the steps.
    assert frames[unfolded - 1]["pictures"] and frames[unfolded]["pictures"]
    fade = [frame["pictures"][0]["opacity"] for frame in frames[unfolded:] if frame["pictures"]]
    assert fade == sorted(fade, reverse=True) and not frames[-1]["pictures"], fade
    # From the frame that shows the line unfolded on, the steps are
    # in the flow: none has a place or a width of its own, and none
    # fades out: each is opaque at once or gets there in steps.
    for frame in frames[unfolded:]:
        assert not any(step["placed"] for step in frame["steps"].values())
    for name in frames[-1]["steps"]:
        opacities = [
            frame["steps"][name]["opacity"] for frame in frames[unfolded:] if name in frame["steps"]
        ]
        assert opacities == sorted(opacities) and opacities[-1] == 1, (name, opacities)
    assert behind == {"pictures": 0, "placed": 0}
    # All the steps lie one under the other.
    assert len(steps) > 50
    assert all(below["top"] >= above["bottom"] - 1 for above, below in zip(steps, steps[1:]))


def test_a_chat_left_while_the_steps_of_its_task_are_leaving_comes_back_with_them_folded(
    playwright: Any, page_url: str
) -> None:
    """A phone's File card takes the chat's place within the fade: back, the steps are folded."""
    scenarios = _harness("scenarios")
    session = _harness("session").Session(
        playwright, page_url, "phone", storage=scenarios.FULL_TRANSCRIPT
    )
    try:
        _follow_to_the_fade(session)
        session.page.evaluate(OPEN_FILE_JS)
        session.page.wait_for_function("() => !document.querySelector('#output > .ev.rc')")
        session.page.evaluate(RUN_THE_FADE_JS)
        session.wait(600)
        session.page.evaluate(CLOSE_FILE_JS)
        session.page.wait_for_function("() => !!document.querySelector('#output > .ev.rc')")
        frames = session.page.evaluate("() => window.__rows")
        back = session.page.evaluate(LEFT_BEHIND_JS)
        folded = session.page.evaluate(STEPS_JS)
        # The header is back, but taps hit the page root until the File card
        # has finished fading into the chat (main.js blendPane).
        session.page.wait_for_function(scenarios.REVEALED_JS)
        session.press_at(*scenarios.header_point(session, scenarios.TRAJECTORY, 0, False))
        session.wait(600)
        behind = session.page.evaluate(LEFT_BEHIND_JS)
        steps = session.page.evaluate(STEPS_JS)
    finally:
        session.close()

    assert session.errors == []
    # The chat left the screen while the steps were leaving.
    end = _end_frame(frames)
    away = next(index for index in range(end, len(frames)) if not frames[index]["rows"])
    assert frames[away - 1]["pictures"]
    # Back on screen the steps are in the line as any others: none is
    # drawn or placed, and no picture of one is left.
    assert folded == [] and back == {"pictures": 0, "placed": 0}
    # The line unfolds to all of them, one under the other and opaque.
    assert behind == {"pictures": 0, "placed": 0}
    assert len(steps) > 50 and {step["opacity"] for step in steps} == {1}
    assert all(below["top"] >= above["bottom"] - 1 for above, below in zip(steps, steps[1:]))


# The scripted daemon lists the tab of its latest answer alone
# (daemon.js, tabsState), and the page closes a chat that a list of
# the daemon's tabs leaves out; the daemon lists every open tab.  From
# here on each list holds the tabs listed before it too, so that a
# chat left for another one stays open, as it does with the daemon.
KEEP_TABS_JS = """() => {
  const listed = new Map();
  const post = window.postMessage;
  window.postMessage = (event, origin) => {
    if (event.type === 'tabs_state') {
      for (const tab of event.tabs) listed.set(tab.tabId, tab);
      event = {...event, tabs: Array.from(listed.values())};
    }
    post.call(window, event, origin);
  };
}"""

# Count, from now on, how often the page reads the box of the
# transcript on screen or how far it is scrolled, and the animations
# it starts (window.__measured); every read and every animation is
# the browser's own.
MEASURED_JS = """() => {
  const output = document.getElementById('output');
  const measured = window.__measured = {reads: 0, animations: 0};
  for (const name of ['clientHeight', 'scrollHeight', 'scrollTop']) {
    const own = Object.getOwnPropertyDescriptor(Element.prototype, name);
    Object.defineProperty(output, name, {
      get() { measured.reads += 1; return own.get.call(this); },
      set: own.set,
    });
  }
  const rect = output.getBoundingClientRect;
  output.getBoundingClientRect = function () { measured.reads += 1; return rect.call(this); };
  const animate = Element.prototype.animate;
  Element.prototype.animate = function (...args) {
    measured.animations += 1;
    return animate.apply(this, args);
  };
}"""

# The end of the running task, as the daemon tells it to the task's tab.
TASK_ENDS_JS = """() => {
  const tabId = window.__daemon.posted.find(command => command.type === 'submit').tabId;
  const endTs = Date.now();
  window.postMessage({type: 'task_done', success: true, startTs: endTs - 5000, endTs,
    subagent: false, cron: false, chatId: 'chat-live', tabId}, '*');
  window.postMessage({type: 'followup_suggestion', text: 'Add a test', tabId}, '*');
  window.postMessage({type: 'status', running: false, tabId}, '*');
}"""


@pytest.mark.parametrize("reading", ["the task", "another chat", "another chat, scrolled up"])
def test_the_end_of_a_task_off_the_screen_measures_and_moves_nothing_of_the_chat_on_it(
    playwright: Any, page_url: str, reading: str
) -> None:
    """The end of a task reads and moves the transcript on screen only when it is the task's."""
    scenarios = _harness("scenarios")
    session = _harness("session").Session(
        playwright, page_url, "desktop", storage=scenarios.FULL_TRANSCRIPT
    )
    try:
        session.page.evaluate(KEEP_TABS_JS)
        scenarios.start_task(session, full=True, hold_at=150)
        session.page.wait_for_function("() => window.__daemon.sent >= 150", timeout=60000)
        if reading != "the task":
            scenarios.open_chat(session, scenarios.CHAT_B)
        if reading == "another chat, scrolled up":
            # The other chat's steps are unfolded and read from 600px down.
            session.press_at(*scenarios.header_point(session, scenarios.TRAJECTORY, 0, False))
            session.wait(600)
            session.scroll("#output", 600)
        session.wait(600)
        session.page.evaluate(MEASURED_JS)
        session.page.evaluate(TASK_ENDS_JS)
        session.wait(1000)
        measured = session.page.evaluate("() => window.__measured")
        if reading != "the task":
            # The notice of the task's end shows its chat, which has no result.
            session.press(".kiss-notification-action")
            session.page.wait_for_function("() => !document.querySelector('#output > .ev.rc')")
        transcript = session.page.evaluate(TRANSCRIPT_JS)
    finally:
        session.close()

    assert session.errors == []
    # The task is over where its reader finds it: its steps are folded into its Trajectory line.
    assert (transcript["folded"], transcript["steps"], transcript["running"]) == (1, 0, False)
    if reading == "the task":
        # The probes are live: the end of the task on screen is measured and shown as a move.
        assert measured["reads"] >= 3 and measured["animations"] > 0, measured
    else:
        assert measured == {"reads": 0, "animations": 0}


# How many events the daemon sends for the first two steps of its
# task: the second ends with the result of a Read call.
TWO_STEPS = 30

# The last events of a short task, as the daemon sends them after the
# model's last message: the call of `finish`, which closes it, and the
# result.  The result's card is tall enough to end below the view of a
# phone where it stands under the Live card and the line of the
# current event, and short enough to end in the view without them.
RESULT_HTML = "<h3>The modules</h3>" + "".join(
    f"<p>Part {part}: the settings module keeps its values in one table and every reader goes "
    "through a single function.</p>"
    for part in range(4)
)
LAST_EVENTS = [
    {
        "type": "tool_call", "name": "finish", "callId": "call-finish",
        "extras": {"success": "True", "is_continue": "False", "summary_in_html": RESULT_HTML},
    },
    {"type": "text_end"},
    {
        "type": "result", "text": "success: true", "summary": RESULT_HTML, "success": True,
        "is_continue": False, "total_tokens": 4243, "cost": "$0.0028", "cost_usd": 0.0028,
        "step_count": 3,
    },
]

# Have the page receive the last events of its task and, a frame
# later, the end of the task: the daemon stamps the result and the end
# a few milliseconds apart, and the page gets them in two frames that
# follow each other.
RESULT_THEN_END_JS = f"""events => {{
  ({STREAM_JS})(events);
  requestAnimationFrame(() => setTimeout({TASK_ENDS_JS}));
}}"""


def test_the_result_of_a_compact_task_takes_its_room_when_the_live_card_gives_it(
    playwright: Any, page_url: str
) -> None:
    """No frame shows the result under the Live card: the view is not scrolled there and back."""
    scenarios = _harness("scenarios")
    session = _harness("session").Session(playwright, page_url, "phone")
    try:
        session.begin()
        scenarios.start_task(session, full=False, hold_at=TWO_STEPS)
        session.phase("follow the stream", moves=scenarios.ROWS, follow=True)
        session.page.wait_for_function(
            f"() => window.__daemon.sent >= {TWO_STEPS}", timeout=60000
        )
        session.page.evaluate(STREAM_JS, LONG_MESSAGE)
        session.wait(600)
        session.page.evaluate(RECORD_ROWS_JS)
        session.wait(200)
        session.phase("task ends")
        session.page.evaluate(RESULT_THEN_END_JS, LAST_EVENTS)
        session.wait(1500)
        frames = session.page.evaluate("() => window.__rows")
        transcript = session.page.evaluate(TRANSCRIPT_JS)
        run = _harness("report").summarize(*session.end(False))
    finally:
        session.close()

    assert session.errors == []
    assert (transcript["folded"], transcript["steps"], transcript["result"]) == (1, 0, True)
    # The result (the tallest row of the task that is over) had no
    # room in the view under the rows of the running task.
    end = _end_frame(frames)
    running = frames[end - 2]
    card = max(row["height"] for row in frames[-1]["rows"].values())
    assert max(row["place"] + row["height"] for row in running["rows"].values()) + card > (
        running["view"]
    )
    # No frame shows the result in the compact view, beside the Live
    # card: the view ends in the frame that brings the result.
    assert [
        index for index, frame in enumerate(frames) if frame["result"] and frame["compact"]
    ] == []
    # The view is not scrolled to the end of a taller transcript and
    # back within five frames (it went from 0 to 47 and to 0 again),
    scrolls = [frame["scroll"] for frame in frames]
    assert [
        scrolls[index - 1 : index + 5] for index in range(1, len(scrolls))
        if scrolls[index] - scrolls[index - 1] > 2
        and min(scrolls[index + 1 : index + 5], default=scrolls[index]) < scrolls[index] - 2
    ] == []
    # and no row that is drawn opaque hops: where one moves by more
    # than 2px in a frame, that is a step of its glide.
    for name in sorted({name for frame in frames for name in frame["rows"]}):
        tops = [
            frame["rows"][name]["top"] for frame in frames
            if name in frame["rows"] and frame["rows"][name]["opacity"] == 1
        ]
        assert _hops(tops, 2) == [], (name, tops)
    assert run["numbers"]["jumps"] == 0, run["jumps"]


# Frame by frame, how far under its bubble's top edge the text of the
# transcript's newest bubble is drawn (window.__bubble).
RECORD_BUBBLE_JS = """() => {
  window.__bubble = [];
  const frame = () => {
    const bubbles = document.querySelectorAll('#output > .ev.task-panel, #output > .ev.user-msg');
    const bubble = bubbles[bubbles.length - 1];
    const text = bubble && bubble.querySelector('.task-panel-text');
    if (text && text.getClientRects().length) {
      window.__bubble.push({
        message: bubble.classList.contains('user-msg'),
        under: text.getBoundingClientRect().top - bubble.getBoundingClientRect().top,
      });
    }
    requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
}"""

# The daemon's echo of a message typed into the running task.
MESSAGE_JS = """() => window.postMessage({
  type: 'prompt', steer: true, text: 'And its tests', promptIds: ['message-1'], ts: Date.now(),
  tabId: window.__daemon.posted.find(command => command.type === 'submit').tabId,
}, '*')"""

# From how far below its place what a bubble says rises into it
# (main.css, bubble-rise), in px.
RISE_PX = 12

# Longer than a bubble takes to arrive.
ARRIVED_MS = 800


def _rise(session: Any, message: bool) -> float:
    """Return how far below its place the newest bubble's text was drawn since the last call.

    Args:
        session: The page, recorded by ``RECORD_BUBBLE_JS``.
        message: The bubble is a message's, not a task's.

    Returns:
        The largest distance, in px, from where the text is drawn now.
    """
    frames = [
        frame for frame in session.page.evaluate("() => window.__bubble.splice(0)")
        if frame["message"] == message
    ]
    return float(max(frame["under"] for frame in frames) - frames[-1]["under"])


@pytest.mark.parametrize("motion", ["no-preference", "reduce"])
@pytest.mark.parametrize("profile", ["desktop", "phone"])
def test_what_a_bubble_says_rises_into_it_only_when_it_was_just_sent(
    playwright: Any, page_url: str, profile: str, motion: str
) -> None:
    """A task or message just sent rises into its bubble; replayed or put back, it stands."""
    scenarios = _harness("scenarios")
    session = _harness("session").Session(
        playwright, page_url, profile, storage=scenarios.FULL_TRANSCRIPT
    )
    sent: dict[str, float] = {}
    drawn_again: dict[str, float] = {}
    try:
        session.page.emulate_media(reduced_motion=motion)
        session.page.evaluate(RECORD_BUBBLE_JS)
        # A task is sent; its stream waits after its first event.
        _bring_composer(session)
        session.press("#task-input")
        session.type(scenarios.PROMPT)
        session.page.evaluate("() => { window.__daemon.holdAt = 1; }")
        session.press("#send-btn")
        session.page.wait_for_function("() => window.__daemon.sent > 0")
        session.wait(ARRIVED_MS)
        sent["task"] = _rise(session, message=False)
        if not session.touch:
            # A message is sent to the running task (a phone reads a
            # running task in the compact view, which shows no message).
            session.page.evaluate(MESSAGE_JS)
            session.wait(ARRIVED_MS)
            sent["message"] = _rise(session, message=True)
        # A stored chat is replayed.
        scenarios.open_chat(session, scenarios.CHAT_A)
        drawn_again["replayed"] = _rise(session, message=False)
        if session.touch:
            # The chat leaves the screen for the File card and is put back.
            session.page.evaluate(OPEN_FILE_JS)
            session.page.wait_for_function("() => !document.querySelector('#output > .ev.rc')")
            session.wait(600)
            session.page.evaluate(CLOSE_FILE_JS)
            session.page.wait_for_function("() => !!document.querySelector('#output > .ev.rc')")
            session.wait(ARRIVED_MS)
            drawn_again["put back"] = _rise(session, message=False)
    finally:
        session.close()

    assert session.errors == []
    if motion == "reduce":
        assert max(sent.values()) < 1, sent
    else:
        # What was just sent starts RISE_PX below its place (the first
        # frame of a busy page may show it a little on its way).
        assert min(sent.values()) > RISE_PX / 2, sent
        assert max(sent.values()) < RISE_PX + 1, sent
    # What the page draws again stands where it stays.
    assert max(drawn_again.values()) < 1, drawn_again


@pytest.mark.parametrize("profile", ["desktop", "phone"])
def test_the_end_of_a_task_moves_nothing_under_a_reader_who_scrolled_up(
    playwright: Any, page_url: str, profile: str
) -> None:
    """The reader keeps the line; the steps stay unfolded until the chat has left the screen."""
    scenarios = _harness("scenarios")
    session = _harness("session").Session(
        playwright, page_url, profile, storage=scenarios.FULL_TRANSCRIPT
    )
    try:
        scenarios.stream_scrolled_up(session)
        transcript = session.page.evaluate(TRANSCRIPT_JS)
        run = _harness("report").summarize(*session.end(False))
        back = transcript
        if session.touch:
            # The chat leaves the screen for the File card and comes back.
            session.page.evaluate(OPEN_FILE_JS)
            session.page.wait_for_function("() => !document.querySelector('#output > .ev.rc')")
            session.page.evaluate(CLOSE_FILE_JS)
            session.page.wait_for_function("() => !!document.querySelector('#output > .ev.rc')")
            back = session.page.evaluate(TRANSCRIPT_JS)
    finally:
        session.close()

    assert session.errors == []
    assert run["numbers"]["line_frames"] == 0, run["lines"]
    assert run["numbers"]["jumps"] == 0, run["jumps"]
    assert not transcript["running"]
    # The steps are where they were, the result is below them and the button says so.
    assert transcript["trajectories"] == 0 and transcript["steps"] > 50
    assert transcript["result"] and transcript["newOutput"]
    # A desktop's file opens beside the chat; a phone's takes its place, and
    # off the screen the steps folded into the task's Trajectory line.
    if session.touch:
        assert (back["folded"], back["steps"], back["result"]) == (1, 0, True)


# The answer to a question asked while the task runs, taller than a
# phone's view.  The compact view draws it above the Live card, which
# the transcript holds before it.
ANSWER = [{
    "type": "ask_answer", "question": "What changes?", "success": True,
    "text": "".join(
        f"<p>Line {line} of the answer says what the task changes.</p>" for line in range(38)
    ),
}]

# Frame by frame, the top of the paragraph that the reader has a third
# of the way down the transcript's view now (window.__line).  The
# harness's own probe of a reader's line looks at that point in every
# frame, and the composer that comes back at the end of a phone's task
# moves the point with the view's lower edge.
RECORD_LINE_JS = """() => {
  const view = document.querySelector('#output').getBoundingClientRect();
  const caret = document.caretPositionFromPoint(
    view.left + view.width * 0.3, view.top + view.height * 0.35);
  const line = document.createRange();
  line.selectNodeContents(caret.offsetNode);
  window.__line = [];
  const frame = () => {
    window.__line.push(line.getBoundingClientRect().top);
    requestAnimationFrame(frame);
  };
  frame();
  return caret.offsetNode.data;
}"""


def test_the_end_of_the_compact_view_moves_nothing_under_a_reader_of_an_answer(
    playwright: Any, page_url: str
) -> None:
    """The reader of an `/ask` answer keeps their line when the task's result ends the view."""
    scenarios = _harness("scenarios")
    session = _harness("session").Session(playwright, page_url, "phone")
    try:
        scenarios.start_task(session, full=False, hold_at=scenarios.BEFORE_RESULT)
        session.page.wait_for_function(
            f"() => window.__daemon.sent >= {scenarios.BEFORE_RESULT}", timeout=60000
        )
        session.page.evaluate(STREAM_JS, ANSWER)
        session.wait(scenarios.SETTLE_MS)
        session.scroll("#output", -600)
        session.wait(scenarios.AFTER_INPUT_MS)
        answer = session.box("#output > .compact-answer")
        view = session.box("#output")
        session.begin()
        line = session.page.evaluate(RECORD_LINE_JS)
        scenarios.end_task(session, reader=False, events=scenarios.BEFORE_RESULT)
        tops = session.page.evaluate("() => window.__line")
        transcript = session.page.evaluate(TRANSCRIPT_JS)
        run = _harness("report").summarize(*session.end(False))
    finally:
        session.close()

    assert session.errors == []
    # The reader was inside the answer: it began above the view and ended below it.
    assert answer[1] < view[1] and answer[1] + answer[3] > view[1] + view[3]
    assert "of the answer says" in line
    # The task is over, its result is below the answer and the button says so.
    assert not transcript["running"]
    assert transcript["result"] and transcript["newOutput"]
    # The line stayed where it was read in every frame (it went down 489px
    # with the Live card, the row that the page held for this reader).
    assert max(tops) - min(tops) < 1, sorted(set(tops))
    assert run["numbers"]["jumps"] == 0, run["jumps"]


@pytest.mark.parametrize("profile", ["desktop", "phone"])
def test_the_loading_line_of_a_neighbouring_task_takes_no_room(
    playwright: Any, page_url: str, profile: str
) -> None:
    """The line comes over a transcript that starts to scroll and leaves: no panel moves for it."""
    scenarios = _harness("scenarios")
    session = _harness("session").Session(
        playwright, page_url, profile, storage=scenarios.FULL_TRANSCRIPT
    )
    try:
        session.begin()
        session.page.evaluate(WATCH_LOADER_JS)
        scenarios.start_task(session, full=True)
        session.page.wait_for_function("() => window.__loader.length >= 2", timeout=60000)
        log = session.page.evaluate("() => window.__loader")
    finally:
        session.close()

    assert session.errors == []
    assert [entry["kind"] for entry in log] == ["came", "left"]
    came, left = log
    assert came["room"] == 0
    assert came["panel"] == left["panel"]


def test_the_new_output_button_takes_no_room_from_the_transcript(
    playwright: Any, page_url: str
) -> None:
    """On a phone the transcript ends where it did while the button is up and after it left."""
    scenarios = _harness("scenarios")
    session = _harness("session").Session(
        playwright, page_url, "phone", storage=scenarios.FULL_TRANSCRIPT
    )
    button = "document.querySelector('.new-output-btn')"
    try:
        session.begin()
        scenarios.start_task(session, full=True, hold_at=150)
        session.page.wait_for_function("() => window.__daemon.sent >= 150", timeout=60000)
        session.wait(scenarios.SETTLE_MS)
        session.page.evaluate(RECORD_EDGE_JS)
        # The reader scrolls up, output arrives below, and the button takes them to it.
        session.scroll("#output", -600)
        session.daemon("release", 300)
        session.page.wait_for_function(f"() => !{button}.hidden", timeout=60000)
        session.wait(300)
        session.press(".new-output-btn")
        session.page.wait_for_function(f"() => {button}.hidden")
        session.wait(300)
        frames = session.page.evaluate("() => window.__edge")
    finally:
        session.close()

    assert session.errors == []
    assert [frames[0]["up"], frames[-1]["up"]] == [False, False]
    assert any(frame["up"] for frame in frames)
    assert len({frame["bottom"] for frame in frames}) == 1


# The "New output" button as a pointer meets it: its drawn box, the size of its text, and
# on the lines through its middle, down and across, the first and the last point that are
# the button's (every quarter pixel; `gaps` counts the points between them that are not).
BUTTON_REACH_JS = """() => {
  const button = document.querySelector('.new-output-btn');
  const box = button.getBoundingClientRect();
  const middle = [box.left + box.width / 2, box.top + box.height / 2];
  const reach = (from, to, point) => {
    const hits = [];
    for (let at = from; at <= to; at += 0.25) {
      if (document.elementFromPoint(...point(at)) === button) hits.push(at);
    }
    const [first, last] = [hits[0], hits[hits.length - 1]];
    return {first, last, gaps: (last - first) * 4 + 1 - hits.length};
  };
  return {
    x: middle[0], top: box.top, bottom: box.bottom, left: box.left, right: box.right,
    text: parseFloat(getComputedStyle(button).fontSize),
    down: reach(box.top - 60, box.bottom + 60, at => [middle[0], at]),
    across: reach(box.left - 60, box.right + 60, at => [at, middle[1]]),
  };
}"""


@pytest.mark.parametrize("profile", ["desktop", "phone"])
def test_the_new_output_button_takes_a_finger_over_44px_and_nothing_of_the_composer(
    playwright: Any, page_url: str, profile: str
) -> None:
    """A finger has 44px of it, all that it gains above its drawn box; a mouse has that box."""
    scenarios = _harness("scenarios")
    session = _harness("session").Session(
        playwright, page_url, profile, storage=scenarios.FULL_TRANSCRIPT
    )
    button = "document.querySelector('.new-output-btn')"
    try:
        scenarios.start_task(session, full=True, hold_at=150)
        session.page.wait_for_function("() => window.__daemon.sent >= 150", timeout=60000)
        session.wait(scenarios.SETTLE_MS)
        session.scroll("#output", -600)
        session.daemon("release", 300)
        session.page.wait_for_function(f"() => !{button}.hidden", timeout=60000)
        session.wait(300)
        reach = session.page.evaluate(BUTTON_REACH_JS)
        if session.touch:
            # A finger comes down 15px over the pill.
            session.press_at(reach["x"], reach["top"] - 15)
            session.wait(300)
        pressed = session.page.evaluate(f"() => {button}.hidden")
    finally:
        session.close()

    assert session.errors == []
    down, across = reach["down"], reach["across"]
    # The pill is drawn twice its text's size high, whatever takes its presses.
    assert abs(reach["bottom"] - reach["top"] - 2 * reach["text"]) < 0.5
    assert (down["gaps"], across["gaps"]) == (0, 0)
    # Its sides and its foot are where its presses end (the browser tells an edge a pixel
    # early at most): the composer's begin under it.  A finger has 44px upwards from there.
    assert abs(across["first"] - reach["left"]) <= 1 and abs(across["last"] - reach["right"]) <= 1
    assert abs(down["last"] - reach["bottom"]) <= 1
    if session.touch:
        assert 44 <= down["last"] - down["first"] + 0.25 <= 46
    else:
        assert abs(down["first"] - reach["top"]) <= 1
    assert pressed == session.touch


@pytest.mark.parametrize("profile", ["desktop", "phone"])
def test_the_time_line_of_a_message_being_written_is_out_of_the_way_of_its_text(
    playwright: Any, page_url: str, profile: str
) -> None:
    """The header's line tells the running time; the time line comes at the end, in its own row."""
    scenarios = _harness("scenarios")
    session = _harness("session").Session(
        playwright, page_url, profile, storage=scenarios.FULL_TRANSCRIPT
    )
    try:
        session.begin()
        scenarios.start_task(session, full=True, hold_at=1)
        session.phase("follow the stream", moves=scenarios.ROWS, follow=True)
        session.page.evaluate(RECORD_TIME_LINES_JS)
        # The third message waits half written for longer than a second,
        # then written (its thinking folds), and then its tool call closes it.
        for event, wait_ms in ((HALF_WRITTEN, 1500), (WRITTEN, scenarios.SETTLE_MS), (CLOSED, 600)):
            session.daemon("release", event)
            session.page.wait_for_function(f"() => window.__daemon.sent >= {event}", timeout=60000)
            session.wait(wait_ms)
        frames = session.page.evaluate("() => window.__timeLines")
        fades = session.page.evaluate("() => window.__fades")
        raw = session.end(False)[0]
    finally:
        session.close()

    assert session.errors == []
    message = [frame[2] for frame in frames if len(frame) > 2]
    writing = [frame for frame in message if frame["writing"]]
    closed = [frame for frame in message if not frame["writing"]]
    # The text grew by lines while the message was written, and the row
    # under it went down with it.
    assert len({frame["row"] for frame in writing}) > 2
    # A time line that is drawn stays in its row: no line of text pushes it.
    assert len({frame["row"] for frame in message if frame["drawn"]}) == 1
    # Meanwhile the header's line tells the time the message has taken
    # so far, the figure of the time line, and goes on counting.
    assert all(frame["head"] == f'"{frame["elapsed"]}"' for frame in writing)
    assert len({frame["head"] for frame in writing}) > 1
    assert not writing[-1]["elapsed"].endswith("ms")
    # The closed message says its time under its text alone: the time
    # line is drawn in the row it had, in a panel as tall as it was,
    # and it faded in.
    assert closed and all(frame["drawn"] and frame["head"] == "none" for frame in closed)
    assert (closed[0]["row"], closed[0]["height"]) == (writing[-1]["row"], writing[-1]["height"])
    assert 2 in fades
    # The browser saw no time line shift, nothing jumped, and the reader
    # at the newest line was there in every frame.
    shifted = [source["element"] for shift in raw["shifts"] for source in shift["sources"]]
    assert [element for element in shifted if "panel-time" in element] == []
    assert [move for move in raw["moves"] if move["phase"] == "follow the stream"] == []
    assert raw["follow"]["gap_frames"] == 0


# Have the page receive what a file holds, as its daemon sends it: the
# file opens in the content pane.
FILE_JS = """() => window.postMessage({
  type: 'fileContent', path: '/ws/notes.md', name: 'notes.md', content: '# notes', version: 'v1',
}, '*')"""


@pytest.mark.parametrize("covered", [False, True])
def test_the_step_that_ends_a_message_styles_the_line_of_the_message_not_its_text(
    playwright: Any, page_url: str, covered: bool
) -> None:
    """No style update of the step that ends a long message styles what the message holds.

    Nor where a file fills the window over the chat, the side panel beside it (*covered*):
    what lays that pane out and hides the panes' grips looks at the pane's siblings and no
    further (a ``:has()`` on the panes' grid would style the page again at every step).
    """
    scenarios = _harness("scenarios")
    session = _harness("session").Session(
        playwright, page_url, "desktop", storage=scenarios.FULL_TRANSCRIPT
    )
    try:
        # A task is sent; its stream waits after its first event, and
        # the long message is written instead.
        session.press("#task-input")
        session.type(scenarios.PROMPT)
        session.page.evaluate("() => { window.__daemon.holdAt = 1; }")
        session.press("#send-btn")
        session.page.wait_for_function("() => window.__daemon.sent > 0")
        session.page.evaluate(STREAM_JS, LONG_MESSAGE)
        if covered:
            session.page.evaluate(FILE_JS)
            session.page.click("#content-tab-bar > .kiss-expand-btn")
            session.page.wait_for_selector("#content-pane.kiss-expanded", state="attached")
        session.wait(scenarios.SETTLE_MS)
        held = session.page.evaluate(WRITING_JS)
        session.browser.start_tracing(page=session.page, categories=["-*", "devtools.timeline"])
        session.page.evaluate(STREAM_JS, NEXT_STEP)
        session.wait(400)
        events = json.loads(session.browser.stop_tracing())["traceEvents"]
        still_written = session.page.evaluate(WRITING_JS)
        beside = session.page.evaluate(
            "() => document.querySelector('#meta-panel').getBoundingClientRect().left"
            " - document.querySelector('#content-pane').getBoundingClientRect().right"
        )
    finally:
        session.close()

    # (An update that the end of the record cut in two has no count:
    # the file's editor styles its cursor all the while.)
    styled = [
        event["args"]["elementCount"]
        for event in events
        if event["name"] == "UpdateLayoutTree" and "elementCount" in event["args"]
    ]
    assert session.errors == []
    # The message held its table, and the step ended it.
    assert held > 4 * MESSAGE_ROWS and held > 2 * STYLED_AT_A_STEP
    assert still_written == 0
    assert styled and max(styled) <= STYLED_AT_A_STEP, (held, sorted(styled)[-5:])
    # The side panel begins where the file ends, its handle between them.
    assert (0 < beside <= 8) == covered, beside


def test_a_row_put_before_the_rows_of_a_transcript_styles_its_neighbours_not_the_transcript(
    playwright: Any, page_url: str
) -> None:
    """A row that comes before a transcript's rows, or goes, has no update style them all."""
    scenarios = _harness("scenarios")
    session = _harness("session").Session(
        playwright, page_url, "desktop", storage=scenarios.FULL_TRANSCRIPT
    )
    try:
        # A task is sent; its stream waits after its first event, and
        # a long message and the step after it are written instead:
        # two steps on the rail, one below the other.
        session.press("#task-input")
        session.type(scenarios.PROMPT)
        session.page.evaluate("() => { window.__daemon.holdAt = 1; }")
        session.press("#send-btn")
        session.page.wait_for_function("() => window.__daemon.sent > 0")
        session.page.evaluate(STREAM_JS, LONG_MESSAGE + NEXT_STEP)
        session.wait(scenarios.SETTLE_MS)
        held = session.page.evaluate(
            "() => Array.from(document.querySelectorAll('#output *'))"
            ".filter(element => element.getClientRects().length).length"
        )
        steps = session.page.evaluate(
            "() => document.querySelectorAll('#output > :is(.tc, .llm-panel)').length"
        )
        session.browser.start_tracing(page=session.page, categories=["-*", "devtools.timeline"])
        session.page.evaluate(FIRST_ROW_JS, True)
        session.wait(300)
        session.page.evaluate(FIRST_ROW_JS, False)
        session.wait(300)
        events = json.loads(session.browser.stop_tracing())["traceEvents"]
    finally:
        session.close()

    styled = [
        event["args"]["elementCount"] for event in events if event["name"] == "UpdateLayoutTree"
    ]
    assert session.errors == []
    assert steps >= 2 and held > 4 * MESSAGE_ROWS and held > 2 * STYLED_AT_A_STEP
    assert styled and max(styled) <= STYLED_AT_A_STEP, (held, sorted(styled)[-5:])


# Hide the pinned prompt and show it again (or the reverse), the
# page's style brought up to date after each change.
PIN_HIDDEN_JS = """() => {
  const pinned = document.querySelector('.sticky-task');
  const row = document.querySelector('#output').lastElementChild;
  for (const hidden of [!pinned.hidden, pinned.hidden]) {
    pinned.hidden = hidden;
    void getComputedStyle(row).color;
  }
}"""


def test_the_pinned_prompt_that_comes_or_goes_styles_itself_not_the_page(
    playwright: Any, page_url: str
) -> None:
    """Once a task has run in a long chat, hiding or showing the pinned prompt styles few elements.

    A selector with ``:has()`` in a compound that names no class or id
    is matched against the page's own boxes when a task ends, and one
    whose subject names none either has every such box style all it
    holds whenever an attribute that some ``:has()`` reads changes
    under it: ``hidden`` of the pinned prompt, at each scroll event.
    On a phone, where the page was measured to do so.
    """
    scenarios = _harness("scenarios")
    session = _harness("session").Session(
        playwright, page_url, "phone", storage=scenarios.FULL_TRANSCRIPT
    )
    try:
        _open_long_chat(session, at_end=True)
        _bring_composer(session)
        session.press("#task-input")
        session.type(scenarios.PROMPT)
        session.press("#send-btn")
        session.page.wait_for_function("() => window.__daemon.done", timeout=60000)
        session.wait(1500)
        held = session.page.evaluate("() => document.querySelectorAll('#app *').length")
        session.browser.start_tracing(page=session.page, categories=["-*", "devtools.timeline"])
        session.page.evaluate(PIN_HIDDEN_JS)
        events = json.loads(session.browser.stop_tracing())["traceEvents"]
    finally:
        session.close()

    styled = [
        event["args"]["elementCount"] for event in events if event["name"] == "UpdateLayoutTree"
    ]
    assert session.errors == []
    assert held > 4 * STYLED_AT_A_STEP
    assert styled and max(styled) <= STYLED_AT_A_STEP, (held, sorted(styled)[-5:])


def test_the_events_of_a_stream_leave_the_held_task_text_as_it_was_measured(
    playwright: Any, page_url: str
) -> None:
    """No event of a stream under the sticky task prompt has the page measure the prompt anew."""
    scenarios = _harness("scenarios")
    session = _harness("session").Session(
        playwright, page_url, "desktop", storage=scenarios.FULL_TRANSCRIPT
    )
    try:
        session.begin()
        scenarios.start_task(session, full=True, hold_at=HELD_FROM)
        session.phase("follow the stream", moves=scenarios.ROWS, follow=True)
        session.page.wait_for_function(f"() => window.__daemon.sent >= {HELD_FROM}", timeout=60000)
        session.wait(scenarios.SETTLE_MS)
        held = session.page.evaluate(HELD_TEXT_JS)
        session.browser.start_tracing(page=session.page, categories=["-*", "devtools.timeline"])
        session.daemon("release", HELD_TO)
        session.page.wait_for_function(f"() => window.__daemon.sent >= {HELD_TO}", timeout=60000)
        session.wait(200)
        events = json.loads(session.browser.stop_tracing())["traceEvents"]
        still_held = session.page.evaluate(HELD_TEXT_JS)
    finally:
        session.close()

    updates = [event for event in events if event["name"] == "UpdateLayoutTree"]
    assert session.errors == []
    # The task's text was held at the top of the chat from the first
    # counted event to the last.
    assert held == still_held == scenarios.PROMPT
    assert len(updates) <= UPDATES_PER_EVENT * (HELD_TO - HELD_FROM), len(updates)


def test_the_glow_of_the_composer_comes_and_goes_without_a_layout(
    playwright: Any, page_url: str
) -> None:
    """The focus that leaves the composer, or comes back, fades its glow and lays nothing out."""
    scenarios = _harness("scenarios")
    session = _harness("session").Session(
        playwright, page_url, "desktop", storage=scenarios.FULL_TRANSCRIPT
    )
    try:
        session.wait(scenarios.SETTLE_MS)
        fade_ms = session.page.evaluate(SLOW_MS_JS) + LATE_MS
        session.page.evaluate(FOCUS_JS, "focus")
        session.wait(fade_ms)
        turns = []
        for move in ("blur", "focus") * FOCUS_TURNS:
            before = session.work()["layouts"]
            session.page.evaluate(FOCUS_JS, move)
            session.wait(fade_ms)
            layouts = session.work()["layouts"] - before
            turns.append((move, session.page.evaluate(GLOW_JS), layouts))
    finally:
        session.close()

    assert session.errors == []
    # The glow went out with the focus and came back with it.
    assert [turn[:2] for turn in turns] == [("blur", 0), ("focus", 1)] * FOCUS_TURNS
    assert [turn[2] for turn in turns] == [0] * len(turns), turns


# Ten rounds of: a change that needs a layout, a change of the body's own style, a read of the
# body's computed style, the first change put back and laid out.
STALE_READS = 10
STALE_READS_JS = """rounds => {
  const box = document.querySelector('#input-container');
  for (let round = 0; round < rounds; round++) {
    box.style.marginLeft = (round + 1) + 'px';
    document.body.style.outlineColor = round % 2 ? 'red' : 'blue';
    getComputedStyle(document.body).backgroundColor;
    box.style.marginLeft = '0px';
    void box.offsetHeight;
  }
}"""


@pytest.mark.parametrize("profile", ["desktop", "phone"])
def test_a_read_of_a_computed_style_lays_nothing_out(
    playwright: Any, page_url: str, profile: str
) -> None:
    """Once Chromium has styled an element that a container query asks
    about, it lays the page out before it answers any read of a
    computed style, for as long as the page lives, and ``main.js``
    reads many.  Nothing that every load shows (the welcome page, the
    composer, the Chats list, the sidebars with their sections folded)
    stands under such a query: each read after a change that needs a
    layout costs the layout that puts the change back and no other."""
    session = _harness("session").Session(playwright, page_url, profile)
    try:
        session.wait(_harness("scenarios").SETTLE_MS)
        starters = session.page.locator("#welcome .welcome-chip:visible").count()
        session.page.evaluate("() => void document.body.offsetHeight")
        before = session.work()["layouts"]
        session.page.evaluate(STALE_READS_JS, STALE_READS)
        layouts = session.work()["layouts"] - before
    finally:
        session.close()

    assert session.errors == []
    assert starters == 6
    # A read that lays out doubles the count.
    assert STALE_READS <= layouts <= STALE_READS + 2, layouts


def _open_long_chat(session: Any, at_end: bool) -> None:
    """Open a finished chat with its steps unfolded, its reader at the newest line or above it."""
    scenarios = _harness("scenarios")
    scenarios.open_chat(session, scenarios.CHAT_A)
    session.press_at(*scenarios.header_point(session, scenarios.TRAJECTORY, 0, False))
    session.wait(600)
    if at_end:
        session.page.evaluate(SCROLL_TO_END_JS)
    else:
        session.scroll("#output", 600)
    session.wait(scenarios.AFTER_INPUT_MS)


def _open_panel(session: Any, panel: str) -> None:
    """Open *panel* (a key of ``PANELS``) the way its user, or the daemon, does."""
    scenarios = _harness("scenarios")
    if panel == "settings":
        if session.touch:
            scenarios.turn_card(session, "chats", scenarios.SLOW_DRAG, True)
            session.phase("open the settings")
        session.press("#settings-row")
    elif panel == "promptlets":
        session.press("#more-btn")
        session.wait(300)
        session.press("#tricks-btn")
    elif panel == "folder dialog":
        # "Choose ..." is the last entry in the list of the top
        # strip's working directory; the daemon's answer finds the
        # dialog on its way open.
        session.press("#chat-workdir-wrap > .strip-select-btn")
        session.wait(300)
        session.press("#chat-workdir-list > .search-select-item:last-child")
        session.wait(60)
        session.page.evaluate(ANSWER_FOLDERS_JS)
    else:
        event = SIGNIN_EVENT if panel == "sign-in" else TIPS_EVENT
        session.page.evaluate("event => window.postMessage(event, '*')", event)


def _close_panel(session: Any, panel: str) -> None:
    """Close *panel* (a key of ``PANELS``) with its own button."""
    buttons = {
        "settings": "#settings-panel-close",
        "promptlets": "#tricks-panel-close",
        "sign-in": "#signin-modal-later",
        "folder dialog": "#folder-picker .folder-picker-close",
    }
    if panel in buttons:
        session.press(buttons[panel])
    else:
        # The button of the tips is in their shadow tree.
        session.page.locator("kiss-tips-panel .tips-close").click()


def _push(frames: list[dict[str, Any]], edge: str) -> tuple[float, float]:
    """Return how far the *edge* of the transcript went over *frames*, and for how long it moved.

    The time runs from the last frame that showed the edge at rest to
    the last frame that showed it somewhere else than the frame before,
    by the clock of the page's animations (``clock``).  The frame at
    rest lays the change out, and a busy machine takes long over it:
    the time of day at which a recorder sees that frame is that much
    later than the frame's own, and a move timed from there comes out
    shorter than the page made it.
    """
    moved = [
        index for index in range(1, len(frames))
        if abs(frames[index][edge] - frames[index - 1][edge]) > 0.5
    ]
    travel = abs(frames[-1][edge] - frames[0][edge])
    return travel, (frames[moved[-1]]["clock"] - frames[moved[0] - 1]["clock"] if moved else 0.0)


@pytest.mark.parametrize("profile", ["desktop", "phone"])
@pytest.mark.parametrize("panel", sorted(PANELS))
def test_a_panel_in_the_flow_of_the_chat_takes_and_gives_its_room_in_steps(
    playwright: Any, page_url: str, profile: str, panel: str
) -> None:
    """The transcript is pushed and comes back in steps; its reader stays at the newest line."""
    scenarios = _harness("scenarios")
    selector, edge = PANELS[panel]
    session = _harness("session").Session(
        playwright, page_url, profile, storage=scenarios.FULL_TRANSCRIPT
    )
    try:
        _open_long_chat(session, at_end=True)
        if panel in ("promptlets", "folder dialog"):
            # Their buttons are the composer's, which a phone folds
            # away when a chat comes on screen.
            _bring_composer(session)
        session.page.evaluate(TIPS_ON_JS)
        session.begin()
        session.page.evaluate(RECORD_COLUMN_JS)
        session.phase(f"open the {panel}")
        _open_panel(session, panel)
        session.wait(700)
        opened = session.page.evaluate(PANEL_JS, selector)
        session.phase(f"close the {panel}")
        mark = session.page.evaluate("() => window.__column.length")
        _close_panel(session, panel)
        leaving = session.page.evaluate(PANEL_JS, selector)
        session.wait(700)
        closed = session.page.evaluate(PANEL_JS, selector)
        frames = session.page.evaluate("() => window.__column")
        run = _harness("report").summarize(*session.end(False))
    finally:
        session.close()

    assert session.errors == []
    assert opened == {"drawn": True, "reachable": True}
    assert closed == {"drawn": False, "reachable": False}
    # The tips leave the page when they close.  Every other panel is
    # seen leaving, and is out of reach from the press on.
    if panel != "tips":
        assert leaving == {"drawn": True, "reachable": False}
    for part in (frames[:mark], frames[mark:]):
        travel, lasted = _push(part, edge)
        assert travel > 40, (travel, lasted)
        assert lasted >= FOLLOWABLE_MS, (travel, lasted)
    assert max(frame["gap"] for frame in frames) <= 1
    assert run["numbers"]["jumps"] == 0, run["jumps"]


@pytest.mark.parametrize("profile", ["desktop", "phone"])
def test_a_panel_in_the_flow_of_the_chat_leaves_a_reader_who_scrolled_up_where_they_are(
    playwright: Any, page_url: str, profile: str
) -> None:
    """The settings push the lines the reader sees in steps and never scroll the transcript."""
    scenarios = _harness("scenarios")
    session = _harness("session").Session(
        playwright, page_url, profile, storage=scenarios.FULL_TRANSCRIPT
    )
    try:
        _open_long_chat(session, at_end=False)
        session.begin()
        _open_panel(session, "settings")
        session.wait(300)
        session.page.evaluate(RECORD_COLUMN_JS)
        session.wait(400)
        session.phase("close the settings")
        _close_panel(session, "settings")
        session.wait(700)
        frames = session.page.evaluate("() => window.__column")
        run = _harness("report").summarize(*session.end(False))
    finally:
        session.close()

    assert session.errors == []
    assert frames[0]["scrollTop"] > 0
    assert {frame["scrollTop"] for frame in frames} == {frames[0]["scrollTop"]}
    travel, lasted = _push(frames, "top")
    assert travel > 40 and lasted >= FOLLOWABLE_MS, (travel, lasted)
    assert run["numbers"]["jumps"] == 0, run["jumps"]


@pytest.mark.parametrize("profile", ["desktop", "phone"])
def test_a_panel_closed_on_its_way_open_and_opened_again_turns_round_where_it_is_seen(
    playwright: Any, page_url: str, profile: str
) -> None:
    """The settings, closed and opened again in quick presses, move in steps and end open."""
    scenarios = _harness("scenarios")
    session = _harness("session").Session(
        playwright, page_url, profile, storage=scenarios.FULL_TRANSCRIPT
    )
    try:
        _open_long_chat(session, at_end=True)
        session.begin()
        session.page.evaluate(RECORD_PANEL_JS, "#settings-panel")
        _open_panel(session, "settings")
        session.wait(QUICK_MS)
        _close_panel(session, "settings")
        session.wait(QUICK_MS)
        _open_panel(session, "settings")
        session.wait(900)
        panel = session.page.evaluate(PANEL_JS, "#settings-panel")
        rows = session.page.evaluate(ROWS_AT_REST_JS)
        frames = session.page.evaluate("() => window.__panel")
        run = _harness("report").summarize(*session.end(False))
    finally:
        session.close()

    assert session.errors == []
    # How much room the settings have over the transcript, frame by frame.
    room = [frame["top"] - frames[0]["top"] for frame in frames]
    closed = next(index for index, frame in enumerate(frames) if frame["leaving"])
    again = next(index for index in range(closed, len(frames)) if not frames[index]["leaving"])
    # The press that closed the settings found them on their way open,
    # with a part of their room.
    assert 1 < room[closed] < frames[closed]["height"] - 1
    # The press that opened them again found them on their way closed
    # on the desktop, whose Settings row stays under the pointer.  A
    # phone's is on the Chats card: the settings were gone when the
    # finger had turned to it.
    assert (room[again] > 1) == (profile == "desktop")
    assert room[again] < room[closed] - 1
    # Whatever a press found, the transcript went on from where it was
    # seen, in steps, with its reader at the newest line; the settings
    # were out of reach while they left, and at no other time.
    assert _hops([frame["top"] for frame in frames]) == []
    assert max(frame["gap"] for frame in frames) <= 1
    assert [index for index, frame in enumerate(frames) if frame["inert"] != frame["leaving"]] == []
    assert run["numbers"]["jumps"] == 0, run["jumps"]
    # They end open, with all their room; nothing of the column is
    # left marked, out of reach or held.
    assert panel == {"drawn": True, "reachable": True}
    assert abs(room[-1] - frames[-1]["height"]) <= 1
    assert rows == {"leaving": 0, "inert": 0, "held": 0}


def _load_again(session: Any, cached: bool) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """Load the page of *session* again, recorded frame by frame (``RECORD_LOAD_JS``).

    The recording ends 600 ms after the daemon has sent its answers and the
    Chats list of a desktop has drawn a chat.

    Args:
        session: An open page whose browser context records its loads.
        cached: Whether the load finds the rows of the Chats list that the visit so far kept.

    Returns:
        The frames of the load, and when the daemon's first answer of each kind arrived.
    """
    page = session.page
    if not cached:
        page.evaluate(FORGET_CHATS_JS)
    page.reload(wait_until="load")
    page.wait_for_function("() => window.__daemon && window.__daemon.booted")
    if not session.touch:
        page.wait_for_function("() => window.__load.some(frame => frame.chat)", timeout=15000)
    page.wait_for_timeout(600)
    frames, arrived = page.evaluate("() => [window.__load, window.__arrived]")
    return frames, arrived


def _keep_chats_without_projects(page: Any) -> None:
    """Have *page* keep the rows of its Chats list as a daemon without projects lists them.

    The daemon's last project is deleted; at its news of a task the page lists
    its chats again, with no project panel over them, and keeps their rows.
    """
    page.evaluate(FORGET_CHATS_JS)
    page.evaluate(NO_PROJECTS_JS)
    page.wait_for_function(KEPT_CHATS_JS)
    assert page.locator("#history-list .history-project").count() == 0


@pytest.mark.parametrize("visit", ["first", "return", "legacy", "projectless"])
def test_the_first_chat_of_the_list_is_drawn_once_under_the_projects_and_stays(
    playwright: Any, page_url: str, visit: str
) -> None:
    """From its first draw until 500 ms after the projects arrived the first chat never moves.

    Whatever the visit before left: nothing (``first``), rows under the project
    panels (``return``), rows as an older page kept them (``legacy``), or the
    rows of a daemon that had no project then (``projectless``).
    """
    session = _harness("session").Session(playwright, page_url, "desktop")
    try:
        if visit == "legacy":
            session.page.evaluate(OLD_CHATS_JS)
        if visit == "projectless":
            _keep_chats_without_projects(session.page)
        session.context.add_init_script(PACE_PROJECTS_JS)
        session.context.add_init_script(RECORD_LOAD_JS)
        frames, arrived = _load_again(session, cached=visit != "first")
    finally:
        session.close()

    assert session.errors == []
    assert frames[-1]["t"] >= arrived["projects"] + 500
    drawn = [frame for frame in frames if frame["chat"]]
    # The list is first drawn with its Projects section, and no frame
    # shows another chat first or the same chat somewhere else.
    assert drawn[0]["projects"] == 3
    assert {tuple(frame["chat"]) for frame in drawn} == {tuple(drawn[0]["chat"])}


def test_the_chats_are_listed_when_the_daemon_never_lists_its_projects(
    playwright: Any, page_url: str
) -> None:
    """The rows a visit kept wait for the projects, and the chats for nothing."""
    session = _harness("session").Session(playwright, page_url, "desktop")
    try:
        session.context.add_init_script(RECORD_LOAD_JS)
        session.context.add_init_script(DROP_PROJECTS_JS)
        frames, arrived = _load_again(session, cached=True)
    finally:
        session.close()

    assert session.errors == []
    drawn = [frame for frame in frames if frame["chat"]]
    assert {frame["projects"] for frame in drawn} == {0}
    assert {tuple(frame["chat"]) for frame in drawn} == {tuple(drawn[0]["chat"])}
    # The rows the visit before kept are not painted while the daemon has
    # not listed its projects: its first page lists the chats.
    assert drawn[0]["t"] >= arrived["history"]


@pytest.mark.parametrize("profile", ["desktop", "phone"])
def test_the_working_directory_and_the_project_of_the_strip_are_drawn_once_and_stay(
    playwright: Any, page_url: str, profile: str
) -> None:
    """From their first draw until 500 ms after the daemon's settings arrived they never move.

    The strip is along the top of the window on a phone as on the
    desktop, whether the composer is folded or not: both show the two
    from the load on.
    """
    session = _harness("session").Session(playwright, page_url, profile)
    try:
        session.context.add_init_script(RECORD_LOAD_JS)
        frames, arrived = _load_again(session, cached=True)
    finally:
        session.close()

    assert session.errors == []
    assert frames[-1]["t"] >= max(arrived["configData"], arrived["projects"]) + 500
    assert len(frames) > 30
    for part in ("folder", "project"):
        assert frames[-1][part]
        assert len({tuple(frame[part]) for frame in frames if frame[part]}) == 1


# A daemon whose settings never reach the page: its `configData`
# answers are lost on their way.
DROP_CONFIG_JS = """window.addEventListener('message', event => {
  if (event.data && event.data.type === 'configData') event.stopImmediatePropagation();
}, true);"""

# ...and that names another working directory 300 ms after it has
# listed its tabs; `window.__told` is when.
TELL_WORK_DIR_JS = """window.addEventListener('message', event => {
  if (!event.data || event.data.type !== 'tabs_state' || window.__told) return;
  window.__told = -1;
  setTimeout(() => {
    window.__told = performance.now();
    window.postMessage({type: 'workDirChanged', workDir: '/home/demo/else'}, '*');
  }, 300);
}, true);"""

# ...or that lists its projects after its settings: its `projects`
# answers reach the page 600 ms late; `window.__told` is when.
LATE_PROJECTS_JS = """window.addEventListener('message', event => {
  const data = event.data;
  if (!data || data.type !== 'projects' || data.late) return;
  event.stopImmediatePropagation();
  setTimeout(() => {
    window.__told = performance.now();
    window.postMessage(Object.assign({late: true}, data), '*');
  }, 600);
}, true);"""

# Record, after every frame of a load from its first byte on, where
# each part of the top strip is drawn (seen, not only laid out) and
# what its working directory reads; note the last look at the daemon's
# log that did not find the page's `ready` there and the first that
# did.
RECORD_STRIP_JS = """(() => {
  if (window.top !== window) return;
  const strip = window.__strip = {frames: [], ready: null};
  let looked = 0;
  const looking = setInterval(() => {
    const now = performance.now();
    const daemon = window.__daemon;
    if (daemon && daemon.posted.some(command => command.type === 'ready')) {
      strip.ready = [looked, now];
      clearInterval(looking);
    }
    looked = now;
  }, 4);
  const see = () => {
    const parts = {};
    for (const part of document.querySelectorAll('#top-strip > *')) {
      if (!part.getClientRects().length) continue;
      if (getComputedStyle(part).visibility === 'hidden') continue;
      const box = part.getBoundingClientRect();
      parts[part.id] = [Math.round(box.left * 10) / 10, Math.round(box.top * 10) / 10];
    }
    const button = document.querySelector('#chat-workdir-wrap .strip-select-btn');
    strip.frames.push({
      t: performance.now(), parts,
      folder: button ? button.lastElementChild.textContent.replace(/\\u200e/g, '') : null,
    });
  };
  (""" + EVERY_FRAME_JS + """)(see);
})()"""


# A daemon that is slow to start: whatever it says reaches the page
# 2.5 s late.
LATE_DAEMON_JS = """window.addEventListener('message', event => {
  const data = event.data;
  if (!data || !data.type || data.late) return;
  event.stopImmediatePropagation();
  setTimeout(() => window.postMessage(Object.assign({late: true}, data), '*'), 2500);
}, true);"""

# What the page of each such daemon loads with, the folder its strip
# shows then, and how long after the page's `ready` the recording
# ends (ms).
STRIP_LOADS = {
    "workDirChanged": ([DROP_CONFIG_JS, TELL_WORK_DIR_JS], "/home/demo/else", 1500),
    "projects, late": ([LATE_PROJECTS_JS], "/home/demo/project", 1500),
    "nothing": ([DROP_CONFIG_JS], "No working directory", 3000),
    "settings, late": ([LATE_DAEMON_JS], "/home/demo/project", 4000),
}


@pytest.mark.parametrize("told", list(STRIP_LOADS))
def test_the_working_directory_of_the_strip_is_shown_once_whatever_the_daemon_tells_and_when(
    playwright: Any, page_url: str, told: str
) -> None:
    """The first folder the daemon names shows the strip's; told none, the page says so in 2 s.

    A daemon whose settings never arrive names its folder later
    (``workDirChanged``) or not at all; one lists its projects after
    its settings; one that is slow to start sends its settings 2.5 s
    late.  The line stands in the middle of the strip, so every part
    of it is hidden until the page knows what all of it says: no part
    of the strip changes place.
    """
    scripts, folder, until = STRIP_LOADS[told]
    session = _harness("session").Session(playwright, page_url, "desktop")
    try:
        page = session.page
        for script in (*scripts, RECORD_STRIP_JS):
            session.context.add_init_script(script)
        page.reload(wait_until="load")
        page.wait_for_function(
            "until => window.__strip.ready && performance.now() > window.__strip.ready[1] + until",
            arg=until,
        )
        strip, said = page.evaluate("() => [window.__strip, window.__told]")
    finally:
        session.close()

    assert session.errors == []
    frames = strip["frames"]
    seen = [frame for frame in frames if "chat-workdir-wrap" in frame["parts"]]
    # Hidden until the page knows what to say; seen from then on, with
    # the same words.
    assert seen and frames.index(seen[0]) + len(seen) == len(frames)
    assert {frame["folder"] for frame in seen} == {folder}
    shown, (early, late) = seen[0]["t"], strip["ready"]
    if told in ("workDirChanged", "projects, late"):
        assert 0 <= shown - said < 300, (shown, said)
    elif told == "nothing":
        assert shown - early >= 2000 and shown - late <= 3000, (shown, early, late)
    for part in sorted({part for frame in frames for part in frame["parts"]}):
        places = {tuple(frame["parts"][part]) for frame in frames if part in frame["parts"]}
        assert len(places) == 1, (part, places)


# A daemon that lists no model: its `models` answers are lost on their way.
DROP_MODELS_JS = """window.addEventListener('message', event => {
  if (event.data && event.data.type === 'models') event.stopImmediatePropagation();
}, true);"""

# A daemon that lists its models after its tabs: its `models` answers
# reach the page 1.2 s late.
LATE_MODELS_JS = """window.addEventListener('message', event => {
  const data = event.data;
  if (!data || data.type !== 'models' || data.late) return;
  event.stopImmediatePropagation();
  setTimeout(() => window.postMessage(Object.assign({late: true}, data), '*'), 1200);
}, true);"""

# A daemon that never lists its tabs: its `tabs_state` answers are lost
# on their way.
DROP_TABS_JS = """window.addEventListener('message', event => {
  if (event.data && event.data.type === 'tabs_state') event.stopImmediatePropagation();
}, true);"""

# A daemon that has no model to list: its `models` answers name the
# model it would run and list none.
EMPTY_MODELS_JS = """window.addEventListener('message', event => {
  if (event.data && event.data.type === 'models') event.data.models = [];
}, true);"""

# Record, in every frame of a load in which the composer's model button
# is seen, the name on it, where it is and how much of it shows through;
# note when the daemon's first list of models (`models`) and of tabs
# (`listed`) reached the page.
RECORD_MODEL_BUTTON_JS = """(() => {
  if (window.top !== window) return;
  const model = window.__model = {frames: [], models: 0, listed: 0};
  window.addEventListener('message', event => {
    const type = event.data && event.data.type;
    if (type === 'models' && !model.models) model.models = performance.now();
    if (type === 'tabs_state' && !model.listed) model.listed = performance.now();
  }, true);
  const tick = () => {
    requestAnimationFrame(tick);
    const button = document.getElementById('model-btn');
    if (!button || !button.checkVisibility({checkVisibilityCSS: true})) return;
    const box = button.getBoundingClientRect();
    model.frames.push({
      t: performance.now(), left: box.left, width: box.width,
      opacity: Number(getComputedStyle(button).opacity),
      name: document.getElementById('model-name').textContent.replace(/\\u200e/g, ''),
    });
  };
  requestAnimationFrame(tick);
})()"""

# What the page of each such daemon loads with, the name its model
# button is drawn with, and how long after which answer (ms).
MODEL_LOADS = {
    "its models, late": ([LATE_DAEMON_JS], "model-03", "listed", 0),
    "its models, after its tabs": ([LATE_MODELS_JS], "model-03", "listed", 1000),
    "no model": ([DROP_MODELS_JS], "loading...", "listed", 2000),
    "no tabs": ([DROP_TABS_JS], "model-03", "models", 2000),
    "an empty list of models, no tabs": (
        [EMPTY_MODELS_JS, DROP_TABS_JS], "model-03", "models", 2000,
    ),
}


@pytest.mark.parametrize("listed", list(MODEL_LOADS))
def test_the_model_button_is_drawn_once_whatever_the_daemon_lists_and_when(
    playwright: Any, page_url: str, listed: str
) -> None:
    """The button is drawn when the daemon has listed its tabs and its models, or 2 s later.

    The page is served before it knows the model, and the button is as
    wide as the name on it.  A daemon that is slow to start names the
    model 2.5 s late: the button is hidden until then.  So it is for
    one that lists its models 1.2 s after its tabs.  One that lists
    its tabs and no model gets the button 2 s later, as the page has
    it, and so does one that lists its models and never its tabs, were
    the list an empty one: the button is never kept from the user.
    Drawn, the button stays where it is, and it fades in once.
    """
    scripts, name, since, wait = MODEL_LOADS[listed]
    session = _harness("session").Session(playwright, page_url, "desktop")
    try:
        page = session.page
        for script in (*scripts, RECORD_MODEL_BUTTON_JS):
            session.context.add_init_script(script)
        page.reload(wait_until="load")
        page.wait_for_function(
            "([since, wait]) => window.__model[since] &&"
            " performance.now() > window.__model[since] + wait + 1000",
            arg=[since, wait],
        )
        model = page.evaluate("() => window.__model")
    finally:
        session.close()

    assert session.errors == []
    frames = model["frames"]
    assert {frame["name"] for frame in frames} == {name}
    assert len({(frame["left"], frame["width"]) for frame in frames}) == 1
    assert wait <= frames[0]["t"] - model[since] < wait + 1000, (frames[0], model[since])
    shown = [frame["opacity"] for frame in frames]
    assert shown == sorted(shown) and shown[0] < 1 == shown[-1], shown


def _resize_window(session: Any) -> list[int]:
    """Give the window the widths of ``WINDOW_STEPS``; return what each style update styled."""
    session.browser.start_tracing(page=session.page, categories=["-*", "devtools.timeline"])
    for width in WINDOW_STEPS:
        session.resize(width, 900)
        session.wait(100)
    events = json.loads(session.browser.stop_tracing())["traceEvents"]
    return [
        event["args"]["elementCount"] for event in events if event["name"] == "UpdateLayoutTree"
    ]


def _drag_handle(session: Any, handle: str, dx: float) -> dict[str, Any]:
    """Drag the pane handle *handle* *dx* px to the right with the mouse.

    The pointer goes half of the way in steps of a frame each, then
    reports three more places inside one frame, and is let go at the
    end of the way right after its last move.

    Returns:
        ``styled``: how many elements each style update of the
        ``DRAG_STEPS`` steps styled; ``burst``: how often the columns
        of the grid were written for the three moves of one frame, and
        ``written``: what the frame of those moves wrote on the grid,
        the side panels and the handles (``WATCH_PANES_JS``); ``shares``:
        the side panel's measured equal share before and after that frame;
        ``handle`` and ``pointer``: where the middle of the handle and
        the pointer are when the handle is let go; ``astray``: the
        frames that drew the handle more than 1px from the pointer.
    """
    x, y = session.center(handle)
    session.page.evaluate(FOLLOW_JS, handle)
    session.page.mouse.move(x, y)
    session.page.mouse.down()
    # The press styles the page once (no text is selected under a
    # drag): the steps are measured after it.
    session.wait(100)
    session.browser.start_tracing(page=session.page, categories=["-*", "devtools.timeline"])
    for step in range(1, DRAG_STEPS + 1):
        session.wait(_harness("session").DRAG_STEP_MS)
        session.page.mouse.move(x + dx * step / (2 * DRAG_STEPS), y)
    session.wait(100)
    events = json.loads(session.browser.stop_tracing())["traceEvents"]
    places = [x + dx * share for share in (0.6, 0.7, 0.8)]
    session.page.evaluate("() => window.__written.splice(0)")
    burst, old_share, new_share = session.page.evaluate(BURST_JS, [handle, places])
    written = session.page.evaluate("() => window.__written.splice(0)")
    session.page.mouse.move(x + dx, y)
    session.page.mouse.up()
    place = session.center(handle)[0]
    session.wait(100)
    frames = session.page.evaluate("() => window.__follow")
    return {
        "styled": [
            event["args"]["elementCount"] for event in events if event["name"] == "UpdateLayoutTree"
        ],
        "burst": burst,
        "shares": (old_share, new_share),
        "written": written,
        "handle": place,
        "pointer": x + dx,
        "astray": [frame for frame in frames if abs(frame["handle"] - frame["pointer"]) > 1],
    }


def test_a_pane_handle_drag_styles_its_panes_and_writes_the_grid_once_a_frame(
    playwright: Any, page_url: str
) -> None:
    """A step leaves the page's style alone, a frame writes once, the handle ends at the pointer.

    A step of the window's width, which sizes the panes too, leaves the
    page's style alone as well.
    """
    scenarios = _harness("scenarios")
    session = _harness("session").Session(
        playwright, page_url, "desktop", storage=scenarios.FULL_TRANSCRIPT
    )
    try:
        scenarios.open_chat(session, scenarios.CHAT_A)
        scenarios.open_file(session)
        session.page.wait_for_function(FILE_SHOWN_JS, timeout=30000)
        session.wait(500)
        drawn = session.page.evaluate(DRAWN_JS)
        resized = _resize_window(session)
        session.page.evaluate(WATCH_GRID_JS)
        editors = session.page.evaluate(WATCH_PANES_JS)
        drags = {handle: _drag_handle(session, handle, dx) for handle, dx in HANDLE_DRAGS.items()}
    finally:
        session.close()

    assert session.errors == []
    assert drawn > 10 * STYLED_PER_STEP and drawn > 3 * STYLED_PER_WINDOW_STEP
    assert resized, resized
    assert sum(resized) <= len(WINDOW_STEPS) * STYLED_PER_WINDOW_STEP, (
        sum(resized),
        sorted(resized)[-5:],
    )
    for handle, drag in drags.items():
        styled = sorted(drag["styled"])
        assert styled, handle
        assert sum(styled) <= DRAG_STEPS * STYLED_PER_STEP, (handle, sum(styled), styled[-5:])
        assert drag["burst"] == 1, (handle, drag["burst"])
        # The frame writes what it changes, and nothing else (a page
        # whose editor could not be loaded has none to lay out).
        written = drag["written"]
        assert all(record["old"] != record["now"] for record in written), (handle, written)
        expected = [write for write in FRAME_WRITES[handle] if editors or write[0] != "editor"]
        old_share, new_share = drag["shares"]
        if old_share != new_share:
            # Narrowing the right panel can wrap its footer onto another
            # row. Only the measured change in free height warrants a
            # second style write, and it must change just that share.
            assert handle == "#meta-resizer"
            assert any(
                record["on"] == "meta-panel"
                and record["old"].replace(old_share, new_share) == record["now"]
                for record in written
            ), written
            expected.append(("meta-panel", "style"))
        assert sorted((record["on"], record["attribute"]) for record in written) == sorted(
            expected
        ), (handle, written)
        assert abs(drag["handle"] - drag["pointer"]) <= 1, (handle, drag)
        assert drag["astray"] == [], handle


def _cross_the_desktop_width(
    session: Any, start: int, end: int
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Give the window of a chat with a file open the width *start*, then *end* in one step.

    Returns:
        The frames from the settled window of *start* until both panels
        are at rest in the window of *end*, 600 ms after the step or
        later (``RECORD_SIDE_PANELS_JS``), and the harness's run of them.
    """
    scenarios = _harness("scenarios")
    scenarios.open_chat(session, scenarios.CHAT_A)
    scenarios.open_file(session)
    session.resize(start, 900)
    session.wait(600)
    session.page.evaluate(RECORD_SIDE_PANELS_JS)
    session.page.wait_for_function("() => window.__panels.length > 0")
    session.begin()
    session.phase("cross the least width of the desktop layout")
    session.resize(end, 900)
    session.wait(600)
    # However slow the frames were, the record ends with the panels at rest.
    session.page.wait_for_function(
        "end => { const last = window.__panels.at(-1); return last.width === end"
        " && [last.chats, last.info].every(panel => panel.opacity === 1 && !panel.slides); }",
        arg=end,
    )
    frames = session.page.evaluate("() => window.__panels")
    return frames, _harness("report").summarize(*session.end(False))


def test_a_window_narrowed_out_of_the_desktop_layout_shows_no_side_panel_over_the_chat(
    playwright: Any, page_url: str
) -> None:
    """The docked panels are gone in the frame the layout changes; a drawer still slides in."""
    session = _harness("session").Session(playwright, page_url, "desktop")
    try:
        frames, run = _cross_the_desktop_width(session, 920, 880)
        session.page.click("#menu-btn")
        session.page.wait_for_function(
            "() => { const chats = window.__panels.at(-1).chats;"
            " return chats.seen && chats.left === 0 && !chats.slides; }"
        )
        opened = session.page.evaluate("() => window.__panels")[len(frames) :]
    finally:
        session.close()

    assert session.errors == []
    narrow = [frame for frame in frames if frame["width"] < 900]
    assert 0 < len(narrow) < len(frames)
    for frame in narrow:
        for panel in ("chats", "info"):
            assert not frame[panel]["seen"] and not frame[panel]["slides"], (panel, frame)
    # One frame changes the layout, and what it moves is what the
    # window's edge moves: nothing is carried there by an animation.
    assert len({jump["t"] for jump in run["jumps"]}) <= 1, run["jumps"]
    assert {jump["anchor"] for jump in run["jumps"]} <= CHAT_COLUMN | SIDE_PANELS, run["jumps"]
    assert not any(jump["animation"] for jump in run["jumps"]), run["jumps"]
    # The drawers have their slide back: the chats the user opens now
    # slide in over the chat.
    assert any(frame["chats"]["slides"] for frame in opened)
    assert opened[-1]["chats"]["seen"] and opened[-1]["chats"]["left"] == 0


@pytest.mark.parametrize("motion", ["no-preference", "reduce"])
def test_a_window_widened_into_the_desktop_layout_fades_its_side_panels_in(
    playwright: Any, page_url: str, motion: str
) -> None:
    """The docked panels stand in their columns at once and fade in, unless motion is reduced."""
    session = _harness("session").Session(playwright, page_url, "desktop")
    try:
        session.page.emulate_media(reduced_motion=motion)
        frames, run = _cross_the_desktop_width(session, 880, 920)
    finally:
        session.close()

    assert session.errors == []
    wide = [frame for frame in frames if frame["width"] >= 900]
    assert 0 < len(wide) < len(frames)
    for panel in ("chats", "info"):
        shown = [frame[panel] for frame in wide]
        # The panel is in its column from the first frame of the layout
        # on: only how clear it is changes after that.
        assert 0 <= shown[0]["left"] < shown[0]["right"] <= 920, shown[0]
        assert {(frame["left"], frame["right"]) for frame in shown} == {
            (shown[0]["left"], shown[0]["right"])
        }
        opacities = [frame["opacity"] for frame in shown]
        assert opacities == sorted(opacities) and opacities[-1] == 1, opacities
        faded = next(frame["t"] for frame in wide if frame[panel]["opacity"] == 1) - wide[0]["t"]
        if motion == "reduce":
            assert faded == 0
        else:
            assert opacities[0] == 0 and FOLLOWABLE_MS <= faded < 1000, (faded, opacities)
    # One frame changes the layout, and what it moves is what the
    # window's edge moves (a panel that is there at once, with reduced
    # motion, is in view from one frame to the next).
    moved = SIDE_PANELS if motion == "reduce" else set()
    layout = [jump for jump in run["jumps"] if jump["anchor"] in CHAT_COLUMN | moved]
    assert len({jump["t"] for jump in layout}) <= 1, run["jumps"]
    # The harness compares an anchor that was not drawn for a blink
    # (probes.js, BLINK_MS) with where it was drawn last.  Closed, the
    # Chats drawer of the narrow window is hidden and the Task Info
    # drawer is drawn out of the window, beyond its right edge: so the
    # first frame that shows the fade of the Task Info panel is told
    # as its move from there into its column.  That is the one other
    # move there may be: of a panel nobody saw where it was before.
    shown_late = [jump for jump in run["jumps"] if jump not in layout]
    assert [jump["anchor"] for jump in shown_late] in ([], ["info_panel"]), run["jumps"]
    closed, docked = frames[-len(wide) - 1]["info"], wide[0]["info"]
    assert not closed["seen"], closed
    for jump in shown_late:
        assert (jump["dl"], jump["dr"]) == pytest.approx(
            (docked["left"] - closed["left"], docked["right"] - closed["right"]), abs=0.1
        ), (jump, closed, docked)


def test_a_file_that_fills_the_window_stays_whole_when_the_window_widens_into_the_desktop_layout(
    playwright: Any, page_url: str
) -> None:
    """A panel that fills the window was there before the layout changed: no part of it fades in.

    The side panel, a closed drawer of the narrow window, stands beside the file in the wide
    one from the first frame on, and fades in there as it does among the panes.
    """
    scenarios = _harness("scenarios")
    session = _harness("session").Session(playwright, page_url, "desktop")
    try:
        scenarios.open_chat(session, scenarios.CHAT_A)
        session.resize(880, 900)
        scenarios.open_file(session)
        session.page.click("#content-tab-bar > .kiss-expand-btn")
        # The expanded form comes by a blend: the browser makes the
        # change in the frame after the press.
        session.page.wait_for_selector("#content-pane.kiss-expanded", state="attached")
        session.page.evaluate(RECORD_FILE_JS)
        session.page.evaluate(RECORD_SIDE_PANELS_JS)
        session.page.wait_for_function(
            "() => window.__file.length > 0 && window.__panels.length > 0"
        )
        session.resize(920, 900)
        session.wait(600)
        # However slow the frames were, the record ends with the side panel at rest.
        session.page.wait_for_function(
            "() => { const last = window.__panels.at(-1);"
            " return last.width === 920 && last.info.opacity === 1; }"
        )
        frames = session.page.evaluate("() => window.__file")
        panels = session.page.evaluate("() => window.__panels")
        file_right = session.page.evaluate(
            "() => document.querySelector('#content-pane').getBoundingClientRect().right"
        )
    finally:
        session.close()

    assert session.errors == []
    assert {frame["width"] for frame in frames} == {880, 920}
    changed = [frame for frame in frames if not frame["fills"] or frame["opacities"] != [1, 1]]
    assert changed == [], changed[:3]
    beside = [frame["info"] for frame in panels if frame["width"] == 920]
    assert {(panel["left"], panel["right"]) for panel in beside} == {(beside[0]["left"], 920)}
    assert 0 < file_right <= beside[0]["left"], (file_right, beside[0])
    opacities = [panel["opacity"] for panel in beside]
    assert opacities == sorted(opacities) and (opacities[0], opacities[-1]) == (0, 1), opacities


# Where the composer stands: whether it is folded away, whether it is
# still seen leaving, how tall its row is and whether its text field
# has a box.
COMPOSER_JS = """() => {
  const area = document.querySelector('#input-area');
  return {
    folded: area.classList.contains('drawer-collapsed'),
    leaving: 'leaving' in area.dataset,
    room: Math.round(area.getBoundingClientRect().height),
    field: document.querySelector('#task-input').getClientRects().length > 0,
  };
}"""

# The page folds the composer when the daemon says that the task runs.
FOLDED_JS = "() => document.querySelector('#input-area').classList.contains('drawer-collapsed')"

# Note in `__folded`, after every frame from now on that finds the
# composer folded away, how it stands (COMPOSER_JS), up to the first
# frame that no longer sees it leaving.  It is seen leaving for the
# time of the page's slow changes, which a busy machine lets pass
# before a test asks the page how the composer stands.
NOTE_THE_FOLD_JS = """() => {
  const composer = """ + COMPOSER_JS + """;
  const folded = window.__folded = [];
  const see = () => {
    const seen = composer();
    if (seen.folded && (!folded.length || folded.at(-1).leaving)) folded.push(seen);
  };
  (""" + EVERY_FRAME_JS + """)(see);
}"""


@pytest.mark.parametrize("motion", ["no-preference", "reduce"])
def test_the_composer_of_a_phone_leaves_and_comes_back_in_steps(
    playwright: Any, page_url: str, motion: str
) -> None:
    """A task's start takes the composer away in steps and its button brings it back so.

    The task's end leaves it folded away (main.js
    collapseMobileInputDrawer).  Under reduced motion both happen at
    once.
    """
    scenarios = _harness("scenarios")
    session = _harness("session").Session(playwright, page_url, "phone")
    try:
        session.page.emulate_media(reduced_motion=motion)
        _bring_composer(session)
        session.begin()
        session.page.evaluate(RECORD_COLUMN_JS)
        session.page.evaluate(NOTE_THE_FOLD_JS)
        before = session.page.evaluate(COMPOSER_JS)
        session.phase("type the task", moves=scenarios.COMPOSER)
        session.press("#task-input")
        session.type(scenarios.PROMPT, delay_ms=8)
        session.page.evaluate("() => { window.__daemon.holdAt = 1; }")
        session.phase("send", moves=scenarios.ROWS)
        typed = session.page.evaluate("() => window.__column.length")
        session.press("#send-btn")
        session.page.wait_for_function(FOLDED_JS)
        session.page.wait_for_function("() => window.__daemon.sent > 0")
        session.wait(700)
        gone = session.page.evaluate(COMPOSER_JS)
        folded = session.page.evaluate("() => window.__folded")
        sent = session.page.evaluate("() => window.__column.length")
        session.phase("stream")
        session.daemon("release", 0)
        scenarios.end_task(session, reader=False)
        ended = session.page.evaluate(COMPOSER_JS)
        brought = session.page.evaluate("() => window.__column.length")
        assert scenarios.bring_composer(session)
        session.wait(200)
        back = session.page.evaluate(COMPOSER_JS)
        frames = session.page.evaluate("() => window.__column")
        run = _harness("report").summarize(*session.end(False))
    finally:
        session.close()

    assert session.errors == []
    assert gone == {"folded": True, "leaving": False, "room": 0, "field": False}
    assert ended == gone
    assert back == before
    for part in (frames[typed:sent], frames[brought:]):
        travel, lasted = _push(part, "bottom")
        assert travel > 100, (travel, lasted)
        if motion == "reduce":
            # One frame draws it there, however long a busy machine
            # takes to draw that frame.
            bottoms = [frame["bottom"] for frame in part]
            steps = [abs(after - before) for before, after in zip(bottoms, bottoms[1:])]
            assert len([step for step in steps if step > 0.5]) == 1, (travel, lasted, steps)
        else:
            assert lasted >= FOLLOWABLE_MS, (travel, lasted)
    # How the composer stood from the frame that found it folded away
    # on, one way after the other.
    stood = [seen for index, seen in enumerate(folded) if seen not in folded[:index]]
    if motion == "reduce":
        assert stood == [gone]
    else:
        # The composer is seen leaving as it was, text field and all,
        # until it is gone.
        assert stood == [{**before, "folded": True, "leaving": True}, gone]
        assert run["numbers"]["jumps"] == 0, run["jumps"]
        # The browser counts little of the composer's way back as a
        # shift of the page: the composer is drawn lower on its way,
        # not laid out lower (main.js rowFrame).
        assert run["numbers"]["cls"] <= SHIFTS_OF_A_TASK, run["shifts"]


# Record, after every frame from now on, how the composer and the pane
# over it stand: how tall the layout makes the composer's box, where
# the pane over it ends (the transcript, or the file shown in its
# place), how far the transcript's reader is from its end (`gap`) and
# how tall the row of the composer's text field is.  ``clock`` is the
# frame's time on the clock that the page's animations run by.
RECORD_COMPOSER_JS = """() => {
  const output = document.querySelector('#output');
  const frames = window.__composer = [];
  const bottom = pane =>
    pane.getClientRects().length ? pane.getBoundingClientRect().bottom : null;
  const see = () => {
    frames.push({
      clock: document.timeline.currentTime,
      height: document.querySelector('#input-container').getBoundingClientRect().height,
      pane: bottom(output) ?? bottom(document.querySelector('#content-tab-area')),
      gap: output.scrollHeight - output.clientHeight - output.scrollTop,
      row: document.querySelector('#input-wrap').getBoundingClientRect().height,
    });
  };
  (""" + EVERY_FRAME_JS + """)(see);
}"""

# How the composer's text field stands now: how tall its row is,
# whether it is seen, and whether it has the focus.  A hidden one is
# asked to take it first: what is out of the tab order and of the
# accessibility tree, as an element that is not displayed is, takes
# none.
TEXT_FIELD_JS = """() => {
  const field = document.querySelector('#task-input');
  const seen =
    field.getClientRects().length > 0 && getComputedStyle(field).visibility === 'visible';
  if (!seen) field.focus();
  return {
    row: Math.round(document.querySelector('#input-wrap').getBoundingClientRect().height),
    seen,
    focused: document.activeElement === field,
  };
}"""

# How often a test takes the text field away and brings it back: a hop
# that only shows where a frame falls badly shows in one of them.
FOLDS = 3


def _show_text_field(session: Any, shown: bool) -> None:
    """Bring the composer's text field back (*shown*) or take it away, the row of buttons staying.

    The user folds a desktop's composer with the handle on its box
    and unfolds it with the button that is left.
    """
    session.phase("unfold the composer" if shown else "fold the composer")
    session.press("#input-drawer-btn")
    session.wait(700)


@pytest.mark.parametrize("motion", ["no-preference", "reduce"])
def test_a_composer_that_keeps_its_buttons_loses_and_gets_its_text_field_in_steps(
    playwright: Any, page_url: str, motion: str
) -> None:
    """The composer's box shrinks and grows in steps under a desktop's fold.

    With reduced motion it is there at once.  (A phone has no composer
    that keeps its buttons: its own goes whole, at a task's start and
    under a file; see the two tests of a phone's composer.)
    """
    scenarios = _harness("scenarios")
    session = _harness("session").Session(
        playwright, page_url, "desktop", storage=scenarios.FULL_TRANSCRIPT
    )
    try:
        session.page.emulate_media(reduced_motion=motion)
        _open_long_chat(session, at_end=True)
        session.begin()
        session.page.evaluate(RECORD_COMPOSER_JS)
        # The composer is open: it is folded first.
        shown = [turn % 2 == 1 for turn in range(2 * FOLDS)]
        marks, rests = [], []
        for show in shown:
            marks.append(session.page.evaluate("() => window.__composer.length"))
            _show_text_field(session, show)
            rests.append(session.page.evaluate(TEXT_FIELD_JS))
        frames = session.page.evaluate("() => window.__composer")
        run = _harness("report").summarize(*session.end(False))
    finally:
        session.close()

    assert session.errors == []
    # At rest the text field is there in its row, or hidden in a row of
    # no height, where it takes no focus.
    row = max(rest["row"] for rest in rests)
    assert row > 30, rests
    for show, rest in zip(shown, rests):
        assert rest["seen"] == show and rest["row"] == (row if show else 0), (show, rest)
        assert show or not rest["focused"], rest
    for start, end in zip(marks, marks[1:] + [len(frames)]):
        part = frames[start:end]
        clocks = [frame["clock"] for frame in part]
        # The composer's box gives up the height of that row, or takes
        # it, and the pane over the composer follows it.
        for edge, least in (("height", row - 1), ("pane", row)):
            way = 1 if part[-1][edge] > part[0][edge] else -1
            steps = [(b[edge] - a[edge]) * way for a, b in zip(part, part[1:])]
            moved = [index for index, step in enumerate(steps) if abs(step) > 0.05]
            assert sum(steps) >= least, (edge, steps)
            if motion == "reduce":
                # One frame draws it there.
                assert len(moved) == 1, (edge, steps)
            else:
                # It gets there in steps the eye can follow, all one way.
                # They are timed as a push is (``_push``).
                lasted = clocks[moved[-1] + 1] - clocks[moved[0]]
                assert lasted >= FOLLOWABLE_MS, (edge, lasted, steps)
                assert _hops([frame[edge] for frame in part], clocks=clocks) == [], edge
                assert min(steps) > -0.5, (edge, steps)
    if motion == "reduce":
        return
    # The reader stays at the newest line.
    assert max(frame["gap"] for frame in frames) <= 1
    # The one thing that changes place at once is the button under the
    # pointer that folds a desktop's composer: the handle on the box's
    # top edge and the round button of the bar are two looks of it, in
    # two places (remote-codex.css).
    jumped = {name for name, tally in run["anchors"].items() if tally["unexpected"]}
    assert jumped <= {"target"}, run["jumps"]


# Have the page hold what it animates once a press on the button that
# folds the composer has moved the row of the text field for *ms*,
# until the press after it comes; it does so after each of the first
# *presses* presses.  A press that follows another so soon finds the
# row on its way; the press of a test on a busy machine comes later,
# when the row is at rest.  The time is that of the row's own
# animations.  A frame that is drawn late shows them further on, and
# they are put back; the first frame within a millisecond of the time
# holds them, for a frame left at that time would be followed by one
# that changes nothing once it is put back: the transcript, laid out
# by the browser for the later time meanwhile, would tell the page of
# no change, and its reader would be left short of its end.  What is
# held runs on at no pace, and at its own pace again with the next
# press.  (An animation that is paused and played starts anew, and
# what the press starts then starts with it, a late frame later: the
# browser would not show the row further on after such a frame.)
# `__pressed` has how many frames RECORD_COMPOSER_JS had recorded when
# each press came, `__held` after how many presses the page has held
# its animations.
HOLD_THE_FOLD_JS = """([ms, presses]) => {
  const row = document.querySelector('#input-wrap');
  const pressed = window.__pressed = [];
  window.__held = 0;
  let held = [];
  const hold = () => {
    const times = row.getAnimations().map(animation => animation.currentTime);
    // A row that no animation moves is not waited for.
    const over = times.length ? Math.max(...times) - ms : 0;
    if (over < -1) return requestAnimationFrame(hold);
    held = document.getAnimations().filter(animation => animation.playState === 'running');
    for (const animation of held) {
      animation.playbackRate = 0;
      animation.currentTime -= over;
    }
    window.__held += 1;
  };
  document.querySelector('#input-drawer-btn').addEventListener('click', () => {
    for (const animation of held.splice(0)) animation.playbackRate = 1;
    pressed.push(window.__composer.length);
    if (pressed.length <= presses) requestAnimationFrame(hold);
  }, {capture: true});
}"""


def _turn_the_fold_round(session: Any) -> None:
    """Fold a desktop's composer and unfold it on its way; the page holds it on its way back.

    The second press finds the composer where one that follows the
    first by ``QUICK_MS`` finds it, and so does the press the caller
    makes next, however late a busy machine makes them
    (``HOLD_THE_FOLD_JS``).
    """
    session.page.evaluate(HOLD_THE_FOLD_JS, [QUICK_MS, 2])
    for held in (1, 2):
        session.press("#input-drawer-btn")
        session.page.wait_for_function(f"() => window.__held === {held}")


def test_a_fold_of_the_composer_turned_round_on_its_way_goes_on_from_where_it_is_seen(
    playwright: Any, page_url: str
) -> None:
    """A desktop's composer, unfolded while it folds and folded again, turns round in steps.

    It ends folded.
    """
    scenarios = _harness("scenarios")
    session = _harness("session").Session(
        playwright, page_url, "desktop", storage=scenarios.FULL_TRANSCRIPT
    )
    try:
        _open_long_chat(session, at_end=True)
        session.begin()
        session.page.evaluate(RECORD_COMPOSER_JS)
        row = session.page.evaluate(TEXT_FIELD_JS)["row"]
        _turn_the_fold_round(session)
        session.press("#input-drawer-btn")
        session.wait(700)
        marks = session.page.evaluate("() => window.__pressed")
        rest = session.page.evaluate(TEXT_FIELD_JS)
        frames = session.page.evaluate("() => window.__composer")
        session.end(False)
    finally:
        session.close()

    assert session.errors == []
    # Each of the two presses that followed found the row of the text
    # field on its way, with a part of its height.
    for mark in marks[1:]:
        assert 1 < frames[mark]["row"] < row - 1, (frames[mark], row)
    # The composer's box and the transcript over it went on from where
    # they were seen: no press made either hop, and the way back that
    # the second press began took its time.
    clocks = [frame["clock"] for frame in frames]
    for edge in ("height", "pane"):
        assert _hops([frame[edge] for frame in frames], clocks=clocks) == [], edge
        travel, lasted = _push(frames[marks[1] : marks[2]], edge)
        assert travel > 1 and lasted >= QUICK_MS / 2, (edge, travel, lasted)
    assert max(frame["gap"] for frame in frames) <= 1
    assert rest == {"row": 0, "seen": False, "focused": False}


# Have the page draw the frame that starts its answer to the next press
# 120 ms late, as a busy machine does: its main thread is kept busy at
# the start of that frame, and the frame after it shows what changes
# that much further on.
LATE_FRAME_JS = """() => window.addEventListener('click', () => requestAnimationFrame(() => {
  const until = performance.now() + 120;
  while (performance.now() < until);
}), {capture: true, once: true})"""


def test_a_fold_of_the_composer_that_a_frame_draws_late_is_no_hop(
    playwright: Any, page_url: str
) -> None:
    """A desktop's composer folds at its own pace, however late a busy machine draws a frame.

    The composer is folded, unfolded on its way and folded again, and the frame that
    starts that last fold is drawn late.  The frame after it shows the fold as far as
    it went meanwhile, most of its way, and the frames after that show little.  By the
    clock of the page's animations that is the fold's own pace, not a hop.
    """
    scenarios = _harness("scenarios")
    session = _harness("session").Session(
        playwright, page_url, "desktop", storage=scenarios.FULL_TRANSCRIPT
    )
    try:
        _open_long_chat(session, at_end=True)
        session.begin()
        session.page.evaluate(RECORD_COMPOSER_JS)
        _turn_the_fold_round(session)
        session.page.evaluate(LATE_FRAME_JS)
        session.press("#input-drawer-btn")
        session.wait(700)
        frames = session.page.evaluate("() => window.__composer")
        session.end(False)
    finally:
        session.close()

    assert session.errors == []
    clocks = [frame["clock"] for frame in frames]
    spans = [after - before for before, after in zip(clocks, clocks[1:])]
    falls = [before["height"] - after["height"] for before, after in zip(frames, frames[1:])]
    # The frame after the late one came seven frames' time after it by
    # that clock, which goes in the display's frames, and shows the
    # composer's box most of its way down.
    late = [fall for fall, span in zip(falls, spans) if span > 100]
    assert late and max(late) > 3 * EASED_PX, (spans, falls)
    for edge in ("height", "pane"):
        assert _hops([frame[edge] for frame in frames], clocks=clocks) == [], edge


# Record, after every frame from now on, how the two buttons of a
# folded composer stand: the Stop of the whole task and the button that
# unfolds the composer.  ``gone`` tells whether the composer is folded
# away and no longer seen leaving, ``column`` where the transcript
# begins and ends.  Of each button: ``opacity`` is how opaque it is
# drawn (its own opacity and that of what it is in), ``seen`` whether
# it is drawn at all, ``reached`` whether a press would reach it, and
# ``box`` the box the layout gives it in the chat column (a transform
# does not change that one).
RECORD_FOLD_BUTTONS_JS = """() => {
  const area = document.querySelector('#input-area');
  const output = document.querySelector('#output');
  const frames = window.__fold = [];
  const drawn = id => {
    const button = document.getElementById(id);
    const style = getComputedStyle(button);
    const there = style.visibility === 'visible' && button.getClientRects().length > 0;
    let opacity = 1, left = 0, top = 0;
    for (let node = button; node.id !== 'app'; node = node.parentElement) {
      opacity *= parseFloat(getComputedStyle(node).opacity);
    }
    for (let node = button; node && node.id !== 'app'; node = node.offsetParent) {
      left += node.offsetLeft;
      top += node.offsetTop;
    }
    return {
      opacity, seen: there && opacity > 0, reached: there && style.pointerEvents !== 'none',
      box: [left, top, button.offsetWidth, button.offsetHeight],
    };
  };
  const see = () => frames.push({
    t: performance.now(),
    gone: area.classList.contains('drawer-collapsed') && !('leaving' in area.dataset),
    column: [output.getBoundingClientRect().top, output.getBoundingClientRect().bottom],
    stop: drawn('drawer-stop-btn'), unfold: drawn('input-drawer-btn'),
  });
  (""" + EVERY_FRAME_JS + """)(see);
}"""

# What a finger finds at the four corners of the 44px square around a
# point of the window: the ids of the elements there.
FINGER_JS = """([x, y]) => [-21, 21].flatMap(dx => [-21, 21].map(
  dy => (document.elementFromPoint(x + dx, y + dy) || document.body).id))"""

# How long the stop of a task that goes on is left pending (ms): the
# button that asked for it has dimmed by then.
PENDING_MS = 600


def _fade(frames: list[dict[str, Any]], button: str, shown: bool) -> tuple[list[float], float]:
    """Return how opaque *button* is in *frames*, one after the other, and how long it fades (ms).

    The fade is over with the first frame that draws the button
    opaque (*shown*) or not at all.
    """
    opacities = [frame[button]["opacity"] for frame in frames]
    over = next(
        frame for frame in frames
        if (frame[button]["opacity"] == 1 if shown else not frame[button]["seen"])
    )
    return opacities, over["t"] - frames[0]["t"]


@pytest.mark.parametrize(
    ("leaves", "motion"),
    [
        ("task ends", "no-preference"),
        ("user unfolds", "no-preference"),
        ("task ends under the user's fold", "no-preference"),
        ("task ends", "reduce"),
    ],
)
def test_the_folded_composer_of_a_phone_keeps_a_stop_of_the_task_beside_its_button(
    playwright: Any, page_url: str, leaves: str, motion: str
) -> None:
    """A Stop of the task fades in beside a folded composer's button, and out when it is no use."""
    scenarios = _harness("scenarios")
    session = _harness("session").Session(playwright, page_url, "phone")
    try:
        session.page.emulate_media(reduced_motion=motion)
        _bring_composer(session)
        session.begin()
        session.page.evaluate(RECORD_FOLD_BUTTONS_JS)
        session.press("#task-input")
        session.type(scenarios.PROMPT, delay_ms=8)
        session.page.evaluate("() => { window.__daemon.holdAt = 1; }")
        session.press("#send-btn")
        session.page.wait_for_function("() => window.__daemon.sent > 0")
        session.wait(700)
        if leaves == "task ends under the user's fold":
            # The user unfolds the composer and folds it again: the
            # fold is theirs now, and stays when the task ends.
            for _ in range(2):
                session.press("#input-drawer-btn")
                session.wait(700)
        stop, unfold = session.box("#drawer-stop-btn"), session.box("#input-drawer-btn")
        labels = [
            session.page.get_attribute("#drawer-stop-btn", name) for name in ("aria-label", "title")
        ]
        finger = session.page.evaluate(FINGER_JS, list(session.center("#drawer-stop-btn")))
        pressed = session.page.evaluate("() => window.__fold.length")
        session.press("#drawer-stop-btn")
        session.wait(PENDING_MS)
        if leaves == "user unfolds":
            session.press("#input-drawer-btn")
            session.wait(700)
            session.press("#stop-btn")
            session.wait(300)
        else:
            session.daemon("release", 0)
            scenarios.end_task(session, reader=False)
        frames = session.page.evaluate("() => window.__fold")
        posted = session.page.evaluate("() => window.__daemon.posted")
    finally:
        session.close()

    assert session.errors == []
    # The composer is gone for the first time, and for the last time
    # before the press; the Stop goes; the composer is back, if it is:
    # the user's press brings it, the end of a task does not (main.js
    # collapseMobileInputDrawer).
    first = next(index for index, frame in enumerate(frames) if frame["gone"])
    arrived = max(
        index for index in range(1, pressed)
        if frames[index]["gone"] and not frames[index - 1]["gone"]
    )
    left = next(i for i in range(pressed, len(frames)) if not frames[i]["stop"]["reached"])
    back = next((i for i in range(pressed, len(frames)) if not frames[i]["gone"]), len(frames))
    assert back == (left if leaves == "user unfolds" else len(frames))
    # Absent before the task and while the composer is seen leaving:
    # not drawn, and no press reaches it.  Absent again in the end, and
    # out of a press's reach as soon as it goes.
    away = {**frames[0]["stop"], "opacity": 0, "seen": False, "reached": False}
    assert [frame["stop"] for frame in frames[:first]] == [away] * first
    assert frames[-1]["stop"] == away
    assert not any(frame["stop"]["reached"] for frame in frames[left:])
    # Folded: beside the button that unfolds the composer, as large,
    # and a finger's width of it answers.
    assert labels == ["Stop the task", "Stop the task"]
    assert stop[1:] == unfold[1:] and 0 < unfold[0] - (stop[0] + stop[2]) <= 16, (stop, unfold)
    assert finger == ["drawer-stop-btn"] * 4
    # A press asks the daemon for what a press on the composer's own
    # Stop does, and the button dims until the daemon has answered.
    stops = [command for command in posted if command["type"] == "stop"]
    submit = next(command for command in posted if command["type"] == "submit")
    assert stops[0]["tabId"] == submit["tabId"] and stops[0].get("runStartTs"), stops
    assert stops == [stops[0]] * (2 if leaves == "user unfolds" else 1), stops
    assert min(frame["stop"]["opacity"] for frame in frames[pressed:left]) < 0.7
    # Nothing changes place when the Stop comes or goes: it keeps its
    # own box, and from the composer's fold to its return (to the end,
    # where the task ends) the button that unfolds the composer and
    # the transcript keep theirs.  What changes is how the two buttons
    # are drawn, in steps the eye can follow.
    assert len({tuple(frame["stop"]["box"]) for frame in frames}) == 1
    kept = {(*frame["unfold"]["box"], *frame["column"]) for frame in frames[arrived:back]}
    assert len(kept) == 1, kept
    fades = [
        _fade(frames[arrived:pressed], "stop", True),
        _fade(frames[arrived:pressed], "unfold", True),
        _fade(frames[left:], "stop", False),
    ]
    for (opacities, lasted), shown in zip(fades, (True, True, False)):
        assert opacities == sorted(opacities, reverse=not shown), opacities
        if motion == "reduce":
            assert lasted == 0, (lasted, opacities)
        else:
            assert opacities[0] < 0.5 if shown else opacities[0] > 0, opacities
            assert FOLLOWABLE_MS <= lasted < 1000, (lasted, opacities)


# What a phone shows under a file: whether the composer and its round
# button have a box, and whether the file meets the switcher at the foot.
UNDER_FILE_JS = """() => {
  const boxed = id => document.getElementById(id).getClientRects().length > 0;
  const file = document.querySelector('#content-tab-area').getBoundingClientRect();
  const nav = document.querySelector('#phone-nav').getBoundingClientRect();
  return {
    composer: boxed('input-area'), button: boxed('input-drawer-btn'),
    room: Math.round(nav.top - file.bottom), bar: nav.height, gap: innerHeight - nav.bottom,
  };
}"""


@pytest.mark.parametrize("composer", ["open", "folded"])
def test_a_file_of_a_phone_takes_the_room_of_the_composer_and_the_chat_comes_back_with_its_button(
    playwright: Any, page_url: str, composer: str
) -> None:
    """Under a phone's file there is no composer, and none of its buttons (main.css).

    The file comes in a blend of the two pages, and the Chat card
    comes back under the finger: the harness sees nothing go or come
    at once.  The chat is back with its composer folded away (main.js
    restoreTab), and the round button fades in.
    """
    scenarios = _harness("scenarios")
    session = _harness("session").Session(
        playwright, page_url, "phone", storage=scenarios.FULL_TRANSCRIPT
    )
    try:
        _open_long_chat(session, at_end=True)
        if composer == "open":
            _bring_composer(session)
        session.begin()
        session.page.evaluate(RECORD_FOLD_BUTTONS_JS)
        session.phase("open a file")
        scenarios.open_file(session)
        session.page.wait_for_function(FILE_SHOWN_JS, timeout=30000)
        under = session.page.evaluate(UNDER_FILE_JS)
        turned = session.page.evaluate("() => window.__fold.length")
        scenarios.turn_card(session, "chat", scenarios.SLOW_DRAG, True)
        # However slow the frames were, the record ends with the button opaque.
        session.page.wait_for_function(
            "() => window.__fold.at(-1).unfold.opacity === 1", timeout=30000
        )
        back = session.page.evaluate(COMPOSER_JS)
        frames = session.page.evaluate("() => window.__fold")
        run = _harness("report").summarize(*session.end(False))
    finally:
        session.close()

    assert session.errors == []
    assert under == {"composer": False, "button": False, "room": 0, "bar": 44, "gap": 0}
    assert back == {"folded": True, "leaving": False, "room": 0, "field": False}
    # The fade is read from the first frame that gives the button a box,
    # where it is still transparent (its animation waits for its first
    # frame): the frame after that shows it a third of the way in, and a
    # frame that a busy machine draws late shows it past the half.
    boxed = [frame for frame in frames[turned:] if frame["unfold"]["box"][2]]
    opacities, lasted = _fade(boxed, "unfold", True)
    assert opacities == sorted(opacities) and opacities[0] < 0.5, opacities
    assert FOLLOWABLE_MS <= lasted < 1000, (lasted, opacities)
    assert run["numbers"]["pops"] == 0 and run["numbers"]["jumps"] == 0, (run["pops"], run["jumps"])


# What reaches the composer's text field: how the composer stands
# (folded, seen leaving, what its button tells of it), whether the
# field is drawn, whether a finger on its middle finds it, whether it
# takes the focus, and what it holds.
REACH_FIELD_JS = """() => {
  const area = document.querySelector('#input-area');
  const field = document.querySelector('#task-input');
  const box = field.getBoundingClientRect();
  const hit = document.elementFromPoint(box.left + box.width / 2, box.top + box.height / 2);
  field.focus();
  return {
    folded: area.classList.contains('drawer-collapsed'),
    leaving: 'leaving' in area.dataset,
    expanded: document.querySelector('#input-drawer-btn').getAttribute('aria-expanded'),
    drawn: field.getClientRects().length > 0,
    hit: field.contains(hit),
    focused: document.activeElement === field,
    value: field.value,
  };
}"""

# Have the next press on the button that folds the composer note, 20 ms
# later, what reaches the text field then.
REACH_FIELD_SOON_JS = (
    "() => { const reach = " + REACH_FIELD_JS + """;
  window.__soon = null;
  document.querySelector('#input-drawer-btn').addEventListener(
    'click', () => setTimeout(() => { window.__soon = reach(); }, 20), {once: true});
}"""
)


def _reach_field(session: Any) -> dict[str, Any]:
    """Return ``REACH_FIELD_JS`` of the page and whether a screen reader hears of the field."""
    reach: dict[str, Any] = session.page.evaluate(REACH_FIELD_JS)
    root = session.cdp.send("DOM.getDocument", {"depth": 0})["root"]["nodeId"]
    node = session.cdp.send("DOM.querySelector", {"nodeId": root, "selector": "#task-input"})
    tree = session.cdp.send(
        "Accessibility.getPartialAXTree", {"nodeId": node["nodeId"], "fetchRelatives": False}
    )
    return {**reach, "exposed": not tree["nodes"][0]["ignored"]}


@pytest.mark.parametrize("motion", ["no-preference", "reduce"])
def test_the_text_field_of_a_phone_is_out_of_reach_from_the_press_that_folds_its_composer(
    playwright: Any, page_url: str, motion: str
) -> None:
    """Nothing reaches the field while the composer is seen leaving, nor once it is gone.

    Not a finger, not the focus, not a key, not a screen reader.  The
    button that folded the composer brings it back at any time, and
    the field takes what is typed again.

    (``main.js`` ``setLeavingInert`` closes the composer of a page
    without that button off whole.  No page the daemon serves is
    without it, and the one of ``drawerPanels.test.js`` that is has
    no layout, so no composer that leaves: that arm is not run.)
    """
    session = _harness("session").Session(playwright, page_url, "phone")
    try:
        page = session.page
        page.emulate_media(reduced_motion=motion)
        session.cdp.send("Animation.enable")
        _bring_composer(session)
        session.press("#task-input")
        session.type("draft", delay_ms=8)
        there = _reach_field(session)
        # The composer folds ten times slower than it does: there is
        # time to try the field while it is seen leaving.
        session.cdp.send("Animation.setPlaybackRate", {"playbackRate": 0.1})
        page.evaluate(REACH_FIELD_SOON_JS)
        session.press("#input-drawer-btn")
        page.wait_for_function("() => window.__soon")
        soon = page.evaluate("() => window.__soon")
        session.wait(600)
        if soon["drawn"]:
            session.press("#task-input")
        session.type("y")
        midway = _reach_field(session)
        session.cdp.send("Animation.setPlaybackRate", {"playbackRate": 1})
        session.wait(700)
        session.type("y")
        gone = _reach_field(session)
        session.press("#input-drawer-btn")
        session.wait(700)
        back = _reach_field(session)
        session.press("#task-input")
        session.type("!")
        # Folded once more, and unfolded while it is seen leaving.
        session.cdp.send("Animation.setPlaybackRate", {"playbackRate": 0.1})
        session.press("#input-drawer-btn")
        page.wait_for_function(FOLDED_JS)
        session.wait(300)
        turning = page.evaluate(COMPOSER_JS)
        session.press("#input-drawer-btn")
        session.cdp.send("Animation.setPlaybackRate", {"playbackRate": 1})
        session.wait(700)
        again = _reach_field(session)
        session.press("#task-input")
        session.type("?")
        held = page.evaluate("() => document.querySelector('#task-input').value")
    finally:
        session.close()

    assert session.errors == []
    assert there == {
        "folded": False, "leaving": False, "expanded": "true", "drawn": True,
        "hit": True, "focused": True, "value": "draft", "exposed": True,
    }
    moving = motion == "no-preference"
    away = {
        "folded": True, "leaving": moving, "expanded": "false", "drawn": moving,
        "hit": False, "focused": False, "value": "draft",
    }
    assert soon == away
    assert midway == {**away, "exposed": False}
    assert gone == {**away, "leaving": False, "drawn": False, "exposed": False}
    assert back == there
    assert turning["folded"] and turning["leaving"] == moving
    assert again == {**there, "value": "draft!"}
    assert held == "draft!?"


# Record, after every frame from now on, how the rows of the Chats list
# stand: its labels, its project panels, its chats, the tasks of an
# unfolded chat and what an unfolded project without a chat says, each
# under its name (the label's text, the project's or the chat's id,
# "task" and the task's time, "note").  A row of the list is
# among the ``rows``; one that left the list and is still drawn over
# it, fading, among the ``leaving``.  ``top`` and ``left`` are where a
# row is drawn in the list's view, ``opacity`` how opaque (it and what
# it is drawn in), ``place`` where the layout has it (no transform
# counted).  ``scroll`` is the list's scroll offset, ``focus`` the chat
# whose row has the keyboard, ``animations`` how many animations the
# script runs in the panel (the mark of a running task turns by the
# stylesheet) and ``lasts`` how long the longest of them takes from
# its start to its end, in milliseconds.  ``__seeChats`` records the
# frame on screen where a busy machine has not done so yet.
RECORD_CHATS_JS = """() => {
  if (window.top !== window) return;
  const frames = window.__chats = [];
  const round = value => Math.round(value * 100) / 100;
  const name = row => row.dataset.chatId || row.dataset.projectId
    || (row.dataset.day ? row.textContent : row.dataset.ts ? 'task ' + row.dataset.ts : 'note');
  const see = () => {
    const panel = document.querySelector('#sidebar');
    const list = document.querySelector('#history-list');
    if (!list) return;
    const view = list.getBoundingClientRect();
    const focused = document.activeElement.closest('#history-list [data-chat-id]');
    const moving = panel.getAnimations({subtree: true}).filter(animation =>
      animation.playState === 'running' && !animation.animationName
      && !animation.transitionProperty);
    const frame = {
      t: performance.now(), clock: document.timeline.currentTime,
      scroll: list.scrollTop, focus: focused && focused.dataset.chatId,
      animations: moving.length,
      lasts: Math.max(0, ...moving.map(
        animation => animation.effect.getComputedTiming().endTime)),
      rows: {}, leaving: {},
    };
    for (const row of panel.querySelectorAll('.history-day-sep, .history-project,'
      + ' .history-project-note, .history-chat-group, .sidebar-item')) {
      const box = row.getBoundingClientRect();
      if (!box.height || box.bottom <= view.top || box.top >= view.bottom) continue;
      let [shift, opacity] = [0, 1];
      for (let el = row; el !== panel; el = el.parentElement) {
        const style = getComputedStyle(el);
        shift += new DOMMatrixReadOnly(style.transform).f;
        opacity *= parseFloat(style.opacity);
      }
      (list.contains(row) ? frame.rows : frame.leaving)[name(row)] = {
        top: round(box.top - view.top), left: round(box.left - view.left),
        opacity: round(opacity), place: round(box.top - view.top - shift),
      };
    }
    frames.push(frame);
  };
  window.__seeChats = () => {
    const last = frames[frames.length - 1];
    if (!last || last.clock !== document.timeline.currentTime) see();
  };
  (""" + EVERY_FRAME_JS + """)(see);
}"""

# A daemon that lists its chats as the test says (``__change``): the
# first page of its list loses the chats named by ``drop`` and all but
# the first ``keep``, has the task of the chat ``pin`` pinned, names
# the chats of ``name`` as it says and gets, at its top, a copy of its
# first chat changed as ``add`` says.  The
# answer is changed on its way to the page, which hears it after this
# script; ``__listed`` counts the first pages that passed.  The frame
# on screen is recorded by then (``__seeChats``): the record before a
# redraw is what the reader saw last, however late its recorder comes.
LIST_CHATS_JS = """(() => {
  if (window.top !== window) return;
  window.__listed = 0;
  window.addEventListener('message', event => {
    const answer = event.data;
    if (!answer || answer.type !== 'history' || answer.offset) return;
    const {add, drop = [], keep = Infinity, pin, name = {}} = window.__change || {};
    answer.sessions = answer.sessions.filter(row => !drop.includes(row.id)).slice(0, keep);
    for (const row of answer.sessions) {
      row.is_pinned = row.id === pin;
      row.chat_summary = name[row.id] || row.chat_first_task;
    }
    if (add) answer.sessions.unshift(Object.assign({}, answer.sessions[0], add));
    window.__listed += 1;
    window.__seeChats();
  }, true);
})()"""

# Change what that daemon lists from now on, and send its news of a
# task, at which the page lists its chats again.  Returns how many
# frames were recorded before.
CHANGE_CHATS_JS = """change => {
  window.__change = change;
  window.postMessage({type: 'tasks_updated'}, '*');
  return window.__chats.length;
}"""

# Change the list in place, the frame on screen recorded first: press
# the element ``selector``, or set that box of the Filter menu to
# ``value`` as its picker does.  Returns how many frames were recorded
# before.
IN_PLACE_JS = """([selector, value]) => {
  window.__seeChats();
  const el = document.querySelector(selector);
  if (value === null) el.click();
  else {
    el.value = value;
    el.dispatchEvent(new Event('change', {bubbles: true}));
  }
  return window.__chats.length;
}"""

# Whether the newest frame recorded since frame ``since`` shows the row
# ``name`` in the list (or, with ``present`` false, no such row) and,
# with ``settled``, nothing that still moves or fades.
SHOWN_JS = """([since, name, present, settled]) => {
  const frame = window.__chats.length > since && window.__chats[window.__chats.length - 1];
  return frame && (name in frame.rows) === present
    && !(settled && (frame.animations || Object.keys(frame.leaving).length));
}"""

# A chat that the daemon lists over its other chats, newer than they
# are: while its task runs, and when the task is over.
RUNNING_CHAT = {
    "id": "chat-new", "task_id": "2000", "title": "A new task", "chat_first_task": "A new task",
    "chat_summary": "A new task", "timestamp": 1796127000, "is_running": True,
    "chat_running": True,
}
ENDED_CHAT = RUNNING_CHAT | {"is_running": False, "chat_running": False}

# A second task of the daemon's first chat, over two days after the
# first (another day in every time zone), and the rows of that chat's
# two tasks.
NEXT_TASK = {"task_id": "2001", "endTs": 1796299800000}
FIRST_ROW, NEXT_ROW = "task 1796126400", "task 1796299800"

# Scroll the Chats list until the newest task of the daemon's first
# chat is above its view, by a pixel.
PAST_TASK_JS = """() => {
  const list = document.querySelector('#history-list');
  const row = list.querySelector('[data-chat-id="chat0000"] > .history-chat-body > .sidebar-item');
  list.scrollTop += row.getBoundingClientRect().bottom - list.getBoundingClientRect().top + 1;
}"""

# Whether the Chats list, laid out and as slow as it was, is off the
# screen: the window is as narrow as a phone, whose Chats card is away.
AWAY_JS = """() => {
  const list = document.querySelector('#history-list');
  return list.clientHeight > 0 && list.getBoundingClientRect().right <= 0
    && parseFloat(getComputedStyle(list).getPropertyValue('--dur-slow')) > 0;
}"""

# How long everything of the page takes to come, in milliseconds.
COME_MS = 120

# The fold button of that chat, the fold button of the first project
# and the From box of the Filter menu's dates.
CHAT_FOLD = '#history-list [data-chat-id="chat0000"] .history-chat-collapse'
PROJECT_FOLD = '#history-list [data-project-id="project0"] .history-project-collapse'
FROM_DAY = "#hf-from"

# The rows a visit kept, as a visit before the newest chat kept them.
STALE_CHATS_JS = """() => {
  const kept = JSON.parse(localStorage.getItem('sorcar-history-page1'));
  kept.sessions.shift();
  localStorage.setItem('sorcar-history-page1', JSON.stringify(kept));
}"""

# A daemon whose first page of the Chats list reaches the page five
# frames after the list has drawn a chat (one that a visit kept).
HOLD_CHATS_JS = """(() => {
  if (window.top !== window) return;
  let held = null;
  let drawn = 0;
  window.addEventListener('message', event => {
    if (drawn >= 5 || !event.data || event.data.type !== 'history') return;
    event.stopImmediatePropagation();
    held = event.data;
  }, true);
  const frame = () => {
    if (document.querySelector('#history-list [data-chat-id]')) drawn += 1;
    if (drawn < 5) requestAnimationFrame(frame);
    else if (held) window.postMessage(held, '*');
  };
  requestAnimationFrame(frame);
})()"""

# A reader of the Chats list: the list is scrolled a little, and the
# row of the third chat has the keyboard.  The page gives its text box
# the keyboard at its start and again 0.1 s and 0.3 s later
# (focusInputWithRetry): the reader comes after that.
STARTED_JS = "() => document.activeElement.id === 'task-input'"
READ_CHATS_JS = """() => {
  document.querySelector('#history-list').scrollTop = 20;
  document.querySelector('#history-list [data-chat-id="chat0002"] .history-chat-header')
    .focus({preventScroll: true});
}"""

# The list is scrolled past its first rows, and the daemon lists no
# project any more.
GO_PROJECTS_JS = """() => {
  document.querySelector('#history-list').scrollTop = 100;
  window.postMessage({type: 'projects', projects: []}, '*');
}"""

# The daemon lists a project again, without a chat.
PROJECT_JS = """() => window.postMessage({type: 'projects', chatProjects: {}, projects: [{
  id: 'project0', name: 'Storefront', description: '', isPinned: false, settings: {},
  createdAt: 1796040000, updatedAt: 1796040000,
}]}, '*')"""

# The slow changes of the page take a second, and the second and the
# third chat of the list are unfolded: each shows its task.
SLOW_CHATS_JS = """() => {
  document.documentElement.style.setProperty('--dur-slow', '1s');
  for (const chat of ['chat0001', 'chat0002']) {
    document.querySelector(`#history-list [data-chat-id="${chat}"] .history-chat-collapse`).click();
  }
}"""


def _watch_chats(session: Any, *scripts: str) -> Any:
    """Load the page of *session* again, its Chats list recorded and its daemon's the test's.

    Args:
        session: An open page.
        scripts: What else the page runs before its own scripts.

    Returns:
        The page, once the daemon's first page of the list has reached it.
    """
    for script in (*scripts, LIST_CHATS_JS, f"({RECORD_CHATS_JS})()"):
        session.context.add_init_script(script)
    session.page.reload(wait_until="load")
    session.page.wait_for_function("() => window.__listed", timeout=15000)
    return session.page


def _change_chats(
    page: Any, change: dict[str, Any] | list[Any] | None, name: str, present: bool,
    settled: bool = True,
) -> tuple[list[dict[str, Any]], int]:
    """Have the daemon list its chats as *change* says and wait until the page shows it.

    Args:
        page: A page that records its Chats list (``RECORD_CHATS_JS``).
        change: What ``CHANGE_CHATS_JS`` changes; for a change that the page makes in
            place, what ``IN_PLACE_JS`` presses or sets (a selector and a value); None
            where the page asks by itself.
        name: The row of the list that tells the change.
        present: Whether the change lists that row, or takes it off the list.
        settled: Wait until nothing of the list moves or fades any more.

    Returns:
        The frames recorded so far, and the index of the first that shows the change.
    """
    if isinstance(change, list):
        since = page.evaluate(IN_PLACE_JS, change)
    else:
        since = page.evaluate(CHANGE_CHATS_JS, change) if change else 0
    page.wait_for_function(SHOWN_JS, arg=[since, name, present, settled], timeout=15000)
    page.wait_for_timeout(100 if settled else 0)
    frames = page.evaluate("() => window.__chats")
    shows = (index for index in range(since, len(frames))
             if (name in frames[index]["rows"]) == present)
    return frames, next(shows)


def _in_steps(
    frames: list[dict[str, Any]], start: int, slow: float, glides: bool = True
) -> None:
    """Assert that the rows of the Chats list go from where they were to their places in steps.

    Args:
        frames: What ``RECORD_CHATS_JS`` recorded, up to a frame that shows the list at rest.
        start: The index of the first frame that shows the list as redrawn.
        slow: How long the slow changes of the page take, in milliseconds.
        glides: Whether the change moves a row.  Where it moves none (a list that is
            filled, rows that come or leave under the others) the change takes the
            time in which everything of the page comes.
    """
    before, change, last = frames[start - 1], frames[start], frames[-1]
    # The frame that redraws the list draws every row that was seen
    # where it was, and one that was fading in about as opaque as it
    # was: one that stays, at the start of its glide (the layout has
    # it in its new place, and changes in no later frame); one that
    # left, over the list.
    drawn = change["leaving"] | change["rows"]
    assert [
        (name, row, drawn.get(name)) for name, row in before["rows"].items()
        if name not in drawn or abs(drawn[name]["top"] - row["top"]) > MOVE_PX
        or drawn[name]["opacity"] - row["opacity"] > (1 - row["opacity"]) * 0.6
    ] == []
    moved = [name for name, row in change["rows"].items()
             if abs(row["top"] - row["place"]) > MOVE_PX]
    assert bool(moved) == glides, moved
    assert [
        (index, name) for index in range(start, len(frames))
        for name, row in frames[index]["rows"].items()
        if name in last["rows"] and abs(row["place"] - last["rows"][name]["place"]) > MOVE_PX
    ] == []
    # From there no row hops, and none moves in a frame that animates nothing.
    for name in set(last["rows"]) | set(drawn):
        # The shorter header can bring a row back at the foot of the list
        # while its old copy is still fading out. Neither copy may hop.
        if name in before["leaving"] and name in change["rows"] and name not in before["rows"]:
            assert name in change["leaving"] and change["rows"][name]["opacity"] == 0
            for layer in ("rows", "leaving"):
                seen = [frame for frame in frames[start - 1:] if name in frame[layer]]
                tops = [frame[layer][name]["top"] for frame in seen]
                clocks = [frame["clock"] for frame in seen]
                assert _hops(tops, clocks=clocks) == [], (name, layer, tops)
            continue
        seen = [frame for frame in frames[start - 1:]
                if name in frame["rows"] or name in frame["leaving"]]
        tops = [(frame["leaving"] | frame["rows"])[name]["top"] for frame in seen]
        assert _hops(tops, clocks=[frame["clock"] for frame in seen]) == [], (name, tops)
    assert [
        (index, name) for index in range(start, len(frames))
        if not (frames[index]["animations"] or frames[index - 1]["animations"])
        for name, row in frames[index]["rows"].items()
        if abs(row["top"] - frames[index - 1]["rows"].get(name, row)["top"]) > MOVE_PX
    ] == []
    # A row that is new to the view fades in, one that left fades out
    # (one that left before goes on fading),
    for name in set(change["rows"]) - set(before["rows"]):
        shown = [frame["rows"][name]["opacity"] for frame in frames[start:]
                 if name in frame["rows"]]
        assert shown[0] < 1 and shown == sorted(shown) and shown[-1] == 1, (name, shown)
    for name in change["leaving"]:
        faded = [frame["leaving"][name]["opacity"] for frame in frames[start:]
                 if name in frame["leaving"]]
        assert faded[-1] < faded[0] and faded == sorted(faded, reverse=True), (name, faded)
    # in the time of the page's slow changes; then every row is in its
    # place, opaque, and nothing is left of those that faded.  The
    # longest of the change's animations says how long it takes at
    # most (``lasts``): the time from the frame that draws its start
    # to the first that shows the list at rest is longer by the frames
    # a busy machine starts an animation late and draws late, and is
    # the least the change was seen for.
    rest = next(index for index in range(start, len(frames))
                if not (frames[index]["animations"] or frames[index]["leaving"]))
    least, most = (FOLLOWABLE_MS, slow) if glides else (0, COME_MS)
    lasted = frames[rest]["t"] - change["t"]
    lasts = max(frame["lasts"] for frame in frames[start:rest + 1])
    assert least <= lasted and lasts <= most, (lasted, lasts)
    assert not (last["animations"] or last["leaving"])
    assert [
        name for name, row in last["rows"].items()
        if row["top"] != row["place"] or row["opacity"] != 1
    ] == []


def _unrun(cdp: Any, mark: str) -> list[str]:
    """Return the lines of the region *mark* of ``main.js`` that Chromium did not run in full.

    The region lies between ``// <mark>:start`` and ``// <mark>:end``; a line counts
    when it holds something (a statement, a branch of a condition) that the page of
    *cdp* ran not once since its ``Profiler.startPreciseCoverage``.
    """
    scripts = cdp.send("Profiler.takePreciseCoverage")["result"]
    # The newest script first: those of a page that was loaded again are gone.
    for script in sorted(scripts, key=lambda script: -int(script["scriptId"])):
        source = cdp.send("Debugger.getScriptSource", {"scriptId": script["scriptId"]})
        text: str = source["scriptSource"]
        start = text.find(f"// {mark}:start")
        if start < 0:
            continue
        end = text.index(f"// {mark}:end")
        ran = [True] * (end - start)
        # An inner range (a block, a function) comes after the range around it.
        ranges = [span for function in script["functions"] for span in function["ranges"]]
        for span in sorted(ranges, key=lambda span: (span["startOffset"], -span["endOffset"])):
            low, high = max(span["startOffset"], start), min(span["endOffset"], end)
            if low < high:
                ran[low - start:high - start] = [span["count"] > 0] * (high - low)
        lines, offset = [], 0
        for line in text[start:end].splitlines(keepends=True):
            if not all(ran[offset:offset + len(line)]):
                lines.append(line.strip())
            offset += len(line)
        return lines
    raise AssertionError(f"the page ran no script with the region {mark}")


@pytest.mark.parametrize("change", ["a chat starts", "a chat ends", "a stale cache"])
def test_a_change_of_the_chats_list_moves_its_rows_in_steps(
    playwright: Any, page_url: str, change: str
) -> None:
    """The frame that redraws the list draws its rows where they were; they move from there.

    A chat that starts is listed under "Running", over the others; one that ends
    leaves that section for its day's; and the rows a visit kept give way to the
    daemon's, which list one chat more.  The list keeps its scroll offset, and the
    row that has the keyboard keeps it.
    """
    session = _harness("session").Session(playwright, page_url, "desktop")
    try:
        if change == "a stale cache":
            session.page.wait_for_function(KEPT_CHATS_JS)
            session.page.evaluate(STALE_CHATS_JS)
            page = _watch_chats(session, HOLD_CHATS_JS)
            frames, start = _change_chats(page, None, "chat0000", True)
        else:
            page = _watch_chats(session)
            page.wait_for_function(STARTED_JS)
            page.wait_for_timeout(400)
            page.evaluate(READ_CHATS_JS)
            frames, start = _change_chats(page, {"add": RUNNING_CHAT}, "chat-new", True)
            if change == "a chat ends":
                frames, start = _change_chats(page, {"add": ENDED_CHAT}, "Running", False)
        slow = page.evaluate(SLOW_MS_JS)
    finally:
        session.close()

    assert session.errors == []
    _in_steps(frames, start, slow)
    before, redrawn = frames[start - 1], frames[start]
    if change == "a stale cache":
        assert "chat0001" in before["rows"] and "chat0000" not in before["rows"]
    else:
        read = {(frame["scroll"], frame["focus"]) for frame in frames[start - 1:]}
        assert read == {(20, "chat0002")}
        assert ("Running" in redrawn["leaving"]) == (change == "a chat ends")
        assert ("Running" in redrawn["rows"]) == (change == "a chat starts")


def test_a_change_of_the_chats_list_is_there_at_once_under_reduced_motion(
    playwright: Any, page_url: str
) -> None:
    """With ``prefers-reduced-motion`` the frame that redraws the list draws it as it stays."""
    session = _harness("session").Session(playwright, page_url, "desktop")
    try:
        session.page.emulate_media(reduced_motion="reduce")
        page = _watch_chats(session)
        frames, start = _change_chats(page, {"add": RUNNING_CHAT}, "chat-new", True)
    finally:
        session.close()

    assert session.errors == []
    assert not any(frame["animations"] or frame["leaving"] for frame in frames)
    assert all(frame["rows"] == frames[start]["rows"] for frame in frames[start:])
    assert [
        name for name, row in frames[start]["rows"].items()
        if row["top"] != row["place"] or row["opacity"] != 1
    ] == []


# Remember the panels of the chats of the list, their headers and the
# rows of their tasks as the elements they are, and hear every blur and
# focus of the page from now on.
MARK_CHATS_JS = """() => {
  const heard = window.__heard = [];
  for (const type of ['blur', 'focus']) {
    document.addEventListener(type, () => heard.push(type), true);
  }
  window.__focused = document.activeElement;
  window.__marked = Array.from(document.querySelectorAll('#history-list .history-chat-group,'
    + ' #history-list .history-chat-header, #history-list .sidebar-item'));
}"""

# A phone shows its Chats card.
ON_CHATS_JS = """() => {
  const el = document.elementFromPoint(innerWidth / 2, innerHeight / 2);
  return !!el && !!el.closest('#sidebar');
}"""

# What the list shows of them: by chat, how many of the elements
# remembered it still holds (``same``); what was heard; whether the
# element that had the keyboard has it; the list's chats in its order,
# the title of its first daemon chat and its scroll offset.
SAME_CHATS_JS = """() => {
  const list = document.querySelector('#history-list');
  const same = {};
  for (const el of window.__marked) {
    const chat = el.closest('[data-chat-id]').dataset.chatId;
    same[chat] = (same[chat] || 0) + Number(list.contains(el));
  }
  return {
    same, heard: window.__heard, focused: document.activeElement === window.__focused,
    chats: Array.from(list.querySelectorAll('.history-chat-group'), chat => chat.dataset.chatId),
    title: list.querySelector('[data-chat-id="chat0000"] .history-chat-title').textContent,
    scroll: list.scrollTop,
  };
}"""


@pytest.mark.parametrize("profile", ["desktop", "phone"])
def test_a_change_of_the_chats_list_keeps_the_rows_that_did_not_change(
    playwright: Any, page_url: str, profile: str
) -> None:
    """A chat that the daemon lists as it did keeps its panel, with all that is in it.

    The daemon lists its chats with another title for the first, then without the
    second, then with a new chat over them all.  Each list shows what changed, in the
    daemon's order, and the panel of every other chat, its header and the row of its
    task are the elements they were: the header that has the keyboard hears neither a
    blur nor a focus, and the list stays scrolled where its reader left it.
    """
    session = _harness("session").Session(playwright, page_url, profile)
    named = {"name": {"chat0000": "Another title"}}
    changes = [named, named | {"drop": ["chat0001"]},
               named | {"drop": ["chat0001"], "add": ENDED_CHAT}]
    shows = []
    try:
        page = _watch_chats(session)
        if profile == "phone":
            # A finger turns to the Chats card, which is away at first.
            scenarios = _harness("scenarios")
            low, high, ms = scenarios.SLOW_DRAG
            page.wait_for_timeout(400)
            session.drag(low, scenarios.SWIPE_Y, high, scenarios.SWIPE_Y, ms)
            page.wait_for_function(ON_CHATS_JS)
        else:
            page.wait_for_function(STARTED_JS)
        page.wait_for_timeout(400)
        page.evaluate(READ_CHATS_JS)
        page.evaluate(MARK_CHATS_JS)
        for change in changes:
            listed = page.evaluate("() => window.__listed")
            page.evaluate(CHANGE_CHATS_JS, change)
            page.wait_for_function("listed => window.__listed > listed", arg=listed)
            shows.append(page.evaluate(SAME_CHATS_JS))
    finally:
        session.close()

    assert session.errors == []
    kept = {f"chat{index:04d}": 3 for index in range(2, 50)}
    firsts = (["chat0000", "chat0001"], ["chat0000"], ["chat-new", "chat0000"])
    for shown, first in zip(shows, firsts):
        assert shown["chats"] == first + sorted(kept)
        assert {chat: shown["same"][chat] for chat in kept} == kept
        assert (shown["heard"], shown["focused"], shown["scroll"]) == ([], True, 20)
        assert shown["title"] == "Another title"
    assert [shown["same"]["chat0001"] for shown in shows] == [3, 0, 0]


# A page that starts slowly, as on a busy machine: its `ready` goes out
# 30 ms late, so the answer to the command before it (the projects) is
# due before the daemon lets the page in.  ``__answers`` tells the
# order in which the two reach the page.
SLOW_START_JS = """(() => {
  if (window.top !== window) return;
  window.__answers = [];
  window.addEventListener('message', event => {
    const type = event.data && event.data.type;
    if (type === 'daemonStatus' || type === 'projects') window.__answers.push(type);
  }, true);
  let acquire;
  Object.defineProperty(window, 'acquireTransport', {
    get: () => acquire,
    set(daemon) {
      acquire = () => {
        const transport = daemon();
        const post = transport.postMessage;
        transport.postMessage = command => {
          const late = performance.now() + (command.type === 'ready' ? 30 : 0);
          while (performance.now() < late);
          post(command);
        };
        return transport;
      };
    },
  });
})()"""


def test_a_phone_that_starts_slowly_lists_its_chats(playwright: Any, page_url: str) -> None:
    """The harness's daemon answers no command before it lets the page in, as the real one.

    The page asks for its projects before it says ``ready``.  The real transport sends
    both when the daemon lets the page in (``transport.js``, at ``auth_ok``), so the
    projects reach an app that is on screen.  A phone, whose Chats card is away, asks
    for the first page of its list when they do, and for nothing while the app is off
    screen: projects that came first left its list empty for good.
    """
    session = _harness("session").Session(playwright, page_url, "phone")
    try:
        answers = _watch_chats(session, SLOW_START_JS).evaluate("() => window.__answers")
    finally:
        session.close()

    assert session.errors == []
    assert answers == ["daemonStatus", "projects"]


def test_a_second_change_of_the_chats_list_starts_from_where_its_rows_are_drawn(
    playwright: Any, page_url: str
) -> None:
    """Rows on their way go on from where the frame before drew them, in every kind of row.

    The slow changes take a second here, so that the daemon's next list finds the
    rows of the list on their way on any machine.  An unfolded chat moves with its
    task and, deleted, fades with it; a task that is pinned glides out of its chat's
    panel, to the side as well; and the rows of a list that the daemon empties fade
    over its words.  A list without a chat is filled as a whole: its rows fade in
    where they stay.  A change that the page makes in place is shown so too: a panel
    that its fold button unfolds or folds shows or hides what is in it as one, and
    the rows that a filter hides fade where they are (those of a panel that it hides
    in that panel, whose rows above the view stay out of sight) and come back so.
    A list that is off the screen changes at once, and so does the list of a reader
    who wants no motion.
    Chromium runs every line of the code that does it.
    """
    session = _harness("session").Session(playwright, page_url, "desktop")
    try:
        for command in ("Debugger.enable", "Profiler.enable"):
            session.cdp.send(command)
        session.cdp.send("Profiler.startPreciseCoverage", {"callCount": True, "detailed": True})
        # Exercise the instant redraw on the first list, without relying
        # on whether it arrived before the sidebar was laid out.
        session.page.emulate_media(reduced_motion="reduce")
        page = _watch_chats(session)
        page.emulate_media(reduced_motion="no-preference")
        page.evaluate(SLOW_CHATS_JS)
        _change_chats(page, {"add": RUNNING_CHAT}, "chat-new", True, settled=False)
        ended, second = _change_chats(page, {"add": ENDED_CHAT}, "Running", False)
        pin = {"add": ENDED_CHAT, "drop": ["chat0001"], "pin": "chat0002"}
        pinned, third = _change_chats(page, pin, "chat0001", False)
        page.evaluate(GO_PROJECTS_JS)
        frames, fourth = _change_chats(page, {"keep": 0}, "chat0003", False)
        filled, fifth = _change_chats(page, {"keep": 9}, "chat0003", True)
        page.evaluate(PROJECT_JS)
        _change_chats(page, None, "project0", True)
        folds = [
            _change_chats(page, [PROJECT_FOLD, None], "note", True),
            _change_chats(page, [PROJECT_FOLD, None], "note", False),
            _change_chats(page, [CHAT_FOLD, None], FIRST_ROW, True),
        ]
        _change_chats(page, {"keep": 14, "add": NEXT_TASK}, NEXT_ROW, True)
        filters = [
            _change_chats(page, [FROM_DAY, "2026-12-03"], FIRST_ROW, False),
            _change_chats(page, [FROM_DAY, ""], FIRST_ROW, True),
            _change_chats(page, [FROM_DAY, "2026-12-05"], NEXT_ROW, False),
            _change_chats(page, [FROM_DAY, ""], NEXT_ROW, True),
        ]
        # The newest task of the first chat is above the view now: the
        # filter hides that chat's panel, of which the other task was seen.
        page.evaluate(PAST_TASK_JS)
        page.wait_for_timeout(100)
        filters += [
            _change_chats(page, [FROM_DAY, "2026-12-05"], FIRST_ROW, False),
            _change_chats(page, [FROM_DAY, ""], FIRST_ROW, True),
        ]
        folds.append(_change_chats(page, [CHAT_FOLD, None], FIRST_ROW, False))
        page.set_viewport_size({"width": 390, "height": 800})
        page.wait_for_function(AWAY_JS)
        away, sixth = _change_chats(page, [CHAT_FOLD, None], FIRST_ROW, True)
        slow = page.evaluate(SLOW_MS_JS)
        # A reader who wants no motion folds that chat again: the slow
        # changes take no time for them, once the second that the test
        # gave those changes is taken back.
        page.emulate_media(reduced_motion="reduce")
        page.evaluate("() => document.documentElement.style.removeProperty('--dur-slow')")
        still, seventh = _change_chats(page, [CHAT_FOLD, None], FIRST_ROW, False)
        unrun = _unrun(session.cdp, "historyglide-coverage")
    finally:
        session.close()

    assert session.errors == []
    assert ended[second - 1]["animations"]
    _in_steps(ended, second, slow)
    _in_steps(pinned, third, slow)
    task = "task 1796121600"
    lefts = [frame["rows"][task]["left"] for frame in pinned[third - 1:]]
    assert abs(lefts[1] - lefts[0]) <= MOVE_PX < abs(lefts[-1] - lefts[0]), lefts
    assert _hops(lefts) == []
    # The emptied list says so at once, under its rows, which fade where they were
    # (as its projects, which left a moment before, go on fading).
    seen = frames[fourth - 1]["leaving"] | frames[fourth - 1]["rows"]
    gone = frames[fourth]["leaving"]
    assert set(gone) == set(seen) and not frames[fourth]["rows"]
    assert [name for name in gone if abs(gone[name]["top"] - seen[name]["top"]) > MOVE_PX] == []
    assert not (frames[-1]["rows"] or frames[-1]["leaving"])
    _in_steps(filled, fifth, slow, glides=False)
    for folded, at in folds:
        _in_steps(folded, at, slow)
    for filtered, at in filters:
        _in_steps(filtered, at, slow, glides=False)
    for at_once, at in ((away, sixth), (still, seventh)):
        assert not any(frame["animations"] or frame["leaving"] for frame in at_once[at - 1:])
    assert unrun == []


# The first chat of the Chats list whose title takes two lines, and the
# chat that is listed under it.
TWO_LINES_JS = """() => {
  const chats = Array.from(document.querySelectorAll('#history-list .history-chat-group'));
  const one = Math.min(...chats.map(chat => chat.offsetHeight));
  const two = chats.findIndex(chat => chat.offsetHeight > one);
  return [chats[two].dataset.chatId, chats[two + 1].dataset.chatId];
}"""

# Scroll the Chats list down until the first of its chats that showed
# less than ``edge`` px of itself over the list's lower edge shows that
# much; returns that chat, once a frame has drawn the list so.
EDGE_CHATS_JS = """edge => new Promise(drawn => {
  const list = document.querySelector('#history-list');
  const shown = list.getBoundingClientRect().bottom - edge;
  const chat = Array.from(list.querySelectorAll('.history-chat-group'))
    .find(row => row.getBoundingClientRect().top >= shown);
  list.scrollTop += chat.getBoundingClientRect().top - shown;
  requestAnimationFrame(() => requestAnimationFrame(() => drawn(chat.dataset.chatId)));
})"""


def _resized(page: Any, name: str) -> tuple[list[dict[str, Any]], int]:
    """Wait until the Chats list of *page* rests after a row of it changed its height.

    Args:
        page: A page that records its Chats list (``RECORD_CHATS_JS``), the change made.
        name: A row of the list under the one that changed.

    Returns:
        The frames recorded so far, and the index of the last in which the layout has
        the row *name* in another place than in the frame before.
    """
    since = page.evaluate("() => window.__chats.length")
    page.wait_for_function(SHOWN_JS, arg=[since, name, True, True], timeout=15000)
    page.wait_for_timeout(100)
    frames = page.evaluate("() => window.__chats")
    places = [frame["rows"].get(name, {"place": 0})["place"] for frame in frames]
    return frames, max(
        index for index in range(1, len(frames))
        if abs(places[index] - places[index - 1]) > MOVE_PX
    )


def test_a_chat_renamed_in_the_chats_list_moves_the_rows_under_it_in_steps(
    playwright: Any, page_url: str
) -> None:
    """The box a chat is renamed in is one line high: the rows under a title of two lines glide.

    They glide up as the box opens and down as it closes on the title, and a row
    that the closing box moves out of the view glides out of it, a row of the list still.
    """
    session = _harness("session").Session(playwright, page_url, "desktop")
    try:
        page = _watch_chats(session)
        chat, under = page.evaluate(TWO_LINES_JS)
        page.dblclick(f'#history-list [data-chat-id="{chat}"] .history-chat-title')
        opened, first = _resized(page, under)
        edge = page.evaluate(EDGE_CHATS_JS, 5)
        page.keyboard.press("Enter")
        closed, second = _resized(page, under)
        listed = page.locator(f'#history-list [data-chat-id="{edge}"]').count()
        slow = page.evaluate(SLOW_MS_JS)
    finally:
        session.close()

    assert session.errors == []
    _in_steps(opened, first, slow)
    _in_steps(closed, second, slow)
    assert edge in closed[second]["rows"] and edge not in closed[-1]["rows"] and listed == 1
    assert not any(frame["leaving"] for frame in closed)


# Record, at every frame from now on, how the surface *selector* stands:
# whether it has a box, how opaque it is, where its box begins and
# whether it takes a press; and, in the first frame that it takes no
# press in and is still drawn, whether a line of it takes the keyboard
# (`reached`; null in every other frame).
RECORD_SURFACE_JS = """selector => {
  const surface = document.querySelector(selector);
  const frames = window.__surface = [];
  let tried = false;
  const tick = () => {
    const style = getComputedStyle(surface);
    const box = surface.getBoundingClientRect();
    const drawn = surface.getClientRects().length > 0;
    const pressed = style.pointerEvents !== 'none';
    let reached = null;
    if (drawn && !pressed && !tried) {
      tried = true;
      const line = Array.from(surface.querySelectorAll('button, input, [tabindex]'))
        .find(el => !el.disabled && el.getClientRects().length > 0);
      const before = document.activeElement;
      line.focus({preventScroll: true});
      reached = document.activeElement === line;
      if (reached) before.focus({preventScroll: true});
    }
    frames.push({
      drawn, opacity: Number(style.opacity), left: box.left, top: box.top, pressed, reached,
    });
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}"""


@pytest.mark.parametrize("motion", ["no-preference", "reduce"])
@pytest.mark.parametrize("profile", ["desktop", "phone"])
@pytest.mark.parametrize(
    ("opener", "surface"),
    [
        ("#more-btn", "#more-menu"),
        ("#model-btn", "#model-dropdown"),
        ("#chat-workdir-wrap .strip-select-btn", "#chat-workdir-wrap .search-select"),
    ],
)
def test_a_menu_that_is_shut_fades_out_where_it_stood(
    playwright: Any, page_url: str, profile: str, motion: str, opener: str, surface: str
) -> None:
    """The More menu, the list of models and a drop-down's list go as they came, by their opacity.

    From the press that shuts it the surface takes no press and no
    key; it stays where it stood, less opaque from frame to frame, and
    is gone once it is clear.  Under reduced motion it is gone with
    the press.
    """
    session = _harness("session").Session(playwright, page_url, profile)
    try:
        session.page.emulate_media(reduced_motion=motion)
        _bring_composer(session)
        session.begin()
        session.phase("open the menu")
        session.press(opener)
        session.wait(400)
        session.page.evaluate(RECORD_SURFACE_JS, surface)
        session.wait(100)
        session.phase("shut the menu")
        session.press(opener)
        session.wait(400)
        frames = session.page.evaluate("() => window.__surface")
        run = _harness("report").summarize(*session.end(False))
    finally:
        session.close()

    assert session.errors == []
    stood = frames[0]
    assert stood["drawn"] and stood["opacity"] == 1 and stood["pressed"]
    shut = next(index for index, frame in enumerate(frames) if not frame["pressed"])
    going = [frame for frame in frames[shut:] if frame["drawn"]]
    assert not frames[-1]["drawn"]
    if motion == "reduce":
        assert going == []
        return
    opacities = [frame["opacity"] for frame in going]
    assert opacities == sorted(opacities, reverse=True), opacities
    assert sum(0 < opacity < 1 for opacity in opacities) >= 2, opacities
    assert [frame["reached"] for frame in going if frame["reached"] is not None] == [False]
    assert all(
        abs(frame["left"] - stood["left"]) < 0.5 and abs(frame["top"] - stood["top"]) < 0.5
        for frame in going
    ), (stood, going)
    name = surface.split()[-1]
    assert not [pop for pop in run["pops"] if pop["element"].endswith(name)], run["pops"]
