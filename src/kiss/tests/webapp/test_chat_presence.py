# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (module fixtures imported from another test module)
"""E2E tests: nothing of the chat page is there in one frame and gone in the next.

Every test drives the real chat page in headless Chromium the way
``scripts/ui_smoothness`` does (its fake daemon, its desktop and phone
profiles, its scenarios' own steps) and asserts on what was drawn
frame by frame, and on the harness's ``pops``: an element that shows
in the window in one frame and not in the frame before (or the
reverse), with no fade that carries it and nothing drawn in its place.

A task in the compact view, from its first typed character to its end:

* the composer's clear, save and autocomplete buttons fade in with the
  first character and out with the last;
* the Live card fades in when the task is sent; when the task is over
  the card is out of the document at once, and a picture of it fades
  out where it stood while the rows glide to their places;
* under the Live card the view shows the Trajectory line and the
  event the task is at as one line.  That line stays while its text
  changes: the row of the next event is drawn in the place of the row
  that left, in the same frame;
* the row that folds into the Trajectory line at the end leaves as
  the one line its reader saw, not as the whole panel it is.
"""

from __future__ import annotations

import itertools
import json
import subprocess
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from websockets.sync.client import connect

from kiss.tests.webapp.test_chat_follows_beside_content_tab import (
    _CLICK,
    _EACH,
    _PARAGRAPHS,
    _PLAIN,
    _open_page,
    _replay,
    _said,
)
from kiss.tests.webapp.test_chat_smoothness import (
    CHAT_FOLD,
    EVERY_FRAME_JS,
    FRAME_MS,
    FROM_DAY,
    SHOWN_JS,
    _bring_composer,
    _change_chats,
    _harness,
    _watch_chats,
    page_url,  # noqa: F401  (module fixture used by param name)
    playwright,  # noqa: F401  (module fixture used by param name)
)
from kiss.tests.webapp.test_streamed_markdown import (
    DRAWING,
    FORCE_JS,
    STARTED_JS,
    TIMELINE,
    _forced_layouts,
    _open,
)

# How opaque an element is at least when it reads as fully there (the
# harness's own limit).
FULL = 0.99

# Record, after every frame from now on, what is drawn of a task in the
# compact view, each as {top, height, opacity} or null where it has no
# box: the Live card (`card`), the rows after it, the Trajectory line
# aside (`rows`), the pictures of the rows that fold away at the end
# of the task, each with the height of what it holds and the opacity
# of its block (`leaving`), the picture of a row that left the page,
# with the opacity of the block that holds it and whether that block
# can be reached (`picture`), and the composer's clear button
# (`clear`).  `sent` counts the events the daemon has sent, and
# `result` says whether the transcript holds the result of its task.
# A frame is read once it is laid out and before it is painted, as
# FOLDS_JS reads it: a message posted from the frame is handled
# several frames later while the page is busy, as it is when a task
# is sent, and would tell of a later frame under this one's name.
RECORD_JS = """() => {
  const output = document.querySelector('#output');
  const frames = window.__presence = [];
  const round = value => Math.round(value * 10) / 10;
  const seen = el => {
    if (!el || !el.getClientRects().length) return null;
    const box = el.getBoundingClientRect();
    return {
      top: round(box.top), height: round(box.height),
      opacity: Number(getComputedStyle(el).opacity),
    };
  };
  const laidOut = new ResizeObserver(() => {
    const card = document.querySelector('#compact-live');
    const rows = [];
    for (let row = card && card.nextElementSibling; row; row = row.nextElementSibling) {
      if (!row.classList.contains('trajectory') && seen(row)) rows.push(seen(row));
    }
    const host = document.querySelector('#output + .rows-left');
    const picture = seen(host && host.firstElementChild);
    if (picture) {
      Object.assign(picture, {opacity: Number(getComputedStyle(host).opacity), inert: host.inert});
    }
    frames.push({
      sent: window.__daemon.sent,
      running: document.body.classList.contains('task-running'),
      result: !!output.querySelector(':scope > .rc:not(.rc-continue)'),
      card: seen(card),
      rows,
      leaving: Array.from(
        document.querySelectorAll('.folded-home > .rows-left > div > *'),
        row => ({
          top: round(row.getBoundingClientRect().top), height: row.scrollHeight,
          opacity: Number(getComputedStyle(row.closest('.rows-left')).opacity),
        })),
      picture,
      clear: seen(document.querySelector('#input-clear-btn')),
    });
  });
  const tick = () => {
    laidOut.disconnect();
    laidOut.observe(output);
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}"""


@pytest.fixture(scope="module", params=["desktop", "phone"])
def compact_task(request: Any, playwright: Any, page_url: str) -> Iterator[dict[str, Any]]:
    """A task typed, sent, streamed and ended in the compact view: its frames and its pops."""
    scenarios = _harness("scenarios")
    session = _harness("session").Session(playwright, page_url, request.param)
    try:
        session.begin()
        session.page.evaluate(RECORD_JS)
        scenarios.start_task(session, full=False, hold_at=scenarios.BEFORE_RESULT)
        session.phase("stream", moves=scenarios.ROWS, follow=True)
        scenarios.end_task(session, reader=False, events=scenarios.BEFORE_RESULT)
        frames = session.page.evaluate("() => window.__presence")
        raw = session.end(False)[0]
    finally:
        session.close()
    assert session.errors == []
    yield {"frames": frames, "pops": raw["pops"], "events": scenarios.STREAM_EVENTS}


def _end(frames: list[dict[str, Any]]) -> int:
    """Return the index of the first frame that shows the result of the task.

    The compact view of the task ends there: the task reads as over
    from its result on, and its end changes no row.
    """
    return next(index for index, frame in enumerate(frames) if frame["result"])


def _fades(opacities: list[float], rising: bool) -> bool:
    """Whether *opacities*, frame after frame, are one fade: in order, with steps between."""
    return opacities == sorted(opacities, reverse=not rising) and (
        sum(0 < opacity < FULL for opacity in opacities) >= 2
    )


# What `read` tells of the next frames of a machine that draws every
# frame on time, seven at most, as the animations of the page stand:
# each one that runs (one that waits for its first frame too) is set
# on by a frame at a time, and back where it was.  A fade takes 100 ms
# or 120 ms; a machine that runs a hundred other tests draws a frame
# every 200 ms, and its frames show the two ends of a fade and no step
# between, whatever the page does.  A recorder notes the answer with
# its frame (`ahead`), and the time of the animations (`clock`), for
# _on_time.  An animation is set short of its end, where it draws
# what it ends with: one that is set past its end is over, and tells
# the page so (one that plays backwards ends at its start).  An
# endless one (a mark that turns) fades and moves nothing.
# The browser begins the animations that were made in one step at
# one time, unless they are set on while they wait for their first
# frame: on the welcome page the slide of a part (a translate) then
# begins after the animation of the row that makes room (heights),
# one frame after it on an idle machine and 70 ms and more on a busy
# one.  A test of what the page does once such a row has settled
# records without looking ahead (WELCOME_PARTS_JS): main.js takes a
# part that still slides then for one that is still seen (endRowSettle).
AHEAD_JS = """read => {
  const frame = 1000 / 60;
  const runs = [];
  for (const run of document.getAnimations()) {
    const [at, rate] = [run.currentTime, run.playbackRate];
    const end = run.effect ? run.effect.getComputedTiming().endTime : 0;
    const left = rate > 0 ? (end - at) / rate : rate < 0 ? at / -rate : 0;
    if (run.timeline === document.timeline && run.playState === 'running'
        && left > 0 && left !== Infinity) runs.push({run, at, rate, end, left});
  }
  const ahead = [];
  const last = Math.min(8 * frame, Math.max(0, ...runs.map(run => run.left)));
  for (let time = frame; time < last; time += frame) {
    for (const {run, at, rate, end} of runs) {
      run.currentTime = rate > 0
        ? Math.min(at + time * rate, end - 0.01) : Math.max(at + time * rate, 0.01);
    }
    ahead.push(read());
  }
  for (const {run, at} of runs) run.currentTime = at;
  return ahead;
}"""


def _value(frame: dict[str, Any], path: tuple[Any, ...]) -> float:
    """Return what *frame* holds at *path* (keys and indices), 0 for a part that is not there."""
    value: Any = frame
    for key in path:
        if value is None:
            return 0
        value = value[key]
    return value or 0


def _on_time(frames: list[dict[str, Any]], *path: Any) -> list[float]:
    """Return the value at *path* frame after frame, as a machine that draws every frame shows it.

    Two frames that came more than a sixtieth of a second apart have, on
    a machine that keeps up, the frames between them: of what the first
    told of its next frames (``AHEAD_JS``), as many as fit in the time
    between the two, and of those the values that lie between the values
    of the two.  So the steps of a fade that ran its time while the
    machine was busy are told, and one that was cut is not given any: a
    frame that came on time has no frame before the next.

    Args:
        frames: What a recorder noted frame by frame, each with its ``clock`` and ``ahead``.
        path: The keys and indices of the value in a frame: an opacity, a place.
    """
    shown: list[float] = []
    for frame, after in zip(frames, [*frames[1:], None]):
        value = _value(frame, path)
        shown.append(value)
        if after is not None:
            missed = round((after["clock"] - frame["clock"]) / FRAME_MS) - 1
            low, high = sorted((value, _value(after, path)))
            steps = (_value(step, path) for step in frame["ahead"][: max(missed, 0)])
            shown.extend(step for step in steps if low < step < high)
    return shown


def test_a_task_in_the_compact_view_pops_nothing(compact_task: dict[str, Any]) -> None:
    """From the first typed character to the end of the task the harness counts no pop."""
    assert compact_task["pops"] == []


def test_the_buttons_of_the_composer_come_and_go_by_their_opacity(
    compact_task: dict[str, Any],
) -> None:
    """The clear button fades in with the first character and out when the text is sent."""
    shown = [frame["clear"]["opacity"] for frame in compact_task["frames"] if frame["clear"]]
    full = max(index for index, opacity in enumerate(shown) if opacity >= FULL)
    assert _fades(shown[: full + 1], rising=True), shown
    assert _fades(shown[full:], rising=False), shown


def test_the_live_card_fades_in_and_its_picture_fades_out_where_it_stood(
    compact_task: dict[str, Any],
) -> None:
    """The card comes by its opacity; at the end it is gone at once and a picture of it fades."""
    frames = compact_task["frames"]
    gone = _end(frames)
    came = [frame["card"]["opacity"] for frame in frames[:gone] if frame["card"]]
    assert _fades(came[:30], rising=True) and set(came[30:]) == {1}, came[:30]
    # The frame that shows the result has no card any more (nor has a
    # later one), and a picture of it where it stood, which nothing
    # can reach.
    stood, change = frames[gone - 1]["card"], frames[gone]
    assert [frame["card"] for frame in frames[gone:] if frame["card"]] == []
    pictures = [frame["picture"] for frame in frames[gone:] if frame["picture"]]
    assert pictures and pictures[0] == change["picture"]
    assert all(
        picture["inert"] and picture["height"] == stood["height"]
        and abs(picture["top"] - stood["top"]) < 0.5
        for picture in pictures
    ), (stood, pictures)
    assert _fades([picture["opacity"] for picture in pictures], rising=False), pictures
    assert frames[-1]["picture"] is None


def test_the_line_of_the_compact_view_is_never_empty_between_two_events(
    compact_task: dict[str, Any],
) -> None:
    """From its first row on, the compact view of a running task shows a row in every frame."""
    stream = [
        frame for frame in compact_task["frames"]
        if 0 < frame["sent"] < compact_task["events"] - 5
    ]
    first = next(
        index for index, frame in enumerate(stream)
        if any(row["opacity"] >= FULL for row in frame["rows"])
    )
    empty = [
        index for index, frame in enumerate(stream[first:], first)
        if not any(row["opacity"] >= FULL for row in frame["rows"])
    ]
    assert len(stream) - first > 100 and empty == [], (len(stream), first, empty[:5])


def test_the_row_that_folds_away_at_the_end_leaves_as_the_line_it_was(
    compact_task: dict[str, Any],
) -> None:
    """A picture of the last row fades out where it stood, holding no more than its reader saw."""
    frames = compact_task["frames"]
    end = _end(frames)
    line = frames[end - 1]["rows"][0]
    leaving = [frame["leaving"] for frame in frames[end:] if frame["leaving"]]
    assert leaving and frames[end]["leaving"] and not frames[-1]["leaving"]
    assert all(
        row["height"] <= line["height"] + 1 and abs(row["top"] - line["top"]) < 0.5
        for rows in leaving for row in rows
    ), (line, leaving)
    assert _fades([rows[0]["opacity"] for rows in leaving], rising=False), leaving


# Record, after every frame from now on, the button that folds the
# composer away and brings it back: whether the composer is folded
# (`folded`) and still seen on its way out (`leaving`), what the
# button says of itself (`expanded`), and the box, the opacity and the
# icon (the chat bubble or the chevron, which the button holds both)
# of the picture that the page draws of the button when the composer
# comes back (`picture`), else of the button itself (`round`).
DRAWER_JS = """() => {
  const frames = window.__drawer = [];
  const area = document.querySelector('#input-area');
  const button = document.querySelector('#input-drawer-btn');
  const seen = el => {
    const box = el.getBoundingClientRect();
    return {
      box: [box.left, box.top, box.width, box.height].map(Math.round),
      opacity: Number(getComputedStyle(el).opacity),
      icon: ['chat-bubble', 'collapse-chevron'].filter(
        name => getComputedStyle(el.querySelector('.' + name)).display !== 'none').join('+'),
    };
  };
  const channel = new MessageChannel();
  channel.port1.onmessage = () => {
    const picture = document.querySelector('body > button[data-leaving]');
    const folded = area.classList.contains('drawer-collapsed');
    frames.push({
      folded,
      leaving: 'leaving' in area.dataset,
      expanded: button.getAttribute('aria-expanded'),
      round: seen(button),
      picture: picture && {...seen(picture), reach: !picture.inert || !picture.ariaHidden},
    });
  };
  const tick = () => { channel.port2.postMessage(0); requestAnimationFrame(tick); };
  requestAnimationFrame(tick);
}"""


@pytest.mark.parametrize("profile", ["desktop", "phone"])
def test_the_round_button_of_a_folded_composer_fades_out_where_it_stood(
    playwright: Any, page_url: str, profile: str  # noqa: F811
) -> None:
    """A press on it brings the composer back at once; a picture of the button fades out.

    The button wears a chat bubble while it is round and a chevron
    while it is the handle on the composer's edge, which a composer
    of a phone keeps on its way out.
    """
    session = _harness("session").Session(playwright, page_url, profile)
    try:
        # A phone starts with its composer folded: the test folds it itself.
        _bring_composer(session)
        session.begin()
        session.page.evaluate(DRAWER_JS)
        session.wait(100)
        session.press("#input-drawer-btn")
        session.wait(700)
        session.phase("unfold")
        session.press("#input-drawer-btn")
        session.wait(500)
        frames = session.page.evaluate("() => window.__drawer")
        raw = session.end(False)[0]
    finally:
        session.close()
    assert session.errors == []
    fold = next(index for index, frame in enumerate(frames) if frame["folded"])
    back = next(index for index in range(fold, len(frames)) if not frames[index]["folded"])
    stood = frames[back - 1]["round"]
    assert fold > 0 and stood["opacity"] == 1 and frames[back]["expanded"] == "true"
    # The handle has the chevron to its last frame, also in the frames
    # that show a folded composer leaving (a phone's leaves whole, and
    # says "folded" from the press on); the round button has the chat
    # bubble, and so has its picture.
    icons = [
        "round" if frame["folded"] and not frame["leaving"] else "handle" for frame in frames
    ]
    worn = {(icon, frame["round"]["icon"]) for icon, frame in zip(icons, frames)}
    assert worn == {("round", "chat-bubble"), ("handle", "collapse-chevron")}, worn
    assert (profile == "phone") == any(frame["leaving"] for frame in frames[fold:back])
    assert stood["icon"] == "chat-bubble"
    # From the frame that shows the composer as unfolded on, a picture
    # of the button stands where the button stood, out of reach, and
    # fades until it is gone.
    pictures = [frame["picture"] for frame in frames[back:] if frame["picture"]]
    assert pictures and frames[back]["picture"] and frames[-1]["picture"] is None
    assert all(
        picture.items() >= {"box": stood["box"], "icon": "chat-bubble", "reach": False}.items()
        for picture in pictures
    ), pictures
    assert _fades([picture["opacity"] for picture in pictures], rising=False), pictures
    # The harness sees no button come or go at once.
    popped = [pop for pop in raw["pops"] if pop["phase"] == "unfold" and "button" in pop["element"]]
    assert popped == []


# Put window.KissPresence through its calls on boxes of the test and
# return what was seen of each, frame after frame, until its fade was
# over (`opacity`, `display` as the browser has worked it out, and
# `down`: how far under its place the box is drawn), with what the
# page's scripts read of the box right after the call (`at`) and once
# the fade is over (`after`); `fades` names what each animation that
# runs on the box sets.
PRESENCE_JS = """async () => {
  const presence = window.KissPresence;
  const frame = () => new Promise(resolve => requestAnimationFrame(() => resolve()));
  const box = () => {
    const el = document.createElement('div');
    el.style.cssText = 'position: fixed; top: 0; left: 0; width: 100px; height: 40px;';
    document.body.append(el);
    return el;
  };
  const timing = ['offset', 'computedOffset', 'easing', 'composite'];
  const down = set => parseFloat(set.translate.split(' ')[1]) || 0;
  const sets = animation => Object.keys(animation.effect.getKeyframes()[0])
    .filter(name => !timing.includes(name)).join(' ');
  const state = el => ({
    connected: el.isConnected, hidden: el.hidden, inert: el.inert, leaving: 'leaving' in el.dataset,
    fades: el.getAnimations().filter(animation => animation.playState === 'running').map(sets),
  });
  const watch = async (el, frames) => {
    const seen = [];
    for (let i = 0; i < 60 && (frames ? i < frames : el.getAnimations().length); i += 1) {
      await frame();
      const style = getComputedStyle(el);
      seen.push({opacity: Number(style.opacity), display: style.display, down: down(style)});
    }
    return seen;
  };
  const hide = el => { el.hidden = true; };
  const result = {};
  const one = box();
  presence.come(one);
  result.come = {seen: await watch(one), after: state(one)};
  presence.leave(one, hide);
  result.leave = {at: state(one), seen: await watch(one), after: state(one)};
  // A box that leaves is called back: it comes from where it is seen.
  one.hidden = false;
  presence.leave(one, hide);
  const half = await watch(one, 3);
  one.hidden = false;
  presence.come(one);
  result.back = {half, at: state(one), seen: await watch(one), after: state(one)};
  // A box takes the place of one that was still coming.
  const first = box();
  presence.come(first);
  const begun = await watch(first, 3);
  const next = box();
  first.remove();
  presence.follow(next, first);
  result.follow = {begun, seen: await watch(next), old: state(first)};
  // A box is taken off the screen while it comes, and shown again.
  const parked = box();
  presence.come(parked);
  await watch(parked, 3);
  parked.hidden = true;
  presence.halt(parked);
  const halted = state(parked);
  parked.hidden = false;
  presence.come(parked);
  result.halt = {at: halted, seen: await watch(parked), after: state(parked)};
  parked.remove();
  presence.remove(next);
  result.remove = {at: state(next), seen: await watch(next), after: state(next)};
  // A box is taken out of the document while it leaves.
  const taken = box();
  presence.leave(taken, hide);
  await frame();
  taken.remove();
  await watch(taken, 12);
  result.taken = state(taken);
  // A box that was drawn 40px further down slides to its place; one
  // that slides and was drawn 100px further up sets out from there.
  const slid = box();
  presence.slide(slid, 40);
  result.slide = {at: state(slid), seen: await watch(slid), after: state(slid)};
  presence.slide(slid, 40);
  const part = await watch(slid, 3);
  presence.slide(slid, -100);
  const from = slid.getAnimations().map(slide => down(slide.effect.getKeyframes()[0]));
  result.again = {part, from, seen: await watch(slid)};
  one.remove();
  slid.remove();
  return result;
}"""


def test_presence_fades_what_comes_and_leaves_and_switches_the_state_at_once(
    playwright: Any, page_url: str  # noqa: F811
) -> None:
    """The calls of KissPresence (come, leave, follow, halt, remove, slide): one fade a box."""
    session = _harness("session").Session(playwright, page_url, "desktop")
    try:
        seen = session.page.evaluate(PRESENCE_JS)
        session.page.emulate_media(reduced_motion="reduce")
        still = session.page.evaluate(PRESENCE_JS)
    finally:
        session.close()
    assert session.errors == []
    idle = {"connected": True, "hidden": False, "inert": False, "leaving": False, "fades": []}
    # A fade sets the opacity alone: the browser draws it while the page's thread is busy.
    fading = {"fades": ["opacity"]}

    def opacities(step: dict[str, Any]) -> list[float]:
        return [look["opacity"] for look in step["seen"]]

    assert _fades(opacities(seen["come"]), rising=True) and seen["come"]["after"] == idle
    # Hidden for the page's scripts at once and out of reach; drawn until it has faded.
    leave = seen["leave"]
    assert leave["at"] == idle | {"hidden": True, "inert": True} | fading
    assert _fades(opacities(leave)[:-1], rising=False)
    assert [look["display"] for look in leave["seen"][:-1]] == ["block"] * (len(leave["seen"]) - 1)
    assert leave["seen"][-1]["display"] == "none" and leave["after"] == idle | {"hidden": True}
    # Called back half way, it is in reach at once and rises from where it was seen.
    back = seen["back"]
    assert back["at"] == idle | fading
    assert 0 < back["half"][-1]["opacity"] < FULL and back["seen"][0]["opacity"] > 0
    assert _fades(opacities(back), rising=True) and back["after"] == idle
    # The box that follows goes on from where the first had got to, on its own fade.
    follow = seen["follow"]
    assert 0 < follow["begun"][-1]["opacity"] <= follow["seen"][0]["opacity"] < FULL
    assert _fades(opacities(follow), rising=True) and follow["old"]["fades"] == []
    # Halted, a box has no fade left; shown again it comes anew, not with the rest of that fade.
    halt = seen["halt"]
    assert halt["at"] == idle | {"hidden": True} and halt["after"] == idle
    assert _fades(opacities(halt), rising=True) and halt["seen"][0]["opacity"] < 0.3
    # Removed: in the document, marked and out of reach, until it has faded.
    remove = seen["remove"]
    assert remove["at"] == idle | {"inert": True, "leaving": True} | fading
    assert _fades([1.0] + opacities(remove), rising=False)
    assert remove["after"] == idle | {"connected": False}
    assert seen["taken"] == idle | {"connected": False, "hidden": True}
    # Slid: drawn under its place at first, by `translate` alone, and at its place in the end.
    slide = seen["slide"]
    downs = [look["down"] for look in slide["seen"]]
    assert slide["at"] == idle | {"fades": ["translate"]} and slide["after"] == idle
    assert 40 >= downs[0] > downs[1] > 0 == downs[-1] and downs == sorted(downs, reverse=True)
    # A slide under way gives way to the next, which sets out from where the box is seen.
    again = seen["again"]
    under = again["part"][-1]["down"]
    assert 0 < under < 40 and again["from"] == [pytest.approx(under - 100, abs=0.5)]
    ups = [look["down"] for look in again["seen"]]
    assert ups[0] < 0 == ups[-1] and ups == sorted(ups)
    # Where motion is unwanted every call does its whole work at once.
    steps = ("come", "leave", "follow", "halt", "remove", "slide", "again")
    assert [still[step]["seen"] for step in steps] == [[]] * 7 and still["again"]["from"] == []
    assert still["leave"]["at"] == idle | {"hidden": True}
    assert still["remove"]["at"] == idle | {"connected": False}


# What the page's scripts read of the box *el* of the tests below,
# which was made with the id *id*: where it is, how many of its two
# ids a lookup finds, and how many animations run on it.
LOOK_JS = """(el, id) => ({
  connected: el.isConnected, hidden: el.hidden, inert: el.inert, leaving: 'leaving' in el.dataset,
  ids: [el.id, el.firstElementChild.id],
  found: [id, id + '-in'].filter(name => document.getElementById(name)).length,
  display: getComputedStyle(el).display,
  running: el.getAnimations().filter(animation => animation.playState === 'running').length,
})"""
# A box of those tests: it has an id, and so has the button in it.
BOX_JS = """id => {
  const el = document.createElement('div');
  el.id = id;
  el.style.cssText = 'position: fixed; top: 0; left: 0; width: 100px; height: 40px;';
  el.innerHTML = `<button id="${id}-in">x</button>`;
  document.body.append(el);
  return el;
}"""
# Boxes leave and somebody cancels what runs on them: one that is
# removed (`removing`: right after the call; `back`: called back;
# `removed`: its animations cancelled), one that is hidden where it is
# (`left`: its fade cancelled), and an animation of the test's own
# whose end KissPresence.whenOver waits for (`over`: what was called
# when it was cancelled, and when a second one ran to its end).
CANCEL_JS = f"""async () => {{
  const presence = window.KissPresence;
  const look = {LOOK_JS};
  const box = {BOX_JS};
  const frames = async () => {{
    for (let i = 0; i < 3; i += 1) await new Promise(requestAnimationFrame);
  }};
  const result = {{}};
  const named = box('p5-named');
  presence.remove(named);
  result.removing = look(named, 'p5-named');
  presence.come(named);
  result.back = look(named, 'p5-named');
  presence.remove(named);
  await frames();
  for (const animation of named.getAnimations()) animation.cancel();
  await frames();
  result.removed = look(named, 'p5-named');
  const left = box('p5-left');
  presence.leave(left, el => {{ el.hidden = true; }});
  await frames();
  left.getAnimations().find(animation => animation.effect.getKeyframes()[0].opacity).cancel();
  await frames();
  result.left = look(left, 'p5-left');
  left.remove();
  const own = box('p5-own');
  const over = [];
  const first = own.animate({{opacity: [1, 0]}}, {{duration: 5000, fill: 'both'}});
  presence.whenOver(first, animation => over.push(animation === first && 'cancelled'));
  await frames();
  first.cancel();
  await frames();
  const second = own.animate({{opacity: [1, 0]}}, 30);
  presence.whenOver(second, animation => over.push(animation === second && 'finished'));
  await second.finished;
  await frames();
  result.over = over;
  own.remove();
  return result;
}}"""
# Things are under way, each for longer than the test looks: a box
# that is removed and one that is hidden where it is (their fades
# slowed), an animation of the test's own that is waited for and
# takes its box away when it is over, a glide that nobody waits for,
# and a change that a stylesheet eases.
UNDER_WAY_JS = f"""() => {{
  const presence = window.KissPresence;
  const box = {BOX_JS};
  const boxes = window.__boxes = {{
    removed: box('p5-removed'), left: box('p5-left'), own: box('p5-own'),
    glided: box('p5-glided'), eased: box('p5-eased'),
  }};
  window.__over = 0;
  presence.remove(boxes.removed);
  presence.leave(boxes.left, el => {{ el.hidden = true; }});
  for (const el of [boxes.removed, boxes.left]) {{
    for (const fade of el.getAnimations()) fade.playbackRate = 0.001;
  }}
  presence.whenOver(
    boxes.own.animate({{opacity: [1, 0]}}, {{duration: 60000, fill: 'both'}}),
    () => {{ window.__over += 1; boxes.own.remove(); }});
  boxes.glided.animate({{translate: ['0 40px', '0 0']}}, {{duration: 60000, fill: 'backwards'}});
  boxes.eased.style.transition = 'opacity 60s linear';
  getComputedStyle(boxes.eased).opacity;
  boxes.eased.style.opacity = '0';
}}"""
# What has become of them (UNDER_WAY_JS), and whether the page is hidden.
BECAME_JS = f"""() => {{
  const look = {LOOK_JS};
  const boxes = window.__boxes;
  return {{
    removed: look(boxes.removed, 'p5-removed'), left: look(boxes.left, 'p5-left'),
    own: boxes.own.isConnected,
    over: window.__over, glided: getComputedStyle(boxes.glided).translate,
    eased: Number(getComputedStyle(boxes.eased).opacity), hidden: document.hidden,
  }};
}}"""
# What the page's scripts read of a box that nothing leaves or runs on.
IDLE = {"connected": True, "hidden": False, "inert": False, "leaving": False, "running": 0}


def _ended(became: dict[str, Any], hidden: bool) -> None:
    """Assert that nothing of UNDER_WAY_JS is under way any more and nothing of it is left."""
    assert became["hidden"] is hidden
    removed, left = became["removed"], became["left"]
    assert removed == IDLE | {
        "connected": False, "ids": ["p5-removed", "p5-removed-in"], "found": 0, "display": "",
    }, removed
    assert left == IDLE | {
        "hidden": True, "ids": ["p5-left", "p5-left-in"], "found": 2, "display": "none",
    }, left
    # What was waited for was told over, once; the glide and the eased change are at their ends.
    assert (became["own"], became["over"]) == (False, 1)
    assert (became["glided"], became["eased"]) == ("none", 0)


def test_what_leaves_has_no_id_and_ends_however_its_fade_ends(
    playwright: Any, page_url: str  # noqa: F811
) -> None:
    """A removed box has no id while it fades; a cancelled fade or a wish for less motion ends it.

    The same holds for a box that is hidden where it stands.
    """
    session = _harness("session").Session(playwright, page_url, "desktop")
    try:
        seen = session.page.evaluate(CANCEL_JS)
        session.page.evaluate(UNDER_WAY_JS)
        under_way = session.page.evaluate(BECAME_JS)
        session.page.emulate_media(reduced_motion="reduce")
        session.wait(100)
        became = session.page.evaluate(BECAME_JS)
    finally:
        session.close()
    assert session.errors == []
    named = {"ids": ["p5-named", "p5-named-in"], "found": 2, "display": "block"}
    # Neither the box nor what is in it is found by its id while it leaves; called back, it is.
    assert seen["removing"] == IDLE | named | {
        "inert": True, "leaving": True, "ids": ["", ""], "found": 0, "running": 1,
    }
    assert seen["back"] == IDLE | named | {"running": 1}
    # Cancelled, a removal is a removal and a hiding is a hiding: nothing holds the box on screen.
    assert seen["removed"] == IDLE | named | {"connected": False, "found": 0, "display": ""}
    assert seen["left"] == IDLE | {
        "hidden": True, "ids": ["p5-left", "p5-left-in"], "found": 2, "display": "none",
    }
    assert seen["over"] == ["cancelled", "finished"]
    # While they are under way the two boxes are closed off and drawn; then less
    # motion is asked for.
    assert under_way["removed"] == IDLE | {
        "inert": True, "leaving": True, "ids": ["", ""], "found": 0, "display": "block",
        "running": 1,
    }
    assert under_way["left"]["display"] == "block" and under_way["left"]["inert"]
    assert (under_way["own"], under_way["over"]) == (True, 0)
    assert under_way["glided"] != "none" and under_way["eased"] > 0.9
    _ended(became, hidden=False)


@contextmanager
def _tab(playwright: Any, url: str) -> Iterator[tuple[Any, Any]]:  # noqa: F811
    """Open *url* in a tab of a browser that has a second tab, over the DevTools protocol alone.

    A page that Playwright drives is never hidden: the browser is told that each is looked
    at.  Yields ``evaluate(code)``, which calls the function *code* in the page, and
    ``show(shown)``, which brings the page's tab or the other tab to the front.
    """
    binary = playwright.chromium.executable_path
    # Like Playwright, keep a fresh headless profile from waiting on a macOS Keychain prompt.
    flags = [
        "--headless", "--no-sandbox", "--disable-gpu", "--remote-debugging-port=0",
        "--use-mock-keychain",
    ]
    # The browser's helpers still write to the profile for a moment after it has gone.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
        browser = subprocess.Popen(
            [binary, *flags, "--user-data-dir=" + profile, "about:blank"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        try:
            listening = Path(profile, "DevToolsActivePort")
            for _ in range(200):
                if listening.is_file() and len(listening.read_text().splitlines()) == 2:
                    break
                time.sleep(0.05)
            port, path = listening.read_text().splitlines()
            with connect(f"ws://127.0.0.1:{port}{path}") as socket:
                asked = itertools.count(1)

                def call(method: str, session: str = "", **params: Any) -> Any:
                    """Send one command of the protocol and return its result."""
                    packet = {"id": next(asked), "method": method, "params": params}
                    socket.send(json.dumps(packet | ({"sessionId": session} if session else {})))
                    while True:
                        answer = json.loads(socket.recv(timeout=30))
                        if answer.get("id") == packet["id"]:
                            return answer["result"]

                page = call("Target.createTarget", url=url)["targetId"]
                other = call("Target.createTarget", url="about:blank")["targetId"]
                call("Target.activateTarget", targetId=page)
                attached = call("Target.attachToTarget", targetId=page, flatten=True)["sessionId"]

                def evaluate(code: str) -> Any:
                    """Call the function *code* in the page and return what it returns."""
                    said = call(
                        "Runtime.evaluate", attached,
                        expression=f"({code})()", returnByValue=True, awaitPromise=True,
                    )
                    return said["result"].get("value")

                def show(shown: bool) -> None:
                    """Bring the page's tab to the front, or the other tab."""
                    call("Target.activateTarget", targetId=page if shown else other)

                for _ in range(200):
                    ready = "() => document.readyState === 'complete' && !!window.KissPresence"
                    if evaluate(ready):
                        break
                    time.sleep(0.05)
                else:
                    raise AssertionError(f"The tab did not load the app at {url}")
                yield evaluate, show
                call("Browser.close")
        finally:
            browser.terminate()
            browser.wait(timeout=30)


def test_a_page_that_is_hidden_ends_what_was_under_way(
    playwright: Any, page_url: str  # noqa: F811
) -> None:
    """Hidden, the page has nothing of a leaving left; shown again, nothing runs on."""
    with _tab(playwright, page_url) as (evaluate, show):
        evaluate(UNDER_WAY_JS)
        show(False)
        time.sleep(0.3)
        hidden = evaluate(BECAME_JS)
        # What leaves a hidden page is gone at once.
        stays = evaluate("""() => {
          const el = document.body.appendChild(document.createElement('div'));
          window.KissPresence.remove(el);
          return el.isConnected;
        }""")
        show(True)
        time.sleep(0.3)
        shown = evaluate(BECAME_JS)
    _ended(hidden, hidden=True)
    assert stays is False
    _ended(shown, hidden=False)


# Record, after every frame from now on, the `opacity` of the element
# *selector*, or null while the browser does not display it, and for
# how many milliseconds its opacity still fades (`left`, 0 when no
# fade of it runs).  Each frame has its `clock`, and in its `ahead`
# what the next frames draw of the element (AHEAD_JS).  A frame is
# read once it is laid out (EVERY_FRAME_JS): a message posted from the
# frame is handled a frame or more later on a machine that runs other
# tests, and a fade of 120 ms was then on record as one step and the
# element gone (a run of the whole suite, Linux, 2026-12-28: 1, 0.84,
# none).
WATCH_JS = """selector => {
  const ahead = """ + AHEAD_JS + """;
  const seen = window.__watched = [];
  const el = document.querySelector(selector);
  const read = () => {
    const style = getComputedStyle(el);
    return {opacity: style.display === 'none' ? null : Number(style.opacity)};
  };
  const left = () => Math.max(0, ...el.getAnimations().map(run => {
    const fades = run.effect && run.effect.getKeyframes().some(step => 'opacity' in step);
    const rest = fades && run.playbackRate > 0
      ? (run.effect.getComputedTiming().endTime - run.currentTime) / run.playbackRate : 0;
    return run.playState === 'running' && rest !== Infinity ? rest : 0;
  }));
  (""" + EVERY_FRAME_JS + """)(() => seen.push(Object.assign(
    read(), {left: left(), clock: document.timeline.currentTime, ahead: ahead(read)})));
}"""


def test_the_clear_button_of_a_search_box_comes_and_goes_by_its_opacity(
    playwright: Any, page_url: str  # noqa: F811
) -> None:
    """The x of the Chats search fades in with the first character and out with its press."""
    session = _harness("session").Session(playwright, page_url, "desktop")
    try:
        session.page.evaluate(WATCH_JS, "#history-search-clear")
        session.press("#history-search")
        session.type("a")
        session.wait(300)
        session.press("#history-search-clear")
        query = session.page.input_value("#history-search")
        session.wait(300)
        seen = session.page.evaluate("() => window.__watched")
    finally:
        session.close()
    assert session.errors == [] and query == ""
    drawn = [index for index, frame in enumerate(seen) if frame["opacity"] is not None]
    full = max(index for index in drawn if seen[index]["opacity"] >= FULL)
    came = _on_time(seen[drawn[0] : full + 1], "opacity")
    assert _fades(came, rising=True), came
    # The frame that shows the button no more ends its fade (it counts as
    # 0): the steps that no frame drew before it are those the last frame
    # with the button told of.
    went = _on_time(seen[full : drawn[-1] + 2], "opacity")
    assert _fades(went, rising=False) and seen[-1]["opacity"] is None, went
    # Neither fade is cut short.  One that is, on a machine whose frames
    # come late, reads as whole above: the steps that _on_time fills in
    # are what the fade told ahead, drawn or not.  So the frame after a
    # frame of a fade, if it shows no fade or no button, comes no sooner
    # than that fade's end, but for the time of a frame (what the two
    # times are read to).
    for frame, after in itertools.pairwise(seen):
        if frame["left"] and (after["opacity"] is None or not after["left"]):
            early = frame["left"] - (after["clock"] - frame["clock"])
            assert early <= FRAME_MS, (early, frame, after)


# ---- misc: the sticky task prompt and the row of a task that loads ----

# Record, after every frame from now on: the sticky task prompt
# (`prompt`: its opacity, null where it has no box; `hidden` and
# `inert`: what scripts read of it), the task panel it stands for
# (`held`: the page holds it back; `panel`: the opacity it is drawn
# at, 0 once it is clipped away), the row that tells of a task that
# loads (`row`: its opacity, whether it is `leaving`, for how many
# milliseconds what fades on it still runs (`left`) and whether it is
# the `last` of the transcript; null where there is none), the time
# (`t`) and how many `tasks` the transcript shows.
# Each frame has its `clock`, and in its `ahead` what the next frames
# draw of the prompt, the panel and the row (AHEAD_JS).  A frame is
# read once it is laid out (EVERY_FRAME_JS): a message posted from
# the frame is handled a frame or more later on a machine that runs
# other tests, when the fade that the frame began is over, and no
# frame tells what that fade drew.  The fades of one step start
# together, once the compositor has drawn the first frame of the
# prompt's; the panel's, which the page's thread runs itself, starts
# at once and ahead of the prompt's when it is set on while it still
# waits (AHEAD_JS).  So a frame in which an animation of the
# prompt, the panel or the row waits as it did in the frame before
# sets none on, and tells what that frame told.  The animations of
# other elements do not count: what the pointer is over changes as
# the transcript scrolls under it, and its transitions wait in frames
# of their own.
READER_JS = """() => {
  const ahead = """ + AHEAD_JS + """;
  const frames = window.__reader = [];
  const prompt = document.querySelector('.sticky-task');
  const opacity = el => Number(getComputedStyle(el).opacity);
  const left = el => Math.max(0, ...el.getAnimations().map(run => {
    const end = run.effect ? run.effect.getComputedTiming().endTime : 0;
    const rest = run.playbackRate > 0 ? (end - run.currentTime) / run.playbackRate : 0;
    return run.playState === 'running' && rest !== Infinity ? rest : 0;
  }));
  const waited = new WeakSet();
  let told = [];
  (""" + EVERY_FRAME_JS + """)(() => {
    const panels = document.querySelectorAll('#output .ev.task-panel');
    const row = document.querySelector('#output > .adjacent-loader');
    const read = () => ({
      prompt: prompt.getClientRects().length ? opacity(prompt) : null,
      panel: getComputedStyle(panels[0]).clipPath === 'none' ? opacity(panels[0]) : 0,
      row: row && {
        opacity: opacity(row), leaving: 'leaving' in row.dataset, left: left(row),
        last: row === row.parentElement.lastElementChild,
      },
    });
    const frame = read();
    const waiting = [prompt, panels[0], row].flatMap(el => el ? el.getAnimations() : [])
      .filter(run => run.pending);
    if (!waiting.some(run => waited.has(run))) told = ahead(read);
    for (const run of waiting) waited.add(run);
    frames.push(Object.assign(frame, {
      t: performance.now(), clock: document.timeline.currentTime, ahead: told,
      tasks: panels.length,
      hidden: prompt.hidden,
      inert: prompt.inert,
      held: panels[0].classList.contains('task-held'),
    }));
  });
}"""
# The frames recorded since they were last taken.
FRAMES_JS = "() => window.__reader.splice(0)"
# A step of the reader is over: the last frame that READER_JS noted
# shows the prompt, or shows none (*shown*), and has no next frame to
# draw.  On a machine that runs other tests the 400 ms after a step
# pass before the frames of its fades are drawn.
READ_OVER_JS = """shown => {
  const last = window.__reader.at(-1);
  return !!last && (last.prompt !== null) === shown && !last.ahead.length;
}"""
# The task that the page asked for is in the transcript, the *tasks*th
# of it: the last frame that READER_JS noted shows that many and no
# row that leaves, and has no next frame to draw.  On a machine that
# runs other tests the row is still leaving 400 ms after its answer.
LOADED_JS = """tasks => {
  const last = window.__reader.at(-1);
  return !!last && last.tasks === tasks && !(last.row && last.row.leaving)
    && !last.ahead.length;
}"""
# The daemon's `answer` to the page's request for the chat's next
# task, the `asked`th of them: at once, in the page's own time, or
# `late`, once the row that tells of the task is drawn in full, as
# READER_JS reads it.  A test that waits for the frame of the request
# and sends the answer then is 300 ms late on a machine that runs
# other tests, and the task that loads at once has its row there; an
# answer that comes after a time told in milliseconds comes there
# before a second frame has drawn the row.  The page asks once for a
# jump: one that has asked more often when its answer is due (twice
# in one step, or again while its row comes) gets none, and is told.
NEXT_TASK_JS = """([asked, late, answer]) => new Promise((done, fail) => {
  const patience = performance.now() + 30000;
  const asks = () => window.__postedMessages.filter(
    said => said.type === 'getAdjacentTask' && said.direction === 'next').length;
  const drawn = () => {
    const last = window.__reader.at(-1);
    return !!last && !!last.row && last.row.opacity === 1 && !last.ahead.length;
  };
  const wait = () => {
    const count = asks();
    if (count > asked) {
      fail(new Error('the page asked ' + count + ' times for its next task, not ' + asked));
    } else if (count === asked && (!late || drawn())) done(window.__post(answer));
    else if (performance.now() > patience) fail(new Error('the page does not ask, or no row'));
    else setTimeout(wait);
  };
  wait();
})"""
# The reader jumps to `top` of the transcript (a key, a link) in one step, at the time returned.
JUMP_JS = """top => {
  document.querySelector('#output').scrollTop = top;
  return performance.now();
}"""
# The reader reads on from `from` to `to`, `step` pixels a frame.
READ_ON_JS = """async ([from, to, step]) => {
  const output = document.querySelector('#output');
  for (let top = from; top !== to; top += step) {
    output.scrollTop = top + step;
    await new Promise(requestAnimationFrame);
  }
}"""
# The reader reads on as in READ_ON_JS, in a browser that begins the
# fade of the prompt 60 ms after it was made: a busy one begins the
# animations of one step in different frames.
READ_LATE_JS = """async where => {
  const prompt = document.querySelector('.sticky-task');
  const late = new MutationObserver(() => {
    for (const fade of prompt.getAnimations()) fade.currentTime = -60;
  });
  late.observe(prompt, {attributes: true, attributeFilter: ['hidden']});
  await (""" + READ_ON_JS + """)(where);
  late.disconnect();
}"""
# The reader jumps to `top` of the transcript, and back to its start
# once the page has drawn the task panel well on its way out under a
# prompt that came: a fifth of it gone, as READER_JS reads it.  A
# moment told in milliseconds does not do: a machine that runs other
# tests draws the first frame of the jump after it, or the frame
# after that one when the fades are over.
BLINK_JS = """async top => {
  const output = document.querySelector('#output');
  const prompt = document.querySelector('.sticky-task');
  const panel = document.querySelector('#output .ev.task-panel');
  const leaving = () => {
    const look = getComputedStyle(panel);
    return prompt.getClientRects().length > 0
      && (look.clipPath !== 'none' || Number(look.opacity) <= 0.8);
  };
  output.scrollTop = top;
  const patience = performance.now() + 30000;
  while (!leaving()) {
    if (performance.now() > patience) throw new Error('the task panel does not leave');
    await new Promise(requestAnimationFrame);
  }
  output.scrollTop = 0;
}"""


@pytest.fixture(scope="module", params=["desktop", "phone"])
def read_task(request: Any, playwright: Any, page_url: str) -> Iterator[dict[str, Any]]:
    """A finished task whose reader jumps into its steps and back, reads on and back, twice
    (the second time the prompt's fade begins late), and jumps there and back at once."""
    scenarios = _harness("scenarios")
    session = _harness("session").Session(playwright, page_url, request.param)
    steps: dict[str, Any] = {"touch": session.touch}
    try:
        scenarios.open_chat(session, scenarios.CHAT_A)
        session.begin()
        session.press_at(*scenarios.header_point(session, scenarios.TRAJECTORY, 0, False))
        session.wait(600)
        session.page.evaluate(READER_JS)
        for name, script, where, shown in (
            ("down", JUMP_JS, 1500, True), ("up", JUMP_JS, 0, False),
            ("on", READ_ON_JS, [0, 90, 2], True), ("back", READ_ON_JS, [90, 0, -2], False),
            ("late", READ_LATE_JS, [0, 90, 2], True), ("home", READ_ON_JS, [90, 0, -2], False),
        ):
            session.phase(name, moves=scenarios.ROWS + ("target",))
            session.page.evaluate(script, where)
            session.wait(400)
            session.page.wait_for_function(READ_OVER_JS, arg=shown)
            steps[name] = session.page.evaluate(FRAMES_JS)
        # The last jump is seen over thirty times slower than it is:
        # its fades are a part of their way when the reader is back, on
        # a machine that takes a second for a frame too.
        session.cdp.send("Animation.enable")
        session.cdp.send("Animation.setPlaybackRate", {"playbackRate": 0.03})
        session.phase("blink", moves=scenarios.ROWS + ("target",))
        session.page.evaluate(BLINK_JS, 1500)
        session.page.wait_for_function(READ_OVER_JS, arg=False)
        steps["blink"] = session.page.evaluate(FRAMES_JS)
        steps["pops"] = session.end(False)[0]["pops"]
    finally:
        session.close()
    assert session.errors == []
    yield steps


def test_the_sticky_task_prompt_and_its_panel_change_places_by_their_opacity(
    read_task: dict[str, Any],
) -> None:
    """A reader who jumps into a task and back sees the prompt and the task panel cross-fade."""
    # From the frame of the jump on the prompt is shown and holds its
    # panel back; the pictures follow.
    came = [frame for frame in read_task["down"] if frame["prompt"] is not None]
    assert all(not frame["hidden"] and frame["held"] for frame in came), came[:3]
    assert _fades(_on_time(came, "prompt"), rising=True), came[:9]
    assert _fades(_on_time(came, "panel"), rising=False), came[:9]
    # Back at the task's top the prompt is hidden at once and takes no
    # press, and its panel is free.
    left = [frame for frame in read_task["up"] if frame["hidden"]]
    assert left and all(frame["inert"] and not frame["held"] for frame in left), left[:3]
    assert _fades(_on_time(left, "prompt"), rising=False), left[:9]
    assert _fades(_on_time(left, "panel"), rising=True), left[:9]
    prompt = [pop for pop in read_task["pops"] if "sticky-task" in pop["element"]]
    assert prompt == []


def test_a_reader_who_reads_on_sees_one_bubble_that_stays(read_task: dict[str, Any]) -> None:
    """The prompt fades in where its reader reads past the task panel, and out on the way back."""
    for step, rising in (("on", True), ("back", False), ("late", True)):
        frames = read_task[step]
        assert _fades(_on_time(frames, "prompt"), rising=rising), step
        # A desktop's prompt lies where the panel does, one bubble to
        # the eye: the panel shows in full under a prompt that is not
        # all there, so that no frame dims the bubble.
        under = {frame["panel"] for frame in frames if (frame["prompt"] or 0) < FULL}
        assert read_task["touch"] or under == {1}, (step, under)


def test_a_reader_who_jumps_back_at_once_sees_the_prompt_and_its_panel_turn_where_they_are(
    read_task: dict[str, Any],
) -> None:
    """Neither is cut and neither starts anew: each fades back from what its reader saw of it."""
    frames = read_task["blink"]
    prompt = [frame["prompt"] or 0.0 for frame in frames]
    panel = [frame["panel"] for frame in frames]
    most, least = prompt.index(max(prompt)), panel.index(min(panel))
    assert 0 < prompt[most] < FULL and 0 < panel[least] < FULL, (prompt[most], panel[least])
    assert _fades(_on_time(frames[: most + 1], "prompt"), rising=True), prompt
    assert _fades(_on_time(frames[most:], "prompt"), rising=False), prompt
    assert _fades(_on_time(frames[: least + 1], "panel"), rising=False), panel
    assert _fades(_on_time(frames[least:], "panel"), rising=True), panel


@pytest.mark.parametrize("motion", ["no-preference", "reduce"])
def test_the_row_of_a_task_that_loads_shows_after_300_ms_and_comes_and_leaves_by_its_opacity(
    playwright: Any, motion: Any
) -> None:
    """A fast load shows no row, a slow one a row that fades; reduced motion fades nothing."""
    browser = playwright.chromium.launch(headless=True)
    page = _open_page(browser)
    page.emulate_media(reduced_motion=motion)
    tab = page.evaluate("() => window._testApi.getActiveTabId()")
    events: list[dict[str, Any]] = [
        *_said(_PARAGRAPHS), {"type": "result", "success": True, "text": "Done."},
    ]
    answer = {"type": "adjacent_task_events", "tabId": tab, "direction": "next", "events": events}
    page.evaluate(_EACH, [
        {"type": "status", "running": False, "tabId": tab}, _replay(tab, events),
        {"type": "adjacent_task_events", "tabId": tab, "direction": "prev"},
    ])
    # The reader unfolds the task's steps: the transcript is taller than the chat.
    page.evaluate(_CLICK, ".trajectory-h")
    page.wait_for_timeout(600)
    page.evaluate(READER_JS)
    # A frame from before the jump is on record: with reduced motion
    # no later one shows the task panel.
    page.wait_for_function("() => window.__reader.length")
    loads = []
    # The reader jumps to the end of the chat, where the page asks for
    # the chat's next task: the daemon answers at once, then once the
    # row has come.
    for asked, late in ((1, False), (2, True)):
        jumped = page.evaluate(JUMP_JS, 1e6)
        page.evaluate(
            NEXT_TASK_JS,
            [asked, late, {**answer, "task_id": str(42 + asked), "task": "Describe it."}])
        page.wait_for_timeout(400)
        page.wait_for_function(LOADED_JS, arg=asked + 1)
        loads.append(page.evaluate(FRAMES_JS))
    # The page asks once more and shows the row.  Its reader opens a new
    # chat and comes back: the row, whose answer never came, is not there.
    page.evaluate(JUMP_JS, 1e6)
    page.wait_for_selector("#adjacent-loader:not([data-leaving])", state="attached")
    stranded = page.evaluate(
        "tab => { window._testApi.createNewTab(); window._testApi.switchToTab(tab);"
        " return document.querySelectorAll("
        "'#output .task-panel, #output .adjacent-loader').length; }",
        tab,
    )
    browser.close()
    assert stranded == 3
    fast, slow = loads
    faded = motion != "reduce"
    assert not any(frame["row"] for frame in fast)
    # The row comes once the task has taken 300 ms to load, and before its answer.
    rows = [frame for frame in slow if frame["row"]]
    assert rows[0]["t"] - jumped >= 300, (jumped, rows[0])
    stays = _on_time([frame for frame in rows if not frame["row"]["leaving"]], "row", "opacity")
    assert _fades(stays, rising=True) if faded else set(stays) == {1}, stays[:9]
    # The task takes the row's place at once: the row leaves under it,
    # from the first frame that shows it leaving to the frame without it.
    assert all(frame["row"]["last"] for frame in rows)
    leaving = [frame for frame in rows if frame["row"]["leaving"]]
    assert [frame["tasks"] for frame in leaving] == [3] * len(leaving)
    leaves = _on_time(slow[slow.index(leaving[0]):], "row", "opacity") if leaving else []
    assert _fades(leaves, rising=False) if faded else leaves == [], leaves
    # The row is there until its fade is over.  One that is taken away
    # sooner is cut, on a machine whose frames come late too: the steps
    # that _on_time fills in there are what the fade told ahead, drawn
    # or not.  So the frame without the row comes no sooner than the
    # fade's end, as the last frame with the row tells it, but for the
    # time of a frame (what the two times are read to).
    if leaving:
        gone = slow[slow.index(leaving[-1]) + 1]
        early = leaving[-1]["row"]["left"] - (gone["clock"] - leaving[-1]["clock"])
        assert early <= FRAME_MS, (early, leaving[-1], gone)
    assert slow[-1]["tasks"] == 3 and not slow[-1]["row"]
    # The prompt of the task the reader jumped into came by its opacity,
    # and the task panel left by it.
    came = _on_time([frame for frame in fast if frame["prompt"] is not None], "prompt")
    assert _fades(came, rising=True) if faded else set(came) == {1}, came[:9]
    left = _on_time(fast, "panel")
    assert _fades(left, rising=False) if faded else set(left) == {0, 1}, left[:9]


# The reader pulls on at the top of the transcript (a wheel turn up),
# where the page asks for the chat's previous task.
PULL_UP_JS = """() => {
  const output = document.querySelector('#output');
  output.scrollTop = 0;
  output.dispatchEvent(new WheelEvent('wheel', {deltaY: -120}));
}"""
# The daemon's `answer` brings the previous task and the reader pulls
# on at once: the rows that tell of a task that loads, as the page has
# them then (`id`, whether a row is `leaving` and `inert`), and how
# many elements a lookup by the row's id finds.
PULL_ON_JS = """answer => {
  window.__post(answer);
  (""" + PULL_UP_JS + """)();
  return {
    rows: [...document.querySelectorAll('#output > .adjacent-loader')].map(
      row => ({id: row.id, leaving: 'leaving' in row.dataset, inert: row.inert})),
    found: document.querySelectorAll('[id="adjacent-loader"]').length,
  };
}"""


def test_the_row_of_a_task_that_loads_has_its_id_alone(playwright: Any) -> None:
    """A row that leaves has no id: the row of the next fetch is the one a lookup finds."""
    browser = playwright.chromium.launch(headless=True)
    page = _open_page(browser)
    tab = page.evaluate("() => window._testApi.getActiveTabId()")
    events: list[dict[str, Any]] = [
        *_said(_PARAGRAPHS), {"type": "result", "success": True, "text": "Done."},
    ]
    page.evaluate(_EACH, [{"type": "status", "running": False, "tabId": tab}, _replay(tab, events)])
    page.wait_for_timeout(300)
    page.evaluate(PULL_UP_JS)
    page.wait_for_selector("#adjacent-loader", state="attached")
    answer = {"type": "adjacent_task_events", "tabId": tab, "direction": "prev",
              "events": events, "task_id": "41", "task": "Describe the hen."}
    seen = page.evaluate(PULL_ON_JS, answer)
    asked = page.evaluate(
        "() => window.__postedMessages.filter(said => said.type === 'getAdjacentTask')"
        ".map(said => String(said.taskId))"
    )
    page.wait_for_function(
        "() => document.querySelectorAll('#output > .adjacent-loader').length === 1")
    browser.close()
    assert asked == ["42", "41"]
    assert seen["rows"] == [
        {"id": "adjacent-loader", "leaving": False, "inert": False},
        {"id": "", "leaving": True, "inert": True},
    ]
    assert seen["found"] == 1


# ---- list: the Chats list and the pills of the strip come and change in steps ----

# The page's clock stands an hour after the newest chat of the harness's
# daemon, whose days then read "Today" and "Yesterday";
# ``__shiftClock(ms)`` moves it on.
CLOCK_JS = """(() => {
  const Real = Date;
  let shift = Real.UTC(2026, 11, 1, 13) - Real.now();
  window.__shiftClock = ms => { shift += ms; };
  window.Date = class extends Real {
    constructor(...args) { if (args.length) super(...args); else super(Real.now() + shift); }
    static now() { return Real.now() + shift; }
  };
})();"""

# Record, after every frame from now on, how opaque the pill that names
# the machine is drawn (`pill`), once it is seen: the strip's line is
# hidden until the page knows what all of it says; and how opaque the
# first chat of the Chats list, it and what it is drawn in (`chat`),
# once it has a box: each null before.  Each frame has its `clock`, and
# in its `ahead` what the next frames draw of the two (AHEAD_JS).
FILL_JS = """(() => {
  if (window.top !== window) return;
  const ahead = """ + AHEAD_JS + """;
  const frames = window.__fill = [];
  const opacity = el => Number(getComputedStyle(el).opacity);
  const read = () => {
    const pill = document.querySelector('#chat-machine-wrap');
    const look = pill && pill.getClientRects().length ? getComputedStyle(pill) : null;
    const panel = document.querySelector('#sidebar');
    let row = document.querySelector('#history-list .history-chat-group[data-chat-id="chat0000"]');
    let chat = row && row.getClientRects().length ? 1 : null;
    for (; chat !== null && row !== panel; row = row.parentElement) chat *= opacity(row);
    return {pill: look && look.visibility !== 'hidden' ? Number(look.opacity) : null, chat};
  };
  (""" + EVERY_FRAME_JS + """)(() => frames.push(Object.assign(
    read(), {clock: document.timeline.currentTime, ahead: ahead(read)})));
})();"""

# Press what a selector names (a row shows its buttons under the pointer
# only), and tell the page that the chat it opened last runs a task or
# runs none.
CLICK_JS = "selector => document.querySelector(selector).click()"
STATUS_JS = """running => {
  const asked = window.__daemon.posted.filter(command => command.type === 'resumeSession').pop();
  window.postMessage({type: 'status', running, tabId: asked.tabId, startTs: Date.now()}, '*');
}"""
MIDNIGHT_JS = """() => {
  window.__shiftClock(86400000);
  document.dispatchEvent(new Event('visibilitychange'));
}"""
DAYS_JS = """() => Array.from(
  document.querySelectorAll('#history-list .history-day-sep'), label => label.textContent)"""

# The changes that are made in the Chats list where it stands, each a
# phase of the harness and what is pressed in it: a chat's panel is
# unfolded and folded, a chat pinned and let go, a filter set and
# cleared.
CHAT = '#history-list .history-chat-group[data-chat-id="{}"] > .history-chat-header {}'
IN_PLACE = (
    ("unfold", CHAT.format("chat0001", ".history-chat-collapse")),
    ("fold", CHAT.format("chat0001", ".history-chat-collapse")),
    ("pin", CHAT.format("chat0003", ".history-chat-pin")),
    ("let go", CHAT.format("chat0003", ".history-chat-pin")),
    ("filter", "#hf-completed"),
    ("no filter", "#hf-completed"),
)


@pytest.mark.parametrize("profile", ["desktop", "phone"])
def test_the_load_pops_nothing(playwright: Any, page_url: str, profile: str) -> None:
    """From the first byte to the second page of the Chats list the harness counts no pop."""
    session = _harness("session").Session(playwright, page_url, profile, from_load=True)
    try:
        _harness("scenarios").load_to_idle(session)
        raw = session.end(False)[0]
    finally:
        session.close()
    assert session.errors == []
    assert [(pop["phase"], pop["element"]) for pop in raw["pops"]] == []


@pytest.fixture(scope="module", params=["desktop", "phone", "desktop reduce"])
def first_fill(request: Any, playwright: Any, page_url: str) -> Iterator[dict[str, Any]]:
    """The page loaded: how opaque its machine pill and its first chat were, frame by frame."""
    profile, _, motion = request.param.partition(" ")
    session = _harness("session").Session(playwright, page_url, profile)
    try:
        session.page.emulate_media(reduced_motion=motion or "no-preference")
        page = _watch_chats(session, FILL_JS)
        page.wait_for_function(
            "() => window.__fill.filter(frame => frame.pill !== null).length > 30")
        frames, start = _change_chats(page, None, "chat0000", True)
        fill = page.evaluate("() => window.__fill")
    finally:
        session.close()
    assert session.errors == []
    rows = [frame["rows"]["chat0000"] for frame in frames[start:]]
    yield {"fades": not motion, "seen": profile == "desktop", "fill": fill, "rows": rows}


def test_the_machine_pill_comes_by_its_opacity(first_fill: dict[str, Any]) -> None:
    """The pill fades in with the strip's line; under reduced motion it is there at once.

    The strip is along the top of the window on a phone as on the
    desktop: a phone's pill fades in at its load as well.
    """
    pill = [frame for frame in first_fill["fill"] if frame["pill"] is not None]
    if first_fill["fades"]:
        shown = _on_time(pill[:30], "pill")
        assert _fades(shown, rising=True) and pill[-1]["pill"] == 1, shown
    else:
        assert {frame["pill"] for frame in pill} == {1}


def test_the_rows_of_the_chats_list_come_by_their_opacity_where_they_stay(
    first_fill: dict[str, Any],
) -> None:
    """A list on screen is filled by a fade in place; off the screen or without motion, at once."""
    rows = first_fill["rows"]
    opacities = [row["opacity"] for row in rows]
    assert rows[0]["top"] == rows[0]["place"]
    if first_fill["fades"] and first_fill["seen"]:
        chat = [frame for frame in first_fill["fill"] if frame["chat"] is not None]
        shown = _on_time(chat[:30], "chat")
        assert _fades(shown, rising=True) and opacities[-1] == 1, shown
    else:
        assert set(opacities) == {1}


@pytest.fixture(scope="module", params=["desktop", "phone"])
def list_changes(request: Any, playwright: Any, page_url: str) -> Iterator[dict[str, Any]]:
    """The Chats list changed where it stands, a phase per change: its pops, jumps and days."""
    scenarios = _harness("scenarios")
    session = _harness("session").Session(playwright, page_url, request.param)
    try:
        page = _watch_chats(session, CLOCK_JS)
        if session.touch:
            scenarios.turn_card(session, "chats", scenarios.SLOW_DRAG, True)
        session.begin()
        for name, selector in IN_PLACE:
            session.phase(name)
            page.evaluate(CLICK_JS, selector)
            session.wait(700)
        session.phase("midnight")
        days = [page.evaluate(DAYS_JS)]
        page.evaluate(MIDNIGHT_JS)
        session.wait(700)
        days.append(page.evaluate(DAYS_JS))
        session.phase("open the chat")
        session.press(CHAT.format("chat0000", ".history-chat-title"))
        page.wait_for_function("() => window.__daemon.replayed === 'chat0000'")
        session.wait(900)
        if session.touch:
            scenarios.turn_card(session, "chats", scenarios.SLOW_DRAG, True)
        for name, running in (("a task starts", True), ("the task ends", False)):
            session.phase(name)
            page.evaluate(STATUS_JS, running)
            session.wait(900)
        raw = session.end(False)[0]
    finally:
        session.close()
    assert session.errors == []
    # The phases in which the list changes where it stands, and those of
    # them in which nothing else of the page does.  (A card that turns in
    # is another matter: a label that the list draws anew in its place
    # meanwhile counts as a pop, the harness not having looked at the
    # label it replaces yet.)
    in_place = {name for name, _ in IN_PLACE} | {"midnight"}
    changes = in_place | {"open the chat", "a task starts", "the task ends"}
    yield {
        "pops": [
            (pop["phase"], pop["element"]) for pop in raw["pops"]
            if pop["phase"] in changes and "history" in pop["element"]
        ],
        "jumps": [move for move in raw["moves"] if move["phase"] in in_place],
        "days": days,
    }


def test_a_change_made_in_the_chats_list_pops_nothing_and_jumps_nowhere(
    list_changes: dict[str, Any],
) -> None:
    """A fold, a pin, a filter, midnight and a task that starts in a chat are shown in steps."""
    assert list_changes["pops"] == []
    assert list_changes["jumps"] == []
    before, after = list_changes["days"]
    assert "Today" in before and "Today" not in after and "Yesterday" in after, (before, after)


# Clear the Filter menu's first day and, in the same step, press a
# chat's fold button, the frame on screen recorded first.  Returns how
# many frames were recorded before.
BACK_AND_UNFOLD_JS = """([day, fold]) => {
  window.__seeChats();
  const from = document.querySelector(day);
  from.value = '';
  from.dispatchEvent(new Event('change', {bubbles: true}));
  document.querySelector(fold).click();
  return window.__chats.length;
}"""


def test_rows_that_come_and_are_moved_in_one_step_fade_in_where_they_stay(
    playwright: Any, page_url: str
) -> None:
    """Rows that a cleared filter brings were not seen yet when a panel unfolds over them."""
    session = _harness("session").Session(playwright, page_url, "desktop")
    try:
        page = _watch_chats(session)
        _change_chats(page, [FROM_DAY, "2026-12-05"], "chat0003", False)
        since = page.evaluate(BACK_AND_UNFOLD_JS, [FROM_DAY, CHAT_FOLD])
        page.wait_for_function(SHOWN_JS, arg=[since, "chat0003", True, True])
        frames = page.evaluate("() => window.__chats")[since:]
    finally:
        session.close()
    assert session.errors == []
    rows = [frame["rows"]["chat0003"] for frame in frames if "chat0003" in frame["rows"]]
    assert [row for row in rows if row["top"] != row["place"]] == []
    assert _fades([row["opacity"] for row in rows][:30], rising=True), rows[:30]


# ---- switch: the chat on screen is seen to go when another takes its place ----

# Record, after every frame from now on, what is drawn of a chat that
# leaves the screen and of the one that comes: the rows that the
# transcript's view shows (`rows`: {top, height, opacity, kind}, the
# kind being "rc" for a result card, "llm-panel" for the text of a
# step, "chat-line" for a line of the page's own and "row" for any
# other), the welcome page (`welcome`: {opacity, leaving}, null where
# it has no box) and the blocks of pictures of the rows that left, the
# oldest first (`blocks`: {opacity, closed, rows}).
SWITCH_JS = """() => {
  const output = document.querySelector('#output');
  const frames = window.__switches = [];
  const round = value => Math.round(value * 10) / 10;
  const seen = el => {
    const box = el.getBoundingClientRect();
    return {
      top: round(box.top), height: round(box.height),
      opacity: Number(getComputedStyle(el).opacity),
      kind: ['rc', 'llm-panel', 'chat-line'].find(name => el.classList.contains(name)) || 'row',
    };
  };
  const see = () => {
    const view = output.getBoundingClientRect();
    const welcome = document.querySelector('#welcome');
    const inView = el => {
      const box = el.getBoundingClientRect();
      return el !== welcome && box.height > 0 && box.bottom > view.top && box.top < view.bottom;
    };
    frames.push({
      rows: Array.from(output.children).filter(inView).map(seen),
      welcome: welcome && welcome.getClientRects().length ? {
        opacity: Number(getComputedStyle(welcome).opacity),
        leaving: welcome.classList.contains('leaving'),
      } : null,
      blocks: Array.from(document.querySelectorAll('.rows-left'), host => ({
        opacity: Number(getComputedStyle(host).opacity),
        closed: host.inert && host.getAttribute('aria-hidden') === 'true',
        rows: Array.from(host.children, seen),
      })).reverse(),
    });
  };
  (""" + EVERY_FRAME_JS + """)(see);
}"""

# The daemon's list of the open chats once every chat but the one that
# runs a task was closed on another device (daemon.js, tabsState); it
# acknowledges every command of the page.
ONLY_THE_RUNNING_CHAT_JS = """() => {
  const daemon = window.__daemon;
  window.postMessage({
    type: 'tabs_state', tabId: '',
    acks: daemon.posted.filter(command => command.ack).map(command => command.ack),
    tabs: [{
      tabId: daemon.posted.find(command => command.type === 'submit').tabId, chatId: 'chat-live',
      title: 'live', workDir: '/home/demo/project', scopeWorkDir: '', taskId: '4242',
    }],
  }, '*');
}"""


def _switches(playwright: Any, page_url: str, reduced: bool) -> dict[str, Any]:
    """Open chat A from the welcome page, a new chat, chat B, then chat A again, on the desktop.

    Returns the frames, the index of the first frame of each step
    (``marks``: "first", "new", "other", "back") and the harness's pops.
    """
    scenarios = _harness("scenarios")
    session = _harness("session").Session(playwright, page_url, "desktop")
    steps = (
        ("first", scenarios.CHAT_A),
        ("new", ""),
        ("other", scenarios.CHAT_B),
        ("back", scenarios.CHAT_A),
    )
    marks = {}
    try:
        if reduced:
            session.page.emulate_media(reduced_motion="reduce")
        session.begin()
        session.page.evaluate(SWITCH_JS)
        for name, chat in steps:
            marks[name] = session.page.evaluate("() => window.__switches.length")
            if chat:
                scenarios.open_chat(session, chat)
                continue
            session.phase("new chat", moves=scenarios.ROWS)
            session.press("#new-chat-btn")
            session.wait(600)
        frames = session.page.evaluate("() => window.__switches")
        pops = session.end(False)[0]["pops"]
    finally:
        session.close()
    assert session.errors == []
    return {"frames": frames, "marks": marks, "pops": pops}


@pytest.fixture(scope="module")
def chat_switches(playwright: Any, page_url: str) -> dict[str, Any]:
    """The chats opened one after another (_switches)."""
    return _switches(playwright, page_url, reduced=False)


def test_opening_one_chat_after_another_pops_nothing(chat_switches: dict[str, Any]) -> None:
    """Neither the welcome page nor a row of a chat is there in one frame and gone in the next."""
    assert chat_switches["pops"] == []


def test_the_rows_of_the_chat_that_leaves_fade_out_where_they_stood(
    chat_switches: dict[str, Any],
) -> None:
    """Pictures of them do, which nothing can reach; the transcript is the next chat's at once."""
    frames = chat_switches["frames"][chat_switches["marks"]["back"] :]
    left = next((index for index, frame in enumerate(frames) if frame["blocks"]), None)
    assert left, "the chat left with no picture of its rows"
    change = frames[left]
    pictures = change["blocks"][0]["rows"]
    # The lines of the page's own leave with the rows: they wait for the next transcript.
    stood = frames[left - 1]["rows"]
    assert len(pictures) == len(stood) and all(
        picture["kind"] == row["kind"]
        and abs(picture["top"] - row["top"]) < 0.5
        and abs(picture["height"] - row["height"]) < 0.5
        for picture, row in zip(sorted(pictures, key=lambda row: row["top"]), stood)
    ), (stood, pictures)
    assert "rc" in [row["kind"] for row in pictures]
    assert change["rows"] and "rc" not in [row["kind"] for row in change["rows"]], change["rows"]
    blocks = []
    for frame in frames[left:]:
        if not frame["blocks"] or frame["blocks"][0]["rows"] != pictures:
            break
        blocks.append(frame["blocks"][0])
    assert all(block["closed"] for block in blocks)
    assert _fades([block["opacity"] for block in blocks], rising=False), blocks
    assert frames[-1]["blocks"] == []


def test_the_lines_of_a_chat_that_is_opened_come_with_its_transcript_where_they_stay(
    chat_switches: dict[str, Any],
) -> None:
    """No frame shows Task Info and Timeline under the chat's bare text, a row too high."""
    frames = chat_switches["frames"][chat_switches["marks"]["back"] :]
    left = next(index for index, frame in enumerate(frames) if frame["blocks"])
    lines = [
        [row for row in frame["rows"] if row["kind"] == "chat-line"] for frame in frames[left:]
    ]
    assert lines[0] == [] and len(lines[-1]) == 2, (lines[0], lines[-1])
    stand = [[row["top"] for row in rows] for rows in lines if rows]
    assert all(tops == stand[-1] for tops in stand), stand
    shown = [min(row["opacity"] for row in rows) for rows in lines if rows]
    assert _fades(shown, rising=True), shown
    # Opened from the welcome page, Task Info had begun to come under the bare text: it comes
    # anew beside the Timeline line, not with the rest of that fade.
    marks = chat_switches["marks"]
    first = [
        [row["opacity"] for row in frame["rows"] if row["kind"] == "chat-line"]
        for frame in chat_switches["frames"][marks["first"] : marks["new"]]
    ]
    came = next(both for both in first if both)
    assert len(came) == 2 and abs(came[0] - came[1]) < 0.05, came


# The daemon's replay of a chat reaches the page once a frame of
# SWITCH_JS has shown the chat's bare text coming in, and what the
# daemon sends after it follows in its order: on a busy machine the
# daemon's answer is there before the second frame of the text.
TRANSCRIPT_AFTER_THE_TEXT_JS = """() => {
  const post = window.postMessage;
  let held = [];
  window.postMessage = (event, origin) => {
    if (held && (held.length || event.type === 'task_events')) held.push(event);
    else post.call(window, event, origin);
  };
  const coming = () => {
    const frame = window.__switches[window.__switches.length - 1];
    return !!frame && frame.rows.length === 1 && frame.rows[0].opacity > 0;
  };
  const look = () => {
    if (!held.length || !coming()) {
      requestAnimationFrame(look);
      return;
    }
    for (const event of held) post.call(window, event, '*');
    held = null;
  };
  requestAnimationFrame(look);
}"""


def test_the_text_of_a_chat_goes_on_coming_in_when_its_transcript_arrives(
    playwright: Any, page_url: str
) -> None:
    """The text at the head of the transcript sets out from where the bare text had got to."""
    scenarios = _harness("scenarios")
    session = _harness("session").Session(playwright, page_url, "desktop")
    try:
        session.begin()
        # An entrance of three seconds: the transcript arrives while the text is coming in.
        session.page.evaluate(
            "() => document.documentElement.style.setProperty('--dur-base', '3s')"
        )
        session.page.evaluate(SWITCH_JS)
        session.page.evaluate(TRANSCRIPT_AFTER_THE_TEXT_JS)
        scenarios.open_chat(session, scenarios.CHAT_A)
        frames = session.page.evaluate("() => window.__switches")
    finally:
        session.close()
    assert session.errors == []
    shown = [frame["rows"] for frame in frames if frame["rows"]]
    arrived = next(index for index, rows in enumerate(shown) if len(rows) > 1)
    bare = shown[arrived - 1][0]["opacity"]
    text = [rows[0]["opacity"] for rows in shown[arrived:]]
    assert 0 < bare < FULL and bare <= text[0] < FULL and text == sorted(text), (bare, text[:8])


def test_the_welcome_page_fades_out_over_the_chat_that_is_opened(
    chat_switches: dict[str, Any],
) -> None:
    """It leaves as it does at Send: the frame that shows the chat's first row still shows it."""
    marks = chat_switches["marks"]
    frames = chat_switches["frames"][marks["first"] : marks["new"]]
    opened = next(index for index, frame in enumerate(frames) if frame["rows"])
    leaving = []
    for frame in frames[opened:]:
        if not frame["welcome"]:
            break
        leaving.append(frame["welcome"])
    assert leaving and all(page["leaving"] for page in leaving), frames[opened]
    assert _fades([page["opacity"] for page in leaving], rising=False), leaving


# Keep the page's thread busy for 400 ms from the moment the welcome
# page starts to leave (longer than its way out takes), and note in
# `window.__welcomeLeft` how its animation ended (within five seconds).
BUSY_LEAVE_JS = """() => {
  const welcome = document.querySelector('#welcome');
  window.__welcomeLeft = new Promise(resolve => {
    setTimeout(resolve, 5000, 'never left');
    new MutationObserver((changes, observer) => {
      if (!welcome.classList.contains('leaving')) return;
      observer.disconnect();
      welcome.getAnimations()[0].finished.then(() => resolve('finished'), () => resolve('cut'));
      const until = performance.now() + 400;
      while (performance.now() < until);
    }).observe(welcome, {attributes: true, attributeFilter: ['class']});
  });
}"""


def test_the_welcome_page_fades_out_to_the_end_on_a_page_that_is_busy(
    playwright: Any, page_url: str
) -> None:
    """Its leave ends with its animation, which a late first frame starts late, not by a timer."""
    scenarios = _harness("scenarios")
    session = _harness("session").Session(playwright, page_url, "desktop")
    try:
        session.begin()
        session.page.evaluate(BUSY_LEAVE_JS)
        scenarios.open_chat(session, scenarios.CHAT_A)
        assert session.page.evaluate("() => window.__welcomeLeft") == "finished"
        assert session.page.evaluate("() => !document.querySelector('#welcome')")
    finally:
        session.close()


# Note in `window.__info`, after every message of the daemon that the
# page has handled while the welcome page stands in the transcript,
# whether the Task Info line has a box: a frame may be drawn between
# any two messages.
INFO_AT_MESSAGES_JS = """() => {
  window.__info = [];
  window.addEventListener('message', () => {
    if (document.querySelector('#output > #welcome')) {
      window.__info.push(document.querySelector('#task-info').getClientRects().length > 0);
    }
  });
}"""


def test_the_task_info_line_stays_on_the_welcome_page_until_that_page_leaves(
    playwright: Any, page_url: str
) -> None:
    """A first task sent from a phone does not take the line away before the server's answer."""
    scenarios = _harness("scenarios")
    session = _harness("session").Session(playwright, page_url, "phone")
    try:
        session.begin()
        session.page.evaluate(INFO_AT_MESSAGES_JS)
        scenarios.start_task(session, full=False)
        stood = session.page.evaluate("() => window.__info")
    finally:
        session.close()
    assert stood and all(stood), stood


# Note in `window.__stood`, after every frame from now until the welcome
# page is out of the document, how opaque its title is drawn (its
# opacity times that of every box it is in) and where its title and its
# first starter stand: their tops, less what the page's way out has
# lifted them by then (main.css, welcome-leave: 8px, evenly as its
# opacity goes from 1 to 0).
WELCOME_STANDS_JS = """() => {
  const welcome = window.__welcome = document.querySelector('#welcome');
  const parts = [welcome.querySelector('h2'), welcome.querySelector('.welcome-chip')];
  window.__stood = [];
  const channel = new MessageChannel();
  const tick = () => channel.port2.postMessage(0);
  channel.port1.onmessage = () => {
    if (!welcome.isConnected) return;
    let opacity = 1;
    for (let el = parts[0]; el; el = el.parentElement) opacity *= getComputedStyle(el).opacity;
    window.__stood.push({
      opacity,
      tops: parts.map(part => part.getBoundingClientRect().top + 8 * (1 - opacity)),
    });
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}"""


@pytest.mark.parametrize("profile", ["desktop", "phone"])
def test_the_welcome_page_leaves_from_where_it_stood_when_a_prompt_of_two_lines_was_sent(
    playwright: Any, page_url: str, profile: str
) -> None:
    """The composer loses a line at Send: no frame shows the page over it anywhere else."""
    scenarios = _harness("scenarios")
    session = _harness("session").Session(playwright, page_url, profile)
    height = "() => document.querySelector('#input-container').getBoundingClientRect().height"
    try:
        _bring_composer(session)
        session.press("#task-input")
        session.page.keyboard.insert_text(scenarios.PROMPT)
        one_line = two_lines = session.page.evaluate(height)
        for _ in range(60):
            if two_lines > one_line:
                break
            session.page.keyboard.insert_text(" and what calls it")
            two_lines = session.page.evaluate(height)
        session.page.evaluate(WELCOME_STANDS_JS)
        session.wait(100)
        session.page.evaluate("() => { window.__daemon.holdAt = 1; }")
        session.press("#send-btn")
        session.page.wait_for_function("() => !window.__welcome.isConnected")
        frames = session.page.evaluate("() => window.__stood")
        sent = session.page.evaluate("() => document.querySelector('#task-input').value")
        held = session.page.evaluate("() => window.__welcome.style.maxHeight")
    finally:
        session.close()
    assert session.errors == []
    assert two_lines > one_line and sent == "", (one_line, two_lines, sent)
    # The height the page was held at has gone with it.
    assert held == ""
    # The page was whole before the Send and was seen to go after it.
    assert frames[0]["opacity"] == 1 and frames[-1]["opacity"] < 0.9, frames
    # While it is whole, before the Send and in the first frame of its way out, the page
    # stands in one place to the step of the layout: it is pinned in the rows it had.
    whole = {tuple(frame["tops"]) for frame in frames if frame["opacity"] == 1}
    assert len(whole) == 1, whole
    hops = [
        (before, after) for before, after in itertools.pairwise(frames)
        if after["opacity"] > 0.9
        and max(abs(b - a) for a, b in zip(before["tops"], after["tops"])) > 0.5
    ]
    assert not hops, hops


# Note in `window.__parts`, after every frame from now on, what is
# drawn of the welcome page's first starter and of its logo: the top
# and the height of its box and how opaque it is, or null for a part
# that has no height (the logo of a page too low for one); the two as
# the layout has them, to its step, are its `box`.  Each frame
# has its `clock`, and in its `ahead` what the next frames draw of the
# two where *looks* is true (AHEAD_JS, which tells when not to look).
WELCOME_PARTS_JS = """looks => {
  const ahead = """ + AHEAD_JS + """;
  const parts = {starter: '#welcome .welcome-chip', logo: '#welcome .welcome-logo'};
  const round = value => Math.round(value * 10) / 10;
  window.__parts = [];
  const read = () => {
    const frame = {};
    for (const [name, selector] of Object.entries(parts)) {
      const el = Array.from(document.querySelectorAll(selector)).find(part => part.offsetHeight);
      const box = el && el.getBoundingClientRect();
      frame[name] = el && {
        top: round(box.top), height: round(box.height), box: [box.top, box.height],
        opacity: Number(getComputedStyle(el).opacity),
      };
    }
    return frame;
  };
  (""" + EVERY_FRAME_JS + """)(() => window.__parts.push(Object.assign(
    read(), {clock: document.timeline.currentTime, ahead: looks ? ahead(read) : []})));
}"""

# The welcome page is at rest, with its logo or without it (*logo*):
# the last frame that WELCOME_PARTS_JS noted, looking ahead, shows it
# so and has no next frame to draw.  On a machine that runs other
# tests a panel is still on its way 700 ms after its press, and the
# frame read then tells neither where the page stood nor how it ends.
WELCOME_AT_REST_JS = """logo => {
  const last = window.__parts.at(-1);
  return !!last && !!last.logo === logo && !last.ahead.length;
}"""


@pytest.mark.parametrize("profile", ["desktop", "phone"])
@pytest.mark.parametrize("panel", ["tips", "settings"])
def test_the_welcome_page_glides_into_the_room_that_a_panel_gives_up(
    playwright: Any, page_url: str, profile: str, panel: str
) -> None:
    """The × of the Tips card: the starters go one way in steps, the logo fades in where it stays.

    Under the card the page is too low for its logo; the room the
    card gives back takes it over the heights at which its rows for
    the logo and the supporting line come (main.css #welcome).  The transcript
    still gets that room in steps: the harness counts no jump.  The
    Settings, which are seen leaving, give their room the same way.
    """
    scenarios = _harness("scenarios")
    session = _harness("session").Session(playwright, page_url, profile)
    try:
        # With its composer a phone's page is too low for the logo too.
        _bring_composer(session)
        session.begin()
        if panel == "tips":
            session.page.evaluate(scenarios.WANT_TIPS_JS)
            session.page.evaluate("event => window.postMessage(event, '*')", scenarios.TIPS_EVENT)
        else:
            if session.touch:
                scenarios.turn_card(session, "chats", scenarios.SLOW_DRAG, True)
                session.phase("open the settings")
            session.press("#settings-row")
        session.wait(700)
        session.page.evaluate(WELCOME_PARTS_JS, True)
        session.wait(100)
        session.page.wait_for_function(WELCOME_AT_REST_JS, arg=False)
        pressed = session.page.evaluate("() => window.__parts.length")
        if panel == "tips":
            # The button of the tips is in their shadow tree.
            session.page.locator("kiss-tips-panel .tips-close").click()
        else:
            session.press("#settings-panel-close")
        session.wait(700)
        session.page.wait_for_function(WELCOME_AT_REST_JS, arg=True)
        frames = session.page.evaluate("() => window.__parts")
        raw = session.end(False)[0]
    finally:
        session.close()
    assert session.errors == []
    assert raw["pops"] == [] and raw["moves"] == []
    stood, move = frames[pressed - 1], frames[pressed:]
    assert stood["logo"] is None and move[-1]["logo"], (stood, move[-1])
    # The steps of the glide and of the fade are those of a machine that draws every
    # frame (_on_time): a busy one draws the two ends of each and no step between.
    assert all(frame["starter"] for frame in move), move
    tops = _on_time(move, "starter", "top")
    assert tops[0] == stood["starter"]["top"] and len(set(tops)) >= 3, (stood, tops)
    assert tops == sorted(tops, reverse=True), tops
    # The logo stays to the step of the layout: a row that is held a step lower than it
    # ends has its part drawn a pixel off where that step crosses a pixel's edge.
    logo = [frame["logo"] for frame in move if frame["logo"]]
    assert len({tuple(part["box"]) for part in logo}) == 1, logo
    shown = _on_time(move, "logo", "opacity")
    assert _fades(shown, rising=True), shown


@pytest.mark.parametrize("profile", ["desktop", "phone"])
@pytest.mark.parametrize("panel", ["tips", "settings"])
def test_the_welcome_page_glides_into_the_room_that_a_panel_leaves_it(
    playwright: Any, page_url: str, profile: str, panel: str
) -> None:
    """The Tips card comes, or the Settings open: the starters go one way, the logo fades out.

    The way in of the test above: the room that the panel leaves the
    page is too low for its logo.  The starters set out where they
    stood and go down in steps, never back; the logo keeps its size
    and fades on its way, instead of shrinking with its row and being
    gone at full opacity in one frame.
    """
    scenarios = _harness("scenarios")
    session = _harness("session").Session(playwright, page_url, profile)
    try:
        session.begin()
        if panel == "settings" and session.touch:
            scenarios.turn_card(session, "chats", scenarios.SLOW_DRAG, True)
            session.phase("open the settings")
        session.page.evaluate(WELCOME_PARTS_JS, True)
        session.wait(100)
        session.page.wait_for_function(WELCOME_AT_REST_JS, arg=True)
        pressed = session.page.evaluate("() => window.__parts.length")
        if panel == "tips":
            session.page.evaluate(scenarios.WANT_TIPS_JS)
            session.page.evaluate("event => window.postMessage(event, '*')", scenarios.TIPS_EVENT)
        else:
            session.press("#settings-row")
        session.wait(700)
        session.page.wait_for_function(WELCOME_AT_REST_JS, arg=False)
        frames = session.page.evaluate("() => window.__parts")
        raw = session.end(False)[0]
    finally:
        session.close()
    assert session.errors == []
    assert raw["pops"] == [] and raw["moves"] == []
    stood, move = frames[pressed - 1], frames[pressed:]
    assert stood["logo"] and move[-1]["logo"] is None, (stood, move[-1])
    # The steps of the glide and of the fade are those of a machine that draws every
    # frame (_on_time): a busy one draws the two ends of each and no step between.
    assert all(frame["starter"] for frame in move), move
    tops = _on_time(move, "starter", "top")
    assert tops[0] == stood["starter"]["top"] and len(set(tops)) >= 3, (stood, tops)
    assert tops == sorted(tops), tops
    logo = [frame["logo"] for frame in move if frame["logo"]]
    assert {part["height"] for part in logo} == {stood["logo"]["height"]}, logo
    # The fade is in order frame by frame, with two steps at least between its ends.  Past
    # the end of a fade out a frame tells of its next frames what the fade ends with, a hair
    # over nothing (AHEAD_JS): the lowest step that no frame drew may be that one, and is
    # not counted.  Two steps are what a fade of 35 ms drawn on time has too: how long the
    # fade takes is not what this proves, here or before the frames were told ahead.
    shown = _on_time(move, "logo", "opacity")
    steps = {opacity for opacity in shown if 0 < opacity < FULL}
    told = steps - {part["opacity"] for part in logo}
    assert shown == sorted(shown, reverse=True), shown
    assert len(steps - {min(told, default=0)}) >= 2, shown


def test_the_logo_fades_in_from_nothing_when_a_panel_closes_right_after_it_opened(
    playwright: Any, page_url: str
) -> None:
    """The Settings are closed some 70 ms after they have opened: the logo comes by a whole fade.

    The logo went while they opened.  Nothing fades on it once their
    row has settled, so the logo is first seen again nearly
    transparent, not as opaque as a fade that nobody saw had got.
    """
    session = _harness("session").Session(playwright, page_url, "desktop")
    try:
        session.begin()
        session.page.evaluate(WELCOME_PARTS_JS, False)
        session.press("#settings-row")
        session.page.wait_for_function(
            "() => document.querySelector('#settings-panel').getAnimations().length > 0"
        )
        session.page.wait_for_function(
            "() => !document.querySelector('#settings-panel').getAnimations().length"
            " && !document.querySelector('#welcome').style.gridTemplateRows"
        )
        session.wait(60)
        session.press("#settings-panel-close")
        session.wait(500)
        frames = session.page.evaluate("() => window.__parts")
        session.end(False)
    finally:
        session.close()
    assert session.errors == []
    gone = max(at for at, frame in enumerate(frames) if frame["logo"] is None)
    back = [frame["logo"]["opacity"] for frame in frames[gone + 1 :]]
    assert back and back[0] < 0.5 and back[-1] == 1, back


# Note in `window.__presses`, at every press from now on and before the
# page hears of it, where the welcome page's first starter is drawn and
# how many frames WELCOME_PARTS_JS has noted.
STARTER_AT_PRESS_JS = """() => {
  const starter = Array.from(document.querySelectorAll('#welcome .welcome-chip'))
    .find(part => part.offsetHeight);
  window.__presses = [];
  document.addEventListener('click', () => window.__presses.push({
    frames: window.__parts.length, top: starter.getBoundingClientRect().top,
  }), true);
}"""

# The welcome page's first starter is drawn well on its way up from
# where the last press found it (STARTER_AT_PRESS_JS).  On a machine
# that runs other tests the page has not drawn a step of a slide
# 60 ms after the press that set it off.
STARTER_ON_ITS_WAY_JS = """() => {
  const starter = Array.from(document.querySelectorAll('#welcome .welcome-chip'))
    .find(part => part.offsetHeight);
  const pressed = window.__presses.at(-1);
  return !!pressed && pressed.top - starter.getBoundingClientRect().top > 30;
}"""


def test_the_starters_of_the_welcome_page_go_on_from_where_they_are_seen_at_a_turn(
    playwright: Any, page_url: str
) -> None:
    """The Settings pressed open again while they close: the starters do not ride on.

    The page's rows are held while the Settings close, and its
    starters slide; the second press lets the rows go.  The frame
    after it draws the first starter where the press found it (what
    was left of its slide does not go on over the layout the page has
    then), and no frame draws it lower than where it comes to rest.
    """
    session = _harness("session").Session(playwright, page_url, "desktop")
    try:
        session.press("#settings-row")
        session.wait(700)
        session.page.evaluate(WELCOME_PARTS_JS, False)
        session.page.evaluate(STARTER_AT_PRESS_JS)
        session.wait(100)
        session.press("#settings-panel-close")
        session.wait(60)
        session.page.wait_for_function(STARTER_ON_ITS_WAY_JS)
        session.press("#settings-row")
        session.wait(700)
        frames = session.page.evaluate("() => window.__parts")
        closed, turned = session.page.evaluate("() => window.__presses")
    finally:
        session.close()
    assert session.errors == []
    tops = [frame["starter"]["top"] for frame in frames[turned["frames"]:]]
    # The second press found the starter well on its way, and it went back.
    assert closed["top"] - turned["top"] > 30, (closed, turned)
    assert abs(tops[-1] - closed["top"]) < 1, (closed, tops)
    assert abs(tops[0] - turned["top"]) <= 1, (turned, tops)
    assert max(tops) <= tops[-1] + 1, (turned, tops)


# Note in `window.__line`, after every message of the daemon that the
# page has handled while the welcome page leaves, what heads that page
# (the box of a picture of the Task Info line, closed to its reader,
# or null), the box the line had in the last frame before the page
# began to leave, where the line is and whether its opacity is
# animated.  Once the line has come with the task's `clear`, its fade
# is run to its end and the daemon is asked for the task again, whole.
LINE_LEAVES_JS = """() => {
  const line = document.querySelector('#task-info');
  const boxOf = el => {
    const box = el.getBoundingClientRect();
    return [box.left, box.top, box.width, box.height];
  };
  let drawn = null;
  window.__welcome = document.querySelector('#welcome');
  window.__line = [];
  const watch = () => {
    if (window.__welcome.classList.contains('leaving')) return;
    drawn = boxOf(line);
    requestAnimationFrame(watch);
  };
  watch();
  window.addEventListener('message', event => {
    if (!window.__welcome.classList.contains('leaving')) return;
    const head = window.__welcome.firstElementChild;
    window.__line.push({
      type: event.data.type,
      drawn: drawn,
      picture: head.matches('.task-info:not([id])') && head.inert ? boxOf(head) : null,
      home: line.parentNode.id,
      fades: line.getAnimations().some(animation => animation.playState === 'running'
        && animation.effect.getKeyframes().some(keyframe => 'opacity' in keyframe)),
    });
    if (event.data.type !== 'clear') return;
    for (const animation of line.getAnimations()) animation.finish();
    window.acquireTransport().postMessage(
      {type: 'resumeSession', chatId: event.data.chat_id, tabId: event.data.tabId});
  });
}"""


def test_the_task_info_line_leaves_with_the_welcome_page_and_fades_in_where_it_stands_next(
    playwright: Any, page_url: str
) -> None:
    """A frame between the server's two answers to Send shows a picture of the line, not a gap."""
    scenarios = _harness("scenarios")
    session = _harness("session").Session(playwright, page_url, "phone")
    try:
        session.begin()
        session.page.evaluate(LINE_LEAVES_JS)
        scenarios.start_task(session, full=False)
        session.page.wait_for_function("() => !window.__welcome.isConnected")
        seen = session.page.evaluate("() => window.__line")
        left = session.page.evaluate("() => window.__welcome.querySelector('.task-info')")
    finally:
        session.close()
    echo = seen[0]
    assert (echo["type"], echo["home"]) == ("setTaskText", "task-info-home"), echo
    assert echo["picture"] == pytest.approx(echo["drawn"], abs=0.5), echo
    clear = next(note for note in seen if note["type"] == "clear")
    assert (clear["home"], clear["fades"]) == ("output", True), clear
    # The transcript read back while the page still leaves stands the line again: it has come.
    again = next(note for note in seen if note["type"] == "task_events")
    assert again["picture"] and (again["home"], again["fades"]) == ("output", False), again
    assert left is None


# The echo of a task that another window sent for the chat on screen
# comes while a long amount is in the Max budget row's box: how far
# the box is scrolled, and how far its copy is in the picture of the
# Task Info line that leaves with the welcome page.
SCROLLED_BOX_JS = """async () => {
  const welcome = document.querySelector('#welcome');
  const scrolled = welcome.querySelector('.meta-budget-box').scrollLeft;
  window.postMessage({type: 'setTaskText', text: 'Convert the files'}, '*');
  await new Promise(resolve => new MutationObserver(resolve)
    .observe(welcome, {attributes: true, attributeFilter: ['class']}));
  return [scrolled, welcome.querySelector('.task-info:not([id]) .meta-budget-box').scrollLeft];
}"""


def test_the_picture_of_the_task_info_line_is_scrolled_as_the_line_was(
    playwright: Any, page_url: str
) -> None:
    """What the reader scrolled in the line reads the same while the welcome page leaves."""
    session = _harness("session").Session(playwright, page_url, "desktop")
    try:
        session.begin()
        session.page.click("#welcome > #task-info > .collapse-header")
        session.page.click("#meta-max-budget .meta-budget-value")
        session.page.keyboard.type("1234567890" * 6)
        box, picture = session.page.evaluate(SCROLLED_BOX_JS)
    finally:
        session.close()
    assert box > 0 and picture == pytest.approx(box, abs=1), (box, picture)


def test_the_welcome_page_of_a_new_chat_fades_in_over_the_rows_that_leave(
    chat_switches: dict[str, Any],
) -> None:
    """ "New chat": the page comes by its opacity while the pictures of the rows go."""
    marks = chat_switches["marks"]
    frames = chat_switches["frames"][marks["new"] : marks["other"]]
    came = next(index for index, frame in enumerate(frames) if frame["welcome"])
    assert frames[came]["blocks"], "the rows of the chat were gone at once"
    shown = [frame["welcome"]["opacity"] for frame in frames[came:]]
    assert _fades(shown, rising=True), shown


def test_the_rows_of_a_chat_that_was_kept_fade_in_when_it_comes_back(
    playwright: Any, page_url: str
) -> None:
    """A chat that runs a task is left for a new one, whose tab is then closed elsewhere."""
    scenarios = _harness("scenarios")
    # The full transcript: the text of a step is a row of its own there.
    session = _harness("session").Session(
        playwright, page_url, "desktop", storage=scenarios.FULL_TRANSCRIPT
    )
    closed = "the new chat is closed elsewhere"
    try:
        session.begin()
        scenarios.start_task(session, False, 60)
        session.page.wait_for_function("() => window.__daemon.sent >= 60")
        session.wait(600)
        session.phase("new chat", moves=scenarios.ROWS)
        session.press("#new-chat-btn")
        # Its rows keep arriving while it is off screen.
        session.daemon("release", 120)
        session.page.wait_for_function("() => window.__daemon.sent >= 120")
        session.wait(600)
        session.page.evaluate(SWITCH_JS)
        session.phase(closed, moves=scenarios.ROWS)
        session.page.evaluate(ONLY_THE_RUNNING_CHAT_JS)
        session.wait(800)
        frames = session.page.evaluate("() => window.__switches")
        pops = session.end(False)[0]["pops"]
    finally:
        session.close()
    assert session.errors == []
    back = next(index for index, frame in enumerate(frames) if frame["rows"])
    texts = [
        min(row["opacity"] for row in frame["rows"] if row["kind"] == "llm-panel")
        for frame in frames[back:]
    ]
    assert _fades(texts, rising=True), texts
    leaving = [frame["welcome"]["opacity"] for frame in frames[back:] if frame["welcome"]]
    assert _fades(leaving, rising=False), leaving
    # The sticky task header is not a row of the chat.
    assert [
        pop for pop in pops if pop["phase"] == closed and "sticky-task" not in pop["element"]
    ] == []


def test_a_switch_back_within_the_fade_shows_the_chat_with_its_own_rows(
    playwright: Any, page_url: str
) -> None:
    """Chat B and chat A again at once: pictures fade meanwhile, and none is left at rest."""
    scenarios = _harness("scenarios")
    session = _harness("session").Session(playwright, page_url, "desktop")
    title = '.history-chat-group[data-chat-id="{}"] > .history-chat-header .history-chat-title'
    try:
        session.begin()
        scenarios.open_chat(session, scenarios.CHAT_A)
        session.page.evaluate(SWITCH_JS)
        there = session.center(title.format(scenarios.CHAT_B))
        back = session.center(title.format(scenarios.CHAT_A))
        session.press_at(*there)
        session.press_at(*back)
        session.page.wait_for_function(
            "chat => window.__daemon.replayed === chat"
            " && !!document.querySelector('#output .ev.rc')",
            arg=scenarios.CHAT_A,
        )
        session.wait(600)
        frames = session.page.evaluate("() => window.__switches")
        own = session.page.evaluate(
            "() => document.querySelectorAll('#output > #task-info, #output > .ev.rc').length"
        )
    finally:
        session.close()
    assert session.errors == []
    assert any(frame["blocks"] for frame in frames), "the chat left with no picture of its rows"
    assert frames[-1]["blocks"] == [] and own == 2


def test_under_reduced_motion_a_chat_leaves_and_comes_at_once(
    playwright: Any, page_url: str
) -> None:
    """No picture of a row, and no frame shows the welcome page with a row of a chat."""
    switches = _switches(playwright, page_url, reduced=True)
    frames, marks = switches["frames"], switches["marks"]
    assert not any(frame["blocks"] or (frame["welcome"] and frame["rows"]) for frame in frames)
    came = [
        frame["welcome"]["opacity"]
        for frame in frames[marks["new"] : marks["other"]]
        if frame["welcome"]
    ]
    assert came and set(came) == {1}, came


# The daemon of the harness answers a command after 60 ms: this one takes half a second.
SLOW_DAEMON_JS = """() => {
  const real = window.setTimeout;
  window.setTimeout = (run, ms, ...rest) => real(run, ms === 60 ? 500 : ms, ...rest);
}"""


def test_the_text_of_a_chat_fades_out_when_its_transcript_comes_after_it_is_in(
    playwright: Any, page_url: str
) -> None:
    """Two leavings: the rows of chat A at the press, the text of chat B under its transcript."""
    scenarios = _harness("scenarios")
    session = _harness("session").Session(playwright, page_url, "desktop")
    title = '.history-chat-group[data-chat-id="{}"] > .history-chat-header .history-chat-title'
    try:
        session.begin()
        scenarios.open_chat(session, scenarios.CHAT_A)
        session.page.evaluate(SWITCH_JS)
        session.page.evaluate(SLOW_DAEMON_JS)
        session.press_at(*session.center(title.format(scenarios.CHAT_B)))
        session.page.wait_for_function(
            "chat => window.__daemon.replayed === chat"
            " && !!document.querySelector('#output .ev.rc')",
            arg=scenarios.CHAT_B,
        )
        session.wait(600)
        frames = session.page.evaluate("() => window.__switches")
    finally:
        session.close()
    assert session.errors == []
    shown = [bool(frame["blocks"]) for frame in frames]
    leavings = sum(now and not before for before, now in zip([False] + shown, shown))
    assert leavings == 2 and not shown[-1], (leavings, shown[-1])


# The daemon's replay of *chat* ends with a suggested next task.
SUGGESTED_NEXT_JS = """chat => {
  const post = window.postMessage;
  window.postMessage = (event, origin) => {
    const suggestion = {type: 'followup_suggestion', text: 'Add a test for the upgrade path'};
    if (event.type === 'task_events' && event.chat_id === chat) {
      event = {...event, events: event.events.concat([suggestion])};
    }
    post.call(window, event, origin);
  };
}"""

# In every frame from now on in which the transcript holds the
# Suggested-next button: its opacity through its ancestors (`opacity`),
# its top, and the opacity through its ancestors of the last row of the
# transcript (`row`).
FOLLOWUP_JS = """() => {
  const output = document.querySelector('#output');
  const frames = window.__followup = [];
  const through = el => {
    let opacity = 1;
    for (let node = el; node instanceof Element; node = node.parentElement) {
      opacity *= Number(getComputedStyle(node).opacity);
    }
    return opacity;
  };
  const look = () => {
    const bar = output.querySelector(':scope > .followup-bar');
    const rows = output.querySelectorAll(':scope > .ev');
    if (bar) {
      frames.push({opacity: through(bar), top: bar.getBoundingClientRect().top,
        row: through(rows[rows.length - 1])});
    }
    requestAnimationFrame(look);
  };
  requestAnimationFrame(look);
}"""


@pytest.mark.parametrize(
    ("profile", "reduced"), [("desktop", False), ("phone", False), ("desktop", True)]
)
def test_the_suggested_next_task_of_a_chat_that_comes_back_fades_in_with_its_rows(
    playwright: Any, page_url: str, profile: str, reduced: bool
) -> None:
    """Chat A, chat B, then chat A again by its row of the Chats list: its button comes as its rows.

    In the first frame that has the button it is no more opaque than
    the last row of the transcript, and once it is seen (above half its
    opacity) it stands still; under reduced motion it is there in full
    in that frame.
    """
    scenarios = _harness("scenarios")
    session = _harness("session").Session(playwright, page_url, profile)
    try:
        if reduced:
            session.page.emulate_media(reduced_motion="reduce")
        session.begin()
        session.page.evaluate(SUGGESTED_NEXT_JS, scenarios.CHAT_A)
        scenarios.open_chat(session, scenarios.CHAT_A)
        scenarios.open_chat(session, scenarios.CHAT_B)
        session.page.evaluate(FOLLOWUP_JS)
        scenarios.open_chat(session, scenarios.CHAT_A)
        frames = session.page.evaluate("() => window.__followup")
    finally:
        session.close()
    assert session.errors == []
    first = frames[0]
    assert first["opacity"] == 1 if reduced else first["opacity"] <= first["row"] + 0.05, first
    assert frames[-1]["opacity"] == 1
    moved = [
        (before, now)
        for before, now in itertools.pairwise(frames)
        if now["opacity"] > 0.5 and abs(now["top"] - before["top"]) > 0.5
    ]
    assert moved == []


# ---- stream: what the stream brings to the full transcript fades in, block by block ----

# The daemon says *events* to the page and *count* frames pass; with
# no *count*, one frame passes after each event.  After each frame
# the parts of the newest Thinking panel are noted, each as {id,
# opacity}, an element keeping its id: the panel, its thinking line
# (`think`), the message of the model (`message`), the blocks of the
# message and the items of its lists; `coloured` says whether its
# code block is highlighted, `animated` how many animations there are
# on the thinking line, the message and the parts of the message.
# Each frame has its `clock` and its `ahead` (AHEAD_JS).
BRING_JS = """async ([events, count]) => {
  const ahead = """ + AHEAD_JS + """;
  const ids = window.__ids = window.__ids || new Map();
  const note = el => {
    if (!el) return null;
    if (!ids.has(el)) ids.set(el, ids.size + 1);
    return {id: ids.get(el), opacity: Number(getComputedStyle(el).opacity)};
  };
  const frames = [];
  const frame = () => new Promise(resolve => requestAnimationFrame(() => {
    const channel = new MessageChannel();
    channel.port1.onmessage = resolve;
    channel.port2.postMessage(0);
  })).then(() => {
    const panel = Array.from(document.querySelectorAll('#output > .llm-panel')).pop();
    const think = panel.querySelector('.think');
    const message = panel.querySelector('.txt');
    const read = () => ({
      panel: note(panel),
      think: note(think),
      message: note(message),
      blocks: message ? Array.from(message.children, note) : [],
      items: message ? Array.from(message.querySelectorAll('li'), note) : [],
    });
    frames.push(Object.assign(read(), {
      clock: document.timeline.currentTime, ahead: ahead(read),
      coloured: !!panel.querySelector('pre > code[data-highlighted]'),
      animated: (think ? think.getAnimations().length : 0) +
        (message ? message.getAnimations({subtree: true}).length : 0),
    }));
  });
  for (const data of events) {
    window.dispatchEvent(new MessageEvent('message', {data}));
    if (!count) await frame();
  }
  for (let i = 0; i < count; i += 1) await frame();
  return frames;
}"""

# The events of the stream a reader follows for, among them the
# message with a table and the one with a code block.
FOLLOWED = 150


@pytest.fixture(scope="module", params=["desktop", "phone"])
def followed_stream(request: Any, playwright: Any, page_url: str) -> Iterator[list[dict[str, Any]]]:
    """The pops of the first steps of a task that is read in full by a reader at its end."""
    scenarios = _harness("scenarios")
    session = _harness("session").Session(
        playwright, page_url, request.param, storage=scenarios.FULL_TRANSCRIPT
    )
    try:
        session.begin()
        scenarios.start_task(session, full=True, hold_at=FOLLOWED)
        session.phase("follow the stream", moves=scenarios.ROWS, follow=True)
        session.page.wait_for_function(f"() => window.__daemon.sent >= {FOLLOWED}", timeout=60000)
        session.wait(500)
        pops = session.end(False)[0]["pops"]
    finally:
        session.close()
    assert session.errors == []
    yield pops


def _bring(
    session: Any, chat: str, *events: dict[str, Any], count: int = 12
) -> list[dict[str, Any]]:
    """Have the daemon say *events* in the task of *chat*; return the frames after (BRING_JS)."""
    said = [{**event, "tabId": chat} for event in events]
    frames: list[dict[str, Any]] = session.page.evaluate(BRING_JS, [said, count])
    return frames


def _words(text: str) -> dict[str, Any]:
    """Return the event of a piece *text* of the model's message."""
    return {"type": "text_delta", "text": text}


def _thought(text: str) -> dict[str, Any]:
    """Return the event of a piece *text* of the model's thinking."""
    return {"type": "thinking_delta", "text": text}


def _seen(frames: list[dict[str, Any]], part: str, at: int = -1) -> list[float]:
    """Return, frame by frame, the opacity of *part*, or of its member *at* (a block, an item).

    The frames are those of a machine that draws every frame (``_on_time``).
    """
    path = (part, "opacity") if at < 0 else (part, at, "opacity")
    return _on_time(frames, *path)


def test_what_the_stream_brings_to_the_full_transcript_pops_nothing(
    followed_stream: list[dict[str, Any]],
) -> None:
    """While the reader follows the stream the harness counts no pop among the transcript's rows."""
    rows = [
        pop for pop in followed_stream
        if pop["phase"] == "follow the stream" and pop["element"].startswith("#output")
    ]
    assert rows == []


@pytest.mark.parametrize("profile", ["desktop", "phone"])
def test_a_panel_its_thinking_line_and_its_message_fade_in_once(
    playwright: Any, page_url: str, profile: str
) -> None:
    """Each comes by its opacity when it has something to show; more text fades nothing."""
    session, chat = _open(playwright, page_url, profile)
    try:
        opened = _bring(session, chat, {"type": "thinking_start"})
        thought = _bring(session, chat, _thought("Reading the settings module."))
        more = _bring(session, chat, _thought(" It has one table."))
        said = _bring(session, chat, {"type": "thinking_end"}, _words("The first paragraph"))
        on = _bring(session, chat, _words(" goes on."))
    finally:
        session.close()
    assert _fades(_seen(opened, "panel"), rising=True), opened
    assert _fades(_seen(thought, "think"), rising=True), thought
    assert set(_seen(thought, "panel") + _seen(more, "think")) == {1}, (thought, more)
    assert _fades(_seen(said, "message"), rising=True), said
    # Its first block comes with the message, not once more by itself.
    assert set(_seen(said + on, "blocks", 0) + _seen(on, "message")) == {1}, (said, on)


@pytest.mark.parametrize("profile", ["desktop", "phone"])
def test_a_new_block_fades_in_and_a_block_drawn_anew_stays_as_it_is(
    playwright: Any, page_url: str, profile: str
) -> None:
    """A paragraph, a code block, a list and an item come; a code block that is whole stays."""
    session, chat = _open(playwright, page_url, profile)
    try:
        _bring(session, chat, _words("The first paragraph."))
        second = _bring(session, chat, _words("\n\nThe second paragraph"))
        code = _bring(session, chat, _words("\n\n```python\nprint(1)\n"))
        whole = _bring(session, chat, _words("print(2)\n```\n\n- one"))
        item = _bring(session, chat, _words("\n- two"))
        line = _bring(session, chat, _words("\n\n| a | b |"), count=2)
        table = _bring(session, chat, _words("\n|---|---|\n| 1 | 2 |"))
    finally:
        session.close()
    assert _fades(_seen(second, "blocks", 1), rising=True), second
    assert set(_seen(second, "blocks", 0) + _seen(second, "message")) == {1}, second
    assert _fades(_seen(code, "blocks", 2), rising=True), code
    # Whole, the code block gets its colours: it is the element it was
    # and fades no more, while the list after it comes.
    assert whole[0]["coloured"] and not code[-1]["coloured"]
    assert [frame["blocks"][2] for frame in whole] == [code[-1]["blocks"][2]] * 12, (code, whole)
    assert _fades(_seen(whole, "blocks", 3), rising=True), whole
    # The list stays, and its second item comes by itself.
    assert [frame["blocks"][3] for frame in item] == [whole[-1]["blocks"][3]] * 12, (whole, item)
    assert _fades(_seen(item, "items", 1), rising=True), item
    # A line that turns out to head a table gives way to the table,
    # which goes on with the fade the line was coming with.
    assert line[-1]["blocks"][4]["id"] != table[0]["blocks"][4]["id"], (line, table)
    assert _fades(_seen(line + table, "blocks", 4), rising=True), (line, table)
    assert line[-1]["blocks"][4]["opacity"] < table[0]["blocks"][4]["opacity"] < FULL, (line, table)


def test_the_fades_of_a_message_being_written_have_no_script_lay_the_page_out(
    playwright: Any, page_url: str
) -> None:
    """Paragraph after paragraph fades in while the model writes on, and no fade's end costs."""
    paragraph = "Paragraph {} keeps its values in one table, with one reader."
    text = "\n\n".join(paragraph.format(number) for number in range(8))
    pieces = [_words(text[at : at + 12]) for at in range(0, len(text), 12)]
    session, chat = _open(playwright, page_url, "desktop")
    try:
        session.page.wait_for_function(STARTED_JS)
        session.browser.start_tracing(page=session.page, categories=TIMELINE)
        frames = _bring(session, chat, *pieces, count=0)
        session.page.evaluate(FORCE_JS)
        events = json.loads(session.browser.stop_tracing())["traceEvents"]
        session.wait(1100)
        left = _bring(session, chat, count=1)
    finally:
        session.close()
    assert session.errors == []
    # The paragraphs that were seen on their way in, by their number.
    faded = {len(frame["blocks"]) for frame in frames if 0 < frame["blocks"][-1]["opacity"] < FULL}
    assert len(faded) >= 6, faded
    stacks = _forced_layouts(events)
    # The recording tells a forced layout by the function that forced it ...
    assert any("forcedByTheTest" in stack for stack in stacks), stacks[:3]
    # ... and none by the drawing of the message or the sweep after it:
    # an element that has faded in is laid out again by the browser,
    # which a size read at that moment would pay for.
    assert [stack[:5] for stack in stacks if DRAWING & set(stack)] == []
    # A second after the last word nothing of a fade is left on the message.
    assert frames[-1]["animated"] and not left[0]["animated"], (frames[-1], left)


# A hidden page draws no frame to note: that nothing fades on one, as
# under reduced motion, cannot be seen by a test of this kind.  Nor
# can a browser that does not know the easing `linear()`, where the
# stream fades nothing either: the Chromium of these tests knows it.
def test_under_reduced_motion_the_stream_draws_at_once_and_keeps_its_blocks(
    playwright: Any, page_url: str
) -> None:
    """Nothing fades where motion is unwanted; a block that is drawn anew still stays."""
    session, chat = _open(playwright, page_url, "desktop")
    try:
        session.page.emulate_media(reduced_motion="reduce")
        frames = _bring(session, chat, {"type": "thinking_start"}, _thought("Reading."))
        frames += _bring(
            session, chat, {"type": "thinking_end"}, _words("One.\n\n```python\nprint(1)\n")
        )
        code = frames[-1]["blocks"][1]
        frames += _bring(session, chat, _words("print(2)\n```\n\nTwo."))
    finally:
        session.close()
    parts = [
        part for frame in frames
        for part in (frame["panel"], frame["think"], frame["message"], *frame["blocks"]) if part
    ]
    assert {part["opacity"] for part in parts} == {1}
    assert {frame["animated"] for frame in frames} == {0}
    assert frames[-1]["coloured"] and frames[-1]["blocks"][1] == code, frames[-1]


# ---- fold: a panel of the transcript opens and folds as a move ----

# Record, after every frame from the first press on a panel's header
# on, what is drawn of the panel pressed last while it is in the
# transcript: whether it is open
# (`open`; `expanded` is its header's aria-expanded), its header
# (`header`), the first part it holds beside its header and buttons
# (`body`), the first row under it (`under`) and the first over the
# row of the transcript it is in (`over`), each as {top, height,
# opacity} or null where it has no box; the first picture of what the
# panel held, with the opacity of the block of the pictures, whether
# that block can be reached and how many elements the pictures' parts
# hold (`picture`); and how many animations a script runs in the
# transcript and on the pictures (`moving`), on elements that are not
# drawn among them (`unseen`).  `press` counts the presses, and
# `stood` is what the press found: `header`, `body`, `under` and
# `over`, and how many elements the panel's parts held (`rows`).
# A frame is read once it is laid out and before it is painted (the
# first report of an observer of sizes): a message posted from the
# frame is handled a frame or more later on a phone that has just
# been tapped, and would tell of the next frame under this one's name.
# Each frame has its `clock`, and in its `ahead` what the next frames
# draw of these parts and of the picture (AHEAD_JS).
FOLDS_JS = """() => {
  const ahead = """ + AHEAD_JS + """;
  const output = document.querySelector('#output');
  const log = window.__folds = {frames: [], presses: 0};
  const round = value => Math.round(value * 10) / 10;
  const seen = el => {
    if (!el || !el.getClientRects().length) return null;
    const box = el.getBoundingClientRect();
    return {
      top: round(box.top), height: round(box.height),
      opacity: Number(getComputedStyle(el).opacity),
    };
  };
  const drawn = () => {
    let under = null;
    for (let at = log.panel; !under && at !== output; at = at.parentElement) {
      under = at.nextElementSibling;
      while (under && !under.getClientRects().length) under = under.nextElementSibling;
    }
    let over = log.panel.closest('#output > *').previousElementSibling;
    while (over && !over.getClientRects().length) over = over.previousElementSibling;
    return {
      header: seen(log.header), under: seen(under), over: seen(over),
      body: seen(Array.from(log.panel.children).find(
        el => el !== log.header && el.tagName !== 'BUTTON' && el.getClientRects().length)),
    };
  };
  document.addEventListener('click', event => {
    const header = event.target.closest('#output .collapse-header');
    if (!header) return;
    Object.assign(log, {header, panel: header.parentNode, presses: log.presses + 1});
    log.stood = Object.assign(drawn(), {
      rows: log.panel.querySelectorAll(':scope > div:not(.collapse-header) > *').length,
    });
  }, true);
  const shown = () => {
    const home = document.querySelector('.folded-home');
    const host = home && home.firstElementChild;
    const picture = seen(host && host.firstElementChild);
    if (picture) {
      Object.assign(picture, {
        opacity: Number(getComputedStyle(host).opacity), inert: host.inert,
        rows: host.querySelectorAll(':scope > div > * > *').length,
      });
    }
    return Object.assign(drawn(), {picture});
  };
  const laidOut = new ResizeObserver(() => {
    if (!log.presses || !output.contains(log.panel)) return;
    const home = document.querySelector('.folded-home');
    const moving = document.getAnimations().filter(animation => animation.effect
      && !(animation instanceof CSSTransition) && !(animation instanceof CSSAnimation)
      && (output.contains(animation.effect.target)
        || (home && home.contains(animation.effect.target))));
    log.frames.push(Object.assign(shown(), {
      clock: document.timeline.currentTime, ahead: ahead(shown),
      press: log.presses, stood: log.stood,
      open: !log.panel.classList.contains('collapsed'),
      expanded: log.header.getAttribute('aria-expanded'),
      moving: moving.length,
      unseen: moving.filter(
        animation => !animation.effect.target.getClientRects().length).length,
    }));
  });
  const tick = () => {
    laidOut.disconnect();
    laidOut.observe(output);
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}"""

# Press *header* by script and tell what that did: whether its panel
# changed its state, how many pictures of what a panel held are shown
# and how many animations a script runs in the transcript.
PRESS_JS = """header => {
  const folded = () => header.parentNode.classList.contains('collapsed');
  const was = folded();
  header.click();
  return [
    folded() !== was, document.querySelectorAll('.folded-home > *').length,
    document.querySelector('#output').getAnimations({subtree: true}).filter(animation =>
      !(animation instanceof CSSTransition) && !(animation instanceof CSSAnimation)).length,
  ];
}"""

# Have the header *selector* pressed that way when the page is hidden
# (headless Chromium calls a page hidden only while it is being left),
# and keep what the press did, after whether the page was hidden.
HIDDEN_PRESS_JS = f"""selector => document.addEventListener('visibilitychange', () => {{
  const did = ({PRESS_JS})(document.querySelector(selector));
  sessionStorage.setItem('hidden press', JSON.stringify([document.hidden].concat(did)));
}})"""

# The newest panel of a running task, which no row stands under.
NEWEST = "#output > .collapsible:last-child > .collapse-header"

# Wait until the daemon has answered the page's request for the task
# before the chat's oldest (the row that tells of the request has gone)
# and the recorder of FOLDS_JS has noted two frames since, and tell
# whether the browser's scroll anchoring is on in the transcript: it
# is off in a chat that follows its end.
ANSWERED_JS = """() => new Promise(resolve => {
  const log = window.__folds;
  let noted = -1;
  const look = () => {
    const asked = window.__daemon.posted.some(command => command.type === 'getAdjacentTask');
    if (noted < 0 && asked && !document.querySelector('#adjacent-loader'))
      noted = log.frames.length;
    if (noted < 0 || log.frames.length < noted + 2) requestAnimationFrame(look);
    else resolve(getComputedStyle(document.querySelector('#output')).overflowAnchor);
  };
  look();
})"""

# Whether the recorder of FOLDS_JS has noted a frame of the last press
# in which no script animates anything (_move): a machine that draws a
# frame a second needs longer for that than any fixed wait.
RESTS_JS = """() => {
  const {frames, presses} = window.__folds;
  const last = frames[frames.length - 1];
  return Boolean(last) && last.press === presses && !last.moving;
}"""


@pytest.fixture(scope="module", params=["desktop", "phone"])
def folds(request: Any, playwright: Any, page_url: str) -> Iterator[dict[str, Any]]:
    """The steps of a finished task, ten of them and Task Info, unfolded and folded (S4)."""
    scenarios = _harness("scenarios")
    session = _harness("session").Session(playwright, page_url, request.param)
    try:
        session.page.evaluate(FOLDS_JS)
        scenarios.fold_steps(session)
        frames, bottom = session.page.evaluate(
            "() => [window.__folds.frames,"
            " document.querySelector('#output').getBoundingClientRect().bottom]"
        )
        raw = session.end(False)[0]
    finally:
        session.close()
    assert session.errors == []
    yield {
        "presses": [
            [frame for frame in frames if frame["press"] == press]
            for press in range(1, frames[-1]["press"] + 1)
        ],
        "bottom": bottom,
        # The sticky task prompt comes and goes with the scrolls between the presses.
        "pops": [pop for pop in raw["pops"] if "sticky-task" not in pop["element"]],
        "jumps": raw["moves"],
    }


def _move(frames: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the frames of a press up to the first in which no script animates anything."""
    end = next(index for index, frame in enumerate(frames) if not frame["moving"])
    return frames[: end + 1]


def test_folding_and_unfolding_panels_pops_nothing(folds: dict[str, Any]) -> None:
    """Of the 24 presses the harness counts no pop of a panel and no row that jumps."""
    assert len(folds["presses"]) == 24
    assert folds["pops"] == [] and folds["jumps"] == []


def test_what_a_panel_holds_fades_in_while_the_rows_under_it_glide_off_it(
    folds: dict[str, Any],
) -> None:
    """A panel is open in the frame of its press; from there the eye is shown the way."""
    opened = [frames for frames in folds["presses"] if frames[0]["open"]]
    assert len(opened) == 12
    for frames in opened:
        first, move = frames[0], _move(frames)
        # What the page tells of the panel is final at once, the part's box too.
        assert first["expanded"] == "true"
        assert first["body"]["height"] == move[-1]["body"]["height"]
        assert _fades(_on_time(move, "body", "opacity"), rising=True), move
        # The row under the panel sets out from where it stood.
        tops = _on_time(move, "under", "top")
        assert abs(tops[0] - first["stood"]["under"]["top"]) < 1, (first["stood"], tops)
        assert tops == sorted(tops) and len(set(tops)) >= 3, tops


def test_what_a_panel_held_fades_out_as_a_picture_while_the_rows_under_it_close_in(
    folds: dict[str, Any],
) -> None:
    """A panel is folded in the frame of its press; a picture of what it held stays and fades."""
    closed = [frames for frames in folds["presses"] if not frames[0]["open"]]
    assert len(closed) == 12
    for frames in closed:
        first, move, stood = frames[0], _move(frames), frames[0]["stood"]
        assert first["expanded"] == "false" and first["body"] is None
        # The picture stands where the part stood, as far as the view showed the part.
        pictures = [frame["picture"] for frame in move if frame["picture"]]
        height = min(stood["body"]["height"], folds["bottom"] - stood["body"]["top"])
        assert first["picture"] and all(picture["inert"] for picture in pictures), move
        assert abs(first["picture"]["top"] - stood["body"]["top"]) < 0.5, (stood, first)
        assert abs(first["picture"]["height"] - height) < 0.5, (stood, first)
        assert _fades(_on_time(move, "picture", "opacity"), rising=False), pictures
        assert move[-1]["picture"] is None
        # The row under the panel sets out from where it stood, or from the view's edge
        # (the first frame is read a moment later: a part of a hundredth of the way).
        tops = _on_time(move, "under", "top")
        start = min(stood["under"]["top"], folds["bottom"])
        assert abs(tops[0] - start) < 1 + (start - tops[-1]) / 200, (stood, tops)
        assert tops == sorted(tops, reverse=True) and len(set(tops)) >= 3, tops
    # Of the steps, which are taller than the view, the picture holds the rows in view.
    steps = closed[-1][0]
    assert 0 < steps["picture"]["rows"] < steps["stood"]["rows"]


@contextmanager
def _held_task(playwright: Any, page_url: str, full: bool) -> Iterator[Any]:
    """A task that waits at its 150th event, its reader at its end, with its folds recorded."""
    scenarios = _harness("scenarios")
    session = _harness("session").Session(
        playwright, page_url, "desktop", storage=scenarios.FULL_TRANSCRIPT if full else None
    )
    try:
        session.begin()
        scenarios.start_task(session, full=full, hold_at=150)
        session.page.wait_for_function("() => window.__daemon.sent >= 150", timeout=60000)
        session.wait(scenarios.SETTLE_MS)
        session.page.evaluate(FOLDS_JS)
        yield session
    finally:
        session.close()
    assert session.errors == []


def test_a_fold_that_scrolls_the_transcript_takes_the_rows_over_the_panel_along(
    playwright: Any, page_url: str
) -> None:
    """The newest panel of a running task folds with all that stands over it, and opens in place.

    A reader held short of the end whom a fold takes there follows the end again.
    """
    scenarios = _harness("scenarios")
    panels = "#output > .llm-panel > .collapse-header"
    with _held_task(playwright, page_url, full=True) as session:
        for _ in range(2):
            session.press_at(*scenarios.header_point(session, NEWEST, 0, False))
            session.wait(600)
            session.page.wait_for_function(RESTS_JS)
        # The reader goes 30px up from the end, and folds a panel that is taller than
        # that and has the newest rows under it.
        session.scroll("#output", 2000)
        session.wait(300)
        session.scroll("#output", -30)
        session.wait(300)
        third_last = session.page.eval_on_selector_all(panels, "headers => headers.length - 3")
        session.press_at(*scenarios.header_point(session, panels, third_last, False))
        session.wait(600)
        session.page.wait_for_function(RESTS_JS)
        frames, anchoring, short = session.page.evaluate(
            """() => {
              const output = document.querySelector('#output');
              return [window.__folds.frames, getComputedStyle(output).overflowAnchor,
                output.scrollHeight - output.clientHeight - output.scrollTop];
            }"""
        )
    # The transcript got shorter and rests at its end: all in view came down.
    move = _move([frame for frame in frames if frame["press"] == 1])
    stood = move[0]["stood"]
    assert not move[0]["open"] and move[0]["under"] is None
    # The header sets out from where it stood, and the row over it goes with it.
    tops = _on_time(move, "header", "top")
    assert abs(tops[0] - stood["header"]["top"]) < 1, (stood, tops)
    assert tops == sorted(tops) and len(set(tops)) >= 3, tops
    gaps = [frame["header"]["top"] - frame["over"]["top"] for frame in move]
    assert max(gaps) - min(gaps) < 1, gaps
    # The picture of what the panel held stays under the header, in the frames that were
    # drawn and in those a machine that keeps up draws after each: three or more show it,
    # fading.
    drawn = [step for frame in move for step in (frame, *frame["ahead"]) if step["picture"]]
    gaps = [step["picture"]["top"] - step["header"]["top"] for step in drawn]
    assert max(gaps) - min(gaps) < 1, gaps
    fade = _on_time(move, "picture", "opacity")
    assert sum(opacity > 0 for opacity in fade) >= 3 and _fades(fade, rising=False), move
    # Opened again, the panel stays where it is and what it holds fades in.
    move = _move([frame for frame in frames if frame["press"] == 2])
    assert move[0]["open"] and {frame["header"]["top"] for frame in move} == {tops[-1]}
    assert _fades(_on_time(move, "body", "opacity"), rising=True), move
    # The held reader's fold: the rows under the panel come up to it from where they
    # stood.  A row on its way up stretches what the transcript scrolls over, which the
    # page does not count: the fold left the chat at its end, and the chat follows it
    # (the browser's scroll anchoring is off again).
    move = _move([frame for frame in frames if frame["press"] == 3])
    tops = _on_time(move, "under", "top")
    assert abs(tops[0] - move[0]["stood"]["under"]["top"]) < 1, (move[0]["stood"], tops)
    assert tops == sorted(tops, reverse=True) and len(set(tops)) >= 3, tops
    assert anchoring == "none" and short <= 1, (anchoring, short)


def test_a_line_of_the_compact_view_unfolds_past_the_rows_that_view_hides(
    playwright: Any, page_url: str
) -> None:
    """The rows in view glide off what came and with a fold that scrolls; no hidden row does.

    A chat that is put at its end again while its rows wait to glide stays where it is.
    """
    scenarios = _harness("scenarios")
    with _held_task(playwright, page_url, full=False) as session:
        # In a window this low, the transcript with Task Info open is taller than its view.
        session.page.set_viewport_size({"width": 1280, "height": 560})
        session.wait(scenarios.SETTLE_MS)
        # The machine is too busy to move anything on when Task Info opens: the rows
        # wait where their glides set out, the row of Task Info further down than the
        # transcript ends, while the daemon tells the chat, which the press put at its
        # end, that no task stands before this one, and for two frames more.
        session.cdp.send("Animation.enable")
        session.cdp.send("Animation.setPlaybackRate", {"playbackRate": 0})
        task_info = "#task-info > .collapse-header"
        session.press_at(*scenarios.header_point(session, task_info, 0, False))
        anchoring = session.page.evaluate(ANSWERED_JS)
        session.cdp.send("Animation.setPlaybackRate", {"playbackRate": 1})
        for header in (None, NEWEST, NEWEST):
            if header:
                session.press_at(*scenarios.header_point(session, header, 0, False))
            session.page.wait_for_function(RESTS_JS, timeout=60000)
            session.scroll("#output", 2000)
            session.wait(300)
        frames, hidden = session.page.evaluate(
            "() => [window.__folds.frames,"
            " document.querySelectorAll('#task-info ~ .compact-folded').length]"
        )
    assert hidden > 5 and not any(frame["unseen"] for frame in frames)
    # The newest line folds at the transcript's end: the rows over it come down with it,
    # the first of them in view over rows that are hidden.
    move = _move([frame for frame in frames if frame["press"] == 3])
    tops = _on_time(move, "header", "top")
    assert abs(tops[0] - move[0]["stood"]["header"]["top"]) < 1, (move[0]["stood"], tops)
    assert tops == sorted(tops) and len(set(tops)) >= 3, tops
    gaps = [frame["header"]["top"] - frame["over"]["top"] for frame in move]
    assert max(gaps) - min(gaps) < 1, gaps
    # Task Info opens: the line under it sets out from where it stood, and stands there
    # until it does (a chat that is put at its end again stays where it is, and goes on
    # following its end: the browser's scroll anchoring stays off).
    move = _move([frame for frame in frames if frame["press"] == 1])
    assert move[0]["open"]
    tops = _on_time(move, "under", "top")
    assert abs(tops[0] - move[0]["stood"]["under"]["top"]) < 1, (move[0]["stood"], tops)
    assert tops == sorted(tops) and len(set(tops)) >= 3, tops
    assert anchoring == "none"


def test_a_fold_is_one_step_where_nobody_is_shown_the_way(
    playwright: Any, page_url: str
) -> None:
    """Under reduced motion, on a hidden page and of a panel that is not drawn, a press is one step.

    Not reachable in a browser: a transcript that cannot animate (no
    ``Element.animate``: jsdom, where the node suites press the same
    headers) and a transcript without a parent (``foldedHome``).
    """
    scenarios = _harness("scenarios")
    session = _harness("session").Session(playwright, page_url, "desktop")
    try:
        scenarios.open_chat(session, scenarios.CHAT_A)
        page = session.page
        # A step of the folded Trajectory is not drawn.
        unseen = page.evaluate(PRESS_JS, page.query_selector(scenarios.STEP_HEADERS))
        page.evaluate(FOLDS_JS)
        for motion in ("no-preference", "reduce", "reduce"):
            page.emulate_media(reduced_motion=motion)
            session.press_at(*scenarios.header_point(session, scenarios.TRAJECTORY, 0, False))
            session.wait(400)
        frames = page.evaluate("() => window.__folds.frames")
        page.emulate_media(reduced_motion="no-preference")
        # A step of a chat that left the screen is not in the transcript.
        step = page.query_selector(scenarios.STEP_HEADERS)
        scenarios.open_chat(session, scenarios.CHAT_B)
        gone = page.evaluate(PRESS_JS, step)
        page.evaluate(HIDDEN_PRESS_JS, scenarios.TRAJECTORY)
        page.reload()
        hidden = json.loads(page.evaluate("() => sessionStorage.getItem('hidden press')"))
    finally:
        session.close()
    assert session.errors == []
    # The first press, with motion, opens the steps as a move.
    assert any(frame["moving"] for frame in frames if frame["press"] == 1)
    for press in (2, 3):
        at_once = [frame for frame in frames if frame["press"] == press]
        assert len({frame["under"]["top"] for frame in at_once}) == 1, at_once
        assert not [
            frame for frame in at_once
            if frame["moving"] or frame["picture"]
            or (frame["body"] and frame["body"]["opacity"] != 1)
        ]
    assert unseen == gone == [True, 0, 0] and hidden == [True, True, 0, 0]


# ---- slow: the composer's ghost text; what leaves the flow gives its room up at once ----

# Record, in every frame from now on, the ghost text of the composer
# with the opacity it is drawn at: [text, opacity], or null without one.
GHOST_JS = """() => {
  const seen = window.__ghost = [];
  const tick = () => {
    const ghost = document.querySelector('#ghost-overlay .ghost-text');
    seen.push(ghost ? [ghost.textContent, Number(getComputedStyle(ghost).opacity)] : null);
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}"""

# The daemon suggests *text* after what the composer holds.
SUGGEST_JS = """text => {
  const query = document.getElementById('task-input').value;
  window.postMessage({type: 'ghost', suggestion: text, query}, '*');
}"""


def test_the_ghost_text_of_the_composer_fades_in_where_there_was_none(
    playwright: Any, page_url: str
) -> None:
    """A suggestion fades in after the draft; the next one and the next key change it at once."""
    session = _harness("session").Session(playwright, page_url, "desktop")
    try:
        page = session.page
        page.evaluate(GHOST_JS)
        session.press("#task-input")
        session.type("ab")
        page.evaluate(SUGGEST_JS, " first")
        session.wait(300)
        page.evaluate(SUGGEST_JS, " next")
        session.wait(300)
        session.type("c")
        page.emulate_media(reduced_motion="reduce")
        page.evaluate(SUGGEST_JS, " still")
        session.wait(300)
        seen = page.evaluate("() => window.__ghost")
    finally:
        session.close()
    assert session.errors == []
    texts = [look and look[0] for look in seen]
    shown = {
        text: [look[1] for look in seen if look and look[0] == text]
        for text in (" first", " next", " still")
    }
    assert _fades(shown[" first"], rising=True) and shown[" first"][-1] == 1, shown
    # What takes the place of a suggestion is there at once, as is one where motion is unwanted.
    assert set(shown[" next"]) == {1} == set(shown[" still"]), shown
    # The next key takes the suggestion off in one frame, from full opacity.
    assert texts[len(texts) - texts[::-1].index(" next")] is None, texts


# Record, in every frame from now on, what the top strip shows: the
# place [left, width] of the machine's name, of the ">" after it, of
# the folder, of the dot and of the project's pill (null for a part
# without a box), how opaque the pill is (`pill`), and the pictures
# that stand in the body (`pictures`: [left, width, opacity] each).
STRIP_JS = """() => {
  const frames = window.__strip = [];
  const round = value => Math.round(value * 10) / 10;
  const place = el => {
    if (!el.getClientRects().length) return null;
    const box = el.getBoundingClientRect();
    return [round(box.left), round(box.width)];
  };
  const parts = {
    machine: '#chat-machine-wrap', sep: '#top-strip-sep', folder: '#chat-workdir-wrap',
    dot: '#chat-project-sep', project: '#chat-project-wrap',
  };
  const tick = () => {
    const frame = {};
    for (const [name, selector] of Object.entries(parts)) {
      frame[name] = place(document.querySelector(selector));
    }
    frame.pill = Number(getComputedStyle(document.querySelector(parts.project)).opacity);
    frame.pictures = Array.from(document.body.children)
      .filter(el => el.getAttribute('aria-hidden') === 'true' && el.style.position === 'fixed')
      .map(el => [...place(el), Number(getComputedStyle(el).opacity)]);
    frames.push(frame);
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}"""


def test_a_pill_that_leaves_the_strip_gives_its_room_up_in_the_step_of_the_change(
    playwright: Any, page_url: str
) -> None:
    """The names share the row anew at once; pictures of the dot and the pill fade in place."""
    session = _harness("session").Session(playwright, page_url, "phone")
    try:
        page = session.page
        # A window so narrow that the three names share the row: each is cut short.
        page.set_viewport_size({"width": 300, "height": 844})
        session.wait(300)
        page.evaluate(STRIP_JS)
        session.wait(100)
        # The last project was deleted elsewhere: the daemon says so.
        page.evaluate(
            "() => window.postMessage({type: 'projects', projects: [], chatProjects: {}}, '*')"
        )
        session.wait(500)
        frames = page.evaluate("() => window.__strip")
    finally:
        session.close()
    assert session.errors == []
    gone = next(index for index, frame in enumerate(frames) if not frame["project"])
    stood = frames[gone - 1]
    # The pill is never seen fading in the row, where it would hold its room.
    assert gone > 0 and {frame["pill"] for frame in frames[:gone]} == {1}
    # The names take the room in the frame in which the pill is gone, and rest from then on.
    rest = [[frame[name] for name in ("machine", "sep", "folder")] for frame in frames[gone:]]
    assert rest[0][1][0] > stood["sep"][0] and all(places == rest[0] for places in rest), rest[:3]
    # Pictures of the dot and of the pill stand where these stood, and fade until they are gone.
    shown = [frame["pictures"] for frame in frames[gone:] if len(frame["pictures"]) == 2]
    assert stood["pictures"] == [] == frames[-1]["pictures"]
    assert [picture[:2] for picture in shown[0]] == [stood["dot"], stood["project"]], shown[0]
    for index in (0, 1):
        assert _fades([pictures[index][2] for pictures in shown], rising=False), shown


# Record, in every frame from now on, the end of the transcript: the
# lower edge of its last row as it is drawn (`end`), how high all of
# it is (`height`), whether the row of a task that loads stands in it
# (`row`) and how many pixels of the row's height the view shows
# (`shown`), and, of a row that leaves beside the transcript, how
# opaque it is and how many pixels of its height it shows (`leaving`,
# null without one).
END_JS = """() => {
  const output = document.querySelector('#output');
  const frames = window.__end = [];
  const shown = row => {
    const box = row.getBoundingClientRect();
    const view = output.getBoundingClientRect();
    return Math.max(Math.min(box.bottom, view.bottom) - Math.max(box.top, view.top), 0);
  };
  const seen = row => {
    const look = getComputedStyle(row);
    const cuts = look.clipPath.match(/[\\d.]+px/g).map(parseFloat);
    const shows = row.getBoundingClientRect().height - cuts[0] - cuts[cuts.length > 2 ? 2 : 0];
    return [Number(look.opacity), Math.max(shows, 0)];
  };
  const tick = () => {
    if (window.__end !== frames) return;
    let last = output.lastElementChild;
    if (last.id === 'adjacent-loader') last = last.previousElementSibling;
    const row = output.querySelector(':scope > #adjacent-loader');
    const leaving = document.querySelector('.folded-home > .adjacent-loader');
    frames.push({
      end: Math.round(last.getBoundingClientRect().bottom * 10) / 10,
      height: output.scrollHeight,
      row: !!row,
      shown: row && shown(row),
      leaving: leaving && seen(leaving),
    });
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}"""
# The reader goes to `short` pixels before the end of the transcript.
SHORT_JS = """short => {
  const output = document.querySelector('#output');
  output.scrollTop = output.scrollHeight - output.clientHeight - short;
}"""


def test_the_end_of_a_chat_glides_down_when_the_row_of_a_task_that_loads_leaves_it(
    playwright: Any,
) -> None:
    """No task takes the row's place: the row gives its room up at once and fades beside the chat.

    Not reached: a transcript that came down and has no row to glide (closeAdjacentLoaderRoom
    asks, as settleFold does); the page cannot be brought there.
    """
    browser = playwright.chromium.launch(headless=True)
    page = _open_page(browser)
    tab = page.evaluate("() => window._testApi.getActiveTabId()")
    events: list[dict[str, Any]] = [
        *_said(_PARAGRAPHS), {"type": "result", "success": True, "text": "Done."},
    ]
    answer = {"type": "adjacent_task_events", "tabId": tab, "direction": "next"}
    task = {**answer, "events": events, "task_id": "43", "task": "Describe it."}
    page.evaluate(_EACH, [
        {"type": "status", "running": False, "tabId": tab}, _replay(tab, events),
        {"type": "adjacent_task_events", "tabId": tab, "direction": "prev"},
    ])
    page.evaluate(_CLICK, ".trajectory-h")
    page.wait_for_timeout(600)
    # The chat's next task comes at once.  Then the wait for the task
    # after it ends four times without one: the answer names a task
    # that is on screen, the chat's machine is lost, the daemon is
    # away, and there is no task.  The reader is at the chat's end,
    # where all of the row shows, 20 px before it, where the view's
    # edge cuts the row, or far from it.
    page.evaluate(JUMP_JS, 1e6)
    page.wait_for_function(
        "() => window.__postedMessages.some("
        "said => said.type === 'getAdjacentTask' && said.direction === 'next')"
    )
    page.evaluate(_PLAIN, task)
    page.wait_for_timeout(400)
    waits = (
        (0, [task]),
        (20, [{"type": "status", "running": False, "tabId": tab, "lost": "box"}]),
        (1000, [{"type": "daemonStatus", "connected": False, "reconnecting": True}]),
        (0, [answer]),
    )
    seen = []
    for short, said in waits:
        page.evaluate(JUMP_JS, 0)
        page.wait_for_timeout(100)
        page.evaluate(JUMP_JS, 1e6)
        page.wait_for_selector("#adjacent-loader:not([data-leaving])", state="attached")
        page.wait_for_timeout(300)
        page.evaluate(SHORT_JS, short)
        page.wait_for_timeout(200)
        page.evaluate(END_JS)
        page.wait_for_timeout(100)
        page.evaluate(_EACH, said)
        page.wait_for_timeout(450)
        seen.append(page.evaluate("() => window.__end"))
        page.evaluate(_PLAIN, {"type": "daemonStatus", "connected": True})
    browser.close()
    for (short, _), frames in zip(waits, seen):
        # The frames from the one in which the row is gone to the one
        # in which the page, still at the chat's end, shows the next.
        gone = next(index for index, frame in enumerate(frames) if not frame["row"])
        back = next(
            (index for index, frame in enumerate(frames) if index > gone and frame["row"]),
            len(frames),
        )
        stood, left = frames[gone - 1], frames[gone:back]
        # The transcript is shorter by the row in the frame in which the row is gone.
        room = stood["height"] - left[0]["height"]
        assert room > 30 and {frame["height"] for frame in left} == {left[0]["height"]}, short
        # The row fades on beside the transcript, from that frame on,
        # and shows what the reader saw of it.
        down = max(room - short, 0)
        fades = [frame["leaving"] for frame in left if frame["leaving"]]
        assert stood["leaving"] is None and left[-1]["leaving"] is None, short
        assert left[0]["leaving"], short
        assert _fades([opacity for opacity, _ in fades], rising=False), (short, fades)
        assert all(abs(shows - stood["shown"]) < 0.2 for _, shows in fades), (short, fades)
        assert (stood["shown"] > room - 1, 0 < stood["shown"] < room - 1) == (
            short == 0, short == 20
        ), (short, stood)
        # The rows are drawn where they stood in that frame, and those
        # of a chat that rests at its end now glide down to there.
        ends = [frame["end"] for frame in left]
        way = sorted(set(ends))
        assert ends[0] == stood["end"] and ends == sorted(ends), (short, ends)
        assert abs(way[-1] - stood["end"] - down) < 0.2, (short, way)
        assert len(way) >= (5 if down else 1), (short, way)
# ---- side: the Recommendations card unfolds and folds under the Apps grid, which stays ----

# From the first press on the fold button, record what the side panel
# draws in each frame. Each part is recorded as {top, left,
# height, opacity} and absent where it has no box: the row of each
# section, which is the search row of the Apps and the two buttons
# over the corner of the Recommendations card (`rows`, by the id of
# the section), and the bodies with the list of cards (`bodies`, by
# their id), each also with what it is
# scrolled to (`scroll`; the body of the card does not scroll: the
# list of cards in it does), whether it can be reached (`inert`) and
# whether the panel lays it out (`flows`); and how many animations a
# script runs in the panel (`moving`).  `press` counts the presses,
# and `stood` is what the press found; `note()` counts a change that
# no press makes.
SIDE_JS = """() => {
  const panel = document.querySelector('#meta-panel');
  const log = window.__side = {frames: [], presses: 0};
  const round = value => Math.round(value * 10) / 10;
  const drawn = () => {
    const found = {rows: {}, bodies: {}};
    for (const el of panel.querySelectorAll('.meta-section-top, .recommendation-tools,'
      + ' .meta-section-body, #meta-recommendations-list')) {
      if (!el.getClientRects().length) continue;
      const box = el.getBoundingClientRect();
      const style = getComputedStyle(el);
      const row = el.matches('.meta-section-top, .recommendation-tools');
      const scrolls = el.querySelector('#meta-recommendations-list') || el;
      found[row ? 'rows' : 'bodies'][row ? el.closest('.meta-section').id : el.id] = {
        top: round(box.top), left: round(box.left), height: round(box.height),
        opacity: Number(style.opacity),
        scroll: scrolls.scrollTop, inert: el.inert, flows: style.position !== 'absolute',
      };
    }
    return found;
  };
  log.note = () => Object.assign(log, {presses: log.presses + 1, stood: drawn()});
  panel.addEventListener('click', event => {
    if (event.target.closest('.meta-section-toggle')) log.note();
  }, true);
  const see = () => {
    if (log.presses) log.frames.push(Object.assign(drawn(), {
      press: log.presses, stood: log.stood,
      moving: panel.getAnimations({subtree: true}).filter(animation =>
        !(animation instanceof CSSTransition) && !(animation instanceof CSSAnimation)).length,
    }));
  };
  (""" + EVERY_FRAME_JS + """)(see);
}"""

# Press the fold button of the Recommendations three times in one step
# (the card unfolds, folds and unfolds).  Where the row of the button
# is drawn, to the pixel: before the presses, after two of them and
# after the last.
THRICE_JS = """selector => {
  const toggle = document.querySelector(selector);
  const top = () => Math.round(toggle.parentNode.getBoundingClientRect().top);
  const tops = [top()];
  toggle.click();
  toggle.click();
  tops.push(top());
  toggle.click();
  tops.push(top());
  return tops;
}"""

# Have the button *selector* pressed when the page is hidden (as
# HIDDEN_PRESS_JS has it), and keep whether the page was hidden and how
# many animations a script runs in the side panel after the press.
HIDDEN_SIDE_JS = """selector => document.addEventListener('visibilitychange', () => {
  document.querySelector(selector).click();
  sessionStorage.setItem('hidden side press', JSON.stringify([document.hidden,
    document.querySelector('#meta-panel').getAnimations({subtree: true}).filter(animation =>
      !(animation instanceof CSSTransition) && !(animation instanceof CSSAnimation)).length]));
})"""

# The machine tells the page which tasks it recommends, for the first
# time since the page loaded: the change is counted as a press is.
ANSWER_JS = """() => {
  window.__side.note();
  window.dispatchEvent(new MessageEvent('message', {data:
    {type: 'recommendations', generatedAt: 1, tasks: ['Fix the parser', 'Run the tests']}}));
}"""

# The machine recommends one task, too long for its card: the list of
# cards, which shows one at a time, scrolls it.
TALL_CARD_JS = """() => window.dispatchEvent(new MessageEvent('message', {data:
  {type: 'recommendations', generatedAt: 1, tasks: ['Write the release notes. '.repeat(60)]}}))"""

RECOMMENDATIONS_CARD = "#meta-recommendations .meta-section-toggle"


def _side_panel(session: Any) -> None:
    """Show the side panel of *session* (a screen of its own on the phone) and record it."""
    session.wait(1500)
    if session.touch:
        session.press("#phone-nav [data-screen=info]")
        session.wait(900)
    session.page.evaluate(SIDE_JS)


@pytest.fixture(scope="module", params=["desktop", "phone"])
def side_cards(request: Any, playwright: Any, page_url: str) -> Iterator[dict[str, Any]]:
    """Fold and unfold the card, its long task scrolled, under an Apps grid dragged short."""
    session = _harness("session").Session(playwright, page_url, request.param)
    try:
        _side_panel(session)
        # At its default three quarters of the panel the whole grid can fit.
        # Drag the divider up to leave about two rows, then scroll the tiles:
        # the grid has a height of its own to give up and to come back to.
        x, y = session.center("#meta-launcher-section + .meta-section-resizer")
        session.drag(x, y, x, session.box("#meta-launcher")[1] + 160, 300)
        session.scroll("#meta-launcher", 120)
        # What the card holds is scrolled too: folded, it shows its first line.
        session.page.evaluate(TALL_CARD_JS)
        session.wait(500)
        session.scroll("#meta-recommendations-list", 60)
        session.begin()
        for _ in range(2):
            session.press(RECOMMENDATIONS_CARD)
            session.wait(500)
        frames = session.page.evaluate("() => window.__side.frames")
        raw = session.end(False)[0]
    finally:
        session.close()
    assert session.errors == []
    yield {
        "moves": [
            _move([frame for frame in frames if frame["press"] == press]) for press in (1, 2)
        ],
        "pops": raw["pops"],
        "jumps": raw["moves"],
    }


def _comes(move: list[dict[str, Any]], part: str) -> None:
    """Assert that *part* of the bodies fades in where the panel lays it out, in reach."""
    seen = [frame["bodies"][part] for frame in move]
    assert all(drawn["flows"] and not drawn["inert"] for drawn in seen), seen
    assert len({(drawn["top"], drawn["height"]) for drawn in seen}) == 1, seen
    assert _fades([drawn["opacity"] for drawn in seen], rising=True), seen


def _glides(move: list[dict[str, Any]], kind: str, part: str, down: bool) -> None:
    """Assert that *part* (a row or a body, by *kind*) sets out from where it stood and goes
    one way, in steps, as it is: in the layout, in reach, opaque and of one height."""
    seen = [frame[kind][part] for frame in move]
    tops = [drawn["top"] for drawn in seen]
    assert abs(tops[0] - move[0]["stood"][kind][part]["top"]) < 1, (move[0]["stood"], tops)
    assert tops == sorted(tops, reverse=not down) and len(set(tops)) >= 3, tops
    assert all(drawn["flows"] and not drawn["inert"] for drawn in seen), seen
    assert {(drawn["opacity"], drawn["height"]) for drawn in seen} == {(1, seen[-1]["height"])}


def test_the_card_of_the_side_panel_pops_nothing_and_its_pressed_button_does_not_jump(
    side_cards: dict[str, Any],
) -> None:
    """Of the two presses the harness counts no part that pops and no button that jumps."""
    assert side_cards["pops"] == [] and side_cards["jumps"] == []


def test_the_grid_over_the_card_takes_and_gives_the_room_in_the_step_of_the_press(
    side_cards: dict[str, Any],
) -> None:
    """The Apps never leave: from the first frame of a move the grid is as tall as it stays."""
    fold, reopen = side_cards["moves"]
    before, folded = fold[0]["stood"], reopen[0]["stood"]
    short, tall = before["bodies"]["meta-launcher"], folded["bodies"]["meta-launcher"]
    # The grid has the room that the card gave up, as far as the card's top edge went.
    whole, line = (stood["bodies"]["meta-recommendations-body"] for stood in (before, folded))
    grew = tall["height"] - short["height"]
    assert grew > 0 and abs(grew - (whole["height"] - line["height"])) < 0.2, (short, tall)
    assert abs(grew - (line["top"] - whole["top"])) < 0.2, (short, tall, whole, line)
    for move, rests in ((fold, tall), (reopen, short)):
        search = move[0]["stood"]["rows"]["meta-launcher-section"]
        for frame in move:
            grid = frame["bodies"]["meta-launcher"]
            assert grid["flows"] and not grid["inert"], grid
            assert all(grid[side] == rests[side] for side in ("top", "left", "height")), grid
            assert frame["rows"]["meta-launcher-section"] == search, frame


def test_a_folded_card_glides_down_with_its_buttons_and_an_unfolded_one_comes_under_them(
    side_cards: dict[str, Any],
) -> None:
    """The card folds to one line that glides down, the pressed button on it.  Unfolded, it
    fades in where it stays while its buttons glide up.  The Apps stay on screen."""
    fold, reopen = side_cards["moves"]
    body, cards, buttons = "meta-recommendations-body", "meta-recommendations-list", (
        "meta-recommendations"
    )
    # The scrolled card folds to its first line.
    assert fold[0]["stood"]["bodies"][cards]["scroll"] > 0
    assert reopen[0]["stood"]["bodies"][cards]["scroll"] == 0
    _glides(fold, "bodies", body, down=True)
    _glides(fold, "rows", buttons, down=True)
    # The buttons ride on the line: no frame draws them elsewhere on it
    # (both edges are recorded to a tenth of a pixel).
    rides = [f["rows"][buttons]["top"] - f["bodies"][body]["top"] for f in fold]
    assert max(rides) - min(rides) < 0.25, rides
    # Unfolded, the body is where it stays from the first frame, opaque; its cards fade in.
    stays = {(f["bodies"][body]["top"], f["bodies"][body]["height"]) for f in reopen}
    assert len(stays) == 1 and all(f["bodies"][body]["opacity"] == 1 for f in reopen), reopen
    _comes(reopen, cards)
    _glides(reopen, "rows", buttons, down=False)
    for frame in [*fold, *reopen]:
        assert frame["bodies"]["meta-launcher"]["opacity"] == 1


@pytest.mark.parametrize(
    ("profile", "motion"),
    [("desktop", "no-preference"), ("phone", "no-preference"), ("desktop", "reduce")],
)
def test_the_first_recommendations_arrive_in_an_already_visible_card(
    playwright: Any, page_url: str, profile: str, motion: str
) -> None:
    """The first answer changes the list, not the search row of the Apps or the card's box;
    the card's two buttons come with it."""
    session = _harness("session").Session(playwright, page_url, profile)
    try:
        _side_panel(session)
        session.page.evaluate(CARD_JS)
        session.page.emulate_media(reduced_motion=motion)
        session.begin()
        session.page.evaluate(ANSWER_JS)
        session.wait(500)
        frames, card = session.page.evaluate("() => [window.__side.frames, window.__card.frames]")
        raw = session.end(False)[0]
    finally:
        session.close()
    assert session.errors == []
    move = _move(frames)
    before = move[0]["stood"]
    # With no task the card has no buttons: the search row of the Apps is the one row.
    assert sorted(before["rows"]) == ["meta-launcher-section"]
    stood = before["bodies"]["meta-recommendations-body"]
    assert stood["opacity"] == 1
    for frame in frames:
        assert frame["rows"]["meta-launcher-section"] == before["rows"]["meta-launcher-section"]
        body = frame["bodies"]["meta-recommendations-body"]
        assert (body["top"], body["height"], body["opacity"]) == (
            stood["top"], stood["height"], 1
        ), frame
    buttons = [frame["rows"]["meta-recommendations"] for frame in frames]
    assert len({(part["top"], part["left"], part["height"]) for part in buttons}) == 1, buttons
    opacities = [part["opacity"] for frame in card for part in frame["shown"]
                 if part["text"] == "Fix the parser"]
    assert opacities[-1] == 1 and buttons[-1]["opacity"] == 1
    if motion == "reduce":
        assert len(move) == 1 and set(opacities) == {1}
        assert {part["opacity"] for part in buttons} == {1}
    else:
        assert raw["pops"] == []
        assert _fades(opacities, rising=True), opacities
        assert _fades([part["opacity"] for part in buttons], rising=True), buttons


# Record, after every frame from now on, what the Recommendations card
# shows, each as {top, height, opacity, text} (the opacity is its own
# times its parent's: a row comes with its list; the text of a row is
# its sentence, under the name of its kind): its two buttons (`tools`,
# null while they are away),
# what stands in the cards' place (`shown`: the rows of the list that
# are in sight and the line that there is none; a row also tells
# whether the list held its element when the record began, `kept`) and
# what is on its way out of the panel (`leaving`, also whether it is
# out of reach, `inert`, and how many ids it has, `ids`).  `answer`
# counts the answers of LATER_ANSWER_JS, and `moving` is as in SIDE_JS.
CARD_JS = """() => {
  const panel = document.querySelector('#meta-panel');
  const list = panel.querySelector('#meta-recommendations-list');
  const log = window.__card = {frames: [], answers: 0, held: Array.from(list.children)};
  const part = el => {
    const box = el.getBoundingClientRect();
    return {top: Math.round(box.top * 10) / 10, height: Math.round(box.height * 10) / 10,
      opacity: getComputedStyle(el).opacity * getComputedStyle(el.parentElement).opacity,
      text: (el.querySelector('.sidebar-panel-name') || el).textContent};
  };
  const seen = el => el.getClientRects().length && getComputedStyle(el).visibility === 'visible';
  const channel = new MessageChannel();
  channel.port1.onmessage = () => log.frames.push({
    answer: log.answers,
    tools: [panel.querySelector('#meta-recommendations .recommendation-tools')].filter(seen)
      .map(part)[0] || null,
    shown: [...list.children, panel.querySelector('#meta-recommendations-empty')].filter(seen)
      .map(el => Object.assign(part(el), {kept: log.held.includes(el)})),
    leaving: Array.from(panel.querySelectorAll('[data-leaving]'), el => Object.assign(part(el),
      {inert: el.inert, ids: el.querySelectorAll('[id]').length + Number(Boolean(el.id))})),
    moving: panel.getAnimations({subtree: true}).filter(animation =>
      !(animation instanceof CSSTransition) && !(animation instanceof CSSAnimation)).length,
  });
  const tick = () => { channel.port2.postMessage(0); requestAnimationFrame(tick); };
  requestAnimationFrame(tick);
}"""

# The machine tells the page again which *tasks* it recommends.  Told
# in that step: the tasks of the rows that the list holds, whether a
# press on the middle of the card would land on what is leaving, and
# how many rows the page finds on show.
LATER_ANSWER_JS = """tasks => {
  window.__card.answers += 1;
  window.dispatchEvent(new MessageEvent('message', {data:
    {type: 'recommendations', generatedAt: 2, tasks}}));
  const rows = document.querySelector('#meta-recommendations-list').children;
  const box = document.querySelector('#meta-recommendations-body').getBoundingClientRect();
  const hit = document.elementFromPoint(box.left + box.width / 2, box.top + box.height / 2);
  return [Array.from(rows, row => row.dataset.task), Boolean(hit.closest('[data-leaving]')),
    document.querySelectorAll('.recommendation-row:not([inert])').length];
}"""

# Two answers of the machine in one step, with no frame between them.
TWO_ANSWERS_JS = f"""([one, two]) => {{
  ({LATER_ANSWER_JS})(one);
  return ({LATER_ANSWER_JS})(two);
}}"""

LONG_TASK = (
    "Write the release notes of the next version, with every change that a user of the app "
    "sees, and send them to the team"
)
NO_TASK = "No recommendations yet."


@pytest.mark.parametrize(
    ("profile", "motion"),
    [("desktop", "no-preference"), ("phone", "no-preference"), ("desktop", "reduce")],
)
def test_a_later_answer_changes_the_recommendations_card_as_a_move(
    playwright: Any, page_url: str, profile: str, motion: str
) -> None:
    """Tasks fade in and out within their fixed share of the panel. The card's two buttons
    stay put for as long as a task is on show."""
    first = ["Fix the parser", "Run the tests"]
    answers = [first, [LONG_TASK, "Run the tests"], ["Run the tests"], [], first[:1]]
    session = _harness("session").Session(playwright, page_url, profile)
    try:
        _side_panel(session)
        session.page.evaluate(ANSWER_JS)
        session.wait(500)
        session.page.evaluate(CARD_JS)
        session.page.emulate_media(reduced_motion=motion)
        session.begin()
        told = []
        for tasks in answers:
            told.append(session.page.evaluate(LATER_ANSWER_JS, tasks))
            session.wait(500)
        twice = [["Run the build", "Save the file"], ["Save the file"]]
        told.append(session.page.evaluate(TWO_ANSWERS_JS, twice))
        session.wait(500)
        frames = session.page.evaluate("() => window.__card.frames")
        raw = session.end(False)[0]
    finally:
        session.close()
    assert session.errors == []
    # The list holds the answer's rows in the step of the answer, a press lands on them, and
    # the one on show is the only one found so.
    assert told == [[tasks, False, min(len(tasks), 1)] for tasks in [*answers, twice[1]]]
    assert motion == "reduce" or (raw["pops"] == [] and raw["moves"] == [])
    # A task that an answer brought and the next one took, before a frame drew it, is not
    # shown on its way out: it comes with its list, which no frame had shown yet.
    unseen = [part for frame in frames for part in frame["leaving"]
              if part["text"].startswith(twice[0][0])]
    assert all(part["opacity"] < 0.05 for part in unseen), unseen
    again, *later = ([frame for frame in frames if frame["answer"] == at] for at in range(1, 6))
    # An answer that says what the card shows changes nothing: no frame differs from another.
    stood = again[-1]
    assert all(frame == stood for frame in again), again
    assert [(part["text"], part["kept"], part["opacity"]) for part in stood["shown"]] == [
        (first[0], True, 1)
    ] and not stood["leaving"] and not stood["moving"], stood
    # Another list, a shorter one, none and one again. A task that stays
    # in the list keeps its original element.
    steps = [(LONG_TASK, False), ("Run the tests", True), (NO_TASK, False), (first[0], False)]
    for answered, (text, kept) in zip(later, steps, strict=True):
        was = stood["shown"][0]
        stood = answered[-1]
        shown = [frame["shown"] for frame in answered]
        assert all(len(parts) == 1 and parts[0]["text"].startswith(text) for parts in shown), shown
        assert stood["shown"][0]["kept"] == kept, stood
        assert all((frame["tools"] is None) == (text == NO_TASK) for frame in answered), answered
        if motion == "reduce":
            # Nobody is shown the way: every frame shows the card as it stays.
            assert all(frame == stood for frame in answered) and not stood["leaving"], answered
            continue
        move = _move(answered)
        # What came fades in where the card has it.
        came = [frame["shown"][0] for frame in move]
        assert len({part["top"] for part in came}) == 1, came
        assert _fades([part["opacity"] for part in came], rising=True), came
        # What left fades out where it stood, out of reach and with no name.
        left = [part for frame in move for part in frame["leaving"] if part["text"] == was["text"]]
        assert all(part["inert"] and not part["ids"] for part in left), left
        assert {(part["top"], part["height"]) for part in left} == {(was["top"], was["height"])}
        assert _fades([part["opacity"] for part in left], rising=False), left
        assert not move[-1]["leaving"], move[-1]
    # The buttons stand at one place whenever they are on show.
    assert len({frame["tools"]["top"] for frame in frames if frame["tools"]}) == 1


# Two answers of the machine, of which the second takes a task that the first brought
# before anybody saw it, at a moment that *when* names.  "opening": the first answers of
# all, in one step.  "fading": in one step, while the list fades in for a change that an
# earlier answer made.  "transparent": the first answers of all, the second in a later
# step, while the new list is still transparent. Hold the fade partway in or at its start
# for two frames, then resume it in the step of the second answer. Record how opaque the
# list was and what LATER_ANSWER_JS tells of the second answer.
UNSEEN_JS = f"""async ([when, pair]) => {{
  const fading = document.querySelector('#meta-recommendations-list');
  let fade = null;
  if (when !== 'opening') {{
    ({LATER_ANSWER_JS})(when === 'fading' ? ['Another list', 'Third row'] : pair[0]);
    fade = fading.getAnimations().find(animation => !(animation instanceof CSSTransition));
    fade.pause();
    fade.currentTime = when === 'fading' ? 30 : 0;
    for (let n = 0; n < 2; n++) await new Promise(requestAnimationFrame);
    await new Promise(resolve => setTimeout(resolve));
  }}
  window.__card.frames.length = 0;
  const opacity = Number(getComputedStyle(fading).opacity);
  const told = when === 'transparent'
    ? ({LATER_ANSWER_JS})(pair[1]) : ({TWO_ANSWERS_JS})(pair);
  if (fade) fade.play();
  return [opacity, told];
}}"""


@pytest.mark.parametrize("profile", ["desktop", "phone"])
@pytest.mark.parametrize("when", ["opening", "fading", "transparent"])
def test_a_task_that_no_frame_drew_is_not_shown_on_its_way_out(
    playwright: Any, page_url: str, profile: str, when: str
) -> None:
    """What an answer brought and the next one took before a frame showed it was never seen."""
    pair = [["Run the build", "Save the file"], ["Save the file"]]
    session = _harness("session").Session(playwright, page_url, profile)
    try:
        _side_panel(session)
        if when == "fading":
            session.page.evaluate(ANSWER_JS)
            session.wait(500)
        session.page.evaluate(CARD_JS)
        opacity, told = session.page.evaluate(UNSEEN_JS, [when, pair])
        session.wait(500)
        frames = session.page.evaluate("() => window.__card.frames")
    finally:
        session.close()
    assert session.errors == []
    assert told == [pair[1], False, 1]
    # The later cases are what they say: frames had drawn the list part of the way in, or
    # the list with nothing of it in sight.
    held = opacity == 0 if when == "transparent" else 0.1 < opacity < 0.9
    assert when == "opening" or held, opacity
    unseen = [part for frame in frames for part in frame["leaving"]
              if part["text"].startswith(pair[0][0])]
    assert all(part["opacity"] < 0.05 for part in unseen), unseen
    # What the second answer left stands alone at the end, in full.
    last = frames[-1]
    assert [(part["text"], part["opacity"]) for part in last["shown"]] == [(pair[1][0], 1)], last
    assert not last["leaving"] and not last["moving"], last


def test_a_change_of_the_side_panel_is_one_step_where_nobody_is_shown_the_way(
    playwright: Any, page_url: str
) -> None:
    """Under reduced motion and on a hidden page a press is one step; presses that follow one
    another in a step leave the button where the reader saw it.

    Not reachable in a browser: a page without the side panel, a panel
    that cannot animate (no ``Element.animate``: jsdom, where the node
    suites press the same button), a panel that is not drawn (the
    harness cannot close it; on the phone it stands beside the screen),
    and a part with no part that stays over it or under it (the search
    row at the top and the strip at the bottom always stay).
    """
    session = _harness("session").Session(playwright, page_url, "desktop")
    try:
        _side_panel(session)
        page = session.page
        # The fold button comes with a card.
        page.evaluate(TALL_CARD_JS)
        session.wait(500)
        for motion in ("no-preference", "reduce", "reduce"):
            page.emulate_media(reduced_motion=motion)
            session.press(RECOMMENDATIONS_CARD)
            session.wait(400)
        page.emulate_media(reduced_motion="no-preference")
        tops = page.evaluate(THRICE_JS, RECOMMENDATIONS_CARD)
        session.wait(400)
        frames = page.evaluate("() => window.__side.frames")
        page.evaluate(HIDDEN_SIDE_JS, RECOMMENDATIONS_CARD)
        page.reload()
        hidden = json.loads(page.evaluate("() => sessionStorage.getItem('hidden side press')"))
    finally:
        session.close()
    assert session.errors == []
    # The first press, with motion, folds the card as a move.  Without
    # motion the card is unfolded, and folded again, in the frame of the
    # press: no frame differs from the next.  The Apps grid stays on show.
    assert any(frame["moving"] for frame in frames if frame["press"] == 1)
    recommendations = "meta-recommendations-body"
    heights = []
    for press in (2, 3):
        at_once = [frame for frame in frames if frame["press"] == press]
        assert all(frame == at_once[0] and not frame["moving"] for frame in at_once), at_once
        assert "meta-launcher" in at_once[0]["bodies"]
        heights.append(at_once[0]["bodies"][recommendations]["height"])
    assert heights[0] > 2 * heights[1] > 0, heights
    # Three presses in one step unfold the card: the button is drawn where it stood after
    # each, and glides from there to the corner of the card, which shows whole at the end.
    assert len(set(tops)) == 1, tops
    last = [frame for frame in frames if frame["press"] == 6]
    assert abs(last[0]["rows"]["meta-recommendations"]["top"] - tops[0]) < 1, (tops, last[0])
    shown = last[-1]
    assert shown["rows"]["meta-recommendations"]["top"] < tops[0] - heights[1], (tops, shown)
    assert shown["bodies"][recommendations]["height"] == heights[0], shown
    assert shown["bodies"][recommendations]["opacity"] == 1 and not shown["moving"], shown
    assert hidden == [True, 0]


# Press *selector* and, two frames on, cancel what a script of the page
# runs on what is leaving (*leaving*).  Returns how
# many animations were cancelled and, four frames later, what is left
# of the exit: the pictures of rows that left the Chats list and the
# marks of what leaves the composer's row.
CANCEL_EXIT_JS = """async ([selector, leaving]) => {
  const frames = async count => {
    for (let i = 0; i < count; i += 1) await new Promise(requestAnimationFrame);
  };
  const scripted = animation =>
    !(animation instanceof CSSTransition) && !(animation instanceof CSSAnimation);
  document.querySelector(selector).click();
  await frames(2);
  let cancelled = 0;
  for (const el of document.querySelectorAll(leaving)) {
    for (const animation of el.getAnimations().filter(scripted)) {
      animation.cancel();
      cancelled += 1;
    }
  }
  await frames(4);
  return {
    cancelled,
    pictures: document.querySelectorAll('.history-leaving').length,
    marked: document.querySelectorAll('#input-area[data-leaving], #input-area [data-leaving]')
      .length,
  };
}"""


@pytest.mark.parametrize(
    ("profile", "press", "leaving"),
    [
        ("desktop", "#hf-completed", ".history-leaving"),
        ("phone", "#input-drawer-btn", "#input-area"),
    ],
)
def test_an_exit_that_is_cancelled_leaves_nothing_behind(
    playwright: Any, page_url: str, profile: str, press: str, leaving: str  # noqa: F811
) -> None:
    """Rows that left the Chats list and a closing composer end as if they faded."""
    session = _harness("session").Session(playwright, page_url, profile)
    try:
        if press == "#hf-completed":
            _watch_chats(session)
        left = session.page.evaluate(CANCEL_EXIT_JS, [press, leaving])
    finally:
        session.close()
    assert session.errors == []
    assert left["cancelled"] > 0, left
    assert (left["pictures"], left["marked"]) == (0, 0), left


# ---- traj: at a task's end the Trajectory line fades in whole, over pictures of the steps ----

# Record, after every frame from now on: while the transcript has no
# Trajectory line, the boxes of its rows (`rows`); from the frame the
# line is there in, how opaque the line is and the box of each picture
# of a step that folded into it, with the opacity of the block of
# pictures and the picture's `own` (`frames`).  Every box as the
# window shows it: [left, top, right, bottom].
RECORD_END_JS = """() => {
  const output = document.querySelector('#output');
  const box = el => {
    const rect = el.getBoundingClientRect();
    return [rect.left, Math.max(rect.top, 0), rect.right, Math.min(rect.bottom, innerHeight)];
  };
  const end = window.__end = {rows: [], frames: []};
  const tick = () => {
    const line = output.querySelector(':scope > .trajectory');
    if (!line) end.rows = Array.from(output.children, box).filter(row => row[3] > row[1]);
    else end.frames.push({
      line: Number(getComputedStyle(line).opacity),
      pictures: Array.from(
        document.querySelectorAll('.folded-home > .rows-left > div'),
        frame => ({
          box: box(frame), opacity: Number(getComputedStyle(frame.parentElement).opacity),
          own: Number(getComputedStyle(frame).opacity),
        })),
    });
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}"""

# Send one more step, hold its fade part of the way in (`held`: how
# opaque the step is there) and let the task end: the step is still
# coming in when it folds away, whenever the end arrives.
LATE_STEP_JS = """() => {
  const output = document.querySelector('#output');
  const {tabId} = window.__daemon.posted.find(message => message.tabId);
  window.postMessage(
    {type: 'tool_call', name: 'Bash', callId: 'late', command: 'late step', tabId}, '*');
  const wait = () => {
    const row = Array.from(output.children).find(step => step.textContent.includes('late step'));
    const fade = row && row.getAnimations()[0];
    if (!fade) return requestAnimationFrame(wait);
    fade.pause();
    fade.currentTime = 40;
    window.__end.held = Number(getComputedStyle(row).opacity);
    window.__daemon.release();
  };
  requestAnimationFrame(wait);
}"""


def _end_of_a_followed_task(
    playwright: Any, page_url: str, profile: str, motion: str, late: bool = False
) -> tuple[dict[str, Any], list[str]]:
    """Run a task as the full transcript under a reader who follows it.

    With *late* a last step arrives as the task ends (``LATE_STEP_JS``).
    Returns what ``RECORD_END_JS`` recorded of its end, and the
    elements the harness counts as popped there.
    """
    scenarios = _harness("scenarios")
    session = _harness("session").Session(
        playwright, page_url, profile, storage=scenarios.FULL_TRANSCRIPT
    )
    try:
        session.page.emulate_media(reduced_motion=motion)
        session.begin()
        scenarios.start_task(session, full=True)
        session.phase("follow the stream", moves=scenarios.ROWS, follow=True)
        session.page.wait_for_function(
            f"() => window.__daemon.sent >= {scenarios.STREAM_EVENTS}", timeout=60000
        )
        session.page.evaluate(RECORD_END_JS)
        if late:
            session.phase("task ends", reader=False)
            session.page.evaluate(LATE_STEP_JS)
            session.page.wait_for_function("() => window.__daemon.done")
            session.wait(1500)
        else:
            scenarios.end_task(session, reader=False)
        end = session.page.evaluate("() => window.__end")
        raw = session.end(False)[0]
        pops = [pop["element"] for pop in raw["pops"] if pop["phase"] == "task ends"]
    finally:
        session.close()
    assert session.errors == []
    return end, pops


@pytest.mark.parametrize("profile", ["desktop", "phone"])
def test_the_trajectory_line_fades_in_whole_over_pictures_of_the_steps_it_folds(
    playwright: Any, page_url: str, profile: str
) -> None:
    """The line comes by a fade; each step in view is a picture in its very box, and fades."""
    end, pops = _end_of_a_followed_task(playwright, page_url, profile, "no-preference")
    frames = end["frames"]
    line = [frame["line"] for frame in frames]
    assert line[0] < FULL and line[-1] == 1 and line == sorted(line), line[:12]
    first = frames[0]["pictures"]
    assert first and not frames[-1]["pictures"]
    assert all(
        any(all(abs(a - b) <= 1 for a, b in zip(picture["box"], row)) for row in end["rows"])
        for picture in first
    ), (first, end["rows"])
    fade = [frame["pictures"][0]["opacity"] for frame in frames if frame["pictures"]]
    assert fade[0] == 1 and fade == sorted(fade, reverse=True), fade
    assert [pop for pop in pops if "trajectory" in pop or "rows-left" in pop] == []


def test_the_trajectory_line_is_there_at_once_where_motion_is_unwanted(
    playwright: Any, page_url: str
) -> None:
    """Under reduced motion the line is opaque in its first frame, and no picture is shown."""
    end, _ = _end_of_a_followed_task(playwright, page_url, "phone", "reduce")
    assert end["frames"][0]["line"] == 1
    assert not any(frame["pictures"] for frame in end["frames"])


def test_a_step_that_was_still_coming_in_leaves_no_fuller_than_it_was(
    playwright: Any, page_url: str
) -> None:
    """The picture of a step that was part of the way in sets out from there, the others full."""
    end, pops = _end_of_a_followed_task(playwright, page_url, "desktop", "no-preference", late=True)
    first = end["frames"][0]["pictures"]
    assert first and 0 < end["held"] < FULL, (first, end["held"])
    late = max(first, key=lambda picture: picture["box"][1])
    assert late["own"] <= end["held"], (late, end["held"])
    assert all(picture["own"] == 1 for picture in first if picture is not late), first
    assert [pop for pop in pops if "rows-left" in pop] == []


# ---- pane: the content pane, the tabs of its strip and the row of an empty Chats list ----
#
# A content tab that opens or closes changes which panes the window
# shows: the picture before the step blends into the one after it (a
# view transition of 120 ms), so no pane, strip or composer is there
# in one frame and gone in the next, and the chat's column jumps
# nowhere.  A tab that joins a strip fades in; one that leaves others
# behind is closed at once, since the window answers no press while
# its pictures blend.  The row that says the Chats list is empty comes
# and leaves as the rows of the list do.

# Press the close button of the content tab on screen.
CLOSE_TAB_JS = """() => {
  const tabs = '#content-tab-bar .chat-tab.active, #tab-bar .chat-tab.active';
  for (const tab of document.querySelectorAll(tabs)) {
    if (tab.getClientRects().length) return tab.querySelector('.chat-tab-close').click();
  }
  throw new Error('no content tab is on screen');
}"""

# Close the content tab on screen and tell [whether the content pane
# is still open, how long each picture of a blend of the window
# takes]: once the blend runs (*then* "frames"), after the key that
# the user presses next (*then* "key"), or at once.
CLOSE_AND_TELL_JS = f"""async then => {{
  const blends = () => document.getAnimations()
    .filter(animation => String(animation.effect.pseudoElement).startsWith('::view-transition'))
    .map(animation => animation.effect.getTiming().duration);
  ({CLOSE_TAB_JS})();
  if (then === 'key') {{
    document.body.dispatchEvent(new KeyboardEvent('keydown', {{key: 'Shift', bubbles: true}}));
  }}
  for (let frame = 0; then === 'frames' && frame < 10 && !blends().length; frame += 1) {{
    await new Promise(requestAnimationFrame);
  }}
  return [document.body.classList.contains('content-pane-open'), blends()];
}}"""

# A second file, as the daemon sends it for a press on its name.
SECOND_FILE_JS = """() => window.postMessage({type: 'fileContent', path: '/demo/second.py',
  name: 'second.py', content: 'x = 1\\n', version: '1'}, '*')"""

# Record, after every frame from now on, how many tabs the strip of
# the content pane holds and how opaque the last one is.
TAB_STRIP_JS = """() => {
  const seen = window.__strip = [];
  const channel = new MessageChannel();
  channel.port1.onmessage = () => {
    const tabs = document.querySelectorAll('#content-tab-list > .chat-tab');
    seen.push([tabs.length, Number(getComputedStyle(tabs[tabs.length - 1]).opacity)]);
  };
  const tick = () => { channel.port2.postMessage(0); requestAnimationFrame(tick); };
  requestAnimationFrame(tick);
}"""

# What a daemon that has no chat answers.  The page takes the answer
# of the generation it asked for and no other.
NO_CHATS_JS = """() => {
  window.postMessage({type: 'projects', projects: [], chatProjects: {}}, '*');
  for (let generation = 0; generation < 10; generation += 1) {
    window.postMessage({type: 'history', sessions: [], offset: 0, limit: 50, generation,
      localMachine: 'demo-machine'}, '*');
  }
}"""
PROJECTS_JS = "projects => window.postMessage({type: 'projects', chatProjects: {}, projects}, '*')"
PROJECT = {"id": "p1", "name": "Alpha", "description": "", "isPinned": False, "settings": {},
           "createdAt": 1, "updatedAt": 1}


@pytest.mark.parametrize("profile", ["desktop", "phone"])
def test_a_file_opens_and_closes_with_no_pop_and_no_jump_of_the_chat(
    playwright: Any, page_url: str, profile: str
) -> None:
    """The content pane (desktop) or the file in the chat's place (phone) comes and leaves whole."""
    scenarios = _harness("scenarios")
    session = _harness("session").Session(playwright, page_url, profile)
    try:
        scenarios.open_chat(session, scenarios.CHAT_A)
        session.begin()
        session.phase("open the file")
        scenarios.open_file(session)
        session.wait(500)
        session.phase("close the file")
        session.page.evaluate(CLOSE_TAB_JS)
        session.wait(1100)
        raw = session.end(False)[0]
    finally:
        session.close()
    assert session.errors == []
    # A phone folds the composer's text field away in steps, by the
    # stylesheet's own rule, and hides it once its row is closed: the
    # harness may still hold the box the field had before the fold.
    folded = ("#task-input", "#ghost-overlay") if profile == "phone" else ()
    pops = [(pop["phase"], pop["element"]) for pop in raw["pops"]]
    assert [pop for pop in pops if pop[1] not in folded] == []
    assert [phase["name"] for phase in raw["phases"] if phase["jump_frames"]] == []


def test_the_pane_leaves_in_a_blend_and_at_once_for_a_user_who_goes_on_or_wants_no_motion(
    playwright: Any, page_url: str
) -> None:
    """The window's pictures blend in 120 ms; the next key, or reduced motion, finds the step made.
    """
    scenarios = _harness("scenarios")
    session = _harness("session").Session(playwright, page_url, "desktop")
    try:
        scenarios.open_chat(session, scenarios.CHAT_A)
        told = []
        for motion, then in (("no-preference", "frames"), ("no-preference", "key"), ("reduce", "")):
            session.page.emulate_media(reduced_motion=motion)
            scenarios.open_file(session)
            told.append(session.page.evaluate(CLOSE_AND_TELL_JS, then))
            session.wait(300)
    finally:
        session.close()
    assert session.errors == []
    assert told[0][1] and set(told[0][1]) == {120}, told
    assert [told[0][0], *told[1:]] == [False, [False, []], [False, []]], told


def test_a_second_tab_fades_into_the_strip(playwright: Any, page_url: str) -> None:
    """The tab of a second file comes by its opacity, and nothing pops with it."""
    scenarios = _harness("scenarios")
    session = _harness("session").Session(playwright, page_url, "desktop")
    try:
        scenarios.open_chat(session, scenarios.CHAT_A)
        scenarios.open_file(session)
        session.page.wait_for_selector("#content-tab-area .monaco-editor")
        session.begin()
        session.page.evaluate(TAB_STRIP_JS)
        session.phase("open a second file")
        session.page.evaluate(SECOND_FILE_JS)
        session.wait(600)
        strip = session.page.evaluate("() => window.__strip")
        raw = session.end(False)[0]
    finally:
        session.close()
    assert session.errors == []
    second = [opacity for tabs, opacity in strip if tabs == 2]
    assert _fades(second[:30], rising=True) and second[-1] == 1, second[:30]
    assert [(pop["phase"], pop["element"]) for pop in raw["pops"]] == []


def test_the_row_of_an_empty_chats_list_leaves_and_comes_with_no_pop(
    playwright: Any, page_url: str
) -> None:
    """The row "No chats yet" gives its place to the first project and takes it back from the last.
    """
    session = _harness("session").Session(playwright, page_url, "desktop")
    try:
        page = session.page
        page.evaluate(NO_CHATS_JS)
        page.wait_for_selector("#history-list > .sidebar-empty")
        session.wait(300)
        session.begin()
        for phase, projects, row in (("first project", [PROJECT], ".history-project"),
                                     ("last project leaves", [], ".sidebar-empty")):
            session.phase(phase)
            page.evaluate(PROJECTS_JS, projects)
            page.wait_for_selector(f"#history-list > {row}:not([data-leaving])")
            session.wait(600)
        raw = session.end(False)[0]
    finally:
        session.close()
    assert session.errors == []
    assert [(pop["phase"], pop["element"]) for pop in raw["pops"]] == []


# ---- a hair before the start ----

# Watch, from now on, every animation of the page that runs once, made
# by a script (Element.animate) or by the stylesheet (a transition
# fills backwards by itself, and what runs on and on sets out from the
# element's own look): once found, it is put where it sets out from
# and then a moment before that, and what its element is drawn as at
# the two is compared; it then goes on from where it was.  `__before`
# lists the animations whose element is drawn otherwise a moment
# before the start, each as [class, properties, at the start, before].
BEFORE_START_JS = """() => {
  const seen = new WeakSet();
  const found = window.__before = [];
  const timing = new Set(['offset', 'easing', 'composite', 'computedOffset']);
  const look = () => {
    for (const animation of document.getAnimations()) {
      const el = animation.effect.target;
      const end = animation.effect.getComputedTiming().endTime;
      if (animation.transitionProperty || end === Infinity || seen.has(animation) || !el) continue;
      seen.add(animation);
      const keys = animation.effect.getKeyframes().flatMap(frame => Object.keys(frame));
      const props = [...new Set(keys)].filter(key => !timing.has(key));
      const style = getComputedStyle(el);
      const now = animation.currentTime;
      // An animation that is played backwards sets out from its end.
      const back = animation.playbackRate < 0;
      animation.currentTime = back ? end : 0;
      const start = String(props.map(prop => style[prop]));
      animation.currentTime = back ? end + 1 : -1;
      const before = String(props.map(prop => style[prop]));
      animation.currentTime = now;
      if (start !== before) found.push([el.className, String(props), start, before]);
    }
    requestAnimationFrame(look);
  };
  requestAnimationFrame(look);
}"""


@pytest.mark.parametrize("name", ["S1", "S2F", "S4", "S5"])
def test_a_frame_a_hair_before_the_start_of_an_animation_draws_what_it_sets_out_from(
    playwright: Any, page_url: str, name: str
) -> None:
    """A busy page finds a fade a hair before its start: what comes is not drawn in full there.

    The browser gives an animation its start time a frame after it was
    made; a page that is busy then reads its clock a hair before that
    time (a current time of -0), where an animation that does not fill
    backwards shows the element as it will be at the end: one frame of
    a row at full opacity before it fades in, or of a row at its new
    place before it glides there.  The scenarios are the harness's own:
    the load with the Chats list, a task streamed and ended in the full
    transcript, panels folded and unfolded, and the menus and Settings.
    """
    scenario = next(each for each in _harness("scenarios").SCENARIOS if each.name == name)
    session = _harness("session").Session(
        playwright, page_url, "desktop", storage=scenario.storage
    )
    try:
        session.page.evaluate(BEFORE_START_JS)
        scenario.run(session)
        found = session.page.evaluate("() => window.__before")
    finally:
        session.close()
    assert session.errors == []
    assert found == []
