# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (module fixtures imported from other test modules)
"""With ``prefers-reduced-motion: reduce`` nothing on the chat page is animated.

The stylesheet's durations are tokens that are 0 there, but a rule that
states its own duration (a ring that turns once in 0.8s, a button that
blinks) runs all the same unless a rule stills it.  Each test brings
the real page in Chromium into its busy states and reads
``document.getAnimations()`` frame by frame:

* under the loading cover (a stand-in daemon that gives the page no
  socket), where the ring would turn;
* idle, and while a task runs (``scripts/ui_smoothness``'s fake
  daemon): a tool call under way, the composer's comet and the aurora,
  the rings of the composer and of a running chat in the Chats list,
  the "?" of a chat that waits for an answer, Stop pressed and not
  answered yet, and the answer's text streaming in;
* in the states only a microphone or a slow answer brings (listening,
  hearing, transcribing, a section being refreshed), put on by the
  class the page's scripts give them, with the More menu open, which
  holds the voice trigger's button;
* on the Projects page, with the pointer on the pin of a new project,
  whose fill would fade in: read from the transitions that begin, which
  a look at the next frames could miss.

Nothing runs there under reduced motion, and what marked a busy state
by moving is still on screen, standing still.  Where no such wish is
stated the same states do animate, so no test passes on an empty page.
"""

from __future__ import annotations

from typing import Any

import pytest

from kiss.tests.webapp.test_chat_smoothness import (
    _harness,
    page_url,  # noqa: F401  (module fixture used by param name)
    playwright,  # noqa: F401  (module fixture used by param name)
)
from kiss.tests.webapp.test_loading_cover import _window

# The names of the animations that run in any of the next frames, sorted.  An animation of
# no length (a duration of 0s) shows nothing between its ends and is not one.
_RUNNING_JS = """
frames => new Promise(done => {
  const names = new Set();
  requestAnimationFrame(function look() {
    for (const animation of document.getAnimations()) {
      if (animation.playState !== 'running') continue;
      if (!(animation.effect.getComputedTiming().activeDuration > 0)) continue;
      names.add(animation.animationName || animation.transitionProperty || 'script');
    }
    frames -= 1;
    if (frames > 0) requestAnimationFrame(look);
    else done([...names].sort());
  });
})
"""

# Resolves once no animation made by a script has run for ten frames on end: what the load
# itself brought (the Chats list, the header's pills) has faded in.
_LOAD_OVER_JS = """
() => new Promise(done => {
  let still = 0;
  requestAnimationFrame(function look() {
    const fading = document.getAnimations().some(animation =>
      !animation.animationName && !animation.transitionProperty &&
      animation.playState === 'running');
    still = fading ? 0 : still + 1;
    if (still < 10) requestAnimationFrame(look);
    else done();
  });
})
"""

# Which of the marks (selectors) are not on screen: absent, without a box, or not to be seen.
_UNSEEN_JS = """
selectors => selectors.filter(selector => {
  const mark = document.querySelector(selector);
  if (!mark) return true;
  const box = mark.getBoundingClientRect();
  const seen = mark.checkVisibility({checkOpacity: true, checkVisibilityCSS: true});
  return !(seen && box.width > 0 && box.height > 0);
})
"""

# Whether all of the marks (selectors) are on screen.
_ALL_SEEN_JS = f"selectors => ({_UNSEEN_JS})(selectors).length === 0"

# Notes every transition that begins on the page from now on, as "<the classes of its
# element>: <property>".  None begins where its duration and its delay are 0, and none is
# missed: a fill that fades in for a tenth of a second may be over before a frame is read.
_NOTE_TRANSITIONS_JS = """
() => {
  window.kissBegun = [];
  document.addEventListener('transitionrun', function note(event) {
    window.kissBegun.push(event.target.className + ': ' + event.propertyName);
  });
}
"""

# Whether the element of the selector is filled with the palette's hover colour.
_HOVER_FILLED_JS = """
selector => {
  const probe = document.body.appendChild(document.createElement('i'));
  probe.style.color = 'var(--hover)';
  const fill = getComputedStyle(probe).color;
  probe.remove();
  return getComputedStyle(document.querySelector(selector)).backgroundColor === fill;
}
"""

# The pin of the project that New project opens, and what its fill is noted as.
_PIN = ".projects-new-slot .project-pin-btn"
_PIN_FILL = "project-pin-btn: background-color"

# The daemon's news that two chats of the list run, the second one waiting for an answer:
# its next list of chats, sent once more with that said of its first two rows.
_TWO_CHATS_RUN_JS = """
() => {
  window.addEventListener('message', function relist(message) {
    const list = message.data;
    if (list.type !== 'history' || list.offset) return;
    window.removeEventListener('message', relist);
    const rows = list.sessions.map((row, index) => index > 1 ? row : Object.assign({}, row, {
      is_running: true, chat_running: true, awaiting_answer: index === 1,
    }));
    window.postMessage(Object.assign({}, list, {sessions: rows}), '*');
  });
  window.postMessage({type: 'tasks_updated'}, '*');
}
"""

# The event of the fake daemon's stream at which a task waits with its first tool call
# (a Bash command) under way, and one some answers later.
_IN_A_TOOL_CALL = 13
_SOME_ANSWERS_LATER = 80

# What marks the busy states of a running task: the ring of the composer and of a running
# chat in the Chats list, the "?" of a chat that waits for an answer, and Stop.
_MARKS = [
    "#wait-spinner.active",
    "#history-list .sidebar-item-running.status-spinner",
    "#history-list .sidebar-item-asking",
    "#stop-btn.stopping",
]

# The states that a microphone or a slow answer brings, as (element, class, animation): put
# on, each runs the animation its rule names unless the reader asked for no motion.
_STATES = [
    ("#input-text-wrap", "listening", "kiss-listening-blink"),
    ("#voice-btn", "voice-listening", "voice-pulse"),
    ("#voice-btn", "voice-triggered", "blink-pending"),
    ("#voice-btn", "voice-transcribing", "blink-pending"),
    ("#dictate-btn", "active", "voice-pulse"),
    ("#dictate-btn", "dictate-transcribing", "blink-pending"),
    ("#dictate-btn", "dictate-hearing", "blink-pending"),
    ("#meta-skills-refresh", "spinning", "kapp-spin"),
]

# What runs while a tool call is under way and Stop is pressed, where motion is welcome.
_AT_WORK = {
    "aurora-drift", "blink-pending", "comet-turn", "line-sheen", "node-pulse", "running-pulse",
    "status-spin",
}

# Puts each state on in turn; returns, per state, the animations that then run.
_RUNNING_IN_STATES_JS = f"""
async states => {{
  const running = {_RUNNING_JS};
  const found = [];
  for (const [selector, state] of states) {{
    const element = document.querySelector(selector);
    element.classList.add(state);
    found.push(await running(3));
    element.classList.remove(state);
  }}
  return found;
}}
"""


@pytest.mark.parametrize(
    ("motion", "running"), [("reduce", []), ("no-preference", ["status-spin"])]
)
def test_the_ring_of_the_loading_cover_stands_still_under_reduced_motion(
    playwright: Any, motion: str, running: list[str],
) -> None:
    """The cover's ring turns, and stands still, on screen, for a reader who asked for no motion."""
    browser = playwright.chromium.launch()
    try:
        with _window(browser, reduced_motion=motion) as (page, url):
            page.goto(url)
            assert page.evaluate(_RUNNING_JS, 5) == running
            assert page.evaluate(_UNSEEN_JS, [".kiss-server-loading-spinner"]) == []
    finally:
        browser.close()


@pytest.mark.parametrize("motion", ["reduce", "no-preference"])
def test_a_running_task_animates_nothing_under_reduced_motion(
    playwright: Any, page_url: str, motion: str,
) -> None:
    """Idle, with a tool call under way and Stop pressed, and while text streams in."""
    scenarios = _harness("scenarios")
    session = _harness("session").Session(
        playwright, page_url, "desktop", storage=scenarios.FULL_TRANSCRIPT
    )
    try:
        page = session.page
        page.emulate_media(reduced_motion=motion)
        # The load's own fades began before the page knew of the reader's wish.
        page.evaluate(_LOAD_OVER_JS)
        idle = page.evaluate(_RUNNING_JS, 5)
        session.begin()
        scenarios.start_task(session, full=True, hold_at=_IN_A_TOOL_CALL)
        page.wait_for_function(f"() => window.__daemon.sent >= {_IN_A_TOOL_CALL}")
        page.evaluate(_TWO_CHATS_RUN_JS)
        page.wait_for_selector("#history-list .sidebar-item-asking")
        session.press("#stop-btn")
        # The composer's ring comes a quarter of a second after the stream's last event and
        # fades in: the frames are read once it and the other marks are drawn.
        page.wait_for_function(_ALL_SEEN_JS, arg=_MARKS)
        held = page.evaluate(_RUNNING_JS, 10)
        unseen = page.evaluate(_UNSEEN_JS, _MARKS)
        session.daemon("release", _SOME_ANSWERS_LATER)
        streaming = page.evaluate(_RUNNING_JS, 40)
    finally:
        session.close()

    assert session.errors == []
    assert idle == []
    assert unseen == []
    if motion == "reduce":
        assert (held, streaming) == ([], [])
    else:
        assert _AT_WORK <= set(held)
        assert "fadeIn" in streaming


@pytest.mark.parametrize("motion", ["reduce", "no-preference"])
def test_the_states_of_the_microphone_and_of_a_refresh_stand_still_under_reduced_motion(
    playwright: Any, page_url: str, motion: str,
) -> None:
    """Listening, hearing, transcribing and refreshing blink, pulse and turn, or stand still."""
    session = _harness("session").Session(playwright, page_url, "desktop")
    try:
        session.page.emulate_media(reduced_motion=motion)
        session.page.click("#skills-app-btn")
        session.page.wait_for_selector(".kapp-tab-view #meta-skills-refresh")
        session.press("#more-btn")
        session.page.wait_for_selector("#voice-btn")
        session.wait(500)
        running = session.page.evaluate(_RUNNING_IN_STATES_JS, [state[:2] for state in _STATES])
    finally:
        session.close()

    assert session.errors == []
    if motion == "reduce":
        assert running == [[]] * len(_STATES)
    else:
        assert all(state[2] in names for state, names in zip(_STATES, running)), running


@pytest.mark.parametrize("motion", ["reduce", "no-preference"])
def test_the_pin_of_a_project_is_filled_at_once_under_reduced_motion(
    playwright: Any, page_url: str, motion: str,
) -> None:
    """Projects, New project, the pointer onto the pin: no transition begins, the fill is there."""
    session = _harness("session").Session(playwright, page_url, "desktop")
    try:
        page = session.page
        page.emulate_media(reduced_motion=motion)
        page.evaluate(_NOTE_TRANSITIONS_JS)
        page.click("#projects-row")
        page.click(".projects-new-btn")
        page.hover(_PIN)
        page.wait_for_function(_HOVER_FILLED_JS, arg=_PIN)
        begun = page.evaluate("window.kissBegun")
    finally:
        session.close()

    assert session.errors == []
    if motion == "reduce":
        assert begun == []
    else:
        assert _PIN_FILL in begun
