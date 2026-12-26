# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here

"""Every running-task spinner is the composer's wait spinner.

Two places show a "task is running" ring:

* the composer's ``#wait-spinner`` under the chat textbox;
* the ``.status-spinner`` at the left of every running row in the
  history panel and in the chat tab strip.

They are one CSS rule, so the tests compare their *computed* styles in
a real Chromium: size, ring thickness, one arc that fades out behind
its head, and the very same keyframe animation.

The page is a real daemon's own (``daemon_window`` of
``test_history_failed_red_cross.py``), and the task that runs is one
the daemon holds as running: its row carries the ring as the list
loads, and the composer and the tab strip carry theirs once the reader
has picked the task's chat.  Each step waits for the frame the daemon
answers it with (``await_frame``, ``DAEMON_S``) and then gives the page
``PAGE_MS`` to show it.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from playwright.sync_api import Browser, Page, expect

from kiss.tests.webapp.test_history_failed_red_cross import (
    PAGE_MS,
    await_frame,
    daemon_browser,  # noqa: F401  (module fixture used by param name)
    daemon_window,
    received_so_far,
    unfold_chat,
)

_RUNNING_ROW = ".sidebar-item.running-item > .sidebar-item-running.status-spinner"


def _tasks() -> list[dict[str, Any]]:
    """The daemon's tasks: a failed one, one that runs, and one that succeeded."""
    now = time.time()
    return [
        {"chat_id": "fail", "task": "failing task", "result": "Task stopped by user",
         "timestamp": now - 300},
        {"chat_id": "run", "task": "running task", "running": True, "timestamp": now - 200},
        {"chat_id": "ok", "task": "successful task", "result": "done", "timestamp": now - 100},
    ]


# Whether the page was told that the task of the chat on screen runs.
_CHAT_RUNS_JS = """
() => window._testApi.openTabs().some(
  tab => tab.id === window._testApi.getActiveTabId() && tab.isRunning)
"""


def _await_three_rows(page: Page, received: list[str]) -> None:
    """Wait for the daemon's answer to the page's request for its rows, then
    for the three rows, which the page has :data:`PAGE_MS` to draw."""
    await_frame(page, received, "history", offset=0)
    expect(page.locator("#history-list .sidebar-item")).to_have_count(3, timeout=PAGE_MS)


def _pick_running_chat(page: Page, received: list[str]) -> None:
    """Bring the running task's chat on screen by its line of the CHATS list,
    and wait until the daemon has told the page that its task runs."""
    _await_three_rows(page, received)
    seen = received_so_far(page, received)
    page.locator(
        '#history-list .history-chat-group[data-chat-id="run"] > .history-chat-header'
    ).click(timeout=PAGE_MS)
    # The daemon answers the chat's resume with the `status` of its task: it runs.
    await_frame(page, received, "status", seen, running=True)
    page.wait_for_function(_CHAT_RUNS_JS, timeout=PAGE_MS)


# The ring properties that must agree between the surfaces.  Colours are
# deliberately left out: a surface may name its own (--ring-paint).
_RING_PROBE = """
(sel) => {
  const el = document.querySelector(sel);
  if (!el) return {error: 'no element ' + sel};
  const cs = getComputedStyle(el);
  return {
    width: cs.width,
    height: cs.height,
    borderRadius: cs.borderRadius,
    // The ring is the rim of the disc: a radial mask cuts the rest away.
    ringCut: cs.maskImage,
    // A single arc: one turn of a conic gradient that starts clear.
    singleArc: cs.backgroundImage.startsWith('conic-gradient(from 90deg, rgba(0, 0, 0, 0)'),
    animationName: cs.animationName,
    animationDuration: cs.animationDuration,
    animationTimingFunction: cs.animationTimingFunction,
    animationIterationCount: cs.animationIterationCount,
    animationPlayState: cs.animationPlayState,
    opacity: cs.opacity,
    visible: el.offsetWidth > 0 && el.offsetHeight > 0,
  };
}
"""


def _ring(page: Page, selector: str) -> dict:
    info = dict(page.evaluate(_RING_PROBE, selector))
    assert "error" not in info, info
    return info


def _wait_for_composer_spinner(page: Page) -> None:
    """Wait until ``#wait-spinner`` is active (main.js shows it 250ms
    into a run the page knows of) and has faded in (a 0.2s opacity
    transition)."""
    page.wait_for_function(
        "(el => el && getComputedStyle(el).opacity === '1')"
        "(document.querySelector('#wait-spinner.active'))",
        timeout=PAGE_MS,
    )


def _assert_same_ring(a: dict, b: dict) -> None:
    for key in (
        "width", "height", "borderRadius", "ringCut",
        "animationName", "animationDuration", "animationTimingFunction",
        "animationIterationCount",
    ):
        assert a[key] == b[key], f"{key}: {a[key]!r} != {b[key]!r}\n{a}\n{b}"
    assert a["singleArc"] and b["singleArc"], (a, b)
    assert a["animationName"] not in ("none", ""), a
    assert a["animationIterationCount"] == "infinite", a


def test_history_row_spinner_is_the_composer_wait_spinner(
    daemon_browser: Browser, tmp_path: Path,  # noqa: F811
) -> None:
    """The running row's ring and the active ``#wait-spinner`` share
    every geometric and animation property and both spin."""
    with daemon_window(daemon_browser, tmp_path / "daemon", _tasks()) as (page, _sent, received):
        # The composer's spinner turns while the task of the chat on screen runs.
        _pick_running_chat(page, received)
        _wait_for_composer_spinner(page)
        wait = _ring(page, "#wait-spinner.active")
        row = _ring(page, _RUNNING_ROW)
        _assert_same_ring(wait, row)
        assert wait["width"] == "12px" and wait["height"] == "12px", wait
        assert wait["ringCut"].startswith("radial-gradient("), wait
        assert "calc(100% - 2px)" in wait["ringCut"], f"the ring is 2px thick: {wait}"
        assert wait["animationDuration"] == "0.8s", wait
        assert wait["animationTimingFunction"] == "linear", wait
        assert wait["animationPlayState"] == "running", wait
        assert row["animationPlayState"] == "running", row
        assert wait["opacity"] == "1" and wait["visible"], wait
        assert row["visible"], row


# Freeze the running row's spinner at an instant of its animation and
# report where its box is.  The ring is rotated by the `rotate` property;
# a ring that turns in place keeps its bounding-box centre fixed, one
# that orbits (an offset applied through `transform`, which the browser
# composes BEFORE `rotate`) moves it around the offset's origin.
_FRAME_PROBE = """
(ms) => {
  const el = document.querySelector(
    '.sidebar-item.running-item > .sidebar-item-running.status-spinner');
  if (!el.offsetWidth) throw new Error('the running row is not on screen');
  const anim = el.getAnimations()[0];
  anim.pause();
  anim.currentTime = ms;
  const r = el.getBoundingClientRect();
  // The first line of the task text: the box of its first character.
  const text = el.parentElement.querySelector('.sidebar-item-text');
  const range = document.createRange();
  range.setStart(text.firstChild, 0);
  range.setEnd(text.firstChild, 1);
  const line = range.getBoundingClientRect();
  const cs = getComputedStyle(el);
  return {
    cx: (r.left + r.right) / 2, cy: (r.top + r.bottom) / 2,
    rotate: cs.rotate, transform: cs.transform,
    firstLineCentre: (line.top + line.bottom) / 2,
  };
}
"""


def test_history_row_spinner_turns_in_place(daemon_browser: Browser, tmp_path: Path) -> None:  # noqa: F811
    """The running row's ring rotates about its own centre: frozen at
    four instants of one turn, the ring's box stays put (and stays
    centred on the first line of the task text) while its rotation
    angle changes."""
    with daemon_window(daemon_browser, tmp_path / "daemon", _tasks()) as (page, _sent, received):
        _await_three_rows(page, received)
        # A chat's rows sit folded under its header: the reader unfolds the running one.
        expect(unfold_chat(page, "run").locator(".sidebar-item")).to_be_visible(timeout=PAGE_MS)
        frames = [dict(page.evaluate(_FRAME_PROBE, ms)) for ms in (0, 200, 400, 600)]
    angles = {f["rotate"] for f in frames}
    assert len(angles) == 4, f"the animation was not sampled at distinct angles: {frames}"
    for f in frames:
        assert f["transform"] == "none", f"an offset through `transform` makes it orbit: {f}"
    first = frames[0]
    for f in frames[1:]:
        assert abs(f["cx"] - first["cx"]) < 0.01 and abs(f["cy"] - first["cy"]) < 0.01, (
            f"the ring revolves instead of rotating: {frames}"
        )
    assert abs(first["cy"] - first["firstLineCentre"]) < 1.0, (
        f"the ring is not centred on the first text line: {first}"
    )


def test_tab_strip_spinner_is_the_composer_wait_spinner(
    daemon_browser: Browser, tmp_path: Path,  # noqa: F811
) -> None:
    """The chat tab strip's running icon is the same ring too."""
    with daemon_window(daemon_browser, tmp_path / "daemon", _tasks()) as (page, _sent, received):
        _pick_running_chat(page, received)
        _wait_for_composer_spinner(page)
        _assert_same_ring(
            _ring(page, "#wait-spinner.active"),
            _ring(page, ".chat-tab-spinner.status-spinner"),
        )

