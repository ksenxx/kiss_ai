# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E tests: composer buttons are spread out and never overlap.

The composer row below the input textbox (``#input-footer`` in
``media/chat.html``) holds the left button group (``#footer-tools``:
the burger menu ``#menu-btn``, new chat ``#new-chat-btn``, the dictation
mic ``#dictate-btn`` and the "..." overflow menu ``#more-btn``) and the
right group (``#input-actions``: model button ``#model-btn``, then
send/stop).  Inject promptlet, the voice trigger, share and attach live
inside the "..." menu and are not part of the idle row.  The button
that folds the composer away (``#input-drawer-btn``, in the same group)
is a handle on the top edge of the composer box while the text box
shows.  Once the composer is folded it is the row's first button in a
mouse's window and on a tablet, and on a phone the one thing left of
the composer: a round button that floats over the transcript.

Historically ``remote-codex.css`` pulled the remote webapp's
circular controls together with ``margin-left/right: -8px``, so the
adjacent touch targets physically overlapped each other (every inner
edge overlapped by 8-16px) and the burger/attach circles overlapped
the model button, and ``#input-footer`` drew a ``border-top`` separator
line across the composer.

This test asserts the new layout:

* every adjacent pair of composer controls keeps a positive gap
  between their bounding boxes (no overlapping touch targets),
* the controls are 28px for a mouse at any window width and keep
  their full 36px touch targets for a finger; they stand 2px apart,
  7px from the box's sides and 5px above its bottom edge, under text
  that starts 13px from the box's left and 9px under its top (the
  measures of the box people write to each other in),
* the idle remote footer stays on a single row at typical phone widths
  (~390px and up; the model button is capped and truncates instead of
  pushing buttons around, and narrower screens wrap without overlap),
* in the cramped production state — a 320px phone while a task runs,
  when the footer also shows the wait spinner AND the stop button
  next to send — the row may wrap, but no two controls ever overlap
  and the model button never collapses below its 72px floor,
* in the desktop split layout with the chat pane at its minimum width
  while a task runs, the model name truncates so the spinner and Stop
  stay inside the composer, clear of the task info panel beside it,
* ``#input-footer`` no longer draws a separator line (zero border-top),
* the new-chat button draws a chat bubble with a "+" inside it, at
  the bubble's top right,
* the fold button sits centred on the top edge of the composer box,
  above the text, while the text box shows,
* pressed in a mouse's window of any width or on a tablet, it is the
  button where the row starts, in a box that keeps the strip under it,
* on a phone the folded composer, folded by the user or by the phone
  itself while a task runs, takes no room and the strip goes with it:
  the fold button alone floats over the transcript's lower right
  corner, the transcript's last line scrolls clear of it, and one tap
  on it brings the composer back as it was; over a file shown in the
  chat's place nothing shows of the composer the user folded.

The tests drive the production ``RemoteAccessServer`` + a real
headless Chromium against the page it actually serves; the measures
and the folds are read on the page of a daemon that answers
(``harness``).  With the old CSS the overlap assertions fail with
negative gaps.
"""

from __future__ import annotations

import asyncio
import threading
from operator import itemgetter
from pathlib import Path
from typing import Any

import pytest
from playwright.sync_api import Browser, BrowserContext, Page, sync_playwright

from kiss.tests.conftest import goto_retrying_network_change, mark_version_seen
from kiss.tests.server.test_explorer_scm_commands import (
    ExplorerHarness,
    harness,  # noqa: F401  (module fixture used by param name)
)
from kiss.tests.webapp.test_iphone_display_corners import _TASK_JS, _show_file
from kiss.tests.webapp.test_mobile_swipe_screens import (
    _swipe_right,
    _touch_session,
    _wait_screen,
)
from kiss.tests.webapp.test_phone_machine_dropdown import _IPHONE_UA
from kiss.tests.webapp.test_workspace_sections import (
    browser,  # noqa: F401  (module fixture used by param name)
)

_LEFT_GROUP_IDS = [
    "menu-btn",
    "new-chat-btn",
    "dictate-btn",
    "more-btn",
]
_ALL_IDS = _LEFT_GROUP_IDS + ["model-btn", "send-btn"]
# While a task runs, main.js shows send AND stop plus the wait spinner
# (setRunningState: sendBtn stays flex, stopBtn becomes flex, spinner
# turns active), so the running footer holds two more controls.
_RUNNING_IDS = _ALL_IDS + ["wait-spinner", "stop-btn"]

_ENTER_RUNNING_STATE_JS = """
() => {
  document.getElementById('stop-btn').style.display = 'flex';
  document.getElementById('wait-spinner').classList.add('active');
}
"""

# The served chat.html boots with #app hidden (display:none) and only
# main.js's setServerLoading(false) reveals it — an event driven by
# the daemon connection, which this pure-layout test has no stake in
# (and which occasionally never fires here because the page is loaded
# without authenticating). Reveal the UI exactly the way
# setServerLoading(false) does, so the geometry is deterministic.
_REVEAL_APP_JS = """
() => {
  const overlay = document.getElementById('kiss-server-loading');
  if (overlay) overlay.style.display = 'none';
  const app = document.getElementById('app');
  if (app) app.style.display = '';
}
"""

_FOOTER_LAID_OUT_JS = """
() => {
  const footer = document.getElementById('input-footer');
  return !!footer && footer.getBoundingClientRect().width > 0;
}
"""

# The served page boots with the placeholder label "loading..." and swaps
# in the daemon's model name whenever that answer lands, which this layout
# test has no stake in.  A short label makes a button narrower than its cap
# with nothing cut (67.7px for the placeholder on Windows), so the boxes
# are read with a model name longer than the cap, as most are, set in the
# same script that reads them.
_GEOMETRY_JS = """
(ids) => {
  document.getElementById('model-name').textContent =
    '\\u200eprovider/a-model-with-a-long-name\\u200e';
  const out = {boxes: {}};
  for (const id of ids) {
    const r = document.getElementById(id).getBoundingClientRect();
    out.boxes[id] = {
      left: r.left, right: r.right, top: r.top, bottom: r.bottom,
      width: r.width, height: r.height,
    };
  }
  const footer = document.getElementById('input-footer');
  out.footerBorderTop =
    getComputedStyle(footer).borderTopWidth;
  return out;
}
"""


# The fold button's box beside the composer box, the text box and the
# first button of the row.
_FOLD_BUTTON_JS = """
() => {
  const box = (id) => {
    const r = document.getElementById(id).getBoundingClientRect();
    return {left: r.left, right: r.right, top: r.top, bottom: r.bottom,
            width: r.width, height: r.height};
  };
  const input = document.getElementById('task-input');
  return {
    button: box('input-drawer-btn'), composer: box('input-container'),
    menu: box('menu-btn'),
    textTop: input.getBoundingClientRect().top
      + parseFloat(getComputedStyle(input).paddingTop),
  };
}
"""


# The new-chat button's icon, in the units of its 24x24 drawing: the
# box of the bubble's outline (its first path), the boxes of the other
# strokes, and whether each stroke's two ends lie inside the outline.
_NEW_CHAT_ICON_JS = """
() => {
  const svg = document.querySelector('#new-chat-btn svg');
  const [bubble, ...strokes] = svg.querySelectorAll('path');
  const box = (el) => {
    const b = el.getBBox();
    return {x: b.x, y: b.y, width: b.width, height: b.height};
  };
  const ends = (el) => [el.getPointAtLength(0), el.getPointAtLength(el.getTotalLength())];
  const drawn = svg.getBoundingClientRect();
  return {
    drawn: [drawn.width, drawn.height],
    bubble: box(bubble),
    strokes: strokes.map(box),
    endsInBubble: strokes.flatMap(ends).map((p) => bubble.isPointInFill(p)),
    outsideBubble: bubble.isPointInFill(new DOMPoint(23, 23)),
  };
}
"""


def _assert_new_chat_icon(icon: dict) -> None:
    """Assert the icon is a chat bubble with a "+" inside it, at the
    bubble's top right.

    Args:
        icon: The ``_NEW_CHAT_ICON_JS`` probe result.
    """
    assert icon["drawn"] == [16, 16], icon
    bubble = icon["bubble"]
    assert bubble["width"] >= 18 and bubble["height"] >= 18, (
        f"the bubble fills the 24x24 drawing: {icon}"
    )
    # The "+": an upright and a level stroke of one length that cross
    # at their middles.
    assert len(icon["strokes"]) == 2, icon
    upright, level = sorted(icon["strokes"], key=itemgetter("width"))
    assert upright["width"] == 0 and level["height"] == 0, icon
    assert upright["height"] == level["width"] > 0, icon
    centre_x = upright["x"]
    centre_y = level["y"]
    assert centre_x == level["x"] + level["width"] / 2, icon
    assert centre_y == upright["y"] + upright["height"] / 2, icon
    # Inside the bubble, in its top right quarter.
    assert icon["endsInBubble"] == [True] * 4, icon
    assert icon["outsideBubble"] is False, icon
    assert centre_x > bubble["x"] + bubble["width"] / 2, icon
    assert centre_y < bubble["y"] + bubble["height"] / 2, icon


def _assert_buttons_spread_out(geometry: dict, min_gap: float) -> None:
    """Assert every adjacent pair of visible composer controls keeps
    at least *min_gap* px between their bounding boxes and that all
    controls sit on one row (equal vertical centers).

    Args:
        geometry: The ``_GEOMETRY_JS`` probe result.
        min_gap: Minimum horizontal gap between adjacent boxes.
    """
    boxes = geometry["boxes"]
    for a, b in zip(_LEFT_GROUP_IDS, _LEFT_GROUP_IDS[1:]):
        gap = boxes[b]["left"] - boxes[a]["right"]
        assert gap >= min_gap, (
            f"gap {a} -> {b} is {gap:.2f}px; the buttons below the "
            f"input textbox must be spread out by at least "
            f"{min_gap:.0f}px and must not overlap"
        )
    model_gap = boxes["model-btn"]["left"] - boxes["more-btn"]["right"]
    assert model_gap >= min_gap, (
        f"gap more-btn -> model-btn is {model_gap:.2f}px; the left and "
        "right button groups must not overlap"
    )
    send_gap = boxes["send-btn"]["left"] - boxes["model-btn"]["right"]
    assert send_gap >= min_gap, (
        f"gap model-btn -> send-btn is {send_gap:.2f}px; the model button "
        "and the send button must not overlap"
    )
    centers = [
        (boxes[i]["top"] + boxes[i]["bottom"]) / 2
        for i in _ALL_IDS
    ]
    assert max(centers) - min(centers) <= 1.0, (
        f"composer controls must share one row, got centers {centers}"
    )


def _assert_no_overlap(boxes: dict) -> None:
    """Assert no two composer controls' bounding boxes intersect.

    Used for the cramped layouts (narrow viewport, running state)
    where the row is allowed to wrap: whatever row each control lands
    on, controls must never sit on top of each other.
    """
    ids = list(boxes)
    for i, a in enumerate(ids):
        for b in ids[i + 1 :]:
            ra, rb = boxes[a], boxes[b]
            separated = (
                ra["right"] <= rb["left"] + 0.01
                or rb["right"] <= ra["left"] + 0.01
                or ra["bottom"] <= rb["top"] + 0.01
                or rb["bottom"] <= ra["top"] + 0.01
            )
            assert separated, (
                f"controls {a} ({ra}) and {b} ({rb}) overlap; composer "
                "buttons must never sit on top of each other"
            )


def _assert_no_separator(geometry: dict) -> None:
    """Assert #input-footer draws no separator line above the buttons."""
    assert geometry["footerBorderTop"] == "0px", (
        "#input-footer must not draw a separator line, got border-top "
        f"width {geometry['footerBorderTop']}"
    )


def _start_live_server(
    tmp_path: Path,
    ready: threading.Event,
    done: threading.Event,
    state: dict[str, object],
) -> None:
    """Run the production RemoteAccessServer until *done* is set.

    Stores the bound ephemeral port in ``state['port']`` (or the
    startup exception in ``state['error']``) and sets *ready*.
    """
    from kiss.server.web_server import RemoteAccessServer
    from kiss.tests.local_ws import _generate_self_signed_cert

    certfile = tmp_path / "cert.pem"
    keyfile = tmp_path / "key.pem"
    _generate_self_signed_cert(certfile, keyfile)

    async def scenario() -> None:
        server = RemoteAccessServer(
            host="127.0.0.1",
            port=0,
            work_dir=str(tmp_path),
            certfile=str(certfile),
            keyfile=str(keyfile),
            url_file=tmp_path / "remote-url.json",
            local_endpoint_file=tmp_path / "sorcar-local.json",
        )
        started = False
        try:
            await server.start_async()
            started = True
            assert server._ws_server is not None
            state["port"] = next(
                iter(server._ws_server.sockets)
            ).getsockname()[1]
            ready.set()
            while not done.is_set():
                await asyncio.sleep(0.02)
        except BaseException as exc:  # pragma: no cover - defensive
            state["error"] = exc
            ready.set()
        finally:
            if started:
                await server.stop_async()

    asyncio.run(scenario())


@pytest.mark.timeout(180)
def test_remote_composer_buttons_spread_out(tmp_path: Path) -> None:
    """Served page + real Chromium in a mouse's window of a phone's
    width: the composer buttons are spread out with positive gaps (no
    overlapping targets), are a mouse's 28px, stay on a single row, the
    footer draws no separator line, and the new-chat button shows a
    chat bubble with a "+" inside it."""
    ready = threading.Event()
    done = threading.Event()
    state: dict[str, object] = {}
    thread = threading.Thread(
        target=_start_live_server,
        args=(tmp_path, ready, done, state),
        daemon=True,
    )
    thread.start()
    try:
        assert ready.wait(30), "RemoteAccessServer failed to start"
        startup_error = state.get("error")
        if isinstance(startup_error, BaseException):
            raise AssertionError(
                "RemoteAccessServer startup failed"
            ) from startup_error
        port = state["port"]

        with sync_playwright() as p:
            browser = p.chromium.launch(
                args=["--ignore-certificate-errors"]
            )
            try:
                page = browser.new_page(
                    ignore_https_errors=True,
                    viewport={"width": 420, "height": 900},
                )
                goto_retrying_network_change(
                    page,
                    f"https://127.0.0.1:{port}/",
                    wait_until="domcontentloaded",
                )
                page.wait_for_selector("#input-footer", state="attached")
                page.evaluate(_REVEAL_APP_JS)
                page.wait_for_function(_FOOTER_LAID_OUT_JS, timeout=30000)
                page.wait_for_timeout(300)
                geometry = page.evaluate(_GEOMETRY_JS, _ALL_IDS)
                new_chat_icon = page.evaluate(_NEW_CHAT_ICON_JS)
                on_top = page.evaluate(_FOLD_BUTTON_JS)
                page.click("#input-drawer-btn")
                page.wait_for_selector("#input-area.drawer-folded")
                folded = page.evaluate(_FOLD_BUTTON_JS)
                page.click("#input-drawer-btn")
                page.wait_for_selector("#input-area:not(.drawer-collapsed)")
                reopened = page.evaluate(_FOLD_BUTTON_JS)
                # Cramped production state: 320px phone while a task
                # runs (spinner active, send AND stop visible).
                page.set_viewport_size({"width": 320, "height": 800})
                page.evaluate(_ENTER_RUNNING_STATE_JS)
                page.wait_for_function(_FOOTER_LAID_OUT_JS, timeout=30000)
                page.wait_for_timeout(200)
                running = page.evaluate(_GEOMETRY_JS, _RUNNING_IDS)
                # Desktop split layout, still running: drag the task
                # info panel's handle far left, so the chat pane sits
                # at its minimum width between the two side panels.
                page.set_viewport_size({"width": 1600, "height": 900})
                page.wait_for_selector("body.remote-desktop #meta-resizer")
                handle = page.locator("#meta-resizer").bounding_box()
                assert handle is not None
                page.mouse.move(handle["x"] + 2, handle["y"] + 50)
                page.mouse.down()
                page.mouse.move(0, handle["y"] + 50, steps=10)
                page.mouse.up()
                page.wait_for_timeout(200)
                split = page.evaluate(
                    _GEOMETRY_JS, _RUNNING_IDS + ["input-footer", "meta-panel"]
                )
            finally:
                browser.close()
    finally:
        done.set()
        thread.join(timeout=30)
    assert not thread.is_alive(), "RemoteAccessServer failed to stop"
    thread_error = state.get("error")
    if isinstance(thread_error, BaseException):
        raise AssertionError(
            "RemoteAccessServer thread failed"
        ) from thread_error

    _assert_buttons_spread_out(geometry, min_gap=1.5)
    _assert_no_separator(geometry)
    _assert_new_chat_icon(new_chat_icon)
    boxes = geometry["boxes"]
    # The window has no touch: a mouse's buttons are 28px at any width.
    for bid in _LEFT_GROUP_IDS:
        assert boxes[bid]["width"] == 28, boxes
        assert boxes[bid]["height"] == 28, boxes

    # Expanded, the fold button straddles the composer's top edge at its
    # centre and ends above the first line of text.
    button, composer = on_top["button"], on_top["composer"]
    centre = (button["left"] + button["right"]) / 2
    assert centre == pytest.approx((composer["left"] + composer["right"]) / 2, abs=0.5)
    assert button["top"] < composer["top"] < button["bottom"], on_top
    assert button["bottom"] <= on_top["textTop"] + 0.5, on_top
    assert button["bottom"] <= on_top["menu"]["top"], on_top
    # Folded, it is the 28px button where the row starts; pressed again
    # it goes back to the top edge.
    assert folded["button"]["width"] == folded["button"]["height"] == 28, folded
    assert folded["button"]["left"] == pytest.approx(on_top["menu"]["left"], abs=0.5)
    assert reopened["button"] == on_top["button"], (reopened, on_top)

    _assert_no_overlap(running["boxes"])
    assert running["boxes"]["stop-btn"]["width"] == running["boxes"]["stop-btn"]["height"] == 28
    # The model button may truncate its label but must never collapse
    # below its 72px floor (which would clip the 16px model icon);
    # allow only sub-pixel rounding slack.
    assert running["boxes"]["model-btn"]["width"] >= 71.5, running["boxes"]

    # In a chat pane narrower than the model button's viewport-relative
    # cap allows for, the model name truncates: the spinner and Stop stay
    # inside the composer's button row, clear of the task info panel.
    split_boxes = split["boxes"]
    footer = split_boxes.pop("input-footer")
    meta = split_boxes.pop("meta-panel")
    assert footer["right"] - footer["left"] <= 400, split_boxes
    for bid in ("model-btn", "wait-spinner", "send-btn", "stop-btn"):
        assert split_boxes[bid]["right"] <= footer["right"] + 0.5, (bid, footer, split_boxes)
    assert split_boxes["stop-btn"]["right"] < meta["left"], (meta, split_boxes)
    assert split_boxes["model-btn"]["width"] >= 71.5, split_boxes
    _assert_no_overlap(split_boxes)


_IPAD_UA = (
    "Mozilla/5.0 (iPad; CPU OS 17_5 like Mac OS X) AppleWebKit/605.1.15 "
    "(KHTML, like Gecko) Version/17.5 Mobile/15E148 Safari/604.1"
)
# What makes a browser context each kind of window the composer is read in.
_WINDOWS: dict[str, dict[str, Any]] = {
    "mouse-narrow": {"viewport": {"width": 420, "height": 900}},
    "mouse-desktop": {"viewport": {"width": 1400, "height": 900}},
    "tablet": {"viewport": {"width": 1024, "height": 768}, "is_mobile": True,
               "has_touch": True, "user_agent": _IPAD_UA},
    "phone": {"viewport": {"width": 390, "height": 844}, "is_mobile": True,
              "has_touch": True, "user_agent": _IPHONE_UA},
}

# The composer as it stands once the page's transitions have run (the
# fold button's fill has one): the buttons of its row that show, each by
# how far it is from the box's left, right and bottom edge; where the
# text starts from the box's corner; the box and its corner; the height
# of the composer's area and whether the strip under it shows; what of
# the area shows; the fold button (its place, its look, and whether a
# press at its centre lands on it); the primary colour, which Stop
# wears shown or not; where the transcript ends; the window.
_COMPOSER_JS = """
async () => {
  await Promise.allSettled(document.getAnimations()
    .filter(animation => animation instanceof CSSTransition)
    .map(animation => animation.finished));
  const el = id => document.getElementById(id);
  const rect = node => node.getBoundingClientRect();
  const look = node => getComputedStyle(node);
  const shown = node => node.checkVisibility({checkVisibilityCSS: true, checkOpacity: true})
    && rect(node).width > 0 && rect(node).height > 0;
  const box = rect(el('input-container')), input = el('task-input');
  const fold = el('input-drawer-btn'), at = rect(fold), output = el('output');
  return {
    row: [...document.querySelectorAll('#footer-tools button, #send-btn, #stop-btn')]
      .filter(node => shown(node) && look(node).position !== 'absolute')
      .map(node => ({id: node.id, left: rect(node).left - box.left,
                     right: box.right - rect(node).right,
                     under: box.bottom - rect(node).bottom,
                     size: [rect(node).width, rect(node).height]})),
    text: shown(input) && [
      rect(input).left + input.clientLeft + parseFloat(look(input).paddingLeft) - box.left,
      rect(input).top + input.clientTop + parseFloat(look(input).paddingTop) - box.top],
    box: [box.left, box.top, box.width, box.height],
    radius: look(el('input-container')).borderTopLeftRadius,
    areaHeight: rect(el('input-area')).height,
    strip: shown(el('bottom-strip')),
    shown: [...el('input-area').querySelectorAll('[id]')].filter(shown).map(node => node.id),
    fold: {left: at.left, top: at.top, size: [at.width, at.height],
           position: look(fold).position, layer: look(fold).zIndex,
           fill: look(fold).backgroundColor, shadow: look(fold).boxShadow,
           pressed: fold.contains(
             document.elementFromPoint(at.left + at.width / 2, at.top + at.height / 2))},
    primary: look(el('stop-btn')).backgroundColor,
    output: {bottom: rect(output).bottom, padding: look(output).paddingBottom},
    window: [innerWidth, innerHeight],
  };
}
"""

# The task's answer comes, more paragraphs than the window holds, and
# the transcript is scrolled to its end: whether it scrolls at all, and
# where the lowest thing in it ends.
_ANSWER_AND_SCROLL_TO_END_JS = """
async () => {
  const tabId = window._testApi.getActiveTabId();
  const lines = Array.from({length: 60}, (_, i) => 'Line ' + i);
  window.dispatchEvent(new MessageEvent('message', {
    data: {type: 'result', success: true, tabId, text: lines.join('\\n\\n')}}));
  await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
  const output = document.getElementById('output');
  output.scrollTop = output.scrollHeight;
  const laid = [...output.querySelectorAll('*')].filter(node => node.getClientRects().length);
  return {
    scrolls: output.scrollHeight > output.clientHeight,
    lowest: Math.max(...laid.map(node => node.getBoundingClientRect().bottom)),
  };
}
"""


def _open_window(
    browser: Browser, harness: ExplorerHarness, kind: str  # noqa: F811
) -> tuple[BrowserContext, Page]:
    """The page of a daemon that answers, in that *kind* of window
    (``_WINDOWS``), its composer on show; returns ``(context, page)``."""
    context = browser.new_context(ignore_https_errors=True, **_WINDOWS[kind])
    mark_version_seen(context)
    page = context.new_page()
    goto_retrying_network_change(page, harness.base_url + "/")
    page.wait_for_selector("#task-input", state="visible", timeout=30000)
    return context, page


def _touch_the_transcript(page: Page) -> None:
    """Touch the transcript's empty lower left corner: a touch screen
    keeps its hover on the button a finger pressed until the next touch."""
    bottom = page.evaluate("document.getElementById('output').getBoundingClientRect().bottom")
    page.touchscreen.tap(8, bottom - 8)


def _near(value: object) -> object:
    """*value*, to compare a measure of the page with: equal within a hundredth of a pixel."""
    return pytest.approx(value, abs=0.01)


@pytest.mark.parametrize(
    ("window", "size"), [("mouse-narrow", 28), ("mouse-desktop", 28), ("phone", 36)]
)
def test_composer_measures_for_a_mouse_and_for_a_finger(
    browser: Browser, harness: ExplorerHarness, window: str, size: int  # noqa: F811
) -> None:
    """The open composer has the measures of the box people write to
    each other in: text 13px from the box's left and 9px under its top,
    a 10px corner, and round buttons, a mouse's 28px at any window width
    and a finger's 36px, 2px apart, 7px from the box's sides and 5px
    above its bottom edge."""
    context, page = _open_window(browser, harness, window)
    try:
        seen = page.evaluate(_COMPOSER_JS)
    finally:
        context.close()
    row = seen["row"]
    assert seen["text"] == _near([13, 9]) and seen["radius"] == "10px", seen
    # Empty, the box is a 40px row of text over the buttons with 4px
    # above and below them, inside its 1px line.
    assert seen["box"][3] == _near(40 + size + 10), seen
    assert [button["size"] for button in row] == [[size, size]] * len(row), seen
    assert [button["under"] for button in row] == _near([5] * len(row)), seen
    # The left group starts 7px from the box's left, a button and 2px
    # from one to the next; Send ends 7px from the box's right.
    tools = [button["left"] for button in row[:-1]]
    assert len(tools) > 1, seen
    assert tools == _near([7 + (size + 2) * place for place in range(len(tools))]), seen
    assert row[-1]["id"] == "send-btn" and row[-1]["right"] == _near(7), seen


@pytest.mark.parametrize(
    ("by", "classes", "added"),
    [("user", "drawer-collapsed drawer-folded", []), ("task", "drawer-collapsed", ["stop-btn"])],
    ids=["user", "task"],
)
def test_a_phone_folds_the_composer_into_one_floating_button(
    browser: Browser, harness: ExplorerHarness,  # noqa: F811
    by: str, classes: str, added: list[str],
) -> None:
    """On a phone the composer folded by the user, or by the phone
    itself while a task runs, takes no room and the strip under it goes
    too: the transcript reaches the bottom of the screen and one round
    button floats over its lower right corner, clear of its last line
    once that is scrolled to.  A file shown in the chat's place has
    nothing over it of the composer the user folded (the phone's own
    fold is the chat's: the file has the button row, with Stop), and
    the button is back with the chat.  A tap on the button brings the
    composer back as it was, with Stop after Send while the task runs."""
    context, page = _open_window(browser, harness, "phone")
    try:
        before = page.evaluate(_COMPOSER_JS)
        if by == "user":
            page.tap("#input-drawer-btn")
        else:
            page.evaluate(_TASK_JS, [page.evaluate("window._testApi.getActiveTabId()"), True])
        # Folded, the composer's area has no height: it is in the page, not on show.
        page.wait_for_selector("#input-area.drawer-collapsed", state="attached")
        assert page.get_attribute("#input-area", "class") == classes
        _touch_the_transcript(page)
        folded = page.evaluate(_COMPOSER_JS)
        said = page.evaluate(_ANSWER_AND_SCROLL_TO_END_JS)
        _show_file(page)
        over_file = page.evaluate(_COMPOSER_JS)
        _swipe_right(_touch_session(page), rest=True)  # a tap follows the swipe
        _wait_screen(page, "chat")
        back = page.evaluate(_COMPOSER_JS)
        page.tap("#input-drawer-btn")
        page.wait_for_selector("#input-area:not(.drawer-collapsed)")
        _touch_the_transcript(page)
        after = page.evaluate(_COMPOSER_JS)
    finally:
        context.close()
    width, height = folded["window"]
    button = folded["fold"]
    assert folded["areaHeight"] == 0 and folded["strip"] is False, folded
    assert folded["shown"] == ["input-drawer-btn"] and folded["row"] == [], folded
    # 16px from the right edge and 8px above the bottom: at 338, 800 here.
    assert button["size"] == [36, 36], folded
    assert [button["left"], button["top"]] == _near([width - 16 - 36, height - 8 - 36]), folded
    assert (button["position"], button["layer"]) == ("absolute", "5"), folded
    assert button["fill"] == folded["primary"] and button["shadow"] != "none", folded
    assert button["pressed"] is True, folded
    assert folded["output"] == {"bottom": height, "padding": "52px"}, folded
    assert said["scrolls"] is True and said["lowest"] <= button["top"], (said, folded)
    # The file has its lower right corner to itself; the chat has the button again.
    if by == "user":
        assert over_file["shown"] == [] and over_file["areaHeight"] == 0, over_file
    else:
        assert "stop-btn" in over_file["shown"], over_file
    assert back["shown"] == ["input-drawer-btn"] and back["fold"] == button, (back, folded)

    frame = ("text", "box", "radius", "areaHeight", "strip", "fold", "output")
    assert [after[key] for key in frame] == [before[key] for key in frame], (after, before)
    assert after["row"][: len(before["row"]) - 1] == before["row"][:-1], (after, before)
    assert [b["id"] for b in after["row"]] == [b["id"] for b in before["row"]] + added, after
    assert [b["size"] for b in after["row"]] == [[36, 36]] * len(after["row"]), after
    # Send, and Stop after it, end the row 2px apart and 7px from the box's right.
    ends = [button["right"] for button in after["row"][len(before["row"]) - 1:]]
    assert ends == _near([7 + 38 * place for place in reversed(range(len(ends)))]), after


@pytest.mark.parametrize("window", ["mouse-narrow", "mouse-desktop", "tablet"])
def test_a_folded_composer_keeps_its_strip_off_the_phone(
    browser: Browser, harness: ExplorerHarness, window: str  # noqa: F811
) -> None:
    """In a mouse's window of any width and on a tablet the folded
    composer is a box with one button, the fold button where the row
    starts and of the row's size, over the strip at the bottom of the
    window; the transcript keeps its padding, and a press on the
    button brings the composer back as it was."""
    context, page = _open_window(browser, harness, window)
    try:
        before = page.evaluate(_COMPOSER_JS)
        page.click("#input-drawer-btn")
        page.wait_for_selector("#input-area.drawer-folded")
        folded = page.evaluate(_COMPOSER_JS)
        page.click("#input-drawer-btn")
        page.wait_for_selector("#input-area:not(.drawer-collapsed)")
        after = page.evaluate(_COMPOSER_JS)
    finally:
        context.close()
    (button,) = folded["row"]
    assert (button["id"], button["size"]) == ("input-drawer-btn", before["row"][0]["size"]), folded
    assert [button["left"], button["under"]] == _near([7, 5]), folded
    assert folded["fold"]["fill"] == folded["primary"] and folded["fold"]["shadow"] == "none"
    assert folded["strip"] is True and folded["text"] is False, folded
    assert folded["box"][3] > button["size"][1] and folded["radius"] == "10px", folded
    assert folded["output"]["padding"] == before["output"]["padding"] != "52px", folded
    assert after == before, (after, before)
