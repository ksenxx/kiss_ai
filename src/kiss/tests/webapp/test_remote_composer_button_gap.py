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
* the tool buttons are 28px for a mouse at any window width, beside
  a 34px Send, and every button keeps its full 36px touch target for
  a finger; they stand 2px apart and 9px from the box's sides, their
  middles on one line with Send, which ends 7px above the box's
  bottom edge, under text that starts 15px from the box's left and
  11px under its top, in a capsule with a 20px corner,
* Stop has its room left of Send whether a task runs or not, so Send
  stays where it is when a task starts or ends,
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
* on a phone the model button has the room the row has left and no
  more: a name too long for it is cut from its start, and a tap on a
  letter of it opens the list of models and nothing else,
* ``#input-footer`` no longer draws a separator line (zero border-top),
* the new-chat button draws a chat bubble with a "+" inside it, at
  the bubble's top right,
* the fold button sits centred on the top edge of the composer box,
  above the text, while the text box shows,
* pressed in a mouse's window of any width or on a tablet, it is the
  button where the row starts, in a box of its own under the chat,
* on a phone a chat opens folded unless the user starts a new chat.
  The bubble floats above the transcript's lower right corner, its
  last line scrolls clear of the button, and a tap brings back the
  composer. A file in the chat's place hides the whole composer,
  including the bubble.

The tests drive the production ``RemoteAccessServer`` + a real
headless Chromium against the page it actually serves; the measures
and the folds are read on the page of a daemon that answers
(``harness``).  With the old CSS the overlap assertions fail with
negative gaps.
"""

from __future__ import annotations

import json
from operator import itemgetter
from pathlib import Path
from typing import Any

import pytest
from playwright.sync_api import Browser, BrowserContext, Page, sync_playwright

from kiss.tests.conftest import goto_retrying_network_change, mark_version_seen
from kiss.tests.server.conftest import kiss_home  # noqa: F401
from kiss.tests.server.test_explorer_scm_commands import (
    ExplorerHarness,
    harness,  # noqa: F401  (module fixture used by param name)
)
from kiss.tests.webapp.test_codex_task_panel_style import live_remote_server
from kiss.tests.webapp.test_content_tab_editing import _dismiss_toasts
from kiss.tests.webapp.test_iphone_display_corners import (
    _COMPOSER_AT_REST_JS,
    _STRIP_JS,
    _TASK_JS,
    _show_file,
)
from kiss.tests.webapp.test_mobile_swipe_screens import (
    _swipe_left,
    _swipe_right,
    _touch_session,
    _wait_screen,
)
from kiss.tests.webapp.test_phone_drawer_buttons import (
    _open_phone_page as _open_settled_phone_page,
)
from kiss.tests.webapp.test_phone_machine_dropdown import _IPHONE_UA, _open_phone_page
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


@pytest.mark.timeout(180)
def test_remote_composer_buttons_spread_out(tmp_path: Path) -> None:
    """Served page + real Chromium in a mouse's window of a phone's
    width: the composer buttons are spread out with positive gaps (no
    overlapping targets), are a mouse's 28px, stay on a single row, the
    footer draws no separator line, and the new-chat button shows a
    chat bubble with a "+" inside it."""
    with live_remote_server(tmp_path) as port:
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
                page.wait_for_function(_COMPOSER_AT_REST_JS)
                folded = page.evaluate(_FOLD_BUTTON_JS)
                page.click("#input-drawer-btn")
                page.wait_for_selector("#input-area:not(.drawer-collapsed)")
                page.wait_for_function(_COMPOSER_AT_REST_JS)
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
    # Folded, it is Send's twin (34px) where the row starts; pressed
    # again it goes back to the top edge.
    assert folded["button"]["width"] == folded["button"]["height"] == 34, folded
    assert folded["button"]["left"] == pytest.approx(on_top["menu"]["left"], abs=0.5)
    assert reopened["button"] == on_top["button"], (reopened, on_top)

    _assert_no_overlap(running["boxes"])
    assert running["boxes"]["stop-btn"]["width"] == running["boxes"]["stop-btn"]["height"] == 34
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
    "sideways": {"viewport": {"width": 844, "height": 390}, "is_mobile": True,
                 "has_touch": True, "user_agent": _IPHONE_UA},
}

# The composer as it stands once the page's transitions have run (the
# fold button's fill has one): the buttons of its row that show, each by
# how far it is from the box's left, right and bottom edge; where the
# text starts from the box's corner; the box and its corner; the height
# of the composer's area and whether the strip over the chat shows; what of
# the area shows; the fold button (its place, its look, and whether a
# press at its centre lands on it); the primary colour (the palette's
# --send-bg, read off an element made to wear it) and Send's shadow;
# where the transcript ends; the window.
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
  const swatch = document.body.appendChild(document.createElement('i'));
  swatch.style.background = 'var(--send-bg)';
  const primary = look(swatch).backgroundColor;
  swatch.remove();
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
    strip: shown(el('top-strip')),
    shown: [...el('input-area').querySelectorAll('[id]')].filter(shown).map(node => node.id),
    fold: {left: at.left, top: at.top, size: [at.width, at.height],
           position: look(fold).position, layer: look(fold).zIndex,
           fill: look(fold).backgroundColor, shadow: look(fold).boxShadow,
           pressed: fold.contains(
             document.elementFromPoint(at.left + at.width / 2, at.top + at.height / 2))},
    primary, sendShadow: look(el('send-btn')).boxShadow,
    output: {bottom: rect(output).bottom, padding: look(output).paddingBottom},
    window: [innerWidth, innerHeight],
    // How far the page itself can be scrolled under a finger.
    slack: el('app').scrollHeight - el('app').clientHeight,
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


# The page is served before it knows the model, and the button that
# names it is drawn once the daemon has named the model of the chat on
# screen (main.js revealModelBtn marks the body): it has faded in.
_MODEL_BUTTON_SEEN_JS = """() => document.body.classList.contains('model-known')
  && !document.getElementById('model-btn').getAnimations().length"""


def _open_window(
    browser: Browser, harness: ExplorerHarness, kind: str  # noqa: F811
) -> tuple[BrowserContext, Page]:
    """The page of a daemon that answers, in that *kind* of window
    (``_WINDOWS``), its composer on show and whole, the model button
    drawn: a test compares what it sees later with what it sees first.
    Returns ``(context, page)``.  The context is closed here when the
    page fails to come up, so a failed load leaves no live page on the
    shared browser."""
    context = browser.new_context(ignore_https_errors=True, **_WINDOWS[kind])
    try:
        mark_version_seen(context)
        page = context.new_page()
        goto_retrying_network_change(page, harness.base_url + "/")
        if _WINDOWS[kind].get("has_touch"):
            page.wait_for_selector("body.remote-mobile #input-drawer-btn")
            assert not page.locator("#task-input").is_visible()
            page.tap("#input-drawer-btn")
            # The composer takes its room in steps (main.js moveRow), and
            # the transcript's corner is where it stays only once it has:
            # touched before, the touch fell 68 to 134px lower, on the
            # switcher, the composer's edge or, in 3 loads of 48, New chat,
            # which gives the text field the focus that fades the switcher.
            page.wait_for_selector("#input-area:not(.drawer-collapsed)")
            page.wait_for_function(_COMPOSER_AT_REST_JS)
            _touch_the_transcript(page)
        page.wait_for_selector("#task-input", state="visible", timeout=30000)
        page.wait_for_function(_MODEL_BUTTON_SEEN_JS, timeout=30000)
    except BaseException:
        context.close()
        raise
    return context, page


def test_phone_opens_recommendation_for_editing(
    browser: Browser, harness: ExplorerHarness, kiss_home: Path,  # noqa: F811
) -> None:
    """A recommendation starts a new chat with the proposed text ready to edit."""
    prompt = "Summarize the last commit"
    (kiss_home / "recommendations.json").write_text(
        json.dumps({"generatedAt": 5.0, "tasks": [prompt]}), encoding="utf-8",
    )
    context, page, _ = _open_settled_phone_page(browser, harness, _IPHONE_UA)
    try:
        _dismiss_toasts(page)
        _swipe_left(_touch_session(page), rest=True)
        _wait_screen(page, "info")
        page.tap(".recommendation-row", timeout=10000)
        _wait_screen(page, "chat")
        assert page.locator("#task-input:focus").input_value() == prompt
    finally:
        context.close()


def test_phone_bubble_and_new_chat(browser: Browser, harness: ExplorerHarness) -> None:  # noqa: F811
    """A manual expansion is local to the chat. Only New chat opens and focuses it."""
    context, page = _open_window(browser, harness, "phone")
    try:
        page.reload()
        page.wait_for_selector("body.remote-mobile #input-drawer-btn")
        assert page.get_attribute("#input-drawer-btn", "aria-expanded") == "false"
        assert page.locator("#input-drawer-btn .chat-bubble").is_visible()
        _dismiss_toasts(page)
        _swipe_right(_touch_session(page), rest=True)
        _wait_screen(page, "chats")
        page.tap("#new-chat-row")
        _wait_screen(page, "chat")
        assert page.locator("#task-input:focus").is_visible()
        assert not page.locator("#input-drawer-btn .chat-bubble").is_visible()
        page.fill("#task-input", "Keep this draft")
        _show_file(page)
        assert page.evaluate(_COMPOSER_JS)["shown"] == []
        assert page.locator("#phone-nav").is_visible()
        _swipe_left(_touch_session(page), rest=True)
        _wait_screen(page, "info")
        page.keyboard.press("Escape")
        _wait_screen(page, "file")
        assert page.locator("#tab-list .chat-tab.active:focus").is_visible()
        _swipe_right(_touch_session(page), rest=True)
        _wait_screen(page, "chat")
        assert page.evaluate(_COMPOSER_JS)["shown"] == ["input-drawer-btn"]
        assert page.locator("#phone-nav").is_visible()  # the file editor is now hidden
        page.tap("#input-drawer-btn")
        assert page.input_value("#task-input") == "Keep this draft"
    finally:
        context.close()


def _touch_the_transcript(page: Page) -> None:
    """Touch the transcript's empty lower left corner: a touch screen
    keeps its hover on the button a finger pressed until the next touch."""
    bottom = page.evaluate("document.getElementById('output').getBoundingClientRect().bottom")
    page.touchscreen.tap(8, bottom - 8)


def _near(value: object) -> object:
    """*value*, to compare a measure of the page with: equal within a hundredth of a pixel."""
    return pytest.approx(value, abs=0.01)


@pytest.mark.parametrize(
    ("window", "size", "send", "gap"),
    [("mouse-narrow", 28, 34, 2), ("mouse-desktop", 28, 34, 2), ("phone", 36, 36, 8)],
)
def test_composer_measures_for_a_mouse_and_for_a_finger(
    browser: Browser, harness: ExplorerHarness,  # noqa: F811
    window: str, size: int, send: int, gap: int,
) -> None:
    """The open composer is a capsule: text 15px from the box's left
    and 11px under its top, a 20px corner, and round buttons, a mouse's
    28px tools at any window width, 2px apart, beside a 34px Send, and
    a finger's 36px, 8px apart (each is pressed over 44px), 9px from
    the box's sides, their middles on one line with Send, which ends
    7px above the box's bottom edge."""
    context, page = _open_window(browser, harness, window)
    try:
        seen = page.evaluate(_COMPOSER_JS)
        if window == "mouse-narrow":
            # A mouse window focuses the composer on startup, without a phone keyboard.
            page.focus("#task-input")
            assert page.locator("#phone-nav").is_visible()
    finally:
        context.close()
    row = seen["row"]
    assert seen["text"] == _near([15, 11]) and seen["radius"] == "20px", seen
    # Empty, the box is a 34px row of text, 8px under the box's top,
    # over Send with 4px above it and 6px below, inside its 1px line.
    assert seen["box"][3] == _near(1 + 8 + 34 + 4 + send + 6 + 1), seen
    assert [button["size"] for button in row[:-1]] == [[size, size]] * (len(row) - 1), seen
    assert row[-1]["id"] == "send-btn" and row[-1]["size"] == [send, send], seen
    # Send ends 7px above the box's bottom and 9px from its right; the
    # tools' middles are level with Send's.
    assert [row[-1]["under"], row[-1]["right"]] == _near([7, 9]), seen
    assert [button["under"] for button in row[:-1]] == _near(
        [7 + (send - size) / 2] * (len(row) - 1)
    ), seen
    # The left group starts 9px from the box's left, a button and the
    # gap from one to the next.
    tools = [button["left"] for button in row[:-1]]
    assert len(tools) > 1, seen
    assert tools == _near([9 + (size + gap) * place for place in range(len(tools))]), seen


# The controls of a phone's chat card that stand at an edge of the
# screen, once the page's fades and transitions have run out: the screen
# switcher's buttons, the composer's text field and buttons, the strip's
# buttons and the names they show, each by its part and its box (left,
# top, right, bottom).
_EDGE_CONTROLS_JS = """
async () => {
  await Promise.allSettled(document.getAnimations()
    .filter(animation => Number.isFinite(animation.effect.getComputedTiming().endTime))
    .map(animation => animation.finished));
  const parts = {nav: '#phone-nav button', composer: '#input-area :is(textarea, button)',
                 strip: '#top-strip button', names: '#top-strip .strip-select-label'};
  return Object.entries(parts).flatMap(([part, controls]) =>
    [...document.querySelectorAll(controls)]
      .filter(node => node.checkVisibility({checkVisibilityCSS: true, checkOpacity: true}))
      .map(node => ({part, id: node.id, box: ['left', 'top', 'right', 'bottom']
        .map(edge => node.getBoundingClientRect()[edge])})));
}
"""

# Sets the screen's safe-area insets (top, right, bottom, left, in px)
# through main.css's --safe-* properties; none: the browser's again.
_SET_SAFE_AREA_JS = """
insets => ['top', 'right', 'bottom', 'left'].forEach((side, at) =>
  document.documentElement.style.setProperty('--safe-' + side, insets ? insets[at] + 'px' : ''))
"""


def test_phone_keyboard_replaces_the_switcher(
    browser: Browser, harness: ExplorerHarness,  # noqa: F811
) -> None:
    """The composer reaches a keyboard that shrinks only the visual viewport.
    Tapping More opens the menu and brings the bar back. Focusing the
    Chats search box also gives the bar's row to the active card."""
    context, page = _open_window(browser, harness, "phone")
    try:
        _dismiss_toasts(page)
        page.wait_for_function(_COMPOSER_AT_REST_JS)
        # Chromium headless has no OS keyboard. Fix the layout by its height
        # instead of its width, then shrink the real display at scale one.
        page.locator('meta[name="viewport"]').evaluate(
            "meta => { meta.content = 'height=844,initial-scale=1,maximum-scale=1'; }"
        )
        send = page.locator("#send-btn").bounding_box()
        page.tap("#task-input")
        nav = page.locator("#phone-nav")
        nav.wait_for(state="hidden", timeout=1000)  # The switcher fades out in place.
        assert send and page.locator("#send-btn").bounding_box() == send
        page.set_viewport_size({"width": 390, "height": 506})
        page.wait_for_function(
            "document.body.style.getPropertyValue('--phone-keyboard') === '338px'", timeout=5000,
        )
        assert page.evaluate(
            "[innerHeight, visualViewport.height, visualViewport.offsetTop, visualViewport.scale]"
        ) == [844, 506, 0, 1]
        assert page.locator("#task-input:focus").is_visible()
        strip = page.evaluate(_STRIP_JS)
        assert nav.is_hidden()
        # The composer ends on the keyboard; the strip keeps the screen's top.
        assert strip["composerEnd"] == 338 and strip["edges"] == [0, 0, 0], strip
        # Hide and reopen the keyboard with focus still on the same
        # text. The second resize has no focus or input event to go by.
        page.set_viewport_size({"width": 390, "height": 844})
        nav.wait_for(state="visible", timeout=2000)
        assert page.locator("#task-input:focus").is_visible()
        assert page.locator("#send-btn").bounding_box() == send
        page.set_viewport_size({"width": 390, "height": 506})
        nav.wait_for(state="hidden", timeout=2000)
        assert page.evaluate(_STRIP_JS) == strip
        page.tap("#more-btn")
        assert page.get_attribute("#more-btn", "aria-expanded") == "true"
        assert nav.is_visible()
        page.set_viewport_size({"width": 390, "height": 844})
        page.wait_for_function(
            "document.body.style.getPropertyValue('--phone-keyboard') === '0px'", timeout=5000,
        )
        assert nav.bounding_box() == {"x": 0, "y": 800, "width": 390, "height": 44}
        page.tap("#phone-nav [data-screen=chats]")
        _wait_screen(page, "chats")
        assert nav.is_visible()
        page.tap("#history-search")
        nav.wait_for(state="hidden", timeout=1000)
        assert page.locator("#history-search:focus").is_visible() and nav.is_hidden()
        assert page.locator("#sidebar").evaluate("el => el.getBoundingClientRect().bottom") == 844
    finally:
        context.close()


def test_turning_a_phone_keeps_the_keyboard_in_the_switchers_place(
    browser: Browser, harness: ExplorerHarness,  # noqa: F811
) -> None:
    """Turn with the keyboard up into a new orientation, then a known one.
    Typing leaves Send in place. Back restores the bar without blur."""
    context, page = _open_window(browser, harness, "sideways")
    try:
        _dismiss_toasts(page)
        page.wait_for_function(_COMPOSER_AT_REST_JS)
        page.tap("#task-input")
        nav = page.locator("#phone-nav")
        nav.wait_for(state="hidden", timeout=2000)
        # Start on the wide side so the page has never seen the full
        # height of the upright phone. 190px is too short even for the
        # strip and the composer; measure the composer's end after the turn.
        page.set_viewport_size({"width": 844, "height": 190})
        keyboard = page.locator("body.phone-editing.phone-keyboard")
        keyboard.wait_for(state="attached", timeout=2000)
        page.set_viewport_size({"width": 390, "height": 506})
        page.evaluate("() => new Promise(requestAnimationFrame)")
        assert page.locator("#task-input:focus").is_visible() and nav.is_hidden()
        assert page.evaluate(_STRIP_JS)["composerEnd"] == 0
        send = page.locator("#send-btn").bounding_box()
        page.keyboard.type("a")
        assert send and page.locator("#send-btn").bounding_box() == send
        assert page.evaluate(_STRIP_JS)["composerEnd"] == 0
        # A taller keyboard before we know the upright height.
        page.set_viewport_size({"width": 390, "height": 470})
        page.evaluate("() => new Promise(requestAnimationFrame)")
        assert keyboard.count() == 1 and nav.is_hidden()
        page.set_viewport_size({"width": 390, "height": 844})
        nav.wait_for(state="visible", timeout=2000)
        assert page.locator("#task-input:focus").is_visible()
        assert page.evaluate(_STRIP_JS)["composerEnd"] == 44
        # A turn back to a known width: changing the keyboard height
        # cannot dismiss it. Only the return to full height does.
        page.set_viewport_size({"width": 390, "height": 506})
        nav.wait_for(state="hidden", timeout=2000)
        for height in (190, 260):
            page.set_viewport_size({"width": 844, "height": height})
            page.evaluate("() => new Promise(requestAnimationFrame)")
            assert keyboard.count() == 1 and nav.is_hidden()
        page.set_viewport_size({"width": 844, "height": 390})
        nav.wait_for(state="visible", timeout=2000)
        assert page.locator("#task-input:focus").is_visible()
    finally:
        context.close()


def test_phone_clear_keeps_the_keyboard_layout(
    browser: Browser, harness: ExplorerHarness,  # noqa: F811
) -> None:
    """Clear takes focus on press and returns it to the composer on
    click. With the keyboard still up, no empty row opens underneath."""
    context, page = _open_window(browser, harness, "phone")
    try:
        _dismiss_toasts(page)
        page.wait_for_function(_COMPOSER_AT_REST_JS)
        page.tap("#task-input")
        page.set_viewport_size({"width": 390, "height": 506})
        page.keyboard.type("clear me")
        page.locator("#phone-nav").wait_for(state="hidden", timeout=2000)
        strip = page.evaluate(_STRIP_JS)
        assert strip["composerEnd"] == 0 and strip["edges"] == [0, 0, 0], strip
        page.tap("#input-clear-btn")
        assert page.locator("#task-input:focus").input_value(timeout=2000) == ""
        assert page.evaluate(_STRIP_JS) == strip
        # A press on the restored switcher must not hide it again on
        # mousedown, even though the text field still has focus.
        page.set_viewport_size({"width": 390, "height": 844})
        page.tap("#phone-nav [data-screen=chats]", timeout=3000)
        _wait_screen(page, "chats")
    finally:
        context.close()


def test_a_phone_keeps_its_controls_out_of_the_safe_area_bands(
    browser: Browser, harness: ExplorerHarness  # noqa: F811
) -> None:
    """Held upright on a screen that keeps 59px at its top and the home
    indicator's 34px at its bottom, every control of a phone's chat card
    stands between the two. The strip begins where the top band ends,
    and the composer sits above the switcher, which ends where the home
    indicator starts. Sideways the strip and switcher also keep clear
    of the 47px bands at the sides."""
    context, page = _open_window(browser, harness, "phone")
    try:
        # The strip names the machine and the folder once the daemon has told of them.
        page.wait_for_function(
            "() => document.getElementById('chat-machine').options.length > 0"
            " && document.getElementById('chat-workdir').value !== ''", timeout=30000)
        before = page.evaluate(_EDGE_CONTROLS_JS)
        # Chromium headless has no OS keyboard. Shrink the viewport while
        # typing, as browsers that resize the layout with the keyboard do.
        page.tap("#task-input")
        page.set_viewport_size({"width": 390, "height": 506})
        typing = page.evaluate(_EDGE_CONTROLS_JS)
        page.set_viewport_size({"width": 390, "height": 844})
        page.evaluate(_SET_SAFE_AREA_JS, [59, 0, 34, 0])
        # Android Back dismisses the keyboard without moving focus. The
        # composer clears the whole bar again, even before a tap elsewhere.
        nav = page.locator("#phone-nav")
        nav.wait_for(state="visible", timeout=2000)
        upright = page.evaluate(_EDGE_CONTROLS_JS)
        assert page.locator("#task-input:focus").is_visible()
        assert page.evaluate(_STRIP_JS)["composerEnd"] == 34 + 44
        # A key in the still-focused field fades the bar in place. Only
        # the on-screen keyboard takes its row, as on the first focus.
        page.keyboard.type("a")
        nav.wait_for(state="hidden", timeout=2000)
        page.keyboard.press("Backspace")
        assert page.evaluate(_STRIP_JS)["composerEnd"] == 34 + 44
        page.set_viewport_size({"width": 390, "height": 506})
        page.wait_for_function("() => (" + _STRIP_JS + ")().composerEnd === 34", timeout=2000)
        page.set_viewport_size({"width": 390, "height": 844})
        nav.wait_for(state="visible", timeout=2000)
        _touch_the_transcript(page)
        page.evaluate(_SET_SAFE_AREA_JS, None)
        after = page.evaluate(_EDGE_CONTROLS_JS)
        page.set_viewport_size({"width": 844, "height": 390})
        page.evaluate(_SET_SAFE_AREA_JS, [0, 47, 21, 47])
        sideways = page.evaluate(_EDGE_CONTROLS_JS)
        # Let Chromium zoom despite the phone's maximum-scale setting. A
        # smaller *visual* viewport while zoomed must not lift the bar.
        cdp = context.new_cdp_session(page)
        cdp.send("Emulation.setDeviceMetricsOverride", {
            "width": 844, "height": 390, "mobile": False, "deviceScaleFactor": 1,
        })
        cdp.send("Emulation.setPageScaleFactor", {"pageScaleFactor": 2})
        page.wait_for_function("visualViewport.scale === 2", timeout=5000)
        zoomed = page.evaluate(_EDGE_CONTROLS_JS)
    finally:
        context.close()
    assert {"new-chat-btn", "send-btn", "task-input"} <= {control["id"] for control in before}
    for seen, top, bottom, bar in (
        (before, 0, 844, 44), (typing, 0, 506, 0), (upright, 59, 844 - 34, 44),
        (sideways, 0, 390 - 21, 44), (zoomed, 0, 390 - 21, 44),
    ):
        parts = {"composer", "strip", "names"}
        if bar:
            parts.add("nav")
        assert {control["part"] for control in seen} == parts, seen
        nav_top = bottom - bar
        for control in seen:
            _, start, _, end = control["box"]
            assert start >= top, control
            if control["part"] == "nav":
                assert (start, end) == (nav_top, bottom), control
            elif control["part"] == "strip":
                assert (start, end) == (top, top + 44), control
            else:
                assert end <= nav_top, control
    assert after == before, (after, before)
    assert [control for control in sideways if control["part"] != "composer"
            and (control["box"][0] < 47 or control["box"][2] > 844 - 47)] == [], sideways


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
    itself while a task runs, takes no room: the transcript reaches
    the screen switcher and one round button floats over its lower
    right corner, clear of its last line once that is scrolled to.
    The strip along the top of the screen stays through it all.  A
    file shown in the chat's place has no composer or controls over
    it, even with a task running, and the button is back with the
    chat.  A tap on the button brings the composer back as it was,
    with Stop in its room left of Send while the task runs: Send has
    not moved."""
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
        page.wait_for_function(_COMPOSER_AT_REST_JS)
        _touch_the_transcript(page)
        folded = page.evaluate(_COMPOSER_JS)
        said = page.evaluate(_ANSWER_AND_SCROLL_TO_END_JS)
        _show_file(page)
        page.wait_for_function(_COMPOSER_AT_REST_JS)
        over_file = page.evaluate(_COMPOSER_JS)
        _swipe_right(_touch_session(page), rest=True)  # a tap follows the swipe
        _wait_screen(page, "chat")
        page.wait_for_function(_COMPOSER_AT_REST_JS)
        back = page.evaluate(_COMPOSER_JS)
        page.tap("#input-drawer-btn")
        page.wait_for_selector("#input-area:not(.drawer-collapsed)")
        page.wait_for_function(_COMPOSER_AT_REST_JS)
        _touch_the_transcript(page)
        after = page.evaluate(_COMPOSER_JS)
    finally:
        context.close()
    width, height = folded["window"]
    button = folded["fold"]
    assert folded["areaHeight"] == 0, folded
    assert [seen["strip"] for seen in (before, folded, over_file, back, after)] == [True] * 5
    # Nothing of the folded composer reaches under the window (the ring of its box is not
    # drawn, and is no box under the area either): the page has nowhere to scroll.
    assert [seen["slack"] for seen in (before, folded, over_file, back, after)] == [0] * 5, folded
    assert folded["shown"] == ["input-drawer-btn"] and folded["row"] == [], folded
    # 16px from the right edge and 8px above the switcher: at 338, 756 here.
    nav_top = height - 44
    assert button["size"] == [36, 36], folded
    assert [button["left"], button["top"]] == _near([width - 16 - 36, nav_top - 8 - 36]), folded
    assert (button["position"], button["layer"]) == ("absolute", "5"), folded
    assert button["fill"] == folded["primary"] and button["shadow"] != "none", folded
    assert button["pressed"] is True, folded
    assert folded["output"] == {"bottom": nav_top, "padding": "52px"}, folded
    assert said["scrolls"] is True and said["lowest"] <= button["top"], (said, folded)
    # The file has its lower right corner to itself; the chat has the button again.
    assert over_file["shown"] == [] and over_file["areaHeight"] == 0, over_file
    assert back["shown"] == ["input-drawer-btn"] and back["fold"] == button, (back, folded)

    frame = ("text", "box", "radius", "areaHeight", "strip", "fold", "output")
    assert [after[key] for key in frame] == [before[key] for key in frame], (after, before)
    # Every button the idle row had is where it was, Send too: Stop
    # came up in the room kept for it, 8px left of Send.
    assert [b for b in after["row"] if b["id"] not in added] == before["row"], (after, before)
    ids = [b["id"] for b in before["row"]]
    assert [b["id"] for b in after["row"]] == ids[:-1] + added + ids[-1:], after
    assert [b["size"] for b in after["row"]] == [[36, 36]] * len(after["row"]), after
    # Stop and Send end the row 8px apart (a press over 44px each),
    # Send 9px from the box's right.
    ends = [button["right"] for button in after["row"][len(before["row"]) - 1:]]
    assert ends == _near([9 + 44 * place for place in reversed(range(len(ends)))]), after


@pytest.mark.parametrize("window", ["mouse-narrow", "mouse-desktop", "tablet"])
def test_a_folded_composer_is_a_box_with_one_button_off_the_phone(
    browser: Browser, harness: ExplorerHarness, window: str  # noqa: F811
) -> None:
    """In a mouse's window of any width and on a tablet the folded
    composer is a box with one button, the fold button where the row
    starts, Send's twin in size, fill and shadow, under the chat; the
    strip stays at the top of the window, the transcript keeps its
    padding, and a press on the button brings the composer back as it
    was."""
    context, page = _open_window(browser, harness, window)
    try:
        before = page.evaluate(_COMPOSER_JS)
        page.click("#input-drawer-btn")
        page.wait_for_selector("#input-area.drawer-folded")
        page.wait_for_function(_COMPOSER_AT_REST_JS)
        folded = page.evaluate(_COMPOSER_JS)
        page.click("#input-drawer-btn")
        page.wait_for_selector("#input-area:not(.drawer-collapsed)")
        page.wait_for_function(_COMPOSER_AT_REST_JS)
        after = page.evaluate(_COMPOSER_JS)
    finally:
        context.close()
    (button,) = folded["row"]
    assert (button["id"], button["size"]) == ("input-drawer-btn", before["row"][-1]["size"]), folded
    assert [button["left"], button["under"]] == _near([9, 7]), folded
    assert folded["fold"]["fill"] == folded["primary"], folded
    assert folded["fold"]["shadow"] == before["sendShadow"] != "none", (folded, before)
    assert folded["strip"] is True and folded["text"] is False, folded
    assert folded["box"][3] > button["size"][1] and folded["radius"] == "20px", folded
    assert folded["output"]["padding"] == before["output"]["padding"] != "52px", folded
    assert after == before, (after, before)


# Include the provider so even the widest phone with a narrow font must cut the name.
_LONG_MODEL = "anthropic/claude-opus-4-6-20260205"

# The chat's model is that one, as the daemon tells of it.  Then the
# button that names it: the name on it and whether it is cut, how far
# the button begins after the button on its left and ends before Send,
# and of each letter that shows the point at its middle and whether a
# press there is the button's.
_MODEL_BUTTON_JS = """
model => {
  window.dispatchEvent(new MessageEvent('message', {data: {type: 'models', selected: model,
    models: [{name: model, vendor: 'Anthropic', inp: 1, out: 5, uses: 0}]}}));
  const rect = id => document.getElementById(id).getBoundingClientRect();
  const button = document.getElementById('model-btn'), name = document.getElementById('model-name');
  const at = rect('model-btn'), box = rect('model-name'), text = name.firstChild, letters = [];
  // The first and the last character are the marks that pin the letters' order.
  for (let i = 1; i < text.length - 1; i++) {
    const range = document.createRange();
    range.setStart(text, i);
    range.setEnd(text, i + 1);
    const letter = range.getBoundingClientRect();
    const left = Math.max(letter.left, box.left), right = Math.min(letter.right, box.right);
    if (right - left < 1) continue;
    const x = (left + right) / 2, y = (letter.top + letter.bottom) / 2;
    letters.push([x, y, button.contains(document.elementFromPoint(x, y))]);
  }
  return {
    name: text.data.slice(1, -1), cut: name.scrollWidth > name.clientWidth, letters,
    gaps: [at.left - rect('more-btn').right, rect('send-btn').left - at.right],
  };
}
"""

# Once the page has taken the tap: whether the list of models is open.
_MODEL_LIST_OPEN_JS = """
async () => {
  await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
  return document.getElementById('model-dropdown').classList.contains('open');
}
"""


@pytest.mark.parametrize("running", [False, True], ids=["idle", "running"])
@pytest.mark.parametrize("width", [320, 360, 390, 430])
def test_a_long_model_name_keeps_to_its_button_on_a_phone(
    browser: Browser, harness: ExplorerHarness, width: int, running: bool  # noqa: F811
) -> None:
    """On a phone the model button has the room the row has left and no
    more, with Stop on show or not: it begins 4px after the button on
    its left and ends 64px before Send (the spinner's room and Stop's),
    and a name too long for it is cut from its start.  So every letter
    that shows takes a press for the button, and a tap on the last of
    them opens the list of models: the daemon is told neither to take
    the draft nor to stop the task."""
    context, page, sent, _ = _open_phone_page(browser, harness)
    try:
        # A phone starts without its composer: its button brings it.
        page.tap("#input-drawer-btn[aria-expanded=false]")
        page.wait_for_selector("#task-input", state="visible", timeout=30000)
        page.set_viewport_size({"width": width, "height": 844})
        if running:
            page.evaluate(_TASK_JS, [page.evaluate("window._testApi.getActiveTabId()"), True])
            page.wait_for_selector("#input-area.drawer-collapsed", state="attached")
            page.wait_for_function(_COMPOSER_AT_REST_JS)
            page.tap("#input-drawer-btn")
            page.wait_for_selector("#input-area:not(.drawer-collapsed)")
        page.wait_for_function(_COMPOSER_AT_REST_JS)
        # The button is drawn once the page knows the model of its chat.
        page.wait_for_selector("body.model-known", state="attached")
        page.fill("#task-input", "README.md")
        seen = page.evaluate(_MODEL_BUTTON_JS, _LONG_MODEL)
        page.touchscreen.tap(*seen["letters"][-1][:2])
        seen["list"] = page.evaluate(_MODEL_LIST_OPEN_JS)
    finally:
        context.close()
    seen["told"] = sorted({"submit", "stop", "appendUserMessage"} & {f.get("type") for f in sent})
    assert (seen["name"], seen["cut"]) == (_LONG_MODEL, True), seen
    assert seen["gaps"] == _near([4, 64]), seen
    assert seen["letters"] and all(mine for _, _, mine in seen["letters"]), seen
    assert seen["list"] is True and seen["told"] == [], seen


# From the page's first script on, every frame in which the composer's
# row of buttons is in the picture (its app shown): whether the model
# button is (it is not while it is hidden), the name on it, how much of
# it shows through, its box, the boxes of the row's other buttons, and
# the row's own.
_MODEL_BUTTON_FILM_JS = """
(() => {
  const film = window.modelButtonFilm = [];
  const seen = el => !!el && el.checkVisibility({checkVisibilityCSS: true});
  const box = id => {
    const at = document.getElementById(id).getBoundingClientRect();
    return [at.left, at.top, at.width, at.height];
  };
  const frame = () => {
    requestAnimationFrame(frame);
    if (!seen(document.getElementById('send-btn'))) return;
    const button = document.getElementById('model-btn');
    film.push({
      drawn: seen(button),
      name: document.getElementById('model-name').textContent.slice(1, -1),
      opacity: Number(getComputedStyle(button).opacity),
      box: box('model-btn'),
      others: ['new-chat-btn', 'dictate-btn', 'more-btn', 'stop-slot', 'send-btn'].map(box),
      row: box('input-footer'),
    });
  };
  requestAnimationFrame(frame);
})()
"""

# A phone starts without its composer, and folds it again each time a
# chat comes on screen: the one the daemon's list of chats puts there
# may come after the model's name.  This brings the composer back in
# the frame after the page has folded it, so the film has the row from
# the page's first moments on.
_COMPOSER_KEPT_OPEN_JS = """
(() => {
  const open = () => {
    requestAnimationFrame(open);
    const button = document.getElementById('input-drawer-btn');
    if (button && button.getAttribute('aria-expanded') === 'false') button.click();
  };
  requestAnimationFrame(open);
})()
"""

# The daemon has named the model, and the button that names it is fully seen.
_MODEL_NAMED_JS = """
() => {
  const film = window.modelButtonFilm, last = film[film.length - 1];
  return !!last && last.drawn && last.name !== 'loading...' && last.opacity === 1;
}
"""


def _from_the_row(frame: dict) -> dict:
    """*frame* of the model button's film with its boxes measured from
    the corner of the composer's row, to a hundredth of a pixel."""
    left, top = frame["row"][:2]
    boxes = [frame["box"], *frame["others"]]
    moved = [[round(x - left, 2), round(y - top, 2), w, h] for x, y, w, h in boxes]
    return {**frame, "box": moved[0], "others": moved[1:]}


@pytest.mark.parametrize("window", ["mouse-desktop", "phone"])
def test_the_model_button_is_first_drawn_where_it_stays(
    browser: Browser, harness: ExplorerHarness, window: str  # noqa: F811
) -> None:
    """The page is served before it knows the model, and the button is
    as wide as the name on it: it is not drawn with the placeholder it
    is served with.  From the first frame it is in the picture it names
    the daemon's model, in the box it keeps; it fades in there.  No
    other button of the row moves, from the first frame the row is
    drawn in, before the model button is, until after.  A phone, which
    starts without its composer, is one whose composer is brought back
    at once; its row may glide while the page folds it and the bubble
    brings it back, so its buttons are measured from the row's corner."""
    context = browser.new_context(ignore_https_errors=True, **_WINDOWS[window])
    mark_version_seen(context)
    context.add_init_script(_MODEL_BUTTON_FILM_JS)
    if window == "phone":
        context.add_init_script(_COMPOSER_KEPT_OPEN_JS)
    page = context.new_page()
    try:
        goto_retrying_network_change(page, harness.base_url + "/")
        page.wait_for_function(_MODEL_NAMED_JS, timeout=30000)
        page.wait_for_timeout(500)
        film = page.evaluate("window.modelButtonFilm")
    finally:
        context.close()
    if window == "phone":
        film = [_from_the_row(frame) for frame in film]
    drawn = [frame for frame in film if frame["drawn"]]
    stills = list(dict.fromkeys(str([frame["name"], frame["box"]]) for frame in drawn))
    assert len(stills) == 1 and drawn[-1]["name"] not in ("", "loading..."), stills
    assert drawn[0]["opacity"] < 1 == drawn[-1]["opacity"], drawn[0]
    assert len({str(frame["others"]) for frame in film}) == 1, [frame["others"] for frame in film]
