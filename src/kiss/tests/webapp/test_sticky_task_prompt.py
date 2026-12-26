# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here

"""End-to-end check, in Chromium, that the task's text stays at the top of its transcript.

While the reader of a chat is inside a task's transcript, below the task's own panel, a
copy of the panel (the sticky task prompt, ``.sticky-task``) stands at the top of the
chat, under the room the transcript keeps at its start for the chat view's button: as
wide as the panel and at its right edge, a long text cut to three lines (to one in a
short chat).  It appears once all of the panel that would show under it has left the
view, the start of the next task of the thread pushes it out through the top, and that
task's text takes its place.  A click on it scrolls to the task's own panel; a wheel
turned or a finger dragged on it scrolls the transcript it lies on.  In the mobile mode
(a phone or tablet) the prompt is one line, a row a finger's height tall, "Task:" written
before the text, and a text that is cut gets a toggle that opens the prompt: the whole
text shows, and scrolls inside the prompt past half of the chat's height.  There too, at
the end of a chat that is over, the prompt gives way to a control of the transcript that
rests half under it.  The test reads
the boxes Chromium lays out, in a desktop window and as a phone, and ends by asking
Chromium which of the code (the ``stickytask-coverage`` region of ``main.js``) its
pages ran between them: all of it.
"""

from __future__ import annotations

import math
from typing import Any

from playwright.sync_api import Browser, CDPSession, Page, sync_playwright

from kiss.tests.conftest import turn_compact_mode_off, wait_two_frames
from kiss.tests.webapp.test_chat_follows_beside_content_tab import (
    _EACH,
    _PARAGRAPHS,
    _PLAIN,
    _replay,
    _said,
)
from kiss.tests.webapp.test_history_failed_red_cross import _MEDIA_DIR, _build_test_page

_LONG = "\n".join(f"Line {index} of a long task." for index in range(12))
_VERSE = "\n".join(f"Verse {index}." for index in range(4))
# What makes Chromium a phone in the mobile mode: an iPhone's screen and user agent.  The
# page's transitions take no time, so a chevron has turned by the time it is looked at.
_PHONE = {
    "viewport": {"width": 390, "height": 844}, "is_mobile": True, "reduced_motion": "reduce",
    "user_agent": "Mozilla/5.0 (iPhone; CPU iPhone OS 26_0 like Mac OS X) AppleWebKit/605.1.15 "
                  "(KHTML, like Gecko) Version/26.0 Mobile/15E148 Safari/604.1",
}
# Whether the prompt rests: it is neither on its way in nor on its way out (it comes and
# leaves by its opacity, and has its box for as long as it fades).
_RESTS = "() => !document.querySelector('.sticky-task').getAnimations().length"
# Scroll the chat to its top.
_TOP = "() => { document.getElementById('output').scrollTop = 0; }"
# The sticky prompt and the task panels of the transcript, measured from the chat's top
# edge (`right`: from its right edge): whether the prompt shows (Chromium lays a box out
# for it), its `state` (whether it is marked hidden, whether it is open, what its toggle
# says of that), whether the toggle has the keyboard (`focus`), its text, how many lines
# of it show and whether that is all of them, its box and the point of the window at its
# middle, and whether a press right above it meets a task panel (`band`); whether its
# label has a line of its own, what the text's first line starts with (`lead`: what the
# style sheet writes before the text, and where the text itself starts in its box), the
# height of a line, how far the text is scrolled inside the prompt (`inner`), and the
# toggle where it shows: its box, state, name and how its chevron is turned; each panel's
# text and box and whether it shows (it is met at its middle, under the prompt or not);
# where the task after the one on screen starts; the chat's scroll offset and height and
# whether "New output" shows.  The chat's top edge is the line tasks rest on: `room`
# pixels under the transcript's own, the room the transcript keeps at its start (its
# scroll padding) for the chat view's button.
_LOOK = """() => {
  const out = document.getElementById('output');
  const view = out.getBoundingClientRect();
  const room = parseFloat(getComputedStyle(out).scrollPaddingTop);
  const box = el => {
    const r = el.getBoundingClientRect();
    return {top: r.top - view.top - room, bottom: r.bottom - view.top - room, width: r.width,
            right: view.right - r.right};
  };
  const shows = el => {
    const r = el.getBoundingClientRect();
    return document.elementsFromPoint(r.left + r.width / 2, r.top + r.height / 2).includes(el);
  };
  const sticky = document.querySelector('.sticky-task');
  const text = sticky.querySelector('.sticky-task-text');
  const toggle = sticky.querySelector('.sticky-task-toggle');
  const place = sticky.getBoundingClientRect();
  const above = document.elementFromPoint(place.left + place.width / 2, place.top - 2);
  const words = document.createRange();
  words.selectNodeContents(text);
  const first = words.getClientRects()[0];
  const within = text.getBoundingClientRect();
  return {
    shown: sticky.getClientRects().length > 0, text: text.textContent, ...box(sticky),
    state: [sticky.hidden, sticky.classList.contains('sticky-task-open'),
            toggle.getAttribute('aria-expanded')],
    focus: document.activeElement === toggle,
    label: sticky.querySelector('.sticky-task-h').getClientRects().length > 0,
    lead: [getComputedStyle(text, '::before').content,
           ...(first ? [first.left - within.left, first.top - within.top] : [])],
    line: parseFloat(getComputedStyle(text).lineHeight), inner: text.scrollTop,
    toggle: toggle.getClientRects().length ? {
      ...box(toggle), open: toggle.getAttribute('aria-expanded'),
      says: toggle.getAttribute('aria-label'),
      turn: getComputedStyle(toggle, '::before').transform} : null,
    middle: [place.left + place.width / 2, place.top + place.height / 2],
    band: !!above && !!above.closest('.task-panel'),
    lines: Math.round(text.clientHeight / parseFloat(getComputedStyle(text).lineHeight)),
    cut: text.scrollHeight > text.clientHeight + 1,
    panels: [...out.querySelectorAll('.task-panel')].map(
      panel => ({text: panel.dataset.rawText, ...box(panel), shows: shows(panel)})),
    next: out.lastElementChild.getBoundingClientRect().top - view.top - room,
    at: out.scrollTop, chat: view.height,
    pill: !document.querySelector('.new-output-btn').hidden, room,
  };
}"""
# Scroll the chat, as its reader does, so that the top of the task panel `index` is
# `offset` pixels below the chat's top edge.
_PUT = """([index, offset]) => {
  const out = document.getElementById('output');
  const panel = out.querySelectorAll('.task-panel')[index];
  const room = parseFloat(getComputedStyle(out).scrollPaddingTop);
  out.scrollTop +=
    panel.getBoundingClientRect().top - out.getBoundingClientRect().top - room - offset;
}"""
# A finger put on the sticky prompt and dragged up by `distance` pixels.
_DRAG = """distance => {
  const sticky = document.querySelector('.sticky-task');
  const at = y => ({touches: [new Touch({identifier: 1, target: sticky, clientX: 9, clientY: y})]});
  sticky.dispatchEvent(new TouchEvent('touchstart', at(300)));
  sticky.dispatchEvent(new TouchEvent('touchmove', at(300 - distance)));
}"""
# Fold, or unfold, the panel that holds what the task on screen said.
_FOLD = "() => document.querySelector('#output > .llm-panel > .llm-panel-hdr').click()"
# Fold, or unfold, task panel `index`.
_FOLD_TASK = "index => document.querySelectorAll('#output .task-panel-h')[index].click()"
# Open a tab for a sub-agent of the chat on screen and show it; resolves to the tab's id.
_SUBAGENT = """([parent, description]) => {
  window.__post({type: 'new_tab', task_id: 'sub-1', parent_tab_id: parent, taskId: ''});
  const tab = window.__postedMessages.find(
    m => m.type === 'resumeSession' && m.taskId === 'sub-1').tabId;
  window.__post({type: 'openSubagentTab', tab_id: tab, parent_tab_id: parent,
                 description, task_id: 'sub-1', taskIndex: 0});
  window._testApi.switchToTab(tab);
  return tab;
}"""


def _open(browser: Browser, phone: bool = False) -> tuple[Page, CDPSession]:
    """Open the app's page (``_load``), 1280 px wide, for a device with a touch screen (with
    ``phone``: as an iPhone shows it, in the mobile mode), with Chromium counting what it
    runs of the page's scripts."""
    options: dict[str, Any] = _PHONE if phone else {"viewport": {"width": 1280, "height": 800}}
    page = browser.new_context(has_touch=True, **options).new_page()
    cdp = page.context.new_cdp_session(page)
    for command in ("Debugger.enable", "Profiler.enable"):
        cdp.send(command)
    cdp.send("Profiler.startPreciseCoverage", {"callCount": True, "detailed": True})
    _load(page)
    return page, cdp


def _load(page: Page) -> None:
    """Load the app's page (``_build_test_page``: no daemon behind it) into ``page``, with
    its remote stylesheet, shown and out of the compact mode."""
    head = f"<style>{(_MEDIA_DIR / 'remote-codex.css').read_text(encoding='utf-8')}</style></head>"
    page.set_content(_build_test_page().replace("</head>", head, 1), wait_until="load")
    page.evaluate(
        "() => { document.getElementById('app').style.display = '';"
        " document.getElementById('kiss-server-loading').style.display = 'none'; }"
    )
    assert page.evaluate("() => window.__iifeError") is None
    turn_compact_mode_off(page)


def _look(page: Page, script: str = "() => {}", argument: Any = None) -> dict[str, Any]:
    """Run ``script`` in the page, let two frames pass (a scroll is heard a frame later)
    and the prompt come to rest, and return what ``_LOOK`` sees."""
    page.evaluate(script, argument)
    wait_two_frames(page)
    page.wait_for_function(_RESTS)
    seen: dict[str, Any] = page.evaluate(_LOOK)
    return seen


def _put(page: Page, index: int, offset: float) -> dict[str, Any]:
    """Scroll task panel ``index`` to ``offset`` pixels below the chat's top edge and look."""
    return _look(page, _PUT, [index, offset])


def _neighbour(tab: str, direction: str, task: str, task_id: str) -> dict[str, Any]:
    """The daemon's answer for the task before or after the one on screen: a finished task
    with a result some screens long."""
    result = {"type": "result", "success": True, "text": "\n\n".join(_PARAGRAPHS)}
    return {"type": "adjacent_task_events", "tabId": tab, "direction": direction, "task": task,
            "task_id": task_id, "events": [result]}


def _ran(cdp: CDPSession) -> tuple[str, list[bool]]:
    """Return the sticky prompt's code as the page of ``cdp`` loaded it and, for each of its
    characters, whether Chromium ran it there."""
    for script in cdp.send("Profiler.takePreciseCoverage")["result"]:
        source = cdp.send("Debugger.getScriptSource", {"scriptId": script["scriptId"]})
        text: str = source["scriptSource"]
        start = text.find("// stickytask-coverage:start")
        if start < 0:
            continue
        end = text.index("// stickytask-coverage:end")
        ran = [True] * (end - start)
        # An inner range (a block, a function) comes after the range around it.
        ranges = [span for function in script["functions"] for span in function["ranges"]]
        for span in sorted(ranges, key=lambda span: (span["startOffset"], -span["endOffset"])):
            low, high = max(span["startOffset"], start), min(span["endOffset"], end)
            if low < high:
                ran[low - start:high - start] = [span["count"] > 0] * (high - low)
        return text[start:end], ran
    raise AssertionError("the page ran no script with the region")


def _unrun(*sessions: CDPSession) -> list[str]:
    """Return the lines of the sticky prompt's code that hold something Chromium ran in none
    of the pages of ``sessions``: a statement, a branch of a condition."""
    code, ran = _ran(sessions[0])
    for cdp in sessions[1:]:
        ran = [one or other for one, other in zip(ran, _ran(cdp)[1], strict=True)]
    lines, offset = [], 0
    for line in code.splitlines(keepends=True):
        if not all(ran[offset:offset + len(line)]):
            lines.append(line.strip())
        offset += len(line)
    return lines


def _phone(browser: Browser) -> CDPSession:
    """The sticky prompt in the mobile mode, as an iPhone shows it: one line, which a
    toggle opens.  Returns the session of the phone's page, for what the page ran."""
    page, cdp = _open(browser, phone=True)
    # A chat with no task has no prompt: Chromium lays no box out for it.
    boxes = "() => document.querySelector('.sticky-task').getClientRects().length"
    assert page.evaluate(boxes) == 0
    tab = page.evaluate("() => window._testApi.getActiveTabId()")
    page.evaluate(_PLAIN, {"type": "status", "running": True, "attached": True, "tabId": tab})
    page.evaluate(_PLAIN, _replay(tab, []))
    seen = _look(page, _EACH, _said(_PARAGRAPHS, tabId=tab))
    # Under no room (a phone's chat has no button over it), "Task:" is written before the
    # text, which starts beside it on the same line: no line holds the label alone.  A
    # text that fits gets no toggle.  This one is a line in the middle of a row a finger's
    # height tall (44px), between the hairlines.
    line, chrome, row = seen["line"], 844 - seen["chat"], 44 + 2
    # What an open prompt ends with: the room under the row's line, and the hairlines.
    foot = (44 - line) / 2 + 2
    assert seen["shown"] and seen["room"] == 0 and not seen["label"], seen
    assert seen["lead"][0] == '"Task:\u00a0"' and seen["lead"][1] > 12 + line, seen
    assert 0 < seen["lead"][2] < line, seen
    assert (seen["text"], seen["lines"], seen["cut"]) == ("Describe the fox.", 1, False), seen
    assert seen["toggle"] is None and abs(seen["bottom"] - seen["top"] - row) < 0.1, seen

    # The task before, with a text of 36 lines, and the task after, with four short lines,
    # join the thread.  Of the long text one line shows, cut, beside a toggle that says
    # what it does: a target of a finger's 36px inside the bubble, at its right.
    epic = "\n".join([_LONG] * 3)
    page.evaluate(_PLAIN, _neighbour(tab, "prev", epic, "41"))
    page.evaluate(_PLAIN, _neighbour(tab, "next", _VERSE, "43"))
    seen = _put(page, 1, 500)
    toggle, at = seen["toggle"], seen["at"]
    assert (seen["text"], seen["lines"], seen["cut"]) == (epic, 1, True), seen
    assert abs(seen["bottom"] - seen["top"] - row) < 0.1, seen
    assert (toggle["open"], toggle["says"]) == ("false", "Show the whole task"), seen
    assert toggle["width"] >= 36 <= toggle["bottom"] - toggle["top"], seen
    assert seen["top"] <= toggle["top"] and toggle["bottom"] <= seen["bottom"], seen
    assert toggle["right"] >= seen["right"], seen

    # A tap on the toggle opens the bubble under the finger, where the toggle stays, its
    # chevron turned.  The text scrolls inside the bubble, which ends at half of the
    # chat's height (and the text's foot); the transcript has not moved.
    page.tap(".sticky-task-toggle")
    seen = _look(page)
    opened = seen["toggle"]
    assert (opened["open"], opened["says"]) == ("true", "Show less of the task"), seen
    assert opened["turn"] != toggle["turn"] and opened["top"] == toggle["top"], seen
    assert (seen["at"], seen["top"], seen["inner"], seen["cut"]) == (at, 0, 0, True), seen
    assert abs(seen["bottom"] - seen["chat"] / 2 - foot) < 0.1, seen
    # A finger dragged up on the text (Chromium's own touch, which rests before it lifts,
    # so that nothing is flung) scrolls the text, and so does a wheel turned on it: the
    # transcript under the bubble stays where it is.
    x, y = seen["middle"]
    cdp.send("Input.dispatchTouchEvent", {"type": "touchStart", "touchPoints": [{"x": x, "y": y}]})
    for moved in range(20, 121, 20):
        cdp.send("Input.dispatchTouchEvent",
                 {"type": "touchMove", "touchPoints": [{"x": x, "y": y - moved}]})
    page.wait_for_timeout(100)
    cdp.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
    seen = _look(page)
    inner = seen["inner"]
    assert inner > 0 and seen["at"] == at, seen
    page.mouse.move(x, y)
    page.mouse.wheel(0, 40)
    page.wait_for_function(
        "inner => document.querySelector('.sticky-task-text').scrollTop === inner", arg=inner + 40)
    assert _look(page)["at"] == at

    # A second tap folds the bubble: the one line again, the text's first.  A finger
    # dragged on it scrolls the transcript.
    page.tap(".sticky-task-toggle")
    seen = _look(page)
    assert (seen["toggle"]["open"], seen["lines"], seen["inner"], seen["at"]) == (
        "false", 1, 0, at), seen
    assert abs(seen["bottom"] - seen["top"] - row) < 0.1, seen
    assert 0 < seen["lead"][2] < line, seen
    page.focus(".sticky-task-toggle")
    seen = _look(page, _DRAG, 80)
    assert seen["at"] == at + 80 and seen["focus"], seen

    # The toggle works from the keyboard, which it keeps while the transcript scrolls and
    # from press to press: open, folded, open.  The open bubble stays in place while its
    # task's transcript scrolls under it, and the start of the next task, which pushes a
    # folded one out, passes under it too.
    for state in ("true", "false", "true"):
        page.keyboard.press("Enter")
        seen = _look(page)
        assert seen["toggle"]["open"] == state and seen["focus"], seen
    seen = _put(page, 1, 100)
    assert seen["toggle"]["open"] == "true" and (seen["text"], seen["top"]) == (epic, 0), seen
    assert seen["bottom"] > seen["panels"][1]["top"] > 99, seen
    # Another task's text comes folded.  The panel of this one is narrow, and the bubble
    # wider, at the panel's right edge: the text's first word stays whole beside "Task:".
    # All of the text is lower than half of the chat: opened, its four lines show, with
    # nothing to scroll.
    seen = _put(page, 2, -300)
    assert (seen["text"], seen["lines"], seen["toggle"]["open"]) == (_VERSE, 1, "false"), seen
    assert seen["width"] > seen["panels"][2]["width"], seen
    assert seen["right"] == seen["panels"][2]["right"], seen
    page.tap(".sticky-task-toggle")
    seen = _look(page)
    assert (seen["toggle"]["open"], seen["lines"], seen["cut"]) == ("true", 4, False), seen
    assert seen["bottom"] < seen["chat"] / 2, seen
    # A tap on the text still scrolls to the task's own panel, where the bubble hides:
    # it is open no more.  Back in the task's transcript the bubble is folded.
    page.tap(".sticky-task-body")
    seen = _look(page)
    assert not seen["shown"] and abs(seen["panels"][2]["top"]) < 1, seen
    assert seen["state"] == [True, False, "false"], seen
    seen = _put(page, 2, -300)
    assert seen["shown"] and seen["toggle"]["open"] == "false", seen
    # At the thread's start no task lies above the chat's top edge: a bubble that is open
    # hides there too, open no more.
    _put(page, 1, 500)
    page.tap(".sticky-task-toggle")
    seen = _look(page, _TOP)
    assert not seen["shown"] and seen["state"] == [True, False, "false"], seen
    assert _put(page, 2, -300)["state"] == [False, False, "false"]

    # The reader opens the bubble and the chat gets short (about 150px): the bubble ends at
    # half of that height.  The chrome around the chat can be a fractional height while
    # Playwright takes only whole viewport heights, so the chat gets the remainder.
    # Folded, it is the row again, which starts with "Task:" and keeps its toggle: the
    # chat is three rows high and more.  A chat lower than three rows holds no prompt.
    page.tap(".sticky-task-toggle")
    tall = math.ceil(chrome) + 150
    page.set_viewport_size({"width": 390, "height": tall})
    short = tall - chrome
    seen = _put(page, 2, -300)
    assert seen["chat"] == short and seen["toggle"]["open"] == "true" and seen["cut"], seen
    assert abs(seen["bottom"] - short / 2 - foot) < 0.1, seen
    page.tap(".sticky-task-toggle")
    seen = _look(page)
    assert (seen["lines"], seen["cut"], seen["toggle"]["open"]) == (1, True, "false"), seen
    assert seen["lead"][0] == '"Task:\u00a0"' and 0 < seen["lead"][2] < line, seen
    assert abs(seen["bottom"] - seen["top"] - row) < 0.1, seen
    page.set_viewport_size({"width": 390, "height": round(chrome + 3 * row - 8)})
    assert not _put(page, 2, -300)["shown"]
    return cdp


# The sticky prompt over the header of the Task Info line, in the window: the prompt's
# lower `edge` and its `height`; whether it has given way (`away`: its mark, whether it
# is inert, how opaque it is drawn) and whether its panel is held; the header's `top` and
# `bottom`, and what a press meets at the `point` of the header that the prompt covers
# (`met`); whether the line is unfolded; the chat's height, and how far the header's top
# is from the transcript's end (`rest`); the top and bottom of the answer's `card`.
_UNDER = """() => {
  const out = document.getElementById('output');
  const sticky = document.querySelector('.sticky-task');
  const header = out.querySelector(':scope > .task-info > .collapse-header');
  const view = out.getBoundingClientRect();
  const place = sticky.getBoundingClientRect(), at = header.getBoundingClientRect();
  const card = out.querySelector(':scope > .rc').getBoundingClientRect();
  const point = [place.left + place.width / 2, (at.top + place.bottom) / 2];
  const met = document.elementFromPoint(...point);
  return {
    edge: place.bottom, height: place.height,
    away: [sticky.classList.contains('sticky-task-away'), sticky.inert,
           getComputedStyle(sticky).opacity],
    held: out.querySelector('.task-panel').classList.contains('task-held'),
    top: at.top, bottom: at.bottom, point,
    met: header.contains(met) ? 'header' : sticky.contains(met) ? 'prompt' : 'neither',
    unfolded: header.getAttribute('aria-expanded'), chat: view.height,
    rest: out.scrollHeight - out.scrollTop - (at.top - view.top),
    card: [card.top, card.bottom],
  };
}"""
# Scroll the chat to `back` pixels before the end of its transcript.
_END = """back => {
  const out = document.getElementById('output');
  out.scrollTop = out.scrollHeight - out.clientHeight - back;
}"""
# Whether the rows of the transcript rest: none of them glides or fades.
_REST = """() => !document.getElementById('output').getAnimations({subtree: true})
  .some(animation => animation.playState === 'running')"""
# Whether the rows of the transcript stand where the layout has them: no script moves one
# (a row glides to its place when a panel over it was folded or unfolded: settleFold of
# main.js).  What a running task animates for as long as it runs is the stylesheet's.
_PLACED = """() => !document.getElementById('output').getAnimations({subtree: true})
  .some(animation => !(animation instanceof CSSAnimation))"""


def _under(page: Page, back: float) -> dict[str, Any]:
    """Scroll the chat to ``back`` pixels before its end, let two frames pass and return
    what ``_UNDER`` sees."""
    page.evaluate(_END, back)
    wait_two_frames(page)
    seen: dict[str, Any] = page.evaluate(_UNDER)
    return seen


def _gives_way(browser: Browser) -> CDPSession:
    """The sticky prompt of a phone at the end of a chat that is over: it gives way to a
    control of the transcript that rests half under it, which no scroll can free there.
    Returns the session of the phone's page, for what the page ran."""
    page, cdp = _open(browser, phone=True)
    tab = page.evaluate("() => window._testApi.getActiveTabId()")
    events: list[dict[str, Any]] = [
        *_said(_PARAGRAPHS[:2]),
        {"type": "result", "success": True, "text": "\n\n".join(_PARAGRAPHS[:4])},
    ]
    suggestion = {"type": "followup_suggestion", "text": "Count the hens."}
    page.evaluate(_PLAIN, _replay(tab, [*events, suggestion]))
    # A phone starts without its composer.  With it, which its button brings, the chat is
    # short enough for the answer's card to rest across the prompt's lower edge: no
    # control of the card does, and the prompt stays.  The button folds the composer again.
    page.tap("#input-drawer-btn[aria-expanded=false]")
    seen = _under(page, 0)
    assert seen["card"][0] < seen["edge"] - 1 and seen["card"][1] > seen["edge"] + 1, seen
    assert seen["away"] == [False, False, "1"] and seen["held"], seen
    page.tap("#input-drawer-btn[aria-expanded=true]")
    # The chat gets the height that rests the header of the Task Info line across the
    # prompt's lower edge when the transcript is at its end: half of it under the prompt.
    seen = _under(page, 0)
    assert seen["away"] == [False, False, "1"] and seen["bottom"] < seen["edge"], seen
    header = seen["bottom"] - seen["top"]
    chat = seen["rest"] + seen["height"] - header / 2
    page.set_viewport_size({"width": 390, "height": round(844 - seen["chat"] + chat)})
    seen = _under(page, 0)
    assert seen["top"] < seen["edge"] - 1 and seen["bottom"] > seen["edge"] + 1, seen
    # The prompt is drawn clear and takes no press: the header takes it.  The task's own
    # panel shows as the transcript has it.
    assert seen["away"] == [True, True, "0"] and seen["met"] == "header", seen
    assert not seen["held"], seen
    # Three pixels before the end the reader can read on: the prompt is back.
    seen = _under(page, 3)
    assert seen["away"] == [False, False, "1"] and seen["met"] == "prompt", seen
    assert seen["held"], seen

    # The same chat before its suggestion came, on a phone that animates: the header
    # rests under the prompt's lower edge, and the prompt stays.  The suggestion comes
    # as the transcript's last row and the rows over it glide up, the header across the
    # edge: the prompt gives way once they rest.
    page.emulate_media(reduced_motion="no-preference")
    page.evaluate(_PLAIN, _replay(tab, events))
    seen = _under(page, 0)
    assert seen["away"] == [False, False, "1"] and seen["top"] > seen["edge"], seen
    page.evaluate(_PLAIN, {**suggestion, "tabId": tab})
    page.wait_for_function(_REST)
    seen = _under(page, 0)
    assert seen["top"] < seen["edge"] - 1 and seen["bottom"] > seen["edge"] + 1, seen
    assert seen["away"][:2] == [True, True] and seen["unfolded"] == "false", seen
    # A tap on the part of the header that lay under the prompt unfolds the line.
    page.touchscreen.tap(*seen["point"])
    assert page.evaluate(_UNDER)["unfolded"] == "true"
    return cdp


def test_the_text_of_the_task_on_screen_stays_at_the_top_of_the_chat() -> None:
    """The sticky prompt shows the task whose transcript covers the chat's top edge."""
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        page, cdp = _open(browser)
        tab = page.evaluate("() => window._testApi.getActiveTabId()")

        # A transcript with no task text has nothing to hold at its top.
        seen = _look(page, _EACH, _said(_PARAGRAPHS, tabId=tab))
        assert seen["at"] > 0 and not seen["shown"] and not seen["panels"], seen

        # A task runs and its chat follows its end: the panel with its text is out of
        # view, and a copy of it stands on the chat's top edge, box for box: under the
        # room of the chat view's button (24px for a mouse, and 4px).
        page.evaluate(_PLAIN, {"type": "status", "running": True, "attached": True, "tabId": tab})
        page.evaluate(_PLAIN, _replay(tab, []))
        seen = _look(page, _EACH, _said(_PARAGRAPHS, tabId=tab))
        (panel,) = seen["panels"]
        height = panel["bottom"] - panel["top"]
        assert panel["bottom"] < 0 and seen["shown"] and seen["room"] == 28, seen
        assert (seen["text"], seen["cut"]) == ("Describe the fox.", False), seen
        assert (seen["top"], seen["bottom"]) == (0, height), seen
        assert (seen["width"], seen["right"]) == (panel["width"], panel["right"]), seen

        # At the top of the chat the panel shows itself, as it does resting on the top
        # edge; three pixels further, the copy covers what is left of it.
        assert not _look(page, _TOP)["shown"]
        seen = _put(page, 0, 0)
        assert not seen["shown"] and seen["panels"][0]["shows"], seen
        seen = _put(page, 0, -3)
        assert seen["shown"] and (seen["top"], seen["bottom"]) == (0, height), seen
        # The panel does not show through the room over its copy, nor take a press there.
        assert not seen["panels"][0]["shows"] and not seen["band"], seen

        # A wheel turned on the copy, or a finger dragged, scrolls the transcript under it.
        at = seen["at"]
        page.mouse.move(*seen["middle"])
        page.mouse.wheel(0, 120)
        assert _look(page)["at"] == at + 120
        assert _look(page, _DRAG, 80)["at"] == at + 200

        # A click on it scrolls to the task's own panel, and holds the reader there: what
        # the task says next is announced, not scrolled to.
        page.mouse.click(*seen["middle"])
        seen = _look(page)
        assert not seen["shown"] and abs(seen["panels"][0]["top"]) < 1, seen
        seen = _look(page, _EACH, _said(["More."], tabId=tab))
        assert seen["pill"] and abs(seen["panels"][0]["top"]) < 1, seen
        # A click that a script sends the hidden copy scrolls nowhere.
        page.evaluate(_TOP)
        assert _look(page, "() => document.querySelector('.sticky-task-body').click()")["at"] == 0

        # The task before, with a long text, and the task after join the thread.
        page.evaluate(_PLAIN, _neighbour(tab, "prev", _LONG, "41"))
        page.evaluate(_PLAIN, _neighbour(tab, "next", "Count the hens.", "43"))
        # Of a long text, the copy shows three lines.  It waits until the panel's own
        # last lines have left the room it takes.
        seen = _put(page, 0, -3)
        assert not seen["shown"], seen
        seen = _put(page, 0, -(seen["panels"][0]["bottom"] - seen["panels"][0]["top"]))
        assert seen["shown"], seen
        assert (seen["text"], seen["lines"], seen["cut"]) == (_LONG, 3, True), seen
        long_height = seen["bottom"] - seen["top"]
        assert seen["top"] == 0 and height < long_height < 2 * height, seen
        # As a mouse has always had it: the label on a line of its own over the text's
        # three, which are two more than the short text's one, and no toggle.
        assert seen["label"] and seen["lead"][:2] == ["none", 12] and seen["toggle"] is None, seen
        assert abs(long_height - height - 2 * seen["line"]) < 0.1, seen
        assert (seen["width"], seen["right"]) == (
            seen["panels"][0]["width"], seen["panels"][0]["right"]), seen
        # A click on it lands the neighbour's panel, not the container around it, on the
        # chat's top edge.
        page.mouse.click(*seen["middle"])
        seen = _look(page)
        assert not seen["shown"] and abs(seen["panels"][0]["top"]) < 1, seen
        # Folded, that panel is lower than its copy, which covers it three pixels up.  A
        # click on the copy lands it on the chat's top edge again, where it shows itself.
        seen = _look(page, _FOLD_TASK, 0)
        assert seen["panels"][0]["bottom"] - seen["panels"][0]["top"] < height, seen
        seen = _put(page, 0, -3)
        assert seen["shown"] and not seen["panels"][0]["shows"], seen
        page.mouse.click(*seen["middle"])
        seen = _look(page)
        assert not seen["shown"] and seen["panels"][0]["shows"], seen
        assert abs(seen["panels"][0]["top"]) < 1, seen
        # Unfolded, it takes its room again: what stands under it glides there (settleFold
        # of main.js), and is scrolled by where it rests.
        page.evaluate(_FOLD_TASK, 0)
        page.wait_for_function(_PLACED)
        # The next task's start pushes the copy out through the chat's top edge: it ends
        # where that task's panel starts, 40 pixels down.
        seen = _put(page, 1, 40)
        start = seen["panels"][1]["top"]
        assert seen["shown"] and seen["text"] == _LONG and abs(start - 40) < 1, seen
        assert (seen["top"], seen["bottom"]) == (start - long_height, start), seen
        # Each task's text takes the place of the one before as its panel leaves the view.
        assert not _put(page, 1, 0)["shown"]
        seen = _put(page, 1, -3)
        assert seen["text"] == "Describe the fox." and not seen["panels"][1]["shows"], seen
        # The reader folds what the task said: the task after starts right under it, and
        # pushes the copy out.  Unfolded, with no scroll, it starts far down again and the
        # copy is back in place.  Each time the task after is looked at where it rests.
        page.evaluate(_FOLD)
        page.wait_for_function(_PLACED)
        seen = _put(page, 2, 40)
        assert seen["text"] == "Describe the fox." and 0 < seen["bottom"] < height, seen
        assert seen["bottom"] == seen["next"], seen
        at = seen["at"]
        page.evaluate(_FOLD)
        page.wait_for_function(_PLACED)
        seen = _look(page)
        assert (seen["at"], seen["top"], seen["shown"]) == (at, 0, True), seen
        assert seen["next"] > 400, seen
        seen = _put(page, 2, -3)
        assert seen["shown"] and (seen["text"], seen["top"]) == ("Count the hens.", 0), seen
        # The panel whose copy that one replaced shows again.
        seen = _put(page, 1, 0)
        assert not seen["shown"] and seen["panels"][1]["shows"], seen

        # A short chat spares the room of one line of the long text, and a chat shorter
        # still none; the three lines are back with the room.  Short is a chat of which
        # the three lines would take more than a third: this one is three times as high
        # as the copy with one line, in a window that holds it and what stands round it.
        around = 800 - seen["chat"]
        page.set_viewport_size({"width": 1280, "height": round(around + 3 * height) + 5})
        seen = _put(page, 0, -400)
        assert seen["shown"], seen
        assert (seen["text"], seen["lines"], seen["cut"]) == (_LONG, 1, True), seen
        assert (seen["top"], seen["bottom"]) == (0, height), seen
        page.set_viewport_size({"width": 1280, "height": 200})
        assert not _put(page, 0, -400)["shown"]
        page.set_viewport_size({"width": 1280, "height": 800})
        seen = _put(page, 0, -400)
        assert seen["shown"] and seen["lines"] == 3, seen

        # A sub-agent's tab holds the sub-agent's task at the top of its transcript, and
        # the chat it came from shows its own again.
        sub = page.evaluate(_SUBAGENT, [tab, "Count the foxes."])
        seen = _look(page, _EACH, _said(_PARAGRAPHS, tabId=sub))
        assert seen["shown"] and (seen["text"], seen["top"]) == ("Count the foxes.", 0), seen
        seen = _look(page, "tab => window._testApi.switchToTab(tab)", tab)
        assert seen["shown"] and seen["text"] != "Count the foxes.", seen
        # A new transcript starts at its task's panel, with no copy over it.
        seen = _look(page, _PLAIN, _replay(tab, []))
        assert not seen["shown"] and seen["at"] == 0, seen

        # A phone holds one line of the text, which a toggle opens, and its prompt gives
        # way at the end of a chat that is over: what its pages run is the rest of the
        # code.
        assert _unrun(cdp, _phone(browser), _gives_way(browser)) == []
        browser.close()
