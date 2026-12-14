# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (module fixtures imported from
#   kiss.tests.server.test_explorer_scm_commands /
#   kiss.tests.webapp.test_workspace_sections are re-exported
#   for pytest by name)
"""Served page + real Chromium: how compact mode lays a running task out.

Compact mode marks the panels of the running transcript and leaves
them where they are (``compactSweep`` in ``media/main.js``); the style
sheet does the rest.  What only a browser's layout can tell:

* While the answer to the reader's last ``/ask`` is shown, the
  transcript is a column: the answer reads whole between the line of
  the current event and the Live card, though events came after it,
  and every part keeps the left edge, the width and the height it has
  as a block.  With no answer to show the transcript is the block it
  is without the mode.
* A picture the current event shows is in sight under its folded line;
  of words that show one, the paragraph of the picture alone.
* The Live card's refresh button ends the card's head, and a click on
  it asks the daemon to write the progress report now.
* In the mobile layout (a window under 900px wide, here a phone's) a
  task starts in the mode with no click.  Made wider than that the
  window reads the task as the browser's setting has it, and narrow
  again it is back in the mode.
* Every step reads as the same line, whatever its kind and however
  long its name or what it says: the font, the size, the line height
  and the box of a tool call's line, its title in the weight and
  colour of a tool's name and the rest in those of the argument after
  it; so do the folded steps of a finished task, on a phone too.
* The Timeline line stands between the line of the current event and
  the Live card and opens to the chart the daemon draws of the task's
  sub-agents: a picture the browser decodes, as wide as the card
  allows, which a phone scrolls sideways.  It shows the answer to its
  own request, whatever else the daemon answers the page meanwhile.
"""

from __future__ import annotations

import base64
import io
import json
import time
from functools import partial

import pytest
from PIL import Image

from kiss.server.web_server import RemoteAccessServer
from kiss.tests.agents.seas.conftest import persist_task
from kiss.tests.conftest import goto_retrying_network_change, mark_version_seen
from kiss.tests.server.pause import Pause
from kiss.tests.server.test_explorer_scm_commands import (
    harness,  # noqa: F401  (module fixture used by param name)
)
from kiss.tests.webapp.test_content_tab_editing import _dismiss_toasts
from kiss.tests.webapp.test_phone_machine_dropdown import _IPHONE_UA
from kiss.tests.webapp.test_workspace_sections import (
    browser,  # noqa: F401  (module fixture used by param name)
)

# A task that runs in the chat on screen, as the daemon tells of one:
# its start, a call, the answer to an `/ask` (when asked for), another
# call, and a screenshot call whose result shows the picture given.
_RUN_TASK_JS = """([png, answered]) => {
  const tabId = window._testApi.getActiveTabId();
  const send = data => window.dispatchEvent(new MessageEvent('message', {data}));
  const read = n => {
    send({type: 'tool_call', name: 'Read', path: 'f' + n + '.txt', tabId});
    send({type: 'tool_result', name: 'Read', content: 'data', tabId});
  };
  send({type: 'status', running: true, tabId, startTs: Date.now() - 120000});
  send({type: 'setTaskText', text: 'Convert the files', tabId});
  send({type: 'clear', tabId, chat_id: 'chat-' + tabId});
  send({type: 'prompt', text: 'Convert the files', tabId});
  read(1);
  if (answered)
    send({type: 'ask_answer', question: 'How far is it?',
          text: '<p>Half of the files are converted.</p>', success: true, tabId});
  read(2);
  send({type: 'tool_call', name: 'screenshot', path: 'shot.png', tabId});
  send({type: 'tool_result', name: 'screenshot', content: 'saved',
        images: [{path: '/w/shot.png', mime: 'image/png', b64: png}], tabId});
}"""

# The parts of the transcript in sight, top to bottom as laid out, and
# the same parts with the transcript a block (whatever the mode made of
# it, taken off for the measurement); then the line and the picture of
# the call that is the current event, and the head of the Live card.
_LAYOUT_JS = """() => {
  const O = document.getElementById('output');
  const box = el => {
    const r = el.getBoundingClientRect();
    return {top: r.top, bottom: r.bottom, left: r.left, right: r.right,
            width: r.width, height: r.height};
  };
  const part = el =>
    el.id === 'compact-live' ? 'card'
    : el.classList.contains('task-panel') ? 'task'
    : el.classList.contains('trajectory') ? 'trajectory'
    : el.classList.contains('compact-timeline') ? 'timeline'
    : el.classList.contains('ask-answer') ? 'answer'
    : el.classList.contains('llm-panel') ? 'thinking'
    : el.classList.contains('tc') ? 'call' : el.className;
  const parts = () => Array.from(O.children)
    .filter(el => el.getClientRects().length)
    .map(el => Object.assign({part: part(el)}, box(el)))
    .sort((a, b) => a.top - b.top);
  const laidOut = parts();
  const display = getComputedStyle(O).display;
  O.style.display = 'block';
  const block = parts();
  O.style.display = '';
  const call = O.querySelector(':scope > .tc.compact-line');
  const live = document.getElementById('compact-live');
  return {
    display, laidOut, block,
    checked: document.getElementById('compact-btn').getAttribute('aria-checked'),
    line: box(call.querySelector('.collapse-header')),
    picture: box(call.querySelector('.tr-images img')),
    head: box(live.firstElementChild),
    when: box(live.querySelector('.compact-live-when')),
    refresh: box(live.querySelector('.compact-live-refresh')),
  };
}"""


# The agent says two paragraphs, the second one a picture.
_SAY_WITH_PICTURE_JS = """() => {
  const tabId = window._testApi.getActiveTabId();
  const send = data => window.dispatchEvent(new MessageEvent('message', {data}));
  send({type: 'text_delta', tabId,
        text: 'The page looks right.\\n\\n![plot](https://example.org/plot.png)'});
  send({type: 'text_end', tabId});
}"""

# The paragraphs of the words that are the current event: what each
# says, whether it holds a picture, and whether it is laid out.
_PARAGRAPHS_JS = """() => Array.from(
  document.querySelectorAll('#output > .llm-panel.compact-line p'),
  p => [p.textContent.trim(), !!p.querySelector('img'), p.getClientRects().length > 0])"""


def _picture() -> str:
    """A 320 x 200 PNG, base64-encoded."""
    out = io.BytesIO()
    Image.new("RGB", (320, 200), (40, 90, 160)).save(out, "PNG")
    return base64.b64encode(out.getvalue()).decode("ascii")


def _open(browser, harness, **context_kwargs):
    """The remote page, booted, in a context of its own; returns
    ``(context, page, sent)`` where *sent* holds the frames the page
    sends the daemon."""
    context = browser.new_context(ignore_https_errors=True, **context_kwargs)
    mark_version_seen(context)
    page = context.new_page()
    sent: list[dict] = []

    def _on_ws(ws) -> None:
        ws.on("framesent", lambda payload: sent.append(json.loads(payload)))

    page.on("websocket", _on_ws)
    goto_retrying_network_change(page, harness.base_url + "/")
    page.wait_for_selector("#task-input", state="visible", timeout=30000)
    _dismiss_toasts(page)
    return context, page, sent


def _layout(page) -> dict:
    """``_LAYOUT_JS`` of the transcript once the mode's view is on it
    and its panels have settled: a new panel slides 3px into place
    (the ``fadeIn`` animation of ``.ev``)."""
    page.wait_for_selector("#output.compact-mode > #compact-live")
    page.wait_for_function(
        "() => !document.getAnimations().some("
        "a => a.animationName === 'fadeIn' && a.playState === 'running')"
    )
    shot: dict = page.evaluate(_LAYOUT_JS)
    return shot


def _parts(shot_parts: list[dict]) -> list[str]:
    return [p["part"] for p in shot_parts]


def _sizes(shot_parts: list[dict]) -> dict[str, list[float]]:
    """Each part's left edge, width and height, to a tenth of a pixel."""
    return {
        p["part"]: [round(p[side], 1) for side in ("left", "width", "height")]
        for p in shot_parts
    }


def _polls(sent: list[dict]) -> list[dict]:
    """The requests for the task update among the frames *sent*."""
    return [frame for frame in sent if frame.get("type") == "getTaskUpdate"]


def _assert_picture_and_refresh(shot: dict, call: dict, width: int) -> None:
    """The picture stands whole under the call's one line, inside the
    call and the window; the refresh button, 20px square, ends the
    card's head after the time line."""
    line, picture = shot["line"], shot["picture"]
    assert line["height"] < 30, shot
    assert picture["width"] > 300 and picture["height"] > 190, shot
    assert line["bottom"] <= picture["top"] and picture["bottom"] <= call["bottom"], shot
    assert 0 <= picture["left"] and picture["right"] <= width, shot
    head, when, refresh = shot["head"], shot["when"], shot["refresh"]
    assert refresh["width"] == refresh["height"] == 20, shot
    assert refresh["right"] == pytest.approx(head["right"], abs=0.5), shot
    assert refresh["left"] > when["right"], shot
    assert head["top"] <= refresh["top"] and refresh["bottom"] <= head["bottom"], shot


def test_the_answer_reads_between_the_current_event_and_the_card(browser, harness):
    context, page, sent = _open(browser, harness, viewport={"width": 1200, "height": 900})
    try:
        page.evaluate(_RUN_TASK_JS, [_picture(), True])
        assert page.locator("#compact-live").count() == 0, "off until the menu line turns it on"
        page.evaluate("() => document.getElementById('compact-btn').click()")
        shot = _layout(page)
        assert shot["checked"] == "true" and shot["display"] == "flex", shot
        laid_out, block = shot["laidOut"], shot["block"]
        # The answer was given before the second call: as a block it
        # stands there; the column shows it last but the card, after
        # the Timeline line.
        lines = ["call", "thinking", "timeline"]
        assert _parts(block) == ["task", "trajectory", "answer", *lines, "card"]
        assert _parts(laid_out) == ["task", "trajectory", *lines, "answer", "card"]
        for above, below in zip(laid_out, laid_out[1:]):
            assert below["top"] >= above["bottom"], (above, below)

        assert _sizes(laid_out) == _sizes(block), shot
        # As far from the card as an open panel is in a block.
        answer, card = laid_out[-2], laid_out[-1]
        assert card["top"] - answer["bottom"] == pytest.approx(10, abs=0.5), shot
        _assert_picture_and_refresh(shot, laid_out[2], 1200)

        # The refresh button asks the daemon to write the report now.
        asked = len(_polls(sent))
        page.click("#compact-live .compact-live-refresh")
        for _ in range(40):
            if len(_polls(sent)) > asked:
                break
            page.wait_for_timeout(250)
        polls = _polls(sent)
        assert len(polls) > asked and polls[-1]["refresh"] is True, polls
    finally:
        context.close()


def test_the_mobile_layout_starts_a_task_in_compact_mode(browser, harness):
    context, page, _ = _open(
        browser, harness, viewport={"width": 390, "height": 844},
        is_mobile=True, has_touch=True, user_agent=_IPHONE_UA,
    )
    try:
        page.evaluate(_RUN_TASK_JS, [_picture(), False])
        shot = _layout(page)
        assert shot["checked"] == "true", shot
        # No answer to show: the transcript is the block it is without
        # the mode, the card under the current event.
        assert shot["display"] == "block", shot
        assert _parts(shot["laidOut"]) == [
            "task", "trajectory", "call", "thinking", "timeline", "card",
        ]
        assert _sizes(shot["laidOut"]) == _sizes(shot["block"]), shot
        assert [p["top"] for p in shot["laidOut"]] == [p["top"] for p in shot["block"]], shot
        _assert_picture_and_refresh(shot, shot["laidOut"][2], 390)

        # Past 900px the page takes its desktop layout: the task reads
        # as the browser's setting has it (off).  Narrow again, it is
        # back in the mode.
        page.set_viewport_size({"width": 1200, "height": 900})
        page.wait_for_selector("#compact-btn[aria-checked='false']", state="attached")
        assert page.locator("#output.compact-mode").count() == 0
        assert page.locator("#compact-live").count() == 0
        page.set_viewport_size({"width": 390, "height": 844})
        page.wait_for_selector("#output.compact-mode > #compact-live")
        assert page.get_attribute("#compact-btn", "aria-checked") == "true"

        # Words that show a picture are one line, with the paragraph of
        # the picture under it and the other paragraph left to the line.
        page.evaluate(_SAY_WITH_PICTURE_JS)
        page.wait_for_selector("#output > .llm-panel.compact-line.collapsed img", state="attached")
        assert page.evaluate(_PARAGRAPHS_JS) == [
            ["The page looks right.", False, False],
            ["", True, True],
        ]
    finally:
        context.close()


# Send the task on screen the events given, as the daemon does.
_SEND_JS = """events => {
  const tabId = window._testApi.getActiveTabId();
  for (const data of events)
    window.dispatchEvent(new MessageEvent('message', {data: Object.assign({tabId}, data)}));
}"""

_START = [
    {"type": "status", "running": True, "startTs": 0},
    {"type": "setTaskText", "text": "Convert the files"},
    {"type": "clear", "chat_id": "chat-lines"},
]


def _call(name: str, **args: object) -> tuple[list[dict], list[dict]]:
    """The events that open the tool call *name* and the ones that end it."""
    return (
        [{"type": "tool_call", "name": name, **args}],
        [{"type": "tool_result", "name": name, "content": "done"}],
    )


# What a step says goes on like this: several lines of it, were it not cut to one.
_ON = " and so on, at a length no single line holds" * 8
_PATH = "/w/notes" + _ON.replace(" ", "/")
# A tool's name that a line may be broken in, and that is wider than a phone's line.
_LONG_NAME = "mcp__github-enterprise-server__create-or-update-file-contents-in-repository"

# Every kind of step of a running task, by how its line starts: the
# events that make it the current event, and the ones that end it.
# (Words said right after thoughts join their panel: a call stands
# between the two here.)
_STEPS: dict[str, tuple[list[dict], list[dict]]] = {
    "Prompt": ([{"type": "prompt", "text": "Convert the files" + _ON}], []),
    "System Prompt": ([{"type": "system_prompt", "text": "You are an agent" + _ON}], []),
    "Thinking I should": (
        [{"type": "thinking_start"}, {"type": "thinking_delta", "text": "I should look" + _ON}],
        [{"type": "thinking_end"}],
    ),
    "Bash": _call("Bash", command="ls -la", description="List the files" + _ON),
    "Thinking The files": (
        [{"type": "text_delta", "text": "The files are converted" + _ON}], [{"type": "text_end"}],
    ),
    "Read": _call("Read", path=_PATH),
    "Edit": _call("Edit", path=_PATH, old_string="a", new_string="b"),
    "run_agent": _call("run_agent", description="Review" + _ON, extras={"task": "Review"}),
    "run_parallel": _call("run_parallel", description="Audit" + _ON, extras={"tasks": '["a"]'}),
    _LONG_NAME[:50]: _call(_LONG_NAME, content="The notes" + _ON),
    "summary": _call("summary", description="Read the files and converted two" + _ON),
    "Question": _call("ask_user_question", extras={"question": "Which one" + _ON}),
    "compiling": ([{"type": "system_output", "text": "compiling the sources" + _ON}], []),
    "Note:": ([{"type": "notice", "text": "The model was changed" + _ON}], []),
    "Warning:": ([{"type": "warning", "text": "The budget is nearly used" + _ON}], []),
    "Error:": ([{"type": "error", "text": "The tool failed" + _ON}], []),
    "Preparing": ([{"type": "worktree_progress", "message": "Preparing" + _ON}], []),
    "Committed": (
        [{"type": "autocommit_done", "success": True, "message": "Committed 2 files" + _ON}], [],
    ),
}

# What a commit that went through says is green: the colour is its news.
_STATE_COLOURED = {"Committed"}

# The rows of a transcript that fold to a line, but the user's bubbles.
_FOLDING = ".collapsible:not(.user-msg, .task-panel)"

# The lines of the compact view's own: the Trajectory line and the Timeline line.
_OWN_LINES = ".trajectory, .compact-timeline"

# How lines in *root* read, by what each says (its parts a space
# apart): the box and the font of the line (a panel's header, or the
# row itself where it has none), the weight and colour of its title (a
# tool's name, or the header's own text) and of what follows it in
# sight (every part of the header after the title that takes room, or
# the row itself), and its chevron.  Which lines: with no *rows*, the
# line of the current event alone; else the children of *root* that
# match the selector *rows*, each folded by its header first.
_LINES_JS = """([root, rows]) => {
  const weightAndColour = el => {
    const s = getComputedStyle(el);
    return s.fontWeight + ' | ' + s.color;
  };
  const look = row => {
    const hdr = row.querySelector(':scope > .collapse-header');
    const line = hdr || row;
    const first = hdr && hdr.firstElementChild;
    const name = first && !first.classList.contains('collapse-preview') ? first : null;
    const after = hdr
      ? Array.from(hdr.children).filter(
          el => el !== name && el.getBoundingClientRect().width > 0)
      : [row];
    const rest = Array.from(new Set(after.map(weightAndColour)));
    const s = getComputedStyle(line), rs = getComputedStyle(row);
    const chevron = hdr && getComputedStyle(hdr, '::after');
    return {
      line: [s.fontFamily, s.fontSize, s.lineHeight, s.padding, rs.margin,
             Math.round(line.getBoundingClientRect().height * 10) / 10].join(' | '),
      title: hdr && weightAndColour(name || hdr),
      rest: rest.length ? rest.join(' / ') : null,
      chevron: chevron && [chevron.width, chevron.height, chevron.backgroundColor].join(' | '),
    };
  };
  const says = line => Array.from(line.childNodes, node => node.textContent.trim())
    .filter(Boolean).join(' ').slice(0, 60);
  const all = Array.from(document.querySelector(root).children);
  const picked = rows ? all.filter(el => el.matches(rows)) : all.filter(el =>
    el.getClientRects().length &&
    !el.matches('.task-panel, .trajectory, .compact-timeline, #compact-live')).slice(-1);
  const out = {};
  for (const row of picked) {
    const hdr = row.querySelector(':scope > .collapse-header');
    if (rows && !row.classList.contains('collapsed')) hdr.click();
    out[says(hdr || row)] = look(row);
  }
  return out;
}"""


def _settled(page) -> None:
    """Wait until no panel slides into place any more (``fadeIn``)."""
    page.wait_for_function(
        "() => !document.getAnimations().some("
        "a => a.animationName === 'fadeIn' && a.playState === 'running')"
    )


def _line(looks: dict[str, dict], starts: str) -> dict:
    """The look of the one line of *looks* that starts with *starts*."""
    (look,) = (look for name, look in looks.items() if name.startswith(starts))
    return look


_TASK_STEPS = "#output > .trajectory > .trajectory-sub"


def _folded_steps(page) -> dict[str, dict]:
    """How the steps of the finished task on screen read, each folded: the ones its
    Trajectory panel shows and, its summary opened, the ones the summary recounts."""
    looks: dict[str, dict] = page.evaluate(_LINES_JS, [_TASK_STEPS, _FOLDING])
    page.click(f"{_TASK_STEPS} > .tc-summary > .collapse-header")
    recounted = f"{_TASK_STEPS} > .tc-summary > .summary-sub"
    looks.update(page.evaluate(_LINES_JS, [recounted, _FOLDING]))
    return looks


def _assert_same_look(looks: dict[str, dict], bash: dict) -> None:
    """Every line of *looks* reads as the Bash line *bash* does."""
    for name, look in looks.items():
        assert look["line"] == bash["line"], (name, look, bash)
        if look["title"] is not None:
            assert look["title"] == bash["title"], (name, look, bash)
        if look["rest"] is not None and name.split()[0] not in _STATE_COLOURED:
            assert look["rest"] == bash["rest"], (name, look, bash)
        if look["chevron"] is not None:
            assert look["chevron"] == bash["chevron"], (name, look, bash)


def test_every_step_reads_as_the_same_line(browser, harness):
    context, page, _ = _open(browser, harness, viewport={"width": 1200, "height": 900})
    try:
        page.evaluate("() => document.getElementById('compact-btn').click()")
        page.evaluate(_SEND_JS, _START)
        looks: dict[str, dict] = {}
        for starts, (opening, ending) in _STEPS.items():
            page.evaluate(_SEND_JS, opening)
            page.wait_for_function(
                "([js, starts]) => Object.keys(eval(js)(['#output', '']))[0].startsWith(starts)",
                arg=[f"({_LINES_JS})", starts],
            )
            _settled(page)
            looks.update(page.evaluate(_LINES_JS, ["#output", ""]))
            page.evaluate(_SEND_JS, ending)
        assert len(looks) == len(_STEPS), looks
        looks.update(page.evaluate(_LINES_JS, ["#output", _OWN_LINES]))
        assert {name.split()[0] for name in looks} >= {"Trajectory", "Timeline"}, looks

        bash = _line(looks, "Bash List the files")
        # A name at the medium weight in one colour, what follows it at
        # the regular weight in another, and a chevron to open it by.
        (name_weight, name_colour), (rest_weight, rest_colour) = (
            bash[part].split(" | ") for part in ("title", "rest")
        )
        assert (name_weight, rest_weight) == ("500", "400") and name_colour != rest_colour, bash
        assert bash["chevron"] is not None, bash
        _assert_same_look(looks, bash)
        # A row with no header to fold to has no chevron, and says all in the one weight.
        assert _line(looks, "compiling the sources")["chevron"] is None, looks
        assert _line(looks, "Committed 2 files")["rest"] not in (None, bash["rest"]), looks

        # The task ends: its steps fold into the Trajectory panel, where
        # each still reads as the same line once the panel is opened.
        page.evaluate(_SEND_JS, [
            {"type": "ask_answer", "question": "How far" + _ON, "text": f"<p>Half{_ON}</p>",
             "success": True},
            {"type": "result", "summary": "<p>done</p>", "success": True},
            {"type": "task_done"},
            {"type": "status", "running": False},
        ])
        page.wait_for_selector("#output > .trajectory.collapsed")
        page.click("#output > .trajectory > .collapse-header")
        _settled(page)
        folded = _folded_steps(page)
        assert {name.split()[0] for name in folded} >= {
            "Prompt", "System", "Thinking", "Bash", "Read", "Edit", "run_agent",
            "run_parallel", "summary", "Question", "Answer", _LONG_NAME[:60],
        }, folded
        _assert_same_look(folded, bash)

        # A phone's line is narrower than the long name: the name is cut
        # where the line ends, and each step is still the one line.
        page.set_viewport_size({"width": 390, "height": 844})
        page.wait_for_function("() => window.innerWidth === 390")
        narrow = _folded_steps(page)
        assert narrow.keys() == folded.keys(), narrow
        _assert_same_look(narrow, _line(narrow, "Bash List the files"))
    finally:
        context.close()


# A running task that tells its id (as each event of the daemon's does)
# and calls a tool.
_RUN_NAMED_TASK = [
    *_START,
    {"type": "prompt", "text": "Audit the parser"},
]

# The Timeline line of the transcript on screen: its box, its header's
# and its chart's, the Live card's, how wide the chart is as drawn and
# as shown, whether its part scrolls sideways and the page does, and
# whether the transcript is at its end.
_TIMELINE_JS = """() => {
  const O = document.getElementById('output');
  const box = el => {
    const r = el.getBoundingClientRect();
    return {top: r.top, bottom: r.bottom, left: r.left, right: r.right,
            width: r.width, height: r.height};
  };
  const line = O.querySelector(':scope > .compact-timeline');
  const img = line.querySelector('img');
  const body = line.querySelector('.compact-timeline-b');
  return {
    before: line.previousElementSibling.className,
    after: line.nextElementSibling.id,
    expanded: line.firstElementChild.getAttribute('aria-expanded'),
    line: box(line), header: box(line.firstElementChild), body: box(body),
    card: box(document.getElementById('compact-live')), output: box(O),
    chart: img && img.getClientRects().length ? box(img) : null,
    drawn: img ? img.naturalWidth : 0,
    scrolls: body.scrollWidth > body.clientWidth,
    pageScrolls: document.documentElement.scrollWidth > window.innerWidth,
    atEnd: O.scrollTop + O.clientHeight >= O.scrollHeight - 1,
  };
}"""

_CHART_DECODED_JS = """() => {
  const img = document.querySelector('#output > .compact-timeline img');
  return !!img && img.complete && img.naturalWidth > 0;
}"""


def test_the_timeline_line_opens_to_the_chart_the_daemon_draws(browser, harness):
    # A task of the daemon's history that still runs, with three sub-agents.
    minute = 60_000
    start = int(time.time() * 1000) - 30 * minute
    task_id = persist_task("Audit the parser", startTs=start, endTs=0)
    for at, text in enumerate(("Audit section 1", "Audit section 2", "Fix what they found")):
        persist_task(
            text, result="ok", success=True, parent_task_id=task_id,
            startTs=start + at * minute, endTs=start + (at + 5) * minute,
        )
    context, page, sent = _open(browser, harness, viewport={"width": 1200, "height": 900})
    try:
        page.evaluate("() => document.getElementById('compact-btn').click()")
        page.evaluate(_SEND_JS, _RUN_NAMED_TASK)
        page.evaluate(_SEND_JS, [
            {"type": "tool_call", "name": "Read", "path": "/w/parser.py", "taskId": task_id},
        ])
        page.wait_for_selector("#output.compact-mode > .compact-timeline.collapsed")
        _settled(page)
        folded = page.evaluate(_TIMELINE_JS)
        # Folded: one line between the call that runs and the Live card.
        assert "tc" in folded["before"].split() and folded["after"] == "compact-live", folded
        assert folded["expanded"] == "false" and folded["chart"] is None, folded
        assert folded["line"]["height"] == folded["header"]["height"] < 30, folded
        assert not [frame for frame in sent if frame.get("type") == "getTaskTimeline"]

        # Opened, it shows the chart the daemon drew of that task: a
        # picture the browser decoded, inside the line, above the card,
        # with the transcript still at its end.
        page.click("#output > .compact-timeline > .collapse-header")
        page.wait_for_function(_CHART_DECODED_JS)
        opened = page.evaluate(_TIMELINE_JS)
        asked = [frame for frame in sent if frame.get("type") == "getTaskTimeline"]
        assert [frame["taskId"] for frame in asked] == [task_id], asked
        assert opened["expanded"] == "true" and opened["drawn"] > 900, opened
        chart, line, body = opened["chart"], opened["line"], opened["body"]
        assert 640 <= chart["width"] <= 1000 and chart["height"] > 100, opened
        assert body["left"] <= chart["left"] and chart["right"] <= body["right"], opened
        assert line["top"] <= chart["top"] and chart["bottom"] <= line["bottom"], opened
        assert opened["card"]["top"] >= line["bottom"], opened
        assert not opened["scrolls"] and not opened["pageScrolls"] and opened["atEnd"], opened

        # A phone shows the chart no narrower than it reads: its part
        # of the line scrolls sideways, the page does not.
        page.set_viewport_size({"width": 390, "height": 844})
        page.wait_for_function("() => window.innerWidth === 390")
        phone = page.evaluate(_TIMELINE_JS)
        assert phone["chart"]["width"] == 640, phone
        assert phone["scrolls"] and not phone["pageScrolls"], phone
        assert phone["line"]["right"] <= 390, phone

        # Folded again, it is its one line.
        page.click("#output > .compact-timeline > .collapse-header")
        again = page.evaluate(_TIMELINE_JS)
        assert again["expanded"] == "false" and again["chart"] is None, again
        assert again["line"]["height"] == again["header"]["height"] < 30, again
    finally:
        context.close()


# Ask the daemon for the chart of a task as the Timeline line does,
# under a token of the caller's.
_ASK_FOR_CHART_JS = """([taskId, token]) =>
  window.acquireTransport().postMessage({type: 'getTaskTimeline', taskId, token})"""

# Keep the token of every answer about a chart, in the order the page gets them.
_KEEP_CHART_ANSWERS_JS = """() => {
  window.__chartAnswers = [];
  window.addEventListener('message', ({data}) => {
    if (data && data.type === 'taskTimeline') window.__chartAnswers.push(data.token);
  });
}"""


def _answers(token: str, frame_locals: dict) -> bool:
    """Whether the daemon is about to send the answer to the request *token*."""
    answered: bool = frame_locals["reply"].get("token") == token
    return answered


@pytest.mark.parametrize("lookalike", ["unasked!-1", "timeline-01"])
def test_an_answer_that_only_looks_like_the_first_requests_does_not_take_its_turn(
    browser, harness, lookalike,
):
    """The daemon answers a request the line never made, whose token ends as its first one's.

    That answer says the task has no sub-agent, and the daemon is held
    as it sends it.  By the time it is let go the task has a sub-agent
    and the line, opened, has asked for the chart: the page gets the
    other answer first and the line still shows the chart, the answer
    to its own request (the next one is half a minute away).
    """
    start = int(time.time() * 1000) - 30 * 60_000
    task_id = persist_task("Audit the parser", startTs=start, endTs=0)
    context, page, sent = _open(browser, harness, viewport={"width": 1200, "height": 900})
    try:
        page.evaluate("() => document.getElementById('compact-btn').click()")
        page.evaluate(_SEND_JS, _RUN_NAMED_TASK)
        page.evaluate(_SEND_JS, [
            {"type": "tool_call", "name": "Read", "path": "/w/parser.py", "taskId": task_id},
        ])
        page.wait_for_selector("#output.compact-mode > .compact-timeline.collapsed")
        page.evaluate(_KEEP_CHART_ANSWERS_JS)
        sending = Pause(RemoteAccessServer._reply_direct.__code__, partial(_answers, lookalike))
        with sending:
            page.evaluate(_ASK_FOR_CHART_JS, [task_id, lookalike])
            assert sending.paused.wait(30), "the daemon never answered the request"
            persist_task(
                "Audit section 1", result="ok", success=True, parent_task_id=task_id,
                startTs=start, endTs=start + 60_000,
            )
            # The click sends the line's request, which the held daemon reads later.
            page.click("#output > .compact-timeline > .collapse-header")
        page.wait_for_function(_CHART_DECODED_JS, timeout=20_000)
        assert page.evaluate("() => window.__chartAnswers") == [lookalike, "timeline-1"]
        asked = [frame["token"] for frame in sent if frame.get("type") == "getTaskTimeline"]
        assert asked == [lookalike, "timeline-1"], asked
    finally:
        context.close()
