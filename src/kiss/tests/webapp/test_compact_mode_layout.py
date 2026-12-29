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

* The Live card stands under the task's text and the lines of the
  chat, above the line of the task's Trajectory panel, which the line
  of the current event follows, in a desktop window and on a phone.
  A transcript taller than the chat rests at its end, where the
  task's newest step is in sight.
* While the answer to the reader's last ``/ask`` is shown, the
  transcript is a column: the answer reads whole between the lines of
  the chat and the Live card, though it stands among the events,
  which follow the card, and every part keeps the left edge, the
  width and the height it has as a block.  With no answer to show the
  transcript is the block it is without the mode.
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
* The lines of the chat stand between the task's text and the Live
  card, each one line until it is opened: Task Info,
  Timeline and, once the task has made a picture, Artifacts.  Task Info
  opens to the list of the task's figures and settings.  Artifacts
  opens to the task's pictures, oldest first, each over the line that
  says what made it, none wider than the window.  The lines stay in
  the transcript, after the Trajectory panel, when the task is over.
* The Timeline line opens to the chart the daemon draws of the task's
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

from kiss.agents.sorcar.persistence import _load_chat_events_by_task_id
from kiss.server import lazy_replay
from kiss.server.server import _lazy_piece_events
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.agents.seas.conftest import persist_task
from kiss.tests.conftest import (
    compact_mode_off,
    goto_retrying_network_change,
    mark_version_seen,
)
from kiss.tests.server.pause import Pause
from kiss.tests.server.test_explorer_scm_commands import (
    harness,  # noqa: F401  (module fixture used by param name)
)
from kiss.tests.webapp.test_content_tab_editing import _dismiss_toasts
from kiss.tests.webapp.test_history_filter_menu import _after_page_timers
from kiss.tests.webapp.test_phone_machine_dropdown import _IPHONE_UA
from kiss.tests.webapp.test_workspace_sections import (
    browser,  # noqa: F401  (module fixture used by param name)
)

# A task that runs in the chat on screen, as the daemon tells of one:
# its start, a call, the answer to an `/ask` (when asked for), another
# call, and a screenshot call whose result shows the picture given.
# With the answer, the task starts with the output and the picture of
# a call the page never had (a transcript loaded in pieces leaves
# calls out): they stand in the transcript by themselves, in no panel
# of an event.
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
  if (answered)
    send({type: 'tool_result', content: 'output of a lost call', is_error: false,
          images: [{path: '/w/lost.png', mime: 'image/png', b64: png}], tabId});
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
    : el.classList.contains('task-info') ? 'info'
    : el.classList.contains('compact-timeline') ? 'timeline'
    : el.classList.contains('compact-artifacts') ? 'artifacts'
    : el.classList.contains('ask-answer') ? 'answer'
    : el.classList.contains('llm-panel') ? 'thinking'
    : el.classList.contains('bash-panel') ? 'output'
    : el.classList.contains('tr-images') ? 'pictures'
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

# Where the chat rests: whether its transcript is taller than its box
# and at its end, the box, and the last part of the transcript that is
# laid out, with whether it is a step of the task.
_CHAT_END_JS = """() => {
  const O = document.getElementById('output');
  const box = el => {
    const r = el.getBoundingClientRect();
    return {top: r.top, bottom: r.bottom};
  };
  const last = Array.from(O.children).filter(el => el.getClientRects().length).pop();
  return {
    taller: O.scrollHeight > O.clientHeight,
    atEnd: O.scrollTop + O.clientHeight >= O.scrollHeight - 1,
    chat: box(O),
    last: Object.assign({step: last.matches('.ev, .llm-panel')}, box(last)),
  };
}"""


# Count the daemon's messages by their type, as the page hears them
# from its first script on.
_COUNT_HEARD_JS = """
window.__heard = {};
window.addEventListener('message', ({data}) => {
  if (data && data.type) window.__heard[data.type] = (window.__heard[data.type] || 0) + 1;
});
"""


def _picture(width: int = 320, height: int = 200) -> str:
    """A PNG of *width* x *height* pixels, base64-encoded."""
    out = io.BytesIO()
    Image.new("RGB", (width, height), (40, 90, 160)).save(out, "PNG")
    return base64.b64encode(out.getvalue()).decode("ascii")


def _open(browser, harness, stored_off=True, **context_kwargs):
    """The remote page, booted, in a context of its own; returns
    ``(context, page, sent)`` where *sent* holds the frames the page
    sends the daemon.  The browser has compact mode stored off, as one
    that turned it off before; with *stored_off* false it has stored
    nothing, and the mode is on.  A failure on the way closes the
    context (its page and the page's WebSocket) before it propagates."""
    context = browser.new_context(ignore_https_errors=True, **context_kwargs)
    try:
        mark_version_seen(context)
        if stored_off:
            compact_mode_off(context)
        context.add_init_script(_COUNT_HEARD_JS)
        page = context.new_page()
        sent: list[dict] = []

        def _on_ws(ws) -> None:
            ws.on("framesent", lambda payload: sent.append(json.loads(payload)))

        page.on("websocket", _on_ws)
        goto_retrying_network_change(page, harness.base_url + "/")
        page.wait_for_selector("#input-drawer-btn", state="visible", timeout=30000)
        _dismiss_toasts(page)
    except BaseException:
        context.close()
        raise
    return context, page, sent


def _composer_asks_no_more(page) -> None:
    """Wait until the composer has stopped asking for the keyboard.

    The daemon answers a page's ``ready`` with ``focusInput``, which puts
    the keyboard into the composer at once and again 100 and 300 ms later
    (``focusInputWithRetry`` in ``media/main.js``); the later two leave it
    in a box that is typed into, not on a header.  So the request is
    waited for, and after it a 350 ms timer of the page's own.
    """
    page.wait_for_function("() => window.__heard.focusInput > 0", timeout=30000)
    _after_page_timers(page, 350)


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


def _assert_stacked(laid_out: list[dict]) -> None:
    """Each part of *laid_out* starts where the part above it ends, or
    lower: none covers another."""
    for above, below in zip(laid_out, laid_out[1:]):
        assert below["top"] >= above["bottom"], (above, below)


def _polls(sent: list[dict]) -> list[dict]:
    """The requests for the task update among the frames *sent*."""
    return [frame for frame in sent if frame.get("type") == "getTaskUpdate"]


def _assert_picture_and_refresh(shot: dict, call: dict, width: int, finger: bool = False) -> None:
    """The picture stands whole under the call's one line (under a
    *finger* a row 44px high), inside the call and the window; the
    refresh button, 20px square, ends the card's head after the time
    line."""
    line, picture = shot["line"], shot["picture"]
    assert line["height"] == 44 if finger else line["height"] < 30, shot
    assert picture["width"] > 300 and picture["height"] > 190, shot
    assert line["bottom"] <= picture["top"] and picture["bottom"] <= call["bottom"], shot
    assert 0 <= picture["left"] and picture["right"] <= width, shot
    head, when, refresh = shot["head"], shot["when"], shot["refresh"]
    assert refresh["width"] == refresh["height"] == 20, shot
    assert refresh["right"] == pytest.approx(head["right"], abs=0.5), shot
    assert refresh["left"] > when["right"], shot
    assert head["top"] <= refresh["top"] and refresh["bottom"] <= head["bottom"], shot


def test_the_card_stands_above_the_trajectory_line_and_the_answer_above_the_card(browser, harness):
    context, page, sent = _open(browser, harness, viewport={"width": 1200, "height": 900})
    try:
        page.evaluate(_RUN_TASK_JS, [_picture(), True])
        assert page.locator("#compact-live").count() == 0, "off until the menu line turns it on"
        page.evaluate("() => document.getElementById('compact-btn').click()")
        _rows_at_rest(page)
        shot = _layout(page)
        assert shot["checked"] == "true" and shot["display"] == "flex", shot
        laid_out, block = shot["laidOut"], shot["block"]
        # Under the task's text stand the lines of the chat (Task
        # Info, Timeline and, the task having made a picture,
        # Artifacts), then the Live card, the Trajectory line and the
        # line of the current event, each under the one before it.
        # The answer was given before the second call: as a block it
        # stands there, among the events; the column shows it between
        # the lines of the chat and the card.  The output and the
        # picture of the lost call are no event panels, and stay
        # under the card with the events all the same.
        lines = ["info", "timeline", "artifacts"]
        lost = ["output", "pictures"]
        assert _parts(block) == [
            "task", *lines, "card", "trajectory", *lost, "answer", "call", "thinking",
        ]
        assert _parts(laid_out) == [
            "task", *lines, "answer", "card", "trajectory", *lost, "call", "thinking",
        ]
        _assert_stacked(laid_out)

        assert _sizes(laid_out) == _sizes(block), shot
        # As far from the card as an open panel is in a block.
        answer, card = laid_out[4], laid_out[5]
        assert card["top"] - answer["bottom"] == pytest.approx(10, abs=0.5), shot
        _assert_picture_and_refresh(shot, laid_out[9], 1200)

        # The refresh button asks the daemon to write the report now.
        # The page's own five-second poll asks with refresh false, so
        # only a new request that asks for the refresh is the click's.
        asked = len(_polls(sent))
        page.click("#compact-live .compact-live-refresh")
        for _ in range(40):
            if any(p.get("refresh") is True for p in _polls(sent)[asked:]):
                break
            page.wait_for_timeout(250)
        polls = _polls(sent)
        assert any(p.get("refresh") is True for p in polls[asked:]), polls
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
        # the mode, the card above the Trajectory line, which the line
        # of the current event follows.
        assert shot["display"] == "block", shot
        assert _parts(shot["laidOut"]) == [
            "task", "info", "timeline", "artifacts", "card", "trajectory", "call", "thinking",
        ]
        _assert_stacked(shot["laidOut"])
        assert _sizes(shot["laidOut"]) == _sizes(shot["block"]), shot
        assert [p["top"] for p in shot["laidOut"]] == [p["top"] for p in shot["block"]], shot
        _assert_picture_and_refresh(shot, shot["laidOut"][6], 390, finger=True)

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

        # With the Task Info line open, in a window 480px high, the
        # transcript is taller than the chat, which still follows its
        # end: the task's next step arrives there, in sight, after the
        # card.  The line is opened once it shows the daemon's folder,
        # as the daemon answers the page that opened (this task states
        # no settings of its own): the path takes lines of its own, and
        # the page takes no chat to its end for rows painted anew.
        page.wait_for_function(
            "document.getElementById('meta-workdir').textContent.length > 1", timeout=30000,
        )
        page.click("#output > #task-info > .collapse-header")
        page.set_viewport_size({"width": 390, "height": 480})
        page.wait_for_function("() => window.innerHeight === 480")
        step = [event for events in _call("Read", path="/w/next.txt") for event in events]
        page.evaluate(_SEND_JS, step)
        _settled(page)
        _chat_at_rest(page)
        rests = page.evaluate(_CHAT_END_JS)
        assert rests["taller"] and rests["atEnd"], rests
        chat, last = rests["chat"], rests["last"]
        assert last["step"], rests
        assert chat["top"] <= last["top"] and last["bottom"] <= chat["bottom"], rests

        # A message sent with a picture and a file is one line as well,
        # with its picture under it and the file's chip left to the line.
        page.evaluate(_SEND_JS, [{
            "type": "prompt", "steer": True, "text": "Use this one",
            "images": [{"path": "/w/mine.png", "mime": "image/png", "b64": _picture()}],
            "files": [{"name": "notes.txt", "mime": "text/plain"}],
        }])
        sent = "#output > .user-msg.compact-line.collapsed > .sent-files"
        page.wait_for_selector(sent + " .tr-img")
        assert not page.is_visible(sent + " > .file-chip")
        assert not page.is_visible("#output > .user-msg.compact-line > .task-panel-text")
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

# The lines of the compact view's own: the Trajectory line and the
# lines of the chat (Task Info, Timeline).
_OWN_LINES = ".trajectory, .chat-line"

# How lines in *root* read, by what each says (its parts a space
# apart): the box and the font of the line (a panel's header, or the
# row itself where it has none) and how far the row keeps its line
# from the line of a row like it (a step of the activity rail keeps
# that distance inside its box, as padding the rail runs through; the
# other rows outside theirs, as margins that collapse), the weight
# and colour of its title (a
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
    const apart = Math.max(parseFloat(rs.marginTop), parseFloat(rs.marginBottom)) +
      (hdr ? parseFloat(rs.paddingTop) + parseFloat(rs.paddingBottom) : 0);
    return {
      line: [s.fontFamily, s.fontSize, s.lineHeight, s.padding, apart,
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
    !el.matches('.task-panel, .trajectory, .chat-line, #compact-live')).slice(-1);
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


def _rows_at_rest(page) -> None:
    """Wait until the rows of the transcript stand where the layout has them: the
    end of a task takes them there in steps (``settleChatRows`` of main.js: a row
    that stays glides to its new place, a row new to the view fades in)."""
    page.wait_for_function(
        "() => Array.from(document.getElementById('output').children)"
        ".every(row => !row.getAnimations().length)"
    )


def _chat_at_rest(page) -> None:
    """Wait until the chat is drawn in the box it rests in.

    A phone's chat eases its bottom padding to the length a new layout gives it
    (the transition of ``#output`` in main.css, 0.26 s), and the page puts a chat
    that follows its end back there in every frame of that (``onChatResize`` of
    main.js, a ResizeObserver).  Between two frames the chat is not where the next
    one draws it: a script reads the padding of the frame to come, as the browser's
    animation clock runs on for scripts, over the offset of the frame before.  So
    the transition is waited for, and the frames that draw its end.
    """
    page.wait_for_function("() => !document.getElementById('output').getAnimations().length")
    page.evaluate(_DRAWN_AGAIN_JS)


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
        assert {name.split()[0] for name in looks} >= {"Trajectory", "Task", "Timeline"}, looks

        bash = _line(looks, "Bash List the files")
        # A name at the semibold weight in one colour, what follows it at
        # the regular weight in another, and a chevron to open it by.
        (name_weight, name_colour), (rest_weight, rest_colour) = (
            bash[part].split(" | ") for part in ("title", "rest")
        )
        assert (name_weight, rest_weight) == ("600", "400") and name_colour != rest_colour, bash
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
        # Folded: one line between the Task Info line and the Live card.
        assert "task-info" in folded["before"].split() and folded["after"] == "compact-live", folded
        assert folded["expanded"] == "false" and folded["chart"] is None, folded
        assert folded["line"]["height"] == folded["header"]["height"] < 30, folded
        assert not [frame for frame in sent if frame.get("type") == "getTaskTimeline"]

        # Opened, it shows the chart the daemon drew of that task: a
        # picture the browser decoded, inside the line, above the card,
        # with the transcript still at its end.  The card glides off
        # what the line opened to (``settleFold`` of main.js): it is
        # looked at where it rests.
        page.click("#output > .compact-timeline > .collapse-header")
        page.wait_for_function(_CHART_DECODED_JS)
        _rows_at_rest(page)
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


# What stands in the transcript on screen under the task's text, top
# to bottom: what each part is, its box and its first child's (a
# line's header), and whether a line of the chat is open.  Then the
# pictures the Artifacts line shows (the box of each and of its
# picture, how wide the picture is as drawn, whether the browser
# decoded it, whether it is at its full size, what the line under it
# says), the rows the Task Info line shows, the time each call of the
# transcript tells, whether the page scrolls sideways and whether the
# transcript is at its end.
_CHAT_LINES_JS = """() => {
  const O = document.getElementById('output');
  const box = el => {
    const r = el.getBoundingClientRect();
    return {top: r.top, bottom: r.bottom, left: r.left, right: r.right,
            width: r.width, height: r.height};
  };
  const name = el =>
    el.id === 'compact-live' ? 'card'
    : el.classList.contains('trajectory') ? 'trajectory'
    : el.classList.contains('task-info') ? 'info'
    : el.classList.contains('compact-timeline') ? 'timeline'
    : el.classList.contains('compact-artifacts') ? 'artifacts' : 'event';
  const parts = Array.from(O.children)
    .filter(el => el.getClientRects().length && !el.classList.contains('task-panel'))
    .map(el => ({
      name: name(el), box: box(el),
      header: el.firstElementChild ? box(el.firstElementChild) : null,
      open: el.classList.contains('chat-line') && !el.classList.contains('collapsed'),
    }));
  const pictures = Array.from(
    O.querySelectorAll(':scope > .compact-artifacts figure'), figure => {
      const img = figure.querySelector('img');
      return {
        box: box(figure), picture: box(img), drawn: img.naturalWidth,
        decoded: img.complete && img.naturalWidth > 0,
        full: img.classList.contains('tr-img-full'),
        says: figure.querySelector('figcaption').textContent,
      };
    });
  const rows = Array.from(O.querySelectorAll(':scope > .task-info .meta-item'))
    .filter(row => row.getClientRects().length)
    .map(row => Object.assign({says: row.textContent.trim()}, box(row)));
  return {
    parts, pictures, rows,
    times: Array.from(
      O.querySelectorAll('.tc > .panel-time > .panel-ts'), el => el.textContent),
    pageScrolls: document.documentElement.scrollWidth > window.innerWidth,
    atEnd: O.scrollTop + O.clientHeight >= O.scrollHeight - 1,
  };
}"""

# Count the pictures of the Artifacts line the browser has loaded, each
# once the page has heard of it as well: a picture's `load` comes down
# to it through the transcript, where the page listens, and then through
# the line, where this does.
_COUNT_ARTIFACT_LOADS_JS = """() => {
  window.__artifactLoads = 0;
  document.querySelector('#output > .compact-artifacts').addEventListener(
    'load', () => window.__artifactLoads++, true);
}"""

# The reader goes to the end of the chat, and the page has heard of it:
# a scroll is told with the next frame, before that frame's callbacks.
_READ_TO_THE_END_JS = """() => new Promise(done => {
  const chat = document.getElementById('output');
  chat.scrollTop = chat.scrollHeight;
  requestAnimationFrame(done);
})"""


def _names(parts: list[dict]) -> list[str]:
    return [part["name"] for part in parts]


def _picture_call(name: str, saved: str, png: str, ts: int, **args: object) -> list[dict]:
    """The events of a call of the tool *name*, made at *ts*, whose result shows
    the picture *png* of the file *saved*."""
    opening, ending = _call(name, ts=ts, **args)
    ending[0]["images"] = [{"path": saved, "mime": "image/png", "b64": png}]
    return [*opening, *ending]


def _assert_one_line_each(lines: list[dict], shot: dict) -> None:
    """The lines of the chat *lines* are folded, each as high as its header's one
    line, and all start at the same left edge and are equally wide."""
    for line in lines:
        assert not line["open"], shot
        assert line["box"]["height"] == line["header"]["height"] < 30, shot
        assert [line["box"][side] for side in ("left", "width")] == [
            lines[0]["box"][side] for side in ("left", "width")
        ], shot


def _assert_pictures_inside(shot: dict, line: dict, width: int) -> None:
    """Each picture the open Artifacts line *line* shows is decoded and stands
    whole in the line, under its header and inside a window *width* wide."""
    assert shot["pictures"], shot
    for shown in shot["pictures"]:
        figure, picture = shown["box"], shown["picture"]
        assert shown["decoded"], shot
        assert line["header"]["bottom"] <= picture["top"], shot
        assert picture["bottom"] <= figure["bottom"] <= line["box"]["bottom"], shot
        assert max(0, line["box"]["left"]) <= picture["left"], shot
        assert picture["right"] <= min(width, line["box"]["right"]), shot


def test_the_chat_lines_stand_before_the_card_and_stay_when_the_task_is_over(browser, harness):
    context, page, _ = _open(browser, harness, viewport={"width": 1200, "height": 900})
    try:
        page.evaluate("() => document.getElementById('compact-btn').click()")
        opening, ending = _call("Read", path="/w/page.html")
        page.evaluate(_SEND_JS, [
            *_START, {"type": "prompt", "text": "Check the page"}, *opening, *ending,
        ])
        page.wait_for_selector("#output.compact-mode > #compact-live")
        _settled(page)
        plain = page.evaluate(_CHAT_LINES_JS)
        # A task that has made no picture: the Task Info line and the
        # Timeline line, each one line, then the card, under the
        # task's text and above the Trajectory line and the event.
        assert _names(plain["parts"]) == ["info", "timeline", "card", "trajectory", "event"], plain
        _assert_stacked([part["box"] for part in plain["parts"]])
        _assert_one_line_each(plain["parts"][:2], plain)

        # Its first picture stands the Artifacts line, folded, between
        # the Timeline line and the card; a second one leaves it so.
        now = int(time.time() * 1000)
        page.evaluate(_SEND_JS, _picture_call(
            "screenshot", "/w/shots/login.png", _picture(640, 400), now,
            path="shots/login.png", description="The login form",
        ))
        page.wait_for_selector("#output > .compact-artifacts.collapsed")
        page.evaluate(_SEND_JS, _picture_call(
            "Bash", "/w/plot.png", _picture(240, 150), now + 60_000, command="python plot.py",
        ))
        _settled(page)
        folded = page.evaluate(_CHAT_LINES_JS)
        assert _names(folded["parts"])[:4] == ["info", "timeline", "artifacts", "card"], folded
        _assert_one_line_each(folded["parts"][:3], folded)
        assert folded["pictures"] == [] and folded["rows"] == [], folded

        # Opened, it shows the task's pictures, oldest first, one under
        # the other: each decoded, at the capped height, over the line
        # that says what made it, the file and the time of the call.
        # The card stands after the line, the transcript at its end:
        # a picture has its size once it is loaded, which the page is
        # told a moment after the click, and the card is looked at
        # once it has glided off the pictures (``settleFold``).
        page.evaluate(_COUNT_ARTIFACT_LOADS_JS)
        page.click("#output > .compact-artifacts > .collapse-header")
        page.wait_for_function("() => window.__artifactLoads === 2")
        _rows_at_rest(page)
        opened = page.evaluate(_CHAT_LINES_JS)
        login, plot = opened["pictures"]
        first_time, second_time = opened["times"]
        assert [login["drawn"], plot["drawn"]] == [640, 240], opened
        assert login["says"] == f"The login form \u00b7 login.png \u00b7 {first_time}", opened
        assert plot["says"] == f"Bash \u00b7 plot.png \u00b7 {second_time}", opened
        artifacts, card = opened["parts"][2:4]
        assert artifacts["name"] == "artifacts" and artifacts["open"], opened
        assert login["box"]["bottom"] <= plot["box"]["top"], opened
        assert 250 < login["picture"]["height"] <= 262, opened
        _assert_pictures_inside(opened, artifacts, 1200)
        assert card["box"]["top"] >= artifacts["box"]["bottom"], opened
        assert not opened["pageScrolls"] and opened["atEnd"], opened

        # A click on a picture shows it at its full size, the next one
        # at the capped height again.
        page.click("#output > .compact-artifacts figure:first-child img")
        full = page.evaluate(_CHAT_LINES_JS)
        assert full["pictures"][0]["full"] and full["pictures"][0]["picture"]["height"] > 390, full
        _assert_pictures_inside(full, full["parts"][2], 1200)
        page.click("#output > .compact-artifacts figure:first-child img")
        assert not page.evaluate(_CHAT_LINES_JS)["pictures"][0]["full"]

        # A phone's line is narrower than the first picture: it is
        # shown no wider than the line, and the page does not scroll
        # sideways.
        page.set_viewport_size({"width": 390, "height": 844})
        page.wait_for_function("() => window.innerWidth === 390")
        phone = page.evaluate(_CHAT_LINES_JS)
        assert _names(phone["parts"])[:4] == ["info", "timeline", "artifacts", "card"], phone
        _assert_pictures_inside(phone, phone["parts"][2], 390)
        assert not phone["pageScrolls"], phone
        page.set_viewport_size({"width": 1200, "height": 900})
        page.wait_for_function("() => window.innerWidth === 1200")

        # The Task Info line opens to the list of the task's figures
        # and settings, inside the line and before the Timeline line.
        # The task's progress is the Live card's to tell in this mode.
        # The Timeline line glides off the list, and is looked at
        # where it rests.
        page.click("#output > #task-info > .collapse-header")
        _rows_at_rest(page)
        listed = page.evaluate(_CHAT_LINES_JS)
        info, timeline = listed["parts"][:2]
        assert info["name"] == "info" and info["open"], listed
        labels = [row["says"].split(":")[0] for row in listed["rows"]]
        assert labels[:4] == ["Tokens", "Cost", "Steps", "Time"] and "Task id" in labels, listed
        for row in listed["rows"]:
            assert info["header"]["bottom"] <= row["top"], listed
            assert row["bottom"] <= info["box"]["bottom"] <= timeline["box"]["top"], listed
        assert not page.is_visible("#meta-info")

        # The chat rested at its end with the first picture and the
        # Task Info line out of sight, so each click on them scrolled
        # the transcript up first.  A page that hears of such a scroll
        # before the click holds the chat where its reader went, and
        # leaves the transcript of a held chat unfolded when its task
        # ends, until it is off the screen (``foldTabTrajectory``).
        # The reader goes back to the end, where the chat follows it
        # again: the browser's scroll anchoring is off for such a chat.
        page.wait_for_function(
            "() => { const O = document.getElementById('output'); O.scrollTop = O.scrollHeight;"
            " return getComputedStyle(O).overflowAnchor === 'none'; }"
        )

        # The task ends: the view goes, and the card with it.  The
        # lines stay after the Trajectory panel as their reader left
        # them: the Task Info line open, the Timeline line folded, the
        # Artifacts line open over the task's pictures, which the
        # line stood anew loads again.  The reader is at the end of
        # the chat by then: a click above first scrolled what it
        # pressed into the view, and a page that hears of that scroll
        # before the click holds the chat there, as under a reader who
        # scrolled up, whose transcript keeps its shape when the task
        # ends (main.js: foldTabTrajectory).
        page.evaluate(_READ_TO_THE_END_JS)
        page.evaluate("() => { window.__artifactLoads = 0; }")
        page.evaluate(_SEND_JS, [
            {"type": "result", "summary": "<p>done</p>", "success": True},
            {"type": "task_done"},
            {"type": "status", "running": False},
        ])
        page.wait_for_selector("#output > .trajectory.collapsed")
        page.wait_for_selector("#compact-live", state="detached")
        page.wait_for_function("() => window.__artifactLoads === 2")
        _settled(page)
        _rows_at_rest(page)
        over = page.evaluate(_CHAT_LINES_JS)
        names = _names(over["parts"])
        assert "card" not in names, over
        at = names.index("trajectory")
        assert names[at + 1:at + 4] == ["info", "timeline", "artifacts"], over
        info, timeline, artifacts = over["parts"][at + 1:at + 4]
        assert info["open"] and artifacts["open"], over
        _assert_one_line_each([timeline], over)
        assert [row["says"].split(":")[0] for row in over["rows"]][:4] == labels[:4], over
        assert [shown["says"] for shown in over["pictures"]] == [login["says"], plot["says"]], over
        _assert_pictures_inside(over, artifacts, 1200)
        assert info["box"]["bottom"] <= timeline["box"]["top"], over
        assert timeline["box"]["bottom"] <= artifacts["box"]["top"], over
        assert not over["pageScrolls"], over

        # Folded, each is its one line again.
        page.click("#output > #task-info > .collapse-header")
        page.click("#output > .compact-artifacts > .collapse-header")
        again = page.evaluate(_CHAT_LINES_JS)
        _assert_one_line_each(again["parts"][at + 1:at + 4], again)
        assert again["rows"] == [] and again["pictures"] == [], again
    finally:
        context.close()


# What the reader holds in the lines of the chat: the line whose header
# the keyboard is on, what the Max budget row's box holds while the
# keyboard is in it, the text that is marked and what that row says;
# and how many steps the transcript shows after the lines.
_READER_HOLDS_JS = """() => {
  const el = document.activeElement;
  const line = el.closest('.chat-line');
  const info = document.getElementById('task-info');
  let steps = 0;
  for (let ev = info.nextElementSibling; ev; ev = ev.nextElementSibling)
    if (ev.classList.contains('tc')) steps++;
  return {
    header: line && el === line.firstElementChild
      ? ['task-info', 'compact-timeline'].find(name => line.classList.contains(name)) : null,
    box: el.classList.contains('meta-budget-box') ? el.value : null,
    marked: String(getSelection()),
    budget: document.getElementById('meta-max-budget').textContent,
    steps,
    order: Array.from(document.getElementById('output').children).slice(1, 4).map(part => part.id
      || ['task-info', 'compact-timeline'].find(name => part.classList.contains(name))),
  };
}"""


def test_the_lines_of_the_chat_stay_as_the_reader_holds_them(browser, harness):
    """The lines of the chat stand under the task's text, and an event
    that arrives leaves them as their reader holds them: the keyboard
    on a header, a text marked in a row, and the Max budget row's box
    with the keyboard in it and what was typed so far, which is taken
    for the amount when Enter says so and no earlier.  The box is as
    much its reader's while the mode's view goes, and comes, between
    two digits."""
    context, page, _ = _open(browser, harness, viewport={"width": 1200, "height": 900})
    try:
        page.evaluate("() => document.getElementById('compact-btn').click()")
        step = [event for events in _call("Read", path="/w/page.html") for event in events]
        page.evaluate(_SEND_JS, [*_START, {"type": "prompt", "text": "Check the page"}, *step])
        page.wait_for_selector("#output.compact-mode > #compact-live")
        _composer_asks_no_more(page)

        def held_after_a_step() -> dict:
            """What the reader holds once one more step stands after the lines."""
            steps = page.evaluate(_READER_HOLDS_JS)["steps"]
            page.evaluate(_SEND_JS, step)
            held: dict = page.evaluate(_READER_HOLDS_JS)
            assert held["steps"] == steps + 1, held
            assert held["order"] == ["task-info", "compact-timeline", "compact-live"], held
            return held

        # The keyboard on the header of the Timeline line, then on that
        # of the Task Info line, which Enter opens.
        page.focus("#output > .compact-timeline > .collapse-header")
        assert held_after_a_step()["header"] == "compact-timeline"
        page.focus("#output > #task-info > .collapse-header")
        page.keyboard.press("Enter")
        assert held_after_a_step()["header"] == "task-info"
        assert page.is_visible("#meta-task-id")

        # The text of a row, marked to be copied.
        page.evaluate(
            "() => getSelection().selectAllChildren(document.getElementById('meta-task-id'))"
        )
        marked = page.evaluate(_READER_HOLDS_JS)["marked"]
        assert marked and held_after_a_step()["marked"] == marked

        # An amount typed into the Max budget row's box, a step of the
        # task between its two digits.
        page.click("#meta-max-budget .meta-budget-value")
        page.keyboard.type("7")
        typing = held_after_a_step()
        assert [typing["box"], typing["budget"]] == ["7", ""], typing
        # The view goes and comes back, the line staying under the
        # task's text, with no press of the reader's: the page's own
        # click, as its first report makes it.
        for view in ("detached", "attached"):
            page.evaluate("() => document.getElementById('compact-btn').click()")
            page.wait_for_selector("#compact-live", state=view)
            moved = page.evaluate(_READER_HOLDS_JS)
            assert [moved["box"], moved["budget"]] == ["7", ""], (view, moved)
        page.keyboard.type("5")
        page.keyboard.press("Enter")
        taken = page.evaluate(_READER_HOLDS_JS)
        assert [taken["box"], taken["budget"]] == [None, "$75.00"], taken
    finally:
        context.close()


# Two frames on: the browser has drawn the page again, and told a box
# that is hidden since that the keyboard left it.
_DRAWN_AGAIN_JS = """() => new Promise(
  done => requestAnimationFrame(() => requestAnimationFrame(done)))"""


def _new_chat(page) -> str:
    """Open a chat as "+ New" does; return its tab once the daemon has
    answered for it and the composer asks for the keyboard no more."""
    answers = page.evaluate("() => window.__heard.showWelcome || 0")
    page.evaluate("() => { window._testApi.createNewTab(); }")
    page.wait_for_function("answers => window.__heard.showWelcome > answers", arg=answers)
    _after_page_timers(page, 350)
    tab: str = page.evaluate("() => window._testApi.getActiveTabId()")
    return tab


def _close_chats(harness) -> None:
    """Close the chats a test opened as "+ New" does, once its page is gone.

    The daemon keeps a user's chats for the user's next page (its tab
    registry).  The page of a later test would show one of them in the
    place of its own chat as soon as the daemon lists them, and what
    the test sent its own chat before that would be gone with it.
    """
    registry = harness.server._agent_server.tab_registry
    for row in registry.snapshot():
        registry.close_tab(row["tabId"])


def test_a_welcome_page_the_page_takes_away_takes_no_budget(browser, harness):
    """The Task Info line of a chat with no task heads the chat's
    welcome page, which the page takes off the screen on its own: the
    daemon's answer to a new chat lays it out anew, another chat comes
    on screen, the text of a run is on its way, a transcript is read
    back into the chat.  The reader of the Max budget row's box has
    not left it then: what the box holds is not taken for the chat's
    budget, and a welcome page that is back at once has the box as it
    was, the keyboard in it."""
    context, page, _ = _open(browser, harness, viewport={"width": 1200, "height": 900})
    try:
        page.wait_for_selector("#welcome > #task-info > .collapse-header")
        _composer_asks_no_more(page)
        chat = _new_chat(page)
        page.click("#welcome > #task-info > .collapse-header")
        at_rest = page.evaluate(_READER_HOLDS_JS)["budget"]
        assert at_rest.startswith("$"), at_rest

        # The daemon's answer to the new chat, late: 7 of 75 is typed.
        page.click("#meta-max-budget .meta-budget-value")
        page.keyboard.type("7")
        page.evaluate(_SEND_JS, [{"type": "showWelcome"}])
        held = page.evaluate(_READER_HOLDS_JS)
        assert [held["box"], held["budget"]] == ["7", ""], held
        assert page.is_visible("#welcome > #task-info .meta-budget-box")

        # Another chat comes on screen, and this one again: its row
        # says what it said before the box.
        _new_chat(page)
        page.evaluate("chat => window._testApi.switchToTab(chat)", chat)
        page.wait_for_selector("#welcome > #task-info .meta-budget-value")
        assert page.evaluate(_READER_HOLDS_JS)["budget"] == at_rest
        _after_page_timers(page, 350)

        # The text of a run is on its way, which hides the welcome
        # page: the box is not told to take the 7 it holds.
        page.click("#meta-max-budget .meta-budget-value")
        page.keyboard.type("7")
        page.evaluate(_SEND_JS, [{"type": "setTaskText", "text": "Convert the files"}])
        page.evaluate(_DRAWN_AGAIN_JS)
        assert page.evaluate(_READER_HOLDS_JS)["budget"] == ""
        assert page.evaluate("() => document.querySelector('.meta-budget-box').value") == "7"

        # A transcript read back into a chat takes the chat's welcome
        # page out, the line still at its head: nor is the box told so.
        _new_chat(page)
        page.click("#welcome > #task-info > .collapse-header")
        page.click("#meta-max-budget .meta-budget-value")
        page.keyboard.type("7")
        page.evaluate(_SEND_JS, [{"type": "task_events", "task_id": "no-text", "events": []}])
        page.evaluate(_DRAWN_AGAIN_JS)
        assert page.evaluate(_READER_HOLDS_JS)["budget"] == ""
        assert page.evaluate("() => document.querySelector('.meta-budget-box').value") == "7"
    finally:
        try:
            context.close()
        finally:
            _close_chats(harness)


def _budgets_sent(sent: list[dict]) -> list[float]:
    """The budgets the page asked the daemon to give a task, among the frames *sent*."""
    return [frame["maxBudget"] for frame in sent if frame.get("type") == "setTaskBudget"]


def test_a_run_that_starts_takes_no_budget_typed_so_far(browser, harness):
    """A run that starts in the chat on screen folds the open Task Info
    line of the task before it: the run's transcript, where the line
    stands folded, is yet to come.  The fold hides the Max budget row's
    box from a reader who has not left it, and a browser tells a hidden
    box that the keyboard left it.  What the box holds goes with the
    box: the row says what it said, and the first budget the run is
    sent is the one its reader types and Enter takes."""
    context, page, sent = _open(browser, harness, viewport={"width": 1200, "height": 900})
    try:
        _composer_asks_no_more(page)
        step = [event for events in _call("Read", path="/w/page.html") for event in events]
        page.evaluate(_SEND_JS, [
            *_START, {"type": "prompt", "text": "Check the page"}, *step,
            {"type": "result", "summary": "<p>done</p>", "success": True},
            {"type": "task_done"},
            {"type": "status", "running": False},
        ])
        page.wait_for_selector("#output > #task-info")
        _after_page_timers(page, 350)
        page.click("#output > #task-info > .collapse-header")
        at_rest = page.evaluate(_READER_HOLDS_JS)["budget"]
        assert at_rest.startswith("$"), at_rest

        # The run's start, as another window of the chat makes it, 7 of
        # 75 typed: the daemon tells it well before the transcript.
        page.click("#meta-max-budget .meta-budget-value")
        page.keyboard.type("7")
        page.evaluate(_SEND_JS, _START[:1])
        page.evaluate(_DRAWN_AGAIN_JS)
        folded = page.evaluate(_READER_HOLDS_JS)
        assert [folded["box"], folded["budget"]] == [None, at_rest], folded
        assert not page.is_visible("#meta-max-budget")

        # The run's transcript comes and the run states its settings:
        # an amount typed from here on is its budget.
        settings = {"task_id": "run-2", "chat_id": "chat-lines", "max_budget": 50}
        page.evaluate(_SEND_JS, [
            *_START[1:], {"type": "task_settings", "settings": settings, "taskId": "run-2"},
        ])
        page.click("#output > #task-info > .collapse-header")
        page.click("#meta-max-budget .meta-budget-value")
        page.keyboard.type("75")
        page.keyboard.press("Enter")
        for _ in range(40):
            if _budgets_sent(sent):
                break
            page.wait_for_timeout(250)
        assert _budgets_sent(sent) == [75], sent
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


# What the running transcript on screen holds: the event panels with
# something in them (the kind of each) and how many of those are marked
# folded, how many gone panels stand for the others and whether each
# of those is empty and out of sight, what the Trajectory line says
# and how many panels the line's own body holds.
_HELD_JS = """() => {
  const O = document.getElementById('output');
  const line = O.querySelector(':scope > .trajectory > .collapse-header');
  const own = ':scope > :not(.task-panel):not(.trajectory):not(.chat-line)';
  const gone = Array.from(O.querySelectorAll(':scope > [data-gone]'));
  return {
    panels: Array.from(
      O.querySelectorAll(own + ':not(#compact-live):not([data-gone])'), el =>
        el.classList.contains('tc') ? 'call'
        : el.classList.contains('llm-panel') ? 'thinking' : el.className),
    folded: O.querySelectorAll(':scope > .compact-folded:not([data-gone])').length,
    gone: gone.length,
    empty: gone.every(el => !el.firstChild && getComputedStyle(el).display === 'none'),
    line: line ? line.textContent : null,
    sub: O.querySelectorAll(':scope > .trajectory > .trajectory-sub > *').length,
  };
}"""

_TRAJECTORY_LINE = "#output > .trajectory > .collapse-header"


def _steps(count: int) -> list[dict]:
    """*count* Bash calls, each with its result."""
    events: list[dict] = [{"type": "prompt", "text": "Convert the files"}]
    for n in range(count):
        opening, ending = _call("Bash", command=f"convert f{n}.txt", description=f"step {n}")
        events += opening + ending
    return events


def _resumes(sent: list[dict]) -> list[dict]:
    """The requests for a task's transcript the page sent."""
    return [f for f in sent if f.get("type") == "resumeSession"]


def test_the_trajectory_line_holds_no_event_and_reads_them_from_the_daemon(browser, harness):
    """While the Trajectory line of a running task is folded, what the
    panels it stands for hold is not on the page: an empty element that
    is never shown keeps the place of each, so the transcript stays
    light however long the task runs and the line counts what it did.
    Opening the line has the daemon send the task again in full.  What
    the daemon sends a page in the mode that opens the task reads the
    same, and once the task ended its Trajectory panel asks likewise."""
    task_id = persist_task("Convert the files", _steps(12), startTs=0, endTs=0)
    stored = _load_chat_events_by_task_id(task_id)
    assert stored is not None
    chat = stored["chat_id"]
    named = [{**ev, "taskId": task_id} for ev in _steps(12)]
    # The task starts in the tab: the tab shows the task's chat.
    start = [*_START[:-1], {"type": "clear", "chat_id": chat}]
    context, page, sent = _open(browser, harness, viewport={"width": 1200, "height": 900})
    try:
        page.evaluate("() => document.getElementById('compact-btn').click()")
        page.evaluate(_SEND_JS, [*start, *named])
        page.wait_for_selector("#output > .trajectory.compact-trajectory.collapsed")
        held = page.evaluate(_HELD_JS)
        # The line counts the prompt and the twelve calls.  The prompt
        # and eleven calls are gone; the last call is whole behind the
        # line (a result still to come is written into its panel), and
        # the Thinking panel is open for the model's next words.
        assert "13 events" in held["line"], held
        light = {
            "panels": ["call", "thinking"], "folded": 1, "gone": 12, "empty": True, "sub": 0,
        }
        assert held == {**light, "line": held["line"]}, held

        # Opened while the task runs: the page asks for the whole task
        # of this tab, for itself alone.
        page.click(_TRAJECTORY_LINE)
        (reload,) = _resumes(sent)
        assert reload["taskId"] == task_id and reload["scoped"] and reload["lazy"], reload
        assert reload["chatId"] == chat, reload
        assert "compact" not in reload and "machine" not in reload, reload
        line_text = "() => document.querySelector('#output > .trajectory').textContent"
        assert "Loading" in page.evaluate(line_text)
        # The daemon's answer (this harness's daemon runs no task in the
        # tab: the frame is the one it sends a tab it runs the task in)
        # lands with the line open over every panel of the task.
        page.evaluate(_SEND_JS, [{
            "type": "task_events", "chat_id": chat, "task_id": task_id,
            "task": "Convert the files", "events": named,
        }])
        page.wait_for_selector("#output > .trajectory.compact-trajectory.user-pinned")
        opened = page.evaluate(_HELD_JS)
        assert opened["panels"].count("call") == 12 and opened["gone"] == 0, opened
        assert opened["folded"] == 13 and opened["line"] == "Trajectory", opened
        assert "Loading" not in page.evaluate(line_text), opened
        # Folded again, what the panels hold leaves the page once more.
        page.click(_TRAJECTORY_LINE)
        assert page.evaluate(_HELD_JS) == held
    finally:
        context.close()

    # What the daemon sends a page in the mode that opens the running
    # task: a letter for each panel the line stands for, then the call
    # the task is at.
    source = lazy_replay.Recorded(named, compact=True)
    outline = _lazy_piece_events(source, source.plan.outline(live=True), task_id)
    letters = "".join(ev["kinds"] for ev in outline if ev["type"] == "lazy_gone")
    assert letters == "p" * 12, outline
    context, page, sent = _open(browser, harness, viewport={"width": 1200, "height": 900})
    try:
        page.evaluate("() => document.getElementById('compact-btn').click()")
        page.evaluate(_SEND_JS, [*start, {
            "type": "task_events", "chat_id": chat, "task_id": task_id,
            "task": "Convert the files", "events": outline,
        }])
        page.wait_for_selector("#output > .trajectory.compact-trajectory.collapsed")
        # The page reads as the one that saw every event of the task.
        assert page.evaluate(_HELD_JS) == held
        # The task ends: the line is the task's Trajectory panel, which
        # counts the same events and holds the last call alone.
        page.evaluate(_SEND_JS, [
            {"type": "result", "summary": "<p>done</p>", "success": True, "taskId": task_id},
            {"type": "task_done", "taskId": task_id},
            {"type": "status", "running": False},
        ])
        page.wait_for_selector("#output > .trajectory:not(.compact-trajectory)")
        ended = page.evaluate(_HELD_JS)
        assert ended["sub"] == 13 and "13 events" in ended["line"], ended
        assert page.locator("#output > .trajectory .tc").count() == 1
        # Opened, it asks the daemon for the task, as the line of the
        # running task did.
        assert not _resumes(sent)
        page.click(_TRAJECTORY_LINE)
        (reload,) = _resumes(sent)
        assert reload["taskId"] == task_id and reload["scoped"] and reload["lazy"], reload
        assert "compact" not in reload, reload
    finally:
        context.close()


def _pictured_steps(now: int) -> list[dict]:
    """A prompt and six calls, the second and the fifth of which made a picture."""
    reads = [[*opening, *ending] for opening, ending in (
        _call("Read", path=f"/w/f{n}.txt") for n in range(4)
    )]
    return [
        {"type": "prompt", "text": "Check the page"},
        *reads[0],
        *_picture_call(
            "screenshot", "/w/shots/login.png", _picture(640, 400), now,
            path="shots/login.png", description="The login form",
        ),
        *reads[1],
        *reads[2],
        *_picture_call(
            "Bash", "/w/plot.png", _picture(240, 150), now + 60_000, command="python plot.py",
        ),
        *reads[3],
    ]


# Whether the open Artifacts line shows two pictures, both loaded.
_TWO_PICTURES_JS = """() => {
  const line = document.querySelector('#output > .compact-artifacts:not(.collapsed)');
  const shown = line ? Array.from(line.querySelectorAll('figure img')) : [];
  return shown.length === 2 && shown.every(img => img.complete && img.naturalWidth > 0);
}"""


def test_the_artifacts_line_shows_the_pictures_of_a_task_opened_in_the_mode(browser, harness):
    """A page that opens a running task in the mode is sent no event of
    what the Trajectory line stands for, but the calls that made a
    picture: they are on the page, out of sight, and the Artifacts line
    shows their pictures, which the daemon hands over when they come
    into view.  The line stays as the reader left it when the daemon
    sends the task again, whole, for the Trajectory line they opened."""
    now = int(time.time() * 1000)
    steps = _pictured_steps(now)
    task_id = persist_task("Check the page", steps, startTs=0, endTs=0)
    stored = _load_chat_events_by_task_id(task_id)
    assert stored is not None
    chat = stored["chat_id"]
    named = [{**ev, "taskId": task_id} for ev in steps]
    source = lazy_replay.Recorded(named, compact=True)
    outline = _lazy_piece_events(source, source.plan.outline(live=True), task_id)
    # Left out: the prompt and the calls that only read a file, but the
    # last one.  The pictures travel as handles, not as bytes.
    assert "".join(ev["kinds"] for ev in outline if ev["type"] == "lazy_gone") == "pppp", outline
    handles = [im for ev in outline for im in ev.get("images", [])]
    assert [im["lazy"] for im in handles] == [
        {"taskId": task_id, "index": 0}, {"taskId": task_id, "index": 1},
    ], handles
    assert all("b64" not in im for im in handles), handles

    start = [*_START[:-1], {"type": "clear", "chat_id": chat}]
    context, page, sent = _open(browser, harness, viewport={"width": 1200, "height": 900})
    try:
        page.evaluate("() => document.getElementById('compact-btn').click()")
        page.evaluate(_SEND_JS, [*start, {
            "type": "task_events", "chat_id": chat, "task_id": task_id,
            "task": "Check the page", "events": outline,
        }])
        page.wait_for_selector("#output > .compact-artifacts.collapsed")
        held = page.evaluate(_HELD_JS)
        # The two calls with a picture and the last call are whole,
        # folded out of sight behind the line; the other four panels
        # are gone.
        assert "7 events" in held["line"], held
        assert held == {
            "panels": ["call", "call", "call", "thinking"], "folded": 3, "gone": 4,
            "empty": True, "sub": 0, "line": held["line"],
        }, held
        assert page.locator("#output > .tc:visible").count() == 0

        # Opened, the line shows both pictures, oldest first: the page
        # asked the daemon for each, and the daemon had them.
        page.click("#output > .compact-artifacts > .collapse-header")
        page.wait_for_function(_TWO_PICTURES_JS)
        asked = [frame for frame in sent if frame.get("type") == "getReplayImage"]
        assert [(frame["taskId"], frame["index"]) for frame in asked] == [
            (task_id, 0), (task_id, 1),
        ], asked
        login, plot = page.evaluate(_CHAT_LINES_JS)["pictures"]
        assert [login["drawn"], plot["drawn"]] == [640, 240], (login, plot)
        assert login["says"].startswith("The login form \u00b7 login.png"), login
        assert plot["says"].startswith("Bash \u00b7 plot.png"), plot

        # The reader opens the Trajectory line: the daemon sends the
        # task again, whole, and the Artifacts line is open over the
        # same two pictures.
        page.click(_TRAJECTORY_LINE)
        (reload,) = _resumes(sent)
        assert reload["taskId"] == task_id and reload["scoped"] and reload["lazy"], reload
        page.evaluate(_SEND_JS, [{
            "type": "task_events", "chat_id": chat, "task_id": task_id,
            "task": "Check the page", "events": named,
        }])
        page.wait_for_selector("#output > .trajectory.compact-trajectory.user-pinned")
        page.wait_for_function(_TWO_PICTURES_JS)
        whole = page.evaluate(_HELD_JS)
        assert whole["panels"].count("call") == 6 and whole["gone"] == 0, whole
        again = page.evaluate(_CHAT_LINES_JS)["pictures"]
        assert [shown["says"] for shown in again] == [login["says"], plot["says"]], again
    finally:
        context.close()


# What the reader of the transcript has before them: how far it is
# scrolled, the first paragraph of the agent's words in its window
# (which one, where, and whether it is the element seen the time
# before), and whether the task reads in compact mode.
_READING_JS = """() => {
  const O = document.getElementById('output');
  const top = O.getBoundingClientRect().top;
  const first = Array.from(O.querySelectorAll('.llm-panel p'))
    .find(p => p.getBoundingClientRect().bottom > top) || null;
  const same = window.__reading === first;
  window.__reading = first;
  return {
    scrollTop: O.scrollTop,
    line: first && first.textContent,
    y: first && first.getBoundingClientRect().top,
    same,
    compact: O.classList.contains('compact-mode'),
    card: !!document.getElementById('compact-live'),
    checked: document.getElementById('compact-btn').getAttribute('aria-checked'),
  };
}"""


# Give the task on screen the daemon's answer to a request for its
# progress, and say what the Task Info line holds of it at once.
_REPORT_JS = """reply => {
  const tabId = window._testApi.getActiveTabId();
  window.dispatchEvent(new MessageEvent('message', {data: Object.assign({tabId}, reply)}));
  return document.getElementById('meta-info-content').textContent;
}"""


def _reading(page) -> dict:
    """``_READING_JS`` once the transcript has stopped scrolling."""
    seen: dict = page.evaluate(_READING_JS)
    for _ in range(40):
        page.wait_for_timeout(100)
        again: dict = page.evaluate(_READING_JS)
        if again["scrollTop"] == seen["scrollTop"]:
            return again
        seen = again
    raise AssertionError(seen)


@pytest.mark.parametrize("chose", [True, False])
def test_a_reader_who_turned_the_mode_off_before_the_task_keeps_their_place_at_its_first_report(
    browser, harness, chose,
):
    """A complex task goes into compact mode with its first progress
    report (``compactOnReport`` in ``media/main.js``), unless the reader
    turned the mode off in its chat: on the welcome page, before the
    task was sent, with the Compact mode line of the "..." menu.  The
    report then leaves the transcript as they scrolled it, the
    paragraph they read where it stood.  In a browser that has the mode
    stored off and a chat where nobody chose, the report takes the task
    into the mode as ever."""
    context, page, sent = _open(
        browser, harness, stored_off=not chose, viewport={"width": 1440, "height": 900},
    )
    try:
        if chose:
            assert page.get_attribute("#compact-btn", "aria-checked") == "true"
            page.click("#more-btn")
            page.click("#compact-btn")
        assert page.get_attribute("#compact-btn", "aria-checked") == "false"

        # The task starts and states its settings, which do not call it
        # simple.  The reader looks into its Task Info line and folds
        # it again: the daemon is asked for the task's progress.
        settings = {"task_id": "run-1", "chat_id": "chat-lines"}
        page.evaluate(_SEND_JS, [
            *_START, {"type": "prompt", "text": "Convert the files"},
            {"type": "task_settings", "settings": settings, "taskId": "run-1"},
        ])
        for _ in range(2):
            page.click("#output > #task-info > .collapse-header")
        for _ in range(40):
            if _polls(sent):
                break
            page.wait_for_timeout(250)
        poll = _polls(sent)[-1]

        # The agent writes sixty paragraphs; the reader turns the wheel
        # 650px back up while the task runs.
        lines = "".join(f"Line {n:03d} of what the agent says.\n\n" for n in range(1, 61))
        page.evaluate(_SEND_JS, [{"type": "text_delta", "text": lines}])
        page.wait_for_function(
            "() => { const O = document.getElementById('output');"
            " return O.querySelectorAll('.llm-panel p').length === 60 &&"
            " O.scrollTop > 700 && O.scrollTop + O.clientHeight >= O.scrollHeight - 1; }"
        )
        page.mouse.move(720, 450)
        page.mouse.wheel(0, -650)
        page.wait_for_function(
            "() => { const O = document.getElementById('output');"
            " return O.scrollHeight - O.clientHeight - O.scrollTop >= 600; }"
        )
        before = _reading(page)
        assert before["line"].startswith("Line 0") and not before["compact"], before

        # The first progress report arrives, and the page takes it.
        taken = page.evaluate(_REPORT_JS, {
            "type": "taskUpdate", "token": poll["token"], "taskId": "run-1", "exists": True,
            "sig": "sig-1", "content": "<p>Half of the files are converted.</p>", "error": "",
            "running": False, "cost": 0, "updatedAt": 0,
        })
        assert "Half of the files are converted." in taken, taken
        after = _reading(page)
        mode = [after["compact"], after["card"], after["checked"]]
        if not chose:
            assert mode == [True, True, "true"], after
            return
        assert mode == [False, False, "false"], after
        assert after["scrollTop"] == before["scrollTop"], (before, after)
        assert after["same"] and after["line"] == before["line"], (before, after)
        assert after["y"] == pytest.approx(before["y"], abs=0.5), (before, after)
    finally:
        context.close()
