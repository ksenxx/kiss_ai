# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (module fixtures imported from another test module)
"""E2E tests: a message is drawn as Markdown while the model writes it.

The words of the model arrive in pieces.  The page draws them as
Markdown from the first piece on: a list is a list, a code block a
code box (also while its fence is still open) and a table a table
(from its second row on) before the message has ended.  A block that
is complete is drawn once and stays; the block the model is at gets
the text that comes, and is drawn again only when more than its text
changes, so what a reader has selected in it stays selected.  The
message never gets shorter while it is written, and its end changes
nothing the reader sees: what is on the page then is what the same
text gives when it is drawn in one go.

Markup that would run something (a script, an event handler, a
``javascript:`` address) is inert in every frame, also when its tag
arrives cut in two.  A link definition that comes after the text that
uses it is honoured when the message ends.  A message that is cut
short (the task is stopped, or nothing more comes) stays drawn as far
as it got, and a message written into a chat that is not on screen is
drawn when the reader comes back to it.

The page is the real one in a headless Chromium with the fake daemon
of ``scripts/ui_smoothness``; the test says what the daemon says.
(The page's own logic, branch by branch: webapp/test/streamedMarkdown.test.js.)
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from kiss.tests.webapp.test_chat_smoothness import (
    _harness,
    page_url,  # noqa: F401  (module fixture used by param name)
    playwright,  # noqa: F401  (module fixture used by param name)
)

# A message with a paragraph, a list, a code block and a table.
CODE = (
    "def read_setting(name, default=None):\n"
    "    table = load_table()\n"
    "    return table.get(name, default)\n"
)
MESSAGE = (
    "The settings module keeps its **values** in one table, and `read_setting` is the only "
    "reader; see [the notes](https://example.com/notes/settings) for the history.\n\n"
    "Steps:\n"
    "- load the table\n"
    "- look the name up\n"
    "- upgrade an old value\n\n"
    "```python\n" + CODE + "```\n\n"
    "| File | Readers |\n"
    "|---|---|\n"
    "| settings.py | 14 |\n"
    "| schema.py | 6 |\n\n"
    "Both tests pass.\n"
)

# Markup that runs something where it is not made inert.
HOSTILE = (
    "Before <script>window.__ran.push('script')</script> after.\n\n"
    "<img src=x onerror=\"window.__ran.push('onerror')\">\n\n"
    "A [link](javascript:window.__ran.push('link')) and "
    "<a href=\"javascript:window.__ran.push('a')\" "
    "onmouseover=\"window.__ran.push('over')\">raw</a>.\n\n"
    "<svg><script>window.__ran.push('svg')</script></svg>\n\n"
    "<iframe srcdoc=\"<script>parent.__ran.push('frame')</script>\"></iframe>\n\n"
    "<div onclick=\"window.__ran.push('click')\">text</div>\n\n"
    "```html\n<script>window.__ran.push('code')</script>\n```\n"
)

# The text uses a link whose address is defined after it.
LATE_DEFINITION = (
    "The schema is described in [the notes][n].\n\n"
    "- one\n"
    "- two\n\n"
    "More text here.\n\n"
    "[n]: https://example.com/notes\n"
)

# A paragraph that gets shorter while it is written: the tag shows as
# text until its ">" comes, and takes its long title out of the text.
GETS_SHORTER = (
    "The first paragraph stays where it is.\n\n"
    'A <span title="'
    + "a long title that fills line after line " * 10
    + '">word</span> and more.\n'
)

# Words that fill line after line, with nothing in them but words.
WORDS = "The settings module keeps its values in one table and has one reader. " * 22

# The functions that draw a message while it is written, and those that
# follow it up frame by frame (the stream's tail sweep), as a stack names them.
DRAWING = {
    "showStreamedText",
    "drawStreamedText",
    "onStreamedTextSized",
    "runStreamTailSweep",
    "onStreamTailDrawn",
}

# The categories of a recording that tells every layout, and the
# stack of the script that forced it when one did.
TIMELINE = ["-*", "devtools.timeline", "disabled-by-default-devtools.timeline.stack"]

# Whether nothing of the page is on its way that ends: what the start
# of a task brings (Stop, the chat's row at the head of its list) has
# come, and what goes on for as long as the task runs is left.  The
# frame in which such a move ends is laid out for that end, by
# whoever reads a size first: not for the stream.
STARTED_JS = """() => document.getAnimations().every(
  animation => animation.effect.getComputedTiming().endTime === Infinity)"""

# A layout the test forces from a function of its own: a size is read
# right after a change.  The recording has to tell it by that name.
FORCE_JS = """() => {
  function forcedByTheTest() {
    document.body.style.paddingBottom = '1px';
    const height = document.body.offsetHeight;
    document.body.style.paddingBottom = '';
    return height;
  }
  return forcedByTheTest();
}"""

# Note the shifts the browser scores from now on (Layout Instability):
# of each, the rows it names with the place they left and the place
# they have (top, and the height that is in view).
SHIFTS_JS = """() => {
  window.__shifts = [];
  new PerformanceObserver(list => {
    for (const entry of list.getEntries()) {
      window.__shifts.push(entry.sources.map(source => [
        source.node ? source.node.className : '',
        Math.round(source.previousRect.y),
        Math.round(source.currentRect.y),
        Math.round(source.currentRect.height),
      ]));
    }
  }).observe({type: 'layout-shift'});
}"""

# How far the chat is from its end, and whether it has anything to scroll.
END_JS = """() => {
  const chat = document.getElementById('output');
  return {
    away: chat.scrollHeight - chat.clientHeight - chat.scrollTop,
    scrolls: chat.scrollHeight > chat.clientHeight,
  };
}"""

# The model writes *text* into the task of *chat*, *size* characters
# a frame, and nobody looks at the message meanwhile: a look at its
# attributes has Chromium write its style attribute out, and one that
# is written out is removed whole.
WRITE_UNSEEN_JS = """async ([chat, text, size]) => {
  for (let at = 0; at < text.length; at += size) {
    window.dispatchEvent(new MessageEvent('message', {
      data: {type: 'text_delta', text: text.slice(at, at + size), tabId: chat}}));
    await new Promise(resolve => requestAnimationFrame(resolve));
  }
}"""

# The reader selects the first word of the newest message of the
# model; returns what is selected.
SELECT_JS = """() => {
  const all = document.querySelectorAll('#output .txt');
  const words = document.createTreeWalker(all[all.length - 1], NodeFilter.SHOW_TEXT).nextNode();
  const range = document.createRange();
  range.setStart(words, 0);
  range.setEnd(words, words.data.indexOf(' '));
  getSelection().removeAllRanges();
  getSelection().addRange(range);
  return getSelection().toString();
}"""

# The model was writing a code block when it was cut short.
CUT_SHORT = "Intro.\n\n- load the table\n- look the name up\n\n```python\nprint(1)\n"

# The daemon says *events* to the page, one after the other.
SAY_JS = """events => events.forEach(data =>
  window.dispatchEvent(new MessageEvent('message', {data})))"""

# What the page shows of the newest message of the model: how tall it
# is, how it breaks its lines, the blocks it holds, whether it has
# ended (the page notes the text of a message that has ended on it),
# and what in it could run.
LOOK_JS = """() => {
  const all = document.querySelectorAll('#output .txt');
  const message = all[all.length - 1];
  if (!message) return null;
  const elements = Array.from(message.querySelectorAll('*'));
  const address = el => (el.getAttribute('href') || el.getAttribute('src') || '').trim();
  return {
    height: message.getBoundingClientRect().height,
    spacing: getComputedStyle(message).whiteSpace,
    items: message.querySelectorAll('ul > li').length,
    code: Array.from(message.querySelectorAll('pre > code')).map(code => code.textContent),
    highlighted: message.querySelectorAll('pre > code[data-highlighted]').length,
    rows: message.querySelectorAll('table tr').length,
    links: Array.from(message.querySelectorAll('a[href]')).map(a => a.getAttribute('href')),
    text: message.textContent,
    ended: 'rawText' in message.dataset,
    ran: (window.__ran || []).slice(),
    runnable: elements.filter(el =>
      /^(script|iframe|object|embed)$/i.test(el.localName) ||
      Array.from(el.attributes).some(attr => /^on/i.test(attr.name)) ||
      /^javascript:/i.test(address(el))).map(el => el.outerHTML),
  };
}"""

# The model writes *text* into the task of *chat*, *size* characters
# after every frame.  Returns what the page shows of the message after
# each of those frames (LOOK_JS).
WRITE_JS = (
    """async ([chat, text, size]) => {
  const look = """
    + LOOK_JS
    + """;
  const frame = () => new Promise(resolve => requestAnimationFrame(() => {
    const channel = new MessageChannel();
    channel.port1.onmessage = resolve;
    channel.port2.postMessage(0);
  }));
  window.__ran = window.__ran || [];
  const frames = [];
  for (let at = 0; at < text.length; at += size) {
    window.dispatchEvent(new MessageEvent('message', {
      data: {type: 'text_delta', text: text.slice(at, at + size), tabId: chat}}));
    await frame();
    frames.push(look());
  }
  return frames;
}"""
)

# Let *count* frames pass.
FRAMES_JS = """async count => {
  for (let i = 0; i < count; i += 1) await new Promise(resolve => requestAnimationFrame(resolve));
}"""

# Whether the two newest messages of the model are the same on the
# page, node by node, the style attribute of the first (null: none)
# and what they are.
SAME_JS = """() => {
  const all = Array.from(document.querySelectorAll('#output .txt')).slice(-2);
  const same = all[0].isEqualNode(all[1]);
  const style = all[0].getAttribute('style');
  return {same, style, written: all[0].outerHTML, atOnce: all[1].outerHTML};
}"""

# What the file names of a message wait for: the daemon's answer.
ANSWERED_MS = 400


def _open(playwright: Any, page_url: str, profile: str) -> tuple[Any, str]:
    """Open the page with a task that runs in its chat, read as the full transcript."""
    session = _harness("session").Session(
        playwright, page_url, profile, storage=_harness("scenarios").FULL_TRANSCRIPT
    )
    chat = session.page.evaluate("() => window._testApi.getActiveTabId()")
    session.page.evaluate(SAY_JS, [
        {"type": "status", "running": True, "tabId": chat, "startTs": 1000},
    ])
    if session.page.evaluate("() => document.body.classList.contains('compact-mode-on')"):
        # A phone reads a running task in the compact view (one line per
        # step) until its reader switches that off, as the harness does:
        # once the composer has folded away, which a task that starts
        # has it do.
        session.wait(_harness("scenarios").AFTER_INPUT_MS)
        for button in ("#input-drawer-btn", "#more-btn", "#compact-btn"):
            session.press(button)
            session.wait(500)
        assert not session.page.evaluate(
            "() => document.body.classList.contains('compact-mode-on')"
        )
    return session, chat


def _write(session: Any, chat: str, text: str, size: int) -> list[dict[str, Any]]:
    """Have the model write *text*, *size* characters per frame; return the frames (LOOK_JS)."""
    frames: list[dict[str, Any]] = session.page.evaluate(WRITE_JS, [chat, text, size])
    session.page.evaluate(FRAMES_JS, 3)
    return frames


def _look(session: Any) -> dict[str, Any]:
    """Return what the page shows of the newest message, once the daemon has answered."""
    session.page.wait_for_timeout(ANSWERED_MS)
    look: dict[str, Any] = session.page.evaluate(LOOK_JS)
    return look


def _write_at_once(session: Any, chat: str, text: str) -> dict[str, Any]:
    """Have the model write *text* in one piece and end it; compare with the message before."""
    session.page.evaluate(SAY_JS, [
        {"type": "text_delta", "text": text, "tabId": chat},
        {"type": "text_end", "tabId": chat},
    ])
    session.page.evaluate(FRAMES_JS, 3)
    session.page.wait_for_timeout(ANSWERED_MS)
    same: dict[str, Any] = session.page.evaluate(SAME_JS)
    return same


@pytest.mark.parametrize("profile", ["desktop", "phone"])
def test_a_message_is_drawn_as_markdown_while_it_is_written(
    playwright: Any, page_url: str, profile: str
) -> None:
    """Its blocks are there before it ends, it never gets shorter, and its end changes nothing."""
    session, chat = _open(playwright, page_url, profile)
    try:
        # One character per frame: the page draws every beginning of the text.
        frames = _write(session, chat, MESSAGE, 1)
        written = _look(session)
        session.page.evaluate(SAY_JS, [{"type": "text_end", "tabId": chat}])
        session.page.evaluate(FRAMES_JS, 3)
        ended = _look(session)
        same = _write_at_once(session, chat, MESSAGE)
    finally:
        session.close()

    assert session.errors == []
    # The list, the code box and the table are there while the model
    # still writes: the list with its first item, the code box while
    # its fence is open, the table once its second row is in.
    first_item = MESSAGE.index("- load the table") + len("- load the table")
    assert frames[first_item]["items"] == 1, frames[first_item]
    in_code = MESSAGE.index("    table = load_table()")
    assert frames[in_code]["code"] == ["def read_setting(name, default=None):\n"], frames[in_code]
    second_row = MESSAGE.index("|---|---|\n") + len("|---|---|\n")
    assert frames[second_row]["rows"] == 1, frames[second_row]
    assert not written["ended"]
    assert (written["items"], written["code"], written["rows"]) == (3, [CODE], 3), written
    # It is Markdown from its first character on: the line ends between
    # its blocks never show as lines of their own.
    assert {frame["spacing"] for frame in frames + [written, ended]} == {"normal"}
    assert written["links"] == ["https://example.com/notes/settings"], written
    # A block that is complete has its colours; the others get theirs when they are.
    assert frames[second_row]["highlighted"] == 1, frames[second_row]
    # The message never gets shorter while it is written ...
    heights = [frame["height"] for frame in frames] + [written["height"]]
    shorter = [
        (index, before, after)
        for index, (before, after) in enumerate(zip(heights, heights[1:]))
        if after < before - 0.01
    ]
    assert shorter == [], shorter
    # ... and its end changes nothing the reader sees.
    assert ended["ended"]
    assert abs(ended["height"] - written["height"]) < 0.01, (written["height"], ended["height"])
    assert ended["text"] == written["text"]
    # What is on the page is what the same text gives in one go.
    assert same["same"], same


def test_a_block_that_gets_shorter_leaves_the_message_as_tall_as_it_was(
    playwright: Any, page_url: str
) -> None:
    """Text that leaves a block moves nothing above a reader; the end of the message lets go."""
    session, chat = _open(playwright, page_url, "desktop")
    try:
        frames = _write(session, chat, GETS_SHORTER, 16)
        written = _look(session)
        session.page.evaluate(SAY_JS, [{"type": "text_end", "tabId": chat}])
        session.page.evaluate(FRAMES_JS, 3)
        ended = _look(session)
        same = _write_at_once(session, chat, GETS_SHORTER)
    finally:
        session.close()

    assert session.errors == []
    # The title was on the page as text, lines of it, and is not any more.
    longest = max(frames, key=lambda frame: len(frame["text"]))
    assert "a long title" in longest["text"] and "a long title" not in written["text"]
    # The message kept the height it had with it ...
    heights = [frame["height"] for frame in frames] + [written["height"]]
    shorter = [
        (index, before, after)
        for index, (before, after) in enumerate(zip(heights, heights[1:]))
        if after < before - 0.01
    ]
    assert shorter == [], shorter
    assert written["height"] >= longest["height"] - 0.01
    # ... and is as tall as its text once it has ended.
    assert ended["height"] < written["height"], (written["height"], ended["height"])
    assert same["same"], same


def test_nothing_is_left_on_a_message_of_the_height_it_kept(
    playwright: Any, page_url: str
) -> None:
    """Once it has ended it has no style attribute, not an empty one: as one drawn in one go."""
    session, chat = _open(playwright, page_url, "desktop")
    try:
        session.page.evaluate(WRITE_UNSEEN_JS, [chat, GETS_SHORTER, 3])
        session.page.evaluate(SAY_JS, [{"type": "text_end", "tabId": chat}])
        session.page.evaluate(FRAMES_JS, 3)
        same = _write_at_once(session, chat, GETS_SHORTER)
    finally:
        session.close()

    assert session.errors == []
    assert same["style"] is None, repr(same["style"])
    assert same["same"], same


def test_a_window_made_wider_is_not_taken_for_a_block_that_got_shorter(
    playwright: Any, page_url: str
) -> None:
    """The message breaks its lines anew and is as tall as its text: no height of before is kept."""
    session, chat = _open(playwright, page_url, "desktop")
    try:
        _write(session, chat, GETS_SHORTER, 16)
        kept = _look(session)
        size = session.page.viewport_size
        session.page.set_viewport_size({"width": size["width"] + 300, "height": size["height"]})
        session.page.evaluate(FRAMES_JS, 4)
        wider = _look(session)
        session.page.evaluate(SAY_JS, [{"type": "text_end", "tabId": chat}])
        session.page.evaluate(FRAMES_JS, 3)
        ended = _look(session)
    finally:
        session.close()

    assert session.errors == []
    # The message kept the height its title gave it; in the wider
    # window it is as tall as its text, with no more text written:
    # its end, which keeps nothing, changes nothing.
    assert wider["height"] < kept["height"], (kept["height"], wider["height"])
    assert abs(ended["height"] - wider["height"]) < 0.01, (wider["height"], ended["height"])


def _forced_layouts(events: list[dict[str, Any]]) -> list[list[str]]:
    """Return the stacks (function names, innermost first) of the layouts a script forced."""
    stacks = []
    for event in events:
        if event.get("name") != "Layout" or event.get("ph") not in ("B", "X"):
            continue
        stack = (event.get("args", {}).get("beginData") or {}).get("stackTrace") or []
        if stack:
            stacks.append([frame.get("functionName", "") for frame in stack])
    return stacks


def test_the_frames_of_a_message_being_written_force_no_layout(
    playwright: Any, page_url: str
) -> None:
    """The page reads no size right after it drew: the browser lays each frame out once."""
    session, chat = _open(playwright, page_url, "desktop")
    try:
        session.page.wait_for_function(STARTED_JS)
        session.browser.start_tracing(page=session.page, categories=TIMELINE)
        frames = _write(session, chat, WORDS, 40)
        session.page.evaluate(FORCE_JS)
        events = json.loads(session.browser.stop_tracing())["traceEvents"]
        end = session.page.evaluate(END_JS)
    finally:
        session.close()

    assert session.errors == []
    stacks = _forced_layouts(events)
    # The recording tells a forced layout by the function that forced it ...
    assert any("forcedByTheTest" in stack for stack in stacks), stacks[:3]
    # ... and none by a function that draws the message, in any of its frames.
    forced = [stack[:5] for stack in stacks if DRAWING & set(stack)]
    assert forced == [], (len(forced), len(frames), forced[:2])
    # The message grew line by line, and the reader was kept at its newest line.
    assert len(frames) >= 30 and frames[-1]["height"] > 5 * frames[0]["height"], frames[-1]
    assert end["scrolls"] and end["away"] < 1, end


def test_a_row_under_the_message_being_written_is_not_scored_as_shifted(
    playwright: Any, page_url: str
) -> None:
    """A warning that stands under the message stays in its place while the message grows.

    Chromium scores how far rows moved before it tells the page's
    observers the new sizes.  A reader who is put back at the end only
    there has the row pushed out of view in the score of every frame
    that adds a line, though no frame is painted like that.
    """
    session, chat = _open(playwright, page_url, "desktop")
    try:
        # The transcript is longer than its view when the warning comes.
        _write(session, chat, WORDS, 200)
        session.page.evaluate(SAY_JS, [
            {"type": "warning", "message": "Context usage is above 46%.", "tabId": chat},
        ])
        session.page.evaluate(FRAMES_JS, 3)
        session.page.evaluate(SHIFTS_JS)
        frames = _write(session, chat, WORDS, 40)
        shifts = session.page.evaluate("() => window.__shifts")
        end = session.page.evaluate(END_JS)
    finally:
        session.close()

    assert session.errors == []
    assert len(frames) >= 30 and frames[-1]["height"] > frames[0]["height"] + 100, frames[-1]
    assert end["scrolls"] and end["away"] < 1, end
    assert shifts == [], (len(shifts), shifts[:3])


def test_what_a_reader_selected_in_the_paragraph_being_written_stays_selected(
    playwright: Any, page_url: str
) -> None:
    """The paragraph gets its words, and is complete, without being drawn anew under it."""
    session, chat = _open(playwright, page_url, "desktop")
    try:
        _write(session, chat, "Selected words of a paragraph", 4)
        picked = session.page.evaluate(SELECT_JS)
        frames = _write(session, chat, " that the model goes on writing, word after word.", 4)
        kept = session.page.evaluate("() => getSelection().toString()")
        # The paragraph is complete: the model is at the next one.
        _write(session, chat, "\n\nThe next paragraph.", 4)
        after = session.page.evaluate("() => getSelection().toString()")
    finally:
        session.close()

    assert session.errors == []
    assert frames[-1]["text"].strip() == (
        "Selected words of a paragraph that the model goes on writing, word after word."
    )
    assert (picked, kept, after) == ("Selected", "Selected", "Selected")


def test_markup_that_would_run_is_inert_in_every_frame_of_a_message_being_written(
    playwright: Any, page_url: str
) -> None:
    """A script, a handler or a ``javascript:`` address never reaches the page, cut or not."""
    session, chat = _open(playwright, page_url, "desktop")
    try:
        # One character per frame: every tag is cut at every place.
        frames = _write(session, chat, HOSTILE, 1)
        session.page.evaluate(SAY_JS, [{"type": "text_end", "tabId": chat}])
        session.page.evaluate(FRAMES_JS, 3)
        ended = _look(session)
        same = _write_at_once(session, chat, HOSTILE)
    finally:
        session.close()

    assert session.errors == []
    for index, frame in enumerate(frames + [ended]):
        assert frame["ran"] == [], (index, frame["ran"])
        assert frame["runnable"] == [], (index, frame["runnable"])
    # The markup that is shown as code is shown, as text.
    assert ended["code"] == ["<script>window.__ran.push('code')</script>\n"], ended
    assert "Before  after." in ended["text"], ended["text"]
    assert same["same"], same


def test_a_link_definition_that_comes_late_is_honoured_when_the_message_ends(
    playwright: Any, page_url: str
) -> None:
    """The text that uses the link becomes the link at the end of the message."""
    session, chat = _open(playwright, page_url, "desktop")
    try:
        _write(session, chat, LATE_DEFINITION, 4)
        written = _look(session)
        session.page.evaluate(SAY_JS, [{"type": "text_end", "tabId": chat}])
        session.page.evaluate(FRAMES_JS, 3)
        ended = _look(session)
        same = _write_at_once(session, chat, LATE_DEFINITION)
    finally:
        session.close()

    assert session.errors == []
    assert written["items"] == 2, written
    assert ended["links"] == ["https://example.com/notes"], ended
    assert "[n]" not in ended["text"], ended["text"]
    assert same["same"], same


def test_a_message_that_is_cut_short_stays_drawn_as_far_as_it_got(
    playwright: Any, page_url: str
) -> None:
    """Nothing more comes: the blocks stay; the task is stopped: the message is complete."""
    session, chat = _open(playwright, page_url, "desktop")
    try:
        _write(session, chat, CUT_SHORT, 3)
        left = _look(session)
        session.page.evaluate(SAY_JS, [{"type": "task_stopped", "tabId": chat}])
        session.page.evaluate(FRAMES_JS, 3)
        stopped = _look(session)
    finally:
        session.close()

    assert session.errors == []
    # The list and the code box of the text that came are on the page.
    assert (left["items"], left["code"], left["ended"]) == (2, ["print(1)\n"], False), left
    # The task was stopped: the message has ended, its code has its colours.
    assert (stopped["items"], stopped["code"]) == (2, ["print(1)\n"]), stopped
    assert stopped["ended"] and stopped["highlighted"] == 1, stopped


def test_a_message_written_into_a_chat_that_is_not_on_screen_is_drawn_when_it_comes_back(
    playwright: Any, page_url: str
) -> None:
    """The reader looks at another chat meanwhile and finds the message drawn, as far as it is."""
    session, chat = _open(playwright, page_url, "desktop")
    try:
        page = session.page
        half = MESSAGE.index("```python")
        _write(session, chat, MESSAGE[:half], 8)
        page.evaluate("() => window._testApi.createNewTab()")
        # The rest of the message comes while the chat is not on screen.
        _write(session, chat, MESSAGE[half:], 8)
        page.evaluate("chat => window._testApi.switchToTab(chat)", chat)
        page.evaluate(FRAMES_JS, 3)
        back = _look(session)
        page.evaluate(SAY_JS, [{"type": "text_end", "tabId": chat}])
        page.evaluate(FRAMES_JS, 3)
        ended = _look(session)
        same = _write_at_once(session, chat, MESSAGE)
    finally:
        session.close()

    assert session.errors == []
    assert not back["ended"]
    assert (back["items"], back["code"], back["rows"]) == (3, [CODE], 3), back
    assert abs(ended["height"] - back["height"]) < 0.01, (back["height"], ended["height"])
    assert same["same"], same


# A table of a folder's files, as an answer has it, and one with more columns than the
# message of a phone is wide.  No word of them has a place to break at.
TABLES = (
    "| File | Lines | Purpose |\n"
    "|---|---|---|\n"
    "| README.md | 42 | Says what the project is for and how to run its tests |\n"
    "| settings.py | 318 | Reads the settings table and upgrades an old value |\n\n"
    "| Name | Module | Owner | Size | State | Notes |\n"
    "|---|---|---|---|---|---|\n"
    "| reader | settings_reader_implementation | maintainers | 12345 | reviewed | unchanged |\n"
)

# Per table of the chat: the words laid out on more than one line, whether the table
# scrolls sideways, and whether it ends inside its message, which does not.
TABLES_JS = """() => [...document.querySelectorAll('#output .md-body table')].map(table => {
  const broken = [];
  const walker = document.createTreeWalker(table, NodeFilter.SHOW_TEXT);
  for (let node = walker.nextNode(); node; node = walker.nextNode()) {
    for (const word of node.data.matchAll(/\\S+/g)) {
      const range = document.createRange();
      range.setStart(node, word.index);
      range.setEnd(node, word.index + word[0].length);
      const lines = new Set([...range.getClientRects()].map(box => Math.round(box.top)));
      if (lines.size > 1) broken.push(word[0]);
    }
  }
  const message = table.closest('.md-body');
  return {
    broken,
    scrolls: table.scrollWidth > table.clientWidth,
    inside: table.getBoundingClientRect().right <= message.getBoundingClientRect().right &&
      message.scrollWidth <= message.clientWidth,
  };
})"""


def test_a_table_breaks_between_words_and_scrolls_in_its_own_box(
    playwright: Any, page_url: str
) -> None:
    """On a phone no column is narrower than its longest word; a table too wide scrolls itself."""
    session, chat = _open(playwright, page_url, "phone")
    try:
        _write(session, chat, TABLES, 40)
        session.page.evaluate(SAY_JS, [{"type": "text_end", "tabId": chat}])
        session.page.evaluate(FRAMES_JS, 3)
        fits, wide = session.page.evaluate(TABLES_JS)
    finally:
        session.close()

    assert session.errors == []
    assert (fits["broken"], fits["scrolls"], fits["inside"]) == ([], False, True), fits
    # The second table needs more than the message has: it scrolls, the message does not.
    assert (wide["broken"], wide["scrolls"], wide["inside"]) == ([], True, True), wide


# A table as the model writes it, row by row: the later rows hold longer cells than the
# first ones, and the last row comes while the columns are still on their way.
GROWS = [
    "| File | Lines | Purpose |\n|---|---|---|\n| a.py | 4 | Reads |\n",
    "| settings.py | 318 | Writes |\n",
    "| settings_reader.py | 12345 | Upgrades |\n",
    "| b.py | 7 | Loads |\n",
]
# A cell that gets shorter as it is written: the text of its link stands in brackets
# until the address has its ")".
SHRINKS = [
    "| File | Lines |\n|---|---|\n| [the settings reader](https://example.com/settings",
    ") | 4 |\n",
]
# A table written as HTML, after its opening tag: its second row is shorter than its first.
ODD = ["<tr><th>File</th><th>Lines</th></tr>\n", "<tr><td>settings_reader.py</td></tr>\n"]
# A row whose first cell is far longer than those over it: the second column has some
# hundred px to go.  Two rows that change no width come while it is on its way.
FAR = [
    "| Test | Status |\n|---|---|\n| login | Pass |\n",
    "| test_the_model_button_is_drawn_once_whatever_the_daemon_lists_and_when | Pass |\n",
    "| short | Pass |\n",
    "| short | Pass |\n",
]
# A frame of the page, how far a heading may move in one where its way is short, and
# how long a glide lasts at most (ms): a longer way is gone faster.
FRAME_MS = 1000 / 60
GLIDE_STEP_PX = 2
GLIDE_MS = 300

# The model writes *pieces* into the task of *chat*, one every *apart* frames, and the
# message ends; *after* frames more are watched.  Returns, of the chat's newest table in
# each frame, read in the frame itself once the page has drawn (after it, the browser shows
# a glide as far as the next frame has it): the time of the frame, the left edge of every
# heading, how far a cell stands from the heading of its column at most, how many px of
# the text of a cell the cell after it covers at most, and how many glides run on the
# headings.
WATCH_HEADS_JS = """async ([chat, pieces, apart, after]) => {
  const frame = () => new Promise(resolve => requestAnimationFrame(resolve));
  const say = data => window.dispatchEvent(new MessageEvent('message', {data}));
  const seen = [];
  const textEnd = cell => {
    const text = document.createRange();
    text.selectNodeContents(cell);
    return text.getBoundingClientRect().right;
  };
  const watch = async frames => {
    for (let i = 0; i < frames; i += 1) {
      const at = await frame();
      const tables = document.querySelectorAll('#output .md-body table');
      const cells = [...tables[tables.length - 1].rows].map(row => [...row.cells]);
      const rows = cells.map(row => row.map(cell => cell.getBoundingClientRect().left));
      const off = rows.flatMap(row => row.map((left, i) => Math.abs(left - rows[0][i])));
      const covered = cells.flatMap(
        (row, r) => row.slice(0, -1).map((cell, i) => textEnd(cell) - rows[r][i + 1]));
      seen.push({
        at,
        heads: rows[0],
        apart: Math.max(...off),
        covered: Math.max(0, ...covered),
        glides: tables[tables.length - 1].rows[0].getAnimations({subtree: true}).length,
      });
    }
  };
  for (const piece of pieces) {
    say({type: 'text_delta', text: piece, tabId: chat});
    await watch(apart);
  }
  say({type: 'text_end', tabId: chat});
  await watch(after);
  return seen;
}"""

# The width of every heading of the chat's two newest tables.
HEAD_WIDTHS_JS = """() => [...document.querySelectorAll('#output .md-body table')].slice(-2).map(
  table => [...table.rows[0].cells].map(cell => cell.getBoundingClientRect().width))"""


# The model writes *pieces* into *chat*, whose reader opens a new chat two frames after
# the last one.  The glides of the chat's newest table are held where they are from
# then on, so that the steps of the test cannot outlast them.  Returns how many there
# were.
LEAVE_JS = """async ([chat, pieces]) => {
  const frame = () => new Promise(resolve => requestAnimationFrame(resolve));
  for (const text of pieces) {
    window.dispatchEvent(
      new MessageEvent('message', {data: {type: 'text_delta', text, tabId: chat}}));
    await frame();
    await frame();
  }
  const tables = document.querySelectorAll('#output .md-body table');
  window.__table = tables[tables.length - 1];
  const glides = window.__table.getAnimations({subtree: true});
  for (const glide of glides) glide.pause();
  window._testApi.createNewTab();
  await frame();
  return glides.length;
}"""

# Two frames on (the page has heard by then what its reader asked for meanwhile) the
# reader is back in *chat*: the left edge of every heading of the table (LEAVE_JS) and
# how many glides run on them, in the first frame and 12 frames later.
RETURN_JS = """async chat => {
  const frame = () => new Promise(resolve => requestAnimationFrame(resolve));
  const look = () => ({
    heads: [...window.__table.rows[0].cells].map(cell => cell.getBoundingClientRect().left),
    glides: window.__table.rows[0].getAnimations({subtree: true}).length,
  });
  await frame();
  await frame();
  window._testApi.switchToTab(chat);
  await frame();
  const back = look();
  for (let i = 0; i < 12; i += 1) await frame();
  return [back, look()];
}"""


def _steps(seen: list[dict[str, Any]], way: float) -> list[tuple[int, float]]:
    """Return the moves of a heading that are longer than a frame of a glide (frame, px).

    A glide of *way* px at most takes ``GLIDE_STEP_PX`` a frame, or what
    brings it there in ``GLIDE_MS``.
    """
    step = max(GLIDE_STEP_PX, way / (GLIDE_MS / FRAME_MS) + 0.5)
    return [
        (index, round(new - old, 2))
        for index, (before, frame) in enumerate(zip(seen, seen[1:]))
        for old, new in zip(before["heads"], frame["heads"])
        # A frame that came late shows the glide as far as the frames it stands for.
        if abs(new - old) > step * max(1.0, (frame["at"] - before["at"]) / FRAME_MS)
    ]


@pytest.mark.parametrize("profile", ["desktop", "phone"])
def test_the_headings_of_a_table_glide_when_a_longer_cell_makes_a_column_wider(
    playwright: Any, page_url: str, profile: str
) -> None:
    """No heading jumps sideways while rows come or at the end; the table ends as drawn at once."""
    session, chat = _open(playwright, page_url, profile)
    try:
        seen = session.page.evaluate(WATCH_HEADS_JS, [chat, GROWS, 12, 100])
        _write_at_once(session, chat, "".join(GROWS))
        written, at_once = session.page.evaluate(HEAD_WIDTHS_JS)
        narrower = session.page.evaluate(WATCH_HEADS_JS, [chat, SHRINKS, 6, 6])
        session.page.evaluate(SAY_JS, [{"type": "text_delta", "text": "<table>\n", "tabId": chat}])
        session.page.evaluate(FRAMES_JS, 2)
        odd = session.page.evaluate(WATCH_HEADS_JS, [chat, ODD, 6, 80])
        # A reader who wants no motion has every column in its place at once.
        session.page.emulate_media(reduced_motion="reduce")
        still = session.page.evaluate(WATCH_HEADS_JS, [chat, GROWS, 2, 2])
    finally:
        session.close()

    assert session.errors == []
    # The longer cells made the first column wider: the last heading went to the right ...
    way = seen[-1]["heads"][-1] - seen[0]["heads"][-1]
    assert way > 40, (seen[0], seen[-1])
    # ... a step of a glide per frame at most, while rows came and when the message ended,
    assert _steps(seen, way) == [], _steps(seen, way)[:5]
    # every cell with the heading of its column, also the row that came on the way,
    assert max(frame["apart"] for frame in seen) <= 0.5, max(frame["apart"] for frame in seen)
    # and nothing of a glide is left when the columns are in their places:
    assert seen[-1]["glides"] == 0 and seen[-1]["heads"] == seen[-20]["heads"], seen[-1]
    # those of the same table drawn at once.
    assert written == pytest.approx(at_once, abs=0.01), (written, at_once)
    # A column that a shorter cell makes narrower is in its place at once, as it was:
    # a picture to the right of its place would have the table scroll.
    assert narrower[6]["heads"][1] < narrower[5]["heads"][1] - GLIDE_STEP_PX, narrower[5:7]
    assert {frame["glides"] for frame in narrower} == {0}, narrower
    # A table of HTML glides as well, whatever its rows hold.
    way = odd[-1]["heads"][1] - odd[0]["heads"][1]
    assert way > 40 and _steps(odd, way) == [], _steps(odd, way)[:5]
    assert {frame["glides"] for frame in still} == {0}, still
    assert still[-1]["heads"] == pytest.approx(seen[-1]["heads"], abs=0.01), (still[-1], seen[-1])


def test_a_glide_is_over_soon_however_far_it_goes_and_ends_with_the_motion(
    playwright: Any, page_url: str
) -> None:
    """A column with far to go is there within 0.3 s; off screen, its glide ends with the motion."""
    session, chat = _open(playwright, page_url, "desktop")
    try:
        seen = session.page.evaluate(WATCH_HEADS_JS, [chat, FAR, 7, 40])
        # The same rows a frame apart: one comes before the glide has had a frame.
        dense = session.page.evaluate(WATCH_HEADS_JS, [chat, FAR, 1, 36])
        # The same table again: its reader opens another chat while the column is on
        # its way, asks for no motion there, and comes back.
        gliding = session.page.evaluate(LEAVE_JS, [chat, FAR])
        session.page.emulate_media(reduced_motion="reduce")
        back, later = session.page.evaluate(RETURN_JS, chat)
    finally:
        session.close()

    assert session.errors == []
    # The long cell came after the seventh frame: the second column has far to go,
    way = seen[-1]["heads"][1] - seen[6]["heads"][1]
    assert way > 200, (seen[6], seen[-1])
    # glides there, no frame further than a frame of its 0.3 s, the cells of the two
    # rows that came on its way with it,
    assert _steps(seen, way) == [], _steps(seen, way)[:5]
    assert max(frame["apart"] for frame in seen) <= 0.5, max(frame["apart"] for frame in seen)
    # also those of a row that came before the glide had its first frame,
    assert max(frame["apart"] for frame in dense) <= 0.5, max(frame["apart"] for frame in dense)
    # and covers what it covers of the long cell on its way.
    assert max(frame["covered"] for frame in seen) > 200, [frame["covered"] for frame in seen]
    # It is in its place 0.3 s and a frame after the long row came (`seen[7]` is the first
    # frame after it), with nothing left of the glide and nothing of the long cell
    # covered: the rows that came meanwhile gave it no more time.
    arrived = [frame for frame in seen if frame["at"] > seen[7]["at"] + GLIDE_MS]
    assert arrived and all(
        frame["glides"] == 0 and frame["covered"] == 0 and frame["heads"] == seen[-1]["heads"]
        for frame in arrived
    ), [(round(frame["at"] - seen[7]["at"], 1), frame["covered"]) for frame in arrived[:8]]
    # The glides of a chat that is off screen end with the page's motion: its columns
    # are in their places when the chat is back, and stay.
    assert gliding > 0 and back == later and back["glides"] == 0, (gliding, back, later)
    assert back["heads"] == pytest.approx(seen[-1]["heads"], abs=0.01), (back, seen[-1])


# An answer with a code block of 40 lines as far as its last line, and
# what the model writes next: the fence that ends the block and the
# paragraph after it.
LONG_CODE = "".join(f"row_{line:02d} = table[{line}]\n" for line in range(40))
CODE_BEING_WRITTEN = "The loader, line by line:\n\n```python\n" + LONG_CODE
CODE_ENDS = "```\n\nBoth tests pass.\n"
# A word of the middle of the block and one near its end.
WORDS_OF_CODE = ["row_20", "row_38"]

# The model writes *text* into the task of *chat*, *size* characters
# after every frame.  Returns how the newest code block of the chat
# stands before the first of them and after each of those frames:
# whether it has its colours, how far the chat is scrolled, the top and
# the bottom of the chat's box, the top of each of *words* (of a range
# over its characters, whatever elements they are in) and the height
# of the block's box.
WATCH_CODE_JS = """async ([chat, text, size, words]) => {
  const output = document.getElementById('output');
  const topOf = (code, word) => {
    const from = code.textContent.indexOf(word);
    const to = from + word.length;
    const range = document.createRange();
    const texts = document.createTreeWalker(code, NodeFilter.SHOW_TEXT);
    let before = 0;
    for (let node = texts.nextNode(); node; node = texts.nextNode()) {
      const end = before + node.data.length;
      if (from >= before && from < end) range.setStart(node, from - before);
      if (to > before && to <= end) range.setEnd(node, to - before);
      before = end;
    }
    return range.getBoundingClientRect().top;
  };
  const look = () => {
    const all = document.querySelectorAll('#output .txt pre > code');
    const code = all[all.length - 1];
    const view = output.getBoundingClientRect();
    return {
      coloured: code.classList.contains('hljs'),
      scrolled: output.scrollTop,
      view: [view.top, view.bottom],
      words: words.map(word => topOf(code, word)),
      box: code.parentElement.getBoundingClientRect().height,
    };
  };
  const frame = () => new Promise(resolve => requestAnimationFrame(() => {
    const channel = new MessageChannel();
    channel.port1.onmessage = resolve;
    channel.port2.postMessage(0);
  }));
  const frames = [look()];
  for (let at = 0; at < text.length; at += size) {
    window.dispatchEvent(new MessageEvent('message', {
      data: {type: 'text_delta', text: text.slice(at, at + size), tabId: chat}}));
    await frame();
    frames.push(look());
  }
  return frames;
}"""


@pytest.mark.parametrize("profile", ["desktop", "phone"])
def test_the_lines_of_a_code_block_stay_where_they_are_when_it_gets_its_colours(
    playwright: Any, page_url: str, profile: str
) -> None:
    """A block is as tall, line by line, while it is written as with its colours."""
    session, chat = _open(playwright, page_url, profile)
    try:
        _write(session, chat, CODE_BEING_WRITTEN, 24)
        # The reader looks at the block from a little above its end, so
        # the chat stays where it is while the model goes on.
        session.scroll("#output", -60)
        frames = session.page.evaluate(WATCH_CODE_JS, [chat, CODE_ENDS, 4, WORDS_OF_CODE])
    finally:
        session.close()

    assert session.errors == []
    # The block gets its colours when the model is at the next paragraph.
    assert not frames[0]["coloured"]
    at = next(index for index, frame in enumerate(frames) if frame["coloured"])
    before, after = frames[at - 1], frames[at]
    # The two words were on screen, and the chat was not scrolled ...
    top, bottom = before["view"]
    assert all(top < word < bottom for word in before["words"]), before
    assert after["scrolled"] == before["scrolled"], (before, after)
    # ... so they are where they were, in a box as tall as it was.
    moved = [round(new - old, 2) for old, new in zip(before["words"], after["words"])]
    assert all(abs(by) <= 0.5 for by in moved), (moved, before, after)
    assert abs(after["box"] - before["box"]) <= 0.5, (before["box"], after["box"])
