# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here

"""End-to-end check that only its reader takes a chat off its end.

A chat follows its end until its reader leaves it, and a change of its layout is not the
reader: a content tab that opens or closes beside the chat (the Browser tab of an agent's
``show_browser``), a window that changes by one pixel, the "Loading previous task…" row
above the transcript, a picture that gets its size when it has loaded.  The browser's scroll
anchoring would answer a new wrapping with a scroll that leaves the chat short of its bottom,
like a reader's.  So it is off while the chat follows its end, where the page itself puts
the chat back, and on for a reader who holds a place, which it keeps.

The first test runs on the page a daemon serves: a task on a stand-in model says the
paragraphs, a file of the daemon's work dir opens beside the chat from the Explorer panel,
and the reader turns the wheel.  The second runs on the static copy of the page, for the
steps its docstring names.
"""

from __future__ import annotations

import base64
import dataclasses
import functools
import json
import os
import queue
import re
from pathlib import Path
from typing import Any

from playwright.sync_api import Browser, Page, WebSocketRoute, expect

from kiss.agents.sorcar.local_endpoint import bundle_frames
from kiss.server import lazy_replay
from kiss.server.server import _lazy_piece_events, _lazy_replay_images, _replay_image
from kiss.tests.conftest import goto_retrying_network_change, turn_compact_mode_off
from kiss.tests.server.parallel_agent_harness import (
    StandInModelServer,
    finish_response,
    tool_call_response,
    tool_names,
)
from kiss.tests.webapp.test_history_failed_red_cross import (
    _MEDIA_DIR,
    PAGE_MS,
    _build_test_page,
    await_frame,
    daemon_browser,  # noqa: F401  (module fixture used by param name)
    daemon_page,
    received_so_far,
    start_task,
)
from kiss.tests.webapp.test_welcome_logo_html import _AT_REST_JS
from kiss.tests.webapp.test_workspace_sections import _show_view

_PARAGRAPH = "The quick brown fox jumps over the lazy dog near the bank of the river. " * 3
_PARAGRAPHS = [f"Paragraph {index}. {_PARAGRAPH}" for index in range(16)]
_BROWSER_TAB = {
    "type": "openBrowserTab", "url": "about:blank", "title": "", "browser": "Chromium",
    "isDefaultBrowser": True, "note": "", "focus": True, "popup": False,
    "canGoBack": False, "canGoForward": False,
}
_SVG = b'<svg xmlns="http://www.w3.org/2000/svg" width="200" height="900"/>'
# A tool's result with a picture 900 px high: the transcript shows 260 px of it until clicked.
_PICTURE = {"type": "tool_result", "content": "A picture.",
            "images": [{"mime": "image/svg+xml", "b64": base64.b64encode(_SVG).decode()}]}
# The same with a picture the page has not loaded before (one it has loaded has its size at
# once, before its load event), and with bytes that are no picture, whose alt text shows.
_NEW_PICTURE = {**_PICTURE, "images": [{"mime": "image/svg+xml", "b64": base64.b64encode(
    _SVG.replace(b"900", b"901")).decode()}]}
_BROKEN = {**_PICTURE,
           "images": [{"mime": "image/png", "b64": base64.b64encode(b"none").decode()}]}
_PLAIN = "ev => window.__post(ev)"
_EACH = "events => events.forEach(ev => window.__post(ev))"
_CLICK = "mark => [...document.querySelectorAll(mark)].pop().click()"
# The daemon's answer to the page's request for what the Trajectory panel of a task holds.
_FILL = """([task, events]) => window.__post({type: 'taskEventsPiece', taskId: task, seg: -1,
  events, token: window.__postedMessages.find(
    m => m.type === 'getTaskEvents' && m.taskId === task).token})"""
# The daemon's answer to the page's request for picture `index` of a task's transcript,
# which the replay only named; with `frame`, the page is laid out right after it, as by a
# frame that comes before the picture has loaded: its placeholder has gone and it has no
# height yet, only its border.  Settles once the picture has loaded, or has failed to, and
# fails when it has done neither in 10 s (page.evaluate itself waits without a limit).
_SHOW = """([task, index, image, frame]) => new Promise((done, fail) => {
  const asked = window.__postedMessages.findLast(
    m => m.type === 'getReplayImage' && m.taskId === task && m.index === index);
  const picture = document.querySelector(`#output img[data-replay-index="${index}"]`);
  picture.addEventListener('load', () => done());
  picture.addEventListener('error', () => done());
  setTimeout(() => fail(Error(`picture ${index} neither loaded nor failed`)), 10000);
  window.__post({type: 'replayImage', taskId: task, index, token: asked.token, ...image});
  if (frame && picture.getBoundingClientRect().height > 2) throw Error('it has its size');
})"""
# That answer in the turn in which the lines `said` come and the server goes away (the app
# is hidden); the server is back in the turn in which the picture has loaded.
_AWAY = f"""([said, ...answer]) => {{
  said.forEach(window.__post);
  const loaded = ({_SHOW})(answer);
  window.__post({{type: 'daemonStatus', connected: false}});
  return loaded.then(() => window.__post({{type: 'daemonStatus', connected: true}}));
}}"""
# Open a Browser tab and lay the page out at once, so that a scroll the browser makes for
# the narrower chat comes before the page hears of the chat's new size.
_OPEN_TAB = "ev => { window.__post(ev); void document.getElementById('output').scrollHeight; }"
# Close a Browser tab and, right after the next frame, send the events that follow (the tab
# opens again): the browser and the page scroll the wider chat to the end of its shorter
# transcript, and the page hears of those scrolls only when the chat is narrow again and
# its end further down.
_REOPEN_TAB = """([close, ...then]) => new Promise((done, fail) => {
  window.__post(close);
  requestAnimationFrame(() => setTimeout(() => { then.forEach(window.__post); done(); }, 0));
  setTimeout(() => fail(Error('no frame came in 10 s')), 10000);
})"""
# The chat's scroller: whether "New output" and "Loading previous task…" show (a row that
# fades out, on its way out of the page, shows no more), how far it is from its bottom and
# from its top, its width, the height of its last paragraph, and the paragraph at its top
# (the reader's place).  The paragraphs are the transcript's Markdown without the progress
# report of the Task Info line, which stands folded after the task's text.
_CHAT = """() => {
  const out = document.getElementById('output');
  const top = out.getBoundingClientRect().top;
  const texts = Array.from(out.querySelectorAll('.md-body:not(#meta-info-content)'));
  const reading = texts.find(el => el.getBoundingClientRect().bottom > top + 1);
  return {pill: !document.querySelector('.new-output-btn').hidden,
          loading: !!document.querySelector('#adjacent-loader:not([data-leaving])'),
          away: out.scrollHeight - out.clientHeight - out.scrollTop, top: out.scrollTop,
          width: out.getBoundingClientRect().width,
          last: texts.length ? texts[texts.length - 1].getBoundingClientRect().height : 0,
          reading: reading ? reading.textContent.slice(0, 13) : ''};
}"""
# Wait until the chat has kept its width for five frames: a new width eases in.  Fails
# when the width has not settled in 10 s.
_SETTLED = """() => new Promise((done, fail) => {
  setTimeout(() => fail(Error('the chat width did not settle in 10 s')), 10000);
  const out = document.getElementById('output');
  let width = -1, frames = 0;
  const look = () => {
    const now = out.getBoundingClientRect().width;
    frames = now === width ? frames + 1 : 0;
    width = now;
    if (frames < 5) requestAnimationFrame(look); else done();
  };
  look();
})"""
# Where the reader scrolls to: the top of the third paragraph, just above the bottom, and
# where the bottom will be without the "Loading…" line of the last panel unfolded.
_THIRD = (
    "out.scrollTop + out.querySelectorAll('.md-body:not(#meta-info-content)')[2]"
    ".getBoundingClientRect().top - out.getBoundingClientRect().top"
)
_NEAR_BOTTOM = "out.scrollHeight - out.clientHeight - 30"
_LINE_ABOVE_BOTTOM = (
    "(line => { line.hidden = true; const top = out.scrollHeight - out.clientHeight;"
    " line.hidden = false; return top; })([...out.querySelectorAll('.lazy-note')].pop())"
)
# On a daemon's page: the top of the third paragraph its task said (each stands in the panel
# of its step, after the panels of the prompts), and whether the transcript shows a text.
_OUT = "const out = document.getElementById('output');"
_THIRD_SAID = (
    "out.scrollTop + out.querySelectorAll('.llm-panel .md-body')[2]"
    ".getBoundingClientRect().top - out.getBoundingClientRect().top"
)
_SHOWS = "text => document.getElementById('output').textContent.includes(text)"
# Seconds the stand-in model keeps a step's request for its line (``_next_step``).  No step of
# a test waits for them to pass: they end a task whose test has left it.
_STEP_HOLD_S = 60


def _open_page(browser: Browser) -> Page:
    """Open the app's page, 1280 px wide, with the Browser tab's script, over the stubs of
    ``_build_test_page`` (no daemon behind it, Markdown shown as its source).  The caller
    closes the page's context; a page that does not open leaves none behind."""
    head = (
        f"<style>{(_MEDIA_DIR / 'remote-codex.css').read_text(encoding='utf-8')}</style>"
        f"<script>{(_MEDIA_DIR / 'browserTab.js').read_text(encoding='utf-8')}</script></head>"
    )
    context = browser.new_context(viewport={"width": 1280, "height": 800})
    try:
        page = context.new_page()
        page.set_content(_build_test_page().replace("</head>", head, 1), wait_until="load")
        page.evaluate(
            "() => { document.getElementById('app').style.display = '';"
            " document.getElementById('kiss-server-loading').style.display = 'none'; }"
        )
        assert page.evaluate("() => window.__iifeError") is None
        turn_compact_mode_off(page)
    except BaseException:
        context.close()
        raise
    return page


def _chat(page: Page) -> dict[str, Any]:
    """Let the chat's width settle and return the chat's state (``_CHAT``)."""
    page.evaluate(_SETTLED)
    chat: dict[str, Any] = page.evaluate(_CHAT)
    return chat


def _post(page: Page, script: str, event: Any) -> dict[str, Any]:
    """Send the page ``event`` through ``script`` and return the chat once it has settled."""
    page.evaluate(script, event)
    return _chat(page)


def _said(texts: list[str], **where: str) -> list[dict[str, str]]:
    """The events of a task that says each of ``texts`` as a paragraph of its output."""
    events: list[dict[str, str]] = []
    for text in texts:
        events += [{"type": "text_delta", "text": text, **where}, {"type": "text_end", **where}]
    return events


def _say(page: Page, *texts: str) -> dict[str, Any]:
    """Stream each of ``texts`` into the chat on screen as a paragraph of its task's output."""
    tab = page.evaluate("() => window._testApi.getActiveTabId()")
    return _post(page, _EACH, _said(list(texts), tabId=tab))


def _replay(tab: str, events: list[dict[str, Any]]) -> dict[str, Any]:
    """The replay of the task of ``tab``'s chat: a ``task_events`` message with ``events``."""
    return {"type": "task_events", "tabId": tab, "chat_id": "chat", "task_id": "42",
            "task": "Describe the fox.", "events": events}


def _finished(task_id: str, result: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The two pieces the daemon's lazy replay cuts the events of a finished task into, here
    a task that said ``_PARAGRAPHS`` and ended with ``result``: the piece it sends first, the
    result beside a Trajectory panel that comes empty (its handle names the ``seq`` of the
    task's last event, which the daemon counts from 0), and that panel's events, which the
    page asks for once the reader unfolds the panel.  The daemon, which reads a finished task
    from its database, sends the task's settings at the head of the first piece and each
    stored event with its time stamps; these events were never stored and have neither."""
    events: list[dict[str, Any]] = [
        *_said(_PARAGRAPHS), {"type": "result", "success": True, "text": result}]
    source = lazy_replay.Recorded(events)
    first = source.plan.finished(task_id, len(events) - 1)
    return (_lazy_piece_events(source, first, task_id),
            _lazy_piece_events(source, source.plan.outline(live=False), task_id))


def _scroll_to(page: Page, top: str) -> dict[str, Any]:
    """Scroll the chat, as its reader does, to the offset the expression ``top`` gives."""
    return _post(page, f"() => {{ const out = document.getElementById('output');"
                       f" out.scrollTop = {top}; }}", {})


def _loading(page: Page) -> dict[str, Any]:
    """Wait for "Loading next task…", which shows once the task has taken a moment to load,
    and return the chat with that row in it."""
    page.wait_for_selector("#adjacent-loader:not([data-leaving])", state="attached")
    return _chat(page)


def _resize(page: Page, width: int, height: int = 800) -> dict[str, Any]:
    """Make the window ``width`` x ``height`` pixels and return the chat once it has settled."""
    page.set_viewport_size({"width": width, "height": height})
    return _chat(page)


def _one_line_width(page: Page) -> int:
    """Return the narrowest window, in pixels, whose chat shows its last paragraph on one line."""
    wide, narrow = 1512, 1000
    line = _resize(page, wide)["last"]
    while wide - narrow > 1:
        middle = (wide + narrow) // 2
        # Even a resize taken up entirely by the side panes can rewrap
        # the text briefly, before the panes take their new widths.
        chat = _resize(page, middle)
        assert not chat["pill"] and chat["away"] <= 1, (middle, chat)
        if chat["last"] > line:
            narrow = middle
        else:
            wide = middle
    return wide


@dataclasses.dataclass
class _Relay:
    """What stands between a page and its daemon (``_open_relayed_window``).  Every frame
    goes on as it is, those the daemon sent in one bundle one by one; the daemon's frames of
    the type ``held`` wait in ``frames``, in the order they came, until ``_release`` sends
    them on to ``page_side``, the page's end.
    ``passed`` lists the daemon's text frames that went on to the page, in their order: the
    frames ``await_frame`` and ``received_so_far`` read for this window."""

    held: str
    frames: list[str | bytes] = dataclasses.field(default_factory=list)
    passed: list[str] = dataclasses.field(default_factory=list)
    released: bool = False
    page_side: WebSocketRoute | None = None


def _frame_type(frame: str | bytes) -> str:
    """The ``type`` of the event in ``frame``, a JSON object of a daemon; "" for another frame."""
    if isinstance(frame, str) and frame.startswith("{"):
        return str(json.loads(frame).get("type", ""))
    return ""


def _pass_on(relay: _Relay, frame: str | bytes) -> None:
    """Send the page ``frame``, which its daemon sent, and note it among those that went on."""
    assert relay.page_side is not None
    relay.page_side.send(frame)
    if isinstance(frame, str):
        relay.passed.append(frame)


def _pass_or_hold(relay: _Relay, message: str | bytes) -> None:
    """Send the page each frame of ``message``, which its daemon sent (one frame, or the
    frames of a bundle: ``bundle_frames``), or keep the frame when ``relay`` holds its type."""
    for frame in bundle_frames(message):
        if relay.released or _frame_type(frame) != relay.held:
            _pass_on(relay, frame)
        else:
            relay.frames.append(frame)


def _connect(relay: _Relay, page_side: WebSocketRoute) -> None:
    """Connect the socket a page opens to its daemon: what the page sends goes on as it is
    (Playwright forwards it), what the daemon sends goes through ``_pass_or_hold``."""
    relay.page_side = page_side
    page_side.connect_to_server().on_message(functools.partial(_pass_or_hold, relay))


def _release(relay: _Relay) -> None:
    """Send the page the frames ``relay`` kept, in their order, and keep none from now on.  A
    frame of that type that comes while they go joins the list, and so goes after them."""
    for frame in relay.frames:
        _pass_on(relay, frame)
    relay.frames.clear()
    relay.released = True


def _open_relayed_window(browser: Browser, first: Page, relay: _Relay) -> Page:
    """Open one more window of the daemon of ``first``, 1280 px wide, whose socket goes
    through ``relay``.  It is handed over once the daemon has answered it (its ``focusInput``
    follows the frames that name the model), it names the model ``first`` names and its
    reader has closed the Tips panel, which the served page opens above the chat of a browser
    that has not seen them.  The row they stood in gives its room to the chat in steps
    (main.js ``moveRow``): the window is handed over once the pane is at rest
    (``_AT_REST_JS``).  The caller closes the page."""
    page = browser.new_page(ignore_https_errors=True, viewport={"width": 1280, "height": 800})
    try:
        page.route_web_socket(re.compile(""), functools.partial(_connect, relay))
        goto_retrying_network_change(page, first.url)
        # The daemon serves the window its page and answers the page's ``ready`` (DAEMON_S).
        await_frame(page, relay.passed, "focusInput")
        expect(page.locator("#model-name")).to_have_text(
            first.locator("#model-name").inner_text(), timeout=PAGE_MS)
        tips = page.locator("kiss-tips-panel")
        expect(tips).to_be_visible(timeout=PAGE_MS)
        tips.locator(".tips-close").click()
        expect(tips).to_have_count(0, timeout=PAGE_MS)
        page.wait_for_function(_AT_REST_JS, timeout=PAGE_MS)
    except BaseException:
        page.close()
        raise
    return page


def _next_step(lines: queue.Queue[str], request: dict[str, Any]) -> dict[str, Any]:
    """The stand-in model's answer to ``request``.  To a step of the task (a request that
    offers the ``Bash`` tool): the next of ``lines`` as what the task says, with a command
    that does nothing, so that the task goes on to its next step; ``finish`` for an empty
    line, or when no line has come in ``_STEP_HOLD_S``.  To a request of the daemon about
    the task (its progress report): ``finish`` at once."""
    if "Bash" not in tool_names(request):
        return finish_response("A progress report.")
    try:
        text = lines.get(timeout=_STEP_HOLD_S)
    except queue.Empty:
        text = ""
    if not text:
        return finish_response("Done.")
    step = tool_call_response("Bash", {"command": "true", "description": "Nothing."})
    step["choices"][0]["message"]["content"] = text
    return step


def _tell(page: Page, received: list[str], lines: queue.Queue[str], text: str) -> dict[str, Any]:
    """Have the task that runs on ``_next_step`` say ``text`` and return the chat of ``page``
    once the transcript shows it and has settled.

    The daemon asks the model for the step, streams ``text`` and runs the step's command,
    whose ``tool_result`` is the last frame of the step: the wait for it among ``received``,
    the frames the page was handed, is the daemon's (``await_frame``).  The page has
    ``PAGE_MS`` from there to show the text."""
    seen = received_so_far(page, received)
    lines.put(text)
    await_frame(page, received, "tool_result", seen)
    page.wait_for_function(_SHOWS, arg=text[:40], timeout=PAGE_MS)
    return _chat(page)


def _wheel_to(page: Page, top: str) -> dict[str, Any]:
    """Turn the wheel over the chat, as its reader does, to the offset the expression ``top``
    gives, and return the chat once it rests there and has settled.  The scroll is the
    page's alone (``PAGE_MS``): no daemon has a part in it."""
    box = page.locator("#output").bounding_box()
    assert box is not None
    page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    page.mouse.wheel(
        0, page.evaluate(f"() => {{ {_OUT} return Math.round({top}) - out.scrollTop; }}"))
    page.wait_for_function(
        f"() => {{ {_OUT} return Math.abs(Math.round({top}) - out.scrollTop) <= 1; }}",
        timeout=PAGE_MS)
    return _chat(page)


def _lists(name: str, listing: dict[str, Any]) -> bool:
    """Whether ``listing``, a daemon's ``dirListing`` event, has an entry called ``name``."""
    return any(entry.get("name") == name for entry in listing.get("entries", []))


def _open_file(page: Page, received: list[str], name: str) -> dict[str, Any]:
    """Open the file ``name`` of the daemon's work dir from the Explorer panel, as a reader
    does, and return the chat once the file's tab shows beside it and it has settled.

    The daemon lists its work dir for the panel (``dirListing``) and reads the file for the
    tab (``fileContent``): the waits for those two among ``received``, the frames the page
    was handed, are the daemon's (``await_frame``).  The page has ``PAGE_MS`` from each to
    show the file's row and the file's tab."""
    _show_view(page, "explorer")
    # The panel keeps the rows of a listing it has: any listing that names the file will do.
    await_frame(page, received, "dirListing", where=functools.partial(_lists, name))
    seen = received_so_far(page, received)
    page.locator("#explorer-tree .explorer-row.is-file", has_text=name).click(timeout=PAGE_MS)
    await_frame(page, received, "fileContent", seen, name=name)
    # The Explorer is an app of the side panel and has no content tab: the one view beside
    # the chat is the file's.
    expect(
        page.locator("body.content-pane-open .content-tab-view:visible")
    ).to_be_visible(timeout=PAGE_MS)
    return _chat(page)


def _close_file(page: Page) -> dict[str, Any]:
    """Close the content tab beside the chat, the file's, with its close button and return
    the chat once the tab's pane has gone and the chat has settled.  The Explorer stays open
    in the side panel: it has no tab to close.  Closing a tab is the page's alone
    (``PAGE_MS``): it asks its daemon nothing."""
    # A locator's click is strict: a second content tab would fail it.
    page.locator("#content-tab-list .chat-tab-close").click()
    expect(page.locator("body.content-pane-open")).to_have_count(0, timeout=PAGE_MS)
    return _chat(page)


def test_a_chat_of_a_daemon_follows_its_end_beside_a_content_tab(
    daemon_browser: Browser, tmp_path: Path,  # noqa: F811
) -> None:
    """On a daemon's page, a running chat follows its end across changes of its layout, and
    a reader keeps the place.

    The task runs on a stand-in model and says a paragraph a step (``_next_step``); the
    content tab is a file of the daemon's work dir, opened from the Explorer panel; the
    reader scrolls with the wheel.  The daemon's answer that no task came before this one
    waits in a relay of the page's socket (``_Relay``) until the test sends it on, so
    "Loading previous task…" stays above the transcript meanwhile.

    A step that the daemon has a part in waits for the daemon's frame that ends it, among
    those the relay handed the page (``await_frame``), and gives the page ``PAGE_MS`` from
    there; a step of the page's alone has ``PAGE_MS``.
    """
    # The daemon works in the folder the suite names for the test (``_isolated_default_workdir``).
    Path(os.environ["KISS_WORKDIR"], "notes.txt").write_text("A note.\n", encoding="utf-8")
    lines: queue.Queue[str] = queue.Queue()
    relay = _Relay("adjacent_task_events")
    received = relay.passed
    model = StandInModelServer(functools.partial(_next_step, lines))
    try:
        with daemon_page(
            daemon_browser, tmp_path / "daemon", [], model_url=model.url
        ) as (first, _sent):
            page = _open_relayed_window(daemon_browser, first, relay)
            try:
                # No task yet: in a window too short for it, the welcome page stays at its top.
                chat = _resize(page, 1280, 250)
                assert chat["top"] == 0 and chat["away"] > 1, chat
                _resize(page, 1280)

                # A task runs; its reader turns Compact mode off to read all it says.  Where
                # its chat starts to overflow, the page asks for the task before it and puts
                # "Loading previous task…" above the transcript, where the row stays (the
                # daemon's answer waits in the relay): the chat stays at its end.
                seen = received_so_far(page, received)
                start_task(page, "Describe the fox.")
                # The daemon starts the task: its ``clear`` opens the task's transcript.
                await_frame(page, received, "clear", seen)
                expect(page.locator("#output .task-panel")).to_be_visible(timeout=PAGE_MS)
                turn_compact_mode_off(page)
                texts = _PARAGRAPHS[:12]
                chat = _chat(page)
                while not chat["loading"]:
                    chat = _tell(page, received, lines, texts.pop(0))
                assert chat["away"] <= 1, chat
                for text in texts:
                    chat = _tell(page, received, lines, text)
                assert chat["loading"] and not chat["pill"] and chat["away"] <= 1, chat

                # A file opens in a content tab beside the running chat, which wraps anew: it
                # is still at its tail, and stays there.  So it does when the tab closes, the
                # page learns that no task came before this one (the row goes), and the tab
                # opens again.
                beside = _open_file(page, received, "notes.txt")
                assert beside["width"] < chat["width"] and beside["last"] > chat["last"], beside
                assert not beside["pill"] and beside["away"] <= 1, beside
                chat = _tell(page, received, lines, "One more line after the tab opened.")
                assert not chat["pill"] and chat["away"] <= 1, chat
                chat = _close_file(page)
                assert chat["loading"] and not chat["pill"] and chat["away"] <= 1, chat
                _release(relay)
                # The daemon's answer has gone on to the page: none of its kind went before.
                await_frame(page, received, "adjacent_task_events", direction="prev")
                expect(page.locator("#adjacent-loader")).to_have_count(0, timeout=PAGE_MS)
                _open_file(page, received, "notes.txt")
                chat = _tell(page, received, lines, "One more line after the tab opened again.")
                assert not (chat["pill"] or chat["loading"]) and chat["away"] <= 1, chat

                # The window narrows and the chat stays at its end; only then the reader
                # scrolls up: that scroll is the reader's, so the output that arrives below
                # is announced, not followed.  The window widens again: the place is kept.
                assert _resize(page, 1270)["away"] <= 1
                place = _wheel_to(page, _THIRD_SAID)["reading"]
                assert place == "Paragraph 2. "
                chat = _tell(page, received, lines, "A line the reader does not see yet.")
                assert chat["pill"] and chat["away"] > 1 and chat["reading"] == place, chat
                chat = _resize(page, 1280)
                assert chat["pill"] and chat["away"] > 1 and chat["reading"] == place, chat

                # The reader stops just above the bottom; the tab closes, and the wider,
                # shorter chat rests at its bottom: it follows again.  So it does when the
                # reader stops there once more and the window grows by as much, which
                # scrolls nothing.
                assert _wheel_to(page, _NEAR_BOTTOM)["pill"]
                chat = _close_file(page)
                assert not chat["pill"] and chat["away"] <= 1, chat
                chat = _tell(page, received, lines, "A line the reader sees at once.")
                assert not chat["pill"] and chat["away"] <= 1, chat
                _wheel_to(page, _NEAR_BOTTOM)
                held = _tell(page, received, lines, "A line below the reader.")
                chat = _resize(page, 1280, 800 + held["away"])
                assert held["pill"] and chat["top"] == held["top"], (held, chat)
                assert not chat["pill"] and chat["away"] <= 1, chat
            finally:
                page.close()
    finally:
        # The task's next step, if one waits for a line, ends the task.
        lines.put("")
        model.stop()


def test_a_new_wrapping_of_the_chat_is_not_taken_for_its_reader_scrolling(
    _browser: Browser,
) -> None:
    """A chat follows its end across changes of its layout; a reader keeps the place.

    On the static copy of the page, for the steps the test above does not make on a daemon's
    page; the steps between them bring the page to where those start.

    - A tab that opens with the page laid out in the same turn (``_OPEN_TAB``), and one that
      closes and opens again right after the next frame, with the daemon's word on the task
      before on either side of it (``_REOPEN_TAB``).  A daemon sends ``openBrowserTab`` and
      ``closeBrowserTab`` as its browser reports a page (``server/browser_tab.py:1965``,
      ``:2022``), each in a frame of its own, and a reader's clicks are frames apart:
      neither puts two of them in one turn of the page.
    - The server that goes away and comes back under a task that lives.  ``daemonStatus`` is
      the page's own word for its socket (``webapp/media/transport.js:1001``, ``:1067``), no
      daemon sends it; a daemon in another process ends a socket only by stopping, which
      ends its task, and the page calls a silent socket lost after 45 s only
      (``transport.js:510``).
    - The window that narrows by one pixel under forty paragraphs.  On a daemon's page the
      search for that width, which widens the window from 1256 to 1384 px, leaves the
      following chat 252 px above its end, held: reported, not fixed here.
    - Not moved yet: all from the picture on (the lazy replays of finished tasks, the tasks
      that join below, the pictures that come late).  A daemon sends each of those events
      (``server/server.py:4145``, ``:5724``, ``server/web_server.py:11128``, ``:11179``); the
      test would hold several of its answers back in a relay as the test above holds one.
    """
    page = _open_page(_browser)
    try:
        tab = page.evaluate("() => window._testApi.getActiveTabId()")
        running = {"type": "status", "running": True, "attached": True, "tabId": tab}

        # A task runs.  Where its chat starts to overflow, the page asks for the task before
        # it and puts "Loading previous task…" above the transcript: the chat stays at its end.
        _post(page, _PLAIN, running)
        chat = _post(page, _PLAIN, _replay(tab, []))
        texts = _PARAGRAPHS[:12]
        while not chat["loading"]:
            chat = _say(page, texts.pop(0))
        assert chat["away"] <= 1, chat
        chat = _say(page, *texts)
        assert not chat["pill"] and chat["away"] <= 1, chat

        # A Browser tab opens beside the running chat, which wraps anew: it is still at its
        # tail, and stays there.  So it does when the tab closes and opens again at once,
        # whether the page learns that no task came before this one (the row goes) just
        # before the tab opens again or just after.
        opened = {**_BROWSER_TAB, "tab_id": "browser__1"}
        closed = {"type": "closeBrowserTab", "tab_id": "browser__1"}
        no_earlier = {"type": "adjacent_task_events", "tabId": tab, "direction": "prev"}
        chat = _post(page, _OPEN_TAB, opened)
        assert not chat["pill"] and chat["away"] <= 1, chat
        chat = _say(page, "One more line after the tab opened.")
        assert not chat["pill"] and chat["away"] <= 1, chat
        for again in ([no_earlier, opened], [opened, no_earlier]):
            _post(page, _REOPEN_TAB, [closed, *again])
            chat = _say(page, "One more line after the tab opened again.")
            assert not (chat["pill"] or chat["loading"]) and chat["away"] <= 1, chat

        # The window narrows and the chat stays at its end; only then the reader scrolls up:
        # that scroll is the reader's, so the output that arrives below is announced, not
        # followed.
        assert _resize(page, 1270)["away"] <= 1
        place = _scroll_to(page, _THIRD)["reading"]
        assert place == "Paragraph 2. "
        chat = _say(page, "A line the reader does not see yet.")
        assert chat["pill"] and chat["away"] > 1 and chat["reading"] == place, chat
        # The window widens again, and the server goes away and comes back (the app is
        # hidden meanwhile): the reader's place is kept.
        _resize(page, 1280)
        _post(page, _PLAIN, {"type": "daemonStatus", "connected": False})
        chat = _post(page, _PLAIN, {"type": "daemonStatus", "connected": True})
        assert chat["pill"] and chat["away"] > 1 and chat["reading"] == place, chat

        # The reader stops just above the bottom; the tab closes, and the wider, shorter
        # chat rests at its bottom: it follows again.  So it does when the reader stops
        # there once more and the window grows by as much, which scrolls nothing.
        assert _scroll_to(page, _NEAR_BOTTOM)["pill"]
        chat = _post(page, _PLAIN, closed)
        assert not chat["pill"] and chat["away"] <= 1, chat
        chat = _say(page, "A line the reader sees at once.")
        assert not chat["pill"] and chat["away"] <= 1, chat
        _scroll_to(page, _NEAR_BOTTOM)
        held = _say(page, "A line below the reader.")
        chat = _resize(page, 1280, 800 + held["away"])
        assert held["pill"] and chat["top"] == held["top"], (held, chat)
        assert not chat["pill"] and chat["away"] <= 1, chat

        # More output arrives at once than the window shows: the chat is at its end.  The
        # window narrows by one pixel and the chat by no more (the panels beside it are
        # whole pixels wide), yet those paragraphs, one line each, wrap anew: the chat is
        # still at its tail, and stays there.
        chat = _say(page, *[_PARAGRAPH[:102]] * 40)
        assert not chat["pill"] and chat["away"] <= 1, chat
        width = _one_line_width(page)
        one, two = _resize(page, width), _resize(page, width - 1)
        assert 0 < one["width"] - two["width"] <= 1 and two["last"] > one["last"], (one, two)
        assert not two["pill"] and two["away"] <= 1, two
        chat = _say(page, "A line after the paragraphs wrapped anew.")
        assert not chat["pill"] and chat["away"] <= 1, chat

        # The task shows a picture and ends, and its reader unfolds its trajectory to read on
        # at its end.  There the reader enlarges the picture, which scrolls nothing: the
        # place is no longer the chat's end, and a narrower window leaves the reader there.
        # The reader goes to the end again.  A Browser tab opens beside the chat and nobody
        # scrolls: the end stays in view, and when a reconnect finds the chat's next task
        # running and replays it, that task's output is followed, more than a window below
        # the place a lock would have kept.
        _post(page, _PLAIN, {**_PICTURE, "tabId": tab})
        _post(page, _PLAIN, {"type": "result", "success": True, "tabId": tab, "text": "Done."})
        _post(page, _PLAIN, {**running, "running": False})
        page.evaluate(_CLICK, ".trajectory-h")
        at_end = _scroll_to(page, "out.scrollHeight")
        chat = _post(page, _CLICK, ".tr-img")
        assert at_end["away"] <= 1 and chat["top"] == at_end["top"], (at_end, chat)
        assert _resize(page, 1100)["away"] > 1, "enlarged"
        _scroll_to(page, "out.scrollHeight")
        beside = _post(page, _PLAIN, opened)
        _post(page, _PLAIN, running)
        _post(page, _PLAIN, _replay(tab, _said(_PARAGRAPHS * 5)))
        chat = _say(page, "The next task's first line.")
        assert beside["away"] <= 1 and not chat["pill"] and chat["away"] <= 1, (beside, chat)
        assert chat["top"] > beside["top"] + 800, (beside, chat)

        # That task is over.  Its chat and a second one are opened on their finished tasks
        # (none came before either), of which the daemon first sends the result.  The reader
        # switches to one and then the other: each lands off its top and more than a window
        # above its end (on its task's text), and a narrower window leaves the second where it
        # landed.  In each chat the reader unfolds the task's trajectory, which the daemon does
        # not send yet.
        result = "\n\n".join(_PARAGRAPHS)
        first, trajectory_42 = _finished("42", result)
        _post(page, _PLAIN, {**running, "running": False})
        _post(page, _PLAIN, _replay(tab, first))
        _post(page, _PLAIN, no_earlier)
        page.evaluate(_CLICK, ".trajectory-h")
        page.evaluate("() => window._testApi.createNewTab()")
        other = page.evaluate("() => window._testApi.getActiveTabId()")
        first, trajectory_43 = _finished("43", result)
        _post(page, _PLAIN, {**_replay(other, first), "chat_id": "other", "task_id": "43"})
        _post(page, _PLAIN, {**no_earlier, "tabId": other})
        for chat_tab in (tab, other):
            page.evaluate("id => window._testApi.switchToTab(id)", chat_tab)
            landed = _chat(page)
            assert landed["away"] > 800 and landed["top"] > 0, landed
        chat = _resize(page, 1060)
        assert chat["top"] == landed["top"], (landed, chat)
        page.evaluate(_CLICK, ".trajectory-h")

        # The reader scrolls to the bottom, where the page asks for the thread's next task
        # and, as the task takes its time, puts "Loading next task…" below: the chat is that
        # row short of its end now.
        # The daemon sends the first chat's trajectory (that chat is not on screen) and then
        # the next task, which takes the row's place.  Neither scrolls anything: the place
        # is no longer the chat's end, and a narrower window leaves the reader there.
        no_later = {**no_earlier, "tabId": other, "direction": "next"}
        _scroll_to(page, "out.scrollHeight")
        bottom = _loading(page)
        _post(page, _FILL, ["42", trajectory_42])
        first, trajectory_44 = _finished("44", "Done.")
        chat = _post(page, _PLAIN, {**no_later, "task_id": "44", "task": "Describe the dog.",
                                    "events": first})
        assert bottom["loading"] and bottom["away"] > 1, bottom
        assert chat["top"] == bottom["top"], (bottom, chat)
        assert _resize(page, 1040)["away"] > 1, "the reader is not held above the next task"
        # The reader scrolls to the bottom again, which brings the row back (the page asks
        # for the task after that one).  From the bottom of the row the reader unfolds the
        # next task's trajectory, and from the bottom once more the daemon sends it.  Neither
        # scrolls: each time the place is no longer the chat's end, and a narrower window
        # leaves the reader there.
        _scroll_to(page, "out.scrollHeight")
        _loading(page)
        for width, act, script, what in ((1020, "unfolded", _CLICK, ".trajectory-h"),
                                         (1000, "sent", _FILL, ["44", trajectory_44])):
            at_bottom = _scroll_to(page, "out.scrollHeight")
            chat = _post(page, script, what)
            assert at_bottom["loading"] and at_bottom["away"] <= 1, at_bottom
            assert chat["top"] == at_bottom["top"] and _resize(page, width)["away"] > 1, act
        # The task after that one comes below, in the row's place.  Its reader unfolds its
        # trajectory too, scrolls to the bottom (the row is back) and stops the height of
        # the trajectory's "Loading…" line above the bottom.  The daemon has no events for
        # that trajectory: the line goes, which scrolls nothing and leaves the chat at its
        # bottom.  It follows its end again: a narrower window leaves it there.
        first, _ = _finished("45", "Done.")
        _post(page, _PLAIN, {**no_later, "task_id": "45", "task": "Describe the cat.",
                             "events": first})
        page.evaluate(_CLICK, ".trajectory-h")
        _scroll_to(page, "out.scrollHeight")
        _loading(page)
        held = _scroll_to(page, _LINE_ABOVE_BOTTOM)
        chat = _post(page, _FILL, ["45", []])
        assert held["loading"] and held["away"] > 1, held
        assert chat["top"] == held["top"] and chat["away"] <= 1, (held, chat)
        assert _resize(page, 900)["away"] <= 1, "the chat is held at its bottom"
        # The Browser tab closes: the chat is at its bottom, below the row.  The tab opens
        # and the page learns at once that no task follows (the row goes): the chat is at
        # its end.  It still is when the daemon sends the trajectory of the chat's first
        # task, which the reader unfolded far above.
        chat = _post(page, _PLAIN, closed)
        assert chat["loading"] and chat["away"] <= 1, chat
        chat = _post(page, _EACH, [opened, no_later])
        assert not chat["loading"] and chat["away"] <= 1, chat
        chat = _post(page, _FILL, ["43", trajectory_43])
        assert not chat["pill"] and chat["away"] <= 1, chat

        # A third chat shows a task that still runs.  The daemon's replay only names the four
        # pictures the transcript ends with; the chat lands at its end, and the page asks for
        # the pictures it shows there, all four.  The last one comes and loads in view, after
        # the page was laid out without its placeholder (the chat is at the bottom of a shorter
        # transcript by then), 170 px taller than it: the chat is at its tail.  More output
        # than a window shows takes the pictures above the viewport.  There the third comes,
        # which does not decode (its alt text shows), and the second, which the page has
        # loaded before and which has its size at once: the chat is at its tail each time.
        # The first comes in the turn of one more line, as the server goes away, and loads in
        # a chat that has no box, which is left as it is: when the server is back, the scroll
        # the page made for that line is not taken for its reader's, and the next line is
        # followed.
        page.evaluate("() => window._testApi.createNewTab()")
        third = page.evaluate("() => window._testApi.getActiveTabId()")
        shown: list[dict[str, Any]] = [
            *_said(_PARAGRAPHS), _PICTURE, _PICTURE, _BROKEN, _NEW_PICTURE]
        _post(page, _PLAIN, {**running, "tabId": third})
        landed = _post(page, _PLAIN, {**_replay(third, _lazy_replay_images(shown, "46")),
                                      "chat_id": "third", "task_id": "46"})
        chat = _post(page, _SHOW, ["46", 3, _replay_image(shown, 3), True])
        assert landed["away"] <= 1 and abs(chat["top"] - landed["top"] - 170) <= 1, (landed, chat)
        assert chat["away"] <= 1, chat
        chat = _say(page, *_PARAGRAPHS)
        assert chat["top"] > landed["top"] + 800 and chat["away"] <= 1, (landed, chat)
        for index, frame in ((2, True), (1, False)):
            chat = _post(page, _SHOW, ["46", index, _replay_image(shown, index), frame])
            assert chat["away"] <= 1, (index, chat)
        line = _said(["A line as the server goes away."], tabId=third)
        _post(page, _AWAY, [line, "46", 0, _replay_image(shown, 0), False])
        chat = _say(page, "A line after the pictures.")
        assert not chat["pill"] and chat["away"] <= 1, chat
    finally:
        page.context.close()
