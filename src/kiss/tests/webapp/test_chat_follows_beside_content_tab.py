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
"""

from __future__ import annotations

import base64
from typing import Any

from playwright.sync_api import Browser, Page, sync_playwright

from kiss.server import lazy_replay
from kiss.server.server import _lazy_piece_events, _lazy_replay_images, _replay_image
from kiss.tests.conftest import turn_compact_mode_off
from kiss.tests.webapp.test_history_failed_red_cross import _MEDIA_DIR, _build_test_page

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
# height yet, only its border.  Settles once the picture has loaded, or has failed to.
_SHOW = """([task, index, image, frame]) => new Promise(done => {
  const asked = window.__postedMessages.find(
    m => m.type === 'getReplayImage' && m.taskId === task && m.index === index);
  const picture = document.querySelector(`#output img[data-replay-index="${index}"]`);
  picture.addEventListener('load', () => done());
  picture.addEventListener('error', () => done());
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
_REOPEN_TAB = """([close, ...then]) => new Promise(done => {
  window.__post(close);
  requestAnimationFrame(() => setTimeout(() => { then.forEach(window.__post); done(); }, 0));
})"""
# The chat's scroller: whether "New output" and "Loading previous task…" show, how far it
# is from its bottom and from its top, its width, the height of its last paragraph, and
# the paragraph at its top (the reader's place).  The paragraphs are the transcript's
# Markdown without the progress report of the Task Info line, which stands folded after
# the task's text.
_CHAT = """() => {
  const out = document.getElementById('output');
  const top = out.getBoundingClientRect().top;
  const texts = Array.from(out.querySelectorAll('.md-body:not(#meta-info-content)'));
  const reading = texts.find(el => el.getBoundingClientRect().bottom > top + 1);
  return {pill: !document.querySelector('.new-output-btn').hidden,
          loading: !!document.getElementById('adjacent-loader'),
          away: out.scrollHeight - out.clientHeight - out.scrollTop, top: out.scrollTop,
          width: out.getBoundingClientRect().width,
          last: texts.length ? texts[texts.length - 1].getBoundingClientRect().height : 0,
          reading: reading ? reading.textContent.slice(0, 13) : ''};
}"""
# Wait until the chat has kept its width for five frames: a new width eases in.
_SETTLED = """() => new Promise(done => {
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


def _open_page(browser: Browser) -> Page:
    """Open the app's page, 1280 px wide, with the Browser tab's script, over the stubs of
    ``_build_test_page`` (no daemon behind it, Markdown shown as its source)."""
    head = (
        f"<style>{(_MEDIA_DIR / 'remote-codex.css').read_text(encoding='utf-8')}</style>"
        f"<script>{(_MEDIA_DIR / 'browserTab.js').read_text(encoding='utf-8')}</script></head>"
    )
    page = browser.new_context(viewport={"width": 1280, "height": 800}).new_page()
    page.set_content(_build_test_page().replace("</head>", head, 1), wait_until="load")
    page.evaluate(
        "() => { document.getElementById('app').style.display = '';"
        " document.getElementById('kiss-server-loading').style.display = 'none'; }"
    )
    assert page.evaluate("() => window.__iifeError") is None
    turn_compact_mode_off(page)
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
        if _resize(page, middle)["last"] > line:
            narrow = middle
        else:
            wide = middle
    return wide


def test_a_new_wrapping_of_the_chat_is_not_taken_for_its_reader_scrolling() -> None:
    """A chat follows its end across changes of its layout; a reader keeps the place."""
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        page = _open_page(browser)
        tab = page.evaluate("() => window._testApi.getActiveTabId()")
        running = {"type": "status", "running": True, "attached": True, "tabId": tab}

        # No task yet: in a window too short for it, the welcome page stays at its top.
        chat = _resize(page, 1280, 250)
        assert chat["top"] == 0 and chat["away"] > 1, chat
        _resize(page, 1280)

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
        # and puts "Loading next task…" below: the chat is that row short of its end now.
        # The daemon sends the first chat's trajectory (that chat is not on screen) and then
        # the next task, which takes the row's place.  Neither scrolls anything: the place
        # is no longer the chat's end, and a narrower window leaves the reader there.
        no_later = {**no_earlier, "tabId": other, "direction": "next"}
        bottom = _scroll_to(page, "out.scrollHeight")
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
        browser.close()
