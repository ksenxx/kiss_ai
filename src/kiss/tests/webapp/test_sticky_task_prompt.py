# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here

"""End-to-end check, in Chromium, that the task's text stays at the top of its transcript.

While the reader of a chat is inside a task's transcript, below the task's own panel, a
copy of the panel (the sticky task prompt, ``.sticky-task``) stands at the top of the
chat: as wide as the panel and at its right edge, a long text cut to three lines (to one
in a short chat).  It appears once all of the panel that would show under it has left the
view, the start of the next task of the thread pushes it out through the top, and that
task's text takes its place.  A click on it scrolls to the task's own panel; a wheel
turned or a finger dragged on it scrolls the transcript it lies on.  The test reads the
boxes Chromium lays out, and ends by asking Chromium which of the code (the
``stickytask-coverage`` region of ``main.js``) it ran: all of it.
"""

from __future__ import annotations

from typing import Any

from playwright.sync_api import Browser, CDPSession, Page, sync_playwright

from kiss.tests.webapp.test_chat_follows_beside_content_tab import (
    _EACH,
    _PARAGRAPHS,
    _PLAIN,
    _replay,
    _said,
)
from kiss.tests.webapp.test_history_failed_red_cross import _MEDIA_DIR, _build_test_page

_LONG = "\n".join(f"Line {index} of a long task." for index in range(12))
_FRAMES = "() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)))"
# Scroll the chat to its top.
_TOP = "() => { document.getElementById('output').scrollTop = 0; }"
# The sticky prompt and the task panels of the transcript, measured from the chat's top
# edge (`right`: from its right edge): whether the prompt shows, its text, how many lines
# of it show and whether that is all of them, its box and the point of the window at its
# middle; each panel's text and box; where the task after the one on screen starts; the
# chat's scroll offset and whether "New output" shows.
_LOOK = """() => {
  const out = document.getElementById('output');
  const view = out.getBoundingClientRect();
  const box = el => {
    const r = el.getBoundingClientRect();
    return {top: r.top - view.top, bottom: r.bottom - view.top, width: r.width,
            right: view.right - r.right};
  };
  const sticky = document.querySelector('.sticky-task');
  const text = sticky.querySelector('.sticky-task-text');
  const place = sticky.getBoundingClientRect();
  return {
    shown: !sticky.hidden, text: text.textContent, ...box(sticky),
    middle: [place.left + place.width / 2, place.top + place.height / 2],
    lines: Math.round(text.clientHeight / parseFloat(getComputedStyle(text).lineHeight)),
    cut: text.scrollHeight > text.clientHeight + 1,
    panels: [...out.querySelectorAll('.task-panel')].map(
      panel => ({text: panel.dataset.rawText, ...box(panel)})),
    next: out.lastElementChild.getBoundingClientRect().top - view.top,
    at: out.scrollTop, pill: !document.querySelector('.new-output-btn').hidden,
  };
}"""
# Scroll the chat, as its reader does, so that the top of the task panel `index` is
# `offset` pixels below the chat's top edge.
_PUT = """([index, offset]) => {
  const out = document.getElementById('output');
  const panel = out.querySelectorAll('.task-panel')[index];
  out.scrollTop += panel.getBoundingClientRect().top - out.getBoundingClientRect().top - offset;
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


def _open(browser: Browser) -> tuple[Page, CDPSession]:
    """Open the app's page (``_build_test_page``: no daemon behind it), 1280 px wide, for a
    device with a touch screen, with Chromium counting what it runs of the page's scripts."""
    page = browser.new_context(viewport={"width": 1280, "height": 800}, has_touch=True).new_page()
    cdp = page.context.new_cdp_session(page)
    for command in ("Debugger.enable", "Profiler.enable"):
        cdp.send(command)
    cdp.send("Profiler.startPreciseCoverage", {"callCount": True, "detailed": True})
    head = f"<style>{(_MEDIA_DIR / 'remote-codex.css').read_text(encoding='utf-8')}</style></head>"
    page.set_content(_build_test_page().replace("</head>", head, 1), wait_until="load")
    page.evaluate(
        "() => { document.getElementById('app').style.display = '';"
        " document.getElementById('kiss-server-loading').style.display = 'none'; }"
    )
    assert page.evaluate("() => window.__iifeError") is None
    return page, cdp


def _look(page: Page, script: str = "() => {}", argument: Any = None) -> dict[str, Any]:
    """Run ``script`` in the page, let two frames pass (a scroll is heard a frame later)
    and return what ``_LOOK`` sees."""
    page.evaluate(script, argument)
    page.evaluate(_FRAMES)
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


def _unrun(cdp: CDPSession) -> list[str]:
    """Return the lines of the sticky prompt's code that hold something Chromium did not
    run: a statement, a branch of a condition."""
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
        lines, offset = [], 0
        for line in text[start:end].splitlines(keepends=True):
            if not all(ran[offset:offset + len(line)]):
                lines.append(line.strip())
            offset += len(line)
        return lines
    raise AssertionError("the page ran no script with the region")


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
        # view, and a copy of it stands on the chat's top edge, box for box.
        page.evaluate(_PLAIN, {"type": "status", "running": True, "attached": True, "tabId": tab})
        page.evaluate(_PLAIN, _replay(tab, []))
        seen = _look(page, _EACH, _said(_PARAGRAPHS, tabId=tab))
        (panel,) = seen["panels"]
        height = panel["bottom"] - panel["top"]
        assert panel["bottom"] < 0 and seen["shown"], seen
        assert (seen["text"], seen["cut"]) == ("Describe the fox.", False), seen
        assert (seen["top"], seen["bottom"]) == (0, height), seen
        assert (seen["width"], seen["right"]) == (panel["width"], panel["right"]), seen

        # At the top of the chat the panel shows itself, as it does resting on the top
        # edge; three pixels further, the copy covers what is left of it.
        assert not _look(page, _TOP)["shown"]
        assert not _put(page, 0, 0)["shown"]
        seen = _put(page, 0, -3)
        assert seen["shown"] and (seen["top"], seen["bottom"]) == (0, height), seen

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
        assert _look(page, "() => document.querySelector('.sticky-task').click()")["at"] == 0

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
        assert (seen["width"], seen["right"]) == (
            seen["panels"][0]["width"], seen["panels"][0]["right"]), seen
        # The next task's start pushes the copy out through the chat's top edge: it ends
        # where that task's panel starts, 40 pixels down.
        seen = _put(page, 1, 40)
        start = seen["panels"][1]["top"]
        assert seen["shown"] and seen["text"] == _LONG and abs(start - 40) < 1, seen
        assert (seen["top"], seen["bottom"]) == (start - long_height, start), seen
        # Each task's text takes the place of the one before as its panel leaves the view.
        assert not _put(page, 1, 0)["shown"]
        assert _put(page, 1, -3)["text"] == "Describe the fox."
        # The reader folds what the task said: the task after starts right under it, and
        # pushes the copy out.  Unfolded, with no scroll, it starts far down again and the
        # copy is back in place.
        page.evaluate(_FOLD)
        seen = _put(page, 2, 40)
        assert seen["text"] == "Describe the fox." and 0 < seen["bottom"] < height, seen
        assert seen["bottom"] == seen["next"], seen
        at = seen["at"]
        seen = _look(page, _FOLD)
        assert (seen["at"], seen["top"], seen["shown"]) == (at, 0, True), seen
        assert seen["next"] > 400, seen
        seen = _put(page, 2, -3)
        assert seen["shown"] and (seen["text"], seen["top"]) == ("Count the hens.", 0), seen

        # A short chat spares the room of one line of the long text, and a chat shorter
        # still none; the three lines are back with the room.
        page.set_viewport_size({"width": 1280, "height": 400})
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

        assert _unrun(cdp) == []
        browser.close()
