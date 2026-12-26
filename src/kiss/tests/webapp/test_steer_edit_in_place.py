# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here

"""End-to-end check, in Chromium, that the editor of a waiting message stands in its place.

A message typed into a running task waits for the agent with an Edit button
(``addSteerActions`` in ``main.js``).  The editor it opens takes the place of the
message's text in its bubble: the bubble stays at the chat's right edge and as wide as
it was (a short one grows, to no more than a bubble may take), and the text box fills
it and shows all of its text, growing with it up to the height a message's text may
take.  The keyboard stays with the editor while its edit waits for the daemon's answer,
and is on the Edit button after it.  The test reads the boxes Chromium lays out, on a
desktop and on a phone, and what Chromium gives the focus.
"""

from __future__ import annotations

from typing import Any

import pytest
from playwright.sync_api import Browser, Page, sync_playwright

from kiss.tests.conftest import wait_two_frames
from kiss.tests.webapp.test_chat_follows_beside_content_tab import _PLAIN, _replay
from kiss.tests.webapp.test_sticky_task_prompt import _load

_HEIGHT = 800
_TEXTS = {
    "short": "ok",
    "long": "and mind the tests, please: every one of them, the slow ones too, " * 3,
    "huge": "\n".join(f"line {index} of a very long message" for index in range(60)),
}
# The bubble of each message and, once its editor is open, the editor's text box: how
# far the bubble's edges are inside the chat's and how wide it is; how far the text
# box's edges are inside the bubble's, how tall it is and how much of its text does
# not show in it.
_LOOK = """() => {
  const view = document.getElementById('output').getBoundingClientRect();
  return [...document.querySelectorAll('#output .user-msg')].map(panel => {
    const bubble = panel.getBoundingClientRect();
    const input = panel.querySelector('.steer-edit-input');
    const box = input && input.getBoundingClientRect();
    return {
      left: bubble.left - view.left, right: view.right - bubble.right, width: bubble.width,
      inset: box && [box.left - bubble.left, bubble.right - box.right],
      height: box && box.height, unseen: input && input.scrollHeight - input.clientHeight,
    };
  });
}"""
_EDIT_ALL = "() => document.querySelectorAll('#output .steer-edit').forEach(b => b.click())"
# The classes of the element that has the keyboard.
_FOCUSED = "() => document.activeElement.className"
# The last edit the page sent to the daemon.
_SENT = "() => window.__postedMessages.filter(m => m.type === 'editSteerMessage').pop()"


def _waiting(browser: Browser, width: int, texts: list[str]) -> tuple[Page, str]:
    """Open the app ``width`` px wide on a running task that ``texts``, typed into it,
    wait for; return the page and its tab's id."""
    context = browser.new_context(has_touch=True, viewport={"width": width, "height": _HEIGHT})
    page = context.new_page()
    _load(page)
    tab: str = page.evaluate("() => window._testApi.getActiveTabId()")
    page.evaluate(_PLAIN, {"type": "status", "running": True, "attached": True, "tabId": tab})
    page.evaluate(_PLAIN, _replay(tab, []))
    for index, text in enumerate(texts):
        message = {"type": "prompt", "steer": True, "queued": True, "text": text}
        page.evaluate(_PLAIN, {**message, "promptIds": [f"p-{index}"], "tabId": tab})
    return page, tab


def _look(page: Page) -> dict[str, dict[str, Any]]:
    """Let two frames pass and return what ``_LOOK`` sees of each message of ``_TEXTS``."""
    wait_two_frames(page)
    return dict(zip(_TEXTS, page.evaluate(_LOOK)))


@pytest.mark.parametrize("width", [1280, 390])
def test_the_editor_of_a_waiting_message_takes_the_place_of_its_text(width: int) -> None:
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        page, _ = _waiting(browser, width, list(_TEXTS.values()))
        read = _look(page)
        page.evaluate(_EDIT_ALL)
        editing = _look(page)
        for name, bubble in editing.items():
            # The bubble stays where it was, inside the chat, and the text box fills it.
            assert bubble["right"] == pytest.approx(read[name]["right"], abs=0.5), name
            assert bubble["left"] >= 0, name
            assert bubble["width"] >= read[name]["width"] - 0.5, name
            assert bubble["inset"][0] == pytest.approx(bubble["inset"][1], abs=0.5), name
            assert 0 < bubble["inset"][0] <= 16, name
        # A bubble as wide as a bubble gets keeps its width; a short one grows, to no
        # more than that.  Each text box shows all of its text ...
        widest = read["long"]["width"]
        assert editing["long"]["width"] == pytest.approx(widest, abs=0.5)
        assert read["short"]["width"] + 50 < editing["short"]["width"] <= widest + 0.5
        assert (editing["short"]["unseen"], editing["long"]["unseen"]) == (0, 0)
        assert editing["long"]["height"] > editing["short"]["height"]
        # ... up to the height a message's text may take: the rest scrolls in the box.
        assert editing["huge"]["height"] == pytest.approx(0.6 * _HEIGHT, abs=1)
        assert editing["huge"]["unseen"] > 0
        # The box grows with what is typed (Shift+Enter breaks the line).
        page.locator("#output .steer-edit-input").first.focus()
        for line in ("a second line", "a third"):
            page.keyboard.press("Shift+Enter")
            page.keyboard.type(line)
        typed = _look(page)["short"]
        assert typed["height"] > editing["short"]["height"] + 30
        assert typed["unseen"] == 0
        browser.close()


def test_the_keyboard_stays_with_the_editor_until_the_daemon_answers() -> None:
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        page, tab = _waiting(browser, 1280, ["mind the tests"])
        page.click("#output .steer-edit")
        page.keyboard.type(", please")
        # Save pressed as a button, which is then disabled: the keyboard is in the
        # locked text box, not lost to the page.
        page.keyboard.press("Tab")
        page.keyboard.press("Tab")
        assert "steer-edit-save" in page.evaluate(_FOCUSED)
        page.keyboard.press("Space")
        wait_two_frames(page)
        assert page.evaluate(_FOCUSED) == "steer-edit-input"
        sent = page.evaluate(_SENT)
        assert (sent["promptIds"], sent["text"]) == (["p-0"], "mind the tests, please")
        # The daemon's answer to this edit closes the editor: the keyboard is on Edit.
        page.evaluate(_PLAIN, {**sent, "type": "steer_edited", "steer": True, "tabId": tab})
        wait_two_frames(page)
        assert page.locator("#output .steer-edit-box").count() == 0
        assert page.locator("#output .user-msg .task-panel-text").inner_text() == sent["text"]
        assert "steer-edit" in page.evaluate(_FOCUSED).split()
        browser.close()
