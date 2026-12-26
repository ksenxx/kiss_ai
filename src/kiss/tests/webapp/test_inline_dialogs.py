# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (module fixtures imported from other test modules are
#   used by param name)
"""End-to-end browser tests: what used to be a dialog opens in the flow of the page.

Nothing of the web app opens as a window over the page any more.  What a
layout decides about that is measured here, in a REAL headless Chromium
against REAL servers (no mocks):

* The help of "Drive my Chrome", the question of "Reset Server" and the
  folder picker of the strip's working directory each open in the flow
  of the page (what follows them moves down): the first two next to the
  control that asked, the picker at the top of the chat pane; and the
  page beside them still takes presses.
* The sign-in panel the daemon asks for (a real ``$KISS_HOME/signin`` hook
  that says "not logged in") opens at the top of the chat pane the same
  way; and with every former dialog open at once (those four, the Settings
  and Inject panels and the tips) nothing is modal or laid over the window.
* The password view of a server with a remote password is the page
  itself while it asks: nothing of the app is laid out behind it and
  nothing is dimmed.  The right password gives the page to the app.

"Reset Server" asks only while a task runs: a real daemon task, which waits
for a file the test writes at its end, runs in the chat the page opens on.

The keyboard paths and the states of each are in the jsdom suites
(``src/kiss/webapp/test``; ``noModalDialogs.test.js`` guards that none
comes back).
"""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Iterator
from concurrent.futures import Future
from typing import Any

import pytest
from playwright.sync_api import expect

from kiss.server.web_server import RemoteAccessServer
from kiss.tests.conftest import goto_retrying_network_change, posix_only
from kiss.tests.server.test_content_tab_file_links import _ServerHarness
from kiss.tests.server.test_signin_window import NOT_LOGGED_IN
from kiss.tests.server.test_terminal_password_save_prompt import (
    _PASSWORD,
    _as_forwarded_visitor,
    _url,
    password_server,  # noqa: F401  (fixture used by param name)
)
from kiss.tests.webapp.test_history_filter_menu import (
    harness,  # noqa: F401  (fixture used by param name)
)
from kiss.tests.webapp.test_history_running_section import (
    _assert_live,
    _start_live_task,
)
from kiss.tests.webapp.test_remote_tricks_sheet_chat_pane import (
    _LAID_OVER_JS,
    _ROW_AT_REST_JS,
    _TAKES_PRESS_JS,
    _open_promptlet_sheet,
    _open_settings,
    _rect,
)
from kiss.tests.webapp.test_signin_window_e2e import (
    hook_home,  # noqa: F401  (fixture used by param name)
)
from kiss.tests.webapp.test_workspace_sections import (
    _open_page,
    _open_workdir_picker,
    browser,  # noqa: F401  (module fixture used by param name)
)

# What stays in use beside whatever opens: the transcript, the
# composer, a Chats row, the Apps section's toggle and the refresh
# button at the foot of the right sidebar.
_BESIDE = [
    "#output", "#task-input", "#new-chat-row",
    "#meta-launcher-section .meta-section-toggle", "#app-refresh-btn",
]

# The grip of the chat pane, in the row of the panes' grips along the top of
# the window, and under it the chat tabs (on show once the chat has a tab
# beside its own): the first row of the chat pane starts where the lower ends.
#
# The held task gets such a tab while the test runs.  The helper the daemon
# asks how far a running task is (``kiss.server.task_update``) is a sub-agent
# with a tab of its own, and it starts once the task has its history row:
# before the page opens or a second after.  The tabs then take their room by
# a glide that moves every row of the pane under them.  So the boxes that are
# compared are read at one instant (``_rects``), and the place of the
# transcript is told from the head of the pane.
_CHAT_HEAD = ('.pane-grip[data-pane="chat"]', "#tab-bar")

_RECTS_JS = "sels => sels.map(sel => document.querySelector(sel).getBoundingClientRect().toJSON())"


def _rects(page, *selectors: str) -> list[dict]:
    """The boxes of *selectors*, all read at one instant."""
    return list(page.evaluate(_RECTS_JS, list(selectors)))


def _under_chat_head(page, *selectors: str) -> tuple[float, list[dict]]:
    """Where the head of the chat pane ends (the bottom of its grip or of its tabs) and the
    boxes of *selectors*, all read at one instant."""
    grip, tabs, *boxes = _rects(page, *_CHAT_HEAD, *selectors)
    return max(float(grip["bottom"]), float(tabs["bottom"])), boxes


def _gap(page, above_sel: str, below_sel: str) -> float:
    """How far under the end of *above_sel* the box of *below_sel* starts."""
    above, below = _rects(page, above_sel, below_sel)
    return float(below["top"] - above["bottom"])


# The password view as the page: the children of #app that still have a
# box beside it, how the view is positioned and painted, and whether a
# press at the middle of the password field lands on the field.
_PASSWORD_VIEW_JS = """() => {
  const app = document.getElementById('app'), view = document.getElementById('auth-modal');
  const field = document.getElementById('auth-modal-input'), box = field.getBoundingClientRect();
  const style = getComputedStyle(view);
  return {
    asksAlone: document.body.classList.contains('auth-view-open'),
    laidOut: [...app.children].filter(el => el !== view && el.getClientRects().length)
      .map(el => el.id || el.className),
    position: style.position,
    background: style.backgroundColor,
    modal: document.querySelectorAll('dialog[open], [aria-modal]').length,
    fieldTakesPress: field === document.elementFromPoint(
      box.left + box.width / 2, box.top + box.height / 2),
    focused: document.activeElement === field,
  };
}"""


@pytest.fixture
def held_task(harness: _ServerHarness) -> Iterator[Future[Any]]:
    """A real daemon task that runs until the test ends; the page opens on its chat."""
    started = threading.Event()
    with contextlib.ExitStack() as stack:
        task, _ = _start_live_task(
            stack, harness, "inline dialogs: wait for the release file",
            "inline-dialogs-chat", started,
        )
        assert started.wait(60), "the real daemon task must start"
        yield task


def _expect_task_runs(page, task: Future[Any]) -> None:
    """The page shows the held task running: its Stop button is on show."""
    _assert_live(task)
    page.wait_for_selector("#stop-btn", state="visible", timeout=60000)


def _assert_inline(page, what: str) -> None:
    """With *what* open nothing is modal or laid over the window, and the page beside it
    (``_BESIDE``) takes a press at the centre of each of its controls."""
    laid = page.evaluate(_LAID_OVER_JS)
    assert laid == {"modal": [], "covering": []}, f"{what}: modal or over the window: {laid}"
    covered = [sel for sel in _BESIDE if not page.evaluate(_TAKES_PRESS_JS, sel)]
    assert covered == [], f"{what} covers {covered}"


def _assert_unfolds_under(page, box_sel: str, above_sel: str, below_sel: str, gap_before: float):
    """*box_sel* lies right under *above_sel*, inside the Settings panel and no wider than
    it, and in its flow: *below_sel* moved down by the box's height from *gap_before*, the
    distance between the two while the box was folded."""
    page.locator(box_sel).scroll_into_view_if_needed()
    box, above, panel, below = _rects(page, box_sel, above_sel, "#settings-panel", below_sel)
    assert 0 <= box["top"] - above["bottom"] <= 16, (above, box)
    assert panel["left"] <= box["left"] and box["right"] <= panel["right"], (panel, box)
    gap = below["top"] - above["bottom"]
    assert gap >= gap_before + box["height"], (gap_before, gap, box)


def test_help_reset_question_and_folder_picker_open_next_to_their_controls(
    browser, harness, held_task,
):
    """Each opens in the flow next to the control that asked; the page beside it takes presses."""
    context, page, _ = _open_page(browser, harness)
    try:
        _open_settings(page, drawer=False)

        # The "?" of "Drive my Chrome" unfolds its help under the boxes it sits among.
        boxes, tips_row = ".config-toggles", "#cfg-chrome-bridge-help + .config-update-row"
        folded = _gap(page, boxes, tips_row)
        ask = page.locator('.config-help-btn[aria-controls="cfg-chrome-bridge-help"]')
        ask.click()
        expect(page.locator("#cfg-chrome-bridge-help")).to_be_visible()
        expect(ask).to_have_attribute("aria-expanded", "true")
        _assert_unfolds_under(page, "#cfg-chrome-bridge-help", boxes, tips_row, folded)
        _assert_inline(page, "the help")

        # "Reset Server" asks, while a task runs, under the row of its button.
        _expect_task_runs(page, held_task)
        row, divider = ".config-update-row:has(#cfg-server-reset-btn)", (
            "#server-reset-confirm-modal ~ .config-divider"
        )
        folded = _gap(page, row, divider)
        page.locator("#cfg-server-reset-btn").click()
        expect(page.locator("#server-reset-confirm-cancel")).to_be_focused()
        _assert_unfolds_under(page, "#server-reset-confirm-modal", row, divider, folded)
        _assert_inline(page, "the reset question")
        page.locator("#settings-panel-close").click()
        expect(page.locator("#server-reset-confirm-modal")).to_be_hidden()

        # "Choose ..." of the strip's working directory opens the folder picker
        # as the first row of the chat pane, under the head of the pane
        # and over the transcript, which it pushes down.  The rows give and
        # take their room in steps: each is read once it has it.
        page.wait_for_function(_ROW_AT_REST_JS, arg="settings-panel")
        closed_head, (closed_chat,) = _under_chat_head(page, "#output")
        closed = closed_chat["top"] - closed_head
        _open_workdir_picker(page)
        page.wait_for_function(_ROW_AT_REST_JS, arg="chat-panels")
        head, (picker, chat) = _under_chat_head(page, "#folder-picker", "#output")
        assert picker["top"] == pytest.approx(head, abs=1), (head, picker)
        assert picker["left"] == pytest.approx(chat["left"], abs=1), (picker, chat)
        assert picker["right"] == pytest.approx(chat["right"], abs=1), (picker, chat)
        assert chat["top"] - head == pytest.approx(closed + picker["height"], abs=1), (
            f"the transcript moved from {closed_chat} under {closed_head}"
            f" to {chat} under {head} and {picker}"
        )
        expect(page.locator("#folder-picker")).to_have_role("region")
        _assert_inline(page, "the folder picker")
        page.locator("#folder-picker .folder-picker-cancel").click()
        expect(page.locator("#folder-picker")).to_be_hidden()
        page.wait_for_function(_ROW_AT_REST_JS, arg="chat-panels")
        head, (chat,) = _under_chat_head(page, "#output")
        assert chat["top"] - head == pytest.approx(closed, abs=1), (head, chat)
    finally:
        context.close()


@posix_only("the stub hook is a bash script")
def test_sign_in_panel_and_every_former_dialog_at_once_cover_nothing(
    browser, harness, hook_home, held_task,
):
    """The sign-in panel is the first row of the chat pane; with all former dialogs open
    the page still shows nothing modal and nothing over the window."""
    context, page, _ = _open_page(browser, harness)
    try:
        # The daemon answers the page's ``ready`` with what the hook says.
        panel = page.locator("#signin-modal")
        expect(panel).to_be_visible(timeout=30000)
        expect(panel).to_have_role("region")
        expect(panel).to_have_accessible_name(NOT_LOGGED_IN["title"])
        expect(page.locator("#signin-modal-buttons button").first).to_be_focused()
        # The hook's fresh $KISS_HOME has tips this profile has not seen: they
        # open on their own, a row of the chat pane under the sign-in panel.
        expect(page.locator("#chat-panels kiss-tips-panel")).to_be_visible()
        # The panels take their room in steps: they are read once they have it.
        page.wait_for_function(_ROW_AT_REST_JS, arg="chat-panels")
        head, (box, chat, rows) = _under_chat_head(
            page, "#signin-modal", "#output", "#chat-panels",
        )
        assert box["top"] == pytest.approx(head, abs=1), (head, box)
        assert box["left"] == pytest.approx(chat["left"], abs=1), (box, chat)
        assert box["right"] == pytest.approx(chat["right"], abs=1), (box, chat)
        # In the flow: the panel is the first row of the chat pane's panels,
        # and the transcript starts under the last of them.
        assert rows["top"] == pytest.approx(box["top"], abs=1), (rows, box)
        assert chat["top"] == pytest.approx(rows["bottom"], abs=1), (
            f"the transcript at {chat} is not under the panels at {rows}"
        )
        _assert_inline(page, "the sign-in panel")
        # The page beside it is in use: the composer takes typing while it asks.
        page.locator("#task-input").click()
        page.keyboard.type("still here")
        assert page.locator("#task-input").input_value() == "still here"
        expect(panel).to_be_visible()

        # Everything else that used to be a dialog, on top of it.
        _open_settings(page, drawer=False)
        page.locator('.config-help-btn[aria-controls="cfg-chrome-bridge-help"]').click()
        _expect_task_runs(page, held_task)
        page.locator("#cfg-server-reset-btn").click()
        # The Tips button folds the tips that opened on their own; a second
        # press unfolds them under its row.
        page.locator("#tips-btn").click()
        expect(page.locator("kiss-tips-panel")).to_have_count(0)
        page.locator("#tips-btn").click()
        _open_promptlet_sheet(page)
        _open_workdir_picker(page)
        for shown in ("#signin-modal", "#settings-panel.open", "#cfg-chrome-bridge-help",
                      "#server-reset-confirm-modal", "#settings-panel kiss-tips-panel",
                      "#tricks-panel.open", "#folder-picker"):
            expect(page.locator(shown)).to_be_visible()
        _assert_inline(page, "every former dialog at once")

        # "Not now" puts the sign-in panel away and leaves the rest.
        page.locator("#signin-modal-later").click()
        expect(panel).to_be_hidden()
        expect(page.locator("#folder-picker")).to_be_visible()
    finally:
        context.close()


@pytest.mark.parametrize("size", [(1400, 900), (390, 844)], ids=["desktop", "phone"])
def test_password_view_is_the_page_while_it_asks(
    browser, password_server: RemoteAccessServer, size
):
    """A server with a remote password shows the password view as the page's own content."""
    context = browser.new_context(viewport={"width": size[0], "height": size[1]})
    try:
        _as_forwarded_visitor(context)
        page = context.new_page()
        goto_retrying_network_change(page, _url(password_server))
        view = page.locator("#auth-modal")
        expect(view).to_be_visible()
        expect(view).to_have_role("region")
        expect(view).to_have_accessible_name("Remote access")
        expect(page.locator("#auth-modal-input")).to_be_focused()
        state = page.evaluate(_PASSWORD_VIEW_JS)
        # Nothing of the app is laid out behind the view, which lies in
        # the flow of the page, dims nothing and takes the press itself.
        assert state == {
            "asksAlone": True, "laidOut": [], "position": "static",
            "background": "rgba(0, 0, 0, 0)", "modal": 0, "fieldTakesPress": True, "focused": True,
        }, state
        # It fills the window, its box in the middle.
        window, card = _rect(page, "#auth-modal"), _rect(page, "#auth-modal .auth-modal-content")
        assert (window["left"], window["top"]) == (0, 0), window
        assert (window["right"], window["bottom"]) == pytest.approx(size, abs=1), window
        assert card["left"] + card["width"] / 2 == pytest.approx(size[0] / 2, abs=1), card
        assert card["top"] + card["height"] / 2 == pytest.approx(size[1] / 2, abs=1), card

        # A wrong password is answered inside the view; the right one
        # gives the page to the app.
        page.fill("#auth-modal-input", "not-the-password")
        page.click("#auth-modal-ok")
        expect(page.locator("#auth-modal-error")).not_to_be_empty()
        assert page.evaluate(_PASSWORD_VIEW_JS)["laidOut"] == []
        page.fill("#auth-modal-input", _PASSWORD)
        page.click("#auth-modal-ok")
        expect(view).to_be_hidden()
        expect(page.locator("#task-input")).to_be_visible()
        assert page.evaluate("document.body.classList.contains('auth-view-open')") is False
    finally:
        context.close()
