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
* The sign-in panel the daemon asks for opens at the top of the chat pane
  the same way; and with every former dialog open at once (those four, the
  Settings and Inject panels and the tips) nothing is modal or laid over
  the window.
* The password view of a server with a remote password is the page
  itself while it asks: nothing of the app is laid out behind it and
  nothing is dimmed.  The right password gives the page to the app.

The keyboard paths and the states of each are in the jsdom suites
(``src/kiss/webapp/test``; ``noModalDialogs.test.js`` guards that none
comes back).
"""

from __future__ import annotations

import pytest
from playwright.sync_api import expect

from kiss.server.web_server import RemoteAccessServer
from kiss.tests.server.test_explorer_scm_commands import (
    harness,  # noqa: F401  (module fixture used by param name)
)
from kiss.tests.server.test_terminal_password_save_prompt import (
    _PASSWORD,
    _as_forwarded_visitor,
    _url,
    password_server,  # noqa: F401  (fixture used by param name)
)
from kiss.tests.webapp.test_remote_stylesheet_cascade_sweep1030 import _DAEMON_SAYS_JS
from kiss.tests.webapp.test_remote_tricks_sheet_chat_pane import (
    _LAID_OVER_JS,
    _TAKES_PRESS_JS,
    _TASK_RUNS_JS,
    _open_promptlet_sheet,
    _open_settings,
    _rect,
)
from kiss.tests.webapp.test_workspace_sections import (
    _open_page,
    _open_workdir_picker,
    browser,  # noqa: F401  (module fixture used by param name)
)

# What stays in use beside whatever opens: the transcript, the
# composer, a row of the docked Chats panel, and of the docked task-info
# panel the first section's toggle and the refresh button of its strip.
_BESIDE = [
    "#output", "#task-input", "#new-chat-row",
    "#meta-users .meta-section-toggle", "#app-refresh-btn",
]

# The grip of the chat pane, in the row of the panes' grips along the top of
# the window: the first row of the chat pane starts where it ends.
_CHAT_GRIP = '.pane-grip[data-pane="chat"]'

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
    box, above, panel = _rect(page, box_sel), _rect(page, above_sel), _rect(page, "#settings-panel")
    assert 0 <= box["top"] - above["bottom"] <= 16, (above, box)
    assert panel["left"] <= box["left"] and box["right"] <= panel["right"], (panel, box)
    gap = _rect(page, below_sel)["top"] - above["bottom"]
    assert gap >= gap_before + box["height"], (gap_before, gap, box)


def test_help_reset_question_and_folder_picker_open_next_to_their_controls(browser, harness):
    """Each opens in the flow next to the control that asked; the page beside it takes presses."""
    context, page, _ = _open_page(browser, harness)
    try:
        _open_settings(page, drawer=False)

        # The "?" of "Drive my Chrome" unfolds its help under the boxes it sits among.
        boxes, tips_row = ".config-toggles", "#cfg-chrome-bridge-help + .config-update-row"
        folded = _rect(page, tips_row)["top"] - _rect(page, boxes)["bottom"]
        ask = page.locator('.config-help-btn[aria-controls="cfg-chrome-bridge-help"]')
        ask.click()
        expect(page.locator("#cfg-chrome-bridge-help")).to_be_visible()
        expect(ask).to_have_attribute("aria-expanded", "true")
        _assert_unfolds_under(page, "#cfg-chrome-bridge-help", boxes, tips_row, folded)
        _assert_inline(page, "the help")

        # "Reset Server" asks, while a task runs, under the row of its button.
        page.evaluate(_TASK_RUNS_JS)
        page.wait_for_selector("#stop-btn", state="visible", timeout=5000)
        row, divider = ".config-update-row:has(#cfg-server-reset-btn)", (
            "#server-reset-confirm-modal ~ .config-divider"
        )
        folded = _rect(page, divider)["top"] - _rect(page, row)["bottom"]
        page.locator("#cfg-server-reset-btn").click()
        expect(page.locator("#server-reset-confirm-cancel")).to_be_focused()
        _assert_unfolds_under(page, "#server-reset-confirm-modal", row, divider, folded)
        _assert_inline(page, "the reset question")
        page.locator("#settings-panel-close").click()
        expect(page.locator("#server-reset-confirm-modal")).to_be_hidden()

        # "Choose ..." of the strip's working directory opens the folder picker
        # as the first row of the chat pane, under the row of the panes' grips
        # and over the transcript, which it pushes down.
        closed_chat = _rect(page, "#output")
        _open_workdir_picker(page)
        grips, picker, chat = (
            _rect(page, sel) for sel in (_CHAT_GRIP, "#folder-picker", "#output")
        )
        assert picker["top"] == pytest.approx(grips["bottom"], abs=1), (grips, picker)
        assert picker["left"] == pytest.approx(chat["left"], abs=1), (picker, chat)
        assert picker["right"] == pytest.approx(chat["right"], abs=1), (picker, chat)
        assert chat["top"] == pytest.approx(closed_chat["top"] + picker["height"], abs=1), (
            f"the transcript moved from {closed_chat} to {chat} under {picker}"
        )
        expect(page.locator("#folder-picker")).to_have_role("region")
        _assert_inline(page, "the folder picker")
        page.locator("#folder-picker .folder-picker-cancel").click()
        expect(page.locator("#folder-picker")).to_be_hidden()
        assert _rect(page, "#output")["top"] == pytest.approx(closed_chat["top"], abs=1)
    finally:
        context.close()


def test_sign_in_panel_and_every_former_dialog_at_once_cover_nothing(browser, harness):
    """The sign-in panel is the first row of the chat pane; with all former dialogs open
    the page still shows nothing modal and nothing over the window."""
    context, page, _ = _open_page(browser, harness)
    try:
        closed_chat = _rect(page, "#output")
        page.evaluate(_DAEMON_SAYS_JS, {
            "type": "signin", "title": "Sign in",
            "providers": [{"id": "google", "label": "Login with Google"}],
        })
        panel = page.locator("#signin-modal")
        expect(panel).to_be_visible()
        expect(panel).to_have_role("region")
        expect(panel).to_have_accessible_name("Sign in")
        expect(page.locator("#signin-modal-buttons button")).to_be_focused()
        grips, box, chat = (
            _rect(page, sel) for sel in (_CHAT_GRIP, "#signin-modal", "#output")
        )
        assert box["top"] == pytest.approx(grips["bottom"], abs=1), (grips, box)
        assert box["left"] == pytest.approx(chat["left"], abs=1), (box, chat)
        assert box["right"] == pytest.approx(chat["right"], abs=1), (box, chat)
        assert chat["top"] == pytest.approx(closed_chat["top"] + box["height"], abs=1), (
            f"the transcript moved from {closed_chat} to {chat} under {box}"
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
        page.evaluate(_TASK_RUNS_JS)
        page.wait_for_selector("#stop-btn", state="visible", timeout=5000)
        page.locator("#cfg-server-reset-btn").click()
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
    _as_forwarded_visitor(context)
    try:
        page = context.new_page()
        page.goto(_url(password_server))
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
