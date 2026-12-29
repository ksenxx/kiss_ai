# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (module fixtures imported from
#   kiss.tests.server.test_explorer_scm_commands are used by param name)
"""End-to-end browser tests for four remote page details.

* The Inject promptlet panel (``#tricks-panel``, opened by "Inject
  promptlet" in the composer's "..." menu) opens in the flow of the
  chat pane, as a row right above the composer: the transcript ends
  where it starts, it stops at the docked history panel on the left
  and at the docked side panel (or, with a file open, the content
  pane) on the right, and nothing dims or covers the page.
* The Settings panel (``#settings-panel``, opened by the Settings
  row of the Chats panel) opens in the flow of the chat pane too, on
  the desktop and on the phone layout: a row at the top of the chat
  pane that pushes the transcript down.  The page beside it still takes
  presses, nothing is modal or laid over the window, and the question
  that "Reset Server" asks while a task runs unfolds right under the
  row of that button.
* Neither Apps nor Recommendations have a header.  The Apps start
  with the one bar of the side panel, their search row, which holds
  no expand button; Recommendations start with what they show.
  The "_" that collapses the side panel ends the Apps' row, as large
  as an expand button, and the back button of an open app takes
  the search box's place: the bar is as high with either.
  Folding the card of a suggested task leaves only the separator and
  the card's one line between the Apps grid and the panel's strip.
* On a phone the closed History drawer and the closed promptlet panel
  are out of the Tab order, not merely slid off screen.

Every test drives a REAL headless Chromium (Playwright) against a REAL
:class:`RemoteAccessServer` over ``wss://`` whose work dir is a REAL
git repository -- no mocks.
"""

from __future__ import annotations

import pytest
from playwright.sync_api import expect

from kiss.tests.server.test_explorer_scm_commands import (
    harness,  # noqa: F401  (module fixture used by param name)
)
from kiss.tests.webapp.test_pane_layout import _open_file
from kiss.tests.webapp.test_workspace_sections import (
    _open_page,
    _open_page_mobile,
    _show_view,
    _suggest_a_task,
    browser,  # noqa: F401  (module fixture used by param name)
)

_RECT_JS = "sel => document.querySelector(sel).getBoundingClientRect().toJSON()"

# The "_", as large as an expand button, does not enlarge the row it
# ends (main.css --meta-hdr-h): the Apps' search row, the one bar of
# the side panel.  The bar leaves a short gap below itself.
_EXPAND_BUTTON_PX = 24.0
_HEADER_BAR_PX = 36.0
_HEADER_GAP_PX = 6.0

# The row that heads a rendered section (no section has a header: the
# Apps' search row; the Recommendations' only while they fill the
# window): its row height plus the gap it keeps below itself (a
# Loading... status line may follow the gap) and the buttons it holds
# (the id, or the class of one that has none, the width and the height
# of each: 0 by 0 for one that is not displayed).
_HEADER_BANDS_JS = """
() => [...document.querySelectorAll('#meta-panel .meta-section > .meta-section-top')]
  .filter(hdr => hdr.getBoundingClientRect().height > 0)
  .map(hdr => ({
    id: hdr.parentElement.id,
    buttons: [...hdr.querySelectorAll('button')].map(button => {
      const box = button.getBoundingClientRect();
      return [button.id || button.className, box.width, box.height];
    }),
    row: hdr.getBoundingClientRect().height,
    band: hdr.getBoundingClientRect().height
      + parseFloat(getComputedStyle(hdr).marginBottom),
  }))
"""


def _rect(page, selector: str) -> dict:
    return dict(page.evaluate(_RECT_JS, selector))


# A panel of the chat pane takes its room in steps (main.js moveRow
# animates the row it stands in): the row `id` names is at rest when
# it is not animated.
_ROW_AT_REST_JS = "id => !document.getElementById(id).getAnimations().length"


def _open_promptlet_sheet(page) -> None:
    """Pick "Inject promptlet" in the "..." menu and wait for the panel
    to have its room."""
    page.locator("#more-btn").click()
    page.locator("#tricks-btn").click()
    page.wait_for_selector("#tricks-panel.open", state="visible", timeout=5000)
    page.wait_for_function(_ROW_AT_REST_JS, arg="composer-panels", timeout=5000)


def _assert_row_of_chat_pane(page, sheet: str, right_edge: float) -> None:
    """*sheet* is a row of the chat pane, in the flow of the page: right
    of the history panel, left of *right_edge* (the handle of the pane
    that follows the chat: the side panel or, with a file open,
    the content pane), between the transcript, which ends where it
    starts, and the composer, which starts where it ends.  Nothing dims
    the pane: the sheet has no scrim."""
    chat = _rect(page, "#output")
    composer = _rect(page, "#input-area")
    sidebar = _rect(page, "#sidebar")
    box = _rect(page, sheet)
    assert box["width"] > 200, f"the sheet must still be a usable width: {box}"
    assert box["left"] >= sidebar["right"] - 1, f"{sheet} runs under the history panel: {box}"
    assert box["left"] == pytest.approx(chat["left"], abs=1), f"{sheet}: {box} vs {chat}"
    assert box["right"] == pytest.approx(right_edge, abs=1), (
        f"{sheet} must end at the chat pane's right edge {right_edge}: {box}"
    )
    assert box["bottom"] == pytest.approx(composer["top"], abs=1), (
        f"{sheet} must end where the composer starts: {box} vs {composer}"
    )
    assert chat["bottom"] == pytest.approx(box["top"], abs=1), (
        f"the transcript must end where {sheet} starts: {chat} vs {box}"
    )
    assert chat["height"] >= 90, f"the transcript keeps a strip of its own: {chat}"
    assert page.locator("#tricks-overlay").count() == 0, "the sheet has no scrim"


def test_promptlet_sheet_stays_inside_the_chat_beside_the_docked_panels(browser, harness):
    context, page, _ = _open_page(browser, harness)
    try:
        page.wait_for_selector("#meta-panel", state="visible")
        handle = _rect(page, "#meta-resizer")
        _open_promptlet_sheet(page)
        _assert_row_of_chat_pane(page, "#tricks-panel", handle["left"])
        # The side panel is neither dimmed nor shielded: its
        # refresh button still works.
        assert page.evaluate(_TAKES_PRESS_JS, "#app-refresh-btn")
        # The sheet's own close button still closes it.
        page.locator("#tricks-panel-close").click()
        page.wait_for_selector("#tricks-panel:not(.open)", state="attached", timeout=5000)
    finally:
        context.close()


def test_promptlet_sheet_stays_in_the_chat_pane_beside_an_open_file(browser, harness):
    context, page, _ = _open_page(browser, harness)
    try:
        _open_file(page)
        handle = _rect(page, "#pane-resizer")
        _open_promptlet_sheet(page)
        _assert_row_of_chat_pane(page, "#tricks-panel", handle["left"])
        # Nothing covers the content pane: a click there lands on the
        # pane, and the sheet stays open.
        content = _rect(page, "#content-tab-area")
        point = [content["left"] + content["width"] / 2, content["top"] + 20]
        assert page.evaluate(
            "([x, y]) => document.elementFromPoint(x, y).closest('#content-tab-area') !== null",
            point,
        ), "the content pane must take the clicks beside the open sheet"
        page.mouse.click(*point)
        assert page.locator("#tricks-panel.open").count() == 1
        # Neither does anything cover the transcript above the sheet:
        # a click there is the transcript's, and the sheet stays open
        # until its close button is pressed.
        chat = _rect(page, "#output")
        hit = page.evaluate(
            "([x, y]) => document.elementFromPoint(x, y).closest('#output') !== null",
            [chat["left"] + chat["width"] / 2, chat["top"] + chat["height"] / 2],
        )
        assert hit, "the transcript must take the clicks above the open sheet"
        page.mouse.click(chat["left"] + chat["width"] / 2, chat["top"] + chat["height"] / 2)
        assert page.locator("#tricks-panel.open").count() == 1
        page.locator("#tricks-panel-close").click()
        page.wait_for_selector("#tricks-panel:not(.open)", state="attached", timeout=5000)
    finally:
        context.close()


# Whether a press at the centre of the element lands on it or inside it.
_TAKES_PRESS_JS = """sel => {
  const el = document.querySelector(sel), box = el.getBoundingClientRect();
  return el.contains(
    document.elementFromPoint(box.left + box.width / 2, box.top + box.height / 2));
}"""

# What is laid over the page, in the document and in its open shadow
# trees: the elements marked modal (aria-modal), and the elements that
# span the whole window without being one of the page's own boxes around
# the transcript.  One that neither shows nor takes a press covers
# nothing.
_LAID_OVER_JS = """() => {
  const transcript = document.getElementById('output');
  const found = {modal: [], covering: []};
  const name = el => el.id || el.getAttribute('class') || el.tagName;
  const scan = root => {
    for (const el of root.querySelectorAll('*')) {
      if (el.shadowRoot) scan(el.shadowRoot);
      if (el.hasAttribute('aria-modal')) found.modal.push(name(el));
      const box = el.getBoundingClientRect();
      if (box.left > 0 || box.top > 0) continue;
      if (box.right < innerWidth || box.bottom < innerHeight) continue;
      if (el.contains(transcript)) continue;
      const style = getComputedStyle(el);
      if (style.visibility !== 'visible') continue;
      if (style.pointerEvents === 'none' && Number(style.opacity) === 0) continue;
      found.covering.push(name(el));
    }
  };
  scan(document);
  return found;
}"""

# The daemon's word that the task of the chat on screen runs.
_TASK_RUNS_JS = """() => window.dispatchEvent(new MessageEvent('message', {data: {
  type: 'status', tabId: window._testApi.getActiveTabId(), running: true, startTs: Date.now(),
}}))"""

# The Chats card of a narrow window has slid out of it.
_DRAWER_GONE_JS = """() =>
  document.getElementById('sidebar').getBoundingClientRect().right <= 0"""


def _open_settings(page, drawer: bool) -> None:
    """Press Settings, a row of the Chats panel, and wait for the settings
    panel to have its room.

    *drawer*: the window is narrower than the desktop layout, where the
    Chats panel is a card over the chat: its button opens it first, and
    the press on Settings slides it away again.
    """
    if drawer:
        page.locator("#menu-btn").click()
    page.locator("#settings-row").click()
    page.wait_for_selector("#settings-panel.open", state="visible", timeout=5000)
    page.wait_for_function(_ROW_AT_REST_JS, arg="settings-panel", timeout=5000)
    if drawer:
        page.wait_for_function(_DRAWER_GONE_JS, timeout=5000)


def _assert_nothing_covers(page, selectors: list[str]) -> None:
    """A press at the centre of each of *selectors* lands on that element or
    inside it, and nothing is laid over the whole window."""
    for selector in selectors:
        assert page.evaluate(_TAKES_PRESS_JS, selector), f"{selector} is covered"
    covering = page.evaluate(_LAID_OVER_JS)["covering"]
    assert covering == [], f"laid over the window: {covering}"


@pytest.mark.parametrize("layout", ["desktop", "phone"])
def test_settings_open_in_the_flow_of_the_chat_pane(browser, harness, layout):
    """Settings is a row at the top of the chat pane, the page beside it
    stays in use, and the restart question unfolds right under the row
    of its button.  Nothing is modal or laid over the window."""
    desktop = layout == "desktop"
    context, page, _ = (_open_page if desktop else _open_page_mobile)(browser, harness)
    try:
        closed_chat = _rect(page, "#output")
        _open_settings(page, drawer=not desktop)
        hosts, top = _rect(page, "#chat-panels"), _rect(page, "#top-strip")
        panel, strip = _rect(page, "#settings-panel"), _rect(page, "#tab-status-bar")
        chat, composer = _rect(page, "#output"), _rect(page, "#input-area")
        window_height = page.evaluate("innerHeight")
        # At the top of the chat pane, which starts under the row of
        # the panes' grips on the desktop and under the strip along
        # the window's top on the phone: only the row of #chat-panels,
        # as tall as what it shows, lies over it.
        assert top["top"] == 0 and top["height"] > 0, top
        pane_top = (
            _rect(page, '.pane-grip[data-pane="chat"]')["bottom"] if desktop
            else top["bottom"]
        )
        assert pane_top >= top["bottom"], (pane_top, top)
        assert hosts["top"] == pytest.approx(pane_top, abs=1), (pane_top, hosts)
        assert panel["top"] == pytest.approx(hosts["bottom"], abs=1), (hosts, panel)
        # Above the transcript (only the status strip of a running task
        # lies between them), which it pushed down by its own height.
        assert chat["top"] == pytest.approx(panel["bottom"] + strip["height"], abs=1), (panel, chat)
        assert chat["top"] == pytest.approx(closed_chat["top"] + panel["height"], abs=1), (
            f"the transcript moved from {closed_chat} to {chat} under {panel}"
        )
        # Inside the chat pane: as wide as the transcript, beside the
        # docked panels of the desktop layout.
        assert panel["left"] == pytest.approx(chat["left"], abs=1), (panel, chat)
        assert panel["right"] == pytest.approx(chat["right"], abs=1), (panel, chat)
        if desktop:
            assert panel["left"] >= _rect(page, "#sidebar")["right"] - 1, panel
            assert panel["right"] <= _rect(page, "#meta-panel")["left"] + 1, panel
        # It leaves the transcript a strip of its own and the composer
        # its place at the pane's lower end. On a phone the switcher
        # ends the window.
        assert panel["height"] <= 0.6 * window_height + 1, panel
        assert chat["height"] >= 90, chat
        assert chat["bottom"] == pytest.approx(composer["top"], abs=1), (chat, composer)
        pane_bottom = window_height
        if not desktop:
            nav = _rect(page, "#phone-nav")
            assert nav["height"] == 44 and nav["bottom"] == window_height, nav
            pane_bottom = nav["top"]
        assert composer["bottom"] == pytest.approx(pane_bottom, abs=1), (composer, pane_bottom)
        beside = ["#output", "#task-input", "#send-btn"]
        if desktop:
            # A Chats row, the Apps' search box and the right sidebar's refresh button.
            beside += ["#new-chat-row", "#meta-launcher-query", "#app-refresh-btn"]
        else:
            # The buttons of the two drawers that the panels are here.
            beside += ["#menu-btn", "#meta-drawer-btn"]
        _assert_nothing_covers(page, beside)

        # The page is told that the chat's task runs, the way the daemon
        # tells it (the Stop button shows): Reset Server asks before it
        # would stop that task.
        page.evaluate(_TASK_RUNS_JS)
        page.wait_for_selector("#stop-btn", state="visible", timeout=5000)
        row_selector = ".config-update-row:has(#cfg-server-reset-btn)"
        below_selector = "#server-reset-confirm-modal ~ .config-divider"
        folded_gap = _rect(page, below_selector)["top"] - _rect(page, row_selector)["bottom"]
        page.locator("#cfg-server-reset-btn").click()
        question = page.locator("#server-reset-confirm-modal")
        expect(question).to_be_visible()
        expect(question).to_have_role("group")
        expect(question).to_have_accessible_name("Restart the server?")
        expect(page.locator("#server-reset-confirm-cancel")).to_be_focused()
        question.scroll_into_view_if_needed()
        panel, row = _rect(page, "#settings-panel"), _rect(page, row_selector)
        box = _rect(page, "#server-reset-confirm-modal")
        # Right under the row of its button and as wide as the row,
        # inside the settings panel ...
        assert 0 <= box["top"] - row["bottom"] <= 16, (row, box)
        assert box["left"] == pytest.approx(row["left"], abs=1), (row, box)
        assert box["right"] == pytest.approx(row["right"], abs=1), (row, box)
        assert panel["left"] <= box["left"] and box["right"] <= panel["right"], (panel, box)
        assert panel["top"] <= box["top"] and box["bottom"] <= panel["bottom"], (panel, box)
        # ... and in the flow of the settings: what follows it moved
        # down by its height.
        unfolded_gap = _rect(page, below_selector)["top"] - row["bottom"]
        assert unfolded_gap >= folded_gap + box["height"], (folded_gap, unfolded_gap, box)
        # It asks without taking the page.
        _assert_nothing_covers(page, beside)
        marked_modal = page.evaluate(_LAID_OVER_JS)["modal"]
        # Cancel takes the question back and hands the focus to the
        # button that asked; Settings stays open.
        page.locator("#server-reset-confirm-cancel").click()
        expect(question).to_be_hidden()
        expect(page.locator("#cfg-server-reset-btn")).to_be_focused()
        assert page.locator("#settings-panel.open").count() == 1
        # Nothing in the document is marked modal, shown or not.
        assert marked_modal == [], f"marked aria-modal: {marked_modal}"
    finally:
        context.close()


# [focus is back on the starting button, the focused control of a closed drawer or null]
_CLOSED_DRAWER_STOP_JS = """
() => { const el = document.activeElement, drawer = el.closest('#sidebar, #tricks-panel');
  return [el.id === 'more-btn', drawer && !drawer.classList.contains('open') ? el.id : null]; }
"""


def _closed_drawer_tab_stops(page) -> list[str]:
    """The controls of a closed drawer that Tab stops on in one round of the page."""
    page.locator("#more-btn").focus()
    stops = []
    for _ in range(200):
        page.keyboard.press("Tab")
        back, stop = page.evaluate(_CLOSED_DRAWER_STOP_JS)
        if back:
            break
        if stop:
            stops.append(stop)
    return stops


def test_closed_drawers_are_out_of_the_tab_order(browser, harness):
    """Closed, the History drawer and the promptlet sheet are not rendered (the drawer is
    hidden once slid off screen, the sheet is not displayed) and Tab skips their
    controls; open, their fields take the focus at once."""
    context, page, _ = _open_page_mobile(browser, harness)
    try:
        assert _closed_drawer_tab_stops(page) == []
        # The promptlet sheet is opened from the "..." menu.
        for openers, field, closer in (
            (("#menu-btn",), "history-search", "#sidebar-close"),
            (("#more-btn", "#tricks-btn"), "tricks-search", "#tricks-panel-close"),
        ):
            for opener in openers:
                page.locator(opener).click()
            page.locator("#" + field).focus()
            assert page.evaluate("document.activeElement.id") == field
            page.locator(closer).click()
            page.wait_for_function(
                f"!document.getElementById('{field}').checkVisibility("
                "{visibilityProperty: true})",
                timeout=30000,
            )
            assert _closed_drawer_tab_stops(page) == []
    finally:
        context.close()


def test_the_apps_start_with_the_panels_one_bar_and_a_folded_card_is_one_line(
    browser, harness,
):
    context, page, _ = _open_page(browser, harness)
    try:
        page.wait_for_selector("#meta-recommendations", state="visible", timeout=30000)
        # Neither section has a header.  The Apps start with their
        # search row, the one bar of the panel; Recommendations start
        # with what they show.  The apps' tools are in the apps' own
        # bars.  The search row holds three buttons and no expand
        # button: the back button of an open app, not displayed while
        # the tiles show, the button that clears the search box, not
        # displayed while the box is empty, and the "_" that collapses
        # the panel, as large as an expand button, which ends the row.
        assert page.locator("#meta-panel :is(.meta-section-hdr, .sidebar-hdr)").count() == 0
        (apps,) = page.evaluate(_HEADER_BANDS_JS)
        assert apps["id"] == "meta-launcher-section", apps
        large = pytest.approx(_EXPAND_BUTTON_PX, abs=0.01)
        assert apps["buttons"] == [
            ["meta-app-back", 0, 0],
            ["meta-launcher-query-clear", 0, 0],
            ["meta-collapse-btn", large, large],
        ], apps
        assert apps["row"] == pytest.approx(_HEADER_BAR_PX, abs=0.01), apps
        assert apps["band"] - apps["row"] == pytest.approx(_HEADER_GAP_PX, abs=0.01), apps
        # An app opens in the place of the tiles: its back button takes
        # the search box's place, before the same two buttons, in a bar
        # that is as high and keeps the same gap below itself.
        _show_view(page, "explorer")
        (opened,) = page.evaluate(_HEADER_BANDS_JS)
        back, *others = opened["buttons"]
        assert (back[0], others) == ("meta-app-back", apps["buttons"][1:]), opened
        assert back[1] > 0 and 0 < back[2] <= _HEADER_BAR_PX, opened
        for measure in ("id", "row", "band"):
            assert opened[measure] == apps[measure], (measure, opened)
        _show_view(page, "launcher")
        # Folded, the card of a suggested task is one line, as high as
        # its icon inside its padding and border: only the 9px
        # separator, the pixel it keeps under itself and that line lie
        # between the Apps grid and the panel's strip.
        _suggest_a_task(page)
        page.locator("#meta-recommendations .meta-section-toggle").click()
        page.wait_for_selector("#meta-recommendations.collapsed", state="attached", timeout=5000)
        # The card changes where it stands (main.js settleSidePanel):
        # it is measured at rest.
        page.wait_for_function(
            "() => !document.getElementById('meta-recommendations-body')"
            ".getAnimations({subtree: true}).length",
            timeout=5000,
        )
        collapsed = page.evaluate(
            "() => { const card = document.querySelector("
            "'#meta-recommendations .recommendation-row:not([inert])');"
            " const style = getComputedStyle(card);"
            " const edges = ['paddingTop', 'paddingBottom', 'borderTopWidth', 'borderBottomWidth']"
            ".reduce((sum, side) => sum + parseFloat(style[side]), 0);"
            " const icon = card.querySelector('.recommendation-icon');"
            " const grid = document.getElementById('meta-launcher');"
            " const strip = document.getElementById('meta-footer');"
            " return {card: card.getBoundingClientRect().height,"
            " line: icon.getBoundingClientRect().height + edges,"
            " above: card.getBoundingClientRect().top - grid.getBoundingClientRect().bottom,"
            " pitch: strip.getBoundingClientRect().top - grid.getBoundingClientRect().bottom}; }"
        )
        assert collapsed["card"] == pytest.approx(collapsed["line"], abs=0.5), collapsed
        assert collapsed["above"] == pytest.approx(10, abs=0.5), collapsed
        assert collapsed["pitch"] == pytest.approx(collapsed["card"] + 10, abs=0.5), collapsed
        # The Apps have no chevron to fold them by and stayed open.
        assert page.locator("#meta-launcher-section .meta-section-toggle").count() == 0
        assert page.locator("#meta-launcher-section.collapsed").count() == 0
        page.locator("#meta-recommendations .meta-section-toggle").click()
        page.wait_for_selector(
            "#meta-recommendations:not(.collapsed)", state="attached", timeout=5000
        )
    finally:
        context.close()
