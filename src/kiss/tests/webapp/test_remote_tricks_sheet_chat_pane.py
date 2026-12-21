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
* Every section header of the side panel (Machines, Explorer,
  Source Control, Schedule, Apps, Spend ...) is a short row: as tall
  as its 14px icon buttons (the refresh and folder buttons, and the
  expand button of ``media/panelExpand.js``, which is one of them and
  adds nothing to the row's height), or as its 12px title line where
  it shows no other button, over a 4px gap.  A collapsed section drops
  the gap: it costs its header row plus the separator and nothing
  else.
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
    browser,  # noqa: F401  (module fixture used by param name)
)

_RECT_JS = "sel => document.querySelector(sel).getBoundingClientRect().toJSON()"
_APP_PADDING_TOP_JS = "parseFloat(getComputedStyle(document.getElementById('app')).paddingTop)"

# A section header's row: its icon buttons (the refresh / folder
# buttons and the expand button the row ends with) set its height, or
# its title's line where it shows no button but the expand button
# (Machines, where its header shows none), which adds nothing to the
# row.  Under the row is a short gap.
_ICON_BUTTON_PX = 14.0
_TITLE_LINE_PX = 12.0
_HEADER_GAP_PX = 4.0

# Every rendered section header: its row height plus the gap it keeps
# below itself (a Loading... status line may follow the gap), whether
# it shows an icon button besides its expand button, and how high and
# wide that expand button is.
_HEADER_BANDS_JS = """
() => [...document.querySelectorAll('#meta-panel .meta-section .meta-section-hdr')]
  .filter(hdr => hdr.getBoundingClientRect().height > 0)
  .map(hdr => {
    const expand = hdr.querySelector(':scope > .kiss-expand-btn').getBoundingClientRect();
    return {
      id: hdr.parentElement.id,
      hasButton: [...hdr.querySelectorAll('button:not(.meta-section-toggle, .kiss-expand-btn)')]
        .some(button => button.getClientRects().length > 0),
      expand: [expand.width, expand.height],
      row: hdr.getBoundingClientRect().height,
      band: hdr.getBoundingClientRect().height
        + parseFloat(getComputedStyle(hdr).marginBottom),
    };
  })
"""


def _rect(page, selector: str) -> dict:
    return dict(page.evaluate(_RECT_JS, selector))


def _open_promptlet_sheet(page) -> None:
    """Pick "Inject promptlet" in the "..." menu and wait for the panel."""
    page.locator("#more-btn").click()
    page.locator("#tricks-btn").click()
    page.wait_for_selector("#tricks-panel.open", state="visible", timeout=5000)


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
        hit = page.evaluate(
            "() => { const b = document.getElementById('meta-apps-refresh');"
            " const r = b.getBoundingClientRect();"
            " return document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2)"
            " === b || b.contains(document.elementFromPoint(r.left + 2, r.top + 2)); }"
        )
        assert hit, "the side panel must stay reachable while the sheet is open"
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
    """Press Settings, a row of the Chats panel, and wait for the settings panel.

    *drawer*: the window is narrower than the desktop layout, where the
    Chats panel is a card over the chat: its button opens it first, and
    the press on Settings slides it away again.
    """
    if drawer:
        page.locator("#menu-btn").click()
    page.locator("#settings-row").click()
    page.wait_for_selector("#settings-panel.open", state="visible", timeout=5000)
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
        hosts, bottom = _rect(page, "#chat-panels"), _rect(page, "#bottom-strip")
        panel, strip = _rect(page, "#settings-panel"), _rect(page, "#tab-status-bar")
        chat, composer = _rect(page, "#output"), _rect(page, "#input-area")
        window_height = page.evaluate("innerHeight")
        # At the top of the chat pane, which starts under the row of
        # the panes' grips on the desktop and under #app's top padding
        # on the phone: only the row of #chat-panels, as tall as what
        # it shows, lies over it.
        pane_top = (
            _rect(page, '.pane-grip[data-pane="chat"]')["bottom"] if desktop
            else page.evaluate(_APP_PADDING_TOP_JS)
        )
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
        # its place over the strip that ends the window.
        assert panel["height"] <= 0.6 * window_height + 1, panel
        assert chat["height"] >= 90, chat
        assert chat["bottom"] == pytest.approx(composer["top"], abs=1), (chat, composer)
        assert composer["bottom"] == pytest.approx(bottom["top"], abs=1), (composer, bottom)
        assert bottom["bottom"] == pytest.approx(window_height, abs=1), bottom
        beside = ["#output", "#task-input", "#send-btn"]
        if desktop:
            # A row of the docked Chats panel; of the docked task-info
            # panel the first section's toggle and the refresh button
            # of its strip.
            beside += ["#new-chat-row", "#meta-users .meta-section-toggle", "#app-refresh-btn"]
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


def test_side_panel_section_headers_are_short_rows_their_expand_button_adds_nothing_to(
    browser, harness,
):
    context, page, _ = _open_page(browser, harness)
    try:
        page.wait_for_selector("#meta-recommendations", state="visible", timeout=30000)
        bands = page.evaluate(_HEADER_BANDS_JS)
        ids = {b["id"] for b in bands}
        assert {"meta-users", "meta-explorer", "meta-apps", "meta-recommendations"} <= ids, bands
        # Task Info is no section of the panel.  Of its sections only
        # Machines (#meta-users) and Recommendations, which the daemon's
        # answer brought on show, may show no button but their expand
        # button.
        assert "meta-section-info" not in ids, bands
        bare = {b["id"] for b in bands if not b["hasButton"]}
        assert bare <= {"meta-users", "meta-recommendations"}, bands
        for band in bands:
            row = _ICON_BUTTON_PX if band["hasButton"] else _TITLE_LINE_PX
            assert band["row"] == pytest.approx(row, abs=0.01), (
                f"{band['id']}: the header row is not the {row}px it was before it held "
                f"an expand button: {band}"
            )
            assert band["band"] - band["row"] == pytest.approx(_HEADER_GAP_PX, abs=0.01), band
            # The expand button is one of the row's small icon buttons.
            assert band["expand"] == pytest.approx([_ICON_BUTTON_PX] * 2, abs=0.01), band
        # The icon buttons set the row's height and hold their 14px glyph.
        button = page.evaluate(
            "() => { const b = document.getElementById('meta-apps-refresh');"
            " const r = b.getBoundingClientRect(); const s = b.querySelector('svg')"
            ".getBoundingClientRect(); return {h: r.height, w: r.width, svg: s.height}; }"
        )
        assert button["h"] == pytest.approx(_ICON_BUTTON_PX, abs=0.01), button
        assert 0 < button["svg"] <= button["h"], button

        # Collapsed, the Apps · Explorer · Source Control section keeps
        # no gap under its header: from its header's top to the next
        # header's top (Skills · Extensions · Plugins, which is always
        # in the panel) there is only the header row and the separator
        # (9px line inside 2px margins).
        page.locator("#meta-explorer .meta-section-toggle").click()
        page.wait_for_selector("#meta-explorer.collapsed", state="attached", timeout=5000)
        collapsed = page.evaluate(
            "() => { const hdr = document.querySelector('#meta-explorer .meta-section-hdr');"
            " const next = document.querySelector('#meta-skills .meta-section-hdr');"
            " return {row: hdr.getBoundingClientRect().height,"
            " gap: parseFloat(getComputedStyle(hdr).marginBottom),"
            " pitch: next.getBoundingClientRect().top - hdr.getBoundingClientRect().top}; }"
        )
        assert collapsed["gap"] == 0, collapsed
        assert collapsed["row"] == pytest.approx(_ICON_BUTTON_PX, abs=0.01), collapsed
        assert collapsed["pitch"] == pytest.approx(collapsed["row"] + 13, abs=1), collapsed
        page.locator("#meta-explorer .meta-section-toggle").click()
        page.wait_for_selector("#meta-explorer:not(.collapsed)", state="attached", timeout=5000)
    finally:
        context.close()
