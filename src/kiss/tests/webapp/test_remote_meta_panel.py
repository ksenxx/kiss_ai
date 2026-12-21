# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the docked side panel of the remote webapp and
for the Task Info line of its chat.

Desktop mode (viewport >= 900px) docks a side panel on the RIGHT of
the chat: the twin of the left task-history panel.  The task meta
information — tokens, cost, steps, time, workdir, max budget — is a
bulleted list in the Task Info line, which follows the task's text in
the chat, folded until its header is clicked.  The list REPLACES the
``#tab-status-bar`` strip that used to render those values at the top
of the chat panel.

These tests render the REAL page returned by
:func:`kiss.server.web_server._build_html` (same ``media/chat.html``
template, same ``main.css`` + ``remote-codex.css``, same
``remote-chat`` body class) in headless Chromium and measure the
resulting geometry and live DOM mirroring.

Covered behavior:

* The panel is docked at the right edge and takes one fifth of the
  browser window, and the chat ends at the panel's resize handle.
* The meta values are no part of the panel.  A chat that shows no
  task shows no Task Info line; the line of the task on screen, once
  opened, renders them as bullet items (a real ``<ul>`` with
  ``list-style-type: disc``): the live status values (Tokens / Cost /
  Steps / Time), the Machine row (the machine the chat's tasks run
  on: the tab's bound machine, else this daemon's), Workdir / Max
  budget, then the task's own settings (Date / Model / Chat id /
  Task id / Parent task, the last hidden until a parent id arrives).
  The parallel mode is not a row.
* Whatever the app writes into the status-bar spans (tokens, cost,
  steps, the running timer text and its color) is mirrored live into
  the line's rows.
* The top status bar is hidden at EVERY width — below the 900px
  breakpoint the panel becomes a card that fills the window, slid in
  from the right by a composer footer icon (``#meta-drawer-btn`` in
  ``#footer-tools``, right after the burger, so it steals no chat
  space) and dismissed by its close button or Escape.

No mocks, patches or fakes: a real HTTP server serves the real assets
to a real browser.
"""

from __future__ import annotations

import functools
import http.server
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest
from playwright.sync_api import Browser, Page, sync_playwright

from kiss.server.web_server import _build_html
from kiss.tests.conftest import PageServer, goto_retrying_network_change, write_media

# Widths at or above the 900px desktop breakpoint.
DESKTOP_WIDTHS = (900, 1280, 1920)

# The docked panels' share of the browser window (--sidebar-default-w
# and --meta-panel-w are both 20vw in remote-codex.css).
PANEL_FRACTION = 0.2

# main.js only reveals #app once the websocket handshake succeeds,
# which never happens against a static server; an !important rule
# beats the inline re-hiding (see test_remote_desktop_layout.py).
# The rule names the display the stylesheet gives #app: a column,
# and on the desktop page the grid whose columns are the panes.
_PREPARE_JS = """
() => {
  const style = document.createElement('style');
  style.textContent = `
    #app { display: flex !important; }
    @media (width >= 900px) {
      body.remote-chat.remote-desktop #app { display: grid !important; }
    }
    #kiss-server-loading { display: none !important; }
    #auth-modal { display: none !important; }
  `;
  document.head.appendChild(style);
}
"""

_META_LAYOUT_JS = """
() => {
  const panel = document.getElementById('meta-panel');
  const handle = document.getElementById('meta-resizer').getBoundingClientRect();
  const rect = panel.getBoundingClientRect();
  return {
    display: getComputedStyle(panel).display,
    left: rect.left,
    right: rect.right,
    width: rect.width,
    handle: [handle.left, handle.right],
    chatRight: document.getElementById('output').getBoundingClientRect().right,
    statusBarHidden:
      document.getElementById('tab-status-bar').offsetParent === null,
  };
}
"""

_META_LIST_JS = """
() => {
  const list = document.getElementById('meta-list');
  const items = [...list.querySelectorAll('li.meta-item')];
  return {
    tag: list.tagName,
    listStyle: getComputedStyle(list).listStyleType,
    displays: items.map(li => getComputedStyle(li).display),
    labels: items.map(
      li => li.querySelector('.meta-label').textContent.trim(),
    ),
    values: items.map(
      li => li.querySelector('.meta-value').textContent.trim(),
    ),
    weights: items.map(
      li => getComputedStyle(li.querySelector('.meta-value')).fontWeight,
    ),
  };
}
"""

_WRITE_STATUS_JS = """
() => {
  document.getElementById('status-tokens').textContent = 'Tokens: 12,345';
  document.getElementById('status-budget').textContent = 'Cost: $1.23';
  document.getElementById('status-steps').textContent = 'Steps: 7';
  const time = document.getElementById('status-text');
  time.textContent = 'Running 5s';
  time.style.color = 'rgb(255, 0, 0)';
  document.getElementById('status-machine').textContent = 'build-host-42';
}
"""

_READ_MIRROR_JS = """
() => ({
  tokens: document.getElementById('meta-tokens').textContent,
  cost: document.getElementById('meta-cost').textContent,
  steps: document.getElementById('meta-steps').textContent,
  time: document.getElementById('meta-time').textContent,
  timeColor: getComputedStyle(
    document.getElementById('meta-time'),
  ).color,
  machine: document.getElementById('meta-machine').textContent,
  listText: document.getElementById('meta-list').textContent,
})
"""


def _serve(directory: Path) -> Iterator[str]:
    """Serve ``directory`` over HTTP on an ephemeral port; yield its URL."""
    handler = functools.partial(
        http.server.SimpleHTTPRequestHandler,
        directory=str(directory),
    )
    httpd = PageServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_address[1]}/index.html"
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


@pytest.fixture(scope="module")
def remote_url(tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    """Serve the real remote HTML page plus the real media assets."""
    root = tmp_path_factory.mktemp("remote-webapp")
    (root / "index.html").write_text(_build_html(), encoding="utf-8")
    write_media(root)
    yield from _serve(root)


@pytest.fixture(scope="module")
def browser() -> Iterator[Browser]:
    """Launch one headless Chromium for the whole module."""
    with sync_playwright() as pw:
        chromium = pw.chromium.launch()
        try:
            yield chromium
        finally:
            chromium.close()


def _open_desktop_page(browser: Browser, url: str, width: int) -> Page:
    """Open the remote page at ``width`` in desktop mode."""
    page = browser.new_page(viewport={"width": width, "height": 900})
    goto_retrying_network_change(page, url)
    page.wait_for_selector("body.remote-desktop", state="attached")
    page.evaluate(_PREPARE_JS)
    page.wait_for_selector("#meta-panel", state="visible")
    return page


# A task on screen, as a run brings one: the daemon echoes the task's
# text, and the run's `clear` opens the transcript with that text.
_SHOW_TASK_JS = """
() => {
  const deliver = data => window.dispatchEvent(new MessageEvent('message', {data}));
  deliver({type: 'setTaskText', text: 'Count the words of the README'});
  deliver({type: 'clear'});
}
"""

# The header of the Task Info line where it stands in the chat: straight
# after the text of the task on screen.
_TASK_INFO_HEADER = "#output > .task-panel + #task-info > .tc-h"


def _open_task_info(page: Page) -> None:
    """Put a task on screen and open its Task Info line, which comes
    folded, by a click on the line's header."""
    page.evaluate(_SHOW_TASK_JS)
    header = page.locator(_TASK_INFO_HEADER)
    assert header.get_attribute("aria-expanded") == "false"
    assert page.locator("#meta-list").is_hidden()
    header.click()
    assert header.get_attribute("aria-expanded") == "true"
    page.wait_for_selector("#meta-list", state="visible")


@pytest.mark.parametrize("width", DESKTOP_WIDTHS)
def test_meta_panel_docked_right_at_one_fifth(
    browser: Browser,
    remote_url: str,
    width: int,
) -> None:
    """The side panel hugs the right edge at window width / 5 and
    the chat column stops at the panel's resize handle, which ends
    where the panel begins."""
    page = _open_desktop_page(browser, remote_url, width)
    try:
        layout = page.evaluate(_META_LAYOUT_JS)
        assert layout["display"] != "none"
        assert layout["width"] == pytest.approx(
            width * PANEL_FRACTION, abs=1,
        ), (
            f"the side panel must take one fifth of the {width}px "
            f"window, got {layout['width']}px"
        )
        assert layout["right"] == pytest.approx(width, abs=1), layout
        assert layout["handle"] == pytest.approx(
            [layout["chatRight"], layout["left"]], abs=1,
        ), f"only the handle lies between the chat and the docked panel: {layout}"
        assert layout["chatRight"] < layout["left"], layout
    finally:
        page.close()


def test_the_task_info_line_replaces_the_top_status_bar(
    browser: Browser,
    remote_url: str,
) -> None:
    """Desktop hides #tab-status-bar; the Task Info line of the chat
    carries the values, and the side panel none of them."""
    page = _open_desktop_page(browser, remote_url, 1280)
    try:
        layout = page.evaluate(_META_LAYOUT_JS)
        assert layout["statusBarHidden"] is True, (
            "the meta values must be rows of the Task Info line INSTEAD "
            "of rendering at the top of the chat panel"
        )
        assert page.locator("#task-info #meta-list").count() == 1
        assert page.locator("#meta-panel").locator("#meta-list, .meta-item").count() == 0
    finally:
        page.close()


def test_meta_values_render_as_a_bulleted_list(
    browser: Browser,
    remote_url: str,
) -> None:
    """A chat with no task yet has the Task Info line folded at the head
    of its welcome page.  The line of
    the task on screen, opened, lists the live status values (Tokens /
    Cost / Steps / Time), the Machine row, Workdir / Max budget, then
    the task's own settings (User / Date / Model / Chat id / Task id /
    Parent task / Agent / Tags) as real ``<ul>`` bullet items, with no
    Parallel mode row.  The User row starts hidden until a task names
    its user and the Parent-task row until a parent id arrives; the
    Agent row stays hidden for a plain run."""
    page = _open_desktop_page(browser, remote_url, 1280)
    try:
        assert page.locator("#welcome > #task-info > .collapse-header").is_visible()
        assert page.locator("#task-info-body").is_hidden()
        _open_task_info(page)
        listing = page.evaluate(_META_LIST_JS)
        assert listing["tag"] == "UL"
        assert listing["listStyle"] == "disc", (
            "the meta items must render as a bulleted list, got "
            f"list-style-type: {listing['listStyle']}"
        )
        # Every row bar the initially-hidden User, Parent-task and Agent
        # rows renders as a bullet; the hidden rows collapse to
        # display:none.
        assert listing["displays"] == (
            ["list-item"] * 7
            + ["none"]
            + ["list-item"] * 4
            + ["none"] * 2
            + ["list-item"]
        ), listing
        assert listing["labels"] == [
            "Tokens:",
            "Cost:",
            "Steps:",
            "Time:",
            "Machine:",
            "Workdir:",
            "Max budget:",
            "User:",
            "Date:",
            "Model:",
            "Chat id:",
            "Task id:",
            "Parent task:",
            "Agent:",
            "Tags:",
        ], listing
        # Before the task reports its usage the numeric values show the
        # em-dash placeholder and the time mirrors the "Ready" status.
        assert listing["values"][:3] == ["\u2014"] * 3, listing
        assert listing["values"][3] == "Ready", listing
        # The Machine row names the machine the chat's tasks run on
        # (the tab's bound machine, else this daemon's, from the
        # daemon's replies); this static page gets no reply, so it
        # shows the placeholder.
        assert listing["values"][4] == "\u2014", listing
        # And so does the Tags row of a task that has no tag.
        assert listing["values"][-1] == "\u2014", listing
        # No value is bold.
        assert set(listing["weights"]) == {"400"}, listing
        # A known id is a link-like button in the accent colour; a
        # plain value is not.
        colors = page.evaluate(_ID_COLORS_JS)
        assert colors["chat"] == colors["accent"] == colors["task"], colors
        assert colors["chat"] != colors["machine"], colors
    finally:
        page.close()


_ID_COLORS_JS = """
() => {
  const tab = window._testApi.getActiveTabId();
  window._testApi.processEvent({type: 'task_settings', tabId: tab,
    taskId: 'feedbeef22', settings: {chat_id: 'c0ffee0011', task_id: 'feedbeef22'}});
  const color = id => getComputedStyle(document.getElementById(id)).color;
  const probe = document.createElement('span');
  probe.style.color = 'var(--accent)';
  document.body.appendChild(probe);
  const accent = getComputedStyle(probe).color;
  probe.remove();
  return {chat: color('meta-chat-id'), task: color('meta-task-id'),
          machine: color('meta-machine'), accent};
}
"""

# Where characters start..end of the shown Task id are on screen: a
# point just inside each end of the run, and its middle line.
_ID_TEXT_SPAN_JS = """
([start, end]) => {
  const text = document.getElementById('meta-task-id').firstChild;
  const range = document.createRange();
  range.setStart(text, start);
  range.setEnd(text, end);
  const box = range.getBoundingClientRect();
  return [box.left + 1, box.right - 1, box.top + box.height / 2];
}
"""

_ID_GESTURE_RESULT_JS = """
() => [String(window.getSelection()),
       document.getElementById('task-input').value]
"""


def _drag_over_task_id(page: Page, start: int, end: int) -> list[str]:
    """Drag the mouse over characters *start*..*end* of the shown Task id.

    Returns the text selected and the message box's text after the release.
    """
    left, right, y = page.evaluate(_ID_TEXT_SPAN_JS, [start, end])
    page.mouse.move(left, y)
    page.mouse.down()
    page.mouse.move(right, y, steps=4)
    page.mouse.up()
    result: list[str] = page.evaluate(_ID_GESTURE_RESULT_JS)
    return result


def test_a_drag_over_an_id_selects_text_and_a_click_inserts_the_id(
    browser: Browser,
    remote_url: str,
) -> None:
    """A gesture that selects text of the shown Task id (to copy it)
    inserts nothing, whether or not text of the id was selected
    before: a drag, a second drag elsewhere in the id, a Shift+click
    that moves the selection's end.  A click on the selected text
    inserts the id.

    The page also compares the selected text, which guards a selection
    of several ranges (Firefox's Ctrl+drag); Chromium's has one range,
    so no gesture here changes the text and keeps both end points.
    """
    page = _open_desktop_page(browser, remote_url, 1280)
    try:
        _open_task_info(page)
        page.evaluate(_ID_COLORS_JS)
        assert _drag_over_task_id(page, 4, 7) == ["bee", ""]
        assert _drag_over_task_id(page, 1, 3) == ["ee", ""]
        left, right, y = page.evaluate(_ID_TEXT_SPAN_JS, [1, 6])
        page.keyboard.down("Shift")
        page.mouse.click(right, y)
        page.keyboard.up("Shift")
        assert page.evaluate(_ID_GESTURE_RESULT_JS) == ["eedbe", ""]
        page.mouse.click((left + right) / 2, y)
        assert page.evaluate(_ID_GESTURE_RESULT_JS) == ["", "feedbeef22"]
    finally:
        page.close()


def test_status_values_mirror_live_into_the_task_info_line(
    browser: Browser,
    remote_url: str,
) -> None:
    """Writes to the status-bar spans (as the app does while a task
    runs) appear in the bullets of the open Task Info line, with labels
    stripped and the timer color carried over.  The status bar's
    machine span is NOT mirrored: the Machine row is painted from the
    daemon's configData / tabMachine replies
    (taskPanelSettingsInfo.test.js), so a bare DOM write to the span
    leaves the row alone."""
    page = _open_desktop_page(browser, remote_url, 1280)
    try:
        _open_task_info(page)
        page.evaluate(_WRITE_STATUS_JS)
        page.wait_for_function(
            "() => document.getElementById('meta-tokens')"
            ".textContent === '12,345'"
        )
        mirrored = page.evaluate(_READ_MIRROR_JS)
        assert mirrored["tokens"] == "12,345", mirrored
        assert mirrored["cost"] == "$1.23", mirrored
        assert mirrored["steps"] == "7", mirrored
        assert mirrored["time"] == "Running 5s", mirrored
        assert mirrored["timeColor"] == "rgb(255, 0, 0)", (
            "the running/done color of the timer must carry over: "
            f"{mirrored}"
        )
        assert mirrored["machine"] == "\u2014", mirrored
        assert "build-host-42" not in mirrored["listText"], mirrored
        for row in ("tokens", "cost", "steps", "time", "machine"):
            assert page.locator(f"#meta-{row}").is_visible(), row
    finally:
        page.close()


_MOBILE_WIDTH = 420

_MOBILE_LAYOUT_JS = """
() => {
  const vw = window.innerWidth;
  const panel = document.getElementById('meta-panel');
  const rect = panel.getBoundingClientRect();
  const btn = document.getElementById('meta-drawer-btn');
  const btnRect = btn.getBoundingClientRect();
  // The toggle is a composer footer icon: it sits in #footer-tools
  // right after the burger (#menu-btn), sized like it.
  const footerTools = document.getElementById('footer-tools');
  const menuRect = document
    .getElementById('menu-btn')
    .getBoundingClientRect();
  const output = document.getElementById('output').getBoundingClientRect();
  const app = document.getElementById('app').getBoundingClientRect();
  return {
    open: panel.classList.contains('open'),
    inert: panel.hasAttribute('inert'),
    position: getComputedStyle(panel).position,
    panelLeft: rect.left,
    panelRight: rect.right,
    panelWidth: rect.width,
    viewport: vw,
    statusBarHidden:
      document.getElementById('tab-status-bar').offsetParent === null,
    btnVisible: btn.offsetParent !== null,
    btnExpanded: btn.getAttribute('aria-expanded'),
    btnInFooterTools: btn.parentElement === footerTools,
    btnAfterMenuBtn: btn.previousElementSibling === document.getElementById('menu-btn'),
    btnBelowTranscript: btnRect.top >= output.bottom - 1,
    btnSameRowAsMenuBtn:
      Math.abs(btnRect.top - menuRect.top) <= 1 && btnRect.left >= menuRect.right,
    btnSize: [btnRect.width, btnRect.height],
    menuBtnSize: [menuRect.width, menuRect.height],
    appWidth: app.width,
    focusedId: document.activeElement && document.activeElement.id,
  };
}
"""


_DRAWER_OPEN_JS = "() => document.getElementById('meta-panel').classList.contains('open')"


def _open_mobile_page(browser: Browser, url: str) -> Page:
    """Open the remote page below the 900px desktop breakpoint."""
    page = browser.new_page(
        viewport={"width": _MOBILE_WIDTH, "height": 900},
    )
    goto_retrying_network_change(page, url)
    page.wait_for_selector("body.remote-chat", state="attached")
    page.evaluate(_PREPARE_JS)
    page.wait_for_function(
        "() => !document.body.classList.contains('remote-desktop')"
    )
    return page


def test_mobile_hides_status_bar_and_parks_the_drawer_offscreen(
    browser: Browser,
    remote_url: str,
) -> None:
    """Below the 900px breakpoint the status bar STAYS hidden (the Task
    Info line carries its values) and the panel waits off-screen right,
    inert, behind a toggle that lives among the composer's footer icons
    (in #footer-tools right after the burger, on its row and sized like
    it, below the chat transcript) so it never shrinks the chat area."""
    page = _open_mobile_page(browser, remote_url)
    try:
        layout = page.evaluate(_MOBILE_LAYOUT_JS)
        assert layout["statusBarHidden"] is True, (
            "the top status bar must stay hidden on mobile; the Task Info "
            f"line shows those values instead: {layout}"
        )
        assert layout["position"] == "fixed", layout
        assert layout["panelLeft"] >= layout["viewport"] - 1, (
            f"the closed drawer must sit off-screen right: {layout}"
        )
        assert layout["open"] is False and layout["inert"] is True, (
            f"the closed drawer must be inert (out of tab order): {layout}"
        )
        assert layout["btnVisible"] is True, layout
        assert layout["btnExpanded"] == "false", layout
        assert layout["btnInFooterTools"] and layout["btnAfterMenuBtn"], (
            f"the toggle must sit in #footer-tools right after #menu-btn: {layout}"
        )
        assert layout["btnSameRowAsMenuBtn"] is True, (
            f"the toggle must share the burger's footer row: {layout}"
        )
        # The window is narrow but a mouse's (no touch): the composer's
        # icons are 28px for a mouse at any width, 36px for a finger.
        assert layout["btnSize"] == layout["menuBtnSize"] == [28, 28], (
            f"the toggle must be a 28px footer icon like the burger: {layout}"
        )
        assert layout["btnBelowTranscript"] is True, (
            f"the toggle must not steal space from the chat transcript: {layout}"
        )
        assert layout["appWidth"] == pytest.approx(
            layout["viewport"], abs=1,
        ), f"the chat column must keep the full width: {layout}"
    finally:
        page.close()


def test_mobile_drawer_slides_in_from_the_right_and_dismisses(
    browser: Browser,
    remote_url: str,
) -> None:
    """The footer button slides the card in over the chat, which it
    covers (focus on the close button, which a narrow window on a
    computer keeps, in the card's top right corner); the close button
    and Escape each dismiss it, handing focus back to the toggle."""
    page = _open_mobile_page(browser, remote_url)
    try:
        page.click("#meta-drawer-btn")
        page.wait_for_function(
            "() => document.getElementById('meta-panel')"
            f".getBoundingClientRect().right <= {_MOBILE_WIDTH} + 1"
        )
        layout = page.evaluate(_MOBILE_LAYOUT_JS)
        assert layout["open"] is True and layout["inert"] is False, layout
        assert layout["panelRight"] == pytest.approx(
            _MOBILE_WIDTH, abs=1,
        ), f"the open drawer must hug the right edge: {layout}"
        assert layout["panelWidth"] == pytest.approx(_MOBILE_WIDTH, abs=1), (
            f"the open card fills the window: {layout}"
        )
        assert layout["btnExpanded"] == "true", layout
        assert layout["focusedId"] == "meta-close", layout
        # The button ends 12px from the card's right edge and starts
        # 16px under its top.
        close = page.get_by_role("button", name="Close side panel").bounding_box()
        assert close is not None
        assert [_MOBILE_WIDTH - close["x"] - close["width"], close["y"]] == pytest.approx(
            [12, 16], abs=1,
        ), close

        # Dismissal 1: the drawer's own close button.
        page.click("#meta-close")
        page.wait_for_function(
            "() => !document.getElementById('meta-panel')"
            ".classList.contains('open')"
        )
        layout = page.evaluate(_MOBILE_LAYOUT_JS)
        assert layout["inert"] is True, layout
        assert layout["focusedId"] == "meta-drawer-btn", (
            f"closing must hand focus back to the toggle: {layout}"
        )

        # Dismissal 2: Escape, with the focus on a control further into
        # the card, which the keyboard opens and Tab walks.
        page.keyboard.press("Enter")
        page.wait_for_function(_DRAWER_OPEN_JS)
        page.keyboard.press("Tab")
        assert page.evaluate("document.activeElement.matches('#meta-panel :not(#meta-close)')")
        page.keyboard.press("Escape")
        page.wait_for_function(f"() => !({_DRAWER_OPEN_JS})()")
        assert page.evaluate("document.activeElement.id") == "meta-drawer-btn"
    finally:
        page.close()
