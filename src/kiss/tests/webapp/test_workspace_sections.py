# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (the `harness` module fixture is imported from
#   kiss.tests.server.test_explorer_scm_commands and is intentionally
#   shadowed by test parameters of the same name)
"""End-to-end browser tests for the remote webapp's workspace views.

The side panel on the right of the remote webapp carries one
collapsible section for the workspace, Apps · Explorer · Source
Control, beside Users, Skills · Extensions · Plugins and
Connectors · Schedule · Spend.  It has a tab for each of its three
views, and shows the view whose tab is picked; Apps is the one a page
opens on:

* **Apps** — a grid of tiles, one per app (Terminal, Browser, Office
  and, in the whole product, Baby TV); a tile click opens the app;
* **Explorer** — the workspace folder tree (``listDir`` →
  ``dirListing``); a folder click lists it in place, a file click opens
  the file as a content tab (``openFile`` → ``fileContent``);
* **Source Control** — the working tree's changes (``gitStatus``) and
  a graph of the recent commits (``gitLog``), each expandable to the
  files it modified.

A view asks the daemon for its content only while it is on show, so a
test about the Explorer or Source Control picks its tab first.

The history panel on the left holds the Chats view alone; above its
search box stand three rows, New (a new chat), Projects and Settings.

Every test drives a REAL headless Chromium (Playwright) against a REAL
:class:`RemoteAccessServer` over ``wss://`` whose work dir is a REAL
git repository (see ``build_repo``) — no mocks.
"""

from __future__ import annotations

import json
import os

import pytest
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
from playwright.sync_api import sync_playwright

from kiss.agents.sorcar import persistence
from kiss.core.user_config import record_recent_work_dir
from kiss.tests.conftest import (
    goto_retrying_network_change,
    mark_version_seen,
    reload_retrying_network_change,
)
from kiss.tests.server.test_explorer_scm_commands import (
    harness,  # noqa: F401  (module fixture used by param name)
)
from kiss.tests.webapp.test_content_tab_editing import _dismiss_toasts
from kiss.tests.webapp.test_meta_panel_sections import panel_insets, shown_panel_fonts
from kiss.tests.webapp.test_remote_stylesheet_cascade_sweep1030 import _UNREACHABLE_JS


@pytest.fixture(scope="module")
def browser():
    """One shared headless Chromium for every test in this module.

    ``--ignore-certificate-errors`` makes the first TLS handshake of every
    request accept the harness's self-signed certificate.  With only the
    context's ``ignore_https_errors`` Chromium rejects the certificate
    once per request and restarts the transaction, and a restarted
    request can be bound to connect jobs opened for the other ~20
    not-yet-restarted page requests, each failing on the certificate
    again; after 32 such restarts the request fails with
    ``net::ERR_TOO_MANY_RETRIES`` (Chromium issue 40418163); that is the
    failure once seen on this module's initial ``page.goto`` under load.
    """
    with sync_playwright() as p:
        b = p.chromium.launch(headless=True, args=["--ignore-certificate-errors"])
        yield b
        b.close()


# Number of open tabs.  The chat whose group is on screen sits on the
# main row and on the group strip under it, so ids are counted once.
_OPEN_TAB_COUNT_JS = (
    "new Set(Array.from(document.querySelectorAll('.chat-tab[data-tab-id]'))"
    ".map(e => e.dataset.tabId)).size"
)

# transport.js hands every daemon frame to the app as a window ``message``
# event, and the listener of an init script runs before the app's own:
# once this one has counted a tab snapshot, the app has taken it in.
# (test_sidebar_menus, which imports from this module, has the same script.)
_COUNT_TAB_SNAPSHOTS_JS = """
window.addEventListener('message', event => {
  if (event.data && event.data.type === 'tabs_state') {
    window.__tabSnapshots = (window.__tabSnapshots || 0) + 1;
  }
});
"""


def _wait_for_tab_snapshot(page) -> None:
    """Wait until *page* has taken in the daemon's first tab snapshot.

    A page boots with a placeholder chat of its own.  The snapshot that
    answers its ``ready`` puts the registry's chat in its place when an
    earlier test of the module left one there (a chat started from the
    Chats panel is registered), so the chat the page keeps on screen is
    known only then: on Windows the snapshot came after the other waits
    of ``_open_page`` in every second or third run.
    """
    page.wait_for_function("() => window.__tabSnapshots > 0", timeout=30000)


def _open_page(browser, harness, width: int = 1400):
    """Open the remote page in desktop mode and record sent WS frames.

    Returns ``(context, page, sent_frames)``; *sent_frames* is a live
    list of the JSON frames the page sent over its WebSocket.  The
    profile has already seen the running version, so every section of
    the side panel starts expanded (not the fresh-install layout), and
    the page has the daemon's first tab snapshot.
    """
    context = browser.new_context(
        ignore_https_errors=True, viewport={"width": width, "height": 900},
    )
    mark_version_seen(context)
    context.add_init_script(_COUNT_TAB_SNAPSHOTS_JS)
    page = context.new_page()
    sent_frames: list[dict] = []

    def _on_ws(ws) -> None:
        def _on_sent(payload) -> None:
            try:
                sent_frames.append(json.loads(payload))
            except Exception:
                pass

        ws.on("framesent", _on_sent)

    page.on("websocket", _on_ws)
    for attempt in range(3):
        goto_retrying_network_change(page, harness.base_url + "/")
        try:
            page.wait_for_selector("#task-input", state="visible", timeout=30000)
            break
        except PlaywrightTimeoutError:
            # Under full-suite parallel load the page's first WS
            # connect/auth round-trip can stall past the wait while the
            # element stays hidden; a fresh navigation re-establishes
            # the socket.  Persistent invisibility still fails.
            if attempt == 2:
                raise
    page.wait_for_selector("body.remote-desktop", state="attached")
    # The workspace is known once the config reply landed.
    page.wait_for_function(
        "document.getElementById('meta-workdir').textContent.length > 1",
        timeout=30000,
    )
    _wait_for_tab_snapshot(page)
    return context, page, sent_frames


def _explorer_row_sel(suffix: str, cls: str = "") -> str:
    """Selector for the Explorer row whose path ends with *suffix*.

    *suffix* is written with ``/``; the daemon reports native paths, so
    on Windows the separators become ``\\`` (escaped for the CSS
    attribute string).  *cls* is an optional extra class such as
    ``.is-dir``.
    """
    native = suffix.replace("/", os.sep).replace("\\", "\\\\")
    return f".explorer-row{cls}[data-explorer-path$='{native}']"


def _focus_ends_with(suffix: str) -> str:
    """JS expression: the focused Explorer row's path ends with *suffix*
    (written with ``/``; the daemon reports native separators)."""
    return (
        "document.activeElement.dataset.explorerPath.endsWith("
        f"{json.dumps(suffix.replace('/', os.sep))})"
    )


def _explorer_row(page, name: str):
    return page.locator(_explorer_row_sel("/" + name))


def _sent(frames: list[dict], kind: str) -> list[dict]:
    return [f for f in frames if f.get("type") == kind]


def _toggle_sel(section_id: str) -> str:
    return f"#{section_id} .meta-section-toggle"


def _show_section(page, section_id: str) -> None:
    """Expand the section if it is collapsed (an expanded section is
    live already)."""
    if page.locator(f"#{section_id}.collapsed").count():
        page.click(_toggle_sel(section_id))
    page.wait_for_selector(f"#{section_id}:not(.collapsed)", state="attached")


def _show_view(page, view: str) -> None:
    """Bring a workspace view on show: expand the Apps · Explorer ·
    Source Control section if it is collapsed and pick the view's tab
    (*view* is ``launcher`` for the Apps grid, ``explorer`` or
    ``scm``)."""
    _show_section(page, "meta-explorer")
    page.click(f"#meta-{view}-tab")
    page.wait_for_selector(f"#meta-{view}-pane:not([hidden])", state="attached")


def _assert_view_set_like_the_panel(page, names: list[str], rows: list[str]) -> None:
    """The view on show is set like the rest of the side panel: its
    text (elements of the classes *names*) as a Task Info row (which has
    a chat summary's font) or, what is secondary to it, at the size of a
    section's header; the fill of its rows (the selectors *rows*)
    reaching out of the panel's column, which the section's header
    keeps, halfway into the panel's padding, as every row of the panel."""
    shown = shown_panel_fonts(page, "#meta-list .meta-item", "#meta-panel .sidebar-hdr")
    for name in names:
        assert name in shown, (name, shown)
    header = "#meta-explorer .meta-section-hdr"
    insets = panel_insets(page, "meta-panel", [header, *rows])
    column = insets[header]
    for selector in rows:
        assert insets[selector] == pytest.approx(
            [column[0] / 2, column[1] / 2], abs=0.5,
        ), (selector, insets)


def _fold_section(page, section_id: str) -> None:
    """Collapse the section if it is expanded."""
    if not page.locator(f"#{section_id}.collapsed").count():
        page.click(_toggle_sel(section_id))
    page.wait_for_selector(f"#{section_id}.collapsed", state="attached")


def test_workspace_section_sits_in_the_side_panel(browser, harness):
    """The side panel stacks Users (always there, also on this daemon
    where nobody has signed in), Apps · Explorer · Source Control (the
    section with the id ``meta-explorer``), Skills · Extensions ·
    Plugins, Connectors · Schedule · Spend (the section with the id
    ``meta-apps``) and Recommendations (on show once the daemon has
    answered, also with no task as on this daemon).  Task Info is none
    of its sections: it is a line
    of the chat, the task's progress the top of its body, folded at the
    head of the welcome page while the chat shows no task.  The history
    panel on the left holds the Chats view alone, with no activity bar."""
    context, page, frames = _open_page(browser, harness)
    try:
        assert page.locator("#activity-bar").count() == 0
        page.wait_for_selector("#meta-recommendations", state="visible", timeout=30000)
        ids = page.eval_on_selector_all(
            "#meta-panel > .meta-section:not([hidden])",
            "els => els.map(e => e.id)",
        )
        assert ids == [
            "meta-users", "meta-explorer", "meta-skills", "meta-apps", "meta-recommendations",
        ]
        assert page.locator("#meta-panel").locator("#meta-info, #meta-list").count() == 0
        assert page.locator(
            "#welcome > #task-info > #task-info-body > #meta-info"
        ).count() == 1
        assert page.locator("#task-info > .tc-h").is_visible()
        assert page.locator("#task-info-body").is_hidden()
        # Recommendations ends the stack and says that nothing is suggested yet.
        assert page.eval_on_selector(
            "#meta-panel > .meta-section:last-of-type", "el => [el.id, el.hidden]",
        ) == ["meta-recommendations", False]
        assert page.locator("#meta-recommendations-empty").is_visible()
        # The label span only: the toggle also carries the
        # uncommitted-file count (#scm-hdr-count) once the git status
        # arrives, which this harness's repo has.
        assert page.eval_on_selector(
            "#meta-explorer .meta-section-toggle",
            "e => e.querySelector('span').textContent.trim()",
        ) == "Apps \u00b7 Explorer \u00b7 Source Control"
        # A tab for each view under the header, the one of Apps picked.
        assert page.eval_on_selector_all(
            "#meta-explorer .meta-tab",
            "els => els.map(e => [e.id, e.textContent, e.getAttribute('aria-selected')])",
        ) == [
            ["meta-launcher-tab", "Apps", "true"],
            ["meta-explorer-tab", "Explorer", "false"],
            ["meta-scm-tab", "Source Control", "false"],
        ]
        for view in ("launcher", "explorer", "scm"):
            assert page.locator(f"#meta-{view}-tab").is_visible()
        # The section is inside the docked panel on the right: the grid
        # of app tiles, the view a page opens on, with a tile to see.
        panel_box = page.locator("#meta-panel").bounding_box()
        grid_box = page.locator("#meta-launcher").bounding_box()
        assert panel_box is not None and grid_box is not None
        assert grid_box["x"] >= panel_box["x"]
        assert grid_box["x"] + grid_box["width"] <= panel_box["x"] + panel_box["width"] + 1
        assert page.locator("#meta-launcher .launcher-tile").first.is_visible()
        # The history panel's views start at its own left edge.
        sidebar_box = page.locator("#sidebar").bounding_box()
        views_box = page.locator("#sidebar-views").bounding_box()
        assert sidebar_box is not None and views_box is not None
        assert views_box["x"] < sidebar_box["x"] + 40
        assert page.locator("#sidebar-tab-history-panel").is_visible()
        assert page.locator("#history-list").is_visible()
        # The Explorer, out of sight behind the Apps tab, has not asked
        # for the workspace's folder.  It lists the folder once its tab
        # is picked, in the grid's place inside the panel; Source
        # Control shows in its place once its tab is picked.
        assert page.locator("#explorer-tree").is_hidden()
        assert page.locator("#scm-body").is_hidden()
        assert page.locator("#explorer-tree .explorer-row").count() == 0
        assert _sent(frames, "listDir") == []
        page.click("#meta-explorer-tab")
        page.wait_for_selector(".explorer-row.is-file", timeout=15000)
        assert page.locator("#meta-launcher").is_hidden()
        assert page.locator("#scm-body").is_hidden()
        tree_box = page.locator("#explorer-tree").bounding_box()
        assert tree_box is not None
        assert tree_box["x"] >= panel_box["x"]
        assert tree_box["x"] + tree_box["width"] <= panel_box["x"] + panel_box["width"] + 1
        page.click("#meta-scm-tab")
        page.wait_for_selector("#scm-graph .scm-commit", timeout=15000)
        assert page.locator("#explorer-tree").is_hidden()
        assert page.locator("#meta-launcher").is_hidden()
    finally:
        context.close()


def test_workspace_section_is_a_remote_only_surface(browser, harness):
    """The served markup carries the section ``hidden``; the page
    (body.remote-chat) lifts that once main.js runs."""
    context, page, _ = _open_page(browser, harness)
    try:
        html = context.request.get(harness.base_url + "/").text()
        served = 'id="meta-explorer" aria-label="Apps &middot; Explorer &middot; Source Control"'
        assert served + " hidden" in html
        assert page.evaluate("() => !document.getElementById('meta-explorer').hidden")
    finally:
        context.close()


def test_the_tabs_swap_the_views_and_the_section_folds_both(browser, harness):
    context, page, _ = _open_page(browser, harness)
    try:
        # One view shows at a time, the one whose tab is picked.  A page
        # opens on the Apps tab: the grid of tiles has nothing to
        # refresh, so the section's header shows no refresh button.
        assert page.locator("#meta-launcher").is_visible()
        assert page.locator("#explorer-tree").is_hidden()
        assert page.locator("#scm-body").is_hidden()
        assert page.locator("#explorer-refresh").is_hidden()
        assert page.locator("#scm-refresh").is_hidden()
        # The Explorer and Source Control each show with their own
        # refresh button in the header.
        _show_view(page, "explorer")
        page.wait_for_selector(".explorer-row.is-file", timeout=15000)
        assert page.locator("#meta-launcher").is_hidden()
        assert page.locator("#scm-body").is_hidden()
        assert page.locator("#explorer-refresh").is_visible()
        assert page.locator("#scm-refresh").is_hidden()
        _show_view(page, "scm")
        assert page.locator("#scm-body").is_visible()
        assert page.locator("#explorer-tree").is_hidden()
        assert page.locator("#meta-launcher").is_hidden()
        assert page.locator("#scm-refresh").is_visible()
        assert page.locator("#explorer-refresh").is_hidden()
        # Folding the section leaves its header alone.
        _fold_section(page, "meta-explorer")
        assert page.locator("#scm-body").is_hidden()
        assert page.locator("#meta-explorer-tabs").is_hidden()
        assert page.locator(_toggle_sel("meta-explorer")).get_attribute("aria-expanded") == "false"
        # The Chats view is unaffected.
        assert page.locator("#sidebar-tab-history-panel").is_visible()
        assert page.locator("#history-list").is_visible()
        # The section opens on the tab that was picked.
        _show_section(page, "meta-explorer")
        assert page.locator(_toggle_sel("meta-explorer")).get_attribute("aria-expanded") == "true"
        assert page.locator("#scm-body").is_visible()
        assert page.locator("#explorer-tree").is_hidden()
        _show_view(page, "explorer")
        assert page.locator("#explorer-tree").is_visible()
        assert page.locator("#scm-body").is_hidden()
        # Picking a tab leaves the tab strip and the header's title
        # where they are.  The working tree's status is on hand by now:
        # the header counts its files behind every tab, and its branch
        # is named in the Source Control pane (the Changes row), not in
        # the header, which is therefore as tall behind one tab as
        # behind another; behind the Apps tab, which has no refresh
        # button, the header keeps the room of one.
        page.wait_for_function("document.getElementById('scm-hdr-count').textContent === '4'")
        header_place = (
            "() => { const box = s => document.querySelector(s).getBoundingClientRect();"
            " const title = box('#meta-explorer .meta-section-toggle > span');"
            " return [box('#meta-explorer-tabs').top, title.left, title.width]; }"
        )
        behind_explorer = page.evaluate(header_place)
        _show_view(page, "scm")
        assert page.locator("#scm-branch").inner_text() == "main"
        assert page.locator("#scm-branch").is_visible()
        assert page.evaluate(header_place) == behind_explorer
        _show_view(page, "launcher")
        assert page.locator("#meta-launcher").is_visible()
        assert page.locator("#scm-body").is_hidden()
        assert page.locator("#explorer-refresh").is_hidden()
        assert page.locator("#scm-refresh").is_hidden()
        assert page.evaluate(header_place) == behind_explorer
    finally:
        context.close()


# The tiles of the Apps tab as they are laid out, in their order: the
# tile's id, name and box, the size of its icon (an <svg>, or the <img>
# of an app that brings its own picture), and what would be wrong with
# it: a tile outside the grid's box (or, of a grid that scrolls down,
# outside its two sides), an icon that reaches out of its tile at a
# side or is not above the name, a name cut short.  A row that the grid
# scrolled to ("scrolledTo") may end a fraction of a pixel under the
# box: the grid scrolls by whole pixels, and its rows overflow it by
# no whole number of them (0.1px is left with the fonts of macOS,
# 0.6px with those of Windows).
_APP_TILES_JS = """
() => {
  const grid = document.getElementById('meta-launcher').getBoundingClientRect();
  return [...document.querySelectorAll('#meta-launcher .launcher-tile')].map((tile) => {
    const box = tile.getBoundingClientRect();
    const icon = tile.querySelector('svg, img').getBoundingClientRect();
    const name = tile.querySelector('.launcher-tile-name');
    return {
      id: tile.id, name: name.textContent, left: box.left, top: box.top, width: box.width,
      icon: [icon.width, icon.height],
      inGrid: box.left >= grid.left - 0.5 && box.right <= grid.right + 0.5
        && box.top >= grid.top - 0.5 && box.bottom <= grid.bottom + 0.5,
      scrolledTo: box.top >= grid.top - 0.5 && box.bottom < grid.bottom + 1,
      betweenSides: box.left >= grid.left - 0.5 && box.right <= grid.right + 0.5,
      iconInTile: icon.left >= box.left - 0.05 && icon.right <= box.right + 0.05,
      iconOverName: icon.bottom <= name.getBoundingClientRect().top + 0.5,
      nameCut: name.scrollWidth > name.clientWidth,
    };
  });
}
"""

# The boxes, top to bottom, of what stands above the list of the Chats
# panel: the row of the panel's expand button, the rows New, Projects
# and Settings, and the search box.
_CHATS_ROWS_JS = """
() => ['.sidebar-expand-row', '#new-chat-row', '#projects-row', '#settings-row',
       '.history-search-row'].map((selector) => {
  const box = document.querySelector('#sidebar ' + selector).getBoundingClientRect();
  return {top: box.top, bottom: box.bottom, left: box.left, width: box.width,
          height: box.height};
})
"""

# The chat on screen, as a chat without a task is told from one with a
# task: the number of open tabs, whether the chat *left* is still one
# of them, the tab's title, the welcome screen in place of a
# transcript, and the composer's text.
_CHAT_ON_SCREEN_JS = (
    "(left) => { const api = window._testApi, welcome = document.getElementById('welcome');"
    " return {"
    f" tabs: {_OPEN_TAB_COUNT_JS},"
    " leftIsOpen: api.openTabs().some((t) => t.id === left),"
    " title: api.openTabs().find((t) => t.id === api.getActiveTabId()).title,"
    " welcome: !!welcome && welcome.getBoundingClientRect().height > 0,"
    " transcript: document.querySelectorAll('#output > .rc').length,"
    " draft: document.getElementById('task-input').value }; }"
)


def _seed_finished_chat(harness, chat_id: str) -> str:
    """Store a finished task as the chat *chat_id*, for the Chats panel
    to list, and return the task's id (``persistence._delete_task``
    takes the task away again)."""
    task_id, _ = persistence._add_task(
        "Left task", chat_id, {"work_dir": str(harness.work_dir)},
    )
    persistence._queue_chat_event(
        {"type": "result", "text": "success: true", "summary": "<p>left result</p>",
         "success": True},
        task_id=task_id,
    )
    persistence._flush_chat_events()
    persistence._save_task_result("left result", task_id=task_id)
    return task_id


def _new_chat_after(page, chat_id: str, control: str) -> dict:
    """Open the finished chat *chat_id* from the Chats panel, leave it
    with a click on *control* and return the chat then on screen (see
    ``_CHAT_ON_SCREEN_JS``), once the composer has the keyboard."""
    page.locator(
        f"#history-list .history-chat-group[data-chat-id='{chat_id}'] .history-chat-header"
    ).click(timeout=30000)
    # Its transcript is on screen: the page knows the chat is idle.
    page.wait_for_selector("#output > .rc", timeout=30000)
    left = page.evaluate("window._testApi.getActiveTabId()")
    page.click(control)
    page.wait_for_function(
        "left => window._testApi.getActiveTabId() !== left"
        " && document.activeElement.id === 'task-input'",
        arg=left, timeout=15000,
    )
    shown: dict = page.evaluate(_CHAT_ON_SCREEN_JS, left)
    return shown


def test_apps_tab_is_a_grid_of_tiles_and_the_chats_rows_open_a_chat_and_the_settings(
    browser, harness,
):
    """The apps are tiles of the Apps tab, laid out as a grid inside
    the side panel, none of them in the strip that ends it.  A chat
    is started and the Settings sheet opened from the Chats panel,
    whose rows New, Projects and Settings stand between the row of its
    expand button and its search box.  On a tablet, where both panels are
    drawers, Settings leaves the Chats drawer for the sheet, and the
    grid is in the side panel's drawer."""
    task_id = _seed_finished_chat(harness, "left-for-new")
    context, page, _ = _open_page(browser, harness)
    try:
        # Apps is the tab picked without a click, and the one that
        # brings the grid back after another view.
        apps_tab = page.locator("#meta-launcher-tab")
        assert apps_tab.get_attribute("aria-selected") == "true"
        _show_view(page, "scm")
        assert page.locator("#meta-launcher").is_hidden()
        apps_tab.click()
        assert apps_tab.get_attribute("aria-selected") == "true"
        assert page.locator("#meta-launcher").is_visible()
        # The apps are its tiles (Connect, SDLC and Baby TV in the whole
        # product only), none of them a line of the composer's "..." menu
        # or a button of the panel's strip.
        tiles = page.evaluate(_APP_TILES_JS)
        apps = [["terminal-btn", "Terminal"], ["browser-btn", "Browser"], ["office-btn", "Office"]]
        private = [
            ["connect-btn", "Connect"], ["sdlc-btn", "SDLC"], ["simpleapp-btn", "Baby TV"],
        ]
        assert [[t["id"], t["name"]] for t in tiles] in (apps, [*apps, *private])
        assert page.locator("#more-menu, #meta-footer").locator(
            ".launcher-tile, #terminal-btn, #browser-btn, #office-btn, #connect-btn, #sdlc-btn, "
            "#simpleapp-btn",
        ).count() == 0
        # A grid: the tiles stand side by side, a 4px gap between two,
        # all as wide as the first; each between the grid's sides, with
        # its icon, a square of 2.25rem, above its name, which is not cut.
        first = tiles[0]
        first_row = [t for t in tiles if t["top"] == first["top"]]
        assert len(first_row) >= 3, tiles
        for column, tile in enumerate(first_row):
            left = first["left"] + column * (first["width"] + 4)
            assert tile["left"] == pytest.approx(left, abs=0.1), tiles
        for tile in tiles:
            assert tile["width"] == pytest.approx(first["width"], abs=0.1), tile
            assert tile["icon"] == pytest.approx([29.25, 29.25], abs=0.05), tile
            assert tile["betweenSides"] and tile["iconOverName"] and not tile["nameCut"], tile
        # The first row is inside the grid's box.  Four tiles fit a row
        # of this window, so the fifth app of the whole product starts a
        # second row, which the grid scrolls to, and the sixth is in it.
        assert all(tile["inGrid"] for tile in first_row), tiles
        for tile in tiles[len(first_row):]:
            page.locator(f"#{tile['id']}").scroll_into_view_if_needed()
            shown = {t["id"]: t for t in page.evaluate(_APP_TILES_JS)}
            assert shown[tile["id"]]["betweenSides"] and shown[tile["id"]]["scrolledTo"], shown
        page.locator(f"#{first['id']}").scroll_into_view_if_needed()
        # In the Chats panel three rows stand between the row of the
        # panel's expand button, which is alone in it, and the search
        # box, each directly under the one before and of its size.
        assert page.eval_on_selector_all(
            "#sidebar .sidebar-nav-row", "els => els.map(e => [e.id, e.textContent.trim()])",
        ) == [["new-chat-row", "New"], ["projects-row", "Projects"], ["settings-row", "Settings"]]
        assert page.eval_on_selector_all(
            "#sidebar .sidebar-expand-row > *", "els => els.map(e => e.className)",
        ) == ["kiss-expand-btn"]
        expand, new, projects, settings, search = page.evaluate(_CHATS_ROWS_JS)
        assert expand["bottom"] <= new["top"] and settings["bottom"] <= search["top"]
        for above, under in ((new, projects), (projects, settings)):
            assert under["top"] == pytest.approx(above["bottom"], abs=0.1)
            for side in ("left", "width", "height"):
                assert under[side] == pytest.approx(above[side], abs=0.1), side
        # The keyboard reaches them in that order, and nothing else,
        # on its way from the expand button to the search box.  The
        # composer takes the keyboard back for ~300ms after a chat came
        # on screen (focusInputWithRetry), here the chat the page
        # opened with: that is waited out before the keyboard is
        # followed.
        page.wait_for_timeout(500)
        page.focus("#sidebar .sidebar-expand-row > .kiss-expand-btn")
        stops: list[str] = []
        while stops[-1:] != ["history-search"] and len(stops) < 8:
            page.keyboard.press("Tab")
            stops.append(page.evaluate("document.activeElement.id"))
        assert stops == ["new-chat-row", "projects-row", "settings-row", "history-search"]
        # Settings opens the Settings sheet and closes it again; closed
        # with its own button, the sheet hands the keyboard back to the
        # row.
        settings_row = page.locator("#settings-row")
        assert settings_row.get_attribute("aria-expanded") == "false"
        settings_row.click()
        page.wait_for_selector("#settings-panel.open")
        assert settings_row.get_attribute("aria-expanded") == "true"
        settings_row.click()
        page.wait_for_selector("#settings-panel:not(.open)", state="attached")
        assert settings_row.get_attribute("aria-expanded") == "false"
        settings_row.click()
        page.wait_for_selector("#settings-panel.open")
        page.click("#settings-panel-close")
        page.wait_for_selector("#settings-panel:not(.open)", state="attached")
        assert page.evaluate("document.activeElement.id") == "settings-row"
        # New leaves a chat that has a task for a chat without one,
        # exactly as the composer's New chat button does: the chat left is
        # retired, the welcome screen shows and the composer, empty, has
        # the keyboard.
        by_row = _new_chat_after(page, "left-for-new", "#new-chat-row")
        assert by_row == {
            "tabs": 1, "leftIsOpen": False, "title": "new chat", "welcome": True,
            "transcript": 0, "draft": "",
        }
        assert _new_chat_after(page, "left-for-new", "#new-chat-btn") == by_row
    finally:
        context.close()
        # The other tests share the server: the seeded task goes with the test.
        persistence._delete_task(task_id)
    # A tablet is neither the desktop nor a phone: both panels are
    # drawers.  Settings closes the Chats drawer, which would cover the
    # sheet, and with the row out of reach the sheet hands the keyboard
    # to the drawer's button when it closes.
    context, page, _ = _open_page_mobile(browser, harness, width=800, height=900)
    try:
        assert not page.evaluate("document.body.matches('.remote-desktop, .remote-mobile')")
        # Before a drawer opens: see
        # test_phone_drawer_holds_the_views_and_closes_on_file_open.
        _dismiss_toasts(page)
        page.click("#menu-btn")
        page.wait_for_selector("#sidebar.open")
        page.click("#settings-row")
        page.wait_for_selector("#settings-panel.open")
        assert page.locator("#sidebar.open").count() == 0
        page.click("#settings-panel-close")
        page.wait_for_selector("#settings-panel:not(.open)", state="attached")
        assert page.evaluate("document.activeElement.id") == "menu-btn"
        # The side panel's drawer is wide enough for all the tiles in a row.
        page.click("#meta-drawer-btn")
        page.wait_for_selector("#meta-panel.open")
        tiles = page.evaluate(_APP_TILES_JS)
        assert len(tiles) >= 3 and len({t["top"] for t in tiles}) == 1, tiles
        assert all(t["inGrid"] for t in tiles), tiles
    finally:
        context.close()


def test_apps_tiles_shrink_with_a_panel_dragged_narrow(browser, harness):
    """The side panel can be dragged down to a strip narrower than
    an icon.  At every width on the way the grid spills nothing
    sideways and its tiles are between its two sides, each icon a
    square inside its tile and above the name: a tile, its icon and its
    name shrink with a column narrower than they like to be."""
    context, page, _ = _open_page(browser, harness)
    try:
        _show_view(page, "launcher")
        handle = page.locator("#meta-resizer")
        grip = handle.bounding_box()
        y = grip["y"] + grip["height"] / 2
        page.mouse.move(grip["x"] + grip["width"] / 2, y)
        page.mouse.down()
        widths = []
        # The last stop is past the window's edge: the panel keeps its
        # least width there.
        for from_edge in (140, 100, 78, 58, 40, 26, 14, -20):
            page.mouse.move(1400 - from_edge, y, steps=2)
            widths.append(page.eval_on_selector("#meta-panel", "panel => panel.offsetWidth"))
            spill = page.eval_on_selector(
                "#meta-launcher", "grid => grid.scrollWidth - grid.clientWidth",
            )
            assert spill <= 0, (widths, spill)
            for tile in page.evaluate(_APP_TILES_JS):
                assert tile["betweenSides"] and tile["iconInTile"], (widths, tile)
                assert tile["iconOverName"], (widths, tile)
                assert tile["icon"][0] == pytest.approx(tile["icon"][1], abs=0.05), (widths, tile)
                assert tile["icon"][0] <= 29.3, (widths, tile)
        page.mouse.up()
        assert widths == sorted(widths, reverse=True) and widths[0] > 100, widths
        assert widths[-1] == int(handle.get_attribute("aria-valuemin")) < 29, widths
    finally:
        context.close()


# The Connectors tab as it is laid out: the boxes of its search box and
# of its grid, the status line's text, every tile's app with its box,
# in the grid's order (a tile that is not on show has an empty one),
# and how its search row is set, then a Skills tab's: the row's two
# sides, its height and how far under it the status line starts.
_CONNECTORS_JS = """() => {
  const box = el => {
    const r = el.getBoundingClientRect();
    return {left: r.left, top: r.top, right: r.right, bottom: r.bottom};
  };
  const rowSet = tab => {
    const row = box(document.getElementById(`meta-${tab}-search`));
    const line = box(document.getElementById(`meta-${tab}-status`));
    return [row.left, row.right, row.bottom - row.top, line.top - row.bottom];
  };
  return {
    search: box(document.getElementById('meta-apps-query')),
    grid: box(document.getElementById('meta-apps-list')),
    status: document.getElementById('meta-apps-status').textContent,
    tiles: Array.from(
      document.querySelectorAll('#meta-apps-list .app-tile'),
      tile => ({app: tile.dataset.app, ...box(tile)})),
    rows: [rowSet('apps'), rowSet('skills')],
  };
}"""


def _tiles_on_show(shown: dict) -> list[tuple[str, float, float]]:
    """The app of every tile of *shown* (see ``_CONNECTORS_JS``) that has
    a box, and where its top left corner is in the grid.

    In the grid, not in the window: the sections above the grid change
    their heights when the Recommendations section comes up, a moment
    after the page is up, and the grid then moves with all its tiles
    (79px in a desktop window) between two looks at it.
    """
    grid = shown["grid"]
    return [
        (tile["app"], round(tile["left"] - grid["left"], 1), round(tile["top"] - grid["top"], 1))
        for tile in shown["tiles"]
        if tile["right"] > tile["left"] and tile["bottom"] > tile["top"]
    ]


def test_connectors_search_narrows_the_grid_to_the_tiles_it_names(browser, harness):
    """The Connectors tab has a search box over its grid, set as a
    Skills tab's, in the docked panel of a desktop window and in a
    phone's drawer, while that tab is picked.  A connector's name
    typed there leaves its tile alone in the grid, in the first cell,
    the only tile the Tab key stops at; a text no connector has says
    so on the status line; Escape, or the box's × on a phone, brings
    every tile back and closes nothing: the settings, open beside the
    panel, close with the next Escape."""
    for width, opener in ((1280, _open_page), (390, _open_page_mobile)):
        context, page, _ = opener(browser, harness, width=width)
        try:
            if width == 390:
                # Before the drawer opens: see
                # test_phone_drawer_holds_the_views_and_closes_on_file_open.
                _dismiss_toasts(page)
                page.click("#meta-drawer-btn")
                page.wait_for_selector("#meta-panel.open")
                # The drawer has slid in: nothing moves under the boxes.
                page.wait_for_function(
                    "document.getElementById('meta-panel').getAnimations().length === 0",
                )
            _show_section(page, "meta-apps")
            _show_section(page, "meta-skills")
            page.wait_for_selector("#meta-apps-list .app-tile", timeout=60000)
            everything = page.evaluate(_CONNECTORS_JS)
            search, grid = everything["search"], everything["grid"]
            tiles = _tiles_on_show(everything)
            assert len(tiles) == len(everything["tiles"]) > 3, everything
            # The box is inside the window, over the grid, set as a
            # Skills tab's, and goes with its tab.
            assert search["right"] - search["left"] > 100, search
            assert 0 <= search["left"] and search["right"] <= width, search
            assert search["top"] < search["bottom"] <= grid["top"], everything
            assert everything["rows"][0] == pytest.approx(everything["rows"][1], abs=0.05)
            page.click("#meta-schedule-tab")
            assert page.locator("#meta-apps-query").is_hidden()
            page.click("#meta-apps-tab")
            # Typed, a connector's name leaves its tile alone, where the
            # first tile was, and the line goes on counting them all.
            page.click("#meta-apps-query")
            page.keyboard.type("SLack")
            narrowed = page.evaluate(_CONNECTORS_JS)
            assert _tiles_on_show(narrowed) == [("slack", *tiles[0][1:])], narrowed
            assert narrowed["status"] == everything["status"]
            # Tab goes from the box over its × to that tile and leaves the grid.
            page.keyboard.press("Tab")
            page.keyboard.press("Tab")
            assert page.evaluate(
                "document.activeElement.closest('.app-tile').dataset.app",
            ) == "slack"
            page.keyboard.press("Tab")
            assert not page.evaluate(
                "document.getElementById('meta-apps-list').contains(document.activeElement)",
            )
            # A text no connector has: no tile, and the line says so.
            page.fill("#meta-apps-query", "no such connector")
            nothing = page.evaluate(_CONNECTORS_JS)
            assert _tiles_on_show(nothing) == [], nothing
            assert nothing["status"] == "No connectors found"
            assert page.locator("#meta-apps-status").is_visible()
            # Cleared, the box brings every tile back to its place.
            if width == 390:
                page.click("#meta-apps-query-clear")
                assert page.locator("#meta-panel.open").count() == 1
            else:
                page.click("#settings-row")
                page.wait_for_selector("#settings-panel.open")
                page.click("#meta-apps-query")
                page.keyboard.press("Escape")
                assert page.locator("#settings-panel.open").count() == 1
            assert page.evaluate(
                "[document.activeElement.id, document.activeElement.value]",
            ) == ["meta-apps-query", ""]
            cleared = page.evaluate(_CONNECTORS_JS)
            assert _tiles_on_show(cleared) == tiles, cleared
            assert cleared["status"] == everything["status"]
            if width != 390:
                page.keyboard.press("Escape")
                page.wait_for_selector("#settings-panel:not(.open)", state="attached")
        finally:
            context.close()


def test_explorer_lists_the_workspace_and_expands_folders(browser, harness):
    context, page, frames = _open_page(browser, harness)
    try:
        _show_view(page, "explorer")
        page.wait_for_selector(".explorer-row.is-file", timeout=15000)
        root = page.locator(".explorer-row[aria-level='1']")
        assert root.inner_text().strip() == "repo"
        assert "expanded" in (root.get_attribute("class") or "")
        names = page.eval_on_selector_all(
            ".explorer-row[aria-level='2'] .explorer-name",
            "els => els.map(e => e.textContent)",
        )
        assert names == [
            "dir", "feature.txt", "main-only.txt", "README.md",
            "untracked.txt",
        ]
        first = _sent(frames, "listDir")[0]
        assert first["path"] == str(harness.work_dir)
        assert first["workDir"] == str(harness.work_dir)
        # Expand a folder: its children are listed in place, one level
        # deeper; a second click collapses them again.
        assert _explorer_row(page, "dir/nested.py").count() == 0
        _explorer_row(page, "dir").click()
        page.wait_for_selector(
            _explorer_row_sel("/dir/nested.py"),
            timeout=15000,
        )
        nested = _explorer_row(page, "dir/nested.py")
        assert nested.get_attribute("aria-level") == "3"
        assert nested.is_visible()
        assert _explorer_row(page, "dir").get_attribute("aria-expanded") == "true"
        _explorer_row(page, "dir").click()
        assert nested.is_hidden()
        assert _explorer_row(page, "dir").get_attribute("aria-expanded") == "false"
        # Re-expanding does not ask the daemon again.
        n_before = len(_sent(frames, "listDir"))
        _explorer_row(page, "dir").click()
        assert nested.is_visible()
        assert len(_sent(frames, "listDir")) == n_before
    finally:
        context.close()


def test_explorer_file_click_opens_a_content_tab(browser, harness):
    context, page, frames = _open_page(browser, harness)
    try:
        _show_view(page, "explorer")
        page.wait_for_selector(".explorer-row.is-file", timeout=15000)
        tabs_before = page.evaluate(_OPEN_TAB_COUNT_JS)
        _explorer_row(page, "feature.txt").click()
        page.wait_for_function(
            f"{_OPEN_TAB_COUNT_JS} === {tabs_before + 1}",
            timeout=15000,
        )
        # Desktop split layout: content tabs sit on the content pane's row.
        titles = page.eval_on_selector_all(
            "#content-tab-list .chat-tab", "els => els.map(e => e.textContent)",
        )
        assert any("feature.txt" in t for t in titles)
        opened = _sent(frames, "openFile")
        assert len(opened) == 1
        assert opened[0]["path"] == str(harness.work_dir.resolve() / "feature.txt")
        assert opened[0]["workDir"] == str(harness.work_dir)
        # The file's own text is on screen in the content view (Monaco
        # or its <pre> fallback) — a sentinel that appears nowhere else
        # on the page.
        page.wait_for_function(
            "document.querySelector('.content-tab-view') && "
            "document.querySelector('.content-tab-view').innerText"
            ".includes('feature-file-sentinel-7c1e')",
            timeout=15000,
        )
        # The Explorer still shows the same workspace while the content
        # tab is active, and the docked panel stays open.
        assert page.locator(".explorer-row[aria-level='1']").inner_text().strip() == "repo"
        assert page.locator("#sidebar").evaluate("el => el.classList.contains('open')")
        # No chat tab was closed or created on the daemon by the open.
        assert not _sent(frames, "closeTab")
        assert not _sent(frames, "newChat")
    finally:
        context.close()


def test_source_control_shows_changes_and_commit_graph(browser, harness):
    context, page, frames = _open_page(browser, harness)
    try:
        _show_view(page, "scm")
        page.wait_for_selector("#scm-changes .scm-row", timeout=15000)
        page.wait_for_selector("#scm-graph .scm-commit", timeout=15000)
        assert page.locator("#scm-branch").inner_text() == "main"
        assert page.locator("#scm-changes-count").inner_text() == "4"
        group_hdrs = page.eval_on_selector_all(
            "#scm-changes .scm-group-hdr", "els => els.map(e => e.textContent)",
        )
        assert group_hdrs == ["Staged Changes (1)", "Changes (3)"]
        rows = page.eval_on_selector_all(
            "#scm-changes .scm-row",
            "els => els.map(e => [e.querySelector('.scm-path').textContent,"
            " e.querySelector('.scm-dir').textContent,"
            " e.querySelector('.scm-status').textContent])",
        )
        assert rows[0] == ["nested.py", "dir", "M"]
        assert sorted(r[2] for r in rows[1:]) == ["D", "M", "U"]
        deleted = page.locator("#scm-changes .scm-row.is-deleted")
        assert deleted.count() == 1
        assert deleted.get_attribute("data-scm-status") == "D"
        # The graph: the uncommitted-changes row, then the five commits
        # newest first; the merge commit carries the branch and tag.
        subjects = page.eval_on_selector_all(
            "#scm-graph .scm-commit .scm-commit-subject",
            "els => els.map(e => e.textContent)",
        )
        assert subjects[0] == "Uncommitted changes"
        assert subjects[1] == "Merge branch 'feature'"
        assert subjects[-1] == "first: add a.txt, README.md"
        assert len(subjects) == 6
        assert page.locator("#scm-graph-count").inner_text() == "5"
        head_refs = page.eval_on_selector_all(
            "#scm-graph .scm-commit .scm-ref.is-head",
            "els => els.map(e => e.textContent)",
        )
        assert head_refs == ["main"]
        tag_refs = page.eval_on_selector_all(
            "#scm-graph .scm-commit .scm-ref.is-tag",
            "els => els.map(e => e.textContent)",
        )
        assert tag_refs == ["v1"]
        # The merge forks the graph into two lanes: every row's SVG cell
        # is two lanes wide and the merge row draws two outgoing lines.
        widths = page.eval_on_selector_all(
            "#scm-graph .scm-graph-cell",
            "els => els.map(e => Number(e.getAttribute('width')))",
        )
        assert set(widths) == {28}
        n_paths = page.eval_on_selector_all(
            "#scm-graph .scm-commit-wrap",
            "els => els.map(e => e.querySelectorAll('path').length)",
        )
        # The uncommitted row is a tip: one line down to HEAD.  The
        # merge row: one line in from above, two out (one per parent).
        assert n_paths[0] == 1
        assert n_paths[1] == 3
        # Both requests carried the same token and the workspace.
        st = _sent(frames, "gitStatus")
        lg = _sent(frames, "gitLog")
        assert st and lg
        assert st[-1]["token"] == lg[-1]["token"]
        assert st[-1]["workDir"] == str(harness.work_dir)
        assert lg[-1]["limit"] == 50
        # Source Control and the Explorer are set like the rest of the
        # panel, each measured while its tab is the picked one; the
        # commit graph stays in the panel's column.
        _assert_view_set_like_the_panel(
            page,
            [
                "scm-branch", "scm-group-hdr", "scm-path", "scm-dir", "scm-status",
                "scm-commit-subject", "scm-ref", "scm-commit-meta",
            ],
            ["#scm-changes .scm-row", "#scm-graph .scm-commit"],
        )
        header, cell = "#meta-explorer .meta-section-hdr", "#scm-graph .scm-graph-cell"
        insets = panel_insets(page, "meta-panel", [header, cell])
        assert insets[cell][0] == pytest.approx(insets[header][0], abs=0.5), insets
        _show_view(page, "explorer")
        page.wait_for_selector(".explorer-row.is-file", timeout=15000)
        _assert_view_set_like_the_panel(page, ["explorer-name"], [".explorer-row"])
    finally:
        context.close()


def test_commit_click_lists_modified_files_and_opens_them(browser, harness):
    context, page, frames = _open_page(browser, harness)
    try:
        _show_view(page, "scm")
        page.wait_for_selector("#scm-graph .scm-commit", timeout=15000)
        second = page.locator(
            f"#scm-graph .scm-commit[data-scm-sha='{harness.shas['second']}']"
        )
        assert second.get_attribute("aria-expanded") == "false"
        second.click()
        assert second.get_attribute("aria-expanded") == "true"
        wrap = second.locator("xpath=..")
        files = wrap.locator(".scm-commit-files .scm-row")
        assert files.count() == 2
        listed = files.evaluate_all(
            "els => els.map(e => [e.querySelector('.scm-path').textContent,"
            " e.querySelector('.scm-status').textContent, e.title])",
        )
        assert listed == [
            ["b.txt", "R", "a.txt \u2192 b.txt"],
            ["nested.py", "A", "dir/nested.py"],
        ]
        # A merge commit lists what it brought in against its first
        # parent (VS Code's graph does the same).
        merge = page.locator(
            f"#scm-graph .scm-commit[data-scm-sha='{harness.shas['merge']}']"
        )
        merge.click()
        merge_files = merge.locator("xpath=..").locator(".scm-commit-files .scm-row")
        assert merge_files.evaluate_all(
            "els => els.map(e => [e.querySelector('.scm-path').textContent,"
            " e.querySelector('.scm-status').textContent])",
        ) == [["feature.txt", "A"]]
        # Clicking a listed file opens the file's diff (parent vs
        # commit) in a diff-editor tab, as VS Code does; the working
        # file itself is not opened.
        tabs_before = page.evaluate(_OPEN_TAB_COUNT_JS)
        files.nth(1).click()
        page.wait_for_function(
            f"{_OPEN_TAB_COUNT_JS} === {tabs_before + 1}",
            timeout=15000,
        )
        opened = _sent(frames, "openFile")
        assert not opened
        shows = _sent(frames, "gitShow")
        assert shows[-1]["mode"] == "diff"
        assert shows[-1]["sha"] == harness.shas["second"]
        assert shows[-1]["path"] == "dir/nested.py"
        # The diff's modified side carries the file's content.  Monaco
        # comes from a CDN with a 10 s load timeout in main.js; when a
        # loaded machine misses it, renderDiffContent shows the same
        # diff as a unified-diff <pre class="content-code-fallback">,
        # so the sentinel is accepted from either view (the pattern of
        # test_content_tab_file_links.py).
        page.wait_for_function(
            "(window.monaco && monaco.editor.getDiffEditors().some(d => {"
            "  const m = d.getModel();"
            "  return !!m && d.getContainerDomNode().isConnected"
            "    && m.modified.getValue().includes('nested-sentinel-4f2a'); }))"
            " || Array.from(document.querySelectorAll("
            "  '#content-tab-area .content-code-fallback')).some("
            "  p => p.textContent.includes('nested-sentinel-4f2a'))",
            timeout=30000,
        )
        # Collapse again.
        second.click()
        assert second.get_attribute("aria-expanded") == "false"
        assert files.first.is_hidden()
        # A deleted file in the Changes list opens its diff (HEAD vs the
        # missing working-tree file), never the file itself.
        tabs_before = page.evaluate(_OPEN_TAB_COUNT_JS)
        page.locator("#scm-changes .scm-row.is-deleted").click()
        page.wait_for_function(
            f"{_OPEN_TAB_COUNT_JS} === {tabs_before + 1}",
            timeout=15000,
        )
        assert not _sent(frames, "openFile")
        shows = _sent(frames, "gitShow")
        assert shows[-1]["mode"] == "diff"
        assert shows[-1]["sha"] == ""
        assert shows[-1]["path"] == "b.txt"
        page.wait_for_function(
            "Array.from(document.querySelectorAll('.chat-tab'))"
            ".some(t => t.textContent.includes('b.txt (Working Tree)'))",
            timeout=15000,
        )
    finally:
        context.close()


def test_uncommitted_row_lists_the_working_tree_changes(browser, harness):
    context, page, _ = _open_page(browser, harness)
    try:
        _show_view(page, "scm")
        page.wait_for_selector("#scm-graph .scm-commit.is-worktree", timeout=15000)
        row = page.locator("#scm-graph .scm-commit.is-worktree")
        assert row.locator(".scm-commit-meta").inner_text() == "4 files"
        row.click()
        paths = row.locator("xpath=..").locator(".scm-commit-files .scm-row").evaluate_all(
            "els => els.map(e => e.title)",
        )
        assert sorted(paths) == [
            "README.md", "b.txt (deleted)", "dir/nested.py", "untracked.txt",
        ]
    finally:
        context.close()


def test_collapsed_section_and_picked_tab_survive_a_reload(browser, harness):
    context, page, _ = _open_page(browser, harness)
    try:
        # With no tab picked yet the section opens on its first, Apps.
        assert page.locator("#meta-launcher-tab").get_attribute("aria-selected") == "true"
        assert page.locator("#meta-launcher").is_visible()
        _show_view(page, "scm")
        page.wait_for_selector("#scm-graph .scm-commit", timeout=15000)
        _fold_section(page, "meta-explorer")
        reload_retrying_network_change(page)
        page.wait_for_selector("#task-input", state="visible", timeout=30000)
        page.wait_for_selector("#meta-explorer.collapsed", state="attached", timeout=15000)
        assert page.locator("#scm-body").is_hidden()
        # Expanding it shows the view whose tab was picked, Source
        # Control, which loads the graph for the workspace.
        _show_section(page, "meta-explorer")
        assert page.locator("#meta-scm-tab").get_attribute("aria-selected") == "true"
        page.wait_for_selector("#scm-graph .scm-commit", timeout=15000)
        assert page.locator("#explorer-tree").is_hidden()
        assert page.locator("#meta-launcher").is_hidden()
        # The Explorer, picked with the section expanded, is the view
        # the next load opens on: it lists the workspace without a click.
        _show_view(page, "explorer")
        reload_retrying_network_change(page)
        page.wait_for_selector("#task-input", state="visible", timeout=30000)
        page.wait_for_selector(".explorer-row.is-file", timeout=15000)
        assert page.locator("#meta-explorer-tab").get_attribute("aria-selected") == "true"
        assert page.locator("#meta-launcher").is_hidden()
    finally:
        context.close()


def test_refresh_relists_folders_keeping_them_expanded(browser, harness):
    context, page, _ = _open_page(browser, harness)
    extra = harness.work_dir / "dir" / "later.txt"
    try:
        _show_view(page, "explorer")
        page.wait_for_selector(".explorer-row.is-file", timeout=15000)
        _explorer_row(page, "dir").click()
        page.wait_for_selector(
            _explorer_row_sel("/dir/nested.py"), timeout=15000,
        )
        extra.write_text("later\n")
        page.click("#explorer-refresh")
        page.wait_for_selector(
            _explorer_row_sel("/dir/later.txt"), timeout=15000,
        )
        assert _explorer_row(page, "dir").get_attribute("aria-expanded") == "true"
        assert _explorer_row(page, "dir/nested.py").is_visible()
        # Source Control picks the new file up as untracked on refresh.
        # Its own refresh: the Explorer's button reloads only the tree,
        # and the daemon's task-news broadcasts refresh the view at
        # times of their own (one that ran git before the file existed
        # would leave the count at 4 for good).
        _show_view(page, "scm")
        page.click("#scm-refresh")
        page.wait_for_function(
            "document.getElementById('scm-changes-count').textContent === '5'",
            timeout=15000,
        )
        extra.unlink()
        page.click("#scm-refresh")
        page.wait_for_function(
            "document.getElementById('scm-changes-count').textContent === '4'",
            timeout=15000,
        )
        # And the Explorer drops the vanished file on its next refresh.
        _show_view(page, "explorer")
        page.click("#explorer-refresh")
        page.wait_for_function(
            "sel => !document.querySelector(sel)",
            arg=_explorer_row_sel("/dir/later.txt"), timeout=15000,
        )
        assert _explorer_row(page, "dir/nested.py").is_visible()
    finally:
        if extra.exists():
            extra.unlink()
        context.close()


def test_symlink_cycle_is_not_expandable(browser, harness):
    """A folder that links back to one of its ancestors shows as a
    folder but refuses to expand (no endless tree, no request)."""
    context, page, frames = _open_page(browser, harness)
    link = harness.work_dir / "dir" / "up"
    link.symlink_to(harness.work_dir, target_is_directory=True)
    try:
        _show_view(page, "explorer")
        page.wait_for_selector(".explorer-row.is-file", timeout=15000)
        _explorer_row(page, "dir").click()
        page.wait_for_selector(
            _explorer_row_sel("/dir/up"), timeout=15000,
        )
        up = _explorer_row(page, "dir/up")
        assert "is-dir" in (up.get_attribute("class") or "")
        n_list = len(_sent(frames, "listDir"))
        up.click()
        page.wait_for_selector(".explorer-note", timeout=15000)
        note = page.locator(
            _explorer_row_sel("/dir/up") + " + .explorer-kids .explorer-note"
        )
        assert note.inner_text() == "(symbolic link cycle)"
        page.wait_for_timeout(300)
        assert len(_sent(frames, "listDir")) == n_list
        assert page.locator(
            _explorer_row_sel("/dir/up/dir")
        ).count() == 0
    finally:
        link.unlink()
        context.close()


def test_keyboard_model_roving_tabindex_and_arrows(browser, harness):
    """One tab stop per composite: one tree row; arrows move within,
    Right/Left step into/out of folders."""
    context, page, frames = _open_page(browser, harness)
    try:
        # The composer re-grabs focus for ~300ms after a tab activation
        # (focusInputWithRetry); wait it out before driving the tree.
        page.wait_for_timeout(500)
        _show_view(page, "explorer")
        page.wait_for_selector(".explorer-row.is-file", timeout=15000)
        # Exactly one row is in the tab order: the first (the root).
        row_stops = page.eval_on_selector_all(
            ".explorer-row", "els => els.map(e => e.tabIndex)",
        )
        assert row_stops.count(0) == 1
        assert row_stops[0] == 0
        page.focus(".explorer-row[aria-level='1']")
        page.keyboard.press("ArrowDown")  # -> dir
        assert page.evaluate(
            _focus_ends_with("/dir")
        )
        page.keyboard.press("ArrowRight")  # open dir
        page.wait_for_selector(
            _explorer_row_sel("/dir/nested.py"), timeout=15000,
        )
        assert _explorer_row(page, "dir").get_attribute("aria-expanded") == "true"
        page.keyboard.press("ArrowRight")  # step into first child
        assert page.evaluate(
            _focus_ends_with("/dir/nested.py")
        )
        page.keyboard.press("ArrowLeft")  # back to the parent folder
        assert page.evaluate(
            _focus_ends_with("/dir")
        )
        row_stops = page.eval_on_selector_all(
            ".explorer-row", "els => els.map(e => e.tabIndex)",
        )
        assert row_stops.count(0) == 1
        page.keyboard.press("ArrowLeft")  # collapse
        assert _explorer_row(page, "dir").get_attribute("aria-expanded") == "false"
        page.keyboard.press("End")
        assert page.evaluate(
            _focus_ends_with("/untracked.txt")
        )
        n_open = len(_sent(frames, "openFile"))
        page.keyboard.press("Enter")
        page.wait_for_function(
            f"{_OPEN_TAB_COUNT_JS} >= 2", timeout=15000,
        )
        assert len(_sent(frames, "openFile")) == n_open + 1
        # Source Control rows: one tab stop as well.
        _show_view(page, "scm")
        page.wait_for_selector("#scm-graph .scm-commit", timeout=15000)
        scm_stops = page.eval_on_selector_all(
            "#scm-body .scm-commit, #scm-body .scm-row",
            "els => els.map(e => e.tabIndex)",
        )
        assert scm_stops.count(0) == 1
    finally:
        context.close()


def test_orphaned_content_tab_keeps_browsing_its_folder(browser, harness):
    """A file opened from a chat keeps the Explorer on that chat's
    folder even after the chat was left for a new one and retired."""
    # A chat tab has no close control: a chat goes when it is left idle
    # for another one.  "+" leaves only a chat that has a task (a new
    # chat is kept as the new chat), so the file is opened from a
    # finished chat picked in the Chats panel.
    task_id = _seed_finished_chat(harness, "left-chat")
    context, page, frames = _open_page(browser, harness)
    try:
        new_chat_id = page.evaluate("window._testApi.getActiveTabId()")
        page.locator(
            "#history-list .history-chat-group[data-chat-id='left-chat'] .history-chat-header"
        ).click(timeout=30000)
        # Its transcript is on screen: the page knows the chat is idle.
        page.wait_for_selector("#output > .rc", timeout=30000)
        _show_view(page, "explorer")
        page.wait_for_selector(".explorer-row.is-file", timeout=15000)
        _explorer_row(page, "README.md").click()
        page.wait_for_function(
            f"{_OPEN_TAB_COUNT_JS} === 2", timeout=15000,
        )
        chat_id = page.evaluate("window._testApi.getActiveTabId()")
        # "+" leaves the chat for a new one while the content tab shows
        # in the content pane: the chat, idle, is retired, and the new
        # chat sits beside the orphaned file tab.
        page.click("#new-chat-btn")
        page.wait_for_function(
            "prev => window._testApi.openTabs().filter(t => !t.isContentTab)"
            ".every(t => t.id !== prev)",
            arg=chat_id,
            timeout=15000,
        )
        # The chat the page opened with was retired by the pick.
        assert [f["tabId"] for f in _sent(frames, "closeTab")] == [new_chat_id, chat_id]
        assert (
            page.locator("#content-tab-list .chat-tab.active .chat-tab-label").inner_text()
            == "README.md"
        )
        page.wait_for_timeout(300)
        assert page.locator(".explorer-row[aria-level='1']").inner_text().strip() == "repo"
        assert _explorer_row(page, "README.md").is_visible()
    finally:
        context.close()
        # The other tests share the server: the seeded task goes with the test.
        persistence._delete_task(task_id)


def test_views_out_of_sight_catch_up_when_shown(browser, harness):
    """Task news while a view is out of sight (its section collapsed,
    or another view's tab picked) marks it dirty: the view reloads
    the moment it shows instead of showing what it listed before."""
    context, page, frames = _open_page(browser, harness)
    extra = harness.work_dir / "arrived-later.txt"
    # The daemon's task news: a tasks_updated broadcast, delivered
    # through the page's own message channel exactly as the WebSocket
    # layer would.
    task_news = (
        "window.dispatchEvent(new MessageEvent('message', "
        "{data: {type: 'tasks_updated'}}))"
    )
    try:
        # Both views are loaded, each with its tab picked, Source
        # Control last; fold their section.
        _show_view(page, "explorer")
        page.wait_for_selector(".explorer-row.is-file", timeout=15000)
        _show_view(page, "scm")
        page.wait_for_selector("#scm-changes .scm-row", timeout=15000)
        _fold_section(page, "meta-explorer")
        n_list = len(_sent(frames, "listDir"))
        # A reload of Source Control asks for the status and the log.  The
        # status alone is also what the header's badge asks for every five
        # seconds, folded or not (``pollScmBadge``), and a page that took
        # four seconds to get here has that tick in the wait below (Windows
        # full run of 2026-11-30): the reload is told by its log.
        n_log = len(_sent(frames, "gitLog"))
        extra.write_text("late\n")
        # The task news arrives while the section is folded: no
        # request goes out...
        page.evaluate(task_news)
        page.wait_for_timeout(700)
        assert len(_sent(frames, "listDir")) == n_list
        assert len(_sent(frames, "gitLog")) == n_log
        # ...but the view on show reloads as soon as the section is
        # expanded, and the other one as soon as its tab is picked.
        _show_section(page, "meta-explorer")
        page.wait_for_function(
            "document.getElementById('scm-changes-count').textContent === '5'",
            timeout=15000,
        )
        assert len(_sent(frames, "listDir")) == n_list
        _show_view(page, "explorer")
        page.wait_for_selector(
            _explorer_row_sel("/arrived-later.txt"), timeout=15000,
        )
        # Behind the Apps tab both views are out of sight: task news
        # asks the daemon for neither, and each catches up once its tab
        # is picked.
        _show_view(page, "launcher")
        n_list, n_log = len(_sent(frames, "listDir")), len(_sent(frames, "gitLog"))
        extra.unlink()
        page.evaluate(task_news)
        page.wait_for_timeout(700)
        assert len(_sent(frames, "listDir")) == n_list
        assert len(_sent(frames, "gitLog")) == n_log
        _show_view(page, "explorer")
        page.wait_for_function(
            "sel => !document.querySelector(sel)",
            arg=_explorer_row_sel("/arrived-later.txt"), timeout=15000,
        )
        _show_view(page, "scm")
        page.wait_for_function(
            "document.getElementById('scm-changes-count').textContent === '4'",
            timeout=15000,
        )
    finally:
        if extra.exists():
            extra.unlink()
        context.close()


def test_phone_drawer_holds_the_views_and_closes_on_file_open(browser, harness):
    """On the phone layout the views live in the side panel's drawer: its
    close button must not sit on top of the Explorer / Source Control
    refresh button, and opening a file closes the drawer so the tab
    shows."""
    context, page, frames = _open_page_mobile(browser, harness)
    try:
        # At phone width a notification toast sits at the top of the
        # page, over the top of the open drawer and the buttons probed
        # there, so it goes first.
        _dismiss_toasts(page)
        page.click("#meta-drawer-btn")
        page.wait_for_selector("#meta-panel.open", timeout=15000)
        # Let the drawer's slide-in transition finish before probing
        # what is painted at the buttons' positions.
        page.wait_for_timeout(500)
        _show_view(page, "explorer")
        page.wait_for_selector(".explorer-row.is-file", timeout=15000)
        n_list = len(_sent(frames, "listDir"))
        hit = page.evaluate(
            """() => {
              const b = document.getElementById('explorer-refresh')
                .getBoundingClientRect();
              const el = document.elementFromPoint(
                b.x + b.width / 2, b.y + b.height / 2);
              return el && el.closest('button') ? el.closest('button').id : '';
            }"""
        )
        assert hit == "explorer-refresh"
        page.locator("#explorer-refresh").click()
        page.wait_for_timeout(300)
        assert page.locator("#meta-panel").evaluate("el => el.classList.contains('open')")
        assert len(_sent(frames, "listDir")) == n_list + 1
        _show_view(page, "scm")
        hit = page.evaluate(
            """() => {
              const b = document.getElementById('scm-refresh')
                .getBoundingClientRect();
              const el = document.elementFromPoint(
                b.x + b.width / 2, b.y + b.height / 2);
              return el && el.closest('button') ? el.closest('button').id : '';
            }"""
        )
        assert hit == "scm-refresh"
        # Opening a file from the drawer closes it so the tab shows.
        _show_view(page, "explorer")
        _explorer_row(page, "README.md").click()
        page.wait_for_function(
            "!document.getElementById('meta-panel').classList.contains('open')",
            timeout=15000,
        )
    finally:
        context.close()


def _open_page_mobile(browser, harness, width: int = 390, height: int = 844):
    """Open the remote page at a phone width (drawer layout), or in a
    window of another size narrower than the desktop's, a tablet's say,
    where both panels are drawers as well."""
    context = browser.new_context(
        ignore_https_errors=True, viewport={"width": width, "height": height},
    )
    mark_version_seen(context)
    context.add_init_script(_COUNT_TAB_SNAPSHOTS_JS)
    page = context.new_page()
    sent_frames: list[dict] = []

    def _on_ws(ws) -> None:
        def _on_sent(payload) -> None:
            try:
                sent_frames.append(json.loads(payload))
            except Exception:
                pass

        ws.on("framesent", _on_sent)

    page.on("websocket", _on_ws)
    goto_retrying_network_change(page, harness.base_url + "/")
    page.wait_for_selector("#task-input", state="visible", timeout=30000)
    page.wait_for_function(
        "!document.body.classList.contains('remote-desktop')", timeout=15000,
    )
    # The config reply (workspace) has landed once the Task Info line
    # names a working directory instead of its placeholder dash.
    page.wait_for_function(
        "(() => { const t = document.getElementById('meta-workdir').textContent;"
        " return t !== '' && t !== '\\u2014'; })()",
        timeout=15000,
    )
    _wait_for_tab_snapshot(page)
    page.wait_for_timeout(500)
    return context, page, sent_frames


def test_views_report_a_plain_folder_without_git(browser, harness):
    """A workspace that is no git repository still browses in the
    Explorer; Source Control says so instead of failing silently."""
    context, page, _ = _open_page(browser, harness)
    try:
        # Give the chat another folder the way a user does, in the bottom
        # strip's drop-down: both views browse the chat's folder.
        _set_work_dir(page, str(harness.plain_dir))
        _show_view(page, "explorer")
        page.wait_for_selector(
            _explorer_row_sel("/plain/only.txt"), timeout=15000,
        )
        assert page.locator(".explorer-row[aria-level='1']").inner_text().strip() == "plain"
        # The folder is this chat's own: the shared server, whose working
        # directory is the default of every chat, stays on the repository.
        assert harness.server._agent_server.work_dir == str(harness.work_dir)
        _show_view(page, "scm")
        page.wait_for_function(
            "document.querySelector('#scm-changes .sidebar-empty') && "
            "document.querySelector('#scm-changes .sidebar-empty').textContent"
            ".startsWith('Not a git repository')",
            timeout=15000,
        )
        assert page.locator("#scm-branch").inner_text() == ""
        # With no count to show, the header's badge keeps its room, unseen.
        badge = (
            "(() => { const b = document.getElementById('scm-hdr-count');"
            " return [b.textContent, getComputedStyle(b).visibility,"
            " b.getBoundingClientRect().width]; })()"
        )
        text, visibility, room = page.evaluate(badge)
        assert (text, visibility) == ("", "hidden") and room > 0, (text, visibility, room)
        # The graph is filled by the separate gitLog reply, which may land
        # after gitStatus (each runs its own git subprocess); until then
        # the pane reads "Loading...".
        page.wait_for_function(
            "document.querySelector('#scm-graph .sidebar-empty') && "
            "document.querySelector('#scm-graph .sidebar-empty').textContent"
            ".startsWith('Not a git repository')",
            timeout=15000,
        )
        # Back to the repository: both views follow the chat's folder.
        _set_work_dir(page, str(harness.work_dir))
        page.wait_for_selector("#scm-graph .scm-commit", timeout=15000)
        assert page.locator("#scm-branch").inner_text() == "main"
        # The count of the repository's four uncommitted files takes the
        # room the badge kept: the title beside it has as much as before,
        # so a count that comes or goes never wraps it.
        text, visibility, width = page.evaluate(badge)
        assert (text, visibility) == ("4", "visible"), (text, visibility)
        assert width == pytest.approx(room, abs=1)
        _show_view(page, "explorer")
        page.wait_for_function(
            "document.querySelector(\".explorer-row[aria-level='1']\") && "
            "document.querySelector(\".explorer-row[aria-level='1']\")"
            ".textContent.trim() === 'repo'",
            timeout=15000,
        )
    finally:
        context.close()


def _open_workdir_picker(page) -> None:
    """Open the folder picker that changes the working directory: the
    "Choose ..." entry of the working directory drop-down of the strip
    at the bottom of the window."""
    # The button opens the list.  An entry reads as the option's label
    # does: between two left-to-right marks (main.js renderChatWorkDir),
    # which keep "/" and "..." in place where a path is laid out right
    # to left.
    page.click("#chat-workdir-wrap .strip-select-btn")
    page.click('#chat-workdir-wrap .search-select-item:text-is("\u200eChoose ...\u200e")')
    page.wait_for_selector("#folder-picker:not([hidden])", timeout=15000)


def _open_add_folder_picker(page) -> None:
    """Open the folder picker that adds a top-level folder to the
    Explorer: "Add Folder to Explorer..." in the context menu of the
    working directory's row."""
    page.locator("#explorer-tree > .explorer-row.is-root").first.click(button="right")
    page.locator(
        "#sidebar-context-menu .tree-ctx-item", has_text="Add Folder to Explorer...",
    ).click()
    page.wait_for_selector("#folder-picker:not([hidden])", timeout=15000)


def _set_work_dir(page, work_dir: str) -> None:
    """Give the chat on screen the folder *work_dir* through the bottom
    strip's working directory drop-down ("Choose ..." opens the folder
    picker, whose path box takes the directory) and wait for the Task
    Info line to name it."""
    _open_workdir_picker(page)
    page.fill("#folder-picker .folder-picker-input", work_dir)
    # The top-right notification container may cover the picker's
    # controls while a toast is up.
    _dismiss_toasts(page)
    page.click("#folder-picker .folder-picker-select")
    page.wait_for_selector("#folder-picker", state="hidden", timeout=15000)
    page.wait_for_function(
        "wd => document.getElementById('meta-workdir').textContent === wd",
        arg=work_dir,
        timeout=15000,
    )


# Where the folder picker lies in the side panel: its box (none
# before it first opens), the Explorer's tab strip over it and tree
# under it, the panel's box, the share of the panel a body has
# (--meta-body-share, which sets every body's minimum), and what would
# make the picker a dialog over the page.
_EXPLORER_PICKER_JS = """
() => {
  const box = (id) => {
    const el = document.getElementById(id);
    if (!el) return null;
    const r = el.getBoundingClientRect();
    return {top: r.top, bottom: r.bottom, left: r.left, right: r.right, height: r.height};
  };
  const panel = document.getElementById('meta-panel');
  const picker = document.getElementById('folder-picker');
  return {
    picker: box('folder-picker'), tabs: box('meta-explorer-tabs'),
    tree: box('explorer-tree'), panel: box('meta-panel'),
    share: parseFloat(getComputedStyle(panel).getPropertyValue('--meta-body-share')),
    position: picker && getComputedStyle(picker).position,
    role: picker && picker.getAttribute('role'),
    modal: document.querySelectorAll('[aria-modal]').length,
  };
}
"""


def _fold_sections_but(page, section_id: str) -> None:
    """Fold every expanded section of the side panel except
    *section_id*, as a user does who needs the panel's height for one
    section."""
    others = page.evaluate(
        "(keep) => [...document.querySelectorAll("
        "'#meta-panel .meta-section:not([hidden]):not(.collapsed)')]"
        ".map((s) => s.id).filter((id) => id !== keep)",
        section_id,
    )
    for other in others:
        page.click(_toggle_sel(other))
        page.wait_for_selector(f"#{other}.collapsed", state="attached")


def _turn_phone(page, width: int, height: int) -> None:
    """Give the window the size *width* x *height* and wait until the
    side panel's drawer, which is as tall as the window, has measured its
    bodies' share for it (main.js does so from a ResizeObserver, which
    the browser calls while it renders the next frame)."""
    page.set_viewport_size({"width": width, "height": height})
    page.wait_for_function(
        "(h) => document.getElementById('meta-panel').getBoundingClientRect().height === h",
        arg=height,
    )
    page.evaluate("() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)))")


def test_folder_picker_taller_than_the_screen_scrolls_to_its_buttons(browser, harness):
    """With a recent folder listed and its "New Folder" row open, the
    folder picker's rows are taller than a phone held sideways
    (568x320).  The picker is no dialog over the page: it opens in the
    flow of the side panel's drawer, at the top of the Explorer, whose
    tree gives it its room.  With the other sections folded it has
    what the headers leave, up to the half of the window a picker
    stops at, and scrolls: the path box at its top and the buttons at
    its bottom can all be brought under the pointer.  Cancel
    closes it, and the tree has its room and its share of the panel
    back, though the panel was laid out anew (the phone was turned)
    while the picker had them."""
    # A folder of its own: one the Explorer shows is not listed as recent.
    recent = os.path.join(harness.tmpdir, "recent")
    os.makedirs(recent, exist_ok=True)
    record_recent_work_dir(recent)
    context, page, _ = _open_page_mobile(browser, harness)
    try:
        # Before the drawer opens: see
        # test_phone_drawer_holds_the_views_and_closes_on_file_open.
        _dismiss_toasts(page)
        page.click("#meta-drawer-btn")
        page.wait_for_selector("#meta-panel.open", timeout=15000)
        page.wait_for_timeout(500)
        _show_view(page, "explorer")
        _fold_sections_but(page, "meta-explorer")
        _turn_phone(page, 568, 320)
        before = page.evaluate(_EXPLORER_PICKER_JS)
        assert before["tree"]["height"] > 40, "the tree has the room the headers leave"
        _open_add_folder_picker(page)
        page.wait_for_selector(
            "#folder-picker .folder-picker-recent:not([hidden]) .workdir-item", timeout=15000,
        )
        page.click("#folder-picker .folder-picker-new-btn")
        # The phone is turned upright and back: the panel is laid out
        # twice with the picker in it.
        _turn_phone(page, 390, 844)
        _turn_phone(page, 568, 320)
        shown = page.evaluate(_EXPLORER_PICKER_JS)
        assert (shown["role"], shown["position"], shown["modal"]) == ("region", "static", 0)
        # Between the Explorer's tabs and its tree, across the panel,
        # with the room the tree had: all of it up to half the window
        # (160px), which the four headers of a released page's panel
        # leave the tree 3px more than.
        assert shown["tabs"]["bottom"] <= shown["picker"]["top"] + 1
        assert shown["picker"]["bottom"] <= shown["tree"]["top"] + 1
        assert shown["picker"]["left"] >= shown["panel"]["left"]
        assert shown["picker"]["right"] <= shown["panel"]["right"] + 1
        assert shown["picker"]["height"] >= min(before["tree"]["height"], 320 / 2) - 2
        assert shown["tree"]["bottom"] <= before["tree"]["bottom"] + 1, "nothing is pushed down"
        assert page.evaluate(_UNREACHABLE_JS, [
            "#folder-picker .folder-picker-" + name
            for name in ("input", "new-create", "new-btn", "cancel", "select")
        ]) == []
        page.click("#folder-picker .folder-picker-cancel")
        page.wait_for_selector("#folder-picker", state="hidden", timeout=15000)
        after = page.evaluate(_EXPLORER_PICKER_JS)
        assert abs(after["tree"]["height"] - before["tree"]["height"]) <= 1
        assert abs(after["share"] - before["share"]) <= 1
        # The keyboard is back on the row whose menu opened the picker.
        assert page.evaluate(
            "document.activeElement.matches('#explorer-tree > .explorer-row.is-root')",
        )
    finally:
        context.close()
