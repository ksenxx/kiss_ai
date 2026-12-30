# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (the `harness` module fixture is imported from
#   kiss.tests.server.test_explorer_scm_commands and is intentionally
#   shadowed by test parameters of the same name)
"""End-to-end browser tests for the remote webapp's workspace views.

The right sidebar shows Apps above Recommendations. Each workspace
app opens from its tile in the Apps grid inside the sidebar: its
window takes the place of the search box and the grid, and the back
button that heads the section meanwhile brings them back. One app is
open at most, and none opens a content tab:
* **Explorer** — the workspace folder tree (``listDir`` →
  ``dirListing``); a folder click lists it in place, a file click opens
  the file as a content tab (``openFile`` → ``fileContent``) beside
  the Explorer, which stays open (a narrow page closes the drawer
  that holds it, to show the file);
* **Source Control** — the working tree's changes (``gitStatus``) and
  a graph of the recent commits (``gitLog``), each expandable to the
  files it modified.

The Explorer loads its tree when shown. Source Control also reports
the uncommitted file count on its tile, which shows with the grid,
while no app is open.

The history panel on the left holds the Chats view alone; above its
search box stand three rows, New (a new chat), Projects and Settings.

Every test drives a REAL headless Chromium (Playwright) against a REAL
:class:`RemoteAccessServer` over ``wss://`` whose work dir is a REAL
git repository (see ``build_repo``) — no mocks.
"""

from __future__ import annotations

import io
import json
import os
from collections import Counter
from functools import partial

import pytest
from PIL import Image
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
from playwright.sync_api import expect, sync_playwright

from kiss.agents.sorcar import persistence
from kiss.agents.sorcar.local_endpoint import bundle_frames
from kiss.core.user_config import record_recent_work_dir
from kiss.tests.conftest import (
    goto_retrying_network_change,
    mark_version_seen,
    reload_retrying_network_change,
)
from kiss.tests.server.test_explorer_scm_commands import (
    harness,  # noqa: F401  (module fixture used by param name)
    parent_workspace,  # noqa: F401  (fixture used by param name)
    sign_in_as_owner,
)
from kiss.tests.webapp.test_content_tab_editing import _dismiss_toasts
from kiss.tests.webapp.test_meta_panel_sections import (
    _ENTERED_JS,
    _PANEL_AT_REST_JS,
    _open_app,
    _suggest_a_task,
    _suggest_nothing,
    panel_insets,
    shown_panel_fonts,
)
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
# (test_sidebar_menus imports it, and this module's page helpers.)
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


def _append_json(frames: list[dict], payload) -> None:
    """Append the WebSocket frame *payload* to *frames* when it is JSON.

    The frames a daemon sends as one, a bundle of those that queued for
    the page behind a send (``bundle_frame``), are appended each on its
    own.
    """
    for frame in bundle_frames(payload):
        try:
            frames.append(json.loads(frame))
        except Exception:
            pass


def _observe_ws(sent: list[dict], received: list[dict] | None, ws) -> None:
    """Record the frames *ws* sends into *sent* (and, when *received* is
    a list, the frames it receives into *received*)."""
    ws.on("framesent", partial(_append_json, sent))
    if received is not None:
        ws.on("framereceived", partial(_append_json, received))


def _record_frames(page, received: list[dict] | None = None) -> list[dict]:
    """Return a live list of the JSON frames *page* sends over its
    WebSockets; the frames the daemon sends go into *received* when given."""
    sent: list[dict] = []
    page.on("websocket", partial(_observe_ws, sent, received))
    return sent


def _open_page(browser, harness, width: int = 1400, owner: bool = False):
    """Open the remote page in desktop mode and record sent WS frames.

    Returns ``(context, page, sent_frames)``; *sent_frames* is a live
    list of the JSON frames the page sent over its WebSocket.  The
    profile has already seen the running version and the page has the
    daemon's first tab snapshot.  An *owner*'s page may leave the
    daemon's folder (``sign_in_as_owner``); a browser's may not.
    """
    context = browser.new_context(
        ignore_https_errors=True, viewport={"width": width, "height": 900},
    )
    try:
        mark_version_seen(context)
        if owner:
            sign_in_as_owner(context, harness)
        context.add_init_script(_COUNT_TAB_SNAPSHOTS_JS)
        page = context.new_page()
        sent_frames = _record_frames(page)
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
    except BaseException:
        # The caller never gets the context to close: a live page left
        # in the module's browser keeps polling the shared daemon.
        context.close()
        raise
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
    """The chevron that folds a section: Recommendations have one in
    the corner of their card, on show while a card is; the Apps have
    none.  Neither section has a header."""
    return f"#{section_id} .meta-section-toggle"


def _show_section(page, section_id: str) -> None:
    """Expand the section if it is collapsed (an expanded section is
    live already)."""
    if page.locator(f"#{section_id}.collapsed").count():
        page.click(_toggle_sel(section_id))
    page.wait_for_selector(f"#{section_id}:not(.collapsed)", state="attached")
    # Let the panel finish making room for the section.
    page.wait_for_function(_PANEL_AT_REST_JS)


# The app of the side panel's Apps grid that holds each workspace view.
_VIEW_APPS = {"explorer": "explorer", "scm": "source-control"}


def _show_view(page, view: str) -> None:
    """Bring a workspace view on show (*view* is ``launcher`` for the
    Apps grid, ``explorer`` or ``scm``): wait for the Apps section,
    which has no header and never folds, to have its room in the panel
    and, for a view, tap its app's tile, which opens the app in the
    place of the grid.  The back button of an app that is open brings
    the grid back."""
    page.wait_for_selector("#meta-launcher-section", state="attached")
    # Let the panel finish making room for the section.
    page.wait_for_function(_PANEL_AT_REST_JS)
    shown = "#meta-launcher" if view == "launcher" else f"#meta-app-host #meta-{view}-pane"
    if page.locator(shown).is_visible():
        return
    if page.locator("#meta-app-back").is_visible():
        page.click("#meta-app-back")
    if view != "launcher":
        page.click(f"#{_VIEW_APPS[view]}-app-btn")
    page.wait_for_selector(shown, state="visible")


def _assert_view_set_like_the_panel(page, names: list[str], rows: list[str]) -> None:
    """The app's rows use the sidebar fonts (a row's, and a label's:
    the Chats list's day label, which a listed chat brings) and reach
    halfway into its gutters."""
    app = page.locator("#meta-app-host .kapp:visible").get_attribute("id")
    shown = shown_panel_fonts(
        page, "#meta-list .meta-item", "#history-list .history-day-sep", f"#{app} .kapp-main",
    )
    for name in names:
        assert name in shown, (name, shown)
    icon = f"#{app} .kapp-bar-icon"
    insets = panel_insets(page, app, [icon, *rows])
    column = insets[icon][0]
    assert column > 0
    for selector in rows:
        assert insets[selector] == pytest.approx(
            [column / 2, column / 2], abs=0.5,
        ), (selector, insets)


# The room that each of the section bodies has: its height less its
# top and bottom padding.
_BODY_ROOMS_JS = """els => els.map(e => {
  const s = getComputedStyle(e);
  return e.getBoundingClientRect().height - parseFloat(s.paddingTop)
    - parseFloat(s.paddingBottom);
})"""


def _fold_section(page, section_id: str) -> None:
    """Collapse the section if it is expanded."""
    if not page.locator(f"#{section_id}.collapsed").count():
        page.click(_toggle_sel(section_id))
    page.wait_for_selector(f"#{section_id}.collapsed", state="attached")
    # What the card showed fades out where it stood for a moment.
    page.wait_for_function(_PANEL_AT_REST_JS)


def test_workspace_apps_open_in_the_place_of_the_apps_grid(browser, harness):
    """Apps gets three quarters of the available room, Recommendations the rest.

    Task Info belongs to the chat, and Chats to the left sidebar. Both
    workspace views open in the right sidebar, where the Apps grid was.
    """
    context, page, frames = _open_page(browser, harness)
    try:
        assert page.locator("#activity-bar").count() == 0
        page.wait_for_selector("#meta-recommendations", state="visible", timeout=30000)
        ids = page.eval_on_selector_all(
            "#meta-panel > .meta-section:not([hidden])",
            "els => els.map(e => e.id)",
        )
        assert ids == ["meta-launcher-section", "meta-recommendations"]
        # The Apps have no header and no chevron to fold them by: the
        # section, named for a screen reader, starts with its search
        # row, which heads the panel (it starts where the panel's top
        # padding ends).  Recommendations have no header either: the
        # chevron that folds them is in their card, and none is on
        # show while no task is suggested.
        assert page.eval_on_selector(
            "#meta-launcher-section",
            "el => [el.getAttribute('aria-label'), el.firstElementChild.className,"
            " el.querySelectorAll('.meta-section-hdr, .meta-section-toggle').length]",
        ) == ["Apps", "meta-section-top", 0]
        assert page.locator(".meta-section-top > #meta-launcher-search").is_visible()
        assert page.evaluate(
            "(() => { const panel = document.getElementById('meta-panel');"
            " return document.querySelector('#meta-launcher-section > .meta-section-top')"
            ".getBoundingClientRect().top - panel.getBoundingClientRect().top - panel.clientTop"
            " - parseFloat(getComputedStyle(panel).paddingTop); })()",
        ) == pytest.approx(0, abs=0.5)
        assert page.eval_on_selector(
            "#meta-recommendations",
            "el => [el.getAttribute('aria-label'),"
            " el.querySelectorAll('.meta-section-hdr, .sidebar-hdr').length]",
        ) == ["Recommendations", 0]
        assert page.locator(_toggle_sel("meta-recommendations")).is_hidden()
        # The two bodies on show (a third, hidden one holds the windows
        # of the apps) split the flexible space after the grid's fixed
        # top and bottom padding has been reserved.
        bodies = page.locator("#meta-panel .meta-section-body:not([hidden])")
        apps, recommendations = bodies.evaluate_all(_BODY_ROOMS_JS)
        assert apps > 0
        assert apps == pytest.approx((apps + recommendations) * 3 / 4, abs=1)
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
        for app in _VIEW_APPS.values():
            assert page.locator(f"#meta-launcher #{app}-app-btn").is_visible()
            assert page.locator(f"#meta-app-host > #{app}-app").is_hidden()
        assert page.locator("#meta-app-back").is_hidden()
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
        # Explorer waits for the first click to request its folder.
        # Each app takes the place of the Apps grid, under the back
        # button, with the Apps' share of the room; neither opens a
        # content tab or expands over the chat.
        assert page.locator("#explorer-tree").is_hidden()
        assert page.locator("#scm-body").is_hidden()
        assert page.locator("#explorer-tree .explorer-row").count() == 0
        assert _sent(frames, "listDir") == []
        for view, row in [("explorer", ".explorer-row.is-file"), ("scm", "#scm-graph .scm-commit")]:
            _show_view(page, view)
            page.wait_for_selector(row, timeout=15000)
            assert page.locator("#meta-launcher").is_hidden()
            assert page.locator("#meta-launcher-search").is_hidden()
            assert page.locator(".meta-section-top > #meta-app-back").is_visible()
            assert page.locator("#task-input").is_visible()
            assert not page.locator("body.kiss-panel-expanded").count()
            window = page.locator(f"#meta-app-host > #{_VIEW_APPS[view]}-app")
            # A window slides up into its place as it comes in.
            window.evaluate(_ENTERED_JS)
            # The body of the windows stands where the grid's stood,
            # and the open window fills the room that body has.
            host_box = page.locator("#meta-app-host").bounding_box()
            box = window.bounding_box()
            assert host_box is not None and box is not None
            assert [host_box[key] for key in ("x", "y", "width")] == pytest.approx(
                [grid_box[key] for key in ("x", "y", "width")], abs=0.5,
            )
            assert [box[key] for key in ("x", "width")] == pytest.approx(
                [host_box[key] for key in ("x", "width")], abs=0.5,
            )
            apps, recommendations = bodies.evaluate_all(_BODY_ROOMS_JS)
            assert apps == pytest.approx((apps + recommendations) * 3 / 4, abs=1)
            assert box["height"] == pytest.approx(apps, abs=0.5)
            assert host_box["y"] - 0.5 <= box["y"]
            assert box["y"] + box["height"] <= host_box["y"] + host_box["height"] + 0.5
            assert page.locator("#content-tab-list .content-tab").count() == 0
        # One app is open at most: Source Control took the Explorer's place.
        assert page.locator("#explorer-tree").is_hidden()
    finally:
        context.close()


def _section_heads(page) -> list:
    """The boxes of the row that heads the Apps and of the header of
    Recommendations, once the panel's layout is at rest."""
    page.wait_for_function(_PANEL_AT_REST_JS)
    return [
        page.locator(selector).bounding_box()
        for selector in (
            "#meta-launcher-section > .meta-section-top", _toggle_sel("meta-recommendations"),
        )
    ]


def test_workspace_app_stays_open_when_recommendations_are_folded(browser, harness):
    context, page, _ = _open_page(browser, harness)
    try:
        # Neither app's toolbar appears until the app is opened.
        assert page.locator("#meta-launcher").is_visible()
        assert page.locator("#explorer-tree").is_hidden()
        assert page.locator("#scm-body").is_hidden()
        assert page.locator("#explorer-refresh").is_hidden()
        assert page.locator("#scm-refresh").is_hidden()
        # The Explorer and Source Control each show, in the place of
        # the grid, with their own refresh button in the header.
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
        # Folding Recommendations, the one section with a chevron to
        # fold it by (in the card of a suggested task, which it folds
        # to one line: the name of the task's kind goes), changes
        # neither the open app nor the Apps.
        _suggest_a_task(page)
        toggle = page.locator(_toggle_sel("meta-recommendations"))
        kind = page.locator("#meta-recommendations .recommendation-kind")
        _fold_section(page, "meta-recommendations")
        assert page.locator("#scm-body").is_visible()
        assert kind.is_hidden()
        assert page.locator("#meta-app-back").is_visible()
        assert page.locator("#meta-launcher").is_hidden()
        assert toggle.get_attribute("aria-expanded") == "false"
        # The Chats view is unaffected.
        assert page.locator("#sidebar-tab-history-panel").is_visible()
        assert page.locator("#history-list").is_visible()
        _show_section(page, "meta-recommendations")
        assert toggle.get_attribute("aria-expanded") == "true"
        assert kind.is_visible()
        assert page.locator("#scm-body").is_visible()
        assert page.locator("#explorer-tree").is_hidden()
        _show_view(page, "explorer")
        assert page.locator("#explorer-tree").is_visible()
        assert page.locator("#scm-body").is_hidden()
        # The back button brings the grid back. The branch lives in
        # Source Control; the tile counts files while its app is closed.
        _show_view(page, "launcher")
        assert page.locator("#explorer-tree").is_hidden()
        badge = page.locator("#source-control-app-btn .kapp-badge")
        badge.wait_for(state="visible")
        assert badge.inner_text() == "4"
        # The row that heads the Apps (their search box, or the back
        # button of the open app) and the header of Recommendations
        # stay where they are meanwhile.
        heads = [_section_heads(page)]
        assert None not in heads[0]
        # Reopening an app shows the window it left, and no content tab.
        _show_view(page, "scm")
        assert page.locator("#scm-branch").inner_text() == "main"
        assert page.locator("#scm-branch").is_visible()
        assert page.locator("#meta-app-host > .kapp:visible").count() == 1
        assert page.locator("#content-tab-list .content-tab").count() == 0
        heads.append(_section_heads(page))
        _show_view(page, "launcher")
        assert page.locator("#scm-body").is_hidden()
        assert page.locator("#scm-refresh").is_hidden()
        assert badge.inner_text() == "4"
        heads.append(_section_heads(page))
        assert heads[1:] == heads[:1] * 2, heads
    finally:
        context.close()


# The tiles of the Apps grid as they are laid out, in their order: the
# tile's id, name and box, the size of its icon (an <svg>, or the <img>
# of an app that brings its own picture), and what would be wrong with
# it: a tile outside the grid's box (or, of a grid that scrolls down,
# outside its two sides), an icon that reaches out of its tile at a
# side or is not above the name, a clipped name with no ellipsis or
# accessible label.  A row that the grid
# scrolled to ("scrolledTo") may end a fraction of a pixel under the
# box: the grid scrolls by whole pixels, and its rows overflow it by
# no whole number of them (0.1px is left with the fonts of macOS,
# 0.6px with those of Windows).
_APP_TILES_JS = """
() => {
  const grid = document.getElementById('meta-launcher').getBoundingClientRect();
  return [...document.querySelectorAll('#meta-launcher .launcher-tile')].map((tile) => {
    const box = tile.getBoundingClientRect();
    const picture = tile.querySelector('svg, img');
    const icon = picture.getBoundingClientRect();
    const name = tile.querySelector('.launcher-tile-name');
    return {
      id: tile.id, name: name.textContent, left: box.left, top: box.top, width: box.width,
      icon: [icon.width, icon.height], photo: picture.matches('img'),
      inGrid: box.left >= grid.left - 0.5 && box.right <= grid.right + 0.5
        && box.top >= grid.top - 0.5 && box.bottom <= grid.bottom + 0.5,
      scrolledTo: box.top >= grid.top - 0.5 && box.bottom < grid.bottom + 1,
      betweenSides: box.left >= grid.left - 0.5 && box.right <= grid.right + 0.5,
      iconInTile: icon.left >= box.left - 0.05 && icon.right <= box.right + 0.05,
      iconOverName: icon.bottom <= name.getBoundingClientRect().top + 0.5,
      nameFits: name.scrollWidth <= name.clientWidth || (
        getComputedStyle(name).textOverflow === 'ellipsis'
        && tile.getAttribute('aria-label').includes(name.textContent)),
    };
  });
}
"""

# The boxes, top to bottom, of what stands above the list of the Chats
# panel: the rows New, Projects and Settings, and the search box.
_CHATS_ROWS_JS = """
() => ['#new-chat-row', '#projects-row', '#settings-row',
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


def _seed_finished_chat(request, harness, chat_id: str) -> None:
    """Store a finished task as the chat *chat_id*, for the Chats panel
    to list.  The other tests share the server: the task goes with the
    test (*request*'s finalizer), also when opening the page fails."""
    task_id, _ = persistence._add_task(
        "Left task", chat_id, {"work_dir": str(harness.work_dir)},
    )
    request.addfinalizer(partial(persistence._delete_task, task_id))
    persistence._queue_chat_event(
        {"type": "result", "text": "success: true", "summary": "<p>left result</p>",
         "success": True},
        task_id=task_id,
    )
    persistence._flush_chat_events()
    persistence._save_task_result("left result", task_id=task_id)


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


def _icon_size(tile: dict) -> float:
    """At 13px per rem, a picture is 2.25rem, a drawn icon 2.9rem.

    Pictures can fill a narrow cell; drawn icons keep 14% either side.
    """
    if tile["photo"]:
        return min(29.25, tile["width"])
    return min(37.7, tile["width"] * 0.72)


def test_apps_grid_and_chats_rows_open_a_chat_and_the_settings(browser, harness, request):
    """The apps are tiles of the Apps section, laid out as a grid inside
    the side panel, none of them in the strip that ends it.  A chat
    is started and the Settings sheet opened from the Chats panel,
    which begins with the rows New, Projects and Settings, over its
    search box, and has no button that would have it fill the window.
    On a tablet, where both panels are drawers, Settings leaves the
    Chats drawer for the sheet, and the grid is in the side panel's
    drawer."""
    _seed_finished_chat(request, harness, "left-for-new")
    context, page, _ = _open_page(browser, harness)
    try:
        # No click is needed to reach the grid: the Apps have no
        # chevron to fold them by and are never folded.  Recommendations
        # start open under them.
        assert page.locator(_toggle_sel("meta-launcher-section")).count() == 0
        assert page.locator("#meta-launcher-section.collapsed").count() == 0
        assert page.locator(_toggle_sel("meta-recommendations")).get_attribute(
            "aria-expanded",
        ) == "true"
        assert page.locator("#meta-launcher").is_visible()
        # The apps are its tiles, the free ones by name and then, by
        # name, the others (in a release those ten stand for the
        # features of the enterprise version), none of them a line of
        # the composer's "..." menu or a button of the panel's strip.
        tiles = page.evaluate(_APP_TILES_JS)
        assert [[t["id"], t["name"]] for t in tiles] == [
            ["browser-btn", "Browser"], ["connectors-app-btn", "Connectors"],
            ["explorer-app-btn", "Explorer"], ["extensions-app-btn", "Extensions"],
            ["machines-app-btn", "Machines"], ["plugins-app-btn", "Plugins"],
            ["schedule-app-btn", "Schedule"], ["skills-app-btn", "Skills"],
            ["source-control-app-btn", "Source Control"], ["spend-app-btn", "Spend"],
            ["terminal-btn", "Terminal"],
            ["simpleapp-btn", "Baby TV"], ["calendar-btn", "Calendar"], ["chat-btn", "Chat"],
            ["connect-btn", "Connect"], ["documents-btn", "Documents"], ["drive-btn", "Drive"],
            ["meetings-btn", "Meetings"], ["presentations-btn", "Presentations"],
            ["sdlc-btn", "SDLC"], ["spreadsheets-btn", "Spreadsheets"],
        ]
        assert page.locator("#more-menu, #meta-footer").locator(
            ".launcher-tile, #terminal-btn, #browser-btn, #documents-btn, #presentations-btn, "
            "#spreadsheets-btn, #meetings-btn, #drive-btn, #calendar-btn, #chat-btn, "
            "#connect-btn, #sdlc-btn, #simpleapp-btn",
        ).count() == 0
        # A grid: the tiles stand side by side, a 4px gap between two,
        # all as wide as the first; each between the grid's sides, with
        # its 2.9rem square icon above its name. Long names have an
        # ellipsis and an accessible label that keeps the full name.
        first = tiles[0]
        first_row = [t for t in tiles if t["top"] == first["top"]]
        assert len(first_row) == 4, tiles
        for column, tile in enumerate(first_row):
            left = first["left"] + column * (first["width"] + 4)
            assert tile["left"] == pytest.approx(left, abs=0.1), tiles
        for tile in tiles:
            assert tile["width"] == pytest.approx(first["width"], abs=0.1), tile
            assert tile["icon"] == pytest.approx([_icon_size(tile)] * 2, abs=0.05), tile
            assert tile["betweenSides"] and tile["iconOverName"] and tile["nameFits"], tile
        # The first row fits and every later tile scrolls fully into view.
        assert all(tile["inGrid"] for tile in first_row), tiles
        for tile in tiles[len(first_row):]:
            page.locator(f"#{tile['id']}").scroll_into_view_if_needed()
            shown = {t["id"]: t for t in page.evaluate(_APP_TILES_JS)}
            assert shown[tile["id"]]["betweenSides"] and shown[tile["id"]]["scrolledTo"], shown
        page.locator(f"#{first['id']}").scroll_into_view_if_needed()
        # The Chats panel, which has no expand button, begins with
        # three rows over the search box: New, the panel's one button
        # in colour, 34px tall and as wide as the search box's row,
        # and 8px under it Projects and Settings, quiet rows of one
        # size, one directly under the other.
        assert page.eval_on_selector_all(
            "#sidebar .sidebar-nav-row", "els => els.map(e => [e.id, e.textContent.trim()])",
        ) == [["new-chat-row", "New"], ["projects-row", "Projects"], ["settings-row", "Settings"]]
        assert page.locator("#sidebar .kiss-expand-btn").count() == 0
        new, projects, settings, search = page.evaluate(_CHATS_ROWS_JS)
        assert settings["bottom"] <= search["top"]
        assert [new["left"], new["width"], new["height"]] == [search["left"], search["width"], 34]
        assert projects["top"] == pytest.approx(new["bottom"] + 8, abs=0.1)
        assert settings["top"] == pytest.approx(projects["bottom"], abs=0.1)
        for side in ("left", "width", "height"):
            assert settings[side] == pytest.approx(projects[side], abs=0.1), side
        # The keyboard reaches them in that order, and nothing else,
        # on its way from outside the panel, whose first stop New is,
        # to the search box.  The composer takes the keyboard back for
        # ~300ms after a chat came on screen (focusInputWithRetry),
        # here the chat the page opened with: that is waited out
        # before the keyboard is followed.
        page.wait_for_timeout(500)
        page.focus("#new-chat-row")
        page.keyboard.press("Shift+Tab")
        assert page.locator("#sidebar :focus").count() == 0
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
    # A tablet is neither the desktop nor a phone: both panels are
    # drawers.  Settings closes the Chats drawer, which would cover the
    # sheet, and with the row out of reach the sheet hands the keyboard
    # to the drawer's button when it closes.
    context, page, _ = _open_page_mobile(browser, harness, width=800, height=900)
    try:
        assert not page.evaluate("document.body.matches('.remote-desktop, .remote-mobile')")
        # Notifications can cover the drawer's top buttons.
        _dismiss_toasts(page)
        page.click("#menu-btn")
        page.wait_for_selector("#sidebar.open")
        page.click("#settings-row")
        page.wait_for_selector("#settings-panel.open")
        assert page.locator("#sidebar.open").count() == 0
        page.click("#settings-panel-close")
        page.wait_for_selector("#settings-panel:not(.open)", state="attached")
        assert page.evaluate("document.activeElement.id") == "menu-btn"
        # Fold the Recommendations' card to give the grid the rest of
        # the drawer. All 21 tiles fit in two rows across this tablet.
        page.click("#meta-drawer-btn")
        page.wait_for_selector("#meta-panel.open")
        _suggest_a_task(page)
        _fold_section(page, "meta-recommendations")
        tiles = page.evaluate(_APP_TILES_JS)
        assert len({t["top"] for t in tiles}) == 2, tiles
        assert [t["top"] for t in tiles[:3]] == [tiles[0]["top"]] * 3, tiles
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
                assert tile["icon"][0] == pytest.approx(_icon_size(tile), abs=0.05), (widths, tile)
        page.mouse.up()
        assert widths == sorted(widths, reverse=True) and widths[0] > 100, widths
        assert widths[-1] == int(handle.get_attribute("aria-valuemin")) < 29, widths
    finally:
        context.close()


# Compare the search rows while each app is on screen: the row's
# sides, its height and how far under it the status line starts.
_APP_SEARCH_ROW_JS = """tab => {
  const row = document.getElementById(`meta-${tab}-search`).getBoundingClientRect();
  const line = document.getElementById(`meta-${tab}-status`).getBoundingClientRect();
  return [row.left, row.right, row.height, line.top - row.bottom];
}"""

# The Connectors app's search box, grid and status, and the box of
# every connector in grid order (a hidden tile has an empty box).
_CONNECTORS_JS = """() => {
  const box = el => {
    const r = el.getBoundingClientRect();
    return {left: r.left, top: r.top, right: r.right, bottom: r.bottom};
  };
  return {
    search: box(document.getElementById('meta-apps-query')),
    grid: box(document.getElementById('meta-apps-list')),
    status: document.getElementById('meta-apps-status').textContent,
    tiles: Array.from(
      document.querySelectorAll('#meta-apps-list .app-tile'),
      tile => ({app: tile.dataset.app, ...box(tile)})),
  };
}"""


def _tiles_on_show(shown: dict) -> list[tuple[str, float, float]]:
    """The app of every tile of *shown* (see ``_CONNECTORS_JS``) that has
    a box, and where its top left corner is relative to the grid.
    """
    grid = shown["grid"]
    return [
        (tile["app"], round(tile["left"] - grid["left"], 1), round(tile["top"] - grid["top"], 1))
        for tile in shown["tiles"]
        if tile["right"] > tile["left"] and tile["bottom"] > tile["top"]
    ]


def test_connectors_search_narrows_the_grid_to_the_tiles_it_names(browser, harness):
    """The Connectors app has a search box over its grid, set like
    the Skills app's, on both desktop and phone. A connector's name
    typed there leaves its tile alone in the grid, in the first cell,
    the only tile the Tab key stops at; a text no connector has says
    so on the status line; Escape, or the box's × on a phone, brings
    every tile back and closes nothing: Settings, open beside the
    app, closes with the next Escape."""
    for width, opener in ((1280, _open_page), (390, _open_page_mobile)):
        context, page, _ = opener(browser, harness, width=width)
        try:
            _dismiss_toasts(page)
            _open_app(page, "skills")
            page.wait_for_selector("#meta-skills-query")
            skills_row = page.evaluate(_APP_SEARCH_ROW_JS, "skills")
            _open_app(page, "connectors")
            page.wait_for_selector("#meta-apps-list .app-tile", timeout=60000)
            everything = page.evaluate(_CONNECTORS_JS)
            search, grid = everything["search"], everything["grid"]
            tiles = _tiles_on_show(everything)
            assert len(tiles) == len(everything["tiles"]) > 3, everything
            # The box is inside the window, over the grid, set as a
            # Skills app's, and goes with its window.
            assert search["right"] - search["left"] > 100, search
            assert 0 <= search["left"] and search["right"] <= width, search
            assert search["top"] < search["bottom"] <= grid["top"], everything
            assert page.evaluate(_APP_SEARCH_ROW_JS, "apps") == pytest.approx(skills_row, abs=0.05)
            _open_app(page, "schedule")
            assert page.locator("#meta-apps-query").is_hidden()
            _open_app(page, "connectors")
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
            # Cleared, the box brings every tile back to its place. On
            # a phone the app is in the drawer, which stays open.
            if width == 390:
                page.click("#meta-apps-query-clear")
                assert page.locator("#meta-panel.open").count() == 1
                assert page.locator("#connectors-app").is_visible()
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
        # Desktop split layout: content tabs sit on the content pane's
        # row. The file's is the only one: the Explorer has none.
        titles = page.eval_on_selector_all(
            "#content-tab-list .chat-tab", "els => els.map(e => e.textContent)",
        )
        assert len(titles) == 1 and "feature.txt" in titles[0], titles
        opened = _sent(frames, "openFile")
        assert len(opened) == 1
        assert opened[0]["path"] == str(harness.work_dir.resolve() / "feature.txt")
        assert opened[0]["workDir"] == str(harness.work_dir)
        # The file's own text is on screen in the content view (Monaco
        # or its <pre> fallback) — a sentinel that appears nowhere else
        # on the page.
        page.locator(".content-tab-view:visible").get_by_text(
            "feature-file-sentinel-7c1e",
        ).first.wait_for(timeout=15000)
        # The Explorer stays open in the side panel, beside the file:
        # it still shows the same workspace, and opening the file never
        # closed the docked sidebar.
        assert page.locator("#meta-app-host > #explorer-app").is_visible()
        assert page.locator("#meta-app-back").is_visible()
        assert page.locator("#explorer-tree").is_visible()
        assert page.locator(".explorer-row[aria-level='1']").inner_text().strip() == "repo"
        assert page.locator("#sidebar").evaluate("el => el.classList.contains('open')")
        # No chat tab was closed or created on the daemon by the open.
        assert not _sent(frames, "closeTab")
        assert not _sent(frames, "newChat")
    finally:
        context.close()


def _luminance(pixel: bytes) -> float:
    """The WCAG relative luminance of a pixel (its red, green and blue)."""
    red, green, blue = (
        c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
        for c in (value / 255 for value in pixel)
    )
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def _ink_contrast(png: bytes) -> float:
    """The WCAG contrast of the two colours of a picture that stand
    farthest apart from its most common one: an ink and what is behind
    it (the pixels of an edge are mixtures of the two, and nearer)."""
    raw = Image.open(io.BytesIO(png)).convert("RGB").tobytes()
    pixels = Counter(raw[i : i + 3] for i in range(0, len(raw), 3))
    common = _luminance(pixels.most_common(1)[0][0])
    return max(
        (max(light, common) + 0.05) / (min(light, common) + 0.05)
        for light in map(_luminance, pixels)
    )


def test_source_control_shows_changes_and_commit_graph(browser, harness, request):
    # A listed chat brings the Chats list's day label, whose font is
    # the label's of the sidebar.
    _seed_finished_chat(request, harness, "day-label")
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
        # The ink of a lane is told from the light page as from the
        # dark one: each commit's dot stands 3:1 off what is behind it.
        assert page.evaluate("document.body.classList.contains('light-theme')")
        dots = page.locator("#scm-graph .scm-graph-cell circle")
        inks = [_ink_contrast(dots.nth(i).screenshot()) for i in range(dots.count())]
        assert len(inks) == 6 and min(inks) >= 3, inks
        # Both requests carried the same token and the workspace.
        st = _sent(frames, "gitStatus")
        lg = _sent(frames, "gitLog")
        assert st and lg
        assert st[-1]["token"] == lg[-1]["token"]
        assert st[-1]["workDir"] == str(harness.work_dir)
        assert lg[-1]["limit"] == 50
        # Both apps use the sidebar's row style. The first lane of the
        # commit graph lines up with the icon in the app's header.
        _assert_view_set_like_the_panel(
            page,
            [
                "scm-branch", "scm-group-hdr", "scm-path", "scm-dir", "scm-status",
                "scm-commit-subject", "scm-ref", "scm-commit-meta",
            ],
            ["#scm-changes .scm-row", "#scm-graph .scm-commit"],
        )
        title, cell = "#source-control-app .kapp-bar-icon", "#scm-graph .scm-graph-cell"
        insets = panel_insets(page, "source-control-app", [title, cell])
        assert insets[cell][0] == pytest.approx(insets[title][0], abs=0.5), insets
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
        # Return from the diff to the same expanded commit and collapse it.
        _show_view(page, "scm")
        assert second.get_attribute("aria-expanded") == "true"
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


def test_a_stored_apps_fold_is_ignored_and_an_open_app_does_not_survive_a_reload(browser, harness):
    """The Apps had a header to fold them by once, and a browser may
    still hold the fold an older page stored: the Apps of this page
    have nothing to open them with, so the flag folds nothing.  The
    fold of Recommendations, made in their card, lasts over a reload
    (the next card comes folded); an app open in the place of the grid
    does not."""
    context, page, _ = _open_page(browser, harness)
    try:
        assert page.locator("#meta-launcher").is_visible()
        _show_view(page, "scm")
        page.wait_for_selector("#scm-graph .scm-commit", timeout=15000)
        page.evaluate(
            "localStorage.setItem('kiss-meta-section-collapsed:meta-launcher-section', '1')",
        )
        _suggest_a_task(page)
        _fold_section(page, "meta-recommendations")
        reload_retrying_network_change(page)
        _wait_for_tab_snapshot(page)
        assert page.locator("#meta-launcher-section.collapsed").count() == 0
        assert page.locator("#meta-launcher").is_visible()
        assert page.locator("#meta-recommendations.collapsed").count() == 1
        _suggest_a_task(page)
        assert page.locator("#meta-recommendations .recommendation-kind").is_hidden()
        assert page.locator("#meta-app-host > #source-control-app").is_hidden()
        assert page.locator("#meta-app-back").is_hidden()
        # A tile, not a saved choice, starts each workspace view.
        _show_view(page, "scm")
        page.wait_for_selector("#scm-graph .scm-commit", timeout=15000)
        _show_view(page, "explorer")
        page.wait_for_selector(".explorer-row.is-file", timeout=15000)
        _show_section(page, "meta-recommendations")
        # The daemon suggests the task no more: the page that loads now
        # has the line that says so where the card was, once the daemon
        # has answered (the tab snapshot comes before that answer).
        _suggest_nothing(page)
        reload_retrying_network_change(page)
        _wait_for_tab_snapshot(page)
        assert page.locator("#meta-launcher").is_visible()
        page.wait_for_selector("#meta-recommendations-empty", state="visible")
        assert page.locator("#meta-app-host > .kapp:visible").count() == 0
        assert page.locator("#meta-app-host > #explorer-app").count() == 1
        assert page.locator("#content-tab-list .content-tab").count() == 0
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


def test_orphaned_content_tab_keeps_browsing_its_folder(browser, harness, request):
    """A file opened from a chat keeps the Explorer on that chat's
    folder even after the chat was left for a new one and retired."""
    # A chat tab has no close control: a chat goes when it is left idle
    # for another one.  "+" leaves only a chat that has a task (a new
    # chat is kept as the new chat), so the file is opened from a
    # finished chat picked in the Chats panel.
    _seed_finished_chat(request, harness, "left-chat")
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
        # The owning chat and the orphan-to-be file: the Explorer,
        # open in the side panel, has no tab.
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
        _show_view(page, "explorer")
        assert page.locator(".explorer-row[aria-level='1']").inner_text().strip() == "repo"
        assert _explorer_row(page, "README.md").is_visible()
    finally:
        context.close()


def test_views_out_of_sight_catch_up_when_shown(browser, harness):
    """A closed app, or one open in a side panel that is collapsed,
    catches up on task news when it next appears."""
    context, page, frames = _open_page(browser, harness)
    extra = harness.work_dir / "arrived-later.txt"
    try:
        # Load both apps, then go back to the grid.
        _show_view(page, "explorer")
        page.wait_for_selector(".explorer-row.is-file", timeout=15000)
        _show_view(page, "scm")
        page.wait_for_selector("#scm-changes .scm-row", timeout=15000)
        _show_view(page, "launcher")
        assert page.locator("#meta-app-host").is_hidden()
        n_list = len(_sent(frames, "listDir"))
        # A reload of Source Control asks for the status and the log.  The
        # status alone is also what the tile's badge asks for every five
        # seconds while the grid shows the tile (``pollScmBadge``), and a
        # page that took four seconds to get here has that tick in the wait
        # below (Windows full run of 2026-11-30): the reload is told by its
        # log.
        n_log = len(_sent(frames, "gitLog"))
        extra.write_text("late\n")
        # The daemon broadcasts while both apps are closed. Neither
        # requests a directory listing or commit graph yet.
        harness.server._printer.broadcast({"type": "tasks_updated"})
        page.wait_for_timeout(700)
        assert len(_sent(frames, "listDir")) == n_list
        assert len(_sent(frames, "gitLog")) == n_log
        # Opening Source Control catches up without loading Explorer.
        _show_view(page, "scm")
        page.wait_for_function(
            "document.getElementById('scm-changes-count').textContent === '5'",
            timeout=15000,
        )
        assert len(_sent(frames, "listDir")) == n_list
        _show_view(page, "explorer")
        page.wait_for_selector(
            _explorer_row_sel("/arrived-later.txt"), timeout=15000,
        )
        # Collapse the side panel with the Explorer open in it and
        # Source Control closed. Each catches up only when it shows
        # again, as it did behind the grid.
        page.click("#meta-collapse-btn")
        page.wait_for_selector("#meta-panel", state="hidden")
        n_list, n_log = len(_sent(frames, "listDir")), len(_sent(frames, "gitLog"))
        extra.unlink()
        harness.server._printer.broadcast({"type": "tasks_updated"})
        page.wait_for_timeout(700)
        assert len(_sent(frames, "listDir")) == n_list
        assert len(_sent(frames, "gitLog")) == n_log
        page.click("#meta-apps-btn")
        page.wait_for_selector("#explorer-tree", state="visible")
        page.wait_for_function(
            "sel => !document.querySelector(sel)",
            arg=_explorer_row_sel("/arrived-later.txt"), timeout=15000,
        )
        assert len(_sent(frames, "gitLog")) == n_log
        _show_view(page, "scm")
        page.wait_for_function(
            "document.getElementById('scm-changes-count').textContent === '4'",
            timeout=15000,
        )
    finally:
        if extra.exists():
            extra.unlink()
        context.close()


def test_phone_drawer_stays_open_on_app_launch_and_leaves_the_tools_reachable(browser, harness):
    """Opening a workspace app keeps the drawer open and shows the app
    in it, the app's refresh button in reach. A file opened in Explorer
    gets its own visible tab: the drawer closes for it, and opens again
    on the Explorer.
    """
    context, page, frames = _open_page_mobile(browser, harness)
    try:
        _dismiss_toasts(page)
        for view, request in [("explorer", "listDir"), ("scm", "gitLog")]:
            _open_app(page, _VIEW_APPS[view])
            assert page.locator("#meta-panel.open").count() == 1
            page.wait_for_selector(".explorer-row.is-file" if view == "explorer" else ".scm-commit")
            # A real click at the center must hit the button, in the
            # drawer, and request the app's data exactly once.
            before = len(_sent(frames, request))
            page.click(f"#{view}-refresh")
            page.wait_for_timeout(300)
            assert len(_sent(frames, request)) == before + 1
        _open_app(page, "explorer")
        _explorer_row(page, "README.md").click()
        page.wait_for_selector(".content-tab.active:has-text('README.md')", timeout=15000)
        assert page.locator("#meta-panel.open").count() == 0
        expect(page.locator("#explorer-tree")).not_to_be_in_viewport()
        page.click(".phone-nav-btn[data-screen='info']")
        page.wait_for_selector("#meta-panel.open")
        expect(page.locator("#meta-app-host > #explorer-app")).to_be_in_viewport()
        assert page.locator("#meta-launcher").is_hidden()
    finally:
        context.close()


def test_a_phone_draws_a_commit_a_finger_high_and_its_lanes_as_high(browser, harness):
    """On a phone a commit of Source Control is a row a finger presses,
    and its lanes are drawn as high as the row: the line of the graph
    runs from one commit's row into the next without a gap."""
    context, page, _ = _open_page_mobile(browser, harness, phone=True)
    try:
        page.click("#phone-nav .phone-nav-btn[data-screen='info']")
        _show_view(page, "scm")
        page.wait_for_selector("#scm-graph .scm-commit", timeout=15000)
        _wait_for_app_at_rest(page, "source-control")
        heights = page.eval_on_selector_all(
            "#scm-graph .scm-commit",
            "els => els.map(e => [e.getBoundingClientRect().height,"
            " e.querySelector('.scm-graph-cell').getBoundingClientRect().height])",
        )
        assert heights and all(row >= 44 and cell == row for row, cell in heights), heights
    finally:
        context.close()


# What makes Chromium a touch phone for the page (``body.remote-mobile``).
_PHONE = {
    "is_mobile": True,
    "has_touch": True,
    "user_agent": "Mozilla/5.0 (iPhone; CPU iPhone OS 26_0 like Mac OS X) AppleWebKit/605.1.15"
    " (KHTML, like Gecko) Version/26.0 Mobile/15E148 Safari/604.1",
}


def _open_page_mobile(
    browser, harness, width: int = 390, height: int = 844, phone: bool = False,
    owner: bool = False,
):
    """Open the remote page at a phone width (drawer layout), or in a
    window of another size narrower than the desktop's, a tablet's say,
    where both panels are drawers as well.  *phone* makes it a touch
    phone's page, which swipes between its screens and starts without
    its composer, behind the chat bubble.  *owner* is as for
    ``_open_page``."""
    context = browser.new_context(
        ignore_https_errors=True,
        viewport={"width": width, "height": height},
        **(_PHONE if phone else {}),
    )
    try:
        mark_version_seen(context)
        if owner:
            sign_in_as_owner(context, harness)
        context.add_init_script(_COUNT_TAB_SNAPSHOTS_JS)
        page = context.new_page()
        sent_frames = _record_frames(page)
        goto_retrying_network_change(page, harness.base_url + "/")
        shown = "#input-drawer-btn" if phone else "#task-input"
        page.wait_for_selector(shown, state="visible", timeout=30000)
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
    except BaseException:
        context.close()
        raise
    return context, page, sent_frames


def test_views_report_a_plain_folder_without_git(browser, harness, parent_workspace):  # noqa: F811
    """A workspace that is no git repository still browses in the
    Explorer; Source Control says so instead of failing silently."""
    context, page, _ = _open_page(browser, harness, owner=True)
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
        # directory is the default of every chat, stays where it was.
        assert harness.server._agent_server.work_dir == parent_workspace
        _show_view(page, "scm")
        page.wait_for_function(
            "document.querySelector('#scm-changes .sidebar-empty') && "
            "document.querySelector('#scm-changes .sidebar-empty').textContent"
            ".startsWith('Not a git repository')",
            timeout=15000,
        )
        assert page.locator("#scm-branch").inner_text() == ""
        # The graph is filled by the separate gitLog reply, which may land
        # after gitStatus (each runs its own git subprocess); until then
        # the pane reads "Loading...".
        page.wait_for_function(
            "document.querySelector('#scm-graph .sidebar-empty') && "
            "document.querySelector('#scm-graph .sidebar-empty').textContent"
            ".startsWith('Not a git repository')",
            timeout=15000,
        )
        # With no count to show, the Source Control tile has no badge.
        # The tile is on show with the grid, once its app is closed.
        _show_view(page, "launcher")
        tile = page.locator("#source-control-app-btn")
        badge = tile.locator(".kapp-badge")
        assert tile.is_visible()
        assert badge.text_content() == "" and badge.is_hidden()
        label = tile.locator(".launcher-tile-name")
        room = label.bounding_box()
        assert room is not None
        # Back to the repository: both views follow the chat's folder.
        _show_view(page, "scm")
        _set_work_dir(page, str(harness.work_dir))
        page.wait_for_selector("#scm-graph .scm-commit", timeout=15000)
        assert page.locator("#scm-branch").inner_text() == "main"
        # The count overlays the icon without moving or wrapping the label.
        _show_view(page, "launcher")
        badge.wait_for(state="visible")
        assert badge.inner_text() == "4"
        assert label.bounding_box() == room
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


# Measure the folder picker within Explorer, between its toolbar and
# tree. Check its placement and whether it is a modal dialog.
_EXPLORER_PICKER_JS = """
() => {
  const box = (selector) => {
    const el = document.querySelector(selector);
    if (!el) return null;
    const r = el.getBoundingClientRect();
    return {top: r.top, bottom: r.bottom, left: r.left, right: r.right, height: r.height};
  };
  const picker = document.getElementById('folder-picker');
  return {
    picker: box('#folder-picker'), bar: box('#explorer-app .kapp-bar'),
    tree: box('#explorer-tree'), panel: box('#explorer-app'),
    scroll: picker && picker.scrollHeight - picker.clientHeight,
    position: picker && getComputedStyle(picker).position,
    role: picker && picker.getAttribute('role'),
    modal: document.querySelectorAll('[aria-modal]').length,
  };
}
"""


def _wait_for_app_at_rest(page, app: str) -> None:
    """Measure boxes after the app's entrance slide, not mid-transform.

    Its CSS animation keeps the final frame, so it stays in getAnimations().
    """
    page.wait_for_function(
        "id => document.getElementById(id).getAnimations().every(a => a.playState === 'finished')",
        arg=f"{app}-app",
    )


def _turn_phone(page, width: int, height: int) -> None:
    """Give the phone its new orientation and let the app finish laying out."""
    page.set_viewport_size({"width": width, "height": height})
    _wait_for_app_at_rest(page, "explorer")
    page.evaluate("() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)))")


def test_folder_picker_taller_than_the_screen_scrolls_to_its_buttons(browser, harness):
    """With a recent folder listed and its "New Folder" row open, the
    folder picker's rows are taller than a phone held sideways
    (568x320).  The picker is no dialog over the page: it opens in the
    flow of the Explorer app, whose tree gives it up to half of the
    screen. Its path box and buttons all scroll into reach. Cancel
    restores the tree's full height even after rotating the phone.
    On a screen that short the open app has the panel to itself: the
    Recommendations are away until the phone is upright again."""
    # A folder of its own: one the Explorer shows is not listed as recent.
    recent = os.path.join(harness.tmpdir, "recent")
    os.makedirs(recent, exist_ok=True)
    record_recent_work_dir(recent)
    context, page, _ = _open_page_mobile(browser, harness)
    try:
        _dismiss_toasts(page)
        _open_app(page, "explorer")
        page.wait_for_selector(".explorer-row.is-root", timeout=15000)
        _turn_phone(page, 568, 320)
        before = page.evaluate(_EXPLORER_PICKER_JS)
        assert before["tree"]["height"] > 40, "the tree has the room the headers leave"
        expect(page.locator("#meta-recommendations")).to_be_hidden()
        _open_add_folder_picker(page)
        page.wait_for_selector(
            "#folder-picker .folder-picker-recent:not([hidden]) .workdir-item", timeout=15000,
        )
        page.click("#folder-picker .folder-picker-new-btn")
        # The phone is turned upright and back: the panel is laid out
        # twice with the picker in it.
        _turn_phone(page, 390, 844)
        expect(page.locator("#meta-recommendations")).to_be_visible()
        _turn_phone(page, 568, 320)
        shown = page.evaluate(_EXPLORER_PICKER_JS)
        assert (shown["role"], shown["position"], shown["modal"]) == ("region", "static", 0)
        # In the app the picker and tree share the same space. Even on
        # this short screen the picker scrolls a full touch target into
        # reach, the tree is still visible, and nothing moves off screen.
        assert shown["bar"]["bottom"] <= shown["picker"]["top"] + 1
        assert shown["picker"]["bottom"] <= shown["tree"]["top"] + 1
        assert shown["picker"]["left"] >= shown["panel"]["left"]
        assert shown["picker"]["right"] <= shown["panel"]["right"] + 1
        assert 44 <= shown["picker"]["height"] <= 320 / 2 and shown["scroll"] > 0
        assert shown["tree"]["height"] > 0
        assert shown["picker"]["height"] + shown["tree"]["height"] == pytest.approx(
            before["tree"]["height"], abs=1,
        )
        assert shown["tree"]["bottom"] == pytest.approx(before["tree"]["bottom"], abs=1)
        assert page.evaluate(_UNREACHABLE_JS, [
            "#folder-picker .folder-picker-" + name
            for name in ("input", "new-create", "new-btn", "cancel", "select")
        ]) == []
        page.click("#folder-picker .folder-picker-cancel")
        page.wait_for_selector("#folder-picker", state="hidden", timeout=15000)
        after = page.evaluate(_EXPLORER_PICKER_JS)
        assert abs(after["tree"]["height"] - before["tree"]["height"]) <= 1
        assert abs(after["panel"]["height"] - before["panel"]["height"]) <= 1
        # The keyboard is back on the row whose menu opened the picker.
        assert page.evaluate(
            "document.activeElement.matches('#explorer-tree > .explorer-row.is-root')",
        )
    finally:
        context.close()
