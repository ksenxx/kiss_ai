# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (module fixtures imported from
#   kiss.tests.server.test_scm_worktrees_and_actions are intentionally
#   shadowed by test parameters of the same name)
"""Browser tests for the remote sidebar's VS Code-style context menus.

Right-clicking an Explorer row shows VS Code's Explorer menu (New
File..., New Folder..., Open to the Side, Select for Compare, Find in
Folder..., Cut / Copy / Paste, Copy Path / Copy Relative Path,
Rename..., Delete) and the entries act on the real file system through
``fsAction``; right-clicking a commit of the Source Control graph shows
VS Code's history-item menu (Open Changes, Checkout (Detached), Create
Branch..., Create Tag..., Cherry Pick, Compare with..., Copy Commit
Hash / Copy Commit Message) driving ``gitShow`` / ``gitAction``.  The
Source Control view lists every worktree's changes, a folder picker
changes the workspace, a clicked PDF opens in a viewer tab.

Every test drives a REAL headless Chromium against a REAL
:class:`RemoteAccessServer` whose work dir is a REAL git repository
with a REAL linked worktree — no mocks.
"""

from __future__ import annotations

import datetime
import json
import os
import re
import shutil
import time
from collections import Counter
from fnmatch import fnmatchcase
from functools import partial

import pytest
from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from kiss.agents.sorcar import persistence
from kiss.core import singularity
from kiss.core.user_config import recent_work_dirs
from kiss.server.explorer import birth_time
from kiss.tests.conftest import (
    TRANSIENT_REPLACE_READ_ERRORS,
    goto_retrying_network_change,
    reload_retrying_network_change,
    wait_for,
)
from kiss.tests.server.test_explorer_scm_commands import (
    parent_workspace,  # noqa: F401  (fixture used by param name)
    sign_in_as_owner,
)
from kiss.tests.server.test_scm_worktrees_and_actions import (
    harness,  # noqa: F401  (module fixture used by param name)
    worktree,  # noqa: F401
)
from kiss.tests.webapp.test_content_context_menu_paste_sweep1026 import _clipboard_after
from kiss.tests.webapp.test_content_tab_file_links import _inject_file_link
from kiss.tests.webapp.test_history_chat_move import _LIST_AT_REST_JS
from kiss.tests.webapp.test_iphone_display_corners import _COMPOSER_AT_REST_JS
from kiss.tests.webapp.test_remote_tricks_sheet_chat_pane import _ROW_AT_REST_JS
from kiss.tests.webapp.test_workspace_sections import (
    _COUNT_TAB_SNAPSHOTS_JS,
    _explorer_row,
    _explorer_row_sel,
    _open_add_folder_picker,
    _open_workdir_picker,
    _record_frames,
    _sent,
    _set_work_dir,
    _show_view,
    _wait_for_tab_snapshot,
    browser,  # noqa: F401  (module fixture used by param name)
)

# What the menu of a text file's row has after "Open to the Side" on a page
# that has KISS Office, whose apps open a text when that is asked for: the
# page of the whole product.  A release has no office, and no such item.
_OFFICE_ITEM = ["Open in KISS Office"] if singularity.installed() else []


def _css(value: str) -> str:
    """Escape *value* for a quoted CSS attribute selector (Windows paths
    carry backslashes, which CSS would read as escapes)."""
    return value.replace("\\", "\\\\")


def _row_at(path: str, cls: str = "") -> str:
    """Selector for the Explorer row whose path is exactly *path*."""
    return f".explorer-row{cls}[data-explorer-path='{_css(path)}']"


def _click_root_remove(page, root: str) -> None:
    """Hover the Explorer row of the added folder *root* and click its
    one button, "Remove Folder from Explorer".

    The button is shown by the row's ``:hover`` rule.  A tree
    re-render after the hover (a late explorer refresh from the daemon)
    replaces the row and the mouse, not having moved, leaves the new
    row un-hovered -- also between a successful visibility check and
    the click -- so hover and click are retried together until the
    click lands on the button of the current row.
    """
    row = page.locator(_row_at(root, ".is-root"))
    button = page.locator(f"{_row_at(root, '.is-root')} .explorer-root-remove")
    for _ in range(50):
        row.hover()
        try:
            button.click(timeout=500)
            return
        except PlaywrightTimeoutError:
            page.wait_for_timeout(100)
    button.click()


def _load_page(page, harness) -> None:
    """Load the webapp into *page* and wait until its composer is shown
    and it has taken in the daemon's first tab snapshot.

    A page boots with a placeholder chat of its own.  The snapshot that
    answers its ``ready`` replaces the placeholder with the registry's
    chat when an earlier test of the module left one there (a folder
    pick registers its tab), and that repaints the transcript: a file
    link a test put into ``#output`` before the snapshot is wiped with
    the placeholder, and the click on it then waits for nothing.
    """
    page.add_init_script(_COUNT_TAB_SNAPSHOTS_JS)
    goto_retrying_network_change(page, harness.base_url + "/")
    page.wait_for_selector("#task-input", state="visible", timeout=30000)
    _wait_for_tab_snapshot(page)


def _open_page(
    browser,
    harness,
    width: int = 1400,
    received_frames: list[dict] | None = None,
    fixed_time: float | None = None,
    owner: bool = False,
):
    """Open the remote page with clipboard access and record the WS
    frames the client sends (and, into *received_frames* when given,
    the daemon's).  A window *width* of 900px or more is in desktop
    mode; a narrower one has the phone's layout (``_show_task_info``).
    With *fixed_time* (epoch seconds) the page's clock starts there.
    An *owner*'s page may leave the daemon's folder."""
    context = browser.new_context(
        ignore_https_errors=True,
        viewport={"width": width, "height": 900},
        permissions=["clipboard-read", "clipboard-write"],
    )
    try:
        if fixed_time is not None:
            context.clock.set_system_time(fixed_time)
        if owner:
            sign_in_as_owner(context, harness)
        page = context.new_page()
        sent_frames = _record_frames(page, received_frames)
        _load_page(page, harness)
        page.wait_for_selector(
            "body.remote-desktop", state="attached" if width >= 900 else "detached",
        )
        page.wait_for_function(
            "document.getElementById('meta-workdir').textContent.length > 1",
            timeout=30000,
        )
    except BaseException:
        # The caller never gets the context to close: a live page left
        # in the module's browser keeps polling the shared daemon.
        context.close()
        raise
    return context, page, sent_frames


def _show_task_info(page) -> None:
    """Bring the task-info panel on show where it is a drawer (the
    phone's layout) and wait until it has slid in; a desktop window
    shows the panel already."""
    if page.locator("body.remote-desktop").count():
        return
    page.click("#meta-drawer-btn")
    page.wait_for_function(
        "() => document.getElementById('meta-panel').getBoundingClientRect().right"
        " < innerWidth + 1",
        timeout=10000,
    )


_BOX_JS = """selector => {
  const r = document.querySelector(selector).getBoundingClientRect();
  return {left: r.left, top: r.top, right: r.right, bottom: r.bottom, height: r.height};
}"""


def _box(page, selector: str) -> dict[str, float]:
    """The box of the element at *selector* in window pixels, as
    ``getBoundingClientRect`` measures it."""
    box: dict[str, float] = page.evaluate(_BOX_JS, selector)
    return box


def _inside(inner: dict[str, float], outer: dict[str, float]) -> bool:
    """Whether the box *inner* lies inside the box *outer* (half a pixel
    of rounding allowed)."""
    return (
        outer["left"] - 0.5 <= inner["left"]
        and inner["right"] <= outer["right"] + 0.5
        and outer["top"] - 0.5 <= inner["top"]
        and inner["bottom"] <= outer["bottom"] + 0.5
    )


def _menu_labels(page) -> list[str]:
    page.wait_for_selector("#sidebar-context-menu:not([hidden])", timeout=10000)
    labels = page.eval_on_selector_all(
        "#sidebar-context-menu .tree-ctx-item .tree-ctx-label",
        "els => els.map(e => e.textContent)",
    )
    return [str(label) for label in labels]


def _menu_item(page, label: str):
    return page.locator(
        "#sidebar-context-menu .tree-ctx-item", has_text=label,
    ).first


def _pick_menu_item(page, target, label: str) -> None:
    """Right-click the element *target* and pick its menu's item *label*."""
    target.click(button="right")
    _menu_item(page, label).click()


def _copied(page, target, label: str) -> str:
    """Pick the copy item *label* of *target*'s menu and return the text
    it put on the clipboard (once it replaced a sentinel there; a copy
    is written after the click returns), line breaks as ``\\n``."""
    return _clipboard_after(page, partial(_pick_menu_item, page, target, label))


def _settle(page) -> None:
    """Let focusInputWithRetry's 100 / 300 ms re-focus timers (started
    by the tab activation on load) run out, so a menu's keyboard focus
    is not stolen mid-test."""
    page.wait_for_timeout(400)


def _open_page_in_repo(browser, harness):
    """``_open_page`` where the daemon stands in the folder that holds the
    repository (``parent_workspace``): the chat, which starts in the
    daemon's folder there, is given the repository.  The frames sent
    until then are left out of the record."""
    context, page, frames = _open_page(browser, harness)
    try:
        _set_work_dir(page, str(harness.work_dir))
    except BaseException:
        context.close()
        raise
    del frames[:]
    return context, page, frames


def _open_explorer(page):
    _show_view(page, "explorer")
    page.wait_for_selector(".explorer-row.is-file", timeout=15000)
    _settle(page)


def _open_scm(page):
    _show_view(page, "scm")
    page.wait_for_selector("#scm-graph .scm-commit", timeout=15000)
    _settle(page)


def _in_row(row: str) -> str:
    """Where a question about an Explorer entry is asked: inside the
    entry's row (the selector *row*)."""
    return row + " > "


def _under_commit(sha: str) -> str:
    """Where a question about commit *sha* is asked: right after the
    commit's row of the Source Control graph, in the row's wrap."""
    return f"#scm-graph .scm-commit-wrap > .scm-commit[data-scm-sha='{sha}'] + "


def _question(page, question_id: str, place: str):
    """Wait for the question *question_id* that main.js asks in place of
    the browser's confirm() / prompt() and return its locator.  *place*
    (``_in_row``, ``_under_commit``) is where it has to be: it is asked
    there and nowhere else, and the notification area, which only
    announces, holds no toast of that id.  A native Windows path in the
    id has its backslashes escaped for the CSS string."""
    escaped = _css(question_id)
    question = page.locator(f"{place}.inline-question[data-question-id='{escaped}']")
    question.wait_for(timeout=5000)
    assert page.locator(f".inline-question[data-question-id='{escaped}']").count() == 1
    assert page.locator(f".kiss-notification[data-notification-id='{escaped}']").count() == 0
    return question


def _answer_prompt(page, question_id: str, place: str, text: str | None) -> None:
    """Type *text* into the text question *question_id* asked at *place*
    and submit it with Enter, or cancel the question with Escape when
    *text* is ``None``; return once the question is off the page."""
    question = _question(page, question_id, place)
    inp = question.locator(".inline-question-input")
    if text is None:
        inp.press("Escape")
    else:
        inp.fill(text)
        inp.press("Enter")
    question.wait_for(state="detached", timeout=5000)


def _answer_confirm(page, question_id: str, place: str, accept: bool) -> str:
    """Press the verb button (*accept*) or the cancel button of the
    question *question_id* asked at *place*, wait for the question to
    leave the page and return what it asked."""
    question = _question(page, question_id, place)
    message = str(question.locator(".inline-question-text").inner_text())
    if accept:
        question.locator(".inline-question-btn").first.click()
    else:
        question.locator("[data-inline-cancel]").click()
    question.wait_for(state="detached", timeout=5000)
    return message


def _wait_content(page, text: str) -> None:
    """Wait until an open content tab holds *text*: in a Monaco model
    (Monaco only renders the visible lines) or in a rendered view."""
    page.wait_for_function(
        """text => (window.monaco && monaco.editor.getModels()
             .some(m => m.getValue().includes(text))) ||
           Array.from(document.querySelectorAll('.content-tab-view'))
             .some(v => v.innerText.includes(text))""",
        arg=text,
        timeout=20000,
    )


def _wait_tab_count(page, n: int) -> None:
    page.wait_for_function(
        f"document.querySelectorAll('.chat-tab').length === {n}", timeout=15000,
    )


def _wait_explorer_root(page, name: str) -> None:
    """Wait until the Explorer's root row (aria-level 1) is named *name*."""
    page.wait_for_function(
        """name => {
             const row = document.querySelector('.explorer-row[aria-level="1"]');
             return !!row && row.textContent.trim() === name;
           }""",
        arg=name,
        timeout=15000,
    )


def test_explorer_file_menu_matches_vscode(browser, harness, worktree):
    context, page, frames = _open_page(browser, harness)
    try:
        _open_explorer(page)
        _explorer_row(page, "feature.txt").click(button="right")
        labels = _menu_labels(page)
        assert labels == [
            "Open to the Side",
            *_OFFICE_ITEM,
            "Select for Compare",
            "Cut",
            "Copy",
            "Paste",
            "Copy Path",
            "Copy Relative Path",
            "Add to Chat",
            "Rename...",
            "Delete",
        ]
        # Separators sit between the groups, as in VS Code.
        assert page.locator("#sidebar-context-menu .tree-ctx-sep").count() == 4
        # Paste is disabled until something was cut or copied.
        assert "disabled" in (_menu_item(page, "Paste").get_attribute("class") or "")
        keys = page.eval_on_selector_all(
            "#sidebar-context-menu .tree-ctx-key",
            "els => els.map(e => e.textContent)",
        )
        # Copy Path renders the platform-correct VS Code chord: Shift+Alt+C
        # on Windows, Ctrl+Alt+C on Linux, Alt+Cmd+C on macOS.  Headless
        # Playwright reports the real host platform, so derive it.
        platform = page.evaluate("() => navigator.platform || ''")
        is_mac = bool(re.search(r"Mac|iPhone|iPad", platform))
        is_linux = bool(re.search(r"Linux|X11", platform)) and not is_mac
        if is_mac:
            copy_path_key = "\u2325\u2318C"
            cut_key = "\u2318X"
        elif is_linux:
            copy_path_key = "Ctrl+Alt+C"
            cut_key = "Ctrl+X"
        else:
            copy_path_key = "Shift+Alt+C"
            cut_key = "Ctrl+X"
        assert "F2" in keys and cut_key in keys and copy_path_key in keys
        # The row under the pointer is highlighted while the menu is up.
        assert _explorer_row(page, "feature.txt").evaluate(
            "el => el.classList.contains('ctx-active')",
        )
        # Escape closes it and drops the highlight.
        page.keyboard.press("Escape")
        page.wait_for_selector("#sidebar-context-menu", state="hidden")
        assert not _explorer_row(page, "feature.txt").evaluate(
            "el => el.classList.contains('ctx-active')",
        )
        # Copy Path / Copy Relative Path put the paths on the clipboard.
        feature = _explorer_row(page, "feature.txt")
        assert _copied(page, feature, "Copy Path") == str(harness.work_dir / "feature.txt")
        assert _copied(page, feature, "Copy Relative Path") == "feature.txt"
    finally:
        context.close()


def test_explorer_folder_menu_and_root_guards(browser, harness, worktree):
    context, page, frames = _open_page(browser, harness)
    try:
        _open_explorer(page)
        _explorer_row(page, "dir").click(button="right")
        labels = _menu_labels(page)
        assert labels == [
            "New File...",
            "New Folder...",
            "Sort",
            "Find in Folder...",
            "Cut",
            "Copy",
            "Paste",
            "Copy Path",
            "Copy Relative Path",
            "Add to Chat",
            "Rename...",
            "Delete",
        ]
        page.keyboard.press("Escape")
        # The workspace root cannot be cut or copied and, like VS Code's
        # root folder menu, offers no Rename / Delete: it ends with the
        # two top-level folder items instead.  The chat's own folder
        # cannot be removed, and nothing here makes a folder the working
        # directory: that is chosen in the top strip's drop-down.
        page.locator(".explorer-row[aria-level='1']").click(button="right")
        root_labels = _menu_labels(page)
        assert root_labels == [
            "New File...",
            "New Folder...",
            "Sort",
            "Find in Folder...",
            "Cut",
            "Copy",
            "Paste",
            "Copy Path",
            "Copy Relative Path",
            "Add to Chat",
            "Add Folder to Explorer...",
            "Remove Folder from Explorer",
        ]
        for label in ("Cut", "Copy", "Remove Folder from Explorer"):
            assert "disabled" in (_menu_item(page, label).get_attribute("class") or ""), label
        # Keyboard: Down moves through enabled items, Enter runs one.
        page.keyboard.press("ArrowDown")
        focused = page.evaluate("document.activeElement.textContent")
        assert focused.startswith("New Folder...")
        page.keyboard.press("Escape")
        # A menu longer than the window (a phone held sideways) lies in
        # the window all the same and scrolls to its last item.
        page.set_viewport_size({"width": 1000, "height": 300})
        page.locator(".explorer-row[aria-level='1']").click(button="right")
        _menu_labels(page)
        _menu_item(page, "Remove Folder from Explorer").scroll_into_view_if_needed()
        menu = page.evaluate(
            """() => {
                 const menu = document.getElementById('sidebar-context-menu');
                 const box = menu.getBoundingClientRect();
                 const last = menu.querySelector('.tree-ctx-item:last-of-type')
                   .getBoundingClientRect();
                 return {
                   longer: menu.scrollHeight > window.innerHeight,
                   inWindow: box.top >= 0 && box.bottom <= window.innerHeight,
                   lastShown: last.top >= box.top && last.bottom <= box.bottom,
                 };
               }"""
        )
        assert menu == {"longer": True, "inWindow": True, "lastShown": True}
        page.keyboard.press("Escape")
    finally:
        context.close()


# The names of the entries the Explorer lists in the folder `sortme`,
# top to bottom (a JS expression).
_SORTME_NAMES_JS = """Array.from(document.querySelectorAll('.explorer-row'))
  .map(row => row.dataset.explorerPath.split(/[\\\\/]/))
  .filter(parts => parts[parts.length - 2] === 'sortme')
  .map(parts => parts[parts.length - 1])"""
_SORT_ITEMS = "#sidebar-context-submenu .tree-ctx-item"
_SORT_ITEMS_JS = "els => els.map(e => [e.textContent.trim(), e.getAttribute('aria-checked')])"


def _open_sort_submenu(page, folder) -> None:
    """Right-click the Explorer row *folder* and rest the mouse on Sort."""
    folder.click(button="right")
    _menu_labels(page)
    _menu_item(page, "Sort").hover()
    page.wait_for_selector("#sidebar-context-submenu:not([hidden])", timeout=10000)


def _wait_sortme(page, names: list[str]) -> None:
    """Wait until the folder `sortme` lists *names*, in that order."""
    listed = json.dumps(names, separators=(",", ":"))  # as JSON.stringify writes it
    page.wait_for_function(
        f"JSON.stringify({_SORTME_NAMES_JS}) === {json.dumps(listed)}", timeout=10000,
    )


def _created_order(folder) -> list[str]:
    """The files of *folder* in the order the file system recorded their
    creation (the inode change time where it keeps no birth time, as the
    daemon's Created sort does); two files created at one recorded
    instant fail the check, since the sort would fall back to names."""
    times = {}
    for path in folder.iterdir():
        if path.is_file():
            st = os.stat(path)
            born = birth_time(str(path), st)
            times[path.name] = st.st_ctime if born is None else born
    assert len(set(times.values())) == len(times), times
    return sorted(times, key=times.__getitem__)


def _sortme_sort(frames: list[dict]) -> str:
    """The order the page's latest listing of the folder `sortme` asked for."""
    listings = [f for f in _sent(frames, "listDir") if f["path"].endswith("sortme")]
    return str(listings[-1]["sort"])


def test_folder_sort_submenu_orders_the_folder_and_is_remembered(
    browser, harness, worktree, request,
):
    folder = harness.work_dir / "sortme"
    request.addfinalizer(partial(shutil.rmtree, folder, ignore_errors=True))
    (folder / "sub").mkdir(parents=True)
    now = time.time()
    # Created b, c, a; last modified b, a, c: each time order (and its
    # reverse) differs from the other and from the names'.  The
    # modification times are after the creation: macOS moves a file's
    # creation time back to a modification time set before it.
    for index, (name, later) in enumerate(
        (("b.txt", 1000), ("c.txt", 3000), ("a.txt", 2000)),
    ):
        if index:
            time.sleep(0.05)
        (folder / name).write_text(name)
        os.utime(folder / name, (now + later, now + later))
    assert _created_order(folder) == ["b.txt", "c.txt", "a.txt"]
    context, page, frames = _open_page(browser, harness)
    try:
        _open_explorer(page)
        row = page.locator(_explorer_row_sel("/sortme", ".is-dir"))
        row.click()
        _wait_sortme(page, ["sub", "a.txt", "b.txt", "c.txt"])
        # The submenu offers the six orders and ticks the one in use.
        _open_sort_submenu(page, row)
        assert page.eval_on_selector_all(_SORT_ITEMS, _SORT_ITEMS_JS) == [
            ["Alphabetical (Ascending)", "true"], ["Alphabetical (Descending)", "false"],
            ["Created (Ascending)", "false"], ["Created (Descending)", "false"],
            ["Modified (Ascending)", "false"], ["Modified (Descending)", "false"],
        ]
        page.keyboard.press("Escape")
        page.keyboard.press("Escape")
        # A pick asks for the folder anew in that order and lists it so,
        # folders first.
        for label, sort, files in (
            ("Alphabetical (Descending)", "name-desc", ["c.txt", "b.txt", "a.txt"]),
            ("Modified (Ascending)", "modified-asc", ["b.txt", "a.txt", "c.txt"]),
            ("Created (Ascending)", "created-asc", ["b.txt", "c.txt", "a.txt"]),
            ("Created (Descending)", "created-desc", ["a.txt", "c.txt", "b.txt"]),
            ("Modified (Descending)", "modified-desc", ["c.txt", "a.txt", "b.txt"]),
        ):
            _open_sort_submenu(page, row)
            page.locator(_SORT_ITEMS, has_text=label).click()
            _wait_sortme(page, ["sub", *files])
            assert _sortme_sort(frames) == sort
        # The pick is ticked, and a reloaded page still lists by it.
        _open_sort_submenu(page, row)
        assert page.locator(_SORT_ITEMS + "[aria-checked='true']").inner_text().strip() == (
            "Modified (Descending)"
        )
        reload_retrying_network_change(page)
        page.wait_for_selector("#task-input", state="visible", timeout=30000)
        _open_explorer(page)
        if not page.locator(_explorer_row_sel("/sortme/sub")).count():
            row.click()
        _wait_sortme(page, ["sub", "c.txt", "a.txt", "b.txt"])
    finally:
        context.close()


# Every frame from now on: the menus that are open, and the pictures of
# closed ones (copies without an id) with what they show.
_WATCH_MENU_PICTURES_JS = """
() => {
  const frames = window.__menuFrames = [];
  const look = () => {
    frames.push({
      open: [...document.querySelectorAll('.tree-ctx-menu[id]:not([hidden])')].map(el => el.id),
      pictures: [...document.querySelectorAll('.tree-ctx-menu:not([id])')].map(el => ({
        opacity: Number(getComputedStyle(el).opacity),
        rows: el.querySelectorAll('.tree-ctx-item').length,
        at: [el.offsetLeft, el.offsetTop, el.offsetWidth, el.offsetHeight],
        closed: el.inert,
      })),
    });
    requestAnimationFrame(look);
  };
  requestAnimationFrame(look);
}
"""
_MENU_SHOWN_JS = """id => {
  const el = document.getElementById(id);
  return {hidden: el.hidden, rows: el.querySelectorAll('.tree-ctx-item').length,
          at: [el.offsetLeft, el.offsetTop, el.offsetWidth, el.offsetHeight]};
}"""
_PICTURE_CAME_AND_WENT_JS = """since => {
  const frames = window.__menuFrames.slice(since);
  const first = frames.findIndex(frame => frame.pictures.length);
  return first >= 0 && frames.slice(first).some(frame => !frame.pictures.length);
}"""
# Open a menu of 90 rows and close it (Escape) in the same task: nobody
# saw it.  Open it again a quarter of the way into its entrance, scroll
# it and close it.  Returns [opacity, scrollTop] of the copies the first
# close left, of the second menu at its close and of the copies then.
_CLOSE_UNSEEN_THEN_HALF_SEEN_JS = """() => {
  const items = Array.from({length: 90}, (_, i) => ({label: 'Row ' + i}));
  const look = el => [Number(getComputedStyle(el).opacity), el.scrollTop];
  const copies = () => [...document.querySelectorAll('.tree-ctx-menu:not([id])')].map(look);
  const escape = () => document.activeElement.dispatchEvent(
    new KeyboardEvent('keydown', {key: 'Escape', bubbles: true}));
  window.TreeContextMenu.show(document, 120, 170, items);
  escape();
  const unseen = copies();
  const menu = window.TreeContextMenu.show(document, 120, 170, items);
  menu.getAnimations()[0].currentTime = 30;
  menu.scrollTop = 420;
  const seen = look(menu);
  escape();
  return {unseen, seen, copies: copies()};
}"""


# Cancel what fades the copy of the menu that was just closed, as a script or the
# browser may, and tell two frames later (the browser tells of a cancelled animation
# in the frame after) how many copies faded then and how many the page still has.
_CANCEL_PICTURE_FADE_JS = """async () => {
  const copies = () => document.querySelectorAll('.tree-ctx-menu[data-leaving]');
  const frame = () => new Promise(requestAnimationFrame);
  await frame();
  const faded = copies().length;
  for (const copy of copies()) copy.getAnimations().forEach(fade => fade.cancel());
  await frame();
  await frame();
  return {faded, left: copies().length};
}"""


def test_a_closed_menu_fades_out_where_it_stood(browser, harness, worktree):
    """Escape closes the submenu, then the menu.  Each is hidden and empty
    for the page at once, while a copy of it that takes no press fades
    out in its place: from the opacity the menu was seen at, on the rows
    it was scrolled to.  A menu nobody saw leaves no copy, and where
    motion is unwanted there is none."""
    folder = harness.work_dir / "fades"
    folder.mkdir()
    context, page, _ = _open_page(browser, harness)
    try:
        # Five times slower, so that a busy machine draws the fade too.
        cdp = context.new_cdp_session(page)
        cdp.send("Animation.enable")
        cdp.send("Animation.setPlaybackRate", {"playbackRate": 0.2})
        _open_explorer(page)
        row = page.locator(_explorer_row_sel("/fades", ".is-dir"))
        page.evaluate(_WATCH_MENU_PICTURES_JS)
        _open_sort_submenu(page, row)
        for menu in ("sidebar-context-submenu", "sidebar-context-menu"):
            # Seen whole: its copy sets out from the opacity the menu has.
            page.wait_for_function(
                "id => getComputedStyle(document.getElementById(id)).opacity === '1'", arg=menu
            )
            shown = page.evaluate(_MENU_SHOWN_JS, menu)
            since = page.evaluate("window.__menuFrames.length")
            page.keyboard.press("Escape")
            assert page.evaluate(_MENU_SHOWN_JS, menu) == {
                "hidden": True,
                "rows": 0,
                "at": [0, 0, 0, 0],
            }
            page.wait_for_function(_PICTURE_CAME_AND_WENT_JS, arg=since)
            seen = [
                frame["pictures"]
                for frame in page.evaluate("window.__menuFrames")[since:]
                if frame["pictures"]
            ]
            assert all(len(pictures) == 1 and pictures[0]["closed"] for pictures in seen), seen
            assert {(*pictures[0]["at"], pictures[0]["rows"]) for pictures in seen} == {
                (*shown["at"], shown["rows"])
            }
            fade = [pictures[0]["opacity"] for pictures in seen]
            assert (
                len(fade) >= 3 and fade == sorted(fade, reverse=True) and fade[-1] < fade[0] <= 1
            ), fade
        since = page.evaluate("window.__menuFrames.length")
        quick = page.evaluate(_CLOSE_UNSEEN_THEN_HALF_SEEN_JS)
        assert quick["unseen"] == [] and 0 < quick["seen"][0] < 1 and quick["seen"][1] == 420, quick
        assert quick["copies"] == [pytest.approx(quick["seen"], abs=0.001)], quick
        page.wait_for_function(_PICTURE_CAME_AND_WENT_JS, arg=since)
        # A copy whose fade is cancelled is gone as one whose fade ended is: none stays
        # in the page, drawn whole and closed off, for a fade that will not end.
        row.click(button="right")
        _menu_labels(page)
        page.wait_for_function(
            "() => getComputedStyle(document.getElementById('sidebar-context-menu')).opacity"
            " === '1'"
        )
        page.keyboard.press("Escape")
        assert page.evaluate(_CANCEL_PICTURE_FADE_JS) == {"faded": 1, "left": 0}
        page.emulate_media(reduced_motion="reduce")
        row.click(button="right")
        _menu_labels(page)
        since = page.evaluate("window.__menuFrames.length")
        page.keyboard.press("Escape")
        page.wait_for_function("since => window.__menuFrames.length > since + 5", arg=since)
        assert not any(frame["pictures"] for frame in page.evaluate("window.__menuFrames")[since:])
    finally:
        context.close()
        folder.rmdir()


def test_new_file_rename_and_delete_act_on_disk(browser, harness, worktree):
    context, page, frames = _open_page(browser, harness)
    try:
        _open_explorer(page)
        tabs_before = page.locator(".chat-tab").count()
        _explorer_row(page, "dir").click(button="right")
        _menu_item(page, "New File...").click()
        inp = page.locator(".explorer-row.is-editing .explorer-input")
        inp.wait_for(timeout=5000)
        inp.fill("fresh.py")
        inp.press("Enter")
        # Like VS Code, the new file opened in an editor.
        _wait_tab_count(page, tabs_before + 1)
        _show_view(page, "explorer")
        page.wait_for_selector(
            _explorer_row_sel("/dir/fresh.py"), timeout=15000,
        )
        assert (harness.work_dir / "dir" / "fresh.py").is_file()
        sent = [f for f in _sent(frames, "fsAction") if f["action"] == "newFile"]
        assert sent and sent[0]["path"] == str(harness.work_dir.resolve() / "dir")
        assert sent[0]["name"] == "fresh.py"

        # New Folder... via the inline box, Escape cancels first.
        _explorer_row(page, "dir").click(button="right")
        _menu_item(page, "New Folder...").click()
        inp = page.locator(".explorer-row.is-editing .explorer-input")
        inp.wait_for(timeout=5000)
        inp.fill("nope")
        inp.press("Escape")
        page.wait_for_selector(".explorer-row.is-editing", state="detached")
        assert not (harness.work_dir / "dir" / "nope").exists()
        _explorer_row(page, "dir").click(button="right")
        _menu_item(page, "New Folder...").click()
        inp = page.locator(".explorer-row.is-editing .explorer-input")
        inp.wait_for(timeout=5000)
        inp.fill("made")
        inp.press("Enter")
        page.wait_for_selector(
            _explorer_row_sel("/dir/made", ".is-dir"), timeout=15000,
        )
        assert (harness.work_dir / "dir" / "made").is_dir()

        # Rename... pre-selects the stem and renames on Enter; the
        # editor tab opened for the file follows the new name.
        _explorer_row(page, "fresh.py").click(button="right")
        _menu_item(page, "Rename...").click()
        inp = page.locator(".explorer-row.is-editing .explorer-input")
        inp.wait_for(timeout=5000)
        assert inp.input_value() == "fresh.py"
        # The client focuses the box and selects the stem in a deferred
        # (setTimeout 0) step, so poll for it instead of reading once.
        page.wait_for_function(
            "() => { const el = document.querySelector("
            "'.explorer-row.is-editing .explorer-input');"
            " return el && el.selectionStart === 0 && el.selectionEnd === 5; }",
            timeout=5000,
        )
        inp.fill("renamed.py")
        inp.press("Enter")
        page.wait_for_selector(
            _explorer_row_sel("/dir/renamed.py"), timeout=15000,
        )
        assert (harness.work_dir / "dir" / "renamed.py").is_file()
        assert not (harness.work_dir / "dir" / "fresh.py").exists()
        page.wait_for_function(
            "Array.from(document.querySelectorAll('.chat-tab'))"
            ".some(t => t.textContent.includes('renamed.py'))",
            timeout=15000,
        )

        # F2 is the Rename shortcut on a focused row.
        row = _explorer_row(page, "renamed.py")
        row.focus()
        row.press("F2")
        inp = page.locator(".explorer-row.is-editing .explorer-input")
        inp.wait_for(timeout=5000)
        inp.press("Escape")

        # Delete asks first, in the entry's own row; "Keep" keeps the
        # file.
        in_renamed = _in_row(_explorer_row_sel("/dir/renamed.py"))
        _explorer_row(page, "renamed.py").click(button="right")
        _menu_item(page, "Delete").click()
        message = _answer_confirm(page, "fs-delete", in_renamed, accept=False)
        assert "renamed.py" in message
        page.wait_for_timeout(300)
        assert (harness.work_dir / "dir" / "renamed.py").is_file()
        _explorer_row(page, "renamed.py").click(button="right")
        _menu_item(page, "Delete").click()
        _answer_confirm(page, "fs-delete", in_renamed, accept=True)
        page.wait_for_selector(
            _explorer_row_sel("/dir/renamed.py"),
            state="detached",
            timeout=15000,
        )
        assert not (harness.work_dir / "dir" / "renamed.py").exists()
        # The editor tab of the deleted file closed with it.
        _wait_tab_count(page, tabs_before)
        _explorer_row(page, "made").click(button="right")
        _menu_item(page, "Delete").click()
        _answer_confirm(
            page, "fs-delete", _in_row(_explorer_row_sel("/dir/made", ".is-dir")), accept=True,
        )
        page.wait_for_selector(
            _explorer_row_sel("/dir/made"),
            state="detached",
            timeout=15000,
        )
    finally:
        context.close()


def test_copy_paste_cut_and_conflict_prompt(browser, harness, worktree):
    context, page, frames = _open_page(browser, harness)
    try:
        _open_explorer(page)
        _explorer_row(page, "main-only.txt").click(button="right")
        _menu_item(page, "Copy").click()
        page.wait_for_selector("#sidebar-context-menu", state="hidden")
        # Paste into the same folder: "main-only copy.txt", like VS Code.
        page.locator(".explorer-row[aria-level='1']").click(button="right")
        assert "disabled" not in (_menu_item(page, "Paste").get_attribute("class") or "")
        _menu_item(page, "Paste").click()
        page.wait_for_selector(
            _explorer_row_sel("/main-only copy.txt"), timeout=15000,
        )
        assert (harness.work_dir / "main-only copy.txt").read_text() == "m\n"
        # Paste into dir/, then again: the second paste collides and
        # "Keep existing" on the replace question changes nothing.
        _explorer_row(page, "dir").click(button="right")
        _menu_item(page, "Paste").click()
        page.wait_for_selector(
            _explorer_row_sel("/dir/main-only.txt"), timeout=15000,
        )
        (harness.work_dir / "dir" / "main-only.txt").write_text("keep\n")
        _explorer_row(page, "dir").click(button="right")
        _menu_item(page, "Paste").click()
        # One question per clashing entry (a multi-entry paste asks once
        # per clash), asked in the row of the entry that is in the way:
        # its id carries the machine, the destination folder (a native
        # path, as the daemon lists it) and the entry's name as a JSON
        # tuple, written as JSON.stringify writes it.
        overwrite_id = "fs-overwrite:" + json.dumps(
            ["", str(harness.work_dir / "dir"), "main-only.txt"],
            separators=(",", ":"),
            ensure_ascii=False,
        )
        in_the_way = _in_row(_explorer_row_sel("/dir/main-only.txt"))
        message = _answer_confirm(page, overwrite_id, in_the_way, accept=False)
        assert "already exists" in message
        page.wait_for_timeout(300)
        assert (harness.work_dir / "dir" / "main-only.txt").read_text() == "keep\n"
        # "Replace" replaces it.
        _explorer_row(page, "dir").click(button="right")
        _menu_item(page, "Paste").click()
        _answer_confirm(page, overwrite_id, in_the_way, accept=True)
        # The server renames the old file aside and copies the new one in
        # (``fs_actions._replace``): a read landing inside that window
        # finds no file, on every system (it is no ``os.replace``, whose
        # readers never see the name free on POSIX), or, on Windows, a
        # copy still holding the target exclusively.  Neither is torn.
        in_the_window: tuple[type[OSError], ...] = (
            FileNotFoundError, *TRANSIENT_REPLACE_READ_ERRORS,
        )
        text = ""
        deadline = time.monotonic() + 30
        while text != "m\n" and time.monotonic() < deadline:
            try:
                text = (harness.work_dir / "dir" / "main-only.txt").read_text()
            except in_the_window:
                text = ""
            if text != "m\n":
                page.wait_for_timeout(100)
        assert text == "m\n"
        # Cut + Paste moves.
        page.locator(_explorer_row_sel("/main-only copy.txt")).click(
            button="right",
        )
        _menu_item(page, "Cut").click()
        _explorer_row(page, "dir").click(button="right")
        _menu_item(page, "Paste").click()
        page.wait_for_selector(
            _explorer_row_sel("/dir/main-only copy.txt"), timeout=15000,
        )
        assert not (harness.work_dir / "main-only copy.txt").exists()
        assert (harness.work_dir / "dir" / "main-only copy.txt").exists()
        # The clipboard is spent after a move: Paste is disabled again.
        _explorer_row(page, "dir").click(button="right")
        assert "disabled" in (_menu_item(page, "Paste").get_attribute("class") or "")
        page.keyboard.press("Escape")
        for name in ("dir/main-only.txt", "dir/main-only copy.txt"):
            (harness.work_dir / name).unlink()
    finally:
        context.close()


def test_find_in_folder_and_compare_open_result_tabs(browser, harness, worktree):
    context, page, frames = _open_page(browser, harness)
    try:
        _open_explorer(page)
        tabs_before = page.locator(".chat-tab").count()
        page.locator(".explorer-row[aria-level='1']").click(button="right")
        _menu_item(page, "Find in Folder...").click()
        # Asked in the row of the folder to search.
        _answer_prompt(
            page, "find-in-folder", _in_row(".explorer-row[aria-level='1']"), "sentinel",
        )
        _wait_tab_count(page, tabs_before + 1)
        _wait_content(page, "feature.txt:1:feature-file-sentinel-7c1e")
        titles = page.eval_on_selector_all(
            ".chat-tab", "els => els.map(e => e.textContent)",
        )
        assert any("Search: sentinel" in t for t in titles)
        # Select for Compare + Compare with Selected -> a diff tab.
        _show_view(page, "explorer")
        _explorer_row(page, "feature.txt").click(button="right")
        _menu_item(page, "Select for Compare").click()
        _explorer_row(page, "main-only.txt").click(button="right")
        labels = _menu_labels(page)
        assert "Compare with Selected" in labels
        _menu_item(page, "Compare with Selected").click()
        _wait_tab_count(page, tabs_before + 2)
        _wait_content(page, "-feature-file-sentinel-7c1e")
        titles = page.eval_on_selector_all(
            ".chat-tab", "els => els.map(e => e.textContent)",
        )
        assert any("feature.txt \u2194 main-only.txt" in t for t in titles)
    finally:
        context.close()


def test_open_to_the_side_keeps_the_current_tab(browser, harness, worktree):
    context, page, frames = _open_page(browser, harness)
    try:
        _open_explorer(page)
        active_before = page.evaluate(
            "document.querySelector('.chat-tab.active').textContent",
        )
        tabs_before = page.locator(".chat-tab").count()
        _explorer_row(page, "feature.txt").click(button="right")
        _menu_item(page, "Open to the Side").click()
        _wait_tab_count(page, tabs_before + 1)
        assert page.evaluate(
            "document.querySelector('.chat-tab.active').textContent",
        ) == active_before
        opened = [f for f in _sent(frames, "openFile") if f.get("background")]
        assert opened and opened[0]["path"].endswith(os.sep + "feature.txt")
    finally:
        context.close()


def test_source_control_lists_every_worktree(
    browser, harness, worktree, parent_workspace,  # noqa: F811
):
    context, page, frames = _open_page_in_repo(browser, harness)
    try:
        _open_scm(page)
        page.wait_for_selector("#scm-changes .scm-worktree-hdr", timeout=15000)
        names = page.eval_on_selector_all(
            "#scm-changes .scm-worktree-hdr .scm-worktree-name",
            "els => els.map(e => e.textContent)",
        )
        assert names == ["repo", "wt-task"]
        branches = page.eval_on_selector_all(
            "#scm-changes .scm-worktree-hdr .scm-worktree-branch",
            "els => els.map(e => e.textContent)",
        )
        assert branches == ["main", "kiss/wt-task"]
        # The worktree's rows point at ITS copy of the files.
        wt_rows = page.locator(
            f"#scm-changes .scm-row[data-scm-worktree='{_css(str(worktree))}']",
        )
        assert wt_rows.count() >= 2
        paths = wt_rows.evaluate_all("els => els.map(e => e.dataset.scmPath)")
        assert str(worktree / "README.md") in paths
        assert str(worktree / "wt-untracked.txt") in paths
        # The graph shows the worktree's own commit with its branch, a
        # worktree badge, and a second "Uncommitted changes" row for it.
        wt_commit = page.locator("#scm-graph .scm-commit", has_text="worktree: add task.txt")
        assert wt_commit.count() == 1
        assert wt_commit.locator(".scm-ref.is-worktree").inner_text() == "wt-task"
        assert wt_commit.locator(".scm-ref", has_text="kiss/wt-task").count() == 1
        subjects = page.eval_on_selector_all(
            "#scm-graph .scm-commit.is-worktree .scm-commit-subject",
            "els => els.map(e => e.textContent)",
        )
        assert subjects == ["Uncommitted changes", "Uncommitted changes (wt-task)"]
        # Clicking a file of the Changes list opens its diff (HEAD vs the
        # working tree of ITS worktree), as a file of the Graph does.
        tabs_before = page.locator(".chat-tab").count()
        wt_rows.filter(has_text="wt-untracked.txt").first.click()
        _wait_tab_count(page, tabs_before + 1)
        diff = _wait_diff_tab(page, "worktree-untracked-sentinel-5e2d")
        assert diff["original"] == ""
        assert diff["readOnly"] is True
        last = _sent(frames, "gitShow")[-1]
        assert last["mode"] == "diff" and last["sha"] == ""
        assert last["path"] == "wt-untracked.txt"
        assert last["workDir"] == str(worktree)
        assert not _sent(frames, "openFile")
        _show_view(page, "scm")
        main_readme = page.locator(
            f"#scm-changes .scm-row[data-scm-worktree='{_css(str(harness.work_dir))}']",
            has_text="README.md",
        ).first
        main_readme.click()
        _wait_tab_count(page, tabs_before + 2)
        diff = _wait_diff_tab(page, "# readme changed")
        assert diff["original"] == "# readme\n"
        titles = page.eval_on_selector_all(
            ".chat-tab", "els => els.map(e => e.textContent)",
        )
        assert any("README.md (Working Tree)" in t for t in titles)
        # Its context menu offers Open Changes ahead of Open File.
        _show_view(page, "scm")
        main_readme.click(button="right")
        assert _menu_labels(page)[:2] == ["Open Changes", "Open File"]
        page.keyboard.press("Escape")
    finally:
        context.close()


def test_commit_menu_matches_vscode_and_open_changes(browser, harness, worktree):
    context, page, frames = _open_page(browser, harness)
    try:
        _open_scm(page)
        second = page.locator("#scm-graph .scm-commit", has_text="second: rename")
        second.click(button="right")
        labels = _menu_labels(page)
        assert labels == [
            "Open Changes",
            "Checkout (Detached)",
            "Create Branch...",
            "Create Tag...",
            "Cherry Pick",
            "Compare with...",
            "Copy Commit Hash",
            "Copy Commit Message",
        ]
        assert page.locator("#sidebar-context-menu .tree-ctx-sep").count() == 6
        # The uncommitted row has no VS Code commit menu.
        page.keyboard.press("Escape")
        page.locator("#scm-graph .scm-commit.is-worktree").first.click(button="right")
        page.wait_for_timeout(300)
        assert page.locator("#sidebar-context-menu:not([hidden])").count() == 0
        # Open Changes -> a read-only tab with the commit's patch.
        tabs_before = page.locator(".chat-tab").count()
        second.click(button="right")
        _menu_item(page, "Open Changes").click()
        _wait_tab_count(page, tabs_before + 1)
        _wait_content(page, "nested-sentinel-4f2a")
        titles = page.eval_on_selector_all(
            ".chat-tab", "els => els.map(e => e.textContent)",
        )
        assert any(
            harness.shas["second"][:7] + " - second: rename" in t for t in titles
        )
        assert not page.locator(".content-tab-view .content-save-bar").count()
        shows = _sent(frames, "gitShow")
        assert shows and shows[0]["sha"] == harness.shas["second"]
        # Copy Commit Hash / Message.
        _show_view(page, "scm")
        assert _copied(page, second, "Copy Commit Hash") == harness.shas["second"]
        assert _copied(page, second, "Copy Commit Message") == "second: rename a.txt -> b.txt"
        # A file of an expanded commit: Open Changes / Open File.
        second.click()
        file_row = page.locator("#scm-graph .scm-commit-files .scm-row", has_text="nested.py")
        file_row.first.click(button="right")
        assert _menu_labels(page) == ["Open Changes", "Open File"]
        _menu_item(page, "Open File").click()
        _wait_tab_count(page, tabs_before + 2)
        _wait_content(page, "x = 1  # nested-sentinel-4f2a")
        titles = page.eval_on_selector_all(
            ".chat-tab", "els => els.map(e => e.textContent)",
        )
        assert any(
            "nested.py (" + harness.shas["second"][:7] + ")" in t for t in titles
        )
    finally:
        context.close()


def test_commit_actions_run_git_and_refresh(browser, harness, worktree):
    context, page, frames = _open_page(browser, harness)
    try:
        _open_scm(page)
        first = page.locator("#scm-graph .scm-commit", has_text="first: add a.txt")
        # Every question about the commit is asked right under its row.
        under_first = _under_commit(harness.shas["first"])
        # Create Tag... (name, then optional message) -> the tag shows
        # up on the commit after the refresh.
        first.click(button="right")
        _menu_item(page, "Create Tag...").click()
        _answer_prompt(page, "git-create-tag", under_first, "ui-tag")
        _answer_prompt(page, "git-create-tag-message", under_first, "ui-tag")
        page.wait_for_selector(
            "#scm-graph .scm-commit .scm-ref.is-tag:text-is('ui-tag')", timeout=15000,
        )
        actions = _sent(frames, "gitAction")
        assert actions[-1]["action"] == "createTag"
        assert actions[-1]["name"] == "ui-tag" and actions[-1]["message"] == "ui-tag"
        # A cancelled question sends nothing.
        first.click(button="right")
        _menu_item(page, "Create Branch...").click()
        _answer_prompt(page, "git-create-branch", under_first, None)
        page.wait_for_timeout(300)
        assert len(_sent(frames, "gitAction")) == len(actions)
        # Checkout (Detached) fails on the dirty main checkout: the
        # daemon's git error is shown as a notification.
        first.click(button="right")
        _menu_item(page, "Checkout (Detached)").click()
        page.wait_for_function(
            "document.body.innerText.includes('would be overwritten') || "
            "document.body.innerText.includes('local changes')",
            timeout=15000,
        )
        # Compare with... -> a diff tab against the typed revision.
        tabs_before = page.locator(".chat-tab").count()
        first.click(button="right")
        _menu_item(page, "Compare with...").click()
        _answer_prompt(page, "git-compare-with", under_first, "v1")
        _wait_tab_count(page, tabs_before + 1)
        _wait_content(page, "feature-file-sentinel-7c1e")
        titles = page.eval_on_selector_all(
            ".chat-tab", "els => els.map(e => e.textContent)",
        )
        assert any("v1 \u2194 " + harness.shas["first"][:7] in t for t in titles)
    finally:
        context.close()


@pytest.mark.parametrize("width", [1280, 390])
def test_delete_question_grows_its_explorer_row(browser, harness, worktree, width):
    """The Delete question is laid out in the entry's own row, in a
    desktop window and in a phone-wide one: the row grows to hold the
    question, which stays inside the row and inside the part of the
    panel the tree shows; the entry's name keeps the row's first line;
    both buttons lie inside the question and take a press; and Keep
    gives the row its one line of 22px back."""
    context, page, frames = _open_page(browser, harness, width)
    try:
        _show_task_info(page)
        _open_explorer(page)
        row = _explorer_row_sel("/feature.txt")
        assert _box(page, row)["height"] == 22
        _explorer_row(page, "feature.txt").click(button="right")
        _menu_item(page, "Delete").click()
        question = _question(page, "fs-delete", _in_row(row))
        asked = _box(page, row)
        box = _box(page, row + " > .inline-question")
        assert asked["height"] >= 22 + box["height"]
        assert _inside(box, asked)
        assert _inside(box, _box(page, "#explorer-tree"))
        name = _box(page, row + " > .explorer-name")
        assert page.locator(row + " > .explorer-name").inner_text() == "feature.txt"
        assert asked["top"] - 0.5 <= name["top"] and name["bottom"] <= asked["top"] + 22.5
        assert name["bottom"] <= box["top"]
        buttons = question.locator(".inline-question-btn")
        assert buttons.all_inner_texts() == ["Delete", "Keep"]
        for nth in (1, 2):
            assert _inside(_box(page, f"{row} .inline-question-btn:nth-child({nth})"), box)
            buttons.nth(nth - 1).click(trial=True)
        buttons.nth(1).click()
        question.wait_for(state="detached", timeout=5000)
        assert _box(page, row)["height"] == 22
        assert (harness.work_dir / "feature.txt").is_file()
    finally:
        context.close()


@pytest.mark.parametrize("width", [1280, 390])
def test_create_branch_question_is_under_its_commit(browser, harness, worktree, width):
    """The Create Branch question is laid out right under its commit's
    row, inside the part of the Source Control pane on show, in a
    desktop window and in a phone-wide one.  Its text box has the
    keyboard: what is typed next is the branch's name, and Enter sends
    the action to the daemon."""
    context, page, frames = _open_page(browser, harness, width)
    sha = harness.shas["first"]
    try:
        _show_task_info(page)
        _open_scm(page)
        commit = f"#scm-graph .scm-commit[data-scm-sha='{sha}']"
        page.locator(commit).click(button="right")
        _menu_item(page, "Create Branch...").click()
        question = _question(page, "git-create-branch", _under_commit(sha))
        row = _box(page, commit)
        box = _box(page, commit + " + .inline-question")
        assert _inside(box, _box(page, "#scm-body"))
        assert row["left"] <= box["left"] and box["right"] <= row["right"]
        assert 0 <= box["top"] - row["bottom"] <= 8
        assert _inside(_box(page, commit + " + .inline-question .inline-question-input"), box)
        assert question.locator(".inline-question-input").evaluate(
            "input => input === document.activeElement",
        )
        # The name of a branch that exists: the daemon's git refuses it
        # (the notice says so), and the repository stays as the other
        # tests of the module expect it.
        page.keyboard.type("main")
        page.keyboard.press("Enter")
        question.wait_for(state="detached", timeout=5000)
        page.wait_for_function(
            "document.body.innerText.includes('already exists')", timeout=15000,
        )
        action = _sent(frames, "gitAction")[-1]
        assert (action["action"], action["sha"], action["name"]) == ("createBranch", sha, "main")
    finally:
        context.close()


@pytest.mark.parametrize("width", [1280, 390])
def test_unsaved_changes_question_is_under_the_save_bar(
    browser, harness, worktree, width, request,
):
    """Closing a file tab with unsaved edits asks in the tab's own view,
    in a desktop window and in a phone-wide one: the question is laid
    out right under the Save bar, inside the view; the editor under it
    is shorter, not gone and not pushed out of the view; and Keep
    editing gives the editor its height back."""
    path = harness.work_dir / "asked-unsaved.txt"
    request.addfinalizer(partial(path.unlink, missing_ok=True))
    path.write_text("alpha\n")
    context, page, frames = _open_page(browser, harness, width)
    view = "#content-tab-area .content-tab-view:not([style*='display: none'])"
    editor = view + " > .content-monaco-holder"
    try:
        _inject_file_link(page, str(path), "lnk-unsaved")
        page.click("#lnk-unsaved")
        page.wait_for_selector(
            f"{editor} .view-lines, {view} .content-code-fallback", timeout=30000,
        )
        if page.locator(view + " .content-code-fallback").count() > 0:
            pytest.skip("Monaco CDN unreachable: no editor to leave unsaved edits in")
        page.click(editor + " .view-lines")
        page.keyboard.type("typed ")
        page.wait_for_selector(".chat-tab.content-tab.content-dirty", timeout=10000)
        # A phone's composer folds away while the file's view opens, and the
        # editor grows as it goes: its box is its own once the fold has ended.
        page.wait_for_function(_COMPOSER_AT_REST_JS)
        before = _box(page, editor)
        page.click(".chat-tab.content-tab.active .chat-tab-close")
        tab_id = page.get_attribute(view, "data-tab-id")
        under_bar = view + " > .content-save-bar + "
        question = _question(page, f"close-dirty-{tab_id}", under_bar)
        box = _box(page, under_bar + ".inline-question")
        whole = _box(page, view)
        assert 0 <= box["top"] - _box(page, view + " > .content-save-bar")["bottom"] <= 8
        assert _inside(box, whole)
        asked = _box(page, editor)
        assert asked["top"] >= box["bottom"] and _inside(asked, whole)
        assert 0 < asked["height"] < before["height"]
        question.get_by_role("button", name="Keep editing", exact=True).click()
        question.wait_for(state="detached", timeout=5000)
        assert _box(page, editor) == before
    finally:
        context.close()


def _selected_names(page) -> list[str]:
    """Base names of the selected Explorer rows, in tree order."""
    names = page.eval_on_selector_all(
        ".explorer-row.is-selected",
        "els => els.map(e => e.dataset.explorerPath.split(/[\\\\/]/).pop())",
    )
    return [str(n) for n in names]


def test_explorer_multi_select_and_multi_target_menu(browser, harness, worktree, request):
    """Ctrl/Cmd-click toggles rows, Shift-click selects a range, the
    arrow keys move the selection (Shift extends it), Ctrl+A selects
    every visible row and Escape clears; the context menu of a selected
    row acts on the whole selection (Compare Selected for two files,
    Copy Path joins the paths, Delete removes them all)."""
    folder = harness.work_dir / "multi"
    many = harness.work_dir / "many"
    for made in (folder, many):
        request.addfinalizer(partial(shutil.rmtree, made, ignore_errors=True))
    folder.mkdir()
    for name in ("a.txt", "b.txt", "c.txt", "d.txt"):
        (folder / name).write_text(name + " multi-sentinel\n")
    context, page, frames = _open_page(browser, harness)
    try:
        _open_explorer(page)
        page.click("#explorer-refresh")
        page.wait_for_selector(_explorer_row_sel("/multi", ".is-dir"), timeout=15000)
        _explorer_row(page, "multi").click()
        page.wait_for_selector(_explorer_row_sel("/multi/d.txt"), timeout=15000)
        assert page.get_attribute("#explorer-tree", "aria-multiselectable") == "true"
        tabs_before = page.locator(".chat-tab").count()

        # A plain click selects the row alone and opens the file.
        _explorer_row(page, "a.txt").click()
        _wait_tab_count(page, tabs_before + 1)
        assert _selected_names(page) == ["a.txt"]
        assert _explorer_row(page, "a.txt").get_attribute("aria-selected") == "true"
        _show_view(page, "explorer")
        # Ctrl-click adds a row without opening it; Shift-click selects
        # from the anchor (the last row clicked) to the target.
        # ControlOrMeta: on macOS Ctrl-click is the context-menu gesture
        # (Chromium fires ``contextmenu``), so Cmd-click is the toggle.
        _explorer_row(page, "c.txt").click(modifiers=["ControlOrMeta"])
        assert _selected_names(page) == ["a.txt", "c.txt"]
        _explorer_row(page, "d.txt").click(modifiers=["Shift"])
        assert _selected_names(page) == ["a.txt", "c.txt", "d.txt"]
        page.wait_for_timeout(300)
        assert page.locator(".chat-tab").count() == tabs_before + 1
        # Ctrl-click on a selected row deselects it.
        _explorer_row(page, "a.txt").click(modifiers=["ControlOrMeta"])
        assert _selected_names(page) == ["c.txt", "d.txt"]

        # The menu of a selected row is the multi-selection menu.
        _explorer_row(page, "c.txt").click(button="right")
        assert _menu_labels(page) == [
            "Open to the Side",
            *_OFFICE_ITEM,
            "Compare Selected",
            "Cut",
            "Copy",
            "Copy Path",
            "Copy Relative Path",
            "Add to Chat",
            "Delete",
        ]
        clip = _clipboard_after(page, _menu_item(page, "Copy Path").click)
        assert clip.split("\n") == [str(folder / "c.txt"), str(folder / "d.txt")]
        rel = _copied(page, _explorer_row(page, "d.txt"), "Copy Relative Path")
        assert rel.split("\n") == [
            os.path.join("multi", "c.txt"), os.path.join("multi", "d.txt"),
        ]
        # Compare Selected diffs the two files in a result tab.
        _explorer_row(page, "c.txt").click(button="right")
        _menu_item(page, "Compare Selected").click()
        _wait_tab_count(page, tabs_before + 2)
        _wait_content(page, "-c.txt multi-sentinel")
        titles = page.eval_on_selector_all(
            ".chat-tab", "els => els.map(e => e.textContent)",
        )
        assert any("c.txt \u2194 d.txt" in t for t in titles)
        compares = [f for f in _sent(frames, "fsAction") if f["action"] == "compare"]
        assert compares[-1]["path"] == str(folder / "c.txt")
        assert compares[-1]["dest"] == str(folder / "d.txt")

        _show_view(page, "explorer")
        # Right-clicking a row outside the selection selects it alone:
        # the single-row menu (with Rename...) comes up.
        _explorer_row(page, "b.txt").click(button="right")
        assert "Rename..." in _menu_labels(page)
        assert _selected_names(page) == ["b.txt"]
        page.keyboard.press("Escape")
        page.wait_for_selector("#sidebar-context-menu", state="hidden")

        # Arrow keys move the selection; Shift+arrow extends it.
        row_b = _explorer_row(page, "b.txt")
        row_b.focus()
        row_b.press("ArrowDown")
        assert _selected_names(page) == ["c.txt"]
        page.keyboard.press("Shift+ArrowDown")
        assert _selected_names(page) == ["c.txt", "d.txt"]
        page.keyboard.press("Shift+ArrowUp")
        assert _selected_names(page) == ["c.txt"]
        # Left goes up to the folder and selects it; Right steps into
        # the first child and selects that.
        page.keyboard.press("ArrowLeft")
        assert _selected_names(page) == ["multi"]
        page.keyboard.press("ArrowRight")
        assert _selected_names(page) == ["a.txt"]
        # Ctrl+A selects every visible row, Escape clears the selection.
        page.keyboard.press("ControlOrMeta+a")
        selected = _selected_names(page)
        assert {"multi", "a.txt", "b.txt", "c.txt", "d.txt"} <= set(selected)
        assert len(selected) == page.locator(".explorer-row").count()
        page.keyboard.press("Escape")
        assert _selected_names(page) == []

        # Three files, the Delete key on one of them: one confirmation
        # for all three, in the row that has the keyboard, then every
        # one is gone (b.txt survives).
        _explorer_row(page, "a.txt").click(modifiers=["ControlOrMeta"])
        _explorer_row(page, "c.txt").click(modifiers=["ControlOrMeta"])
        _explorer_row(page, "d.txt").click(modifiers=["ControlOrMeta"])
        assert _selected_names(page) == ["a.txt", "c.txt", "d.txt"]
        _explorer_row(page, "d.txt").press("Delete")
        message = _answer_confirm(
            page, "fs-delete", _in_row(_explorer_row_sel("/multi/d.txt")), accept=True,
        )
        assert message.startswith("Delete 3 items?")
        for name in ("a.txt", "c.txt", "d.txt"):
            page.wait_for_selector(
                _explorer_row_sel("/multi/" + name), state="detached", timeout=15000,
            )
            assert not (folder / name).exists()
        assert (folder / "b.txt").is_file()
        # The editor tab of a deleted file closed with it.
        _wait_tab_count(page, tabs_before + 1)

        # A folder and a file inside it: the file is not sent separately
        # (the folder's delete takes it along), so one delete goes out.
        deletes_before = len(
            [f for f in _sent(frames, "fsAction") if f["action"] == "delete"],
        )
        _explorer_row(page, "multi").click(modifiers=["ControlOrMeta"])
        _explorer_row(page, "b.txt").click(modifiers=["ControlOrMeta"])
        assert _selected_names(page) == ["multi", "b.txt"]
        # Opened on the child, the menu is still the FOLDER's single-row
        # menu (the selection reduces to the folder).
        _explorer_row(page, "b.txt").click(button="right")
        assert _menu_labels(page)[:2] == ["New File...", "New Folder..."]
        page.keyboard.press("Escape")
        page.wait_for_selector("#sidebar-context-menu", state="hidden")
        assert _selected_names(page) == ["multi", "b.txt"]
        _explorer_row(page, "multi").click(button="right")
        _menu_item(page, "Delete").click()
        message = _answer_confirm(
            page, "fs-delete", _in_row(_explorer_row_sel("/multi", ".is-dir")), accept=True,
        )
        assert message.startswith("Delete 'multi'?")
        page.wait_for_selector(
            _explorer_row_sel("/multi", ".is-dir"), state="detached", timeout=15000,
        )
        assert not folder.exists()
        deletes = [f for f in _sent(frames, "fsAction") if f["action"] == "delete"]
        assert len(deletes) == deletes_before + 1
        assert deletes[-1]["path"] == str(folder)

        # Thousands of selected folders (P258-10): each is looked up by its
        # ancestors, not tested against every other one, so the Delete
        # question comes at once (a pairwise scan of 4000 took seconds;
        # the look-up takes milliseconds).  A listing holds 2000 entries
        # at most: two folders of 2000.
        for half in ("a", "b"):
            for i in range(2000):
                (many / half / f"d{i}").mkdir(parents=True)
        page.click("#explorer-refresh")
        page.wait_for_selector(_explorer_row_sel("/many", ".is-dir"), timeout=15000)
        _explorer_row(page, "many").click()
        for half in ("a", "b"):
            page.wait_for_selector(_explorer_row_sel(f"/many/{half}"), timeout=15000)
            _explorer_row(page, f"many/{half}").click()
            page.wait_for_selector(
                _explorer_row_sel(f"/many/{half}/d1999"), state="attached", timeout=30000,
            )
        _explorer_row(page, "many/a/d0").click(modifiers=["ControlOrMeta"])
        page.keyboard.press("ControlOrMeta+a")
        # Every row but the 4000 folders is let go: none of them is then
        # inside another selected folder.
        took = page.evaluate(
            """() => {
              const inMany = /[\\\\/]many[\\\\/][ab][\\\\/]d[0-9]+$/;
              for (const r of document.querySelectorAll('.explorer-row.is-selected'))
                if (!inMany.test(r.dataset.explorerPath))
                  r.dispatchEvent(new MouseEvent('click', {bubbles: true, ctrlKey: true}));
              const row = document.querySelector('.explorer-row.is-selected');
              const started = performance.now();
              row.dispatchEvent(
                new KeyboardEvent('keydown', {key: 'Delete', bubbles: true}),
              );
              return performance.now() - started;
            }""",
        )
        assert page.locator(".explorer-row.is-selected").count() == 4000
        message = page.locator(".inline-question-text").first.text_content() or ""
        assert message.startswith("Delete 4000 items?"), message
        assert took < 1000, f"the Delete question took {took:.0f} ms"
    finally:
        context.close()


def test_explorer_multi_copy_pastes_every_entry(browser, harness, worktree, request):
    """Copy with two rows selected, then Paste into a folder: both files
    are copied there (one fsAction each)."""
    src = harness.work_dir / "multi-src"
    dest = harness.work_dir / "multi-dest"
    for folder in (src, dest):
        request.addfinalizer(partial(shutil.rmtree, folder, ignore_errors=True))
    src.mkdir()
    dest.mkdir()
    (src / "one.txt").write_text("one\n")
    (src / "two.txt").write_text("two\n")
    context, page, frames = _open_page(browser, harness)
    try:
        _open_explorer(page)
        page.click("#explorer-refresh")
        page.wait_for_selector(_explorer_row_sel("/multi-src", ".is-dir"), timeout=15000)
        _explorer_row(page, "multi-src").click()
        page.wait_for_selector(_explorer_row_sel("/multi-src/two.txt"), timeout=15000)
        _explorer_row(page, "one.txt").click(modifiers=["ControlOrMeta"])
        _explorer_row(page, "two.txt").click(modifiers=["Shift"])
        assert _selected_names(page) == ["one.txt", "two.txt"]
        _explorer_row(page, "one.txt").click(button="right")
        _menu_item(page, "Copy").click()
        page.wait_for_selector("#sidebar-context-menu", state="hidden")
        _explorer_row(page, "multi-dest").click(button="right")
        _menu_item(page, "Paste").click()
        page.wait_for_selector(_explorer_row_sel("/multi-dest/one.txt"), timeout=15000)
        page.wait_for_selector(_explorer_row_sel("/multi-dest/two.txt"), timeout=15000)
        assert (dest / "one.txt").read_text() == "one\n"
        assert (dest / "two.txt").read_text() == "two\n"
        copies = [f for f in _sent(frames, "fsAction") if f["action"] == "copy"]
        assert sorted(c["path"] for c in copies[-2:]) == [
            str(src / "one.txt"), str(src / "two.txt"),
        ]
        assert {c["dest"] for c in copies[-2:]} == {str(dest)}
    finally:
        context.close()


def test_changes_panel_folds_each_worktree(browser, harness, worktree):
    """Each worktree header of the Changes list folds its rows (click,
    Enter, Left/Right arrows); the fold survives a refresh."""
    context, page, frames = _open_page(browser, harness)
    try:
        _open_scm(page)
        page.wait_for_selector("#scm-changes .scm-worktree-hdr", timeout=15000)
        headers = page.locator("#scm-changes .scm-worktree-hdr")
        assert headers.count() == 2
        wt_hdr = headers.filter(has_text="wt-task")
        wt_body = wt_hdr.locator("xpath=following-sibling::*[1]")
        assert wt_body.get_attribute("class") == "scm-worktree-body"
        assert wt_hdr.get_attribute("aria-expanded") == "true"
        assert wt_hdr.get_attribute("role") == "treeitem"
        wt_row = wt_body.locator(".scm-row", has_text="wt-untracked.txt")
        assert wt_row.is_visible()
        # Click folds the worktree; the main checkout stays open.
        wt_hdr.click()
        assert wt_hdr.get_attribute("aria-expanded") == "false"
        assert not wt_row.is_visible()
        main_hdr = headers.filter(has_text="repo")
        assert main_hdr.get_attribute("aria-expanded") == "true"
        assert page.locator(
            "#scm-changes .scm-row[data-scm-worktree]", has_text="README.md",
        ).first.is_visible()
        # A refresh's reply (a new generation, never a repeat) re-renders
        # the list: the header the fold was made on goes, and the new one
        # keeps the fold.
        old_hdr = wt_hdr.element_handle()
        page.click("#scm-refresh")
        page.wait_for_function("hdr => !hdr.isConnected", arg=old_hdr, timeout=15000)
        old_hdr.dispose()
        assert wt_hdr.count() == 1
        assert wt_hdr.get_attribute("aria-expanded") == "false"
        assert not page.locator(
            "#scm-changes .scm-row", has_text="wt-untracked.txt",
        ).first.is_visible()
        # Keyboard: Right opens, Left folds, Enter toggles.
        wt_hdr.focus()
        wt_hdr.press("ArrowRight")
        assert wt_hdr.get_attribute("aria-expanded") == "true"
        assert page.locator(
            "#scm-changes .scm-row", has_text="wt-untracked.txt",
        ).first.is_visible()
        wt_hdr.press("ArrowLeft")
        assert wt_hdr.get_attribute("aria-expanded") == "false"
        wt_hdr.press("Enter")
        assert wt_hdr.get_attribute("aria-expanded") == "true"
        # Down from the header lands on its first row, up from a row
        # of the second worktree reaches the header.
        wt_hdr.press("ArrowDown")
        page.wait_for_function(
            "document.activeElement && document.activeElement.classList"
            ".contains('scm-row')",
        )
    finally:
        context.close()


# Monaco 0.52 keeps a disposed diff editor in getDiffEditors(); the one
# on screen is the one whose container is still attached and visible.
_VISIBLE_DIFF = """(() => monaco.editor.getDiffEditors().find(d =>
    d.getContainerDomNode().isConnected
    && d.getContainerDomNode().offsetParent !== null))()"""


def _diff_tab_texts(page) -> dict:
    """The original / modified texts of the diff editor on screen."""
    texts: dict = page.evaluate(
        """() => {
             const ed = """ + _VISIBLE_DIFF + """;
             if (!ed) return null;
             const m = ed.getModel();
             return {original: m.original.getValue(),
                     modified: m.modified.getValue(),
                     readOnly: ed.getModifiedEditor().getOption(
                       monaco.editor.EditorOption.readOnly)};
           }""",
    )
    return texts


def _wait_diff_tab(page, modified_text: str) -> dict:
    """Wait for the diff editor on screen to hold *modified_text*; return its texts.

    Monaco comes from a CDN with a 10 s load timeout in main.js.  When a
    loaded machine misses it, the tab shows the diff as plain text for
    good (``.content-code-fallback``) and there is no editor to test:
    the test skips, like the editor tests of ``test_content_tab_menus.py``.
    """
    page.wait_for_function(
        """text => {
             if (document.querySelector('.content-tab-view .content-code-fallback')) return true;
             if (!window.monaco) return false;
             const ed = """ + _VISIBLE_DIFF + """;
             const m = ed ? ed.getModel() : null;
             return !!m && m.modified.getValue().includes(text);
           }""",
        arg=modified_text,
        timeout=30000,
    )
    if page.locator(".content-tab-view .content-code-fallback").count() > 0:
        pytest.skip("Monaco CDN unreachable: no editor to test")
    return _diff_tab_texts(page)


def test_graph_file_click_opens_a_diff_editor(
    browser, harness, worktree, parent_workspace,  # noqa: F811
):
    """Clicking a file under a commit of the Graph opens a VS Code-style
    diff editor: the parent's version on the left, the commit's on the
    right, titled "name (parent ↔ sha)"; a file of the "Uncommitted
    changes" row diffs HEAD against the working tree."""
    context, page, frames = _open_page_in_repo(browser, harness)
    try:
        _open_scm(page)
        tabs_before = page.locator(".chat-tab").count()
        second = page.locator("#scm-graph .scm-commit", has_text="second: rename")
        second.click()
        files = page.locator("#scm-graph .scm-commit-files .scm-row")
        files.filter(has_text="nested.py").first.click()
        _wait_tab_count(page, tabs_before + 1)
        diff = _wait_diff_tab(page, "x = 1  # nested-sentinel-4f2a")
        assert diff["original"] == ""
        assert diff["modified"] == "x = 1  # nested-sentinel-4f2a\n"
        assert diff["readOnly"] is True
        assert page.locator(".content-tab-view .monaco-diff-editor").first.is_visible()
        first7 = harness.shas["first"][:7]
        second7 = harness.shas["second"][:7]
        titles = page.eval_on_selector_all(
            ".chat-tab", "els => els.map(e => e.textContent)",
        )
        assert any(
            f"nested.py ({first7} \u2194 {second7})" in t for t in titles
        )
        shows = _sent(frames, "gitShow")
        assert shows[-1]["mode"] == "diff"
        assert shows[-1]["sha"] == harness.shas["second"]
        assert shows[-1]["path"] == "dir/nested.py"
        # The renamed file: the left side is the parent's a.txt.
        _show_view(page, "scm")
        files.filter(has_text="b.txt").first.click()
        _wait_tab_count(page, tabs_before + 2)
        page.wait_for_function(
            f"Array.from(document.querySelectorAll('.chat-tab'))"
            f".some(t => t.textContent.includes('b.txt ({first7} \u2194 {second7})'))",
            timeout=15000,
        )
        diff = _wait_diff_tab(page, "a\n")
        assert diff["original"] == "a\n" and diff["modified"] == "a\n"
        assert _sent(frames, "gitShow")[-1]["origPath"] == "a.txt"
        # Clicking the same file again brings its tab back (with the
        # gitShow reply), no new tab.
        _show_view(page, "scm")
        files.filter(has_text="nested.py").first.click()
        page.wait_for_function(
            f"document.querySelector('#content-tab-list .chat-tab.active')"
            f".textContent.includes('nested.py ({first7} \u2194 {second7})')",
            timeout=15000,
        )
        assert page.locator(".chat-tab").count() == tabs_before + 2
        # The menu's Open Changes on a file of a commit is the same diff.
        _show_view(page, "scm")
        files.filter(has_text="nested.py").first.click(button="right")
        assert _menu_labels(page) == ["Open Changes", "Open File"]
        page.keyboard.press("Escape")
        # A file of the main checkout's "Uncommitted changes" row:
        # HEAD on the left, the working tree on the right.
        rows = page.locator("#scm-graph .scm-commit.is-worktree")
        rows.first.click()
        wt_files = rows.first.locator("xpath=following-sibling::*[1]").locator(".scm-row")
        wt_files.filter(has_text="README.md").first.click()
        _wait_tab_count(page, tabs_before + 3)
        diff = _wait_diff_tab(page, "# readme changed")
        assert diff["original"] == "# readme\n"
        assert diff["modified"] == "# readme changed\n"
        titles = page.eval_on_selector_all(
            ".chat-tab", "els => els.map(e => e.textContent)",
        )
        assert any("README.md (Working Tree)" in t for t in titles)
        last = _sent(frames, "gitShow")[-1]
        assert last["sha"] == "" and last["mode"] == "diff"
        assert last["workDir"] == str(harness.work_dir)
        # Its context menu offers Open Changes ahead of Open File.
        _show_view(page, "scm")
        wt_files.filter(has_text="README.md").first.click(button="right")
        assert _menu_labels(page)[:2] == ["Open Changes", "Open File"]
        page.keyboard.press("Escape")
        # The linked worktree's row diffs ITS HEAD against ITS file.
        rows.nth(1).click()
        lt_files = rows.nth(1).locator("xpath=following-sibling::*[1]").locator(".scm-row")
        lt_files.filter(has_text="README.md").first.click()
        _wait_tab_count(page, tabs_before + 4)
        diff = _wait_diff_tab(page, "# readme edited in the worktree")
        assert diff["original"] == "# readme\n"
        last = _sent(frames, "gitShow")[-1]
        assert last["workDir"] == str(worktree)
        # A deleted file: the right side is empty.
        _show_view(page, "scm")
        wt_files.filter(has_text="b.txt").first.click()
        _wait_tab_count(page, tabs_before + 5)
        page.wait_for_function(
            "Array.from(document.querySelectorAll('.chat-tab'))"
            ".some(t => t.textContent.includes('b.txt (Working Tree)'))",
            timeout=15000,
        )
        page.wait_for_function(
            """() => {
                 const ed = """ + _VISIBLE_DIFF + """;
                 const m = ed ? ed.getModel() : null;
                 return !!m && m.original.getValue() === 'a\\n'
                   && m.modified.getValue() === '';
               }""",
            timeout=15000,
        )
    finally:
        context.close()


def test_graph_file_diff_without_monaco_is_a_unified_diff(browser, harness, worktree):
    """With the Monaco CDN unreachable the diff tab shows the two sides
    as a plain unified diff (LCS over lines) instead of a diff editor."""
    context = browser.new_context(ignore_https_errors=True, viewport={"width": 1400, "height": 900})
    context.route("https://cdn.jsdelivr.net/**", lambda route: route.abort())
    page = context.new_page()
    try:
        goto_retrying_network_change(page, harness.base_url + "/")
        page.wait_for_selector("#task-input", state="visible", timeout=30000)
        page.wait_for_function(
            "document.getElementById('meta-workdir').textContent.length > 1",
            timeout=30000,
        )
        _open_scm(page)
        rows = page.locator("#scm-graph .scm-commit.is-worktree")
        rows.first.click()
        wt_files = rows.first.locator("xpath=following-sibling::*[1]").locator(".scm-row")
        wt_files.filter(has_text="README.md").first.click()
        page.wait_for_selector(".content-tab-view .content-code-fallback", timeout=30000)
        text = page.locator(".content-tab-view .content-code-fallback").evaluate(
            "el => el.textContent",
        )
        assert text == "-# readme\n+# readme changed\n "
        assert page.locator(".content-menubar").count() == 0
        # A test of the diff editor has nothing to test on this page: its wait skips
        # the test instead of timing out.
        with pytest.raises(pytest.skip.Exception, match="Monaco CDN unreachable"):
            _wait_diff_tab(page, "# readme changed")
    finally:
        context.close()


# The open folder picker in the flow of the chat pane: its box, the
# top strip's, the transcript's, the composer's and the pane's; its
# role and name; what would make it a dialog over the page; and whether
# the transcript is what lies under its own middle.
_PICKER_PLACE_JS = """
() => {
  const box = (id) => {
    const r = document.getElementById(id).getBoundingClientRect();
    return {top: r.top, bottom: r.bottom, left: r.left, right: r.right};
  };
  const picker = document.getElementById('folder-picker');
  const output = document.getElementById('output');
  const out = box('output');
  const x = (out.left + out.right) / 2;
  const y = (out.top + out.bottom) / 2;
  return {
    picker: box('folder-picker'), strip: box('top-strip'), output: out,
    composer: box('input-area'), pane: box('app'),
    role: picker.getAttribute('role'),
    name: document.getElementById(picker.getAttribute('aria-labelledby')).textContent,
    position: getComputedStyle(picker).position,
    modal: document.querySelectorAll('[aria-modal]').length,
    middle: [x, y],
    transcriptAtMiddle: output.contains(document.elementFromPoint(x, y)),
  };
}
"""


def test_folder_picker_changes_the_workspace(
    browser, harness, worktree, parent_workspace,  # noqa: F811
):
    """The strip's "Choose ..." picks the folder of the chat on screen.

    The picker is no dialog over the page: it opens at the top of the
    chat pane, over the transcript, and the page beside it stays in
    use.  The Explorer and Source Control follow the chat's folder.  The
    daemon keeps the folder with the chat's tab and records it among
    the recent ones (``pickWorkDir``): its own working directory, the
    default of every other chat, stays where it was (no ``setWorkDir``,
    no ``saveConfig``).
    """
    context, page, frames = _open_page_in_repo(browser, harness)
    repo = str(harness.work_dir)
    plain = str(harness.plain_dir)
    try:
        _open_explorer(page)
        transcript_top = page.evaluate(
            "document.getElementById('output').getBoundingClientRect().top"
        )
        _open_workdir_picker(page)
        inp = page.locator("#folder-picker .folder-picker-input")
        page.wait_for_function(
            f"document.querySelector('.folder-picker-input').value === "
            f"{json.dumps(str(harness.work_dir.resolve()))}",
            timeout=15000,
        )
        # A region named by its title, in the flow of the chat pane: at
        # its top, where the transcript began, and over the transcript,
        # with nothing modal in the page.  The strip whose list opened
        # it stays along the window's top, over the picker, and the
        # composer ends the window.  The transcript keeps most of
        # its room and takes a click, which leaves the picker open.
        # The picker's row takes its room in steps (main.js moveRow):
        # the page is read once the row has it.
        page.wait_for_function(_ROW_AT_REST_JS, arg="chat-panels")
        shown = page.evaluate(_PICKER_PLACE_JS)
        assert (shown["role"], shown["name"], shown["position"], shown["modal"]) == (
            "region", "Open Folder as Working Directory", "static", 0,
        )
        assert shown["picker"]["top"] == transcript_top
        assert shown["strip"]["top"] == 0 < shown["strip"]["bottom"] <= shown["picker"]["top"] + 1
        assert shown["picker"]["bottom"] <= shown["output"]["top"] + 1
        assert shown["output"]["bottom"] <= shown["composer"]["top"] + 1
        assert shown["composer"]["bottom"] == page.viewport_size["height"]
        assert shown["pane"]["left"] <= shown["picker"]["left"]
        assert shown["picker"]["right"] <= shown["pane"]["right"]
        assert shown["output"]["bottom"] - shown["output"]["top"] > 200
        assert shown["transcriptAtMiddle"]
        page.evaluate(
            "() => document.getElementById('output').addEventListener("
            "'click', () => { document.body.dataset.transcriptClicked = '1'; }, {once: true})"
        )
        page.mouse.click(*shown["middle"])
        assert page.evaluate("document.body.dataset.transcriptClicked") == "1"
        assert page.locator("#folder-picker").is_visible()
        # Only folders are listed; a click highlights one (its path goes
        # into the box), a double-click steps into it.
        page.wait_for_selector("#folder-picker .folder-picker-item", timeout=15000)
        items = page.eval_on_selector_all(
            "#folder-picker .folder-picker-item", "els => els.map(e => e.textContent)",
        )
        assert items == ["dir"]
        dir_item = page.locator("#folder-picker .folder-picker-item", has_text="dir")
        dir_item.click()
        assert dir_item.get_attribute("aria-selected") == "true"
        assert inp.input_value() == str(harness.work_dir.resolve() / "dir")
        dir_item.dblclick()
        page.wait_for_function(
            f"document.querySelector('.folder-picker-input').value === "
            f"{json.dumps(str(harness.work_dir.resolve() / 'dir'))}",
            timeout=15000,
        )
        subdirs = sorted(
            p.name for p in (harness.work_dir / "dir").iterdir() if p.is_dir()
        )
        if subdirs:
            page.wait_for_selector("#folder-picker .folder-picker-item", timeout=15000)
            assert page.eval_on_selector_all(
                "#folder-picker .folder-picker-item", "els => els.map(e => e.textContent)",
            ) == subdirs
        else:
            page.wait_for_selector(
                "#folder-picker .explorer-note:text-is('(no subfolders)')", timeout=15000,
            )
        # Up goes to the parent; typing a path + Enter navigates too.
        page.click("#folder-picker .folder-picker-up")
        page.wait_for_function(
            f"document.querySelector('.folder-picker-input').value === "
            f"{json.dumps(str(harness.work_dir.resolve()))}",
            timeout=15000,
        )
        inp.fill(str(harness.plain_dir))
        inp.press("Enter")
        page.wait_for_function(
            f"document.querySelector('.folder-picker-input').value === "
            f"{json.dumps(str(harness.plain_dir))}",
            timeout=15000,
        )
        # A bad path shows the daemon's error and keeps the dialog.
        inp.fill(str(harness.plain_dir / "nope"))
        inp.press("Enter")
        page.wait_for_function(
            "document.querySelector('.folder-picker-note').textContent.includes('not found')",
            timeout=15000,
        )
        inp.fill(str(harness.plain_dir))
        inp.press("Enter")
        page.wait_for_function(
            f"document.querySelector('.folder-picker-input').value === "
            f"{json.dumps(str(harness.plain_dir))}",
            timeout=15000,
        )
        page.click("#folder-picker .folder-picker-select")
        page.wait_for_selector("#folder-picker", state="hidden")
        # The Explorer now shows the picked folder as its root.
        _wait_explorer_root(page, "plain")
        page.wait_for_selector(
            _explorer_row_sel("/plain/only.txt"), timeout=15000,
        )
        # The folder is this chat's: the daemon lists it among the
        # recent folders and keeps its own working directory.  The
        # Source Control view reports no repository.
        assert [f["workDir"] for f in _sent(frames, "pickWorkDir")] == [plain]
        assert wait_for(lambda: plain in [row["path"] for row in recent_work_dirs()])
        assert harness.server._agent_server.work_dir == parent_workspace
        assert page.eval_on_selector("#chat-workdir", "el => el.value") == plain
        _show_view(page, "scm")
        page.wait_for_function(
            "document.getElementById('scm-changes').innerText.includes('Not a git repository')",
            timeout=15000,
        )
        # An Escape beside a reopened picker leaves it open; one in it
        # closes it without changing anything and hands the keyboard
        # back to the drop-down that opened it.
        _show_view(page, "explorer")
        _open_workdir_picker(page)
        page.press("#task-input", "Escape")
        assert page.locator("#folder-picker").is_visible()
        page.press("#folder-picker .folder-picker-input", "Escape")
        page.wait_for_selector("#folder-picker", state="hidden")
        assert page.evaluate(
            "document.activeElement ==="
            " document.querySelector('#chat-workdir-wrap .strip-select-btn')"
        )
        assert page.eval_on_selector("#chat-workdir", "el => el.value") == plain
        assert [f["workDir"] for f in _sent(frames, "pickWorkDir")] == [plain]
        # Highlighting a folder in the list and pressing Select picks it:
        # back to the repo, the folder the chat has by default.
        _open_workdir_picker(page)
        inp.fill(harness.tmpdir)
        inp.press("Enter")
        repo_item = page.locator("#folder-picker .folder-picker-item").filter(
            has_text=re.compile(r"^repo$"),
        )
        repo_item.wait_for(timeout=15000)
        repo_item.click()
        assert inp.input_value() == str(harness.work_dir)
        page.click("#folder-picker .folder-picker-select")
        page.wait_for_selector("#folder-picker", state="hidden")
        _wait_explorer_root(page, "repo")
        assert [f["workDir"] for f in _sent(frames, "pickWorkDir")] == [plain, repo]
        assert page.eval_on_selector("#chat-workdir", "el => el.value") == repo
        # "Add Folder to Explorer..." offers the folders opened so far
        # (the daemon's recent_work_dirs) minus the ones already shown:
        # the plain folder opened above, not the repo.  One click adds it.
        _open_add_folder_picker(page)
        page.wait_for_selector(
            "#folder-picker .folder-picker-recent:not([hidden]) .workdir-item",
            timeout=15000,
        )
        recent = page.eval_on_selector_all(
            "#folder-picker .folder-picker-recent-list .workdir-item",
            "els => els.map(e => e.dataset.path)",
        )
        assert str(harness.plain_dir.resolve()) in recent
        assert str(harness.work_dir.resolve()) not in recent
        page.click(f"#folder-picker .workdir-item[data-path={json.dumps(plain)}]")
        page.wait_for_selector("#folder-picker", state="hidden")
        page.wait_for_selector(_explorer_row_sel("/plain/only.txt"), timeout=15000)
        roots = page.eval_on_selector_all(
            '.explorer-row[aria-level="1"]', "els => els.map(e => e.dataset.explorerPath)",
        )
        assert roots == [str(harness.work_dir.resolve()), str(harness.plain_dir.resolve())]
        # Adding a folder to the Explorer picks nothing, and none of
        # the picks above reached the daemon's own working directory.
        assert [f["workDir"] for f in _sent(frames, "pickWorkDir")] == [plain, repo]
        assert not _sent(frames, "setWorkDir")
        assert not _sent(frames, "saveConfig")
        assert harness.server._agent_server.work_dir == parent_workspace
        # The composer's Save button opens the picker for the prompt,
        # between the transcript and the composer.  Closed after the
        # composer was emptied, which takes its Save button away, it
        # hands the keyboard to the composer.
        page.fill("#task-input", "a prompt to keep")
        page.click("#input-save-btn")
        page.wait_for_selector("#folder-picker:not([hidden])", timeout=15000)
        page.wait_for_function(_ROW_AT_REST_JS, arg="composer-panels")
        saving = page.evaluate(_PICKER_PLACE_JS)
        assert (saving["name"], saving["position"], saving["modal"]) == ("Save Prompt", "static", 0)
        assert saving["output"]["bottom"] <= saving["picker"]["top"] + 1
        assert saving["picker"]["bottom"] <= saving["composer"]["top"] + 1
        page.fill("#task-input", "")
        page.press("#folder-picker .folder-picker-file-name", "Escape")
        page.wait_for_selector("#folder-picker", state="hidden")
        assert page.evaluate("document.activeElement.id") == "task-input"
    finally:
        context.close()


_PDF_VIEWER = ".content-tab-view .pdf-viewer"
_PDF_PAGE = _PDF_VIEWER + " .pdf-page"

# Start recording, as ``window.cameWith``, how many fades ran on the
# holder (an element around it, or itself) of the first element to come
# that matches each selector of *holders* ({selector: its holder's}),
# in the task that put the element into the page.
_WATCH_COMING_JS = """holders => {
  window.cameWith = {};
  new MutationObserver(records => {
    for (const record of records) for (const node of record.addedNodes) {
      if (node.nodeType !== 1) continue;
      for (const [selector, holder] of Object.entries(holders)) {
        if (selector in window.cameWith || !node.matches(selector)) continue;
        window.cameWith[selector] = node.closest(holder).getAnimations().length;
      }
    }
  }).observe(document, {childList: true, subtree: true});
}"""

# Geometry of the viewer: [scroller client width, first page box width,
# page count, zoom label, scroller scrollHeight, scroller clientHeight].
_PDF_GEOMETRY_JS = """() => {
  const scroller = document.querySelector('.content-tab-view .pdf-scroller');
  const pages = document.querySelectorAll('.content-tab-view .pdf-page');
  const box = pages[0].getBoundingClientRect();
  const styles = getComputedStyle(scroller.querySelector('.pdf-pages'));
  const padding = parseFloat(styles.paddingLeft) + parseFloat(styles.paddingRight);
  return {
    avail: scroller.clientWidth - padding,
    pageWidth: box.width,
    pageCount: pages.length,
    zoom: document.querySelector('.content-tab-view .pdf-zoom-level').textContent,
    scrollHeight: scroller.scrollHeight,
    clientHeight: scroller.clientHeight,
    touchAction: getComputedStyle(scroller).touchAction,
  };
}"""

# The toolbar's page indicator as the user reads it: "Page N of M" with N
# taken from the page field ("Loading…" before the document is open).
_PDF_STATUS_JS = """() => {
  const status = document.querySelector('.content-tab-view .pdf-status');
  const input = status.querySelector('.pdf-page-input');
  return [...status.childNodes]
    .map(node => (node === input ? input.value : node.textContent))
    .join('');
}"""

# The 1-based page under the vertical middle of the view (the next page
# when the middle falls in a gap; the last page past the end).
_PDF_MIDDLE_PAGE_JS = """() => {
  const s = document.querySelector('.content-tab-view .pdf-scroller');
  const middle = s.getBoundingClientRect().top + s.clientHeight / 2;
  const pages = [...document.querySelectorAll('.content-tab-view .pdf-page')];
  const i = pages.findIndex(p => p.getBoundingClientRect().bottom > middle);
  return (i < 0 ? pages.length : i + 1);
}"""


def _pdf_status(page) -> str:
    return str(page.evaluate(_PDF_STATUS_JS))


def _wait_pdf_status(page, text: str) -> None:
    page.wait_for_function(
        "text => (" + _PDF_STATUS_JS + ")() === text", arg=text, timeout=10000
    )


def _wait_connect_focus_settled(page, received_frames: list[dict]) -> None:
    """Wait until the daemon's connect-time ``focusInput`` has arrived and
    the composer's deferred focus retries it starts (100 and 300 ms
    later) have run.

    The daemon sends it at the end of the ``ready`` handshake, which on
    a loaded host finishes seconds after the page is usable.  A test
    that put the keyboard elsewhere by then (nothing focused, so the
    viewer's shortcuts apply) would have it pulled into the composer
    between two key presses, where the keys move the caret instead.

    Args:
        page: The remote page, opened by :func:`_open_page`.
        received_frames: The daemon's frames, as :func:`_open_page`
            records them when given the list.
    """
    for _ in range(600):
        if any(frame.get("type") == "focusInput" for frame in received_frames):
            break
        page.wait_for_timeout(50)
    else:
        raise AssertionError("no focusInput from the daemon within 30 s")
    page.wait_for_timeout(500)


def _wait_pdf_fitted(page) -> None:
    """Wait until the pages are laid out for the scroller's current width.

    The viewer refits them from a ResizeObserver, which the browser
    runs at its next frame after the pane changed size (the panel
    sliding away, the split moving), while a geometry read from the
    test already sees the new size.  On a loaded host that frame comes
    late enough for a key press to land in a layout about to be
    rescaled around the middle of the view, which moves the scroll
    offset from under the test.
    """
    page.wait_for_function(
        "() => { const g = (" + _PDF_GEOMETRY_JS + ")();"
        " return Math.abs(g.pageWidth - g.avail) <= 1.5; }",
        timeout=10000,
    )


def _wait_pdf_at_first_page(page) -> None:
    """Scroll the viewer to its top and wait for the indicator to say so.

    Widening the pane rescales the pages while keeping the point under
    the middle of the view in place, so on a slow host the viewer may
    be showing page 2 once the first page has rendered; the rescale
    itself is waited for first (:func:`_wait_pdf_fitted`), so it cannot
    move the view after this returns.
    """
    _wait_pdf_fitted(page)
    page.evaluate("document.querySelector('.content-tab-view .pdf-scroller').scrollTop = 0")
    _wait_pdf_status(page, "Page 1 of 8")


_PDFJS_MODULE = (
    "https://cdn.jsdelivr.net/npm/pdfjs-dist@6.5.438/legacy/build/pdf.min.mjs"
)


# The multi-page PDF tests reason about which page sits under the middle
# of the view, which depends on how tall a fit-width page is: they open a
# wider window and give the content pane most of it (_widen_content_pane)
# so a fit-width page is about as tall as on the old single-pane page.
_PDF_PAGE_WIDTH = 2000


def _widen_content_pane(page) -> None:
    """Give the content pane most of the window with the real handles,
    from the keyboard (a press of the mouse outside the PDF viewer would
    hand the viewer's keys to the browser): the task-info panel's handle
    goes right until the panel is a sliver, then the pane's own handle
    goes left until the chat is at its least width.  The pane's handle
    exists only once a content tab is open (the chat has the pane's room
    before)."""
    resizer = page.locator("#pane-resizer")
    resizer.wait_for(state="visible", timeout=15000)
    for selector, key, end in (
        ("#meta-resizer", "ArrowRight", "aria-valuemin"),
        ("#pane-resizer", "ArrowLeft", "aria-valuemax"),
    ):
        handle = page.locator(selector)
        # The composer grabs focus once the page has settled, which may
        # land between two key presses: re-focus the handle before each
        # one.
        for _ in range(60):
            if handle.get_attribute("aria-valuenow") == handle.get_attribute(end):
                break
            handle.focus()
            page.keyboard.press(key)
        else:
            raise AssertionError(
                selector + " stuck at " + str(handle.get_attribute("aria-valuenow"))
            )
    assert int(resizer.get_attribute("aria-valuenow")) > _PDF_PAGE_WIDTH / 2


def _wait_pdf_canvas_width(page, min_width: float) -> None:
    """Wait until the first PDF page's canvas is at least *min_width* px wide.

    The viewer drops and redraws a page's canvas while it re-renders, so
    the predicate must survive a moment without any canvas: a thrown
    ``TypeError`` would fail ``wait_for_function`` outright instead of
    being polled again.
    """
    page.wait_for_function(
        f"""() => {{
            const canvas = document.querySelector('{_PDF_PAGE} canvas');
            return canvas !== null && canvas.width >= {min_width};
        }}""",
        timeout=15000,
    )


def _wait_pdf_rendered(page) -> None:
    """Wait for the pdf.js viewer to draw the first page.  A viewer error
    fails the test unless the pdf.js CDN really is unreachable from the
    browser (then there is no viewer to test and the test skips)."""
    page.wait_for_function(
        """() => document.querySelector('.content-tab-view .pdf-page canvas')
             || document.querySelector('.content-tab-view .pdf-scroller .content-binary-note')""",
        timeout=60000,
    )
    if page.locator(_PDF_PAGE + " canvas").count() > 0:
        return
    note = page.locator(".content-tab-view .content-binary-note").first.inner_text()
    # Bounded: a CDN that takes the request and never answers is unreachable too.
    cdn_ok = page.evaluate(
        "url => fetch(url, {method: 'HEAD', signal: AbortSignal.timeout(15000)})"
        ".then(r => r.ok).catch(() => false)",
        _PDFJS_MODULE,
    )
    if cdn_ok:
        pytest.fail("pdf.js viewer failed with the CDN reachable: " + note)
    pytest.skip("pdf.js CDN unreachable: " + note)


def _pdf_bytes(pages: int) -> bytes:
    """A minimal *pages*-page PDF of 200x100pt pages (no xref table;
    pdf.js rebuilds it, like it does for damaged files)."""
    kids = " ".join(f"{3 + i} 0 R" for i in range(pages))
    body = (
        b"%PDF-1.4\n1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n"
        + f"2 0 obj << /Type /Pages /Kids [{kids}] /Count {pages} >> endobj\n".encode()
    )
    for i in range(pages):
        body += (
            f"{3 + i} 0 obj << /Type /Page /Parent 2 0 R"
            " /MediaBox [0 0 200 100] >> endobj\n"
        ).encode()
    return body + b"trailer << /Root 1 0 R >>\n%%EOF\n"


def _pinch(page, factor: float) -> None:
    """Dispatch a two-finger pinch on the viewer's scroller that spreads
    the fingers by *factor* (synthetic TouchEvents: Playwright drives one
    pointer at a time)."""
    page.evaluate(
        """factor => {
          const scroller = document.querySelector('.content-tab-view .pdf-scroller');
          const rect = scroller.getBoundingClientRect();
          const cx = rect.left + 100, cy = rect.top + 100;
          const mk = (id, x, y) =>
            new Touch({identifier: id, target: scroller, clientX: x, clientY: y});
          const fire = (type, touches) => scroller.dispatchEvent(new TouchEvent(type, {
            touches, targetTouches: touches, changedTouches: touches,
            bubbles: true, cancelable: true,
          }));
          fire('touchstart', [mk(1, cx - 50, cy), mk(2, cx + 50, cy)]);
          fire('touchmove', [mk(1, cx - 50 * factor, cy), mk(2, cx + 50 * factor, cy)]);
          fire('touchend', []);
        }""",
        factor,
    )


def test_pdf_click_opens_a_viewer_tab(browser, harness, worktree):
    """A PDF opens in the in-app pdf.js viewer: its single page is drawn
    on a canvas at fit-width scale, the toolbar zooms in and out and
    back to fit width, and the viewer goes with its tab."""
    context, page, frames = _open_page(browser, harness)
    _pdfjs_through_playwright(context)
    try:
        _open_explorer(page)
        tabs_before = page.locator(".chat-tab").count()
        page.evaluate(_WATCH_COMING_JS, {
            ".pdf-page": ".pdf-pages", ".pdf-page-input": ".pdf-status",
            ".pdf-page canvas": "canvas",
        })
        _explorer_row(page, "report.pdf").click()
        _wait_tab_count(page, tabs_before + 1)
        page.locator(_PDF_VIEWER).wait_for(timeout=15000)
        assert page.locator(".content-tab-view iframe").count() == 0
        _wait_pdf_rendered(page)
        # The pages, the toolbar's page count in place of "Loading…", and
        # then the picture of each page come with a fade.
        assert page.evaluate("window.cameWith") == {
            ".pdf-page": 1, ".pdf-page-input": 1, ".pdf-page canvas": 1,
        }
        # No error toast: the reply carried the bytes, not an error.
        assert "Cannot display" not in page.locator("body").inner_text()
        geo = page.evaluate(_PDF_GEOMETRY_JS)
        assert geo["pageCount"] == 1
        assert _pdf_status(page) == "Page 1 of 1"
        # The toolbar's Download link saves the file's own bytes under its name.
        download_link = page.locator(_PDF_VIEWER + " .pdf-download")
        assert download_link.inner_text() == "Download"
        assert (download_link.get_attribute("href") or "").startswith("blob:")
        with page.expect_download() as download_info:
            download_link.click()
        download = download_info.value
        assert download.suggested_filename == "report.pdf"
        saved = harness.work_dir / "downloaded-copy.pdf"
        download.save_as(str(saved))
        assert saved.read_bytes() == (harness.work_dir / "report.pdf").read_bytes()
        # Without a download URL the toolbar offers no Download link.
        no_link = page.evaluate(
            """async () => {
              const href = document.querySelector('.content-tab-view .pdf-download').href;
              const buf = await fetch(href).then(r => r.arrayBuffer());
              const holder = document.createElement('div');
              document.body.appendChild(holder);
              const viewer = window.mountPdfViewer(holder, new Uint8Array(buf), {
                name: 'nolink.pdf',
              });
              const result = {links: holder.querySelectorAll('.pdf-download').length};
              viewer.dispose();
              holder.remove();
              return result;
            }""",
        )
        assert no_link == {"links": 0}
        # Fit width: the 200pt-wide page fills the box (within a pixel of
        # rounding), and the label shows that scale, a half rounded up as
        # the viewer's Math.round does (Python's round takes a half to
        # the even number).
        assert abs(geo["pageWidth"] - geo["avail"]) <= 1.5
        fit_width = geo["pageWidth"]
        assert geo["zoom"] == f"{int(fit_width / 200 * 100 + 0.5)}%"
        # Zoom in: a quarter larger, re-drawn at the new size.
        page.click(_PDF_VIEWER + " .pdf-zoom-in")
        page.wait_for_function(
            f"() => Math.abs(document.querySelector('{_PDF_PAGE}').getBoundingClientRect().width"
            f" - {fit_width * 1.25}) <= 1.5",
            timeout=10000,
        )
        _wait_pdf_canvas_width(page, fit_width * 1.25 - 2)
        # Zoom out twice: a quarter smaller than fit width.
        page.click(_PDF_VIEWER + " .pdf-zoom-out")
        page.click(_PDF_VIEWER + " .pdf-zoom-out")
        page.wait_for_function(
            f"() => Math.abs(document.querySelector('{_PDF_PAGE}').getBoundingClientRect().width"
            f" - {fit_width / 1.25}) <= 1.5",
            timeout=10000,
        )
        # The percentage button returns to fit width.
        page.click(_PDF_VIEWER + " .pdf-zoom-level")
        page.wait_for_function(
            f"() => Math.abs(document.querySelector('{_PDF_PAGE}').getBoundingClientRect().width"
            f" - {fit_width}) <= 1.5",
            timeout=10000,
        )
        # Ctrl + wheel zooms too (a trackpad pinch on a desktop).
        page.hover(_PDF_PAGE)
        page.keyboard.down("Control")
        page.mouse.wheel(0, -100)
        page.keyboard.up("Control")
        page.wait_for_function(
            f"() => document.querySelector('{_PDF_PAGE}').getBoundingClientRect().width"
            f" > {fit_width * 1.5}",
            timeout=10000,
        )
        # Clicking the open PDF again reloads it in the same tab: the old
        # viewer (and its worker) go, a fresh one draws the page.
        _show_view(page, "explorer")
        _explorer_row(page, "report.pdf").click()
        page.wait_for_function(
            f"""() => {{
              const p = document.querySelector('{_PDF_PAGE}');
              return document.querySelectorAll('.pdf-viewer').length === 1 && !!p
                && Math.abs(p.getBoundingClientRect().width - {fit_width}) <= 1.5
                && !!p.querySelector('canvas');
            }}""",
            timeout=15000,
        )
        _wait_tab_count(page, tabs_before + 1)
        # An image opens as a picture.
        _show_view(page, "explorer")
        _explorer_row(page, "dot.png").click()
        _wait_tab_count(page, tabs_before + 2)
        img = page.locator(".content-tab-view img.content-image")
        img.wait_for(timeout=15000)
        assert (img.get_attribute("src") or "").startswith("blob:")
        # A second PDF has its own pdf.js worker: closing the first tab
        # (which frees that document) leaves the second one drawing.
        second = harness.work_dir / "report2.pdf"
        second.write_bytes((harness.work_dir / "report.pdf").read_bytes())
        # The split layout keeps the chat on screen beside the content
        # pane, so a link in the chat is clickable while the picture shows.
        assert page.locator("#output").is_visible()
        _inject_file_link(page, str(second), "lnk-pdf2")
        page.click("#lnk-pdf2")
        _wait_tab_count(page, tabs_before + 3)
        _wait_pdf_rendered(page)
        # Content tabs sit on the content pane's own row; the shown one
        # (and its close button) carries .active there.
        page.locator("#content-tab-list .chat-tab", has_text="report.pdf").first.click()
        page.locator("#content-tab-list .chat-tab.active .chat-tab-close").click()
        _wait_tab_count(page, tabs_before + 2)
        page.locator("#content-tab-list .chat-tab", has_text="report2.pdf").first.click()
        page.locator(_PDF_VIEWER).wait_for(timeout=15000)
        page.click(_PDF_VIEWER + " .pdf-zoom-in")
        _wait_pdf_canvas_width(page, fit_width * 1.25 - 2)
        # Closing a PDF tab removes its viewer.
        page.locator("#content-tab-list .chat-tab.active .chat-tab-close").click()
        _wait_tab_count(page, tabs_before + 1)
        assert page.locator(".pdf-viewer").count() == 0
    finally:
        context.close()


_PDFJS_BUILD_GLOB = "https://cdn.jsdelivr.net/npm/pdfjs-dist@*/legacy/build/*"


def _route_pdfjs(context, decide) -> list[str]:
    """Intercept the pdf.js module and worker downloads; ``decide(route,
    n)`` handles the n-th (1-based) request for a file.  Returns the
    requested file names, one entry per request (a retried module import
    carries a query string, which is dropped here).

    A request counts when the page makes it, not when it is routed: the
    viewer aborts a worker download nobody waits for any more, and one
    aborted before Chromium paused it for interception is never routed
    (Playwright still reports it, and before it routes any later one)."""
    requests: list[str] = []

    def count(request):
        if fnmatchcase(request.url, _PDFJS_BUILD_GLOB):
            requests.append(_pdfjs_file(request.url))

    def handler(route):
        decide(route, requests.count(_pdfjs_file(route.request.url)))

    context.on("request", count)
    context.route(_PDFJS_BUILD_GLOB, handler)
    return requests


def _pdfjs_file(url: str) -> str:
    return url.rsplit("/", 1)[1].split("?")[0]


def _answer_from_cdn(route) -> None:
    """Answer *route* with the CDN's reply as Playwright's own HTTP
    client downloads it, instead of letting the page download it.
    Chromium fails every transfer it has in flight with
    ``net::ERR_NETWORK_CHANGED`` when a network interface of this host
    comes or goes (see ``goto_retrying_network_change``); Playwright's
    client is not Chromium's and carries on.  Where that client cannot
    reach the CDN either (no test stages that), the page is left to try
    and ``_wait_pdf_rendered`` skips.  The download is bounded like the
    viewer's own wait, so a stalled CDN cannot hold the page's load."""
    try:
        response = route.fetch(timeout=15000)
    except PlaywrightError:
        route.continue_()
    else:
        route.fulfill(response=response)


def _pdfjs_through_playwright(context) -> None:
    """Have Playwright download pdf.js for the pages of *context*
    (``_answer_from_cdn``).  For the tests of the viewer, which are not
    about its download: with an address of this host coming and going
    every quarter of a second, the download and the viewer's one retry
    of it were both dropped in 4 runs of 24, and the tab said "Cannot
    display" with the CDN reachable (in a full run, the Docker tests'
    containers make those events).  Called once the page has loaded: a
    context with a route has every request of its pages paused on its
    way, and under those events the page's own load then failed in 3
    runs of 16 (none of 24 with the route added after it)."""
    context.route(_PDFJS_BUILD_GLOB, _answer_from_cdn)


def _open_report_pdf(page) -> None:
    _open_explorer(page)
    tabs_before = page.locator(".chat-tab").count()
    _explorer_row(page, "report.pdf").click()
    _wait_tab_count(page, tabs_before + 1)
    page.locator(_PDF_VIEWER).wait_for(timeout=15000)


def _pdf_note(page) -> str:
    """The viewer's error note (the Download link shares its class)."""
    note = page.locator(_PDF_VIEWER + " div.content-binary-note")
    note.wait_for(timeout=15000)
    return str(note.inner_text())


def test_pdf_viewer_retries_a_dropped_cdn_fetch(browser, harness, worktree):
    """A connection that drops under the first download of pdf.js (the
    module or its worker: a network change, not an HTTP error) is retried
    once, so the page is drawn instead of the tab saying "Cannot display".
    The drop made here uses up that one retry: a real drop under the
    retry's download would rightly end in "Cannot display", so Playwright
    does that download (``_answer_from_cdn``).

    Only the module is dropped, with the first worker download held in
    flight: the viewer stops that download before it starts the retry,
    so no first-attempt download outlives its attempt."""
    context, page, frames = _open_page(browser, harness)
    events: list[tuple[str, str]] = []
    held = []

    def note(kind, request):
        if fnmatchcase(request.url, _PDFJS_BUILD_GLOB):
            events.append((kind, _pdfjs_file(request.url)))

    def decide(route, n):
        if n > 1:
            _answer_from_cdn(route)
            return
        held.append(route)
        if len(held) == 2:
            module = next(r for r in held if _pdfjs_file(r.request.url) == "pdf.min.mjs")
            module.abort("connectionfailed")

    context.on("request", lambda request: note("request", request))
    context.on("requestfailed", lambda request: note("failed", request))
    requests = _route_pdfjs(context, decide)
    try:
        _open_report_pdf(page)
        _wait_pdf_rendered(page)
        assert page.locator(_PDF_VIEWER + " div.content-binary-note").count() == 0
        assert Counter(requests) == {"pdf.min.mjs": 2, "pdf.worker.min.mjs": 2}
        retry = [i for i, event in enumerate(events) if event == ("request", "pdf.min.mjs")][1]
        assert ("failed", "pdf.worker.min.mjs") in events[:retry], events
    finally:
        context.close()


def test_pdf_viewer_gives_up_after_one_retry(browser, harness, worktree):
    """With the connection dropping every time, the viewer tries twice
    and then reports the failure; the next viewer starts afresh (and
    draws the page once the CDN is back)."""
    context, page, frames = _open_page(browser, harness)
    requests = _route_pdfjs(context, lambda route, n: route.abort("connectionfailed"))
    try:
        _open_report_pdf(page)
        # Whichever of the module import and the worker fetch fails first
        # names the error (the import's message goes on to name the URL).
        assert _pdf_note(page).startswith("Cannot display report.pdf: TypeError: Failed to fetch")
        assert Counter(requests) == {"pdf.min.mjs": 2, "pdf.worker.min.mjs": 2}
        context.unroute(_PDFJS_BUILD_GLOB)
        _pdfjs_through_playwright(context)
        _show_view(page, "explorer")
        _explorer_row(page, "report.pdf").click()
        # The reopened tab replaces the failed viewer (and its note).
        page.locator(_PDF_VIEWER + " div.content-binary-note").wait_for(
            state="detached", timeout=15000
        )
        _wait_pdf_rendered(page)
        assert page.locator(_PDF_VIEWER + " div.content-binary-note").count() == 0
    finally:
        context.close()


def test_pdf_viewer_does_not_retry_an_http_error(browser, harness, worktree):
    """An HTTP error for the worker script is final: one request, and
    the note names the status."""
    context, page, frames = _open_page(browser, harness)
    held: list = []
    requests = _route_pdfjs(context, partial(_fail_worker_hold_module, held))
    try:
        page.evaluate(_WATCH_COMING_JS, {".pdf-scroller > div.content-binary-note": "div"})
        _open_report_pdf(page)
        assert _pdf_note(page) == "Cannot display report.pdf: Error: pdf.js worker HTTP 503"
        assert Counter(requests) == {"pdf.min.mjs": 1, "pdf.worker.min.mjs": 1}
        # The note comes with a fade.
        assert page.evaluate("window.cameWith") == {".pdf-scroller > div.content-binary-note": 1}
    finally:
        for route in held:
            route.abort()
        context.close()


def _fail_worker_hold_module(held: list, route, n: int) -> None:
    """Answer the pdf.js worker download with HTTP 503 and keep the
    module import pending (into *held*, aborted at teardown): the 503 is
    the only failure, with no live CDN download racing it."""
    if route.request.url.endswith("/pdf.worker.min.mjs"):
        route.fulfill(status=503, body="")
    else:
        held.append(route)


# A PDF whose page paints a radial shading with a negative first radius:
# the canvas refuses that gradient (IndexSizeError), so pdf.js opens the
# document and fails to draw its page.
_UNDRAWABLE_PDF = (
    b"%PDF-1.4\n1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n"
    b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n"
    b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 200 100] /Contents 4 0 R"
    b" /Resources << /Shading << /Sh0 << /ShadingType 3 /ColorSpace /DeviceRGB"
    b" /Coords [50 50 -5 50 50 20] /Function << /FunctionType 2 /Domain [0 1]"
    b" /C0 [1 0 0] /C1 [0 0 1] /N 1 >> >> >> >> >> endobj\n"
    b"4 0 obj << /Length 7 >>\nstream\n/Sh0 sh\nendstream\nendobj\n"
    b"trailer << /Root 1 0 R >>\n%%EOF\n"
)


def test_pdf_page_that_cannot_be_drawn_says_so_on_its_paper(browser, harness, worktree):
    """A page pdf.js fails to draw says so in its own box, and the note
    comes with a fade."""
    pdf = harness.work_dir / "undrawable.pdf"
    pdf.write_bytes(_UNDRAWABLE_PDF)
    context, page, frames = _open_page(browser, harness)
    _pdfjs_through_playwright(context)
    try:
        _open_report_pdf(page)
        _wait_pdf_rendered(page)  # skips where pdf.js cannot be downloaded
        page.evaluate(_WATCH_COMING_JS, {".pdf-page > div.content-binary-note": "div"})
        _inject_file_link(page, str(pdf), "lnk-undrawable")
        page.click("#lnk-undrawable")
        note = page.locator(_PDF_PAGE + " > div.content-binary-note")
        note.wait_for(timeout=15000)
        assert note.inner_text().startswith("Cannot display page 1: IndexSizeError")
        assert page.evaluate("window.cameWith") == {".pdf-page > div.content-binary-note": 1}
    finally:
        context.close()
        pdf.unlink()


def test_pdf_scrolls_and_pinch_zooms_on_a_phone(browser, harness, worktree):
    """In mobile mode the PDF fits the screen width, the page list is a
    real scroller (one finger pans it, the browser is told so through
    touch-action) and a two-finger pinch zooms it."""
    context = browser.new_context(
        ignore_https_errors=True,
        viewport={"width": 390, "height": 740},
        is_mobile=True,
        has_touch=True,
    )
    page = context.new_page()
    try:
        _load_page(page, harness)
        assert page.locator("body.remote-desktop").count() == 0
        _pdfjs_through_playwright(context)
        _inject_file_link(page, str(harness.work_dir / "report.pdf"), "lnk-pdf")
        page.click("#lnk-pdf")
        page.locator(_PDF_VIEWER).wait_for(timeout=15000)
        _wait_pdf_rendered(page)
        geo = page.evaluate(_PDF_GEOMETRY_JS)
        # Fit to the phone's width: no horizontal overflow.
        assert abs(geo["pageWidth"] - geo["avail"]) <= 1.5
        assert geo["pageWidth"] <= 390
        assert geo["touchAction"] == "pan-x pan-y"
        fit_width = geo["pageWidth"]
        # Pinch out: the page quadruples (the 2:1 test page is then
        # taller than the phone too), overflows the phone in both
        # directions and the scroller (not the document) carries it.
        _pinch(page, 4.0)
        page.wait_for_function(
            f"() => Math.abs(document.querySelector('{_PDF_PAGE}').getBoundingClientRect().width"
            f" - {fit_width * 4}) <= 3",
            timeout=10000,
        )
        scrolled = page.evaluate(
            """() => {
              const s = document.querySelector('.content-tab-view .pdf-scroller');
              s.scrollLeft = 10000; s.scrollTop = 10000;
              return {left: s.scrollLeft, top: s.scrollTop,
                      overflowX: s.scrollWidth - s.clientWidth,
                      overflowY: s.scrollHeight - s.clientHeight,
                      pageScrolled: document.scrollingElement.scrollTop};
            }""",
        )
        assert scrolled["overflowX"] > fit_width * 0.9
        assert scrolled["overflowY"] > 0
        assert scrolled["left"] == scrolled["overflowX"]
        assert scrolled["top"] == scrolled["overflowY"]
        assert scrolled["pageScrolled"] == 0
        # Pinch in from 4x: a fifth of that is below fit width.
        _pinch(page, 0.2)
        page.wait_for_function(
            f"() => document.querySelector('{_PDF_PAGE}').getBoundingClientRect().width"
            f" < {fit_width}",
            timeout=10000,
        )
    finally:
        context.close()


def test_pdf_zoom_keeps_the_point_under_the_gesture(browser, harness, worktree, request):
    """Zooming a multi-page PDF anchors the document point at the centre
    of the view (the gaps between pages do not scale, so page 5 must be
    anchored on page 5, not on a scaled scroll offset), pages that
    scroll a screen away give their canvas back, and the toolbar's page
    indicator follows the page under the middle of the view."""
    pdf = harness.work_dir / "pages8.pdf"
    request.addfinalizer(partial(pdf.unlink, missing_ok=True))
    pdf.write_bytes(_pdf_bytes(8))
    context, page, frames = _open_page(browser, harness, width=_PDF_PAGE_WIDTH)
    try:
        _pdfjs_through_playwright(context)
        _inject_file_link(page, str(pdf), "lnk-pdf8")
        page.click("#lnk-pdf8")
        page.locator(_PDF_VIEWER).wait_for(timeout=15000)
        _widen_content_pane(page)
        _wait_pdf_rendered(page)
        assert page.locator(_PDF_PAGE).count() == 8
        _wait_pdf_at_first_page(page)
        # Scrolling to the end puts the last page under the middle.
        page.evaluate(
            "document.querySelector('.content-tab-view .pdf-scroller').scrollTop = 1e6"
        )
        _wait_pdf_status(page, "Page 8 of 8")
        # Scroll so that page 5 sits 40px below the top of the view.
        page.evaluate(
            """() => {
              const s = document.querySelector('.content-tab-view .pdf-scroller');
              const p = document.querySelectorAll('.content-tab-view .pdf-page')[4];
              s.scrollTop = p.getBoundingClientRect().top - s.getBoundingClientRect().top
                            + s.scrollTop - 40;
            }""",
        )
        # The indicator names the page under the middle of the view (page
        # 5 when it is taller than half the view, otherwise a later one).
        expected_page = page.evaluate(_PDF_MIDDLE_PAGE_JS)
        assert expected_page >= 5
        _wait_pdf_status(page, f"Page {expected_page} of 8")
        # Pages 1-2 are more than a screen above: no canvas any more,
        # while page 5 is drawn.
        page.wait_for_function(
            """() => {
              const pages = document.querySelectorAll('.content-tab-view .pdf-page');
              return !pages[0].querySelector('canvas') && !!pages[4].querySelector('canvas');
            }""",
            timeout=15000,
        )
        before = page.evaluate(
            """() => {
              const s = document.querySelector('.content-tab-view .pdf-scroller');
              const p = document.querySelectorAll('.content-tab-view .pdf-page')[4];
              const r = p.getBoundingClientRect(), b = s.getBoundingClientRect();
              return {cy: s.clientHeight / 2, top: r.top - b.top, width: r.width};
            }""",
        )
        page.click(_PDF_VIEWER + " .pdf-zoom-in")
        after = page.evaluate(
            """() => {
              const s = document.querySelector('.content-tab-view .pdf-scroller');
              const p = document.querySelectorAll('.content-tab-view .pdf-page')[4];
              const r = p.getBoundingClientRect(), b = s.getBoundingClientRect();
              return {cy: s.clientHeight / 2, top: r.top - b.top, width: r.width};
            }""",
        )
        ratio = after["width"] / before["width"]
        assert abs(ratio - 1.25) < 0.02
        # The point of page 5 at the view's centre is still at the centre.
        assert abs((after["cy"] - after["top"]) - (before["cy"] - before["top"]) * ratio) <= 2
        # The zoom kept the same page under the middle.
        assert _pdf_status(page) == f"Page {expected_page} of 8"
        # Growing the view (the zoom is manual now, so the pages stay put)
        # moves its middle down without a scroll event: put the middle
        # 40px above page 4's bottom, then add 200px of height and the
        # middle lands on page 5.
        page.evaluate(
            """() => {
              const s = document.querySelector('.content-tab-view .pdf-scroller');
              const p = document.querySelectorAll('.content-tab-view .pdf-page')[3];
              s.scrollTop = p.getBoundingClientRect().bottom - s.getBoundingClientRect().top
                            + s.scrollTop - 40 - s.clientHeight / 2;
            }""",
        )
        _wait_pdf_status(page, "Page 4 of 8")
        size = page.viewport_size
        scroll_top = page.evaluate(
            "document.querySelector('.content-tab-view .pdf-scroller').scrollTop"
        )
        page.set_viewport_size({"width": size["width"], "height": size["height"] + 200})
        _wait_pdf_status(page, "Page 5 of 8")
        assert (
            page.evaluate(
                "document.querySelector('.content-tab-view .pdf-scroller').scrollTop"
            )
            == scroll_top
        )
    finally:
        context.close()


# Where page *n* (1-based) starts relative to the top of the view, the
# view's scroll offset, and the margin above the first page at offset 0.
_PDF_PAGE_TOP_JS = """n => {
  const s = document.querySelector('.content-tab-view .pdf-scroller');
  const p = document.querySelectorAll('.content-tab-view .pdf-page')[n - 1];
  return {
    top: p.getBoundingClientRect().top - s.getBoundingClientRect().top,
    scrollTop: s.scrollTop,
    padding: parseFloat(getComputedStyle(s.querySelector('.pdf-pages')).paddingTop),
    focused: document.activeElement === document.querySelector('.pdf-page-input'),
  };
}"""


def test_pdf_page_field_jumps_to_the_typed_page(browser, harness, worktree, request):
    """The page number in the toolbar is a field: a number typed into it
    and Enter scrolls that page to the top of the view (out-of-range
    numbers go to the first or last page, a non-number goes nowhere),
    scrolling leaves a number being typed alone, and Escape abandons
    the edit."""
    pdf = harness.work_dir / "pages8.pdf"
    request.addfinalizer(partial(pdf.unlink, missing_ok=True))
    pdf.write_bytes(_pdf_bytes(8))
    context, page, frames = _open_page(browser, harness, width=_PDF_PAGE_WIDTH)
    try:
        _pdfjs_through_playwright(context)
        _inject_file_link(page, str(pdf), "lnk-pdf8")
        page.click("#lnk-pdf8")
        page.locator(_PDF_VIEWER).wait_for(timeout=15000)
        _widen_content_pane(page)
        _wait_pdf_rendered(page)
        field = page.locator(_PDF_VIEWER + " .pdf-page-input")
        _wait_pdf_at_first_page(page)
        assert field.get_attribute("inputmode") == "numeric"
        assert field.get_attribute("enterkeyhint") == "go"
        # Focusing the field selects the number, so typing replaces it.
        field.click()
        assert page.evaluate(
            """() => {
              const f = document.activeElement;
              return f.className === 'pdf-page-input'
                && f.selectionStart === 0 && f.selectionEnd === f.value.length;
            }"""
        )
        page.keyboard.type("5")
        page.keyboard.press("Enter")
        # Page 5 starts at the top of the view, under the same margin as
        # the first page at offset 0; the field is left, showing the
        # page under the middle again (page 5 or, if the pages are
        # shorter than half the view, a later one).
        geo = page.evaluate(_PDF_PAGE_TOP_JS, 5)
        assert abs(geo["top"] - geo["padding"]) <= 1.5
        assert geo["focused"] is False
        middle_page = page.evaluate(_PDF_MIDDLE_PAGE_JS)
        assert middle_page >= 5
        _wait_pdf_status(page, f"Page {middle_page} of 8")
        # A number past the end goes to the last page (the view cannot
        # scroll that far, so it ends at the bottom).
        field.fill("99")
        page.keyboard.press("Enter")
        _wait_pdf_status(page, "Page 8 of 8")
        assert page.evaluate(
            """() => {
              const s = document.querySelector('.content-tab-view .pdf-scroller');
              return s.scrollTop + s.clientHeight === s.scrollHeight;
            }"""
        )
        # Zero goes to the first page: back at the very top.
        field.fill("0")
        page.keyboard.press("Enter")
        _wait_pdf_status(page, "Page 1 of 8")
        assert page.evaluate(_PDF_PAGE_TOP_JS, 1)["scrollTop"] == 0
        # A non-number goes nowhere; the field shows the real page again.
        field.fill("abc")
        page.keyboard.press("Enter")
        geo = page.evaluate(_PDF_PAGE_TOP_JS, 1)
        assert geo["scrollTop"] == 0
        assert geo["focused"] is False
        assert _pdf_status(page) == "Page 1 of 8"
        # A number being typed survives a scroll (the field only catches
        # up once it is left), and Escape abandons it without scrolling.
        field.click()
        page.keyboard.type("3")
        page.evaluate(
            "document.querySelector('.content-tab-view .pdf-scroller').scrollTop = 1e6"
        )
        # Two frames: the indicator refresh runs on the next one.
        page.evaluate(
            "() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))"
        )
        assert field.input_value() == "3"
        assert page.evaluate(_PDF_PAGE_TOP_JS, 8)["focused"] is True
        scroll_top = page.evaluate(_PDF_PAGE_TOP_JS, 8)["scrollTop"]
        page.keyboard.press("Escape")
        geo = page.evaluate(_PDF_PAGE_TOP_JS, 8)
        assert geo["focused"] is False
        assert geo["scrollTop"] == scroll_top
        assert _pdf_status(page) == "Page 8 of 8"
    finally:
        context.close()


def _pdf_scroll_top(page) -> float:
    return float(page.evaluate(_PDF_PAGE_TOP_JS, 1)["scrollTop"])


def _assert_pdf_page_at_top(page, n: int) -> None:
    """Page *n* starts at the top of the view, under the margin the
    first page has at scroll offset 0."""
    geo = page.evaluate(_PDF_PAGE_TOP_JS, n)
    assert abs(geo["top"] - geo["padding"]) <= 1.5, geo


def _scroll_pdf_into_page(page, n: int, offset: int) -> None:
    """Scroll so that page *n* starts *offset* pixels above the view's top."""
    page.evaluate(
        """([n, offset]) => {
          const s = document.querySelector('.content-tab-view .pdf-scroller');
          const p = document.querySelectorAll('.content-tab-view .pdf-page')[n - 1];
          s.scrollTop = p.getBoundingClientRect().top - s.getBoundingClientRect().top
                        + s.scrollTop + offset;
        }""",
        [n, offset],
    )


def _wait_pdf_page_width(page, width: float) -> None:
    page.wait_for_function(
        f"() => Math.abs(document.querySelector('{_PDF_PAGE}').getBoundingClientRect().width"
        f" - {width}) <= 1.5",
        timeout=10000,
    )


def test_pdf_keyboard_shortcuts_move_pages_and_zoom(browser, harness, worktree, request):
    """With the viewer on screen and nothing focused, PageDown / ArrowRight
    and PageUp / ArrowLeft move one page forward and back, Home / End go
    to the first / last page, Ctrl/Cmd+0 fits the width and Ctrl/Cmd
    with + / - zooms.  The keys are left alone while typed into the page
    field, with Shift or Alt held, while the viewer's tab is hidden, and
    the arrows pan instead once the pages are wider than the view."""
    pdf = harness.work_dir / "pages8.pdf"
    request.addfinalizer(partial(pdf.unlink, missing_ok=True))
    pdf.write_bytes(_pdf_bytes(8))
    received: list[dict] = []
    context, page, frames = _open_page(
        browser, harness, width=_PDF_PAGE_WIDTH, received_frames=received
    )
    errors: list[str] = []
    try:
        _pdfjs_through_playwright(context)
        page.on("pageerror", lambda err: errors.append(str(err)))
        _inject_file_link(page, str(pdf), "lnk-pdf8")
        page.click("#lnk-pdf8")
        page.locator(_PDF_VIEWER).wait_for(timeout=15000)
        _widen_content_pane(page)
        _wait_pdf_rendered(page)
        _wait_pdf_at_first_page(page)
        # No click into the viewer first: the keys work as soon as the
        # viewer is shown.  Nothing may focus the composer afterwards,
        # so the daemon's connect-time focus request is waited out.
        _wait_connect_focus_settled(page, received)
        page.evaluate("document.activeElement.blur()")
        page.keyboard.press("PageDown")
        _assert_pdf_page_at_top(page, 2)
        page.keyboard.press("ArrowRight")
        _assert_pdf_page_at_top(page, 3)
        page.keyboard.press("PageUp")
        _assert_pdf_page_at_top(page, 2)
        page.keyboard.press("ArrowLeft")
        assert _pdf_scroll_top(page) == 0
        # Before the first page there is nothing to go to.
        page.keyboard.press("ArrowLeft")
        assert _pdf_scroll_top(page) == 0
        page.keyboard.press("End")
        _wait_pdf_status(page, "Page 8 of 8")
        at_bottom = page.evaluate(
            """() => {
              const s = document.querySelector('.content-tab-view .pdf-scroller');
              return s.scrollTop + s.clientHeight === s.scrollHeight;
            }"""
        )
        assert at_bottom
        bottom = _pdf_scroll_top(page)
        page.keyboard.press("PageDown")
        assert _pdf_scroll_top(page) == bottom
        page.keyboard.press("Home")
        assert _pdf_scroll_top(page) == 0
        _wait_pdf_status(page, "Page 1 of 8")
        # From inside page 3 (its top 40px above the view), forward goes
        # to the top of page 4 and back to the top of page 2.
        _scroll_pdf_into_page(page, 3, 40)
        page.keyboard.press("PageDown")
        _assert_pdf_page_at_top(page, 4)
        _scroll_pdf_into_page(page, 3, 40)
        page.keyboard.press("PageUp")
        _assert_pdf_page_at_top(page, 2)
        # Zoom: Ctrl+= a quarter larger, Ctrl+- back, Ctrl+Shift+= (the
        # + key) in again, Cmd+0 back to fit width.
        geo = page.evaluate(_PDF_GEOMETRY_JS)
        fit_width = geo["pageWidth"]
        assert abs(fit_width - geo["avail"]) <= 1.5
        page.keyboard.press("Control+Equal")
        _wait_pdf_page_width(page, fit_width * 1.25)
        page.keyboard.press("Control+Minus")
        _wait_pdf_page_width(page, fit_width)
        page.keyboard.press("Control+Shift+Equal")
        _wait_pdf_page_width(page, fit_width * 1.25)
        page.keyboard.press("Meta+0")
        _wait_pdf_page_width(page, fit_width)
        # Zoomed in past the view's width the arrows are the browser's
        # (they pan); PageDown still turns the page.
        page.keyboard.press("Home")
        page.keyboard.press("Control+Equal")
        _wait_pdf_page_width(page, fit_width * 1.25)
        page.keyboard.press("Home")
        assert _pdf_scroll_top(page) == 0
        page.keyboard.press("ArrowRight")
        assert _pdf_scroll_top(page) == 0
        page.keyboard.press("PageDown")
        _assert_pdf_page_at_top(page, 2)
        # Ctrl+0 restores fit-width mode, so the pages follow a resize.
        page.keyboard.press("Control+0")
        _wait_pdf_page_width(page, fit_width)
        size = page.viewport_size
        page.set_viewport_size({"width": size["width"] - 200, "height": size["height"]})
        page.wait_for_function(
            "() => { const g = (" + _PDF_GEOMETRY_JS + ")();"
            " return Math.abs(g.pageWidth - g.avail) <= 1.5 && g.pageWidth < "
            + str(fit_width - 100)
            + "; }",
            timeout=10000,
        )
        page.set_viewport_size(size)
        _wait_pdf_page_width(page, fit_width)
        page.keyboard.press("Home")
        assert _pdf_scroll_top(page) == 0
        # Keys typed into the page field are the field's.
        page.locator(_PDF_VIEWER + " .pdf-page-input").click()
        page.keyboard.press("PageDown")
        assert _pdf_scroll_top(page) == 0
        page.keyboard.press("Escape")
        # Shift or Alt combinations are not the viewer's.
        page.keyboard.press("Shift+PageDown")
        page.keyboard.press("Alt+ArrowRight")
        assert _pdf_scroll_top(page) == 0
        # A hidden viewer (another tab is shown) leaves the keys alone,
        # and comes back at the same place (its zero-size box while
        # hidden must not re-fit the width).
        page.keyboard.press("PageDown")
        _assert_pdf_page_at_top(page, 2)
        page_two = _pdf_scroll_top(page)
        # The split layout's chat never hides the content pane, so
        # another content tab (a picture) has to cover the viewer.
        _inject_file_link(page, str(harness.work_dir / "dot.png"), "lnk-dot")
        page.click("#lnk-dot")
        page.locator(".content-tab-view img.content-image").wait_for(timeout=15000)
        page.locator(_PDF_VIEWER).wait_for(state="hidden", timeout=15000)
        page.evaluate("document.activeElement.blur()")
        page.keyboard.press("PageDown")
        page.locator("#content-tab-list .chat-tab", has_text="pages8.pdf").first.click()
        page.locator(_PDF_VIEWER).wait_for(timeout=15000)
        assert _pdf_scroll_top(page) == page_two
        _assert_pdf_page_at_top(page, 2)
        page.evaluate("document.activeElement.blur()")
        page.keyboard.press("PageDown")
        _assert_pdf_page_at_top(page, 3)
        # Closing the tab takes the listener with it: the key is nobody's.
        # (The shown content tab is the one with .active on the content
        # pane's row.)
        page.locator("#content-tab-list .chat-tab.active .chat-tab-close").click()
        page.wait_for_function(
            "() => document.querySelectorAll('.pdf-viewer').length === 0", timeout=15000
        )
        page.keyboard.press("PageDown")
        page.keyboard.press("Control+0")
        assert errors == []
    finally:
        context.close()


def _root_paths(page) -> list[str]:
    return [
        str(p)
        for p in page.eval_on_selector_all(
            "#explorer-tree > .explorer-row.is-root",
            "els => els.map(e => e.dataset.explorerPath)",
        )
    ]


def _wait_first_root(page, path: str) -> None:
    """Wait until the first top-level Explorer folder is *path*."""
    page.wait_for_function(
        """p => {
             const row = document.querySelector('#explorer-tree > .explorer-row.is-root');
             return !!row && row.dataset.explorerPath === p;
           }""",
        arg=path,
        timeout=15000,
    )


def test_add_folder_and_remove_beside_the_chats_folder(
    browser, harness, worktree, parent_workspace,  # noqa: F811
):
    """Add Folder to Explorer / Remove Folder, beside the chat's own folder.

    The added folder is listed from the REAL file system, actions on it
    are confined to it (a New File... lands on disk inside it) and the
    removed folder leaves nothing behind but the files on disk.  The
    Explorer has no control that makes a folder the working directory:
    its first folder is the one the top strip's drop-down shows, and
    it follows a pick made there.
    """
    context, page, frames = _open_page_in_repo(browser, harness)
    plain = str(harness.plain_dir)
    repo = str(harness.work_dir)
    root_buttons = "#explorer-tree > .explorer-row.is-root button"
    try:
        _open_explorer(page)
        assert _root_paths(page) == [repo]
        # The chat's folder is the first row for good: it has no button.
        first_root = page.locator("#explorer-tree > .explorer-row.is-root").first
        assert first_root.get_attribute("title") == f"{repo} (working directory)"
        assert page.locator(root_buttons).count() == 0
        # Add the plain folder through the picker in "add" mode.
        _open_add_folder_picker(page)
        assert page.locator("#folder-picker-title").inner_text() == "Add Folder to Explorer"
        assert page.locator("#folder-picker .folder-picker-select").inner_text() == "Add Folder"
        inp = page.locator("#folder-picker .folder-picker-input")
        inp.fill(plain)
        inp.press("Enter")
        page.wait_for_selector(
            "#folder-picker .explorer-note:text-is('(no subfolders)')", timeout=15000,
        )
        page.click("#folder-picker .folder-picker-select")
        page.wait_for_selector("#folder-picker", state="hidden")
        page.wait_for_function(
            "document.querySelectorAll('#explorer-tree > .explorer-row.is-root').length === 2",
            timeout=15000,
        )
        assert _root_paths(page) == [repo, plain]
        # Listed from disk, confined to itself; the chat's folder is
        # untouched (an added folder is no pick of a working directory).
        only = page.locator(_row_at(os.path.join(plain, "only.txt")))
        only.wait_for(timeout=15000)
        assert only.get_attribute("data-explorer-root") == plain
        listed = [f for f in _sent(frames, "listDir") if f.get("path") == plain]
        assert listed and listed[-1]["workDir"] == plain
        assert not _sent(frames, "pickWorkDir")
        assert page.eval_on_selector("#chat-workdir", "el => el.value") == repo
        assert page.evaluate("JSON.parse(localStorage.getItem('kiss-explorer-roots'))") == [plain]
        # The added folder's row has one button: the one that removes it.
        assert page.eval_on_selector_all(root_buttons, "els => els.map(e => e.title)") == [
            "Remove Folder from Explorer",
        ]
        # A file of the added folder opens as a content tab.
        tabs_before = page.locator(".chat-tab").count()
        only.click()
        _wait_tab_count(page, tabs_before + 1)
        assert "only" in page.locator(".content-tab-view").last.inner_text()
        # New File... on the added folder lands on disk inside it (the
        # daemon accepted the folder as the action's workDir).
        _show_view(page, "explorer")
        plain_root = page.locator(_row_at(plain, ".is-root"))
        plain_root.click(button="right")
        labels = _menu_labels(page)
        assert labels[-2:] == ["Add Folder to Explorer...", "Remove Folder from Explorer"]
        assert "Set as Working Directory" not in labels
        assert "Rename..." not in labels and "Delete" not in labels
        remove_item = _menu_item(page, "Remove Folder from Explorer")
        assert "disabled" not in (remove_item.get_attribute("class") or "")
        _menu_item(page, "New File...").click()
        box = page.locator("#explorer-tree .explorer-input")
        box.wait_for(timeout=5000)
        box.fill("added.txt")
        box.press("Enter")
        _wait_tab_count(page, tabs_before + 2)
        _show_view(page, "explorer")
        page.wait_for_selector(
            _row_at(os.path.join(plain, "added.txt")), timeout=15000,
        )
        assert (harness.plain_dir / "added.txt").is_file()
        (harness.plain_dir / "added.txt").unlink()
        # The chat's folder is picked in the top strip.  Picking the
        # added folder there makes it the tree's first folder: it is
        # shown once, as the chat's folder, which no button removes.
        # The pick is the chat's own: the daemon keeps its working
        # directory.
        _set_work_dir(page, plain)
        _wait_first_root(page, plain)
        assert _root_paths(page) == [plain]
        assert first_root.get_attribute("title") == f"{plain} (working directory)"
        assert page.locator(root_buttons).count() == 0
        page.wait_for_selector(
            _row_at(os.path.join(plain, "only.txt")), timeout=15000,
        )
        assert [f["workDir"] for f in _sent(frames, "pickWorkDir")] == [plain]
        assert harness.server._agent_server.work_dir == parent_workspace
        # Back on the repository, the added folder is a row of its own
        # again.
        _set_work_dir(page, repo)
        _wait_first_root(page, repo)
        assert _root_paths(page) == [repo, plain]
        assert not _sent(frames, "setWorkDir")
        assert not _sent(frames, "saveConfig")
        # Remove the plain folder with its button: gone from the tree and
        # from storage, still on disk.
        fs_before = len(_sent(frames, "fsAction"))
        _click_root_remove(page, plain)
        page.wait_for_function(
            "document.querySelectorAll('#explorer-tree > .explorer-row.is-root').length === 1",
            timeout=15000,
        )
        assert _root_paths(page) == [repo]
        assert page.evaluate("JSON.parse(localStorage.getItem('kiss-explorer-roots'))") == []
        assert len(_sent(frames, "fsAction")) == fs_before
        assert (harness.plain_dir / "only.txt").is_file()
        # The Explorer keeps the chat's folder tree through all this.
        page.wait_for_selector(".explorer-row.is-file", timeout=15000)
        _wait_explorer_root(page, "repo")
    finally:
        context.close()


def _seed_history_task(request, task: str, chat_id: str, ts: float) -> str:
    """Store the finished task *task* at the time *ts* in the chat
    *chat_id* (``""``: a new chat) and return the chat's id.  The other
    tests share the daemon: the test's finalizer deletes the chat (its
    tasks, events and summary), also when the page never opens."""
    task_id, chat = persistence._add_task(task, chat_id)
    request.addfinalizer(partial(persistence._delete_chat, chat))
    persistence._save_task_result("done", task_id=task_id)
    with persistence._rw_lock.write_lock():
        persistence._get_db().execute(
            "UPDATE task_history SET timestamp = ? WHERE id = ?", (ts, task_id),
        )
    return chat


def test_history_groups_tasks_by_chat_with_day_separators(browser, harness, worktree, request):
    """The Tasks view groups the daemon's history by chat, newest chat
    first, under "Today" / "Yesterday" / date separators."""
    noon = datetime.datetime.now().replace(hour=12, minute=0, second=0, microsecond=0)
    today = noon.timestamp()
    day = 86400.0
    chat_a = _seed_history_task(request, "alpha one", "", today - 600)
    _seed_history_task(request, "alpha two", chat_a, today)
    chat_b = _seed_history_task(request, "beta one", "", today - 300)
    chat_c = _seed_history_task(request, "gamma one", "", today - day)
    _seed_history_task(request, "beta zero", chat_b, today - day - 60)
    chat_d = _seed_history_task(request, "delta one", "", today - 3 * day)
    # Chat B has been summarised (as `upsert_chat_summary` does when a
    # task finishes); its panel header shows the summary, not "beta zero".
    with persistence._rw_lock.write_lock():
        persistence._get_db().execute(
            "INSERT INTO chat_summaries (chat_id, summary, last_launched) VALUES (?, ?, ?)",
            (chat_b, "Beta rollout and follow-up", int((today - 300) * 1000)),
        )
    # The page's clock stands at the noon the rows are dated by: a run
    # that crosses midnight still labels them Today and Yesterday.
    context, page, frames = _open_page(browser, harness, fixed_time=today)
    try:
        page.wait_for_selector("#history-list .history-chat-group", timeout=15000)
        assert (
            page.locator(f".history-chat-group[data-chat-id='{chat_b}'] .history-chat-title")
            .inner_text()
            == "Beta rollout and follow-up"
        )
        shape = page.evaluate(
            """() => Array.from(document.getElementById('history-list').children)
                 .filter(el => el.style.display !== 'none')
                 .map(el => el.classList.contains('history-day-sep')
                   ? 'sep:' + el.textContent
                   : el.classList.contains('history-chat-group')
                     ? 'chat:' + el.dataset.chatId + '[' +
                       Array.from(el.querySelectorAll('.sidebar-item-text'))
                         .map(t => t.textContent).join(',') + ']'
                     : el.className)"""
        )
        # An older day names its year when that is not this one's (the
        # first three days of January).
        three_days = noon - datetime.timedelta(days=3)
        label_options = {"weekday": "short", "month": "short", "day": "numeric"}
        if three_days.year != noon.year:
            label_options["year"] = "numeric"
        label = page.evaluate(
            "([ts, options]) => new Date(ts * 1000).toLocaleDateString(undefined, options)",
            [three_days.timestamp(), label_options],
        )
        assert shape == [
            "sep:Today",
            f"chat:{chat_a}[alpha two,alpha one]",
            f"chat:{chat_b}[beta one,beta zero]",
            "sep:Yesterday",
            f"chat:{chat_c}[gamma one]",
            f"sep:{label}",
            f"chat:{chat_d}[delta one]",
        ]
        # Clicking a task inside a chat block still opens it in a tab
        # (no events were persisted, so the task shows read-only).
        # Capture inbound WebSocket frames over CDP first, so the test
        # can prove the DAEMON registered the fresh tab (a canonical
        # `tabs_state` snapshot naming it), not just that the page
        # created one locally.
        received: list[str] = []
        cdp = context.new_cdp_session(page)
        cdp.on(
            "Network.webSocketFrameReceived",
            lambda ev: received.append(
                ev.get("response", {}).get("payloadData", ""),
            ),
        )
        cdp.send("Network.enable")
        # Chat tabs have no DOM row any more: read them from _testApi.
        pre_tab_ids = page.evaluate("window._testApi.openTabs().map(t => t.id)")
        # Chat panels are collapsed by default (nothing is running):
        # the header of a chat not yet summarised shows the chat's FIRST
        # task; the fold button on its line opens the panel.
        group_a = page.locator(f".history-chat-group[data-chat-id='{chat_a}']")
        assert "collapsed" in (group_a.get_attribute("class") or "")
        header_a = group_a.locator(".history-chat-header")
        assert header_a.locator(".history-chat-title").inner_text() == "alpha one"
        header_a.locator(":scope > .history-chat-collapse").click()
        assert "collapsed" not in (group_a.get_attribute("class") or "")
        page.locator(".sidebar-item", has_text="alpha one").click()
        # Opening a history task creates a fresh REGISTERED tab; the
        # daemon's canonical `tabs_state` snapshot prunes the blank
        # never-registered placeholder while REGISTERED tabs (e.g. one
        # left by an earlier test in this workspace) rightly survive, so
        # neither the tab count nor "every old id vanished" is a stable
        # outcome.  Assert the designed outcome instead: the surviving
        # ACTIVE tab is fresh (an id the page did not have before the
        # click), its transcript opens with the clicked task's panel,
        # and a canonical `tabs_state` snapshot names that fresh id.
        page.wait_for_function(
            "document.querySelector('#output .task-panel-text')"
            " && document.querySelector('#output .task-panel-text').textContent"
            "      === 'alpha one'",
            timeout=15000,
        )
        page.wait_for_function(
            "pre => { const act = window._testApi.getActiveTabId();"
            " return !!act && !pre.includes(act); }",
            arg=pre_tab_ids,
            timeout=15000,
        )
        active_id = page.evaluate("window._testApi.getActiveTabId()")
        for _ in range(100):
            if any(
                '"tabs_state"' in frame and active_id in frame
                for frame in received
            ):
                break
            page.wait_for_timeout(50)
        else:
            raise AssertionError(
                "no canonical tabs_state snapshot named the fresh tab "
                f"{active_id!r}: registration never reached the daemon"
            )
    finally:
        context.close()


def test_history_click_survives_mid_press_refresh(browser, harness, worktree, request):
    """A real mouse press held on a history row while a changed-data
    refresh arrives over the WebSocket still opens the task: the
    destructive rebuild is deferred past the browser-synthesized click."""
    today = time.time()
    chat_a = _seed_history_task(request, "hold target", "", today - 60)
    _seed_history_task(request, "other row", "", today - 120)
    context, page, frames = _open_page(browser, harness)
    try:
        page.wait_for_selector("#history-list .history-chat-group", timeout=15000)
        # Open the collapsed chat panel so its row can be pressed; the
        # explicit expand survives the parked rebuild below.
        page.locator(
            f".history-chat-group[data-chat-id='{chat_a}']"
            " .history-chat-header > .history-chat-collapse"
        ).click()
        # The panel of the other chat glides down from the place the
        # row comes to (``settleHistoryRows`` of main.js): until the
        # list rests, a press there is that panel's and opens its chat.
        page.wait_for_function(_LIST_AT_REST_JS)
        row = page.locator(".sidebar-item", has_text="hold target")
        row.scroll_into_view_if_needed()
        pressed = row.element_handle()
        box = row.bounding_box()
        assert box is not None
        # Registered after the app's own listener: once it has seen the
        # filtered reply, the app has handled that reply too (one dispatch).
        page.evaluate(_NOTE_FILTERED_HISTORY_JS)
        page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
        page.mouse.down()
        # A real refetch with DIFFERENT data (the search narrows the
        # page to one row) arrives while the button is held: the
        # destructive rebuild must be parked, keeping both rows and the
        # pressed node alive.
        page.evaluate(
            """() => {
                 const s = document.getElementById('history-search');
                 s.value = 'hold';
                 s.dispatchEvent(new Event('input', {bubbles: true}));
               }"""
        )
        page.wait_for_function("() => window.__filteredHistory === true", timeout=10000)
        assert page.locator("#history-list .sidebar-item").count() == 2
        assert pressed.evaluate("el => el.isConnected")
        pressed.dispose()
        page.mouse.up()
        # The browser-synthesized click still opens the pressed task.
        page.wait_for_function(
            "document.querySelector('#output .task-panel-text')"
            " && document.querySelector('#output .task-panel-text').textContent"
            "      === 'hold target'",
            timeout=15000,
        )
        # The parked filtered page lands right after the click, and the
        # surviving row is the filtered one.
        page.wait_for_function(
            "() => { const rows = document.querySelectorAll("
            "'#history-list .sidebar-item');"
            " return rows.length === 1"
            " && rows[0].textContent.includes('hold target'); }",
            timeout=15000,
        )
    finally:
        context.close()


# Notes (``window.__filteredHistory``) the history reply of the search
# for "hold": its rows name the target and not the other task.
_NOTE_FILTERED_HISTORY_JS = """() => window.addEventListener('message', event => {
  const ev = event.data;
  if (!ev || ev.type !== 'history' || ev.project) return;
  const rows = JSON.stringify(ev.sessions || []);
  if (rows.includes('hold target') && !rows.includes('other row')) {
    window.__filteredHistory = true;
  }
})"""
