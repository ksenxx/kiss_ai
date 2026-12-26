# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (the `harness` module fixture is imported from
# test_explorer_scm_commands and re-exported here for pytest)
"""E2E tests: the top strip follows the machine a tab runs its tasks on.

The real remote webapp (an in-process ``RemoteAccessServer``) with a
real second daemon (:mod:`kiss.tests.remote_daemon`) registered as
machine ``box``, driven by headless Chromium:

* picking ``box`` in the machine drop-down lists box's working
  directory and the directories selected there so far, not this
  daemon's; picking this machine again lists this daemon's;
* opening one of box's chats from the CHATS panel switches the strip
  to ``box`` and box's directories;
* picking one of box's directories makes it box's working directory
  (persisted there) and leaves this daemon's alone; "Choose ..." opens
  the folder picker on box's folders and a pick there is adopted by box;
* the phone layout keeps both drop-downs on the one line of the strip
  along the top of the window;
* the Settings sheet opened on a chat of ``box`` shows box's default
  working directory, default model and budget, among box's folders and
  models, and saves them on box, never here; a folder box refuses is
  said and not adopted.
"""

from __future__ import annotations

import contextlib
import json
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
from playwright.sync_api import Browser, Page, sync_playwright

from kiss.agents.sorcar import machines as mach
from kiss.tests.conftest import goto_retrying_network_change, pick_in_strip
from kiss.tests.remote_daemon import RemoteDaemon, forget_machines, start_remote_daemon
from kiss.tests.server.test_explorer_scm_commands import (
    ExplorerHarness,
    _request,
    harness,  # noqa: F401  (module fixture)
)
from kiss.tests.webapp.test_chat_defaults import _PILL_IS_JS, _pick_model
from kiss.tests.webapp.test_content_tab_editing import _dismiss_toasts
from kiss.tests.webapp.test_mobile_swipe_screens import _swipe_right, _touch_session, _wait_screen
from kiss.tests.webapp.test_phone_machine_dropdown import _open_phone_page
from kiss.tests.webapp.test_projects_page import _open_list, _shown


@pytest.fixture(scope="module")
def browser():
    """One shared headless Chromium for every test in this module."""
    with sync_playwright() as p:
        b = p.chromium.launch(headless=True, args=["--ignore-certificate-errors"])
        yield b
        b.close()


class Box:
    """The remote daemon ``box``: its home, work dirs and seeded chats."""

    def __init__(self, root: Path, cleanup: contextlib.ExitStack) -> None:
        self.work = root / "box-work"
        self.other = root / "box-other"
        (self.work / "sub-a").mkdir(parents=True)
        (self.work / "sub-b").mkdir()
        self.other.mkdir()
        self.home = root / "box-home"
        now = time.time()
        self.daemon: RemoteDaemon = start_remote_daemon(
            self.home, password="pw-box",
            seed=[
                {"chat_id": "box-chat-1", "task": "Box task one", "result": "done"},
                {"chat_id": "box-chat-2", "task": "Box task two", "result": "done"},
            ],
            config={
                "work_dir": str(self.work),
                "recent_work_dirs": [
                    {"path": str(self.work), "ts": now},
                    {"path": str(self.other), "ts": now - 60},
                ],
            },
        )
        cleanup.callback(self.daemon.stop)
        forget_machines()
        mach.add_and_introduce("box", self.daemon.url, "pw-box")

    def work_dir(self) -> str:
        """The working directory box's daemon persisted."""
        config = json.loads((self.home / "config.json").read_text(encoding="utf-8"))
        return str(config.get("work_dir", ""))


@pytest.fixture
def box(harness: ExplorerHarness, tmp_path: Path) -> Iterator[Box]:
    """A box of each test's own: a folder picked or a default saved on box
    stays in its home, and every test starts from box as seeded."""
    with contextlib.ExitStack() as cleanup:
        cleanup.callback(forget_machines)
        yield Box(tmp_path, cleanup)


WORKDIR_OPTIONS = (
    "() => [...document.querySelectorAll('#chat-workdir option')].map(o => o.value)"
)
# Whether the Settings sheet shows this default folder, default model and budget.
_SHEET_SHOWS_JS = """([folder, model, budget]) =>
  document.getElementById('cfg-default-work-dir').dataset.value === folder &&
  document.getElementById('cfg-default-model').dataset.value === model &&
  document.getElementById('cfg-max-budget').value === budget"""


def _open(browser: Browser, harness: ExplorerHarness, width: int = 1280) -> Page:
    context = browser.new_context(
        ignore_https_errors=True, viewport={"width": width, "height": 900},
        service_workers="block", is_mobile=width < 700, has_touch=width < 700,
    )
    try:
        context.add_init_script("localStorage.setItem('kissTipsOptOut', '1');")
        page = context.new_page()
        # A host network change aborts the load with net::ERR_NETWORK_CHANGED (seen
        # 2026-11-14); the shared helper retries only that.
        goto_retrying_network_change(page, harness.base_url + "/")
        page.wait_for_selector("#task-input", state="visible", timeout=30000)
        page.wait_for_function(
            "() => [...document.querySelectorAll('#chat-machine option')]"
            ".some(o => o.value === 'box')",
            timeout=20000,
        )
    except BaseException:
        context.close()
        raise
    return page


def _wait_workdirs(page: Page, expected: list[str], selected: str) -> None:
    page.wait_for_function(
        "([dirs, sel]) => JSON.stringify("
        "[...document.querySelectorAll('#chat-workdir option')].map(o => o.value)"
        ") === JSON.stringify(dirs) && document.getElementById('chat-workdir').value === sel",
        arg=[expected, selected],
        timeout=15000,
    )


def test_machine_pick_lists_the_machines_directories(
    browser: Browser, harness: ExplorerHarness, box: Box,
) -> None:
    page = _open(browser, harness)
    try:
        # This daemon's directories first (its working directory, then
        # "Choose ..."); the list arrives after the page, in its own message.
        page.wait_for_function(
            "(dir) => document.querySelector('#chat-workdir option')?.value === dir",
            arg=str(harness.work_dir),
            timeout=15000,
        )
        local = page.evaluate(WORKDIR_OPTIONS)
        assert local[0] == str(harness.work_dir) and local[-1] == ""
        pick_in_strip(page, "chat-machine", "box")
        _wait_workdirs(page, [str(box.work), str(box.other), ""], str(box.work))
        assert "box" in str(page.get_attribute("#chat-workdir-wrap .strip-select-btn", "title"))
        # Back to this machine: its own list again.
        pick_in_strip(page, "chat-machine", "")
        _wait_workdirs(page, local, str(harness.work_dir))
    finally:
        page.context.close()


def test_remote_chat_from_chats_switches_machine_and_dirs(
    browser: Browser, harness: ExplorerHarness, box: Box,
) -> None:
    page = _open(browser, harness)
    try:
        group = page.locator(
            "#history-list .history-chat-group",
            has=page.locator(".sidebar-item[data-machine='box']"),
        ).first
        group.locator(".history-chat-header").click(timeout=20000)
        page.wait_for_function(
            "() => document.getElementById('chat-machine').value === 'box'", timeout=20000,
        )
        _wait_workdirs(page, [str(box.work), str(box.other), ""], str(box.work))
    finally:
        page.context.close()


def test_phone_opens_the_composer_only_on_a_new_chat_when_switching_machines(
    browser: Browser, harness: ExplorerHarness, box: Box,
) -> None:
    """Opening a past chat folds the input; picking another machine starts a fresh chat."""
    context, page, _, _ = _open_phone_page(browser, harness)
    try:
        page.wait_for_selector("#input-drawer-btn[aria-expanded=false]")
        _dismiss_toasts(page)
        _swipe_right(_touch_session(page), rest=True)
        _wait_screen(page, "chats")
        group = page.locator(
            "#history-list .history-chat-group",
            has=page.locator(".sidebar-item[data-machine='box']"),
        ).first
        group.locator(".history-chat-header").click()
        _wait_screen(page, "chat")
        _wait_workdirs(page, [str(box.work), str(box.other), ""], str(box.work))
        box_input = page.locator("#task-input")
        assert not box_input.is_visible()
        page.tap("#input-drawer-btn")
        box_input.fill("draft on box")
        # Picking this chat again does not switch tabs, but is still a history visit.
        _swipe_right(_touch_session(page), rest=True)
        _wait_screen(page, "chats")
        group.locator(".history-chat-header").click()
        _wait_screen(page, "chat")
        assert not box_input.is_visible()
        page.tap("#input-drawer-btn")
        assert box_input.input_value() == "draft on box"
        pick_in_strip(page, "chat-machine", "")
        page.wait_for_selector("#task-input:focus", timeout=5000)
        assert page.locator("#chat-machine").input_value() == ""
    finally:
        context.close()


def test_pick_on_the_machine_adopts_there_and_leaves_this_daemon_alone(
    browser: Browser, harness: ExplorerHarness, box: Box,
) -> None:
    page = _open(browser, harness)
    try:
        pick_in_strip(page, "chat-machine", "box")
        _wait_workdirs(page, [str(box.work), str(box.other), ""], str(box.work))
        pick_in_strip(page, "chat-workdir", str(box.other))
        _wait_workdirs(page, [str(box.other), str(box.work), ""], str(box.other))
        assert box.work_dir() == str(box.other)
        assert harness.server._agent_server.work_dir == str(harness.work_dir)
        # "Choose ..." browses box's folders; the pick is adopted by box.
        page.click("#chat-workdir-wrap .strip-select-btn")
        page.click('#chat-workdir-wrap .search-select-item:has-text("Choose ...")')
        page.wait_for_selector("#folder-picker:not([hidden])", timeout=10000)
        assert "on box" in str(page.text_content("#folder-picker-title"))
        page.fill("#folder-picker .folder-picker-input", str(box.work))
        page.press("#folder-picker .folder-picker-input", "Enter")
        page.wait_for_function(
            "(sub) => [...document.querySelectorAll('#folder-picker .folder-picker-item')]"
            ".some(i => i.dataset.path === sub)",
            arg=str(box.work / "sub-a"),
            timeout=15000,
        )
        sub = str(box.work / "sub-a")
        # A backslash is an escape in a CSS string: double it so a Windows
        # path matches the attribute the same way the forward-slash one does.
        css_path = sub.replace("\\", "\\\\")
        page.click(f"#folder-picker .folder-picker-item[data-path='{css_path}']")
        page.click("#folder-picker .folder-picker-select")
        _wait_workdirs(page, [sub, str(box.other), str(box.work), ""], sub)
        page.wait_for_selector("#folder-picker", state="hidden", timeout=10000)
        assert box.work_dir() == sub
        assert harness.server._agent_server.work_dir == str(harness.work_dir)
        # This daemon's own list is untouched.
        pick_in_strip(page, "chat-machine", "")
        local = page.evaluate(WORKDIR_OPTIONS)
        assert local[0] == str(harness.work_dir) and sub not in local
    finally:
        page.context.close()


def test_phone_layout_keeps_machine_and_workdir_in_the_top_strip(
    browser: Browser, harness: ExplorerHarness, box: Box,
) -> None:
    page = _open(browser, harness, width=390)
    try:
        pick_in_strip(page, "chat-machine", "box")
        page.wait_for_function(
            "(dir) => document.getElementById('chat-workdir').value === dir",
            arg=str(box.work),
            timeout=15000,
        )
        rects = page.evaluate(
            "() => ['#top-strip', '#chat-machine-wrap .strip-select-btn',"
            " '#chat-workdir-wrap .strip-select-btn', '#phone-nav'].map(selector => {"
            " const r = document.querySelector(selector).getBoundingClientRect();"
            " return [r.x, r.y, r.width, r.height]; })"
        )
        strip, machine, workdir, nav = rects
        # The strip lies along the top edge and the switcher along the
        # bottom edge, both the width of the 390 by 900 window.
        assert strip[:3] == [0, 0, 390] and strip[3] > 0
        assert nav == [0, 900 - 44, 390, 44]
        for x, y, w, h in (machine, workdir):
            assert w > 0 and h > 0 and y >= strip[1] and y + h <= strip[1] + strip[3]
            assert x >= 0 and x + w <= 390
        # "machine > directory" is one line at every width (main.css,
        # ``#top-strip``): the directory's button follows the
        # machine's on the machine's line.
        assert machine[0] + machine[2] <= workdir[0], rects
        assert (workdir[1], workdir[3]) == (machine[1], machine[3]), rects
    finally:
        page.context.close()


def _stored_defaults(box: Box) -> tuple[object, object, object]:
    """The default folder, default model and budget box's daemon persisted."""
    config = json.loads((box.home / "config.json").read_text(encoding="utf-8"))
    return config.get("work_dir"), config.get("default_model"), config.get("max_budget")


def _own_defaults(harness: ExplorerHarness) -> tuple[object, object, object]:
    """The default folder, default model and budget of this daemon."""
    agent_server = harness.server._agent_server
    config = _request(harness, {"type": "getConfig"}, "configData")["config"]
    return agent_server.work_dir, agent_server._default_model, config["max_budget"]


def _open_box_sheet(page: Page, folder: str, model: str, budget: str) -> None:
    """Open the Settings sheet on a chat of box and wait for these three defaults in it."""
    page.click("#settings-row")
    page.wait_for_selector("#settings-panel.open.for-machine", state="visible")
    page.wait_for_function(_SHEET_SHOWS_JS, arg=[folder, model, budget], timeout=15000)


def _choose_folder_on_box(page: Page, folder: str) -> None:
    """Give the sheet's default folder *folder* in the dialog "Choose ..." opens on box."""
    page.locator("#model-list .model-item", has_text="Choose ...").click()
    page.wait_for_selector("#folder-picker:not([hidden])", timeout=15000)
    assert "on box" in str(page.text_content("#folder-picker-title"))
    page.fill("#folder-picker .folder-picker-input", folder)
    page.click("#folder-picker .folder-picker-select")
    page.wait_for_selector("#folder-picker", state="hidden", timeout=15000)
    assert _shown(page, "#cfg-default-work-dir") == folder


def test_the_settings_sheet_of_the_machine_shows_and_saves_its_three_defaults(
    browser: Browser, harness: ExplorerHarness, box: Box,
) -> None:
    """Settings on a chat of box: box's default folder, model and budget, saved on box alone."""
    # Two models only box offers (no provider credential is needed for them),
    # the first one its default model, and a budget of its own.
    for name in ("box-first", "box-model"):
        _request(
            harness,
            {"type": "saveMyModel", "machine": "box", "name": name, "endpoint": "http://box:1/v1"},
            "myModelsData",
        )
    seeded = _request(
        harness,
        {"type": "saveConfig", "machine": "box",
         "config": {"default_model": "box-first", "max_budget": 11}},
        "configData",
    )
    assert (seeded["config"]["default_model"], seeded.get("notice")) == ("box-first", None)
    own = _own_defaults(harness)
    folder, picked = box.work_dir(), str(box.work / "sub-b")
    doomed = Path(harness.tmpdir) / "box-doomed"
    doomed.mkdir()
    page = _open(browser, harness)
    try:
        pick_in_strip(page, "chat-machine", "box")
        label = page.eval_on_selector("#chat-machine", "el => el.selectedOptions[0].textContent")
        # The sheet says whose it is; the three defaults are on show, and box's.
        _open_box_sheet(page, folder, "box-first", "11")
        assert page.inner_text("#settings-machine") == f"Settings of {label}"
        for field in ("#cfg-default-work-dir", "#cfg-default-model", "#cfg-max-budget"):
            assert page.locator(field).is_visible(), field

        # The folder list is box's: its default marked, this daemon's folder not in it.
        _open_list(page, "#cfg-default-work-dir")
        rows = page.locator("#model-list .model-item")
        entries = [text.replace("\u200e", "") for text in rows.all_inner_texts()]
        assert page.locator("#model-list .model-item.active").get_attribute("title") == folder
        assert str(box.other) in entries and str(harness.work_dir) not in entries
        _choose_folder_on_box(page, picked)
        # The model list is box's too: it has the model no other machine offers.
        _pick_model(page, "#cfg-default-model", "box-model")
        page.fill("#cfg-max-budget", "21")

        # Closed, the sheet saves the three on box: the chat headed there is in
        # the new folder and on the new model, and this daemon keeps its own.
        page.click("#settings-panel-close")
        page.wait_for_function(
            "dir => document.getElementById('chat-workdir').value === dir",
            arg=picked,
            timeout=15000,
        )
        page.wait_for_function(_PILL_IS_JS, arg="box-model", timeout=15000)
        assert _stored_defaults(box) == (picked, "box-model", 21)
        assert _own_defaults(harness) == own

        # The sheet opened again shows what box stored.  A folder that is gone
        # when the sheet is saved: box refuses it and the page says so.
        _open_box_sheet(page, picked, "box-model", "21")
        _open_list(page, "#cfg-default-work-dir")
        _choose_folder_on_box(page, str(doomed))
        doomed.rmdir()
        page.click("#settings-panel-close")
        refusal = f"{label}: {doomed} cannot be used as the working directory; keeping {picked}."
        page.wait_for_function(
            "text => [...document.querySelectorAll('.kiss-notification')]"
            ".some(note => note.textContent.includes(text))",
            arg=refusal,
            timeout=15000,
        )
        assert _stored_defaults(box) == (picked, "box-model", 21)
        assert page.eval_on_selector("#chat-workdir", "el => el.value") == picked

        # Back on this machine the sheet is this daemon's again.
        pick_in_strip(page, "chat-machine", "")
        page.click("#settings-row")
        page.wait_for_selector("#settings-panel.open:not(.for-machine)", state="visible")
        page.wait_for_function(
            "dir => document.getElementById('cfg-default-work-dir').dataset.value === dir",
            arg=own[0],
            timeout=15000,
        )
        assert page.locator("#settings-machine").is_hidden()
    finally:
        page.context.close()
