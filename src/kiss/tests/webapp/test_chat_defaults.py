# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (the `harness` and `browser` module fixtures are imported
#   and used by parameter name)
"""E2E tests in a real browser of the folder and the model a chat runs with.

A chat runs on a model of its own: the one the user picked for it in
the model picker under the text box, else the default of the chat's
project, else the default of the Settings sheet.  Its folder is the
one picked for it in the working directory drop-down of the strip along
the top of the window, else the default of the Settings sheet, while
it is in no project; in a project it is the project's default, else the
default of the Settings sheet, whatever was picked in the strip.

* The folder of a chat in no project and of a chat in a project, as the
  strip shows it and as the daemon gets it with a prompt.
* Two chats keep their folders across tab switches and a reload.  A new
  "Default working directory" saved in the Settings sheet moves the chat
  that picked no folder and leaves the other one alone.
* A pick is the chat's in every browser: the daemon keeps it with the
  chat's tab, so a second browser shows it at once, sends its prompts
  with it and offers the folder to its other chats, a reload keeps it,
  and the default picked again in either browser takes it back in both.
* The Settings sheet's folder list: a root is refused in the folder
  dialog, a cancelled dialog saves nothing, and a folder the daemon
  refuses is said and not adopted.
* The three levels of the model and two chats that keep theirs, with the
  "Default model" of a project panel and of the Settings sheet, whose
  list is the picker under the text box.
* A daemon started for the first time works in the home directory, which
  the strip shows selected.

Real ``RemoteAccessServer`` + headless Chromium.  No task is run: the
daemon answers a prompt that is nothing but a file's name with that
file, which it looks up in the folder the prompt came with, so the file
tab that opens shows the folder the page sent and that the daemon used
it.  ``test/chatFolderRule.test.js``, ``test/chatModelRule.test.js``,
``test/settingsWorkDirField.test.js`` and ``test/projectsPage.test.js``
cover the page's logic branch by branch.
"""

from __future__ import annotations

import os
import re
from types import SimpleNamespace

import pytest

from kiss.core.config import DEFAULT_CONFIG
from kiss.tests.conftest import pick_in_strip, reload_retrying_network_change, wait_for
from kiss.tests.remote_daemon import start_remote_daemon
from kiss.tests.server.test_explorer_scm_commands import (
    _request,
    harness,  # noqa: F401  (module fixture used by param name)
    inside_dir,  # noqa: F401  (fixture used by param name)
)
from kiss.tests.webapp.test_phone_machine_dropdown import _wait_for_count
from kiss.tests.webapp.test_projects_page import (
    _NEW,
    _NO_CONTENT_TAB_JS,
    _open_list,
    _open_projects,
    _pick_folder,
    _save_settings,
    _shown,
    _stored_projects,
)
from kiss.tests.webapp.test_workspace_sections import (
    _open_page,
    _sent,
    _set_work_dir,
    browser,  # noqa: F401  (module fixture used by param name)
)

_ROOT_REFUSED = "A file-system root cannot be the working directory; pick a folder."
_ACTIVE_TAB_JS = "() => window._testApi.getActiveTabId()"
# Whether the page has the chat of tab *id*.
_HAS_TAB_JS = "id => window._testApi.openTabs().some(tab => tab.id === id)"
# Whether the strip's drop-down shows folder *dir* selected.
_HEADER_FOLDER_IS_JS = "dir => document.getElementById('chat-workdir').value === dir"
# The name the strip's project drop-down shows: the project of the chat on screen.
_PROJECT_LABEL = "#chat-project-wrap .strip-select-label"
# The entries of the strip's folder drop-down, the marks that keep a path
# left to right on a phone left out.
_FOLDER_ENTRIES_JS = """select => Array.from(
  select.options, o => o.textContent.replace(/\\u200e/g, ''),
)"""
# Whether the button under the text box names model *model*.
_PILL_IS_JS = """model =>
  document.getElementById('model-name').textContent.replace(/\\u200e/g, '') === model"""
# Whether a file tab named *name* is open.
_FILE_TAB_JS = """name =>
  window._testApi.openTabs().some(t => t.isContentTab && t.title === name)"""
# Where the model list is on screen, and the box of the button it hangs under.
_LIST_BOX_JS = """button => {
  const list = document.getElementById('model-dropdown').getBoundingClientRect();
  const under = button.getBoundingClientRect();
  return {
    inside: list.left >= 0 && list.top >= 0 &&
      list.right <= window.innerWidth && list.bottom <= window.innerHeight,
    below: list.top >= under.bottom - 1,
    rows: document.querySelectorAll('#model-list .model-item').length,
  };
}"""


@pytest.fixture
def settings_undone(monkeypatch):
    """Undo, with the test, what a saved Settings sheet changes in this process.

    The daemon applies saved settings to the process it runs in.
    """
    for name in (
        "max_budget", "claude_code_use_subscription", "codex_use_subscription",
        "tool_output_compaction",
    ):
        monkeypatch.setattr(DEFAULT_CONFIG, name, getattr(DEFAULT_CONFIG, name))


def _models(harness) -> tuple[str, str, str]:
    """The daemon's default model and two others it lists.

    The list depends on the provider credentials of the machine: the
    test is skipped where it is too short.
    """
    listed = _request(harness, {"type": "getModels"}, "models")
    others = [m["name"] for m in listed["models"] if m["name"] != listed["selected"]]
    if len(others) < 2:
        pytest.skip("the daemon lists models only with a provider credential")
    # The list's last ones: models, not the routers that head it.
    return listed["selected"], others[-1], others[-2]


def _header_folder(page) -> str:
    """The folder the top strip's drop-down shows selected."""
    return str(page.eval_on_selector("#chat-workdir", "el => el.value"))


def _prompt_file(page, frames, name: str) -> dict:
    """Send the prompt *name*, a file of the chat's folder; return the ``submit`` the page sent.

    The daemon looks the file up in the folder the ``submit`` names and
    answers with it: the file tab is open once it did.
    """
    sent_before = len(_sent(frames, "submit"))
    page.fill("#task-input", name)
    page.press("#task-input", "Enter")
    page.wait_for_function(_FILE_TAB_JS, arg=name, timeout=15000)
    (submit,) = _sent(frames, "submit")[sent_before:]
    return dict(submit)


def _model_row(page, model: str):
    """The row of *model* in the open model list."""
    name = page.locator(
        ".model-item-name", has_text=re.compile(f"^\u200e?{re.escape(model)}\u200e?$"),
    )
    return page.locator("#model-list .model-item").filter(has=name).first


def _list_box_under(page, button: str) -> dict:
    """Open the model list of *button*, measure it (``_LIST_BOX_JS``), close it with Escape."""
    opener = page.locator(button)
    opener.click()
    page.wait_for_selector("#model-dropdown.open", state="visible")
    box = opener.evaluate(_LIST_BOX_JS)
    page.keyboard.press("Escape")
    page.wait_for_selector("#model-dropdown:not(.open)", state="attached")
    return dict(box)


def _pick_model(page, opener: str, model: str) -> None:
    """Pick *model* in the list the button *opener* opens: searched for, then clicked."""
    page.click(opener)
    page.wait_for_selector("#model-dropdown.open", state="visible")
    page.fill("#model-search", model)
    _model_row(page, model).click()
    page.wait_for_selector("#model-dropdown:not(.open)", state="attached")


def _new_project(page, harness, name: str, folder: str = "", model: str = "") -> dict:
    """Create project *name* in the New project panel; return it as the daemon stores it.

    *folder* and *model* are picked as its "Default working directory"
    and "Default model"; left out, the project has none of its own.
    """
    _open_projects(page)
    page.click(".projects-new-btn")
    page.fill(f"{_NEW} .project-name", name)
    if folder:
        _pick_folder(page, f"{_NEW} .project-workdir", folder)
    if model:
        _pick_model(page, f"{_NEW} .project-model", model)
    page.click(f"{_NEW} .project-save")
    page.wait_for_function(_NO_CONTENT_TAB_JS)
    (project,) = [p for p in _stored_projects(harness) if p["name"] == name]
    return dict(project)


def _new_chat(page) -> str:
    """Open a chat beside the one on screen; return its tab's id.

    The page has no row of chat tabs and closes an idle chat the user
    leaves, so idle chats are opened side by side with the page's own
    function for it (what "+" runs while the chat on screen is busy).
    The daemon lists a chat opened this way, which a reload therefore
    brings back; the chat a page starts with it lists only once a task
    was sent from it.
    """
    page.evaluate("() => window._testApi.createNewTab()")
    return str(page.evaluate(_ACTIVE_TAB_JS))


def _show_tab(page, tab_id: str) -> None:
    """Bring the chat of tab *tab_id* on screen (the page's own tab switch)."""
    page.evaluate("id => window._testApi.switchToTab(id)", tab_id)
    page.wait_for_function("id => window._testApi.getActiveTabId() === id", arg=tab_id)


def _open_in_a_new_chat(browser, harness, owner: bool = False):
    """Open the page on a chat of its own; return ``(context, page, frames)``.

    The daemon keeps every chat's tab, with the folder and the model
    picked for it, after the page that opened it is gone.  A page opened
    later starts on such a chat: not one that picked nothing.  *owner*
    is as for ``_open_page``.
    """
    context, page, frames = _open_page(browser, harness, owner=owner)
    try:
        _new_chat(page)
    except BaseException:
        context.close()
        raise
    return context, page, frames


def _open_two_pages(browser, harness, owner: bool = False):
    """Open the page in two browsers on one daemon; return the two
    ``(context, page, frames)``.  The first is closed when the second
    cannot be opened.  *owner* is as for ``_open_page``."""
    first = _open_page(browser, harness, owner=owner)
    try:
        return first, _open_page(browser, harness, owner=owner)
    except BaseException:
        first[0].close()
        raise


def _same_chat_in(page, other) -> str:
    """Open a chat in *page* and bring it on screen in *other*; return its tab's id.

    The two browsers share no storage: *other* has the chat because the
    daemon lists its tab.
    """
    tab_id = _new_chat(page)
    other.wait_for_function(_HAS_TAB_JS, arg=tab_id, timeout=15000)
    _show_tab(other, tab_id)
    return tab_id


def _reload(page, *tab_ids: str) -> None:
    """Reload the page; wait until it has the daemon's folders and the chats *tab_ids* again."""
    reload_retrying_network_change(page)
    page.wait_for_selector("#task-input", state="visible", timeout=30000)
    page.wait_for_function(
        "ids => document.getElementById('chat-workdir').options.length > 1"
        " && ids.every(id => window._testApi.openTabs().some(tab => tab.id === id))",
        arg=list(tab_ids),
        timeout=30000,
    )


def _open_settings(page) -> None:
    """Open the Settings sheet and wait for the daemon's settings in it."""
    page.click("#settings-row")
    page.wait_for_selector("#settings-panel.open", state="visible")
    page.wait_for_function(
        "() => !!document.getElementById('cfg-default-work-dir').dataset.value", timeout=15000,
    )


def _close_settings(page) -> None:
    """Close the Settings sheet, which saves the fields that were edited."""
    page.click("#settings-panel-close")
    page.wait_for_selector("#settings-panel:not(.open)", state="attached")


def test_a_chats_folder_is_its_own_pick_in_no_project_and_its_projects_default_in_a_project(
    browser, harness, inside_dir,  # noqa: F811
):
    """The folder in the strip's drop-down and in what a prompt is sent with."""
    context, page, frames = _open_in_a_new_chat(browser, harness, owner=True)
    repo, plain = str(harness.work_dir), str(inside_dir / "plain")
    nested = str(harness.work_dir / "dir")
    try:
        # The project's default folder is picked in its panel and stored by the daemon.
        project = _new_project(page, harness, "Runs in plain", folder=plain)
        assert project["settings"] == {"default_work_dir": plain}

        # A chat in no project that picked no folder: the default of Settings,
        # the folder the daemon was started in.
        assert _header_folder(page) == repo
        assert _prompt_file(page, frames, "main-only.txt")["workDir"] == repo

        # A folder picked in the strip is the chat's own and comes first.
        _set_work_dir(page, nested)
        assert _header_folder(page) == nested
        assert _prompt_file(page, frames, "nested.py")["workDir"] == nested

        # Put in the project, the chat is in the project's folder at once,
        # whatever was picked for it: the drop-down is locked on that folder
        # and says why.
        pick_in_strip(page, "chat-project", project["id"], typed="Runs in plain")
        page.wait_for_function(_HEADER_FOLDER_IS_JS, arg=plain)
        assert page.text_content(_PROJECT_LABEL) == "Runs in plain"
        assert page.is_disabled("#chat-workdir-wrap .strip-select-btn")
        assert page.get_attribute("#chat-workdir-wrap .strip-select-btn", "title") == (
            f"This chat runs in the default working directory of its project: {plain}"
        )
        sent = _prompt_file(page, frames, "only.txt")
        assert (sent["workDir"], sent["projectId"]) == (plain, project["id"])

        # Out of the project, the chat is back in the folder picked for it.
        pick_in_strip(page, "chat-project", "", typed="Default")
        page.wait_for_function(_HEADER_FOLDER_IS_JS, arg=nested)
        assert page.text_content(_PROJECT_LABEL) == "Default"
        assert page.is_enabled("#chat-workdir-wrap .strip-select-btn")
        back = _prompt_file(page, frames, "nested.py")
        assert back["workDir"] == nested and "projectId" not in back

        # None of it moved the daemon's own folder, the default of every other chat.
        assert not _sent(frames, "setWorkDir")
        assert harness.server._agent_server.work_dir == repo
    finally:
        context.close()


def test_two_chats_keep_their_folders_and_the_one_without_a_pick_follows_a_new_default(
    browser, harness, settings_undone, inside_dir,  # noqa: F811
):
    """Tab switches and a reload keep each chat's folder; Settings moves the chat with none."""
    context, page, frames = _open_page(browser, harness, owner=True)
    repo, plain = str(harness.work_dir), str(inside_dir / "plain")
    new_default = str(inside_dir / "new-default")
    os.makedirs(new_default, exist_ok=True)
    try:
        picked = _new_chat(page)
        _set_work_dir(page, plain)
        following = _new_chat(page)
        page.wait_for_function(_HEADER_FOLDER_IS_JS, arg=repo)
        for reloaded in (False, True):
            if reloaded:
                _reload(page, picked, following)
            _show_tab(page, picked)
            assert _header_folder(page) == plain
            _show_tab(page, following)
            assert _header_folder(page) == repo

        # The Settings sheet shows the default in use and saves the one picked there.
        _open_settings(page)
        assert _shown(page, "#cfg-default-work-dir") == repo
        _pick_folder(page, "#cfg-default-work-dir", new_default)
        _close_settings(page)
        assert wait_for(lambda: harness.server._agent_server.work_dir == new_default)
        # The frame list fills only while Playwright runs its event loop.
        _wait_for_count(page, frames, "saveConfig", 0)
        assert [f["config"] for f in _sent(frames, "saveConfig")] == [{"work_dir": new_default}]

        # The chat that picked no folder is in the new default; the other one stays.
        _show_tab(page, following)
        page.wait_for_function(_HEADER_FOLDER_IS_JS, arg=new_default)
        _show_tab(page, picked)
        assert _header_folder(page) == plain
        # So is a chat opened now.
        _new_chat(page)
        page.wait_for_function(_HEADER_FOLDER_IS_JS, arg=new_default)
    finally:
        try:
            context.close()
        finally:
            _save_settings(harness, work_dir=repo)


# The folder dialog the "Default working directory" button of Settings
# opened: its box, the box of the button's row and of the settings
# panel, whether it follows that row in the form, and what would make
# it a dialog over the page.
_SETTINGS_PICKER_JS = """() => {
  const box = el => {
    const r = el.getBoundingClientRect();
    return {top: r.top, bottom: r.bottom, left: r.left, right: r.right};
  };
  const picker = document.getElementById('folder-picker');
  const row = document.getElementById('cfg-default-work-dir').closest('.config-defaults-row');
  return {
    picker: box(picker), row: box(row), panel: box(document.getElementById('settings-panel')),
    followsRow: picker.previousElementSibling === row,
    position: getComputedStyle(picker).position,
    modal: document.querySelectorAll('[aria-modal]').length,
  };
}"""


def test_settings_default_folder_refuses_a_root_saves_nothing_cancelled_and_says_a_refusal(
    browser, harness, settings_undone, inside_dir,  # noqa: F811
):
    """The "Default working directory" of Settings: a root, a cancelled dialog, a folder gone.

    The dialog opens in the flow of the settings, under the row of its
    button, and an Escape in it cancels it alone.
    """
    context, page, frames = _open_in_a_new_chat(browser, harness, owner=True)
    repo = str(harness.work_dir)
    doomed = str(inside_dir / "doomed")
    os.makedirs(doomed)
    try:
        _open_settings(page)
        # There always is a default folder: the button's list marks it, has no
        # entry for none and ends with the two ways to the folder dialog.
        _open_list(page, "#cfg-default-work-dir")
        rows = page.locator("#model-list .model-item")
        entries = [text.replace("\u200e", "") for text in rows.all_inner_texts()]
        assert page.locator("#model-list .model-item.active").get_attribute("title") == repo
        assert entries[-2:] == ["Choose ...", "New folder ..."]
        assert all(os.path.isabs(entry) for entry in entries[:-2]), entries

        # A file-system root is refused in the dialog, which stays open.
        rows.filter(has_text="Choose ...").click()
        page.wait_for_selector("#folder-picker:not([hidden])", timeout=15000)
        page.fill("#folder-picker .folder-picker-input", os.path.abspath(os.sep))
        page.click("#folder-picker .folder-picker-select")
        page.wait_for_function(
            "text => document.querySelector('#folder-picker .folder-picker-note')"
            ".textContent === text",
            arg=_ROOT_REFUSED,
        )
        # It lies in the settings, right under the row of its button,
        # and nothing in the page is modal.
        placed = page.evaluate(_SETTINGS_PICKER_JS)
        assert (placed["followsRow"], placed["position"], placed["modal"]) == (True, "static", 0)
        assert placed["row"]["bottom"] <= placed["picker"]["top"] + 1
        assert placed["panel"]["left"] <= placed["picker"]["left"]
        assert placed["picker"]["right"] <= placed["panel"]["right"]
        # Cancelled with an Escape in it, the dialog closes alone: the
        # sheet stays open, the button has the keyboard back and is as it
        # was, and the sheet has nothing to save.  The sheet opened again
        # asks the daemon for its settings: its answer is behind whatever
        # the page sent before.
        page.press("#folder-picker .folder-picker-input", "Escape")
        page.wait_for_selector("#folder-picker", state="hidden", timeout=15000)
        assert page.locator("#settings-panel.open").count() == 1
        assert page.evaluate("document.activeElement.id") == "cfg-default-work-dir"
        assert _shown(page, "#cfg-default-work-dir") == repo
        _close_settings(page)
        _open_settings(page)
        assert not _sent(frames, "saveConfig")

        # A folder that is gone when the sheet is saved: the daemon refuses it,
        # the page says so and every chat stays where it was.
        _pick_folder(page, "#cfg-default-work-dir", doomed)
        os.rmdir(doomed)
        _close_settings(page)
        refusal = f"That folder cannot be used as the working directory; keeping {repo}."
        page.wait_for_function(
            "text => document.getElementById('output').textContent.includes(text)",
            arg=refusal,
            timeout=15000,
        )
        assert [f["config"] for f in _sent(frames, "saveConfig")] == [{"work_dir": doomed}]
        assert harness.server._agent_server.work_dir == repo
        assert _header_folder(page) == repo
        _open_settings(page)
        assert _shown(page, "#cfg-default-work-dir") == repo
    finally:
        context.close()


def test_a_chats_model_is_its_own_pick_else_its_projects_else_the_default_of_settings(
    browser, harness,
):
    """The three levels, on the button under the text box and in what a prompt is sent with."""
    default, of_project, own = _models(harness)
    context, page, frames = _open_in_a_new_chat(browser, harness)
    try:
        # The project's default model is picked in its panel, in the list of
        # the picker under the text box, and stored by the daemon.
        project = _new_project(page, harness, "Runs on its model", model=of_project)
        assert project["settings"] == {"default_model": of_project}

        # A chat in no project that picked no model: the default of Settings.
        page.wait_for_function(_PILL_IS_JS, arg=default)
        assert _prompt_file(page, frames, "main-only.txt")["model"] == default

        # Put in the project, the chat is on the project's model at once.
        pick_in_strip(page, "chat-project", project["id"], typed="Runs on its model")
        page.wait_for_function(_PILL_IS_JS, arg=of_project)
        assert page.text_content(_PROJECT_LABEL) == "Runs on its model"
        sent = _prompt_file(page, frames, "feature.txt")
        assert (sent["model"], sent["projectId"]) == (of_project, project["id"])

        # A model picked under the text box is the chat's own and comes first.
        _pick_model(page, "#model-btn", own)
        page.wait_for_function(_PILL_IS_JS, arg=own)
        assert _prompt_file(page, frames, "untracked.txt")["model"] == own

        # The daemon runs the tab on the pick, and its default has not moved.
        tab_id = page.evaluate(_ACTIVE_TAB_JS)
        agent_server = harness.server._agent_server
        assert wait_for(lambda: agent_server.tab_registry.picks(tab_id)[1] == own)
        assert agent_server._default_model == default
    finally:
        context.close()


def test_two_chats_keep_their_models_and_the_one_without_a_pick_follows_a_new_default(
    browser, harness, settings_undone,
):
    """Tab switches and a reload keep each chat's model; Settings moves the chat with none."""
    default, own, new_default = _models(harness)
    context, page, frames = _open_page(browser, harness)
    try:
        picked = _new_chat(page)
        page.wait_for_function(_PILL_IS_JS, arg=default)
        _pick_model(page, "#model-btn", own)
        following = _new_chat(page)
        page.wait_for_function(_PILL_IS_JS, arg=default)
        for reloaded in (False, True):
            if reloaded:
                _reload(page, picked, following)
            _show_tab(page, picked)
            page.wait_for_function(_PILL_IS_JS, arg=own)
            _show_tab(page, following)
            page.wait_for_function(_PILL_IS_JS, arg=default)

        # The sheet's "Default model" names the default in use.  Its list is
        # the picker's, on screen under the button; Escape closes the list and
        # not the sheet.
        _open_settings(page)
        button = page.locator("#cfg-default-model")
        assert button.inner_text() == default
        box = _list_box_under(page, "#cfg-default-model")
        assert box["inside"] and box["below"] and box["rows"] > 2, box
        assert page.locator("#settings-panel.open").count() == 1

        # A model picked there is saved with the sheet and is the daemon's default.
        _pick_model(page, "#cfg-default-model", new_default)
        assert button.inner_text() == new_default
        _close_settings(page)
        assert wait_for(lambda: harness.server._agent_server._default_model == new_default)
        _wait_for_count(page, frames, "saveConfig", 0)
        assert [f["config"] for f in _sent(frames, "saveConfig")] == [
            {"default_model": new_default},
        ]

        # The chat that picked no model is on the new default; the other one stays.
        _show_tab(page, following)
        page.wait_for_function(_PILL_IS_JS, arg=new_default)
        _show_tab(page, picked)
        page.wait_for_function(_PILL_IS_JS, arg=own)
        # So is a chat opened now.
        _new_chat(page)
        page.wait_for_function(_PILL_IS_JS, arg=new_default)
    finally:
        try:
            context.close()
        finally:
            _save_settings(harness, default_model="")


def test_a_folder_picked_in_one_browser_is_the_chats_in_every_browser(
    browser, harness, inside_dir,  # noqa: F811
):
    """Two browsers on one daemon: the folder shows in the other and its prompts go with it."""
    repo = str(harness.work_dir)
    picked = str(inside_dir / "picked-elsewhere")
    os.makedirs(picked, exist_ok=True)
    with open(os.path.join(picked, "there.txt"), "w") as there:
        there.write("there\n")
    (context, page, _), (other_context, other, other_frames) = _open_two_pages(
        browser, harness, owner=True
    )
    try:
        chat = _same_chat_in(page, other)
        other.wait_for_function(_HEADER_FOLDER_IS_JS, arg=repo)
        assert picked not in other.eval_on_selector("#chat-workdir", _FOLDER_ENTRIES_JS)

        # Picked in one browser, the folder is the chat's in the other at once,
        # where a prompt goes out with it ...
        _set_work_dir(page, picked)
        other.wait_for_function(_HEADER_FOLDER_IS_JS, arg=picked)
        assert _prompt_file(other, other_frames, "there.txt")["workDir"] == picked
        # ... and where another chat, which is in the default, is offered it.
        _new_chat(other)
        other.wait_for_function(_HEADER_FOLDER_IS_JS, arg=repo)
        assert picked in other.eval_on_selector("#chat-workdir", _FOLDER_ENTRIES_JS)

        # Each browser has the folder from the daemon alone: after a reload too.
        for surface in (page, other):
            _reload(surface, chat)
            _show_tab(surface, chat)
            surface.wait_for_function(_HEADER_FOLDER_IS_JS, arg=picked)

        # The default picked again in the other browser: the chat has no
        # folder of its own any more, in either.
        _set_work_dir(other, repo)
        page.wait_for_function(_HEADER_FOLDER_IS_JS, arg=repo)
        assert harness.server._agent_server.tab_registry.picks(chat) == ("", "")
    finally:
        try:
            context.close()
        finally:
            other_context.close()


def test_a_model_picked_in_one_browser_is_the_chats_in_every_browser(browser, harness):
    """Two browsers on one daemon: the model shows in the other and its prompts go with it."""
    default, own, _ = _models(harness)
    (context, page, _), (other_context, other, other_frames) = _open_two_pages(browser, harness)
    try:
        chat = _same_chat_in(page, other)
        other.wait_for_function(_PILL_IS_JS, arg=default)

        _pick_model(page, "#model-btn", own)
        other.wait_for_function(_PILL_IS_JS, arg=own)
        assert _prompt_file(other, other_frames, "main-only.txt")["model"] == own

        for surface in (page, other):
            _reload(surface, chat)
            _show_tab(surface, chat)
            surface.wait_for_function(_PILL_IS_JS, arg=own)

        _pick_model(other, "#model-btn", default)
        page.wait_for_function(_PILL_IS_JS, arg=default)
        assert harness.server._agent_server.tab_registry.picks(chat) == ("", "")
    finally:
        try:
            context.close()
        finally:
            other_context.close()


def test_a_first_start_works_in_the_home_folder_which_the_strip_shows_selected(
    browser, tmp_path,
):
    """A daemon given no folder that has none stored: the home directory, in strip and sheet."""
    home = (tmp_path / "home").resolve()
    home.mkdir()
    kiss_home = tmp_path / "kiss-home"
    kiss_home.mkdir()
    # The Tips window a new installation opens would cover the page: opted out of.
    (kiss_home / "TIPS_DISABLED").write_text("test opt-out\n")
    # USERPROFILE is what the home directory is read from on Windows.
    env = {"HOME": str(home), "USERPROFILE": str(home), "KISS_WORKDIR": ""}
    daemon = start_remote_daemon(kiss_home, env=env)
    try:
        context, page, _ = _open_page(browser, SimpleNamespace(base_url=daemon.url))
        try:
            assert page.eval_on_selector("#chat-workdir", _FOLDER_ENTRIES_JS) == [
                str(home), "Choose ...",
            ]
            assert _header_folder(page) == str(home)
            _open_settings(page)
            assert _shown(page, "#cfg-default-work-dir") == str(home)
        finally:
            context.close()
    finally:
        daemon.stop()
