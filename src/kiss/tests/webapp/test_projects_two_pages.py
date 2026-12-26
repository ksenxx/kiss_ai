# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here

"""Two Projects pages of one daemon that save one project at the same time (audit P264-5).

Each page sends the fields its user left alone as it has the project
listed.  A page whose Save is pressed before the list of the other
page's save reaches it sends them as they were: the daemon stored the
project as the save it handled second had it, and the other page's
edit, saved and answered, was gone.

Real ``RemoteAccessServer`` + two headless Chromium pages; the saves
cross for sure, because the test holds the lock the daemon stores a
project under while both are pressed, so neither page is sent a list
before its own save is on its way.  Where the order of the two counts,
the save handled first is held between its write and its list
(``Pause``) while the other is pressed.  ``test/projectsPage.test.js``
covers what a save names as changed, ``server/test_project_save_changed.py``
what the daemon writes of it.
"""

from __future__ import annotations

from kiss.server.commands import _PROJECTS_PUBLISH_LOCK, _CommandsMixin
from kiss.tests.server.pause import Pause, any_call
from kiss.tests.server.test_explorer_scm_commands import (
    harness,  # noqa: F401  (module fixture used by param name)
)
from kiss.tests.webapp.test_projects_page import (
    _LISTED_JS,
    _PANEL_ID_JS,
    _open_page,
    _open_projects,
    _open_settings,
    _save_new_project,
    _unfold,
    _wait_for_stored_settings,
)
from kiss.tests.webapp.test_workspace_sections import (
    browser,  # noqa: F401  (module fixture used by param name)
)

# What the panel `panel` (a selector) shows: its name, its budget and its "Use memory" box.
_SHOWN_JS = """(panel) => {
  const field = selector => document.querySelector(panel + ' ' + selector);
  return [
    field('.project-name').value,
    field('.project-max-budget').value,
    field('input[data-setting="use_memory"]').checked,
  ];
}"""
_SHOWS_JS = f"([panel, shown]) => JSON.stringify(({_SHOWN_JS})(panel)) === JSON.stringify(shown)"
# Whether the panel `panel` (a selector) shows `text` as its project's description.
_DESCRIBED_JS = (
    "([panel, text]) => document.querySelector(panel + ' .project-description').value === text"
)
_WAIT_S = 30


def test_two_pages_that_save_one_project_at_once_keep_each_others_edit(
    browser, harness,  # noqa: F811
):
    """A rename on one page and a setting on the other, saved at once, are both stored and shown."""
    contexts = []
    try:
        pages = []
        for _ in range(2):
            context, page = _open_page(browser, harness, viewport={"width": 1400, "height": 900})
            contexts.append(context)
            pages.append(page)
        first, second = pages
        _save_new_project(first, "Crossing saves")
        for page in pages:
            _open_projects(page)
            page.wait_for_function(_LISTED_JS, arg="Crossing saves")
        project_id = first.evaluate(_PANEL_ID_JS, "Crossing saves")
        panel = f'.project-panel[data-project-id="{project_id}"]'

        # A rename and a budget: a text of the project and a setting of it.
        first.fill(f"{panel} .project-name", "Renamed")
        second.fill(f"{panel} .project-max-budget", "22")
        with _PROJECTS_PUBLISH_LOCK:
            first.click(f"{panel} .project-save")
            second.click(f"{panel} .project-save")
        _wait_for_stored_settings(harness, "Renamed", {"max_budget": 22})
        for page in pages:
            page.wait_for_function(_SHOWS_JS, arg=[panel, ["Renamed", "22", True]])

        # Two settings: the page that sets one does not put the other back.
        first.uncheck(f'{panel} input[data-setting="use_memory"]')
        second.fill(f"{panel} .project-max-budget", "33")
        with _PROJECTS_PUBLISH_LOCK:
            second.click(f"{panel} .project-save")
            first.click(f"{panel} .project-save")
        settings = {"max_budget": 33, "use_memory": False}
        _wait_for_stored_settings(harness, "Renamed", settings)
        for page in pages:
            page.wait_for_function(_SHOWS_JS, arg=[panel, ["Renamed", "33", False]])

        # A choice of the project's that is this browser's as well: the second browser
        # plays at 60%, and gives the project the volume the first one plays at anyway.
        # A page leaves such a choice out of what it sends, without its user's doing.
        volume = f'{panel} [data-setting="sound_volume"]'
        _open_settings(second)
        second.click("#sounds-toggle")
        second.fill("#cfg-sounds-volume", "60")
        second.click("#settings-panel-close")
        _unfold(second, panel, "Sounds")
        assert second.input_value(volume) == "60"
        second.fill(volume, "100")
        second.fill(f"{panel} .project-description", "At full volume")
        second.click(f"{panel} .project-save")
        _wait_for_stored_settings(harness, "Renamed", settings | {"sound_volume": 100})
        first.wait_for_function(_DESCRIBED_JS, arg=[panel, "At full volume"])
        # The second page turns the project down, and the first is renamed before the list
        # that says so is sent: the rename does not take the volume from the project.
        second.fill(volume, "40")
        first.fill(f"{panel} .project-name", "Final")
        with Pause(_CommandsMixin._publish_projects.__code__, any_call) as stored:
            second.click(f"{panel} .project-save")
            assert stored.paused.wait(_WAIT_S), "the volume's save was never written"
            first.click(f"{panel} .project-save")
        _wait_for_stored_settings(harness, "Final", settings | {"sound_volume": 40})
        for page in pages:
            page.wait_for_function(_SHOWS_JS, arg=[panel, ["Final", "33", False]])
    finally:
        for context in contexts:
            context.close()
