# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here

"""End-to-end tests of a ``saveProject`` that names what it changes (audit P264-5).

A page saves a project from its copy of it: the fields the user left
alone are sent as that copy has them.  The copy is older than the row
once another page, or another process, has saved the project and the
list that says so has not reached the page: the daemon replaced the row
with what it was sent, and the save handled second put back what the
first one had changed.  A save now names its changes (``changed``) and
the row keeps the rest as stored.

``test_projects.py`` covers the saves that name nothing (a new project,
a client that sends no ``changed``); ``webapp/test_projects_two_pages.py``
two real pages whose saves cross.
"""

from __future__ import annotations

import json
import subprocess
import sys
from typing import Any

import kiss.agents.sorcar.persistence as th
from kiss.core.user_config import load_config
from kiss.server.server import AgentServer
from kiss.tests.conftest import source_pinned_env
from kiss.tests.server.conftest import make_capturing_server
from kiss.tests.server.pause import Pause
from kiss.tests.server.test_projects import (
    _PAPER_KEY,
    _SAVES_SETTINGS,
    _WAIT_S,
    _command,
    _renames,
    _scratch_history,  # noqa: F401  (autouse fixture: a history database per test)
    _send,
)

_GEMINI_KEY = "g-project-0123456789abcdef"
_OPENAI_KEY = "sk-openai-project-0123456789abcdef"


def _listed(project_id: str) -> dict[str, Any]:
    """Project *project_id* as a page that has it listed sends it when nothing was edited.

    What ``media/projects.js`` puts in a save: the name, the description
    and what the project overrides, its API keys always an object.
    """
    project = th._get_project(project_id)
    assert project is not None
    settings = project["settings"]
    return {
        "id": project_id, "name": project["name"], "description": project["description"],
        "settings": settings | {"api_keys": dict(settings.get("api_keys", {}))},
    }


def _after(
    server: AgentServer, events: list[dict[str, Any]], project: dict[str, Any], **named: object,
) -> dict[str, Any]:
    """Save *project*, the request naming what *named* says (``changed``); return the stored row."""
    replies = _send(server, events, {"type": "saveProject", "project": project, **named})
    assert [reply["type"] for reply in replies] == ["projectSaved", "projects"], replies
    stored = th._get_project(replies[0]["id"])
    assert stored is not None
    return {key: stored[key] for key in ("name", "description", "settings")}


def test_two_pages_saving_one_project_keep_each_others_edit() -> None:
    """A rename and a budget saved from two copies of one listing are both stored, in any order.

    Neither page was told of the other's save before it sent its own:
    the save handled second wrote the name, or the budget, of the
    listing back.
    """
    server, events = make_capturing_server()
    budget = float(load_config()["max_budget"])
    for rename_first in (True, False):
        project_id = th._save_project("", "Draft", "", {"max_budget": budget + 5})
        listed = _listed(project_id)
        rename = (listed | {"name": "Final"}, ["name"])
        rebudget = (
            listed | {"settings": {"max_budget": budget + 7, "api_keys": {}}},
            ["settings.max_budget"],
        )
        saves = (rename, rebudget) if rename_first else (rebudget, rename)
        rows = [_after(server, events, project, changed=changed) for project, changed in saves]
        assert rows[-1] == {
            "name": "Final", "description": "", "settings": {"max_budget": budget + 7},
        }, f"the rename handled first: {rename_first}"


def test_a_save_writes_what_it_names_and_keeps_the_rest_as_stored() -> None:
    """Each kind of change a save names is written; what it sends and does not name is not."""
    server, events = make_capturing_server()
    config = load_config()
    budget = float(config["max_budget"])
    settings: dict[str, Any] = {
        "max_budget": budget + 5, "use_memory": not config["use_memory"], "victory_sound": False,
        "api_keys": {"ANTHROPIC_API_KEY": _PAPER_KEY, "GEMINI_API_KEY": _GEMINI_KEY},
    }
    project_id = th._save_project("", "Paper", "The draft", settings)
    row = {"name": "Paper", "description": "The draft", "settings": settings}
    # A page's copy from before all of that: nothing of it is to be written unnamed.
    older: dict[str, Any] = {
        "id": project_id, "name": "Old name", "description": "old", "settings": {"api_keys": {}},
    }

    assert _after(server, events, older, changed=[]) == row
    # An entry that names no field of a project names nothing: not the keys as a whole.
    junk = ["settings.api_keys", "settings", "api_keys", "pin", "settings.", 7, None, ["name"]]
    assert _after(server, events, older, changed=junk) == row

    row["description"] = "Final draft"
    assert _after(
        server, events, older | {"description": " Final draft "}, changed=["description"],
    ) == row
    row["name"] = "Thesis"
    assert _after(server, events, older | {"name": "Thesis"}, changed=["name"]) == row

    # One setting set; the box of the other shows the product's, and is not named.
    form = {"max_budget": budget + 9, "use_memory": config["use_memory"], "api_keys": {}}
    settings["max_budget"] = budget + 9
    assert _after(
        server, events, older | {"settings": form}, changed=["settings.max_budget"],
    ) == row
    # A setting the save names and does not carry is the project's no longer, and neither
    # is one it carries as the product has it.
    del form["max_budget"], settings["max_budget"], settings["use_memory"]
    assert _after(
        server, events, older | {"settings": form},
        changed=["settings.max_budget", "settings.use_memory"],
    ) == row
    # The one box there was for both chat sounds stands for each of the two the project does
    # not name.  A save that names one of the two has both stored in the box's place, the
    # other as the box said.  The one named here is the browser's again, so not carried:
    # with the box left in place it would read as the box says again.
    del settings["victory_sound"]
    settings["send_sound"] = False
    assert _after(
        server, events, older | {"settings": {"send_sound": False, "api_keys": {}}},
        changed=["settings.finish_sound"],
    ) == row
    # An older page still stores the box, and names it: a setting like any other.
    del settings["send_sound"]
    settings["victory_sound"] = True
    assert _after(
        server, events, older | {"settings": {"victory_sound": True, "api_keys": {}}},
        changed=["settings.victory_sound", "settings.send_sound"],
    ) == row
    # One of the two sounds set where the box says otherwise.
    del settings["victory_sound"]
    settings |= {"send_sound": False, "finish_sound": True}
    assert _after(
        server, events, older | {"settings": {"send_sound": False, "api_keys": {}}},
        changed=["settings.send_sound"],
    ) == row

    # A key replaced and a key added; the third, which the page does not have, stays.
    keys = {"GEMINI_API_KEY": f" {_GEMINI_KEY}-2 ", "OPENAI_API_KEY": _OPENAI_KEY}
    settings["api_keys"] |= {"GEMINI_API_KEY": f"{_GEMINI_KEY}-2", "OPENAI_API_KEY": _OPENAI_KEY}
    assert _after(
        server, events, older | {"settings": {"api_keys": keys}},
        changed=["api_keys.GEMINI_API_KEY", "api_keys.OPENAI_API_KEY"],
    ) == row
    # Every key emptied or not carried: the project has no keys of its own.
    del settings["api_keys"]
    emptied = {"GEMINI_API_KEY": "", "ANTHROPIC_API_KEY": " "}
    every_key = [f"api_keys.{name}_API_KEY" for name in ("GEMINI", "OPENAI", "ANTHROPIC")]
    assert _after(
        server, events, older | {"settings": {"api_keys": emptied}}, changed=every_key,
    ) == row
    # The first key of a project that has none.
    settings["api_keys"] = {"GEMINI_API_KEY": _GEMINI_KEY}
    assert _after(
        server, events, older | {"settings": {"api_keys": {"GEMINI_API_KEY": _GEMINI_KEY}}},
        changed=["api_keys.GEMINI_API_KEY"],
    ) == row

    # A save that carries no settings writes none, whatever it names.
    row["name"] = "Renamed"
    renamed = {"id": project_id, "name": "Renamed", "description": "not named"}
    assert _after(server, events, renamed, changed=["name", "settings.send_sound"]) == row


def test_a_save_that_names_nothing_to_keep_replaces_the_project_as_before() -> None:
    """Without a list of its changes a save replaces name, description and settings; a new
    project is made of all it is sent."""
    server, events = make_capturing_server()
    budget = float(load_config()["max_budget"])
    project_id = th._save_project(
        "", "Paper", "The draft", {"max_budget": budget + 5, "use_memory": False},
    )
    whole = {
        "id": project_id, "name": "Whole", "description": "",
        "settings": {"max_budget": budget + 3, "api_keys": {}},
    }
    row = {"name": "Whole", "description": "", "settings": {"max_budget": budget + 3}}
    assert _after(server, events, whole) == row
    # Anything but a list is no list of changes.
    for changed in ("name", {"name": True}, None, 1):
        th._save_project(project_id, "Paper", "The draft", {"use_memory": False})
        assert _after(server, events, whole, changed=changed) == row, changed
    # A new project has nothing to keep.
    del whole["id"]
    assert _after(server, events, whole, changed=[]) == row
    assert len(th._list_projects()) == 2


def test_a_save_keeps_what_another_process_saved_as_it_ran() -> None:
    """What a save does not name is the row's when it writes, not when the daemon read it.

    The daemon's lock orders its own project commands, not a second
    process on the same history: the settings that process saved while
    the rename was on its way stay.
    """
    server = AgentServer()
    budget = float(load_config()["max_budget"])
    older, newer = {"max_budget": budget + 5}, {"max_budget": budget + 7}
    project_id = th._save_project("", "Paper", "", older)
    rename = {
        "type": "saveProject", "changed": ["name"],
        "project": _listed(project_id) | {"name": "Renamed"},
    }
    renamer = _command(server, rename)
    with Pause(th._save_project.__code__, _renames) as held:
        renamer.start()
        assert held.paused.wait(_WAIT_S), "the rename never reached its write"
        subprocess.run(
            [sys.executable, "-c", _SAVES_SETTINGS, project_id, json.dumps(newer)],
            env=source_pinned_env(KISS_HOME=str(th._KISS_DIR)), check=True, timeout=_WAIT_S,
        )
    renamer.join(_WAIT_S)
    assert not renamer.is_alive()
    project = th._get_project(project_id)
    assert project is not None
    assert (project["name"], project["settings"]) == ("Renamed", newer)


def test_a_project_deleted_under_a_save_that_names_its_changes_is_refused() -> None:
    """A save whose project another process deletes before it writes makes no project anew."""
    server, events = make_capturing_server()
    project_id = th._save_project("", "Paper", "", {})
    rename = {
        "type": "saveProject", "requestId": "r1", "changed": ["name"],
        "project": _listed(project_id) | {"name": "Renamed"},
    }
    saver = _command(server, rename)
    with Pause(th._save_project.__code__, _renames) as held:
        saver.start()
        assert held.paused.wait(_WAIT_S), "the save never reached its write"
        assert th._delete_project(project_id)
    saver.join(_WAIT_S)
    assert not saver.is_alive()
    assert events == [{
        "type": "projectError", "id": project_id, "requestId": "r1",
        "text": "This project no longer exists."}]
    assert th._list_projects() == []
