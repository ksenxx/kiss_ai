# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here

"""End-to-end tests for projects: storage, commands, history page and run-time settings.

A project is a row of ``history.db``'s ``projects`` table and a chat is
in at most one (``chat_summaries.project_id``).  The tests send the real
commands to an ``AgentServer`` whose broadcasts are captured, on a
scratch database.  For the settings a task of a project runs with, real
runs go through ``_cmd_run`` with an agent whose ``run`` records what
the runner started it with (and what a real shell command of it finds
in its environment) instead of calling a model; a project's own
Anthropic key is what makes the run's model available, so no key of the
environment is needed.
"""

from __future__ import annotations

import _thread
import json
import os
import sqlite3
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from types import CodeType, FrameType
from typing import Any

import pytest

import kiss.agents.sorcar.persistence as th
from kiss.agents.sorcar import projects, sea_commands
from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.chrome_bridge import CONFIG_FILE_NAME, ChromeBridge, extension_dir
from kiss.agents.sorcar.machines import HISTORY_MAX_PAGE, HISTORY_PAGE
from kiss.agents.sorcar.useful_tools import UsefulTools
from kiss.core import config as config_module
from kiss.core import user_context
from kiss.core.config import DEFAULT_CONFIG
from kiss.core.kiss_agent import KISSAgent
from kiss.core.models.model import environ_without
from kiss.core.models.model_info import get_available_models
from kiss.core.secret_redaction import StreamRedactor, redact_secrets
from kiss.core.user_config import API_KEY_ENV_VARS, get_current_api_keys, load_config, save_config
from kiss.core.utils import finish
from kiss.server import agent_state, commands
from kiss.server.agent_state import AgentState
from kiss.server.autocomplete import ranked_function_calling_models
from kiss.server.commands import _PROJECTS_PUBLISH_LOCK
from kiss.server.server import AgentServer
from kiss.server.task_runner import inject_keyboard_interrupt
from kiss.server.web_server import WebPrinter
from kiss.tests.conftest import join_orphan_sweeps, source_pinned_env, wait_for
from kiss.tests.core.models.anthropic_sse_harness import ScriptedAnthropicServer
from kiss.tests.persistence_helpers import keep_leftover_worker, retire_when_drained
from kiss.tests.server.conftest import (
    join_run_workers,
    make_capturing_server,
    redirect_persistence,
    restore_persistence,
)
from kiss.tests.server.parallel_agent_harness import CapturePrinter
from kiss.tests.server.pause import Pause, Pauses, any_call, noted
from kiss.tests.server.two_client_harness import Client, TwoClientHarness

_PAPER_KEY = "sk-ant-paper-0123456789abcdef"
_THESIS_KEY = "sk-ant-thesis-0123456789abcdef"
# Characters 8 to 12 of the key in the command's environment ("paper",
# "thesi"): enough to tell the keys apart, and no secret to redact.
_KEY_PROBE = "printenv ANTHROPIC_API_KEY | cut -c8-12"
_WAIT_S = 60.0
# The command threads the running test started, and what they raised:
# joined, and failed on, before its history database is put back.
_THREADS: list[threading.Thread] = []
_ERRORS: list[BaseException] = []
# The threads alive before the running test: a run's worker not among them
# is the test's (``join_run_workers``).
_EARLIER: set[threading.Thread] = set()


def _join_threads() -> list[threading.Thread]:
    """Join every started thread of :data:`_THREADS` within one deadline; return those alive."""
    deadline = time.monotonic() + _WAIT_S
    for thread in _THREADS:
        if thread.ident is not None:
            thread.join(max(0.0, deadline - time.monotonic()))
    return [thread for thread in _THREADS if thread.is_alive()]


@pytest.fixture(autouse=True)
def _scratch_history(tmp_path: Path) -> Iterator[None]:
    """Run each test on a history database of its own; its threads end before it is put back.

    A thread that outlives its join is kept as a leftover worker, and the
    database is put back only once it has ended (``retire_when_drained``).
    """
    saved = redirect_persistence(tmp_path)
    _EARLIER.clear()
    _EARLIER.update(threading.enumerate())
    yield
    try:
        join_run_workers(_EARLIER, _WAIT_S)
    finally:
        alive = _join_threads()
        for thread in alive:
            keep_leftover_worker(thread)
        errors = list(_ERRORS)
        _THREADS.clear()
        _ERRORS.clear()
        th._close_thread_db()
        retire_when_drained(partial(restore_persistence, saved))
    assert not alive, f"threads of the test still running: {alive}"
    assert not errors, f"commands of the test failed: {errors!r}"


def _send(server: AgentServer, events: list[dict[str, Any]], cmd: dict[str, Any]) -> list[dict]:
    """Send *cmd* to *server* and return the events it broadcast."""
    events.clear()
    server._handle_command(cmd)
    return list(events)


def _product_form() -> dict[str, Any]:
    """The settings form of a new project: every field holds the product's setting."""
    config = load_config()
    return {key: config[projects.product_key(key)] for key in projects.CONFIG_KEYS} | {
        "api_keys": dict(get_current_api_keys()),
    }


def _stored(server: AgentServer, events: list[dict[str, Any]], settings: object) -> dict[str, Any]:
    """Save a new project with *settings* and return what was stored of them."""
    saved = _send(server, events, {"type": "saveProject", "project": {
        "name": "Probe", "settings": settings,
    }})[0]
    project = th._get_project(saved["id"])
    assert project is not None
    return dict(project["settings"])


def _live(text: str) -> list[str]:
    """Return what the tool panel shows of *text* while the command that printed it runs on."""
    shown: list[str] = []
    StreamRedactor(shown.append).feed(text)
    return shown


def test_a_project_is_saved_listed_pinned_and_deleted() -> None:
    server, events = make_capturing_server()
    config = load_config()
    form = _product_form()
    # A project needs a name; the refusal goes to the panel that asked.
    assert _send(server, events, {"type": "saveProject", "connId": "c1", "requestId": "r0",
                                  "project": {"name": "  ", "settings": form}}) == [
        {"type": "projectError", "id": "", "requestId": "r0", "connId": "c1",
         "text": "A project needs a name."}]
    assert _send(server, events, {"type": "saveProject", "project": "junk"})[0]["type"] == (
        "projectError")
    assert th._list_projects() == []

    os.chmod(th._DB_PATH, 0o644)  # a database other accounts can read
    own = {"max_budget": config["max_budget"] + 5, "use_memory": not config["use_memory"],
           "default_work_dir": "/srv/paper", "api_keys": {"ANTHROPIC_API_KEY": _PAPER_KEY}}
    saved, listed = _send(server, events, {
        "type": "saveProject", "connId": "c1", "requestId": "r1",
        "project": {"name": "  Paper  ", "description": " The draft ", "isPinned": True,
                    "settings": form | own | {"api_keys": form["api_keys"] | own["api_keys"]}},
    })
    project_id = saved["id"]
    assert saved == {"type": "projectSaved", "id": project_id, "requestId": "r1", "connId": "c1"}
    # Every page gets the list; the chats' projects travel with getProjects only.
    assert set(listed) == {"type", "projects"}
    (project,) = listed["projects"]
    assert (project["id"], project["name"], project["description"], project["isPinned"]) == (
        project_id, "Paper", "The draft", True)
    assert project["settings"] == own
    assert project["createdAt"] == project["updatedAt"] > 0
    # Its key is a secret of tool output from now on, and of its saver's own:
    # the end of live output that may begin it waits.
    assert redact_secrets(f"key={_PAPER_KEY}") == "key=ANTHROPIC_API_KEY"
    assert _live(f"key={_PAPER_KEY[:9]}") == ["key="]
    # The database that holds the key is its owner's alone, like the key
    # store, sidecars included (Windows has no such modes).  The branch of
    # persistence._make_db_private for a file it cannot chmod (a sidecar
    # that is not there, a file of another account) needs a database that
    # is not in WAL mode or a second account: no test reaches it.
    if sys.platform != "win32":
        assert [stat.S_IMODE(os.stat(f"{th._DB_PATH}{suffix}").st_mode)
                for suffix in ("", "-wal", "-shm")] == [0o600] * 3

    # A save without settings (a rename) keeps them, and the pin.
    saved, listed = _send(server, events, {"type": "saveProject", "requestId": "r2", "project": {
        "id": project_id, "name": "Paper v2", "description": 7}})
    assert saved == {"type": "projectSaved", "id": project_id, "requestId": "r2"}
    (project,) = listed["projects"]
    assert (project["name"], project["description"], project["isPinned"], project["settings"]) == (
        "Paper v2", "", True, own)
    # A form that holds the product's settings again stores nothing.
    _send(server, events, {"type": "saveProject", "project": {
        "id": project_id, "name": "x" * 500, "description": "y" * 5000, "isPinned": False,
        "settings": form}})
    project = th._get_project(project_id)
    assert project is not None and project["settings"] == {} and project["isPinned"] is False
    assert (len(project["name"]), len(project["description"])) == (
        projects.NAME_MAX, projects.DESCRIPTION_MAX)
    assert _send(server, events, {"type": "saveProject", "requestId": "r3", "project": {
        "id": "gone", "name": "Ghost"}}) == [{
            "type": "projectError", "id": "gone", "requestId": "r3",
            "text": "This project no longer exists."}]

    pinned = _send(server, events, {"type": "setProjectPinned", "projectId": project_id,
                                    "pinned": True})
    assert [(e["type"], e["projects"][0]["isPinned"]) for e in pinned] == [("projects", True)]
    assert _send(server, events, {"type": "setProjectPinned", "projectId": "gone",
                                  "pinned": True}) == []
    assert _send(server, events, {"type": "deleteProject", "projectId": project_id}) == [
        {"type": "projects", "projects": []}]
    assert _send(server, events, {"type": "deleteProject", "projectId": project_id}) == []
    # A new project saved without settings overrides nothing.
    _, listed = _send(server, events, {"type": "saveProject", "project": {"name": "Bare"}})
    assert [project["settings"] for project in listed["projects"]] == [{}]


def test_a_project_stays_its_creators_whoever_saves_it() -> None:
    """``projects.user`` is written once; a deleted project is nobody's any more."""
    ann, bob = "ann@example.org", "bob@example.org"
    thesis = th._save_project("", "Thesis", "", {}, user=ann)
    old = th._save_project("", "From before creators", "", {})
    # Whoever saves it afterwards, a project is still its creator's.
    assert th._save_project(thesis, "Thesis v2", "", None, user=bob) == thesis
    assert th._project_owners([thesis, old, "", "gone"]) == {thesis: ann, old: ""}
    assert th._project_owners([]) == {}
    _, chat_id = th._add_task("chapter one", extra={"user": ann})
    _, other_chat = th._add_task("notes", extra={"user": ann})
    th._set_chat_project(chat_id, thesis)
    th._set_chat_project(other_chat, old)
    assert th._chat_projects(chat_ids=[chat_id, "no-such-chat"]) == {chat_id: thesis}
    assert th._chat_projects(chat_ids=[]) == {}
    assert th._delete_project(thesis)
    assert th._project_owners([thesis]) == {}


def _note_redacted(seen: list[str], text: str) -> None:
    """Record *text* as tool output would show it at this moment."""
    seen.append(redact_secrets(text))


def test_a_projects_key_is_a_secret_of_tool_output_before_its_row_is_written() -> None:
    server, events = make_capturing_server()
    # A key no other test saves: only this save can have made it a secret.
    key = "sk-ant-at-write-0123456789abcdef"
    # A trigger of the connection the save writes through reads the row
    # as it goes in: what a running task would get from the database then.
    at_write: list[str] = []
    db = th._get_db()
    db.create_function("note_redacted", 1, partial(_note_redacted, at_write))
    db.execute(
        "CREATE TEMP TRIGGER note_new_project AFTER INSERT ON projects "
        "BEGIN SELECT note_redacted(NEW.settings); END",
    )
    assert _stored(server, events, {"api_keys": {"ANTHROPIC_API_KEY": key}}) == {
        "api_keys": {"ANTHROPIC_API_KEY": key}}
    assert at_write == ['{"api_keys": {"ANTHROPIC_API_KEY": "ANTHROPIC_API_KEY"}}']


def test_live_output_waits_for_the_keys_of_the_runners_own_projects_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every project's key is replaced in anybody's tool output where it stands whole.  The
    end of live output, held back while it may begin a secret, waits only for the keys of
    the runner's own projects: held back for another user's, it would tell the runner how
    that key begins, a guess at a time."""
    # An owner for whom no other test of this process has added a key.
    monkeypatch.setenv("KISS_HOME", str(tmp_path / "home"))
    ann, bob = "ann@example.org", "bob@example.org"
    keys = {"": "owners-key-0123456789", ann: "anns-key-0123456789", bob: "bobs-key-0123456789"}
    for user, key in keys.items():
        th._save_project("", "Paper", "", {"api_keys": {"ANTHROPIC_API_KEY": key}}, user=user)
    guesses = [f"guess={key[:9]}" for key in keys.values()]
    whole = " ".join(keys.values())
    replaced = " ".join(["ANTHROPIC_API_KEY"] * 3)
    with user_context.use(user_context.UserContext(ann, tmp_path / "ann", tmp_path / "ann-home")):
        projects.register_secrets()  # the first thing a run does
        assert [_live(guess) for guess in guesses] == [[guesses[0]], ["guess="], [guesses[2]]]
        assert redact_secrets(whole) == replaced
    projects.register_secrets()
    assert [_live(guess) for guess in guesses] == [["guess="], [guesses[1]], [guesses[2]]]
    assert redact_secrets(whole) == replaced


def test_only_what_differs_from_the_products_settings_is_stored(tmp_path: Path) -> None:
    server, events = make_capturing_server()
    config = load_config()
    assert _stored(server, events, _product_form()) == {}
    # Values of the wrong type, unknown keys and empty texts are dropped.
    assert _stored(server, events, {
        "max_budget": "12", "use_memory": "yes", "compaction": 1, "default_work_dir": 7,
        "unknown": True, "victory_sound": "loud", "send_sound": 1, "finish_sound": "off",
        "send_sound_choice": "Bell!", "finish_sound_choice": 7, "sound_volume": "50",
        "notify_finished": "yes", "notify_question": 1, "notify_desktop": None,
        "api_keys": {"NOT_A_KEY": "x" * 20, "ANTHROPIC_API_KEY": 5, "GEMINI_API_KEY": "   "},
    }) == {}
    junk_forms: tuple[object, ...] = (
        "nope", None, {"max_budget": float("inf")}, {"max_budget": True},
        {"max_budget": 10**400}, {"default_work_dir": "   "}, {"api_keys": []},
        {"send_sound_choice": ""}, {"finish_sound_choice": "x" * 33},
        {"sound_volume": 101}, {"sound_volume": -1}, {"sound_volume": True},
        {"sound_volume": 50.5})
    for junk in junk_forms:
        assert _stored(server, events, junk) == {}
    assert _stored(server, events, {
        "max_budget": int(config["max_budget"]) + 1, "finish_sound": False,
        "default_work_dir": "  /srv/x  ", "chrome_bridge": not config["chrome_bridge"],
        "api_keys": {"GEMINI_API_KEY": "  gm-project-key-000001  "},
    }) == {
        "max_budget": float(int(config["max_budget"]) + 1), "finish_sound": False,
        "default_work_dir": "/srv/x", "chrome_bridge": not config["chrome_bridge"],
        "api_keys": {"GEMINI_API_KEY": "gm-project-key-000001"},
    }
    # The chat sounds are the page's to read, each kept as sent: one
    # sound alone, both, and the one box there was for both (which a
    # page not reloaded since still sends), beside a sound's own or not.
    # So are the clip of each sound, how loud the sounds are, and what
    # the chats of the project notify of.
    page_forms: tuple[dict[str, object], ...] = (
        {"send_sound": True}, {"send_sound": False, "finish_sound": True},
        {"victory_sound": False}, {"victory_sound": True, "finish_sound": False},
        {"send_sound_choice": "pop", "finish_sound_choice": "glass", "sound_volume": 0},
        {"sound_volume": 100, "notify_finished": False, "notify_question": True},
        {"notify_desktop": True})
    for preferences in page_forms:
        assert _stored(server, events, preferences) == preferences
    # A project's default folder and models stand against the product's
    # default working directory (the one in use), default model and
    # refusal fallback model: the same is not stored, however the
    # settings file spaces the product's (a hand-edited one may).
    _send(server, events, {"type": "setWorkDir", "workDir": str(tmp_path)})
    save_config({"default_model": "model-usual", "refusal_fallback_model": " model-fallback "})
    assert _stored(server, events, {
        "default_work_dir": str(tmp_path), "default_model": "model-usual",
        "refusal_fallback_model": "model-fallback"}) == {}
    own = {"default_work_dir": "/srv/paper", "default_model": "model-paper",
           "refusal_fallback_model": "model-paper-fallback"}
    assert _stored(server, events, own) == own
    # A run of the project reads the fallback model from its ``Config`` overlay.
    assert projects.overlay_fields(own | {"summaries": "no"}) == {
        "refusal_fallback_model": "model-paper-fallback"}
    # Over the configuration, they are where a chat of the project starts
    # and the model it runs on.
    defaults = projects.config_with(load_config(), own)
    assert (defaults["work_dir"], defaults["default_model"]) == ("/srv/paper", "model-paper")
    assert "default_work_dir" not in defaults


def _handle(server: AgentServer, cmd: dict[str, Any]) -> None:
    """Thread body: have *server* handle *cmd*, then close the thread's database connection.

    What it raises is kept in :data:`_ERRORS`, for the test's fixture to fail on.
    """
    try:
        server._handle_command(cmd)
    except BaseException as exc:
        _ERRORS.append(exc)
    finally:
        th._close_thread_db()


def _command(server: AgentServer, cmd: dict[str, Any]) -> threading.Thread:
    """A thread, not started, that has *server* handle *cmd*; the test's fixture joins it."""
    thread = threading.Thread(target=_handle, args=(server, cmd), daemon=True)
    _THREADS.append(thread)
    return thread


def send_past(
    server: AgentServer, held: Pause, first: dict[str, Any], second: dict[str, Any],
) -> None:
    """Send *second* while *first* is held where *held* pauses it, then let both finish.

    *first* is let go once *second* has finished or found the projects'
    publication lock held.
    """
    threads = [_command(server, cmd) for cmd in (first, second)]
    with _projects_lock_noting_waiters() as lock:
        with held:
            threads[0].start()
            assert held.paused.wait(_WAIT_S), "the first command never reached its pause"
            threads[1].start()
            assert wait_for(partial(_waited_for, lock, threads[1]), _WAIT_S), (
                "the second command never reached the projects' lock")
        for thread in threads:
            thread.join(_WAIT_S)
    assert not any(thread.is_alive() for thread in threads)
    assert not held.expired, "the first command's hold ended on its own"


# typeshed marks ``RLock`` final; CPython's type is subclassable.
class _LockNotingWaiters(_thread.RLock):  # type: ignore[misc]
    """A reentrant lock that notes each thread that found it held by another one."""

    def __init__(self) -> None:
        super().__init__()
        self.waiters: list[threading.Thread] = []

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        """Take the lock as ``RLock.acquire`` does, noting the caller when it is held."""
        if super().acquire(blocking=False):
            return True
        self.waiters.append(threading.current_thread())
        return blocking and super().acquire(True, timeout)

    def __enter__(self, blocking: bool = True, timeout: float = -1) -> bool:
        return self.acquire(blocking, timeout)


@contextmanager
def _projects_lock_noting_waiters() -> Iterator[_LockNotingWaiters]:
    """Have the server take a :class:`_LockNotingWaiters` as the projects' publication lock."""
    lock = _LockNotingWaiters()
    commands._PROJECTS_PUBLISH_LOCK = lock
    try:
        yield lock
    finally:
        commands._PROJECTS_PUBLISH_LOCK = _PROJECTS_PUBLISH_LOCK


def _waited_for(lock: _LockNotingWaiters, thread: threading.Thread) -> bool:
    """Whether *thread* found *lock* held, or has ended."""
    return thread in lock.waiters or not thread.is_alive()


def _projects_shown(frames: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """The projects and the chats' projects a page shows after *frames*, as main.js applies them.

    A ``projects`` event replaces the list, and the chats' projects when
    it carries them; a chat of a project no longer listed is in none.
    """
    listed: list[dict[str, Any]] = []
    of_chats: dict[str, str] = {}
    for frame in frames:
        if frame["type"] == "projects":
            listed = frame["projects"]
            ids = {project["id"] for project in listed}
            of_chats = {
                chat: project for chat, project in frame.get("chatProjects", of_chats).items()
                if project in ids
            }
        elif frame["type"] == "chatProject":
            of_chats[frame["chatId"]] = frame["projectId"]
    return listed, of_chats


def _marked(project: dict[str, Any]) -> dict[str, Any]:
    """*project* as a ``projects`` event shows it to the machine's owner, who made it."""
    return {
        **project, "owner": "", "access": "owner", "sharedBy": "", "sharedWith": 0,
        "sharedAll": False, "sharedGroups": [],
    }


def _listed() -> list[dict[str, Any]]:
    """The stored projects as a ``projects`` event lists them for the machine's owner."""
    return [_marked(project) for project in th._list_projects()]


def _reply_to_reader(entered: dict[str, Any]) -> bool:
    """Whether the ``_broadcast_to_conn`` just entered sends to the connection ``reader``."""
    return bool(entered["conn_id"] == "reader")


def test_a_project_list_read_before_a_change_is_not_sent_after_it() -> None:
    """A ``getProjects`` reply held between its read and its send does not overtake a change.

    The page replaces what it shows with every list it is sent: a list
    read before a save, a pin, a chat's move or a delete and sent after
    the change's own event was the page's last word, and a stale one.
    """
    server, events = make_capturing_server()
    project_id = th._save_project("", "Old name", "", {})
    _, chat = th._add_task("a chat for the project")
    changes: list[dict[str, Any]] = [
        {"type": "saveProject", "project": {"id": project_id, "name": "New name"}},
        {"type": "setProjectPinned", "projectId": project_id, "pinned": True},
        {"type": "setChatProject", "chatId": chat, "projectId": project_id},
        {"type": "deleteProject", "projectId": project_id},
    ]
    for change in changes:
        events.clear()
        held = Pause(AgentServer._broadcast_to_conn.__code__, _reply_to_reader)
        send_past(server, held, {"type": "getProjects", "connId": "reader"}, change)
        assert _projects_shown(events) == (_listed(), th._chat_projects()), change
    assert th._list_projects() == []


def _renames(entered: dict[str, Any]) -> bool:
    """Whether the ``_save_project`` just entered writes the name ``Renamed``."""
    return bool(entered["name"] == "Renamed")


def test_a_rename_does_not_undo_settings_saved_meanwhile() -> None:
    """A save without settings keeps the stored ones, also those another page saves as it runs.

    The rename read the settings to keep and wrote them back with the
    name: settings another page saved in between were replaced by the
    older ones, an older budget or API key back in force.
    """
    server, events = make_capturing_server()
    budget = load_config()["max_budget"]
    older, newer = {"max_budget": float(budget + 5)}, {"max_budget": float(budget + 7)}
    project_id = th._save_project("", "Paper", "", older)
    rename = {"type": "saveProject", "project": {"id": project_id, "name": "Renamed"}}
    resave = {"type": "saveProject", "project": {
        "id": project_id, "name": "Paper", "settings": _product_form() | newer}}
    send_past(server, Pause(th._save_project.__code__, _renames), rename, resave)
    assert [event["type"] for event in events].count("projectSaved") == 2
    project = th._get_project(project_id)
    assert project is not None and project["settings"] == newer


# A second process on the history of its KISS_HOME (another daemon, a command
# of a terminal) saving a project's settings: the project's id and the
# settings as JSON are its arguments.
_SAVES_SETTINGS = """
import json
import sys

from kiss.agents.sorcar import persistence

persistence._save_project(sys.argv[1], "Paper", "", json.loads(sys.argv[2]))
persistence._close_thread_db()
"""


def test_a_rename_does_not_undo_settings_another_process_saved_meanwhile() -> None:
    """A save without settings does not write them: those another process saves as it runs stay.

    The daemon's lock orders its own project commands, not a second
    process on the same history.  The rename read the settings to keep
    and wrote them back with the name, over the ones that process had
    saved since: the older budget was back in force.
    """
    server = AgentServer()
    budget = load_config()["max_budget"]
    older, newer = {"max_budget": float(budget + 5)}, {"max_budget": float(budget + 7)}
    project_id = th._save_project("", "Paper", "", older)
    rename = {"type": "saveProject", "project": {"id": project_id, "name": "Renamed"}}
    renamer = _command(server, rename)
    with Pause(th._save_project.__code__, _renames) as held:
        renamer.start()
        assert held.paused.wait(_WAIT_S), "the rename never reached its write"
        subprocess.run(
            [sys.executable, "-c", _SAVES_SETTINGS, project_id, json.dumps(newer)],
            env=source_pinned_env(KISS_HOME=str(th._KISS_DIR)), check=True, timeout=_WAIT_S,
        )
        # The other process's save is in, and the rename still on its way.
        project = th._get_project(project_id)
        assert project is not None
        assert (project["name"], project["settings"]) == ("Paper", newer)
    renamer.join(_WAIT_S)
    assert not renamer.is_alive()
    project = th._get_project(project_id)
    assert project is not None
    assert (project["name"], project["settings"]) == ("Renamed", newer)


def test_a_project_deleted_under_a_save_is_refused() -> None:
    """A save whose project is deleted between its read and its write writes nothing.

    Deleted in the database, as another process does: the daemon's own
    commands wait for the save.
    """
    server, events = make_capturing_server()
    project_id = th._save_project("", "Paper", "", {})
    rename = {"type": "saveProject", "requestId": "r1", "project": {
        "id": project_id, "name": "Renamed"}}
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


def _deletes_project(deleted: list[str], entered: dict[str, Any]) -> bool:
    """Delete the project whose creator is asked for, on the asking thread; never hold it."""
    (project_id,) = entered["project_ids"]
    assert th._delete_project(project_id)
    deleted.append(project_id)
    return False


def test_a_project_deleted_while_a_run_reads_it_overrides_nothing() -> None:
    """A run's settings are its project's as stored, or none once the project is gone.

    Audit S10-4: the creator was read after the settings, and a project deleted between
    the two had no creator, which reads as the owner of the machine: somebody else's
    project then gave the owner's task its API keys and the owner's Chrome.
    """
    ann = "ann@example.org"
    keys = {"ANTHROPIC_API_KEY": _PAPER_KEY}
    own = {"use_memory": False, "chrome_bridge": True, "api_keys": keys}
    project_id = th._save_project("", "Thesis", "", own, user=ann)
    _, chat_id = th._add_task("chapter one", extra={"user": ann})
    th._set_chat_project(chat_id, project_id)
    # The owner's task in Ann's project: her folder, model and switches, never her keys.
    assert projects.run_settings(chat_id) == {"use_memory": False}
    deleted: list[str] = []
    with Pause(th._project_owners.__code__, partial(_deletes_project, deleted)):
        assert projects.run_settings(chat_id) == {}
    assert deleted == [project_id]
    assert projects.run_settings(chat_id) == {}


def test_a_save_the_database_fails_is_answered_with_the_failure() -> None:
    """A create or an update the database fails is refused: its panel awaits an answer.

    So are a pin, a delete and a move of a chat: the sender is told,
    and a chat the page moved goes back (``chat_project_refused``).
    The form of a new project is locked until its create is answered.
    The table is renamed away over a connection of its own, as in a
    ``history.db`` put back from a copy that predates projects.

    The server's start-up threads (the orphan sweep, the machine
    back-fill) are over before that.  Each opens connections of its
    own, and a connection that is opened makes the tables it does not
    find: one opened while the table was away made an empty
    ``projects``, and the name was taken when the table came back.
    """
    server, events = make_capturing_server()
    project_id = th._save_project("", "Paper", "", {})
    _task, chat = th._add_task("write the intro")
    join_orphan_sweeps()
    con = sqlite3.connect(th._DB_PATH)
    con.execute("ALTER TABLE projects RENAME TO projects_away")
    con.commit()
    for asked in ("", project_id):
        assert _send(server, events, {"type": "saveProject", "requestId": "r1", "project": {
            "id": asked, "name": "Renamed"}}) == [{
                "type": "projectError", "id": asked, "requestId": "r1",
                "text": "Could not save the project: no such table: projects."}]
    named = {"projectId": project_id}
    for write, what, more in (
        ({"type": "setProjectPinned", "pinned": True}, "pin the project", {}),
        ({"type": "deleteProject"}, "delete the project", {}),
        (
            {"type": "setChatProject", "chatId": chat, "moveId": "m1"}, "move the chat",
            {"code": "chat_project_refused", "chatId": chat, "moveId": "m1"},
        ),
    ):
        assert _send(server, events, {**write, **named}) == [{
            "type": "error", "command": write["type"], **more,
            "text": f"Could not {what}: no such table: projects."}]
    con.execute("ALTER TABLE projects_away RENAME TO projects")
    con.commit()
    con.close()
    assert [project["name"] for project in th._list_projects()] == ["Paper"]


def _history(server: AgentServer, events: list[dict[str, Any]], **fields: Any) -> dict[str, Any]:
    """Ask for a history page and return the reply."""
    (page,) = [e for e in _send(server, events, {"type": "getHistory", **fields})
               if e["type"] == "history"]
    return page


def test_chats_are_put_in_projects_and_a_project_page_lists_only_its_chats() -> None:
    server, events = make_capturing_server()
    paper = th._save_project("", "Paper", "", {})
    time.sleep(0.002)  # the list is ordered by creation time
    other = th._save_project("", "Other", "", {}, True)
    first, chat = th._add_task("write the intro", extra={"startTs": 1_000})
    th._save_task_extra({"endTs": 2_000}, task_id=first)
    second, _ = th._add_task("polish the abstract", chat_id=chat, extra={"startTs": 3_000})
    th._add_task("unrelated")
    _, rowless = th._add_task("still running")

    assert _send(server, events, {"type": "setChatProject", "chatId": chat,
                                  "projectId": paper}) == [
        {"type": "chatProject", "chatId": chat, "projectId": paper}]
    # No task of this chat has finished, so it has no row yet: the project makes it.
    # The move's ``moveId`` comes back with it: the page that asked tells its own
    # answer from another page's move of the chat.
    assert _send(server, events, {"type": "setChatProject", "chatId": rowless,
                                  "projectId": other, "moveId": "m1"}) == [
        {"type": "chatProject", "chatId": rowless, "projectId": other, "moveId": "m1"}]
    # A project that is gone is an error to the sender, which names the chat and the
    # move (the page that moved it lists it where it is again), and nothing is written.
    assert _send(server, events, {"type": "setChatProject", "chatId": rowless,
                                  "projectId": "gone", "connId": "c9", "moveId": "m2"}) == [
        {"type": "error", "text": "This project no longer exists.",
         "code": "chat_project_refused", "chatId": rowless, "moveId": "m2",
         "command": "setChatProject", "connId": "c9"}]
    assert th._chat_project(rowless) == other
    for malformed in ({"chatId": "", "projectId": paper}, {"chatId": chat, "projectId": None}):
        assert _send(server, events, {"type": "setChatProject", **malformed}) == []
    assert _send(server, events, {"type": "getProjects", "connId": "c1"}) == [{
        "type": "projects", "connId": "c1", "projects": _listed(),
        "chatProjects": {chat: paper, rowless: other}}]
    assert [(p["name"], p["isPinned"]) for p in th._list_projects()] == [
        ("Paper", False), ("Other", True)]

    # The task finishing recomputes the chat's row; the chat stays in its project.
    th._save_task_extra({"endTs": 4_000}, task_id=second)
    assert th._chat_project(chat) == paper
    page = _history(server, events, project=paper, generation=3)
    assert (page["project"], page["generation"]) == (paper, 3)
    assert [s["title"] for s in page["sessions"]] == ["polish the abstract", "write the intro"]
    page = _history(server, events)
    assert "project" not in page and len(page["sessions"]) == 4
    # A project's page holds more rows than a page of everything; the next continues it.
    for index in range(projects.HISTORY_PROJECT_PAGE):
        th._add_task(f"step {index}", chat_id=chat)
    assert [len(_history(server, events, project=paper, offset=offset)["sessions"])
            for offset in (0, projects.HISTORY_PROJECT_PAGE)] == [projects.HISTORY_PROJECT_PAGE, 2]
    # A panel that loaded both pages asks for its rows again in one page of
    # that many rows; the reply says how many were asked for, so a shorter
    # page is known to be the last.  A limit that is no count is the default.
    rows = projects.HISTORY_PROJECT_PAGE + 2
    assert [(page["limit"], len(page["sessions"])) for page in (
        _history(server, events, project=paper, limit=rows),
        _history(server, events, project=paper, limit=rows + 5),
        _history(server, events, project=paper, limit=-3),
        _history(server, events, project=paper, limit="many"),
    )] == [(rows, rows), (rows + 5, rows)] + [(projects.HISTORY_PROJECT_PAGE,) * 2] * 2
    # A page of everything holds as many rows as it is asked for too (the list
    # asks for the rows that fill it in one request), up to a bound; here are
    # the project's rows and the two tasks of no project.
    assert [(page["limit"], len(page["sessions"])) for page in (
        _history(server, events, limit=3),
        _history(server, events, offset=rows, limit=3),
        _history(server, events),
        _history(server, events, limit=rows),
        _history(server, events, limit=10**6),
    )] == [(3, 3), (3, 2), (HISTORY_PAGE,) * 2, (rows, rows), (HISTORY_MAX_PAGE, rows + 2)]
    # The page holds the tasks that ran on this machine: a row a history
    # sync copied in from another one is listed with everything, not here.
    synced, _ = th._add_task("ran on the box", chat_id=chat)
    db = th._get_db()
    db.execute("UPDATE task_history SET machine = 'box' WHERE id = ?", (synced,))
    db.commit()
    page = _history(server, events, project=paper, limit=rows + 5)
    titles = [s["title"] for s in page["sessions"]]
    assert len(titles) == rows and "ran on the box" not in titles
    assert _history(server, events)["sessions"][0]["title"] == "ran on the box"

    # Deleting a project keeps its chats, in no project.
    assert _send(server, events, {"type": "deleteProject", "projectId": paper}) == [
        {"type": "projects", "projects": _listed()}]
    assert [project["id"] for project in th._list_projects()] == [other]
    assert th._chat_projects() == {rowless: other}
    assert len(_history(server, events)["sessions"]) == HISTORY_PAGE


class _RecordingAgent(ChatSorcarAgent):
    """Real agent whose ``run`` records what the runner started it with, calling no model."""

    def __init__(self, gate: threading.Barrier | None = None) -> None:
        super().__init__("Sorcar")
        self.gate = gate
        self.runs: list[dict[str, Any]] = []
        # The folder and the model of each run.
        self.started: list[tuple[str, str]] = []

    def run(self, *args: Any, **kwargs: Any) -> str:
        """Allocate the task row, wait for the other run, record the run's settings."""
        del args
        prompt = str(kwargs.get("prompt_template", ""))
        task_id, self._chat_id = th._add_task(prompt, chat_id=self._chat_id or "")
        with self._task_id_lock:
            self._last_task_id = task_id
        if self.gate is not None:
            self.gate.wait(timeout=_WAIT_S)
        tools = UsefulTools(work_dir=str(kwargs["work_dir"]))
        self.started.append((str(kwargs["work_dir"]), str(kwargs["model_name"])))
        self.runs.append({
            "budget": kwargs["max_budget"],
            "web": kwargs["web_tools"],
            "memory": kwargs["use_memory"],
            "key": DEFAULT_CONFIG.ANTHROPIC_API_KEY,
            "compaction": DEFAULT_CONFIG.tool_output_compaction,
            "codex_subscription": DEFAULT_CONFIG.codex_use_subscription,
            "refusal_fallback": DEFAULT_CONFIG.refusal_fallback_model,
            "cli_env": environ_without(("PATH",)).get("ANTHROPIC_API_KEY", ""),
            "shell": tools.Bash(_KEY_PROBE, "Part of the key in the command's environment"),
            "parallel": tools.run_commands_parallel(json.dumps([_KEY_PROBE])),
        })
        return finish(True, summary_in_html=f"<p>done {prompt}</p>")


@pytest.fixture
def daemon() -> Iterator[tuple[AgentServer, CapturePrinter]]:
    """A server for runs on tabs named ``proj-…``; its runs end before it is cleaned up."""
    printer = CapturePrinter()
    yield AgentServer(printer=printer), printer
    try:
        join_run_workers(_EARLIER, _WAIT_S)
    finally:
        retire_when_drained(_unregister_runs)
    ChromeBridge.shutdown()
    (extension_dir() / CONFIG_FILE_NAME).unlink(missing_ok=True)


def _unregister_runs() -> None:
    """Unregister the states of the runs on tabs named ``proj-…``."""
    for state in agent_state.snapshot():
        if state.tab_id.startswith("proj-"):
            agent_state.unregister(state.task_id)


def _new_project(server: AgentServer, name: str, own: dict[str, Any]) -> str:
    """Create project *name* whose settings form differs from the product's by *own*."""
    form = _product_form()
    settings = form | own | {"api_keys": form["api_keys"] | own.get("api_keys", {})}
    server._handle_command(
        {"type": "saveProject", "project": {"name": name, "settings": settings}},
    )
    return next(str(p["id"]) for p in th._list_projects() if p["name"] == name)


def _claude_model() -> str:
    """A model that an Anthropic key, and nothing else, makes available."""
    with config_module.run_overlay() as overlay:
        overlay["ANTHROPIC_API_KEY"] = _PAPER_KEY
        return next(name for name in get_available_models() if name.startswith("claude-"))


def _start(
    server: AgentServer, agent: _RecordingAgent, tab_id: str, work_dir: Path, **fields: Any,
) -> None:
    """Start a run of *agent* on *tab_id* through the real ``_cmd_run``."""
    # ``_cmd_run`` carries the agent of the tab's previous state over to the
    # new run; a finished run leaves its state without one.
    state = agent_state.find_by_tab(tab_id)
    if state is None:
        agent_state.register(
            AgentState(f"pre-{tab_id}", agent=agent, tab_id=tab_id, server_owned=True),
        )
    else:
        state.agent = agent
    server._cmd_run({
        "type": "run", "tabId": tab_id, "prompt": f"task {len(agent.runs)}",
        "model": _claude_model(), "workDir": str(work_dir), "useWorktree": False,
        "autoCommit": False, "classifyTasks": False, **fields,
    })


def _wait_idle() -> None:
    """Wait until every run the test started has ended, its worker's last steps included."""
    join_run_workers(_EARLIER, _WAIT_S)


def _run_next(
    daemon: tuple[AgentServer, CapturePrinter], agent: _RecordingAgent, work_dir: Path,
    **fields: Any,
) -> list[dict[str, Any]]:
    """Run the next task of tab ``proj-one``; return the chat moves it broadcast."""
    server, printer = daemon
    printer.clear()
    _start(server, agent, "proj-one", work_dir, **fields)
    _wait_idle()
    return printer.events_of_type("chatProject")


def _set_stored_settings(project_id: str, text: str) -> None:
    """Write *text* as the settings of *project_id*, as an edit by hand would."""
    con = sqlite3.connect(th._DB_PATH)
    con.execute("UPDATE projects SET settings = ? WHERE id = ?", (text, project_id))
    con.commit()
    con.close()


def test_two_tasks_of_two_projects_run_at_once_each_with_its_own_settings(
    daemon: tuple[AgentServer, CapturePrinter], tmp_path: Path,
) -> None:
    server, printer = daemon
    config = load_config()
    daemon_key = DEFAULT_CONFIG.ANTHROPIC_API_KEY
    daemon_compaction = DEFAULT_CONFIG.tool_output_compaction
    daemon_codex = DEFAULT_CONFIG.codex_use_subscription
    daemon_fallback = DEFAULT_CONFIG.refusal_fallback_model
    daemon_environment = {name: os.environ.get(name) for name in API_KEY_ENV_VARS}
    daemon_key_store = dict(get_current_api_keys())
    paper = _new_project(server, "Paper", {
        "max_budget": config["max_budget"] + 5, "use_web_browser": not config["use_web_browser"],
        "use_memory": not config["use_memory"], "compaction": not config["compaction"],
        "codex_use_subscription": not config["codex_use_subscription"],
        "refusal_fallback_model": "  model-paper-fallback ",
        "api_keys": {"ANTHROPIC_API_KEY": _PAPER_KEY},
    })
    thesis = _new_project(server, "Thesis", {
        "max_budget": config["max_budget"] + 9, "api_keys": {"ANTHROPIC_API_KEY": _THESIS_KEY},
    })
    # Each run waits inside its agent for the other: they overlap.
    gate = threading.Barrier(2)
    paper_agent, thesis_agent = _RecordingAgent(gate), _RecordingAgent(gate)
    try:
        _start(server, paper_agent, "proj-paper", tmp_path, projectId=paper)
        _start(server, thesis_agent, "proj-thesis", tmp_path, projectId=thesis)
        _wait_idle()
    finally:
        gate.abort()  # a run whose partner never came stops waiting for it

    (paper_run,), (thesis_run,) = paper_agent.runs, thesis_agent.runs
    shell_output = {key: paper_run.pop(key) for key in ("shell", "parallel")}
    assert paper_run == {
        "budget": config["max_budget"] + 5, "web": not config["use_web_browser"],
        "memory": not config["use_memory"], "key": _PAPER_KEY,
        "compaction": not config["compaction"],
        "codex_subscription": not config["codex_use_subscription"],
        # The model the project names for a request its task's model refuses.
        "refusal_fallback": "model-paper-fallback", "cli_env": _PAPER_KEY,
    }
    # The commands of the task find the project's key in their environment.
    assert all("paper" in output for output in shell_output.values()), shell_output
    shell_output = {key: thesis_run.pop(key) for key in ("shell", "parallel")}
    # What a project does not name follows the product's settings.
    assert thesis_run == {
        "budget": config["max_budget"] + 9, "web": config["use_web_browser"], "memory": None,
        "key": _THESIS_KEY, "compaction": daemon_compaction, "codex_subscription": daemon_codex,
        "refusal_fallback": daemon_fallback, "cli_env": _THESIS_KEY,
    }
    assert all("thesi" in output for output in shell_output.values()), shell_output
    # Each run put its new chat in the project its command named.
    moves = [(e["chatId"], e["projectId"]) for e in printer.events_of_type("chatProject")]
    assert sorted(moves) == sorted(
        [(paper_agent.chat_id, paper), (thesis_agent.chat_id, thesis)])
    assert th._chat_projects() == {paper_agent.chat_id: paper, thesis_agent.chat_id: thesis}
    # Nothing of either run is left on the daemon's own settings.
    assert config_module.current_run_overlay() is None
    assert DEFAULT_CONFIG.ANTHROPIC_API_KEY == daemon_key
    assert DEFAULT_CONFIG.refusal_fallback_model == daemon_fallback
    assert {name: os.environ.get(name) for name in API_KEY_ENV_VARS} == daemon_environment
    assert get_current_api_keys() == daemon_key_store
    assert environ_without(()).get("ANTHROPIC_API_KEY") == daemon_environment[
        "ANTHROPIC_API_KEY"]


def _say_ok(agent: KISSAgent, key: str) -> None:
    """Run one model turn of *agent* as a task whose project has API key *key*."""
    with config_module.run_overlay() as overlay:
        overlay["ANTHROPIC_API_KEY"] = key
        agent.run(model_name=_claude_model(), prompt_template="Say ok.", is_agentic=False,
                  verbose=False)


def test_an_agent_that_runs_again_sends_the_key_of_the_run_it_is_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The real SDK, sent to a server of this test instead of Anthropic's.
    with ScriptedAnthropicServer() as api:
        monkeypatch.setenv("ANTHROPIC_BASE_URL", api.base_url)
        agent = KISSAgent("Runs again")
        _say_ok(agent, _PAPER_KEY)
        paper_model = agent.model
        # The same settings again: the model and its connection are kept.
        _say_ok(agent, _PAPER_KEY)
        assert agent.model is paper_model
        # Another project's run, then the first one's again: a model keeps
        # the key it was built with, so each gets one built with its own.
        _say_ok(agent, _THESIS_KEY)
        _say_ok(agent, _PAPER_KEY)
        sent = [headers["authorization"] for headers in api.request_headers]
    assert sent == [f"Bearer {key}" for key in (_PAPER_KEY, _PAPER_KEY, _THESIS_KEY, _PAPER_KEY)]


def test_a_runs_settings_follow_its_command_and_its_chats_project(
    daemon: tuple[AgentServer, CapturePrinter], tmp_path: Path,
) -> None:
    server, printer = daemon
    config = load_config()
    daemon_key = DEFAULT_CONFIG.ANTHROPIC_API_KEY
    paper = _new_project(server, "Paper", {
        "max_budget": config["max_budget"] + 5, "api_keys": {"ANTHROPIC_API_KEY": _PAPER_KEY},
    })
    thesis = _new_project(server, "Thesis", {
        "max_budget": config["max_budget"] + 9, "use_memory": not config["use_memory"],
        "api_keys": {"ANTHROPIC_API_KEY": _THESIS_KEY},
    })
    agent = _RecordingAgent()

    _run_next(daemon, agent, tmp_path, projectId=paper)
    chat = agent.chat_id
    assert (agent.runs[-1]["key"], th._chat_project(chat)) == (_PAPER_KEY, paper)
    # The run's end names its chat: a page that does not have the task's
    # tab still finds the project the task was in (its sound setting).
    (ended,) = printer.events_of_type("task_done")
    assert (ended["tabId"], ended["chatId"]) == ("proj-one", chat)
    # The command names another project: the chat moves there and every page is told.
    assert _run_next(daemon, agent, tmp_path, projectId=thesis) == [
        {"type": "chatProject", "chatId": chat, "projectId": thesis, "tabId": ""}]
    assert (agent.runs[-1]["key"], agent.runs[-1]["budget"], agent.runs[-1]["memory"]) == (
        _THESIS_KEY, config["max_budget"] + 9, not config["use_memory"])
    # No project on the command, the chat's own, a project that is gone, junk: the chat
    # stays where it is and no page is told.
    for fields in ({}, {"projectId": thesis}, {"projectId": "gone"}, {"projectId": 7}):
        assert _run_next(daemon, agent, tmp_path, **fields) == []
        assert (agent.runs[-1]["key"], th._chat_project(chat)) == (_THESIS_KEY, thesis)
    # What the run names itself comes before its project's settings.
    _run_next(daemon, agent, tmp_path, maxBudget=1.5,
              useWebTools=not config["use_web_browser"], useMemory=config["use_memory"])
    assert [agent.runs[-1][key] for key in ("budget", "web", "memory")] == [
        1.5, not config["use_web_browser"], config["use_memory"]]

    # A row edited by hand: a value of the wrong type is ignored, the rest applies,
    # and a project that drives the user's Chrome has the bridge started for its task.
    _set_stored_settings(thesis, json.dumps({
        "max_budget": "lots", "use_web_browser": not config["use_web_browser"],
        "chrome_bridge": True, "api_keys": {"ANTHROPIC_API_KEY": _THESIS_KEY, "NOPE": "x"},
    }))
    assert ChromeBridge._instance is None
    _run_next(daemon, agent, tmp_path)
    assert [agent.runs[-1][key] for key in ("budget", "web", "memory", "key")] == [
        config["max_budget"], not config["use_web_browser"], None, _THESIS_KEY]
    assert ChromeBridge._instance is not None
    # Settings that are not a JSON object read as none.
    for text in ("not json", "[1]"):
        _set_stored_settings(paper, text)
        assert [p["settings"] for p in th._list_projects() if p["id"] == paper] == [{}]

    # Taken out of its project, the chat is back on the product's settings: the
    # daemon's own key, or no model at all when it has none.
    done = len(agent.runs)
    assert _run_next(daemon, agent, tmp_path, projectId="") == [
        {"type": "chatProject", "chatId": chat, "projectId": "", "tabId": ""}]
    assert th._chat_project(chat) == ""
    assert [r["key"] for r in agent.runs[done:]] == ([daemon_key] if daemon_key else [])


def _run_unnamed(
    daemon: tuple[AgentServer, CapturePrinter], agent: _RecordingAgent, **fields: Any,
) -> tuple[str, str, str]:
    """Run the next task of tab ``proj-one`` by a command that names no folder and no model.

    Returns:
        The folder and the model the agent was started with, and the
        folder the run's ``clear`` event told the pages.
    """
    _run_next(daemon, agent, Path("unused"), **({"workDir": "", "model": ""} | fields))
    (told,) = [e["workDir"] for e in daemon[1].events_of_type("clear")]
    return (*agent.started[-1], told)


@pytest.fixture
def claude_models() -> Iterator[list[str]]:
    """Keep the models available while each new chat refreshes the daemon's picker."""
    with config_module.run_overlay() as overlay:
        overlay["ANTHROPIC_API_KEY"] = _THESIS_KEY
        yield [name for name in ranked_function_calling_models() if name.startswith("claude-")]


def test_a_runs_folder_is_its_projects_else_its_own_then_its_tabs_and_its_model_its_own_first(
    daemon: tuple[AgentServer, CapturePrinter], tmp_path: Path,
    caplog: pytest.LogCaptureFixture, claude_models: list[str],
) -> None:
    server, printer = daemon
    usual, papers, own, picked = (
        tmp_path / name for name in ("usual", "papers", "own", "picked"))
    for folder in (usual, papers, own, picked):
        folder.mkdir()
    paper_model, usual_model, own_model = claude_models[:3]
    # The picker needs the provider key to list these models. Tasks start with
    # a fresh overlay and can run on the configured endpoint without that key.
    save_config({"custom_endpoint": "http://127.0.0.1:9/v1", "default_model": usual_model})
    server._handle_command({"type": "setWorkDir", "workDir": str(usual)})
    keys = {"api_keys": {"ANTHROPIC_API_KEY": _PAPER_KEY}}
    paper = _new_project(server, "Paper", keys | {
        "default_work_dir": str(papers), "default_model": paper_model})
    notes = _new_project(server, "Notes", keys)
    agent = _RecordingAgent()

    # A new chat is shown the default model, and its task takes the defaults.
    printer.clear()
    server._handle_command({"type": "newChat", "tabId": "proj-one"})
    assert [e["model"] for e in printer.events_of_type("showWelcome")] == [usual_model]
    assert _run_unnamed(daemon, agent) == (str(usual), usual_model, str(usual))
    assert agent.runs[-1]["key"] != _THESIS_KEY
    # In no project the folder is the one the command names, else the one picked
    # in the tab, which changes no default.
    assert _run_unnamed(daemon, agent, workDir=str(own)) == (str(own), usual_model, str(own))
    server._handle_command({"type": "pickWorkDir", "tabId": "proj-one", "workDir": str(picked)})
    assert _run_unnamed(daemon, agent) == (str(picked), usual_model, str(picked))
    assert _run_unnamed(daemon, agent, workDir=str(own)) == (str(own), usual_model, str(own))
    assert (server.work_dir, load_config()["work_dir"]) == (str(usual), str(usual))
    # In a project (the one the command names, then the one its chat is in: a project
    # that is gone, or junk for an id, leaves the chat there) the folder is the project's,
    # whatever the tab picked and the command names; so is the model while neither names one.
    in_paper: tuple[dict[str, Any], ...] = (
        {"projectId": paper}, {}, {"projectId": "no-such-project"}, {"projectId": 7},
        {"workDir": str(own)})
    for fields in in_paper:
        assert _run_unnamed(daemon, agent, **fields) == (str(papers), paper_model, str(papers))
    chat = agent.chat_id
    assert th._chat_project(chat) == paper
    # The model the command names comes first, then the one picked in the tab,
    # which changes no default either.
    assert _run_unnamed(daemon, agent, model=own_model) == (str(papers), own_model, str(papers))
    server._handle_command({"type": "selectModel", "tabId": "proj-one", "model": own_model})
    assert _run_unnamed(daemon, agent) == (str(papers), own_model, str(papers))
    assert _run_unnamed(daemon, agent, workDir=str(own), model=usual_model) == (
        str(papers), usual_model, str(papers))
    stored = load_config()
    assert (server._default_model, stored["default_model"], stored["last_model"]) == (
        usual_model, usual_model, "")
    # A sub-agent of a task of the chat runs where its calling task sends it,
    # on the project's model.
    _start(server, agent, "proj-sub", own, model="", chatId=chat,
           parentTaskId=str(agent._last_task_id))
    _wait_idle()
    assert agent.started[-1] == (str(own), paper_model)
    # A script (SEA) that names its own folder runs there all the same: a
    # relative one is under the project's folder, not the command's.  In a
    # chat of its own: a chat keeps the script of its last task.
    (papers / "drafts").mkdir()
    script = tmp_path / "sea.py"
    for written, folder in (("drafts", papers / "drafts"), (str(own), own)):
        script.write_text(
            "from kiss.agents.seas.base.base_sea import BaseSea\n\n\n"
            "class Sea(BaseSea):\n"
            "    def settings(self, settings):\n"
            f"        return settings | {{'work_dir': {written!r}}}\n",
            encoding="utf-8",
        )
        _start(server, agent, "proj-sea", picked, model="", projectId=paper, seaPath=str(script))
        _wait_idle()
        assert agent.started[-1] == (str(folder), paper_model)
    # A project folder that is gone, a root, or named from where the daemon was
    # started (a relative path) is passed over for the daemon's, not for the
    # command's or the tab's.
    for unusable in (str(tmp_path / "gone"), os.path.abspath(os.sep), os.path.relpath(papers)):
        _set_stored_settings(paper, json.dumps(keys | {"default_work_dir": unusable}))
        caplog.clear()
        with caplog.at_level("WARNING", logger="kiss.server.task_runner"):
            assert _run_unnamed(daemon, agent, workDir=str(own)) == (
                str(usual), own_model, str(usual))
        assert f"default folder {unusable} cannot be used" in caplog.text
    # A project that names no folder runs its tasks in the daemon's as well.
    caplog.clear()
    with caplog.at_level("WARNING", logger="kiss.server.task_runner"):
        assert _run_unnamed(daemon, agent, projectId=notes, workDir=str(own)) == (
            str(usual), own_model, str(usual))
    assert "cannot be used" not in caplog.text
    # Out of its project the chat runs where its tab's picks say again, on this
    # daemon and on one started anew on this home.
    assert _run_unnamed(daemon, agent, projectId="") == (str(picked), own_model, str(picked))
    printer_anew = CapturePrinter()
    restarted = (AgentServer(printer=printer_anew), printer_anew)
    assert _run_unnamed(restarted, agent) == (str(picked), own_model, str(picked))
    # A model picked for a registered machine is none of a task of this machine,
    # and the folder the defaults give the chat is no pick.
    server._handle_command({
        "type": "selectModel", "tabId": "proj-one", "model": own_model, "machine": "box"})
    server._handle_command({
        "type": "pickWorkDir", "tabId": "proj-one", "workDir": str(own), "isDefault": True})
    assert _run_unnamed(daemon, agent) == (str(usual), usual_model, str(usual))
    # A new chat in the tab has no pick: it is on the default model again.
    server._handle_command({"type": "selectModel", "tabId": "proj-one", "model": own_model})
    server._handle_command({"type": "pickWorkDir", "tabId": "proj-one", "workDir": str(own)})
    assert server.tab_registry.picks("proj-one") == (str(own), own_model)
    server._handle_command({"type": "newChat", "tabId": "proj-one"})
    assert server.tab_registry.picks("proj-one") == ("", "")
    assert server._tab_model("proj-one") == usual_model


def _sends_projects(entered: dict[str, Any]) -> bool:
    """Whether the ``_broadcast_to_conn`` just entered sends a ``projects`` list."""
    return bool(entered["event"]["type"] == "projects")


def _sends_chat_project(entered: dict[str, Any]) -> bool:
    """Whether the ``broadcast_to_user`` just entered sends a ``chatProject``."""
    return bool(entered["event"].get("type") == "chatProject")


def _in_call_of(code: CodeType, frame: FrameType | None) -> bool:
    """Whether *frame*, or a caller of it, runs *code*."""
    while frame is not None and frame.f_code is not code:
        frame = frame.f_back
    return frame is not None


def _waits_for_the_database(thread: threading.Thread) -> bool:
    """Whether *thread* waits for the history database's lock."""
    assert thread.ident is not None
    return _in_call_of(th._RWLock._await.__code__, sys._current_frames().get(thread.ident))


def _ends_a_chat_move(_locals: dict[str, Any]) -> bool:
    """Whether the lock release just entered ends a chat's move: its row is stored."""
    return _in_call_of(th._set_chat_project.__code__, sys._getframe())


def _no_teller_left() -> bool:
    """Whether every thread that tells of a cut chat move has ended."""
    return all(thread.name != "kiss-chat-move" for thread in threading.enumerate())


class RunsProjectCase(TwoClientHarness):
    """Pages connected to one daemon, and a run that names the project of its chat.

    The run is a command's help, which the daemon answers itself (no
    model) once the chat is in its project.
    """

    def setUp(self) -> None:
        super().setUp()
        assert sea_commands.get_command("sh") is not None, "the run would be a task for a model"
        self.paper = th._save_project("", "Paper", "", {})

    def _run_in_paper(self, page: Client, chat: str = "") -> None:
        """Start a run from *page* whose command names the project, in *chat* (``""``: a new)."""
        page.send({
            "type": "run", "tabId": page.tab_id, "prompt": "/sh help", "projectId": self.paper,
            "workDir": self.repo, "useWorktree": False, "autoCommit": False,
            "classifyTasks": False, "chatId": chat,
        })

    def _stop_as_the_move_is_stored(self, chat: str) -> Client:
        """Stop a run in *chat* as its chat's move is stored; return its page, told of the move.

        The move waits for the history database with no Stop held back,
        so the interrupt can be raised once the row is written and
        before its ``chatProject`` is handed over.
        """
        page = self.open_client("page")
        with Pause(th._RWLock._teardown.__code__, _ends_a_chat_move) as stored:
            self._run_in_paper(page, chat)
            assert stored.paused.wait(_WAIT_S), "the chat's move was never stored"
            page.send({"type": "stop", "tabId": page.tab_id})
            self.wait_event(page, "stop_ack", tabId=page.tab_id, accepted=True)
            # The interrupt of the Stop's watchdog, now rather than after its grace.
            state = agent_state.find_by_tab(page.tab_id)
            assert state is not None and state.task_thread is not None
            assert state.task_thread.ident is not None
            assert inject_keyboard_interrupt(state.task_thread.ident) == 1
        self.wait_event(page, "status", tabId=page.tab_id, running=False)
        self.wait_event(page, "chatProject", projectId=self.paper)
        self.wait_for(_no_teller_left, what="the thread that told of the move ended")
        return page


class TestARunsProjectOnTheWire(RunsProjectCase):
    """What the pages are told of the move of a run's chat, whatever happens meanwhile."""

    def test_a_project_list_read_before_a_runs_chat_move_is_not_sent_after_it(self) -> None:
        """A run naming a project moves its chat as a ``setChatProject`` does: after a list held.

        The run's thread moved the chat and sent its ``chatProject``
        outside the lock a ``getProjects`` reply is read and sent
        under: a reply read before the move and sent after it left the
        asking page with the chat in no project.
        """
        reader, runner = self.open_client("reader"), self.open_client("runner")
        held = Pause(AgentServer._broadcast_to_conn.__code__, _sends_projects)
        moving = threading.Event()
        with _projects_lock_noting_waiters() as lock:
            with Pauses(
                held, Pause(AgentServer._enter_project.__code__, partial(noted, moving)),
            ):
                reader.send({"type": "getProjects"})
                assert held.paused.wait(_WAIT_S), "the list never reached its send"
                self._run_in_paper(runner)
                assert moving.wait(_WAIT_S), "the run never reached its project"
                state = agent_state.find_by_tab(runner.tab_id)
                assert state is not None and state.task_thread is not None
                run_thread = state.task_thread
                self.wait_for(
                    partial(_waited_for, lock, run_thread),
                    what="the run at the projects' lock",
                )
            assert not held.expired, "the list's hold ended on its own"
            self.wait_event(runner, "status", tabId=runner.tab_id, running=False)
            self.wait_for(
                lambda: reader.of_type("projects") and reader.of_type("chatProject"),
                what="the list and the chat's move sent to the page that asked",
            )
            run_thread.join(_WAIT_S)
        frames = [frame for frame in reader.events if frame["type"] in ("projects", "chatProject")]
        assert list(th._chat_projects().values()) == [self.paper]
        assert _projects_shown(frames) == (_listed(), th._chat_projects())

    def test_a_stop_between_a_runs_chat_move_and_its_event_does_not_part_them(self) -> None:
        """A run stopped once its chat is moved still tells the pages of the move.

        The Stop's interrupt is raised in the run's thread wherever it
        is: between the move and its ``chatProject`` it left the chat
        in the project and every page showing it in none.
        """
        page = self.open_client("page")
        with Pause(WebPrinter.broadcast_to_user.__code__, _sends_chat_project) as sending:
            self._run_in_paper(page)
            assert sending.paused.wait(_WAIT_S), "the chat's move never reached its event"
            page.send({"type": "stop", "tabId": page.tab_id})
            self.wait_event(page, "stop_ack", tabId=page.tab_id, accepted=True)
            # The interrupt of the Stop's watchdog, now rather than after its grace.
            state = agent_state.find_by_tab(page.tab_id)
            assert state is not None and state.task_thread is not None
            assert state.task_thread.ident is not None
            assert inject_keyboard_interrupt(state.task_thread.ident) == 1
        self.wait_event(page, "status", tabId=page.tab_id, running=False)
        assert list(th._chat_projects().values()) == [self.paper]
        assert page.of_type("chatProject", projectId=self.paper)

    def test_a_stop_reaches_a_run_that_waits_to_move_its_chat(self) -> None:
        """A run waiting for the projects' publication lock is stopped while it waits.

        The Stop's interrupt was held back for the whole move, the wait
        for the lock included: the run ended only once the lock's holder
        (a project being saved, a list on its way to a page) let go.
        """
        page = self.open_client("page")
        moving = threading.Event()
        entry = Pause(AgentServer._move_chat_to_project.__code__, partial(noted, moving))
        with _PROJECTS_PUBLISH_LOCK, entry:
            self._run_in_paper(page)
            assert moving.wait(_WAIT_S), "the run never reached its chat's move"
            page.send({"type": "stop", "tabId": page.tab_id})
            self.wait_event(page, "stop_ack", tabId=page.tab_id, accepted=True)
            # The interrupt of the Stop's watchdog, now rather than after its grace.
            state = agent_state.find_by_tab(page.tab_id)
            assert state is not None and state.task_thread is not None
            assert state.task_thread.ident is not None
            assert inject_keyboard_interrupt(state.task_thread.ident) == 1
            self.wait_event(page, "status", timeout=10, tabId=page.tab_id, running=False)
        assert th._chat_projects() == {}

    def test_a_stop_reaches_a_run_that_waits_for_the_database_to_move_its_chat(self) -> None:
        """A run waiting for the history database's lock is stopped while it waits.

        The Stop's interrupt was still held back for the move under the
        publication lock, its wait for the database included: the run
        ended only once the database's writer let go.  The move it cut
        wrote nothing, so no page is told of one.
        """
        page = self.open_client("page")
        with Pause(th._set_chat_project.__code__, any_call) as storing:
            self._run_in_paper(page)
            assert storing.paused.wait(_WAIT_S), "the run never reached its chat's move"
            state = agent_state.find_by_tab(page.tab_id)
            assert state is not None and state.task_thread is not None
            assert state.task_thread.ident is not None
            with th._rw_lock.write_lock():
                storing.release()
                self.wait_for(
                    partial(_waits_for_the_database, state.task_thread),
                    what="the run waiting for the history database",
                )
                page.send({"type": "stop", "tabId": page.tab_id})
                self.wait_event(page, "stop_ack", tabId=page.tab_id, accepted=True)
                # The interrupt of the Stop's watchdog, now rather than after its grace.
                assert inject_keyboard_interrupt(state.task_thread.ident) == 1
                self.wait_event(page, "status", timeout=10, tabId=page.tab_id, running=False)
        self.wait_for(_no_teller_left, what="the thread that looked for the cut move ended")
        assert th._chat_projects() == {}
        assert page.of_type("chatProject") == []

    def test_a_stop_as_a_runs_chat_move_is_stored_still_tells_the_pages(self) -> None:
        """A run stopped as its chat's move is stored still tells the pages of the move.

        The move waits for the history database with no Stop held back,
        so the interrupt can be raised once the row is written and
        before its ``chatProject`` is handed over: a thread no Stop
        reaches sends it then, once.
        """
        garden = th._save_project("", "Garden", "", {})
        _, chat = th._add_task("mend the gate")
        th._set_chat_project(chat, garden)
        page = self._stop_as_the_move_is_stored(chat)
        assert list(th._chat_projects().values()) == [self.paper]
        assert len(page.of_type("chatProject")) == 1
