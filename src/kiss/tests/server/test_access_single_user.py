# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of :mod:`kiss.server.access` as a release runs it: for one user.

A release has no private package, so the functions of the module run
their own bodies: the owner of the machine has the mode ``owner`` on
everything that is there, nothing is shared and no message waits.  A
development checkout has the package, which answers those calls
instead.  So each scenario below runs in a process of its own that
leaves the package out (``KISS_SINGULARITY=0``), on a history database
of its own (``KISS_HOME``): it records tasks and projects through the
daemon's own writers, then asks the rules, and the readers the rules
filter, what the owner and somebody else may see and do.

The modes, the texts of the refusals and :class:`access.Viewer` are the
same objects with and without the package; they are tested in this
process.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

import kiss.agents.sorcar.persistence as th
from kiss.core import guest, singularity, user_context
from kiss.server import access, agent_state, tunnel_backends, user_store
from kiss.server.json_printer import JsonPrinter
from kiss.server.server import AgentServer
from kiss.tests.server.pause import Pause, Pauses

ANN = "ann@example.org"
"""An address that is not the owner's.

Rows can carry it on a machine of one user: a history that was synced
from another machine, or written here while the machine had guests.
"""

OWNER = access.Viewer("", True)
"""The owner, as a page on the machine itself is stamped: no address, and no guests to tell."""


def _task(text: str, user: str = "", chat: str = "", parent: str = "") -> tuple[str, str]:
    """Record a task the way a run does and return ``(task id, chat id)``.

    Args:
        text: The task's text, which the scenarios tell the rows apart by.
        user: Who sent it; ``""`` for nobody (the owner's page on the machine).
        chat: The chat it continues; ``""`` starts one.
        parent: For a sub-agent's row, the task that dispatched it.
    """
    extra: dict[str, object] = {"user": user}
    if parent:
        extra["parent_task_id"] = parent
    task_id, chat_id = th._add_task(text, chat_id=chat, extra=extra)
    th._save_task_result("A report.", task_id=task_id, success=True)
    return task_id, chat_id


def the_owner_owns_whatever_is_there() -> None:
    """The owner's mode is ``owner`` on every chat, task and project, whoever a row names."""
    task, chat = _task("Mow the lawn")
    helper, _ = _task("Sharpen the blades", chat=chat, parent=task)
    later, _ = _task("Rake the leaves", chat=chat)
    anns, anns_chat = _task("Water the roses", user=ANN)
    project = th._save_project("", "Garden", "", {}, user=ANN)

    assert access.viewer_of({}) == access.viewer_of({}, "") == OWNER
    stamped = access.viewer_of({"user": " Me@Example.org ", "isOwner": True})
    assert stamped == access.Viewer("me@example.org", True)
    for owner in (OWNER, stamped):
        assert owner.owns("") and owner.owns(ANN)
        assert access.chat_mode(owner, chat) == access.chat_mode(owner, "not begun") == "owner"
        assert access.chat_modes(owner, [chat, anns_chat]) == {chat: "owner", anns_chat: "owner"}
        modes = [access.task_mode(owner, each) for each in (task, helper, later, anns)]
        assert modes == ["owner"] * 4
        assert access.task_mode(owner, "no such task") == ""
        assert access.tab_access(owner, anns_chat) == ("owner", "")
        assert access.project_mode(owner, project) == "owner"
        assert access.project_mode(owner, "no such project") == ""
        assert access.may_follow(owner, task, "")
        assert access.may_follow(owner, "not recorded yet", ANN)
        assert access.refusal(access.chat_mode(owner, anns_chat), access.OWNER) == ""


def the_filters_keep_every_row() -> None:
    """The owner's SQL filters are empty: every reader lists every row, and none as shared."""
    _task("Mow the lawn")
    _task("Water the roses", user=ANN)
    th._save_project("", "Garden", "", {})
    th._save_project("", "Orchard", "", {}, user=ANN)
    everything = {"Mow the lawn", "Water the roses"}

    assert access.own_rows_sql(OWNER) == access.caller_rows_sql() == ("", [])
    assert access.caller_reads("an id a model chose")
    assert access.visible_tasks_sql(OWNER) == access.visible_tasks_sql(OWNER, "mine") == ("", [])
    assert access.visible_projects_sql(OWNER) == ("", [])
    for scope in ("", "mine"):
        listed = th._load_history(visible=access.visible_tasks_sql(OWNER, scope))
        assert {str(row["task"]) for row in listed} == everything, scope
    assert th._load_history(visible=access.visible_tasks_sql(OWNER, "shared")) == []
    own = access.caller_rows_sql()
    readers = (
        th.user_tasks_since(0, own), th.reported_user_tasks(0, 1, own), th.tasks_matching(own=own),
    )
    assert [{str(row["task"]) for row in rows} for rows in readers] == [everything] * 3
    projects = th._list_projects(access.visible_projects_sql(OWNER))
    assert sorted(project["name"] for project in projects) == ["Garden", "Orchard"]


def nothing_is_shared() -> None:
    """No list says that anything is shared, and no message waits to be allowed."""
    task, chat = _task("Mow the lawn")
    project = th._save_project("", "Garden", "", {"default_work_dir": "/srv/garden"})

    assert access.shared_folders(OWNER) == []
    assert not access.own_folder(ANN, "/srv/garden")
    assert access.drop_void_writes() == access.drop_void_writes([chat], [ANN]) == []

    rows: list[dict[str, object]] = [
        {"id": chat, "task_id": task, "user": ""},
        {"id": "", "task_id": "", "user": f" {ANN.upper()} "},
    ]
    access.row_marks(OWNER, rows)
    alone = {
        "access": "owner", "shared_by": "", "shared_with": 0, "shared_all": False,
        "shared_groups": [], "requests": 0,
    }
    assert rows == [
        {"id": chat, "task_id": task, "user": "", "owner": "", **alone},
        {"id": "", "task_id": "", "user": f" {ANN.upper()} ", "owner": ANN, **alone},
    ]
    stored = th._get_project(project)
    assert stored is not None
    assert access.project_view(OWNER, stored) == {
        **stored, "owner": "", "access": "owner", "sharedBy": "", "sharedWith": 0,
        "sharedAll": False, "sharedGroups": [],
    }
    assert access.project_view(OWNER, {"id": "no such project"}) is None


def nobody_else_has_anything() -> None:
    """Somebody a command is stamped for who is not the owner gets no mode and no row."""
    task, chat = _task("Mow the lawn")
    theirs, their_chat = _task("Water the roses", user=ANN)
    project = th._save_project("", "Garden", "", {}, user=ANN)
    stored = th._get_project(project)
    assert stored is not None

    stranger = access.viewer_of({"user": ANN, "isOwner": False})
    assert stranger == access.viewer_of({}, f" {ANN.upper()} ") == access.Viewer(ANN, False)
    assert access.viewer_of({"user": "", "isOwner": "yes"}) == access.Viewer("", False)
    assert access.chat_mode(stranger, their_chat) == access.chat_mode(stranger, "not begun") == ""
    assert access.chat_modes(stranger, [chat, their_chat]) == {chat: "", their_chat: ""}
    assert access.task_mode(stranger, theirs) == access.project_mode(stranger, project) == ""
    assert access.tab_access(stranger, their_chat) == ("", "")
    assert not access.may_follow(stranger, theirs, ANN)
    assert access.project_view(stranger, stored) is None
    assert access.refusal(access.task_mode(stranger, task), access.READ) == access.NO_ACCESS

    none: tuple[str, list[object]] = ("AND 0 ", [])
    assert access.own_rows_sql(stranger) == access.visible_projects_sql(stranger) == none
    for scope in ("", "mine", "shared"):
        assert access.visible_tasks_sql(stranger, scope) == none, scope
    assert th._load_history(visible=access.visible_tasks_sql(stranger)) == []
    assert th._list_projects(access.visible_projects_sql(stranger)) == []
    # What a guest's own call asks is not answered by the rule for one user: without the
    # private package nothing is done for a guest (``singularity.takes_over``).
    home = Path(os.environ["KISS_HOME"])
    with user_context.use(user_context.UserContext(ANN, home, home)):
        with pytest.raises(guest.Refused, match="nothing is done for a guest"):
            access.caller_rows_sql()

    rows: list[dict[str, object]] = [{"id": their_chat, "task_id": theirs, "user": ANN}]
    access.row_marks(stranger, rows)
    assert (rows[0]["owner"], rows[0]["access"], rows[0]["shared_with"]) == (ANN, "", 0)


ME = "me@example.org"
"""The address the machine of a scenario is signed in with."""

SOMEBODY_ELSE = "somebody.else@example.org"
"""The address it is signed in with later."""

TAB = "tab-of-one-user"
WAIT_S = 60.0


def _sign_in(email: str) -> None:
    """Sign the machine in as *email*: leave in its home what a login at the tunnel server saves."""
    saved = {
        "relay": tunnel_backends.DEFAULT_RELAY_URL, "name": "box", "email": email,
        "token": "tenant-token",
    }
    folder = Path(os.environ["KISS_HOME"]) / "relay"
    folder.mkdir(exist_ok=True)
    (folder / "credentials.json").write_text(json.dumps(saved))


def the_owner_has_the_address_the_machine_is_signed_in_with() -> None:
    """The owner of a command that names nobody is whoever the machine is signed in as now."""
    _, chat = _task("Mow the lawn", user=ME)
    assert access.viewer_of({}) == access.viewer_of({"isOwner": True}) == OWNER

    _sign_in("Me@Example.org")
    me = access.Viewer(ME, True)
    for nobody_named in ({}, {"isOwner": True}, {"user": "", "isOwner": True}):
        assert access.viewer_of(nobody_named) == me, nobody_named
    assert access.viewer_of({}, "") == me
    assert access.chat_mode(me, chat) == "owner"
    # A command that names its sender keeps that address, and nobody but the owner gets one.
    assert access.viewer_of({"user": ANN, "isOwner": True}) == access.Viewer(ANN, True)
    assert access.viewer_of({"user": "", "isOwner": False}) == access.Viewer("", False)

    _sign_in(SOMEBODY_ELSE)
    assert access.viewer_of({}) == access.Viewer(SOMEBODY_ELSE, True)


class _Told(JsonPrinter):
    """A printer that keeps every event it is given."""

    def __init__(self) -> None:
        super().__init__()
        self.events: list[dict[str, Any]] = []

    def broadcast(self, event: dict[str, Any]) -> None:
        """Keep *event*, then send it as the printer does."""
        self.events.append(dict(event))
        super().broadcast(event)


def _decided(events: list[dict[str, Any]]) -> list[tuple[Any, Any]]:
    """Return what *events* say became of a message: a task's result, or why it will not run."""
    return [
        (event.get("code") or event["type"], event.get("text"))
        for event in events
        if event.get("type") == "result" or event.get("code") == "prompt_refused"
    ]


def _told_once_a_run_left_a_message(
    signed_in_as_then: str, backend: type[AgentServer] = AgentServer,
) -> list[dict[str, Any]]:
    """Run a task of the owner's that leaves a message; return the events since the run ended.

    The machine is signed in as :data:`ME` while the task and the
    message are sent, each stamped as ``ServerApi.dispatch`` stamps a
    command of the owner's page, and as *signed_in_as_then* when the
    finished run gets to what it left
    (``AgentServer._redispatch_leftover_prompts``).  The events end
    with what became of the message.  No model is asked: a run on a
    model that is not there ends at once.

    Args:
        signed_in_as_then: The address of the later login.
        backend: The class of the daemon's backend.
    """
    _sign_in(ME)
    stamps = {"user": ME, "isOwner": True}
    yard = Path(os.environ["KISS_HOME"]) / "yard"
    yard.mkdir()
    printer = _Told()
    server = backend(printer=printer)
    running = Pause(AgentServer._run_task_inner.__code__, lambda _locals: True)
    ended = Pause(AgentServer._redispatch_leftover_prompts.__code__, lambda _locals: True)
    with Pauses(running, ended):
        server._cmd_run({
            "type": "run", "tabId": TAB, "prompt": "Mow the lawn", "workDir": str(yard),
            "model": "no-such-model", "classifyTasks": False, **stamps,
        })
        assert running.paused.wait(WAIT_S), "the task never ran"
        state = agent_state.find_by_tab(TAB)
        assert state is not None and state.task_thread is not None
        first = state.task_thread
        # The tab is busy: the message waits for the task's agent, which never takes it.
        server._cmd_run({"type": "run", "tabId": TAB, "prompt": "Rake the leaves", **stamps})
        running.release()
        assert ended.paused.wait(WAIT_S), "the run never got to what it left"
        _sign_in(signed_in_as_then)
        told = len(printer.events)
        ended.release()
        first.join(WAIT_S)
        assert not first.is_alive(), "the first run never ended"
    deadline = time.monotonic() + WAIT_S
    while not _decided(printer.events[told:]):
        assert time.monotonic() < deadline, "nothing became of the message"
        time.sleep(0.02)
    return printer.events[told:]


def the_owner_s_message_is_the_tab_s_next_task() -> None:
    """Signed in as before: what the owner left is run, to the runner's end without a model."""
    since = _told_once_a_run_left_a_message(ME)
    assert [event["type"] for event in since if event.get("type") in ("clear", "result")] == [
        "clear", "result",
    ], since
    ((what, text),) = _decided(since)
    assert what == "result" and "No model available" in str(text), since


def a_message_left_under_another_address_is_given_back() -> None:
    """Signed in as somebody else since: the message starts no task and goes back."""
    since = _told_once_a_run_left_a_message(SOMEBODY_ELSE)
    assert _decided(since) == [("prompt_refused", user_store.NO_STORES)], since
    started = [e for e in since if e.get("type") in ("clear", "result") or e.get("running")]
    assert started == [], started


SCENARIOS = (
    the_owner_owns_whatever_is_there,
    the_owner_has_the_address_the_machine_is_signed_in_with,
    the_owner_s_message_is_the_tab_s_next_task,
    a_message_left_under_another_address_is_given_back,
    the_filters_keep_every_row,
    nothing_is_shared,
    nobody_else_has_anything,
)
"""What holds on a machine of one user; each runs in a process without the private package."""


@pytest.mark.parametrize("scenario", SCENARIOS, ids=[each.__name__ for each in SCENARIOS])
def test_a_release_applies_the_rules_of_one_user(
    scenario: Callable[[], None], tmp_path: Path,
) -> None:
    """Each scenario holds where the private package is left out, on a history of its own."""
    program = (
        "from kiss.core import singularity\n"
        f"from {__name__} import {scenario.__name__} as scenario\n"
        "assert not singularity.installed()\n"
        "scenario()\n"
    )
    env = {
        **os.environ, "KISS_SINGULARITY": "0", "KISS_HOME": str(tmp_path),
        "PYTHONPATH": str(Path(singularity.__file__).parents[2]),
    }
    done = subprocess.run(
        [sys.executable, "-c", program], env=env, capture_output=True, text=True, timeout=300,
    )
    assert done.returncode == 0, done.stderr
    assert (tmp_path / "history.db").is_file()


def test_a_mode_allows_what_the_modes_below_it_allow() -> None:
    """The five modes are in one order, and a refusal says what a mode lacks for an action."""
    order = ["", access.READ, access.ASK, access.FULL, access.OWNER]
    for have, mode in enumerate(order):
        for need, needed in enumerate(order):
            assert access.allows(mode, needed) is (have >= need), (mode, needed)
            assert (access.refusal(mode, needed) == "") is (have >= need), (mode, needed)
    assert access.refusal("", access.READ) == access.NO_ACCESS
    assert access.refusal(access.FULL, access.OWNER) == access.OWNER_OF_ITEM_ONLY
    assert access.refusal(access.ASK, access.FULL) == access.ASK_FIRST
    assert access.refusal(access.READ, access.FULL) == access.READ_ONLY
    assert access.SHARED_MODES == ("read", "ask", "full")


def test_a_viewer_owns_the_rows_that_are_theirs() -> None:
    """The owner's rows are all but the guests'; a guest's are those under the guest's address."""
    owner, guest = access.Viewer("me@example.org", True, (ANN,)), access.Viewer(ANN, False)
    assert owner.owns("") and owner.owns("me@example.org") and owner.owns("old@example.org")
    assert not owner.owns(ANN)
    assert guest.owns(ANN) and not guest.owns("") and not guest.owns("me@example.org")
    assert not access.Viewer("", False).owns("")
    assert access.address("  Ann@Example.ORG ") == ANN
    assert access.address(None) == access.address(7) == ""


def test_a_printer_of_no_daemon_says_nothing_of_access() -> None:
    """The ``status`` frame of a printer no daemon was given to: nobody to ask, no marks."""
    frame = {"type": "status", "running": False, "tabId": "tab-x"}
    JsonPrinter().broadcast(frame)
    assert set(frame) == {"type", "running", "tabId", "ts"}
