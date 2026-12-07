# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for :mod:`kiss.server.access`: who may see and use what.

Three people use the machine of these tests: its owner and two guests
the owner lets sign in, Ann and Bob.  Every test records tasks, chats
and projects in a history database of its own through the daemon's own
writers (``persistence._add_task`` and the like), shares some of them
through :func:`access.set_share`, and then asks the rules and the
readers the rules filter (``persistence._load_history`` with
:func:`access.visible_tasks_sql`) what each of the three may see and do.
"""

from __future__ import annotations

import os
import sqlite3
import time
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

import kiss.agents.sorcar.persistence as th
from kiss.core import guard_proxy, user_context
from kiss.core.guest import work_dir as guest_work_dir
from kiss.core.user_config import save_config
from kiss.server import access, user_store
from kiss.tests.conftest import posix_only
from kiss.tests.server.conftest import redirect_persistence, restore_persistence

OWNER_USER = "owner@example.org"
ANN = "ann@example.org"
BOB = "bob@example.org"
USERS = [OWNER_USER, ANN, BOB]
"""Who may sign in to the machine."""

OWNER = access.Viewer(OWNER_USER, True, (ANN, BOB))
NOWHERE = access.Viewer("", True, (ANN, BOB))
"""The owner while the machine is signed in nowhere: a page on the machine itself."""
ANN_V = access.Viewer(ANN, False)
BOB_V = access.Viewer(BOB, False)

grants_a_folder = posix_only(
    "a guest is granted a folder through a descriptor of it (dir_fd, O_NOFOLLOW)"
)
"""Mark of a test in which a guest is granted a folder of ``guest_dirs`` or a shared one.

A grant is bound to its folder by a descriptor that is opened part by
part, each in the one before it and none through a link
(``kiss.core.guest._open_itself``); Windows opens no folder that way.
No guest's task runs there either, for want of a sandbox, and ``work``
of a guest's home, the one folder that is a guest's without a grant, is
covered by the tests that run everywhere.
"""


class Roster:
    """Who the owner and the guests of a machine are, as :func:`access.set_roster` takes it."""

    def __init__(self, owner: str, guests: list[str]) -> None:
        self._owner = owner
        self.guests = guests

    def owner(self) -> str:
        """Return the owner's address."""
        return self._owner

    def guests_ever(self) -> list[str]:
        """Return the guests the machine has or had."""
        return self.guests


@pytest.fixture(scope="module", autouse=True)
def _stop_the_guard_proxy() -> Iterator[None]:
    """End the proxy helper that making a guest's own work folder started (``_works_in``)."""
    yield
    guard_proxy._stop()


@pytest.fixture(autouse=True)
def _scratch_history(tmp_path: Path) -> Iterator[None]:
    """Run each test on a history database of its own, on a machine nobody told of guests."""
    saved = redirect_persistence(tmp_path)
    yield
    access.set_roster(None)
    th._close_thread_db()
    restore_persistence(saved)


def _task(
    text: str, user: str = "", chat: str = "", parent: str = "", work_dir: str = "",
) -> tuple[str, str]:
    """Record a task the way a run does and return ``(task id, chat id)``.

    Args:
        text: The task's text, which the tests tell the rows apart by.
        user: Who sent it; ``""`` for nobody (an old row, a scheduler's run).
        chat: The chat it continues; ``""`` starts one.
        parent: For a sub-agent's row, the task that dispatched it.
        work_dir: The folder it runs in.
    """
    extra: dict[str, object] = {"user": user, "work_dir": work_dir}
    if parent:
        extra["parent_task_id"] = parent
    return th._add_task(text, chat_id=chat, extra=extra)


def _project(name: str, user: str, settings: dict[str, object] | None = None) -> str:
    """Create a project of *user* and return its id."""
    return th._save_project("", name, "", settings or {}, user=user)


def _listed(viewer: access.Viewer, scope: str = "") -> set[str]:
    """Return the texts of the tasks the history lists for *viewer*."""
    visible = access.visible_tasks_sql(viewer, scope)
    return {str(entry["task"]) for entry in th._load_history(visible=visible)}


def _modes(viewer: access.Viewer, chat_id: str, *task_ids: str) -> list[str]:
    """Return what *viewer* may do with a chat and with some of its tasks, in that order."""
    return [access.chat_mode(viewer, chat_id)] + [
        access.task_mode(viewer, task_id) for task_id in task_ids
    ]


def _share(viewer: access.Viewer, kind: str, object_id: str, grantee: str, mode: str) -> str:
    """Have *viewer* share something with a user of the machine; return the refusal, if any."""
    return access.set_share(viewer, kind, object_id, grantee, mode, USERS)


def _share_of_another_release(kind: str, object_id: str, grantee: str) -> None:
    """Record a share in a mode this release does not know, as another one may have written it."""
    th._get_db().execute(
        "INSERT INTO shares (kind, object_id, grantee, mode, granted_by, created_at)"
        " VALUES (?, ?, ?, 'owner', ?, 0)",
        (kind, object_id, grantee, OWNER_USER),
    )


def _marks(viewer: access.Viewer, rows: list[dict[str, object]]) -> list[tuple[object, ...]]:
    """Return ``(owner, access, shared_by, shared_with)`` as ``row_marks`` puts them on *rows*."""
    marked = [dict(row) for row in rows]
    access.row_marks(viewer, marked)
    return [(row["owner"], row["access"], row["shared_by"], row["shared_with"]) for row in marked]


def _project_names(viewer: access.Viewer) -> list[str]:
    """Return the names of the projects the Projects page lists for *viewer*."""
    return [p["name"] for p in th._list_projects(access.visible_projects_sql(viewer))]


def _read_by_a_task() -> list[set[str]]:
    """Return the tasks each reader of an agent's own program lists for the calling code."""
    own = access.caller_rows_sql()
    readers = (
        th.user_tasks_since(0, own), th.reported_user_tasks(0, 1, own), th.tasks_matching(own=own),
    )
    return [{str(row["task"]) for row in rows} for rows in readers]


def _works_in(user: str, folder: str, shared: Iterable[str] = ()) -> bool:
    """Whether a task of the guest *user* that asks for *folder* runs there, given *shared*."""
    with user_context.use(user_store.default().context(user)):
        return guest_work_dir(folder, shared) == os.path.realpath(folder)


def _srv(*parts: str) -> str:
    """Return the name of a folder of the owner's under ``/srv``, absolute on this system.

    ``/srv/repo`` for ``_srv("repo")``; on Windows, where a name without a drive is no
    absolute path, ``C:\\srv\\repo`` for a working directory on ``C:``.
    """
    return os.path.join(os.path.realpath("/srv"), *parts)


def test_modes_are_ordered_and_a_refusal_says_what_is_missing() -> None:
    """``""`` < read < full < owner; the three texts are the ones the pages show."""
    order = ["", access.READ, access.FULL, access.OWNER]
    for have in order:
        for need in order[1:]:
            enough = order.index(have) >= order.index(need)
            assert access.allows(have, need) is enough
            assert (access.refusal(have, need) == "") is enough
    assert access.refusal("", access.READ) == access.NO_ACCESS == "You do not have access to this."
    assert access.refusal(access.READ, access.FULL) == access.READ_ONLY
    assert access.READ_ONLY == "This is shared with you read-only."
    for have in (access.READ, access.FULL):
        assert access.refusal(have, access.OWNER) == access.OWNER_OF_ITEM_ONLY
    assert access.OWNER_OF_ITEM_ONLY == "Only its owner can do this."


def test_a_row_is_the_owners_unless_it_is_a_guests() -> None:
    """Old rows, the scheduler's runs and the owner's earlier accounts stay the owner's."""
    old, old_chat = _task("from before users")
    own, own_chat = _task("the owner's", OWNER_USER)
    earlier, earlier_chat = _task("the owner's earlier account", "me@old-employer.org")
    anns, anns_chat = _task("ann's", ANN)
    gone, gone_chat = _task("of a guest the owner removed", "gone@example.org")
    owners = {"from before users", "the owner's", "the owner's earlier account"}

    # Nobody told who the guests are (the command-line tools): every row is the owner's.
    alone = access.viewer_of({"user": OWNER_USER, "isOwner": True})
    assert alone == access.Viewer(OWNER_USER, True) and alone.others == ()
    assert access.viewer_of({}, None) == access.viewer_of({}, "") == access.Viewer("", True)
    assert _listed(alone) == _listed(alone, "mine") == owners | {
        "ann's", "of a guest the owner removed",
    }
    assert _listed(alone, "shared") == set()
    assert access.task_mode(alone, anns) == "owner" and access.may_follow(alone, "unrecorded", ANN)
    for sql in (access.visible_tasks_sql, access.visible_projects_sql, access.own_rows_sql):
        assert sql(alone) == ("", [])  # the queries of before there were users

    # The server's roster: the owner's address of today, the guests it has or had.
    roster = Roster(f" {OWNER_USER.upper()} ", [ANN, "Gone@Example.org", ANN, OWNER_USER, ""])
    access.set_roster(roster)
    signed_in = access.viewer_of({"user": OWNER_USER, "isOwner": True})
    assert signed_in == access.Viewer(OWNER_USER, True, (ANN, "gone@example.org"))
    # A command that names no user (a scheduler's run, a page on the
    # machine itself, a tab of the owner's) acts for the same person.
    for nameless_cmd in ({"user": "", "isOwner": True}, {}):
        assert access.viewer_of(nameless_cmd, "") == signed_in
    assert _listed(signed_in) == _listed(signed_in, "mine") == owners
    for chat_id, task_id in ((old_chat, old), (own_chat, own), (earlier_chat, earlier)):
        assert _modes(signed_in, chat_id, task_id) == ["owner"] * 2
    # A guest's rows are not the owner's, also once the guest may no
    # longer sign in: they stay private.
    for chat_id, task_id in ((anns_chat, anns), (gone_chat, gone)):
        assert _modes(signed_in, chat_id, task_id) == ["", ""]
    assert [signed_in.owns(user) for user in ("", OWNER_USER, "x@y.org", ANN)] == [
        True, True, True, False,
    ]
    assert access.own_rows_sql(signed_in) == (
        "AND COALESCE(user, '') NOT IN (?,?) ", [ANN, "gone@example.org"],
    )
    # The roster is asked at every command: a guest allowed later counts at once.
    roster.guests.append(BOB)
    assert access.viewer_of({}).others == (ANN, "gone@example.org", BOB)

    # The owner of a machine signed in nowhere has the same rows.
    access.set_roster(Roster("", [ANN, "gone@example.org"]))
    nowhere = access.viewer_of({"user": "", "isOwner": True})
    assert nowhere == access.Viewer("", True, (ANN, "gone@example.org"))
    assert _listed(nowhere) == owners and _modes(nowhere, own_chat, own) == ["owner"] * 2

    # A guest never has them: not by an address, not for want of one, and
    # nobody is the owner for saying something other than True.
    assert access.viewer_of({}, f" {ANN.upper()} ") == ANN_V
    assert access.viewer_of({"user": OWNER_USER, "isOwner": "yes"}).owner is False
    nameless = access.viewer_of({"user": "", "isOwner": False})
    assert nameless == access.Viewer("", False)
    assert not nameless.owns("") and ANN_V.owns(ANN) and not ANN_V.owns("")
    assert _listed(ANN_V) == {"ann's"} and _listed(nameless) == set()
    for guest in (ANN_V, nameless):
        assert _modes(guest, old_chat, old) == _modes(guest, earlier_chat, earlier) == ["", ""]
        assert access.project_mode(guest, _project("Old", "")) == ""
    assert access.own_rows_sql(ANN_V) == ("AND user = ? ", [ANN])
    assert access.own_rows_sql(nameless) == ("AND 0 ", [])
    assert access.visible_projects_sql(nameless) == access.visible_tasks_sql(nameless)
    assert th._list_projects(access.visible_projects_sql(nameless)) == []


def test_a_task_reads_the_history_of_the_user_it_runs_for(tmp_path: Path) -> None:
    """The recommendations, the memory quiz and the task viewers read their user's tasks only."""
    ids = {}
    for text, user in (("the owner's", OWNER_USER), ("an old one", ""), ("ann's", ANN)):
        ids[text] = _task(text, user)[0]
        th._save_task_result("A report.", task_id=ids[text], success=True)
    owners, anns = {"the owner's", "an old one"}, {"ann's"}
    # On a machine that never had a guest every task is the owner's.
    assert _read_by_a_task() == [owners | anns] * 3

    access.set_roster(Roster(OWNER_USER, [ANN, BOB]))
    assert _read_by_a_task() == [owners] * 3
    assert th.tasks_matching(id_prefix=ids["ann's"][:8], own=access.caller_rows_sql()) == []
    for guest, tasks in ((ANN, anns), (BOB, set())):
        with user_context.use(user_context.UserContext(guest, tmp_path, tmp_path)):
            assert _read_by_a_task() == [tasks] * 3, guest


def test_without_a_share_nobody_sees_what_another_user_has() -> None:
    """Listing, dates, folders, chat headers, projects: a stranger gets none of them."""
    task_id, chat_id = _task("the owner's", OWNER_USER, work_dir="/srv/owner")
    anns, anns_chat = _task("ann's", ANN, work_dir="/home/ann")
    project_id = _project("Paper", OWNER_USER)
    th._set_chat_project(chat_id, project_id)
    project = th._get_project(project_id)
    assert project is not None

    assert _modes(BOB_V, chat_id, task_id) == _modes(BOB_V, anns_chat, anns) == ["", ""]
    assert access.project_mode(BOB_V, project_id) == ""
    assert access.project_mode(OWNER, "no-such-project") == ""
    tasks, projects = access.visible_tasks_sql(BOB_V), access.visible_projects_sql(BOB_V)
    assert th._load_history(visible=tasks) == []
    assert th._history_date_range(tasks) == (None, None)
    assert th._history_work_dirs(tasks) == []
    assert th._chat_first_tasks([chat_id, anns_chat], tasks) == {}
    assert th._list_projects(projects) == [] and th._chat_projects(projects) == {}
    assert access.project_view(BOB_V, project) is None

    # Ann has her own and the owner theirs; neither has the other's.
    assert _listed(ANN_V) == {"ann's"} and _listed(OWNER) == {"the owner's"}
    assert _modes(OWNER, anns_chat, anns) == _modes(ANN_V, chat_id, task_id) == ["", ""]
    assert th._history_work_dirs(access.visible_tasks_sql(ANN_V)) == ["/home/ann"]
    assert th._history_work_dirs(access.visible_tasks_sql(OWNER)) == ["/srv/owner"]
    assert th._chat_projects(access.visible_projects_sql(OWNER)) == {chat_id: project_id}
    # A chat nobody has started yet is whoever asks: its first task makes it theirs.
    assert access.chat_mode(BOB_V, "a-new-chat") == access.chat_mode(BOB_V, "") == "owner"


def test_the_mode_of_a_chat_decides_for_every_task_of_it() -> None:
    """A task has its chat's mode, else its own share's; a chat its own or its project's."""
    first, chat_id = _task("first", OWNER_USER)
    second, _ = _task("second", OWNER_USER, chat_id)
    project_id = _project("Paper", OWNER_USER)
    th._set_chat_project(chat_id, project_id)

    # One task alone: the rest of its chat stays out of sight.
    assert _share(OWNER, "task", first, ANN, access.READ) == ""
    assert _modes(ANN_V, chat_id, first, second) == ["", "read", ""]
    assert _listed(ANN_V) == {"first"}
    # The chat in full: every task of it, whatever the task's own share says.
    assert _share(OWNER, "chat", chat_id, ANN, access.FULL) == ""
    assert _modes(ANN_V, chat_id, first, second) == ["full"] * 3
    # The chat to read and one task in full: the chat decides, for that task too.
    assert _share(OWNER, "chat", chat_id, ANN, access.READ) == ""
    assert _share(OWNER, "task", first, ANN, access.FULL) == ""
    assert _modes(ANN_V, chat_id, first, second) == ["read"] * 3
    assert access.tab_access(ANN_V, chat_id) == ("read", OWNER_USER)
    assert _listed(ANN_V) == {"first", "second"}

    # The project alone, to read: it decides for the task shared in full as the chat did.
    assert _share(OWNER, "chat", chat_id, ANN, "") == ""
    assert _share(OWNER, "project", project_id, ANN, access.READ) == ""
    assert access.project_mode(ANN_V, project_id) == "read"
    assert _modes(ANN_V, chat_id, first, second) == ["read"] * 3
    # The project in full and the chat to read: the chat is the stronger of the two.
    assert _share(OWNER, "project", project_id, ANN, access.FULL) == ""
    assert _share(OWNER, "chat", chat_id, ANN, access.READ) == ""
    assert _modes(ANN_V, chat_id, first, second) == ["full"] * 3
    # A chat taken out of the project keeps its own share alone,
    th._set_chat_project(chat_id, "")
    assert _modes(ANN_V, chat_id, first, second) == ["read"] * 3
    # and once that is gone, the task shared in full is all Ann has of the chat.
    assert _share(OWNER, "chat", chat_id, ANN, "") == ""
    assert _modes(ANN_V, chat_id, first, second) == ["", "full", ""]

    assert _modes(BOB_V, chat_id, first, second) == [""] * 3
    assert _modes(OWNER, chat_id, first, second) == ["owner"] * 3


def test_a_message_a_full_grantee_sends_to_a_shared_chat_is_seen_by_both() -> None:
    """The chat stays its owner's; the sender keeps reading what they sent."""
    first, chat_id = _task("the owner asks", OWNER_USER)
    assert _share(OWNER, "chat", chat_id, ANN, access.FULL) == ""
    assert access.allows(access.chat_mode(ANN_V, chat_id), access.FULL)
    reply, _ = _task("ann answers", ANN, chat_id)

    assert th._chat_owners([chat_id]) == {chat_id: OWNER_USER}
    assert access.task_mode(OWNER, reply) == "owner"
    assert access.task_mode(ANN_V, reply) == "full"
    assert _listed(OWNER) == _listed(ANN_V) == {"the owner asks", "ann answers"}
    assert _listed(ANN_V, "mine") == set()
    assert _listed(ANN_V, "shared") == {"the owner asks", "ann answers"}

    # No longer shared: she may still read what she sent, and nothing else.
    assert _share(OWNER, "chat", chat_id, ANN, "") == ""
    assert _modes(ANN_V, chat_id, first, reply) == ["", "", "read"]
    assert _listed(ANN_V) == _listed(ANN_V, "shared") == {"ann answers"}
    assert _listed(OWNER) == _listed(OWNER, "mine") == {"the owner asks", "ann answers"}


def test_the_owner_of_a_project_owns_the_chats_others_start_in_it() -> None:
    """Whoever a project is shared with in full starts chats in it; they are the project's."""
    project_id = _project("Thesis", ANN)
    assert _share(ANN_V, "project", project_id, BOB, access.FULL) == ""
    assert access.project_mode(BOB_V, project_id) == "full"
    task_id, chat_id = _task("bob's chapter", BOB)
    th._set_chat_project(chat_id, project_id)

    assert _modes(ANN_V, chat_id, task_id) == _modes(BOB_V, chat_id, task_id) == ["owner"] * 2
    assert _listed(ANN_V) == _listed(ANN_V, "mine") == {"bob's chapter"}
    assert _listed(ANN_V, "shared") == set()
    # The machine's owner is one more user: a guest's project is not theirs.
    assert _listed(OWNER) == set() and access.project_mode(OWNER, project_id) == ""

    th._set_chat_project(chat_id, "")
    assert _modes(ANN_V, chat_id, task_id) == ["", ""]
    assert _modes(BOB_V, chat_id, task_id) == ["owner"] * 2


def test_a_sub_agents_row_is_treated_as_the_task_at_the_top_of_its_tree() -> None:
    """Its mode is that task's, and it is that task that is shared."""
    top, chat_id = _task("top", OWNER_USER)
    child, _ = _task("child", chat=chat_id, parent=top)
    grandchild, _ = _task("grandchild", chat=chat_id, parent=child)
    assert _share(OWNER, "task", top, ANN, access.READ) == ""

    for row in (top, child, grandchild):
        assert access.task_mode(OWNER, row) == "owner"
        assert access.task_mode(ANN_V, row) == "read"
        assert access.task_mode(BOB_V, row) == ""
    assert access.task_mode(OWNER, "no-such-task") == ""
    assert _share(OWNER, "task", child, ANN, access.FULL) == access.NO_ACCESS
    assert access.shares(OWNER, "task", child) == []
    assert access.shares(OWNER, "task", top) == [{"grantee": ANN, "mode": "read"}]


def test_only_the_owner_of_something_shares_it_or_lists_who_it_is_shared_with() -> None:
    """Someone it is shared with cannot share it on, change a share or end one."""
    task_id, chat_id = _task("mine", OWNER_USER)
    project_id = _project("Paper", OWNER_USER)

    for kind, object_id in (("task", task_id), ("chat", chat_id), ("project", project_id)):
        assert _share(OWNER, kind, object_id, ANN, access.FULL) == ""
        assert _share(ANN_V, kind, object_id, BOB, access.READ) == access.OWNER_OF_ITEM_ONLY
        assert _share(ANN_V, kind, object_id, ANN, "") == access.OWNER_OF_ITEM_ONLY
        assert _share(BOB_V, kind, object_id, BOB, access.READ) == access.NO_ACCESS
        assert _share(BOB_V, kind, object_id, ANN, "") == access.NO_ACCESS
        assert access.shares(ANN_V, kind, object_id) == access.shares(BOB_V, kind, object_id) == []
        assert _share(OWNER, kind, object_id, BOB, access.READ) == ""
        assert access.shares(OWNER, kind, object_id) == [
            {"grantee": ANN, "mode": "full"}, {"grantee": BOB, "mode": "read"},
        ]
    assert access.shares(OWNER, "folder", task_id) == []


def test_something_is_shared_with_another_user_of_this_machine_only() -> None:
    """Not with a stranger, not with oneself, and only what is there to share."""
    _, chat_id = _task("ann's", ANN)
    _, owners_chat = _task("the owner's", OWNER_USER)

    assert _share(ANN_V, "chat", chat_id, "eve@elsewhere.org", access.READ) == access.UNKNOWN_USER
    assert _share(ANN_V, "chat", chat_id, "", access.READ) == access.UNKNOWN_USER
    assert _share(ANN_V, "chat", chat_id, ANN.upper(), access.READ) == access.OWN_SHARE
    assert _share(OWNER, "chat", owners_chat, OWNER_USER, access.FULL) == access.OWN_SHARE
    assert _share(ANN_V, "folder", chat_id, BOB, access.READ) == access.NOT_SHAREABLE
    assert _share(ANN_V, "chat", chat_id, BOB, access.OWNER) == access.NOT_SHAREABLE
    for kind in access.KINDS:
        assert _share(ANN_V, kind, "no-such-thing", BOB, access.READ) == access.NO_ACCESS
    assert th._shares_of("chat", [chat_id, owners_chat, "no-such-thing"]) == {}

    # An address is taken as it is stored (lower-cased, trimmed), and the
    # owner is a user like any other.
    listed = [" BOB@example.org", OWNER_USER]
    assert access.set_share(ANN_V, "chat", chat_id, "  Bob@Example.org ", access.READ, listed) == ""
    assert _share(ANN_V, "chat", chat_id, OWNER_USER, access.FULL) == ""
    assert access.shares(ANN_V, "chat", chat_id) == [
        {"grantee": BOB, "mode": "read"}, {"grantee": OWNER_USER, "mode": "full"},
    ]
    assert access.chat_mode(OWNER, chat_id) == "full" and access.chat_mode(BOB_V, chat_id) == "read"
    assert th._shares_to(BOB, "chat", [chat_id]) == {chat_id: ("read", ANN)}


def test_the_folders_of_what_is_shared_in_full_are_where_a_grantee_may_work() -> None:
    """``shared_folders``: of chats, tasks and projects shared in full, not of those to read."""
    _, chat_id = _task("in the owner's repository", OWNER_USER, work_dir=_srv("repo"))
    _task("later, elsewhere", OWNER_USER, chat_id, work_dir=_srv("elsewhere"))
    one, one_chat = _task("one task", OWNER_USER, work_dir=_srv("one"))
    _task("its neighbour", OWNER_USER, one_chat, work_dir=_srv("neighbour"))
    _, read_chat = _task("to read", OWNER_USER, work_dir=_srv("read"))
    project_id = _project("Paper", OWNER_USER, {"default_work_dir": _srv("paper")})
    _, project_chat = _task("in the project", OWNER_USER, work_dir=_srv("paper", "draft"))
    th._set_chat_project(project_chat, project_id)
    _project("Unshared", OWNER_USER, {"default_work_dir": _srv("unshared")})
    assert access.shared_folders(ANN_V) == []

    folderless = _project("Without a folder", OWNER_USER)
    assert _share(OWNER, "project", folderless, ANN, access.FULL) == ""
    # A name no folder can have gives nothing, and keeps nothing else from being given:
    # asking where it leads used to end the whole answer with a ``ValueError``.
    nameless = _project("No such name", OWNER_USER, {"default_work_dir": _srv("pa\0per")})
    assert _share(OWNER, "project", nameless, ANN, access.FULL) == ""
    # Nor is such a name anybody's own, in a guest's folder either (Windows says where it
    # leads without a ``ValueError``, and used to hand it on and call it the guest's).
    anns = user_store.default().context(ANN).home / "work"
    assert access.own_folder(ANN, str(anns / "paper"))
    assert not access.own_folder(ANN, f"{anns}{os.sep}pa\0per")
    assert _share(OWNER, "chat", chat_id, ANN, access.FULL) == ""
    assert _share(OWNER, "task", one, ANN, access.FULL) == ""
    assert _share(OWNER, "chat", read_chat, ANN, access.READ) == ""
    assert _share(OWNER, "project", project_id, ANN, access.FULL) == ""
    assert sorted(access.shared_folders(ANN_V)) == [
        _srv("elsewhere"), _srv("one"), _srv("paper"), _srv("paper", "draft"), _srv("repo"),
    ]
    assert access.shared_folders(BOB_V) == access.shared_folders(access.Viewer("", False)) == []
    # The mode of a chat decides for its tasks: one shared in full in a chat to read is to read.
    assert _share(OWNER, "chat", one_chat, ANN, access.READ) == ""
    assert _srv("one") not in access.shared_folders(ANN_V)
    assert _share(OWNER, "chat", one_chat, ANN, "") == ""
    assert _srv("one") in access.shared_folders(ANN_V)

    # To read from now on: nowhere to work any more.
    for kind, object_id in (("chat", chat_id), ("task", one), ("project", project_id)):
        assert _share(OWNER, kind, object_id, ANN, access.READ) == ""
    assert access.shared_folders(ANN_V) == []


@grants_a_folder
def test_a_share_hands_on_only_the_folders_its_sharer_has_without_a_share(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """There is no re-sharing: a guest passes on a folder of their own, never one lent to them."""
    monkeypatch.setenv("KISS_HOME", str(tmp_path / "machine"))
    access.set_roster(Roster(OWNER_USER, [ANN, BOB]))
    work = user_store.default().context(ANN).home / "work"
    work.mkdir(parents=True)
    (work / "way-out").symlink_to(tmp_path)
    own, opened, lent = str(work / "paper"), str(tmp_path / "open"), "/srv/repo"
    Path(opened).mkdir()  # a folder that is not there is opened to nobody yet
    save_config({"guest_dirs": [opened, "relative/is/ignored", 7]})
    _, owners_chat = _task("the owner's", OWNER_USER, work_dir=lent)
    assert _share(OWNER, "chat", owners_chat, ANN, access.FULL) == ""
    assert access.shared_folders(ANN_V) == [lent]

    # Ann's chat ran in her folder, in the one lent to her and in one open to every guest;
    # her projects name those, the owner's keys, and a name of hers that leads out of her folder.
    _, anns_chat = _task("at home", ANN, work_dir=own)
    _task("in the owner's repository", ANN, anns_chat, work_dir=lent)
    _task("in the open folder", ANN, anns_chat, work_dir=f"{opened}/notes")
    assert _share(ANN_V, "chat", anns_chat, BOB, access.FULL) == ""
    typed = {
        f"{own}/draft": True, lent: False, "/home/owner/.ssh": False, opened: True,
        str(work / "way-out"): False, "work/paper": False,
    }
    for folder in typed:
        project = _project(folder, ANN, {"default_work_dir": folder})
        assert _share(ANN_V, "project", project, BOB, access.FULL) == ""
    assert {folder: access.own_folder(ANN, folder) for folder in typed} == typed
    assert not access.own_folder("", own) and not access.own_folder(BOB, own)
    assert not access.own_folder(ANN, f"{own}/no\0name")
    # Nor is a name the system cannot encode (a lone surrogate) hers, or handed on.
    assert not access.own_folder(ANN, f"{own}/no\ud800name")
    unencodable = _project("Unencodable", ANN, {"default_work_dir": f"{own}/no\ud800name"})
    assert _share(ANN_V, "project", unencodable, BOB, access.FULL) == ""
    # The open folder is not Ann's to hand on, and need not be: Bob has it as she does.
    assert sorted(access.shared_folders(BOB_V)) == sorted([own, f"{own}/draft"])
    assert _works_in(BOB, f"{opened}/notes", access.shared_folders(BOB_V))
    # What the owner shares is the owner's to hand on, wherever it is.
    assert _share(OWNER, "chat", owners_chat, BOB, access.FULL) == ""
    assert lent in access.shared_folders(BOB_V)


@grants_a_folder
def test_handing_a_folder_on_and_working_in_it_ask_one_rule(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Handing a folder on and working in it are one rule, and it follows no link.

    ``own_folder`` used to compare real paths on its own: the target of a
    link that ``guest_dirs`` names, and of a link a guest's program puts
    in place of the guest's ``work`` folder, was the guest's to hand on,
    though no task of that guest runs there.
    """
    monkeypatch.setenv("KISS_HOME", str(tmp_path / "machine"))
    access.set_roster(Roster(OWNER_USER, [ANN, BOB]))
    target, opened, linked = tmp_path / "target", tmp_path / "open", tmp_path / "linked"
    (target / "x").mkdir(parents=True)
    opened.mkdir()
    linked.symlink_to(target)
    save_config({"guest_dirs": [str(linked), str(opened)]})
    anns = user_store.default().context(ANN).home / "work"
    anns.mkdir(parents=True)
    bobs = user_store.default().context(BOB).home / "work"
    bobs.parent.mkdir(parents=True)
    bobs.symlink_to(target)
    cases = {
        (ANN, str(anns / "paper")): True,
        (ANN, str(opened / "notes")): True,
        (ANN, str(target / "x")): False,  # the name the owner opened is a link to it
        (ANN, str(linked / "x")): False,
        (BOB, str(target)): False,  # where the link in place of his work folder leads
        (BOB, str(bobs / "x")): False,
    }
    assert {case: access.own_folder(*case) for case in cases} == cases
    assert {case: _works_in(*case) for case in cases} == cases
    # A project that names such a folder hands whoever it is shared with nothing.
    for (user, folder), other in zip(cases, (BOB, BOB, BOB, BOB, ANN, ANN)):
        project = _project(folder, user, {"default_work_dir": folder})
        assert _share(access.Viewer(user, False), "project", project, other, access.FULL) == ""
    assert access.shared_folders(BOB_V) == [str(anns / "paper")]
    assert access.shared_folders(ANN_V) == []


@grants_a_folder
def test_a_folder_open_to_every_guest_is_not_handed_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A share hands on a right to a name, and a guest has that in their own folder alone.

    A folder of ``guest_dirs`` is a guest's while its name is the real
    path of the folder the daemon found there first.  A share used to
    hand its name on: whoever it was shared with was given the folder
    their own first look found under the name, which is another one,
    where the sharer may not work, once the first was moved away.
    """
    monkeypatch.setenv("KISS_HOME", str(tmp_path / "machine"))
    access.set_roster(Roster(OWNER_USER, [ANN, BOB]))
    opened = tmp_path / "open"
    notes = str(opened / "notes")
    Path(notes).mkdir(parents=True)
    save_config({"guest_dirs": [str(opened)]})
    _, chat = _task("in the open folder", ANN, work_dir=notes)
    assert _share(ANN_V, "chat", chat, BOB, access.FULL) == ""
    assert _works_in(ANN, notes)
    told = access.shared_folders(BOB_V)  # what a run of Bob's is told before it looks
    opened.rename(tmp_path / "moved")
    Path(notes).mkdir(parents=True)
    assert not _works_in(ANN, notes)
    assert not _works_in(BOB, notes, told), "BUG: Bob works where Ann, who shared it, may not"
    assert told == []


@grants_a_folder
@posix_only(".. after a symbolic link is the parent of the folder the link leads to")
def test_a_share_hands_on_the_folder_its_name_gives_the_other_user(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The sharer's right is asked for the folder the other user is given, under the same name.

    Whoever a folder is shared with is given the folder its name says
    with ``..`` taken out and no link followed.  The sharer's right
    used to be asked for where the name leads with its links followed,
    so a name that goes through a link in the guest's ``work`` and back
    up with ``..`` passed as a folder inside ``work`` and gave the
    other user a folder of the owner's.
    """
    monkeypatch.setenv("KISS_HOME", str(tmp_path / "machine"))
    access.set_roster(Roster(OWNER_USER, [ANN, BOB]))
    owners = tmp_path / "owners"
    owners.mkdir()
    work = user_store.default().context(ANN).home / "work"
    ups = len(work.relative_to(tmp_path).parts) + 1
    down = work.joinpath(*["down"] * ups)
    down.mkdir(parents=True)
    (work / "link").symlink_to(down)
    typed = f"{work}/link{'/..' * ups}/owners"
    assert (os.path.normpath(typed), os.path.realpath(typed)) == (str(owners), str(work / "owners"))
    project = _project("Shed", ANN, {"default_work_dir": typed})
    assert _share(ANN_V, "project", project, BOB, access.FULL) == ""
    assert access.own_folder(ANN, typed)  # where a task of hers that asks for it runs
    assert not _works_in(BOB, str(owners), access.shared_folders(BOB_V)), (
        "BUG: the other user works in the owner's folder"
    )
    assert access.shared_folders(BOB_V) == []

    # A name with ``..`` in it is handed on as the folder it says, and gives that one, when
    # that is where it leads: with no link in it, or through a link and back to that folder.
    (work / "notes").mkdir()
    # One that leads elsewhere through a link hands on nothing, though the link leads to a
    # folder of hers: not that folder (whoever may write around a link chooses where it
    # leads) and not the name (outside her folders, something that is not hers may take the
    # link's place).
    (work / "private").mkdir()
    doors = [work / "door", tmp_path / "door"]
    for door in doors:
        door.symlink_to(work / "private")
    for folder in (f"{work}/paper/../notes", f"{work}/door/../notes", *map(str, doors)):
        assert access.own_folder(ANN, folder)
        project = _project(folder, ANN, {"default_work_dir": folder})
        assert _share(ANN_V, "project", project, BOB, access.FULL) == ""
    handed_on = access.shared_folders(BOB_V)
    assert handed_on == [str(work / "notes")]
    assert _works_in(BOB, str(work / "notes"), handed_on)
    assert not any(_works_in(BOB, str(folder), handed_on) for folder in [work / "private", *doors])
    # The owner's names are read the same way: a task of the owner's ran where its name leads.
    _, owners_chat = _task("the owner's", OWNER_USER, work_dir=f"{owners}/sub/..")
    _task("through a link", OWNER_USER, owners_chat, work_dir=str(doors[1]))
    assert _share(OWNER, "chat", owners_chat, BOB, access.FULL) == ""
    assert sorted(access.shared_folders(BOB_V)) == sorted([str(work / "notes"), str(owners)])


def test_a_share_hands_on_no_folder_somebody_else_brought_into_the_chat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A share hands on the folders its sharer's own tasks ran in, the owner's as a guest's.

    The folder of every task of a shared chat used to be handed on under
    the sharer's name: a grantee's message that ran in the grantee's own
    folder, where a guest's run falls back to, gave that folder to
    everybody the chat is shared with.
    """
    monkeypatch.setenv("KISS_HOME", str(tmp_path / "machine"))
    carol = "carol@example.org"
    access.set_roster(Roster(OWNER_USER, [ANN, BOB, carol]))
    anns, bobs = (str(user_store.default().context(user).home / "work") for user in (ANN, BOB))
    for_bob, for_carol = os.path.join(anns, "for-bob"), os.path.join(anns, "for-carol")
    _, owners_chat = _task("the owner's", OWNER_USER, work_dir=_srv("repo"))
    for user in (ANN, BOB):
        assert _share(OWNER, "chat", owners_chat, user, access.FULL) == ""
    _task("Bob's message, run in his own folder", BOB, owners_chat, work_dir=bobs)
    assert access.shared_folders(ANN_V) == access.shared_folders(BOB_V) == [_srv("repo")]

    # Ann shares one chat with Bob and another with Carol.  Bob's message to Carol's chat
    # runs in the folder of his, which Ann lent to him alone: Carol does not get it.
    _, bobs_chat = _task("for Bob", ANN, work_dir=for_bob)
    _, carols_chat = _task("for Carol", ANN, work_dir=for_carol)
    assert _share(ANN_V, "chat", bobs_chat, BOB, access.FULL) == ""
    for user in (BOB, carol):
        shared = access.set_share(ANN_V, "chat", carols_chat, user, access.FULL, [*USERS, carol])
        assert shared == ""
    _task("Bob's message, in the folder lent to him", BOB, carols_chat, work_dir=for_bob)
    assert access.shared_folders(access.Viewer(carol, False)) == [for_carol]
    assert sorted(access.shared_folders(BOB_V)) == sorted([_srv("repo"), for_bob, for_carol])


@pytest.mark.parametrize("kind", access.KINDS)
def test_nothing_is_shared_that_is_deleted_while_it_is_being_shared(kind: str) -> None:
    """That something is the sharer's is checked in the transaction that writes the share."""
    task_id, chat_id = _task("mine", OWNER_USER)
    shared = {"task": task_id, "chat": chat_id, "project": _project("Paper", OWNER_USER)}[kind]
    # Another process deletes it, and has not committed yet.
    other = sqlite3.connect(th._DB_PATH, isolation_level=None)
    other.execute("BEGIN IMMEDIATE")
    other.execute("DELETE FROM task_history WHERE id = ?", (task_id,))
    other.execute("DELETE FROM chat_owners WHERE chat_id = ?", (chat_id,))
    other.execute("DELETE FROM projects WHERE id = ?", (shared,))
    with ThreadPoolExecutor(1) as pool:
        sharing = pool.submit(_share, OWNER, kind, shared, ANN, access.READ)
        with pytest.raises(TimeoutError):  # it waits for the deletion
            sharing.result(timeout=0.5)
        other.execute("COMMIT")
        assert sharing.result(timeout=60) == access.NO_ACCESS
    other.close()
    assert th._shares_of(kind, [shared]) == {}


def test_taking_full_mode_away_ends_what_the_grantee_wrote_into_the_chat_with_it() -> None:
    """A follow-up's own share (``_share_follow_up``) ends with the share that allowed it.

    However that share ends: it is lowered, it is removed, or the task it is of is deleted.
    """
    task_id, chat_id = _task("the owner's", OWNER_USER)
    project_id = _project("Paper", OWNER_USER)
    _, other_chat = _task("another chat of the owner's", OWNER_USER)
    elsewhere, _ = _task("ann, elsewhere", ANN, other_chat)
    assert _share(OWNER, "task", elsewhere, ANN, access.FULL) == ""

    for kind, shared in (("task", task_id), ("chat", chat_id), ("project", project_id)):
        th._set_chat_project(chat_id, project_id if kind == "project" else "")
        follow_up, _ = _task(f"ann, after the {kind} was shared", ANN, chat_id)
        assert _share(OWNER, "task", follow_up, ANN, access.FULL) == ""
        assert _share(OWNER, kind, shared, ANN, access.FULL) == ""
        # Sharing it again, or to read with somebody else, takes nothing away from Ann.
        assert _share(OWNER, kind, shared, ANN, access.FULL) == ""
        assert _share(OWNER, kind, shared, BOB, access.READ) == ""
        assert _share(OWNER, kind, shared, BOB, "") == ""
        assert th._shares_to(ANN, "task", [follow_up]) == {follow_up: ("full", OWNER_USER)}
        # To read: Ann reads what she sent, and can no longer write after it.
        assert _share(OWNER, kind, shared, ANN, access.READ) == ""
        assert th._shares_to(ANN, "task", [follow_up]) == {}
        assert access.tab_access(ANN_V, chat_id)[0] == access.task_mode(ANN_V, follow_up) == "read"
        # Removed after another follow-up of a time it was full: the same.
        assert _share(OWNER, kind, shared, ANN, access.FULL) == ""
        assert _share(OWNER, "task", follow_up, ANN, access.FULL) == ""
        assert _share(OWNER, kind, shared, ANN, "") == ""
        assert th._shares_to(ANN, "task", [follow_up]) == {}
        assert access.task_mode(ANN_V, task_id) == ""
        assert access.tab_access(ANN_V, chat_id) == ("read", "")

    # Deleted: the same.  A task that was shared to read ends nothing when it goes.
    to_read, _ = _task("the owner's, to read", OWNER_USER, chat_id)
    for shared, mode in ((task_id, access.FULL), (follow_up, access.FULL), (to_read, access.READ)):
        assert _share(OWNER, "task", shared, ANN, mode) == ""
    assert th._delete_task(to_read) == 1
    assert access.tab_access(ANN_V, chat_id) == ("full", OWNER_USER)
    assert th._delete_task(task_id) == 1
    assert th._shares_to(ANN, "task", [task_id, follow_up]) == {}
    assert access.tab_access(ANN_V, chat_id) == ("read", "")
    # What Ann wrote into a chat none of the changes covers is hers to continue as before.
    assert th._shares_to(ANN, "task", [elsewhere]) == {elsewhere: ("full", OWNER_USER)}


def test_a_share_that_is_removed_gives_nothing_any_more() -> None:
    """Ending it takes the item off the grantee's list, also once they may no longer sign in."""
    task_id, chat_id = _task("mine", OWNER_USER)
    assert _share(OWNER, "chat", chat_id, ANN, access.READ) == ""
    assert _listed(ANN_V) == {"mine"}

    assert access.set_share(OWNER, "chat", chat_id, ANN.upper(), "", [OWNER_USER]) == ""
    assert access.shares(OWNER, "chat", chat_id) == []
    assert _modes(ANN_V, chat_id, task_id) == ["", ""]
    assert _listed(ANN_V) == set()
    assert _share(OWNER, "chat", chat_id, ANN, "") == ""  # ending what is not there


def _world() -> None:
    """Record a machine's worth of chats: private ones, shared ones, in projects, without owners."""
    # The owner's: a private chat with a sub-agent, one shared to read, one
    # of which a single task is shared, and a row from before chats.
    private, chat = _task("owner private", OWNER_USER)
    _task("owner private sub-agent", chat=chat, parent=private)
    # A share whose mode this release does not know (another one wrote it) gives nothing.
    _share_of_another_release("chat", chat, BOB)
    _, shared = _task("owner shared chat", OWNER_USER)
    _task("owner shared chat, second task", OWNER_USER, shared)
    assert _share(OWNER, "chat", shared, ANN, access.READ) == ""
    one, chat = _task("owner shared task", OWNER_USER)
    _task("owner unshared task", OWNER_USER, chat)
    assert _share(OWNER, "task", one, ANN, access.FULL) == ""
    old, chat = _task("nobody's, in no chat")
    db = th._get_db()
    db.execute("UPDATE task_history SET chat_id = '' WHERE id = ?", (old,))
    db.execute("DELETE FROM chat_owners WHERE chat_id = ?", (chat,))
    # The owner's project, shared in full with Ann, who started a chat in it.
    project = _project("Owner's project", OWNER_USER)
    assert _share(OWNER, "project", project, ANN, access.FULL) == ""
    for text, user in (("owner in own project", OWNER_USER), ("ann in owner's project", ANN)):
        _, chat = _task(text, user)
        th._set_chat_project(chat, project)
    # Ann's: a private chat, a chat Bob may write to (and did), and a
    # project of hers in which Bob started a chat.
    _task("ann private", ANN)
    _, chat = _task("ann shared chat", ANN)
    assert _share(ANN_V, "chat", chat, BOB, access.FULL) == ""
    _task("bob in ann's chat", BOB, chat)
    project = _project("Ann's project", ANN)
    assert _share(ANN_V, "project", project, BOB, access.READ) == ""
    _, chat = _task("bob in ann's project", BOB)
    th._set_chat_project(chat, project)
    # Bob's: a private chat, and one whose owner an older program never recorded.
    _task("bob private", BOB)
    _, chat = _task("bob, no owner on record", BOB)
    db.execute("DELETE FROM chat_owners WHERE chat_id = ?", (chat,))
    db.commit()


@pytest.mark.parametrize(
    "viewer",
    [OWNER, NOWHERE, ANN_V, BOB_V, access.Viewer("", False)],
    ids=["owner", "owner signed in nowhere", "ann", "bob", "nameless guest"],
)
def test_mine_and_shared_split_exactly_what_a_viewer_may_see(viewer: access.Viewer) -> None:
    """The three filters list the rows the rules give a mode, the owned ones, and the rest."""
    _world()
    modes = {
        str(entry["task"]): access.task_mode(viewer, str(entry["id"]))
        for entry in th._load_history()
    }
    assert len(modes) == 14
    everything, mine, shared = (_listed(viewer, scope) for scope in ("", "mine", "shared"))

    assert everything == {task for task, mode in modes.items() if mode}
    assert mine == {task for task, mode in modes.items() if mode == "owner"}
    assert shared == everything - mine


def test_what_each_of_the_three_sees_of_a_machines_chats() -> None:
    """The lists of :func:`_world`, spelled out."""
    _world()
    owners = {
        "owner private", "owner shared chat", "owner shared chat, second task",
        "owner shared task", "owner unshared task", "nobody's, in no chat",
        "owner in own project", "ann in owner's project",
    }
    assert _listed(OWNER) == _listed(OWNER, "mine") == owners
    # The chat Ann started in the owner's project is hers and the project owner's.
    assert _listed(ANN_V, "mine") == {
        "ann private", "ann shared chat", "bob in ann's chat", "bob in ann's project",
        "ann in owner's project",
    }
    assert _listed(ANN_V, "shared") == {
        "owner shared chat", "owner shared chat, second task", "owner shared task",
        "owner in own project",
    }
    assert _listed(BOB_V, "mine") == {
        "bob private", "bob, no owner on record", "bob in ann's project",
    }
    assert _listed(BOB_V, "shared") == {"ann shared chat", "bob in ann's chat"}
    # What an older program recorded is shared by whose it is: the row in no chat by its
    # sender (nobody, so the owner), the chat without an owner on record by the user of its
    # first task.  And no id names no chat, whatever rows are in none.
    ids = {
        str(row["task"]): (str(row["id"]), str(row["chat_id"]))
        for row in th._get_db().execute("SELECT id, chat_id, task FROM task_history")
    }
    old, bobs = ids["nobody's, in no chat"][0], ids["bob, no owner on record"][1]
    assert _share(ANN_V, "task", old, BOB, access.READ) == access.NO_ACCESS
    assert _share(OWNER, "task", old, ANN, access.READ) == ""
    assert _share(ANN_V, "chat", bobs, BOB, access.READ) == access.NO_ACCESS
    assert _share(BOB_V, "chat", bobs, ANN, access.READ) == ""
    assert (access.task_mode(ANN_V, old), access.chat_mode(ANN_V, bobs)) == ("read", "read")
    for kind in access.KINDS:
        assert _share(OWNER, kind, "", ANN, access.READ) == access.NO_ACCESS


def test_a_page_of_history_is_cut_from_what_the_viewer_may_see() -> None:
    """The filter is part of the query: ``LIMIT`` and ``OFFSET`` count visible rows."""
    for number in range(9):
        _task(f"owner {number}", OWNER_USER)
        if number % 4 == 0:
            _task(f"ann {number}", ANN, work_dir=f"/home/ann/{number}")
        time.sleep(0.002)  # distinct launch times: the listing's order
    visible = access.visible_tasks_sql(ANN_V)

    pages = [
        [entry["task"] for entry in th._load_history(limit=2, offset=offset, visible=visible)]
        for offset in (0, 2, 4)
    ]
    assert pages == [["ann 8", "ann 4"], ["ann 0"], []]
    assert [entry["task"] for entry in th._load_history(query="4", visible=visible)] == ["ann 4"]
    assert th._history_work_dirs(visible) == ["/home/ann/8", "/home/ann/4", "/home/ann/0"]
    assert len(th._load_history()) == 12  # no filter: every row, as before


def test_history_rows_say_whose_they_are_and_what_the_viewer_may_do() -> None:
    """``row_marks`` on the rows of a ``history`` event: ``id`` is the chat, ``task_id`` the row."""
    first, chat_id = _task("first", OWNER_USER)
    second, _ = _task("second", OWNER_USER, chat_id)
    assert _share(OWNER, "chat", chat_id, ANN, access.FULL) == ""
    assert _share(OWNER, "task", first, BOB, access.READ) == ""
    anns, _ = _task("ann answers", ANN, chat_id)
    old, old_chat = _task("nobody's")
    private, private_chat = _task("ann private", ANN)
    rows: list[dict[str, object]] = [
        {"id": chat_id, "task_id": first, "user": OWNER_USER},
        {"id": chat_id, "task_id": second, "user": OWNER_USER},
        {"id": chat_id, "task_id": anns, "user": ANN},
        {"id": old_chat, "task_id": old, "user": ""},
        {"id": private_chat, "task_id": private, "user": ANN},
    ]

    assert _marks(OWNER, rows) == [
        (OWNER_USER, "owner", "", 2),  # Ann by the chat, Bob by the task
        (OWNER_USER, "owner", "", 1),
        (OWNER_USER, "owner", "", 1),
        ("", "owner", "", 0),
        (ANN, "", ANN, 0),  # not listed for the owner: nothing to do with it
    ]
    assert _marks(ANN_V, rows) == [
        (OWNER_USER, "full", OWNER_USER, 0),
        (OWNER_USER, "full", OWNER_USER, 0),
        (OWNER_USER, "full", OWNER_USER, 0),
        ("", "", "", 0),
        (ANN, "owner", "", 0),
    ]
    assert _marks(BOB_V, rows)[:2] == [
        (OWNER_USER, "read", OWNER_USER, 0), (OWNER_USER, "", OWNER_USER, 0),
    ]
    # Her share ended: what she sent is still hers to read, in the owner's chat.
    assert _share(OWNER, "chat", chat_id, ANN, "") == ""
    assert _marks(ANN_V, rows)[2] == (OWNER_USER, "read", OWNER_USER, 0)
    assert _marks(OWNER, rows)[1] == (OWNER_USER, "owner", "", 0)
    assert _marks(OWNER, []) == []


def test_the_owner_of_a_machine_without_guests_is_answered_while_a_write_waits() -> None:
    """Every row of a machine that never had a guest is its owner's, which takes no read.

    Another process holds the database with a change it has not committed, so a write of
    the daemon's waits for it as the process's one writer, and a read that queues behind
    that writer waits as long.  A page of history is listed meanwhile.
    """
    task_id, chat_id = _task("Paint the fence.", OWNER_USER)
    alone = access.Viewer("", True)
    rows: list[dict[str, object]] = [
        {"id": chat_id, "task_id": task_id, "user": OWNER_USER},
        {"id": "", "task_id": "", "user": ""},
    ]
    other = sqlite3.connect(th._DB_PATH, isolation_level=None)
    other.execute("BEGIN IMMEDIATE")
    other.execute("UPDATE task_history SET cost = 99 WHERE id = ?", (task_id,))
    with ThreadPoolExecutor(2) as pool:
        write = pool.submit(th._set_task_favorite, task_id, True)
        with pytest.raises(TimeoutError):  # it waits for the other process
            write.result(timeout=0.5)
        try:
            marks = pool.submit(_marks, alone, rows).result(timeout=5)
            modes = pool.submit(access.chat_modes, alone, [chat_id, "new"]).result(timeout=5)
            mode = pool.submit(access.chat_mode, alone, chat_id).result(timeout=5)
            tab = pool.submit(access.tab_access, alone, chat_id).result(timeout=5)
        finally:
            other.execute("ROLLBACK")
        assert write.result(timeout=60) is True
    other.close()
    assert marks == [(OWNER_USER, "owner", "", 0), ("", "owner", "", 0)]
    assert modes == {chat_id: "owner", "new": "owner"} and mode == "owner" and tab == ("owner", "")
    # Read from the database, as for an owner who has guests, it is the same.
    assert _marks(OWNER, rows) == marks and access.chat_modes(OWNER, [chat_id, "new"]) == modes


def test_a_project_is_shown_without_its_keys_to_a_grantee_and_not_at_all_to_a_stranger() -> None:
    """``project_view``, and the project lists the same rule filters."""
    settings = {"api_keys": {"ANTHROPIC_API_KEY": "sk-ant-owner"}, "max_budget": 7.0}
    project_id = _project("Paper", OWNER_USER, settings)
    old_id = _project("From before creators", "")
    anns_id = _project("Ann's", ANN)
    _, chat_id = _task("in the paper", OWNER_USER)
    _, anns_chat = _task("in ann's", ANN)
    th._set_chat_project(chat_id, project_id)
    th._set_chat_project(anns_chat, anns_id)
    assert _share(OWNER, "project", project_id, ANN, access.READ) == ""
    project = th._get_project(project_id)
    assert project is not None and project["settings"] == settings

    assert access.project_view(OWNER, project) == project | {
        "owner": OWNER_USER, "access": "owner", "sharedBy": "", "sharedWith": 1,
    }
    assert access.project_view(ANN_V, project) == project | {
        "owner": OWNER_USER, "access": "read", "sharedBy": OWNER_USER, "sharedWith": 0,
        "settings": {"max_budget": 7.0},
    }
    assert project["settings"] == settings  # the view is a copy
    _share_of_another_release("project", project_id, BOB)  # no such mode: nothing
    assert access.project_view(BOB_V, project) is None
    assert access.project_view(OWNER, {"id": "deleted-meanwhile", "settings": {}}) is None
    # A project from before creators were recorded is the machine owner's.
    assert access.project_mode(OWNER, old_id) == access.project_mode(NOWHERE, old_id) == "owner"
    assert access.project_mode(ANN_V, old_id) == ""

    assert _project_names(OWNER) == _project_names(NOWHERE) == ["Paper", "From before creators"]
    assert _project_names(access.Viewer("", True)) == ["Paper", "From before creators", "Ann's"]
    assert _project_names(ANN_V) == ["Paper", "Ann's"] and _project_names(BOB_V) == []
    assert th._chat_projects(access.visible_projects_sql(ANN_V)) == {
        chat_id: project_id, anns_chat: anns_id,
    }
    assert th._chat_projects(access.visible_projects_sql(OWNER)) == {chat_id: project_id}
