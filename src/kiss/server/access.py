# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Who may see and use which task, chat and project.

Several people use one daemon: the owner of the machine and the users
the owner lets sign in (guests).  Everything a person starts is theirs
alone until they share it, and this module is the one place that says
what that means.  The handlers ask it; none of them decides.

A person is a :class:`Viewer`.  What a viewer may do with an object is a
mode, one of four in this order::

    ""  <  "read"  <  "full"  <  "owner"

* ``read``: list it, open and replay it, follow it live, export it.
* ``full``: also send messages to it (a new task in the chat, a
  follow-up, steering), answer its question, stop it; for a project,
  start a chat in it.
* ``owner``: also share and unshare it, delete it, rename, tag, pin and
  star it, move it between projects.  There is no re-sharing: someone
  an object is shared with cannot share it on.

The rules:

* A **chat** is its owner's (``chat_owners``: the user of its first
  task).  A chat that has no task yet is its creator's, so anybody's.
  The owner of the project a chat is in owns the chat too.  Everybody
  else has the stronger of a share of the chat and a share of its
  project.
* A **task** has the mode of its chat.  A share of the task itself
  counts for someone the chat gives no mode, and whoever sent a task
  may always read it.  A sub-agent's row is treated as the task at the
  top of its tree.
* A **project** is its creator's (``projects.user``); everybody else
  has the share of it.
* A share in full mode lets its grantee work in the folders of what is
  shared, as far as they are the sharer's to hand on: where a task the
  sharer sent ran and what the sharer's project names, for the owner
  of the machine any such folder, for a guest one in ``work`` of their
  home: never one lent to them, nor one the owner opened to every
  guest, who each have it already (:func:`shared_folders`).

Whose a row is: **a row is the owner's unless its ``user`` is a
guest's**.  The owner may have been signed in under several accounts
over time, or under none, and a row keeps the address of its day
(``''`` for rows from before users were recorded and for the
scheduler's runs); the owner must never lose sight of their own
history.  A guest's address is one that is, or once was, allowed to
sign in to this machine and is not the owner's address of today
(``Users.guests_ever``): the rows of a user the owner removed stay
private, and are theirs again when the owner lets them back in.  The
server tells this module who they are once, at its start
(:func:`set_roster`); a program that never does (the command-line
tools) has no guests, and every row is the owner's.

The data is in ``history.db`` (:mod:`kiss.agents.sorcar.persistence`);
who may sign in today is the caller's knowledge (:func:`set_share` is
given the list).
"""

from __future__ import annotations

import os
import sqlite3
import time
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from kiss.agents.sorcar import persistence
from kiss.agents.sorcar.chat_summary import NOT_SUBAGENT
from kiss.core import guest, user_context
from kiss.server import user_store

READ, FULL, OWNER = "read", "full", "owner"

NO_ACCESS = "You do not have access to this."
READ_ONLY = "This is shared with you read-only."
OWNER_OF_ITEM_ONLY = "Only its owner can do this."
UNKNOWN_USER = "That address is not a user of this machine."
OWN_SHARE = "You cannot share something with yourself."
NOT_SHAREABLE = "That cannot be shared."
FOLDER_NOT_OWN = (
    "A project of yours takes a folder inside your work folder on this machine, or one its owner "
    "opened to every user: whoever you share the project with in full mode may work in its folder."
)

KINDS = ("task", "chat", "project")
"""What can be shared: the ``kind`` of a ``shares`` row."""

_RANK = {"": 0, READ: 1, FULL: 2, OWNER: 3}

_Access = tuple[str, str]
"""A mode and, for a mode a share gives, who shared (``shares.granted_by``)."""

_NONE: _Access = ("", "")

_SHARED_WITH = (
    "SELECT object_id FROM shares WHERE grantee = ? AND mode IN ('read', 'full') AND kind = "
)
"""The ids of what is shared with one user, as SQL; the quoted kind follows.

A row whose mode is neither ``read`` nor ``full`` gives nothing, here as in :func:`_granted`.
"""

_SHARED_IN_FULL = "SELECT object_id FROM shares WHERE grantee = ? AND mode = 'full' AND kind = "
"""The ids of what one user may send messages to, as SQL; the quoted kind follows."""

_FOLDERS_IN_FULL = (
    "SELECT folder, sharer, sender FROM ("
    "SELECT t.work_dir AS folder, t.timestamp AS used, t.parent_task_id AS parent,"
    " s.granted_by AS sharer, t.user AS sender"
    " FROM shares s JOIN task_history t ON t.chat_id = s.object_id"
    " WHERE s.kind = 'chat' AND s.mode = 'full' AND s.grantee = ?"
    " UNION ALL "
    "SELECT t.work_dir, t.timestamp, t.parent_task_id, s.granted_by, t.user"
    " FROM shares s JOIN chat_summaries c ON c.project_id = s.object_id"
    " JOIN task_history t ON t.chat_id = c.chat_id"
    " WHERE s.kind = 'project' AND s.mode = 'full' AND s.grantee = ?"
    " UNION ALL "
    "SELECT t.work_dir, t.timestamp, t.parent_task_id, s.granted_by, t.user"
    " FROM shares s JOIN task_history t ON t.id = s.object_id"
    " WHERE s.kind = 'task' AND s.mode = 'full' AND s.grantee = ?"
    f" AND COALESCE(t.chat_id, '') NOT IN ({_SHARED_WITH}'chat')"
    " AND COALESCE(t.chat_id, '') NOT IN (SELECT chat_id FROM chat_summaries"
    f" WHERE project_id IN ({_SHARED_WITH}'project'))"
    ") WHERE COALESCE(folder, '') != '' AND COALESCE(parent, '') = ''"
    " GROUP BY folder, sharer, sender ORDER BY MAX(used) DESC, folder ASC"
)
"""The folders the tasks one user may send messages to ran in, as SQL: who shared and who sent each.

Of the chats shared with the user in full mode, of the chats of the
projects shared so, and of the tasks shared so in a chat that gives the
user no mode (the mode of a chat decides for its tasks); the most
recently used folder first.  The user is bound five times.
"""


class Roster(Protocol):
    """What :func:`set_roster` is given: the server's ``Users`` object, or anything like it."""

    def owner(self) -> str:
        """Return the address of the owner of this machine; empty while it is signed in nowhere."""
        ...

    def guests_ever(self) -> list[str]:
        """Return every address that is or was allowed to sign in, the owner's left out."""
        ...


_roster: Roster | None = None
"""Who the owner and the guests of this machine are; ``None`` until :func:`set_roster`."""


def set_roster(users: Roster | None) -> None:
    """Tell this module who the owner and the guests of this machine are.

    Called once where the daemon starts, with the server's ``Users``
    object.  It is asked at every :func:`viewer_of`, so a guest the
    owner allows or removes later counts from the next command on.

    Args:
        users: Something with ``owner()`` and ``guests_ever()``;
            ``None`` for no guests at all (every row is the owner's),
            which is how a program that never calls this runs.
    """
    global _roster
    _roster = users


@dataclass(frozen=True)
class Viewer:
    """Who a command or a task acts for.

    Attributes:
        user: The lower-cased e-mail address the person signed in with;
            for the owner the address the machine is signed in with,
            empty when it is signed in nowhere.
        owner: True for the owner of the machine, False for a guest.
        others: For the owner, the addresses of the guests this machine
            has or had: the rows that are not the owner's.  Empty for a
            guest.
    """

    user: str
    owner: bool
    others: tuple[str, ...] = ()

    def owns(self, row_user: str) -> bool:
        """Report whether a row recorded for *row_user* is this viewer's own.

        A guest's rows carry the guest's address; a guest without an
        address has none.  The owner's are all the others: every row
        that is not a guest's, whatever address it carries.

        Args:
            row_user: The ``user`` of a task, a chat's owner or a
                project (``""`` for a row recorded for nobody).
        """
        if self.owner:
            return row_user not in self.others
        return bool(self.user) and row_user == self.user


def _address(value: object) -> str:
    """Return *value* as addresses are stored: lower-cased, without surrounding white space."""
    return value.strip().lower() if isinstance(value, str) else ""


def viewer_of(cmd: Mapping[str, Any], tab_user: str | None = None) -> Viewer:
    """Return who the command *cmd* acts for.

    ``ServerApi.dispatch`` stamps every command it receives with
    ``user`` and ``isOwner``, overwriting whatever the client wrote, so
    a command that carries ``isOwner`` is taken at its word.  A command
    the daemon sends itself carries no ``isOwner``: it acts for the
    user of its tab.

    The owner's viewer carries the owner's address of today when the
    command names none (a scheduler's run, a page on the machine
    itself, a tab of the owner's), so that what a guest shares with
    that address reaches the owner, and the guests of the roster
    (:func:`set_roster`) as its ``others``.

    Args:
        cmd: The command.
        tab_user: The user of the command's tab (``TabRegistry.user_of``),
            read for a command without the stamps: ``""`` or ``None``
            is the owner, an address that guest.
    """
    if "isOwner" in cmd:
        user, owner = _address(cmd.get("user")), cmd["isOwner"] is True
    else:
        user = _address(tab_user)
        owner = not user
    if not owner:
        return Viewer(user, False)
    if _roster is None:
        return Viewer(user, True)
    user = user or _address(_roster.owner())
    guests = dict.fromkeys(map(_address, _roster.guests_ever()))
    return Viewer(user, True, tuple(guest for guest in guests if guest and guest != user))


def allows(mode: str, needed: str) -> bool:
    """Report whether *mode* is at least *needed* (``""`` < ``read`` < ``full`` < ``owner``).

    Args:
        mode: What a viewer has (:func:`chat_mode` and the like).
        needed: What an action takes: :data:`READ`, :data:`FULL` or :data:`OWNER`.
    """
    return _RANK[mode] >= _RANK[needed]


def refusal(mode: str, needed: str) -> str:
    """Return the text an action is refused with, or ``""`` when *mode* allows it.

    Args:
        mode: What a viewer has.
        needed: What the action takes.

    Returns:
        ``""``, or :data:`NO_ACCESS` (the viewer may not even see the
        object), :data:`OWNER_OF_ITEM_ONLY` (the action is the owner's)
        or :data:`READ_ONLY` (the object is shared read-only).
    """
    if allows(mode, needed):
        return ""
    if not mode:
        return NO_ACCESS
    return OWNER_OF_ITEM_ONLY if needed == OWNER else READ_ONLY


def _granted(share: _Access | None) -> _Access:
    """Return what a ``shares`` row gives: its mode when that is ``read`` or ``full``."""
    return share if share is not None and share[0] in (READ, FULL) else _NONE


def _stronger(first: _Access, second: _Access) -> _Access:
    """Return the stronger of two modes with their sharers; *first* when they are equal."""
    return second if _RANK[second[0]] > _RANK[first[0]] else first


def _sees_nothing(viewer: Viewer) -> bool:
    """Report whether *viewer* is a guest without an address: nothing is theirs or shared."""
    return not viewer.owner and not viewer.user


def _project_access(viewer: Viewer, project_ids: Collection[str]) -> dict[str, _Access]:
    """Return what *viewer* may do with each project of *project_ids* that exists."""
    if _sees_nothing(viewer):
        return {}
    shares = persistence._shares_to(viewer.user, "project", project_ids)
    return {
        project_id: (OWNER, "") if viewer.owns(owner) else _granted(shares.get(project_id))
        for project_id, owner in persistence._project_owners(project_ids).items()
    }


def _chat_access(viewer: Viewer, chat_ids: Collection[str]) -> dict[str, _Access]:
    """Return what *viewer* may do with each chat of *chat_ids*."""
    if _sees_nothing(viewer):
        return dict.fromkeys(chat_ids, _NONE)
    if _owns_everything(viewer):
        return dict.fromkeys(chat_ids, (OWNER, ""))
    owners = persistence._chat_owners(chat_ids)
    projects = persistence._chat_projects(chat_ids=list(chat_ids))
    project_access = _project_access(viewer, set(projects.values()))
    shares = persistence._shares_to(viewer.user, "chat", chat_ids)
    access: dict[str, _Access] = {}
    for chat_id in chat_ids:
        project = project_access.get(projects.get(chat_id, ""), _NONE)
        if chat_id not in owners or viewer.owns(owners[chat_id]) or project[0] == OWNER:
            access[chat_id] = (OWNER, "")
        else:
            access[chat_id] = _stronger(_granted(shares.get(chat_id)), project)
    return access


def _task_access(viewer: Viewer, tasks: Sequence[tuple[str, str, str]]) -> list[_Access]:
    """Return what *viewer* may do with each task of *tasks*.

    Args:
        viewer: Who asks.
        tasks: ``(task id, chat id, user)`` of rows that are no
            sub-agent's (:func:`persistence._top_level_task`).
    """
    chats = _chat_access(viewer, {chat_id for _, chat_id, _ in tasks if chat_id})
    shares = persistence._shares_to(viewer.user, "task", [task_id for task_id, _, _ in tasks])
    access: list[_Access] = []
    for task_id, chat_id, sender in tasks:
        sent = viewer.owns(sender)
        # A row in no chat (the oldest rows) is its sender's.
        chat = chats[chat_id] if chat_id else ((OWNER, "") if sent else _NONE)
        # The chat decides for its tasks: a chat lowered to read is to read, every task of it.
        mode = chat if chat[0] else _granted(shares.get(task_id))
        access.append((READ, "") if not mode[0] and sent else mode)
    return access


def chat_mode(viewer: Viewer, chat_id: str) -> str:
    """Return what *viewer* may do with chat *chat_id*: ``""``, ``read``, ``full`` or ``owner``.

    Args:
        viewer: Who asks.
        chat_id: The chat session id; one that has no task yet (a new
            chat, ``""`` included) is the asker's own.
    """
    return _chat_access(viewer, [chat_id])[chat_id][0]


def chat_modes(viewer: Viewer, chat_ids: Collection[str]) -> dict[str, str]:
    """Return what *viewer* may do with each chat of *chat_ids*, as :func:`chat_mode` does one.

    Args:
        viewer: Who asks.
        chat_ids: The chat session ids, as many as a page of rows has.
    """
    return {chat_id: mode for chat_id, (mode, _) in _chat_access(viewer, chat_ids).items()}


def task_mode(viewer: Viewer, task_id: str) -> str:
    """Return what *viewer* may do with task *task_id*: ``""``, ``read``, ``full`` or ``owner``.

    Args:
        viewer: Who asks.
        task_id: A ``task_history`` row id; a sub-agent's row stands for
            the task at the top of its tree, and an id that names no
            row is nobody's to see.
    """
    return _access_to_task(viewer, persistence._top_level_task(task_id))[0]


def _access_to_task(viewer: Viewer, top: Mapping[str, str] | None) -> _Access:
    """Return what *viewer* may do with the task whose tree has *top* at its top.

    Args:
        viewer: Who asks.
        top: What ``persistence._top_level_task`` returned: ``None``
            for an id that names no row, which is nobody's to see.
    """
    if top is None:
        return _NONE
    if _owns_everything(viewer):
        return OWNER, ""
    return _task_access(viewer, [(top["id"], top["chat_id"], top["user"])])[0]


def tab_access(viewer: Viewer, chat_id: str) -> tuple[str, str]:
    """Return what *viewer* may do in a tab that shows chat *chat_id*, and who shared it.

    The viewer's mode on the chat when they have one.  Someone who
    holds only shares of tasks of the chat sees those tasks alone: for
    them it is the mode of the latest task of the chat they may read,
    the one a message from that tab would continue.

    Args:
        viewer: The user of the tab.
        chat_id: The chat the tab shows; one that has no task yet is
            the asker's own.

    Returns:
        The mode (``""`` when the viewer may read nothing of the chat)
        and, for ``read`` and ``full``, the address of who shared.
    """
    if _owns_everything(viewer):
        return OWNER, ""
    chat = _chat_access(viewer, [chat_id])[chat_id]
    if chat[0]:
        return chat
    latest = persistence._load_latest_chat_events_by_chat_id(
        chat_id, with_events=False, visible=visible_tasks_sql(viewer),
    )
    if latest is None:
        return _NONE
    return _access_to_task(viewer, persistence._top_level_task(str(latest["task_id"])))


def may_follow(viewer: Viewer, task_id: str, runner: str) -> bool:
    """Report whether *viewer* may be sent the events of the running task *task_id*.

    Who may read a task may follow it.  A run that has no row here (it
    has not been recorded yet, or runs on another machine) is followed
    by the user it runs for alone.

    Args:
        viewer: The user of a tab.
        task_id: The id the run is streamed under.
        runner: The user the task runs for (``""`` for the owner).
    """
    if _owns_everything(viewer):
        return True
    top = persistence._top_level_task(task_id)
    if top is None:
        return viewer.owns(runner)
    return bool(_access_to_task(viewer, top)[0])


def project_mode(viewer: Viewer, project_id: str) -> str:
    """Return what *viewer* may do with project *project_id*.

    ``""``, ``read``, ``full`` or ``owner``.

    Args:
        viewer: Who asks.
        project_id: The project's id; one that names no project is
            nobody's to see.
    """
    return _project_access(viewer, [project_id]).get(project_id, _NONE)[0]


def _marks(values: Collection[object]) -> str:
    """Return one SQL placeholder per value, comma-separated."""
    return ",".join("?" * len(values))


def _owns_everything(viewer: Viewer) -> bool:
    """Report whether every row is *viewer*'s: the owner of a machine that never had a guest."""
    return viewer.owner and not viewer.others


def _own_sql(viewer: Viewer) -> tuple[str, list[object]]:
    """Return :meth:`Viewer.owns` of a row's ``user`` column as SQL, with its parameters.

    For a viewer who has rows and not all of them (neither
    :func:`_sees_nothing` nor :func:`_owns_everything`).
    """
    if viewer.owner:
        return f"COALESCE(user, '') NOT IN ({_marks(viewer.others)})", [*viewer.others]
    return "user = ?", [viewer.user]


def own_rows_sql(viewer: Viewer) -> tuple[str, list[object]]:
    """Build the filter that keeps the rows recorded for *viewer*: what they sent or typed.

    For the readers that are about a person's own work whoever they
    shared it with: the composer history, the completions and the
    spend report.

    Args:
        viewer: Who asks.

    Returns:
        An ``"AND ... "`` fragment over a ``user`` column and its
        parameters, for the ``own`` argument of the readers of
        :mod:`~kiss.agents.sorcar.persistence`; empty for the owner of
        a machine that never had a guest, whose query is then the one
        it was before there were users.
    """
    if _sees_nothing(viewer):
        return "AND 0 ", []
    if _owns_everything(viewer):
        return "", []
    own, params = _own_sql(viewer)
    return f"AND {own} ", params


def caller_rows_sql() -> tuple[str, list[object]]:
    """Build :func:`own_rows_sql` for the user the calling code runs for.

    For code that reads the history from inside a task and holds no
    command to ask :func:`viewer_of` with (an agent's own program): the
    guest's rows while a guest's task runs it, the owner's otherwise.
    """
    ctx = user_context.current()
    return own_rows_sql(viewer_of({}, ctx.user if ctx else ""))


def visible_tasks_sql(viewer: Viewer, scope: str = "") -> tuple[str, list[object]]:
    """Build the filter that keeps the ``task_history`` rows *viewer* may see.

    The rows :func:`task_mode` gives a mode other than ``""``, as SQL,
    so that a query cut by ``LIMIT`` and ``OFFSET`` pages over them.
    The column names carry no table name and the subqueries refer to
    nothing outside themselves, so the fragment fits any query whose
    unqualified ``id``, ``chat_id`` and ``user`` are those of
    ``task_history`` (aliased or not).  Meant for the rows the panels
    list, which are no sub-agent's.

    Args:
        viewer: Who asks.
        scope: ``""`` for everything the viewer may see; ``"mine"`` for
            the tasks of the chats the viewer owns; ``"shared"`` for the
            rest of what the viewer may see: what others shared with
            them.  The last two split the first in two.

    Returns:
        An ``"AND (...) "`` fragment and its parameters, for the
        ``visible`` argument of the readers of
        :mod:`~kiss.agents.sorcar.persistence`; empty where it keeps
        every row (the owner of a machine that never had a guest), so
        that query is the one it was before there were users.
    """
    if _sees_nothing(viewer) or (scope == "shared" and _owns_everything(viewer)):
        return "AND 0 ", []
    if _owns_everything(viewer):
        return "", []
    sent, sent_params = _own_sql(viewer)
    # The chats the viewer owns: theirs, or in a project of theirs; and
    # the viewer's rows of a chat that has no owner on record.
    mine = (
        f"chat_id IN (SELECT chat_id FROM chat_owners WHERE {sent})"
        " OR chat_id IN (SELECT chat_id FROM chat_summaries WHERE project_id IN"
        f" (SELECT id FROM projects WHERE {sent}))"
        f" OR ({sent} AND COALESCE(chat_id, '') NOT IN (SELECT chat_id FROM chat_owners))"
    )
    mine_params: list[object] = sent_params * 3
    if scope == "mine":
        return f"AND ({mine}) ", mine_params
    # The viewer's own rows first: most rows are, and the rest of the
    # terms is then not looked at.
    seen = f"{sent} OR {mine}"
    seen_params: list[object] = [*sent_params, *mine_params]
    if viewer.user:
        seen += (
            f" OR chat_id IN ({_SHARED_WITH}'chat')"
            " OR chat_id IN (SELECT chat_id FROM chat_summaries"
            f" WHERE project_id IN ({_SHARED_WITH}'project'))"
            f" OR id IN ({_SHARED_WITH}'task')"
        )
        seen_params += [viewer.user] * 3
    if scope == "shared":
        return f"AND (({seen}) AND ({mine}) IS NOT TRUE) ", [*seen_params, *mine_params]
    return f"AND ({seen}) ", seen_params


def visible_projects_sql(viewer: Viewer) -> tuple[str, list[object]]:
    """Build the filter that keeps the ``projects`` rows *viewer* may see.

    The projects :func:`project_mode` gives a mode other than ``""``:
    the viewer's own and those shared with the viewer.

    Args:
        viewer: Who asks.

    Returns:
        An ``"AND (...) "`` fragment over the columns of ``projects``
        and its parameters, for the ``visible`` argument of
        ``persistence._list_projects`` and ``persistence._chat_projects``;
        empty where it keeps every project.
    """
    if _sees_nothing(viewer):
        return "AND 0 ", []
    if _owns_everything(viewer):
        return "", []
    seen, params = _own_sql(viewer)
    if viewer.user:
        seen += f" OR id IN ({_SHARED_WITH}'project')"
        params.append(viewer.user)
    return f"AND ({seen}) ", params


def own_folder(user: str, folder: str) -> bool:
    """Report whether guest *user* may work in *folder* with nothing shared with them.

    In ``work`` of their home and in the folders the owner opened to
    every guest (the setting ``guest_dirs``), and in the folders inside
    those.  The answer is ``kiss.core.guest.own_folder``'s: the rule a
    task of that guest goes through (``kiss.core.guest.work_dir``),
    with the shares left out, so where a guest works and what a guest
    hands on cannot differ.  The real path decides: a name that leads
    elsewhere through a symbolic link counts as where it leads, and a
    link in place of the guest's ``work`` or of a folder the owner
    opened leads nowhere.  A name no folder can have (a NUL in it) is
    nobody's.

    Args:
        user: The guest's address; ``""`` is no guest.
        folder: The folder, as a project or a task names it.
    """
    if "\0" in folder:  # no folder has such a name; only on POSIX does ``realpath`` raise for it
        return False
    try:
        return bool(user) and bool(guest.own_folder(user_store.default().context(user), folder))
    except ValueError:  # no folder has such a name
        return False


def _handed_on(machine_owner: Viewer, sharer: str, sender: str, folder: str) -> str:
    """Return the folder a share made by *sharer* hands on for *folder*, which *sender* brought in.

    Only what the sharer brought in, with a task of their own or as the
    folder of their project, and only a folder of the sharer's own: any
    folder for the owner of the machine; for a guest one in ``work`` of
    their home, and there only where ``kiss.core.guest.own_folder``
    lets them work with nothing shared with them, so that the narrower
    rule here can take a folder away and never add one.  And only a
    name that, with ``.`` and ``..`` taken out, is the real path of its
    folder (:func:`shared_folders`): the name is resolved once, and the
    path that was judged is the one compared with the name and handed
    on.  A name no folder can have (a NUL in it) hands on nothing.

    Returns:
        The real path of the folder; ``""`` when nothing is handed on.
    """
    if "\0" in folder:  # no folder has such a name; only on POSIX does ``realpath`` raise for it
        return ""
    real = ""
    try:
        if machine_owner.owns(sharer):
            if machine_owner.owns(sender):
                real = os.path.realpath(folder)
        elif sender == sharer:
            ctx = user_store.default().context(sharer)
            real = guest.own_folder(ctx, folder)
            if not Path(real).is_relative_to(Path(os.path.realpath(ctx.home), "work")):
                real = ""
    except ValueError:  # no folder has such a name
        return ""
    return real if real == os.path.normpath(folder) else ""


def shared_folders(viewer: Viewer) -> list[str]:
    """Return the work folders of what is shared with *viewer* in full mode.

    Where a message they send to someone else's chat may run
    (``kiss.core.guest.work_dir``): the folders the tasks of the chats
    and of the tasks shared with them in full mode ran in, a chat of a
    project shared in full mode included, and the default folder of
    each such project.

    There is no re-sharing, of folders either: a share hands on a
    folder only when it is its sharer's to hand on.  The sharer brought
    it in: a task the sharer sent ran in it, or it is the default
    folder of the sharer's project; where somebody else's message to
    the chat ran, in a folder of their own or one lent to them, is not
    handed on with the chat.  And it is the sharer's own: any folder
    for the owner of the machine and, for a guest, one in ``work`` of
    their home that the rule of :func:`own_folder` lets them work in,
    so not a folder lent to that guest, not whatever path they typed as
    the folder of a project, and not a folder the owner opened to every
    guest (the setting ``guest_dirs``).  Every guest has such a folder
    already, and as the one folder the daemon found under its name
    first; a share that handed its name on gave whoever it is shared
    with the folder their own first look finds there, which may be
    another one by then.  So what a share hands on is a right to a
    name, the owner's to any and a guest's to every name in their own
    folder: the sharer may work in whichever folder is found under it.

    What is asked about is what is given.  The viewer is given the
    folder under the recorded name with ``.`` and ``..`` taken out and
    no symbolic link followed (``kiss.core.guest._may_work_in``); the
    sharer's task ran, and the sharer's right is asked, where the name
    leads with its links followed.  So a name is handed on only while
    both readings of it are one folder: the name with ``.`` and ``..``
    taken out is the real path of it.  One that leads elsewhere,
    through a link in it or through a link and back up with ``..``,
    hands on nothing: not where it leads, which whoever may write
    around the link chooses, and not the name, under which a folder
    that is not the sharer's may take the link's place.  A name no
    folder can have (a NUL in it) hands on nothing either, and keeps
    no other folder from being handed on.

    Args:
        viewer: Who asks.

    Returns:
        The folders by their real paths, each once, the most recently
        used first; none for a viewer without an address, with whom
        nothing can be shared.
    """
    if not viewer.user:
        return []
    # One SELECT, no ``_rw_lock``: see the docstring of the persistence module.
    rows = persistence._get_db().execute(_FOLDERS_IN_FULL, [viewer.user] * 5).fetchall()
    shared = [(str(row["folder"]), str(row["sharer"]), str(row["sender"] or "")) for row in rows]
    projects = persistence._list_projects(
        (f"AND id IN ({_SHARED_IN_FULL}'project') ", [viewer.user])
    )
    sharers = persistence._shares_to(viewer.user, "project", [p["id"] for p in projects])
    for project in projects:
        folder = project["settings"].get("default_work_dir")
        if isinstance(folder, str) and folder and project["id"] in sharers:
            sharer = sharers[project["id"]][1]
            shared.append((folder, sharer, sharer))
    machine_owner = viewer_of({"isOwner": True})
    handed_on = (
        _handed_on(machine_owner, sharer, sender, folder) for folder, sharer, sender in shared
    )
    return list(dict.fromkeys(real for real in handed_on if real))


def _mode(viewer: Viewer, kind: str, object_id: str) -> str:
    """Return what *viewer* may do with the task, chat or project (*kind*) *object_id*.

    As :func:`task_mode`, :func:`chat_mode` and :func:`project_mode`,
    for something that is there to be shared: ``""`` for a sub-agent's
    row (its task is what is shared) and for a chat without a task.
    """
    if kind == "task":
        top = persistence._top_level_task(object_id)
        if top is None or top["id"] != object_id:
            return ""
        return _task_access(viewer, [(object_id, top["chat_id"], top["user"])])[0][0]
    if kind == "chat":
        return chat_mode(viewer, object_id) if persistence._chat_owners([object_id]) else ""
    return project_mode(viewer, object_id)


def _owners_locked(db: sqlite3.Connection, kind: str, object_id: str) -> list[str]:
    """Return the users one of whom has to be the viewer's for :func:`_mode` to say ``owner``.

    Read on *db* under the write lock of the history, which the caller
    holds, so that what the caller writes next is about the thing these
    rows describe: one deleted meanwhile is not shared.

    Args:
        db: The calling thread's connection, in a write transaction.
        kind: ``"task"``, ``"chat"`` or ``"project"``.
        object_id: The id of the task, chat or project.

    Returns:
        The creator of a project; the owner of a chat and the creator
        of the project it is in; for a task those of its chat, or its
        sender when it is in no chat.  Empty for what is not there to
        be shared: an id that names nothing, a sub-agent's row, a chat
        without a task.
    """
    if not object_id:
        return []
    if kind == "project":
        found = db.execute("SELECT user FROM projects WHERE id = ?", (object_id,)).fetchone()
        return [] if found is None else [str(found["user"] or "")]
    chat_id = object_id
    if kind == "task":
        task = db.execute(
            "SELECT chat_id, user FROM task_history AS task WHERE id = ? AND NOT EXISTS"
            " (SELECT 1 FROM task_history WHERE id = task.parent_task_id)",
            (object_id,),
        ).fetchone()
        if task is None:
            return []
        chat_id = str(task["chat_id"] or "")
        if not chat_id:
            return [str(task["user"] or "")]
    owner = db.execute("SELECT user FROM chat_owners WHERE chat_id = ?", (chat_id,)).fetchone()
    if owner is None:
        # As ``persistence._chat_owners``: without a row, the user of the chat's oldest task.
        owner = db.execute(
            "SELECT user FROM task_history WHERE chat_id = ? "
            f"ORDER BY {NOT_SUBAGENT} DESC, timestamp ASC, rowid ASC LIMIT 1",
            (chat_id,),
        ).fetchone()
    if owner is None:
        return []
    project = db.execute(
        "SELECT user FROM projects WHERE id ="
        " (SELECT project_id FROM chat_summaries WHERE chat_id = ?)",
        (chat_id,),
    ).fetchone()
    return [str(row["user"] or "") for row in (owner, project) if row is not None]


def _write_share_locked(
    db: sqlite3.Connection, kind: str, object_id: str, grantee: str, mode: str, sharer: str,
) -> None:
    """Write one share, change its mode or end it; the caller holds the history's write lock.

    A share that was in full mode and is no longer ends what it
    allowed too (``persistence._end_follow_up_shares``): the shares of
    the tasks its grantee sent to the chats it covers.

    Args:
        db: The calling thread's connection, in a write transaction.
        kind: ``"task"``, ``"chat"`` or ``"project"``.
        object_id: The id of the task, chat or project.
        grantee: Who it is shared with: a lower-cased e-mail address.
        mode: ``"read"`` or ``"full"``; ``""`` ends the share.
        sharer: Who shares it (``shares.granted_by``).
    """
    row = (kind, object_id, grantee)
    before = db.execute(
        "SELECT mode FROM shares WHERE kind = ? AND object_id = ? AND grantee = ?", row,
    ).fetchone()
    if mode:
        db.execute(
            "INSERT INTO shares (kind, object_id, grantee, mode, granted_by, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(kind, object_id, grantee) "
            "DO UPDATE SET mode = excluded.mode, granted_by = excluded.granted_by",
            (*row, mode, sharer, time.time()),
        )
    else:
        db.execute("DELETE FROM shares WHERE kind = ? AND object_id = ? AND grantee = ?", row)
    if before is not None and before["mode"] == FULL and mode != FULL:
        persistence._end_follow_up_shares(db, kind, object_id, grantee)


def set_share(
    viewer: Viewer, kind: str, object_id: str, grantee: str, mode: str, users: Iterable[str],
) -> str:
    """Share a task, a chat or a project with a user, change how, or stop sharing it.

    Only the owner of the object may, and only with a user of this
    machine other than themselves.  That it is there and the viewer's
    is checked in the transaction that writes the share, so nothing is
    shared that was deleted meanwhile.  Taking full mode away also ends
    the shares of the tasks *grantee* sent to the chats it covered
    (:func:`_write_share_locked`).

    Args:
        viewer: Who asks.
        kind: ``"task"``, ``"chat"`` or ``"project"``.
        object_id: The id of the task, chat or project.
        grantee: The address of the user to share it with.
        mode: ``"read"`` or ``"full"``; ``""`` stops sharing it with
            *grantee* (whoever that is by now).
        users: The addresses that may sign in to this machine: its
            owner and the users the owner allows.

    Returns:
        ``""`` when done, else why not: :data:`NOT_SHAREABLE`,
        :data:`NO_ACCESS`, :data:`OWNER_OF_ITEM_ONLY`,
        :data:`UNKNOWN_USER` or :data:`OWN_SHARE`.
    """
    if kind not in KINDS or mode not in ("", READ, FULL):
        return NOT_SHAREABLE
    grantee = _address(grantee)
    wrong_grantee = ""
    if mode and (not grantee or grantee not in {_address(user) for user in users}):
        wrong_grantee = UNKNOWN_USER
    elif mode and grantee == viewer.user:
        wrong_grantee = OWN_SHARE
    db = persistence._get_db()
    with persistence._rw_lock.write_lock(), persistence._immediate_txn(db):
        owned = any(viewer.owns(user) for user in _owners_locked(db, kind, object_id))
        if owned and not wrong_grantee:
            _write_share_locked(db, kind, object_id, grantee, mode, viewer.user)
    if not owned:
        return refusal(_mode(viewer, kind, object_id), OWNER) or NO_ACCESS
    return wrong_grantee


def shares(viewer: Viewer, kind: str, object_id: str) -> list[dict[str, str]]:
    """Return who a task, a chat or a project is shared with, for its owner.

    Args:
        viewer: Who asks.
        kind: ``"task"``, ``"chat"`` or ``"project"``.
        object_id: The id of the task, chat or project.

    Returns:
        ``{"grantee", "mode"}`` dicts ordered by address; empty for
        anybody but the owner of the object.
    """
    if kind not in KINDS or _mode(viewer, kind, object_id) != OWNER:
        return []
    grantees = persistence._shares_of(kind, [object_id]).get(object_id, {})
    return [{"grantee": grantee, "mode": mode} for grantee, mode in sorted(grantees.items())]


def row_marks(viewer: Viewer, rows: list[dict[str, Any]]) -> None:
    """Say on each row of a ``history`` event whose it is and what *viewer* may do with it.

    Args:
        viewer: Who the rows are listed for.
        rows: The event's rows, each with ``id`` (its chat's id),
            ``task_id`` and ``user`` (who sent the task).  Each gets
            ``owner`` (the address of the chat's owner, ``""`` = the
            owner of the machine), ``access`` (``"owner"``, ``"full"``
            or ``"read"``; ``""`` for a row the viewer may not see),
            ``shared_by`` (``""`` for the viewer's own rows, else the
            address of who shared it with them) and ``shared_with``
            (how many users the viewer's own chat or task is shared
            with, 0 otherwise).  The owner of a machine that never
            had a guest is told without a read, so also while a write
            waits for the database: every row is theirs, ``owner`` is
            who sent it and it is shared with nobody.
    """
    if _owns_everything(viewer):
        for row in rows:
            row.update(owner=_address(row.get("user")), access=OWNER, shared_by="", shared_with=0)
        return
    tasks = [
        (str(row.get("task_id") or ""), str(row.get("id") or ""), _address(row.get("user")))
        for row in rows
    ]
    access = _task_access(viewer, tasks)
    owners = persistence._chat_owners({chat_id for _, chat_id, _ in tasks})
    own = [task for task, (mode, _) in zip(tasks, access) if mode == OWNER]
    chat_shares = persistence._shares_of("chat", {chat_id for _, chat_id, _ in own})
    task_shares = persistence._shares_of("task", {task_id for task_id, _, _ in own})
    for row, (task_id, chat_id, sender), (mode, sharer) in zip(rows, tasks, access):
        owner = owners.get(chat_id, sender)
        grantees = chat_shares.get(chat_id, {}).keys() | task_shares.get(task_id, {}).keys()
        row["owner"] = owner
        row["access"] = mode
        row["shared_by"] = "" if mode == OWNER else sharer or owner
        row["shared_with"] = len(grantees) if mode == OWNER else 0


def project_view(viewer: Viewer, project: Mapping[str, Any]) -> dict[str, Any] | None:
    """Return project *project* as *viewer* may see it.

    Args:
        viewer: Who asks.
        project: A project in the shape of
            ``persistence._project_row_to_dict``.

    Returns:
        ``None`` when the viewer may not see the project.  Else a copy
        with ``owner`` (the address of its creator, ``""`` = the owner
        of the machine), ``access`` (``"owner"``, ``"full"`` or
        ``"read"``), ``sharedBy`` (``""`` for the viewer's own, else the
        address of who shared it) and ``sharedWith`` (how many users
        the viewer's own project is shared with, 0 otherwise); the
        ``api_keys`` of its ``settings`` only for its owner.
    """
    project_id = str(project.get("id") or "")
    mode, sharer = _project_access(viewer, [project_id]).get(project_id, _NONE)
    if not mode:
        return None
    view = dict(project)
    # "" for a project deleted since its mode was read: nobody's any more.
    view["owner"] = persistence._project_owners([project_id]).get(project_id, "")
    view["access"] = mode
    view["sharedBy"] = sharer
    view["sharedWith"] = 0
    if mode == OWNER:
        grantees = persistence._shares_of("project", [project_id]).get(project_id, {})
        view["sharedWith"] = len(grantees)
    else:
        settings = project.get("settings")
        view["settings"] = {
            key: value
            for key, value in (settings.items() if isinstance(settings, Mapping) else ())
            if key != "api_keys"
        }
    return view
