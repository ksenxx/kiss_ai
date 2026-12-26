# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Who may see and use which task, chat and project.

The handlers ask this module what a person may do; none of them
decides.  A person is a :class:`Viewer`.  What a viewer may do with an
object is a mode, one of five in this order::

    ""  <  "read"  <  "ask"  <  "full"  <  "owner"

* ``read``: list it, open and replay it, follow it live, export it.
* ``ask``: also write a message into it, which waits until an owner of
  the chat allows it.
* ``full``: also send messages to it, answer its question, stop it; for
  a project, start a chat in it.
* ``owner``: also share and unshare it, delete it, rename, tag, pin and
  star it, move it between projects, allow and deny the messages that
  wait in it.

A machine has one user, its owner, and the functions here are written
for that machine: the owner has the mode ``owner`` on everything that
is there, nothing is shared, no message waits for an answer, and the
SQL filters keep every row.  Somebody who is not the owner (the stamps
of a command say so, :func:`viewer_of`) is nobody such a machine knows:
no mode, no row.

An installation that has the private package
(:mod:`kiss.core.singularity`) has more users: the guests its owner
lets sign in, who share what they start with each other.  There the
package's module ``multiuser.access`` answers the calls of every
function below that is marked ``takes_over``, with the rules for
several users.  What the two modules share is defined once, here: the
modes, the texts the handlers refuse an action with, :class:`Viewer`,
and the functions that are the same for any number of users
(:func:`address`, :func:`allows`, :func:`refusal`,
:func:`budget_refusal`).  What only a
machine of several users calls (sharing, the roster of the guests, the
messages that wait to be allowed) is in the package's module alone.

The data is in ``history.db`` (:mod:`kiss.agents.sorcar.persistence`).
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import Any

from kiss.agents.sorcar import persistence
from kiss.core import singularity, user_context
from kiss.server import users

READ, ASK, FULL, OWNER = "read", "ask", "full", "owner"

NO_ACCESS = "You do not have access to this."
READ_ONLY = "This is shared with you read-only."
ASK_FIRST = "This is shared with you to write with ask: its owner allows each message."
OWNER_OF_ITEM_ONLY = "Only its owner can do this."
ASK_NO_MORE = "You need not ask here any more: send the message again."
ASK_NEEDS_CHAT = (
    "Starting a chat in this project, or putting one there, takes all permissions on it."
)
FOLDER_NOT_OWN = (
    "A project of yours takes a folder inside your work folder on this machine, or one its owner "
    "opened to every user: whoever you share the project with in full mode may work in its folder."
)

_RANK = {"": 0, READ: 1, ASK: 2, FULL: 3, OWNER: 4}

SHARED_MODES = (READ, ASK, FULL)
"""The modes a share can give: what somebody has who is not an owner of the thing."""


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


def address(value: object) -> str:
    """Return *value* as addresses are stored: lower-cased, without surrounding white space."""
    return value.strip().lower() if isinstance(value, str) else ""


def allows(mode: str, needed: str) -> bool:
    """Report whether *mode* is at least *needed*.

    In the order ``""`` < ``read`` < ``ask`` < ``full`` < ``owner``.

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
        object), :data:`OWNER_OF_ITEM_ONLY` (the action is the owner's),
        :data:`ASK_FIRST` (the object is shared to write with ask: a
        message to it becomes one that waits for its owner, and
        nothing else of ``full`` is theirs) or :data:`READ_ONLY` (the
        object is shared read-only).
    """
    if allows(mode, needed):
        return ""
    if not mode:
        return NO_ACCESS
    if needed == OWNER:
        return OWNER_OF_ITEM_ONLY
    return ASK_FIRST if mode == ASK else READ_ONLY


def _owner_mode(viewer: Viewer) -> str:
    """Return the mode *viewer* has on what is there: ``owner`` for the owner, none otherwise."""
    return OWNER if viewer.owner else ""


def _every_row(viewer: Viewer) -> tuple[str, list[object]]:
    """Return the filter over the rows *viewer* gets: all of them for the owner, none otherwise."""
    return ("", []) if viewer.owner else ("AND 0 ", [])


@singularity.takes_over("multiuser.access")
def viewer_of(cmd: Mapping[str, Any], tab_user: str | None = None) -> Viewer:
    """Return who the command *cmd* acts for.

    ``ServerApi.dispatch`` stamps every command it receives with
    ``user`` and ``isOwner``, overwriting whatever the client wrote, so
    a command that carries ``isOwner`` is taken at its word.  A command
    the daemon sends itself carries no ``isOwner``: it acts for the
    user of its tab.

    The owner's viewer of a machine of one user names no ``others``:
    every row is the owner's.  It carries the address its command is
    stamped with, and for a command that names none (a scheduler's
    run, a command the daemon makes itself, a tab of the owner's) the
    address the machine is signed in with now
    (:func:`kiss.server.users.owner_now`): a message that waits for a
    task's agent is the owner's while it was sent under that address
    (:func:`kiss.server.json_printer.owner_wrote`).

    Args:
        cmd: The command.
        tab_user: The user of the command's tab (``TabRegistry.user_of``),
            read for a command without the stamps: ``""`` or ``None``
            is the owner, an address somebody else.
    """
    if "isOwner" in cmd:
        user, owner = address(cmd.get("user")), cmd["isOwner"] is True
    else:
        user = address(tab_user)
        owner = not user
    return Viewer(user or address(users.owner_now()), True) if owner else Viewer(user, False)


@singularity.takes_over("multiuser.access")
def chat_mode(viewer: Viewer, chat_id: str) -> str:
    """Return what *viewer* may do with chat *chat_id*.

    ``""``, ``read``, ``ask``, ``full`` or ``owner``.  With one user:
    ``owner`` for the owner, whichever chat is named.

    Args:
        viewer: Who asks.
        chat_id: The chat session id; one that has no task yet (a new
            chat, ``""`` included) is the asker's own.
    """
    return _owner_mode(viewer)


@singularity.takes_over("multiuser.access")
def chat_modes(viewer: Viewer, chat_ids: Collection[str]) -> dict[str, str]:
    """Return what *viewer* may do with each chat of *chat_ids*, as :func:`chat_mode` does one.

    Args:
        viewer: Who asks.
        chat_ids: The chat session ids, as many as a page of rows has.
    """
    return dict.fromkeys(chat_ids, _owner_mode(viewer))


@singularity.takes_over("multiuser.access")
def task_mode(viewer: Viewer, task_id: str) -> str:
    """Return what *viewer* may do with task *task_id*.

    ``""``, ``read``, ``ask``, ``full`` or ``owner``.  With one user:
    ``owner`` for the owner of a task that is there.

    Args:
        viewer: Who asks.
        task_id: A ``task_history`` row id; a sub-agent's row stands for
            the task at the top of its tree, and an id that names no
            row is nobody's to see.
    """
    there = viewer.owner and persistence._top_level_task(task_id) is not None
    return OWNER if there else ""


def budget_refusal(viewer: Viewer, task_id: str, mode: str) -> str:
    """Return why *viewer* may not change what task *task_id* may spend; ``""`` when they may.

    A running task spends on the keys of the user it runs for, so what
    it may spend is that user's to change, and nobody else's.  Two may
    ask for the change: the owner of the task, and the user who sent
    it while the task is shared with them in full, as it is in a chat
    that is.  Whether the task runs, and for which of them, the
    handler of the change says, which holds the running task
    (``_cmd_set_task_budget``).  Anybody else is refused what is the
    owner's (:func:`refusal`): who has ``full`` on a task they did not
    send, and who reads a task or writes to it with ask, be it one
    they sent.

    Args:
        viewer: Who asks.
        task_id: A ``task_history`` row id; a sub-agent's row stands for
            the task at the top of its tree, whose sender it runs for.
        mode: What *viewer* may do with the task (:func:`task_mode`).
    """
    if mode == FULL:
        top = persistence._top_level_task(task_id)
        if top is not None and viewer.owns(top["user"]):
            return ""
    return refusal(mode, OWNER)


@singularity.takes_over("multiuser.access")
def tab_access(viewer: Viewer, chat_id: str) -> tuple[str, str]:
    """Return what *viewer* may do in a tab that shows chat *chat_id*, and who shared it.

    Args:
        viewer: The user of the tab.
        chat_id: The chat the tab shows; one that has no task yet is
            the asker's own.

    Returns:
        The mode (``""`` when the viewer may read nothing of the chat)
        and, for ``read``, ``ask`` and ``full``, the address of who
        shared.  With one user: ``owner`` for the owner, shared by
        nobody.
    """
    return _owner_mode(viewer), ""


@singularity.takes_over("multiuser.access")
def may_follow(viewer: Viewer, task_id: str, runner: str) -> bool:
    """Report whether *viewer* may be sent the events of the running task *task_id*.

    Who may read a task may follow it.  With one user: the owner
    follows every run, recorded yet or not.

    Args:
        viewer: The user of a tab.
        task_id: The id the run is streamed under.
        runner: The user the task runs for (``""`` for the owner).
    """
    return viewer.owner


@singularity.takes_over("multiuser.access")
def project_mode(viewer: Viewer, project_id: str) -> str:
    """Return what *viewer* may do with project *project_id*.

    ``""``, ``read``, ``ask``, ``full`` or ``owner``.  With one user:
    ``owner`` for the owner of a project that is there.

    Args:
        viewer: Who asks.
        project_id: The project's id; one that names no project is
            nobody's to see.
    """
    there = viewer.owner and project_id in persistence._project_owners([project_id])
    return OWNER if there else ""


@singularity.takes_over("multiuser.access")
def own_rows_sql(viewer: Viewer) -> tuple[str, list[object]]:
    """Build the filter that keeps the rows recorded for *viewer*: what they sent or typed.

    For the readers that are about a person's own work: the composer
    history, the completions and the spend report.

    Args:
        viewer: Who asks.

    Returns:
        An ``"AND ... "`` fragment over a ``user`` column and its
        parameters, for the ``own`` argument of the readers of
        :mod:`~kiss.agents.sorcar.persistence`.  With one user: empty
        for the owner, whose rows are all there are.
    """
    return _every_row(viewer)


def _caller() -> Viewer:
    """Return who the calling code runs for: the guest of its context, the owner outside one.

    A context is a guest's whatever address it carries: one without an
    address is a guest who has nothing, never the owner.
    """
    ctx = user_context.current()
    return viewer_of({"user": ctx.user, "isOwner": False} if ctx else {})


@singularity.takes_over("multiuser.access")
def caller_rows_sql() -> tuple[str, list[object]]:
    """Build :func:`own_rows_sql` for the user the calling code runs for.

    For code that reads the history from inside a task and holds no
    command to ask :func:`viewer_of` with (an agent's own program): the
    rows of the user whose task runs it, the owner's outside a task of
    somebody else.
    """
    return own_rows_sql(_caller())


def caller_reads(task_id: str) -> bool:
    """Return whether the user the calling code runs for may read task *task_id*.

    For a tool of an agent, which is handed the id by its model: the
    transcript the model was shown may have told it which.  The tasks
    that user may open in a page: their own and what is shared with
    them (:func:`task_mode`), for the owner as for anybody else.  An
    id that names no task is the owner's to ask about: the reader says
    itself that there is none.  The id is read as the readers of
    ``kiss.agents.sorcar.task_digest`` read it, without the white space
    around it, so that the task asked about is the task read.
    """
    task_id = str(task_id or "").strip()
    viewer = _caller()
    if viewer.owner and persistence._top_level_task(task_id) is None:
        return True
    return bool(task_mode(viewer, task_id))


@singularity.takes_over("multiuser.access")
def visible_tasks_sql(viewer: Viewer, scope: str = "") -> tuple[str, list[object]]:
    """Build the filter that keeps the ``task_history`` rows *viewer* may see.

    The rows :func:`task_mode` gives a mode other than ``""``, as SQL,
    so that a query cut by ``LIMIT`` and ``OFFSET`` pages over them.

    Args:
        viewer: Who asks.
        scope: ``""`` for everything the viewer may see; ``"mine"`` for
            the tasks of the chats the viewer owns; ``"shared"`` for the
            rest of what the viewer may see: what others shared with
            them.

    Returns:
        An ``"AND (...) "`` fragment and its parameters, for the
        ``visible`` argument of the readers of
        :mod:`~kiss.agents.sorcar.persistence`.  With one user: empty
        for the owner (it keeps every row), and one that keeps no row
        for ``"shared"``, as nothing is.
    """
    if scope == "shared":
        return "AND 0 ", []
    return _every_row(viewer)


@singularity.takes_over("multiuser.access")
def visible_chat_names_sql(viewer: Viewer) -> tuple[str, list[object]]:
    """Limit sidebar name matches to chats *viewer* may see as a whole.

    Return an ``AND`` clause over ``chat_summaries`` and its parameters.
    With one user, the owner can search every chat name.
    """
    return _every_row(viewer)


@singularity.takes_over("multiuser.access")
def visible_projects_sql(viewer: Viewer) -> tuple[str, list[object]]:
    """Build the filter that keeps the ``projects`` rows *viewer* may see.

    The projects :func:`project_mode` gives a mode other than ``""``.

    Args:
        viewer: Who asks.

    Returns:
        An ``"AND (...) "`` fragment over the columns of ``projects``
        and its parameters, for the ``visible`` argument of
        ``persistence._list_projects`` and ``persistence._chat_projects``.
        With one user: empty for the owner (it keeps every project).
    """
    return _every_row(viewer)


@singularity.takes_over("multiuser.access")
def own_folder(user: str, folder: str) -> bool:
    """Report whether guest *user* may work in *folder* with nothing shared with them.

    A machine of one user has no guest, and no folder of one.

    Args:
        user: The guest's address; ``""`` is no guest.
        folder: The folder, as a project or a task names it.
    """
    return False


@singularity.takes_over("multiuser.access")
def shared_folders(viewer: Viewer) -> list[str]:
    """Return the work folders of what is shared with *viewer* in full mode.

    Args:
        viewer: Who asks.

    Returns:
        The folders by their real paths, each once, the most recently
        used first.  With one user: none, as nothing is shared.
    """
    return []


@singularity.takes_over("multiuser.access")
def nudged(sender: str) -> list[str] | None:
    """Return whom to tell that the history of *sender* changed.

    A page is told to list its history again by an event that says
    nothing else (``tasks_updated``).  Such an event still tells that
    somebody is at work, so it is for the user whose command or task
    changed the history and for whom that user shares with.

    Args:
        sender: The user the calling code runs for, as the printer
            names its users: a guest's address, ``""`` for the owner.

    Returns:
        The users to tell, named the same way; ``None`` for every peer
        there is.  With one user: ``None``, as every peer is the owner's.
    """
    return None


@singularity.takes_over("multiuser.access")
def row_marks(viewer: Viewer, rows: list[dict[str, Any]]) -> None:
    """Say on each row of a ``history`` event whose it is and what *viewer* may do with it.

    Args:
        viewer: Who the rows are listed for.
        rows: The event's rows, each with ``id`` (its chat's id),
            ``task_id`` and ``user`` (who sent the task).  Each gets
            ``owner`` (the address of the chat's owner, ``""`` = the
            owner of the machine), ``access`` (the viewer's mode;
            ``""`` for a row the viewer may not see), ``shared_by``,
            ``shared_with``, ``shared_all``, ``shared_groups`` and
            ``requests`` (how many messages wait in the chat).  With
            one user every row is the owner's, told without a read:
            ``owner`` is who sent it, and it is shared with nobody.
    """
    mode = _owner_mode(viewer)
    for row in rows:
        row.update(
            owner=address(row.get("user")), access=mode, shared_by="", shared_with=0,
            shared_all=False, shared_groups=[], requests=0,
        )


@singularity.takes_over("multiuser.access")
def project_view(viewer: Viewer, project: Mapping[str, Any]) -> dict[str, Any] | None:
    """Return project *project* as *viewer* may see it.

    Args:
        viewer: Who asks.
        project: A project in the shape of
            ``persistence._project_row_to_dict``.

    Returns:
        ``None`` when the viewer may not see the project, or it is
        there no longer.  Else a copy with ``owner`` (the address of
        its creator, ``""`` = the owner of the machine), ``access``
        (the viewer's mode), ``sharedBy``, ``sharedWith``,
        ``sharedAll`` and ``sharedGroups``.  With one user the project
        is the owner's and shared with nobody.
    """
    project_id = str(project.get("id") or "")
    owners = persistence._project_owners([project_id])
    if not viewer.owner or project_id not in owners:
        return None
    return {
        **project, "owner": owners[project_id], "access": OWNER, "sharedBy": "",
        "sharedWith": 0, "sharedAll": False, "sharedGroups": [],
    }


@singularity.takes_over("multiuser.access")
def drop_void_writes(
    chat_ids: Collection[str] | None = None, listed: Collection[str] | None = None,
) -> list[str]:
    """Drop the waiting messages whose senders may write to their chats with ask no longer.

    Args:
        chat_ids: The chats to look in; ``None`` for every chat a
            message waits in.
        listed: Who the owner let sign in when users were taken off
            this machine; ``None`` otherwise.

    Returns:
        The chats a message was dropped from, sorted.  With one user:
        none, as no message waits.
    """
    return []
