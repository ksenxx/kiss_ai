# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Command handlers for the daemon's backend server.

Split out of ``server.py`` for organisation.  ``_CommandsMixin``
provides one ``_cmd_*`` method per frontend command type plus the
class-level ``_HANDLERS`` dispatch table consumed by
``AgentServer._handle_command``.
"""

from __future__ import annotations

import contextlib
import functools
import logging
import math
import operator
import os
import queue
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable, Collection
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from kiss.agents.sorcar import chrome_bridge, history_archive, projects
from kiss.agents.sorcar.agent_dispatch import set_reserved_budget
from kiss.agents.sorcar.machines import local_machine_name
from kiss.agents.sorcar.persistence import (
    TaskRunningError,
    _chat_project,
    _chat_projects,
    _chat_task_tree,
    _delete_chat,
    _delete_project,
    _delete_task,
    _get_project,
    _list_projects,
    _load_slash_command_usage,
    _load_task_tags,
    _next_task_parent_among,
    _record_file_usage,
    _record_model_usage,
    _record_steer_input,
    _save_project,
    _set_chat_favorite,
    _set_chat_pinned,
    _set_chat_project,
    _set_chat_summary,
    _set_project_pinned,
    _set_task_favorite,
    _set_task_pinned,
    _set_task_tags,
    _task_tree,
    _task_usage,
    _task_user,
)
from kiss.agents.sorcar.run_config import valid_budget
from kiss.agents.sorcar.sea_commands import (
    RESERVED_SUBCOMMANDS,
    SeaError,
    _split_slash_command,
    help_text_if_command,
    list_commands,
    run_picked_hook,
)
from kiss.agents.sorcar.sorcar_agent import _persisted_task_id
from kiss.agents.sorcar.task_metadata import ALL_TAGS
from kiss.core import guest, singularity, step_interrupt, tool_interrupt, user_context
from kiss.core.brand import HOME_DIR
from kiss.core.browser_handoff import is_headless_environment, open_in_default_browser
from kiss.core.models.model import Attachment
from kiss.core.utils import is_root_dir
from kiss.server import access, agent_state, office_ai, users
from kiss.server.agent_state import AgentState
from kiss.server.json_printer import (
    IdentifiedPrompt,
    OwedEcho,
    budget_of,
    continued_task_of,
    epoch_of,
    heard_user,
    name_prompts,
    origin_of,
    owed_files,
    prompt_ids_of,
    reaches_agent,
    sent_as,
    sent_by,
    user_of,
)
from kiss.server.pr_flow import PrOutcome
from kiss.server.tab_registry import OpenTabOutcome
from kiss.server.task_runner import (
    _client_task_id_of,
    _continued_task_named,
    _prompt_of,
    _result_event,
    _sender_stamps,
    _stop_requested,
    contains_task_tags,
    parse_task_tags,
    pending_attachments,
    wire_entries,
)

if TYPE_CHECKING:
    from kiss.server.browser_tab import BrowserTabService
    from kiss.server.file_index import FileIndexRegistry
    from kiss.server.json_printer import JsonPrinter
    from kiss.server.tab_registry import TabRegistry

logger = logging.getLogger(__name__)


def _own_row_of(owner: AgentState) -> str:
    """The task row *owner*'s agent writes to, ``""`` while it has none of its own.

    The agent's id counts only when it is *owner*'s registry key (the
    state is re-keyed to its row on allocation): an agent carried over
    from the tab's previous task still names THAT task's row until the
    new run allocates its own, and an event stamped with it would be
    persisted as a turn of the old task.  ``""`` is the narrow window
    between ``run()`` entry and ``_add_task``.

    MUST be called while holding :data:`agent_state.STATE_LOCK`: task
    teardown replaces and clears ``owner.agent`` under that lock.
    """
    task_id = _persisted_task_id(owner.agent)
    return task_id if task_id == owner.task_id else ""


def _reruns_after_teardown(owner: AgentState) -> bool:
    """True when a prompt queued on *owner* now can only run as the tab's next run.

    ``followup_queue_closed`` is raised once the run's subtask loop is
    over — after the agent's last step, so no pre-step drain will ever
    consume ``pending_user_messages`` again.  Whatever is queued from
    then on is picked up by ``TaskRunner._run_task``'s cleanup and
    re-submitted through ``_cmd_run`` as a fresh run on the same tab,
    which echoes the text as its own prompt; the caller therefore
    skips the steering echo (the message would otherwise appear
    twice).  A sub-agent run (``parentTaskId``), a run whose tab the
    user has closed and a run already stopped are not re-run
    (``TaskRunner._release_run_state``): a prompt that late is refused
    instead (:meth:`_CommandsMixin._route_prompt_to_owner`).

    MUST be called while holding :data:`agent_state.STATE_LOCK`.

    Args:
        owner: The running-task state that just queued the prompt.
    """
    return (
        owner.server_owned
        and owner.followup_queue_closed
        and not owner.is_subagent
        and not owner.frontend_closed
        and not _stop_requested(owner)
    )


# How many of the most recently run commands the ``/`` popup lists
# first, and the run count from which a command counts as frequent.
_RECENT_COMMANDS = 3
_FREQUENT_COMMAND_MIN_RUNS = 2

# How many prompt ids ``_CommandsMixin._prompts_taken`` remembers: a
# page asks about a prompt once its connection is back, so only the
# prompts taken during one outage have to fit.
_PROMPTS_TAKEN_KEPT = 512

# How many ``officeOpen`` commands wait for KISS Office at a time, each on
# a thread of its own (``_CommandsMixin._cmd_office_open``).
_OFFICE_OPENS_MAX = 8

# What a daemon without the private package answers to ``googleSync``.
_NO_GOOGLE_SYNC = "This installation has no sync with Google."


def _link_echo(cmd: dict[str, Any]) -> dict[str, str]:
    """Return the fields an ``officeLink`` / ``connectLink`` echoes of *cmd*.

    The page names each click with a ``request`` token and opens the
    link in the chat of that click; a busy refusal is answered at once
    and so may come before an earlier click's link.  A command that
    names no request (an older page's) gets no ``request`` back.
    """
    request = str_field(cmd, "request")
    return {"request": request} if request else {}


def sea_commands_event(
    commands: list[str], viewer: access.Viewer | None = None,
) -> dict[str, Any]:
    """Build the ``seaCommands`` event the composer's ``/`` popup renders.

    The popup lists the commands the user ran most recently first,
    then the ones run often, then the rest; both ranked lists come
    from the task history (see
    :func:`kiss.agents.sorcar.persistence._load_slash_command_usage`)
    so every surface shows the same order.

    Args:
        commands: The registered command names (``list_commands()``).
        viewer: Whose runs rank them: the user the event is built for.
            ``None`` (an event of the daemon's, for no one user) ranks
            them by every run.

    Returns:
        ``{"type": "seaCommands", "commands": [...], "recent": [...],
        "frequent": [...]}`` -- ``recent`` is the :data:`_RECENT_COMMANDS`
        most recently run registered commands, newest first;
        ``frequent`` the other registered commands run at least
        :data:`_FREQUENT_COMMAND_MIN_RUNS` times, most-run first (ties
        newest first).  Both are empty when the history cannot be read.
    """
    try:
        usage = (
            _load_slash_command_usage()
            if viewer is None
            else _load_slash_command_usage(access.own_rows_sql(viewer))
        )
    except sqlite3.Error:
        logger.warning("slash command usage unavailable", exc_info=True)
        usage = {}
    used = sorted(
        (name for name in commands if name in usage),
        key=lambda name: usage[name][1],
        reverse=True,
    )
    recent = used[:_RECENT_COMMANDS]
    frequent = sorted(
        (name for name in used[_RECENT_COMMANDS:] if usage[name][0] >= _FREQUENT_COMMAND_MIN_RUNS),
        key=lambda name: usage[name][0],
        reverse=True,
    )
    return {
        "type": "seaCommands",
        "commands": commands,
        "recent": recent,
        "frequent": frequent,
    }


# Seconds an /ask answering session may run before it is stopped.
_ASK_TIMEOUT_SECONDS = 600.0


@dataclass(frozen=True)
class _Steer:
    """A message admitted on a running task, and what its delivery after the lock needs.

    Made by :meth:`_CommandsMixin._admit_steer` under
    :data:`agent_state.STATE_LOCK`, consumed by
    :meth:`_CommandsMixin._deliver_steer` once the lock is released.
    """

    # The owner's persisted task id, to stamp the echo and the ``/ask``
    # answer with; ``""`` while the task has no row yet.
    owner_task: str
    # The owner's chat and live agent, which a ``/ask`` answering
    # session joins and is charged to.
    chat_id: str
    owner_agent: Any
    # The tab publication that fences an echo without a task id;
    # ``None`` when the owner has not announced itself yet: its
    # announcement echoes the message (``_announce_run_locked``).
    publication: int | None
    # The side channel's question; ``None`` for a queued steering message.
    ask_question: str | None = None
    # Whether the text goes into the composer's autocomplete history.
    remember: bool = True


def _ask_question_of(prompt: str) -> str:
    """Return the question of a ``/ask <question>`` message, else ``""``.

    The SEA slash-command parser decides, so ``/askme`` or a leading
    space is no ``/ask`` and a bare ``/ask`` has no question.
    """
    command = _split_slash_command(prompt)
    return command[1] if command is not None and command[0] == "ask" else ""


def _waiting_steers(owner: AgentState, prompt_ids: list[str]) -> list[int]:
    """Return where the messages sent under *prompt_ids* wait in *owner*'s queue.

    A message typed into a running task waits in
    ``pending_user_messages`` until the agent's next model step reads
    it; the page names it by the ids it was sent under.  A message sent
    without an id is never named.

    MUST be called while holding :data:`agent_state.STATE_LOCK`.

    Args:
        owner: The running task's state.
        prompt_ids: The ids a command or an echo names.

    Returns:
        The indexes into ``pending_user_messages`` (and the
        index-aligned ``pending_user_attachments``), ascending.
    """
    named = set(prompt_ids)
    return [
        index
        for index, message in enumerate(owner.pending_user_messages)
        if named.intersection(prompt_ids_of(message))
    ]


def _flag_waiting(echo: dict[str, Any], owner: AgentState | None, prompt: object) -> None:
    """Flag *echo*, the steering echo of *prompt*, ``queued`` while the message waits.

    ``queued`` tells the chat page that the agent has not read the
    message yet, so it can still be deleted or forced (a
    ``steer_settled`` event ends that).  Decided when the echo is sent,
    under the lock it is broadcast under: a message the agent read
    since it was admitted is not flagged.

    MUST be called while holding :data:`agent_state.STATE_LOCK`.

    Args:
        echo: The ``prompt`` event about to be broadcast.
        owner: The running task the message was typed into, if it
            still runs.
        prompt: The message, which carries the ids it was sent under.
    """
    if owner is not None and _waiting_steers(owner, prompt_ids_of(prompt)):
        echo["queued"] = True


STEER_EDIT_EMPTY = "A message cannot be empty: delete it instead."
STEER_EDIT_GONE = "This message waits no longer: it was not edited."
STEER_EDIT_SENDER_ONLY = "Only who wrote a message can edit it."
"""Why ``editSteerMessage`` is refused (``_cmd_edit_steer_message``)."""


def _reworded(message: object, text: str) -> IdentifiedPrompt:
    """Return the queued *message* reading *text* instead.

    What the message was sent with stays: the ids its page names it by,
    the task it continues, its sender, its budget and its origin.

    Args:
        message: A message of ``pending_user_messages``.
        text: Its new words.
    """
    return IdentifiedPrompt(
        text, tuple(prompt_ids_of(message)), continued_task_of(message), user_of(message),
        epoch_of(message), budget_of(message), origin_of(message),
    )


def _parse_int(value: Any) -> int | None:
    """Parse a frontend-supplied JSON value as an int.

    Guarded parse for int-typed command fields (e.g. the history
    pager's ``offset`` / ``generation`` / ``limit``) so malformed
    payloads (e.g. ``"offset": "abc"``) are ignored instead of
    raising out of the command handler, which would log a traceback
    and drop the command (the transport keeps the connection either
    way).

    Args:
        value: Arbitrary value taken from a client command dict.

    Returns:
        The parsed int, or ``None`` when the value is missing or not
        int-coercible.
    """
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        # OverflowError: JSON ``1e400`` arrives as infinity.
        return None


def _stop_names_another_run(cmd: dict[str, Any], state: AgentState) -> bool:
    """Whether the ``stop`` *cmd* names, by its start, another run than the one *state* executes.

    A page sends the start of the run its tab showed as Stop was
    pressed (``runStartTs``: the ``startTs`` of that run's status).  A
    Stop that names none (a client other than the page, a status that
    carried no start) is for whatever runs, and so is one that reaches
    a state without a stamp (a sub-agent's: ``AgentState.run_start_ms``).
    """
    named = _parse_int(cmd.get("runStartTs"))
    return bool(named) and 0 < state.run_start_ms != named


def _parse_scale(value: Any) -> float:
    """Parse the device pixel ratio a frontend reports with a browser tab's size.

    Args:
        value: The ``scale`` of a ``browserViewport`` command.

    Returns:
        The ratio when it is a finite number of at least 1, else 1.0:
        a client that does not report one (an older page, an older
        daemon forwarding for its clients) is streamed at one pixel per
        CSS pixel, as every client was.
    """
    try:
        scale = float(value)
    except (TypeError, ValueError, OverflowError):
        # OverflowError: an integer too long for a float.
        return 1.0
    return scale if math.isfinite(scale) and scale >= 1 else 1.0


def _parse_time(value: Any) -> float:
    """Parse a frontend-supplied JSON value as a time in seconds, ``0.0`` when it is not one.

    The guarded parse behind ``getInputHistory``'s ``since`` (a
    ``newest`` the daemon reported): a malformed or missing value
    means the whole list, as a request without one.

    Args:
        value: Arbitrary value taken from a client command dict.
    """
    if isinstance(value, bool):
        return 0.0
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError):
        # OverflowError: a JSON integer too large for a float.
        return 0.0
    return parsed if math.isfinite(parsed) and parsed > 0 else 0.0


def _opt_str(value: Any) -> str | None:
    """Return *value* when it is a non-empty string, else ``None``.

    Used to validate frontend-supplied ids (e.g. ``taskId``) so
    malformed payloads are ignored instead of raising out of a
    command handler.

    Args:
        value: Arbitrary value taken from a client command dict.

    Returns:
        The non-empty string, or ``None`` otherwise.
    """
    return value if isinstance(value, str) and value else None


def str_field(payload: dict[str, Any], key: str) -> str:
    """Return ``payload[key]`` when it is a string, else ``""``.

    A client payload is untrusted JSON: a field of another type reads
    as absent instead of flowing into a path, a lookup or a reply.

    Args:
        payload: A client command or message.
        key: The field to read.
    """
    value = payload.get(key, "")
    return value if isinstance(value, str) else ""


def _stored_machine() -> str:
    """Return ``last_machine`` as ``config.json`` holds it (``""``, this machine, when unset).

    Read strictly, as ``save_config`` reads the file it merges into:
    :func:`~kiss.core.user_config.load_config` takes a file that cannot
    be read for the defaults, which name this machine.

    Raises:
        OSError: The file is there but cannot be read.
    """
    from kiss.core.user_config import CONFIG_PATH, _read_stored_config, sanitize_config

    stored = sanitize_config(_read_stored_config(CONFIG_PATH, strict=True))
    return str(stored.get("last_machine", ""))


def _open_external_report(url: str) -> dict[str, Any]:
    """Open *url* in the user's default browser; the ``openExternalResult`` fields."""
    return {"opened": open_in_default_browser(url, once=False)}


def broadcast_to_conn(
    printer: Any,
    event: dict[str, Any],
    conn_id: str,
) -> None:
    """Broadcast *event* on *printer*, stamped with *conn_id* when non-empty.

    Stamping ``connId`` makes the printer deliver the event ONLY to the
    requesting connection (the browser tab whose user triggered the
    command), so one tab's request never repaints — or pops a banner
    in — another tab's UI; ``""`` broadcasts to all.
    Shared by :meth:`_CommandsMixin._broadcast_to_conn` and
    ``RemoteAccessServer._broadcast_to_conn`` (web_server.py).

    Args:
        printer: Any printer exposing ``broadcast(event)``.
        event: The event payload to broadcast (mutated in place).
        conn_id: Requesting connection id (``""`` reaches all).
    """
    if conn_id:
        event["connId"] = conn_id
    printer.broadcast(event)


def request_generation(
    cmd: dict[str, Any], field: str = "generation", *, of_link: bool = False,
) -> int:
    """Return the ``generation`` *cmd* carries, 0 when none (or malformed).

    A machine link stamps its requests with a generation of its own
    (``machines.MachineLink.request``) and takes only the frame echoing
    it as the answer: a reply type the daemon also pushes unasked
    (``myModelsData`` for another client's edit, ``machines`` for a
    registry change) echoes it to the requester, so a pushed frame, or
    the late answer to an earlier request, never passes for the
    answer.  A page stamps some of its requests the same way (its
    machine adds, since two unnamed adds pend under one key and the
    subpanel tells their answers apart by generation; its history and
    model-list requests); a command that carries none gets its reply
    unstamped, as before.  Echoed to the requester only: links and
    pages count from 0 each, so another client's number may be the
    same.

    What refuses a command repeats the number as well, to a machine
    alone (*of_link*; :func:`refusal_event`, ``ServerApi.dispatch``).
    A command that has no reply (``recordFileUsage``) is not waited
    for: its refusal may still be on its way when the link sends its
    next request.  Naming no request, it was taken for the answer to
    that one, and the owner of the machine that asked was told what
    this daemon had refused somebody else.  A page is sent a refusal
    without the number, as before: it counts its requests kind by
    kind, and reads the number of an ``error`` as that of a
    custom-model save.

    Args:
        cmd: The command.
        field: The field that holds the generation (a Skills list's
            refresh stamps ``listGeneration``, apart from its searches).
        of_link: Return 0 unless a registered machine sent *cmd*: one
            the transport stamped ``peerMachine``, as it stamps every
            command of a connection that the key of a registered
            machine admitted, and no other.

    Returns:
        The generation, 0 for none.
    """
    if of_link and "peerMachine" not in cmd:
        return 0
    return _parse_int(cmd.get(field, 0)) or 0


_MACHINE_SECRETS = ("remote_password", "custom_api_key", "custom_headers", "tunnel_token")
"""The settings of ``config.json`` that hold a credential of the machine.

The owner's: the ``configData`` of a guest carries none of them.
"""


def _save_api_keys(cmd: dict[str, Any]) -> None:
    """Store the API keys a ``saveConfig`` carries in the key store of whoever is current.

    The owner's go to the machine's store, a guest's to the guest's own
    (``user_config.save_api_key``).  An empty value deletes the key.

    Args:
        cmd: The ``saveConfig`` command; ``apiKeys`` maps key names to
            values, and anything else there is skipped.
    """
    from kiss.core.user_config import save_api_key

    api_keys = cmd.get("apiKeys", {})
    if not isinstance(api_keys, dict):
        return
    for key_name, key_value in api_keys.items():
        if isinstance(key_name, str) and isinstance(key_value, str):
            save_api_key(key_name, key_value)


def _my_models_event(models: list[dict[str, str]], generation: int) -> dict[str, Any]:
    """Return a ``myModelsData`` event listing *models*, echoing *generation* when not 0."""
    event: dict[str, Any] = {"type": "myModelsData", "models": models}
    if generation:
        event["generation"] = generation
    return event


_NO_TAGS_TO_EDIT = "This task has no tags to edit: it is still running or was deleted."
_TAGS_CHANGED_MEANWHILE = (
    "This task's tags were changed meanwhile, in another window: its tags are shown as stored."
)


def _task_tags_refusal(tags: Any) -> str:
    """Return why *tags* cannot be a task's new tags, in one sentence (``""``: they can).

    A task carries names of :data:`~kiss.agents.sorcar.task_metadata.ALL_TAGS`
    only, and at least one: an empty ``tags`` column marks a row not
    finalized (:func:`~kiss.agents.sorcar.persistence._set_task_tags`).

    Args:
        tags: The ``tags`` field of a ``setTaskTags`` command.
    """
    if not isinstance(tags, list) or not tags:
        return "A task keeps at least one tag."
    for tag in tags:
        if tag not in ALL_TAGS:
            return f"There is no tag named {tag}."
    return ""


def _read_task_tags(task_id: str, running: set[str]) -> tuple[list[str], bool, str]:
    """Return the tags of task row *task_id*, whether they are editable, and the read's failure.

    *running* are the tasks this daemon runs, for
    :func:`~kiss.agents.sorcar.persistence._load_task_tags`.  A history
    that cannot be read is answered, as a task without tags and the
    failure in one sentence (``""`` when the read worked): a machine
    link would wait out its timeout for a missing answer.
    """
    try:
        return *_load_task_tags(task_id, running), ""
    except (sqlite3.Error, OSError) as e:
        logger.warning("Could not read the tags of task %s", task_id, exc_info=True)
        return [], False, f"Could not read the task's tags: {e}."


def _task_tags_event(
    task_id: str, tags: list[str], editable: bool, error: str = ""
) -> dict[str, Any]:
    """Return the ``taskTags`` event of a task, for the Task Info line's Tags row.

    ``allTags`` is every name a task can carry
    (:data:`~kiss.agents.sorcar.task_metadata.ALL_TAGS`, in its order)
    and ``editable`` whether the row takes a ``setTaskTags``: it has
    tags and its task is over (a task still running gets its tags when
    it ends; the ones a backfill gave it meanwhile are shown as they are).

    Args:
        task_id: The ``task_history`` row id the command named.
        tags: The tags stored on the row.
        editable: Whether the row takes a ``setTaskTags``
            (:func:`~kiss.agents.sorcar.persistence._load_task_tags`).
        error: Why the command this answers failed, in one sentence (``""``: it did not).
    """
    event: dict[str, Any] = {
        "type": "taskTags", "taskId": task_id, "tags": tags,
        "allTags": list(ALL_TAGS), "editable": editable,
    }
    if error:
        event["error"] = error
    return event


# Why a ``setTaskBudget`` changed nothing.
BUDGET_NOT_A_BUDGET = "The budget must be a number above zero."
BUDGET_NOT_RUNNING = "This task is not running: its budget cannot be changed."


def task_budget_event(
    cmd: dict[str, Any], max_budget: float | None, error: str = ""
) -> dict[str, Any]:
    """Return the ``taskBudget`` answer to the ``setTaskBudget`` command *cmd*.

    Args:
        cmd: The command: its ``taskId`` is echoed, and so is the
            ``generation`` of a machine link's (:func:`request_generation`).
        max_budget: The budget (USD) the task runs under after the
            command; ``None`` when it does not run on this daemon.
        error: Why the command changed nothing, in one sentence (``""``: it did).
    """
    event: dict[str, Any] = {
        "type": "taskBudget", "taskId": str(cmd.get("taskId") or ""), "maxBudget": max_budget,
    }
    if error:
        event["error"] = error
    if generation := request_generation(cmd):
        event["generation"] = generation
    return event


# Each held from reading its list off the home directory until the
# list is handed to the printer, so the lists reach a client in the
# order they were read: one read earlier and sent later (two edits
# ending together, a ``get`` answered after an edit's broadcast) would
# leave a panel showing the older file.
_MY_MODELS_PUBLISH_LOCK = threading.Lock()
_TRICKS_PUBLISH_LOCK = threading.Lock()
# Each held by a command from its first read or write of the rows it
# reports until its last event about them is handed to the printer, so
# what a page is sent last is what the database holds: a ``getProjects``
# or ``getTaskTags`` answer read before another page's change and sent
# after that change's event left the asking page on the older rows.
# The projects' lock is reentrant for ``locked_call``: a run's thread,
# which a Stop is injected into, takes it too (``_move_chat_to_project``).
_PROJECTS_PUBLISH_LOCK = threading.RLock()
_TASK_TAGS_PUBLISH_LOCK = threading.Lock()
# Held by ``setTaskBudget`` from its change of a task's budget until
# its answer is handed to the printer.  The budget the task's agent
# takes and what its caller's job holds for it are one step: a second
# change taken between the two would be whole first, and the first
# would then leave the caller holding the older amount for a sub-task
# that may spend the newer one.  A page is also sent its answer before
# the settings a later change publishes, so the budget it is sent last
# is the task's.
_TASK_BUDGET_LOCK = threading.Lock()
# Held where chats are shared between users, while a message written
# with ask is recorded to wait, and while a waiting one is allowed,
# denied or withdrawn: two answers to one message, or a second message
# of a user who has one waiting, are decided one after the other.  Held
# too while what takes the right to ask away is written and the
# messages it made void are dropped (a share, a chat's project), so
# that no second command gives the right back in between.  Taken before
# ``_state_lock`` and the projects' lock, never while holding either.
_WRITE_REQUESTS_LOCK = threading.Lock()


def broadcast_tricks_data(printer: Any, conn_id: str) -> None:
    """Read the Inject promptlet list of whoever is current and send it as ``tricksData``.

    Read and send are one hold of the promptlet publication lock, so
    whoever reads the list later also sends it later: call this from a
    worker thread rather than reading the list there and sending it
    from the event loop afterwards.  The list is the caller's own (the
    owner's, or that of the guest whose context the caller is in), and
    so are the pages it reaches: the printer sends an event that names
    no connection to the pages of the user the calling code runs for
    (``WebPrinter._send_global``), never to another user's.

    Every list says that this daemon answers a stamped add or edit with
    a ``trickResult`` (``trickResults``, see
    ``_CommandsMixin._edit_my_injection``): a page then takes no list,
    which may be another window's, for the answer to one of its own.

    Args:
        printer: Any printer exposing ``broadcast(event)``.
        conn_id: The connection to answer alone (``""`` reaches every
            page of that user).
    """
    from kiss.server.tricks import read_tricks_data

    with _TRICKS_PUBLISH_LOCK:
        event = {"type": "tricksData", "trickResults": True, **read_tricks_data()}
        broadcast_to_conn(printer, event, conn_id)


def _any_running(task_ids: list[str], chat_id: str = "") -> bool:
    """Whether a live agent state runs one of *task_ids* (or a task of *chat_id*).

    A sub-task that has not allocated its ``task_history`` row yet is
    known only by its parent (``state.parent_task_id``): it counts when
    its parent is among *task_ids*.

    Args:
        task_ids: The persisted task ids a delete would remove.
        chat_id: A chat whose running tasks count too (a run that has
            no ``task_history`` row yet is known by its chat alone).
    """
    wanted = set(task_ids)
    for state in agent_state.snapshot():
        if not state.running():
            continue
        if (
            state.task_id in wanted
            or (state.parent_task_id or "") in wanted
            or (chat_id and state.chat_id == chat_id)
        ):
            return True
    return False


PROMPT_COMMANDS = frozenset({"run", "submit", "appendUserMessage"})
"""The commands that carry what a user typed into a composer.

A refused one is answered with the ``prompt_refused`` error, which puts
the text back into its composer (:meth:`_CommandsMixin._refuse_message`);
any other refused command is answered with :func:`refusal_event`."""


QUESTION_CLOSED = "That question is open no longer."
"""Why an answer that no question takes is refused (:meth:`_CommandsMixin._cmd_user_answer`)."""


def refusal_event(cmd: dict[str, Any], text: str) -> dict[str, Any]:
    """Return the ``error`` event that refuses *cmd* for the reason *text*.

    A refused answer (``userAnswer``) is named, wherever it is refused:
    ``code: "answer_refused"``, the ``answerId`` its sender gave it and
    the ``questionId`` it answered (each ``""`` when it named none).
    A page empties its text box when it sends an answer, on what it
    was told of its user, which may be out of date by then: it puts
    the text back when the refusal of that very answer comes.

    So is a refused move of a chat (``setChatProject``): ``code:
    "chat_project_refused"``, the ``chatId`` and the ``moveId`` its
    sender gave the move, if any.  A page lists the chat
    under the project it was moved to before the daemon answers: when
    the refusal comes it asks for the projects again (``getProjects``)
    and lists the chat where it is.

    A registered machine is told which of its requests the event
    refuses: the ``generation`` its link stamped the command with
    (:func:`request_generation`), so the link takes the event for the
    answer to that request and to no later one.

    Args:
        cmd: The refused command; the event names its tab when it has one.
        text: The reason, as the sender reads it (a text of
            :mod:`kiss.server.access` or :mod:`kiss.server.users`).
    """
    event: dict[str, Any] = {"type": "error", "text": text}
    tab_id = str_field(cmd, "tabId")
    if tab_id:
        event["tabId"] = tab_id
    if generation := request_generation(cmd, of_link=True):
        event["generation"] = generation
    if cmd.get("type") == "userAnswer":
        event.update(
            code="answer_refused",
            answerId=str_field(cmd, "answerId"),
            questionId=str_field(cmd, "questionId"),
        )
    if cmd.get("type") == "setChatProject":
        event.update(code="chat_project_refused", chatId=str_field(cmd, "chatId"))
        if move_id := str_field(cmd, "moveId"):
            event["moveId"] = move_id
    return event


def link_answer(cmd: dict[str, Any], event: dict[str, Any]) -> dict[str, Any]:
    """Return *event*, the answer to *cmd*, naming the request of a registered machine it answers.

    A daemon that forwards a project command for one of its pages
    (``getProjects``, ``saveProject``) takes the first event of the
    awaited type for the answer.  Echoing the ``generation`` its link
    stamped the command with (:func:`request_generation`) keeps the
    late answer to an earlier request from passing for this one's: a
    save would otherwise be told what became of another.  A page's
    command is answered without it, as before.
    """
    if generation := request_generation(cmd, of_link=True):
        event["generation"] = generation
    return event


def sender_of(cmd: dict[str, Any], tab_user: str | None = None) -> access.Viewer:
    """Return who the command *cmd* acts for.

    Its stamps say so (``ServerApi.dispatch``).  A command the daemon
    builds itself has none: one built while a guest's command is
    handled is that guest's, any other acts for the user of its tab
    (:func:`access.viewer_of <kiss.server.access.viewer_of>`).

    Args:
        cmd: The command.
        tab_user: The user of the command's tab (``TabRegistry.user_of``).
    """
    ctx = user_context.current()
    if "isOwner" not in cmd and ctx is not None:
        return access.Viewer(ctx.user, False)
    return access.viewer_of(cmd, tab_user)


def _press_requester(cmd: dict[str, Any]) -> str:
    """Return the connection a button press that does not run is answered on.

    The daemon link the command came over (``replyTo``, see
    ``ServerApi.autocommit_action``), else the sender's connection;
    ``""`` when the command names neither.
    """
    return str_field(cmd, "replyTo") or str_field(cmd, "connId")


def chat_reach(viewer: access.Viewer, chat_id: str) -> str:
    """Return what *viewer* may do in a tab that shows chat *chat_id*.

    The mode of the chat.  Somebody the chat is not shared with reaches
    as far as the latest task of it they may read does: a task that
    alone was shared with them, or one they sent.  Blocking (reads the
    history).

    Args:
        viewer: Who asks.
        chat_id: The chat session id.

    Returns:
        ``""``, ``read``, ``ask``, ``full`` or ``owner``.
    """
    mode = access.chat_mode(viewer, chat_id)
    if mode or not chat_id:
        return mode
    task_id = _next_task_parent_among(chat_id, "", access.visible_tasks_sql(viewer))
    return access.task_mode(viewer, task_id) if task_id else ""


def mode_of(viewer: access.Viewer, kind: str, object_id: object) -> str:
    """Return what *viewer* may do with the task, chat or project that *object_id* names.

    Every row of a machine that never had a guest is its owner's, so
    its owner is answered without a read.  Otherwise blocking (reads
    the history).

    Args:
        viewer: Who asks.
        kind: ``"task"``, ``"chat"`` or ``"project"``.
        object_id: What a command names; anything but a string names nothing.

    Returns:
        ``""``, ``read``, ``ask``, ``full`` or ``owner``.  A chat counts
        as far as a tab that shows it reaches (:func:`chat_reach`).
    """
    if viewer.owner and not viewer.others:
        return access.OWNER
    if not isinstance(object_id, str):
        return ""
    if kind == "task":
        return access.task_mode(viewer, object_id) or _archived_task_mode(viewer, object_id)
    if kind == "chat":
        return chat_reach(viewer, object_id)
    return access.project_mode(viewer, object_id)


def _archived_task_mode(viewer: access.Viewer, task_id: str) -> str:
    """Return what *viewer* may do with task *task_id* when it lies in the archive of the history.

    A chat nobody used for a month is moved out of the live database
    (:mod:`kiss.agents.sorcar.history_archive`) and comes back when a
    command names it, which is after the command was checked: whoever
    may use the task once it is back may ask for it.  The rows that say
    whose a chat is and whom it is shared with stay in the live
    database, so the answer is the one the task gets when it is back.

    Args:
        viewer: Who asks.
        task_id: A task id that names no row of the live database.

    Returns:
        The mode; ``""`` for a task that is not in the archive either,
        and when the archive cannot be read (logged).
    """
    try:
        with history_archive.archive_view() as view:
            return access.task_mode(viewer, task_id) if view is not None else ""
    except sqlite3.Error:
        logger.warning("could not look for task %s in the archive", task_id, exc_info=True)
        return ""


def projects_event(viewer: access.Viewer, with_chats: bool) -> dict[str, Any]:
    """Build the ``projects`` event as *viewer* gets it: the projects they may see, oldest first.

    Each project says whose it is and what the viewer may do with it,
    and carries its API keys for its owner alone
    (:func:`access.project_view <kiss.server.access.project_view>`).

    Args:
        viewer: Who the event is for.
        with_chats: Whether to add ``chatProjects``, the project of
            every chat that is in one of them (the reply to
            ``getProjects`` and the event after a change of who a
            project is shared with; the event after any other change
            carries the list alone).

    Returns:
        The event.
    """
    visible = access.visible_projects_sql(viewer)
    views = [access.project_view(viewer, project) for project in _list_projects(visible)]
    event: dict[str, Any] = {"type": "projects", "projects": [view for view in views if view]}
    if with_chats:
        event["chatProjects"] = _chat_projects(visible)
    return event


@dataclass
class _Sender:
    """Who sent a command, and what they may do with what it touches.

    Each mode is read from the history once (:func:`mode_of`), so a
    handler reads the ones it will ask for before it takes a lock.
    """

    viewer: access.Viewer
    modes: dict[tuple[str, str], str] = field(default_factory=dict)

    def mode(self, kind: str, object_id: str) -> str:
        """Return what the sender may do with the task, chat or project that *object_id* names.

        Args:
            kind: ``"task"``, ``"chat"`` or ``"project"``.
            object_id: The id of the task, chat or project.
        """
        key = (kind, object_id)
        if key not in self.modes:
            self.modes[key] = mode_of(self.viewer, kind, object_id)
        return self.modes[key]


class _CommandsMixin:
    """Methods that implement frontend command handlers."""

    _save_config_lock = threading.Lock()
    # Serializes a whole working-directory adoption (live value,
    # persistence, broadcast — see ``_apply_new_work_dir``): commands run
    # on a thread pool, so two concurrent adoptions would otherwise
    # interleave and leave the disk or the clients on the loser.
    # Ordering: taken BEFORE ``_state_lock`` and ``_save_config_lock``,
    # never while holding either.  Reentrant: a ``saveConfig`` holds it
    # from its settings to the adoption of its folder.
    _work_dir_lock = threading.RLock()

    # Admission barrier for the self-update: ``True`` from the moment
    # the web server decides to spawn ``install.sh`` (the idle poller's
    # "no active tasks" verdict, or an explicit Update click) until the
    # installer exits.  ``_cmd_run`` refuses to start a NEW task while
    # it is up; it is read and written only under ``_state_lock``
    # (:data:`agent_state.STATE_LOCK`).  A class-level default keeps
    # it valid on every ``AgentServer`` instance.
    _update_installing: bool = False

    # The ``time.monotonic()`` until which no new task is admitted
    # either: an installer was told that none is in flight and stops
    # or restarts this daemon next (the web server's
    # ``_active_tabs_holding_runs``), or "Reset Server" was taken
    # (``_handle_server_reset``).  Under ``_state_lock`` as well.
    _restart_hold_until: float = 0.0

    # History deletes in flight (``_delete_history``).  The delete's
    # liveness check runs under ``_state_lock`` but its database write
    # does not (it waits on the event writer, on readers and on SQLite's
    # busy timeout, and must not stall every other command meanwhile);
    # ``_cmd_run`` waits on ``_history_delete_done`` (a condition on
    # ``_state_lock``, created by ``AgentServer.__init__``) while the
    # count is non-zero so a fresh task cannot insert a row the delete
    # then sweeps away.  Read and written only under ``_state_lock``.
    _history_deletes: int = 0

    # When the history last lost rows of each user (``_delete_history``),
    # as ``(the rows' user, time)`` pairs, the time as the rows'
    # ``timestamp`` counts it; no pair for a user who lost none.  The
    # composer history a page refreshes by deltas (``getInputHistory``
    # with ``since``) cannot learn of a deleted prompt from a delta, so
    # a page whose list predates the pair of its user gets the whole
    # list again (``AgentServer._get_input_history``).  A pair per user:
    # that, and when, somebody else deleted a prompt is not a page's to
    # learn.  Replaced under ``_state_lock``, never changed in place.
    _input_history_cuts: tuple[tuple[str, float], ...] = ()

    # ``last_machine`` as ``config.json`` last gave it to, or took it
    # from, ``_cmd_set_machine``; ``None`` until then.  Stands in for
    # the file while it cannot be read.  Read and written only under
    # ``_save_config_lock``.
    _last_machine: str | None = None

    # The ids of the prompts taken lately, each with the tab it was sent
    # from, oldest first (``_note_prompts_taken``).  A page that was
    # away when its prompt was answered learns from them whether the
    # prompt ran (``_prompts_taken_from``).  Replaced, never mutated,
    # under ``_state_lock``, so it is read without a lock.
    _prompts_taken: tuple[tuple[str, str], ...] = ()

    # The connections whose ``officeOpen`` waits for KISS Office
    # (``_cmd_office_open``).  Replaced, never mutated, under
    # ``_state_lock``.
    _office_opens: frozenset[str] = frozenset()

    # The connections that KISS Connect is at work for, each with the user
    # it works for (``_connect_start``), and those of them that asked for a
    # sync meanwhile.  Replaced, never mutated, under ``_state_lock``.
    _connect_jobs: frozenset[tuple[str, str]] = frozenset()
    _connect_again: frozenset[tuple[str, str]] = frozenset()

    # The users for whom a sync with Google runs (``_cmd_google_sync``).
    # Replaced, never mutated, under ``_state_lock``.
    _google_syncs: frozenset[str] = frozenset()

    if TYPE_CHECKING:
        printer: JsonPrinter
        work_dir: str
        _state_lock: threading.RLock
        _history_delete_done: threading.Condition
        _shutdown_stopping: bool
        _admission: object
        _default_model: str
        _models_revision: int
        _complete_seq: int
        _complete_seq_latest: dict[str, int]
        _complete_queue: (
            queue.Queue[tuple[str, int, str, str | None, str, str, str] | None]
            | None
        )
        _complete_stopped: bool
        _last_active_file: dict[str, str]
        _last_active_content: dict[str, str]
        _file_index: FileIndexRegistry
        _tab_chat_views: dict[str, str]
        _autocommit_tabs: set[str]
        _pr_tabs: set[str]
        tab_registry: TabRegistry
        browser_tabs: BrowserTabService

        def _tab_chat_id_locked(self, tab_id: str) -> str: ...
        def _tab_view_locked(self, tab_id: str) -> tuple[str, str]: ...
        def _shown_view_locked(self, tab_id: str) -> tuple[str, str]: ...
        def _pin_opened_task(self, tab_id: str, task_id: str | None) -> None: ...
        def _printer_cleanup_tab(
            self, tab_id: str, keep_task_id: str = "", headless: bool = False,
        ) -> None: ...
        def _broadcast_tabs_state(self, ack: str = "") -> None: ...
        def _apply_project_defaults(self, cmd: dict[str, Any], chat_id: str) -> None: ...
        def _publish_tabs_state(self, ack: str = "") -> None: ...
        def revoke(self, grantee: str | None = None) -> None: ...
        def _tab_address(self, tab_id: str) -> str: ...
        def _tab_viewer(self, tab_id: str) -> access.Viewer: ...
        def _complete(
            self,
            query: str,
            seq: int,
            snapshot_file: str = "",
            snapshot_content: str | None = None,
            chat_id: str = "",
            conn_id: str = "",
            tab_id: str = "",
        ) -> None: ...

        def _run_task(self, cmd: dict[str, Any]) -> None: ...
        def _removed_user_refusal(self, cmd: dict[str, Any]) -> str: ...
        def _asking(
            self, tab_id: str, task_id: str,
        ) -> contextlib.AbstractContextManager[None]: ...
        def _signal_stop(
            self, tab_id: str, run_token: str, state: AgentState | None = None,
        ) -> Callable[[], None] | None: ...
        @staticmethod
        def _enforce_stop(tab_id: str, watchdog: Callable[[], None] | None) -> None: ...
        def _interrupt_tool_of_locked(
            self,
            owner_state: AgentState,
            tab_id: str,
            tool_name: str = "",
            call_id: int | None = None,
        ) -> bool: ...
        def _find_viewer_task_states(
            self, viewer_tab_id: str,
        ) -> list[AgentState]: ...
        def _resolve_running_state(
            self, tab_id: str, run_token: str = "",
        ) -> AgentState | None: ...
        def _get_models(self, conn_id: str = "", generation: int = 0) -> None: ...
        def _refresh_default_model(self) -> tuple[list[dict[str, Any]], str]: ...
        def _offered_models(self, sea: str | None = None) -> list[dict[str, Any]]: ...
        def _get_running_task_ids(self) -> set[str]: ...
        def _get_history(
            self,
            query: str | None,
            offset: int = 0,
            generation: int = 0,
            conn_id: str = "",
            tag: str = "",
            machine: str = "",
            work_dir: str = "",
            project: str = "",
            limit: int = 0,
            viewer: access.Viewer | None = None,
            scope: str = "",
        ) -> None: ...
        def _get_files(
            self,
            prefix: str,
            work_dir: str = "",
            conn_id: str = "",
            tab_id: str = "",
        ) -> None: ...
        def _replay_session(
            self,
            chat_id: str,
            tab_id: str = "",
            task_id: str | None = None,
            conn_id: str = "",
            replay_id: str = "",
            recovery: bool = False,
            lazy: bool = False,
            marker: dict[str, Any] | None = None,
            compact: bool = False,
        ) -> None: ...
        def _defer_replay(
            self,
            chat_id: str,
            tab_id: str,
            task_id: str | None,
            conn_id: str,
        ) -> None: ...
        def _new_chat(self, tab_id: str) -> None: ...
        def _close_tab(self, tab_id: str, ack: str = "", run_token: str = "") -> None: ...
        def _drop_tab_state(
            self, tab_id: str, removal_token: int | None = None, run_token: str = "",
        ) -> None: ...
        def _dispose_if_closed(self, tab_id: str) -> None: ...
        def _registry_update_tab(
            self,
            tab_id: str,
            *,
            chat_id: str | None = None,
            title: str | None = None,
            work_dir: str | None = None,
            scope_work_dir: str | None = None,
            task_id: str | None = None,
            create: bool = False,
            by_run: bool = False,
            published: list[int] | None = None,
        ) -> int: ...
        def _ensure_complete_worker(self) -> None: ...
        def _get_input_history(
            self, conn_id: str = "", since: float = 0.0, viewer: access.Viewer | None = None,
        ) -> None: ...
        def _get_adjacent_task(
            self, chat_id: str, task_id: str | None, direction: str,
            tab_id: str = "", *, view: tuple[str, str] | None = None,
            conn_id: str = "", lazy: bool = False,
        ) -> None: ...
        def _commit_main_tree(
            self, tab_id: str, work_dir: str = "", reply_to: str = "",
        ) -> None: ...
        def _commit_on_machine(self, tab_id: str, machine: str, work_dir: str) -> None: ...
        def _broadcast_autocommit_done(
            self, tab_id: str, *, success: bool, committed: bool, message: str,
            commit_message: str | None = None, work_dir: str = "", reply_to: str = "",
        ) -> None: ...
        def _create_pr(self, tab_id: str, work_dir: str = "", reply_to: str = "") -> None: ...
        def _create_pr_on_machine(self, tab_id: str, machine: str, work_dir: str) -> None: ...
        def _broadcast_pr_done(
            self, tab_id: str, outcome: PrOutcome, work_dir: str = "", reply_to: str = "",
        ) -> None: ...
        def _handle_worktree_action(
            self, action: str, tab_id: str = "", shown: list[Any] | None = None,
        ) -> dict[str, Any]: ...

    def _broadcast_to_conn(self, event: dict[str, Any], conn_id: str) -> None:
        """Broadcast *event*, stamped with *conn_id* when non-empty.

        Args:
            event: The event payload to broadcast (mutated in place).
            conn_id: Requesting connection id (``""`` reaches all).
        """
        broadcast_to_conn(self.printer, event, conn_id)

    def _work_dir_pick_allowed(self, cmd: dict[str, Any], new_dir: str) -> bool:
        """Whether *cmd*'s sender may move the global work_dir to *new_dir*.

        A token-less loopback client (``authKind == "loopback"`` without the
        local token) must not re-root the daemon-wide working directory
        outside the workspace it was admitted to (``baseWorkDir``), where
        tasks and local clients would then run by default.
        """
        if cmd.get("localClient", True) or cmd.get("authKind") != "loopback":
            return True
        base = str(cmd.get("baseWorkDir") or "") or self.work_dir
        try:
            target_real = Path(os.path.realpath(new_dir))
            base_real = Path(os.path.realpath(base))
        except (OSError, ValueError):
            return False
        return target_real.is_relative_to(base_real)

    def _apply_new_work_dir(self, new_dir: str, replacing: str | None = None) -> bool:
        """Adopt *new_dir* as the one global working directory.

        The working directory is a single daemon-wide value: the
        default every task runs in whose command names no folder (the
        Python API's ``sorcar.run`` without ``work_dir=``) and whose
        chat and project have none of their own (``pickWorkDir``
        changes a chat's folder, never this one).
        Shared by :meth:`_cmd_set_work_dir` and :meth:`_cmd_save_config`;
        when the directory actually changes it starts indexing the new
        directory for the ``@``-mention picker, persists it as
        ``config.json`` ``work_dir`` so a daemon restart keeps it, and
        broadcasts ``workDirChanged`` so every connected client
        re-scopes its Explorer, history and bottom-strip work-dir drop-down.
        Mirrors the value onto the printer either way.  Takes
        ``_work_dir_lock`` and then ``_state_lock`` itself, so it must
        not be called while holding ``_state_lock`` (the reverse order
        would deadlock against a concurrent adoption).

        Refuses a filesystem root (``/``, ``C:\\`` — see
        :func:`kiss.core.utils.is_root_dir`): adopting one (from a
        persisted ``config.work_dir`` via ``saveConfig``, the one root
        source ``ServerApi.dispatch``'s top-level ``workDir``
        normalization cannot see) would root every task — and the
        ``@``-mention file scan — at the whole disk.  Also refuses a
        directory ``config.json`` could not record (unreadable, or its
        lock held too long by another process): it is persisted before
        it is adopted, so the live value, the disk and every client
        stay on the same directory.  And refuses a relative path, which
        would name another folder wherever the daemon is started next;
        the directory in use is adopted by no one and passes as it is
        (a daemon started with a relative ``--workdir``, named again by
        a save of the Settings sheet).  And refuses a folder of another
        user of the machine that was not shared with the owner
        (:func:`kiss.core.guest.another_users`): the folder every task
        falls back to is one the doors of the daemon show.

        Args:
            new_dir: The non-empty directory to adopt.
            replacing: When given, *new_dir* is adopted only while the
                working directory is still this one: an adoption that
                was decided on an earlier look (the owner's Drive home,
                :func:`singularity.multiuser.drive_home.reply`) does not
                undo a choice made meanwhile.

        Returns:
            ``True`` when *new_dir* is now the working directory (adopted
            or already current), ``False`` when it was refused.
        """
        if (
            not isinstance(new_dir, str) or not new_dir or is_root_dir(new_dir)
            or not (os.path.isabs(new_dir) or new_dir == self.work_dir)
            or (new_dir != self.work_dir and guest.another_users(new_dir))
        ):
            logger.warning(
                "Refusing %r as the daemon work dir; keeping %r",
                new_dir, self.work_dir,
            )
            return False
        from kiss.core.user_config import record_recent_work_dir, replace_work_dir

        # One adoption at a time: two interleaved adoptions (a
        # ``setWorkDir`` racing a settings save) must end with the live
        # value, the disk and every client on the same directory — the
        # last one in.
        with _CommandsMixin._work_dir_lock:
            if replacing is not None and self.work_dir != replacing:
                return False
            # Every surface's bottom-strip work-dir drop-down lists the
            # directories selected so far (most recent first); this is the
            # one place every adopted directory passes through.  The
            # persisted ``work_dir`` rides in the same locked write, and
            # is written whatever becomes of the folder: one that does
            # not exist (the first task creates it, or a peer removed
            # it meanwhile) just gets no row.
            try:
                with _CommandsMixin._save_config_lock:
                    if replacing is None:
                        record_recent_work_dir(new_dir, {"work_dir": new_dir})
                    elif not replace_work_dir(new_dir, replacing):
                        return False  # another daemon stored a folder meanwhile
            except OSError:  # a ``TimeoutError`` on the config lock too
                logger.warning(
                    "Could not record %r as the daemon work dir; keeping %r",
                    new_dir, self.work_dir, exc_info=True,
                )
                return False
            with self._state_lock:
                changed = self.work_dir != new_dir
                if changed:
                    self.work_dir = new_dir
                    self._file_index.ensure(new_dir)
                self.printer.work_dir = new_dir
            if changed:
                self.printer.broadcast(
                    {"type": "workDirChanged", "workDir": new_dir},
                )
        return True

    def _refuse_run(
        self, tab_id: str, text: str, lost: str = "", cmd: dict[str, Any] | None = None,
    ) -> None:
        """Turn down a ``run`` on *tab_id* with an ``error`` broadcast.

        Both frontends raise the tab's running state optimistically
        the moment the user hits Enter and only a ``status
        running:false`` ever lowers it again, so the refusal MUST
        clear it first or the tab's composer stays disabled forever
        (F08-1).  A tab whose own task is live keeps its running
        state: the refused line was a follow-up to that task (its
        thread holds the merge claim while it retires a worktree, or
        the page had not learned yet that the tab is busy), so a
        ``running:false`` would show the task finished on every
        surface; the task's own end lowers the tab
        (:meth:`_shows_live_task_locked`).  The check and
        the status share one ``_state_lock`` hold, as in
        ``_end_viewer_status``: a run admitted in between would have
        its spinner killed.  The ``error`` is a prompt refusal
        (:meth:`_broadcast_prompt_refused`).

        Args:
            tab_id: The tab whose submit is refused.
            text: The user-facing reason.
            lost: The remote machine whose stream was lost while the
                tab's task may still be running there; it marks the
                status (``lost``) so an API client waiting on the run
                does not take it for the task's own end.
            cmd: The command turned down, whose prompt the refusal
                names; ``None`` when no command is (a machine's stream
                was lost).
        """
        with self._state_lock:
            if not self._shows_live_task_locked(tab_id):
                status: dict[str, Any] = {"type": "status", "running": False, "tabId": tab_id}
                if lost:
                    status["lost"] = lost
                self.printer.broadcast(status)
        self._broadcast_prompt_refused(tab_id, text, _prompt_of(cmd or {}))

    def _shows_live_task_locked(self, tab_id: str) -> bool:
        """Under ``_state_lock``: whether a task *tab_id* shows runs, so a refusal keeps it busy.

        The tab's own task while the tab shows its chat
        (:meth:`_shown_own_state_locked`), else a task the tab views,
        as a Stop resolves it.  A run whose tab a replay bound to an
        idle chat does not count: that chat is shown idle again.

        Args:
            tab_id: The tab whose command is refused.
        """
        shown = self._shown_own_state_locked(tab_id)
        if shown is not None and shown.running():
            return True
        return any(state.running() for state in self._find_viewer_task_states(tab_id))

    def _broadcast_prompt_refused(self, tab_id: str, text: str, prompt: object) -> None:
        """Tell *tab_id* that *prompt* will not run, for the reason *text*.

        The ``error`` carries ``code: "prompt_refused"`` so the page can
        put the refused draft (text and attachments) back into the
        composer instead of losing what the user typed, and names the
        prompt (``promptIds``) so the page puts back that one and not
        another one waiting in the tab.

        Args:
            tab_id: The tab the prompt was sent from.
            text: The user-facing reason.
            prompt: The refused prompt (``""`` when the caller has none).
        """
        self.printer.broadcast(
            name_prompts(
                {"type": "error", "code": "prompt_refused", "text": text, "tabId": tab_id},
                prompt,
            ),
        )

    def _refuse_message(self, cmd: dict[str, Any], text: str, own_tab: bool = True) -> None:
        """Give the message of *cmd* back to its sender: it is refused for the reason *text*.

        The ``prompt_refused`` error names the message, so the page puts
        it back into its composer.  A ``run`` raised its tab's running
        state on the page, which is lowered first (:meth:`_refuse_run`);
        a message typed into a running task raised nothing.  A command
        that names somebody else's tab, or none, is answered on its own
        connection alone, where a tab whose task is live keeps its
        running state as well.

        Args:
            cmd: The refused ``run``, ``submit`` or ``appendUserMessage``.
            text: The reason, as the sender reads it.
            own_tab: Whether the tab the command names is its sender's.
        """
        tab_id = str_field(cmd, "tabId")
        steered = cmd.get("type") == "appendUserMessage"
        if own_tab and tab_id:
            if steered:
                self._broadcast_prompt_refused(tab_id, text, _prompt_of(cmd))
            else:
                self._refuse_run(tab_id, text, cmd=cmd)
            return
        conn_id = str_field(cmd, "connId")
        if not steered:
            with self._state_lock:
                if not self._shows_live_task_locked(tab_id):
                    status = {"type": "status", "running": False, "tabId": tab_id}
                    self._broadcast_to_conn(status, conn_id)
        self._broadcast_to_conn(
            name_prompts({**refusal_event(cmd, text), "code": "prompt_refused"}, _prompt_of(cmd)),
            conn_id,
        )

    def _refuse_cmd(self, cmd: dict[str, Any], text: str) -> None:
        """Tell the sender of *cmd* that it is refused for the reason *text*.

        With an ``error`` on its own connection.  A message is given
        back to its composer instead (:meth:`_refuse_message`).

        Args:
            cmd: The command: a ``stop``, an ``interruptTool``, a
                ``userAnswer`` or one that takes a waiting message out
                of its queue or forces it.
            text: The reason, as the sender reads it.
        """
        self._broadcast_to_conn(refusal_event(cmd, text), str_field(cmd, "connId"))

    def _sender(self, cmd: dict[str, Any]) -> _Sender:
        """Return who sent *cmd*.

        Its stamps say so (``ServerApi.dispatch``); a command the
        daemon sends itself has none and acts for the user of its tab
        (:func:`sender_of`).
        """
        return _Sender(sender_of(cmd, self.tab_registry.user_of(str_field(cmd, "tabId"))))

    def _drive_refusal(
        self, sender: _Sender, tab_id: str, state: AgentState, message: object = None,
    ) -> str:
        """Return why *sender* may not steer, answer or stop the task of *state*.

        A running task is its sender's to stop, to interrupt and to
        answer from any tab of theirs: the tab it was started in is
        theirs, and the task works with their keys.  What they queue on
        it (*message*) is written into its chat, as a task they start
        there is, and takes what that takes (:meth:`_run_refusal`):
        ``full`` on the chat, which the share that let them start the
        task may give no longer.  A line that is the answer to the
        task's question (:meth:`_route_prompt_to_owner`) is queued
        nowhere.  Anybody else needs ``full`` on the task, through its
        chat or a share of the task alone.  Callers hold
        ``_state_lock``; the mode is read from the history there only
        when :meth:`_warm` did not.

        Args:
            sender: Who sent the command.
            tab_id: The tab the command names.
            state: The running task the command is for.
            message: The text the command sends to the task (a ``run``
                line, an ``appendUserMessage``); ``None`` for a command
                that sends none.

        Returns:
            ``""`` when they may, else the refusal's text:
            ``access.ASK_FIRST`` for somebody who may write there with
            ask, whose message then waits for an owner of the chat
            (:meth:`_ask_to_write`).
        """
        registry = self.tab_registry
        if not tab_id or registry.user_of(state.tab_id) != registry.user_of(tab_id):
            return access.refusal(sender.mode("task", state.task_id), access.FULL)
        # A task that has no chat yet starts one, which is its sender's.
        if not isinstance(message, str) or not message.strip() or not state.chat_id:
            return ""
        answers = (
            state.ask_pending()
            and state.user_answer_queue is not None
            and not contains_task_tags(message)
            and not _ask_question_of(message)
            and not self._unheard(state, message)
        )
        return "" if answers else access.refusal(sender.mode("chat", state.chat_id), access.FULL)

    @staticmethod
    def _unheard(state: AgentState, message: object) -> bool:
        """Whether the agent of the running task of *state* is never given *message*.

        A running agent takes instructions from the user its task runs
        for and from nobody else
        (:func:`~kiss.server.json_printer.reaches_agent`): what somebody
        the task is shared with in full writes into it waits for its end
        and then runs as a task of their own.  The task runs for the
        user its agent is stamped with; one that has no agent yet hears
        everybody, and its runner decides.  Callers hold ``_state_lock``.

        Args:
            state: The running task.
            message: A prompt or an answer, which remembers who sent it
                (:func:`~kiss.server.json_printer.sent_by`).
        """
        agent = state.agent
        if agent is None:
            return False
        owner = access.viewer_of({})
        return not reaches_agent(message, heard_user(agent.user, owner), owner)

    @staticmethod
    def _run_refusal(sender: _Sender, cmd: dict[str, Any], chat_id: str) -> str:
        """Return why *sender* may not start the task of the ``run`` *cmd* in chat *chat_id*.

        A task takes ``full`` on the chat it runs in, ``read`` on the
        task the page says it continues (``continueTaskId``) and
        ``full`` on the project the page names for it (``projectId``).
        Somebody who may write to the chat with ask and is refused
        nothing else is told so (``access.ASK_FIRST``): their message
        waits for an owner of the chat (:meth:`_ask_to_write`).  Ask
        on the project alone starts no chat in it and puts none there.
        Callers hold ``_state_lock``; :meth:`_warm` read the modes.

        Args:
            sender: Who sent the command.
            cmd: The ``run`` command.
            chat_id: The chat the task would run in; ``""`` for one
                that does not exist yet, which is its sender's.

        Returns:
            ``""`` when they may, else the refusal's text.
        """
        needs = [("chat", chat_id, access.FULL), ("task", _continued_task_named(cmd), access.READ)]
        project_id = cmd.get("projectId")
        if isinstance(project_id, str):
            needs.append(("project", project_id, access.FULL))
        asks = ""
        for kind, object_id, needed in needs:
            refusal = access.refusal(sender.mode(kind, object_id), needed) if object_id else ""
            if refusal == access.ASK_FIRST:
                # The chat is asked first: the project's answer counts where the chat has none.
                asks = asks or (refusal if kind == "chat" else access.ASK_NEEDS_CHAT)
            elif refusal:
                return refusal
        return asks

    def _warm(self, sender: _Sender, cmd: dict[str, Any], chats: bool = False) -> None:
        """Read what *sender* may do with what *cmd* may be for, before its handler locks.

        The handler decides under ``_state_lock``, which every tab's
        commands take; the history is read here, outside it: for the
        running tasks the command's tab views and the one a spoken
        task is for (:meth:`_drive_refusal`), and for the chats a new
        task of the tab may run in (``_cmd_run``) or a message of the
        command is written into (those of the running tasks).

        Args:
            sender: Who sent the command.
            cmd: The command.
            chats: Whether the command may start a task or carries a
                message to a running one.
        """
        tab_id = str_field(cmd, "tabId")
        with self._state_lock:
            own = agent_state.find_by_tab(tab_id)
            states = [*self._find_viewer_task_states(tab_id), self._voice_chat_run_locked(cmd)]
            task_ids = [state.task_id for state in states if state is not None]
            chat_ids = {
                str_field(cmd, "chatId"),
                self._tab_chat_views.get(tab_id, ""),
                *(state.chat_id for state in (own, *states) if state is not None),
            }
        for task_id in task_ids:
            sender.mode("task", task_id)
        # A new chat (``""``) too: the task and the project it names are read.
        for chat_id in (chat_ids | {""}) if chats else ():
            self._run_refusal(sender, cmd, chat_id)

    def _run_reach_locked(
        self, cmd: dict[str, Any], tab_id: str,
    ) -> tuple[AgentState | None, AgentState | None, AgentState | None]:
        """Under ``_state_lock``: say which task the line of the ``run`` *cmd* is for.

        Args:
            cmd: The ``run`` command.
            tab_id: The tab it was typed into.

        Returns:
            ``(shown, running, asked)``.  *shown* is the tab's own task
            while the tab shows its chat: a line typed into a tab that
            a replay bound to another chat since is for the task shown
            there, as in a tab that launched nothing.  *running* is the
            running task the line is a message to: *shown* while it
            runs, else the voice chat's for a spoken task.  *asked* is
            the task whose question the line answers: a plain message
            typed into a tab that only VIEWS a task whose agent is
            blocked in ``ask_user_question`` (a client-local sub-agent
            tab, or a stale viewer that sent ``run`` instead of
            ``appendUserMessage``) is that question's answer, not a new
            task; a ``<task>`` message still starts a new task in the
            tab.
        """
        prompt = _prompt_of(cmd)
        shown = self._shown_own_state_locked(tab_id)
        asked: AgentState | None = None
        if (
            isinstance(prompt, str)
            and prompt.strip()
            and (shown is None or shown.task_thread is None)
            and not contains_task_tags(prompt)
        ):
            asked = self._viewer_awaiting_answer(tab_id)
        running = (
            shown
            if shown is not None and shown.task_thread is not None
            else self._voice_chat_run_locked(cmd)
        )
        return shown, running, asked

    def _run_chat_locked(self, cmd: dict[str, Any], tab_id: str, shown: AgentState | None) -> str:
        """Under ``_state_lock``: return the chat a new task of the ``run`` *cmd* runs in.

        The chat the tab's own state is in, else the one the command
        names (``chatId``), else the one a replay showed in the tab.

        Args:
            cmd: The ``run`` command.
            tab_id: The tab it was typed into.
            shown: The tab's own task while the tab shows its chat.

        Returns:
            The chat id; ``""`` for a chat that does not exist yet.
        """
        requested = cmd.get("chatId", "")
        if shown is not None and shown.chat_id:
            return shown.chat_id
        if isinstance(requested, str) and requested:
            return requested
        return self._tab_chat_views.get(tab_id, "")

    def _prompt_refusal(self, cmd: dict[str, Any]) -> str:
        """Return why the prompt of the ``run`` *cmd* is not its sender's to send where it goes.

        What :meth:`_cmd_run` decides about access, asked ahead of it:
        a message to a running task takes what :meth:`_drive_refusal`
        says, a new task what :meth:`_run_refusal` says.  For a caller
        that announces the run before it hands the command over
        (``RemoteAccessServer._handle_submit`` raises the running state
        of the tab): a prompt that will be refused is not announced.
        ``_cmd_run`` decides again, in the lock hold it admits the
        prompt in, and answers the refusal.  Blocking (reads the
        history), except for the owner of a machine that never had a
        guest.

        Args:
            cmd: The ``run`` command.

        Returns:
            ``""`` when the sender may, else the refusal's text; that
            of a prompt that will wait for an owner of its chat
            (``access.ASK_FIRST``) too, which starts nothing either.
        """
        sender = self._sender(cmd)
        if sender.viewer.owner and not sender.viewer.others:
            return ""
        self._warm(sender, cmd, chats=True)
        with self._state_lock:
            return self._prompt_verdict_locked(sender, cmd)[0]

    def _prompt_verdict_locked(
        self, sender: _Sender, cmd: dict[str, Any],
    ) -> tuple[str, str, bool]:
        """Under ``_state_lock``: why the prompt of the ``run`` *cmd* is refused, and its chat.

        Args:
            sender: Who sent the command; :meth:`_warm` read the modes.
            cmd: The ``run`` command.

        Returns:
            The refusal's text (``""`` when the sender may send it),
            the chat the prompt is for (that of the running task it
            is a message to, else the one a new task would run in;
            ``""`` for one that does not exist yet), and whether it
            is to start a task of its own rather than a message to a
            running one.
        """
        tab_id = str_field(cmd, "tabId")
        shown, running, asked = self._run_reach_locked(cmd, tab_id)
        reached = running if running is not None else asked
        if reached is not None:
            refusal = self._drive_refusal(sender, tab_id, reached, _prompt_of(cmd))
            return refusal, reached.chat_id, False
        chat_id = self._run_chat_locked(cmd, tab_id, shown)
        return self._run_refusal(sender, cmd, chat_id), chat_id, True

    def _active_tabs(self) -> list[str]:
        """Return ``"<tabId>(task=<task_id>)"`` for each running task whoever is current may follow.

        The ``activeTasksQuery`` of a guest (:func:`sender_of`): the
        tasks that guest runs and those shared with them.  Blocking
        (reads the history).
        """
        viewer = sender_of({})
        return [
            f"{state.tab_id}(task={state.task_id})"
            for state in agent_state.snapshot()
            if state.busy()
            and access.may_follow(
                viewer, str(state.task_id or ""), self._tab_address(state.tab_id),
            )
        ]

    def _note_prompts_taken(self, tab_id: str, prompt: object) -> None:
        """Under ``_state_lock``: remember that *prompt*, sent from *tab_id*, was taken.

        Taken: a connected page stops waiting for the prompt's answer
        here, at the echo of a message a running task admitted
        (:meth:`_echo_injected_prompt`) or at the start of the tab's
        own run (:meth:`_announce_run_locked`), so a page that was away
        reaches the same verdict.  Noted there and nowhere else: a
        prompt that gets no such answer (refused, or kept for a next
        run that never starts) is never one.  Only a prompt sent under
        an id is remembered, and only the newest
        ``_PROMPTS_TAKEN_KEPT``.

        Args:
            tab_id: The tab the prompt was sent from.
            prompt: The prompt.
        """
        known = set(self._prompts_taken)
        taken = tuple(
            (prompt_id, tab_id)
            for prompt_id in prompt_ids_of(prompt)
            if (prompt_id, tab_id) not in known
        )
        if taken:
            self._prompts_taken = (self._prompts_taken + taken)[-_PROMPTS_TAKEN_KEPT:]

    def _prompts_taken_from(self, tab_id: str) -> dict[str, list[str]]:
        """Return the ``task_events`` field naming the prompts taken from *tab_id*.

        A page whose connection died before a prompt was answered asks
        for the tab's transcript once it is back: ``promptsTaken`` tells
        it whether that prompt ran, which a transcript holding the same
        text twice cannot.  The field is left out while no prompt of the
        tab is remembered (none was sent under an id, or this daemon
        started since), and the page then judges by the transcript.

        Args:
            tab_id: The tab the transcript is replayed into.

        Returns:
            ``{"promptsTaken": [ids, oldest first]}``, or ``{}``.
        """
        ids = [prompt_id for prompt_id, tab in self._prompts_taken if tab == tab_id]
        return {"promptsTaken": ids} if ids else {}

    def _refuse_unanswered_prompts(self, tab_id: str, prompts: list[str]) -> None:
        """Refuse the messages among *prompts* that never got an answer.

        *prompts* are what a run left undrained and no next run takes
        (``TaskRunner._run_task``).  A message typed while the agent
        still ran was echoed into the task and stays in its transcript;
        one typed after the agent's last step waited for the next run,
        and its page still waits: it gets the text back.  The two are
        told apart by the prompts taken (:meth:`_note_prompts_taken`),
        so only for a message sent under an id.

        Args:
            tab_id: The run's tab.
            prompts: The prompts left, joined messages included.
        """
        taken = {prompt_id for prompt_id, _tab in self._prompts_taken}
        unanswered = tuple(
            prompt_id
            for prompt in prompts
            for prompt_id in prompt_ids_of(prompt)
            if prompt_id not in taken
        )
        if unanswered:
            self._refuse_prompt(tab_id, IdentifiedPrompt("", unanswered))

    def _broadcast_run_notice(self, cmd: dict[str, Any], tab_id: str) -> None:
        """Deliver the submit-time notice a ``run`` carries in ``_notice``.

        The remote webapp's ``submit`` handler attaches a notice (e.g.
        "only the first 32 attachments were sent") to the run it
        builds instead of broadcasting it itself: a notice sent before
        the run's ``clear`` is wiped from the transcript by that very
        reset, so it goes out here, after the new task has cleared the
        tab (or, for a prompt steered into a running task, at once).

        Args:
            cmd: The ``run`` command, possibly carrying ``_notice``.
            tab_id: The tab the notice is addressed to.
        """
        text = cmd.get("_notice", "")
        if isinstance(text, str) and text:
            self.printer.broadcast(
                {"type": "notice", "text": text, "tabId": tab_id},
            )

    def _broadcast_early_files(self, cmd: dict[str, Any], tab_id: str) -> None:
        """Show the launching tab what the prompt of *cmd* was sent with, as its run is announced.

        The ``attachments`` event follows the ``clear`` that opens the
        run's transcript, on which the page puts the task's panel up,
        goes to *tab_id* alone and is never recorded: the panel shows
        the files while the task has no row, and for a run that ends
        without one (a run refused for want of a model).  The recorded
        event follows once the task has its row
        (``_on_run_task_id_allocated``) and names the same files.
        Nothing is sent for a prompt sent without files, and nothing is
        decoded, so the caller may hold ``_state_lock``.

        Args:
            cmd: The ``run`` command.
            tab_id: Frontend tab id that owns the run.
        """
        previews = self.printer.sent_file_previews(wire_entries(cmd.get("attachments")), "")
        if previews:
            self.printer.broadcast({"type": "attachments", "tabId": tab_id, **previews})

    def _cmd_run(self, cmd: dict[str, Any], allowed_chat: str = "") -> None:
        """Start an agent task in a background thread.

        Initializes the tab's agent chat id (if empty) and broadcasts
        the initial ``clear`` event **synchronously**, before starting
        the worker thread.  Emitting ``clear`` here (rather than from
        inside the worker thread) makes the chat-id → tab-id mapping
        visible to the transport layer immediately after ``_cmd_run``
        returns, so a subsequent ``resumeSession`` for the same chat
        (e.g. a fast history click right after submit) can be routed
        to the correct task process without racing the worker
        thread's first broadcast.

        The prompt of somebody who may write to its chat with ask
        starts nothing: it waits for an owner of the chat
        (:meth:`_ask_to_write`), whose Allow hands it back here.

        Args:
            cmd: The ``run`` command.
            allowed_chat: The chat an owner allowed this very prompt
                to start a task in (where chats are shared between
                users, :meth:`_ask_to_write`); ``""`` for a command
                as it was sent.  Never read from the command, which
                its sender writes.
        """
        tab_id = cmd.get("tabId", "")
        prompt = _prompt_of(cmd)
        # Acknowledge + mirror the task-panel text to EVERY client
        # here, in the common run path, so all run origins (a
        # ``submit``, Python clients) behave identically.
        # Broadcast unconditionally — also for a queued follow-up, a
        # merge refusal or a tab-less run — because the echo doubles
        # as the submit acknowledgment: it carries the byte-truncated
        # prompt back to the submitting client even when no task can
        # start (pinned by the prompt-truncation transport tests).
        # One prompt is echoed to its sender's page alone: the message
        # that waits to be allowed (below).
        echo = name_prompts(
            {"type": "setTaskText", "text": str(prompt or ""), "tabId": tab_id}, prompt,
        )
        if not tab_id:
            # No tab says who may read the text: its sender alone gets it.
            self._broadcast_to_conn(echo, str_field(cmd, "connId"))
            logger.debug("Ignoring run command without tabId")
            return
        steer = False
        admitted: _Steer | None = None
        thread: threading.Thread | None = None
        state: AgentState | None = None
        chat_id = ""
        view = ""
        pin = ""
        typed = isinstance(prompt, str) and bool(prompt.strip())
        # Nothing is decoded here: a running owner takes the files as
        # lazily decoded ``PendingAttachment``s (so queueing them under
        # the lock costs nothing), and a fresh run's worker decodes its
        # own from the command, after the run is registered.
        attachments = pending_attachments(cmd.get("attachments", []))
        sender = self._sender(cmd)
        self._warm(sender, cmd, chats=True)
        with self._state_lock:
            refusal, asked_chat, fresh = self._prompt_verdict_locked(sender, cmd)
        if refusal == access.ASK_FIRST and asked_chat and not allowed_chat:
            # Written with ask: recorded outside the lock, like every
            # write to the history.  Whatever changes meanwhile, the
            # prompt runs only through an owner's Allow, which asks
            # nobody again: what it does not cover is refused below.
            # No task starts, so the echo is the acknowledgment of the
            # page that sent the message and nothing to the others,
            # which would name the tab after a task that never ran
            # (the run an owner allows is echoed to all of them, once
            # it is admitted).  A message a run left over comes from
            # no page (``_redispatch_leftover_prompts``): nobody
            # awaits its echo.
            if str_field(cmd, "connId"):
                self._broadcast_to_conn(echo, str_field(cmd, "connId"))
            self._ask_to_write(sender.viewer, cmd, asked_chat, fresh)
            return
        if not allowed_chat:
            self.printer.broadcast(echo)
        with self._state_lock:
            # A history delete in flight (``_delete_history``) writes
            # outside this lock: admit no new task until it is over.
            while self._history_deletes:
                self._history_delete_done.wait()
            prev = agent_state.find_by_tab(tab_id)
            shown, running, asked = self._run_reach_locked(cmd, tab_id)
            if allowed_chat and (
                running is not None or asked is not None or _any_running([], allowed_chat)
            ):
                # An allowed message starts a task of its own in a chat
                # that is idle, in this very lock hold: it is never
                # queued on a task that started since the owner pressed
                # Allow, nor run beside one, and it waits on.
                return
            if prev is not None and prev.merge_in_progress():
                # An in-flight merge/discard owns the tab's state (and
                # its worktree agent); replacing it would orphan the
                # operation.  Refuse the run instead.
                self._refuse_run(
                    tab_id,
                    "Cannot run a task while a merge is in progress."
                    " Wait for it to finish first.",
                    cmd=cmd,
                )
                return
            reached = running if running is not None else asked
            refusal = "" if reached is None else (
                self._removed_user_refusal(cmd)
                or self._drive_refusal(sender, tab_id, reached, prompt)
            )
            if refusal:
                # The line is for a running task of somebody else's that
                # its sender may only read, or for one of their own in a
                # chat they may write into no longer, or its sender is a
                # user no more: it goes back to the composer, and the
                # tab keeps showing that task.
                self._broadcast_prompt_refused(tab_id, refusal, prompt)
                return
            if running is not None:
                # S3-05: queue the prompt whenever a task thread is
                # installed.  The worker sets ``is_task_active`` only
                # AFTER the thread starts, so gating on the flag (or on
                # thread death) silently dropped a second ``run``
                # submitted during the startup window in which the
                # thread was alive but the flag not yet raised.  The
                # line is the same user action as ``appendUserMessage``
                # (the page sends that once it knows the tab is busy):
                # steering text, or a ``/ask`` side-channel question,
                # admitted on ``running`` in THIS lock hold — a lookup
                # after the lock could find the tab idle (the task
                # just ended: the text would be refused instead of
                # re-run) or re-armed by another chat's task (which
                # would receive the text).
                steer = typed
                if steer:
                    admitted = self._admit_steer(
                        running, prompt, tab_id, attachments, _continued_task_named(cmd),
                    )
            elif asked is not None:
                # The answer to the question of a task the tab only
                # shows, or a ``/ask`` about that task: admitted on it
                # as a line typed into a running task is, so that what
                # :meth:`_drive_refusal` took for a message is no answer.
                admitted = self._admit_steer(asked, prompt, tab_id, attachments)
            elif prev is not None and prev.task_thread is not None:
                # The run this tab launched goes on in the chat the tab
                # showed before a replay bound it to another.  Its state
                # stays the tab's to its end, so no task can start here
                # meanwhile, and the line is not for a task its sender
                # cannot see.
                self._refuse_run(
                    tab_id,
                    "The task this tab started is still running in another chat;"
                    " a new task can start here once it has finished.",
                    cmd=cmd,
                )
                return
            elif self._update_installing or time.monotonic() < self._restart_hold_until:
                # The self-update installer is (about to be) running
                # and will restart this daemon, or an installer run
                # from a terminal was just told that no task is in
                # flight and does so next, or "Reset Server" was
                # taken: a task started now
                # would be killed mid-flight.  Checked under the same
                # lock the idle poller arms the flag under, so a
                # submit can never slip between its "no active tasks"
                # observation and the installer spawn.  Already-running
                # tasks are untouched (steering above still works).
                self._refuse_run(
                    tab_id,
                    "An update is being installed; wait for the daemon to restart."
                    if self._update_installing
                    else "A restart is under way; wait for the daemon to restart.",
                    cmd=cmd,
                )
                return
            else:
                if cmd.get("_leftover") and (prev is None or prev.frontend_closed):
                    # A message a finished run left for the tab's next
                    # one (``_redispatch_leftover_prompts``), and the tab
                    # was closed since that run freed it: no task starts
                    # in a closed tab, and the message is handed back as
                    # when the close came before the run's end.
                    self._refuse_unanswered_prompts(tab_id, [prompt])
                    return
                chat_id = self._run_chat_locked(cmd, tab_id, shown)
                if allowed_chat and chat_id != allowed_chat:
                    # The tab shows another chat since the owner pressed
                    # Allow: the message is for no other, and waits on.
                    return
                refusal = self._run_refusal(sender, cmd, chat_id)
                if refusal and (refusal != access.ASK_FIRST or chat_id != allowed_chat):
                    self._refuse_run(tab_id, refusal, cmd=cmd)
                    return
                chat_id = chat_id or uuid.uuid4().hex
                # The chat the tab showed, which a run refused for
                # capacity gives back, and the task the tab is pinned
                # on, which the run continues from (the runner consumes
                # the pin at its start).  The run keeps that task with
                # its command: a page that connects during its setup
                # resumes the tab as the registry lists it from the
                # run's publication on, unpinned.
                view, pin = self._tab_view_locked(tab_id)
                cmd["_opened_task"] = pin
                self._tab_chat_views[tab_id] = chat_id
                state_key = uuid.uuid4().hex
                cmd["_state_key"] = state_key
                state = AgentState(
                    state_key,
                    chat_id=chat_id,
                    tab_id=tab_id,
                    # A dispatched child's parent, known from admission
                    # on: until the worker allocates the child's row,
                    # ``_any_running`` can tell the child is live only
                    # by this, so a ``deleteTask`` / ``deleteChat`` of
                    # the parent meanwhile is refused instead of
                    # removing the row the child will nest under.
                    parent_task_id=str(cmd.get("parentTaskId", "") or "") or None,
                    server_owned=True,
                    stop_event=threading.Event(),
                )
                state.admitted_by = self._admission
                state.user_answer_queue = queue.Queue(maxsize=1)
                state.client_run_token = _client_task_id_of(cmd)
                state.run_start_ms = int(time.time() * 1000)
                state.sender = _sender_stamps(cmd)
                # Stamp the submitted prompt NOW: ``_run_task`` only
                # sets ``last_user_prompt`` once its per-subtask loop
                # starts, which is AFTER the worktree/tools/agent-
                # script setup — a client that reconnects during that
                # window replays this run through the pre-history-row
                # branch of ``_replay_session``, whose ``task`` field
                # (the task panel's text) reads this attribute.
                state.last_user_prompt = str(cmd.get("prompt", "") or "")
                if prev is not None:
                    # Carry the previous task's agent (it may hold a
                    # pending worktree) over to the new run's state.
                    state.agent = prev.agent
                    state.frontend_closed = prev.frontend_closed and not prev.closed_by_run
                    agent_state.unregister(prev.task_id, prev)
                thread = threading.Thread(
                    target=self._run_task, args=(cmd,), daemon=True
                )
                state.task_thread = thread
                agent_state.register(state)
        if steer:
            if admitted is not None:
                self._deliver_steer(admitted, cmd, prompt, tab_id)
            self._broadcast_run_notice(cmd, tab_id)
            return
        if thread is None:
            if admitted is not None:
                self._deliver_steer(admitted, cmd, prompt, tab_id)
                self._broadcast_run_notice(cmd, tab_id)
            return
        # ``thread`` and ``state`` are created together above, so a
        # non-None thread guarantees the state.
        assert state is not None
        if allowed_chat:
            self.printer.broadcast(echo)
        publish_generation: int | None = None
        try:
            # The run's folder and model, where its command names none:
            # its project's default, else the daemon's.  Before the
            # registry row and the ``clear`` below, which name the folder.
            self._apply_project_defaults(cmd, chat_id)
            # A sub-agent dispatch (wire field ``parentTaskId``, set by
            # ``run_agent``'s daemon client on behalf of a calling
            # task) gets NO top-level registry tab: like a
            # ``run_parallel`` sub-task, its tab is client-local,
            # created on every client viewing the parent by the run's
            # own ``new_tab`` broadcast (see ``ChatSorcarAgent.run``)
            # and nested under the parent's tab.  Registering it here
            # would ALSO show it as an ordinary top-level tab.
            is_subagent_run = bool(str(cmd.get("parentTaskId", "") or ""))
            if not is_subagent_run:
                # Register + title + bind the tab in the shared registry
                # BEFORE the run is announced so every client has the
                # tab by the time the run's first event reaches it.  A new
                # run supersedes any historical task the tab was pinned to
                # (``taskId`` cleared: the tab tracks the chat's latest
                # task again — the one this run creates).
                publish_generation = self._registry_update_tab(
                    tab_id,
                    chat_id=chat_id,
                    title=str(cmd.get("prompt", "") or ""),
                    work_dir=str(cmd.get("workDir", "") or ""),
                    # A standalone ``sorcar.run`` sub-task (wire field
                    # ``tabScopeWorkDir``) may execute in a channel/cron
                    # scratch directory: the workspace it was issued
                    # from is recorded on the tab's registry entry
                    # (informational: every client shows every tab)
                    # while ``workDir`` stays the scratch directory.
                    # Empty for ordinary runs.
                    scope_work_dir=str(cmd.get("tabScopeWorkDir", "") or ""),
                    task_id="",
                    create=True,
                    by_run=True,
                    # Known to the state as the registry lists the tab: a
                    # tab that loses the row before the run is announced
                    # is not taken for one opened again since.
                    published=state.published,
                )
                if not publish_generation:
                    with self._state_lock:
                        # A deliberate close may leave its admitted task
                        # running headless; capacity rejection may not.
                        if not state.frontend_closed:
                            state.task_thread = None
                            state.stop_event = None
                            state.user_answer_queue = None
                            agent_state.unregister(state.task_id, state)
                            if self._tab_view_locked(tab_id) == (chat_id, pin):
                                # No replay gave the tab another chat
                                # since admission: it shows the chat it
                                # showed before, not one that has no task.
                                if view:
                                    self._tab_chat_views[tab_id] = view
                                else:
                                    del self._tab_chat_views[tab_id]
                            # Not admitted after all: a message an owner
                            # allowed waits on (``allowed_chat``).
                            del cmd["_state_key"]
                            self._refuse_run(
                                tab_id, "Cannot start task: the tab limit is reached.", cmd=cmd,
                            )
                            self._hand_back_messages_locked(state)
                            return
                # A ``closeTab`` dispatched on another connection can
                # land between this run's state registration and the
                # ``_registry_update_tab`` above: the close removes
                # the canonical tab and defers state disposal (the
                # pre-start worker counts as busy), then the
                # publication resurrects the tab — which nothing ever
                # removes again, while ``_dispose_if_closed`` retires
                # the run's backend state at task end.  ``_close_tab``
                # sets ``frontend_closed`` BEFORE its registry
                # removal, so re-checking the flag AFTER the
                # publication is race-free: whenever the close's
                # removal misses the recreated tab, the flag is
                # already visible here and the recreate is undone —
                # every interleaving converges on the run→closeTab
                # serial outcome (tab closed; the task still runs to
                # completion, exactly as a close during a started run
                # behaves).  (gpt-5.6-sol review, finding 4.)
                #
                # The undo must only ever delete THIS run's own
                # publication: between the flag read below and the
                # removal, a legitimate reopen (``resumeSession``
                # clears the flag, then republishes the tab) can
                # recreate the row, and the stale unconditional
                # ``close_tab`` used here before deleted the reopen's
                # tab.  ``close_tab_if_generation`` compares the
                # captured publication token under the registry lock,
                # so a row republished by anyone else survives the
                # stale undo (gpt-5.6-sol review 2, introduced bug 1).
                with self._state_lock:
                    closed_while_publishing = state.frontend_closed
                if closed_while_publishing and self.tab_registry.close_tab_if_generation(
                    tab_id, publish_generation,
                ):
                    self._broadcast_tabs_state()
            # Start/cancel handshake (audit0903 F1/F2): a ``stop`` or
            # the graceful-shutdown sweep can land while the registry
            # write above holds the pre-start window open, and so can
            # a replay of another chat into the tab or a message typed
            # into it (``_announce_run_locked``).  The decision to
            # start is taken
            # atomically under ``_state_lock`` — the same lock
            # ``_signal_stop`` and ``_stop_active_agent_tasks`` flag
            # under — so a swept or stopped run can never call
            # ``thread.start()`` afterwards.  Before this handshake
            # the shutdown sweep crashed joining the unstarted thread
            # and the run then executed its untrusted setup with no
            # watchdog, and an accepted pre-start stop relied on a
            # watchdog that gives up waiting for the start after 30 s.
            with self._state_lock:
                self._announce_run_locked(state, cmd, publish_generation, pin)
                if self._shutdown_stopping:
                    state.interrupted_by_shutdown = True
                pre_cancelled = state.interrupted_by_shutdown or (
                    state.stop_event is not None
                    and state.stop_event.is_set()
                )
                if not pre_cancelled:
                    thread.start()
                    # Under the lock every Stop injects under, held until the
                    # worker's cleanup guarantee is in place (``_run_task``).
                    tool_interrupt.hold_injection(thread.ident or 0)
        except BaseException as exc:
            with self._state_lock:
                never_started = state.task_thread is thread
                if never_started:
                    state.task_thread = None
                    state.stop_event = None
                    state.user_answer_queue = None
                    # Keep admission locked until the terminal pair
                    # is published: a successor must not start and then
                    # have its spinner/transcript ended by this failure.
                    self._report_run_start_failure(tab_id, cmd, exc)
                    self._hand_back_messages_locked(state)
            if never_started:
                # Disposal can acquire a repository lock; worktree setup
                # takes that lock before STATE_LOCK, never in reverse.
                self._dispose_if_closed(tab_id)
            raise
        if pre_cancelled:
            # Route the never-started run through the normal terminal
            # cancellation — ``_cancel_outcome`` labelling, ``result``
            # and ``status`` broadcasts, state cleanup — WITHOUT
            # executing any user setup: ``_run_task`` raises the
            # cancelling ``KeyboardInterrupt`` at its top when it sees
            # the marker, right here on the dispatch thread.
            cmd["_pre_cancelled"] = True
            self._run_task(cmd)

    def _hand_back_messages_locked(self, state: AgentState) -> None:
        """Under ``_state_lock``: give back the messages typed into the unstarted run of *state*.

        The run was refused or failed to start.  A message admitted
        before it announced itself (:meth:`_admit_steer`) is echoed by
        that announcement alone (:meth:`_announce_run_locked`).  One it
        has not echoed goes back to its composer, named by its owed
        echo: the blocks a ``<task>`` message is queued as do not keep
        its id.  No agent reads the queues any more, so they are
        emptied.

        Args:
            state: The state the run was admitted on.
        """
        self._refuse_unanswered_prompts(state.tab_id, state.unattributed_prompt_echoes)
        state.unattributed_prompt_echoes.clear()
        state.pending_user_messages.clear()
        state.pending_user_attachments.clear()
        state.queued_followup_tasks.clear()
        state.queued_followup_files.clear()

    def _announce_run_locked(
        self, state: AgentState, cmd: dict[str, Any], publication: int | None, pin: str,
    ) -> None:
        """Under ``_state_lock``: tell the launching tab that its run starts.

        Sends the task text, the ``clear`` that empties the tab for the
        run's chat, the submit-time notice, the files the prompt was
        sent with (:meth:`_broadcast_early_files`) and the echo of every
        message typed since admission; the task text and the ``clear``
        name the run's prompt (``promptIds``), which is taken from
        here on (:meth:`_note_prompts_taken`): no refusal follows.
        One lock section with the
        caller's ``thread.start()``: a message is admitted under this
        lock, so one admitted while the run's thread is unstarted is
        echoed here, after the ``clear`` that would wipe an earlier
        echo (:meth:`_admit_steer`).

        A replay of another chat into the tab since admission
        publishes, then commits its chat view, its pin and its
        subscription (``_commit_replay_publication``).  One that
        published before this run did lost the tab to this run's
        registry row, committed or not: what it subscribed the tab to
        is dropped and the view and pin of
        admission are restored, so the runner continues from the task
        this tab was pinned on, not from the other chat's.  One that
        published after this run did and has committed owns the tab:
        nothing is sent, and the run goes on unseen in that tab, as
        when the rebinding lands after its start
        (``_subscribe_launching_tab_locked``).

        Args:
            state: The admitted run's state.
            cmd: The ``run`` command.
            publication: The generation of the run's registry
                publication; ``0`` when the tab was closed on every
                surface meanwhile and ``None`` for a sub-agent run,
                whose tab is client-local.
            pin: The task the tab was pinned on at admission (``""``
                for none).
        """
        tab_id, chat_id = state.tab_id, state.chat_id
        state.publication = publication
        prompt = _prompt_of(cmd)
        self._note_prompts_taken(tab_id, prompt)
        view, shown_pin = self._tab_view_locked(tab_id)
        view = view or chat_id
        if (view, shown_pin) != (chat_id, pin):
            if publication and not self.tab_registry.republished_since(tab_id, publication):
                self._printer_cleanup_tab(tab_id)
                self._tab_chat_views[tab_id] = chat_id
                self._pin_opened_task(tab_id, pin)
            elif view != chat_id:
                return
        if publication is not None:
            # The submit acknowledgement at the top of ``_cmd_run``
            # preceded the registration of a tab this run CREATES (a
            # Python client's ``api-…`` tab): no client had the tab yet
            # and every one dropped the text, so the transcript opened
            # without its task panel.  Unconditional: a ``has_tab``
            # check before the registration would race a ``closeTab``,
            # and clients apply a repeated ``setTaskText`` idempotently.
            self.printer.broadcast(
                name_prompts(
                    {"type": "setTaskText", "text": str(prompt or ""), "tabId": tab_id}, prompt,
                ),
            )
        # ``workDir``: the folder the run starts in, which the daemon
        # records when it is a task worktree nobody announced to the tab
        # (``WebPrinter._begin_tab_run``).
        start: dict[str, Any] = {
            "type": "clear", "chat_id": chat_id, "tabId": tab_id,
            "workDir": str(cmd.get("workDir") or self.work_dir),
        }
        self.printer.broadcast(name_prompts(start, prompt))
        self._broadcast_run_notice(cmd, tab_id)
        self._broadcast_early_files(cmd, tab_id)
        for text in state.unattributed_prompt_echoes:
            self._note_prompts_taken(tab_id, text)
            echo = name_prompts(
                {"type": "prompt", "text": str(text), "tabId": tab_id, "steer": True}, text,
            )
            echo.update(self.printer.sent_file_previews(owed_files(text), "", echo))
            _flag_waiting(echo, state, text)
            self.printer.broadcast(echo)

    def _report_run_start_failure(
        self, tab_id: str, cmd: dict[str, Any], exc: BaseException,
    ) -> None:
        """Broadcast the terminal events of a run whose thread never started.

        Mirrors the ``result`` / ``status running:false`` pair that
        ``_run_task`` emits when setup fails, for the case where the
        worker thread itself could not be started. The caller holds
        admission through publication, then disposes a closed tab outside
        the state lock.

        Args:
            tab_id: The tab whose run failed to start.
            cmd: The run command (its client run token is stamped on
                both events).
            exc: The error raised before the worker thread ran.
        """
        logger.warning(
            "Task could not be started: tab_id=%s error=%s", tab_id, exc,
            exc_info=True,
        )
        client_task_id = _client_task_id_of(cmd)
        identity = {"tabId": tab_id}
        if client_task_id:
            identity["taskId"] = client_task_id
        self.printer.broadcast({
            **_result_event(f"Task failed: {type(exc).__name__}: {exc}", success=False),
            **identity,
        })
        status_end: dict[str, Any] = {
            "type": "status", "running": False, **identity,
        }
        self.printer.broadcast(status_end)

    def _cmd_stop(self, cmd: dict[str, Any]) -> None:
        """Stop a running task.

        An optional ``taskId`` — the client-minted per-submission run
        token, sent by ``daemon_client.run``'s abort-cascade stop —
        restricts the stop to the run it belongs to: a synthetic
        ``api-…`` tab can be reused by a NEWER run after the original
        finishes, and a late tab-only stop would kill that innocent
        run.  UI stops send no ``taskId`` and behave as before.

        Somebody who may only read the task the tab reaches
        (``_resolve_running_state``) is refused: the button gets its
        ``stop_ack``, not accepted, and the sender the reason.  The
        task is checked and signalled in one hold of ``_state_lock``,
        under which no tab comes to show another task, so that
        ``_signal_stop`` finds the task that was checked: a Stop that
        was checked while its tab showed none stops none.  The Stop's
        watchdog waits for the task, which ends its run under that
        lock, so it is started after the hold (``_enforce_stop``).

        A page names the run its tab showed as the button was pressed,
        by the start that run's status announced (``runStartTs``): a
        click is sent once (``_ONCE_ONLY`` in ``media/transport.js``),
        but one held back by a dropped connection arrives when another
        task may run on the tab.  A Stop for another run than the one
        found stops nothing: its sender gets a ``stop_ack`` marked
        ``stale`` and the status of the run the tab shows, in the hold
        that checked, so that the page's next Stop names that run.
        """
        tab_id = str_field(cmd, "tabId")
        run_token = _client_task_id_of(cmd)
        sender = self._sender(cmd)
        self._warm(sender, cmd)
        with self._state_lock:
            state = self._resolve_running_state(tab_id, run_token)
            refusal = self._drive_refusal(sender, tab_id, state) if state is not None else ""
            stale = not refusal and state is not None and _stop_names_another_run(cmd, state)
            if stale:
                assert state is not None
                conn_id = str_field(cmd, "connId")
                self._broadcast_to_conn(
                    {"type": "stop_ack", "accepted": False, "stale": True, "tabId": tab_id},
                    conn_id,
                )
                self._broadcast_to_conn(
                    {
                        "type": "status",
                        "running": True,
                        "tabId": tab_id,
                        "startTs": state.run_start_ms,
                    },
                    conn_id,
                )
                return
            watchdog = None if refusal else self._signal_stop(tab_id, run_token)
        if not refusal:
            self._enforce_stop(tab_id, watchdog)
            return
        self._broadcast_to_conn(
            {"type": "stop_ack", "accepted": False, "tabId": tab_id}, str_field(cmd, "connId"),
        )
        self._refuse_cmd(cmd, refusal)

    def _cmd_interrupt_tool(self, cmd: dict[str, Any]) -> None:
        """Interrupt the tool call running on a tab's task (per-panel Stop).

        The task keeps running; only the tool call in progress returns
        early with ``"User interrupted the tool call."``.  ``callId``
        (the clicked panel's ``tool_call`` event id) and ``toolName``
        name the call the user clicked, so a click that arrives after
        that call finished cannot hit the next one.

        The task the tab reaches (``_resolve_running_state``) is
        resolved once, in one hold of ``_state_lock``: its tool call is
        interrupted there unless the sender may only read the task,
        who is refused like for a ``stop``.  The button's
        ``tool_interrupt_ack`` goes out after the hold, echoing the
        ``callId`` it names, to every client or, rejected, to the
        sender alone: a rejection gives back the Stop of the panel
        that asked, never one of another click still being honoured.
        """
        tab_id = str_field(cmd, "tabId")
        if not tab_id:
            logger.warning("Tool interrupt requested without a tabId; ignoring")
            return
        sender = self._sender(cmd)
        self._warm(sender, cmd)
        tool_name, call_id = str_field(cmd, "toolName"), _parse_int(cmd.get("callId"))
        with self._state_lock:
            state = self._resolve_running_state(tab_id)
            refusal = self._drive_refusal(sender, tab_id, state) if state is not None else ""
            accepted = (
                state is not None
                and not refusal
                and self._interrupt_tool_of_locked(state, tab_id, tool_name, call_id)
            )
        logger.info(
            "Tool interrupt for tab %s (task %s, tool %r, call %s): %s",
            tab_id, state.task_id if state is not None else "", tool_name, call_id,
            refusal or ("accepted" if accepted else "no matching running tool call"),
        )
        ack: dict[str, Any] = {"type": "tool_interrupt_ack", "accepted": accepted, "tabId": tab_id}
        if call_id is not None:
            ack["callId"] = call_id
        if accepted:
            self.printer.broadcast(ack)
            return
        self._broadcast_to_conn(ack, str_field(cmd, "connId"))
        if refusal:
            self._refuse_cmd(cmd, refusal)

    def _cmd_get_models(self, cmd: dict[str, Any]) -> None:
        """Send available models list to the requesting connection only.

        The reply echoes the command's ``generation``: the link of a
        registered machine stamps its command with one and takes the
        reply that echoes it for its answer.
        """
        self._get_models(cmd.get("connId", ""), request_generation(cmd))

    def _cmd_select_model(self, cmd: dict[str, Any]) -> None:
        """Make ``model`` the model of the tab's next tasks (the composer's model picker).

        The pick is the tab's alone, kept on its entry of the tab
        registry (``pickedModel``): it changes no default (not the
        daemon's ``_default_model``, nothing in ``config.json``), every
        page shows it, and a task of the tab whose command names no
        model runs on it; a tab without one runs on its project's
        default model, else on the daemon's
        (``_apply_project_defaults``).  ``isDefault: true`` says that
        ``model`` is what those defaults give the chat: the tab then
        has no pick.  The answer is a ``tabs_state``
        (:meth:`_answer_pick`).

        ``machine`` names the registered machine the model was picked
        for: the pick is kept here with that name
        (``pickedModelMachine``) for every page to show, and the rest
        is done by that machine's daemon, which is sent the command
        (``ServerApi._dispatch_now``).  Otherwise the pick is counted
        and dated for the picker's lists of the models used last and
        most (``model_usage``), and picking a model-routing SEA
        (``autorouter``) also fires its ``on_picked_as_model(work_dir)``
        hook with the tab's work directory, without waiting for it.

        A command that names no tab or no model (a malformed payload)
        is ignored.  A guest's pick is the tab's and nothing more: the
        lists of the models used last and most and the SEAs whose hook
        a pick runs are the owner's.
        """
        tab_id = str_field(cmd, "tabId")
        model = str_field(cmd, "model")
        if not tab_id or not model:
            return
        machine = str_field(cmd, "machine")
        picked = "" if cmd.get("isDefault") is True else model
        self._answer_pick(cmd, self.tab_registry.pick(tab_id, model=picked, machine=machine))
        if machine or user_context.current() is not None:
            return
        # Counted outside ``_state_lock``: the write waits for the
        # history database's writer turn (behind a long ``getHistory``,
        # say), and that lock is on the path of every other tab's
        # commands.
        try:
            _record_model_usage(model)
        except (OSError, sqlite3.Error):
            logger.warning("Could not count the pick of model %r", model, exc_info=True)
        # A real model name runs no hook.  Only the registry and the bytes of
        # a registered script are read here: whether a command is a picker
        # SEA is settled on the hook's thread, so a changed SEA's re-import
        # never stalls the command loop.
        run_picked_hook(model, self._tab_work_dir(tab_id), wait=False)

    def _answer_pick(self, cmd: dict[str, Any], changed: bool) -> None:
        """Send the ``tabs_state`` that answers the pick command *cmd*.

        Every page gets it when the pick *changed* the tab's entry, and
        when the page that picked waits for it: the snapshot echoes the
        command's ``ack``, until which that page shows its own pick.
        """
        ack = _opt_str(cmd.get("ack")) or ""
        if changed or ack:
            self._publish_tabs_state(ack)

    def _tab_work_dir(self, tab_id: str) -> str:
        """Return the tab's pinned work directory, else the daemon's."""
        return self.tab_registry.work_dir_of(tab_id) or self.work_dir

    def _cmd_get_history(self, cmd: dict[str, Any]) -> None:
        """Send conversation history to the requesting connection only.

        The rows are the ones its sender may see; ``scope`` narrows
        them to the sender's own (``"mine"``) or to what others shared
        with them (``"shared"``).
        """
        query = cmd.get("query")
        if not isinstance(query, str):
            query = None
        offset = _parse_int(cmd.get("offset", 0))
        generation = _parse_int(cmd.get("generation", 0))
        limit = _parse_int(cmd.get("limit", 0))
        self._get_history(
            query,
            # A JSON integer has no size limit; SQLite's OFFSET and
            # LIMIT take 64 bits (a negative OFFSET reads as 0).  Half
            # that range is past any table and leaves room for the page
            # size ``_get_history`` adds to it.
            0 if offset is None else max(0, min(offset, 2**62)),
            0 if generation is None else generation,
            cmd.get("connId", ""),
            str_field(cmd, "tag"),
            str_field(cmd, "machine"),
            str_field(cmd, "workDir"),
            str_field(cmd, "project"),
            # The rows of the page; none asked for is the default.
            0 if limit is None else max(0, min(limit, 2**62)),
            viewer=sender_of(cmd),
            scope=str_field(cmd, "scope"),
        )

    def _cmd_get_task_usage(self, cmd: dict[str, Any]) -> None:
        """Send the totals of the listed tasks to the requesting connection only.

        Asked by a daemon whose tasks ran these as sub-agents here
        (``run_agent(machine=...)``), to charge their local parents the
        spend added after the fold
        (:func:`~kiss.server.task_update.sync_remote_subtask_usage`).  The
        ``taskUsage`` reply maps each listed task that has a row to its
        ``cost``, ``tokens``, ``steps`` and per-model split
        (:func:`~kiss.agents.sorcar.persistence._task_usage`).  Then a
        sync of this daemon's own remote sub-agents starts in the
        background, at most once a minute
        (:data:`~kiss.server.task_update.REMOTE_USAGE_NESTED_INTERVAL_S`):
        in a nested dispatch the late spend of a sub-agent's own remote
        sub-agents reaches the asking daemon's next request.  The
        registered machines are the owner's, so only the owner's
        request starts it (as ``getSpendReport`` does): a guest's asks
        no machine anything.

        A history the read fails on is answered too, with a
        ``taskUsage`` that carries ``error`` and no ``tasks`` (the asker
        charges nothing now and asks again later): its link would wait
        out its timeout for a missing answer, then drop its connection.
        """
        from kiss.agents.sorcar.machines import load_machines
        from kiss.server.task_update import (
            REMOTE_USAGE_NESTED_INTERVAL_S,
            start_remote_usage_sync,
        )

        ids = cmd.get("taskIds")
        task_ids = [i for i in ids if isinstance(i, str)][:500] if isinstance(ids, list) else []
        try:
            tasks = _task_usage(task_ids)
        except (sqlite3.Error, OSError) as e:
            logger.warning("getTaskUsage failed", exc_info=True)
            self._broadcast_to_conn(
                {"type": "taskUsage", "error": str(e)}, cmd.get("connId", ""),
            )
            return
        self._broadcast_to_conn({"type": "taskUsage", "tasks": tasks}, cmd.get("connId", ""))
        if sender_of(cmd).owner:
            start_remote_usage_sync(
                self.printer, load_machines(), min_interval=REMOTE_USAGE_NESTED_INTERVAL_S,
            )

    def _cmd_set_favorite(self, cmd: dict[str, Any]) -> None:
        """Persist the favourite flag on a task history row."""
        task_id = _opt_str(cmd.get("taskId"))
        if task_id is None:
            return
        # Merges ``{"is_favorite": <bool>}`` into the row's ``extra``
        # JSON, preserving its other keys.  No broadcast: the
        # originating page updates its star optimistically and the
        # next ``getHistory`` refresh shows the persisted flag to
        # every other client.
        _set_task_favorite(task_id, bool(cmd.get("isFavorite", False)))

    def _cmd_set_chat_summary(self, cmd: dict[str, Any]) -> None:
        """Store the title the user typed over a chat's summary in the CHATS panel.

        An empty ``summary`` drops the user's title, so the computed
        summary shows again.  Every page is nudged to refresh its
        history so the other surfaces pick the new title up.
        """
        chat_id = _opt_str(cmd.get("chatId"))
        if not chat_id:
            return
        summary = cmd.get("summary")
        _set_chat_summary(chat_id, summary.strip() if isinstance(summary, str) else "")
        self.printer.broadcast({"type": "tasks_updated"})

    def _set_history_flag(
        self, row_id: Any, setter: Callable[[str, bool], bool], value: Any,
    ) -> None:
        """Write a flag of the CHATS panel (a star, a pin), then have every page refetch.

        Args:
            row_id: The command's ``chatId`` or ``taskId``; a command
                that names none changes nothing.
            setter: The persistence function that writes the flag.
            value: The command's new value for the flag.
        """
        target = _opt_str(row_id)
        if target is None:
            return
        setter(target, bool(value))
        self.printer.broadcast({"type": "tasks_updated"})

    def _cmd_set_chat_favorite(self, cmd: dict[str, Any]) -> None:
        """Persist the favourite star the user gave a chat in the CHATS panel.

        Every page is nudged to refresh its history so the other
        surfaces show the star too.
        """
        self._set_history_flag(cmd.get("chatId"), _set_chat_favorite, cmd.get("isFavorite"))

    def _cmd_set_pinned(self, cmd: dict[str, Any]) -> None:
        """Persist the pin the user gave a task row in the CHATS panel.

        Every page is nudged to refresh its history: a pin moves the
        row to the Pinned section on every surface.
        """
        self._set_history_flag(cmd.get("taskId"), _set_task_pinned, cmd.get("isPinned"))

    def _cmd_set_chat_pinned(self, cmd: dict[str, Any]) -> None:
        """Persist the pin the user gave a chat in the CHATS panel.

        Every page is nudged to refresh its history, as for a task's pin.
        """
        self._set_history_flag(cmd.get("chatId"), _set_chat_pinned, cmd.get("isPinned"))

    def _cmd_get_projects(self, cmd: dict[str, Any]) -> None:
        """Send the asking page the projects its user may see and the chats that are in them."""
        with _PROJECTS_PUBLISH_LOCK:
            self._broadcast_to_conn(
                link_answer(cmd, projects_event(sender_of(cmd), with_chats=True)),
                cmd.get("connId", ""),
            )

    def _publish_projects(self, project_id: str, seen: Collection[str] = ()) -> None:
        """Send the connected users who may see project *project_id* their ``projects``.

        One event per user: a project is listed for its owner and for
        those it is shared with, its API keys for its owner alone.
        The list of anybody else is what it was, so they are sent
        nothing: an event would tell them when somebody they share
        nothing with works on a project.  With one user that is the
        user.  Callers hold ``_PROJECTS_PUBLISH_LOCK``.

        Args:
            project_id: The project that was saved, pinned or deleted.
            seen: The users who saw it before it was deleted, as the
                printer names them (``""`` for the owner): nobody sees
                it now.
        """
        for user, viewer in self.printer.connected_viewers().items():
            if user in seen or mode_of(viewer, "project", project_id):
                self.printer.broadcast_to_user(user, projects_event(viewer, False))

    def _ask_to_write(
        self, viewer: access.Viewer, cmd: dict[str, Any], chat_id: str, fresh: bool = False,
    ) -> None:
        """Take the message of *cmd*, which its sender may write into chat *chat_id* with ask.

        Where chats are shared between users, such a message waits
        until an owner of the chat allows it.  A machine of one user
        shares nothing, so its access rules send no message here
        (``access.ASK_FIRST`` is the verdict of no chat); one that
        comes is given back to its page with the reason: its sender
        need not ask (``access.ASK_NO_MORE``).  The running state of
        the tab, which its page raised for a prompt that was to start
        a task, is lowered with it (:meth:`_refuse_run`).

        Args:
            viewer: Who sent the command.
            cmd: The ``run`` or ``appendUserMessage`` command.
            chat_id: The chat the message is for.
            fresh: Whether the message was to start a task of its own
                (a ``run`` in a tab that shows no running task).
        """
        tab_id = str_field(cmd, "tabId")
        if fresh:
            self._refuse_run(tab_id, access.ASK_NO_MORE, cmd=cmd)
        else:
            self._broadcast_prompt_refused(tab_id, access.ASK_NO_MORE, _prompt_of(cmd))

    @staticmethod
    def _waiting_writes(viewer: access.Viewer, chat_id: str) -> list[dict[str, Any]]:
        """Return the messages that wait in chat *chat_id* as a page of *viewer* shows them.

        The messages somebody wrote into the chat with ask, which wait
        until an owner of the chat allows them (:meth:`_ask_to_write`).
        None on a machine of one user, where nobody writes with ask.

        Args:
            viewer: The user of the page.
            chat_id: The chat.
        """
        return []

    def _publish_write_requests(self, chat_id: str) -> None:
        """Tell every tab that shows chat *chat_id* which messages wait there for its user.

        Nothing on a machine of one user, where no message waits
        (:meth:`_waiting_writes`).
        """

    def _end_void_writes(self) -> None:
        """Drop the waiting messages whose senders may write with ask no longer; tell their chats.

        Called after a change of what somebody may do in a chat (its
        project or a task of it went).  Nothing on a machine of one
        user, where no message waits (:meth:`_waiting_writes`).
        """

    def _publish_chat_project(
        self,
        chat_id: str,
        project_id: str,
        *,
        left: str = "",
        global_events: bool = False,
        move_id: str = "",
    ) -> None:
        """Tell every connected user who may read chat *chat_id* the project it is in now.

        The ``chatProject`` of somebody who may not see the project
        says the chat is in none.  Whoever does not own the chat may
        see it, or no longer see it, through the project it entered or
        left: the history of who reads it now, and of who sees the
        project it left, is nudged (``tasks_updated``).  Nobody else
        saw the chat or sees it, so nobody else is told that it moved.
        Callers hold ``_PROJECTS_PUBLISH_LOCK``.

        Args:
            chat_id: The chat that moved.
            project_id: The project it is in now; ``""`` for none.
            left: The project it was in before; ``""`` for none.
            global_events: Stamp each event with the empty tab id, for a
                run that moves its own chat: sent from the run's thread
                without that stamp, they would be events of its task.
            move_id: The ``moveId`` of the ``setChatProject`` that moved
                it, echoed in each ``chatProject``: the page that sent
                it tells its answer from another page's move.
        """
        stamp = {"tabId": ""} if global_events else {}
        move = {"moveId": move_id} if move_id else {}
        for user, viewer in self.printer.connected_viewers().items():
            mode = mode_of(viewer, "chat", chat_id)
            if mode:
                seen = project_id if mode_of(viewer, "project", project_id) else ""
                self.printer.broadcast_to_user(
                    user,
                    {"type": "chatProject", "chatId": chat_id, "projectId": seen, **stamp, **move},
                )
            if mode != access.OWNER and (mode or (left and mode_of(viewer, "project", left))):
                self.printer.broadcast_to_user(user, {"type": "tasks_updated", **stamp})

    def _refuse_project(self, cmd: dict[str, Any], project_id: str, text: str) -> None:
        """Answer a ``saveProject`` that wrote nothing with a ``projectError``.

        Args:
            cmd: The request (its ``connId`` scopes the event, its
                ``requestId`` names the panel that sent it).
            project_id: The project the request named (``""`` for a new one).
            text: The refusal, shown in that panel.
        """
        self._broadcast_to_conn(
            link_answer(cmd, {
                "type": "projectError", "id": project_id,
                "requestId": str(cmd.get("requestId", "") or ""), "text": text,
            }),
            cmd.get("connId", ""),
        )

    def _refuse_project_write(self, cmd: dict[str, Any], what: str, error: Exception) -> None:
        """Tell the sender of *cmd*, and nobody else, that the database did not take its write.

        A delete, a pin or a move of a chat that the database fails
        wrote nothing.  Its sender is told, as that of a save is
        (:meth:`_refuse_project`): a page puts the chat it moved back,
        and a daemon that forwarded the command for one of its pages
        does not take the silence for a write that was made
        (``sidebar_panels.machine_project_write``).

        Args:
            cmd: The ``deleteProject``, ``setProjectPinned`` or
                ``setChatProject`` command.
            what: What the command was to do ("delete the project").
            error: Why the database did not.
        """
        logger.warning("Could not %s", what, exc_info=True)
        refusal = refusal_event(cmd, f"Could not {what}: {error}.")
        self._broadcast_to_conn({**refusal, "command": cmd["type"]}, cmd.get("connId", ""))

    def _cmd_save_project(self, cmd: dict[str, Any]) -> None:
        """Create or update a project of the Projects page.

        ``project`` holds ``id`` (absent or empty: a new project),
        ``name``, ``description``, ``isPinned`` and ``settings``: the
        settings the project is to have (what it overrides already and
        what the user set in its panel; a setting the user left alone
        is not sent, the page's copy of the product's settings being
        possibly older than this daemon's), of which only what differs
        from the product's settings is stored
        (:func:`~kiss.agents.sorcar.projects.settings_overrides`).  A
        request that carries no ``settings`` writes none: a new project
        overrides nothing, and the stored ones of an existing project
        stay as they are (they are not read and written back), also
        those another page or another process saves meanwhile.

        A page sends what its user left alone as it has the project
        listed, which is older than the stored project once another
        page has saved it and this one was not told yet.  So the save
        of an existing project says in ``changed`` (a list beside
        ``project``) what it changes: ``name``, ``description``,
        ``settings.<key>`` for a setting and ``api_keys.<NAME>`` for an
        API key.  Those alone are written, a setting or a key that is
        named and not carried being dropped, and the rest stays as
        stored (:func:`~kiss.agents.sorcar.persistence._save_project`).
        A request without the list replaces the three as before.

        The sender gets ``projectSaved`` and every page the new ``projects``
        list; a request without a name, or for a project that is gone,
        writes nothing and is answered with ``projectError``, as is one
        the database fails: the panel that sent it awaits an answer (the
        form of a new project is locked until one comes).

        A new project is its sender's; an existing one is saved by its
        owner alone, and anybody else gets the refusal as
        ``projectError``.  So does a guest who gives a project a folder
        they work in only because it was shared with them, or not at
        all (:func:`access.own_folder <kiss.server.access.own_folder>`):
        the folder of a project is lent to whoever the project is
        shared with in full mode.  The ``projects`` list goes to every
        connected user as they may see it (:meth:`_publish_projects`).
        """
        from kiss.core.user_config import get_current_api_keys, load_config

        viewer = sender_of(cmd)
        raw = cmd.get("project")
        raw = raw if isinstance(raw, dict) else {}
        project_id = _opt_str(raw.get("id")) or ""
        name, description = (
            value.strip() if isinstance(value, str) else ""
            for value in (raw.get("name"), raw.get("description"))
        )
        if not name:
            self._refuse_project(cmd, project_id, "A project needs a name.")
            return
        with _PROJECTS_PUBLISH_LOCK:
            try:
                if project_id and _get_project(project_id) is None:
                    self._refuse_project(cmd, project_id, "This project no longer exists.")
                    return
                refusal = access.refusal(
                    mode_of(viewer, "project", project_id) if project_id else access.OWNER,
                    access.OWNER,
                )
                if refusal:
                    self._refuse_project(cmd, project_id, refusal)
                    return
                settings: dict[str, Any] | None = None
                if "settings" in raw:
                    # The product's default folder is the one in use (what
                    # ``configData`` shows): a daemon started with a folder
                    # of its own does not store it.  A guest's is the work
                    # folder of their home: the folder the owner works in
                    # is to a guest's project a folder like any other.
                    settings = projects.settings_overrides(
                        raw["settings"],
                        load_config() | {"work_dir": guest.work_dir("") or self.work_dir},
                        get_current_api_keys(),
                    )
                    folder = settings.get("default_work_dir", "")
                    if folder and not viewer.owner and not access.own_folder(viewer.user, folder):
                        self._refuse_project(cmd, project_id, access.FOLDER_NOT_OWN)
                        return
                    # Its API keys are replaced in tool output from now on.  Before the
                    # row is written: a running task that reads a key from the
                    # database must find it a secret of its output already.
                    projects.register_keys(settings)
                pinned = raw.get("isPinned")
                changed = cmd.get("changed")
                saved_id = _save_project(
                    project_id,
                    name[: projects.NAME_MAX],
                    description[: projects.DESCRIPTION_MAX],
                    settings,
                    pinned if isinstance(pinned, bool) else None,
                    # ``""`` is the owner of the machine, whatever address they have.
                    "" if viewer.owner else viewer.user,
                    changed if isinstance(changed, list) else None,
                )
            except (sqlite3.Error, OSError) as e:
                logger.warning("Could not save project %r", project_id, exc_info=True)
                self._refuse_project(cmd, project_id, f"Could not save the project: {e}.")
                return
            if not saved_id:
                # Deleted by another process between the read and the write.
                self._refuse_project(cmd, project_id, "This project no longer exists.")
                return
            self._broadcast_to_conn(
                link_answer(cmd, {
                    "type": "projectSaved", "id": saved_id,
                    "requestId": str(cmd.get("requestId", "") or ""),
                }),
                cmd.get("connId", ""),
            )
            self._publish_projects(saved_id)

    def _cmd_delete_project(self, cmd: dict[str, Any]) -> None:
        """Delete a project; its chats stay, in no project.

        Every connected user who saw it gets their ``projects``, and
        those the project was shared with, who saw its chats through
        it, a nudge to list their history again (``tasks_updated``);
        their tabs then show what is left to them (``AgentServer.revoke``), and
        after that what they wrote into its chats with ask waits no
        longer (:meth:`_end_void_writes`).  A delete the database fails
        is an ``error`` to the sender (:meth:`_refuse_project_write`).
        """
        project_id = _opt_str(cmd.get("projectId")) or ""
        with _PROJECTS_PUBLISH_LOCK:
            viewers = self.printer.connected_viewers()
            try:
                saw = {
                    user: mode_of(viewer, "project", project_id)
                    for user, viewer in viewers.items()
                }
                deleted = _delete_project(project_id)
            except (sqlite3.Error, OSError) as e:
                self._refuse_project_write(cmd, "delete the project", e)
                return
            grantees = {
                user: viewers[user] for user, mode in saw.items() if mode in access.SHARED_MODES
            }
            if not deleted:
                return
            self._publish_projects(project_id, [user for user, mode in saw.items() if mode])
            for user in grantees:
                self.printer.broadcast_to_user(user, {"type": "tasks_updated"})
        for viewer in grantees.values():
            self.revoke(viewer.user)
        self._end_void_writes()

    def _cmd_set_project_pinned(self, cmd: dict[str, Any]) -> None:
        """Persist the pin of a project.  Every connected user who sees it gets ``projects``.

        A pin the database fails is an ``error`` to the sender
        (:meth:`_refuse_project_write`).
        """
        project_id = _opt_str(cmd.get("projectId")) or ""
        with _PROJECTS_PUBLISH_LOCK:
            try:
                pinned = _set_project_pinned(project_id, bool(cmd.get("pinned")))
            except (sqlite3.Error, OSError) as e:
                self._refuse_project_write(cmd, "pin the project", e)
                return
            if pinned:
                self._publish_projects(project_id)

    def _cmd_set_chat_project(self, cmd: dict[str, Any]) -> None:
        """Put a chat in a project, or (``projectId`` ``""``) take it out of its project.

        Everybody who may read the chat gets ``chatProject``
        (:meth:`_publish_chat_project`), and the tabs of a connected
        user who reaches the chat through the project it left or the
        one it entered show what that user may see now
        (``AgentServer.revoke``): the tasks they read can be others
        while the mode of the chat is what it was (a task of it that
        is shared with them alone keeps it readable).  What somebody
        wrote into the chat with ask, who may ask there no longer,
        waits no longer: dropped in the hold the chat is moved in, so
        that a second command that moves the chat back at once leaves
        no message waiting through both.  A project that is gone, and a
        move the database fails (:meth:`_refuse_project_write`), is an
        ``error`` to the sender, named as every refusal of the command
        is (:func:`refusal_event`), and nothing is written.
        """
        chat_id = _opt_str(cmd.get("chatId"))
        project_id = cmd.get("projectId")
        if chat_id is None or not isinstance(project_id, str):
            return
        with _WRITE_REQUESTS_LOCK, _PROJECTS_PUBLISH_LOCK:
            viewers = list(self.printer.connected_viewers().values())
            try:
                reached = [mode_of(viewer, "chat", chat_id) for viewer in viewers]
                left = _chat_project(chat_id)
                _set_chat_project(chat_id, project_id)
            except LookupError:
                refusal = refusal_event(cmd, "This project no longer exists.")
                self._broadcast_to_conn(
                    {**refusal, "command": "setChatProject"}, cmd.get("connId", ""),
                )
                return
            except (sqlite3.Error, OSError) as e:
                self._refuse_project_write(cmd, "move the chat", e)
                return
            self._publish_chat_project(
                chat_id, project_id, left=left, move_id=str_field(cmd, "moveId"),
            )
            void = access.drop_void_writes()
        for viewer, before in zip(viewers, reached):
            after = mode_of(viewer, "chat", chat_id)
            # A chat of their own shows what it showed.
            through = after != access.OWNER and any(
                mode_of(viewer, "project", project) for project in (left, project_id) if project
            )
            if after != before or through:
                self.revoke(viewer.user)
        for voided in void:
            self._publish_write_requests(voided)

    def _answer_task_tags(self, cmd: dict[str, Any], event: dict[str, Any]) -> None:
        """Send the ``taskTags`` *event* to the sender of *cmd* alone.

        The ``generation`` of a machine link's command is echoed
        (:func:`request_generation`): the link takes no other
        ``taskTags`` for its answer, so the one pushed to every
        connection for another client's edit never passes for it.

        Args:
            cmd: The ``getTaskTags`` / ``setTaskTags`` command.
            event: Its :func:`_task_tags_event`.
        """
        if generation := request_generation(cmd):
            event = {**event, "generation": generation}
        self._broadcast_to_conn(event, cmd.get("connId", ""))

    def _cmd_get_task_tags(self, cmd: dict[str, Any]) -> None:
        """Tell the requesting page the tags of the task its Task Info line shows.

        Answered with the task's ``taskTags`` (:func:`_task_tags_event`).
        """
        task_id = str(cmd.get("taskId") or "")
        running = self._get_running_task_ids()
        with _TASK_TAGS_PUBLISH_LOCK:
            answer = _read_task_tags(task_id, running)
            self._answer_task_tags(cmd, _task_tags_event(task_id, *answer))

    def _cmd_set_task_tags(self, cmd: dict[str, Any]) -> None:
        """Store the tags the user edited in the Task Info line on a finished task's row.

        ``tags`` is the task's whole new set: names of
        :data:`~kiss.agents.sorcar.task_metadata.ALL_TAGS`, at least
        one, stored without repeats in that vocabulary's order.  Every
        page of a user who may read the task is then sent a ``taskTags``
        of the set stored (the ones
        showing the task repaint its Tags row; the sender's page knows
        its edit's answer by that set), and every page is nudged to refetch its
        history, whose rows and Tag filter read the same column.  A
        machine link's command (one carrying a ``generation``) is
        answered besides with a copy echoing it, as
        :meth:`_broadcast_my_models` answers one.

        A refused set changes nothing and is answered to the sender
        alone: the row's ``taskTags`` as stored, the reason its
        ``error``.  Refused are an empty set, a name outside the
        vocabulary, a row that does not exist, has no tags yet or is
        that of a task still running (its task's end derives them), a
        history that cannot be written, and an edit made on tags the
        row no longer holds: ``expectedTags``, the set the page showed
        (absent from an older page's command), names them, and another
        window's edit stored since would otherwise be undone.
        """
        task_id = str(cmd.get("taskId") or "")
        tags = cmd.get("tags") or []
        expected = cmd.get("expectedTags")
        running = self._get_running_task_ids()
        error = _task_tags_refusal(tags)
        if not error and expected is not None and _task_tags_refusal(expected):
            # A malformed base is refused: dropped, it would store the
            # edit over whatever the row holds.
            error = "The tags shown are not a task's tags."
        stored: list[str] = []
        with _TASK_TAGS_PUBLISH_LOCK:
            if not error:
                stored = [tag for tag in ALL_TAGS if tag in tags]
                try:
                    if not _set_task_tags(task_id, stored, running, expected):
                        error = _NO_TAGS_TO_EDIT
                except (sqlite3.Error, OSError) as e:
                    logger.warning("Could not save the tags of task %s", task_id, exc_info=True)
                    error = f"Could not save the task's tags: {e}."
            if error:
                kept, editable, _unreadable = _read_task_tags(task_id, running)
                if error == _NO_TAGS_TO_EDIT and editable:
                    # The row takes edits: it no longer holds the tags
                    # this one was made on.
                    error = _TAGS_CHANGED_MEANWHILE
                self._answer_task_tags(cmd, _task_tags_event(task_id, kept, editable, error))
                return
            event = _task_tags_event(task_id, stored, True)
            # The explicit empty ``tabId`` makes the event a global one: an
            # event naming a ``taskId`` and no tab is one of that task's
            # transcript to the printer, which would record it there.
            # It goes to those who may read the task.
            for user, viewer in self.printer.connected_viewers().items():
                if mode_of(viewer, "task", task_id):
                    self.printer.broadcast_to_user(user, {**event, "tabId": ""})
            if request_generation(cmd):
                self._answer_task_tags(cmd, event)
        self.printer.broadcast({"type": "tasks_updated"})

    def _cmd_set_task_budget(self, cmd: dict[str, Any]) -> None:
        """Change what the running task of a Task Info line may spend.

        ``maxBudget`` (USD, a finite number above zero) becomes the
        budget of the task ``taskId`` while its agent runs it in this
        process, a sub-agent's task included.  The agent takes it for
        every later limit check of the task, stores it on the task's
        row and publishes the task's ``task_settings`` again
        (:meth:`ChatSorcarAgent.set_max_budget`); what the job of a
        dispatching agent holds of its caller's budget for a sub-task
        follows (:func:`~kiss.agents.sorcar.agent_dispatch.set_reserved_budget`).
        Changes are taken one after the other (``_TASK_BUDGET_LOCK``).

        A running task spends on the keys of the user it runs for, so
        its budget is that user's to change, as the task is theirs
        alone to answer and to steer (:meth:`_unheard`): in a chat of
        their own, and in one that is shared with them in full.
        Anybody else is refused (``access.OWNER_OF_ITEM_ONLY``) and
        told no budget.  Of those the door lets through, that is
        somebody who neither owns the task nor sent it, whether it
        runs or not (:func:`access.budget_refusal
        <kiss.server.access.budget_refusal>`), and the owner of the
        chat it runs in once it runs for somebody else.

        The sender alone is answered, always, with a ``taskBudget``
        (:func:`task_budget_event`) of the budget the task runs under
        after the command.  A command that changed nothing says why in
        the answer's ``error``: a value that is no budget, a task that
        does not run here, a sender it does not run for, a history
        that cannot be written.
        """
        task_id = str(cmd.get("taskId") or "")
        sender = self._sender(cmd)
        refusal = access.budget_refusal(sender.viewer, task_id, sender.mode("task", task_id))
        if refusal:
            self._broadcast_to_conn(task_budget_event(cmd, None, refusal), cmd.get("connId", ""))
            return
        budget = valid_budget(cmd.get("maxBudget"))
        state = agent_state.get(task_id)
        # The command as a message of its sender, whom ``ServerApi.dispatch`` stamped on it.
        message = sent_by("", str_field(cmd, "user"))
        with self._state_lock:
            agent = state.agent if state is not None else None
            unheard = state is not None and self._unheard(state, message)
        error = ""
        with _TASK_BUDGET_LOCK:
            if budget is None:
                error = BUDGET_NOT_A_BUDGET
            elif state is None or agent is None or agent.running_budget(task_id) is None:
                error = BUDGET_NOT_RUNNING
            elif unheard:
                error = access.OWNER_OF_ITEM_ONLY
            else:
                try:
                    if agent.set_max_budget(budget, task_id):
                        set_reserved_budget(state.tab_id, budget)
                    else:
                        error = BUDGET_NOT_RUNNING
                except (sqlite3.Error, OSError) as e:
                    logger.warning("Could not save the budget of task %s", task_id, exc_info=True)
                    error = f"Could not save the task's budget: {e}."
            if error:
                budget = (
                    agent.running_budget(task_id) if agent is not None and not unheard else None
                )
            self._broadcast_to_conn(task_budget_event(cmd, budget, error), cmd.get("connId", ""))

    def _cmd_open_external(self, cmd: dict[str, Any]) -> None:
        """Open an ``http(s)`` link of the chat in the user's default browser.

        The standalone app window (``kiss-app``, a Chromium ``--app``
        window) has no browser UI, so the page sends the links it
        shows here instead of following them in the window.  The
        opener can wait a few seconds for a launcher that fails at
        once, so it runs off the command thread; the page gets an
        ``openExternalResult`` either way and falls back to its own
        ``window.open`` when nothing opened (a headless daemon).
        """
        url = _opt_str(cmd.get("url"))
        conn_id = str(cmd.get("connId", "") or "")
        if not url or not url.lower().startswith(("http://", "https://")):
            return
        self._reply_from_thread(
            "openExternalResult", functools.partial(_open_external_report, url), conn_id,
            "open-external", url=url,
        )

    def _refuse_delete(self, cmd: dict[str, Any], what: str, why: str) -> str:
        """Tell the requesting page that *what* cannot be deleted, and *why*.

        Returns:
            The notice's text.
        """
        text = f"Cannot delete {what}: {why}"
        self._broadcast_to_conn(
            {"type": "notice", "text": text, "tabId": str(cmd.get("tabId", "") or "")},
            cmd.get("connId", ""),
        )
        return text

    def _close_tab_on_chat(self, tab_id: str, chat_id: str) -> None:
        """Close *tab_id* as ``_close_tab`` does, if it still shows *chat_id*.

        The close of a tab listed on a deleted chat: another chat
        opened in the tab since the listing keeps it.  The removal and
        the ``frontend_closed`` mark are one ``_state_lock`` section, as
        in ``_close_tab_if_generation``.
        """
        with self._state_lock:
            removal_token = self.tab_registry.close_tab(tab_id, save=False, chat_id=chat_id)
            state = agent_state.find_by_tab(tab_id) if removal_token else None
            if state is not None:
                state.frontend_closed = True
        if removal_token:
            self.tab_registry.flush()  # with the lock free (``TabRegistry.pick``)
            self._broadcast_tabs_state()
            self._drop_tab_state(tab_id, removal_token=removal_token)

    def _cmd_delete_task(self, cmd: dict[str, Any]) -> None:
        """Delete one task (and its sub-tasks) from history.db at the CHATS panel's request.

        A live task is never deleted — nor a finished task whose
        sub-task (deleted with it) still runs: the worker still appends
        events to the row, and the page shows a notice instead.  Every
        page is nudged to refresh its history once the rows are gone.
        """
        task_id = _opt_str(cmd.get("taskId"))
        if task_id:
            self._delete_history(cmd, "the task", _task_tree, "", _delete_task, task_id)

    def _cmd_delete_chat(self, cmd: dict[str, Any]) -> None:
        """Delete a chat — all its tasks, their events and its title — from history.db.

        Refused with a notice while any task the delete would remove
        (a task of the chat, or a sub-task of one) is running.
        """
        chat_id = _opt_str(cmd.get("chatId"))
        if chat_id:
            self._delete_history(cmd, "the chat", _chat_task_tree, chat_id, _delete_chat, chat_id)

    def _delete_history(
        self,
        cmd: dict[str, Any],
        what: str,
        tree: Callable[[str], list[str]],
        chat_id: str,
        delete: Callable[[str, list[str]], int],
        key: str,
    ) -> None:
        """Run ``delete(key)`` unless a task it would remove is running, then nudge the pages.

        Every page of a machine of one user lists its history again
        (``tasks_updated``); where the machine has guests, the pages of
        the sender, of whom the sender shares with
        (:func:`access.nudged <kiss.server.access.nudged>`) and of the
        connected users the deleted task or chat was shared with, be
        nothing else shared with them.  The tabs of those users then show
        what is left to them (``AgentServer.revoke``), and a tab in
        which another user than the sender read a deleted chat closes,
        as one does whose share was taken back: nothing of the chat is
        left to read.  Last, a message that waited to be allowed
        through a share of a deleted task waits no longer
        (:meth:`_end_void_writes`; those of a deleted chat went with
        it).

        The liveness check and the admission of new runs form one
        critical section under ``_state_lock``: ``_cmd_run`` registers
        a new task's state under the same lock and waits while
        ``_history_deletes`` is up, so a run that starts after the
        check cannot lose its freshly inserted row.  The database
        delete itself runs outside the lock.

        The ids the delete would remove (``tree(key)``) are read only
        once admissions are barred: a sub-task admitted after an
        earlier read is known to the check only through its parent,
        which that read may not have named yet (a child that finished
        meanwhile), while ``delete`` removes the tree as it is then.

        A task another process runs on the same history (a ``kiss`` CLI
        run, a second daemon) has no state here: ``delete`` knows it by
        its row and refuses the same way (``TaskRunningError``).

        A history the read or the delete fails on is a refusal too,
        worded with the failure: the rows are still there.

        A command stamped ``generation`` (sent over a daemon link, see
        :func:`~kiss.server.sidebar_panels.machine_history_write`) is
        answered with a ``historyDeleted`` echoing it, its ``refused``
        the refusal's text or empty.

        Args:
            cmd: The ``deleteTask`` / ``deleteChat`` command (for the refusal notice).
            what: What the refusal notice names ("the task" / "the chat").
            tree: ``persistence._task_tree`` or ``_chat_task_tree``: the
                persisted task ids the delete of *key* would remove.
            chat_id: The chat being deleted, or ``""`` for a single task.
            delete: ``persistence._delete_task`` or ``_delete_chat``, which
                appends the chats it deleted to the list it is passed.
            key: The task or chat id passed to *tree* and *delete*.
        """
        refused = ""
        grantees: dict[str, access.Viewer] = {}
        kind = "chat" if chat_id else "task"
        # The chats whose tabs close: the deleted one, or the chat of a
        # deleted task that was its last (deleted with it).  The delete
        # names it from its own transaction: looked up before, another
        # delete may take the chat's other tasks meanwhile, and a lookup
        # that failed afterwards would answer a done delete as refused.
        gone: list[str] = []
        with self._state_lock:
            self._history_deletes += 1
        try:
            grantees = {
                user: viewer for user, viewer in self.printer.connected_viewers().items()
                if mode_of(viewer, kind, key) in access.SHARED_MODES
            }
            task_ids = tree(key)
            # Whose prompts go: a chat holds those of everybody who wrote in it.
            typed_by = {_task_user(task_id) for task_id in task_ids}
            with self._state_lock:
                if _any_running(task_ids, chat_id):
                    raise TaskRunningError
            delete(key, gone)
            # Timed and stored in one lock hold, as a maximum: a
            # delete that read the clock first and stored last would
            # move the cut back before the later deletion, whose
            # prompt a page then keeps (its refresh is a delta).
            with self._state_lock:
                cuts = dict(self._input_history_cuts)
                now = time.time()
                for user in typed_by:
                    cuts[user] = max(cuts.get(user, 0.0), now)
                self._input_history_cuts = tuple(cuts.items())
        except TaskRunningError:
            refused = self._refuse_delete(cmd, what, "its task is still running. Stop it first.")
        except (sqlite3.Error, OSError) as e:
            logger.warning("Could not delete %s %s", what, key, exc_info=True)
            refused = self._refuse_delete(cmd, what, str(e))
        finally:
            with self._state_lock:
                self._history_deletes -= 1
                self._history_delete_done.notify_all()
        if not refused:
            self.printer.broadcast({"type": "tasks_updated"})
            ctx = user_context.current()
            told = access.nudged(ctx.user if ctx is not None else "") or ()
            for user, viewer in grantees.items():
                # Whom nothing of the sender's is shared with any more is not told with the sender.
                if user not in told:
                    self.printer.broadcast_to_user(user, {"type": "tasks_updated"})
                self.revoke(viewer.user)
            if gone:
                # A chat without a task is anybody's, so ``revoke`` takes a tab
                # on the deleted chat for one on a chat of its user's own.
                deleter = sender_of(cmd)
                for tab_id, shown, _ in self.tab_registry.bound_tabs():
                    if shown in gone and not deleter.owns(self._tab_address(tab_id)):
                        self._close_tab_on_chat(tab_id, shown)
            self._end_void_writes()
        if "generation" in cmd:
            self._broadcast_to_conn(
                {"type": "historyDeleted", "generation": cmd["generation"], "refused": refused},
                cmd.get("connId", ""),
            )

    def _cmd_get_files(self, cmd: dict[str, Any]) -> None:
        """Send file list for autocomplete, scoped to the tab's work_dir.

        The chat page stamps the active tab's ``workDir`` on every
        ``getFiles`` command so the ``@``-mention picker lists files
        relative to *that* tab's working directory rather than the
        daemon-wide default (which is shared across every tab and
        otherwise reflects whichever directory the daemon was launched
        from or last switched to via ``setWorkDir``).

        The resulting ``files`` events are routed only to the
        requesting connection (via ``connId``) so typing ``@`` in one
        browser tab never pops the file picker in another, and are
        stamped with the requesting ``tabId`` so within that page they
        pop only in the chat tab that typed ``@`` — the
        picker element is shared by every tab.
        """
        self._get_files(
            str_field(cmd, "prefix"),
            cmd.get("workDir", ""),
            cmd.get("connId", ""),
            cmd.get("tabId", ""),
        )

    def _cmd_record_file_usage(self, cmd: dict[str, Any]) -> None:
        """Record a file access for usage-based sorting.

        Usage counts are stored by mention text (``./path`` relative to
        the tab's work dir, ``~/path`` below the home directory) in a
        single shared SQLite table; the ``workDir`` (if any) on the
        command is currently informational — the ranking still applies
        across every tab.  Accepting the field keeps the message shape
        symmetric with ``getFiles`` so the frontend can forward both
        without conditional branching.  The table is the owner's: a
        guest's pick is not counted, and a guest's picker ranks without
        the counts (``autocomplete._file_usage``).
        """
        path = cmd.get("path", "")
        if isinstance(path, str) and path and user_context.current() is None:
            _record_file_usage(path)

    def _cmd_user_answer(self, cmd: dict[str, Any]) -> None:
        """Route a user answer to the correct tab's queue.

        Resolving the waiting state and delivering the answer (see
        :meth:`_deliver_user_answer`) form one critical section under
        ``_state_lock``.

        An answer that names the ``questionId`` of the ``askUser`` it
        answers is delivered only while that ask is the pending one.
        Every surface shows the same question, so one surface's answer
        can arrive after another's already answered it and the agent
        asked its next question; delivered, it would answer that next
        question and dismiss it everywhere.  Such a late answer (or one
        arriving while nothing is pending) is not delivered.  The id,
        minted per ask (``_publish_ask``), tells apart two asks of the
        same text, which the ``question`` text cannot: an answer naming
        only the ``question`` is held to the text, and one naming
        neither (an older client) is delivered as before.

        An answer is an instruction to the agent, which takes one from
        the user its task runs for alone (:meth:`_unheard`).  Anybody
        else is refused, whatever the task is shared with them for, and
        the question stays open.

        An answer its sender named (``answerId``) is delivered or
        refused by that name (:func:`refusal_event`), never dropped
        without a word: its sender's page emptied its text box for it
        and puts the text back on the refusal.  One that no question
        takes (no task asks in the tab any more, or the question it
        names is open no longer) is refused as ``closed``
        (:meth:`_refuse_closed_answer`), whoever sent it: that
        question is nobody's to answer.  So this is checked before
        the sender's right to answer; it tells the sender nothing new,
        whose tab was sent that question when it was asked and when
        it was closed.
        """
        ans_tab = cmd.get("tabId", "")
        question = cmd.get("question")
        question_id = cmd.get("questionId")
        sender = self._sender(cmd)
        self._warm(sender, cmd)
        with self._state_lock:
            owner = self._resolve_user_answer_state(ans_tab)
            q = owner.user_answer_queue if owner is not None else None
            if owner is None or q is None:
                self._refuse_closed_answer(cmd)
                return
            answer = cmd.get("answer", "")
            if not isinstance(answer, str):
                answer = "" if answer is None else str(answer)
            user = cmd.get("user")
            answer = sent_by(
                answer, user if isinstance(user, str) else "", str_field(cmd, "userEpoch"),
            )
            if isinstance(question_id, str) and question_id:
                late = question_id != owner.pending_ask_id
            else:
                late = isinstance(question, str) and question != owner.pending_ask_question
            if late:
                # Nobody's to answer any more, the heard user's or not.
                self._refuse_closed_answer(cmd)
                return
            refusal = self._drive_refusal(sender, ans_tab, owner)
            if refusal:
                # The question of a task its reader may not answer stays open.
                self._refuse_cmd(cmd, refusal)
                return
            if self._unheard(owner, answer):
                # An answer is the result of the agent's tool call, an
                # instruction: the agent takes one from the user its
                # task runs for alone.  The question stays open.
                self._refuse_cmd(cmd, access.OWNER_OF_ITEM_ONLY)
                return
            self._deliver_user_answer(owner, q, answer, ans_tab)

    def _refuse_closed_answer(self, cmd: dict[str, Any]) -> None:
        """Tell the sender of the ``userAnswer`` *cmd* that no question takes it.

        The refusal of an answer (:func:`refusal_event`) with
        ``closed: True``: the question is nobody's to answer any more,
        where any other refusal of an answer leaves it open for the
        user the task runs for.  It goes to the connection the answer
        came over, when its sender named the answer (``answerId``): a
        page that keeps the text under that name.  A sender that named
        none (a client of before, a program) or that came over no
        connection (the daemon's own command) waits for no word of it
        and gets none, as before.

        Args:
            cmd: The ``userAnswer`` command.
        """
        conn_id = str_field(cmd, "connId")
        if conn_id and str_field(cmd, "answerId"):
            self._broadcast_to_conn(
                {**refusal_event(cmd, QUESTION_CLOSED), "closed": True}, conn_id,
            )

    def _deliver_user_answer(
        self,
        owner: AgentState,
        q: queue.Queue[str],
        answer: str,
        ans_tab: str,
    ) -> None:
        """Hand *answer* to the ``ask_user_question`` blocked on *q* and close it.

        The question is no longer pending the moment its answer is
        consumed: clearing ``pending_ask_question`` under the lock
        guarantees a concurrent session replay (``_emit_pending_ask``)
        can never re-show an already-answered modal.  The drain-then-put
        sequence under the same lock means two concurrent deliveries
        cannot both observe the ``maxsize=1`` queue as empty, both
        ``put`` and wedge the second handler thread forever; with the
        queue guaranteed empty by the drain, ``put_nowait`` never blocks.

        The ``askUserDone`` broadcast belongs to the SAME critical
        section: the ``put`` wakes the agent thread, which may return
        from the tool and publish its NEXT question at once —
        ``_ask_user_question`` takes this lock to do so — and a close
        sent after the lock is released could reach the clients after
        that second ``askUser`` and dismiss it (clients clear whatever
        question is showing; a close carries no question identity).
        Broadcasting before the lock is released orders every
        ``askUserDone`` ahead of the next ``askUser``.  ``STATE_LOCK`` →
        printer-lock is the established nesting order (the
        ``askUser`` broadcast itself is made under this lock).

        MUST be called while holding :data:`agent_state.STATE_LOCK`.

        Args:
            owner: The state whose agent thread is waiting on *q*.
            q: The owner's live ``user_answer_queue``.
            answer: The user's answer text, which remembers who sent it
                (:func:`~kiss.server.json_printer.sent_by`): the event
                of the answered ``ask_user_question`` call names that
                user, see ``TaskRunner._ask_user_question``.
            ans_tab: Frontend tab id the answer was typed into; the
                question closes there and on every tab subscribed to
                the answered task (not on every historic subscriber
                set containing *ans_tab*, which could dismiss an
                unrelated tab's current question).
        """
        owner.clear_pending_ask()
        agent_state.drain_queue(q)
        with contextlib.suppress(queue.Full):  # drained immediately above
            q.put_nowait(answer)
        self.printer.broadcast_transient({"type": "askUserDone"}, owner.task_id, ans_tab)

    def _route_prompt_to_owner(
        self,
        owner: AgentState,
        prompt: str,
        tab_id: str,
        attachments: list[Attachment] | None = None,
        continued_task_id: str = "",
    ) -> bool | None:
        """Queue a mid-run user *prompt* on the right list of *owner*.

        A plain message is appended to ``pending_user_messages`` — the
        live agent's pre-step hook drains it into the model conversation
        as a steering instruction.  A message wrapped in
        ``<task>...</task>`` tags is instead split into its task blocks
        and appended to ``queued_followup_tasks``: the task runner's
        per-subtask loop drains that list once the CURRENT task finishes
        and runs each block one-by-one as further sequential subtasks, so
        a task list typed mid-run never steers the running task.

        Exception — a pending ``ask_user_question``: while the agent
        thread is blocked inside that tool (``owner.ask_pending()``,
        whatever the question's text, and the state holds a live
        ``user_answer_queue``) it never reaches the pre-step hook, so a
        steering message would sit undrained and the agent would hang
        until the task is stopped
        (history.db task ``e8a8407967d645c28c87750eda7a6cc0``: the user
        typed the reply into the chat box instead of the answer box).  A
        plain message typed then IS the answer and is delivered through
        :meth:`_deliver_user_answer`, exactly like a ``userAnswer``
        command.  A ``<task>`` message keeps its follow-up semantics even
        then — it is an explicit "run this afterwards", not a reply.  Nor
        is the plain message of a sender the agent does not hear
        (:meth:`_unheard`) an answer: it waits as any message of theirs.

        Only server-owned states take the queued-tasks path: the drain
        lives in ``TaskRunner._run_task_inner``, which executes only
        UI-launched runs.  A sub-agent or standalone state has no such
        loop, so a ``<task>`` message sent to one would sit undrained
        forever — it falls back to live steering injection instead.  The
        same fallback applies once the run's ``followup_queue_closed``
        flag is up (the loop passed its final drain, a subtask failed, or
        the run is finalizing): a task queued then would never be
        drained.  The flag is raised under the same
        :data:`agent_state.STATE_LOCK` this helper runs under, so a
        message either lands in the queue before the final drain (and
        runs) or takes the steering path — never the
        accepted-then-dropped middle ground.  A steering message queued
        after the flag is not lost either: ``TaskRunner._run_task``'s
        cleanup re-submits the leftover ``pending_user_messages`` as the
        tab's next run (see :func:`_reruns_after_teardown`), and where
        no run will follow the message is refused instead of queued
        (:meth:`_refuse_prompt`).

        MUST be called while holding :data:`agent_state.STATE_LOCK`.

        Files attached to the message (*attachments*) follow the text:
        a steering message's go to ``pending_user_attachments`` (one
        entry per message, so a message re-run after the agent's last
        step carries only its own files), a ``<task>`` follow-up's to
        ``queued_followup_files`` (one entry per block, so each queued
        task runs with the message's files), and an answer to a
        pending question carries none (the composer never attaches
        files to an answer).

        The task the sender had loaded (*continued_task_id*) follows a
        ``<task>`` message, which is a task of its own: its first block
        continues that task (each block after it the one before),
        wherever the message waits.  A follow-up remembers it for the
        subtask loop, a message left to be the tab's next run for that
        run's command (:class:`IdentifiedPrompt`).  A plain message is
        for the running task and names none: left unread, it is re-run
        as a task that continues the run it waited for.

        Args:
            owner: The running-task state that accepted the prompt.
            prompt: The user's message (non-empty).
            tab_id: Frontend tab id the message was typed into.
            attachments: The message's decoded attachments, if any.
            continued_task_id: The task the page says the sender had
                loaded (``continueTaskId``); ``""`` for none.

        Returns:
            ``True`` when the text was queued as a prompt (steering
            message or follow-up tasks) and so belongs in the composer's
            autocomplete history; ``False`` when it was consumed as the
            answer to a pending ``ask_user_question`` — an answer is not
            prompt history (the frontend's ``userAnswer`` path never
            records one either, and it may be a secret); ``None`` when
            it was refused.
        """
        if (
            owner.server_owned
            and not owner.followup_queue_closed
            and contains_task_tags(prompt)
        ):
            # Each block is a task of its sender's, who may not be the
            # user the run is for, under the budget the message was sent with.
            blocks = [sent_as(block, prompt) for block in parse_task_tags(prompt)]
            if continued_task_id:
                blocks[0] = IdentifiedPrompt(
                    blocks[0], (), continued_task_id, user_of(prompt), epoch_of(prompt),
                    budget_of(prompt), origin_of(prompt),
                )
            owner.queued_followup_tasks.extend(blocks)
            owner.queued_followup_files.extend(list(attachments or []) for _ in blocks)
            return True
        if (
            owner.ask_pending()
            and owner.user_answer_queue is not None
            and not self._unheard(owner, prompt)
        ):
            self._deliver_user_answer(
                owner, owner.user_answer_queue, sent_as(str(prompt), prompt), tab_id,
            )
            return False
        if owner.followup_queue_closed and not _reruns_after_teardown(owner):
            self._refuse_prompt(tab_id, prompt)
            return None
        if continued_task_id and contains_task_tags(prompt):
            prompt = IdentifiedPrompt(
                prompt, tuple(prompt_ids_of(prompt)), continued_task_id, user_of(prompt),
                epoch_of(prompt), budget_of(prompt), origin_of(prompt),
            )
        owner.pending_user_messages.append(prompt)
        owner.pending_user_attachments.append(list(attachments or []))
        return True

    def _voice_chat_run_locked(self, cmd: dict[str, Any]) -> AgentState | None:
        """Under ``_state_lock``: the running task a spoken task (*cmd*) is a message to.

        A ``run`` stamped ``voiceChat`` is a task spoken after the wake
        word, and its ``chatId`` the voice chat
        (``RemoteAccessServer._handle_submit``).  While a task of that
        chat runs, the words are for it, as a line sent from its own
        tab is, also from a tab that does not show the run: the one the
        page opened for the chat after its tab was closed, or the one
        another surface opened for the same words.  Started as a task
        of its own there, it ran beside the first, whose tab the new
        one displaced.

        Args:
            cmd: The ``run`` command.

        Returns:
            The voice chat's running top-level task, or ``None``: *cmd*
            is no spoken task, or the voice chat is idle.
        """
        chat_id = cmd.get("chatId")
        if cmd.get("voiceChat") is not True or not chat_id:
            return None
        for state in agent_state.snapshot():
            if state.chat_id == chat_id and not state.is_subagent and state.running():
                return state
        return None

    def _shown_own_state_locked(self, tab_id: str) -> AgentState | None:
        """Under ``_state_lock``: the state launched from *tab_id*, while the tab shows its chat.

        ``None`` too once a replay bound the tab to another chat
        (``_commit_replay_publication``).  The run goes on unseen in
        the tab, its state the tab's to the run's end, and what is
        answered or typed in the tab is for the task the tab shows,
        which it is subscribed to (:meth:`_find_viewer_task_states`),
        as in a tab that launched nothing.  Sent to the launched run, a
        line typed under the other chat's transcript steered a task its
        sender could not see, and the answer to the question shown was
        dropped as late.

        The rule of ``_subscribe_launching_tab_locked``: a tab without
        a chat view (no replay bound it: a sub-agent's, a run's before
        its first replay) and a state without a chat id have nothing to
        compare, and the state is the tab's.

        Args:
            tab_id: The frontend tab id.
        """
        state = agent_state.find_by_tab(tab_id)
        if state is None or not state.chat_id:
            return state
        if self._tab_chat_views.get(tab_id, state.chat_id) != state.chat_id:
            return None
        return state

    def _viewer_awaiting_answer(self, tab_id: str) -> AgentState | None:
        """Return the task *tab_id* views whose agent is blocked in ``ask_user_question``.

        A daemon-dispatched sub-agent (``run_agent``) keeps its
        server-side ``api-…`` source tab on its state, while every
        client renders it in a client-local ``<parent>__sub_<task>``
        tab that is merely SUBSCRIBED to the task — so
        ``agent_state.find_by_tab`` never resolves that tab to the
        running task.  A ``run`` typed there while the sub-agent waits
        for an answer must reach that waiter (see
        :meth:`_route_prompt_to_owner`) rather than start an unrelated
        new task in the tab while the sub-agent hangs; the same holds
        for a stale history viewer of a running task.

        MUST be called while holding :data:`agent_state.STATE_LOCK`.

        Args:
            tab_id: The frontend tab id the message was typed into.

        Returns:
            The first viewed state with a pending question and a live
            answer queue, or ``None``.
        """
        for state in self._find_viewer_task_states(tab_id):
            if state.ask_pending() and state.user_answer_queue is not None:
                return state
        return None

    def _resolve_user_answer_state(
        self, ans_tab: str,
    ) -> AgentState | None:
        """Locate the agent state an ``ask_user_question`` is waiting on.

        Routing precedence:

        1. The state launched from the frontend tab ``ans_tab``
           itself, while the tab shows its chat
           (:meth:`_shown_own_state_locked`), when it holds a non-None
           ``user_answer_queue``.  This is the common path: a
           single-window user answers from the same tab that launched
           the task.

        2. Otherwise, the state of any task that ``ans_tab`` is
           subscribed to.  This covers the multi-viewer case where one
           tab (e.g. a second browser viewing a chat owned by another
           tab) renders the askUser question and submits the
           answer: the broadcast was fan-stamped with the viewer's tab
           id, but the live ``user_answer_queue`` lives on the state
           of the task itself.  Resolving through the task id makes a
           cross-task answer hijack structurally impossible.

        Args:
            ans_tab: Frontend tab id carried by the ``userAnswer``
                command.

        Returns:
            The resolved agent state, or ``None`` when no live
            ``ask_user_question`` waiter can be associated with the
            command.  Must be called with ``_state_lock`` held.
        """
        ans_state = self._shown_own_state_locked(ans_tab)
        if ans_state is not None and ans_state.user_answer_queue is not None:
            return ans_state
        for state in self._find_viewer_task_states(ans_tab):
            if state.user_answer_queue is not None:
                return state
        return None

    def _echo_injected_prompt(
        self, tab_id: str, prompt: str, owner_task: str, publication: int | None,
        remember: bool = True, files: list[dict[str, Any]] | None = None,
    ) -> None:
        """Broadcast a queued follow-up prompt back to the tab's viewers.

        With an allocated *owner_task*, the printer records the echo
        durably and routes it to that task's current subscribers. An
        originating tab that changed conversations during the history
        write must not receive the old task's prompt.

        When *owner_task* is empty (the task row is not allocated yet
        — the narrow window between ``run()`` entry and ``_add_task``)
        the echo is emitted WITHOUT the stamp so the user still sees
        their message immediately; the caller ALSO queued the prompt
        on the state's ``unattributed_prompt_echoes`` list, and the
        drain hook (``SorcarAgent._drain_pending_user_messages``)
        later records + persists a durable copy under the task that
        actually consumed the message (a ``recordOnly`` broadcast — it
        is never re-sent live, so no duplicate panel appears).

        This is also where the text is remembered for autocomplete
        (:func:`_record_steer_input`): every accepted mid-run message
        — ``appendUserMessage``, a ``run`` sent to a busy tab, or a
        ``/ask`` line — passes through here, and unlike a fresh submit
        it never gets a ``task_history`` row, so without this the
        composer's prefix completions and ArrowUp history would forget
        it on reload.  The caller passes ``remember=False`` when
        :meth:`_route_prompt_to_owner` consumed the text as the answer
        to a pending ``ask_user_question``: it is still echoed, but an
        answer is not prompt history.

        The echo shows the files the message was sent with (*files*):
        its pictures and the names of its other files
        (``JsonPrinter.sent_file_previews``), charged to *owner_task*
        where the echo is recorded.

        Args:
            tab_id: The frontend tab id the user typed into.
            prompt: The queued follow-up text.
            owner_task: The owning task id captured under
                ``_state_lock`` at queueing time (see
                :meth:`_admit_steer`), or ``""`` when the task row
                is not allocated yet.
            publication: The tab publication captured at admission, for
                fencing an echo no running task routes: one that has no
                task id yet, and one whose task ended meanwhile;
                ``None`` (which matches none) when the owner's own
                announcement echoes the message.
            remember: Whether to save *prompt* for autocomplete.
            files: The wire entries of the files the agent is given
                with the message (``wire_entries``), if any.
        """
        text = str(prompt)
        if remember:
            try:
                _record_steer_input(text, user_of(prompt))
            except Exception:
                logger.warning("steer input not recorded", exc_info=True)
        # ``steer`` tells the chat page this is a message the user
        # typed into a RUNNING task (not the task's own prompt), which
        # it shows in a panel like the task's.
        echo = name_prompts(
            {"type": "prompt", "text": text, "tabId": tab_id, "steer": True}, prompt,
        )
        echo.update(self.printer.sent_file_previews(files or [], owner_task, echo))
        if owner_task:
            echo["taskId"] = owner_task
            with self._state_lock:
                self._note_prompts_taken(tab_id, prompt)
                owner = agent_state.get(owner_task)
                _flag_waiting(echo, owner, prompt)
                if owner is not None and owner.running():
                    # Task routing records the echo and only delivers it
                    # to viewers still subscribed after any concurrent
                    # rebind.
                    echo.pop("tabId")
                elif self.tab_registry.generation(tab_id) != publication:
                    # The task ended and the tab was given another
                    # conversation during the history write: the echo is
                    # recorded under its task and sent to no one.
                    echo["recordOnly"] = True
                # A finished task has no stream: the asking tab gets
                # the echo, which the printer records under its task
                # (``TAB_STAMPED_TASK_EVENT_TYPES``).
                self.printer.broadcast(echo)
        else:
            # No durable write here: the queue's deferred echo will be
            # recorded when the row is allocated. Keep the view check
            # and this transient send atomic with replay's state commit.
            with self._state_lock:
                if self.tab_registry.generation(tab_id) == publication:
                    self._note_prompts_taken(tab_id, prompt)
                    _flag_waiting(echo, self._running_owner_locked(tab_id), prompt)
                    self.printer.broadcast(echo)

    def _dispatch_ask_side_channel(
        self,
        *,
        tab_id: str,
        owner_task_id: str,
        owner_agent: Any,
        chat_id: str,
        question: str,
        attachments: list[dict[str, Any]] | None = None,
    ) -> None:
        """Fire a background ``ask_sea`` dispatch for a live ``/ask`` query.

        Spawns a daemon thread that calls
        :func:`daemon_client.run` with the resolved ``ask_sea`` script
        as ``sea_path``: the daemon accepts the run over
        its own local endpoint and runs it as a sub-agent of
        *owner_task_id*.  The frontend then renders the answering
        session as a nested sub-agent tab under the running task's
        tab — same page, no interaction with the outer agent's
        (possibly blocked) tool call.

        The nested tab is closed by the frontend the moment the
        answering session ends (``subagentDone``), and the child is
        dispatched as a *side channel* so replays of the parent (or of
        the child itself) re-issue that close instead of re-opening a
        finished tab — see :meth:`_announce_subagent_rows`.  The
        answer itself is therefore delivered separately: when
        :func:`daemon_client.run` returns (or
        raises), the worker broadcasts a persisted ``ask_answer``
        event into the OWNER task's transcript via
        :meth:`_broadcast_ask_answer`, and the running task's tab
        renders it as a distinct "Answer" panel that survives replays.
        The answering session's spend (including a timed-out, stopped
        session's) is charged to the owner task with
        :func:`~kiss.server.task_update.charge_side_channel_usage`.
        When the worker thread itself cannot be started (thread
        exhaustion) the same failed ``ask_answer`` panel is broadcast
        synchronously instead.

        The answering session is dispatched with the owner as its
        ``parent_task_id``: the daemon applies the ask SEA's
        ``prompt(task)`` (which names that id as the task the question
        is about) and ``system_prompt``.  The dispatch is done in what
        :meth:`_asking` returns, which is asked for here, on the
        thread that delivers the question.

        Args:
            tab_id: The frontend tab whose ``/ask`` produced this
                dispatch.  Threaded as ``parent_tab_id`` so the
                nested sub-agent tab renders inside it.
            owner_task_id: The persisted task id of the task the user
                is asking about (never ``""``: before its row exists
                the ``/ask`` line is queued as a steering message,
                :meth:`_admit_steer`).
            owner_agent: The running task's live agent, which the
                answering session's spend is charged to while the task
                still runs.
            chat_id: The chat the running task belongs to; passed so
                the answering sub-agent joins the same chat's
                history.
            question: The user's question, already stripped of the
                ``/ask`` prefix and surrounding whitespace.
            attachments: The files sent with the question, in the
                ``submit`` wire shape; the answering run gets them.
        """
        from kiss.agents.seas.ask import ask_sea
        from kiss.agents.sorcar import daemon_client
        from kiss.agents.sorcar.agent_dispatch import _daemon_endpoint_file
        from kiss.server.task_update import charge_side_channel_usage

        # Always the bundled script: ``seas/`` has the lowest registry
        # precedence, so a ``SEAS.md`` folder may shadow the ``/ask``
        # chat command, but the side channel is this answerer's.
        sea_path = Path(ask_sea.__file__)
        endpoint_file = _daemon_endpoint_file()
        wire_attachments = [a for a in attachments or [] if isinstance(a, dict)]
        epoch_getter = getattr(owner_agent, "_usage_epoch", None)
        epoch = epoch_getter() if callable(epoch_getter) else None
        asking = self._asking(tab_id, owner_task_id)

        def _run() -> None:
            spent: daemon_client.TaskResult | None = None
            try:
                with asking:
                    result = daemon_client.run(
                        question,
                        sea_path=str(sea_path),
                        parent_task_id=owner_task_id,
                        parent_tab_id=tab_id,
                        side_channel=True,
                        chat_id=chat_id,
                        endpoint_file=endpoint_file,
                        timeout=_ASK_TIMEOUT_SECONDS,
                        stop_on_timeout=True,
                        attachments=wire_attachments,
                    )
                spent = result
                text, success = result.text, result.success
            except Exception as exc:
                # Both timeout subclasses (confirmed and unconfirmed
                # stop) carry ``result``; every other abort past the
                # connect carries ``task_result`` (see
                # ``daemon_client.run``).
                spent = getattr(exc, "result", None)
                if spent is None:
                    spent = getattr(exc, "task_result", None)
                # A crashed side-channel MUST NOT bring down the
                # daemon: the interactive tab keeps running.  The
                # exception goes to the daemon log for triage, and
                # the user gets a failed answer panel instead of
                # waiting on a reply that will never come.
                logger.exception(
                    "/ask side-channel dispatch failed for tab %s", tab_id,
                )
                text, success = f"The /ask agent failed: {exc}", False
            if spent is not None:
                charge_side_channel_usage(
                    self.printer,
                    owner_agent,
                    owner_task_id,
                    spent.cost,
                    spent.tokens,
                    spent.steps,
                    epoch=epoch,
                )
            self._broadcast_ask_answer(
                tab_id=tab_id,
                owner_task_id=owner_task_id,
                chat_id=chat_id,
                question=question,
                text=text,
                success=success,
            )

        try:
            threading.Thread(
                target=_run, daemon=True, name="kiss-ask-sidechannel",
            ).start()
        except RuntimeError as exc:
            # Thread exhaustion (``can't start new thread``).  The
            # ``/ask`` line is already echoed into the transcript, so
            # the user gets a failed answer panel right under it
            # instead of the error escaping to the command reader and
            # the question hanging there unanswered forever.
            logger.exception(
                "/ask side-channel thread could not start for tab %s", tab_id,
            )
            self._broadcast_ask_answer(
                tab_id=tab_id,
                owner_task_id=owner_task_id,
                chat_id=chat_id,
                question=question,
                text=f"The /ask agent could not be started: {exc}",
                success=False,
            )

    def _broadcast_ask_answer(
        self,
        *,
        tab_id: str,
        owner_task_id: str,
        chat_id: str,
        question: str,
        text: str,
        success: bool,
    ) -> None:
        """Deliver a finished ``/ask`` answer into the running task's transcript.

        Broadcasts an ``ask_answer`` event stamped with the OWNER
        task's id when it is known: a task event like the ``/ask``
        prompt echo (see :meth:`_echo_injected_prompt`), which
        :meth:`WebPrinter.broadcast` appends to the owner task's
        in-memory recording (so a viewer attaching to the
        still-running task replays it), persists into the task's
        ``events`` rows under that stamp (``_persistence_task_id``
        files an ``ask_answer`` under its own id, so an answer that
        lands after the owner finished and its agent was cleared still
        survives a history reopen) and fans out to the tabs showing
        the owner NOW — the asking tab may have been closed and the
        task reopened in another since the question was typed.  The
        tabs showing an owner that has finished are not the stream's
        subscribers alone (:meth:`_finished_task_tabs_locked`): each
        gets its own copy and the event is recorded once, unsent.

        Args:
            tab_id: The frontend tab the ``/ask`` was typed into.
            owner_task_id: The owner task's persisted id: a ``/ask``
                is answered only under a task with a row
                (:meth:`_admit_steer`).
            chat_id: The owner's chat.
            question: The user's question, ``/ask`` prefix stripped.
            text: The answering agent's final summary (HTML from
                ``finish(summary_in_html=...)``), or the failure text
                when the dispatch itself failed.
            success: Whether the answering agent reported success.
        """
        event: dict[str, Any] = {
            "type": "ask_answer",
            "question": question,
            "text": text,
            "success": success,
            "taskId": owner_task_id,
        }
        # One lock section: a replay binds a tab to the task, and a run
        # ends, under this lock.
        with self._state_lock:
            owner = agent_state.get(owner_task_id)
            if owner is None or not owner.running():
                shown = self._finished_task_tabs_locked(owner_task_id, chat_id)
                # The asking tab too while it shows the chat: one that
                # asked about a task it loaded from history is pinned on
                # another (an idle ``/ask``, :meth:`_deliver_idle_ask`).
                if self._shown_view_locked(tab_id)[0] == chat_id:
                    shown.append(tab_id)
                for tab in dict.fromkeys(shown):
                    self.printer.broadcast({**event, "tabId": tab})
                event["recordOnly"] = True
            self.printer.broadcast(event)

    def _finished_task_tabs_locked(self, task_id: str, chat_id: str) -> list[str]:
        """Under ``_state_lock``: the tabs showing the finished task *task_id* of *chat_id*.

        The stream's subscribers (the tabs that watched the task run,
        kept for a few minutes after its end) and the registry tabs
        bound to the chat that are pinned on the task or on none: a
        history reopen subscribes its tab to nothing, a finished task
        having no stream.  A tab of the chat that displays another
        task drops an event stamped with this one (the page's
        ``isStaleAskAnswer``).
        """
        shown = [
            tab for tab, chat, pin in self.tab_registry.bound_tabs()
            if chat == chat_id and pin in ("", task_id)
        ]
        return list(dict.fromkeys([*self.printer.viewer_tab_ids(task_id), *shown]))

    def _cmd_append_user_message(self, cmd: dict[str, Any]) -> None:
        """Queue a user message to be injected into the running agent's context.

        When the user types into the task-input textbox while a task is
        still running, the frontend forwards the prompt here instead of
        silently dropping it.  We append the text to the tab's
        :attr:`AgentState.pending_user_messages` list under
        :data:`agent_state.STATE_LOCK` so the live agent's
        pre-step hook can drain and inject the messages into the model
        conversation before the next model call.

        Exception (see :meth:`_route_prompt_to_owner`): a message
        wrapped in ``<task>...</task>`` tags is NOT injected into the
        running task.  Its task blocks are queued on
        :attr:`AgentState.queued_followup_tasks` instead, and the task
        runner executes them one-by-one as further sequential subtasks
        once the current task finishes.  And while the running agent
        is blocked inside ``ask_user_question``, a plain message is
        delivered as that question's answer (the agent cannot drain
        steering input until the tool returns) and every viewer tab
        receives ``askUserDone``, exactly as for a ``userAnswer``.

        When the tab itself shows no live task of its own
        (:meth:`_shown_own_state_locked`; the common case for a
        VIEWER tab opened from the history sidebar while a task runs
        in ANOTHER tab — the viewer is subscribed to the running
        task's event stream but the live agent belongs to that task's
        own state) the prompt is routed to the running task's state
        via the printer's per-task subscriber map.  This
        is what makes a history-resumed viewer tab accept follow-up
        input while the underlying task is still running: without it,
        the typed text would be silently dropped (because the viewer
        tab's own state has ``is_task_active=False``) and the user
        would watch their message disappear from the input box with
        no effect on the running agent.

        The append is refused when neither the tab nor any peer tab
        the viewer is subscribed to has a live task — attempting to
        queue a follow-up against a truly idle tab would be a no-op
        (no pre-step hook to drain it).  A ``/ask <question>`` typed
        into such a tab is still answered, about the task a new task
        in the tab would continue (:meth:`_deliver_idle_ask`).  It is
        refused too when the live task is not its sender's to send the
        message to (:meth:`_drive_refusal`): somebody else's task that
        they may only read, or their own in a chat they may write into
        no longer, where only the answer to the task's open question
        is still taken.  And nothing is taken from a sender who is a
        user no more (:meth:`_removed_user_refusal`), asked in the lock
        hold that admits the message.  Each refusal is an ``error``
        with ``code: "prompt_refused"`` addressed to the tab (the page
        cleared its composer on submit and restores the text from
        it), without :meth:`_refuse_run`'s ``status running:false``:
        the live task goes on, and where there is none the run's own
        end already lowered the tab, and a successor run may have
        raised it again.  We also echo the queued prompt
        back to every viewer of the tab as a ``prompt`` event so the
        user sees their queued message in the chat surface.

        The message of somebody who may write to the task's chat with
        ask is queued nowhere: it waits for an owner of the chat
        (:meth:`_ask_to_write`).
        """
        tab_id = cmd.get("tabId", "")
        prompt = _prompt_of(cmd)
        if not isinstance(prompt, str) or not prompt.strip():
            return
        # Lazily decoded (see ``PendingAttachment``): the owner is
        # chosen and the message queued in ONE locked step, so a task
        # finishing meanwhile cannot strand the follow-up.
        attachments = pending_attachments(cmd.get("attachments", []))
        chat_id = pin = question = asked_chat = ""
        publication = 0
        admitted: _Steer | None = None
        sender = self._sender(cmd)
        self._warm(sender, cmd, chats=True)
        with self._state_lock:
            owner = self._running_owner_locked(tab_id)
            refusal = self._removed_user_refusal(cmd) or (
                self._drive_refusal(sender, tab_id, owner, prompt) if owner is not None else ""
            )
            if owner is not None and refusal == access.ASK_FIRST and owner.chat_id:
                # Written with ask: recorded outside the lock.
                asked_chat = owner.chat_id
            elif refusal:
                self._broadcast_prompt_refused(tab_id, refusal, prompt)
                return
            elif owner is not None:
                admitted = self._admit_steer(
                    owner, prompt, tab_id, attachments, _continued_task_named(cmd),
                )
            else:
                question = _ask_question_of(prompt)
                if not question:
                    self._refuse_prompt(tab_id, prompt)
                    return
                # The chat and loaded task a new run in the tab would
                # take (``_cmd_run``, ``_take_opened_task_pin_locked``).
                chat_id = self._shown_view_locked(tab_id)[0]
                pin = self._tab_view_locked(tab_id)[1]
                publication = self.tab_registry.generation(tab_id)
        if asked_chat:
            self._ask_to_write(sender.viewer, cmd, asked_chat)
        elif question:
            self._deliver_idle_ask(
                cmd, prompt, tab_id, question, chat_id, _continued_task_named(cmd) or pin,
                publication, sender,
            )
        elif admitted is not None:
            self._deliver_steer(admitted, cmd, prompt, tab_id)

    def _running_owner_locked(self, tab_id: str) -> AgentState | None:
        """Return the running task a message typed into *tab_id* is for, else ``None``.

        The tab's own live task, else the running task the tab views
        (see :meth:`_cmd_append_user_message`).  ``running()`` (not a
        raw ``is_alive()``) so a follow-up typed while ``_cmd_run`` has
        installed but not yet started the worker thread is queued
        instead of silently dropped.

        MUST be called while holding :data:`agent_state.STATE_LOCK`.
        """
        owner = self._shown_own_state_locked(tab_id)
        if owner is not None and owner.running():
            return owner
        for candidate in self._find_viewer_task_states(tab_id):
            if candidate.running():
                return candidate
        return None

    def _cmd_delete_steer_message(self, cmd: dict[str, Any]) -> None:
        """Take a message the running agent has not read yet out of its queue.

        The Delete button of a waiting message (an echo flagged
        ``queued``, see :meth:`_echo_injected_prompt`) names the
        message by the ids it was sent under (``promptIds``).  Every
        queued message sent under one of them leaves
        ``pending_user_messages`` with its files, and a
        ``steer_settled`` event flagged ``deleted`` tells every viewer
        of the task, and a later replay, to drop the message's panel.
        A message the agent has read meanwhile, or whose task is over,
        is not in the queue and nothing happens: the drain's own
        ``steer_settled`` or the task's end has settled its panel.

        A task without a row yet has recorded no echo (see
        :meth:`_admit_steer`): the durable copy it owes is
        dropped with the message, and only the asking tab is told.
        """
        tab_id = cmd.get("tabId", "")
        named = prompt_ids_of(_prompt_of({**cmd, "prompt": ""}))
        sender = self._sender(cmd)
        self._warm(sender, cmd)
        with self._state_lock:
            owner = self._running_owner_locked(tab_id)
            indexes = _waiting_steers(owner, named) if owner is not None else []
            if owner is None or not indexes:
                return
            refusal = self._drive_refusal(sender, tab_id, owner)
            if refusal:
                self._refuse_cmd(cmd, refusal)
                return
            deleted = [
                i for index in indexes for i in prompt_ids_of(owner.pending_user_messages[index])
            ]
            for index in reversed(indexes):
                del owner.pending_user_messages[index]
                del owner.pending_user_attachments[index]
            owner.unattributed_prompt_echoes[:] = [
                echo for echo in owner.unattributed_prompt_echoes
                if not set(deleted).intersection(prompt_ids_of(echo))
            ]
            event: dict[str, Any] = {
                "type": "steer_settled", "steer": True, "promptIds": deleted, "deleted": True,
            }
            if _own_row_of(owner):
                event["taskId"] = owner.task_id
            else:
                event["tabId"] = tab_id
            self.printer.broadcast(event)

    def _refuse_steer_edit(self, cmd: dict[str, Any], text: str) -> None:
        """Tell the sender of the ``editSteerMessage`` *cmd* that the message keeps its text.

        With an ``error`` on its own connection that names the message
        and the edit (``code: "steer_edit_refused"``, ``promptIds``,
        ``editId``): the page puts the reason *text* under the message,
        in place of the editor that sent this edit.
        """
        refusal = {
            **refusal_event(cmd, text), "code": "steer_edit_refused",
            "editId": str_field(cmd, "editId"),
        }
        self._broadcast_to_conn(
            name_prompts(refusal, _prompt_of({**cmd, "prompt": ""})), str_field(cmd, "connId"),
        )

    def _cmd_edit_steer_message(self, cmd: dict[str, Any]) -> None:
        """Give a message the running agent has not read yet a new text.

        The Edit button of a waiting message names the message as the
        Delete button does (``promptIds``) and sends its new words
        (``text``).  While the message is still in the queue, it is
        replaced there by one that reads *text* and keeps what the
        first was sent with: its ids, its sender, the task it continues
        and its files.  A ``steer_edited`` event gives every viewer of
        the task, and a later replay, the new text of the message's
        panel.  The words change, not what the message is: it stays a
        message of the queue, which the agent reads at its next step,
        whatever a message that reads so would be when sent anew (a
        ``/ask`` line, a ``<task>``).

        The answer, the event or a refusal, names the edit as the page
        that sent it does (``editId``): several pages may be editing
        the same message, and each editor closes on its own answer.

        Refused (:meth:`_refuse_steer_edit`): an edit to no text, one
        of a message the agent has read meanwhile or whose task is
        over (nothing waits to be edited), and one of somebody else's
        message.  The agent takes instructions from the user its task
        runs for alone (:meth:`_unheard`): nobody else puts words into
        a message of theirs.

        A task without a row yet has recorded no echo (see
        :meth:`_admit_steer`): the durable copy it owes is
        given the new text with the message, and only the asking tab
        is told.
        """
        tab_id = cmd.get("tabId", "")
        named = _prompt_of({**cmd, "prompt": ""})
        text = cmd.get("text")
        if not isinstance(text, str) or not text.strip():
            self._refuse_steer_edit(cmd, STEER_EDIT_EMPTY)
            return
        sender = self._sender(cmd)
        self._warm(sender, cmd)
        with self._state_lock:
            owner = self._running_owner_locked(tab_id)
            indexes = _waiting_steers(owner, prompt_ids_of(named)) if owner is not None else []
            if owner is None or not indexes:
                self._refuse_steer_edit(cmd, STEER_EDIT_GONE)
                return
            messages = owner.pending_user_messages
            machine_owner = access.viewer_of({})
            editor = heard_user(user_of(named), machine_owner)
            refusal = self._drive_refusal(sender, tab_id, owner)
            if not refusal and any(
                heard_user(user_of(messages[index]), machine_owner) != editor for index in indexes
            ):
                refusal = STEER_EDIT_SENDER_ONLY
            if refusal:
                self._refuse_steer_edit(cmd, refusal)
                return
            edited = [i for index in indexes for i in prompt_ids_of(messages[index])]
            for index in indexes:
                messages[index] = _reworded(messages[index], text)
            owner.unattributed_prompt_echoes[:] = [
                OwedEcho(_reworded(echo, text), owed_files(echo))
                if set(edited).intersection(prompt_ids_of(echo)) else echo
                for echo in owner.unattributed_prompt_echoes
            ]
            event: dict[str, Any] = {
                "type": "steer_edited", "steer": True, "promptIds": edited, "text": text,
                "editId": str_field(cmd, "editId"),
            }
            if _own_row_of(owner):
                event["taskId"] = owner.task_id
            else:
                event["tabId"] = tab_id
            self.printer.broadcast(event)

    def _cmd_force_steer_message(self, cmd: dict[str, Any]) -> None:
        """Have the running agent read a message it has not read yet, now.

        The Force button of a waiting message names the message as the
        Delete button does (``promptIds``).  While it is still in the
        queue, the agent is made to end the step it is in: the tool
        call in progress is interrupted like one stopped from its panel
        (the model reads ``"User interrupted the tool call."``), then
        the agent's thread is asked to end its step
        (:func:`kiss.core.step_interrupt.request`), which drops a model
        call in flight and leaves the calls not made yet of the model's
        reply unrun.  The agent's next step begins by reading its queue,
        every waiting message of it, and the drain's ``steer_settled``
        takes the buttons off.  The tool call comes first: an agent a
        tool runs inline ends its own step on the request and must then
        find its call interrupted.  It is interrupted once more after
        the request, for a call that began between the two: the agent
        looks for the request as each call registers itself
        (``KISSAgent._execute_tool``), so a call that missed the request
        is registered by then and found here.

        A message the agent has read meanwhile, or whose task is over,
        is not in the queue and nothing happens.  Decided under the
        lock the drain takes the queue under, where it also withdraws
        the request: none outlives the message it was made for.  A
        message the agent is not given when its step ends
        (:meth:`_unheard`) ends no step: forcing it is refused.
        """
        tab_id = cmd.get("tabId", "")
        named = prompt_ids_of(_prompt_of({**cmd, "prompt": ""}))
        sender = self._sender(cmd)
        self._warm(sender, cmd)
        with self._state_lock:
            owner = self._running_owner_locked(tab_id)
            waiting = _waiting_steers(owner, named) if owner is not None else []
            if owner is None or not waiting:
                return
            refusal = self._drive_refusal(sender, tab_id, owner)
            if not refusal and all(
                self._unheard(owner, owner.pending_user_messages[index]) for index in waiting
            ):
                # The agent is not given the message when its step
                # ends: the step is not ended for it.
                refusal = access.OWNER_OF_ITEM_ONLY
            if refusal:
                self._refuse_cmd(cmd, refusal)
                return
            thread = owner.task_thread
            if thread is not None and thread.ident is not None and thread.is_alive():
                self._interrupt_tool_of_locked(owner, tab_id)
                step_interrupt.request(thread.ident)
                self._interrupt_tool_of_locked(owner, tab_id)

    def _deliver_idle_ask(
        self,
        cmd: dict[str, Any],
        prompt: str,
        tab_id: str,
        question: str,
        chat_id: str,
        loaded_task_id: str,
        publication: int,
        sender: _Sender,
    ) -> None:
        """Answer ``/ask <question>`` typed into a tab whose chat runs no task.

        The question is about the task a new task typed into the tab
        would continue (:func:`_next_task_parent_among`): the task the
        user loaded in the tab, else the chat's last task, among those
        its sender may read (someone a single task of a chat was
        shared with asks about that one).  It is echoed
        and answered under that task exactly as a ``/ask`` steered
        into a running task is (:meth:`_deliver_steer`); with no such
        task (a chat that has none yet) the message is refused and put
        back into the composer.

        Args:
            cmd: The command that carried the message.
            prompt: The user's message, as typed.
            tab_id: Frontend tab id the message was typed into.
            question: The ``/ask`` question, prefix stripped.
            chat_id: The chat the tab shows.
            loaded_task_id: The task the user loaded in the tab, if any.
            publication: The tab publication at admission.
            sender: Who typed the message: the question and its answer
                are written into the task, which takes ``full`` on it;
                the message of somebody who may write there with ask
                waits for an owner of the chat (:meth:`_ask_to_write`).
        """
        parent = _next_task_parent_among(
            chat_id, loaded_task_id, access.visible_tasks_sql(sender.viewer),
        )
        if not parent:
            self._broadcast_prompt_refused(
                tab_id, "There is no task in this chat to ask about yet.", prompt,
            )
            return
        refusal = access.refusal(sender.mode("task", parent), access.FULL)
        if refusal == access.ASK_FIRST and chat_id:
            self._ask_to_write(sender.viewer, cmd, chat_id)
            return
        if refusal:
            self._broadcast_prompt_refused(tab_id, refusal, prompt)
            return
        steer = _Steer(parent, chat_id, None, publication, ask_question=question)
        self._deliver_steer(steer, cmd, prompt, tab_id)

    def _refuse_prompt(self, tab_id: str, prompt: object) -> None:
        """Tell *tab_id* that no task took the message *prompt*, so the page restores the draft.

        Addressed only: a message that names no tab (an API client's)
        has no composer to put the text back into.
        """
        if tab_id:
            self._broadcast_prompt_refused(
                tab_id,
                "The task finished before your message reached it; it is back in the composer.",
                prompt,
            )

    def _admit_steer(
        self,
        owner: AgentState,
        prompt: str,
        tab_id: str,
        attachments: list[Attachment] | None,
        continued_task_id: str = "",
    ) -> _Steer | None:
        """Admit *prompt*, typed into a running task, on *owner*.

        MUST be called while holding :data:`agent_state.STATE_LOCK` —
        the same hold that chose *owner* as the tab's running task, so
        a task ending or a successor re-arming the tab meanwhile can
        neither strand nor misroute the message.  Only the decision and
        the queueing happen here; :meth:`_deliver_steer` echoes and
        dispatches once the lock is released, except that a message
        admitted before *owner* announced itself is echoed by that
        announcement (:meth:`_announce_run_locked`), or given back when
        the run never starts (:meth:`_hand_back_messages_locked`).

        ``/ask <question>`` is a live side-channel Q&A over the running
        task's persisted events: routed to a background ``ask_sea``
        dispatch instead of ``pending_user_messages`` so the answering
        session runs independently of the outer agent (which may be
        blocked inside a long tool call).  The SEA slash-command parser
        decides, so the side channel takes exactly the prompts the
        ``ask`` command would: it is word-boundary strict at character
        zero (``/askme`` and ``  /ask q``, leading spaces, flow through
        the normal steering queue like any other typed message), and a
        bare ``/ask`` has no question.  While the running task has no
        ``task_history`` row yet (the narrow window between ``run()``
        entry and ``_add_task``) the answering session would receive an
        empty task id and be unable to read any events, so the
        ``/ask …`` line is queued as a steering message instead — that
        path handles the pre-allocation window through
        ``unattributed_prompt_echoes``.

        Args:
            owner: The running-task state the message is for.
            prompt: The user's message (non-empty).
            tab_id: Frontend tab id the message was typed into.
            attachments: The message's lazily decoded attachments.
            continued_task_id: The task the page says the sender had
                loaded (``continueTaskId``), which a ``<task>`` message
                continues (:meth:`_route_prompt_to_owner`); ``""`` for
                none.

        Returns:
            What the delivery needs, or ``None`` when the agent loop is
            already over: nothing drains the queue any more and
            ``_run_task``'s cleanup re-submits the text as the tab's
            next run, which echoes it as its own prompt — a steering
            echo would show the message twice — or, where no run will
            follow, the message was refused.
        """
        question = _ask_question_of(prompt)
        # Read under the lock: task teardown clears ``owner.agent``
        # under this same lock, so a read after it could hand the side
        # channel ``None`` and drop its spend, or stamp the echo with
        # a successor task's row.
        owner_agent = owner.agent
        owner_task = _own_row_of(owner)
        # An owner not active yet whose installed thread is unstarted
        # has not announced itself (``_announce_run_locked``, under this
        # lock): its ``clear`` would wipe an echo sent before it, so the
        # announcement echoes the message.  A run cancelled before its
        # start stays that way to its end and echoes nothing: its queue
        # is discarded, or re-run as the tab's next run.
        thread = owner.task_thread
        unannounced = not owner.is_task_active and thread is not None and thread.ident is None
        publication = None if unannounced else self.tab_registry.generation(tab_id)
        if question and owner_task:
            return _Steer(
                owner_task, owner.chat_id, owner_agent, publication, ask_question=question,
            )
        remember = self._route_prompt_to_owner(
            owner, prompt, tab_id, attachments, continued_task_id,
        )
        # A prompt re-run as the tab's next run is echoed by that run.
        if remember is None or _reruns_after_teardown(owner):
            return None
        if not owner_task:
            # Owed to the row, which claims it on allocation; it shows
            # the files the agent is given with the message: none of an
            # answer's.
            owner.unattributed_prompt_echoes.append(
                OwedEcho(prompt, wire_entries(attachments) if remember else []),
            )
        return _Steer(owner_task, owner.chat_id, owner_agent, publication, remember=remember)

    def _deliver_steer(
        self, steer: _Steer, cmd: dict[str, Any], prompt: str, tab_id: str,
    ) -> None:
        """Echo an admitted message and, for ``/ask``, answer or dispatch it.

        Runs outside :data:`agent_state.STATE_LOCK`: the echo writes the
        autocomplete history and broadcasts, the dispatch starts a
        thread.  The echo carries the OWNER's task id (not a fresh one)
        so the message appears in the running task's history stream,
        right where a ``/ask`` answer will land.

        Args:
            steer: The admission made by :meth:`_admit_steer`.
            cmd: The command that carried the message (its raw
                ``attachments`` go to the answering session).
            prompt: The user's message, as typed.
            tab_id: Frontend tab id the message was typed into.
        """
        # An answer to a pending question is given to the agent without
        # its files (``_route_prompt_to_owner``), so it shows none.
        self._echo_injected_prompt(
            tab_id, prompt, steer.owner_task, steer.publication, steer.remember,
            wire_entries(cmd.get("attachments")) if steer.remember else [],
        )
        if steer.ask_question is None:
            return
        if steer.ask_question.lower() in RESERVED_SUBCOMMANDS:
            # ``/ask help`` is the SEA's ``description()`` and
            # ``/ask check`` its dry-run report, like every
            # ``/xxx help`` / ``/xxx check`` — answered here, no
            # dispatch.
            try:
                help_text, help_ok = help_text_if_command(prompt), True
            except SeaError as exc:
                help_text, help_ok = str(exc), False
            if help_text is not None:
                self._broadcast_ask_answer(
                    tab_id=tab_id,
                    owner_task_id=steer.owner_task,
                    chat_id=steer.chat_id,
                    question=steer.ask_question,
                    text=help_text,
                    success=help_ok,
                )
                return
        raw_attachments = cmd.get("attachments")
        self._dispatch_ask_side_channel(
            tab_id=tab_id,
            owner_task_id=steer.owner_task,
            owner_agent=steer.owner_agent,
            chat_id=steer.chat_id,
            question=steer.ask_question,
            attachments=raw_attachments if isinstance(raw_attachments, list) else None,
        )

    def _cmd_resume_session(self, cmd: dict[str, Any]) -> None:
        """Replay a previous chat session.

        When ``taskId`` is present, load that specific task instead of
        the latest task in the chat session.

        ``replayConnId`` is set only on the resumes a client's ``ready``
        fans out (``_handle_ready``): the transcript then goes to that
        connection alone.  ``scoped: true`` is the client's own way to
        ask for the same thing (a deferred tab it just activated, see
        ``replay_deferred``); the stamped ``connId`` is used then.  A
        user's history click carries neither and its transcript is
        broadcast, since every window mirroring the tab must show the
        newly bound chat.  ``deferred: true`` (also from
        ``_handle_ready``) sends no transcript at all: the connection
        gets the tab's state and a ``replay_deferred`` offer instead
        (:meth:`_defer_replay`).

        ``replayId`` is set by a daemon forwarding the resume for one
        of its clients (:mod:`kiss.server.remote_tabs`): every frame
        of the answer echoes it, and a ``replayDone`` to the asking
        connection ends the answer, so that daemon can tell the frames
        of this replay from the tab's other frames.  A replay that
        failed (a history that cannot be read, say) ends the same way,
        its ``replayDone`` carrying the ``error``: the asker is not
        left waiting for the marker, and can tell the failure from the
        end of the task.

        ``recovery: true`` is a ``daemon_client`` run reconnecting after
        a dropped connection: it gets its subscription and transcript
        back, but a tab the user closed meanwhile is not reopened, see
        ``_replay_session``.

        ``lazy: true`` is a page that loads transcripts in pieces: it
        gets the outline of a running task, or the results of a finished
        one, and asks for the rest as panels are opened
        (``getTaskEvents``), see ``_replay_session``.  With ``compact:
        true`` too, the page shows a running task in compact mode: its
        outline leaves out the panels the Trajectory line stands for.

        A tab is bound to a chat only for somebody who may read it,
        and shown a task only for somebody who may read that: anybody
        else gets the refusal as an ``error`` (a forwarding daemon as
        the ``error`` of its ``replayDone``).  Checked here and not
        where commands are admitted: the resumes of a ``ready`` come
        from the daemon itself.
        """
        raw_id = cmd.get("chatId")
        chat_id = str(raw_id) if raw_id else ""
        task_id = _opt_str(cmd.get("taskId"))
        if not chat_id and task_id is None:
            return
        conn_id = str(cmd.get("replayConnId") or "")
        if not conn_id and cmd.get("scoped"):
            conn_id = str(cmd.get("connId") or "")
        replay_id = str(cmd.get("replayId") or "")
        done: dict[str, Any] = {"type": "replayDone", "replayId": replay_id}
        refusal = self._resume_refusal(self._sender(cmd), chat_id, task_id)
        if refusal:
            asker = conn_id or str(cmd.get("connId") or "")
            self._broadcast_to_conn(
                {**done, "error": refusal} if replay_id else refusal_event(cmd, refusal), asker,
            )
            return
        if cmd.get("deferred") and conn_id:
            self._defer_replay(chat_id, cmd.get("tabId", ""), task_id, conn_id)
            return
        try:
            self._replay_session(
                chat_id,
                cmd.get("tabId", ""),
                task_id=task_id,
                conn_id=conn_id,
                replay_id=replay_id,
                recovery=cmd.get("recovery") is True,
                lazy=cmd.get("lazy") is True,
                marker=done,
                compact=cmd.get("compact") is True,
            )
        except BaseException as e:
            # Whatever ended the replay, the asker waits for the marker.
            done["error"] = str(e) or type(e).__name__
            raise
        finally:
            if replay_id:
                self._broadcast_to_conn(done, str(cmd.get("connId") or ""))

    def _resume_refusal(self, sender: _Sender, chat_id: str, task_id: str | None) -> str:
        """Return why *sender* may not open the chat *chat_id* at the task *task_id*.

        Args:
            sender: Who asks.
            chat_id: The chat to open; ``""`` for none.
            task_id: The task to show; ``None`` for the chat's last.

        Returns:
            ``""`` when they may read both, else the text of the
            refusal (:func:`kiss.server.access.refusal`).
        """
        refusal = access.refusal(sender.mode("chat", chat_id), access.READ) if chat_id else ""
        if not refusal and task_id is not None:
            refusal = access.refusal(sender.mode("task", task_id), access.READ)
        return refusal

    def _cmd_open_tab(self, cmd: dict[str, Any]) -> None:
        """Register a client-opened tab in the shared tab registry.

        Sent by a client the moment it creates a chat tab locally.
        The registry mutation broadcasts a ``tabs_state`` snapshot, so
        every other client opens the same tab.  Idempotent: a tab id
        that is already registered changes nothing (and broadcasts
        nothing).

        A REJECTED open (registry at its hard cap) is answered with an
        ``openTabRejected`` event to the originating client — without
        it the client would keep a permanently local, snapshot-immune
        tab no other client ever sees.  The exists/full distinction is
        made atomically inside :meth:`TabRegistry.open_tab` (its
        :class:`~kiss.server.tab_registry.OpenTabOutcome` return): an
        unlocked ``has_tab`` re-probe here used to let a concurrent
        ``closeTab`` turn a benign re-announce of an existing tab into
        a spurious "Tab limit reached" rejection (D-RC2).

        A page that keeps its new tab shielded from the snapshots
        broadcast before this command was processed sends an ``ack``
        token; the snapshot the open publishes echoes it (A18-1).  A
        re-announce of a registered tab publishes nothing: the page's
        shield lifts on the snapshot that lists the tab.

        A REPLAYED open (its token was already decided: the page's
        transport re-sent the batch whose ``pong`` its connection lost,
        see media/transport.js) is not a new open — the tab may have
        been closed on another surface in between, and opening it
        again would bring it back everywhere.  It is answered with a
        snapshot that echoes the token: still registered, the tab is
        listed; closed meanwhile, it is omitted and the page drops its
        shielded copy.

        A tab listed anew starts from its row, which names no chat: what
        a closed tab of that id left (its chat view, its pin, its
        subscriptions, its idle state) is dropped here, as that close's
        cleanup drops it (:meth:`_drop_tab_state`).  The cleanup can
        come after this open, and a run typed into the tab before it
        continued the closed tab's chat, with the tab still sent the
        run that chat's own tab was at.  What the tab is given from
        the open on is not dropped: the registry's clock is read ahead
        of the open, so a replay that binds the tab with no row, after
        a close of the row listed here, is newer than this cleanup.
        """
        tab_id = cmd.get("tabId", "")
        if not isinstance(tab_id, str) or not tab_id:
            return
        ack = _opt_str(cmd.get("ack")) or ""
        before = self.tab_registry.clock()
        outcome = self.tab_registry.open_tab(
            tab_id, str_field(cmd, "title"), str_field(cmd, "workDir"), ack,
        )
        if outcome is OpenTabOutcome.OPENED:
            self._drop_tab_state(tab_id, removal_token=before)
        if outcome in (OpenTabOutcome.OPENED, OpenTabOutcome.REPLAYED):
            self._publish_tabs_state(ack)
        elif outcome is OpenTabOutcome.FULL:
            self._broadcast_to_conn(
                {
                    "type": "openTabRejected",
                    "tabId": tab_id,
                    "text": (
                        "Tab limit reached — close some tabs before "
                        "opening new ones."
                    ),
                },
                cmd.get("connId", ""),
            )

    def _cmd_close_tab(self, cmd: dict[str, Any]) -> None:
        """Clean up backend state for a closed frontend tab.

        The command's ``ack`` token, when it sends one, rides the
        snapshot that omits the tab (see :meth:`_cmd_open_tab`).  An
        API client's close of its own tab names its run (``taskId``,
        the run token, as on its ``stop``): the tab stays once another
        run was started in it (:meth:`_close_tab`).
        """
        tab_id = cmd.get("tabId", "")
        if tab_id:
            self._close_tab(tab_id, _opt_str(cmd.get("ack")) or "", _client_task_id_of(cmd))

    # -- Browser tab: the daemon machine's browser streamed to every surface.
    # Browser page ids travel as ``tab_id`` (never ``tabId``, which names
    # chat tabs and is canonicalised by the API layer).

    def _cmd_office_open(self, cmd: dict[str, Any]) -> None:
        """Answer with the link that shows an app of KISS Office to the sender in a tab.

        The command names the ``app`` (the kind of file the office opens
        as the home of: ``kiss.server.office.HOMES``).  Replies with an
        ``officeLink`` event (that ``app``, by which the page tells its
        answers apart, and the dict of
        :func:`~kiss.server.office.office_reply`: the ``url``, or the
        ``error``), stamped with the sender's ``connId`` and echoing the
        command's ``request`` (:func:`_link_echo`).  The link is for
        the user ``ServerApi.dispatch`` stamped the command with, never
        for one the page names.

        The office opens on this machine's word for the machine's owner
        alone.  Anyone else is answered with ``passAt`` beside the
        ``error``, as for ``connectOpen`` (:meth:`_cmd_connect_open`),
        and the page sends the command again with what it got as
        ``pass``.

        The office is asked on a thread of its own, and a guest may send
        this command: one such thread runs per connection and
        ``_OFFICE_OPENS_MAX`` in all (``_office_opens``).  A command
        beyond that starts none and is answered at once with an
        ``error`` that says so.
        """
        conn_id = str_field(cmd, "connId")
        app = str_field(cmd, "app")
        echo = {"app": app, **_link_echo(cmd)}
        with self._state_lock:
            if conn_id in self._office_opens:
                busy = "KISS Office is already opening"
            elif len(self._office_opens) >= _OFFICE_OPENS_MAX:
                busy = "KISS Office is opening in too many windows; try again in a moment"
            else:
                busy = ""
                self._office_opens |= {conn_id}
        if busy:
            self._broadcast_to_conn({"type": "officeLink", **echo, "error": busy}, conn_id)
            return
        proof = cmd.get("pass")
        report = functools.partial(
            self._office_link, sender_of(cmd).user, str_field(cmd, "theme"), app, conn_id,
            proof if isinstance(proof, str) else None,
        )
        if not self._reply_from_thread("officeLink", report, conn_id, "office-link", **echo):
            with self._state_lock:
                self._office_opens -= {conn_id}

    def _office_link(
        self, user: str, theme: str, home: str, conn_id: str, proof: str | None = None,
    ) -> dict[str, str]:
        """Return the ``officeLink`` fields for *user*; *conn_id* may then open the office again.

        The report of :meth:`_cmd_office_open`'s thread; *home* is the
        ``app`` of the command and *proof* its ``pass``, ``None`` when it
        brought none.
        """
        from kiss.server.office import office_reply

        try:
            return office_reply(user, theme, proof, home)
        finally:
            with self._state_lock:
                self._office_opens -= {conn_id}

    def _cmd_office_convert(self, cmd: dict[str, Any]) -> None:
        """Convert a ``.doc``, ``.xls`` or ``.ppt`` file to what KISS Office opens, for the sender.

        The command carries the file's ``name`` and its bytes in base64
        (``data``).  Replies with an ``officeConverted`` event, stamped
        with the sender's ``connId`` and echoing the command's
        ``request``: the new ``name`` and ``data``, or an ``error``
        sentence with its ``code`` (``no_converter``, ``old_converter``,
        ``too_large``, ``invalid`` or ``failed``), as
        :func:`kiss.server.office_convert.reply` gives them.  A guest
        may send this command.  The conversion blocks this worker
        thread, not the sender's connection
        (``ServerApi.office_convert``), and the module bounds how many
        run and wait at a time.
        """
        from kiss.server import office_convert

        self._broadcast_to_conn(
            {
                "type": "officeConverted", "request": str_field(cmd, "request"),
                **office_convert.reply(cmd.get("name"), cmd.get("data")),
            },
            str_field(cmd, "connId"),
        )

    def _cmd_connect_open(self, cmd: dict[str, Any]) -> None:
        """Answer with the link that shows KISS Connect to the sender in a tab, then sync.

        KISS Connect is where a user signs the connectors in; the office
        of this machine's relay serves it.  Replies with a ``connectLink``
        event (the dict of ``singularity.connect.hosted_client.link``:
        the ``url``, the ``passAt`` or the ``error``), stamped with the
        sender's ``connId`` and echoing the command's ``request``
        (:func:`_link_echo`).  The link is for the user
        ``ServerApi.dispatch`` stamped the command with, and the machine
        token that comes with it is kept in that user's KISS home.

        The office opens KISS Connect on this machine's word for the
        machine's owner alone.  Anyone else is answered with ``passAt``,
        the tunnel server at which the sender's page asks for a pass
        with the browser's own sign-in there; the page sends the command
        again with what it got as ``pass`` (empty when it got none), and
        the office redeems it.  A command that carries ``pass`` is
        answered with a link or an error, never with ``passAt`` again.

        After a link the sender's connectors are brought in step with
        the accounts KISS Connect has of the sender, and a
        ``connectSynced`` event follows as for ``connectSync``
        (:meth:`_cmd_connect_sync`).  Each of the events is for that
        user alone (:meth:`_connect_tell`).
        """
        user = sender_of(cmd).user
        proof = cmd.get("pass")
        link = operator.methodcaller(
            "link", user, str_field(cmd, "theme"), str_field(cmd, "focus"),
            proof if isinstance(proof, str) else None,
        )
        self._connect_start(cmd, user, "connectLink", link)

    def _cmd_connect_sync(self, cmd: dict[str, Any]) -> None:
        """Bring the sender's connectors in step with the sender's accounts at KISS Connect.

        The page sends this when the frame of KISS Connect says that
        something changed there.  Replies with a ``connectSynced`` event
        (the dict of ``singularity.connect.hosted_client.sync``: ``ok``
        with what was ``provisioned`` and ``removed`` and the ``errors``,
        or the ``error``), stamped with the sender's ``connId``.  The
        connectors are those of the sender's own KISS home, and the
        event is for the sender alone (:meth:`_connect_tell`).
        """
        report = operator.methodcaller("sync_in_helper")
        self._connect_start(cmd, sender_of(cmd).user, "connectSynced", report)

    def _connect_start(
        self,
        cmd: dict[str, Any],
        user: str,
        reply_type: str,
        report: Callable[[Any], dict[str, Any]],
    ) -> None:
        """Have a thread answer *cmd* with a *reply_type* event built by *report*.

        KISS Connect is asked on a thread of its own, and a guest may
        send these commands: one such thread runs per connection and
        user, and ``_OFFICE_OPENS_MAX`` in all (``_connect_jobs``).  A
        command beyond that starts none and is answered at once with an
        ``error`` that says so; but a ``connectSync`` of a connection
        whose thread is at work for the same user is not lost: that
        thread syncs once more before it ends (``_connect_again``), and
        answers then.

        A thread works for *user* alone.  A connection may be another
        user's by its next command (the owner's page, once this machine
        is signed in as somebody else): that command joins no thread
        that is at work for the user before, it starts its own.

        Args:
            cmd: The command, stamped with its sender.
            user: Whom the command acts for (:func:`sender_of`).
            reply_type: The event type of the reply.
            report: Builds the reply's fields from the module
                ``singularity.connect.hosted_client`` (never raises).
        """
        job = (str_field(cmd, "connId"), user)
        echo = _link_echo(cmd)
        with self._state_lock:
            if job in self._connect_jobs and reply_type == "connectSynced":
                self._connect_again |= {job}
                return
            if job in self._connect_jobs:
                busy = "KISS Connect is already opening"
            elif len(self._connect_jobs) >= _OFFICE_OPENS_MAX:
                busy = "KISS Connect is at work for too many windows; try again in a moment"
            else:
                busy = ""
                self._connect_jobs |= {job}
        if busy:
            self._connect_tell({"type": reply_type, **echo, "error": busy}, job)
            return
        try:
            threading.Thread(
                target=self._connect_reply, args=(reply_type, report, job, echo),
                name="connect", daemon=True,
            ).start()
        except RuntimeError as exc:
            logger.exception("connect thread could not start")
            self._connect_asked_again(job, end=True)
            self._connect_tell(
                {"type": reply_type, **echo, "error": f"connect could not start: {exc}"}, job,
            )

    def _connect_asked_again(self, job: tuple[str, str], end: bool = False) -> bool:
        """Return whether *job* asked for a sync while its thread was at work.

        When it did not, or the thread is at its *end*, the connection
        may start a thread for that user again.

        Args:
            job: The connection's id and the user the thread works for.
            end: Whether the thread ends whatever was asked.
        """
        with self._state_lock:
            again = job in self._connect_again
            self._connect_again -= {job}
            if end or not again:
                self._connect_jobs -= {job}
        return again

    def _connect_tell(self, event: dict[str, Any], job: tuple[str, str]) -> None:
        """Send *event*, an answer of KISS Connect, to the connection of *job* for its user.

        The answer names the user it is for (``connUser``): the printer
        writes nothing of it once the connection is another user's,
        which it may be by the time KISS Connect answered, or by the
        time the answer's turn to be written comes.  The owner's
        names the address this machine is signed in with.  While it is
        signed in nowhere the owner has none, and an answer that
        names nobody would be written whoever the connection's user
        is: the answer for such an owner names
        :data:`users.NOBODY <kiss.server.users.NOBODY>`, and the
        printer writes it only while the machine still has no owner.

        Args:
            event: The ``connectLink`` or ``connectSynced`` event.
            job: The connection's id and the user the answer is for.
        """
        conn_id, user = job
        self._broadcast_to_conn({**event, "connUser": user or users.NOBODY}, conn_id)

    def _connect_reply(
        self,
        reply_type: str,
        report: Callable[[Any], dict[str, Any]],
        job: tuple[str, str],
        echo: dict[str, str],
    ) -> None:
        """Thread body of :meth:`_connect_start`; *job* may then ask KISS Connect again.

        The *reply_type* event carries *echo*.  After a ``connectLink``
        with a ``url``, and for every ``connectSync`` that came
        meanwhile, a sync and its ``connectSynced`` event follow from
        this same thread.
        """
        held = True  # the job's place among ``_connect_jobs``
        try:
            hosted = singularity.module("connect.hosted_client")
            if hosted is None:
                self._connect_tell(
                    {
                        "type": reply_type, **echo,
                        "error": "This installation has no KISS Connect.",
                    },
                    job,
                )
                return
            answer = report(hosted)
            self._connect_tell({"type": reply_type, **answer, **echo}, job)
            sync = reply_type == "connectLink" and "url" in answer
            while held:
                if sync:
                    self._connect_tell({"type": "connectSynced", **hosted.sync_in_helper()}, job)
                held = sync = self._connect_asked_again(job)
        finally:
            if held:
                self._connect_asked_again(job, end=True)

    def _cmd_google_sync(self, cmd: dict[str, Any]) -> None:
        """Copy what the sender has at Google for one app into the sender's KISS Drive.

        ``app`` is ``drive``, ``doc``, ``sheet``, ``slides`` or ``chat``
        (``singularity.connect.google_sync.sync``), and Google is read
        with the sign-in the sender made at KISS Connect.  Replies with
        a ``googleSynced`` event on the sender's connection, for the
        sender alone (:meth:`_connect_tell`).  It has the ``app``, the
        ``bridge`` and the ``id`` of the command when the command has
        them (the page finds the frame of KISS Office that asked by
        them), and what the sync says: ``ok`` with the counts, the
        ``folder`` and the ``files`` that the page is to make documents
        of KISS Office of; or ``need``, the sign-in to make at KISS
        Connect first; or ``passAt``, the tunnel server at which the
        page of anybody but the owner asks for a pass, to send the
        command again with it as ``pass`` (as for ``connectOpen``,
        :meth:`_cmd_connect_open`); or the ``error`` alone.

        A sync runs on a thread of its own: one at a time for a user,
        and ``_OFFICE_OPENS_MAX`` in all (``_google_syncs``).  A command
        beyond that starts none and is answered at once with an
        ``error`` that says so.

        With the ``op`` ``pending`` the command starts no sync: a page
        that just opened asks what the earlier syncs left for a page to
        make documents of.  It is answered at once with ``ok`` and those
        ``files`` (``singularity.connect.google_sync.pending``), also
        while a sync runs, and neither Google nor the office is asked.
        """
        user = sender_of(cmd).user
        job = (str_field(cmd, "connId"), user)
        proof = cmd.get("pass")
        reply = {"type": "googleSynced", "app": str_field(cmd, "app")}
        reply |= {key: cmd[key] for key in ("bridge", "id") if isinstance(cmd.get(key), str)}
        if cmd.get("op") == "pending":
            engine = singularity.module("connect.google_sync")
            answer = engine.pending() if engine else {"ok": False, "error": _NO_GOOGLE_SYNC}
            self._connect_tell({**reply, **answer}, job)
            return
        with self._state_lock:
            if user in self._google_syncs:
                busy = "A sync with Google is already running."
            elif len(self._google_syncs) >= _OFFICE_OPENS_MAX:
                busy = "Too many syncs with Google are running; try again in a moment."
            else:
                busy = ""
                self._google_syncs |= {user}
        if busy:
            self._connect_tell({**reply, "ok": False, "error": busy}, job)
            return
        try:
            threading.Thread(
                target=self._google_sync_reply,
                args=(reply, proof if isinstance(proof, str) else None, job),
                name="google-sync", daemon=True,
            ).start()
        except RuntimeError as exc:
            logger.exception("google sync thread could not start")
            with self._state_lock:
                self._google_syncs -= {user}
            error = f"The sync with Google could not start: {exc}"
            self._connect_tell({**reply, "ok": False, "error": error}, job)

    def _google_sync_reply(
        self, reply: dict[str, Any], proof: str | None, job: tuple[str, str],
    ) -> None:
        """Thread body of :meth:`_cmd_google_sync`: sync for the user of *job*, then answer.

        The user may start the next sync by the time the answer is
        written: a page that is told ``passAt`` asks again at once.
        """
        answer = {"ok": False, "error": "The sync with Google did not finish."}
        try:
            engine = singularity.module("connect.google_sync")
            if engine is None:
                answer["error"] = _NO_GOOGLE_SYNC
            else:
                answer = engine.sync(job[1], reply["app"], proof)
        finally:
            with self._state_lock:
                self._google_syncs -= {job[1]}
            self._connect_tell({**reply, **answer}, job)

    def _cmd_google_sync_note(self, cmd: dict[str, Any]) -> None:
        """Keep what the sender's page did with the files that the syncs stored for it.

        The page sends this while it makes documents of KISS Office of
        the ``files`` of a ``googleSynced`` event.  Each of ``making``,
        ``editions``, ``unmade``, ``natives``, ``revisions``,
        ``changed``, ``kept``, ``gone`` and ``failed`` says something
        by the id of a Google file: the document that the page is about
        to make, the state in which it left that document, that it gave
        it up, the one it made, of which content and in which state,
        which stored file stays beside it, that the stored file is no
        more, that it could not be read
        (``singularity.connect.google_sync.note``).

        Replies with a ``googleSyncNoted`` event on the sender's
        connection, for the sender alone, once the note is kept: it has
        the ``bridge`` and the ``id`` of the command when the command
        has them, and what the sync answers: ``ok``, whether the note is
        kept; ``refused``, the files that another page of the user makes
        the document of; ``replaced``, the documents that a page began
        and did not finish, and ``editions``, the state in which that
        page said it left each.  The page goes on only then, so that
        whatever ends the page finds its last step written.  An
        installation without the sync keeps nothing and replies nothing.
        """
        engine = singularity.module("connect.google_sync")
        if engine is None:
            return
        reply: dict[str, Any] = {"type": "googleSyncNoted"}
        reply |= {key: cmd[key] for key in ("bridge", "id") if isinstance(cmd.get(key), str)}
        reply |= engine.note(str_field(cmd, "app"), cmd)
        self._connect_tell(reply, (str_field(cmd, "connId"), sender_of(cmd).user))

    def _cmd_office_ai(self, cmd: dict[str, Any]) -> None:
        """Answer a request of the AI bridge of KISS Office: a chat with one of the sender's models.

        The page relays what the office's frame asks (``op``: ``hello``,
        ``models``, ``chat``, ``transcribe``, ``cancel``); the answers are
        ``officeAiReply`` events on the sender's connection alone
        (:func:`kiss.server.office_ai.handle`).  A chat is billed to the
        user ``ServerApi.dispatch`` stamped the command with, runs on
        that user's models, and its answers are for that user
        (:meth:`_office_ai_tell`).
        """
        user = sender_of(cmd).user
        tell = functools.partial(self._office_ai_tell, user)
        office_ai.handle(cmd, user, self._refresh_default_model, tell)

    def _office_ai_tell(self, user: str, event: dict[str, Any], conn_id: str) -> None:
        """Send *event*, the office AI bridge's answer for *user*, to the connection *conn_id*.

        A chat answers from a thread of its own, up to minutes after it
        was asked: the answer names the user it is for (``connUser``,
        as an answer of KISS Connect does, :meth:`_connect_tell`), and
        the printer writes nothing of it once the connection is
        another user's.
        """
        self._broadcast_to_conn({**event, "connUser": user or users.NOBODY}, conn_id)

    def _cmd_browser_open(self, cmd: dict[str, Any]) -> None:
        """Open a page in the machine's browser and announce it on every surface.

        The ``openId`` of a daemon relaying this machine's pages is
        echoed on the answer.
        """
        self.browser_tabs.open(
            str(cmd.get("url") or ""), cmd.get("connId", ""), str(cmd.get("openId") or ""),
        )

    def _cmd_browser_close(self, cmd: dict[str, Any]) -> None:
        """Close a browser page; every surface drops its tab."""
        self.browser_tabs.close(str(cmd.get("tab_id") or ""))

    def _cmd_browser_navigate(self, cmd: dict[str, Any]) -> None:
        """Address-bar action on a browser page: ``go``, ``back``, ``forward``, ``reload``."""
        self.browser_tabs.navigate(
            str(cmd.get("tab_id") or ""),
            str(cmd.get("action") or "go"),
            str(cmd.get("url") or ""),
        )

    def _cmd_browser_input(self, cmd: dict[str, Any]) -> None:
        """Replay a client's mouse, wheel, key or pasted-text event on a browser page."""
        event = cmd.get("event")
        if isinstance(event, dict):
            self.browser_tabs.input(str(cmd.get("tab_id") or ""), event)

    def _cmd_browser_viewport(self, cmd: dict[str, Any]) -> None:
        """A client shows (or hid) a browser tab at the given CSS-pixel size and screen scale."""
        self.browser_tabs.viewport(
            str(cmd.get("tab_id") or ""),
            cmd.get("connId", ""),
            max(0, _parse_int(cmd.get("width")) or 0),
            max(0, _parse_int(cmd.get("height")) or 0),
            bool(cmd.get("visible", True)),
            _parse_scale(cmd.get("scale")),
        )

    def _cmd_browser_frame_ack(self, cmd: dict[str, Any]) -> None:
        """A client received a frame of a browser tab: the next one may go."""
        self.browser_tabs.frame_acked(str(cmd.get("tab_id") or ""), cmd.get("connId", ""))

    def _cmd_browser_list(self, cmd: dict[str, Any]) -> None:
        """Tell the sender every live browser page (the ``browserTabs`` snapshot a ``ready`` gets).

        Sent by another daemon's :class:`~kiss.server.remote_views.RemoteViewStream`
        when it opens, so the pages open here before the stream are
        shown on that daemon's surfaces too.
        """
        self.browser_tabs.send_snapshot(cmd.get("connId", ""))

    def _cmd_new_chat(self, cmd: dict[str, Any]) -> None:
        """Start a new chat session."""
        self._new_chat(cmd.get("tabId", ""))

    def _cmd_complete(self, cmd: dict[str, Any]) -> None:
        """Ghost text autocomplete request.

        All mutable autocomplete state is keyed by the command's
        ``connId`` (stamped per client connection by
        :class:`RemoteAccessServer`; ``""`` for direct callers):

        * The active-file snapshot fallback — used when the current
          command carries no ``activeFile`` (e.g. focus is inside the
          chat) — is the *same connection's* last-reported editor
          file, never another tab's.
        * Request staleness (``_complete_seq_latest``) is tracked per
          connection so a tab typing concurrently with another tab
          cannot mark the other tab's pending request stale.
        """
        query = str_field(cmd, "query")
        active_file = cmd.get("activeFile")
        active_content = cmd.get("activeFileContent")
        if not isinstance(active_file, str):
            active_file = None
        # An explicit ``null`` buffer: the file is open but has no
        # buffer the client could send (a read-only preview, a page
        # too big for the editor), so any snapshot kept of the path is
        # stale and the file on disk is the text to complete against.
        # An ABSENT buffer (focus inside the chat) keeps the snapshot.
        no_buffer = "activeFileContent" in cmd and active_content is None
        if not isinstance(active_content, str):
            active_content = None
        conn_id = cmd.get("connId", "")
        tab_id = cmd.get("tabId", "")
        with self._state_lock:
            chat_id = self._tab_chat_id_locked(tab_id)
            if active_file == "":
                # An explicit empty path means "no file open" (the
                # browser client closed its last file tab): forget the
                # snapshot rather than completing against a file the
                # user no longer has open.  An *absent* ``activeFile``
                # still keeps it (focus inside the chat).
                self._last_active_file.pop(conn_id, None)
                self._last_active_content.pop(conn_id, None)
                active_content = None
            elif active_file:
                if active_content is None and (
                    no_buffer or active_file != self._last_active_file.get(conn_id, "")
                ):
                    # The client reported a DIFFERENT editor file with
                    # no buffer snapshot (the stored content belongs to
                    # the previous file and must not be paired with the
                    # new path: stale cross-file identifiers), or a
                    # file it has no buffer for: the disk is the text.
                    self._last_active_content.pop(conn_id, None)
                self._last_active_file[conn_id] = active_file
            if active_content is not None:
                self._last_active_content[conn_id] = active_content
            snapshot_file = self._last_active_file.get(conn_id, "")
            # ``None`` (never reported) must stay ``None`` so
            # ``_active_file_identifier_matches`` falls back to reading
            # ``snapshot_file`` from disk; a ``""`` default would be
            # honoured verbatim as an "open but empty buffer" and
            # dead-code the documented on-disk fallback: a client may
            # send ``activeFile`` without ``activeFileContent``.
            snapshot_content = self._last_active_content.get(conn_id)
            self._complete_seq += 1
            seq = self._complete_seq
            self._complete_seq_latest[conn_id] = seq
        if query and user_context.current() is not None:
            # A guest's request is completed here, on the thread of the
            # command, which is in the guest's context: what is offered
            # is that guest's own (``_complete_many``).  The worker below
            # is one thread for every connection and completes for the
            # owner.
            self._complete(
                query, seq, snapshot_file, snapshot_content, chat_id, conn_id, tab_id,
            )
        elif query:
            # Under the lock with the stop check: a request enqueued
            # behind ``_stop_complete_worker``'s sentinel would wait on
            # the queue of a worker that has left (daemon shutdown).
            with self._state_lock:
                self._ensure_complete_worker()
                if self._complete_stopped:
                    return
                self._complete_queue.put(  # type: ignore[union-attr]
                    (
                        query, seq, snapshot_file, snapshot_content, chat_id,
                        conn_id, tab_id,
                    ),
                )

    def _cmd_get_input_history(self, cmd: dict[str, Any]) -> None:
        """Send deduplicated task texts for arrow-key cycling.

        ``since`` (the ``newest`` of the reply the page holds) asks for
        the texts used after it only (:meth:`AgentServer._get_input_history`).
        The texts are the sender's own.
        """
        self._get_input_history(
            cmd.get("connId", ""), _parse_time(cmd.get("since")), viewer=sender_of(cmd),
        )

    def _cmd_get_sea_commands(self, cmd: dict[str, Any]) -> None:
        """Send the slash-command list built from every SEA folder.

        Sent as a ``seaCommands`` event scoped to the requesting
        connection (see :func:`sea_commands_event` for its shape).
        The chat page uses it to render the autocomplete popup when
        the user types ``/`` in the composer, and asks again each
        time that popup opens so the recent / frequent ranking is
        current.  The ranking is by the sender's own runs.
        """
        self._broadcast_to_conn(
            sea_commands_event(list_commands(), sender_of(cmd)), cmd.get("connId", ""),
        )

    def _cmd_get_adjacent_task(self, cmd: dict[str, Any]) -> None:
        """Send events for the adjacent task in the same chat session.

        Uses only the tab's own agent chat_id.  Previously, when the tab
        had no chat_id the handler fell back to the globally-latest
        chat in history, causing arrow-key navigation in one tab to
        traverse a *different* tab's conversation (C1 fix).

        The current task is identified by its DB row id (``taskId``);
        navigating by id (rather than the task description text)
        unambiguously handles duplicate task texts within a chat.

        Pure-viewer tabs (opened from the history sidebar by
        ``_replay_session``) deliberately have NO registry entry
        (C2/C3 fix) — only a ``_tab_chat_views`` association.  Resolve the chat id from the
        registry entry when one exists, falling back to the
        chat-viewer map, and never CREATE a registry entry here:
        navigation is a read-only view operation.  The tab's view is
        captured in the same lock hold and fences the reply (review
        2026-11-04 R2): a task selected meanwhile drops the request.

        ``lazy: true`` asks for the neighbour as a lazily loaded
        finished task (``_cmd_resume_session``).
        """
        tab_id = cmd.get("tabId", "")
        with self._state_lock:
            chat_id = self._tab_chat_id_locked(tab_id)
            view = self._tab_view_locked(tab_id)
        task_id = _opt_str(cmd.get("taskId"))
        self._get_adjacent_task(
            chat_id,
            task_id,
            cmd.get("direction", "prev"),
            tab_id,
            view=view,
            conn_id=cmd.get("connId", ""),
            lazy=cmd.get("lazy") is True,
        )

    def _run_press_job(
        self, tab_id: str, claims: set[str], job: Callable[[], None],
        refused: Callable[[str], None],
    ) -> None:
        """Run *job* with its user's files held open, then release *tab_id*'s claim in *claims*.

        Thread body spawned by :meth:`_start_press`; the ``finally``
        makes a failed press re-arm the tab.  The hold of the command
        on its sender's files was given back when the thread was
        started.  Files that are open are not closed before the job
        has ended (:func:`kiss.core.guest.store_held`).  For a guest
        who closed theirs before the job got to them nothing is run:
        *refused* is called with what the command is told at the door.
        """
        try:
            with guest.store_held():
                job()
        except guest.Refused as refusal:
            refused(str(refusal))
        finally:
            with self._state_lock:
                claims.discard(tab_id)

    def _start_press(
        self,
        cmd: dict[str, Any],
        claims: set[str],
        on_machine: Callable[[str, str, str], None],
        here: Callable[[str, str, str], None],
        refused: Callable[[str, str, str], None],
        busy: str,
    ) -> str:
        """Run a tab's button press (Git Commit, Create PR) in the background.

        A press that does not run is answered by its caller with the
        reason returned, on the command's link (``replyTo``) else its
        connection (:func:`_press_requester`): a link waiting for its
        answer would otherwise wait out the whole request timeout, a
        browser of this daemon whose click lost to a forwarded press
        (whose outcome goes to its link alone) would never hear back,
        and a button whose thread could not start would spin until its
        failsafe.

        The command's ``workDir`` (the tab's own folder) is preferred
        over the daemon-wide ``self.work_dir``, which may point at a
        different, possibly non-git, folder.  A guest's command that
        names no folder is about the work folder of the guest's home
        (:func:`kiss.core.guest.work_dir`): the daemon-wide folder is
        the owner's choice.  A command stamped
        ``machine`` (the tab's drop-down names a registered machine)
        runs on that machine's folder instead.

        At most one press of a kind runs per tab: it may make a billed
        LLM call and it changes the repository, so an impatient double
        click must not race two of them.

        Args:
            cmd: The ``autocommitAction`` or ``createPrAction`` command.
            claims: The tabs whose press of this kind is in flight.
            on_machine: Runs the press on a registered machine, given
                the tab, the machine and the folder there.
            here: Runs it on this machine, given the tab, its folder
                and the daemon link to answer (``""`` for none).
            refused: Tells one connection alone that the press failed,
                given the tab, the connection and the reason: for a
                press that was not run (:meth:`_run_press_job`).
            busy: The reason while an earlier press of the tab is in
                flight.

        Returns:
            ``""`` once the press runs, else why nothing was started:
            *busy*, or the failure to start the press's thread
            (``RuntimeError`` under thread pressure).
        """
        tab_id = cmd.get("tabId", "")
        machine = str(cmd.get("machine") or "")
        work_dir = str(cmd.get("workDir") or "")
        # ``replyTo``: the command came over a daemon link (see
        # ``ServerApi.autocommit_action``); the outcome goes to that
        # connection as the reply to its request.
        reply_to = str(cmd.get("replyTo") or "")
        requester = _press_requester(cmd)
        if machine:
            job = functools.partial(on_machine, tab_id, machine, work_dir)
        else:
            folder = work_dir or guest.work_dir("") or self.work_dir
            job = functools.partial(here, tab_id, folder, reply_to)
        with self._state_lock:
            in_flight = tab_id in claims
            if not in_flight:
                claims.add(tab_id)
        if in_flight:
            logger.debug("A press is already in flight for tab %r; refusing the duplicate", tab_id)
            return busy
        # The claim is released when the job returns, or right here
        # when the thread cannot be started, so a failed spawn never
        # leaves the tab refusing every later click as a duplicate.
        try:
            threading.Thread(
                target=self._run_press_job,
                args=(tab_id, claims, job, functools.partial(refused, tab_id, requester)),
                daemon=True,
            ).start()
        except BaseException as exc:
            with self._state_lock:
                claims.discard(tab_id)
            if not isinstance(exc, RuntimeError):
                raise
            logger.exception("The press of tab %r could not start", tab_id)
            return f"The press could not start: {exc}"
        return ""

    def _cmd_autocommit_action(self, cmd: dict[str, Any]) -> None:
        """Stage-all + commit the tab's working tree in the background.

        Serves the settings panel's "Git Commit" button.  Delegates to
        :meth:`_commit_main_tree`, which stages everything, generates
        an LLM commit message from the staged diff alone, commits, and
        reports through toast ``notification`` events — the chat
        transcript stays clean except for a failure, whose reason is
        still rendered there via the non-silent ``autocommit_done``
        event.  A command stamped ``machine`` commits that machine's
        folder instead, through :meth:`_commit_on_machine`.

        One commit runs per tab at a time (:meth:`_start_press`); while
        it is in flight an extra click is answered, on its own
        connection alone, with a failed ``autocommit_done`` saying so,
        as is a click whose thread cannot start.
        So is the click of somebody who does not own the tab's chat
        (:meth:`_repository_refusal`), and that of a guest who closed
        their files before the commit got to them
        (:meth:`_run_press_job`).
        """
        refusal = self._repository_refusal(cmd)
        if refusal:
            self._commit_refused(cmd.get("tabId", ""), str_field(cmd, "connId"), refusal)
            return
        reason = self._start_press(
            cmd, self._autocommit_tabs, self._commit_on_machine, self._commit_main_tree,
            self._commit_refused, "A Git Commit of this tab is already running.",
        )
        requester = _press_requester(cmd)
        if reason and requester:
            self._commit_refused(cmd.get("tabId", ""), requester, reason)

    def _commit_refused(self, tab_id: str, requester: str, message: str) -> None:
        """Tell the connection *requester* alone why *tab_id*'s Git Commit failed: *message*."""
        self._broadcast_autocommit_done(
            tab_id, success=False, committed=False, message=message, reply_to=requester,
        )

    def _cmd_create_pr_action(self, cmd: dict[str, Any]) -> None:
        """Push the tab's branch and open its pull request in the background.

        Serves the Create PR button.  Delegates to :meth:`_create_pr`,
        which reports through toast ``notification`` events and a
        ``pr_done`` event; a command stamped ``machine`` opens the pull
        request of that machine's folder instead, through
        :meth:`_create_pr_on_machine`.

        One press runs per tab at a time (:meth:`_start_press`); while
        it is in flight an extra click is answered, on its own
        connection alone, with a failed ``pr_done`` saying so, as is a
        click whose thread cannot start.  So is
        the click of somebody who does not own the tab's chat
        (:meth:`_repository_refusal`), and that of a guest who closed
        their files before the press got to them
        (:meth:`_run_press_job`).
        """
        not_theirs = self._repository_refusal(cmd)
        if not_theirs:
            self._pr_refused(cmd.get("tabId", ""), str_field(cmd, "connId"), not_theirs)
            return
        reason = self._start_press(
            cmd, self._pr_tabs, self._create_pr_on_machine, self._create_pr, self._pr_refused,
            "A pull request of this tab is already being created.",
        )
        requester = _press_requester(cmd)
        if reason and requester:
            self._pr_refused(cmd.get("tabId", ""), requester, reason)

    def _pr_refused(self, tab_id: str, requester: str, message: str) -> None:
        """Tell the connection *requester* alone why *tab_id*'s Create PR failed: *message*."""
        self._broadcast_pr_done(tab_id, PrOutcome(False, message), reply_to=requester)

    def _repository_refusal(self, cmd: dict[str, Any]) -> str:
        """Return why the sender of *cmd* may not commit, merge or publish the work of its tab.

        A commit, a merge or discard of a worktree and a pull request
        change the repository of the chat the tab shows: its owner's
        to change.  A chat that has no task yet is its sender's.

        Args:
            cmd: An ``autocommitAction``, ``createPrAction`` or
                ``worktreeAction``.

        Returns:
            ``""`` when they may, else the refusal's text.
        """
        with self._state_lock:
            chat_id = self._tab_chat_id_locked(str_field(cmd, "tabId"))
        return access.refusal(self._sender(cmd).mode("chat", chat_id), access.OWNER)

    def _cmd_worktree_action(self, cmd: dict[str, Any]) -> None:
        """Execute a worktree merge/discard action.

        Somebody who does not own the tab's chat is refused
        (:meth:`_repository_refusal`) with a failed ``worktree_result``
        on their own connection; the worktree stays pending.  So is a
        press of a bar that was shown for other worktrees than the
        ones pending now (the command's ``worktrees``): the pages keep
        the bar of what is pending.
        """
        action = cmd.get("action", "")
        wt_tab_id = cmd.get("tabId", "")
        shown = cmd.get("worktrees")
        refusal = self._repository_refusal(cmd)
        if refusal:
            self._broadcast_to_conn(
                {
                    "type": "worktree_result", "tabId": wt_tab_id, "action": action,
                    "success": False, "message": refusal, "retryable": True,
                },
                str_field(cmd, "connId"),
            )
            return
        try:
            result = self._handle_worktree_action(
                action, wt_tab_id, shown if isinstance(shown, list) else None,
            )
        except Exception as e:
            logger.debug("Worktree action error", exc_info=True)
            # The action died part-way (a git or filesystem error): a
            # worktree still pending keeps the bar's buttons on the
            # page for the retry, as a failure the action returns does.
            with self._state_lock:
                state = agent_state.find_by_tab(wt_tab_id)
                agent = state.agent if state is not None else None
                pending = agent is not None and agent._wt_pending
            result = {"success": False, "message": str(e), "retryable": pending}
        # ``action`` tells the pages a merge from a discard: a report the
        # task wrote in the worktree is shown once it is merged, and
        # dropped when the worktree is discarded.
        self._broadcast_to_conn(
            {"type": "worktree_result", "tabId": wt_tab_id, "action": action, **result},
            str_field(cmd, "connId") if result.get("stale") else "",
        )

    def _cmd_get_config(self, cmd: dict[str, Any]) -> None:
        """Send the current configuration to the frontend.

        The reported ``work_dir`` is the daemon's live global working
        directory — the one every task from every surface runs in
        (``task_runner`` falls back to it whenever a ``run`` carries no
        explicit ``workDir`` and its chat's project sets none).  It
        equals the persisted ``config.json`` value, except on a daemon
        started with a folder of its own (``--workdir``,
        ``$KISS_WORKDIR``; see ``user_config.startup_work_dir``) until
        a folder is adopted.
        """
        self._send_config_data(cmd.get("connId", ""))

    def _send_config_data(self, conn_id: str, prev_password: str | None = None) -> None:
        """Answer *conn_id* with a ``configData`` ordered against adoptions and machine picks.

        The reply is built AND sent under ``_work_dir_lock``, the lock
        :meth:`_apply_new_work_dir` adopts a directory and broadcasts
        ``workDirChanged`` under: commands run on a thread pool, so a
        reply built before an adoption but sent after its broadcast
        would reach the connection last and put that one surface back
        on the superseded directory (its Explorer, its history scope,
        the directory it advertises for the next task) while the daemon
        and every other surface stay on the new one.  ``_save_config_lock``
        is held inside it for the same reason: :meth:`_cmd_set_machine`
        persists and broadcasts a pick under it, and a reply holding the
        superseded ``last_machine`` must not follow ``machineChanged``.  With
        *prev_password* (a ``saveConfig`` reply), a changed
        ``remote_password`` is announced first with a
        ``remotePasswordChanged`` so the connection's transport adopts
        it before it sends another frame.  Must not be called while
        holding ``_save_config_lock`` or ``_state_lock`` (see the lock
        ordering note at ``_work_dir_lock``).

        Args:
            conn_id: Requesting connection id (``""`` reaches all).
            prev_password: The stored ``remote_password`` before a save,
                ``None`` for a plain ``getConfig`` reply.
        """
        with _CommandsMixin._work_dir_lock, _CommandsMixin._save_config_lock:
            event = self._config_data_event()
            if prev_password is not None:
                new_password = event["config"].get("remote_password", "")
                if new_password != prev_password:
                    self._broadcast_to_conn(
                        {"type": "remotePasswordChanged", "password": new_password},
                        conn_id,
                    )
            self._broadcast_to_conn(event, conn_id)

    def _config_data_event(self) -> dict[str, Any]:
        """Build the ``configData`` reply both ``getConfig`` and ``saveConfig`` send.

        One shape for both: the settings sheet repaints from either
        reply (``populateConfigForm`` writes every API-key field from
        ``apiKeys``, and the status bar takes ``machine``), so a save
        echo without them blanked the key fields (conc1018 H2-F3).
        """
        from kiss.core.user_config import (
            get_current_api_keys,
            load_config,
            recent_work_dirs,
            voice_chat_id,
        )

        cfg = load_config()
        # The token of the user's own Cloudflare tunnel is written by the
        # sheet and never read by it (``tunnelStatus`` says ``tokenSet``).
        cfg.pop("tunnel_token", None)
        # Nor does a page read the servers of the calls, which hold the
        # secret or the login of a TURN server: a page is told the ones
        # of a call with that call, and a save, which then carries none,
        # leaves the stored ones as they are (``save_config`` merges).
        cfg.pop("call_ice_servers", None)
        asker = user_context.current()
        if asker is not None:
            # A guest's: the machine's settings without its credentials
            # (``apiKeys`` below holds the guest's own keys alone), the
            # work folder of the guest's home instead of the owner's
            # folders, no chat for spoken tasks (that one is the
            # owner's) and nobody who may sign in (a machine may keep
            # its users apart: a guest is told of the users they see
            # by the ``users`` event alone).
            cfg.update(dict.fromkeys(_MACHINE_SECRETS, ""))
            cfg.update(voice_chat_id="", work_dir=guest.work_dir(""), recent_work_dirs=[])
            cfg["allowed_users"] = []
        else:
            # The chat every surface sends its spoken tasks to: drawn for
            # the first page that asks, so a page knows it before its
            # first wake word (``media/voice.js``).  The file is read
            # again only to draw it: this reply is built on one read.
            cfg["voice_chat_id"] = cfg["voice_chat_id"] or voice_chat_id()
            # ``remote_password`` travels along: the Settings panel edits
            # it (``saveConfig`` stores a new one, in force at once; see
            # ``_cmd_save_config``).  The reported ``work_dir`` is the
            # daemon's live global directory, not the stored one: a save
            # that carries no ``work_dir`` must not report the startup
            # fallback as "".
            cfg["work_dir"] = self.work_dir
            # Only directories that still exist, most recently opened
            # first (the raw stored list may hold deleted or malformed
            # entries, and the bottom strip's drop-down shows whatever
            # this carries).
            cfg["recent_work_dirs"] = recent_work_dirs(cfg)
        # Not a setting either: the folder this daemon installs the Chrome
        # extension into, which the sheet's "Drive my Chrome" label tells
        # the user to load (``$KISS_HOME`` may be anywhere, and the sheet
        # of a registered machine names that machine's own).
        cfg["chrome_extension_dir"] = str(chrome_bridge.extension_dir())
        return {
            "type": "configData", "config": cfg, "apiKeys": get_current_api_keys(),
            # The server machine's short host name, shown centered in the
            # page's status bar so the user always sees which machine the
            # agent runs on.  The same name labels the local row of the
            # `machines` reply (the bottom strip's machine drop-down):
            # `platform.node()` would add the domain on cloud hosts.
            "machine": local_machine_name(),
            # Whether this daemon can start a browser on its own screen:
            # a page on the daemon's machine then has it open an HTML
            # file there ("Open in Browser") instead of in a new tab.
            "opensBrowser": not is_headless_environment(),
        }

    def _cmd_save_config(self, cmd: dict[str, Any]) -> None:
        """Save configuration and API keys from the frontend.

        A ``remote_password`` in the payload replaces the stored one
        (``sanitize_config`` drops the retired hash key of an earlier
        release).  The daemon reads the stored password on every frame
        of a password-authenticated browser, so the new one is in force
        at once, without a restart; an empty one disables remote
        access.  When it changed, the requesting connection gets a
        ``remotePasswordChanged`` event carrying the new password
        BEFORE its ``configData``, so its transport adopts it before it
        sends another frame.  Both are sent as soon as the settings are
        stored, before the ``models`` reply: a listing may wait for
        SEAs that are slow to say whether they are models, and a daemon
        that forwarded the save waits for the ``configData`` alone.
        Every other
        password-authenticated client is shut out at once and asked for
        the new password, as is the requesting one when it emptied the
        password (the transport sends it the shut-out instead of these
        replies); local-token and loopback clients are unaffected.

        The ``save_config`` write and the env re-apply are held under a
        dedicated lock so two concurrent ``saveConfig`` commands (two
        windows closing their settings panels together) cannot
        interleave ``apply_config_to_env`` with a half-merged config.
        A write that fails (``config.json`` unreadable, its lock held
        too long by another process, a full disk) answers the sender
        with an ``error`` and the settings as they stand.  The Chrome
        bridge a newly ticked box asks for is started after the
        replies, so its failure never costs the save its answer.

        A ``work_dir`` in the payload is the new default working
        directory (the sheet's "Default working directory"): it must
        be an existing directory, named by its absolute path, and no
        file-system root, and is adopted by :meth:`_apply_new_work_dir`
        once the other fields are saved.  A refused one is reported to
        the sender as a refused ``setWorkDir`` is
        (:meth:`_refuse_work_dir`) and costs
        the other fields nothing.  A ``default_model`` is stored with
        the other fields (``""``: none of its own) and is the daemon's
        default model from then on: the ``models`` reply sent below
        re-reads it and names it as ``selected``.  One the daemon does
        not offer as the save arrives (:meth:`_offered_models`, asked
        about that one name) is not stored (new chats would start on a
        model no task can run on): the sender is told with a ``notice``
        after the ``models`` reply and the other fields are saved all
        the same.

        The save of somebody who is not the owner is carried out by
        :meth:`_saved_for_guest` instead: the settings of the machine
        are its owner's.
        """
        from kiss.core.user_config import (
            apply_config_to_env,
            load_config,
            sanitize_config,
            save_config,
        )

        if self._saved_for_guest(cmd):
            return
        cfg = cmd.get("config", {})
        if not isinstance(cfg, dict):
            cfg = {}
        cfg = sanitize_config(cfg)
        # ``work_dir`` is adopted (and persisted) by ``_apply_new_work_dir``
        # alone, below: saving it here first would put a directory it
        # refuses (a filesystem root) on disk, where it would shadow the
        # previously persisted directory on the next daemon start.
        new_work_dir = cfg.pop("work_dir", "")
        # The retired setting of a page loaded before the update: stored,
        # it would replace ``work_dir`` at the next start
        # (``user_config.startup_work_dir``).
        cfg.pop("default_work_dir", None)
        # Asked before ``_save_config_lock``: the SEA of that name may be
        # slow to say whether it is a model.  No other SEA is asked: the
        # save's answer waits for one check at most, never for a listing.
        refused_model = ""
        if cfg.get("default_model") and cfg["default_model"] not in [
            entry["name"] for entry in self._offered_models(cfg["default_model"])
        ]:
            refused_model = cfg.pop("default_model")
        conn_id = cmd.get("connId", "")
        failure = ""
        # One save at a time, from its settings to its folder and its
        # answer (``_apply_new_work_dir`` and ``_send_config_data`` take
        # this reentrant lock again): a save landing between the
        # settings and the folder of another left the settings of one
        # beside the folder of the other, a pair nobody saved.
        with _CommandsMixin._work_dir_lock:
            with _CommandsMixin._save_config_lock:
                # A model list being built is of the settings and the
                # API keys before this save (``_refresh_default_model``).
                self._models_revision += 1
                prev_password = load_config().get("remote_password", "")
                try:
                    save_config(cfg)
                    apply_config_to_env(load_config())

                    # Persist API keys INSIDE ``_save_config_lock``: each
                    # ``save_api_key`` edits the canonical key store and the
                    # shell RC, and serializing the writes under the same lock
                    # that already guards config.json keeps two concurrent
                    # ``saveConfig`` calls from interleaving.  An empty value
                    # deletes the key from every store (canonical file, legacy
                    # systemd mirror, shell RC) — that is the settings panel's
                    # delete path.
                    _save_api_keys(cmd)
                except OSError as e:  # a ``TimeoutError`` on the config lock too
                    logger.warning("saveConfig failed", exc_info=True)
                    failure = f"Could not save the settings: {e}"
            if failure:
                self._send_error_to_sender(failure, cmd, "saveConfig")
                # ``prev_password`` here too: the password is stored before
                # the API keys, so a failed key write may leave it changed.
                self._send_config_data(conn_id, prev_password)
                return

            # Outside ``_save_config_lock``: ``_apply_new_work_dir`` takes
            # that (non-reentrant) lock itself to persist the directory.
            # The directory in use is not checked again (the sheet sends it
            # back with every save); another one must exist.
            if new_work_dir and not (
                self._work_dir_pick_allowed(cmd, new_work_dir)
                and (new_work_dir == self.work_dir or os.path.isdir(new_work_dir))
                and self._apply_new_work_dir(new_work_dir)
            ):
                self._refuse_work_dir(conn_id)
            # The save's answer, before the model list: a listing may wait
            # for every SEA that is slow to say whether it is a model.
            self._send_config_data(conn_id, prev_password)
        # Echoes the save's ``generation`` like ``getModels``.
        self._get_models(conn_id, request_generation(cmd))
        if refused_model:
            self._broadcast_to_conn(
                {
                    "type": "notice",
                    "text": f'No model is available under the name "{refused_model}";'
                    f" keeping {self._default_model} as the default model.",
                },
                conn_id,
            )

        # A newly ticked "Chrome bridge" box takes effect now, not at the
        # next daemon start (a no-op when the bridge already runs or the
        # box is clear).
        chrome_bridge.start_if_enabled()

    def _saved_for_guest(self, cmd: dict[str, Any]) -> bool:
        """Carry the ``saveConfig`` *cmd* out for a guest of the machine; whether it was one's.

        This daemon serves one user: every save is the owner's, and
        nothing is done here.  A daemon that serves several stores what
        a guest may set for themselves and answers the guest.

        Args:
            cmd: The ``saveConfig`` command.
        """
        return False

    def _cmd_get_my_models(self, cmd: dict[str, Any]) -> None:
        """Send the custom models from ``~/.kiss/MY_MODELS.json``.

        Answers the settings panel's Custom Models subpanel with a
        ``myModelsData`` event, stamped with the sender's ``connId`` so
        one window opening its settings panel never repaints another
        window's list mid-edit (and echoing the command's
        ``generation``, see :func:`request_generation`).
        """
        from kiss.core.models.model_info import list_custom_models

        with _MY_MODELS_PUBLISH_LOCK:
            self._broadcast_to_conn(
                _my_models_event(list_custom_models(), request_generation(cmd)),
                cmd.get("connId", ""),
            )

    def _cmd_get_claude_code_status(self, cmd: dict[str, Any]) -> None:
        """Answer the settings panel's Claude Code subpanel.

        Replies with a ``claudeCodeStatus`` event (the dict of
        :func:`~kiss.core.models.claude_code_model.claude_auth_status`),
        stamped with the sender's ``connId`` and repeating the read's
        ``generation``: the sheet drops an older probe's late answer.
        """
        from kiss.core.models.claude_code_model import claude_auth_status

        self._reply_from_thread(
            "claudeCodeStatus", claude_auth_status, cmd.get("connId", ""), "claude-code-status",
            generation=request_generation(cmd),
        )

    def _cmd_get_claude_code_usage(self, cmd: dict[str, Any]) -> None:
        """Answer the model picker's tooltip for a ``cc/`` model.

        Replies with a ``claudeCodeUsage`` event (the dict of
        :func:`~kiss.core.models.claude_code_usage.claude_usage`: the
        Claude plan's limits and how much of each is used), stamped with
        the sender's ``connId``.
        """
        from kiss.core.models.claude_code_usage import claude_usage

        self._reply_from_thread(
            "claudeCodeUsage", claude_usage, cmd.get("connId", ""), "claude-code-usage",
        )

    def _cmd_get_codex_status(self, cmd: dict[str, Any]) -> None:
        """Answer the settings panel's Codex subpanel.

        Replies with a ``codexStatus`` event (the dict of
        :func:`~kiss.core.models.codex_model.codex_auth_status`), stamped
        with the sender's ``connId`` and repeating the read's
        ``generation`` (as ``claudeCodeStatus`` does).
        """
        from kiss.core.models.codex_model import codex_auth_status

        self._reply_from_thread(
            "codexStatus", codex_auth_status, cmd.get("connId", ""), "codex-status",
            generation=request_generation(cmd),
        )

    def _cmd_start_codex_login(self, cmd: dict[str, Any]) -> None:
        """Start a ChatGPT device-code login for the Codex subpanel.

        Runs :func:`~kiss.core.models.codex_model.codex_device_login` on
        a daemon thread and replies with a ``codexLogin`` event carrying
        the verification ``url`` and one-time ``code`` the user must
        enter in a browser (or ``error``).  The panel then polls
        ``getCodexStatus`` until the login shows up (a push would not
        survive the machine link, which answers one reply per request).

        One login at a time (:func:`codex_device_login`): while the CLI
        of an earlier request is still alive, waiting for its code to
        be entered, a request (another surface's click, a retry) is
        answered with that same code and starts no second CLI.
        """
        from kiss.core.models.codex_model import codex_device_login

        self._reply_from_thread(
            "codexLogin", codex_device_login, cmd.get("connId", ""), "codex-login",
        )

    def _reply_from_thread(
        self,
        reply_type: str,
        report: Callable[[], dict[str, Any]],
        conn_id: str,
        name: str,
        **echo: Any,
    ) -> bool:
        """Answer connection *conn_id* with a *reply_type* event built by *report*.

        For the settings sheet's CLI probes (``claude auth status``,
        ``codex login status``, ``codex login --device-auth``), the
        model picker's read of the Claude plan's usage and the
        app window's ``openExternal``: each a bounded process start-up
        of seconds, run on a daemon thread *name* rather than in the
        command loop.  When the thread cannot start (``RuntimeError``
        under thread pressure) the event carries the reason as
        ``error`` instead, so the sheet is never left waiting for an
        answer that is not coming.

        Args:
            reply_type: The event type of the reply.
            report: Builds the reply's fields (never raises).
            conn_id: The ``connId`` of the sender to answer.
            name: The thread's name.
            **echo: Fields every reply carries, the ``error`` one too
                (``openExternalResult`` keys its fallback on ``url``).

        Returns:
            Whether the thread started: *report* is not called otherwise.
        """
        try:
            threading.Thread(
                target=self._report_from_thread, args=(reply_type, report, conn_id, echo),
                name=name, daemon=True,
            ).start()
        except RuntimeError as exc:
            logger.exception("%s thread could not start", name)
            self._broadcast_to_conn(
                {"type": reply_type, **echo, "error": f"{name} could not start: {exc}"},
                conn_id,
            )
            return False
        return True

    def _report_from_thread(
        self,
        reply_type: str,
        report: Callable[[], dict[str, Any]],
        conn_id: str,
        echo: dict[str, Any],
    ) -> None:
        """Thread body of :meth:`_reply_from_thread`."""
        self._broadcast_to_conn({"type": reply_type, **echo, **report()}, conn_id)

    def _broadcast_my_models(self, cmd: dict[str, Any]) -> None:
        """Broadcast the current custom-model list to every client, answering *cmd*.

        Mutations are broadcast UNstamped (no ``connId``): the file is
        shared by every window, so all open settings panels must repaint
        after an add / edit / delete, not only the one that clicked.
        A machine link's command (one carrying a ``generation``, see
        :func:`request_generation`) is answered besides with a copy
        stamped with its ``connId`` and echoing it: the link takes that
        one, and skips the broadcast as it skips every other client's.
        """
        from kiss.core.models.model_info import list_custom_models

        with _MY_MODELS_PUBLISH_LOCK:
            models = list_custom_models()
            self.printer.broadcast(_my_models_event(models, 0))
            if generation := request_generation(cmd):
                self._broadcast_to_conn(
                    _my_models_event(models, generation), cmd.get("connId", ""),
                )

    def _cmd_save_my_model(self, cmd: dict[str, Any]) -> None:
        """Add or update one custom model in ``~/.kiss/MY_MODELS.json``.

        Services the settings panel's Add and Save (edit) buttons.  The
        payload carries the model ``name`` plus optional ``endpoint`` /
        ``apiKey`` / ``headers`` strings and, for an edit that renamed
        the model, ``originalName``; an edit also carries ``original``,
        the ``endpoint`` / ``apiKey`` / ``headers`` it began from, and
        is refused when the model holds other values by now.  A
        rejected name (empty, or
        ``_``-prefixed — reserved for documentation keys) answers the
        sender with an ``error`` event; success rebroadcasts the list
        to every client.
        """
        from kiss.core.models.model_info import save_custom_model

        loaded = cmd.get("original")
        original = (
            {
                "endpoint": str_field(loaded, "endpoint"),
                "api_key": str_field(loaded, "apiKey"),
                "headers": str_field(loaded, "headers"),
            }
            if isinstance(loaded, dict)
            else None
        )
        try:
            # Counted under the lock of the settings: a model list being
            # built is of the custom models before this one
            # (``_refresh_default_model``).
            with _CommandsMixin._save_config_lock:
                self._models_revision += 1
                error = save_custom_model(
                    name=str_field(cmd, "name"),
                    endpoint=str_field(cmd, "endpoint"),
                    api_key=str_field(cmd, "apiKey"),
                    headers=str_field(cmd, "headers"),
                    original_name=str_field(cmd, "originalName"),
                    original=original,
                )
        except OSError as e:
            # A failed write (permissions, disk full) must answer the
            # client instead of killing its connection's dispatch.
            logger.warning("saveMyModel failed", exc_info=True)
            error = f"Could not write ~/{HOME_DIR}/MY_MODELS.json: {e}"
        if error:
            self._send_error_to_sender(error, cmd, "saveMyModel")
            return
        self._broadcast_my_models(cmd)

    def _send_error_to_sender(self, error: str, cmd: dict[str, Any], command: str) -> None:
        """Answer a failed ``~/.kiss`` file mutation with an ``error`` event.

        Stamped with the sender's ``connId`` when present so the banner
        pops only in the window that clicked, and with *command* (the
        request's type) so the page relays the refusal to that one
        pending operation: a promptlet add, a promptlet edit and a
        custom-model save can await their answers at the same time.

        Args:
            error: The refusal, shown to the user.
            cmd: The request being answered (its ``connId`` scopes the
                event).
            command: The request's type (``addTrick``, ``saveMyModel``, ...).
        """
        event: dict[str, Any] = {"type": "error", "text": error, "command": command}
        # Two requests of one type may await their answers (two
        # custom-model saves): the refusal echoes the number its request
        # was stamped with (see :func:`request_generation`).
        if generation := request_generation(cmd):
            event["generation"] = generation
        self._broadcast_to_conn(event, cmd.get("connId", ""))

    def _cmd_delete_my_model(self, cmd: dict[str, Any]) -> None:
        """Delete one custom model from ``~/.kiss/MY_MODELS.json``.

        Services the settings panel's per-model Delete button, then
        rebroadcasts the list to every client.
        """
        from kiss.core.models.model_info import delete_custom_model

        name = cmd.get("name", "")
        error = None
        if isinstance(name, str) and name:
            try:
                # Counted like a save of one (``_cmd_save_my_model``).
                with _CommandsMixin._save_config_lock:
                    self._models_revision += 1
                    error = delete_custom_model(name)
            except OSError as e:
                logger.warning("deleteMyModel failed", exc_info=True)
                error = f"Could not write ~/{HOME_DIR}/MY_MODELS.json: {e}"
        if error:
            self._send_error_to_sender(error, cmd, "deleteMyModel")
            return
        self._broadcast_my_models(cmd)

    def _cmd_add_trick(self, cmd: dict[str, Any]) -> None:
        """Append a promptlet to the home directory's ``MY_INJECTION.md``.

        Services the Inject promptlet panel's Add button.  ``text`` is
        the promptlet body; a rejected body (empty, duplicate, or one
        that would start a new ``##`` section) or a failed write
        answers the sender with an ``error`` event.  Success
        rebroadcasts the full list as an UNstamped ``tricksData`` event
        — the file is shared by every window, so every open panel
        repaints, not only the one that clicked.
        """
        from kiss.server.tricks import append_my_injection_trick

        self._edit_my_injection(cmd, append_my_injection_trick, "addTrick")

    def _cmd_delete_trick(self, cmd: dict[str, Any]) -> None:
        """Remove a promptlet from the home directory's ``MY_INJECTION.md``.

        Services the delete button that the Inject promptlet panel shows
        on user-added rows.  ``text`` is the promptlet body as listed;
        a body that is not in the file (a bundled promptlet, or one
        another window already deleted) or a failed write answers the
        sender with an ``error`` event.  Success rebroadcasts the full
        list as an UNstamped ``tricksData`` event, like ``addTrick``.
        """
        from kiss.server.tricks import delete_my_injection_trick

        self._edit_my_injection(cmd, delete_my_injection_trick, "deleteTrick")

    def _cmd_edit_trick(self, cmd: dict[str, Any]) -> None:
        """Rewrite a promptlet of the home directory's ``MY_INJECTION.md`` in place.

        Services the edit (pencil) button that the Inject promptlet panel
        shows on user-added rows.  ``text`` is the promptlet body as
        listed and ``newText`` its replacement; the section keeps its
        position in the file.  A body that is not in the file, an
        empty or ``##``-starting replacement, a replacement that
        duplicates another promptlet, or a failed write answers the
        sender with an ``error`` event.  Success rebroadcasts the full
        list as an UNstamped ``tricksData`` event, like ``addTrick``.
        """
        from kiss.server.tricks import edit_my_injection_trick

        new_text = cmd.get("newText", "")
        self._edit_my_injection(
            cmd,
            functools.partial(
                edit_my_injection_trick,
                new_text=new_text if isinstance(new_text, str) else "",
            ),
            "editTrick",
        )

    def _edit_my_injection(
        self,
        cmd: dict[str, Any],
        edit: Callable[[str], str | None],
        name: str,
    ) -> None:
        """Run *edit* on ``cmd["text"]`` and answer the panel.

        Shared tail of ``addTrick`` / ``deleteTrick`` / ``editTrick``.
        Success broadcasts the fresh ``tricksData`` list (``tricks`` plus
        ``userCount``, the number of leading user-owned rows) to every
        window of its sender, since the file is shared by all of them
        (a guest's is that guest's own).  A rejection or
        ``OSError`` goes to the sender as an ``error`` event followed by
        a ``tricksData`` stamped for the sender alone: the panel drops a
        deleted row (or shows an edited one) before the answer arrives,
        so the list on disk is re-sent to put the row back.

        A list tells a page what the file holds, not which edit made
        it so: another window's change may leave it reading the same.
        A command stamped with a ``generation`` (see
        :func:`request_generation`) is therefore answered first with a
        ``trickResult`` echoing it, for the sender alone, whose
        ``error`` is the refusal (it takes the ``error`` event's
        place), ``""`` when the edit was made.  The edit and its
        answer are one hold of the promptlet publication lock: every
        list sent before the result was read before the edit, every
        later one after it.
        """
        text = cmd.get("text", "")
        conn_id = cmd.get("connId", "")
        generation = request_generation(cmd)
        with _TRICKS_PUBLISH_LOCK:
            try:
                error = edit(text if isinstance(text, str) else "")
            except OSError as e:
                logger.warning("%s failed", name, exc_info=True)
                error = f"Could not write ~/{HOME_DIR}/MY_INJECTION.md: {e}"
            if generation:
                self._broadcast_to_conn(
                    {"type": "trickResult", "generation": generation, "error": error or ""},
                    conn_id,
                )
            elif error:
                self._send_error_to_sender(error, cmd, name)
        # A failed write repaints only the sender; a successful one
        # repaints every window of the sender (the file is that user's,
        # shared by their windows alone).
        broadcast_tricks_data(self.printer, conn_id if error else "")

    def _cmd_set_work_dir(self, cmd: dict[str, Any]) -> None:
        """Make ``workDir`` the global working directory of every task.

        Sent by another daemon for a folder picked in the bottom strip for a
        chat whose tasks run on this machine (its ``setWorkDir`` with
        ``machine``, proxied with ``reply: true``) and by API clients.
        A page of this daemon changes the default through
        ``saveConfig`` (``work_dir``) and the folder of one chat
        through ``pickWorkDir``.

        Clears the calling connection's ``_last_active_file`` snapshot
        (it refers to a file from the previous workspace), invalidates
        the connection's in-flight autocomplete generation, and, when
        the directory actually changes, invalidates the autocomplete
        file cache and broadcasts ``workDirChanged`` (see
        :meth:`_apply_new_work_dir`).

        With ``reply: true`` the caller also gets the ``configData`` of
        a ``getConfig`` once the directory is adopted: another daemon
        proxying a pick made for this machine in its bottom strip
        (``setWorkDir`` with ``machine``) reads the adopted ``work_dir``
        and ``recent_work_dirs`` from it.  A refused directory (a
        filesystem root — blanked to ``""`` by ``ServerApi.dispatch`` or
        turned down by :meth:`_apply_new_work_dir` — or one
        ``config.json`` could not record) is reported to the
        requesting connection with a ``notice`` and still answered,
        with the unchanged configuration, so the proxying daemon does
        not wait out its link timeout.
        """
        new_dir = cmd.get("workDir", "")
        conn_id = cmd.get("connId", "")
        adopted = False
        if (
            isinstance(new_dir, str)
            and new_dir
            and self._work_dir_pick_allowed(cmd, new_dir)
        ):
            with self._state_lock:
                self._last_active_file.pop(conn_id, None)
                self._last_active_content.pop(conn_id, None)
                # Invalidate any in-flight completion for this connection:
                # a request computed against the OLD workspace's active
                # file would otherwise pass the worker's post-computation
                # freshness check (its seq still matches) and emit stale
                # old-workspace identifiers after the switch.  Removing
                # the entry makes both freshness checks in ``_complete``
                # fail (``seq != -1``); the next ``complete`` command
                # re-creates the entry with a fresh sequence number.
                self._complete_seq_latest.pop(conn_id, None)
            # Outside ``_state_lock``: the adoption takes ``_work_dir_lock``
            # first (see its ordering note).
            adopted = self._apply_new_work_dir(new_dir)
        if not adopted:
            self._refuse_work_dir(conn_id)
        if cmd.get("reply"):
            self._cmd_get_config(cmd)

    def _refuse_work_dir(self, conn_id: str) -> None:
        """Tell connection *conn_id* that the folder it asked for is not the working directory.

        The ``notice`` a refused ``setWorkDir`` and a refused
        ``work_dir`` of a ``saveConfig`` answer with.
        """
        self._broadcast_to_conn(
            {
                "type": "notice",
                "text": "That folder cannot be used as the working directory;"
                f" keeping {self.work_dir}.",
            },
            conn_id,
        )

    def _cmd_pick_work_dir(self, cmd: dict[str, Any]) -> None:
        """Make ``workDir`` the folder of the tab's next tasks (the bottom-strip folder drop-down).

        The pick is the tab's alone, kept on its entry of the tab
        registry (``pickedWorkDir``): it changes no default
        (``setWorkDir`` does), every page shows it, and a task of the
        tab whose command names no folder runs there
        (``_apply_project_defaults``).  ``isDefault: true`` says that
        ``workDir`` is what the defaults give the chat: the tab then
        has no pick.  Either way the owner's folder joins
        ``recent_work_dirs``, and the owner's pages are sent the list
        (``recentWorkDirs``).  That list is the machine's, and so the
        owner's: a guest's pick is not recorded in it.

        A folder that is no existing directory named by its absolute
        path (a relative one would mean another folder to a daemon
        started elsewhere), or is a file-system root (never a working
        directory: one arrives blank, like a ``workDir`` that is no
        string), is refused: the sender alone is told why
        (``notification``) and the tab keeps what it had.
        Accepted or refused, the answer is a ``tabs_state``
        (:meth:`_answer_pick`).  A command that names no tab (a
        malformed payload) is ignored.

        A guest picks among the folders they may work in
        (:func:`kiss.core.guest.work_dir`).  Any other, whether it is
        there or not, stands for the guest's own work folder, so a
        pick tells a guest nothing about the folders of the machine.
        The owner picks any folder but one of another user of the
        machine that was not shared with the owner
        (:func:`kiss.core.guest.another_users`), which is refused.
        """
        from kiss.core.user_config import recent_work_dirs, record_recent_work_dir

        tab_id = str_field(cmd, "tabId")
        if not tab_id:
            return
        folder = guest.work_dir(str_field(cmd, "workDir"))
        refusal = ""
        if not folder or is_root_dir(folder):
            refusal = "A file-system root cannot be the folder of a chat"
        elif not (os.path.isabs(folder) and os.path.isdir(folder)):
            refusal = f"{folder} is not a folder of this machine"
        else:
            refusal = guest.another_users(folder)
        if refusal:
            self._broadcast_to_conn(
                {
                    "type": "notification",
                    "severity": "error",
                    "message": f"{refusal}: the chat keeps the folder it had.",
                },
                cmd.get("connId", ""),
            )
            self._answer_pick(cmd, False)
            return
        picked = "" if cmd.get("isDefault") is True else folder
        self._answer_pick(cmd, self.tab_registry.pick(tab_id, work_dir=picked))
        if user_context.current() is not None:
            return
        # Recorded, read back and sent as one step, under the locks a
        # ``configData`` reply and an adoption send under: a list read
        # here and sent after the list (or the ``workDirChanged``) of a
        # later folder put every surface back on the older list.
        with _CommandsMixin._work_dir_lock, _CommandsMixin._save_config_lock:
            try:
                record_recent_work_dir(folder)
            except OSError:  # a ``TimeoutError`` on the config lock too
                logger.warning("Could not record a picked folder", exc_info=True)
                return
            self.printer.broadcast({"type": "recentWorkDirs", "dirs": recent_work_dirs()})

    def _cmd_set_machine(self, cmd: dict[str, Any]) -> None:
        """Make ``machine`` the global machine new chats run on.

        Sent when the user picks a machine in any surface's bottom-strip
        drop-down: the pick is ONE global setting (a new chat on every
        surface runs there; a chat that already shows a task keeps that
        task's machine).  Persisted as ``config.json`` ``last_machine``
        (``configData`` carries it on load) and broadcast as
        ``machineChanged`` to every client, so the surfaces agree.
        ``""`` is this machine.  A pick that is not a string, or the
        machine already picked, changes nothing.  The broadcast goes
        out under the config lock, so two picks racing on the thread
        pool reach every client in the order they were persisted (the
        last broadcast names the persisted pick).  A pick
        ``config.json`` could not record (unreadable, or its lock held
        too long by another process) is answered to the sender alone:
        an ``error``, and a ``machineChanged`` naming the machine still
        in force, which puts its drop-down (already showing the pick)
        back.  A file that cannot be read tells no machine (its
        defaults name this one): the machine in force is then the one
        the file last gave or took here (``_last_machine``), no pick
        passes for the machine already picked, and a sender this
        daemon has no machine to name for gets the ``error`` alone.
        """
        machine = cmd.get("machine", "")
        if not isinstance(machine, str):
            return
        from kiss.core.user_config import save_config

        with _CommandsMixin._save_config_lock:
            # A file that cannot be read leaves the remembered machine.
            stored = None
            with contextlib.suppress(OSError):
                stored = self._last_machine = _stored_machine()
            if stored == machine:
                return
            in_force = self._last_machine
            try:
                save_config({"last_machine": machine})
            except OSError as e:  # a ``TimeoutError`` on the config lock too
                logger.warning("setMachine failed", exc_info=True)
                self._send_error_to_sender(
                    f"Could not save the machine pick: {e}", cmd, "setMachine",
                )
                if in_force is not None:
                    self._broadcast_to_conn(
                        {"type": "machineChanged", "machine": in_force},
                        cmd.get("connId", ""),
                    )
                return
            self._last_machine = machine
            self.printer.broadcast({"type": "machineChanged", "machine": machine})

    _HANDLERS: dict[str, Any] = {
        "run": _cmd_run,
        "stop": _cmd_stop,
        "interruptTool": _cmd_interrupt_tool,
        "deleteSteerMessage": _cmd_delete_steer_message,
        "editSteerMessage": _cmd_edit_steer_message,
        "forceSteerMessage": _cmd_force_steer_message,
        "getModels": _cmd_get_models,
        "selectModel": _cmd_select_model,
        "getHistory": _cmd_get_history,
        "getTaskUsage": _cmd_get_task_usage,
        "setFavorite": _cmd_set_favorite,
        "setChatSummary": _cmd_set_chat_summary,
        "setChatFavorite": _cmd_set_chat_favorite,
        "setPinned": _cmd_set_pinned,
        "setChatPinned": _cmd_set_chat_pinned,
        "getTaskTags": _cmd_get_task_tags,
        "setTaskTags": _cmd_set_task_tags,
        "setTaskBudget": _cmd_set_task_budget,
        "deleteTask": _cmd_delete_task,
        "deleteChat": _cmd_delete_chat,
        "getProjects": _cmd_get_projects,
        "saveProject": _cmd_save_project,
        "deleteProject": _cmd_delete_project,
        "setProjectPinned": _cmd_set_project_pinned,
        "setChatProject": _cmd_set_chat_project,
        "openExternal": _cmd_open_external,
        "getFiles": _cmd_get_files,
        "recordFileUsage": _cmd_record_file_usage,
        "userAnswer": _cmd_user_answer,
        "appendUserMessage": _cmd_append_user_message,
        "resumeSession": _cmd_resume_session,
        "openTab": _cmd_open_tab,
        "closeTab": _cmd_close_tab,
        "newChat": _cmd_new_chat,
        "complete": _cmd_complete,
        "getInputHistory": _cmd_get_input_history,
        "getSeaCommands": _cmd_get_sea_commands,
        "getAdjacentTask": _cmd_get_adjacent_task,
        "autocommitAction": _cmd_autocommit_action,
        "createPrAction": _cmd_create_pr_action,
        "worktreeAction": _cmd_worktree_action,
        "setWorkDir": _cmd_set_work_dir,
        "pickWorkDir": _cmd_pick_work_dir,
        "setMachine": _cmd_set_machine,
        "getConfig": _cmd_get_config,
        "saveConfig": _cmd_save_config,
        "getMyModels": _cmd_get_my_models,
        "getClaudeCodeStatus": _cmd_get_claude_code_status,
        "getClaudeCodeUsage": _cmd_get_claude_code_usage,
        "getCodexStatus": _cmd_get_codex_status,
        "startCodexLogin": _cmd_start_codex_login,
        "saveMyModel": _cmd_save_my_model,
        "deleteMyModel": _cmd_delete_my_model,
        "addTrick": _cmd_add_trick,
        "deleteTrick": _cmd_delete_trick,
        "editTrick": _cmd_edit_trick,
        "officeOpen": _cmd_office_open,
        "officeConvert": _cmd_office_convert,
        "connectOpen": _cmd_connect_open,
        "connectSync": _cmd_connect_sync,
        "googleSync": _cmd_google_sync,
        "googleSyncNote": _cmd_google_sync_note,
        "officeAi": _cmd_office_ai,
        "browserOpen": _cmd_browser_open,
        "browserClose": _cmd_browser_close,
        "browserNavigate": _cmd_browser_navigate,
        "browserInput": _cmd_browser_input,
        "browserViewport": _cmd_browser_viewport,
        "browserFrameAck": _cmd_browser_frame_ack,
        "browserList": _cmd_browser_list,
    }
